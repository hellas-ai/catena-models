//! BF16 LFM3-Audio and LFM3-Omni inference with a Hex-owned mixed-generation
//! loop, run as harness plans.
//!
//! [`Voice`] builds the program once from the checkpoint and turns each
//! reply into four plans over one [`Session`]'s state: the audio encoder,
//! the prompt prefill, the generation step loop and the speech decoder.
//! The session keeps the cache and history between replies. [`VoiceModel`]
//! runs a voice on this process's GPU.
pub mod audio;
mod gguf;
mod setup;
pub mod stream;

#[cfg(test)]
mod checkpoint_tests;

use std::{
    cell::OnceCell,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use catena_lang::codegen::GpuDialect;
use serde::Deserialize;
use serde_json::{Value as Json, json};

use self::setup::{Binder, Source, Storage, Weights};
use crate::{
    harness::{
        Arg, Buffer, Call, Chunk, Data, Executor, Output, Plan, Program, Step, StepArg, Stop,
        Tensor, Tensors, U64LE,
        local::{self, Loaded, Local},
    },
    hfhub::{read_json, resolve_model_files},
    spec::{Lfm3Config, ModelArchitecture, ModelConfig, WeightDtype, weight_specs},
    tokenizer::QwenTokenizer,
    vision::{Vision, VisionConfig, image::ImagePatches, video::VideoFrames},
};

pub const REPO: &str = "LiquidAI/LFM3-Audio-2B";
pub const CAPACITY: u64 = 8192;
pub const REPLY_BUDGET: u64 = 1024;
/// Generation slots per step, as the host loop submitted them.
pub const SLOTS_PER_STEP: u64 = 4;
const FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "audio_tokenizer/config.json",
    "audio_tokenizer/model.safetensors",
];
const MODEL: &str = "model.safetensors";
const CODEC: &str = "audio_tokenizer/model.safetensors";
const CHAT_SYSTEM: &str = "Respond with interleaved text and audio.";
const BOUNDARY: &str = "VOICE_CONTINUATION_BOUNDARY";

// Session state and per-reply slots.
const CACHE: &str = "cache";
const HISTORY: &str = "history";
const STATE: [&str; 7] = [
    CACHE, HISTORY, "hidden", "text", "codes", "seen", "progress",
];
const TEXT: &str = "text";
const CODES: &str = "codes";
const PROGRESS: &str = "progress";
const REPLY_START: &str = "reply-start";
const STATUS: &str = "status";
const AUDIO: &str = "audio";
const PROMPT: &str = "prompt";
const PREFIX: &str = "prefix";
const SUFFIX: &str = "suffix";
const SPECTRA: &str = "spectra";
// Plan inputs.
const MEL: &str = "mel";
const PREFIX_TOKENS: &str = "prefix-tokens";
const SUFFIX_TOKENS: &str = "suffix-tokens";
const ROPE: &str = "rope";

#[derive(Deserialize)]
struct Binding(String, Vec<usize>, bool);

#[derive(Deserialize)]
struct Bindings {
    encode: Vec<Binding>,
    depth: Vec<Binding>,
    turn: Vec<Binding>,
    decode: Vec<Binding>,
}

fn require_fields(actual: &Json, expected: &Json, path: &str) -> Result<()> {
    if let Some(fields) = expected.as_object() {
        for (key, value) in fields {
            require_fields(&actual[key], value, &format!("{path}.{key}"))?;
        }
    } else {
        ensure!(
            actual == expected,
            "{path}: expected {expected}, found {actual}"
        );
    }
    Ok(())
}

const LAYERS: [&str; 24] = [
    "conv",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
];

fn config(root: &Path) -> Result<ModelConfig> {
    let model: Json = read_json(root.join("config.json"))?;
    require_fields(
        &model,
        &json!({
            "model_type":"lfm3_audio", "format_version":1,
            "codebooks":12, "audio_vocab_size":2017, "maskgit_steps":3,
            "interleaved_n_text":6, "interleaved_n_audio":12,
            "lfm":{
                "model_type":"lfm3","vocab_size":128000,"hidden_size":2048,
                "intermediate_size":7680,"num_hidden_layers":24,
                "num_attention_heads":16,"num_key_value_heads":4,"head_dim":128,
                "norm_eps":1e-5,"use_sandwich_norm":true,"tie_word_embeddings":true,
                "conv_L_cache":7,"conv_bias":false,"sliding_window":256,"layer_types":LAYERS,
                "rope_parameters":{
                    "full_attention":{"rope_theta":1000000.0,"rope_type":"default","partial_rotary_factor":0.5},
                    "sliding_attention":{"rope_theta":10000,"rope_type":"default"}
                },
            },
            "encoder":{"dim_in":128,"dim_conv":256,"dim_out":768,"sliding_window":32,
                "lfm":{"num_hidden_layers":17,"num_attention_heads":8,"num_key_value_heads":4,
                    "conv_L_cache":3,"norm_eps":1e-5, "rope_parameters":{"rope_theta":1000000.0}}
            },
            "depthformer":{"hidden_size":1024,"intermediate_size":2816,"num_hidden_layers":3,
                "num_attention_heads":32,"num_key_value_heads":8,"head_dim":32,
                "is_causal":false,"use_sandwich_norm":false,"norm_eps":1e-5,
                "rope_parameters":{"full_attention":{"rope_theta":1000000.0,"partial_rotary_factor":1.0}}},
            "preprocessor":{"sample_rate":16000,"n_mels":128,"n_fft":400,"hop_length":160,
                "win_length":400,"window":"hann","window_periodic":true,"center":false,
                "power":2.0,"mel_scale":"slaney","mel_norm":"slaney","log_base":10,"logmel_floor":-12.0,
                "normalization":{"offset":4.0,"divisor":4.0},
                "padding":{"side":"right","minimum_samples":400,"length_alignment_offset":400,"length_alignment_multiple":160}}
        }),
        "config",
    )?;
    let codec = read_json(root.join("audio_tokenizer/config.json"))?;
    require_fields(
        &codec,
        &json!({
            "model_type":"liquid_codec","n_q":12,"fsq_levels":[8,7,6,6],"quantizer_dim":256,
            "encoder_dim":512,"decoder_window":30,"sampling_rate":24000,"frame_samples":1920,
            "stft_n_fft":1280,"stft_win_length":1280,"stft_hop_length":320,"stft_frame_stack":6
        }),
        "codec",
    )?;
    let generation = read_json(root.join("generation_config.json"))?;
    require_fields(
        &generation,
        &json!({
            "eos_token_id":[124900,125014],"do_sample":false,
            "audio_temperature":1.0,"audio_top_k":128,"audio_repetition_penalty":1.1,
            "audio_repetition_window":4096
        }),
        "generation",
    )?;

    model_config()
}

fn model_config() -> Result<ModelConfig> {
    let mut cfg = ModelConfig::qwen3_0_6b();
    cfg.architecture = ModelArchitecture::Lfm3;
    cfg.model_name = Some(REPO.into());
    cfg.lfm3 = Some(Lfm3Config {
        causal_attention: true,
        kv_heads: LAYERS
            .iter()
            .map(|t| if *t == "conv" { 0 } else { 4 })
            .collect(),
        sliding_layers: LAYERS.iter().map(|t| *t == "sliding_attention").collect(),
        sliding_window: 256,
        sliding_rope_theta: 10_000.0,
        conv_kernel: 7,
    });
    cfg.vocabulary_size = 128000;
    cfg.hidden_size = 2048;
    cfg.intermediate_size = 7680;
    cfg.num_layers = LAYERS.len();
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 128;
    cfg.rms_norm_eps = 1e-5;
    cfg.rope_theta = 1_000_000.0;
    cfg.rope_dimension_count = 128;
    cfg.max_position_embeddings = 128000;
    cfg.output_weight_tied = true;
    cfg.eos_token_id = Some(124900);
    cfg.validate()?;
    Ok(cfg)
}

fn backbone_bindings(config: &ModelConfig) -> Result<Vec<Binding>> {
    weight_specs(config)?
        .into_iter()
        .map(|spec| {
            let name = crate::lfm3_checkpoint::text_tensor_name(&spec.gguf_name, "lfm.model")?
                .unwrap_or_default();
            let mut shape = spec.shape;
            if name.ends_with(".conv.conv.weight") {
                shape.insert(1, 1);
            }
            Ok(Binding(name, shape, spec.dtype == WeightDtype::F32))
        })
        .collect()
}

/// Render `messages` and `tools` with the checkpoint's chat template and an
/// assistant generation prompt.
fn render_prompt(tokenizer: &QwenTokenizer, messages: &[Json], tools: &[Json]) -> Result<String> {
    let mut env = minijinja::Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    let source = tokenizer
        .chat_template()
        .context("missing LFM3 chat template")?;
    let source = source
        .replace("{%- generation -%}", "")
        .replace("{%- endgeneration -%}", "");
    env.add_template("voice", &source)?;
    let template = env.get_template("voice")?;
    Ok(template.render(minijinja::context! {
        messages, tools, add_generation_prompt => true,
        bos_token => tokenizer.bos_token(), eos_token => tokenizer.eos_token(),
        enable_thinking => false,
    })?)
}

fn expand_video_span(prompt: &str, timestamps: &[f64], tokens_per_pair: usize) -> Result<String> {
    const VIDEO: &str = "<|video|>";
    let (front, end) = prompt
        .split_once("<|vision_start|><|video|><|vision_end|>")
        .context("missing wrapped video placeholder")?;
    ensure!(
        !front.contains(VIDEO) && !end.contains(VIDEO),
        "extra video placeholder"
    );
    let placeholders = VIDEO.repeat(tokens_per_pair);
    let mut expanded = format!("{front}<|vision_start|>");
    for timestamp in timestamps {
        expanded.push_str(&format!(
            "<{timestamp:.1} seconds><|vision_start|>{placeholders}<|vision_end|>"
        ));
    }
    expanded.push_str("<|vision_end|>");
    expanded.push_str(end);
    Ok(expanded)
}

fn video_token_starts(
    tokens: &[u64],
    video_token: u64,
    tokens_per_pair: usize,
) -> Result<Vec<usize>> {
    let mut offset = 0;
    let mut starts = Vec::new();
    for group in tokens.chunk_by(|a, b| (*a == video_token) == (*b == video_token)) {
        if group[0] == video_token {
            ensure!(
                group.len() == tokens_per_pair,
                "incorrect video token count in frame pair"
            );
            starts.push(offset);
        }
        offset += group.len();
    }
    Ok(starts)
}

#[repr(u64)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Task {
    Chat = 0,
    Text = 1,
    Tts = 2,
}

/// Where the checkpoint's files are.
enum Layout {
    /// The Hugging Face snapshot, with the codec under `audio_tokenizer/`.
    Hf { root: PathBuf },
    /// A model GGUF and its media projector, files of `dir`. Omni's
    /// projector also holds the vision encoder.
    Gguf {
        dir: PathBuf,
        main: String,
        media: String,
        omni: bool,
    },
}

/// A resolved checkpoint suitable for validation, compilation or audio inference.
pub struct Checkpoint(Layout);
impl Checkpoint {
    pub fn resolve() -> Result<Self> {
        Ok(Self(Layout::Hf {
            root: resolve_model_files(REPO, FILES)?,
        }))
    }

    pub fn resolve_model(model: &str) -> Result<Self> {
        if model == REPO {
            Self::resolve()
        } else {
            Ok(Self(gguf::resolve(model)?))
        }
    }

    /// Open a provisioned model and projector from the same directory.
    /// No Hub listing or mutable network revision is needed at startup.
    pub fn from_gguf(main: &Path, projector: &Path) -> Result<Self> {
        Ok(Self(gguf::pair(main, projector)?))
    }

    pub fn directory(&self) -> &Path {
        match &self.0 {
            Layout::Hf { root } => root,
            Layout::Gguf { dir, .. } => dir,
        }
    }

    pub fn supports_images(&self) -> bool {
        matches!(self.0, Layout::Gguf { omni: true, .. })
    }

    /// The checkpoint's files, read without a GPU.
    pub fn tensors(&self) -> local::Checkpoint {
        local::Checkpoint::new(self.directory())
    }

    /// The voice program for `dialect`, built from checkpoint metadata.
    pub fn voice(&self, tensors: &impl Tensors, dialect: GpuDialect) -> Result<Voice> {
        Voice::open(&self.0, tensors, dialect)
    }

    pub fn compile(&self, dialect: GpuDialect) -> Result<catena_lang::runtime::RuntimeModule> {
        let voice = self.voice(&self.tensors(), dialect)?;
        crate::catena::compile_sources(
            crate::catena::runtime_sources(&voice.program.source),
            dialect,
        )
    }

    pub fn load(self, dialect: GpuDialect) -> Result<VoiceModel> {
        VoiceModel::open(self, dialect)
    }
}

/// A checkpoint value the program reads once at open, to check it or to
/// keep it on the host.
enum Inspect {
    /// The codec's inverse STFT window, read as F32.
    Window(Tensor, Storage),
    /// The GGUF FSQ table, which must be the one the decoder computes.
    Codebook(Tensor, Storage),
    /// A depth codebook's embedding and output head, which must be equal.
    Tied([(Tensor, Storage); 2]),
}

/// LFM3-Audio or LFM3-Omni as a harness program, and the plans of each reply.
pub struct Voice {
    tokenizer: QwenTokenizer,
    program: Program,
    weights: Weights,
    /// The safetensors rope frequencies, which every prefill and step passes.
    rope: Option<Vec<f32>>,
    /// The inverse STFT window; a safetensors codec's is read by `inspect`.
    window: Vec<f32>,
    inspect: Vec<Inspect>,
    /// The Omni projector and its file name in the checkpoint.
    projector: Option<(PathBuf, String)>,
}

impl Voice {
    fn open(layout: &Layout, tensors: &impl Tensors, dialect: GpuDialect) -> Result<Self> {
        let bindings: Bindings = serde_json::from_str(include_str!("weights.json"))?;
        let mut binder = Binder::new(tensors);
        let mut inspect = Vec::new();
        let (config, tokenizer, rope, window, projector, weights) = match layout {
            Layout::Hf { root } => {
                let config = config(root)?;
                let backbone = backbone_bindings(&config)?;
                let tensor = |file: &str, name: &str| Source {
                    tensor: Tensor {
                        file: file.into(),
                        name: name.into(),
                    },
                    slice: None,
                    exact: true,
                };
                let mut weights = Weights::default();
                for b in &backbone {
                    weights.backbone.push(if b.0.is_empty() {
                        Arg::Input(ROPE.into())
                    } else {
                        binder.bind(&tensor(MODEL, &b.0), &b.1, b.2)?
                    });
                }
                weights.encode = binder.group(&bindings.encode, |b| Ok(tensor(MODEL, &b.0)))?;
                weights.depth = binder.group(&bindings.depth, |b| Ok(tensor(MODEL, &b.0)))?;
                weights.turn = binder.group(&bindings.turn, |b| Ok(tensor(MODEL, &b.0)))?;
                weights.decode = binder.group(&bindings.decode, |b| Ok(tensor(CODEC, &b.0)))?;
                for book in 0..12 {
                    let prefix = format!("depth_embeddings.{book}");
                    let pair = ["embedding", "to_logits"].map(|key| {
                        let source = tensor(MODEL, &format!("{prefix}.{key}.weight"));
                        let (storage, _) = binder.storage(&source, &[2017, 1024])?;
                        Ok::<_, anyhow::Error>((source.tensor, storage))
                    });
                    let [embedded, tied] = pair;
                    inspect.push(Inspect::Tied([embedded?, tied?]));
                }
                let window = tensor(CODEC, "decoder.istft.window");
                let (storage, _) = binder.storage(&window, &[1280])?;
                inspect.push(Inspect::Window(window.tensor, storage));
                let rope = (0..config.head_dim / 2)
                    .map(|pair| {
                        if pair < config.head_dim / 4 {
                            1.0
                        } else {
                            1e30
                        }
                    })
                    .collect();
                let tokenizer = QwenTokenizer::from_hf_files(root)?;
                (config, tokenizer, Some(rope), Vec::new(), None, weights)
            }
            Layout::Gguf {
                dir,
                main,
                media,
                omni,
            } => {
                let config = gguf::check(&dir.join(main), &dir.join(media), *omni)?;
                let backbone = backbone_bindings(&config)?;
                let mut weights = Weights::default();
                for (b, source) in backbone.iter().zip(gguf::backbone(&config, main)?) {
                    weights.backbone.push(binder.bind(&source, &b.1, b.2)?);
                }
                let media_source = |b: &Binding| gguf::media(b, media);
                weights.encode = binder.group(&bindings.encode, media_source)?;
                weights.depth = binder.group(&bindings.depth, media_source)?;
                weights.turn = binder.group(&bindings.turn, media_source)?;
                weights.decode = binder.group(&bindings.decode, media_source)?;
                let codebook = Source {
                    tensor: Tensor {
                        file: media.clone(),
                        name: gguf::CODEBOOK.into(),
                    },
                    slice: None,
                    exact: false,
                };
                let (storage, _) = binder.storage(&codebook, &[2016, 4])?;
                inspect.push(Inspect::Codebook(codebook.tensor, storage));
                let tokenizer = QwenTokenizer::from_gguf(dir.join(main))?
                    .context("GGUF has no embedded tokenizer")?;
                // The converter omits the periodic Hann window and stores the codec's learned weights.
                let window = (0..1280).map(|i| audio::hann(i, 1280)).collect();
                let projector = omni.then(|| (dir.join(media), media.clone()));
                (config, tokenizer, None, window, projector, weights)
            }
        };
        for (token, expected) in [
            ("<|im_end|>", 124900),
            ("<|audio_start|>", 125012),
            ("<|text_end|>", 125014),
            ("<|mixed_start|>", 125015),
            ("<|audio|>", 125031),
            ("<|audio_out|>", 125032),
        ] {
            ensure!(
                tokenizer.special_token_id(token)? == expected,
                "unexpected token ID for {token}"
            );
        }
        let mut copies = binder.copies.clone();
        for item in &inspect {
            match item {
                Inspect::Window(_, storage) | Inspect::Codebook(_, storage) => {
                    copies.insert((*storage, Storage::F32));
                }
                Inspect::Tied(pair) => {
                    for (_, storage) in pair {
                        copies.insert((*storage, *storage));
                    }
                }
            }
        }
        let source = setup::source(&config, dialect, projector.is_some(), &copies)?;
        Ok(Self {
            tokenizer,
            program: Program {
                source,
                setup: binder.setup,
            },
            weights,
            rope,
            window,
            inspect,
            projector,
        })
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    /// The tensors plans pass as stored, which an executor keeps resident.
    pub fn weights(&self) -> impl Iterator<Item = &Tensor> {
        let Weights {
            backbone,
            encode,
            depth,
            turn,
            decode,
        } = &self.weights;
        backbone
            .iter()
            .chain(encode)
            .chain(depth)
            .chain(turn)
            .chain(decode)
            .filter_map(|arg| match arg {
                Arg::Tensor(tensor) => Some(tensor),
                _ => None,
            })
    }

    pub fn supports_images(&self) -> bool {
        self.projector.is_some()
    }

    /// The plan that reads the checkpoint values `inspected` checks or keeps.
    pub fn inspect(&self) -> Plan {
        let mut plan = Plan::default();
        let mut copy = |tensor: &Tensor, input: Storage, output: Storage, count: usize| {
            let slot = format!("inspect-{}", plan.calls.len());
            plan.calls.push(Call {
                entry: setup::copy_entry(input, output),
                args: vec![
                    Arg::Tensor(tensor.clone()),
                    Arg::U64(0),
                    Arg::U64(count as u64),
                ],
                bind: vec![Some(slot.clone())],
            });
            let bytes = if output == Storage::F32 { 4 } else { 2 };
            plan.outputs.push(Output {
                slot,
                max_bytes: (count * bytes) as u64,
            });
        };
        for item in &self.inspect {
            match item {
                Inspect::Window(tensor, storage) => copy(tensor, *storage, Storage::F32, 1280),
                Inspect::Codebook(tensor, storage) => {
                    copy(tensor, *storage, Storage::F32, 2016 * 4)
                }
                Inspect::Tied(pair) => {
                    for (tensor, storage) in pair {
                        copy(tensor, *storage, *storage, 2017 * 1024);
                    }
                }
            }
        }
        plan
    }

    /// Check the outputs of the `inspect` plan and keep the window.
    pub fn inspected(&mut self, outputs: &[(String, Vec<u8>)]) -> Result<()> {
        let mut outputs = outputs.iter().map(|(_, bytes)| bytes.as_slice());
        let mut next = || outputs.next().context("missing inspection output");
        let floats = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect()
        };
        for item in &self.inspect {
            match item {
                Inspect::Window(..) => self.window = floats(next()?),
                Inspect::Codebook(..) => {
                    let codebook = floats(next()?);
                    ensure!(codebook.len() == 2016 * 4, "invalid GGUF FSQ table");
                    for (code, values) in codebook.as_chunks::<4>().0.iter().enumerate() {
                        for (&value, (basis, levels)) in
                            values.iter().zip([(1, 8), (8, 7), (56, 6), (336, 6)])
                        {
                            let half = (levels / 2) as f32;
                            let expected = ((code / basis % levels) as f32 - half) / half;
                            ensure!(
                                value == expected,
                                "GGUF LiquidCodec FSQ table is incompatible"
                            );
                        }
                    }
                }
                Inspect::Tied([(embedded, _), _]) => {
                    ensure!(
                        next()? == next()?,
                        "{} output head is untied",
                        embedded.name
                    );
                }
            }
        }
        ensure!(self.window.len() == 1280, "missing LiquidCodec window");
        Ok(())
    }

    /// Token IDs of `text`, special tokens included.
    fn encode(&self, text: &str) -> Result<Vec<u64>> {
        self.tokenizer.encode_without_special_tokens(text)
    }

    /// A session on `executor`, whose `program` is this voice's, sampling
    /// speech from `seed`.
    pub fn session<'a, E: Executor>(
        &'a self,
        executor: &'a E,
        program: &'a E::Program,
        seed: u64,
    ) -> Session<'a, E> {
        Session {
            voice: self,
            executor,
            program,
            state: Some(E::State::default()),
            position: 0,
            seed,
            budget: REPLY_BUDGET,
            slots_per_call: SLOTS_PER_STEP,
            tools: Vec::new(),
        }
    }

    fn rope_input(&self) -> Option<Buffer> {
        self.rope.as_ref().map(|rope| Buffer {
            name: ROPE.into(),
            data: Data::F32(rope.clone()),
        })
    }
}

/// Completed stages of one reply. Times start when the reply is requested.
#[derive(Clone, Debug, Default)]
pub struct ReplyTimings {
    pub reused_positions: u64,
    pub prefill_rows: u64,
    pub log_mel: Duration,
    /// The audio encoder plan, without the log-mel features.
    pub audio_encoder: Duration,
    /// The prompt plan: embeddings and the backbone prefill.
    pub backbone_prefill: Duration,
    /// Until a step first reports a text token.
    pub first_text: Option<Duration>,
    /// Until a step first reports an audio frame's codes.
    pub first_audio_codes: Option<Duration>,
    /// Until the first samples are decoded.
    pub first_audio_samples: Option<Duration>,
    pub generation: Duration,
    pub text_tokens: u64,
    pub audio_frames: u64,
    /// Positions the reply added to the cache.
    pub positions: u64,
    pub speech_decode: Duration,
    pub total: Duration,
}
impl ReplyTimings {
    /// Text tokens and audio frames per second of generation.
    pub fn mixed_per_second(&self) -> f64 {
        (self.text_tokens + self.audio_frames) as f64 / self.generation.as_secs_f64()
    }
}

#[derive(Debug)]
pub struct VoiceReply {
    /// The reply text, with any `<tool_call>` blocks as the model wrote them.
    pub text: String,
    pub samples: Vec<f32>,
}

/// How often a streamed turn decodes, and where its chunks go.
type Streaming<'e> = (u64, &'e mut dyn FnMut(&Chunk, &[u8]) -> bool);

/// One prompt of a reply: token rows, the user's audio between `prefix`
/// and `suffix`, and image embeddings kept as session slots, each written
/// over the prompt rows from its start.
struct Prompt<'p> {
    prefix: Vec<u64>,
    suffix: Vec<u64>,
    waveform: Option<&'p [f32]>,
    images: Vec<(String, usize)>,
}

/// A conversation on one executor. Its cache and history stay in the
/// executor's state between replies.
pub struct Session<'a, E: Executor> {
    voice: &'a Voice,
    executor: &'a E,
    program: &'a E::Program,
    /// `None` after a failed plan, whose moves may have consumed it.
    state: Option<E::State>,
    position: u64,
    seed: u64,
    budget: u64,
    slots_per_call: u64,
    tools: Vec<Json>,
}

impl<E: Executor> Session<'_, E> {
    pub fn position(&self) -> u64 {
        self.position
    }

    pub fn reset(&mut self) {
        self.state = Some(E::State::default());
        self.position = 0;
    }

    /// Offer `tools`, OpenAI-style function schemas, from the next first
    /// turn. Replies return the model's `<tool_call>` blocks unparsed.
    pub fn set_tools(&mut self, tools: Vec<Json>) -> Result<()> {
        ensure!(
            self.position == 0,
            "tools can only change before the first turn"
        );
        self.tools = tools;
        Ok(())
    }

    pub fn reply(&mut self, waveform: &[f32]) -> Result<VoiceReply> {
        self.turn(&[user_audio()], Some(waveform), None)
    }

    pub fn reply_timed(&mut self, waveform: &[f32]) -> Result<(VoiceReply, ReplyTimings)> {
        let mut timings = ReplyTimings::default();
        let reply = self.turn(&[user_audio()], Some(waveform), Some(&mut timings))?;
        Ok((reply, timings))
    }

    /// Reply in speech and text to `messages`, new since the last reply:
    /// user messages, whose `{"type":"audio"}` part is `waveform`, and
    /// tool results. A leading assistant message, the last reply with its
    /// parsed tool calls, is already in the cache and is skipped.
    /// A fresh session can also take a leading system message and prior
    /// text history. Only the current user message may carry audio.
    pub fn turn(
        &mut self,
        messages: &[Json],
        waveform: Option<&[f32]>,
        timings: Option<&mut ReplyTimings>,
    ) -> Result<VoiceReply> {
        self.chat(messages, waveform, timings, None)
    }

    /// [`Session::turn`] as one plan that publishes the reply as it is
    /// made: `emitted` text tokens (u64le) after each step, `audio`
    /// ([`stream::PCM_FORMAT`]) every `every` steps (1 to
    /// [`stream::MAX_EVERY`]), and a `control` value that is 1 once the
    /// reply and all its samples are out. `emit` sees each chunk and may
    /// decline more. The reply's samples are the streamed PCM; they match
    /// [`Session::turn`]'s up to float rounding in the inverse STFT.
    pub fn turn_streaming(
        &mut self,
        messages: &[Json],
        waveform: Option<&[f32]>,
        every: u64,
        timings: Option<&mut ReplyTimings>,
        emit: &mut dyn FnMut(&Chunk, &[u8]) -> bool,
    ) -> Result<VoiceReply> {
        ensure!(
            (1..=stream::MAX_EVERY).contains(&every),
            "decode every 1 to {} steps",
            stream::MAX_EVERY
        );
        self.chat(messages, waveform, timings, Some((every, emit)))
    }

    fn chat(
        &mut self,
        messages: &[Json],
        waveform: Option<&[f32]>,
        timings: Option<&mut ReplyTimings>,
        stream: Option<Streaming<'_>>,
    ) -> Result<VoiceReply> {
        let started = Instant::now();
        let voice = self.voice;
        let mut new = messages;
        if self.position > 0
            && let Some((first, rest)) = new.split_first()
            && first["role"] == "assistant"
        {
            new = rest;
        }
        ensure!(!new.is_empty(), "a turn needs a user or tool message");
        let first = self.position == 0;
        let mut system = json!({"role":"system","content":CHAT_SYSTEM});
        if first && new[0]["role"] == "system" {
            let instruction = new[0]["content"].as_str().context("expected system text")?;
            system["content"] = Json::String(format!("{CHAT_SYSTEM}\n{instruction}"));
            new = &new[1..];
        }
        ensure!(
            new.last().is_some_and(|m| matches!(m["role"].as_str(), Some("user" | "tool"))),
            "a turn must end with a user or tool message"
        );
        for message in new {
            ensure!(
                matches!(message["role"].as_str(), Some("user" | "tool"))
                    || (first && message["role"] == "assistant"),
                "unexpected role in voice turn"
            );
        }
        let rendered = if first {
            let mut all = vec![system];
            all.extend_from_slice(new);
            render_prompt(&voice.tokenizer, &all, &self.tools)?
        } else {
            let mut all = vec![
                system,
                user_audio(),
                json!({"role":"assistant","content":BOUNDARY}),
            ];
            all.extend_from_slice(new);
            let rendered = render_prompt(&voice.tokenizer, &all, &self.tools)?;
            rendered
                .split_once(&format!("{BOUNDARY}<|im_end|>"))
                .context("chat template did not close the assistant turn")?
                .1
                .to_owned()
        };
        ensure!(
            rendered.matches("<|audio|>").count() == usize::from(waveform.is_some()),
            "a turn takes one audio part exactly when it has a waveform"
        );
        let (prefix, suffix) = match rendered.split_once("<|audio|>") {
            Some((front, end)) => (
                voice.encode(front)?,
                voice.encode(&format!("{end}<|mixed_start|>"))?,
            ),
            None => (
                voice.encode(&format!("{rendered}<|mixed_start|>"))?,
                Vec::new(),
            ),
        };
        let prompt = Prompt {
            prefix,
            suffix,
            waveform,
            images: Vec::new(),
        };
        self.generate(prompt, Task::Chat, timings, started, stream)
    }

    /// Run `plan` of another program, such as the vision encoder, in this
    /// session's state, keeping the session's slots and the plan's own.
    pub fn run_plan(&mut self, program: &E::Program, plan: &Plan) -> Result<()> {
        let mut plan = plan.clone();
        plan.keep.extend(self.held());
        let mut state = self.take()?;
        self.executor
            .run(program, &plan, &mut state, None, &mut |_, _| true)?;
        self.state = Some(state);
        Ok(())
    }

    fn take(&mut self) -> Result<E::State> {
        self.state
            .take()
            .context("voice session state unavailable after failed execution")
    }

    /// The slots kept between replies.
    fn held(&self) -> Vec<String> {
        if self.position == 0 {
            Vec::new()
        } else {
            vec![CACHE.into(), HISTORY.into()]
        }
    }

    fn run(&self, state: &mut E::State, plan: &Plan) -> Result<Vec<(String, Vec<u8>)>> {
        Ok(self
            .executor
            .run(self.program, plan, state, None, &mut |_, _| true)?)
    }

    fn generate(
        &mut self,
        prompt: Prompt<'_>,
        task: Task,
        mut timings: Option<&mut ReplyTimings>,
        started: Instant,
        stream: Option<Streaming<'_>>,
    ) -> Result<VoiceReply> {
        let voice = self.voice;
        let frames = prompt
            .waveform
            .map_or(0, |wave| audio::mel_frame_count(wave.len()) as u64);
        let prompt_len =
            prompt.prefix.len() as u64 + frames.div_ceil(8) + prompt.suffix.len() as u64;
        ensure!(
            self.position + prompt_len + self.budget + 1 <= CAPACITY,
            "prompt and reply budget exceed the context limit"
        );
        let mel_started = Instant::now();
        let mel = prompt.waveform.map(audio::log_mel).transpose()?;
        if let Some(timings) = timings.as_mut() {
            timings.log_mel = mel_started.elapsed();
        }
        let start = self.position;
        let reply_start = start + prompt_len;
        let images: Vec<String> = prompt.images.iter().map(|(slot, _)| slot.clone()).collect();
        let mut state = self.take()?;

        // The audio encoder. A streamed turn runs it in its one plan.
        let mut encode = None;
        if let Some(mel) = mel {
            let mut args = vec![Arg::Input(MEL.into()), Arg::U64(frames)];
            args.extend(voice.weights.encode.iter().cloned());
            let mut keep = self.held();
            keep.extend(images.iter().cloned());
            keep.push(AUDIO.into());
            let plan = Plan {
                inputs: vec![Buffer {
                    name: MEL.into(),
                    data: Data::F32(mel),
                }],
                calls: vec![Call {
                    entry: "lfm3-audio.encode-input".into(),
                    args,
                    bind: vec![Some(AUDIO.into())],
                }],
                keep,
                ..Plan::default()
            };
            if stream.is_some() {
                encode = Some(plan);
            } else {
                let encoder_started = Instant::now();
                self.run(&mut state, &plan)
                    .context("encoding LFM3-Audio input")?;
                if let Some(timings) = timings.as_mut() {
                    timings.audio_encoder = encoder_started.elapsed();
                }
            }
        }

        // The prompt rows and the backbone prefill.
        let table = voice.weights.backbone[0].clone();
        let mut inputs = vec![tokens(PREFIX_TOKENS, &prompt.prefix)];
        let mut calls = Vec::new();
        if start == 0 {
            calls.push(Call {
                entry: "qwen3.init".into(),
                args: vec![Arg::U64(CAPACITY)],
                bind: vec![Some(CACHE.into()), Some(HISTORY.into())],
            });
        }
        let embed = |input: &str, slot: &str| Call {
            entry: "lfm3-audio.prompt-text".into(),
            args: vec![Arg::Input(input.into()), table.clone()],
            bind: vec![Some(slot.into())],
        };
        if prompt.waveform.is_some() {
            inputs.push(tokens(SUFFIX_TOKENS, &prompt.suffix));
            calls.push(embed(PREFIX_TOKENS, PREFIX));
            calls.push(embed(SUFFIX_TOKENS, SUFFIX));
            calls.push(Call {
                entry: "lfm3-audio.prompt-audio".into(),
                args: [PREFIX, AUDIO, SUFFIX].map(|s| Arg::Slot(s.into())).into(),
                bind: vec![Some(PROMPT.into())],
            });
        } else {
            calls.push(embed(PREFIX_TOKENS, PROMPT));
        }
        for (slot, image_start) in &prompt.images {
            calls.push(Call {
                entry: "qwen3.mm-insert-image".into(),
                args: vec![
                    Arg::Slot(PROMPT.into()),
                    Arg::Slot(slot.clone()),
                    Arg::U64(*image_start as u64),
                    Arg::U64(2048),
                ],
                bind: vec![Some(PROMPT.into())],
            });
        }
        let mut args = vec![
            Arg::Slot(PROMPT.into()),
            Arg::Slot(CACHE.into()),
            Arg::Slot(HISTORY.into()),
            Arg::U64(start),
            Arg::U64(CAPACITY),
            Arg::U64(self.budget),
            Arg::U64(task as u64),
        ];
        args.extend(voice.weights.backbone.iter().cloned());
        let mut bind: Vec<_> = STATE.iter().map(|s| Some(s.to_string())).collect();
        bind.push(Some(REPLY_START.into()));
        calls.push(Call {
            entry: "lfm3-audio.prepare".into(),
            args,
            bind,
        });
        inputs.extend(voice.rope_input());
        let mut keep: Vec<String> = STATE.iter().map(|s| s.to_string()).collect();
        keep.push(REPLY_START.into());
        let plan = Plan {
            inputs,
            calls,
            keep: keep.clone(),
            ..Plan::default()
        };
        if let Some((every, emit)) = stream {
            let mut plan = plan;
            if let Some(encode) = encode {
                plan.inputs.splice(0..0, encode.inputs);
                plan.calls.splice(0..0, encode.calls);
            }
            return self.stream(state, plan, reply_start, every, timings, started, emit);
        }
        let prefill_started = Instant::now();
        self.run(&mut state, &plan)
            .context("prefilling voice conversation")?;
        if let Some(timings) = timings.as_mut() {
            timings.reused_positions = start;
            timings.prefill_rows = prompt_len;
            timings.backbone_prefill = prefill_started.elapsed();
        }

        // Generation: each step advances `slots_per_call` slots and reports
        // its descriptor's lengths and stop flag.
        let mut args = vec![
            StepArg::Arg(Arg::Slot(REPLY_START.into())),
            StepArg::Arg(Arg::Counter(0)),
        ];
        args.extend(
            [self.slots_per_call, self.budget, CAPACITY, self.seed]
                .map(|n| StepArg::Arg(Arg::U64(n))),
        );
        args.extend(STATE.map(|s| StepArg::Arg(Arg::Slot(s.into()))));
        let weights = &voice.weights;
        args.extend(
            weights
                .backbone
                .iter()
                .chain(&weights.depth)
                .chain(&weights.turn)
                .cloned()
                .map(StepArg::Arg),
        );
        let mut bind: Vec<_> = STATE.iter().map(|s| Some(s.to_string())).collect();
        bind.push(Some(STATUS.into()));
        let max_steps = (self.budget + 1).div_ceil(self.slots_per_call);
        let plan = Plan {
            inputs: voice.rope_input().into_iter().collect(),
            step: Some(Step {
                entry: setup::STEP.into(),
                args,
                bind,
                stop: None,
                chunks: vec![Chunk::u64(STATUS, STATUS)],
                max_steps,
            }),
            outputs: vec![
                Output {
                    slot: PROGRESS.into(),
                    max_bytes: 1024,
                },
                Output {
                    slot: TEXT.into(),
                    max_bytes: self.budget * 8,
                },
            ],
            keep: [CACHE, HISTORY, CODES].map(String::from).into(),
            ..Plan::default()
        };
        let generation_started = Instant::now();
        let (mut steps, mut done) = (0, false);
        let (mut first_text, mut first_codes) = (None, None);
        let outputs = self
            .executor
            .run(self.program, &plan, &mut state, None, &mut |_, status| {
                steps += 1;
                let Ok(status) = Chunk::read_u64(status) else {
                    return false;
                };
                let status = Status::new(status);
                if status.texts > 0 {
                    first_text.get_or_insert_with(|| started.elapsed());
                }
                if status.frames > 0 {
                    first_codes.get_or_insert_with(|| started.elapsed());
                }
                done = status.done;
                !done
            })
            .context("generating voice reply")?;
        let generation = generation_started.elapsed();
        ensure!(done, "LFM3-Audio turn failed to close");
        let [progress, text] = <[(String, Vec<u8>); 2]>::try_from(outputs)
            .map_err(|_| anyhow::anyhow!("invalid LFM3-Audio generation outputs"))?;
        let progress = words(&progress.1);
        let [texts, frames, position, done, ..] = progress.as_slice() else {
            bail!("invalid LFM3-Audio generation descriptor");
        };
        let (texts, frames, position) = (*texts, *frames, *position);
        let offset = (steps * self.slots_per_call).min(self.budget + 1);
        ensure!(
            texts <= self.budget
                && frames <= self.budget - texts
                && position > reply_start
                && position <= reply_start + offset
                && *done == 1,
            "invalid LFM3-Audio turn lengths"
        );
        ensure!(
            task != Task::Text || frames == 0,
            "text-only inference returned unexpected speech"
        );
        let text = if texts == 0 {
            String::new()
        } else {
            let tokens = words(&text.1);
            let tokens = tokens
                .get(..texts as usize)
                .context("invalid LFM3-Audio text buffer length")?;
            voice.tokenizer.decode(tokens, true)?
        };
        if let Some(timings) = timings.as_mut() {
            timings.first_text = first_text;
            timings.first_audio_codes = first_codes;
            timings.generation = generation;
            timings.text_tokens = texts;
            timings.audio_frames = frames;
            timings.positions = position - reply_start;
        }

        // The speech decoder, then the inverse STFT on the host.
        let decode_started = Instant::now();
        let mut plan = Plan {
            keep: vec![CACHE.into(), HISTORY.into()],
            ..Plan::default()
        };
        if frames > 0 {
            let mut args = vec![Arg::Slot(CODES.into()), Arg::U64(frames)];
            args.extend(voice.weights.decode.iter().cloned());
            plan.calls.push(Call {
                entry: "lfm3-audio.decode".into(),
                args,
                bind: vec![Some(SPECTRA.into())],
            });
            plan.outputs.push(Output {
                slot: SPECTRA.into(),
                max_bytes: frames * 6 * (audio::SPECTRUM as u64) * 4,
            });
        }
        let outputs = self
            .run(&mut state, &plan)
            .context("decoding LiquidCodec")?;
        self.state = Some(state);
        self.position = position;
        let samples = match outputs.first() {
            None => Vec::new(),
            Some((_, spectra)) => {
                let spectra: Vec<f32> = spectra
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
                let pcm = audio::inverse_spectra(&spectra, &voice.window)?;
                ensure!(
                    pcm.len() == frames as usize * audio::SAMPLES_PER_CODE,
                    "invalid LiquidCodec PCM length"
                );
                pcm
            }
        };
        if let Some(timings) = timings {
            timings.speech_decode = decode_started.elapsed();
            timings.first_audio_samples = (!samples.is_empty()).then(|| started.elapsed());
            timings.total = started.elapsed();
        }
        Ok(VoiceReply { text, samples })
    }

    /// Finish `prefill`, which binds the generation state, with the
    /// streaming step, run as one plan.
    #[allow(clippy::too_many_arguments)]
    fn stream(
        &mut self,
        mut state: E::State,
        prefill: Plan,
        reply_start: u64,
        every: u64,
        mut timings: Option<&mut ReplyTimings>,
        started: Instant,
        emit: &mut dyn FnMut(&Chunk, &[u8]) -> bool,
    ) -> Result<VoiceReply> {
        let voice = self.voice;
        let mut args = vec![
            StepArg::Arg(Arg::Slot(REPLY_START.into())),
            StepArg::Arg(Arg::Counter(0)),
        ];
        args.extend(
            [self.slots_per_call, self.budget, CAPACITY, self.seed]
                .map(|n| StepArg::Arg(Arg::U64(n))),
        );
        args.extend(STATE.map(|s| StepArg::Arg(Arg::Slot(s.into()))));
        let weights = &voice.weights;
        args.extend(
            weights
                .backbone
                .iter()
                .chain(&weights.depth)
                .chain(&weights.turn)
                .cloned()
                .map(StepArg::Arg),
        );
        args.extend([
            StepArg::Arg(Arg::U64(every)),
            StepArg::FirstThen {
                first: Arg::Zeroed(32),
                then: Arg::Slot(stream::CURSOR.into()),
            },
            StepArg::Arg(Arg::Input(stream::WINDOW.into())),
        ]);
        args.extend(weights.decode.iter().cloned().map(StepArg::Arg));
        let mut bind: Vec<_> = STATE.iter().map(|s| Some(s.to_string())).collect();
        bind.extend(
            [
                stream::CURSOR,
                stream::TEXT_CHUNK,
                stream::TEXT_LEN,
                stream::PCM,
                stream::PCM_LEN,
                stream::CONTROL,
            ]
            .map(|s| Some(s.to_owned())),
        );
        let mut plan = prefill;
        plan.inputs.push(Buffer {
            name: stream::WINDOW.into(),
            data: Data::F32(voice.window.clone()),
        });
        // After the slots run out, steps only flush held-back samples.
        let max_steps = (self.budget + 1).div_ceil(self.slots_per_call) + every - 1;
        plan.step = Some(Step {
            entry: stream::STREAM.into(),
            args,
            bind,
            stop: Some(Stop {
                slot: stream::CONTROL.into(),
                any_of: vec![1],
            }),
            chunks: vec![
                Chunk {
                    slot: stream::TEXT_CHUNK.into(),
                    len: Some(stream::TEXT_LEN.into()),
                    name: "emitted".into(),
                    format: U64LE.into(),
                    max_bytes: stream::MAX_TEXT_BYTES,
                },
                Chunk {
                    slot: stream::PCM.into(),
                    len: Some(stream::PCM_LEN.into()),
                    name: "audio".into(),
                    format: stream::PCM_FORMAT.into(),
                    max_bytes: stream::MAX_PCM_BYTES,
                },
                Chunk::u64(stream::CONTROL, "control"),
            ],
            max_steps,
        });
        plan.outputs = vec![Output {
            slot: PROGRESS.into(),
            max_bytes: 1024,
        }];
        plan.keep = vec![CACHE.into(), HISTORY.into()];
        let (mut tokens, mut pcm, mut finished) = (Vec::new(), Vec::new(), false);
        let (mut first_text, mut first_audio) = (None, None);
        let outputs = self
            .executor
            .run(
                self.program,
                &plan,
                &mut state,
                None,
                &mut |chunk, bytes| {
                    match chunk.name.as_str() {
                        "emitted" => {
                            first_text.get_or_insert_with(|| started.elapsed());
                            tokens.extend(words(bytes));
                        }
                        "audio" => {
                            first_audio.get_or_insert_with(|| started.elapsed());
                            pcm.extend(
                                bytes
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .map(|&b| i16::from_le_bytes(b)),
                            );
                        }
                        _ => finished = bytes == 1_u64.to_le_bytes(),
                    }
                    emit(chunk, bytes)
                },
            )
            .context("streaming voice reply")?;
        ensure!(finished, "LFM3-Audio turn failed to close");
        let progress = words(&outputs.first().context("missing progress")?.1);
        let [texts, frames, position, ..] = progress.as_slice() else {
            bail!("invalid LFM3-Audio generation descriptor");
        };
        ensure!(
            tokens.len() as u64 == *texts
                && pcm.len() == *frames as usize * audio::SAMPLES_PER_CODE
                && *position > reply_start,
            "invalid LFM3-Audio streamed reply"
        );
        self.state = Some(state);
        self.position = *position;
        if let Some(timings) = timings.as_mut() {
            timings.first_text = first_text;
            timings.first_audio_samples = first_audio;
            timings.text_tokens = *texts;
            timings.audio_frames = *frames;
            timings.positions = position - reply_start;
            timings.total = started.elapsed();
            timings.generation = timings.total;
        }
        Ok(VoiceReply {
            text: voice.tokenizer.decode(&tokens, true)?,
            samples: pcm.iter().map(|&s| f32::from(s) / 32767.0).collect(),
        })
    }
}

/// What one generation step reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Status {
    texts: u64,
    frames: u64,
    done: bool,
}
impl Status {
    fn new(bits: u64) -> Self {
        let texts_mask = (1 << (setup::FRAMES_SHIFT - setup::TEXTS_SHIFT)) - 1;
        Self {
            texts: (bits >> setup::TEXTS_SHIFT) & texts_mask,
            frames: bits >> setup::FRAMES_SHIFT,
            done: bits & 1 == 1,
        }
    }
}

fn user_audio() -> Json {
    json!({"role":"user","content":[{"type":"audio"}]})
}

fn tokens(name: &str, ids: &[u64]) -> Buffer {
    Buffer {
        name: name.into(),
        data: Data::U64(ids.to_vec()),
    }
}

fn words(bytes: &[u8]) -> Vec<u64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| u64::from_le_bytes(b))
        .collect()
}

/// A voice on this process's GPU, with Omni's vision programs loaded on
/// first use.
pub struct VoiceModel {
    local: Local,
    voice: Voice,
    program: Loaded,
    images: OnceCell<(Vision, Loaded)>,
    video: OnceCell<(Vision, Loaded)>,
}

pub type VoiceSession<'a> = Session<'a, Local>;

impl VoiceModel {
    fn open(checkpoint: Checkpoint, dialect: GpuDialect) -> Result<Self> {
        let local = Local::new(checkpoint.tensors(), dialect)?;
        let mut voice = checkpoint.voice(&local, dialect)?;
        let program = local.load(voice.program())?;
        local.prepare(voice.weights())?;
        let outputs = local.run(
            &program,
            &voice.inspect(),
            &mut Default::default(),
            None,
            &mut |_, _| true,
        )?;
        voice.inspected(&outputs)?;
        Ok(Self {
            local,
            voice,
            program,
            images: OnceCell::new(),
            video: OnceCell::new(),
        })
    }

    pub fn voice(&self) -> &Voice {
        &self.voice
    }

    pub fn session(&self, seed: u64) -> VoiceSession<'_> {
        self.voice.session(&self.local, &self.program, seed)
    }

    fn vision(&self, video: bool) -> Result<&(Vision, Loaded)> {
        let cell = if video { &self.video } else { &self.images };
        if let Some(loaded) = cell.get() {
            return Ok(loaded);
        }
        let (path, file) = self
            .voice
            .projector
            .as_ref()
            .context("image and video input require LFM3-Omni")?;
        let vision = if video {
            Vision::open_video(path, file, &self.local)?
        } else {
            Vision::open(path, file, &self.local, None)?
        };
        let program = self.local.load(vision.program())?;
        self.local.prepare(vision.weights())?;
        Ok(cell.get_or_init(|| (vision, program)))
    }

    pub fn transcribe(&self, waveform: &[f32], language: Option<&str>) -> Result<String> {
        let started = Instant::now();
        let instruction = match language {
            Some(language) if !language.eq_ignore_ascii_case("auto") => {
                format!("Perform ASR in {language}.")
            }
            _ => "Perform ASR.".to_owned(),
        };
        let rendered = render_prompt(
            &self.voice.tokenizer,
            &[json!({"role":"system","content":instruction}), user_audio()],
            &[],
        )?;
        let (prefix, suffix) = rendered
            .split_once("<|audio|>")
            .context("missing ASR audio placeholder")?;
        let prompt = Prompt {
            prefix: self.voice.encode(prefix)?,
            suffix: self.voice.encode(suffix)?,
            waveform: Some(waveform),
            images: Vec::new(),
        };
        Ok(self
            .session(0)
            .generate(prompt, Task::Text, None, started, None)?
            .text)
    }

    pub fn synthesize(
        &self,
        text: &str,
        language: &str,
        voice: &str,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let started = Instant::now();
        ensure!(!text.trim().is_empty(), "expected text to synthesize");
        ensure!(
            matches!(voice, "female" | "male"),
            "expected a female or male voice"
        );
        let instruction = format!("Perform TTS in {language} using a {voice} voice.");
        let rendered = render_prompt(
            &self.voice.tokenizer,
            &[
                json!({"role":"system","content":instruction}),
                json!({"role":"user","content":text}),
            ],
            &[],
        )?;
        let prompt = Prompt {
            prefix: self.voice.encode(&format!("{rendered}<|audio_start|>"))?,
            suffix: Vec::new(),
            waveform: None,
            images: Vec::new(),
        };
        let reply = self
            .session(seed)
            .generate(prompt, Task::Tts, None, started, None)?;
        ensure!(!reply.samples.is_empty(), "TTS returned no speech");
        Ok(reply.samples)
    }

    pub fn answer_image(
        &self,
        path: &Path,
        question: Option<&str>,
        waveform: Option<&[f32]>,
        speak: bool,
        seed: u64,
    ) -> Result<VoiceReply> {
        let started = Instant::now();
        let (vision, program) = self.vision(false)?;
        let instruction = if speak {
            "Respond with interleaved text and audio."
        } else {
            "Respond with text."
        };
        let mut content = vec![json!({"type":"image"})];
        if let Some(question) = question {
            content.push(json!({"type":"text","text":question}));
        }
        if waveform.is_some() {
            content.push(json!({"type":"audio"}));
        }
        let mut rendered = render_prompt(
            &self.voice.tokenizer,
            &[
                json!({"role":"system","content":instruction}),
                json!({"role":"user","content":content}),
            ],
            &[],
        )?;
        if speak {
            rendered.push_str("<|mixed_start|>");
        }
        let (front, end) = if waveform.is_some() {
            let (front, end) = rendered
                .split_once("<|audio|>")
                .context("missing audio placeholder")?;
            ensure!(!end.contains("<|audio|>"), "extra audio placeholder");
            (front, end)
        } else {
            ensure!(
                !rendered.contains("<|audio|>"),
                "unexpected audio placeholder"
            );
            (rendered.as_str(), "")
        };
        let image_token = self.voice.tokenizer.special_token_id("<|image|>")?;
        let mut prefix = self.voice.encode(front)?;
        let suffix = self.voice.encode(end)?;
        let start = prefix
            .iter()
            .position(|&id| id == image_token)
            .context("missing image placeholder")?;
        ensure!(
            !prefix[start + 1..].contains(&image_token) && !suffix.contains(&image_token),
            "extra image placeholder"
        );
        let resized = Instant::now();
        let patches = ImagePatches::open(path, vision.config())?;
        let image = vision.image(&patches, "image");
        eprintln!(
            "image {} resized to {}x{}, {} vision tokens ({:.2?} preprocessing)",
            path.display(),
            patches.resized_size[1],
            patches.resized_size[0],
            image.token_count(),
            resized.elapsed()
        );
        prefix.splice(
            start..start + 1,
            std::iter::repeat_n(image_token, image.token_count()),
        );
        let mut session = self.session(seed);
        session.run_plan(program, &vision.encode(&patches, &image.slot)?)?;
        let task = if speak { Task::Chat } else { Task::Text };
        let prompt = Prompt {
            prefix,
            suffix,
            waveform,
            images: vec![(image.slot, start)],
        };
        session.generate(prompt, task, None, started, None)
    }

    pub fn describe_video(&self, path: &Path, question: &str) -> Result<String> {
        let started = Instant::now();
        let (vision, program) = self.vision(true)?;
        let config: &VisionConfig = vision.config();
        let video = VideoFrames::open(path, config)?;
        let timestamps = video
            .pairs()
            .map(|(timestamp, _, _)| timestamp)
            .collect::<Vec<_>>();
        let tokens_per_pair = video.tokens_per_pair(config);
        let rendered = render_prompt(
            &self.voice.tokenizer,
            &[json!({"role":"user","content":[{"type":"video"}, {"type":"text","text":question}]})],
            &[],
        )?;
        let prompt = expand_video_span(&rendered, &timestamps, tokens_per_pair)?;
        let tokens = self.voice.encode(&prompt)?;
        let video_token = self.voice.tokenizer.special_token_id("<|video|>")?;
        let starts = video_token_starts(&tokens, video_token, tokens_per_pair)?;
        ensure!(
            starts.len() == timestamps.len(),
            "video tokens do not match the sampled frame pairs"
        );
        ensure!(
            tokens.len() as u64 + REPLY_BUDGET + 1 <= CAPACITY,
            "video prompt and reply budget exceed the context limit"
        );
        let mut session = self.session(0);
        let encoded = Instant::now();
        let mut images = Vec::new();
        for ((index, (_, first, second)), start) in video.pairs().enumerate().zip(starts) {
            let first = video.patches(first, config);
            let second = video.patches(second, config);
            let slot = format!("frames-{index}");
            session.run_plan(program, &vision.encode_pair(&first, &second, &slot)?)?;
            images.push((slot, start));
        }
        eprintln!(
            "video encoded {} frame pairs into {} vision tokens ({:.2?})",
            images.len(),
            images.len() * tokens_per_pair,
            encoded.elapsed()
        );
        let prompt = Prompt {
            prefix: tokens,
            suffix: Vec::new(),
            waveform: None,
            images,
        };
        Ok(session
            .generate(prompt, Task::Text, None, started, None)?
            .text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_unpacks_the_step_kernel_bits() {
        let bits = 1 + (37 << setup::TEXTS_SHIFT) + (1023 << setup::FRAMES_SHIFT);
        assert_eq!(
            Status::new(bits),
            Status {
                texts: 37,
                frames: 1023,
                done: true
            }
        );
        let full = (REPLY_BUDGET << setup::TEXTS_SHIFT) + (REPLY_BUDGET << setup::FRAMES_SHIFT);
        assert_eq!(Status::new(full).texts, REPLY_BUDGET);
        assert!(!Status::new(full).done);
    }
}
