//! BF16 LFM3-Audio and LFM3-Omni inference with a Hex-owned mixed-generation loop.
pub mod audio;
mod gguf;

#[cfg(test)]
mod checkpoint_tests;

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use catena_lang::{
    codegen::GpuDialect,
    runtime::{Artifact, MemOwn, MemRef, Runtime, Value},
};
use serde::Deserialize;
use serde_json::{Value as Json, json};

use crate::{
    catena::{self, InferenceOptions},
    hfhub::{read_json, resolve_model_files},
    qwen::fused::append_hex,
    spec::{Lfm3Config, ModelArchitecture, ModelConfig, WeightDtype, weight_specs},
    tokenizer::QwenTokenizer,
    vision::{ImageEmbedding, VisionConfig, VisionModel, video::VideoFrames},
    weights::Weights,
};

pub const REPO: &str = "LiquidAI/LFM3-Audio-2B";
pub const CAPACITY: u64 = 8192;
pub const REPLY_BUDGET: u64 = 1024;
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

#[derive(Deserialize)]
struct Binding(String, Vec<usize>, bool);

#[derive(Deserialize)]
struct Bindings {
    encode: Vec<Binding>,
    depth: Vec<Binding>,
    turn: Vec<Binding>,
    decode: Vec<Binding>,
}

struct Assets {
    root: PathBuf,
    config: ModelConfig,
    backbone: Vec<Binding>,
    bindings: Bindings,
    main: Weights,
    codec: Option<Weights>,
    tokenizer: QwenTokenizer,
    prompt: Prompt,
    window: Vec<f32>,
    rope: Vec<f32>,
    vision: Option<PathBuf>,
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
            let name = match spec.gguf_name.as_str() {
                "token_embd.weight" => "lfm.model.embed_tokens.weight".to_owned(),
                "output_norm.weight" => "lfm.model.embedding_norm.weight".to_owned(),
                "rope_freqs.weight" => return Ok(Binding(String::new(), spec.shape, true)),
                other => {
                    let (layer, op) = other
                        .strip_prefix("blk.")
                        .and_then(|s| s.split_once('.'))
                        .context("unknown LFM3 backbone weight")?;
                    let op = op
                        .strip_suffix(".weight")
                        .context("invalid LFM3 weight name")?;
                    let op = match op {
                        "attn_norm" => "operator_norm",
                        "post_attention_norm" => "post_operator_norm",
                        "ffn_norm" => "ffn_norm",
                        "post_ffw_norm" => "post_ffn_norm",
                        "attn_q" => "self_attn.q_proj",
                        "attn_k" => "self_attn.k_proj",
                        "attn_v" => "self_attn.v_proj",
                        "attn_gate" => "self_attn.gate_proj",
                        "attn_output" => "self_attn.o_proj",
                        "attn_q_norm" => "self_attn.q_norm",
                        "attn_k_norm" => "self_attn.k_norm",
                        "shortconv.in_proj" => "conv.in_proj",
                        "shortconv.out_proj" => "conv.out_proj",
                        "shortconv.conv" => "conv.conv",
                        "ffn_gate" => "feed_forward.w1",
                        "ffn_down" => "feed_forward.w2",
                        "ffn_up" => "feed_forward.w3",
                        _ => bail!("unknown LFM3 weight {op}"),
                    };
                    format!("lfm.model.layers.{layer}.{op}.weight")
                }
            };
            let mut shape = spec.shape;
            if name.ends_with(".conv.conv.weight") {
                shape.insert(1, 1);
            }
            Ok(Binding(name, shape, spec.dtype == WeightDtype::F32))
        })
        .collect()
}

struct Prompt {
    first_prefix: Vec<u64>,
    later_prefix: Vec<u64>,
    suffix: Vec<u64>,
}

fn render_prompt(tokenizer: &QwenTokenizer, messages: &[Json]) -> Result<String> {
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
        messages, tools => Vec::<Json>::new(), add_generation_prompt => true,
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

impl Prompt {
    fn new(tokenizer: &QwenTokenizer) -> Result<Self> {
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
        let system = json!({"role":"system","content":"Respond with interleaved text and audio."});
        let user = json!({"role":"user","content":[{"type":"audio"}]});
        let first = render_prompt(tokenizer, &[system.clone(), user.clone()])?;
        let old_reply = json!({"role":"assistant","content":"VOICE_CONTINUATION_BOUNDARY"});
        let next = render_prompt(tokenizer, &[system, user.clone(), old_reply, user])?;
        let (_, next) = next
            .split_once("VOICE_CONTINUATION_BOUNDARY<|im_end|>")
            .context("chat template did not close the assistant turn")?;
        let (first_prefix, first_suffix) = first
            .split_once("<|audio|>")
            .context("missing audio placeholder")?;
        let (next_prefix, next_suffix) = next
            .split_once("<|audio|>")
            .context("missing next audio placeholder")?;
        ensure!(
            first_suffix == next_suffix,
            "chat template changed the assistant prefix across turns"
        );
        let encode = |s: &str| tokenizer.encode_without_special_tokens(s);
        Ok(Self {
            first_prefix: encode(first_prefix)?,
            later_prefix: encode(next_prefix)?,
            suffix: encode(&format!("{first_suffix}<|mixed_start|>"))?,
        })
    }
}

impl Assets {
    fn open(root: PathBuf) -> Result<Self> {
        let config = config(&root)?;
        let bindings: Bindings = serde_json::from_str(include_str!("weights.json"))?;
        let backbone = backbone_bindings(&config)?;
        // Mapping only the tensors handed to Hex also avoids pinning the unused codec encoder.
        let main_names: BTreeSet<_> = backbone
            .iter()
            .chain(&bindings.encode)
            .chain(&bindings.depth)
            .chain(&bindings.turn)
            .map(|b| b.0.as_str())
            .collect();
        let main = Weights::open_selected(&root.join("model.safetensors"), &|name| {
            main_names.contains(name) || name.ends_with(".to_logits.weight")
        })?;
        let codec_names: BTreeSet<_> = bindings.decode.iter().map(|b| b.0.as_str()).collect();
        let codec =
            Weights::open_selected(&root.join("audio_tokenizer/model.safetensors"), &|name| {
                codec_names.contains(name) || name == "decoder.istft.window"
            })?;
        for b in backbone
            .iter()
            .chain(&bindings.encode)
            .chain(&bindings.depth)
            .chain(&bindings.turn)
        {
            if !b.0.is_empty() {
                main.validate(&b.0, &b.1)?;
            }
        }
        for b in &bindings.decode {
            codec.validate(&b.0, &b.1)?;
        }
        for book in 0..12 {
            let prefix = format!("depth_embeddings.{book}");
            let embedded = format!("{prefix}.embedding.weight");
            let tied = format!("{prefix}.to_logits.weight");
            main.validate(&tied, &[2017, 1024])?;
            ensure!(
                main.raw_bytes(&tied)? == main.raw_bytes(&embedded)?,
                "{prefix} output head is untied"
            );
        }
        codec.validate("decoder.istft.window", &[1280])?;
        let window = codec.host_f32("decoder.istft.window")?;
        let tokenizer = QwenTokenizer::from_hf_files(&root)?;
        let prompt = Prompt::new(&tokenizer)?;
        let rope = (0..config.head_dim / 2)
            .map(|pair| {
                if pair < config.head_dim / 4 {
                    1.0
                } else {
                    1e30
                }
            })
            .collect();
        Ok(Self {
            root,
            config,
            backbone,
            bindings,
            main,
            codec: Some(codec),
            tokenizer,
            prompt,
            window,
            rope,
            vision: None,
        })
    }

    fn source(&self, dialect: GpuDialect) -> Result<String> {
        let mut source = crate::lfm3::audio_backbone(
            &self.config,
            InferenceOptions::default().with_wmma_prefill(true),
            dialect == GpuDialect::Hip,
        )?;
        append_hex(
            &mut source,
            &catena::definitions(
                include_str!("../catena/whisper.hex"),
                &["stdlib.whisper.gelu", "stdlib.whisper.exp-nonpositive"],
            ),
        );
        append_hex(
            &mut source,
            &catena::definitions(
                include_str!("../catena/qwen3_tts.hex"),
                &["stdlib.qwen-tts.score-key", "stdlib.qwen-tts.gumbel"],
            ),
        );
        append_hex(
            &mut source,
            &catena::definitions(include_str!("../catena/tts_model.hex"), &["tts.xor"]),
        );
        append_hex(
            &mut source,
            include_str!("../catena/lfm3_audio_online_attention.hex"),
        );
        let min_rows = if dialect == GpuDialect::Hip {
            125
        } else {
            u64::MAX
        };
        let omni = self.vision.is_some();
        let (temp, penalty, window, top_k) = if omni {
            (0.4_f32, 1.2_f32, 64_u64, 0_u64)
        } else {
            (1.0, 1.1, 4096, 128)
        };
        let mut graph = include_str!("../catena/lfm3_audio.hex")
            .replace("{{ENCODER_WMMA_MIN_ROWS}}", &format!("{min_rows:016X}"))
            .replace("{{AUDIO_TEMP}}", &format!("{:08X}", temp.to_bits()))
            .replace("{{AUDIO_PENALTY}}", &format!("{:08X}", penalty.to_bits()))
            .replace("{{AUDIO_PENALTY_WINDOW}}", &format!("{window:016X}"))
            .replace("{{AUDIO_TOP_K}}", &format!("{top_k:016X}"))
            .replace(
                "{{OMNI}}",
                if omni {
                    "0000000000000001"
                } else {
                    "0000000000000000"
                },
            );
        if dialect == GpuDialect::Hip {
            append_hex(&mut source, include_str!("../catena/lfm3_audio_vocab.hex"));
            graph = graph
                .replace("{[.hidden] [.lm-head]", "{[.progress] [.hidden] [.lm-head]")
                .replace("} lfm3.project.fast ", "} stdlib.lfm3-audio.vocab ");
        }
        append_hex(&mut source, &graph);
        if omni {
            append_hex(&mut source, include_str!("../catena/lfm3_multimodal.hex"));
        }
        Ok(source)
    }
}

/// A resolved checkpoint suitable for validation, compilation or audio inference.
pub struct Checkpoint(Assets);
impl Checkpoint {
    pub fn resolve() -> Result<Self> {
        Ok(Self(Assets::open(resolve_model_files(REPO, FILES)?)?))
    }

    pub fn resolve_model(model: &str) -> Result<Self> {
        if model == REPO {
            Self::resolve()
        } else {
            Ok(Self(gguf::resolve(model)?))
        }
    }

    pub fn directory(&self) -> &Path {
        &self.0.root
    }

    pub fn supports_images(&self) -> bool {
        self.0.vision.is_some()
    }

    pub fn compile(&self, dialect: GpuDialect) -> Result<catena_lang::runtime::RuntimeModule> {
        let source = self.0.source(dialect)?;
        catena::compile_sources(catena::runtime_sources(&source), dialect)
    }

    pub fn load(self, dialect: GpuDialect) -> Result<VoiceModel> {
        let module = self.compile(dialect)?;
        let mut runtime = Runtime::new(dialect)?;
        let artifact = runtime.load(module)?;
        let Assets {
            backbone,
            bindings,
            mut main,
            mut codec,
            tokenizer,
            prompt,
            window,
            rope,
            vision,
            ..
        } = self.0;
        let mut seen = BTreeSet::new();
        for b in backbone
            .iter()
            .chain(&bindings.encode)
            .chain(&bindings.depth)
            .chain(&bindings.turn)
        {
            if !b.0.is_empty() && seen.insert(&b.0) {
                main.prepare_tensor(&runtime, &b.0, b.2)?;
            }
        }
        let decoder = codec.as_mut().unwrap_or(&mut main);
        for b in &bindings.decode {
            decoder.prepare_tensor(&runtime, &b.0, b.2)?;
        }
        let rope = runtime.mem_f32(&rope)?;
        let embeddings = main.gpu_ref(&backbone[0].0)?;
        let chat_embeddings = PromptEmbeddings {
            first_prefix: embed_tokens(&runtime, &artifact, embeddings, &prompt.first_prefix)?,
            later_prefix: embed_tokens(&runtime, &artifact, embeddings, &prompt.later_prefix)?,
            suffix: embed_tokens(&runtime, &artifact, embeddings, &prompt.suffix)?,
        };
        Ok(VoiceModel {
            runtime,
            artifact,
            main,
            codec,
            backbone,
            bindings,
            rope,
            chat_embeddings,
            tokenizer,
            prompt,
            window,
            vision,
            dialect,
        })
    }
}

fn one_buffer(output: Vec<Value<'static>>) -> Result<MemOwn> {
    match <[Value; 1]>::try_from(output) {
        Ok([Value::MemOwn(buffer)]) => Ok(buffer),
        _ => bail!("invalid LFM3-Audio buffer output"),
    }
}

fn embed_tokens(
    runtime: &Runtime,
    artifact: &Artifact,
    table: MemRef<'_>,
    tokens: &[u64],
) -> Result<MemOwn> {
    let ids = runtime.mem_u64(tokens)?;
    one_buffer(artifact.exec_values(
        "lfm3-audio.prompt-text",
        vec![ids.as_ref().into(), table.into()],
    )?)
}

struct PromptEmbeddings {
    first_prefix: MemOwn,
    later_prefix: MemOwn,
    suffix: MemOwn,
}

#[derive(Default)]
pub struct ReplyTimings {
    pub reused_positions: u64,
    pub prefill_rows: u64,
    pub log_mel: Duration,
    pub audio_encoder: Duration,
    pub backbone_prefill: Duration,
    pub generation: Duration,
    pub speech_decode: Duration,
    pub total: Duration,
}

pub struct VoiceModel {
    runtime: Runtime,
    artifact: Artifact,
    main: Weights,
    codec: Option<Weights>,
    backbone: Vec<Binding>,
    bindings: Bindings,
    rope: MemOwn,
    chat_embeddings: PromptEmbeddings,
    tokenizer: QwenTokenizer,
    prompt: Prompt,
    window: Vec<f32>,
    vision: Option<PathBuf>,
    dialect: GpuDialect,
}

pub struct VoiceReply {
    pub text: String,
    pub samples: Vec<f32>,
}

pub struct VoiceSession<'a> {
    model: &'a VoiceModel,
    state: Option<(MemOwn, MemOwn)>,
    position: u64,
    seed: u64,
    budget: u64,
    slots_per_call: u64,
}

impl VoiceModel {
    pub fn session(&self, seed: u64) -> VoiceSession<'_> {
        VoiceSession {
            model: self,
            state: None,
            position: 0,
            seed,
            budget: REPLY_BUDGET,
            slots_per_call: 4,
        }
    }

    pub fn transcribe(&self, waveform: &[f32], language: Option<&str>) -> Result<String> {
        let instruction = match language {
            Some(language) if !language.eq_ignore_ascii_case("auto") => {
                format!("Perform ASR in {language}.")
            }
            _ => "Perform ASR.".to_owned(),
        };
        let prompt = render_prompt(
            &self.tokenizer,
            &[
                json!({"role":"system","content":instruction}),
                json!({"role":"user","content":[{"type":"audio"}]}),
            ],
        )?;
        let (prefix, suffix) = prompt
            .split_once("<|audio|>")
            .context("missing ASR audio placeholder")?;
        let prefix = self.tokenizer.encode_without_special_tokens(prefix)?;
        let suffix = self.tokenizer.encode_without_special_tokens(suffix)?;
        let reply =
            self.session(0)
                .generate(&prefix, &suffix, Some(waveform), &[], Task::Text, None)?;
        Ok(reply.text)
    }

    pub fn synthesize(
        &self,
        text: &str,
        language: &str,
        voice: &str,
        seed: u64,
    ) -> Result<Vec<f32>> {
        ensure!(!text.trim().is_empty(), "expected text to synthesize");
        ensure!(
            matches!(voice, "female" | "male"),
            "expected a female or male voice"
        );
        let instruction = format!("Perform TTS in {language} using a {voice} voice.");
        let prompt = render_prompt(
            &self.tokenizer,
            &[
                json!({"role":"system","content":instruction}),
                json!({"role":"user","content":text}),
            ],
        )?;
        let prompt = self
            .tokenizer
            .encode_without_special_tokens(&format!("{prompt}<|audio_start|>"))?;
        let reply = self
            .session(seed)
            .generate(&prompt, &[], None, &[], Task::Tts, None)?;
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
        let projector = self
            .vision
            .as_deref()
            .context("image input requires LFM3-Omni")?;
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
            &self.tokenizer,
            &[
                json!({"role":"system","content":instruction}),
                json!({"role":"user","content":content}),
            ],
        )?;
        if speak {
            rendered.push_str("<|mixed_start|>");
        }
        let encode = |s: &str| self.tokenizer.encode_without_special_tokens(s);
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
        let image_token = self.tokenizer.special_token_id("<|image|>")?;
        let mut prefix = encode(front)?;
        let suffix = encode(end)?;
        let start = prefix
            .iter()
            .position(|&id| id == image_token)
            .context("missing image placeholder")?;
        ensure!(
            !prefix[start + 1..].contains(&image_token) && !suffix.contains(&image_token),
            "extra image placeholder"
        );
        let vision = VisionModel::load_gguf(projector, self.dialect, None)?;
        let image = vision.encode_image(path)?;
        prefix.splice(
            start..start + 1,
            std::iter::repeat_n(image_token, image.token_count()),
        );
        let task = if speak { Task::Chat } else { Task::Text };
        self.session(seed)
            .generate(&prefix, &suffix, waveform, &[(&image, start)], task, None)
    }

    pub fn describe_video(&self, path: &Path, question: &str) -> Result<String> {
        let projector = self
            .vision
            .as_deref()
            .context("video input requires LFM3-Omni")?;
        let config = VisionConfig::from_gguf(projector)?;
        let video = VideoFrames::open(path, &config)?;
        let timestamps = video
            .pairs()
            .map(|(timestamp, _, _)| timestamp)
            .collect::<Vec<_>>();
        let tokens_per_pair = video.tokens_per_pair(&config);
        let rendered = render_prompt(
            &self.tokenizer,
            &[json!({"role":"user","content":[{"type":"video"}, {"type":"text","text":question}]})],
        )?;
        let prompt = expand_video_span(&rendered, &timestamps, tokens_per_pair)?;
        let tokens = self.tokenizer.encode_without_special_tokens(&prompt)?;
        let video_token = self.tokenizer.special_token_id("<|video|>")?;
        let starts = video_token_starts(&tokens, video_token, tokens_per_pair)?;
        ensure!(
            starts.len() == timestamps.len(),
            "video tokens do not match the sampled frame pairs"
        );
        ensure!(
            tokens.len() as u64 + REPLY_BUDGET + 1 <= CAPACITY,
            "video prompt and reply budget exceed the context limit"
        );

        let vision = VisionModel::load_video_gguf(projector, self.dialect)?;
        let started = Instant::now();
        let pairs = video
            .pairs()
            .map(|(_, first, second)| {
                let first = video.patches(first, &config);
                let second = video.patches(second, &config);
                vision.encode_frame_pair(&first, &second)
            })
            .collect::<Result<Vec<_>>>()?;
        eprintln!(
            "video encoded {} frame pairs into {} vision tokens ({:.2?})",
            pairs.len(),
            pairs.len() * tokens_per_pair,
            started.elapsed()
        );
        let spans = pairs.iter().zip(starts).collect::<Vec<_>>();
        Ok(self
            .session(0)
            .generate(&tokens, &[], None, &spans, Task::Text, None)?
            .text)
    }

    fn main_ref(&self, binding: &Binding) -> Result<MemRef<'_>> {
        if binding.0.is_empty() {
            Ok(self.rope.as_ref())
        } else {
            self.main.gpu_ref(&binding.0)
        }
    }
}

impl VoiceSession<'_> {
    pub fn reset(&mut self) {
        self.state = None;
        self.position = 0;
    }

    pub fn reply(&mut self, waveform: &[f32]) -> Result<VoiceReply> {
        self.chat(waveform, None)
    }

    pub fn reply_timed(&mut self, waveform: &[f32]) -> Result<(VoiceReply, ReplyTimings)> {
        let start = Instant::now();
        let mut timings = ReplyTimings::default();
        let reply = self.chat(waveform, Some(&mut timings))?;
        timings.total = start.elapsed();
        Ok((reply, timings))
    }

    fn chat(&mut self, waveform: &[f32], timings: Option<&mut ReplyTimings>) -> Result<VoiceReply> {
        let prompt = &self.model.prompt;
        let prefix = if self.position == 0 {
            &prompt.first_prefix
        } else {
            &prompt.later_prefix
        };
        self.generate(
            prefix,
            &prompt.suffix,
            Some(waveform),
            &[],
            Task::Chat,
            timings,
        )
    }

    fn generate(
        &mut self,
        prefix: &[u64],
        suffix: &[u64],
        waveform: Option<&[f32]>,
        vision: &[(&ImageEmbedding, usize)],
        task: Task,
        mut timings: Option<&mut ReplyTimings>,
    ) -> Result<VoiceReply> {
        let model = self.model;
        let frames = waveform.map_or(0, |wave| audio::mel_frame_count(wave.len()) as u64);
        let prompt_len = prefix.len() as u64 + frames.div_ceil(8) + suffix.len() as u64;
        ensure!(
            self.position + prompt_len + self.budget + 1 <= CAPACITY,
            "prompt and reply budget exceed the context limit"
        );
        let mel_started = Instant::now();
        let mel = waveform.map(audio::log_mel).transpose()?;
        if let Some(timings) = timings.as_mut() {
            timings.log_mel = mel_started.elapsed();
        }
        // A tiny result read on the default stream measures completed GPU work
        // at the stage boundary. Normal inference does not read this buffer.
        let timing_probe = timings
            .as_ref()
            .map(|_| model.runtime.mem_u64(&[0]))
            .transpose()?;
        let sync = || -> Result<()> {
            if let Some(probe) = &timing_probe {
                probe.try_to_u64_vec()?;
            }
            Ok(())
        };

        let backbone = model
            .backbone
            .iter()
            .map(|b| model.main_ref(b))
            .collect::<Result<Vec<_>>>()?;
        let embeddings = backbone[0];
        let prompt = if let Some(mel) = &mel {
            let mel = model.runtime.mem_f32(mel)?;
            let mut args = vec![mel.into(), frames.into()];
            for binding in &model.bindings.encode {
                args.push(model.main_ref(binding)?.into());
            }
            let start = Instant::now();
            let audio = one_buffer(
                model
                    .artifact
                    .exec_values("lfm3-audio.encode-input", args)?,
            )
            .context("encoding LFM3-Audio input")?;
            sync()?;
            if let Some(timings) = timings.as_mut() {
                timings.audio_encoder = start.elapsed();
            }
            let (front, end);
            let (prefix, suffix) = if task == Task::Chat && vision.is_empty() {
                let cached = &model.chat_embeddings;
                let prefix = if self.position == 0 {
                    &cached.first_prefix
                } else {
                    &cached.later_prefix
                };
                (prefix.as_ref(), cached.suffix.as_ref())
            } else {
                front = embed_tokens(&model.runtime, &model.artifact, embeddings, prefix)?;
                end = embed_tokens(&model.runtime, &model.artifact, embeddings, suffix)?;
                (front.as_ref(), end.as_ref())
            };
            one_buffer(model.artifact.exec_values(
                "lfm3-audio.prompt-audio",
                vec![prefix.into(), audio.into(), suffix.into()],
            )?)?
        } else {
            embed_tokens(&model.runtime, &model.artifact, embeddings, prefix)?
        };
        let mut prompt = prompt;
        for &(image, start) in vision {
            prompt = one_buffer(model.artifact.exec_values(
                "qwen3.mm-insert-image",
                vec![
                    prompt.into(),
                    image.values.as_ref().into(),
                    (start as u64).into(),
                    (image.width as u64).into(),
                ],
            )?)?;
        }
        let generation = model
            .bindings
            .depth
            .iter()
            .chain(&model.bindings.turn)
            .map(|b| model.main_ref(b))
            .collect::<Result<Vec<_>>>()?;
        let prefill_started = Instant::now();
        let (cache, history) = match self.state.take() {
            Some(state) => state,
            None => {
                let output = model
                    .artifact
                    .exec_values("qwen3.init", vec![CAPACITY.into()])?;
                let [Value::MemOwn(cache), Value::MemOwn(history)]: [Value; 2] = output
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("invalid LFM3-Audio init arity"))?
                else {
                    bail!("invalid LFM3-Audio init state");
                };
                (cache, history)
            }
        };
        // Any GPU failure after moving the state invalidates the session.
        let start = std::mem::take(&mut self.position);
        let mut args = vec![
            prompt.into(),
            cache.into(),
            history.into(),
            start.into(),
            CAPACITY.into(),
            self.budget.into(),
            (task as u64).into(),
        ];
        args.extend(backbone.iter().copied().map(Value::from));
        let mut state = model
            .artifact
            .exec_values("lfm3-audio.prepare", args)
            .context("prefilling voice conversation")?;
        let Some(Value::U64(reply_start)) = state.pop() else {
            bail!("invalid LFM3-Audio prefill position");
        };
        ensure!(
            reply_start == start + prompt_len,
            "invalid LFM3-Audio prefill length"
        );

        sync()?;
        if let Some(timings) = timings.as_mut() {
            timings.reused_positions = start;
            timings.prefill_rows = prompt_len;
            timings.backbone_prefill = prefill_started.elapsed();
        }
        let generation_started = Instant::now();

        // Submit bounded batches, as in Qwen3-TTS. Hex updates the schedule,
        // output lengths, and cache position in the device-owned descriptor.
        let mut offset = 0;
        let (texts, frames, position) = loop {
            let steps = self.slots_per_call.min(self.budget + 1 - offset);
            let mut args = vec![
                reply_start.into(),
                offset.into(),
                steps.into(),
                self.budget.into(),
                CAPACITY.into(),
                self.seed.into(),
            ];
            args.append(&mut state);
            args.extend(backbone.iter().chain(&generation).copied().map(Value::from));
            state = model
                .artifact
                .exec_values("lfm3-audio.advance", args)
                .context("generating voice reply")?;
            let [_, _, _, _, _, _, Value::MemOwn(progress)] = state.as_slice() else {
                bail!("invalid LFM3-Audio generation state");
            };
            let progress = progress.try_to_u64_vec()?;
            let [texts, frames, position, done, ..] = progress.as_slice() else {
                bail!("invalid LFM3-Audio generation descriptor");
            };
            offset += steps;
            ensure!(
                *texts <= self.budget
                    && *frames <= self.budget - *texts
                    && *position > reply_start
                    && *position <= reply_start + offset
                    && *done <= 1,
                "invalid LFM3-Audio turn lengths"
            );
            if *done == 1 {
                break (*texts, *frames, *position);
            }
            ensure!(
                offset <= self.budget && *position == reply_start + offset,
                "LFM3-Audio turn failed to close"
            );
        };
        let [
            Value::MemOwn(cache),
            Value::MemOwn(history),
            _,
            Value::MemOwn(text),
            Value::MemOwn(codes),
            _,
            _,
        ]: [Value; 7] = state
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid LFM3-Audio generation arity"))?
        else {
            bail!("invalid LFM3-Audio generation outputs");
        };
        ensure!(
            task != Task::Text || frames == 0,
            "text-only inference returned unexpected speech"
        );
        let text = if texts == 0 {
            String::new()
        } else {
            let text = text.try_to_u64_vec()?;
            let tokens = text
                .get(..texts as usize)
                .context("invalid LFM3-Audio text buffer length")?;
            model.tokenizer.decode(tokens, true)?
        };
        if let Some(timings) = timings.as_mut() {
            timings.generation = generation_started.elapsed();
        }
        let decode_started = Instant::now();
        let samples = if frames == 0 {
            Vec::new()
        } else {
            let mut args = vec![codes.into(), frames.into()];
            let decoder = model.codec.as_ref().unwrap_or(&model.main);
            for b in &model.bindings.decode {
                args.push(decoder.gpu_ref(&b.0)?.into());
            }
            let output = model
                .artifact
                .exec_values("lfm3-audio.decode", args)
                .context("decoding LiquidCodec")?;
            let [Value::MemOwn(spectra)] = output.as_slice() else {
                bail!("invalid LiquidCodec spectrum output");
            };
            let pcm = audio::inverse_spectra(&spectra.try_to_f32_vec()?, &model.window)?;
            ensure!(
                pcm.len() == frames as usize * audio::SAMPLES_PER_CODE,
                "invalid LiquidCodec PCM length"
            );
            pcm
        };
        if let Some(timings) = timings {
            timings.speech_decode = decode_started.elapsed();
        }
        self.state = Some((cache, history));
        self.position = position;
        Ok(VoiceReply { text, samples })
    }
}
