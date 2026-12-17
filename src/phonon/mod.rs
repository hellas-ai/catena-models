//! Gradium Phonon speech generation and Mimi decoding through Catena.
pub mod preparation;
use crate::{
    harness::{
        self, Arg, Buffer, Call, Data, Error, Output, Plan, Program, Speak, Tensor, Tensors,
        local::Checkpoint,
    },
    hfhub,
    weights::preparation::Binding as Operand,
};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};
use tokenizers::{Encoding, Tokenizer};

pub use crate::tts::Audio;

pub const DEFAULT_MODEL: &str = "gradium/phonon-31m-en";
pub const DEFAULT_VOICE: &str = "Easton";
pub const CODEC: &str = "gradium/phonon-mimi";
pub const CODEC_REVISION: &str = "33519be1a8e61c6fa00c6e154e2d38e76a367919";
pub const VOICE_REPO: &str = "gradium/phonon-voices";
pub const VOICE_REPO_REVISION: &str = "0ee17205f254b5abc43b266c8a0f215565c352f7";
pub const VOICE_CATALOG: &str = "voices.jsonl";
pub const TOKENIZER: &str = "tokenizer.5.0.0.json";
/// Checkpoint files read from the model and codec repositories.
pub const MODEL_FILES: [&str; 5] = [
    "config.json",
    "generation_config.json",
    "processor_config.json",
    TOKENIZER,
    "model.safetensors",
];
pub const CODEC_FILES: [&str; 2] = ["config.json", "model.safetensors"];
/// Model tensors passed to `phonon.synthesize` as BF16, besides its bindings.
const LATENT_STD: &str = "flow_lm.emb_std";
const LATENT_MEAN: &str = "flow_lm.emb_mean";
const HIDDEN: usize = 512;
/// Elements of the `LATENT_STD` and `LATENT_MEAN` tensors.
const LATENT: usize = 32;
const CONTEXT: usize = 8192;
pub const SAMPLE_RATE: u32 = 24_000;
/// Values per frame of a voice's `speaker_wavs`.
const VOICE_CHANNELS: usize = HIDDEN;
/// F32 samples per generated frame.
const FRAME_SAMPLES: usize = 1920;
/// Elements of the zeroed F32 scratch `phonon.synthesize` takes.
pub const SCRATCH: usize = 2048;
/// Longer text is split into utterances of at most this many tokens.
const UTTERANCE_TOKENS: usize = 50;
/// Silence between consecutive utterances.
pub const PAUSE_SAMPLES: usize = SAMPLE_RATE as usize * 120 / 1000;

/// Validated model and codec configuration.
pub struct Config {
    layers: u64,
    source: &'static str,
}

/// Where a checkpoint's three parts are: the model and codec snapshots and
/// the voice catalog's directory. Files are named `model/...`, `codec/...`
/// and `voices/...` within it.
pub struct Layout {
    pub model: PathBuf,
    pub codec: PathBuf,
    pub voices: PathBuf,
}
impl Layout {
    /// The parts as subdirectories of `dir`.
    pub fn of(dir: &Path) -> Self {
        Self {
            model: dir.join("model"),
            codec: dir.join("codec"),
            voices: dir.join("voices"),
        }
    }
    /// `model`, the pinned codec and the pinned voice catalog from the Hub.
    /// Voice files are fetched with [`Layout::fetch`].
    pub fn resolve(model: &str) -> Result<Self> {
        let voices = hfhub::resolve_revision(VOICE_REPO, VOICE_REPO_REVISION, &[VOICE_CATALOG])?;
        Ok(Self {
            model: hfhub::resolve_model_files(model, &MODEL_FILES)?,
            codec: hfhub::resolve_revision(CODEC, CODEC_REVISION, &CODEC_FILES)?,
            voices,
        })
    }
    /// Fetch the catalog's voice `file` (`voices/...`) from the Hub.
    pub fn fetch(&self, file: &str) -> Result<()> {
        let name = file.strip_prefix("voices/").context("not a voice file")?;
        hfhub::resolve_revision(VOICE_REPO, VOICE_REPO_REVISION, &[name])
            .with_context(|| format!("resolving Phonon voice file {name}"))?;
        Ok(())
    }
    /// The files of all three parts.
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint::mounted([
            ("model", self.model.as_path()),
            ("codec", self.codec.as_path()),
            ("voices", self.voices.as_path()),
        ])
    }
}

#[derive(Deserialize)]
struct VoiceEntry {
    name: String,
    filename: String,
}

/// Each catalog voice's file, as `voices/...`.
fn catalog(text: &str) -> Result<BTreeMap<String, String>> {
    let mut voices = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let voice: VoiceEntry = serde_json::from_str(line)
            .with_context(|| format!("parsing {VOICE_CATALOG} line {}", index + 1))?;
        ensure!(
            voice.filename.ends_with(".safetensors"),
            "invalid checkpoint filename for Phonon voice {:?}",
            voice.name
        );
        let file = format!("voices/{}", voice.filename);
        ensure!(
            voices.insert(voice.name.clone(), file).is_none(),
            "ambiguous Phonon voice {:?}",
            voice.name
        );
    }
    Ok(voices)
}

impl Config {
    /// Read and validate the model and codec snapshot directories.
    pub fn read(model: &Path, codec: &Path) -> Result<Self> {
        use serde_json::{Value, json};
        let path = model.join("config.json");
        let config: Value = hfhub::read_json(&path)?;
        let (layers, source) = match config["num_hidden_layers"].as_u64() {
            Some(6) => (6, include_str!("../catena/phonon-6.hex")),
            Some(9) => (9, include_str!("../catena/phonon-9.hex")),
            _ => bail!(
                "{}: unsupported Phonon backbone depth {}",
                path.display(),
                config["num_hidden_layers"]
            ),
        };
        check_config_fields(
            &config,
            &json!({
                "model_type": "gradium_phonon_tts",
                "hidden_size": HIDDEN, "audio_prompt_dim": HIDDEN, "latent_dim": LATENT, "vocab_size": 4001,
                "intermediate_size": 2048, "head_dim": 64, "hidden_act": "gelu",
                "num_attention_heads": 8, "num_key_value_heads": 8,
                "layer_norm_eps": 1e-5, "frame_rate": 12.5, "max_position_embeddings": CONTEXT,
                "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
                "num_speakers": 1, "num_speakers_embedding_dim": 16, "duration_delta": 0.0,
                "duration_delta_embedding_dim": 128, "audio_bos_token_id": 4,
                "audio_prompt_token_id": 5, "audio_latent_token_id": 6,
                "flow_head_config": {
                    "flow_type": "lsd", "hidden_size": HIDDEN, "condition_dim": HIDDEN, "latent_dim": LATENT,
                    "frequency_embedding_size": 256, "num_hidden_layers": 6, "hidden_act": "silu",
                    "layer_norm_eps": 1e-6, "rms_norm_eps": 1e-5,
                }
            }),
            "",
        ).with_context(|| path.display().to_string())?;
        check_config(
            model.join("generation_config.json"),
            json!({
                "do_sample": true, "eos_threshold": 4.0, "min_frames_before_eos": 0,
                "num_flow_steps": 1, "temperature": 0.3,
            }),
        )?;
        check_config(
            model.join("processor_config.json"),
            json!({
                "audio_tokenizer": {"audio_tokenizer_name_or_path": CODEC},
                "frames_after_eos": 1, "frames_after_eos_short_text": 3, "short_text_max_words": 4,
                "fade_in_duration": 0.0,
            }),
        )?;
        check_config(
            codec.join("config.json"),
            json!({
                "model_type": "pocket_tts_audio_tokenizer", "audio_channels": 1, "latent_dim": LATENT,
                "sampling_rate": SAMPLE_RATE, "latent_stride": 16, "upsample_groups": HIDDEN,
                "hidden_size": HIDDEN, "head_dim": 64, "intermediate_size": 2048, "num_attention_heads": 8,
                "num_key_value_heads": 8, "num_hidden_layers": 2, "hidden_act": "gelu",
                "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
                "sliding_window": 251, "norm_eps": 1e-5, "use_causal_conv": true,
                "pad_mode": "constant", "trim_right_ratio": 1.0, "upsampling_ratios": [6, 5, 4],
                "num_filters": 64, "num_residual_layers": 1, "residual_kernel_size": 3,
                "compress": 2, "use_conv_shortcut": false, "kernel_size": 7, "last_kernel_size": 3,
            }),
        )?;
        Ok(Self { layers, source })
    }
}

/// The text budget `phonon.setup` returns for a voice of `frames` frames,
/// which must be positive.
fn text_limit(frames: usize) -> Result<usize> {
    ensure!((1..CONTEXT).contains(&frames), "invalid voice frame count");
    let limit = (((CONTEXT - 1 - frames) * 6).max(150) - 150) / 31;
    ensure!(limit > 0, "Phonon voice leaves no room for text");
    Ok(limit)
}

/// The most F32 samples `phonon.synthesize` returns for `tokens` text tokens.
pub fn waveform_samples(tokens: usize) -> usize {
    ((tokens + 6) * 25).div_ceil(6) * FRAME_SAMPLES
}

fn check_config(path: PathBuf, expected: serde_json::Value) -> Result<()> {
    check_config_fields(&hfhub::read_json(&path)?, &expected, "")
        .with_context(|| path.display().to_string())
}

fn check_config_fields(
    actual: &serde_json::Value,
    expected: &serde_json::Value,
    key: &str,
) -> Result<()> {
    if let Some(fields) = expected.as_object() {
        for (name, expected) in fields {
            let key = if key.is_empty() {
                name.clone()
            } else {
                format!("{key}.{name}")
            };
            check_config_fields(&actual[name], expected, &key)?;
        }
    } else {
        ensure!(
            actual == expected,
            "unsupported {key}: expected {expected}, got {actual}"
        );
    }
    Ok(())
}

fn bundle(config: &Config) -> String {
    let mut source = include_str!("../catena/memory.hex").to_owned();
    for fragment in [
        include_str!("../catena/numeric.hex"),
        include_str!("../catena/resources.hex"),
        include_str!("../catena/cooperative.hex"),
        include_str!("../catena/bf16_simt.hex"),
        &crate::weights::cast_to_bf16_source(),
        include_str!("../catena/whisper.hex"),
        include_str!("../catena/phonon.hex"),
        config.source,
    ] {
        crate::qwen::fused::append_hex(&mut source, fragment);
    }
    source
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Packing {
    Conv,
    Qkv,
    Transposed,
}

#[derive(Deserialize)]
struct Binding {
    names: Vec<String>,
    shape: Vec<usize>,
    packing: Option<Packing>,
    /// Read from the codec checkpoint and stored as F32. Model tensors are BF16.
    #[serde(default)]
    codec: bool,
}

/// The weight arguments that follow the inputs of `setup` or `synthesize`, in order.
fn bindings(config: &Config, entry: &str) -> Result<Vec<Binding>> {
    let key = match entry {
        "setup" => "setup".to_owned(),
        "synthesize" => format!("synthesize-{}", config.layers),
        _ => bail!("unknown Phonon entry {entry}"),
    };
    serde_json::from_str::<Bindings>(include_str!("weights.json"))?
        .remove(&key)
        .with_context(|| format!("missing generated Phonon bindings for {key}"))
}

type Bindings = BTreeMap<String, Vec<Binding>>;

/// Validate the catalog voice tensor and return the number of conditioning frames.
pub fn voice_frames(shape: &[usize]) -> Result<usize> {
    let [1, VOICE_CHANNELS, frames] = *shape else {
        bail!("expected speaker_wavs with shape [1, {VOICE_CHANNELS}, frames]");
    };
    text_limit(frames)?;
    Ok(frames)
}

/// Token IDs and spoken word count for one utterance.
pub struct Prompt {
    pub ids: Vec<u64>,
    pub words: usize,
}

impl Prompt {
    fn tokenize(tokenizer: &Tokenizer, text: &str) -> Result<Encoding> {
        let text = text.trim();
        ensure!(!text.is_empty(), "text must contain a spoken prompt");
        let encoded = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
        let ids = encoded.get_ids();
        ensure!(!ids.is_empty(), "text produces no tokens");
        ensure!(
            ids.iter().all(|id| !(1..=6).contains(id) && *id < 4001),
            "text contains a reserved Phonon token"
        );
        Ok(encoded)
    }

    fn from_encoding(tokenizer: &Tokenizer, encoded: &Encoding) -> Result<Self> {
        let ids = encoded.get_ids();
        ensure!(ids.len() < CONTEXT, "text exceeds Phonon's context window");
        let normalized = tokenizer.decode(ids, true).map_err(anyhow::Error::msg)?;
        let words = normalized.split_whitespace().count();
        ensure!(words > 0, "text produces no spoken words");
        Ok(Self {
            ids: ids.iter().map(|&x| u64::from(x)).collect(),
            words,
        })
    }

    /// Split text into utterances of at most `UTTERANCE_TOKENS` tokens.
    pub fn split(tokenizer: &Tokenizer, text: &str) -> Result<Vec<Self>> {
        let text = text.trim();
        let encoded = Self::tokenize(tokenizer, text)?;
        if encoded.len() <= UTTERANCE_TOKENS {
            return Ok(vec![Self::from_encoding(tokenizer, &encoded)?]);
        }

        let offsets = encoded.get_offsets();
        let mut prompts = Vec::new();
        let (mut first, mut start) = (0, 0);
        while offsets.len() - first > UTTERANCE_TOKENS {
            // Prefer the latest sentence end, then a clause or word boundary.
            // Use source offsets so model normalization runs again for each chunk.
            let (next, end) = (first + 1..=first + UTTERANCE_TOKENS)
                .filter_map(|next| {
                    let end = offsets[next - 1].1;
                    (end > start
                        && end < text.len()
                        && end <= offsets[next].0
                        && text.is_char_boundary(end))
                    .then_some((next, end))
                })
                .max_by_key(|&(next, end)| (boundary_rank(text, end), next))
                .context("could not split Phonon text at a token boundary")?;
            let chunk = Self::tokenize(tokenizer, &text[start..end])?;
            prompts.push(Self::from_encoding(tokenizer, &chunk)?);
            (first, start) = (next, end);
        }
        let chunk = Self::tokenize(tokenizer, &text[start..])?;
        prompts.push(Self::from_encoding(tokenizer, &chunk)?);
        Ok(prompts)
    }
}

fn boundary_rank(text: &str, end: usize) -> u8 {
    let (left, right) = text.split_at(end);
    let left = left.trim_end();
    if right.starts_with(['.', '!', '?', '…', ',', ';', ':', '"', '”', '»', ')', ']']) {
        return 0;
    }
    let punctuation = left.trim_end_matches(['"', '\'', '”', '’', '»', ')', ']']);
    let mut chars = punctuation.chars().rev();
    let mark = chars.next();
    let decimal = matches!(mark, Some('.' | ','))
        && chars.next().is_some_and(|c| c.is_ascii_digit())
        && right.starts_with(|c: char| c.is_ascii_digit());
    match mark {
        Some('.' | '!' | '?' | '…') if !decimal => 3,
        Some(',' | ';' | ':') if !decimal => 2,
        _ if left.len() < end || right.starts_with(char::is_whitespace) => 1,
        _ => 0,
    }
}

pub fn read_tokenizer(dir: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(dir.join(TOKENIZER))
        .map_err(anyhow::Error::msg)
        .context("loading Phonon tokenizer")
}

/// The checkpoint files of the model and codec.
pub const MODEL_FILE: &str = "model/model.safetensors";
pub const CODEC_FILE: &str = "codec/model.safetensors";
/// A voice file's conditioning tensor.
const SPEAKER: &str = "speaker_wavs";

/// Phonon speech synthesis with catalog voices and the Mimi decoder. The
/// program is the same for every voice; each plan reads its voice's tensor.
pub struct Phonon {
    tokenizer: Tokenizer,
    program: Program,
    setup: Vec<Arg>,
    synth: Vec<Arg>,
    latents: [Arg; 2],
    voices: BTreeMap<String, String>,
    seed: u64,
}

impl Phonon {
    /// Read the checkpoint in `layout`; `tensors` describes its model and
    /// codec files. `seed` fixes the sampling of every utterance.
    pub fn open(layout: &Layout, tensors: &impl Tensors, seed: u64) -> harness::Result<Self> {
        let config = Config::read(&layout.model, &layout.codec)?;
        let tokenizer = read_tokenizer(&layout.model)?;
        let path = layout.voices.join(VOICE_CATALOG);
        let voices = catalog(
            &std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?,
        )?;
        let built = preparation::build(&config, |codec, name, shape| {
            let file = if codec { CODEC_FILE } else { MODEL_FILE };
            let dtype = tensors.tensor(file, name, shape)?;
            let offset = usize::try_from(tensors.stored(file, name)?.offset)?;
            let tensor = Tensor {
                file: file.into(),
                name: name.into(),
            };
            Ok((tensor, dtype, offset))
        })?;
        let operand = |operand: Operand<Tensor>| match operand {
            Operand::Asset(tensor) => Arg::Tensor(tensor),
            Operand::Prepared(i) => Arg::Slot(format!("weight-{i}")),
        };
        let setup = Call {
            entry: preparation::WEIGHT_ENTRY.into(),
            args: built.raw.into_iter().map(Arg::Tensor).collect(),
            bind: (0..built.outputs)
                .map(|i| Some(format!("weight-{i}")))
                .collect(),
        };
        Ok(Self {
            tokenizer,
            program: Program {
                source: built.source,
                setup: vec![setup],
            },
            setup: built.setup.into_iter().map(operand).collect(),
            synth: built.synth.into_iter().map(operand).collect(),
            latents: built.latents.map(operand),
            voices,
            seed,
        })
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    /// The checkpoint tensors every plan passes, for executors that keep
    /// them resident across requests.
    pub fn weights(&self) -> impl Iterator<Item = &Tensor> {
        (self.setup.iter().chain(&self.synth).chain(&self.latents)).filter_map(|arg| match arg {
            Arg::Tensor(tensor) => Some(tensor),
            _ => None,
        })
    }
    /// The file of the catalog voice `name`; `default` is [`DEFAULT_VOICE`].
    pub fn voice(&self, name: &str) -> harness::Result<&str> {
        let name = if name == "default" {
            DEFAULT_VOICE
        } else {
            name
        };
        self.voices
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| Error::UnknownVoice(name.to_owned()))
    }

    /// The text as utterances in one voice, conditioned once. `tensors`
    /// describes the voice's file.
    pub fn plan(&self, request: Speak<'_>, tensors: &impl Tensors) -> harness::Result<Plan> {
        if request.speed != 1. {
            return Err(Error::Usage("this speech model supports speed 1 only"));
        }
        let file = self.voice(request.voice)?;
        let voice = Tensor {
            file: file.into(),
            name: SPEAKER.into(),
        };
        let stored = tensors.stored(file, SPEAKER)?;
        let frames = voice_frames(&stored.shape)? as u64;
        let prompts = Prompt::split(&self.tokenizer, request.text)?;
        let slot = |name: &str| Arg::Slot(name.into());
        let mut plan = Plan::default();
        let speaker = match stored.dtype {
            safetensors::Dtype::BF16 => Arg::Tensor(voice),
            safetensors::Dtype::F32 => {
                plan.calls.push(Call {
                    entry: preparation::VOICE_ENTRY.into(),
                    args: vec![Arg::Tensor(voice)],
                    bind: vec![Some("speaker".into())],
                });
                slot("speaker")
            }
            _ => return Err(Error::Usage("unsupported Phonon voice storage")),
        };
        let mut args = vec![speaker, Arg::U64(frames)];
        args.extend(self.setup.iter().cloned());
        plan.calls.push(Call {
            entry: "phonon.setup".into(),
            args,
            bind: ["voice", "cond", "bos", "time"]
                .map(|name| Some(name.into()))
                .into_iter()
                .chain([None])
                .collect(),
        });
        for (i, prompt) in prompts.into_iter().enumerate() {
            let (ids, waveform, result) = (
                format!("ids-{i:02}"),
                format!("waveform-{i:02}"),
                format!("result-{i:02}"),
            );
            let tokens = prompt.ids.len();
            let [std, mean] = self.latents.clone();
            let mut args = vec![
                Arg::Input(ids.clone()),
                slot("voice"),
                slot("bos"),
                slot("cond"),
                slot("time"),
                Arg::Zeroed(SCRATCH as u64 * 4),
                std,
                mean,
                Arg::U64(frames),
                Arg::U64(tokens as u64),
                Arg::U64(prompt.words as u64),
                Arg::U64(self.seed),
                Arg::U64(i as u64),
            ];
            args.extend(self.synth.iter().cloned());
            plan.calls.push(Call {
                entry: "phonon.synthesize".into(),
                args,
                bind: vec![Some(waveform.clone()), Some(result.clone())],
            });
            plan.inputs.push(Buffer {
                name: ids,
                data: Data::U64(prompt.ids),
            });
            plan.outputs.extend([
                Output {
                    slot: result,
                    max_bytes: 16,
                },
                Output {
                    slot: waveform,
                    max_bytes: waveform_samples(tokens) as u64 * 4,
                },
            ]);
        }
        Ok(plan)
    }

    /// The utterances of a plan's outputs in order, separated by short pauses.
    pub fn decode(&self, outputs: &[(&str, &[u8])]) -> harness::Result<Audio> {
        let utterances = outputs.len() / 2;
        if utterances == 0 || outputs.len() != utterances * 2 {
            return Err(Error::InvalidOutput(
                "expected a waveform and result per utterance",
            ));
        }
        let output = |name: String| {
            outputs
                .iter()
                .find(|(slot, _)| *slot == name)
                .map(|(_, bytes)| *bytes)
                .ok_or(Error::InvalidOutput("missing speech output"))
        };
        let mut samples = Vec::new();
        for i in 0..utterances {
            let (result, []) = output(format!("result-{i:02}"))?.as_chunks::<8>() else {
                return Err(Error::InvalidOutput("invalid speech result descriptor"));
            };
            let result: Vec<u64> = result.iter().map(|b| u64::from_le_bytes(*b)).collect();
            let (waveform, []) = output(format!("waveform-{i:02}"))?.as_chunks::<4>() else {
                return Err(Error::InvalidOutput("waveform is not whole F32 samples"));
            };
            let waveform = waveform.iter().copied().map(f32::from_le_bytes).collect();
            if i > 0 {
                samples.resize(samples.len() + PAUSE_SAMPLES, 0.);
            }
            samples.extend(decode_utterance(&result, waveform)?);
        }
        Ok(Audio {
            samples,
            sample_rate: SAMPLE_RATE,
        })
    }
}

/// The samples of one `phonon.synthesize` result. The descriptor is
/// `[sample_count, status]`, and only status 0 carries audio.
pub fn decode_utterance(descriptor: &[u64], mut samples: Vec<f32>) -> harness::Result<Vec<f32>> {
    let [sample_count, status] = descriptor else {
        return Err(Error::InvalidOutput("invalid Phonon result descriptor"));
    };
    match status {
        0 => {}
        1 => {
            return Err(Error::InvalidOutput(
                "text and audio frame budget exceed Phonon's context window",
            ));
        }
        2 => {
            return Err(Error::InvalidOutput(
                "Phonon produced an invalid end-of-speech score",
            ));
        }
        _ => return Err(Error::InvalidOutput("invalid Phonon generation status")),
    }
    let valid = usize::try_from(*sample_count).unwrap_or(usize::MAX);
    if valid == 0 || valid > samples.len() {
        return Err(Error::InvalidOutput("invalid Phonon sample count"));
    }
    samples.truncate(valid);
    if !samples.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidOutput("Mimi produced non-finite audio"));
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIGS: [Config; 2] = [
        Config {
            layers: 6,
            source: include_str!("../catena/phonon-6.hex"),
        },
        Config {
            layers: 9,
            source: include_str!("../catena/phonon-9.hex"),
        },
    ];

    #[test]
    fn voice_and_waveform_budgets() -> Result<()> {
        assert_eq!(text_limit(125)?, 1556);
        assert_eq!(text_limit(8135)?, 6);
        for frames in [0, 8161, CONTEXT] {
            assert!(text_limit(frames).is_err());
        }
        assert_eq!(waveform_samples(50), 234 * FRAME_SAMPLES);
        assert_eq!(voice_frames(&[1, 512, 250])?, 250);
        assert!(voice_frames(&[1, 512, 0]).is_err());
        assert!(voice_frames(&[1, 256, 250]).is_err());
        Ok(())
    }

    #[test]
    fn bindings_match_entry_signatures() -> Result<()> {
        for (config, synthesize) in CONFIGS.iter().zip([154, 178]) {
            let source = bundle(config);
            for (entry, inputs, count) in [("setup", 1, 17), ("synthesize", 8, synthesize)] {
                let bindings = bindings(config, entry)?;
                assert_eq!(bindings.len(), count);
                // Model arguments are single unpacked tensors.
                assert!(
                    bindings
                        .iter()
                        .all(|b| b.codec || (b.names.len() == 1 && b.packing.is_none()))
                );
                let signature = source
                    .lines()
                    .find(|line| line.starts_with(&format!("(def program phonon.{entry} ")))
                    .and_then(|line| line.split(" -> ").next())
                    .context("missing entry")?;
                assert_eq!(
                    signature.matches("((cap.ref mem) val)").count(),
                    inputs + count
                );
            }
            assert!(bindings(config, "decode").is_err());
        }
        Ok(())
    }

    #[test]
    fn catalog_and_result_validation() -> Result<()> {
        let a = "{\"name\":\"A\",\"filename\":\"a.safetensors\"}\n\n";
        assert_eq!(catalog(a)?["A"], "voices/a.safetensors");
        let b = "{\"name\":\"B\",\"filename\":\"b.bin\"}";
        assert!(catalog(&format!("{a}{b}")).is_err());
        assert!(catalog(&format!("{a}{a}")).is_err());

        assert_eq!(decode_utterance(&[2, 0], vec![0.5, -0.5, 9.])?, [0.5, -0.5]);
        for descriptor in [&[2, 1][..], &[2, 2], &[2, 3], &[0, 0], &[4, 0], &[2]] {
            assert!(decode_utterance(descriptor, vec![0.; 3]).is_err());
        }
        assert!(decode_utterance(&[1, 0], vec![f32::NAN]).is_err());
        Ok(())
    }

    /// A Phonon with voices `Easton` (`one`) and `Zoey` (`two`) and no weights.
    fn stub() -> Result<Phonon> {
        let tokenizer = Tokenizer::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/whisper-mini/tokenizer.json"
        ))
        .map_err(anyhow::Error::msg)?;
        Ok(Phonon {
            tokenizer,
            program: Program {
                source: String::new(),
                setup: vec![],
            },
            setup: vec![],
            synth: vec![],
            latents: [Arg::Slot("std".into()), Arg::Slot("mean".into())],
            voices: catalog(
                "{\"name\":\"Easton\",\"filename\":\"one.safetensors\"}\n\
                 {\"name\":\"Zoey\",\"filename\":\"two.safetensors\"}",
            )?,
            seed: 0,
        })
    }

    #[test]
    fn voices_choose_their_preparation() -> Result<()> {
        /// Voice `one` is F32 with 3 frames, `two` BF16 with 5.
        struct Voices;
        impl Tensors for Voices {
            fn tensor(&self, _: &str, _: &str, _: &[usize]) -> Result<safetensors::Dtype> {
                bail!("plans read only voices")
            }
            fn stored(&self, file: &str, _: &str) -> Result<harness::Stored> {
                let (dtype, frames) = match file {
                    "voices/one.safetensors" => (safetensors::Dtype::F32, 3),
                    "voices/two.safetensors" => (safetensors::Dtype::BF16, 5),
                    _ => bail!("no {file}"),
                };
                Ok(harness::Stored {
                    dtype,
                    shape: vec![1, VOICE_CHANNELS, frames],
                    offset: 0,
                })
            }
        }
        let phonon = stub()?;
        let speak = |voice, speed| Speak {
            text: "hi",
            voice,
            speed,
        };
        let voice = |file: &str| {
            Arg::Tensor(Tensor {
                file: file.into(),
                name: SPEAKER.into(),
            })
        };
        let weight = Tensor {
            file: MODEL_FILE.into(),
            name: "w".into(),
        };
        let phonon = Phonon {
            synth: vec![Arg::Tensor(weight.clone()), Arg::Slot("weight-0".into())],
            ..phonon
        };
        assert_eq!(phonon.weights().collect::<Vec<_>>(), [&weight]);
        let first = phonon.plan(speak("default", 1.), &Voices)?;
        assert_eq!(first.calls[0].entry, preparation::VOICE_ENTRY);
        assert_eq!(first.calls[0].args, [voice("voices/one.safetensors")]);
        assert_eq!(
            first.calls[1].args[..2],
            [Arg::Slot("speaker".into()), Arg::U64(3)]
        );
        let second = phonon.plan(speak("Zoey", 1.), &Voices)?;
        assert_eq!(second.calls[0].entry, "phonon.setup");
        assert_eq!(
            second.calls[0].args[..2],
            [voice("voices/two.safetensors"), Arg::U64(5)]
        );
        assert_eq!(second.inputs.len(), 1);
        assert_eq!(second.outputs.len(), 2);
        assert!(matches!(
            phonon.plan(speak("Nobody", 1.), &Voices),
            Err(Error::UnknownVoice(name)) if name == "Nobody"
        ));
        assert!(matches!(
            phonon.plan(speak("Zoey", 2.), &Voices),
            Err(Error::Usage(_))
        ));
        Ok(())
    }

    #[test]
    fn utterances_are_joined_by_pauses() -> Result<()> {
        let phonon = stub()?;
        // The result and waveform bytes of each utterance.
        let bytes = |utterances: &[(&[f32], u64, u64)]| -> Vec<(String, Vec<u8>)> {
            let mut outputs = Vec::new();
            for (i, (samples, count, status)) in utterances.iter().enumerate() {
                let result = [count.to_le_bytes(), status.to_le_bytes()].concat();
                let waveform = samples.iter().flat_map(|x| x.to_le_bytes()).collect();
                outputs.push((format!("result-{i:02}"), result));
                outputs.push((format!("waveform-{i:02}"), waveform));
            }
            outputs
        };
        let decode = |outputs: &[(String, Vec<u8>)]| {
            let outputs: Vec<_> = outputs
                .iter()
                .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
                .collect();
            phonon.decode(&outputs)
        };
        let audio = decode(&bytes(&[(&[0.5, 0.25, 9.], 2, 0), (&[-0.5], 1, 0)]))?;
        assert_eq!(audio.sample_rate, SAMPLE_RATE);
        let mut expected = vec![0.5, 0.25];
        expected.resize(2 + PAUSE_SAMPLES, 0.);
        expected.push(-0.5);
        assert_eq!(audio.samples, expected);
        for invalid in [
            bytes(&[]),
            bytes(&[(&[0.5], 1, 1)]),
            bytes(&[(&[0.5], 2, 0)]),
            bytes(&[(&[f32::NAN], 1, 0)]),
        ] {
            assert!(decode(&invalid).is_err());
        }
        for (output, extra) in [(0, 8), (1, 1)] {
            let mut ragged = bytes(&[(&[0.5], 1, 0)]);
            let bytes = &mut ragged[output].1;
            bytes.resize(bytes.len() + extra, 0);
            assert!(decode(&ragged).is_err(), "{output}");
        }
        let mut missing = bytes(&[(&[0.5], 1, 0), (&[0.5], 1, 0)]);
        missing.remove(2);
        assert!(decode(&missing).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the three cached Gradium repositories"]
    fn cached_assets_and_prompt() -> Result<()> {
        let layout = Layout::resolve(DEFAULT_MODEL)?;
        let checkpoint = layout.checkpoint();
        let phonon = Phonon::open(&layout, &checkpoint, 0)?;
        let voice = phonon.voice("default")?.to_owned();
        layout.fetch(&voice)?;
        let plan = phonon.plan(
            Speak {
                text: "Hello from Phonon.",
                voice: "default",
                speed: 1.,
            },
            &checkpoint,
        )?;
        let setup = plan.calls.iter().find(|call| call.entry == "phonon.setup");
        assert!(
            setup
                .context("missing setup")?
                .args
                .contains(&Arg::U64(125))
        );
        assert!(matches!(
            phonon.plan(
                Speak {
                    text: "Hello",
                    voice: "Nobody",
                    speed: 1.,
                },
                &checkpoint,
            ),
            Err(Error::UnknownVoice(_))
        ));
        let tokenizer = read_tokenizer(&layout.model)?;
        let prompts = Prompt::split(&tokenizer, " Hello from Phonon. ")?;
        let [prompt] = prompts.as_slice() else {
            bail!("short text should produce one utterance");
        };
        assert_eq!(prompt.ids, [3248, 744, 949, 1286, 697, 860, 663]);
        assert_eq!(prompt.words, 3);
        assert_eq!(
            Prompt::split(&tokenizer, "This is a longer sentence")?[0].words,
            5
        );
        assert!(Prompt::split(&tokenizer, "   ").is_err());
        assert!(Prompt::split(&tokenizer, "Hello <|audio_bos|>").is_err());
        let long = "Hello from Phonon. ".repeat(1_500);
        let utterances = Prompt::split(&tokenizer, &long)?;
        assert_eq!(
            utterances.iter().map(|prompt| prompt.words).sum::<usize>(),
            4_500
        );
        assert!(
            utterances
                .iter()
                .all(|prompt| prompt.ids.len() <= UTTERANCE_TOKENS)
        );
        let long_clause = "bonjour ".repeat(100);
        let utterances = Prompt::split(&tokenizer, &long_clause)?;
        assert!(utterances.len() > 1);
        assert_eq!(
            utterances.iter().map(|prompt| prompt.words).sum::<usize>(),
            100
        );
        Ok(())
    }

    #[test]
    #[ignore = "compiles both Phonon backbones for HIP and CUDA"]
    fn synthesis_compiles_without_host_reads() -> Result<()> {
        use crate::catena;
        use catena_lang::runtime::GpuDialect;
        for config in CONFIGS {
            let program = preparation::build(&config, |codec, _, _| {
                // Exercise the halfword copy for unaligned backbone tensors and
                // the codec's BF16 widening and convolution permutations.
                let offset = if codec { 0 } else { 2 };
                Ok(((), safetensors::Dtype::BF16, offset))
            })?;
            for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
                let module =
                    catena::compile_sources(catena::runtime_sources(&program.source), dialect)?;
                assert!(!module.source.contains("= catena_host_read("));
            }
        }
        Ok(())
    }
}
