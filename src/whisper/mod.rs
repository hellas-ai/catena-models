pub mod audio;
pub mod graph;
pub mod hub;
mod kernels;
pub mod setup;
use crate::{
    harness::{
        self, Arg, Buffer, Call, Data, Output, Plan, Program, Tensor, Tensors, Transcribe,
        Transcript,
    },
    weights::{Weights, preparation::Binding},
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

/// What a request may ask for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Expected input sample rate.
    pub sample_rate: u32,
    /// Most input samples one request may give.
    pub max_samples: usize,
    /// Most tokens one request may generate.
    pub max_tokens: usize,
    /// Language codes a request may name.
    pub languages: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub d_model: usize,
    pub num_mel_bins: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_ffn_dim: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub vocab_size: usize,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub activation_function: String,
    #[serde(default)]
    pub scale_embedding: bool,
    tie_word_embeddings: Option<bool>,
}
impl Config {
    pub fn read(dir: &Path) -> Result<Self> {
        let c: Self = read_json(&dir.join("config.json"))?;
        c.validate()?;
        Ok(c)
    }
    pub fn validate(&self) -> Result<()> {
        // Whisper predicts with its token embedding. Checkpoint formats may
        // repeat that tied tensor in proj_out.weight. Only the embedding is used.
        ensure!(
            self.tie_word_embeddings != Some(false),
            "untied Whisper output weights are unsupported"
        );
        ensure!(
            self.model_type == "whisper"
                && self.d_model > 0
                && self.d_model.is_multiple_of(2)
                && self.num_mel_bins == 80
                && self.encoder_layers > 0
                && self.decoder_layers > 0
                && self.encoder_attention_heads > 0
                && self.encoder_attention_heads == self.decoder_attention_heads
                && self.d_model.is_multiple_of(self.encoder_attention_heads)
                && self.encoder_ffn_dim > 0
                && self.encoder_ffn_dim.is_multiple_of(2)
                && self.encoder_ffn_dim == self.decoder_ffn_dim
                && self.max_source_positions == 1500
                && self.max_target_positions > 4
                && self.vocab_size > 0
                && self.activation_function == "gelu"
                && !self.scale_embedding,
            "expected an 80-mel Whisper model with matching encoder/decoder head and FFN dimensions, GELU, and a 1500-position encoder (128-mel large-v3 models are unsupported)"
        );
        ensure!(
            (self.decoder_start_token_id as usize) < self.vocab_size
                && (self.eos_token_id as usize) < self.vocab_size,
            "invalid special token IDs"
        );
        Ok(())
    }
}
use crate::hfhub::read_json;
/// The token metadata of `generation_config.json`.
#[derive(Deserialize)]
pub struct Generation {
    pub lang_to_id: BTreeMap<String, u32>,
    pub task_to_id: BTreeMap<String, u32>,
    pub no_timestamps_token_id: u32,
    #[serde(default)]
    suppress_tokens: Vec<u32>,
    #[serde(default)]
    begin_suppress_tokens: Vec<u32>,
}
impl Generation {
    pub fn read(dir: &Path, config: &Config) -> Result<Self> {
        let generation: Self = read_json(dir.join("generation_config.json"))?;
        generation.validate(config)?;
        Ok(generation)
    }
    fn validate(&self, config: &Config) -> Result<()> {
        ensure!(
            !self.lang_to_id.is_empty(),
            "checkpoint has no language tokens"
        );
        ensure!(
            self.lang_to_id
                .values()
                .chain(self.task_to_id.values())
                .chain(self.suppress_tokens.iter())
                .chain(self.begin_suppress_tokens.iter())
                .chain(std::iter::once(&self.no_timestamps_token_id))
                .all(|id| (*id as usize) < config.vocab_size),
            "generation config contains out-of-range tokens"
        );
        ensure!(
            self.task_to_id.contains_key("transcribe"),
            "missing transcribe task token"
        );
        Ok(())
    }
    /// The F32 language, text and first-token masks of `whisper.transcribe`.
    pub fn masks(&self, vocab: usize, eos: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut language = vec![f32::NEG_INFINITY; vocab];
        for &id in self.lang_to_id.values() {
            language[id as usize] = 0.;
        }
        let mut text = vec![0.; vocab];
        for v in text.iter_mut().skip(eos as usize + 1) {
            *v = f32::NEG_INFINITY;
        }
        for &id in &self.suppress_tokens {
            text[id as usize] = f32::NEG_INFINITY;
        }
        let mut begin = vec![0.; vocab];
        for &id in &self.begin_suppress_tokens {
            begin[id as usize] = f32::NEG_INFINITY;
        }
        (language, text, begin)
    }
}

/// The checkpoint tensors of the Whisper entries and their shapes. All are
/// used as BF16. The `graph::*_names` functions give each argument order.
fn weight_shapes(c: &Config) -> Vec<(String, Vec<usize>)> {
    let d = c.d_model;
    let ff = c.encoder_ffn_dim;
    let mut shapes = Vec::new();
    for (n, shape) in [
        ("model.encoder.conv1.weight", vec![d, c.num_mel_bins, 3]),
        ("model.encoder.conv1.bias", vec![d]),
        ("model.encoder.conv2.weight", vec![d, d, 3]),
        ("model.encoder.conv2.bias", vec![d]),
        (
            "model.encoder.embed_positions.weight",
            vec![c.max_source_positions, d],
        ),
        ("model.decoder.embed_tokens.weight", vec![c.vocab_size, d]),
        (
            "model.decoder.embed_positions.weight",
            vec![c.max_target_positions, d],
        ),
    ] {
        shapes.push((n.to_owned(), shape));
    }
    for kind in ["encoder", "decoder"] {
        for suffix in ["weight", "bias"] {
            shapes.push((format!("model.{kind}.layer_norm.{suffix}"), vec![d]));
        }
        let layers = if kind == "encoder" {
            c.encoder_layers
        } else {
            c.decoder_layers
        };
        for l in 0..layers {
            let mut names = graph::layer_names(kind, l, graph::ATTN);
            names.extend(graph::layer_names(kind, l, graph::FF));
            if kind == "decoder" {
                names.extend(graph::layer_names(kind, l, graph::CROSS));
                names.extend(graph::layer_names(
                    kind,
                    l,
                    &[
                        "encoder_attn.k_proj.weight",
                        "encoder_attn.v_proj.weight",
                        "encoder_attn.v_proj.bias",
                    ],
                ));
            }
            for name in names {
                let shape = if name.ends_with("fc1.weight") {
                    vec![ff, d]
                } else if name.ends_with("fc2.weight") {
                    vec![d, ff]
                } else if name.ends_with("fc1.bias") {
                    vec![ff]
                } else if name.ends_with("bias") || name.contains("layer_norm") {
                    vec![d]
                } else {
                    vec![d, d]
                };
                shapes.push((name, shape));
            }
        }
    }
    shapes
}
/// Inspect the checkpoint's inference layout without reading tensor values.
pub fn validate_weights(w: &Weights, c: &Config) -> Result<()> {
    for (name, shape) in weight_shapes(c) {
        w.validate(&name, &shape)?;
    }
    Ok(())
}

/// The checkpoint file holding every weight.
const WEIGHTS: &str = "model.safetensors";
/// The result header and generated tokens of `whisper.transcribe`.
pub const OUTPUT: &str = "transcription";
/// Debug captures: the BF16 encoder output and each step's BF16 logits.
pub const ENCODER: &str = "encoder";
pub const LOGITS: &str = "logits";

/// Whisper transcription of up to 30 seconds of 16 kHz audio.
pub struct Whisper {
    config: Config,
    generation: Generation,
    tokenizer: tokenizers::Tokenizer,
    program: Program,
    /// The weight arguments of `whisper.transcribe`, in entry order.
    weights: Vec<Arg>,
    limits: Limits,
    debug: bool,
}
impl Whisper {
    pub fn config(&self) -> &Config {
        &self.config
    }
    fn output_bytes(&self) -> u64 {
        (self.config.max_target_positions as u64 - 1) * 8
    }

    /// Read the checkpoint in `dir`; `tensors` describes its weights. With
    /// `debug`, plans also return the encoder output and each step's logits.
    pub fn open(dir: &Path, tensors: &impl Tensors, debug: bool) -> harness::Result<Self> {
        let config = Config::read(dir)?;
        let generation = Generation::read(dir, &config)?;
        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(harness::Error::Tokenizer)?;
        if tokenizer.get_vocab_size(true) != config.vocab_size {
            return Err(anyhow::anyhow!("tokenizer vocabulary does not match model").into());
        }
        let program = setup::program(&config, debug, |name, shape| {
            let tensor = Tensor {
                file: WEIGHTS.into(),
                name: name.into(),
            };
            Ok((tensor, tensors.tensor(WEIGHTS, name, shape)?))
        })?;
        // Setup results are bound to slots that stand in for the cast weights.
        let slot = |i| format!("weight-{i}");
        let setup = (!program.inputs.is_empty())
            .then(|| Call {
                entry: setup::ENTRY.into(),
                bind: (0..program.inputs.len()).map(|i| Some(slot(i))).collect(),
                args: program.inputs.into_iter().map(Arg::Tensor).collect(),
            })
            .into_iter()
            .collect();
        let weights = program
            .weights
            .into_iter()
            .map(|w| match w {
                Binding::Asset(tensor) => Arg::Tensor(tensor),
                Binding::Prepared(i) => Arg::Slot(slot(i)),
            })
            .collect();
        let limits = Limits {
            sample_rate: audio::RATE,
            max_samples: audio::SAMPLES,
            // The decoder prompt takes four positions.
            max_tokens: config.max_target_positions - 4,
            languages: generation
                .lang_to_id
                .keys()
                .map(|token| {
                    token
                        .trim_start_matches("<|")
                        .trim_end_matches("|>")
                        .to_owned()
                })
                .collect(),
        };
        Ok(Self {
            config,
            generation,
            tokenizer,
            program: Program {
                source: program.source,
                setup,
            },
            weights,
            limits,
            debug,
        })
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    pub fn limits(&self) -> &Limits {
        &self.limits
    }
    pub fn plan(&self, request: Transcribe<'_>) -> harness::Result<Plan> {
        let Transcribe {
            samples,
            language,
            max_tokens,
        } = request;
        if max_tokens == 0 || max_tokens > self.limits.max_tokens {
            return Err(harness::Error::MaxTokens {
                requested: max_tokens,
                max: self.limits.max_tokens,
            });
        }
        if samples.len() > audio::SAMPLES {
            return Err(harness::Error::TooLong {
                len: samples.len(),
                max: audio::SAMPLES,
            });
        }
        // Zero asks the model to detect the language.
        let language = match language {
            Some(code) => *self
                .generation
                .lang_to_id
                .get(&format!("<|{code}|>"))
                .ok_or_else(|| harness::Error::UnknownLanguage(code.to_owned()))?,
            None => 0,
        };
        let (language_mask, text_mask, begin_mask) = self
            .generation
            .masks(self.config.vocab_size, self.config.eos_token_id);
        let inputs = [
            ("begin-mask", begin_mask),
            ("features", audio::log_mel(samples)?),
            ("language-mask", language_mask),
            ("text-mask", text_mask),
        ]
        .map(|(name, values)| Buffer {
            name: name.into(),
            data: Data::F32(values),
        })
        .into();
        let input = |name: &str| Arg::Input(name.into());
        let mut args = vec![
            input("features"),
            Arg::U64(max_tokens as u64),
            Arg::U64(language.into()),
            Arg::U64(self.config.decoder_start_token_id.into()),
            Arg::U64(self.generation.task_to_id["transcribe"].into()),
            Arg::U64(self.generation.no_timestamps_token_id.into()),
            Arg::U64(self.config.eos_token_id.into()),
            input("language-mask"),
            input("text-mask"),
            input("begin-mask"),
        ];
        args.extend_from_slice(&self.weights);
        let mut outputs = vec![Output {
            slot: OUTPUT.into(),
            max_bytes: self.output_bytes(),
        }];
        if self.debug {
            let bf16 = |count: usize| count as u64 * 2;
            outputs.extend([
                Output {
                    slot: ENCODER.into(),
                    max_bytes: bf16(self.config.max_source_positions * self.config.d_model),
                },
                Output {
                    slot: LOGITS.into(),
                    max_bytes: bf16(self.limits.max_tokens * self.config.vocab_size),
                },
            ]);
        }
        Ok(Plan {
            inputs,
            calls: vec![Call {
                entry: "whisper.transcribe".into(),
                args,
                bind: outputs.iter().map(|o| Some(o.slot.clone())).collect(),
            }],
            outputs,
            ..Plan::default()
        })
    }
    /// The result header is the token count, detected language token and
    /// status (0: token limit, 1: finished, 2: invalid logits), then tokens.
    pub fn decode(&self, outputs: &[(&str, &[u8])]) -> harness::Result<Transcript> {
        let invalid = harness::Error::InvalidOutput;
        let bytes = harness::output(outputs, OUTPUT)?;
        if bytes.len() as u64 != self.output_bytes() {
            return Err(invalid("wrong transcription size"));
        }
        let values: Vec<_> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect();
        let (count, language, status) = (values[0], values[1], values[2]);
        match status {
            0 => return Err(harness::Error::TokenLimit),
            1 => {}
            _ => return Err(harness::Error::NonfiniteLogits),
        }
        let tokens = usize::try_from(count)
            .ok()
            .and_then(|count| values[3..].get(..count))
            .ok_or(invalid("token count exceeds the result"))?
            .iter()
            .map(|&id| {
                u32::try_from(id)
                    .ok()
                    .filter(|&id| (id as usize) < self.config.vocab_size)
                    .ok_or(invalid("token exceeds the vocabulary"))
            })
            .collect::<harness::Result<Vec<_>>>()?;
        let language = self
            .generation
            .lang_to_id
            .iter()
            .find(|(_, id)| u64::from(**id) == language)
            .map(|(token, _)| {
                token
                    .trim_start_matches("<|")
                    .trim_end_matches("|>")
                    .to_owned()
            })
            .ok_or(invalid("unknown detected language"))?;
        let text = self
            .tokenizer
            .decode(&tokens, true)
            .map_err(harness::Error::Tokenizer)?
            .trim()
            .to_owned();
        Ok(Transcript {
            text,
            tokens,
            language,
        })
    }
}
pub fn dump_f32(dir: Option<&Path>, name: &str, values: &[f32], shape: &[usize]) -> Result<()> {
    if let Some(dir) = dir {
        std::fs::create_dir_all(dir)?;
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{name}.f32")), bytes)?;
        std::fs::write(
            dir.join(format!("{name}.shape.json")),
            serde_json::to_vec(shape)?,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    fn generation() -> Generation {
        Generation {
            lang_to_id: BTreeMap::from([("<|en|>".into(), 5), ("<|fr|>".into(), 6)]),
            task_to_id: BTreeMap::new(),
            no_timestamps_token_id: 7,
            suppress_tokens: vec![1],
            begin_suppress_tokens: vec![4],
        }
    }
    #[test]
    fn nonlearned_generation_masks() {
        let (language, text, begin) = generation().masks(8, 4);
        assert_eq!(&language[5..7], &[0., 0.]);
        assert!(language[..5].iter().all(|v| *v == f32::NEG_INFINITY));
        assert_eq!(text[2], 0.);
        assert_eq!(text[1], f32::NEG_INFINITY);
        assert!(text[5..].iter().all(|v| *v == f32::NEG_INFINITY));
        assert_eq!(begin[4], f32::NEG_INFINITY);
    }
    #[test]
    fn bf16_rounds_ties_to_even() {
        assert_eq!(
            crate::weights::bf16(&[f32::from_bits(0x3f808000), f32::from_bits(0x3f818000)]),
            [0x3f80, 0x3f82]
        );
    }

    fn tiny() -> Result<Config> {
        Ok(serde_json::from_value(serde_json::json!({
            "model_type": "whisper", "d_model": 384, "num_mel_bins": 80,
            "encoder_layers": 4, "decoder_layers": 4,
            "encoder_attention_heads": 6, "decoder_attention_heads": 6,
            "encoder_ffn_dim": 1536, "decoder_ffn_dim": 1536,
            "max_source_positions": 1500, "max_target_positions": 448,
            "vocab_size": 51865, "decoder_start_token_id": 50258,
            "eos_token_id": 50257, "activation_function": "gelu"
        }))?)
    }

    #[test]
    fn generation_and_weight_shapes_match_the_entries() -> Result<()> {
        let config = tiny()?;
        let mut generation = generation();
        assert!(generation.validate(&config).is_err());
        generation.task_to_id.insert("transcribe".into(), 8);
        generation.validate(&config)?;
        generation.suppress_tokens.push(51865);
        assert!(generation.validate(&config).is_err());

        let shapes: BTreeMap<_, _> = weight_shapes(&config).into_iter().collect();
        let arguments: BTreeSet<_> = graph::encoder_names(&config)
            .into_iter()
            .chain(graph::cross_names(&config))
            .chain(graph::decoder_names(&config))
            .collect();
        assert_eq!(shapes.keys().cloned().collect::<BTreeSet<_>>(), arguments);
        assert_eq!(shapes["model.encoder.conv1.weight"], [384, 80, 3]);
        assert_eq!(shapes["model.decoder.layers.3.fc1.weight"], [1536, 384]);
        Ok(())
    }

    #[test]
    fn setup_binds_only_checkpoint_ranges_needing_conversion() -> Result<()> {
        use crate::weights::preparation::Binding;
        let cfg = tiny()?;
        let p = setup::program(&cfg, false, |name, _| {
            Ok((
                name.to_owned(),
                if name.ends_with("bias") {
                    safetensors::Dtype::BF16
                } else {
                    safetensors::Dtype::F32
                },
            ))
        })?;
        let mut next = 0;
        for binding in p.weights {
            match binding {
                Binding::Asset(name) => assert!(name.ends_with("bias")),
                Binding::Prepared(i) => {
                    assert_eq!(i, next);
                    next += 1;
                }
            }
        }
        assert_eq!(next, p.inputs.len());
        let plain = setup::program(&cfg, false, |_, _| Ok(((), safetensors::Dtype::BF16)))?;
        assert!(plain.inputs.is_empty());
        assert!(!plain.source.contains("(def program whisper.setup "));
        Ok(())
    }

    #[test]
    #[ignore = "compiles the tiny Whisper inference and setup entries for both GPU dialects"]
    fn setup_and_transcription_compile_together() -> Result<()> {
        use catena_lang::runtime::GpuDialect;
        let p = setup::program(&tiny()?, false, |_, _| Ok(((), safetensors::Dtype::F32)))?;
        for dialect in [GpuDialect::Cuda, GpuDialect::Hip] {
            crate::catena::compile_sources(crate::catena::runtime_sources(&p.source), dialect)?;
        }
        Ok(())
    }

    #[test]
    fn bundle_uses_portable_reductions() -> Result<()> {
        let config = tiny()?;
        let source = graph::bundle(&config, false)?;
        assert!(!source.contains("bf16x2.dot-f32"));
        assert!(source.contains("stdlib.models.simt.or"));
        let raw =
            metacat::theory::RawTheorySet::from_texts(crate::catena::runtime_sources(&source))?;
        let prepared = crate::catena::prepare_sources(raw)?;
        let program = prepared.theories.get(&"program".parse().unwrap()).unwrap();
        assert!(
            !program
                .arrows
                .keys()
                .any(|n| n.as_str() == "stdlib.models.math.dot-pair-f32")
        );
        Ok(())
    }

    /// Names each tensor by itself; biases are stored as BF16, the rest as F32.
    struct Names;
    impl Tensors for Names {
        fn tensor(&self, file: &str, name: &str, _: &[usize]) -> Result<safetensors::Dtype> {
            assert_eq!(file, WEIGHTS);
            Ok(if name.ends_with("bias") {
                safetensors::Dtype::BF16
            } else {
                safetensors::Dtype::F32
            })
        }
        fn stored(&self, _: &str, _: &str) -> anyhow::Result<crate::harness::Stored> {
            anyhow::bail!("only shapes are known")
        }
    }

    #[test]
    fn job_and_decode_round_trip_without_a_gpu() -> Result<()> {
        let dir = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/whisper-mini"
        ));
        let model = Whisper::open(dir, &Names, false)?;
        assert_eq!(model.limits().max_tokens, 4);
        assert_eq!(model.limits().languages, ["en"]);
        let [setup] = model.program().setup.as_slice() else {
            panic!("expected one setup call")
        };
        assert_eq!(setup.entry, setup::ENTRY);
        assert!(
            setup
                .args
                .iter()
                .all(|arg| matches!(arg, Arg::Tensor(t) if !t.name.ends_with("bias")))
        );

        let request = |language, max_tokens| Transcribe {
            samples: &[0.; 400],
            language,
            max_tokens,
        };
        let plan = model.plan(request(Some("en"), 4))?;
        let [call] = plan.calls.as_slice() else {
            panic!("expected one call")
        };
        assert_eq!(call.entry, "whisper.transcribe");
        assert_eq!(
            call.args[1..7],
            [4, 5, 4, 6, 7, 3].map(Arg::U64),
            "budget, language, start, task, no-timestamps and end tokens"
        );
        assert_eq!(call.args[10..], model.weights);
        assert_eq!(
            plan.outputs,
            [harness::Output {
                slot: OUTPUT.into(),
                max_bytes: 56
            }]
        );
        assert_eq!(
            plan.inputs
                .iter()
                .map(|b| b.name.as_str())
                .collect::<Vec<_>>(),
            ["begin-mask", "features", "language-mask", "text-mask"]
        );
        assert!(matches!(
            model.plan(request(Some("xx"), 1)),
            Err(harness::Error::UnknownLanguage(code)) if code == "xx"
        ));
        assert!(matches!(
            model.plan(request(None, 5)),
            Err(harness::Error::MaxTokens {
                requested: 5,
                max: 4
            })
        ));
        let long = vec![0.; audio::SAMPLES + 1];
        assert!(matches!(
            model.plan(Transcribe {
                samples: &long,
                language: None,
                max_tokens: 1
            }),
            Err(harness::Error::TooLong { .. })
        ));

        let decode = |header: [u64; 7]| {
            let bytes: Vec<_> = header.iter().flat_map(|n| n.to_le_bytes()).collect();
            model.decode(&[(OUTPUT, &bytes)])
        };
        assert_eq!(
            decode([2, 5, 1, 0, 1, 0, 0])?,
            Transcript {
                text: "hi there".into(),
                tokens: vec![0, 1],
                language: "en".into(),
            }
        );
        assert!(matches!(
            decode([2, 5, 0, 0, 1, 0, 0]),
            Err(harness::Error::TokenLimit)
        ));
        assert!(matches!(
            decode([2, 5, 2, 0, 1, 0, 0]),
            Err(harness::Error::NonfiniteLogits)
        ));
        for header in [
            [5, 5, 1, 0, 1, 0, 0],
            [2, 4, 1, 0, 1, 0, 0],
            [2, 5, 1, 8, 1, 0, 0],
        ] {
            assert!(matches!(
                decode(header),
                Err(harness::Error::InvalidOutput(_))
            ));
        }
        assert!(matches!(
            model.decode(&[]),
            Err(harness::Error::InvalidOutput(_))
        ));
        Ok(())
    }
}
