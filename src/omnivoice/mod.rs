//! Text-only k2-fsa/OmniVoice synthesis with the bundled Higgs audio decoder.
mod graph;
mod prompt;
pub mod setup;

use crate::{
    harness::{
        self, Arg, Buffer, Call, Data, Error, Output, Plan, Program, Speak, Tensor, Tensors,
    },
    hfhub,
    spec::ModelConfig,
    tts::Audio,
    weights::preparation::Binding,
};
use anyhow::{Result, ensure};
use catena_lang::runtime::GpuDialect;
use serde_json::{Value as Json, json};
use std::path::Path;
use tokenizers::Tokenizer;

pub const DEFAULT_MODEL: &str = "k2-fsa/OmniVoice";
pub const DEFAULT_NUM_STEP: u32 = 32;
pub const SAMPLE_RATE: u32 = 24_000;
pub const FRAME_SAMPLES: usize = 960;
pub const MAX_FRAMES: usize = 30 * SAMPLE_RATE as usize / FRAME_SAMPLES;
pub const FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    setup::MODEL,
    "audio_tokenizer/config.json",
    setup::CODEC,
];
/// The plan output holding the F32 waveform.
pub const WAVEFORM: &str = "waveform";

/// The K depth of the wide WMMA projection tiles. K64 won the HIP
/// benchmark; on sm_80, K32 avoids the K64 spills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tile {
    K64,
    K32,
}
impl Tile {
    /// The measured choice for `dialect`.
    pub fn for_dialect(dialect: GpuDialect) -> Self {
        match dialect {
            GpuDialect::Hip => Self::K64,
            GpuDialect::Cuda => Self::K32,
        }
    }
}

/// Conditioning and refinement settings, fixed when the model is opened.
#[derive(Clone, Debug)]
pub struct Options {
    pub seed: u64,
    /// English voice directions, such as "whisper"; emotion directions are
    /// experimental.
    pub instruct: Option<String>,
    /// Number of masked refinement steps. Must be positive.
    pub num_step: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: 0,
            instruct: None,
            num_step: DEFAULT_NUM_STEP,
        }
    }
}

/// Text-only OmniVoice: one synthesis call after a setup that prepares the
/// backbone and codec weights.
pub struct OmniVoice {
    tokenizer: Tokenizer,
    config: ModelConfig,
    program: Program,
    weights: Vec<Arg>,
    #[cfg(test)]
    model_weights: usize,
    options: Options,
}

impl OmniVoice {
    /// Read the snapshot in `dir`; `tensors` describes its two checkpoint
    /// files. `diagnostics` adds the entries the reference test calls.
    pub fn open(
        dir: &Path,
        tensors: &impl Tensors,
        tile: Tile,
        options: Options,
        diagnostics: bool,
    ) -> harness::Result<Self> {
        if options.num_step == 0 {
            return Err(Error::Usage("OmniVoice num_step must be positive"));
        }
        let config = config(dir)?;
        let tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(Error::Tokenizer)?;
        let built = setup::program(&config, diagnostics, tile, |file, name, shape| {
            let dtype = tensors.tensor(file, name, shape)?;
            let tensor = Tensor {
                file: file.into(),
                name: name.into(),
            };
            Ok((tensor, dtype))
        })?;
        let slot = |i| format!("weight-{i}");
        let setup = Call {
            entry: "omnivoice.setup".into(),
            args: built.inputs.into_iter().map(Arg::Tensor).collect(),
            bind: (0..built.outputs).map(|i| Some(slot(i))).collect(),
        };
        let weights = built
            .weights
            .into_iter()
            .map(|binding| match binding {
                Binding::Asset(tensor) => Arg::Tensor(tensor),
                Binding::Prepared(i) => Arg::Slot(slot(i)),
            })
            .collect();
        Ok(Self {
            tokenizer,
            config,
            program: Program {
                source: built.source,
                setup: vec![setup],
            },
            weights,
            #[cfg(test)]
            model_weights: built.model_weights,
            options,
        })
    }
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// One utterance in the default voice at its natural speed.
    pub fn plan(&self, request: Speak<'_>) -> harness::Result<Plan> {
        if request.voice != "default" {
            return Err(Error::Usage("OmniVoice uses the default voice"));
        }
        if request.speed != 1. {
            return Err(Error::Usage("OmniVoice supports speed 1 only"));
        }
        let (ids, frames) = prepare(
            &self.tokenizer,
            &self.config,
            request.text,
            self.options.instruct.as_deref(),
        )?;
        let mut args = vec![
            Arg::Input("text".into()),
            Arg::U64(ids.len() as u64),
            Arg::U64(frames as u64),
            Arg::U64(self.options.seed),
            Arg::U32(self.options.num_step),
        ];
        args.extend(self.weights.iter().cloned());
        Ok(Plan {
            inputs: vec![Buffer {
                name: "text".into(),
                data: Data::U64(ids),
            }],
            calls: vec![Call {
                entry: "omnivoice.synthesize".into(),
                args,
                bind: vec![Some(WAVEFORM.into())],
            }],
            outputs: vec![Output {
                slot: WAVEFORM.into(),
                max_bytes: 4 * waveform_samples(frames) as u64,
            }],
            ..Plan::default()
        })
    }

    /// The waveform of a plan's outputs.
    pub fn decode(&self, outputs: &[(&str, &[u8])]) -> harness::Result<Audio> {
        let (samples, []) = harness::output(outputs, WAVEFORM)?.as_chunks::<4>() else {
            return Err(Error::InvalidOutput("waveform is not whole F32 samples"));
        };
        let samples: Vec<_> = samples.iter().copied().map(f32::from_le_bytes).collect();
        if !((waveform_samples(1)..=waveform_samples(MAX_FRAMES)).contains(&samples.len())
            && (samples.len() - waveform_samples(0)).is_multiple_of(FRAME_SAMPLES)
            && samples.iter().all(|x| x.is_finite()))
        {
            return Err(Error::InvalidOutput(
                "invalid OmniVoice sample count or value",
            ));
        }
        Ok(Audio {
            samples,
            sample_rate: SAMPLE_RATE,
        })
    }
}

/// Prompt tokens and the frame count of one utterance, checked against the checkpoint.
pub fn prepare(
    tokenizer: &Tokenizer,
    config: &ModelConfig,
    text: &str,
    instruct: Option<&str>,
) -> Result<(Vec<u64>, usize)> {
    let tokens = prompt::tokens(tokenizer, text, instruct)?;
    let frames = prompt::duration_frames(text);
    ensure!(
        frames <= MAX_FRAMES,
        "OmniVoice supports up to 30 seconds per utterance"
    );
    ensure!(
        tokens.len() + frames <= config.max_position_embeddings
            && tokens.iter().all(|&id| id < config.vocabulary_size as u64),
        "OmniVoice prompt exceeds the checkpoint's context or vocabulary"
    );
    Ok((tokens, frames))
}

/// The F32 sample count `omnivoice.synthesize` returns for a frame count.
pub fn waveform_samples(frames: usize) -> usize {
    frames * FRAME_SAMPLES + SAMPLE_RATE as usize / 5
}

/// Validate the model and codec configuration files of a snapshot directory.
pub fn config(directory: &Path) -> Result<ModelConfig> {
    let model: Json = hfhub::read_json(directory.join("config.json"))?;
    let codec: Json = hfhub::read_json(directory.join("audio_tokenizer/config.json"))?;
    let mut qwen = ModelConfig::qwen3_0_6b();
    qwen.vocabulary_size = 151_676;
    qwen.eos_token_id = Some(151_645);
    let fields = [
        (&model, "/model_type", json!("omnivoice")),
        (&model, "/num_audio_codebook", json!(8)),
        (&model, "/audio_vocab_size", json!(1025)),
        (&model, "/audio_mask_id", json!(1024)),
        (&model, "/llm_config/model_type", json!("qwen3")),
        (
            &model,
            "/llm_config/vocab_size",
            json!(qwen.vocabulary_size),
        ),
        (&model, "/llm_config/hidden_size", json!(qwen.hidden_size)),
        (
            &model,
            "/llm_config/intermediate_size",
            json!(qwen.intermediate_size),
        ),
        (
            &model,
            "/llm_config/num_hidden_layers",
            json!(qwen.num_layers),
        ),
        (
            &model,
            "/llm_config/num_attention_heads",
            json!(qwen.num_attention_heads),
        ),
        (
            &model,
            "/llm_config/num_key_value_heads",
            json!(qwen.num_key_value_heads),
        ),
        (&model, "/llm_config/head_dim", json!(qwen.head_dim)),
        (
            &model,
            "/llm_config/rope_parameters/rope_theta",
            json!(qwen.rope_theta as u64),
        ),
        (
            &model,
            "/llm_config/rope_parameters/rope_type",
            json!("default"),
        ),
        (&model, "/llm_config/rms_norm_eps", json!(1.0e-6)),
        (&model, "/llm_config/attention_bias", json!(false)),
        (&model, "/llm_config/hidden_act", json!("silu")),
        (
            &model,
            "/llm_config/max_position_embeddings",
            json!(qwen.max_position_embeddings),
        ),
        (&codec, "/model_type", json!("higgs_audio_v2_tokenizer")),
        (&codec, "/sample_rate", json!(SAMPLE_RATE)),
        (&codec, "/codebook_size", json!(1024)),
        (&codec, "/codebook_dim", json!(64)),
        (&codec, "/acoustic_model_config/hidden_size", json!(256)),
        (
            &codec,
            "/acoustic_model_config/decoder_hidden_size",
            json!(1024),
        ),
        (
            &codec,
            "/acoustic_model_config/hop_length",
            json!(FRAME_SAMPLES),
        ),
        (
            &codec,
            "/acoustic_model_config/upsampling_ratios",
            json!(graph::STRIDES),
        ),
    ];
    for (config, path, expected) in fields {
        let actual = config.pointer(path);
        ensure!(
            actual == Some(&expected),
            "unsupported OmniVoice config field {path}: expected {expected}, got {actual:?}"
        );
    }
    Ok(qwen)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catena,
        harness::{
            Executor,
            local::{Checkpoint, Local},
        },
    };
    use catena_lang::runtime::Value;

    #[test]
    fn synthesize_signature_matches_bindings() -> Result<()> {
        for tile in [Tile::K64, Tile::K32] {
            let p = setup::program(&ModelConfig::qwen3_0_6b(), false, tile, |_, _, _| {
                Ok(((), safetensors::Dtype::F32))
            })?;
            let signature = |name: &str| {
                p.source
                    .lines()
                    .find(|line| line.starts_with(&format!("(def program {name} :")))
                    .unwrap()
                    .split_once(" -> ")
                    .unwrap()
            };
            let (inputs, outputs) = signature("omnivoice.setup");
            assert_eq!(inputs.matches(graph::REF).count(), p.inputs.len());
            assert_eq!(outputs.matches(graph::OWN).count(), p.outputs);
            let (inputs, _) = signature("omnivoice.synthesize");
            assert_eq!(inputs.matches(graph::REF).count(), 1 + p.weights.len());
            assert_eq!(inputs.matches("(u64 val)").count(), 3);
            assert_eq!(inputs.matches("(u32 val)").count(), 1);
        }
        assert_eq!(waveform_samples(67), 69_120);
        Ok(())
    }

    /// Every tensor is F32.
    struct F32;
    impl Tensors for F32 {
        fn tensor(&self, _: &str, _: &str, _: &[usize]) -> Result<safetensors::Dtype> {
            Ok(safetensors::Dtype::F32)
        }
        fn stored(&self, _: &str, _: &str) -> Result<crate::harness::Stored> {
            anyhow::bail!("only dtypes are known")
        }
    }
    fn fixture() -> OmniVoice {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/omnivoice");
        OmniVoice::open(&dir, &F32, Tile::K64, Options::default(), false).unwrap()
    }
    fn speak(text: &str) -> Speak<'_> {
        Speak {
            text,
            voice: "default",
            speed: 1.,
        }
    }

    #[test]
    fn plan_synthesizes_after_one_setup() {
        let model = fixture();
        let [setup] = model.program().setup.as_slice() else {
            panic!("one setup call")
        };
        assert_eq!(setup.entry, "omnivoice.setup");
        let plan = model.plan(speak("Hello there.")).unwrap();
        let [call] = plan.calls.as_slice() else {
            panic!("one synthesis call")
        };
        assert_eq!(call.entry, "omnivoice.synthesize");
        let (ids, frames) = prepare(&model.tokenizer, &model.config, "Hello there.", None).unwrap();
        assert_eq!(
            call.args[..5],
            [
                Arg::Input("text".into()),
                Arg::U64(ids.len() as u64),
                Arg::U64(frames as u64),
                Arg::U64(0),
                Arg::U32(DEFAULT_NUM_STEP)
            ]
        );
        assert_eq!(call.args[5..], model.weights);
        assert_eq!(plan.inputs[0].data, Data::U64(ids));
        assert_eq!(
            plan.outputs[0].max_bytes,
            4 * waveform_samples(frames) as u64
        );
        for request in [
            Speak {
                voice: "other",
                ..speak("Hello")
            },
            Speak {
                speed: 2.,
                ..speak("Hello")
            },
        ] {
            assert!(matches!(model.plan(request), Err(Error::Usage(_))));
        }
    }

    #[test]
    fn decode_checks_whole_frames() {
        let model = fixture();
        let wave = |samples: usize, value: f32| -> Vec<u8> {
            (0..samples).flat_map(|_| value.to_le_bytes()).collect()
        };
        let decode = |bytes: &[u8]| model.decode(&[(WAVEFORM, bytes)]);
        let audio = decode(&wave(waveform_samples(2), 0.25)).unwrap();
        assert_eq!(audio.samples.len(), waveform_samples(2));
        assert_eq!(audio.sample_rate, SAMPLE_RATE);
        for bad in [
            wave(waveform_samples(0), 0.),
            wave(waveform_samples(2) + 1, 0.),
            wave(waveform_samples(2), f32::NAN),
            vec![0; 3],
        ] {
            assert!(matches!(decode(&bad), Err(Error::InvalidOutput(_))));
        }
    }

    #[test]
    #[ignore = "compiles the full OmniVoice graph for HIP and CUDA"]
    fn graph_compiles_for_both_gpu_dialects() -> Result<()> {
        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            let p = setup::program(
                &ModelConfig::qwen3_0_6b(),
                false,
                Tile::for_dialect(dialect),
                |_, _, _| Ok(((), safetensors::Dtype::F32)),
            )?;
            let module = catena::compile_sources(catena::runtime_sources(&p.source), dialect)?;
            ensure!(
                !module.source.contains("catena_host_read"),
                "unexpected model readback"
            );
        }
        Ok(())
    }

    fn compare_reference(output: &[u8], variable: &str, minimum: f32) -> Result<()> {
        let Some(path) = std::env::var_os(variable) else {
            return Ok(());
        };
        let bytes = std::fs::read(path)?;
        ensure!(
            bytes.len() == 2 * output.len(),
            "unexpected reference length"
        );
        let reference: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let wave: Vec<_> = output
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| crate::weights::bf16_to_f32(u16::from_le_bytes(*x)))
            .collect();
        let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
        let similarity =
            dot(&wave, &reference) / (dot(&wave, &wave) * dot(&reference, &reference)).sqrt();
        eprintln!("{variable} cosine similarity {similarity:.4}");
        ensure!(
            similarity > minimum,
            "GPU output diverged from the reference"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU and the OmniVoice checkpoint"]
    fn gpu_reference() -> Result<()> {
        let directory = hfhub::resolve_model_files(DEFAULT_MODEL, FILES)?;
        let dialect = crate::model::configured_gpu_dialect()?;
        let local = Local::new(Checkpoint::new(&directory), dialect)?;
        let model = OmniVoice::open(
            &directory,
            &local,
            Tile::for_dialect(dialect),
            Options::default(),
            true,
        )?;
        // The schedule is scalar arithmetic: run it directly.
        let mut runtime = catena_lang::runtime::Runtime::new(dialect)?;
        let artifact = runtime.load(catena::compile_sources(
            catena::runtime_sources(&model.program().source),
            dialect,
        )?)?;
        // Expected unmasking counts from the Python reference schedule.
        for (slots, expected) in [
            (536u64, &[536u64][..]),
            (536, &[9, 12, 17, 26, 45, 94, 333]),
            (6000, &[286, 715, 4999]),
        ] {
            let mut remaining = slots;
            for (step, &expected_take) in expected.iter().enumerate() {
                let [Value::U64(take)] = artifact.exec(
                    "omnivoice.schedule",
                    [
                        (step as u64).into(),
                        (expected.len() as u64).into(),
                        slots.into(),
                        remaining.into(),
                    ],
                )?
                else {
                    anyhow::bail!("invalid OmniVoice schedule output");
                };
                assert_eq!(take, expected_take);
                remaining -= take;
            }
            assert_eq!(remaining, 0);
        }
        drop(artifact);
        let text = "This is a sentence without any voice prompt.";
        let ids = prompt::tokens(&model.tokenizer, text, None)?;
        assert_eq!(
            ids,
            [
                151670, 4064, 151671, 151672, 4064, 151673, 151674, 1986, 374, 264, 11652, 2041,
                894, 7743, 9934, 13, 151675
            ]
        );
        let conditioned = prompt::tokens(&model.tokenizer, text, Some(" excited and happy "))?;
        assert_eq!(
            &conditioned[..9],
            &[151670, 4064, 151671, 151672, 39441, 1608, 323, 6247, 151673]
        );
        assert_eq!(&conditioned[9..], &ids[6..]);
        assert_eq!(prompt::duration_frames(text), 67);
        let multilingual = "你好 （世界） [sigh]！";
        assert_eq!(
            prompt::tokens(&model.tokenizer, multilingual, None)?,
            [
                151670, 4064, 151671, 151672, 4064, 151673, 151674, 108386, 7, 99489, 8, 220,
                11880, 1090, 60, 6313, 151675
            ]
        );
        assert_eq!(prompt::duration_frames("你好，世界！"), 38);

        let program = local.load(model.program())?;
        // One diagnostic entry over plan inputs, returning its buffer.
        let run = |entry: &str, args: Vec<Arg>, inputs: Vec<Buffer>| -> Result<Vec<u8>> {
            let plan = Plan {
                inputs,
                calls: vec![Call {
                    entry: entry.into(),
                    args,
                    bind: vec![Some("out".into())],
                }],
                outputs: vec![Output {
                    slot: "out".into(),
                    max_bytes: u64::MAX,
                }],
                ..Plan::default()
            };
            let mut outputs = local.run(
                &program,
                &plan,
                &mut Default::default(),
                None,
                &mut |_, _| true,
            )?;
            Ok(outputs.remove(0).1)
        };
        let buffer = |name: &str, data| Buffer {
            name: name.into(),
            data,
        };
        let frames = 3u64;
        let codes: Vec<u64> = (0..frames * 8).map(|i| (i * 37 + 13) % 1024).collect();
        let mut args = vec![Arg::Input("codes".into()), Arg::U64(frames)];
        args.extend(model.weights[model.model_weights..].iter().cloned());
        let wave = run(
            "omnivoice.decode",
            args,
            vec![buffer("codes", Data::U64(codes.clone()))],
        )?;
        ensure!(
            wave.len() == 2 * frames as usize * FRAME_SAMPLES,
            "unexpected decoder length"
        );
        compare_reference(&wave, "OMNIVOICE_REFERENCE_DECODER", 0.95)?;

        for (frames, reference) in [
            (3u64, "OMNIVOICE_REFERENCE_LOGITS"),
            (127, "OMNIVOICE_REFERENCE_LOGITS_127"),
            (128, "OMNIVOICE_REFERENCE_LOGITS_128"),
            (129, "OMNIVOICE_REFERENCE_WIDE_LOGITS"),
        ] {
            let mut masked = vec![1024; frames as usize * 8];
            masked[8..16].copy_from_slice(&codes[..8]);
            let mut args = vec![
                Arg::Input("tokens".into()),
                Arg::U64(ids.len() as u64),
                Arg::U64(frames),
                Arg::Input("masked".into()),
            ];
            args.extend(model.weights[..model.model_weights].iter().cloned());
            let logits = run(
                "omnivoice.logits",
                args,
                vec![
                    buffer("tokens", Data::U64(ids.clone())),
                    buffer("masked", Data::U64(masked)),
                ],
            )?;
            ensure!(
                logits.len() == 2 * frames as usize * 8200,
                "unexpected logit count"
            );
            compare_reference(&logits, reference, 0.98)?;
        }

        let selected = run(
            "omnivoice.select",
            vec![
                Arg::Input("codes".into()),
                Arg::Input("scores".into()),
                Arg::U64(5),
                Arg::U64(2),
            ],
            vec![
                buffer("codes", Data::U64(vec![1024, 1024, 7, 1024, 1024])),
                buffer(
                    "scores",
                    Data::F32(vec![0.5, 3., 1., 5., f32::MIN, 6., 1., 9., -2., 4.]),
                ),
            ],
        )?;
        let selected: Vec<_> = selected
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect();
        assert_eq!(selected, [1024, 5, 7, 9, 1024]);
        Ok(())
    }
}
