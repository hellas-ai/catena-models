//! English MMS/VITS speech synthesis through Catena.
pub mod graph;
pub mod preparation;
pub mod tokenizer;
use crate::{
    harness::{
        self, Arg, Buffer, Call, Data, Error, Output, Plan, Program, Speak, Tensor, Tensors,
    },
    hfhub,
    weights::preparation::Binding as Prepared,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    io::{Cursor, Seek, Write},
    path::{Path, PathBuf},
};

const FILES: &[&str] = &[
    "config.json",
    "vocab.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors",
];
pub const SAMPLE_RATE: u32 = 16000;
pub const MAX_TOKENS: usize = 512;
pub const MAX_SAMPLES: usize = 480000;
pub fn snapshot(model: &str) -> Result<PathBuf> {
    hfhub::resolve_model_files(model, FILES)
}
#[derive(Debug)]
pub struct Config(serde_json::Value);
impl Config {
    pub fn read(dir: &Path) -> Result<Self> {
        let c = Self(hfhub::read_json(dir.join("config.json"))?);
        c.validate()?;
        Ok(c)
    }
    fn expected() -> serde_json::Value {
        serde_json::json!({
            "model_type":"vits", "hidden_size":192, "flow_size":192, "vocab_size":38,
            "num_hidden_layers":6, "num_attention_heads":2, "ffn_dim":768,
            "ffn_kernel_size":3, "hidden_act":"relu", "window_size":4,
            "num_speakers":1, "speaker_embedding_size":0, "sampling_rate":16000,
            "use_stochastic_duration_prediction":true, "duration_predictor_num_flows":4,
            "duration_predictor_flow_bins":10, "duration_predictor_tail_bound":5.0,
            "duration_predictor_kernel_size":3, "depth_separable_channels":2,
            "depth_separable_num_layers":3, "prior_encoder_num_flows":4,
            "prior_encoder_num_wavenet_layers":4, "wavenet_kernel_size":5,
            "wavenet_dilation_rate":1, "layer_norm_eps":1e-5, "use_bias":true,
            "upsample_initial_channel":512, "upsample_rates":[8,8,2,2],
            "upsample_kernel_sizes":[16,16,4,4], "resblock_kernel_sizes":[3,7,11],
            "resblock_dilation_sizes":[[1,3,5],[1,3,5],[1,3,5]], "leaky_relu_slope":0.1
        })
    }
    pub fn validate(&self) -> Result<()> {
        let expected = Self::expected();
        for (key, value) in expected.as_object().unwrap() {
            ensure!(
                self.0.get(key) == Some(value),
                "unsupported MMS English config {key}: expected {value}, got {:?}",
                self.0.get(key)
            );
        }
        Ok(())
    }
}
/// The sampling noise of a synthesis: the seed and how far the durations
/// and the latent spread from their predicted means.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub seed: u64,
    pub noise_scale: f32,
    pub noise_scale_duration: f32,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            seed: 0,
            noise_scale: 0.667,
            noise_scale_duration: 0.8,
        }
    }
}
impl Sampling {
    fn validate(self) -> harness::Result<()> {
        if [self.noise_scale, self.noise_scale_duration]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
        {
            Ok(())
        } else {
            Err(Error::Usage("noise scales must be finite and nonnegative"))
        }
    }
}
#[derive(Clone, Debug)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}
impl Audio {
    pub fn write_wav(&self, path: &Path) -> Result<()> {
        self.encode_wav(hound::WavWriter::create(path, self.wav_spec()?)?)
    }

    pub fn wav_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.encode_wav(hound::WavWriter::new(
            Cursor::new(&mut bytes),
            self.wav_spec()?,
        )?)?;
        Ok(bytes)
    }

    fn wav_spec(&self) -> Result<hound::WavSpec> {
        ensure!(
            !self.samples.is_empty() && self.samples.iter().all(|x| x.is_finite()),
            "invalid synthesized waveform"
        );
        Ok(hound::WavSpec {
            channels: 1,
            sample_rate: self.sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        })
    }

    fn encode_wav(&self, mut wav: hound::WavWriter<impl Write + Seek>) -> Result<()> {
        for &x in &self.samples {
            wav.write_sample((x.clamp(-1., 1.) * 32767.).round() as i16)?;
        }
        wav.finalize().context("writing synthesized WAV")
    }
}
#[derive(Debug, Deserialize)]
pub struct Binding {
    pub shape: Vec<usize>,
    pub normalized: bool,
    pub transpose: bool,
}
pub fn bindings() -> Vec<(String, Binding)> {
    serde_json::from_str(include_str!("weights.json")).expect("generated TTS weight manifest")
}
/// The returned waveform and its 16-byte descriptor: the valid sample count,
/// then a flag that is nonzero when the durations overflowed the capacity.
pub const WAVEFORM: &str = "waveform";
pub const RESULT: &str = "result";
/// What a debug plan also returns, in entry order, with whether each is BF16.
pub const CAPTURES: [(&str, bool); 5] = [
    ("durations", false),
    ("stats", true),
    ("duration_noise", false),
    ("latent_noise", false),
    ("flow_output", true),
];
/// Debug buffers have fixed capacities below this.
const MAX_CAPTURE_BYTES: u64 = 1 << 26;
const WEIGHTS: &str = "model.safetensors";

/// English MMS: one synthesis call after a setup that casts and normalizes
/// the checkpoint.
pub struct Mms {
    tokenizer: tokenizer::Tokenizer,
    program: Program,
    weights: Vec<Arg>,
    sampling: Sampling,
    debug: bool,
}
impl Mms {
    /// Read the snapshot in `dir`; `tensors` describes `model.safetensors`.
    /// With `debug`, plans also return [`CAPTURES`].
    pub fn open(
        dir: &Path,
        tensors: &impl Tensors,
        sampling: Sampling,
        debug: bool,
    ) -> harness::Result<Self> {
        sampling.validate()?;
        let config = Config::read(dir)?;
        let tokenizer = tokenizer::Tokenizer::read(dir)?;
        let built = preparation::build(&config, |name, shape| {
            let dtype = tensors.tensor(WEIGHTS, name, shape)?;
            let offset = usize::try_from(tensors.stored(WEIGHTS, name)?.offset)?;
            let tensor = Tensor {
                file: WEIGHTS.into(),
                name: name.into(),
            };
            Ok((tensor, dtype, offset))
        })?;
        let slot = |i| format!("weight-{i}");
        let setup = Call {
            entry: preparation::SETUP_ENTRY.into(),
            args: built.inputs.into_iter().map(Arg::Tensor).collect(),
            bind: (0..built.outputs).map(|i| Some(slot(i))).collect(),
        };
        let weights = built
            .weights
            .into_iter()
            .map(|binding| match binding {
                Prepared::Asset(tensor) => Arg::Tensor(tensor),
                Prepared::Prepared(i) => Arg::Slot(slot(i)),
            })
            .collect();
        Ok(Self {
            tokenizer,
            program: Program {
                source: built.source,
                setup: vec![setup],
            },
            weights,
            sampling,
            debug,
        })
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    /// The model's tokens for `text`.
    pub fn tokens(&self, text: &str) -> harness::Result<Vec<u64>> {
        Ok(self.tokenizer.encode(text)?)
    }

    /// One utterance in the one `default` voice.
    pub fn plan(&self, request: Speak<'_>) -> harness::Result<Plan> {
        if request.voice != "default" {
            return Err(Error::Usage("MMS English has one voice, default"));
        }
        if !(request.speed.is_finite() && request.speed > 0.) {
            return Err(Error::Usage("speed must be finite and positive"));
        }
        let tokens = self.tokens(request.text)?;
        let Sampling {
            seed,
            noise_scale,
            noise_scale_duration,
        } = self.sampling;
        let mut args = vec![
            Arg::Input("tokens".into()),
            Arg::U64(tokens.len() as u64),
            Arg::U32(seed as u32),
            Arg::U32((seed >> 32) as u32),
            Arg::F32Bits(noise_scale_duration.to_bits()),
            Arg::F32Bits(noise_scale.to_bits()),
            Arg::F32Bits(request.speed.to_bits()),
        ];
        args.extend(self.weights.iter().cloned());
        let mut bind = vec![Some(WAVEFORM.to_owned()), Some(RESULT.to_owned())];
        let mut outputs = vec![
            Output {
                slot: RESULT.into(),
                max_bytes: 16,
            },
            Output {
                slot: WAVEFORM.into(),
                max_bytes: (MAX_SAMPLES * 4) as u64,
            },
        ];
        if self.debug {
            for (name, _) in CAPTURES {
                bind.push(Some(name.into()));
                outputs.push(Output {
                    slot: name.into(),
                    max_bytes: MAX_CAPTURE_BYTES,
                });
            }
        }
        Ok(Plan {
            inputs: vec![Buffer {
                name: "tokens".into(),
                data: Data::U64(tokens),
            }],
            calls: vec![Call {
                entry: if self.debug {
                    "tts.synthesize-debug"
                } else {
                    "tts.synthesize"
                }
                .into(),
                args,
                bind,
            }],
            outputs,
            ..Plan::default()
        })
    }

    /// The valid samples of a plan's waveform.
    pub fn decode(&self, outputs: &[(&str, &[u8])]) -> harness::Result<Audio> {
        let result = harness::output(outputs, RESULT)?;
        let waveform = harness::output(outputs, WAVEFORM)?;
        let (&[count, overflow], []) = result.as_chunks::<8>() else {
            return Err(Error::InvalidOutput("invalid speech result descriptor"));
        };
        if u64::from_le_bytes(overflow) != 0 {
            return Err(Error::InvalidOutput(
                "predicted audio exceeds capacity or has invalid durations",
            ));
        }
        let count = usize::try_from(u64::from_le_bytes(count)).unwrap_or(usize::MAX);
        if count == 0 || count > MAX_SAMPLES || waveform.len() != MAX_SAMPLES * 4 {
            return Err(Error::InvalidOutput("invalid speech sample count"));
        }
        let samples: Vec<_> = waveform[..count * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        if !samples.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidOutput("nonfinite speech waveform"));
        }
        Ok(Audio {
            samples,
            sample_rate: SAMPLE_RATE,
        })
    }
}

#[cfg(test)]
mod tests;
