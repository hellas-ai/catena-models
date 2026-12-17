pub mod audio;
pub mod graph;
pub mod hub;
mod kernels;
pub mod setup;
use crate::catena::InferenceOptions;
use crate::weights::Weights;
use anyhow::{Context, Result, bail, ensure};
use catena_lang::runtime::{Artifact, MemOwn, Runtime, Value};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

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

pub use crate::weights::bf16;
pub fn host(mem: &MemOwn) -> Result<Vec<f32>> {
    Ok(mem
        .try_to_u16_vec()?
        .into_iter()
        .map(|x| f32::from_bits((x as u32) << 16))
        .collect())
}
fn memories(values: Vec<Value<'_>>) -> Result<Vec<MemOwn>> {
    values
        .into_iter()
        .map(|v| match v {
            Value::MemOwn(m) => Ok(m),
            _ => bail!("Whisper graph returned a non-owned value"),
        })
        .collect()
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

pub struct Options {
    pub language: Option<String>,
    pub max_new_tokens: usize,
    pub timings: bool,
    pub dump_dir: Option<PathBuf>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            language: None,
            max_new_tokens: 256,
            timings: false,
            dump_dir: None,
        }
    }
}
pub struct Whisper {
    pub runtime: Runtime,
    pub artifact: Artifact,
    pub config: Config,
    weights: Weights,
    tokenizer: tokenizers::Tokenizer,
    generation: Generation,
    debug: bool,
}
impl Whisper {
    pub fn load(dir: &Path, timings: bool) -> Result<Self> {
        Self::load_with_debug(dir, timings, false)
    }
    pub fn load_with_debug(dir: &Path, timings: bool, debug: bool) -> Result<Self> {
        Self::load_with_options(dir, timings, debug, InferenceOptions::default())
    }
    pub fn load_with_options(
        dir: &Path,
        timings: bool,
        debug: bool,
        options: InferenceOptions,
    ) -> Result<Self> {
        let start = Instant::now();
        let config = Config::read(dir)?;
        let mut checkpoint = Weights::open(&dir.join("model.safetensors"))?;
        let generation = Generation::read(dir, &config)?;
        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        ensure!(
            tokenizer.get_vocab_size(true) == config.vocab_size,
            "tokenizer vocabulary does not match model"
        );
        let program = setup::from_checkpoint_with_options(&config, debug, options, &checkpoint)?;
        let (runtime, artifact) = crate::catena::load_runtime(
            crate::catena::runtime_sources(&program.source),
            crate::model::configured_gpu_dialect()?,
        )
        .context("compiling Whisper Hex graphs")?;
        for binding in &program.weights {
            if let crate::weights::preparation::Binding::Asset(name) = binding {
                checkpoint.prepare_raw(&runtime, name)?;
            }
        }
        if !program.inputs.is_empty() {
            let raw = program
                .inputs
                .iter()
                .map(|name| checkpoint.upload_raw(&runtime, name))
                .collect::<Result<Vec<_>>>()?;
            let args = raw.iter().map(|value| value.as_ref().into()).collect();
            let outputs = memories(artifact.exec_values(setup::ENTRY, args)?)?;
            ensure!(
                outputs.len() == program.inputs.len(),
                "invalid Whisper setup result"
            );
            for (name, data) in program.inputs.iter().zip(outputs) {
                checkpoint.insert_prepared(name, data)?;
            }
        }
        if timings {
            eprintln!(
                "load/compile/weight preparation: {:.3}s",
                start.elapsed().as_secs_f64()
            );
        }
        Ok(Self {
            runtime,
            artifact,
            config,
            weights: checkpoint,
            tokenizer,
            generation,
            debug,
        })
    }
    fn weight_args<'a>(&'a self, names: &[String]) -> Result<Vec<Value<'a>>> {
        names
            .iter()
            .map(|n| self.weights.gpu_ref(n).map(Into::into))
            .collect::<Result<Vec<_>>>()
    }
    pub fn encode(&self, features: &[f32]) -> Result<MemOwn> {
        ensure!(
            features.len() == audio::FRAMES * audio::MELS,
            "wrong mel feature dimensions"
        );
        let mut args = vec![self.runtime.mem_u16(&bf16(features))?.into()];
        args.extend(self.weight_args(&graph::encoder_names(&self.config))?);
        let mut output = memories(self.artifact.exec_values("whisper.encode", args)?)?;
        ensure!(output.len() == 1, "wrong encoder output count");
        Ok(output.remove(0))
    }
    pub fn prepare_cross(&self, encoder: MemOwn) -> Result<Vec<MemOwn>> {
        let mut args = vec![encoder.into()];
        args.extend(self.weight_args(&graph::cross_names(&self.config))?);
        let out = memories(
            self.artifact
                .exec_values("whisper.prepare-cross-kv", args)?,
        )?;
        ensure!(
            out.len() == self.config.decoder_layers * 2,
            "wrong cross cache count"
        );
        Ok(out)
    }
    pub fn step(
        &self,
        token: u32,
        pos: usize,
        cache: Vec<MemOwn>,
        cross: &[MemOwn],
    ) -> Result<(Vec<f32>, Vec<MemOwn>)> {
        ensure!(
            (token as usize) < self.config.vocab_size && pos < self.config.max_target_positions,
            "invalid decoder token or position"
        );
        ensure!(
            cache.len() == self.config.decoder_layers * 2 && cross.len() == cache.len(),
            "wrong decoder cache count"
        );
        let mut args = vec![(token as u64).into(), (pos as u64).into()];
        for (l, owner) in cache.into_iter().enumerate() {
            args.push(owner.into());
            if l % 2 == 1 {
                args.push(cross[l - 1].as_ref().into());
                args.push(cross[l].as_ref().into());
            }
        }
        args.extend(self.weight_args(&graph::decoder_names(&self.config))?);
        let mut out = memories(self.artifact.exec_values("whisper.decode-step", args)?)?;
        ensure!(
            out.len() == 1 + self.config.decoder_layers * 2,
            "wrong decoder output count"
        );
        let logits = host(&out.remove(0))?;
        Ok((logits, out))
    }
    pub fn transcribe(&self, samples: &[f32], options: &Options) -> Result<String> {
        ensure!(
            options.max_new_tokens > 0,
            "--max-new-tokens must be positive"
        );
        let language_override = options
            .language
            .as_ref()
            .map(|lang| {
                self.generation
                    .lang_to_id
                    .get(&format!("<|{lang}|>"))
                    .copied()
                    .with_context(|| format!("unknown language code {lang}"))
            })
            .transpose()?;
        let start = Instant::now();
        let features = audio::log_mel(samples)?;
        let preprocessing = start.elapsed();
        dump_f32(
            options.dump_dir.as_deref(),
            "log_mel",
            &features,
            &[3000, 80],
        )?;
        let features = self.runtime.mem_f32(&features)?;
        let (language_mask, text_mask, begin_mask) = self
            .generation
            .masks(self.config.vocab_size, self.config.eos_token_id);
        let language_mask = self.runtime.mem_f32(&language_mask)?;
        let text_mask = self.runtime.mem_f32(&text_mask)?;
        let begin_mask = self.runtime.mem_f32(&begin_mask)?;
        let mut args = vec![
            features.as_ref().into(),
            (options.max_new_tokens as u64).into(),
            (language_override.unwrap_or(0) as u64).into(),
            (self.config.decoder_start_token_id as u64).into(),
            (self.generation.task_to_id["transcribe"] as u64).into(),
            (self.generation.no_timestamps_token_id as u64).into(),
            (self.config.eos_token_id as u64).into(),
            language_mask.as_ref().into(),
            text_mask.as_ref().into(),
            begin_mask.as_ref().into(),
        ];
        args.extend(self.weight_args(&graph::encoder_names(&self.config))?);
        args.extend(self.weight_args(&graph::cross_names(&self.config))?);
        args.extend(self.weight_args(&graph::decoder_names(&self.config))?);
        let start = Instant::now();
        let outputs = self.artifact.exec_values("whisper.transcribe", args)?;
        let mut outputs = outputs.into_iter();
        let Some(Value::MemOwn(tokens)) = outputs.next() else {
            bail!("missing generated token buffer")
        };
        let result = tokens.try_to_u64_vec()?;
        ensure!(result.len() >= 3, "missing transcription result header");
        let (count, language, status) = (result[0], result[1], result[2]);
        ensure!(
            status != 2,
            "model produced nonfinite or entirely suppressed logits"
        );
        if self.debug {
            let Some(Value::MemOwn(encoder)) = outputs.next() else {
                bail!("missing encoder capture")
            };
            let Some(Value::MemOwn(trace)) = outputs.next() else {
                bail!("missing logits capture")
            };
            dump_f32(
                options.dump_dir.as_deref(),
                "encoder",
                &host(&encoder)?,
                &[1500, self.config.d_model],
            )?;
            let trace = host(&trace)?;
            let captured = (count as usize + usize::from(status == 1))
                .min(self.config.max_target_positions - 4);
            for i in 0..captured {
                dump_f32(
                    options.dump_dir.as_deref(),
                    &format!("logits_{i:03}"),
                    &trace[i * self.config.vocab_size..(i + 1) * self.config.vocab_size],
                    &[self.config.vocab_size],
                )?;
            }
        }
        let tokens = &result[3..];
        ensure!(
            count as usize <= tokens.len(),
            "invalid generated token count"
        );
        let generated = tokens[..count as usize]
            .iter()
            .map(|&t| u32::try_from(t).map_err(Into::into))
            .collect::<Result<Vec<_>>>()?;
        if status == 0 {
            eprintln!("transcription truncated at the token/position limit");
        }
        if let Some(dir) = &options.dump_dir {
            std::fs::create_dir_all(dir)?;
            std::fs::write(dir.join("tokens.json"), serde_json::to_vec(&generated)?)?;
            let prefix = [
                self.config.decoder_start_token_id,
                language as u32,
                self.generation.task_to_id["transcribe"],
                self.generation.no_timestamps_token_id,
            ];
            std::fs::write(dir.join("prefix.json"), serde_json::to_vec(&prefix)?)?;
        }
        if options.timings {
            let inference = start.elapsed().as_secs_f64();
            let name = self
                .generation
                .lang_to_id
                .iter()
                .find(|(_, id)| **id as u64 == language)
                .map(|(name, _)| name.as_str())
                .unwrap_or("unknown");
            eprintln!(
                "language: {name}; preprocessing: {:.3}s; generated inference: {inference:.3}s ({:.2} text tokens/s); warm RTF: {:.3}",
                preprocessing.as_secs_f64(),
                generated.len() as f64 / inference,
                (preprocessing.as_secs_f64() + inference) / (samples.len() as f64 / 16000.)
            );
        }

        self.tokenizer
            .decode(&generated, true)
            .map(|s| s.trim().to_string())
            .map_err(|e| anyhow::anyhow!(e.to_string()))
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
            bf16(&[f32::from_bits(0x3f808000), f32::from_bits(0x3f818000)]),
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
    fn matrix_cores_are_limited_to_aligned_encoder_and_cross_projections() -> Result<()> {
        use crate::catena::{KernelKind, PrefillDtype};
        use catena_lang::runtime::GpuDialect;

        let mut cfg = tiny()?;
        let fast = InferenceOptions::default().with_wmma_prefill(true);
        let program = setup::program_with_options(&cfg, false, fast, |_, _| {
            Ok(((), safetensors::Dtype::BF16))
        })?;
        assert!(program.inputs.is_empty());
        let source = program.source;
        assert_eq!(source, graph::bundle_with_options(&cfg, false, fast)?);
        assert_eq!(
            source.matches("} stdlib.whisper.wmma-linear [").count(),
            6 + 2 * cfg.decoder_layers
        );
        assert!(source.contains("} stdlib.whisper.linear [logits.]"));
        assert!(source.contains("} stdlib.whisper.linear [projected.]"));
        for dialect in [GpuDialect::Cuda, GpuDialect::Hip] {
            let prepared =
                crate::catena::program_sources(crate::catena::runtime_sources(&source), dialect)?;
            let program = prepared.theories.get(&"program".parse().unwrap()).unwrap();
            assert!(
                program
                    .arrows
                    .keys()
                    .any(|n| n.as_str() == "stdlib.qwen35.batch.wmma-project.kernel")
            );
        }
        let portable = graph::bundle(&cfg, false)?;
        for options in [
            fast.with_kernels(KernelKind::Reference),
            fast.with_prefill_dtype(PrefillDtype::Fp8),
        ] {
            assert_eq!(graph::bundle_with_options(&cfg, false, options)?, portable);
        }
        for (d, ff) in [(390, 1536), (384, 1538)] {
            cfg.d_model = d;
            cfg.encoder_ffn_dim = ff;
            cfg.decoder_ffn_dim = ff;
            assert_eq!(
                graph::bundle_with_options(&cfg, false, fast)?,
                graph::bundle(&cfg, false)?
            );
        }
        Ok(())
    }

    #[test]
    fn bundle_uses_portable_reductions() -> Result<()> {
        let config = tiny()?;
        let source = graph::bundle(&config, false)?;
        assert!(!source.contains("wmma-project"));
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
}
