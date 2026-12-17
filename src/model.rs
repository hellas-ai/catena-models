use std::{collections::HashSet, env, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use catena_lang::{
    codegen::GpuDialect,
    runtime::{Artifact, MemOwn, MemRef, Runtime, Value},
};

use crate::{
    catena::{
        InferenceOptions, PrefillDtype, generated_model_source_for_options,
        generated_multimodal_source, runtime_sources,
    },
    checkpoint::{Checkpoint, GgufDtype, TensorView, read_gguf_model_config},
    harness::{
        Executor,
        local::{self, Loaded, Local},
        text::{self, Text},
    },
    hfhub::HubCheckpoint,
    lfm3_checkpoint::Lfm3Weights,
    qwen_checkpoint::QwenWeights,
    spec::{ModelArchitecture, ModelConfig, TensorSpec, WeightDtype, weight_specs},
};

/// A loaded text model. Plain GGUF Qwen3, Qwen3.5 and LFM3 checkpoints run
/// as [`harness`](crate::harness) plans on a local executor. Formats whose
/// weights still need host-side transforms (safetensors, Qwen4 GGUF) and
/// image-conditioned models use the direct path until those transforms are
/// device setup entries.
pub struct Model(Engine);

enum Engine {
    Harness(Harness),
    Legacy(Legacy),
}

struct Harness {
    text: Text,
    local: Local,
    program: Loaded,
    parameter_count: usize,
    weight_byte_len: usize,
    identity: Arc<()>,
}

impl Harness {
    fn open(
        path: &Path,
        config: ModelConfig,
        full: Option<&ModelConfig>,
        options: InferenceOptions,
        dialect: GpuDialect,
    ) -> Result<Self> {
        let text = Text::open_gguf(path, config, full, options)?;
        // Tensors are named by file name within the shards' directory.
        let dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(Path::new(""))
        };
        let local = Local::new(local::Checkpoint::new(dir), dialect)?;
        let program = local.load(text.program())?;
        local.prepare(text.weights())?;
        let mut physical = HashSet::new();
        let (mut parameter_count, mut weight_byte_len) = (0, 0);
        for spec in weight_specs(text.config())? {
            if physical.insert(spec.gguf_name.clone()) {
                let elements = spec.element_count();
                parameter_count += elements;
                weight_byte_len += elements * if spec.dtype == WeightDtype::F32 { 4 } else { 2 };
            }
        }
        Ok(Self {
            text,
            local,
            program,
            parameter_count,
            weight_byte_len,
            identity: Arc::new(()),
        })
    }
}

impl Model {
    pub fn load(model: &str) -> Result<Self> {
        Self::load_hf_with_options(model, InferenceOptions::default())
    }

    /// Resolve an HF name through hf-hub, including all checkpoint shards.
    pub fn load_hf_with_options(model: &str, options: InferenceOptions) -> Result<Self> {
        Self::load_checkpoint_with_options(&crate::hfhub::download_model(model)?, options)
    }

    pub fn load_checkpoint_with_options(
        checkpoint: &HubCheckpoint,
        options: InferenceOptions,
    ) -> Result<Self> {
        match checkpoint {
            HubCheckpoint::Gguf(gguf) => Self::load_gguf_with_options(&gguf.primary, options),
            HubCheckpoint::GgufPrefix { gguf, config, full } => Self::gguf(
                &gguf.primary,
                options,
                configured_gpu_dialect()?,
                Some((config, full)),
            ),
            HubCheckpoint::Safetensors { path, config }
                if config.architecture == ModelArchitecture::Lfm3 =>
            {
                Legacy::load_lfm3_safetensors(path, config, options, false).map(Self::legacy)
            }
            HubCheckpoint::Safetensors { path, config } => {
                Legacy::load_qwen_safetensors(path, config, options, false).map(Self::legacy)
            }
        }
    }

    pub fn load_checkpoint_with_multimodal_options(
        checkpoint: &HubCheckpoint,
        options: InferenceOptions,
    ) -> Result<Self> {
        Legacy::load_checkpoint_with_multimodal_options(checkpoint, options).map(Self::legacy)
    }

    pub fn load_gguf(gguf_path: impl AsRef<Path>) -> Result<Self> {
        Self::load_gguf_with_options(gguf_path, InferenceOptions::default())
    }

    pub fn load_gguf_with_options(
        gguf_path: impl AsRef<Path>,
        options: InferenceOptions,
    ) -> Result<Self> {
        Self::load_gguf_with_options_and_dialect(gguf_path, options, configured_gpu_dialect()?)
    }

    pub fn load_gguf_with_options_and_dialect(
        gguf_path: impl AsRef<Path>,
        options: InferenceOptions,
        dialect: GpuDialect,
    ) -> Result<Self> {
        Self::gguf(gguf_path.as_ref(), options, dialect, None)
    }

    /// Compile the additional embedding-input entrypoint for image-conditioned sessions.
    pub fn load_gguf_with_multimodal_options(
        gguf_path: impl AsRef<Path>,
        options: InferenceOptions,
    ) -> Result<Self> {
        Self::load_gguf_with_multimodal_options_and_dialect(
            gguf_path,
            options,
            configured_gpu_dialect()?,
        )
    }

    pub fn load_gguf_with_multimodal_options_and_dialect(
        gguf_path: impl AsRef<Path>,
        options: InferenceOptions,
        dialect: GpuDialect,
    ) -> Result<Self> {
        Legacy::load_gguf_impl(gguf_path.as_ref(), options, dialect, true, None).map(Self::legacy)
    }

    /// Qwen4 gathers its n-gram rows on the host, so it stays on the direct path.
    fn gguf(
        path: &Path,
        options: InferenceOptions,
        dialect: GpuDialect,
        prefix: Option<(&ModelConfig, &ModelConfig)>,
    ) -> Result<Self> {
        let config = match prefix {
            Some((config, _)) => config.clone(),
            None => read_gguf_model_config(path)?,
        };
        if config.qwen4.is_some() {
            return Legacy::load_gguf_impl(path, options, dialect, false, prefix).map(Self::legacy);
        }
        let full = prefix.map(|(_, full)| full);
        Ok(Self(Engine::Harness(Harness::open(
            path, config, full, options, dialect,
        )?)))
    }

    fn legacy(model: Legacy) -> Self {
        Self(Engine::Legacy(model))
    }

    pub fn config(&self) -> &ModelConfig {
        match &self.0 {
            Engine::Harness(h) => h.text.config(),
            Engine::Legacy(l) => &l.config,
        }
    }

    pub fn display_name(&self) -> &str {
        let config = self.config();
        config
            .model_name
            .as_deref()
            .unwrap_or(match config.architecture {
                ModelArchitecture::Lfm3 => "LFM3 text",
                ModelArchitecture::Qwen3Dense => "Qwen3 dense",
                ModelArchitecture::Qwen35Dense => "Qwen3.5 dense",
                ModelArchitecture::Qwen35Moe => "Qwen3.5/3.6 MoE",
                ModelArchitecture::Qwen4Moe => "Qwen4 MoE",
            })
    }

    pub fn parameter_count(&self) -> usize {
        match &self.0 {
            Engine::Harness(h) => h.parameter_count,
            Engine::Legacy(l) => l.parameter_count,
        }
    }

    pub fn weight_byte_len(&self) -> usize {
        match &self.0 {
            Engine::Harness(h) => h.weight_byte_len,
            Engine::Legacy(l) => l.weight_byte_len,
        }
    }

    pub fn is_decision(&self) -> bool {
        match &self.0 {
            Engine::Harness(h) => h.text.is_decision(),
            Engine::Legacy(l) => l.is_decision(),
        }
    }

    pub fn gpu_dialect(&self) -> GpuDialect {
        match &self.0 {
            Engine::Harness(h) => h.local.dialect(),
            Engine::Legacy(l) => l.dialect,
        }
    }

    /// Run a full prefill and return final-position vocabulary logits.
    pub fn logits(&self, tokens: &[u64]) -> Result<Vec<f32>> {
        let mut session = self.session(tokens.len())?;
        session.prefill_logits(tokens)
    }

    pub fn next_token(&self, tokens: &[u64]) -> Result<u64> {
        let mut session = self.session(tokens.len())?;
        session.prefill_next_token(tokens)
    }

    pub fn session(&self, capacity: usize) -> Result<Session<'_>> {
        Ok(Session(match &self.0 {
            Engine::Harness(h) => SessionEngine::Harness {
                session: h.text.session(&h.local, &h.program, capacity)?,
                model: h,
            },
            Engine::Legacy(l) => SessionEngine::Legacy(l.session(capacity)?),
        }))
    }

    /// Restore an independent GPU copy; the immutable checkpoint remains reusable.
    pub fn resume_checkpoint(&self, checkpoint: &SessionCheckpoint) -> Result<Session<'_>> {
        Ok(Session(match (&self.0, &checkpoint.0) {
            (Engine::Harness(h), CheckpointEngine::Harness { identity, state })
                if Arc::ptr_eq(&h.identity, identity) =>
            {
                SessionEngine::Harness {
                    session: h.text.resume(&h.local, &h.program, state)?,
                    model: h,
                }
            }
            (Engine::Legacy(l), CheckpointEngine::Legacy(state)) => {
                SessionEngine::Legacy(l.resume_checkpoint(state)?)
            }
            _ => anyhow::bail!("session checkpoint belongs to another loaded model"),
        }))
    }
}

/// Immutable, owned GPU state. Includes KV, recurrence, convolution and workspaces.
/// Checkpoints can outlive sessions, but can only be resumed by their original model.
pub struct SessionCheckpoint(CheckpointEngine);

enum CheckpointEngine {
    Harness {
        identity: Arc<()>,
        state: text::Checkpoint<Local>,
    },
    Legacy(LegacyCheckpoint),
}

impl SessionCheckpoint {
    pub fn position(&self) -> usize {
        match &self.0 {
            CheckpointEngine::Harness { state, .. } => state.position(),
            CheckpointEngine::Legacy(state) => state.position(),
        }
    }
    pub fn capacity(&self) -> usize {
        match &self.0 {
            CheckpointEngine::Harness { state, .. } => state.capacity(),
            CheckpointEngine::Legacy(state) => state.capacity(),
        }
    }
    pub fn byte_len(&self) -> u64 {
        match &self.0 {
            CheckpointEngine::Harness { state, .. } => state.byte_len(),
            CheckpointEngine::Legacy(state) => state.byte_len(),
        }
    }
}

/// Opaque, persistent model state for one generation sequence.
pub struct Session<'model>(SessionEngine<'model>);

enum SessionEngine<'model> {
    Harness {
        session: text::Session<'model, Local>,
        model: &'model Harness,
    },
    Legacy(LegacySession<'model>),
}

/// Forward a session call to whichever path the model runs on.
macro_rules! each {
    ($session:expr, $s:ident => $call:expr) => {
        match $session {
            SessionEngine::Harness { session: $s, .. } => Ok($call?),
            SessionEngine::Legacy($s) => $call,
        }
    };
}

impl<'model> Session<'model> {
    /// Freeze this session without copying or retaining a borrow of the model.
    pub fn into_checkpoint(self) -> Result<SessionCheckpoint> {
        Ok(SessionCheckpoint(match self.0 {
            SessionEngine::Harness { session, model } => CheckpointEngine::Harness {
                identity: model.identity.clone(),
                state: session.into_checkpoint()?,
            },
            SessionEngine::Legacy(session) => CheckpointEngine::Legacy(session.into_checkpoint()?),
        }))
    }

    /// Append a nonempty prefill batch at the current position, including position zero.
    pub fn append_next_token(&mut self, tokens: &[u64]) -> Result<u64> {
        each!(&mut self.0, s => s.append_next_token(tokens))
    }

    /// Append a nonempty prefill batch and read final-position logits.
    pub fn append_logits(&mut self, tokens: &[u64]) -> Result<Vec<f32>> {
        each!(&mut self.0, s => s.append_logits(tokens))
    }

    pub fn position(&self) -> usize {
        match &self.0 {
            SessionEngine::Harness { session, .. } => session.position(),
            SessionEngine::Legacy(session) => session.position(),
        }
    }

    pub fn capacity(&self) -> usize {
        match &self.0 {
            SessionEngine::Harness { session, .. } => session.capacity(),
            SessionEngine::Legacy(session) => session.capacity(),
        }
    }

    pub fn prefill_logits(&mut self, tokens: &[u64]) -> Result<Vec<f32>> {
        each!(&mut self.0, s => s.prefill_logits(tokens))
    }

    pub fn decode_logits(&mut self, token: u64) -> Result<Vec<f32>> {
        each!(&mut self.0, s => s.decode_logits(token))
    }

    pub fn prefill_next_token(&mut self, tokens: &[u64]) -> Result<u64> {
        each!(&mut self.0, s => s.prefill_next_token(tokens))
    }

    pub fn decode_next_token(&mut self, token: u64) -> Result<u64> {
        each!(&mut self.0, s => s.decode_next_token(token))
    }

    /// Decode from `token`, emitting each next token until `emit` declines
    /// one or `max_new` are emitted. Every emitted token but the last is
    /// appended; the last is the next to decode, as from
    /// [`Session::decode_next_token`].
    pub fn generate(
        &mut self,
        token: u64,
        max_new: u64,
        emit: &mut dyn FnMut(u64) -> bool,
    ) -> Result<()> {
        match &mut self.0 {
            SessionEngine::Harness { session, .. } => Ok(session.generate(token, max_new, emit)?),
            SessionEngine::Legacy(session) => {
                let mut token = token;
                for _ in 0..max_new {
                    token = session.decode_next_token(token)?;
                    if !emit(token) {
                        break;
                    }
                }
                Ok(())
            }
        }
    }

    pub fn prefill_multimodal_logits(
        &mut self,
        prompt: &crate::vision::PreparedMultimodalPrompt,
    ) -> Result<Vec<f32>> {
        self.legacy()?.prefill_multimodal_logits(prompt)
    }

    pub fn prefill_multimodal_next_token(
        &mut self,
        prompt: &crate::vision::PreparedMultimodalPrompt,
    ) -> Result<u64> {
        self.legacy()?.prefill_multimodal_next_token(prompt)
    }

    /// Image prompts need a model loaded with multimodal options, which
    /// always takes the direct path.
    fn legacy(&mut self) -> Result<&mut LegacySession<'model>> {
        match &mut self.0 {
            SessionEngine::Legacy(session) => Ok(session),
            SessionEngine::Harness { .. } => {
                anyhow::bail!("image inputs require a model loaded with multimodal options")
            }
        }
    }
}

/// The direct path: a compiled program and checkpoint weights prepared on the
/// host, for formats whose weights still need host-side transforms and for
/// image prompts.
struct Legacy {
    runtime: Runtime,
    artifact: Artifact,
    weights: ModelWeights,
    config: ModelConfig,
    parameter_count: usize,
    weight_byte_len: usize,
    dialect: GpuDialect,
    multimodal: bool,
    identity: Arc<()>,
}

enum ModelWeights {
    Gguf {
        checkpoint: Checkpoint,
        views: Vec<TensorView>,
    },
    Qwen4Gguf(crate::qwen4_checkpoint::GgufWeights),
    Safetensors(QwenWeights),
    Lfm3Safetensors(Lfm3Weights),
}

impl ModelWeights {
    fn len(&self) -> usize {
        match self {
            Self::Gguf { views, .. } => views.len(),
            Self::Qwen4Gguf(weights) => weights.len(),
            Self::Safetensors(weights) => weights.len(),
            Self::Lfm3Safetensors(weights) => weights.len(),
        }
    }

    fn gpu_ref(&self, index: usize) -> Result<MemRef<'_>> {
        match self {
            Self::Gguf { checkpoint, views } => checkpoint.gpu_ref(&views[index]),
            Self::Qwen4Gguf(weights) => weights.gpu_ref(index),
            Self::Safetensors(weights) => weights.gpu_ref(index),
            Self::Lfm3Safetensors(weights) => weights.gpu_ref(index),
        }
    }

    fn load_gguf(
        path: &Path,
        config: &ModelConfig,
        full: Option<&ModelConfig>,
        specs: &[TensorSpec],
        dialect: GpuDialect,
    ) -> Result<(Self, usize)> {
        let checkpoint = match full {
            Some(full) => Checkpoint::open_prefix(path, full, specs, dialect)?,
            None => Checkpoint::open_with_dialect(path, config, dialect)?,
        };
        let mut views = Vec::with_capacity(specs.len());
        let mut mapped_bf16_bytes = 0_usize;
        let mut mapped_f32_bytes = 0_usize;
        let mut counted_tensors = HashSet::new();
        for spec in specs {
            let view = checkpoint
                .tensor_view(spec)
                .with_context(|| format!("failed to locate {}", spec.name))?;
            if counted_tensors.insert(&spec.gguf_name) {
                match view.dtype {
                    GgufDtype::F16 => anyhow::bail!("F16 language weights are unsupported"),
                    GgufDtype::Bf16 => mapped_bf16_bytes += view.byte_len,
                    GgufDtype::F32 => mapped_f32_bytes += view.byte_len,
                }
            }
            views.push(view);
        }
        let weight_location = match dialect {
            GpuDialect::Hip => "mapped zero-copy",
            GpuDialect::Cuda => "copied to device memory",
        };
        eprintln!(
            "loaded {} GGUF file(s), {:.2} GiB total; {:.2} GiB BF16 and {:.2} MiB F32 {weight_location} in native storage",
            checkpoint.file_count(),
            checkpoint.storage_byte_len() as f64 / (1_u64 << 30) as f64,
            mapped_bf16_bytes as f64 / (1_u64 << 30) as f64,
            mapped_f32_bytes as f64 / (1_u64 << 20) as f64,
        );
        Ok((
            Self::Gguf { checkpoint, views },
            mapped_bf16_bytes + mapped_f32_bytes,
        ))
    }
}

impl Legacy {
    fn load_checkpoint_with_multimodal_options(
        checkpoint: &HubCheckpoint,
        options: InferenceOptions,
    ) -> Result<Self> {
        match checkpoint {
            HubCheckpoint::Gguf(gguf) => Self::load_gguf_impl(
                &gguf.primary,
                options,
                configured_gpu_dialect()?,
                true,
                None,
            ),
            HubCheckpoint::GgufPrefix { gguf, config, full } if config.qwen4.is_some() => {
                Self::load_gguf_impl(
                    &gguf.primary,
                    options,
                    configured_gpu_dialect()?,
                    true,
                    Some((config, full)),
                )
            }
            HubCheckpoint::Safetensors { path, config }
                if config.architecture == ModelArchitecture::Lfm3 =>
            {
                Self::load_lfm3_safetensors(path, config, options, true)
            }
            HubCheckpoint::Safetensors { path, config }
                if config.is_qwen35() || config.qwen4.is_some() =>
            {
                Self::load_qwen_safetensors(path, config, options, true)
            }
            _ => anyhow::bail!("image inputs require a Qwen or LFM3-VL vision checkpoint"),
        }
    }

    fn load_qwen_safetensors(
        path: &Path,
        config: &ModelConfig,
        options: InferenceOptions,
        multimodal: bool,
    ) -> Result<Self> {
        crate::qwen::validate(config, options)?;
        if multimodal {
            ensure!(
                options.prefill_dtype == PrefillDtype::Bf16,
                "Qwen image inputs require BF16 prefill"
            );
            let root: serde_json::Value =
                crate::hfhub::read_json(path.with_file_name("config.json"))?;
            ensure!(
                root["vision_config"].is_object() && root["language_model_only"] != true,
                "Qwen checkpoint has no embedded vision tower"
            );
        }
        let mut weights = QwenWeights::open(path, config, &weight_specs(config)?)?;
        match options.prefill_dtype {
            PrefillDtype::Bf16 => {}
            PrefillDtype::Fp8 => weights.enable_fp8_prefill(config)?,
            PrefillDtype::Nvfp4 => weights.enable_nvfp4(config)?,
        }
        Self::load_impl(
            config.clone(),
            options,
            configured_gpu_dialect()?,
            multimodal,
            move |runtime, _, _| {
                let bytes = weights.prepare(runtime)?;
                Ok((ModelWeights::Safetensors(weights), bytes))
            },
        )
    }

    fn load_lfm3_safetensors(
        path: &Path,
        config: &ModelConfig,
        options: InferenceOptions,
        multimodal: bool,
    ) -> Result<Self> {
        let root: serde_json::Value = crate::hfhub::read_json(path.with_file_name("config.json"))?;
        ensure!(
            !multimodal || root["model_type"] == "lfm3_vl",
            "image inputs require LFM3-VL safetensors"
        );
        crate::lfm3_checkpoint::validate_checkpoint_mode(&root, options.prefill_dtype)?;
        Self::load_impl(
            config.clone(),
            options,
            configured_gpu_dialect()?,
            multimodal,
            |runtime, config, specs| {
                let (weights, bytes) =
                    Lfm3Weights::load(path, config, specs, runtime, options.prefill_dtype)?;
                Ok((ModelWeights::Lfm3Safetensors(weights), bytes))
            },
        )
    }

    fn load_gguf_impl(
        path: &Path,
        options: InferenceOptions,
        dialect: GpuDialect,
        multimodal: bool,
        prefix: Option<(&ModelConfig, &ModelConfig)>,
    ) -> Result<Self> {
        ensure!(
            options.prefill_dtype == PrefillDtype::Bf16,
            "FP8 and NVFP4 require a compatible safetensors checkpoint"
        );
        let (config, full) = match prefix {
            Some((config, full)) => (config.clone(), Some(full)),
            None => (read_gguf_model_config(path)?, None),
        };
        Self::load_impl(
            config,
            options,
            dialect,
            multimodal,
            |runtime, config, specs| {
                if config.qwen4.is_some() {
                    let (weights, bytes) = crate::qwen4_checkpoint::GgufWeights::open(
                        path,
                        config,
                        full.unwrap_or(config),
                        specs,
                        runtime,
                    )?;
                    Ok((ModelWeights::Qwen4Gguf(weights), bytes))
                } else {
                    ModelWeights::load_gguf(path, config, full, specs, dialect)
                }
            },
        )
    }

    fn load_impl(
        config: ModelConfig,
        options: InferenceOptions,
        dialect: GpuDialect,
        multimodal: bool,
        load_weights: impl FnOnce(
            &Runtime,
            &ModelConfig,
            &[TensorSpec],
        ) -> Result<(ModelWeights, usize)>,
    ) -> Result<Self> {
        ensure!(
            options.prefill_dtype == PrefillDtype::Bf16 || dialect == GpuDialect::Cuda,
            "FP8 and NVFP4 require CUDA"
        );
        if config.architecture == ModelArchitecture::Lfm3 {
            crate::lfm3::validate(&config, options)?;
        } else {
            crate::qwen::validate(&config, options)?;
        }
        let specs = weight_specs(&config)?;
        let mut physical_tensors = HashSet::new();
        let parameter_count = specs
            .iter()
            .filter(|spec| physical_tensors.insert(spec.gguf_name.as_str()))
            .try_fold(0_usize, |total, spec| {
                total.checked_add(spec.element_count())
            })
            .context("model parameter count overflowed")?;
        let model_source = if multimodal {
            generated_multimodal_source(&config, options)?
        } else {
            generated_model_source_for_options(&config, options)?
        };
        let (runtime, artifact) =
            crate::catena::load_runtime(runtime_sources(&model_source), dialect)
                .context("failed to compile the text-model Catena GPU program")?;
        let (weights, weight_byte_len) = load_weights(&runtime, &config, &specs)?;
        let ngram_elements = match &weights {
            ModelWeights::Qwen4Gguf(weights) => weights.ngram_elements(),
            ModelWeights::Safetensors(weights) => weights.ngram_elements(),
            _ => 0,
        };
        let parameter_count = parameter_count + ngram_elements;
        let weight_byte_len = weight_byte_len + ngram_elements * 2;
        Ok(Self {
            runtime,
            artifact,
            weights,
            config,
            parameter_count,
            weight_byte_len,
            dialect,
            multimodal,
            identity: Arc::new(()),
        })
    }

    fn is_decision(&self) -> bool {
        self.config
            .lfm3
            .as_ref()
            .is_some_and(|l| !l.causal_attention)
    }

    pub fn session(&self, capacity: usize) -> Result<LegacySession<'_>> {
        ensure!(capacity > 0, "cache capacity must be non-zero");
        ensure!(
            capacity <= self.config.max_position_embeddings,
            "cache capacity {capacity} exceeds the model maximum {}",
            self.config.max_position_embeddings
        );
        Ok(LegacySession {
            model: self,
            state: Some(self.initial_state(capacity)?),
            position: 0,
            capacity,
            next_rope_position: None,
            ngram_history: [self.config.eos_token_id.unwrap_or(0); 2],
        })
    }

    /// Restore an independent GPU copy; the immutable checkpoint remains reusable.
    pub fn resume_checkpoint(&self, checkpoint: &LegacyCheckpoint) -> Result<LegacySession<'_>> {
        ensure!(
            Arc::ptr_eq(&self.identity, &checkpoint.identity),
            "session checkpoint belongs to another loaded model"
        );
        let state = checkpoint
            .state
            .iter()
            .map(|buffer| {
                let bytes = buffer.byte_len();
                ensure!(
                    bytes.is_multiple_of(2),
                    "session buffer has an odd byte length"
                );
                let (entry, size) = if bytes.is_multiple_of(8) {
                    ("qwen3.copy-buffer", 8)
                } else {
                    ("qwen3.copy-buffer-16", 2)
                };
                let mut outputs = self
                    .artifact
                    .exec_values(entry, vec![buffer.as_ref().into(), (bytes / size).into()])?;
                match outputs.pop() {
                    Some(Value::MemOwn(copy)) if outputs.is_empty() && copy.byte_len() == bytes => {
                        Ok(copy)
                    }
                    _ => anyhow::bail!("session copy ABI mismatch"),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(LegacySession {
            model: self,
            state: Some(state),
            position: checkpoint.position,
            capacity: checkpoint.capacity,
            next_rope_position: checkpoint.next_rope_position,
            ngram_history: checkpoint.ngram_history,
        })
    }

    fn initial_state(&self, capacity: usize) -> Result<Vec<MemOwn>> {
        let outputs = self
            .artifact
            .exec_values("qwen3.init", vec![(capacity as u64).into()])?;
        let state = owned_state(outputs)?;
        ensure!(
            !state.is_empty(),
            "model initialization returned no session state"
        );
        Ok(state)
    }

    fn cached_outputs(
        &self,
        tokens: &[u64],
        start: usize,
        capacity: usize,
        state: Vec<MemOwn>,
        ngram_history: &mut [u64; 2],
        image_batch: Option<Qwen4ImageBatch<'_>>,
    ) -> Result<(Vec<MemOwn>, MemOwn, u64)> {
        ensure!(!tokens.is_empty(), "the token prefix must not be empty");
        ensure!(
            start
                .checked_add(tokens.len())
                .is_some_and(|end| end <= capacity),
            "token range {start}..{} exceeds cache capacity {capacity}",
            start.saturating_add(tokens.len())
        );
        ensure!(
            tokens
                .iter()
                .all(|&token| token < self.config.vocabulary_size as u64),
            "token prefix contains an ID outside the {}-token vocabulary",
            self.config.vocabulary_size
        );

        let ngram_rows = match &self.weights {
            ModelWeights::Qwen4Gguf(weights) => weights.ngram_rows(tokens, ngram_history)?,
            ModelWeights::Safetensors(weights) => weights.ngram_rows(tokens, ngram_history)?,
            _ => Vec::new(),
        };
        let ngram_buffer = (!ngram_rows.is_empty())
            .then(|| self.runtime.mem_u16(&ngram_rows))
            .transpose()?;
        let token_buffer = self.runtime.mem_u64(tokens)?;
        let positions = image_batch
            .as_ref()
            .map(|batch| self.runtime.mem_u64(batch.positions.as_flattened()))
            .transpose()?;
        let state_count = state.len();
        let mut inputs = vec![token_buffer.as_ref().into()];
        inputs.extend(state.into_iter().map(Value::MemOwn));
        if let (Some(batch), Some(positions)) = (image_batch, &positions) {
            let mut hidden = self.token_embeddings("qwen4.image-embedding", &token_buffer)?;
            if let Some(prompt) = batch.prompt {
                for (image, span) in prompt.images.iter().zip(&prompt.spans) {
                    hidden = self.insert_image(hidden, image, span)?;
                }
            }
            inputs.extend([positions.as_ref().into(), hidden.into()]);
        }
        inputs.extend([(capacity as u64).into(), (start as u64).into()]);
        for index in 0..self.weights.len() {
            inputs.push(self.weights.gpu_ref(index)?.into());
        }
        if let Some(buffer) = &ngram_buffer {
            inputs.push(buffer.as_ref().into());
        }
        Self::cached_result(
            self.artifact.exec_values("qwen3", inputs)?,
            state_count,
            self.config.vocabulary_size,
        )
    }

    fn cached_result(
        mut outputs: Vec<Value<'_>>,
        state_count: usize,
        vocabulary_size: usize,
    ) -> Result<(Vec<MemOwn>, MemOwn, u64)> {
        ensure!(
            outputs.len() == state_count + 2,
            "internal model output ABI mismatch"
        );
        let next_token_output = outputs.pop().expect("output count was validated");
        let logits_output = outputs.pop().expect("output count was validated");
        let state = owned_state(outputs)?;
        let Value::MemOwn(logits_output) = logits_output else {
            anyhow::bail!("qwen3 returned non-memory logits: {logits_output:?}");
        };
        let Value::MemOwn(next_token_output) = next_token_output else {
            anyhow::bail!("qwen3 returned a non-memory token: {next_token_output:?}");
        };
        let next_tokens = next_token_output.try_to_u64_vec()?;
        let [next_token] = next_tokens.as_slice() else {
            anyhow::bail!(
                "qwen3 returned {} next-token values, expected 1",
                next_tokens.len()
            );
        };
        ensure!(
            *next_token < vocabulary_size as u64,
            "qwen3 returned next-token ID {next_token} outside the vocabulary"
        );
        Ok((state, logits_output, *next_token))
    }

    fn insert_image(
        &self,
        hidden: MemOwn,
        image: &crate::vision::ImageEmbedding,
        span: &crate::vision::ImageSpan,
    ) -> Result<MemOwn> {
        match self
            .artifact
            .exec_values(
                "qwen3.mm-insert-image",
                vec![
                    hidden.into(),
                    image.values.as_ref().into(),
                    (span.start as u64).into(),
                    (image.width as u64).into(),
                ],
            )?
            .pop()
        {
            Some(Value::MemOwn(hidden)) => Ok(hidden),
            _ => anyhow::bail!("image insertion ABI mismatch"),
        }
    }

    fn token_embedding(&self, token: u64) -> Result<MemOwn> {
        let tokens = self.runtime.mem_u64(&[token])?;
        self.token_embeddings("qwen3.embedding", &tokens)
    }

    fn token_embeddings(&self, entry: &str, tokens: &MemOwn) -> Result<MemOwn> {
        let mut output = self.artifact.exec_values(
            entry,
            vec![tokens.as_ref().into(), self.weights.gpu_ref(0)?.into()],
        )?;
        ensure!(output.len() == 1, "embedding ABI mismatch");
        match output.pop().unwrap() {
            Value::MemOwn(m) => Ok(m),
            _ => anyhow::bail!("expected embedding memory"),
        }
    }

    fn cached_embedding_outputs(
        &self,
        hidden: MemOwn,
        positions: [u64; 3],
        start: usize,
        capacity: usize,
        state: Vec<MemOwn>,
        sequence: usize,
    ) -> Result<(Vec<MemOwn>, MemOwn, u64)> {
        let positions = self.runtime.mem_u64(&positions)?;
        let state_count = state.len();
        let mut inputs = vec![hidden.into(), positions.as_ref().into()];
        inputs.extend(state.into_iter().map(Value::MemOwn));
        inputs.extend([
            (capacity as u64).into(),
            (start as u64).into(),
            (sequence as u64).into(),
        ]);
        for index in 0..self.weights.len() {
            inputs.push(self.weights.gpu_ref(index)?.into());
        }
        Self::cached_result(
            self.artifact.exec_values("qwen3.multimodal", inputs)?,
            state_count,
            self.config.vocabulary_size,
        )
    }
}

pub fn configured_gpu_dialect() -> Result<GpuDialect> {
    const ENVIRONMENT_VARIABLE: &str = "CATENA_GPU_DIALECT";
    match env::var(ENVIRONMENT_VARIABLE).as_deref() {
        Ok("hip") | Err(env::VarError::NotPresent) => Ok(GpuDialect::Hip),
        Ok("cuda") => Ok(GpuDialect::Cuda),
        Ok(value) => anyhow::bail!(
            "invalid GPU dialect `{value}` in {ENVIRONMENT_VARIABLE}; expected `hip` or `cuda`"
        ),
        Err(env::VarError::NotUnicode(value)) => anyhow::bail!(
            "invalid GPU dialect in {ENVIRONMENT_VARIABLE}: non-Unicode value {value:?}"
        ),
    }
}

/// Immutable, owned GPU state. Includes KV, recurrence, convolution and workspaces.
/// Checkpoints can outlive sessions, but can only be resumed by their original model.
struct LegacyCheckpoint {
    identity: Arc<()>,
    state: Vec<MemOwn>,
    position: usize,
    capacity: usize,
    next_rope_position: Option<u64>,
    ngram_history: [u64; 2],
}

impl LegacyCheckpoint {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn byte_len(&self) -> u64 {
        self.state.iter().map(MemOwn::byte_len).sum()
    }
}

/// Opaque, persistent model state for one generation sequence.
struct LegacySession<'model> {
    model: &'model Legacy,
    state: Option<Vec<MemOwn>>,
    position: usize,
    capacity: usize,
    next_rope_position: Option<u64>,
    ngram_history: [u64; 2],
}

impl LegacySession<'_> {
    /// Freeze this session without copying or retaining a borrow of the model.
    pub fn into_checkpoint(mut self) -> Result<LegacyCheckpoint> {
        ensure!(
            !self.model.is_decision(),
            "decision models cannot cache prompt prefixes"
        );
        Ok(LegacyCheckpoint {
            identity: self.model.identity.clone(),
            state: self
                .state
                .take()
                .context("session state is unavailable after an inference error")?,
            position: self.position,
            capacity: self.capacity,
            next_rope_position: self.next_rope_position,
            ngram_history: self.ngram_history,
        })
    }

    /// Append a nonempty prefill batch at the current position, including position zero.
    pub fn append_next_token(&mut self, tokens: &[u64]) -> Result<u64> {
        ensure!(
            !self.model.is_decision(),
            "decision models do not generate text"
        );
        let (_, next) = self.forward(tokens)?;
        Ok(next)
    }

    /// Append a nonempty prefill batch and read final-position logits.
    pub fn append_logits(&mut self, tokens: &[u64]) -> Result<Vec<f32>> {
        let (logits, _) = self.forward(tokens)?;
        read_logits(logits, self.model.config.vocabulary_size)
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn prefill_logits(&mut self, tokens: &[u64]) -> Result<Vec<f32>> {
        ensure!(self.position == 0, "a session can only be prefilled once");
        let (logits, _next_token) = self.forward(tokens)?;
        read_logits(logits, self.model.config.vocabulary_size)
    }

    pub fn decode_logits(&mut self, token: u64) -> Result<Vec<f32>> {
        ensure!(self.position > 0, "decode requires a completed prefill");
        let (logits, _next_token) = self.forward(std::slice::from_ref(&token))?;
        read_logits(logits, self.model.config.vocabulary_size)
    }

    pub fn prefill_next_token(&mut self, tokens: &[u64]) -> Result<u64> {
        ensure!(
            !self.model.is_decision(),
            "decision models do not generate text"
        );
        ensure!(self.position == 0, "a session can only be prefilled once");
        let (_logits, next_token) = self.forward(tokens)?;
        Ok(next_token)
    }

    pub fn decode_next_token(&mut self, token: u64) -> Result<u64> {
        ensure!(
            !self.model.is_decision(),
            "decision models do not generate text"
        );
        ensure!(self.position > 0, "decode requires a completed prefill");
        let (_logits, next_token) = self.forward(std::slice::from_ref(&token))?;
        Ok(next_token)
    }

    pub fn prefill_multimodal_logits(
        &mut self,
        prompt: &crate::vision::PreparedMultimodalPrompt,
    ) -> Result<Vec<f32>> {
        let (logits, _) = self.prefill_multimodal(prompt)?;
        read_logits(logits, self.model.config.vocabulary_size)
    }

    pub fn prefill_multimodal_next_token(
        &mut self,
        prompt: &crate::vision::PreparedMultimodalPrompt,
    ) -> Result<u64> {
        ensure!(
            !self.model.is_decision(),
            "decision models do not generate text"
        );
        let (_, next) = self.prefill_multimodal(prompt)?;
        Ok(next)
    }

    fn prefill_multimodal(
        &mut self,
        prompt: &crate::vision::PreparedMultimodalPrompt,
    ) -> Result<(MemOwn, u64)> {
        ensure!(self.position == 0, "a session can only be prefilled once");
        ensure!(
            self.model.config.is_qwen35()
                || self.model.config.qwen4.is_some()
                || self.model.config.architecture == ModelArchitecture::Lfm3,
            "image inputs require Qwen3.5, Qwen4, or LFM3"
        );
        ensure!(
            self.model.multimodal,
            "load the checkpoint with multimodal options for image inputs"
        );
        ensure!(
            !prompt.tokens.is_empty()
                && prompt.tokens.len() <= self.capacity
                && prompt.positions.len() == prompt.tokens.len(),
            "multimodal prompt exceeds capacity or has invalid positions"
        );
        ensure!(
            prompt
                .tokens
                .iter()
                .all(|&t| t < self.model.config.vocabulary_size as u64),
            "prompt token outside vocabulary"
        );
        ensure!(
            prompt.images.len() == prompt.spans.len(),
            "image span count mismatch"
        );
        for (image, span) in prompt.images.iter().zip(&prompt.spans) {
            ensure!(
                image.width == self.model.config.hidden_size && image.dialect == self.model.dialect,
                "image embedding width or GPU dialect mismatch"
            );
            ensure!(
                span.len == image.token_count()
                    && image.values.byte_len() == (span.len * image.width * 4) as u64,
                "image embedding length mismatch"
            );
        }
        let lfm3 = self.model.config.architecture == ModelArchitecture::Lfm3;
        ensure!(
            prompt
                .images
                .iter()
                .all(|image| (image.kind == crate::vision::VisionKind::Lfm3) == lfm3),
            "projector family does not match language model"
        );
        if self.model.config.qwen4.is_some() {
            let result = self.forward_cached(
                &prompt.tokens,
                Some(Qwen4ImageBatch {
                    positions: &prompt.positions,
                    prompt: Some(prompt),
                }),
            )?;
            self.next_rope_position = Some(prompt.next_rope_position);
            return Ok(result);
        }
        if lfm3 {
            let tokens = self.model.runtime.mem_u64(&prompt.tokens)?;
            let mut hidden = self.model.token_embeddings("qwen3.embedding", &tokens)?;
            for (image, span) in prompt.images.iter().zip(&prompt.spans) {
                hidden = self.model.insert_image(hidden, image, span)?;
            }
            let state = self
                .state
                .take()
                .context("session state unavailable after failed execution")?;
            let (state, logits, token) = self.model.cached_embedding_outputs(
                hidden,
                [0; 3],
                0,
                self.capacity,
                state,
                prompt.tokens.len(),
            )?;
            self.state = Some(state);
            self.position = prompt.tokens.len();
            self.next_rope_position = Some(prompt.next_rope_position);
            return Ok((logits, token));
        }
        let mut result = None;
        let mut image_index = 0;
        for (index, &token) in prompt.tokens.iter().enumerate() {
            while image_index < prompt.spans.len()
                && index >= prompt.spans[image_index].start + prompt.spans[image_index].len
            {
                image_index += 1;
            }
            let hidden =
                if image_index < prompt.spans.len() && index >= prompt.spans[image_index].start {
                    let image = &prompt.images[image_index];
                    let mut out = self.model.artifact.exec_values(
                        "qwen3.mm-image-row",
                        vec![
                            image.values.as_ref().into(),
                            ((index - prompt.spans[image_index].start) as u64).into(),
                        ],
                    )?;
                    match out.pop() {
                        Some(Value::MemOwn(m)) => m,
                        _ => anyhow::bail!("image row ABI mismatch"),
                    }
                } else {
                    self.model.token_embedding(token)?
                };
            result = Some(self.forward_embedding(
                hidden,
                prompt.positions[index],
                prompt.tokens.len(),
            )?);
        }
        self.next_rope_position = Some(prompt.next_rope_position);
        result.context("empty multimodal prefill")
    }

    fn forward_embedding(
        &mut self,
        hidden: MemOwn,
        coordinates: [u64; 3],
        sequence: usize,
    ) -> Result<(MemOwn, u64)> {
        ensure!(
            self.position < self.capacity,
            "token exceeds cache capacity"
        );
        let state = self
            .state
            .take()
            .context("session state unavailable after failed execution")?;
        let (state, logits, token) = self.model.cached_embedding_outputs(
            hidden,
            coordinates,
            self.position,
            self.capacity,
            state,
            sequence,
        )?;
        self.state = Some(state);
        self.position += 1;
        Ok((logits, token))
    }

    fn forward(&mut self, tokens: &[u64]) -> Result<(MemOwn, u64)> {
        ensure!(
            !self.model.is_decision() || self.position == 0,
            "decision models require a fresh complete prompt"
        );
        ensure!(
            !tokens.is_empty()
                && self
                    .position
                    .checked_add(tokens.len())
                    .is_some_and(|n| n <= self.capacity),
            "token range exceeds cache capacity"
        );
        ensure!(
            tokens
                .iter()
                .all(|&t| t < self.model.config.vocabulary_size as u64),
            "token ID outside vocabulary"
        );
        if self.model.multimodal && self.model.config.qwen4.is_some() {
            let rope_position = self.next_rope_position.unwrap_or(self.position as u64);
            let positions = (0..tokens.len())
                .map(|offset| [rope_position + offset as u64; 3])
                .collect::<Vec<_>>();
            let result = self.forward_cached(
                tokens,
                Some(Qwen4ImageBatch {
                    positions: &positions,
                    prompt: None,
                }),
            )?;
            if let Some(rope_position) = &mut self.next_rope_position {
                *rope_position += tokens.len() as u64;
            }
            return Ok(result);
        }
        if let Some(mut rope_position) = self.next_rope_position {
            let mut result = None;
            for &token in tokens {
                let hidden = self.model.token_embedding(token)?;
                result = Some(self.forward_embedding(hidden, [rope_position; 3], 1)?);
                rope_position += 1;
            }
            self.next_rope_position = Some(rope_position);
            return result.context("empty decode");
        }
        self.forward_cached(tokens, None)
    }

    fn forward_cached(
        &mut self,
        tokens: &[u64],
        image_batch: Option<Qwen4ImageBatch<'_>>,
    ) -> Result<(MemOwn, u64)> {
        let state = self
            .state
            .take()
            .context("session state unavailable after failed execution")?;
        let (state, logits, next_token) = self.model.cached_outputs(
            tokens,
            self.position,
            self.capacity,
            state,
            &mut self.ngram_history,
            image_batch,
        )?;
        self.state = Some(state);
        self.position += tokens.len();
        Ok((logits, next_token))
    }
}

struct Qwen4ImageBatch<'a> {
    positions: &'a [[u64; 3]],
    prompt: Option<&'a crate::vision::PreparedMultimodalPrompt>,
}

fn read_logits(logits_output: MemOwn, vocabulary_size: usize) -> Result<Vec<f32>> {
    let logits: Vec<f32> = logits_output
        .try_to_u16_vec()?
        .into_iter()
        .map(|bits| f32::from_bits(u32::from(bits) << 16))
        .collect();
    check_logits(&logits, vocabulary_size)?;
    Ok(logits)
}

pub(crate) fn check_logits(logits: &[f32], vocabulary_size: usize) -> Result<()> {
    ensure!(
        logits.len() == vocabulary_size,
        "qwen3 returned {} logits, expected {vocabulary_size}",
        logits.len(),
    );
    ensure!(
        logits.iter().all(|value| value.is_finite()),
        "qwen3 returned non-finite logits"
    );
    Ok(())
}

fn owned_state(values: Vec<Value<'_>>) -> Result<Vec<MemOwn>> {
    values
        .into_iter()
        .map(|value| match value {
            Value::MemOwn(memory) => Ok(memory),
            _ => anyhow::bail!("expected owned model-state memory"),
        })
        .collect()
}
