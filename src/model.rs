use std::{collections::HashSet, env, path::Path, sync::Arc};

use anyhow::{Result, ensure};
use catena_lang::codegen::GpuDialect;

use crate::{
    catena::InferenceOptions,
    checkpoint::read_gguf_model_config,
    harness::{
        Error, Executor,
        local::{self, Loaded, Local},
    },
    hfhub::HubCheckpoint,
    spec::{ModelArchitecture, ModelConfig, WeightDtype, weight_specs},
    text::{self, Text},
};

/// A loaded text model: plain GGUF Qwen3, Qwen3.5 and LFM3 checkpoints, and
/// Qwen3 and Qwen3.5 safetensors, run as [`harness`](crate::harness)
/// plans on a local executor.
pub struct Model {
    text: Text,
    local: Local,
    program: Loaded,
    parameter_count: usize,
    weight_byte_len: usize,
    identity: Arc<()>,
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
            HubCheckpoint::GgufPrefix { gguf, config, full } => Self::open(
                &gguf.primary,
                (**config).clone(),
                Some(full),
                options,
                configured_gpu_dialect()?,
            ),
            HubCheckpoint::Safetensors { config, .. }
                if config.architecture == ModelArchitecture::Lfm3 =>
            {
                Err(Error::Unsupported("LFM3 safetensors").into())
            }
            HubCheckpoint::Safetensors { path, config } => {
                let dir = path.parent().unwrap_or(Path::new(""));
                let local = Local::new(local::Checkpoint::new(dir), configured_gpu_dialect()?)?;
                let checkpoint = text::Safetensors::read(path, config)?;
                let text =
                    Text::open_safetensors((**config).clone(), &checkpoint, &local, options)?;
                Self::with_text(text, local)
            }
        }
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
        let path = gguf_path.as_ref();
        Self::open(path, read_gguf_model_config(path)?, None, options, dialect)
    }

    /// `full` is the complete model when `config` keeps only its leading layers.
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
        Self::with_text(text, Local::new(local::Checkpoint::new(dir), dialect)?)
    }

    fn with_text(text: Text, local: Local) -> Result<Self> {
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

    pub fn config(&self) -> &ModelConfig {
        self.text.config()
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
        self.parameter_count
    }

    pub fn weight_byte_len(&self) -> usize {
        self.weight_byte_len
    }

    pub fn is_decision(&self) -> bool {
        self.text.is_decision()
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
        Ok(Session {
            session: self.text.session(&self.local, &self.program, capacity)?,
            model: self,
        })
    }

    /// Restore an independent GPU copy; the immutable checkpoint remains reusable.
    pub fn resume_checkpoint(&self, checkpoint: &SessionCheckpoint) -> Result<Session<'_>> {
        ensure!(
            Arc::ptr_eq(&self.identity, &checkpoint.identity),
            "session checkpoint belongs to another loaded model"
        );
        Ok(Session {
            session: self
                .text
                .resume(&self.local, &self.program, &checkpoint.state)?,
            model: self,
        })
    }
}

/// Immutable, owned GPU state. Includes KV, recurrence, convolution and workspaces.
/// Checkpoints can outlive sessions, but can only be resumed by their original model.
pub struct SessionCheckpoint {
    identity: Arc<()>,
    state: text::Checkpoint<Local>,
}

impl SessionCheckpoint {
    pub fn position(&self) -> usize {
        self.state.position()
    }
    pub fn capacity(&self) -> usize {
        self.state.capacity()
    }
    pub fn byte_len(&self) -> u64 {
        self.state.byte_len()
    }
}

/// Opaque, persistent model state for one generation sequence.
pub struct Session<'model> {
    session: text::Session<'model, Local>,
    model: &'model Model,
}

impl Session<'_> {
    /// Freeze this session without copying or retaining a borrow of the model.
    pub fn into_checkpoint(self) -> Result<SessionCheckpoint> {
        Ok(SessionCheckpoint {
            identity: self.model.identity.clone(),
            state: self.session.into_checkpoint()?,
        })
    }

    /// Append a nonempty prefill batch at the current position, including position zero.
    pub fn append_next_token(&mut self, tokens: &[u64]) -> Result<u64> {
        Ok(self.session.append_next_token(tokens)?)
    }

    /// Append a nonempty prefill batch and read final-position logits.
    pub fn append_logits(&mut self, tokens: &[u64]) -> Result<Vec<f32>> {
        Ok(self.session.append_logits(tokens)?)
    }

    pub fn position(&self) -> usize {
        self.session.position()
    }

    pub fn capacity(&self) -> usize {
        self.session.capacity()
    }

    pub fn prefill_logits(&mut self, tokens: &[u64]) -> Result<Vec<f32>> {
        Ok(self.session.prefill_logits(tokens)?)
    }

    pub fn decode_logits(&mut self, token: u64) -> Result<Vec<f32>> {
        Ok(self.session.decode_logits(token)?)
    }

    pub fn prefill_next_token(&mut self, tokens: &[u64]) -> Result<u64> {
        Ok(self.session.prefill_next_token(tokens)?)
    }

    pub fn decode_next_token(&mut self, token: u64) -> Result<u64> {
        Ok(self.session.decode_next_token(token)?)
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
        Ok(self.session.generate(token, max_new, emit)?)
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
