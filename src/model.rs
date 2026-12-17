use std::{collections::HashSet, env, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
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
    vision::{Image, ImagePrompt, Vision, VisionKind, image::ImagePatches},
};

/// A loaded text model: plain GGUF Qwen3, Qwen3.5 and LFM3 checkpoints, and
/// Qwen3, Qwen3.5 and LFM3 safetensors, run as [`harness`](crate::harness)
/// plans on a local executor. GGUF Qwen3.5 and LFM3 models loaded with a
/// projector also take image prompts, encoded by the vision program into
/// the session's state.
pub struct Model {
    text: Text,
    local: Local,
    program: Loaded,
    parameter_count: usize,
    weight_byte_len: usize,
    identity: Arc<()>,
    /// The vision program and its loaded form, for image prompts.
    vision: Option<(Vision, Loaded)>,
}

/// The mount of a projector from another directory than the text model.
const MMPROJ: &str = "mmproj";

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

    /// Read the images at `paths` as patches, with the images they make for
    /// a prompt once a session encodes them.
    pub fn open_images(&self, paths: &[impl AsRef<Path>]) -> Result<Vec<(ImagePatches, Image)>> {
        let (vision, _) = self.vision()?;
        paths
            .iter()
            .enumerate()
            .map(|(i, path)| {
                let patches = ImagePatches::open(path.as_ref(), vision.config())?;
                let image = vision.image(&patches, &format!("image-{i}"));
                Ok((patches, image))
            })
            .collect()
    }

    fn vision(&self) -> Result<&(Vision, Loaded)> {
        self.vision
            .as_ref()
            .context("load the model with a projector for image prompts")
    }

    /// Load the GGUF `checkpoint` and the projector GGUF `mmproj` for image
    /// prompts, resizing images to at most `max_pixels` where given.
    pub fn load_checkpoint_for_images(
        checkpoint: &HubCheckpoint,
        mmproj: &Path,
        options: InferenceOptions,
        max_pixels: Option<usize>,
    ) -> Result<Self> {
        let HubCheckpoint::Gguf(gguf) = checkpoint else {
            return Err(Error::Unsupported("image prompts without a whole GGUF text model").into());
        };
        let path = &gguf.primary;
        let config = read_gguf_model_config(path)?;
        ensure!(
            config.is_qwen35() || config.architecture == ModelArchitecture::Lfm3,
            "image prompts require a Qwen3.5 or LFM3 model"
        );
        let file = mmproj
            .file_name()
            .and_then(|name| name.to_str())
            .context("projector path has no file name")?;
        let mounts = [
            ("", path.parent().unwrap_or(Path::new(""))),
            (MMPROJ, mmproj.parent().unwrap_or(Path::new(""))),
        ];
        let local = Local::new(
            local::Checkpoint::mounted(mounts),
            configured_gpu_dialect()?,
        )?;
        let vision = Vision::open(mmproj, &format!("{MMPROJ}/{file}"), &local, max_pixels)?;
        let vision_config = vision.config();
        ensure!(
            (vision_config.kind == VisionKind::Lfm3)
                == (config.architecture == ModelArchitecture::Lfm3),
            "projector family does not match language model"
        );
        ensure!(
            vision_config.output_size == config.hidden_size,
            "projector output width does not match language model"
        );
        let text = Text::open_gguf_for_images(path, config, options)?;
        let program = local.load(vision.program())?;
        local.prepare(vision.weights())?;
        let mut model = Self::with_text(text, local)?;
        model.vision = Some((vision, program));
        Ok(model)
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
            vision: None,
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

    /// Encode `images`, which [`Model::open_images`] made, into this session's state.
    pub fn encode_images(&mut self, images: &[(ImagePatches, Image)]) -> Result<()> {
        let (vision, program) = self.model.vision()?;
        for (patches, image) in images {
            let plan = vision.encode(patches, &image.slot)?;
            self.session.run_plan(program, &plan)?;
        }
        Ok(())
    }

    /// Prefill `prompt`, whose images this session encoded, and return the next token.
    pub fn prefill_image_prompt(&mut self, prompt: &ImagePrompt) -> Result<u64> {
        Ok(self.session.prefill_image_prompt(prompt)?)
    }

    /// Prefill `prompt` and read its final-position logits.
    pub fn prefill_image_logits(&mut self, prompt: &ImagePrompt) -> Result<Vec<f32>> {
        Ok(self.session.prefill_image_logits(prompt)?)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a GPU and the Qwen3.5-0.8B GGUF with its projector"]
    fn image_prompt_names_a_red_image() -> anyhow::Result<()> {
        let repo = "unsloth/Qwen3.5-0.8B-GGUF";
        let checkpoint = crate::hfhub::download_model(repo)?;
        let projector = crate::hfhub::download_mmproj(repo)?;
        let tokenizer = checkpoint.tokenizer()?;
        let model =
            Model::load_checkpoint_for_images(&checkpoint, &projector, Default::default(), None)?;
        let (vision, _) = model.vision()?;
        let (w, h) = (64, 64);
        let rgb = [255, 0, 0].repeat(w * h);
        let patches = ImagePatches::from_rgb(&rgb, w, h, vision.config())?;
        let image = vision.image(&patches, "image-0");
        let prompt = ImagePrompt::new(
            &tokenizer,
            "What colour is this image? Answer in one word.",
            vec![image.clone()],
        )?;
        let mut session = model.session(prompt.tokens().len() + 16)?;
        session.encode_images(&[(patches, image)])?;
        let mut tokens = vec![session.prefill_image_prompt(&prompt)?];
        while tokens.len() < 8 {
            tokens.push(session.decode_next_token(*tokens.last().unwrap())?);
        }
        let answer = tokenizer.decode(&tokens, true)?;
        assert!(answer.to_lowercase().contains("red"), "answered {answer:?}");
        Ok(())
    }
}
