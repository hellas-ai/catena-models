//! Native Qwen3.5 and LFM3 still-image encoding and single-turn prompt preparation.
mod config;
mod graph;
pub mod image;
mod kernels;
mod lfm3_checkpoint;
mod qwen_checkpoint;
pub(crate) use qwen_checkpoint::is_vision_tensor as is_qwen_vision_tensor;
pub(crate) mod video;
pub use config::{ImageResize, VisionConfig, VisionKind};

use crate::{
    checkpoint::{Checkpoint, GgufDtype},
    tokenizer::QwenTokenizer,
};
use anyhow::{Context, Result, ensure};
use catena_lang::{
    codegen::GpuDialect,
    runtime::{Artifact, MemOwn, Runtime, Value},
};
use std::{collections::BTreeMap, path::Path, rc::Rc, time::Instant};

pub struct VisionModel {
    runtime: Runtime,
    artifact: Artifact,
    weights: VisionWeights,
    zero: MemOwn,
    frequencies: MemOwn,
    config: VisionConfig,
    dialect: GpuDialect,
}
enum VisionWeights {
    Gguf {
        checkpoint: Checkpoint,
        views: Vec<crate::checkpoint::TensorView>,
        converted: BTreeMap<usize, MemOwn>,
    },
    Safetensors(Vec<MemOwn>),
}
pub struct ImageEmbedding {
    pub(crate) kind: VisionKind,
    pub(crate) values: MemOwn,
    pub(crate) grid: [usize; 3],
    pub(crate) width: usize,
    pub(crate) dialect: GpuDialect,
}
impl ImageEmbedding {
    pub fn grid(&self) -> [usize; 3] {
        self.grid
    }
    pub fn token_count(&self) -> usize {
        self.grid[1] * self.grid[2] / 4
    }
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        Ok(self.values.try_to_f32_vec()?)
    }
}
fn one_memory(mut outputs: Vec<Value<'_>>) -> Result<MemOwn> {
    ensure!(outputs.len() == 1, "vision output ABI mismatch");
    match outputs.pop().unwrap() {
        Value::MemOwn(m) => Ok(m),
        _ => anyhow::bail!("vision returned non-memory output"),
    }
}
impl VisionModel {
    pub fn load_gguf(
        path: impl AsRef<Path>,
        dialect: GpuDialect,
        max_pixels: Option<usize>,
    ) -> Result<Self> {
        Self::load_projector(path.as_ref(), dialect, max_pixels, false)
    }

    pub(crate) fn load_video_gguf(path: &Path, dialect: GpuDialect) -> Result<Self> {
        Self::load_projector(path, dialect, None, true)
    }

    fn load_projector(
        path: &Path,
        dialect: GpuDialect,
        max_pixels: Option<usize>,
        video: bool,
    ) -> Result<Self> {
        let mut config = VisionConfig::from_gguf(path)?;
        ensure!(
            !video || config.kind == VisionKind::Lfm3,
            "video requires the LFM3 vision projector"
        );
        if let Some(max) = max_pixels {
            config.max_pixels = max;
        }
        config.validate()?;
        let specs = config.weight_specs(path)?;
        // Omni stores its audio encoder and codec alongside the LFM3 vision tensors.
        let auxiliary: &[_] = match config.kind {
            VisionKind::Lfm3 => &["a.", "mm.a."],
            VisionKind::Qwen35 => &[],
        };
        let checkpoint = Checkpoint::open_inventory(path, &specs, None, auxiliary, dialect)
            .context("loading vision/projector GGUF (convert quantized projectors with --mmproj --outtype bf16)")?;
        let names = specs.iter().map(|s| s.gguf_name.clone()).collect();
        let (runtime, artifact) = load_graph(&config, names, dialect, video)?;
        let weights = specs
            .iter()
            .map(|s| checkpoint.tensor_view(s))
            .collect::<Result<Vec<_>>>()?;
        let mut converted = BTreeMap::new();
        // Vision kernels accept F32 matrices. Widen BF16 once on the GPU;
        // keep the immutable GGUF mapping alive for native F32 tensors.
        for (i, tensor) in weights.iter().enumerate() {
            if tensor.dtype == GgufDtype::F16 {
                converted.insert(i, runtime.mem_f32(&checkpoint.f16_values(tensor)?)?);
            } else if tensor.dtype == GgufDtype::Bf16 {
                let mem = one_memory(artifact.exec_values(
                    "vision.widen-bf16",
                    vec![
                        checkpoint.gpu_ref(tensor)?.into(),
                        (tensor.byte_len as u64 / 2).into(),
                    ],
                )?)?;
                converted.insert(i, mem);
            }
        }
        Self::with_weights(
            runtime,
            artifact,
            VisionWeights::Gguf {
                checkpoint,
                views: weights,
                converted,
            },
            config,
            dialect,
        )
    }

    pub fn load_qwen_safetensors(
        path: &Path,
        dialect: GpuDialect,
        max_pixels: Option<usize>,
    ) -> Result<Self> {
        let mut config = qwen_checkpoint::config(path)?;
        if let Some(max) = max_pixels {
            config.max_pixels = max;
        }
        config.validate()?;
        let bindings = qwen_checkpoint::bindings(&config);
        let mut graph_config = config.clone();
        graph_config.intermediate_size = config.intermediate_size.next_multiple_of(32);
        let names = bindings
            .iter()
            .map(|binding| binding.name.clone())
            .collect();
        let (runtime, artifact) = load_graph(&graph_config, names, dialect, false)?;
        let weights = qwen_checkpoint::load_weights(
            path,
            &config,
            graph_config.intermediate_size,
            &bindings,
            &runtime,
        )?;
        Self::with_weights(
            runtime,
            artifact,
            VisionWeights::Safetensors(weights),
            config,
            dialect,
        )
    }

    pub fn load_lfm3_safetensors(
        path: &Path,
        dialect: GpuDialect,
        max_pixels: Option<usize>,
    ) -> Result<Self> {
        let mut config = lfm3_checkpoint::config(path)?;
        if let Some(max) = max_pixels {
            config.max_pixels = max;
        }
        config.validate()?;
        let shapes = config.lfm3_shapes();
        let names = shapes.iter().map(|(name, _)| name.clone()).collect();
        let (runtime, artifact) = load_graph(&config, names, dialect, false)?;
        let weights = lfm3_checkpoint::load_weights(path, &shapes, &runtime)?;
        Self::with_weights(
            runtime,
            artifact,
            VisionWeights::Safetensors(weights),
            config,
            dialect,
        )
    }

    fn with_weights(
        runtime: Runtime,
        artifact: Artifact,
        weights: VisionWeights,
        config: VisionConfig,
        dialect: GpuDialect,
    ) -> Result<Self> {
        let zero_width = if config.kind == VisionKind::Lfm3 {
            (4 * config.hidden_size)
                .max(config.intermediate_size)
                .max(config.output_size)
        } else {
            config.hidden_size
        };
        let zero = runtime.mem_f32(&vec![0.0; zero_width])?;
        let dim = config.hidden_size / config.heads;
        let inv: Vec<_> = (0..dim / 4)
            .map(|i| config.rope_theta.powf(-4. * i as f32 / dim as f32))
            .collect();
        let frequencies = runtime.mem_f32(&inv)?;
        Ok(Self {
            runtime,
            artifact,
            weights,
            zero,
            frequencies,
            config,
            dialect,
        })
    }
    pub fn config(&self) -> &VisionConfig {
        &self.config
    }
    pub fn encode_image(&self, path: impl AsRef<Path>) -> Result<ImageEmbedding> {
        let started = Instant::now();
        let patches = image::ImagePatches::open(path.as_ref(), &self.config)?;
        eprintln!(
            "image {} resized to {}x{}, {} vision tokens ({:.2?} preprocessing)",
            path.as_ref().display(),
            patches.resized_size[1],
            patches.resized_size[0],
            patches.grid[1] * patches.grid[2] / 4,
            started.elapsed()
        );
        self.encode_patches(&patches)
    }
    pub fn encode_patches(&self, patches: &image::ImagePatches) -> Result<ImageEmbedding> {
        self.encode(patches, None)
    }

    pub(crate) fn encode_frame_pair(
        &self,
        patches: &image::ImagePatches,
        second: &image::ImagePatches,
    ) -> Result<ImageEmbedding> {
        ensure!(
            patches.grid == second.grid && patches.pixels.len() == second.pixels.len(),
            "video frames must have the same patch grid"
        );
        self.encode(patches, Some(second))
    }

    fn encode(
        &self,
        patches: &image::ImagePatches,
        second: Option<&image::ImagePatches>,
    ) -> Result<ImageEmbedding> {
        let rows = patches.grid[1]
            .checked_mul(patches.grid[2])
            .context("image grid overflow")?;
        ensure!(
            patches.grid[0] == 1
                && patches.grid[1].is_multiple_of(2)
                && patches.grid[2].is_multiple_of(2)
                && rows > 0,
            "invalid still-image grid"
        );
        ensure!(
            patches.pixels.len() == rows * 3 * self.config.patch_size * self.config.patch_size
                && patches.positions.len() == rows * 2
                && patches.bilinear_indices.len() == rows * 4
                && patches.bilinear_weights.len() == rows * 4,
            "image patch buffer mismatch"
        );
        ensure!(
            patches
                .bilinear_indices
                .iter()
                .all(|&i| i < (self.config.position_side * self.config.position_side) as u64),
            "image interpolation index out of range"
        );
        ensure!(
            patches
                .positions
                .as_chunks::<2>()
                .0
                .iter()
                .all(|p| p[0] < patches.grid[1] as u64 && p[1] < patches.grid[2] as u64),
            "image rotary position out of range"
        );
        ensure!(
            patches.pixels.iter().all(|v| v.is_finite())
                && patches
                    .bilinear_weights
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|w| w.iter().all(|v| v.is_finite() && *v >= 0.)
                        && (w.iter().sum::<f32>() - 1.).abs() < 1e-5),
            "invalid image pixels or interpolation weights"
        );
        if self.config.kind == VisionKind::Lfm3 {
            ensure!(patches.positions.chunks_exact(2).enumerate().all(|(i,p)|p == [(i/patches.grid[2]) as u64,(i%patches.grid[2]) as u64]),"LFM3 vision patches must be in raster order");
        }
        let pixels = self.runtime.mem_f32(&patches.pixels)?;
        let positions = self.runtime.mem_u64(&patches.positions)?;
        let indices = self.runtime.mem_u64(&patches.bilinear_indices)?;
        let coefficients = self.runtime.mem_f32(&patches.bilinear_weights)?;
        let mut args = Vec::new();
        let entry = if let Some(second) = second {
            args.push(pixels.into());
            args.push(self.runtime.mem_f32(&second.pixels)?.into());
            "vision.encode-video-pair"
        } else {
            args.push(pixels.as_ref().into());
            "vision.encode"
        };
        args.extend([
            positions.as_ref().into(),
            indices.as_ref().into(),
            coefficients.as_ref().into(),
            self.frequencies.as_ref().into(),
        ]);
        if self.config.kind == VisionKind::Lfm3 {
            args.push((patches.grid[2] as u64).into());
        }
        match &self.weights {
            VisionWeights::Gguf {
                checkpoint,
                views,
                converted,
            } => {
                for (i, tensor) in views.iter().enumerate() {
                    let mem = if let Some(mem) = converted.get(&i) {
                        mem.as_ref()
                    } else {
                        checkpoint.gpu_ref(tensor)?
                    };
                    args.push(mem.into());
                }
            }
            VisionWeights::Safetensors(weights) => {
                args.extend(weights.iter().map(|mem| mem.as_ref().into()))
            }
        }
        args.push(self.zero.as_ref().into());
        let started = Instant::now();
        let values = one_memory(self.artifact.exec_values(entry, args)?)?;
        ensure!(
            values.byte_len() == (rows / 4 * self.config.output_size * 4) as u64,
            "vision embedding length mismatch"
        );
        if second.is_none() {
            eprintln!("vision encoding: {:.2?}", started.elapsed());
        }
        Ok(ImageEmbedding {
            kind: self.config.kind,
            values,
            grid: patches.grid,
            width: self.config.output_size,
            dialect: self.dialect,
        })
    }
}

fn load_graph(
    config: &VisionConfig,
    mut names: Vec<String>,
    dialect: GpuDialect,
    video: bool,
) -> Result<(Runtime, Artifact)> {
    names.push("__zero".into());
    let source = if video {
        kernels::video_source(config, &names)
    } else {
        kernels::source(config, &names)
    };
    crate::catena::load_runtime(crate::catena::runtime_sources(&source), dialect)
        .context("compiling vision encoder/projector graph")
}

pub(crate) struct ImageSpan {
    pub start: usize,
    pub len: usize,
}
/// Validated single-turn prompt. GPU image embeddings remain owned by this value.
pub struct PreparedMultimodalPrompt {
    pub(crate) tokens: Vec<u64>,
    pub(crate) positions: Vec<[u64; 3]>,
    pub(crate) spans: Vec<ImageSpan>,
    pub(crate) images: Vec<Rc<ImageEmbedding>>,
    pub(crate) next_rope_position: u64,
}
impl PreparedMultimodalPrompt {
    pub fn new(
        tokenizer: &QwenTokenizer,
        prompt: &str,
        images: Vec<ImageEmbedding>,
    ) -> Result<Self> {
        ensure!(
            !images.is_empty(),
            "multimodal prompt requires at least one image"
        );
        ensure!(
            images.iter().all(|image| image.kind == images[0].kind),
            "cannot mix projector families"
        );
        if images[0].kind == VisionKind::Lfm3 {
            return Self::lfm3(tokenizer, prompt, images);
        }
        let start = tokenizer.special_token_id("<|vision_start|>")?;
        let end = tokenizer.special_token_id("<|vision_end|>")?;
        let pad = tokenizer.special_token_id("<|image_pad|>")?;
        for token in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
            tokenizer.special_token_id(token)?;
        }
        // Tokenize ordinary content separately so prompt text cannot introduce unmatched image spans.
        let content = tokenizer.encode_without_special_tokens(prompt.trim())?;
        let video = tokenizer.special_token_id("<|video_pad|>").ok();
        ensure!(
            !content
                .iter()
                .any(|&t| t == start || t == end || t == pad || video == Some(t)),
            "prompt text contains reserved vision tokens"
        );
        let mut tokens = tokenizer.encode_without_special_tokens("<|im_start|>user\n")?;
        let mut spans = Vec::new();
        for image in &images {
            tokens.push(start);
            let len = image.token_count();
            ensure!(
                len > 0 && image.grid[0] == 1,
                "empty or non-still image embedding"
            );
            spans.push(ImageSpan {
                start: tokens.len(),
                len,
            });
            tokens.resize(
                tokens
                    .len()
                    .checked_add(len)
                    .context("image prompt length overflow")?,
                pad,
            );
            tokens.push(end);
        }
        tokens.extend(content);
        tokens.extend(tokenizer.encode_without_special_tokens(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )?);
        let (positions, next_rope_position) = prompt_positions(tokens.len(), &spans, &images)?;
        Ok(Self {
            tokens,
            positions,
            spans,
            images: images.into_iter().map(Rc::new).collect(),
            next_rope_position,
        })
    }

    pub fn qwen_chat(
        tokenizer: &QwenTokenizer,
        prompt: &str,
        images: Vec<ImageEmbedding>,
    ) -> Result<Self> {
        ensure!(
            !images.is_empty() && images.iter().all(|image| image.kind == VisionKind::Qwen35),
            "Qwen image prompt requires Qwen image embeddings"
        );
        let marker = tokenizer.special_token_id("<|image_pad|>")?;
        let start = tokenizer.special_token_id("<|vision_start|>")?;
        let end = tokenizer.special_token_id("<|vision_end|>")?;
        let video = tokenizer.special_token_id("<|video_pad|>").ok();
        ensure!(
            !tokenizer
                .encode_without_special_tokens(prompt)?
                .iter()
                .any(|&id| [marker, start, end].contains(&id) || video == Some(id)),
            "prompt text contains reserved vision tokens"
        );
        let rendered = render_image_chat(tokenizer, prompt, images.len())?;
        let image_refs = images.into_iter().map(Rc::new).collect::<Vec<_>>();
        let mut prepared = Self::expand_markers(tokenizer, &rendered, &image_refs, marker)?;
        let grids = prepared
            .images
            .iter()
            .map(|image| image.grid)
            .collect::<Vec<_>>();
        (prepared.positions, prepared.next_rope_position) =
            position_ids(prepared.tokens.len(), &prepared.spans, &grids)?;
        Ok(prepared)
    }

    /// Expand trusted image markers in an already-rendered decision prompt.
    pub(crate) fn from_rendered(
        tokenizer: &QwenTokenizer,
        rendered: &str,
        images: &[Rc<ImageEmbedding>],
    ) -> Result<Self> {
        let marker = tokenizer.special_token_id("<|image|>")?;
        Self::expand_markers(tokenizer, rendered, images, marker)
    }

    fn expand_markers(
        tokenizer: &QwenTokenizer,
        rendered: &str,
        images: &[Rc<ImageEmbedding>],
        marker: u64,
    ) -> Result<Self> {
        let mut tokens = Vec::new();
        let mut spans = Vec::new();
        for token in tokenizer.encode_without_special_tokens(rendered)? {
            if token == marker {
                let image = images
                    .get(spans.len())
                    .context("extra image marker in prompt")?;
                let len = image.token_count();
                ensure!(len > 0, "empty image embedding");
                spans.push(ImageSpan {
                    start: tokens.len(),
                    len,
                });
                tokens.resize(
                    tokens
                        .len()
                        .checked_add(len)
                        .context("image prompt overflow")?,
                    marker,
                );
            } else {
                tokens.push(token);
            }
        }
        ensure!(spans.len() == images.len(), "image marker count mismatch");
        let next_rope_position = tokens.len() as u64;
        Ok(Self {
            positions: (0..tokens.len()).map(|i| [i as u64; 3]).collect(),
            tokens,
            spans,
            images: images.to_vec(),
            next_rope_position,
        })
    }

    fn lfm3(tokenizer: &QwenTokenizer, prompt: &str, images: Vec<ImageEmbedding>) -> Result<Self> {
        let pad = tokenizer.special_token_id("<|image|>")?;
        let reserved = [
            pad,
            tokenizer.special_token_id("<|vision_start|>")?,
            tokenizer.special_token_id("<|vision_end|>")?,
            tokenizer.special_token_id("<|video|>")?,
        ];
        let content = tokenizer.encode_without_special_tokens(prompt.trim())?;
        ensure!(
            !content.iter().any(|id| reserved.contains(id)),
            "prompt text contains reserved vision tokens"
        );
        let rendered = render_image_chat(tokenizer, prompt, images.len())?;
        let images = images.into_iter().map(Rc::new).collect::<Vec<_>>();
        Self::expand_markers(tokenizer, &rendered, &images, pad)
    }
    pub fn tokens(&self) -> &[u64] {
        &self.tokens
    }
    pub fn positions(&self) -> &[[u64; 3]] {
        &self.positions
    }
    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }
    pub fn rope_delta(&self) -> i64 {
        self.next_rope_position as i64 - self.tokens.len() as i64
    }
}
fn render_image_chat(
    tokenizer: &QwenTokenizer,
    prompt: &str,
    image_count: usize,
) -> Result<String> {
    let mut environment = minijinja::Environment::new();
    environment.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    environment.add_function(
        "raise_exception",
        |message: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                message,
            ))
        },
    );
    let template = tokenizer
        .chat_template()
        .context("checkpoint is missing its image chat template")?;
    let template = template
        .replace("{%- generation -%}", "")
        .replace("{%- endgeneration -%}", "")
        .replace("{% generation %}", "")
        .replace("{% endgeneration %}", "");
    environment.add_template_owned("chat", template)?;
    let mut content = (0..image_count)
        .map(|_| serde_json::json!({"type":"image"}))
        .collect::<Vec<_>>();
    content.push(serde_json::json!({"type": "text", "text": prompt.trim()}));
    let messages = [serde_json::json!({"role": "user", "content": content})];
    let rendered = environment
        .get_template("chat")?
        .render(minijinja::context! {
            messages => messages,
            tools => Vec::<serde_json::Value>::new(),
            enable_thinking => false,
            add_generation_prompt => true,
            bos_token => tokenizer.bos_token(),
            eos_token => tokenizer.eos_token(),
        })?;
    Ok(rendered)
}

fn prompt_positions(
    len: usize,
    spans: &[ImageSpan],
    images: &[ImageEmbedding],
) -> Result<(Vec<[u64; 3]>, u64)> {
    let grids: Vec<_> = images.iter().map(|image| image.grid).collect();
    position_ids(len, spans, &grids)
}
fn position_ids(
    len: usize,
    spans: &[ImageSpan],
    grids: &[[usize; 3]],
) -> Result<(Vec<[u64; 3]>, u64)> {
    ensure!(spans.len() == grids.len(), "image span count mismatch");
    let mut out = Vec::with_capacity(len);
    let mut pos = 0_u64;
    for (span, grid) in spans.iter().zip(grids) {
        ensure!(
            span.start >= out.len()
                && grid[0] == 1
                && grid[1] > 0
                && grid[2] > 0
                && grid[1].is_multiple_of(2)
                && grid[2].is_multiple_of(2),
            "invalid image span/grid"
        );
        while out.len() < span.start {
            out.push([pos; 3]);
            pos += 1;
        }
        let h = grid[1] / 2;
        let w = grid[2] / 2;
        ensure!(
            h.checked_mul(w) == Some(span.len)
                && span.start.checked_add(span.len).is_some_and(|n| n <= len),
            "image span length mismatch"
        );
        for y in 0..h {
            for x in 0..w {
                out.push([pos, pos + y as u64, pos + x as u64]);
            }
        }
        pos += h.max(w) as u64;
    }
    while out.len() < len {
        out.push([pos; 3]);
        pos += 1;
    }
    ensure!(out.len() == len, "position length mismatch");
    Ok((out, pos))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_span_rejected() {
        assert!(position_ids(5, &[ImageSpan { start: 3, len: 4 }], &[[1, 4, 4]]).is_err());
    }
}

#[cfg(test)]
mod reference_tests {
    use super::*;
    #[test]
    fn positions_match_pinned_transformers_two_image_fixture() -> Result<()> {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/qwen35-images.json"))?;
        let tokens = reference["tokens"].as_array().unwrap();
        let mut spans = vec![];
        let mut index = 0;
        while index < tokens.len() {
            if tokens[index].as_u64() == Some(248056) {
                let start = index;
                while index < tokens.len() && tokens[index].as_u64() == Some(248056) {
                    index += 1;
                }
                spans.push(ImageSpan {
                    start,
                    len: index - start,
                });
            } else {
                index += 1;
            }
        }
        let grids: Vec<[usize; 3]> = serde_json::from_value(reference["grids"].clone())?;
        let (positions, next) = position_ids(tokens.len(), &spans, &grids)?;
        assert_eq!(serde_json::json!(positions), reference["positions"]);
        assert_eq!(
            next as i64 - tokens.len() as i64,
            reference["rope_delta"].as_i64().unwrap()
        );
        Ok(())
    }
}
