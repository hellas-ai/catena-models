//! Native Qwen3.5 and LFM3 still-image encoding and single-turn prompt preparation.
mod config;
mod graph;
pub mod image;
mod kernels;
pub(crate) mod video;
pub use config::{ImageResize, VisionConfig, VisionKind};

use crate::checkpoint::{Checkpoint, GgufDtype};
use anyhow::{Context, Result, ensure};
use catena_lang::{
    codegen::GpuDialect,
    runtime::{Artifact, MemOwn, Runtime, Value},
};
use std::{collections::BTreeMap, path::Path, time::Instant};

pub struct VisionModel {
    runtime: Runtime,
    artifact: Artifact,
    weights: VisionWeights,
    zero: MemOwn,
    frequencies: MemOwn,
    config: VisionConfig,
}
/// Projector tensors in the GGUF, and the ones converted at load by index.
struct VisionWeights {
    checkpoint: Checkpoint,
    views: Vec<crate::checkpoint::TensorView>,
    converted: BTreeMap<usize, MemOwn>,
}
pub struct ImageEmbedding {
    pub(crate) values: MemOwn,
    pub(crate) grid: [usize; 3],
    pub(crate) width: usize,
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
            VisionWeights {
                checkpoint,
                views: weights,
                converted,
            },
            config,
        )
    }

    fn with_weights(
        runtime: Runtime,
        artifact: Artifact,
        weights: VisionWeights,
        config: VisionConfig,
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
        let VisionWeights {
            checkpoint,
            views,
            converted,
        } = &self.weights;
        for (i, tensor) in views.iter().enumerate() {
            let mem = if let Some(mem) = converted.get(&i) {
                mem.as_ref()
            } else {
                checkpoint.gpu_ref(tensor)?
            };
            args.push(mem.into());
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
            values,
            grid: patches.grid,
            width: self.config.output_size,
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
