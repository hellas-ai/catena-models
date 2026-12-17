//! Native Qwen3.5 and LFM3 still-image encoding and single-turn prompt preparation.
mod config;
mod graph;
pub mod image;
mod kernels;
mod prompt;
pub(crate) mod video;
pub use config::{ImageResize, VisionConfig, VisionKind};
pub use prompt::{Image, ImagePrompt, ImageSpan};

use crate::{
    checkpoint::{Checkpoint, GgufDtype},
    harness::{Arg, Buffer, Call, Data, Plan, Program, Tensor, Tensors},
};
use anyhow::{Context, Result, anyhow, ensure};
use catena_lang::{
    codegen::GpuDialect,
    runtime::{Artifact, MemOwn, Runtime, Value},
};
use safetensors::Dtype;
use std::{collections::BTreeMap, path::Path, time::Instant};

/// The vision encoder and projector of a GGUF projector file, as a harness
/// program. Setup widens BF16 tensors to the F32 its kernels read; each
/// image is one plan whose embedding stays in the caller's state as a slot.
pub struct Vision {
    config: VisionConfig,
    program: Program,
    weights: Vec<Arg>,
}

const ENCODE: &str = "vision.encode";
const ENCODE_PAIR: &str = "vision.encode-video-pair";

impl Vision {
    /// Open the projector at `path`, the file `file` that `tensors`
    /// describes, resizing images to at most `max_pixels` where given.
    pub fn open(
        path: &Path,
        file: &str,
        tensors: &impl Tensors,
        max_pixels: Option<usize>,
    ) -> Result<Self> {
        Self::open_projector(path, file, tensors, max_pixels, false)
    }

    /// Open the LFM3 projector at `path` for video, whose program encodes
    /// a pair of frames into one embedding with [`Vision::encode_pair`].
    pub fn open_video(path: &Path, file: &str, tensors: &impl Tensors) -> Result<Self> {
        Self::open_projector(path, file, tensors, None, true)
    }

    fn open_projector(
        path: &Path,
        file: &str,
        tensors: &impl Tensors,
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
        let mut setup = Vec::new();
        let mut weights = Vec::new();
        for spec in &specs {
            let tensor = Tensor {
                file: file.to_owned(),
                name: spec.gguf_name.clone(),
            };
            match tensors.tensor(file, &spec.gguf_name, &spec.shape)? {
                Dtype::F32 => weights.push(Arg::Tensor(tensor)),
                Dtype::BF16 => {
                    let slot = format!("vision-{}", setup.len());
                    setup.push(Call {
                        entry: "vision.widen-bf16".into(),
                        args: vec![Arg::Tensor(tensor), Arg::U64(spec.element_count() as u64)],
                        bind: vec![Some(slot.clone())],
                    });
                    weights.push(Arg::Slot(slot));
                }
                dtype => {
                    return Err(anyhow!(
                        "{}: vision projector tensors must be F32 or BF16, not {dtype:?}",
                        spec.gguf_name
                    ));
                }
            }
        }
        let mut names: Vec<_> = specs.into_iter().map(|s| s.gguf_name).collect();
        names.push("__zero".into());
        let source = if video {
            kernels::video_source(&config, &names)
        } else {
            kernels::source(&config, &names)
        };
        Ok(Self {
            config,
            program: Program { source, setup },
            weights,
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.config
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    /// The projector tensors every plan passes as stored.
    pub fn weights(&self) -> impl Iterator<Item = &Tensor> {
        self.weights.iter().filter_map(|arg| match arg {
            Arg::Tensor(tensor) => Some(tensor),
            _ => None,
        })
    }

    /// The image `patches` will be once encoded into slot `slot`, for a prompt.
    pub fn image(&self, patches: &image::ImagePatches, slot: &str) -> Image {
        Image {
            slot: slot.to_owned(),
            grid: patches.grid,
            kind: self.config.kind,
        }
    }

    /// The plan that encodes `patches` into the kept slot `slot`.
    pub fn encode(&self, patches: &image::ImagePatches, slot: &str) -> Result<Plan> {
        self.encode_frames(patches, None, slot)
    }

    /// The plan that encodes two video frames of one grid into the kept
    /// slot `slot`, with a program from [`Vision::open_video`].
    pub fn encode_pair(
        &self,
        first: &image::ImagePatches,
        second: &image::ImagePatches,
        slot: &str,
    ) -> Result<Plan> {
        ensure!(
            first.grid == second.grid && first.pixels.len() == second.pixels.len(),
            "video frames must have the same patch grid"
        );
        self.encode_frames(first, Some(second), slot)
    }

    fn encode_frames(
        &self,
        patches: &image::ImagePatches,
        second: Option<&image::ImagePatches>,
        slot: &str,
    ) -> Result<Plan> {
        check_patches(&self.config, patches)?;
        let mut inputs = vec![("pixels", Data::F32(patches.pixels.clone()))];
        if let Some(second) = second {
            inputs.push(("second-pixels", Data::F32(second.pixels.clone())));
        }
        inputs.extend([
            ("positions", Data::U64(patches.positions.clone())),
            ("indices", Data::U64(patches.bilinear_indices.clone())),
            ("coefficients", Data::F32(patches.bilinear_weights.clone())),
            ("frequencies", Data::F32(frequencies(&self.config))),
        ]);
        let inputs: Vec<_> = inputs
            .into_iter()
            .map(|(name, data)| Buffer {
                name: name.into(),
                data,
            })
            .collect();
        let mut args: Vec<_> = inputs.iter().map(|b| Arg::Input(b.name.clone())).collect();
        if self.config.kind == VisionKind::Lfm3 {
            args.push(Arg::U64(patches.grid[2] as u64));
        }
        args.extend(self.weights.iter().cloned());
        args.push(Arg::Zeroed(4 * zero_width(&self.config) as u64));
        Ok(Plan {
            inputs,
            calls: vec![Call {
                entry: if second.is_some() {
                    ENCODE_PAIR
                } else {
                    ENCODE
                }
                .into(),
                args,
                bind: vec![Some(slot.to_owned())],
            }],
            keep: vec![slot.to_owned()],
            ..Plan::default()
        })
    }
}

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
        Self::load_projector(path.as_ref(), dialect, max_pixels)
    }

    fn load_projector(path: &Path, dialect: GpuDialect, max_pixels: Option<usize>) -> Result<Self> {
        let mut config = VisionConfig::from_gguf(path)?;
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
        let (runtime, artifact) = load_graph(&config, names, dialect)?;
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
        let zero = runtime.mem_f32(&vec![0.0; zero_width(&config)])?;
        let frequencies = runtime.mem_f32(&frequencies(&config))?;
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
        let rows = check_patches(&self.config, patches)?;
        let pixels = self.runtime.mem_f32(&patches.pixels)?;
        let positions = self.runtime.mem_u64(&patches.positions)?;
        let indices = self.runtime.mem_u64(&patches.bilinear_indices)?;
        let coefficients = self.runtime.mem_f32(&patches.bilinear_weights)?;
        let mut args = vec![pixels.as_ref().into()];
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
        let values = one_memory(self.artifact.exec_values(ENCODE, args)?)?;
        ensure!(
            values.byte_len() == (rows / 4 * self.config.output_size * 4) as u64,
            "vision embedding length mismatch"
        );
        eprintln!("vision encoding: {:.2?}", started.elapsed());
        Ok(ImageEmbedding {
            values,
            grid: patches.grid,
        })
    }
}

/// Check `patches` against what the encoder reads, and return its patch count.
fn check_patches(config: &VisionConfig, patches: &image::ImagePatches) -> Result<usize> {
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
        patches.pixels.len() == rows * 3 * config.patch_size * config.patch_size
            && patches.positions.len() == rows * 2
            && patches.bilinear_indices.len() == rows * 4
            && patches.bilinear_weights.len() == rows * 4,
        "image patch buffer mismatch"
    );
    ensure!(
        patches
            .bilinear_indices
            .iter()
            .all(|&i| i < (config.position_side * config.position_side) as u64),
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
    if config.kind == VisionKind::Lfm3 {
        ensure!(
            patches
                .positions
                .chunks_exact(2)
                .enumerate()
                .all(|(i, p)| p == [(i / patches.grid[2]) as u64, (i % patches.grid[2]) as u64]),
            "LFM3 vision patches must be in raster order"
        );
    }
    Ok(rows)
}

/// The rotary inverse frequencies of each attention head.
fn frequencies(config: &VisionConfig) -> Vec<f32> {
    let dim = config.hidden_size / config.heads;
    (0..dim / 4)
        .map(|i| config.rope_theta.powf(-4. * i as f32 / dim as f32))
        .collect()
}

/// The F32 width of the zero row the encoder reads.
fn zero_width(config: &VisionConfig) -> usize {
    if config.kind == VisionKind::Lfm3 {
        (4 * config.hidden_size)
            .max(config.intermediate_size)
            .max(config.output_size)
    } else {
        config.hidden_size
    }
}

fn load_graph(
    config: &VisionConfig,
    mut names: Vec<String>,
    dialect: GpuDialect,
) -> Result<(Runtime, Artifact)> {
    names.push("__zero".into());
    let source = kernels::source(config, &names);
    crate::catena::load_runtime(crate::catena::runtime_sources(&source), dialect)
        .context("compiling vision encoder/projector graph")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{Executor, Output, local};

    /// Encode a synthetic image through the harness plan and through the
    /// runtime-held encoder, and compare the embeddings.
    fn encode_like_vision_model(projector: &Path) -> Result<()> {
        let dialect = crate::model::configured_gpu_dialect()?;
        let dir = projector.parent().context("projector has no directory")?;
        let file = projector
            .file_name()
            .and_then(|name| name.to_str())
            .context("projector has no file name")?;
        let local = local::Local::new(local::Checkpoint::new(dir), dialect)?;
        let vision = Vision::open(projector, file, &local, None)?;
        let program = local.load(vision.program())?;
        local.prepare(vision.weights())?;

        let (w, h) = (96, 64);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect();
        let patches = image::ImagePatches::from_rgb(&rgb, w, h, vision.config())?;
        let image = vision.image(&patches, "image");
        let mut plan = vision.encode(&patches, &image.slot)?;
        let width = vision.config().output_size;
        plan.outputs.push(Output {
            slot: image.slot.clone(),
            max_bytes: (image.token_count() * width * 4) as u64,
        });
        let mut state = Default::default();
        let outputs = local.run(&program, &plan, &mut state, None, &mut |_, _| true)?;
        let ours: Vec<f32> = outputs[0]
            .1
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        let reference = VisionModel::load_gguf(projector, dialect, None)?
            .encode_patches(&patches)?
            .to_f32_vec()?;
        ensure!(ours.len() == reference.len(), "embedding sizes differ");
        let scale = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
        let error = ours
            .iter()
            .zip(&reference)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        ensure!(
            error <= 1e-3 * scale,
            "max error {error} against max magnitude {scale}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU and the Qwen3.5 projector; set LFM3_VL_PROJECTOR to check LFM3 too"]
    fn plan_encodes_like_vision_model() -> Result<()> {
        encode_like_vision_model(&crate::hfhub::download_mmproj("unsloth/Qwen3.5-0.8B-GGUF")?)?;
        if let Some(path) = std::env::var_os("LFM3_VL_PROJECTOR") {
            encode_like_vision_model(Path::new(&path))?;
        }
        Ok(())
    }
}
