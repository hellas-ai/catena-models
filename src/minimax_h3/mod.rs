//! Checkpoint loading and media export for the MiniMax H3 text-to-video workflow.
mod export;
mod staged;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use catena_lang::runtime::{Artifact, GpuDialect, MemOwn, Runtime, Value};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use safetensors::Dtype;
use serde::Deserialize;

use crate::{catena, hfhub, model::configured_gpu_dialect, weights::Weights};

const MODEL: &str = "MiniMaxAI/MiniMax-H3";
const TRANSFORMER: &str = "transformer/diffusion_pytorch_model.safetensors.index.json";
const VIDEO_VAE: &str = "vae/diffusion_pytorch_model.safetensors.index.json";
const AUDIO_VAE: &str = "audio_vae/diffusion_pytorch_model.safetensors";
const FPS: usize = 24;
const SAMPLE_RATE: u32 = 32_000;
const TEXT_WIDTH: usize = 5120;
const MAX_PACKED_ROWS: usize = (u32::MAX as usize - 255) / 28672;
pub enum ConditioningSource {
    Prompt(String),
    File(PathBuf),
}

pub struct Options {
    pub conditioning: ConditioningSource,
    pub output: PathBuf,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub steps: usize,
    pub seed: u64,
    pub noise: Option<PathBuf>,
}

struct Geometry {
    width: usize,
    height: usize,
    frames: usize,
    chunks: usize,
    audio_frames: usize,
}

impl Geometry {
    fn new(options: &Options) -> Result<Self> {
        let Options {
            width,
            height,
            frames,
            steps,
            ..
        } = *options;
        ensure!(
            width > 0 && height > 0 && width.is_multiple_of(32) && height.is_multiple_of(32),
            "width and height must be positive multiples of 32"
        );
        ensure!(
            frames > 0 && frames <= 346,
            "frame count must align to a clip of 5–15 seconds at 24 fps"
        );
        ensure!(
            steps >= 2 && steps <= (u32::MAX as usize - 255) / 2,
            "steps must be at least two and fit in u32"
        );
        let chunks = frames.saturating_sub(5).div_ceil(17);
        let frames = 17 * chunks + 5;
        ensure!(
            (5 * FPS..=15 * FPS).contains(&frames),
            "aligned frame count {frames} must span 5–15 seconds at 24 fps"
        );
        // GPU kernels use bounded U32 launches. Check the maximum materialized video buffer here.
        ensure!(
            width
                .checked_mul(height)
                .and_then(|area| area.checked_mul(28 * 3))
                .is_some_and(|elements| elements <= u32::MAX as usize - 255),
            "video dimensions exceed GPU indexing bounds"
        );
        Ok(Self {
            width,
            height,
            frames,
            chunks,
            audio_frames: (5 * frames + 1) / 3,
        })
    }

    fn video_shape(&self) -> [usize; 5] {
        [
            1,
            24,
            5 * self.chunks + 2,
            self.height / 16,
            self.width / 16,
        ]
    }

    fn audio_shape(&self) -> [usize; 3] {
        [2, 32, self.audio_frames]
    }
}

struct Conditioning {
    embeds: Vec<u16>,
    tokens: usize,
}

impl Conditioning {
    fn open(path: &Path) -> Result<Self> {
        let weights = Weights::open(path)?;
        let tokens = weights
            .tensors
            .get("prompt_embeds")
            .and_then(|tensor| tensor.shape.get(1))
            .copied()
            .unwrap_or(0);
        ensure!(tokens > 0, "prompt_embeds must contain at least one token");
        check_tensor(
            &weights,
            "prompt_embeds",
            &[1, tokens, TEXT_WIDTH],
            Dtype::BF16,
        )?;
        check_tensor(&weights, "text_token_tags", &[tokens], Dtype::I64)?;
        ensure!(
            weights
                .raw_bytes("text_token_tags")?
                .chunks_exact(8)
                .all(|tag| tag == 1i64.to_le_bytes()),
            "text_token_tags must all be 1 for text-only generation"
        );
        Ok(Self {
            embeds: weights.host_bf16("prompt_embeds")?,
            tokens,
        })
    }
}

fn check_tensor(weights: &Weights, name: &str, shape: &[usize], dtype: Dtype) -> Result<()> {
    let tensor = weights.validate_shape(name, shape)?;
    ensure!(
        tensor.dtype == dtype,
        "{name}: expected {dtype:?}, got {:?}",
        tensor.dtype
    );
    Ok(())
}

#[derive(Deserialize)]
struct Binding {
    name: String,
    shape: Vec<usize>,
    dtype: Dtype,
    #[serde(default)]
    bf16: bool,
    #[serde(default)]
    f32: bool,
}

#[derive(Deserialize)]
struct Stage {
    name: String,
    bindings: Vec<Binding>,
    #[serde(default)]
    prefix: String,
    #[serde(default)]
    map_bf16: bool,
    #[serde(default = "single_instance")]
    instances: u64,
}

fn single_instance() -> u64 {
    1
}

impl Stage {
    fn names(&self, instance: u64) -> impl Iterator<Item = String> + '_ {
        let prefix = if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}{instance}.", self.prefix)
        };
        self.bindings
            .iter()
            .map(move |binding| format!("{prefix}{}", binding.name))
    }
}

struct Kernel {
    runtime: Runtime,
    artifact: Artifact,
}

impl Kernel {
    fn new(program: Program, component: &mut Component<'_>) -> Result<Self> {
        let dialect = configured_gpu_dialect()?;
        let mut runtime =
            Runtime::new(dialect).context("initializing the MiniMax H3 GPU runtime")?;
        component.prepare(&runtime, program);
        let source = program.source(component.prepared && !matches!(program, Program::Video));
        let module = catena::compile_sources(catena::runtime_sources(&source), dialect)
            .with_context(|| format!("compiling the MiniMax H3 {program:?} Hex model"))?;
        let artifact = runtime
            .load(module)
            .with_context(|| format!("loading the MiniMax H3 {program:?} GPU module"))?;
        Ok(Self { runtime, artifact })
    }
}

fn initial_noise(kernel: &Kernel, options: &Options, g: &Geometry) -> Result<(MemOwn, MemOwn)> {
    let mut random = ChaCha8Rng::seed_from_u64(options.seed);
    let mut normal = |count| {
        (0..count)
            .map(|_| StandardNormal.sample(&mut random))
            .collect::<Vec<f32>>()
    };
    let (video, audio) = if let Some(path) = &options.noise {
        let input = Weights::open(path)?;
        check_tensor(&input, "latents", &g.video_shape(), Dtype::F32)?;
        check_tensor(&input, "audio_latents", &g.audio_shape(), Dtype::F32)?;
        (input.host_f32("latents")?, input.host_f32("audio_latents")?)
    } else {
        (
            normal(g.video_shape().iter().product()),
            normal(g.audio_shape().iter().product()),
        )
    };
    ensure!(
        video.iter().chain(&audio).all(|value| value.is_finite()),
        "initial noise contains non-finite values"
    );
    Ok((
        kernel.runtime.mem_f32(&video)?,
        kernel.runtime.mem_f32(&audio)?,
    ))
}

#[derive(Deserialize)]
struct Scheduler {
    #[serde(rename = "_class_name")]
    class: String,
    shift: f32,
    #[serde(default)]
    stochastic_sampling: bool,
    euler_update_form: Option<String>,
}

fn scheduler(root: &Path, component: &str) -> Result<f32> {
    let config: Scheduler = hfhub::read_json(root.join(component).join("scheduler_config.json"))?;
    ensure!(
        config.class == "MiniMaxH3Scheduler"
            && config.shift.is_finite()
            && config.shift > 0.0
            && !config.stochastic_sampling
            && config
                .euler_update_form
                .as_deref()
                .is_none_or(|form| form == "blend"),
        "unsupported {component} configuration"
    );
    Ok(config.shift)
}

#[derive(Deserialize)]
struct VaeConfig {
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
}

fn latent_stats(kernel: &Kernel, config: &VaeConfig, channels: usize) -> Result<MemOwn> {
    ensure!(
        config.latents_mean.len() == channels
            && config.latents_std.len() == channels
            && config.latents_mean.iter().all(|v| v.is_finite())
            && config.latents_std.iter().all(|v| v.is_finite() && *v > 0.0),
        "invalid VAE latent mean or standard deviation"
    );
    let stats: Vec<_> = config
        .latents_mean
        .iter()
        .chain(&config.latents_std)
        .copied()
        .collect();
    Ok(kernel.runtime.mem_f32(&stats)?)
}

mod text;
mod video;

const SOURCE: &str = concat!(
    include_str!("../catena/minimax_h3.hex"),
    include_str!("../catena/flux_wmma_linear.hex"),
    include_str!("../catena/flux_wmma_attention.hex"),
    include_str!("../catena/minimax_h3_attention.hex"),
);

#[derive(Clone, Copy, Debug)]
enum Program {
    Denoiser,
    Video,
    Audio,
}

impl Program {
    fn source(self, resident: bool) -> String {
        let graph = match self {
            Self::Denoiser => include_str!("../catena/minimax_h3_denoiser.hex"),
            Self::Audio => include_str!("../catena/minimax_h3_audio.hex"),
            Self::Video => include_str!("../catena/minimax_h3_video.hex"),
        };
        let mut source = SOURCE.replace(" h3.", " stdlib.h3.");
        for line in graph.lines() {
            if let Some(definition) = line.strip_prefix("(def program h3.") {
                let is_resident = definition.starts_with("resident-");
                if is_resident != resident {
                    source.push_str("(def program stdlib.h3.");
                    source.push_str(definition);
                    source.push('\n');
                    continue;
                }
            }
            source.push_str(line);
            source.push('\n');
        }
        crate::flux::graph::bundle(&source)
    }
}

#[derive(Deserialize)]
struct Graphs {
    denoiser: staged::Graph,
    video: staged::Graph,
    audio: staged::Graph,
}

#[derive(Deserialize)]
struct Manifest {
    denoiser: Vec<Stage>,
    video: Vec<Stage>,
    audio: Vec<Stage>,
    graphs: Graphs,
}

fn argument(value: usize) -> Value<'static> {
    Value::U64(value as u64)
}

fn stage<'a>(stages: &'a [Stage], name: &str) -> &'a Stage {
    stages
        .iter()
        .find(|stage| stage.name == name)
        .expect("generated MiniMax H3 stage is missing")
}

struct Component<'a> {
    checkpoint: Weights,
    stages: &'a [Stage],
    prepared: bool,
}

impl Component<'_> {
    fn call<'a>(
        &mut self,
        runtime: &Runtime,
        artifact: &Artifact,
        program: &str,
        group: Option<(&str, u64)>,
        mut args: Vec<Value<'a>>,
    ) -> Result<Vec<Value<'static>>> {
        let Some((group, instance)) = group else {
            return artifact
                .exec_values(program, args)
                .with_context(|| format!("running {program}"));
        };
        let group = stage(self.stages, group);
        ensure!(
            instance < group.instances,
            "invalid {} weight instance {instance}",
            group.name
        );
        let names = group.names(instance).collect::<Vec<_>>();
        let result = (|| {
            if !self.prepared {
                for (binding, name) in group.bindings.iter().zip(&names) {
                    self.prepare_binding(runtime, binding, name, group.map_bf16)
                        .or_else(|error| {
                            if group.map_bf16 && !binding.f32 {
                                self.prepare_binding(runtime, binding, name, false)
                            } else {
                                Err(error)
                            }
                        })?;
                }
            }
            let mut bound = Vec::with_capacity(args.len() + names.len());
            bound.extend(args.drain(..));
            for name in &names {
                bound.push(self.checkpoint.gpu_ref(name)?.into());
            }
            artifact
                .exec_values(program, bound)
                .with_context(|| format!("running {program} (weight instance {instance})"))
        })();
        if !self.prepared {
            self.checkpoint.release_prepared();
        }
        result
    }

    fn resident<'a>(
        &'a self,
        artifact: &Artifact,
        program: &str,
        groups: &[String],
        mut args: Vec<Value<'a>>,
    ) -> Result<Vec<Value<'static>>> {
        for name in groups {
            let group = stage(self.stages, name);
            for instance in 0..group.instances {
                for name in group.names(instance) {
                    args.push(self.checkpoint.gpu_ref(&name)?.into());
                }
            }
        }
        artifact
            .exec_values(program, args)
            .with_context(|| format!("running {program}"))
    }

    fn prepare_binding(
        &mut self,
        runtime: &Runtime,
        binding: &Binding,
        name: &str,
        resident: bool,
    ) -> Result<()> {
        if binding.f32 {
            self.checkpoint.prepare_tensor(runtime, name, true)?;
        } else if binding.bf16 {
            let buffer = runtime.mem_u16(&self.checkpoint.host_bf16(name)?)?;
            self.checkpoint.insert_prepared(name, buffer)?;
        } else if resident && runtime.dialect() == GpuDialect::Hip && binding.dtype == Dtype::BF16 {
            self.checkpoint.prepare_tensor(runtime, name, false)?;
        } else {
            let buffer = runtime.mem_u8(self.checkpoint.raw_bytes(name)?)?;
            self.checkpoint.insert_prepared(name, buffer)?;
        }
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        for group in self.stages {
            for instance in 0..group.instances {
                for (binding, name) in group.bindings.iter().zip(group.names(instance)) {
                    check_tensor(&self.checkpoint, &name, &binding.shape, binding.dtype)?;
                }
            }
        }
        Ok(())
    }

    fn prepare(&mut self, runtime: &Runtime, program: Program) {
        if std::env::var_os("MINIMAX_H3_FORCE_STREAMING").is_some()
            || matches!(program, Program::Denoiser) && runtime.dialect() != GpuDialect::Hip
        {
            return;
        }
        let start = Instant::now();
        let result = (|| {
            for group in self.stages {
                for instance in 0..group.instances {
                    for (binding, name) in group.bindings.iter().zip(group.names(instance)) {
                        self.prepare_binding(runtime, binding, &name, true)?;
                    }
                }
            }
            Ok::<_, anyhow::Error>(())
        })();
        if let Err(error) = result {
            self.checkpoint.release_prepared();
            eprintln!("MiniMax H3 {program:?} residency unavailable, streaming weights: {error:#}");
        } else {
            self.prepared = true;
            eprintln!(
                "MiniMax H3 {program:?} weights prepared in {:.2}s",
                start.elapsed().as_secs_f64()
            );
        }
    }
}

fn denoise(
    kernel: &Kernel,
    mut component: Component<'_>,
    graph: &staged::Graph,
    conditioning: &Conditioning,
    options: &Options,
    g: &Geometry,
    shifts: (f32, f32),
) -> Result<(MemOwn, MemOwn)> {
    let n = conditioning.tokens;
    let [_, _, frames, height, width] = g.video_shape();
    let rows = n
        .checked_add(g.audio_frames * 2 + frames * (height / 2) * (width / 2))
        .context("packed sequence length overflow")?;
    ensure!(
        rows <= MAX_PACKED_ROWS,
        "packed sequence exceeds GPU indexing bounds"
    );
    let (video, audio) = initial_noise(kernel, options, g)?;
    let prompt = kernel.runtime.mem_u16(&conditioning.embeds)?;
    let output = if component.prepared {
        component.resident(
            &kernel.artifact,
            "h3.resident-denoiser",
            &graph.resident_groups,
            vec![
                video.as_ref().into(),
                audio.as_ref().into(),
                prompt.as_ref().into(),
                argument(frames),
                argument(height),
                argument(width),
                argument(g.audio_frames),
                argument(n),
                argument(options.steps),
                shifts.0.into(),
                shifts.1.into(),
            ],
        )?
    } else {
        graph.run(
            &kernel.artifact,
            &mut component,
            &kernel.runtime,
            [
                ("video-noise", video.into()),
                ("audio-noise", audio.into()),
                ("prompt", prompt.into()),
                ("frames", argument(frames)),
                ("height", argument(height)),
                ("width", argument(width)),
                ("length", argument(g.audio_frames)),
                ("n", argument(n)),
                ("steps", argument(options.steps)),
                ("vshift", shifts.0.into()),
                ("ashift", shifts.1.into()),
            ],
            |_| bail!("unexpected denoiser batch"),
        )?
    };
    let [Value::MemOwn(video), Value::MemOwn(audio)]: [Value; 2] = output
        .try_into()
        .map_err(|_| anyhow::anyhow!("unexpected denoiser output count"))?
    else {
        bail!("invalid denoiser outputs");
    };
    Ok((video, audio))
}

fn decode_audio(
    kernel: &Kernel,
    mut component: Component<'_>,
    graph: &staged::Graph,
    latent: MemOwn,
    config: &VaeConfig,
    g: &Geometry,
) -> Result<Vec<f32>> {
    let stats = latent_stats(kernel, config, 32)?;
    let output = if component.prepared {
        component.resident(
            &kernel.artifact,
            "h3.resident-audio",
            &graph.resident_groups,
            vec![
                latent.as_ref().into(),
                stats.as_ref().into(),
                argument(g.audio_frames),
            ],
        )?
    } else {
        graph.run(
            &kernel.artifact,
            &mut component,
            &kernel.runtime,
            [
                ("latent", latent.into()),
                ("stats", stats.into()),
                ("length", argument(g.audio_frames)),
            ],
            |_| bail!("unexpected audio batch"),
        )?
    };
    let [Value::MemOwn(wave)]: [Value; 1] = output
        .try_into()
        .map_err(|_| anyhow::anyhow!("unexpected audio output count"))?
    else {
        bail!("invalid audio output");
    };
    Ok(wave.try_to_f32_vec()?)
}

fn video_component<'a>(root: &Path, manifest: &'a Manifest) -> Result<Component<'a>> {
    Ok(Component {
        checkpoint: Weights::open_selected(&root.join(VIDEO_VAE), &|s| {
            s.starts_with("decoder.") || s.starts_with("post_quant_conv.")
        })?,
        stages: &manifest.video,
        prepared: false,
    })
}

fn audio_component<'a>(root: &Path, manifest: &'a Manifest) -> Result<Component<'a>> {
    Ok(Component {
        checkpoint: Weights::open_selected(&root.join(AUDIO_VAE), &|s| {
            s.starts_with("decoder.") || s.starts_with("dec_in_proj.")
        })?,
        stages: &manifest.audio,
        prepared: false,
    })
}

pub fn generate(options: &Options) -> Result<()> {
    let geometry = Geometry::new(options)?;
    export::check_encoder()?;
    let conditioning = match &options.conditioning {
        ConditioningSource::Prompt(prompt) => text::encode(prompt)?,
        ConditioningSource::File(path) => Conditioning::open(path)
            .with_context(|| format!("reading conditioning {}", path.display()))?,
    };
    let root = hfhub::resolve_model_files(
        MODEL,
        &[
            "transformer/config.json",
            TRANSFORMER,
            "scheduler/scheduler_config.json",
            "audio_scheduler/scheduler_config.json",
            "vae/config.json",
            VIDEO_VAE,
            "audio_vae/config.json",
            AUDIO_VAE,
        ],
    )?;
    validate_configs(&root)?;
    let manifest: Manifest = serde_json::from_str(include_str!("weights.json"))?;
    let mut denoiser = Component {
        checkpoint: Weights::open(&root.join(TRANSFORMER))?,
        stages: &manifest.denoiser,
        prepared: false,
    };
    let mut video = video_component(&root, &manifest)?;
    let mut audio = audio_component(&root, &manifest)?;
    denoiser.validate()?;
    video.validate()?;
    audio.validate()?;
    let video_config = hfhub::read_json(root.join("vae/config.json"))?;
    let audio_config = hfhub::read_json(root.join("audio_vae/config.json"))?;
    let shifts = (
        scheduler(&root, "scheduler")?,
        scheduler(&root, "audio_scheduler")?,
    );

    eprintln!(
        "MiniMax H3 {}×{}, {} frames at {FPS} fps",
        geometry.width, geometry.height, geometry.frames
    );
    eprintln!("MiniMax H3 preparing the denoiser");
    let (video_latents, audio_latents) = {
        let kernel = Kernel::new(Program::Denoiser, &mut denoiser)?;
        denoise(
            &kernel,
            denoiser,
            &manifest.graphs.denoiser,
            &conditioning,
            options,
            &geometry,
            shifts,
        )?
    };
    eprintln!("MiniMax H3 preparing the audio decoder");
    let soundtrack = {
        let kernel = Kernel::new(Program::Audio, &mut audio)?;
        eprintln!("MiniMax H3 decoding audio");
        decode_audio(
            &kernel,
            audio,
            &manifest.graphs.audio,
            audio_latents,
            &audio_config,
            &geometry,
        )?
    };
    let mut export = export::Export::start(&options.output, &geometry, &soundtrack)?;
    drop(soundtrack);
    eprintln!("MiniMax H3 preparing the video decoder");
    let kernel = Kernel::new(Program::Video, &mut video)?;
    video::decode(
        &kernel,
        video,
        &manifest.graphs.video,
        video_latents,
        &video_config,
        &geometry,
        |frames| export.write(frames),
    )?;
    export.finish(&options.output, geometry.frames)
}

fn validate_configs(root: &Path) -> Result<()> {
    use serde_json::{Value as Json, json};
    for (path, fields) in [
        (
            "transformer/config.json",
            json!({
                "_class_name": "MiniMaxH3Transformer3DModel", "num_layers": 50, "num_refiner_layers": 2,
                "num_attention_heads": 56, "attention_head_dim": 128, "hidden_size": 5376, "ffn_dim": 14336,
                "in_channels": 24, "audio_in_channels": 32, "text_dim": 5120, "patch_size": [1,2,2],
                "freq_dim": 256, "time_embed_hidden_dim": 5376, "time_embed_dim": 2688,
                "rope_freq_dim": 16, "rope_theta": 10000.0, "norm_eps": 1e-5, "qk_norm_eps": 1e-5, "final_norm_eps": 1e-5
            }),
        ),
        (
            "vae/config.json",
            json!({
                "_class_name": "AutoencoderKLMiniMaxH3", "latent_channels": 24,
                "clip_length": 17, "token_drop": 3, "out_channels": 3,
                "spatial_downsample_factors": [2,2,2,2,1,1], "temporal_downsample_factors": [1,2,2,1,1,1],
                "decoder_num_layers": 36, "decoder_num_attention_heads": 32, "decoder_attention_head_dim": 64,
                "decoder_num_register_tokens": 4, "decoder_ffn_mult": 4, "decoder_rope_theta": 100.0,
                "decoder_rope_dim_ratio": 0.75, "decoder_norm_eps": 1e-5
            }),
        ),
        (
            "audio_vae/config.json",
            json!({
                "_class_name": "AutoencoderKLMiniMaxH3Audio", "latent_channels": 32,
                "latent_dim": 2048, "decoder_dim": 1024, "sampling_rate": SAMPLE_RATE,
                "decoder_rates": [5,5,2,2,2,2,2], "decoder_kernel_sizes": [9,9,4,4,4,4,4],
                "resblock_kernel_sizes": [3,7,11], "resblock_dilation_sizes": [[1,3,5],[1,3,5],[1,3,5]]
            }),
        ),
    ] {
        let config: Json = hfhub::read_json(root.join(path))?;
        for (field, expected) in fields.as_object().unwrap() {
            ensure!(
                &config[field] == expected,
                "{path}: unsupported {field} = {}",
                config[field]
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use catena_lang::runtime::GpuDialect;

    #[test]
    fn reference_geometry() {
        let options = Options {
            conditioning: ConditioningSource::File("conditioning.safetensors".into()),
            output: "output.mp4".into(),
            width: 512,
            height: 288,
            frames: 120,
            steps: 50,
            seed: 42,
            noise: None,
        };
        let geometry = Geometry::new(&options).unwrap();
        assert_eq!(geometry.frames, 124);
        assert_eq!(geometry.video_shape(), [1, 24, 37, 18, 32]);
        assert_eq!(geometry.audio_shape(), [2, 32, 207]);
        assert!(
            Geometry::new(&Options {
                frames: 346,
                ..options
            })
            .is_err()
        );
    }

    #[test]
    #[ignore = "requires official weights, a GPU, and matching Diffusers fixtures"]
    fn fixed_noise_matches_reference() -> Result<()> {
        let fixtures = PathBuf::from(std::env::var("MINIMAX_H3_FIXTURES")?);
        let options = Options {
            conditioning: ConditioningSource::File(fixtures.join("conditioning.safetensors")),
            output: PathBuf::new(),
            width: 64,
            height: 64,
            frames: 124,
            steps: 2,
            seed: 42,
            noise: Some(fixtures.join("noise.safetensors")),
        };
        let geometry = Geometry::new(&options)?;
        let conditioning = Conditioning::open(&fixtures.join("conditioning.safetensors"))?;
        let root = hfhub::resolve_model_files(
            MODEL,
            &[
                TRANSFORMER,
                "scheduler/scheduler_config.json",
                "audio_scheduler/scheduler_config.json",
                "vae/config.json",
                VIDEO_VAE,
                "audio_vae/config.json",
                AUDIO_VAE,
            ],
        )?;
        let manifest: Manifest = serde_json::from_str(include_str!("weights.json"))?;
        let mut component = Component {
            checkpoint: Weights::open(&root.join(TRANSFORMER))?,
            stages: &manifest.denoiser,
            prepared: false,
        };
        let kernel = Kernel::new(Program::Denoiser, &mut component)?;
        let shifts = (
            scheduler(&root, "scheduler")?,
            scheduler(&root, "audio_scheduler")?,
        );
        let (video, audio) = denoise(
            &kernel,
            component,
            &manifest.graphs.denoiser,
            &conditioning,
            &options,
            &geometry,
            shifts,
        )?;
        let reference = Weights::open(&fixtures.join("denoised.safetensors"))?;
        let noise = Weights::open(&fixtures.join("noise.safetensors"))?;
        for (name, buffer) in [("latents", video), ("audio_latents", audio)] {
            let actual = buffer.try_to_f32_vec()?;
            let expected = reference.host_f32(name)?;
            let initial = noise.host_f32(name)?;
            ensure!(
                actual.len() == expected.len() && actual.len() == initial.len(),
                "{name}: latent lengths differ"
            );
            // With two schedule points the single Euler update adds exactly
            // the predicted velocity, so the common initial noise cancels.
            let (error, energy) = actual.into_iter().zip(expected).zip(initial).fold(
                (0.0, 0.0),
                |(error, energy), ((actual, expected), initial)| {
                    (
                        error + f64::from(actual - expected).powi(2),
                        energy + f64::from(expected - initial).powi(2),
                    )
                },
            );
            let relative = (error / energy).sqrt();
            eprintln!("{name} relative velocity error: {relative:.6}");
            ensure!(
                relative < 0.1,
                "{name}: relative velocity error {relative:.6}"
            );
        }

        drop(kernel);
        check_decoders(&root, &geometry, &manifest, &reference, &fixtures)
    }

    fn check_decoders(
        root: &Path,
        geometry: &Geometry,
        manifest: &Manifest,
        latents: &Weights,
        fixtures: &Path,
    ) -> Result<()> {
        let media = Weights::open(&fixtures.join("media.safetensors"))?;
        let mut audio = audio_component(root, manifest)?;
        let audio_kernel = Kernel::new(Program::Audio, &mut audio)?;
        let wave = decode_audio(
            &audio_kernel,
            audio,
            &manifest.graphs.audio,
            audio_kernel
                .runtime
                .mem_u8(latents.raw_bytes("audio_latents")?)?,
            &hfhub::read_json(root.join("audio_vae/config.json"))?,
            geometry,
        )?;
        drop(audio_kernel);
        let reference_audio = media.host_f32("audio")?;
        ensure!(
            wave.len() == reference_audio.len(),
            "audio sample counts differ"
        );
        let (error, energy) = squared_error(&wave, &reference_audio);
        let relative = (error / energy).sqrt();
        eprintln!("VAE audio relative error: {relative:.6}");
        ensure!(relative < 0.1, "VAE audio relative error {relative:.6}");

        let mut video = video_component(root, manifest)?;
        let video_kernel = Kernel::new(Program::Video, &mut video)?;
        let reference_video = media.host_f32("video")?;
        let mut offset = 0;
        let mut error = 0.0;
        video::decode(
            &video_kernel,
            video,
            &manifest.graphs.video,
            video_kernel.runtime.mem_u8(latents.raw_bytes("latents")?)?,
            &hfhub::read_json(root.join("vae/config.json"))?,
            geometry,
            |actual| {
                let end = offset + actual.len();
                let expected = reference_video
                    .get(offset..end)
                    .context("extra decoded video frames")?;
                error += squared_error(actual, expected).0;
                offset = end;
                Ok(())
            },
        )?;
        ensure!(offset == reference_video.len(), "video frame counts differ");
        let rmse = (error / offset as f64).sqrt();
        eprintln!("VAE video RGB RMSE: {rmse:.6}");
        ensure!(rmse < 0.03, "VAE video RGB RMSE {rmse:.6}");
        Ok(())
    }

    fn squared_error(actual: &[f32], expected: &[f32]) -> (f64, f64) {
        actual
            .iter()
            .zip(expected)
            .fold((0.0, 0.0), |(error, energy), (&actual, &expected)| {
                (
                    error + f64::from(actual - expected).powi(2),
                    energy + f64::from(expected).powi(2),
                )
            })
    }

    fn compile(dialect: GpuDialect) {
        use catena_lang::{codegen::CodegenKind, compile::ProgressEvent, report::CompileReport};

        for (program, resident) in [
            (Program::Denoiser, false),
            (Program::Denoiser, true),
            (Program::Audio, false),
            (Program::Audio, true),
            (Program::Video, false),
        ] {
            let mode = format!("{program:?} {resident}");
            if std::env::var("MINIMAX_H3_COMPILE_MODE").is_ok_and(|filter| mode != filter) {
                continue;
            }
            let source = program.source(resident);
            let theories =
                catena::program_sources(catena::runtime_sources(&source), dialect).unwrap();
            let mut report = CompileReport::new(theories);
            catena_lang::compile::compile_with_progress(
                &mut report,
                CodegenKind::Default,
                dialect,
                &mut |event| {
                    if let ProgressEvent::Finished(timing) = event {
                        eprintln!(
                            "{dialect:?} {mode} {} in {:.2}s",
                            timing.stage,
                            timing.elapsed_ms / 1000.0
                        );
                    }
                },
            )
            .unwrap_or_else(|error| panic!("{dialect:?} {mode}: {error:#}"));
        }
    }

    #[test]
    #[ignore = "compiles the full model"]
    fn compiles_for_hip() {
        compile(GpuDialect::Hip);
    }

    #[test]
    #[ignore = "compiles the full model"]
    fn compiles_for_cuda() {
        compile(GpuDialect::Cuda);
    }
}
