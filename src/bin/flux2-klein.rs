use anyhow::{Context, Result};
use catena_models::{
    flux::{Flux, Shape, config, debug, text},
    harness::{
        Data, Executor, Paint,
        local::{Checkpoint, Local},
    },
    weights::Weights,
};
use clap::Parser;
use std::{path::PathBuf, time::Instant};
#[derive(Parser)]
#[command(about = "FLUX.2-klein 4B/9B text-to-image generation (WMMA enabled by default)")]
struct Args {
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long, default_value = "image.png")]
    output: PathBuf,
    #[arg(
        long,
        default_value = "black-forest-labs/FLUX.2-klein-4B",
        value_name = "MODEL"
    )]
    model: String,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 1024)]
    width: usize,
    #[arg(long, default_value_t = 1024)]
    height: usize,
    #[arg(long, default_value_t = 4)]
    steps: usize,
    #[arg(long)]
    inspect: bool,
    /// Write the program for this shape to DIR/flux.hex and exit without initializing a GPU.
    #[arg(long, value_name = "DIR", conflicts_with = "inspect")]
    generate_entrypoint: Option<PathBuf>,
    /// Print checkpoint, compiler and weight preparation startup timings.
    #[arg(long)]
    startup_timings: bool,
    #[arg(long)]
    dump_dir: Option<PathBuf>,
    #[arg(long)]
    noise: Option<PathBuf>,
}
fn main() -> Result<()> {
    let a = Args::parse();
    if a.startup_timings {
        // This single-threaded entry point has not initialized any runtime or worker threads.
        unsafe { std::env::set_var("CATENA_STARTUP_TIMINGS", "1") };
    }
    let p = config::snapshot(&a.model)?;
    let shape = Shape {
        width: a.width,
        height: a.height,
        steps: a.steps,
    };
    let debug = a.dump_dir.is_some();
    if let Some(dir) = &a.generate_entrypoint {
        let model = Flux::open(&p, &Checkpoint::new(&p), debug)?;
        std::fs::create_dir_all(dir)?;
        let path = dir.join("flux.hex");
        std::fs::write(&path, model.program(shape)?.source)?;
        println!("generated {}", path.display());
        return Ok(());
    }
    for (component, filename) in [
        ("text_encoder", "model.safetensors.index.json"),
        ("transformer", "diffusion_pytorch_model.safetensors"),
        ("vae", "diffusion_pytorch_model.safetensors"),
    ] {
        let checkpoint = if component == "transformer" {
            config::transformer_checkpoint(&p)
        } else {
            p.join(component).join(filename)
        };
        let w = Weights::open(&checkpoint)?;
        eprintln!(
            "{component}: {} tensors, {:.2} GiB",
            w.tensors.len(),
            w.byte_len() as f64 / (1u64 << 30) as f64
        );
    }
    if a.inspect {
        return Ok(());
    }
    let prompt = a.prompt.context("--prompt is required for generation")?;
    let total = Instant::now();
    let local = Local::new(
        Checkpoint::new(&p),
        catena_models::model::configured_gpu_dialect()?,
    )?;
    let model = Flux::open(&p, &local, debug)?;
    let program = local.load(&model.program(shape)?)?;
    eprintln!("compile: {:.2}s", total.elapsed().as_secs_f64());
    let mut plan = model.plan(Paint {
        prompt: &prompt,
        seed: a.seed,
        width: a.width,
        height: a.height,
        steps: a.steps,
    })?;
    if let Some(path) = &a.noise {
        let noise = plan
            .inputs
            .iter_mut()
            .find(|b| b.name == "noise")
            .context("plan has no noise input")?;
        let Data::F32(values) = &mut noise.data else {
            anyhow::bail!("noise is not F32")
        };
        *values = debug::noise(path, values.len())?;
    }
    let t = Instant::now();
    let outputs = local.run(
        &program,
        &plan,
        &mut Default::default(),
        None,
        &mut |_, _| true,
    )?;
    eprintln!(
        "weight preparation and inference: {:.2}s",
        t.elapsed().as_secs_f64()
    );
    let outputs: Vec<_> = outputs
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    if let Some(dir) = &a.dump_dir {
        let tokens = text::tokenize(&p, &prompt)?;
        std::fs::create_dir_all(dir)?;
        std::fs::write(
            dir.join("tokens.json"),
            serde_json::to_vec_pretty(&serde_json::json!({"ids":tokens.ids,"valid":tokens.valid}))?,
        )?;
        for capture in model.captures(shape)? {
            let bytes = outputs
                .iter()
                .find(|(name, _)| *name == capture.name)
                .with_context(|| format!("missing capture {}", capture.name))?
                .1;
            debug::dump(dir, &capture.name, bytes, &capture.shape, capture.bf16)?;
        }
    }
    let png = model.decode(&outputs)?.png(a.width, a.height)?;
    std::fs::write(&a.output, png).with_context(|| format!("writing {}", a.output.display()))?;
    eprintln!(
        "total: {:.2}s; output: {}",
        total.elapsed().as_secs_f64(),
        a.output.display()
    );
    Ok(())
}
