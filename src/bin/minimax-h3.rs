use std::path::PathBuf;

use catena_models::minimax_h3::{ConditioningSource, Options, generate};
use clap::Parser;

#[derive(Parser)]
#[command(about = "Generate a video with sound using MiniMax H3")]
struct Args {
    /// Text prompt to encode with Qwen3-VL.
    #[arg(long, required_unless_present = "conditioning")]
    prompt: Option<String>,
    /// Use precomputed conditioning and skip the text encoder.
    #[arg(long)]
    conditioning: Option<PathBuf>,
    #[arg(long, default_value = "output.mp4")]
    output: PathBuf,
    #[arg(long, default_value_t = 512)]
    width: usize,
    #[arg(long, default_value_t = 288)]
    height: usize,
    #[arg(long, default_value_t = 124)]
    frames: usize,
    /// Scheduler grid points, including the terminal zero sigma.
    #[arg(long, conflicts_with = "denoising_steps")]
    steps: Option<usize>,
    /// Number of denoiser evaluations, useful for short benchmarks.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    denoising_steps: Option<u32>,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Replay initial video and audio latents from a safetensors file.
    #[arg(long, conflicts_with = "seed")]
    noise: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let steps = args
        .denoising_steps
        .map(|count| count as usize + 1)
        .or(args.steps)
        .unwrap_or(50);
    let conditioning = if let Some(path) = args.conditioning {
        ConditioningSource::File(path)
    } else {
        ConditioningSource::Prompt(args.prompt.expect("Clap requires a prompt"))
    };
    generate(&Options {
        conditioning,
        output: args.output,
        width: args.width,
        height: args.height,
        frames: args.frames,
        steps,
        seed: args.seed,
        noise: args.noise,
    })
}
