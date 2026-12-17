use anyhow::{Result, ensure};
use catena_models::{
    harness::{
        Executor, Speak,
        local::{Checkpoint, Local},
    },
    hfhub,
    omnivoice::{DEFAULT_MODEL, DEFAULT_NUM_STEP, FILES, OmniVoice, Options, Tile},
};
use clap::Parser;
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(about = "OmniVoice text-to-speech through Catena (24 kHz WAV)")]
struct Args {
    text: String,
    /// English voice directions, such as "whisper" or an experimental emotion prompt
    #[arg(long, value_name = "DIRECTIONS")]
    instruct: Option<String>,
    /// Number of refinement steps. Fewer steps reduce synthesis time
    #[arg(long, default_value_t = DEFAULT_NUM_STEP, value_parser = clap::value_parser!(u32).range(1..))]
    num_step: u32,
    #[arg(long, default_value = "speech.wav")]
    output: PathBuf,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long)]
    timings: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.text.trim().is_empty(),
        "text must contain a spoken prompt"
    );
    let start = Instant::now();
    let directory = hfhub::resolve_model_files(DEFAULT_MODEL, FILES)?;
    let local = Local::new(
        Checkpoint::new(&directory),
        catena_models::model::configured_gpu_dialect()?,
    )?;
    let options = Options {
        seed: args.seed,
        instruct: args.instruct,
        num_step: args.num_step,
    };
    let tile = Tile::for_dialect(local.dialect());
    let model = OmniVoice::open(&directory, &local, tile, options, false)?;
    let program = local.load(model.program())?;
    if args.timings {
        eprintln!("load and compile {:.3}s", start.elapsed().as_secs_f64());
    }
    let start = Instant::now();
    let plan = model.plan(Speak {
        text: &args.text,
        voice: "default",
        speed: 1.,
    })?;
    let outputs = local.run(
        &program,
        &plan,
        &mut Default::default(),
        None,
        &mut |_, _| true,
    )?;
    let outputs: Vec<_> = outputs
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    let audio = model.decode(&outputs)?;
    if args.timings {
        eprintln!("synthesis {:.3}s", start.elapsed().as_secs_f64());
    }
    audio.write_wav(&args.output)?;
    println!("{}", args.output.display());
    Ok(())
}
