use anyhow::Result;
use catena_models::{
    harness::{Executor, Speak, local::Local},
    phonon::{DEFAULT_MODEL, DEFAULT_VOICE, Layout, Phonon},
};
use clap::{Parser, ValueEnum};
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(about = "Gradium Phonon text-to-speech through Catena (24 kHz WAV)")]
struct Args {
    text: String,
    /// Hugging Face model ID (defaults to the English checkpoint)
    #[arg(long, value_name = "MODEL")]
    model: Option<String>,
    /// Select a language checkpoint, or use the multilingual checkpoint with auto
    #[arg(long, value_enum, conflicts_with = "model")]
    language: Option<Language>,
    /// Voice name as written in the Gradium voice catalog
    #[arg(long, default_value = DEFAULT_VOICE, value_name = "NAME")]
    voice: String,
    #[arg(long, default_value = "speech.wav")]
    output: PathBuf,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long)]
    timings: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Language {
    Auto,
    En,
    Fr,
    De,
    Pt,
    Es,
}

impl Language {
    fn model(self) -> &'static str {
        match self {
            Self::Auto => "gradium/phonon-40m-multilingual",
            Self::En => DEFAULT_MODEL,
            Self::Fr => "gradium/phonon-40m-fr",
            Self::De => "gradium/phonon-40m-de",
            Self::Pt => "gradium/phonon-40m-pt",
            Self::Es => "gradium/phonon-40m-es",
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        !args.text.trim().is_empty(),
        "text must contain a spoken prompt"
    );
    let start = Instant::now();
    let checkpoint = args
        .model
        .as_deref()
        .or_else(|| args.language.map(Language::model))
        .unwrap_or(DEFAULT_MODEL);
    let layout = Layout::resolve(checkpoint)?;
    let local = Local::new(
        layout.checkpoint(),
        catena_models::model::configured_gpu_dialect()?,
    )?;
    let model = Phonon::open(&layout, &local, args.seed)?;
    layout.fetch(model.voice(&args.voice)?)?;
    let plan = model.plan(
        Speak {
            text: &args.text,
            voice: &args.voice,
            speed: 1.,
        },
        &local,
    )?;
    let program = local.load(model.program())?;
    if args.timings {
        eprintln!("load and compile {:.3}s", start.elapsed().as_secs_f64());
    }
    let start = Instant::now();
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
