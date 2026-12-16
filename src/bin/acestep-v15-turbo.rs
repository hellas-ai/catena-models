use std::path::PathBuf;

use anyhow::Result;
use catena_models::acestep::{self, GenerationOptions};
use clap::Parser;

#[derive(Parser)]
#[command(about = "Generate 48 kHz stereo music with ACE-Step 1.5 Turbo")]
struct Args {
    /// Describe the genre, instrumentation, mood, and production.
    #[arg(long)]
    prompt: String,
    /// Song lyrics. Use section markers such as [Verse] and [Chorus].
    #[arg(long, conflicts_with = "lyrics_file")]
    lyrics: Option<String>,
    /// Read song lyrics from a UTF-8 file.
    #[arg(long)]
    lyrics_file: Option<PathBuf>,
    /// Language code for vocal lyrics.
    #[arg(long, default_value = "en")]
    language: String,
    /// Length in seconds (1–600).
    #[arg(long, default_value_t = 30)]
    duration: usize,
    /// Tempo in beats per minute.
    #[arg(long)]
    bpm: Option<u16>,
    /// Musical key such as "C major".
    #[arg(long)]
    key: Option<String>,
    /// Beats per bar such as 4 for 4/4.
    #[arg(long)]
    time_signature: Option<u8>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Turbo timestep schedule (1, 2, or 3).
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(1..=3))]
    shift: u8,
    #[arg(long, default_value = acestep::MODEL)]
    model: String,
    #[arg(long, default_value = "music.wav")]
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let lyrics = match args.lyrics_file {
        Some(file) => std::fs::read_to_string(file)?,
        None => args.lyrics.unwrap_or_default().replace("\\n", "\n"),
    };
    let output = args.output;
    acestep::generate(
        &args.model,
        &GenerationOptions {
            prompt: args.prompt,
            lyrics,
            language: args.language,
            duration: args.duration,
            bpm: args.bpm,
            key: args.key,
            time_signature: args.time_signature,
            seed: args.seed,
            shift: args.shift,
            output: output.clone(),
        },
    )?;
    println!("{}", output.display());
    Ok(())
}
