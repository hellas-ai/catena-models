use anyhow::{Context, Result, ensure};
use catena_models::{
    harness::{
        Data, Executor, Transcribe,
        local::{Checkpoint, Local},
    },
    weights::{Weights, bf16_to_f32},
    whisper::{self, Config, Whisper},
};
use clap::Parser;
use std::{path::PathBuf, time::Instant};
#[derive(Parser)]
#[command(
    about = "Whisper ASR through Catena (16 kHz WAV, up to 30 seconds; defaults to Whisper small)"
)]
struct Args {
    wav: Option<PathBuf>,
    #[arg(long, default_value = "openai/whisper-small", value_name = "MODEL")]
    model: String,
    #[arg(long)]
    language: Option<String>,
    #[arg(long, default_value_t = 256)]
    max_new_tokens: usize,
    #[arg(long)]
    timings: bool,
    #[arg(long)]
    dump_dir: Option<PathBuf>,
    /// Write the rendered model Hex and exit without initializing the GPU.
    #[arg(long, value_name = "PATH")]
    generate_entrypoint: Option<PathBuf>,
    /// Validate model configuration and checkpoint shapes without initializing the GPU.
    #[arg(long)]
    inspect: bool,
    /// Write CPU log-mel features and exit without initializing the GPU.
    #[arg(long)]
    features_only: bool,
}
fn main() -> Result<()> {
    let a = Args::parse();
    let model_dir = whisper::hub::snapshot(&a.model)?;
    let config = Config::read(&model_dir)?;
    if a.timings || a.inspect {
        eprintln!("Whisper snapshot: {}", model_dir.display());
    }
    let debug = a.dump_dir.is_some();
    if let Some(path) = a.generate_entrypoint {
        let model = Whisper::open(&model_dir, &Checkpoint::new(&model_dir), debug)?;
        std::fs::write(path, &model.program().source)?;
        return Ok(());
    }
    if a.inspect {
        let w = Weights::open(&model_dir.join("model.safetensors"))?;
        whisper::validate_weights(&w, &config)?;
        eprintln!(
            "Whisper: {} tensors, {:.2} GiB",
            w.tensors.len(),
            w.byte_len() as f64 / (1u64 << 30) as f64
        );
        return Ok(());
    }
    let wav = a
        .wav
        .ok_or_else(|| anyhow::anyhow!("a WAV path is required"))?;
    let samples = whisper::audio::read_wav(&wav)?;
    if a.features_only {
        ensure!(a.dump_dir.is_some(), "--features-only requires --dump-dir");
        let mel = whisper::audio::log_mel(&samples)?;
        whisper::dump_f32(a.dump_dir.as_deref(), "log_mel", &mel, &[3000, 80])?;
        return Ok(());
    }
    let start = Instant::now();
    let local = Local::new(
        Checkpoint::new(&model_dir),
        catena_models::model::configured_gpu_dialect()?,
    )?;
    let model = Whisper::open(&model_dir, &local, debug)?;
    let program = local.load(model.program())?;
    if a.timings {
        eprintln!(
            "load/compile/weight preparation: {:.3}s",
            start.elapsed().as_secs_f64()
        );
    }
    let start = Instant::now();
    let plan = model.plan(Transcribe {
        samples: &samples,
        language: a.language.as_deref(),
        max_tokens: a.max_new_tokens,
    })?;
    let preprocessing = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut state = Default::default();
    let outputs = local.run(&program, &plan, &mut state, None, &mut |_, _| true)?;
    let inference = start.elapsed().as_secs_f64();
    if let Some(dir) = a.dump_dir.as_deref() {
        let features = plan
            .inputs
            .iter()
            .find(|b| b.name == "features")
            .context("missing features")?;
        let Data::F32(mel) = &features.data else {
            anyhow::bail!("features are not F32")
        };
        whisper::dump_f32(Some(dir), "log_mel", mel, &[3000, 80])?;
        let config = model.config();
        for (name, bytes) in &outputs {
            let shape = match name.as_str() {
                whisper::ENCODER => [config.max_source_positions, config.d_model],
                whisper::LOGITS => [model.limits().max_tokens, config.vocab_size],
                _ => continue,
            };
            let values: Vec<_> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
                .collect();
            whisper::dump_f32(Some(dir), name, &values, &shape)?;
        }
    }
    let outputs: Vec<_> = outputs
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    let transcript = model.decode(&outputs)?;
    if let Some(dir) = &a.dump_dir {
        std::fs::write(
            dir.join("tokens.json"),
            serde_json::to_vec(&transcript.tokens)?,
        )?;
    }
    if a.timings {
        eprintln!(
            "language: {}; preprocessing: {preprocessing:.3}s; generated inference: {inference:.3}s ({:.2} text tokens/s); warm RTF: {:.3}",
            transcript.language,
            transcript.tokens.len() as f64 / inference,
            (preprocessing + inference) / (samples.len() as f64 / 16000.)
        );
    }
    println!("{}", transcript.text);
    Ok(())
}
