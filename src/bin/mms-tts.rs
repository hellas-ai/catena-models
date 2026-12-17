use anyhow::{Context, Result, ensure};
use catena_models::{
    harness::{
        Executor, Speak,
        local::{Checkpoint, Local},
    },
    tts::{self, CAPTURES, Mms, Sampling},
    weights::Weights,
};
use clap::Parser;
use std::{path::Path, path::PathBuf, time::Instant};
#[derive(Parser)]
#[command(about = "MMS English text-to-speech through Catena (16 kHz WAV)")]
struct Args {
    text: Option<String>,
    #[arg(long, default_value = "speech.wav")]
    output: PathBuf,
    #[arg(long, default_value = "facebook/mms-tts-eng", value_name = "MODEL")]
    model: String,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 1.)]
    speaking_rate: f32,
    #[arg(long, default_value_t = 0.667)]
    noise_scale: f32,
    #[arg(long, default_value_t = 0.8)]
    noise_scale_duration: f32,
    #[arg(long)]
    timings: bool,
    #[arg(long)]
    dump_dir: Option<PathBuf>,
    #[arg(long, conflicts_with = "generate_entrypoint")]
    inspect: bool,
    #[arg(long, value_name = "PATH")]
    generate_entrypoint: Option<PathBuf>,
}
fn main() -> Result<()> {
    let a = Args::parse();
    let sampling = Sampling {
        seed: a.seed,
        noise_scale: a.noise_scale,
        noise_scale_duration: a.noise_scale_duration,
    };
    ensure!(
        a.inspect || a.generate_entrypoint.is_some() || a.text.is_some(),
        "text is required"
    );
    let dir = tts::snapshot(&a.model)?;
    if a.timings || a.inspect {
        eprintln!("MMS snapshot: {}", dir.display());
    }
    let debug = a.dump_dir.is_some();
    if a.inspect || a.generate_entrypoint.is_some() {
        let model = Mms::open(&dir, &Checkpoint::new(&dir), sampling, debug)?;
        if let Some(path) = a.generate_entrypoint {
            std::fs::write(path, &model.program().source)?;
        } else {
            let weights = Weights::open(&dir.join("model.safetensors"))?;
            eprintln!(
                "MMS English: {} checkpoint tensors, {} prepared weights, {:.2} MiB, 16 kHz",
                weights.tensors.len(),
                model.program().setup[0].bind.len(),
                weights.byte_len() as f64 / (1 << 20) as f64
            );
        }
        return Ok(());
    }
    let text = a.text.unwrap();
    let start = Instant::now();
    let local = Local::new(
        Checkpoint::new(&dir),
        catena_models::model::configured_gpu_dialect()?,
    )?;
    let model = Mms::open(&dir, &local, sampling, debug)?;
    let plan = model.plan(Speak {
        text: &text,
        voice: "default",
        speed: a.speaking_rate,
    })?;
    let program = local.load(model.program())?;
    if a.timings {
        eprintln!(
            "load/compile/weight preparation: {:.3}s",
            start.elapsed().as_secs_f64()
        );
    }
    let start = Instant::now();
    let outputs = local.run(
        &program,
        &plan,
        &mut Default::default(),
        None,
        &mut |_, _| true,
    )?;
    let elapsed = start.elapsed().as_secs_f64();
    let outputs: Vec<_> = outputs
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    let audio = model.decode(&outputs)?;
    if let Some(dir) = &a.dump_dir {
        let tokens = model.tokens(&text)?;
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("tokens.json"), serde_json::to_vec(&tokens)?)?;
        std::fs::write(
            dir.join("options.json"),
            serde_json::to_vec(
                &serde_json::json!({"seed":a.seed,"speaking_rate":a.speaking_rate,"noise_scale":a.noise_scale,"noise_scale_duration":a.noise_scale_duration}),
            )?,
        )?;
        let frames = audio.samples.len() / 256;
        for ((name, bf16), shape) in CAPTURES.into_iter().zip([
            vec![tokens.len()],
            vec![tokens.len(), 384],
            vec![tokens.len(), 2],
            vec![192, frames],
            vec![frames, 192],
        ]) {
            let bytes = outputs
                .iter()
                .find(|(slot, _)| *slot == name)
                .with_context(|| format!("missing capture {name}"))?
                .1;
            let values: Vec<f32> = if bf16 {
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
                    .collect()
            } else {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect()
            };
            let count = shape.iter().product::<usize>();
            ensure!(count <= values.len(), "TTS capture exceeds buffer capacity");
            dump(dir, name, &values[..count], &shape)?;
        }
        dump(dir, "waveform", &audio.samples, &[audio.samples.len()])?;
    }
    if a.timings {
        let duration = audio.samples.len() as f64 / tts::SAMPLE_RATE as f64;
        eprintln!(
            "inference: {elapsed:.3}s; audio: {duration:.3}s; real-time factor: {:.3}",
            elapsed / duration
        );
    }
    audio.write_wav(&a.output)?;
    println!("{}", a.output.display());
    Ok(())
}

/// Raw little-endian F32 values and their shape, for reference comparisons.
fn dump(dir: &Path, name: &str, values: &[f32], shape: &[usize]) -> Result<()> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join(format!("{name}.f32")), bytes)?;
    std::fs::write(
        dir.join(format!("{name}.shape.json")),
        serde_json::to_vec(shape)?,
    )?;
    Ok(())
}
