//! ACE-Step 1.5 Turbo checkpoint I/O, tokenization and WAV output.
mod silence;

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use catena_lang::runtime::{Artifact, MemOwn, Runtime, Value};
use serde::Deserialize;
use tokenizers::{Tokenizer, TruncationParams};

use crate::{
    catena::{load_runtime, runtime_sources},
    hfhub::resolve_model_files,
    model::configured_gpu_dialect,
    weights::{Weights, bf16_to_f32},
};

pub const MODEL: &str = "ACE-Music/Ace-Step1.5";
const TURBO: &str = "acestep-v15-turbo/model.safetensors";
const SILENCE: &str = "acestep-v15-turbo/silence_latent.pt";
const QWEN: &str = "Qwen3-Embedding-0.6B/model.safetensors";
const TOKENIZER: &str = "Qwen3-Embedding-0.6B/tokenizer.json";
const VAE: &str = "vae/diffusion_pytorch_model.safetensors";
const SAMPLE_RATE: u32 = 48_000;
const SILENCE_BYTES: usize = 15_000 * 64 * 4;

pub struct GenerationOptions {
    pub prompt: String,
    pub lyrics: String,
    pub language: String,
    pub duration: usize,
    pub bpm: Option<u16>,
    pub key: Option<String>,
    pub time_signature: Option<u8>,
    pub seed: u64,
    pub shift: u8,
    pub output: PathBuf,
}

fn tokenize(snapshot: &Path, options: &GenerationOptions) -> Result<(Vec<u64>, Vec<u64>)> {
    let mut tokenizer =
        Tokenizer::from_file(snapshot.join(TOKENIZER)).map_err(|e| anyhow::anyhow!("{e}"))?;
    tokenizer.with_padding(None);
    let mut encode = |text: &str, max_length| -> Result<Vec<u64>> {
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids = tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(ids.get_ids().iter().map(|&id| u64::from(id)).collect())
    };

    let or_na = |v: Option<String>| v.unwrap_or_else(|| "N/A".into());
    let caption = format!(
        "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n{}\n\n# Metas\n- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n<|endoftext|>\n",
        options.prompt.trim(),
        or_na(options.bpm.map(|v| v.to_string())),
        or_na(options.time_signature.map(|v| v.to_string())),
        options.key.as_deref().unwrap_or("N/A"),
        options.duration,
    );
    let lyrics = if options.lyrics.trim().is_empty() {
        "[Instrumental]"
    } else {
        options.lyrics.trim()
    };
    let lyrics = format!(
        "# Languages\n{}\n\n# Lyric\n{lyrics}<|endoftext|>",
        options.language.trim()
    );
    Ok((encode(&caption, 256)?, encode(&lyrics, 2048)?))
}

fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    ensure!(
        samples.iter().all(|v| v.is_finite()),
        "decoder produced non-finite audio"
    );
    let peak = samples
        .iter()
        .map(|sample| sample.abs())
        .fold(1.0, f32::max);
    let pcm_scale = i16::MAX as f32 / peak;
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("creating WAV {}", path.display()))?;
    for &sample in samples {
        writer.write_sample((sample * pcm_scale).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

#[derive(Deserialize)]
enum Layout {
    Bf16,
    F32,
    PatchOut,
    Conv { transpose: bool },
}

type Binding = (String, (Vec<usize>, Layout));

const CAPTION: &str = include_str!("caption.json");
const LYRICS: &str = include_str!("lyrics.json");
const CONDITION: &str = include_str!("condition.json");
const SAMPLE: &str = include_str!("denoise.json");
const DECODE: &str = include_str!("decode.json");

fn source() -> String {
    crate::flux::graph::bundle(concat!(
        include_str!("../catena/acestep.hex"),
        include_str!("../catena/acestep_model.hex")
    ))
}

fn load_weights(
    runtime: &Runtime,
    artifact: &Artifact,
    checkpoint: &Path,
    stages: &[&[Binding]],
) -> Result<Weights> {
    let mut weights = Weights::open_selected(checkpoint, &|name| {
        stages
            .iter()
            .flat_map(|stage| stage.iter())
            .any(|(binding, (_, layout))| {
                name == binding
                    || matches!(layout, Layout::Conv { .. })
                        && name.strip_suffix(".weight_g") == binding.strip_suffix(".weight_v")
                        && name.ends_with(".weight_g")
            })
    })?;
    let mut prepared = std::collections::BTreeSet::new();
    for (name, (shape, layout)) in stages.iter().flat_map(|stage| stage.iter()) {
        if !prepared.insert(name) {
            continue;
        }
        weights.validate(name, shape)?;
        weights.prepare_tensor(runtime, name, matches!(layout, Layout::F32))?;
        let (entry, mut args) = match layout {
            Layout::Bf16 | Layout::F32 => continue,
            Layout::PatchOut => ("acestep.transpose-weight", vec![]),
            Layout::Conv { transpose } => {
                let g = format!("{}.weight_g", name.strip_suffix(".weight_v").unwrap());
                weights.validate(&g, &[shape[0], 1, 1])?;
                weights.prepare_tensor(runtime, &g, false)?;
                let entry = if *transpose {
                    "acestep.prepare-transpose"
                } else {
                    "acestep.prepare-convolution"
                };
                (entry, vec![weights.gpu_ref(&g)?.into()])
            }
        };
        args.push(weights.gpu_ref(name)?.into());
        args.extend(shape.iter().map(|&n| Value::from(n as u64)));
        let prepared = run(artifact, entry, args)?;
        weights.insert_prepared(name, prepared)?;
    }
    Ok(weights)
}

fn run(artifact: &Artifact, entry: &str, args: Vec<Value<'_>>) -> Result<MemOwn> {
    match artifact
        .exec_values(entry, args)
        .with_context(|| format!("executing {entry}"))?
        .pop()
    {
        Some(Value::MemOwn(memory)) => Ok(memory),
        _ => anyhow::bail!("{entry}: expected memory output"),
    }
}

fn stage<'a>(
    artifact: &Artifact,
    entry: &str,
    weights: &'a Weights,
    bindings: &[Binding],
    mut args: Vec<Value<'a>>,
    scalars: &[u64],
) -> Result<MemOwn> {
    for (name, _) in bindings {
        args.push(weights.gpu_ref(name)?.into());
    }
    args.extend(scalars.iter().copied().map(Value::from));
    run(artifact, entry, args)
}

pub fn generate(model: &str, options: &GenerationOptions) -> Result<()> {
    ensure!(!options.prompt.trim().is_empty(), "prompt cannot be empty");
    ensure!(
        (1..=600).contains(&options.duration),
        "duration must be 1–600 seconds"
    );
    ensure!((1..=3).contains(&options.shift), "shift must be 1, 2, or 3");
    let snapshot = resolve_model_files(model, &[TURBO, SILENCE, QWEN, TOKENIZER, VAE])?;
    let (caption_tokens, lyric_tokens) = tokenize(&snapshot, options)?;
    let (caption_rows, lyric_rows) = (caption_tokens.len() as u64, lyric_tokens.len() as u64);
    let seconds = options.duration as u64;
    let source = source();
    let (runtime, artifact) = load_runtime(runtime_sources(&source), configured_gpu_dialect()?)?;

    let caption_spec: Vec<Binding> = serde_json::from_str(CAPTION)?;
    let lyrics_spec: Vec<Binding> = serde_json::from_str(LYRICS)?;
    let text = load_weights(
        &runtime,
        &artifact,
        &snapshot.join(QWEN),
        &[&caption_spec, &lyrics_spec],
    )?;
    let caption_tokens = runtime.mem_u64(&caption_tokens)?;
    let lyric_tokens = runtime.mem_u64(&lyric_tokens)?;
    eprintln!("Encoding caption and lyrics");
    let caption = stage(
        &artifact,
        "acestep.embed-caption",
        &text,
        &caption_spec,
        vec![caption_tokens.as_ref().into()],
        &[caption_rows],
    )?;
    let lyrics = stage(
        &artifact,
        "acestep.embed-lyrics",
        &text,
        &lyrics_spec,
        vec![lyric_tokens.as_ref().into()],
        &[lyric_rows],
    )?;
    drop(text);

    let data = fs::read(snapshot.join(SILENCE)).context("reading ACE-Step silence archive")?;
    let storage = runtime.mem_u8(silence::tensor(&data, SILENCE_BYTES)?)?;
    let silence = run(&artifact, "acestep.silence", vec![storage.as_ref().into()])?;
    drop(storage);

    let condition_spec: Vec<Binding> = serde_json::from_str(CONDITION)?;
    let sample_spec: Vec<Binding> = serde_json::from_str(SAMPLE)?;
    let dit = load_weights(
        &runtime,
        &artifact,
        &snapshot.join(TURBO),
        &[&condition_spec, &sample_spec],
    )?;
    let condition = stage(
        &artifact,
        "acestep.condition",
        &dit,
        &condition_spec,
        vec![
            caption.as_ref().into(),
            lyrics.as_ref().into(),
            silence.as_ref().into(),
        ],
        &[caption_rows, lyric_rows],
    )?;
    eprintln!("Denoising latents");
    let latents = stage(
        &artifact,
        "acestep.sample",
        &dit,
        &sample_spec,
        vec![
            condition.as_ref().into(),
            silence.as_ref().into(),
            seconds.into(),
            caption_rows.into(),
            lyric_rows.into(),
            u64::from(options.shift).into(),
        ],
        &[options.seed],
    )?;
    drop(dit);

    eprintln!("Decoding stereo audio");
    let decode_spec: Vec<Binding> = serde_json::from_str(DECODE)?;
    let vae = load_weights(&runtime, &artifact, &snapshot.join(VAE), &[&decode_spec])?;
    let audio = stage(
        &artifact,
        "acestep.decode",
        &vae,
        &decode_spec,
        vec![latents.as_ref().into(), seconds.into()],
        &[],
    )?;
    let samples = audio
        .try_to_u16_vec()?
        .into_iter()
        .map(bf16_to_f32)
        .collect::<Vec<_>>();
    write_wav(&options.output, &samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use catena_lang::runtime::GpuDialect;

    #[test]
    #[ignore = "compiles the full music graph for both GPU dialects"]
    fn compiles_music_stages() -> Result<()> {
        let source = source();
        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            crate::catena::compile_sources(runtime_sources(&source), dialect)?;
        }
        Ok(())
    }
}
