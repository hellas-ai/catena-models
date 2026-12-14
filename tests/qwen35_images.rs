//! Checkpoint-backed checks are opt-in; ordinary tests need no GPU or downloads.
use anyhow::{Context, Result, ensure};
use catena_models::{
    catena::InferenceOptions,
    hfhub::{HubCheckpoint, download_gguf, download_mmproj, download_model_for_images},
    model::{Model, configured_gpu_dialect},
    tokenizer::QwenTokenizer,
    vision::{PreparedMultimodalPrompt, VisionModel},
};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};
fn reference_dir() -> Result<PathBuf> {
    Ok(std::env::var_os("QWEN35_REFERENCE")
        .context("set QWEN35_REFERENCE")?
        .into())
}
fn f32_file(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    ensure!(bytes.len().is_multiple_of(4), "invalid float fixture");
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect())
}
fn compare(actual: &[f32], expected: &[f32], max_limit: f32, mean_limit: f32) -> Result<()> {
    ensure!(
        actual.len() == expected.len() && !actual.is_empty(),
        "fixture shape mismatch"
    );
    ensure!(actual.iter().all(|v| v.is_finite()), "nonfinite output");
    let errors: Vec<_> = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let max = errors.iter().copied().fold(0_f32, f32::max);
    let mean = errors.iter().sum::<f32>() / errors.len() as f32;
    eprintln!("max absolute error {max}, mean absolute error {mean}");
    ensure!(
        max <= max_limit && mean <= mean_limit,
        "numerical fixture mismatch: max={max}, mean={mean}"
    );
    Ok(())
}
#[test]
#[ignore = "requires QWEN35_REFERENCE and QWEN35_MODEL; tokenizer/prompt parity only, no GPU"]
fn tokenizer_prompt_matches_reference() -> Result<()> {
    let dir = reference_dir()?;
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("metadata.json"))?)?;
    let tokenizer = QwenTokenizer::from_gguf(
        download_gguf(&std::env::var("QWEN35_MODEL").context("set QWEN35_MODEL")?)?.primary,
    )?
    .context("GGUF tokenizer missing")?;
    let tokens = tokenizer.encode_without_special_tokens(
        meta["template_text"].as_str().context("missing template")?,
    )?;
    // Replace each single image pad with its merged image-token count.
    let pad = tokenizer.special_token_id("<|image_pad|>")?;
    let mut expanded = vec![];
    let mut grids = meta["grids"].as_array().unwrap().iter();
    for t in tokens {
        if t == pad {
            let g = grids.next().context("image span mismatch")?;
            expanded.resize(
                expanded.len() + (g[1].as_u64().unwrap() * g[2].as_u64().unwrap() / 4) as usize,
                pad,
            );
        } else {
            expanded.push(t);
        }
    }
    ensure!(
        serde_json::json!(expanded) == meta["tokens"],
        "GGUF tokenizer differs from reference"
    );
    Ok(())
}
#[test]
#[ignore = "requires a supported HIP GPU, QWEN35_MODEL and QWEN35_REFERENCE; QWEN35_MMPROJ_MODEL is optional"]
fn native_images_prefill_and_cached_decode_match_reference() -> Result<()> {
    let dir = reference_dir()?;
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("metadata.json"))?)?;
    let dialect = configured_gpu_dialect()?;
    let started = Instant::now();
    let selector = std::env::var("QWEN35_MODEL").context("set QWEN35_MODEL")?;
    let checkpoint = download_gguf(&selector)?;
    let model = Model::load_gguf_with_multimodal_options_and_dialect(
        &checkpoint.primary,
        InferenceOptions::default(),
        dialect,
    )?;
    let tokenizer =
        QwenTokenizer::from_gguf(&checkpoint.primary)?.context("GGUF tokenizer missing")?;
    let vision = VisionModel::load_gguf(
        download_mmproj(&std::env::var("QWEN35_MMPROJ_MODEL").unwrap_or(selector))?,
        dialect,
        meta["max_pixels"].as_u64().map(|n| n as usize),
    )?;
    eprintln!("load/compile {:?}", started.elapsed());
    let mut images = vec![];
    for (i, name) in ["square", "portrait"].iter().enumerate() {
        let image = vision.encode_image(dir.join(format!("{name}.png")))?;
        // Native HF BF16 CPU vs GPU differs by up to 9.3% on this checkpoint.
        // Keep strict language-logit limits and exact greedy agreement below.
        let actual = image.to_f32_vec()?;
        let expected = f32_file(&dir.join(format!("image-{i}-embedding.f32")))?;
        ensure!(
            actual.len() == expected.len() && !actual.is_empty(),
            "embedding shape mismatch"
        );
        let error = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>();
        let signal = expected.iter().map(|b| f64::from(*b).powi(2)).sum::<f64>();
        let relative = (error / signal).sqrt();
        eprintln!("image-{i} relative RMS {relative}");
        ensure!(
            relative.is_finite() && relative < 0.10,
            "native BF16 embedding mismatch: {relative}"
        );
        images.push(image);
    }
    let prepared =
        PreparedMultimodalPrompt::new(&tokenizer, meta["prompt"].as_str().unwrap(), images)?;
    ensure!(
        serde_json::json!(prepared.tokens()) == meta["tokens"],
        "expanded prompt differs"
    );
    ensure!(
        serde_json::json!(prepared.positions()) == meta["positions"],
        "MRoPE positions differ"
    );
    ensure!(
        prepared.rope_delta() == meta["rope_delta"].as_i64().unwrap(),
        "RoPE decode delta differs"
    );
    let mut session = model.session(prepared.token_count() + 4)?;
    let started = Instant::now();
    let mut logits = session.prefill_multimodal_logits(&prepared)?;
    eprintln!("prefill {:?}", started.elapsed());
    // Language inference always uses BF16, including comparisons with F32 HF
    // references. Keep exact greedy-token agreement alongside bounded logits.
    let (max, mean) = (1.0, 0.2);
    let mut numerical = compare(
        &logits,
        &f32_file(&dir.join("prefill-logits.f32"))?,
        max,
        mean,
    );
    ensure!(
        session.position() == prepared.token_count(),
        "image tokens did not advance cache"
    );
    for step in 0..3 {
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u64;
        ensure!(
            Some(next) == meta["generated"][step].as_u64(),
            "greedy output differs at step {step}"
        );
        let started = Instant::now();
        logits = session.decode_logits(next)?;
        eprintln!("decode-{step} {:?}", started.elapsed());
        let result = compare(
            &logits,
            &f32_file(&dir.join(format!("decode-{step}-logits.f32")))?,
            max,
            mean,
        );
        if numerical.is_ok() {
            numerical = result;
        }
    }
    eprintln!("all three greedy tokens match the reference");
    numerical
}

#[test]
#[ignore = "requires a GPU and QWEN_SAFETENSORS_IMAGE_REFERENCE with a two-image Transformers fixture"]
fn safetensors_images_prefill_and_resume_match_reference() -> Result<()> {
    let dir = PathBuf::from(
        std::env::var_os("QWEN_SAFETENSORS_IMAGE_REFERENCE")
            .context("set QWEN_SAFETENSORS_IMAGE_REFERENCE")?,
    );
    let selector = std::env::var("QWEN_SAFETENSORS_IMAGE_MODEL")
        .unwrap_or_else(|_| "Qwen/Qwen3.5-0.8B".into());
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("metadata.json"))?)?;
    let checkpoint = download_model_for_images(&selector, Some(10))?;
    let HubCheckpoint::Safetensors { path, .. } = &checkpoint else {
        anyhow::bail!("expected an embedded safetensors vision tower");
    };
    let tokenizer = checkpoint.tokenizer()?;
    let options = InferenceOptions::default().with_wmma_prefill(true);
    let model = Model::load_checkpoint_with_multimodal_options(&checkpoint, options)?;
    let vision = VisionModel::load_qwen_safetensors(path, model.gpu_dialect(), None)?;
    let mut images = vec![];
    for (i, name) in ["square", "portrait"].iter().enumerate() {
        let image = vision.encode_image(dir.join(format!("{name}.png")))?;
        compare_relative(
            &image.to_f32_vec()?,
            &f32_file(&dir.join(format!("image-{i}-embedding.f32")))?,
            0.10,
        )?;
        images.push(image);
    }
    let prepared = PreparedMultimodalPrompt::qwen_chat(
        &tokenizer,
        meta["prompt"].as_str().context("missing prompt")?,
        images,
    )?;
    assert_eq!(serde_json::json!(prepared.tokens()), meta["tokens"]);
    assert_eq!(serde_json::json!(prepared.positions()), meta["positions"]);
    assert_eq!(serde_json::json!(prepared.rope_delta()), meta["rope_delta"]);

    let mut session = model.session(prepared.token_count() + 1)?;
    let logits = session.prefill_multimodal_logits(&prepared)?;
    compare_relative(&logits, &f32_file(&dir.join("prefill-logits.f32"))?, 0.15)?;
    assert_eq!(session.position(), prepared.token_count());
    let next = meta["generated"][0]
        .as_u64()
        .context("missing next token")?;
    let saved = session.into_checkpoint()?;
    let decoded = model.resume_checkpoint(&saved)?.decode_logits(next)?;
    assert_eq!(
        decoded,
        model.resume_checkpoint(&saved)?.decode_logits(next)?
    );
    let reference = f32_file(&dir.join("decode-0-logits.f32"))?;
    // The Qwen4 prefix amplifies BF16 differences on this decode step.
    // Require greedy agreement as well as a bounded logit error.
    let limit = if model.config().qwen4.is_some() {
        0.23
    } else {
        0.15
    };
    compare_relative(&decoded, &reference, limit)?;
    let top = |logits: &[f32]| {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(index, _)| index)
    };
    assert_eq!(top(&logits), Some(next as usize));
    assert_eq!(top(&decoded), top(&reference));
    Ok(())
}

fn compare_relative(actual: &[f32], expected: &[f32], limit: f64) -> Result<()> {
    assert_eq!(actual.len(), expected.len());
    let (error, signal) =
        actual
            .iter()
            .zip(expected)
            .fold((0.0, 0.0), |(error, signal), (&actual, &expected)| {
                let expected = f64::from(expected);
                (
                    error + (f64::from(actual) - expected).powi(2),
                    signal + expected.powi(2),
                )
            });
    let relative = (error / signal).sqrt();
    eprintln!("relative RMS error {relative:.4}");
    ensure!(
        relative < limit,
        "relative RMS error {relative:.4} exceeds {limit}"
    );
    Ok(())
}
