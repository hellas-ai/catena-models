//! Checkpoint-backed checks are opt-in; ordinary tests need no GPU or downloads.
use anyhow::{Context, Result, ensure};
use catena_models::{hfhub::download_gguf, tokenizer::QwenTokenizer};
use std::path::PathBuf;
fn reference_dir() -> Result<PathBuf> {
    Ok(std::env::var_os("QWEN35_REFERENCE")
        .context("set QWEN35_REFERENCE")?
        .into())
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
