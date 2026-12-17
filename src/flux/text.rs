//! Klein Qwen3 conditioning; reuses the dense Qwen .hex decoder through layer 27.
use anyhow::Result;
use std::path::Path;
use tokenizers::Tokenizer;
pub(super) const LAYER_NAMES: [&str; 11] = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];
pub const SEQUENCE: usize = 512;
pub const CAPTURES: [usize; 3] = [9, 18, 27];
pub struct PromptTokens {
    pub ids: Vec<u64>,
    pub valid: usize,
}
pub fn tokenize(snapshot: &Path, prompt: &str) -> Result<PromptTokens> {
    let mut tokenizer = Tokenizer::from_file(snapshot.join("tokenizer/tokenizer.json"))
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(None)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let text = format!(
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    let e = tokenizer
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let mut ids: Vec<u64> = e
        .get_ids()
        .iter()
        .take(SEQUENCE)
        .map(|&v| v as u64)
        .collect();
    let valid = ids.len();
    ids.resize(SEQUENCE, 151643);
    Ok(PromptTokens { ids, valid })
}
/// The checkpoint tensors of `flux.encode-text` in argument order, with their
/// shapes. Norm weights are stored as F32 and the rest as BF16.
pub fn weight_shapes(config: &crate::spec::ModelConfig) -> Vec<(String, Vec<usize>)> {
    let h = config.hidden_size;
    let q = config.num_attention_heads * config.head_dim;
    let kv = config.num_key_value_heads * config.head_dim;
    let ff = config.intermediate_size;
    let shapes = vec![
        vec![h],
        vec![q, h],
        vec![kv, h],
        vec![kv, h],
        vec![h, q],
        vec![config.head_dim],
        vec![config.head_dim],
        vec![h],
        vec![ff, h],
        vec![ff, h],
        vec![h, ff],
    ];
    let mut tensors = vec![(
        "model.embed_tokens.weight".to_owned(),
        vec![config.vocabulary_size, h],
    )];
    for layer in 0..27 {
        for (suffix, shape) in LAYER_NAMES.iter().zip(&shapes) {
            tensors.push((format!("model.layers.{layer}.{suffix}"), shape.clone()));
        }
    }
    tensors
}
pub fn generated_source_with_debug(
    config: &crate::spec::ModelConfig,
    debug: bool,
) -> Result<String> {
    Ok(super::kernels::with_wmma(super::kernels::text(
        config, debug,
    )?))
}

/// Shared checkpoint argument order for standalone Hex assets.
pub(super) fn weight_comments() -> String {
    let mut source =
        "\n# Safetensors arguments for flux.encode-text:\n# w0: model.embed_tokens.weight (BF16)\n"
            .to_owned();
    for l in 0..27 {
        for (i, suffix) in LAYER_NAMES.iter().enumerate() {
            let dtype = if suffix.ends_with("norm.weight") {
                "F32"
            } else {
                "BF16"
            };
            source.push_str(&format!(
                "# w{}: model.layers.{l}.{suffix} ({dtype})\n",
                1 + l * 11 + i
            ));
        }
    }
    source
}
