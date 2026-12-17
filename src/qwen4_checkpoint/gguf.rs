//! Map the qwen4exp GGUF layout to the Qwen4 text ABI.
use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::validate_ngrams;
use crate::{
    checkpoint::{read_metadata, resolve_gguf_paths},
    spec::{ModelConfig, TensorSpec, WeightDtype, weight_specs},
};

enum Input {
    View(TensorSpec),
    Concat([TensorSpec; 2]),
}

impl Input {
    fn new(config: &ModelConfig, spec: &TensorSpec) -> Self {
        let q = config.qwen4.as_ref().unwrap();
        let mut tensor = TensorSpec::one(
            spec.name.clone(),
            spec.gguf_name.clone(),
            spec.dtype,
            spec.shape.clone(),
        );
        if let Some((layer, name)) = spec
            .gguf_name
            .strip_prefix("blk.")
            .and_then(|s| s.split_once('.'))
        {
            let qkv = || config.linear_qkv_size().unwrap();
            let inner = || config.linear_inner_size.unwrap();
            let rank = || config.linear_time_step_rank.unwrap();
            // The GGUF exporter fuses these projections into one tensor.
            let fused = match name {
                "attn_qkv.weight" => Some(("attn_qkv_gate", qkv() + inner())),
                "attn_gate.weight" => Some(("attn_qkv_gate", qkv() + inner())),
                "ssm_beta.weight" => Some(("ssm_beta_alpha", 2 * rank())),
                "ssm_alpha.weight" => Some(("ssm_beta_alpha", 2 * rank())),
                "hc_attn_down.weight" => Some(("hc_attn_down_inject", q.hc_lowrank + q.hc_count)),
                "hc_attn_inject.weight" => Some(("hc_attn_down_inject", q.hc_lowrank + q.hc_count)),
                "hc_ffn_down.weight" => Some(("hc_ffn_down_inject", q.hc_lowrank + q.hc_count)),
                "hc_ffn_inject.weight" => Some(("hc_ffn_down_inject", q.hc_lowrank + q.hc_count)),
                _ => None,
            };
            if let Some((name, rows)) = fused {
                tensor.gguf_name = format!("blk.{layer}.{name}.weight");
                tensor.shape[0] = rows;
            }
            if name == "ple_conv1d.weight" {
                tensor.shape.remove(1);
            }
            if name == "indexer.qk_proj.weight" {
                return Self::Concat([("q", q.indexer_n_heads), ("k", q.indexer_kv_heads)].map(
                    |(kind, heads)| {
                        let name = format!("blk.{layer}.indexer.{kind}_proj.weight");
                        TensorSpec::one(
                            name.clone(),
                            name,
                            spec.dtype,
                            vec![heads * q.indexer_head_dim, config.hidden_size],
                        )
                    },
                ));
            }
        }
        Self::View(tensor)
    }

    fn tensors(&self) -> &[TensorSpec] {
        match self {
            Self::View(tensor) => std::slice::from_ref(tensor),
            Self::Concat(tensors) => tensors,
        }
    }
}

fn ngram_table(path: &Path, config: &ModelConfig) -> Result<Option<TensorSpec>> {
    let q = config.qwen4.as_ref().context("missing Qwen4 config")?;
    if q.ple_layer(config.num_layers).is_none() {
        return Ok(None);
    }
    let primary = resolve_gguf_paths(path)?;
    let metadata = read_metadata(&primary[0])?;
    let read = |key| -> Result<Vec<i64>> {
        let key = format!("qwen4exp.ple.{key}");
        let values = metadata
            .get(&key)
            .with_context(|| format!("GGUF is missing {key}"))?;
        serde_json::from_value(values.clone()).with_context(|| format!("invalid {key}"))
    };
    let multipliers = read("layer_multipliers")?;
    ensure!(
        multipliers.len() == 3,
        "expected three Qwen4 n-gram multipliers"
    );
    let offsets = read("head_offsets")?;
    let sizes = read("head_vocab_sizes")?;
    let end = offsets
        .last()
        .zip(sizes.last())
        .and_then(|(offset, size)| offset.checked_add(*size))
        .and_then(|end| usize::try_from(end).ok())
        .context("invalid Qwen4 GGUF n-gram table end")?;
    let rows = end
        .checked_next_multiple_of(q.make_ngram_vocab_size_divisible_by)
        .context("Qwen4 GGUF n-gram table row count overflow")?;
    validate_ngrams(config, &offsets, &sizes, rows)?;
    let name = "per_layer_token_embd.weight";
    Ok(Some(TensorSpec::one(
        name.into(),
        name.into(),
        WeightDtype::Bf16,
        vec![rows, q.ple_embed_dim / q.ngram_heads()],
    )))
}

pub(crate) fn gguf_inventory(path: &Path, config: &ModelConfig) -> Result<Vec<TensorSpec>> {
    let mut inventory = Vec::new();
    for spec in weight_specs(config)? {
        inventory.extend_from_slice(Input::new(config, &spec).tensors());
    }
    if let Some(spec) = ngram_table(path, config)? {
        inventory.push(spec);
    }
    Ok(inventory)
}
