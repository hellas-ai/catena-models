//! Text weight layout and pageable n-gram lookup for Qwen4.
mod gguf;
use anyhow::{Context, Result, ensure};
pub(crate) use gguf::gguf_inventory;

use crate::spec::{LayerType, ModelArchitecture, ModelConfig, TensorSpec, WeightDtype};

pub(crate) fn qwen35_config(config: &ModelConfig) -> ModelConfig {
    let mut base = config.clone();
    base.architecture = ModelArchitecture::Qwen35Moe;
    base.qwen4 = None;
    base
}

pub(crate) fn weight_specs(config: &ModelConfig) -> Result<Vec<TensorSpec>> {
    let q = config.qwen4.as_ref().context("missing Qwen4 config")?;
    let hidden = config.hidden_size;
    let wide = q.hc_count * hidden;
    let mut specs = crate::spec::weight_specs(&qwen35_config(config))?;
    specs.retain(|spec| {
        spec.name != "model.norm.weight"
            && !spec.name.ends_with(".input_layernorm.weight")
            && !spec.name.ends_with(".post_attention_layernorm.weight")
    });
    let mut add = |name, gguf_name, dtype, shape| {
        specs.push(TensorSpec::one(name, gguf_name, dtype, shape));
    };
    let mut mixer = |prefix: &str, gguf: &str, inject| {
        for (suffix, gguf_suffix, dtype, shape) in [
            ("hc_norm.weight", "norm", WeightDtype::F32, vec![wide]),
            (
                "input_mix_weight_down.weight",
                "down",
                WeightDtype::Bf16,
                vec![q.hc_lowrank, wide],
            ),
            (
                "input_mix_weight_up.weight",
                "up",
                WeightDtype::Bf16,
                vec![wide, q.hc_lowrank],
            ),
        ] {
            add(
                format!("{prefix}.{suffix}"),
                format!("{gguf}_{gguf_suffix}.weight"),
                dtype,
                shape,
            );
        }
        if inject {
            add(
                format!("{prefix}.block_inject_weight.weight"),
                format!("{gguf}_inject.weight"),
                WeightDtype::Bf16,
                vec![q.hc_count, wide],
            );
        }
    };
    mixer("model.hyper_connection_mixer", "output_hc", false);
    for layer in 0..config.num_layers {
        mixer(
            &format!("model.layers.{layer}.attn_hyper_connection"),
            &format!("blk.{layer}.hc_attn"),
            true,
        );
        mixer(
            &format!("model.layers.{layer}.mlp_hyper_connection"),
            &format!("blk.{layer}.hc_ffn"),
            true,
        );
    }
    for layer in 0..config.num_layers {
        if config.layer_type(layer) != LayerType::FullAttention {
            continue;
        }
        let prefix = format!("model.layers.{layer}.self_attn.indexer");
        for (name, gguf) in [
            ("q_layernorm.weight", "q_norm"),
            ("k_layernorm.weight", "k_norm"),
        ] {
            add(
                format!("{prefix}.{name}"),
                format!("blk.{layer}.indexer.{gguf}.weight"),
                WeightDtype::F32,
                vec![q.indexer_head_dim],
            );
        }
        add(
            format!("{prefix}.index_qk_proj.weight"),
            format!("blk.{layer}.indexer.qk_proj.weight"),
            WeightDtype::Bf16,
            vec![
                (q.indexer_n_heads + q.indexer_kv_heads) * q.indexer_head_dim,
                hidden,
            ],
        );
    }
    if let Some(layer) = q.ple_layer(config.num_layers) {
        let prefix = format!("model.layers.{layer}.ple");
        for name in ["conv", "key", "query"] {
            add(
                format!("{prefix}.norm_{name}.weight"),
                format!("blk.{layer}.ple_norm_{name}.weight"),
                WeightDtype::F32,
                vec![wide],
            );
        }
        for (name, gguf, shape) in [
            (
                "conv1d.weight",
                "conv1d",
                vec![wide, 1, q.ple_conv_kernel_size],
            ),
            ("key_proj.weight", "key", vec![wide, q.ple_embed_dim]),
            ("value_proj.weight", "value", vec![hidden, q.ple_embed_dim]),
        ] {
            add(
                format!("{prefix}.{name}"),
                format!("blk.{layer}.ple_{gguf}.weight"),
                WeightDtype::Bf16,
                shape,
            );
        }
    }
    Ok(specs)
}

const METADATA: [&str; 3] = [
    "layer_multipliers",
    "ngram_heads_offsets",
    "ngram_heads_vocab_sizes",
];

fn ngram_suffixes(parts: usize) -> impl Iterator<Item = String> {
    METADATA
        .into_iter()
        .map(str::to_owned)
        .chain((0..parts).map(|part| format!("ngram_embedding.shard_{part}.weight")))
}

fn ngram_prefix(text_prefix: &str, layer: usize) -> String {
    format!("{text_prefix}layers.{layer}.ple.ple_embedding")
}

pub(crate) fn ngram_names(config: &ModelConfig) -> Vec<String> {
    let Some(q) = &config.qwen4 else {
        return Vec::new();
    };
    let Some(layer) = q.ple_layer(config.num_layers) else {
        return Vec::new();
    };
    let prefix = ngram_prefix("model.", layer);
    ngram_suffixes(q.split_ngram_parts)
        .map(|name| format!("{prefix}.{name}"))
        .collect()
}

/// Check the n-gram head ranges against a table of `rows` rows.
fn validate_ngrams(
    config: &ModelConfig,
    offsets: &[i64],
    sizes: &[i64],
    rows: usize,
) -> Result<()> {
    let q = config.qwen4.as_ref().context("missing Qwen4 config")?;
    ensure!(
        offsets.len() == q.ngram_heads() && offsets.len() == sizes.len(),
        "invalid n-gram head count"
    );
    let mut next = 0i64;
    for (&offset, &size) in offsets.iter().zip(sizes) {
        ensure!(
            offset == next && size >= q.ngram_vocab_size_base as i64,
            "invalid n-gram range"
        );
        next = offset.checked_add(size).context("n-gram offset overflow")?;
        ensure!(next <= rows as i64, "n-gram range exceeds the table");
    }
    let divisor = q.make_ngram_vocab_size_divisible_by;
    ensure!(
        rows.is_multiple_of(divisor) && rows - (next as usize) < divisor,
        "invalid n-gram padding"
    );
    Ok(())
}
