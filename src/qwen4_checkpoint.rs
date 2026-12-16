//! Text weight layout and pageable n-gram lookup for Qwen4.
mod gguf;
use anyhow::{Context, Result, ensure};
pub(crate) use gguf::{GgufWeights, gguf_inventory};
use safetensors::Dtype;

use crate::{
    spec::{LayerType, ModelArchitecture, ModelConfig, TensorSpec, WeightDtype},
    weights::Weights,
};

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

pub(crate) struct Ngrams {
    multipliers: [i64; 3],
    heads: Vec<(usize, i64)>,
    heads_per_ngram: usize,
    row_width: usize,
    eos: u64,
    // Exclusive row ends in checkpoint shard order.
    parts: Vec<(usize, String)>,
}

impl Ngrams {
    pub(crate) fn open(
        config: &ModelConfig,
        weights: &Weights,
        text_prefix: &str,
    ) -> Result<Option<Self>> {
        let Some(q) = &config.qwen4 else {
            return Ok(None);
        };
        let Some(layer) = q.ple_layer(config.num_layers) else {
            return Ok(None);
        };
        let prefix = ngram_prefix(text_prefix, layer);
        let heads = q.ngram_heads();
        let read = |suffix: &str, count| -> Result<Vec<i64>> {
            let name = format!("{prefix}.{suffix}");
            let info = weights.validate_shape(&name, &[count])?;
            ensure!(info.dtype == Dtype::I64, "{name}: expected I64");
            Ok(weights
                .raw_bytes(&name)?
                .chunks_exact(8)
                .map(|value| i64::from_le_bytes(value.try_into().unwrap()))
                .collect())
        };
        let multipliers = read(METADATA[0], 3)?.try_into().unwrap();
        let offsets = read(METADATA[1], heads)?;
        let sizes = read(METADATA[2], heads)?;
        let row_width = q.ple_embed_dim / heads;
        let mut parts = Vec::with_capacity(q.split_ngram_parts);
        for suffix in ngram_suffixes(q.split_ngram_parts).skip(METADATA.len()) {
            let name = format!("{prefix}.{suffix}");
            let info = weights
                .tensors
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                info.dtype == Dtype::BF16
                    && info.shape.len() == 2
                    && info.shape[0] > 0
                    && info.shape[1] == row_width,
                "{name}: invalid BF16 n-gram shard shape {:?}",
                info.shape
            );
            parts.push((info.shape[0], name));
        }
        Ok(Some(Self::new(
            config,
            multipliers,
            &offsets,
            &sizes,
            parts,
        )?))
    }

    fn new(
        config: &ModelConfig,
        multipliers: [i64; 3],
        offsets: &[i64],
        sizes: &[i64],
        mut parts: Vec<(usize, String)>,
    ) -> Result<Self> {
        let q = config.qwen4.as_ref().context("missing Qwen4 config")?;
        ensure!(
            offsets.len() == q.ngram_heads() && offsets.len() == sizes.len(),
            "invalid n-gram head count"
        );
        let mut rows = 0usize;
        for (end, _) in &mut parts {
            rows = rows
                .checked_add(*end)
                .context("n-gram row count overflow")?;
            *end = rows;
        }
        let mut next = 0;
        let heads: Vec<_> = offsets
            .iter()
            .copied()
            .zip(sizes.iter().copied())
            .map(|(offset, size)| {
                ensure!(
                    offset == next && size >= q.ngram_vocab_size_base as i64,
                    "invalid n-gram range"
                );
                next = offset.checked_add(size).context("n-gram offset overflow")?;
                ensure!(next <= rows as i64, "n-gram range exceeds the table");
                Ok((offset as usize, size))
            })
            .collect::<Result<_>>()?;
        let divisor = q.make_ngram_vocab_size_divisible_by;
        ensure!(
            rows.is_multiple_of(divisor) && rows - (next as usize) < divisor,
            "invalid n-gram padding"
        );
        Ok(Self {
            multipliers,
            heads,
            row_width: q.ple_embed_dim / q.ngram_heads(),
            parts,
            heads_per_ngram: q.heads_per_ngram,
            eos: config.eos_token_id.context("missing n-gram EOS token")?,
        })
    }

    pub(crate) fn elements(&self) -> usize {
        self.parts.last().unwrap().0 * self.row_width
    }

    pub(crate) fn gather<'a>(
        &self,
        tokens: &[u64],
        history: &mut [u64; 2],
        raw_bytes: impl Fn(&str) -> Result<&'a [u8]>,
    ) -> Result<Vec<u16>> {
        let mut result = Vec::with_capacity(tokens.len() * self.heads.len() * self.row_width);
        for &token in tokens {
            let hashes = self.hashes(token, history);
            for (head, &(offset, size)) in self.heads.iter().enumerate() {
                let row = offset + hashes[head / self.heads_per_ngram].rem_euclid(size) as usize;
                let part = self.parts.partition_point(|(end, _)| *end <= row);
                let first = if part == 0 { 0 } else { self.parts[part - 1].0 };
                let bytes = raw_bytes(&self.parts[part].1)?;
                let width = self.row_width * 2;
                let start = (row - first) * width;
                result.extend(
                    bytes[start..start + width]
                        .chunks_exact(2)
                        .map(|value| u16::from_le_bytes(value.try_into().unwrap())),
                );
            }
        }
        Ok(result)
    }

    fn hashes(&self, token: u64, history: &mut [u64; 2]) -> [i64; 2] {
        let [prev, older] = *history;
        let bigram = (token as i64).wrapping_mul(self.multipliers[0])
            ^ (prev as i64).wrapping_mul(self.multipliers[1]);
        let trigram = bigram ^ (older as i64).wrapping_mul(self.multipliers[2]);
        *history = if token == self.eos {
            [self.eos; 2]
        } else {
            [token, prev]
        };
        [bigram, trigram]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        hfhub::{HubCheckpoint, download_model_with_layer_limit},
        qwen_checkpoint::QwenWeights,
    };

    #[test]
    fn hashes_respect_eos_and_append_boundaries() {
        let table = Ngrams {
            multipliers: [3, 5, 7],
            heads: Vec::new(),
            heads_per_ngram: 0,
            row_width: 0,
            eos: 10,
            parts: Vec::new(),
        };
        let mut history = [10, 10];
        assert_eq!(table.hashes(2, &mut history), [6 ^ 50, 6 ^ 50 ^ 70]);
        assert_eq!(table.hashes(3, &mut history), [9 ^ 10, 9 ^ 10 ^ 70]);
        assert_eq!(table.hashes(10, &mut history), [30 ^ 15, 30 ^ 15 ^ 14]);
        assert_eq!(table.hashes(1, &mut history), [3 ^ 50, 3 ^ 50 ^ 70]);
    }

    #[test]
    #[ignore = "requires the cached Qwen4 safetensors checkpoint"]
    fn validates_cached_prefix_and_full_checkpoint() -> Result<()> {
        let checkpoint = download_model_with_layer_limit("Qwen/Qwen4-35B-A3B", Some(10))?;
        let tokenizer = checkpoint.tokenizer()?;
        let mut tokens = tokenizer.encode("Gravity is")?;
        assert!(!tokens.is_empty());
        let HubCheckpoint::Safetensors { path, config } = checkpoint else {
            anyhow::bail!("expected Qwen4 safetensors");
        };
        assert_eq!(config.num_layers, 10);
        let weights = QwenWeights::open(&path, &config, &crate::spec::weight_specs(&config)?)?;
        let eos = config.eos_token_id.unwrap();
        tokens.push(eos);
        tokens.push(tokens[0]);
        let all = weights.ngram_rows(&tokens, &mut [eos; 2])?;
        let mut history = [eos; 2];
        let split = tokens
            .iter()
            .map(|&token| weights.ngram_rows(&[token], &mut history))
            .collect::<Result<Vec<_>>>()?
            .concat();
        assert_eq!(all, split);
        assert!(all.iter().any(|&value| value != 0));
        assert_eq!(weights.ngram_elements(), 160_003_584 * 128);
        assert_eq!(
            config.qwen4.as_ref().unwrap().stop_token_ids,
            [248046, 248044]
        );
        let full = download_model_with_layer_limit("Qwen/Qwen4-35B-A3B", None)?;
        let HubCheckpoint::Safetensors { path, config } = full else {
            anyhow::bail!("expected full Qwen4 safetensors");
        };
        assert_eq!(config.num_layers, 40);
        let full = QwenWeights::open(&path, &config, &crate::spec::weight_specs(&config)?)?;
        assert_eq!(full.ngram_elements(), weights.ngram_elements());
        Ok(())
    }
}
