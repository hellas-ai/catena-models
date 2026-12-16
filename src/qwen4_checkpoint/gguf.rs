//! Map the qwen4exp GGUF layout to the Qwen4 text ABI.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use catena_lang::runtime::{MemOwn, MemRef, Runtime};

use super::Ngrams;
use crate::{
    checkpoint::{Checkpoint, TensorView, read_metadata, resolve_gguf_paths},
    spec::{ModelConfig, TensorSpec, WeightDtype, weight_specs},
};

enum Input {
    View {
        tensor: TensorSpec,
        row_offset: usize,
    },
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
        let mut row_offset = 0;
        if let Some((layer, name)) = spec
            .gguf_name
            .strip_prefix("blk.")
            .and_then(|s| s.split_once('.'))
        {
            let qkv = || config.linear_qkv_size().unwrap();
            let inner = || config.linear_inner_size.unwrap();
            let rank = || config.linear_time_step_rank.unwrap();
            // The GGUF exporter places these projections in consecutive row ranges.
            let fused = match name {
                "attn_qkv.weight" => Some(("attn_qkv_gate", qkv() + inner(), 0)),
                "attn_gate.weight" => Some(("attn_qkv_gate", qkv() + inner(), qkv())),
                "ssm_beta.weight" => Some(("ssm_beta_alpha", 2 * rank(), 0)),
                "ssm_alpha.weight" => Some(("ssm_beta_alpha", 2 * rank(), rank())),
                "hc_attn_down.weight" => {
                    Some(("hc_attn_down_inject", q.hc_lowrank + q.hc_count, 0))
                }
                "hc_attn_inject.weight" => Some((
                    "hc_attn_down_inject",
                    q.hc_lowrank + q.hc_count,
                    q.hc_lowrank,
                )),
                "hc_ffn_down.weight" => Some(("hc_ffn_down_inject", q.hc_lowrank + q.hc_count, 0)),
                "hc_ffn_inject.weight" => Some((
                    "hc_ffn_down_inject",
                    q.hc_lowrank + q.hc_count,
                    q.hc_lowrank,
                )),
                _ => None,
            };
            if let Some((name, rows, offset)) = fused {
                tensor.gguf_name = format!("blk.{layer}.{name}.weight");
                tensor.shape[0] = rows;
                row_offset = offset;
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
        Self::View { tensor, row_offset }
    }

    fn tensors(&self) -> &[TensorSpec] {
        match self {
            Self::View { tensor, .. } => std::slice::from_ref(tensor),
            Self::Concat(tensors) => tensors,
        }
    }
}

fn ngram_table(path: &Path, config: &ModelConfig) -> Result<Option<(TensorSpec, Ngrams)>> {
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
    let multipliers = read("layer_multipliers")?
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected three Qwen4 n-gram multipliers"))?;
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
    let name = "per_layer_token_embd.weight";
    let table = Ngrams::new(
        config,
        multipliers,
        &offsets,
        &sizes,
        vec![(rows, name.into())],
    )?;
    let spec = TensorSpec::one(
        name.into(),
        name.into(),
        WeightDtype::Bf16,
        vec![rows, table.row_width],
    );
    Ok(Some((spec, table)))
}

pub(crate) fn gguf_inventory(path: &Path, config: &ModelConfig) -> Result<Vec<TensorSpec>> {
    let mut inventory = Vec::new();
    for spec in weight_specs(config)? {
        inventory.extend_from_slice(Input::new(config, &spec).tensors());
    }
    if let Some((spec, _)) = ngram_table(path, config)? {
        inventory.push(spec);
    }
    Ok(inventory)
}

pub(crate) struct GgufWeights {
    checkpoint: Checkpoint,
    bindings: Vec<Binding>,
    ngrams: Option<(TensorView, Ngrams)>,
}

enum Binding {
    View {
        tensor: TensorView,
        offset: usize,
        len: usize,
    },
    Packed(MemOwn),
}

impl GgufWeights {
    pub(crate) fn open(
        path: &Path,
        config: &ModelConfig,
        full: &ModelConfig,
        specs: &[TensorSpec],
        runtime: &Runtime,
    ) -> Result<(Self, usize)> {
        let inputs = specs
            .iter()
            .map(|spec| Input::new(config, spec))
            .collect::<Vec<_>>();
        // The indexer matrices are uploaded after packing. The n-gram table
        // stays pageable and is read on demand by the CPU.
        let resident = inputs
            .iter()
            .filter_map(|input| match input {
                Input::View { tensor, .. } => Some(tensor.clone()),
                Input::Concat(_) => None,
            })
            .collect::<Vec<_>>();
        let inventory = gguf_inventory(path, full)?;
        let checkpoint =
            Checkpoint::open_selected(path, full, &inventory, &resident, runtime.dialect())?;
        let ngrams = ngram_table(path, config)?
            .map(|(spec, table)| Ok::<_, anyhow::Error>((checkpoint.tensor_view(&spec)?, table)))
            .transpose()?;

        let mut bytes = 0;
        let mut counted = std::collections::HashSet::new();
        let mut bindings = Vec::with_capacity(specs.len());
        for (spec, input) in specs.iter().zip(inputs) {
            let binding = match input {
                Input::View { tensor, row_offset } => {
                    let view = checkpoint.tensor_view(&tensor)?;
                    ensure!(
                        row_offset <= tensor.shape[0]
                            && spec.shape[0] <= tensor.shape[0] - row_offset,
                        "Qwen4 GGUF projection {} is out of bounds",
                        spec.name
                    );
                    let row_bytes = view.byte_len / tensor.shape[0];
                    let offset = row_offset * row_bytes;
                    let len = spec.shape[0] * row_bytes;
                    if counted.insert(tensor.gguf_name) {
                        bytes += view.byte_len;
                    }
                    Binding::View {
                        tensor: view,
                        offset,
                        len,
                    }
                }
                Input::Concat(tensors) => {
                    let mut values = Vec::with_capacity(spec.element_count());
                    for tensor in tensors {
                        let view = checkpoint.tensor_view(&tensor)?;
                        values.extend(
                            checkpoint
                                .raw_bytes(&view)?
                                .chunks_exact(2)
                                .map(|b| u16::from_le_bytes([b[0], b[1]])),
                        );
                    }
                    bytes += values.len() * 2;
                    Binding::Packed(runtime.mem_u16(&values)?)
                }
            };
            bindings.push(binding);
        }
        eprintln!(
            "loaded {} Qwen4 GGUF shard(s), {:.2} GiB in GPU-visible text weights",
            checkpoint.file_count(),
            bytes as f64 / (1_u64 << 30) as f64
        );
        Ok((
            Self {
                checkpoint,
                bindings,
                ngrams,
            },
            bytes,
        ))
    }

    pub(crate) fn len(&self) -> usize {
        self.bindings.len()
    }

    pub(crate) fn gpu_ref(&self, index: usize) -> Result<MemRef<'_>> {
        match &self.bindings[index] {
            Binding::Packed(memory) => Ok(memory.as_ref()),
            Binding::View {
                tensor,
                offset,
                len,
            } => {
                let memory = self.checkpoint.gpu_ref(tensor)?;
                if *len == tensor.byte_len {
                    return Ok(memory);
                }
                // SAFETY: the checkpoint owns this validated subrange for self's lifetime.
                Ok(unsafe {
                    MemRef::from_raw_parts(
                        memory.as_ptr().cast::<u8>().wrapping_add(*offset).cast(),
                        *len as u64,
                        memory.dialect(),
                        self,
                    )
                })
            }
        }
    }

    pub(crate) fn ngram_elements(&self) -> usize {
        self.ngrams
            .as_ref()
            .map_or(0, |(_, table)| table.elements())
    }

    pub(crate) fn ngram_rows(&self, tokens: &[u64], history: &mut [u64; 2]) -> Result<Vec<u16>> {
        let Some((view, table)) = &self.ngrams else {
            return Ok(Vec::new());
        };
        let bytes = self.checkpoint.raw_bytes(view)?;
        table.gather(tokens, history, |_| Ok(bytes))
    }
}
