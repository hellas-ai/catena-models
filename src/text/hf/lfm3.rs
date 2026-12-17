//! LFM3 text checkpoints stored as Hugging Face safetensors.
//!
//! The program reads the GGUF layout, whose tensors LFM3 checkpoints store
//! under their own names, cast where the layout's type differs. The GGUF
//! RoPE mask is not stored; setup makes it from config.json. Quantized
//! matrices are dequantized to BF16. FP8 prefill also passes each FP8
//! projection's bytes and scales after the weights, and NVFP4 prefill passes
//! the feed-forward matrices as NVFP4 row records instead.
use std::collections::BTreeMap;

use anyhow::{Context, anyhow};

use super::{Layout, Matrices, Planner, Safetensors, Setup, Value, hex, storage};
use crate::{
    catena::PrefillDtype,
    harness::{Arg, Result, Tensor, Tensors},
    lfm3::native::{fp8_projection, nvfp4_projection},
    lfm3_checkpoint::text_tensor_name,
    spec::{ModelConfig, WeightDtype, weight_specs},
};

pub(super) fn plan(
    config: &ModelConfig,
    checkpoint: &Safetensors,
    tensors: &impl Tensors,
    prefill: PrefillDtype,
) -> Result<Setup> {
    // Vision-language checkpoints nest the text model.
    let prefix = if checkpoint.shards.contains_key("model.embed_tokens.weight") {
        "model"
    } else {
        "model.language_model"
    };
    let mut setup = Planner {
        tensors,
        checkpoint,
        kernels: BTreeMap::new(),
        calls: Vec::new(),
    };
    let mut weights = Vec::new();
    let mut prefill_operands = Vec::new();
    // A tied output head passes the embedding's argument again.
    let mut made = BTreeMap::new();
    for spec in weight_specs(config)? {
        let count = spec.element_count();
        let identity = Layout::identity(count);
        let Some(name) = text_tensor_name(&spec.gguf_name, prefix)? else {
            let pairs = checkpoint
                .rotary_pairs
                .context("an LFM3 checkpoint has its rotary pairs")?;
            weights.push(rope_mask(&mut setup, pairs, count));
            continue;
        };
        if let Some(arg) = made.get(&name) {
            weights.push(Arg::clone(arg));
            continue;
        }
        let key = name.clone();
        let mut shape = spec.shape.clone();
        // Hugging Face keeps the convolution's channel axis.
        if name.ends_with(".conv.conv.weight") {
            shape.insert(1, 1);
        }
        let output = match spec.dtype {
            WeightDtype::Bf16 => "bf16",
            WeightDtype::F32 => "f32",
            WeightDtype::F16 => {
                return Err(anyhow!("{name}: the text layout has no F16 weights").into());
            }
        };
        let records = prefill == PrefillDtype::Nvfp4 && nvfp4_projection(&spec);
        let operands = prefill == PrefillDtype::Fp8 && fp8_projection(&spec);
        let arg = if let Some(matrix) = setup.nvfp4_matrix(&name, &shape)? {
            if output != "bf16" {
                return Err(anyhow!("{name}: NVFP4 is supported for BF16 matrices").into());
            }
            if operands {
                return Err(anyhow!("{name}: FP8 prefill needs FP8 weights").into());
            }
            if records {
                setup.records(vec![matrix], &shape)?
            } else {
                setup.nvfp4(matrix, identity, count)
            }
        } else {
            if records {
                return Err(anyhow!("{name}: NVFP4 prefill needs NVFP4 weights").into());
            }
            let file = setup.file(&name)?.to_owned();
            let input = storage(&name, tensors.tensor(&file, &name, &shape)?)?;
            let aligned = tensors.stored(&file, &name)?.offset.is_multiple_of(4);
            let tensor = Tensor { file, name };
            let arg = if input == "fp8" {
                if output != "bf16" {
                    return Err(
                        anyhow!("{}: FP8 is supported for BF16 matrices", tensor.name).into(),
                    );
                }
                setup.fp8(tensor.clone(), &shape, identity, count)?
            } else if input == output && aligned {
                Arg::Tensor(tensor.clone())
            } else {
                setup.transform(tensor.clone(), Value::Copy, input, output, identity, count)
            };
            if operands {
                if input != "fp8" {
                    return Err(anyhow!("{}: FP8 prefill needs FP8 weights", tensor.name).into());
                }
                let matrices = Matrices::views(&setup, tensor, input, &shape, 1, None)?;
                prefill_operands.extend(setup.prefill(matrices)?);
            }
            arg
        };
        made.insert(key, arg.clone());
        weights.push(arg);
    }
    weights.extend(prefill_operands);
    let Planner { kernels, calls, .. } = setup;
    Ok(Setup {
        source: kernels.into_values().collect(),
        calls,
        weights,
    })
}

/// The RoPE mask of `count` channel pairs, the first `pairs` rotated.
fn rope_mask<T: Tensors>(setup: &mut Planner<'_, T>, pairs: usize, count: usize) -> Arg {
    let entry = "lfm3.weights.rope-mask".to_owned();
    setup
        .kernels
        .entry(entry.clone())
        .or_insert_with(|| hex::rope_mask_kernel(&entry));
    setup.call(entry, vec![Arg::U64(pairs as u64), Arg::U64(count as u64)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catena::{compile_sources, runtime_sources},
        qwen_checkpoint::Quantization,
        text::hf::tests::{Checkpoint, compare_with_gguf},
    };
    use catena_lang::runtime::GpuDialect;
    use safetensors::Dtype;

    /// A small LFM3: a convolution, a full and a sliding attention layer,
    /// rotating half of each head's channel pairs.
    fn config() -> (ModelConfig, serde_json::Value) {
        let root = serde_json::json!({
            "model_type": "lfm3", "vocab_size": 1024, "hidden_size": 256,
            "intermediate_size": 512, "num_hidden_layers": 3,
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128,
            "norm_eps": 1e-5, "use_sandwich_norm": true, "tie_word_embeddings": true,
            "conv_L_cache": 3, "conv_bias": false, "sliding_window": 64,
            "max_position_embeddings": 4096, "eos_token_id": 7,
            "layer_types": ["conv", "full_attention", "sliding_attention"],
            "rope_parameters": {
                "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_theta": 10000.0}
            }
        });
        let config = crate::lfm3_checkpoint::parse_config(&root, "test").unwrap();
        (config, root)
    }

    /// `config`'s checkpoint with BF16 tensors, and its matrices stored as
    /// `quantization` declares.
    fn checkpoint(
        config: &ModelConfig,
        root: &serde_json::Value,
        quantization: Option<Quantization>,
    ) -> (Safetensors, Checkpoint) {
        let mut shards = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut add = |name: String, dtype, shape| {
            shards.insert(name.clone(), "model.safetensors".to_owned());
            tensors.insert(name, (dtype, shape, 0));
        };
        for spec in weight_specs(config).unwrap() {
            let Some(name) = text_tensor_name(&spec.gguf_name, "model").unwrap() else {
                continue;
            };
            let mut shape = spec.shape.clone();
            if name.ends_with(".conv.conv.weight") {
                shape.insert(1, 1);
            }
            let &[rows, columns] = &shape[..] else {
                add(name, Dtype::BF16, shape);
                continue;
            };
            let matrix = name.contains(".layers.") && spec.dtype == WeightDtype::Bf16;
            match quantization {
                Some(Quantization::CompressedTensors(Some(block))) if matrix => {
                    let scales = vec![rows.div_ceil(block[0]), columns.div_ceil(block[1])];
                    add(format!("{name}_scale"), Dtype::F32, scales);
                    add(name, Dtype::F8_E4M3, shape);
                }
                Some(Quantization::ModelOpt) if matrix => {
                    add(
                        format!("{name}_scale"),
                        Dtype::F8_E4M3,
                        vec![rows, columns / 16],
                    );
                    add(format!("{name}_scale_2"), Dtype::F32, vec![]);
                    add(name, Dtype::U8, vec![rows, columns / 2]);
                }
                _ => add(name, Dtype::BF16, shape),
            }
        }
        let pairs = crate::lfm3_checkpoint::rotary_pairs(root, config.head_dim).unwrap();
        let checkpoint = Safetensors {
            shards,
            quantization,
            rotary_pairs: Some(pairs),
        };
        (checkpoint, Checkpoint(tensors))
    }

    /// The call that binds weight `gguf_name`'s slot.
    fn call<'a>(
        setup: &'a Setup,
        config: &ModelConfig,
        gguf_name: &str,
    ) -> &'a crate::harness::Call {
        let specs = weight_specs(config).unwrap();
        let index = specs.iter().position(|s| s.gguf_name == gguf_name).unwrap();
        let Arg::Slot(slot) = &setup.weights[index] else {
            panic!("{gguf_name} is not prepared");
        };
        setup
            .calls
            .iter()
            .find(|c| c.bind == [Some(slot.clone())])
            .unwrap()
    }

    fn compile(setup: &Setup) -> anyhow::Result<()> {
        let mut source = [
            include_str!("../../catena/memory.hex"),
            include_str!("../../catena/numeric.hex"),
        ]
        .join("\n");
        crate::qwen::fused::append_hex(&mut source, include_str!("../../catena/qwen3_fp8.hex"));
        source.push_str(&setup.source);
        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            compile_sources(runtime_sources(&source), dialect)?;
        }
        Ok(())
    }

    #[test]
    fn passes_stored_tensors_and_makes_the_rope_mask() -> anyhow::Result<()> {
        let (config, root) = config();
        let (checkpoint, tensors) = checkpoint(&config, &root, None);
        let setup = setup_for(&config, &checkpoint, &tensors, PrefillDtype::Bf16)?;
        let specs = weight_specs(&config)?;
        assert_eq!(setup.weights.len(), specs.len());
        let mask = call(&setup, &config, "rope_freqs.weight");
        assert_eq!(mask.entry, "lfm3.weights.rope-mask");
        assert_eq!(mask.args, [Arg::U64(32), Arg::U64(64)]);
        // Matrices pass as stored, norms are cast to F32, and the tied head
        // passes the embedding again.
        let arg =
            |name: &str| &setup.weights[specs.iter().position(|s| s.gguf_name == name).unwrap()];
        assert!(
            matches!(arg("blk.1.attn_q.weight"), Arg::Tensor(t) if t.name == "model.layers.1.self_attn.q_proj.weight")
        );
        assert_eq!(
            call(&setup, &config, "blk.0.attn_norm.weight").entry,
            "qwen.weights.copy-bf16-f32"
        );
        assert!(matches!(arg("blk.0.shortconv.conv.weight"), Arg::Slot(_)));
        assert_eq!(specs.last().unwrap().gguf_name, "token_embd.weight");
        assert_eq!(setup.weights.last(), Some(arg("token_embd.weight")));
        compile(&setup)?;
        // Low-precision prefill needs a low-precision checkpoint.
        for dtype in [PrefillDtype::Fp8, PrefillDtype::Nvfp4] {
            assert!(setup_for(&config, &checkpoint, &tensors, dtype).is_err());
        }
        Ok(())
    }

    #[test]
    fn dequantizes_fp8_and_passes_fp8_prefill_operands() -> anyhow::Result<()> {
        let (config, root) = config();
        let fp8 = Some(Quantization::CompressedTensors(Some([128, 128])));
        let (checkpoint, tensors) = checkpoint(&config, &root, fp8);
        let specs = weight_specs(&config)?;
        let projections = specs.iter().filter(|s| fp8_projection(s)).count();
        for (dtype, operands) in [(PrefillDtype::Bf16, 0), (PrefillDtype::Fp8, projections)] {
            let setup = setup_for(&config, &checkpoint, &tensors, dtype)?;
            assert_eq!(setup.weights.len(), specs.len() + 2 * operands);
            let q = call(&setup, &config, "blk.1.attn_q.weight");
            assert_eq!(q.entry, "qwen.weights.fp8");
            assert!(
                matches!(&q.args[1], Arg::Tensor(t) if t.name.ends_with("q_proj.weight_scale"))
            );
            compile(&setup)?;
        }
        Ok(())
    }

    #[test]
    fn dequantizes_modelopt_nvfp4_and_passes_feed_forward_records() -> anyhow::Result<()> {
        let (config, root) = config();
        let (checkpoint, tensors) = checkpoint(&config, &root, Some(Quantization::ModelOpt));
        let setup = setup_for(&config, &checkpoint, &tensors, PrefillDtype::Bf16)?;
        let gate = call(&setup, &config, "blk.2.ffn_gate.weight");
        assert_eq!(gate.entry, "qwen.weights.nvfp4");
        assert!(matches!(&gate.args[0], Arg::Tensor(t) if t.name.ends_with("w1.weight")));
        assert!(matches!(&gate.args[2], Arg::Tensor(t) if t.name.ends_with("w1.weight_scale_2")));
        // ModelOpt multiplies by the global scale.
        assert_eq!(gate.args[3], Arg::U64(0));
        compile(&setup)?;
        let setup = setup_for(&config, &checkpoint, &tensors, PrefillDtype::Nvfp4)?;
        assert_eq!(
            call(&setup, &config, "blk.2.ffn_gate.weight").entry,
            "qwen.weights.nvfp4-records-1"
        );
        assert_eq!(
            call(&setup, &config, "blk.2.attn_q.weight").entry,
            "qwen.weights.nvfp4"
        );
        compile(&setup)?;
        assert!(setup_for(&config, &checkpoint, &tensors, PrefillDtype::Fp8).is_err());
        Ok(())
    }

    fn setup_for(
        config: &ModelConfig,
        checkpoint: &Safetensors,
        tensors: &Checkpoint,
        prefill: PrefillDtype,
    ) -> Result<Setup> {
        super::super::setup(config, checkpoint, tensors, prefill)
    }

    #[test]
    #[ignore = "requires GPU"]
    fn rope_mask_matches_reference() -> anyhow::Result<()> {
        use catena_lang::runtime::{Runtime, Value as RuntimeValue};
        let dialect = crate::model::configured_gpu_dialect()?;
        let mut source = include_str!("../../catena/memory.hex").to_owned();
        source.push_str(&hex::rope_mask_kernel("mask"));
        let mut runtime = Runtime::new(dialect)?;
        let artifact = runtime.load(compile_sources(runtime_sources(&source), dialect)?)?;
        let args = vec![RuntimeValue::U64(3), RuntimeValue::U64(8)];
        let Ok([RuntimeValue::MemOwn(mask)]) =
            <[_; 1]>::try_from(artifact.exec_values("mask", args)?)
        else {
            anyhow::bail!("missing mask result");
        };
        let expected: Vec<f32> = (0..8).map(|i| if i < 3 { 1.0 } else { 1e30 }).collect();
        assert_eq!(mask.try_to_f32_vec()?, expected);
        Ok(())
    }

    /// The BF16 checkpoint must match the BF16 GGUF; the printed deltas of
    /// the FP8 and NVFP4 ones, with their prefill, are the parity record.
    #[test]
    #[ignore = "requires a GPU (CUDA for FP8 and NVFP4) and Hugging Face models"]
    fn safetensors_follow_bf16_gguf() -> anyhow::Result<()> {
        let gguf = "LiquidAI/LFM3-1.7B-GGUF:BF16";
        compare_with_gguf("LiquidAI/LFM3-1.7B", PrefillDtype::Bf16, gguf, 4, 0.0625)?;
        compare_with_gguf(
            "LiquidAI/LFM3-1.7B-FP8",
            PrefillDtype::Fp8,
            gguf,
            1,
            f32::INFINITY,
        )?;
        compare_with_gguf(
            "LiquidAI/LFM3-1.7B-NVFP4",
            PrefillDtype::Nvfp4,
            gguf,
            1,
            f32::INFINITY,
        )
    }
}
