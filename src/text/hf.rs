//! Qwen text checkpoints stored as Hugging Face safetensors.
//!
//! The program reads the GGUF layout. Hugging Face stores Qwen3.5 norms
//! without their +1, `A_log` instead of `-exp(A_log)`, and linear-attention
//! value heads grouped by key instead of tiled by replica. Setup calls apply
//! those transforms, and casts to the types the GGUF layout stores, once on
//! the device, one tensor per call so only that tensor's stored copy is
//! resident beside the results; every other tensor is passed as stored.
use std::{
    collections::{BTreeMap, btree_map::Entry},
    path::Path,
};

use anyhow::{Context, anyhow};
use safetensors::Dtype;

use crate::{
    harness::{Arg, Call, Error, Result, Tensor, Tensors},
    hfhub::{SafetensorsIndex, read_json},
    qwen::{call, header, nested_product, pack, unpack},
    spec::{ModelArchitecture, ModelConfig, WeightDtype, weight_specs},
};

const REF: &str = "((cap.ref mem) val)";
const OWN: &str = "((cap.own mem) val)";
const U64: &str = "(u64 val)";

/// The shard holding each tensor of the checkpoint at `path`: its
/// `model.safetensors.index.json`, or its one `model.safetensors`.
pub fn shards(path: &Path) -> anyhow::Result<BTreeMap<String, String>> {
    let file = path
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| format!("checkpoint path {} has no file name", path.display()))?;
    if file.ends_with(".index.json") {
        let index: SafetensorsIndex = read_json(path)?;
        index.shards()?; // Validate the shard names.
        return Ok(index.weight_map);
    }
    let reader = std::fs::File::open(path).with_context(|| format!("opening {file}"))?;
    let len = reader.metadata()?.len();
    let (_, metadata) = crate::weights::read_safetensors_header(reader, len)?;
    Ok(metadata
        .tensors()
        .into_keys()
        .map(|name| (name, file.to_owned()))
        .collect())
}

/// The setup entries' source, their calls, and the argument each weight of
/// `weight_specs` passes.
pub(super) struct Setup {
    pub source: String,
    pub calls: Vec<Call>,
    pub weights: Vec<Arg>,
}

/// The arithmetic a weight needs on top of its cast.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Value {
    Copy,
    AddOne,
    NegativeExp,
}

/// Value heads are grouped by key in Hugging Face checkpoints and tiled by
/// replica in the GGUF layout. Each run of `row` elements keeps its first
/// `prefix` elements and reorders the `block`-element heads after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    row: usize,
    prefix: usize,
    block: usize,
    keys: usize,
    replicas: usize,
}

impl Layout {
    fn identity(count: usize) -> Self {
        Self {
            row: count,
            prefix: 0,
            block: 1,
            keys: 1,
            replicas: 1,
        }
    }

    /// The order of `name`'s value heads, if it has value heads to reorder.
    /// `shape` is its stored shape.
    fn for_tensor(config: &ModelConfig, name: &str, shape: &[usize]) -> Option<Self> {
        let (_, tensor) = name.split_once(".linear_attn.")?;
        let keys = config.linear_group_count?;
        let values = config.linear_time_step_rank?;
        if keys == values {
            return None;
        }
        let count: usize = shape.iter().product();
        let columns = count / shape.first()?;
        let head = config.linear_value_head_size()?;
        let (row, prefix, block) = match tensor {
            "in_proj_qkv.weight" | "conv1d.weight" => (
                count,
                2 * config.linear_key_size()? * columns,
                head * columns,
            ),
            "in_proj_z.weight" => (count, 0, head * columns),
            "in_proj_a.weight" | "in_proj_b.weight" | "A_log" | "dt_bias" => (count, 0, columns),
            "out_proj.weight" => (columns, 0, head),
            _ => return None,
        };
        Some(Self {
            row,
            prefix,
            block,
            keys,
            replicas: values / keys,
        })
    }
}

fn value(config: &ModelConfig, name: &str) -> Value {
    if !config.is_qwen35() {
        Value::Copy
    } else if name.ends_with(".linear_attn.A_log") {
        Value::NegativeExp
    } else if name.ends_with("norm.weight") && !name.ends_with("linear_attn.norm.weight") {
        Value::AddOne
    } else {
        Value::Copy
    }
}

fn storage(dtype: Dtype) -> Option<&'static str> {
    match dtype {
        Dtype::BF16 => Some("bf16"),
        Dtype::F32 => Some("f32"),
        _ => None,
    }
}

/// The entry for one element loop: read the source element the layout
/// names, apply `value` in F32 where it is not a plain copy, and write the
/// stored type. It takes the tensor, the [`Layout`] fields and the count.
fn kernel(entry: &str, value: Value, input: &str, output: &str) -> String {
    // Only entries are compiled as roots; the loop's own programs are library.
    let family = format!("stdlib.{entry}");
    let read = if input == "f32" {
        "[.value]"
    } else {
        "[.value] bf16.to-f32"
    };
    let mut expression = match value {
        Value::Copy if input == output => "[.value]".to_owned(),
        Value::Copy => read.to_owned(),
        Value::AddOne => format!(
            "{{({read}) (const.u32.0x3F800000 u32.bitcast-f32)}} stdlib.models.memory.f32.add"
        ),
        Value::NegativeExp => {
            format!("({read}) stdlib.models.math.exp stdlib.models.memory.f32.negate")
        }
    };
    if output == "bf16" && !(value == Value::Copy && input == output) {
        expression.push_str(" f32.to-bf16");
    }
    let args = [
        ("memory", REF),
        ("row", U64),
        ("prefix", U64),
        ("block", U64),
        ("keys", U64),
        ("replicas", U64),
    ];
    let names: Vec<_> = args.iter().map(|(name, _)| name.to_string()).collect();
    let types: Vec<_> = args.iter().map(|(_, ty)| ty.to_string()).collect();
    let mut index = String::new();
    unpack(&mut index, "input", &names);
    index.push_str(include_str!("../catena/qwen_weight_index.hex"));
    let mut s = include_str!("../catena/weight_cast.hex")
        .replace("{{FAMILY}}", &family)
        .replace("{{ARG}}", &nested_product(&types))
        .replace("{{INDEX}}", &index)
        .replace("{{VALUE}}", &expression)
        .replace("{{INPUT}}", input)
        .replace("{{OUTPUT}}", output);
    let mut inputs = args.to_vec();
    inputs.push(("count", U64));
    header(&mut s, entry, &inputs, OWN);
    pack(&mut s, &names, "view");
    call(
        &mut s,
        &["view", "count", "count"],
        &format!("{family}.run"),
        "out",
    );
    s.push_str("  [.out]\n ))\n");
    s
}

/// Plan the setup of the Qwen checkpoint whose tensors `shards` places.
/// Mixture-of-experts and quantized checkpoints are refused.
pub(super) fn setup(
    config: &ModelConfig,
    shards: &BTreeMap<String, String>,
    tensors: &impl Tensors,
) -> Result<Setup> {
    if matches!(
        config.architecture,
        ModelArchitecture::Qwen35Moe | ModelArchitecture::Qwen4Moe
    ) {
        return Err(Error::Unsupported("Qwen MoE safetensors"));
    }
    if shards.keys().any(|name| name.ends_with(".weight_packed")) {
        return Err(Error::Unsupported("NVFP4 safetensors"));
    }
    plan(config, shards, tensors)
}

fn plan(
    config: &ModelConfig,
    shards: &BTreeMap<String, String>,
    tensors: &impl Tensors,
) -> Result<Setup> {
    // Some exported checkpoints repeat the language_model wrapper.
    let mut prefix = "model.".to_owned();
    while !shards.contains_key(&format!("{prefix}embed_tokens.weight")) {
        let nested = format!("{prefix}language_model.");
        if !shards.keys().any(|name| name.starts_with(&nested)) {
            return Err(anyhow!("checkpoint has no {prefix}embed_tokens.weight").into());
        }
        prefix = nested;
    }
    let mut kernels = BTreeMap::new();
    let mut calls = Vec::new();
    // A tied output head passes the embedding's argument again.
    let mut prepared = BTreeMap::<String, Arg>::new();
    let mut weights = Vec::new();
    for spec in weight_specs(config)? {
        let name = if spec.name == "lm_head.weight" && config.output_weight_tied {
            "model.embed_tokens.weight"
        } else {
            &spec.name
        };
        let name = match name.strip_prefix("model.") {
            Some(rest) => format!("{prefix}{rest}"),
            None => name.to_owned(),
        };
        let vacant = match prepared.entry(name.clone()) {
            Entry::Occupied(entry) => {
                weights.push(entry.get().clone());
                continue;
            }
            Entry::Vacant(entry) => entry,
        };
        let file = shards
            .get(&name)
            .with_context(|| format!("checkpoint has no tensor {name}"))?;
        let stored = tensors.stored(file, &name)?;
        let mut shape = spec.shape.clone();
        // Hugging Face keeps the convolution's channel axis.
        if spec.name.ends_with(".linear_attn.conv1d.weight") && stored.shape.len() == 3 {
            shape.insert(1, 1);
        }
        let dtype = tensors.tensor(file, &name, &shape)?;
        if dtype == Dtype::F8_E4M3 {
            return Err(Error::Unsupported("FP8 safetensors"));
        }
        let input =
            storage(dtype).with_context(|| format!("{name} is {dtype:?}, expected BF16 or F32"))?;
        let output = match spec.dtype {
            WeightDtype::Bf16 => "bf16",
            WeightDtype::F32 => "f32",
            WeightDtype::F16 => {
                return Err(anyhow!("{name}: the text layout has no F16 weights").into());
            }
        };
        let value = value(config, &spec.name);
        let layout = Layout::for_tensor(config, &spec.name, &shape);
        let tensor = Tensor {
            file: file.clone(),
            name,
        };
        // Device reads of BF16 pairs need 4-byte aligned ranges.
        let arg = if value == Value::Copy
            && layout.is_none()
            && input == output
            && stored.offset.is_multiple_of(4)
        {
            Arg::Tensor(tensor)
        } else {
            let count = spec.element_count();
            let Layout {
                row,
                prefix,
                block,
                keys,
                replicas,
            } = layout.unwrap_or(Layout::identity(count));
            let entry = format!(
                "qwen.weights.{}-{input}-{output}",
                match value {
                    Value::Copy => "copy",
                    Value::AddOne => "add-one",
                    Value::NegativeExp => "negative-exp",
                }
            );
            kernels
                .entry(entry.clone())
                .or_insert_with(|| kernel(&entry, value, input, output));
            let slot = format!("weight-{}", calls.len());
            calls.push(Call {
                entry,
                args: [Arg::Tensor(tensor)]
                    .into_iter()
                    .chain([row, prefix, block, keys, replicas, count].map(|n| Arg::U64(n as u64)))
                    .collect(),
                bind: vec![Some(slot.clone())],
            });
            Arg::Slot(slot)
        };
        vacant.insert(arg.clone());
        weights.push(arg);
    }
    Ok(Setup {
        source: kernels.into_values().collect(),
        calls,
        weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catena::{compile_sources, runtime_sources},
        harness::Stored,
    };
    use catena_lang::runtime::GpuDialect;

    /// The element of the stored tensor that result element `element` reads,
    /// as `qwen_weight_index.hex` computes it.
    fn source(layout: Layout, element: usize) -> usize {
        let x = element % layout.row;
        if x < layout.prefix {
            return element;
        }
        let (head, offset) = (
            (x - layout.prefix) / layout.block,
            (x - layout.prefix) % layout.block,
        );
        let (replica, key) = (head / layout.keys, head % layout.keys);
        element - x + layout.prefix + (key * layout.replicas + replica) * layout.block + offset
    }
    fn reorder(layout: Layout, count: usize) -> Vec<usize> {
        (0..count).map(|e| source(layout, e)).collect()
    }

    fn qwen35() -> ModelConfig {
        let mut config = ModelConfig::qwen35_0_8b();
        config.linear_group_count = Some(2);
        config.linear_time_step_rank = Some(4);
        config.linear_state_size = Some(1);
        config.linear_inner_size = Some(8);
        config
    }

    #[test]
    fn reorders_only_the_value_heads() {
        let config = qwen35();
        let layout = |tensor: &str, shape: &[usize]| {
            Layout::for_tensor(
                &config,
                &format!("model.layers.0.linear_attn.{tensor}"),
                shape,
            )
            .unwrap()
        };
        for (tensor, shape) in [
            ("in_proj_qkv.weight", &[12, 1][..]),
            ("conv1d.weight", &[12, 1, 1]),
        ] {
            assert_eq!(
                reorder(layout(tensor, shape), 12),
                [0, 1, 2, 3, 4, 5, 8, 9, 6, 7, 10, 11]
            );
        }
        assert_eq!(
            reorder(layout("out_proj.weight", &[2, 8]), 16),
            [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
        );
        assert_eq!(reorder(layout("A_log", &[4]), 4), [0, 2, 1, 3]);
        assert_eq!(reorder(Layout::identity(5), 5), [0, 1, 2, 3, 4]);
        let name = "model.layers.0.linear_attn.norm.weight";
        assert!(Layout::for_tensor(&config, name, &[1]).is_none());
        assert!(value(&config, name) == Value::Copy);
        assert!(value(&config, "model.layers.0.input_layernorm.weight") == Value::AddOne);
        assert!(value(&config, "model.layers.0.linear_attn.A_log") == Value::NegativeExp);
    }

    /// Every tensor a config reads, under the nested language-model prefix,
    /// split over two shards.
    struct Checkpoint(BTreeMap<String, (Dtype, Vec<usize>, u64)>);
    impl Tensors for Checkpoint {
        fn tensor(&self, _: &str, name: &str, shape: &[usize]) -> anyhow::Result<Dtype> {
            let (dtype, stored, _) = &self.0[name];
            assert_eq!(stored, shape, "{name}");
            Ok(*dtype)
        }
        fn stored(&self, _: &str, name: &str) -> anyhow::Result<Stored> {
            let (dtype, shape, offset) = self.0[name].clone();
            Ok(Stored {
                dtype,
                shape,
                offset,
            })
        }
    }
    fn checkpoint(config: &ModelConfig) -> (BTreeMap<String, String>, Checkpoint) {
        let mut shards = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        for (i, spec) in weight_specs(config).unwrap().into_iter().enumerate() {
            if spec.name == "lm_head.weight" && config.output_weight_tied {
                continue;
            }
            let name = spec.name.replacen("model.", "model.language_model.", 1);
            let dtype = match spec.dtype {
                WeightDtype::F32 if !spec.name.ends_with("layernorm.weight") => Dtype::F32,
                _ => Dtype::BF16,
            };
            let mut shape = spec.shape.clone();
            if spec.name.ends_with("conv1d.weight") {
                shape.insert(1, 1);
            }
            shards.insert(name.clone(), format!("model-0000{}.safetensors", i % 2));
            // One BF16 range starts at an odd halfword.
            let offset = if spec.name.ends_with("layers.3.self_attn.k_proj.weight") {
                2
            } else {
                4 * i as u64
            };
            tensors.insert(name, (dtype, shape, offset));
        }
        (shards, Checkpoint(tensors))
    }

    #[test]
    fn setup_prepares_only_what_the_layout_changes_and_compiles() -> anyhow::Result<()> {
        let mut config = qwen35();
        config.num_layers = 4;
        let (shards, tensors) = checkpoint(&config);
        let setup = plan(&config, &shards, &tensors)?;
        let specs = weight_specs(&config)?;
        assert_eq!(setup.weights.len(), specs.len());
        // One call per prepared weight, each binding the slot it passes.
        let slots: Vec<_> = setup
            .weights
            .iter()
            .filter_map(|arg| match arg {
                Arg::Slot(slot) => Some(slot.clone()),
                _ => None,
            })
            .collect();
        let bound: Vec<_> = setup
            .calls
            .iter()
            .flat_map(|call| call.bind.iter().flatten().cloned())
            .collect();
        assert!(slots.iter().all(|slot| bound.contains(slot)));
        assert_eq!(bound.len(), setup.calls.len());
        let arg = |name: &str| &setup.weights[specs.iter().position(|s| s.name == name).unwrap()];
        // The tied head passes the embedding again.
        assert_eq!(arg("lm_head.weight"), arg("model.embed_tokens.weight"));
        for (name, prepared) in [
            ("model.layers.0.linear_attn.A_log", true),
            ("model.layers.0.linear_attn.in_proj_z.weight", true),
            ("model.layers.0.linear_attn.norm.weight", false),
            ("model.layers.3.self_attn.k_proj.weight", true),
            ("model.layers.0.input_layernorm.weight", true),
            ("model.layers.3.self_attn.q_proj.weight", false),
        ] {
            assert_eq!(matches!(arg(name), Arg::Slot(_)), prepared, "{name}");
        }
        let source = [
            include_str!("../catena/memory.hex"),
            include_str!("../catena/numeric.hex"),
            &setup.source,
        ]
        .join("\n");
        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            compile_sources(runtime_sources(&source), dialect)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires GPU"]
    fn kernels_match_reference() -> anyhow::Result<()> {
        use catena_lang::runtime::{Runtime, Value as RuntimeValue};
        let dialect = crate::model::configured_gpu_dialect()?;
        let mut source = [
            include_str!("../catena/memory.hex"),
            include_str!("../catena/numeric.hex"),
        ]
        .join("\n");
        source.push_str(&kernel("exp", Value::NegativeExp, "f32", "f32"));
        source.push_str(&kernel("one", Value::AddOne, "bf16", "f32"));
        source.push_str(&kernel("copy", Value::Copy, "bf16", "bf16"));
        let mut runtime = Runtime::new(dialect)?;
        let artifact = runtime.load(compile_sources(runtime_sources(&source), dialect)?)?;
        let run = |entry: &str, input: &catena_lang::runtime::MemOwn, layout: [u64; 6]| {
            let mut args = vec![input.as_ref().into()];
            args.extend(layout.map(RuntimeValue::U64));
            match <[_; 1]>::try_from(artifact.exec_values(entry, args)?) {
                Ok([RuntimeValue::MemOwn(out)]) => Ok(out),
                _ => anyhow::bail!("missing {entry} result"),
            }
        };
        // A_log's four heads in two keys, then an identity, then out_proj's columns.
        let a_log = [0.0_f32, 1.0, 2.0, 3.0];
        let out = run("exp", &runtime.mem_f32(&a_log)?, [4, 0, 1, 2, 2, 4])?.try_to_f32_vec()?;
        for (out, i) in out.iter().zip([0, 2, 1, 3]) {
            let expected = -a_log[i].exp();
            assert!(
                (out - expected).abs() <= expected.abs() * 1e-6,
                "{out} {expected}"
            );
        }
        let norm = crate::weights::bf16(&[0.5, -1.0, 2.0]);
        let out = run("one", &runtime.mem_u16(&norm)?, [3, 0, 1, 1, 1, 3])?.try_to_f32_vec()?;
        assert_eq!(out, [1.5, 0.0, 3.0]);
        let columns: Vec<u16> = (0..16).collect();
        let out = run("copy", &runtime.mem_u16(&columns)?, [8, 0, 2, 2, 2, 16])?;
        let out = out.try_to_u16_vec()?;
        assert_eq!(out, [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU and Hugging Face models"]
    fn safetensors_match_bf16_gguf() -> anyhow::Result<()> {
        use crate::{catena::InferenceOptions, hfhub::HubCheckpoint, model::Model};

        fn trajectory(model: &Model, tokens: &[u64]) -> anyhow::Result<Vec<(usize, Vec<f32>)>> {
            let mut session = model.session(tokens.len() + 3)?;
            let mut logits = session.prefill_logits(tokens)?;
            let mut steps = Vec::new();
            for step in 0..4 {
                let next = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .context("missing logits")?
                    .0;
                steps.push((next, std::mem::take(&mut logits)));
                if step < 3 {
                    logits = session.decode_logits(next as u64)?;
                }
            }
            Ok(steps)
        }

        for repo in ["unsloth/Qwen3-0.6B", "unsloth/Qwen3.5-0.8B"] {
            let checkpoint = crate::hfhub::download_model(repo)?;
            assert!(matches!(checkpoint, HubCheckpoint::Safetensors { .. }));
            let tokens = checkpoint.tokenizer()?.encode("The capital of France is")?;
            let options = InferenceOptions::default().with_wmma_prefill(true);
            let actual = trajectory(
                &Model::load_checkpoint_with_options(&checkpoint, options)?,
                &tokens,
            )?;
            let gguf = crate::hfhub::download_gguf(&format!("{repo}-GGUF:BF16"))?;
            let expected = trajectory(
                &Model::load_gguf_with_options(gguf.primary, options)?,
                &tokens,
            )?;
            for (step, ((token, actual), (gguf_token, expected))) in
                actual.into_iter().zip(expected).enumerate()
            {
                assert_eq!(token, gguf_token, "{repo} greedy token at step {step}");
                assert_eq!(actual.len(), expected.len());
                let max_delta = actual
                    .into_iter()
                    .zip(expected)
                    .map(|(a, b)| if a == b { 0.0 } else { (a - b).abs() })
                    .fold(0.0_f32, |max, delta| {
                        if delta.is_finite() {
                            max.max(delta)
                        } else {
                            f32::INFINITY
                        }
                    });
                eprintln!("{repo} step {step}: greedy token {token}, max logit delta {max_delta}");
                assert!(max_delta <= 0.0625, "{repo} logits at step {step}");
            }
        }
        Ok(())
    }

    #[test]
    fn refuses_moe_and_quantized_checkpoints() {
        let config = ModelConfig::qwen36_35b_a3b();
        let (shards, tensors) = checkpoint(&qwen35());
        assert!(matches!(
            setup(&config, &shards, &tensors),
            Err(Error::Unsupported("Qwen MoE safetensors"))
        ));
        let config = qwen35();
        let (mut shards, mut tensors) = checkpoint(&config);
        let (name, file) = shards.pop_first().unwrap();
        shards.insert(format!("{name}_packed"), file);
        shards.insert(name, String::new());
        assert!(matches!(
            setup(&config, &shards, &tensors),
            Err(Error::Unsupported("NVFP4 safetensors"))
        ));
        shards.retain(|name, _| !name.ends_with("_packed"));
        tensors.0.values_mut().next().unwrap().0 = Dtype::F8_E4M3;
        assert!(matches!(
            setup(&config, &shards, &tensors),
            Err(Error::Unsupported("FP8 safetensors"))
        ));
    }
}
