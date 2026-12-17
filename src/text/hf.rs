//! Qwen text checkpoints stored as Hugging Face safetensors.
//!
//! The program reads the GGUF layout. Hugging Face stores Qwen3.5 norms
//! without their +1, `A_log` instead of `-exp(A_log)`, and linear-attention
//! value heads grouped by key instead of tiled by replica. Mixture-of-experts
//! checkpoints store one matrix per expert, or each expert's gate and up
//! rows fused, where the layout stacks each projection's experts. Setup calls
//! apply those transforms, and casts to the types the GGUF layout stores,
//! once on the device, one weight per call so only that weight's stored
//! tensors are resident beside the results; every other tensor is passed as
//! stored.
use std::{collections::BTreeMap, fmt::Write, path::Path};

use anyhow::{Context, anyhow};
use safetensors::Dtype;

use crate::{
    harness::{Arg, Call, Error, Result, Tensor, Tensors},
    hfhub::{SafetensorsIndex, read_json},
    qwen::{c, call, header, nested_product, pack, unpack},
    qwen_checkpoint::{Fp8Scales, fp8_scales},
    spec::{ModelConfig, WeightDtype, weight_specs},
};

const REF: &str = "((cap.ref mem) val)";
const OWN: &str = "((cap.own mem) val)";
const U64: &str = "(u64 val)";

/// What a Qwen safetensors checkpoint stores where: the shard holding each
/// tensor, and how its FP8 matrices are scaled.
pub struct Safetensors {
    shards: BTreeMap<String, String>,
    fp8: Option<Fp8Scales>,
}

impl Safetensors {
    /// Read the checkpoint at `path`, its `model.safetensors.index.json` or
    /// its one `model.safetensors`, beside the config.json `config` came from.
    pub fn read(path: &Path, config: &ModelConfig) -> anyhow::Result<Self> {
        let file = path
            .file_name()
            .and_then(|name| name.to_str())
            .with_context(|| format!("checkpoint path {} has no file name", path.display()))?;
        let root = read_json(path.with_file_name("config.json"))?;
        let fp8 = fp8_scales(&root, config.architecture)?;
        if file.ends_with(".index.json") {
            let index: SafetensorsIndex = read_json(path)?;
            index.shards()?; // Validate the shard names.
            return Ok(Self {
                shards: index.weight_map,
                fp8,
            });
        }
        let reader = std::fs::File::open(path).with_context(|| format!("opening {file}"))?;
        let len = reader.metadata()?.len();
        let (_, metadata) = crate::weights::read_safetensors_header(reader, len)?;
        let shards = metadata
            .tensors()
            .into_keys()
            .map(|name| (name, file.to_owned()))
            .collect();
        Ok(Self { shards, fp8 })
    }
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

/// Where each result element is read from. Results come in runs of `row`
/// elements; run `r` reads the stored run at `r * stride + offset`. Value
/// heads are grouped by key in Hugging Face checkpoints and tiled by replica
/// in the GGUF layout, so each run keeps its first `prefix` elements and
/// reorders the `block`-element heads after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    row: usize,
    prefix: usize,
    block: usize,
    keys: usize,
    replicas: usize,
    stride: usize,
    offset: usize,
}

impl Layout {
    fn identity(count: usize) -> Self {
        Self {
            row: count,
            prefix: 0,
            block: 1,
            keys: 1,
            replicas: 1,
            stride: count,
            offset: 0,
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
            stride: row,
            offset: 0,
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

fn storage(name: &str, dtype: Dtype) -> Result<&'static str> {
    match dtype {
        Dtype::BF16 => Ok("bf16"),
        Dtype::F32 => Ok("f32"),
        Dtype::F8_E4M3 => Ok("fp8"),
        _ => Err(anyhow!("{name} is {dtype:?}, expected BF16, F32 or FP8").into()),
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
        ("stride", U64),
        ("offset", U64),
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

/// Plan the setup of `checkpoint`. NVFP4 checkpoints are refused.
pub(super) fn setup(
    config: &ModelConfig,
    checkpoint: &Safetensors,
    tensors: &impl Tensors,
) -> Result<Setup> {
    if checkpoint
        .shards
        .keys()
        .any(|name| name.ends_with(".weight_packed"))
    {
        return Err(Error::Unsupported("NVFP4 safetensors"));
    }
    plan(config, checkpoint, tensors)
}

fn plan(config: &ModelConfig, checkpoint: &Safetensors, tensors: &impl Tensors) -> Result<Setup> {
    let shards = &checkpoint.shards;
    // Some exported checkpoints repeat the language_model wrapper.
    let mut prefix = "model.".to_owned();
    while !shards.contains_key(&format!("{prefix}embed_tokens.weight")) {
        let nested = format!("{prefix}language_model.");
        if !shards.keys().any(|name| name.starts_with(&nested)) {
            return Err(anyhow!("checkpoint has no {prefix}embed_tokens.weight").into());
        }
        prefix = nested;
    }
    let checkpoint_name = |name: &str| match name.strip_prefix("model.") {
        Some(rest) => format!("{prefix}{rest}"),
        None => name.to_owned(),
    };
    let mut setup = Planner {
        tensors,
        checkpoint,
        kernels: BTreeMap::new(),
        calls: Vec::new(),
    };
    let mut embedding = None;
    let mut weights = Vec::new();
    for spec in weight_specs(config)? {
        if spec.name == "lm_head.weight" && config.output_weight_tied {
            // A tied output head passes the embedding's argument again.
            weights.push(
                embedding
                    .clone()
                    .context("the embedding precedes the head")?,
            );
            continue;
        }
        let mut name = checkpoint_name(&spec.name);
        let mut shape = spec.shape.clone();
        let mut layout = None;
        if let Some((layer, projection)) = name.rsplit_once(".mlp.experts.") {
            let first = checkpoint_name(&spec.sources[0].name);
            if shards.contains_key(&first) {
                let sources = spec.sources.iter().map(|s| checkpoint_name(&s.name));
                weights.push(setup.pack(sources.collect(), &spec.sources[0].shape)?);
                continue;
            }
            // Fused checkpoints store each expert's gate and up halves together.
            let count = spec.element_count() / config.num_experts;
            match projection {
                "gate_proj.weight" | "up_proj.weight" => {
                    let half = usize::from(projection == "up_proj.weight");
                    layout = Some(Layout {
                        row: count,
                        stride: 2 * count,
                        offset: half * count,
                        ..Layout::identity(count)
                    });
                    shape[1] *= 2;
                    name = format!("{layer}.mlp.experts.gate_up_proj");
                }
                _ => name.truncate(name.len() - ".weight".len()),
            }
        }
        let file = shards
            .get(&name)
            .with_context(|| format!("checkpoint has no tensor {name}"))?;
        let stored = tensors.stored(file, &name)?;
        // Hugging Face keeps the convolution's channel axis.
        if spec.name.ends_with(".linear_attn.conv1d.weight") && stored.shape.len() == 3 {
            shape.insert(1, 1);
        }
        let dtype = tensors.tensor(file, &name, &shape)?;
        let input = storage(&name, dtype)?;
        let output = match spec.dtype {
            WeightDtype::Bf16 => "bf16",
            WeightDtype::F32 => "f32",
            WeightDtype::F16 => {
                return Err(anyhow!("{name}: the text layout has no F16 weights").into());
            }
        };
        let value = value(config, &spec.name);
        let layout = layout.or_else(|| Layout::for_tensor(config, &spec.name, &shape));
        let tensor = Tensor {
            file: file.clone(),
            name,
        };
        // Device reads of BF16 pairs need 4-byte aligned ranges.
        let arg = if input == "fp8" {
            if value != Value::Copy || output != "bf16" || layout.is_some_and(|l| l.stride != l.row)
            {
                return Err(anyhow!(
                    "{}: FP8 is supported for unfused BF16 matrices",
                    tensor.name
                )
                .into());
            }
            let count = spec.element_count();
            setup.fp8(
                tensor,
                &shape,
                layout.unwrap_or(Layout::identity(count)),
                count,
            )?
        } else if value == Value::Copy
            && layout.is_none()
            && input == output
            && stored.offset.is_multiple_of(4)
        {
            Arg::Tensor(tensor)
        } else {
            let count = spec.element_count();
            setup.transform(
                tensor,
                value,
                input,
                output,
                layout.unwrap_or(Layout::identity(count)),
                count,
            )
        };
        if spec.name == "model.embed_tokens.weight" {
            embedding = Some(arg.clone());
        }
        weights.push(arg);
    }
    let Planner { kernels, calls, .. } = setup;
    Ok(Setup {
        source: kernels.into_values().collect(),
        calls,
        weights,
    })
}

/// The setup calls of one checkpoint and the entries they use.
struct Planner<'a, T> {
    tensors: &'a T,
    checkpoint: &'a Safetensors,
    kernels: BTreeMap<String, String>,
    calls: Vec<Call>,
}

impl<T: Tensors> Planner<'_, T> {
    /// Bind the next setup slot with `call`.
    fn call(&mut self, entry: String, args: Vec<Arg>) -> Arg {
        let slot = format!("weight-{}", self.calls.len());
        self.calls.push(Call {
            entry,
            args,
            bind: vec![Some(slot.clone())],
        });
        Arg::Slot(slot)
    }

    /// Write `count` elements of `tensor`, read in `layout`, with `value` applied.
    fn transform(
        &mut self,
        tensor: Tensor,
        value: Value,
        input: &'static str,
        output: &'static str,
        layout: Layout,
        count: usize,
    ) -> Arg {
        let entry = format!(
            "qwen.weights.{}-{input}-{output}",
            match value {
                Value::Copy => "copy",
                Value::AddOne => "add-one",
                Value::NegativeExp => "negative-exp",
            }
        );
        self.kernels
            .entry(entry.clone())
            .or_insert_with(|| kernel(&entry, value, input, output));
        let Layout {
            row,
            prefix,
            block,
            keys,
            replicas,
            stride,
            offset,
        } = layout;
        let numbers = [row, prefix, block, keys, replicas, stride, offset, count];
        let args = [Arg::Tensor(tensor)]
            .into_iter()
            .chain(numbers.map(|n| Arg::U64(n as u64)))
            .collect();
        self.call(entry, args)
    }

    /// The scale tensor of the FP8 matrix `name` of `shape`, with what the
    /// element loops read it by: columns, block rows, block columns and
    /// scale columns.
    fn scales(&self, name: &str, shape: &[usize]) -> Result<(Tensor, [usize; 4])> {
        let &[rows, columns] = shape else {
            return Err(anyhow!("{name}: FP8 weights must be matrices, not {shape:?}").into());
        };
        // The element loops read FP8 bytes four at a time.
        if !(rows * columns).is_multiple_of(4) {
            return Err(anyhow!("{name}: FP8 matrices must hold a multiple of four bytes").into());
        }
        let (scale, [block_rows, block_columns]) = match self.checkpoint.fp8 {
            Some(Fp8Scales::Block(block)) => (format!("{name}_scale_inv"), block),
            Some(Fp8Scales::Channel) => (format!("{name}_scale"), [1, columns]),
            None => {
                return Err(
                    anyhow!("{name} is FP8 but config.json declares no quantization").into(),
                );
            }
        };
        let scale_shape = [rows.div_ceil(block_rows), columns.div_ceil(block_columns)];
        let file = self
            .checkpoint
            .shards
            .get(&scale)
            .with_context(|| format!("checkpoint has no tensor {scale}"))?;
        let dtype = self.tensors.tensor(file, &scale, &scale_shape)?;
        if dtype != Dtype::F32 {
            return Err(anyhow!("{scale} is {dtype:?}, expected F32").into());
        }
        let tensor = Tensor {
            file: file.clone(),
            name: scale,
        };
        Ok((tensor, [columns, block_rows, block_columns, scale_shape[1]]))
    }

    /// Dequantize `count` elements of the FP8 matrix `tensor` of `shape`,
    /// read in `layout`, to BF16.
    fn fp8(
        &mut self,
        tensor: Tensor,
        shape: &[usize],
        layout: Layout,
        count: usize,
    ) -> Result<Arg> {
        let (scales, numbers) = self.scales(&tensor.name, shape)?;
        let entry = "qwen.weights.fp8".to_owned();
        self.fp8_decode();
        self.kernels
            .entry(entry.clone())
            .or_insert_with(|| fp8_kernel(&entry));
        let Layout {
            row,
            prefix,
            block,
            keys,
            replicas,
            stride,
            offset,
        } = layout;
        let numbers = [row, prefix, block, keys, replicas, stride, offset]
            .into_iter()
            .chain(numbers)
            .chain([count]);
        let args = [Arg::Tensor(tensor), Arg::Tensor(scales)]
            .into_iter()
            .chain(numbers.map(|n| Arg::U64(n as u64)))
            .collect();
        Ok(self.call(entry, args))
    }

    fn fp8_decode(&mut self) {
        self.kernels
            .entry("stdlib.qwen.weights.fp8-decode".into())
            .or_insert_with(|| include_str!("../catena/qwen_fp8.hex").into());
    }

    /// Stack the expert matrices `names`, each of `shape`, in order, as BF16.
    fn pack(&mut self, names: Vec<String>, shape: &[usize]) -> Result<Arg> {
        let mut args = Vec::with_capacity(2 * names.len() + 5);
        let mut input = None;
        let mut fp8 = None;
        for name in names {
            let file = self
                .checkpoint
                .shards
                .get(&name)
                .with_context(|| format!("checkpoint has no tensor {name}"))?;
            let dtype = storage(&name, self.tensors.tensor(file, &name, shape)?)?;
            if input.is_some_and(|input| input != dtype) {
                return Err(anyhow!("{name}: experts of one projection differ in type").into());
            }
            input = Some(dtype);
            let scales = if dtype == "fp8" {
                let (scales, numbers) = self.scales(&name, shape)?;
                if fp8.is_some_and(|fp8| fp8 != numbers) {
                    return Err(anyhow!(
                        "{name}: experts of one projection differ in scale blocks"
                    )
                    .into());
                }
                fp8 = Some(numbers);
                Some(Arg::Tensor(scales))
            } else {
                None
            };
            args.push(Arg::Tensor(Tensor {
                file: file.clone(),
                name,
            }));
            args.extend(scales);
        }
        let input = input.context("a projection has no experts")?;
        let experts = if fp8.is_some() {
            args.len() / 2
        } else {
            args.len()
        };
        let entry = format!("qwen.weights.pack-{experts}-{input}");
        if fp8.is_some() {
            self.fp8_decode();
        }
        self.kernels
            .entry(entry.clone())
            .or_insert_with(|| pack_kernel(&entry, experts, input));
        let count = shape.iter().product::<usize>();
        let numbers = [count].into_iter().chain(fp8.into_iter().flatten());
        args.extend(numbers.map(|n| Arg::U64(n as u64)));
        Ok(self.call(entry, args))
    }
}

/// The element loop of `qwen_weight_place.hex` reading `input`: BF16 or
/// F32 tensors element by element, or FP8 matrices by their [`Layout`] and
/// scales (`qwen_fp8_index.hex`). Its tuple argument is the memory (and
/// scales), the first result element to write, then for FP8 the layout and
/// scale numbers.
fn place_family(family: &str, input: &str) -> (String, Vec<(&'static str, &'static str)>) {
    let mut args = vec![("memory", REF)];
    let mut index = String::new();
    let (read, value) = if input == "fp8" {
        args.extend([
            ("scales", REF),
            ("destination", U64),
            ("row", U64),
            ("prefix", U64),
            ("block", U64),
            ("keys", U64),
            ("replicas", U64),
            ("stride", U64),
            ("offset", U64),
            ("columns", U64),
            ("block-rows", U64),
            ("block-columns", U64),
            ("scale-columns", U64),
        ]);
        let names: Vec<_> = args.iter().map(|(name, _)| name.to_string()).collect();
        unpack(&mut index, "input", &names);
        index.push_str(
            &include_str!("../catena/qwen_weight_index.hex").replace("[index.]", "[source.]"),
        );
        index.push_str(include_str!("../catena/qwen_fp8_index.hex"));
        // The word holding the byte is read as F32 and taken back to its bits.
        (
            "f32",
            "{([.value] stdlib.math.f32_bits) [.divisor] [.scale]} stdlib.qwen.weights.fp8-decode f32.to-bf16",
        )
    } else {
        args.push(("destination", U64));
        let names: Vec<_> = args.iter().map(|(name, _)| name.to_string()).collect();
        unpack(&mut index, "input", &names);
        index.push_str(" ([.element] [index.])\n");
        index.push_str(" ({[.element] [.destination]} stdlib.models.memory.u64.add [target.])\n");
        let value = if input == "bf16" {
            "[.value]"
        } else {
            "[.value] f32.to-bf16"
        };
        (input, value)
    };
    let types: Vec<_> = args.iter().map(|(_, ty)| ty.to_string()).collect();
    let source = include_str!("../catena/qwen_weight_place.hex")
        .replace("{{FAMILY}}", family)
        .replace("{{ARG}}", &nested_product(&types))
        .replace("{{INDEX}}", &index)
        .replace("{{VALUE}}", value)
        .replace("{{INPUT}}", read)
        .replace("{{OUTPUT}}", "bf16");
    (source, args)
}

/// Bind `name` to the constant `value`.
fn constant(s: &mut String, name: &str, value: usize) {
    writeln!(s, "  ({} [{name}.])", c(value)).unwrap();
}

/// The entry that dequantizes one FP8 matrix to BF16. It takes the matrix,
/// its scales, the [`Layout`] fields, the scale numbers and the count.
fn fp8_kernel(entry: &str) -> String {
    let family = format!("stdlib.{entry}");
    let (mut s, args) = place_family(&family, "fp8");
    let names: Vec<_> = args.iter().map(|(name, _)| name.to_string()).collect();
    let mut inputs: Vec<_> = args
        .iter()
        .filter(|(name, _)| *name != "destination")
        .copied()
        .collect();
    inputs.push(("count", U64));
    header(&mut s, entry, &inputs, OWN);
    constant(&mut s, "destination", 0);
    call(&mut s, &["count"], "stdlib.models.memory.alloc-bf16", "out");
    pack(&mut s, &names, "view");
    call(
        &mut s,
        &["view", "out", "count"],
        &format!("{family}.run"),
        "result",
    );
    s.push_str("  [.result]\n ))\n");
    s
}

/// The entry that stacks `experts` matrices of one element count into one
/// BF16 tensor, each written in place after the ones before it. It takes
/// each matrix (FP8 ones followed by their scales), the count, and for FP8
/// the scale numbers.
fn pack_kernel(entry: &str, experts: usize, input: &str) -> String {
    let family = format!("stdlib.{entry}");
    let (mut s, args) = place_family(&family, input);
    let fp8 = input == "fp8";
    let mut inputs = Vec::new();
    let names: Vec<_> = (0..experts).map(|i| format!("expert{i}")).collect();
    let scales: Vec<_> = (0..experts).map(|i| format!("scales{i}")).collect();
    for i in 0..experts {
        inputs.push((names[i].as_str(), REF));
        if fp8 {
            inputs.push((scales[i].as_str(), REF));
        }
    }
    inputs.push(("count", U64));
    if fp8 {
        inputs.extend(args[10..].iter().copied());
    }
    header(&mut s, entry, &inputs, OWN);
    if fp8 {
        // Each expert is read whole, in order.
        for (name, value) in [
            ("prefix", 0),
            ("block", 1),
            ("keys", 1),
            ("replicas", 1),
            ("offset", 0),
        ] {
            constant(&mut s, name, value);
        }
    }
    call(
        &mut s,
        &["count", &c(experts)],
        "stdlib.models.memory.u64.mul",
        "total",
    );
    call(
        &mut s,
        &["total"],
        "stdlib.models.memory.alloc-bf16",
        "out0",
    );
    for i in 0..experts {
        call(
            &mut s,
            &["count", &c(i)],
            "stdlib.models.memory.u64.mul",
            &format!("destination{i}"),
        );
        // The element loop reads the expert and its numbers as one tuple.
        let mut tuple = vec![names[i].clone()];
        if fp8 {
            tuple.push(scales[i].clone());
            tuple.push(format!("destination{i}"));
            tuple.extend(
                [
                    "count", "prefix", "block", "keys", "replicas", "count", "offset",
                ]
                .map(str::to_owned),
            );
            tuple.extend(args[10..].iter().map(|(name, _)| name.to_string()));
        } else {
            tuple.push(format!("destination{i}"));
        }
        pack(&mut s, &tuple, &format!("placed{i}"));
        call(
            &mut s,
            &[&format!("placed{i}"), &format!("out{i}"), "count"],
            &format!("{family}.run"),
            &format!("out{}", i + 1),
        );
    }
    writeln!(s, "  [.out{experts}]\n ))").unwrap();
    s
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
        let start = element / layout.row * layout.stride + layout.offset;
        if x < layout.prefix {
            return start + x;
        }
        let (head, offset) = (
            (x - layout.prefix) / layout.block,
            (x - layout.prefix) % layout.block,
        );
        let (replica, key) = (head / layout.keys, head % layout.keys);
        start + layout.prefix + (key * layout.replicas + replica) * layout.block + offset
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
        // The up halves of two experts whose gate and up rows are fused.
        let up = Layout {
            row: 2,
            stride: 4,
            offset: 2,
            ..Layout::identity(2)
        };
        assert_eq!(reorder(up, 4), [2, 3, 6, 7]);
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
    fn checkpoint(config: &ModelConfig) -> (Safetensors, Checkpoint) {
        checkpoint_with_experts(config, false, None)
    }
    /// Experts are stored one matrix each, or `fused` as Hugging Face's
    /// stacked gate_up_proj and down_proj. With `fp8`, projections are FP8
    /// with block scales.
    fn checkpoint_with_experts(
        config: &ModelConfig,
        fused: bool,
        fp8: Option<[usize; 2]>,
    ) -> (Safetensors, Checkpoint) {
        let mut shards = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut specs = Vec::new();
        for spec in weight_specs(config).unwrap() {
            if spec.name == "lm_head.weight" && config.output_weight_tied {
                continue;
            }
            let Some((layer, projection)) = spec.name.rsplit_once(".mlp.experts.") else {
                specs.push((spec.name.clone(), spec.shape.clone(), spec.dtype));
                continue;
            };
            if !fused {
                specs.extend(
                    spec.sources
                        .iter()
                        .map(|s| (s.name.clone(), s.shape.clone(), spec.dtype)),
                );
            } else if projection == "gate_proj.weight" {
                let mut shape = spec.shape.clone();
                shape[1] *= 2;
                specs.push((
                    format!("{layer}.mlp.experts.gate_up_proj"),
                    shape,
                    spec.dtype,
                ));
            } else if projection == "down_proj.weight" {
                specs.push((
                    format!("{layer}.mlp.experts.down_proj"),
                    spec.shape,
                    spec.dtype,
                ));
            }
        }
        for (i, (spec_name, spec_shape, spec_dtype)) in specs.into_iter().enumerate() {
            let spec = crate::spec::TensorSpec {
                sources: Vec::new(),
                gguf_name: String::new(),
                name: spec_name,
                shape: spec_shape,
                dtype: spec_dtype,
            };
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
            let quantized = fp8.filter(|_| spec.name.ends_with("_proj.weight") && shape.len() == 2);
            if let Some([block_rows, block_columns]) = quantized {
                let scale = format!("{name}_scale_inv");
                let scales = vec![
                    shape[0].div_ceil(block_rows),
                    shape[1].div_ceil(block_columns),
                ];
                shards.insert(scale.clone(), shards[&name].clone());
                tensors.insert(scale, (Dtype::F32, scales, 0));
                tensors.insert(name, (Dtype::F8_E4M3, shape, offset));
            } else {
                tensors.insert(name, (dtype, shape, offset));
            }
        }
        let fp8 = fp8.map(Fp8Scales::Block);
        (Safetensors { shards, fp8 }, Checkpoint(tensors))
    }

    #[test]
    fn setup_prepares_only_what_the_layout_changes_and_compiles() -> anyhow::Result<()> {
        let mut config = qwen35();
        config.num_layers = 4;
        let (checkpoint, tensors) = checkpoint(&config);
        let setup = plan(&config, &checkpoint, &tensors)?;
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
        source.push_str(&pack_kernel("pack", 2, "bf16"));
        source.push_str(include_str!("../catena/qwen_fp8.hex"));
        source.push_str(&fp8_kernel("fp8"));
        source.push_str(&pack_kernel("pack-fp8", 2, "fp8"));
        let mut runtime = Runtime::new(dialect)?;
        let artifact = runtime.load(compile_sources(runtime_sources(&source), dialect)?)?;
        let run = |entry: &str, inputs: &[&catena_lang::runtime::MemOwn], numbers: &[u64]| {
            let mut args: Vec<_> = inputs.iter().map(|input| input.as_ref().into()).collect();
            args.extend(numbers.iter().copied().map(RuntimeValue::U64));
            match <[_; 1]>::try_from(artifact.exec_values(entry, args)?) {
                Ok([RuntimeValue::MemOwn(out)]) => Ok(out),
                _ => anyhow::bail!("missing {entry} result"),
            }
        };
        // Each layout is row, prefix, block, keys, replicas, stride, offset and count:
        // A_log's four heads in two keys, an identity, out_proj's columns, and
        // the up halves of two fused experts.
        let a_log = [0.0_f32, 1.0, 2.0, 3.0];
        let layout = [4, 0, 1, 2, 2, 4, 0, 4];
        let out = run("exp", &[&runtime.mem_f32(&a_log)?], &layout)?.try_to_f32_vec()?;
        for (out, i) in out.iter().zip([0, 2, 1, 3]) {
            let expected = -a_log[i].exp();
            assert!(
                (out - expected).abs() <= expected.abs() * 1e-6,
                "{out} {expected}"
            );
        }
        let norm = crate::weights::bf16(&[0.5, -1.0, 2.0]);
        let layout = [3, 0, 1, 1, 1, 3, 0, 3];
        let out = run("one", &[&runtime.mem_u16(&norm)?], &layout)?.try_to_f32_vec()?;
        assert_eq!(out, [1.5, 0.0, 3.0]);
        let columns: Vec<u16> = (0..16).collect();
        let columns = runtime.mem_u16(&columns)?;
        let out = run("copy", &[&columns], &[8, 0, 2, 2, 2, 8, 0, 16])?;
        let out = out.try_to_u16_vec()?;
        assert_eq!(out, [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]);
        let out = run("copy", &[&columns], &[2, 0, 1, 1, 1, 4, 2, 4])?;
        assert_eq!(out.try_to_u16_vec()?, [2, 3, 6, 7]);
        let experts = [runtime.mem_u16(&[1, 2, 3])?, runtime.mem_u16(&[4, 5, 6])?];
        let out = run("pack", &[&experts[0], &experts[1]], &[3])?;
        assert_eq!(out.try_to_u16_vec()?, [1, 2, 3, 4, 5, 6]);
        // A 2x4 FP8 matrix with one scale per row and pair of columns:
        // 1, -1, the least subnormal, 448 (the largest), 2, 0, 2^-6 and 1.5.
        let bytes = runtime.mem_u8(&[0x38, 0xB8, 0x01, 0x7E, 0x40, 0x00, 0x08, 0x3C])?;
        let scales = runtime.mem_f32(&[2.0, 0.5, 1.0, 4.0])?;
        let expected = crate::weights::bf16(&[
            2.0,
            -2.0,
            0.5_f32.powi(10),
            224.0,
            2.0,
            0.0,
            0.5_f32.powi(4),
            6.0,
        ]);
        let out = run(
            "fp8",
            &[&bytes, &scales],
            &[8, 0, 1, 1, 1, 8, 0, 4, 1, 2, 2, 8],
        )?;
        assert_eq!(out.try_to_u16_vec()?, expected);
        let out = run(
            "pack-fp8",
            &[&bytes, &scales, &bytes, &scales],
            &[8, 4, 1, 2, 2],
        )?;
        assert_eq!(out.try_to_u16_vec()?, [expected.clone(), expected].concat());
        Ok(())
    }

    /// Four greedy steps of `model` after `tokens`: each token and the logits
    /// it was chosen from.
    fn trajectory(
        model: &crate::model::Model,
        tokens: &[u64],
    ) -> anyhow::Result<Vec<(usize, Vec<f32>)>> {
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

    /// Compare the safetensors `repo` with the BF16 GGUF `gguf` over four
    /// greedy steps: the first `same` tokens must agree, and every logit
    /// within `tolerance` while they do.
    fn compare_with_gguf(
        repo: &str,
        gguf: &str,
        same: usize,
        tolerance: f32,
    ) -> anyhow::Result<()> {
        use crate::{catena::InferenceOptions, hfhub::HubCheckpoint, model::Model};
        let checkpoint = crate::hfhub::download_model(repo)?;
        assert!(matches!(checkpoint, HubCheckpoint::Safetensors { .. }));
        let tokens = checkpoint.tokenizer()?.encode("The capital of France is")?;
        let options = InferenceOptions::default().with_wmma_prefill(true);
        let actual = trajectory(
            &Model::load_checkpoint_with_options(&checkpoint, options)?,
            &tokens,
        )?;
        let gguf = crate::hfhub::download_gguf(gguf)?;
        let expected = trajectory(
            &Model::load_gguf_with_options(gguf.primary, options)?,
            &tokens,
        )?;
        for (step, ((token, actual), (gguf_token, expected))) in
            actual.into_iter().zip(expected).enumerate().take(same)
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
            assert!(max_delta <= tolerance, "{repo} logits at step {step}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU and Hugging Face models"]
    fn safetensors_match_bf16_gguf() -> anyhow::Result<()> {
        for repo in ["unsloth/Qwen3-0.6B", "unsloth/Qwen3.5-0.8B"] {
            compare_with_gguf(repo, &format!("{repo}-GGUF:BF16"), 4, 0.0625)?;
        }
        Ok(())
    }

    /// FP8 rounding moves logits, so only the first token must agree; the
    /// printed deltas are the parity record.
    #[test]
    #[ignore = "requires a GPU and Hugging Face models"]
    fn fp8_safetensors_follow_bf16_gguf() -> anyhow::Result<()> {
        compare_with_gguf(
            "Qwen/Qwen3-0.6B-FP8",
            "unsloth/Qwen3-0.6B-GGUF:BF16",
            1,
            f32::INFINITY,
        )
    }

    #[test]
    fn packs_separate_and_splits_fused_experts() -> anyhow::Result<()> {
        let mut config = ModelConfig::qwen36_35b_a3b();
        config.num_layers = 4;
        config.num_experts = 4;
        config.experts_per_token = 2;
        let specs = weight_specs(&config)?;
        let expert = |weights: &[Arg], projection: &str| {
            let name = format!("model.layers.0.mlp.experts.{projection}.weight");
            weights[specs.iter().position(|s| s.name == name).unwrap()].clone()
        };
        let (checkpoint, tensors) = checkpoint_with_experts(&config, false, None);
        let separate = plan(&config, &checkpoint, &tensors)?;
        assert!(matches!(
            expert(&separate.weights, "gate_proj"),
            Arg::Slot(_)
        ));
        let pack = separate
            .calls
            .iter()
            .find(|call| call.entry == "qwen.weights.pack-4-bf16")
            .context("no expert pack")?;
        // Four experts, then the element count of each.
        assert_eq!(pack.args.len(), 5);
        let (checkpoint, tensors) = checkpoint_with_experts(&config, true, None);
        let fused = plan(&config, &checkpoint, &tensors)?;
        let half = |projection| {
            let Arg::Slot(slot) = expert(&fused.weights, projection) else {
                panic!("{projection} is not prepared");
            };
            let call = fused
                .calls
                .iter()
                .find(|c| c.bind == [Some(slot.clone())])
                .unwrap();
            assert!(matches!(&call.args[0], Arg::Tensor(t) if t.name.ends_with("gate_up_proj")));
            call.args[6..8].to_vec()
        };
        // Stride and offset select each half of every expert's rows.
        let gate = specs
            .iter()
            .find(|s| s.name == "model.layers.0.mlp.experts.gate_proj.weight")
            .unwrap();
        let count = (gate.element_count() / config.num_experts) as u64;
        assert_eq!(half("gate_proj"), [Arg::U64(2 * count), Arg::U64(0)]);
        assert_eq!(half("up_proj"), [Arg::U64(2 * count), Arg::U64(count)]);
        assert!(matches!(
            expert(&fused.weights, "down_proj"),
            Arg::Tensor(_) | Arg::Slot(_)
        ));
        for setup in [separate, fused] {
            let source = [
                include_str!("../catena/memory.hex"),
                include_str!("../catena/numeric.hex"),
                &setup.source,
            ]
            .join("\n");
            for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
                compile_sources(runtime_sources(&source), dialect)?;
            }
        }
        Ok(())
    }

    #[test]
    fn dequantizes_fp8_matrices_and_experts() -> anyhow::Result<()> {
        let mut dense = qwen35();
        dense.num_layers = 4;
        let mut moe = ModelConfig::qwen36_35b_a3b();
        moe.num_layers = 4;
        moe.num_experts = 4;
        moe.experts_per_token = 2;
        for config in [dense, moe] {
            let (checkpoint, tensors) = checkpoint_with_experts(&config, false, Some([128, 128]));
            let setup = plan(&config, &checkpoint, &tensors)?;
            let specs = weight_specs(&config)?;
            let call = |name: &str| {
                let Arg::Slot(slot) =
                    &setup.weights[specs.iter().position(|s| s.name == name).unwrap()]
                else {
                    panic!("{name} is not prepared");
                };
                setup
                    .calls
                    .iter()
                    .find(|c| c.bind == [Some(slot.clone())])
                    .unwrap()
            };
            // The matrix, its scales, the layout, the scale numbers and the count.
            let q = call("model.layers.3.self_attn.q_proj.weight");
            assert_eq!(q.entry, "qwen.weights.fp8");
            assert!(
                matches!(&q.args[1], Arg::Tensor(t) if t.name.ends_with("q_proj.weight_scale_inv"))
            );
            assert_eq!(q.args.len(), 2 + 7 + 4 + 1);
            assert_eq!(
                q.args[10..13],
                [
                    Arg::U64(128),
                    Arg::U64(128),
                    Arg::U64(config.hidden_size.div_ceil(128) as u64)
                ]
            );
            if config.num_experts > 0 {
                let pack = call("model.layers.0.mlp.experts.gate_proj.weight");
                assert_eq!(pack.entry, "qwen.weights.pack-4-fp8");
                assert_eq!(pack.args.len(), 2 * 4 + 1 + 4);
            } else {
                // Value heads reorder the quantized rows too.
                let out = call("model.layers.0.linear_attn.out_proj.weight");
                assert_eq!(out.entry, "qwen.weights.fp8");
                assert_eq!(out.args[5..7], [Arg::U64(2), Arg::U64(2)]);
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
        }
        // FP8 weights need the scaling config.json declares.
        let config = qwen35();
        let (mut checkpoint, tensors) = checkpoint_with_experts(&config, false, Some([128, 128]));
        checkpoint.fp8 = None;
        assert!(plan(&config, &checkpoint, &tensors).is_err());
        Ok(())
    }

    #[test]
    fn refuses_nvfp4_checkpoints() {
        let config = qwen35();
        let (mut checkpoint, tensors) = checkpoint(&config);
        let (name, file) = checkpoint.shards.pop_first().unwrap();
        checkpoint.shards.insert(format!("{name}_packed"), file);
        checkpoint.shards.insert(name, String::new());
        assert!(matches!(
            setup(&config, &checkpoint, &tensors),
            Err(Error::Unsupported("NVFP4 safetensors"))
        ));
    }
}
