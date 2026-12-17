//! Qwen text checkpoints stored as Hugging Face safetensors, and the setup
//! planning LFM3 ones share (see [`lfm3`]).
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
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use anyhow::{Context, anyhow};
use safetensors::Dtype;

use crate::{
    catena::PrefillDtype,
    harness::{Arg, Call, Error, Result, Tensor, Tensors},
    hfhub::{SafetensorsIndex, read_json},
    lfm3_checkpoint,
    qwen_checkpoint::{Quantization, checkpoint_quantization},
    spec::{LayerType, ModelArchitecture, ModelConfig, TensorSpec, WeightDtype, weight_specs},
};

mod hex;
mod lfm3;

/// What a safetensors checkpoint stores where: the shard holding each
/// tensor, and how its matrices are quantized.
pub struct Safetensors {
    shards: BTreeMap<String, String>,
    quantization: Option<Quantization>,
    /// LFM3's rotated channel pairs per head, from config.json.
    rotary_pairs: Option<usize>,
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
        let (quantization, rotary_pairs) = if config.architecture == ModelArchitecture::Lfm3 {
            (
                lfm3_checkpoint::checkpoint_quantization(&root)?,
                Some(lfm3_checkpoint::rotary_pairs(&root, config.head_dim)?),
            )
        } else {
            (checkpoint_quantization(&root, config.architecture)?, None)
        };
        if file.ends_with(".index.json") {
            let index: SafetensorsIndex = read_json(path)?;
            index.shards()?; // Validate the shard names.
            return Ok(Self {
                shards: index.weight_map,
                quantization,
                rotary_pairs,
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
        Ok(Self {
            shards,
            quantization,
            rotary_pairs,
        })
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

/// Plan the setup of `checkpoint` for `prefill`: FP8 prefill passes its
/// operands after the weights, and NVFP4 prefill passes the matrices its
/// programs read as NVFP4 row records.
pub(super) fn setup(
    config: &ModelConfig,
    checkpoint: &Safetensors,
    tensors: &impl Tensors,
    prefill: PrefillDtype,
) -> Result<Setup> {
    if config.architecture == ModelArchitecture::Lfm3 {
        return lfm3::plan(config, checkpoint, tensors, prefill);
    }
    plan(config, checkpoint, tensors, prefill)
}

/// The weights, by index into `weight_specs`, that FP8 prefill also passes
/// as FP8 bytes and block scales: the projections
/// `qwen::fp8_projection_indices` names, counted from each layer's first.
fn prefill_projections(config: &ModelConfig, specs: &[TensorSpec]) -> BTreeSet<usize> {
    let moe = !config.is_dense();
    let mut projections = BTreeSet::new();
    for layer in 0..config.num_layers {
        let prefix = format!("model.layers.{layer}.");
        let Some(first) = specs.iter().position(|s| s.name.starts_with(&prefix)) else {
            continue;
        };
        let linear = config.layer_type(layer) == LayerType::LinearAttention;
        projections.extend(
            crate::qwen::fp8_projection_indices(moe, linear)
                .iter()
                .map(|local| first + local),
        );
    }
    projections
}

/// FP8 prefill quantizes BF16 weights or passes FP8 ones; it does not
/// requantize NVFP4.
const NVFP4_FP8_PREFILL: Error = Error::Usage("FP8 prefill needs FP8 or BF16 weights, not NVFP4");

fn plan(
    config: &ModelConfig,
    checkpoint: &Safetensors,
    tensors: &impl Tensors,
    prefill_dtype: PrefillDtype,
) -> Result<Setup> {
    let fp8_prefill = prefill_dtype == PrefillDtype::Fp8;
    let records = prefill_dtype == PrefillDtype::Nvfp4;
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
    let specs = weight_specs(config)?;
    let projections = if fp8_prefill {
        prefill_projections(config, &specs)
    } else {
        BTreeSet::new()
    };
    let moe = !config.is_dense();
    let mut prefill = Vec::new();
    let mut native = false;
    let mut recorded = 0;
    let mut embedding = None;
    let mut weights = Vec::new();
    for (index, spec) in specs.into_iter().enumerate() {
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
            if shards.contains_key(&first) || shards.contains_key(&format!("{first}_packed")) {
                let sources: Vec<_> = spec
                    .sources
                    .iter()
                    .map(|s| checkpoint_name(&s.name))
                    .collect();
                let shape = &spec.sources[0].shape;
                if records {
                    let mut matrices = Vec::new();
                    for name in &sources {
                        matrices.push(setup.nvfp4_matrix(name, shape)?.with_context(|| {
                            format!("{name}: NVFP4 prefill needs NVFP4 experts")
                        })?);
                    }
                    weights.push(setup.records(matrices, shape)?);
                    recorded += 1;
                    continue;
                }
                weights.push(setup.pack(sources.clone(), shape)?);
                if projections.contains(&index) {
                    if setup.nvfp4_matrix(&sources[0], shape)?.is_some() {
                        return Err(NVFP4_FP8_PREFILL);
                    }
                    let matrices = Matrices::separate(&setup, sources, shape)?;
                    native |= matrices.input == "fp8";
                    prefill.extend(setup.prefill(matrices)?);
                }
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
        if let Some(matrix) = setup.nvfp4_matrix(&name, &shape)? {
            let layout = Layout::for_tensor(config, &spec.name, &shape);
            if value(config, &spec.name) != Value::Copy || spec.dtype != WeightDtype::Bf16 {
                return Err(anyhow!("{name}: NVFP4 is supported for BF16 matrices").into());
            }
            if projections.contains(&index) {
                return Err(NVFP4_FP8_PREFILL);
            }
            let arg = if records && spec.name.contains(".mlp.shared_expert.") {
                recorded += 1;
                setup.records(vec![matrix], &shape)?
            } else {
                let count = spec.element_count();
                setup.nvfp4(matrix, layout.unwrap_or(Layout::identity(count)), count)
            };
            if spec.name == "model.embed_tokens.weight" {
                embedding = Some(arg.clone());
            }
            weights.push(arg);
            continue;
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
        let projection = projections.contains(&index).then(|| tensor.clone());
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
        if let Some(tensor) = projection {
            native |= input == "fp8";
            if input == "fp8" || moe {
                let experts = if spec.name.contains(".mlp.experts.") {
                    config.num_experts
                } else {
                    1
                };
                let matrices =
                    Matrices::views(&setup, tensor, input, &spec.shape, experts, layout)?;
                prefill.extend(setup.prefill(matrices)?);
            } else {
                // Dense BF16 projections are quantized as they are used.
                prefill.extend([Arg::Zeroed(0), Arg::Zeroed(0)]);
            }
        }
    }
    if fp8_prefill && !moe && !native {
        return Err(anyhow!("FP8 prefill of a dense model requires an FP8 checkpoint").into());
    }
    // The NVFP4 programs read every routed and shared expert projection as records.
    if records && recorded != 6 * config.num_layers {
        return Err(anyhow!("NVFP4 prefill needs NVFP4 experts and shared experts").into());
    }
    weights.extend(prefill);
    let Planner { kernels, calls, .. } = setup;
    Ok(Setup {
        source: kernels.into_values().collect(),
        calls,
        weights,
    })
}

/// The matrices of one projection that FP8 prefill reads: each expert's
/// tensor (with FP8 scales) and the offset of its first element, read by
/// `layout`, each `rows` by `columns`.
struct Matrices {
    experts: Vec<(Tensor, Option<Tensor>, usize)>,
    input: &'static str,
    layout: Layout,
    rows: usize,
    columns: usize,
}

impl Matrices {
    /// One matrix per expert, each its own tensor of `shape`.
    fn separate<T: Tensors>(
        planner: &Planner<'_, T>,
        names: Vec<String>,
        shape: &[usize],
    ) -> Result<Self> {
        let &[rows, columns] = shape else {
            return Err(anyhow!("expert matrices must be matrices, not {shape:?}").into());
        };
        let mut experts = Vec::new();
        let mut input = "bf16";
        for name in names {
            let file = planner.file(&name)?;
            input = storage(&name, planner.tensors.tensor(file, &name, shape)?)?;
            let scales = if input == "fp8" {
                Some(planner.scales(&name, shape)?.0)
            } else {
                None
            };
            let tensor = Tensor {
                file: file.to_owned(),
                name,
            };
            experts.push((tensor, scales, 0));
        }
        Ok(Self {
            experts,
            input,
            layout: Layout::identity(rows * columns),
            rows,
            columns,
        })
    }

    /// `experts` matrices of `tensor`, the weight `shape` describes, read
    /// by `layout`: a run of rows per expert, or one matrix.
    fn views<T: Tensors>(
        planner: &Planner<'_, T>,
        tensor: Tensor,
        input: &'static str,
        shape: &[usize],
        experts: usize,
        layout: Option<Layout>,
    ) -> Result<Self> {
        let &[.., rows, columns] = shape else {
            return Err(anyhow!("{}: projections are matrices", tensor.name).into());
        };
        let count = rows * columns;
        let scales = if input == "fp8" {
            Some(planner.scales(&tensor.name, shape)?.0)
        } else {
            None
        };
        let (layout, offsets) = if experts == 1 {
            let layout = layout.unwrap_or(Layout::identity(count));
            (layout, vec![layout.offset])
        } else {
            // A fused expert reads one run of rows at its stride.
            let (stride, offset) = layout.map_or((count, 0), |l| (l.stride, l.offset));
            let offsets = (0..experts).map(|e| e * stride + offset).collect();
            (Layout::identity(count), offsets)
        };
        Ok(Self {
            experts: offsets
                .into_iter()
                .map(|offset| (tensor.clone(), scales.clone(), offset))
                .collect(),
            input,
            layout,
            rows,
            columns,
        })
    }
}

/// The setup calls of one checkpoint and the entries they use.
struct Planner<'a, T> {
    tensors: &'a T,
    checkpoint: &'a Safetensors,
    kernels: BTreeMap<String, String>,
    calls: Vec<Call>,
}

impl<T: Tensors> Planner<'_, T> {
    fn file(&self, name: &str) -> Result<&str> {
        Ok(self
            .checkpoint
            .shards
            .get(name)
            .with_context(|| format!("checkpoint has no tensor {name}"))?)
    }

    /// Include a library program once.
    fn library(&mut self, (name, source): (&str, &str)) {
        self.kernels
            .entry(name.to_owned())
            .or_insert_with(|| source.to_owned());
    }

    /// The FP8 prefill operands of one projection: its bytes and its scales.
    fn prefill(&mut self, matrices: Matrices) -> Result<[Arg; 2]> {
        let Matrices {
            experts,
            input,
            layout,
            rows,
            columns,
        } = matrices;
        let fp8 = input == "fp8";
        let name = &experts[0].0.name;
        if fp8 {
            match self.checkpoint.quantization {
                Some(
                    Quantization::Block([128, 128])
                    | Quantization::CompressedTensors(Some([128, 128])),
                ) => {}
                Some(Quantization::CompressedTensors(None)) => {
                    return Err(Error::Usage("per-row FP8 checkpoints need BF16 prefill"));
                }
                _ => return Err(anyhow!("{name}: FP8 prefill needs 128x128 weight blocks").into()),
            }
            // Whole-head reorders keep the checkpoint's quantization blocks.
            let unit = if layout.row == rows * columns {
                128 * columns
            } else {
                128
            };
            if layout.keys * layout.replicas > 1
                && !(layout.prefix.is_multiple_of(unit) && layout.block.is_multiple_of(unit))
            {
                return Err(anyhow!("{name}: the head reorder splits FP8 weight blocks").into());
            }
        } else if input != "bf16" {
            return Err(anyhow!("{name}: FP8 prefill quantizes BF16 matrices, not {input}").into());
        }
        let padded_rows = rows.next_multiple_of(128);
        let padded_columns = columns.next_multiple_of(128);
        let blocks = padded_columns / 128;
        let expert_blocks = padded_rows / 128 * blocks;
        let words = padded_rows * padded_columns / 4;
        let n = experts.len();
        let scale_entry = format!("qwen.prefill.scales-{input}-{n}");
        let byte_entry = format!("qwen.prefill.bytes-{input}-{n}");
        if !self.kernels.contains_key(&scale_entry) {
            let (scales, bytes) = hex::prefill_kernels(&scale_entry, &byte_entry, n, input);
            self.kernels.insert(scale_entry.clone(), scales);
            self.kernels.insert(byte_entry.clone(), bytes);
        }
        self.library(hex::SOURCE);
        if fp8 {
            self.library(hex::FP8);
        }
        let Layout {
            row,
            prefix,
            block,
            keys,
            replicas,
            stride,
            ..
        } = layout;
        let numbers = |list: &[usize]| list.iter().map(|&n| Arg::U64(n as u64)).collect::<Vec<_>>();
        let mut args = Vec::new();
        for (tensor, scales, offset) in &experts {
            args.push(Arg::Tensor(tensor.clone()));
            args.extend(scales.clone().map(Arg::Tensor));
            args.push(Arg::U64(*offset as u64));
        }
        args.extend(numbers(&[
            row, prefix, block, keys, replicas, stride, rows, columns, blocks,
        ]));
        if fp8 {
            args.extend(numbers(&[columns.div_ceil(128)]));
        }
        args.extend(numbers(&[expert_blocks]));
        let scales = self.call(scale_entry, args);
        let mut args = Vec::new();
        for (tensor, _, offset) in &experts {
            args.extend([Arg::Tensor(tensor.clone()), Arg::U64(*offset as u64)]);
        }
        if !fp8 {
            args.push(scales.clone());
        }
        args.extend(numbers(&[
            row,
            prefix,
            block,
            keys,
            replicas,
            stride,
            rows,
            columns,
            padded_columns,
        ]));
        if !fp8 {
            args.extend(numbers(&[blocks, expert_blocks]));
        }
        args.extend(numbers(&[words]));
        let bytes = self.call(byte_entry, args);
        Ok([bytes, scales])
    }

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
        self.library(hex::SOURCE);
        self.kernels
            .entry(entry.clone())
            .or_insert_with(|| hex::kernel(&entry, value, input, output));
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
        let (scale, [block_rows, block_columns]) = match self.checkpoint.quantization {
            Some(Quantization::Block(block)) => (format!("{name}_scale_inv"), block),
            Some(Quantization::CompressedTensors(block)) => {
                (format!("{name}_scale"), block.unwrap_or([1, columns]))
            }
            Some(Quantization::ModelOpt) | None => {
                return Err(
                    anyhow!("{name} is FP8 but config.json declares no FP8 quantization").into(),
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
        self.library(hex::SOURCE);
        self.library(hex::FP8);
        self.kernels
            .entry(entry.clone())
            .or_insert_with(|| hex::fp8_kernel(&entry));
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

    /// The packed values, group scales and global scale of `name`, the
    /// matrix of `shape`, if the checkpoint stores it as NVFP4.
    fn nvfp4_matrix(&self, name: &str, shape: &[usize]) -> Result<Option<[Tensor; 3]>> {
        let shards = &self.checkpoint.shards;
        // ModelOpt packs `weight` itself; compressed-tensors beside it.
        let modelopt = self.checkpoint.quantization == Some(Quantization::ModelOpt);
        let (packed, global, global_shape) = if modelopt {
            (name.to_owned(), format!("{name}_scale_2"), vec![])
        } else {
            (
                format!("{name}_packed"),
                format!("{name}_global_scale"),
                vec![1],
            )
        };
        let marker = if modelopt { &global } else { &packed };
        if !name.ends_with(".weight") || !shards.contains_key(marker) {
            return Ok(None);
        }
        if !modelopt {
            if !matches!(
                self.checkpoint.quantization,
                Some(Quantization::CompressedTensors(_))
            ) {
                return Err(anyhow!(
                    "{name} is NVFP4 but config.json declares no compressed-tensors"
                )
                .into());
            }
            if shards.contains_key(name) {
                return Err(anyhow!("{name} is stored both packed and unpacked").into());
            }
        }
        let &[rows, columns] = shape else {
            return Err(anyhow!("{name}: NVFP4 weights must be matrices, not {shape:?}").into());
        };
        // Sixteen values share a scale, and the loops read scales four at a time.
        if !columns.is_multiple_of(16) || !(rows * columns / 16).is_multiple_of(4) {
            return Err(anyhow!(
                "{name}: NVFP4 needs whole groups of 16 columns and a multiple of 64 values"
            )
            .into());
        }
        let mut tensors = Vec::new();
        for (tensor, shape, dtype) in [
            (packed, vec![rows, columns / 2], Dtype::U8),
            (
                format!("{name}_scale"),
                vec![rows, columns / 16],
                Dtype::F8_E4M3,
            ),
            (global, global_shape, Dtype::F32),
        ] {
            let file = self.file(&tensor)?;
            let stored = self.tensors.tensor(file, &tensor, &shape)?;
            if stored != dtype {
                return Err(anyhow!("{tensor} is {stored:?}, expected {dtype:?}").into());
            }
            tensors.push(Tensor {
                file: file.to_owned(),
                name: tensor,
            });
        }
        Ok(tensors.try_into().ok())
    }

    /// The NVFP4 loops' `divide`: whether the global scale divides.
    fn divide(&self) -> Arg {
        Arg::U64(u64::from(
            self.checkpoint.quantization != Some(Quantization::ModelOpt),
        ))
    }

    /// Dequantize `count` elements of the NVFP4 `matrix`, read in `layout`, to BF16.
    fn nvfp4(&mut self, matrix: [Tensor; 3], layout: Layout, count: usize) -> Arg {
        let entry = "qwen.weights.nvfp4".to_owned();
        self.library(hex::SOURCE);
        self.library(hex::FP8);
        self.library(hex::NVFP4);
        self.kernels
            .entry(entry.clone())
            .or_insert_with(|| hex::nvfp4_kernel(&entry));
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
        let args = matrix
            .map(Arg::Tensor)
            .into_iter()
            .chain([self.divide()])
            .chain(numbers.map(|n| Arg::U64(n as u64)))
            .collect();
        self.call(entry, args)
    }

    /// NVFP4 prefill's row records of the NVFP4 `matrices`, each of `shape`,
    /// stacked in order.
    fn records(&mut self, matrices: Vec<[Tensor; 3]>, shape: &[usize]) -> Result<Arg> {
        let &[rows, columns] = shape else {
            return Err(anyhow!("NVFP4 records are of matrices, not {shape:?}").into());
        };
        // A record is whole words: columns / 8 packed, columns / 64 of scales.
        if !columns.is_multiple_of(64) {
            return Err(anyhow!(
                "{}: NVFP4 prefill needs a multiple of 64 columns",
                matrices[0][0].name
            )
            .into());
        }
        let entry = format!("qwen.weights.nvfp4-records-{}", matrices.len());
        self.kernels
            .entry(entry.clone())
            .or_insert_with(|| hex::records_kernel(&entry, matrices.len()));
        let (packed, scales) = (columns / 8, columns / 64);
        let numbers = [packed, scales, rows * (packed + scales + 1)];
        let args = matrices
            .into_iter()
            .flat_map(|matrix| matrix.map(Arg::Tensor))
            .chain([self.divide()])
            .chain(numbers.map(|n| Arg::U64(n as u64)))
            .collect();
        Ok(self.call(entry, args))
    }

    /// Stack the expert matrices `names`, each of `shape`, in order, as BF16.
    fn pack(&mut self, names: Vec<String>, shape: &[usize]) -> Result<Arg> {
        let mut args = Vec::with_capacity(2 * names.len() + 5);
        let mut input = None;
        let mut fp8 = None;
        for name in names {
            let nvfp4 = self.nvfp4_matrix(&name, shape)?;
            let dtype = match nvfp4 {
                Some(_) => "nvfp4",
                None => storage(&name, self.tensors.tensor(self.file(&name)?, &name, shape)?)?,
            };
            if input.is_some_and(|input| input != dtype) {
                return Err(anyhow!("{name}: experts of one projection differ in type").into());
            }
            input = Some(dtype);
            if let Some(matrix) = nvfp4 {
                args.extend(matrix.map(Arg::Tensor));
                continue;
            }
            let file = self.file(&name)?.to_owned();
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
            args.push(Arg::Tensor(Tensor { file, name }));
            args.extend(scales);
        }
        let input = input.context("a projection has no experts")?;
        let experts = match input {
            "fp8" => args.len() / 2,
            "nvfp4" => args.len() / 3,
            _ => args.len(),
        };
        let entry = format!("qwen.weights.pack-{experts}-{input}");
        if matches!(input, "fp8" | "nvfp4") {
            self.library(hex::SOURCE);
            self.library(hex::FP8);
        }
        if input == "nvfp4" {
            self.library(hex::NVFP4);
        }
        self.kernels
            .entry(entry.clone())
            .or_insert_with(|| hex::pack_kernel(&entry, experts, input));
        let count = shape.iter().product::<usize>();
        let numbers = [count].into_iter().chain(fp8.into_iter().flatten());
        args.extend(numbers.map(|n| Arg::U64(n as u64)));
        if input == "nvfp4" {
            args.push(self.divide());
        }
        Ok(self.call(entry, args))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catena::{PrefillDtype, compile_sources, runtime_sources},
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
    pub(super) struct Checkpoint(pub(super) BTreeMap<String, (Dtype, Vec<usize>, u64)>);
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
        let fp8 = fp8.map(Quantization::Block);
        (
            Safetensors {
                shards,
                quantization: fp8,
                rotary_pairs: None,
            },
            Checkpoint(tensors),
        )
    }

    #[test]
    fn setup_prepares_only_what_the_layout_changes_and_compiles() -> anyhow::Result<()> {
        let mut config = qwen35();
        config.num_layers = 4;
        let (checkpoint, tensors) = checkpoint(&config);
        let setup = plan(&config, &checkpoint, &tensors, PrefillDtype::Bf16)?;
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
        source.push_str(hex::SOURCE.1);
        source.push_str(hex::FP8.1);
        source.push_str(&hex::kernel("exp", Value::NegativeExp, "f32", "f32"));
        source.push_str(&hex::kernel("one", Value::AddOne, "bf16", "f32"));
        source.push_str(&hex::kernel("copy", Value::Copy, "bf16", "bf16"));
        source.push_str(&hex::pack_kernel("pack", 2, "bf16"));
        source.push_str(&hex::fp8_kernel("fp8"));
        source.push_str(&hex::pack_kernel("pack-fp8", 2, "fp8"));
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

    #[test]
    #[ignore = "requires GPU"]
    fn prefill_kernels_match_reference() -> anyhow::Result<()> {
        use catena_lang::runtime::{Runtime, Value as RuntimeValue};
        let dialect = crate::model::configured_gpu_dialect()?;
        let mut source = [
            include_str!("../catena/memory.hex"),
            include_str!("../catena/numeric.hex"),
        ]
        .join("\n");
        crate::qwen::fused::append_hex(&mut source, include_str!("../catena/qwen3_fp8.hex"));
        source.push_str(hex::SOURCE.1);
        source.push_str(hex::FP8.1);
        let (scales, bytes) = hex::prefill_kernels("scales-bf16", "bytes-bf16", 2, "bf16");
        source.push_str(&(scales + &bytes));
        let (scales, bytes) = hex::prefill_kernels("scales-fp8", "bytes-fp8", 1, "fp8");
        source.push_str(&(scales + &bytes));
        let mut runtime = Runtime::new(dialect)?;
        let artifact = runtime.load(compile_sources(runtime_sources(&source), dialect)?)?;
        let run = |entry: &str, args: Vec<RuntimeValue>| match <[_; 1]>::try_from(
            artifact.exec_values(entry, args)?,
        ) {
            Ok([RuntimeValue::MemOwn(out)]) => Ok(out),
            _ => anyhow::bail!("missing {entry} result"),
        };
        let numbers = |list: &[&[u64]]| {
            list.concat()
                .into_iter()
                .map(RuntimeValue::U64)
                .collect::<Vec<_>>()
        };
        // Two 2x3 BF16 experts, the second negated, read in order: one
        // 128x128 block each, scaled so the largest magnitude is 448.
        let values = [1.0, -2.0, 4.0, 0.5, -0.25, 2.0];
        let negated = values.map(|v: f32| -v);
        let experts = [
            runtime.mem_u16(&crate::weights::bf16(&values))?,
            runtime.mem_u16(&crate::weights::bf16(&negated))?,
        ];
        // Row, prefix, block, keys, replicas, stride, rows and columns.
        let layout = [6, 0, 1, 1, 1, 6, 2, 3];
        let mut args = Vec::new();
        for expert in &experts {
            args.extend([expert.as_ref().into(), RuntimeValue::U64(0)]);
        }
        args.extend(numbers(&[&layout, &[1, 1]]));
        let scales = run("scales-bf16", args)?;
        let scale = 4.0_f32 / 448.0;
        assert_eq!(scales.try_to_f32_vec()?, [scale, scale]);
        let mut args = Vec::new();
        for expert in &experts {
            args.extend([expert.as_ref().into(), RuntimeValue::U64(0)]);
        }
        args.push(scales.as_ref().into());
        args.extend(numbers(&[&layout, &[128, 1, 1, 128 * 128 / 4]]));
        // 112, -224, 448, 56, -28 and 224 in E4M3, then the negated expert.
        let mut expected = vec![0_u8; 2 * 128 * 128];
        expected[..3].copy_from_slice(&[0x6E, 0xF6, 0x7E]);
        expected[128..131].copy_from_slice(&[0x66, 0xDE, 0x76]);
        for i in [0, 1, 2, 128, 129, 130] {
            expected[128 * 128 + i] = expected[i] ^ 0x80;
        }
        assert_eq!(run("bytes-bf16", args)?.try_to_u8_vec()?, expected);
        // A 2x3 FP8 matrix keeps its scale and bytes: 1, -1, the least
        // subnormal, 448, 2 and 0.
        let fp8 = [0x38, 0xB8, 0x01, 0x7E, 0x40, 0x00];
        let matrix = runtime.mem_u8(&fp8)?;
        let checkpoint_scales = runtime.mem_f32(&[0.5])?;
        let mut args = vec![
            matrix.as_ref().into(),
            checkpoint_scales.as_ref().into(),
            RuntimeValue::U64(0),
        ];
        args.extend(numbers(&[&layout, &[1, 1, 1]]));
        assert_eq!(run("scales-fp8", args)?.try_to_f32_vec()?, [0.5]);
        let mut args = vec![matrix.as_ref().into(), RuntimeValue::U64(0)];
        args.extend(numbers(&[&layout, &[128, 128 * 128 / 4]]));
        let mut expected = vec![0_u8; 128 * 128];
        expected[..3].copy_from_slice(&fp8[..3]);
        expected[128..131].copy_from_slice(&fp8[3..]);
        assert_eq!(run("bytes-fp8", args)?.try_to_u8_vec()?, expected);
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

    #[test]
    #[ignore = "requires GPU"]
    fn nvfp4_kernels_match_reference() -> anyhow::Result<()> {
        use catena_lang::runtime::{Runtime, Value as RuntimeValue};
        let dialect = crate::model::configured_gpu_dialect()?;
        let mut source = [
            include_str!("../catena/memory.hex"),
            include_str!("../catena/numeric.hex"),
        ]
        .join("\n");
        source.push_str(hex::SOURCE.1);
        source.push_str(hex::FP8.1);
        source.push_str(hex::NVFP4.1);
        source.push_str(&hex::nvfp4_kernel("nvfp4"));
        source.push_str(&hex::pack_kernel("pack", 2, "nvfp4"));
        source.push_str(&hex::records_kernel("records", 2));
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
        // A 4x16 matrix: every E2M1 code in order, low nibble first, in
        // each row, with group scales 2, 1, 4 and 2^-9 over a global 2.
        let codes = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE];
        let packed = runtime.mem_u8(&codes.repeat(4))?;
        let scales = runtime.mem_u8(&[0x40, 0x38, 0x48, 0x01])?;
        let global = runtime.mem_f32(&[2.0])?;
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let expected: Vec<f32> = [1.0, 0.5, 2.0, 0.5_f32.powi(10)]
            .into_iter()
            .flat_map(|scale| E2M1.map(|value| value * scale))
            .collect();
        let expected = crate::weights::bf16(&expected);
        let inputs = [&packed, &scales, &global];
        let out = run("nvfp4", &inputs, &[1, 64, 0, 1, 1, 1, 64, 0, 64])?;
        assert_eq!(out.try_to_u16_vec()?, expected);
        // ModelOpt multiplies by its global scale instead.
        let half = runtime.mem_f32(&[0.5])?;
        let out = run(
            "nvfp4",
            &[&packed, &scales, &half],
            &[0, 64, 0, 1, 1, 1, 64, 0, 64],
        )?;
        assert_eq!(out.try_to_u16_vec()?, expected);
        let out = run(
            "pack",
            &[&packed, &scales, &global, &packed, &scales, &global],
            &[64, 1],
        )?;
        assert_eq!(out.try_to_u16_vec()?, [expected.clone(), expected].concat());
        // Two 2x64 experts: each row's 32 packed bytes, 4 scale bytes and
        // the inverse global scale, or for ModelOpt the global scale.
        let experts: Vec<Vec<u8>> = (0..2_u8)
            .map(|e| (0..64).map(|i| i + 64 * e).collect())
            .collect();
        let group_scales: Vec<Vec<u8>> = (0..2_u8)
            .map(|e| (0..8).map(|i| 0x30 + i + 8 * e).collect())
            .collect();
        let globals = [4.0_f32, 0.5];
        let memory = |e: usize| -> anyhow::Result<_> {
            Ok([
                runtime.mem_u8(&experts[e])?,
                runtime.mem_u8(&group_scales[e])?,
                runtime.mem_f32(&[globals[e]])?,
            ])
        };
        let [first, second] = [memory(0)?, memory(1)?];
        let inputs: Vec<_> = first.iter().chain(&second).collect();
        for divide in [1, 0] {
            let out = run("records", &inputs, &[divide, 8, 1, 2 * 10])?;
            let mut expected = Vec::new();
            for e in 0..2 {
                let multiplier = if divide == 1 {
                    globals[e].recip()
                } else {
                    globals[e]
                };
                for row in 0..2 {
                    expected.extend_from_slice(&experts[e][32 * row..32 * (row + 1)]);
                    expected.extend_from_slice(&group_scales[e][4 * row..4 * (row + 1)]);
                    expected.extend_from_slice(&multiplier.to_le_bytes());
                }
            }
            assert_eq!(out.try_to_u8_vec()?, expected);
        }
        Ok(())
    }

    /// Compare the safetensors `repo`, prefilled in `prefill`, with the BF16
    /// GGUF `gguf` over four greedy steps: the first `same` tokens must
    /// agree, and every logit within `tolerance` while they do.
    pub(super) fn compare_with_gguf(
        repo: &str,
        prefill: PrefillDtype,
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
            &Model::load_checkpoint_with_options(&checkpoint, options.with_prefill_dtype(prefill))?,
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
            compare_with_gguf(
                repo,
                PrefillDtype::Bf16,
                &format!("{repo}-GGUF:BF16"),
                4,
                0.0625,
            )?;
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
            PrefillDtype::Bf16,
            "unsloth/Qwen3-0.6B-GGUF:BF16",
            1,
            f32::INFINITY,
        )
    }

    /// FP8 prefill of the FP8 checkpoint uses its own bytes and scales; it
    /// must follow BF16 as closely as the BF16-prefilled FP8 checkpoint.
    #[test]
    #[ignore = "requires a GPU and Hugging Face models"]
    fn fp8_prefill_follows_bf16_gguf() -> anyhow::Result<()> {
        compare_with_gguf(
            "Qwen/Qwen3-0.6B-FP8",
            PrefillDtype::Fp8,
            "unsloth/Qwen3-0.6B-GGUF:BF16",
            1,
            f32::INFINITY,
        )
    }

    /// NVFP4 prefill reads the values BF16 prefill dequantizes, so greedy
    /// decoding must start the same; the printed deltas are the parity record.
    #[test]
    #[ignore = "requires a CUDA GPU and the Unsloth Qwen3.6-35B-A3B-NVFP4-Fast checkpoint"]
    fn nvfp4_prefill_follows_bf16_prefill() -> anyhow::Result<()> {
        use crate::{catena::InferenceOptions, model::Model};
        let checkpoint = crate::hfhub::download_model("unsloth/Qwen3.6-35B-A3B-NVFP4-Fast")?;
        let tokens = checkpoint.tokenizer()?.encode("The capital of France is")?;
        let options = InferenceOptions::default().with_wmma_prefill(true);
        let mut trajectories = Vec::new();
        for dtype in [PrefillDtype::Bf16, PrefillDtype::Nvfp4] {
            let options = options.with_prefill_dtype(dtype);
            let model = Model::load_checkpoint_with_options(&checkpoint, options)?;
            trajectories.push(trajectory(&model, &tokens)?);
        }
        let (bf16, nvfp4) = (&trajectories[0][0], &trajectories[1][0]);
        let delta = bf16
            .1
            .iter()
            .zip(&nvfp4.1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("NVFP4 prefill: first-step max logit delta {delta}");
        assert_eq!(bf16.0, nvfp4.0);
        Ok(())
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
        let separate = plan(&config, &checkpoint, &tensors, PrefillDtype::Bf16)?;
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
        let fused = plan(&config, &checkpoint, &tensors, PrefillDtype::Bf16)?;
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
            let setup = plan(&config, &checkpoint, &tensors, PrefillDtype::Bf16)?;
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
        checkpoint.quantization = None;
        assert!(plan(&config, &checkpoint, &tensors, PrefillDtype::Bf16).is_err());
        Ok(())
    }

    /// The setup's entries with what the FP8 prefill program provides.
    fn compile_with_fp8_prefill(setup: &Setup) -> anyhow::Result<()> {
        let mut source = [
            include_str!("../catena/memory.hex"),
            include_str!("../catena/numeric.hex"),
        ]
        .join("\n");
        crate::qwen::fused::append_hex(&mut source, include_str!("../catena/qwen3_fp8.hex"));
        source.push_str(&setup.source);
        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            compile_sources(runtime_sources(&source), dialect)?;
        }
        Ok(())
    }

    #[test]
    fn fp8_prefill_passes_bytes_and_scales_per_projection() -> anyhow::Result<()> {
        // Real head sizes: whole heads are whole FP8 blocks.
        let mut dense = ModelConfig::qwen35_0_8b();
        dense.num_layers = 4;
        let mut moe = ModelConfig::qwen36_35b_a3b();
        moe.num_layers = 4;
        moe.num_experts = 4;
        moe.experts_per_token = 2;
        for (config, fp8) in [(dense.clone(), Some([128, 128])), (moe.clone(), None)] {
            let specs = weight_specs(&config)?;
            let projections = prefill_projections(&config, &specs);
            let (checkpoint, tensors) = checkpoint_with_experts(&config, false, fp8);
            let setup = plan(&config, &checkpoint, &tensors, PrefillDtype::Fp8)?;
            assert_eq!(setup.weights.len(), specs.len() + 2 * projections.len());
            // Bytes, then scales, for each projection in weight order.
            let operands = &setup.weights[specs.len()..];
            for pair in operands.chunks(2) {
                match pair {
                    [Arg::Slot(_), Arg::Slot(_)] => {}
                    // Dense BF16 projections quantize as they run.
                    [Arg::Zeroed(0), Arg::Zeroed(0)] => assert!(config.is_dense()),
                    other => panic!("unexpected operands {other:?}"),
                }
            }
            let bytes = |entry: &str| {
                setup
                    .calls
                    .iter()
                    .filter(|c| c.entry.starts_with(entry))
                    .count()
            };
            if fp8.is_some() {
                assert!(bytes("qwen.prefill.bytes-fp8-1") > 0);
            } else {
                assert!(bytes("qwen.prefill.bytes-bf16-4") > 0);
                assert!(bytes("qwen.prefill.bytes-bf16-1") > 0);
            }
            compile_with_fp8_prefill(&setup)?;
        }
        // A dense BF16 checkpoint has nothing to prefill in FP8.
        let (checkpoint, tensors) = checkpoint(&dense);
        assert!(plan(&dense, &checkpoint, &tensors, PrefillDtype::Fp8).is_err());
        // Heads smaller than a block would split it when reordered.
        let mut tiny = qwen35();
        tiny.num_layers = 4;
        let (checkpoint, tensors) = checkpoint_with_experts(&tiny, false, Some([128, 128]));
        let Err(error) = plan(&tiny, &checkpoint, &tensors, PrefillDtype::Fp8) else {
            panic!("a block-splitting reorder was planned");
        };
        assert!(error.to_string().contains("splits FP8 weight blocks"));
        Ok(())
    }

    /// `config`'s checkpoint with every projection matrix stored as NVFP4.
    fn nvfp4_checkpoint(config: &ModelConfig) -> (Safetensors, Checkpoint) {
        let (mut checkpoint, mut tensors) = checkpoint_with_experts(config, false, None);
        let names: Vec<_> = tensors
            .0
            .iter()
            .filter(|(name, (_, shape, _))| name.ends_with("_proj.weight") && shape.len() == 2)
            .map(|(name, _)| name.clone())
            .collect();
        for name in names {
            let file = checkpoint.shards.remove(&name).unwrap();
            let (_, shape, _) = tensors.0.remove(&name).unwrap();
            let [rows, columns] = shape[..] else {
                unreachable!()
            };
            for (suffix, dtype, shape) in [
                ("_packed", Dtype::U8, vec![rows, columns / 2]),
                ("_scale", Dtype::F8_E4M3, vec![rows, columns / 16]),
                ("_global_scale", Dtype::F32, vec![1]),
            ] {
                let tensor = format!("{name}{suffix}");
                checkpoint.shards.insert(tensor.clone(), file.clone());
                tensors.0.insert(tensor, (dtype, shape, 0));
            }
        }
        checkpoint.quantization = Some(Quantization::CompressedTensors(None));
        (checkpoint, tensors)
    }

    fn moe() -> ModelConfig {
        let mut config = ModelConfig::qwen36_35b_a3b();
        config.num_layers = 4;
        config.num_experts = 4;
        config.experts_per_token = 2;
        config
    }

    #[test]
    fn dequantizes_nvfp4_matrices_and_experts() -> anyhow::Result<()> {
        let config = moe();
        let (checkpoint, tensors) = nvfp4_checkpoint(&config);
        let setup = plan(&config, &checkpoint, &tensors, PrefillDtype::Bf16)?;
        let specs = weight_specs(&config)?;
        assert_eq!(setup.weights.len(), specs.len());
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
        // Packed values, group scales, global scale, the layout and the count.
        let q = call("model.layers.3.self_attn.q_proj.weight");
        assert_eq!(q.entry, "qwen.weights.nvfp4");
        assert!(
            matches!(&q.args[2], Arg::Tensor(t) if t.name.ends_with("q_proj.weight_global_scale"))
        );
        assert_eq!(q.args.len(), 3 + 1 + 7 + 1);
        // compressed-tensors divides by the global scale.
        assert_eq!(q.args[3], Arg::U64(1));
        // Value heads reorder the quantized columns too.
        let out = call("model.layers.0.linear_attn.out_proj.weight");
        let keys = config.linear_group_count.unwrap();
        let replicas = config.linear_time_step_rank.unwrap() / keys;
        assert_eq!(
            out.args[7..9],
            [Arg::U64(keys as u64), Arg::U64(replicas as u64)]
        );
        let pack = call("model.layers.0.mlp.experts.gate_proj.weight");
        assert_eq!(pack.entry, "qwen.weights.pack-4-nvfp4");
        assert_eq!(pack.args.len(), 3 * 4 + 2);
        let shared = call("model.layers.0.mlp.shared_expert.down_proj.weight");
        assert_eq!(shared.entry, "qwen.weights.nvfp4");
        let source = [
            include_str!("../catena/memory.hex"),
            include_str!("../catena/numeric.hex"),
            &setup.source,
        ]
        .join("\n");
        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            compile_sources(runtime_sources(&source), dialect)?;
        }
        // Packed weights need the compressed-tensors config.
        let (mut checkpoint, tensors) = nvfp4_checkpoint(&config);
        checkpoint.quantization = None;
        let Err(error) = plan(&config, &checkpoint, &tensors, PrefillDtype::Bf16) else {
            panic!("NVFP4 without compressed-tensors was planned");
        };
        assert!(error.to_string().contains("compressed-tensors"), "{error}");
        Ok(())
    }

    #[test]
    fn nvfp4_prefill_passes_expert_records() -> anyhow::Result<()> {
        let config = moe();
        let (checkpoint, tensors) = nvfp4_checkpoint(&config);
        let setup = plan(&config, &checkpoint, &tensors, PrefillDtype::Nvfp4)?;
        let specs = weight_specs(&config)?;
        // The records replace the experts' BF16 weights; nothing follows them.
        assert_eq!(setup.weights.len(), specs.len());
        let entry = |name: &str| {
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
        let columns = config.hidden_size;
        let rows = config.intermediate_size;
        let gate = entry("model.layers.1.mlp.experts.gate_proj.weight");
        assert_eq!(gate.entry, "qwen.weights.nvfp4-records-4");
        let words = rows * (columns / 8 + columns / 64 + 1);
        assert_eq!(
            gate.args[12..],
            [1, columns / 8, columns / 64, words].map(|n| Arg::U64(n as u64))
        );
        let shared = entry("model.layers.1.mlp.shared_expert.up_proj.weight");
        assert_eq!(shared.entry, "qwen.weights.nvfp4-records-1");
        assert_eq!(
            entry("model.layers.3.self_attn.q_proj.weight").entry,
            "qwen.weights.nvfp4"
        );
        let source = [
            include_str!("../catena/memory.hex"),
            include_str!("../catena/numeric.hex"),
            &setup.source,
        ]
        .join("\n");
        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            compile_sources(runtime_sources(&source), dialect)?;
        }
        // BF16 experts have no records to pass.
        let (checkpoint, tensors) = checkpoint_with_experts(&config, false, None);
        let Err(error) = plan(&config, &checkpoint, &tensors, PrefillDtype::Nvfp4) else {
            panic!("NVFP4 prefill of BF16 experts was planned");
        };
        assert!(error.to_string().contains("NVFP4 experts"), "{error}");
        // FP8 prefill does not requantize NVFP4 weights.
        let (checkpoint, tensors) = nvfp4_checkpoint(&config);
        assert!(matches!(
            plan(&config, &checkpoint, &tensors, PrefillDtype::Fp8),
            Err(Error::Usage(_))
        ));
        Ok(())
    }
}
