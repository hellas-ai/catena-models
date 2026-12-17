//! The Hex entries of the safetensors setup calls.
//!
//! Every entry is an element loop or a stack of them: `weight_cast.hex`
//! allocates its result, and `qwen_weight_place.hex` writes into a buffer
//! the entry threads through one loop per expert. Only entries are compiled
//! as roots, so each loop's own programs are named under `stdlib.`.
use std::fmt::Write;

use super::Value;
use crate::qwen::{c, call, header, nested_product, pack, unpack};

pub(super) const REF: &str = "((cap.ref mem) val)";
const OWN: &str = "((cap.own mem) val)";
const U64: &str = "(u64 val)";

/// The [`Layout`](super::Layout) fields, in the order every loop takes them.
pub(super) const LAYOUT: [&str; 7] = [
    "row", "prefix", "block", "keys", "replicas", "stride", "offset",
];

/// Library programs entries call: the layout index, FP8 decoding, and
/// NVFP4 decoding (which reads its group scales with the FP8 one).
pub(super) const SOURCE: (&str, &str) = (
    "stdlib.qwen.weights.source",
    include_str!("../../catena/qwen_weight_index.hex"),
);
pub(super) const FP8: (&str, &str) = (
    "stdlib.qwen.weights.fp8-value",
    include_str!("../../catena/qwen_fp8.hex"),
);
pub(super) const NVFP4: (&str, &str) = (
    "stdlib.qwen.weights.nvfp4-value",
    include_str!("../../catena/qwen_nvfp4.hex"),
);

/// The inputs of an NVFP4 matrix: packed values, group scales and the
/// global scale. Every NVFP4 loop also takes `divide`, 1 where the global
/// scale divides (compressed-tensors) and 0 where it multiplies (ModelOpt).
const NVFP4_INPUTS: [&str; 3] = ["memory", "scales", "global"];

/// Bind `out` to the stored element that `element` names by the layout.
fn source(s: &mut String, element: &str, out: &str) {
    let mut args = vec![element];
    args.extend(LAYOUT);
    call(s, &args, SOURCE.0, out);
}

/// The entry for one element loop: read the source element the layout
/// names, apply `value` in F32 where it is not a plain copy, and write the
/// stored type. It takes the tensor, the layout and the count.
pub(super) fn kernel(entry: &str, value: Value, input: &str, output: &str) -> String {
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
    let mut args = vec![("memory", REF)];
    args.extend(LAYOUT.map(|name| (name, U64)));
    let names: Vec<_> = args.iter().map(|(name, _)| name.to_string()).collect();
    let types: Vec<_> = args.iter().map(|(_, ty)| ty.to_string()).collect();
    let mut index = String::new();
    unpack(&mut index, "input", &names);
    source(&mut index, "element", "index");
    let mut s = include_str!("../../catena/weight_cast.hex")
        .replace("{{FAMILY}}", &family)
        .replace("{{ARG}}", &nested_product(&types))
        .replace("{{INDEX}}", &index)
        .replace("{{VALUE}}", &expression)
        .replace("{{INPUT}}", input)
        .replace("{{OUTPUT}}", output);
    let mut inputs = args.clone();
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

/// The programs of a `qwen_weight_place.hex` loop named `family`, whose
/// tuple argument holds `args`. `body` binds `result` and `target` from
/// them and `element`; `write` stores `result` at `target`.
fn family(family: &str, args: &[(&str, &str)], body: &str, write: &str) -> String {
    let names: Vec<_> = args.iter().map(|(name, _)| name.to_string()).collect();
    let types: Vec<_> = args.iter().map(|(_, ty)| ty.to_string()).collect();
    let mut code = String::new();
    unpack(&mut code, "input", &names);
    code.push_str(body);
    include_str!("../../catena/qwen_weight_place.hex")
        .replace("{{FAMILY}}", family)
        .replace("{{ARG}}", &nested_product(&types))
        .replace("{{BODY}}", &code)
        .replace("{{WRITE}}", write)
}

/// One field of a loop's tuple, as a stacking entry fills it for expert `i`.
#[derive(Clone, Copy)]
enum Field {
    /// That expert's own input of this name.
    Expert(&'static str),
    /// A shared input of the entry.
    Shared(&'static str),
    /// The shared input of this name, times `i`.
    Times(&'static str),
    Constant(usize),
}

/// An entry that allocates `experts` runs of `count` elements with `alloc`
/// and fills run `i` with `family`'s loop, whose tuple is `tuple`. The
/// entry takes each expert's `per_expert` inputs (memory, or an `offset`),
/// then `shared` (numbers, or memory where named).
struct Stack<'a> {
    entry: &'a str,
    family: &'a str,
    experts: usize,
    per_expert: &'a [&'static str],
    shared: &'a [&'static str],
    shared_memory: &'a [&'static str],
    tuple: &'a [Field],
    alloc: &'a str,
}

impl Stack<'_> {
    fn source(&self) -> String {
        let expert = |name: &str, i: usize| format!("{name}{i}");
        let mut inputs = Vec::new();
        for i in 0..self.experts {
            for name in self.per_expert {
                let ty = if *name == "offset" { U64 } else { REF };
                inputs.push((expert(name, i), ty));
            }
        }
        inputs.extend(self.shared.iter().map(|name| {
            let ty = if self.shared_memory.contains(name) {
                REF
            } else {
                U64
            };
            (name.to_string(), ty)
        }));
        let inputs: Vec<_> = inputs.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        let mut s = String::new();
        header(&mut s, self.entry, &inputs, OWN);
        call(
            &mut s,
            &["count", &c(self.experts)],
            "stdlib.models.memory.u64.mul",
            "total",
        );
        call(&mut s, &["total"], self.alloc, "out0");
        for i in 0..self.experts {
            let mut tuple = Vec::new();
            for (k, field) in self.tuple.iter().enumerate() {
                let name = format!("field{i}-{k}");
                match *field {
                    Field::Expert(input) => writeln!(s, "  ([.{}] [{name}.])", expert(input, i)),
                    Field::Shared(input) => writeln!(s, "  ([.{input}] [{name}.])"),
                    Field::Times(input) => {
                        call(
                            &mut s,
                            &[input, &c(i)],
                            "stdlib.models.memory.u64.mul",
                            &name,
                        );
                        Ok(())
                    }
                    Field::Constant(value) => writeln!(s, "  ({} [{name}.])", c(value)),
                }
                .unwrap();
                tuple.push(name);
            }
            pack(&mut s, &tuple, &format!("view{i}"));
            call(
                &mut s,
                &[&format!("view{i}"), &format!("out{i}"), "count"],
                &format!("{}.run", self.family),
                &format!("out{}", i + 1),
            );
        }
        writeln!(s, "  [.out{}]\n ))", self.experts).unwrap();
        s
    }
}

/// The tuple of a loop reading a whole run of each expert in order.
const WHOLE: [Field; 7] = [
    Field::Shared("count"),
    Field::Constant(0),
    Field::Constant(1),
    Field::Constant(1),
    Field::Constant(1),
    Field::Shared("count"),
    Field::Constant(0),
];

/// The arguments of an FP8 dequantizing loop: the matrix and its scales,
/// the first result element, the layout, then the scale numbers.
fn fp8_args() -> Vec<(&'static str, &'static str)> {
    let mut args = vec![("memory", REF), ("scales", REF), ("destination", U64)];
    args.extend(LAYOUT.map(|name| (name, U64)));
    args.extend(SCALE_NUMBERS.map(|name| (name, U64)));
    args
}

/// How the FP8 loops find an element's scale.
pub(super) const SCALE_NUMBERS: [&str; 4] =
    ["columns", "block-rows", "block-columns", "scale-columns"];

/// The loop that dequantizes FP8 matrices to BF16.
fn fp8_family(name: &str) -> String {
    let mut body = String::new();
    source(&mut body, "element", "source");
    for (op, args, out) in [
        ("u64.div", ["source", "columns"], "source-row"),
        ("u64.rem", ["source", "columns"], "source-column"),
        ("u64.div", ["source-row", "block-rows"], "scale-row"),
        (
            "u64.div",
            ["source-column", "block-columns"],
            "scale-column",
        ),
        ("u64.mul", ["scale-row", "scale-columns"], "scale-start"),
        ("u64.add", ["scale-start", "scale-column"], "scale-index"),
        ("ref-read-f32", ["scales", "scale-index"], "scale"),
        ("u64.add", ["element", "destination"], "target"),
    ] {
        call(&mut body, &args, &format!("stdlib.models.memory.{op}"), out);
    }
    call(&mut body, &["memory", "source", "scale"], FP8.0, "decoded");
    body.push_str("  ([.decoded] f32.to-bf16 [result.])\n");
    family(name, &fp8_args(), &body, "stdlib.models.memory.write-bf16")
}

/// The loop that copies BF16 or F32 elements in order, as BF16.
fn copy_family(name: &str, input: &str) -> String {
    let mut body = String::new();
    call(
        &mut body,
        &["memory", "element"],
        &format!("stdlib.models.memory.ref-read-{input}"),
        "value",
    );
    call(
        &mut body,
        &["element", "destination"],
        "stdlib.models.memory.u64.add",
        "target",
    );
    let value = if input == "bf16" {
        "[.value]"
    } else {
        "[.value] f32.to-bf16"
    };
    writeln!(body, "  ({value} [result.])").unwrap();
    family(
        name,
        &[("memory", REF), ("destination", U64)],
        &body,
        "stdlib.models.memory.write-bf16",
    )
}

/// The entry that dequantizes one FP8 matrix to BF16. It takes the matrix,
/// its scales, the layout, the scale numbers and the count.
pub(super) fn fp8_kernel(entry: &str) -> String {
    let name = format!("stdlib.{entry}");
    let mut tuple = vec![
        Field::Expert("memory"),
        Field::Expert("scales"),
        Field::Constant(0),
    ];
    tuple.extend(LAYOUT.map(Field::Shared));
    tuple.extend(SCALE_NUMBERS.map(Field::Shared));
    let mut shared = LAYOUT.to_vec();
    shared.extend(SCALE_NUMBERS);
    shared.push("count");
    fp8_family(&name)
        + &Stack {
            entry,
            family: &name,
            experts: 1,
            per_expert: &["memory", "scales"],
            shared: &shared,
            tuple: &tuple,
            shared_memory: &[],
            alloc: "stdlib.models.memory.alloc-bf16",
        }
        .source()
}

/// The loop that dequantizes NVFP4 matrices to BF16. It takes the matrix's
/// three inputs, `divide`, the first result element and the layout.
fn nvfp4_family(name: &str) -> String {
    let mut args: Vec<_> = NVFP4_INPUTS.map(|name| (name, REF)).to_vec();
    args.extend(["divide", "destination"].map(|name| (name, U64)));
    args.extend(LAYOUT.map(|name| (name, U64)));
    let mut body = String::new();
    source(&mut body, "element", "source");
    call(
        &mut body,
        &["memory", "scales", "global", "divide", "source"],
        NVFP4.0,
        "decoded",
    );
    body.push_str("  ([.decoded] f32.to-bf16 [result.])\n");
    call(
        &mut body,
        &["element", "destination"],
        "stdlib.models.memory.u64.add",
        "target",
    );
    family(name, &args, &body, "stdlib.models.memory.write-bf16")
}

/// The entry that dequantizes one NVFP4 matrix to BF16. It takes the
/// matrix's three inputs, `divide`, the layout and the count.
pub(super) fn nvfp4_kernel(entry: &str) -> String {
    let name = format!("stdlib.{entry}");
    let mut tuple = NVFP4_INPUTS.map(Field::Expert).to_vec();
    tuple.extend([Field::Shared("divide"), Field::Constant(0)]);
    tuple.extend(LAYOUT.map(Field::Shared));
    let mut shared = vec!["divide"];
    shared.extend(LAYOUT);
    shared.push("count");
    nvfp4_family(&name)
        + &Stack {
            entry,
            family: &name,
            experts: 1,
            per_expert: &NVFP4_INPUTS,
            shared: &shared,
            tuple: &tuple,
            shared_memory: &[],
            alloc: "stdlib.models.memory.alloc-bf16",
        }
        .source()
}

/// The entry that writes NVFP4 prefill's row records of `experts`
/// matrices, stacked in order: each row's packed words, its group-scale
/// words, and the global scale as the F32 multiplier (its inverse where it
/// divides), as the NVFP4 programs read them. Words are copied through F32
/// reads and writes. It takes each matrix's three inputs, `divide`, the
/// packed and scale words per row, and the words per matrix.
pub(super) fn records_kernel(entry: &str, experts: usize) -> String {
    let name = format!("stdlib.{entry}");
    let mut args: Vec<_> = NVFP4_INPUTS.map(|name| (name, REF)).to_vec();
    args.extend(["divide", "destination", "packed-words", "scale-words"].map(|name| (name, U64)));
    let mut body = String::new();
    for (op, operands, out) in [
        ("u64.add", ["packed-words", "scale-words"], "data-words"),
        ("u64.add", ["data-words", &c(1)], "record-words"),
        ("u64.div", ["element", "record-words"], "row"),
        ("u64.rem", ["element", "record-words"], "word"),
        ("u64.add", ["element", "destination"], "target"),
        ("u64.less", ["word", "packed-words"], "is-packed"),
        ("u64.less", ["word", "data-words"], "is-scale"),
        ("u64.mul", ["row", "packed-words"], "packed-row"),
        ("u64.add", ["packed-row", "word"], "packed-word"),
        ("u64.mul", ["row", "scale-words"], "scale-row"),
    ] {
        call(
            &mut body,
            &operands,
            &format!("stdlib.models.memory.{op}"),
            out,
        );
    }
    // Every read stays in bounds: words outside a part read its row's first.
    call(
        &mut body,
        &["is-packed", "packed-word", &c(0)],
        "stdlib.models.memory.select-u64",
        "packed-index",
    );
    call(
        &mut body,
        &["is-packed", "packed-words", "word"],
        "stdlib.models.memory.select-u64",
        "after-packed",
    );
    call(
        &mut body,
        &["after-packed", "packed-words"],
        "stdlib.models.memory.u64.sub",
        "scale-word",
    );
    call(
        &mut body,
        &["is-scale", "scale-word", &c(0)],
        "stdlib.models.memory.select-u64",
        "scale-offset",
    );
    call(
        &mut body,
        &["scale-row", "scale-offset"],
        "stdlib.models.memory.u64.add",
        "scale-index",
    );
    call(
        &mut body,
        &["memory", "packed-index"],
        "stdlib.models.memory.ref-read-f32",
        "packed",
    );
    call(
        &mut body,
        &["scales", "scale-index"],
        "stdlib.models.memory.ref-read-f32",
        "scale",
    );
    call(
        &mut body,
        &["global", &c(0)],
        "stdlib.models.memory.ref-read-f32",
        "global-scale",
    );
    call(
        &mut body,
        &["(const.u32.0x3F800000 u32.bitcast-f32)", "global-scale"],
        "stdlib.models.memory.f32.div",
        "inverse",
    );
    call(
        &mut body,
        &["divide", &c(1)],
        "stdlib.models.memory.u64.equal",
        "dividing",
    );
    call(
        &mut body,
        &["dividing", "inverse", "global-scale"],
        "stdlib.models.memory.select-f32",
        "multiplier",
    );
    call(
        &mut body,
        &["is-scale", "scale", "multiplier"],
        "stdlib.models.memory.select-f32",
        "tail",
    );
    call(
        &mut body,
        &["is-packed", "packed", "tail"],
        "stdlib.models.memory.select-f32",
        "result",
    );
    let mut tuple = NVFP4_INPUTS.map(Field::Expert).to_vec();
    tuple.extend([
        Field::Shared("divide"),
        Field::Times("count"),
        Field::Shared("packed-words"),
        Field::Shared("scale-words"),
    ]);
    family(&name, &args, &body, "stdlib.models.memory.write-f32")
        + &Stack {
            entry,
            family: &name,
            experts,
            per_expert: &NVFP4_INPUTS,
            shared: &["divide", "packed-words", "scale-words", "count"],
            tuple: &tuple,
            shared_memory: &[],
            alloc: "stdlib.models.memory.alloc-f32",
        }
        .source()
}

/// The entry that makes LFM3's RoPE mask, the GGUF layout's `rope_freqs`:
/// 1 for each of the first `pairs` channel pairs and 1e30, which stops
/// rotation, for the rest. It takes `pairs` and the count of pairs.
pub(super) fn rope_mask_kernel(entry: &str) -> String {
    let name = format!("stdlib.{entry}");
    let mut body = String::new();
    call(
        &mut body,
        &["element", "pairs"],
        "stdlib.models.memory.u64.less",
        "rotates",
    );
    call(
        &mut body,
        &[
            "rotates",
            "(const.u32.0x3F800000 u32.bitcast-f32)",
            "(const.u32.0x7149F2CA u32.bitcast-f32)",
        ],
        "stdlib.models.memory.select-f32",
        "result",
    );
    call(
        &mut body,
        &["element", "destination"],
        "stdlib.models.memory.u64.add",
        "target",
    );
    let args = [("destination", U64), ("pairs", U64)];
    family(&name, &args, &body, "stdlib.models.memory.write-f32")
        + &Stack {
            entry,
            family: &name,
            experts: 1,
            per_expert: &[],
            shared: &["pairs", "count"],
            tuple: &[Field::Constant(0), Field::Shared("pairs")],
            shared_memory: &[],
            alloc: "stdlib.models.memory.alloc-f32",
        }
        .source()
}

/// The entry that stacks `experts` matrices of one element count into one
/// BF16 tensor. It takes each matrix (FP8 ones followed by their scales,
/// NVFP4 ones as their three inputs), the count, and for FP8 the scale
/// numbers or for NVFP4 `divide`.
pub(super) fn pack_kernel(entry: &str, experts: usize, input: &str) -> String {
    let name = format!("stdlib.{entry}");
    if input == "nvfp4" {
        let mut tuple = NVFP4_INPUTS.map(Field::Expert).to_vec();
        tuple.extend([Field::Shared("divide"), Field::Times("count")]);
        tuple.extend(WHOLE);
        return nvfp4_family(&name)
            + &Stack {
                entry,
                family: &name,
                experts,
                per_expert: &NVFP4_INPUTS,
                shared: &["count", "divide"],
                tuple: &tuple,
                shared_memory: &[],
                alloc: "stdlib.models.memory.alloc-bf16",
            }
            .source();
    }
    if input != "fp8" {
        return copy_family(&name, input)
            + &Stack {
                entry,
                family: &name,
                experts,
                per_expert: &["expert"],
                shared: &["count"],
                tuple: &[Field::Expert("expert"), Field::Times("count")],
                shared_memory: &[],
                alloc: "stdlib.models.memory.alloc-bf16",
            }
            .source();
    }
    let mut tuple = vec![
        Field::Expert("expert"),
        Field::Expert("scales"),
        Field::Times("count"),
    ];
    tuple.extend(WHOLE);
    tuple.extend(SCALE_NUMBERS.map(Field::Shared));
    let mut shared = vec!["count"];
    shared.extend(SCALE_NUMBERS);
    fp8_family(&name)
        + &Stack {
            entry,
            family: &name,
            experts,
            per_expert: &["expert", "scales"],
            shared: &shared,
            tuple: &tuple,
            shared_memory: &[],
            alloc: "stdlib.models.memory.alloc-bf16",
        }
        .source()
}

/// Bind `valid` to whether `row` and `column` fall inside a `rows` by
/// `columns` matrix, and `logical` to that element (element 0 outside it,
/// so every read stays in bounds).
fn inside(s: &mut String, row: &str, column: &str, suffix: &str) {
    let name = |base: &str| format!("{base}{suffix}");
    call(
        s,
        &[row, "rows"],
        "stdlib.models.memory.u64.less",
        &name("row-inside"),
    );
    call(
        s,
        &[&name("row-inside"), column, "columns"],
        "stdlib.models.memory.select-u64",
        &name("column-or-end"),
    );
    call(
        s,
        &[&name("column-or-end"), "columns"],
        "stdlib.models.memory.u64.less",
        &name("valid"),
    );
    call(
        s,
        &[row, "columns"],
        "stdlib.models.memory.u64.mul",
        &name("row-start"),
    );
    call(
        s,
        &[&name("row-start"), column],
        "stdlib.models.memory.u64.add",
        &name("element"),
    );
    call(
        s,
        &[&name("valid"), &name("element"), &c(0)],
        "stdlib.models.memory.select-u64",
        &name("logical"),
    );
}

/// The scale loop of FP8 prefill operands: one F32 scale per 128 by 128
/// block of the padded matrix. FP8 matrices keep their checkpoint scales,
/// which must cover the same blocks; BF16 ones scale each block's largest
/// magnitude to 448, or use 1 for a zero block.
fn prefill_scales_family(name: &str, input: &str) -> String {
    let fp8 = input == "fp8";
    let mut args = vec![("memory", REF)];
    if fp8 {
        args.push(("scales", REF));
    }
    args.push(("destination", U64));
    args.extend(LAYOUT.map(|name| (name, U64)));
    args.extend(["rows", "columns", "blocks"].map(|name| (name, U64)));
    if fp8 {
        args.push(("scale-columns", U64));
    }
    let mut body = String::new();
    for (op, operands, out) in [
        ("u64.div", ["element", "blocks"], "block-row"),
        ("u64.rem", ["element", "blocks"], "block-column"),
        ("u64.add", ["element", "destination"], "target"),
    ] {
        call(
            &mut body,
            &operands,
            &format!("stdlib.models.memory.{op}"),
            out,
        );
    }
    call(
        &mut body,
        &["block-row", &c(128)],
        "stdlib.models.memory.u64.mul",
        "first-row",
    );
    call(
        &mut body,
        &["block-column", &c(128)],
        "stdlib.models.memory.u64.mul",
        "first-column",
    );
    let mut source_code = String::new();
    if fp8 {
        call(
            &mut body,
            &["first-row", "columns"],
            "stdlib.models.memory.u64.mul",
            "first-start",
        );
        call(
            &mut body,
            &["first-start", "first-column"],
            "stdlib.models.memory.u64.add",
            "first",
        );
        source(&mut body, "first", "source");
        for (op, operands, out) in [
            ("u64.div", ["source", "columns"], "source-row"),
            ("u64.rem", ["source", "columns"], "source-column"),
        ] {
            call(
                &mut body,
                &operands,
                &format!("stdlib.models.memory.{op}"),
                out,
            );
        }
        call(
            &mut body,
            &["source-row", &c(128)],
            "stdlib.models.memory.u64.div",
            "scale-row",
        );
        call(
            &mut body,
            &["source-column", &c(128)],
            "stdlib.models.memory.u64.div",
            "scale-column",
        );
        call(
            &mut body,
            &["scale-row", "scale-columns"],
            "stdlib.models.memory.u64.mul",
            "scale-start",
        );
        call(
            &mut body,
            &["scale-start", "scale-column"],
            "stdlib.models.memory.u64.add",
            "scale-index",
        );
        call(
            &mut body,
            &["scales", "scale-index"],
            "stdlib.models.memory.ref-read-f32",
            "result",
        );
    } else {
        // The fold visits every element of the block, keeping the largest magnitude.
        let captured = [
            "memory",
            "row",
            "prefix",
            "block",
            "keys",
            "replicas",
            "stride",
            "offset",
            "rows",
            "columns",
            "first-row",
            "first-column",
        ];
        let fold = "({({master.index u64} :) ({(f32 val) ({(({master.index master.end} prop.Less) |-) (prop.Truth |-)} *)} *)} *)";
        let mut inputs: Vec<_> = captured
            .iter()
            .map(|name| (*name, if *name == "memory" { REF } else { U64 }))
            .collect();
        inputs.push(("pair", fold));
        header(
            &mut source_code,
            &format!("{name}.amax"),
            &inputs,
            "({(f32 val) (prop.Truth |-)} *)",
        );
        source_code.push_str("  ([.pair] *.elim [index rest.])\n  ([.rest] *.elim [largest proofs.])\n  ([.proofs] *.elim [less truth.])\n  ([.less] unsafe.discard unit.elim)\n  ([.index] :.forget [k.])\n");
        for (op, operands, out) in [
            ("u64.div", ["k", &c(128)], "row-step"),
            ("u64.rem", ["k", &c(128)], "column-step"),
            ("u64.add", ["first-row", "row-step"], "matrix-row"),
            ("u64.add", ["first-column", "column-step"], "matrix-column"),
        ] {
            call(
                &mut source_code,
                &operands,
                &format!("stdlib.models.memory.{op}"),
                out,
            );
        }
        inside(&mut source_code, "matrix-row", "matrix-column", "");
        source(&mut source_code, "logical", "source");
        call(
            &mut source_code,
            &["memory", "source"],
            "stdlib.models.memory.ref-read-bf16",
            "stored",
        );
        source_code.push_str("  ([.stored] bf16.to-f32 [value.])\n");
        call(
            &mut source_code,
            &["value"],
            "stdlib.models.memory.f32.negate",
            "negated",
        );
        call(
            &mut source_code,
            &["value", "negated"],
            "stdlib.models.memory.f32.max",
            "magnitude",
        );
        call(
            &mut source_code,
            &["largest", "magnitude"],
            "stdlib.models.memory.f32.max",
            "larger",
        );
        call(
            &mut source_code,
            &["valid", "larger", "largest"],
            "stdlib.models.memory.select-f32",
            "next",
        );
        source_code.push_str("  ({[.next] [.truth]} *.intro)\n ))\n");
        call(
            &mut body,
            &captured,
            &format!("partial.{name}.amax.{}", captured.len()),
            "callback",
        );
        body.push_str(&format!("  ({} [steps.])\n", c(128 * 128)));
        body.push_str(
            "  ({[.steps] (unit.intro meta.master.end)} smolcat.value.named_at [end.])\n",
        );
        body.push_str("  ({[.end] (const.u32.0x00000000 u32.bitcast-f32) [.callback] core.truth} core.fold.bounded_u64 [largest proof.])\n");
        body.push_str("  ([.proof] unsafe.discard unit.elim)\n");
        call(
            &mut body,
            &["(const.u32.0x00000000 u32.bitcast-f32)", "largest"],
            "stdlib.models.memory.f32.less",
            "nonzero",
        );
        call(
            &mut body,
            &["largest", "(const.u32.0x43E00000 u32.bitcast-f32)"],
            "stdlib.models.memory.f32.div",
            "scaled",
        );
        call(
            &mut body,
            &[
                "nonzero",
                "scaled",
                "(const.u32.0x3F800000 u32.bitcast-f32)",
            ],
            "stdlib.models.memory.select-f32",
            "result",
        );
    }
    source_code + &family(name, &args, &body, "stdlib.models.memory.write-f32")
}

/// The byte loop of FP8 prefill operands: each element is a word of four
/// E4M3 bytes of the padded matrix, zero outside the matrix. FP8 matrices
/// keep their bytes; BF16 ones are divided by their block's scale.
fn prefill_words_family(name: &str, input: &str) -> String {
    let bf16 = input == "bf16";
    let mut args = vec![("memory", REF)];
    if bf16 {
        args.push(("scales", REF));
    }
    args.push(("destination", U64));
    args.extend(LAYOUT.map(|name| (name, U64)));
    args.extend(["rows", "columns", "padded-columns"].map(|name| (name, U64)));
    if bf16 {
        args.extend(["blocks", "scale-destination"].map(|name| (name, U64)));
    }
    let mut body = String::new();
    call(
        &mut body,
        &["element", &c(4)],
        "stdlib.models.memory.u64.mul",
        "first-byte",
    );
    call(
        &mut body,
        &["element", "destination"],
        "stdlib.models.memory.u64.add",
        "target",
    );
    let mut lanes = Vec::new();
    for k in 0..4 {
        let name = |base: &str| format!("{base}{k}");
        call(
            &mut body,
            &["first-byte", &c(k)],
            "stdlib.models.memory.u64.add",
            &name("byte"),
        );
        call(
            &mut body,
            &[&name("byte"), "padded-columns"],
            "stdlib.models.memory.u64.div",
            &name("matrix-row"),
        );
        call(
            &mut body,
            &[&name("byte"), "padded-columns"],
            "stdlib.models.memory.u64.rem",
            &name("matrix-column"),
        );
        inside(
            &mut body,
            &name("matrix-row"),
            &name("matrix-column"),
            &k.to_string(),
        );
        source(&mut body, &name("logical"), &name("source"));
        if bf16 {
            call(
                &mut body,
                &["memory", &name("source")],
                "stdlib.models.memory.ref-read-bf16",
                &name("stored"),
            );
            writeln!(
                body,
                "  ([.{}] bf16.to-f32 [{}.])",
                name("stored"),
                name("unscaled")
            )
            .unwrap();
            call(
                &mut body,
                &[&name("matrix-row"), &c(128)],
                "stdlib.models.memory.u64.div",
                &name("block-row"),
            );
            call(
                &mut body,
                &[&name("matrix-column"), &c(128)],
                "stdlib.models.memory.u64.div",
                &name("block-column"),
            );
            call(
                &mut body,
                &[&name("block-row"), "blocks"],
                "stdlib.models.memory.u64.mul",
                &name("block-start"),
            );
            call(
                &mut body,
                &[&name("block-start"), &name("block-column")],
                "stdlib.models.memory.u64.add",
                &name("block"),
            );
            call(
                &mut body,
                &[&name("block"), "scale-destination"],
                "stdlib.models.memory.u64.add",
                &name("scale-index"),
            );
            call(
                &mut body,
                &["scales", &name("scale-index")],
                "stdlib.models.memory.ref-read-f32",
                &name("scale"),
            );
            call(
                &mut body,
                &[&name("unscaled"), &name("scale")],
                "stdlib.models.memory.f32.div",
                &name("value"),
            );
        } else {
            call(
                &mut body,
                &[
                    "memory",
                    &name("source"),
                    "(const.u32.0x3F800000 u32.bitcast-f32)",
                ],
                FP8.0,
                &name("value"),
            );
        }
        call(
            &mut body,
            &[
                &name("valid"),
                &name("value"),
                "(const.u32.0x00000000 u32.bitcast-f32)",
            ],
            "stdlib.models.memory.select-f32",
            &name("lane"),
        );
        lanes.push(name("lane"));
    }
    let lanes: Vec<_> = lanes.iter().map(String::as_str).collect();
    call(&mut body, &lanes, "fp8.e4m3x4.pack", "result");
    family(name, &args, &body, "stdlib.models.fp8mem.write-packed")
}

/// The entries that make one projection's FP8 prefill operands from
/// `experts` matrices stored as `input`: `(scales, bytes)`.
///
/// The scale entry takes each expert's matrix (and FP8 scales) and offset,
/// the layout without its offset, rows, columns, blocks per padded row (and
/// FP8 scale columns), and the blocks per expert. The byte entry takes each
/// expert's matrix and offset, (for BF16 the scale entry's result,) the
/// layout without its offset, rows, columns, padded columns, (for BF16
/// blocks per padded row and per expert,) and the words per expert.
pub(super) fn prefill_kernels(
    scales: &str,
    bytes: &str,
    experts: usize,
    input: &str,
) -> (String, String) {
    let fp8 = input == "fp8";
    let layout = |tuple: &mut Vec<Field>| {
        tuple.extend(LAYOUT[..6].iter().map(|name| Field::Shared(name)));
        tuple.push(Field::Expert("offset"));
    };
    let scale_family = format!("stdlib.{scales}");
    let mut tuple = vec![Field::Expert("expert")];
    let mut per_expert = vec!["expert"];
    if fp8 {
        tuple.push(Field::Expert("scales"));
        per_expert.push("scales");
    }
    per_expert.push("offset");
    tuple.push(Field::Times("count"));
    layout(&mut tuple);
    tuple.extend(["rows", "columns", "blocks"].map(Field::Shared));
    let mut shared = LAYOUT[..6].to_vec();
    shared.extend(["rows", "columns", "blocks"]);
    if fp8 {
        tuple.push(Field::Shared("scale-columns"));
        shared.push("scale-columns");
    }
    shared.push("count");
    let scale_source = prefill_scales_family(&scale_family, input)
        + &Stack {
            entry: scales,
            family: &scale_family,
            experts,
            per_expert: &per_expert,
            shared: &shared,
            shared_memory: &[],
            tuple: &tuple,
            alloc: "stdlib.models.memory.alloc-f32",
        }
        .source();
    let byte_family = format!("stdlib.{bytes}");
    let mut tuple = vec![Field::Expert("expert")];
    let mut shared = Vec::new();
    if !fp8 {
        tuple.push(Field::Shared("scales"));
        shared.push("scales");
    }
    tuple.push(Field::Times("count"));
    layout(&mut tuple);
    tuple.extend(["rows", "columns", "padded-columns"].map(Field::Shared));
    shared.extend(&LAYOUT[..6]);
    shared.extend(["rows", "columns", "padded-columns"]);
    if !fp8 {
        tuple.extend([Field::Shared("blocks"), Field::Times("expert-blocks")]);
        shared.extend(["blocks", "expert-blocks"]);
    }
    shared.push("count");
    let byte_source = prefill_words_family(&byte_family, input)
        + &Stack {
            entry: bytes,
            family: &byte_family,
            experts,
            per_expert: &["expert", "offset"],
            shared: &shared,
            shared_memory: &["scales"],
            tuple: &tuple,
            alloc: "stdlib.models.memory.alloc-f32",
        }
        .source();
    (scale_source, byte_source)
}
