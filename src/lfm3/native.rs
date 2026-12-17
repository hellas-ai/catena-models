//! Low-precision text projections for the official LFM3 safetensors.
use super::{ACC_BRANCH_NO, ACC_BRANCH_YES, Emit, OWN, REF, U, c, header};
use crate::{
    catena::PrefillDtype,
    spec::{ModelConfig, TensorSpec},
};
use std::fmt::Write;

pub(crate) fn fp8_projection(spec: &TensorSpec) -> bool {
    spec.gguf_name.starts_with("blk.")
        && [
            ".attn_q.weight",
            ".attn_k.weight",
            ".attn_v.weight",
            ".attn_output.weight",
            ".ffn_gate.weight",
            ".ffn_up.weight",
            ".ffn_down.weight",
        ]
        .iter()
        .any(|suffix| spec.gguf_name.ends_with(suffix))
}

/// The matrices NVFP4 prefill passes as NVFP4 row records.
pub(crate) fn nvfp4_projection(spec: &TensorSpec) -> bool {
    spec.gguf_name.starts_with("blk.")
        && [".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"]
            .iter()
            .any(|suffix| spec.gguf_name.ends_with(suffix))
}

pub(super) fn arguments(specs: &[TensorSpec], dtype: PrefillDtype) -> Vec<String> {
    if dtype != PrefillDtype::Fp8 {
        return Vec::new();
    }
    specs
        .iter()
        .enumerate()
        .filter(|(_, s)| fp8_projection(s))
        .flat_map(|(i, _)| [format!("w{i}-fp8"), format!("w{i}-scales")])
        .collect()
}

pub(super) fn append_nvfp4(s: &mut String) {
    let moe = include_str!("../catena/qwen35_nvfp4_moe.hex");
    let (declarations, _) = moe.split_once("(def program").unwrap();
    crate::qwen::fused::append_hex(s, declarations);
    s.push_str(&crate::catena::definitions(
        moe,
        &[
            "stdlib.qwen35.nvfp4.moe.own-read-word",
            "stdlib.qwen35.nvfp4.moe.ref-read-word",
            "stdlib.qwen35.nvfp4.moe.write-word",
            "stdlib.qwen35.nvfp4.moe.row-max",
            "stdlib.qwen35.nvfp4.moe.pack-tile",
            "stdlib.qwen35.nvfp4.moe.write-outer",
            "stdlib.qwen35.nvfp4.moe.quantize",
            "stdlib.qwen35.nvfp4.moe.gate-dot",
            "stdlib.qwen35.nvfp4.moe.down-dot",
        ],
    ));
    s.push_str(include_str!("../catena/lfm3_nvfp4.hex"));
}

struct Quantized {
    data: String,
    scales: String,
}
fn quantize(e: &mut Emit<'_>) -> Quantized {
    let packed = e.op(&["input"], "stdlib.qwen3.fp8.quantize");
    writeln!(e.s, "  ([.{packed}] *.elim [packed scales.])").unwrap();
    Quantized {
        data: "packed".into(),
        scales: "scales".into(),
    }
}

impl Quantized {
    fn project(&self, e: &mut Emit<'_>, weight: &str, dims: [&str; 2]) -> String {
        e.op(
            &[
                "input",
                &self.data,
                &self.scales,
                weight,
                &format!("{weight}-fp8"),
                &format!("{weight}-scales"),
                dims[0],
                dims[1],
            ],
            "stdlib.qwen3.fp8.project",
        )
    }

    fn release(&self, e: &mut Emit<'_>, result: &str) -> String {
        let result = e.free(&self.data, result, "f32");
        e.free(&self.scales, &result, "f32")
    }
}

fn batch_dispatch(
    s: &mut String,
    name: &str,
    args: &[(&str, &str)],
    rows: &str,
    batch: impl FnOnce(&mut Emit<'_>) -> String,
    single: impl FnOnce(&mut Emit<'_>) -> String,
) {
    emit_branch(s, &format!("{name}.batch"), args, ACC_BRANCH_YES, batch);
    emit_branch(s, &format!("{name}.single"), args, ACC_BRANCH_NO, single);
    header(s, name, args, OWN);
    let mut e = Emit { s, next: 0 };
    let count = if rows == "rows" {
        rows.to_owned()
    } else {
        let count = e.op(&["input"], "stdlib.models.memory.own-count-bf16");
        e.op(&[&count, rows], "stdlib.models.memory.u64.div")
    };
    let batch = e.op(&[&c(1), &count], "stdlib.models.memory.u64.less");
    let pred = e.op(
        &[&batch, "(unit.intro meta.master.predicate)"],
        "smolcat.value.named_at :.forget",
    );
    let values = args.iter().map(|(name, _)| *name).collect::<Vec<_>>();
    let yes = e.op(&values, &format!("partial.{name}.batch.{}", args.len()));
    let no = e.op(&values, &format!("partial.{name}.single.{}", args.len()));
    let result = e.op(&[&pred, &c(0), &yes, &no, "(unit.intro)"], "core.if");
    writeln!(e.s, "  [.{result}]\n ))").unwrap();
}

fn emit_branch(
    s: &mut String,
    name: &str,
    args: &[(&str, &str)],
    proof: &str,
    work: impl FnOnce(&mut Emit<'_>) -> String,
) {
    let signature = format!("({{{U} ({{{proof} 1}} *)}} *)");
    let mut inputs = args.to_vec();
    inputs.push(("pair", &signature));
    header(s, name, &inputs, OWN);
    s.push_str("  ([.pair] *.elim [ignored proofs.])\n  ([.proofs] *.elim [proof unused.])\n  ([.proof] unsafe.discard unit.elim)\n  ([.unused] unit.elim)\n");
    let mut e = Emit { s, next: 0 };
    let result = work(&mut e);
    writeln!(e.s, "  [.{result}]\n ))").unwrap();
}

pub(super) fn append_fp8(s: &mut String, cfg: &ModelConfig) {
    let hidden = cfg.hidden_size;
    let intermediate = cfg.intermediate_size;
    let query = cfg.query_size();
    let kv = cfg.key_value_size();
    let heads = cfg.num_attention_heads;
    let source = include_str!("../catena/qwen3_fp8.hex")
        .replace("stdlib.qwen35.dense.project ", "lfm3.project ")
        .replace(
            "stdlib.qwen35.dense.projection.activate ",
            "stdlib.lfm3.fp8.activate ",
        );
    crate::qwen::fused::append_hex(s, &source);
    header(
        s,
        "stdlib.lfm3.fp8.activate",
        &[("gate", OWN), ("up", OWN)],
        OWN,
    );
    let mut e = Emit { s, next: 0 };
    let count = e.op(&["gate"], "stdlib.models.memory.own-count-bf16");
    let result = e.element(&["gate", "up"], "swiglu", &count);
    let result = e.free("gate", &result, "bf16");
    writeln!(e.s, "  [.{result}]\n ))").unwrap();
    for (name, features, outputs) in [
        ("attention-out", query, hidden),
        ("down", intermediate, hidden),
    ] {
        batch_dispatch(
            s,
            &format!("lfm3.fp8.{name}"),
            &[
                ("input", OWN),
                ("weight", REF),
                ("weight-fp8", REF),
                ("weight-scales", REF),
            ],
            &c(features),
            |e| {
                let quant = quantize(e);
                let result = quant.project(e, "weight", [&c(features), &c(outputs)]);
                quant.release(e, &result)
            },
            |e| e.project("input", "weight", features, outputs),
        );
    }
    batch_dispatch(
        s,
        "lfm3.fp8.gate",
        &[
            ("input", OWN),
            ("gate", REF),
            ("up", REF),
            ("rows", U),
            ("gate-fp8", REF),
            ("gate-scales", REF),
            ("up-fp8", REF),
            ("up-scales", REF),
            ("features", U),
            ("outputs", U),
        ],
        "rows",
        |e| {
            let quant = quantize(e);
            let result = e.op(
                &[
                    "input",
                    &quant.data,
                    &quant.scales,
                    "gate",
                    "gate-fp8",
                    "gate-scales",
                    "features",
                    "outputs",
                    "up",
                    "up-fp8",
                    "up-scales",
                ],
                "stdlib.qwen3.fp8.project-gate",
            );
            quant.release(e, &result)
        },
        |e| e.op(&["input", "gate", "up", "rows"], "lfm3.gate"),
    );
    batch_dispatch(
        s,
        "lfm3.fp8.qkvg",
        &[
            ("input", OWN),
            ("q", REF),
            ("k", REF),
            ("v", REF),
            ("gate", REF),
            ("rows", U),
            ("q-fp8", REF),
            ("q-scales", REF),
            ("k-fp8", REF),
            ("k-scales", REF),
            ("v-fp8", REF),
            ("v-scales", REF),
        ],
        "rows",
        |e| {
            let quant = quantize(e);
            let parts = [("q", query), ("k", kv), ("v", kv)]
                .map(|(name, outputs)| quant.project(e, name, [&c(hidden), &c(outputs)]));
            let gate = e.project("input", "gate", hidden, heads);
            let count = e.op(
                &["rows", &c(query + 2 * kv + heads)],
                "stdlib.models.memory.u64.mul",
            );
            let mut result = e.element(
                &[&parts[0], &parts[1], &parts[2], &gate],
                "pack-qkvg",
                &count,
            );
            for part in parts.iter().chain([&gate]) {
                result = e.free(part, &result, "bf16");
            }
            quant.release(e, &result)
        },
        |e| e.op(&["input", "q", "k", "v", "gate", "rows"], "lfm3.qkvg"),
    );
}
