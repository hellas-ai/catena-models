//! Qwen4 text graph composition using the common hybrid attention and MoE kernels.
use super::{
    qwen35::{WmmaStages, finish, free, prefill},
    *,
};
use crate::spec::LayerType;
use anyhow::Context;
use std::collections::BTreeMap;

const MEMORY: &str = "stdlib.models.memory.";

fn weight(prefix: &str, suffix: &str) -> String {
    format!("{prefix}.{suffix}")
}

pub(super) fn append(
    s: &mut String,
    config: &ModelConfig,
    wmma: WmmaStages,
    positioned: bool,
) -> Result<()> {
    let q = config.qwen4.as_ref().context("missing Qwen4 metadata")?;
    let specs = weight_specs(config)?;
    let mut kernels = include_str!("../catena/qwen4.hex").to_owned();
    let batched_sparse = wmma.attention
        && !wmma.exact_context
        && !wmma.safe_scores
        && q.indexer_budget / q.indexer_compress_ratio >= 256;
    if batched_sparse {
        kernels.push_str(include_str!("../catena/qwen4_sparse_prefill.hex"));
        kernels.push_str(&masked_attention_source());
    }
    let attention = if wmma.safe_scores {
        "stdlib.qwen35.wmma.attention.run-safe"
    } else if wmma.exact_context {
        "stdlib.qwen35.wmma.attention.run-exact"
    } else if wmma.attention {
        "stdlib.qwen35.wmma.attention.run"
    } else {
        "stdlib.qwen35.batch.staged"
    };
    let project = if wmma.projections {
        "stdlib.qwen35.batch.wmma-project"
    } else {
        "stdlib.qwen35.batch.project"
    };
    let moe = if wmma.safe_experts {
        "stdlib.qwen35.wmma.moe.ffn-safe"
    } else if wmma.exact_gate {
        "stdlib.qwen35.wmma.moe.ffn-exact"
    } else if wmma.experts {
        "stdlib.qwen35.wmma.moe.ffn"
    } else {
        "stdlib.qwen35.batch.moe.ffn"
    };
    let hidden = config.hidden_size;
    let wide = q.hc_count * hidden;
    let full_layers = config.num_layers / config.full_attention_interval.unwrap();
    let ple_history = (q.ple_conv_kernel_size - 1) * q.ngram_size;
    let ple_elements = q
        .ple_layer(config.num_layers)
        .map_or(0, |_| wide * ple_history);
    for (name, value) in [
        ("HIDDEN", hidden),
        ("WIDE", wide),
        ("RANK", q.hc_lowrank),
        ("KV_STRIDE", config.kv_cache_elements_per_token()?),
        (
            "CONV_ELEMENTS",
            config.num_layers
                * config.linear_qkv_size().unwrap()
                * (config.linear_conv_kernel.unwrap() - 1),
        ),
        ("ROPE_DIM", config.rope_dimension_count),
        ("ROPE_HALF", config.rope_dimension_count / 2),
        ("INDEX_DIM", q.indexer_head_dim),
        ("INDEX_HEADS", q.indexer_n_heads),
        ("INDEX_QK", (q.indexer_n_heads + 1) * q.indexer_head_dim),
        ("INDEX_LAYERS", full_layers),
        ("INDEX_BUDGET", q.indexer_budget),
        ("INDEX_RATIO", q.indexer_compress_ratio),
        ("INDEX_BLOCKS", q.indexer_budget / q.indexer_compress_ratio),
        ("FULL_INTERVAL", config.full_attention_interval.unwrap()),
        ("QUERY", config.query_size()),
        ("QUERY_SIZE", config.query_size()),
        ("QUERY_HEADS", config.num_attention_heads),
        ("QUERY_GATE", 2 * config.query_size()),
        ("KV", config.key_value_size()),
        ("PLE_EMBED", q.ple_embed_dim),
        ("PLE_HISTORY", ple_history),
        ("PLE_ELEMENTS", ple_elements),
        ("PLE_TAPS", q.ple_conv_kernel_size),
        ("PLE_DILATION", q.ngram_size),
    ] {
        kernels = kernels.replace(&format!("{{{{{name}}}}}"), &format!("{value:016X}"));
    }
    for (name, value) in [
        ("EPS", config.rms_norm_eps),
        ("HIDDEN_F32", hidden as f32),
        ("HIDDEN_SCALE", (hidden as f32).sqrt().recip()),
        ("INDEX_SCALE", (q.indexer_head_dim as f32).sqrt().recip()),
        ("INDEX_INV_RATIO", (q.indexer_compress_ratio as f32).recip()),
        ("INDEX_WIDTH_F32", q.indexer_head_dim as f32),
    ] {
        kernels = kernels.replace(
            &format!("{{{{{name}}}}}"),
            &format!("{:08X}", value.to_bits()),
        );
    }
    s.push_str(
        &kernels
            .replace("{{PROJECT}}", "stdlib.qwen4.project")
            .replace("{{ATTENTION}}", "stdlib.qwen4.context"),
    );
    emit_positioning(s, config, positioned);
    emit_sparse_dispatch(s, batched_sparse, q.indexer_compress_ratio);
    emit_decode_dispatch(s, config, project, attention, moe);
    prefill::emit(s, config, "", "", wmma, positioned);
    emit_graph(s, config, &specs, positioned)
}

// Reuse the dense WMMA tile schedule, inserting the group mask before softmax.
fn masked_attention_source() -> String {
    let source = include_str!("../catena/qwen35_wmma_attention.hex");
    let start = source
        .find("(def program stdlib.qwen35.wmma.attention.tile :")
        .unwrap();
    let run = source
        .find("(def program stdlib.qwen35.wmma.attention.run :")
        .unwrap();
    let end = source
        .find("(def program stdlib.qwen35.wmma.attention.load-query-pair :")
        .unwrap();
    let mask_types = format!(" : {{{OWN} {U64} {U64} ");
    let tile = source[start..run]
        .replacen(
            "stdlib.qwen35.wmma.attention.tile",
            "stdlib.qwen4.masked-attention.tile",
            1,
        )
        .replacen(" : {", &mask_types, 1)
        .replacen("([query ", "([mask prefix groups query ", 1)
        .replace(
            "  ({[.v9] [.prob]",
            concat!(
                "  ({[.mask] [.prefix] [.groups] [.start] [.v0] [.v8] [.v3] [.v9]} ",
                "stdlib.qwen4.index.mask-scores [masked-scores.])\n",
                "  ({[.masked-scores] [.prob]",
            ),
        );
    let run = source[run..end]
        .replacen("stdlib.qwen35.wmma.attention.run", "stdlib.qwen4.masked-attention.run", 1)
        .replacen(" : {", &mask_types, 1)
        .replacen("([query ", "([mask prefix groups query ", 1)
        .replace(
            "{[.query] [.cache] [.qg] [.v8] [.v9] [.v1] [.start] [.key-base] [.value-base]} partial.stdlib.qwen35.wmma.attention.tile.9",
            "{[.mask] [.prefix] [.groups] [.query] [.cache] [.qg] [.v8] [.v9] [.v1] [.start] [.key-base] [.value-base]} partial.stdlib.qwen4.masked-attention.tile.12",
        );
    tile + &run
}

fn emit_sparse_dispatch(s: &mut String, batched: bool, ratio: usize) {
    let args = [
        ("query", OWN),
        ("cache", OWN),
        ("qg", OWN),
        ("start", U64),
        ("key-base", U64),
        ("value-base", U64),
        ("index-query", OWN),
        ("pooled-base", U64),
        ("rows", U64),
    ];
    let names = args.map(|(name, _)| name);
    let entry = "stdlib.qwen4.index.prefill-context";
    let reference = "stdlib.qwen4.index.row-context";
    if batched {
        let fast = format!("{entry}.yes");
        let slow = format!("{entry}.no");
        for (branch, enabled) in [(&fast, true), (&slow, false)] {
            let proof = if enabled {
                "({1 ({((master.predicate prop.IsTrue) |-) 1} *)} *)"
            } else {
                "({1 ({(({(master.predicate prop.IsTrue)} stdlib.prelude.prop.Not) |-) 1} *)} *)"
            };
            let mut input = args.to_vec();
            input.push(("pair", proof));
            header(s, branch, &input, OWN);
            s.push_str("  ([.pair] *.elim [unit proofs.])\n  ([.unit] unit.elim)\n  ([.proofs] *.elim [proof tail.])\n  ([.proof] unsafe.discard unit.elim)\n  ([.tail] unit.elim)\n");
            let target = if enabled {
                "stdlib.qwen4.index.batched-context"
            } else {
                reference
            };
            call(s, &names, target, "result");
            s.push_str("  [.result]");
            finish(s);
        }
        header(s, entry, &args, OWN);
        call(s, &["start", "rows"], &format!("{MEMORY}u64.add"), "total");
        // A 4096-pair sort reserves 32 KiB of shared memory per query.
        call(
            s,
            &["total", &c(4096 * ratio)],
            &format!("{MEMORY}u64.less_equal"),
            "fits",
        );
        call(
            s,
            &[&c(16), "rows"],
            &format!("{MEMORY}u64.less_equal"),
            "batch",
        );
        call(s, &["fits", "batch"], "stdlib.boolean.and", "enabled");
        s.push_str("  ({[.enabled] (unit.intro meta.master.predicate)} smolcat.value.named_at :.forget [condition.])\n");
        call(s, &names, &format!("partial.{fast}.{}", names.len()), "yes");
        call(s, &names, &format!("partial.{slow}.{}", names.len()), "no");
        s.push_str("  ({[.condition] (unit.intro) [.yes] [.no] (unit.intro)} core.if [result.])\n");
    } else {
        header(s, entry, &args, OWN);
        call(s, &names, reference, "result");
    }
    s.push_str("  [.result]");
    finish(s);
}

fn emit_positioning(s: &mut String, config: &ModelConfig, positioned: bool) {
    header(s, "stdlib.qwen4.position-base", &[("capacity", U64)], U64);
    if positioned {
        call(s, &["capacity"], "stdlib.qwen4.cache-count", "bf16-count");
        call(
            s,
            &["bf16-count", &c(3)],
            "stdlib.models.memory.u64.add",
            "padded",
        );
        call(
            s,
            &["padded", &c(4)],
            "stdlib.models.memory.u64.div",
            "offset",
        );
        s.push_str("  [.offset]");
    } else {
        s.push_str(&format!("  {}", c(0)));
    }
    finish(s);
    let args = [
        ("cache", OWN),
        ("position-base", U64),
        ("position", U64),
        ("frequency", U64),
    ];
    header(s, "stdlib.qwen4.rope-coordinate", &args, U64);
    if positioned {
        call(
            s,
            &["cache", "position-base", "position", "frequency"],
            "stdlib.qwen4.image-coordinate",
            "coordinate",
        );
        s.push_str("  [.coordinate]");
    } else {
        s.push_str("  [.position]");
    }
    finish(s);
    if positioned {
        let sections = config.mrope_sections;
        s.push_str(
            &include_str!("../catena/qwen4_image.hex")
                .replace("{{HEIGHT_END}}", &format!("{:016X}", sections[1] * 3))
                .replace("{{WIDTH_END}}", &format!("{:016X}", sections[2] * 3)),
        );
        s.push_str(include_str!("../catena/lfm3_multimodal.hex"));
        header(
            s,
            "qwen4.image-embedding",
            &[("tokens", REF), ("weight", REF)],
            OWN,
        );
        call(
            s,
            &["tokens", "weight", &c(0)],
            "stdlib.qwen35.prefill.embed",
            "embedding",
        );
        s.push_str("  [.embedding]");
        finish(s);
    }
}

fn emit_decode_dispatch(
    s: &mut String,
    config: &ModelConfig,
    project: &str,
    attention: &str,
    moe: &str,
) {
    // All paths share the hybrid cache. Dispatch only operators that benefit
    // from a single row, so prefill and decode never have to convert state.
    let project_args = [
        ("input", OWN),
        ("weight", REF),
        ("features", U64),
        ("outputs", U64),
    ];
    dispatch(
        s,
        "project",
        &project_args,
        "input",
        "features",
        |s, single| {
            call(
                s,
                &["input", "weight", "features", "outputs"],
                if single {
                    "qwen3.fused.project"
                } else {
                    project
                },
                "result",
            );
        },
    );
    let context_args = [
        ("query", OWN),
        ("cache", OWN),
        ("qg", OWN),
        ("start", U64),
        ("key-base", U64),
        ("value-base", U64),
    ];
    dispatch(
        s,
        "context",
        &context_args,
        "query",
        &c(config.query_size()),
        |s, single| {
            if single {
                call(s, &["start", &c(1)], &format!("{MEMORY}u64.add"), "keys");
                call(
                    s,
                    &["query", "cache", "qg", "keys", "key-base", "value-base"],
                    "qwen35.online",
                    "result",
                );
            } else {
                call(
                    s,
                    &["query", "cache", "qg", "start", "key-base", "value-base"],
                    attention,
                    "result",
                );
            }
        },
    );
    let weights = [
        "router",
        "gate",
        "up",
        "down",
        "shared-router",
        "shared-gate",
        "shared-up",
        "shared-down",
    ];
    let mut moe_args = vec![("input", OWN), ("workspace", OWN), ("zero", OWN)];
    moe_args.extend(weights.into_iter().map(|name| (name, REF)));
    dispatch(
        s,
        "moe",
        &moe_args,
        "input",
        &c(config.hidden_size),
        |s, single| {
            if single {
                call(
                    s,
                    &["input", "router", "shared-router", "workspace"],
                    "qwen35.moe.router",
                    "routed",
                );
                call(s, &["routed"], "qwen35.moe.select", "selected");
                call(
                    s,
                    &[
                        "input",
                        "gate",
                        "up",
                        "shared-gate",
                        "shared-up",
                        "selected",
                    ],
                    "qwen35.moe.gate",
                    "active",
                );
                call(
                    s,
                    &["active", "down", "shared-down", "zero"],
                    "qwen35.moe.down",
                    "down-output",
                );
                free(s, "input", "down-output", "result");
            } else {
                call(
                    s,
                    &["input"],
                    &format!("{MEMORY}own-count-bf16"),
                    "elements",
                );
                call(s, &["elements"], "stdlib.qwen3.state-zero-bf16", "zeros");
                let mut args = vec!["input", "zeros"];
                args.extend(weights);
                call(s, &args, moe, "result");
            }
        },
    );
}

// Branches return one activation. Any workspace is retained by the caller.
fn dispatch(
    s: &mut String,
    name: &str,
    args: &[(&str, &str)],
    input: &str,
    row_width: &str,
    emit: impl Fn(&mut String, bool),
) {
    let name = format!("stdlib.qwen4.{name}");
    for (branch, proof) in [
        ("one", "((master.predicate prop.IsTrue) |-)"),
        (
            "many",
            "(({(master.predicate prop.IsTrue)} stdlib.prelude.prop.Not) |-)",
        ),
    ] {
        let pair = format!("({{1 ({{{proof} 1}} *)}} *)");
        let mut signature = args.to_vec();
        signature.push(("pair", &pair));
        header(s, &format!("{name}.{branch}"), &signature, OWN);
        branch_prefix(s);
        s.push_str("  ([.state] unit.elim)\n");
        emit(s, branch == "one");
        s.push_str("  [.result]");
        finish(s);
    }
    header(s, &name, args, OWN);
    call(s, &[input], &format!("{MEMORY}own-count-bf16"), "elements");
    call(
        s,
        &["elements", row_width],
        &format!("{MEMORY}u64.equal"),
        "single",
    );
    s.push_str("  ({[.single] (unit.intro meta.master.predicate)} smolcat.value.named_at :.forget [condition.])\n");
    let operands = args.iter().map(|(name, _)| *name).collect::<Vec<_>>();
    for branch in ["one", "many"] {
        call(
            s,
            &operands,
            &format!("partial.{name}.{branch}.{}", args.len()),
            branch,
        );
    }
    call(
        s,
        &["condition", "(unit.intro)", "one", "many", "(unit.intro)"],
        "core.if",
        "result",
    );
    s.push_str("  [.result]");
    finish(s);
}

const MIXER: [&str; 3] = [
    "hc_norm.weight",
    "input_mix_weight_down.weight",
    "input_mix_weight_up.weight",
];
const PLE: [&str; 6] = [
    "key_proj.weight",
    "value_proj.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
    "conv1d.weight",
];
const PLE_PARAMS: [&str; 6] = [
    "ple-key",
    "ple-value",
    "ple-key-norm",
    "ple-query-norm",
    "ple-conv-norm",
    "ple-conv",
];
const INDEXER: [&str; 3] = [
    "index_qk_proj.weight",
    "q_layernorm.weight",
    "k_layernorm.weight",
];
const OPTIONS: [(&str, &str); 3] = [("capacity", U64), ("start", U64), ("sequence", U64)];

fn group<'a>(specs: &'a [crate::spec::TensorSpec], prefix: &str) -> impl Iterator<Item = &'a str> {
    let prefix = prefix.to_owned();
    specs
        .iter()
        .filter(move |spec| spec.name.starts_with(&prefix))
        .map(|spec| spec.name.as_str())
}

fn mixer(prefix: &str, inject: bool) -> Vec<String> {
    MIXER
        .into_iter()
        .chain(inject.then_some("block_inject_weight.weight"))
        .map(|name| weight(prefix, name))
        .collect()
}

fn emit_graph(
    s: &mut String,
    config: &ModelConfig,
    specs: &[crate::spec::TensorSpec],
    positioned: bool,
) -> Result<()> {
    use super::qwen35::{FOLDED, TRIPLE, fold_prefix, names, selector};

    let bindings: BTreeMap<_, _> = specs
        .iter()
        .enumerate()
        .map(|(i, spec)| (spec.name.as_str(), format!("w{i}")))
        .collect();
    let vars: Vec<_> = (0..specs.len()).map(|i| format!("w{i}")).collect();
    let ple = config.qwen4.as_ref().unwrap().ple_layer(config.num_layers);
    let mut layers = [Vec::new(), Vec::new()];
    let mut weight_groups = Vec::new();
    for layer in 0..config.num_layers {
        let prefix = format!("model.layers.{layer}");
        let full = config.layer_type(layer) == LayerType::FullAttention;
        layers[usize::from(full)].push(layer);
        let attn_prefix = if full { "self_attn" } else { "linear_attn" };
        let mut attention = group(specs, &format!("{prefix}.{attn_prefix}."))
            .filter(|name| !name.contains(".indexer."))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if full {
            attention
                .extend(INDEXER.map(|name| weight(&format!("{prefix}.self_attn.indexer"), name)));
        }
        let attention_count = attention.len();
        let mut weights = attention;
        weights.extend(group(specs, &format!("{prefix}.mlp.")).map(str::to_owned));
        weights.extend(mixer(&format!("{prefix}.attn_hyper_connection"), true));
        weights.extend(mixer(&format!("{prefix}.mlp_hyper_connection"), true));
        weight_groups.push((attention_count, weights));
    }

    let mut trees = [String::new(), String::new()];
    for (index, kind) in ["linear", "full"].into_iter().enumerate() {
        let Some(&first) = layers[index].first() else {
            continue;
        };
        let (attention_count, weights) = &weight_groups[first];
        let group = nested_product(&vec![REF.to_owned(); weights.len()]);
        let tree = nested_product(&vec![group.clone(); layers[index].len()]);
        selector(s, &layers[index], &group, &tree, kind);
        emit_layer(s, &group, *attention_count, kind);
        trees[index] = tree;
    }

    if let Some(ple_layer) = ple {
        emit_ple(s, ple_layer);
    }
    let mut captures = vec![("linear-weights", trees[0].as_str())];
    if !layers[1].is_empty() {
        captures.push(("full-weights", trees[1].as_str()));
    }
    captures.extend(OPTIONS);
    captures.push(("zero", OWN));
    if ple.is_some() {
        captures.push(("ngrams", REF));
        captures.extend(PLE_PARAMS.into_iter().map(|name| (name, REF)));
    }
    let capture_names = captures.iter().map(|(name, _)| *name).collect::<Vec<_>>();
    captures.push(("pair", FOLDED));
    header(
        s,
        "stdlib.qwen4.layer.fold",
        &captures,
        &format!("({{{TRIPLE} (prop.Truth |-)}} *)"),
    );
    fold_prefix(s);
    s.push_str("  ([.index-value] stdlib.models.memory.u32.to-u64 [layer.])\n");
    let state = if ple.is_some() {
        let mut args = vec!["state", "layer", "capacity", "start", "sequence", "ngrams"];
        args.extend(PLE_PARAMS);
        call(s, &args, "stdlib.qwen4.ple-on-layer", "input");
        "input"
    } else {
        "state"
    };
    call(
        s,
        &["linear-weights", "index-value"],
        "stdlib.qwen35.linear-weights",
        "linear-selected",
    );
    let layer_args = ["capacity", "start", "sequence", "layer", "zero"];
    if layers[1].is_empty() {
        let mut args = vec!["linear-selected"];
        args.extend(layer_args);
        args.push(state);
        call(s, &args, "stdlib.qwen4.linear", "result");
    } else {
        call(
            s,
            &["full-weights", "index-value"],
            "stdlib.qwen35.full-weights",
            "full-selected",
        );
        call(s, &["layer", &c(1)], &format!("{MEMORY}u64.add"), "ordinal");
        call(
            s,
            &["ordinal", &c(config.full_attention_interval.unwrap())],
            &format!("{MEMORY}u64.rem"),
            "interval-remainder",
        );
        call(
            s,
            &["interval-remainder", &c(0)],
            &format!("{MEMORY}u64.equal"),
            "is-full",
        );
        s.push_str("  ({[.is-full] (unit.intro meta.master.predicate)} smolcat.value.named_at :.forget [is-full-proof.])\n");
        for kind in ["full", "linear"] {
            let selected = format!("{kind}-selected");
            let mut args = vec![selected.as_str()];
            args.extend(layer_args);
            call(
                s,
                &args,
                &format!("partial.stdlib.qwen4.{kind}-branch.6"),
                &format!("{kind}-branch"),
            );
        }
        call(
            s,
            &[
                "is-full-proof",
                state,
                "full-branch",
                "linear-branch",
                "(unit.intro)",
            ],
            "core.if",
            "result",
        );
    }
    s.push_str("  ({[.result] [.truth]} *.intro)");
    finish(s);

    let mut input = vec![
        ("tokens", REF),
        ("cache", OWN),
        ("shadow", OWN),
        ("zero", OWN),
    ];
    if positioned {
        input.extend([("positions", REF), ("embedding", OWN)]);
    }
    input.extend([("capacity", U64), ("start", U64)]);
    input.extend(vars.iter().map(|name| (name.as_str(), REF)));
    if ple.is_some() {
        input.push(("ngrams", REF));
    }
    header(s, "qwen3", &input, &format!("{{{}}}", [OWN; 5].join(" ")));
    call(
        s,
        &["tokens"],
        &format!("{MEMORY}ref-count-u64"),
        "sequence",
    );
    let cache = if positioned {
        call(
            s,
            &["positions", "capacity", "start", "cache"],
            "stdlib.qwen4.append-positions",
            "positioned-cache",
        );
        "positioned-cache"
    } else {
        call(
            s,
            &["tokens", &bindings["model.embed_tokens.weight"], &c(0)],
            "stdlib.qwen35.prefill.embed",
            "embedding",
        );
        "cache"
    };
    call(s, &["embedding"], "stdlib.qwen4.repeat", "wide-embedding");
    free(s, "embedding", "wide-embedding", "residual");
    pack(s, &names(&[cache, "shadow", "residual"]), "initial-state");
    for (layer, (_, weights)) in weight_groups.iter().enumerate() {
        let weights = weights
            .iter()
            .map(|name| bindings[name.as_str()].clone())
            .collect::<Vec<_>>();
        pack(s, &weights, &format!("group{layer}"));
    }
    for (kind, layers) in ["linear", "full"].into_iter().zip(&layers) {
        if !layers.is_empty() {
            let groups = layers
                .iter()
                .map(|layer| format!("group{layer}"))
                .collect::<Vec<_>>();
            pack(s, &groups, &format!("{kind}-weights"));
        }
    }
    let ple_bindings = ple.map(|layer| PLE.map(|name| format!("model.layers.{layer}.ple.{name}")));
    let mut args = capture_names;
    if let Some(ref names) = ple_bindings {
        let offset = args.len() - names.len();
        for (binding, name) in args[offset..].iter_mut().zip(names) {
            *binding = bindings[name.as_str()].as_str();
        }
    }
    call(
        s,
        &args,
        &format!("partial.stdlib.qwen4.layer.fold.{}", args.len()),
        "callback",
    );
    writeln!(
        s,
        "  ({{(const.u32.0x{:08X}) (unit.intro meta.master.end32)}} smolcat.value.named_at [end.])",
        config.num_layers
    )
    .unwrap();
    s.push_str("  ({[.end] [.initial-state] [.callback] core.truth} core.fold.bounded [decoded proof.])\n  ([.proof] unsafe.discard unit.elim)\n");
    unpack(
        s,
        "decoded",
        &names(&["final-cache", "final-shadow", "wide-final"]),
    );

    call(
        s,
        &["wide-final", "sequence"],
        "stdlib.qwen4.last-wide",
        "last-wide",
    );
    free(s, "wide-final", "last-wide", "last");
    let mixer = mixer("model.hyper_connection_mixer", false);
    let mut args = vec!["last"];
    args.extend(mixer.iter().map(|name| bindings[name.as_str()].as_str()));
    call(s, &args, "stdlib.qwen4.mix", "final-hidden");
    free(s, "last", "final-hidden", "head-input");
    call(
        s,
        &[
            "head-input",
            &bindings["lm_head.weight"],
            &c(config.hidden_size),
            &c(config.vocabulary_size),
        ],
        "qwen3.fused.project",
        "logits",
    );
    free(s, "head-input", "logits", "logits-final");
    call(s, &["logits-final"], "qwen3.fused.argmax", "token");
    s.push_str("  {[.final-cache] [.final-shadow] [.zero] [.logits-final] [.token]}");
    finish(s);
    Ok(())
}

fn emit_layer(s: &mut String, group: &str, attention_count: usize, kind: &str) {
    use super::qwen35::{TRIPLE, names};
    let mut args = vec![("weights", group)];
    args.extend(OPTIONS);
    args.extend([("layer", U64), ("zero", OWN), ("state", TRIPLE)]);
    header(s, &format!("stdlib.qwen4.{kind}"), &args, TRIPLE);
    unpack(s, "state", &names(&["cache", "shadow", "residual"]));
    let ws = (0..attention_count + 16)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>();
    let ffn_end = attention_count + 8;
    unpack(s, "weights", &ws);
    pack(s, &ws[..attention_count], "attn-weights");
    let residual_mix = |s: &mut String, input, start, result| {
        let mut args = vec![input];
        args.extend(ws[start..start + 4].iter().map(String::as_str));
        call(s, &args, "stdlib.qwen4.mix-inject", result);
    };
    residual_mix(s, "residual", ffn_end, "attn-input attn-gain");
    pack(s, &names(&["cache", "shadow", "attn-input"]), "attn-state");
    call(
        s,
        &[
            "attn-weights",
            "capacity",
            "start",
            "layer",
            "sequence",
            "attn-state",
        ],
        &format!("stdlib.qwen35.batch.{kind}"),
        "attn-result",
    );
    unpack(
        s,
        "attn-result",
        &names(&["cache-out", "shadow-out", "attention"]),
    );
    call(
        s,
        &["residual", "attention", "attn-gain"],
        "stdlib.qwen4.inject",
        "after-attn",
    );
    free_many(
        s,
        &["residual", "attention", "attn-gain"],
        "after-attn",
        "mlp-residual",
    );
    residual_mix(s, "mlp-residual", ffn_end + 4, "ffn-input ffn-gain");
    let mut operands = vec!["ffn-input", "shadow-out", "zero"];
    operands.extend(ws[attention_count..ffn_end].iter().map(String::as_str));
    call(s, &operands, "stdlib.qwen4.moe", "ffn-output");
    call(
        s,
        &["mlp-residual", "ffn-output", "ffn-gain"],
        "stdlib.qwen4.inject",
        "combined",
    );
    free_many(
        s,
        &["mlp-residual", "ffn-output", "ffn-gain"],
        "combined",
        "output",
    );
    s.push_str("  ([.output] meta.master.complete-own [ready phase.])\n  ({[.shadow-out] [.phase]} meta.master.after-own [shadow-ready.])\n");
    pack(s, &names(&["cache-out", "shadow-ready", "ready"]), "result");
    s.push_str("  [.result]");
    finish(s);

    let proof = if kind == "full" {
        "((master.predicate prop.IsTrue) |-)"
    } else {
        "(({(master.predicate prop.IsTrue)} stdlib.prelude.prop.Not) |-)"
    };
    let pair = format!("({{{TRIPLE} ({{{proof} 1}} *)}} *)");
    args.pop();
    args.push(("pair", &pair));
    header(s, &format!("stdlib.qwen4.{kind}-branch"), &args, TRIPLE);
    branch_prefix(s);
    call(
        s,
        &[
            "weights", "capacity", "start", "sequence", "layer", "zero", "state",
        ],
        &format!("stdlib.qwen4.{kind}"),
        "result",
    );
    s.push_str("  [.result]");
    finish(s);
}

fn branch_prefix(s: &mut String) {
    s.push_str("  ([.pair] *.elim [state proofs.])\n  ([.proofs] *.elim [proof unit.])\n  ([.proof] unsafe.discard unit.elim)\n  ([.unit] unit.elim)\n");
}

fn emit_ple(s: &mut String, layer: usize) {
    use super::qwen35::{TRIPLE, names};
    let mut args = OPTIONS.to_vec();
    args.push(("ngrams", REF));
    args.extend(PLE_PARAMS.into_iter().map(|name| (name, REF)));
    let captures = args.iter().map(|(name, _)| *name).collect::<Vec<_>>();
    for kind in ["yes", "no"] {
        let proof = if kind == "yes" {
            "((master.predicate prop.IsTrue) |-)"
        } else {
            "(({(master.predicate prop.IsTrue)} stdlib.prelude.prop.Not) |-)"
        };
        let pair = format!("({{{TRIPLE} ({{{proof} 1}} *)}} *)");
        let mut args = args.clone();
        args.push(("pair", &pair));
        header(s, &format!("stdlib.qwen4.ple-{kind}"), &args, TRIPLE);
        branch_prefix(s);
        if kind == "yes" {
            unpack(s, "state", &names(&["cache", "shadow", "residual"]));
            let mut args = vec![
                "residual", "ngrams", "cache", "capacity", "start", "sequence",
            ];
            args.extend(PLE_PARAMS);
            call(s, &args, "stdlib.qwen4.ple", "mixed next-cache");
            free(s, "residual", "mixed", "output");
            pack(s, &names(&["next-cache", "shadow", "output"]), "state-out");
            s.push_str("  [.state-out]");
        } else {
            s.push_str("  [.state]");
        }
        finish(s);
    }
    let mut signature = vec![("state", TRIPLE), ("layer", U64)];
    signature.extend(args);
    header(s, "stdlib.qwen4.ple-on-layer", &signature, TRIPLE);
    call(
        s,
        &["layer", &c(layer)],
        &format!("{MEMORY}u64.equal"),
        "has-ple",
    );
    s.push_str("  ({[.has-ple] (unit.intro meta.master.predicate)} smolcat.value.named_at :.forget [condition.])\n");
    for kind in ["yes", "no"] {
        call(
            s,
            &captures,
            &format!("partial.stdlib.qwen4.ple-{kind}.{}", captures.len()),
            kind,
        );
    }
    call(
        s,
        &["condition", "state", "yes", "no", "(unit.intro)"],
        "core.if",
        "result",
    );
    s.push_str("  [.result]");
    finish(s);
}

fn free_many(s: &mut String, old: &[&str], after: &str, output: &str) {
    let mut prev = after.to_owned();
    for (i, source) in old.iter().enumerate() {
        let next = if i + 1 == old.len() {
            output.to_owned()
        } else {
            format!("{output}-free{i}")
        };
        free(s, source, &prev, &next);
        prev = next;
    }
}
