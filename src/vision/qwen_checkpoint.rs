//! Map the embedded Hugging Face Qwen vision tower to the shared Catena vision ABI.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use catena_lang::runtime::{MemOwn, Runtime};
use serde::Deserialize;

use crate::{hfhub::read_json, weights::Weights};

use super::{ImageResize, VisionConfig, VisionKind};

#[derive(Deserialize)]
struct VisionMetadata {
    hidden_size: usize,
    intermediate_size: usize,
    out_hidden_size: usize,
    depth: usize,
    num_heads: usize,
    in_channels: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    num_position_embeddings: usize,
    hidden_act: String,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
}

#[derive(Deserialize)]
struct ImageMetadata {
    size: PixelLimits,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
}

#[derive(Deserialize)]
struct PixelLimits {
    shortest_edge: usize,
    longest_edge: usize,
}

pub(crate) fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("visual.")
}

pub(super) fn config(path: &Path) -> Result<VisionConfig> {
    let dir = path.parent().context("missing checkpoint directory")?;
    let root: serde_json::Value = read_json(dir.join("config.json"))?;
    let vision: VisionMetadata = serde_json::from_value(root["vision_config"].clone())
        .context("reading Qwen vision_config")?;
    let processor: ImageMetadata = read_json(dir.join("preprocessor_config.json"))?;
    ensure!(
        root["language_model_only"] != true
            && vision.deepstack_visual_indexes.is_empty()
            && vision.in_channels == 3
            && vision.temporal_patch_size == 2
            && vision.hidden_act == "gelu_pytorch_tanh",
        "unsupported Qwen vision tower"
    );
    ensure!(
        processor.patch_size == vision.patch_size
            && processor.temporal_patch_size == vision.temporal_patch_size
            && processor.merge_size == vision.spatial_merge_size,
        "Qwen image processor and vision tower disagree on patch layout"
    );
    let side = vision.num_position_embeddings.isqrt();
    ensure!(
        side * side == vision.num_position_embeddings,
        "invalid Qwen position grid"
    );
    let config = VisionConfig {
        kind: VisionKind::Qwen35,
        resize: ImageResize::PillowBicubic,
        kv_heads: vision.num_heads,
        conv_layers: vec![],
        rope_theta: 10_000.0,
        hidden_size: vision.hidden_size,
        intermediate_size: vision.intermediate_size,
        output_size: vision.out_hidden_size,
        layers: vision.depth,
        heads: vision.num_heads,
        patch_size: vision.patch_size,
        merge_size: vision.spatial_merge_size,
        position_side: side,
        eps: 1e-6,
        min_pixels: processor.size.shortest_edge,
        max_pixels: processor.size.longest_edge,
        mean: processor.image_mean,
        std: processor.image_std,
    };
    config.validate()?;
    ensure!(
        matches!(config.hidden_size / config.heads, 64 | 72)
            && config.hidden_size.is_multiple_of(32)
            && config.output_size.is_multiple_of(32)
            && (3 * config.patch_size * config.patch_size).is_multiple_of(32),
        "unsupported Qwen vision matrix dimensions"
    );
    let text = root.get("text_config").unwrap_or(&root);
    ensure!(
        text["hidden_size"].as_u64() == Some(config.output_size as u64),
        "vision projector output width does not match the text model"
    );
    Ok(config)
}

pub(super) struct Binding {
    pub name: String,
    source: String,
    shape: Vec<usize>,
}

pub(super) fn bindings(config: &VisionConfig) -> Vec<Binding> {
    let h = config.hidden_size;
    let f = config.intermediate_size;
    let p = config.patch_size;
    let merged = h * 4;
    let mut bindings = vec![];
    let mut tensor = |name: &str, source: &str, shape| {
        bindings.push(Binding {
            name: name.into(),
            source: source.into(),
            shape,
        });
    };
    for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        tensor(name, "patch_embed.proj.weight", vec![h, 3, 2, p, p]);
    }
    tensor("v.patch_embd.bias", "patch_embed.proj.bias", vec![h]);
    tensor(
        "v.position_embd.weight",
        "pos_embed.weight",
        vec![config.position_side.pow(2), h],
    );
    let mut layer = |name: &str, source: &str, shape: Vec<usize>| {
        let out = shape[0];
        tensor(
            &format!("{name}.weight"),
            &format!("{source}.weight"),
            shape,
        );
        tensor(
            &format!("{name}.bias"),
            &format!("{source}.bias"),
            vec![out],
        );
    };
    layer("v.post_ln", "merger.norm", vec![h]);
    layer("mm.0", "merger.linear_fc1", vec![merged, merged]);
    layer(
        "mm.2",
        "merger.linear_fc2",
        vec![config.output_size, merged],
    );
    for i in 0..config.layers {
        for (name, source, shape) in [
            ("ln1", "norm1", vec![h]),
            ("ln2", "norm2", vec![h]),
            ("attn_qkv", "attn.qkv", vec![3 * h, h]),
            ("attn_out", "attn.proj", vec![h, h]),
            ("ffn_up", "mlp.linear_fc1", vec![f, h]),
            ("ffn_down", "mlp.linear_fc2", vec![h, f]),
        ] {
            layer(
                &format!("v.blk.{i}.{name}"),
                &format!("blocks.{i}.{source}"),
                shape,
            );
        }
    }
    bindings
}

pub(super) fn load_weights(
    path: &Path,
    config: &VisionConfig,
    padded_ff: usize,
    bindings: &[Binding],
    runtime: &Runtime,
) -> Result<Vec<MemOwn>> {
    let weights = Weights::open_selected(path, &is_vision_tensor)?;
    let prefix = if weights
        .tensors
        .contains_key("model.visual.patch_embed.proj.weight")
    {
        "model.visual."
    } else {
        "visual."
    };
    let p = config.patch_size.pow(2);
    bindings
        .iter()
        .map(|binding| {
            let source = format!("{prefix}{}", binding.source);
            weights.validate(&source, &binding.shape)?;
            let mut values = weights.host_f32(&source)?;
            if binding.source == "patch_embed.proj.weight" {
                let plane = usize::from(binding.name.ends_with(".1")) * p;
                values = values
                    .chunks_exact(2 * p)
                    .flat_map(|channel| channel[plane..plane + p].iter().copied())
                    .collect();
            } else if binding.name.contains(".ffn_up.") {
                values.resize(padded_ff * binding.shape.get(1).copied().unwrap_or(1), 0.);
            } else if binding.name.ends_with(".ffn_down.weight")
                && padded_ff != config.intermediate_size
            {
                let mut padded = vec![0.; config.hidden_size * padded_ff];
                for (dst, src) in padded
                    .chunks_exact_mut(padded_ff)
                    .zip(values.chunks_exact(config.intermediate_size))
                {
                    dst[..src.len()].copy_from_slice(src);
                }
                values = padded;
            }
            Ok(runtime.mem_f32(&values)?)
        })
        .collect()
}
