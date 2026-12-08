use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use catena_lang::runtime::{MemOwn, Runtime};
use serde_json::Value;

use super::{ImageResize, VisionConfig, VisionKind};
use crate::{
    hfhub::read_json,
    lfm3_checkpoint::{float, unsigned},
    weights::Weights,
};

pub(super) fn config(path: &Path) -> Result<VisionConfig> {
    let root: Value = read_json(path.with_file_name("config.json"))?;
    ensure!(
        root["model_type"] == "lfm3_vl",
        "image inputs require LFM3-VL safetensors"
    );
    let vision = &root["vision_config"];
    let processor: Value = read_json(path.with_file_name("processor_config.json"))?;
    let image = &processor["image_processor"];
    let hidden_size = unsigned(vision, "hidden_size")?;
    let patch_size = unsigned(vision, "patch_size")?;
    let merge_size = unsigned(vision, "spatial_merge_size")?;
    ensure!(
        vision["model_type"] == "lfm3_vl_vision"
            && vision["temporal_patch_size"] == 2
            && vision["conv_kernel_size"] == 3
            && vision["in_channels"] == 3
            && root["downsample_factor"] == 2
            && root["projector_hidden_act"] == "gelu"
            && root["projector_bias"] == true
            && float(&root, "projector_layer_norm_eps")? == 1e-6
            && hidden_size.checked_mul(4) == Some(unsigned(&root, "projector_hidden_size")?)
            && image["patch_size"] == patch_size
            && image["merge_size"] == merge_size
            && image["resample"] == 3
            && image["rescale_factor"] == 1.0 / 255.0,
        "unsupported LFM3-VL projector or image processor"
    );
    let layers = unsigned(vision, "num_hidden_layers")?;
    let layer_types = vision["layer_types"]
        .as_array()
        .context("missing LFM3 vision layer schedule")?;
    ensure!(
        layer_types.len() == layers,
        "incorrect LFM3 vision layer count"
    );
    let mut conv_layers = Vec::new();
    for (i, t) in layer_types.iter().enumerate() {
        match t.as_str() {
            Some("conv") => conv_layers.push(i),
            Some("full_attention") => (),
            _ => bail!("unsupported LFM3 vision layer type {t}"),
        }
    }
    let factor = patch_size
        .checked_mul(merge_size)
        .context("vision block size overflow")?;
    let max_pixels = factor
        .checked_mul(factor)
        .and_then(|n| n.checked_mul(4096))
        .context("vision pixel limit overflow")?;
    Ok(VisionConfig {
        kind: VisionKind::Lfm3,
        resize: ImageResize::TorchBicubic,
        kv_heads: unsigned(vision, "num_key_value_heads")?,
        conv_layers,
        rope_theta: float(&vision["rope_parameters"], "rope_theta")?,
        hidden_size,
        intermediate_size: unsigned(vision, "intermediate_size")?,
        output_size: unsigned(&root["text_config"], "hidden_size")?,
        layers,
        heads: unsigned(vision, "num_attention_heads")?,
        patch_size,
        merge_size,
        position_side: 1, // LFM3 uses axial RoPE without a learned position grid.
        eps: float(vision, "norm_eps")?,
        min_pixels: unsigned(&image["size"], "shortest_edge")?,
        max_pixels: max_pixels.min(unsigned(&image["size"], "longest_edge")?),
        mean: serde_json::from_value(image["image_mean"].clone()).context("invalid image mean")?,
        std: serde_json::from_value(image["image_std"].clone())
            .context("invalid image standard deviation")?,
    })
}

pub(super) fn load_weights(
    path: &Path,
    shapes: &[(String, Vec<usize>)],
    runtime: &Runtime,
) -> Result<Vec<MemOwn>> {
    let weights = Weights::open_selected(path, &|name| {
        name.starts_with("model.vision_tower.") || name.starts_with("model.multi_modal_projector.")
    })?;
    let patchifier = "model.vision_tower.patchifier.weight";
    let [hidden, channels, height, width]: [usize; 4] = shapes[0]
        .1
        .as_slice()
        .try_into()
        .context("invalid patchifier shape")?;
    let area = height * width;
    weights.validate(patchifier, &[hidden, channels * 2 * area])?;
    let patch = weights.host_f32(patchifier)?;
    let mut slices = [Vec::new(), Vec::new()];
    for pair in patch.chunks_exact(2 * area) {
        slices[0].extend_from_slice(&pair[..area]);
        slices[1].extend_from_slice(&pair[area..]);
    }
    let mut device = Vec::with_capacity(shapes.len());
    for slice in slices {
        device.push(runtime.mem_f32(&slice)?);
    }
    for (name, shape) in &shapes[2..] {
        let checkpoint = tensor_name(name)?;
        weights.validate(&checkpoint, shape)?;
        device.push(runtime.mem_f32(&weights.host_f32(&checkpoint)?)?);
    }
    Ok(device)
}

fn tensor_name(name: &str) -> Result<String> {
    if name == "v.embedding_norm.weight" {
        return Ok("model.vision_tower.embedding_norm.weight".into());
    }
    if let Some(rest) = name.strip_prefix("mm.") {
        let (layer, suffix) = rest
            .split_once('.')
            .context("invalid vision projector tensor")?;
        let source = match layer {
            "input_norm" => "layer_norm",
            "0" => "linear_1",
            "2" => "linear_2",
            _ => bail!("unknown vision projector tensor {name}"),
        };
        return Ok(format!("model.multi_modal_projector.{source}.{suffix}"));
    }
    let (layer, op) = name
        .strip_prefix("v.blk.")
        .and_then(|rest| rest.strip_suffix(".weight"))
        .and_then(|rest| rest.split_once('.'))
        .context("invalid vision layer tensor")?;
    let op = match op {
        "ln1" => "operator_norm",
        "ln2" => "ffn_norm",
        "ffn_gate" => "feed_forward.w1",
        "ffn_up" => "feed_forward.w3",
        "ffn_down" => "feed_forward.w2",
        "conv2d_in_proj" => "conv.in_proj",
        "conv2d_spatial" => "conv.spatial_conv",
        "conv2d_out_proj" => "conv.out_proj",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_out" => "self_attn.out_proj",
        "attn_q_norm" => "self_attn.q_layernorm",
        "attn_k_norm" => "self_attn.k_layernorm",
        _ => bail!("unknown vision layer tensor {name}"),
    };
    Ok(format!("model.vision_tower.layers.{layer}.{op}.weight"))
}
