use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::{
    qwen_checkpoint::Quantization,
    spec::{Lfm3Config, ModelArchitecture, ModelConfig},
};

pub(crate) fn text_tensor_name(name: &str, prefix: &str) -> Result<Option<String>> {
    let source = match name {
        "token_embd.weight" => format!("{prefix}.embed_tokens.weight"),
        "output_norm.weight" => format!("{prefix}.embedding_norm.weight"),
        "output.weight" => "lm_head.weight".to_owned(),
        "rope_freqs.weight" => return Ok(None),
        other => {
            let (layer, op) = other
                .strip_prefix("blk.")
                .and_then(|s| s.split_once('.'))
                .context("unknown LFM3 backbone weight")?;
            let op = op
                .strip_suffix(".weight")
                .context("invalid LFM3 weight name")?;
            let op = match op {
                "attn_norm" => "operator_norm",
                "post_attention_norm" => "post_operator_norm",
                "ffn_norm" => "ffn_norm",
                "post_ffw_norm" => "post_ffn_norm",
                "attn_q" => "self_attn.q_proj",
                "attn_k" => "self_attn.k_proj",
                "attn_v" => "self_attn.v_proj",
                "attn_gate" => "self_attn.gate_proj",
                "attn_output" => "self_attn.o_proj",
                "attn_q_norm" => "self_attn.q_norm",
                "attn_k_norm" => "self_attn.k_norm",
                "shortconv.in_proj" => "conv.in_proj",
                "shortconv.out_proj" => "conv.out_proj",
                "shortconv.conv" => "conv.conv",
                "ffn_gate" => "feed_forward.w1",
                "ffn_down" => "feed_forward.w2",
                "ffn_up" => "feed_forward.w3",
                _ => bail!("unknown LFM3 weight {op}"),
            };
            format!("{prefix}.layers.{layer}.{op}.weight")
        }
    };
    Ok(Some(source))
}

pub(crate) fn parse_config(root: &Value, repo: &str) -> Result<ModelConfig> {
    let text = text_config(root);
    ensure!(text["model_type"] == "lfm3", "expected LFM3 text config");
    quantization(root, text)?;
    ensure!(
        text["use_sandwich_norm"] == true && text["conv_bias"] == false,
        "unsupported LFM3 norm or convolution configuration"
    );
    let uint = |key| unsigned(text, key);
    let num_layers = uint("num_hidden_layers")?;
    let num_key_value_heads = uint("num_key_value_heads")?;
    let heads = text["layer_types"]
        .as_array()
        .context("missing LFM3 layer types")?;
    ensure!(
        heads.len() == num_layers,
        "incorrect LFM3 layer schedule length"
    );
    let mut kv_heads = Vec::with_capacity(num_layers);
    let mut sliding_layers = Vec::with_capacity(num_layers);
    for kind in heads {
        let (kv, slide) = match kind.as_str() {
            Some("conv") => (0, false),
            Some("full_attention") => (num_key_value_heads, false),
            Some("sliding_attention") => (num_key_value_heads, true),
            _ => bail!("unsupported LFM3 layer type {kind}"),
        };
        kv_heads.push(kv);
        sliding_layers.push(slide);
    }

    let full = &text["rope_parameters"]["full_attention"];
    let slide = &text["rope_parameters"]["sliding_attention"];
    for config in [full, slide] {
        ensure!(
            config["rope_type"].is_null() || config["rope_type"] == "default",
            "unsupported LFM3 RoPE type"
        );
    }
    let head_dim = uint("head_dim")?;
    rotary_pairs(root, head_dim)?;
    let mut config = ModelConfig::qwen3_0_6b();
    config.architecture = ModelArchitecture::Lfm3;
    config.model_name = Some(repo.to_owned());
    config.lfm3 = Some(Lfm3Config {
        causal_attention: true,
        kv_heads,
        sliding_layers,
        sliding_window: uint("sliding_window")?,
        sliding_rope_theta: float(slide, "rope_theta")?,
        conv_kernel: uint("conv_L_cache")?,
    });
    config.num_layers = num_layers;
    config.num_attention_heads = uint("num_attention_heads")?;
    config.num_key_value_heads = num_key_value_heads;
    config.hidden_size = uint("hidden_size")?;
    config.intermediate_size = uint("intermediate_size")?;
    config.vocabulary_size = uint("vocab_size")?;
    config.max_position_embeddings = uint("max_position_embeddings")?;
    config.head_dim = head_dim;
    config.rope_dimension_count = head_dim;
    config.rms_norm_eps = float(text, "norm_eps")?;
    config.rope_theta = float(full, "rope_theta")?;
    config.output_weight_tied = text["tie_word_embeddings"]
        .as_bool()
        .context("missing LFM3 embedding tying flag")?;
    config.eos_token_id = text["eos_token_id"].as_u64();
    config.validate()?;
    Ok(config)
}

pub(crate) fn unsigned(value: &Value, key: &str) -> Result<usize> {
    value[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .with_context(|| format!("invalid {key}"))
}

pub(crate) fn float(value: &Value, key: &str) -> Result<f32> {
    value[key]
        .as_f64()
        .map(|n| n as f32)
        .filter(|n| n.is_finite() && *n > 0.0)
        .with_context(|| format!("invalid {key}"))
}

/// How many of each `head_dim`-channel head's channel pairs LFM3 rotates,
/// from config.json `root`. The GGUF layout's `rope_freqs` mask holds 1 for
/// those and 1e30 for the rest.
pub(crate) fn rotary_pairs(root: &Value, head_dim: usize) -> Result<usize> {
    let full = &text_config(root)["rope_parameters"]["full_attention"];
    let partial = if full["partial_rotary_factor"].is_null() {
        1.0
    } else {
        float(full, "partial_rotary_factor")?
    };
    let pairs = (partial * head_dim as f32) as usize / 2;
    ensure!(partial <= 1.0 && pairs > 0, "invalid LFM3 rotary fraction");
    Ok(pairs)
}

/// The quantization of the LFM3 checkpoint whose config.json is `root`, if any.
pub(crate) fn checkpoint_quantization(root: &Value) -> Result<Option<Quantization>> {
    quantization(root, text_config(root))
}

/// The text model's part of config.json `root`.
fn text_config(root: &Value) -> &Value {
    if root["model_type"] == "lfm3_vl" {
        &root["text_config"]
    } else {
        root
    }
}

fn quantization(root: &Value, text: &Value) -> Result<Option<Quantization>> {
    let q = if root["quantization_config"].is_null() {
        &text["quantization_config"]
    } else {
        &root["quantization_config"]
    };
    if q.is_null() {
        return Ok(None);
    }
    let groups = q["config_groups"]
        .as_object()
        .filter(|g| !g.is_empty())
        .context("missing LFM3 quantization groups")?;
    if q["quant_method"] == "compressed-tensors" {
        ensure!(
            groups.values().all(|g| {
                g.get("format").unwrap_or(&q["format"]) == "float-quantized"
                    && g["weights"]["strategy"] == "block"
                    && g["weights"]["block_structure"] == serde_json::json!([128, 128])
                    && g["weights"]["num_bits"] == 8
                    && g["weights"]["type"] == "float"
                    && g["weights"]["dynamic"] == false
                    && g["weights"]["symmetric"] == true
            }),
            "unsupported LFM3 compressed-tensors FP8 weights"
        );
        Ok(Some(Quantization::CompressedTensors(Some([128, 128]))))
    } else if q["quant_method"] == "modelopt" {
        ensure!(
            q["quant_algo"] == "NVFP4"
                && groups.values().all(|g| {
                    g["weights"]["num_bits"] == 4
                        && g["weights"]["type"] == "float"
                        && g["weights"]["group_size"] == 16
                        && g["weights"]["dynamic"] == false
                }),
            "unsupported LFM3 ModelOpt NVFP4 weights"
        );
        Ok(Some(Quantization::ModelOpt))
    } else {
        bail!("unsupported LFM3 quantization format {}", q["quant_method"])
    }
}
