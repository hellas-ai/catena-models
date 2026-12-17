//! Hugging Face Qwen configs and the checkpoint tensors a text model reads.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    hfhub::read_json,
    spec::{ModelArchitecture, ModelConfig},
};

#[derive(Deserialize)]
struct TextConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: Option<usize>,
    moe_intermediate_size: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    tie_word_embeddings: Option<bool>,
    eos_token_id: Option<Value>,
    hidden_act: Option<String>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    use_sliding_window: bool,
    attn_output_gate: Option<bool>,
    layer_types: Option<Vec<String>>,
    full_attention_interval: Option<usize>,
    linear_conv_kernel_dim: Option<usize>,
    linear_key_head_dim: Option<usize>,
    linear_value_head_dim: Option<usize>,
    linear_num_key_heads: Option<usize>,
    linear_num_value_heads: Option<usize>,
    rope_theta: Option<f32>,
    rope_parameters: Option<RopeConfig>,
    rope_scaling: Option<RopeConfig>,
    partial_rotary_factor: Option<f32>,
    quantization_config: Option<Value>,
}

#[derive(Default, Deserialize)]
struct RopeConfig {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f32>,
    partial_rotary_factor: Option<f32>,
    mrope_section: Option<[usize; 3]>,
    mrope_interleaved: Option<bool>,
}

pub(crate) fn read_config(path: &Path, repo: &str) -> Result<ModelConfig> {
    let root: Value = read_json(path)?;
    parse_config(root, repo).with_context(|| format!("reading Qwen config from {}", path.display()))
}

pub(crate) fn parse_config(mut root: Value, repo: &str) -> Result<ModelConfig> {
    let (architecture, text_type) = match root["model_type"].as_str() {
        Some("qwen3") => (ModelArchitecture::Qwen3Dense, "qwen3"),
        Some("qwen3_5" | "qwen3_5_text") => (ModelArchitecture::Qwen35Dense, "qwen3_5_text"),
        Some("qwen3_5_moe" | "qwen3_5_moe_text") => {
            (ModelArchitecture::Qwen35Moe, "qwen3_5_moe_text")
        }
        Some("qwen4_moe" | "qwen4_moe_text") => (ModelArchitecture::Qwen4Moe, "qwen4_moe_text"),
        other => {
            anyhow::bail!("unsupported Qwen safetensors model type {other:?}")
        }
    };
    let hybrid = architecture != ModelArchitecture::Qwen3Dense;
    let moe = matches!(architecture, ModelArchitecture::Qwen35Moe | ModelArchitecture::Qwen4Moe);
    let tied = root["tie_word_embeddings"].as_bool();
    quantization_config(&root["quantization_config"], architecture)?;
    let text = if hybrid && !root["text_config"].is_null() {
        let text = root["text_config"].take();
        ensure!(
            text["model_type"].is_null() || text["model_type"] == text_type,
            "unsupported Qwen text model type"
        );
        text
    } else {
        root
    };
    let qwen4 = if architecture == ModelArchitecture::Qwen4Moe {
        ensure!(
            text["output_gate_type"] == "sigmoid"
                && text["norm_topk_prob"].as_bool().unwrap_or(true),
            "Qwen4 requires a sigmoid attention gate and normalized expert routing"
        );
        Some(serde_json::from_value::<crate::spec::Qwen4Config>(text.clone())?)
    } else {
        None
    };
    let hf: TextConfig = serde_json::from_value(text)?;
    if hybrid && let Some(quantization) = &hf.quantization_config {
        quantization_config(quantization, architecture)?;
    }
    ensure!(
        !hf.attention_bias && !hf.use_sliding_window,
        "Qwen safetensors require bias-free full attention"
    );
    ensure!(
        hf.hidden_act.as_deref().is_none_or(|act| act == "silu"),
        "Qwen safetensors require SiLU"
    );
    ensure!(
        !hybrid || hf.attn_output_gate != Some(false),
        "Hybrid Qwen requires a gated attention output"
    );
    let rope = hf.rope_parameters.or(hf.rope_scaling).unwrap_or_default();
    ensure!(
        rope.rope_type
            .as_deref()
            .is_none_or(|kind| kind == "default"),
        "scaled RoPE is unsupported for Qwen safetensors"
    );
    let head_dim = hf.head_dim.unwrap_or(if hybrid { 256 } else { 128 });
    let rotary_fraction = rope
        .partial_rotary_factor
        .or(hf.partial_rotary_factor)
        .unwrap_or(if hybrid { 0.25 } else { 1.0 });
    ensure!(
        rotary_fraction > 0.0 && rotary_fraction <= 1.0,
        "invalid partial rotary factor"
    );
    let rope_theta = rope.rope_theta.or(hf.rope_theta).unwrap_or(10_000.0);
    ensure!(
        rope_theta.is_finite() && rope_theta > 0.0,
        "invalid RoPE theta"
    );
    ensure!(
        hf.rms_norm_eps.is_finite() && hf.rms_norm_eps > 0.0,
        "invalid RMSNorm epsilon"
    );

    let mut config = ModelConfig {
        model_name: Some(repo.into()),
        lfm3: None,
        qwen4,
        architecture,
        vocabulary_size: hf.vocab_size,
        hidden_size: hf.hidden_size,
        intermediate_size: if moe {
            hf.moe_intermediate_size
                .context("missing moe_intermediate_size")?
        } else {
            hf.intermediate_size.context("missing intermediate_size")?
        },
        num_layers: hf.num_hidden_layers,
        num_nextn_layers: 0,
        num_attention_heads: hf.num_attention_heads,
        num_key_value_heads: hf.num_key_value_heads.unwrap_or(hf.num_attention_heads),
        head_dim,
        max_position_embeddings: hf.max_position_embeddings,
        rms_norm_eps: hf.rms_norm_eps,
        rope_theta,
        rope_dimension_count: (head_dim as f32 * rotary_fraction) as usize,
        mrope_sections: [0; 3],
        num_experts: if moe {
            hf.num_experts.context("missing num_experts")?
        } else {
            0
        },
        experts_per_token: if moe {
            hf.num_experts_per_tok
                .context("missing num_experts_per_tok")?
        } else {
            0
        },
        shared_expert_intermediate_size: if moe {
            hf.shared_expert_intermediate_size
        } else {
            None
        },
        full_attention_interval: None,
        linear_conv_kernel: None,
        linear_state_size: None,
        linear_group_count: None,
        linear_time_step_rank: None,
        linear_inner_size: None,
        output_weight_tied: hf.tie_word_embeddings.or(tied).unwrap_or(false),
        eos_token_id: hf
            .eos_token_id
            .as_ref()
            .and_then(|id| id.as_u64().or_else(|| id[0].as_u64())),
    };
    if hybrid {
        ensure!(
            rope.mrope_interleaved != Some(false),
            "Hybrid Qwen requires interleaved MRoPE"
        );
        config.mrope_sections = rope.mrope_section.unwrap_or([11, 11, 10]);
        let interval = hf
            .full_attention_interval
            .or_else(|| {
                hf.layer_types
                    .as_ref()?
                    .iter()
                    .position(|layer| layer == "full_attention")
                    .map(|i| i + 1)
            })
            .unwrap_or(4);
        ensure!(interval > 0, "full-attention interval must be positive");
        config.full_attention_interval = Some(interval);
        let value_heads = hf.linear_num_value_heads.unwrap_or(32);
        config.linear_conv_kernel = Some(hf.linear_conv_kernel_dim.unwrap_or(4));
        config.linear_state_size = Some(hf.linear_key_head_dim.unwrap_or(128));
        config.linear_group_count = Some(hf.linear_num_key_heads.unwrap_or(16));
        config.linear_time_step_rank = Some(value_heads);
        config.linear_inner_size = Some(
            value_heads
                .checked_mul(hf.linear_value_head_dim.unwrap_or(128))
                .context("linear value width overflowed")?,
        );
    }
    if let Some(layers) = hf.layer_types {
        ensure!(
            layers.len() == config.num_layers
                && layers.iter().enumerate().all(|(i, layer)| {
                    let full = config
                        .full_attention_interval
                        .is_none_or(|n| (i + 1).is_multiple_of(n));
                    layer
                        == if full {
                            "full_attention"
                        } else {
                            "linear_attention"
                        }
                }),
            "Qwen checkpoint has an unsupported attention layer schedule"
        );
    }
    config.validate()?;
    Ok(config)
}

/// How a checkpoint quantizes its weight matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quantization {
    /// FP8 with `weight_scale_inv`, one F32 scale per block of this many
    /// rows and columns.
    Block([usize; 2]),
    /// compressed-tensors: FP8 with `weight_scale`, one F32 scale per block
    /// of this many rows and columns or else per row, and NVFP4 packed as
    /// `weight_packed`.
    CompressedTensors(Option<[usize; 2]>),
    /// ModelOpt NVFP4: `weight` packed, and its group scales multiplied by
    /// `weight_scale_2`.
    ModelOpt,
}

/// The quantization of the checkpoint whose config.json is `root`, if any.
pub(crate) fn checkpoint_quantization(
    root: &Value,
    architecture: ModelArchitecture,
) -> Result<Option<Quantization>> {
    let quantization = &root["quantization_config"];
    if quantization.is_null() {
        return quantization_config(&root["text_config"]["quantization_config"], architecture);
    }
    quantization_config(quantization, architecture)
}

/// Check that a checkpoint's quantization is a scheme this crate knows, and
/// return it.
fn quantization_config(
    quantization: &Value,
    architecture: ModelArchitecture,
) -> Result<Option<Quantization>> {
    if quantization["quant_method"] != "compressed-tensors" {
        return Ok(fp8_block_size(quantization, architecture)?.map(Quantization::Block));
    }
    let groups = quantization["config_groups"]
        .as_object()
        .filter(|groups| !groups.is_empty())
        .context("compressed-tensors requires config_groups")?;
    for (name, group) in groups {
        let weight = &group["weights"];
        let format = group["format"].as_str().or(quantization["format"].as_str());
        ensure!(
            weight["type"] == "float"
                && weight["symmetric"] == true
                && weight["dynamic"] == false
                && match format {
                    Some("nvfp4-pack-quantized") => {
                        weight["num_bits"] == 4
                            && weight["strategy"] == "tensor_group"
                            && weight["group_size"] == NVFP4_GROUP_SIZE
                    }
                    Some("float-quantized") => {
                        weight["num_bits"] == 8 && weight["strategy"] == "channel"
                    }
                    _ => false,
                },
            "unsupported compressed-tensors weight scheme in {name}"
        );
    }
    Ok(Some(Quantization::CompressedTensors(None)))
}

const NVFP4_GROUP_SIZE: usize = 16;

fn fp8_block_size(
    quantization: &Value,
    architecture: ModelArchitecture,
) -> Result<Option<[usize; 2]>> {
    if quantization.is_null() {
        return Ok(None);
    }
    ensure!(
        matches!(
            architecture,
            ModelArchitecture::Qwen3Dense
                | ModelArchitecture::Qwen35Dense
                | ModelArchitecture::Qwen35Moe
        ) && quantization["quant_method"] == "fp8"
            && quantization["activation_scheme"] == "dynamic",
        "quantized Qwen safetensors require dynamic FP8 in Qwen3 dense or Qwen3.5 dense/MoE"
    );
    ensure!(
        quantization["quant_type"].is_null() || quantization["quant_type"] == "float",
        "FP8 quant_type must be float"
    );
    let block: [usize; 2] = Deserialize::deserialize(&quantization["weight_block_size"])
        .context("FP8 weight_block_size must contain two positive integers")?;
    ensure!(
        block.iter().all(|&size| size > 0),
        "FP8 weight_block_size must contain two positive integers"
    );
    Ok(Some(block))
}

/// Checkpoint names selected by a text configuration, including quantization tensors.
/// Canonicalization matches the loader's supported nested language_model wrappers.
pub(crate) struct TensorSelection(std::collections::BTreeSet<String>);
impl TensorSelection {
    pub(crate) fn new(config: &ModelConfig) -> Result<Self> {
        let mut names = std::collections::BTreeSet::new();
        for spec in crate::spec::weight_specs(config)? {
            // MoE checkpoints can store separate expert matrices or fused BF16
            // gate/up and down tensors instead of the logical projection names.
            if matches!(config.architecture, ModelArchitecture::Qwen35Moe | ModelArchitecture::Qwen4Moe)
                && let Some((prefix, projection)) = spec.name.rsplit_once(".mlp.experts.")
            {
                for source in &spec.sources {
                    names.insert(source.name.clone());
                }
                match projection {
                    "gate_proj.weight" | "up_proj.weight" => {
                        names.insert(format!("{prefix}.mlp.experts.gate_up_proj"));
                    }
                    "down_proj.weight" => {
                        names.insert(format!("{prefix}.mlp.experts.down_proj"));
                    }
                    _ => {}
                }
            }
            let name = if config.output_weight_tied && spec.name == "lm_head.weight" {
                "model.embed_tokens.weight".to_owned()
            } else {
                spec.name
            };
            names.insert(name);
        }
        names.extend(crate::qwen4_checkpoint::ngram_names(config));
        Ok(Self(names))
    }
    pub(crate) fn contains(&self, name: &str) -> bool {
        let name = ["_global_scale", "_scale_inv", "_scale", "_packed"]
            .iter()
            .find_map(|suffix| name.strip_suffix(suffix))
            .unwrap_or(name);
        if let Some(mut suffix) = name.strip_prefix("model.") {
            while let Some(nested) = suffix.strip_prefix("language_model.") {
                suffix = nested;
            }
            self.0.contains(&format!("model.{suffix}"))
        } else {
            self.0.contains(name)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_fp8_metadata_accepts_dense_and_moe_checkpoints() -> Result<()> {
        let mut quantization = serde_json::json!({
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "quant_type": "float",
            "weight_block_size": [128, 128],
        });
        for architecture in [
            ModelArchitecture::Qwen3Dense,
            ModelArchitecture::Qwen35Dense,
            ModelArchitecture::Qwen35Moe,
        ] {
            assert_eq!(
                fp8_block_size(&quantization, architecture)?,
                Some([128, 128])
            );
            quantization["quant_type"] = serde_json::json!("int");
            assert!(fp8_block_size(&quantization, architecture).is_err());
            quantization["quant_type"] = serde_json::json!("float");
        }
        assert!(fp8_block_size(&quantization, ModelArchitecture::Lfm3).is_err());
        Ok(())
    }
}
