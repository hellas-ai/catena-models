use std::{collections::BTreeSet, path::Path};

use anyhow::{Context, Result, bail, ensure};
use catena_lang::runtime::{MemOwn, MemRef, Runtime};
use safetensors::Dtype;
use serde_json::Value;

use crate::{
    catena::PrefillDtype,
    hfhub::read_json,
    qwen_checkpoint::{Fp8Weight, Nvfp4Weight},
    spec::{Lfm3Config, ModelArchitecture, ModelConfig, TensorSpec, WeightDtype},
    weights::Weights,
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
    let text = if root["model_type"] == "lfm3_vl" {
        &root["text_config"]
    } else {
        root
    };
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
    rope_mask(text, head_dim)?;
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

fn rope_mask(text: &Value, head_dim: usize) -> Result<Vec<f32>> {
    let full = &text["rope_parameters"]["full_attention"];
    let partial = if full["partial_rotary_factor"].is_null() {
        1.0
    } else {
        float(full, "partial_rotary_factor")?
    };
    let pairs = (partial * head_dim as f32) as usize / 2;
    ensure!(partial <= 1.0 && pairs > 0, "invalid LFM3 rotary fraction");
    Ok((0..head_dim / 2)
        .map(|i| if i < pairs { 1.0 } else { 1e30 })
        .collect())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Quantization {
    None,
    BlockFp8,
    ModelOpt,
}

fn quantization(root: &Value, text: &Value) -> Result<Quantization> {
    let q = if root["quantization_config"].is_null() {
        &text["quantization_config"]
    } else {
        &root["quantization_config"]
    };
    if q.is_null() {
        return Ok(Quantization::None);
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
        Ok(Quantization::BlockFp8)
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
        Ok(Quantization::ModelOpt)
    } else {
        bail!("unsupported LFM3 quantization format {}", q["quant_method"])
    }
}

pub(crate) struct Lfm3Weights {
    weights: Weights,
    names: Vec<Option<String>>,
    rope: MemOwn,
    prefill: Vec<MemOwn>,
}

pub(crate) fn validate_checkpoint_mode(root: &Value, mode: PrefillDtype) -> Result<()> {
    let text = if root["model_type"] == "lfm3_vl" {
        &root["text_config"]
    } else {
        root
    };
    let quantization = quantization(root, text)?;
    let expected = match mode {
        PrefillDtype::Bf16 => return Ok(()),
        PrefillDtype::Fp8 => (Quantization::BlockFp8, "block FP8"),
        PrefillDtype::Nvfp4 => (Quantization::ModelOpt, "ModelOpt NVFP4"),
    };
    ensure!(
        quantization == expected.0,
        "LFM3 {mode:?} execution requires {} safetensors",
        expected.1
    );
    Ok(())
}

impl Lfm3Weights {
    pub(crate) fn load(
        path: &Path,
        config: &ModelConfig,
        specs: &[TensorSpec],
        runtime: &Runtime,
        mode: PrefillDtype,
    ) -> Result<(Self, usize)> {
        let root: Value = read_json(path.with_file_name("config.json"))?;
        let vl = root["model_type"] == "lfm3_vl";
        let text = if vl { &root["text_config"] } else { &root };
        let prefix = if vl { "model.language_model" } else { "model" };
        let quantization = quantization(&root, text)?;
        let names = specs
            .iter()
            .map(|spec| text_tensor_name(&spec.gguf_name, prefix))
            .collect::<Result<Vec<_>>>()?;
        let selected = names
            .iter()
            .flatten()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        let mut weights = Weights::open_selected(path, &|name| {
            selected.contains(name)
                || name
                    .strip_suffix("_scale")
                    .is_some_and(|n| selected.contains(n))
                || name
                    .strip_suffix("_scale_2")
                    .is_some_and(|n| selected.contains(n))
        })?;
        let mut seen = BTreeSet::new();
        let mut prefill = Vec::new();
        let mask = rope_mask(text, config.head_dim)?;
        let mut bytes = mask.len() * 4;
        for (spec, name) in specs.iter().zip(&names) {
            let Some(name) = name else { continue };
            if !seen.insert(name) {
                continue;
            }
            let mut shape = spec.shape.clone();
            if name.ends_with(".conv.conv.weight") {
                shape.insert(1, 1);
            }
            let dtype = weights
                .tensors
                .get(name)
                .with_context(|| format!("missing LFM3 tensor {name}"))?
                .dtype;
            let f32_storage = spec.dtype == WeightDtype::F32;
            if mode == PrefillDtype::Fp8 && crate::lfm3::native::fp8_projection(spec) {
                ensure!(
                    dtype == Dtype::F8_E4M3,
                    "{name}: expected an FP8 projection"
                );
                weights.validate_shape(name, &shape)?;
                let fp8 =
                    Fp8Weight::block(&weights, name, &shape, [128, 128], format!("{name}_scale"))?;
                let (raw, scales) = fp8.raw_operands(&weights, name)?;
                let data = fp8.to_bf16(&weights, name)?;
                bytes += raw.len() + scales.len() * 4;
                prefill.push(runtime.mem_u8(&raw)?);
                prefill.push(runtime.mem_f32(&scales)?);
                weights.insert_prepared(name, runtime.mem_u16(&data)?)?;
                bytes += spec.element_count() * 2;
                continue;
            }
            if mode == PrefillDtype::Nvfp4 && crate::lfm3::native::nvfp4_projection(spec) {
                let nvfp4 = Nvfp4Weight::modelopt(&weights, name, &shape)?;
                let mut packed = Vec::new();
                nvfp4.append_native(&weights, name, &mut packed)?;
                bytes += packed.len();
                weights.insert_prepared(name, runtime.mem_u8(&packed)?)?;
                continue;
            }
            match (dtype, quantization) {
                (Dtype::F8_E4M3, Quantization::BlockFp8) if !f32_storage => {
                    weights.validate_shape(name, &shape)?;
                    let fp8 = Fp8Weight::block(
                        &weights,
                        name,
                        &shape,
                        [128, 128],
                        format!("{name}_scale"),
                    )?;
                    let data = fp8.to_bf16(&weights, name)?;
                    weights.insert_prepared(name, runtime.mem_u16(&data)?)?;
                }
                (Dtype::U8, Quantization::ModelOpt) if !f32_storage => {
                    let nvfp4 = Nvfp4Weight::modelopt(&weights, name, &shape)?;
                    let data = nvfp4.to_bf16(&weights, name)?;
                    weights.insert_prepared(name, runtime.mem_u16(&data)?)?;
                }
                _ => {
                    weights.validate(name, &shape)?;
                    weights.prepare_tensor(runtime, name, f32_storage)?;
                }
            }
            bytes += spec.element_count() * if f32_storage { 4 } else { 2 };
        }
        let rope = runtime.mem_f32(&mask)?;
        eprintln!(
            "loaded LFM3 safetensors into {:.2} GiB of {mode:?} inference weights",
            bytes as f64 / (1_u64 << 30) as f64
        );
        Ok((
            Self {
                weights,
                names,
                rope,
                prefill,
            },
            bytes,
        ))
    }

    pub(crate) fn len(&self) -> usize {
        self.names.len() + self.prefill.len()
    }

    pub(crate) fn gpu_ref(&self, index: usize) -> Result<MemRef<'_>> {
        if index >= self.names.len() {
            return Ok(self.prefill[index - self.names.len()].as_ref());
        }
        match &self.names[index] {
            Some(name) => self.weights.gpu_ref(name),
            None => Ok(self.rope.as_ref()),
        }
    }
}
