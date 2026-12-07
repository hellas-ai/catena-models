//! Map the LFM3 audio and Omni GGUF pairs onto the Hex weight ABI.
use std::collections::BTreeMap;

use super::*;
use crate::{
    checkpoint::{read_gguf_model_config, read_metadata},
    hfhub::{download_gguf, download_mmproj},
    vision::{VisionConfig, VisionKind},
    weights::GgufBinding,
};

pub(super) fn resolve(model: &str) -> Result<Assets> {
    let (repo, variant) = model.split_once(':').unwrap_or((model, "BF16"));
    let repo = if repo == "LiquidAI/LFM3-Audio-2B_GGUF" {
        "LiquidAI/LFM3-Audio-2B-GGUF"
    } else {
        repo
    };
    let checkpoint = download_gguf(&format!("{repo}:{variant}"))?;
    ensure!(
        checkpoint.files.len() == 1,
        "LFM3 audio inference requires a single model GGUF"
    );
    let media = download_mmproj(repo)?;
    ensure!(
        checkpoint.primary.parent() == media.parent(),
        "model and media projector resolved to different snapshots"
    );
    open(&checkpoint.primary, &media)
}

fn open(main_path: &Path, media_path: &Path) -> Result<Assets> {
    let config = read_gguf_model_config(main_path)?;
    let expected = model_config()?;
    ensure!(
        config.architecture == expected.architecture
            && config.lfm3 == expected.lfm3
            && config.output_weight_tied
            && config.num_nextn_layers == 0
            && config.vocabulary_size == expected.vocabulary_size
            && config.hidden_size == expected.hidden_size
            && config.intermediate_size == expected.intermediate_size
            && config.num_layers == expected.num_layers
            && config.num_attention_heads == expected.num_attention_heads
            && config.num_key_value_heads == expected.num_key_value_heads
            && config.head_dim == expected.head_dim
            && config.rope_dimension_count == expected.rope_dimension_count
            && config.rope_theta == expected.rope_theta
            && config.rms_norm_eps == expected.rms_norm_eps
            && config.max_position_embeddings >= CAPACITY as usize,
        "GGUF model metadata does not match the LFM3-Audio-2B backbone"
    );
    let metadata = read_metadata(media_path)?;
    let fields = serde_json::to_value(metadata)?;
    let vision = if fields["clip.has_vision_encoder"] == true {
        let vision = VisionConfig::from_gguf(media_path)?;
        ensure!(
            vision.kind == VisionKind::Lfm3 && vision.output_size == config.hidden_size,
            "incompatible LFM3-Omni vision projector"
        );
        vision.weight_specs(media_path)?;
        Some(media_path.to_owned())
    } else {
        None
    };
    let omni = vision.is_some();
    require_fields(
        &fields,
        &json!({
            "general.architecture":"clip", "clip.has_audio_encoder":true,
            "clip.has_gen_audio_encoder":true, "clip.audio.projector_type":"lfm3a",
            "clip.audio.embedding_length":768, "clip.audio.projection_dim":2048,
            "clip.audio.feed_forward_length":1792, "clip.audio.block_count":17,
            "clip.audio.attention.head_count":8, "clip.audio.attention.head_count_kv":4,
            "clip.audio.num_mel_bins":128, "clip.audio.window_size":32,
            "clip.gen.audio.projector_type":"lfm3a_gen",
            "clip.gen.audio.embedding_length":1024, "clip.gen.audio.projection_dim":2048,
            "clip.gen.audio.feed_forward_length":2816, "clip.gen.audio.block_count":3,
            "clip.gen.audio.attention.head_count":32, "clip.gen.audio.attention.head_count_kv":8,
            "clip.gen.audio.sampling.top_k":if omni { Json::Null } else { json!(128) },
            "clip.gen.audio.sampling.penalty_last_n":if omni { 64 } else { 4096 },
        }),
        "GGUF audio projector",
    )?;
    for (key, value) in [
        ("clip.audio.attention.layer_norm_epsilon", 1e-5_f32),
        ("clip.gen.audio.attention.layer_norm_epsilon", 1e-5),
        ("clip.gen.audio.sampling.temp", if omni { 0.4 } else { 1.0 }),
        (
            "clip.gen.audio.sampling.penalty_repeat",
            if omni { 1.2 } else { 1.1 },
        ),
    ] {
        ensure!(
            fields[key].as_f64().is_some_and(|n| n as f32 == value),
            "unsupported GGUF audio projector value for {key}"
        );
    }

    let bindings: Bindings = serde_json::from_str(include_str!("weights.json"))?;
    let backbone = backbone_bindings(&config)?;
    let mut language = BTreeMap::new();
    for (binding, spec) in backbone.iter().zip(weight_specs(&config)?) {
        let name = if binding.0.is_empty() {
            "rope_freqs.weight"
        } else {
            &binding.0
        };
        language.entry(name).or_insert_with(|| GgufBinding {
            name: name.to_owned(),
            tensor: spec.gguf_name,
            shape: binding.1.clone(),
            slice: None,
        });
    }
    let mut media_weights = bindings
        .encode
        .iter()
        .chain(&bindings.depth)
        .chain(&bindings.turn)
        .map(media_binding)
        .collect::<Result<Vec<_>>>()?;
    media_weights.extend(
        bindings
            .decode
            .iter()
            .map(media_binding)
            .collect::<Result<Vec<_>>>()?,
    );
    let fsq = "a.gen.wav.quant.first.codebook.weight";
    media_weights.push(GgufBinding {
        name: fsq.to_owned(),
        tensor: fsq.to_owned(),
        shape: vec![2016, 4],
        slice: None,
    });
    let main = Weights::open_gguf(&[
        (main_path, language.into_values().collect()),
        (media_path, media_weights),
    ])?;
    let codebook = main.host_f32(fsq)?;
    for (code, values) in codebook.chunks_exact(4).enumerate() {
        for (&value, (basis, levels)) in values.iter().zip([(1, 8), (8, 7), (56, 6), (336, 6)]) {
            let half = (levels / 2) as f32;
            let expected = ((code / basis % levels) as f32 - half) / half;
            ensure!(
                value == expected,
                "GGUF LiquidCodec FSQ table is incompatible"
            );
        }
    }
    let tokenizer =
        QwenTokenizer::from_gguf(main_path)?.context("GGUF has no embedded tokenizer")?;
    let prompt = Prompt::new(&tokenizer)?;
    let rope = main.host_f32("rope_freqs.weight")?;
    // The converter omits the periodic Hann window and stores the codec's learned weights.
    let window = (0..1280).map(|i| audio::hann(i, 1280)).collect();
    Ok(Assets {
        root: main_path
            .parent()
            .context("missing model directory")?
            .to_owned(),
        config,
        backbone,
        bindings,
        main,
        codec: None,
        tokenizer,
        prompt,
        window,
        rope,
        vision,
    })
}

fn media_binding(Binding(name, shape, _): &Binding) -> Result<GgufBinding> {
    let mut slice = None;
    let tensor = if let Some(rest) = name.strip_prefix("depth_embeddings.") {
        let (book, key) = rest
            .split_once('.')
            .context("invalid depth codebook name")?;
        slice = Some((12, book.parse()?));
        match key {
            "embedding.weight" => "a.gen.code.embd.weight",
            "embedding_norm.weight" => "a.gen.code.head_norm.weight",
            _ => bail!("unknown depth codebook weight {name}"),
        }
        .to_owned()
    } else if let Some(rest) = name.strip_prefix("encoder.downsample.") {
        let (layer, suffix) = rest.split_once('.').context("invalid downsampler name")?;
        let prefix = match layer {
            "conv_in" => "a.conv1d.0",
            "conv_mid" => "a.conv1d.2",
            "lin_mid" => "a.conv1d.3",
            "conv_end" => "a.conv1d.5",
            "lin_end" => "a.conv1d.6",
            "lin_out" => "a.pre_encode.out",
            _ => bail!("unknown downsampler layer {layer}"),
        };
        format!("{prefix}.{suffix}")
    } else if let Some(key) = name.strip_prefix("mlp.model.") {
        format!("mm.a.mlp.{key}")
    } else if let Some(rest) = name.strip_prefix("encoder.lfm.lfm.layers.") {
        layer_binding("a.blk", rest)?
    } else if let Some(rest) = name.strip_prefix("depthformer.model.layers.") {
        layer_binding("a.gen.code.blk", rest)?
    } else if let Some(rest) = name.strip_prefix("decoder.lfm.layers.") {
        layer_binding("a.gen.wav.tfm.blk", rest)?
    } else {
        match name.as_str() {
            "encoder.lfm.lfm.embedding_norm.weight" => "a.post_ln.weight",
            "depthformer.model.embedding_norm.weight" => "a.gen.code.output_norm.weight",
            "depth_linear.weight" => "a.gen.code.proj_in.weight",
            "depth_linear.bias" => "a.gen.code.proj_in.bias",
            "mask_embedding" => "a.gen.code.mask_embd",
            "codebook_embedding.weight" => "a.gen.code.out_embd.weight",
            "quantizer.project_out.weight" => "a.gen.wav.quant.first.out_proj.weight",
            "quantizer.project_out.bias" => "a.gen.wav.quant.first.out_proj.bias",
            "from_quantizer.weight" => "a.gen.wav.tfm.in_proj.weight",
            "from_quantizer.bias" => "a.gen.wav.tfm.in_proj.bias",
            "decoder.lfm.embedding_norm.weight" => "a.gen.wav.tfm.output_norm.weight",
            "decoder.lin.weight" => "a.gen.wav.tfm.out_proj.weight",
            "decoder.lin.bias" => "a.gen.wav.tfm.out_proj.bias",
            _ => bail!("unknown LFM3-Audio weight {name}"),
        }
        .to_owned()
    };
    Ok(GgufBinding {
        name: name.clone(),
        tensor,
        shape: shape.clone(),
        slice,
    })
}

fn layer_binding(prefix: &str, rest: &str) -> Result<String> {
    let (layer, name) = rest
        .strip_suffix(".weight")
        .and_then(|s| s.split_once('.'))
        .context("invalid audio layer weight name")?;
    let op = match name {
        "operator_norm" => "ln1",
        "ffn_norm" => "ln2",
        "post_operator_norm" => "attn_post_norm",
        "post_ffn_norm" => "ffn_post_norm",
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.q_norm" | "self_attn.q_layernorm" => "attn_q_norm",
        "self_attn.k_norm" | "self_attn.k_layernorm" => "attn_k_norm",
        "self_attn.o_proj" | "self_attn.out_proj" => "attn_out",
        "self_attn.gate_proj" => "attn_gate",
        "conv.in_proj" => "conv_pw1",
        "conv.out_proj" => "conv_pw2",
        "conv.conv" => "conv_dw",
        "feed_forward.w1" => "ffn_gate",
        "feed_forward.w2" => "ffn_down",
        "feed_forward.w3" => "ffn_up",
        _ => bail!("unknown audio layer weight {name}"),
    };
    Ok(format!("{prefix}.{layer}.{op}.weight"))
}
