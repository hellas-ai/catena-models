//! Text-only Qwen3-VL conditioning for MiniMax H3.
use super::{
    Binding, Component, Conditioning, MODEL, Stage, Weights, argument, check_tensor,
    configured_gpu_dialect, staged,
};
use crate::{
    catena, hfhub, qwen, qwen_checkpoint,
    spec::{ModelConfig, WeightDtype, weight_specs},
};
use anyhow::{Context, Result, anyhow, ensure};
use catena_lang::runtime::{Runtime, Value};
use safetensors::Dtype;
use serde_json::Value as Json;
use tokenizers::Tokenizer;

const LAYERS: usize = 50;
const INDEX: &str = "text_encoder/model.safetensors.index.json";
const CONFIG: &str = "text_encoder/config.json";
const TOKENIZER: &str = "tokenizer/tokenizer.json";
const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
const LAYER_PREFIX: &str = "model.language_model.layers.";

fn selected(name: &str) -> bool {
    name == EMBEDDING
        || name
            .strip_prefix(LAYER_PREFIX)
            .and_then(|suffix| suffix.split_once('.'))
            .and_then(|(layer, _)| layer.parse::<usize>().ok())
            .is_some_and(|layer| layer < LAYERS)
}

fn encoder_config(path: &std::path::Path) -> Result<ModelConfig> {
    let config_json: Json = hfhub::read_json(path)?;
    let mut text = config_json["text_config"].clone();
    ensure!(
        config_json["model_type"] == "qwen3_vl" && text["model_type"] == "qwen3_vl_text",
        "expected the official MiniMax H3 Qwen3-VL text encoder"
    );
    // Text-only positions are identical across the three M-RoPE axes.
    text["model_type"] = Json::from("qwen3");
    let mut config = qwen_checkpoint::parse_config(text, MODEL)?;
    ensure!(
        config.num_layers > LAYERS
            && config.hidden_size == super::TEXT_WIDTH
            && config.head_dim == 128,
        "unexpected MiniMax H3 text encoder dimensions"
    );
    config.num_layers = LAYERS;
    Ok(config)
}

pub(super) fn encode(prompt: &str) -> Result<Conditioning> {
    ensure!(!prompt.is_empty(), "the MiniMax H3 prompt is empty");
    let root = hfhub::resolve_model_files_selected(MODEL, &[TOKENIZER, CONFIG, INDEX], &selected)?;
    let config = encoder_config(&root.join(CONFIG))?;

    let mut tokenizer = Tokenizer::from_file(root.join(TOKENIZER)).map_err(|e| anyhow!("{e}"))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(None)
        .map_err(|e| anyhow!("{e}"))?;
    let encoded = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow!("{e}"))?;
    let ids = encoded
        .get_ids()
        .iter()
        .map(|&id| u64::from(id))
        .collect::<Vec<_>>();
    ensure!(
        !ids.is_empty()
            && ids.len() <= config.max_position_embeddings
            && ids.len() <= super::MAX_PACKED_ROWS
            && ids.iter().all(|&id| id < config.vocabulary_size as u64),
        "MiniMax H3 prompt token IDs or sequence length are outside the encoder's limits"
    );

    let weights = Weights::open_selected(&root.join(INDEX), &selected)?;
    let specs = weight_specs(&config)?
        .into_iter()
        .filter_map(|spec| {
            let suffix = spec.name.strip_prefix("model.")?;
            let name = format!("model.language_model.{suffix}");
            selected(&name).then_some((name, spec.shape, spec.dtype))
        })
        .collect::<Vec<_>>();
    ensure!(
        specs.len() == 1 + LAYERS * 11 && specs[0].0 == EMBEDDING,
        "unexpected Qwen3 encoder weight layout"
    );
    for (name, shape, _) in &specs {
        check_tensor(&weights, name, shape, Dtype::BF16)?;
    }

    let dialect = configured_gpu_dialect()?;
    let mut runtime = Runtime::new(dialect)?;
    let source = qwen::wmma_prefill::encoder_source(&config);
    eprintln!("MiniMax H3 preparing the Qwen3-VL text encoder");
    let module = catena::compile_sources(catena::runtime_sources(&source), dialect)
        .context("compiling the MiniMax H3 text encoder")?;
    let artifact = runtime.load(module)?;
    let binding = |name, shape, dtype| Binding {
        name,
        shape,
        dtype: Dtype::BF16,
        bf16: false,
        f32: dtype == WeightDtype::F32,
    };
    let stages = [
        Stage {
            name: "embedding".into(),
            prefix: String::new(),
            instances: 1,
            map_bf16: true,
            bindings: vec![binding(specs[0].0.clone(), specs[0].1.clone(), specs[0].2)],
        },
        Stage {
            name: "layer".into(),
            prefix: LAYER_PREFIX.into(),
            instances: LAYERS as u64,
            map_bf16: true,
            bindings: specs[1..12]
                .iter()
                .map(|(name, shape, dtype)| {
                    binding(
                        name.strip_prefix(LAYER_PREFIX)
                            .and_then(|suffix| suffix.strip_prefix("0."))
                            .unwrap()
                            .into(),
                        shape.clone(),
                        *dtype,
                    )
                })
                .collect(),
        },
    ];
    let graph: staged::Graph = serde_json::from_str(include_str!("encoder.json"))?;
    let mut component = Component {
        checkpoint: weights,
        stages: &stages,
        prepared: false,
    };
    let result = graph.run(
        &artifact,
        &mut component,
        &runtime,
        [
            ("tokens", runtime.mem_u64(&ids)?.into()),
            ("rows", argument(ids.len())),
        ],
        |_| anyhow::bail!("unexpected Qwen3 encoder batch"),
    )?;
    let [Value::MemOwn(hidden)]: [Value; 1] = result
        .try_into()
        .map_err(|_| anyhow!("unexpected Qwen3 encoder output count"))?
    else {
        anyhow::bail!("unexpected Qwen3 encoder output");
    };
    Ok(Conditioning {
        embeds: hidden.try_to_u16_vec()?,
        tokens: ids.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::bf16_to_f32;
    use std::{fs, path::PathBuf};

    #[test]
    #[ignore = "compiles the Qwen3-VL text encoder using the official model config"]
    fn encoder_compiles_for_cuda() -> Result<()> {
        let root = hfhub::resolve_model_files(MODEL, &[CONFIG])?;
        let config = encoder_config(&root.join(CONFIG))?;
        let source = qwen::wmma_prefill::encoder_source(&config);
        catena::compile_sources(
            catena::runtime_sources(&source),
            catena_lang::runtime::GpuDialect::Cuda,
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "requires official weights, a GPU, and h3encode.py conditioning for prompt.txt"]
    fn encoder_matches_reference() -> Result<()> {
        let fixtures = PathBuf::from(std::env::var("MINIMAX_H3_ENCODER_FIXTURE")?);
        let prompt = fs::read_to_string(fixtures.join("prompt.txt"))?;
        let reference = Conditioning::open(&fixtures.join("conditioning.safetensors"))?;
        let result = encode(&prompt)?;
        assert_eq!(result.tokens, reference.tokens);
        assert_eq!(result.embeds.len(), reference.embeds.len());
        let (error, energy) = result.embeds.into_iter().zip(reference.embeds).fold(
            (0., 0.),
            |(error, energy), (actual, expected)| {
                let expected = f64::from(bf16_to_f32(expected));
                let actual = f64::from(bf16_to_f32(actual));
                (
                    error + (actual - expected).powi(2),
                    energy + expected.powi(2),
                )
            },
        );
        let relative = (error / energy).sqrt();
        eprintln!("Qwen3-VL layer-50 conditioning relative RMS error: {relative:.6}");
        ensure!(
            relative < 0.02,
            "Qwen3-VL conditioning differs from reference"
        );
        Ok(())
    }
}
