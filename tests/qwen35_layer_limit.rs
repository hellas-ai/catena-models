use anyhow::{Context, Result};
use catena_models::{
    catena::{InferenceOptions, PrefillDtype, generated_model_source_for_options},
    spec::{ModelConfig, weight_specs},
};

#[test]
fn prefix_graphs_keep_globals_and_handle_single_attention_types() -> Result<()> {
    let original = ModelConfig::qwen35_0_8b();
    let defaults = InferenceOptions::default().with_wmma_prefill(true);
    let full = generated_model_source_for_options(&original, defaults)?;
    for n in [1, 3, 4, 5, 24] {
        let mut config = original.clone();
        config.num_layers = n;
        let specs = weight_specs(&config)?;
        assert_eq!(specs.first().unwrap().name, "model.embed_tokens.weight");
        assert_eq!(specs[specs.len() - 2].name, "model.norm.weight");
        assert_eq!(specs.last().unwrap().name, "lm_head.weight");
        assert!(
            !specs
                .iter()
                .any(|s| s.name.starts_with(&format!("model.layers.{n}.")))
        );
        for dtype in [PrefillDtype::Bf16, PrefillDtype::Fp8] {
            let source =
                generated_model_source_for_options(&config, defaults.with_prefill_dtype(dtype))?;
            let shadow = source
                .split("(def program stdlib.qwen3.state-shadow :")
                .nth(1)
                .context("state layout")?
                .split("(def program")
                .next()
                .unwrap();
            assert!(shadow.contains(&format!("(const.u64.0x{n:016X})")));
            if n < 4 {
                assert!(source.contains("stdlib.qwen35.apply-linear"));
                assert!(!source.contains("(def program stdlib.qwen35.full-weights"));
                assert!(!source.contains("(def program stdlib.qwen35.branch-full"));
                assert!(!source.contains("(def program stdlib.qwen35.batch.branch-full"));
            }
            if n == 24 && dtype == PrefillDtype::Bf16 {
                assert_eq!(source, full);
            }
        }
    }
    // The same empty-group handling also works for a full-attention-only config.
    let mut config = original;
    config.num_layers = 1;
    config.full_attention_interval = Some(1);
    let source = generated_model_source_for_options(&config, defaults)?;
    assert!(source.contains("stdlib.qwen35.apply-full"));
    assert!(!source.contains("(def program stdlib.qwen35.linear-weights"));
    Ok(())
}

#[test]
fn moe_prefix_graphs_handle_linear_only_and_mixed_attention() -> Result<()> {
    for n in [1, 3, 4, 5] {
        let mut config = ModelConfig::qwen36_35b_a3b();
        config.num_layers = n;
        for wmma in [false, true] {
            for dtype in [PrefillDtype::Bf16, PrefillDtype::Fp8] {
                if !wmma && dtype == PrefillDtype::Fp8 {
                    continue;
                }
                let source = generated_model_source_for_options(
                    &config,
                    InferenceOptions::default()
                        .with_wmma_prefill(wmma)
                        .with_prefill_dtype(dtype),
                )?;
                assert!(source.contains("qwen35.moe.ffn"));
                if n < 4 {
                    assert!(!source.contains("(def program stdlib.qwen35.full-weights"));
                    assert!(!source.contains("(def program stdlib.qwen35.branch-full"));
                }
            }
        }
    }
    Ok(())
}
