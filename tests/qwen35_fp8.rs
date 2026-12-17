use anyhow::Result;
use catena_models::{
    catena::{InferenceOptions, PrefillDtype, generated_model_source_for_options},
    spec::ModelConfig,
};

fn options() -> InferenceOptions {
    InferenceOptions::default()
        .with_wmma_prefill(true)
        .with_prefill_dtype(PrefillDtype::Fp8)
}

#[test]
fn dense_fp8_graph_uses_native_projections_and_gated_attention() -> Result<()> {
    let source = generated_model_source_for_options(&ModelConfig::qwen35_0_8b(), options())?;
    assert!(!source.contains("{{QUERY_SIZE}}"));
    // Appended FP8 operands must never displace the final norm or vocabulary weights.
    let specs = catena_models::spec::weight_specs(&ModelConfig::qwen35_0_8b())?;
    assert!(source.contains(&format!("[.hidden-final] [.w{}]", specs.len() - 2)));
    assert!(source.contains(&format!("[.normalized-final] [.w{}]", specs.len() - 1)));
    let full = source
        .split("(def program stdlib.qwen35.batch.full :")
        .nth(1)
        .unwrap();
    let full = full
        .split("(def program stdlib.qwen35.batch.linear :")
        .next()
        .unwrap();
    assert!(full.contains("stdlib.qwen3.fp8.attention.run [context.]"));
    assert!(full.contains("stdlib.qwen3.fp8.project-gate"));
    assert!(!full.contains("stdlib.qwen35.dense.project ["));
    let linear = source
        .split("(def program stdlib.qwen35.batch.linear :")
        .nth(1)
        .unwrap();
    let linear = linear
        .split("(def program stdlib.qwen35.batch.branch-full :")
        .next()
        .unwrap();
    assert!(linear.contains("stdlib.qwen3.fp8.project-residual"));
    assert!(linear.contains("stdlib.qwen35.dense.scan-l8"));
    assert!(linear.contains("[.normalized] [.w3]"));
    assert!(linear.contains("[.normalized] [.w4]"));
    // No token-count branch to BF16 attention in the FP8 adapter.
    let adapter = source
        .split("(def program stdlib.qwen3.fp8.attention.run :")
        .nth(1)
        .unwrap();
    assert!(
        adapter
            .lines()
            .take(5)
            .any(|l| l.contains("attention.native"))
    );
    Ok(())
}

#[test]
fn fp8_rejects_unsupported_attention_instead_of_falling_back() {
    let mut config = ModelConfig::qwen35_0_8b();
    config.head_dim = 16;
    config.rope_dimension_count = 16;
    let error = generated_model_source_for_options(&config, options()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("FP8 attention requires head dimensions")
    );
}

#[test]
fn qwen3_short_attention_uses_fp8_residuals() -> Result<()> {
    let source = generated_model_source_for_options(&ModelConfig::qwen3_0_6b(), options())?;
    assert_eq!(
        source
            .matches("(def program stdlib.qwen3.fp8.attention.run :")
            .count(),
        1
    );
    assert!(source.contains("stdlib.qwen3.fp8.precise-attention.short"));
    assert!(source.contains("stdlib.qwen3.fp8.precise-attention.native"));
    Ok(())
}
