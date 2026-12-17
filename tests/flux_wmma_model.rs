//! One default-path 512x512 generation; no prompt/seed/reference matrix.
use anyhow::Result;
use catena_models::{
    flux::{Flux, Shape, config},
    harness::{
        Executor, Paint,
        local::{Checkpoint, Local},
    },
};

#[test]
#[ignore = "requires a supported HIP/CUDA GPU and cached Flux Klein 4B weights; renders only 512x512"]
fn default_pipeline_512() -> Result<()> {
    let snapshot = config::snapshot("black-forest-labs/FLUX.2-klein-4B")?;
    let output = std::env::var_os("FLUX_WMMA_OUTPUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/tmp/flux-wmma-default512.png".into());
    let local = Local::new(
        Checkpoint::new(&snapshot),
        catena_models::model::configured_gpu_dialect()?,
    )?;
    let model = Flux::open(&snapshot, &local, false)?;
    let program = local.load(&model.program(Shape {
        width: 512,
        height: 512,
        steps: 4,
    })?)?;
    let plan = model.plan(Paint {
        prompt: "A red fox sitting in a snowy forest",
        seed: 42,
        width: 512,
        height: 512,
        steps: 4,
    })?;
    let outputs = local.run(
        &program,
        &plan,
        &mut Default::default(),
        None,
        &mut |_, _| true,
    )?;
    let outputs: Vec<_> = outputs
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    std::fs::write(output, model.decode(&outputs)?.png(512, 512)?)?;
    Ok(())
}
