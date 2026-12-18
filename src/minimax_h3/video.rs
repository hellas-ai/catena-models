use anyhow::{Result, bail};
use catena_lang::runtime::{MemOwn, Value};

use super::{Component, Geometry, Kernel, VaeConfig, argument, latent_stats, staged};

pub(super) fn decode(
    kernel: &Kernel,
    mut component: Component<'_>,
    graph: &staged::Graph,
    latents: MemOwn,
    config: &VaeConfig,
    geometry: &Geometry,
    mut write_frames: impl FnMut(&[f32]) -> Result<()>,
) -> Result<()> {
    let [_, _, frames, height, width] = geometry.video_shape();
    let stats = latent_stats(kernel, config, 24)?;
    graph.run(
        &kernel.artifact,
        &mut component,
        &kernel.runtime,
        [
            ("latents", latents.into()),
            ("stats", stats.into()),
            ("frames", argument(frames)),
            ("height", argument(height)),
            ("width", argument(width)),
            ("chunks", argument(geometry.chunks)),
        ],
        |batch| match batch {
            Value::MemOwn(frames) => write_frames(&frames.try_to_f32_vec()?),
            _ => bail!("invalid video frame batch"),
        },
    )?;
    Ok(())
}
