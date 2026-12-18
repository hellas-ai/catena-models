//! Inspect the BF16 GGUF voice plan without opening a GPU or faulting in the weights.
use anyhow::{Context, Result, ensure};
use catena_models::{
    harness::{Arg, Tensor, Tensors},
    lfm3_audio::Checkpoint,
    model::configured_gpu_dialect,
};
use std::{collections::BTreeSet, fs, path::PathBuf};

fn main() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("LFM3_MODEL_DIR").context("set LFM3_MODEL_DIR")?);
    let ck = Checkpoint::from_gguf(
        &dir.join("LFM3-Audio-2B-BF16.gguf"),
        &dir.join("mmproj-LFM3-Audio-2B-BF16.gguf"),
    )?;
    let dialect = configured_gpu_dialect()?;
    let tensors = ck.tensors();
    let voice = ck.voice(&tensors, dialect)?;
    let info = |t: &Tensor| -> Result<(u64, bool)> {
        let s = tensors.stored(&t.file, &t.name)?;
        let unit = s.dtype.bitsize().div_ceil(8) as u64;
        Ok((
            unit * s.shape.iter().map(|v| *v as u64).product::<u64>(),
            s.offset.is_multiple_of(unit),
        ))
    };
    // Local registers whole files for aligned HIP tensors. Inspection also
    // maps tensors, so include it and count each file once.
    let mut raw = voice.weights().cloned().collect::<BTreeSet<_>>();
    let n = raw.len();
    raw.extend(
        voice
            .inspect()
            .calls
            .into_iter()
            .flat_map(|c| c.args)
            .filter_map(|a| {
                if let Arg::Tensor(t) = a {
                    Some(t)
                } else {
                    None
                }
            }),
    );
    let (mut aligned, mut copied) = (0, 0);
    let mut files = BTreeSet::new();
    for t in &raw {
        let (size, ok) = info(t)?;
        if ok {
            aligned += size;
            files.insert(t.file.clone());
        } else {
            copied += size;
        }
    }
    let mut registered = 0;
    for name in files {
        registered += fs::metadata(dir.join(name))?.len();
    }
    // Local::load uploads setup inputs one call at a time, retaining the outputs.
    let mut prepared = 0;
    let mut peak_upload = 0;
    for c in &voice.program().setup {
        let [Arg::Tensor(t), Arg::U64(_), Arg::U64(count)] = c.args.as_slice() else {
            anyhow::bail!("unexpected setup input")
        };
        ensure!(
            c.entry.starts_with("lfm3-audio.weights."),
            "unexpected setup kernel"
        );
        let bytes = match c.entry.rsplit('-').next() {
            Some("bf16") => 2,
            Some("f32") => 4,
            _ => anyhow::bail!("unknown dtype"),
        };
        prepared += bytes * count;
        peak_upload = peak_upload.max(info(t)?.0);
    }
    let stats = serde_json::json!({
        "dialect": format!("{dialect:?}"),
        "direct": n,
        "inspection_extra": raw.len()-n,
        "raw_aligned": aligned,
        "raw_unaligned": copied,
        "hip_registered_files": registered,
        "setup_calls": voice.program().setup.len(),
        "setup_result": prepared,
        "largest_temporary_input": peak_upload
    });
    println!("{stats}");
    Ok(())
}
