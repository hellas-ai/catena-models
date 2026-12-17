use anyhow::{Context, Result, ensure};
use catena_lang::runtime::{GpuDialect, Runtime, Value};
use catena_models::{
    catena::{compile_sources, core_sources},
    harness::{
        Executor, Speak,
        local::{Checkpoint, Local},
    },
    tts::{self, Mms, Sampling},
    weights::bf16,
};
use std::path::Path;

fn length_source() -> Vec<String> {
    let model = tts::graph::SOURCE
        .replace("tts.", "stdlib.tts.")
        .replace("stdlib.stdlib.tts.", "stdlib.tts.");
    [
        include_str!("../src/catena/memory.hex"),
        include_str!("../src/catena/numeric.hex"),
        include_str!("../src/catena/resources.hex"),
        include_str!("../src/catena/cooperative.hex"),
        &model,
        r#"
(def program check-length : {((cap.own mem) val)} -> ((cap.own mem) val) =
 ([header.] ((const.u64.0x0000000000000002) stdlib.models.memory.alloc-u64 [result.])
 {[.header] (const.u64.0x0000000000000001) [.result]} stdlib.tts.prealloc.metadata))
"#,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

#[test]
fn preallocated_metadata_compiles() -> Result<()> {
    let source = length_source();
    for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
        let module = compile_sources(
            core_sources()
                .map(|s| -> &str { s })
                .chain(source.iter().map(String::as_str)),
            dialect,
        )?;
        ensure!(
            !module.source.contains("catena_host_read"),
            "unexpected HostRead dependency"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires HIP GPU"]
fn device_length_metadata() -> Result<()> {
    let source = length_source();
    let mut rt = Runtime::new(GpuDialect::Hip)?;
    let artifact = rt.load(compile_sources(
        core_sources()
            .map(|s| -> &str { s })
            .chain(source.iter().map(String::as_str)),
        GpuDialect::Hip,
    )?)?;
    for (value, frames) in [
        (1., 1),
        (1875., 1875),
        (0., 0),
        (-1., 0),
        (1.5, 0),
        (1876., 0),
        (f32::NAN, 0),
        (f32::INFINITY, 0),
        (f32::NEG_INFINITY, 0),
    ] {
        let header = rt.mem_f32(&[value])?;
        let [Value::MemOwn(result)] = artifact.exec("check-length", [header.into()])? else {
            anyhow::bail!("wrong metadata ABI")
        };
        let actual = result.try_to_u64_vec()?;
        ensure!(
            actual == [frames * 256, u64::from(frames == 0)],
            "{value}: unexpected metadata {actual:?}"
        );
    }
    Ok(())
}

fn reference_dump(dir: &Path, name: &str) -> Result<Vec<f32>> {
    Ok(std::fs::read(dir.join(format!("{name}.f32")))?
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect())
}

fn assert_dump(dir: &Path, name: &str, values: &[f32]) -> Result<()> {
    let reference = reference_dump(dir, name)?;
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite capture: {name}"
    );
    if matches!(name, "duration_noise" | "latent_noise") {
        let common = values.len().min(reference.len());
        ensure!(
            values[..common] == reference[..common],
            "RNG changed: {name}"
        );
    } else if name == "durations" {
        ensure!(values.len() == reference.len(), "duration shape changed");
        ensure!(
            values
                .iter()
                .zip(&reference)
                .all(|(x, y)| (x - y).abs() <= 1.),
            "duration drift exceeds one frame"
        );
    } else if name == "stats" {
        ensure!(values.len() == reference.len(), "stats shape changed");
        let error = values
            .iter()
            .zip(&reference)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>();
        let norm = reference.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
        ensure!(
            (error / norm).sqrt() <= 0.02,
            "encoder stats NRMS exceeds 2%"
        );
    } else {
        // One-frame duration changes shift noise alignment and waveform phase.
        // Validate signal energy here; kernel references test arithmetic itself.
        let rms = |xs: &[f32]| {
            (xs.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / xs.len() as f64).sqrt()
        };
        let ratio = rms(values) / rms(&reference);
        ensure!(
            (0.5..=2.).contains(&ratio),
            "signal RMS changed excessively: {name}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires HIP GPU, cached MMS weights, and /tmp/mms-single-baseline"]
fn exported_single_call_is_valid_and_repeatable() -> Result<()> {
    let dir = tts::snapshot("facebook/mms-tts-eng")?;
    let local = Local::new(Checkpoint::new(&dir), GpuDialect::Hip)?;
    let open = |debug| Mms::open(&dir, &local, Sampling::default(), debug);
    let (debug, normal) = (open(true)?, open(false)?);
    let program = local.load(debug.program())?;
    let run = |model: &Mms, speed| -> Result<Vec<(String, Vec<u8>)>> {
        let plan = model.plan(Speak {
            text: "Hi.",
            voice: "default",
            speed,
        })?;
        Ok(local.run(
            &program,
            &plan,
            &mut Default::default(),
            None,
            &mut |_, _| true,
        )?)
    };
    let ids = debug.tokens("Hi.")?;
    let baseline = Path::new("/tmp/mms-single-baseline");
    let outputs = run(&debug, 1.)?;
    let wave = debug.decode(&view(&outputs))?.samples;
    assert_dump(baseline, "waveform", &wave)?;
    for (name, is_bf16) in tts::CAPTURES {
        let bytes = &outputs
            .iter()
            .find(|(slot, _)| slot == name)
            .with_context(|| format!("missing capture {name}"))?
            .1;
        let data: Vec<f32> = if is_bf16 {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| f32::from_bits((u16::from_le_bytes(*v) as u32) << 16))
                .collect()
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        };
        let count = match name {
            "durations" => ids.len(),
            "stats" => ids.len() * 384,
            "duration_noise" => ids.len() * 2,
            _ => 192 * wave.len() / 256,
        };
        assert_dump(baseline, name, &data[..count])?;
    }
    let normal = normal.decode(&view(&run(&normal, 1.)?))?.samples;
    ensure!(
        normal
            .iter()
            .map(|v| v.to_bits())
            .eq(wave.iter().map(|v| v.to_bits())),
        "normal/debug waveforms differ"
    );
    let invalid = run(&debug, 1e-20)?;
    let result = &invalid
        .iter()
        .find(|(slot, _)| slot == tts::RESULT)
        .context("missing failure metadata")?
        .1;
    ensure!(
        result.as_slice() == [0u64.to_le_bytes(), 1u64.to_le_bytes()].concat(),
        "invalid duration accepted"
    );
    Ok(())
}

fn view(outputs: &[(String, Vec<u8>)]) -> Vec<(&str, &[u8])> {
    outputs
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect()
}

fn convolution_source() -> Vec<String> {
    let mut source = length_source();
    for helper in [
        include_str!("../src/catena/state_buffers.hex"),
        include_str!("../src/catena/qwen35_batch_projection.hex"),
        include_str!("../src/catena/bf16_simt.hex"),
        include_str!("../src/catena/bf16_attention.hex"),
        include_str!("../src/catena/whisper.hex"),
    ] {
        source.push(helper.to_owned());
    }
    source.push(r#"
(def program bounded-conv : {((cap.own mem) val) ((cap.ref mem) val) ((cap.ref mem) val) ((cap.own mem) val) ((cap.own mem) val) (u64 val) (u64 val) (u64 val) (u64 val) (u64 val) (u64 val) (u64 val) (u64 val)} -> ((cap.own mem) val) =
 ([x w b metadata out capacity out-capacity ci ks dilation stride pad transpose.]
 {[.x] [.w] [.b] [.capacity] [.out-capacity] [.ci] (const.u64.0x0000000000000003) [.ks] [.dilation] [.stride] [.pad] [.transpose] (const.u64.0x0000000000000001) [.metadata] [.out]} stdlib.tts.prealloc.conv))
(def program reference-conv : {((cap.own mem) val) ((cap.ref mem) val) ((cap.ref mem) val) (u64 val) (u64 val) (u64 val) (u64 val) (u64 val) (u64 val) (u64 val) (u64 val)} -> ((cap.own mem) val) =
 ([x w b frames out-frames ci ks dilation stride pad transpose.]
 {[.x] [.w] [.b] [.frames] [.out-frames] [.ci] (const.u64.0x0000000000000003) [.ks] [.dilation] [.stride] [.pad] [.transpose] (const.u64.0x0000000000000001)} stdlib.tts.conv))
"#.into());
    source
}

#[test]
fn bounded_convolution_compiles_for_both_dialects() -> Result<()> {
    let source = convolution_source();
    for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
        let module = compile_sources(
            core_sources()
                .map(|s| -> &str { s })
                .chain(source.iter().map(String::as_str)),
            dialect,
        )?;
        ensure!(!module.source.contains("catena_bf16_dot"));
    }
    Ok(())
}

#[test]
#[ignore = "requires HIP GPU; bounded convolution tails and poisoned padding"]
fn bounded_convolutions_match_original() -> Result<()> {
    let source = convolution_source();
    let mut rt = Runtime::new(GpuDialect::Hip)?;
    let artifact = rt.load(compile_sources(
        core_sources()
            .map(|s| -> &str { s })
            .chain(source.iter().map(String::as_str)),
        GpuDialect::Hip,
    )?)?;
    for (frames, ci, ks, dilation, stride, pad, transpose) in [
        (257, 2, 3, 3, 1, 3, 0),
        (33, 2, 4, 1, 2, 1, 1),
        (17, 1, 3, 1, 1, 1, 0),
        (19, 3, 3, 2, 1, 2, 0),
        (9, 129, 3, 1, 1, 1, 0),
    ] {
        let x: Vec<f32> = (0..frames * ci)
            .map(|i| (i % 17) as f32 / 32. - 0.25)
            .collect();
        let mut capacity = vec![0x7fc0; 1875 * ci]; // BF16 NaNs must never enter live convolution bounds.
        capacity[..x.len()].copy_from_slice(&bf16(&x));
        let w: Vec<f32> = (0..3 * ci * ks)
            .map(|i| (i % 11) as f32 / 64. - 0.1)
            .collect();
        let w = rt.mem_u16(&bf16(&w))?;
        let bias = rt.mem_u16(&bf16(&[0.125, -0.25, 0.375]))?;
        let metadata = rt.mem_u64(&[(frames * 256) as u64, 0])?;
        let out = rt.mem_u16(&vec![0x40e8; 1875 * stride * 3])?;
        let [Value::MemOwn(actual)] = artifact.exec(
            "bounded-conv",
            [
                rt.mem_u16(&capacity)?.into(),
                w.as_ref().into(),
                bias.as_ref().into(),
                metadata.into(),
                out.into(),
                1875u64.into(),
                (1875 * stride as u64).into(),
                (ci as u64).into(),
                (ks as u64).into(),
                (dilation as u64).into(),
                (stride as u64).into(),
                (pad as u64).into(),
                (transpose as u64).into(),
            ],
        )?
        else {
            anyhow::bail!("bad convolution output")
        };
        let [Value::MemOwn(reference)] = artifact.exec(
            "reference-conv",
            [
                rt.mem_u16(&bf16(&x))?.into(),
                w.as_ref().into(),
                bias.as_ref().into(),
                (frames as u64).into(),
                ((frames * stride) as u64).into(),
                (ci as u64).into(),
                (ks as u64).into(),
                (dilation as u64).into(),
                (stride as u64).into(),
                (pad as u64).into(),
                (transpose as u64).into(),
            ],
        )?
        else {
            anyhow::bail!("bad reference output")
        };
        let actual = actual.try_to_u16_vec()?;
        let reference = reference.try_to_u16_vec()?;
        ensure!(
            actual[..reference.len()] == reference,
            "convolution differs at {frames} frames"
        );
        ensure!(
            actual[reference.len()..].iter().all(|x| *x == 0x40e8),
            "inactive output modified"
        );
    }
    Ok(())
}
