use super::*;

#[test]
#[ignore = "requires a GPU toolchain and GPU"]
fn device_schedule_handles_eos_and_the_reply_budget() -> Result<()> {
    let mut source = include_str!("../catena/memory.hex").to_owned();
    let decision = catena::definitions(
        include_str!("../catena/lfm3_audio.hex"),
        &["stdlib.lfm3-audio.decision.", "stdlib.lfm3-audio.any-eos"],
    )
    .replace(
        "(def program stdlib.lfm3-audio.decision.into :",
        "(def program lfm3-audio.test-decision :",
    );
    append_hex(&mut source, &decision);
    let dialect = crate::model::configured_gpu_dialect()?;
    let (runtime, artifact) = catena::load_runtime(catena::runtime_sources(&source), dialect)?;
    let run = |before: [u64; 9], token: u64, code: u64, exhausted: bool| -> Result<Vec<u64>> {
        let output = artifact.exec_values(
            "lfm3-audio.test-decision",
            vec![
                runtime.mem_u64(&[token])?.into(),
                runtime.mem_u64(&[code; 12])?.into(),
                before[2].into(),
                exhausted.into(),
                runtime.mem_u64(&before)?.into(),
                1_u64.into(),
            ],
        )?;
        let [Value::MemOwn(progress)] = output.as_slice() else {
            bail!("invalid device schedule result");
        };
        Ok(progress.try_to_u64_vec()?)
    };
    // Text block completes, then speech EOS returns to plain text without appending a frame.
    let audio = run([5, 0, 100, 0, 1, 1, 0, 0, 0], 42, 0, false)?;
    assert_eq!(&audio[..6], &[6, 0, 101, 0, 2, 12]);
    let plain = run(audio.try_into().unwrap(), 0, 2016, false)?;
    assert_eq!(&plain[..8], &[6, 0, 102, 0, 0, 11, 1, 1]);
    // Text EOS needs a closing role token. The remaining batch slots are idle.
    let pending = run(plain.try_into().unwrap(), 125014, 0, false)?;
    assert_eq!(&pending[..6], &[7, 0, 103, 0, 6, 10]);
    let closed = run(pending.try_into().unwrap(), 0, 0, false)?;
    assert_eq!(&closed[..9], &[7, 0, 104, 1, 5, 9, 2, 0, 124900]);
    let idle = run(closed.try_into().unwrap(), 0, 0, false)?;
    assert_eq!(&idle[..5], &[7, 0, 104, 1, 5]);
    let capped = run([0, 1, 100, 0, 2, 8, 0, 0, 0], 0, 0, true)?;
    assert_eq!(&capped[..9], &[0, 1, 101, 1, 5, 7, 2, 0, 124900]);
    Ok(())
}

/// Expose the encoder and depth scorer only in this test, so their outputs can
/// be compared without sampling or compiling the full generation loop.
#[test]
#[ignore = "requires the Hugging Face checkpoint, GPU toolchain, and GPU"]
fn checkpoint_stages_match_reference() -> Result<()> {
    let Checkpoint(mut assets) = Checkpoint::resolve()?;
    let dialect = crate::model::configured_gpu_dialect()?;
    let source = assets
        .source()?
        .replace(
            "(def program lfm3-audio.prepare :",
            "(def program stdlib.lfm3-audio.prepare :",
        )
        .replace(
            "(def program lfm3-audio.advance :",
            "(def program stdlib.lfm3-audio.advance :",
        )
        .replace(
            "(def program stdlib.lfm3-audio.encode :",
            "(def program lfm3-audio.encode :",
        )
        .replace(
            "(def program stdlib.lfm3-audio.depth-logits :",
            "(def program lfm3-audio.depth-logits :",
        );
    let (runtime, artifact) = catena::load_runtime(catena::runtime_sources(&source), dialect)?;
    let run = |export, weights: &mut Weights, bindings: &[Binding], args: Vec<Value<'static>>| {
        for binding in bindings {
            weights.prepare_tensor(&runtime, &binding.0, binding.2)?;
        }
        let refs = bindings
            .iter()
            .map(|binding| weights.gpu_ref(&binding.0).map(Value::from))
            .collect::<Result<Vec<_>>>()?;
        let args = args.into_iter().chain(refs).collect();
        let output = artifact.exec_values(export, args)?;
        match <[Value; 1]>::try_from(output) {
            Ok([Value::MemOwn(buffer)]) => Ok(buffer),
            _ => bail!("invalid output from {export}"),
        }
    };
    let clip: Vec<_> = (0..633)
        .map(|i| (0.25 * (std::f64::consts::TAU * 440.0 * i as f64 / 16000.0).sin()) as f32)
        .collect();
    let mel = audio::log_mel(&clip)?;
    let encoded = run(
        "lfm3-audio.encode",
        &mut assets.main,
        &assets.bindings.encode,
        vec![runtime.mem_f32(&mel)?.into(), 3_u64.into()],
    )?;
    let projected: Vec<_> = (0..12 * 1024)
        .map(|i| ((((i % 127 - 63) as f32) / 64.0).to_bits() >> 16) as u16)
        .collect();
    let logits = run(
        "lfm3-audio.depth-logits",
        &mut assets.main,
        &assets.bindings.depth,
        vec![
            runtime.mem_u16(&projected)?.into(),
            runtime.mem_u64(&[2017; 12])?.into(),
        ],
    )?;
    let spectra = run(
        "lfm3-audio.decode",
        &mut assets.codec,
        &assets.bindings.decode,
        vec![
            runtime.mem_u64(&(0..12).collect::<Vec<_>>())?.into(),
            1_u64.into(),
        ],
    )?
    .try_to_f32_vec()?;

    // Samples from LiquidAI's BF16 Transformers implementation using the same inputs.
    compare(
        "encoder",
        &bf16(encoded)?,
        2048,
        &[0, 1, 7, 255, 511, 789, 1024, 1800],
        &[
            -0.05908, -0.20215, -0.12256, -0.13770, 0.14551, 0.00078, 0.02112, 0.23438,
        ],
        0.025,
    )?;
    compare(
        "depth",
        &bf16(logits)?,
        12 * 2017,
        &[0, 1, 7, 2000, 2017, 12000, 22000, 24199],
        &[
            -5.1875, -6.40625, -8.75, 0.37695, -1.71875, -0.58984, -3.01563, -5.625,
        ],
        0.25,
    )?;
    compare(
        "codec",
        &spectra,
        6 * audio::SPECTRUM,
        &[0, 1, 11, 220, 532, 648, 2000, 7589],
        &[
            -3.296875, -3.71875, -2.828125, -5.5, -6.59375, 0.54297, -4.90625, 1.36719,
        ],
        0.25,
    )?;
    let pcm = audio::inverse_spectra(&spectra, &assets.window)?;
    assert_eq!(pcm.len(), audio::SAMPLES_PER_CODE);
    Ok(())
}

fn bf16(buffer: MemOwn) -> Result<Vec<f32>> {
    Ok(buffer
        .try_to_u16_vec()?
        .into_iter()
        .map(|bits| f32::from_bits(u32::from(bits) << 16))
        .collect())
}

fn compare(
    stage: &str,
    actual: &[f32],
    length: usize,
    positions: &[usize],
    expected: &[f32],
    tolerance: f32,
) -> Result<()> {
    ensure!(
        actual.len() == length,
        "{stage} produced {} values",
        actual.len()
    );
    for (&i, &expected) in positions.iter().zip(expected) {
        ensure!(
            (actual[i] - expected).abs() <= tolerance,
            "{stage}[{i}] = {}, expected {expected}",
            actual[i],
        );
    }
    Ok(())
}
