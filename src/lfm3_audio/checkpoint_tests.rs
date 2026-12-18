use super::*;
use crate::{catena, harness::local::Local, qwen::fused::append_hex};
use catena_lang::runtime::{MemOwn, Value};

fn one_buffer(output: Vec<Value<'static>>) -> Result<MemOwn> {
    match <[Value; 1]>::try_from(output) {
        Ok([Value::MemOwn(buffer)]) => Ok(buffer),
        _ => bail!("invalid LFM3-Audio buffer output"),
    }
}

#[test]
fn video_prompt_wraps_timestamped_pairs_in_order() -> Result<()> {
    let expanded = expand_video_span(
        "user\n<|vision_start|><|video|><|vision_end|>Describe this.\nassistant\n",
        &[0.25, 1.25],
        2,
    )?;
    assert_eq!(
        expanded,
        concat!(
            "user\n<|vision_start|>",
            "<0.2 seconds><|vision_start|><|video|><|video|><|vision_end|>",
            "<1.2 seconds><|vision_start|><|video|><|video|><|vision_end|>",
            "<|vision_end|>Describe this.\nassistant\n"
        )
    );
    assert_eq!(video_token_starts(&[0, 9, 9, 1, 2, 9, 9, 3], 9, 2)?, [1, 5]);
    assert!(video_token_starts(&[0, 9, 1, 9, 9, 3], 9, 2).is_err());
    Ok(())
}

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
    let transcription = run([0, 0, 100, 0, 7, 6, 0, 0, 0], 42, 0, false)?;
    assert_eq!(&transcription[..6], &[1, 0, 101, 0, 7, 5]);
    let spoken = run([0, 1, 100, 0, 8, 6, 0, 0, 0], 0, 2016, false)?;
    assert_eq!(&spoken[..8], &[0, 1, 101, 1, 5, 5, 1, 1]);
    Ok(())
}

#[test]
#[ignore = "requires a GPU toolchain and GPU"]
fn omni_speech_penalty_expires_only_the_oldest_occurrence() -> Result<()> {
    let update = catena::definitions(
        include_str!("../catena/lfm3_audio.hex"),
        &["stdlib.lfm3-audio.remember."],
    )
    .replace("{{AUDIO_PENALTY_WINDOW}}", "0000000000000040")
    .replace(
        "(def program stdlib.lfm3-audio.remember.into :",
        "(def program lfm3-audio.test-remember :",
    );
    let mut source = include_str!("../catena/memory.hex").to_owned();
    append_hex(&mut source, &update);
    let dialect = crate::model::configured_gpu_dialect()?;
    let (runtime, artifact) = catena::load_runtime(catena::runtime_sources(&source), dialect)?;

    let mut frame = [7; 12];
    frame[1] = 3;
    let mut codes = vec![0; 65 * 12];
    codes[0..12].fill(3);
    codes[61 * 12] = 3;
    codes[64 * 12..].copy_from_slice(&frame);
    let mut seen = vec![0.0; 12 * 2017];
    for book in 0..12 {
        seen[book * 2017 + 3] = 1.0;
        seen[book * 2017] = 63.0;
    }
    seen[3] = 2.0;
    seen[0] = 62.0;
    let counts = one_buffer(artifact.exec_values(
        "lfm3-audio.test-remember",
        vec![
            runtime.mem_u64(&frame)?.into(),
            runtime.mem_u64(&[0, 65, 65, 0, 2, 0, 1, 0, 0])?.into(),
            runtime.mem_u64(&codes)?.into(),
            runtime.mem_f32(&seen)?.into(),
            12_u64.into(),
        ],
    )?)?
    .try_to_f32_vec()?;
    assert_eq!(counts[3], 1.0);
    assert_eq!(counts[7], 1.0);
    assert_eq!(counts[2017 + 3], 1.0);
    assert_eq!(counts[2 * 2017 + 3], 0.0);
    Ok(())
}

/// Expose the encoder and depth scorer only in this test, so their outputs can
/// be compared without sampling or compiling the full generation loop.
#[test]
#[ignore = "requires the Hugging Face checkpoint, GPU toolchain, and GPU"]
fn checkpoint_stages_match_reference() -> Result<()> {
    let model = std::env::var("LFM3_AUDIO_TEST_MODEL").ok();
    let checkpoint = Checkpoint::resolve_model(model.as_deref().unwrap_or(REPO))?;
    let dialect = crate::model::configured_gpu_dialect()?;
    let local = Local::new(checkpoint.tensors(), dialect)?;
    let mut voice = checkpoint.voice(&local, dialect)?;
    let mut source = voice.program.source.clone();
    for entry in ["encode-input", "prompt-audio", "prompt-text", "prepare"] {
        source = source.replace(
            &format!("(def program lfm3-audio.{entry} :"),
            &format!("(def program stdlib.lfm3-audio.{entry} :"),
        );
    }
    // These entry points are also called internally. Rename their callers
    // with the definitions so the complete graph still resolves.
    for name in ["encode", "depth-logits"] {
        source = source.replace(
            &format!("stdlib.lfm3-audio.{name} "),
            &format!("lfm3-audio.{name} "),
        );
    }
    for entry in [setup::STEP, stream::STREAM] {
        source = source.replace(
            &format!("(def program {entry} :"),
            &format!("(def program stdlib.unused-{entry} :"),
        );
    }
    let program = local.load(&Program {
        source,
        setup: voice.program.setup.clone(),
    })?;
    local.prepare(voice.weights())?;
    let inspected = local.run(
        &program,
        &voice.inspect(),
        &mut Default::default(),
        None,
        &mut |_, _| true,
    )?;
    voice.inspected(&inspected)?;
    let run = |entry: &str, inputs: Vec<Buffer>, scalars: Vec<Arg>, weights: &[Arg]| {
        let mut args: Vec<Arg> = inputs.iter().map(|b| Arg::Input(b.name.clone())).collect();
        args.extend(scalars);
        args.extend(weights.iter().cloned());
        let plan = Plan {
            inputs,
            calls: vec![Call {
                entry: entry.into(),
                args,
                bind: vec![Some("out".into())],
            }],
            outputs: vec![Output {
                slot: "out".into(),
                max_bytes: u64::MAX,
            }],
            ..Plan::default()
        };
        let mut outputs = local.run(
            &program,
            &plan,
            &mut Default::default(),
            None,
            &mut |_, _| true,
        )?;
        outputs
            .pop()
            .map(|(_, bytes)| bytes)
            .context("missing stage output")
    };
    let f32s = |name: &str, values: Vec<f32>| Buffer {
        name: name.into(),
        data: Data::F32(values),
    };
    let clip: Vec<_> = (0..633)
        .map(|i| (0.25 * (std::f64::consts::TAU * 440.0 * i as f64 / 16000.0).sin()) as f32)
        .collect();
    let encoded = run(
        "lfm3-audio.encode",
        vec![f32s("mel", audio::log_mel(&clip)?)],
        vec![Arg::U64(3)],
        &voice.weights.encode,
    )?;
    let long_clip: Vec<_> = (0..160_000)
        .map(|i| (0.25 * (std::f64::consts::TAU * 440.0 * i as f64 / 16000.0).sin()) as f32)
        .collect();
    let mel = audio::log_mel(&long_clip)?;
    let frames = (mel.len() / audio::MELS) as u64;
    let encoder_prefill = run(
        "lfm3-audio.encode",
        vec![f32s("mel", mel)],
        vec![Arg::U64(frames)],
        &voice.weights.encode,
    )?;
    // BF16 rows, two to each F32 word of the upload.
    let projected: Vec<u16> = (0..12 * 1024)
        .map(|i| ((((i % 127 - 63) as f32) / 64.0).to_bits() >> 16) as u16)
        .collect();
    let packed = projected
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(pair[0]) | (u32::from(pair[1]) << 16)))
        .collect();
    let logits = run(
        "lfm3-audio.depth-logits",
        vec![
            f32s("projected", packed),
            Buffer {
                name: "vocab".into(),
                data: Data::U64(vec![2017; 12]),
            },
        ],
        Vec::new(),
        &voice.weights.depth,
    )?;
    let spectra = run(
        "lfm3-audio.decode",
        vec![Buffer {
            name: "codes".into(),
            data: Data::U64((0..12).collect()),
        }],
        vec![Arg::U64(1)],
        &voice.weights.decode,
    )?;
    let spectra = floats(&spectra);

    // Samples from LiquidAI's BF16 Transformers implementation using the same inputs.
    compare(
        "encoder",
        &bf16(&encoded),
        2048,
        &[0, 1, 7, 255, 511, 789, 1024, 1800],
        &[
            -0.05908, -0.20215, -0.12256, -0.13770, 0.14551, 0.00078, 0.02112, 0.23438,
        ],
        0.025,
    )?;
    compare(
        "encoder prefill",
        &bf16(&encoder_prefill),
        125 * 2048,
        &[
            0,
            255,
            31 * 2048 + 7,
            32 * 2048 + 255,
            64 * 2048 + 511,
            124 * 2048 + 789,
        ],
        &[0.01453, -0.15625, -0.01611, -0.09570, -0.00824, -0.00374],
        0.025,
    )?;
    compare(
        "depth",
        &bf16(&logits),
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
    let pcm = audio::inverse_spectra(&spectra, &voice.window)?;
    assert_eq!(pcm.len(), audio::SAMPLES_PER_CODE);
    Ok(())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
        .collect()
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
