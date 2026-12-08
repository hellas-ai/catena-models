use super::*;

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
    let source = std::env::var("LFM3_AUDIO_TEST_MODEL").ok();
    let Checkpoint(mut assets) = Checkpoint::resolve_model(source.as_deref().unwrap_or(REPO))?;
    let dialect = crate::model::configured_gpu_dialect()?;
    let mut source = assets.source(dialect)?;
    for entry in [
        "encode-input",
        "prompt-audio",
        "prompt-text",
        "prepare",
        "advance",
    ] {
        source = source.replace(
            &format!("(def program lfm3-audio.{entry} :"),
            &format!("(def program stdlib.lfm3-audio.{entry} :"),
        );
    }
    let source = source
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
    let long_clip: Vec<_> = (0..160_000)
        .map(|i| (0.25 * (std::f64::consts::TAU * 440.0 * i as f64 / 16000.0).sin()) as f32)
        .collect();
    let mel = audio::log_mel(&long_clip)?;
    let encoder_prefill = run(
        "lfm3-audio.encode",
        &mut assets.main,
        &assets.bindings.encode,
        vec![
            runtime.mem_f32(&mel)?.into(),
            ((mel.len() / audio::MELS) as u64).into(),
        ],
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
        assets.codec.as_mut().unwrap_or(&mut assets.main),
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
        "encoder prefill",
        &bf16(encoder_prefill)?,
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

/// Compare the old attention kernels and the candidate on the same GPU inputs.
#[test]
#[ignore = "requires a HIP GPU and the LFM3-Audio checkpoint"]
fn prefill_attention_benchmark() -> Result<()> {
    use crate::weights::{bf16_to_f32, f32_to_bf16};
    use std::time::Instant;

    let Checkpoint(assets) = Checkpoint::resolve()?;
    let mut source = crate::lfm3::audio_backbone(
        &assets.config,
        InferenceOptions::default().with_wmma_prefill(true),
        false,
    )?;
    append_hex(
        &mut source,
        include_str!("../catena/lfm3_online_attention.hex"),
    );
    append_hex(
        &mut source,
        include_str!("../catena/lfm3_audio_online_attention.hex"),
    );
    append_hex(
        &mut source,
        &catena::definitions(
            include_str!("../catena/whisper.hex"),
            &["stdlib.whisper.exp-nonpositive"],
        ),
    );
    append_hex(
        &mut source,
        &catena::definitions(
            include_str!("../catena/lfm3_audio.hex"),
            &[
                "stdlib.lfm3-audio.dot",
                "stdlib.lfm3-audio.score.",
                "stdlib.lfm3-audio.max",
                "stdlib.lfm3-audio.mass",
                "stdlib.lfm3-audio.weighted",
                "stdlib.lfm3-audio.context.",
            ],
        ),
    );
    let own = "((cap.own mem) val)";
    let u = "(u64 val)";
    let c = |n: u64| format!("(const.u64.0x{n:016X})");
    let mut wrappers = String::new();
    for (name, body) in [
        ("encoder-reference", format!(
            "({{[.rows] {} }} stdlib.models.memory.u64.mul [queries.])
             ({{[.queries] {} }} stdlib.models.memory.u64.mul [scores-size.])
             ({{[.queries] {} }} stdlib.models.memory.u64.mul [out-size.])
             ({{{} {}}} stdlib.models.memory.u64.equal [causal.])
             ({{[.q] [.k] {} [.rows] {} {} {} [.causal] [.scale] [.scores-size] [.scores-size]}} stdlib.lfm3-audio.score.run [scores.])
             ({{[.scores] [.v] {} [.rows] {} {} {} [.causal] [.out-size] [.out-size]}} stdlib.lfm3-audio.context.run [raw.])
             ({{[.scores] [.raw]}} stdlib.models.resources.free-bf16-before [out.])",
            c(8), c(32), c(96), c(0), c(0), c(32), c(8), c(4), c(96), c(32), c(8), c(4), c(96),
        )),
        ("encoder-wmma", format!(
            "({{[.q] [.k] [.v] [.rows] [.rows] {} {} [.scale] {} {} [.start] {} [.base]}} stdlib.lfm3.online.audio.d96.run [out.])",
            c(8), c(4), c(1), c(32), c(0),
        )),
        ("backbone-full-reference", format!(
            "({{[.q] [.k] [.v] [.start] {} [.base]}} lfm3.attention.full [out.])", c(0),
        )),
        ("backbone-slide-reference", format!(
            "({{[.q] [.k] [.v] [.start] {} [.base]}} lfm3.attention.slide [out.])", c(0),
        )),
        ("backbone-full-wmma", format!(
            "({{[.start] [.rows]}} stdlib.models.memory.u64.add [keys.])
             ({{[.q] [.k] [.k] [.rows] [.keys] {} {} [.scale] {} {} [.v] [.start] {} [.base]}} stdlib.lfm3.online.text.d128.run [out.])",
            c(16), c(4), c(1), c(0), c(0),
        )),
        ("backbone-slide-wmma", format!(
            "({{[.start] [.rows]}} stdlib.models.memory.u64.add [keys.])
             ({{[.q] [.k] [.k] [.rows] [.keys] {} {} [.scale] {} {} [.v] [.start] {} [.base]}} stdlib.lfm3.online.text.d128.run [out.])",
            c(16), c(4), c(1), c(256), c(0),
        )),
    ] {
        wrappers.push_str(&format!(
            "(def program bench.{name} : {{{own} {own} {own} {u} {u} {u} (f32 val)}} -> {{{own} {own} {own} {own}}} =
            ([q k v rows start base scale.] {body}
             ([.out] meta.master.complete-own [ready phase.])
             ({{[.q] [.phase]}} meta.master.after-own [q2.])
             ({{[.k] [.phase]}} meta.master.after-own [k2.])
             ({{[.v] [.phase]}} meta.master.after-own [v2.])
             {{[.q2] [.k2] [.v2] [.ready]}}))\n"
        ));
    }
    append_hex(&mut source, &wrappers);
    let (rt, artifact) = catena::load_runtime(catena::runtime_sources(&source), GpuDialect::Hip)?;
    let inputs = |len, seed| -> Vec<u16> {
        (0..len)
            .map(|i| f32_to_bf16(((i * seed % 97) as f32 - 48.0) / 37.0))
            .collect()
    };
    for (name, dim, heads, start) in [
        ("encoder", 96, 8, 0),
        ("backbone-full", 128, 16, 0),
        ("backbone-full", 128, 16, 2048),
        ("backbone-full", 128, 16, 6144),
        ("backbone-slide", 128, 16, 6144),
    ] {
        for rows in [9, 25, 125, 375] {
            let keys = start + rows;
            let q = inputs(rows * heads * dim, 7);
            let mut k = inputs(keys * 4 * dim, 11);
            let mut v = inputs(keys * 4 * dim, 13);
            let base = if name == "encoder" {
                0
            } else {
                let base = k.len();
                k.extend(&v);
                v = inputs(rows * heads, 19);
                base
            };
            let mut reference = Vec::new();
            for kernel in ["reference", "wmma"] {
                let symbol = format!("bench.{name}-{kernel}");
                let mut samples = Vec::new();
                for iteration in 0..8 {
                    let args = [
                        rt.mem_u16(&q)?.into(),
                        rt.mem_u16(&k)?.into(),
                        rt.mem_u16(&v)?.into(),
                        (rows as u64).into(),
                        (start as u64).into(),
                        (base as u64).into(),
                        (1.0 / (dim as f32).sqrt()).into(),
                    ];
                    let launched = Instant::now();
                    let [_, _, _, Value::MemOwn(out)] = artifact.exec(&symbol, args)? else {
                        bail!("invalid benchmark output");
                    };
                    let values = out.try_to_u16_vec()?;
                    if iteration > 1 {
                        samples.push(launched.elapsed().as_secs_f64() * 1000.0);
                    }
                    if iteration == 0 {
                        if kernel == "reference" {
                            reference = values;
                        } else {
                            let mut max = 0.0_f32;
                            for (&a, &b) in values.iter().zip(&reference) {
                                max = max.max((bf16_to_f32(a) - bf16_to_f32(b)).abs());
                            }
                            eprintln!("{name} start={start:?} rows={rows} max_abs={max:.5}");
                            ensure!(max <= 0.016, "attention error {max}");
                        }
                    }
                }
                samples.sort_by(f64::total_cmp);
                eprintln!(
                    "{symbol} start={start} rows={rows} median_ms={:.4}",
                    samples[samples.len() / 2]
                );
            }
        }
    }
    Ok(())
}

/// Bounded, warmed measurements with the same recording and context in each run.
#[test]
#[ignore = "requires a GPU, the checkpoint, and a 16 kHz WAV in LFM3_AUDIO_PERF_WAV"]
fn buffered_reply_benchmark() -> Result<()> {
    let path =
        PathBuf::from(std::env::var_os("LFM3_AUDIO_PERF_WAV").context("set LFM3_AUDIO_PERF_WAV")?);
    let wave = audio::read_wav(&path)?;
    let model = Checkpoint::resolve()?.load(crate::model::configured_gpu_dialect()?)?;
    let mut full = model.session(42);
    full.position = CAPACITY - REPLY_BUDGET;
    assert!(full.reply(&wave).is_err());
    assert_eq!(full.position, CAPACITY - REPLY_BUDGET);
    full.reset();
    assert_eq!(full.position, 0);
    let weights = model
        .backbone
        .iter()
        .map(|b| model.main_ref(b))
        .collect::<Result<Vec<_>>>()?;
    let tokens = model.tokenizer.encode_without_special_tokens(
        "<|im_start|>user\nHow does a prefix cache work?<|im_end|>\n<|im_start|>assistant\nIt stores attention state for tokens already processed.<|im_end|>\n",
    )?;
    let runs = std::env::var("LFM3_AUDIO_PERF_RUNS")
        .ok()
        .map_or(Ok(5), |n| n.parse::<usize>())?;
    ensure!(runs > 0, "expected at least one measured run");
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    for position in [0, 2048, 6144] {
        let checkpoint = if position == 0 {
            None
        } else {
            let ids: Vec<_> = tokens
                .iter()
                .copied()
                .cycle()
                .take(position as usize)
                .collect();
            let prompt = embed_tokens(&model.runtime, &model.artifact, weights[0], &ids)?;
            let mut args = vec![prompt.into()];
            args.extend(
                model
                    .artifact
                    .exec_values("qwen3.init", vec![CAPACITY.into()])?,
            );
            args.extend([
                0_u64.into(),
                CAPACITY.into(),
                1_u64.into(),
                (Task::Chat as u64).into(),
            ]);
            args.extend(weights.iter().copied().map(Value::from));
            let out = model.artifact.exec_values("lfm3-audio.prepare", args)?;
            let [
                Value::MemOwn(cache),
                Value::MemOwn(history),
                ..,
                Value::U64(end),
            ] = <[Value; 8]>::try_from(out)
                .map_err(|_| anyhow::anyhow!("invalid prefill arity"))?
            else {
                bail!("invalid benchmark prefill state");
            };
            assert_eq!(end, position);
            Some((cache, history))
        };
        let copy = |mem: &MemOwn| -> Result<MemOwn> {
            one_buffer(model.artifact.exec_values(
                "qwen3.copy-buffer",
                vec![mem.as_ref().into(), (mem.byte_len() / 8).into()],
            )?)
        };
        for seconds in [2, 10, 30] {
            let waveform: Vec<_> = wave
                .iter()
                .copied()
                .cycle()
                .take(seconds * audio::INPUT_RATE as usize)
                .collect();
            let batches = if position == 2048 && seconds == 2 {
                &[4, 8, 12][..]
            } else {
                &[12][..]
            };
            for &batch in batches {
                let mut samples = Vec::new();
                for iteration in 0..=runs {
                    let mut session = model.session(42);
                    session.budget = 96;
                    session.slots_per_call = batch;
                    if let Some((cache, history)) = &checkpoint {
                        session.state = Some((copy(cache)?, copy(history)?));
                        session.position = position;
                    }
                    let (reply, t) = session.reply_timed(&waveform)?;
                    assert_eq!(t.reused_positions, position);
                    assert!(t.prefill_rows <= (seconds as u64 * 100).div_ceil(8) + 32);
                    assert!(session.position > position);
                    if iteration > 0 {
                        eprintln!(
                            "positions={position} seconds={seconds} slots={batch} mel_ms={:.2} encoder_ms={:.2} backbone_ms={:.2} generation_ms={:.2} codec_ms={:.2} reply_ms={:.2} samples={}",
                            ms(t.log_mel),
                            ms(t.audio_encoder),
                            ms(t.backbone_prefill),
                            ms(t.generation),
                            ms(t.speech_decode),
                            ms(t.total),
                            reply.samples.len()
                        );
                        samples.push(ms(t.total));
                    }
                }
                samples.sort_by(f64::total_cmp);
                eprintln!(
                    "positions={position} seconds={seconds} slots={batch} median_ms={:.2} p95_ms={:.2}",
                    samples[samples.len() / 2],
                    samples[(95 * samples.len()).div_ceil(100) - 1]
                );
            }
        }
    }
    Ok(())
}
