//! LFM3-Audio on the harness against the pre-harness runner, and its
//! reply latency. Both need a GPU and the checkpoint.
use anyhow::{Context, Result, ensure};
use catena_models::{
    harness::{Chunk, U64LE},
    lfm3_audio::{Checkpoint, REPO, ReplyTimings, audio, stream},
    model::configured_gpu_dialect,
};

fn model() -> Result<catena_models::lfm3_audio::VoiceModel> {
    let model = std::env::var("LFM3_AUDIO_TEST_MODEL").unwrap_or_else(|_| REPO.to_owned());
    Checkpoint::resolve_model(&model)?.load(configured_gpu_dialect()?)
}

fn env(name: &str) -> Result<String> {
    std::env::var(name).with_context(|| format!("set {name}"))
}

/// One session over the WAVs in `LFM3_AUDIO_WAVS` (`:`-separated), seed 42,
/// against the pre-harness `lfm3` binary run on the same WAVs:
/// `LFM3_AUDIO_REFERENCE_TEXT` is its standard output and
/// `LFM3_AUDIO_REFERENCE_WAV` its `--output-wav`, the last reply. Text and
/// samples must be identical.
#[test]
#[ignore = "requires a GPU, the checkpoint and pre-harness reference replies"]
fn replies_match_the_pre_harness_runner() -> Result<()> {
    let wavs = env("LFM3_AUDIO_WAVS")?;
    let expected = std::fs::read_to_string(env("LFM3_AUDIO_REFERENCE_TEXT")?)?;
    let expected: Vec<_> = expected
        .lines()
        .filter(|line| line.starts_with("Assistant:"))
        .collect();
    let reference: Vec<f32> = hound::WavReader::open(env("LFM3_AUDIO_REFERENCE_WAV")?)?
        .samples::<f32>()
        .collect::<Result<_, _>>()?;
    let model = model()?;
    let mut session = model.session(42);
    let mut last = Vec::new();
    let wavs: Vec<_> = wavs.split(':').collect();
    ensure!(expected.len() == wavs.len(), "one reference line per WAV");
    for (wav, expected) in wavs.iter().zip(expected) {
        let reply = session.reply(&audio::read_wav(wav.as_ref())?)?;
        assert_eq!(
            format!("Assistant: {}", reply.text.trim()),
            expected,
            "{wav}"
        );
        last = reply.samples;
    }
    assert_eq!(last.len(), reference.len(), "sample count");
    let differing = last
        .iter()
        .zip(&reference)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(differing, 0, "samples differ from the reference");
    Ok(())
}

/// Report a reply's stages to its first audio, for `LFM3_AUDIO_WAVS` in one
/// session. Voice targets first audio within a second; this replies whole,
/// so first samples follow the full generation. For the streamed reply's
/// first audio, see `streamed_replies_match_buffered_replies`.
#[test]
#[ignore = "requires a GPU, the checkpoint and LFM3_AUDIO_WAVS"]
fn time_to_first_audio() -> Result<()> {
    let model = model()?;
    let mut session = model.session(42);
    for wav in env("LFM3_AUDIO_WAVS")?.split(':') {
        let mut timings = ReplyTimings::default();
        let reply = session.turn(
            &[serde_json::json!({"role":"user","content":[{"type":"audio"}]})],
            Some(&audio::read_wav(wav.as_ref())?),
            Some(&mut timings),
        )?;
        ensure!(!reply.samples.is_empty(), "{wav}: no speech");
        let first = timings
            .first_audio_samples
            .context("no first audio samples")?;
        eprintln!(
            "{wav}: first_audio_samples_ms={:.2} first_audio_codes_ms={:.2} ttft_ms={:.2} encoder_ms={:.2} mixed_per_s={:.2} reply_ms={:.2}",
            first.as_secs_f64() * 1e3,
            timings
                .first_audio_codes
                .map_or(-1.0, |d| d.as_secs_f64() * 1e3),
            timings.first_text.map_or(-1.0, |d| d.as_secs_f64() * 1e3),
            timings.audio_encoder.as_secs_f64() * 1e3,
            timings.mixed_per_second(),
            timings.total.as_secs_f64() * 1e3,
        );
    }
    Ok(())
}

/// A tool schema reaches the prompt, and a tool result continues the
/// conversation. The reply text is returned as the model wrote it.
#[test]
#[ignore = "requires a GPU, the checkpoint and LFM3_AUDIO_WAVS"]
fn tool_results_continue_the_session() -> Result<()> {
    let model = model()?;
    let mut session = model.session(42);
    session.set_tools(vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    })])?;
    let wav = env("LFM3_AUDIO_WAVS")?;
    let wav = wav.split(':').next().context("no WAV")?;
    let first = session.reply(&audio::read_wav(wav.as_ref())?)?;
    eprintln!("first reply: {}", first.text);
    let before = session.position();
    let next = session.turn(
        &[
            serde_json::json!({"role":"assistant","content":first.text}),
            serde_json::json!({"role":"tool","content":"{\"temperature_c\": 21}"}),
        ],
        None,
        None,
    )?;
    eprintln!("after the tool result: {}", next.text);
    ensure!(
        session.position() > before,
        "the tool turn added no positions"
    );
    Ok(())
}

/// Each WAV of `LFM3_AUDIO_WAVS`, replied to in two sessions with the same
/// seed: buffered, and streamed with speech decoded every
/// `LFM3_AUDIO_STREAM_EVERY` steps (default 1). The text and sample count
/// must be equal. The streamed PCM comes from the device's inverse STFT,
/// a direct sum over bins, while the buffered reply uses the host FFT, so
/// 16-bit samples may differ by one where rounding lands differently;
/// the test reports how many do and fails on any larger difference. It
/// also checks the chunks: `emitted` holds whole tokens, `audio` whole
/// samples, and `control` is 0 until the last step.
#[test]
#[ignore = "requires a GPU, the checkpoint and LFM3_AUDIO_WAVS"]
fn streamed_replies_match_buffered_replies() -> Result<()> {
    let every = std::env::var("LFM3_AUDIO_STREAM_EVERY").map_or(Ok(1), |n| n.parse())?;
    let model = model()?;
    let (mut buffered, mut streamed) = (model.session(42), model.session(42));
    let user = [serde_json::json!({"role":"user","content":[{"type":"audio"}]})];
    for wav in env("LFM3_AUDIO_WAVS")?.split(':') {
        let waveform = audio::read_wav(wav.as_ref())?;
        let expected = buffered.turn(&user, Some(&waveform), None)?;
        let mut controls = Vec::new();
        let mut timings = ReplyTimings::default();
        let reply = streamed.turn_streaming(
            &user,
            Some(&waveform),
            every,
            Some(&mut timings),
            &mut |chunk: &Chunk, bytes: &[u8]| {
                match chunk.name.as_str() {
                    "emitted" => assert!(chunk.format == U64LE && bytes.len().is_multiple_of(8)),
                    "audio" => {
                        assert!(chunk.format == stream::PCM_FORMAT && bytes.len().is_multiple_of(2))
                    }
                    "control" => controls.push(Chunk::read_u64(bytes).unwrap()),
                    other => panic!("unexpected chunk {other}"),
                }
                true
            },
        )?;
        assert_eq!(reply.text, expected.text, "{wav}");
        assert_eq!(reply.samples.len(), expected.samples.len(), "{wav}");
        let (last, earlier) = controls.split_last().context("no control chunks")?;
        assert!(*last == 1 && earlier.iter().all(|&c| c == 0), "{wav}");
        let s16 = |x: f32| (x.clamp(-1., 1.) * 32767.).round() as i32;
        let differences: Vec<i32> = reply
            .samples
            .iter()
            .zip(&expected.samples)
            .map(|(&a, &b)| (s16(a) - s16(b)).abs())
            .collect();
        let differing = differences.iter().filter(|&&d| d != 0).count();
        eprintln!(
            "{wav}: {differing} of {} samples differ; first audio at {:.2} ms, buffered reply {:.2} ms",
            differences.len(),
            timings
                .first_audio_samples
                .map_or(-1.0, |d| d.as_secs_f64() * 1e3),
            timings.total.as_secs_f64() * 1e3,
        );
        assert!(differences.iter().all(|&d| d <= 1), "{wav}");
    }
    Ok(())
}

/// One stateless Compute job and a fresh session must publish identical chunks.
#[test]
#[ignore = "requires a GPU, LFM3_MODEL_DIR and LFM3_AUDIO_WAVS"]
fn stateless_chat_matches_fresh_session() -> Result<()> {
    use catena_models::{
        harness::{Executor, local::Local},
        lfm3_audio::{ChatRequest, REPLY_BUDGET},
    };
    let path = std::path::PathBuf::from(env("LFM3_MODEL_DIR")?);
    let checkpoint = Checkpoint::from_gguf(
        &path.join("LFM3-Audio-2B-BF16.gguf"),
        &path.join("mmproj-LFM3-Audio-2B-BF16.gguf"),
    )?;
    let dialect = configured_gpu_dialect()?;
    let exec = Local::new(checkpoint.tensors(), dialect)?;
    let mut voice = checkpoint.voice(&exec, dialect)?;
    let program = exec.load(voice.program())?;
    exec.prepare(voice.weights())?;
    let check = exec.run(
        &program,
        &voice.inspect(),
        &mut Default::default(),
        None,
        &mut |_, _| true,
    )?;
    let path = env("LFM3_AUDIO_WAVS")?;
    let samples = audio::read_wav(std::path::Path::new(path.split(':').next().unwrap()))?;
    let messages = [serde_json::json!({"role":"user","content":[{"type":"audio"}]})];
    let request = |max_positions, decode_every| ChatRequest {
        messages: &messages,
        waveform: Some(&samples),
        tools: &[],
        seed: 42,
        max_positions,
        decode_every,
    };
    assert!(voice.plan_chat(request(REPLY_BUDGET, 2)).is_err());
    voice.inspected(&check)?;
    for (budget, every) in [
        (0, 2),
        (REPLY_BUDGET + 1, 1),
        (1, 0),
        (1, stream::MAX_EVERY + 1),
    ] {
        assert!(voice.plan_chat(request(budget, every)).is_err());
    }
    let remote = checkpoint.checked_gguf_voice(dialect)?;
    let (plan, len) = remote.plan_chat(request(REPLY_BUDGET, 2))?;
    assert!(plan.keep.is_empty() && len > 0);
    let mut chunks = Vec::new();
    let output = exec.run(
        &program,
        &plan,
        &mut Default::default(),
        None,
        &mut |chunk, bytes| {
            chunks.push((chunk.name.clone(), bytes.to_vec()));
            true
        },
    )?;
    assert_eq!(output.len(), 1);
    let mut seen = Vec::new();
    let mut t = ReplyTimings::default();
    voice.session(&exec, &program, 42).turn_streaming(
        &messages,
        Some(&samples),
        2,
        Some(&mut t),
        &mut |chunk, bytes| {
            seen.push((chunk.name.clone(), bytes.to_vec()));
            true
        },
    )?;
    assert_eq!(t.prefill_rows, len);
    assert!(!chunks.is_empty());
    assert_eq!(chunks.len(), seen.len());
    for (a, b) in chunks.iter().zip(&seen) {
        ensure!(a == b, "chunk mismatch in {}", a.0);
    }
    Ok(())
}

/// The stateless transcription job against the local runner's `transcribe`,
/// for each WAV of `LFM3_AUDIO_ASR_WAVS` (`:`-separated, default
/// `LFM3_AUDIO_WAVS`): identical text with and without a language hint,
/// streamed deltas that join to it, and the time to the first text.
#[test]
#[ignore = "requires a GPU, LFM3_MODEL_DIR and LFM3_AUDIO_WAVS"]
fn transcription_job_matches_transcribe() -> Result<()> {
    use catena_models::{harness::Transcribe, lfm3_audio::REPLY_BUDGET};
    use std::time::Instant;
    let path = std::path::PathBuf::from(env("LFM3_MODEL_DIR")?);
    let model = Checkpoint::from_gguf(
        &path.join("LFM3-Audio-2B-BF16.gguf"),
        &path.join("mmproj-LFM3-Audio-2B-BF16.gguf"),
    )?
    .load(configured_gpu_dialect()?)?;
    let wavs = env("LFM3_AUDIO_ASR_WAVS").or_else(|_| env("LFM3_AUDIO_WAVS"))?;
    // Warm both paths' kernels before timing.
    let warm = audio::read_wav(std::path::Path::new(wavs.split(':').next().unwrap()))?;
    model.transcribe(&warm, None)?;
    for wav in wavs.split(':') {
        let samples = audio::read_wav(std::path::Path::new(wav))?;
        let seconds = samples.len() as f64 / 16_000.0;
        for language in [None, Some("English")] {
            let started = Instant::now();
            let buffered = model.transcribe(&samples, language)?;
            let buffered_ms = started.elapsed().as_secs_f64() * 1e3;
            let started = Instant::now();
            let (mut first, mut deltas) = (None, Vec::new());
            let streamed = model.transcribe_streaming(
                Transcribe {
                    samples: &samples,
                    language,
                    max_tokens: REPLY_BUDGET as usize,
                },
                &mut |delta| {
                    first.get_or_insert_with(|| started.elapsed());
                    deltas.push(delta.to_owned());
                    true
                },
            )?;
            let streamed_ms = started.elapsed().as_secs_f64() * 1e3;
            let first_ms = first.context("no text")?.as_secs_f64() * 1e3;
            eprintln!(
                "asr wav={wav} language={language:?} audio_s={seconds:.2} buffered_ms={buffered_ms:.0} \
                 streamed_ms={streamed_ms:.0} first_text_ms={first_ms:.0} rtf={:.3} deltas={} text={streamed:?}",
                streamed_ms / 1e3 / seconds,
                deltas.len(),
            );
            ensure!(
                streamed == buffered,
                "{wav}: job {streamed:?}, local {buffered:?}"
            );
            ensure!(deltas.concat() == buffered, "{wav}: deltas {deltas:?}");
        }
    }
    Ok(())
}
