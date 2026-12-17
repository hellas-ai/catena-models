//! LFM3-Audio on the harness against the pre-harness runner, and its
//! reply latency. Both need a GPU and the checkpoint.
use anyhow::{Context, Result, ensure};
use catena_models::{
    lfm3_audio::{Checkpoint, REPO, ReplyTimings, audio},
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
/// so first samples follow the full generation.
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
