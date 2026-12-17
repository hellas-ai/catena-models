use std::{
    io::{IsTerminal, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

use anyhow::{Context, Result, ensure};
use catena_models::{
    lfm3_audio::{Checkpoint, REPO, ReplyTimings, VoiceReply, VoiceSession, audio},
    model::configured_gpu_dialect,
};
use clap::{Parser, ValueEnum};
use serde_json::{Value as Json, json};

#[derive(Clone, Copy, ValueEnum)]
enum Voice {
    Female,
    Male,
}

impl Voice {
    fn name(self) -> &'static str {
        match self {
            Self::Female => "female",
            Self::Male => "male",
        }
    }
}

#[derive(Parser)]
#[command(about = "Voice chat, speech synthesis, and transcription with LFM3-Audio or LFM3-Omni")]
struct Args {
    /// Hugging Face model selector, e.g. LiquidAI/LFM3-Omni-2B-GGUF:BF16.
    #[arg(long, default_value = REPO)]
    model: String,

    /// Read a 16 kHz WAV file. Repeat for multiple chat turns or transcriptions.
    #[arg(long)]
    input_wav: Vec<PathBuf>,
    /// Ask about a still image with LFM3-Omni. Optionally add a WAV question.
    #[arg(long, conflicts_with_all = ["asr", "tts", "timings"])]
    image: Option<PathBuf>,
    /// Describe a video with LFM3-Omni using its visual frames.
    #[arg(long, conflicts_with_all = ["image", "input_wav", "asr", "tts", "output_wav", "timings"])]
    video: Option<PathBuf>,
    /// Text question for --image or --video.
    #[arg(long)]
    prompt: Option<String>,
    /// Transcribe the input WAV files and print the text.
    #[arg(long, requires = "input_wav", conflicts_with_all = ["tts", "output_wav"])]
    asr: bool,
    /// Speak the supplied text and save the audio to --output-wav.
    #[arg(
        long,
        value_name = "TEXT",
        requires = "output_wav",
        conflicts_with = "input_wav"
    )]
    tts: Option<String>,
    /// Save synthesized speech or the last chat reply as a mono 24 kHz WAV.
    #[arg(long)]
    output_wav: Option<PathBuf>,
    /// Language name for --asr or --tts. Defaults to auto or American English respectively.
    #[arg(long)]
    language: Option<String>,
    /// Voice for --tts. Defaults to female.
    #[arg(long, value_enum, requires = "tts")]
    voice: Option<Voice>,
    /// Seed for speech-code sampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Report completed voice-chat inference stages and reused context.
    #[arg(long, conflicts_with_all = ["asr", "tts"])]
    timings: bool,
    /// Offer the tools in this JSON file, an array of function schemas, to
    /// voice chat. Replies print the model's tool calls as it wrote them.
    #[arg(long, conflicts_with_all = ["asr", "tts", "image", "video"])]
    tools: Option<PathBuf>,
    /// Answer the next reply that calls a tool with this result. Repeat for
    /// later calls; interactive chat asks instead.
    #[arg(long, requires = "tools")]
    tool_result: Vec<String>,
    /// Run each chat reply as one streaming plan, decoding speech every N
    /// steps (1 to 4) as it is generated. --timings then reports when the
    /// first samples arrived.
    #[arg(long, value_name = "N", conflicts_with_all = ["asr", "tts", "image", "video"])]
    stream_every: Option<u64>,
    /// Validate the checkpoint and print its cache directory.
    #[arg(long)]
    inspect: bool,
    /// Compile the model and write GPU source without initializing a GPU.
    #[arg(long)]
    emit_source: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.prompt.is_none() || args.image.is_some() || args.video.is_some(),
        "--prompt requires --image or --video"
    );
    ensure!(
        args.language.is_none() || args.asr || args.tts.is_some(),
        "--language requires --asr or --tts"
    );
    ensure!(
        args.output_wav.is_none()
            || !args.input_wav.is_empty()
            || args.tts.is_some()
            || args.image.is_some(),
        "--output-wav requires --input-wav, --image, or --tts"
    );
    ensure!(
        args.image.is_none() || args.input_wav.len() <= 1,
        "--image accepts at most one --input-wav"
    );
    let checkpoint = Checkpoint::resolve_model(&args.model)?;
    ensure!(
        args.image.is_none() || checkpoint.supports_images(),
        "--image requires LiquidAI/LFM3-Omni-2B-GGUF"
    );
    ensure!(
        args.video.is_none() || checkpoint.supports_images(),
        "--video requires LiquidAI/LFM3-Omni-2B-GGUF"
    );
    if args.inspect {
        println!("{}", checkpoint.directory().display());
        return Ok(());
    }
    let dialect = configured_gpu_dialect()?;
    if let Some(path) = args.emit_source {
        std::fs::write(path, checkpoint.compile(dialect)?.source)?;
        return Ok(());
    }
    let interactive = args.input_wav.is_empty()
        && args.tts.is_none()
        && args.image.is_none()
        && args.video.is_none();
    if interactive {
        ensure!(
            cfg!(target_os = "linux") && std::io::stdin().is_terminal(),
            "microphone mode requires a Linux terminal with PipeWire"
        );
        for program in ["pw-record", "pw-play"] {
            ensure!(
                Command::new(program)
                    .arg("--version")
                    .output()
                    .is_ok_and(|o| o.status.success()),
                "{program} is required for voice chat"
            );
        }
    }
    let model = checkpoint.load(dialect)?;
    if let Some(video) = &args.video {
        let question = args
            .prompt
            .as_deref()
            .unwrap_or("Describe what happens in this video.");
        println!("{}", model.describe_video(video, question)?.trim());
        return Ok(());
    }
    if let Some(image) = &args.image {
        let waveform = args
            .input_wav
            .first()
            .map(|path| audio::read_wav(path))
            .transpose()?;
        let question = args
            .prompt
            .as_deref()
            .or_else(|| waveform.is_none().then_some("Describe this image."));
        let reply = model.answer_image(
            image,
            question,
            waveform.as_deref(),
            args.output_wav.is_some(),
            args.seed,
        )?;
        report(&reply, args.output_wav.is_some());
        if let Some(path) = &args.output_wav {
            write_wav(path, &reply.samples)?;
        }
        return Ok(());
    }
    if let Some(text) = &args.tts {
        let samples = model.synthesize(
            text,
            args.language.as_deref().unwrap_or("American English"),
            args.voice.unwrap_or(Voice::Female).name(),
            args.seed,
        )?;
        let path = args
            .output_wav
            .as_deref()
            .context("missing output WAV path")?;
        return write_wav(path, &samples);
    }
    if args.asr {
        for path in &args.input_wav {
            let text = model.transcribe(&audio::read_wav(path)?, args.language.as_deref())?;
            println!("{}", text.trim());
        }
        return Ok(());
    }
    let mut session = model.session(args.seed);
    if let Some(path) = &args.tools {
        let tools: Vec<Json> = serde_json::from_str(&std::fs::read_to_string(path)?)
            .with_context(|| format!("reading tools from {}", path.display()))?;
        session.set_tools(tools)?;
    }
    let mut results = args.tool_result.iter();
    if !interactive {
        for (index, input) in args.input_wav.iter().enumerate() {
            let mut reply = reply(
                &mut session,
                &audio::read_wav(input)?,
                args.timings,
                args.stream_every,
            )?;
            report(&reply, true);
            while calls_tool(&reply)
                && let Some(result) = results.next()
            {
                reply = tool_reply(&mut session, result, args.timings, args.stream_every)?;
                report(&reply, true);
            }
            if index + 1 == args.input_wav.len()
                && let Some(output) = &args.output_wav
            {
                write_wav(output, &reply.samples)?;
            }
        }
        return Ok(());
    }

    let mut line = String::new();
    loop {
        print!("Enter to record, /reset to clear the conversation, /quit to exit. ");
        std::io::stdout().flush()?;
        line.clear();
        if std::io::stdin().read_line(&mut line)? == 0 {
            break;
        }
        match line.trim() {
            "/quit" => break,
            "/reset" => {
                session.reset();
                continue;
            }
            "" => {}
            _ => continue,
        }
        let mut next = record()
            .and_then(|samples| reply(&mut session, &samples, args.timings, args.stream_every));
        while let Ok(reply) = &next {
            report(reply, true);
            if let Err(error) = play(&reply.samples) {
                eprintln!("{error:#}");
            }
            if !calls_tool(reply) {
                break;
            }
            print!("Tool result (empty to skip): ");
            std::io::stdout().flush()?;
            line.clear();
            std::io::stdin().read_line(&mut line)?;
            let result = line.trim();
            if result.is_empty() {
                break;
            }
            next = tool_reply(&mut session, result, args.timings, args.stream_every);
        }
        if let Err(error) = next {
            eprintln!("{error:#}");
        }
    }
    Ok(())
}

fn reply(
    session: &mut VoiceSession<'_>,
    samples: &[f32],
    timings: bool,
    stream: Option<u64>,
) -> Result<VoiceReply> {
    turn(
        session,
        &[json!({"role":"user","content":[{"type":"audio"}]})],
        Some(samples),
        timings,
        stream,
    )
}

fn calls_tool(reply: &VoiceReply) -> bool {
    reply.text.contains("<tool_call>")
}

fn tool_reply(
    session: &mut VoiceSession<'_>,
    result: &str,
    timings: bool,
    stream: Option<u64>,
) -> Result<VoiceReply> {
    turn(
        session,
        &[json!({"role":"tool","content":result})],
        None,
        timings,
        stream,
    )
}

fn turn(
    session: &mut VoiceSession<'_>,
    messages: &[Json],
    samples: Option<&[f32]>,
    timings: bool,
    stream: Option<u64>,
) -> Result<VoiceReply> {
    let mut t = ReplyTimings::default();
    let measured = timings.then_some(&mut t);
    let reply = match stream {
        None => session.turn(messages, samples, measured)?,
        Some(every) => {
            session.turn_streaming(messages, samples, every, measured, &mut |_, _| true)?
        }
    };
    if !timings {
        return Ok(reply);
    }
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
    let at = |d: Option<std::time::Duration>| d.map_or(-1.0, ms);
    // The quantities of Voice's resident Omni measurements, then the stages.
    eprintln!(
        "encoder_ms={:.2} ttft_ms={:.2} first_audio_codes_ms={:.2} first_audio_samples_ms={:.2} mixed_per_s={:.2} reply_ms={:.2}",
        ms(t.audio_encoder),
        at(t.first_text),
        at(t.first_audio_codes),
        at(t.first_audio_samples),
        t.mixed_per_second(),
        ms(t.total)
    );
    eprintln!(
        "reused={} prefill_rows={} text_tokens={} audio_frames={} positions={} log_mel_ms={:.2} backbone_ms={:.2} generation_ms={:.2} codec_ms={:.2}",
        t.reused_positions,
        t.prefill_rows,
        t.text_tokens,
        t.audio_frames,
        t.positions,
        ms(t.log_mel),
        ms(t.backbone_prefill),
        ms(t.generation),
        ms(t.speech_decode),
    );
    Ok(reply)
}

fn report(reply: &VoiceReply, expect_speech: bool) {
    println!("Assistant: {}", reply.text.trim());
    if expect_speech && reply.samples.is_empty() {
        eprintln!("The model returned an empty speech reply.");
    }
}

fn record() -> Result<Vec<f32>> {
    const MAX_RECORDING_SAMPLES: usize = 30 * audio::INPUT_RATE as usize;
    let mut child = Command::new("pw-record")
        .args([
            "--raw",
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
            "--sample-count",
            &MAX_RECORDING_SAMPLES.to_string(),
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .context("starting pw-record")?;
    let stdout = child.stdout.take().context("missing pw-record output")?;
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout
            .take(2 * MAX_RECORDING_SAMPLES as u64)
            .read_to_end(&mut bytes)
            .map(|_| bytes)
    });
    eprintln!("Recording. Press Enter to stop (30 second limit).");
    let input = std::io::stdin().read_line(&mut String::new());
    let status = stop(&mut child);
    let bytes = reader
        .join()
        .map_err(|_| anyhow::anyhow!("microphone reader failed"))??;
    input?;
    let (status, interrupted) = status?;
    use std::os::unix::process::ExitStatusExt;
    // PipeWire 1.6's pw-record can exit with code 1 after handling SIGINT.
    ensure!(
        status.success()
            || interrupted && (status.code() == Some(1) || status.signal() == Some(libc::SIGINT)),
        "pw-record ended with {status}"
    );
    ensure!(
        !bytes.is_empty() && bytes.len().is_multiple_of(2),
        "microphone returned no complete samples"
    );
    Ok(bytes
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0)
        .collect())
}

fn stop(child: &mut Child) -> Result<(std::process::ExitStatus, bool)> {
    if let Some(status) = child.try_wait()? {
        return Ok((status, false));
    }
    // A Child keeps its PID reserved until it is reaped.
    let interrupted = unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) == 0 };
    Ok((child.wait()?, interrupted))
}

fn play(samples: &[f32]) -> Result<()> {
    if samples.is_empty() {
        return Ok(());
    }
    let mut child = Command::new("pw-play")
        .args([
            "--raw",
            "--rate",
            "24000",
            "--channels",
            "1",
            "--format",
            "f32",
            "-",
        ])
        .stdin(Stdio::piped())
        .spawn()
        .context("starting pw-play")?;
    let mut stdin = child.stdin.take().context("missing pw-play input")?;
    let bytes: Vec<_> = samples
        .iter()
        .flat_map(|x| x.clamp(-1.0, 1.0).to_le_bytes())
        .collect();
    let written = stdin.write_all(&bytes);
    drop(stdin);
    let status = child.wait()?;
    written.context("writing speaker audio")?;
    ensure!(status.success(), "pw-play ended with {status}");
    Ok(())
}

fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    let mut writer = hound::WavWriter::create(
        path,
        hound::WavSpec {
            channels: 1,
            sample_rate: audio::OUTPUT_RATE,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    for &sample in samples {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(())
}
