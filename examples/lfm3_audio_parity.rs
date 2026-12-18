//! Offline, two-way LFM3 audio check for precompiled HIP and CUDA programs.
//! Use only public synthetic clips. References contain text and PCM.
use anyhow::{Context, Result, ensure};
use catena_models::{
    harness::Chunk,
    lfm3_audio::{Checkpoint, ReplyTimings, VoiceReply, audio},
    model::configured_gpu_dialect,
};
use clap::Parser;
use serde_json::json;
use std::{fs, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    /// Directory containing the BF16 model and projector from one revision.
    #[arg(long, env = "LFM3_MODEL_DIR")]
    model_dir: PathBuf,
    /// Create references for comparison on the other backend.
    #[arg(long, conflicts_with = "compare")]
    write: Option<PathBuf>,
    /// Compare the buffered path with a prior backend's reference.
    #[arg(long)]
    compare: Option<PathBuf>,
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u64).range(1..=4))]
    every: u64,
    /// One session, a sequence of 16 kHz mono PCM WAV files.
    #[arg(required = true)]
    wav: Vec<PathBuf>,
}

fn pcm(reply: &VoiceReply) -> Result<Vec<i16>> {
    ensure!(
        reply.samples.iter().all(|s| s.is_finite()),
        "nonfinite sample"
    );
    Ok(reply
        .samples
        .iter()
        .map(|x| (x.clamp(-1., 1.) * 32767.).round() as i16)
        .collect())
}

fn difference(a: &[i16], b: &[i16]) -> (u16, usize) {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .fold((0, a.len().abs_diff(b.len())), |(worst, count), d| {
            (worst.max(d), count + usize::from(d > 1))
        })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let dialect = configured_gpu_dialect()?;
    let model = Checkpoint::from_gguf(
        &args.model_dir.join("LFM3-Audio-2B-BF16.gguf"),
        &args.model_dir.join("mmproj-LFM3-Audio-2B-BF16.gguf"),
    )?
    .load(dialect)?;
    println!(
        "{}",
        json!({"dialect":format!("{dialect:?}"),"load_ms":start.elapsed().as_millis()})
    );
    let (mut base, mut stream) = (model.session(42), model.session(42));
    let prompt = [json!({"role":"user","content":[{"type":"audio"}]})];
    let mut consistent = true;
    if let Some(path) = &args.write {
        fs::create_dir(path)?;
    }
    for (i, file) in args.wav.iter().enumerate() {
        let question = audio::read_wav(file)?;
        let mut bt = ReplyTimings::default();
        let mut st = ReplyTimings::default();
        let a = base.turn(&prompt, Some(&question), Some(&mut bt))?;
        let mut closed = false;
        let mut samples = 0;
        let mut valid = true;
        let b = stream.turn_streaming(
            &prompt,
            Some(&question),
            args.every,
            Some(&mut st),
            &mut |chunk: &Chunk, data: &[u8]| {
                if closed {
                    valid = false;
                    return false;
                }
                match chunk.name.as_str() {
                    "control" => match Chunk::read_u64(data) {
                        Ok(0) => {}
                        Ok(1) => closed = true,
                        _ => valid = false,
                    },
                    "audio" => {
                        valid &= data.len().is_multiple_of(2);
                        samples += data.len() / 2;
                    }
                    "emitted" => valid &= data.len().is_multiple_of(8),
                    _ => valid = false,
                }
                valid
            },
        )?;
        let (x, y) = (pcm(&a)?, pcm(&b)?);
        let (max, over) = difference(&x, &y);
        let pass =
            valid && closed && a.text == b.text && samples == y.len() && !x.is_empty() && over == 0;
        consistent &= pass;
        let mut info = json!({"turn":i+1,"same_text":a.text==b.text,"samples":x.len(),"stream_samples":y.len(),"max_error":max,"over_one":over,"stream_ok":pass,"buffered_ms":bt.total.as_millis(),"first_ms":st.first_audio_samples.context("no PCM")?.as_millis(),"total_ms":st.total.as_millis()});
        let name = format!("turn-{}", i + 1);
        if let Some(path) = &args.write {
            fs::write(path.join(format!("{name}.txt")), &a.text)?;
            fs::write(
                path.join(format!("{name}.s16le")),
                x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            )?;
        }
        if let Some(path) = &args.compare {
            let text = fs::read_to_string(path.join(format!("{name}.txt")))?;
            let bytes = fs::read(path.join(format!("{name}.s16le")))?;
            ensure!(bytes.len().is_multiple_of(2), "truncated reference");
            let reference: Vec<_> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes)
                .collect();
            let (error, different) = difference(&x, &reference);
            info["reference"] = json!({"same_text":a.text==text,"samples":reference.len(),"max_error":error,"over_one":different});
            consistent &= a.text == text && different == 0;
        }
        println!("{info}");
    }
    ensure!(consistent, "output drift, see per-turn results above");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn missing_samples_and_signed_extremes_are_errors() {
        assert_eq!(super::difference(&[0, 1, 3], &[1, 0]), (1, 1));
        assert_eq!(super::difference(&[i16::MIN], &[i16::MAX]), (65535, 1));
        assert_eq!(super::difference(&[-1, 0], &[0, 1]), (1, 0));
    }
}
