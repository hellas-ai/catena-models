use anyhow::{Result, ensure};
use std::path::Path;

pub(crate) fn read_mono_16khz(path: &Path, max_samples: Option<usize>) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let s = reader.spec();
    ensure!(
        s.sample_rate == 16000,
        "WAV must be 16 kHz (got {})",
        s.sample_rate
    );
    ensure!(
        s.channels == 1 || s.channels == 2,
        "WAV must be mono or stereo"
    );
    ensure!(
        max_samples.is_none_or(|limit| reader.duration() as usize <= limit),
        "WAV exceeds 30 seconds; split it before transcription"
    );
    let values = match s.sample_format {
        hound::SampleFormat::Float => {
            ensure!(
                s.bits_per_sample == 32,
                "only 32-bit float WAV is supported"
            );
            reader
                .samples::<f32>()
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
        hound::SampleFormat::Int => {
            ensure!(
                [8, 16, 24, 32].contains(&s.bits_per_sample),
                "unsupported PCM bit depth"
            );
            let scale = 2f32.powi(s.bits_per_sample as i32 - 1);
            reader
                .samples::<i32>()
                .map(|v| v.map(|x| x as f32 / scale))
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
    };
    ensure!(
        !values.is_empty() && values.len().is_multiple_of(s.channels as usize),
        "empty or incomplete WAV frames"
    );
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "WAV contains nonfinite samples"
    );
    let mono: Vec<_> = values
        .chunks_exact(s.channels as usize)
        .map(|v| v.iter().map(|x| x / s.channels as f32).sum::<f32>())
        .collect();
    ensure!(
        max_samples.is_none_or(|limit| mono.len() <= limit),
        "WAV exceeds 30 seconds; split it before transcription"
    );
    Ok(mono)
}
