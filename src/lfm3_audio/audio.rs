//! Waveform transforms at the boundaries of the Hex model.
use anyhow::{Result, ensure};
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

pub const INPUT_RATE: u32 = 16_000;
pub const OUTPUT_RATE: u32 = 24_000;
pub const MELS: usize = 128;
pub const SPECTRUM: usize = 1282;
pub const SAMPLES_PER_CODE: usize = 1920;

pub(super) fn hann(i: usize, n: usize) -> f32 {
    0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos() as f32
}

const MEL_FFT: usize = 400;
const MEL_HOP: usize = 160;

struct MelFrontend {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    filters: Vec<Vec<f32>>,
}

impl MelFrontend {
    fn new() -> Self {
        let edges: Vec<_> = (0..MELS + 2)
            .map(|i| {
                let max_mel = 15.0 + 8.0_f64.ln() / (6.4_f64.ln() / 27.0);
                let mel = max_mel * i as f64 / (MELS + 1) as f64;
                if mel < 15.0 {
                    mel * (200.0 / 3.0)
                } else {
                    1000.0 * ((6.4_f64.ln() / 27.0) * (mel - 15.0)).exp()
                }
            })
            .collect();
        let filters: Vec<_> = edges
            .windows(3)
            .map(|w| {
                (0..=MEL_FFT / 2)
                    .map(|bin| {
                        let hz = bin as f64 * 40.0;
                        let peak = ((hz - w[0]) / (w[1] - w[0]))
                            .min((w[2] - hz) / (w[2] - w[1]))
                            .max(0.0);
                        (peak * 2.0 / (w[2] - w[0])) as f32
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let fft = FftPlanner::new().plan_fft_forward(MEL_FFT);
        Self {
            fft,
            window: (0..MEL_FFT).map(|i| hann(i, MEL_FFT)).collect(),
            filters,
        }
    }
}

/// Load a 16 kHz WAV file and downmix stereo input to mono.
pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
    crate::wav::read_mono_16khz(path, None)
}

pub(super) fn mel_frame_count(samples: usize) -> usize {
    1 + samples.saturating_sub(MEL_FFT).div_ceil(MEL_HOP)
}

pub fn log_mel(samples: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        !samples.is_empty() && samples.iter().all(|v| v.is_finite()),
        "expected nonempty finite mono 16 kHz audio"
    );
    static FRONTEND: OnceLock<MelFrontend> = OnceLock::new();
    let MelFrontend {
        fft,
        window,
        filters,
    } = FRONTEND.get_or_init(MelFrontend::new);
    let frames = mel_frame_count(samples.len());
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    let mut buf = vec![Complex32::default(); MEL_FFT];
    let mut power = [0.0; MEL_FFT / 2 + 1];
    let mut result = Vec::with_capacity(frames * MELS);
    for frame in 0..frames {
        for (i, (&w, bin)) in window.iter().zip(&mut buf).enumerate() {
            *bin = Complex32::new(
                samples.get(frame * MEL_HOP + i).copied().unwrap_or(0.0) * w,
                0.0,
            );
        }
        fft.process_with_scratch(&mut buf, &mut scratch);
        for (p, bin) in power.iter_mut().zip(&buf) {
            *p = bin.norm_sqr();
        }
        for filter in filters {
            let energy: f32 = power.iter().zip(filter).map(|(p, w)| p * w).sum();
            result.push((energy.log10().max(-12.0) + 4.0) / 4.0);
        }
    }
    Ok(result)
}

pub(super) fn inverse_spectra(spectra: &[f32], window: &[f32]) -> Result<Vec<f32>> {
    const FFT: usize = 1280;
    const HOP: usize = 320;
    const TRIM: usize = (FFT - HOP) / 2;
    ensure!(
        window.len() == FFT && spectra.len().is_multiple_of(SPECTRUM),
        "invalid LiquidCodec spectrum"
    );
    let frames = spectra.len() / SPECTRUM;
    if frames == 0 {
        return Ok(Vec::new());
    }
    let mut signal = vec![0.0; frames * HOP + 2 * TRIM];
    let mut norm = vec![0.0; signal.len()];
    let fft = FftPlanner::new().plan_fft_inverse(FFT);
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    let mut fft_buf = vec![Complex32::default(); FFT];
    for (time, frame) in spectra.chunks_exact(SPECTRUM).enumerate() {
        let (log_mag, angle) = frame.split_at(SPECTRUM / 2);
        for k in 0..=FFT / 2 {
            let bin = Complex32::from_polar(log_mag[k].exp(), angle[k]);
            fft_buf[k] = bin;
            if (1..FFT / 2).contains(&k) {
                fft_buf[FFT - k] = bin.conj();
            }
        }
        fft.process_with_scratch(&mut fft_buf, &mut scratch);
        for i in 0..FFT {
            let pos = time * HOP + i;
            signal[pos] += fft_buf[i].re * (window[i] / FFT as f32);
            norm[pos] += window[i] * window[i];
        }
    }
    let pcm: Vec<_> = signal[TRIM..signal.len() - TRIM]
        .iter()
        .zip(&norm[TRIM..norm.len() - TRIM])
        .map(|(v, w)| v / w)
        .collect();
    ensure!(
        pcm.iter().all(|v| v.is_finite()),
        "LiquidCodec produced nonfinite PCM"
    );
    Ok(pcm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_match_the_checkpoint_on_a_right_padded_clip() -> Result<()> {
        let signal: Vec<_> = (0..633)
            .map(|i| (0.25 * (std::f64::consts::TAU * 440.0 * i as f64 / 16000.0).sin()) as f32)
            .collect();
        let features = log_mel(&signal)?;
        assert_eq!(features.len(), 3 * MELS);
        // LiquidAI's feature_extractor, with a mono 440 Hz clip of 633 samples.
        for (index, expected) in [
            (0, -2.0),
            (15, -2.0),
            (139, -2.0),
            (333, 0.02495724),
            (381, -0.15081155),
        ] {
            assert!(
                (features[index] - expected).abs() < 3e-4,
                "mel bin {index}: {}",
                features[index]
            );
        }
        Ok(())
    }

    #[test]
    fn inverse_spectra_returns_exactly_one_codec_frame() -> Result<()> {
        let window: Vec<_> = (0..1280).map(|i| hann(i, 1280)).collect();
        let mut spectra = vec![0.0; 6 * SPECTRUM];
        for row in spectra.chunks_exact_mut(SPECTRUM) {
            row[..641].fill(f32::NEG_INFINITY);
            row[0] = 0.0;
        }
        let samples = inverse_spectra(&spectra, &window)?;
        assert_eq!(samples.len(), SAMPLES_PER_CODE);
        // A DC-only spectrum inverse-transforms to 1/1280 before overlap-add.
        let i = 640_usize;
        let pos = i + 480;
        let (sum, squares) = (0..6)
            .filter_map(|frame| {
                let at = pos.checked_sub(frame * 320)?;
                window.get(at).copied()
            })
            .fold((0.0_f32, 0.0_f32), |(sum, squares), w| {
                (sum + w, squares + w * w)
            });
        assert!((samples[i] - sum / squares / 1280.0).abs() < 1e-8);
        Ok(())
    }
}
