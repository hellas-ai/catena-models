use std::{
    fs::{self, DirBuilder},
    io::Write,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

use anyhow::{Context, Result, ensure};

use super::{FPS, Geometry, SAMPLE_RATE};

pub(super) fn check_encoder() -> Result<()> {
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
        .context("FFmpeg is required for MiniMax H3 MP4 export")?;
    ensure!(output.status.success(), "ffmpeg -encoders failed");
    let encoders = String::from_utf8_lossy(&output.stdout);
    for expected in ["libx264", "aac"] {
        ensure!(
            encoders
                .lines()
                .any(|line| line.split_whitespace().nth(1) == Some(expected)),
            "FFmpeg does not provide the {expected} encoder"
        );
    }
    Ok(())
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(parent: &Path) -> Result<Self> {
        for _ in 0..16 {
            let path = parent.join(format!(".minimax-h3-{:016x}", rand::random::<u64>()));
            match DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(error).with_context(|| format!("creating {}", path.display()));
                }
            }
        }
        anyhow::bail!("could not create a temporary export directory")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) struct Export {
    child: Child,
    scratch: Scratch,
    frame_bytes: usize,
    frames: usize,
}

impl Export {
    pub(super) fn start(output: &Path, geometry: &Geometry, audio: &[f32]) -> Result<Self> {
        let samples = geometry.audio_frames * 800;
        ensure!(
            audio.len() == 2 * samples && audio.iter().all(|v| v.is_finite()),
            "invalid decoded stereo audio"
        );
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let scratch = Scratch::new(parent)?;
        let wav_path = scratch.0.join("audio.wav");
        let mut wav = hound::WavWriter::create(
            &wav_path,
            hound::WavSpec {
                channels: 2,
                sample_rate: SAMPLE_RATE,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        let (left, right) = audio.split_at(samples);
        for (&left, &right) in left.iter().zip(right) {
            for sample in [left, right] {
                wav.write_sample((sample.clamp(-1.0, 1.0) * 32767.0) as i16)?;
            }
        }
        wav.finalize()?;

        let child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
            ])
            .arg(format!("{}x{}", geometry.width, geometry.height))
            .arg("-framerate")
            .arg(FPS.to_string())
            .args(["-i", "pipe:0", "-i"])
            .arg(wav_path)
            .args([
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
            ])
            .arg(scratch.0.join("output.mp4"))
            .stdin(Stdio::piped())
            .spawn()
            .context("starting FFmpeg")?;
        Ok(Self {
            child,
            scratch,
            frame_bytes: geometry.width * geometry.height * 3,
            frames: 0,
        })
    }

    pub(super) fn write(&mut self, rgb: &[f32]) -> Result<()> {
        ensure!(
            rgb.len().is_multiple_of(self.frame_bytes) && rgb.iter().all(|v| v.is_finite()),
            "invalid decoded RGB frames"
        );
        let bytes: Vec<_> = rgb
            .iter()
            .map(|v| (v * 255.0).round_ties_even() as u8)
            .collect();
        self.child
            .stdin
            .as_mut()
            .context("FFmpeg input is closed")?
            .write_all(&bytes)
            .context("writing RGB frames to FFmpeg")?;
        self.frames += bytes.len() / self.frame_bytes;
        Ok(())
    }

    pub(super) fn finish(mut self, output: &Path, expected_frames: usize) -> Result<()> {
        ensure!(
            self.frames == expected_frames,
            "decoded {} frames, expected {expected_frames}",
            self.frames
        );
        drop(self.child.stdin.take());
        let status = self.child.wait().context("waiting for FFmpeg")?;
        ensure!(status.success(), "FFmpeg failed with {status}");
        fs::rename(self.scratch.0.join("output.mp4"), output)
            .with_context(|| format!("publishing {}", output.display()))
    }
}

impl Drop for Export {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
