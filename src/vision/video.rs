use std::{io::ErrorKind, path::Path, process::Command};

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use super::{VisionConfig, image};

const MAX_TOKENS: usize = 4096;

pub(crate) struct VideoFrames {
    rgb: Vec<u8>,
    width: usize,
    height: usize,
    fps: f64,
}

impl VideoFrames {
    pub(crate) fn open(path: &Path, config: &VisionConfig) -> Result<Self> {
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "V:0",
                "-show_entries",
                "stream=width,height,duration:stream_side_data=rotation:format=duration",
                "-of",
                "json",
                "-i",
            ])
            .arg(path)
            .output()
            .map_err(|error| tool_error("ffprobe", error))?;
        ensure!(
            probe.status.success(),
            "probing {}: {}",
            path.display(),
            String::from_utf8_lossy(&probe.stderr).trim()
        );
        let metadata: Value =
            serde_json::from_slice(&probe.stdout).context("reading ffprobe metadata")?;
        let stream = metadata["streams"]
            .get(0)
            .context("file has no video stream")?;
        let duration = |value: &Value| {
            value
                .as_str()?
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite() && *n > 0.0)
        };
        let duration = duration(&stream["duration"])
            .or_else(|| duration(&metadata["format"]["duration"]))
            .context("video must have a finite positive duration")?;
        let dimension = |name: &str| {
            stream[name]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .with_context(|| format!("invalid video {name}"))
        };
        let (mut width, mut height) = (dimension("width")?, dimension("height")?);
        if stream["side_data_list"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|side| {
                side["rotation"]
                    .as_i64()
                    .is_some_and(|angle| angle.rem_euclid(180) == 90)
            })
        {
            std::mem::swap(&mut width, &mut height);
        }

        let samples = ((duration * 2.0) as usize).clamp(4, 384);
        // Keep the rate representable by FFmpeg's rational FPS filter.
        let fps = (samples as f64 / duration).min(1_000.0);
        let block = config.patch_size * config.merge_size;
        let max_blocks = MAX_TOKENS / samples.div_ceil(2);
        let (mut height, mut width) = image::smart_resize(
            height,
            width,
            block,
            block * block,
            max_blocks * block * block,
        )?;
        // Rounding and the one-block minimum dimension can exceed the remaining budget.
        if width >= height {
            width = width.min(max_blocks / (height / block) * block);
        } else {
            height = height.min(max_blocks / (width / block) * block);
        }
        ensure!(
            width > 0 && height > 0,
            "video cannot fit the vision token budget"
        );
        let filter = format!(
            "setpts=PTS-STARTPTS,fps={fps}:start_time=0:round=near:eof_action=pass,scale={width}:{height}:flags=bicubic"
        );
        let decoded = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(path)
            .args([
                "-map",
                "0:V:0",
                "-vf",
                &filter,
                "-frames:v",
                &samples.to_string(),
            ])
            .args([
                "-c:v",
                "rawvideo",
                "-threads:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ])
            .output()
            .map_err(|error| tool_error("ffmpeg", error))?;
        ensure!(
            decoded.status.success(),
            "decoding {}: {}",
            path.display(),
            String::from_utf8_lossy(&decoded.stderr).trim()
        );
        ensure!(!decoded.stdout.is_empty(), "video has no decodable frames");
        ensure!(
            decoded.stdout.len().is_multiple_of(width * height * 3),
            "decoder returned a truncated video frame"
        );
        Ok(Self {
            rgb: decoded.stdout,
            width,
            height,
            fps,
        })
    }

    pub(crate) fn tokens_per_pair(&self, config: &VisionConfig) -> usize {
        let block = config.patch_size * config.merge_size;
        (self.width / block) * (self.height / block)
    }

    pub(crate) fn pairs(&self) -> impl Iterator<Item = (f64, &[u8], &[u8])> {
        let frame_bytes = self.width * self.height * 3;
        self.rgb
            .chunks(2 * frame_bytes)
            .enumerate()
            .map(move |(pair, frames)| {
                let (first, second) = frames.split_at(frame_bytes);
                let (last, second) = if second.is_empty() {
                    (0, first)
                } else {
                    (1, second)
                };
                let timestamp = (2 * pair) as f64 / self.fps + last as f64 / (2.0 * self.fps);
                (timestamp, first, second)
            })
    }

    pub(crate) fn patches(&self, rgb: &[u8], config: &VisionConfig) -> image::ImagePatches {
        image::ImagePatches::from_resized_rgb(rgb.to_vec(), self.width, self.height, config)
    }
}

fn tool_error(tool: &str, error: std::io::Error) -> anyhow::Error {
    if error.kind() == ErrorKind::NotFound {
        anyhow::anyhow!("{tool} is required for video input. Install FFmpeg and add it to PATH.")
    } else {
        anyhow::Error::from(error).context(format!("running {tool}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_sample_count_repeats_last_frame_at_its_timestamp() {
        let video = VideoFrames {
            rgb: (0..9).collect(),
            width: 1,
            height: 1,
            fps: 2.0,
        };
        let pairs = video.pairs().collect::<Vec<_>>();
        assert_eq!(
            pairs,
            [
                (0.25, &[0, 1, 2][..], &[3, 4, 5][..]),
                (1.0, &[6, 7, 8][..], &[6, 7, 8][..]),
            ]
        );
    }
}
