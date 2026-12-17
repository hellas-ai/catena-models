//! Single-turn image prompts: the text tokens with each image's rows in
//! place, and their positions.
use anyhow::{Context, Result, ensure};

use super::VisionKind;
use crate::tokenizer::QwenTokenizer;

/// An encoded image: the kept slot its vision plan bound, its patch grid
/// and the projector family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub slot: String,
    pub grid: [usize; 3],
    pub kind: VisionKind,
}

impl Image {
    /// The rows the projector writes: one per 2x2 patch block.
    pub fn token_count(&self) -> usize {
        self.grid[1] * self.grid[2] / 4
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub start: usize,
    pub len: usize,
}
/// A validated single-turn prompt; each span holds one image's rows.
pub struct ImagePrompt {
    pub(crate) tokens: Vec<u64>,
    pub(crate) positions: Vec<[u64; 3]>,
    pub(crate) spans: Vec<ImageSpan>,
    pub(crate) images: Vec<Image>,
    pub(crate) next_rope_position: u64,
}
impl ImagePrompt {
    pub fn new(tokenizer: &QwenTokenizer, prompt: &str, images: Vec<Image>) -> Result<Self> {
        ensure!(
            !images.is_empty(),
            "multimodal prompt requires at least one image"
        );
        ensure!(
            images.iter().all(|image| image.kind == images[0].kind),
            "cannot mix projector families"
        );
        if images[0].kind == VisionKind::Lfm3 {
            return Self::lfm3(tokenizer, prompt, images);
        }
        let start = tokenizer.special_token_id("<|vision_start|>")?;
        let end = tokenizer.special_token_id("<|vision_end|>")?;
        let pad = tokenizer.special_token_id("<|image_pad|>")?;
        for token in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
            tokenizer.special_token_id(token)?;
        }
        // Tokenize ordinary content separately so prompt text cannot introduce unmatched image spans.
        let content = tokenizer.encode_without_special_tokens(prompt.trim())?;
        let video = tokenizer.special_token_id("<|video_pad|>").ok();
        ensure!(
            !content
                .iter()
                .any(|&t| t == start || t == end || t == pad || video == Some(t)),
            "prompt text contains reserved vision tokens"
        );
        let mut tokens = tokenizer.encode_without_special_tokens("<|im_start|>user\n")?;
        let mut spans = Vec::new();
        for image in &images {
            tokens.push(start);
            let len = image.token_count();
            ensure!(
                len > 0 && image.grid[0] == 1,
                "empty or non-still image embedding"
            );
            spans.push(ImageSpan {
                start: tokens.len(),
                len,
            });
            tokens.resize(
                tokens
                    .len()
                    .checked_add(len)
                    .context("image prompt length overflow")?,
                pad,
            );
            tokens.push(end);
        }
        tokens.extend(content);
        tokens.extend(tokenizer.encode_without_special_tokens(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )?);
        let (positions, next_rope_position) = prompt_positions(tokens.len(), &spans, &images)?;
        Ok(Self {
            tokens,
            positions,
            spans,
            images,
            next_rope_position,
        })
    }

    fn expand_markers(
        tokenizer: &QwenTokenizer,
        rendered: &str,
        images: &[Image],
        marker: u64,
    ) -> Result<Self> {
        let mut tokens = Vec::new();
        let mut spans = Vec::new();
        for token in tokenizer.encode_without_special_tokens(rendered)? {
            if token == marker {
                let image = images
                    .get(spans.len())
                    .context("extra image marker in prompt")?;
                let len = image.token_count();
                ensure!(len > 0, "empty image embedding");
                spans.push(ImageSpan {
                    start: tokens.len(),
                    len,
                });
                tokens.resize(
                    tokens
                        .len()
                        .checked_add(len)
                        .context("image prompt overflow")?,
                    marker,
                );
            } else {
                tokens.push(token);
            }
        }
        ensure!(spans.len() == images.len(), "image marker count mismatch");
        let next_rope_position = tokens.len() as u64;
        Ok(Self {
            positions: (0..tokens.len()).map(|i| [i as u64; 3]).collect(),
            tokens,
            spans,
            images: images.to_vec(),
            next_rope_position,
        })
    }

    fn lfm3(tokenizer: &QwenTokenizer, prompt: &str, images: Vec<Image>) -> Result<Self> {
        let pad = tokenizer.special_token_id("<|image|>")?;
        let reserved = [
            pad,
            tokenizer.special_token_id("<|vision_start|>")?,
            tokenizer.special_token_id("<|vision_end|>")?,
            tokenizer.special_token_id("<|video|>")?,
        ];
        let content = tokenizer.encode_without_special_tokens(prompt.trim())?;
        ensure!(
            !content.iter().any(|id| reserved.contains(id)),
            "prompt text contains reserved vision tokens"
        );
        let rendered = render_image_chat(tokenizer, prompt, images.len())?;
        Self::expand_markers(tokenizer, &rendered, &images, pad)
    }
    pub fn tokens(&self) -> &[u64] {
        &self.tokens
    }
}
fn render_image_chat(
    tokenizer: &QwenTokenizer,
    prompt: &str,
    image_count: usize,
) -> Result<String> {
    let mut environment = minijinja::Environment::new();
    environment.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    environment.add_function(
        "raise_exception",
        |message: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                message,
            ))
        },
    );
    let template = tokenizer
        .chat_template()
        .context("checkpoint is missing its image chat template")?;
    let template = template
        .replace("{%- generation -%}", "")
        .replace("{%- endgeneration -%}", "")
        .replace("{% generation %}", "")
        .replace("{% endgeneration %}", "");
    environment.add_template_owned("chat", template)?;
    let mut content = (0..image_count)
        .map(|_| serde_json::json!({"type":"image"}))
        .collect::<Vec<_>>();
    content.push(serde_json::json!({"type": "text", "text": prompt.trim()}));
    let messages = [serde_json::json!({"role": "user", "content": content})];
    let rendered = environment
        .get_template("chat")?
        .render(minijinja::context! {
            messages => messages,
            tools => Vec::<serde_json::Value>::new(),
            enable_thinking => false,
            add_generation_prompt => true,
            bos_token => tokenizer.bos_token(),
            eos_token => tokenizer.eos_token(),
        })?;
    Ok(rendered)
}

fn prompt_positions(
    len: usize,
    spans: &[ImageSpan],
    images: &[Image],
) -> Result<(Vec<[u64; 3]>, u64)> {
    let grids: Vec<_> = images.iter().map(|image| image.grid).collect();
    position_ids(len, spans, &grids)
}
fn position_ids(
    len: usize,
    spans: &[ImageSpan],
    grids: &[[usize; 3]],
) -> Result<(Vec<[u64; 3]>, u64)> {
    ensure!(spans.len() == grids.len(), "image span count mismatch");
    let mut out = Vec::with_capacity(len);
    let mut pos = 0_u64;
    for (span, grid) in spans.iter().zip(grids) {
        ensure!(
            span.start >= out.len()
                && grid[0] == 1
                && grid[1] > 0
                && grid[2] > 0
                && grid[1].is_multiple_of(2)
                && grid[2].is_multiple_of(2),
            "invalid image span/grid"
        );
        while out.len() < span.start {
            out.push([pos; 3]);
            pos += 1;
        }
        let h = grid[1] / 2;
        let w = grid[2] / 2;
        ensure!(
            h.checked_mul(w) == Some(span.len)
                && span.start.checked_add(span.len).is_some_and(|n| n <= len),
            "image span length mismatch"
        );
        for y in 0..h {
            for x in 0..w {
                out.push([pos, pos + y as u64, pos + x as u64]);
            }
        }
        pos += h.max(w) as u64;
    }
    while out.len() < len {
        out.push([pos; 3]);
        pos += 1;
    }
    ensure!(out.len() == len, "position length mismatch");
    Ok((out, pos))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_span_rejected() {
        assert!(position_ids(5, &[ImageSpan { start: 3, len: 4 }], &[[1, 4, 4]]).is_err());
    }
}

#[cfg(test)]
mod reference_tests {
    use super::*;
    #[test]
    fn positions_match_pinned_transformers_two_image_fixture() -> Result<()> {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/qwen35-images.json"))?;
        let tokens = reference["tokens"].as_array().unwrap();
        let mut spans = vec![];
        let mut index = 0;
        while index < tokens.len() {
            if tokens[index].as_u64() == Some(248056) {
                let start = index;
                while index < tokens.len() && tokens[index].as_u64() == Some(248056) {
                    index += 1;
                }
                spans.push(ImageSpan {
                    start,
                    len: index - start,
                });
            } else {
                index += 1;
            }
        }
        let grids: Vec<[usize; 3]> = serde_json::from_value(reference["grids"].clone())?;
        let (positions, next) = position_ids(tokens.len(), &spans, &grids)?;
        assert_eq!(serde_json::json!(positions), reference["positions"]);
        assert_eq!(
            next as i64 - tokens.len() as i64,
            reference["rope_delta"].as_i64().unwrap()
        );
        Ok(())
    }
}
