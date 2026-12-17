//! One way to run every model: a program, plans over it, and an executor.
//!
//! A model builds its [`Program`] once from checkpoint metadata, then turns
//! each request into a [`Plan`]: input buffers, calls into the program, an
//! optional step loop and the buffers to return. Plans name weights only as
//! checkpoint tensors; every transform of a weight runs in a setup entry on
//! the device. An [`Executor`] runs plans. [`local::Local`] runs them on this
//! process's GPU and keeps named results between plans, which is what
//! sessions build on.
pub mod local;

use safetensors::Dtype;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Request and output failures a caller can report or act on. Everything
/// else, such as an invalid checkpoint or a runtime failure, is [`Error::Other`].
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("input length {len} exceeds the model limit of {max}")]
    TooLong { len: usize, max: usize },
    /// A text request or session longer than the model's context.
    #[error("{len} tokens exceed the model context of {max}")]
    Context { len: u64, max: usize },
    #[error("token limit {requested} is outside 1 to {max}")]
    MaxTokens { requested: usize, max: usize },
    #[error("unknown language code {0}")]
    UnknownLanguage(String),
    #[error("unknown voice {0:?}")]
    UnknownVoice(String),
    /// An image size and step count the model does not declare.
    #[error("{width}x{height} images at {steps} steps are not a shape this model runs")]
    ImageShape {
        width: usize,
        height: usize,
        steps: usize,
    },
    /// A transcription stopped at the token limit before the model finished.
    #[error("transcription reached the token limit; retry a shorter recording")]
    TokenLimit,
    #[error("model produced nonfinite or entirely suppressed logits")]
    NonfiniteLogits,
    #[error("token ID {0} is outside the vocabulary")]
    UnknownToken(u64),
    #[error("decision models do not generate text")]
    NotGenerative,
    #[error("model does not answer decisions")]
    NotDecision,
    /// A request or session call this model or state cannot take.
    #[error("{0}")]
    Usage(&'static str),
    /// A checkpoint format or request feature the model does not run.
    #[error("{0} is not supported")]
    Unsupported(&'static str),
    #[error("invalid model output: {0}")]
    InvalidOutput(&'static str),
    /// A step declaration a reader of its chunks could not check.
    #[error("invalid step: {0}")]
    InvalidStep(&'static str),
    /// A step chunk's buffer is over its bound, or its length slot counts
    /// more bytes than the buffer holds.
    #[error("chunk {name} has length {len}, buffer size {size}, maximum {max}")]
    ChunkLength {
        name: String,
        len: u64,
        size: u64,
        max: u64,
    },
    #[error("tokenizer failed")]
    Tokenizer(#[source] tokenizers::Error),
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

/// Checkpoint metadata, read when a model builds its program.
pub trait Tensors {
    /// The stored type of tensor `name` in checkpoint file `file`. Fails if
    /// the tensor is missing or its shape is not `shape`.
    fn tensor(&self, file: &str, name: &str, shape: &[usize]) -> anyhow::Result<Dtype>;
    /// What `file` stores for tensor `name`, for models that check its
    /// alignment or whose request decides its shape.
    fn stored(&self, file: &str, name: &str) -> anyhow::Result<Stored>;
}

/// One tensor as a checkpoint file stores it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stored {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Bytes from the start of the file.
    pub offset: u64,
}

/// A tensor of one checkpoint file, passed to the program unchanged.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tensor {
    pub file: String,
    pub name: String,
}

/// One argument of a call, in entry order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Arg {
    /// A plan input buffer by name.
    Input(String),
    U32(u32),
    U64(u64),
    /// An f32 by its bits, so arguments compare exactly.
    F32Bits(u32),
    Tensor(Tensor),
    /// A value bound by an earlier call, an earlier plan or the program's setup.
    Slot(String),
    /// A fresh buffer of this many zero bytes.
    Zeroed(u64),
    /// `base` plus the step index; only meaningful in a [`Step`].
    Counter(u64),
}

/// A program entry and where its results go. `None` discards a result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    pub entry: String,
    pub args: Vec<Arg>,
    pub bind: Vec<Option<String>>,
}

/// A step argument may differ between the first step and the rest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepArg {
    Arg(Arg),
    FirstThen { first: Arg, then: Arg },
}

/// A call repeated after the plan's calls. After each step its chunks are
/// published in order; the loop then ends on a [`Stop`] value, after
/// `max_steps`, or when the caller's callback declines a chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub entry: String,
    pub args: Vec<StepArg>,
    pub bind: Vec<Option<String>>,
    pub stop: Option<Stop>,
    pub chunks: Vec<Chunk>,
    pub max_steps: u64,
}

/// The step's control value: the u64 in `slot`, read after each step. The
/// loop ends after the step whose value is one of `any_of`. `slot` must be
/// published as a whole 8-byte [`U64LE`] chunk, so the stop can be checked
/// from the published chunks alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stop {
    pub slot: String,
    pub any_of: Vec<u64>,
}

/// Bytes a step publishes after every step: the buffer in `slot`, or the
/// prefix of it that the u64 in `len` counts. Empty prefixes are not
/// published. `name` and `format` reach the consumer unchanged; names are
/// unique within a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub slot: String,
    pub len: Option<String>,
    pub name: String,
    pub format: String,
    /// The largest buffer `slot` may hold, at most [`MAX_CHUNK_BYTES`].
    pub max_bytes: u64,
}

/// The format of a chunk holding one little-endian u64, such as a token.
pub const U64LE: &str = "catena.u64le.v1";
/// The largest chunk a step may publish each step.
pub const MAX_CHUNK_BYTES: u64 = 64 * 1024;

impl Chunk {
    /// The token in `slot`, published as `emitted`.
    pub fn tokens(slot: &str) -> Self {
        Self::u64(slot, "emitted")
    }

    /// The u64 in `slot`, published under `name` as [`U64LE`].
    pub fn u64(slot: &str, name: &str) -> Self {
        Self {
            slot: slot.into(),
            len: None,
            name: name.into(),
            format: U64LE.into(),
            max_bytes: 8,
        }
    }

    /// The u64 a [`U64LE`] chunk holds.
    pub fn read_u64(bytes: &[u8]) -> Result<u64> {
        let bytes = <[u8; 8]>::try_from(bytes)
            .map_err(|_| Error::InvalidOutput("u64 chunk is not 8 bytes"))?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn is_control(&self, stop: &Stop) -> bool {
        self.slot == stop.slot && self.len.is_none() && self.format == U64LE && self.max_bytes == 8
    }
}

impl Step {
    /// The stop rule and the chunk that publishes its value. Fails unless
    /// that chunk exists, chunk names are unique and every bound is 1 to
    /// [`MAX_CHUNK_BYTES`].
    pub fn control(&self) -> Result<Option<(&Stop, &Chunk)>> {
        let mut names = std::collections::BTreeSet::new();
        for chunk in &self.chunks {
            if !names.insert(&chunk.name) {
                return Err(Error::InvalidStep("chunk names must be unique"));
            }
            if !(1..=MAX_CHUNK_BYTES).contains(&chunk.max_bytes) {
                return Err(Error::InvalidStep("invalid chunk byte bound"));
            }
        }
        let Some(stop) = &self.stop else {
            return Ok(None);
        };
        let chunk = self
            .chunks
            .iter()
            .find(|c| c.is_control(stop))
            .ok_or(Error::InvalidStep("a stop requires a whole u64le chunk"))?;
        Ok(Some((stop, chunk)))
    }

    /// Publish one step's chunks to `emit`, in order, reading each slot's
    /// bytes with `read`. Returns whether the loop goes on: false once `emit`
    /// declines a chunk or after the step whose control value stops it.
    pub fn publish(
        &self,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>>,
        emit: &mut dyn FnMut(&Chunk, &[u8]) -> bool,
    ) -> Result<bool> {
        let control = self.control()?;
        let mut stopped = false;
        for chunk in &self.chunks {
            let mut bytes = read(&chunk.slot)?;
            let size = bytes.len() as u64;
            let len = match &chunk.len {
                None => size,
                Some(len) => Chunk::read_u64(&read(len)?)?,
            };
            if len > size || size > chunk.max_bytes {
                return Err(Error::ChunkLength {
                    name: chunk.name.clone(),
                    len,
                    size,
                    max: chunk.max_bytes,
                });
            }
            bytes.truncate(len as usize);
            if let Some((stop, control)) = control
                && control.name == chunk.name
            {
                stopped |= stop.any_of.contains(&Chunk::read_u64(&bytes)?);
            }
            if !bytes.is_empty() && !emit(chunk, &bytes) {
                return Ok(false);
            }
        }
        Ok(!stopped)
    }
}

/// A plan input. Executors upload it once per plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub name: String,
    pub data: Data,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    U64(Vec<u64>),
}

/// A slot whose device buffer the plan returns, with its largest size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    pub slot: String,
    pub max_bytes: u64,
}

/// A model's Hex source and the setup calls that prepare its weights once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    /// Model definitions, before the runtime sources and dialect rendering.
    pub source: String,
    /// Setup calls run once, in order, when the program loads. They read
    /// checkpoint tensors, scalars, zeroed scratch and earlier setup slots;
    /// the slots they bind are readable by every plan.
    pub setup: Vec<Call>,
}

/// One unit of work over a program.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub inputs: Vec<Buffer>,
    pub calls: Vec<Call>,
    pub step: Option<Step>,
    pub outputs: Vec<Output>,
    /// Slots kept as executor state for later plans; the rest are freed.
    pub keep: Vec<String>,
}

/// Runs plans over loaded programs.
pub trait Executor {
    type Program;
    /// Slots kept between plans.
    type State: Default;
    fn load(&self, program: &Program) -> Result<Self::Program>;
    /// Run `plan`, moving and binding slots in `state`. Slots of `shared` can
    /// be read but not moved. `emit` sees each published step chunk and
    /// returns false to end the loop. Returns the plan's outputs in declared
    /// order.
    fn run(
        &self,
        program: &Self::Program,
        plan: &Plan,
        state: &mut Self::State,
        shared: Option<&Self::State>,
        emit: &mut dyn FnMut(&Chunk, &[u8]) -> bool,
    ) -> Result<Vec<(String, Vec<u8>)>>;
    /// The byte length of a kept buffer, if `slot` holds one.
    fn byte_len(&self, state: &Self::State, slot: &str) -> Option<u64>;
}

/// Mono audio at the model's sample rate to text.
#[derive(Clone, Copy, Debug)]
pub struct Transcribe<'a> {
    pub samples: &'a [f32],
    /// Detect the language when `None`.
    pub language: Option<&'a str>,
    pub max_tokens: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transcript {
    pub text: String,
    pub tokens: Vec<u32>,
    pub language: String,
}

/// Find a named output buffer.
pub fn output<'a>(outputs: &[(&str, &'a [u8])], name: &'static str) -> Result<&'a [u8]> {
    outputs
        .iter()
        .find(|(slot, _)| *slot == name)
        .map(|(_, bytes)| *bytes)
        .ok_or(Error::InvalidOutput(name))
}

/// A prompt to an image of `width` by `height` pixels after `steps`
/// denoising steps, from the noise `seed` draws.
#[derive(Clone, Copy, Debug)]
pub struct Paint<'a> {
    pub prompt: &'a str,
    pub seed: u64,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
}
/// Normalized row-major RGB, three F32 values per pixel.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub rgb: Vec<f32>,
}
impl Picture {
    /// Quantize to an 8-bit RGB PNG of `width` by `height` pixels.
    pub fn png(&self, width: usize, height: usize) -> Result<Vec<u8>> {
        if self.rgb.len() != width * height * 3 {
            return Err(Error::InvalidOutput("image output has wrong dimensions"));
        }
        let bytes: Vec<_> = self
            .rgb
            .iter()
            .map(|v| (v * 255.).round_ties_even() as u8)
            .collect();
        let mut output = Vec::new();
        let mut png = png::Encoder::new(
            &mut output,
            u32::try_from(width).map_err(anyhow::Error::from)?,
            u32::try_from(height).map_err(anyhow::Error::from)?,
        );
        png.set_color(png::ColorType::Rgb);
        png.set_depth(png::BitDepth::Eight);
        png.write_header()
            .and_then(|mut writer| writer.write_image_data(&bytes))
            .map_err(anyhow::Error::from)?;
        Ok(output)
    }
}

/// `text` spoken in `voice` at `speed` times the model's natural rate.
#[derive(Clone, Copy, Debug)]
pub struct Speak<'a> {
    pub text: &'a str,
    pub voice: &'a str,
    pub speed: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn step(stop: Option<Stop>, chunks: Vec<Chunk>) -> Step {
        Step {
            entry: "step".into(),
            args: Vec::new(),
            bind: Vec::new(),
            stop,
            chunks,
            max_steps: 4,
        }
    }

    fn audio(len: Option<&str>, max_bytes: u64) -> Chunk {
        Chunk {
            slot: "pcm".into(),
            len: len.map(Into::into),
            name: "audio".into(),
            format: "audio.pcm_s16le.24000".into(),
            max_bytes,
        }
    }

    /// Each published chunk's name and bytes.
    type Published = Vec<(String, Vec<u8>)>;

    /// Publish one step over `slots`, returning whether the loop goes on and
    /// what was published.
    fn publish(step: &Step, slots: &[(&str, Vec<u8>)], accept: usize) -> Result<(bool, Published)> {
        let slots: BTreeMap<_, _> = slots.iter().cloned().collect();
        let mut seen = Vec::new();
        let more = step.publish(
            &mut |slot| {
                slots
                    .get(slot)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("no slot {slot}").into())
            },
            &mut |chunk, bytes| {
                seen.push((chunk.name.clone(), bytes.to_vec()));
                seen.len() < accept
            },
        )?;
        Ok((more, seen))
    }

    fn token(n: u64) -> Vec<u8> {
        n.to_le_bytes().to_vec()
    }

    #[test]
    fn chunks_are_published_in_declared_order() -> Result<()> {
        let step = step(None, vec![Chunk::tokens("token"), audio(None, 4)]);
        let (more, seen) = publish(
            &step,
            &[("token", token(7)), ("pcm", vec![1, 2, 3, 4])],
            usize::MAX,
        )?;
        assert!(more);
        assert_eq!(
            seen,
            [
                ("emitted".to_owned(), token(7)),
                ("audio".to_owned(), vec![1, 2, 3, 4])
            ]
        );
        Ok(())
    }

    #[test]
    fn a_length_slot_cuts_the_chunk_and_empty_chunks_are_skipped() -> Result<()> {
        let step = step(None, vec![audio(Some("count"), 4), Chunk::tokens("token")]);
        let slots = |count: u64| {
            vec![
                ("pcm", vec![1, 2, 3, 4]),
                ("count", token(count)),
                ("token", token(9)),
            ]
        };
        let (_, seen) = publish(&step, &slots(2), usize::MAX)?;
        assert_eq!(seen[0], ("audio".to_owned(), vec![1, 2]));
        let (_, seen) = publish(&step, &slots(0), usize::MAX)?;
        assert_eq!(seen, [("emitted".to_owned(), token(9))]);
        assert!(matches!(
            publish(&step, &slots(5), usize::MAX),
            Err(Error::ChunkLength {
                len: 5,
                size: 4,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn chunks_over_their_limit_fail() {
        // The buffer is bounded, not only the published prefix.
        let step = step(None, vec![audio(Some("count"), 3)]);
        let slots = [("pcm", vec![0; 4]), ("count", token(1))];
        let error = publish(&step, &slots, usize::MAX).unwrap_err();
        assert!(matches!(
            error,
            Error::ChunkLength {
                len: 1,
                size: 4,
                max: 3,
                ..
            }
        ));
    }

    #[test]
    fn a_stop_value_ends_the_loop_after_the_step_is_published() -> Result<()> {
        let stop = Stop {
            slot: "token".into(),
            any_of: vec![2],
        };
        let step = step(Some(stop), vec![Chunk::tokens("token"), audio(None, 4)]);
        let slots = |n| vec![("token", token(n)), ("pcm", vec![5])];
        assert!(publish(&step, &slots(1), usize::MAX)?.0);
        let (more, seen) = publish(&step, &slots(2), usize::MAX)?;
        assert!(!more);
        assert_eq!(seen.len(), 2);
        Ok(())
    }

    #[test]
    fn declining_a_chunk_cancels_the_rest() -> Result<()> {
        let step = step(None, vec![Chunk::tokens("token"), audio(None, 4)]);
        let (more, seen) = publish(&step, &[("token", token(1)), ("pcm", vec![5])], 1)?;
        assert!(!more);
        assert_eq!(seen.len(), 1);
        Ok(())
    }

    #[test]
    fn stops_must_be_published_as_u64_chunks() -> Result<()> {
        let stop = |slot: &str| {
            Some(Stop {
                slot: slot.into(),
                any_of: vec![0],
            })
        };
        assert!(
            step(stop("token"), vec![Chunk::tokens("token")])
                .control()?
                .is_some()
        );
        assert!(step(None, Vec::new()).control()?.is_none());
        for chunks in [
            Vec::new(),
            vec![Chunk::u64("other", "emitted")],
            vec![Chunk {
                max_bytes: 16,
                ..Chunk::tokens("token")
            }],
            vec![Chunk {
                len: Some("count".into()),
                ..Chunk::tokens("token")
            }],
            vec![Chunk {
                format: "raw".into(),
                ..Chunk::tokens("token")
            }],
            vec![Chunk::tokens("token"), audio(None, 0)],
            vec![Chunk::tokens("token"), audio(None, MAX_CHUNK_BYTES + 1)],
            vec![Chunk::tokens("token"), Chunk::tokens("other")],
        ] {
            assert!(matches!(
                step(stop("token"), chunks).control(),
                Err(Error::InvalidStep(_))
            ));
        }
        Ok(())
    }
}
