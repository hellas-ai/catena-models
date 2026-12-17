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
pub mod text;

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
    #[error("invalid model output: {0}")]
    InvalidOutput(&'static str),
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

/// A call repeated after the plan's calls. After each step the u64 in `emit`
/// is emitted; the loop ends on a value in `stop`, after `max_steps`, or when
/// the caller's callback declines more.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub entry: String,
    pub args: Vec<StepArg>,
    pub bind: Vec<Option<String>>,
    pub emit: String,
    pub stop: Vec<u64>,
    pub max_steps: u64,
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
    /// Each setup call reads only checkpoint tensors. Its bound slots are
    /// readable by every plan.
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
    /// be read but not moved. `emit` sees each step's value and returns false
    /// to end the loop. Returns the plan's outputs in declared order.
    fn run(
        &self,
        program: &Self::Program,
        plan: &Plan,
        state: &mut Self::State,
        shared: Option<&Self::State>,
        emit: &mut dyn FnMut(u64) -> bool,
    ) -> Result<Vec<(String, Vec<u8>)>>;
    /// The byte length of a kept buffer, if `slot` holds one.
    fn byte_len(&self, state: &Self::State, slot: &str) -> Option<u64>;
}

/// What a request may ask for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Expected input sample rate, for audio models.
    pub sample_rate: Option<u32>,
    pub max_input: InputLimit,
    /// Most tokens one request may generate.
    pub max_tokens: usize,
    /// Language codes a request may name.
    pub languages: Vec<String>,
}
/// The longest input a request may give, in its unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputLimit {
    Samples(usize),
    Tokens(usize),
}

/// Mono audio at [`Limits::sample_rate`] to text.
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
