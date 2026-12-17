//! Qwen3, Qwen3.5 and LFM3 text models stored as plain GGUF tensors or as
//! Hugging Face safetensors.
//!
//! The program's `qwen3.init` allocates a session's state and `qwen3` appends
//! tokens to it, returning BF16 logits and the greedy next token. A session
//! keeps that state in its executor between plans. A decision model (LFM3 d1)
//! only prefills whole prompts and reads their logits.
use crate::{
    catena::{
        InferenceOptions, PrefillDtype, generated_model_source_for_options,
        generated_multimodal_source,
    },
    checkpoint::tensor_paths,
    harness::{
        Arg, Buffer, Call, Chunk, Data, Error, Executor, Output, Plan, Program, Result, Step,
        StepArg, Stop, Tensor, Tensors,
    },
    spec::{ModelArchitecture, ModelConfig, WeightDtype, weight_specs},
    vision::{ImagePrompt, VisionKind},
};
use anyhow::{Context, ensure};
use safetensors::Dtype;
use std::path::Path;

mod hf;
pub use hf::Safetensors;

const INIT: &str = "qwen3.init";
const APPEND: &str = "qwen3";
const LOGITS: &str = "logits";
const NEXT: &str = "next";

/// A text model's program and the weights its plans pass.
pub struct Text {
    config: ModelConfig,
    program: Program,
    /// Checkpoint tensors, or the setup results made from them.
    weights: Vec<Arg>,
    /// Slot names of the session state, in `qwen3.init` output order.
    states: Vec<String>,
    /// Whether the program has `qwen3.multimodal` for image prompts.
    images: bool,
}

impl Text {
    /// Open the model `config` describes, stored as plain tensors in the GGUF
    /// file `file` that `tensors` describes.
    pub fn open(
        config: ModelConfig,
        file: &str,
        tensors: &impl Tensors,
        options: InferenceOptions,
    ) -> Result<Self> {
        supported(&config)?;
        gguf_prefill(options)?;
        Ok(Self::build(config, file, tensors, options)?)
    }
    fn build(
        config: ModelConfig,
        file: &str,
        tensors: &impl Tensors,
        options: InferenceOptions,
    ) -> anyhow::Result<Self> {
        validate(&config, options)?;
        let weights = weight_specs(&config)?
            .into_iter()
            .map(|spec| {
                let stored = tensors.tensor(file, &spec.gguf_name, &spec.shape)?;
                let expected = match spec.dtype {
                    WeightDtype::F16 => Dtype::F16,
                    WeightDtype::F32 => Dtype::F32,
                    WeightDtype::Bf16 => Dtype::BF16,
                };
                ensure!(
                    stored == expected,
                    "GGUF tensor {} is {stored:?}, expected {expected:?}",
                    spec.gguf_name
                );
                Ok(Arg::Tensor(Tensor {
                    file: file.to_owned(),
                    name: spec.gguf_name,
                }))
            })
            .collect::<anyhow::Result<_>>()?;
        Self::with_weights(config, weights, Default::default(), options, false)
    }

    /// Open the local GGUF at `path`: one file, a shard of a set, or a
    /// directory of shards, checked as the direct loader checks them. `full`
    /// is the complete model when `config` keeps only its leading layers.
    /// Tensors are named by file name, so shards must share a directory.
    pub fn open_gguf(
        path: &Path,
        config: ModelConfig,
        full: Option<&ModelConfig>,
        options: InferenceOptions,
    ) -> Result<Self> {
        supported(&config)?;
        gguf_prefill(options)?;
        Ok(Self::build_gguf(path, config, full, options, false)?)
    }

    /// [`Text::open_gguf`], with the entry that reads image prompts.
    pub fn open_gguf_for_images(
        path: &Path,
        config: ModelConfig,
        options: InferenceOptions,
    ) -> Result<Self> {
        supported(&config)?;
        gguf_prefill(options)?;
        Ok(Self::build_gguf(path, config, None, options, true)?)
    }
    fn build_gguf(
        path: &Path,
        config: ModelConfig,
        full: Option<&ModelConfig>,
        options: InferenceOptions,
        images: bool,
    ) -> anyhow::Result<Self> {
        validate(&config, options)?;
        let specs = weight_specs(&config)?;
        let paths = tensor_paths(path, &config, full, &specs)?;
        let weights = specs
            .iter()
            .zip(&paths)
            .map(|(spec, path)| {
                let file = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .with_context(|| format!("GGUF path {} has no file name", path.display()))?;
                ensure!(
                    path.parent() == paths[0].parent(),
                    "GGUF shards must share a directory"
                );
                Ok(Arg::Tensor(Tensor {
                    file: file.to_owned(),
                    name: spec.gguf_name.clone(),
                }))
            })
            .collect::<anyhow::Result<_>>()?;
        Self::with_weights(config, weights, Default::default(), options, images)
    }

    /// Open the Qwen3, Qwen3.5 or LFM3 model `config` describes, stored as
    /// the Hugging Face safetensors `checkpoint`, whose files `tensors`
    /// describes.
    pub fn open_safetensors(
        config: ModelConfig,
        checkpoint: &Safetensors,
        tensors: &impl Tensors,
        options: InferenceOptions,
    ) -> Result<Self> {
        supported(&config)?;
        validate(&config, options)?;
        let setup = hf::setup(&config, checkpoint, tensors, options.prefill_dtype)?;
        Ok(Self::with_weights(
            config,
            setup.weights,
            (setup.source, setup.calls),
            options,
            false,
        )?)
    }

    /// `weights` are the arguments of `weight_specs(&config)`, in order;
    /// `setup` holds the entries and calls that make the slots among them.
    /// `images` adds the entry that reads image prompts.
    fn with_weights(
        config: ModelConfig,
        weights: Vec<Arg>,
        (entries, setup): (String, Vec<Call>),
        options: InferenceOptions,
        images: bool,
    ) -> anyhow::Result<Self> {
        let mut source = if images {
            generated_multimodal_source(&config, options)?
        } else {
            generated_model_source_for_options(&config, options)?
        };
        source.push_str(&entries);
        let states = (0..state_count(&source)?)
            .map(|i| format!("s{i}"))
            .collect();
        Ok(Self {
            config,
            program: Program { source, setup },
            weights,
            states,
            images,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    /// The checkpoint tensors every plan passes as stored.
    pub fn weights(&self) -> impl Iterator<Item = &Tensor> {
        self.weights.iter().filter_map(|arg| match arg {
            Arg::Tensor(tensor) => Some(tensor),
            _ => None,
        })
    }
    /// LFM3 d1 attends both ways, so it reads logits but generates nothing.
    pub fn is_decision(&self) -> bool {
        self.config
            .lfm3
            .as_ref()
            .is_some_and(|l| !l.causal_attention)
    }

    /// Generate from `prompt` until a token of `stops` or the end-of-sequence
    /// token, or `max_new` tokens. Each step emits its token.
    pub fn generate(&self, prompt: &[u64], max_new: u64, stops: &[u64]) -> Result<Plan> {
        if self.is_decision() {
            return Err(Error::NotGenerative);
        }
        usage(
            !prompt.is_empty() && max_new > 0,
            "prompt and generation must be nonempty",
        )?;
        self.check_tokens(prompt.iter().chain(stops))?;
        let len = prompt.len() as u64;
        let capacity = len.saturating_add(max_new);
        self.check_capacity(capacity)?;
        let mut stop = stops.to_vec();
        stop.extend(self.config.eos_token_id);
        stop.sort_unstable();
        stop.dedup();
        let mut args = vec![StepArg::FirstThen {
            first: Arg::Input(PROMPT.into()),
            then: Arg::Slot(NEXT.into()),
        }];
        args.extend(self.slots().map(StepArg::Arg));
        args.extend([
            StepArg::Arg(Arg::U64(capacity)),
            StepArg::FirstThen {
                first: Arg::U64(0),
                then: Arg::Counter(len - 1),
            },
        ]);
        args.extend(self.tensors().map(StepArg::Arg));
        Ok(Plan {
            inputs: vec![tokens(PROMPT, prompt)],
            calls: vec![self.init(capacity)],
            step: Some(Step {
                entry: APPEND.into(),
                args,
                bind: self.binds(None, Some(NEXT)),
                stop: Some(Stop {
                    slot: NEXT.into(),
                    any_of: stop,
                }),
                chunks: vec![Chunk::tokens(NEXT)],
                max_steps: max_new,
            }),
            ..Plan::default()
        })
    }

    /// Prefill each prompt alone and return its final logits as `logits-NN`.
    pub fn decide(&self, prompts: &[Vec<u64>]) -> Result<Plan> {
        if !self.is_decision() {
            return Err(Error::NotDecision);
        }
        let mut plan = Plan::default();
        for (i, prompt) in prompts.iter().enumerate() {
            usage(!prompt.is_empty(), "decision prompts must be nonempty")?;
            self.check_tokens(prompt)?;
            let capacity = prompt.len() as u64;
            self.check_capacity(capacity)?;
            let (input, logits) = (format!("{PROMPT}-{i:02}"), decision_logits(i));
            plan.inputs.push(tokens(&input, prompt));
            plan.calls.push(self.init(capacity));
            plan.calls.push(Call {
                entry: APPEND.into(),
                args: self.append_args(Arg::Input(input), capacity, 0),
                bind: self.binds(Some(&logits), None),
            });
            plan.outputs.push(Output {
                slot: logits,
                max_bytes: self.logits_bytes(),
            });
        }
        Ok(plan)
    }

    /// Widen a `logits` output from BF16, rejecting nonfinite values.
    pub fn logits(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        if bytes.len() as u64 != self.logits_bytes() {
            return Err(Error::InvalidOutput("logits"));
        }
        let logits = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect::<Vec<_>>();
        if !logits.iter().all(|value| value.is_finite()) {
            return Err(Error::NonfiniteLogits);
        }
        Ok(logits)
    }

    /// A fresh session holding up to `capacity` tokens.
    pub fn session<'a, E: Executor>(
        &'a self,
        executor: &'a E,
        program: &'a E::Program,
        capacity: usize,
    ) -> Result<Session<'a, E>> {
        usage(capacity > 0, "cache capacity must be non-zero")?;
        self.check_capacity(capacity as u64)?;
        let plan = Plan {
            calls: vec![self.init(capacity as u64)],
            keep: self.states.clone(),
            ..Plan::default()
        };
        let mut state = E::State::default();
        executor.run(program, &plan, &mut state, None, &mut |_, _| true)?;
        Ok(Session {
            text: self,
            executor,
            program,
            state: Some(state),
            position: 0,
            capacity,
            rope_position: None,
        })
    }

    /// An independent copy of `checkpoint`'s state; the checkpoint stays reusable.
    pub fn resume<'a, E: Executor>(
        &'a self,
        executor: &'a E,
        program: &'a E::Program,
        checkpoint: &Checkpoint<E>,
    ) -> Result<Session<'a, E>> {
        let calls = self
            .states
            .iter()
            .map(|slot| {
                let bytes = executor
                    .byte_len(&checkpoint.state, slot)
                    .with_context(|| format!("checkpoint has no state buffer {slot}"))?;
                ensure!(
                    bytes.is_multiple_of(2),
                    "session buffer has an odd byte length"
                );
                let (entry, size) = if bytes.is_multiple_of(8) {
                    ("qwen3.copy-buffer", 8)
                } else {
                    ("qwen3.copy-buffer-16", 2)
                };
                Ok(Call {
                    entry: entry.into(),
                    args: vec![Arg::Slot(slot.clone()), Arg::U64(bytes / size)],
                    bind: vec![Some(slot.clone())],
                })
            })
            .collect::<anyhow::Result<_>>()?;
        let plan = Plan {
            calls,
            keep: self.states.clone(),
            ..Plan::default()
        };
        let mut state = E::State::default();
        executor.run(
            program,
            &plan,
            &mut state,
            Some(&checkpoint.state),
            &mut |_, _| true,
        )?;
        Ok(Session {
            text: self,
            executor,
            program,
            state: Some(state),
            position: checkpoint.position,
            capacity: checkpoint.capacity,
            rope_position: None,
        })
    }

    fn init(&self, capacity: u64) -> Call {
        Call {
            entry: INIT.into(),
            args: vec![Arg::U64(capacity)],
            bind: self.states.iter().cloned().map(Some).collect(),
        }
    }
    fn slots(&self) -> impl Iterator<Item = Arg> {
        self.states.iter().cloned().map(Arg::Slot)
    }
    fn tensors(&self) -> impl Iterator<Item = Arg> {
        self.weights.iter().cloned()
    }
    fn append_args(&self, tokens: Arg, capacity: u64, start: u64) -> Vec<Arg> {
        let mut args = vec![tokens];
        args.extend(self.slots());
        args.extend([Arg::U64(capacity), Arg::U64(start)]);
        args.extend(self.tensors());
        args
    }
    /// Keep the state; bind logits and the next token where asked.
    fn binds(&self, logits: Option<&str>, next: Option<&str>) -> Vec<Option<String>> {
        self.states
            .iter()
            .cloned()
            .map(Some)
            .chain([logits.map(str::to_owned), next.map(str::to_owned)])
            .collect()
    }
    fn logits_bytes(&self) -> u64 {
        self.config.vocabulary_size as u64 * 2
    }
    fn check_tokens<'t>(&self, tokens: impl IntoIterator<Item = &'t u64>) -> Result<()> {
        match tokens
            .into_iter()
            .find(|&&t| t >= self.config.vocabulary_size as u64)
        {
            Some(&token) => Err(Error::UnknownToken(token)),
            None => Ok(()),
        }
    }
    fn check_capacity(&self, capacity: u64) -> Result<()> {
        let max = self.config.max_position_embeddings;
        if capacity > max as u64 {
            return Err(Error::Context { len: capacity, max });
        }
        Ok(())
    }
}

const PROMPT: &str = "prompt";

/// Refuse the models that need a per-step gather this module does not plan yet.
fn supported(config: &ModelConfig) -> Result<()> {
    if config.qwen4.is_some() {
        return Err(Error::Unsupported("Qwen4"));
    }
    Ok(())
}

/// FP8 and NVFP4 prefill read operands that setup makes from safetensors.
fn gguf_prefill(options: InferenceOptions) -> Result<()> {
    usage(
        options.prefill_dtype == PrefillDtype::Bf16,
        "FP8 and NVFP4 prefill require a safetensors checkpoint",
    )
}

/// The model's own checks of `config` and `options`.
fn validate(config: &ModelConfig, options: InferenceOptions) -> anyhow::Result<()> {
    if config.architecture == ModelArchitecture::Lfm3 {
        crate::lfm3::validate(config, options)
    } else {
        crate::qwen::validate(config, options)
    }
}

fn usage(ok: bool, message: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::Usage(message))
    }
}

/// The output slot of decision prompt `i`.
pub fn decision_logits(i: usize) -> String {
    format!("{LOGITS}-{i:02}")
}

fn tokens(name: &str, ids: &[u64]) -> Buffer {
    Buffer {
        name: name.into(),
        data: Data::U64(ids.to_vec()),
    }
}

/// The number of state buffers `qwen3.init` returns.
fn state_count(source: &str) -> anyhow::Result<usize> {
    // Model sources define their entries as extensions of the core `program` theory.
    let raw = metacat::theory::RawTheorySet::from_text(source)?;
    let (program, init) = ("program".parse()?, INIT.parse()?);
    let init = raw
        .extensions
        .iter()
        .filter(|extension| extension.theory == program)
        .find_map(|extension| extension.arrows.get(&init))
        .context("model has no qwen3.init entry")?;
    let hexpr::Hexpr::Tensor(outputs) = &init.type_maps.1 else {
        anyhow::bail!("model init must declare a tuple of state outputs");
    };
    ensure!(!outputs.is_empty(), "model init declares no session state");
    Ok(outputs.len())
}

/// Frozen session state. It can only be resumed by the program that made it.
pub struct Checkpoint<E: Executor> {
    state: E::State,
    position: usize,
    capacity: usize,
    byte_len: u64,
}
impl<E: Executor> Checkpoint<E> {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

/// Model state for one sequence, kept in the executor between plans.
pub struct Session<'a, E: Executor> {
    text: &'a Text,
    executor: &'a E,
    program: &'a E::Program,
    /// `None` after a failed plan, whose moves may have consumed it.
    state: Option<E::State>,
    position: usize,
    capacity: usize,
    /// The next MRoPE position after a Qwen3.5 image prompt, where it is
    /// not the cache position; later tokens then go through `qwen3.multimodal`.
    rope_position: Option<u64>,
}

impl<E: Executor> Session<'_, E> {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Freeze this session without copying it.
    pub fn into_checkpoint(mut self) -> Result<Checkpoint<E>> {
        usage(
            !self.text.is_decision(),
            "decision models cannot cache prompt prefixes",
        )?;
        usage(
            self.rope_position.is_none(),
            "image sessions cannot be checkpointed",
        )?;
        let state = self.take()?;
        let byte_len = self
            .text
            .states
            .iter()
            .filter_map(|slot| self.executor.byte_len(&state, slot))
            .sum();
        Ok(Checkpoint {
            state,
            position: self.position,
            capacity: self.capacity,
            byte_len,
        })
    }

    /// Append a nonempty batch at the current position and return the next token.
    pub fn append_next_token(&mut self, tokens: &[u64]) -> Result<u64> {
        if self.text.is_decision() {
            return Err(Error::NotGenerative);
        }
        let bytes = self.append(tokens, NEXT)?;
        let next = u64::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| Error::InvalidOutput("next token"))?,
        );
        self.text.check_tokens([&next])?;
        Ok(next)
    }

    /// Append a nonempty batch and read its final-position logits.
    pub fn append_logits(&mut self, tokens: &[u64]) -> Result<Vec<f32>> {
        let bytes = self.append(tokens, LOGITS)?;
        self.text.logits(&bytes)
    }

    pub fn prefill_logits(&mut self, tokens: &[u64]) -> Result<Vec<f32>> {
        usage(self.position == 0, "a session can only be prefilled once")?;
        self.append_logits(tokens)
    }
    pub fn decode_logits(&mut self, token: u64) -> Result<Vec<f32>> {
        usage(self.position > 0, "decode requires a completed prefill")?;
        self.append_logits(&[token])
    }
    pub fn prefill_next_token(&mut self, tokens: &[u64]) -> Result<u64> {
        usage(self.position == 0, "a session can only be prefilled once")?;
        self.append_next_token(tokens)
    }
    pub fn decode_next_token(&mut self, token: u64) -> Result<u64> {
        usage(self.position > 0, "decode requires a completed prefill")?;
        self.append_next_token(&[token])
    }

    /// Append `token`, then each token the model returns, emitting each
    /// returned token until `emit` declines one or `max_new` are returned.
    /// It is one plan, so the program's arguments are resolved once rather
    /// than for every token.
    pub fn generate(
        &mut self,
        token: u64,
        max_new: u64,
        emit: &mut dyn FnMut(u64) -> bool,
    ) -> Result<()> {
        let text = self.text;
        if text.is_decision() {
            return Err(Error::NotGenerative);
        }
        usage(self.position > 0, "decode requires a completed prefill")?;
        usage(
            self.rope_position.is_none(),
            "image sessions decode one token at a time",
        )?;
        usage(
            (self.position as u64).saturating_add(max_new) <= self.capacity as u64,
            "token range exceeds cache capacity",
        )?;
        text.check_tokens([&token])?;
        let mut args = vec![StepArg::FirstThen {
            first: Arg::Input(PROMPT.into()),
            then: Arg::Slot(NEXT.into()),
        }];
        args.extend(text.slots().map(StepArg::Arg));
        args.extend(
            [
                Arg::U64(self.capacity as u64),
                Arg::Counter(self.position as u64),
            ]
            .map(StepArg::Arg),
        );
        args.extend(text.tensors().map(StepArg::Arg));
        let plan = Plan {
            inputs: vec![self::tokens(PROMPT, &[token])],
            step: Some(Step {
                entry: APPEND.into(),
                args,
                bind: text.binds(None, Some(NEXT)),
                stop: None,
                chunks: vec![Chunk::tokens(NEXT)],
                max_steps: max_new,
            }),
            keep: text.states.clone(),
            ..Plan::default()
        };
        // Each emitted token is one appended token, even the one declined.
        let (mut appended, mut failed) = (0, None);
        let mut state = self.take()?;
        let run = self
            .executor
            .run(self.program, &plan, &mut state, None, &mut |_, bytes| {
                appended += 1;
                let next = Chunk::read_u64(bytes)
                    .and_then(|next| text.check_tokens([&next]).map(|()| next));
                match next {
                    Ok(next) => emit(next),
                    Err(error) => {
                        failed = Some(error);
                        false
                    }
                }
            });
        run?;
        self.state = Some(state);
        self.position += appended;
        match failed {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn take(&mut self) -> Result<E::State> {
        Ok(self
            .state
            .take()
            .context("session state unavailable after failed execution")?)
    }

    /// Run `qwen3` over `tokens` and return the bytes of `output`.
    fn append(&mut self, tokens: &[u64], output: &'static str) -> Result<Vec<u8>> {
        let text = self.text;
        usage(
            !text.is_decision() || self.position == 0,
            "decision models require a fresh complete prompt",
        )?;
        usage(
            !tokens.is_empty()
                && self
                    .position
                    .checked_add(tokens.len())
                    .is_some_and(|n| n <= self.capacity),
            "token range exceeds cache capacity",
        )?;
        text.check_tokens(tokens)?;
        if let Some(rope) = self.rope_position {
            // Each token rotates by its own position, past the image rows.
            let positions: Vec<_> = (rope..).map(|p| [p; 3]).take(tokens.len()).collect();
            let rows = vec![Row::Token; tokens.len()];
            let plan = text.row_plan(
                tokens,
                &positions,
                &rows,
                self.capacity,
                self.position,
                1,
                output,
            );
            let bytes = self.run_text(&plan, output)?;
            self.position += tokens.len();
            self.rope_position = Some(rope + tokens.len() as u64);
            return Ok(bytes);
        }
        let plan = Plan {
            inputs: vec![self::tokens(PROMPT, tokens)],
            calls: vec![Call {
                entry: APPEND.into(),
                args: text.append_args(
                    Arg::Input(PROMPT.into()),
                    self.capacity as u64,
                    self.position as u64,
                ),
                bind: text.binds(Some(LOGITS), Some(NEXT)),
            }],
            step: None,
            outputs: vec![Output {
                slot: output.into(),
                max_bytes: text.logits_bytes().max(8),
            }],
            keep: text.states.clone(),
        };
        let mut state = self.take()?;
        let mut outputs =
            self.executor
                .run(self.program, &plan, &mut state, None, &mut |_, _| true)?;
        self.state = Some(state);
        self.position += tokens.len();
        outputs
            .pop()
            .map(|(_, bytes)| bytes)
            .ok_or(Error::InvalidOutput(output))
    }

    /// Run `plan` of another program, such as a vision encoder, in this
    /// session's state; the slots it keeps are there for later plans.
    pub fn run_plan(&mut self, program: &E::Program, plan: &Plan) -> Result<()> {
        let mut state = self.take()?;
        self.executor
            .run(program, plan, &mut state, None, &mut |_, _| true)?;
        self.state = Some(state);
        Ok(())
    }

    /// Prefill `prompt`, whose images are kept slots of this session's
    /// state, and return the next token.
    pub fn prefill_image_prompt(&mut self, prompt: &ImagePrompt) -> Result<u64> {
        if self.text.is_decision() {
            return Err(Error::NotGenerative);
        }
        let bytes = self.prefill_images(prompt, NEXT)?;
        let next = u64::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| Error::InvalidOutput("next token"))?,
        );
        self.text.check_tokens([&next])?;
        Ok(next)
    }

    /// Prefill `prompt` and read its final-position logits.
    pub fn prefill_image_logits(&mut self, prompt: &ImagePrompt) -> Result<Vec<f32>> {
        let bytes = self.prefill_images(prompt, LOGITS)?;
        self.text.logits(&bytes)
    }

    fn prefill_images(&mut self, prompt: &ImagePrompt, output: &'static str) -> Result<Vec<u8>> {
        let text = self.text;
        usage(
            text.images,
            "load the model for images to prefill image prompts",
        )?;
        usage(self.position == 0, "a session can only be prefilled once")?;
        let len = prompt.tokens.len();
        usage(
            len > 0 && len <= self.capacity && prompt.positions.len() == len,
            "image prompt exceeds capacity or has invalid positions",
        )?;
        text.check_tokens(&prompt.tokens)?;
        let lfm3 = text.config.architecture == ModelArchitecture::Lfm3;
        usage(
            prompt.images.len() == prompt.spans.len()
                && prompt
                    .images
                    .iter()
                    .zip(&prompt.spans)
                    .all(|(image, span)| {
                        span.len == image.token_count() && (image.kind == VisionKind::Lfm3) == lfm3
                    }),
            "image prompt does not match its images or this model",
        )?;
        let plan = if lfm3 {
            text.lfm3_image_plan(prompt, self.capacity, output)
        } else {
            let mut rows = vec![Row::Token; len];
            for (image, span) in prompt.images.iter().zip(&prompt.spans) {
                for row in 0..span.len {
                    rows[span.start + row] = Row::Image(&image.slot, row);
                }
            }
            let sequence = len as u64;
            text.row_plan(
                &prompt.tokens,
                &prompt.positions,
                &rows,
                self.capacity,
                0,
                sequence,
                output,
            )
        };
        let bytes = self.run_text(&plan, output)?;
        self.position = len;
        if !lfm3 && prompt.next_rope_position != len as u64 {
            self.rope_position = Some(prompt.next_rope_position);
        }
        Ok(bytes)
    }

    /// Run the text plan `plan` and return the bytes of `output`.
    fn run_text(&mut self, plan: &Plan, output: &'static str) -> Result<Vec<u8>> {
        let mut state = self.take()?;
        let mut outputs =
            self.executor
                .run(self.program, plan, &mut state, None, &mut |_, _| true)?;
        self.state = Some(state);
        outputs
            .pop()
            .map(|(_, bytes)| bytes)
            .ok_or(Error::InvalidOutput(output))
    }
}

/// Where one token's input row comes from.
#[derive(Clone, Copy)]
enum Row<'a> {
    Token,
    /// This row of the image in a slot.
    Image(&'a str, usize),
}

const MULTIMODAL: &str = "qwen3.multimodal";
const HIDDEN: &str = "hidden";

impl Text {
    /// One `qwen3.multimodal` call per token at its MRoPE position, as
    /// Qwen3.5 rotates each by its own; the last binds `output`.
    #[allow(clippy::too_many_arguments)]
    fn row_plan(
        &self,
        tokens: &[u64],
        positions: &[[u64; 3]],
        rows: &[Row<'_>],
        capacity: usize,
        start: usize,
        sequence: u64,
        output: &'static str,
    ) -> Plan {
        let mut plan = Plan {
            outputs: vec![Output {
                slot: output.into(),
                max_bytes: self.logits_bytes().max(8),
            }],
            keep: self.states.clone(),
            ..Plan::default()
        };
        for (t, ((&token, position), row)) in tokens.iter().zip(positions).zip(rows).enumerate() {
            let hidden = match *row {
                Row::Image(slot, row) => Call {
                    entry: "qwen3.mm-image-row".into(),
                    args: vec![Arg::Slot(slot.into()), Arg::U64(row as u64)],
                    bind: vec![Some(HIDDEN.into())],
                },
                Row::Token => {
                    let name = format!("token-{t}");
                    plan.inputs.push(self::tokens(&name, &[token]));
                    Call {
                        entry: "qwen3.embedding".into(),
                        args: vec![Arg::Input(name), self.weights[0].clone()],
                        bind: vec![Some(HIDDEN.into())],
                    }
                }
            };
            let name = format!("position-{t}");
            plan.inputs.push(self::tokens(&name, position));
            let last = t + 1 == tokens.len();
            plan.calls.push(hidden);
            plan.calls.push(self.multimodal(
                Arg::Input(name),
                capacity as u64,
                (start + t) as u64,
                sequence,
                last.then_some(output),
            ));
        }
        plan
    }

    /// LFM3 reads the whole prompt in one call: token rows with each
    /// image's rows written over its span.
    fn lfm3_image_plan(&self, prompt: &ImagePrompt, capacity: usize, output: &'static str) -> Plan {
        let mut calls = vec![Call {
            entry: "qwen3.embedding".into(),
            args: vec![Arg::Input(PROMPT.into()), self.weights[0].clone()],
            bind: vec![Some(HIDDEN.into())],
        }];
        for (image, span) in prompt.images.iter().zip(&prompt.spans) {
            calls.push(Call {
                entry: "qwen3.mm-insert-image".into(),
                args: vec![
                    Arg::Slot(HIDDEN.into()),
                    Arg::Slot(image.slot.clone()),
                    Arg::U64(span.start as u64),
                    Arg::U64(self.config.hidden_size as u64),
                ],
                bind: vec![Some(HIDDEN.into())],
            });
        }
        // LFM3 rotates by cache position, so the positions are unused.
        calls.push(self.multimodal(
            Arg::Input(POSITIONS.into()),
            capacity as u64,
            0,
            prompt.tokens.len() as u64,
            Some(output),
        ));
        Plan {
            inputs: vec![tokens(PROMPT, &prompt.tokens), tokens(POSITIONS, &[0; 3])],
            calls,
            outputs: vec![Output {
                slot: output.into(),
                max_bytes: self.logits_bytes().max(8),
            }],
            keep: self.states.clone(),
            ..Plan::default()
        }
    }

    /// `qwen3.multimodal` over the `hidden` slot, binding `output` if asked.
    fn multimodal(
        &self,
        positions: Arg,
        capacity: u64,
        start: u64,
        sequence: u64,
        output: Option<&str>,
    ) -> Call {
        let mut args = vec![Arg::Slot(HIDDEN.into()), positions];
        args.extend(self.slots());
        args.extend([Arg::U64(capacity), Arg::U64(start), Arg::U64(sequence)]);
        args.extend(self.tensors());
        Call {
            entry: MULTIMODAL.into(),
            args,
            bind: self.binds(
                output.filter(|&o| o == LOGITS),
                output.filter(|&o| o == NEXT),
            ),
        }
    }
}

const POSITIONS: &str = "positions";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::{Image, ImageSpan};
    use std::{cell::RefCell, collections::BTreeMap};

    /// Records plans. State slots are 16-byte buffers; `next` is token 7,
    /// which a step emits each time, and `logits` are all 1.0.
    struct Fake {
        plans: RefCell<Vec<(Plan, bool)>>,
        vocab: usize,
    }
    impl Executor for Fake {
        type Program = ();
        type State = BTreeMap<String, u64>;
        fn load(&self, _: &Program) -> Result<()> {
            Ok(())
        }
        fn run(
            &self,
            _: &(),
            plan: &Plan,
            state: &mut Self::State,
            shared: Option<&Self::State>,
            emit: &mut dyn FnMut(&Chunk, &[u8]) -> bool,
        ) -> Result<Vec<(String, Vec<u8>)>> {
            self.plans
                .borrow_mut()
                .push((plan.clone(), shared.is_some()));
            if let Some(step) = &plan.step {
                for _ in 0..step.max_steps {
                    if !emit(&step.chunks[0], &7_u64.to_le_bytes()) {
                        break;
                    }
                }
            }
            for name in plan.calls.iter().flat_map(|c| &c.bind).flatten() {
                state.insert(name.clone(), 16);
            }
            state.retain(|name, _| plan.keep.contains(name));
            Ok(plan
                .outputs
                .iter()
                .map(|o| {
                    let bytes = match o.slot.as_str() {
                        NEXT => 7_u64.to_le_bytes().to_vec(),
                        _ => [0x80, 0x3f].repeat(self.vocab),
                    };
                    (o.slot.clone(), bytes)
                })
                .collect())
        }
        fn byte_len(&self, state: &Self::State, slot: &str) -> Option<u64> {
            state.get(slot).copied()
        }
    }

    /// The GGUF a config's specs describe, one dtype per tensor name.
    struct Stored(BTreeMap<String, Dtype>);
    impl Tensors for Stored {
        fn tensor(&self, file: &str, name: &str, _: &[usize]) -> anyhow::Result<Dtype> {
            assert_eq!(file, "model.gguf");
            self.0.get(name).copied().context("missing tensor")
        }
        fn stored(&self, _: &str, _: &str) -> anyhow::Result<crate::harness::Stored> {
            anyhow::bail!("only shapes are known")
        }
    }

    fn config() -> ModelConfig {
        let mut config = ModelConfig::qwen3_0_6b();
        config.vocabulary_size = 16;
        config.eos_token_id = Some(3);
        config
    }
    fn stored(config: &ModelConfig) -> anyhow::Result<Stored> {
        Ok(Stored(
            weight_specs(config)?
                .into_iter()
                .map(|spec| {
                    let dtype = match spec.dtype {
                        WeightDtype::F32 => Dtype::F32,
                        _ => Dtype::BF16,
                    };
                    (spec.gguf_name, dtype)
                })
                .collect(),
        ))
    }
    fn text() -> Result<Text> {
        let config = config();
        let stored = stored(&config)?;
        Text::open(config, "model.gguf", &stored, InferenceOptions::default())
    }

    #[test]
    fn open_checks_stored_types() -> anyhow::Result<()> {
        let text = text()?;
        let weights: Vec<_> = text.weights().collect();
        assert_eq!(weights.len(), text.weights.len());
        assert!(weights.iter().all(|t| t.file == "model.gguf"));
        assert_eq!(weights[0].name, weight_specs(&config())?[0].gguf_name);
        let mut stored = stored(&config())?;
        *stored.0.values_mut().next().unwrap() = Dtype::F16;
        let options = InferenceOptions::default();
        assert!(Text::open(config(), "model.gguf", &stored, options).is_err());
        Ok(())
    }

    #[test]
    fn session_plans_append_at_the_position_and_resume_by_copying() -> anyhow::Result<()> {
        let text = text()?;
        assert_eq!(text.states.len(), 2, "fused Qwen3 init returns two buffers");
        let fake = Fake {
            plans: RefCell::default(),
            vocab: 16,
        };
        let mut session = text.session(&fake, &(), 8)?;
        assert_eq!(session.prefill_next_token(&[1, 2, 3])?, 7);
        assert_eq!(session.decode_logits(7)?, vec![1.0; 16]);
        assert!(matches!(
            session.prefill_next_token(&[1]),
            Err(Error::Usage("a session can only be prefilled once"))
        ));
        assert!(matches!(
            session.append_next_token(&[16]),
            Err(Error::UnknownToken(16))
        ));
        assert!(matches!(
            session.append_next_token(&[1; 5]),
            Err(Error::Usage("token range exceeds cache capacity"))
        ));
        let checkpoint = session.into_checkpoint()?;
        assert_eq!(
            (checkpoint.position(), checkpoint.byte_len()),
            (4, 16 * text.states.len() as u64)
        );
        let resumed = text.resume(&fake, &(), &checkpoint)?;
        assert_eq!((resumed.position(), resumed.capacity()), (4, 8));

        let plans = fake.plans.borrow();
        let [init, prefill, decode, copy] = plans.as_slice() else {
            panic!("expected four plans, got {}", plans.len())
        };
        assert_eq!(init.0.calls, [text.init(8)]);
        assert_eq!(init.0.keep, text.states);
        assert_eq!(prefill.0.inputs, [tokens(PROMPT, &[1, 2, 3])]);
        let [append] = prefill.0.calls.as_slice() else {
            panic!("expected one call")
        };
        assert_eq!(append.entry, APPEND);
        assert_eq!(
            append.args,
            text.append_args(Arg::Input(PROMPT.into()), 8, 0)
        );
        assert_eq!(prefill.0.outputs[0].slot, NEXT);
        assert_eq!(decode.0.calls[0].args[text.states.len() + 2], Arg::U64(3));
        assert_eq!(decode.0.outputs[0].slot, LOGITS);
        assert!(copy.1, "resume reads the checkpoint as shared state");
        assert!(copy.0.calls.iter().zip(&text.states).all(|(call, slot)| {
            call.entry == "qwen3.copy-buffer"
                && call.args == [Arg::Slot(slot.clone()), Arg::U64(2)]
                && call.bind == [Some(slot.clone())]
        }));
        Ok(())
    }

    #[test]
    fn sessions_decode_in_one_plan() -> anyhow::Result<()> {
        let text = text()?;
        let fake = Fake {
            plans: RefCell::default(),
            vocab: 16,
        };
        let mut session = text.session(&fake, &(), 8)?;
        assert!(matches!(
            session.generate(1, 2, &mut |_| true),
            Err(Error::Usage("decode requires a completed prefill"))
        ));
        session.prefill_next_token(&[1, 2])?;
        let mut emitted = Vec::new();
        session.generate(7, 4, &mut |token| {
            emitted.push(token);
            emitted.len() < 3
        })?;
        // Three tokens came back; the first two of them were appended after 7.
        assert_eq!((emitted, session.position()), (vec![7; 3], 5));
        assert!(matches!(
            session.generate(7, 4, &mut |_| true),
            Err(Error::Usage("token range exceeds cache capacity"))
        ));
        let plans = fake.plans.borrow();
        let step = plans[2].0.step.as_ref().context("decode is a step")?;
        assert_eq!((step.max_steps, &step.stop), (4, &None));
        assert_eq!(
            step.args[text.states.len() + 2],
            StepArg::Arg(Arg::Counter(2))
        );
        assert_eq!(plans[2].0.keep, text.states);
        Ok(())
    }

    /// `config` loaded for image prompts, its tensors as its specs store them.
    fn image_text(mut config: ModelConfig) -> anyhow::Result<Text> {
        config.vocabulary_size = 16;
        let stored = stored(&config)?;
        let options = InferenceOptions::default();
        let text = Text::build(config, "model.gguf", &stored, options)?;
        Text::with_weights(text.config, text.weights, Default::default(), options, true)
    }

    /// Check every call of `plans` against its entry's declared arity.
    fn check_arity(source: &str, plans: &[(Plan, bool)]) -> anyhow::Result<()> {
        let raw = metacat::theory::RawTheorySet::from_text(source)?;
        let program = "program".parse()?;
        let width = |types: &hexpr::Hexpr| match types {
            hexpr::Hexpr::Tensor(items) => items.len(),
            _ => 1,
        };
        for call in plans.iter().flat_map(|(plan, _)| &plan.calls) {
            let name = call.entry.parse()?;
            let entry = raw
                .extensions
                .iter()
                .filter(|extension| extension.theory == program)
                .find_map(|extension| extension.arrows.get(&name))
                .with_context(|| format!("no entry {}", call.entry))?;
            let (inputs, outputs) = &entry.type_maps;
            ensure!(
                (width(inputs), width(outputs)) == (call.args.len(), call.bind.len()),
                "{} takes {} and returns {}, called with {} and binding {}",
                call.entry,
                width(inputs),
                width(outputs),
                call.args.len(),
                call.bind.len()
            );
        }
        Ok(())
    }

    /// A small LFM3: a convolution, a full and a sliding attention layer.
    fn lfm3() -> anyhow::Result<ModelConfig> {
        let root = serde_json::json!({
            "model_type": "lfm3", "vocab_size": 1024, "hidden_size": 256,
            "intermediate_size": 512, "num_hidden_layers": 3,
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128,
            "norm_eps": 1e-5, "use_sandwich_norm": true, "tie_word_embeddings": true,
            "conv_L_cache": 7, "conv_bias": false, "sliding_window": 64,
            "max_position_embeddings": 4096, "eos_token_id": 7,
            "layer_types": ["conv", "full_attention", "sliding_attention"],
            "rope_parameters": {
                "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_theta": 10000.0}
            }
        });
        crate::lfm3_checkpoint::parse_config(&root, "test")
    }

    #[test]
    fn image_sources_compile_for_both_dialects() -> anyhow::Result<()> {
        use catena_lang::runtime::GpuDialect;
        for config in [ModelConfig::qwen35_0_8b(), lfm3()?] {
            let text = image_text(config)?;
            for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
                crate::catena::compile_sources(
                    crate::catena::runtime_sources(&text.program.source),
                    dialect,
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn qwen35_image_prompts_read_rows_at_their_positions() -> anyhow::Result<()> {
        let text = image_text(ModelConfig::qwen35_0_8b())?;
        let fake = Fake {
            plans: RefCell::default(),
            vocab: 16,
        };
        let image = Image {
            slot: "image-0".into(),
            grid: [1, 4, 4],
            kind: VisionKind::Qwen35,
        };
        // The image's 2x2 rows sit at one temporal position, then text
        // continues past their widest extent.
        let next_rope_position = 5;
        let prompt = ImagePrompt {
            tokens: vec![1, 2, 2, 2, 2, 3, 4],
            positions: vec![
                [0; 3],
                [1, 1, 1],
                [1, 1, 2],
                [1, 2, 1],
                [1, 2, 2],
                [3; 3],
                [4; 3],
            ],
            spans: vec![ImageSpan { start: 1, len: 4 }],
            images: vec![image],
            next_rope_position,
        };
        let mut session = text.session(&fake, &(), 8)?;
        assert_eq!(session.prefill_image_prompt(&prompt)?, 7);
        assert_eq!(session.decode_next_token(7)?, 7);
        assert!(matches!(
            session.into_checkpoint(),
            Err(Error::Usage("image sessions cannot be checkpointed"))
        ));

        let plans = fake.plans.borrow();
        check_arity(&text.program.source, &plans[1..])?;
        let [_, prefill, decode] = plans.as_slice() else {
            panic!("expected three plans, got {}", plans.len())
        };
        let entries: Vec<_> = prefill.0.calls.iter().map(|c| c.entry.as_str()).collect();
        assert_eq!(
            entries[2..10].iter().step_by(2).collect::<Vec<_>>(),
            [&"qwen3.mm-image-row"; 4]
        );
        assert_eq!(prefill.0.calls[4].args[1], Arg::U64(1));
        let last = prefill.0.calls.last().unwrap();
        assert_eq!(last.args[1], Arg::Input("position-6".into()));
        assert_eq!(
            prefill.0.inputs.last().unwrap(),
            &tokens("position-6", &prompt.positions[6])
        );
        assert_eq!(last.bind.last().unwrap().as_deref(), Some(NEXT));
        // Decode rotates past the image rows, which are fewer than its tokens.
        assert_eq!(
            decode.0.inputs[1],
            tokens("position-0", &[next_rope_position; 3])
        );
        assert!(next_rope_position < 7);
        Ok(())
    }

    #[test]
    fn lfm3_image_prompts_overwrite_embeddings_in_one_call() -> anyhow::Result<()> {
        let text = image_text(lfm3()?)?;
        let fake = Fake {
            plans: RefCell::default(),
            vocab: 16,
        };
        let image = Image {
            slot: "image-0".into(),
            grid: [1, 4, 4],
            kind: VisionKind::Lfm3,
        };
        let prompt = ImagePrompt {
            tokens: vec![1, 2, 2, 2, 2, 3],
            positions: vec![[0; 3]; 6],
            spans: vec![ImageSpan { start: 1, len: 4 }],
            images: vec![image.clone()],
            next_rope_position: 6,
        };
        let mut session = text.session(&fake, &(), 8)?;
        let qwen = ImagePrompt {
            images: vec![Image {
                kind: VisionKind::Qwen35,
                ..image
            }],
            ..prompt
        };
        assert!(matches!(
            session.prefill_image_logits(&qwen),
            Err(Error::Usage(
                "image prompt does not match its images or this model"
            ))
        ));
        let prompt = ImagePrompt {
            images: vec![Image {
                kind: VisionKind::Lfm3,
                ..qwen.images[0].clone()
            }],
            ..qwen
        };
        assert_eq!(session.prefill_image_logits(&prompt)?, vec![1.0; 16]);
        // LFM3 rotates by cache position, so decode needs no image positions.
        assert_eq!(session.decode_next_token(7)?, 7);

        let plans = fake.plans.borrow();
        check_arity(&text.program.source, &plans[1..])?;
        let entries: Vec<_> = plans[1].0.calls.iter().map(|c| c.entry.as_str()).collect();
        assert_eq!(
            entries,
            ["qwen3.embedding", "qwen3.mm-insert-image", MULTIMODAL]
        );
        assert_eq!(plans[1].0.calls[1].args[2], Arg::U64(1));
        assert_eq!(plans[2].0.calls[0].entry, APPEND);
        Ok(())
    }

    #[test]
    fn text_loaded_without_images_refuses_image_prompts() -> anyhow::Result<()> {
        let text = text()?;
        let fake = Fake {
            plans: RefCell::default(),
            vocab: 16,
        };
        let prompt = ImagePrompt {
            tokens: vec![1],
            positions: vec![[0; 3]],
            spans: vec![],
            images: vec![],
            next_rope_position: 1,
        };
        assert!(matches!(
            text.session(&fake, &(), 8)?.prefill_image_prompt(&prompt),
            Err(Error::Usage(
                "load the model for images to prefill image prompts"
            ))
        ));
        Ok(())
    }

    #[test]
    fn generation_feeds_back_tokens_and_decisions_need_d1() -> anyhow::Result<()> {
        let text = text()?;
        let plan = text.generate(&[1, 2], 4, &[9, 5])?;
        assert_eq!(plan.calls, [text.init(6)]);
        let step = plan.step.as_ref().unwrap();
        assert_eq!(
            (step.chunks.as_slice(), step.max_steps),
            (&[Chunk::tokens(NEXT)][..], 4)
        );
        assert_eq!(
            step.stop,
            Some(Stop {
                slot: NEXT.into(),
                any_of: vec![3, 5, 9]
            })
        );
        assert_eq!(
            step.args[0],
            StepArg::FirstThen {
                first: Arg::Input(PROMPT.into()),
                then: Arg::Slot(NEXT.into()),
            }
        );
        assert_eq!(
            step.args[text.states.len() + 2],
            StepArg::FirstThen {
                first: Arg::U64(0),
                then: Arg::Counter(1),
            }
        );
        assert!(matches!(
            text.generate(&[1], 40_960, &[]),
            Err(Error::Context { .. })
        ));
        assert!(matches!(text.decide(&[vec![1]]), Err(Error::NotDecision)));
        assert!(matches!(text.logits(&[0; 4]), Err(Error::InvalidOutput(_))));
        assert!(matches!(
            text.logits(&[0xc0, 0x7f].repeat(16)),
            Err(Error::NonfiniteLogits)
        ));
        Ok(())
    }
}
