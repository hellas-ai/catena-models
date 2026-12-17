//! Qwen3, Qwen3.5 and LFM3 text models stored as plain GGUF tensors, and
//! Qwen3 and Qwen3.5 models stored as Hugging Face safetensors.
//!
//! The program's `qwen3.init` allocates a session's state and `qwen3` appends
//! tokens to it, returning BF16 logits and the greedy next token. A session
//! keeps that state in its executor between plans. A decision model (LFM3 d1)
//! only prefills whole prompts and reads their logits.
use crate::{
    catena::{InferenceOptions, PrefillDtype, generated_model_source_for_options},
    checkpoint::tensor_paths,
    harness::{
        Arg, Buffer, Call, Chunk, Data, Error, Executor, Output, Plan, Program, Result, Step,
        StepArg, Stop, Tensor, Tensors,
    },
    spec::{ModelArchitecture, ModelConfig, WeightDtype, weight_specs},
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
        supported(&config, options)?;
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
        Self::with_weights(config, weights, Default::default(), options)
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
        supported(&config, options)?;
        gguf_prefill(options)?;
        Ok(Self::build_gguf(path, config, full, options)?)
    }
    fn build_gguf(
        path: &Path,
        config: ModelConfig,
        full: Option<&ModelConfig>,
        options: InferenceOptions,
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
        Self::with_weights(config, weights, Default::default(), options)
    }

    /// Open the Qwen3 or Qwen3.5 model `config` describes, stored as the
    /// Hugging Face safetensors `checkpoint`, whose files `tensors` describes.
    pub fn open_safetensors(
        config: ModelConfig,
        checkpoint: &Safetensors,
        tensors: &impl Tensors,
        options: InferenceOptions,
    ) -> Result<Self> {
        supported(&config, options)?;
        validate(&config, options)?;
        let fp8_prefill = options.prefill_dtype == PrefillDtype::Fp8;
        let setup = hf::setup(&config, checkpoint, tensors, fp8_prefill)?;
        Ok(Self::with_weights(
            config,
            setup.weights,
            (setup.source, setup.calls),
            options,
        )?)
    }

    /// `weights` are the arguments of `weight_specs(&config)`, in order;
    /// `setup` holds the entries and calls that make the slots among them.
    fn with_weights(
        config: ModelConfig,
        weights: Vec<Arg>,
        (entries, setup): (String, Vec<Call>),
        options: InferenceOptions,
    ) -> anyhow::Result<Self> {
        let mut source = generated_model_source_for_options(&config, options)?;
        source.push_str(&entries);
        let states = (0..state_count(&source)?)
            .map(|i| format!("s{i}"))
            .collect();
        Ok(Self {
            config,
            program: Program { source, setup },
            weights,
            states,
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

/// Refuse the models and options that need a weight transform or a
/// per-step gather this module does not plan yet.
fn supported(config: &ModelConfig, options: InferenceOptions) -> Result<()> {
    if config.qwen4.is_some() {
        return Err(Error::Unsupported("Qwen4"));
    }
    match options.prefill_dtype {
        PrefillDtype::Bf16 | PrefillDtype::Fp8 => Ok(()),
        PrefillDtype::Nvfp4 => Err(Error::Unsupported("NVFP4 prefill")),
    }
}

/// FP8 prefill reads FP8 operands that setup makes from safetensors.
fn gguf_prefill(options: InferenceOptions) -> Result<()> {
    usage(
        options.prefill_dtype == PrefillDtype::Bf16,
        "FP8 prefill requires a safetensors checkpoint",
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
}

#[cfg(test)]
mod tests {
    use super::*;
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
