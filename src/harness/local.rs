//! Run plans on this process's GPU.
use super::{Arg, Chunk, Data, Executor, Plan, Program, Result, StepArg, Stored, Tensor, Tensors};
use crate::{
    checkpoint::tensor_inventory,
    weights::{GgufBinding, Weights},
};
use anyhow::{Context, bail, ensure};
use catena_lang::runtime::{Artifact, GpuDialect, MemOwn, MemRef, Runtime, Value, ValueKind};
use safetensors::Dtype;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

/// The safetensors and GGUF files of a checkpoint directory, each opened on
/// first use.
pub struct Checkpoint {
    /// Where files under each directory name are; the first match wins.
    mounts: Vec<(String, PathBuf)>,
    files: RefCell<BTreeMap<String, Weights>>,
}
impl Checkpoint {
    pub fn new(dir: &Path) -> Self {
        Self::mounted([("", dir)])
    }
    /// A checkpoint whose files under `name/` are in `dir`, for each pair;
    /// the name "" holds every other file.
    pub fn mounted<'a>(mounts: impl IntoIterator<Item = (&'a str, &'a Path)>) -> Self {
        Self {
            mounts: mounts
                .into_iter()
                .map(|(name, dir)| (name.to_owned(), dir.to_owned()))
                .collect(),
            files: RefCell::default(),
        }
    }
    fn path(&self, file: &str) -> anyhow::Result<PathBuf> {
        self.mounts
            .iter()
            .find_map(|(name, dir)| {
                if name.is_empty() {
                    return Some(dir.join(file));
                }
                let rest = file.strip_prefix(name.as_str())?.strip_prefix('/')?;
                Some(dir.join(rest))
            })
            .with_context(|| format!("no checkpoint directory holds {file}"))
    }
    pub(crate) fn host_f32(&self, tensor: &Tensor) -> anyhow::Result<Vec<f32>> {
        self.open(&tensor.file)?;
        self.files.borrow()[&tensor.file].host_f32(&tensor.name)
    }

    fn open(&self, file: &str) -> anyhow::Result<()> {
        if self.files.borrow().contains_key(file) {
            return Ok(());
        }
        let path = self.path(file)?;
        let weights = if file.ends_with(".gguf") {
            // Bind every tensor under its own name and shape.
            let bindings = tensor_inventory(&path)?
                .into_iter()
                .map(|(tensor, (shape, _))| GgufBinding {
                    name: tensor.clone(),
                    tensor,
                    shape,
                    slice: None,
                })
                .collect();
            Weights::open_gguf(&[(&path, bindings)])?
        } else {
            Weights::open(&path)?
        };
        self.files.borrow_mut().insert(file.to_owned(), weights);
        Ok(())
    }
}
impl Tensors for Checkpoint {
    fn tensor(&self, file: &str, name: &str, shape: &[usize]) -> anyhow::Result<Dtype> {
        self.open(file)?;
        let files = self.files.borrow();
        let info = files[file]
            .validate_shape(name, shape)
            .with_context(|| format!("in {file}"))?;
        Ok(info.dtype)
    }
    fn stored(&self, file: &str, name: &str) -> anyhow::Result<Stored> {
        self.open(file)?;
        let files = self.files.borrow();
        let info = files[file]
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name} in {file}"))?;
        Ok(Stored {
            dtype: info.dtype,
            shape: info.shape.clone(),
            offset: info.offset as u64,
        })
    }
}

/// Named values kept between plans.
#[derive(Default)]
pub struct State(BTreeMap<String, Value<'static>>);

/// A compiled program with its setup results.
pub struct Loaded {
    artifact: Artifact,
    /// Input kinds of each entry. They decide whether an argument moves or is borrowed.
    entries: BTreeMap<String, Vec<ValueKind>>,
    prepared: State,
}

/// A GPU runtime over one checkpoint. A file a plan maps itself is released
/// after the plan's last call that passes it, so stages of one plan need not
/// hold each other's weights; files made resident with [`Local::prepare`] stay.
pub struct Local {
    runtime: Runtime,
    checkpoint: Checkpoint,
    /// Tensors already mapped or copied to the device.
    resident: RefCell<BTreeSet<Tensor>>,
    /// Files kept for the executor's lifetime.
    pinned: RefCell<BTreeSet<String>>,
}

type Inputs<'a> = BTreeMap<&'a str, (&'a Data, MemOwn)>;

impl Local {
    pub fn new(checkpoint: Checkpoint, dialect: GpuDialect) -> Result<Self> {
        Ok(Self {
            runtime: Runtime::new(dialect).context("opening the GPU runtime")?,
            checkpoint,
            resident: RefCell::default(),
            pinned: RefCell::default(),
        })
    }
    pub fn dialect(&self) -> GpuDialect {
        self.runtime.dialect()
    }
    fn zeroed(&self, bytes: u64) -> anyhow::Result<MemOwn> {
        ensure!(
            bytes.is_multiple_of(4),
            "zeroed buffers hold whole 4-byte words"
        );
        Ok(self
            .runtime
            .mem_f32(&vec![0.; usize::try_from(bytes / 4)?])?)
    }
    fn upload(&self, data: &Data) -> anyhow::Result<MemOwn> {
        Ok(match data {
            Data::F32(values) => self.runtime.mem_f32(values)?,
            Data::U64(values) => self.runtime.mem_u64(values)?,
        })
    }
    /// Map or copy `tensors` to the device now and keep their files for the
    /// executor's lifetime.
    pub fn prepare<'a>(&self, tensors: impl IntoIterator<Item = &'a Tensor>) -> Result<()> {
        for tensor in tensors {
            self.pinned.borrow_mut().insert(tensor.file.clone());
            self.map(tensor)?;
        }
        Ok(())
    }
    /// Map or copy each tensor `args` passes, once.
    fn map_args<'a>(&self, args: impl IntoIterator<Item = &'a Arg>) -> anyhow::Result<()> {
        for arg in args {
            if let Arg::Tensor(tensor) = arg {
                self.map(tensor)?;
            }
        }
        Ok(())
    }
    fn map(&self, tensor: &Tensor) -> anyhow::Result<()> {
        if self.resident.borrow().contains(tensor) {
            return Ok(());
        }
        self.checkpoint.open(&tensor.file)?;
        self.checkpoint
            .files
            .borrow_mut()
            .get_mut(&tensor.file)
            .expect("opened above")
            .prepare_raw(&self.runtime, &tensor.name)?;
        self.resident.borrow_mut().insert(tensor.clone());
        Ok(())
    }
    /// Drop an unpinned file's mappings and device copies.
    fn release(&self, file: &str) {
        if !self.pinned.borrow().contains(file) {
            self.checkpoint.files.borrow_mut().remove(file);
            self.resident.borrow_mut().retain(|t| t.file != file);
        }
    }
}

impl Tensors for Local {
    fn tensor(&self, file: &str, name: &str, shape: &[usize]) -> anyhow::Result<Dtype> {
        self.checkpoint.tensor(file, name, shape)
    }
    fn stored(&self, file: &str, name: &str) -> anyhow::Result<Stored> {
        self.checkpoint.stored(file, name)
    }
}

impl Executor for Local {
    type Program = Loaded;
    type State = State;

    fn load(&self, program: &Program) -> Result<Loaded> {
        let module = crate::catena::compile_sources(
            crate::catena::runtime_sources(&program.source),
            self.runtime.dialect(),
        )
        .context("compiling the model program")?;
        let entries = module
            .functions
            .iter()
            .map(|f| (f.source_name.clone(), f.inputs.clone()))
            .collect();
        // Loading only reads the runtime's dialect; artifacts keep their own GPU handle.
        let artifact = Runtime::new(self.dialect())
            .and_then(|mut runtime| runtime.load(module))
            .context("loading the model program")?;
        let mut loaded = Loaded {
            artifact,
            entries,
            prepared: State::default(),
        };
        let mut prepared = State::default();
        let call = Call {
            local: self,
            program: &loaded,
            inputs: &Inputs::new(),
            shared: None,
        };
        for setup in &program.setup {
            for arg in &setup.args {
                if let Arg::Tensor(tensor) = arg {
                    self.checkpoint.open(&tensor.file)?;
                }
            }
            // Setup reads raw checkpoint ranges once; only its results stay resident.
            let files = self.checkpoint.files.borrow();
            let raw = setup
                .args
                .iter()
                .map(|arg| match arg {
                    Arg::Tensor(Tensor { file, name }) => files
                        .get(file)
                        .context("checkpoint file not opened")?
                        .upload_raw(&self.runtime, name)
                        .map(Some),
                    _ => Ok(None),
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let tensors = raw
                .iter()
                .map(|memory| memory.as_ref().map(MemOwn::as_ref))
                .collect::<Vec<_>>();
            let args = setup.args.iter().collect::<Vec<_>>();
            call.run(&setup.entry, &args, &tensors, &setup.bind, 0, &mut prepared)?;
        }
        loaded.prepared = prepared;
        Ok(loaded)
    }

    fn run(
        &self,
        program: &Loaded,
        plan: &Plan,
        state: &mut State,
        shared: Option<&State>,
        emit: &mut dyn FnMut(&Chunk, &[u8]) -> bool,
    ) -> Result<Vec<(String, Vec<u8>)>> {
        if let Some(step) = &plan.step {
            step.control()?;
        }
        // The last call that passes each unpinned file or reads each slot; the
        // step loop counts as one call after the others.
        let mut files = BTreeMap::new();
        let mut slots = BTreeMap::new();
        let step_args = plan
            .step
            .iter()
            .flat_map(|s| &s.args)
            .flat_map(|a| match a {
                StepArg::Arg(arg) => [Some(arg), None],
                StepArg::FirstThen { first, then } => [Some(first), Some(then)],
            });
        let uses = (plan.calls.iter().enumerate())
            .flat_map(|(i, c)| c.args.iter().map(move |a| (i, a)))
            .chain(step_args.flatten().map(|a| (plan.calls.len(), a)));
        for (i, arg) in uses {
            match arg {
                Arg::Tensor(tensor) => {
                    files.insert(tensor.file.as_str(), i);
                }
                Arg::Slot(name) => {
                    slots.insert(name.as_str(), i);
                }
                _ => {}
            }
        }
        let inputs = plan
            .inputs
            .iter()
            .map(|b| Ok((b.name.as_str(), (&b.data, self.upload(&b.data)?))))
            .collect::<anyhow::Result<Inputs>>()?;
        let call = Call {
            local: self,
            program,
            inputs: &inputs,
            shared,
        };
        for (i, c) in plan.calls.iter().enumerate() {
            self.map_args(&c.args)?;
            let args = c.args.iter().collect::<Vec<_>>();
            let mapped = self.checkpoint.files.borrow();
            call.run(
                &c.entry,
                &args,
                &resolve(&mapped, &args)?,
                &c.bind,
                0,
                state,
            )?;
            drop(mapped);
            for (file, _) in files.iter().filter(|(_, last)| **last == i) {
                self.release(file);
            }
            state.0.retain(|name, _| {
                slots.get(name.as_str()) != Some(&i)
                    || plan.keep.contains(name)
                    || plan.outputs.iter().any(|o| o.slot == *name)
            });
        }
        if let Some(step) = &plan.step {
            self.map_args(
                step.args
                    .iter()
                    .flat_map(|a| match a {
                        StepArg::Arg(arg) => [Some(arg), None],
                        StepArg::FirstThen { first, then } => [Some(first), Some(then)],
                    })
                    .flatten(),
            )?;
            // The first step's arguments, then every later step's; their
            // tensors are resolved once for the whole loop.
            let [first, then] = [true, false].map(|first| {
                step.args
                    .iter()
                    .map(|arg| match arg {
                        StepArg::Arg(arg) => arg,
                        StepArg::FirstThen { first: arg, .. } if first => arg,
                        StepArg::FirstThen { then, .. } => then,
                    })
                    .collect::<Vec<_>>()
            });
            let mapped = self.checkpoint.files.borrow();
            let tensors = [resolve(&mapped, &first)?, resolve(&mapped, &then)?];
            for i in 0..step.max_steps {
                let (args, tensors) = if i == 0 {
                    (&first, &tensors[0])
                } else {
                    (&then, &tensors[1])
                };
                call.run(&step.entry, args, tensors, &step.bind, i, state)?;
                let mut read = |slot: &str| -> Result<Vec<u8>> {
                    Ok(match state.0.get(slot) {
                        Some(Value::U64(n)) => n.to_le_bytes().to_vec(),
                        Some(Value::MemOwn(m)) => m.try_to_u8_vec().map_err(anyhow::Error::from)?,
                        _ => {
                            return Err(anyhow::anyhow!(
                                "{} publishes {slot}, which holds no u64 or buffer",
                                step.entry
                            )
                            .into());
                        }
                    })
                };
                if !step.publish(&mut read, emit)? {
                    break;
                }
            }
        }
        let outputs = plan
            .outputs
            .iter()
            .map(|output| {
                let Some(Value::MemOwn(memory)) = state.0.get(&output.slot) else {
                    bail!("output {} holds no buffer", output.slot)
                };
                ensure!(
                    memory.byte_len() <= output.max_bytes,
                    "output {} exceeds {} bytes",
                    output.slot,
                    output.max_bytes
                );
                Ok((output.slot.clone(), memory.try_to_u8_vec()?))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        state.0.retain(|name, _| plan.keep.contains(name));
        for file in files.keys() {
            self.release(file);
        }
        Ok(outputs)
    }

    fn byte_len(&self, state: &State, slot: &str) -> Option<u64> {
        match state.0.get(slot) {
            Some(Value::MemOwn(memory)) => Some(memory.byte_len()),
            _ => None,
        }
    }
}

/// One plan's view of what calls may read.
struct Call<'a> {
    local: &'a Local,
    program: &'a Loaded,
    inputs: &'a Inputs<'a>,
    shared: Option<&'a State>,
}
impl Call<'_> {
    /// `tensors` holds the device memory of each tensor argument.
    fn run(
        &self,
        entry: &str,
        args: &[&Arg],
        tensors: &[Option<MemRef<'_>>],
        bind: &[Option<String>],
        step: u64,
        state: &mut State,
    ) -> anyhow::Result<()> {
        let kinds = self
            .program
            .entries
            .get(entry)
            .with_context(|| format!("program has no entry {entry}"))?;
        ensure!(
            kinds.len() == args.len(),
            "{entry} takes {} arguments, not {}",
            kinds.len(),
            args.len()
        );
        let input = |name: &str| {
            self.inputs
                .get(name)
                .with_context(|| format!("{entry} reads missing input {name}"))
        };
        // Take moved values first, so the borrows below see the slots that remain.
        let mut owned = args
            .iter()
            .zip(kinds)
            .map(|(arg, kind)| {
                Ok(match (arg, kind) {
                    (Arg::Slot(name), ValueKind::MemOwn) => Some(
                        state
                            .0
                            .remove(name)
                            .with_context(|| format!("{entry} moves missing slot {name}"))?,
                    ),
                    (Arg::Input(name), ValueKind::MemOwn) => {
                        Some(Value::MemOwn(self.local.upload(input(name)?.0)?))
                    }
                    (Arg::Zeroed(bytes), ValueKind::MemOwn) => {
                        Some(Value::MemOwn(self.local.zeroed(*bytes)?))
                    }
                    _ => None,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        // Zeroed buffers passed by reference live until the call returns.
        let scratch = args
            .iter()
            .zip(&owned)
            .map(|(arg, owned)| match (arg, owned) {
                (Arg::Zeroed(bytes), None) => self.local.zeroed(*bytes).map(Some),
                _ => Ok(None),
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let values = args
            .iter()
            .zip(&mut owned)
            .zip(&scratch)
            .zip(tensors)
            .map(|(((arg, owned), scratch), tensor)| {
                if let Some(value) = owned.take() {
                    return Ok(value);
                }
                Ok(match arg {
                    Arg::U32(n) => Value::from(*n),
                    Arg::U64(n) => Value::U64(*n),
                    Arg::F32Bits(bits) => Value::from(f32::from_bits(*bits)),
                    Arg::Counter(base) => {
                        Value::U64(base.checked_add(step).context("step counter overflow")?)
                    }
                    Arg::Input(name) => Value::MemRef(input(name)?.1.as_ref()),
                    Arg::Zeroed(_) => Value::MemRef(scratch.as_ref().expect("made above").as_ref()),
                    Arg::Tensor(_) => Value::MemRef(tensor.expect("resolved by the caller")),
                    Arg::Slot(name) => borrow(
                        state
                            .0
                            .get(name)
                            .or_else(|| self.shared.and_then(|s| s.0.get(name)))
                            .or_else(|| self.program.prepared.0.get(name))
                            .with_context(|| format!("{entry} reads missing slot {name}"))?,
                    ),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let outputs = self
            .program
            .artifact
            .exec_values(entry, values)
            .with_context(|| format!("running {entry}"))?;
        store(state, entry, bind, outputs)
    }
}

/// The device memory of each tensor in `args`, which must be mapped.
fn resolve<'a>(
    files: &'a BTreeMap<String, Weights>,
    args: &[&Arg],
) -> anyhow::Result<Vec<Option<MemRef<'a>>>> {
    args.iter()
        .map(|arg| match arg {
            Arg::Tensor(Tensor { file, name }) => files
                .get(file)
                .context("checkpoint file not opened")?
                .gpu_ref(name)
                .map(Some),
            _ => Ok(None),
        })
        .collect()
}

fn store(
    state: &mut State,
    entry: &str,
    names: &[Option<String>],
    values: Vec<Value<'static>>,
) -> anyhow::Result<()> {
    ensure!(
        names.len() == values.len(),
        "{entry} returns {} values for {} bindings",
        values.len(),
        names.len()
    );
    for (name, value) in names.iter().zip(values) {
        if let Some(name) = name {
            state.0.insert(name.clone(), value);
        }
    }
    Ok(())
}

fn borrow<'a>(value: &'a Value<'_>) -> Value<'a> {
    match value {
        Value::Bool(n) => Value::Bool(*n),
        Value::U16(n) => Value::U16(*n),
        Value::U32(n) => Value::U32(*n),
        Value::U64(n) => Value::U64(*n),
        Value::F32(n) => Value::F32(*n),
        Value::MemOwn(memory) => Value::MemRef(memory.as_ref()),
        Value::MemRef(memory) => Value::MemRef(*memory),
    }
}
