//! Run plans on this process's GPU.
use super::{Arg, Data, Executor, Plan, Program, Result, StepArg, Tensor, Tensors};
use crate::{
    checkpoint::tensor_inventory,
    weights::{GgufBinding, Weights},
};
use anyhow::{Context, bail, ensure};
use catena_lang::runtime::{Artifact, GpuDialect, MemOwn, Runtime, Value, ValueKind};
use safetensors::Dtype;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

/// The safetensors and GGUF files of a checkpoint directory, each opened on
/// first use.
pub struct Checkpoint {
    dir: PathBuf,
    files: RefCell<BTreeMap<String, Weights>>,
}
impl Checkpoint {
    pub fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_owned(),
            files: RefCell::default(),
        }
    }
    fn open(&self, file: &str) -> anyhow::Result<()> {
        if self.files.borrow().contains_key(file) {
            return Ok(());
        }
        let path = self.dir.join(file);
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

/// A GPU runtime over one checkpoint.
pub struct Local {
    runtime: Runtime,
    checkpoint: Checkpoint,
    /// Tensors already mapped or copied to the device.
    resident: RefCell<BTreeSet<Tensor>>,
}

type Inputs<'a> = BTreeMap<&'a str, (&'a Data, MemOwn)>;

impl Local {
    pub fn new(checkpoint: Checkpoint, dialect: GpuDialect) -> Result<Self> {
        Ok(Self {
            runtime: Runtime::new(dialect).context("opening the GPU runtime")?,
            checkpoint,
            resident: RefCell::default(),
        })
    }
    pub fn dialect(&self) -> GpuDialect {
        self.runtime.dialect()
    }
    fn upload(&self, data: &Data) -> anyhow::Result<MemOwn> {
        Ok(match data {
            Data::F32(values) => self.runtime.mem_f32(values)?,
            Data::U64(values) => self.runtime.mem_u64(values)?,
        })
    }
    /// Map or copy `tensors` to the device now, rather than when a plan
    /// first passes them. Each tensor is prepared once.
    pub fn prepare<'a>(&self, tensors: impl IntoIterator<Item = &'a Tensor>) -> Result<()> {
        for tensor in tensors {
            if self.resident.borrow().contains(tensor) {
                continue;
            }
            self.checkpoint.open(&tensor.file)?;
            self.checkpoint
                .files
                .borrow_mut()
                .get_mut(&tensor.file)
                .expect("opened above")
                .prepare_raw(&self.runtime, &tensor.name)?;
            self.resident.borrow_mut().insert(tensor.clone());
        }
        Ok(())
    }
}

impl Tensors for Local {
    fn tensor(&self, file: &str, name: &str, shape: &[usize]) -> anyhow::Result<Dtype> {
        self.checkpoint.tensor(file, name, shape)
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
        let mut prepared = State::default();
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
                        .upload_raw(&self.runtime, name),
                    _ => bail!("{} takes only checkpoint tensors", setup.entry),
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let outputs = artifact
                .exec_values(
                    &setup.entry,
                    raw.iter().map(|m| m.as_ref().into()).collect(),
                )
                .with_context(|| format!("running {}", setup.entry))?;
            store(&mut prepared, &setup.entry, &setup.bind, outputs)?;
        }
        Ok(Loaded {
            artifact,
            entries,
            prepared,
        })
    }

    fn run(
        &self,
        program: &Loaded,
        plan: &Plan,
        state: &mut State,
        shared: Option<&State>,
        emit: &mut dyn FnMut(u64) -> bool,
    ) -> Result<Vec<(String, Vec<u8>)>> {
        let step_args = plan
            .step
            .iter()
            .flat_map(|s| &s.args)
            .flat_map(|a| match a {
                StepArg::Arg(arg) => [Some(arg), None],
                StepArg::FirstThen { first, then } => [Some(first), Some(then)],
            });
        self.prepare(
            plan.calls
                .iter()
                .flat_map(|c| &c.args)
                .chain(step_args.flatten())
                .filter_map(|arg| match arg {
                    Arg::Tensor(tensor) => Some(tensor),
                    _ => None,
                }),
        )?;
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
        for c in &plan.calls {
            let args = c.args.iter().collect::<Vec<_>>();
            call.run(&c.entry, &args, &c.bind, 0, state)?;
        }
        if let Some(step) = &plan.step {
            for i in 0..step.max_steps {
                let args = step
                    .args
                    .iter()
                    .map(|arg| match arg {
                        StepArg::Arg(arg) => arg,
                        StepArg::FirstThen { first, .. } if i == 0 => first,
                        StepArg::FirstThen { then, .. } => then,
                    })
                    .collect::<Vec<_>>();
                call.run(&step.entry, &args, &step.bind, i, state)?;
                let value = match state.0.get(&step.emit) {
                    Some(Value::U64(n)) => *n,
                    Some(Value::MemOwn(m)) if m.byte_len() == 8 => {
                        m.try_to_u64_vec().map_err(anyhow::Error::from)?[0]
                    }
                    _ => {
                        return Err(anyhow::anyhow!(
                            "{} must emit one u64 in {}",
                            step.entry,
                            step.emit
                        )
                        .into());
                    }
                };
                if !emit(value) || step.stop.contains(&value) {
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
    fn run(
        &self,
        entry: &str,
        args: &[&Arg],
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
                    _ => None,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let files = self.local.checkpoint.files.borrow();
        let values = args
            .iter()
            .zip(&mut owned)
            .map(|(arg, owned)| {
                if let Some(value) = owned.take() {
                    return Ok(value);
                }
                Ok(match arg {
                    Arg::U64(n) => Value::U64(*n),
                    Arg::Counter(base) => {
                        Value::U64(base.checked_add(step).context("step counter overflow")?)
                    }
                    Arg::Input(name) => Value::MemRef(input(name)?.1.as_ref()),
                    Arg::Tensor(Tensor { file, name }) => Value::MemRef(
                        files
                            .get(file)
                            .context("checkpoint file not opened")?
                            .gpu_ref(name)?,
                    ),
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
