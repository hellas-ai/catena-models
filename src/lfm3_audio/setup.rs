//! The voice program: its Hex source, the weights each entry passes, and the
//! setup calls that cast or slice the checkpoint tensors that need it.
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

use anyhow::{Context, Result, bail, ensure};
use catena_lang::codegen::GpuDialect;
use safetensors::Dtype;

use super::Binding;
use crate::{
    catena::{self, InferenceOptions},
    harness::{Arg, Call, Tensor, Tensors},
    qwen::{c, call, fused::append_hex, header, nested_product, pack, unpack},
    spec::ModelConfig,
};

const REF: &str = "((cap.ref mem) val)";
const OWN: &str = "((cap.own mem) val)";
const U64: &str = "(u64 val)";

/// One generation call: `lfm3-audio.advance` over a fixed number of slots,
/// plus the status the step loop emits.
pub(super) const STEP: &str = "lfm3-audio.step";
/// Texts and frames packed with the stop flag in each step's status.
pub(super) const TEXTS_SHIFT: u32 = 1;
pub(super) const FRAMES_SHIFT: u32 = 21;

/// The element type a kernel reads or writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Storage {
    Bf16,
    F32,
}
impl Storage {
    fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }
    pub(super) fn of(dtype: Dtype, tensor: &str) -> Result<Self> {
        match dtype {
            Dtype::BF16 => Ok(Self::Bf16),
            Dtype::F32 => Ok(Self::F32),
            other => bail!("{tensor}: LFM3-Audio reads BF16 or F32 tensors, not {other:?}"),
        }
    }
}

/// The setup or plan entry that copies `count` elements of a tensor from
/// element `offset`, converting from `input` to `output`.
pub(super) fn copy_entry(input: Storage, output: Storage) -> String {
    format!("lfm3-audio.weights.{}-to-{}", input.name(), output.name())
}

/// Where a binding's tensor is: whole, or one slice of a stack on its
/// outer axis, as the GGUF stores the depth codebooks.
pub(super) struct Source {
    pub tensor: Tensor,
    pub slice: Option<(usize, usize)>,
    /// Safetensors shapes match exactly; GGUF exporters squeeze unit axes.
    pub exact: bool,
}

/// The arguments each entry passes after its own, in Hex order.
#[derive(Clone, Default)]
pub(super) struct Weights {
    pub backbone: Vec<Arg>,
    pub encode: Vec<Arg>,
    pub depth: Vec<Arg>,
    pub turn: Vec<Arg>,
    pub decode: Vec<Arg>,
}

/// Binds checkpoint tensors to entry arguments, adding a setup call for
/// each tensor that is sliced or whose stored type is not the one Hex reads.
/// A tensor range in the type an entry reads.
type CopyKey = (Tensor, Option<(usize, usize)>, Storage);

pub(super) struct Binder<'a, T: Tensors> {
    tensors: &'a T,
    pub setup: Vec<Call>,
    pub copies: BTreeSet<(Storage, Storage)>,
    /// The setup slot holding each copy made so far.
    slots: BTreeMap<CopyKey, String>,
}

fn squeezed(shape: &[usize]) -> Vec<usize> {
    shape.iter().copied().filter(|&n| n != 1).collect()
}

impl<'a, T: Tensors> Binder<'a, T> {
    pub fn new(tensors: &'a T) -> Self {
        Self {
            tensors,
            setup: Vec::new(),
            copies: BTreeSet::new(),
            slots: BTreeMap::new(),
        }
    }

    /// The stored type of `source`, after checking it holds `shape`.
    pub fn storage(&self, source: &Source, shape: &[usize]) -> Result<(Storage, usize)> {
        let Tensor { file, name } = &source.tensor;
        let stored = self.tensors.stored(file, name)?;
        let storage = Storage::of(stored.dtype, name)?;
        let (held, offset) = match source.slice {
            Some((count, index)) => {
                ensure!(
                    index < count && stored.shape.first() == Some(&count),
                    "{name} has an invalid stack shape {:?}",
                    stored.shape
                );
                let len: usize = stored.shape[1..].iter().product();
                (&stored.shape[1..], index * len)
            }
            None => (stored.shape.as_slice(), 0),
        };
        let matches = if source.exact {
            held == shape
        } else {
            squeezed(held) == squeezed(shape)
        };
        ensure!(
            matches,
            "{name} in {file} has shape {held:?}, expected {shape:?}"
        );
        Ok((storage, offset))
    }

    /// The argument for `source` read as F32 where `f32`, else BF16.
    pub fn bind(&mut self, source: &Source, shape: &[usize], f32: bool) -> Result<Arg> {
        let (stored, offset) = self.storage(source, shape)?;
        let wanted = if f32 { Storage::F32 } else { Storage::Bf16 };
        if source.slice.is_none() && stored == wanted {
            return Ok(Arg::Tensor(source.tensor.clone()));
        }
        let key = (source.tensor.clone(), source.slice, wanted);
        if let Some(slot) = self.slots.get(&key) {
            return Ok(Arg::Slot(slot.clone()));
        }
        let slot = format!("lfm3-audio-weight-{}", self.setup.len());
        self.copies.insert((stored, wanted));
        self.setup.push(Call {
            entry: copy_entry(stored, wanted),
            args: vec![
                Arg::Tensor(source.tensor.clone()),
                Arg::U64(offset as u64),
                Arg::U64(shape.iter().product::<usize>() as u64),
            ],
            bind: vec![Some(slot.clone())],
        });
        self.slots.insert(key, slot.clone());
        Ok(Arg::Slot(slot))
    }

    /// Bind every binding of `group` through `locate`.
    pub fn group(
        &mut self,
        group: &[Binding],
        mut locate: impl FnMut(&Binding) -> Result<Source>,
    ) -> Result<Vec<Arg>> {
        group
            .iter()
            .map(|b| {
                let source = locate(b)?;
                self.bind(&source, &b.1, b.2)
                    .with_context(|| format!("binding {}", b.0))
            })
            .collect()
    }
}

/// The copy kernels `copies` names, by `copy_entry`.
fn copy_source(copies: &BTreeSet<(Storage, Storage)>) -> String {
    let mut s = String::new();
    for &(input, output) in copies {
        let family = format!(
            "stdlib.lfm3-audio.weights.{}-{}",
            input.name(),
            output.name()
        );
        let value = if input == output {
            "[.value]".to_owned()
        } else {
            format!("[.value] {}.to-{}", input.name(), output.name())
        };
        let mut index = String::new();
        unpack(&mut index, "input", &["memory".into(), "offset".into()]);
        call(
            &mut index,
            &["element", "offset"],
            "stdlib.models.memory.u64.add",
            "index",
        );
        s.push_str(
            &include_str!("../catena/weight_cast.hex")
                .replace("{{FAMILY}}", &family)
                .replace("{{ARG}}", &nested_product(&[REF.into(), U64.into()]))
                .replace("{{INDEX}}", &index)
                .replace("{{VALUE}}", &value)
                .replace("{{INPUT}}", input.name())
                .replace("{{OUTPUT}}", output.name()),
        );
        header(
            &mut s,
            &copy_entry(input, output),
            &[("memory", REF), ("offset", U64), ("count", U64)],
            OWN,
        );
        call(&mut s, &["memory", "offset"], "*.intro", "view");
        call(
            &mut s,
            &["view", "count", "count"],
            &format!("{family}.run"),
            "out",
        );
        s.push_str("  [.out]\n ))\n");
    }
    s
}

/// The status kernel: `done + texts << TEXTS_SHIFT + frames << FRAMES_SHIFT`
/// from the generation descriptor `[texts, frames, position, done, ..]`.
fn status_source() -> String {
    let family = "stdlib.lfm3-audio.status";
    let read = "stdlib.models.memory.own-read-u64";
    let mut body = String::new();
    writeln!(body, "  ([.input] [progress.] )").unwrap();
    for (field, name) in [(0, "texts"), (1, "frames"), (3, "done")] {
        call(&mut body, &["progress", &c(field)], read, name);
    }
    call(
        &mut body,
        &["texts", &c(1 << TEXTS_SHIFT)],
        "stdlib.models.memory.u64.mul",
        "texts-bits",
    );
    call(
        &mut body,
        &["frames", &c(1 << FRAMES_SHIFT)],
        "stdlib.models.memory.u64.mul",
        "frames-bits",
    );
    call(
        &mut body,
        &["texts-bits", "frames-bits"],
        "stdlib.models.memory.u64.add",
        "counts",
    );
    call(
        &mut body,
        &["counts", "done"],
        "stdlib.models.memory.u64.add",
        "result",
    );
    call(
        &mut body,
        &["element", &c(0)],
        "stdlib.models.memory.u64.add",
        "target",
    );
    include_str!("../catena/qwen_weight_place.hex")
        .replace("{{FAMILY}}", family)
        .replace("{{ARG}}", OWN)
        .replace("{{BODY}}", &body)
        .replace("{{WRITE}}", "stdlib.models.memory.write-u64")
}

/// The internal program the advance entry becomes, so `STEP` can call it.
const ADVANCE: &str = "stdlib.lfm3-audio.advance";

/// `graph` with its `lfm3-audio.advance` entry made the internal `ADVANCE`,
/// which returns its seven state buffers as one nested product, and the
/// `STEP` entry over it: `ADVANCE` at slot `call * steps`, over at most
/// `steps` slots and never past `budget + 1`, as the host loop submitted
/// it, then the status of the descriptor it returns. A later step entry can
/// also decode the frames it made; this one only generates.
fn step_source(graph: &str) -> Result<(String, String)> {
    let start = graph
        .find("(def program lfm3-audio.advance :")
        .context("missing lfm3-audio.advance")?;
    let end = start
        + graph[start..]
            .find("\n ))")
            .context("unterminated lfm3-audio.advance")?;
    let definition = &graph[start..end];
    let (signature, body) = definition
        .split_once('\n')
        .context("missing advance body")?;
    let inputs = signature
        .strip_prefix("(def program lfm3-audio.advance : ")
        .and_then(|s| s.split(" -> ").next())
        .context("invalid advance signature")?;
    let (names_line, body) = body
        .split_once('\n')
        .context("missing advance parameters")?;
    let names: Vec<&str> = names_line
        .trim()
        .strip_prefix("([")
        .and_then(|s| s.strip_suffix(".]"))
        .context("invalid advance parameters")?
        .split_whitespace()
        .collect();
    ensure!(
        names.len() >= 13 && names[1] == "offset" && names[2] == "steps" && names[3] == "budget",
        "unexpected advance parameters {:?}",
        &names[..names.len().min(13)]
    );
    let state = [
        "cache", "history", "hidden", "text", "codes", "seen", "progress",
    ];
    ensure!(
        names[6..13] == state,
        "unexpected advance state {:?}",
        &names[6..13]
    );
    let (body, returned) = body.rsplit_once('\n').context("missing advance result")?;
    let returned: Vec<String> = returned
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .context("advance must return a tuple")?
        .split_whitespace()
        .map(|name| {
            name.strip_prefix("[.")
                .and_then(|n| n.strip_suffix(']'))
                .map(str::to_owned)
                .context("invalid advance result")
        })
        .collect::<Result<_>>()?;
    ensure!(
        returned.len() == 7,
        "advance returns {} values",
        returned.len()
    );
    let nested = nested_product(&vec![OWN.to_owned(); 7]);
    let mut internal =
        format!("(def program {ADVANCE} : {inputs} -> {nested} =\n{names_line}\n{body}\n");
    pack(&mut internal, &returned, "advanced-state");
    internal.push_str("  [.advanced-state]");
    let graph = format!("{}{internal}{}", &graph[..start], &graph[end..]);

    let mut s = String::new();
    let outputs = [OWN; 8].join(" ");
    writeln!(s, "(def program {STEP} : {inputs} -> {{{outputs}}} =")?;
    let mut params = names.clone();
    params[1] = "call";
    writeln!(s, " ([{}.]", params.join(" "))?;
    let memory = |op: &str| format!("stdlib.models.memory.{op}");
    call(&mut s, &["call", "steps"], &memory("u64.mul"), "offset");
    call(&mut s, &["budget", &c(1)], &memory("u64.add"), "slots");
    call(&mut s, &["slots", "offset"], &memory("u64.sub"), "left");
    call(&mut s, &["left", "steps"], &memory("u64.less"), "short");
    call(
        &mut s,
        &["short", "left", "steps"],
        &memory("select-u64"),
        "count",
    );
    let mut args = names.clone();
    args[2] = "count";
    call(&mut s, &args, ADVANCE, "advanced");
    let next: Vec<String> = state.iter().map(|n| format!("next-{n}")).collect();
    unpack(&mut s, "advanced", &next);
    call(&mut s, &[&c(1)], &memory("alloc-u64"), "status-out");
    call(
        &mut s,
        &["next-progress", "status-out", &c(1)],
        "stdlib.lfm3-audio.status.run",
        "status",
    );
    let returned: Vec<String> = next
        .iter()
        .chain(std::iter::once(&"status".to_owned()))
        .map(|n| format!("[.{n}]"))
        .collect();
    writeln!(s, "  {{{}}}\n ))", returned.join(" "))?;
    s.push_str(&status_source());
    Ok((graph, s))
}

/// The voice program for `dialect`. Omni changes the speech sampling and
/// adds the image entries.
pub(super) fn source(
    config: &ModelConfig,
    dialect: GpuDialect,
    omni: bool,
    copies: &BTreeSet<(Storage, Storage)>,
) -> Result<String> {
    let mut source = crate::lfm3::audio_backbone(
        config,
        InferenceOptions::default().with_wmma_prefill(true),
        dialect == GpuDialect::Hip,
    )?;
    append_hex(
        &mut source,
        &catena::definitions(
            include_str!("../catena/whisper.hex"),
            &["stdlib.whisper.gelu", "stdlib.whisper.exp-nonpositive"],
        ),
    );
    append_hex(
        &mut source,
        &catena::definitions(
            include_str!("../catena/qwen3_tts.hex"),
            &["stdlib.qwen-tts.score-key", "stdlib.qwen-tts.gumbel"],
        ),
    );
    append_hex(
        &mut source,
        &catena::definitions(include_str!("../catena/tts_model.hex"), &["tts.xor"]),
    );
    append_hex(
        &mut source,
        include_str!("../catena/lfm3_audio_online_attention.hex"),
    );
    let min_rows = if dialect == GpuDialect::Hip {
        125
    } else {
        u64::MAX
    };
    let (temp, penalty, window, top_k) = if omni {
        (0.4_f32, 1.2_f32, 64_u64, 0_u64)
    } else {
        (1.0, 1.1, 4096, 128)
    };
    let mut graph = include_str!("../catena/lfm3_audio.hex")
        .replace("{{ENCODER_WMMA_MIN_ROWS}}", &format!("{min_rows:016X}"))
        .replace("{{AUDIO_TEMP}}", &format!("{:08X}", temp.to_bits()))
        .replace("{{AUDIO_PENALTY}}", &format!("{:08X}", penalty.to_bits()))
        .replace("{{AUDIO_PENALTY_WINDOW}}", &format!("{window:016X}"))
        .replace("{{AUDIO_TOP_K}}", &format!("{top_k:016X}"))
        .replace(
            "{{OMNI}}",
            if omni {
                "0000000000000001"
            } else {
                "0000000000000000"
            },
        );
    if dialect == GpuDialect::Hip {
        append_hex(&mut source, include_str!("../catena/lfm3_audio_vocab.hex"));
        graph = graph
            .replace("{[.hidden] [.lm-head]", "{[.progress] [.hidden] [.lm-head]")
            .replace("} lfm3.project.fast ", "} stdlib.lfm3-audio.vocab ");
    }
    let (graph, step) = step_source(&graph)?;
    let stream = super::stream::stream_source(&graph, ADVANCE)?;
    append_hex(&mut source, &graph);
    if omni {
        append_hex(&mut source, include_str!("../catena/lfm3_multimodal.hex"));
    }
    append_hex(&mut source, &step);
    append_hex(&mut source, &stream);
    let copies = copy_source(copies);
    if !copies.is_empty() {
        append_hex(&mut source, &copies);
    }
    Ok(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_wraps_advance_with_the_same_inputs() -> Result<()> {
        let hex = include_str!("../catena/lfm3_audio.hex");
        let (graph, step) = step_source(hex)?;
        let signature = |source: &str, name: &str| -> Result<String> {
            let line = source
                .lines()
                .find(|l| l.starts_with(&format!("(def program {name} :")))
                .context("missing entry")?;
            let prefix = format!("(def program {name} : ");
            Ok(line.split(" -> ").next().unwrap()[prefix.len()..].to_owned())
        };
        assert_eq!(
            signature(&step, STEP)?,
            signature(hex, "lfm3-audio.advance")?
        );
        assert_eq!(
            signature(&graph, ADVANCE)?,
            signature(hex, "lfm3-audio.advance")?
        );
        assert!(!graph.contains("(def program lfm3-audio.advance :"));
        assert!(step.contains(&format!("{ADVANCE} [advanced.]")));
        // The returned tuple is the seven state buffers and the status.
        assert!(step.contains(
            "{[.next-cache] [.next-history] [.next-hidden] [.next-text] [.next-codes] [.next-seen] [.next-progress] [.status]}"
        ));
        Ok(())
    }

    /// The program with every copy kernel compiles for both dialects, as
    /// LFM3-Audio on HIP and as Omni on CUDA.
    #[test]
    fn voice_program_compiles_for_both_dialects() -> Result<()> {
        let config = super::super::model_config()?;
        let copies = [Storage::Bf16, Storage::F32]
            .into_iter()
            .flat_map(|input| [Storage::Bf16, Storage::F32].map(|output| (input, output)))
            .collect();
        for (dialect, omni) in [(GpuDialect::Hip, false), (GpuDialect::Cuda, true)] {
            let source = source(&config, dialect, omni, &copies)?;
            // The compiler recurses deeper than a test thread's stack.
            let module = std::thread::Builder::new()
                .stack_size(1 << 30)
                .spawn(move || catena::compile_sources(catena::runtime_sources(&source), dialect))?
                .join()
                .map_err(|_| anyhow::anyhow!("{dialect:?} compiler panicked"))?
                .with_context(|| format!("{dialect:?}"))?;
            for entry in [
                STEP,
                super::super::stream::STREAM,
                "lfm3-audio.weights.f32-to-bf16",
                "lfm3-audio.decode",
            ] {
                assert!(
                    module.functions.iter().any(|f| f.source_name == entry),
                    "{dialect:?} has no {entry}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn copies_are_named_by_their_types() {
        let copies = BTreeSet::from([(Storage::Bf16, Storage::F32), (Storage::F32, Storage::F32)]);
        let source = copy_source(&copies);
        for entry in [
            "lfm3-audio.weights.bf16-to-f32",
            "lfm3-audio.weights.f32-to-f32",
        ] {
            assert!(
                source.contains(&format!("(def program {entry} :")),
                "{entry}"
            );
        }
        assert!(source.contains("[.value] bf16.to-f32"));
    }
}
