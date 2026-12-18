//! The streaming step: one generation step that also publishes its text
//! tokens and, every `every` steps, the speech decoded so far.
//!
//! Each step runs advance as [`super::setup::STEP`] does. Then it decodes
//! every frame of the reply again, and turns the samples that no later frame
//! can change into 16-bit PCM. Steps keep a cursor of what they have
//! published. The decoder is causal, so a frame's rows do not depend on the
//! frames after it, and decoding the whole prefix again gives the rows the
//! buffered path decodes once. Its rotary positions are row indices, so
//! decoding a window instead would need a rotary offset. The inverse STFT
//! runs on the device as a direct sum over bins, not the host FFT, so
//! samples differ from the buffered reply by float rounding.
//!
//! Sample `p` is the overlap-add of spectral rows `t` with
//! `0 <= p + TRIM - HOP * t < FFT`, so it is final once row
//! `(p + TRIM) / HOP` exists. With `F` frames decoded, that holds for
//! `p < SAMPLES * F - TRIM`. The rest is published once the reply is done.
use std::fmt::Write;

use anyhow::{Context, Result, ensure};

use super::audio::{SAMPLES_PER_CODE, SPECTRUM};
use crate::qwen::{c, call, nested_product, pack, unpack};

const OWN: &str = "((cap.own mem) val)";
const REF: &str = "((cap.ref mem) val)";
const U64: &str = "(u64 val)";

/// The streaming step entry.
pub(super) const STREAM: &str = "lfm3-audio.stream";
/// What it publishes: text tokens, PCM and whether the reply is complete.
pub(super) const TEXT_CHUNK: &str = "stream-text";
pub(super) const TEXT_LEN: &str = "stream-text-len";
pub(super) const PCM: &str = "stream-pcm";
pub(super) const PCM_LEN: &str = "stream-pcm-len";
pub(super) const CONTROL: &str = "stream-control";
/// Published text and samples, and the finished flag: `[texts, samples,
/// finished, 0]`.
pub(super) const CURSOR: &str = "stream-cursor";
/// The inverse STFT window, a plan input.
pub(super) const WINDOW: &str = "window";
/// The chunk format of the speech.
pub const PCM_FORMAT: &str = "audio.pcm_s16le.24000";
/// The most PCM one step publishes: 64 KiB of 16-bit samples.
pub const MAX_PCM_BYTES: u64 = 64 * 1024;
/// Text tokens one step can make: one per slot.
pub(super) const MAX_TEXT_BYTES: u64 = super::SLOTS_PER_STEP * 8;
/// The most steps between decodes. A step makes at most four frames, so
/// four steps of samples plus the held-back tail fit one chunk.
pub const MAX_EVERY: u64 = 4;

const FFT: u64 = 1280;
const HOP: u64 = 320;
const TRIM: u64 = (FFT - HOP) / 2;
const BINS: u64 = FFT / 2 + 1;
const ROWS_PER_FRAME: u64 = SAMPLES_PER_CODE as u64 / HOP;
/// Spectral rows that overlap one sample.
const OVERLAP: u64 = FFT / HOP;
const CODEBOOKS: u64 = 12;
const MAX_SAMPLES: u64 = MAX_PCM_BYTES / 2;
const _: () =
    assert!(MAX_EVERY * super::SLOTS_PER_STEP * SAMPLES_PER_CODE as u64 + TRIM <= MAX_SAMPLES);

const FAMILY: &str = "stdlib.lfm3-audio.stream";
const MEMORY: &str = "stdlib.models.memory";

/// A definition's input types and parameter names.
struct Signature {
    types: Vec<String>,
    names: Vec<String>,
}

fn signature(graph: &str, name: &str) -> Result<Signature> {
    let header = format!("(def program {name} : ");
    let start = graph
        .find(&header)
        .with_context(|| format!("missing {name}"))?;
    let mut lines = graph[start + header.len()..].lines();
    let inputs = lines
        .next()
        .and_then(|l| l.split(" -> ").next())
        .with_context(|| format!("invalid {name} signature"))?;
    let names: Vec<String> = lines
        .next()
        .and_then(|l| l.trim().strip_prefix("(["))
        .and_then(|l| l.strip_suffix(".]"))
        .with_context(|| format!("invalid {name} parameters"))?
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let types = split_types(inputs)?;
    ensure!(
        types.len() == names.len(),
        "{name} has {} types for {} parameters",
        types.len(),
        names.len()
    );
    Ok(Signature { types, names })
}

/// The top-level items of a `{...}` type list.
fn split_types(list: &str) -> Result<Vec<String>> {
    let inner = list
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .context("type list must be braced")?;
    let (mut items, mut depth, mut item) = (Vec::new(), 0_i32, String::new());
    for ch in inner.chars() {
        match ch {
            '(' | '{' => depth += 1,
            ')' | '}' => depth -= 1,
            ' ' if depth == 0 => {
                if !item.is_empty() {
                    items.push(std::mem::take(&mut item));
                }
                continue;
            }
            _ => {}
        }
        item.push(ch);
    }
    ensure!(depth == 0, "unbalanced type list");
    if !item.is_empty() {
        items.push(item);
    }
    Ok(items)
}

fn f(x: f32) -> String {
    format!("(const.u32.0x{:08X} u32.bitcast-f32)", x.to_bits())
}

fn op(name: &str) -> String {
    format!("{MEMORY}.{name}")
}

/// A one-thread-per-element kernel family over the arguments `args`, from
/// the shared placement template. `body` binds `result` and `target`.
fn kernel(family: &str, args: &[(&str, &str)], body: &str, write: &str) -> String {
    let names: Vec<String> = args.iter().map(|(n, _)| n.to_string()).collect();
    let types: Vec<String> = args.iter().map(|(_, t)| t.to_string()).collect();
    let mut full = String::new();
    unpack(&mut full, "input", &names);
    full.push_str(body);
    include_str!("../catena/qwen_weight_place.hex")
        .replace("{{FAMILY}}", family)
        .replace("{{ARG}}", &nested_product(&types))
        .replace("{{BODY}}", &full)
        .replace("{{WRITE}}", write)
}

/// Run kernel `family` over `args` into a fresh u64 buffer of `words`,
/// binding it to `result`.
fn launch(s: &mut String, family: &str, args: &[&str], words: u64, result: &str) {
    let names: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    pack(s, &names, &format!("{result}-args"));
    call(
        s,
        &[&c(words as usize)],
        &op("alloc-u64"),
        &format!("{result}-out"),
    );
    call(
        s,
        &[
            &format!("{result}-args"),
            &format!("{result}-out"),
            &c(words as usize),
        ],
        &format!("{family}.run"),
        result,
    );
}

/// `name = progress[field]` and the like.
fn read(s: &mut String, buffer: &str, field: u64, name: &str) {
    call(s, &[buffer, &c(field as usize)], &op("own-read-u64"), name);
}

/// `outputs` of `core.fold.bounded` over `count` (a bound name), from
/// `init` (a name or literal) with the partial body `body`.
fn fold(s: &mut String, count: &str, init: &str, body: &str, outputs: &str) {
    let init = if init.starts_with('(') {
        init.to_owned()
    } else {
        format!("[.{init}]")
    };
    writeln!(
        s,
        "  ({{[.{count}] {init} [.{body}] core.truth}} core.fold.bounded [{outputs}.])"
    )
    .unwrap();
}

/// Bind `finished`: the reply is done and every sample is published once
/// `pcm-len` more bytes are.
fn finished(s: &mut String) {
    read(s, "progress", 1, "frames");
    read(s, "progress", 3, "done");
    read(s, "cursor", 1, "start");
    read(s, "pcm-len", 0, "bytes");
    call(s, &["bytes", &c(2)], &op("u64.div"), "fresh");
    call(s, &["start", "fresh"], &op("u64.add"), "samples");
    call(
        s,
        &["frames", &c(SAMPLES_PER_CODE)],
        &op("u64.mul"),
        "total",
    );
    call(s, &["samples", "total"], &op("u64.equal"), "complete");
    call(s, &["done", &c(1)], &op("u64.equal"), "closed");
    call(s, &["complete", "closed"], "bool.and", "both");
    call(s, &["both", &c(1), &c(0)], &op("select-u64"), "finished");
}

/// The step's small kernels: text tokens, their byte count, the PCM byte
/// count, the new cursor and the control value.
fn small_kernels() -> String {
    let mut out = String::new();

    let mut s = String::new();
    read(&mut s, "progress", 0, "texts");
    read(&mut s, "cursor", 0, "published");
    call(&mut s, &["published", "element"], &op("u64.add"), "index");
    call(&mut s, &["index", "texts"], &op("u64.less"), "valid");
    call(
        &mut s,
        &["valid", "index", &c(0)],
        &op("select-u64"),
        "safe",
    );
    call(&mut s, &["text", "safe"], &op("own-read-u64"), "token");
    call(
        &mut s,
        &["valid", "token", &c(0)],
        &op("select-u64"),
        "result",
    );
    call(&mut s, &["element", &c(0)], &op("u64.add"), "target");
    out.push_str(&kernel(
        &format!("{FAMILY}.text"),
        &[("text", OWN), ("progress", OWN), ("cursor", OWN)],
        &s,
        &op("write-u64"),
    ));

    let mut s = String::new();
    read(&mut s, "progress", 0, "texts");
    read(&mut s, "cursor", 0, "published");
    call(&mut s, &["texts", "published"], &op("u64.sub"), "fresh");
    call(&mut s, &["fresh", &c(8)], &op("u64.mul"), "result");
    call(&mut s, &["element", &c(0)], &op("u64.add"), "target");
    out.push_str(&kernel(
        &format!("{FAMILY}.text-len"),
        &[("progress", OWN), ("cursor", OWN)],
        &s,
        &op("write-u64"),
    ));

    let mut s = String::new();
    read(&mut s, "progress", 1, "frames");
    read(&mut s, "progress", 3, "done");
    read(&mut s, "cursor", 1, "start");
    call(
        &mut s,
        &["frames", &c(SAMPLES_PER_CODE)],
        &op("u64.mul"),
        "total",
    );
    call(
        &mut s,
        &["total", &c(TRIM as usize)],
        &op("u64.less"),
        "short",
    );
    call(
        &mut s,
        &["total", &c(TRIM as usize)],
        &op("u64.sub"),
        "settled",
    );
    call(
        &mut s,
        &["short", &c(0), "settled"],
        &op("select-u64"),
        "held",
    );
    call(&mut s, &["done", &c(1)], &op("u64.equal"), "closed");
    call(
        &mut s,
        &["closed", "total", "held"],
        &op("select-u64"),
        "ready",
    );
    call(&mut s, &["start", "ready"], &op("u64.less"), "behind");
    call(&mut s, &["ready", "start"], &op("u64.sub"), "gap");
    call(
        &mut s,
        &["behind", "gap", &c(0)],
        &op("select-u64"),
        "pending",
    );
    call(
        &mut s,
        &[&c(MAX_SAMPLES as usize), "pending"],
        &op("u64.less"),
        "over",
    );
    call(
        &mut s,
        &["over", &c(MAX_SAMPLES as usize), "pending"],
        &op("select-u64"),
        "count",
    );
    call(&mut s, &["count", &c(2)], &op("u64.mul"), "count-bytes");
    call(&mut s, &["decoding", &c(1)], &op("u64.equal"), "due");
    call(
        &mut s,
        &["due", "count-bytes", &c(0)],
        &op("select-u64"),
        "result",
    );
    call(&mut s, &["element", &c(0)], &op("u64.add"), "target");
    out.push_str(&kernel(
        &format!("{FAMILY}.pcm-len"),
        &[("progress", OWN), ("cursor", OWN), ("decoding", U64)],
        &s,
        &op("write-u64"),
    ));

    let mut s = String::new();
    finished(&mut s);
    read(&mut s, "progress", 0, "texts");
    call(&mut s, &["element", &c(0)], &op("u64.equal"), "first");
    call(&mut s, &["element", &c(1)], &op("u64.equal"), "second");
    call(&mut s, &["element", &c(2)], &op("u64.equal"), "third");
    call(
        &mut s,
        &["third", "finished", &c(0)],
        &op("select-u64"),
        "r2",
    );
    call(
        &mut s,
        &["second", "samples", "r2"],
        &op("select-u64"),
        "r1",
    );
    call(
        &mut s,
        &["first", "texts", "r1"],
        &op("select-u64"),
        "result",
    );
    call(&mut s, &["element", &c(0)], &op("u64.add"), "target");
    out.push_str(&kernel(
        &format!("{FAMILY}.cursor"),
        &[("progress", OWN), ("cursor", OWN), ("pcm-len", OWN)],
        &s,
        &op("write-u64"),
    ));

    let mut s = String::new();
    finished(&mut s);
    call(&mut s, &["finished", &c(0)], &op("u64.add"), "result");
    call(&mut s, &["element", &c(0)], &op("u64.add"), "target");
    out.push_str(&kernel(
        &format!("{FAMILY}.control"),
        &[("progress", OWN), ("cursor", OWN), ("pcm-len", OWN)],
        &s,
        &op("write-u64"),
    ));

    let mut s = String::new();
    call(&mut s, &["codes", "element"], &op("own-read-u64"), "result");
    call(&mut s, &["element", &c(0)], &op("u64.add"), "target");
    out.push_str(&kernel(
        &format!("{FAMILY}.codes"),
        &[("codes", OWN)],
        &s,
        &op("write-u64"),
    ));
    out
}

/// A device fold body over `0..end32` with an f32 accumulator.
fn fold_header(s: &mut String, name: &str, captures: &[(&str, &str)]) {
    let pair = "({({master.index32 u32} :) ({(f32 val) ({(({master.index32 master.end32} prop.Less) |-) (prop.Truth |-)} *)} *)} *)";
    let types: Vec<&str> = captures.iter().map(|(_, t)| *t).collect();
    let names: Vec<&str> = captures.iter().map(|(n, _)| *n).collect();
    writeln!(
        s,
        "(def program {name} : {{{} {pair}}} -> ({{(f32 val) (prop.Truth |-)}} *) =",
        types.join(" ")
    )
    .unwrap();
    writeln!(s, " ([{} pair.]", names.join(" ")).unwrap();
    s.push_str("  ([.pair] *.elim [index rest.])\n");
    s.push_str("  ([.rest] *.elim [acc proofs.])\n");
    s.push_str("  ([.proofs] *.elim [less truth.])\n");
    s.push_str("  ([.less] unsafe.discard unit.elim)\n");
    s.push_str("  ([.index] :.forget stdlib.models.memory.u32.to-u64 [n.])\n");
}

/// Bind `inrow` and `at`, the window index, for spectral row `t0 + j`.
fn row(s: &mut String) {
    call(s, &["t0", "j"], &op("u64.add"), "t");
    call(s, &["t", "t1"], &op("u64.less_equal"), "reached");
    call(s, &["t", "rows"], &op("u64.less"), "decoded");
    call(s, &["reached", "decoded"], "bool.and", "inrow");
    call(s, &["inrow", "t", &c(0)], &op("select-u64"), "safe-row");
    call(s, &["safe-row", &c(HOP as usize)], &op("u64.mul"), "shift");
    call(s, &["q", "shift"], &op("u64.sub"), "offset");
    call(s, &["inrow", "offset", &c(0)], &op("select-u64"), "at");
}

/// The fold bodies of one sample: its windowed inverse DFT terms, as the
/// host's `inverse_spectra` sums them, and its window normalization.
fn sum_kernels() -> String {
    let mut s = String::new();
    let captures = [
        ("spectra", OWN),
        ("window", REF),
        ("t0", U64),
        ("t1", U64),
        ("rows", U64),
        ("q", U64),
    ];
    fold_header(&mut s, &format!("{FAMILY}.idft"), &captures);
    call(&mut s, &["n", &c(BINS as usize)], &op("u64.div"), "j");
    call(&mut s, &["n", &c(BINS as usize)], &op("u64.rem"), "k");
    row(&mut s);
    call(&mut s, &["safe-row", &c(SPECTRUM)], &op("u64.mul"), "base");
    call(&mut s, &["base", "k"], &op("u64.add"), "magnitude-at");
    call(
        &mut s,
        &["magnitude-at", &c(BINS as usize)],
        &op("u64.add"),
        "angle-at",
    );
    call(
        &mut s,
        &["spectra", "magnitude-at"],
        &op("own-read-f32"),
        "log-magnitude",
    );
    call(
        &mut s,
        &["spectra", "angle-at"],
        &op("own-read-f32"),
        "angle",
    );
    call(&mut s, &["k", "at"], &op("u64.mul"), "turns");
    call(
        &mut s,
        &["turns", &c(FFT as usize)],
        &op("u64.rem"),
        "phase",
    );
    call(&mut s, &["phase"], &op("fold-count-u32"), "phase32");
    call(&mut s, &["phase32"], &op("u32.to-f32"), "phase-f");
    call(
        &mut s,
        &["phase-f", &f(std::f32::consts::TAU / FFT as f32)],
        &op("f32.mul"),
        "theta",
    );
    call(&mut s, &["angle", "theta"], &op("f32.add"), "rotated");
    // rope-sincos reduces a nonnegative angle via an unsigned quadrant
    // count. Codec phases can be negative even after rotation. Cosine is
    // even, so reduce the absolute value to keep the polynomial in range.
    call(&mut s, &["rotated", &f(0.0)], &op("f32.less"), "negative");
    call(&mut s, &[&f(0.0), "rotated"], &op("f32.sub"), "negated");
    call(
        &mut s,
        &["negative", "negated", "rotated"],
        &op("select-f32"),
        "absolute",
    );
    call(
        &mut s,
        &["absolute"],
        "stdlib.models.math.rope-sincos",
        "sine cosine",
    );
    call(
        &mut s,
        &["log-magnitude"],
        "stdlib.models.math.exp",
        "magnitude",
    );
    call(&mut s, &["k", &c(0)], &op("u64.equal"), "dc");
    call(
        &mut s,
        &["k", &c((BINS - 1) as usize)],
        &op("u64.equal"),
        "nyquist",
    );
    call(&mut s, &["dc", "nyquist"], "bool.or", "edge");
    call(
        &mut s,
        &["edge", &f(1.0), &f(2.0)],
        &op("select-f32"),
        "weight",
    );
    call(&mut s, &["window", "at"], &op("ref-read-f32"), "w");
    call(&mut s, &["weight", "magnitude"], &op("f32.mul"), "scaled");
    call(&mut s, &["scaled", "cosine"], &op("f32.mul"), "real");
    call(&mut s, &["real", "w"], &op("f32.mul"), "windowed");
    call(
        &mut s,
        &["windowed", &f(1.0 / FFT as f32)],
        &op("f32.mul"),
        "term",
    );
    call(
        &mut s,
        &["inrow", "term", &f(0.0)],
        &op("select-f32"),
        "contribution",
    );
    call(&mut s, &["acc", "contribution"], &op("f32.add"), "sum");
    s.push_str("  ({[.sum] [.truth]} *.intro)\n ))\n\n");

    fold_header(&mut s, &format!("{FAMILY}.norm"), &captures[1..]);
    call(&mut s, &["n", &c(0)], &op("u64.add"), "j");
    row(&mut s);
    call(&mut s, &["window", "at"], &op("ref-read-f32"), "w");
    call(&mut s, &["w", "w"], &op("f32.mul"), "square");
    call(
        &mut s,
        &["inrow", "square", &f(0.0)],
        &op("select-f32"),
        "contribution",
    );
    call(&mut s, &["acc", "contribution"], &op("f32.add"), "sum");
    s.push_str("  ({[.sum] [.truth]} *.intro)\n ))\n\n");
    s
}

/// `x`, clamped to [-1, 1] and scaled by 32767, rounded half away from
/// zero as the WAV writer does, as a 16-bit two's complement pattern in a
/// u64. Adding 1.5 * 2^23 rounds to the nearest even integer in the low
/// mantissa bits; ties are then moved away from zero.
fn to_s16(s: &mut String, x: &str, out: &str) {
    let v = |n: &str| format!("{out}-{n}");
    call(s, &[x, &f(-1.0)], &op("f32.less"), &v("low"));
    call(s, &[&v("low"), &f(-1.0), x], &op("select-f32"), &v("floor"));
    call(s, &[&v("floor"), &f(1.0)], &op("f32.greater"), &v("high"));
    call(
        s,
        &[&v("high"), &f(1.0), &v("floor")],
        &op("select-f32"),
        &v("clamped"),
    );
    call(s, &[&v("clamped"), &f(32767.0)], &op("f32.mul"), &v("y"));
    call(s, &[&v("y"), &f(12_582_912.0)], &op("f32.add"), &v("z"));
    call(s, &[&v("z"), &f(12_582_912.0)], &op("f32.sub"), &v("even"));
    call(s, &[&v("y"), &v("even")], &op("f32.sub"), &v("d"));
    call(s, &[&v("d"), &f(0.5)], &op("f32.less"), &v("below"));
    call(s, &[&v("y"), &f(0.0)], &op("f32.greater"), &v("positive"));
    call(
        s,
        &[&v("below"), &c(0), &c(1)],
        &op("select-u64"),
        &v("tie-up"),
    );
    call(
        s,
        &[&v("positive"), &v("tie-up"), &c(0)],
        &op("select-u64"),
        &v("up"),
    );
    call(s, &[&v("d"), &f(-0.5)], &op("f32.greater"), &v("above"));
    call(s, &[&v("y"), &f(0.0)], &op("f32.less"), &v("negative"));
    call(
        s,
        &[&v("above"), &c(0), &c(1)],
        &op("select-u64"),
        &v("tie-down"),
    );
    call(
        s,
        &[&v("negative"), &v("tie-down"), &c(0)],
        &op("select-u64"),
        &v("down"),
    );
    call(s, &[&v("z")], "stdlib.math.f32_bits", &v("bits32"));
    call(s, &[&v("bits32")], &op("u32.to-u64"), &v("bits"));
    call(
        s,
        &[&v("bits"), &c(0x4B3F_8000)],
        &op("u64.sub"),
        &v("biased"),
    );
    call(s, &[&v("biased"), &v("up")], &op("u64.add"), &v("raised"));
    call(
        s,
        &[&v("raised"), &v("down")],
        &op("u64.sub"),
        &v("rounded"),
    );
    call(
        s,
        &[&v("rounded"), &c(32768)],
        &op("u64.add"),
        &v("wrapped"),
    );
    call(s, &[&v("wrapped"), &c(65536)], &op("u64.rem"), out);
}

/// The PCM kernel: element `e` writes samples `4e..4e + 4` of this step's
/// chunk as one u64 of four little-endian 16-bit samples.
fn pcm_kernel() -> String {
    let mut s = String::new();
    read(&mut s, "cursor", 1, "start");
    read(&mut s, "pcm-len", 0, "bytes");
    call(&mut s, &["bytes", &c(2)], &op("u64.div"), "count");
    read(&mut s, "progress", 1, "frames");
    call(
        &mut s,
        &["frames", &c(ROWS_PER_FRAME as usize)],
        &op("u64.mul"),
        "rows",
    );
    call(&mut s, &["element", &c(4)], &op("u64.mul"), "first");
    let mut word = c(0);
    for lane in 0..4 {
        let v = |n: &str| format!("{n}-{lane}");
        call(&mut s, &["first", &c(lane)], &op("u64.add"), &v("s"));
        call(&mut s, &[&v("s"), "count"], &op("u64.less"), &v("valid"));
        call(&mut s, &["start", &v("s")], &op("u64.add"), &v("p"));
        call(
            &mut s,
            &[&v("p"), &c(TRIM as usize)],
            &op("u64.add"),
            &v("q"),
        );
        call(
            &mut s,
            &[&v("q"), &c(HOP as usize)],
            &op("u64.div"),
            &v("t1"),
        );
        call(
            &mut s,
            &[&c(FFT as usize), &v("q")],
            &op("u64.less_equal"),
            &v("far"),
        );
        call(
            &mut s,
            &[&v("q"), &c(FFT as usize)],
            &op("u64.sub"),
            &v("past"),
        );
        call(
            &mut s,
            &[&v("past"), &c(HOP as usize)],
            &op("u64.div"),
            &v("before"),
        );
        call(&mut s, &[&v("before"), &c(1)], &op("u64.add"), &v("after"));
        call(
            &mut s,
            &[&v("far"), &v("after"), &c(0)],
            &op("select-u64"),
            &v("t0"),
        );
        call(
            &mut s,
            &["spectra", "window", &v("t0"), &v("t1"), "rows", &v("q")],
            &format!("partial.{FAMILY}.idft.6"),
            &v("terms"),
        );
        call(
            &mut s,
            &[
                &format!("({} {MEMORY}.fold-count-u32)", c((OVERLAP * BINS) as usize)),
                "(unit.intro meta.master.end32)",
            ],
            "smolcat.value.named_at",
            &v("term-count"),
        );
        fold(
            &mut s,
            &v("term-count"),
            &f(0.0),
            &v("terms"),
            &format!("{} {}", v("signal"), v("proof-signal")),
        );
        writeln!(s, "  ([.{}] unsafe.discard unit.elim)", v("proof-signal")).unwrap();
        call(
            &mut s,
            &["window", &v("t0"), &v("t1"), "rows", &v("q")],
            &format!("partial.{FAMILY}.norm.5"),
            &v("squares"),
        );
        call(
            &mut s,
            &[
                &format!("({} {MEMORY}.fold-count-u32)", c(OVERLAP as usize)),
                "(unit.intro meta.master.end32)",
            ],
            "smolcat.value.named_at",
            &v("row-count"),
        );
        fold(
            &mut s,
            &v("row-count"),
            &f(0.0),
            &v("squares"),
            &format!("{} {}", v("norm"), v("proof-norm")),
        );
        writeln!(s, "  ([.{}] unsafe.discard unit.elim)", v("proof-norm")).unwrap();
        call(&mut s, &[&v("signal"), &v("norm")], &op("f32.div"), &v("x"));
        to_s16(&mut s, &v("x"), &v("pattern"));
        call(
            &mut s,
            &[&v("valid"), &v("pattern"), &c(0)],
            &op("select-u64"),
            &v("kept"),
        );
        call(
            &mut s,
            &[&v("kept"), &c(1 << (16 * lane))],
            &op("u64.mul"),
            &v("placed"),
        );
        let next = v("word");
        call(&mut s, &[&word, &v("placed")], &op("u64.add"), &next);
        word = next;
    }
    call(&mut s, &[&word, &c(0)], &op("u64.add"), "result");
    call(&mut s, &["element", &c(0)], &op("u64.add"), "target");
    kernel(
        &format!("{FAMILY}.pcm"),
        &[
            ("spectra", OWN),
            ("window", REF),
            ("cursor", OWN),
            ("pcm-len", OWN),
            ("progress", OWN),
        ],
        &s,
        &op("write-u64"),
    )
}

/// The decode branch, a host fold run once on decoding steps and not at
/// all on others: copy the codes of `bound` frames, decode them and write
/// this step's PCM.
fn decode_branch(decode: &Signature) -> String {
    let acc = nested_product(&[OWN.into(), OWN.into()]);
    let pair = format!(
        "({{({{master.index32 u32}} :) ({{{acc} ({{(({{master.index32 master.end32}} prop.Less) |-) (prop.Truth |-)}} *)}} *)}} *)"
    );
    let weights = &decode.names[2..];
    let mut types = vec![U64, OWN, OWN, OWN, REF];
    types.extend(decode.types[2..].iter().map(String::as_str));
    let mut s = String::new();
    writeln!(
        s,
        "(def program {FAMILY}.decode : {{{} {pair}}} -> ({{{acc} (prop.Truth |-)}} *) =",
        types.join(" ")
    )
    .unwrap();
    writeln!(
        s,
        " ([bound progress cursor pcm-len window {} pair.]",
        weights.join(" ")
    )
    .unwrap();
    s.push_str("  ([.pair] *.elim [index rest.])\n");
    s.push_str("  ([.rest] *.elim [acc proofs.])\n");
    s.push_str("  ([.proofs] *.elim [less truth.])\n");
    s.push_str("  ([.less] unsafe.discard unit.elim)\n");
    s.push_str("  ([.index] :.forget stdlib.models.memory.u32.to-u64 [n.])\n");
    unpack(&mut s, "acc", &["codes".into(), "pcm".into()]);
    call(
        &mut s,
        &["bound", &c(CODEBOOKS as usize)],
        &op("u64.mul"),
        "words",
    );
    pack(&mut s, &["codes".into()], "copy-args");
    call(&mut s, &["words"], &op("alloc-u64"), "copy-out");
    call(
        &mut s,
        &["copy-args", "copy-out", "words"],
        &format!("{FAMILY}.codes.run"),
        "copied",
    );
    let mut args = vec!["copied", "bound"];
    args.extend(weights.iter().map(String::as_str));
    call(&mut s, &args, "lfm3-audio.decode", "spectra");
    call(
        &mut s,
        &["copied", "spectra"],
        "stdlib.models.resources.free-bf16-before",
        "decoded",
    );
    pack(
        &mut s,
        &["decoded", "window", "cursor", "pcm-len", "progress"].map(String::from),
        "pcm-args",
    );
    call(
        &mut s,
        &["pcm-args", "pcm", &c((MAX_SAMPLES / 4) as usize)],
        &format!("{FAMILY}.pcm.run"),
        "written",
    );
    call(
        &mut s,
        &["decoded", "written"],
        "stdlib.models.resources.free-bf16-before",
        "published",
    );
    pack(&mut s, &["codes".into(), "published".into()], "next");
    s.push_str("  ({[.next] [.truth]} *.intro)\n ))\n\n");
    s
}

/// The [`STREAM`] entry and its kernels, for a `graph` whose advance is
/// already the internal `advance`, and whose speech decoder is
/// `lfm3-audio.decode`. Its inputs are advance's, with `offset` replaced by
/// the step index `call`, then `every`, the cursor, the window and the
/// decoder's weights. It returns advance's seven state buffers, the new
/// cursor, and the text, PCM and control chunks with their lengths.
pub(super) fn stream_source(graph: &str, advance: &str) -> Result<String> {
    let advance_signature = signature(graph, advance)?;
    let decode = signature(graph, "lfm3-audio.decode")?;
    ensure!(
        decode.names.len() > 2 && decode.names[..2] == ["codes", "frames"],
        "unexpected decode parameters"
    );
    let names = &advance_signature.names;
    ensure!(
        names.len() >= 13 && names[1] == "offset" && names[2] == "steps" && names[3] == "budget",
        "unexpected advance parameters"
    );
    let mut s = String::new();
    s.push_str(&small_kernels());
    s.push_str(&sum_kernels());
    s.push_str(&pcm_kernel());
    s.push_str(&decode_branch(&decode));

    let mut types: Vec<&str> = advance_signature.types.iter().map(String::as_str).collect();
    types.extend([U64, OWN, REF]);
    types.extend(decode.types[2..].iter().map(String::as_str));
    let outputs = vec![OWN; 13].join(" ");
    writeln!(
        s,
        "(def program {STREAM} : {{{}}} -> {{{outputs}}} =",
        types.join(" ")
    )?;
    let mut params: Vec<&str> = names.iter().map(String::as_str).collect();
    params[1] = "call";
    params.extend(["every", "cursor", "window"]);
    params.extend(decode.names[2..].iter().map(String::as_str));
    writeln!(s, " ([{}.]", params.join(" "))?;
    call(&mut s, &["budget", &c(1)], &op("u64.add"), "slots");
    call(&mut s, &["call", "steps"], &op("u64.mul"), "raw");
    call(&mut s, &["slots", "raw"], &op("u64.less"), "past");
    call(
        &mut s,
        &["past", "slots", "raw"],
        &op("select-u64"),
        "offset",
    );
    call(&mut s, &["slots", "offset"], &op("u64.sub"), "left");
    call(&mut s, &["left", "steps"], &op("u64.less"), "short");
    call(
        &mut s,
        &["short", "left", "steps"],
        &op("select-u64"),
        "count",
    );
    let mut args: Vec<&str> = names.iter().map(String::as_str).collect();
    args[2] = "count";
    call(&mut s, &args, advance, "advanced");
    let state = [
        "cache", "history", "hidden", "text", "codes", "seen", "progress",
    ];
    let next: Vec<String> = state.iter().map(|n| format!("next-{n}")).collect();
    unpack(&mut s, "advanced", &next);

    call(&mut s, &["every", &c(0)], &op("u64.equal"), "never");
    call(
        &mut s,
        &["never", &c(1), "every"],
        &op("select-u64"),
        "divisor",
    );
    call(&mut s, &["call", &c(1)], &op("u64.add"), "done-steps");
    call(&mut s, &["done-steps", "divisor"], &op("u64.rem"), "phase");
    call(&mut s, &["phase", &c(0)], &op("u64.equal"), "due");
    call(
        &mut s,
        &["due", &c(1), &c(0)],
        &op("select-u64"),
        "due-count",
    );
    call(
        &mut s,
        &["never", &c(0), "due-count"],
        &op("select-u64"),
        "decoding",
    );
    call(&mut s, &["offset", "count"], &op("u64.add"), "reached");
    call(&mut s, &["budget", "reached"], &op("u64.less"), "over");
    call(
        &mut s,
        &["over", "budget", "reached"],
        &op("select-u64"),
        "bound",
    );

    let text = format!("{FAMILY}.text");
    launch(
        &mut s,
        &text,
        &["next-text", "next-progress", "cursor"],
        MAX_TEXT_BYTES / 8,
        "text-chunk",
    );
    launch(
        &mut s,
        &format!("{FAMILY}.text-len"),
        &["next-progress", "cursor"],
        1,
        "text-len",
    );
    launch(
        &mut s,
        &format!("{FAMILY}.pcm-len"),
        &["next-progress", "cursor", "decoding"],
        1,
        "pcm-len",
    );
    call(
        &mut s,
        &[&c((MAX_SAMPLES / 4) as usize)],
        &op("alloc-u64"),
        "pcm-out",
    );
    pack(
        &mut s,
        &["next-codes".into(), "pcm-out".into()],
        "branch-in",
    );
    let mut captures = vec!["bound", "next-progress", "cursor", "pcm-len", "window"];
    captures.extend(decode.names[2..].iter().map(String::as_str));
    call(
        &mut s,
        &captures,
        &format!("partial.{FAMILY}.decode.{}", captures.len()),
        "branch",
    );
    call(
        &mut s,
        &[
            &format!("([.decoding] {MEMORY}.fold-count-u32)"),
            "(unit.intro meta.master.end32)",
        ],
        "smolcat.value.named_at",
        "decodes",
    );
    fold(
        &mut s,
        "decodes",
        "branch-in",
        "branch",
        "branch-out proof-branch",
    );
    s.push_str("  ([.proof-branch] unsafe.discard unit.elim)\n");
    unpack(&mut s, "branch-out", &["kept-codes".into(), "pcm".into()]);
    launch(
        &mut s,
        &format!("{FAMILY}.control"),
        &["next-progress", "cursor", "pcm-len"],
        1,
        "control",
    );
    launch(
        &mut s,
        &format!("{FAMILY}.cursor"),
        &["next-progress", "cursor", "pcm-len"],
        4,
        "advanced-cursor",
    );
    call(
        &mut s,
        &["cursor", "advanced-cursor"],
        "stdlib.models.resources.free-bf16-before",
        "next-cursor",
    );
    let returned = [
        "next-cache",
        "next-history",
        "next-hidden",
        "next-text",
        "kept-codes",
        "next-seen",
        "next-progress",
        "next-cursor",
        "text-chunk",
        "text-len",
        "pcm",
        "pcm-len",
        "control",
    ]
    .map(|n| format!("[.{n}]"));
    writeln!(s, "  {{{}}}\n ))", returned.join(" "))?;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{catena, qwen::fused::append_hex};
    use catena_lang::codegen::GpuDialect;

    /// Stand-ins with the real signatures, so the stream entry compiles
    /// in seconds: advance passes its state through and decode returns
    /// zeroed spectra.
    fn stubs() -> Result<String> {
        let hex = include_str!("../catena/lfm3_audio.hex");
        let mut s = String::new();
        for (name, internal) in [
            ("lfm3-audio.advance", "stdlib.lfm3-audio.advance"),
            ("lfm3-audio.decode", "lfm3-audio.decode"),
        ] {
            let real = signature(hex, name)?;
            let line = hex
                .lines()
                .find(|l| l.starts_with(&format!("(def program {name} :")))
                .context("missing entry")?;
            let inputs = line
                .split(" -> ")
                .next()
                .and_then(|l| l.split(" : ").nth(1))
                .context("invalid signature")?;
            if name.ends_with("advance") {
                let nested = nested_product(&vec![OWN.to_owned(); 7]);
                writeln!(s, "(def program {internal} : {inputs} -> {nested} =")?;
                writeln!(s, " ([{}.]", real.names.join(" "))?;
                pack(&mut s, &real.names[6..13], "state");
                s.push_str("  [.state]\n ))\n\n");
            } else {
                writeln!(s, "(def program {internal} : {inputs} -> {OWN} =")?;
                writeln!(s, " ([{}.]", real.names.join(" "))?;
                call(
                    &mut s,
                    &["frames", &c(ROWS_PER_FRAME as usize * SPECTRUM)],
                    &op("u64.mul"),
                    "floats",
                );
                call(&mut s, &["floats"], &op("alloc-f32"), "spectra");
                s.push_str("  [.spectra]\n ))\n\n");
            }
        }
        Ok(s)
    }

    #[test]
    fn idft_reduces_negative_phases_before_unsigned_quadrant_selection() {
        // Evaluate the emitted scalar operations up to rope-sincos. A
        // negative angle beyond a quadrant used to reach it unchanged.
        let source = sum_kernels().replace(&f(0.0), "[.zero]");
        let (_, phase) = source.split_once("[rotated.])").unwrap();
        for rotated in [-9.25_f32, -2.0, -0.0, 0.5, 7.75] {
            let mut values = std::collections::HashMap::from([("rotated", rotated), ("zero", 0.)]);
            let mut lines = phase.trim().lines();
            let angle = loop {
                let line = lines.next().unwrap();
                let fields: Vec<_> = line
                    .split([' ', '(', ')', '{', '}', '[', ']'])
                    .filter(|s| !s.is_empty())
                    .map(|s| s.trim_matches('.'))
                    .collect();
                match fields.as_slice() {
                    [a, b, name, out] if *name == op("f32.less") => {
                        values.insert(out, u8::from(values[a] < values[b]) as f32);
                    }
                    [a, b, name, out] if *name == op("f32.sub") => {
                        values.insert(out, values[a] - values[b]);
                    }
                    [test, yes, no, name, out] if *name == op("select-f32") => {
                        values.insert(out, values[if values[test] != 0. { yes } else { no }]);
                    }
                    [angle, "stdlib.models.math.rope-sincos", ..] => break values[angle],
                    _ => panic!("unexpected phase instruction: {line}"),
                }
            };
            assert_eq!(angle, rotated.abs());
        }
    }

    #[test]
    fn stream_entry_takes_advance_inputs_then_its_own() -> Result<()> {
        let stubs = stubs()?;
        let source = stream_source(&stubs, "stdlib.lfm3-audio.advance")?;
        let stream = signature(&source, STREAM)?;
        let advance = signature(&stubs, "stdlib.lfm3-audio.advance")?;
        let decode = signature(&stubs, "lfm3-audio.decode")?;
        let n = advance.names.len();
        assert_eq!(stream.types[..n], advance.types[..]);
        assert_eq!(stream.names[1], "call");
        assert_eq!(stream.names[n..n + 3], ["every", "cursor", "window"]);
        assert_eq!(stream.types[n + 3..], decode.types[2..]);
        Ok(())
    }

    #[test]
    fn stream_entry_compiles_for_both_dialects() -> Result<()> {
        let stubs = stubs()?;
        let mut source = include_str!("../catena/memory.hex").to_owned();
        for shared in [
            include_str!("../catena/numeric.hex"),
            include_str!("../catena/resources.hex"),
        ] {
            append_hex(&mut source, shared);
        }
        append_hex(&mut source, &stubs);
        append_hex(
            &mut source,
            &stream_source(&stubs, "stdlib.lfm3-audio.advance")?,
        );
        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            let source = source.clone();
            let module = std::thread::Builder::new()
                .stack_size(1 << 30)
                .spawn(move || catena::compile_sources(catena::runtime_sources(&source), dialect))?
                .join()
                .map_err(|_| anyhow::anyhow!("{dialect:?} compiler panicked"))?
                .with_context(|| format!("{dialect:?}"))?;
            assert!(
                module.functions.iter().any(|f| f.source_name == STREAM),
                "{dialect:?} has no {STREAM}"
            );
        }
        Ok(())
    }

    #[test]
    fn type_lists_split_at_the_top_level() -> Result<()> {
        assert_eq!(
            split_types("{((cap.own mem) val) (u64 val) ({A B} *)}")?,
            ["((cap.own mem) val)", "(u64 val)", "({A B} *)"]
        );
        Ok(())
    }
}
