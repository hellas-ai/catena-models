//! Model source generation and the single compiler integration boundary.
use crate::spec::ModelConfig;
use anyhow::Result;
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum KernelKind {
    Reference,
    #[default]
    Fused,
}
/// Matrix arithmetic for prefill and the weight representation used by native NVFP4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum PrefillDtype {
    #[default]
    Bf16,
    Fp8,
    Nvfp4,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceOptions {
    pub kernels: KernelKind,
    pub wmma_prefill: bool,
    pub prefill_dtype: PrefillDtype,
}
impl Default for InferenceOptions {
    fn default() -> Self {
        Self {
            kernels: KernelKind::default(),
            wmma_prefill: false,
            prefill_dtype: PrefillDtype::default(),
        }
    }
}
impl InferenceOptions {
    pub const fn with_prefill_dtype(mut self, dtype: PrefillDtype) -> Self {
        self.prefill_dtype = dtype;
        self
    }
    pub const fn with_kernels(mut self, kernels: KernelKind) -> Self {
        self.kernels = kernels;
        self
    }
    pub const fn with_wmma_prefill(mut self, enabled: bool) -> Self {
        self.wmma_prefill = enabled;
        self
    }
}
/// Default compiler primitives and core helpers.
pub fn core_sources() -> impl Iterator<Item = &'static str> {
    catena_lang::stdlib::core_sources()
}
pub fn runtime_sources(model: &str) -> impl Iterator<Item = &str> {
    core_sources().map(|s| -> &str { s }).chain([model])
}
/// The complete program `compile_sources` builds from `sources` for
/// `dialect`: the sources plus the dialect's tile helpers, pruned to what the
/// exported programs reach.
pub fn program_sources<'a>(
    sources: impl IntoIterator<Item = &'a str>,
    dialect: catena_lang::runtime::GpuDialect,
) -> Result<metacat::theory::RawTheorySet> {
    let raw =
        metacat::theory::RawTheorySet::from_texts(sources.into_iter().chain(tile_texts(dialect)))?;
    prepare_sources(raw)
}
fn tile_texts(dialect: catena_lang::runtime::GpuDialect) -> [&'static str; 2] {
    [
        include_str!("catena/qwen35_tile.hex"),
        match dialect {
            catena_lang::runtime::GpuDialect::Cuda => include_str!("catena/qwen35_tile_cuda.hex"),
            catena_lang::runtime::GpuDialect::Hip => include_str!("catena/qwen35_tile_hip.hex"),
        },
    ]
}
/// Compile source texts through the persistent compiler module cache.
/// The cache includes this adapter's source-pruning policy and saves the full ABI.
pub fn compile_sources<'a>(
    sources: impl IntoIterator<Item = &'a str>,
    dialect: catena_lang::runtime::GpuDialect,
) -> Result<catena_lang::runtime::RuntimeModule> {
    use catena_lang::{codegen::CodegenKind, runtime::ModuleCache};
    let started = std::time::Instant::now();
    let sources = sources.into_iter().collect::<Vec<_>>();
    let build = || -> Result<_> {
        let raw = program_sources(sources.iter().copied(), dialect)?;
        let report = &mut catena_lang::report::CompileReport::new(raw);
        Ok(catena_lang::compile::compile(
            report,
            CodegenKind::Default,
            dialect,
        )?)
    };
    let module = match ModuleCache::from_sources(&sources, CodegenKind::Default, dialect) {
        Some(cache) => tile_texts(dialect)
            .into_iter()
            .fold(
                cache.with_context(include_str!("catena.rs")),
                |cache, tile| cache.with_context(tile),
            )
            .get_or_compile(build)?,
        None => build()?,
    };
    if std::env::var_os("CATENA_COMPILE_TIMINGS").is_some() {
        eprintln!(
            "[compile] Hex module ready in {:.3}s",
            started.elapsed().as_secs_f64()
        );
    }
    // Preserve diagnostics on cache hits as well as uncached builds.
    if let Some(path) = std::env::var_os("CATENA_QWEN3_CPP") {
        std::fs::write(path, &module.source)?;
    }
    Ok(module)
}
pub(crate) fn load_runtime<'a>(
    sources: impl IntoIterator<Item = &'a str>,
    dialect: catena_lang::runtime::GpuDialect,
) -> Result<(
    catena_lang::runtime::Runtime,
    catena_lang::runtime::Artifact,
)> {
    let module = compile_sources(sources, dialect)?;
    let mut runtime = catena_lang::runtime::Runtime::new(dialect)?;
    let artifact = runtime.load(module)?;
    Ok((runtime, artifact))
}
pub fn generated_model_source_for(config: &ModelConfig) -> Result<String> {
    generated_model_source_for_options(config, InferenceOptions::default())
}
pub fn generated_model_source_for_options(
    config: &ModelConfig,
    options: InferenceOptions,
) -> Result<String> {
    if config.architecture == crate::spec::ModelArchitecture::Lfm3 {
        crate::lfm3::source(config, options)
    } else {
        crate::qwen::source(config, options)
    }
}
/// The text program with its `qwen3.multimodal` entry for image prompts.
pub(crate) fn generated_multimodal_source(
    config: &ModelConfig,
    options: InferenceOptions,
) -> Result<String> {
    if config.architecture == crate::spec::ModelArchitecture::Lfm3 {
        crate::lfm3::multimodal_source(config, options)
    } else {
        crate::qwen::multimodal_source(config, options)
    }
}
/// Keep primitive declarations and exported programs, following callback dependencies.
pub fn prepare_sources(
    raw: metacat::theory::RawTheorySet,
) -> Result<metacat::theory::RawTheorySet> {
    use std::collections::BTreeSet;
    let mut raw = raw.with_extensions()?;
    let program = raw
        .theories
        .get_mut(&"program".parse().unwrap())
        .ok_or_else(|| anyhow::anyhow!("missing program theory"))?;
    let available = program
        .arrows
        .keys()
        .map(|n| n.as_str().to_owned())
        .collect::<BTreeSet<_>>();
    // Qwen4 imports Qwen3.5 as a kernel library. Its text session exports
    // are the only roots, so unused Qwen3.5 entrypoints stay out of the module.
    let qwen4_text = available.contains("stdlib.qwen4.layer.fold");
    let mut pending = program
        .arrows
        .iter()
        .filter_map(|(name, arrow)| {
            let name = name.as_str();
            let export = if qwen4_text {
                matches!(name, "qwen3" | "qwen3.init" | "qwen3.copy-buffer" | "qwen3.copy-buffer-16"
                        | "qwen3.mm-insert-image" | "qwen4.image-embedding")
            } else {
                !name.starts_with("stdlib.")
            };
            (!name.starts_with("meta.") && (arrow.definition.is_none() || export))
                .then(|| name.to_owned())
        })
        .collect::<Vec<_>>();
    let mut used = BTreeSet::new();
    while let Some(name) = pending.pop() {
        if !used.insert(name.clone()) {
            continue;
        }
        let Some(arrow) = program.arrows.get(&name.parse().unwrap()) else {
            continue;
        };
        for expr in [&arrow.type_maps.0, &arrow.type_maps.1]
            .into_iter()
            .chain(arrow.definition.iter())
        {
            for token in expr
                .to_string()
                .split(|c: char| c.is_whitespace() || "(){}[]^".contains(c))
            {
                let token = token.strip_prefix("name.").unwrap_or(token);
                let token = token
                    .strip_prefix("partial.")
                    .and_then(|s| s.rsplit_once('.'))
                    .filter(|(_, n)| n.parse::<usize>().is_ok())
                    .map_or(token, |(s, _)| s);
                if available.contains(token) {
                    pending.push(token.to_owned());
                }
            }
        }
    }
    program.arrows.retain(|n, _| used.contains(n.as_str()));
    Ok(raw)
}

pub(crate) fn rope_frequency_program(config: &ModelConfig) -> String {
    let half_dim = config.rope_dimension_count / 2;
    let mut source = String::new();
    writeln!(
        source,
        "# Exact F32 values of {}^(-2 * pair / {}), computed once by the host.",
        config.rope_theta, config.rope_dimension_count
    )
    .unwrap();
    source.push_str("(def program qwen3.rope-frequency : (u64 val) -> (f32 val) =\n  ([pair.]\n");
    for pair in 0..half_dim {
        let exponent = (2 * pair) as f32 / config.rope_dimension_count as f32;
        let frequency = config.rope_theta.powf(-exponent);
        writeln!(
            source,
            "    (const.u32.0x{:08X} u32.bitcast-f32 [frequency-{pair:02}.])",
            frequency.to_bits()
        )
        .unwrap();
    }
    if half_dim == 1 {
        source.push_str("    [.frequency-00]\n");
    } else {
        for pair in 0..half_dim - 1 {
            writeln!(source, "    (const.u64.0x{pair:016X} [pair-{pair:02}.])").unwrap();
            writeln!(
                source,
                "    ([.pair pair-{pair:02}] stdlib.models.memory.u64.equal [is-pair-{pair:02}.])"
            )
            .unwrap();
        }
        for pair in (0..half_dim - 1).rev() {
            let fallback = if pair + 1 == half_dim - 1 {
                format!("frequency-{:02}", pair + 1)
            } else {
                format!("selected-{:02}", pair + 1)
            };
            writeln!(
                source,
                "    ([.is-pair-{pair:02} frequency-{pair:02} {fallback}] stdlib.models.memory.select-f32 [selected-{pair:02}.])"
            )
            .unwrap();
        }
        source.push_str("    [.selected-00]\n");
    }
    source.push_str("  )\n)");
    source
}

/// Select shared helper families without importing another architecture's graphs.
pub(crate) fn definitions(source: &str, prefixes: &[&str]) -> String {
    let mut out = String::new();
    for (start, _) in source.match_indices("(def program ") {
        let tail = &source[start + 13..];
        let name = tail.split_whitespace().next().unwrap();
        if !prefixes.iter().any(|p| {
            p.strip_suffix(':')
                .map_or_else(|| name.starts_with(p), |exact| name == exact)
        }) {
            continue;
        }
        let mut depth = 0;
        for (i, ch) in source[start..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => (),
            }
            if depth == 0 {
                out.push_str(&source[start..start + i + 1]);
                out.push('\n');
                break;
            }
        }
    }
    out
}

pub(crate) fn rename_programs(
    source: &str,
    mapping: &std::collections::BTreeMap<String, String>,
) -> String {
    fn token<'a>(s: &'a str, m: &'a std::collections::BTreeMap<String, String>) -> String {
        if let Some(n) = m.get(s) {
            return n.clone();
        }
        if let Some(s) = s.strip_prefix("name.") {
            if let Some(n) = m.get(s) {
                return format!("name.{n}");
            }
        }
        if let Some(s) = s.strip_prefix("partial.") {
            if let Some((name, n)) = s.rsplit_once('.') {
                if let Some(name) = m.get(name) {
                    return format!("partial.{name}.{n}");
                }
            }
        }
        s.to_owned()
    }
    let mut out = String::new();
    let mut start = 0;
    for (i, c) in source.char_indices() {
        if c.is_whitespace() || "(){}[]".contains(c) {
            out += &token(&source[start..i], mapping);
            out.push(c);
            start = i + c.len_utf8();
        }
    }
    out += &token(&source[start..], mapping);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_pair_helper_compiles_on_both_dialects() -> Result<()> {
        use catena_lang::runtime::GpuDialect;

        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            let module = compile_sources(
                core_sources().chain([
                    include_str!("catena/memory.hex"),
                    include_str!("catena/numeric.hex"),
                    "(def program test-pair : {(bf16x2 val) (bf16x2 val) (f32 val)} -> (f32 val) = (stdlib.models.math.dot-pair-f32))",
                ]),
                dialect,
            )?;
            assert!(!module.source.contains("catena_bf16_dot"));
            assert!(!module.source.contains("__dmul_rn"));
        }
        Ok(())
    }

    #[test]
    fn shared_helpers_prune_and_keep_callback_dependencies() -> Result<()> {
        let cooperative = include_str!("catena/cooperative.hex");
        let start = cooperative
            .find("(def program stdlib.models.coop.reduce-add :")
            .unwrap();
        let end = cooperative[start + 1..].find("(def program ").unwrap() + start + 1;
        // Export the real reduction body to exercise its partial callbacks.
        let reduction = cooperative[start..end].replacen(
            "(def program stdlib.models.coop.reduce-add :",
            "(def program test-reduce :",
            1,
        );
        let raw = metacat::theory::RawTheorySet::from_texts(
            core_sources().map(|s| -> &str { s }).chain([
                include_str!("catena/memory.hex"),
                include_str!("catena/numeric.hex"),
                include_str!("catena/resources.hex"),
                cooperative,
                &reduction,
                "(def program test-math : (f32 val) -> (f32 val) = (stdlib.models.math.silu))",
            ]),
        )?;
        let raw = prepare_sources(raw)?;
        let programs = &raw.theories[&"program".parse().unwrap()].arrows;
        for name in [
            "test-math",
            "test-reduce",
            "stdlib.models.math.silu",
            "stdlib.models.math.exp",
            "stdlib.models.math.exp-scale",
            "stdlib.models.memory.select-f32.yes",
            "stdlib.models.memory.select-f32.no",
            "stdlib.models.coop.reduce-add-stage.master-fold-u32",
            "stdlib.models.coop.reduce-add-write.master-fold-u32",
        ] {
            assert!(programs.contains_key(&name.parse().unwrap()), "lost {name}");
        }
        for name in [
            "stdlib.models.math.sqrt",
            "stdlib.models.math.softplus",
            "stdlib.models.coop.reduce-max",
            "stdlib.models.resources.free-bf16-before",
        ] {
            assert!(
                !programs.contains_key(&name.parse().unwrap()),
                "retained {name}"
            );
        }
        Ok(())
    }
}
