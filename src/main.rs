use std::{
    fs::File,
    io::{self, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use catena_models::{
    catena::{InferenceOptions, KernelKind, PrefillDtype, generated_model_source_for_options},
    hfhub::{
        HubCheckpoint, download_mmproj, download_model_for_images, download_model_with_layer_limit,
    },
    model::Model,
    vision::{PreparedMultimodalPrompt, VisionModel},
};
use clap::{CommandFactory, FromArgMatches, Parser};

mod server;

#[derive(Debug, Parser)]
#[command(about = "Qwen and LFM3 generation and decisions with native Catena GPU execution")]
struct Args {
    /// Serve Chat Completions/Responses or System One decisions, depending on model.
    #[arg(long, conflicts_with_all = ["prompt", "image", "bench", "generate_entrypoint", "ignore_eos", "max_new_tokens", "systemone"])]
    serve: bool,

    #[command(flatten)]
    server: server::ServeOptions,
    /// Hex kernel implementation (reference is available for Qwen3 dense).
    #[arg(long, value_enum, default_value_t = KernelKind::Fused)]
    kernels: KernelKind,

    /// Use native matrix-core prefill on HIP or CUDA (enabled by default).
    #[arg(long, default_value_t = true, action = clap::ArgAction::SetTrue, conflicts_with = "no_wmma_prefill")]
    wmma_prefill: bool,

    /// Qwen and LFM3 prefill arithmetic. NVFP4 also accelerates low-precision decode on CUDA SM120a.
    #[arg(long, value_enum, default_value_t = PrefillDtype::Bf16)]
    prefill_dtype: PrefillDtype,

    /// Load the first N transformer layers from GGUF or Qwen3.5/Qwen4 safetensors.
    #[arg(long, value_parser = parse_positive_usize, conflicts_with = "systemone")]
    num_layers: Option<usize>,

    /// Use SIMT prefill instead of WMMA.
    #[arg(long, conflicts_with = "wmma_prefill")]
    no_wmma_prefill: bool,

    /// Text prefix, or user-message text when images are supplied.
    #[arg(long, required_unless_present_any = ["generate_entrypoint", "bench", "image", "serve", "systemone"])]
    prompt: Option<String>,

    /// Read a System One JSON request from a file, or - for stdin; print JSON.
    #[arg(long, value_name = "REQUEST", conflicts_with_all = ["prompt", "image", "bench", "generate_entrypoint", "ignore_eos", "max_new_tokens", "serve"])]
    systemone: Option<PathBuf>,

    /// Write the generated model-specific Hex source under target/, then exit.
    #[arg(long, conflicts_with = "prompt")]
    generate_entrypoint: bool,

    /// Run llama-style prompt-processing and token-generation benchmarks.
    #[arg(long, conflicts_with = "generate_entrypoint")]
    bench: bool,

    /// Prompt-processing token count used by --bench; zero skips this test.
    #[arg(long, default_value_t = 512)]
    pp: usize,

    /// Token-generation count used by --bench; zero skips this test.
    #[arg(long, default_value_t = 128)]
    tg: usize,

    /// Prompt context used for warmed decode benchmarking.
    #[arg(long, default_value_t = 1, value_parser = parse_positive_usize)]
    tg_context: usize,

    /// Number of measured runs per enabled benchmark test.
    #[arg(long, default_value_t = 1, value_parser = parse_positive_usize)]
    bench_runs: usize,

    /// Hugging Face model as owner/repo[:variant].
    #[arg(
        long,
        value_name = "MODEL",
        default_value = "unsloth/Qwen3.6-35B-A3B-GGUF:BF16"
    )]
    model: String,

    /// Still images, in order, preceding the text in one user message.
    #[arg(long, value_name = "PATH", conflicts_with_all = ["bench", "generate_entrypoint"])]
    image: Vec<PathBuf>,

    /// Optional HF repository for the companion projector (defaults to --model).
    #[arg(long, value_name = "MODEL", requires = "image")]
    mmproj_model: Option<String>,

    /// Override the projector's maximum resized image pixel area.
    #[arg(long, value_parser = parse_positive_usize, requires = "image")]
    image_max_pixels: Option<usize>,

    /// Maximum number of tokens to generate.
    #[arg(short = 'n', long, default_value_t = 20)]
    max_new_tokens: usize,

    /// Continue through EOS to produce a fixed-length benchmark.
    #[arg(long)]
    ignore_eos: bool,
}

impl Args {
    fn wmma_prefill_enabled(&self) -> bool {
        self.wmma_prefill && !self.no_wmma_prefill
    }
}

fn inference_options(args: &Args) -> Result<InferenceOptions> {
    ensure!(
        args.prefill_dtype == PrefillDtype::Bf16 || args.wmma_prefill_enabled(),
        "FP8 and NVFP4 require matrix-core prefill; remove --no-wmma-prefill"
    );
    Ok(InferenceOptions::default()
        .with_kernels(args.kernels)
        .with_wmma_prefill(args.wmma_prefill_enabled())
        .with_prefill_dtype(args.prefill_dtype))
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(io::stderr)
        .init();
    let matches = Args::command().get_matches();
    let args = Args::from_arg_matches(&matches)?;
    let options = inference_options(&args)?;
    ensure!(
        args.num_layers.is_none() || !args.server.tts_only(),
        "--num-layers requires an LLM"
    );
    if args.server.tts_only() {
        return server::run(args.server, None, options);
    }
    let checkpoint = if args.image.is_empty() {
        download_model_with_layer_limit(&args.model, args.num_layers)?
    } else {
        download_model_for_images(&args.model, args.num_layers)?
    };
    match &checkpoint {
        HubCheckpoint::Gguf(gguf) | HubCheckpoint::GgufPrefix { gguf, .. } => eprintln!(
            "selected {} GGUF file(s) from the Hugging Face cache",
            gguf.files.len()
        ),
        HubCheckpoint::Safetensors { path, .. } => eprintln!(
            "selected {} from the Hugging Face cache",
            path.file_name().unwrap_or_default().to_string_lossy()
        ),
    }
    if args.serve {
        return server::run(args.server, Some((args.model, checkpoint)), options);
    }
    if let Some(path) = &args.systemone {
        let gguf = checkpoint
            .gguf_path()
            .context("System One requires a GGUF checkpoint")?;
        let bytes = if path == std::path::Path::new("-") {
            use std::io::Read;
            let mut bytes = Vec::new();
            io::stdin().read_to_end(&mut bytes)?;
            bytes
        } else {
            std::fs::read(path)?
        };
        let request = catena_models::systemone::Request::parse(serde_json::from_slice(&bytes)?)?;
        let projector = if request.has_images() {
            Some(download_mmproj(&args.model)?)
        } else {
            None
        };
        let runner = catena_models::systemone::Runner::load(
            gguf,
            projector.as_deref(),
            options,
            usize::MAX,
            args.model,
        )?;
        println!("{}", runner.run(&request)?);
        return Ok(());
    }
    if !args.generate_entrypoint
        && let Some(gguf) = checkpoint.gguf_path()
        && catena_models::systemone::Metadata::read(gguf)?.is_some()
    {
        anyhow::bail!("this is a decision model; use --systemone REQUEST.json or --serve");
    }
    if args.generate_entrypoint {
        let config = checkpoint.config()?;
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/catena");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join("generated-qwen3.hex");
        std::fs::write(&path, generated_model_source_for_options(&config, options)?)?;
        println!("generated {}", path.display());
        return Ok(());
    }
    if args.bench {
        ensure!(
            args.pp > 0 || args.tg > 0,
            "at least one of --pp or --tg must be non-zero"
        );
        let load_started = Instant::now();
        let model = Model::load_checkpoint_with_options(&checkpoint, options)?;
        eprintln!(
            "loaded Catena runtime and weights in {:.2?}",
            load_started.elapsed()
        );
        let full_num_layers = if args.num_layers.is_some() {
            checkpoint.full_num_layers()?
        } else {
            model.config().num_layers
        };
        return run_benchmark(
            &model,
            full_num_layers,
            args.pp,
            args.tg,
            args.tg_context,
            args.bench_runs,
        );
    }

    let prompt = args.prompt.as_deref().unwrap_or_default();
    let tokenizer = checkpoint.tokenizer()?;
    let mut tokens = tokenizer.encode(prompt)?;
    ensure!(
        !tokens.is_empty() || !args.image.is_empty(),
        "the prompt encoded to an empty token prefix"
    );

    let projector = if !args.image.is_empty() && checkpoint.gguf_path().is_some() {
        let config = checkpoint.config()?;
        ensure!(
            config.is_qwen35()
                || config.qwen4.is_some()
                || config.architecture == catena_models::spec::ModelArchitecture::Lfm3,
            "image inputs require a Qwen3.5, Qwen4, or LFM3 model"
        );
        let path = download_mmproj(args.mmproj_model.as_deref().unwrap_or(&args.model))?;
        let vision_config = catena_models::vision::VisionConfig::from_gguf(&path)?;
        ensure!(
            (vision_config.kind == catena_models::vision::VisionKind::Lfm3)
                == (config.architecture == catena_models::spec::ModelArchitecture::Lfm3),
            "projector family does not match language model"
        );
        ensure!(
            vision_config.output_size == config.hidden_size,
            "projector output width does not match language model"
        );
        Some(path)
    } else {
        None
    };
    let load_started = Instant::now();
    if !args.image.is_empty() && projector.is_none() {
        ensure!(
            args.mmproj_model.is_none(),
            "safetensors use their embedded vision projector"
        );
    }
    let model = if !args.image.is_empty() {
        Model::load_checkpoint_with_multimodal_options(&checkpoint, options)?
    } else {
        Model::load_checkpoint_with_options(&checkpoint, options)?
    };
    let is_eos = |token| {
        model.config().eos_token_id == Some(token)
            || model
                .config()
                .qwen4
                .as_ref()
                .is_some_and(|q| q.stop_token_ids.contains(&token))
    };
    eprintln!(
        "loaded Catena runtime and weights in {:.2?}",
        load_started.elapsed()
    );
    let multimodal = if !args.image.is_empty() {
        let vision = if let Some(path) = projector {
            VisionModel::load_gguf(&path, model.gpu_dialect(), args.image_max_pixels)?
        } else {
            let HubCheckpoint::Safetensors { path, config } = &checkpoint else {
                anyhow::bail!("image inputs require a vision checkpoint");
            };
            if config.lfm3.is_some() {
                VisionModel::load_lfm3_safetensors(
                    path,
                    model.gpu_dialect(),
                    args.image_max_pixels,
                )?
            } else {
                VisionModel::load_qwen_safetensors(
                    path,
                    model.gpu_dialect(),
                    args.image_max_pixels,
                )?
            }
        };
        let images = args
            .image
            .iter()
            .map(|path| vision.encode_image(path))
            .collect::<Result<Vec<_>>>()?;
        let prepared = if model.config().qwen4.is_some()
            || matches!(&checkpoint, HubCheckpoint::Safetensors { config, .. } if config.lfm3.is_none())
        {
            PreparedMultimodalPrompt::qwen_chat(&tokenizer, prompt, images)?
        } else {
            PreparedMultimodalPrompt::new(&tokenizer, prompt, images)?
        };
        tokens = prepared.tokens().to_vec();
        Some(prepared)
    } else {
        None
    };
    if let Some(fifo_path) = std::env::var_os("CATENA_QWEN3_PROFILE_FIFO") {
        let pid_path = std::env::var_os("CATENA_QWEN3_PROFILE_PID_FILE").ok_or_else(|| {
            anyhow::anyhow!(
                "CATENA_QWEN3_PROFILE_PID_FILE is required with CATENA_QWEN3_PROFILE_FIFO"
            )
        })?;
        // This path is explicitly enabled only by the local profiling script.
        // Permit its sibling rocprofv3 process to attach under Yama ptrace_scope.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::prctl(libc::PR_SET_PTRACER, libc::PR_SET_PTRACER_ANY, 0, 0, 0);
        }
        std::fs::write(&pid_path, std::process::id().to_string())?;
        eprintln!(
            "weights ready; waiting for profiler handshake on {} (PID {})",
            PathBuf::from(&fifo_path).display(),
            std::process::id()
        );
        // Opening the FIFO blocks until the script has started rocprofv3. A
        // one-byte read then provides an explicit release signal.
        let mut fifo = File::open(&fifo_path)?;
        let mut release = [0_u8; 1];
        std::io::Read::read_exact(&mut fifo, &mut release)?;
        eprintln!("profiler handshake complete; starting inference");
    }
    if let Some(delay) = std::env::var_os("CATENA_QWEN3_START_DELAY_SECS") {
        let seconds = delay
            .to_string_lossy()
            .parse::<u64>()
            .map_err(|error| anyhow::anyhow!("invalid CATENA_QWEN3_START_DELAY_SECS: {error}"))?;
        // Permit a sibling rocprofv3 process to attach on Linux systems with
        // Yama ptrace_scope enabled. This path is opt-in via the delay variable.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::prctl(libc::PR_SET_PTRACER, libc::PR_SET_PTRACER_ANY, 0, 0, 0);
        }
        eprintln!(
            "waiting {seconds}s before inference for profiler attachment (PID {})",
            std::process::id()
        );
        std::thread::sleep(std::time::Duration::from_secs(seconds));
    }

    let mut stdout = io::stdout().lock();
    let mut decode_stream = tokenizer.decode_stream(true);
    if multimodal.is_some() {
        writeln!(stdout, "{prompt}")?;
    } else {
        for &token in &tokens {
            if let Some(chunk) = decode_stream
                .step(u32::try_from(token)?)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?
            {
                write!(stdout, "{chunk}")?;
            }
        }
    }
    stdout.flush()?;

    if args.max_new_tokens == 0 {
        writeln!(stdout)?;
        return Ok(());
    }

    let capacity = tokens
        .len()
        .checked_add(args.max_new_tokens)
        .ok_or_else(|| anyhow::anyhow!("generation capacity overflowed"))?;
    let mut session = model.session(capacity)?;
    let generation_started = Instant::now();
    let prompt_started = Instant::now();
    let mut next_token = if let Some(prepared) = &multimodal {
        session.prefill_multimodal_next_token(prepared)?
    } else {
        session.prefill_next_token(&tokens)?
    };
    let prompt_elapsed = prompt_started.elapsed();
    let mut eval_elapsed = std::time::Duration::ZERO;
    let mut generated = 0_usize;
    for index in 0..args.max_new_tokens {
        let token = if index == 0 {
            next_token
        } else {
            let eval_started = Instant::now();
            next_token = session.decode_next_token(next_token)?;
            eval_elapsed += eval_started.elapsed();
            next_token
        };
        tokens.push(token);
        generated += 1;
        if let Some(chunk) = decode_stream
            .step(u32::try_from(token)?)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?
        {
            write!(stdout, "{chunk}")?;
            stdout.flush()?;
        }
        if is_eos(token) && !args.ignore_eos {
            break;
        }
    }
    writeln!(stdout)?;
    stdout.flush()?;
    let elapsed = generation_started.elapsed();
    let tokens_per_second = if elapsed.is_zero() {
        f64::INFINITY
    } else {
        generated as f64 / elapsed.as_secs_f64()
    };
    let prompt_tokens_per_second =
        tokens.len().saturating_sub(generated) as f64 / prompt_elapsed.as_secs_f64();
    let eval_tokens = generated.saturating_sub(1);
    let eval_tokens_per_second = if eval_elapsed.is_zero() {
        f64::INFINITY
    } else {
        eval_tokens as f64 / eval_elapsed.as_secs_f64()
    };
    eprintln!(
        "prompt eval: {} token(s) in {prompt_elapsed:.2?} ({prompt_tokens_per_second:.2} tok/s)",
        tokens.len().saturating_sub(generated)
    );
    eprintln!(
        "cached eval: {eval_tokens} token(s) in {eval_elapsed:.2?} ({eval_tokens_per_second:.2} tok/s)"
    );
    eprintln!("generated {generated} token(s) in {elapsed:.2?} ({tokens_per_second:.2} tok/s)");
    Ok(())
}

fn parse_positive_usize(value: &str) -> std::result::Result<usize, String> {
    let value = value
        .parse::<usize>()
        .map_err(|error| format!("invalid positive integer: {error}"))?;
    if value == 0 {
        Err("value must be greater than zero".into())
    } else {
        Ok(value)
    }
}

#[derive(Debug, Clone)]
struct BenchRow {
    test: String,
    mean_tokens_per_second: f64,
    stddev_tokens_per_second: Option<f64>,
}

fn run_benchmark(
    model: &Model,
    full_num_layers: usize,
    pp: usize,
    tg: usize,
    tg_context: usize,
    runs: usize,
) -> Result<()> {
    let mut rows = Vec::with_capacity(2);
    if pp > 0 {
        let tokens = synthetic_tokens(pp, model.config().vocabulary_size);
        let mut samples = Vec::with_capacity(runs);
        for _ in 0..runs {
            let mut session = model.session(pp)?;
            let started = Instant::now();
            session.prefill_next_token(&tokens)?;
            samples.push((pp, started.elapsed()));
        }
        let (mean, stddev) = tokens_per_second_stats(&samples);
        rows.push(BenchRow {
            test: format!("pp{pp}"),
            mean_tokens_per_second: mean,
            stddev_tokens_per_second: stddev,
        });
    }
    if tg > 0 {
        let total = tg_context
            .checked_add(tg)
            .and_then(|n| n.checked_add(2))
            .ok_or_else(|| anyhow::anyhow!("benchmark capacity overflow"))?;
        let tokens = synthetic_tokens(total, model.config().vocabulary_size);
        let mut samples = Vec::with_capacity(runs);
        for _ in 0..runs {
            let mut session = model.session(total)?;
            session.prefill_next_token(&tokens[..tg_context])?;
            for &token in &tokens[tg_context..tg_context + 2] {
                session.decode_next_token(token)?;
            }
            let started = Instant::now();
            for &token in &tokens[tg_context + 2..] {
                session.decode_next_token(token)?;
            }
            samples.push((tg, started.elapsed()));
        }
        let (mean, stddev) = tokens_per_second_stats(&samples);
        rows.push(BenchRow {
            test: format!("tg{tg}/ctx{tg_context}"),
            mean_tokens_per_second: mean,
            stddev_tokens_per_second: stddev,
        });
    }
    print_benchmark_table(model, full_num_layers, &rows);
    Ok(())
}

fn synthetic_tokens(count: usize, vocabulary_size: usize) -> Vec<u64> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state % vocabulary_size as u64
        })
        .collect()
}

fn tokens_per_second_stats(samples: &[(usize, Duration)]) -> (f64, Option<f64>) {
    let rates = samples
        .iter()
        .map(|(tokens, elapsed)| *tokens as f64 / elapsed.as_secs_f64())
        .collect::<Vec<_>>();
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    let stddev = (rates.len() > 1).then(|| {
        let variance =
            rates.iter().map(|rate| (rate - mean).powi(2)).sum::<f64>() / (rates.len() - 1) as f64;
        variance.sqrt()
    });
    (mean, stddev)
}

fn print_benchmark_table(model: &Model, full_num_layers: usize, rows: &[BenchRow]) {
    let num_layers = model.config().num_layers;
    let name = if num_layers != full_num_layers {
        format!("{} (layers: {num_layers})", model.display_name())
    } else {
        model.display_name().to_owned()
    };
    let model_width = 40_usize.max(name.chars().count());
    println!(
        "| {:model_width$} | {:10} | {:10} | {:>15} | {:>20} |",
        "model", "size", "params", "test", "t/s"
    );
    println!(
        "| {} | {} | {} | {} | {} |",
        "-".repeat(model_width),
        "-".repeat(10),
        "-".repeat(10),
        "-".repeat(15),
        "-".repeat(20)
    );
    let size = format_byte_size(model.weight_byte_len());
    let params = format_parameter_count(model.parameter_count());
    for row in rows {
        let rate = row.stddev_tokens_per_second.map_or_else(
            || format!("{:.2}", row.mean_tokens_per_second),
            |stddev| format!("{:.2} ± {stddev:.2}", row.mean_tokens_per_second),
        );
        println!(
            "| {:model_width$} | {:>10} | {:>10} | {:>15} | {:>20} |",
            name, size, params, row.test, rate
        );
    }
}

fn format_byte_size(bytes: usize) -> String {
    const GIB: f64 = (1_u64 << 30) as f64;
    const MIB: f64 = (1_u64 << 20) as f64;
    if bytes >= 1 << 30 {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else {
        format!("{:.2} MiB", bytes as f64 / MIB)
    }
}

fn format_parameter_count(parameters: usize) -> String {
    if parameters >= 1_000_000_000 {
        format!("{:.2} B", parameters as f64 / 1_000_000_000.0)
    } else {
        format!("{:.2} M", parameters as f64 / 1_000_000.0)
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    #[test]
    fn layer_count_cli_is_optional_and_positive() {
        assert!(
            Args::try_parse_from(["app", "--prompt", "hi"])
                .unwrap()
                .num_layers
                .is_none()
        );
        assert_eq!(
            Args::try_parse_from(["app", "--prompt", "hi", "--num-layers", "4"])
                .unwrap()
                .num_layers,
            Some(4)
        );
        for n in ["0", "-1", "abc"] {
            assert!(Args::try_parse_from(["app", "--prompt", "hi", "--num-layers", n]).is_err());
        }
        assert!(
            Args::try_parse_from([
                "app",
                "--prompt",
                "hi",
                "--num-layers",
                "4",
                "--image",
                "a.png"
            ])
            .is_ok()
        );
        assert!(
            Args::try_parse_from(["app", "--systemone", "a.json", "--num-layers", "4"]).is_err()
        );
        for mode in ["--bench", "--generate-entrypoint", "--serve"] {
            assert!(Args::try_parse_from(["app", mode, "--num-layers", "4"]).is_ok());
        }
    }

    #[test]
    fn default_model_in_cli_and_server() {
        for args in [vec!["app", "--prompt", "hi"], vec!["app", "--serve"]] {
            let args = Args::try_parse_from(args).unwrap();
            assert!(args.wmma_prefill_enabled());
            assert_eq!(args.model, "unsloth/Qwen3.6-35B-A3B-GGUF:BF16");
        }
        assert_eq!(
            Args::try_parse_from(["app", "--serve", "--model", "custom"])
                .unwrap()
                .model,
            "custom"
        );
    }
    #[test]
    fn prefill_dtype_is_explicit_and_defaults_to_bf16() {
        let default = Args::try_parse_from(["app", "--prompt", "hi"]).unwrap();
        assert_eq!(
            inference_options(&default).unwrap().prefill_dtype,
            PrefillDtype::Bf16
        );
        for (name, dtype) in [
            ("bf16", PrefillDtype::Bf16),
            ("fp8", PrefillDtype::Fp8),
            ("nvfp4", PrefillDtype::Nvfp4),
        ] {
            let args =
                Args::try_parse_from(["app", "--prompt", "hi", "--prefill-dtype", name]).unwrap();
            assert_eq!(inference_options(&args).unwrap().prefill_dtype, dtype);
        }
        assert!(
            Args::try_parse_from(["app", "--prompt", "hi", "--prefill-dtype", "fp16"]).is_err()
        );
        assert!(
            Args::try_parse_from([
                "app",
                "--prompt",
                "hi",
                "--prefill-dtype",
                "fp8",
                "--no-fp8-attention"
            ])
            .is_err()
        );
        let incompatible = Args::try_parse_from([
            "app",
            "--prompt",
            "hi",
            "--prefill-dtype",
            "fp8",
            "--no-wmma-prefill",
        ])
        .unwrap();
        assert!(inference_options(&incompatible).is_err());
    }

    #[test]
    fn wmma_prefill_can_be_explicitly_enabled_or_disabled() {
        for mode in [vec!["--prompt", "hi"], vec!["--serve"]] {
            for (flag, enabled) in [("--wmma-prefill", true), ("--no-wmma-prefill", false)] {
                let mut argv = vec!["app"];
                argv.extend(mode.clone());
                argv.push(flag);
                assert_eq!(
                    Args::try_parse_from(argv).unwrap().wmma_prefill_enabled(),
                    enabled
                );
            }
        }
        assert!(
            Args::try_parse_from(["app", "--serve", "--wmma-prefill", "--no-wmma-prefill"])
                .is_err()
        );
    }
    #[test]
    fn serving_and_existing_modes() {
        for args in [
            vec!["app", "--model", "test", "--serve"],
            vec!["app", "--model", "test", "--systemone", "-"],
            vec!["app", "--model", "test", "--prompt", "hi"],
            vec!["app", "--model", "test", "--bench"],
            vec!["app", "--model", "test", "--generate-entrypoint"],
        ] {
            assert!(Args::try_parse_from(args).is_ok());
        }
        for extra in [
            vec!["--systemone", "request.json"],
            vec!["--prompt", "hi"],
            vec!["--bench"],
            vec!["--generate-entrypoint"],
            vec!["--image", "a.png"],
            vec!["--max-new-tokens", "5"],
            vec!["--ignore-eos"],
        ] {
            let mut args = vec!["app", "--model", "test", "--serve"];
            args.extend(extra);
            assert!(Args::try_parse_from(args).is_err());
        }
        assert!(
            Args::try_parse_from(["app", "--model", "test", "--prompt", "hi", "--port", "1234"])
                .is_err()
        );
    }

    #[test]
    fn tts_only_requires_serving_without_a_chat_model() {
        let args =
            Args::try_parse_from(["app", "--serve", "--tts-only", "--port", "9000"]).unwrap();
        assert!(args.server.tts_only());
        assert!(Args::try_parse_from(["app", "--tts-only"]).is_err());
        assert!(
            Args::try_parse_from(["app", "--serve", "--tts-only", "--model", "some/model"])
                .is_err()
        );
    }

    #[test]
    fn prefix_cache_defaults_on_and_can_be_disabled_for_serving() {
        assert!(Args::try_parse_from(["app", "--serve", "--no-prefix-cache"]).is_ok());
        assert!(Args::try_parse_from(["app", "--prompt", "hi", "--no-prefix-cache"]).is_err());
    }
}
