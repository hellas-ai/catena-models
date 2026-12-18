# Catena inference

Native Catena GPU inference for Qwen3 dense, Qwen3.5/3.6 dense and MoE,
Qwen4 MoE, LFM3 text and images, Qwen3.5 images, Whisper ASR, Flux2 Klein, and MMS English TTS.
All applications use one compiler backend and explicit Hex GPU kernels.

Model selection uses Hugging Face names. The Hub client manages downloads,
shards, revisions, and caches. `HF_TOKEN`, `HF_HOME`, and `HF_HUB_CACHE` retain
their normal meanings. The text loader prefers GGUF and supports dense Qwen3,
dense Qwen3.5, Qwen3.5/3.6 MoE, and Qwen4 MoE safetensors when the
repository has no model GGUF. Safetensors
checkpoints can be a single file or an indexed set of shards. LLM image inputs
require a GGUF model and companion projector. BF16 and F32 GGUF weights retain
their native storage.
Qwen3/3.5 dynamic FP8 safetensors use BF16 by default. On CUDA SM89+ GPUs,
`--prefill-dtype fp8` additionally retains native E4M3 weights and block scales
for prefill projections and attention. Decode keeps its BF16 weights.
Qwen3.5/3.6 MoE also supports FP8 prefill for routed and shared experts; BF16
MoE checkpoints are quantized to E4M3 at load time when FP8 is selected.
Compressed-tensors checkpoints with NVFP4 group scales and per-channel FP8
weights are converted at load time for BF16 inference.

## GPU selection

HIP is the default. Set `CATENA_GPU_DIALECT=cuda` to use CUDA for any application,
including Qwen images, Flux, Whisper, and MMS TTS:

```bash
CATENA_GPU_DIALECT=cuda cargo run -r -- \
  --model unsloth/Qwen3.5-0.8B-GGUF:BF16 --prompt 'Gravity is'
CATENA_GPU_DIALECT=cuda cargo run -r --bin whisper-asr -- speech.wav
```

Set `CATENA_WEIGHT_PLACEMENT=device` to upload weights to GPU memory, including
on integrated GPUs. The default `auto` maps eligible weights when the active
HIP or CUDA device reports integrated memory and supports host registration.
Discrete GPUs, unknown devices, and unsupported mappings use device uploads.

## Qwen text and images

If `--model` is omitted, CLI and server modes use
`unsloth/Qwen3.6-35B-A3B-GGUF:BF16`.

```bash
cargo run -r -- --model unsloth/Qwen3.5-2B-GGUF:BF16 --prompt 'Gravity is'
cargo run -r -- --model unsloth/Qwen3.5-0.8B --prompt 'Gravity is'
cargo run -r -- --model unsloth/Qwen3-0.6B --prompt 'Gravity is'
cargo run -r -- --model unsloth/Qwen3-0.6B-FP8 --prompt 'Gravity is'
cargo run -r -- --model unsloth/Qwen3.6-35B-A3B-GGUF:BF16 --prompt 'Gravity is'
cargo run -r -- --model Qwen/Qwen3.6-35B-A3B --prompt 'Gravity is'
cargo run -r -- --model Qwen/Qwen3.6-35B-A3B-FP8 --prompt 'Gravity is'
cargo run -r -- --model unsloth/Qwen3.6-35B-A3B-NVFP4-Fast --prompt 'Gravity is'
cargo run -r -- --model unsloth/Qwen3.5-0.8B-GGUF:BF16 \
  --image photo.jpg --prompt 'Describe this image.'
cargo run -r -- --model Qwen/Qwen3.5-0.8B \
  --image photo.jpg --prompt 'Describe this image.'
cargo run -r -- --model Qwen/Qwen4-35B-A3B --num-layers 10 \
  --image photo.jpg --prompt 'Describe this image.'
```

Qwen4-35B-A3B uses the Hub BF16 safetensors checkpoint for text and still images.
On integrated GPUs that support host registration, the default loader maps
eligible weights into GPU-accessible host memory.
The 38.15 GiB n-gram table stays in pageable host mappings and each batch
uploads only the rows it uses. The 10-layer prefix exercises DeltaNet,
per-layer n-gram embeddings, sparse-attention layers, and MoE. Omit
`--num-layers` to run all 40 text layers.

On NVIDIA SM120 with CUDA 12.8 or later, select NVFP4 for routed and shared
expert projections in both prefill and decode. The loader keeps expert weights
packed, and the kernels quantize their inputs to NVFP4 on the GPU. Attention
and other nonexpert projections use BF16.

```bash
CATENA_GPU_DIALECT=cuda cargo run -r -- \
  --model unsloth/Qwen3.6-35B-A3B-NVFP4-Fast --prefill-dtype nvfp4 --prompt 'Gravity is'
```

Use `--serve` to keep a Qwen model loaded and expose text Chat Completions and
Responses APIs, including streaming, reasoning output, and client-executed tools:

```bash
cargo run -r -- --model unsloth/Qwen3.5-0.8B-GGUF:BF16 --serve --port 8000
cargo run -r -- --model unsloth/Qwen3-0.6B --serve --ctx-size 4096
```

See [serving and coding-client setup](SERVING.md) for remote binding,
authentication, request limits, tool calls, protocol logging with
`RUST_LOG=catena_models::server::protocol=debug`, and the supported API subset.

Select FP8 prefill explicitly on supported NVIDIA hardware:

```bash
CATENA_GPU_DIALECT=cuda cargo run -r -- \
  --model unsloth/Qwen3-0.6B-FP8 --prefill-dtype fp8 --prompt 'Gravity is'
```

`--prefill-dtype bf16` selects the existing kernels and is the default. FP8
supports Qwen3 dense and Qwen3.5/3.6 dense or MoE safetensors with dynamic
activation quantization, E4M3 weights, and 128×128 weight blocks with `weight_scale_inv`. An explicit
`quant_type: "float"` is accepted. Dense projection widths must be divisible by
128; MoE projections pad partial tiles.
The option assumes a suitable CUDA toolkit and SM89+ hardware; it does not query
hardware capabilities. FP8 modules compile for SM89 with forward-compatible PTX.
All batched prefill uses fused FP8 QK and probability–value attention with FP32
online softmax. Supported attention head sizes are 32, 64, 128, and 256; unsupported
sizes fail when FP8 is selected. Attention follows the prefill dtype directly.
Qwen3 Q/K normalization and full-head RoPE use a warp preparation kernel.
Qwen3 batches below 64 tokens use primary and residual E4M3 operands to preserve
attention precision, with all products still computed by FP8 MMA.
Qwen3.5 preserves partial RoPE and its sigmoid attention output gate. Its linear
attention uses FP8 QKV, Z, output, and MLP projections; recurrent state updates,
small alpha/beta projections, convolution, and gated normalization retain their
existing arithmetic. Qwen3.5 currently requires 128-wide linear key heads.
KV storage and decode remain BF16, and normalization and softmax reductions
remain FP32. The vocabulary projection and single-token calls retain their
existing arithmetic. Dense mixed checkpoints retain BF16 execution for unquantized
projection matrices. MoE quantizes these matrices once at load time, uses grouped
FP8 MMA for routed and shared gate/up/down projections, and retains the existing
FP32 router, top-k selection, and expert combine arithmetic. FP8 cannot be combined
with `--no-wmma-prefill`, GGUF, HIP, or image inputs. The extra native weights increase GPU memory usage because
both formats are retained.

The small BF16 MoE checkpoint can exercise this path without loading the 35B model:

```bash
CATENA_GPU_DIALECT=cuda cargo run -r -- \
  --model tiny-random/qwen3.6-moe --prefill-dtype fp8 --prompt 'Gravity is'
```

For a Qwen3.5 checkpoint with dynamic blockwise FP8 weights:

```bash
CATENA_GPU_DIALECT=cuda cargo run -r -- \
  --model surogate/Qwen3.5-0.8B-FP8 --prefill-dtype fp8 --prompt 'Gravity is'
```

The Qwen CLI and server enable matrix-core prefill by default for Qwen3 dense
and Qwen3.5/3.6. Use `--no-wmma-prefill` to select SIMT explicitly. Qwen3 uses
matrix cores for batched projections and causal attention, and retains its
single-token decode kernels.

On RDNA3 HIP and NVIDIA sm_80+ CUDA GPUs, prefill uses tiled attention and BF16
matrix-core projections. CUDA uses native `mma.sync` instructions; HIP uses WMMA.
Dense models also use WMMA gate/up/down FFN projections; MoE models use grouped
expert projections. DeltaNet's QKV, Z, alpha, and beta input projections use WMMA
during prefill; token decode and the vocabulary projection retain SIMT arithmetic.
Dense HIP prefill selects larger block projections and an eight-lane DeltaNet
scan; small or unaligned input shapes and CUDA retain the existing projection fallback.
Dense vocabulary selection uses the shared parallel argmax helper. MoE kernel
selection is unchanged. See [dense performance measurements](QWEN35_DENSE_PERFORMANCE.md).
WMMA changes accumulation order and can change logits and generated tokens.
Set `CATENA_WMMA_COMPONENTS=safe` to use the exact tiled attention variant and,
for MoE, exact experts. Dense FFNs retain SIMT arithmetic in this safe selection.
See [prefill measurements](PREFILL_BENCHMARKS.md) for numerical checks and
component ablations. The model graph and reduction loops share Hex code; small
CUDA/HIP Hex helpers select native fragment loads, MMA operations, and output coordinates.
`CATENA_WMMA_EMULATE=1` remains a HIP arithmetic diagnostic.

GPU model exponentials outside fused FP8 attention use the shared
`stdlib.models.math.exp` Hex implementation,
including DeltaNet decay and BF16 online attention. FP8 attention uses CUDA’s
fast FP32 exponential for softmax. The shared implementation uses fixed F32 arithmetic,
nearest-even subnormal rounding, and canonical F32 NaNs; its accuracy target is
at most 1 ULP with round-to-nearest arithmetic and FMA contraction disabled.
This changes results previously produced by native `expf` or the older Hex
approximation. Packed-dot arithmetic and host preprocessing still require
separate work for complete cross-platform bitwise agreement.

Shared Hex helpers live under `stdlib.models.math`, `stdlib.models.memory`,
`stdlib.models.resources`, and `stdlib.models.coop`. The `stdlib.` prefix keeps
these helpers private and lets source pruning retain only reachable definitions.

The `:variant` suffix selects an unambiguous checkpoint, including split BF16
checkpoints. GGUF image projectors come from the same repository or an explicit
`--mmproj-model`. Qwen3.5/3.6 and Qwen4 vision-capable safetensors use the
checkpoint's embedded vision tower, image processor, and chat template with
BF16 prefill. Multiple `--image` arguments preserve their order.
`--image-max-pixels` limits resized image area.

The Rust source renderers live under `src/qwen`; shared and model-specific Hex
kernels live under `src/catena`. Hex owns allocation, scheduling, layer execution,
cache updates, and generation. Rust passes opaque model-owned session state
through the `qwen3.init` and text/image entrypoints. BF16 cache boundaries and
F32 recurrent workspace are preserved.

[Image handling](docs/qwen35-images.md),
[kernel details and historical measurements](docs/qwen-kernels.md), and
[prefill measurements](PREFILL_BENCHMARKS.md).

## LFM3 text and images

The BF16 text checkpoint uses the same CLI and chat server:

```bash
cargo run -r -- --model LiquidAI/LFM3-1.7B-GGUF:BF16 --prompt 'The capital of France is' -n 32
cargo run -r -- --model LiquidAI/LFM3-1.7B-GGUF:BF16 --serve --ctx-size 4096 --port 8000
```

HIP WMMA and CUDA `mma.sync` accelerate batched text and vision projections,
feed-forward layers, and tiled attention.
Set `CATENA_GPU_DIALECT=cuda` for NVIDIA sm_80+ GPUs, including the VL model.
Single-token BF16 decode
uses portable F32 reductions, without packed BF16 dot instructions. Use
`--no-wmma-prefill` for the SIMT comparison path. The model reads layer types,
sliding windows, RoPE factors, tokenizer, and chat template from GGUF. Sessions
retain convolution history and attention caches across appended prompts and
checkpoint/resume. The `lfm3` binary supports Audio and Omni. CUDA compilation
is checked offline.

The official LFM3 text and VL FP8 and NVFP4 safetensors default to BF16
inference. On CUDA, select the matching `--prefill-dtype` to use native
low-precision matrix instructions. FP8 uses E4M3 for batched feed-forward
and attention projections on SM89 or newer and keeps BF16 copies of those weights
for single-token decode. NVFP4 uses packed ModelOpt feed-forward weights during
prefill and decode on Blackwell SM120 with CUDA 12.8 or later. Both modes use
BF16 operands for attention score and value products, and BF16 storage for the
KV caches and VL vision weights.

```bash
CATENA_GPU_DIALECT=cuda cargo run -r -- --model LiquidAI/LFM3-1.7B-FP8 --prefill-dtype fp8 --prompt 'The capital of France is' -n 16
CATENA_GPU_DIALECT=cuda cargo run -r -- --model LiquidAI/LFM3-1.7B-NVFP4 --prefill-dtype nvfp4 --prompt 'The capital of France is' -n 16
CATENA_GPU_DIALECT=cuda cargo run -r -- --model LiquidAI/LFM3-VL-2B-FP8 --prefill-dtype fp8 --image cats.jpg --prompt 'How many cats are shown?'
CATENA_GPU_DIALECT=cuda cargo run -r -- --model LiquidAI/LFM3-VL-2B-NVFP4 --prefill-dtype nvfp4 --image cats.jpg --prompt 'How many cats are shown?'
```

The CLI takes a raw text prefix; server requests use the embedded chat template,
including its BOS token and optional thinking. The server's existing greedy
sampling policy applies.

For still-image understanding, use the VL checkpoint and the existing image options:

```bash
cargo run -r -- --model LiquidAI/LFM3-VL-2B-GGUF:BF16 \
  --image photo.jpg --prompt 'Describe this image.' -n 128
```

The companion BF16 projector downloads automatically. Multiple `--image` arguments
preserve image order; `--image-max-pixels` can reduce vision encoding cost.
The CLI and `PreparedMultimodalPrompt` API use the checkpoint's image chat template.
See [LFM3 image support](LFM3_VISION.md) for implementation and validation details.

The LFM3-based `LiquidAI/d1-2B-GGUF:BF16` decision model supports `--systemone
request.json` (or `-` for stdin) and `/v1/systemone` in server mode, including
still images. See [System One decisions](SYSTEMONE.md) for the API and examples.

To run the focused checkpoint/compiler and GPU checks, set `LFM3_GGUF` to the
cached BF16 file and run `cargo test -r --test lfm3 -- --ignored --nocapture`.

## Benchmarks and validation

```bash
cargo run -r -- --model unsloth/Qwen3.6-35B-A3B-GGUF:BF16 \
  --bench --pp 0 --tg 128 --tg-context 32 --bench-runs 5
cargo test --all-targets
```

For prefix-only testing on a small GPU, `--num-layers N` retains the first N
transformer layers of a supported text GGUF or **Qwen3.5 or Qwen4
safetensors** checkpoint. The original embedding and output head stay in place,
along with the final normalization or Qwen4 hyper-connection mixer. For example, Qwen3.5-0.8B has 24 layers:

```bash
cargo run -r -- \
  --model unsloth/Qwen3.6-35B-A3B-GGUF:BF16 --num-layers 4 --bench
CATENA_GPU_DIALECT=cuda cargo run -r -- \
  --model Qwen/Qwen3.5-0.8B --num-layers 4 --bench --pp 128 --tg 8
CATENA_GPU_DIALECT=cuda cargo run -r -- \
  --model Qwen/Qwen3.5-0.8B --num-layers 1 --prompt 'Gravity is'
CATENA_GPU_DIALECT=cuda cargo run -r -- \
  --model surogate/Qwen3.5-0.8B-FP8 --num-layers 4 --prefill-dtype fp8 \
  --bench --pp 128 --tg 8
CATENA_GPU_DIALECT=cuda cargo run -r -- \
  --model Qwen/Qwen3.6-35B-A3B-FP8 --num-layers 4 --bench
```

Counts 1 through the model’s full layer count work, including prefixes with only
linear attention. Omit the option for the full model. The limit also applies to `--generate-entrypoint`
and text serving. Benchmark tables show the layer count for partial runs and
report weight bytes and parameter count for all runs. Image requests with a layer
limit require Qwen safetensors and retain the full vision tower. System One
requires the full model. Dense FP8 still requires a compatible native FP8 checkpoint.
The default BF16 execution path expands FP8 checkpoint weights to BF16. For
Qwen3.6-35B-A3B-FP8, four layers exceed an 8 GiB GPU's memory during weight
preparation; use three layers on that GPU.

GGUF resolves the complete shard set and prepares only the retained tensors
for partial runs. With a mixed-format repository, a layer limit without a variant
selects safetensors. Use an explicit GGUF variant to select GGUF.
Indexed safetensors checkpoints fetch and open only shards containing retained tensors.
Unused layers are never converted, quantized, GPU-pinned, or uploaded. Shared
shards and single-file checkpoints download in full; only their metadata and
retained tensor payloads are accessed by the loader. OS reads and mappings work
at page granularity. Cached configuration/index files remain unchanged, so a
later full-model load downloads any missing shards normally. Embedding/head
memory remains a fixed cost, and generated text from a shortened model is not
expected to be meaningful.

The layer-prefix CUDA checks compare the selected model with independently
cropped safetensors checkpoints, including prefill, chunking, and forced decode:

```bash
CATENA_GPU_DIALECT=cuda cargo test -r --test qwen35_layer_limit \
  -- --ignored --nocapture --test-threads=1
```

The default tests need no GPU or model downloads. Run the example applications
above and below to exercise model compilation and GPU execution.

External-reference checks are ignored by default. For Qwen images, set
`QWEN35_REFERENCE` to a reference directory and `QWEN35_MODEL` to an HF model
selector; optionally set `QWEN35_MMPROJ_MODEL` for a separate projector repository.
The native inference check requires a supported HIP or CUDA GPU; the tokenizer
check requires no GPU.

```bash
cargo test -r --test qwen35_images -- --ignored --nocapture
```

For Flux, set `FLUX_TEST_REFERENCE` to a reference dump directory and
`FLUX_TEST_DUMP` to an output directory. This check requires a HIP or CUDA GPU
and the model weights, and enforces VAE accuracy; transformer error is diagnostic only.

```bash
cargo test -r --lib flux::kernel_tests::cached_components_match_reference -- --ignored --nocapture
```

Explicitly invoked reference checks fail if required inputs or hardware are
unavailable.

The shared compiler adapter caches generated GPU C++ and its complete public ABI
before native compilation. Repeated Qwen loads skip Hex parsing, checking and
closure conversion. Cache keys include ordered source contents, compiler and
stdlib changes (including uncommitted edits), backend, GPU dialect, and the
adapter's source-pruning policy. Native GPU compilation still runs on each load.
[Compilation measurements](COMPILATION_BENCHMARKS.md) compare kernel deduplication
and cache reuse.

`CATENA_COMPILE_TIMINGS=1` reports module-cache hits/misses and Hex compilation
time. `CATENA_HEX_CACHE=0` disables the module cache; `CATENA_GPU_CACHE=0` also
disables it. Override its directory with `CATENA_GPU_CACHE_DIR` (entries go under
`hex/`); the default is `$XDG_CACHE_HOME/catena/gpu/hex`, falling back to
`$HOME/.cache/catena/gpu/hex`. Invalid entries are rebuilt, and unavailable caches
fall back to normal compilation.

`CATENA_QWEN3_CPP` optionally exports generated C++ for diagnostics.
`--generate-entrypoint` exports Qwen Hex without initializing a GPU.

## Whisper ASR

```bash
cargo run -r --bin whisper-asr -- speech.wav
cargo run -r --bin whisper-asr -- --model openai/whisper-small speech.wav
```

Whisper accepts 16 kHz WAV input up to 30 seconds and defaults to Whisper small.
Its model, kernels, cache updates, and bounded generation use the same compiler
adapter as the other applications. `--language`, `--max-new-tokens`, `--timings`,
and `--dump-dir` control transcription and diagnostics. `--inspect`,
`--features-only`, and `--generate-entrypoint PATH` support offline inspection.

[Whisper validation](docs/whisper-asr.md).

## Flux2 Klein

```bash
cargo run -r --bin flux2-klein -- \
  --prompt 'A red fox sitting in a snowy forest' --output fox.png
```

The default model is `black-forest-labs/FLUX.2-klein-4B`. Use
`--model black-forest-labs/FLUX.2-klein-9B` for the 9B variant. Both single-file
and sharded transformer checkpoints are supported; model dimensions come from
`config.json`.

Flux uses native BF16 matrix cores on gfx11 HIP and sm_80+ CUDA GPUs. Set
`CATENA_GPU_DIALECT=cuda` for CUDA; HIP remains the default. The text encoder and
transformer use tiled projections and fused attention. The VAE uses tiled
convolutions, projections, and 512-channel attention, with F32 accumulation,
normalization, residuals, and RGB output. CUDA kernels compile offline with
nvcc; CUDA execution and performance have not yet been verified on hardware.
See [WMMA implementation and measurements](FLUX_WMMA.md).
`--width`, `--height`, `--steps`, `--seed`, and `--noise` control generation.
`--dump-dir` exports intermediate tensors and `--startup-timings` reports startup
costs. `--generate-entrypoint DIR` exports the three complete Hex stage assets.
Compile exported assets through this repository's compiler adapter, which supplies
Catena's core library and the selected HIP/CUDA tile helpers. Regenerate WMMA kernels
with `python3 tools/generate-flux-wmma-linear.py` and
`python3 tools/generate-flux-wmma-attention.py`; VAE kernels use
`python3 tools/generate-flux-vae-wmma.py` and
`python3 tools/generate-flux-vae-attention.py`. The linear generator also emits
the VAE's F32-interface projections. Timings separate VAE decode, RGB
readback, and PNG conversion/write.

## MiniMax H3

```bash
cargo run -r --bin minimax-h3 -- \
  --prompt "A cat watches snow fall outside a window." --output output.mp4
```

The example resolves the official `MiniMaxAI/MiniMax-H3` components through
Hugging Face Hub. The Qwen3-VL text encoder uses the prompt verbatim and
returns the BF16 hidden state after layer 50, before the final normalization.
It streams one layer at a time and releases its GPU resources before FL2VA
denoising begins.

Use `--conditioning conditioning.safetensors` to skip the text encoder.
The file contains BF16 `prompt_embeds` shaped `[1, T, 5120]` and I64
`text_token_tags` shaped `[T]`, with tag `1` for each text token.

Hex runs joint video and audio denoising followed by both VAE decoders. On HIP,
the denoiser maps its BF16 checkpoint shards once per request. The video VAE
prepares its weights once for all spatial tiles and temporal windows in the
video. Each window also shares its input projections across spatial tiles.
If preparing either component fails, it streams weights by block.
The denoiser batches its timestep and AdaLN projections in groups of up to
64 evaluations. Its D128 joint attention uses 64-query, 32-key matrix-core
tiles. The video VAE uses 64-wide BF16 matrix-core attention.
FFmpeg with `libx264` and AAC support writes 24 fps video and 32 kHz stereo
audio. Select CUDA with `CATENA_GPU_DIALECT=cuda`. The first run compiles and
caches the Hex GPU modules it uses.

Defaults are 512×288, 124 frames, 50 schedule points, and seed 42. The CLI
rounds `--frames` up to the next supported duration. For reproducible comparisons
with another implementation, `--noise` accepts its initial F32 `latents` and
`audio_latents` tensors in the reference layouts.

## ACE-Step 1.5 Turbo

```bash
cargo run -r --bin acestep-v15-turbo -- \
  --prompt 'Instrumental jazz trio with brushed drums and acoustic piano' \
  --duration 30 --bpm 105 --seed 42 --output music.wav
```

The CLI resolves `ACE-Music/Ace-Step1.5` through Hugging Face Hub and writes
a 48 kHz stereo WAV. The Hex model runs Qwen3 conditioning, the eight-step
Turbo ODE, and the Oobleck waveform decoder. The default is instrumental
when lyrics are omitted. For a vocal track, describe the singer in the
caption and supply lyrics with `--lyrics` or `--lyrics-file`.

```bash
cargo run -r --bin acestep-v15-turbo -- \
  --prompt 'Acoustic folk song with clear lead vocals' \
  --lyrics '[Verse]\nI watch the morning light\nAnd sing into the sky' \
  --language en --duration 30 --output song.wav
```

`--duration` accepts whole seconds from 1 to 600.
`--key`, `--time-signature`, and `--shift` control musical conditioning
and the Turbo timestep schedule. HIP is the default backend. Set
`CATENA_GPU_DIALECT=cuda` to select CUDA.

## Phonon TTS

```bash
cargo run -r --bin phonon-tts -- --output speech.wav 'Hello from Phonon.'
```

The default english only Apache 2.0 model is `gradium/phonon-31m-en`.
Select the non-commercially licensed gradium/phonon-40m-{en,fr,de,pt,es} or
`gradium/phonon-40m-multilingual` with `--model` for English, French, German,
Portuguese, or Spanish text.

Use `--language en|fr|de|pt|es` to select a language checkpoint or
`--language auto` to let the multilingual checkpoint infer the language
from the text. The English checkpoint remains the default. Pass either
`--language` or `--model`.

```bash
cargo run -r --bin phonon-tts -- --model gradium/phonon-40m-multilingual \
  --output bonjour.wav 'Bonjour, comment allez-vous aujourd’hui ?'
```

Phonon uses the `gradium/phonon-mimi` decoder and defaults to the Easton voice.
Use `--voice Zoey` or quote a multiword name, such as
`--voice 'The Snow Queen'`. Spell the name as it appears in the Gradium
[voice catalog](https://huggingface.co/gradium/phonon-voices/blob/main/voices.jsonl).

Long text is split into utterances targeting 50 tokens each. Phonon prefers
sentence and clause boundaries and joins the decoded utterances with short
pauses in a single WAV.

Hex handles Phonon and Mimi in one call per utterance. It samples seeded noise
on the GPU and keeps the end-of-speech state on the device. The bounded frame
loop launches kernels through the frame budget. After the end-of-speech tail,
the kernels skip model work. Rust reads the valid PCM and writes the
WAV. `--timings` reports the combined synthesis time. The GPU sampler produces a
different waveform for a given seed than the previous CPU sampler.

## OmniVoice TTS

```bash
cargo run -r --bin omnivoice-tts -- --seed 0 --output speech.wav \
  'This is a sentence without any voice prompt.'
```

OmniVoice uses `k2-fsa/OmniVoice` and its bundled Higgs audio decoder.
Pass one text utterance of up to 30 seconds of estimated speech. HEX refines
the masked audio codes and decodes them to mono 24 kHz audio in one invocation.
Use `--timings` to report load and synthesis times.
Set `CATENA_GPU_DIALECT=cuda` to run on NVIDIA GPUs with compute capability 8.0 or later.
Use `--num-step 16` to trade refinement quality for speed. The default is 32 steps.

Use `--instruct "whisper"` for a documented English voice attribute, or try
`--instruct "excited and happy"` for experimental emotion prompting. The
effect of free-form directions varies with the prompt.

## Qwen3-TTS CustomVoice

```bash
cargo run -r --bin qwen3-tts -- --language English --speaker Vivian \
  --instruct 'Speak softly and warmly.' --output speech.wav 'Hello from Catena.'
```

The default checkpoint is `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`. Select
`--model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` for the larger model.
Both checkpoints accept `--instruct`, and `--language auto` lets the model
infer the language. Speaker and language names are case-insensitive.

Qwen3-TTS uses batched WMMA prefill and decodes the valid audio frames to 24 kHz
mono PCM. With Catena's host readback primitive, one HEX invocation checks for
end of speech between four-frame groups and decodes the result. Builds against
earlier Catena revisions make the same checks from Rust between HEX calls.
Use `--max-frames` to set the generation limit. The default is 512 frames, about
41 seconds of audio. Use `--seed` to repeat a sample.

## MMS English TTS

```bash
cargo run -r --bin mms-tts -- --output speech.wav 'Hello from Catena.'
```

The model defaults to `facebook/mms-tts-eng`; use `--model` to override it.

MMS uses BF16 learned tensors and F32 numerical calculations, producing 16 kHz
WAV audio. Seed, speaking rate, noise scales, tensor dumps, inspection, and
entrypoint export remain available. Regenerate its core GPU kernels and weight
bindings with `python3 scripts/generate-tts-hex.py`.

Synthesis makes one Hex call. Hex preallocates a reusable decoder workspace
(about 152 MiB), predicts durations, validates the frame count on the GPU, and
generates the waveform. Kernels read the live length from device memory and
skip work beyond it; convolutions gather patches directly without im2col
buffers. Frame counts must be integral and within 1–1875 (30 seconds).
Invalid lengths produce zero valid samples and status 1, disabling decoder
arithmetic; success returns status 0. This uses upstream Catena operations,
without HostRead or an intermediate device-to-host transfer. Rust handles
tokenization, weight loading, result readback, and WAV conversion without
coordinating inference stages.

Exported bundles expose `tts.synthesize` and `tts.synthesize-debug`, each taking
token IDs, token count, synthesis options, and prepared weight references.
Preparation is private: callers no longer pass intermediate buffers or a frame
count. Normal results are a waveform buffer and a two-U64 device buffer
containing `[valid_sample_count, status]`. Only the waveform's valid prefix is
audio. Debug results append durations, stats, duration noise, latent noise, and
flow output; captures also use their live shape's prefix. Previously exported
bundles must be regenerated for this result ABI. Tokenization and checkpoint
weight preparation remain outside this inference change.

`tests/mms_single.rs` checks compilation with upstream operations, and has
ignored GPU checks for device-side length validation, convolution bounds,
direct artifact execution, normal/debug agreement, and exact parity with a
saved short fixed-seed baseline.

## Compiler integration

`src/catena.rs` contains the sole compiler adapter. It uses the compiler's
`CodegenKind::Default` backend and `core_sources()` standard library helpers;
applications have no backend choice.

## LFM3-Audio voice chat, synthesis, and transcription

Use the `lfm3` binary for BF16 inference on Linux with PipeWire, a microphone, and speakers.

```bash
cargo run --release --bin lfm3
```

This loads `LiquidAI/LFM3-Audio-2B` and its bundled LiquidCodec through Hugging
Face. The first run downloads the checkpoint and compiles the GPU graph.
Press Enter to start and stop recording. The app prints the
assistant's text and plays the complete speech reply before accepting another
turn. Use `/reset` to clear the conversation or `/quit` to exit. Install the
PipeWire command-line tools `pw-record` and `pw-play` for interactive mode.
Voice chat supports English and records at most 30 seconds per turn.

Select the llama.cpp BF16 GGUF pair with `--model LiquidAI/LFM3-Audio-2B-GGUF:BF16`.
The app downloads the matching audio companion through Hugging Face and
uses the tokenizer and chat template embedded in the model GGUF.

Select `--model LiquidAI/LFM3-Omni-2B-GGUF` to use the BF16 Omni checkpoint
with the same voice chat, `--tts`, and `--asr` flags. The app resolves the
language weights and the combined audio and vision companion through Hugging Face.
Omni also accepts a still image and an optional text or WAV question. It prints
a text answer by default. Pass `--output-wav` for an interleaved text and speech reply.

```bash
cargo run --release --bin lfm3 -- \
  --model LiquidAI/LFM3-Omni-2B-GGUF --image cats.jpg \
  --prompt "What are the animals doing?"
```

Use `--video clip.mp4` with Omni for a text description of a video. Add
`--prompt "What changes between scenes?"` to ask a specific question. Video mode
uses the visual frames, samples at about 2 FPS, and requires `ffmpeg` and
`ffprobe` on PATH.

```bash
cargo run --release --bin lfm3 -- \
  --model LiquidAI/LFM3-Omni-2B-GGUF --video clip.mp4
```

For a headless run, pass a 16 kHz WAV file. Repeat `--input-wav` to send
multiple turns through one session. `--output-wav` saves the last reply at
24 kHz. WAV input length is governed by the model's 8,192-position context
and the space reserved for the reply. Set `CATENA_GPU_DIALECT=cuda` to select CUDA.

```bash
cargo run --release --bin lfm3 -- \
  --input-wav question.wav --output-wav reply.wav --seed 42
```

Pass `--timings` in chat mode to report reused context positions, newly
prefilled rows, and time spent in the audio encoder, backbone, generation,
and speech decoder. Timed runs synchronize at the inference stage boundaries.
Audio and Omni use batched matrix-core projections on HIP and CUDA. HIP uses
online BF16 WMMA attention for audio encoding and full backbone attention
when prefill has at least 125 rows. CUDA uses the regular tiled language
attention path and the reference audio encoder attention. Four-slot generation batches
limit work after the reply ends.

Use `--tts` to synthesize text directly to a mono 24 kHz WAV file. The
defaults are American English and a female voice. Use `--language` with a
language or locale supported by the checkpoint and `--voice male` to change
the voice.

```bash
cargo run --release --bin lfm3 -- \
  --tts "The quick brown fox jumps over the lazy dog." --output-wav speech.wav
```

Use `--asr` to print the transcription of a 16 kHz WAV file.
The checkpoint detects the language by default. Pass `--language English`
or another supported language to specify it. Repeated inputs are transcribed
independently.

```bash
cargo run --release --bin lfm3 -- --asr --input-wav recording.wav
```
