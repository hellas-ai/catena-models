# Cross-platform determinism

The target is bitwise agreement between GPU backends given identical prepared
inputs, weights, initial state, and execution shapes. Check intermediate
tensors, logits, and persistent state. Native accelerated paths can retain
their own numerical behavior. This inventory comes from the model Hex and
catena-lang lowering. Cross-GPU validation is still required.

## Completed

- **FP8 attention exponential.** Both Qwen FP8 attention variants at head
  dimensions 32, 64, 128, and 256 now use the shared Hex exponential. Its
  output defines the new baseline for those kernels.
- **Native math in catena-lang.** Removed the native exponential, square-root,
  reciprocal-root, and CUDA fast exponential primitives. The shared Hex
  algorithms are available for model code.
- **Scalar BF16 arithmetic.** Catena-lang lowers BF16 add, subtract, multiply,
  and divide to F32 arithmetic followed by BF16 rounding. The model add and
  multiply helpers express the same sequence in Hex. F32-to-BF16 conversion
  emits the canonical quiet NaN `0x7fc0` on both backends.
- **Packed BF16 dot in models.** All model calls now use
  `stdlib.models.math.dot-pair-f32` directly. It performs separate F32
  multiplications and additions in low-then-high order. The language still
  exposes `bf16x2.dot-f32` for callers that explicitly select its backend-specific
  arithmetic.

## Scalar arithmetic

- **F32 operators and casts.** Catena emits C++ for F32 arithmetic, comparisons,
  negation, and U32-to-F32 conversion. Define nearest-even rounding, gradual
  underflow, signed zero, and NaN handling. Verify division and integer
  conversion on each backend. The native build disables implicit FMA
  contraction on both HIP and CUDA and explicitly disables fast math on HIP.
  Verify that the compiler preserves the specified arithmetic boundaries.
- **Maximum and selection.** F32 max currently lowers to `a > b ? a : b`.
  Define NaN handling, signed-zero ties, and argmax and router tie-breaking.
  The existing two-stage vocabulary argmax preserves first-token ties.
- **BF16 conversion.** The CUDA and HIP SDKs still handle numeric values in
  `f32.to-bf16` and all values in `bf16.to-f32`. Verify narrowing for overflow,
  ties, subnormals, and signed zeros. Widening finite values is exact. Define
  NaN handling for widening.

## Math functions

- **Shared Hex math.** The model exponential, softplus, sigmoid, logarithm,
  square root, and RoPE sine/cosine already have Hex implementations. Verify
  their domain, exceptional inputs, and edge cases under the scalar contract.
  The four-iteration square-root approximation has a different numerical
  baseline from correctly rounded IEEE square root. RoPE's checked U32
  range-reduction conversion needs an explicit policy for out-of-range angles.

## Tensor arithmetic and quantization

- **BF16 matrix tiles.** The model tile helper selects `wmma.mma-bf16-f32`
  on HIP and `mma.m16n8k16.bf16-f32` on CUDA. Both delegate internal rounding
  and accumulation order to the hardware. `CATENA_WMMA_EMULATE=1` selects
  the existing gfx1151 simulator for the WMMA primitive. Portable dispatch
  needs to select the same arithmetic on both backends. The CUDA model tile
  currently calls the separate NVIDIA MMA primitive.
- **FP8 matrix tiles.** `mma.m16n8k32.e4m3-f32` uses NVIDIA SM89+ tensor
  instructions for Qwen projections, MoE, and attention. Define a software
  E4M3 dot with explicit accumulation order and rounding.
- **NVFP4 matrix tiles.** `mma.m16n8k64.nvfp4-f32` uses NVIDIA block-scaled
  E2M1 MMA in Qwen and LFM3. Define a software variant with explicit scale
  placement, order, and rounding.
- **FP8 conversion and packing.** `f32.to-fp8.e4m3`, `fp8.e4m3.to-f32`, and
  `fp8.e4m3x4.pack` use CUDA SDK conversions. The packer quantizes four F32
  inputs. Specify nearest-even rounding, finite saturation, signed zeros, and
  NaN encodings for a shared implementation.
- **NVFP4 quantization.** `nvfp4.group16.quantize` combines an absolute
  maximum, F32 scale arithmetic, and CUDA E4M3/E2M1 conversions. Define all
  three parts, including the zero-scale and exceptional-input cases. Packed
  bit layouts and fragment accessors can be reused.

## Reduction order and input preparation

- **Logical lane groups.** `cuda.warp.shuffle-xor-f32` assumes converged
  groups of 32 lanes. FP8 attention and NVFP4 MoE use it to reduce values.
  Preserve the logical lane groups and lane partners independently of hardware
  warp width.
- **Reduction topology and dispatch.** Shared-memory reductions already use
  explicit stages and barriers. Preserve per-lane element order, tree width,
  and tie-breaking. Audit backend, batch-size, and shape dispatch that selects
  different arithmetic graphs, including SIMT versus matrix tiles. Keep
  floating-point accumulation free of unordered atomics.
- **Host-generated inputs.** RoPE `powf`, checkpoint `exp`, dimension scales,
  and host audio or image preparation can affect inputs before Hex runs.
  Compare the GPU paths from identical prepared bytes, then verify the bytes
  produced by host preparation independently.

Use the same operand corpus on HIP and CUDA, covering ties, cancellation,
subnormals, overflow, signed zeros, infinities, and NaNs. Compare kernel
intermediates and multi-step state, including prefill and decode. Measure the
accuracy of the Hex approximations separately from bitwise agreement.
