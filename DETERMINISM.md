# Cross-platform determinism

The target is bitwise agreement between GPU backends given identical prepared
inputs, weights, initial state, and execution shapes. Check intermediate
tensors, logits, and persistent state. Native accelerated paths can retain
their own numerical behavior. This inventory comes from the model Hex and
catena-lang lowering. Cross-GPU validation is still required.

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
- **BF16 conversion.** `f32.to-bf16` and `bf16.to-f32` use the CUDA and HIP
  SDKs. Define overflow, ties, subnormals, signed zeros, and NaN encodings for
  narrowing. Widening finite values is exact, with NaN handling still to define.
- **BF16 add and multiply.** The model BF16 helpers historically selected
  `__hadd_rn` and `__hmul_rn` through the generic numeric primitives. Express
  each operation in Hex as BF16 widening, F32 arithmetic, and one BF16
  narrowing. Its remaining numerical dependencies are the F32 and BF16
  conversion contracts.

## Math functions

- **FP8 attention exponential.** Both Qwen FP8 attention variants at head
  dimensions 32, 64, 128, and 256 historically used `cuda.math.exp-f32`,
  which emits CUDA's approximate `__expf`. Use the shared Hex exponential.
  Its output defines a new baseline for those kernels.
- **Native math in catena-lang.** The generic `stdlib.numeric.exp`,
  `stdlib.numeric.sqrt`, and `stdlib.numeric.rsqrt` primitives delegate to
  `expf`, `sqrtf`, F32 division, or BF16 SDK helpers. The model Hex already
  uses its own math helpers. Remove the unused native primitives so new model
  code uses explicit algorithms.
- **Shared Hex math.** The model exponential, softplus, sigmoid, logarithm,
  square root, and RoPE sine/cosine already have Hex implementations. Verify
  their domain, exceptional inputs, and edge cases under the scalar contract.
  The four-iteration square-root approximation has a different numerical
  baseline from correctly rounded IEEE square root. RoPE's checked U32
  range-reduction conversion needs an explicit policy for out-of-range angles.

## Tensor arithmetic and quantization

- **Packed BF16 dot.** `bf16x2.dot-f32` uses native gfx11 dot2 on HIP and
  evaluates the products and two additions in F64 on CUDA before narrowing to
  F32. Several model builders already substitute `stdlib.models.math.dot-pair-f32`,
  which performs separate F32 operations in low-then-high order. Verify that
  this or another explicitly specified implementation is used by every
  portable entry point.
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
