# XNNPACK Path Provenance

ConfInfer's formal optimized paths are frozen against the local XNNPACK tree at
commit `3a490679f89ba95484bdf2600c5bfc9b9a7ae4a3`. The source tree is
`CI/TeeKern/tee_kernel_backend/XNNPACK` relative to the common workplace root.
Reference kernels remain the fallback and numerical oracle; they are not an
intermediate optimized implementation.

## Fixed FVP Profile

The current FVP profile has a finite AArch64 NEON/FMA registry. It deliberately
selects the XNNPACK 4x8 family instead of running XNNPACK's runtime uarch
dispatcher inside the TEE. The REE writes `MR=4`, `NR=8`, and the cache-derived
`NC` into the Image. The TEE accepts only the registered IDs and exact values.
Shapes, layouts, dtypes, or ISA flags that do not satisfy these constraints use
the Image's reference path or are rejected during Image validation.

The 4x8 choice is the complete Cortex-A72 branch in
`src/configs/gemm-config.c`: `xnn_init_f32_gemm_config` and
`xnn_init_f32_igemm_config`. Both select MR=4, NR=8, the x8 GOI packer, and the
Cortex-A75-family AArch64 NEON/FMA microkernels. The FVP profile is therefore a
fixed experimental profile, not a claim that XNNPACK's generic AArch64 default
always selects MR=4.

## Linear FP32 4x8

- Dispatcher and range: `src/operators/fully-connected-nc.c` and
  `src/operator-run.c:xnn_compute_hmp_gemm`.
- Configuration: `src/configs/gemm-config.c:xnn_init_f32_gemm_config`,
  Cortex-A72 MR=4/NR=8 branch.
- Packing: `src/x32-packw/gen/x32-packw-x8-gemm-goi-neon-ld4lane-u4-prfm.c`.
- Kernel family:
  `src/f32-gemm/gen/f32-gemm-1x8-minmax-asm-aarch64-neonfma-cortex-a75-prfm.S`
  and `f32-gemm-4x8-minmax-asm-aarch64-neonfma-cortex-a75-prfm.S`.
- ConfInfer mapping: REE plans an N x M compute range and packed capacity; TEE prepare
  writes bias[8] followed by K weight[8] vectors. TEE execute passes byte-sized
  `kc/a_stride/cm_stride/cn_stride` directly to the imported assembly family, uses
  1x8 for M=1 and 4x8 for M=2–4, and expresses unclamped or fused ReLU behavior with
  the fixed min/max parameter pair.

## Conv2d FP32 IGEMM 4x8

- Dispatcher and compute ranges: `src/operators/convolution-nhwc.c:reshape_igemm`.
- Indirection initialization: `src/indirection.c:xnn_indirection_init_conv2d`
  and `src/operator-run.c:xnn_compute_conv2d_igemm_indirection`.
- Runtime addressing: `src/operator-run.c:xnn_compute_hmp_igemm`. One
  MR-rounded spatial indirection table is shared by all batches and groups;
  batch/group activation displacement is the `a_offset` equivalent, while the
  zero pointer is never displaced.
- Packing: the same x8 GOI packer family as Linear, extended over kernel
  elements to G-O-K-I blocks.
- Kernel family:
  `src/f32-igemm/gen/f32-igemm-4x8-minmax-asm-aarch64-neonfma-cortex-a75-prfm.S`.
- ConfInfer mapping: the Image SETUP range partitions only the M dimension of the
  shared indirection table. The COMPUTE range uses batch x group x N x M tiles,
  apply the trusted activation offset, read packed weights, and own disjoint
  output rectangles.
- Trusted implementation: NHWC output calls the imported generated assembly
  kernel directly with the existing packed block, indirection base, byte-sized
  `kc/ks/a_offset`, zero pointer, and unclamped min/max parameters. Native NCHW
  uses the same assembly compute into one 4x8 trusted stack tile, followed by the
  existing 4x4 NEON transpose/scatter into channel-major output. No full activation
  adapter is materialized. Imported sources keep the upstream BSD notice and only
  replace XNNPACK's generic ELF wrapper macros with self-contained TA-local equivalents.

## NCHW Boundary Adapter

XNNPACK Conv consumes NHWC. ConfInfer's public graph can provide NCHW, so the
TEE performs an explicit trusted transpose before indirection setup. This is
mapped to XNNPACK's x32 transpose path rather than treated as part of IGEMM:

- Dispatcher: `src/configs/transpose-config.c`, AArch64 x32 selection.
- Kernel: `src/x32-transposec/x32-transposec-4x4-aarch64-neon-tbl128.c`.
- ConfInfer mapping: each SETUP tile owns complete NHWC pixel rows within one
  batch. Full channel/spatial blocks use the same 4x4 `vqtbl4q_u8` mapping;
  channel or spatial tails use the identical scalar transpose mapping.

This adapter is timed as SETUP/transform work and is not attributed to the
IGEMM kernel.

## NHWC Conv-BatchNorm-ReLU lifecycle

ConfInfer extends the internal NHWC activation lifetime only for a complete
packed-Conv chain with one consumer per value, no partition boundary, and a
packed Conv or supported Pooling endpoint. Optional BatchNorm and ReLU units
between those endpoints keep the same physical NHWC bytes. ReLU is a flat
contiguous unary operation, while BatchNorm maps its inference affine relation
to XNNPACK's channelwise multiply-add organization:

- Operator reshape/setup: `src/operators/convolution-nhwc.c`,
  `reshape_vmulcaddc` and `setup_vmulcaddc`.
- Runtime row scheduling: `src/operator-run.c:xnn_compute_vmulcaddc` over the
  flattened NHW row domain.
- AArch64 kernel family: `f32-vmulcaddc-c8-minmax-neon-2x`.
- Packing: `src/reference-packing.cc::xnn_pack_f32_vmulcaddc_w` stores each
  c8 multiplier block followed by its c8 additive block.
- ConfInfer mapping: trusted prepare derives per-channel scale and shift once from
  protected BatchNorm parameters and writes that c8 packed layout in place. NCHW
  and NHWC kernels share it; each NHWC range tile owns complete channel rows.

The REE planner commits NHWC value descriptors only after finding a valid chain
endpoint. TEE validation independently checks producer/consumer closure,
single-consumer ownership, FP32 4D layouts, equal BatchNorm shapes, exact
`NHW rows x channels` compute ranges, and the matching trusted PREPARE pack
transform. Unsupported or incomplete chains retain native layout; BatchNorm
without a valid unique affine parameter set retains the reference kernel.

## Planner and Measurement

`ModelImagePlanner.cc:choose_gemm_nc` mirrors
`src/microkernel-utils.c:xnn_gemm_best_tile_size` with a fixed two-worker,
32-KiB L1D, 64-byte cache-line FVP profile. These constants are public platform
facts; TEE does not search for another algorithm.

All TA sources use the same `-O2` flags. Default logs retain partition and
prepare-transform timing. Building the TA with
`CONFINFER_TA_ENABLE_UNIT_TIMING=1` adds per-SETUP/per-COMPUTE kernel logs for
path audits; each record identifies compute kind, transform, unit, and registered
kernel. The CA emits a separate `[perf][ca] ... unload_us=...` record so model
release is not folded into prepare or execute. Demo tests compare optimized
outputs with the reference path; tests 99 and 111 cover Linear and Conv range
tails, grouped Conv, batch ranges, padding/dilation, and the NHWC chain.

## Depthwise Conv2d FP32 9p8c

The fixed 3x3, multiplier=1 path now uses a distinct registered DWConv kernel;
other depthwise shapes continue to use the generic IGEMM path or reference.

The required local evidence chain is:

- Dispatcher and path selection: `src/operators/convolution-nhwc.c`,
  `find_dwconv_ukernel`, `create_dwconv_path`, and `reshape_dwconv`.
- Runtime ranges: `src/operator-run.c:xnn_compute_dwconv_indirection` and
  `xnn_compute_dwconv_unipass`. ConfInfer expresses the equivalent batch,
  channel and output-pixel ownership in its fixed four-dimensional range.
- Packing: `xnn_pack_f32_dwconv_hwg_w` / `xnn_pack_f32_dwconv_ghw_w` selected
  by the depthwise flag and weight interpretation.
- Fixed AArch64 registry evidence: `src/configs/dwconv-config.c`; the 3x3 path
  selects `primary_tile=9`, `channel_tile=8` NEONFMA.
- Kernel family: `src/f32-dwconv/gen/f32-dwconv-9p8c-minmax-neonfma.c`.
- ConfInfer mapping: prepare packs bias[8] followed by nine weight[8] vectors.
  REE plans XNNPACK's compressed table with `step_width` and `step_height`; TEE
  builds one independent table segment per output row in X-major kernel order.
  Compute uses `batch x channel tile x output row`, then traverses the complete
  output width with a `step_width * kernel_height` pointer increment. This is the
  same data-access relationship as `xnn_compute_dwconv_unipass`; channel ranges
  remain disjoint and padding entries reference the trusted zero buffer.

## NHWC Pooling FP32 9p4c

MaxPool2d and AvgPool2d use a distinct path rather than reusing DWConv. The
required local evidence chain is:

- Operator setup and range geometry: `src/operators/max-pooling-nhwc.c` and
  `src/operators/average-pooling-nhwc.c`.
- Runtime dispatch: `xnn_compute_max_pooling` and
  `xnn_compute_average_pooling` in `src/operator-run.c`.
- Kernel families:
  `src/f32-maxpool/gen/f32-maxpool-9p-minmax-neon-u4.c` and
  `src/f32-avgpool/gen/f32-avgpool-9p-minmax-neon-u4.c`.

ConfInfer follows the same structural split for the supported subset: the TEE
converts NCHW input to NHWC, builds an output-pixel indirection table with
padding sentinels, and runs a four-channel NEON kernel over a
`batch x output-pixel` range. AvgPool derives either the fixed kernel divisor or
the valid-pixel divisor per output pixel, corresponding to XNNPACK average and
pixelwise-average pooling. The current planner selects this path only for FP32,
bounded non-negative padding, unit dilation, at most nine kernel elements, no
returned indices, and no divisor override. Other shapes retain the reference
implementation.

MaxPool and AvgPool dispatch to separate hot loops, so the per-element kernel
does not carry an average/max mode branch. When a supported Pooling unit is the
unique consumer of a packed Conv output, the planner preserves that internal
value as NHWC and builds Pooling indirection directly over it; no second
NCHW-to-NHWC transform or activation scratch copy is emitted. Runtime VALUE
sources use the already resolved `input->data.ptr` as their base, while scratch
regions retain the transform's explicit region-relative offset.

AdaptiveAvgPool2d and AdaptiveMaxPool2d use this path only for the finite subset
whose adaptive windows are exactly a regular pooling geometry. The planner requires
both spatial input dimensions to be divisible by their output dimensions and derives
`kernel = stride = input / output`, zero padding, and unit dilation. TEE independently
checks the serialized adaptive output size against the value shape and recomputes the
same divisibility relation before building indirection and before entering the hot loop.
Distinct adaptive kernel IDs preserve the semantic boundary even though the trusted
9p4c implementation is shared. XNNPACK has no arbitrary adaptive-pooling dispatcher;
non-divisible geometries therefore remain on ConfInfer's reference path. A derived
1x1 window also stays on the reference path: converting layout and constructing an
indirection table costs more than the identity-sized operation. Both REE selection
and TEE validation require the fixed window to contain between two and nine elements.

## Softmax FP32 last-axis

The dedicated path follows XNNPACK's rowwise floating-point Softmax pipeline:

- Operator setup and row range: `src/operators/softmax-nc.c`.
- Three-pass runtime sequence: `xnn_compute_floating_point_softmax` in
  `src/operator-run.c`.
- AArch64 kernels selected by the local configs:
  `xnn_f32_rmax_ukernel__neon_u16_acc4`,
  `xnn_f32_raddstoreexpminusmax_ukernel__neonfma_rr1_lut64_p2_u16_acc2`, and
  `xnn_f32_vmulc_ukernel__neon_u8`.

ConfInfer maps the outer batch directly to row tiles and keeps each complete
reduction row on one TEE slot. The trusted kernel performs max reduction,
stores the LUT64/P2 exponential approximation while accumulating its sum, then
scales the row by the reciprocal. Selection is deliberately limited to FP32,
equal input/output shapes and the normalized last axis; arbitrary-axis Softmax
continues to use the reference implementation.

## BiasAdd FP32 broadcasting

BiasAdd is mapped to XNNPACK's binary-elementwise broadcasting dispatcher in
`src/operators/binary-elementwise-nd.c`. The AArch64 configuration in
`src/configs/binary-elementwise-config.c` selects the u8 NEON `vadd` kernel for
contiguous tensor pairs and `vaddc` for scalar-broadcast runs. ConfInfer derives
the axis and contiguous inner run from the public shape, reads bias values from
the trusted parameter region, and assigns disjoint flat output ranges to TEE
slots. No expanded bias tensor or REE-side data transform is introduced.

## MatMul FP32 dynamic RHS

The MatMul path follows XNNPACK's dynamic-RHS batch-matrix-multiply organization:

- Operator reshape and workspace: `src/operators/batch-matrix-multiply-nc.c`,
  `reshape_batch_matrix_multiply_nc`.
- Runtime RHS packing: the `packw_gemm_gio` compute stage and
  `xnn_x32_packw_gemm_gio_ukernel_x8__neon_u2` family.
- GEMM dispatch: the following batched GEMM compute stage using the configured
  MR/NR blocking.

ConfInfer emits the same two ordered compute phases. TEE slots first pack disjoint
`batch x ceil(N/8)` RHS blocks into invocation-local scratch; the existing
TEE-resident phase barrier then makes that storage visible before slots claim
disjoint `batch x N x M` 4x8 GEMM ranges. The packed layout contains eight zero
bias lanes followed by K vectors of eight RHS columns. This supports ConfInfer's
current exact-batch, non-transposed FP32 MatMul contract without exposing runtime
tensor bytes to REE.

## Concat x32 Copy-NC and inference views

Concat follows `src/subgraph/concatenate.c`: the dispatcher creates one x32
Copy-NC operator per input, uses the product of dimensions after the axis as the
contiguous channel block, and advances each input's destination by its axis
extent. ConfInfer keeps that decomposition in one finite trusted kernel and tiles
the leading outer rows; TEE recomputes all non-axis dimensions and the summed axis.

Flatten follows XNNPACK's static reshape/view contract and inference Dropout is an
identity. ModelImage v1.29 represents both with a fixed alias-view kernel. No tensor
bytes are transformed: the output descriptor shares the input runtime offset. TEE
accepts this only for one input and one output with native layout, identical dtype,
element count and byte size, and an exactly equal runtime offset.

## LayerNorm and GroupNorm FP32 reductions

The local XNNPACK tree does not expose LayerNorm or GroupNorm as a single operator.
The registered ConfInfer paths use the complete finite composition represented by
XNNPACK's reduction and elementwise families:

- Reduction dispatcher and range organization: `src/operators/reduce-nd.c` and
  `src/operator-run.c:xnn_compute_contiguous_reduce`.
- AArch64 configuration: `src/configs/reduce-config.c` selects
  `xnn_f32_rsum_ukernel__neon_u16_acc4` and
  `xnn_f32_rsum2_ukernel__neon_u16_acc4` for contiguous FP32 sum and sum-of-squares.
- Affine application follows the AArch64 FP32 vector multiply/add organization used
  by XNNPACK's binary elementwise family. Reciprocal square root remains trusted TEE
  math and is not exposed as an Image script.

REE records a fixed u16 reduction kernel and a range of complete normalization rows.
LayerNorm assigns one trailing normalized block to a tile. GroupNorm assigns one
`(batch, group)` block to a tile. A row is never split across execution slots, so no
partial reduction workspace or cross-slot reduction state is needed. TEE recomputes
the normalized shape, group geometry, affine parameter sizes, row count, and row
length before reducing. Unsupported dtype or malformed geometry retains the reference
path or is rejected during trusted execution.
