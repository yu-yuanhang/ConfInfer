global-incdirs-y += include
global-incdirs-y += include/backend
# 性能实验统一覆盖 TA dev kit 默认的 -Os.
# 所有 reference 和优化 kernel 使用相同的 -O2 编译条件.
# ConfInfer TA 日志默认关闭。开启后默认保留分区计时。
# 逐单元计时需同时设置 CONFINFER_TA_LOG=1 和 CONFINFER_TA_ENABLE_UNIT_TIMING=1。
CONFINFER_TA_LOG ?= 0
CONFINFER_TA_ENABLE_TIMING ?= 1
CONFINFER_TA_ENABLE_UNIT_TIMING ?= 0
CONFINFER_SECURE_EXECUTION_SLOTS ?= 4

cflags-y += -O2
cflags-y += -DCONFINFER_TA_LOG=$(CONFINFER_TA_LOG)
cflags-y += -DCONFINFER_TA_ENABLE_TIMING=$(CONFINFER_TA_ENABLE_TIMING)
cflags-y += -DCONFINFER_TA_ENABLE_UNIT_TIMING=$(CONFINFER_TA_ENABLE_UNIT_TIMING)
cflags-y += -DCONFINFER_SECURE_EXECUTION_SLOTS=$(CONFINFER_SECURE_EXECUTION_SLOTS)
srcs-y += conf_infer_ta.c
srcs-y += backend/confinfer_ta_backend.c
srcs-y += backend/confinfer_ta_backend_common.c
srcs-y += backend/confinfer_ta_math.c
srcs-y += backend/reference/op_graph.c
srcs-y += backend/reference/op_activation.c
srcs-y += backend/reference/op_arithmetic.c
srcs-y += backend/packed/op_embedding.c
srcs-y += backend/packed/op_rotary.c
srcs-y += backend/packed/op_sequence.c
srcs-y += backend/packed/f32_argmax_neon.c
srcs-y += backend/packed/op_causal_mask.c
srcs-y += backend/packed/f32_mask_fill_neon.c
srcs-y += backend/packed/f32_rope_neon.c
cflags-backend/packed/op_rotary.c-y += -ffp-contract=off -fno-tree-vectorize
cflags-backend/packed/f32_rope_neon.c-y += -ffp-contract=off
srcs-y += backend/reference/op_convolution.c
srcs-y += backend/reference/op_linear.c
srcs-y += backend/packed/op_linear_packed_neon.c
srcs-y += backend/packed/f32_gemm_1x8_aarch64_neonfma_cortex_a75_prfm.S
srcs-y += backend/packed/f32_gemm_4x8_aarch64_neonfma_cortex_a75_prfm.S
srcs-y += backend/packed/op_matmul_packed_neon.c
srcs-y += backend/packed/op_convolution_packed_neon.c
srcs-y += backend/packed/f32_igemm_4x8_aarch64_neonfma_cortex_a75_prfm.S
srcs-y += backend/packed/op_activation_neon.c
srcs-y += backend/packed/op_gelu_neon.c
# Keep the XNNPACK scalar rational reference unfused and unvectorized.
# Explicit NEON FMA intrinsics in the optimized kernel are unaffected.
cflags-backend/packed/op_gelu_neon.c-y += -ffp-contract=off -fno-tree-vectorize
srcs-y += backend/packed/op_binary_neon.c
srcs-y += backend/packed/op_normalization_neon.c
srcs-y += backend/packed/op_pool_range.c
srcs-y += backend/reference/op_normalization.c
srcs-y += backend/reference/op_pool.c
srcs-y += backend/reference/op_reshape.c
srcs-y += backend/packed/op_transpose.c
srcs-y += backend/packed/op_slice.c
srcs-y += confinfer_ta_commands.c
srcs-y += confinfer_ta_parallel.c
srcs-y += confinfer_ta_model_lease.c
srcs-y += confinfer_ta_span_client.c
srcs-y += confinfer_ta_shmem_client.c
srcs-y += confinfer_ta_image_region.c
srcs-y += confinfer_ta_runtime.c
srcs-y += runtime/confinfer_ta_runtime_prepare.c
srcs-y += runtime/confinfer_ta_runtime_io.c
srcs-y += runtime/confinfer_ta_runtime_setup.c
srcs-y += confinfer_ta_timer.c


srcs-y += backend/packed/op_tanh_neon.c
cflags-backend/packed/op_tanh_neon.c-y += -ffp-contract=off -fno-tree-vectorize

srcs-y += backend/packed/op_csr.c
srcs-y += backend/packed/f32_spmm_neon.c
cflags-backend/packed/op_csr.c-y += -ffp-contract=off
