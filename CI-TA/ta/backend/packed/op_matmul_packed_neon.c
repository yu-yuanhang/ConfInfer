#include <tee_internal_api.h>
#include <arm_neon.h>

#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>
#include <backend/confinfer_f32_gemm.h>

/* 参考 XNNPACK xnn_load_tail_safe_s32；仅搬运 FP32 位模式。 */
static inline float32x4_t matmul_load_tail(const float *src, uint32_t count)
{
    float padded[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float *dst = padded;
    switch (count) {
    case 4U: *dst++ = *src++; /* fall through */
    case 3U: *dst++ = *src++; /* fall through */
    case 2U: *dst++ = *src++; /* fall through */
    case 1U: *dst = *src; break;
    default: break;
    }
    return vld1q_f32(padded);
}

TEE_Result ta_pack_matmul_rhs_fp32_gio_8(const float *rhs, uint32_t batch,
                                         uint32_t k, uint32_t n,
                                         float *packed, uint32_t packed_bytes,
                                         uint32_t block_begin,
                                         uint32_t block_count)
{
    const uint32_t blocks_per_batch = (n + 7U) / 8U;
    const uint64_t block_stride = (uint64_t)(k + 1U) * 8U;
    const uint64_t total_blocks = (uint64_t)batch * blocks_per_batch;
    if (!rhs || !packed || !batch || !k || !n ||
        block_begin > total_blocks || block_count > total_blocks - block_begin ||
        total_blocks * block_stride * sizeof(float) != packed_bytes)
        return TEE_ERROR_BAD_PARAMETERS;

    /* 参考 XNNPACK x32-packw-gio x8 NEON u2。 */
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (uint32_t index = block_begin; index < block_begin + block_count; ++index) {
        const uint32_t b = index / blocks_per_batch;
        const uint32_t column = (index % blocks_per_batch) * 8U;
        const uint32_t columns = n - column < 8U ? n - column : 8U;
        const float *matrix = rhs + (uint64_t)b * k * n + column;
        float *block = packed + (uint64_t)index * block_stride;
        vst1q_f32(block, zero);
        vst1q_f32(block + 4U, zero);
        block += 8U;
        if (columns == 8U) {
            uint32_t p = 0U;
            for (; k - p >= 2U; p += 2U) {
                const float *row = matrix + (uint64_t)p * n;
                const float32x4_t a0 = vld1q_f32(row);
                const float32x4_t a1 = vld1q_f32(row + 4U);
                const float32x4_t b0 = vld1q_f32(row + n);
                const float32x4_t b1 = vld1q_f32(row + n + 4U);
                vst1q_f32(block, a0);
                vst1q_f32(block + 4U, a1);
                vst1q_f32(block + 8U, b0);
                vst1q_f32(block + 12U, b1);
                block += 16U;
            }
            if (p < k) {
                const float *row = matrix + (uint64_t)p * n;
                vst1q_f32(block, vld1q_f32(row));
                vst1q_f32(block + 4U, vld1q_f32(row + 4U));
            }
        } else {
            for (uint32_t p = 0U; p < k; ++p) {
                const float *row = matrix + (uint64_t)p * n;
                const uint32_t first = columns < 4U ? columns : 4U;
                vst1q_f32(block, matmul_load_tail(row, first));
                vst1q_f32(block + 4U, columns > 4U ?
                    matmul_load_tail(row + 4U, columns - 4U) : zero);
                block += 8U;
            }
        }
    }
    return TEE_SUCCESS;
}

TEE_Result ta_execute_matmul_fp32_packed_neon_4x8_range(
    ta_layer_exec_ctx_t *ctx, const float *packed_rhs,
    uint32_t packed_rhs_bytes, uint32_t batch_begin, uint32_t batch_size,
    uint32_t n_begin, uint32_t n_size, uint32_t m_begin, uint32_t m_size)
{
    ta_value_t *lhs = ta_backend_input(ctx, 0);
    ta_value_t *rhs = ta_backend_input(ctx, 1);
    ta_value_t *out = ta_backend_output(ctx, 0);
    uint32_t rank, m, k, n, batch, blocks;
    if (!lhs || !rhs || !out || !lhs->data.ptr || !rhs->data.ptr || !out->data.ptr ||
        lhs->data.dtype != CONFINFER_DTYPE_FP32 || rhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        out->data.dtype != CONFINFER_DTYPE_FP32 || lhs->data.shape.ndim < 2U ||
        lhs->data.shape.ndim != rhs->data.shape.ndim)
        return TEE_ERROR_BAD_PARAMETERS;
    rank = lhs->data.shape.ndim; m = lhs->data.shape.dims[rank - 2U];
    k = lhs->data.shape.dims[rank - 1U]; n = rhs->data.shape.dims[rank - 1U];
    if (!m || !k || !n || n > UINT32_MAX - 7U || !packed_rhs)
        return TEE_ERROR_BAD_PARAMETERS;
    batch = lhs->data.shape.elem_count / m / k; blocks = (n + 7U) / 8U;
    if (rhs->data.shape.dims[rank - 2U] != k ||
        (uint64_t)batch * blocks * ((uint64_t)k + 1U) * 8U * sizeof(float) != packed_rhs_bytes ||
        !batch_size || batch_begin > batch || batch_size > batch - batch_begin ||
        !n_size || n_begin > n || n_size > n - n_begin ||
        !m_size || m_begin > m || m_size > m - m_begin ||
        n_begin % 8U || m_begin % 4U ||
        (n_begin + n_size != n && n_size % 8U) ||
        (m_begin + m_size != m && m_size % 4U))
        return TEE_ERROR_BAD_PARAMETERS;

    const struct confinfer_f32_gemm_minmax_params params = {
        .scalar = { .min = -__builtin_inff(), .max = __builtin_inff() },
    };
    const float *src = (const float *)lhs->data.ptr;
    float *dst = (float *)out->data.ptr;
    /* 参考 XNNPACK grouped GEMM 与 AArch64 Cortex-A75-prefetch 1x8/4x8。 */
    for (uint32_t b = batch_begin; b < batch_begin + batch_size; ++b) {
        for (uint32_t row = m_begin; row < m_begin + m_size; row += 4U) {
            const uint32_t rows = m_begin + m_size - row < 4U ?
                m_begin + m_size - row : 4U;
            const float *a = src + ((uint64_t)b * m + row) * k;
            const float *w = packed_rhs +
                ((uint64_t)b * blocks + n_begin / 8U) * ((uint64_t)k + 1U) * 8U;
            float *c = dst + ((uint64_t)b * m + row) * n + n_begin;
            if (rows == 1U) {
                confinfer_f32_gemm_minmax_ukernel_1x8__asm_aarch64_neonfma_cortex_a75_prfm(
                    rows, n_size, (size_t)k * sizeof(float), a,
                    (size_t)k * sizeof(float), w, c,
                    (size_t)n * sizeof(float), 8U * sizeof(float), &params);
            } else {
                confinfer_f32_gemm_minmax_ukernel_4x8__asm_aarch64_neonfma_cortex_a75_prfm(
                    rows, n_size, (size_t)k * sizeof(float), a,
                    (size_t)k * sizeof(float), w, c,
                    (size_t)n * sizeof(float), 8U * sizeof(float), &params);
            }
        }
    }
    return TEE_SUCCESS;
}
