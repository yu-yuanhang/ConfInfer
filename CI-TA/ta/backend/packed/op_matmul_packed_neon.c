#include <arm_neon.h>
#include <tee_internal_api.h>

#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>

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

    for (uint32_t index = block_begin; index < block_begin + block_count; ++index) {
        const uint32_t b = index / blocks_per_batch;
        const uint32_t column = (index % blocks_per_batch) * 8U;
        float *block = packed + (uint64_t)index * block_stride;
        TEE_MemFill(block, 0, 8U * sizeof(float));
        for (uint32_t p = 0; p < k; ++p) {
            const uint32_t columns = n - column < 8U ? n - column : 8U;
            TEE_MemMove(block + 8U + (uint64_t)p * 8U,
                        rhs + ((uint64_t)b * k + p) * n + column,
                        columns * sizeof(float));
            if (columns != 8U)
                TEE_MemFill(block + 8U + (uint64_t)p * 8U + columns,
                            0, (8U - columns) * sizeof(float));
        }
    }
    return TEE_SUCCESS;
}

static void store_tail(float *dst, uint32_t count, float32x4_t lo, float32x4_t hi)
{
    float values[8];
    vst1q_f32(values, lo); vst1q_f32(values + 4U, hi);
    for (uint32_t i = 0; i < count; ++i) dst[i] = values[i];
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
    batch = lhs->data.shape.elem_count / m / k; blocks = (n + 7U) / 8U;
    if (!m || !k || !n || rhs->data.shape.dims[rank - 2U] != k ||
        (uint64_t)batch * blocks * (k + 1U) * 8U * sizeof(float) != packed_rhs_bytes ||
        !batch_size || batch_begin + batch_size > batch || !n_size || n_begin + n_size > n ||
        !m_size || m_begin + m_size > m || n_begin % 8U || m_begin % 4U)
        return TEE_ERROR_BAD_PARAMETERS;

    const float *a = (const float *)lhs->data.ptr; float *c = (float *)out->data.ptr;
    for (uint32_t b = batch_begin; b < batch_begin + batch_size; ++b) {
        for (uint32_t row = m_begin; row < m_begin + m_size; row += 4U) {
            const uint32_t rows = m_begin + m_size - row < 4U ? m_begin + m_size - row : 4U;
            for (uint32_t col = n_begin; col < n_begin + n_size; col += 8U) {
                const uint32_t columns = n_begin + n_size - col < 8U ? n_begin + n_size - col : 8U;
                const float *w = packed_rhs + ((uint64_t)b * blocks + col / 8U) * (k + 1U) * 8U;
                float32x4_t lo[4], hi[4];
                for (uint32_t r = 0; r < rows; ++r) { lo[r] = vld1q_f32(w); hi[r] = vld1q_f32(w + 4U); }
                for (uint32_t p = 0; p < k; ++p) {
                    const float32x4_t wl = vld1q_f32(w + 8U + (uint64_t)p * 8U);
                    const float32x4_t wh = vld1q_f32(w + 12U + (uint64_t)p * 8U);
                    for (uint32_t r = 0; r < rows; ++r) {
                        const float av = a[((uint64_t)b * m + row + r) * k + p];
                        lo[r] = vfmaq_n_f32(lo[r], wl, av); hi[r] = vfmaq_n_f32(hi[r], wh, av);
                    }
                }
                for (uint32_t r = 0; r < rows; ++r) {
                    float *dst = c + ((uint64_t)b * m + row + r) * n + col;
                    if (columns == 8U) { vst1q_f32(dst, lo[r]); vst1q_f32(dst + 4U, hi[r]); }
                    else store_tail(dst, columns, lo[r], hi[r]);
                }
            }
        }
    }
    return TEE_SUCCESS;
}
