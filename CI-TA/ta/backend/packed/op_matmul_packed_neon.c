#include <tee_internal_api.h>
#include <arm_neon.h>
#include <string.h>

#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>
#include <backend/confinfer_f32_gemm.h>
#include <backend/confinfer_mask_backend.h>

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

/* 参考 XNNPACK x32-packw-x8-gemm-goi-neon-ld4lane-u4-prfm。 */
static void pack_goi_x8(const float *weights, uint32_t columns, uint32_t k, float *dst)
{
    const float *rows[8];
    for (uint32_t i = 0; i < 8; ++i)
        rows[i] = weights + (uint64_t)(i < columns ? i : 0U) * k;
    for (uint32_t p = 0; p < k; p += 4U) {
        float32x4x4_t lo = {0}, hi = {0};
        lo = vld4q_lane_f32(rows[0] + p, lo, 0);
        lo = vld4q_lane_f32(rows[1] + p, lo, 1);
        lo = vld4q_lane_f32(rows[2] + p, lo, 2);
        lo = vld4q_lane_f32(rows[3] + p, lo, 3);
        hi = vld4q_lane_f32(rows[4] + p, hi, 0);
        hi = vld4q_lane_f32(rows[5] + p, hi, 1);
        hi = vld4q_lane_f32(rows[6] + p, hi, 2);
        hi = vld4q_lane_f32(rows[7] + p, hi, 3);
        if (k - p > 36U)
            for (uint32_t i = 0; i < 8; ++i)
                __builtin_prefetch(rows[i] + p + 36U, 0, 3);
        for (uint32_t i = 0; i < 4; ++i) {
            vst1q_f32(dst, lo.val[i]);
            vst1q_f32(dst + 4, hi.val[i]);
            dst += 8;
        }
    }
}

TEE_Result ta_pack_matmul_rhs_fp32_x8(const float *rhs, bool goi, uint32_t batch, uint32_t valid_rows,
                                         uint32_t k, uint32_t n,
                                         float *packed, uint32_t packed_bytes,
                                         uint32_t block_begin,
                                         uint32_t block_count)
{
    const uint32_t blocks_per_batch = (n + 7U) / 8U;
    const uint64_t total_blocks = (uint64_t)batch * blocks_per_batch;
    const uint64_t head_stride = (uint64_t)blocks_per_batch * (k + 1U) * 8U;
    const bool cache = valid_rows != 0U;
    if (!rhs || !packed || !batch || !k || !n || (goi && k % 4U) ||
        valid_rows > (goi ? n : k) || n > UINT32_MAX - 7U || k == UINT32_MAX ||
        block_begin > total_blocks || block_count > total_blocks - block_begin ||
        (cache && (block_count != blocks_per_batch || block_begin % blocks_per_batch)) ||
        head_stride > UINT32_MAX / sizeof(float) / batch || head_stride * batch * sizeof(float) +
            confinfer_matmul_prefix_bytes(cache ? batch : 0U) != packed_bytes)
        return TEE_ERROR_BAD_PARAMETERS;

    /* A direct pack owns a whole head. Publish its length with the packed RHS. */
    if (cache) {
        const uint32_t head = block_begin / blocks_per_batch;
        memcpy(packed + head_stride * batch + head, &valid_rows, sizeof(valid_rows));
    }
    const uint32_t live_n = cache && goi ? valid_rows : n;
    const uint32_t live_k = cache && !goi ? valid_rows : k;
    const uint64_t block_stride = (uint64_t)(live_k + 1U) * 8U;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (uint32_t index = block_begin; index < block_begin + block_count; ++index) {
        const uint32_t b = index / blocks_per_batch;
        const uint32_t tile = index % blocks_per_batch;
        const uint32_t column = tile * 8U;
        if (column >= live_n) break;
        const uint32_t columns = live_n - column < 8U ? live_n - column : 8U;
        const float *matrix = rhs + (uint64_t)b * k * n;
        float *block = packed + b * head_stride + tile * block_stride;
        vst1q_f32(block, zero);
        vst1q_f32(block + 4U, zero);
        block += 8U;
        if (goi) {
            pack_goi_x8(matrix + (uint64_t)column * k, columns, k, block);
            continue;
        }
        matrix += column;
        /* 参考 XNNPACK x32-packw-gio x8 NEON u2。 */
        if (columns == 8U) {
            uint32_t p = 0U;
            for (; live_k - p >= 2U; p += 2U) {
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
            if (p < live_k) {
                const float *row = matrix + (uint64_t)p * n;
                vst1q_f32(block, vld1q_f32(row));
                vst1q_f32(block + 4U, vld1q_f32(row + 4U));
            }
        } else {
            for (uint32_t p = 0U; p < live_k; ++p) {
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
    uint32_t packed_rhs_bytes, bool goi, bool cache, uint32_t batch_begin, uint32_t batch_size,
    uint32_t n_begin, uint32_t n_size, uint32_t m_begin, uint32_t m_size)
{
    ta_value_t *lhs = ta_backend_input(ctx, 0);
    ta_value_t *rhs = ta_backend_input(ctx, 1);
    ta_value_t *out = ta_backend_output(ctx, 0);
    uint32_t rank, m, k, n, batch, blocks;
    if (!lhs || !rhs || !out || !lhs->data.ptr || !rhs->data.ptr || !out->data.ptr ||
        lhs->data.dtype != CONFINFER_DTYPE_FP32 || rhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        out->data.dtype != CONFINFER_DTYPE_FP32 || lhs->data.shape.ndim < 2U ||
        lhs->data.shape.ndim > CONFINFER_VALUE_MAX_DIMS ||
        lhs->data.shape.ndim != out->data.shape.ndim ||
        lhs->data.shape.ndim != rhs->data.shape.ndim)
        return TEE_ERROR_BAD_PARAMETERS;
    rank = lhs->data.shape.ndim; m = lhs->data.shape.dims[rank - 2U];
    k = lhs->data.shape.dims[rank - 1U]; n = rhs->data.shape.dims[rank - (goi ? 2U : 1U)];
    if (!m || !k || !n || n > UINT32_MAX - 7U || !packed_rhs)
        return TEE_ERROR_BAD_PARAMETERS;
    batch = lhs->data.shape.elem_count / m / k; blocks = (n + 7U) / 8U;
    const uint64_t head_stride = (uint64_t)blocks * (k + 1U) * 8U;
    if (!batch || k == UINT32_MAX || head_stride > UINT32_MAX / sizeof(float) / batch ||
        rhs->data.shape.dims[rank - (goi ? 1U : 2U)] != k ||
        out->data.shape.dims[rank - 1U] != n || out->data.shape.dims[rank - 2U] != m ||
        (uint64_t)batch * m * k * sizeof(float) != lhs->data.byte_size ||
        (uint64_t)batch * k * n * sizeof(float) != rhs->data.byte_size ||
        (uint64_t)batch * m * n * sizeof(float) != out->data.byte_size ||
        head_stride * batch * sizeof(float) +
            confinfer_matmul_prefix_bytes(cache ? batch : 0U) != packed_rhs_bytes ||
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
        uint32_t valid = goi ? n : k;
        if (cache) {
            memcpy(&valid, packed_rhs + head_stride * batch + b, sizeof(valid));
            if (!valid || valid > (goi ? n : k)) return TEE_ERROR_BAD_PARAMETERS;
        }
        const uint32_t kc = goi ? k : valid;
        const uint32_t nc = !goi || valid >= n_begin + n_size ? n_size :
            (valid > n_begin ? valid - n_begin : 0U);
        const float *w = packed_rhs + b * head_stride +
            (uint64_t)n_begin * (kc + 1U);
        for (uint32_t row = m_begin; row < m_begin + m_size; row += 4U) {
            const uint32_t rows = m_begin + m_size - row < 4U ?
                m_begin + m_size - row : 4U;
            const float *a = src + ((uint64_t)b * m + row) * k;
            float *c = dst + ((uint64_t)b * m + row) * n + n_begin;
            if (nc < n_size) {
                for (uint32_t r = 0; r < rows; ++r)
                    ta_fill_fp32_neon(c + (size_t)r * n + nc, n_size - nc, 0.0f);
                if (!nc) continue;
            }
            if (rows == 1U) {
                confinfer_f32_gemm_minmax_ukernel_1x8__asm_aarch64_neonfma_cortex_a75_prfm(
                    rows, nc, (size_t)kc * sizeof(float), a,
                    (size_t)k * sizeof(float), w, c,
                    (size_t)n * sizeof(float), 8U * sizeof(float), &params);
            } else {
                confinfer_f32_gemm_minmax_ukernel_4x8__asm_aarch64_neonfma_cortex_a75_prfm(
                    rows, nc, (size_t)kc * sizeof(float), a,
                    (size_t)k * sizeof(float), w, c,
                    (size_t)n * sizeof(float), 8U * sizeof(float), &params);
            }
        }
    }
    return TEE_SUCCESS;
}
