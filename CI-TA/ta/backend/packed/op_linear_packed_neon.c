#include <arm_neon.h>
#include <stdbool.h>
#include <stdint.h>
#include <tee_internal_api.h>

#include <backend/confinfer_ta_backend_common.h>

struct confinfer_f32_linear_minmax_params {
    struct {
        float min;
        float max;
    } scalar;
};

void confinfer_f32_gemm_minmax_ukernel_1x8__asm_aarch64_neonfma_cortex_a75_prfm(
    size_t mr, size_t nc, size_t kc, const float *a, size_t a_stride,
    const float *w, float *c, size_t cm_stride, size_t cn_stride,
    const struct confinfer_f32_linear_minmax_params *params);
void confinfer_f32_gemm_minmax_ukernel_4x8__asm_aarch64_neonfma_cortex_a75_prfm(
    size_t mr, size_t nc, size_t kc, const float *a, size_t a_stride,
    const float *w, float *c, size_t cm_stride, size_t cn_stride,
    const struct confinfer_f32_linear_minmax_params *params);

/*
 * Fixed Cortex-A72 path from XNNPACK xnn_init_f32_gemm_config:
 * x8 GOI packing plus the Cortex-A75-prefetch 1x8/4x8 AArch64 GEMM family.
 * Image ranges already own MR-aligned rows and NR-aligned output channels, so
 * execute can pass each complete range directly to the registered microkernel.
 */

TEE_Result ta_pack_linear_fp32_packed_neon_4x8(const float *weights,
                                                const float *bias,
                                                uint32_t in_features,
                                                uint32_t out_features,
                                                float *packed_weights,
                                                float *scratch,
                                                uint32_t scratch_bytes)
{
    const uint32_t nr = 8U;
    const uint64_t scratch_bytes_required =
        (uint64_t)nr * in_features * sizeof(float);
    const uint32_t tile_count = (out_features + nr - 1U) / nr;
    uint32_t tile = 0;

    if (!weights || !packed_weights || !scratch || !in_features ||
        !out_features || out_features > UINT32_MAX - (nr - 1U) ||
        scratch_bytes_required > UINT32_MAX ||
        scratch_bytes < scratch_bytes_required) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    /* 输出块从后向前写入. 每次先保存当前原始 8xK tile,
     * 因而 packed 结果可以安全覆盖同一参数 storage. */
    for (tile = tile_count; tile != 0; --tile) {
        const uint32_t tile_index = tile - 1U;
        const uint32_t channel_begin = tile_index * nr;
        const uint32_t channel_count = out_features - channel_begin < nr ?
            out_features - channel_begin : nr;
        const uint64_t source_elements = (uint64_t)channel_count * in_features;
        const float *source = weights + (uint64_t)channel_begin * in_features;
        float *block = packed_weights +
            (uint64_t)tile_index * (in_features + 1U) * nr;
        uint32_t k = 0;

        if (channel_count != nr) {
            TEE_MemFill(scratch, 0, (size_t)scratch_bytes_required);
        }
        TEE_MemMove(scratch, source, (size_t)(source_elements * sizeof(float)));

        if (bias && channel_count == nr) {
            vst1q_f32(block, vld1q_f32(bias + channel_begin));
            vst1q_f32(block + 4U, vld1q_f32(bias + channel_begin + 4U));
        } else {
            uint32_t lane = 0;

            for (lane = 0; lane < nr; ++lane) {
                block[lane] = lane < channel_count && bias ?
                    bias[channel_begin + lane] : 0.0f;
            }
        }

        /* 与 XNNPACK x8 GOI pack 的 KC 主循环相同: 一次转置 4 个 K 值. */
        for (; in_features - k >= 4U; k += 4U) {
            float32x4x4_t weights0123;
            float32x4x4_t weights4567;
            float *packed_k = block + 8U + (uint64_t)k * nr;

            weights0123.val[0] = vdupq_n_f32(0.0f);
            weights0123.val[1] = vdupq_n_f32(0.0f);
            weights0123.val[2] = vdupq_n_f32(0.0f);
            weights0123.val[3] = vdupq_n_f32(0.0f);
            weights4567.val[0] = vdupq_n_f32(0.0f);
            weights4567.val[1] = vdupq_n_f32(0.0f);
            weights4567.val[2] = vdupq_n_f32(0.0f);
            weights4567.val[3] = vdupq_n_f32(0.0f);
            weights0123 = vld4q_lane_f32(scratch + k, weights0123, 0);
            weights0123 = vld4q_lane_f32(scratch + in_features + k,
                                          weights0123, 1);
            weights0123 = vld4q_lane_f32(scratch + 2U * in_features + k,
                                          weights0123, 2);
            weights0123 = vld4q_lane_f32(scratch + 3U * in_features + k,
                                          weights0123, 3);
            weights4567 = vld4q_lane_f32(scratch + 4U * in_features + k,
                                          weights4567, 0);
            weights4567 = vld4q_lane_f32(scratch + 5U * in_features + k,
                                          weights4567, 1);
            weights4567 = vld4q_lane_f32(scratch + 6U * in_features + k,
                                          weights4567, 2);
            weights4567 = vld4q_lane_f32(scratch + 7U * in_features + k,
                                          weights4567, 3);
            vst1q_f32(packed_k, weights0123.val[0]);
            vst1q_f32(packed_k + 4U, weights4567.val[0]);
            vst1q_f32(packed_k + 8U, weights0123.val[1]);
            vst1q_f32(packed_k + 12U, weights4567.val[1]);
            vst1q_f32(packed_k + 16U, weights0123.val[2]);
            vst1q_f32(packed_k + 20U, weights4567.val[2]);
            vst1q_f32(packed_k + 24U, weights0123.val[3]);
            vst1q_f32(packed_k + 28U, weights4567.val[3]);
        }
        for (; k < in_features; ++k) {
            uint32_t lane = 0;

            for (lane = 0; lane < nr; ++lane) {
                block[8U + (uint64_t)k * nr + lane] =
                    scratch[(uint64_t)lane * in_features + k];
            }
        }
    }

    return TEE_SUCCESS;
}

static TEE_Result execute_linear_fp32_packed_asm_1x8_4x8(
    ta_layer_exec_ctx_t *ctx, ta_layer_exec_ctx_t *output_ctx,
    const float *packed_weight, uint32_t packed_weight_bytes,
    uint32_t n_begin, uint32_t n_size, uint32_t m_begin, uint32_t m_size,
    bool relu)
{
    const confinfer_model_image_linear_attr_t *attr = NULL;
    ta_value_t *input = NULL;
    ta_value_t *output = NULL;
    const float *src = NULL;
    float *dst = NULL;
    uint32_t batch = 0;
    uint32_t in_features = 0;
    uint32_t out_features = 0;
    uint32_t padded_out = 0;
    uint32_t n_end = 0;
    uint32_t m_end = 0;
    uint64_t expected_output_count = 0;
    uint64_t expected_packed_bytes = 0;
    const float infinity = __builtin_inff();
    struct confinfer_f32_linear_minmax_params params = {
        .scalar = { .min = relu ? 0.0f : -infinity, .max = infinity },
    };

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_linear_attr_t *)
        ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0);
    output = ta_backend_output(output_ctx, 0);
    if (!attr || !input || !output || !packed_weight || !input->data.ptr ||
        !output->data.ptr || input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    in_features = attr->in_features;
    out_features = attr->out_features;
    if (!in_features || !out_features || out_features > UINT32_MAX - 7U ||
        input->data.shape.elem_count % in_features != 0) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    batch = input->data.shape.elem_count / in_features;
    expected_output_count = (uint64_t)batch * out_features;
    padded_out = ((out_features + 7U) / 8U) * 8U;
    expected_packed_bytes = ((uint64_t)in_features + 1U) * padded_out * sizeof(float);
    if (!batch || expected_output_count != output->data.shape.elem_count ||
        expected_packed_bytes != packed_weight_bytes) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (!n_size || n_begin > out_features || n_size > out_features - n_begin ||
        !m_size || m_begin > batch || m_size > batch - m_begin) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    n_end = n_begin + n_size;
    m_end = m_begin + m_size;
    if (n_begin % 8U != 0U || (n_end != out_features && n_size % 8U != 0U) ||
        m_begin % 4U != 0U || (m_end != batch && m_size % 4U != 0U)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    src = (const float *)input->data.ptr;
    dst = (float *)output->data.ptr;
    for (uint32_t row = m_begin; row < m_end; row += 4U) {
        const uint32_t rows = m_end - row < 4U ? m_end - row : 4U;
        const float *a = src + (uint64_t)row * in_features;
        const float *w = packed_weight +
            (uint64_t)(n_begin / 8U) * (in_features + 1U) * 8U;
        float *c = dst + (uint64_t)row * out_features + n_begin;

        if (rows == 1U) {
            confinfer_f32_gemm_minmax_ukernel_1x8__asm_aarch64_neonfma_cortex_a75_prfm(
                1U, n_size, (size_t)in_features * sizeof(float), a,
                (size_t)in_features * sizeof(float), w, c,
                (size_t)out_features * sizeof(float), 8U * sizeof(float), &params);
        } else {
            confinfer_f32_gemm_minmax_ukernel_4x8__asm_aarch64_neonfma_cortex_a75_prfm(
                rows, n_size, (size_t)in_features * sizeof(float), a,
                (size_t)in_features * sizeof(float), w, c,
                (size_t)out_features * sizeof(float), 8U * sizeof(float), &params);
        }
    }
    return TEE_SUCCESS;
}

TEE_Result ta_execute_linear_fp32_packed_neon_4x8_range(
    ta_layer_exec_ctx_t *ctx, const float *packed_weight,
    uint32_t packed_weight_bytes, uint32_t n_begin, uint32_t n_size,
    uint32_t m_begin, uint32_t m_size)
{
    return execute_linear_fp32_packed_asm_1x8_4x8(
        ctx, ctx, packed_weight, packed_weight_bytes, n_begin, n_size,
        m_begin, m_size, false);
}

TEE_Result ta_execute_linear_relu_fp32_packed_neon_4x8_range(
    ta_layer_exec_ctx_t *ctx, const float *packed_weight,
    uint32_t packed_weight_bytes, uint32_t n_begin, uint32_t n_size,
    uint32_t m_begin, uint32_t m_size)
{
    ta_layer_exec_ctx_t output_ctx;

    if (!ctx || !ctx->partition || !ctx->layer ||
        ctx->layer + 1 >= ctx->partition->layers + ctx->partition->layer_count) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    output_ctx = *ctx;
    output_ctx.layer = ctx->layer + 1;
    return execute_linear_fp32_packed_asm_1x8_4x8(
        ctx, &output_ctx, packed_weight, packed_weight_bytes, n_begin, n_size,
        m_begin, m_size, true);
}
