#include <arm_neon.h>
#include <tee_internal_api.h>

#include <backend/confinfer_ta_backend_common.h>

static const uint32_t exp2minus_k_over_64[64] = {
    0x3F800000, 0x3F7F64D2, 0x3F7ECD87, 0x3F7E3A29, 0x3F7DAAC3, 0x3F7D1F62, 0x3F7C980F, 0x3F7C14D5,
    0x3F7B95C2, 0x3F7B1ADF, 0x3F7AA43A, 0x3F7A31DC, 0x3F79C3D3, 0x3F795A2B, 0x3F78F4F0, 0x3F78942D,
    0x3F7837F0, 0x3F77E046, 0x3F778D3A, 0x3F773EDA, 0x3F76F532, 0x3F76B051, 0x3F767043, 0x3F763516,
    0x3F75FED7, 0x3F75CD94, 0x3F75A15B, 0x3F757A3A, 0x3F75583F, 0x3F753B79, 0x3F7523F6, 0x3F7511C4,
    0x3F7504F3, 0x3F74FD92, 0x3F74FBAF, 0x3F74FF5B, 0x3F7508A4, 0x3F75179A, 0x3F752C4D, 0x3F7546CD,
    0x3F75672A, 0x3F758D75, 0x3F75B9BE, 0x3F75EC15, 0x3F76248C, 0x3F766334, 0x3F76A81E, 0x3F76F35B,
    0x3F7744FD, 0x3F779D16, 0x3F77FBB8, 0x3F7860F5, 0x3F78CCDF, 0x3F793F89, 0x3F79B907, 0x3F7A396A,
    0x3F7AC0C7, 0x3F7B4F30, 0x3F7BE4BA, 0x3F7C8177, 0x3F7D257D, 0x3F7DD0DF, 0x3F7E83B3, 0x3F7F3E0C,
};

static const float exp2_k_over_64[64] = {
    0x1.000000p+0f, 0x1.02C9A4p+0f, 0x1.059B0Ep+0f, 0x1.087452p+0f,
    0x1.0B5586p+0f, 0x1.0E3EC4p+0f, 0x1.11301Ep+0f, 0x1.1429AAp+0f,
    0x1.172B84p+0f, 0x1.1A35BEp+0f, 0x1.1D4874p+0f, 0x1.2063B8p+0f,
    0x1.2387A6p+0f, 0x1.26B456p+0f, 0x1.29E9E0p+0f, 0x1.2D285Ap+0f,
    0x1.306FE0p+0f, 0x1.33C08Cp+0f, 0x1.371A74p+0f, 0x1.3A7DB4p+0f,
    0x1.3DEA64p+0f, 0x1.4160A2p+0f, 0x1.44E086p+0f, 0x1.486A2Cp+0f,
    0x1.4BFDAEp+0f, 0x1.4F9B28p+0f, 0x1.5342B6p+0f, 0x1.56F474p+0f,
    0x1.5AB07Ep+0f, 0x1.5E76F2p+0f, 0x1.6247ECp+0f, 0x1.662388p+0f,
    0x1.6A09E6p+0f, 0x1.6DFB24p+0f, 0x1.71F75Ep+0f, 0x1.75FEB6p+0f,
    0x1.7A1148p+0f, 0x1.7E2F34p+0f, 0x1.82589Ap+0f, 0x1.868D9Ap+0f,
    0x1.8ACE54p+0f, 0x1.8F1AEAp+0f, 0x1.93737Cp+0f, 0x1.97D82Ap+0f,
    0x1.9C4918p+0f, 0x1.A0C668p+0f, 0x1.A5503Cp+0f, 0x1.A9E6B6p+0f,
    0x1.AE89FAp+0f, 0x1.B33A2Cp+0f, 0x1.B7F770p+0f, 0x1.BCC1EAp+0f,
    0x1.C199BEp+0f, 0x1.C67F12p+0f, 0x1.CB720Ep+0f, 0x1.D072D4p+0f,
    0x1.D5818Ep+0f, 0x1.DA9E60p+0f, 0x1.DFC974p+0f, 0x1.E502EEp+0f,
    0x1.EA4AFAp+0f, 0x1.EFA1BEp+0f, 0x1.F50766p+0f, 0x1.FA7C18p+0f,
};

static inline __attribute__((always_inline)) float32x4_t expminus_lut64_p2(float32x4_t x)
{
    const float32x4_t magic_bias = vdupq_n_f32(0x1.800000p17f);
    float32x4_t n = vfmaq_n_f32(magic_bias, x, 0x1.715476p+0f);
    const int32x4_t bits = vreinterpretq_s32_f32(n);
    const int32x4_t e = vshlq_n_s32(
        vbicq_s32(bits, vdupq_n_s32(0x3F)), 17);
    const uint64x2_t index = vreinterpretq_u64_s32(
        vandq_s32(bits, vdupq_n_s32(0x3F)));
    const uint64_t index01 = vgetq_lane_u64(index, 0);
    const uint64_t index23 = vgetq_lane_u64(index, 1);
    float32x2_t table01 = vld1_dup_f32(&exp2_k_over_64[(uint32_t)index01]);
    float32x2_t table23 = vld1_dup_f32(&exp2_k_over_64[(uint32_t)index23]);
    table01 = vld1_lane_f32(&exp2_k_over_64[(uint32_t)(index01 >> 32)],
                            table01, 1);
    table23 = vld1_lane_f32(&exp2_k_over_64[(uint32_t)(index23 >> 32)],
                            table23, 1);
    const float32x4_t table = vcombine_f32(table01, table23);
    const float32x4_t s = vreinterpretq_f32_s32(
        vaddq_s32(vreinterpretq_s32_f32(table), e));
    n = vsubq_f32(n, magic_bias);
    const float32x4_t t = vfmaq_n_f32(x, n, -0x1.62E430p-1f);
    float32x4_t p = vmulq_n_f32(t, 0x1.FFFF0Ap-2f);
    p = vfmaq_f32(t, t, p);
    float32x4_t y = vfmaq_f32(s, s, p);
    return vreinterpretq_f32_u32(vbicq_u32(
        vreinterpretq_u32_f32(y),
        vcltq_f32(x, vdupq_n_f32(-0x1.5D589Ep6f))));
}

TEE_Result ta_execute_softmax_fp32_neonfma_range(
    ta_layer_exec_ctx_t *ctx, uint32_t row_begin, uint32_t row_count)
{
    const confinfer_model_image_axis_attr_t *attr = NULL;
    ta_value_t *input = NULL, *output = NULL;
    const float *src = NULL;
    float *dst = NULL;
    uint32_t channels = 0, rows = 0;

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_axis_attr_t *)
        ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0);
    output = ta_backend_output(ctx, 0);
    if (!attr || !input || !output || !input->data.ptr || !output->data.ptr ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        !input->data.shape.ndim ||
        input->data.shape.elem_count != output->data.shape.elem_count)
        return TEE_ERROR_BAD_PARAMETERS;
    channels = input->data.shape.dims[input->data.shape.ndim - 1U];
    rows = channels ? input->data.shape.elem_count / channels : 0U;
    int32_t axis = attr->dim;
    if (axis < 0) axis += (int32_t)input->data.shape.ndim;
    if (!channels || axis != (int32_t)input->data.shape.ndim - 1 ||
        !row_count || row_begin >= rows || row_count > rows - row_begin)
        return TEE_ERROR_BAD_PARAMETERS;

    src = (const float *)input->data.ptr;
    dst = (float *)output->data.ptr;
    for (uint32_t row = row_begin; row < row_begin + row_count; ++row) {
        const float *x = src + row * channels;
        float *y = dst + row * channels;
        float max_value = -__builtin_inff();
        uint32_t c = 0;
        float32x4_t vmax0 = vdupq_n_f32(max_value);
        float32x4_t vmax1 = vmax0, vmax2 = vmax0, vmax3 = vmax0;
        for (; c + 16U <= channels; c += 16U) {
            vmax0 = vmaxq_f32(vmax0, vld1q_f32(x + c));
            vmax1 = vmaxq_f32(vmax1, vld1q_f32(x + c + 4U));
            vmax2 = vmaxq_f32(vmax2, vld1q_f32(x + c + 8U));
            vmax3 = vmaxq_f32(vmax3, vld1q_f32(x + c + 12U));
        }
        vmax0 = vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3));
        for (; c + 4U <= channels; c += 4U)
            vmax0 = vmaxq_f32(vmax0, vld1q_f32(x + c));
        max_value = vmaxvq_f32(vmax0);
        for (; c < channels; ++c)
            if (x[c] > max_value) max_value = x[c];

        float32x4_t vsum = vdupq_n_f32(0.0f);
        c = 0;
        const float32x4_t vmax = vdupq_n_f32(max_value);
        for (; channels - c >= 16U; c += 16U) {
            const float32x4_t v0 = expminus_lut64_p2(
                vsubq_f32(vld1q_f32(x + c), vmax));
            const float32x4_t v1 = expminus_lut64_p2(
                vsubq_f32(vld1q_f32(x + c + 4U), vmax));
            const float32x4_t v2 = expminus_lut64_p2(
                vsubq_f32(vld1q_f32(x + c + 8U), vmax));
            const float32x4_t v3 = expminus_lut64_p2(
                vsubq_f32(vld1q_f32(x + c + 12U), vmax));
            vst1q_f32(y + c, v0);
            vst1q_f32(y + c + 4U, v1);
            vst1q_f32(y + c + 8U, v2);
            vst1q_f32(y + c + 12U, v3);
            vsum = vaddq_f32(vsum, v0);
            vsum = vaddq_f32(vsum, v1);
            vsum = vaddq_f32(vsum, v2);
            vsum = vaddq_f32(vsum, v3);
        }
        for (; c + 4U <= channels; c += 4U) {
            const float32x4_t value = expminus_lut64_p2(
                vsubq_f32(vld1q_f32(x + c), vdupq_n_f32(max_value)));
            vst1q_f32(y + c, value);
            vsum = vaddq_f32(vsum, value);
        }
        float sum = vaddvq_f32(vsum);
        if (c < channels) {
            float tail[4] = { max_value, max_value, max_value, max_value };
            for (uint32_t lane = 0; c + lane < channels; ++lane)
                tail[lane] = x[c + lane];
            const float32x4_t value = expminus_lut64_p2(
                vsubq_f32(vld1q_f32(tail), vdupq_n_f32(max_value)));
            vst1q_f32(tail, value);
            for (uint32_t lane = 0; c + lane < channels; ++lane) {
                y[c + lane] = tail[lane];
                sum += tail[lane];
            }
        }
        if (sum == 0.0f) return TEE_ERROR_BAD_STATE;
        const float32x4_t scale = vdupq_n_f32(1.0f / sum);
        c = 0;
        for (; c + 8U <= channels; c += 8U) {
            vst1q_f32(y + c, vmulq_f32(vld1q_f32(y + c), scale));
            vst1q_f32(y + c + 4U,
                      vmulq_f32(vld1q_f32(y + c + 4U), scale));
        }
        for (; c + 4U <= channels; c += 4U)
            vst1q_f32(y + c, vmulq_f32(vld1q_f32(y + c), scale));
        for (; c < channels; ++c) y[c] /= sum;
    }
    return TEE_SUCCESS;
}

static float32x4_t sigmoid_lut64_p2(float32x4_t x)
{
    const float32x4_t magic_bias = vdupq_n_f32(0x1.800000p17f);
    const float32x4_t z = vabsq_f32(x);
    float32x4_t n = vfmaq_n_f32(magic_bias, z, -0x1.715476p0f);
    const int32x4_t e = vshlq_n_s32(vreinterpretq_s32_f32(n), 17);
    const uint64x2_t index = vreinterpretq_u64_s32(
        vandq_s32(vreinterpretq_s32_f32(n), vdupq_n_s32(0x3F)));
    const uint64_t index01 = vgetq_lane_u64(index, 0);
    const uint64_t index23 = vgetq_lane_u64(index, 1);
    float32x2_t table01 = vld1_dup_f32(
        (const float *)&exp2minus_k_over_64[(uint32_t)index01]);
    float32x2_t table23 = vld1_dup_f32(
        (const float *)&exp2minus_k_over_64[(uint32_t)index23]);
    table01 = vld1_lane_f32(
        (const float *)&exp2minus_k_over_64[(uint32_t)(index01 >> 32)],
        table01, 1);
    table23 = vld1_lane_f32(
        (const float *)&exp2minus_k_over_64[(uint32_t)(index23 >> 32)],
        table23, 1);
    const float32x4_t table = vcombine_f32(table01, table23);
    const float32x4_t s = vreinterpretq_f32_s32(
        vaddq_s32(vreinterpretq_s32_f32(table), e));
    n = vsubq_f32(n, magic_bias);
    const float32x4_t t = vfmaq_n_f32(z, n, 0x1.62E430p-1f);
    float32x4_t p = vmulq_n_f32(t, 0x1.FFFF0Ap-2f);
    p = vfmsq_f32(t, p, t);
    const float32x4_t y = vfmsq_f32(s, s, p);
    const float32x4_t d = vaddq_f32(y, vdupq_n_f32(1.0f));
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(r, d));
    r = vmulq_f32(r, vrecpsq_f32(r, d));
    float32x4_t f = vmulq_f32(y, r);
    f = vreinterpretq_f32_u32(vbicq_u32(
        vreinterpretq_u32_f32(f), vcagtq_f32(x, vdupq_n_f32(0x1.5D589Ep+6f))));
    return vbslq_f32(vcltq_f32(x, vdupq_n_f32(0.0f)), f,
                     vsubq_f32(vdupq_n_f32(1.0f), f));
}

TEE_Result ta_execute_sigmoid_fp32_neonfma_u16_range(
    ta_layer_exec_ctx_t *ctx, uint32_t element_begin, uint32_t element_count)
{
    ta_value_t *input = NULL, *output = NULL;
    const float *src = NULL;
    float *dst = NULL;
    uint32_t i = 0, end = 0;
    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    input = ta_backend_input(ctx, 0);
    output = ta_backend_output(ctx, 0);
    if (!input || !output || !input->data.ptr || !output->data.ptr ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        input->data.shape.elem_count != output->data.shape.elem_count ||
        !element_count || element_begin >= input->data.shape.elem_count ||
        element_count > input->data.shape.elem_count - element_begin)
        return TEE_ERROR_BAD_PARAMETERS;
    src = (const float *)input->data.ptr;
    dst = (float *)output->data.ptr;
    end = element_begin + element_count;
    for (i = element_begin; i + 16U <= end; i += 16U) {
        vst1q_f32(dst + i, sigmoid_lut64_p2(vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4U, sigmoid_lut64_p2(vld1q_f32(src + i + 4U)));
        vst1q_f32(dst + i + 8U, sigmoid_lut64_p2(vld1q_f32(src + i + 8U)));
        vst1q_f32(dst + i + 12U, sigmoid_lut64_p2(vld1q_f32(src + i + 12U)));
    }
    for (; i + 4U <= end; i += 4U)
        vst1q_f32(dst + i, sigmoid_lut64_p2(vld1q_f32(src + i)));
    if (i < end) {
        float tail[4] = { 0, 0, 0, 0 };
        for (uint32_t lane = 0; i + lane < end; ++lane) tail[lane] = src[i + lane];
        vst1q_f32(tail, sigmoid_lut64_p2(vld1q_f32(tail)));
        for (uint32_t lane = 0; i + lane < end; ++lane) dst[i + lane] = tail[lane];
    }
    return TEE_SUCCESS;
}

/*
 * Mirrors XNNPACK's contiguous f32 unary/vclamp execution shape: a byte-range
 * dispatcher feeds a NEON vector loop and a scalar tail.  ReLU is the fixed
 * clamp [0, +inf), so no open-ended post-op parameters cross the ABI.
 */
TEE_Result ta_execute_relu_fp32_neon_range(ta_layer_exec_ctx_t *ctx,
                                           uint32_t element_begin,
                                           uint32_t element_count)
{
    ta_value_t *input = NULL;
    ta_value_t *output = NULL;
    const float *src = NULL;
    float *dst = NULL;
    uint32_t i = 0;
    uint32_t end = 0;
    const float32x4_t zero = vdupq_n_f32(0.0f);

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    input = ta_backend_input(ctx, 0);
    output = ta_backend_output(ctx, 0);
    if (!input || !output || !input->data.ptr || !output->data.ptr ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        input->data.shape.elem_count != output->data.shape.elem_count ||
        !element_count || element_begin > input->data.shape.elem_count ||
        element_count > input->data.shape.elem_count - element_begin)
        return TEE_ERROR_BAD_PARAMETERS;

    src = (const float *)input->data.ptr;
    dst = (float *)output->data.ptr;
    end = element_begin + element_count;
    /* XNNPACK AArch64 f32-vclamp uses a u16 main loop. */
    for (i = element_begin; i + 16U <= end; i += 16U) {
        vst1q_f32(dst + i, vmaxq_f32(vld1q_f32(src + i), zero));
        vst1q_f32(dst + i + 4U, vmaxq_f32(vld1q_f32(src + i + 4U), zero));
        vst1q_f32(dst + i + 8U, vmaxq_f32(vld1q_f32(src + i + 8U), zero));
        vst1q_f32(dst + i + 12U, vmaxq_f32(vld1q_f32(src + i + 12U), zero));
    }
    for (; i + 4U <= end; i += 4U)
        vst1q_f32(dst + i, vmaxq_f32(vld1q_f32(src + i), zero));
    for (; i < end; ++i)
        dst[i] = src[i] > 0.0f ? src[i] : 0.0f;
    return TEE_SUCCESS;
}
