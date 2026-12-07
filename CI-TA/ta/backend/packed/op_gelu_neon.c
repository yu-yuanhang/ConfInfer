/* 参考 XNNPACK f32-vgelu rational-12-10-div u8 and scalar u1. */

#include <arm_neon.h>
#include <stddef.h>
#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>

static void gelu_neon_u8(size_t batch, const float *input, float *output)
{

  // Cap the inputs to this value as `erf(x/sqrt(2))` will always be `+/-1.0f`
  // beyond this point. This value is chosen as the first floating point
  // number as of which the interpolation returns +/-1.0f.
  const float32x4_t vmax_abs_x = vdupq_n_f32(5.1638283730e+00f);

  // The monomial coefficients of the numerator polynomial (odd).
  const float32x4_t valpha_1 = vdupq_n_f32(7.9788452387e-01f);
  const float32x4_t valpha_3 = vdupq_n_f32(6.6972173750e-02f);
  const float32x4_t valpha_5 = vdupq_n_f32(9.3065137044e-03f);
  const float32x4_t valpha_7 = vdupq_n_f32(3.2973114867e-04f);
  const float32x4_t valpha_9 = vdupq_n_f32(1.2609783880e-05f);
  const float32x4_t valpha_11 = vdupq_n_f32(4.5835321316e-08f);

  // The monomial coefficients of the denominator polynomial (even).
  // const float32x4_t vbeta_0 = vdupq_n_f32(1.0f);
  const float32x4_t vbeta_2 = vdupq_n_f32(2.5060352683e-01f);
  const float32x4_t vbeta_4 = vdupq_n_f32(2.8431978077e-02f);
  const float32x4_t vbeta_6 = vdupq_n_f32(1.8622842617e-03f);
  const float32x4_t vbeta_8 = vdupq_n_f32(7.2267655923e-05f);
  const float32x4_t vbeta_10 = vdupq_n_f32(1.1988805682e-06f);

  const float32x4_t vone = vdupq_n_f32(1.0f);
  const float32x4_t vhalf = vdupq_n_f32(0.5f);

  for (; batch >= 8 * sizeof(float); batch -= 8 * sizeof(float)) {
    const float32x4_t vx_orig_0 = vld1q_f32(input + 0 * 4);
    const float32x4_t vx_orig_1 = vld1q_f32(input + 1 * 4);
    input += 8;

    // Clamp the inputs to the interpolation range.
    float32x4_t vx_0 = vminq_f32(vmax_abs_x, vx_orig_0);
    float32x4_t vx_1 = vminq_f32(vmax_abs_x, vx_orig_1);
    vx_0 = vmaxq_f32(vnegq_f32(vmax_abs_x), vx_0);
    vx_1 = vmaxq_f32(vnegq_f32(vmax_abs_x), vx_1);

    // Since the polynomials are odd/even, we need x^2.
    const float32x4_t vx2_0 = vmulq_f32(vx_0, vx_0);
    const float32x4_t vx2_1 = vmulq_f32(vx_1, vx_1);

    // Evaluate the numerator polynomial p.
    float32x4_t vp_0 = vfmaq_f32(valpha_9, vx2_0, valpha_11);
    float32x4_t vp_1 = vfmaq_f32(valpha_9, vx2_1, valpha_11);
    vp_0 = vfmaq_f32(valpha_7, vx2_0, vp_0);
    vp_1 = vfmaq_f32(valpha_7, vx2_1, vp_1);
    vp_0 = vfmaq_f32(valpha_5, vx2_0, vp_0);
    vp_1 = vfmaq_f32(valpha_5, vx2_1, vp_1);
    vp_0 = vfmaq_f32(valpha_3, vx2_0, vp_0);
    vp_1 = vfmaq_f32(valpha_3, vx2_1, vp_1);
    vp_0 = vfmaq_f32(valpha_1, vx2_0, vp_0);
    vp_1 = vfmaq_f32(valpha_1, vx2_1, vp_1);
    vp_0 = vmulq_f32(vx_0, vp_0);
    vp_1 = vmulq_f32(vx_1, vp_1);

    // Evaluate the denominator polynomial q.
    float32x4_t vq_0 = vfmaq_f32(vbeta_8, vx2_0, vbeta_10);
    float32x4_t vq_1 = vfmaq_f32(vbeta_8, vx2_1, vbeta_10);
    vq_0 = vfmaq_f32(vbeta_6, vx2_0, vq_0);
    vq_1 = vfmaq_f32(vbeta_6, vx2_1, vq_1);
    vq_0 = vfmaq_f32(vbeta_4, vx2_0, vq_0);
    vq_1 = vfmaq_f32(vbeta_4, vx2_1, vq_1);
    vq_0 = vfmaq_f32(vbeta_2, vx2_0, vq_0);
    vq_1 = vfmaq_f32(vbeta_2, vx2_1, vq_1);
    vq_0 = vfmaq_f32(vone, vx2_0, vq_0);
    vq_1 = vfmaq_f32(vone, vx2_1, vq_1);

    // Divide the numerator by the denominator.
    const float32x4_t verf_0 = vdivq_f32(vp_0, vq_0);
    const float32x4_t verf_1 = vdivq_f32(vp_1, vq_1);

    // Add one to the rational interpolant, and multiply by 0.5 times the
    // original input.
    const float32x4_t vy_0 = vmulq_f32(vmulq_f32(vx_orig_0, vhalf),
                                               vaddq_f32(verf_0, vone));
    const float32x4_t vy_1 = vmulq_f32(vmulq_f32(vx_orig_1, vhalf),
                                               vaddq_f32(verf_1, vone));

    vst1q_f32(output + 0 * 4, vy_0);
    vst1q_f32(output + 1 * 4, vy_1);
    output += 8;
  }
  for (; batch >= (4 * sizeof(float)); batch -= (4 * sizeof(float))) {
    const float32x4_t vx_orig = vld1q_f32(input);
    input += 4;

    // Clamp the inputs to the interpolation range.
    float32x4_t vx = vminq_f32(vmax_abs_x, vx_orig);
    vx = vmaxq_f32(vnegq_f32(vmax_abs_x), vx);

    // Since the polynomials are odd/even, we need x^2.
    const float32x4_t vx2 = vmulq_f32(vx, vx);

    // Evaluate the numerator polynomial p.
    float32x4_t vp = vfmaq_f32(valpha_9, vx2, valpha_11);
    vp = vfmaq_f32(valpha_7, vx2, vp);
    vp = vfmaq_f32(valpha_5, vx2, vp);
    vp = vfmaq_f32(valpha_3, vx2, vp);
    vp = vfmaq_f32(valpha_1, vx2, vp);
    vp = vmulq_f32(vx, vp);

    // Evaluate the denominator polynomial q.
    float32x4_t vq = vfmaq_f32(vbeta_8, vx2, vbeta_10);
    vq = vfmaq_f32(vbeta_6, vx2, vq);
    vq = vfmaq_f32(vbeta_4, vx2, vq);
    vq = vfmaq_f32(vbeta_2, vx2, vq);
    vq = vfmaq_f32(vone, vx2, vq);

    // Divide the numerator by the denominator and add one
    const float32x4_t verf =  vdivq_f32(vp, vq);

    // Add one to the rational interpolant, and multiply by 0.5 times the
    // original input.
    const float32x4_t vy = vmulq_f32(vmulq_f32(vx_orig, vhalf),
                                          vaddq_f32(verf, vone));

    vst1q_f32(output, vy);
    output += 4;
  }
  if (batch != 0) {
    float tail[4] = { 0, 0, 0, 0 };
    const size_t lanes = batch / sizeof(float);
    for (size_t i = 0; i < lanes; ++i) tail[i] = input[i];
    float32x4_t vx_orig = vld1q_f32(tail);

    // See above for comments.
    float32x4_t vx = vminq_f32(vmax_abs_x, vx_orig);
    vx = vmaxq_f32(vnegq_f32(vmax_abs_x), vx);
    const float32x4_t vx2 = vmulq_f32(vx, vx);
    float32x4_t vp = vfmaq_f32(valpha_9, vx2, valpha_11);
    vp = vfmaq_f32(valpha_7, vx2, vp);
    vp = vfmaq_f32(valpha_5, vx2, vp);
    vp = vfmaq_f32(valpha_3, vx2, vp);
    vp = vfmaq_f32(valpha_1, vx2, vp);
    vp = vmulq_f32(vx, vp);
    float32x4_t vq = vfmaq_f32(vbeta_8, vx2, vbeta_10);
    vq = vfmaq_f32(vbeta_6, vx2, vq);
    vq = vfmaq_f32(vbeta_4, vx2, vq);
    vq = vfmaq_f32(vbeta_2, vx2, vq);
    vq = vfmaq_f32(vone, vx2, vq);
    const float32x4_t verf =  vdivq_f32(vp, vq);
    const float32x4_t vy = vmulq_f32(vmulq_f32(vx_orig, vhalf),
                                          vaddq_f32(verf, vone));

    vst1q_f32(tail, vy);
    for (size_t i = 0; i < lanes; ++i) output[i] = tail[i];
  }
}

/* XNNPACK scalar rational u1; contraction disabled for this file. */
static float gelu_scalar(float original)
{
    const float cap = 5.1158981323e+00f;
    float x = original > cap ? cap : original;
    x = x < -cap ? -cap : x;
    const float xx = x * x;
    float p = xx * 4.5835321316e-08f + 1.2609783880e-05f;
    p = xx * p + 3.2973114867e-04f;
    p = xx * p + 9.3065137044e-03f;
    p = xx * p + 6.6972173750e-02f;
    p = xx * p + 7.9788452387e-01f;
    p = x * p;
    float q = xx * 1.1988805682e-06f + 7.2267655923e-05f;
    q = xx * q + 1.8622842617e-03f;
    q = xx * q + 2.8431978077e-02f;
    q = xx * q + 2.5060352683e-01f;
    q = xx * q + 1.0f;
    return (original * 0.5f) * (p / q + 1.0f);
}

static TEE_Result gelu_io(ta_layer_exec_ctx_t *ctx,
                          ta_value_t **input, ta_value_t **output)
{
    if (ta_backend_require_layer_io(ctx, 1, 1) != TEE_SUCCESS)
        return TEE_ERROR_BAD_PARAMETERS;
    *input = ta_backend_input(ctx, 0);
    *output = ta_backend_output(ctx, 0);
    if (!*input || !*output || !(*input)->data.ptr || !(*output)->data.ptr ||
        (*input)->data.dtype != CONFINFER_DTYPE_FP32 ||
        (*output)->data.dtype != CONFINFER_DTYPE_FP32 ||
        (*input)->data.shape.elem_count != (*output)->data.shape.elem_count ||
        (uint64_t)(*input)->data.shape.elem_count * sizeof(float) !=
            (*input)->data.byte_size ||
        (*input)->data.byte_size != (*output)->data.byte_size)
        return TEE_ERROR_BAD_PARAMETERS;
    return TEE_SUCCESS;
}

TEE_Result ta_execute_gelu_fp32(ta_layer_exec_ctx_t *ctx)
{
    ta_value_t *input = NULL, *output = NULL;
    TEE_Result result = gelu_io(ctx, &input, &output);
    if (result != TEE_SUCCESS) return result;
    const float *src = input->data.ptr;
    float *dst = output->data.ptr;
    for (uint32_t i = 0; i < input->data.shape.elem_count; ++i)
        dst[i] = gelu_scalar(src[i]);
    return TEE_SUCCESS;
}

TEE_Result ta_execute_gelu_fp32_neonfma_u8_range(
    ta_layer_exec_ctx_t *ctx, uint32_t element_begin, uint32_t element_count)
{
    ta_value_t *input = NULL, *output = NULL;
    TEE_Result result = gelu_io(ctx, &input, &output);
    if (result != TEE_SUCCESS) return result;
    if (!element_count || element_begin >= input->data.shape.elem_count ||
        element_count > input->data.shape.elem_count - element_begin)
        return TEE_ERROR_BAD_PARAMETERS;
    gelu_neon_u8((size_t)element_count * sizeof(float),
                 (const float *)input->data.ptr + element_begin,
                 (float *)output->data.ptr + element_begin);
    return TEE_SUCCESS;
}
