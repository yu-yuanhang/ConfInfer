/* 参考 XNNPACK f32-vtanh rational-9-8-div u16 and scalar u1. */
#include <arm_neon.h>
#include <stddef.h>
#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>

static void tanh_neon_u16(size_t batch, const float *input, float *output)
{

    const float32x4_t vmax_x = vdupq_n_f32(7.9807181358e+00f);
    const float32x4_t vmin_x = vdupq_n_f32(-7.9807181358e+00f);

  const float32x4_t valpha_3 = vdupq_n_f32(1.3412411511e-01f);
  const float32x4_t valpha_5 = vdupq_n_f32(3.5330520477e-03f);
  const float32x4_t valpha_7 = vdupq_n_f32(2.1235626264e-05f);
  const float32x4_t valpha_9 = vdupq_n_f32(1.4248920266e-08f);

  const float32x4_t vbeta_2 = vdupq_n_f32(4.6745735407e-01f);
  const float32x4_t vbeta_4 = vdupq_n_f32(2.6018999517e-02f);
  const float32x4_t vbeta_6 = vdupq_n_f32(3.3472978976e-04f);
  const float32x4_t vbeta_8 = vdupq_n_f32(8.1365948290e-07f);

  const float32x4_t vone = vdupq_n_f32(1.0f);

  for (; batch >= 16 * sizeof(float); batch -= 16 * sizeof(float)) {
    float32x4_t vx_0 = vld1q_f32(input + 0 * 4);
    float32x4_t vx_1 = vld1q_f32(input + 1 * 4);
    float32x4_t vx_2 = vld1q_f32(input + 2 * 4);
    float32x4_t vx_3 = vld1q_f32(input + 3 * 4);
    input += 16;

    vx_0 = vminq_f32(vmax_x, vx_0);
    vx_1 = vminq_f32(vmax_x, vx_1);
    vx_2 = vminq_f32(vmax_x, vx_2);
    vx_3 = vminq_f32(vmax_x, vx_3);
    vx_0 = vmaxq_f32(vmin_x, vx_0);
    vx_1 = vmaxq_f32(vmin_x, vx_1);
    vx_2 = vmaxq_f32(vmin_x, vx_2);
    vx_3 = vmaxq_f32(vmin_x, vx_3);

    const float32x4_t vx2_0 = vmulq_f32(vx_0, vx_0);
    const float32x4_t vx2_1 = vmulq_f32(vx_1, vx_1);
    const float32x4_t vx2_2 = vmulq_f32(vx_2, vx_2);
    const float32x4_t vx2_3 = vmulq_f32(vx_3, vx_3);

    float32x4_t vp_0 = vfmaq_f32(valpha_7, vx2_0, valpha_9);
    float32x4_t vp_1 = vfmaq_f32(valpha_7, vx2_1, valpha_9);
    float32x4_t vp_2 = vfmaq_f32(valpha_7, vx2_2, valpha_9);
    float32x4_t vp_3 = vfmaq_f32(valpha_7, vx2_3, valpha_9);
    vp_0 = vfmaq_f32(valpha_5, vx2_0, vp_0);
    vp_1 = vfmaq_f32(valpha_5, vx2_1, vp_1);
    vp_2 = vfmaq_f32(valpha_5, vx2_2, vp_2);
    vp_3 = vfmaq_f32(valpha_5, vx2_3, vp_3);
    vp_0 = vfmaq_f32(valpha_3, vx2_0, vp_0);
    vp_1 = vfmaq_f32(valpha_3, vx2_1, vp_1);
    vp_2 = vfmaq_f32(valpha_3, vx2_2, vp_2);
    vp_3 = vfmaq_f32(valpha_3, vx2_3, vp_3);
    vp_0 = vfmaq_f32(vone, vx2_0, vp_0);
    vp_1 = vfmaq_f32(vone, vx2_1, vp_1);
    vp_2 = vfmaq_f32(vone, vx2_2, vp_2);
    vp_3 = vfmaq_f32(vone, vx2_3, vp_3);
    vp_0 = vmulq_f32(vx_0, vp_0);
    vp_1 = vmulq_f32(vx_1, vp_1);
    vp_2 = vmulq_f32(vx_2, vp_2);
    vp_3 = vmulq_f32(vx_3, vp_3);

    float32x4_t vq_0 = vfmaq_f32(vbeta_6, vx2_0, vbeta_8);
    float32x4_t vq_1 = vfmaq_f32(vbeta_6, vx2_1, vbeta_8);
    float32x4_t vq_2 = vfmaq_f32(vbeta_6, vx2_2, vbeta_8);
    float32x4_t vq_3 = vfmaq_f32(vbeta_6, vx2_3, vbeta_8);
    vq_0 = vfmaq_f32(vbeta_4, vx2_0, vq_0);
    vq_1 = vfmaq_f32(vbeta_4, vx2_1, vq_1);
    vq_2 = vfmaq_f32(vbeta_4, vx2_2, vq_2);
    vq_3 = vfmaq_f32(vbeta_4, vx2_3, vq_3);
    vq_0 = vfmaq_f32(vbeta_2, vx2_0, vq_0);
    vq_1 = vfmaq_f32(vbeta_2, vx2_1, vq_1);
    vq_2 = vfmaq_f32(vbeta_2, vx2_2, vq_2);
    vq_3 = vfmaq_f32(vbeta_2, vx2_3, vq_3);
    vq_0 = vfmaq_f32(vone, vx2_0, vq_0);
    vq_1 = vfmaq_f32(vone, vx2_1, vq_1);
    vq_2 = vfmaq_f32(vone, vx2_2, vq_2);
    vq_3 = vfmaq_f32(vone, vx2_3, vq_3);

    const float32x4_t vy_0 = vdivq_f32(vp_0, vq_0);
    const float32x4_t vy_1 = vdivq_f32(vp_1, vq_1);
    const float32x4_t vy_2 = vdivq_f32(vp_2, vq_2);
    const float32x4_t vy_3 = vdivq_f32(vp_3, vq_3);

    vst1q_f32(output + 0 * 4, vy_0);
    vst1q_f32(output + 1 * 4, vy_1);
    vst1q_f32(output + 2 * 4, vy_2);
    vst1q_f32(output + 3 * 4, vy_3);
    output += 16;
  }
  for (; batch >= (4 * sizeof(float)); batch -= (4 * sizeof(float))) {
    float32x4_t vx = vld1q_f32(input);
    input += 4;

    vx = vminq_f32(vmax_x, vx);
    vx = vmaxq_f32(vmin_x, vx);

    const float32x4_t vx2 = vmulq_f32(vx, vx);

    float32x4_t vp = vfmaq_f32(valpha_7, vx2, valpha_9);
    vp = vfmaq_f32(valpha_5, vx2, vp);
    vp = vfmaq_f32(valpha_3, vx2, vp);
    vp = vfmaq_f32(vone, vx2, vp);
    vp = vmulq_f32(vx, vp);

    float32x4_t vq = vfmaq_f32(vbeta_6, vx2, vbeta_8);
    vq = vfmaq_f32(vbeta_4, vx2, vq);
    vq = vfmaq_f32(vbeta_2, vx2, vq);
    vq = vfmaq_f32(vone, vx2, vq);

    const float32x4_t vy =  vdivq_f32(vp, vq);

    vst1q_f32(output, vy);
    output += 4;
  }
  if (batch != 0) {
    const size_t lanes = batch / sizeof(float);
    float tail[4] = {0};
    for (size_t i = 0; i < lanes; ++i) tail[i] = input[i];
    float32x4_t vx = vld1q_f32(tail);

    vx = vminq_f32(vmax_x, vx);
    vx = vmaxq_f32(vmin_x, vx);

    const float32x4_t vx2 = vmulq_f32(vx, vx);

    float32x4_t vp = vfmaq_f32(valpha_7, vx2, valpha_9);
    vp = vfmaq_f32(valpha_5, vx2, vp);
    vp = vfmaq_f32(valpha_3, vx2, vp);
    vp = vfmaq_f32(vone, vx2, vp);
    vp = vmulq_f32(vx, vp);

    float32x4_t vq = vfmaq_f32(vbeta_6, vx2, vbeta_8);
    vq = vfmaq_f32(vbeta_4, vx2, vq);
    vq = vfmaq_f32(vbeta_2, vx2, vq);
    vq = vfmaq_f32(vone, vx2, vq);

    const float32x4_t vy =  vdivq_f32(vp, vq);

    vst1q_f32(tail, vy);
    for (size_t i = 0; i < lanes; ++i) output[i] = tail[i];
  }
}

static float tanh_scalar(float x)
{
    const float cap = 7.8522667885e+00f;
    x = x > cap ? cap : x;
    x = x < -cap ? -cap : x;
    const float xx = x * x;
    float p = xx * 1.4248920266e-08f + 2.1235626264e-05f;
    p = xx * p + 3.5330520477e-03f;
    p = xx * p + 1.3412411511e-01f;
    p = xx * p + 1.0f;
    p = x * p;
    float q = xx * 8.1365948290e-07f + 3.3472978976e-04f;
    q = xx * q + 2.6018999517e-02f;
    q = xx * q + 4.6745735407e-01f;
    q = xx * q + 1.0f;
    return p / q;
}

static TEE_Result tanh_io(ta_layer_exec_ctx_t *ctx,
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
        (*input)->data.byte_size != (*output)->data.byte_size ||
        (*input)->data.shape.ndim > CONFINFER_VALUE_MAX_DIMS ||
        (*input)->data.shape.ndim != (*output)->data.shape.ndim)
        return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t d = 0; d < (*input)->data.shape.ndim; ++d)
        if ((*input)->data.shape.dims[d] != (*output)->data.shape.dims[d])
            return TEE_ERROR_BAD_PARAMETERS;
    return TEE_SUCCESS;
}

TEE_Result ta_execute_tanh_fp32(ta_layer_exec_ctx_t *ctx)
{
    ta_value_t *input = NULL, *output = NULL;
    TEE_Result result = tanh_io(ctx, &input, &output);
    if (result != TEE_SUCCESS) return result;
    const float *src = input->data.ptr;
    float *dst = output->data.ptr;
    for (uint32_t i = 0; i < input->data.shape.elem_count; ++i)
        dst[i] = tanh_scalar(src[i]);
    return TEE_SUCCESS;
}

TEE_Result ta_execute_tanh_fp32_neonfma_u16_range(
    ta_layer_exec_ctx_t *ctx, uint32_t element_begin, uint32_t element_count)
{
    ta_value_t *input = NULL, *output = NULL;
    TEE_Result result = tanh_io(ctx, &input, &output);
    if (result != TEE_SUCCESS) return result;
    if (!element_count || element_begin >= input->data.shape.elem_count ||
        element_count > input->data.shape.elem_count - element_begin)
        return TEE_ERROR_BAD_PARAMETERS;
    tanh_neon_u16((size_t)element_count * sizeof(float),
                 (const float *)input->data.ptr + element_begin,
                 (float *)output->data.ptr + element_begin);
    return TEE_SUCCESS;
}
