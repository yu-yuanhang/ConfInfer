#include <arm_neon.h>
#include <tee_internal_api.h>

#include <backend/confinfer_ta_backend_common.h>

static inline TEE_Result execute_binary_fp32_neon_u8_range(
    ta_layer_exec_ctx_t *ctx, uint32_t element_begin, uint32_t element_count,
    bool multiply)
{
    ta_value_t *lhs = NULL;
    ta_value_t *rhs = NULL;
    ta_value_t *output = NULL;
    const float *a = NULL;
    const float *b = NULL;
    float *dst = NULL;
    uint32_t i = 0;
    uint32_t end = 0;

    if (!ctx || TEE_SUCCESS != ta_backend_require_layer_io(ctx, 2, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    lhs = ta_backend_input(ctx, 0);
    rhs = ta_backend_input(ctx, 1);
    output = ta_backend_output(ctx, 0);
    if (!lhs || !rhs || !output || !lhs->data.ptr || !rhs->data.ptr ||
        !output->data.ptr || lhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        rhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        lhs->data.shape.elem_count != rhs->data.shape.elem_count ||
        lhs->data.shape.elem_count != output->data.shape.elem_count ||
        !element_count || element_begin > lhs->data.shape.elem_count ||
        element_count > lhs->data.shape.elem_count - element_begin)
        return TEE_ERROR_BAD_PARAMETERS;

    a = (const float *)lhs->data.ptr;
    b = (const float *)rhs->data.ptr;
    dst = (float *)output->data.ptr;
    end = element_begin + element_count;
    for (i = element_begin; i + 8U <= end; i += 8U) {
        const float32x4_t a0 = vld1q_f32(a + i);
        const float32x4_t b0 = vld1q_f32(b + i);
        const float32x4_t a1 = vld1q_f32(a + i + 4U);
        const float32x4_t b1 = vld1q_f32(b + i + 4U);
        vst1q_f32(dst + i, multiply ? vmulq_f32(a0, b0) : vaddq_f32(a0, b0));
        vst1q_f32(dst + i + 4U,
                  multiply ? vmulq_f32(a1, b1) : vaddq_f32(a1, b1));
    }
    for (; i + 4U <= end; i += 4U) {
        const float32x4_t av = vld1q_f32(a + i);
        const float32x4_t bv = vld1q_f32(b + i);
        vst1q_f32(dst + i, multiply ? vmulq_f32(av, bv) : vaddq_f32(av, bv));
    }
    for (; i < end; ++i)
        dst[i] = multiply ? a[i] * b[i] : a[i] + b[i];
    return TEE_SUCCESS;
}

TEE_Result ta_execute_add_fp32_neon_u8_range(ta_layer_exec_ctx_t *ctx,
                                              uint32_t element_begin,
                                              uint32_t element_count)
{
    static const float one = 1.0f;
    const confinfer_model_image_add_attr_t *attr =
        (const confinfer_model_image_add_attr_t *)ta_backend_attr(ctx, sizeof(*attr));
    if (!attr || TEE_MemCompare(&attr->alpha, &one, sizeof(one)) != 0)
        return TEE_ERROR_BAD_PARAMETERS;
    return execute_binary_fp32_neon_u8_range(ctx, element_begin, element_count, false);
}

TEE_Result ta_execute_mul_fp32_neon_u8_range(ta_layer_exec_ctx_t *ctx,
                                              uint32_t element_begin,
                                              uint32_t element_count)
{
    return execute_binary_fp32_neon_u8_range(ctx, element_begin, element_count, true);
}

TEE_Result ta_execute_bias_add_fp32_neon_u8_range(ta_layer_exec_ctx_t *ctx,
                                                   uint32_t element_begin,
                                                   uint32_t element_count)
{
    const confinfer_model_image_bias_add_attr_t *attr = NULL;
    ta_value_t *input = NULL;
    ta_value_t *output = NULL;
    ta_param_t *bias = NULL;
    const float *src = NULL;
    const float *bias_data = NULL;
    float *dst = NULL;
    int32_t axis = 0;
    uint32_t inner = 1U;
    uint32_t axis_size = 0U;
    uint32_t cursor = element_begin;
    uint32_t end = 0U;

    if (!ctx || TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_bias_add_attr_t *)
        ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0);
    output = ta_backend_output(ctx, 0);
    bias = ta_backend_param_by_role(ctx, CONFINFER_PARAM_ROLE_BIAS);
    if (!attr || !input || !output || !bias || !input->data.ptr ||
        !output->data.ptr || !bias->data.ptr ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        bias->data.dtype != CONFINFER_DTYPE_FP32 || !input->data.shape.ndim ||
        input->data.shape.elem_count != output->data.shape.elem_count ||
        !element_count || element_begin > input->data.shape.elem_count ||
        element_count > input->data.shape.elem_count - element_begin)
        return TEE_ERROR_BAD_PARAMETERS;

    axis = attr->dim;
    if (axis < 0)
        axis += (int32_t)input->data.shape.ndim;
    if (axis < 0 || axis >= (int32_t)input->data.shape.ndim)
        return TEE_ERROR_BAD_PARAMETERS;
    axis_size = input->data.shape.dims[(uint32_t)axis];
    if (!axis_size || axis_size != attr->size ||
        bias->data.shape.elem_count != axis_size)
        return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t i = (uint32_t)axis + 1U; i < input->data.shape.ndim; ++i)
        inner *= input->data.shape.dims[i];

    src = (const float *)input->data.ptr;
    bias_data = (const float *)bias->data.ptr;
    dst = (float *)output->data.ptr;
    end = element_begin + element_count;
    while (cursor < end) {
        const uint32_t axis_index = (cursor / inner) % axis_size;
        const uint32_t offset_in_axis = cursor % inner;
        uint32_t count = inner - offset_in_axis;
        uint32_t i = cursor;

        if (count > end - cursor)
            count = end - cursor;
        if (inner == 1U) {
            count = axis_size - axis_index;
            if (count > end - cursor)
                count = end - cursor;
            for (; i + 8U <= cursor + count; i += 8U) {
                vst1q_f32(dst + i, vaddq_f32(vld1q_f32(src + i),
                                             vld1q_f32(bias_data + axis_index + i - cursor)));
                vst1q_f32(dst + i + 4U, vaddq_f32(vld1q_f32(src + i + 4U),
                                                  vld1q_f32(bias_data + axis_index + i - cursor + 4U)));
            }
            for (; i < cursor + count; ++i)
                dst[i] = src[i] + bias_data[axis_index + i - cursor];
        } else {
            const float32x4_t vbias = vdupq_n_f32(bias_data[axis_index]);
            for (; i + 8U <= cursor + count; i += 8U) {
                vst1q_f32(dst + i, vaddq_f32(vld1q_f32(src + i), vbias));
                vst1q_f32(dst + i + 4U,
                          vaddq_f32(vld1q_f32(src + i + 4U), vbias));
            }
            for (; i + 4U <= cursor + count; i += 4U)
                vst1q_f32(dst + i, vaddq_f32(vld1q_f32(src + i), vbias));
            for (; i < cursor + count; ++i)
                dst[i] = src[i] + bias_data[axis_index];
        }
        cursor += count;
    }
    return TEE_SUCCESS;
}

/* Reference: XNNPACK f32-vmulc neon u8; bounded tail staging. */
TEE_Result ta_execute_mulc_fp32_neon_u8_range(ta_layer_exec_ctx_t *ctx,
                                            uint32_t begin, uint32_t count)
{
    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 2, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    const ta_value_t *a = ta_backend_input(ctx, 0);
    const ta_value_t *b = ta_backend_input(ctx, 1);
    ta_value_t *out = ta_backend_output(ctx, 0);
    if (!a || !b || !out || !a->data.ptr || !b->data.ptr || !out->data.ptr ||
        a->data.dtype != CONFINFER_DTYPE_FP32 || b->data.dtype != CONFINFER_DTYPE_FP32 ||
        out->data.dtype != CONFINFER_DTYPE_FP32)
        return TEE_ERROR_BAD_PARAMETERS;
    if (a->data.shape.elem_count == 1U) {
        const ta_value_t *swap = a; a = b; b = swap;
    }
    if (b->data.shape.elem_count != 1U ||
        a->data.shape.elem_count != out->data.shape.elem_count || !count ||
        begin > out->data.shape.elem_count || count > out->data.shape.elem_count - begin)
        return TEE_ERROR_BAD_PARAMETERS;
    const float *src = (const float *)a->data.ptr + begin;
    float *dst = (float *)out->data.ptr + begin;
    const float32x4_t vb = vld1q_dup_f32((const float *)b->data.ptr);
    while (count >= 8U) {
        const float32x4_t a0 = vld1q_f32(src);
        const float32x4_t a1 = vld1q_f32(src + 4);
        vst1q_f32(dst, vmulq_f32(a0, vb));
        vst1q_f32(dst + 4, vmulq_f32(a1, vb));
        src += 8; dst += 8; count -= 8;
    }
    if (count >= 4U) {
        vst1q_f32(dst, vmulq_f32(vld1q_f32(src), vb));
        src += 4; dst += 4; count -= 4;
    }
    if (count) {
        float tail[4] = {0};
        for (uint32_t i = 0; i < count; ++i) tail[i] = src[i];
        vst1q_f32(tail, vmulq_f32(vld1q_f32(tail), vb));
        for (uint32_t i = 0; i < count; ++i) dst[i] = tail[i];
    }
    return TEE_SUCCESS;
}
