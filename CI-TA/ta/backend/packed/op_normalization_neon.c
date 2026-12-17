#include <arm_neon.h>
#include <tee_internal_api.h>

#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_math.h>

/*
 * XNNPACK correspondence:
 * - src/reference-packing.cc::xnn_pack_f32_vmulcaddc_w
 * - src/f32-vmulcaddc/f32-vmulcaddc-c8-minmax-neon-2x.c
 * Each c8 block stores 8 multipliers followed by 8 additive constants.
 */
TEE_Result ta_pack_batchnorm2d_fp32_c8(
    const float *weight, const float *bias, const float *mean,
    const float *variance, float eps, uint32_t channels, float *packed,
    uint32_t packed_bytes, float *temporary, uint32_t temporary_bytes)
{
    const uint32_t channel_tile = 8U;
    const uint64_t packed_channels_u64 =
        (((uint64_t)channels + channel_tile - 1U) / channel_tile) * channel_tile;
    const uint64_t expected_bytes =
        packed_channels_u64 * 2U * sizeof(float);
    uint32_t packed_channels = 0U;

    if (!weight || !bias || !mean || !variance || !packed || !temporary ||
        !channels || eps <= 0.0f || packed_channels_u64 > UINT32_MAX ||
        expected_bytes != packed_bytes ||
        (uint64_t)temporary_bytes < (uint64_t)channels * sizeof(float))
        return TEE_ERROR_BAD_PARAMETERS;
    packed_channels = (uint32_t)packed_channels_u64;
    TEE_MemMove(temporary, weight, channels * sizeof(float));
    for (uint32_t block = 0U; block < packed_channels; block += channel_tile) {
        float *scale = packed + 2U * block;
        float *shift = scale + channel_tile;
        for (uint32_t lane = 0U; lane < channel_tile; ++lane) {
            const uint32_t channel = block + lane;
            if (channel < channels) {
                scale[lane] = temporary[channel] /
                    ta_math_sqrt_f32(variance[channel] + eps);
                shift[lane] = bias[channel] - mean[channel] * scale[lane];
            } else {
                scale[lane] = 0.0f;
                shift[lane] = 0.0f;
            }
        }
    }
    return TEE_SUCCESS;
}

/* Inference BatchNorm is the fixed per-channel affine y=x*scale+shift. */
TEE_Result ta_execute_batchnorm2d_fp32_neon_range(ta_layer_exec_ctx_t *ctx,
                                                   uint32_t element_begin,
                                                   uint32_t element_count)
{
    const confinfer_model_image_batchnorm_attr_t *attr = NULL;
    ta_value_t *input = NULL;
    ta_value_t *output = NULL;
    ta_param_t *weight = NULL;
    const float *src = NULL;
    float *dst = NULL;
    uint32_t channel_stride = 0, end = 0, cursor = 0;

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_batchnorm_attr_t *)
        ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0);
    output = ta_backend_output(ctx, 0);
    weight = ta_backend_param_by_role(ctx, CONFINFER_PARAM_ROLE_WEIGHT);
    if (!attr || !input || !output || !input->data.ptr || !output->data.ptr ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        input->data.shape.ndim != 4U ||
        input->data.shape.elem_count != output->data.shape.elem_count ||
        input->data.shape.dims[1] != attr->num_features || !element_count ||
        element_begin > input->data.shape.elem_count ||
        element_count > input->data.shape.elem_count - element_begin ||
        !attr->affine || !weight || !weight->data.ptr ||
        weight->data.dtype != CONFINFER_DTYPE_FP32 ||
        weight->data.shape.elem_count != attr->num_features)
        return TEE_ERROR_BAD_PARAMETERS;

    src = (const float *)input->data.ptr;
    dst = (float *)output->data.ptr;
    channel_stride = input->data.shape.dims[2] * input->data.shape.dims[3];
    end = element_begin + element_count;
    cursor = element_begin;
    while (cursor < end) {
        const uint32_t channel = (cursor / channel_stride) % attr->num_features;
        const uint32_t channel_end = ((cursor / channel_stride) + 1U) * channel_stride;
        const uint32_t stop = channel_end < end ? channel_end : end;
        const float *packed = (const float *)weight->data.ptr;
        const uint32_t block = (channel / 8U) * 16U;
        const uint32_t lane = channel % 8U;
        const float scale = packed[block + lane];
        const float shift = packed[block + 8U + lane];
        const float32x4_t vscale = vdupq_n_f32(scale);
        const float32x4_t vshift = vdupq_n_f32(shift);

        for (; cursor + 4U <= stop; cursor += 4U)
            vst1q_f32(dst + cursor,
                      vmlaq_f32(vshift, vld1q_f32(src + cursor), vscale));
        for (; cursor < stop; ++cursor)
            dst[cursor] = src[cursor] * scale + shift;
    }
    return TEE_SUCCESS;
}

/*
 * XNNPACK correspondence:
 * - dispatcher/setup: operators/convolution-nhwc.c::reshape/setup_vmulcaddc
 * - scheduling: operator-run.c::xnn_compute_vmulcaddc over flattened NHW rows
 * - ukernel: f32-vmulcaddc-c8-minmax-neon-2x
 *
 * Inference BatchNorm supplies the same per-channel scale and bias relation.
 * ConfInfer derives these values from the protected BN parameters inside TEE,
 * then applies the c8/two-row NHWC loop without materializing an NCHW tensor.
 */
TEE_Result ta_execute_batchnorm2d_fp32_nhwc_neon_2x8_range(
    ta_layer_exec_ctx_t *ctx, uint32_t row_begin, uint32_t row_count)
{
    const confinfer_model_image_batchnorm_attr_t *attr = NULL;
    ta_value_t *input = NULL, *output = NULL;
    ta_param_t *weight = NULL;
    const float *src = NULL;
    float *dst = NULL;
    uint32_t channels = 0U, rows = 0U, c = 0U;

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_batchnorm_attr_t *)
        ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0);
    output = ta_backend_output(ctx, 0);
    weight = ta_backend_param_by_role(ctx, CONFINFER_PARAM_ROLE_WEIGHT);
    if (!attr || !input || !output || !input->data.ptr || !output->data.ptr ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        input->data.layout != CONFINFER_MODEL_IMAGE_LAYOUT_NHWC ||
        output->data.layout != CONFINFER_MODEL_IMAGE_LAYOUT_NHWC ||
        input->data.shape.ndim != 4U || output->data.shape.ndim != 4U ||
        input->data.shape.elem_count != output->data.shape.elem_count ||
        input->data.shape.dims[1] != attr->num_features ||
        input->data.shape.dims[0] != output->data.shape.dims[0] ||
        input->data.shape.dims[1] != output->data.shape.dims[1] ||
        input->data.shape.dims[2] != output->data.shape.dims[2] ||
        input->data.shape.dims[3] != output->data.shape.dims[3])
        return TEE_ERROR_BAD_PARAMETERS;

    channels = attr->num_features;
    rows = input->data.shape.elem_count / channels;
    if (!channels || !row_count || row_begin > rows || row_count > rows - row_begin ||
        !attr->affine || !weight || !weight->data.ptr ||
        weight->data.dtype != CONFINFER_DTYPE_FP32 ||
        weight->data.shape.elem_count != channels)
        return TEE_ERROR_BAD_PARAMETERS;

    src = (const float *)input->data.ptr;
    dst = (float *)output->data.ptr;
    for (; c + 8U <= channels; c += 8U) {
        const float *packed = (const float *)weight->data.ptr + 2U * c;
        const float32x4_t scale0 = vld1q_f32(packed);
        const float32x4_t scale1 = vld1q_f32(packed + 4U);
        const float32x4_t shift0 = vld1q_f32(packed + 8U);
        const float32x4_t shift1 = vld1q_f32(packed + 12U);
        uint32_t row = row_begin;
        for (; row + 2U <= row_begin + row_count; row += 2U) {
            const uint64_t offset0 = (uint64_t)row * channels + c;
            const uint64_t offset1 = offset0 + channels;
            vst1q_f32(dst + offset0,
                vfmaq_f32(shift0, vld1q_f32(src + offset0), scale0));
            vst1q_f32(dst + offset0 + 4U,
                vfmaq_f32(shift1, vld1q_f32(src + offset0 + 4U), scale1));
            vst1q_f32(dst + offset1,
                vfmaq_f32(shift0, vld1q_f32(src + offset1), scale0));
            vst1q_f32(dst + offset1 + 4U,
                vfmaq_f32(shift1, vld1q_f32(src + offset1 + 4U), scale1));
        }
        if (row < row_begin + row_count) {
            const uint64_t offset = (uint64_t)row * channels + c;
            vst1q_f32(dst + offset,
                vfmaq_f32(shift0, vld1q_f32(src + offset), scale0));
            vst1q_f32(dst + offset + 4U,
                vfmaq_f32(shift1, vld1q_f32(src + offset + 4U), scale1));
        }
    }
    if (c + 4U <= channels) {
        const float *packed = (const float *)weight->data.ptr + 2U * c;
        const float32x4_t scale = vld1q_f32(packed);
        const float32x4_t shift = vld1q_f32(packed + 8U);
        for (uint32_t row = row_begin; row < row_begin + row_count; ++row) {
            const uint64_t offset = (uint64_t)row * channels + c;
            vst1q_f32(dst + offset,
                vfmaq_f32(shift, vld1q_f32(src + offset), scale));
        }
        c += 4U;
    }
    for (; c < channels; ++c) {
        const float *packed = (const float *)weight->data.ptr + (c / 8U) * 16U;
        const float scale = packed[c % 8U];
        const float shift = packed[8U + c % 8U];
        for (uint32_t row = row_begin; row < row_begin + row_count; ++row) {
            const uint64_t offset = (uint64_t)row * channels + c;
            dst[offset] = src[offset] * scale + shift;
        }
    }
    return TEE_SUCCESS;
}

/* Reference: XNNPACK LayerNorm graph, f32-rsum neon-u16-acc4 and vsqrdiffc. */
static inline __attribute__((always_inline)) float32x4_t normalization_load4(
    const float *src, float32x4_t mean, int squared_difference)
{
    float32x4_t value = vld1q_f32(src);
    if (squared_difference) {
        value = vsubq_f32(value, mean);
        value = vmulq_f32(value, value);
    }
    return value;
}

static inline __attribute__((always_inline)) float normalization_reduce_u16(
    const float *src, uint32_t count, float mean, int squared_difference)
{
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const float32x4_t center = vdupq_n_f32(mean);
    uint32_t i = 0U;
    for (; count - i >= 16U; i += 16U) {
        acc0 = vaddq_f32(acc0, normalization_load4(src + i + 0U, center, squared_difference));
        acc1 = vaddq_f32(acc1, normalization_load4(src + i + 4U, center, squared_difference));
        acc2 = vaddq_f32(acc2, normalization_load4(src + i + 8U, center, squared_difference));
        acc3 = vaddq_f32(acc3, normalization_load4(src + i + 12U, center, squared_difference));
    }
    if (count - i >= 4U) {
        acc0 = vaddq_f32(acc0, normalization_load4(src + i, center, squared_difference));
        i += 4U;
    }
    if (count - i >= 4U) {
        acc1 = vaddq_f32(acc1, normalization_load4(src + i, center, squared_difference));
        i += 4U;
    }
    if (count - i >= 4U) {
        acc2 = vaddq_f32(acc2, normalization_load4(src + i, center, squared_difference));
        i += 4U;
    }
    const float32x4_t total = vaddq_f32(vaddq_f32(acc0, acc2), vaddq_f32(acc1, acc3));
    float32x2_t result = vadd_f32(vget_low_f32(total), vget_high_f32(total));
    if (count - i >= 2U) {
        float32x2_t value = vld1_f32(src + i);
        if (squared_difference) {
            value = vsub_f32(value, vget_low_f32(center));
            value = vmul_f32(value, value);
        }
        result = vadd_f32(result, value);
        i += 2U;
    }
    result = vpadd_f32(result, result);
    if (i < count) {
        float value = src[i];
        if (squared_difference) {
            value -= mean;
            value *= value;
        }
        result = vadd_f32(result, vdup_n_f32(value));
    }
    return vget_lane_f32(result, 0);
}

TEE_Result ta_execute_layernorm_fp32_neon_u16_range(
    ta_layer_exec_ctx_t *ctx, uint32_t row_begin, uint32_t row_count)
{
    const confinfer_model_image_norm_attr_t *attr = NULL;
    ta_value_t *input = NULL, *output = NULL;
    ta_param_t *weight = NULL, *bias = NULL;
    uint32_t features = 1U, rows = 0U;
    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_norm_attr_t *)
        ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0); output = ta_backend_output(ctx, 0);
    weight = ta_backend_param_by_role(ctx, CONFINFER_PARAM_ROLE_WEIGHT);
    bias = ta_backend_param_by_role(ctx, CONFINFER_PARAM_ROLE_BIAS);
    if (!attr || !input || !output || !input->data.ptr || !output->data.ptr ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        input->data.shape.elem_count != output->data.shape.elem_count ||
        !attr->normalized_ndim || attr->normalized_ndim > input->data.shape.ndim)
        return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t i = 0; i < attr->normalized_ndim; ++i) {
        const uint32_t dim = input->data.shape.dims[
            input->data.shape.ndim - attr->normalized_ndim + i];
        if (!dim || dim != attr->normalized_shape[i] || features > UINT32_MAX / dim)
            return TEE_ERROR_BAD_PARAMETERS;
        features *= dim;
    }
    rows = input->data.shape.elem_count / features;
    if (!row_count || row_begin > rows || row_count > rows - row_begin ||
        (attr->affine && (!weight || !bias || !weight->data.ptr || !bias->data.ptr ||
         weight->data.dtype != CONFINFER_DTYPE_FP32 ||
         bias->data.dtype != CONFINFER_DTYPE_FP32 ||
         weight->data.shape.elem_count != features ||
         bias->data.shape.elem_count != features)))
        return TEE_ERROR_BAD_PARAMETERS;

    const float *src = (const float *)input->data.ptr;
    float *dst = (float *)output->data.ptr;
    const float *gamma = attr->affine ? (const float *)weight->data.ptr : NULL;
    const float *beta = attr->affine ? (const float *)bias->data.ptr : NULL;
    for (uint32_t row = row_begin; row < row_begin + row_count; ++row) {
        const float *x = src + (uint64_t)row * features;
        float *y = dst + (uint64_t)row * features;
        const float mean = normalization_reduce_u16(x, features, 0.0f, 0) / (float)features;
        const float variance = normalization_reduce_u16(x, features, mean, 1) / (float)features;
        const float inv_std = 1.0f / ta_math_sqrt_f32(variance + attr->eps);
        const float32x4_t vmean = vdupq_n_f32(mean);
        const float32x4_t vinv = vdupq_n_f32(inv_std);
        uint32_t i = 0U;
        for (; i + 4U <= features; i += 4U) {
            float32x4_t value = vmulq_f32(vsubq_f32(vld1q_f32(x + i), vmean), vinv);
            if (attr->affine)
                value = vfmaq_f32(vld1q_f32(beta + i), value, vld1q_f32(gamma + i));
            vst1q_f32(y + i, value);
        }
        for (; i < features; ++i) {
            const float value = (x[i] - mean) * inv_std;
            y[i] = attr->affine ? value * gamma[i] + beta[i] : value;
        }
    }
    return TEE_SUCCESS;
}

TEE_Result ta_execute_groupnorm_fp32_neon_u16_range(
    ta_layer_exec_ctx_t *ctx, uint32_t row_begin, uint32_t row_count)
{
    const confinfer_model_image_norm_attr_t *attr = NULL;
    ta_value_t *input = NULL, *output = NULL;
    ta_param_t *weight = NULL, *bias = NULL;
    uint32_t inner = 1U, channels = 0U, channels_per_group = 0U;
    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_norm_attr_t *)
        ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0); output = ta_backend_output(ctx, 0);
    weight = ta_backend_param_by_role(ctx, CONFINFER_PARAM_ROLE_WEIGHT);
    bias = ta_backend_param_by_role(ctx, CONFINFER_PARAM_ROLE_BIAS);
    if (!attr || !input || !output || !input->data.ptr || !output->data.ptr ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 || input->data.shape.ndim < 3U ||
        input->data.shape.elem_count != output->data.shape.elem_count)
        return TEE_ERROR_BAD_PARAMETERS;
    channels = input->data.shape.dims[1];
    if (!attr->num_groups || channels != attr->num_channels ||
        channels % attr->num_groups != 0U)
        return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t i = 2U; i < input->data.shape.ndim; ++i) {
        if (!input->data.shape.dims[i] || inner > UINT32_MAX / input->data.shape.dims[i])
            return TEE_ERROR_BAD_PARAMETERS;
        inner *= input->data.shape.dims[i];
    }
    channels_per_group = channels / attr->num_groups;
    const uint32_t features = channels_per_group * inner;
    const uint32_t rows = input->data.shape.dims[0] * attr->num_groups;
    if (!row_count || row_begin > rows || row_count > rows - row_begin ||
        (attr->affine && (!weight || !bias || !weight->data.ptr || !bias->data.ptr ||
         weight->data.shape.elem_count != channels ||
         bias->data.shape.elem_count != channels)))
        return TEE_ERROR_BAD_PARAMETERS;

    const float *src = (const float *)input->data.ptr;
    float *dst = (float *)output->data.ptr;
    const float *gamma = attr->affine ? (const float *)weight->data.ptr : NULL;
    const float *beta = attr->affine ? (const float *)bias->data.ptr : NULL;
    for (uint32_t row = row_begin; row < row_begin + row_count; ++row) {
        const uint32_t group = row % attr->num_groups;
        const float *x = src + (uint64_t)row * features;
        float *y = dst + (uint64_t)row * features;
        const float mean = normalization_reduce_u16(x, features, 0.0f, 0) / (float)features;
        const float variance = normalization_reduce_u16(x, features, mean, 1) / (float)features;
        const float inv_std = 1.0f / ta_math_sqrt_f32(variance + attr->eps);
        for (uint32_t c = 0U; c < channels_per_group; ++c) {
            const uint32_t channel = group * channels_per_group + c;
            const float scale = attr->affine ? gamma[channel] * inv_std : inv_std;
            const float shift = attr->affine ? beta[channel] : 0.0f;
            const float32x4_t vmean = vdupq_n_f32(mean);
            const float32x4_t vscale = vdupq_n_f32(scale);
            const float32x4_t vshift = vdupq_n_f32(shift);
            uint32_t i = 0U;
            for (; i + 4U <= inner; i += 4U)
                vst1q_f32(y + (uint64_t)c * inner + i,
                    vfmaq_f32(vshift, vsubq_f32(vld1q_f32(x + (uint64_t)c * inner + i), vmean), vscale));
            for (; i < inner; ++i)
                y[(uint64_t)c * inner + i] =
                    (x[(uint64_t)c * inner + i] - mean) * scale + shift;
        }
    }
    return TEE_SUCCESS;
}
