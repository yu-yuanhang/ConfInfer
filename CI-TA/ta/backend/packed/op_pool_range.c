#include <float.h>
#include <arm_neon.h>
#include "reduce_neon.h"
#include <tee_internal_api.h>

#include <backend/confinfer_ta_backend_common.h>

/* XNNPACK contiguous reduce over KH and KW in [NC, OH, KH, OW, KW]. */
TEE_Result ta_execute_adaptive_pool_reduce(ta_layer_exec_ctx_t *ctx,
                                           uint32_t begin, uint32_t count)
{
    if (ta_backend_require_layer_io(ctx, 1, 1) != TEE_SUCCESS)
        return TEE_ERROR_BAD_PARAMETERS;
    const ta_value_t *x = ta_backend_input(ctx, 0);
    ta_value_t *y = ta_backend_output(ctx, 0);
    if (!x || !y || !x->data.ptr || !y->data.ptr || !count ||
        begin >= y->data.shape.elem_count || count > y->data.shape.elem_count - begin)
        return TEE_ERROR_BAD_PARAMETERS;

    const bool mean = ctx->layer->layer_type == CONFINFER_LAYER_ADAPTIVEAVGPOOL2D;
    const uint32_t ih = x->data.shape.dims[2], iw = x->data.shape.dims[3];
    const uint32_t oh = y->data.shape.dims[2], ow = y->data.shape.dims[3];
    const uint32_t kh = ih / oh, kw = iw / ow;
    const uint32_t rows = ow == 1U ? 1U : kh;
    const uint32_t width = ow == 1U ? kh * kw : kw;
    const float scale = 1.0f / (float)(kh * kw);
    const float *src = x->data.ptr;
    float *dst = y->data.ptr;
    for (uint32_t i = begin; i < begin + count; ++i) {
        const float *window = src + (i / ow) * kh * iw + (i % ow) * kw;
        float value = mean ? 0.0f : -FLT_MAX;
        for (uint32_t row = 0; row < rows; ++row) {
            const float *line = window + row * iw;
            if (mean)
                value += ta_reduce_sum_u16(line, width, 0.0f, 0) * scale;
            else
                value = ta_reduce_max_u16(line, width, value);
        }
        dst[i] = value;
    }
    return TEE_SUCCESS;
}

static TEE_Result execute_pool_range(ta_layer_exec_ctx_t *ctx,
                                     uint32_t begin, uint32_t count,
                                     bool average)
{
    const confinfer_model_image_pool_attr_t *attr = NULL;
    ta_value_t *input = NULL, *output = NULL;
    const float *src = NULL;
    float *dst = NULL;
    uint32_t end = 0, index = 0;
    int32_t pad_top = 0, pad_left = 0;

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_pool_attr_t *)ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0);
    output = ta_backend_output(ctx, 0);
    if (!attr || !input || !output || !input->data.ptr || !output->data.ptr ||
        attr->spatial_dim != 2U || attr->return_indices ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        input->data.shape.ndim != 4U || output->data.shape.ndim != 4U ||
        !count || begin > output->data.shape.elem_count ||
        count > output->data.shape.elem_count - begin)
        return TEE_ERROR_BAD_PARAMETERS;
    if (attr->padding_count == 2U) {
        pad_top = attr->padding[0]; pad_left = attr->padding[1];
    } else if (attr->padding_count >= 4U) {
        pad_top = attr->padding[0]; pad_left = attr->padding[2];
    }
    src = (const float *)input->data.ptr;
    dst = (float *)output->data.ptr;
    end = begin + count;
    for (index = begin; index < end; ++index) {
        uint32_t rem = index;
        const uint32_t ow = rem % output->data.shape.dims[3]; rem /= output->data.shape.dims[3];
        const uint32_t oh = rem % output->data.shape.dims[2]; rem /= output->data.shape.dims[2];
        const uint32_t c = rem % output->data.shape.dims[1];
        const uint32_t n = rem / output->data.shape.dims[1];
        float value = average ? 0.0f : -FLT_MAX;
        uint32_t divisor = 0;
        for (uint32_t kh = 0; kh < attr->kernel_size[0]; ++kh) {
            const int32_t ih = (int32_t)(oh * attr->stride[0] + kh * attr->dilation[0]) - pad_top;
            for (uint32_t kw = 0; kw < attr->kernel_size[1]; ++kw) {
                const int32_t iw = (int32_t)(ow * attr->stride[1] + kw * attr->dilation[1]) - pad_left;
                if (ih < 0 || iw < 0 || ih >= (int32_t)input->data.shape.dims[2] ||
                    iw >= (int32_t)input->data.shape.dims[3]) {
                    if (average && attr->count_include_pad) ++divisor;
                    continue;
                }
                const float x = src[((n * input->data.shape.dims[1] + c) *
                    input->data.shape.dims[2] + (uint32_t)ih) *
                    input->data.shape.dims[3] + (uint32_t)iw];
                if (average) { value += x; ++divisor; }
                else if (x > value) value = x;
            }
        }
        if (average) {
            if (attr->divisor_override) divisor = attr->divisor_override;
            if (!divisor) return TEE_ERROR_BAD_PARAMETERS;
            value /= (float)divisor;
        }
        dst[index] = value;
    }
    return TEE_SUCCESS;
}

TEE_Result ta_execute_maxpool2d_fp32_range(ta_layer_exec_ctx_t *ctx,
                                           uint32_t begin, uint32_t count)
{
    return execute_pool_range(ctx, begin, count, false);
}

TEE_Result ta_execute_avgpool2d_fp32_range(ta_layer_exec_ctx_t *ctx,
                                           uint32_t begin, uint32_t count)
{
    return execute_pool_range(ctx, begin, count, true);
}

TEE_Result ta_build_pool2d_fp32_indirection_range(
    const confinfer_model_image_pool_attr_t *attr, const ta_value_t *input,
    const ta_value_t *output, const float *nhwc_input, const float **indirection,
    uint32_t indirection_bytes, uint32_t output_begin, uint32_t output_count)
{
    uint32_t output_pixels = 0, kernel_elements = 0;
    int32_t pad_top = 0, pad_left = 0;
    if (!attr || !input || !output || !nhwc_input || !indirection ||
        attr->spatial_dim != 2U || attr->padding_count < 2U ||
        attr->dilation[0] != 1U || attr->dilation[1] != 1U ||
        input->data.shape.ndim != 4U || output->data.shape.ndim != 4U) return TEE_ERROR_BAD_PARAMETERS;
    {
        const uint64_t output_pixels64 =
            (uint64_t)output->data.shape.dims[2] * output->data.shape.dims[3];
        const uint64_t kernel_elements64 =
            (uint64_t)attr->kernel_size[0] * attr->kernel_size[1];
        if (!output_pixels64 || output_pixels64 > UINT32_MAX ||
            !kernel_elements64 || kernel_elements64 > 9U) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        output_pixels = (uint32_t)output_pixels64;
        kernel_elements = (uint32_t)kernel_elements64;
    }
    if (attr->padding_count == 2U) {
        pad_top = attr->padding[0];
        pad_left = attr->padding[1];
    } else if (attr->padding_count == 4U) {
        pad_top = attr->padding[0];
        pad_left = attr->padding[2];
    }
    if (pad_top < 0 || pad_left < 0 ||
        (uint64_t)output_pixels * kernel_elements * sizeof(void *) != indirection_bytes ||
        !output_count || output_begin >= output_pixels ||
        output_count > output_pixels - output_begin) return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t p = output_begin; p < output_begin + output_count; ++p) {
        const uint32_t oh = p / output->data.shape.dims[3];
        const uint32_t ow = p % output->data.shape.dims[3];
        for (uint32_t kh = 0; kh < attr->kernel_size[0]; ++kh) {
            for (uint32_t kw = 0; kw < attr->kernel_size[1]; ++kw) {
                const int32_t ih = (int32_t)(oh * attr->stride[0] +
                    kh * attr->dilation[0]) - pad_top;
                const int32_t iw = (int32_t)(ow * attr->stride[1] +
                    kw * attr->dilation[1]) - pad_left;
                const uint64_t index = (uint64_t)p * kernel_elements +
                    kh * attr->kernel_size[1] + kw;
                if (ih < 0 || iw < 0 || ih >= (int32_t)input->data.shape.dims[2] ||
                    iw >= (int32_t)input->data.shape.dims[3]) {
                    indirection[index] = NULL;
                } else {
                    indirection[index] = nhwc_input +
                        ((uint64_t)(uint32_t)ih * input->data.shape.dims[3] +
                         (uint32_t)iw) * input->data.shape.dims[1];
                }
            }
        }
    }
    return TEE_SUCCESS;
}

typedef struct pool_nhwc_context {
    confinfer_model_image_pool_attr_t attr_storage;
    const confinfer_model_image_pool_attr_t *attr;
    ta_value_t *input;
    ta_value_t *output;
    uint32_t output_pixels;
    uint32_t kernel_elements;
    uint32_t items;
    float *output_data;
} pool_nhwc_context_t;

static TEE_Result get_fixed_pool_attr(ta_layer_exec_ctx_t *ctx,
                                      pool_nhwc_context_t *pool)
{
    if (ctx->layer->layer_type == CONFINFER_LAYER_MAXPOOL2D ||
        ctx->layer->layer_type == CONFINFER_LAYER_AVGPOOL2D) {
        pool->attr = (const confinfer_model_image_pool_attr_t *)
            ta_backend_attr(ctx, sizeof(*pool->attr));
        return pool->attr ? TEE_SUCCESS : TEE_ERROR_BAD_PARAMETERS;
    }
    if (ctx->layer->layer_type == CONFINFER_LAYER_ADAPTIVEMAXPOOL2D ||
        ctx->layer->layer_type == CONFINFER_LAYER_ADAPTIVEAVGPOOL2D) {
        const confinfer_model_image_adaptive_pool_attr_t *adaptive =
            (const confinfer_model_image_adaptive_pool_attr_t *)
                ta_backend_attr(ctx, sizeof(*adaptive));
        ta_value_t *input = ta_backend_input(ctx, 0);
        ta_value_t *output = ta_backend_output(ctx, 0);
        if (!adaptive || !input || !output || adaptive->return_indices ||
            adaptive->output_ndim == 0U || adaptive->output_ndim > 2U ||
            adaptive->output_size[0] != output->data.shape.dims[2] ||
            (adaptive->output_ndim == 1U ? adaptive->output_size[0] :
                                          adaptive->output_size[1]) !=
                output->data.shape.dims[3] ||
            !output->data.shape.dims[2] || !output->data.shape.dims[3] ||
            input->data.shape.dims[2] % output->data.shape.dims[2] != 0U ||
            input->data.shape.dims[3] % output->data.shape.dims[3] != 0U)
            return TEE_ERROR_BAD_PARAMETERS;
        pool->attr_storage.spatial_dim = 2U;
        pool->attr_storage.kernel_size[0] =
            input->data.shape.dims[2] / output->data.shape.dims[2];
        pool->attr_storage.kernel_size[1] =
            input->data.shape.dims[3] / output->data.shape.dims[3];
        if ((uint64_t)pool->attr_storage.kernel_size[0] *
                pool->attr_storage.kernel_size[1] <= 1U)
            return TEE_ERROR_BAD_PARAMETERS;
        pool->attr_storage.stride[0] = pool->attr_storage.kernel_size[0];
        pool->attr_storage.stride[1] = pool->attr_storage.kernel_size[1];
        pool->attr_storage.dilation[0] = 1U;
        pool->attr_storage.dilation[1] = 1U;
        pool->attr_storage.padding_count = 2U;
        pool->attr = &pool->attr_storage;
        return TEE_SUCCESS;
    }
    return TEE_ERROR_BAD_PARAMETERS;
}

static TEE_Result initialize_pool_nhwc_context(
    ta_layer_exec_ctx_t *ctx, const float * const *indirection,
    uint32_t indirection_bytes, uint32_t item_begin, uint32_t item_count,
    pool_nhwc_context_t *pool)
{
    uint64_t output_pixels = 0, kernel_elements = 0, items = 0;

    if (!pool || TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    TEE_MemFill(pool, 0, sizeof(*pool));
    pool->input = ta_backend_input(ctx, 0);
    pool->output = ta_backend_output(ctx, 0);
    if (!pool->input || !pool->output ||
        TEE_SUCCESS != get_fixed_pool_attr(ctx, pool) || !indirection ||
        !pool->output->data.ptr || pool->input->data.shape.ndim != 4U ||
        pool->output->data.shape.ndim != 4U ||
        pool->input->data.shape.dims[1] != pool->output->data.shape.dims[1])
        return TEE_ERROR_BAD_PARAMETERS;
    output_pixels = (uint64_t)pool->output->data.shape.dims[2] *
        pool->output->data.shape.dims[3];
    kernel_elements = (uint64_t)pool->attr->kernel_size[0] *
        pool->attr->kernel_size[1];
    items = (uint64_t)pool->output->data.shape.dims[0] * output_pixels;
    if (!output_pixels || output_pixels > UINT32_MAX || !kernel_elements ||
        kernel_elements > 9U || !items || items > UINT32_MAX ||
        output_pixels * kernel_elements * sizeof(void *) != indirection_bytes ||
        !item_count || item_begin >= items || item_count > items - item_begin)
        return TEE_ERROR_BAD_PARAMETERS;
    pool->output_pixels = (uint32_t)output_pixels;
    pool->kernel_elements = (uint32_t)kernel_elements;
    pool->items = (uint32_t)items;
    pool->output_data = (float *)pool->output->data.ptr;
    return TEE_SUCCESS;
}

TEE_Result ta_execute_maxpool2d_fp32_nhwc_9p4c_range(
    ta_layer_exec_ctx_t *ctx, const float * const *indirection,
    uint32_t indirection_bytes, uint32_t item_begin, uint32_t item_count)
{
    pool_nhwc_context_t pool;
    TEE_Result res = initialize_pool_nhwc_context(
        ctx, indirection, indirection_bytes, item_begin, item_count, &pool);
    if (res != TEE_SUCCESS) return res;
    for (uint32_t item = item_begin; item < item_begin + item_count; ++item) {
        const uint32_t batch = item / pool.output_pixels;
        const uint32_t pixel = item % pool.output_pixels;
        const uint64_t batch_offset = (uint64_t)batch * pool.input->data.shape.dims[2] *
            pool.input->data.shape.dims[3] * pool.input->data.shape.dims[1];
        for (uint32_t c = 0; c < pool.input->data.shape.dims[1]; c += 4U) {
            const uint32_t lanes = pool.input->data.shape.dims[1] - c < 4U ?
                pool.input->data.shape.dims[1] - c : 4U;
            float32x4_t acc = vdupq_n_f32(-FLT_MAX);
            for (uint32_t k = 0; k < pool.kernel_elements; ++k) {
                const float *src = indirection[(uint64_t)pixel * pool.kernel_elements + k];
                float32x4_t value;
                if (!src) continue;
                src += batch_offset + c;
                if (lanes == 4U) value = vld1q_f32(src);
                else {
                    float tail[4] = { 0, 0, 0, 0 };
                    for (uint32_t lane = 0; lane < lanes; ++lane) tail[lane] = src[lane];
                    value = vld1q_f32(tail);
                }
                acc = vmaxq_f32(acc, value);
            }
            float values[4]; vst1q_f32(values, acc);
            for (uint32_t lane = 0; lane < lanes; ++lane)
                pool.output_data[((uint64_t)batch * pool.input->data.shape.dims[1] +
                    c + lane) * pool.output_pixels + pixel] = values[lane];
        }
    }
    return TEE_SUCCESS;
}

TEE_Result ta_execute_avgpool2d_fp32_nhwc_9p4c_range(
    ta_layer_exec_ctx_t *ctx, const float * const *indirection,
    uint32_t indirection_bytes, uint32_t item_begin, uint32_t item_count)
{
    pool_nhwc_context_t pool;
    TEE_Result res = initialize_pool_nhwc_context(
        ctx, indirection, indirection_bytes, item_begin, item_count, &pool);
    if (res != TEE_SUCCESS || pool.attr->divisor_override) return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t item = item_begin; item < item_begin + item_count; ++item) {
        const uint32_t batch = item / pool.output_pixels;
        const uint32_t pixel = item % pool.output_pixels;
        const uint64_t batch_offset = (uint64_t)batch * pool.input->data.shape.dims[2] *
            pool.input->data.shape.dims[3] * pool.input->data.shape.dims[1];
        uint32_t valid_elements = 0;
        for (uint32_t k = 0; k < pool.kernel_elements; ++k)
            valid_elements += indirection[(uint64_t)pixel * pool.kernel_elements + k] != NULL;
        if (!valid_elements) return TEE_ERROR_BAD_PARAMETERS;
        const float scale = 1.0f / (float)(pool.attr->count_include_pad ?
            pool.kernel_elements : valid_elements);
        for (uint32_t c = 0; c < pool.input->data.shape.dims[1]; c += 4U) {
            const uint32_t lanes = pool.input->data.shape.dims[1] - c < 4U ?
                pool.input->data.shape.dims[1] - c : 4U;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (uint32_t k = 0; k < pool.kernel_elements; ++k) {
                const float *src = indirection[(uint64_t)pixel * pool.kernel_elements + k];
                float32x4_t value;
                if (!src) continue;
                src += batch_offset + c;
                if (lanes == 4U) value = vld1q_f32(src);
                else {
                    float tail[4] = { 0, 0, 0, 0 };
                    for (uint32_t lane = 0; lane < lanes; ++lane) tail[lane] = src[lane];
                    value = vld1q_f32(tail);
                }
                acc = vaddq_f32(acc, value);
            }
            acc = vmulq_n_f32(acc, scale);
            float values[4]; vst1q_f32(values, acc);
            for (uint32_t lane = 0; lane < lanes; ++lane)
                pool.output_data[((uint64_t)batch * pool.input->data.shape.dims[1] +
                    c + lane) * pool.output_pixels + pixel] = values[lane];
        }
    }
    return TEE_SUCCESS;
}
