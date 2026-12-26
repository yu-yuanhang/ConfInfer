#include <tee_internal_api.h>
#include <confinfer_concat_param.h>

#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>

TEE_Result ta_execute_add_fp32(ta_layer_exec_ctx_t *ctx)
{
    const confinfer_model_image_add_attr_t *attr = NULL;
    ta_value_t *lhs = NULL;
    ta_value_t *rhs = NULL;
    ta_value_t *output = NULL;
    float *a = NULL;
    float *b = NULL;
    float *dst = NULL;
    uint32_t i = 0;

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 2, 1)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    attr = (const confinfer_model_image_add_attr_t *)ta_backend_attr(ctx, sizeof(*attr));
    lhs = ta_backend_input(ctx, 0);
    rhs = ta_backend_input(ctx, 1);
    output = ta_backend_output(ctx, 0);
    if (!attr || !lhs || !rhs || !output || !lhs->data.ptr || !rhs->data.ptr || !output->data.ptr) {
        return TEE_ERROR_BAD_STATE;
    }
    if (lhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        rhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        lhs->data.shape.elem_count != rhs->data.shape.elem_count ||
        lhs->data.shape.elem_count != output->data.shape.elem_count) {
        return TEE_ERROR_NOT_SUPPORTED;
    }

    a = (float *)lhs->data.ptr;
    b = (float *)rhs->data.ptr;
    dst = (float *)output->data.ptr;
    for (i = 0; i < lhs->data.shape.elem_count; ++i) {
        dst[i] = a[i] + attr->alpha * b[i];
    }
    return TEE_SUCCESS;
}

TEE_Result ta_execute_matmul_fp32(ta_layer_exec_ctx_t *ctx)
{
    ta_value_t *lhs = NULL;
    ta_value_t *rhs = NULL;
    ta_value_t *output = NULL;
    float *a = NULL;
    float *b = NULL;
    float *dst = NULL;
    uint32_t batch = 1;
    uint32_t m = 0;
    uint32_t k = 0;
    uint32_t n = 0;
    uint32_t i = 0;
    uint32_t j = 0;
    uint32_t p = 0;

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 2, 1)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    lhs = ta_backend_input(ctx, 0);
    rhs = ta_backend_input(ctx, 1);
    output = ta_backend_output(ctx, 0);
    if (!lhs || !rhs || !output || !lhs->data.ptr || !rhs->data.ptr || !output->data.ptr) {
        return TEE_ERROR_BAD_STATE;
    }
    if (lhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        rhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        lhs->data.shape.ndim < 2 ||
        rhs->data.shape.ndim < 2 ||
        lhs->data.shape.ndim != rhs->data.shape.ndim ||
        output->data.shape.ndim != lhs->data.shape.ndim) {
        return TEE_ERROR_NOT_SUPPORTED;
    }

    for (i = 0; i + 2 < lhs->data.shape.ndim; ++i) {
        if (lhs->data.shape.dims[i] != rhs->data.shape.dims[i] ||
            lhs->data.shape.dims[i] != output->data.shape.dims[i]) {
            return TEE_ERROR_NOT_SUPPORTED;
        }
        batch *= lhs->data.shape.dims[i];
    }

    m = lhs->data.shape.dims[lhs->data.shape.ndim - 2];
    k = lhs->data.shape.dims[lhs->data.shape.ndim - 1];
    if (k != rhs->data.shape.dims[rhs->data.shape.ndim - 2]) {
        return TEE_ERROR_NOT_SUPPORTED;
    }
    n = rhs->data.shape.dims[rhs->data.shape.ndim - 1];
    if (output->data.shape.dims[output->data.shape.ndim - 2] != m ||
        output->data.shape.dims[output->data.shape.ndim - 1] != n) {
        return TEE_ERROR_NOT_SUPPORTED;
    }

    a = (float *)lhs->data.ptr;
    b = (float *)rhs->data.ptr;
    dst = (float *)output->data.ptr;

    for (i = 0; i < batch; ++i) {
        float *a_batch = a + i * m * k;
        float *b_batch = b + i * k * n;
        float *dst_batch = dst + i * m * n;
        for (j = 0; j < m; ++j) {
            for (uint32_t col = 0; col < n; ++col) {
                float sum = 0.0f;
                for (p = 0; p < k; ++p) {
                    sum += a_batch[j * k + p] * b_batch[p * n + col];
                }
                dst_batch[j * n + col] = sum;
            }
        }
    }

    return TEE_SUCCESS;
}

TEE_Result ta_execute_mul_fp32(ta_layer_exec_ctx_t *ctx)
{
    ta_value_t *lhs = NULL;
    ta_value_t *rhs = NULL;
    ta_value_t *output = NULL;
    float *a = NULL;
    float *b = NULL;
    float *dst = NULL;
    uint32_t i = 0;

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 2, 1)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    lhs = ta_backend_input(ctx, 0);
    rhs = ta_backend_input(ctx, 1);
    output = ta_backend_output(ctx, 0);
    if (!lhs || !rhs || !output || !lhs->data.ptr || !rhs->data.ptr || !output->data.ptr) {
        return TEE_ERROR_BAD_STATE;
    }
    if (lhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        rhs->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        (lhs->data.shape.elem_count != 1U &&
         lhs->data.shape.elem_count != output->data.shape.elem_count) ||
        (rhs->data.shape.elem_count != 1U &&
         rhs->data.shape.elem_count != output->data.shape.elem_count)) {
        return TEE_ERROR_NOT_SUPPORTED;
    }

    a = (float *)lhs->data.ptr;
    b = (float *)rhs->data.ptr;
    dst = (float *)output->data.ptr;
    if (lhs->data.shape.elem_count == rhs->data.shape.elem_count) {
        for (i = 0; i < lhs->data.shape.elem_count; ++i) dst[i] = a[i] * b[i];
    } else {
        const float *vector = lhs->data.shape.elem_count == 1U ? b : a;
        const float scalar = lhs->data.shape.elem_count == 1U ? a[0] : b[0];
        for (i = 0; i < output->data.shape.elem_count; ++i) dst[i] = vector[i] * scalar;
    }
    return TEE_SUCCESS;
}

TEE_Result ta_execute_bias_add_fp32(ta_layer_exec_ctx_t *ctx)
{
    const confinfer_model_image_bias_add_attr_t *attr = NULL;
    ta_value_t *input = NULL;
    ta_value_t *output = NULL;
    ta_param_t *bias = NULL;
    float *src = NULL;
    float *dst = NULL;
    float *bias_ptr = NULL;
    int32_t axis = 0;
    uint32_t outer = 1;
    uint32_t axis_dim = 0;
    uint32_t inner = 1;
    uint32_t o = 0;
    uint32_t a = 0;
    uint32_t i = 0;

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    attr = (const confinfer_model_image_bias_add_attr_t *)ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0);
    output = ta_backend_output(ctx, 0);
    bias = ta_backend_param_by_role(ctx, CONFINFER_PARAM_ROLE_BIAS);
    if (!attr || !input || !output || !bias ||
        !input->data.ptr || !output->data.ptr || !bias->data.ptr) {
        return TEE_ERROR_BAD_STATE;
    }
    if (input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 ||
        bias->data.dtype != CONFINFER_DTYPE_FP32 ||
        input->data.shape.ndim == 0 ||
        input->data.shape.elem_count != output->data.shape.elem_count) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    axis = attr->dim;
    if (axis < 0) {
        axis += (int32_t)input->data.shape.ndim;
    }
    if (axis < 0 || axis >= (int32_t)input->data.shape.ndim) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    axis_dim = input->data.shape.dims[(uint32_t)axis];
    if (axis_dim != attr->size || bias->data.shape.elem_count != axis_dim) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    for (i = 0; i < (uint32_t)axis; ++i) {
        outer *= input->data.shape.dims[i];
    }
    for (i = (uint32_t)axis + 1; i < input->data.shape.ndim; ++i) {
        inner *= input->data.shape.dims[i];
    }

    src = (float *)input->data.ptr;
    dst = (float *)output->data.ptr;
    bias_ptr = (float *)bias->data.ptr;
    for (o = 0; o < outer; ++o) {
        for (a = 0; a < axis_dim; ++a) {
            for (i = 0; i < inner; ++i) {
                const uint32_t index = (o * axis_dim + a) * inner + i;
                dst[index] = src[index] + bias_ptr[a];
            }
        }
    }

    return TEE_SUCCESS;
}

TEE_Result ta_execute_concat_fp32(ta_layer_exec_ctx_t *ctx)
{
    const confinfer_model_image_axis_attr_t *attr = NULL;
    ta_value_t *output = NULL;
    float *dst = NULL;
    int32_t axis = 0;
    uint32_t outer = 1;
    uint32_t inner = 1;
    uint32_t axis_offset = 0;
    uint32_t in_idx = 0;
    uint32_t i = 0;
    uint32_t o = 0;

    if (!ctx || !ctx->partition || !ctx->layer || ctx->layer->input_value_count == 0) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (ctx->layer->output_value_count != 1) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    attr = (const confinfer_model_image_axis_attr_t *)ta_backend_attr(ctx, sizeof(*attr));
    output = ta_backend_output(ctx, 0);
    if (!attr || !output || !output->data.ptr || output->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.shape.ndim == 0) {
        return TEE_ERROR_BAD_STATE;
    }

    axis = attr->dim;
    if (axis < 0) {
        axis += (int32_t)output->data.shape.ndim;
    }
    if (axis < 0 || axis >= (int32_t)output->data.shape.ndim) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    for (i = 0; i < (uint32_t)axis; ++i) {
        outer *= output->data.shape.dims[i];
    }
    for (i = (uint32_t)axis + 1; i < output->data.shape.ndim; ++i) {
        inner *= output->data.shape.dims[i];
    }

    dst = (float *)output->data.ptr;
    axis_offset = 0;
    for (in_idx = 0; in_idx < ctx->layer->input_value_count; ++in_idx) {
        ta_value_t *input = ta_backend_input(ctx, in_idx);
        float *src = NULL;
        uint32_t axis_dim = 0;
        if (!input || !input->data.ptr || input->data.dtype != CONFINFER_DTYPE_FP32 ||
            input->data.shape.ndim != output->data.shape.ndim) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        for (i = 0; i < input->data.shape.ndim; ++i) {
            if (i == (uint32_t)axis) {
                continue;
            }
            if (input->data.shape.dims[i] != output->data.shape.dims[i]) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
        }
        axis_dim = input->data.shape.dims[(uint32_t)axis];
        src = (float *)input->data.ptr;
        for (o = 0; o < outer; ++o) {
            ta_copy_bytes(dst + (o * output->data.shape.dims[(uint32_t)axis] + axis_offset) * inner,
                        src + o * axis_dim * inner,
                        axis_dim * inner * sizeof(float));
        }
        axis_offset += axis_dim;
    }
    if (axis_offset != output->data.shape.dims[(uint32_t)axis]) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return TEE_SUCCESS;
}

TEE_Result ta_execute_concat_append_x32(ta_layer_exec_ctx_t *ctx,
                                        uint32_t begin, uint32_t count, bool split)
{
    ta_value_t *prefix = ta_backend_input(ctx, 0);
    ta_value_t *suffix = ta_backend_input(ctx, 1);
    ta_value_t *out = ta_backend_output(ctx, 0);
    if (!prefix || !suffix || !out || !out->data.ptr || !suffix->data.ptr ||
        prefix->data.ptr != out->data.ptr ||
        (uint64_t)prefix->data.byte_size + suffix->data.byte_size != out->data.byte_size ||
        (uint64_t)suffix->data.shape.elem_count * sizeof(float) != suffix->data.byte_size)
        return TEE_ERROR_BAD_PARAMETERS;
    const uint32_t length = suffix->data.shape.elem_count;
    if (!split) {
        if (begin != 0 || count != 1) return TEE_ERROR_BAD_PARAMETERS;
        count = length;
    }
    if (!count || begin >= length || count > length - begin)
        return TEE_ERROR_BAD_PARAMETERS;
    ta_copy_bytes((uint8_t *)out->data.ptr + prefix->data.byte_size + begin * sizeof(float),
                (const float *)suffix->data.ptr + begin, count * sizeof(float));
    return TEE_SUCCESS;
}

TEE_Result ta_execute_concat_x32_copy_nc_range(ta_layer_exec_ctx_t *ctx,
                                                uint32_t begin, uint32_t count,
                                                bool contiguous)
{
    const confinfer_model_image_axis_attr_t *attr = NULL;
    ta_value_t *output = NULL;
    int32_t axis = 0;
    uint32_t outer = 1U, inner = 1U, axis_offset = 0U;

    if (!ctx || !ctx->layer || !ctx->layer->input_value_count ||
        ctx->layer->output_value_count != 1U || !count)
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_axis_attr_t *)ta_backend_attr(ctx, sizeof(*attr));
    output = ta_backend_output(ctx, 0);
    if (!attr || !output || !output->data.ptr || output->data.dtype != CONFINFER_DTYPE_FP32 ||
        !output->data.shape.ndim) return TEE_ERROR_BAD_PARAMETERS;
    axis = attr->dim;
    if (axis < 0) axis += (int32_t)output->data.shape.ndim;
    if (axis < 0 || axis >= (int32_t)output->data.shape.ndim)
        return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t i = 0; i < (uint32_t)axis; ++i) outer *= output->data.shape.dims[i];
    for (uint32_t i = (uint32_t)axis + 1U; i < output->data.shape.ndim; ++i)
        inner *= output->data.shape.dims[i];
    const uint32_t limit = contiguous ? output->data.shape.elem_count : outer;
    if ((contiguous && outer != 1U) || begin >= limit || count > limit - begin)
        return TEE_ERROR_BAD_PARAMETERS;

    for (uint32_t input_index = 0; input_index < ctx->layer->input_value_count; ++input_index) {
        ta_value_t *input = ta_backend_input(ctx, input_index);
        uint32_t axis_dim = 0U;
        if (!input || !input->data.ptr || input->data.dtype != CONFINFER_DTYPE_FP32 ||
            input->data.shape.ndim != output->data.shape.ndim)
            return TEE_ERROR_BAD_PARAMETERS;
        for (uint32_t i = 0; i < input->data.shape.ndim; ++i)
            if (i != (uint32_t)axis && input->data.shape.dims[i] != output->data.shape.dims[i])
                return TEE_ERROR_BAD_PARAMETERS;
        axis_dim = input->data.shape.dims[(uint32_t)axis];
        if (axis_dim > output->data.shape.dims[axis] - axis_offset)
            return TEE_ERROR_BAD_PARAMETERS;
        if (contiguous) {
            const uint32_t start = axis_offset * inner;
            const uint32_t stop = (axis_offset + axis_dim) * inner;
            const uint32_t lo = begin > start ? begin : start;
            const uint32_t hi = begin + count < stop ? begin + count : stop;
            if (lo < hi)
                ta_copy_bytes((float *)output->data.ptr + lo,
                            (const float *)input->data.ptr + (lo - start),
                            (size_t)(hi - lo) * sizeof(float));
        } else {
            for (uint32_t row = begin; row < begin + count; ++row)
                ta_copy_bytes((float *)output->data.ptr +
                                ((uint64_t)row * output->data.shape.dims[axis] + axis_offset) * inner,
                            (const float *)input->data.ptr + (uint64_t)row * axis_dim * inner,
                            (size_t)axis_dim * inner * sizeof(float));
        }
        axis_offset += axis_dim;
    }
    return axis_offset == output->data.shape.dims[(uint32_t)axis] ?
        TEE_SUCCESS : TEE_ERROR_BAD_PARAMETERS;
}

static bool concat_param_buffers_disjoint(const ta_data_t *a, const ta_data_t *b)
{
    return (uintptr_t)a->ptr + a->byte_size <= (uintptr_t)b->ptr ||
           (uintptr_t)b->ptr + b->byte_size <= (uintptr_t)a->ptr;
}
TEE_Result ta_execute_concat_param_range(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count)
{
    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1)) return TEE_ERROR_BAD_PARAMETERS;
    const confinfer_concat_param_attr_t *attr = ta_backend_attr(ctx, sizeof(*attr));
    ta_value_t *input = ta_backend_input(ctx, 0), *output = ta_backend_output(ctx, 0);
    ta_param_t *param = ta_backend_param_by_role(ctx, CONFINFER_PARAM_ROLE_WEIGHT);
    if (!attr || attr->parameter_first > 1 || !input || !output || !param) return TEE_ERROR_BAD_PARAMETERS;
    const ta_data_t *a = &input->data, *p = &param->data, *y = &output->data;
    confinfer_concat_param_plan_t plan;
    if (!a->ptr || !p->ptr || !y->ptr || a->dtype != CONFINFER_DTYPE_FP32 ||
        p->dtype != CONFINFER_DTYPE_FP32 || y->dtype != CONFINFER_DTYPE_FP32 ||
        a->shape.ndim != p->shape.ndim || a->shape.ndim != y->shape.ndim ||
        !confinfer_plan_concat_param(a->shape.ndim,a->shape.dims,p->shape.dims,attr->axis,&plan) ||
        a->shape.elem_count != plan.input_count || p->shape.elem_count != plan.parameter_count ||
        y->shape.elem_count != plan.output_count || a->byte_size != plan.input_count*4 ||
        p->byte_size != plan.parameter_count*4 || y->byte_size != plan.output_count*4 ||
        !concat_param_buffers_disjoint(a,y) || !concat_param_buffers_disjoint(p,y)) return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t d = 0; d < a->shape.ndim; ++d)
        if (y->shape.dims[d] != a->shape.dims[d] + (d == plan.axis ? p->shape.dims[d] : 0))
            return TEE_ERROR_BAD_PARAMETERS;
    if (count == UINT32_MAX) { begin = 0; count = plan.tasks; }
    if (!count || begin >= plan.tasks || count > plan.tasks-begin) return TEE_ERROR_BAD_PARAMETERS;
    confinfer_copy_concat_param(&plan, attr->parameter_first != 0,a->ptr,p->ptr,y->ptr,begin,count);
    return TEE_SUCCESS;
}
