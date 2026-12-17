#include <string.h>
#include <confinfer_slice.h>
#include <backend/confinfer_ta_backend_common.h>

static bool slice_io(ta_layer_exec_ctx_t *ctx, ta_value_t **input,
    ta_value_t **output, const confinfer_slice_attr_t **attr)
{
    if (ta_backend_require_layer_io(ctx, 1, 1) != TEE_SUCCESS) return false;
    *input = ta_backend_input(ctx, 0); *output = ta_backend_output(ctx, 0);
    *attr = ta_backend_attr(ctx, sizeof(**attr));
    if (!*input || !*output || !*attr || !(*input)->data.ptr || !(*output)->data.ptr ||
        (*input)->data.dtype != CONFINFER_DTYPE_FP32 || (*output)->data.dtype != CONFINFER_DTYPE_FP32 ||
        (*input)->data.layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        (*output)->data.layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE) return false;
    uintptr_t x = (uintptr_t)(*input)->data.ptr, y = (uintptr_t)(*output)->data.ptr;
    size_t xb = (*input)->data.byte_size, yb = (*output)->data.byte_size;
    return x <= UINTPTR_MAX - xb && y <= UINTPTR_MAX - yb &&
        (x + xb <= y || y + yb <= x);
}

TEE_Result ta_execute_slice_reference(ta_layer_exec_ctx_t *ctx)
{
    ta_value_t *input, *output;
    const confinfer_slice_attr_t *attr;
    confinfer_slice_plan_t checked;
    if (!slice_io(ctx, &input, &output, &attr) ||
        input->data.shape.ndim != output->data.shape.ndim ||
        !confinfer_plan_slice(input->data.shape.ndim, input->data.shape.dims,
                             attr->offsets, attr->sizes, &checked)) return TEE_ERROR_BAD_PARAMETERS;
    uint32_t rank = input->data.shape.ndim, strides[6] = {0}, in_count = 1, out_count = 1;
    for (uint32_t d = rank; d-- > 0;) {
        if (output->data.shape.dims[d] != attr->sizes[d]) return TEE_ERROR_BAD_PARAMETERS;
        strides[d] = in_count; in_count *= input->data.shape.dims[d]; out_count *= attr->sizes[d];
    }
    if ((uint64_t)in_count * 4 != input->data.byte_size ||
        (uint64_t)out_count * 4 != output->data.byte_size ||
        in_count != input->data.shape.elem_count || out_count != output->data.shape.elem_count)
        return TEE_ERROR_BAD_PARAMETERS;
    const uint32_t *src = input->data.ptr; uint32_t *dst = output->data.ptr;
    for (uint32_t i = 0; i < out_count; ++i) {
        uint32_t remaining = i, offset = 0;
        for (uint32_t d = rank; d-- > 0;) {
            offset += (remaining % attr->sizes[d] + attr->offsets[d]) * strides[d];
            remaining /= attr->sizes[d];
        }
        dst[i] = src[offset];
    }
    return TEE_SUCCESS;
}

/* Reference: XNNPACK slice_nd, xnn_compute_slice_*d, xx-copy scalar-memcpy. */
TEE_Result ta_execute_slice_range(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count)
{
    ta_value_t *input, *output;
    const confinfer_slice_attr_t *attr;
    if (!slice_io(ctx, &input, &output, &attr)) return TEE_ERROR_BAD_PARAMETERS;
    const confinfer_slice_plan_t *p = &attr->plan;
    if (begin > p->task_count || count > p->task_count - begin) return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t task = begin; task < begin + count; ++task) {
        uint32_t offset = p->input_offset, index = task;
        for (uint32_t d = 0; d + 1 < p->rank; ++d) {
            offset += (index % p->range[d]) * p->input_stride[d];
            index /= p->range[d];
        }
        memcpy((uint8_t*)output->data.ptr + task * p->block_bytes,
               (const uint8_t*)input->data.ptr + offset, p->block_bytes);
    }
    return TEE_SUCCESS;
}
