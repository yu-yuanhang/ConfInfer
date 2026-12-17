#include <arm_neon.h>
#include <string.h>
#include <confinfer_transpose.h>
#include <backend/confinfer_ta_backend_common.h>

static bool transpose_io(ta_layer_exec_ctx_t *ctx, ta_value_t **input,
                         ta_value_t **output, const confinfer_transpose_attr_t **attr)
{
    if (ta_backend_require_layer_io(ctx, 1, 1) != TEE_SUCCESS) return false;
    *input = ta_backend_input(ctx, 0); *output = ta_backend_output(ctx, 0);
    *attr = ta_backend_attr(ctx, sizeof(**attr));
    if (!*input || !*output || !*attr || !(*input)->data.ptr || !(*output)->data.ptr ||
        (*input)->data.dtype != CONFINFER_DTYPE_FP32 ||
        (*output)->data.dtype != CONFINFER_DTYPE_FP32 ||
        (*input)->data.layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        (*output)->data.layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        (*input)->data.byte_size != (*output)->data.byte_size) return false;
    uintptr_t x = (uintptr_t)(*input)->data.ptr, y = (uintptr_t)(*output)->data.ptr;
    size_t bytes = (*input)->data.byte_size;
    return x <= UINTPTR_MAX - bytes && y <= UINTPTR_MAX - bytes &&
        (x + bytes <= y || y + bytes <= x);
}

TEE_Result ta_execute_transpose_reference(ta_layer_exec_ctx_t *ctx)
{
    ta_value_t *input, *output;
    const confinfer_transpose_attr_t *attr;
    confinfer_transpose_plan_t checked;
    uint32_t strides[6] = {0};
    if (!transpose_io(ctx, &input, &output, &attr) ||
        input->data.shape.ndim != output->data.shape.ndim ||
        !confinfer_plan_transpose(input->data.shape.ndim, input->data.shape.dims, attr->perm, &checked))
        return TEE_ERROR_BAD_PARAMETERS;
    uint32_t count = 1, rank = input->data.shape.ndim;
    for (uint32_t d = rank; d-- > 0;) {
        if (output->data.shape.dims[d] != input->data.shape.dims[attr->perm[d]])
            return TEE_ERROR_BAD_PARAMETERS;
        strides[d] = count; count *= input->data.shape.dims[d];
    }
    if ((uint64_t)count * 4 != input->data.byte_size ||
        count != input->data.shape.elem_count || count != output->data.shape.elem_count)
        return TEE_ERROR_BAD_PARAMETERS;
    const uint32_t *source = input->data.ptr;
    uint32_t *destination = output->data.ptr;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t remaining = i, offset = 0;
        for (uint32_t d = rank; d-- > 0;) {
            offset += remaining % output->data.shape.dims[d] * strides[attr->perm[d]];
            remaining /= output->data.shape.dims[d];
        }
        destination[i] = source[offset];
    }
    return TEE_SUCCESS;
}

/* Reference: XNNPACK x32-transposec 4x4 AArch64 NEON tbl128. */
static inline void transpose4(const uint32_t *input, uint32_t *output,
                             uint32_t input_stride, uint32_t output_stride)
{
    static const uint8_t positions[4][16] = {
        {0,1,2,3,16,17,18,19,32,33,34,35,48,49,50,51},
        {4,5,6,7,20,21,22,23,36,37,38,39,52,53,54,55},
        {8,9,10,11,24,25,26,27,40,41,42,43,56,57,58,59},
        {12,13,14,15,28,29,30,31,44,45,46,47,60,61,62,63}
    };
    uint8x16x4_t rows;
    rows.val[0] = vld1q_u8((const uint8_t*)input);
    rows.val[1] = vld1q_u8((const uint8_t*)(input + input_stride));
    rows.val[2] = vld1q_u8((const uint8_t*)(input + 2 * input_stride));
    rows.val[3] = vld1q_u8((const uint8_t*)(input + 3 * input_stride));
    vst1q_u8((uint8_t*)(output + 0U * output_stride), vqtbl4q_u8(rows, vld1q_u8(positions[0])));
    vst1q_u8((uint8_t*)(output + 1U * output_stride), vqtbl4q_u8(rows, vld1q_u8(positions[1])));
    vst1q_u8((uint8_t*)(output + 2U * output_stride), vqtbl4q_u8(rows, vld1q_u8(positions[2])));
    vst1q_u8((uint8_t*)(output + 3U * output_stride), vqtbl4q_u8(rows, vld1q_u8(positions[3])));
}

static void transpose_block(const uint8_t *input, uint8_t *output,
    uint32_t input_stride, uint32_t output_stride, uint32_t width, uint32_t height)
{
    for (uint32_t x = 0; x < width; x += 4) {
        uint32_t w = width - x < 4 ? width - x : 4;
        for (uint32_t y = 0; y < height; y += 4) {
            uint32_t h = height - y < 4 ? height - y : 4;
            const uint8_t *src = input + y * input_stride + x * 4;
            uint8_t *dst = output + x * output_stride + y * 4;
            if (w == 4 && h == 4) {
                transpose4((const uint32_t*)src, (uint32_t*)dst, input_stride / 4, output_stride / 4);
            } else {
                uint32_t staged_input[16] = {0}, staged_output[16];
                for (uint32_t row = 0; row < h; ++row)
                    memcpy(staged_input + row * 4, src + row * input_stride, w * 4);
                transpose4(staged_input, staged_output, 4, 4);
                for (uint32_t row = 0; row < w; ++row)
                    memcpy(dst + row * output_stride, staged_output + row * 4, h * 4);
            }
        }
    }
}

TEE_Result ta_execute_transpose_range(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count)
{
    ta_value_t *input, *output;
    const confinfer_transpose_attr_t *attr;
    if (!transpose_io(ctx, &input, &output, &attr)) return TEE_ERROR_BAD_PARAMETERS;
    const confinfer_transpose_plan_t *plan = &attr->plan;
    if (begin > plan->task_count || count > plan->task_count - begin)
        return TEE_ERROR_BAD_PARAMETERS;
    if (plan->path == CONFINFER_TRANSPOSE_COPY) {
        if (count) memcpy(output->data.ptr, input->data.ptr, input->data.byte_size);
        return TEE_SUCCESS;
    }
    const uint32_t rank = plan->rank;
    for (uint32_t task = begin; task < begin + count; ++task) {
        uint32_t remaining = task, input_offset = 0, output_offset = 0;
        uint32_t width = 0, height = 0;
        for (uint32_t d = rank; d-- > 0;) {
            uint32_t tile = d + 2 >= rank ? plan->tile[d + 2 - rank] : 1;
            uint32_t grid = (plan->range[d] - 1) / tile + 1;
            uint32_t index = remaining % grid * tile;
            remaining /= grid;
            input_offset += index * plan->input_stride[d];
            output_offset += index * plan->output_stride[d];
            uint32_t extent = plan->range[d] - index;
            if (extent > tile) extent = tile;
            if (d == rank - 2) width = extent;
            if (d == rank - 1) height = extent;
        }
        const uint8_t *src = (const uint8_t*)input->data.ptr + input_offset;
        uint8_t *dst = (uint8_t*)output->data.ptr + output_offset;
        if (plan->path == CONFINFER_TRANSPOSE_X32) {
            transpose_block(src, dst, plan->input_stride[rank - 1],
                            plan->output_stride[rank - 2], width, height);
        } else {
            /* Reference: XNNPACK xx-transposev 1x1 scalar memcpy. */
            for (uint32_t i = 0; i < width; ++i)
                for (uint32_t j = 0; j < height; ++j)
                    memcpy(dst + i * plan->output_stride[rank - 2] + j * plan->output_stride[rank - 1],
                           src + i * plan->input_stride[rank - 2] + j * plan->input_stride[rank - 1],
                           plan->element_bytes);
        }
    }
    return TEE_SUCCESS;
}
