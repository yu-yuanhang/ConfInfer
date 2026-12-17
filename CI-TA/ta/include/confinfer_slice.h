#ifndef CONFINFER_SLICE_H
#define CONFINFER_SLICE_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
typedef struct {
    uint32_t rank, input_offset, block_bytes, task_count;
    uint32_t range[5], input_stride[5];
} confinfer_slice_plan_t;
typedef struct {
    uint32_t offsets[6], sizes[6];
    confinfer_slice_plan_t plan;
} confinfer_slice_attr_t;
/* Reference: XNNPACK xnn_normalize_slice and reshape_slice_nd. */
static inline void confinfer_normalize_slice(
    const uint32_t num_dims,
    const uint32_t* offsets,
    const uint32_t* sizes,
    const uint32_t* input_shape,
    uint32_t* normalized_offsets,
    uint32_t* normalized_input_shape,
    uint32_t* normalized_output_shape,
    uint32_t* num_normalized_dims)
{
  *num_normalized_dims = num_dims;
  for (uint32_t i = 0; i < 6; i++) {
    normalized_offsets[i] = 0;
    normalized_input_shape[i] = 1;
    normalized_output_shape[i] = 1;
  }


  uint32_t num_size_one = 0;
  for (uint32_t i = 0; i < num_dims; i++) {
    const uint32_t offset = offsets[num_dims - 1 - i];
    const uint32_t input_dim = input_shape[num_dims - 1 - i];
    const uint32_t size = sizes[num_dims - 1 - i] > 0 ? sizes[num_dims - 1 - i] : input_dim;


    if (size == 1 && i != 0) {
      normalized_offsets[6 - 1 - i + 1 + num_size_one] +=
          offset * normalized_input_shape[6 - 1 - i + 1 + num_size_one];
      normalized_input_shape[6 - 1 - i + 1 + num_size_one] *= input_dim;
      normalized_output_shape[6 - 1 - i + 1 + num_size_one] *= size;
      num_size_one++;
    } else {
      normalized_offsets[6 - 1 - i + num_size_one] = offset;
      normalized_input_shape[6 - 1 - i + num_size_one] = input_dim;
      normalized_output_shape[6 - 1 - i + num_size_one] = size;
    }
  }

  uint32_t new_num_dims = num_dims - num_size_one;
  uint32_t output_dims = new_num_dims;
  bool merge_previous_dim = false;
  uint32_t num_sliced_dims = 0;
  for (uint32_t i = 0; i < new_num_dims; i++) {
    const uint32_t offset = normalized_offsets[6 - 1 - i];
    const uint32_t size = normalized_output_shape[6 - 1 - i];
    const uint32_t input_dim = normalized_input_shape[6 - 1 - i];

    const bool merge_current_dim = (offset == 0 && size == input_dim) ;
    if (merge_previous_dim) {
      normalized_offsets[6 - 1 - num_sliced_dims] =
        offset * normalized_input_shape[6 - 1 - num_sliced_dims];
      normalized_input_shape[6 - 1 - num_sliced_dims] *= input_dim;
      normalized_output_shape[6 - 1 - num_sliced_dims] *= size;
      output_dims -= 1;
      if (!merge_current_dim) {
        num_sliced_dims += 1;
      }
    } else {
      normalized_offsets[6 - 1 - num_sliced_dims] = offset;
      normalized_input_shape[6 - 1 - num_sliced_dims] = input_dim;
      normalized_output_shape[6 - 1 - num_sliced_dims] = size;
      if (!merge_current_dim) {

        num_sliced_dims += 1;
      }
    }
    merge_previous_dim = merge_current_dim;
  }



  for (uint32_t i = 0; i < 6 - output_dims; i++) {
    normalized_offsets[i] = 0;
    normalized_input_shape[i] = 1;
    normalized_output_shape[i] = 1;
  }

  *num_normalized_dims = output_dims;
}


static inline bool confinfer_plan_slice(uint32_t rank, const uint32_t *dims,
    const uint32_t *offsets, const uint32_t *sizes, confinfer_slice_plan_t *plan)
{
    if (!rank || rank > 6 || !dims || !offsets || !sizes || !plan) return false;
    uint64_t bytes = 4;
    for (uint32_t d = 0; d < rank; ++d) {
        if (!dims[d] || !sizes[d] || offsets[d] >= dims[d] ||
            sizes[d] > dims[d] - offsets[d]) return false;
        bytes *= dims[d];
        if (bytes > UINT32_MAX) return false;
    }
    uint32_t o[6], in[6], out[6], n;
    confinfer_normalize_slice(rank, offsets, sizes, dims, o, in, out, &n);
    memset(plan, 0, sizeof(*plan));
    plan->rank = n;
    plan->block_bytes = out[5] * 4;
    plan->input_offset = o[5] * 4;
    plan->task_count = 1;
    uint32_t stride = in[5] * 4;
    for (uint32_t i = 1; i < n; ++i) {
        uint32_t d = 5 - i;
        plan->range[i - 1] = out[d];
        plan->input_stride[i - 1] = stride;
        plan->input_offset += o[d] * stride;
        plan->task_count *= out[d];
        stride *= in[d];
    }
    return true;
}
#endif
