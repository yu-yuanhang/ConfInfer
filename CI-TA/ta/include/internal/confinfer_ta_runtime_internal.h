#ifndef CONFINFER_TA_RUNTIME_INTERNAL_H
#define CONFINFER_TA_RUNTIME_INTERNAL_H

#include <stdbool.h>
#include <stdint.h>

#include <confinfer_ta_runtime.h>

/* Private helpers shared by runtime materialization and range executors. */
bool ta_runtime_align_up_u32(uint32_t value, uint32_t alignment,
                             uint32_t *aligned);
bool ta_runtime_mul_u32(uint32_t count, uint32_t element_size,
                        uint32_t *result);
const confinfer_model_image_memory_region_t *
ta_runtime_find_partition_memory_region(const ta_partition_t *part,
                                        uint32_t region_id);
uint8_t *ta_runtime_partition_region_data(
    ta_model_t *model, ta_partition_t *part,
    const confinfer_model_image_memory_region_t *region);
ta_param_t *ta_runtime_find_layer_param_by_role(ta_partition_t *part,
                                                ta_layer_t *layer,
                                                uint32_t role);
TEE_Result ta_runtime_prepare_parameter_views(ta_model_t *model);
TEE_Result ta_runtime_apply_prepare_transforms(ta_model_t *model,
                                               ta_partition_t *part);

#endif /* CONFINFER_TA_RUNTIME_INTERNAL_H */
