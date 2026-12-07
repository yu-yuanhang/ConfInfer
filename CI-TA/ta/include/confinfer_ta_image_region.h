#ifndef CONFINFER_TA_IMAGE_REGION_H
#define CONFINFER_TA_IMAGE_REGION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <tee_internal_api.h>

/*
 * Image-region transport adapter.  Command and model-lifecycle code operate
 * on an opaque region capability; only this module selects Span or Shmem PTA.
 */
typedef struct {
    TEE_TASessionHandle shmem_session;
} confinfer_image_region_context_t;

bool confinfer_image_region_flags_valid(uint32_t region_flags);

TEE_Result confinfer_image_region_create_shared(
    confinfer_image_region_context_t *context, uint32_t caller_param_index,
    size_t image_size, uint64_t *ta_vaddr, uint32_t *region_handle);

TEE_Result confinfer_image_region_freeze_layout(
    confinfer_image_region_context_t *context, uint32_t region_flags,
    uint32_t region_handle, size_t static_size, size_t runtime_offset,
    size_t runtime_size);

TEE_Result confinfer_image_region_attach(
    confinfer_image_region_context_t *context, uint32_t region_flags,
    uint32_t region_handle, uint64_t *ta_vaddr, uint64_t *mapped_size);

TEE_Result confinfer_image_region_detach(
    confinfer_image_region_context_t *context, uint32_t region_flags,
    uint32_t region_handle);

TEE_Result confinfer_image_region_release(
    confinfer_image_region_context_t *context, uint32_t region_flags,
    uint32_t region_handle);

#endif /* CONFINFER_TA_IMAGE_REGION_H */
