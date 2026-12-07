#ifndef CONFINFER_TA_SHMEM_CLIENT_H
#define CONFINFER_TA_SHMEM_CLIENT_H

#include <stddef.h>
#include <stdint.h>
#include <tee_internal_api.h>

TEE_Result confinfer_shmem_create_model_image(
    TEE_TASessionHandle *session, uint32_t caller_param_index,
    size_t image_size, uint64_t *ta_vaddr, uint32_t *region_handle);
TEE_Result confinfer_shmem_freeze_model_layout(
    TEE_TASessionHandle session, uint32_t region_handle,
    size_t static_size, size_t runtime_offset, size_t runtime_size);
TEE_Result confinfer_shmem_attach_model_image(
    TEE_TASessionHandle *session, uint32_t region_handle,
    uint64_t *ta_vaddr, uint64_t *mapped_size);
TEE_Result confinfer_shmem_detach_model_image(
    TEE_TASessionHandle *session, uint32_t region_handle);
TEE_Result confinfer_shmem_release_model_image(
    TEE_TASessionHandle *session, uint32_t region_handle);

#endif
