#include <confinfer_protocol.h>
#include <confinfer_ta_image_region.h>
#include <confinfer_ta_shmem_client.h>
#include <confinfer_ta_span_client.h>

bool confinfer_image_region_flags_valid(uint32_t region_flags)
{
    return (region_flags & ~CONFINFER_REGION_FLAG_SHMEM) == 0;
}

TEE_Result confinfer_image_region_create_shared(
    confinfer_image_region_context_t *context, uint32_t caller_param_index,
    size_t image_size, uint64_t *ta_vaddr, uint32_t *region_handle)
{
    if (!context) return TEE_ERROR_BAD_PARAMETERS;
    return confinfer_shmem_create_model_image(
        &context->shmem_session, caller_param_index, image_size,
        ta_vaddr, region_handle);
}

TEE_Result confinfer_image_region_freeze_layout(
    confinfer_image_region_context_t *context, uint32_t region_flags,
    uint32_t region_handle, size_t static_size, size_t runtime_offset,
    size_t runtime_size)
{
    if (!context || !confinfer_image_region_flags_valid(region_flags))
        return TEE_ERROR_BAD_PARAMETERS;
    if (region_flags & CONFINFER_REGION_FLAG_SHMEM)
        return confinfer_shmem_freeze_model_layout(
            context->shmem_session, region_handle, static_size,
            runtime_offset, runtime_size);
    return confinfer_span_freeze_model_layout(
        region_handle, static_size, runtime_offset, runtime_size);
}

TEE_Result confinfer_image_region_attach(
    confinfer_image_region_context_t *context, uint32_t region_flags,
    uint32_t region_handle, uint64_t *ta_vaddr, uint64_t *mapped_size)
{
    if (!context || !confinfer_image_region_flags_valid(region_flags))
        return TEE_ERROR_BAD_PARAMETERS;
    if (region_flags & CONFINFER_REGION_FLAG_SHMEM)
        return confinfer_shmem_attach_model_image(
            &context->shmem_session, region_handle, ta_vaddr, mapped_size);
    return confinfer_span_attach_model_image(
        region_handle, ta_vaddr, mapped_size);
}

TEE_Result confinfer_image_region_detach(
    confinfer_image_region_context_t *context, uint32_t region_flags,
    uint32_t region_handle)
{
    if (!context || !confinfer_image_region_flags_valid(region_flags))
        return TEE_ERROR_BAD_PARAMETERS;
    if (region_flags & CONFINFER_REGION_FLAG_SHMEM)
        return confinfer_shmem_detach_model_image(
            &context->shmem_session, region_handle);
    return confinfer_span_detach_model_image(region_handle);
}

TEE_Result confinfer_image_region_release(
    confinfer_image_region_context_t *context, uint32_t region_flags,
    uint32_t region_handle)
{
    if (!context || !confinfer_image_region_flags_valid(region_flags))
        return TEE_ERROR_BAD_PARAMETERS;
    if (region_flags & CONFINFER_REGION_FLAG_SHMEM)
        return confinfer_shmem_release_model_image(
            &context->shmem_session, region_handle);
    return confinfer_span_release_model_image(region_handle);
}
