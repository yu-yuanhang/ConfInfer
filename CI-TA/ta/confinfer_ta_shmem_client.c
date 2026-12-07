#include <pta_shmem.h>
#include <tee_internal_api.h>

#include <confinfer_ta_shmem_client.h>

static TEE_Result open_shmem(TEE_TASessionHandle *session)
{
    const TEE_UUID uuid = PTA_SHMEM_UUID;
    uint32_t origin = 0;

    if (!session) return TEE_ERROR_BAD_PARAMETERS;
    if (*session != TEE_HANDLE_NULL) return TEE_SUCCESS;
    return TEE_OpenTASession(&uuid, TEE_TIMEOUT_INFINITE, 0, NULL,
                             session, &origin);
}

static void pair_from_u64(uint64_t value, TEE_Param *param)
{
    param->value.a = (uint32_t)(value >> 32);
    param->value.b = (uint32_t)value;
}

static uint64_t pair_to_u64(const TEE_Param *param)
{
    return ((uint64_t)param->value.a << 32) | param->value.b;
}

TEE_Result confinfer_shmem_create_model_image(
    TEE_TASessionHandle *session, uint32_t caller_param_index,
    size_t image_size, uint64_t *ta_vaddr, uint32_t *region_handle)
{
    TEE_Param params[4] = { };
    uint32_t origin = 0;
    TEE_Result res = TEE_SUCCESS;

    if (!session || !image_size || !ta_vaddr || !region_handle)
        return TEE_ERROR_BAD_PARAMETERS;
    res = open_shmem(session);
    if (res != TEE_SUCCESS) return res;
    params[0].value.a = caller_param_index;
    pair_from_u64(image_size, &params[1]);
    res = TEE_InvokeTACommand(*session, TEE_TIMEOUT_INFINITE,
        PTA_SHMEM_CMD_CREATE,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT), params, &origin);
    if (res == TEE_SUCCESS) {
        *region_handle = params[2].value.a;
        *ta_vaddr = pair_to_u64(&params[3]);
    }
    return res;
}

TEE_Result confinfer_shmem_freeze_model_layout(
    TEE_TASessionHandle session, uint32_t region_handle,
    size_t static_size, size_t runtime_offset, size_t runtime_size)
{
    TEE_Param params[4] = { };
    uint32_t origin = 0;

    if (session == TEE_HANDLE_NULL || !region_handle)
        return TEE_ERROR_BAD_PARAMETERS;
    params[0].value.a = region_handle;
    pair_from_u64(static_size, &params[1]);
    pair_from_u64(runtime_offset, &params[2]);
    pair_from_u64(runtime_size, &params[3]);
    return TEE_InvokeTACommand(session, TEE_TIMEOUT_INFINITE,
        PTA_SHMEM_CMD_FREEZE_LAYOUT,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_INPUT), params, &origin);
}

TEE_Result confinfer_shmem_attach_model_image(
    TEE_TASessionHandle *session, uint32_t region_handle,
    uint64_t *ta_vaddr, uint64_t *mapped_size)
{
    TEE_Param params[4] = { };
    uint32_t origin = 0;
    TEE_Result res = TEE_SUCCESS;

    if (!session || !region_handle || !ta_vaddr || !mapped_size)
        return TEE_ERROR_BAD_PARAMETERS;
    res = open_shmem(session);
    if (res != TEE_SUCCESS) return res;
    params[0].value.a = region_handle;
    res = TEE_InvokeTACommand(*session, TEE_TIMEOUT_INFINITE,
        PTA_SHMEM_CMD_ATTACH,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT,
                        TEE_PARAM_TYPE_NONE), params, &origin);
    if (res == TEE_SUCCESS) {
        *ta_vaddr = pair_to_u64(&params[1]);
        *mapped_size = pair_to_u64(&params[2]);
    }
    return res;
}

static TEE_Result close_region(TEE_TASessionHandle *session,
                               uint32_t region_handle, uint32_t command)
{
    TEE_Param params[4] = { };
    uint32_t origin = 0;
    TEE_Result res = TEE_SUCCESS;

    if (!session || *session == TEE_HANDLE_NULL || !region_handle)
        return TEE_ERROR_BAD_PARAMETERS;
    params[0].value.a = region_handle;
    res = TEE_InvokeTACommand(*session, TEE_TIMEOUT_INFINITE, command,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
        params, &origin);
    if (res == TEE_SUCCESS) {
        TEE_CloseTASession(*session);
        *session = TEE_HANDLE_NULL;
    }
    return res;
}

TEE_Result confinfer_shmem_detach_model_image(
    TEE_TASessionHandle *session, uint32_t region_handle)
{
    return close_region(session, region_handle, PTA_SHMEM_CMD_DETACH);
}

TEE_Result confinfer_shmem_release_model_image(
    TEE_TASessionHandle *session, uint32_t region_handle)
{
    return close_region(session, region_handle, PTA_SHMEM_CMD_RELEASE);
}
