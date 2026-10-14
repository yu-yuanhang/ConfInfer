#include <tee_internal_api.h>

#include <confinfer_ta_span_client.h>
#include <pta_span.h>

TEE_Result confinfer_span_invoke(uint32_t command, uint32_t param_types,
                                 TEE_Param params[TEE_NUM_PARAMS])
{
    TEE_TASessionHandle session = TEE_HANDLE_NULL;
    TEE_UUID uuid = PTA_SPAN_UUID;
    uint32_t origin = 0;
    TEE_Result res = TEE_SUCCESS;

    if (!params) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    res = TEE_OpenTASession(&uuid, TEE_TIMEOUT_INFINITE, 0, NULL,
                            &session, &origin);
    if (res != TEE_SUCCESS) {
        return res;
    }

    res = TEE_InvokeTACommand(session, TEE_TIMEOUT_INFINITE, command,
                              param_types, params, &origin);
    TEE_CloseTASession(session);
    return res;
}

TEE_Result confinfer_span_create_model_image(uint64_t phys_addr,
                                             uint64_t region_size,
                                             uint64_t *ta_vaddr,
                                             uint32_t *span_handle,
                                             bool *region_released)
{
    TEE_Param params[TEE_NUM_PARAMS] = { };
    TEE_Result res = TEE_SUCCESS;
    const uint32_t param_types =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT);

    if (!phys_addr || !region_size || !ta_vaddr || !span_handle ||
        !region_released) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    *ta_vaddr = 0;
    *span_handle = 0;
    *region_released = true;
    params[0].value.a = (uint32_t)(phys_addr >> 32);
    params[0].value.b = (uint32_t)phys_addr;
    params[1].value.a = (uint32_t)(region_size >> 32);
    params[1].value.b = (uint32_t)region_size;

    /* Once the PTA accepts the request, cleanup must conservatively release it. */
    *region_released = false;
    res = confinfer_span_invoke(PTA_SPAN_CMD_CREATE_PROTECT, param_types, params);
    if (res != TEE_SUCCESS) {
        return res;
    }

    *span_handle = params[2].value.a;
    *ta_vaddr = ((uint64_t)params[3].value.a << 32) | params[3].value.b;
    if (!*span_handle || params[2].value.b || !*ta_vaddr) {
        /* Preserve a returned handle so the caller can still release it. */
        return TEE_ERROR_BAD_FORMAT;
    }
    return TEE_SUCCESS;
}

TEE_Result confinfer_span_freeze_model_layout(uint32_t span_handle,
                                              uint64_t static_span_size,
                                              uint64_t runtime_span_offset,
                                              uint64_t runtime_span_size)
{
    TEE_Param params[TEE_NUM_PARAMS] = { };
    const uint32_t param_types = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_VALUE_INPUT,
        TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_VALUE_INPUT);

    if (!span_handle || !static_span_size || !runtime_span_offset ||
        !runtime_span_size) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    params[0].value.a = span_handle;
    params[1].value.a = (uint32_t)(static_span_size >> 32);
    params[1].value.b = (uint32_t)static_span_size;
    params[2].value.a = (uint32_t)(runtime_span_offset >> 32);
    params[2].value.b = (uint32_t)runtime_span_offset;
    params[3].value.a = (uint32_t)(runtime_span_size >> 32);
    params[3].value.b = (uint32_t)runtime_span_size;
    return confinfer_span_invoke(PTA_SPAN_CMD_FREEZE_LAYOUT, param_types, params);
}

TEE_Result confinfer_span_release_model_image(uint32_t span_handle)
{
    TEE_Param params[TEE_NUM_PARAMS] = { };
    const uint32_t param_types = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_NONE,
        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);

    if (!span_handle) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    params[0].value.a = span_handle;
    return confinfer_span_invoke(PTA_SPAN_CMD_RELEASE_SHARED, param_types, params);
}

TEE_Result confinfer_span_attach_model_image(uint32_t span_handle,
                                             uint64_t *ta_vaddr,
                                             uint64_t *mapped_size)
{
    TEE_Param params[TEE_NUM_PARAMS] = { };
    const uint32_t param_types = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_VALUE_OUTPUT,
        TEE_PARAM_TYPE_VALUE_OUTPUT, TEE_PARAM_TYPE_NONE);
    TEE_Result res = TEE_SUCCESS;

    if (!span_handle || !ta_vaddr || !mapped_size) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    *ta_vaddr = 0;
    *mapped_size = 0;
    params[0].value.a = span_handle;
    res = confinfer_span_invoke(PTA_SPAN_CMD_ATTACH, param_types, params);
    if (res != TEE_SUCCESS) {
        return res;
    }
    *ta_vaddr = ((uint64_t)params[1].value.a << 32) | params[1].value.b;
    *mapped_size = ((uint64_t)params[2].value.a << 32) | params[2].value.b;
    if (!*ta_vaddr || !*mapped_size) {
        return TEE_ERROR_BAD_FORMAT;
    }
    return TEE_SUCCESS;
}

TEE_Result confinfer_span_detach_model_image(uint32_t span_handle)
{
    TEE_Param params[TEE_NUM_PARAMS] = { };
    const uint32_t param_types = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_NONE,
        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);

    if (!span_handle) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    params[0].value.a = span_handle;
    return confinfer_span_invoke(PTA_SPAN_CMD_DETACH, param_types, params);
}
