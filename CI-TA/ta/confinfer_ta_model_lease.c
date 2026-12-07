#include <tee_internal_api.h>

#include <confinfer_ta_commands.h>
#include <confinfer_ta_image_region.h>
#include <confinfer_ta_runtime.h>

static uint32_t lease_status(TEE_Result result)
{
    if (result == TEE_SUCCESS) {
        return CONFINFER_STATUS_OK;
    }
    if (result == TEE_ERROR_ITEM_NOT_FOUND) {
        return CONFINFER_STATUS_NOT_FOUND;
    }
    if (result == TEE_ERROR_BUSY || result == TEE_ERROR_BAD_STATE) {
        return CONFINFER_STATUS_NOT_READY;
    }
    return CONFINFER_STATUS_BAD_REQUEST;
}

static void init_lease_response(confinfer_model_lease_rsp_t *response,
                                const confinfer_model_lease_req_t *request,
                                TEE_Result result)
{
    TEE_MemFill(response, 0, sizeof(*response));
    response->version = CONFINFER_PROTOCOL_VERSION;
    response->status = lease_status(result);
    response->model_id = request->model_id;
    response->region_handle = request->region_handle;
    response->image_size = request->image_size;
    response->flags = request->flags;
}

TEE_Result confinfer_ta_attach_model(void *sess_ctx, uint32_t param_types,
                                     TEE_Param params[4])
{
    const uint32_t expected_types = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT,
        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    confinfer_ta_session_t *session = sess_ctx;
    const confinfer_model_lease_req_t *request = NULL;
    confinfer_model_lease_rsp_t *response = NULL;
    ta_model_t *model = NULL;
    uint64_t ta_vaddr = 0;
    uint64_t mapped_size = 0;
    TEE_Result result = TEE_SUCCESS;

    if (!session || param_types != expected_types ||
        params[0].memref.size != sizeof(*request) ||
        params[1].memref.size < sizeof(*response)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    request = params[0].memref.buffer;
    response = params[1].memref.buffer;
    if (!request || !response ||
        request->version != CONFINFER_PROTOCOL_VERSION ||
        request->model_id == CONFINFER_INVALID_MODEL_ID ||
        !request->region_handle || !request->image_size ||
        !confinfer_image_region_flags_valid(request->flags)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (session->worker_region_handle) {
        result = TEE_ERROR_BUSY;
        goto out;
    }
    result = confinfer_image_region_attach(
        &session->image_region, request->flags, request->region_handle,
        &ta_vaddr, &mapped_size);
    if (result != TEE_SUCCESS) {
        goto out;
    }
    if (mapped_size < request->image_size ||
        (uint64_t)(size_t)mapped_size != mapped_size) {
        result = TEE_ERROR_BAD_FORMAT;
        goto rollback_mapping;
    }
    result = ta_model_ensure(request->model_id, &model);
    if (result != TEE_SUCCESS) {
        goto rollback_mapping;
    }
    result = ta_model_attach_worker_image(
        model, (void *)(uintptr_t)ta_vaddr, request->image_size,
        (size_t)mapped_size);
    if (result != TEE_SUCCESS) {
        ta_model_release(model);
        goto rollback_mapping;
    }
    model->region_handle = request->region_handle;
    model->region_flags = request->flags;
    session->worker_model_id = request->model_id;
    session->worker_region_handle = request->region_handle;
    session->worker_region_flags = request->flags;
    goto out;

rollback_mapping:
    (void)confinfer_image_region_detach(
        &session->image_region, request->flags, request->region_handle);
out:
    init_lease_response(response, request, result);
    params[1].memref.size = sizeof(*response);
    return result;
}

TEE_Result confinfer_ta_detach_model(void *sess_ctx, uint32_t param_types,
                                     TEE_Param params[4])
{
    const uint32_t expected_types = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT,
        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    confinfer_ta_session_t *session = sess_ctx;
    const confinfer_model_lease_req_t *request = NULL;
    confinfer_model_lease_rsp_t *response = NULL;
    ta_model_t *model = NULL;
    TEE_Result result = TEE_SUCCESS;

    if (!session || param_types != expected_types ||
        params[0].memref.size != sizeof(*request) ||
        params[1].memref.size < sizeof(*response)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    request = params[0].memref.buffer;
    response = params[1].memref.buffer;
    if (!request || !response ||
        request->version != CONFINFER_PROTOCOL_VERSION ||
        !confinfer_image_region_flags_valid(request->flags) ||
        request->model_id != session->worker_model_id ||
        request->region_handle != session->worker_region_handle ||
        request->flags != session->worker_region_flags ||
        !request->region_handle) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    model = ta_model_find(request->model_id);
    if (!model || !ta_model_invocations_are_quiescent(model)) {
        result = TEE_ERROR_BUSY;
        goto out;
    }
    result = confinfer_image_region_detach(
        &session->image_region, request->flags, request->region_handle);
    if (result == TEE_SUCCESS) {
        ta_model_release(model);
        session->worker_model_id = CONFINFER_INVALID_MODEL_ID;
        session->worker_region_handle = 0;
        session->worker_region_flags = 0;
    }
out:
    init_lease_response(response, request, result);
    params[1].memref.size = sizeof(*response);
    return result;
}
