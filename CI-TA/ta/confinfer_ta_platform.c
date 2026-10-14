#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>
#include <confinfer_ta_commands.h>
#include <confinfer_ta_span_client.h>
#include <pta_span.h>

/* 只供阶段 5.0 合成测试页使用；两个槽按 cache line 分隔。 */
struct platform_slot {
    uint32_t ready;
    uint32_t seen;
    uint32_t padding[14];
};
struct platform_page {
    struct platform_slot slots[2];
    uint32_t word;
};

static struct platform_page *platform_get_page(confinfer_ta_session_t *session)
{
    if (!session || !session->platform_va || !session->platform_handle ||
        session->platform_size < CONFINFER_PLATFORM_PAGE_BYTES ||
        session->platform_slot > 1)
        return NULL;
    /*
     * 调用者：SPIN 和 EXCHANGE，必须在任何共享页解引用之前检查真实映射。
     * DETACH/RELEASE 可能已 unmap，却因随后的 TF-A unprotect 失败返回错误；
     * 因此“上次命令失败”不等于旧 VA 仍有效。映射失效时只丢弃本地视图，
     * 保留 handle 供生命周期收尾；不宣称物理页已归还。ANY_OWNER 允许访问
     * Span 的共享映射，不会绕过 VM 对读写权限和映射范围的检查。
     */
    if (TEE_CheckMemoryAccessRights(TEE_MEMORY_ACCESS_READ |
            TEE_MEMORY_ACCESS_WRITE | TEE_MEMORY_ACCESS_ANY_OWNER,
            (void *)session->platform_va, sizeof(struct platform_page)) !=
        TEE_SUCCESS) {
        session->platform_va = 0;
        session->platform_size = 0;
        return NULL;
    }
    return (struct platform_page *)session->platform_va;
}

static uint32_t parallel_platform_status(TEE_Result res)
{
    if (res == TEE_SUCCESS) {
        return CONFINFER_STATUS_OK;
    }
    if (res == TEE_ERROR_ITEM_NOT_FOUND) {
        return CONFINFER_STATUS_NOT_FOUND;
    }
    return CONFINFER_STATUS_BAD_REQUEST;
}

static void init_parallel_platform_rsp(confinfer_parallel_platform_rsp_t *rsp,
                                       uint32_t handle, TEE_Result res)
{
    TEE_MemFill(rsp, 0, sizeof(*rsp));
    rsp->version = CONFINFER_PROTOCOL_VERSION;
    rsp->status = parallel_platform_status(res);
    rsp->region_handle = handle;
}

TEE_Result confinfer_ta_parallel_platform_create(void *sess_ctx,
                                                  uint32_t param_types,
                                                  TEE_Param params[4])
{
    const uint32_t exp_param_types =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_MEMREF_OUTPUT,
                        TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE);
    const confinfer_parallel_platform_create_req_t *req = NULL;
    confinfer_parallel_platform_rsp_t *rsp = NULL;
    TEE_Param span_params[TEE_NUM_PARAMS] = { };
    TEE_Result res = TEE_SUCCESS;
    uint64_t shared_va = 0;

    confinfer_ta_session_t *session = (confinfer_ta_session_t *)sess_ctx;
    if (!session || param_types != exp_param_types ||
        params[0].memref.size != sizeof(*req) ||
        params[1].memref.size < sizeof(*rsp)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    req = (const confinfer_parallel_platform_create_req_t *)
        params[0].memref.buffer;
    rsp = (confinfer_parallel_platform_rsp_t *)params[1].memref.buffer;
    if (!req || !rsp || req->version != CONFINFER_PROTOCOL_VERSION ||
        !req->phys_addr || !req->region_size ||
        req->region_size > CONFINFER_PLATFORM_MAX_REGION_BYTES ||
        req->region_size % CONFINFER_PLATFORM_PAGE_BYTES || req->flags) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    span_params[0].value.a = (uint32_t)(req->phys_addr >> 32);
    span_params[0].value.b = (uint32_t)req->phys_addr;
    span_params[1].value.a = (uint32_t)(req->region_size >> 32);
    span_params[1].value.b = (uint32_t)req->region_size;
    res = confinfer_span_invoke(
        PTA_SPAN_CMD_CREATE_PROTECT,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT),
        span_params);

    init_parallel_platform_rsp(rsp, span_params[2].value.a, res);
    if (res == TEE_SUCCESS) {
        shared_va = ((uint64_t)span_params[3].value.a << 32) |
                    span_params[3].value.b;
        rsp->shared_va = shared_va;
        rsp->mapped_size = req->region_size;
        session->platform_va = (uintptr_t)shared_va;
        session->platform_size = req->region_size;
        session->platform_handle = rsp->region_handle;
        session->platform_slot = 0;
        TEE_MemFill((void *)session->platform_va, 0, sizeof(struct platform_page));
    }
    params[1].memref.size = sizeof(*rsp);
    return res;
}

TEE_Result confinfer_ta_parallel_platform_attach(void *sess_ctx,
                                                  uint32_t param_types,
                                                  TEE_Param params[4])
{
    const uint32_t exp_param_types =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_MEMREF_OUTPUT,
                        TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE);
    const confinfer_parallel_platform_handle_req_t *req = NULL;
    confinfer_parallel_platform_rsp_t *rsp = NULL;
    TEE_Param span_params[TEE_NUM_PARAMS] = { };
    TEE_Result res = TEE_SUCCESS;

    confinfer_ta_session_t *session = (confinfer_ta_session_t *)sess_ctx;
    if (!session || param_types != exp_param_types ||
        params[0].memref.size != sizeof(*req) ||
        params[1].memref.size < sizeof(*rsp)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    req = (const confinfer_parallel_platform_handle_req_t *)
        params[0].memref.buffer;
    rsp = (confinfer_parallel_platform_rsp_t *)params[1].memref.buffer;
    if (!req || !rsp || req->version != CONFINFER_PROTOCOL_VERSION ||
        !req->region_handle) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    span_params[0].value.a = req->region_handle;
    res = confinfer_span_invoke(
        PTA_SPAN_CMD_ATTACH,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT,
                        TEE_PARAM_TYPE_NONE),
        span_params);

    init_parallel_platform_rsp(rsp, req->region_handle, res);
    if (res == TEE_SUCCESS) {
        rsp->shared_va = ((uint64_t)span_params[1].value.a << 32) |
                         span_params[1].value.b;
        rsp->mapped_size = ((uint64_t)span_params[2].value.a << 32) |
                           span_params[2].value.b;
        session->platform_va = (uintptr_t)rsp->shared_va;
        session->platform_size = rsp->mapped_size;
        session->platform_handle = req->region_handle;
        session->platform_slot = 1;
    }
    params[1].memref.size = sizeof(*rsp);
    return res;
}

static TEE_Result confinfer_ta_parallel_platform_finish(
    void *sess_ctx, uint32_t param_types, TEE_Param params[4],
    uint32_t span_command)
{
    const uint32_t exp_param_types =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_MEMREF_OUTPUT,
                        TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE);
    const confinfer_parallel_platform_handle_req_t *req = NULL;
    confinfer_parallel_platform_rsp_t *rsp = NULL;
    TEE_Param span_params[TEE_NUM_PARAMS] = { };
    TEE_Result res = TEE_SUCCESS;

    confinfer_ta_session_t *session = (confinfer_ta_session_t *)sess_ctx;
    if (!session || param_types != exp_param_types ||
        params[0].memref.size != sizeof(*req) ||
        params[1].memref.size < sizeof(*rsp)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    req = (const confinfer_parallel_platform_handle_req_t *)
        params[0].memref.buffer;
    rsp = (confinfer_parallel_platform_rsp_t *)params[1].memref.buffer;
    if (!req || !rsp || req->version != CONFINFER_PROTOCOL_VERSION ||
        !req->region_handle) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    span_params[0].value.a = req->region_handle;
    res = confinfer_span_invoke(
        span_command,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE),
        span_params);
    init_parallel_platform_rsp(rsp, req->region_handle, res);
    if (res == TEE_SUCCESS) {
        session->platform_va = 0;
        session->platform_size = 0;
        session->platform_handle = 0;
    }
    params[1].memref.size = sizeof(*rsp);
    return res;
}

TEE_Result confinfer_ta_parallel_platform_detach(void *sess_ctx,
                                                  uint32_t param_types,
                                                  TEE_Param params[4])
{
    return confinfer_ta_parallel_platform_finish(
        sess_ctx, param_types, params, PTA_SPAN_CMD_DETACH);
}

TEE_Result confinfer_ta_parallel_platform_release(void *sess_ctx,
                                                   uint32_t param_types,
                                                   TEE_Param params[4])
{
    return confinfer_ta_parallel_platform_finish(
        sess_ctx, param_types, params, PTA_SPAN_CMD_RELEASE_SHARED);
}

static uint32_t parallel_platform_time_ms(void)
{
    TEE_Time now = { };
    uint64_t milliseconds = 0;

    TEE_GetSystemTime(&now);
    milliseconds = (uint64_t)now.seconds * 1000U + now.millis;
    return (uint32_t)milliseconds;
}

/*
 * 调用者：两个 REE 测试线程，各持独立 session。只接收 value 参数。
 * 每个 TA 在共享页发布自己的 ready，并 acquire 对方 ready/seen。
 * 串行进入无法完成首次握手，会在有限时间内失败；时间戳仅作辅助观测。
 */
TEE_Result confinfer_ta_parallel_platform_spin(void *sess_ctx,
                                               uint32_t param_types,
                                               TEE_Param params[4])
{
    confinfer_ta_session_t *session = sess_ctx;
    struct platform_page *page = platform_get_page(session);
    uint32_t timeout_ms = params[0].value.a;
    uint32_t start = 0;
    uint32_t slot = 0;
    uint32_t peer = 0;

    if (!page || param_types != TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INOUT,
        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE) ||
        timeout_ms < 20 || timeout_ms > 2000)
        return TEE_ERROR_BAD_PARAMETERS;
    slot = session->platform_slot;
    peer = 1 - slot;
    if (__atomic_load_n(&page->slots[slot].ready, __ATOMIC_ACQUIRE))
        return TEE_ERROR_BAD_STATE;
    start = parallel_platform_time_ms();
    __atomic_store_n(&page->slots[slot].ready, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&page->slots[peer].ready, __ATOMIC_ACQUIRE))
        if ((uint32_t)(parallel_platform_time_ms() - start) >= timeout_ms)
            return TEE_ERROR_BUSY;
    __atomic_store_n(&page->slots[slot].seen, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&page->slots[peer].seen, __ATOMIC_ACQUIRE))
        if ((uint32_t)(parallel_platform_time_ms() - start) >= timeout_ms)
            return TEE_ERROR_BUSY;
    params[0].value.a = start;
    params[0].value.b = parallel_platform_time_ms();
    return TEE_SUCCESS;
}

TEE_Result confinfer_ta_parallel_platform_panic(void *sess_ctx,
                                                 uint32_t param_types,
                                                 TEE_Param params[4])
{
    const uint32_t exp_param_types =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE);

    confinfer_ta_session_t *session = (confinfer_ta_session_t *)sess_ctx;
    (void)params;
    if (!session || param_types != exp_param_types) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    TEE_Panic(TEE_ERROR_TARGET_DEAD);
    return TEE_ERROR_TARGET_DEAD;
}


/* 调用者：CA probe；这些只读/自检命令保留 Span PTA 的 value 参数契约。 */
TEE_Result confinfer_ta_parallel_platform_status(void *sess_ctx,
                                                 uint32_t param_types,
                                                 TEE_Param params[4])
{
    (void)sess_ctx;
    return confinfer_span_invoke(PTA_SPAN_CMD_SHARED_STATUS, param_types, params);
}

TEE_Result confinfer_ta_parallel_platform_check_window(void *sess_ctx,
                                                       uint32_t param_types,
                                                       TEE_Param params[4])
{
    (void)sess_ctx;
    return confinfer_span_invoke(PTA_SPAN_CMD_CHECK_WINDOW, param_types, params);
}

/*
 * 调用者：CA probe 的双向读写检查。仅操作本 session 已映射的合成测试页；
 * REE 提供比较值/替换值，不能提供 TA 指针、offset 或物理地址。
 */
TEE_Result confinfer_ta_parallel_platform_exchange(void *sess_ctx,
                                                   uint32_t param_types,
                                                   TEE_Param params[4])
{
    confinfer_ta_session_t *session = sess_ctx;
    struct platform_page *page = platform_get_page(session);
    uint32_t expected = params[1].value.a;

    if (!page || param_types != TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
        TEE_PARAM_TYPE_VALUE_INOUT, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE) ||
        params[0].value.a != session->platform_handle || params[0].value.b)
        return TEE_ERROR_BAD_PARAMETERS;
    if (!__atomic_compare_exchange_n(&page->word, &expected, params[1].value.b,
                                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        params[1].value.a = expected;
        return TEE_ERROR_BAD_STATE;
    }
    params[1].value.a = expected;
    return TEE_SUCCESS;
}

TEE_Result confinfer_ta_parallel_platform_freeze_layout(void *sess_ctx,
                                                        uint32_t param_types,
                                                        TEE_Param params[4])
{
    const uint32_t expected_types = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_NONE,
        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    confinfer_ta_session_t *session = sess_ctx;
    const confinfer_parallel_platform_freeze_req_t *req = NULL;

    if (!session || param_types != expected_types ||
        params[0].memref.size != sizeof(*req))
        return TEE_ERROR_BAD_PARAMETERS;
    req = params[0].memref.buffer;
    if (!req || req->version != CONFINFER_PROTOCOL_VERSION ||
        !req->region_handle || req->region_handle != session->platform_handle ||
        !req->static_span_size ||
        req->static_span_size != req->runtime_span_offset ||
        !req->runtime_span_size ||
        req->runtime_span_offset > session->platform_size ||
        req->runtime_span_size >
            session->platform_size - req->runtime_span_offset ||
        req->runtime_span_offset + req->runtime_span_size !=
            session->platform_size)
        return TEE_ERROR_BAD_PARAMETERS;

    return confinfer_span_freeze_model_layout(
        req->region_handle, req->static_span_size,
        req->runtime_span_offset, req->runtime_span_size);
}
