/* 编译真实 platform 命令处理代码；仅替换 GP/PTA 边界，注入部分成功的收尾。 */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../ta/confinfer_ta_span_client.c"
#include "../ta/confinfer_ta_platform.c"

static struct platform_page page;
static bool mapped;
static bool remove_mapping;
static TEE_Result finish_result;

TEE_Result TEE_OpenTASession(const TEE_UUID *uuid, uint32_t timeout,
                             uint32_t types, TEE_Param params[4],
                             TEE_TASessionHandle *session, uint32_t *origin)
{
    (void)uuid; (void)timeout; (void)types; (void)params; (void)origin;
    *session = (TEE_TASessionHandle)&page;
    return TEE_SUCCESS;
}

void TEE_CloseTASession(TEE_TASessionHandle session) { (void)session; }

TEE_Result TEE_InvokeTACommand(TEE_TASessionHandle session, uint32_t timeout,
                               uint32_t command, uint32_t types,
                               TEE_Param params[4], uint32_t *origin)
{
    (void)session; (void)timeout; (void)types; (void)params; (void)origin;
    assert(command == PTA_SPAN_CMD_DETACH || command == PTA_SPAN_CMD_RELEASE_SHARED);
    if (remove_mapping)
        mapped = false;
    return finish_result;
}

TEE_Result TEE_CheckMemoryAccessRights(uint32_t flags, void *buffer, size_t size)
{
    assert(flags == (TEE_MEMORY_ACCESS_READ | TEE_MEMORY_ACCESS_WRITE |
                     TEE_MEMORY_ACCESS_ANY_OWNER));
    assert(buffer == &page && size == sizeof(page));
    return mapped ? TEE_SUCCESS : TEE_ERROR_ACCESS_DENIED;
}

void TEE_MemFill(void *buffer, uint32_t value, size_t size)
{ memset(buffer, value, size); }
void TEE_GetSystemTime(TEE_Time *time) { time->seconds = 1; time->millis = 0; }
void TEE_Panic(TEE_Result code) { (void)code; abort(); }

static confinfer_ta_session_t new_session(void)
{
    confinfer_ta_session_t session = { 0 };
    memset(&page, 0, sizeof(page));
    mapped = true;
    session.platform_va = (uintptr_t)&page;
    session.platform_size = CONFINFER_PLATFORM_PAGE_BYTES;
    session.platform_handle = 7;
    return session;
}

static TEE_Result exchange(confinfer_ta_session_t *session)
{
    TEE_Param params[4] = { 0 };
    params[0].value.a = 7;
    params[1].value.b = 123;
    return confinfer_ta_parallel_platform_exchange(session,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_VALUE_INOUT,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), params);
}

static TEE_Result finish(confinfer_ta_session_t *session, uint32_t command)
{
    confinfer_parallel_platform_handle_req_t request = {CONFINFER_PROTOCOL_VERSION, 7};
    confinfer_parallel_platform_rsp_t response;
    TEE_Param params[4] = { 0 };
    params[0].memref.buffer = &request;
    params[0].memref.size = sizeof(request);
    params[1].memref.buffer = &response;
    params[1].memref.size = sizeof(response);
    return confinfer_ta_parallel_platform_finish(session,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), params, command);
}

int main(void)
{
    const uint32_t commands[] = {PTA_SPAN_CMD_DETACH, PTA_SPAN_CMD_RELEASE_SHARED};

    for (size_t n = 0; n < sizeof(commands) / sizeof(commands[0]); n++) {
        confinfer_ta_session_t session = new_session();
        TEE_Param spin[4] = { 0 };
        remove_mapping = true;
        finish_result = TEE_ERROR_GENERIC;
        assert(finish(&session, commands[n]) == TEE_ERROR_GENERIC);
        /* unmap 成功但 unprotect 失败：不能再凭缓存 VA 访问合成页。 */
        assert(exchange(&session) == TEE_ERROR_BAD_PARAMETERS);
        assert(page.word == 0);
        assert(!session.platform_va && !session.platform_size &&
               session.platform_handle == 7);
        spin[0].value.a = 20;
        assert(confinfer_ta_parallel_platform_spin(&session,
            TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INOUT, TEE_PARAM_TYPE_NONE,
                            TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), spin) ==
            TEE_ERROR_BAD_PARAMETERS);
        assert(!page.slots[0].ready);
        puts(n ? "PASS RELEASE partial failure -> no stale VA access"
               : "PASS DETACH partial failure -> no stale VA access");
    }

    confinfer_ta_session_t session = new_session();
    remove_mapping = false;
    finish_result = TEE_ERROR_BUSY;
    assert(finish(&session, PTA_SPAN_CMD_RELEASE_SHARED) == TEE_ERROR_BUSY);
    assert(exchange(&session) == TEE_SUCCESS && page.word == 123);
    puts("PASS failed release with live mapping -> view remains usable");

    remove_mapping = true;
    finish_result = TEE_SUCCESS;
    assert(finish(&session, PTA_SPAN_CMD_RELEASE_SHARED) == TEE_SUCCESS);
    assert(!session.platform_va && !session.platform_size && !session.platform_handle);
    assert(exchange(&session) == TEE_ERROR_BAD_PARAMETERS);
    puts("PASS successful release -> local view cleared");
    return 0;
}
