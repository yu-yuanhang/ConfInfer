#ifndef CONFINFER_HOST_H
#define CONFINFER_HOST_H

#include <stddef.h>
#include <stdint.h>

#include <tee_client_api.h>

#include <confinfer_ta_abi.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    TEEC_Context ctx;
    TEEC_Session sess;
    uint32_t is_open;
} confinfer_teec_client_t;

typedef struct {
    void *buffer;
    size_t size;
} confinfer_teec_memref_t;

/*
 * host 层有意限制在较小职责范围内
 * 它只拥有 TEEC session 与原始命令调用细节
 * 它不理解 Layer ExecPartition 或模型运行时语义
 * 这样 bridge 保持在 model image 层
 * 不会让此文件演变为另一个执行框架
 */
TEEC_Result confinfer_teec_open(confinfer_teec_client_t *client,
                                uint32_t *err_origin);
void confinfer_teec_close(confinfer_teec_client_t *client);

/*
 * 这里暴露这些通用调用函数
 * 上层 bridge 可以复用传输原语 同时选择不同命令流程
 */
TEEC_Result confinfer_teec_invoke_command(confinfer_teec_client_t *client,
                                          uint32_t cmd_id,
                                          uint32_t param_types,
                                          confinfer_teec_memref_t *mem0,
                                          confinfer_teec_memref_t *mem1,
                                          confinfer_teec_memref_t *mem2,
                                          confinfer_teec_memref_t *mem3,
                                          uint32_t *err_origin);
TEEC_Result confinfer_teec_invoke_value(confinfer_teec_client_t *client,
                                        uint32_t cmd_id,
                                        uint32_t *value,
                                        uint32_t *err_origin);

/*
 * 默认 bridge 在这里仅保留三个语义入口
 * 加载 model image 执行一个 partition 卸载模型
 * chunk 仍是本层以下的内部传输细节
 */
TEEC_Result confinfer_teec_prepare_model_image(confinfer_teec_client_t *client,
                                               const confinfer_prepare_model_image_req_t *req,
                                               const void *image_data,
                                               size_t image_size,
                                               confinfer_prepare_model_image_rsp_t *rsp,
                                               uint32_t *err_origin);
TEEC_Result confinfer_teec_prepare_model_image_trustspan(
    confinfer_teec_client_t *client,
    const confinfer_prepare_model_image_trustspan_req_t *req,
    confinfer_prepare_model_image_rsp_t *rsp,
    uint32_t *err_origin);
TEEC_Result confinfer_teec_exec_partition(confinfer_teec_client_t *client,
                                          const confinfer_exec_partition_req_t *req,
                                          const void *input_blob,
                                          size_t input_blob_size,
                                          void *output_blob,
                                          size_t output_blob_size,
                                          confinfer_exec_partition_rsp_t *rsp,
                                          uint32_t *err_origin);
TEEC_Result confinfer_teec_unload_model(confinfer_teec_client_t *client,
                                        const confinfer_unload_model_req_t *req,
                                        confinfer_unload_model_rsp_t *rsp,
                                        uint32_t *err_origin);

/* 阶段 5.0 的固定 VA 共享 TrustSpan 生命周期接口。 */
TEEC_Result confinfer_teec_parallel_platform_create(
    confinfer_teec_client_t *client,
    const confinfer_parallel_platform_create_req_t *req,
    confinfer_parallel_platform_rsp_t *rsp,
    uint32_t *err_origin);
TEEC_Result confinfer_teec_parallel_platform_attach(
    confinfer_teec_client_t *client,
    const confinfer_parallel_platform_handle_req_t *req,
    confinfer_parallel_platform_rsp_t *rsp,
    uint32_t *err_origin);
TEEC_Result confinfer_teec_parallel_platform_detach(
    confinfer_teec_client_t *client,
    const confinfer_parallel_platform_handle_req_t *req,
    confinfer_parallel_platform_rsp_t *rsp,
    uint32_t *err_origin);
TEEC_Result confinfer_teec_parallel_platform_release(
    confinfer_teec_client_t *client,
    const confinfer_parallel_platform_handle_req_t *req,
    confinfer_parallel_platform_rsp_t *rsp,
    uint32_t *err_origin);
/* value-only 握手：timeout_ms 是等待对方的上限，不是固定忙等时间；输出安全侧起止毫秒。 */
TEEC_Result confinfer_teec_parallel_platform_spin(
    confinfer_teec_client_t *client,
    uint32_t timeout_ms,
    uint32_t *start_ms,
    uint32_t *end_ms,
    uint32_t *err_origin);
/* 仅用于测试：验证已附着 worker 实例异常退出时的清理。 */
TEEC_Result confinfer_teec_parallel_platform_panic(
    confinfer_teec_client_t *client,
    uint32_t *err_origin);
TEEC_Result confinfer_teec_parallel_platform_freeze_layout(
    confinfer_teec_client_t *client,
    const confinfer_parallel_platform_freeze_req_t *req,
    uint32_t *err_origin);

TEEC_Result confinfer_teec_parallel_capability(
    confinfer_teec_client_t *client,
    uint32_t *max_workers,
    uint32_t *err_origin);
TEEC_Result confinfer_teec_parallel_execute(
    confinfer_teec_client_t *client,
    const confinfer_parallel_execute_req_t *req,
    const void *input_blob,
    size_t input_blob_size,
    void *output_blob,
    size_t output_blob_size,
    confinfer_parallel_execute_rsp_t *rsp,
    uint32_t *err_origin);
TEEC_Result confinfer_teec_parallel_worker(
    confinfer_teec_client_t *client,
    const confinfer_parallel_worker_req_t *req,
    confinfer_parallel_worker_rsp_t *rsp,
    uint32_t *err_origin);
TEEC_Result confinfer_teec_attach_model(
    confinfer_teec_client_t *client,
    const confinfer_model_lease_req_t *req,
    confinfer_model_lease_rsp_t *rsp,
    uint32_t *err_origin);
TEEC_Result confinfer_teec_detach_model(
    confinfer_teec_client_t *client,
    const confinfer_model_lease_req_t *req,
    confinfer_model_lease_rsp_t *rsp,
    uint32_t *err_origin);

#ifdef __cplusplus
}
#endif

#endif
