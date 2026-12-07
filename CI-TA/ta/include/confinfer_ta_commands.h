#ifndef CONFINFER_TA_COMMANDS_H
#define CONFINFER_TA_COMMANDS_H

#include <tee_internal_api.h>
#include <confinfer_protocol.h>
#include <confinfer_ta_image_region.h>

/*
 * 上传状态放在 session 作用域
 * 因为分块传输是短暂状态 它属于一个调用方 session
 * 而不属于长期存在的模型运行时
 */
typedef struct {
    confinfer_model_id_t model_id;
    uint8_t *buffer;
    uint32_t total_size;
    uint32_t received_size;
} confinfer_prepare_image_upload_t;

enum confinfer_exec_partition_upload_state {
    CONFINFER_EXEC_UPLOAD_IDLE = 0,
    CONFINFER_EXEC_UPLOAD_INPUT,
    CONFINFER_EXEC_UPLOAD_RUNNING,
    CONFINFER_EXEC_UPLOAD_OUTPUT_READY,
    CONFINFER_EXEC_UPLOAD_FAILED,
};

typedef struct {
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t input_count;
    uint32_t output_count;
    uint32_t total_input_bytes;
    uint32_t total_output_bytes;
    uint8_t *input_buffer;
    uint8_t *output_buffer;
    uint32_t received_input_bytes;
    uint32_t produced_output_bytes;
    /* Server-owned transition state; no REE request can select it. */
    uint32_t state;
} confinfer_exec_partition_upload_t;

typedef struct {
    confinfer_prepare_image_upload_t prepare_image_upload;
    confinfer_exec_partition_upload_t exec_partition_upload;
    confinfer_model_id_t worker_model_id;
    uint32_t worker_region_handle;
    uint32_t worker_region_flags;
    confinfer_image_region_context_t image_region;
} confinfer_ta_session_t;

void confinfer_ta_session_reset(void *sess_ctx);

/*
 * 这里同时保留单次与分块命令入口
 * 由 host 决定使用哪条路径
 * 下层 runtime 不应关心字节以何种方式到达
 */
TEE_Result confinfer_ta_prepare_model_image(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_prepare_model_image_trustspan(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_prepare_model_image_shared(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_prepare_model_image_begin(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_prepare_model_image_chunk(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_prepare_model_image_end(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_exec_partition(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_exec_partition_begin(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_exec_partition_input_chunk(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_exec_partition_run(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_exec_partition_output_chunk(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_exec_partition_end(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);
TEE_Result confinfer_ta_unload_model(void *sess_ctx, uint32_t param_types, TEE_Param params[4]);

TEE_Result confinfer_ta_parallel_capability(void *sess_ctx,
                                            uint32_t param_types,
                                            TEE_Param params[4]);
TEE_Result confinfer_ta_parallel_execute(void *sess_ctx, uint32_t param_types,
                                        TEE_Param params[4]);
TEE_Result confinfer_ta_parallel_worker(void *sess_ctx, uint32_t param_types,
                                       TEE_Param params[4]);
TEE_Result confinfer_ta_attach_model(void *sess_ctx, uint32_t param_types,
                                     TEE_Param params[4]);
TEE_Result confinfer_ta_detach_model(void *sess_ctx, uint32_t param_types,
                                     TEE_Param params[4]);

#endif
