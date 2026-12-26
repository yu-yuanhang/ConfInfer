#ifndef CONFINFER_PROTOCOL_H
#define CONFINFER_PROTOCOL_H

#include <stdint.h>

#define CONFINFER_PROTOCOL_VERSION 1u
#define CONFINFER_VALUE_MAX_DIMS 6u

typedef uint32_t confinfer_model_id_t;
typedef uint32_t confinfer_partition_id_t;
typedef uint32_t confinfer_layer_id_t;
typedef uint32_t confinfer_value_id_t;
typedef uint32_t confinfer_param_id_t;

#define CONFINFER_INVALID_MODEL_ID UINT32_C(0xffffffff)
#define CONFINFER_INVALID_PARTITION_ID UINT32_C(0xffffffff)
#define CONFINFER_INVALID_LAYER_ID UINT32_C(0xffffffff)
#define CONFINFER_INVALID_PARAM_ID UINT32_C(0xffffffff)
#define CONFINFER_MAX_STAGED_EXEC_BYTES (UINT32_C(2) * 1024U * 1024U)

enum confinfer_command_id {
    CONFINFER_CMD_PREPARE_MODEL_IMAGE = 0,
    CONFINFER_CMD_EXEC_PARTITION = 1,
    CONFINFER_CMD_UNLOAD_MODEL = 2,
    CONFINFER_CMD_PREPARE_MODEL_IMAGE_BEGIN = 0x10,
    CONFINFER_CMD_PREPARE_MODEL_IMAGE_CHUNK = 0x11,
    CONFINFER_CMD_PREPARE_MODEL_IMAGE_END = 0x12,
    CONFINFER_CMD_PREPARE_MODEL_IMAGE_TRUSTSPAN = 0x13,
    CONFINFER_CMD_EXEC_PARTITION_BEGIN = 0x20,
    CONFINFER_CMD_EXEC_PARTITION_INPUT_CHUNK = 0x21,
    CONFINFER_CMD_EXEC_PARTITION_RUN = 0x22,
    CONFINFER_CMD_EXEC_PARTITION_OUTPUT_CHUNK = 0x23,
    CONFINFER_CMD_EXEC_PARTITION_END = 0x24,
    CONFINFER_CMD_ATTACH_MODEL = 0x43,
    CONFINFER_CMD_DETACH_MODEL = 0x44,
    CONFINFER_CMD_PARALLEL_CAPABILITY = 0x45,
    CONFINFER_CMD_PARALLEL_EXECUTE = 0x46,
    CONFINFER_CMD_PARALLEL_WORKER = 0x47,
    /* Standard GP shared-memory transport used when TrustSpan is disabled. */
    CONFINFER_CMD_PREPARE_MODEL_IMAGE_SHARED = 0x48,
};

enum confinfer_status_code {
    CONFINFER_STATUS_OK = 0,
    CONFINFER_STATUS_BAD_REQUEST = 1,
    CONFINFER_STATUS_NOT_FOUND = 2,
    CONFINFER_STATUS_NOT_READY = 3,
    CONFINFER_STATUS_INTERNAL_ERROR = 4,
};

#define CONFINFER_PARALLEL_MAX_WORKERS UINT32_C(8)

enum confinfer_parallel_invocation_state {
    CONFINFER_PARALLEL_INVOCATION_IDLE = 0,
    CONFINFER_PARALLEL_INVOCATION_INITIALIZING,
    CONFINFER_PARALLEL_INVOCATION_ACTIVE,
    CONFINFER_PARALLEL_INVOCATION_DRAINING,
    CONFINFER_PARALLEL_INVOCATION_COMPLETED,
    CONFINFER_PARALLEL_INVOCATION_FAILED,
};

enum confinfer_data_type_id {
    CONFINFER_DTYPE_FP32 = 0,
    CONFINFER_DTYPE_FP16 = 1,
    CONFINFER_DTYPE_INT8 = 2,
    CONFINFER_DTYPE_INT32 = 3,
};

enum confinfer_data_location_id {
    CONFINFER_DATA_CPU = 0,
    CONFINFER_DATA_TEE = 1,
};

enum confinfer_param_role_id {
    CONFINFER_PARAM_ROLE_WEIGHT = 0,
    CONFINFER_PARAM_ROLE_BIAS = 1,
    CONFINFER_PARAM_ROLE_RUNNING_MEAN = 2,
    CONFINFER_PARAM_ROLE_RUNNING_VAR = 3,
    CONFINFER_PARAM_ROLE_CSR_ROWPTR = 4,
    CONFINFER_PARAM_ROLE_CSR_COLUMNS = 5,
    CONFINFER_PARAM_ROLE_CSR_WEIGHTS = 6,
    CONFINFER_PARAM_ROLE_STATE = 7,
    CONFINFER_PARAM_ROLE_UNKNOWN = 255,
};

enum confinfer_layer_type_id {
    CONFINFER_LAYER_GRAPH_INPUT = 0,
    CONFINFER_LAYER_GRAPH_OUTPUT = 1,
    CONFINFER_LAYER_CONV2D = 2,
    CONFINFER_LAYER_MAXPOOL2D = 3,
    CONFINFER_LAYER_AVGPOOL2D = 4,
    CONFINFER_LAYER_ADAPTIVEAVGPOOL2D = 5,
    CONFINFER_LAYER_ADAPTIVEMAXPOOL2D = 6,
    CONFINFER_LAYER_BATCHNORM2D = 7,
    CONFINFER_LAYER_LAYERNORM = 8,
    CONFINFER_LAYER_GROUPNORM = 9,
    CONFINFER_LAYER_RELU = 10,
    CONFINFER_LAYER_SIGMOID = 11,
    CONFINFER_LAYER_DROPOUT = 12,
    CONFINFER_LAYER_FLATTEN = 13,
    CONFINFER_LAYER_BIASADD = 14,
    CONFINFER_LAYER_MATMUL = 15,
    CONFINFER_LAYER_LINEAR = 16,
    CONFINFER_LAYER_SOFTMAX = 17,
    CONFINFER_LAYER_ADD = 18,
    CONFINFER_LAYER_MUL = 19,
    CONFINFER_LAYER_CONCAT = 20,
    CONFINFER_LAYER_GELU = 21,
    CONFINFER_LAYER_RESHAPE = 22,
    CONFINFER_LAYER_TRANSPOSE = 23,
    CONFINFER_LAYER_SLICE = 24,
    CONFINFER_LAYER_CONCAT_PARAM = 25,
    CONFINFER_LAYER_TANH = 26,
    CONFINFER_LAYER_EMBEDDING = 27,
    CONFINFER_LAYER_CSR_AGGREGATE = 28,
    CONFINFER_LAYER_ROTARY = 29,
    CONFINFER_LAYER_CAUSAL_MASK = 30,
    CONFINFER_LAYER_SEQUENCE_START = 31,
    CONFINFER_LAYER_CACHE_ROWS = 32,
    CONFINFER_LAYER_ARGMAX = 33,
    CONFINFER_LAYER_SEQUENCE_COMMIT = 34,
};

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    uint32_t image_size;
    uint32_t flags;
} confinfer_prepare_model_image_req_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    uint32_t image_size;
    uint32_t flags;
    uint64_t phys_addr;
    uint64_t region_size;
} confinfer_prepare_model_image_trustspan_req_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    uint32_t total_image_size;
    uint32_t flags;
} confinfer_prepare_model_image_begin_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    uint32_t accepted_bytes;
    uint32_t reserved0;
    uint32_t reserved1;
} confinfer_prepare_model_image_begin_rsp_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    uint32_t chunk_offset;
    uint32_t chunk_size;
    uint32_t total_image_size;
    uint32_t flags;
} confinfer_prepare_model_image_chunk_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    uint32_t next_offset;
    uint32_t accepted_bytes;
    uint32_t reserved0;
} confinfer_prepare_model_image_chunk_rsp_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    uint32_t total_image_size;
    uint32_t flags;
} confinfer_prepare_model_image_end_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    uint32_t loaded_image_size;
    uint32_t flags;
    /* Opaque fixed-VA shared Image capability. */
    uint32_t region_handle;
} confinfer_prepare_model_image_rsp_t;

#define CONFINFER_PREPARE_MODEL_IMAGE_RSP_FLAG_REGION_RELEASED (1U << 0)
#define CONFINFER_REGION_FLAG_SHMEM (1U << 1)

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    uint32_t region_handle;
    uint32_t image_size;
    uint32_t flags;
} confinfer_model_lease_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    uint32_t region_handle;
    uint32_t image_size;
    uint32_t flags;
} confinfer_model_lease_rsp_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t input_count;
    uint32_t output_count;
    uint32_t input_bytes;
    uint32_t output_bytes;
    uint32_t flags;
} confinfer_exec_partition_req_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t input_count;
    uint32_t output_count;
    uint32_t total_input_bytes;
    uint32_t total_output_bytes;
    uint32_t flags;
} confinfer_exec_partition_begin_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t accepted_input_bytes;
    uint32_t reserved0;
    uint32_t reserved1;
} confinfer_exec_partition_begin_rsp_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t chunk_offset;
    uint32_t chunk_size;
    uint32_t total_input_bytes;
    uint32_t flags;
} confinfer_exec_partition_input_chunk_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t next_offset;
    uint32_t accepted_bytes;
    uint32_t reserved0;
} confinfer_exec_partition_input_chunk_rsp_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t input_count;
    uint32_t output_count;
    uint32_t total_input_bytes;
    uint32_t total_output_bytes;
    uint32_t flags;
} confinfer_exec_partition_run_req_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t chunk_offset;
    uint32_t chunk_size;
    uint32_t total_output_bytes;
    uint32_t flags;
} confinfer_exec_partition_output_chunk_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t next_offset;
    uint32_t copied_bytes;
    uint32_t reserved0;
} confinfer_exec_partition_output_chunk_rsp_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t flags;
} confinfer_exec_partition_end_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t consumed_inputs;
    uint32_t produced_outputs;
    uint32_t output_bytes;
    uint32_t reserved0;
} confinfer_exec_partition_rsp_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    uint32_t flags;
    uint32_t reserved0;
} confinfer_unload_model_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
} confinfer_unload_model_rsp_t;

/*
 * The optimized parallel path enters each secure execution slot once. REE
 * supplies only the invocation identity and I/O blobs. TEE workers claim
 * XNNPACK-style range tiles from the protected control region.
 */
typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t worker_count;
    uint32_t input_count;
    uint32_t input_bytes;
    uint32_t output_count;
    uint32_t output_bytes;
    uint32_t flags;
    uint32_t reserved0;
} confinfer_parallel_execute_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t compute_count;
    uint32_t tile_count;
    uint32_t completed_tiles;
    uint32_t worker_count;
    uint32_t produced_outputs;
    uint32_t output_bytes;
    uint32_t invocation_state;
    /* TEE-derived synchronization phases after fixed phase coalescing. */
    uint32_t barrier_count;
} confinfer_parallel_execute_rsp_t;

typedef struct {
    uint32_t version;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t worker_count;
    uint32_t flags;
    uint32_t reserved0;
} confinfer_parallel_worker_req_t;

typedef struct {
    uint32_t version;
    uint32_t status;
    confinfer_model_id_t model_id;
    confinfer_partition_id_t partition_id;
    uint32_t completed_tiles;
    uint32_t reserved0;
    uint32_t invocation_state;
    uint32_t worker_slot;
} confinfer_parallel_worker_rsp_t;

/* 每次调用独立计数。扩展响应保留原前缀，旧 CA 仍可只申请基础响应。 */
typedef struct {
    uint32_t entry;
    uint32_t barrier;
    uint32_t exit;
} confinfer_wait_stats_t;

typedef struct {
    confinfer_parallel_execute_rsp_t response;
    confinfer_wait_stats_t waits;
} confinfer_parallel_execute_profile_t;

typedef struct {
    confinfer_parallel_worker_rsp_t response;
    confinfer_wait_stats_t waits;
} confinfer_parallel_worker_profile_t;


#endif
