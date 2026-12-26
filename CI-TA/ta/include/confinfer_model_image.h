#ifndef CONFINFER_MODEL_IMAGE_H
#define CONFINFER_MODEL_IMAGE_H

#include <stdint.h>

#include <confinfer_protocol.h>

#define CONFINFER_MODEL_IMAGE_MAGIC UINT32_C(0x43494d47)
#define CONFINFER_MODEL_IMAGE_VERSION_MAJOR UINT16_C(1)
#define CONFINFER_MODEL_IMAGE_VERSION_MINOR UINT16_C(42)
#define CONFINFER_PARTITION_IMAGE_MAGIC UINT32_C(0x4350494d)
#define CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID UINT32_MAX
#define CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID UINT32_MAX
#define CONFINFER_MODEL_IMAGE_INVALID_DATA_OFFSET UINT32_MAX
/* Image 基址、静态表、参数存储和运行时 tensor 切片使用同一对齐要求，
 * 以保证 NEON kernel 操作数天然满足对齐。 */
#define CONFINFER_MODEL_IMAGE_ALIGNMENT UINT32_C(16)
/* static/runtime 两段由 OP-TEE 独立设置页权限，因此边界必须按页对齐。 */
#define CONFINFER_MODEL_IMAGE_PAGE_SIZE UINT32_C(4096)

/*
 * compute 表来自不可信 Image，CA 和 TA 必须使用同一组协议上限。CA 在任何
 * size_t -> uint32_t 转换前拒绝超限，TA 在分配验证辅助内存或遍历表前再次
 * 拒绝，避免截断后的表头与实际字节不一致，也避免恶意 Image 放大验证开销。
 */
#define CONFINFER_MODEL_IMAGE_MAX_COMPUTES UINT32_C(4096)

/*
 * plan_profile 是 REE 选择的消融组合和性能日志标签.
 * TEE 不根据它决定 kernel 或 transform.
 * 实际执行语义完全由 unit、kernel config、region、transform 和 compute 表表达.
 */
enum confinfer_model_image_plan_profile {
    CONFINFER_MODEL_IMAGE_PLAN_REFERENCE = 0,
    CONFINFER_MODEL_IMAGE_PLAN_SINGLE_CORE = 1,
    CONFINFER_MODEL_IMAGE_PLAN_SINGLE_CORE_FUSED = 2,
    CONFINFER_MODEL_IMAGE_PLAN_DYNAMIC_DATA = 3,
    CONFINFER_MODEL_IMAGE_PLAN_PARALLEL = 4,
};

/* 计划表只表达 REE 已完成的选择 不包含任何敏感数据明文. */
enum confinfer_model_image_kernel_id {
    CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE = 0,
    CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8 = 1,
    CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8 = 2,
    /* XNNPACK 风格 Conv2d：packed GOKI weight、indirection 与 4x8 IGEMM。 */
    CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM = 3,
    /* XNNPACK f32-vclamp unary path specialized to ReLU [0, +inf). */
    CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON = 4,
    CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON = 5,
    CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE = 6,
    CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE = 7,
    /* XNNPACK AArch64 f32-vbinary u8 contiguous tensor paths. */
    CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8 = 8,
    CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8 = 9,
    /* XNNPACK AArch64 f32-dwconv 3x3 multiplier=1, primary tile 9, channel tile 8. */
    CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA = 10,
    /* XNNPACK AArch64 f32-vsigmoid rr1 LUT64/P2, u16 element tile. */
    CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16 = 11,
    /* XNNPACK f32 Softmax: rmax u16 + expminusmax LUT64/P2 u16 + vmulc u8. */
    CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA = 12,
    /* XNNPACK f32 binary add broadcasting: vadd/vaddc NEON u8. */
    CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8 = 13,
    /* XNNPACK BMM organization: runtime GIO pack followed by 4x8 GEMM. */
    CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8 = 14,
    /* XNNPACK contiguous rsum/rsum2 u16 reductions plus NEON affine pass. */
    CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16 = 15,
    CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16 = 16,
    /* Exact fixed-window subset of AdaptivePool2d, mapped to XNNPACK pooling. */
    CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C = 17,
    CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C = 18,
    /* XNNPACK concatenate decomposition: one x32 Copy-NC operator per input. */
    CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC = 19,
    /* Metadata-only inference views: output aliases the validated input slice. */
    CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW = 20,
    /* XNNPACK f32-vmulcaddc c8/2x organization for NHWC inference BatchNorm. */
    CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8 = 21,
    /* Fixed Conv -> ReLU fusion: clamp accumulators to [0, +inf) in-kernel. */
    CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM = 22,
    CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA = 23,
    /* XNNPACK AArch64 standard GELU, rational 12/10, u8. */
    CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8 = 24,
    CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON = 25,
    CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS = 26,
    CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY = 27,
    CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY = 28,
    CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8 = 29,
    CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY = 30,
    CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16 = 31,
    CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS = 32,
    CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM = 33,
    CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8 = 34,
    CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16 = 35,
    CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS = 36,
    CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16 = 37,
    CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_RSUM = 38,
    CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_RMAX = 39,
    CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_APPEND_X32 = 40,
};

/* kernel config 记录可信实现编译时依赖的最小 ISA 集合。 */
enum confinfer_model_image_kernel_isa_flags {
    CONFINFER_MODEL_IMAGE_KERNEL_ISA_NONE = 0,
    CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA = 1u << 0,
};

enum confinfer_model_image_memory_region_kind {
    CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER = 0,
    CONFINFER_MODEL_IMAGE_REGION_VALUE = 1,
    CONFINFER_MODEL_IMAGE_REGION_WORKSPACE = 2,
    /* NCHW 边界 activation 转为 NHWC 时使用的 execute scratch, 不属于 im2col. */
    CONFINFER_MODEL_IMAGE_REGION_CONV_NHWC_INPUT = 3,
    /* XNNPACK IGEMM 所需的 input-address table, 指向上面的 NHWC 数据或 zero. */
    CONFINFER_MODEL_IMAGE_REGION_CONV_INDIRECTION = 4,
    /* 一组连续零通道, 供 padding 地址表引用, 不复制整块 padded activation. */
    CONFINFER_MODEL_IMAGE_REGION_CONV_ZERO = 5,
    /* runtime slice 末尾的页对齐区域；内部状态布局仅由 TEE 推导。 */
    CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL = 6,
    /* Invocation-local packed right-hand matrices for dynamic MatMul. */
    CONFINFER_MODEL_IMAGE_REGION_MATMUL_PACKED_RHS = 7,
    CONFINFER_MODEL_IMAGE_REGION_CSR_PACKED = 8,
};

enum confinfer_model_image_memory_region_storage {
    CONFINFER_MODEL_IMAGE_STORAGE_MODEL_PARAM_DATA = 0,
    CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME = 1,
};

enum confinfer_model_image_memory_region_flags {
    CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED = 1u << 0,
};

enum confinfer_model_image_memory_lifetime {
    CONFINFER_MODEL_IMAGE_LIFETIME_MODEL = 0,
    CONFINFER_MODEL_IMAGE_LIFETIME_PREPARE = 1,
    CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE = 2,
};

/*
 * layout 描述 tensor 或 region 内字节的物理解释方式.
 * NATIVE 保持当前 reference operator 使用的原始形态.
 * MIXED_NATIVE 用于包含多个 native tensor 切片的共享 region.
 * 运行时参数 packing 直接覆盖 ModelImage 的预留 parameter storage.
 * 因此 region 不额外复制一份 packed parameter.
 */
enum confinfer_model_image_layout {
    CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE = 0,
    CONFINFER_MODEL_IMAGE_LAYOUT_MIXED_NATIVE = 1,
    CONFINFER_MODEL_IMAGE_LAYOUT_OPAQUE_WORKSPACE = 2,
    CONFINFER_MODEL_IMAGE_LAYOUT_NHWC = 3,
    CONFINFER_MODEL_IMAGE_LAYOUT_INDIRECTION = 4,
};

#define CONFINFER_MATMUL_RHS_GOI UINT32_C(1)

/* Direct cache packing appends one bounded prefix length per head. */
static inline uint64_t confinfer_matmul_prefix_bytes(uint32_t heads)
{
    return (uint64_t)heads * sizeof(uint32_t);
}

enum confinfer_model_image_transform_kind {
    CONFINFER_MODEL_IMAGE_TRANSFORM_NONE = 0,
    CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER = 1,
    /* 动态 Conv 路径只重排当前 activation 的维度, 不展开 im2col 矩阵. */
    CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC = 2,
    /* 基于当前 NHWC activation 建立 Conv 输入地址表. */
    CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION = 3,
    /* XNNPACK NHWC pooling window address table. */
    CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_POOL_INDIRECTION = 4,
    /* XNNPACK runtime RHS packing. The GOI flag selects [batch,N,K]. */
    CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS = 5,
    CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_CSR = 6,
};

enum confinfer_model_image_transform_phase {
    CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE = 0,
    CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE = 1,
};

enum confinfer_model_image_compute_type {
    CONFINFER_MODEL_IMAGE_COMPUTE_REFERENCE = 0,
    /* tile[1] = 0 for whole samples, 32 for flattened x32 block indices. */
    CONFINFER_MODEL_IMAGE_COMPUTE_NCHW_TO_NHWC_1D = 1,
    CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D = 2,
    CONFINFER_MODEL_IMAGE_COMPUTE_LINEAR_2D = 3,
    CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D = 4,
    CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D = 5,
    /* range[3] = CacheRows unit + 1 for direct head packing, 0 for ordinary RHS. */
    CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_PACK_1D = 6,
    CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_3D = 7,
};

enum confinfer_model_image_exec_mode {
    CONFINFER_MODEL_IMAGE_EXEC_TEE_SINGLE = 0,
    CONFINFER_MODEL_IMAGE_EXEC_TEE_PARALLEL = 1,
    CONFINFER_MODEL_IMAGE_EXEC_TEE_PARALLEL_TRUSTSPAN = 2,
};

enum confinfer_model_image_value_role {
    CONFINFER_MODEL_IMAGE_VALUE_INPUT = 0,
    CONFINFER_MODEL_IMAGE_VALUE_OUTPUT = 1,
    CONFINFER_MODEL_IMAGE_VALUE_INTERNAL = 2,
};

/*
 * storage 只描述 value 是否拥有 runtime data 区的物理切片.
 * ELIDED value 保留 shape dtype producer 等图语义. 它只能作为一个
 * 已注册 fusion unit 的内部临时结果. TEE kernel 直接在寄存器中传递它.
 */
enum confinfer_model_image_value_storage {
    CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA = 0,
    CONFINFER_MODEL_IMAGE_VALUE_STORAGE_ELIDED = 1,
};

typedef struct {
    uint32_t magic;
    uint16_t version_major;
    uint16_t version_minor;
    uint32_t header_size;
    uint32_t total_size;
    confinfer_model_id_t model_id;
    uint32_t exec_mode;
    uint32_t plan_profile;
    uint32_t flags;
    uint32_t partition_count;
    uint32_t partition_table_off;
    uint32_t partition_table_size;
    uint32_t param_desc_count;
    uint32_t param_desc_off;
    uint32_t param_data_off;
    uint32_t param_data_size;
    /*
     * Image 采用唯一的两段布局：前段只保存静态描述与参数，后段只保存
     * invocation 可写数据。static_span_size == runtime_span_offset，两个
     * span 的大小及分界均按 CONFINFER_MODEL_IMAGE_PAGE_SIZE 对齐。
     */
    uint32_t static_span_size;
    uint32_t runtime_span_offset;
    uint32_t runtime_span_size;
    /* Planner and executor share this total slot count, controller included. */
    uint32_t execution_slot_count;
    uint32_t reserved0;
    uint32_t parameter_view_count;
    uint32_t parameter_view_off;
    uint32_t parameter_binding_count;
    uint32_t parameter_binding_off;
    /* 预留给后续 TrustSpan / 物理连续映射场景。默认 bridge 下不使用。 */
    uint64_t reserved_phys_base;
    uint64_t reserved_phys_size;
} confinfer_model_image_header_t;

/*
 * partition table 分别描述只读 static view 与可写 runtime slice。
 * 两个 offset 都相对顶层 Image 基址，不能再把 runtime 数据放回 static blob。
 */
typedef struct {
    confinfer_partition_id_t partition_id;
    uint32_t flags;
    uint32_t static_off;
    uint32_t static_size;
    uint32_t runtime_off;
    uint32_t runtime_size;
    uint32_t layer_count;
    uint32_t input_count;
    uint32_t output_count;
    uint32_t internal_count;
} confinfer_model_image_partition_entry_t;

/* STATE 的 data_offset 相对 runtime_span_offset，位于各分区之前的模型驻留区。
 * 其他角色的字节存放在顶层 param data area 中，prepare 后冻结只读。
 * 对 SINGLE_CORE 的 XNNPACK 风格 GEMM 路径
 * storage_size 可能大于 byte_size
 * data_offset 起始区域会在 prepare 中变为多个
 * bias[NR] + K 行权重[NR] 的 packed block. */
typedef struct {
    confinfer_param_id_t param_id;
    confinfer_layer_id_t owner_layer_id;
    confinfer_partition_id_t owner_partition_id;
    uint32_t role;
    uint32_t dtype;
    uint32_t location;
    uint32_t flags;
    uint32_t elem_count;
    uint32_t byte_size;
    /* data_offset 起始的预留容量 允许 prepare 后覆盖为 transformed layout. */
    uint32_t storage_size;
    uint32_t data_offset;
    uint32_t ndim;
    uint32_t dims[CONFINFER_VALUE_MAX_DIMS];
    uint32_t layout;
} confinfer_model_image_param_desc_t;

enum confinfer_parameter_view_family {
    CONFINFER_PARAMETER_VIEW_FP32_GOI_X8 = 1,
};

typedef struct {
    uint32_t weight_id;
    uint32_t bias_id;
    uint32_t family;
    uint32_t flags;
    uint32_t data_offset;
    uint32_t byte_size;
    uint32_t reserved0;
    uint32_t reserved1;
} confinfer_model_image_parameter_view_t;

typedef struct {
    uint32_t partition_id;
    uint32_t unit_id;
    uint32_t view_id;
    uint32_t reserved0;
} confinfer_model_image_parameter_binding_t;

/* partition 静态镜像头；所有表和 attr offset 都相对此 static blob。 */
typedef struct {
    uint32_t magic;
    uint16_t version_major;
    uint16_t version_minor;
    uint32_t static_size;
    confinfer_partition_id_t partition_id;
    uint32_t flags;
    uint32_t layer_count;
    uint32_t value_count;
    uint32_t input_count;
    uint32_t output_count;
    uint32_t internal_count;
    uint32_t input_ref_count;
    uint32_t output_ref_count;
    uint32_t param_ref_count;
    uint32_t layer_desc_off;
    uint32_t value_desc_off;
    uint32_t layer_io_off;
    uint32_t input_ref_off;
    uint32_t output_ref_off;
    uint32_t param_ref_off;
    uint32_t execution_unit_count;
    uint32_t execution_unit_off;
    uint32_t execution_unit_input_ref_count;
    uint32_t execution_unit_input_ref_off;
    uint32_t execution_unit_output_ref_count;
    uint32_t execution_unit_output_ref_off;
    uint32_t memory_region_count;
    uint32_t memory_region_off;
    uint32_t transform_count;
    uint32_t transform_off;
    uint32_t compute_count;
    uint32_t compute_off;
    uint32_t kernel_config_count;
    uint32_t kernel_config_off;
    uint32_t attr_blob_off;
    uint32_t attr_blob_size;
    uint32_t runtime_data_size;
} confinfer_partition_image_header_t;

/* 每个 layer 的基础描述，不直接带输入输出数组，关系由 ref table 表达。 */
typedef struct {
    confinfer_layer_id_t layer_id;
    uint16_t layer_type;
    uint16_t reserved0;
    uint32_t flags;
    uint32_t workspace_bytes;
    uint32_t attr_off;
    uint32_t attr_size;
    uint32_t topo_index;
} confinfer_model_image_layer_desc_t;

/*
 * value 描述 partition 内 tensor 语义.
 * RUNTIME_DATA 时 data_offset 指向 runtime data area 中的固定切片.
 * ELIDED 时 data_offset 必须为 INVALID_DATA_OFFSET. byte_size 仍是逻辑
 * tensor 大小 因为 layer attr 和 kernel 边界校验仍需知道它的语义.
 */
typedef struct {
    confinfer_value_id_t value_id;
    uint16_t role;
    uint16_t kind;
    uint32_t flags;
    uint32_t storage;
    confinfer_layer_id_t producer_layer_id;
    uint32_t output_index;
    uint32_t dtype;
    uint32_t location;
    uint32_t elem_count;
    uint32_t byte_size;
    uint32_t data_offset;
    uint32_t ndim;
    uint32_t dims[CONFINFER_VALUE_MAX_DIMS];
    uint32_t layout;
} confinfer_model_image_value_desc_t;

/* layer 到 input/output/param ref 表的切片索引。 */
typedef struct {
    confinfer_layer_id_t layer_id;
    uint32_t input_ref_begin;
    uint32_t input_ref_count;
    uint32_t output_ref_begin;
    uint32_t output_ref_count;
    uint32_t param_ref_begin;
    uint32_t param_ref_count;
} confinfer_model_image_layer_io_t;

/* layer input/output 通过 value_id 关联到 partition value 表。 */
typedef struct {
    confinfer_value_id_t value_id;
    uint32_t reserved0;
} confinfer_model_image_value_ref_t;

/* layer 参数通过 param_id 关联到顶层 param desc / param data。 */
typedef struct {
    confinfer_param_id_t param_id;
    uint32_t role;
} confinfer_model_image_param_ref_t;

/* reference unit 对应一个 layer. 融合 unit 可覆盖连续 layer 切片. */
typedef struct {
    uint32_t unit_id;
    uint32_t flags;
    uint32_t layer_begin;
    uint32_t layer_count;
    uint32_t input_ref_begin;
    uint32_t input_ref_count;
    uint32_t output_ref_begin;
    uint32_t output_ref_count;
    uint32_t kernel_config_id;
    uint32_t fallback_kernel_id;
} confinfer_model_image_execution_unit_t;

/*
 * memory region 是 REE 预先计算容量和生命周期的物理区域.
 *
 * 动态 Conv unit 的 NCHW 边界输入使用三个 execute-lifetime region:
 *
 *   native Value (NCHW) --NCHW_TO_NHWC--> CONV_NHWC_INPUT
 *                                             |
 *                                             +--BUILD_INDIRECTION-->
 *                                                  CONV_INDIRECTION
 *   CONV_ZERO ------------------------------------------------------^
 *
 * CONV_INDIRECTION 保存一份 MR-rounded spatial 地址表而不保存输入元素,
 * 因此不是 im2col buffer。所有 batch/group 共享该表，IGEMM 在可信执行时
 * 加入 activation offset；zero 地址不应用 offset。
 * 对完整的 packed Conv -> optional BatchNorm/ReLU -> packed Conv/Pooling
 * 链，内部 value 本身可标为 NHWC。前一 IGEMM 直接写入该 value，中间算子
 * 保持布局，后一 Conv/Pooling 直接从它建立 indirection，不经过
 * CONV_NHWC_INPUT。partition 输入、输出、多消费者和任何 reference consumer
 * 一律保持 native NCHW。
 */
typedef struct {
    uint32_t region_id;
    uint32_t kind;
    uint32_t storage;
    uint32_t flags;
    uint32_t offset;
    uint32_t size;
    uint32_t alignment;
    uint32_t lifetime;
    uint32_t layout;
    uint32_t layout_kernel_config_id;
} confinfer_model_image_memory_region_t;

/*
 * 实际数据变换只在 TEE 中发生. byte_size 是目标产物大小,
 * source_size 是源数据大小. 两者可以不同, 例如 indirection table 的
 * source 是 NHWC activation 而产物是一组可信地址.
 *
 * transform_id 只用于绑定语义。prepare transform 在 model prepare 执行；
 * execute transform 由 compute 表中的对应阶段调用。
 */
typedef struct {
    uint32_t transform_id;
    uint32_t kind;
    uint32_t phase;
    uint32_t flags;
    uint32_t source_region_id;
    uint32_t destination_region_id;
    uint32_t kernel_config_id;
    uint32_t consumer_execution_unit_id;
    uint32_t source_offset;
    uint32_t destination_offset;
    uint32_t byte_size;
    uint32_t source_size;
} confinfer_model_image_transform_t;

enum confinfer_model_image_phase_group {
    CONFINFER_PHASE_SINGLE = 0,
    CONFINFER_PHASE_CONV_INDIRECTION = 1,
    CONFINFER_PHASE_POINTWISE_CHAIN = 2,
};

/* ACL LSTM gate dependencies, executed by the existing XNNPACK range kernels.
 * A binary edge is eligible only when one owner covers both complete tensors. */
#define CONFINFER_GATE_CHAIN_MAX 4U
static inline uint32_t confinfer_pointwise_edge_inputs(uint32_t from, uint32_t to,
                                                       uint32_t tiles, uint32_t slots)
{
    if (tiles == 1U) {
        if ((from == CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16 ||
             from == CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16) &&
            to == CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8)
            return 2U;
        if (from == CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8 &&
            to == CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8)
            return 2U;
        if (from == CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8 &&
            to == CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16)
            return 1U;
        return 0U;
    }
    if (tiles < slots) return 0U;
    return (from == CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON ||
            from == CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16 ||
            from == CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON) &&
           (to == CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON ||
            to == CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16 ||
            to == CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON);
}

/* REE selects group heads; members have zero kind/span. TEE validates before execution. */
typedef struct {
    uint32_t compute_id;
    uint32_t type;
    uint32_t execution_unit_id;
    uint32_t transform_id;
    uint32_t group_kind;
    uint32_t range[4];
    /* GEMM/IGEMM tile[1] spans whole MR blocks. The final range clips to M. */
    uint32_t tile[2];
    uint32_t group_span;
} confinfer_model_image_compute_t;

/* kernel config 只保存具体路径的执行参数，不保存可解释的任意 post op 链。
 * 当前 4x8 路径使用 mr/nr 表示微内核 tile，nc 表示 planner 按固定 FVP
 * cache 与 execution slot 数推导的 N 方向 compute tile。若 nc 覆盖完整 N domain，
 * XNNPACK 最后的 min(nc, N) 允许它不是 nr 倍数；只有 nc < N、实际沿 N
 * 切分时才要求按 nr 对齐。mc/kc 保持为零。 */
typedef struct {
    uint32_t kernel_id;
    uint32_t flags;
    uint32_t isa_flags;
    uint32_t mr;
    uint32_t nr;
    uint32_t mc;
    uint32_t nc;
    uint32_t kc;
} confinfer_model_image_kernel_config_t;

typedef struct {
    int32_t start_dim;
    int32_t end_dim;
} confinfer_model_image_flatten_attr_t;

typedef struct {
    int32_t dim;
    uint32_t reserved0;
} confinfer_model_image_axis_attr_t;

typedef struct {
    uint32_t in_channels;
    uint32_t out_channels;
    uint32_t groups;
    uint32_t has_bias;
    uint32_t spatial_dim;
    uint32_t kernel_size[CONFINFER_VALUE_MAX_DIMS];
    uint32_t stride[CONFINFER_VALUE_MAX_DIMS];
    int32_t padding[CONFINFER_VALUE_MAX_DIMS * 2];
    uint32_t padding_count;
    uint32_t dilation[CONFINFER_VALUE_MAX_DIMS];
} confinfer_model_image_conv_attr_t;

typedef struct {
    uint32_t spatial_dim;
    uint32_t kernel_size[CONFINFER_VALUE_MAX_DIMS];
    uint32_t stride[CONFINFER_VALUE_MAX_DIMS];
    int32_t padding[CONFINFER_VALUE_MAX_DIMS * 2];
    uint32_t padding_count;
    uint32_t dilation[CONFINFER_VALUE_MAX_DIMS];
    uint32_t return_indices;
    uint32_t ceil_mode;
    uint32_t count_include_pad;
    uint32_t divisor_override;
} confinfer_model_image_pool_attr_t;

typedef struct {
    uint32_t output_ndim;
    uint32_t output_size[CONFINFER_VALUE_MAX_DIMS];
    uint32_t return_indices;
    uint32_t reserved0;
} confinfer_model_image_adaptive_pool_attr_t;

typedef struct {
    float eps;
    uint32_t num_features;
    uint32_t affine;
    uint32_t track_running_stats;
    float momentum;
} confinfer_model_image_batchnorm_attr_t;

typedef struct {
    float eps;
    uint32_t affine;
    uint32_t num_groups;
    uint32_t num_channels;
    uint32_t normalized_ndim;
    uint32_t normalized_shape[CONFINFER_VALUE_MAX_DIMS];
} confinfer_model_image_norm_attr_t;

typedef struct {
    float p;
    uint32_t reserved0;
} confinfer_model_image_dropout_attr_t;

typedef struct {
    uint32_t in_features;
    uint32_t out_features;
    uint32_t has_bias;
    uint32_t reserved0;
} confinfer_model_image_linear_attr_t;

typedef struct {
    float alpha;
} confinfer_model_image_add_attr_t;

typedef struct {
    uint32_t size;
    int32_t dim;
} confinfer_model_image_bias_add_attr_t;

#endif
