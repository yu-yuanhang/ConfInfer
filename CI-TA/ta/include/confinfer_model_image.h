#ifndef CONFINFER_MODEL_IMAGE_H
#define CONFINFER_MODEL_IMAGE_H

#include <stdint.h>

#include <confinfer_protocol.h>

/*
 * ModelImage 是 REE -> TEE 之间传递“TEE 子模型”的统一连续镜像格式。
 *
 * 这份格式的目标不是表达完整训练框架语义，而是表达：
 * 1. 当前模型里需要交给 TEE 的所有 partition
 * 2. 每个 partition 的 layer/value/param 引用关系
 * 3. 参数数据在整份镜像中的连续存放方式
 * 4. partition 内运行时 value buffer 的预留布局
 *
 * 当前设计的核心思想：
 * - REE 侧先把模型结构信息和参数信息打包成一块连续的 image
 * - TEE 侧拿到 image 后，以“偏移 + 视图”的方式解析
 * - 运行时语义对象可以存在，但尽量不要再复制静态结构和参数数据
 * - 默认 bridge 下如果共享内存不足，允许按 chunk 逐步传输；
 *   但 chunk 只是传输手段，不改变 image 本身的逻辑布局
 *
 * minor version 17 起，所有 profile 统一使用两个页级 span；当前 minor
 * version 21 使用 execution unit、ordered compute range、tile shape 和
 * 固定 kernel config，不再携带 task DAG：
 *
 * model image
 * +--------------------------------------------------------------+
 * | confinfer_model_image_header_t                               |
 * +--------------------------------------------------------------+
 * | partition table : confinfer_model_image_partition_entry_t[]  |
 * +--------------------------------------------------------------+
 * | param desc table : confinfer_model_image_param_desc_t[]      |
 * +--------------------------------------------------------------+
 * | partition static blob #0 / #1 / ...                          |
 * +--------------------------------------------------------------+
 * | contiguous raw/packed param data area                        |
 * +--------------------------------------------------------------+
 * | page padding                                                 |
 * +==============================================================+
 * | partition runtime slice #0 / #1 / ...                        |
 * +--------------------------------------------------------------+
 * | PARALLEL_CONTROL（所有 profile 预留，末尾页对齐 region）    |
 * +--------------------------------------------------------------+
 *
 * 其中：
 * - 顶层 header 描述整份 image 以及 static/runtime 页边界
 * - partition table 分别给出 partition_id -> static/runtime 切片
 * - param desc table 描述全局参数元数据
 * - param data area 顺序保存所有参数字节
 *
 * 每个 partition 的 static blob 是独立的线性只读布局：
 *
 * partition static blob
 * +--------------------------------------------------------------+
 * | confinfer_partition_image_header_t                           |
 * +--------------------------------------------------------------+
 * | layer desc table : confinfer_model_image_layer_desc_t[]      |
 * +--------------------------------------------------------------+
 * | value desc table : confinfer_model_image_value_desc_t[]      |
 * +--------------------------------------------------------------+
 * | layer io table : confinfer_model_image_layer_io_t[]          |
 * +--------------------------------------------------------------+
 * | input refs : confinfer_model_image_value_ref_t[]             |
 * +--------------------------------------------------------------+
 * | output refs : confinfer_model_image_value_ref_t[]            |
 * +--------------------------------------------------------------+
 * | param refs : confinfer_model_image_param_ref_t[]             |
 * +--------------------------------------------------------------+
 * | execution unit / region / transform / compute / kernel tables|
 * +--------------------------------------------------------------+
 * | attr blob                                                    |
 * +--------------------------------------------------------------+
 * 当前语义边界是：
 * - static span 保存顶层表、partition 静态表、attr 和 raw/packed 参数
 * - runtime span 保存各 partition 的 value、workspace、NHWC、indirection、
 *   zero，以及并行阶段使用的控制区
 * - 两段不共享物理页；TrustSpan controller 完成 packing 后将 static 降为只读
 *
 * 也就是说，当前实现里：
 * - param 数据来自 model image 顶层参数区
 * - value 的 data.ptr 指向 partition 对应的 runtime slice
 * - layer 的 input/output/param 关系通过 ref table 建立
 *
 * 因此 TEE 在解析 image 时，主要做的是：
 * - 校验各 offset / size 是否合法
 * - 建立 ta_model / ta_partition / ta_layer / ta_value / ta_param 这些语义对象
 * - 让这些对象尽量“指向 image”，而不是把 image 内容拆成多份复制
 *
 * 这个头文件只负责“镜像格式定义”。
 * 它不负责：
 * - CA/TA 命令调用协议
 * - bridge 传输策略
 * - TEE 运行时对象实现
 *
 * 这三者分别属于：
 * - confinfer_protocol.h
 * - bridge / host 层
 * - confinfer_ta_runtime.h / .c
 */

#define CONFINFER_MODEL_IMAGE_MAGIC UINT32_C(0x43494d47)
#define CONFINFER_MODEL_IMAGE_VERSION_MAJOR UINT16_C(1)
#define CONFINFER_MODEL_IMAGE_VERSION_MINOR UINT16_C(29)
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

enum confinfer_model_image_transform_kind {
    CONFINFER_MODEL_IMAGE_TRANSFORM_NONE = 0,
    CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER = 1,
    /* 动态 Conv 路径只重排当前 activation 的维度, 不展开 im2col 矩阵. */
    CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC = 2,
    /* 基于当前 NHWC activation 建立 Conv 输入地址表. */
    CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION = 3,
    /* XNNPACK NHWC pooling window address table. */
    CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_POOL_INDIRECTION = 4,
    /* XNNPACK packw_gemm_gio equivalent for a runtime MatMul RHS. */
    CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS = 5,
};

enum confinfer_model_image_transform_phase {
    CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE = 0,
    CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE = 1,
};

enum confinfer_model_image_compute_type {
    CONFINFER_MODEL_IMAGE_COMPUTE_REFERENCE = 0,
    CONFINFER_MODEL_IMAGE_COMPUTE_NCHW_TO_NHWC_1D = 1,
    CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D = 2,
    CONFINFER_MODEL_IMAGE_COMPUTE_LINEAR_2D = 3,
    CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D = 4,
    CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D = 5,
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

/* 全局参数描述表。真正的参数字节统一存放在顶层 param data area 中。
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

typedef struct {
    uint32_t compute_id;
    uint32_t type;
    uint32_t execution_unit_id;
    uint32_t transform_id;
    uint32_t flags;
    uint32_t range[4];
    uint32_t tile[2];
    uint32_t reserved0;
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
