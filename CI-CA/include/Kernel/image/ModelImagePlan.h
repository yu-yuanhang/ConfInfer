#ifndef __MODEL_IMAGE_PLAN_H_CA__
#define __MODEL_IMAGE_PLAN_H_CA__

#include <core/ExecutionPartition.h>
#include <image/ModelImageFormat.h>

#include <cstdint>
#include <vector>

namespace Kernel {
namespace image {

/*
 * profile 是论文实验的累加组合标签. 它只由 REE planner 读取.
 * TEE 只根据 Image 中的 unit、kernel config、region、transform 和
 * compute range/tile 执行。
 */
enum class ModelImagePlanProfile : uint32_t {
    REFERENCE = CONFINFER_MODEL_IMAGE_PLAN_REFERENCE,
    SINGLE_CORE = CONFINFER_MODEL_IMAGE_PLAN_SINGLE_CORE,
    SINGLE_CORE_FUSED = CONFINFER_MODEL_IMAGE_PLAN_SINGLE_CORE_FUSED,
    DYNAMIC_DATA = CONFINFER_MODEL_IMAGE_PLAN_DYNAMIC_DATA,
    PARALLEL = CONFINFER_MODEL_IMAGE_PLAN_PARALLEL,
};

/*
 * 这是 REE 已完成的单元选择. input output ref 的具体 offset 仍由 Builder
 * 依据当前 partition 序列化. 这样 planner 只处理选择 不处理字节布局.
 */
struct ModelImageUnitPlan {
    uint32_t unit_id = 0;
    uint32_t layer_begin = 0;
    uint32_t layer_count = 0;
    uint32_t kernel_config_id = 0;
    uint32_t fallback_kernel_id = CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE;
    uint32_t cache_source_plus_one = 0;
};

/*
 * storage_offset 相对于所选 storage 的数据区起点.
 * 对 PARTITION_RUNTIME 而言 offset 始终相对该 partition 的 runtime slice.
 * 这样 planner 只规划数据切片 不依赖静态表最终占用的字节数.
 */
struct ModelImageMemoryRegionPlan {
    uint32_t region_id = 0;
    uint32_t kind = 0;
    uint32_t storage = 0;
    uint32_t flags = 0;
    uint32_t storage_offset = 0;
    uint32_t size = 0;
    uint32_t alignment = 1;
    uint32_t lifetime = 0;
    uint32_t layout = 0;
    uint32_t layout_kernel_config_id = CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID;
};

struct ModelImageValueAliasPlan {
    confinfer_value_id_t value_id = 0;
    confinfer_value_id_t source_value_id = 0;
    uint32_t byte_offset = 0;
};

struct ModelImagePartitionPlan {
    confinfer_partition_id_t partition_id = CONFINFER_INVALID_PARTITION_ID;
    std::vector<ModelImageUnitPlan> units;
    /*
     * 融合 unit 的内部 value 仍保留在 value table 中表达图语义.
     * 这些 id 不进入 runtime data area. Builder 和容量规划必须共享此表.
     */
    std::vector<confinfer_value_id_t> elided_value_ids;
    std::vector<ModelImageValueAliasPlan> value_aliases;
    std::vector<confinfer_value_id_t> goi_rhs_ids;
    /* Internal values in a complete packed Conv -> optional BatchNorm/ReLU ->
     * packed Conv/Pool chain. Their logical dimensions remain NCHW while the
     * runtime bytes stay NHWC across the complete chain. */
    std::vector<confinfer_value_id_t> nhwc_value_ids;
    std::vector<ModelImageKernelConfig> kernel_configs;
    std::vector<ModelImageMemoryRegionPlan> memory_regions;
    std::vector<ModelImageTransform> transforms;
    uint32_t partition_data_size = 0;
};

class ModelImagePlan {
public:
    ModelImagePlanProfile profile() const { return _profile; }
    uint32_t executionSlotCount() const { return _execution_slot_count; }
    const ModelImagePartitionPlan* findPartition(confinfer_partition_id_t partition_id) const;

private:
    friend class ModelImagePlanner;

    ModelImagePlanProfile _profile = ModelImagePlanProfile::REFERENCE;
    uint32_t _execution_slot_count = 1;
    std::vector<ModelImagePartitionPlan> _partitions;
};

/*
 * Planner 是 REE 优化决策的边界. 它只读取计算图结构 shape 和实验 profile.
 * 它不读取参数明文 不创建 Image 字节 也不负责 bridge 传输.
 */
class ModelImagePlanner {
public:
    ModelImagePlan makePlan(const std::vector<Kernel::core::ExecPartition>& parts,
                            ModelImagePlanProfile profile,
                            const std::vector<ModelImageParamDesc>& param_descs,
                            uint32_t model_param_data_size,
                            uint32_t execution_slot_count = 1,
                            const std::vector<ModelImageParameterView>& views = {}) const;
};

} // namespace image
} // namespace Kernel

#endif
