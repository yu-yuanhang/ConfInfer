#ifndef __MODEL_IMAGE_H_CA__
#define __MODEL_IMAGE_H_CA__

#include <confinfer_protocol.h>
#include <core/ExecutionPartition.h>
#include <image/ModelImageFormat.h>
#include <image/ModelImagePlan.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Kernel {
namespace image {

/*
 * ModelImage 可以理解为 REE 交给 TEE 的一份连续二进制文件.
 * REE 将模型结构 参数描述 参数字节和执行计划依次写入.
 * TEE 只依据 header 中的 offset 找到每一部分. 默认 bridge 的分段 copy
 * 和 TrustSpan 的共享映射只改变传输方式 不改变这份文件的逻辑格式.
 *
 * 1. 顶层 Image
 *
 * ModelImage
 * image base
 * |
 * +-- model header
 * |     model_id partition_count partition_table_off
 * |     param_desc_off param_data_off total_size
 * |
 * +-- partition table
 * |     partition 0 -> image_off image_size
 * |     partition 1 -> image_off image_size
 * |
 * +-- global parameter descriptor table
 * |     param_id -> dtype shape byte_size storage_size data_offset
 * |
 * +-- partition static image 0
 * +-- partition static image 1
 * +-- global parameter data area
 * +-- page padding
 * +-- partition runtime slice 0（末尾为页对齐 PARALLEL_CONTROL）
 * +-- partition runtime slice 1（末尾为页对齐 PARALLEL_CONTROL）
 *
 * 参数描述和参数字节分开保存. storage_size 是 data_offset 对应的预留容量.
 * layer 不直接保存参数地址.
 * 它通过下面的链路定位参数字节.
 *
 * layer param_ref -> param_id -> global param desc -> data_offset -> parameter bytes
 *
 * 2. 一个 partition 内部的 Image
 *
 * PartitionImage
 * partition base
 * |
 * +-- partition header
 * |
 * +-- layer desc table
 * |     layer 0 -> type topo_index attr
 * |     layer 1 -> type topo_index attr
 * |
 * +-- value desc table
 * |     value X -> partition input
 * |     value Z -> internal value
 * |     value Y -> partition output
 * |
 * +-- layer IO and parameter ref tables
 * |     layer 0 -> input X output Z parameter W B
 * |     layer 1 -> input Z output Y
 * |
 * +-- execution unit table
 * +-- execution unit external input output ref tables
 * +-- memory region table
 * +-- transform table
 * +-- compute-range table and fixed kernel configuration table
 * +-- kernel config table
 * |
 * +-- attr blob
 * |
 * runtime value/workspace 不再位于 partition static image 内，而在顶层
 * runtime span 中按 partition 分片保存。
 *
 * 通常每个 value 在 runtime data area 中有自己的固定切片.
 * 已注册的 fusion unit 可以将只在 unit 内部流动的临时 value 标记为 ELIDED.
 * 例如 Linear -> ReLU 的 Z 仍在 value table 中保留 dtype shape 和 producer
 * 语义 但没有物理切片. 融合 kernel 在寄存器中完成 ReLU 后直接写入 Y.
 *
 * value X -> partition runtime base + X.data_offset
 * value Z -> ELIDED no runtime_data slice
 * value Y -> partition runtime base + Y.data_offset
 *
 * 除明确标记为 ELIDED 的 fusion 临时值外 当前不做 value 生命周期复用.
 * 中间 value 用完后也不会被后续 value 覆盖.
 *
 * 3. TA 当前真正怎样使用它
 *
 * TA prepare 会解析 layer value IO parameter attr 和 runtime data area.
 * 随后建立 ta_partition ta_layer ta_value ta_param 等运行时语义对象.
 * ta_value.data.ptr 指向 runtime data area 的对应切片.
 * ta_param.data.ptr 指向顶层 parameter data area 的对应参数字节.
 *
 * 单核路径按 compute 表顺序遍历完整 range。PARALLEL profile 只由 REE
 * 配置 execution slots；每个 slot 一次进入 TEE，并在 TEE 内按相同的
 * compute 顺序动态领取 tile。Conv 的 execute transform 与 IGEMM compute
 * 是有序 phase，REE 不投递 tile，也不维护 ready queue 或 DAG 状态。
 *
 */
class ModelImage {
public:
    ModelImage();

    const uint8_t *data() const { return _buffer.empty() ? nullptr : _buffer.data(); }
    uint8_t *data() { return _buffer.empty() ? nullptr : _buffer.data(); }
    size_t size() const { return _buffer.size(); }
    bool empty() const { return _buffer.empty(); }
    bool valid() const;

    const ModelImageHeader *header() const;
    ModelImageHeader *header();
    const ModelImagePartitionEntry *partitionTable() const;
    ModelImagePartitionEntry *partitionTable();
    const ModelImagePartitionEntry *findPartition(confinfer_partition_id_t partition_id) const;
    ModelImagePartitionEntry *findPartition(confinfer_partition_id_t partition_id);
    const ModelImageParamDesc *paramDescs() const;
    ModelImageParamDesc *paramDescs();
    const uint8_t *paramData() const;
    uint8_t *paramData();
    const uint8_t *partitionStatic(const ModelImagePartitionEntry& entry) const;
    uint8_t *partitionStatic(const ModelImagePartitionEntry& entry);
    const uint8_t *partitionRuntime(const ModelImagePartitionEntry& entry) const;
    uint8_t *partitionRuntime(const ModelImagePartitionEntry& entry);

    const std::vector<uint8_t>& buffer() const { return _buffer; }
    std::vector<uint8_t>& buffer() { return _buffer; }

    void reset();
    void reset(std::vector<uint8_t> bytes);

private:
    std::vector<uint8_t> _buffer;
};

class ModelImageBuilder {
public:
    ModelImage build(confinfer_model_id_t model_id,
                     const std::vector<Kernel::core::ExecPartition>& parts,
                     ModelImagePlanProfile profile = ModelImagePlanProfile::REFERENCE,
                     uint64_t reserved_phys_base = 0,
                     uint64_t reserved_phys_size = 0,
                     uint32_t execution_slot_count = 0) const;

    ModelImage build(confinfer_model_id_t model_id,
                     const std::vector<Kernel::core::ExecPartition>& parts,
                     ModelImagePlanProfile profile,
                     ModelImageExecMode exec_mode,
                     uint64_t reserved_phys_base = 0,
                     uint64_t reserved_phys_size = 0,
                     uint32_t execution_slot_count = 0) const;

private:
    ModelImagePlanner _planner;
};

} // namespace image
} // namespace Kernel

#endif
