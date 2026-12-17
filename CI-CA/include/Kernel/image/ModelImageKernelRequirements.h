#ifndef __MODEL_IMAGE_KERNEL_REQUIREMENTS_H_CA__
#define __MODEL_IMAGE_KERNEL_REQUIREMENTS_H_CA__

#include <cstdint>
#include <vector>
#include <unordered_set>

namespace Kernel {
namespace core {
class Layer;
class ExecPartition;
}
namespace image {

/*
 * These are the public, plaintext-independent facts of the fixed XNNPACK-style
 * paths. Builder uses them to reserve Image capacity before serialization, and
 * Planner uses the same facts before selecting a kernel. Keeping both callers
 * on one contract prevents a selected kernel from lacking its required storage.
 */
struct ModelImagePackedLinearRequirements {
    uint32_t source_weight_bytes = 0;
    uint32_t packed_weight_bytes = 0;
};

struct ModelImagePackedConv2dRequirements {
    uint32_t source_weight_bytes = 0;
    uint32_t packed_weight_bytes = 0;
    uint32_t nhwc_input_bytes = 0;
    uint32_t indirection_bytes = 0;
    uint32_t zero_bytes = 0;
    bool depthwise_9p8c = false;
};

struct ModelImagePackedBatchNormRequirements {
    uint32_t source_weight_bytes = 0;
    uint32_t packed_weight_bytes = 0;
};

std::unordered_set<uint32_t> collectInplacePackedLinearWeights(
    const std::vector<Kernel::core::ExecPartition>& parts);

bool getPackedLinearRequirements(
    Kernel::core::Layer *layer,
    ModelImagePackedLinearRequirements *requirements);

bool getPackedConv2dRequirements(
    Kernel::core::Layer *layer,
    ModelImagePackedConv2dRequirements *requirements);

bool getPackedBatchNormRequirements(
    Kernel::core::Layer *layer,
    ModelImagePackedBatchNormRequirements *requirements);

} // namespace image
} // namespace Kernel

#endif
