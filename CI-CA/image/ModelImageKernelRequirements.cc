#include <image/ModelImageKernelRequirements.h>

#include <core/ops/convolution.h>
#include <core/ops/linear.h>
#include <core/ops/normalization.h>

#include <algorithm>
#include <unordered_map>
#include <core/ExecutionPartition.h>
#include <limits>

namespace Kernel {
namespace image {

namespace {

constexpr uint32_t kNeonMr = 4;
constexpr uint32_t kNeonNr = 8;

bool to_u32(uint64_t value, uint32_t *result)
{
    if (!result || value > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    *result = static_cast<uint32_t>(value);
    return true;
}

bool multiply_u64(uint64_t left, uint64_t right, uint64_t *result)
{
    if (!result || (right != 0U && left > std::numeric_limits<uint64_t>::max() / right)) {
        return false;
    }
    *result = left * right;
    return true;
}

bool valid_fp32_bias(Kernel::core::Layer *layer,
                     bool has_bias,
                     uint32_t expected_elements)
{
    const UINT bias_id = layer ? layer->paramId(Kernel::core::ParamRole::BIAS) :
                                INVALID_VALUE_U;
    const Kernel::core::Data_t *bias = layer ?
        layer->param(Kernel::core::ParamRole::BIAS) : nullptr;

    if (!has_bias) {
        return bias_id == INVALID_VALUE_U && !bias;
    }
    return bias_id != INVALID_VALUE_U && bias &&
           bias->dtype == Kernel::core::DataType::FP32 &&
           bias->shape.size == expected_elements;
}

} // namespace

/* 参考 XNNPACK fully-connected-nc.c weights cache 的权重、bias 与 packing 配置复用条件。 */
std::unordered_set<uint32_t> collectInplacePackedLinearWeights(
    const std::vector<Kernel::core::ExecPartition>& parts)
{
    using namespace Kernel::core;
    struct Use {
        UINT partition, bias, k, n;
        bool valid;
    };
    std::unordered_map<UINT, Use> uses;
    const ParamRole roles[] = {ParamRole::WEIGHT, ParamRole::BIAS,
                              ParamRole::RUNNING_MEAN, ParamRole::RUNNING_VAR};
    for (const auto& part : parts) {
        if (part.domain() != ExecutionDomain::ED_CPU_TEE) continue;
        for (Layer* layer : part.topo()) {
            ModelImagePackedLinearRequirements requirements;
            const bool linear_ok = getPackedLinearRequirements(layer, &requirements);
            const auto* linear = dynamic_cast<const Linear_L*>(layer);
            for (ParamRole role : roles) {
                const UINT id = layer->paramId(role);
                if (id == INVALID_VALUE_U) continue;
                Use use{part.id(), layer->paramId(ParamRole::BIAS),
                        linear ? linear->inFeatures() : 0U,
                        linear ? linear->outFeatures() : 0U,
                        role == ParamRole::WEIGHT && linear_ok};
                auto inserted = uses.emplace(id, use);
                if (!inserted.second) {
                    auto& previous = inserted.first->second;
                    previous.valid = previous.valid && use.valid &&
                        previous.bias == use.bias &&
                        previous.k == use.k && previous.n == use.n;
                }
            }
        }
    }
    std::unordered_set<uint32_t> result;
    for (const auto& use : uses) if (use.second.valid) result.insert(use.first);
    return result;
}

bool getPackedBatchNormRequirements(
    Kernel::core::Layer *layer,
    ModelImagePackedBatchNormRequirements *requirements)
{
    const auto *bn = dynamic_cast<const Kernel::core::BatchNorm2d_L *>(layer);
    const Kernel::core::Data_t *weight = layer ?
        layer->param(Kernel::core::ParamRole::WEIGHT) : nullptr;
    const Kernel::core::Data_t *bias = layer ?
        layer->param(Kernel::core::ParamRole::BIAS) : nullptr;
    const Kernel::core::Data_t *mean = layer ?
        layer->param(Kernel::core::ParamRole::RUNNING_MEAN) : nullptr;
    const Kernel::core::Data_t *variance = layer ?
        layer->param(Kernel::core::ParamRole::RUNNING_VAR) : nullptr;
    const uint64_t channels = bn ? bn->numFeatures() : 0U;
    const uint64_t packed_channels = ((channels + kNeonNr - 1U) / kNeonNr) * kNeonNr;
    uint64_t source_bytes = 0U;
    uint64_t packed_bytes = 0U;

    if (requirements) *requirements = {};
    if (!layer || !bn || !requirements ||
        layer->type() != Kernel::core::LayerType::BATCHNORM2D ||
        layer->inputNum() != 1U || layer->outputNum() != 1U ||
        layer->input(0).data.dtype != Kernel::core::DataType::FP32 ||
        layer->output(0).data.dtype != Kernel::core::DataType::FP32 ||
        layer->input(0).data.shape.ndim != 4U ||
        layer->input(0).data.shape.dims[1] != channels ||
        layer->input(0).data.shape.size != layer->output(0).data.shape.size ||
        !channels || !bn->affine() || !bn->trackRunningStats() ||
        !weight || !bias || !mean || !variance ||
        layer->paramId(Kernel::core::ParamRole::WEIGHT) == INVALID_VALUE_U ||
        weight->dtype != Kernel::core::DataType::FP32 ||
        bias->dtype != Kernel::core::DataType::FP32 ||
        mean->dtype != Kernel::core::DataType::FP32 ||
        variance->dtype != Kernel::core::DataType::FP32 ||
        weight->shape.size != channels || bias->shape.size != channels ||
        mean->shape.size != channels || variance->shape.size != channels ||
        !multiply_u64(channels, sizeof(float), &source_bytes) ||
        !multiply_u64(packed_channels, 2U * sizeof(float), &packed_bytes) ||
        !to_u32(source_bytes, &requirements->source_weight_bytes) ||
        !to_u32(packed_bytes, &requirements->packed_weight_bytes)) {
        return false;
    }
    return true;
}

bool getPackedLinearRequirements(
    Kernel::core::Layer *layer,
    ModelImagePackedLinearRequirements *requirements)
{
    const auto *linear = dynamic_cast<const Kernel::core::Linear_L *>(layer);
    const Kernel::core::Data_t *weight = layer ?
        layer->param(Kernel::core::ParamRole::WEIGHT) : nullptr;
    const UINT weight_id = layer ? layer->paramId(Kernel::core::ParamRole::WEIGHT) :
                                  INVALID_VALUE_U;
    uint64_t source_weight_bytes = 0;
    uint64_t output_elements = 0;
    uint64_t packed_weight_bytes = 0;
    uint64_t packed_channels = 0;
    uint64_t weight_elements = 0;
    uint64_t packed_elements = 0;

    if (requirements) {
        *requirements = {};
    }
    if (!layer || !linear || !requirements ||
        layer->type() != Kernel::core::LayerType::LINEAR ||
        layer->inputNum() != 1U || layer->outputNum() != 1U ||
        layer->input(0).data.dtype != Kernel::core::DataType::FP32 ||
        layer->output(0).data.dtype != Kernel::core::DataType::FP32 ||
        !weight || weight_id == INVALID_VALUE_U ||
        weight->dtype != Kernel::core::DataType::FP32 ||
        linear->inFeatures() == 0U || linear->outFeatures() == 0U ||
        layer->input(0).data.shape.size % linear->inFeatures() != 0U ||
        !valid_fp32_bias(layer, linear->biasEnabled(), linear->outFeatures())) {
        return false;
    }

    if (!multiply_u64(linear->inFeatures(), linear->outFeatures(), &weight_elements) ||
        !multiply_u64(weight_elements, sizeof(float), &source_weight_bytes) ||
        !multiply_u64(layer->input(0).data.shape.size / linear->inFeatures(),
                      linear->outFeatures(), &output_elements)) {
        return false;
    }
    packed_channels =
        ((static_cast<uint64_t>(linear->outFeatures()) + kNeonNr - 1U) / kNeonNr) * kNeonNr;
    if (!multiply_u64(packed_channels, static_cast<uint64_t>(linear->inFeatures()) + 1U,
                      &packed_elements) ||
        !multiply_u64(packed_elements, sizeof(float), &packed_weight_bytes) ||
        weight->shape.size != weight_elements ||
        output_elements != layer->output(0).data.shape.size ||
        static_cast<uint64_t>(weight->shape.size) * weight->getTypeSize() !=
            source_weight_bytes ||
        !to_u32(source_weight_bytes, &requirements->source_weight_bytes) ||
        !to_u32(packed_weight_bytes, &requirements->packed_weight_bytes)) {
        return false;
    }
    return true;
}

bool getPackedConv2dRequirements(
    Kernel::core::Layer *layer,
    ModelImagePackedConv2dRequirements *requirements)
{
    const auto *conv = dynamic_cast<const Kernel::core::ConvNd_L *>(layer);
    const Kernel::core::Data_t *weight = layer ?
        layer->param(Kernel::core::ParamRole::WEIGHT) : nullptr;
    const UINT weight_id = layer ? layer->paramId(Kernel::core::ParamRole::WEIGHT) :
                                  INVALID_VALUE_U;
    uint32_t pad_top = 0;
    uint32_t pad_bottom = 0;
    uint32_t pad_left = 0;
    uint32_t pad_right = 0;
    int64_t padded_height = 0;
    int64_t padded_width = 0;
    int64_t output_height = 0;
    int64_t output_width = 0;
    uint64_t kernel_elements = 0;
    uint64_t input_elements = 0;
    uint64_t output_elements = 0;
    uint64_t output_pixels = 0;
    uint64_t rounded_output_pixels = 0;
    uint64_t source_weight_bytes = 0;
    uint64_t packed_weight_bytes = 0;
    uint64_t indirection_bytes = 0;
    uint64_t indirection_entries = 0;
    uint64_t input_bytes = 0;
    uint64_t zero_bytes = 0;
    uint64_t packed_inner_elements = 0;
    uint64_t packed_output_tiles = 0;
    uint64_t weight_elements = 0;
    const bool depthwise_9p8c = conv && conv->kernelSize().size() == 2U &&
        conv->kernelSize()[0] == 3U && conv->kernelSize()[1] == 3U &&
        conv->groups() == conv->inChannels() &&
        conv->outChannels() == conv->inChannels();

    if (requirements) {
        *requirements = {};
    }
    if (!layer || !conv || !requirements ||
        layer->type() != Kernel::core::LayerType::CONV2D ||
        layer->inputNum() != 1U || layer->outputNum() != 1U ||
        layer->input(0).data.dtype != Kernel::core::DataType::FP32 ||
        layer->output(0).data.dtype != Kernel::core::DataType::FP32 ||
        layer->input(0).data.shape.ndim != 4U ||
        layer->output(0).data.shape.ndim != 4U || !weight ||
        weight_id == INVALID_VALUE_U || weight->dtype != Kernel::core::DataType::FP32 ||
        conv->spatialDim() != 2U || conv->kernelSize().size() != 2U ||
        conv->stride().size() != 2U || conv->dilation().size() != 2U ||
        (conv->padding().size() != 2U && conv->padding().size() != 4U) ||
        conv->groups() == 0U || conv->inChannelsPerGroup() == 0U ||
        conv->outChannelsPerGroup() == 0U || conv->kernelSize()[0] == 0U ||
        conv->kernelSize()[1] == 0U || conv->stride()[0] == 0U ||
        conv->stride()[1] == 0U || conv->dilation()[0] == 0U ||
        conv->dilation()[1] == 0U || conv->inChannels() % conv->groups() != 0U ||
        conv->outChannels() % conv->groups() != 0U ||
        layer->input(0).data.shape.dims[0] == 0U ||
        layer->input(0).data.shape.dims[1] != conv->inChannels() ||
        layer->output(0).data.shape.dims[0] != layer->input(0).data.shape.dims[0] ||
        layer->output(0).data.shape.dims[1] != conv->outChannels() ||
        !valid_fp32_bias(layer, conv->biasEnabled(), conv->outChannels()) ||
        conv->padding()[0] < 0 || conv->padding()[1] < 0 ||
        (conv->padding().size() == 4U &&
         (conv->padding()[2] < 0 || conv->padding()[3] < 0))) {
        return false;
    }

    if (conv->padding().size() == 2U) {
        pad_top = static_cast<uint32_t>(conv->padding()[0]);
        pad_bottom = pad_top;
        pad_left = static_cast<uint32_t>(conv->padding()[1]);
        pad_right = pad_left;
    } else {
        pad_top = static_cast<uint32_t>(conv->padding()[0]);
        pad_bottom = static_cast<uint32_t>(conv->padding()[1]);
        pad_left = static_cast<uint32_t>(conv->padding()[2]);
        pad_right = static_cast<uint32_t>(conv->padding()[3]);
    }
    padded_height = static_cast<int64_t>(layer->input(0).data.shape.dims[2]) + pad_top +
        pad_bottom - static_cast<int64_t>(conv->dilation()[0]) *
        (conv->kernelSize()[0] - 1U) - 1;
    padded_width = static_cast<int64_t>(layer->input(0).data.shape.dims[3]) + pad_left +
        pad_right - static_cast<int64_t>(conv->dilation()[1]) *
        (conv->kernelSize()[1] - 1U) - 1;
    if (padded_height < 0 || padded_width < 0) {
        return false;
    }
    output_height = padded_height / conv->stride()[0] + 1;
    output_width = padded_width / conv->stride()[1] + 1;
    if (output_height <= 0 || output_width <= 0 ||
        layer->output(0).data.shape.dims[2] != static_cast<uint32_t>(output_height) ||
        layer->output(0).data.shape.dims[3] != static_cast<uint32_t>(output_width)) {
        return false;
    }

    if (output_height > std::numeric_limits<uint32_t>::max() ||
        output_width > std::numeric_limits<uint32_t>::max() ||
        !multiply_u64(conv->kernelSize()[0], conv->kernelSize()[1], &kernel_elements) ||
        !multiply_u64(layer->input(0).data.shape.dims[0], conv->inChannels(), &input_elements) ||
        !multiply_u64(input_elements, layer->input(0).data.shape.dims[2], &input_elements) ||
        !multiply_u64(input_elements, layer->input(0).data.shape.dims[3], &input_elements) ||
        !multiply_u64(layer->input(0).data.shape.dims[0], conv->outChannels(),
                      &output_elements) ||
        !multiply_u64(output_elements, static_cast<uint64_t>(output_height),
                      &output_elements) ||
        !multiply_u64(output_elements, static_cast<uint64_t>(output_width),
                      &output_elements)) {
        return false;
    }
    output_pixels = static_cast<uint64_t>(output_height) * output_width;
    rounded_output_pixels = ((output_pixels + kNeonMr - 1U) / kNeonMr) * kNeonMr;
    packed_output_tiles = depthwise_9p8c ?
        (static_cast<uint64_t>(conv->outChannels()) + kNeonNr - 1U) / kNeonNr :
        (static_cast<uint64_t>(conv->outChannelsPerGroup()) + kNeonNr - 1U) / kNeonNr;
    if (!multiply_u64(conv->outChannels(), conv->inChannelsPerGroup(), &weight_elements) ||
        !multiply_u64(weight_elements, kernel_elements, &weight_elements) ||
        !multiply_u64(weight_elements, sizeof(float), &source_weight_bytes) ||
        !multiply_u64(kernel_elements, conv->inChannelsPerGroup(), &packed_inner_elements) ||
        packed_inner_elements == std::numeric_limits<uint64_t>::max() ||
        !multiply_u64(packed_output_tiles, kNeonNr, &packed_output_tiles) ||
        !multiply_u64(packed_inner_elements + 1U, packed_output_tiles,
                      &packed_inner_elements) ||
        (!depthwise_9p8c &&
         !multiply_u64(conv->groups(), packed_inner_elements, &packed_inner_elements)) ||
        !multiply_u64(packed_inner_elements, sizeof(float), &packed_weight_bytes) ||
        !multiply_u64(input_elements, sizeof(float), &input_bytes)) {
        return false;
    }
    if (depthwise_9p8c) {
        /* Match XNNPACK reshape_dwconv: adjacent output columns reuse the
         * overlapping 3x3 input-pointer rows. Dilation breaks that overlap. */
        const uint64_t step_width = conv->dilation()[1] == 1U ?
            std::min<uint64_t>(conv->stride()[1], conv->kernelSize()[1]) :
            conv->kernelSize()[1];
        const uint64_t step_height = kernel_elements +
            (static_cast<uint64_t>(output_width) - 1U) * step_width *
                conv->kernelSize()[0];
        if (!multiply_u64(static_cast<uint64_t>(output_height), step_height,
                          &indirection_entries)) {
            return false;
        }
    } else if (!multiply_u64(rounded_output_pixels, kernel_elements,
                             &indirection_entries)) {
        return false;
    }
    if (!multiply_u64(indirection_entries, sizeof(const float *),
                      &indirection_bytes)) {
        return false;
    }
    zero_bytes = static_cast<uint64_t>(conv->inChannelsPerGroup()) * sizeof(float);
    if (layer->input(0).data.shape.size != input_elements ||
        layer->output(0).data.shape.size != output_elements ||
        weight->shape.size != weight_elements ||
        static_cast<uint64_t>(weight->shape.size) * weight->getTypeSize() !=
            source_weight_bytes ||
        !to_u32(source_weight_bytes, &requirements->source_weight_bytes) ||
        !to_u32(packed_weight_bytes, &requirements->packed_weight_bytes) ||
        !to_u32(input_bytes, &requirements->nhwc_input_bytes) ||
        !to_u32(indirection_bytes, &requirements->indirection_bytes) ||
        !to_u32(zero_bytes, &requirements->zero_bytes)) {
        return false;
    }
    requirements->depthwise_9p8c = depthwise_9p8c;
    return true;
}

} // namespace image
} // namespace Kernel
