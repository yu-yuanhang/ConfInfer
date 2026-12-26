#include <sequence.h>
#include <confinfer_slice.h>
#include <confinfer_concat_param.h>
#include <confinfer_transpose.h>
#include <image/ModelImage.h>
#include <image/ModelImageKernelRequirements.h>

#include <core/ops/activation.h>
#include <core/ops/arithmetic.h>
#include <core/ops/convolution.h>
#include <core/ops/linear.h>
#include <core/ops/normalization.h>
#include <core/ops/pool.h>
#include <core/ops/reshape.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Kernel {
namespace image {

namespace {

uint32_t data_type_to_proto(Kernel::core::DataType dtype)
{
    switch (dtype) {
    case Kernel::core::DataType::FP16:
        return CONFINFER_DTYPE_FP16;
    case Kernel::core::DataType::INT8:
        return CONFINFER_DTYPE_INT8;
    case Kernel::core::DataType::INT32:
        return CONFINFER_DTYPE_INT32;
    case Kernel::core::DataType::FP32:
    default:
        return CONFINFER_DTYPE_FP32;
    }
}

uint32_t data_location_to_proto(Kernel::core::DataLocation location)
{
    switch (location) {
    case Kernel::core::DataLocation::TEE:
        return CONFINFER_DATA_TEE;
    case Kernel::core::DataLocation::CPU:
    default:
        return CONFINFER_DATA_CPU;
    }
}

uint32_t param_role_to_proto(Kernel::core::ParamRole role)
{
    switch (role) {
    case Kernel::core::ParamRole::WEIGHT:
        return CONFINFER_PARAM_ROLE_WEIGHT;
    case Kernel::core::ParamRole::BIAS:
        return CONFINFER_PARAM_ROLE_BIAS;
    case Kernel::core::ParamRole::RUNNING_MEAN:
        return CONFINFER_PARAM_ROLE_RUNNING_MEAN;
    case Kernel::core::ParamRole::RUNNING_VAR:
        return CONFINFER_PARAM_ROLE_RUNNING_VAR;
    case Kernel::core::ParamRole::CSR_ROWPTR: return CONFINFER_PARAM_ROLE_CSR_ROWPTR;
    case Kernel::core::ParamRole::CSR_COLUMNS: return CONFINFER_PARAM_ROLE_CSR_COLUMNS;
    case Kernel::core::ParamRole::STATE: return CONFINFER_PARAM_ROLE_STATE;
    case Kernel::core::ParamRole::CSR_WEIGHTS: return CONFINFER_PARAM_ROLE_CSR_WEIGHTS;
    case Kernel::core::ParamRole::UNKNOWN:
    default:
        return CONFINFER_PARAM_ROLE_UNKNOWN;
    }
}

uint16_t value_role_to_proto(ModelImageValueRole role)
{
    return static_cast<uint16_t>(role);
}

struct CollectedParams {
    uint32_t state_size = 0;
    std::vector<ModelImageParamDesc> descs;
    std::vector<uint8_t> blob;
    std::vector<ModelImageParameterView> views;
};

struct PartitionImageData {
    ModelPartitionImageHeader header;
    std::vector<ModelImageLayerDesc> layers;
    std::vector<ModelImageValueDesc> values;
    std::vector<ModelImageLayerIO> layer_ios;
    std::vector<ModelImageValueRef> input_refs;
    std::vector<ModelImageValueRef> output_refs;
    std::vector<ModelImageParamRef> param_refs;
    std::vector<ModelImageExecutionUnit> execution_units;
    std::vector<ModelImageValueRef> execution_unit_input_refs;
    std::vector<ModelImageValueRef> execution_unit_output_refs;
    std::vector<ModelImageMemoryRegion> memory_regions;
    std::vector<ModelImageTransform> transforms;
    std::vector<ModelImageCompute> computes;
    std::vector<ModelImageKernelConfig> kernel_configs;
    std::vector<uint8_t> attr_blob;
};

size_t align_up_size(size_t value, size_t alignment)
{
    EXIT_ERROR_CHECK_EQ(true, alignment == 0 ||
                        value > SIZE_MAX - (alignment - 1U),
                        "ModelImage alignment exceeds size limit");
    return (value + alignment - 1U) / alignment * alignment;
}

uint32_t checked_u32_size(size_t value, const char *name)
{
    EXIT_ERROR_CHECK_EQ(true, value > UINT32_MAX,
                        "%s exceeds the ModelImage 32-bit protocol limit", name);
    return static_cast<uint32_t>(value);
}

uint32_t checked_table_size(size_t count, size_t element_size,
                            const char *name)
{
    EXIT_ERROR_CHECK_EQ(true, element_size == 0U ||
                                  count > UINT32_MAX / element_size,
                        "%s byte size exceeds the ModelImage protocol limit", name);
    return static_cast<uint32_t>(count * element_size);
}

uint32_t count_tee_partitions(const std::vector<Kernel::core::ExecPartition>& parts)
{
    size_t count = 0;

    for (const auto& part : parts) {
        if (part.domain() == Kernel::core::ExecutionDomain::ED_CPU_TEE) {
            ++count;
        }
    }

    return checked_u32_size(count, "TEE partition count");
}

void append_param_desc(std::unordered_set<confinfer_param_id_t>& seen,
                       CollectedParams& collected,
                       confinfer_partition_id_t partition_id,
                       const Kernel::core::Layer *layer,
                       Kernel::core::ParamRole role,
                       const Kernel::core::Data_t *param,
                       uint32_t storage_size)
{
    ModelImageParamDesc desc{};
    const UINT param_id = layer ? layer->paramId(role) : INVALID_VALUE_U;
    uint32_t byte_size = 0;

    EXIT_ERROR_CHECK_EQ(nullptr, layer, "Layer is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, param, "Param is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, param->ptr, "Param data.ptr is nullptr");
    EXIT_ERROR_CHECK_EQ(INVALID_VALUE_U, param_id, "Layer param_id is invalid");
    EXIT_ERROR_CHECK_EQ(0U, param_id, "Layer param_id zero is reserved");

    byte_size = checked_table_size(param->shape.size, param->getTypeSize(),
                                   "parameter payload");

    desc.param_id = static_cast<confinfer_param_id_t>(param_id);
    if (seen.find(desc.param_id) != seen.end()) {
        return;
    }

    desc.owner_layer_id = layer->id();
    desc.owner_partition_id = partition_id;
    desc.role = param_role_to_proto(role);
    desc.dtype = data_type_to_proto(param->dtype);
    desc.location = data_location_to_proto(param->location);
    desc.flags = param->flags;
    desc.elem_count = param->shape.size;
    desc.byte_size = byte_size;
    /* storage_size 必须覆盖 transform 后的 packed 参数容量. */
    EXIT_ERROR_CHECK_EQ(true, storage_size < byte_size,
                        "Packed parameter storage is smaller than source");
    desc.storage_size = storage_size;
    desc.ndim = param->shape.ndim;
    desc.layout = CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE;
    EXIT_ERROR_CHECK_EQ(true, desc.ndim > CONFINFER_VALUE_MAX_DIMS,
                        "Param ndim exceeds protocol max dims");
    for (uint32_t i = 0; i < desc.ndim; ++i) {
        desc.dims[i] = param->shape.dims[i];
    }

    if(role == Kernel::core::ParamRole::STATE) {
        const size_t offset=align_up_size(collected.state_size,CONFINFER_MODEL_IMAGE_ALIGNMENT);
        EXIT_ERROR_CHECK_EQ(true,offset>UINT32_MAX || desc.storage_size>UINT32_MAX-offset,"Model state capacity overflow");
        desc.data_offset=static_cast<uint32_t>(offset);
        collected.state_size=desc.data_offset+desc.storage_size;
        collected.descs.push_back(desc);seen.insert(desc.param_id);return;
    }
    const uint8_t *src = static_cast<const uint8_t *>(param->ptr);
    const size_t storage_begin = align_up_size(
        collected.blob.size(), CONFINFER_MODEL_IMAGE_ALIGNMENT);

    EXIT_ERROR_CHECK_EQ(true, storage_begin > UINT32_MAX,
                        "ModelImage parameter offset exceeds protocol limit");
    EXIT_ERROR_CHECK_EQ(true,
                        desc.storage_size > UINT32_MAX - storage_begin,
                        "ModelImage parameter storage exceeds protocol limit");
    desc.data_offset = static_cast<uint32_t>(storage_begin);

    /* 先按预留容量扩展布局 再只写入有效参数字节 预留区保持为零. */
    collected.blob.resize(storage_begin + desc.storage_size, 0);
    std::copy(src, src + byte_size, collected.blob.begin() + storage_begin);
    collected.descs.push_back(desc);
    seen.insert(desc.param_id);
}

bool profile_enables_single_core(ModelImagePlanProfile profile)
{
    return profile == ModelImagePlanProfile::SINGLE_CORE ||
           profile == ModelImagePlanProfile::SINGLE_CORE_FUSED ||
           profile == ModelImagePlanProfile::DYNAMIC_DATA ||
           profile == ModelImagePlanProfile::PARALLEL;
}

bool profile_enables_dynamic_data(ModelImagePlanProfile profile)
{
    return profile == ModelImagePlanProfile::DYNAMIC_DATA ||
           profile == ModelImagePlanProfile::PARALLEL;
}

std::unordered_map<UINT, uint32_t> count_tee_param_uses(
    const std::vector<Kernel::core::ExecPartition>& parts)
{
    const Kernel::core::ParamRole roles[] = {
        Kernel::core::ParamRole::WEIGHT,
        Kernel::core::ParamRole::BIAS,
        Kernel::core::ParamRole::RUNNING_MEAN,
        Kernel::core::ParamRole::RUNNING_VAR,
        Kernel::core::ParamRole::CSR_ROWPTR,
        Kernel::core::ParamRole::CSR_COLUMNS,
        Kernel::core::ParamRole::CSR_WEIGHTS,
        Kernel::core::ParamRole::STATE,
    };
    std::unordered_map<UINT, uint32_t> counts;

    for (const auto& part : parts) {
        if (part.domain() != Kernel::core::ExecutionDomain::ED_CPU_TEE) {
            continue;
        }
        for (Kernel::core::Layer *layer : part.topo()) {
            EXIT_ERROR_CHECK_EQ(nullptr, layer, "TEE partition layer is nullptr");
            for (const Kernel::core::ParamRole role : roles) {
                const UINT param_id = layer->paramId(role);

                if (param_id != INVALID_VALUE_U) {
                    ++counts[param_id];
                }
            }
        }
    }
    return counts;
}

CollectedParams collect_tee_params(const std::vector<Kernel::core::ExecPartition>& parts,
                                    ModelImagePlanProfile profile)
{
    CollectedParams collected;
    std::unordered_set<confinfer_param_id_t> seen;
    const std::unordered_map<UINT, uint32_t> param_use_counts =
        count_tee_param_uses(parts);
    const auto linear_weights = collectInplacePackedLinearWeights(parts);
    const Kernel::core::ParamRole roles[] = {
        Kernel::core::ParamRole::WEIGHT,
        Kernel::core::ParamRole::BIAS,
        Kernel::core::ParamRole::RUNNING_MEAN,
        Kernel::core::ParamRole::RUNNING_VAR,
        Kernel::core::ParamRole::CSR_ROWPTR,
        Kernel::core::ParamRole::CSR_COLUMNS,
        Kernel::core::ParamRole::CSR_WEIGHTS,
        Kernel::core::ParamRole::STATE,
    };

    for (const auto& part : parts) {
        if (part.domain() != Kernel::core::ExecutionDomain::ED_CPU_TEE) {
            continue;
        }

        for (Kernel::core::Layer *layer : part.topo()) {
            EXIT_ERROR_CHECK_EQ(nullptr, layer, "TEE partition layer is nullptr");
            for (Kernel::core::ParamRole role : roles) {
                const Kernel::core::Data_t *param = layer->param(role);
                const UINT param_id = layer->paramId(role);
                if (nullptr == param) {
                    continue;
                }
                EXIT_ERROR_CHECK_EQ(INVALID_VALUE_U, param_id,
                                    "Layer parameter id is invalid");
                const uint32_t source_size =
                    param->shape.size * param->getTypeSize();
                uint32_t storage_size = source_size;

                if (role == Kernel::core::ParamRole::WEIGHT) {
                    ModelImagePackedLinearRequirements linear_requirements;
                    ModelImagePackedConv2dRequirements conv2d_requirements;
                    ModelImagePackedBatchNormRequirements batchnorm_requirements;

                    if (linear_weights.count(param_id) && profile_enables_single_core(profile) &&
                        getPackedLinearRequirements(layer, &linear_requirements) &&
                        source_size == linear_requirements.source_weight_bytes) {
                        storage_size = linear_requirements.packed_weight_bytes;
                    } else if (param_use_counts.at(param_id) == 1U &&
                               profile_enables_single_core(profile) &&
                               getPackedBatchNormRequirements(layer, &batchnorm_requirements) &&
                               source_size == batchnorm_requirements.source_weight_bytes) {
                        storage_size = batchnorm_requirements.packed_weight_bytes;
                    } else if (param_use_counts.at(param_id) == 1U &&
                               profile_enables_dynamic_data(profile) &&
                               getPackedConv2dRequirements(layer, &conv2d_requirements) &&
                               source_size == conv2d_requirements.source_weight_bytes) {
                        storage_size = conv2d_requirements.packed_weight_bytes;
                    }
                }
                append_param_desc(seen, collected,
                                  static_cast<confinfer_partition_id_t>(part.id()),
                                  layer, role, param, storage_size);
            }
        }
    }

    if (profile_enables_single_core(profile)) {
        for (const auto& part : parts) {
            if (part.domain() != Kernel::core::ExecutionDomain::ED_CPU_TEE) continue;
            for (auto* layer : part.topo()) {
                ModelImagePackedLinearRequirements req;
                if (!getPackedLinearRequirements(layer, &req)) continue;
                const uint32_t w = layer->paramId(Kernel::core::ParamRole::WEIGHT);
                const uint32_t bias = layer->paramId(Kernel::core::ParamRole::BIAS);
                const uint32_t b = bias == INVALID_VALUE_U ? CONFINFER_INVALID_PARAM_ID : bias;
                if (linear_weights.count(w)) continue;
                auto found = std::find_if(collected.views.begin(), collected.views.end(),
                    [=](const ModelImageParameterView& v) { return v.weight_id == w && v.bias_id == b; });
                if (found != collected.views.end()) continue;
                const auto offset = checked_u32_size(align_up_size(collected.blob.size(),
                    CONFINFER_MODEL_IMAGE_ALIGNMENT), "packed parameter view offset");
                EXIT_ERROR_CHECK_EQ(true, req.packed_weight_bytes > UINT32_MAX - offset,
                                    "packed parameter view capacity overflow");
                collected.views.push_back({w, b, CONFINFER_PARAMETER_VIEW_FP32_GOI_X8,
                    0, offset, req.packed_weight_bytes, 0, 0});
                collected.blob.resize(size_t(offset) + req.packed_weight_bytes, 0);
            }
        }
    }
    return collected;
}

template<typename T>
void append_attr_blob(ModelImageLayerDesc& desc, const T& attr, std::vector<uint8_t>& blob)
{
    const size_t attr_offset = align_up_size(blob.size(), alignof(T));

    EXIT_ERROR_CHECK_EQ(true, attr_offset > UINT32_MAX,
                        "ModelImage attribute offset exceeds protocol limit");
    blob.resize(attr_offset, 0);
    desc.attr_off = static_cast<uint32_t>(attr_offset);
    desc.attr_size = static_cast<uint32_t>(sizeof(T));
    const uint8_t *src = reinterpret_cast<const uint8_t *>(&attr);
    blob.insert(blob.end(), src, src + sizeof(T));
}

void append_axis_attr(ModelImageLayerDesc& desc, INT dim, std::vector<uint8_t>& blob)
{
    ModelImageAxisAttr attr{};
    attr.dim = dim;
    attr.reserved0 = 0;
    append_attr_blob(desc, attr, blob);
}

void append_flatten_attr(ModelImageLayerDesc& desc,
                         const Kernel::core::Flatten_L *flatten,
                         std::vector<uint8_t>& blob)
{
    ModelImageFlattenAttr attr{};
    attr.start_dim = flatten->startDim();
    attr.end_dim = flatten->endDim();
    append_attr_blob(desc, attr, blob);
}

void append_conv_attr(ModelImageLayerDesc& desc,
                      const Kernel::core::ConvNd_L *conv,
                      std::vector<uint8_t>& blob)
{
    ModelImageConvAttr attr{};
    attr.in_channels = conv->inChannels();
    attr.out_channels = conv->outChannels();
    attr.groups = conv->groups();
    attr.has_bias = conv->biasEnabled();
    attr.spatial_dim = conv->spatialDim();
    for (uint32_t i = 0; i < conv->kernelSize().size() && i < CONFINFER_VALUE_MAX_DIMS; ++i)
        attr.kernel_size[i] = conv->kernelSize()[i];
    for (uint32_t i = 0; i < conv->stride().size() && i < CONFINFER_VALUE_MAX_DIMS; ++i)
        attr.stride[i] = conv->stride()[i];
    attr.padding_count = static_cast<uint32_t>(conv->padding().size());
    for (uint32_t i = 0; i < conv->padding().size() && i < CONFINFER_VALUE_MAX_DIMS * 2; ++i)
        attr.padding[i] = conv->padding()[i];
    for (uint32_t i = 0; i < conv->dilation().size() && i < CONFINFER_VALUE_MAX_DIMS; ++i)
        attr.dilation[i] = conv->dilation()[i];
    append_attr_blob(desc, attr, blob);
}

void append_pool_attr(ModelImageLayerDesc& desc,
                      const Kernel::core::PoolNd_L *pool,
                      std::vector<uint8_t>& blob)
{
    ModelImagePoolAttr attr{};
    attr.spatial_dim = pool->spatialDim();
    for (uint32_t i = 0; i < pool->kernelSize().size() && i < CONFINFER_VALUE_MAX_DIMS; ++i)
        attr.kernel_size[i] = pool->kernelSize()[i];
    for (uint32_t i = 0; i < pool->stride().size() && i < CONFINFER_VALUE_MAX_DIMS; ++i)
        attr.stride[i] = pool->stride()[i];
    attr.padding_count = static_cast<uint32_t>(pool->padding().size());
    for (uint32_t i = 0; i < pool->padding().size() && i < CONFINFER_VALUE_MAX_DIMS * 2; ++i)
        attr.padding[i] = pool->padding()[i];
    for (uint32_t i = 0; i < pool->dilation().size() && i < CONFINFER_VALUE_MAX_DIMS; ++i)
        attr.dilation[i] = pool->dilation()[i];
    attr.return_indices = pool->returnIndices();
    attr.ceil_mode = pool->ceilMode();
    attr.count_include_pad = pool->countIncludePad();
    attr.divisor_override = pool->divisorOverride();
    append_attr_blob(desc, attr, blob);
}

void append_adaptive_pool_attr(ModelImageLayerDesc& desc,
                               const Kernel::core::AdaptivePool2d_L *pool,
                               std::vector<uint8_t>& blob)
{
    ModelImageAdaptivePoolAttr attr{};
    attr.output_ndim = static_cast<uint32_t>(pool->outputSize().size());
    for (uint32_t i = 0; i < pool->outputSize().size() && i < CONFINFER_VALUE_MAX_DIMS; ++i)
        attr.output_size[i] = pool->outputSize()[i];
    attr.return_indices = pool->returnIndices();
    attr.reserved0 = 0;
    append_attr_blob(desc, attr, blob);
}

void append_norm_attr(ModelImageLayerDesc& desc,
                      const Kernel::core::Layer *layer,
                      std::vector<uint8_t>& blob)
{
    ModelImageNormAttr attr{};
    if (auto *ln = dynamic_cast<const Kernel::core::LayerNorm_L *>(layer)) {
        attr.eps = ln->eps();
        attr.affine = ln->elementwiseAffine();
        attr.normalized_ndim = static_cast<uint32_t>(ln->normalizedShape().size());
        for (uint32_t i = 0; i < ln->normalizedShape().size() && i < CONFINFER_VALUE_MAX_DIMS; ++i)
            attr.normalized_shape[i] = ln->normalizedShape()[i];
    } else if (auto *gn = dynamic_cast<const Kernel::core::GroupNorm_L *>(layer)) {
        attr.eps = gn->eps();
        attr.affine = gn->affine();
        attr.num_groups = gn->numGroups();
        attr.num_channels = gn->numChannels();
    }
    append_attr_blob(desc, attr, blob);
}

void append_batchnorm_attr(ModelImageLayerDesc& desc,
                           const Kernel::core::BatchNorm2d_L *bn,
                           std::vector<uint8_t>& blob)
{
    ModelImageBatchNormAttr attr{};
    attr.eps = bn->eps();
    attr.num_features = bn->numFeatures();
    attr.affine = bn->affine();
    attr.track_running_stats = bn->trackRunningStats();
    attr.momentum = 0.0f;
    append_attr_blob(desc, attr, blob);
}

void append_dropout_attr(ModelImageLayerDesc& desc,
                         const Kernel::core::Dropout *dropout,
                         std::vector<uint8_t>& blob)
{
    ModelImageDropoutAttr attr{};
    attr.p = dropout->p();
    attr.reserved0 = 0;
    append_attr_blob(desc, attr, blob);
}

void append_linear_attr(ModelImageLayerDesc& desc,
                        const Kernel::core::Linear_L *linear,
                        std::vector<uint8_t>& blob)
{
    ModelImageLinearAttr attr{};
    attr.in_features = linear->inFeatures();
    attr.out_features = linear->outFeatures();
    attr.has_bias = linear->biasEnabled();
    attr.reserved0 = 0;
    append_attr_blob(desc, attr, blob);
}

void append_add_attr(ModelImageLayerDesc& desc,
                     const Kernel::core::Add_L *add,
                     std::vector<uint8_t>& blob)
{
    ModelImageAddAttr attr{};
    attr.alpha = add->alpha();
    append_attr_blob(desc, attr, blob);
}

void append_bias_add_attr(ModelImageLayerDesc& desc,
                          const Kernel::core::BiasAdd_L *biasadd,
                          std::vector<uint8_t>& blob)
{
    ModelImageBiasAddAttr attr{};
    attr.size = biasadd->size();
    attr.dim = biasadd->dim();
    append_attr_blob(desc, attr, blob);
}

bool goi_rhs(const ModelImagePartitionPlan& plan, confinfer_value_id_t id)
{
    return std::find(plan.goi_rhs_ids.begin(), plan.goi_rhs_ids.end(), id) !=
        plan.goi_rhs_ids.end();
}

void append_layer_attr(Kernel::core::Layer *layer,
                       const ModelImagePartitionPlan& plan,
                       ModelImageLayerDesc& desc,
                       std::vector<uint8_t>& blob)
{
    switch (layer->type()) {
    case Kernel::core::LayerType::SEQUENCE_START:
    case Kernel::core::LayerType::SEQUENCE_COMMIT: {
        const auto* op=dynamic_cast<const Kernel::core::Sequence_L*>(layer);
        EXIT_ERROR_CHECK_EQ(nullptr,op,"Sequence attribute layer");
        append_attr_blob(desc,op->capacity(),blob);break;
    }
    case Kernel::core::LayerType::CONV2D:
        append_conv_attr(desc, dynamic_cast<const Kernel::core::ConvNd_L *>(layer), blob);
        break;
    case Kernel::core::LayerType::MAXPOOL2D:
    case Kernel::core::LayerType::AVGPOOL2D:
        append_pool_attr(desc, dynamic_cast<const Kernel::core::PoolNd_L *>(layer), blob);
        break;
    case Kernel::core::LayerType::ADAPTIVEAVGPOOL2D:
    case Kernel::core::LayerType::ADAPTIVEMAXPOOL2D:
        append_adaptive_pool_attr(desc, dynamic_cast<const Kernel::core::AdaptivePool2d_L *>(layer), blob);
        break;
    case Kernel::core::LayerType::BATCHNORM2D:
        append_batchnorm_attr(desc, dynamic_cast<const Kernel::core::BatchNorm2d_L *>(layer), blob);
        break;
    case Kernel::core::LayerType::LAYERNORM:
    case Kernel::core::LayerType::GROUPNORM:
        append_norm_attr(desc, layer, blob);
        break;
    case Kernel::core::LayerType::DROPOUT:
        append_dropout_attr(desc, dynamic_cast<const Kernel::core::Dropout *>(layer->opSignature()), blob);
        break;
    case Kernel::core::LayerType::FLATTEN:
        append_flatten_attr(desc, dynamic_cast<const Kernel::core::Flatten_L *>(layer), blob);
        break;
    case Kernel::core::LayerType::BIASADD:
        append_bias_add_attr(desc, dynamic_cast<const Kernel::core::BiasAdd_L *>(layer), blob);
        break;
    case Kernel::core::LayerType::LINEAR:
        append_linear_attr(desc, dynamic_cast<const Kernel::core::Linear_L *>(layer), blob);
        break;
    case Kernel::core::LayerType::SOFTMAX:
        append_axis_attr(desc, dynamic_cast<const Kernel::core::Softmax_L *>(layer)->dim(), blob);
        break;
    case Kernel::core::LayerType::SLICE: {
        auto* op = dynamic_cast<Kernel::core::Slice_L*>(layer);
        confinfer_slice_attr_t attr = {};
        std::copy(op->offsets().begin(), op->offsets().end(), attr.offsets);
        std::copy(op->sizes().begin(), op->sizes().end(), attr.sizes);
        EXIT_ERROR_CHECK_EQ(false, confinfer_plan_slice(layer->input(0).data.shape.ndim,
            layer->input(0).data.shape.dims, attr.offsets, attr.sizes, &attr.plan), "Invalid slice plan");
        append_attr_blob(desc, attr, blob);
        break;
    }
    case Kernel::core::LayerType::TRANSPOSE: {
        auto* op = dynamic_cast<Kernel::core::Transpose_L*>(layer);
        confinfer_transpose_attr_t attr = {};
        std::copy(op->permutation().begin(), op->permutation().end(), attr.perm);
        if (goi_rhs(plan, layer->output(0).id)) {
            const auto rank = op->permutation().size();
            std::swap(attr.perm[rank-2], attr.perm[rank-1]);
        }
        EXIT_ERROR_CHECK_EQ(false, confinfer_plan_transpose(layer->input(0).data.shape.ndim,
            layer->input(0).data.shape.dims, attr.perm, &attr.plan), "Invalid transpose plan");
        append_attr_blob(desc, attr, blob);
        break;
    }
    case Kernel::core::LayerType::CONCAT_PARAM: {
        auto* op = dynamic_cast<Kernel::core::ConcatParam_L*>(layer);
        confinfer_concat_param_attr_t attr = {op->dim(), op->parameterFirst() ? 1U : 0U};
        append_attr_blob(desc, attr, blob);
        break;
    }
    case Kernel::core::LayerType::CONCAT:
        append_axis_attr(desc, dynamic_cast<const Kernel::core::Concat_L *>(layer)->dim(), blob);
        break;
    case Kernel::core::LayerType::ADD:
        append_add_attr(desc, dynamic_cast<const Kernel::core::Add_L *>(layer), blob);
        break;
    default:
        desc.attr_off = 0;
        desc.attr_size = 0;
        break;
    }
}

void append_dims(uint32_t *dst, uint32_t ndim, const Kernel::core::DataShape_t& shape)
{
    for (uint32_t i = 0; i < ndim; ++i) {
        dst[i] = shape.dims[i];
    }
}

ModelImageValueRole classify_value(const Kernel::core::ExecPartition& part,
                                   const Kernel::core::Value_t *value)
{
    if (std::find(part.inputs().begin(), part.inputs().end(), value) != part.inputs().end()) {
        return ModelImageValueRole::PARTITION_INPUT;
    }
    if (std::find(part.outputs().begin(), part.outputs().end(), value) != part.outputs().end()) {
        return ModelImageValueRole::PARTITION_OUTPUT;
    }
    return ModelImageValueRole::INTERNAL;
}

std::vector<Kernel::core::Value_t *> collect_partition_values(const Kernel::core::ExecPartition& part)
{
    std::vector<Kernel::core::Value_t *> values;

    values.insert(values.end(), part.inputs().begin(), part.inputs().end());
    values.insert(values.end(), part.outputs().begin(), part.outputs().end());
    values.insert(values.end(), part.internals().begin(), part.internals().end());
    return values;
}

bool plan_elides_value(const ModelImagePartitionPlan& plan,
                       confinfer_value_id_t value_id)
{
    return std::find(plan.elided_value_ids.begin(), plan.elided_value_ids.end(), value_id) !=
        plan.elided_value_ids.end();
}

confinfer_value_id_t plan_alias_source(const ModelImagePartitionPlan& plan,
                                       confinfer_value_id_t value_id)
{
    for (const ModelImageValueAliasPlan& alias : plan.value_aliases) {
        if (alias.value_id == value_id) return alias.source_value_id;
    }
    return 0;
}

bool plan_uses_nhwc_value(const ModelImagePartitionPlan& plan,
                          confinfer_value_id_t value_id)
{
    return std::find(plan.nhwc_value_ids.begin(), plan.nhwc_value_ids.end(), value_id) !=
        plan.nhwc_value_ids.end();
}

void plan_phase_groups(PartitionImageData& part, uint32_t slots)
{
    auto tiles = [](const ModelImageCompute& c) -> uint64_t {
        auto div = [](uint32_t n, uint32_t d) -> uint64_t { return n / d + (n % d != 0U); };
        if (c.type == CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D)
            return uint64_t(c.range[0]) * c.range[1] * div(c.range[2], c.tile[0]) * div(c.range[3], c.tile[1]);
        return div(c.range[0], c.tile[0]);
    };
    auto pointwise = [&](uint32_t a, uint32_t b) {
        const auto& first = part.computes[a]; const auto& second = part.computes[b];
        if (first.type != CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D ||
            second.type != first.type ||
            !std::equal(first.range, first.range + 4, second.range) ||
            !std::equal(first.tile, first.tile + 2, second.tile)) return false;
        const auto& u = part.execution_units[first.execution_unit_id];
        const auto& v = part.execution_units[second.execution_unit_id];
        if (u.layer_count != 1U || v.layer_count != 1U) return false;
        const uint32_t inputs = confinfer_pointwise_edge_inputs(
            part.kernel_configs[u.kernel_config_id].kernel_id,
            part.kernel_configs[v.kernel_config_id].kernel_id, tiles(first), slots);
        const auto& x = part.layer_ios[u.layer_begin]; const auto& y = part.layer_ios[v.layer_begin];
        if (!inputs || x.output_ref_count != 1U || y.input_ref_count != inputs) return false;
        for (uint32_t i = 0; i < inputs; ++i)
            if (part.output_refs[x.output_ref_begin].value_id ==
                part.input_refs[y.input_ref_begin + i].value_id) return true;
        return false;
    };
    for (uint32_t phase = 0; phase < part.computes.size();) {
        auto& head = part.computes[phase];
        head.group_kind = CONFINFER_PHASE_SINGLE; head.group_span = 1U;
        if (slots > 1U && phase + 1U < part.computes.size()) {
            const auto& next = part.computes[phase + 1U];
            const auto& unit = part.execution_units[head.execution_unit_id];
            const uint32_t kernel = part.kernel_configs[unit.kernel_config_id].kernel_id;
            if (head.type == CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D &&
                next.type == CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D &&
                head.execution_unit_id == next.execution_unit_id &&
                (kernel == CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM ||
                 kernel == CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM) &&
                head.range[0] == next.range[3] && head.tile[0] == next.tile[1] &&
                tiles(head) >= slots && tiles(head) + tiles(next) <= UINT32_MAX) {
                head.group_kind = CONFINFER_PHASE_CONV_INDIRECTION; head.group_span = 2U;
            } else if (pointwise(phase, phase + 1U)) {
                const uint32_t limit = tiles(head) == 1U ? CONFINFER_GATE_CHAIN_MAX : UINT32_MAX;
                uint32_t span = 2U;
                while (span < limit && phase + span < part.computes.size() &&
                       pointwise(phase + span - 1U, phase + span)) ++span;
                if (tiles(head) * span <= UINT32_MAX) {
                    head.group_kind = CONFINFER_PHASE_POINTWISE_CHAIN; head.group_span = span;
                }
            }
        }
        for (uint32_t i = 1U; i < head.group_span; ++i) {
            part.computes[phase+i].group_kind = CONFINFER_PHASE_SINGLE;
            part.computes[phase+i].group_span = 0U;
        }
        phase += head.group_span;
    }
}

// XNNPACK dynamic GEMM callbacks may span multiple MR blocks. Plan the
// initial per-slot half range for the shared cursor, or all rows for one slot.
static uint32_t gemm_row_tile(uint32_t rows, uint32_t mr, uint32_t slots)
{
    EXIT_ERROR_CHECK_EQ(true, !rows || !mr || !slots, "Invalid GEMM row domain");
    const uint64_t blocks = (uint64_t(rows) + mr - 1U) / mr;
    const uint64_t chunks = slots == 1U ? 1U : 2ULL * slots;
    const uint64_t tile = std::max<uint64_t>(1U, blocks / chunks) * mr;
    EXIT_ERROR_CHECK_EQ(true, tile > UINT32_MAX, "GEMM row tile overflow");
    return static_cast<uint32_t>(tile);
}

PartitionImageData build_partition_image(
    const Kernel::core::ExecPartition& part,
    const ModelImagePartitionPlan& plan,
    const std::vector<ModelImageParamDesc>& model_params, uint32_t execution_slots)
{
    PartitionImageData out{};
    std::unordered_map<confinfer_value_id_t, size_t> value_index;
    const Kernel::core::ParamRole param_roles[] = {
        Kernel::core::ParamRole::WEIGHT,
        Kernel::core::ParamRole::BIAS,
        Kernel::core::ParamRole::RUNNING_MEAN,
        Kernel::core::ParamRole::RUNNING_VAR,
        Kernel::core::ParamRole::CSR_ROWPTR,
        Kernel::core::ParamRole::CSR_COLUMNS,
        Kernel::core::ParamRole::CSR_WEIGHTS,
        Kernel::core::ParamRole::STATE,
    };
    const std::vector<Kernel::core::Value_t *> values = collect_partition_values(part);
    const auto workspace_region = std::find_if(
        plan.memory_regions.begin(), plan.memory_regions.end(),
        [](const ModelImageMemoryRegionPlan& region) {
            return region.kind == CONFINFER_MODEL_IMAGE_REGION_WORKSPACE &&
                   (region.flags & CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED);
        });

    out.header.magic = CONFINFER_PARTITION_IMAGE_MAGIC;
    out.header.version_major = CONFINFER_MODEL_IMAGE_VERSION_MAJOR;
    out.header.version_minor = CONFINFER_MODEL_IMAGE_VERSION_MINOR;
    out.header.partition_id = static_cast<confinfer_partition_id_t>(part.id());
    out.header.flags = 0;
    out.header.layer_count = checked_u32_size(part.topo().size(), "layer count");
    out.header.value_count = checked_u32_size(values.size(), "value count");
    out.header.input_count = checked_u32_size(part.inputs().size(), "input count");
    out.header.output_count = checked_u32_size(part.outputs().size(), "output count");
    out.header.internal_count = checked_u32_size(
        part.internals().size(), "internal value count");
    out.header.input_ref_count = 0;
    out.header.output_ref_count = 0;
    out.header.param_ref_count = 0;

    EXIT_ERROR_CHECK_EQ(true, plan.units.empty(),
                        "ModelImage partition plan contains no units");
    out.kernel_configs = plan.kernel_configs;

    out.values.reserve(values.size());
    uint32_t runtime_data_offset = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        Kernel::core::Value_t *value = values[i];
        ModelImageValueDesc desc{};

        EXIT_ERROR_CHECK_EQ(nullptr, value, "Partition value is nullptr");
        desc.value_id = static_cast<confinfer_value_id_t>(value->id);
        EXIT_ERROR_CHECK_EQ(0U, desc.value_id, "Value id zero is reserved");
        desc.role = value_role_to_proto(classify_value(part, value));
        desc.kind = static_cast<uint16_t>(value->kind);
        desc.flags = value->data.flags;
        desc.storage = CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA;
        desc.producer_layer_id = value->producer ? static_cast<confinfer_layer_id_t>(value->producer->id())
                                                 : CONFINFER_INVALID_LAYER_ID;
        desc.output_index = value->output_index;
        desc.dtype = data_type_to_proto(value->data.dtype);
        desc.location = data_location_to_proto(value->data.location);
        desc.elem_count = value->data.shape.size;
        desc.byte_size = checked_table_size(value->data.shape.size,
                                            value->data.getTypeSize(),
                                            "value payload");
        if (plan_elides_value(plan, desc.value_id)) {
            EXIT_ERROR_CHECK_NE(static_cast<uint16_t>(ModelImageValueRole::INTERNAL), desc.role,
                                "Only internal values may be elided from runtime data");
            desc.storage = CONFINFER_MODEL_IMAGE_VALUE_STORAGE_ELIDED;
            desc.data_offset = CONFINFER_MODEL_IMAGE_INVALID_DATA_OFFSET;
        } else if (plan_alias_source(plan, desc.value_id) != 0U) {
            desc.data_offset = CONFINFER_MODEL_IMAGE_INVALID_DATA_OFFSET;
        } else {
            runtime_data_offset = checked_u32_size(
                align_up_size(runtime_data_offset,
                              CONFINFER_MODEL_IMAGE_ALIGNMENT),
                "value runtime offset");
            EXIT_ERROR_CHECK_EQ(true,
                                desc.byte_size > UINT32_MAX - runtime_data_offset,
                                "Value runtime layout exceeds protocol limit");
            desc.data_offset = runtime_data_offset;
            runtime_data_offset += desc.byte_size;
        }
        desc.ndim = value->data.shape.ndim;
        desc.layout = plan_uses_nhwc_value(plan, desc.value_id) ?
            CONFINFER_MODEL_IMAGE_LAYOUT_NHWC : CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE;
        append_dims(desc.dims, desc.ndim, value->data.shape);
        if (goi_rhs(plan, desc.value_id))
            std::swap(desc.dims[desc.ndim-2], desc.dims[desc.ndim-1]);
        out.values.push_back(desc);
        EXIT_ERROR_CHECK_EQ(false, value_index.emplace(desc.value_id, i).second,
                            "Partition contains duplicate value ids");
    }
    for (const ModelImageValueAliasPlan& alias : plan.value_aliases) {
        const auto output_it = value_index.find(alias.value_id);
        const auto source_it = value_index.find(alias.source_value_id);
        EXIT_ERROR_CHECK_EQ(value_index.end(), output_it,
                            "Alias output value is missing");
        EXIT_ERROR_CHECK_EQ(value_index.end(), source_it,
                            "Alias source value is missing");
        ModelImageValueDesc& output = out.values[output_it->second];
        const ModelImageValueDesc& source = out.values[source_it->second];
        EXIT_ERROR_CHECK_NE(CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA,
                            source.storage, "Alias source has no runtime storage");
        EXIT_ERROR_CHECK_EQ(true, source.data_offset == CONFINFER_MODEL_IMAGE_INVALID_DATA_OFFSET ||
                            alias.byte_offset > source.byte_size ||
                            output.byte_size > source.byte_size - alias.byte_offset ||
                            alias.byte_offset % CONFINFER_MODEL_IMAGE_ALIGNMENT,
                            "Invalid alias subrange");
        EXIT_ERROR_CHECK_NE(output.dtype, source.dtype,
                            "Alias value dtype mismatch");
        output.data_offset = source.data_offset + alias.byte_offset;
    }
    const auto value_region = std::find_if(
        plan.memory_regions.begin(), plan.memory_regions.end(),
        [](const ModelImageMemoryRegionPlan& region) {
            return region.kind == CONFINFER_MODEL_IMAGE_REGION_VALUE;
        });

    EXIT_ERROR_CHECK_EQ(plan.memory_regions.end(), value_region,
                        "ModelImage plan does not contain value region");
    EXIT_ERROR_CHECK_NE(runtime_data_offset, value_region->size,
                        "ModelImage value region does not match value layout");
    EXIT_ERROR_CHECK_EQ(true, runtime_data_offset > plan.partition_data_size,
                        "ModelImage partition data is smaller than value layout");
    out.header.runtime_data_size = plan.partition_data_size;
    out.memory_regions.reserve(plan.memory_regions.size());
    for (const ModelImageMemoryRegionPlan& region_plan : plan.memory_regions) {
        out.memory_regions.push_back({
            region_plan.region_id,
            region_plan.kind,
            region_plan.storage,
            region_plan.flags,
            region_plan.storage_offset,
            region_plan.size,
            region_plan.alignment,
            region_plan.lifetime,
            region_plan.layout,
            region_plan.layout_kernel_config_id,
        });
    }
    out.transforms = plan.transforms;

    out.layers.reserve(part.topo().size());
    out.layer_ios.reserve(part.topo().size());
    for (size_t topo_index = 0; topo_index < part.topo().size(); ++topo_index) {
        Kernel::core::Layer *layer = part.topo()[topo_index];
        ModelImageLayerDesc layer_desc{};
        ModelImageLayerIO layer_io{};

        EXIT_ERROR_CHECK_EQ(nullptr, layer, "Partition layer is nullptr");
        layer_desc.layer_id = static_cast<confinfer_layer_id_t>(layer->id());
        layer_desc.layer_type = static_cast<uint16_t>(layer->type());
        layer_desc.reserved0 = 0;
        layer_desc.flags = layer->lf();
        layer_desc.workspace_bytes = layer->workspaceSize();
        layer_desc.topo_index = static_cast<uint32_t>(topo_index);
        append_layer_attr(layer, plan, layer_desc, out.attr_blob);
        out.layers.push_back(layer_desc);

        layer_io.layer_id = layer_desc.layer_id;
        layer_io.input_ref_begin = checked_u32_size(
            out.input_refs.size(), "input ref begin");
        layer_io.input_ref_count = layer->inputNum();
        for (UINT i = 0; i < layer->inputNum(); ++i) {
            ModelImageValueRef ref{};
            ref.value_id = static_cast<confinfer_value_id_t>(layer->input(i).id);
            ref.reserved0 = 0;
            out.input_refs.push_back(ref);
        }

        layer_io.output_ref_begin = checked_u32_size(
            out.output_refs.size(), "output ref begin");
        layer_io.output_ref_count = layer->outputNum();
        for (UINT i = 0; i < layer->outputNum(); ++i) {
            ModelImageValueRef ref{};
            ref.value_id = static_cast<confinfer_value_id_t>(layer->output(i).id);
            ref.reserved0 = 0;
            out.output_refs.push_back(ref);
        }

        layer_io.param_ref_begin = checked_u32_size(
            out.param_refs.size(), "parameter ref begin");
        layer_io.param_ref_count = 0;
        for (Kernel::core::ParamRole role : param_roles) {
            const Kernel::core::Data_t *param = layer->param(role);
            const UINT param_id = layer->paramId(role);

            if (nullptr == param || INVALID_VALUE_U == param_id) {
                continue;
            }
            ModelImageParamRef ref{};
            ref.param_id = static_cast<confinfer_param_id_t>(param_id);
            ref.role = param_role_to_proto(role);
            out.param_refs.push_back(ref);
            layer_io.param_ref_count += 1;
        }

        out.layer_ios.push_back(layer_io);

    }
    out.header.input_ref_count = checked_u32_size(
        out.input_refs.size(), "input ref count");
    out.header.output_ref_count = checked_u32_size(
        out.output_refs.size(), "output ref count");
    out.header.param_ref_count = checked_u32_size(
        out.param_refs.size(), "parameter ref count");

    /* execute transform 的源切片由实际 value 表确定.
     * planner 只选择语义 不依赖最终 Image 内的 value 偏移. */
    for (ModelImageTransform& transform : out.transforms) {
        if (transform.phase != CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE ||
            transform.source_region_id != CONFINFER_MODEL_IMAGE_REGION_VALUE)
            continue;
        EXIT_ERROR_CHECK_EQ(true,
                            transform.consumer_execution_unit_id >= plan.units.size(),
                            "Execute transform unit id is invalid");
        const ModelImageUnitPlan& unit_plan =
            plan.units[transform.consumer_execution_unit_id];
        EXIT_ERROR_CHECK_EQ(true,
                            unit_plan.layer_begin >= part.topo().size(),
                            "Execute transform layer id is invalid");
        const uint32_t input_index =
            transform.kind == CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS ? 1U : 0U;
        EXIT_ERROR_CHECK_EQ(true,
                            input_index >= part.topo()[unit_plan.layer_begin]->inputNum(),
                            "Execute transform input index is invalid");
        const Kernel::core::Value_t& input =
            part.topo()[unit_plan.layer_begin]->input(input_index);
        const auto value_it = value_index.find(
            static_cast<confinfer_value_id_t>(input.id));
        EXIT_ERROR_CHECK_EQ(value_index.end(), value_it,
                            "Execute transform input value is missing");
        const ModelImageValueDesc& input_desc = out.values[value_it->second];
        EXIT_ERROR_CHECK_NE(CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA,
                            input_desc.storage,
                            "Execute transform source has no runtime data storage");
        transform.source_offset = input_desc.data_offset;
        transform.source_size = input_desc.byte_size;
    }

    /* Unit 的外部 value 由其覆盖的 layer 范围重新计算。compute range 在
     * 全部 unit descriptor 固定后统一生成。 */
    out.execution_units.reserve(plan.units.size());
    std::unordered_map<const Kernel::core::Layer *, uint32_t> layer_unit;
    for (const ModelImageUnitPlan& unit_plan : plan.units) {
        const uint32_t begin = unit_plan.layer_begin;
        const uint32_t end = begin + unit_plan.layer_count;
        const uint32_t unit_input_ref_begin =
            static_cast<uint32_t>(out.execution_unit_input_refs.size());
        const uint32_t unit_output_ref_begin =
            static_cast<uint32_t>(out.execution_unit_output_refs.size());

        EXIT_ERROR_CHECK_EQ(true, unit_plan.layer_count == 0 || end > part.topo().size(),
                            "ModelImage unit layer range is invalid");
        EXIT_ERROR_CHECK_NE(static_cast<uint32_t>(out.execution_units.size()), unit_plan.unit_id,
                            "ModelImage unit ids must be consecutive");
        for (uint32_t layer_index = begin; layer_index < end; ++layer_index) {
            layer_unit[part.topo()[layer_index]] = unit_plan.unit_id;
        }

        auto contains_layer = [&](const Kernel::core::Layer *candidate) {
            for (uint32_t i = begin; i < end; ++i) {
                if (part.topo()[i] == candidate) {
                    return true;
                }
            }
            return false;
        };
        auto append_unit_ref = [](std::vector<ModelImageValueRef>& refs,
                                  uint32_t slice_begin,
                                  confinfer_value_id_t value_id) {
            for (uint32_t i = slice_begin; i < refs.size(); ++i) {
                if (refs[i].value_id == value_id) {
                    return;
                }
            }
            refs.push_back({ value_id, 0 });
        };

        for (uint32_t layer_index = begin; layer_index < end; ++layer_index) {
            Kernel::core::Layer *layer = part.topo()[layer_index];
            for (UINT i = 0; i < layer->inputNum(); ++i) {
                const Kernel::core::Value_t *value = &layer->input(i);
                if (!value->producer || !contains_layer(value->producer)) {
                    append_unit_ref(out.execution_unit_input_refs,
                                    unit_input_ref_begin,
                                    static_cast<confinfer_value_id_t>(value->id));
                }
            }
            for (UINT i = 0; i < layer->outputNum(); ++i) {
                const Kernel::core::Value_t *value = &layer->output(i);
                bool external = std::find(part.outputs().begin(), part.outputs().end(), value) !=
                                part.outputs().end();

                for (const Kernel::core::Layer *consumer : value->consumers) {
                    if (!contains_layer(consumer)) {
                        external = true;
                        break;
                    }
                }
                if (external) {
                    append_unit_ref(out.execution_unit_output_refs,
                                    unit_output_ref_begin,
                                    static_cast<confinfer_value_id_t>(value->id));
                }
            }
        }

        out.execution_units.push_back({
            unit_plan.unit_id, 0,
            unit_plan.layer_begin, unit_plan.layer_count,
            unit_input_ref_begin,
            static_cast<uint32_t>(out.execution_unit_input_refs.size()) - unit_input_ref_begin,
            unit_output_ref_begin,
            static_cast<uint32_t>(out.execution_unit_output_refs.size()) - unit_output_ref_begin,
            unit_plan.kernel_config_id, unit_plan.fallback_kernel_id,
        });
    }

    auto append_compute = [&](uint32_t type, uint32_t unit_id,
                              uint32_t transform_id,
                              std::array<uint32_t, 4> range,
                              std::array<uint32_t, 2> tile) {
        EXIT_ERROR_CHECK_EQ(true,
                            out.computes.size() >=
                                CONFINFER_MODEL_IMAGE_MAX_COMPUTES,
                            "ModelImage compute count exceeds protocol limit");
        out.computes.push_back({
            static_cast<uint32_t>(out.computes.size()), type, unit_id,
            transform_id, 0, { range[0], range[1], range[2], range[3] },
            { tile[0], tile[1] }, 0,
        });
    };
    auto append_layout = [&](uint32_t unit_id, uint32_t transform_id,
                             const ModelImageValueDesc& input) {
        const uint32_t batch = input.dims[0];
        const uint32_t channels = input.dims[1];
        const uint32_t pixels = input.dims[2] * input.dims[3];
        const uint32_t blocks = confinfer_x32_blocks(channels) * confinfer_x32_blocks(pixels);
        if (execution_slots > 1U && blocks > 1U) {
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_NCHW_TO_NHWC_1D,
                           unit_id, transform_id, {batch * blocks, 0, 0, 0},
                           {1U, CONFINFER_TRANSPOSE_X32_TILE});
        } else {
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_NCHW_TO_NHWC_1D,
                           unit_id, transform_id, {input.elem_count, 0, 0, 0},
                           {input.elem_count / batch, 0});
        }
    };

    for (const ModelImageExecutionUnit& unit : out.execution_units) {
        const ModelImageKernelConfig& config =
            out.kernel_configs.at(unit.kernel_config_id);

        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE) {
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_REFERENCE,
                           unit.unit_id,
                           CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { 1, 0, 0, 0 }, { 1, 0 });
            continue;
        }
        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS || config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16) {
            auto* op=part.topo()[unit.layer_begin];
            const uint32_t rows=op->type()==Kernel::core::LayerType::CACHE_ROWS?op->output(0).data.shape.dims[0]:
                op->type()==Kernel::core::LayerType::ARGMAX?op->input(0).data.shape.dims[0]:1U;
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,unit.unit_id,
                CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,{rows,0,0,0},{config.nc,0});
            continue;
        }
        EXIT_ERROR_CHECK_NE(1U, unit.output_ref_count,
                            "Packed compute must have one output");
        const confinfer_value_id_t output_id =
            out.execution_unit_output_refs[unit.output_ref_begin].value_id;
        const ModelImageValueDesc& output =
            out.values.at(value_index.at(output_id));

        if (config.kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8 ||
            config.kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8) {
            const auto *linear = dynamic_cast<const Kernel::core::Linear_L *>(
                part.topo()[unit.layer_begin]);
            const uint32_t n = linear ? linear->outFeatures() : 0U;
            const uint32_t m = n ? output.elem_count / n : 0U;

            EXIT_ERROR_CHECK_EQ(nullptr, linear,
                                "Packed Linear unit has no Linear layer");
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_LINEAR_2D,
                           unit.unit_id,
                           CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { n, m, 0, 0 },
                           { config.nc ? config.nc : config.nr,
                             gemm_row_tile(m, config.mr, execution_slots) });
            continue;
        }

        if (config.kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8) {
            const confinfer_value_id_t lhs_id =
                out.execution_unit_input_refs[unit.input_ref_begin].value_id;
            const confinfer_value_id_t rhs_id =
                out.execution_unit_input_refs[unit.input_ref_begin + 1U].value_id;
            const ModelImageValueDesc& lhs = out.values.at(value_index.at(lhs_id));
            const ModelImageValueDesc& rhs = out.values.at(value_index.at(rhs_id));
            const uint32_t rank = lhs.ndim;
            const uint32_t m = lhs.dims[rank - 2U];
            const uint32_t k = lhs.dims[rank - 1U];
            const uint32_t n = rhs.dims[rank - (goi_rhs(plan, rhs_id) ? 2U : 1U)];
            const uint32_t batch = lhs.elem_count / m / k;
            const auto transform = std::find_if(
                out.transforms.begin(), out.transforms.end(),
                [&](const ModelImageTransform& candidate) {
                    return candidate.consumer_execution_unit_id == unit.unit_id &&
                        candidate.kind == CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS;
                });
            EXIT_ERROR_CHECK_EQ(out.transforms.end(), transform,
                                "Packed MatMul has no RHS transform");
            const uint32_t cache = plan.units.at(unit.unit_id).cache_source_plus_one;
            const uint32_t blocks = (n + 7U) / 8U;
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_PACK_1D,
                           unit.unit_id, transform->transform_id,
                           { batch * blocks, k, n, cache }, { cache ? blocks : 1U, 0 });
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_3D,
                           unit.unit_id, CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { batch, n, m, 0 },
                           { config.nc ? config.nc : config.nr,
                             gemm_row_tile(m, config.mr, execution_slots) });
            continue;
        }

        if (config.kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8) {
            EXIT_ERROR_CHECK_EQ(true, output.ndim != 4U || output.dims[1] == 0U,
                                "NHWC BatchNorm output shape is invalid");
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                           unit.unit_id,
                           CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { output.dims[0] * output.dims[2] * output.dims[3],
                             output.dims[1], 0, 0 },
                           { config.nc, 0 });
            continue;
        }

        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16 ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8 ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16 ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8 ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8 ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8 ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_RSUM ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_RMAX ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8) {
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                           unit.unit_id,
                           CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { output.elem_count, 0, 0, 0 },
                           { config.nc, 0 });
            continue;
        }

        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA) {
            const auto *softmax = dynamic_cast<const Kernel::core::Softmax_L *>(
                part.topo()[unit.layer_begin]);
            const uint32_t channels = output.dims[output.ndim - 1U];
            EXIT_ERROR_CHECK_EQ(nullptr, softmax,
                                "Packed Softmax unit has no Softmax layer");
            EXIT_ERROR_CHECK_EQ(0U, channels, "Softmax channel count is zero");
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                           unit.unit_id,
                           CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { output.elem_count / channels, channels, 0, 0 },
                           { 1, 0 });
            continue;
        }

        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16 ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16) {
            uint32_t rows = 0U;
            uint32_t features = 0U;
            if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16) {
                const auto *norm = dynamic_cast<const Kernel::core::LayerNorm_L *>(
                    part.topo()[unit.layer_begin]);
                features = 1U;
                for (uint32_t dim : norm->normalizedShape()) features *= dim;
                rows = output.elem_count / features;
            } else {
                const auto *norm = dynamic_cast<const Kernel::core::GroupNorm_L *>(
                    part.topo()[unit.layer_begin]);
                rows = output.dims[0] * norm->numGroups();
                features = output.elem_count / rows;
            }
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                           unit.unit_id,
                           CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { rows, features, 0, 0 }, { 1, 0 });
            continue;
        }

        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY) {
            auto* op = dynamic_cast<Kernel::core::Slice_L*>(part.topo()[unit.layer_begin]);
            confinfer_slice_plan_t slice = {};
            EXIT_ERROR_CHECK_EQ(false, confinfer_plan_slice(op->input(0).data.shape.ndim,
                op->input(0).data.shape.dims, op->offsets().data(), op->sizes().data(), &slice), "Invalid slice compute");
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                           unit.unit_id, CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { slice.task_count, 0, 0, 0 }, { 1, 0 });
            continue;
        }
        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY) {
            confinfer_transpose_attr_t attr = {};
            std::memcpy(&attr, out.attr_blob.data() + out.layers[unit.layer_begin].attr_off,
                        sizeof(attr));
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                           unit.unit_id, CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { attr.plan.task_count, 0, 0, 0 }, { 1, 0 });
            continue;
        }
        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM) {
            auto* op=part.topo()[unit.layer_begin];
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,unit.unit_id,
                CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,{op->output(0).data.shape.dims[0],0,0,0},{config.nc,0});
            continue;
        }
        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16) {
            const auto& shape = part.topo()[unit.layer_begin]->input(0).data.shape;
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D, unit.unit_id,
                CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID, {shape.dims[0]*shape.dims[1],0,0,0}, {config.nc,0});
            continue;
        }
        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8) {
            const auto& shape = part.topo()[unit.layer_begin]->input(0).data.shape;
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D, unit.unit_id,
                CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID, {shape.dims[0]*shape.dims[1],0,0,0}, {config.nc,0});
            continue;
        }
        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS) {
            auto* op=part.topo()[unit.layer_begin];
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                unit.unit_id,CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                {op->input(0).data.shape.size,0,0,0},{config.nc,0});
            continue;
        }
        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY) {
            auto* op = dynamic_cast<Kernel::core::ConcatParam_L*>(part.topo()[unit.layer_begin]);
            const auto plan = op->copyPlan();
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                unit.unit_id, CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                {plan.tasks, 0, 0, 0}, {plan.tile, 0});
            continue;
        }
        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_APPEND_X32) {
            const auto& suffix = part.topo()[unit.layer_begin]->input(1);
            const uint32_t range = config.nc == 1U ? 1U : suffix.data.shape.size;
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                           unit.unit_id, CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { range, 0, 0, 0 }, { config.nc, 0 });
            continue;
        }
        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC) {
            const auto *concat = dynamic_cast<const Kernel::core::Concat_L *>(
                part.topo()[unit.layer_begin]);
            int32_t axis = concat->dim();
            if (axis < 0) axis += static_cast<int32_t>(output.ndim);
            uint32_t outer = 1U;
            for (uint32_t i = 0; i < static_cast<uint32_t>(axis); ++i)
                outer *= output.dims[i];
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                           unit.unit_id, CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { config.nc == CONFINFER_COPY_X32_TILE ? output.elem_count : outer,
                             0, 0, 0 }, { config.nc, 0 });
            continue;
        }

        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW)
            continue;

        if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C ||
            config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C) {
            const confinfer_value_id_t input_id =
                out.execution_unit_input_refs[unit.input_ref_begin].value_id;
            const ModelImageValueDesc& input = out.values.at(value_index.at(input_id));
            const uint32_t output_pixels = output.dims[2] * output.dims[3];
            for (const ModelImageTransform& transform : out.transforms) {
                if (transform.consumer_execution_unit_id != unit.unit_id) continue;
                if (transform.kind == CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC)
                    append_layout(unit.unit_id, transform.transform_id, input);
                else
                    append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D,
                                   unit.unit_id, transform.transform_id,
                                   {output_pixels, 0, 0, 0}, {1U, 0});
            }
            append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                           unit.unit_id, CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                           { output.dims[0] * output_pixels, 0, 0, 0 },
                           { output.dims[3], 0 });
            continue;
        }

        EXIT_ERROR_CHECK_EQ(true,
            config.kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM &&
            config.kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM &&
            config.kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA &&
            config.kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA,
            "Unknown packed compute kernel");
        const auto *conv = dynamic_cast<const Kernel::core::ConvNd_L *>(
            part.topo()[unit.layer_begin]);
        EXIT_ERROR_CHECK_EQ(nullptr, conv, "Packed Conv unit has no Conv layer");
        const confinfer_value_id_t input_id =
            out.execution_unit_input_refs[unit.input_ref_begin].value_id;
        const ModelImageValueDesc& input = out.values.at(value_index.at(input_id));
        const uint32_t batch = output.dims[0];
        const bool depthwise = config.kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA ||
            config.kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA;
        const uint32_t groups = depthwise ? 1U : conv->groups();
        const uint32_t n = depthwise ? conv->outChannels() :
            conv->outChannels() / groups;
        const uint32_t m = output.dims[2] * output.dims[3];
        const uint32_t row_tile = depthwise ? config.mr :
            gemm_row_tile(m, config.mr, execution_slots);

        for (const ModelImageTransform& transform : out.transforms) {
            if (transform.consumer_execution_unit_id != unit.unit_id ||
                transform.phase != CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE) {
                continue;
            }
            if (transform.kind == CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC) {
                append_layout(unit.unit_id, transform.transform_id, input);
            } else if (transform.kind ==
                       CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION) {
                append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D,
                               unit.unit_id, transform.transform_id,
                               { depthwise ? output.dims[2] : m, 0, 0, 0 },
                               { depthwise ? 1U : row_tile, 0 });
            }
        }
        append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D,
                       unit.unit_id,
                       CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                       { batch, groups, n, depthwise ? output.dims[2] : m },
                       { config.nc ? config.nc : config.nr, row_tile });
    }


    // The invocation contract requires one entry even for a view-only partition.
    if (out.computes.empty() && !out.execution_units.empty()) {
        append_compute(CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D,
                       out.execution_units.back().unit_id,
                       CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID,
                       { 1, 0, 0, 0 }, { 1, 0 });
    }
    plan_phase_groups(out, execution_slots);

    /* REE only reserves capacity. TEE independently derives every offset and
     * rejects this region if it cannot hold the requested invocation. */
    {
        constexpr size_t cache_line = 64U;
        constexpr size_t fixed_control_lines = 4U;
        auto control = std::find_if(
            out.memory_regions.begin(), out.memory_regions.end(),
            [](const ModelImageMemoryRegion& region) {
                return region.kind ==
                    CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL;
            });
        size_t control_bytes = fixed_control_lines * cache_line;

        EXIT_ERROR_CHECK_EQ(out.memory_regions.end(), control,
                            "ModelImage plan lacks PARALLEL_CONTROL");
        control_bytes += static_cast<size_t>(CONFINFER_PARALLEL_MAX_WORKERS) *
            cache_line;
        control_bytes = std::max<size_t>(
            control_bytes, CONFINFER_MODEL_IMAGE_PAGE_SIZE);
        control_bytes = align_up_size(
            control_bytes, CONFINFER_MODEL_IMAGE_PAGE_SIZE);
        control->size = checked_u32_size(
            control_bytes, "parallel control capacity");
        EXIT_ERROR_CHECK_EQ(
            true, control->offset > UINT32_MAX - control->size,
            "partition runtime size exceeds protocol limit");
        out.header.runtime_data_size = control->offset + control->size;
    }

    return out;
}

std::vector<uint8_t> serialize_partition_static(PartitionImageData& part)
{
    const uint32_t header_size = static_cast<uint32_t>(sizeof(ModelPartitionImageHeader));
    const uint32_t layer_desc_size = checked_table_size(
        part.layers.size(), sizeof(ModelImageLayerDesc), "layer table");
    const uint32_t value_desc_size = checked_table_size(
        part.values.size(), sizeof(ModelImageValueDesc), "value table");
    const uint32_t layer_io_size = checked_table_size(
        part.layer_ios.size(), sizeof(ModelImageLayerIO), "layer IO table");
    const uint32_t input_ref_size = checked_table_size(
        part.input_refs.size(), sizeof(ModelImageValueRef), "input ref table");
    const uint32_t output_ref_size = checked_table_size(
        part.output_refs.size(), sizeof(ModelImageValueRef), "output ref table");
    const uint32_t param_ref_size = checked_table_size(
        part.param_refs.size(), sizeof(ModelImageParamRef), "parameter ref table");
    const uint32_t execution_unit_size = checked_table_size(
        part.execution_units.size(), sizeof(ModelImageExecutionUnit),
        "execution unit table");
    const uint32_t execution_unit_input_ref_size = checked_table_size(
        part.execution_unit_input_refs.size(), sizeof(ModelImageValueRef),
        "execution unit input-ref table");
    const uint32_t execution_unit_output_ref_size = checked_table_size(
        part.execution_unit_output_refs.size(), sizeof(ModelImageValueRef),
        "execution unit output-ref table");
    const uint32_t memory_region_size = checked_table_size(
        part.memory_regions.size(), sizeof(ModelImageMemoryRegion),
        "memory region table");
    const uint32_t transform_size = checked_table_size(
        part.transforms.size(), sizeof(ModelImageTransform), "transform table");
    const uint32_t compute_size = checked_table_size(
        part.computes.size(), sizeof(ModelImageCompute), "compute table");
    const uint32_t kernel_config_size = checked_table_size(
        part.kernel_configs.size(), sizeof(ModelImageKernelConfig),
        "kernel config table");
    const uint32_t attr_blob_size = checked_u32_size(
        part.attr_blob.size(), "partition attribute blob");
    uint32_t cursor = header_size;
    const auto reserve_aligned_block = [&cursor](uint32_t size) {
        cursor = checked_u32_size(
            align_up_size(cursor, CONFINFER_MODEL_IMAGE_ALIGNMENT),
            "partition table offset");
        EXIT_ERROR_CHECK_EQ(true, size > UINT32_MAX - cursor,
                            "ModelImage partition exceeds protocol limit");
        const uint32_t offset = cursor;

        cursor += size;
        return offset;
    };

    part.header.layer_desc_off = reserve_aligned_block(layer_desc_size);
    part.header.value_desc_off = reserve_aligned_block(value_desc_size);
    part.header.layer_io_off = reserve_aligned_block(layer_io_size);
    part.header.input_ref_off = reserve_aligned_block(input_ref_size);
    part.header.output_ref_off = reserve_aligned_block(output_ref_size);
    part.header.param_ref_off = reserve_aligned_block(param_ref_size);
    part.header.execution_unit_count = checked_u32_size(
        part.execution_units.size(), "execution unit count");
    part.header.execution_unit_off = reserve_aligned_block(execution_unit_size);
    part.header.execution_unit_input_ref_count =
        checked_u32_size(part.execution_unit_input_refs.size(),
                         "execution unit input-ref count");
    part.header.execution_unit_input_ref_off =
        reserve_aligned_block(execution_unit_input_ref_size);
    part.header.execution_unit_output_ref_count =
        checked_u32_size(part.execution_unit_output_refs.size(),
                         "execution unit output-ref count");
    part.header.execution_unit_output_ref_off =
        reserve_aligned_block(execution_unit_output_ref_size);
    part.header.memory_region_count = checked_u32_size(
        part.memory_regions.size(), "memory region count");
    part.header.memory_region_off = reserve_aligned_block(memory_region_size);
    part.header.transform_count = checked_u32_size(
        part.transforms.size(), "transform count");
    part.header.transform_off = reserve_aligned_block(transform_size);
    part.header.compute_count = checked_u32_size(
        part.computes.size(), "compute count");
    part.header.compute_off = reserve_aligned_block(compute_size);
    part.header.kernel_config_count = checked_u32_size(
        part.kernel_configs.size(), "kernel config count");
    part.header.kernel_config_off = reserve_aligned_block(kernel_config_size);
    part.header.attr_blob_off = reserve_aligned_block(
        attr_blob_size);
    part.header.attr_blob_size = attr_blob_size;
    part.header.static_size = checked_u32_size(
        align_up_size(cursor, CONFINFER_MODEL_IMAGE_ALIGNMENT),
        "partition static image");
    std::vector<uint8_t> bytes(part.header.static_size, 0);
    uint8_t *base = bytes.data();

    /* PARTITION_RUNTIME region 的 offset 始终相对独立 runtime slice。 */
    for (const ModelImageMemoryRegion& region : part.memory_regions) {
        if (region.storage == CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME) {
            EXIT_ERROR_CHECK_EQ(true,
                                region.offset > part.header.runtime_data_size ||
                                region.size > part.header.runtime_data_size - region.offset,
                                "ModelImage region exceeds partition runtime slice");
        }
    }

    std::memcpy(base, &part.header, sizeof(part.header));
    if (!part.layers.empty()) {
        std::memcpy(base + part.header.layer_desc_off,
                    part.layers.data(),
                    part.layers.size() * sizeof(ModelImageLayerDesc));
    }
    if (!part.values.empty()) {
        std::memcpy(base + part.header.value_desc_off,
                    part.values.data(),
                    part.values.size() * sizeof(ModelImageValueDesc));
    }
    if (!part.layer_ios.empty()) {
        std::memcpy(base + part.header.layer_io_off,
                    part.layer_ios.data(),
                    part.layer_ios.size() * sizeof(ModelImageLayerIO));
    }
    if (!part.input_refs.empty()) {
        std::memcpy(base + part.header.input_ref_off,
                    part.input_refs.data(),
                    part.input_refs.size() * sizeof(ModelImageValueRef));
    }
    if (!part.output_refs.empty()) {
        std::memcpy(base + part.header.output_ref_off,
                    part.output_refs.data(),
                    part.output_refs.size() * sizeof(ModelImageValueRef));
    }
    if (!part.param_refs.empty()) {
        std::memcpy(base + part.header.param_ref_off,
                    part.param_refs.data(),
                    part.param_refs.size() * sizeof(ModelImageParamRef));
    }
    if (!part.execution_units.empty()) {
        std::memcpy(base + part.header.execution_unit_off,
                    part.execution_units.data(), execution_unit_size);
    }
    if (!part.execution_unit_input_refs.empty()) {
        std::memcpy(base + part.header.execution_unit_input_ref_off,
                    part.execution_unit_input_refs.data(), execution_unit_input_ref_size);
    }
    if (!part.execution_unit_output_refs.empty()) {
        std::memcpy(base + part.header.execution_unit_output_ref_off,
                    part.execution_unit_output_refs.data(), execution_unit_output_ref_size);
    }
    if (!part.memory_regions.empty()) {
        std::memcpy(base + part.header.memory_region_off,
                    part.memory_regions.data(), memory_region_size);
    }
    if (!part.transforms.empty()) {
        std::memcpy(base + part.header.transform_off,
                    part.transforms.data(), transform_size);
    }
    if (!part.computes.empty()) {
        std::memcpy(base + part.header.compute_off,
                    part.computes.data(), compute_size);
    }
    if (!part.kernel_configs.empty()) {
        std::memcpy(base + part.header.kernel_config_off,
                    part.kernel_configs.data(), kernel_config_size);
    }
    if (!part.attr_blob.empty()) {
        std::memcpy(base + part.header.attr_blob_off,
                    part.attr_blob.data(),
                    part.attr_blob.size());
    }
    return bytes;
}

} // namespace

ModelImage ModelImageBuilder::build(
    confinfer_model_id_t model_id,
    const std::vector<Kernel::core::ExecPartition>& parts,
    ModelImagePlanProfile profile,
    uint64_t reserved_phys_base,
    uint64_t reserved_phys_size,
    uint32_t execution_slot_count) const
{
    const ModelImageExecMode exec_mode =
        profile == ModelImagePlanProfile::PARALLEL ?
            ModelImageExecMode::TEE_PARALLEL :
            ModelImageExecMode::TEE_SINGLE;
    if (execution_slot_count == 0U) {
        execution_slot_count =
            profile == ModelImagePlanProfile::PARALLEL ? 2U : 1U;
    }

    return build(model_id, parts, profile, exec_mode,
                 reserved_phys_base, reserved_phys_size, execution_slot_count);
}

ModelImage ModelImageBuilder::build(confinfer_model_id_t model_id,
                                    const std::vector<Kernel::core::ExecPartition>& parts,
                                    ModelImagePlanProfile profile,
                                    ModelImageExecMode exec_mode,
                                    uint64_t reserved_phys_base,
                                    uint64_t reserved_phys_size,
                                    uint32_t execution_slot_count) const
{
    const bool parallel_profile = profile == ModelImagePlanProfile::PARALLEL;
    const bool parallel_mode =
        exec_mode == ModelImageExecMode::TEE_PARALLEL ||
        exec_mode == ModelImageExecMode::TEE_PARALLEL_TRUSTSPAN;
    if (execution_slot_count == 0U) {
        execution_slot_count = parallel_profile ? 2U : 1U;
    }
    const uint32_t partition_count = count_tee_partitions(parts);
    const CollectedParams params = collect_tee_params(parts, profile);
    const uint32_t param_data_size = checked_u32_size(
        params.blob.size(), "model parameter data");
    const ModelImagePlan plan = _planner.makePlan(
        parts, profile, params.descs, param_data_size, execution_slot_count, params.views);
    std::vector<ModelImageParameterBinding> bindings;
    std::vector<PartitionImageData> partition_images;
    std::vector<std::vector<uint8_t>> serialized_partition_statics;
    const uint32_t partition_table_size = checked_table_size(
        partition_count, sizeof(ModelImagePartitionEntry), "partition table");
    const uint32_t param_desc_size = checked_table_size(
        params.descs.size(), sizeof(ModelImageParamDesc),
        "global parameter descriptor table");
    const uint32_t header_size = static_cast<uint32_t>(sizeof(ModelImageHeader));
    std::vector<uint8_t> bytes;
    ModelImageHeader header{};
    ModelImage image;
    uint32_t static_cursor = 0;
    const uint32_t state_span = checked_u32_size(align_up_size(params.state_size,CONFINFER_MODEL_IMAGE_PAGE_SIZE),"model state span");
    uint32_t runtime_cursor = state_span;
    uint32_t partition_index = 0;

    EXIT_ERROR_CHECK_EQ(false, parallel_profile == parallel_mode,
                        "ModelImage profile and execution mode are incompatible");

    partition_images.reserve(partition_count);
    serialized_partition_statics.reserve(partition_count);
    for (const auto& part : parts) {
        if (part.domain() != Kernel::core::ExecutionDomain::ED_CPU_TEE) {
            continue;
        }
        const ModelImagePartitionPlan* partition_plan = plan.findPartition(
            static_cast<confinfer_partition_id_t>(part.id()));

        EXIT_ERROR_CHECK_EQ(nullptr, partition_plan,
                            "ModelImage plan does not contain TEE partition");
        for (const auto& unit : partition_plan->units) {
            const auto kid = partition_plan->kernel_configs[unit.kernel_config_id].kernel_id;
            if (kid != CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8 &&
                kid != CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8) continue;
            const auto* layer = part.topo()[unit.layer_begin];
            const uint32_t bias = layer->paramId(Kernel::core::ParamRole::BIAS);
            const uint32_t bias_id = bias == INVALID_VALUE_U ? CONFINFER_INVALID_PARAM_ID : bias;
            for (size_t v = 0; v < params.views.size(); ++v) {
                if (params.views[v].weight_id == layer->paramId(Kernel::core::ParamRole::WEIGHT) &&
                    params.views[v].bias_id == bias_id)
                    bindings.push_back({uint32_t(part.id()), unit.unit_id, uint32_t(v), 0});
            }
        }
        partition_images.push_back(build_partition_image(
            part, *partition_plan, params.descs, execution_slot_count));
        serialized_partition_statics.push_back(
            serialize_partition_static(partition_images.back()));
    }

    header.magic = CONFINFER_MODEL_IMAGE_MAGIC;
    header.version_major = CONFINFER_MODEL_IMAGE_VERSION_MAJOR;
    header.version_minor = CONFINFER_MODEL_IMAGE_VERSION_MINOR;
    header.header_size = header_size;
    header.model_id = model_id;
    header.exec_mode = static_cast<uint32_t>(exec_mode);
    header.plan_profile = static_cast<uint32_t>(plan.profile());
    header.execution_slot_count = plan.executionSlotCount();
    header.flags = 0;
    header.partition_count = partition_count;
    header.partition_table_off = checked_u32_size(
        align_up_size(header_size, CONFINFER_MODEL_IMAGE_ALIGNMENT),
        "partition table offset");
    header.partition_table_size = partition_table_size;
    header.param_desc_count = checked_u32_size(
        params.descs.size(), "global parameter descriptor count");
    header.param_desc_off = checked_u32_size(
        align_up_size(static_cast<size_t>(header.partition_table_off) +
                          partition_table_size,
                      CONFINFER_MODEL_IMAGE_ALIGNMENT),
        "parameter descriptor offset");
    EXIT_ERROR_CHECK_EQ(true, params.views.size() > CONFINFER_MODEL_IMAGE_MAX_COMPUTES ||
                        bindings.size() > CONFINFER_MODEL_IMAGE_MAX_COMPUTES, "Too many parameter views or bindings");
    header.parameter_view_count = checked_u32_size(params.views.size(), "view count");
    header.parameter_binding_count = checked_u32_size(bindings.size(), "binding count");
    header.parameter_view_off = checked_u32_size(align_up_size(
        size_t(header.param_desc_off) + param_desc_size, CONFINFER_MODEL_IMAGE_ALIGNMENT), "view table offset");
    header.parameter_binding_off = checked_u32_size(align_up_size(
        size_t(header.parameter_view_off) + checked_table_size(params.views.size(), sizeof(ModelImageParameterView), "views"),
        CONFINFER_MODEL_IMAGE_ALIGNMENT), "binding table offset");
    const uint32_t tables_end = checked_u32_size(size_t(header.parameter_binding_off) +
        checked_table_size(bindings.size(), sizeof(ModelImageParameterBinding), "bindings"), "table end");
    header.param_data_size = param_data_size;
    header.reserved_phys_base = reserved_phys_base;
    header.reserved_phys_size = reserved_phys_size;
    static_cursor = checked_u32_size(
        align_up_size(tables_end,
                      CONFINFER_MODEL_IMAGE_ALIGNMENT),
        "partition static start");
    for (const std::vector<uint8_t>& partition_static : serialized_partition_statics) {
        static_cursor = checked_u32_size(
            align_up_size(static_cursor, CONFINFER_MODEL_IMAGE_ALIGNMENT),
            "partition static offset");
        EXIT_ERROR_CHECK_EQ(true, partition_static.size() > UINT32_MAX - static_cursor,
                            "ModelImage static span exceeds protocol limit");
        static_cursor += checked_u32_size(partition_static.size(),
                                          "partition static image");
    }
    header.param_data_off = checked_u32_size(
        align_up_size(static_cursor, CONFINFER_MODEL_IMAGE_ALIGNMENT),
        "parameter data offset");
    EXIT_ERROR_CHECK_EQ(true, header.param_data_size > UINT32_MAX - header.param_data_off,
                        "ModelImage parameter span exceeds protocol limit");
    static_cursor = header.param_data_off + header.param_data_size;
    header.static_span_size = checked_u32_size(
        align_up_size(static_cursor, CONFINFER_MODEL_IMAGE_PAGE_SIZE),
        "static span");
    header.runtime_span_offset = header.static_span_size;

    for (const PartitionImageData& partition_image : partition_images) {
        runtime_cursor = checked_u32_size(
            align_up_size(runtime_cursor, CONFINFER_MODEL_IMAGE_PAGE_SIZE),
            "partition runtime offset");
        EXIT_ERROR_CHECK_EQ(true,
                            partition_image.header.runtime_data_size > UINT32_MAX - runtime_cursor,
                            "ModelImage runtime span exceeds protocol limit");
        runtime_cursor += partition_image.header.runtime_data_size;
    }
    header.runtime_span_size = checked_u32_size(
        std::max<size_t>(
            CONFINFER_MODEL_IMAGE_PAGE_SIZE,
            align_up_size(runtime_cursor, CONFINFER_MODEL_IMAGE_PAGE_SIZE)),
        "runtime span");
    EXIT_ERROR_CHECK_EQ(true,
                        header.runtime_span_size > UINT32_MAX - header.runtime_span_offset,
                        "ModelImage total size exceeds protocol limit");
    header.total_size = header.runtime_span_offset + header.runtime_span_size;

    bytes.resize(header.total_size, 0);
    std::memcpy(bytes.data(), &header, sizeof(header));

    if (partition_count > 0) {
        auto *entries = reinterpret_cast<ModelImagePartitionEntry *>(bytes.data() + header.partition_table_off);
        static_cursor = checked_u32_size(
            align_up_size(tables_end,
                          CONFINFER_MODEL_IMAGE_ALIGNMENT),
            "partition static start");
        runtime_cursor = state_span;
        for (size_t i = 0; i < partition_images.size(); ++i) {
            const PartitionImageData& partition_image = partition_images[i];
            const std::vector<uint8_t>& partition_static = serialized_partition_statics[i];
            ModelImagePartitionEntry entry{};

            static_cursor = checked_u32_size(
                align_up_size(static_cursor, CONFINFER_MODEL_IMAGE_ALIGNMENT),
                "partition static offset");
            runtime_cursor = checked_u32_size(
                align_up_size(runtime_cursor, CONFINFER_MODEL_IMAGE_PAGE_SIZE),
                "partition runtime offset");
            entry.partition_id = partition_image.header.partition_id;
            entry.flags = partition_image.header.flags;
            entry.static_off = static_cursor;
            entry.static_size = checked_u32_size(
                partition_static.size(), "partition static image");
            entry.runtime_off = header.runtime_span_offset + runtime_cursor;
            entry.runtime_size = partition_image.header.runtime_data_size;
            entry.layer_count = partition_image.header.layer_count;
            entry.input_count = partition_image.header.input_count;
            entry.output_count = partition_image.header.output_count;
            entry.internal_count = partition_image.header.internal_count;
            entries[partition_index++] = entry;
            std::memcpy(bytes.data() + static_cursor,
                        partition_static.data(),
                        partition_static.size());
            static_cursor += entry.static_size;
            runtime_cursor += entry.runtime_size;
        }
    }

    if (!params.views.empty()) std::memcpy(bytes.data() + header.parameter_view_off,
        params.views.data(), params.views.size() * sizeof(ModelImageParameterView));
    if (!bindings.empty()) std::memcpy(bytes.data() + header.parameter_binding_off,
        bindings.data(), bindings.size() * sizeof(ModelImageParameterBinding));
    if (!params.descs.empty()) {
        std::memcpy(bytes.data() + header.param_desc_off,
                    params.descs.data(),
                    params.descs.size() * sizeof(ModelImageParamDesc));
    }
    if (!params.blob.empty()) {
        std::memcpy(bytes.data() + header.param_data_off,
                    params.blob.data(),
                    params.blob.size());
    }

    image.reset(std::move(bytes));
    return image;
}

} // namespace image
} // namespace Kernel
