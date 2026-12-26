#include <confinfer_csr.h>
#include <confinfer_concat_param.h>
#include <confinfer_transpose.h>
#include <confinfer_slice.h>
#include <image/ModelImagePlan.h>
#include <image/ModelImageKernelRequirements.h>

#include <core/ops/convolution.h>
#include <core/ops/activation.h>
#include <core/ops/arithmetic.h>
#include <core/ops/linear.h>
#include <core/ops/normalization.h>
#include <core/ops/pool.h>
#include <core/ops/reshape.h>

#include <algorithm>
#include <unordered_map>

namespace Kernel {
namespace image {

namespace {

void validate_plan_profile(ModelImagePlanProfile profile)
{
    if (profile == ModelImagePlanProfile::REFERENCE ||
        profile == ModelImagePlanProfile::SINGLE_CORE ||
        profile == ModelImagePlanProfile::SINGLE_CORE_FUSED ||
        profile == ModelImagePlanProfile::DYNAMIC_DATA ||
        profile == ModelImagePlanProfile::PARALLEL) {
        return;
    }

    EXIT_ERROR_CHECK_EQ(true, profile != ModelImagePlanProfile::DYNAMIC_DATA &&
                                   profile != ModelImagePlanProfile::PARALLEL,
                        "ModelImage plan profile is invalid");
    EXIT_ERROR("ModelImage plan profile has no complete runtime implementation");
}

bool profile_enables_fusion(ModelImagePlanProfile profile)
{
    return profile == ModelImagePlanProfile::SINGLE_CORE_FUSED ||
           profile == ModelImagePlanProfile::DYNAMIC_DATA ||
           profile == ModelImagePlanProfile::PARALLEL;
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

uint32_t ensure_kernel_config(std::vector<ModelImageKernelConfig>& configs,
                              uint32_t kernel_id,
                              uint32_t mr,
                              uint32_t nr,
                              uint32_t nc);

uint64_t divide_round_up(uint64_t value, uint64_t divisor)
{
    EXIT_ERROR_CHECK_EQ(0U, divisor, "GEMM tile divisor is zero");
    return value / divisor + (value % divisor != 0U);
}

/*
 * 与 XNNPACK microkernel-utils.c::gemm_fits_in_cache() 使用相同的
 * cache-line 计数。m_stride 是相邻 M 行的输入跨度，n_stride 是相邻
 * N 通道的 packed weight 跨度，cn_stride 是输出相邻 N 通道的跨度。
 */
bool gemm_tile_fits_in_cache(uint64_t mr, uint64_t nc,
                             uint64_t m_stride, uint64_t n_stride,
                             uint64_t cn_stride, uint64_t cache_size,
                             uint64_t cache_line_size)
{
    if (cache_size == 0U || cache_line_size == 0U ||
        (mr != 0U && m_stride > UINT64_MAX / mr) ||
        (nc != 0U && n_stride > UINT64_MAX / nc) ||
        (nc != 0U && cn_stride > UINT64_MAX / nc)) {
        return false;
    }

    const uint64_t lines_mr =
        divide_round_up(mr * m_stride, cache_line_size);
    const uint64_t lines_nc =
        divide_round_up(nc * n_stride, cache_line_size);
    const uint64_t output_lines_per_row =
        divide_round_up(nc * cn_stride, cache_line_size);
    if (lines_mr > UINT64_MAX - lines_nc ||
        (mr != 0U && output_lines_per_row > UINT64_MAX / mr)) {
        return false;
    }
    const uint64_t input_and_weight_lines = lines_mr + lines_nc;
    const uint64_t output_lines = mr * output_lines_per_row;
    if (input_and_weight_lines > UINT64_MAX - output_lines) {
        return false;
    }
    return input_and_weight_lines + output_lines <=
           cache_size / cache_line_size;
}

/*
 * 固定 FVP profile 的版本与 XNNPACK xnn_gemm_best_tile_size() 同构。
 * 完整 kernel/packing/dispatcher 来源记录在 docs/XNNPACK_PATH_PROVENANCE.md：
 * 先求 cache 能容纳的最大 NR 倍数，再用二分搜索选择满足 tile 数的最大 NC。
 * 单 slot 至少一块，多 slot 每个至少五块。FVP profile 当前只声明可确认的
 * 32 KiB、64-byte cache-line L1D；最小 tile 放不下时与“未知 L2”分支
 * 一样停止 cache 限制，而不是臆造 L2 容量。
 */
uint32_t choose_gemm_nc(uint64_t num_groups, uint32_t m, uint32_t n,
                        uint64_t m_stride, uint64_t n_stride,
                        uint64_t cn_stride, uint32_t mr, uint32_t nr,
                        uint32_t worker_count)
{
    constexpr uint64_t minimum_tiles_per_worker = 5U;
    constexpr uint64_t l1d_bytes = 32U * 1024U;
    constexpr uint64_t l1d_cache_line_bytes = 64U;

    EXIT_ERROR_CHECK_EQ(true, num_groups == 0U || m == 0U || n == 0U ||
                                  mr == 0U || nr == 0U,
                        "GEMM tile domain is empty");
    const uint64_t effective_mr = std::min<uint64_t>(mr, m);
    const uint64_t effective_nr = std::min<uint64_t>(nr, n);
    const uint64_t minimum_tiles = worker_count > 1U ?
        minimum_tiles_per_worker * worker_count : 1U;
    const uint64_t m_tiles = divide_round_up(m, effective_mr);
    uint64_t cache_size = l1d_bytes;
    uint64_t cache_line_size = l1d_cache_line_bytes;

    if (!gemm_tile_fits_in_cache(effective_mr, effective_nr,
                                 m_stride, n_stride, cn_stride,
                                 cache_size, cache_line_size)) {
        cache_size = 0U;
        cache_line_size = 0U;
    }

    uint64_t max_j = divide_round_up(n, effective_nr) + 1U;
    if (effective_mr < m && cache_size != 0U &&
        !gemm_tile_fits_in_cache(effective_mr, max_j * effective_nr,
                                 m_stride, n_stride, cn_stride,
                                 cache_size, cache_line_size)) {
        uint64_t left = 1U;
        uint64_t right = max_j;

        while (right - left > 1U) {
            const uint64_t middle = (left + right) / 2U;

            if (gemm_tile_fits_in_cache(effective_mr, middle * effective_nr,
                                        m_stride, n_stride, cn_stride,
                                        cache_size, cache_line_size)) {
                left = middle;
            } else {
                right = middle;
            }
        }
        max_j = right;
    }

    uint64_t left = 1U;
    uint64_t right = max_j;
    while (right - left > 1U) {
        const uint64_t middle = (left + right) / 2U;
        const uint64_t n_tiles = divide_round_up(n, middle * effective_nr);
        const uint64_t total_tiles =
            n_tiles * m_tiles * num_groups;

        if (total_tiles < minimum_tiles) {
            right = middle;
        } else {
            left = middle;
        }
    }
    const uint64_t estimated_n_tiles = divide_round_up(
        n, left * effective_nr);
    const uint64_t estimated_j = divide_round_up(
        n, estimated_n_tiles * effective_nr);
    return static_cast<uint32_t>(std::min<uint64_t>(
        n, estimated_j * effective_nr));
}

/* XNNPACK reshape_vmulcaddc partitions the flattened NHW row domain and keeps
 * the c8/2x microkernel responsible for the complete channel row. Keep about
 * five row tiles per active slot and round the tile to the two-row kernel. */
uint32_t choose_vmulcaddc_row_tile(uint32_t rows, uint32_t worker_count)
{
    constexpr uint32_t row_tile = 2U;
    constexpr uint32_t target_tiles_per_worker = 5U;
    const uint64_t target_tiles =
        static_cast<uint64_t>(std::max(worker_count, 1U)) * target_tiles_per_worker;
    uint64_t tile = divide_round_up(rows, target_tiles);
    tile = std::max<uint64_t>(tile, 1U);
    tile = divide_round_up(tile, row_tile) * row_tile;
    return static_cast<uint32_t>(std::min<uint64_t>(rows, tile));
}

uint32_t kernel_isa_flags(uint32_t kernel_id)
{
    switch (kernel_id) {
    case CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8:
    case CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8:
    case CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM:
    case CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM:
    case CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA:
    case CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA:
    case CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON:
    case CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON:
    case CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON:
    case CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA:
    case CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8:
    case CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_RSUM:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_RMAX:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C:
    case CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE:
    case CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE:
        return CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA;
    case CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM:
        return CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA;
    case CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE:
    default:
        return CONFINFER_MODEL_IMAGE_KERNEL_ISA_NONE;
    }
}

bool supports_packed_linear(Kernel::core::Layer *layer,
                            const std::vector<ModelImageParamDesc>& param_descs,
                            ModelImagePackedLinearRequirements *requirements,
                            const ModelImageParamDesc** weight_desc);

bool supports_packed_conv2d(Kernel::core::Layer *layer,
                            const std::vector<ModelImageParamDesc>& param_descs,
                            ModelImagePackedConv2dRequirements *requirements,
                            const ModelImageParamDesc** weight_desc);

bool supports_packed_batchnorm(Kernel::core::Layer *layer,
                               const std::vector<ModelImageParamDesc>& param_descs,
                               ModelImagePackedBatchNormRequirements *requirements,
                               const ModelImageParamDesc** weight_desc);

using ParamUseCounts = std::unordered_map<confinfer_param_id_t, uint32_t>;

ParamUseCounts count_tee_param_uses(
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
    };
    ParamUseCounts counts;

    for (const auto& part : parts) {
        if (part.domain() != Kernel::core::ExecutionDomain::ED_CPU_TEE) {
            continue;
        }
        for (const Kernel::core::Layer *layer : part.topo()) {
            EXIT_ERROR_CHECK_EQ(nullptr, layer, "TEE partition layer is nullptr");
            for (const Kernel::core::ParamRole role : roles) {
                const UINT param_id = layer->paramId(role);

                if (param_id != INVALID_VALUE_U) {
                    ++counts[static_cast<confinfer_param_id_t>(param_id)];
                }
            }
        }
    }
    return counts;
}

bool is_linear_relu_pair(const Kernel::core::ExecPartition& part,
                         size_t index)
{
    const std::vector<Kernel::core::Layer *>& topo = part.topo();

    if (index + 1 >= topo.size() || !topo[index] || !topo[index + 1]) {
        return false;
    }
    if (topo[index]->type() != Kernel::core::LayerType::LINEAR ||
        topo[index + 1]->type() != Kernel::core::LayerType::RELU ||
        topo[index]->outputNum() != 1 || topo[index + 1]->inputNum() != 1 ||
        topo[index + 1]->outputNum() != 1) {
        return false;
    }

    const Kernel::core::Value_t *linear_output = &topo[index]->output(0);
    const Kernel::core::Value_t *relu_input = &topo[index + 1]->input(0);
    return linear_output == relu_input &&
           linear_output->consumers.size() == 1 &&
           linear_output->consumers[0] == topo[index + 1] &&
           std::find(part.outputs().begin(), part.outputs().end(), linear_output) ==
               part.outputs().end();
}

bool is_conv_relu_pair(const Kernel::core::ExecPartition& part,
                       size_t index)
{
    const std::vector<Kernel::core::Layer *>& topo = part.topo();
    if (index + 1 >= topo.size() || !topo[index] || !topo[index + 1]) return false;
    if (topo[index]->type() != Kernel::core::LayerType::CONV2D ||
        topo[index + 1]->type() != Kernel::core::LayerType::RELU ||
        topo[index]->outputNum() != 1 || topo[index + 1]->inputNum() != 1 ||
        topo[index + 1]->outputNum() != 1) return false;

    const Kernel::core::Value_t *conv_output = &topo[index]->output(0);
    return conv_output == &topo[index + 1]->input(0) &&
           conv_output->consumers.size() == 1 &&
           conv_output->consumers[0] == topo[index + 1] &&
           std::find(part.outputs().begin(), part.outputs().end(), conv_output) ==
               part.outputs().end();
}

uint32_t ensure_kernel_config(std::vector<ModelImageKernelConfig>& configs,
                              uint32_t kernel_id,
                              uint32_t mr,
                              uint32_t nr,
                              uint32_t nc)
{
    for (uint32_t i = 0; i < configs.size(); ++i) {
        if (configs[i].kernel_id == kernel_id &&
            configs[i].mr == mr && configs[i].nr == nr &&
            configs[i].nc == nc) {
            return i;
        }
    }
    configs.push_back({ kernel_id, 0, kernel_isa_flags(kernel_id), mr, nr, 0, nc, 0 });
    return static_cast<uint32_t>(configs.size() - 1);
}

const ModelImageParamDesc* find_param_desc(const std::vector<ModelImageParamDesc>& descs,
                                           confinfer_param_id_t param_id)
{
    for (const ModelImageParamDesc& desc : descs) {
        if (desc.param_id == param_id) {
            return &desc;
        }
    }
    return nullptr;
}

bool supports_packed_linear(Kernel::core::Layer* layer,
                            const std::vector<ModelImageParamDesc>& param_descs,
                            ModelImagePackedLinearRequirements *requirements,
                            const ModelImageParamDesc** weight_desc)
{
    const ModelImageParamDesc* desc = nullptr;
    const ModelImageParamDesc* bias_desc = nullptr;
    const UINT weight_id = layer ? layer->paramId(Kernel::core::ParamRole::WEIGHT) : INVALID_VALUE_U;
    const UINT bias_id = layer ? layer->paramId(Kernel::core::ParamRole::BIAS) : INVALID_VALUE_U;

    if (weight_desc) {
        *weight_desc = nullptr;
    }
    if (!requirements || !getPackedLinearRequirements(layer, requirements) ||
        weight_id == INVALID_VALUE_U) {
        return false;
    }
    desc = find_param_desc(param_descs, static_cast<confinfer_param_id_t>(weight_id));
    if (!desc || desc->byte_size != requirements->source_weight_bytes ||
        (desc->storage_size != requirements->packed_weight_bytes &&
         desc->storage_size != desc->byte_size) ||
        desc->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE) {
        return false;
    }
    if (dynamic_cast<const Kernel::core::Linear_L*>(layer)->biasEnabled()) {
        bias_desc = find_param_desc(param_descs, static_cast<confinfer_param_id_t>(bias_id));
        if (bias_id == INVALID_VALUE_U || !bias_desc ||
            bias_desc->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE) {
            return false;
        }
    }

    if (weight_desc) {
        *weight_desc = desc;
    }
    return true;
}

bool supports_packed_conv2d(Kernel::core::Layer *layer,
                            const std::vector<ModelImageParamDesc>& param_descs,
                            ModelImagePackedConv2dRequirements *requirements,
                            const ModelImageParamDesc **weight_desc)
{
    const ModelImageParamDesc *desc = nullptr;
    const ModelImageParamDesc *bias_desc = nullptr;
    const UINT weight_id = layer ? layer->paramId(Kernel::core::ParamRole::WEIGHT) :
                                  INVALID_VALUE_U;
    const UINT bias_id = layer ? layer->paramId(Kernel::core::ParamRole::BIAS) :
                                INVALID_VALUE_U;

    if (weight_desc) {
        *weight_desc = nullptr;
    }
    if (!requirements || !getPackedConv2dRequirements(layer, requirements) ||
        weight_id == INVALID_VALUE_U) {
        return false;
    }
    desc = find_param_desc(param_descs, static_cast<confinfer_param_id_t>(weight_id));
    if (!desc || desc->byte_size != requirements->source_weight_bytes ||
        desc->storage_size != requirements->packed_weight_bytes ||
        desc->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE) {
        return false;
    }
    if (dynamic_cast<const Kernel::core::ConvNd_L *>(layer)->biasEnabled()) {
        bias_desc = find_param_desc(param_descs, static_cast<confinfer_param_id_t>(bias_id));
        if (bias_id == INVALID_VALUE_U || !bias_desc ||
            bias_desc->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE) {
            return false;
        }
    }

    if (weight_desc) {
        *weight_desc = desc;
    }
    return true;
}

bool supports_packed_batchnorm(
    Kernel::core::Layer *layer,
    const std::vector<ModelImageParamDesc>& param_descs,
    ModelImagePackedBatchNormRequirements *requirements,
    const ModelImageParamDesc** weight_desc)
{
    const UINT weight_id = layer ? layer->paramId(Kernel::core::ParamRole::WEIGHT) :
                                  INVALID_VALUE_U;
    const ModelImageParamDesc *desc = nullptr;
    if (weight_desc) *weight_desc = nullptr;
    if (!requirements || !getPackedBatchNormRequirements(layer, requirements) ||
        weight_id == INVALID_VALUE_U) return false;
    desc = find_param_desc(param_descs, static_cast<confinfer_param_id_t>(weight_id));
    if (!desc || desc->byte_size != requirements->source_weight_bytes ||
        desc->storage_size != requirements->packed_weight_bytes ||
        desc->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE) return false;
    if (weight_desc) *weight_desc = desc;
    return true;
}

bool value_storage_is_elided(const ModelImagePartitionPlan& plan,
                             confinfer_value_id_t value_id)
{
    return std::find(plan.elided_value_ids.begin(), plan.elided_value_ids.end(), value_id) !=
        plan.elided_value_ids.end();
}

confinfer_value_id_t value_alias_source(const ModelImagePartitionPlan& plan,
                                        confinfer_value_id_t value_id)
{
    for (const ModelImageValueAliasPlan& alias : plan.value_aliases) {
        if (alias.value_id == value_id) return alias.source_value_id;
    }
    return 0;
}

bool value_uses_nhwc_layout(const ModelImagePartitionPlan& plan,
                            confinfer_value_id_t value_id)
{
    return std::find(plan.nhwc_value_ids.begin(), plan.nhwc_value_ids.end(), value_id) !=
        plan.nhwc_value_ids.end();
}

const ModelImageUnitPlan* find_unit_for_layer(const Kernel::core::ExecPartition& part,
                                              const ModelImagePartitionPlan& plan,
                                              const Kernel::core::Layer* layer)
{
    for (const ModelImageUnitPlan& unit : plan.units) {
        if (unit.layer_count >= 1U && unit.layer_begin < part.topo().size() &&
            part.topo()[unit.layer_begin] == layer) {
            return &unit;
        }
    }
    return nullptr;
}

static bool internal_value(const Kernel::core::ExecPartition& part,
                           const Kernel::core::Value_t& value)
{
    return std::find(part.internals().begin(), part.internals().end(), &value) !=
           part.internals().end();
}

// XNNPACK optimize_common_subgraphs_gemm_rhs_transpose.
static void plan_rhs_transposes(const Kernel::core::ExecPartition& part,
                                ModelImagePartitionPlan& plan)
{
    for (auto& transform : plan.transforms) {
        if (transform.kind != CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS) continue;
        const auto& consumer = plan.units.at(transform.consumer_execution_unit_id);
        auto* matmul = part.topo()[consumer.layer_begin];
        const auto& rhs = matmul->input(1);
        auto* op = dynamic_cast<Kernel::core::Transpose_L*>(rhs.producer);
        if (!op || rhs.consumers.size() != 1 || rhs.consumers[0] != matmul ||
            !internal_value(part, rhs) || &matmul->input(0) == &rhs) continue;
        const auto* producer = find_unit_for_layer(part, plan, op);
        if (!producer || producer->layer_count != 1U) continue;
        auto perm = op->permutation();
        const auto& shape = op->input(0).data.shape;
        const uint32_t rank = shape.ndim;
        if (rank < 2U || perm.size() != rank || perm[rank-2] != rank-1 ||
            shape.dims[rank-1] % 4U) continue;
        std::swap(perm[rank-2], perm[rank-1]);
        confinfer_transpose_plan_t effective = {};
        if (!confinfer_plan_transpose(rank, shape.dims, perm.data(), &effective) ||
            effective.path == CONFINFER_TRANSPOSE_X32) continue;
        auto& unit = plan.units[producer->unit_id];
        const auto id = effective.path == CONFINFER_TRANSPOSE_COPY ?
            CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY :
            CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS;
        unit.kernel_config_id = ensure_kernel_config(plan.kernel_configs, id, 1, 1, 1);
        transform.flags = CONFINFER_MATMUL_RHS_GOI;
        plan.goi_rhs_ids.push_back(rhs.id);
    }
}

// Allocate each growing contiguous prefix inside its final destination.
static void plan_concat_prefixes(const Kernel::core::ExecPartition& part,
                                 ModelImagePartitionPlan& plan, uint32_t slots)
{
    using Kernel::core::LayerType;
    for (auto it = plan.units.rbegin(); it != plan.units.rend(); ++it) {
        if (plan.kernel_configs[it->kernel_config_id].kernel_id !=
            CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC) continue;
        auto* op = dynamic_cast<Kernel::core::Concat_L*>(part.topo()[it->layer_begin]);
        if (!op || op->inputNum() != 2U) continue;
        auto& prefix = op->input(0);
        const auto& suffix = op->input(1);
        if (!prefix.producer || prefix.producer->type() != LayerType::CONCAT ||
            !internal_value(part, prefix) || !suffix.producer ||
            (suffix.producer->type() != LayerType::CONV2D &&
             suffix.producer->type() != LayerType::MUL)) continue;
        const auto& shape = op->output(0).data.shape;
        int32_t axis = op->dim();
        if (axis < 0) axis += static_cast<int32_t>(shape.ndim);
        if (axis < 0 || static_cast<uint32_t>(axis) >= shape.ndim ||
            !std::all_of(shape.dims, shape.dims + axis, [](UINT d) { return d == 1U; }))
            continue;
        // Other consumers may read the shorter prefix but cannot extend it.
        if (!std::all_of(prefix.consumers.begin(), prefix.consumers.end(),
                         [op](const auto* l) { return l == op || l->type() == LayerType::BATCHNORM2D; }))
            continue;
        plan.value_aliases.push_back({prefix.id, op->output(0).id, 0});
        const bool split = slots > 1 && suffix.data.shape.size > CONFINFER_COPY_X32_TILE;
        it->kernel_config_id = ensure_kernel_config(plan.kernel_configs,
            CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_APPEND_X32, 1, 1,
            split ? CONFINFER_COPY_X32_TILE : 1U);
    }
}

// llama.cpp get_k/get_v: prefer a cache view for a private, single-use RHS.
static void plan_cache_reads(const Kernel::core::ExecPartition& part,
                             ModelImagePartitionPlan& plan, uint32_t slots,
                             uint32_t& packed_bytes)
{
    using Kernel::core::LayerType;
    for (auto& transform : plan.transforms) {
        if (transform.kind != CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS) continue;
        auto& consumer = plan.units.at(transform.consumer_execution_unit_id);
        auto* matmul = part.topo()[consumer.layer_begin];
        const auto* edge = &matmul->input(1);
        if (edge->consumers.size() != 1 || edge->consumers.front() != matmul ||
            !internal_value(part, *edge) || &matmul->input(0) == edge) continue;
        if (transform.flags == CONFINFER_MATMUL_RHS_GOI) {
            auto* transpose = edge->producer;
            const auto* view = find_unit_for_layer(part, plan, transpose);
            if (!view || transpose->type() != LayerType::TRANSPOSE ||
                plan.kernel_configs[view->kernel_config_id].kernel_id !=
                    CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW) continue;
            edge = &transpose->input(0);
            if (edge->consumers.size() != 1 || edge->consumers.front() != transpose ||
                !internal_value(part, *edge)) continue;
        }
        if (!edge->producer || edge->producer->type() != LayerType::CACHE_ROWS ||
            edge->data.shape.ndim != 3 || edge->data.shape.dims[0] < slots) continue;
        const auto state = edge->producer->paramId(Kernel::core::ParamRole::STATE);
        if (std::any_of(part.topo().begin(), part.topo().end(), [&](const auto* layer) {
                return layer != edge->producer && layer->type() == LayerType::CACHE_ROWS &&
                    layer->paramId(Kernel::core::ParamRole::STATE) == state;
            })) continue;
        const auto* cache = find_unit_for_layer(part, plan, edge->producer);
        if (cache && cache->unit_id < consumer.unit_id && cache->layer_count == 1 &&
            plan.kernel_configs[cache->kernel_config_id].kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS) {
            const uint64_t bytes = transform.byte_size +
                confinfer_matmul_prefix_bytes(edge->data.shape.dims[0]);
            if (bytes > UINT32_MAX) continue;
            transform.byte_size = static_cast<uint32_t>(bytes);
            packed_bytes = std::max(packed_bytes, transform.byte_size);
            consumer.cache_source_plus_one = cache->unit_id + 1U;
        }
    }
}

static void plan_native_views(const Kernel::core::ExecPartition& part,
                              ModelImagePartitionPlan& plan)
{
    for (auto& unit : plan.units) {
        const uint32_t kernel = plan.kernel_configs[unit.kernel_config_id].kernel_id;
        if (kernel != CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW &&
            kernel != CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY &&
            kernel != CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY) continue;
        auto* op = part.topo()[unit.layer_begin];
        uint32_t offset = 0;
        if (kernel != CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW) {
            if (!internal_value(part, op->output(0))) continue;
            if (kernel == CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY) {
                auto* slice = dynamic_cast<Kernel::core::Slice_L*>(op);
                const auto& shape = op->input(0).data.shape;
                confinfer_slice_plan_t p = {};
                if (!slice || !confinfer_plan_slice(shape.ndim, shape.dims,
                        slice->offsets().data(), slice->sizes().data(), &p) ||
                    p.task_count != 1U || p.input_offset % CONFINFER_MODEL_IMAGE_ALIGNMENT)
                    continue;
                offset = p.input_offset;
            }
            unit.kernel_config_id = ensure_kernel_config(plan.kernel_configs,
                CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW, 1, 1, 1);
        }
        plan.value_aliases.push_back({op->output(0).id, op->input(0).id, offset});
    }
}

bool unit_uses_packed_conv2d(const ModelImagePartitionPlan& plan,
                             const ModelImageUnitPlan* unit)
{
    return unit && unit->kernel_config_id < plan.kernel_configs.size() &&
        (plan.kernel_configs[unit->kernel_config_id].kernel_id ==
             CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM ||
         plan.kernel_configs[unit->kernel_config_id].kernel_id ==
             CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM ||
         plan.kernel_configs[unit->kernel_config_id].kernel_id ==
             CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA ||
         plan.kernel_configs[unit->kernel_config_id].kernel_id ==
             CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA);
}

bool unit_uses_nhwc_pool2d(const ModelImagePartitionPlan& plan,
                           const ModelImageUnitPlan* unit)
{
    if (!unit || unit->kernel_config_id >= plan.kernel_configs.size()) {
        return false;
    }
    const uint32_t kernel_id = plan.kernel_configs[unit->kernel_config_id].kernel_id;
    return kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE ||
           kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE ||
           kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C ||
           kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C;
}

bool unit_is_nhwc_passthrough(const Kernel::core::ExecPartition& part,
                              const ModelImagePartitionPlan& plan,
                              const ModelImageUnitPlan* unit)
{
    if (!unit || unit->layer_count != 1U || unit->layer_begin >= part.topo().size() ||
        unit->kernel_config_id >= plan.kernel_configs.size()) {
        return false;
    }
    const uint32_t kernel_id = plan.kernel_configs[unit->kernel_config_id].kernel_id;
    return kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON ||
           kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON ||
           kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8;
}

void append_complete_nhwc_chain(const Kernel::core::ExecPartition& part,
                                ModelImagePartitionPlan& plan,
                                Kernel::core::Value_t* first_value)
{
    std::vector<confinfer_value_id_t> candidate_ids;
    Kernel::core::Value_t* value = first_value;

    while (value && value->producer && value->consumers.size() == 1U &&
           std::find(part.internals().begin(), part.internals().end(), value) !=
               part.internals().end() &&
           std::find(part.outputs().begin(), part.outputs().end(), value) ==
               part.outputs().end() &&
           value->data.shape.ndim == 4U &&
           value->data.dtype == Kernel::core::DataType::FP32) {
        Kernel::core::Layer* consumer = value->consumers.front();
        const ModelImageUnitPlan* consumer_unit =
            find_unit_for_layer(part, plan, consumer);
        candidate_ids.push_back(static_cast<confinfer_value_id_t>(value->id));

        if (unit_uses_packed_conv2d(plan, consumer_unit) ||
            unit_uses_nhwc_pool2d(plan, consumer_unit)) {
            for (confinfer_value_id_t value_id : candidate_ids) {
                if (!value_uses_nhwc_layout(plan, value_id)) {
                    plan.nhwc_value_ids.push_back(value_id);
                }
            }
            return;
        }
        if (!unit_is_nhwc_passthrough(part, plan, consumer_unit) ||
            consumer->inputNum() != 1U || consumer->outputNum() != 1U ||
            consumer->output(0).data.shape.ndim != 4U ||
            consumer->output(0).data.dtype != Kernel::core::DataType::FP32 ||
            consumer->input(0).data.shape.size != consumer->output(0).data.shape.size) {
            return;
        }
        value = &consumer->output(0);
    }
}

uint32_t partition_workspace_size(const Kernel::core::ExecPartition& part)
{
    uint32_t size = 0;

    for (const Kernel::core::Layer *layer : part.topo()) {
        EXIT_ERROR_CHECK_EQ(nullptr, layer, "Partition layer is nullptr");
        /* TA reference Conv 不使用 core 中历史遗留的完整 im2col workspace.
         * 动态 Conv 路径的三个具名 region 由下面的 planner 单独精确规划. */
        if (layer->type() == Kernel::core::LayerType::CONV2D) {
            continue;
        }
        size = std::max(size, layer->workspaceSize());
    }
    return size;
}

uint64_t align_up(uint64_t value, uint32_t alignment)
{
    if (alignment <= 1) {
        return value;
    }
    return (value + alignment - 1U) / alignment * alignment;
}

uint32_t partition_value_data_size(const Kernel::core::ExecPartition& part,
                                   const ModelImagePartitionPlan& plan)
{
    uint64_t size = 0;
    const std::vector<Kernel::core::Value_t *> value_groups[] = {
        part.inputs(), part.outputs(), part.internals(),
    };

    for (const auto& values : value_groups) {
        for (const Kernel::core::Value_t *value : values) {
            EXIT_ERROR_CHECK_EQ(nullptr, value, "Partition value is nullptr");
            const confinfer_value_id_t value_id =
                static_cast<confinfer_value_id_t>(value->id);
            if (value_storage_is_elided(plan, value_id) ||
                value_alias_source(plan, value_id) != 0U) {
                continue;
            }
            size = align_up(size, CONFINFER_MODEL_IMAGE_ALIGNMENT);
            size += value->data.shape.size * value->data.getTypeSize();
        }
    }
    EXIT_ERROR_CHECK_EQ(true, size > UINT32_MAX,
                        "Partition value data size exceeds Image limit");
    return static_cast<uint32_t>(size);
}

} // namespace

const ModelImagePartitionPlan* ModelImagePlan::findPartition(
    confinfer_partition_id_t partition_id) const
{
    for (const auto& partition : _partitions) {
        if (partition.partition_id == partition_id) {
            return &partition;
        }
    }
    return nullptr;
}

ModelImagePlan ModelImagePlanner::makePlan(
    const std::vector<Kernel::core::ExecPartition>& parts,
    ModelImagePlanProfile profile,
    const std::vector<ModelImageParamDesc>& param_descs,
    uint32_t model_param_data_size,
    uint32_t execution_slot_count,
    const std::vector<ModelImageParameterView>& views) const
{
    ModelImagePlan plan;

    validate_plan_profile(profile);
    EXIT_ERROR_CHECK_EQ(true, execution_slot_count == 0U ||
                                  execution_slot_count > CONFINFER_PARALLEL_MAX_WORKERS,
                        "invalid execution slot count");
    EXIT_ERROR_CHECK_EQ(true,
                        profile != ModelImagePlanProfile::PARALLEL &&
                            execution_slot_count != 1U,
                        "non-parallel image requires one execution slot");
    plan._profile = profile;
    plan._execution_slot_count = execution_slot_count;
    const ParamUseCounts param_use_counts = count_tee_param_uses(parts);
    const auto linear_weights = collectInplacePackedLinearWeights(parts);
    for (const auto& part : parts) {
        ModelImagePartitionPlan partition_plan;
        uint32_t conv_nhwc_input_size = 0;
        uint32_t conv_indirection_size = 0;
        uint32_t conv_zero_size = 0;
        uint32_t conv_nhwc_input_offset = 0;
        uint32_t conv_indirection_offset = 0;
        uint32_t conv_zero_offset = 0;
        uint32_t matmul_packed_rhs_size = 0;
        uint32_t matmul_packed_rhs_offset = 0;
        uint32_t parallel_control_offset = 0;

        if (part.domain() != Kernel::core::ExecutionDomain::ED_CPU_TEE) {
            continue;
        }

        partition_plan.partition_id = static_cast<confinfer_partition_id_t>(part.id());
        partition_plan.kernel_configs.push_back({
            CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE, 0, 0, 0, 0, 0, 0, 0,
        });
        partition_plan.units.reserve(part.topo().size());
        for (size_t topo_index = 0; topo_index < part.topo().size();) {
            ModelImageUnitPlan unit_plan{
                static_cast<uint32_t>(partition_plan.units.size()),
                static_cast<uint32_t>(topo_index),
                1,
                0,
                CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE,
            };
            const bool fusion_candidate = profile_enables_fusion(profile) &&
                                          is_linear_relu_pair(part, topo_index);
            const bool conv_relu_candidate = profile_enables_fusion(profile) &&
                                             is_conv_relu_pair(part, topo_index);
            const bool single_core = profile_enables_single_core(profile);
            const bool dynamic_data = profile_enables_dynamic_data(profile);
            const ModelImageParamDesc *weight_desc = nullptr;
            ModelImagePackedLinearRequirements linear_requirements;
            ModelImagePackedConv2dRequirements conv2d_requirements;
            ModelImagePackedBatchNormRequirements batchnorm_requirements;

            if (dynamic_data &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::MATMUL &&
                part.topo()[topo_index]->inputNum() == 2U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(1).data.dtype == Kernel::core::DataType::FP32) {
                const auto& lhs = part.topo()[topo_index]->input(0).data.shape;
                const auto& rhs = part.topo()[topo_index]->input(1).data.shape;
                const uint32_t rank = lhs.ndim;
                if (rank >= 2U && rank == rhs.ndim) {
                    const uint32_t m = lhs.dims[rank - 2U];
                    const uint32_t k = lhs.dims[rank - 1U];
                    const uint32_t n = rhs.dims[rank - 1U];
                    const uint32_t batch = m && k ? lhs.size / m / k : 0U;
                    const uint64_t packed_bytes = (uint64_t)batch *
                        ((n + 7U) / 8U) * (k + 1U) * 8U * sizeof(float);
                    if (m && k && n && rhs.dims[rank - 2U] == k &&
                        packed_bytes <= UINT32_MAX) {
                        unit_plan.kernel_config_id = ensure_kernel_config(
                            partition_plan.kernel_configs,
                            CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8,
                            4, 8,
                            choose_gemm_nc(batch, m, n,
                                (uint64_t)k * sizeof(float),
                                (uint64_t)(k + 1U) * sizeof(float),
                                sizeof(float), 4, 8, execution_slot_count));
                        matmul_packed_rhs_size = std::max(
                            matmul_packed_rhs_size,
                            static_cast<uint32_t>(packed_bytes));
                        partition_plan.transforms.push_back({
                            static_cast<uint32_t>(partition_plan.transforms.size()),
                            CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS,
                            CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE, 0,
                            CONFINFER_MODEL_IMAGE_REGION_VALUE,
                            CONFINFER_MODEL_IMAGE_REGION_MATMUL_PACKED_RHS,
                            unit_plan.kernel_config_id, unit_plan.unit_id,
                            0, 0, static_cast<uint32_t>(packed_bytes),
                            static_cast<uint32_t>((uint64_t)batch * k * n * sizeof(float)),
                        });
                    }
                }
            }

            if (unit_plan.kernel_config_id == 0U && single_core && supports_packed_linear(
                    part.topo()[topo_index], param_descs, &linear_requirements,
                    &weight_desc)) {
                const auto* selected_layer = part.topo()[topo_index];
                const uint32_t bias = selected_layer->paramId(Kernel::core::ParamRole::BIAS);
                const uint32_t bias_id = bias == INVALID_VALUE_U ? CONFINFER_INVALID_PARAM_ID : bias;
                const bool separate_view = std::any_of(views.begin(), views.end(),
                    [&](const ModelImageParameterView& v) {
                        return v.weight_id == weight_desc->param_id &&
                               v.bias_id == bias_id;
                    });
                if (linear_weights.count(weight_desc->param_id) || separate_view) {
                    const auto *linear = dynamic_cast<const Kernel::core::Linear_L *>(
                        part.topo()[topo_index]);
                    const uint32_t output_rows =
                        part.topo()[topo_index]->output(0).data.shape.size /
                        linear->outFeatures();

                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8,
                        4, 8,
                        choose_gemm_nc(
                            1U, output_rows, linear->outFeatures(),
                            static_cast<uint64_t>(linear->inFeatures()) * sizeof(float),
                            (static_cast<uint64_t>(linear->inFeatures()) + 1U) *
                                sizeof(float),
                            sizeof(float), 4, 8, execution_slot_count));
                    if (fusion_candidate) {
                        unit_plan.layer_count = 2;
                        unit_plan.kernel_config_id = ensure_kernel_config(
                            partition_plan.kernel_configs,
                            CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8,
                            4, 8,
                            choose_gemm_nc(
                                1U, output_rows, linear->outFeatures(),
                                static_cast<uint64_t>(linear->inFeatures()) * sizeof(float),
                                (static_cast<uint64_t>(linear->inFeatures()) + 1U) *
                                    sizeof(float),
                                sizeof(float), 4, 8, execution_slot_count));
                        /*
                         * 该 Value 只连接 Linear 和 ReLU. 融合 kernel 会把
                         * ReLU 直接作用在寄存器累加器上 因而无需物理切片.
                         */
                        partition_plan.elided_value_ids.push_back(
                            static_cast<confinfer_value_id_t>(
                                part.topo()[topo_index]->output(0).id));
                    }
                    if (!separate_view) partition_plan.transforms.push_back({
                        static_cast<uint32_t>(partition_plan.transforms.size()),
                        CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER,
                        CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE,
                        0,
                        CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER,
                        CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER,
                        unit_plan.kernel_config_id,
                        unit_plan.unit_id,
                        weight_desc->data_offset,
                        weight_desc->data_offset,
                        linear_requirements.packed_weight_bytes,
                        linear_requirements.source_weight_bytes,
                    });
                }
            }
            if (dynamic_data && supports_packed_conv2d(
                    part.topo()[topo_index], param_descs, &conv2d_requirements,
                    &weight_desc)) {
                const auto param_use = param_use_counts.find(weight_desc->param_id);

                if (param_use != param_use_counts.end() && param_use->second == 1U) {
                    const auto *conv = dynamic_cast<const Kernel::core::ConvNd_L *>(
                        part.topo()[topo_index]);
                    const Kernel::core::Value_t& output =
                        part.topo()[topo_index]->output(0);
                    const uint32_t output_pixels =
                        output.data.shape.dims[2] * output.data.shape.dims[3];
                    const uint32_t kernel_elements =
                        conv->kernelSize()[0] * conv->kernelSize()[1];

                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        conv2d_requirements.depthwise_9p8c ?
                            (conv_relu_candidate ?
                                CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA :
                                CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA) :
                            (conv_relu_candidate ?
                                CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM :
                                CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM),
                        4, 8,
                        choose_gemm_nc(
                            static_cast<uint64_t>(output.data.shape.dims[0]) *
                                (conv2d_requirements.depthwise_9p8c ? 1U :
                                 conv->groups()),
                            output_pixels,
                            conv2d_requirements.depthwise_9p8c ? conv->outChannels() :
                                conv->outChannels() / conv->groups(),
                            static_cast<uint64_t>(kernel_elements) * sizeof(void *) +
                                static_cast<uint64_t>(
                                    part.topo()[topo_index]->input(0).data.shape.dims[3]) *
                                    conv->inChannels() * sizeof(float),
                            (static_cast<uint64_t>(kernel_elements) *
                                 conv->inChannels() / conv->groups() + 1U) *
                                sizeof(float),
                            sizeof(float), 4, 8, execution_slot_count));
                    if (conv_relu_candidate) {
                        unit_plan.layer_count = 2U;
                        partition_plan.elided_value_ids.push_back(
                            static_cast<confinfer_value_id_t>(output.id));
                    }
                    partition_plan.transforms.push_back({
                        static_cast<uint32_t>(partition_plan.transforms.size()),
                        CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER,
                        CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE,
                        0,
                        CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER,
                        CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER,
                        unit_plan.kernel_config_id,
                        unit_plan.unit_id,
                        weight_desc->data_offset,
                        weight_desc->data_offset,
                        conv2d_requirements.packed_weight_bytes,
                        conv2d_requirements.source_weight_bytes,
                    });
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::RELU &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                unit_plan.kernel_config_id = ensure_kernel_config(
                    partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON,
                    1, 4, 4096);
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::SIGMOID &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                unit_plan.kernel_config_id = ensure_kernel_config(
                    partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16,
                    1, 16, 4096);
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::SLICE) {
                unit_plan.kernel_config_id = ensure_kernel_config(partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY, 1, 1, 1);
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::TRANSPOSE) {
                auto* op = dynamic_cast<Kernel::core::Transpose_L*>(part.topo()[topo_index]);
                confinfer_transpose_plan_t transpose = {};
                EXIT_ERROR_CHECK_EQ(false, confinfer_plan_transpose(op->input(0).data.shape.ndim,
                    op->input(0).data.shape.dims, op->permutation().data(), &transpose), "Invalid transpose selection");
                const uint32_t kernel = transpose.path == CONFINFER_TRANSPOSE_X32 ?
                    CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON :
                    transpose.path == CONFINFER_TRANSPOSE_COPY ?
                    CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY : CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS;
                unit_plan.kernel_config_id = ensure_kernel_config(partition_plan.kernel_configs, kernel, 1, 1, 1);
            }
            if (single_core && part.topo()[topo_index]->type()==Kernel::core::LayerType::CSR_AGGREGATE) {
                const uint32_t rows=part.topo()[topo_index]->output(0).data.shape.dims[0];
                unit_plan.kernel_config_id=ensure_kernel_config(partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM,1,1,(rows+5U*execution_slot_count-1U)/(5U*execution_slot_count));
            }
            if (single_core) {
                auto* op=part.topo()[topo_index]; const auto type=op->type();
                if(type==Kernel::core::LayerType::SEQUENCE_START || type==Kernel::core::LayerType::SEQUENCE_COMMIT ||
                   type==Kernel::core::LayerType::CACHE_ROWS || type==Kernel::core::LayerType::ARGMAX) {
                    const uint32_t rows=type==Kernel::core::LayerType::CACHE_ROWS?op->output(0).data.shape.dims[0]:
                        type==Kernel::core::LayerType::ARGMAX?op->input(0).data.shape.dims[0]:1U;
                    const bool argmax=type==Kernel::core::LayerType::ARGMAX;
                    unit_plan.kernel_config_id=ensure_kernel_config(partition_plan.kernel_configs,
                        argmax?CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16:CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS,
                        1,argmax?16:1,(rows+execution_slot_count-1U)/execution_slot_count);
                }
            }
            if (single_core && part.topo()[topo_index]->type() == Kernel::core::LayerType::CAUSAL_MASK) {
                const auto& shape = part.topo()[topo_index]->input(0).data.shape;
                const uint32_t rows = shape.dims[0] * shape.dims[1];
                unit_plan.kernel_config_id = ensure_kernel_config(partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16, 1, 16,
                    (rows + execution_slot_count - 1U) / execution_slot_count);
            }
            if (single_core && part.topo()[topo_index]->type() == Kernel::core::LayerType::ROTARY) {
                const auto& shape = part.topo()[topo_index]->input(0).data.shape;
                const uint32_t rows = shape.dims[0] * shape.dims[1];
                unit_plan.kernel_config_id = ensure_kernel_config(partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8, 1, 8,
                    (rows + execution_slot_count - 1U) / execution_slot_count);
            }
            if (single_core && part.topo()[topo_index]->type() == Kernel::core::LayerType::EMBEDDING) {
                auto* op=part.topo()[topo_index];
                const uint32_t rows=op->input(0).data.shape.size;
                const uint32_t tasks=op->output(0).data.shape.size>=262144U ? execution_slot_count : 1U;
                unit_plan.kernel_config_id=ensure_kernel_config(partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS,1,1,(rows+tasks-1U)/tasks);
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::CONCAT_PARAM) {
                auto* op = dynamic_cast<Kernel::core::ConcatParam_L*>(part.topo()[topo_index]);
                const auto plan = op->copyPlan();
                unit_plan.kernel_config_id = ensure_kernel_config(partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY, 1, 1, plan.tile);
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::GELU &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                unit_plan.kernel_config_id = ensure_kernel_config(
                    partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8,
                    1, 8, 4096);
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::TANH &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                unit_plan.kernel_config_id = ensure_kernel_config(
                    partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16,
                    1, 16, 4096);
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::SOFTMAX &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                const auto *softmax = dynamic_cast<const Kernel::core::Softmax_L *>(
                    part.topo()[topo_index]);
                const int32_t ndim = static_cast<int32_t>(
                    part.topo()[topo_index]->input(0).data.shape.ndim);
                const int32_t axis = softmax && softmax->dim() < 0 ?
                    softmax->dim() + ndim : (softmax ? softmax->dim() : -1);
                if (axis == ndim - 1) {
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA,
                        1, 16, 1);
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                (part.topo()[topo_index]->type() == Kernel::core::LayerType::ADD ||
                 part.topo()[topo_index]->type() == Kernel::core::LayerType::MUL) &&
                part.topo()[topo_index]->inputNum() == 2U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(1).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->input(1).data.shape.size &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                const auto *add = dynamic_cast<const Kernel::core::Add_L *>(
                    part.topo()[topo_index]);
                if (!add || add->alpha() == 1.0f) {
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        part.topo()[topo_index]->type() == Kernel::core::LayerType::ADD ?
                            CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8 :
                            CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8,
                        1, 8, 4096);
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::MUL &&
                part.topo()[topo_index]->inputNum() == 2U &&
                part.topo()[topo_index]->outputNum() == 1U) {
                auto* layer = part.topo()[topo_index];
                if (layer->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                    layer->input(1).data.dtype == Kernel::core::DataType::FP32 &&
                    layer->output().data.dtype == Kernel::core::DataType::FP32 &&
                    (layer->input(0).data.shape.size == 1U ||
                     layer->input(1).data.shape.size == 1U)) {
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8, 1, 8, 4096);
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::CONCAT &&
                part.topo()[topo_index]->inputNum() >= 2U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32) {
                const auto *concat = dynamic_cast<const Kernel::core::Concat_L *>(
                    part.topo()[topo_index]);
                const auto& output_shape = part.topo()[topo_index]->output(0).data.shape;
                int32_t axis = concat ? concat->dim() : -1;
                if (axis < 0) axis += static_cast<int32_t>(output_shape.ndim);
                bool geometry_valid = concat && axis >= 0 &&
                    axis < static_cast<int32_t>(output_shape.ndim);
                for (uint32_t i = 0; geometry_valid && i < part.topo()[topo_index]->inputNum(); ++i) {
                    const auto& input = part.topo()[topo_index]->input(i).data;
                    geometry_valid = input.dtype == Kernel::core::DataType::FP32 &&
                        input.shape.ndim == output_shape.ndim;
                    for (uint32_t d = 0; geometry_valid && d < output_shape.ndim; ++d)
                        if (d != static_cast<uint32_t>(axis))
                            geometry_valid = input.shape.dims[d] == output_shape.dims[d];
                }
                if (geometry_valid) {
                    const bool contiguous = std::all_of(output_shape.dims,
                        output_shape.dims + axis, [](UINT dim) { return dim == 1U; });
                    const bool split = execution_slot_count > 1U && contiguous &&
                        output_shape.size > CONFINFER_COPY_X32_TILE;
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC, 1, 1,
                        split ? CONFINFER_COPY_X32_TILE : 1U);
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                (part.topo()[topo_index]->type() == Kernel::core::LayerType::RESHAPE ||
                 part.topo()[topo_index]->type() == Kernel::core::LayerType::FLATTEN ||
                 part.topo()[topo_index]->type() == Kernel::core::LayerType::DROPOUT) &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype ==
                    part.topo()[topo_index]->output(0).data.dtype &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                unit_plan.kernel_config_id = ensure_kernel_config(
                    partition_plan.kernel_configs,
                    CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW, 1, 1, 1);
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::BIASADD &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                const auto *bias_add = dynamic_cast<const Kernel::core::BiasAdd_L *>(
                    part.topo()[topo_index]);
                const Kernel::core::Data_t *bias =
                    part.topo()[topo_index]->param(Kernel::core::ParamRole::BIAS);
                if (bias_add && bias && bias->dtype == Kernel::core::DataType::FP32 &&
                    bias->shape.size == bias_add->size()) {
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8,
                        1, 8, 4096);
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::BATCHNORM2D &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.ndim == 4U &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                if (supports_packed_batchnorm(part.topo()[topo_index], param_descs,
                                              &batchnorm_requirements, &weight_desc)) {
                    const auto param_use = param_use_counts.find(weight_desc->param_id);
                    if (param_use != param_use_counts.end() && param_use->second == 1U) {
                        unit_plan.kernel_config_id = ensure_kernel_config(
                            partition_plan.kernel_configs,
                            CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON,
                            1, 4, 4096);
                        partition_plan.transforms.push_back({
                            static_cast<uint32_t>(partition_plan.transforms.size()),
                            CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER,
                            CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE, 0,
                            CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER,
                            CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER,
                            unit_plan.kernel_config_id, unit_plan.unit_id,
                            weight_desc->data_offset, weight_desc->data_offset,
                            batchnorm_requirements.packed_weight_bytes,
                            batchnorm_requirements.source_weight_bytes,
                        });
                    }
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::LAYERNORM &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                const auto *norm = dynamic_cast<const Kernel::core::LayerNorm_L *>(
                    part.topo()[topo_index]);
                uint64_t features = 1U;
                bool shape_valid = norm && !norm->normalizedShape().empty() &&
                    norm->normalizedShape().size() <=
                        part.topo()[topo_index]->input(0).data.shape.ndim;
                shape_valid = shape_valid && (!norm->elementwiseAffine() ||
                    (part.topo()[topo_index]->param(Kernel::core::ParamRole::WEIGHT) &&
                     part.topo()[topo_index]->param(Kernel::core::ParamRole::BIAS)));
                if (shape_valid) {
                    const auto& shape = part.topo()[topo_index]->input(0).data.shape;
                    const size_t offset = shape.ndim - norm->normalizedShape().size();
                    for (size_t i = 0; i < norm->normalizedShape().size(); ++i) {
                        shape_valid = shape_valid &&
                            shape.dims[offset + i] == norm->normalizedShape()[i];
                        features *= norm->normalizedShape()[i];
                    }
                }
                if (shape_valid && features && features <= UINT32_MAX) {
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16,
                        1, 16, 1);
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                part.topo()[topo_index]->type() == Kernel::core::LayerType::GROUPNORM &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.ndim >= 3U &&
                part.topo()[topo_index]->input(0).data.shape.size ==
                    part.topo()[topo_index]->output(0).data.shape.size) {
                const auto *norm = dynamic_cast<const Kernel::core::GroupNorm_L *>(
                    part.topo()[topo_index]);
                const auto& shape = part.topo()[topo_index]->input(0).data.shape;
                if (norm && norm->numGroups() &&
                    shape.dims[1] == norm->numChannels() &&
                    norm->numChannels() % norm->numGroups() == 0U &&
                    (!norm->affine() ||
                     (part.topo()[topo_index]->param(Kernel::core::ParamRole::WEIGHT) &&
                      part.topo()[topo_index]->param(Kernel::core::ParamRole::BIAS)))) {
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16,
                        1, 16, 1);
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                (part.topo()[topo_index]->type() == Kernel::core::LayerType::ADAPTIVEMAXPOOL2D ||
                 part.topo()[topo_index]->type() == Kernel::core::LayerType::ADAPTIVEAVGPOOL2D) &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.ndim == 4U &&
                part.topo()[topo_index]->output(0).data.shape.ndim == 4U) {
                const auto *pool = dynamic_cast<const Kernel::core::AdaptivePool2d_L *>(
                    part.topo()[topo_index]);
                const auto& input_shape = part.topo()[topo_index]->input(0).data.shape;
                const auto& output_shape = part.topo()[topo_index]->output(0).data.shape;
                const bool max_pool = part.topo()[topo_index]->type() ==
                    Kernel::core::LayerType::ADAPTIVEMAXPOOL2D;
                const bool geometry_valid = pool && !pool->returnIndices() &&
                    pool->outputSize().size() >= 1U && pool->outputSize().size() <= 2U &&
                    output_shape.dims[2] && output_shape.dims[3] &&
                    input_shape.dims[2] % output_shape.dims[2] == 0U &&
                    input_shape.dims[3] % output_shape.dims[3] == 0U;
                const uint64_t area = geometry_valid ?
                    static_cast<uint64_t>(input_shape.dims[2] / output_shape.dims[2]) *
                        (input_shape.dims[3] / output_shape.dims[3]) : 0U;
                if (area > 9U) {
                    uint32_t tile = execution_slot_count == 1U ? output_shape.size :
                                                               output_shape.dims[3];
                    if (!max_pool && execution_slot_count > 1U &&
                        output_shape.size == output_shape.dims[1]) {
                        // XNNPACK global-average-pooling-ncw, bdfdb7ae: 8 channel tiles per slot.
                        tile = divide_round_up(output_shape.dims[1], 8U * execution_slot_count);
                    }
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        max_pool ? CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_RMAX :
                                   CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_RSUM,
                        1, 16, tile);
                } else if (area > 1U) {
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        max_pool ? CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C :
                                   CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C,
                        1, 4, output_shape.dims[3]);
                }
            }
            if (single_core && unit_plan.kernel_config_id == 0U &&
                (part.topo()[topo_index]->type() == Kernel::core::LayerType::MAXPOOL2D ||
                 part.topo()[topo_index]->type() == Kernel::core::LayerType::AVGPOOL2D) &&
                part.topo()[topo_index]->inputNum() == 1U &&
                part.topo()[topo_index]->outputNum() == 1U &&
                part.topo()[topo_index]->input(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->output(0).data.dtype == Kernel::core::DataType::FP32 &&
                part.topo()[topo_index]->input(0).data.shape.ndim == 4U &&
                part.topo()[topo_index]->output(0).data.shape.ndim == 4U) {
                const auto *pool = dynamic_cast<const Kernel::core::PoolNd_L *>(
                    part.topo()[topo_index]);
                const bool max_pool = part.topo()[topo_index]->type() ==
                    Kernel::core::LayerType::MAXPOOL2D;
                bool padding_valid = false;
                if (pool && pool->kernelSize().size() == 2U &&
                    (pool->padding().size() == 2U || pool->padding().size() == 4U) &&
                    std::all_of(pool->padding().begin(), pool->padding().end(),
                                [](INT value) { return value >= 0; })) {
                    padding_valid = pool->padding().size() == 2U ?
                        (static_cast<UINT>(pool->padding()[0]) < pool->kernelSize()[0] &&
                         static_cast<UINT>(pool->padding()[1]) < pool->kernelSize()[1]) :
                        (static_cast<UINT>(pool->padding()[0]) < pool->kernelSize()[0] &&
                         static_cast<UINT>(pool->padding()[1]) < pool->kernelSize()[0] &&
                         static_cast<UINT>(pool->padding()[2]) < pool->kernelSize()[1] &&
                         static_cast<UINT>(pool->padding()[3]) < pool->kernelSize()[1]);
                }
                const bool geometry_valid = pool && pool->spatialDim() == 2U &&
                    pool->kernelSize().size() == 2U && pool->stride().size() == 2U &&
                    pool->dilation().size() == 2U &&
                    (pool->padding().size() == 2U || pool->padding().size() == 4U) &&
                    pool->kernelSize()[0] && pool->kernelSize()[1] &&
                    pool->stride()[0] && pool->stride()[1] &&
                    pool->dilation()[0] == 1U && pool->dilation()[1] == 1U &&
                    pool->kernelSize()[0] * pool->kernelSize()[1] <= 9U &&
                    !pool->returnIndices() && padding_valid &&
                    (max_pool || pool->divisorOverride() == 0U);
                if (geometry_valid) {
                    unit_plan.kernel_config_id = ensure_kernel_config(
                        partition_plan.kernel_configs,
                        max_pool ? CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE :
                                   CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE,
                        1, 4, part.topo()[topo_index]->output(0).data.shape.dims[3]);
                }
            }
            partition_plan.units.push_back(unit_plan);
            topo_index += unit_plan.layer_count;
        }

        plan_rhs_transposes(part, partition_plan);
        plan_concat_prefixes(part, partition_plan, execution_slot_count);
        plan_native_views(part, partition_plan);
        plan_cache_reads(part, partition_plan, execution_slot_count, matmul_packed_rhs_size);

        for (Kernel::core::Layer* layer : part.topo()) {
            if (layer && layer->type() == Kernel::core::LayerType::CONV2D &&
                layer->outputNum() == 1U &&
                unit_uses_packed_conv2d(
                    partition_plan, find_unit_for_layer(part, partition_plan, layer))) {
                const ModelImageUnitPlan *unit =
                    find_unit_for_layer(part, partition_plan, layer);
                Kernel::core::Value_t *chain_value = &layer->output(0);
                if (unit && unit->layer_count == 2U) {
                    chain_value = &part.topo()[unit->layer_begin + 1U]->output(0);
                }
                append_complete_nhwc_chain(part, partition_plan, chain_value);
            }
        }

        for (ModelImageUnitPlan& unit : partition_plan.units) {
            if (unit.layer_count != 1U || unit.layer_begin >= part.topo().size()) {
                continue;
            }
            Kernel::core::Layer* layer = part.topo()[unit.layer_begin];
            if (!layer || layer->type() != Kernel::core::LayerType::BATCHNORM2D ||
                layer->inputNum() != 1U || layer->outputNum() != 1U ||
                !value_uses_nhwc_layout(
                    partition_plan,
                    static_cast<confinfer_value_id_t>(layer->input(0).id)) ||
                !value_uses_nhwc_layout(
                    partition_plan,
                    static_cast<confinfer_value_id_t>(layer->output(0).id))) {
                continue;
            }
            const uint32_t rows = layer->output(0).data.shape.dims[0] *
                layer->output(0).data.shape.dims[2] *
                layer->output(0).data.shape.dims[3];
            unit.kernel_config_id = ensure_kernel_config(
                partition_plan.kernel_configs,
                CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8,
                2, 8, choose_vmulcaddc_row_tile(rows, execution_slot_count));
            for (ModelImageTransform& transform : partition_plan.transforms) {
                if (transform.consumer_execution_unit_id == unit.unit_id &&
                    transform.kind == CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER &&
                    transform.phase == CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE) {
                    transform.kernel_config_id = unit.kernel_config_id;
                }
            }
        }

        for (const ModelImageUnitPlan& unit : partition_plan.units) {
            const ModelImageKernelConfig& config =
                partition_plan.kernel_configs[unit.kernel_config_id];
            ModelImagePackedConv2dRequirements requirements;
            const ModelImageParamDesc* ignored_weight = nullptr;
            Kernel::core::Layer* layer = nullptr;
            bool input_is_nhwc = false;

            if (config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE ||
                config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE ||
                config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C ||
                config.kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C) {
                layer = part.topo()[unit.layer_begin];
                const auto *pool = dynamic_cast<const Kernel::core::PoolNd_L *>(layer);
                const uint32_t input_bytes = layer->input(0).data.shape.size * sizeof(float);
                const uint32_t output_pixels = layer->output(0).data.shape.dims[2] *
                    layer->output(0).data.shape.dims[3];
                const uint32_t kernel_elements = pool ?
                    pool->kernelSize()[0] * pool->kernelSize()[1] :
                    (layer->input(0).data.shape.dims[2] / layer->output(0).data.shape.dims[2]) *
                    (layer->input(0).data.shape.dims[3] / layer->output(0).data.shape.dims[3]);
                const uint32_t table_bytes = output_pixels * kernel_elements * sizeof(void *);
                input_is_nhwc = value_uses_nhwc_layout(
                    partition_plan,
                    static_cast<confinfer_value_id_t>(layer->input(0).id));
                if (!input_is_nhwc) {
                    conv_nhwc_input_size = std::max(conv_nhwc_input_size, input_bytes);
                    partition_plan.transforms.push_back({
                        static_cast<uint32_t>(partition_plan.transforms.size()),
                        CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC,
                        CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE, 0,
                        CONFINFER_MODEL_IMAGE_REGION_VALUE,
                        CONFINFER_MODEL_IMAGE_REGION_CONV_NHWC_INPUT,
                        unit.kernel_config_id, unit.unit_id, 0, 0, input_bytes, input_bytes,
                    });
                }
                conv_indirection_size = std::max(conv_indirection_size, table_bytes);
                partition_plan.transforms.push_back({
                    static_cast<uint32_t>(partition_plan.transforms.size()),
                    CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_POOL_INDIRECTION,
                    CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE, 0,
                    input_is_nhwc ? CONFINFER_MODEL_IMAGE_REGION_VALUE :
                                    CONFINFER_MODEL_IMAGE_REGION_CONV_NHWC_INPUT,
                    CONFINFER_MODEL_IMAGE_REGION_CONV_INDIRECTION,
                    unit.kernel_config_id, unit.unit_id, 0, 0, table_bytes, input_bytes,
                });
                continue;
            }

            if (config.kernel_id !=
                    CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM &&
                config.kernel_id !=
                    CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM &&
                config.kernel_id !=
                    CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA &&
                config.kernel_id !=
                    CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA) {
                continue;
            }
            EXIT_ERROR_CHECK_EQ(true, (unit.layer_count != 1U && unit.layer_count != 2U) ||
                                    unit.layer_begin >= part.topo().size(),
                                "Packed Conv2d unit range is invalid");
            layer = part.topo()[unit.layer_begin];
            EXIT_ERROR_CHECK_EQ(false,
                                supports_packed_conv2d(layer, param_descs, &requirements,
                                                       &ignored_weight),
                                "Packed Conv2d requirements changed during planning");
            input_is_nhwc = value_uses_nhwc_layout(
                partition_plan, static_cast<confinfer_value_id_t>(layer->input(0).id));
            conv_indirection_size = std::max(conv_indirection_size,
                                              requirements.indirection_bytes);
            conv_zero_size = std::max(conv_zero_size, requirements.zero_bytes);
            if (!input_is_nhwc) {
                conv_nhwc_input_size = std::max(conv_nhwc_input_size,
                                                 requirements.nhwc_input_bytes);
                partition_plan.transforms.push_back({
                    static_cast<uint32_t>(partition_plan.transforms.size()),
                    CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC,
                    CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE,
                    0,
                    CONFINFER_MODEL_IMAGE_REGION_VALUE,
                    CONFINFER_MODEL_IMAGE_REGION_CONV_NHWC_INPUT,
                    unit.kernel_config_id,
                    unit.unit_id,
                    0,
                    0,
                    requirements.nhwc_input_bytes,
                    requirements.nhwc_input_bytes,
                });
            }
            partition_plan.transforms.push_back({
                static_cast<uint32_t>(partition_plan.transforms.size()),
                CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION,
                CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE,
                0,
                input_is_nhwc ? CONFINFER_MODEL_IMAGE_REGION_VALUE :
                                CONFINFER_MODEL_IMAGE_REGION_CONV_NHWC_INPUT,
                CONFINFER_MODEL_IMAGE_REGION_CONV_INDIRECTION,
                unit.kernel_config_id,
                unit.unit_id,
                0,
                0,
                requirements.indirection_bytes,
                requirements.nhwc_input_bytes,
            });
        }
        const uint32_t value_data_size = partition_value_data_size(part, partition_plan);
        const uint32_t workspace_size = partition_workspace_size(part);
        const uint32_t workspace_offset = static_cast<uint32_t>(
            align_up(value_data_size, CONFINFER_MODEL_IMAGE_ALIGNMENT));
        uint64_t runtime_data_size = workspace_size ?
            static_cast<uint64_t>(workspace_offset) + workspace_size : value_data_size;

        if (conv_indirection_size != 0) {
            runtime_data_size = align_up(runtime_data_size, CONFINFER_MODEL_IMAGE_ALIGNMENT);
            if (conv_nhwc_input_size != 0) {
                conv_nhwc_input_offset = static_cast<uint32_t>(runtime_data_size);
                runtime_data_size += conv_nhwc_input_size;
                runtime_data_size = align_up(runtime_data_size,
                                             CONFINFER_MODEL_IMAGE_ALIGNMENT);
            }
            conv_indirection_offset = static_cast<uint32_t>(runtime_data_size);
            runtime_data_size += conv_indirection_size;
            if (conv_zero_size != 0) {
                runtime_data_size = align_up(runtime_data_size,
                                             CONFINFER_MODEL_IMAGE_ALIGNMENT);
                conv_zero_offset = static_cast<uint32_t>(runtime_data_size);
                runtime_data_size += conv_zero_size;
            }
        }
        if (matmul_packed_rhs_size != 0) {
            runtime_data_size = align_up(runtime_data_size,
                                         CONFINFER_MODEL_IMAGE_ALIGNMENT);
            matmul_packed_rhs_offset = static_cast<uint32_t>(runtime_data_size);
            runtime_data_size += matmul_packed_rhs_size;
        }

        uint32_t csr_offset=0,csr_size=0;
        runtime_data_size=align_up(runtime_data_size,CONFINFER_MODEL_IMAGE_ALIGNMENT);
        EXIT_ERROR_CHECK_EQ(true,runtime_data_size>UINT32_MAX,"CSR runtime offset overflow");
        csr_offset=static_cast<uint32_t>(runtime_data_size);
        for(const auto& unit:partition_plan.units){
            if(partition_plan.kernel_configs[unit.kernel_config_id].kernel_id!=CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM)continue;
            auto* layer=part.topo()[unit.layer_begin];
            const auto* w=layer->param(Kernel::core::ParamRole::CSR_WEIGHTS);
            const uint32_t bytes=confinfer_csr_packed_bytes(layer->output(0).data.shape.dims[0],w->shape.size);
            EXIT_ERROR_CHECK_EQ(true,!bytes || uint64_t(csr_size)+bytes>UINT32_MAX-CONFINFER_MODEL_IMAGE_ALIGNMENT,"CSR packed capacity overflow");
            uint32_t source_offset=0;bool found=false;
            for(const auto& desc:param_descs)if(desc.param_id==layer->paramId(Kernel::core::ParamRole::CSR_WEIGHTS)){source_offset=desc.data_offset;found=true;break;}
            EXIT_ERROR_CHECK_EQ(false,found,"CSR weight parameter missing");
            partition_plan.transforms.push_back({static_cast<uint32_t>(partition_plan.transforms.size()),
                CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_CSR,CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE,0,
                CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER,CONFINFER_MODEL_IMAGE_REGION_CSR_PACKED,
                unit.kernel_config_id,unit.unit_id,source_offset,csr_size,bytes,w->shape.size*4U});
            csr_size=static_cast<uint32_t>(align_up(uint64_t(csr_size)+bytes,CONFINFER_MODEL_IMAGE_ALIGNMENT));
        }
        runtime_data_size+=csr_size;
        /*
         * 所有 profile 使用同一种最终 runtime 布局。control region 固定为
         * partition runtime slice 的最后一个 page-aligned region，用于
         * TEE-resident slots 的 invocation、range cursor 和 barrier 状态。
         */
        runtime_data_size = align_up(runtime_data_size,
                                     CONFINFER_MODEL_IMAGE_PAGE_SIZE);
        EXIT_ERROR_CHECK_EQ(
            true,
            runtime_data_size > UINT32_MAX - CONFINFER_MODEL_IMAGE_PAGE_SIZE,
            "ModelImage parallel control region exceeds Image limit");
        parallel_control_offset = static_cast<uint32_t>(runtime_data_size);
        runtime_data_size += CONFINFER_MODEL_IMAGE_PAGE_SIZE;
        partition_plan.partition_data_size = static_cast<uint32_t>(runtime_data_size);
        partition_plan.memory_regions = {
            {
                0, CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER,
                CONFINFER_MODEL_IMAGE_STORAGE_MODEL_PARAM_DATA,
                CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED,
                0, model_param_data_size, CONFINFER_MODEL_IMAGE_ALIGNMENT,
                CONFINFER_MODEL_IMAGE_LIFETIME_MODEL,
                CONFINFER_MODEL_IMAGE_LAYOUT_MIXED_NATIVE,
                CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID,
            },
            {
                1, CONFINFER_MODEL_IMAGE_REGION_VALUE,
                CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME,
                CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED,
                0, value_data_size, CONFINFER_MODEL_IMAGE_ALIGNMENT,
                CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE,
                CONFINFER_MODEL_IMAGE_LAYOUT_MIXED_NATIVE,
                CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID,
            },
        };
        if (workspace_size) {
            partition_plan.memory_regions.push_back({
                2, CONFINFER_MODEL_IMAGE_REGION_WORKSPACE,
                CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME,
                CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED,
                workspace_offset, workspace_size, CONFINFER_MODEL_IMAGE_ALIGNMENT,
                CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE,
                CONFINFER_MODEL_IMAGE_LAYOUT_OPAQUE_WORKSPACE,
                CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID,
            });
        }
        if (conv_nhwc_input_size != 0) {
            partition_plan.memory_regions.push_back({
                CONFINFER_MODEL_IMAGE_REGION_CONV_NHWC_INPUT,
                CONFINFER_MODEL_IMAGE_REGION_CONV_NHWC_INPUT,
                CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME,
                CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED,
                conv_nhwc_input_offset, conv_nhwc_input_size,
                CONFINFER_MODEL_IMAGE_ALIGNMENT,
                CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE,
                CONFINFER_MODEL_IMAGE_LAYOUT_NHWC,
                CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID,
            });
        }
        if (conv_indirection_size != 0) {
            partition_plan.memory_regions.push_back({
                CONFINFER_MODEL_IMAGE_REGION_CONV_INDIRECTION,
                CONFINFER_MODEL_IMAGE_REGION_CONV_INDIRECTION,
                CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME,
                CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED,
                conv_indirection_offset, conv_indirection_size,
                CONFINFER_MODEL_IMAGE_ALIGNMENT,
                CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE,
                CONFINFER_MODEL_IMAGE_LAYOUT_INDIRECTION,
                CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID,
            });
        }
        if (conv_zero_size != 0) {
            partition_plan.memory_regions.push_back({
                CONFINFER_MODEL_IMAGE_REGION_CONV_ZERO,
                CONFINFER_MODEL_IMAGE_REGION_CONV_ZERO,
                CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME,
                CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED,
                conv_zero_offset, conv_zero_size,
                CONFINFER_MODEL_IMAGE_ALIGNMENT,
                CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE,
                CONFINFER_MODEL_IMAGE_LAYOUT_OPAQUE_WORKSPACE,
                CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID,
            });
        }
        if (matmul_packed_rhs_size != 0) {
            partition_plan.memory_regions.push_back({
                CONFINFER_MODEL_IMAGE_REGION_MATMUL_PACKED_RHS,
                CONFINFER_MODEL_IMAGE_REGION_MATMUL_PACKED_RHS,
                CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME,
                CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED,
                matmul_packed_rhs_offset, matmul_packed_rhs_size,
                CONFINFER_MODEL_IMAGE_ALIGNMENT,
                CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE,
                CONFINFER_MODEL_IMAGE_LAYOUT_OPAQUE_WORKSPACE,
                CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID,
            });
        }
        if(csr_size)partition_plan.memory_regions.push_back({
            CONFINFER_MODEL_IMAGE_REGION_CSR_PACKED,CONFINFER_MODEL_IMAGE_REGION_CSR_PACKED,
            CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME,CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED,
            csr_offset,csr_size,CONFINFER_MODEL_IMAGE_ALIGNMENT,CONFINFER_MODEL_IMAGE_LIFETIME_MODEL,
            CONFINFER_MODEL_IMAGE_LAYOUT_OPAQUE_WORKSPACE,CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID});
        partition_plan.memory_regions.push_back({
            CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL,
            CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL,
            CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME,
            CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED,
            parallel_control_offset, CONFINFER_MODEL_IMAGE_PAGE_SIZE,
            CONFINFER_MODEL_IMAGE_PAGE_SIZE,
            CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE,
            CONFINFER_MODEL_IMAGE_LAYOUT_OPAQUE_WORKSPACE,
            CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID,
        });
        plan._partitions.push_back(std::move(partition_plan));
    }
    return plan;
}

} // namespace image
} // namespace Kernel
