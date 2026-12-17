#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>

#include <bridges/ExecBridge_TEE.h>
#include <core/Network.h>
#include <image/ModelImage.h>
#include <ops.h>

#include "test_support.h"

using namespace Kernel;
using namespace Kernel::core;

namespace confinfer_demo {
namespace {

constexpr confinfer_model_id_t kModelId = UINT32_C(0xc0de2108);

struct ComputeTables {
    Kernel::image::ModelPartitionImageHeader *header;
    Kernel::image::ModelImageCompute *computes;
};

void require_contract(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

ComputeTables tables(Kernel::image::ModelImage& image)
{
    auto *model = image.header();
    auto *entries = image.partitionTable();
    require_contract(model && entries && model->partition_count == 1U,
                     "compute contract requires one TEE partition");
    uint8_t *base = image.partitionStatic(entries[0]);
    require_contract(base != nullptr, "partition static base is null");
    auto *header = reinterpret_cast<Kernel::image::ModelPartitionImageHeader *>(base);
    return {header, reinterpret_cast<Kernel::image::ModelImageCompute *>(
                        base + header->compute_off)};
}

void inspect(Kernel::image::ModelImage& image)
{
    const auto *model = image.header();
    const ComputeTables view = tables(image);
    bool nchw = false, indirection = false, conv = false, linear = false;

    require_contract(model->plan_profile == CONFINFER_MODEL_IMAGE_PLAN_PARALLEL &&
                         model->exec_mode ==
                             CONFINFER_MODEL_IMAGE_EXEC_TEE_PARALLEL,
                     "parallel Image has the wrong execution mode");
    require_contract(view.header->compute_count >=
                         view.header->execution_unit_count,
                     "compute plan omits an execution phase");
    for (uint32_t i = 0; i < view.header->compute_count; ++i) {
        const auto& compute = view.computes[i];
        require_contract(compute.compute_id == i &&
                             compute.group_kind <= CONFINFER_PHASE_POINTWISE_CHAIN &&
                             compute.group_span <= view.header->compute_count - i &&
                             compute.execution_unit_id <
                                 view.header->execution_unit_count,
                         "compute descriptor identity is invalid");
        switch (compute.type) {
        case CONFINFER_MODEL_IMAGE_COMPUTE_NCHW_TO_NHWC_1D:
            nchw = true;
            [[fallthrough]];
        case CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D:
            indirection |= compute.type ==
                CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D;
            require_contract(compute.transform_id < view.header->transform_count &&
                                 compute.range[0] && compute.tile[0],
                             "setup callback lacks a finite 1D range");
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_LINEAR_2D:
            linear = true;
            require_contract(compute.range[0] && compute.range[1] &&
                                 compute.tile[0] && compute.tile[1],
                             "Linear callback lacks an N x M range");
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D:
            conv = true;
            require_contract(compute.range[0] && compute.range[1] &&
                                 compute.range[2] && compute.range[3] &&
                                 compute.tile[0] && compute.tile[1],
                             "Conv callback lacks a batch/group/N/M range");
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D:
            require_contract(compute.range[0] && compute.tile[0],
                             "elementwise callback lacks a finite 1D range");
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_PACK_1D:
            require_contract(compute.transform_id < view.header->transform_count &&
                                 compute.range[0] && compute.range[1] &&
                                 compute.range[2] && compute.tile[0],
                             "MatMul pack callback lacks a finite range");
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_3D:
            require_contract(compute.range[0] && compute.range[1] &&
                                 compute.range[2] && compute.tile[0] &&
                                 compute.tile[1],
                             "MatMul callback lacks a batch/N/M range");
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_REFERENCE:
            break;
        default:
            require_contract(false, "unknown compute callback type");
        }
    }
    require_contract(nchw && indirection && conv && linear,
                     "fixture does not cover its expected compute phases");
    std::cout << "[compute-v21] REE range/tile inspection passed" << std::endl;
}

void reject(Kernel::bridges::ExecBridge_TEE& bridge,
            Kernel::image::ModelImage& image, const char *name)
{
    require_contract(!bridge.loadModelImage(kModelId, image),
                     "TEE accepted a tampered compute Image");
    std::cout << "[compute-v21] rejected " << name << std::endl;
}

} // namespace

void run_compute_range_contract_test()
{
    Conv2d conv(3, 8, {3, 3}, {1, 1}, {1, 1}, {1, 1}, 1, true);
    Flatten flatten(1, -1);
    Linear linear(200, 10, true);
    ReLU relu(false);
    Value_t input({8, 3, 5, 5});
    Layer& c = conv(input);
    Layer& f = flatten(c.output());
    Layer& l = linear(f.output());
    Layer& r = relu(l.output());
    c.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    f.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    l.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    r.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph({GraphInputSlot("input", input)},
                {GraphOutputSlot("output", r.output())});
    PartitionGraph partition_graph;
    partition_graph.build(graph);
    Kernel::image::ModelImageBuilder builder;
    Kernel::image::ModelImage valid = builder.build(
        kModelId, partition_graph.parts(),
        Kernel::image::ModelImagePlanProfile::PARALLEL);
    require_contract(valid.valid(), "builder produced an invalid compute Image");
    inspect(valid);

    Kernel::image::ModelImage bad_unit = valid, bad_range = valid;
    Kernel::image::ModelImage bad_tile = valid, bad_transform = valid;
    auto unit = tables(bad_unit);
    auto range = tables(bad_range);
    auto tile = tables(bad_tile);
    auto transform = tables(bad_transform);
    uint32_t setup = UINT32_MAX, compute = UINT32_MAX;
    for (uint32_t i = 0; i < unit.header->compute_count; ++i) {
        if (setup == UINT32_MAX && unit.computes[i].transform_id !=
                CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID) setup = i;
        if (compute == UINT32_MAX && unit.computes[i].type ==
                CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D) compute = i;
    }
    require_contract(setup != UINT32_MAX && compute != UINT32_MAX,
                     "compute tamper fixture is incomplete");
    unit.computes[compute].execution_unit_id = unit.header->execution_unit_count;
    range.computes[compute].range[2] = 0U;
    tile.computes[compute].tile[0] = 0U;
    transform.computes[setup].transform_id = transform.header->transform_count;

    auto bridge = Kernel::bridges::createCompiledTEEBridge();
    require_contract(bridge && bridge->open(), "cannot open TEE bridge");
    reject(*bridge, bad_unit, "out-of-range execution unit");
    reject(*bridge, bad_range, "zero compute range");
    reject(*bridge, bad_tile, "zero compute tile");
    reject(*bridge, bad_transform, "out-of-range transform");
    for (uint32_t variant = 0; variant < 6; ++variant) {
        auto bad = valid; auto v = tables(bad);
        uint32_t head = 0;
        while (head < v.header->compute_count &&
               v.computes[head].group_kind != CONFINFER_PHASE_CONV_INDIRECTION) ++head;
        require_contract(head < v.header->compute_count, "missing planned Conv group");
        if (variant == 0) v.computes[head].group_span = v.header->compute_count + 1U;
        if (variant == 1) v.computes[head].group_kind = UINT32_MAX;
        if (variant == 2) v.computes[head].group_span = 0;
        if (variant == 3) v.computes[head + 1U].group_span = 1;
        if (variant == 4) v.computes[head].group_kind = CONFINFER_PHASE_POINTWISE_CHAIN;
        if (variant == 5) v.computes[head].group_span = 1;
        reject(*bridge, bad, "invalid phase group");
    }
    require_contract(bridge->loadModelImage(kModelId, valid),
                     "TEE rejected the valid compute Image");
    require_contract(bridge->unloadModel(kModelId, true),
                     "TEE failed to unload the valid compute Image");
    bridge->close();
    std::cout << "[compute-v21] TEE compute contract validation passed"
              << std::endl;
}

} // namespace confinfer_demo
