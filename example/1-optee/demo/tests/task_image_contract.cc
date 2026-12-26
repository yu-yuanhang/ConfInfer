#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>

#include <bridges/ExecBridge_TEE.h>
#include <core/Network.h>
#include <image/ModelImage.h>
#include <ops.h>
#include <trustinfer.h>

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
    auto *base = reinterpret_cast<const uint8_t *>(view.header);
    auto *units = reinterpret_cast<const confinfer_model_image_execution_unit_t *>(
        base + view.header->execution_unit_off);
    auto *kernels = reinterpret_cast<const confinfer_model_image_kernel_config_t *>(
        base + view.header->kernel_config_off);
    for (uint32_t u = 0; u < view.header->execution_unit_count; ++u) {
        bool scheduled = false;
        for (uint32_t j = 0; j < view.header->compute_count; ++j)
            scheduled |= view.computes[j].execution_unit_id == u;
        require_contract(scheduled != (kernels[units[u].kernel_config_id].kernel_id ==
            CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW), "unexpected compute coverage");
    }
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

void check_gate_chain(Kernel::bridges::ExecBridge_TEE& bridge)
{
    for (UINT width : {1150U, 4097U}) {
        Value_t x({1,width}), y({1,width}), z({1,width});
        Add add(1.0f);
        Tanh tanh(false);
        Mul mul;
        auto& cell = add(x, y);
        auto& activation = tanh(cell.output());
        auto& hidden = mul(z, activation.output());
        for (auto* layer : {&cell, &activation, &hidden}) layer->requireTEE();
        Graph graph({{"x",x},{"y",y},{"z",z}}, {{"h",hidden.output()}});
        PartitionGraph parts;
        parts.build(graph);
        image::ModelImageBuilder builder;
        auto image = builder.build(kModelId, parts.parts(), image::ModelImagePlanProfile::PARALLEL, 0, 0, 4);
        auto view = tables(image);
        require_contract(view.header->compute_count == 3, "missing gate steps");
        auto* c = view.computes;
        if (width == 1150U) {
            require_contract(c[0].group_kind == CONFINFER_PHASE_POINTWISE_CHAIN &&
                             c[0].group_span == 3 && !c[1].group_span && !c[2].group_span,
                             "single-tile gate chain not planned");
            require_contract(bridge.loadModelImage(kModelId, image), "invalid single-tile gate chain");
            require_contract(bridge.unloadModel(kModelId, true), "gate chain unload failed");
        } else {
            require_contract(c[0].group_span == 1, "multi-tile gate chain planned");
            c[0].group_kind = CONFINFER_PHASE_POINTWISE_CHAIN;
            c[0].group_span = 3;
            c[1].group_span = c[2].group_span = 0;
            reject(bridge, image, "multi-tile binary gate chain");
        }
    }
}

void check_views(Kernel::bridges::ExecBridge_TEE& bridge)
{
    Value_t x({2,8}), w({9,8});
    Slice slice({1,0}, {1,8});
    Transpose transpose({1,0});
    MatMul product;
    auto& row = slice(x);
    auto& rhs = transpose(w);
    auto& y = product(row.output(), rhs.output());
    for (auto* l : {&row, &rhs, &y}) l->requireTEE();
    Graph graph({{"x",x},{"w",w}}, {{"y",y.output()}});
    PartitionGraph parts;
    parts.build(graph);
    image::ModelImageBuilder builder;
    auto valid = builder.build(kModelId, parts.parts(), image::ModelImagePlanProfile::PARALLEL, 0, 0, 4);
    const auto view = tables(valid);
    require_contract(view.header->compute_count == 2 && view.header->transform_count == 1 &&
        view.computes[0].type == CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_PACK_1D &&
        view.computes[1].type == CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_3D,
        "contiguous views must not schedule work");
    for (auto id : {row.output().id, rhs.output().id}) {
        auto bad = valid;
        auto* values = reinterpret_cast<confinfer_model_image_value_desc_t *>(
            bad.partitionStatic(bad.partitionTable()[0]) + view.header->value_desc_off);
        for (uint32_t i = 0; i < view.header->value_count; ++i)
            if (values[i].value_id == id) values[i].data_offset ^= CONFINFER_MODEL_IMAGE_ALIGNMENT;
        reject(bridge, bad, "invalid view offset");
    }
    auto bad = valid;
    auto* transform = reinterpret_cast<confinfer_model_image_transform_t *>(
        bad.partitionStatic(bad.partitionTable()[0]) + view.header->transform_off);
    require_contract(transform->flags == CONFINFER_MATMUL_RHS_GOI, "missing GOI packing");
    transform->flags = 0;
    reject(bridge, bad, "GOI shape reinterpreted as GIO");
    transform->flags = 2;
    reject(bridge, bad, "unknown packing flag");
    require_contract(bridge.loadModelImage(kModelId, valid), "valid view plan rejected");
    require_contract(bridge.unloadModel(kModelId, true), "view plan unload failed");
}

void check_append(Kernel::bridges::ExecBridge_TEE& bridge)
{
    Value_t x({1,4097}), w({1,4097});
    Concat first(0), second(0);
    Mul multiply;
    auto& prefix = first(x,w);
    auto& suffix = multiply(x,w);
    auto& y = second(prefix.output(),suffix.output());
    for (auto* l : {&prefix,&suffix,&y}) l->requireTEE();
    Graph graph({{"x",x},{"w",w}}, {{"y",y.output()}});
    PartitionGraph parts;
    parts.build(graph);
    image::ModelImageBuilder builder;
    auto valid = builder.build(kModelId, parts.parts(), image::ModelImagePlanProfile::PARALLEL, 0, 0, 4);
    const auto view = tables(valid);
    require_contract(view.header->compute_count == 3 &&
        view.computes[2].range[0] == 4097 && view.computes[2].tile[0] == 4096,
        "append must cover only the suffix");
    auto bad = valid;
    auto* values = reinterpret_cast<confinfer_model_image_value_desc_t *>(
        bad.partitionStatic(bad.partitionTable()[0]) + view.header->value_desc_off);
    for (uint32_t i = 0; i < view.header->value_count; ++i)
        if (values[i].value_id == prefix.output().id)
            values[i].data_offset += CONFINFER_MODEL_IMAGE_ALIGNMENT;
    reject(bridge, bad, "misplaced concat prefix");
    bad = valid;
    tables(bad).computes[2].range[0]--;
    reject(bridge, bad, "short append range");
    require_contract(bridge.loadModelImage(kModelId, valid), "valid append plan rejected");
    require_contract(bridge.unloadModel(kModelId, true), "append plan unload failed");
}

void check_pool_reduction()
{
    Value_t symbol({2, 3, 10, 34}), input;
    AdaptiveAvgPool2d avg({2, 2});
    AdaptiveMaxPool2d maximum({2, 2});
    Layer& a = avg(symbol);
    Layer& m = maximum(symbol);
    a.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    m.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph({{"x", symbol}}, {{"avg", a.output()}, {"max", m.output()}});
    input.copyDescFrom(symbol);
    input.alloc();
    float *x = static_cast<float *>(input.data.ptr);
    for (UINT i = 0; i < input.data.shape.size; ++i) x[i] = float(int(i % 169) - 192);
    auto *tee = dynamic_cast<backend::Backend_CPU_TEE *>(
        EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    require_contract(tee != nullptr, "missing TEE backend");
    for (UINT slots : {1U, 2U, 4U}) {
        tee->setImagePlanProfile(image::ModelImagePlanProfile::PARALLEL);
        tee->setParallelWorkerCount(slots);
        Network network(graph);
        network.prepare();
        validate_all_tee_plan(network);
        image::ModelImageBuilder builder;
        auto plan = builder.build(kModelId, network.partGraph().parts(),
                                  image::ModelImagePlanProfile::PARALLEL, 0, 0, slots);
        auto view = tables(plan);
        require_contract(view.header->compute_count == 2, "unexpected pool setup");
        for (UINT i : {0U, 1U})
            require_contract(view.computes[i].type == CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D &&
                             view.computes[i].range[0] == 24 &&
                             view.computes[i].tile[0] == (slots == 1 ? 24U : 2U),
                             "expected independent pool rows");
        Value_t means, maxima;
        network.run({&input}, {&means, &maxima});
        require_contract(means.data.shape.size == 24 && maxima.data.shape.size == 24,
                         "incorrect pool output size");
        for (UINT i = 0; i < 24; ++i) {
            double sum = 0;
            float best = -1000;
            for (UINT y = 0; y < 5; ++y)
                for (UINT z = 0; z < 17; ++z) {
                    float v = x[(i / 2 * 5 + y) * 34 + (i % 2) * 17 + z];
                    sum += v;
                    if (v > best) best = v;
                }
            require_contract(std::abs(static_cast<float *>(means.data.ptr)[i] - sum / 85) < 0.00005 &&
                             static_cast<float *>(maxima.data.ptr)[i] == best, "pool reduction mismatch");
        }
    }
    std::cout << "[pool] 5x17 mean/max slots=1/2/4 passed" << std::endl;
}

void check_copy_plan(Graph& graph, uint32_t batch, Kernel::bridges::ExecBridge_TEE& bridge)
{
    PartitionGraph parts;
    parts.build(graph);
    image::ModelImageBuilder builder;
    auto valid = builder.build(kModelId, parts.parts(), image::ModelImagePlanProfile::PARALLEL, 0, 0, 4);
    const auto view = tables(valid);
    require_contract(view.header->compute_count == 4 &&
        view.computes[0].type == CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D &&
        view.computes[0].range[0] == (batch == 1 ? 5733U : batch) &&
        view.computes[0].tile[0] == (batch == 1 ? 4096U : 1U) &&
        view.computes[1].type == CONFINFER_MODEL_IMAGE_COMPUTE_NCHW_TO_NHWC_1D &&
        view.computes[1].range[0] == batch * 10 && view.computes[1].tile[1] == 32,
        "unexpected concat or layout tile geometry");

    for (uint32_t i : {0U, 1U}) {
        auto bad = valid;
        --tables(bad).computes[i].range[0];
        reject(bridge, bad, i ? "short layout grid" : "short concat range");
    }
    auto bad = valid;
    tables(bad).computes[1].tile[1] = 31;
    reject(bridge, bad, "invalid transpose block");
}

void check_copy_ranges(uint32_t batch, Kernel::bridges::ExecBridge_TEE *validator = nullptr)
{
    Value_t left({batch, 35, 7, 21}), right({batch, 4, 7, 21});
    Concat concat(1);
    MaxPool2d pool({2, 2}, {2, 2});
    Layer& joined = concat(left, right);
    Layer& pooled = pool(joined.output());
    joined.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    pooled.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph({{"left", left}, {"right", right}}, {{"pooled", pooled.output()}});
    if (validator)
        return check_copy_plan(graph, batch, *validator);

    Value_t a, b;
    a.copyDescFrom(left);
    b.copyDescFrom(right);
    for (Value_t *v : {&a, &b}) {
        v->alloc();
        for (UINT i = 0; i < v->data.shape.size; ++i)
            static_cast<float *>(v->data.ptr)[i] = float(i + (v == &b ? 20000 : 0));
    }
    auto *tee = dynamic_cast<backend::Backend_CPU_TEE *>(
        EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    require_contract(tee != nullptr, "missing TEE backend");
    for (UINT slots : {1U, 2U, 4U}) {
        tee->setImagePlanProfile(image::ModelImagePlanProfile::PARALLEL);
        tee->setParallelWorkerCount(slots);
        Network network(graph);
        network.prepare();
        validate_all_tee_plan(network);
        Value_t output;
        network.run({&a, &b}, {&output});
        require_contract(output.data.shape.size == batch * 39 * 30, "unexpected pool output");
        for (UINT i = 0; i < output.data.shape.size; ++i) {
            const UINT n = i / (39 * 30), c = i / 30 % 39;
            const UINT base = c < 35 ? (n * 35 + c) * 147 : 20000 + (n * 4 + c - 35) * 147;
            const UINT expected = base + (2 * (i / 10 % 3) + 1) * 21 + 2 * (i % 10) + 1;
            require_contract(static_cast<float *>(output.data.ptr)[i] == float(expected),
                             "concat or layout tail mismatch");
        }
    }
    std::cout << "[copy] batch=" << batch << " slots=1/2/4 passed" << std::endl;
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
    auto serial = builder.build(kModelId, partition_graph.parts(),
                                Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA);
    const auto single = tables(serial);
    bool igemm = false, linear_range = false;
    for (uint32_t i = 0; i < single.header->compute_count; ++i) {
        const auto& c = single.computes[i];
        if (c.type == CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D)
            igemm = i && c.range[3] == 25 && c.tile[1] == 28 &&
                single.computes[i-1].type == CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D &&
                single.computes[i-1].tile[0] == c.tile[1];
        if (c.type == CONFINFER_MODEL_IMAGE_COMPUTE_LINEAR_2D)
            linear_range = c.range[1] == 8 && c.tile[1] == 8;
    }
    require_contract(igemm && linear_range, "single-slot GEMM row ranges");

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
    for (uint32_t rows : {0U, 6U, 32U}) {
        auto bad = valid;
        tables(bad).computes[compute].tile[1] = rows;
        reject(*bridge, bad, "invalid IGEMM row span");
    }
    auto bad_setup = valid;
    auto setup_view = tables(bad_setup);
    require_contract(compute && setup_view.computes[compute-1].type ==
                         CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D,
                     "missing IGEMM indirection");
    setup_view.computes[compute-1].tile[0] = 6;
    reject(*bridge, bad_setup, "unaligned indirection row span");
    for (unsigned variant = 0; variant < 3; ++variant) {
        auto bad = valid;
        auto *h = tables(bad).header;
        auto *base = reinterpret_cast<uint8_t *>(h);
        auto *units = reinterpret_cast<confinfer_model_image_execution_unit_t *>(
            base + h->execution_unit_off);
        auto *transforms = reinterpret_cast<confinfer_model_image_transform_t *>(
            base + h->transform_off);
        if (variant == 0) {
            units[0].input_ref_begin = h->execution_unit_input_ref_count;
            reject(*bridge, bad, "out-of-range input binding");
        } else if (variant == 1) {
            transforms[0].consumer_execution_unit_id = h->execution_unit_count;
            reject(*bridge, bad, "out-of-range transform consumer");
        } else {
            uint32_t first = UINT32_MAX, last = UINT32_MAX;
            for (uint32_t i = 0; i < h->transform_count; ++i) {
                if (transforms[i].kind != CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER) continue;
                if (first == UINT32_MAX) first = i;
                last = i;
            }
            require_contract(first != last, "missing parameter packs");
            transforms[last].consumer_execution_unit_id = transforms[first].consumer_execution_unit_id;
            reject(*bridge, bad, "duplicate pack binding");
        }
    }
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
    check_gate_chain(*bridge);
    check_views(*bridge);
    check_append(*bridge);
    check_copy_ranges(1, bridge.get());
    check_copy_ranges(2, bridge.get());
    require_contract(bridge->loadModelImage(kModelId, valid),
                     "TEE rejected the valid compute Image");
    require_contract(bridge->unloadModel(kModelId, true),
                     "TEE failed to unload the valid compute Image");
    bridge.reset();
    check_copy_ranges(1);
    check_copy_ranges(2);
    check_pool_reduction();
    std::cout << "[compute-v21] TEE compute contract validation passed"
              << std::endl;
}

} // namespace confinfer_demo
