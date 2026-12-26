#include <iostream>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include <bridges/ExecBridge_TEE.h>
#include <core/Network.h>
#include <Kernel/generic/perf.h>
#include <image/ModelImage.h>
#include <ops.h>
#include <trustinfer.h>

#include "test_support.h"

using namespace Kernel;
using namespace Kernel::core;

namespace confinfer_demo {

void verify_conv_nhwc_chain_image(const Graph& graph,
                                  const Layer& producer,
                                  const Layer& consumer,
                                  const Value_t& intermediate,
                                  Kernel::image::ModelImagePlanProfile profile) {
    constexpr confinfer_model_id_t kNhwcChainTestModelId = UINT32_C(0xc0de0002);
    Kernel::core::PartitionGraph part_graph;
    Kernel::image::ModelImageBuilder builder;
    Kernel::image::ModelImage image;
    const Kernel::image::ModelImagePartitionEntry* entry = nullptr;
    const Kernel::image::ModelPartitionImageHeader* part_header = nullptr;
    const Kernel::image::ModelImageLayerDesc* layers = nullptr;
    const Kernel::image::ModelImageValueDesc* values = nullptr;
    const Kernel::image::ModelImageExecutionUnit* units = nullptr;
    const Kernel::image::ModelImageTransform* transforms = nullptr;
    uint32_t consumer_unit_id = CONFINFER_INVALID_PARTITION_ID;
    bool intermediate_is_nhwc = false;
    bool consumer_has_nchw_transform = false;
    bool consumer_reads_nhwc_value = false;

    part_graph.build(graph);
    image = builder.build(kNhwcChainTestModelId, part_graph.parts(), profile);
    EXIT_ERROR_CHECK_EQ(false, image.valid(), "NHWC chain test built invalid image");

    for (const ExecPartition& part : part_graph.parts()) {
        if (part.domain() == ExecutionDomain::ED_CPU_TEE) {
            entry = image.findPartition(static_cast<confinfer_partition_id_t>(part.id()));
            break;
        }
    }
    EXIT_ERROR_CHECK_EQ(nullptr, entry, "NHWC chain test lacks TEE partition");

    const uint8_t* partition_data = image.partitionStatic(*entry);
    EXIT_ERROR_CHECK_EQ(nullptr, partition_data, "NHWC chain partition is null");
    part_header = reinterpret_cast<const Kernel::image::ModelPartitionImageHeader*>(partition_data);
    layers = reinterpret_cast<const Kernel::image::ModelImageLayerDesc*>(
        partition_data + part_header->layer_desc_off);
    values = reinterpret_cast<const Kernel::image::ModelImageValueDesc*>(
        partition_data + part_header->value_desc_off);
    units = reinterpret_cast<const Kernel::image::ModelImageExecutionUnit*>(
        partition_data + part_header->execution_unit_off);
    transforms = reinterpret_cast<const Kernel::image::ModelImageTransform*>(
        partition_data + part_header->transform_off);

    for (uint32_t i = 0; i < part_header->value_count; ++i) {
        if (values[i].value_id == static_cast<confinfer_value_id_t>(intermediate.id)) {
            intermediate_is_nhwc = values[i].layout == CONFINFER_MODEL_IMAGE_LAYOUT_NHWC;
            break;
        }
    }
    for (uint32_t i = 0; i < part_header->execution_unit_count; ++i) {
        const Kernel::image::ModelImageExecutionUnit& unit = units[i];

        if (unit.layer_count == 1U && unit.layer_begin < part_header->layer_count &&
            layers[unit.layer_begin].layer_id == static_cast<confinfer_layer_id_t>(consumer.id())) {
            consumer_unit_id = unit.unit_id;
        }
    }
    EXIT_ERROR_CHECK_EQ(CONFINFER_INVALID_PARTITION_ID, consumer_unit_id,
                        "NHWC chain consumer unit is missing");
    for (uint32_t i = 0; i < part_header->transform_count; ++i) {
        const Kernel::image::ModelImageTransform& transform = transforms[i];

        if (transform.consumer_execution_unit_id != consumer_unit_id) {
            continue;
        }
        consumer_has_nchw_transform |= transform.kind ==
            CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC;
        consumer_reads_nhwc_value |= transform.kind ==
                CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION &&
            transform.source_region_id == CONFINFER_MODEL_IMAGE_REGION_VALUE;
    }

    EXIT_ERROR_CHECK_NE(CONFINFER_LAYER_CONV2D, static_cast<uint32_t>(producer.type()),
                        "NHWC chain producer must be Conv2d");
    EXIT_ERROR_CHECK_NE(true, intermediate_is_nhwc,
                        "Packed Conv chain intermediate is not NHWC");
    EXIT_ERROR_CHECK_NE(false, consumer_has_nchw_transform,
                        "Packed Conv consumer unexpectedly transforms NHWC input");
    EXIT_ERROR_CHECK_NE(true, consumer_reads_nhwc_value,
                        "Packed Conv consumer does not build indirection from NHWC value");
    std::cout << "[oracle] NHWC Conv chain Image reuse verified" << std::endl;
}

void run_conv_nhwc_chain_oracle() {
    Conv2d conv1(3, 8, { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, true);
    Conv2d conv2(8, 10, { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, true);
    Value_t graph_input({ 1, 3, 6, 6 });
    Layer& layer1 = conv1(graph_input);
    Layer& layer2 = conv2(layer1.output());
    Value_t runtime_input({ 1, 3, 6, 6 });

    layer1.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    layer2.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph(
        { GraphInputSlot("input", graph_input) },
        { GraphOutputSlot("output", layer2.output()) }
    );
    verify_conv_nhwc_chain_image(
        graph, layer1, layer2, layer1.output(),
        Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA);

    runtime_input.alloc();
    fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                runtime_input.data.shape.size, UINT32_C(0x105));
    const std::vector<float> reference = run_conv_oracle_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::REFERENCE,
        "nhwc_conv_chain", "REFERENCE");
    const std::vector<float> dynamic_data = run_conv_oracle_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA,
        "nhwc_conv_chain", "DYNAMIC_DATA");
    float max_abs_diff = 0.0f;

    EXIT_ERROR_CHECK_NE(reference.size(), dynamic_data.size(),
                        "NHWC Conv chain output size mismatch");
    for (size_t i = 0; i < reference.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff, std::fabs(reference[i] - dynamic_data[i]));
    }
    std::cout << "[oracle] NHWC Conv chain REFERENCE vs DYNAMIC_DATA max_abs_diff="
              << max_abs_diff << std::endl;
    EXIT_ERROR_CHECK_EQ(true, max_abs_diff > 1.0e-4f,
                        "NHWC Conv chain output mismatch");
}

static void check_parallel_chain(UINT channels, UINT width) {
    Conv2d conv1(3, channels, { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, true);
    Conv2d conv2(channels, 10, { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, true);
    Value_t graph_input({ 1, 3, 6, width });
    Layer& layer1 = conv1(graph_input);
    Layer& layer2 = conv2(layer1.output());
    Value_t runtime_input({ 1, 3, 6, width });

    layer1.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    layer2.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph(
        { GraphInputSlot("input", graph_input) },
        { GraphOutputSlot("output", layer2.output()) });
    verify_conv_nhwc_chain_image(
        graph, layer1, layer2, layer1.output(),
        Kernel::image::ModelImagePlanProfile::PARALLEL);

    runtime_input.alloc();
    fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                runtime_input.data.shape.size, UINT32_C(0x5505));
    const std::vector<float> reference = run_conv_oracle_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::REFERENCE,
        "parallel_nhwc_chain", "REFERENCE");
    const std::vector<float> dynamic_data = run_conv_oracle_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA,
        "parallel_nhwc_chain", "DYNAMIC_DATA");
    const std::vector<float> parallel = run_conv_oracle_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::PARALLEL,
        "parallel_nhwc_chain", "PARALLEL");

    EXIT_ERROR_CHECK_NE(reference.size(), dynamic_data.size(),
                        "NHWC chain dynamic output size mismatch");
    EXIT_ERROR_CHECK_NE(reference.size(), parallel.size(),
                        "NHWC chain parallel output size mismatch");
    float dynamic_diff = 0.0f;
    float parallel_diff = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        EXIT_ERROR_CHECK_EQ(false, std::isfinite(reference[i]) && std::isfinite(dynamic_data[i]) &&
                            std::isfinite(parallel[i]), "NHWC chain non-finite output");
        dynamic_diff = std::max(
            dynamic_diff, std::fabs(reference[i] - dynamic_data[i]));
        parallel_diff = std::max(
            parallel_diff, std::fabs(reference[i] - parallel[i]));
    }
    std::cout << "[parallel-numeric] case=nhwc_chain dynamic_diff="
              << dynamic_diff << " parallel_diff=" << parallel_diff
              << " channels=" << channels << " width=" << width
              << std::endl;
    EXIT_ERROR_CHECK_EQ(true, dynamic_diff > 1.0e-4f,
                        "NHWC chain dynamic output mismatch");
    EXIT_ERROR_CHECK_EQ(true, parallel_diff > 1.0e-4f,
                        "NHWC chain parallel output mismatch");
}

void run_parallel_nhwc_chain_numeric_oracle() {
    check_parallel_chain(8, 6);
    check_parallel_chain(19, 7);
}

} // namespace confinfer_demo
