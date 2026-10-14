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

void run_conv_geometry_rejection_test() {
    constexpr confinfer_model_id_t kGeometryTestModelId = UINT32_C(0xc0de0001);
    Conv2d conv(3, 8, { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, true);
    Value_t graph_input({ 1, 3, 5, 5 });
    Layer& conv_layer = conv(graph_input);
    Kernel::core::PartitionGraph part_graph;
    Kernel::image::ModelImageBuilder builder;
    Kernel::image::ModelImage image;
    Kernel::image::ModelImagePartitionEntry* entry = nullptr;
    Kernel::image::ModelPartitionImageHeader* part_header = nullptr;
    Kernel::image::ModelImageLayerDesc* layers = nullptr;
    Kernel::image::ModelImageLayerIO* layer_ios = nullptr;
    Kernel::image::ModelImageValueRef* output_refs = nullptr;
    Kernel::image::ModelImageValueDesc* values = nullptr;
    bool tampered = false;

    conv_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph(
        { GraphInputSlot("input", graph_input) },
        { GraphOutputSlot("output", conv_layer.output()) }
    );
    part_graph.build(graph);
    image = builder.build(kGeometryTestModelId, part_graph.parts(),
                          Kernel::image::ModelImagePlanProfile::REFERENCE);
    EXIT_ERROR_CHECK_EQ(false, image.valid(), "Geometry rejection test built invalid image");

    for (const ExecPartition& part : part_graph.parts()) {
        if (part.domain() == ExecutionDomain::ED_CPU_TEE) {
            entry = image.findPartition(static_cast<confinfer_partition_id_t>(part.id()));
            break;
        }
    }
    EXIT_ERROR_CHECK_EQ(nullptr, entry, "Geometry rejection test lacks TEE partition");

    uint8_t* partition_data = image.partitionStatic(*entry);
    EXIT_ERROR_CHECK_EQ(nullptr, partition_data, "Geometry rejection test partition is null");
    part_header = reinterpret_cast<Kernel::image::ModelPartitionImageHeader*>(partition_data);
    layers = reinterpret_cast<Kernel::image::ModelImageLayerDesc*>(
        partition_data + part_header->layer_desc_off);
    layer_ios = reinterpret_cast<Kernel::image::ModelImageLayerIO*>(
        partition_data + part_header->layer_io_off);
    output_refs = reinterpret_cast<Kernel::image::ModelImageValueRef*>(
        partition_data + part_header->output_ref_off);
    values = reinterpret_cast<Kernel::image::ModelImageValueDesc*>(
        partition_data + part_header->value_desc_off);

    for (uint32_t layer_index = 0; layer_index < part_header->layer_count && !tampered;
         ++layer_index) {
        const Kernel::image::ModelImageLayerIO& io = layer_ios[layer_index];

        if (layers[layer_index].layer_type != CONFINFER_LAYER_CONV2D ||
            io.output_ref_count != 1U) {
            continue;
        }
        for (uint32_t value_index = 0; value_index < part_header->value_count; ++value_index) {
            Kernel::image::ModelImageValueDesc& output = values[value_index];

            if (output.value_id != output_refs[io.output_ref_begin].value_id ||
                output.ndim != 4U || output.dims[2] <= 1U) {
                continue;
            }
            --output.dims[2];
            output.elem_count = output.dims[0] * output.dims[1] *
                output.dims[2] * output.dims[3];
            output.byte_size = output.elem_count * sizeof(float);
            tampered = true;
            break;
        }
    }
    EXIT_ERROR_CHECK_NE(true, tampered,
                        "Geometry rejection test could not tamper Conv output H");

    std::unique_ptr<Kernel::bridges::ExecBridge_TEE> bridge =
        Kernel::bridges::createCompiledTEEBridge();
    EXIT_ERROR_CHECK_EQ(nullptr, bridge.get(), "Geometry rejection test lacks TEE bridge");
    EXIT_ERROR_CHECK_EQ(false, bridge->open(), "Geometry rejection test cannot open TEE");
    const bool accepted = bridge->loadModelImage(kGeometryTestModelId, image);
    bridge->close();

    EXIT_ERROR_CHECK_NE(false, accepted,
                        "TEE accepted a Conv Image with invalid output H");
    std::cout << "[oracle] Conv2d geometry tamper rejected by TEE" << std::endl;
}


} // namespace confinfer_demo
