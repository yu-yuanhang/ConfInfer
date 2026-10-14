#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <bridges/ExecBridge_TEE.h>
#include <core/Network.h>
#include <image/ModelImage.h>
#include <ops.h>

#include "test_support.h"

using namespace Kernel;
using namespace Kernel::core;

namespace confinfer_demo {
namespace {

struct LayoutProfileCase {
    Kernel::image::ModelImagePlanProfile profile;
    const char *name;
    confinfer_model_id_t model_id;
};

void require_layout(bool condition, const char *message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

uint32_t align_up_page(uint32_t value)
{
    const uint32_t page = CONFINFER_MODEL_IMAGE_PAGE_SIZE;

    require_layout(value <= UINT32_MAX - (page - 1U),
                   "runtime layout alignment overflow");
    return (value + page - 1U) / page * page;
}

void verify_partition_layout(const Kernel::image::ModelImage& image,
                             const Kernel::image::ModelImagePartitionEntry& entry,
                             const char *profile_name)
{
    const uint8_t *static_base = image.partitionStatic(entry);
    const uint8_t *runtime_base = image.partitionRuntime(entry);

    require_layout(static_base != nullptr && runtime_base != nullptr,
                   "partition static/runtime base is null");
    const auto *part_header = reinterpret_cast<
        const Kernel::image::ModelPartitionImageHeader *>(static_base);
    const auto *regions = reinterpret_cast<
        const Kernel::image::ModelImageMemoryRegion *>(
            static_base + part_header->memory_region_off);
    const Kernel::image::ModelImageMemoryRegion *control = nullptr;
    uint32_t runtime_payload_end = 0;
    uint32_t control_count = 0;

    require_layout(entry.runtime_off % CONFINFER_MODEL_IMAGE_PAGE_SIZE == 0 &&
                       entry.runtime_size % CONFINFER_MODEL_IMAGE_PAGE_SIZE == 0,
                   "partition runtime slice is not page aligned");
    require_layout(part_header->static_size == entry.static_size &&
                       part_header->runtime_data_size == entry.runtime_size,
                   "partition header size does not match top-level entry");

    for (uint32_t i = 0; i < part_header->memory_region_count; ++i) {
        const Kernel::image::ModelImageMemoryRegion& region = regions[i];

        if (region.kind == CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL) {
            control = &region;
            ++control_count;
            require_layout(i + 1U == part_header->memory_region_count,
                           "PARALLEL_CONTROL is not the final region");
            continue;
        }
        if (region.storage == CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME) {
            require_layout(region.offset <= entry.runtime_size &&
                               region.size <= entry.runtime_size - region.offset,
                           "runtime region exceeds partition slice");
            runtime_payload_end = std::max(runtime_payload_end,
                                           region.offset + region.size);
        }
    }

    require_layout(control_count == 1U && control != nullptr,
                   "partition must contain exactly one PARALLEL_CONTROL region");
    const uint32_t expected_control_offset = align_up_page(runtime_payload_end);
    require_layout(control->region_id ==
                       CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL &&
                       control->storage ==
                           CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME &&
                       control->offset == expected_control_offset &&
                       control->size >= CONFINFER_MODEL_IMAGE_PAGE_SIZE &&
                       control->size % CONFINFER_MODEL_IMAGE_PAGE_SIZE == 0 &&
                       control->alignment == CONFINFER_MODEL_IMAGE_PAGE_SIZE &&
                       control->flags == CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED &&
                       control->lifetime == CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE &&
                       control->layout ==
                           CONFINFER_MODEL_IMAGE_LAYOUT_OPAQUE_WORKSPACE &&
                       entry.runtime_size ==
                           expected_control_offset + control->size,
                   "PARALLEL_CONTROL boundary or metadata is invalid");
    require_layout(std::all_of(runtime_base + control->offset,
                               runtime_base + control->offset + control->size,
                               [](uint8_t byte) { return byte == 0; }),
                   "PARALLEL_CONTROL region is not initially zero");

    std::cout << "[image-v19] profile=" << profile_name
              << " partition=" << entry.partition_id
              << " static_off=" << entry.static_off
              << " static_size=" << entry.static_size
              << " runtime_off=" << entry.runtime_off
              << " runtime_size=" << entry.runtime_size
              << " control_off=" << control->offset
              << " control_size=" << control->size
              << std::endl;
}

void verify_image_layout(const Kernel::image::ModelImage& image,
                         const char *profile_name)
{
    const Kernel::image::ModelImageHeader *header = image.header();
    const Kernel::image::ModelImagePartitionEntry *entries =
        image.partitionTable();

    require_layout(image.valid(), "ModelImage v1.21 validation failed");
    require_layout(header != nullptr && entries != nullptr,
                   "ModelImage header or partition table is missing");
    require_layout(header->version_major == CONFINFER_MODEL_IMAGE_VERSION_MAJOR &&
                       header->version_minor == CONFINFER_MODEL_IMAGE_VERSION_MINOR,
                   "unexpected ModelImage version");
    require_layout(header->static_span_size != 0 &&
                       header->runtime_span_size != 0 &&
                       header->static_span_size == header->runtime_span_offset &&
                       header->static_span_size %
                               CONFINFER_MODEL_IMAGE_PAGE_SIZE == 0 &&
                       header->runtime_span_size %
                               CONFINFER_MODEL_IMAGE_PAGE_SIZE == 0 &&
                       header->runtime_span_offset + header->runtime_span_size ==
                           header->total_size,
                   "top-level static/runtime span boundary is invalid");
    require_layout(header->partition_count != 0,
                   "layout test contains no TEE partition");

    for (uint32_t i = 0; i < header->partition_count; ++i) {
        require_layout(entries[i].static_off + entries[i].static_size <=
                           header->static_span_size,
                       "partition static slice exceeds static span");
        require_layout(entries[i].runtime_off >= header->runtime_span_offset &&
                           entries[i].runtime_off + entries[i].runtime_size <=
                               header->total_size,
                       "partition runtime slice exceeds runtime span");
        verify_partition_layout(image, entries[i], profile_name);
    }
}

void verify_ree_rejects_layout_tamper(
    const Kernel::image::ModelImage& valid_image)
{
    Kernel::image::ModelImage bad_span = valid_image;
    Kernel::image::ModelImage bad_control = valid_image;

    bad_span.header()->runtime_span_offset +=
        CONFINFER_MODEL_IMAGE_PAGE_SIZE;
    require_layout(!bad_span.valid(),
                   "REE accepted a tampered runtime span boundary");

    Kernel::image::ModelImagePartitionEntry *entry =
        bad_control.partitionTable();
    require_layout(entry != nullptr,
                   "control-page tamper test has no partition entry");
    uint8_t *static_base = bad_control.partitionStatic(entry[0]);
    require_layout(static_base != nullptr,
                   "control-page tamper test has no static slice");
    auto *part_header = reinterpret_cast<
        Kernel::image::ModelPartitionImageHeader *>(static_base);
    auto *regions = reinterpret_cast<Kernel::image::ModelImageMemoryRegion *>(
        static_base + part_header->memory_region_off);
    bool tampered = false;

    for (uint32_t i = 0; i < part_header->memory_region_count; ++i) {
        if (regions[i].kind ==
            CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL) {
            regions[i].offset += CONFINFER_MODEL_IMAGE_ALIGNMENT;
            tampered = true;
            break;
        }
    }
    require_layout(tampered, "control-page tamper target is missing");
    require_layout(!bad_control.valid(),
                   "REE accepted a tampered PARALLEL_CONTROL boundary");
    std::cout << "[image-v19] REE boundary tamper rejection passed"
              << std::endl;
}

} // namespace

void run_model_image_layout_test()
{
    const std::vector<LayoutProfileCase> profiles = {
        { Kernel::image::ModelImagePlanProfile::REFERENCE,
          "REFERENCE", UINT32_C(0xc0de1801) },
        { Kernel::image::ModelImagePlanProfile::SINGLE_CORE,
          "SINGLE_CORE", UINT32_C(0xc0de1802) },
        { Kernel::image::ModelImagePlanProfile::SINGLE_CORE_FUSED,
          "SINGLE_CORE_FUSED", UINT32_C(0xc0de1803) },
        { Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA,
          "DYNAMIC_DATA", UINT32_C(0xc0de1804) },
    };
    Conv2d conv(3, 8, { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, true);
    Flatten flatten(1, -1);
    Linear linear(200, 10, true);
    ReLU relu(false);
    Value_t graph_input({ 1, 3, 5, 5 });
    Layer& conv_layer = conv(graph_input);
    Layer& flatten_layer = flatten(conv_layer.output());
    Layer& linear_layer = linear(flatten_layer.output());
    Layer& relu_layer = relu(linear_layer.output());
    PartitionGraph part_graph;
    Kernel::image::ModelImageBuilder builder;
    Kernel::image::ModelImage dynamic_image;

    conv_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    flatten_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    linear_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    relu_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph(
        { GraphInputSlot("input", graph_input) },
        { GraphOutputSlot("output", relu_layer.output()) });
    part_graph.build(graph);

    std::cout << "[image-v19] begin two-span layout validation"
              << std::endl;
    for (const LayoutProfileCase& profile : profiles) {
        Kernel::image::ModelImage image = builder.build(
            profile.model_id, part_graph.parts(), profile.profile);

        verify_image_layout(image, profile.name);
        if (profile.profile ==
            Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA) {
            dynamic_image = std::move(image);
        }
    }
    verify_ree_rejects_layout_tamper(dynamic_image);

    std::unique_ptr<Kernel::bridges::ExecBridge_TEE> bridge =
        Kernel::bridges::createCompiledTEEBridge();
    require_layout(bridge != nullptr, "layout test lacks compiled TEE bridge");
    require_layout(bridge->open(), "layout test cannot open TEE session");
    require_layout(bridge->loadModelImage(UINT32_C(0xc0de1804), dynamic_image),
                   "TEE rejected the valid v1.21 TrustSpan Image");
    require_layout(bridge->unloadModel(UINT32_C(0xc0de1804), true),
                   "TEE failed to unload the v1.21 TrustSpan Image");
    bridge->close();

    std::cout << "[image-v19] TEE validate/pack/freeze/unload passed"
              << std::endl;
    std::cout << "[image-v19] two-span layout validation passed"
              << std::endl;
}

} // namespace confinfer_demo
