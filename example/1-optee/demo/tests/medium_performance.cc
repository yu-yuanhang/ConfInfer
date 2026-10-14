#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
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
namespace {

constexpr UINT kBatch = 2;
constexpr UINT kOutputFeatures = 256;
constexpr uint64_t kParameterCount = UINT64_C(1031008);

struct MediumRun {
    std::vector<float> output;
    perf::PerfStats execute;
    uint64_t prepare_ns = 0;
};

MediumRun run_medium_profile(Graph& graph, Value_t& runtime_input,
                             image::ModelImagePlanProfile profile,
                             const char* profile_name,
                             uint32_t execution_slots = 1U) {
    Network network(graph);
    Value_t runtime_output;
    auto* backend = dynamic_cast<backend::Backend_CPU_TEE*>(
        EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    MediumRun result;

    EXIT_ERROR_CHECK_EQ(nullptr, backend, "TEE backend is not installed");
    backend->setImagePlanProfile(profile);
    if (profile == image::ModelImagePlanProfile::PARALLEL) {
        backend->setParallelWorkerCount(execution_slots);
    }

    std::cout << "[medium-perf] profile=" << profile_name;
    if (profile == image::ModelImagePlanProfile::PARALLEL) {
        std::cout << " requested_slots=" << execution_slots;
    }
    std::cout << " prepare and run" << std::endl;
    {
        perf::ScopeTimer timer(&result.prepare_ns);
        network.prepare();
    }
    validate_plan(network, 1);
    result.execute = perf::run(
        std::string("medium/") + profile_name,
        [&]() { network.run({&runtime_input}, {&runtime_output}); },
        perf::PerfConfig(1, 3, true));

    EXIT_ERROR_CHECK_EQ(nullptr, runtime_output.data.ptr,
                        "medium model output is nullptr");
    EXIT_ERROR_CHECK_NE(2u, runtime_output.data.shape.ndim,
                        "medium model output rank mismatch");
    EXIT_ERROR_CHECK_NE(kBatch, runtime_output.data.shape.dims[0],
                        "medium model output batch mismatch");
    EXIT_ERROR_CHECK_NE(kOutputFeatures, runtime_output.data.shape.dims[1],
                        "medium model output width mismatch");
    const float* output = static_cast<const float*>(runtime_output.data.ptr);
    result.output.assign(output, output + runtime_output.data.shape.size);
    std::cout << "[medium-perf] profile=" << profile_name
              << " prepare_us=" << perf::ns_to_us(result.prepare_ns)
              << ' ' << perf::format_stats(result.execute) << std::endl;
    return result;
}

float compare_medium_output(const std::vector<float>& reference,
                            const std::vector<float>& actual,
                            const char* profile_name) {
    EXIT_ERROR_CHECK_NE(reference.size(), actual.size(),
                        "medium model output size mismatch");
    float max_diff = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(reference[i] - actual[i]));
    }
    std::cout << "[medium-perf] profile=" << profile_name
              << " max_abs_diff=" << max_diff << std::endl;
    EXIT_ERROR_CHECK_EQ(true, max_diff > 1.0e-4f,
                        "medium model output mismatch");
    return max_diff;
}

} // namespace

void run_medium_model_performance_baseline() {
    Conv2d conv1(3, 32, {3, 3}, {1, 1}, {1, 1});
    BatchNorm2d bn1(32);
    ReLU relu1(false);
    Conv2d conv2(32, 64, {3, 3}, {1, 1}, {1, 1});
    BatchNorm2d bn2(64);
    ReLU relu2(false);
    MaxPool2d pool1({2, 2}, {2, 2});
    Conv2d conv3(64, 64, {3, 3}, {1, 1}, {1, 1});
    BatchNorm2d bn3(64);
    ReLU relu3(false);
    Conv2d conv4(64, 96, {3, 3}, {1, 1}, {1, 1});
    BatchNorm2d bn4(96);
    ReLU relu4(false);
    MaxPool2d pool2({2, 2}, {2, 2});
    AdaptiveAvgPool2d adaptive_pool({4, 4});
    Flatten flatten(1, -1);
    Linear fc1(1536, 512, true);
    ReLU fc1_relu(false);
    Linear fc2(512, kOutputFeatures, true);
    Softmax softmax(1);

    Value_t graph_input({kBatch, 3, 16, 16});
    Layer& l1 = conv1(graph_input);
    Layer& l2 = bn1(l1.output());
    Layer& l3 = relu1(l2.output());
    Layer& l4 = conv2(l3.output());
    Layer& l5 = bn2(l4.output());
    Layer& l6 = relu2(l5.output());
    Layer& l7 = pool1(l6.output());
    Layer& l8 = conv3(l7.output());
    Layer& l9 = bn3(l8.output());
    Layer& l10 = relu3(l9.output());
    Layer& l11 = conv4(l10.output());
    Layer& l12 = bn4(l11.output());
    Layer& l13 = relu4(l12.output());
    Layer& l14 = pool2(l13.output());
    Layer& l15 = adaptive_pool(l14.output());
    Layer& l16 = flatten(l15.output());
    Layer& l17 = fc1(l16.output());
    Layer& l18 = fc1_relu(l17.output());
    Layer& l19 = fc2(l18.output());
    Layer& l20 = softmax(l19.output());
    Layer* layers[] = {&l1, &l2, &l3, &l4, &l5, &l6, &l7, &l8, &l9, &l10,
                       &l11, &l12, &l13, &l14, &l15, &l16, &l17, &l18, &l19, &l20};
    for (Layer* layer : layers) {
        layer->setExecDomain(ExecutionDomain::ED_CPU_TEE);
    }

    Graph graph({GraphInputSlot("input", graph_input)},
                {GraphOutputSlot("probability", l20.output())});
    Value_t runtime_input({kBatch, 3, 16, 16});
    runtime_input.alloc();
    fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                runtime_input.data.shape.size, UINT32_C(0x60017701));

    std::cout << "[medium-perf] parameters=" << kParameterCount
              << " parameter_mib="
              << (static_cast<double>(kParameterCount) * sizeof(float) /
                  (1024.0 * 1024.0))
              << " input=2x3x16x16 samples=3" << std::endl;
    const MediumRun reference = run_medium_profile(
        graph, runtime_input, image::ModelImagePlanProfile::REFERENCE,
        "REFERENCE");
    const MediumRun dynamic = run_medium_profile(
        graph, runtime_input, image::ModelImagePlanProfile::DYNAMIC_DATA,
        "DYNAMIC_DATA");
    compare_medium_output(reference.output, dynamic.output, "DYNAMIC_DATA");

    for (const uint32_t slots : {1U, 2U, 4U}) {
        const std::string name = "PARALLEL_" + std::to_string(slots);
        const MediumRun parallel = run_medium_profile(
            graph, runtime_input, image::ModelImagePlanProfile::PARALLEL,
            name.c_str(), slots);
        compare_medium_output(reference.output, parallel.output, name.c_str());
    }
    std::cout << "[medium-perf] stage 6.0 baseline passed" << std::endl;
}

} // namespace confinfer_demo
