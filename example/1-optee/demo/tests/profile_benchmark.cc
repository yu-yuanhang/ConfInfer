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

constexpr UINT kExecuteWarmupIters = 3;
constexpr UINT kExecuteMeasureIters = 1;

constexpr UINT kHiddenFeatures = 320;
constexpr UINT kOutputFeatures = 130;

std::vector<float> run_inference_test(
    Graph& graph,
    Value_t& runtime_input,
    Kernel::image::ModelImagePlanProfile profile,
    const char *profile_name,
    UINT expected_compute_parts = 2) {
    Network network(graph);

    Value_t runtime_output;
    auto* tee_backend = dynamic_cast<Kernel::backend::Backend_CPU_TEE*>(
        EXECUTOR->backend(Kernel::backend::BackendKind::BK_CPU_TEE));

    EXIT_ERROR_CHECK_EQ(nullptr, tee_backend, "TEE backend is not installed");
    tee_backend->setImagePlanProfile(profile);

    std::cout << "[demo] profile=" << profile_name << " prepare network" << std::endl;
    uint64_t prepare_ns = 0;
    {
        Kernel::perf::ScopeTimer prepare_timer(&prepare_ns);
        network.prepare();
    }
    validate_plan(network, expected_compute_parts);
    print_partition_summary(network);

    std::cout << "[demo] run network" << std::endl;
    const Kernel::perf::PerfStats execute_stats = Kernel::perf::run(
        std::string("execute/") + profile_name,
        [&]() { network.run({ &runtime_input }, { &runtime_output }); },
        Kernel::perf::PerfConfig(kExecuteWarmupIters, kExecuteMeasureIters, true));

    EXIT_ERROR_CHECK_EQ(nullptr, runtime_output.data.ptr, "runtime output is nullptr");
    EXIT_ERROR_CHECK_NE(2u, runtime_output.data.shape.ndim, "runtime output ndim mismatch");
    EXIT_ERROR_CHECK_NE(5u, runtime_output.data.shape.dims[0], "runtime output batch mismatch");
    EXIT_ERROR_CHECK_NE(kOutputFeatures, runtime_output.data.shape.dims[1],
                        "runtime output feature mismatch");

    std::cout << "[demo] profile=" << profile_name
              << " path executed successfully"
              << " prepare_us=" << Kernel::perf::ns_to_us(prepare_ns)
              << std::endl;
    std::cout << Kernel::perf::format_stats(execute_stats) << std::endl;

    const float *output = static_cast<const float *>(runtime_output.data.ptr);
    return std::vector<float>(output, output + runtime_output.data.shape.size);
}

void run_profile_benchmark() {
    Conv2d conv(1, 8, {3, 3}, {1, 1}, {1, 1}, {1, 1}, 1, true);
    BatchNorm2d bn(8);
    ReLU relu(false);
    AvgPool2d avgpool({2, 2}, {2, 2}, {0, 0}, false, true, 0);
    Flatten flatten(1, -1);
    // 320 个通道用于保留阶段 4 的代表性计算量；Image 容量由共享 VA 窗口校验。
    Linear fc1(2048, kHiddenFeatures, true);
    ReLU fc1_relu(false);
    Linear fc2(kHiddenFeatures, kOutputFeatures, true);
    Softmax softmax(1);

    Value_t graph_input({5, 1, 32, 32});
    Layer& l1 = conv(graph_input);
    Layer& l2 = bn(l1.output());
    Layer& l3 = relu(l2.output());
    Layer& l4 = avgpool(l3.output());
    Layer& l5 = flatten(l4.output());
    Layer& l6 = fc1(l5.output());
    Layer& l7 = fc1_relu(l6.output());
    Layer& l8 = fc2(l7.output());
    Layer& l9 = softmax(l8.output());

    l1.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    l2.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    l3.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    l4.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    l5.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    l6.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    l7.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    l8.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    l9.setExecDomain(ExecutionDomain::ED_CPU_TEE);

    Graph graph(
        { GraphInputSlot("input", graph_input) },
        { GraphOutputSlot("output", l9.output()) }
    );

    Value_t runtime_input({5, 1, 32, 32});
    runtime_input.alloc();
    fill_random(runtime_input.data.ptr,
                runtime_input.data.dtype,
                runtime_input.data.shape.size,
                UINT32_C(0x13572468));

    const std::vector<float> reference = run_inference_test(
        graph, runtime_input,
        Kernel::image::ModelImagePlanProfile::REFERENCE,
        "REFERENCE", 1);
    const std::vector<float> single_core = run_inference_test(
        graph, runtime_input,
        Kernel::image::ModelImagePlanProfile::SINGLE_CORE,
        "SINGLE_CORE", 1);
    const std::vector<float> single_core_fused = run_inference_test(
        graph, runtime_input,
        Kernel::image::ModelImagePlanProfile::SINGLE_CORE_FUSED,
        "SINGLE_CORE_FUSED", 1);
    const std::vector<float> dynamic_data = run_inference_test(
        graph, runtime_input,
        Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA,
        "DYNAMIC_DATA", 1);

    EXIT_ERROR_CHECK_NE(reference.size(), single_core.size(),
                        "reference and SINGLE_CORE output size mismatch");
    EXIT_ERROR_CHECK_NE(reference.size(), single_core_fused.size(),
                        "reference and SINGLE_CORE_FUSED output size mismatch");
    EXIT_ERROR_CHECK_NE(reference.size(), dynamic_data.size(),
                        "reference and DYNAMIC_DATA output size mismatch");
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        const float diff = std::fabs(reference[i] - single_core[i]);
        if (diff > max_abs_diff) {
            max_abs_diff = diff;
        }
    }
    std::cout << "[demo] REFERENCE vs SINGLE_CORE max_abs_diff="
              << max_abs_diff << std::endl;
    EXIT_ERROR_CHECK_EQ(true, max_abs_diff > 1.0e-4f,
                        "REFERENCE and SINGLE_CORE output mismatch");

    const std::vector<std::pair<const char *, const std::vector<float> *>> optimized_outputs = {
        { "SINGLE_CORE_FUSED", &single_core_fused },
        { "DYNAMIC_DATA", &dynamic_data },
    };
    for (const auto& item : optimized_outputs) {
        max_abs_diff = 0.0f;
        for (size_t i = 0; i < reference.size(); ++i) {
            max_abs_diff = std::max(
                max_abs_diff,
                std::fabs(reference[i] - (*item.second)[i]));
        }
        std::cout << "[demo] REFERENCE vs " << item.first
                  << " max_abs_diff=" << max_abs_diff << std::endl;
        EXIT_ERROR_CHECK_EQ(true, max_abs_diff > 1.0e-4f,
                            "optimized profile output mismatch");
    }
}

} // namespace confinfer_demo
