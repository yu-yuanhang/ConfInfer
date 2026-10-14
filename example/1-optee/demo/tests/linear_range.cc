#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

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

constexpr UINT kRangeBatch = 5;
constexpr UINT kRangeInputFeatures = 11;
constexpr UINT kRangeOutputFeatures = 10;

std::vector<float> run_linear_range_profile(
    Graph& graph,
    Value_t& runtime_input,
    Kernel::image::ModelImagePlanProfile profile,
    const char *case_name,
    const char *profile_name,
    uint32_t worker_count = 2U)
{
    Network network(graph);
    Value_t runtime_output;
    auto *tee_backend = dynamic_cast<Kernel::backend::Backend_CPU_TEE *>(
        EXECUTOR->backend(Kernel::backend::BackendKind::BK_CPU_TEE));

    EXIT_ERROR_CHECK_EQ(nullptr, tee_backend, "TEE backend is not installed");
    tee_backend->setImagePlanProfile(profile);
    if (profile == Kernel::image::ModelImagePlanProfile::PARALLEL) {
        tee_backend->setParallelWorkerCount(worker_count);
    }
    std::cout << "[linear-range] case=" << case_name
              << " profile=" << profile_name << " prepare and run"
              << std::endl;
    network.prepare();
    validate_plan(network, 1);
    network.run({ &runtime_input }, { &runtime_output });
    EXIT_ERROR_CHECK_EQ(nullptr, runtime_output.data.ptr,
                        "Linear range output is nullptr");
    EXIT_ERROR_CHECK_NE(2U, runtime_output.data.shape.ndim,
                        "Linear range output ndim mismatch");
    EXIT_ERROR_CHECK_NE(kRangeBatch, runtime_output.data.shape.dims[0],
                        "Linear range output batch mismatch");
    EXIT_ERROR_CHECK_NE(kRangeOutputFeatures,
                        runtime_output.data.shape.dims[1],
                        "Linear range output feature mismatch");
    return std::vector<float>(
        static_cast<const float *>(runtime_output.data.ptr),
        static_cast<const float *>(runtime_output.data.ptr) +
            runtime_output.data.shape.size);
}

void run_linear_range_case(const char *case_name,
                           bool fused_relu,
                           bool bias,
                           uint32_t input_seed)
{
    Linear linear(kRangeInputFeatures, kRangeOutputFeatures, bias);
    ReLU relu(false);
    Value_t graph_input({ kRangeBatch, kRangeInputFeatures });
    Layer& linear_layer = linear(graph_input);
    Layer *output_layer = &linear_layer;

    linear_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    if (fused_relu) {
        output_layer = &relu(linear_layer.output());
        output_layer->setExecDomain(ExecutionDomain::ED_CPU_TEE);
    }
    Graph graph(
        { GraphInputSlot("input", graph_input) },
        { GraphOutputSlot("output", output_layer->output()) });
    Value_t runtime_input({ kRangeBatch, kRangeInputFeatures });
    runtime_input.alloc();
    fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                runtime_input.data.shape.size, input_seed);

    const std::vector<float> reference = run_linear_range_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::REFERENCE,
        case_name, "REFERENCE");
    const std::vector<float> ranged = run_linear_range_profile(
        graph, runtime_input,
        fused_relu ?
            Kernel::image::ModelImagePlanProfile::SINGLE_CORE_FUSED :
            Kernel::image::ModelImagePlanProfile::SINGLE_CORE,
        case_name, fused_relu ? "RANGED_FUSED" : "RANGED_LINEAR");

    EXIT_ERROR_CHECK_NE(reference.size(), ranged.size(),
                        "Linear range output size mismatch");
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        max_abs_diff = std::max(
            max_abs_diff, std::fabs(reference[i] - ranged[i]));
    }
    std::cout << "[linear-range] case=" << case_name
              << " REFERENCE vs range max_abs_diff=" << max_abs_diff
              << std::endl;
    EXIT_ERROR_CHECK_EQ(true, max_abs_diff > 1.0e-4f,
                        "Linear range output mismatch");
}

} // namespace

void run_linear_range_oracle()
{
    std::cout << "[linear-range] begin sequential range oracle"
              << std::endl;
    /* batch=5 覆盖 MR=4 的 M 尾块，out_features=10 覆盖 NR=8 的 N 尾块。 */
    run_linear_range_case("linear_no_bias_mn_tail", false, false,
                          UINT32_C(0x5201));
    run_linear_range_case("linear_relu_fused_mn_tail", true, true,
                          UINT32_C(0x5202));
    std::cout << "[linear-range] sequential range oracle passed"
              << std::endl;
}

void run_parallel_invocation_oracle()
{
    Linear linear(kRangeInputFeatures, kRangeOutputFeatures, true);
    ReLU relu(false);
    Value_t graph_input({ kRangeBatch, kRangeInputFeatures });
    Layer& linear_layer = linear(graph_input);
    Layer& output_layer = relu(linear_layer.output());

    linear_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    output_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph(
        { GraphInputSlot("input", graph_input) },
        { GraphOutputSlot("output", output_layer.output()) });
    Value_t runtime_input({ kRangeBatch, kRangeInputFeatures });
    runtime_input.alloc();
    fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                runtime_input.data.shape.size, UINT32_C(0x5301));

    std::cout << "[parallel-invocation] begin TEE-resident range oracle"
              << std::endl;
    const std::vector<float> reference = run_linear_range_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::REFERENCE,
        "linear_relu", "REFERENCE");
    const std::vector<float> parallel = run_linear_range_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::PARALLEL,
        "linear_relu", "PARALLEL_RESIDENT_RANGE");

    EXIT_ERROR_CHECK_NE(reference.size(), parallel.size(),
                        "parallel invocation output size mismatch");
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        max_abs_diff = std::max(
            max_abs_diff, std::fabs(reference[i] - parallel[i]));
    }
    std::cout << "[parallel-invocation] REFERENCE vs resident range max_abs_diff="
              << max_abs_diff << std::endl;
    EXIT_ERROR_CHECK_EQ(true, max_abs_diff > 1.0e-4f,
                        "parallel invocation output mismatch");
    std::cout << "[parallel-invocation] TEE-resident range oracle passed"
              << std::endl;
}

void run_parallel_linear_numeric_oracles()
{
    const auto run_case = [](const char *case_name, bool fused_relu,
                             bool bias, uint32_t seed) {
        Linear linear(kRangeInputFeatures, kRangeOutputFeatures, bias);
        ReLU relu(false);
        Value_t graph_input({ kRangeBatch, kRangeInputFeatures });
        Layer& linear_layer = linear(graph_input);
        Layer *output_layer = &linear_layer;

        linear_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        if (fused_relu) {
            output_layer = &relu(linear_layer.output());
            output_layer->setExecDomain(ExecutionDomain::ED_CPU_TEE);
        }
        Graph graph(
            { GraphInputSlot("input", graph_input) },
            { GraphOutputSlot("output", output_layer->output()) });
        Value_t runtime_input({ kRangeBatch, kRangeInputFeatures });
        runtime_input.alloc();
        fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                    runtime_input.data.shape.size, seed);

        const std::vector<float> reference = run_linear_range_profile(
            graph, runtime_input, Kernel::image::ModelImagePlanProfile::REFERENCE,
            case_name, "REFERENCE");
        const std::vector<float> dynamic_data = run_linear_range_profile(
            graph, runtime_input, Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA,
            case_name, "DYNAMIC_DATA");
        const std::vector<float> parallel = run_linear_range_profile(
            graph, runtime_input, Kernel::image::ModelImagePlanProfile::PARALLEL,
            case_name, "PARALLEL");

        EXIT_ERROR_CHECK_NE(reference.size(), dynamic_data.size(),
                            "Linear dynamic output size mismatch");
        EXIT_ERROR_CHECK_NE(reference.size(), parallel.size(),
                            "Linear parallel output size mismatch");
        float dynamic_diff = 0.0f;
        float parallel_diff = 0.0f;
        for (size_t i = 0; i < reference.size(); ++i) {
            dynamic_diff = std::max(
                dynamic_diff, std::fabs(reference[i] - dynamic_data[i]));
            parallel_diff = std::max(
                parallel_diff, std::fabs(reference[i] - parallel[i]));
        }
        std::cout << "[parallel-numeric] case=" << case_name
                  << " dynamic_diff=" << dynamic_diff
                  << " parallel_diff=" << parallel_diff << std::endl;
        EXIT_ERROR_CHECK_EQ(true, dynamic_diff > 1.0e-4f,
                            "Linear dynamic output mismatch");
        EXIT_ERROR_CHECK_EQ(true, parallel_diff > 1.0e-4f,
                            "Linear parallel output mismatch");
    };

    /* M=5 and N=10 exercise the MR=4 and NR=8 tails. */
    run_case("linear_mn_tail", false, false, UINT32_C(0x5501));
    run_case("linear_relu_mn_tail", true, true, UINT32_C(0x5502));
}

void run_parallel_slot_scaling_regression()
{
    Linear linear(kRangeInputFeatures, kRangeOutputFeatures, true);
    ReLU relu(false);
    Value_t graph_input({ kRangeBatch, kRangeInputFeatures });
    Layer& linear_layer = linear(graph_input);
    Layer& output_layer = relu(linear_layer.output());
    linear_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    output_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph({ GraphInputSlot("input", graph_input) },
                { GraphOutputSlot("output", output_layer.output()) });
    Value_t runtime_input({ kRangeBatch, kRangeInputFeatures });
    runtime_input.alloc();
    fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                runtime_input.data.shape.size, UINT32_C(0x5701));

    const auto reference = run_linear_range_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::REFERENCE,
        "slot_scaling", "REFERENCE");
    for (const uint32_t slots : { 1U, 2U, 4U }) {
        const auto parallel = run_linear_range_profile(
            graph, runtime_input, Kernel::image::ModelImagePlanProfile::PARALLEL,
            "slot_scaling", "PARALLEL", slots);
        EXIT_ERROR_CHECK_NE(reference.size(), parallel.size(),
                            "slot scaling output size mismatch");
        float max_abs_diff = 0.0f;
        for (size_t i = 0; i < reference.size(); ++i) {
            max_abs_diff = std::max(
                max_abs_diff, std::fabs(reference[i] - parallel[i]));
        }
        std::cout << "[parallel-scaling] requested_slots=" << slots
                  << " max_abs_diff=" << max_abs_diff << std::endl;
        EXIT_ERROR_CHECK_EQ(true, max_abs_diff > 1.0e-4f,
                            "slot scaling output mismatch");
    }
    std::cout << "[parallel-scaling] 5.7 regression passed" << std::endl;
}

} // namespace confinfer_demo
