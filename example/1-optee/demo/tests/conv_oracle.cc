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

struct ConvOracleCase {
    const char *name;
    std::array<UINT, 4> input_shape;
    UINT out_channels;
    std::vector<UINT> kernel_size;
    std::vector<UINT> stride;
    std::vector<INT> padding;
    std::vector<UINT> dilation;
    UINT groups;
    BOOL bias;
    uint32_t input_seed;
};

std::vector<float> run_conv_oracle_profile(
    Graph& graph,
    Value_t& runtime_input,
    Kernel::image::ModelImagePlanProfile profile,
    const char *case_name,
    const char *profile_name) {
    Network network(graph);
    Value_t runtime_output;
    auto* tee_backend = dynamic_cast<Kernel::backend::Backend_CPU_TEE*>(
        EXECUTOR->backend(Kernel::backend::BackendKind::BK_CPU_TEE));

    EXIT_ERROR_CHECK_EQ(nullptr, tee_backend, "TEE backend is not installed");
    tee_backend->setImagePlanProfile(profile);
    std::cout << "[oracle] case=" << case_name << " profile=" << profile_name
              << " prepare and run" << std::endl;
    network.prepare();
    validate_plan(network, 1);
    network.run({ &runtime_input }, { &runtime_output });
    EXIT_ERROR_CHECK_EQ(nullptr, runtime_output.data.ptr, "Conv oracle output is nullptr");
    return std::vector<float>(static_cast<const float *>(runtime_output.data.ptr),
                              static_cast<const float *>(runtime_output.data.ptr) +
                                  runtime_output.data.shape.size);
}

void run_conv_oracle_case(const ConvOracleCase& config) {
    EXIT_ERROR_CHECK_NE(4u, config.input_shape.size(), "Conv oracle input must be NCHW");
    EXIT_ERROR_CHECK_EQ(0u, config.groups, "Conv oracle groups must be nonzero");
    EXIT_ERROR_CHECK_NE(0u, config.input_shape[1] % config.groups,
                        "Conv oracle input channels must divide groups");
    EXIT_ERROR_CHECK_NE(0u, config.out_channels % config.groups,
                        "Conv oracle output channels must divide groups");

    Conv2d conv(config.input_shape[1], config.out_channels,
                config.kernel_size, config.stride, config.padding, config.dilation,
                config.groups, config.bias);
    Value_t graph_input({ config.input_shape[0], config.input_shape[1],
                          config.input_shape[2], config.input_shape[3] });
    Layer& conv_layer = conv(graph_input);
    conv_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph(
        { GraphInputSlot("input", graph_input) },
        { GraphOutputSlot("output", conv_layer.output()) }
    );
    Value_t runtime_input({ config.input_shape[0], config.input_shape[1],
                            config.input_shape[2], config.input_shape[3] });
    runtime_input.alloc();
    fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                runtime_input.data.shape.size, config.input_seed);

    const std::vector<float> reference = run_conv_oracle_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::REFERENCE,
        config.name, "REFERENCE");
    const std::vector<float> dynamic_data = run_conv_oracle_profile(
        graph, runtime_input, Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA,
        config.name, "DYNAMIC_DATA");

    EXIT_ERROR_CHECK_NE(reference.size(), dynamic_data.size(),
                        "Conv oracle output size mismatch");
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff, std::fabs(reference[i] - dynamic_data[i]));
    }
    std::cout << "[oracle] case=" << config.name
              << " REFERENCE vs DYNAMIC_DATA max_abs_diff=" << max_abs_diff << std::endl;
    EXIT_ERROR_CHECK_EQ(true, max_abs_diff > 1.0e-4f,
                        "Conv oracle output mismatch");
}

void run_conv_oracle_tests() {
    const std::vector<ConvOracleCase> cases = {
        { "output_pixel_tail", { 1, 3, 5, 5 }, 8,
          { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, true, UINT32_C(0x101) },
        { "output_channel_tail_no_bias", { 1, 3, 4, 4 }, 10,
          { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, false, UINT32_C(0x102) },
        { "stride_dilation_asymmetric_padding", { 1, 2, 7, 6 }, 9,
          { 3, 2 }, { 2, 1 }, { 1, 2, 0, 1 }, { 2, 1 }, 1, true, UINT32_C(0x103) },
        // 该 oracle Image 保持在当前两页 TrustSpan 测试容量内，
        // 同时覆盖 grouped 执行与 NR 输出通道尾块。
        { "grouped_conv", { 1, 4, 4, 4 }, 10,
          { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 2, true, UINT32_C(0x104) },
    };

    std::cout << "[oracle] begin Conv2d reference comparison" << std::endl;
    for (const ConvOracleCase& config : cases) {
        run_conv_oracle_case(config);
    }
    std::cout << "[oracle] Conv2d reference comparison passed" << std::endl;
}

void run_conv_range_oracle() {
    /*
     * batch=2、groups=2 使顺序范围路径实际进入非零 batch/group；
     * 输入元素超过 256，使 NCHW 转换进入第二个非零起点范围；每组
     * 10 个输出通道和 35 个输出像素同时覆盖非零 N/M 起点及 NR/MR 尾块。
     */
    const ConvOracleCase range_case = {
        "batch_group_mn_tail", { 2, 4, 7, 5 }, 20,
        { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 2, true,
        UINT32_C(0x106)
    };

    std::cout << "[conv-range] begin sequential range oracle" << std::endl;
    run_conv_oracle_case(range_case);
    run_conv_nhwc_chain_oracle();

    const auto run_fused_relu_case = [](const ConvOracleCase& config) {
        Conv2d conv(config.input_shape[1], config.out_channels,
                    config.kernel_size, config.stride, config.padding,
                    config.dilation, config.groups, config.bias);
        ReLU relu(false);
        Value_t graph_input({ config.input_shape[0], config.input_shape[1],
                              config.input_shape[2], config.input_shape[3] });
        Layer& conv_layer = conv(graph_input);
        Layer& relu_layer = relu(conv_layer.output());
        conv_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        relu_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        Graph graph({ GraphInputSlot("input", graph_input) },
                    { GraphOutputSlot("output", relu_layer.output()) });
        Value_t runtime_input({ config.input_shape[0], config.input_shape[1],
                                config.input_shape[2], config.input_shape[3] });
        runtime_input.alloc();
        fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                    runtime_input.data.shape.size, config.input_seed);

        const std::vector<float> reference = run_conv_oracle_profile(
            graph, runtime_input, Kernel::image::ModelImagePlanProfile::REFERENCE,
            config.name, "REFERENCE");
        const std::vector<float> fused = run_conv_oracle_profile(
            graph, runtime_input, Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA,
            config.name, "DYNAMIC_DATA_FUSED_RELU");
        EXIT_ERROR_CHECK_NE(reference.size(), fused.size(),
                            "Fused Conv+ReLU output size mismatch");
        float max_abs_diff = 0.0f;
        for (size_t i = 0; i < reference.size(); ++i) {
            max_abs_diff = std::max(
                max_abs_diff, std::fabs(reference[i] - fused[i]));
            EXIT_ERROR_CHECK_EQ(true, fused[i] < 0.0f,
                                "Fused Conv+ReLU produced a negative value");
        }
        std::cout << "[conv-range] case=" << config.name
                  << " fused_relu_max_abs_diff=" << max_abs_diff << std::endl;
        EXIT_ERROR_CHECK_EQ(true, max_abs_diff > 1.0e-4f,
                            "Fused Conv+ReLU output mismatch");
    };
    run_fused_relu_case({ "grouped_conv_relu_fused", { 1, 4, 5, 5 }, 10,
                          { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 2, true,
                          UINT32_C(0x107) });
    run_fused_relu_case({ "depthwise_conv_relu_fused", { 1, 8, 5, 5 }, 8,
                          { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 8, true,
                          UINT32_C(0x108) });
    std::cout << "[conv-range] sequential range oracle passed" << std::endl;
}

void run_parallel_conv_numeric_oracles() {
    const auto run_case = [](const ConvOracleCase& config) {
        Conv2d conv(config.input_shape[1], config.out_channels,
                    config.kernel_size, config.stride, config.padding,
                    config.dilation, config.groups, config.bias);
        Value_t graph_input({ config.input_shape[0], config.input_shape[1],
                              config.input_shape[2], config.input_shape[3] });
        Layer& conv_layer = conv(graph_input);
        conv_layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        Graph graph(
            { GraphInputSlot("input", graph_input) },
            { GraphOutputSlot("output", conv_layer.output()) });
        Value_t runtime_input({ config.input_shape[0], config.input_shape[1],
                                config.input_shape[2], config.input_shape[3] });
        runtime_input.alloc();
        fill_random(runtime_input.data.ptr, runtime_input.data.dtype,
                    runtime_input.data.shape.size, config.input_seed);

        const std::vector<float> reference = run_conv_oracle_profile(
            graph, runtime_input, Kernel::image::ModelImagePlanProfile::REFERENCE,
            config.name, "REFERENCE");
        const std::vector<float> dynamic_data = run_conv_oracle_profile(
            graph, runtime_input, Kernel::image::ModelImagePlanProfile::DYNAMIC_DATA,
            config.name, "DYNAMIC_DATA");
        const std::vector<float> parallel = run_conv_oracle_profile(
            graph, runtime_input, Kernel::image::ModelImagePlanProfile::PARALLEL,
            config.name, "PARALLEL");

        EXIT_ERROR_CHECK_NE(reference.size(), dynamic_data.size(),
                            "Conv dynamic output size mismatch");
        EXIT_ERROR_CHECK_NE(reference.size(), parallel.size(),
                            "Conv parallel output size mismatch");
        float dynamic_diff = 0.0f;
        float parallel_diff = 0.0f;
        for (size_t i = 0; i < reference.size(); ++i) {
            dynamic_diff = std::max(
                dynamic_diff, std::fabs(reference[i] - dynamic_data[i]));
            parallel_diff = std::max(
                parallel_diff, std::fabs(reference[i] - parallel[i]));
        }
        std::cout << "[parallel-numeric] case=" << config.name
                  << " dynamic_diff=" << dynamic_diff
                  << " parallel_diff=" << parallel_diff << std::endl;
        EXIT_ERROR_CHECK_EQ(true, dynamic_diff > 1.0e-4f,
                            "Conv dynamic output mismatch");
        EXIT_ERROR_CHECK_EQ(true, parallel_diff > 1.0e-4f,
                            "Conv parallel output mismatch");
    };

    /* Both cases execute NCHW-to-NHWC and MR-tiled indirection setup. */
    run_case({ "conv_setup_igemm_mn_tail", { 2, 4, 7, 5 }, 10,
               { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, true,
               UINT32_C(0x5503) });
    run_case({ "grouped_conv_mn_tail", { 1, 4, 5, 5 }, 10,
               { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1 }, 2, true,
               UINT32_C(0x5504) });
}


} // namespace confinfer_demo
