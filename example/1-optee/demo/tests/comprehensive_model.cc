#include <algorithm>
#include <cmath>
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

std::vector<float> run_comprehensive_profile(
    Graph& graph, Value_t& image_input, Value_t& matrix_input,
    image::ModelImagePlanProfile profile, const char* profile_name) {
    Network network(graph);
    Value_t output;
    auto* backend = dynamic_cast<backend::Backend_CPU_TEE*>(
        EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));

    EXIT_ERROR_CHECK_EQ(nullptr, backend, "TEE backend is not installed");
    backend->setImagePlanProfile(profile);
    std::cout << "[comprehensive] profile=" << profile_name
              << " prepare and run" << std::endl;
    network.prepare();
    print_partition_summary(network);
    validate_all_tee_plan(network);
    network.run({&image_input, &matrix_input}, {&output});

    EXIT_ERROR_CHECK_EQ(nullptr, output.data.ptr,
                        "comprehensive model output is nullptr");
    EXIT_ERROR_CHECK_NE(2u, output.data.shape.ndim,
                        "comprehensive model output rank mismatch");
    EXIT_ERROR_CHECK_NE(2u, output.data.shape.dims[0],
                        "comprehensive model output batch mismatch");
    EXIT_ERROR_CHECK_NE(32u, output.data.shape.dims[1],
                        "comprehensive model output width mismatch");
    const float* values = static_cast<const float*>(output.data.ptr);
    return std::vector<float>(values, values + output.data.shape.size);
}

float max_abs_difference(const std::vector<float>& expected,
                         const std::vector<float>& actual) {
    EXIT_ERROR_CHECK_NE(expected.size(), actual.size(),
                        "comprehensive model output size mismatch");
    float max_diff = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(expected[i] - actual[i]));
    }
    return max_diff;
}

} // namespace

void run_comprehensive_model_regression() {
    Conv2d conv(4, 8, {3, 3}, {1, 1}, {1, 1}, {1, 1}, 1, true);
    Conv2d depthwise_conv(8, 8, {3, 3}, {1, 1}, {1, 1}, {1, 1}, 8, true);
    Conv2d pool_conv(4, 6, {3, 3}, {1, 1}, {1, 1}, {1, 1}, 1, true);
    Conv2d pool_avg_projection(8, 6, {1, 1}, {1, 1}, {0, 0}, {1, 1}, 1, true);
    BatchNorm2d batch_norm(8);
    ReLU relu(false);
    MaxPool2d max_pool({3, 3}, {2, 2}, {1, 1});
    AvgPool2d avg_pool({3, 3}, {2, 2}, {1, 1}, false, false, 0);
    AvgPool2d avg_pool_include_pad({3, 3}, {2, 2}, {1, 1}, false, true, 0);
    Add add(1.0f);
    Mul mul;
    Sigmoid sigmoid(false);
    GroupNorm group_norm(3, 6);
    AdaptiveAvgPool2d adaptive_avg({4, 4});
    AdaptiveMaxPool2d adaptive_max({4, 4});
    Concat concat(1);
    Flatten flatten(1, -1);
    Linear linear(192, 64, true);
    MatMul matmul;
    BiasAdd bias_add(32, 1);
    LayerNorm layer_norm({32});
    Dropout dropout(0.25f, false);
    Softmax softmax(1);

    Value_t graph_image({2, 4, 16, 16});
    Value_t graph_matrix({64, 32});
    Layer& l1 = conv(graph_image);
    Layer& depthwise = depthwise_conv(l1.output());
    Layer& l2 = batch_norm(depthwise.output());
    Layer& l3 = relu(l2.output());
    Layer& pool_source = pool_conv(graph_image);
    Layer& l4 = max_pool(pool_source.output());
    Layer& pool_avg_source = pool_avg_projection(l3.output());
    Layer& l5 = avg_pool(pool_avg_source.output());
    Layer& l5_include_pad = avg_pool_include_pad(pool_avg_source.output());
    Layer& product = mul(l4.output(), l5.output());
    Layer& l6 = add(product.output(), l5_include_pad.output());
    Layer& l7 = sigmoid(l6.output());
    Layer& l8 = group_norm(l7.output());
    Layer& l9 = adaptive_avg(l8.output());
    Layer& l10 = adaptive_max(l8.output());
    Layer& l11 = concat(l9.output(), l10.output());
    Layer& l12 = flatten(l11.output());
    Layer& l13 = linear(l12.output());
    Layer& l14 = matmul(l13.output(), graph_matrix);
    Layer& l15 = bias_add(l14.output());
    Layer& l16 = layer_norm(l15.output());
    Layer& l17 = dropout(l16.output());
    Layer& l18 = softmax(l17.output());

    Layer* layers[] = {&l1, &depthwise, &l2, &l3, &pool_source, &l4, &pool_avg_source, &l5, &l5_include_pad, &product, &l6, &l7, &l8, &l9,
                       &l10, &l11, &l12, &l13, &l14, &l15, &l16, &l17, &l18};
    for (Layer* layer : layers) {
        layer->setExecDomain(ExecutionDomain::ED_CPU_TEE);
    }

    Graph graph(
        {GraphInputSlot("image", graph_image),
         GraphInputSlot("matrix", graph_matrix)},
        {GraphOutputSlot("probability", l18.output())});
    Value_t runtime_image({2, 4, 16, 16});
    Value_t runtime_matrix({64, 32});
    runtime_image.alloc();
    runtime_matrix.alloc();
    fill_random(runtime_image.data.ptr, runtime_image.data.dtype,
                runtime_image.data.shape.size, UINT32_C(0x60016601));
    fill_random(runtime_matrix.data.ptr, runtime_matrix.data.dtype,
                runtime_matrix.data.shape.size, UINT32_C(0x60016602));

    std::cout << "[comprehensive] operators=conv2d,depthwise_conv2d,batchnorm2d,relu,"
                 "maxpool2d_pad,avgpool2d_exclude_pad,avgpool2d_include_pad,"
                 "mul,add,sigmoid,groupnorm,"
                 "adaptive_avgpool2d,adaptive_maxpool2d,concat,flatten,"
                 "linear,matmul,biasadd,layernorm,dropout,softmax"
              << std::endl;
    const std::vector<float> reference = run_comprehensive_profile(
        graph, runtime_image, runtime_matrix,
        image::ModelImagePlanProfile::REFERENCE, "REFERENCE");
    const std::vector<float> dynamic = run_comprehensive_profile(
        graph, runtime_image, runtime_matrix,
        image::ModelImagePlanProfile::DYNAMIC_DATA, "DYNAMIC_DATA");
    const std::vector<float> parallel = run_comprehensive_profile(
        graph, runtime_image, runtime_matrix,
        image::ModelImagePlanProfile::PARALLEL, "PARALLEL");
    const float dynamic_diff = max_abs_difference(reference, dynamic);
    const float parallel_diff = max_abs_difference(reference, parallel);

    std::cout << "[comprehensive] dynamic_diff=" << dynamic_diff
              << " parallel_diff=" << parallel_diff << std::endl;
    EXIT_ERROR_CHECK_EQ(true, dynamic_diff > 1.0e-4f,
                        "comprehensive DYNAMIC_DATA output mismatch");
    EXIT_ERROR_CHECK_EQ(true, parallel_diff > 1.0e-4f,
                        "comprehensive PARALLEL output mismatch");
    std::cout << "[comprehensive] mixed operator regression passed"
              << std::endl;
}

} // namespace confinfer_demo
