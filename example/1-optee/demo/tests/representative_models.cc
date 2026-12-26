#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <bridges/ExecBridge_TEE.h>
#include <core/Network.h>
#include <Kernel/generic/perf.h>
#include <image/ModelImage.h>
#include <ops.h>
#include <trustinfer.h>

#include "model_timing.h"
#include "test_support.h"

using namespace Kernel;
using namespace Kernel::core;

namespace confinfer_demo {
namespace {

constexpr UINT kClasses = 100;

// Test fixture only: compare carriers with identical parameter/input bytes.
uint64_t fixture_hash(uint64_t hash, const void* data, size_t bytes) {
    const auto* values = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= values[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

class ModelBuilder {
public:
    Layer& conv(Value_t& input, UINT in_channels, UINT out_channels,
                UINT kernel = 3, UINT stride = 1, UINT padding = 1,
                UINT groups = 1) {
        convs.emplace_back(new Conv2d(in_channels, out_channels,
            {kernel, kernel}, {stride, stride},
            {static_cast<INT>(padding), static_cast<INT>(padding)},
            {1, 1}, groups, false));
        return track((*convs.back())(input));
    }

    Layer& bn(Value_t& input, UINT channels) {
        batch_norms.emplace_back(new BatchNorm2d(channels));
        return track((*batch_norms.back())(input));
    }

    Layer& relu(Value_t& input) {
        relus.emplace_back(new ReLU(false));
        return track((*relus.back())(input));
    }

    Layer& conv_bn_relu(Value_t& input, UINT in_channels, UINT out_channels,
                        UINT kernel = 3, UINT stride = 1, UINT padding = 1,
                        UINT groups = 1) {
        Layer& c = conv(input, in_channels, out_channels, kernel, stride,
                        padding, groups);
        Layer& n = bn(c.output(), out_channels);
        return relu(n.output());
    }

    Layer& max_pool(Value_t& input, UINT kernel = 2, UINT stride = 2,
                    UINT padding = 0) {
        max_pools.emplace_back(new MaxPool2d(
            {kernel, kernel}, {stride, stride},
            {static_cast<INT>(padding), static_cast<INT>(padding)}));
        return track((*max_pools.back())(input));
    }

    Layer& avg_pool(Value_t& input) {
        avg_pools.emplace_back(new AvgPool2d({2, 2}, {2, 2}));
        return track((*avg_pools.back())(input));
    }

    Layer& adaptive_avg(Value_t& input, UINT size) {
        adaptive_pools.emplace_back(new AdaptiveAvgPool2d({size, size}));
        return track((*adaptive_pools.back())(input));
    }

    Layer& flatten(Value_t& input) {
        flattens.emplace_back(new Flatten(1, -1));
        return track((*flattens.back())(input));
    }

    Layer& linear(Value_t& input, UINT in_features, UINT out_features) {
        linears.emplace_back(new Linear(in_features, out_features, true));
        return track((*linears.back())(input));
    }

    Layer& add(Value_t& left, Value_t& right) {
        adds.emplace_back(new Add(1.0f));
        return track((*adds.back())(left, right));
    }

    Layer& concat(Value_t& left, Value_t& right) {
        concats.emplace_back(new Concat(1));
        return track((*concats.back())(left, right));
    }

    void assign_tee() {
        uint64_t hash = UINT64_C(14695981039346656037);
        uint32_t index = 0;
        for (Layer* layer : layers) {
            // Constructors use TIMESEED. Replace only Conv/Linear random
            // parameters before prepare; preserve BN's identity defaults.
            for (ParamRole role : {ParamRole::WEIGHT, ParamRole::BIAS,
                                   ParamRole::RUNNING_MEAN, ParamRole::RUNNING_VAR}) {
                const Data_t* parameter = layer->param(role);
                if (!parameter || !parameter->ptr) continue;
                if ((layer->type() == LayerType::CONV2D ||
                     layer->type() == LayerType::LINEAR) &&
                    (role == ParamRole::WEIGHT || role == ParamRole::BIAS)) {
                    const uint32_t seed = UINT32_C(0x65000001) +
                        index * UINT32_C(17) + static_cast<uint32_t>(role);
                    fill_random(parameter->ptr, parameter->dtype,
                                parameter->shape.size, seed);
                }
                hash = fixture_hash(hash, parameter->ptr,
                    parameter->shape.size * parameter->getTypeSize());
            }
            layer->setExecDomain(ExecutionDomain::ED_CPU_TEE);
            ++index;
        }
        std::cout << "[model-fixture] version=1 parameters_fnv1a64="
                  << std::hex << hash << std::dec << std::endl;
    }

private:
    Layer& track(Layer& layer) {
        layers.push_back(&layer);
        return layer;
    }

    std::vector<Layer*> layers;
    std::vector<std::unique_ptr<Conv2d>> convs;
    std::vector<std::unique_ptr<BatchNorm2d>> batch_norms;
    std::vector<std::unique_ptr<ReLU>> relus;
    std::vector<std::unique_ptr<MaxPool2d>> max_pools;
    std::vector<std::unique_ptr<AvgPool2d>> avg_pools;
    std::vector<std::unique_ptr<AdaptiveAvgPool2d>> adaptive_pools;
    std::vector<std::unique_ptr<Flatten>> flattens;
    std::vector<std::unique_ptr<Linear>> linears;
    std::vector<std::unique_ptr<Add>> adds;
    std::vector<std::unique_ptr<Concat>> concats;
};

struct ModelResult {
    std::vector<float> output;
    perf::PerfStats execute;
};

ModelResult run_profile(const char* model_name, Graph& graph,
                        Value_t& runtime_input,
                        image::ModelImagePlanProfile profile,
                        const char* profile_name,
                        uint32_t execution_slots = 1U) {
    Network network(graph);
    Value_t runtime_output;
    auto* backend = dynamic_cast<backend::Backend_CPU_TEE*>(
        EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr, backend, "TEE backend is not installed");
    backend->setImagePlanProfile(profile);
    if (profile == image::ModelImagePlanProfile::PARALLEL)
        backend->setParallelWorkerCount(execution_slots);
    network.prepare();
    validate_all_tee_plan(network);

    ModelResult result;
    result.execute = perf::run(
        std::string("model-") + model_name + "/" + profile_name,
        [&]() { network.run({&runtime_input}, {&runtime_output}); },
        model_timing());
    std::cout << "[model-" << model_name << "] profile=" << profile_name
              << ' ' << perf::format_stats(result.execute) << std::endl;
    EXIT_ERROR_CHECK_EQ(nullptr, runtime_output.data.ptr,
                        "representative model output is nullptr");
    EXIT_ERROR_CHECK_NE(2u, runtime_output.data.shape.ndim,
                        "representative model output rank mismatch");
    EXIT_ERROR_CHECK_NE(1u, runtime_output.data.shape.dims[0],
                        "representative model output batch mismatch");
    EXIT_ERROR_CHECK_NE(kClasses, runtime_output.data.shape.dims[1],
                        "representative model class count mismatch");
    const float* values = static_cast<const float*>(runtime_output.data.ptr);
    result.output.assign(values, values + runtime_output.data.shape.size);
    std::cout << "[model-" << model_name << "] profile=" << profile_name
              << " output_fnv1a64=" << std::hex
              << fixture_hash(UINT64_C(14695981039346656037),
                              result.output.data(),
                              result.output.size() * sizeof(float))
              << std::dec << std::endl;
    return result;
}

void verify_model(const char* test_id, const char* model_name,
                  uint64_t parameter_count, Graph& graph,
                  Value_t& runtime_input) {
    std::cout << "[model-" << test_id << "] architecture=" << model_name
              << " parameters=" << parameter_count
              << " parameter_mib="
              << static_cast<double>(parameter_count * sizeof(float)) /
                     (1024.0 * 1024.0)
              << " input=1x3x64x64" << std::endl;
    std::cout << "[model-" << test_id << "] input_fnv1a64=" << std::hex
              << fixture_hash(UINT64_C(14695981039346656037),
                              runtime_input.data.ptr,
                              runtime_input.data.shape.size *
                                  runtime_input.data.getTypeSize())
              << std::dec << std::endl;
    const ModelResult reference = run_profile(
        test_id, graph, runtime_input,
        image::ModelImagePlanProfile::REFERENCE, "REFERENCE");
    const ModelResult dynamic = run_profile(
        test_id, graph, runtime_input,
        image::ModelImagePlanProfile::DYNAMIC_DATA, "DYNAMIC_DATA");

    const auto compare = [&](const std::vector<float>& actual,
                             const char* profile_name) {
        EXIT_ERROR_CHECK_NE(reference.output.size(), actual.size(),
                            "representative model output size mismatch");
        float max_diff = 0.0f;
        float max_reference = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i) {
            max_diff = std::max(max_diff,
                std::fabs(reference.output[i] - actual[i]));
            max_reference = std::max(max_reference,
                std::fabs(reference.output[i]));
        }
        const float relative_diff = max_diff / std::max(max_reference, 1.0f);
        std::cout << "[model-" << test_id << "] profile=" << profile_name
                  << " max_abs_diff=" << max_diff
                  << " max_relative_diff=" << relative_diff << std::endl;
        EXIT_ERROR_CHECK_EQ(true,
                            max_diff > 1.0e-2f && relative_diff > 1.0e-5f,
                            "representative model output mismatch");
    };
    compare(dynamic.output, "DYNAMIC_DATA");
    for (const uint32_t slots : {1U, 2U, 4U}) {
        const std::string profile_name =
            "PARALLEL_" + std::to_string(slots);
        const ModelResult parallel = run_profile(
            test_id, graph, runtime_input,
            image::ModelImagePlanProfile::PARALLEL,
            profile_name.c_str(), slots);
        compare(parallel.output, profile_name.c_str());
    }
    std::cout << "[model-" << test_id << "] passed" << std::endl;
}

void initialize_runtime_input(Value_t& input, uint32_t seed) {
    input.alloc();
    fill_random(input.data.ptr, input.data.dtype, input.data.shape.size, seed);
}

} // namespace

void run_model_001_vgg_tiny() {
    ModelBuilder b;
    Value_t input({1, 3, 64, 64});
    Value_t* value = &input;
    UINT channels = 3;
    for (UINT out : {16U, 32U, 64U}) {
        for (UINT i = 0; i < 2; ++i) {
            Layer& layer = b.conv_bn_relu(*value, channels, out);
            value = &layer.output();
            channels = out;
        }
        if (out != 64U) {
            Layer& layer = b.max_pool(*value);
            value = &layer.output();
        }
    }
    Layer& pooled = b.adaptive_avg(*value, 4);
    Layer& flat = b.flatten(pooled.output());
    Layer& fc1 = b.linear(flat.output(), 64 * 4 * 4, 256);
    Layer& activation = b.relu(fc1.output());
    Layer& logits = b.linear(activation.output(), 256, kClasses);
    b.assign_tee();
    Graph graph({GraphInputSlot("image", input)},
                {GraphOutputSlot("logits", logits.output())});
    Value_t runtime_input({1, 3, 64, 64});
    initialize_runtime_input(runtime_input, UINT32_C(0x65000101));
    verify_model("001", "VGG-Tiny", UINT64_C(360852), graph, runtime_input);
}

void run_model_002_mobilenet_v1_s() {
    ModelBuilder b;
    Value_t input({1, 3, 64, 64});
    Layer& stem = b.conv_bn_relu(input, 3, 32, 3, 2, 1);
    Value_t* value = &stem.output();
    UINT channels = 32;
    const UINT stage_channels[] = {32, 48, 64, 128, 192, 320, 640};
    const UINT repeats[] = {1, 2, 3, 4, 3, 3, 1};
    const UINT first_strides[] = {1, 1, 2, 2, 1, 2, 1};
    for (UINT stage = 0; stage < 7; ++stage) {
        for (UINT repeat = 0; repeat < repeats[stage]; ++repeat) {
            const UINT stride = repeat == 0 ? first_strides[stage] : 1;
            Layer& depthwise = b.conv_bn_relu(
                *value, channels, channels, 3, stride, 1, channels);
            Layer& pointwise = b.conv_bn_relu(
                depthwise.output(), channels, stage_channels[stage], 1, 1, 0);
            value = &pointwise.output();
            channels = stage_channels[stage];
        }
    }
    Layer& pooled = b.adaptive_avg(*value, 1);
    Layer& flat = b.flatten(pooled.output());
    Layer& logits = b.linear(flat.output(), 640, kClasses);
    b.assign_tee();
    Graph graph({GraphInputSlot("image", input)},
                {GraphOutputSlot("logits", logits.output())});
    Value_t runtime_input({1, 3, 64, 64});
    initialize_runtime_input(runtime_input, UINT32_C(0x65000201));
    verify_model("002", "MobileNetV1-S", UINT64_C(751140), graph,
                 runtime_input);
}

void run_model_003_resnet18_s() {
    ModelBuilder b;
    Value_t input({1, 3, 64, 64});
    Layer& stem = b.conv_bn_relu(input, 3, 32, 3, 1, 1);
    Value_t* value = &stem.output();
    UINT channels = 32;
    for (UINT out : {32U, 64U, 128U, 256U}) {
        for (UINT block = 0; block < 2; ++block) {
            const UINT stride = block == 0 && channels != out ? 2 : 1;
            Value_t* residual = value;
            Layer& c1 = b.conv_bn_relu(*value, channels, out, 3, stride, 1);
            Layer& c2 = b.conv(c1.output(), out, out);
            Layer& n2 = b.bn(c2.output(), out);
            if (channels != out) {
                Layer& projection = b.conv(*residual, channels, out, 1,
                                           stride, 0);
                Layer& projection_bn = b.bn(projection.output(), out);
                residual = &projection_bn.output();
            }
            Layer& sum = b.add(n2.output(), *residual);
            Layer& activation = b.relu(sum.output());
            value = &activation.output();
            channels = out;
        }
    }
    Layer& pooled = b.adaptive_avg(*value, 1);
    Layer& flat = b.flatten(pooled.output());
    Layer& logits = b.linear(flat.output(), 256, kClasses);
    b.assign_tee();
    Graph graph({GraphInputSlot("image", input)},
                {GraphOutputSlot("logits", logits.output())});
    Value_t runtime_input({1, 3, 64, 64});
    initialize_runtime_input(runtime_input, UINT32_C(0x65000301));
    verify_model("003", "ResNet18-S", UINT64_C(2825540), graph,
                 runtime_input);
}

void run_model_004_densenet121_s() {
    ModelBuilder b;
    Value_t input({1, 3, 64, 64});
    Layer& stem = b.conv_bn_relu(input, 3, 64, 7, 2, 3);
    Layer& stem_pool = b.max_pool(stem.output(), 3, 2, 1);
    Value_t* value = &stem_pool.output();
    UINT channels = 64;
    const UINT blocks[] = {6, 12, 24, 16};
    for (UINT block = 0; block < 4; ++block) {
        for (UINT layer = 0; layer < blocks[block]; ++layer) {
            Layer& n1 = b.bn(*value, channels);
            Layer& r1 = b.relu(n1.output());
            Layer& bottleneck = b.conv(r1.output(), channels, 128, 1, 1, 0);
            Layer& n2 = b.bn(bottleneck.output(), 128);
            Layer& r2 = b.relu(n2.output());
            Layer& feature = b.conv(r2.output(), 128, 32);
            Layer& merged = b.concat(*value, feature.output());
            value = &merged.output();
            channels += 32;
        }
        if (block != 3) {
            Layer& norm = b.bn(*value, channels);
            Layer& activation = b.relu(norm.output());
            const UINT compressed = channels / 2;
            Layer& projection = b.conv(activation.output(), channels,
                                       compressed, 1, 1, 0);
            Layer& pooled = b.avg_pool(projection.output());
            value = &pooled.output();
            channels = compressed;
        }
    }
    Layer& norm = b.bn(*value, channels);
    Layer& activation = b.relu(norm.output());
    Layer& pooled = b.adaptive_avg(activation.output(), 1);
    Layer& flat = b.flatten(pooled.output());
    Layer& logits = b.linear(flat.output(), channels, kClasses);
    b.assign_tee();
    Graph graph({GraphInputSlot("image", input)},
                {GraphOutputSlot("logits", logits.output())});
    Value_t runtime_input({1, 3, 64, 64});
    initialize_runtime_input(runtime_input, UINT32_C(0x65000401));
    verify_model("004", "DenseNet121-S", UINT64_C(7139748), graph,
                 runtime_input);
}

} // namespace confinfer_demo
