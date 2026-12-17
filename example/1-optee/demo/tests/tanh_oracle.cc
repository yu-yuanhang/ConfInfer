#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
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
using Profile = image::ModelImagePlanProfile;
struct Case { Profile profile; const char* name; UINT slots; };
const Case profiles[] = {
    {Profile::REFERENCE, "REFERENCE", 1},
    {Profile::DYNAMIC_DATA, "DYNAMIC_DATA", 1},
    {Profile::PARALLEL, "PARALLEL_1", 1},
    {Profile::PARALLEL, "PARALLEL_2", 2},
    {Profile::PARALLEL, "PARALLEL_4", 4},
};

void check_config(const Network& network, const Case& config) {
    image::ModelImagePlanner planner;
    const auto plan = planner.makePlan(network.partGraph().parts(),
                                       config.profile, {}, 0, config.slots);
    UINT hits = 0;
    for (const auto& part : network.partGraph().parts()) {
        const auto* p = plan.findPartition(part.id());
        if (!p) continue;
        for (const auto& k : p->kernel_configs) {
            if (k.kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16)
                continue;
            ++hits;
            EXIT_ERROR_CHECK_EQ(false, k.mr == 1 && k.nr == 16 && k.nc == 4096,
                                "Tanh kernel configuration mismatch");
        }
    }
    EXIT_ERROR_CHECK_NE(config.profile == Profile::REFERENCE ? 0U : 1U, hits,
                        "Tanh optimized path was not selected");
}

void run_cases() {
    const UINT counts[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 400, 1150, 4095, 4096, 4097, 65537};
    constexpr size_t cases = sizeof(counts)/sizeof(counts[0]);
    Tanh tanh(false);
    std::vector<std::unique_ptr<Value_t>> symbols, inputs;
    std::vector<Value_t*> input_ptrs;
    std::vector<std::vector<float>> reference(cases);
    Graph graph;
    UINT total = 0;
    const float boundaries[] = {0.0f, -0.0f, -8.0f, 8.0f,
        -7.9807181358f, 7.9807181358f, -7.8522667885f, 7.8522667885f,
        -1.0f, 1.0f, -0.00001f, 0.00001f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::max(), std::numeric_limits<float>::min(),
        -std::numeric_limits<float>::min()};
    for (size_t c = 0; c < cases; ++c) {
        const UINT count = counts[c];
        total += count;
        symbols.emplace_back(new Value_t({1, count}));
        inputs.emplace_back(new Value_t({1, count}));
        inputs.back()->alloc();
        input_ptrs.push_back(inputs.back().get());
        Layer& layer = tanh(*symbols.back());
        layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        graph.addInput("input_"+std::to_string(c), *symbols.back());
        graph.addOutput("output_"+std::to_string(c), layer.output());
        auto* src = static_cast<float*>(inputs.back()->data.ptr);
        for (UINT i = 0; i < count; ++i)
            src[i] = i < sizeof(boundaries)/sizeof(boundaries[0]) ? boundaries[i] :
                static_cast<float>(static_cast<int>((i*37U)%16001U)-8000)/1000.0f;
    }
    graph.build();
    auto* tee = dynamic_cast<backend::Backend_CPU_TEE*>(
        EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr, tee, "TEE backend missing");
    for (const auto& p : profiles) {
        tee->setImagePlanProfile(p.profile);
        tee->setParallelWorkerCount(p.slots);
        Network network(graph);
        std::vector<std::unique_ptr<Value_t>> outputs;
        std::vector<Value_t*> output_ptrs;
        for (size_t c = 0; c < cases; ++c) {
            outputs.emplace_back(new Value_t());
            output_ptrs.push_back(outputs.back().get());
        }
        network.prepare();
        validate_all_tee_plan(network);
        check_config(network, p);
        const auto begin = std::chrono::steady_clock::now();
        network.run(input_ptrs, output_ptrs);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now()-begin).count();
        for (size_t c = 0; c < cases; ++c) {
            const UINT count = counts[c];
            const auto* src = static_cast<const float*>(inputs[c]->data.ptr);
            const auto* dst = static_cast<const float*>(outputs[c]->data.ptr);
            EXIT_ERROR_CHECK_EQ(nullptr, dst, "Tanh output missing");
            EXIT_ERROR_CHECK_NE(count, outputs[c]->data.shape.size, "Tanh size mismatch");
            double max_math = 0, max_ref = 0;
            for (UINT i = 0; i < count; ++i) {
                const double x = src[i];
                if (std::isnan(x)) {
                    EXIT_ERROR_CHECK_EQ(false, std::isnan(dst[i]), "Tanh NaN propagation");
                    continue;
                }
                if (x == 0.0) {
                    EXIT_ERROR_CHECK_EQ(false, dst[i] == 0.0f && std::signbit(dst[i]) == std::signbit(src[i]),
                                        "Tanh signed zero mismatch");
                }
                const double expected = std::tanh(x);
                const double error = std::abs(dst[i]-expected);
                EXIT_ERROR_CHECK_EQ(false, std::isfinite(dst[i]) &&
                    error <= 5e-7+5e-7*std::abs(expected), "Tanh double oracle mismatch");
                max_math = std::max(max_math, error);
                if (!reference[c].empty()) {
                    const double delta = std::abs(double(dst[i])-reference[c][i]);
                    EXIT_ERROR_CHECK_EQ(false, delta <= 1e-6+1e-6*std::abs(reference[c][i]),
                                        "Tanh reference mismatch");
                    max_ref = std::max(max_ref, delta);
                }
            }
            if (p.profile == Profile::REFERENCE) reference[c].assign(dst, dst+count);
            std::cout << "[tanh-212] elements=" << count << " profile=" << p.name
                      << " max_tanh_abs=" << max_math
                      << " max_reference_abs=" << max_ref << " passed" << std::endl;
        }
        std::cout << "[tanh-212-perf] shapes=" << cases << " total_elements=" << total
                  << " profile=" << p.name << " mean_ms=" << ms
                  << " kernel=" << (p.profile == Profile::REFERENCE ?
                        CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE :
                        CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16)
                  << " passed" << std::endl;
    }
}
}

void run_tanh_oracle() {
    // All tail cases share one graph; no carrier lifecycle stress loop.
    run_cases();
    std::cout << "[tanh-212] passed" << std::endl;
}
}
