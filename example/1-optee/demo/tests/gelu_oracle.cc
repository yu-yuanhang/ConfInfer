#include <algorithm>
#include <chrono>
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
            if (k.kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8)
                continue;
            ++hits;
            EXIT_ERROR_CHECK_EQ(false, k.mr == 1 && k.nr == 8 && k.nc == 4096,
                                "GELU kernel configuration mismatch");
        }
    }
    EXIT_ERROR_CHECK_NE(config.profile == Profile::REFERENCE ? 0U : 1U, hits,
                        "GELU optimized path was not selected");
}

void run_cases() {
    const UINT counts[] = {1, 3, 4, 7, 8, 9, 4095, 4096, 4097, 197*768};
    constexpr size_t cases = sizeof(counts)/sizeof(counts[0]);
    GELU gelu(false);
    std::vector<std::unique_ptr<Value_t>> symbols, inputs;
    std::vector<Value_t*> input_ptrs;
    std::vector<std::vector<float>> reference(cases);
    Graph graph;
    UINT total = 0;
    const float boundaries[] = {0.0f, -0.0f, -8.0f, 8.0f, -5.1638284f,
        5.1638284f, -5.1158981f, 5.1158981f, -1.0f, 1.0f, -0.00001f, 0.00001f};
    for (size_t c = 0; c < cases; ++c) {
        const UINT count = counts[c];
        total += count;
        symbols.emplace_back(new Value_t({1, count}));
        inputs.emplace_back(new Value_t({1, count}));
        inputs.back()->alloc();
        input_ptrs.push_back(inputs.back().get());
        Layer& layer = gelu(*symbols.back());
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
            EXIT_ERROR_CHECK_EQ(nullptr, dst, "GELU output missing");
            EXIT_ERROR_CHECK_NE(count, outputs[c]->data.shape.size, "GELU size mismatch");
            double max_math = 0, max_ref = 0;
            for (UINT i = 0; i < count; ++i) {
                const double x = src[i];
                const double expected = 0.5*x*(1.0+std::erf(x/std::sqrt(2.0)));
                const double error = std::abs(dst[i]-expected);
                EXIT_ERROR_CHECK_EQ(false, std::isfinite(dst[i]) &&
                    error <= 2e-6+2e-6*std::abs(expected), "GELU erf oracle mismatch");
                max_math = std::max(max_math, error);
                if (!reference[c].empty()) {
                    const double delta = std::abs(double(dst[i])-reference[c][i]);
                    EXIT_ERROR_CHECK_EQ(false, delta <= 3e-6+3e-6*std::abs(reference[c][i]),
                                        "GELU reference mismatch");
                    max_ref = std::max(max_ref, delta);
                }
            }
            if (p.profile == Profile::REFERENCE) reference[c].assign(dst, dst+count);
            std::cout << "[gelu-201] elements=" << count << " profile=" << p.name
                      << " max_erf_abs=" << max_math
                      << " max_reference_abs=" << max_ref << " passed" << std::endl;
        }
        std::cout << "[gelu-201-perf] shapes=" << cases << " total_elements=" << total
                  << " profile=" << p.name << " mean_ms=" << ms
                  << " kernel=" << (p.profile == Profile::REFERENCE ?
                        CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE :
                        CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8)
                  << " passed" << std::endl;
    }
}
}

void run_gelu_oracle() {
    // All tail cases share one graph; no carrier lifecycle stress loop.
    run_cases();
    std::cout << "[gelu-201] passed" << std::endl;
}
}
