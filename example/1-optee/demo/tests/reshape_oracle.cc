#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
#include <cstdio>
#include <sys/wait.h>
#include <unistd.h>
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
void check_rejections() {
    for (UINT bad = 0; bad < 4; ++bad) {
        const pid_t child = fork();
        EXIT_ERROR_CHECK_EQ(-1, child, "Reshape rejection fork failed");
        if (child == 0) {
            std::freopen("/dev/null", "w", stderr);
            Value_t input({1, 6});
            const std::vector<UINT> shape = bad == 0 ? std::vector<UINT>{} :
                bad == 1 ? std::vector<UINT>{0, 6} :
                bad == 2 ? std::vector<UINT>{2, 4} :
                           std::vector<UINT>{UINT32_MAX, 2};
            Reshape op(shape);
            op(input);
            _exit(0);
        }
        int status = 0;
        EXIT_ERROR_CHECK_NE(child, waitpid(child, &status, 0), "Reshape rejection wait failed");
        EXIT_ERROR_CHECK_EQ(false, WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE,
                            "Invalid reshape was not rejected cleanly");
    }
    std::cout << "[reshape-202] invalid_shapes=4 rejected" << std::endl;
}

void run_cases(const std::vector<std::vector<UINT>>& shapes) {
    using Profile = image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[] = {
        {Profile::REFERENCE, "REFERENCE", 1},
        {Profile::DYNAMIC_DATA, "DYNAMIC_DATA", 1},
        {Profile::PARALLEL, "PARALLEL_1", 1},
        {Profile::PARALLEL, "PARALLEL_2", 2},
        {Profile::PARALLEL, "PARALLEL_4", 4},
    };
    ReLU relu(false);
    std::vector<std::unique_ptr<Reshape>> ops;
    std::vector<std::unique_ptr<Value_t>> symbols, inputs;
    std::vector<Value_t*> input_ptrs;
    std::vector<UINT> counts;
    Graph graph;
    for (size_t c = 0; c < shapes.size(); ++c) {
        UINT count = 1;
        for (UINT d : shapes[c]) count *= d;
        counts.push_back(count);
        symbols.emplace_back(new Value_t({1, count}));
        inputs.emplace_back(new Value_t({1, count}));
        inputs.back()->alloc();
        input_ptrs.push_back(inputs.back().get());
        ops.emplace_back(new Reshape(shapes[c]));
        auto& first = (*ops.back())(*symbols.back());
        ops.emplace_back(new Reshape({1, count}));
        auto& second = (*ops.back())(first.output());
        auto& positive = relu(first.output());
        first.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        second.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        positive.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        graph.addInput("input_" + std::to_string(c), *symbols.back());
        graph.addOutput("view_" + std::to_string(c), first.output());
        graph.addOutput("chain_" + std::to_string(c), second.output());
        graph.addOutput("branch_" + std::to_string(c), positive.output());
    }
    graph.build();
    auto* tee = dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr, tee, "TEE backend missing");
    for (const auto& cfg : configs) {
        tee->setImagePlanProfile(cfg.profile);
        tee->setParallelWorkerCount(cfg.slots);
        Network network(graph);
        network.prepare();
        validate_all_tee_plan(network);
        image::ModelImagePlanner planner;
        const auto plan = planner.makePlan(network.partGraph().parts(), cfg.profile, {}, 0, cfg.slots);
        size_t aliases = 0;
        for (const auto& part : network.partGraph().parts()) {
            const auto* pp = plan.findPartition(part.id());
            if (pp) aliases += pp->value_aliases.size();
        }
        EXIT_ERROR_CHECK_NE(cfg.profile == Profile::REFERENCE ? 0U : 2U * shapes.size(),
                            aliases, "Reshape alias path missing");
        for (UINT pass = 0; pass < 2; ++pass) {
            for (size_t c = 0; c < counts.size(); ++c) {
                auto* src = static_cast<float*>(inputs[c]->data.ptr);
                for (UINT i = 0; i < counts[c]; ++i)
                    src[i] = float(int(i % 4093) - 2046 + int(pass) * 17);
            }
            std::vector<std::unique_ptr<Value_t>> outputs;
            std::vector<Value_t*> output_ptrs;
            for (size_t i = 0; i < shapes.size() * 3; ++i) {
                outputs.emplace_back(new Value_t());
                output_ptrs.push_back(outputs.back().get());
            }
            const auto begin = std::chrono::steady_clock::now();
            network.run(input_ptrs, output_ptrs);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            for (size_t c = 0; c < shapes.size(); ++c) {
                for (size_t branch = 0; branch < 3; ++branch) {
                    const auto& out = *outputs[c * 3 + branch];
                    const auto& expected_shape = branch == 1 ?
                        std::vector<UINT>{1, counts[c]} : shapes[c];
                    EXIT_ERROR_CHECK_NE(expected_shape.size(), out.data.shape.ndim, "Reshape rank mismatch");
                    for (size_t d = 0; d < expected_shape.size(); ++d)
                        EXIT_ERROR_CHECK_NE(expected_shape[d], out.data.shape.dims[d], "Reshape dimension mismatch");
                    EXIT_ERROR_CHECK_NE(counts[c], out.data.shape.size, "Reshape count mismatch");
                    const auto* actual = static_cast<const float*>(out.data.ptr);
                    const auto* src = static_cast<const float*>(inputs[c]->data.ptr);
                    EXIT_ERROR_CHECK_EQ(nullptr, actual, "Reshape output missing");
                    for (UINT i = 0; i < counts[c]; ++i)
                        EXIT_ERROR_CHECK_NE(branch == 2 ? std::max(0.0f, src[i]) : src[i],
                                            actual[i], "Reshape order/alias mismatch");
                }
            }
            std::cout << "[reshape-202] profile=" << cfg.name << " pass=" << pass
                      << " shapes=" << shapes.size() << " aliases=" << aliases << " max_abs_diff=0 mean_ms=" << ms
                      << " passed" << std::endl;
        }
    }
}
}

void run_reshape_oracle() {
    check_rejections();
    run_cases({{1}, {1, 3, 197, 64}, {1, 196, 192}, {1, 2, 3, 1, 5, 7}});
    run_cases({{1, 197, 768}});
    std::cout << "[reshape-202] passed" << std::endl;
}
}
