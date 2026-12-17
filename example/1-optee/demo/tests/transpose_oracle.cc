#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <vector>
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
struct Case { std::vector<UINT> shape, perm; };

void check_rejections() {
    for (UINT bad = 0; bad < 5; ++bad) {
        pid_t child = fork();
        EXIT_ERROR_CHECK_EQ(-1, child, "Transpose rejection fork failed");
        if (!child) {
            std::freopen("/dev/null", "w", stderr);
            Value_t input({2, 3});
            std::vector<UINT> perm = bad == 0 ? std::vector<UINT>{} :
                bad == 1 ? std::vector<UINT>{0, 0} :
                bad == 2 ? std::vector<UINT>{0, 2} :
                bad == 3 ? std::vector<UINT>{0} : std::vector<UINT>{1, 0};
            if (bad == 4) input.data.shape.dims[0] = UINT32_MAX;
            Transpose op(perm); op(input); _exit(0);
        }
        int status = 0;
        EXIT_ERROR_CHECK_NE(child, waitpid(child, &status, 0), "Transpose rejection wait failed");
        EXIT_ERROR_CHECK_EQ(false, WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE,
                            "Transpose invalid shape not rejected cleanly");
    }
    std::cout << "[transpose-203] invalid_shapes=5 rejected" << std::endl;
}

void run_cases(UINT group, const std::vector<Case>& cases) {
    using Profile = image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[] = {
        {Profile::REFERENCE, "REFERENCE", 1}, {Profile::DYNAMIC_DATA, "DYNAMIC_DATA", 1},
        {Profile::PARALLEL, "PARALLEL_1", 1}, {Profile::PARALLEL, "PARALLEL_2", 2},
        {Profile::PARALLEL, "PARALLEL_4", 4},
    };
    ReLU relu(false);
    std::vector<std::unique_ptr<Transpose>> ops;
    std::vector<std::unique_ptr<Value_t>> symbols, inputs;
    std::vector<Value_t*> input_ptrs;
    std::vector<UINT> counts;
    Graph graph;
    for (size_t c = 0; c < cases.size(); ++c) {
        const auto& spec = cases[c];
        symbols.emplace_back(new Value_t()); inputs.emplace_back(new Value_t());
        auto& shape = symbols.back()->data.shape;
        shape.ndim = spec.shape.size(); shape.size = 1;
        for (UINT d = 0; d < shape.ndim; ++d) {
            shape.dims[d] = spec.shape[d]; shape.size *= spec.shape[d];
        }
        inputs.back()->copyDescFrom(*symbols.back()); inputs.back()->alloc();
        input_ptrs.push_back(inputs.back().get()); counts.push_back(shape.size);
        std::vector<UINT> inverse(spec.perm.size());
        for (UINT d = 0; d < inverse.size(); ++d) inverse[spec.perm[d]] = d;
        ops.emplace_back(new Transpose(spec.perm));
        auto& first = (*ops.back())(*symbols.back());
        ops.emplace_back(new Transpose(inverse));
        auto& second = (*ops.back())(first.output());
        auto& positive = relu(first.output());
        first.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        second.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        positive.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        graph.addInput("input_" + std::to_string(c), *symbols.back());
        graph.addOutput("transposed_" + std::to_string(c), first.output());
        graph.addOutput("inverse_" + std::to_string(c), second.output());
        graph.addOutput("branch_" + std::to_string(c), positive.output());
    }
    graph.build();
    auto* tee = dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr, tee, "TEE backend missing");
    for (const auto& cfg : configs) {
        tee->setImagePlanProfile(cfg.profile); tee->setParallelWorkerCount(cfg.slots);
        Network network(graph); network.prepare(); validate_all_tee_plan(network);
        image::ModelImagePlanner planner;
        auto plan = planner.makePlan(network.partGraph().parts(), cfg.profile, {}, 0, cfg.slots);
        UINT paths[3] = {0};
        for (const auto& part : network.partGraph().parts()) {
            const auto* pp = plan.findPartition(part.id());
            if (!pp) continue;
            for (const auto& unit : pp->units) {
                UINT id = pp->kernel_configs.at(unit.kernel_config_id).kernel_id;
                if (id >= CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON &&
                    id <= CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY)
                    ++paths[id - CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON];
            }
        }
        EXIT_ERROR_CHECK_NE(cfg.profile == Profile::REFERENCE ? 0U : cases.size() * 2U,
                            paths[0] + paths[1] + paths[2], "Transpose optimized path missing");
        for (UINT pass = 0; pass < 2; ++pass) {
            for (size_t c = 0; c < cases.size(); ++c) {
                auto* src = static_cast<float*>(inputs[c]->data.ptr);
                for (UINT i = 0; i < counts[c]; ++i) src[i] = float(int(i % 4093) - 2046 + int(pass) * 17);
            }
            std::vector<std::unique_ptr<Value_t>> outputs;
            std::vector<Value_t*> output_ptrs;
            for (size_t i = 0; i < cases.size() * 3; ++i) {
                outputs.emplace_back(new Value_t()); output_ptrs.push_back(outputs.back().get());
            }
            auto begin = std::chrono::steady_clock::now();
            network.run(input_ptrs, output_ptrs);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            for (size_t c = 0; c < cases.size(); ++c) {
                const auto& spec = cases[c];
                std::vector<UINT> transposed(spec.shape.size()), strides(spec.shape.size());
                UINT step = 1;
                for (UINT d = spec.shape.size(); d-- > 0;) { strides[d] = step; step *= spec.shape[d]; }
                for (UINT d = 0; d < spec.shape.size(); ++d) transposed[d] = spec.shape[spec.perm[d]];
                const auto* src = static_cast<const float*>(inputs[c]->data.ptr);
                for (UINT branch = 0; branch < 3; ++branch) {
                    const auto& expected_shape = branch == 1 ? spec.shape : transposed;
                    const auto& out = *outputs[c * 3 + branch];
                    EXIT_ERROR_CHECK_NE(expected_shape.size(), out.data.shape.ndim, "Transpose output rank");
                    for (UINT d = 0; d < expected_shape.size(); ++d)
                        EXIT_ERROR_CHECK_NE(expected_shape[d], out.data.shape.dims[d], "Transpose output shape");
                    EXIT_ERROR_CHECK_NE(counts[c], out.data.shape.size, "Transpose output count");
                    const auto* data = static_cast<const float*>(out.data.ptr);
                    EXIT_ERROR_CHECK_EQ(nullptr, data, "Transpose output missing");
                    for (UINT i = 0; i < counts[c]; ++i) {
                        UINT offset = i;
                        if (branch != 1) {
                            UINT remaining = i; offset = 0;
                            for (UINT d = transposed.size(); d-- > 0;) {
                                offset += remaining % transposed[d] * strides[spec.perm[d]];
                                remaining /= transposed[d];
                            }
                        }
                        float expected = branch == 2 ? std::max(0.0f, src[offset]) : src[offset];
                        EXIT_ERROR_CHECK_NE(expected, data[i], "Transpose ordering mismatch");
                    }
                }
            }
            std::cout << "[transpose-203] group=" << group << " profile=" << cfg.name << " pass=" << pass
                      << " shapes=" << cases.size() << " x32=" << paths[0] << " blocks=" << paths[1]
                      << " copies=" << paths[2] << " max_abs_diff=0 mean_ms=" << ms << " passed" << std::endl;
        }
    }
}
}
void run_transpose_oracle() {
    check_rejections();
    run_cases(0, {{{1}, {0}}, {{1,1,1}, {2,0,1}}, {{3,5}, {1,0}}, {{33,35}, {1,0}},
                  {{2,3,4}, {2,0,1}}, {{2,3,4,5}, {3,1,0,2}},
                  {{1,2,3,1,5,7}, {5,2,0,4,1,3}}, {{2,2,2,2,2}, {4,2,0,3,1}}});
    run_cases(1, {{{1,197,3,64}, {0,2,1,3}}});
    run_cases(2, {{{1,3,197,64}, {0,1,3,2}}});
    run_cases(3, {{{1,3,197,64}, {0,2,1,3}}});
    run_cases(4, {{{1,192,14,14}, {0,2,3,1}}});
    run_cases(5, {{{1,197,3,3,64}, {2,0,3,1,4}}});
    std::cout << "[transpose-203] passed" << std::endl;
}
}
