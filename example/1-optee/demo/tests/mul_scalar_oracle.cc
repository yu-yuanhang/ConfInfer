#include <algorithm>
#include <chrono>
#include <cmath>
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
void check_cpu() {
    Mul mul;
    Value_t input({7}), scale({1}); input.alloc(); scale.alloc();
    for (UINT i = 0; i < 7; ++i) static_cast<float*>(input.data.ptr)[i] = float(i) - 3.0f;
    *static_cast<float*>(scale.data.ptr) = -0.125f;
    auto& right = mul(input,scale); auto& left = mul(scale,input);
    backend::Backend_CPU_REE cpu;
    for (Layer* layer : {&right,&left}) {
        cpu.prepare(layer); cpu.execute(layer,nullptr);
        const float* out = static_cast<const float*>(layer->output().data.ptr);
        for (UINT i = 0; i < 7; ++i)
            EXIT_ERROR_CHECK_NE((float(i) - 3.0f) * -0.125f, out[i], "CPU Mul scalar mismatch");
    }
    std::cout << "[mulc-205] cpu passed" << std::endl;
}
void check_rejections() {
    for (UINT bad = 0; bad < 4; ++bad) {
        pid_t child = fork();
        EXIT_ERROR_CHECK_EQ(-1, child, "Mul rejection fork failed");
        if (!child) {
            std::freopen("/dev/null", "w", stderr);
            Value_t a({2,3}), b({1});
            if (bad == 0) { b.data.shape.ndim = 1; b.data.shape.size = 3; b.data.shape.dims[0] = 3; }
            if (bad == 1) a.data.shape.dims[1] = 0;
            if (bad == 2) a.data.shape.dims[1] = UINT32_MAX;
            if (bad == 3) b.data.shape.ndim = 0;
            Mul op; op(a,b); _exit(0);
        }
        int status = 0;
        EXIT_ERROR_CHECK_NE(child, waitpid(child, &status, 0), "Mul rejection wait failed");
        EXIT_ERROR_CHECK_EQ(false, WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE,
                            "Mul invalid shape not rejected cleanly");
    }
    std::cout << "[mulc-205] invalid_shapes=4 rejected" << std::endl;
}
void run_case(UINT group, const std::vector<UINT>& dims, UINT scalar_rank) {
    using Profile = image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[] = {
        {Profile::REFERENCE, "REFERENCE", 1}, {Profile::DYNAMIC_DATA, "DYNAMIC_DATA", 1},
        {Profile::PARALLEL, "PARALLEL_1", 1}, {Profile::PARALLEL, "PARALLEL_2", 2},
        {Profile::PARALLEL, "PARALLEL_4", 4},
    };
    Mul mul;
    Value_t symbol, scalar, input, factor;
    symbol.data.shape.ndim = dims.size(); symbol.data.shape.size = 1;
    for (UINT d = 0; d < dims.size(); ++d) {
        symbol.data.shape.dims[d] = dims[d]; symbol.data.shape.size *= dims[d];
    }
    scalar.data.shape.ndim = scalar_rank; scalar.data.shape.size = 1;
    for (UINT d = 0; d < scalar_rank; ++d) scalar.data.shape.dims[d] = 1;
    input.copyDescFrom(symbol); input.alloc(); factor.copyDescFrom(scalar); factor.alloc();
    auto& right = mul(symbol, scalar);
    auto& left = mul(scalar, symbol);
    auto& same = mul(right.output(), left.output());
    right.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    left.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    same.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph({{"input",symbol},{"scale",scalar}},
                {{"right",right.output()},{"left",left.output()},{"same",same.output()}});
    auto* tee = dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr, tee, "TEE backend missing");
    for (const auto& cfg : configs) {
        tee->setImagePlanProfile(cfg.profile); tee->setParallelWorkerCount(cfg.slots);
        Network network(graph); network.prepare(); validate_all_tee_plan(network);
        image::ModelImagePlanner planner;
        auto plan = planner.makePlan(network.partGraph().parts(), cfg.profile, {}, 0, cfg.slots);
        UINT scalar_paths = 0, same_paths = 0;
        for (const auto& part : network.partGraph().parts()) {
            const auto* pp = plan.findPartition(part.id());
            if (!pp) continue;
            for (const auto& unit : pp->units) {
                UINT id = pp->kernel_configs.at(unit.kernel_config_id).kernel_id;
                if (id == CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8) ++scalar_paths;
                if (id == CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8) ++same_paths;
            }
        }
        const bool ref = cfg.profile == Profile::REFERENCE;
        const bool singleton = symbol.data.shape.size == 1;
        EXIT_ERROR_CHECK_NE(ref || singleton ? 0U : 2U, scalar_paths, "Mul scalar path missing");
        EXIT_ERROR_CHECK_NE(ref ? 0U : (singleton ? 3U : 1U), same_paths, "Mul equal-shape path changed");
        for (UINT pass = 0; pass < 2; ++pass) {
            auto* src = static_cast<float*>(input.data.ptr);
            const float scale = pass ? -0.375f : 0.125f;
            *static_cast<float*>(factor.data.ptr) = scale;
            for (UINT i = 0; i < input.data.shape.size; ++i) src[i] = float(int(i % 257) - 128 + int(pass) * 3) / 32.0f;
            Value_t o0,o1,o2;
            auto begin = std::chrono::steady_clock::now();
            network.run({&input,&factor}, {&o0,&o1,&o2});
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            UINT branch = 0;
            for (const Value_t* out : {&o0,&o1,&o2}) {
                const UINT rank = std::max(UINT(dims.size()), scalar_rank);
                EXIT_ERROR_CHECK_NE(rank, out->data.shape.ndim, "Mul output rank");
                for (UINT d = 0; d < rank; ++d) {
                    const UINT expected = d < rank - dims.size() ? 1U : dims[d - (rank - dims.size())];
                    EXIT_ERROR_CHECK_NE(expected, out->data.shape.dims[d], "Mul output shape");
                }
                EXIT_ERROR_CHECK_NE(input.data.shape.size, out->data.shape.size, "Mul output size");
                const float* data = static_cast<const float*>(out->data.ptr);
                EXIT_ERROR_CHECK_EQ(nullptr, data, "Mul output missing");
                for (UINT i = 0; i < input.data.shape.size; ++i) {
                    const float scaled = src[i] * scale;
                    float expected = branch == 2 ? scaled * scaled : scaled;
                    EXIT_ERROR_CHECK_EQ(false, std::isfinite(data[i]), "Mul nonfinite result");
                    EXIT_ERROR_CHECK_NE(expected, data[i], "Mul scalar mismatch");
                }
                ++branch;
            }
            std::cout << "[mulc-205] group=" << group << " profile=" << cfg.name << " pass=" << pass
                      << " elements=" << input.data.shape.size << " scalar_paths=" << scalar_paths
                      << " max_abs_diff=0 run_ms=" << ms << " passed" << std::endl;
        }
    }
}
}
void run_mul_scalar_oracle() {
    check_cpu();
    check_rejections();
    run_case(0, {1}, 1);
    run_case(1, {3}, 1);
    run_case(2, {7}, 1);
    run_case(3, {9}, 3);
    run_case(4, {2,3,2,2,3,5}, 6);
    run_case(5, {4095}, 1);
    run_case(6, {4096}, 1);
    run_case(7, {4097}, 1);
    run_case(8, {1,3,197,197}, 1);
    run_case(9, {10}, 1);
    std::cout << "[mulc-205] passed" << std::endl;
}
}
