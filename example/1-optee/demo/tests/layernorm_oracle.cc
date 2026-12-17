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
void check_layernorm(UINT features, bool affine, bool suffix2) {
    const UINT rows = 7;
    const float eps = 1e-6f;
    Value_t symbol({rows, 1, features}), input({rows, 1, features}); input.alloc();
    LayerNorm norm(suffix2 ? std::vector<UINT>{1, features} : std::vector<UINT>{features}, eps, affine);
    auto& layer = norm(symbol);
    layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    if (affine) {
        float* gamma = static_cast<float*>(layer.param(ParamRole::WEIGHT)->ptr);
        float* beta = static_cast<float*>(layer.param(ParamRole::BIAS)->ptr);
        for (UINT i = 0; i < features; ++i) {
            gamma[i] = 0.75f + float(i % 9) / 32.0f;
            beta[i] = float(int(i % 7) - 3) / 16.0f;
        }
    }
    Graph graph({{"input", symbol}}, {{"output", layer.output()}});
    using Profile = image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[] = {{Profile::REFERENCE,"REFERENCE",1},
        {Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},{Profile::PARALLEL,"PARALLEL_1",1},
        {Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    auto* tee = dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr, tee, "LayerNorm TEE backend missing");
    for (const auto& cfg : configs) {
        tee->setImagePlanProfile(cfg.profile); tee->setParallelWorkerCount(cfg.slots);
        Network network(graph); network.prepare(); validate_all_tee_plan(network);
        image::ModelImagePlanner planner;
        auto plan = planner.makePlan(network.partGraph().parts(), cfg.profile, {}, 0, cfg.slots);
        UINT kernels = 0;
        for (const auto& part : network.partGraph().parts()) {
            const auto* pp = plan.findPartition(part.id()); if (!pp) continue;
            for (const auto& unit : pp->units)
                if (pp->kernel_configs.at(unit.kernel_config_id).kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16) ++kernels;
        }
        EXIT_ERROR_CHECK_NE(cfg.profile == Profile::REFERENCE ? 0U : 1U, kernels, "LayerNorm kernel missing");
        for (UINT pass = 0; pass < 2; ++pass) {
            float* x = static_cast<float*>(input.data.ptr);
            for (UINT row = 0; row < rows; ++row) for (UINT col = 0; col < features; ++col) {
                float delta = float((col / 2 + pass) % 7 + 1) * (col % 2 ? -1.0f : 1.0f);
                if ((features & 1U) && col == features - 1) delta = 0;
                float value = delta / 8.0f;
                if (row == 0) value = pass ? -4096.0f : 4096.0f;
                if (row == 1) value = 4096.0f + delta;
                if (row == 2) value = -4096.0f + delta;
                if (row == 3) value = 64.0f + delta / 16.0f;
                if (row == 4) value = delta / 8192.0f;
                if (row == 5) value = delta * 128.0f;
                x[row * features + col] = value;
            }
            Value_t output; network.run({&input}, {&output});
            EXIT_ERROR_CHECK_NE(rows * features, output.data.shape.size, "LayerNorm output shape");
            const float* y = static_cast<const float*>(output.data.ptr);
            EXIT_ERROR_CHECK_EQ(nullptr, y, "LayerNorm output missing");
            double max_abs = 0;
            for (UINT row = 0; row < rows; ++row) {
                double mean = 0, variance = 0;
                for (UINT col = 0; col < features; ++col) mean += x[row * features + col];
                mean /= features;
                for (UINT col = 0; col < features; ++col) {
                    double d = double(x[row * features + col]) - mean;
                    variance += d * d;
                }
                variance /= features;
                for (UINT col = 0; col < features; ++col) {
                    double expected = (double(x[row * features + col]) - mean) / std::sqrt(variance + double(eps));
                    if (affine) expected = expected * (0.75 + double(col % 9) / 32.0) + double(int(col % 7) - 3) / 16.0;
                    float value = y[row * features + col];
                    double diff = std::fabs(value - expected); max_abs = std::max(max_abs, diff);
                    if (!std::isfinite(value) || diff > 3e-6 + 3e-5 * std::fabs(expected)) {
                        std::cerr << "LayerNorm mismatch features=" << features << " row=" << row
                                  << " col=" << col << " profile=" << cfg.name << " actual=" << value
                                  << " expected=" << expected << std::endl;
                        EXIT_ERROR_CHECK_EQ(true, true, "LayerNorm independent double oracle mismatch");
                    }
                }
            }
            std::cout << "[layernorm-211] features=" << features << " affine=" << affine
                      << " suffix2=" << suffix2 << " profile=" << cfg.name
                      << " pass=" << pass << " max_abs_diff=" << max_abs << " passed" << std::endl;
        }
    }
}
}
void run_layernorm_oracle() {
    for (UINT features : {1U,2U,3U,4U,7U,8U,15U,16U,17U,31U,32U,33U,192U,197U,257U,768U})
        check_layernorm(features, true, false);
    check_layernorm(192, false, false);
    check_layernorm(192, true, true);
    std::cout << "[layernorm-211] passed" << std::endl;
}
}
