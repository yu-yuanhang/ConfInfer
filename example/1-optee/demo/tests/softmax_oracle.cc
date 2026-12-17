#include <algorithm>
#include <cmath>
#include <iostream>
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
void check_softmax(UINT channels) {
    const UINT rows = 7;
    Value_t symbol({rows, channels}), input({rows, channels}); input.alloc();
    Softmax softmax(-1); auto& layer = softmax(symbol);
    layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph({{"input", symbol}}, {{"output", layer.output()}});
    using Profile = image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[] = {{Profile::REFERENCE,"REFERENCE",1},
        {Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},{Profile::PARALLEL,"PARALLEL_1",1},
        {Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    auto* tee = dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr, tee, "Softmax TEE backend missing");
    for (const auto& cfg : configs) {
        tee->setImagePlanProfile(cfg.profile); tee->setParallelWorkerCount(cfg.slots);
        Network network(graph); network.prepare(); validate_all_tee_plan(network);
        image::ModelImagePlanner planner;
        auto plan = planner.makePlan(network.partGraph().parts(), cfg.profile, {}, 0, cfg.slots);
        UINT kernels = 0;
        for (const auto& part : network.partGraph().parts()) {
            const auto* pp = plan.findPartition(part.id()); if (!pp) continue;
            for (const auto& unit : pp->units)
                if (pp->kernel_configs.at(unit.kernel_config_id).kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA) ++kernels;
        }
        EXIT_ERROR_CHECK_NE(cfg.profile == Profile::REFERENCE ? 0U : 1U, kernels, "Softmax kernel missing");
        for (UINT pass = 0; pass < 3; ++pass) {
            float* x = static_cast<float*>(input.data.ptr);
            for (UINT row = 0; row < rows; ++row) for (UINT col = 0; col < channels; ++col) {
                float v = float(int((col * 37U + pass * 13U) % 101U) - 50) / 8.0f;
                if (row == 0) v = pass ? -13.0f : 9.0f;
                if (row == 1) v = col == (pass + channels / 2) % channels ? 80.0f : -80.0f;
                if (row == 2) v = -float((col + pass) % 4) * 87.5f;
                if (row == 3) v += 10000.0f;
                if (row == 4) v -= 10000.0f;
                if (row == 5) v = float(col) / float(channels) - float(pass);
                if (pass == 2 && col > row % channels) v = -INFINITY;
                x[row * channels + col] = v;
            }
            Value_t output; network.run({&input}, {&output});
            EXIT_ERROR_CHECK_NE(rows * channels, output.data.shape.size, "Softmax output shape");
            const float* y = static_cast<const float*>(output.data.ptr);
            EXIT_ERROR_CHECK_EQ(nullptr, y, "Softmax output missing");
            double max_abs = 0, max_sum_error = 0;
            for (UINT row = 0; row < rows; ++row) {
                double maximum = x[row * channels], sum = 0, actual_sum = 0;
                for (UINT col = 1; col < channels; ++col) maximum = std::max(maximum, double(x[row * channels + col]));
                for (UINT col = 0; col < channels; ++col) sum += std::exp(double(x[row * channels + col]) - maximum);
                for (UINT col = 0; col < channels; ++col) {
                    double expected = std::exp(double(x[row * channels + col]) - maximum) / sum;
                    float value = y[row * channels + col];
                    if (x[row * channels + col] == -INFINITY)
                        EXIT_ERROR_CHECK_NE(0.0f, value, "Softmax masked probability must be zero");
                    double diff = std::fabs(value - expected); max_abs = std::max(max_abs, diff); actual_sum += value;
                    if (!std::isfinite(value) || value < 0 || value > 1 || diff > 2e-7 + 2e-5 * expected)
                        EXIT_ERROR_CHECK_EQ(true, true, "Softmax independent double oracle mismatch");
                }
                max_sum_error = std::max(max_sum_error, std::fabs(actual_sum - 1));
                if (std::fabs(actual_sum - 1) > 2e-6)
                    EXIT_ERROR_CHECK_EQ(true, true, "Softmax row normalization mismatch");
            }
            std::cout << "[softmax-210] channels=" << channels << " profile=" << cfg.name
                      << " pass=" << pass << " max_abs_diff=" << max_abs
                      << " max_sum_error=" << max_sum_error << " passed" << std::endl;
        }
    }
}
}
void run_softmax_oracle() {
    for (UINT channels : {1U,2U,3U,4U,7U,8U,15U,16U,17U,31U,32U,33U,197U,257U}) check_softmax(channels);
    std::cout << "[softmax-210] passed" << std::endl;
}
}
