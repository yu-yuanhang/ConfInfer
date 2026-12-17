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
float parameter(UINT i) { return float(int(i % 127) - 63) / 64.0f; }
void run_case(UINT group, UINT batch, UINT tokens, UINT channels) {
    using Profile = image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[] = {
        {Profile::REFERENCE, "REFERENCE", 1}, {Profile::DYNAMIC_DATA, "DYNAMIC_DATA", 1},
        {Profile::PARALLEL, "PARALLEL_1", 1}, {Profile::PARALLEL, "PARALLEL_2", 2},
        {Profile::PARALLEL, "PARALLEL_4", 4},
    };
    const UINT width = tokens * channels;
    Value_t symbol({batch,tokens,channels}), input({batch,tokens,channels}); input.alloc();
    Reshape flatten({batch,width}), restore({batch,tokens,channels});
    BiasAdd position(width, -1);
    auto& flat = flatten(symbol);
    auto& first = position(flat.output());
    auto& second = position(first.output());
    auto& view1 = restore(first.output());
    auto& view2 = restore(second.output());
    for (Layer* l : {&flat,&first,&second,&view1,&view2})
        l->setExecDomain(ExecutionDomain::ED_CPU_TEE);
    EXIT_ERROR_CHECK_NE(first.paramId(ParamRole::BIAS), second.paramId(ParamRole::BIAS),
                        "Shared position parameter id mismatch");
    EXIT_ERROR_CHECK_NE(first.param(ParamRole::BIAS), second.param(ParamRole::BIAS),
                        "Shared position parameter storage mismatch");
    float* weights = static_cast<float*>(first.param(ParamRole::BIAS)->ptr);
    Graph graph({{"input",symbol}}, {{"once",view1.output()},{"twice",view2.output()}});
    auto* tee = dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr, tee, "TEE backend missing");
    for (const auto& cfg : configs) {
        for (UINT i = 0; i < width; ++i) weights[i] = parameter(i);
        tee->setImagePlanProfile(cfg.profile); tee->setParallelWorkerCount(cfg.slots);
        Network network(graph); network.prepare(); validate_all_tee_plan(network);
        image::ModelImageBuilder builder;
        auto packed = builder.build(0xc0de0206U, network.partGraph().parts(), cfg.profile, 0, 0, cfg.slots);
        EXIT_ERROR_CHECK_EQ(false, packed.valid(), "Position Image invalid");
        EXIT_ERROR_CHECK_NE(1U, packed.header()->param_desc_count, "Position parameter duplicated");
        const auto& desc = packed.paramDescs()[0];
        EXIT_ERROR_CHECK_NE(first.paramId(ParamRole::BIAS), desc.param_id, "Position Image parameter id");
        EXIT_ERROR_CHECK_NE(width * sizeof(float), desc.byte_size, "Position Image parameter bytes");
        EXIT_ERROR_CHECK_NE(desc.byte_size, desc.storage_size, "Position parameter unexpectedly packed");
        image::ModelImagePlanner planner;
        auto plan = planner.makePlan(network.partGraph().parts(), cfg.profile, {}, 0, cfg.slots);
        UINT aliases = 0, bias_paths = 0;
        for (const auto& part : network.partGraph().parts()) {
            const auto* pp = plan.findPartition(part.id());
            if (!pp) continue;
            aliases += pp->value_aliases.size();
            for (const auto& unit : pp->units)
                if (pp->kernel_configs.at(unit.kernel_config_id).kernel_id ==
                    CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8) ++bias_paths;
        }
        EXIT_ERROR_CHECK_NE(cfg.profile == Profile::REFERENCE ? 0U : 3U, aliases, "Position reshape copy in optimized path");
        EXIT_ERROR_CHECK_NE(cfg.profile == Profile::REFERENCE ? 0U : 2U, bias_paths, "Position optimized path missing");
        // Only the original CA fixture is changed; the loaded Image remains untouched.
        for (UINT i = 0; i < width; ++i) weights[i] = 1000.0f;
        for (UINT pass = 0; pass < 3; ++pass) {
            float* src = static_cast<float*>(input.data.ptr);
            for (UINT i = 0; i < input.data.shape.size; ++i)
                src[i] = float(int(i % 257) - 128 + int(pass) * 17) / 32.0f;
            Value_t once, twice;
            const auto begin = std::chrono::steady_clock::now();
            network.run({&input}, {&once,&twice});
            const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            UINT branch = 0;
            for (const Value_t* output : {&once,&twice}) {
                EXIT_ERROR_CHECK_NE(3U, output->data.shape.ndim, "Position output rank");
                EXIT_ERROR_CHECK_NE(batch, output->data.shape.dims[0], "Position output batch");
                EXIT_ERROR_CHECK_NE(tokens, output->data.shape.dims[1], "Position output tokens");
                EXIT_ERROR_CHECK_NE(channels, output->data.shape.dims[2], "Position output channels");
                EXIT_ERROR_CHECK_NE(input.data.shape.size, output->data.shape.size, "Position output elements");
                const float* actual = static_cast<const float*>(output->data.ptr);
                EXIT_ERROR_CHECK_EQ(nullptr, actual, "Position output missing");
                for (UINT i = 0; i < input.data.shape.size; ++i) {
                    float expected = src[i] + parameter(i % width);
                    if (branch) expected += parameter(i % width);
                    EXIT_ERROR_CHECK_EQ(false, std::isfinite(actual[i]), "Position nonfinite result");
                    EXIT_ERROR_CHECK_NE(expected, actual[i], "Position resident/shared/broadcast mismatch");
                }
                ++branch;
            }
            std::cout << "[parameter-206] group=" << group << " profile=" << cfg.name << " pass=" << pass
                      << " batch=" << batch << " tokens=" << tokens << " channels=" << channels
                      << " param_count=1 param_bytes=" << desc.byte_size << " aliases=" << aliases
                      << " bias_paths=" << bias_paths << " max_abs_diff=0 run_ms=" << ms << " passed" << std::endl;
        }
    }
}
}
void run_parameter_residency_oracle() {
    std::cout << "[parameter-206] begin" << std::endl;
    run_case(0, 1, 197, 192);
    run_case(1, 2, 197, 192);
    run_case(2, 2, 3, 7);
    run_case(3, 1, 1, 1);
    run_case(4, 2, 1, 4097);
    std::cout << "[parameter-206] passed" << std::endl;
}
}
