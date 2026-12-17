#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>
#include <bridges/ExecBridge_TEE.h>
#include <core/Network.h>
#include <core/PartitionBuilder.h>
#include <image/ModelImage.h>
#include <ops.h>
#include <trustinfer.h>
#include "test_support.h"

using namespace Kernel;
using namespace Kernel::core;
namespace confinfer_demo {
namespace {
using Profile = image::ModelImagePlanProfile;
struct Config { Profile profile; const char* name; UINT slots; };
const Config profiles[] = {{Profile::REFERENCE,"REFERENCE",1},
    {Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1}, {Profile::PARALLEL,"PARALLEL_1",1},
    {Profile::PARALLEL,"PARALLEL_2",2}, {Profile::PARALLEL,"PARALLEL_4",4}};
float weight(UINT n, UINT k, UINT width, UINT outputs) {
    return float(int((n*17+k*13)%31)-15)/(8.0f*width) +
           (width==outputs && n==k ? 0.75f : 0.0f);
}
float bias(UINT n) { return float(int(n%19)-9)/64.0f; }
void run_case(UINT group, UINT k, UINT n, UINT steps, bool chain, bool has_bias) {
    Linear linear(k,n,has_bias); ReLU relu(false);
    std::vector<std::unique_ptr<Value_t>> symbols, inputs;
    std::vector<Value_t*> input_ptrs;
    std::vector<Layer*> layers;
    std::vector<UINT> rows;
    Graph graph;
    for (UINT step=0;step<steps;++step) {
        if (!chain || !step) {
            UINT m=chain ? 1U : (step==0 ? 1U : step*4U+1U);
            symbols.emplace_back(new Value_t({m,k})); inputs.emplace_back(new Value_t({m,k}));
            inputs.back()->alloc(); input_ptrs.push_back(inputs.back().get());
            graph.addInput("input_"+std::to_string(step),*symbols.back());
        }
        auto& layer=linear(chain && step ? layers.back()->output() : *symbols.back());
        layer.setExecDomain(ExecutionDomain::ED_CPU_TEE); layers.push_back(&layer);
        rows.push_back(layer.output().data.shape.size/n);
        if (!chain && step+1==steps) {
            auto& activation=relu(layer.output());activation.setExecDomain(ExecutionDomain::ED_CPU_TEE);
            graph.addOutput("output_"+std::to_string(step),activation.output());
        } else graph.addOutput("output_"+std::to_string(step),layer.output());
    }
    graph.build();
    const UINT id=layers.front()->paramId(ParamRole::WEIGHT);
    for (auto* layer:layers) EXIT_ERROR_CHECK_NE(id,layer->paramId(ParamRole::WEIGHT),"Shared Linear logical ID mismatch");
    auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"TEE backend missing");
    for (const auto& cfg:profiles) {
        auto* weights=static_cast<float*>(layers.front()->param(ParamRole::WEIGHT)->ptr);
        auto* biases=has_bias ? static_cast<float*>(layers.front()->param(ParamRole::BIAS)->ptr) : nullptr;
        for (UINT j=0;j<n;++j) {
            if (biases) biases[j]=bias(j);
            for (UINT x=0;x<k;++x) weights[j*k+x]=weight(j,x,k,n);
        }
        if (cfg.profile==Profile::REFERENCE) {
            PartitionBuildOptions options;options.maxLayers=1;
            PartitionBuilder partitions;auto split=partitions.build(graph,options);
            image::ModelImageBuilder builder;
            auto split_image=builder.build(0xc0de1213U,split,Profile::DYNAMIC_DATA,0,0,1);
            for (UINT i=0;i<split_image.header()->param_desc_count;++i)
                if (split_image.paramDescs()[i].param_id==id)
                    EXIT_ERROR_CHECK_NE(((n+7)/8*8)*(k+1)*4U,split_image.paramDescs()[i].storage_size,
                                        "Compatible cross-partition Linear must share packed storage");
            std::cout<<"[shared-linear-213-boundary] group="<<group<<" cross_partition_shared_packed passed"<<std::endl;
        }
        tee->setImagePlanProfile(cfg.profile);tee->setParallelWorkerCount(cfg.slots);
        Network network(graph);network.prepare();validate_all_tee_plan(network);
        image::ModelImageBuilder builder;
        auto image=builder.build(0xc0de0213U,network.partGraph().parts(),cfg.profile,0,0,cfg.slots);
        EXIT_ERROR_CHECK_NE(has_bias ? 2U : 1U,image.header()->param_desc_count,"Shared Linear duplicate parameters");
        UINT matches=0,packed_bytes=0;
        for (UINT i=0;i<image.header()->param_desc_count;++i) if (image.paramDescs()[i].param_id==id) {
            ++matches;packed_bytes=image.paramDescs()[i].storage_size;
            EXIT_ERROR_CHECK_NE(cfg.profile==Profile::REFERENCE ? n*k*4U : ((n+7)/8*8)*(k+1)*4U,
                                packed_bytes,"Shared Linear storage size");
        }
        EXIT_ERROR_CHECK_NE(1U,matches,"Shared Linear resident weight missing");
        UINT hits=0;
        for (UINT i=0;i<image.header()->partition_count;++i) {
            const auto* base=image.partitionStatic(image.partitionTable()[i]);
            const auto* h=reinterpret_cast<const confinfer_partition_image_header_t*>(base);
            const auto* units=reinterpret_cast<const confinfer_model_image_execution_unit_t*>(base+h->execution_unit_off);
            const auto* configs=reinterpret_cast<const confinfer_model_image_kernel_config_t*>(base+h->kernel_config_off);
            for (UINT u=0;u<h->execution_unit_count;++u) {
                UINT kernel=configs[units[u].kernel_config_id].kernel_id;
                if (kernel==CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8 ||
                    kernel==CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8) ++hits;
            }
        }
        EXIT_ERROR_CHECK_NE(cfg.profile==Profile::REFERENCE ? 0U : steps,hits,"Shared Linear optimized consumers missing");
        std::fill(weights,weights+n*k,1000.0f);
        if (biases) std::fill(biases,biases+n,1000.0f);
        std::vector<std::unique_ptr<Value_t>> outputs;
        std::vector<Value_t*> output_ptrs;
        for (UINT s=0;s<steps;++s) { outputs.emplace_back(new Value_t());output_ptrs.push_back(outputs.back().get()); }
        for (UINT pass=0;pass<2;++pass) {
            std::vector<std::vector<double>> expected;
            for (UINT i=0;i<inputs.size();++i) {
                float* data=static_cast<float*>(inputs[i]->data.ptr);
                for (UINT x=0;x<inputs[i]->data.shape.size;++x) data[x]=float(int((x*7+i*11+pass*17)%101)-50)/64.0f;
            }
            for (UINT s=0;s<steps;++s) {
                std::vector<double> dst(rows[s]*n);
                const float* src=static_cast<const float*>(inputs[chain ? 0 : s]->data.ptr);
                for (UINT m=0;m<rows[s];++m) for (UINT j=0;j<n;++j) {
                    double sum=has_bias ? bias(j) : 0;
                    for (UINT x=0;x<k;++x) sum+=(chain && s ? expected.back()[m*k+x] : src[m*k+x])*double(weight(j,x,k,n));
                    dst[m*n+j]=!chain && s+1==steps ? std::max(0.0,sum) : sum;
                }
                expected.push_back(std::move(dst));
            }
            const auto start=std::chrono::steady_clock::now();
            network.run(input_ptrs,output_ptrs);
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            double max_abs=0;
            for (UINT s=0;s<steps;++s) {
                EXIT_ERROR_CHECK_NE(expected[s].size(),outputs[s]->data.shape.size,"Shared Linear output count");
                const float* actual=static_cast<const float*>(outputs[s]->data.ptr);
                for (UINT x=0;x<expected[s].size();++x) {
                    const double error=std::abs(double(actual[x])-expected[s][x]);max_abs=std::max(max_abs,error);
                    EXIT_ERROR_CHECK_EQ(false,std::isfinite(actual[x]) && error<=1e-5+1e-5*std::abs(expected[s][x]),"Shared Linear double mismatch");
                }
            }
            std::cout<<"[shared-linear-213] group="<<group<<" profile="<<cfg.name<<" pass="<<pass
                <<" consumers="<<steps<<" packed_hits="<<hits<<" weight_storage="<<packed_bytes
                <<" max_abs_diff="<<max_abs<<" run_ms="<<ms<<" passed"<<std::endl;
        }
    }
}
}
void run_shared_linear_oracle() {
    run_case(0,7,7,3,true,true);
    run_case(1,16,16,32,true,false);
    run_case(2,400,1150,2,false,true);
    run_case(3,1150,17,3,false,false);
    std::cout<<"[shared-linear-213] passed"<<std::endl;
}
}
