#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <utility>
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
uint64_t hash_bytes(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i=0; i<bytes; ++i) { h ^= p[i]; h *= UINT64_C(1099511628211); }
    return h;
}
float random_value(uint32_t& state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return float(int(state & 0xffffU) - 32768) / 32768.0f;
}
class DeiTGraph {
public:
    template<class T, class... Args> T& op(Args&&... args) {
        auto item = std::make_unique<T>(std::forward<Args>(args)...);
        T& ref = *item;
        operators.push_back(std::move(item));
        return ref;
    }
    Value_t& keep(Layer& layer) {
        layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
        layers.push_back(&layer);
        return layer.output();
    }
    Value_t& reshape(Value_t& x, std::vector<UINT> shape) {
        return keep(op<Reshape>(shape)(x));
    }
    Value_t& transpose(Value_t& x, std::vector<UINT> perm) {
        return keep(op<Transpose>(perm)(x));
    }
    Value_t& slice(Value_t& x, std::vector<UINT> begin, std::vector<UINT> size) {
        return keep(op<Slice>(begin,size)(x));
    }
    Value_t& linear(Value_t& x, UINT in, UINT out) {
        return keep(op<Linear>(in,out,true)(x));
    }
    Value_t& norm(Value_t& x) {
        return keep(op<LayerNorm>(std::vector<UINT>{192},1e-12f,true)(x));
    }
    Value_t& block(Value_t& input, Value_t& scale) {
        auto& normalized = norm(input);
        auto& qkv = linear(normalized,192,576);
        auto& qs = slice(qkv,{0,0,0},{1,197,192});
        auto& ks = slice(qkv,{0,0,192},{1,197,192});
        auto& vs = slice(qkv,{0,0,384},{1,197,192});
        auto& qr = reshape(qs,{1,197,3,64});
        auto& kr = reshape(ks,{1,197,3,64});
        auto& vr = reshape(vs,{1,197,3,64});
        auto& q = transpose(qr,{0,2,1,3});
        auto& k = transpose(kr,{0,2,3,1});
        auto& v = transpose(vr,{0,2,1,3});
        auto& scores = keep(op<MatMul>()(q,k));
        auto& scaled = keep(op<Mul>()(scores,scale));
        auto& probs = keep(op<Softmax>(-1)(scaled));
        auto& context = keep(op<MatMul>()(probs,v));
        auto& ordered = transpose(context,{0,2,1,3});
        auto& merged = reshape(ordered,{1,197,192});
        auto& projected = linear(merged,192,192);
        auto& residual = keep(op<Add>(1.0f)(projected,input));
        auto& normalized2 = norm(residual);
        auto& hidden = linear(normalized2,192,768);
        auto& activated = keep(op<GELU>(false)(hidden));
        auto& mlp = linear(activated,768,192);
        return keep(op<Add>(1.0f)(mlp,residual));
    }
    void initialize() {
        uint32_t state=0x65000501U;
        uint64_t count=0, hash=UINT64_C(14695981039346656037);
        for (Layer* l:layers) {
            for (ParamRole role:{ParamRole::WEIGHT,ParamRole::BIAS}) {
                const Data_t* p=l->param(role);
                if (!p || !p->ptr) continue;
                float* data=static_cast<float*>(p->ptr);
                for (UINT i=0;i<p->shape.size;++i) {
                    const float r=random_value(state);
                    data[i]=l->type()==LayerType::LAYERNORM ?
                        (role==ParamRole::WEIGHT ? 1.0f+r*0.02f : r*0.02f) : r*0.02f;
                }
                count+=p->shape.size;
                hash=hash_bytes(hash,data,p->shape.size*sizeof(float));
            }
        }
        EXIT_ERROR_CHECK_NE(UINT64_C(5717416),count,"DeiT standard parameter count");
        std::cout<<"[model-005] architecture=DeiT-Tiny parameters="<<count
                 <<" blocks=12 heads=3 width=192 mlp=768 classes=1000 input=1x3x224x224"
                 <<" parameters_fnv1a64="<<std::hex<<hash<<std::dec<<std::endl;
    }
private:
    std::vector<std::unique_ptr<OpSignature>> operators;
    std::vector<Layer*> layers;
};
}

void run_model_005_deit_tiny() {
    DeiTGraph model;
    Value_t symbol({1,3,224,224}), scale_symbol({1});
    auto& patch=model.keep(model.op<Conv2d>(3,192,std::vector<UINT>{16,16},
        std::vector<UINT>{16,16},std::vector<INT>{0,0},std::vector<UINT>{1,1},1,true)(symbol));
    auto& patch_flat=model.reshape(patch,{1,192,196});
    auto& tokens=model.transpose(patch_flat,{0,2,1});
    auto& with_class=model.keep(model.op<ConcatParam>(std::vector<UINT>{1,1,192},1,true)(tokens));
    auto& position_flat=model.reshape(with_class,{1,197*192});
    auto& positioned=model.keep(model.op<BiasAdd>(197*192,-1)(position_flat));
    Value_t* x=&model.reshape(positioned,{1,197,192});
    for (UINT i=0;i<12;++i) x=&model.block(*x,scale_symbol);
    auto& norm=model.norm(*x);
    auto& cls=model.slice(norm,{0,0,0},{1,1,192});
    auto& flat=model.reshape(cls,{1,192});
    auto& logits=model.linear(flat,192,1000);
    model.initialize();
    Graph graph({{"image",symbol},{"attention_scale",scale_symbol}},{{"logits",logits}});
    Value_t input({1,3,224,224}), scale({1}); input.alloc(); scale.alloc();
    uint32_t seed=0x65000502U;
    float* pixels=static_cast<float*>(input.data.ptr);
    for (UINT i=0;i<input.data.shape.size;++i) pixels[i]=random_value(seed);
    *static_cast<float*>(scale.data.ptr)=0.125f;
    std::cout<<"[model-005] input_fnv1a64="<<std::hex
        <<hash_bytes(UINT64_C(14695981039346656037),pixels,input.data.shape.size*sizeof(float))
        <<std::dec<<std::endl;
    using Profile=image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},
        {Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"DeiT TEE backend missing");
    std::vector<float> reference;
    for (const auto& cfg:configs) {
        tee->setImagePlanProfile(cfg.profile); tee->setParallelWorkerCount(cfg.slots);
        Network network(graph); network.prepare(); validate_all_tee_plan(network);
        {
            image::ModelImagePlanner planner;
            auto plan=planner.makePlan(network.partGraph().parts(),cfg.profile,{},0,cfg.slots);
            UINT matmul=0,layernorm=0,softmax=0,gelu=0;
            for (const auto& part:network.partGraph().parts()) {
                if (part.domain()!=ExecutionDomain::ED_CPU_TEE) continue;
                const auto* pp=plan.findPartition(part.id());
                EXIT_ERROR_CHECK_EQ(nullptr,pp,"DeiT missing partition plan");
                for (const auto& unit:pp->units) {
                    const auto id=pp->kernel_configs.at(unit.kernel_config_id).kernel_id;
                    matmul+=id==CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8;
                    layernorm+=id==CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16;
                    softmax+=id==CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA;
                    gelu+=id==CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8;
                }
            }
            const bool optimized=cfg.profile!=Profile::REFERENCE;
            EXIT_ERROR_CHECK_NE(optimized?24U:0U,matmul,"DeiT packed MatMul selection");
            EXIT_ERROR_CHECK_NE(optimized?25U:0U,layernorm,"DeiT LayerNorm selection");
            EXIT_ERROR_CHECK_NE(optimized?12U:0U,softmax,"DeiT Softmax selection");
            EXIT_ERROR_CHECK_NE(optimized?12U:0U,gelu,"DeiT GELU selection");
            std::cout<<"[model-005] profile="<<cfg.name<<" packed_matmuls="<<matmul
                     <<" layernorms="<<layernorm<<" softmaxes="<<softmax<<" gelus="<<gelu<<std::endl;
            image::ModelImageBuilder builder;
            auto image=builder.build(0xc0de0005U,network.partGraph().parts(),cfg.profile,0,0,cfg.slots);
            EXIT_ERROR_CHECK_EQ(false,image.valid(),"DeiT Image invalid");
            const auto* h=image.header();
            std::cout<<"[model-005] profile="<<cfg.name<<" image_bytes="<<h->total_size
                     <<" static_span_bytes="<<h->static_span_size<<" runtime_span_bytes="<<h->runtime_span_size
                     <<" parameter_bytes="<<h->param_data_size<<std::endl;
        }
        Value_t output;
        const auto timing=perf::run(std::string("model-005/")+cfg.name,
            [&](){ network.run({&input,&scale},{&output}); },model_timing());
        std::cout<<"[model-005] profile="<<cfg.name<<' '<<perf::format_stats(timing)<<std::endl;
        EXIT_ERROR_CHECK_EQ(nullptr,output.data.ptr,"DeiT missing output");
        EXIT_ERROR_CHECK_NE(2U,output.data.shape.ndim,"DeiT output rank");
        EXIT_ERROR_CHECK_NE(1U,output.data.shape.dims[0],"DeiT output batch");
        EXIT_ERROR_CHECK_NE(1000U,output.data.shape.dims[1],"DeiT output classes");
        const float* values=static_cast<const float*>(output.data.ptr);
        float max_abs=0,max_relative=0;
        for (UINT i=0;i<1000;++i) {
            EXIT_ERROR_CHECK_EQ(false,std::isfinite(values[i]),"DeiT nonfinite output");
            if (!reference.empty()) {
                const float error=std::fabs(values[i]-reference[i]);
                max_abs=std::max(max_abs,error);
                max_relative=std::max(max_relative,error/std::max(std::fabs(reference[i]),1e-6f));
                EXIT_ERROR_CHECK_EQ(true,error>1e-4f+1e-4f*std::fabs(reference[i]),"DeiT reference mismatch");
            }
        }
        if (reference.empty()) reference.assign(values,values+1000);
        std::cout<<"[model-005] profile="<<cfg.name<<" max_abs_diff="<<max_abs
                 <<" max_relative_diff="<<max_relative<<" output_fnv1a64="<<std::hex
                 <<hash_bytes(UINT64_C(14695981039346656037),values,1000*sizeof(float))<<std::dec<<std::endl;
    }
    std::cout<<"[model-005] passed"<<std::endl;
}
}
