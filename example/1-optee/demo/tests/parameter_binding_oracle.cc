#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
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
using Profile = image::ModelImagePlanProfile;
struct Config { Profile profile; const char* name; UINT slots; };
const Config profiles[] = {{Profile::REFERENCE,"REFERENCE",1},
    {Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1}, {Profile::PARALLEL,"PARALLEL_1",1},
    {Profile::PARALLEL,"PARALLEL_2",2}, {Profile::PARALLEL,"PARALLEL_4",4}};
float weight(UINT index, UINT branch) { return float(int((index*13+branch*7)%31)-15)/64.0f; }
float bias(UINT index, UINT branch) { return float(int((index*3+branch*11)%19)-9)/32.0f; }

void lifetime_checks() {
    Value_t symbol({2,7});
    Linear target(7,9,true);
    UINT source_id=0;
    {
        Value_t source_symbol({2,7});
        Linear source(7,9,true);
        auto& node=source(source_symbol);
        source_id=node.paramId(ParamRole::WEIGHT);
        auto* data=static_cast<float*>(node.param(ParamRole::WEIGHT)->ptr);
        for (UINT i=0;i<63;++i) data[i]=weight(i,0);
        EXIT_ERROR_CHECK_EQ(false,target.shareParameter(ParamRole::WEIGHT,node),"Deferred share failed");
        EXIT_ERROR_CHECK_EQ(true,target.shareParameter(ParamRole::RUNNING_MEAN,node),"Missing role accepted");
    }
    auto& node=target(symbol);
    EXIT_ERROR_CHECK_NE(source_id,node.paramId(ParamRole::WEIGHT),"Shared identity expired with source");
    for (UINT i=0;i<63;++i)
        EXIT_ERROR_CHECK_NE(weight(i,0),static_cast<float*>(node.param(ParamRole::WEIGHT)->ptr)[i],"Shared data expired with source");
    EXIT_ERROR_CHECK_EQ(true,target.shareParameter(ParamRole::WEIGHT,node),"Late binding accepted");
    auto& repeated=target(symbol);
    EXIT_ERROR_CHECK_NE(node.param(ParamRole::WEIGHT),repeated.param(ParamRole::WEIGHT),"Repeated target lost binding");
    {
        Value_t temporary_symbol({2,7});
        Linear temporary(7,9,true);
        EXIT_ERROR_CHECK_EQ(false,temporary.shareParameter(ParamRole::WEIGHT,node),"Reverse lifetime bind failed");
        auto& bound=temporary(temporary_symbol);
        EXIT_ERROR_CHECK_NE(source_id,bound.paramId(ParamRole::WEIGHT),"Reverse lifetime identity");
    }
    EXIT_ERROR_CHECK_NE(weight(0,0),static_cast<float*>(node.param(ParamRole::WEIGHT)->ptr)[0],"Target deletion freed shared source");
    std::cout<<"[parameter-binding-214-lifetime] passed"<<std::endl;
}

void rejection_checks() {
    for (UINT kind=0;kind<4;++kind) {
        std::cout.flush();std::cerr.flush();
        pid_t child=fork();
        EXIT_ERROR_CHECK_EQ(-1,child,"Binding rejection fork failed");
        if (!child) {
            if (!freopen("/dev/null","w",stderr) || !freopen("/dev/null","w",stdout)) _exit(91);
            Value_t symbol({1,7});Linear source(7,9,true);
            auto& node=source(symbol);
            if (kind==1) const_cast<Data_t*>(node.param(ParamRole::WEIGHT))->dtype=DataType::INT32;
            if (kind==2) const_cast<Data_t*>(node.param(ParamRole::WEIGHT))->location=DataLocation::TEE;
            Linear target(kind==0 ? 9 : 7,kind==0 ? 7 : 9,kind!=3);
            if (!target.shareParameter(kind==3 ? ParamRole::BIAS : ParamRole::WEIGHT,node)) _exit(92);
            Value_t input({1,kind==0 ? 9U : 7U});target(input);
            _exit(90);
        }
        int status=0;
        EXIT_ERROR_CHECK_NE(child,waitpid(child,&status,0),"Binding rejection wait failed");
        EXIT_ERROR_CHECK_EQ(false,WIFEXITED(status) && WEXITSTATUS(status)==EXIT_FAILURE,"Incompatible binding was not rejected");
    }
    std::cout<<"[parameter-binding-214-rejections] cases=4 passed"<<std::endl;
}

void run_case(UINT group) {
    constexpr UINT k=7,n=9,m=5;
    const bool share_weight=group!=3,share_bias=group==0 || group==3,has_bias=group!=2;
    Value_t symbol({m,k}),input({m,k});input.alloc();
    Linear first(k,n,has_bias),second(k,n,has_bias);
    auto& a=first(symbol);a.requireTEE();
    if (share_weight) EXIT_ERROR_CHECK_EQ(false,second.shareParameter(ParamRole::WEIGHT,a),"Weight binding failed");
    if (share_bias) EXIT_ERROR_CHECK_EQ(false,second.shareParameter(ParamRole::BIAS,a),"Bias binding failed");
    auto& b=second(symbol);b.requireTEE();
    EXIT_ERROR_CHECK_NE(share_weight,a.paramId(ParamRole::WEIGHT)==b.paramId(ParamRole::WEIGHT),"Weight identity mismatch");
    if (has_bias) EXIT_ERROR_CHECK_NE(share_bias,a.paramId(ParamRole::BIAS)==b.paramId(ParamRole::BIAS),"Bias identity mismatch");
    Graph graph;graph.addInput("input",symbol);graph.addOutput("a",a.output());graph.addOutput("b",b.output());graph.build();
    auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"TEE backend missing");
    for (const auto& cfg:profiles) {
        for (UINT branch=0;branch<2;++branch) {
            auto& layer=branch ? b : a;
            auto* weights=static_cast<float*>(layer.param(ParamRole::WEIGHT)->ptr);
            for (UINT i=0;i<k*n;++i) weights[i]=weight(i,share_weight ? 0 : branch);
            if (has_bias) {
                auto* biases=static_cast<float*>(layer.param(ParamRole::BIAS)->ptr);
                for (UINT i=0;i<n;++i) biases[i]=bias(i,share_bias ? 0 : branch);
            }
        }
        tee->setImagePlanProfile(cfg.profile);tee->setParallelWorkerCount(cfg.slots);
        Network network(graph);network.prepare();validate_all_tee_plan(network);
        image::ModelImageBuilder builder;
        auto image=builder.build(0xc0de0214U,network.partGraph().parts(),cfg.profile,0,0,cfg.slots);
        const UINT expected_params=(share_weight ? 1U : 2U)+(has_bias ? (share_bias ? 1U : 2U) : 0U);
        EXIT_ERROR_CHECK_NE(expected_params,image.header()->param_desc_count,"Binding duplicated Image parameters");
        UINT packed=0;
        for (UINT p=0;p<image.header()->partition_count;++p) {
            const auto* base=image.partitionStatic(image.partitionTable()[p]);
            const auto* h=reinterpret_cast<const confinfer_partition_image_header_t*>(base);
            const auto* configs=reinterpret_cast<const confinfer_model_image_kernel_config_t*>(base+h->kernel_config_off);
            const auto* units=reinterpret_cast<const confinfer_model_image_execution_unit_t*>(base+h->execution_unit_off);
            for (UINT u=0;u<h->execution_unit_count;++u)
                if (configs[units[u].kernel_config_id].kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8) ++packed;
        }
        const UINT expected_packed=cfg.profile==Profile::REFERENCE ? 0U : 2U;
        EXIT_ERROR_CHECK_NE(expected_packed,packed,"Binding packing boundary changed");
        for (auto* layer : {&a,&b}) {
            std::fill_n(static_cast<float*>(layer->param(ParamRole::WEIGHT)->ptr),k*n,1000.0f);
            if (has_bias) std::fill_n(static_cast<float*>(layer->param(ParamRole::BIAS)->ptr),n,1000.0f);
        }
        for (UINT pass=0;pass<2;++pass) {
            auto* data=static_cast<float*>(input.data.ptr);
            for (UINT i=0;i<m*k;++i) data[i]=float(int((i*7+pass*13)%41)-20)/32.0f;
            Value_t out_a,out_b;
            const auto start=std::chrono::steady_clock::now();
            std::vector<Value_t*> outputs{&out_a,&out_b};
            network.run(std::vector<Value_t*>{&input},outputs);
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            double max_abs=0;
            for (UINT branch=0;branch<2;++branch) {
                const auto& out=branch ? out_b : out_a;
                EXIT_ERROR_CHECK_NE(m*n,out.data.shape.size,"Binding output size");
                const auto* actual=static_cast<const float*>(out.data.ptr);
                for (UINT row=0;row<m;++row) for (UINT j=0;j<n;++j) {
                    double expected=has_bias ? bias(j,share_bias ? 0 : branch) : 0;
                    for (UINT x=0;x<k;++x) expected+=double(data[row*k+x])*weight(j*k+x,share_weight ? 0 : branch);
                    double error=std::abs(actual[row*n+j]-expected);max_abs=std::max(max_abs,error);
                    EXIT_ERROR_CHECK_EQ(false,std::isfinite(actual[row*n+j]) && error<=1e-6+1e-6*std::abs(expected),"Binding double oracle mismatch");
                }
            }
            std::cout<<"[parameter-binding-214] group="<<group<<" profile="<<cfg.name<<" pass="<<pass
                <<" params="<<expected_params<<" packed="<<packed<<" max_abs_diff="<<max_abs<<" run_ms="<<ms<<" passed"<<std::endl;
        }
    }
}
}
void run_parameter_binding_oracle() {
    rejection_checks();lifetime_checks();
    for (UINT group=0;group<4;++group) run_case(group);
    std::cout<<"[parameter-binding-214] passed"<<std::endl;
}
}
