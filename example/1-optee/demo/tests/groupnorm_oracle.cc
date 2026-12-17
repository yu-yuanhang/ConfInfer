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
void check_groupnorm(UINT width, UINT groups, bool affine) {
    const UINT channels = 6, batch = 2, features = channels / groups * width;
    const float eps = 1e-6f;
    Value_t symbol({batch, channels, width}), input({batch, channels, width}); input.alloc();
    GroupNorm norm(groups, channels, eps, affine);
    auto& layer = norm(symbol); layer.requireTEE();
    if (affine) {
        auto* gamma = static_cast<float*>(layer.param(ParamRole::WEIGHT)->ptr);
        auto* beta = static_cast<float*>(layer.param(ParamRole::BIAS)->ptr);
        for (UINT c = 0; c < channels; ++c) { gamma[c] = 0.75f + float(c) / 16; beta[c] = float(int(c)-3) / 8; }
    }
    Graph graph({{"input",symbol}},{{"output",layer.output()}});
    using Profile = image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[] = {{Profile::REFERENCE,"REFERENCE",1},
        {Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},{Profile::PARALLEL,"PARALLEL_1",1},
        {Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    auto* tee = dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"GroupNorm TEE backend missing");
    for (const auto& cfg : configs) {
        tee->setImagePlanProfile(cfg.profile); tee->setParallelWorkerCount(cfg.slots);
        Network network(graph); network.prepare(); validate_all_tee_plan(network);
        image::ModelImagePlanner planner;
        auto plan=planner.makePlan(network.partGraph().parts(),cfg.profile,{},0,cfg.slots);
        UINT kernels=0;
        for(const auto& part:network.partGraph().parts()) {
            const auto* pp=plan.findPartition(part.id()); if(!pp)continue;
            for(const auto& unit:pp->units)
                if(pp->kernel_configs.at(unit.kernel_config_id).kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16)++kernels;
        }
        EXIT_ERROR_CHECK_NE(cfg.profile==Profile::REFERENCE?0U:1U,kernels,"GroupNorm kernel missing");
        for(UINT pass=0;pass<3;++pass) {
            auto* x=static_cast<float*>(input.data.ptr);
            for(UINT row=0;row<batch*groups;++row) for(UINT j=0;j<features;++j) {
                float d=float((j/2)%7+1)*(j%2?-1.0f:1.0f)/16;
                if((features&1U)&&j==features-1)d=0;
                x[row*features+j]=pass==0?(row%2?4096.0f:-4096.0f)+d:
                    pass==1?float(int(row)-3)*64.0f:d/512;
            }
            Value_t output;network.run({&input},{&output});
            EXIT_ERROR_CHECK_NE(batch*channels*width,output.data.shape.size,"GroupNorm shape");
            const auto* y=static_cast<const float*>(output.data.ptr);
            double max_abs=0;
            for(UINT row=0;row<batch*groups;++row) {
                double mean=0,var=0;
                for(UINT j=0;j<features;++j)mean+=x[row*features+j];
                mean/=features;
                for(UINT j=0;j<features;++j){double d=double(x[row*features+j])-mean;var+=d*d;}
                var/=features;
                for(UINT j=0;j<features;++j){
                    const UINT channel=(row%groups)*(channels/groups)+j/width;
                    double expected=(double(x[row*features+j])-mean)/std::sqrt(var+double(eps));
                    if(affine)expected=expected*(0.75+double(channel)/16)+double(int(channel)-3)/8;
                    const float actual=y[row*features+j];double diff=std::fabs(actual-expected);max_abs=std::max(max_abs,diff);
                    if(!std::isfinite(actual)||diff>3e-6+3e-5*std::fabs(expected)){
                        std::cerr<<"GroupNorm mismatch width="<<width<<" groups="<<groups<<" pass="<<pass<<" profile="<<cfg.name<<" actual="<<actual<<" expected="<<expected<<std::endl;
                        EXIT_ERROR_CHECK_EQ(true,true,"GroupNorm independent double mismatch");
                    }
                }
            }
            std::cout<<"[groupnorm-224] width="<<width<<" groups="<<groups<<" affine="<<affine<<" profile="<<cfg.name<<" pass="<<pass<<" max_abs_diff="<<max_abs<<" passed"<<std::endl;
        }
    }
}
}
void run_groupnorm_oracle(){
    for(UINT width:{1U,2U,3U,4U,5U,7U,8U,15U,16U,17U,31U,32U,65U})check_groupnorm(width,2,true);
    check_groupnorm(17,1,true);check_groupnorm(17,3,true);check_groupnorm(17,6,true);check_groupnorm(17,3,false);
    std::cout<<"[groupnorm-224] passed"<<std::endl;
}
}
