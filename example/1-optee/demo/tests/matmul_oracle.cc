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
float matmul_fixture(UINT i, UINT salt) {
    unsigned x = (i + 1U) * 1664525U + salt * 1013904223U;
    x ^= x >> 13; x *= 2246822519U; x ^= x >> 16;
    return float(int(x % 257U) - 128) / 128.0f;
}
void check_matmul(UINT batch, UINT m, UINT k, UINT n) {
    Value_t a_symbol({batch,m,k}), b_symbol({batch,k,n});
    Value_t a({batch,m,k}), b({batch,k,n}); a.alloc(); b.alloc();
    MatMul multiply; auto& layer=multiply(a_symbol,b_symbol);
    layer.setExecDomain(ExecutionDomain::ED_CPU_TEE);
    Graph graph({{"lhs",a_symbol},{"rhs",b_symbol}},{{"output",layer.output()}});
    using Profile=image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},
        {Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"MatMul TEE backend missing");
    for(const auto& cfg:configs) {
        tee->setImagePlanProfile(cfg.profile); tee->setParallelWorkerCount(cfg.slots);
        Network network(graph); network.prepare(); validate_all_tee_plan(network);
        image::ModelImagePlanner planner;
        auto plan=planner.makePlan(network.partGraph().parts(),cfg.profile,{},0,cfg.slots);
        UINT kernels=0,packs=0;
        for(const auto& part:network.partGraph().parts()) {
            const auto* pp=plan.findPartition(part.id()); if(!pp) continue;
            for(const auto& unit:pp->units)
                if(pp->kernel_configs.at(unit.kernel_config_id).kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8) ++kernels;
            for(const auto& tr:pp->transforms) {
                if(tr.kind!=CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS) continue;
                ++packs;
                EXIT_ERROR_CHECK_NE(CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE,tr.phase,"MatMul dynamic RHS phase");
            }
        }
        EXIT_ERROR_CHECK_NE(cfg.profile==Profile::REFERENCE?0U:1U,kernels,"MatMul packed kernel missing");
        EXIT_ERROR_CHECK_NE(cfg.profile==Profile::REFERENCE?0U:1U,packs,"MatMul dynamic pack missing");
        for(UINT pass=0;pass<2;++pass) {
            auto* av=static_cast<float*>(a.data.ptr); auto* bv=static_cast<float*>(b.data.ptr);
            for(UINT i=0;i<batch*m*k;++i) av[i]=matmul_fixture(i,11+pass*19);
            for(UINT i=0;i<batch*k*n;++i) bv[i]=matmul_fixture(i,23+pass*31);
            Value_t output; network.run({&a,&b},{&output});
            EXIT_ERROR_CHECK_NE(batch*m*n,output.data.shape.size,"MatMul output shape");
            const auto* actual=static_cast<const float*>(output.data.ptr);
            EXIT_ERROR_CHECK_EQ(nullptr,actual,"MatMul output missing");
            double max_abs=0;
            for(UINT g=0;g<batch;++g) for(UINT i=0;i<m;++i) for(UINT j=0;j<n;++j) {
                double expected=0;
                for(UINT p=0;p<k;++p) expected+=double(av[(g*m+i)*k+p])*bv[(g*k+p)*n+j];
                const float value=actual[(g*m+i)*n+j]; const double diff=std::fabs(value-expected);
                max_abs=std::max(max_abs,diff);
                if(!std::isfinite(value) || diff>2e-5+2e-4*std::fabs(expected)) {
                    std::cerr<<"[matmul-209] mismatch batch="<<g<<" row="<<i<<" column="<<j
                             <<" expected="<<expected<<" actual="<<value<<std::endl;
                    EXIT_ERROR_CHECK_EQ(true,true,"MatMul independent oracle mismatch");
                }
            }
            std::cout<<"[matmul-209] batch="<<batch<<" m="<<m<<" k="<<k<<" n="<<n
                     <<" profile="<<cfg.name<<" pass="<<pass<<" max_abs_diff="<<max_abs<<" passed"<<std::endl;
        }
    }
}
}
void run_matmul_oracle() {
    const UINT shapes[][4]={{1,1,1,1},{2,2,2,2},{1,3,3,3},{2,4,4,4},
        {1,5,5,5},{2,6,6,6},{1,7,7,7},{2,8,8,8},{2,9,9,9},
        {1,13,17,25},{2,7,33,257},{2,3,65,513},{2,197,17,25}};
    for(const auto& shape:shapes) check_matmul(shape[0],shape[1],shape[2],shape[3]);
    std::cout<<"[matmul-209] passed"<<std::endl;
}
}
