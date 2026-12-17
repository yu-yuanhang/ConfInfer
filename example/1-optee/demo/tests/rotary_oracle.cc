#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <cstring>
#include <core/Network.h>
#include <bridges/ExecBridge_TEE.h>
#include <image/ModelImage.h>
#include <confinfer_rope.h>
#include <ops.h>
#include <trustinfer.h>
#include "test_support.h"
using namespace Kernel;
using namespace Kernel::core;
namespace confinfer_demo {
namespace {
void rotary_contract() {
    uint32_t rows=0, x[]={3,8,64}, c[]={3,16};
    EXIT_ERROR_CHECK_EQ(false,confinfer_rope_shape(3,x,2,c,&rows),"Rotary valid shape");
    EXIT_ERROR_CHECK_NE(24U,rows,"Rotary row count");
    for(UINT fault=0;fault<7;++fault) {
        uint32_t a[]={3,8,64}, b[]={3,16};
        if(fault==0)b[1]=15;
        if(fault==1)b[1]=66;
        if(fault==2)b[0]=2;
        if(fault==3)a[0]=0;
        if(fault==4)a[1]=UINT32_MAX;
        EXIT_ERROR_CHECK_EQ(true,confinfer_rope_shape(fault==5?2:3,a,fault==6?3:2,b,&rows),"Rotary invalid shape accepted");
    }
}
void rotary_rejections() {
    Value_t x({3,8,64}),c({3,16}); Rotary op;auto& layer=op(x,c);layer.requireTEE();
    Graph graph({{"x",x},{"c",c}},{{"y",layer.output()}}); PartitionGraph parts;parts.build(graph);
    using Profile=image::ModelImagePlanProfile;
    for(auto profile:{Profile::DYNAMIC_DATA,Profile::PARALLEL}) {
        const UINT slots=profile==Profile::PARALLEL?4U:1U;
        image::ModelImageBuilder builder;auto im=builder.build(0xc0de0220,parts.parts(),profile,0,0,slots);
        auto bridge=bridges::createCompiledTEEBridge();EXIT_ERROR_CHECK_EQ(false,bridge&&bridge->open(),"Rotary bridge");
        UINT effective=0;EXIT_ERROR_CHECK_EQ(false,bridge->configureParallelWorkers(slots,&effective),"Rotary slots");
        for(UINT fault=0;fault<5;++fault) {
            auto bad=im;auto* base=bad.data()+bad.partitionTable()[0].static_off;
            auto* ph=reinterpret_cast<confinfer_partition_image_header_t*>(base);
            auto* cfg=reinterpret_cast<confinfer_model_image_kernel_config_t*>(base+ph->kernel_config_off);
            auto* comp=reinterpret_cast<confinfer_model_image_compute_t*>(base+ph->compute_off);
            bool found=false;
            for(UINT i=0;i<ph->kernel_config_count;++i)if(cfg[i].kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8){
                found=true;if(fault==0)cfg[i].nr=4;if(fault==1)cfg[i].isa_flags=0;
            }
            EXIT_ERROR_CHECK_EQ(false,found,"Rotary kernel not selected");
            if(fault>=2) {
                EXIT_ERROR_CHECK_NE(1U,ph->compute_count,"Rotary compute count");
                if(fault==2)comp[0].range[0]++;
                if(fault==3)comp[0].tile[0]=2;
                if(fault==4)comp[0].range[0]=0;
            }
            EXIT_ERROR_CHECK_EQ(false,bad.valid(),"Rotary plan check must reach TEE");
            EXIT_ERROR_CHECK_EQ(true,bridge->loadModelImage(0xc0de0220,bad),"Rotary invalid plan accepted");
            EXIT_ERROR_CHECK_EQ(false,bridge->loadModelImage(0xc0de0220,im),"Rotary recovery load");
            EXIT_ERROR_CHECK_EQ(false,bridge->unloadModel(0xc0de0220,true),"Rotary recovery unload");
            std::cout<<"[rotary-220-reject] profile="<<static_cast<UINT>(profile)<<" fault="<<fault<<" passed"<<std::endl;
        }
        bridge->close();
    }
}
void rotary_case(UINT tokens,UINT heads,UINT width,UINT rotary) {
    Value_t symbol({tokens,heads,width}), input({tokens,heads,width});input.alloc();
    Value_t index({tokens},DataType::INT32), ids({tokens},DataType::INT32);ids.alloc();
    Embedding table(256,rotary);auto& coeff=table(index);coeff.requireTEE();
    Rotary op;auto& layer=op(symbol,coeff.output());layer.requireTEE();
    Graph graph({{"x",symbol},{"position",index}},{{"y",layer.output()}});
    using Profile=image::ModelImagePlanProfile;
    struct Config {Profile p;const char* name;UINT slots;};
    const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},
        {Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"Rotary backend missing");
    const UINT half=rotary/2;
    for(const auto& cfg:configs) {
        auto* weights=static_cast<float*>(coeff.param(ParamRole::WEIGHT)->ptr);
        for(UINT pos=0;pos<256;++pos)for(UINT j=0;j<half;++j){
            const double angle=pos*std::pow(10000.0,-2.0*j/rotary);
            weights[pos*rotary+j]=std::cos(angle);weights[pos*rotary+half+j]=std::sin(angle);
        }
        tee->setImagePlanProfile(cfg.p);tee->setParallelWorkerCount(cfg.slots);
        Network network(graph);network.prepare();validate_all_tee_plan(network);
        image::ModelImageBuilder audit_builder;
        auto im=audit_builder.build(0xc0de0220,network.partGraph().parts(),cfg.p,0,0,cfg.slots);
        UINT rotary_kernels=0;
        for(UINT pi=0;pi<im.header()->partition_count;++pi) {
            const auto* base=im.data()+im.partitionTable()[pi].static_off;
            const auto* ph=reinterpret_cast<const confinfer_partition_image_header_t*>(base);
            const auto* kernels=reinterpret_cast<const confinfer_model_image_kernel_config_t*>(base+ph->kernel_config_off);
            for(UINT ki=0;ki<ph->kernel_config_count;++ki)
                rotary_kernels+=kernels[ki].kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8;
        }
        EXIT_ERROR_CHECK_NE(cfg.p==Profile::REFERENCE?0U:1U,rotary_kernels,"Rotary profile path mismatch");
        std::fill_n(weights,256*rotary,1234.0f);
        for(UINT pass=0;pass<3;++pass) {
            auto* positions=static_cast<int32_t*>(ids.data.ptr);
            for(UINT t=0;t<tokens;++t)positions[t]=(t*37+(pass==1?255:0))%256;
            auto* values=static_cast<float*>(input.data.ptr);
            for(UINT i=0;i<input.data.shape.size;++i)values[i]=float(int((i*19)%251)-125)/64.0f;
            Value_t result;const auto start=std::chrono::steady_clock::now();network.run({&input,&ids},{&result});
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            EXIT_ERROR_CHECK_NE(input.data.shape.size,result.data.shape.size,"Rotary output size");
            auto* actual=static_cast<float*>(result.data.ptr);double maximum=0;
            for(UINT t=0;t<tokens;++t)for(UINT h=0;h<heads;++h) {
                UINT base=(t*heads+h)*width;
                for(UINT j=0;j<width;++j) {
                    double expected=values[base+j];
                    if(j<rotary) {
                        UINT k=j%half;double angle=positions[t]*std::pow(10000.0,-2.0*k/rotary);
                        expected=j<half?values[base+k]*std::cos(angle)-values[base+k+half]*std::sin(angle):
                            values[base+k]*std::sin(angle)+values[base+k+half]*std::cos(angle);
                    }
                    double diff=std::abs(actual[base+j]-expected);maximum=std::max(maximum,diff);
                    EXIT_ERROR_CHECK_EQ(false,std::isfinite(actual[base+j])&&diff<=1e-6+1e-6*std::abs(expected),"Rotary numerical mismatch");
                    if(j>=rotary)EXIT_ERROR_CHECK_NE(values[base+j],actual[base+j],"Rotary unrotated suffix changed");
                }
            }
            std::cout<<"[rotary-220] tokens="<<tokens<<" heads="<<heads<<" width="<<width<<" rotary="<<rotary
                     <<" profile="<<cfg.name<<" pass="<<pass<<" max_abs_diff="<<maximum<<" run_ms="<<ms<<" passed"<<std::endl;
        }
    }
}
}
void run_rotary_oracle() {
    rotary_contract();rotary_rejections();
    rotary_case(128,8,64,16);rotary_case(1,8,64,16);
    for(UINT r:{2U,6U,10U,14U,32U})rotary_case(3,3,35,r);
    rotary_case(3,3,16,16);
    std::cout<<"[rotary-220] passed"<<std::endl;
}
}
