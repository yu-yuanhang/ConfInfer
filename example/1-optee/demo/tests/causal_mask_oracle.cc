#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
#include <core/Network.h>
#include <bridges/ExecBridge_TEE.h>
#include <image/ModelImage.h>
#include <confinfer_causal_mask.h>
#include <ops.h>
#include <trustinfer.h>
#include "test_support.h"
using namespace Kernel;
using namespace Kernel::core;
namespace confinfer_demo {
namespace {
void mask_contract() {
    uint32_t rows=0,x[]={8,128,256},p[]={128},l[]={1};
    EXIT_ERROR_CHECK_EQ(false,confinfer_causal_mask_shape(3,x,1,p,1,l,&rows),"Mask valid shape");
    EXIT_ERROR_CHECK_NE(1024U,rows,"Mask row count");
    for (UINT f=0;f<7;++f) {
        uint32_t a[]={8,128,256},b[]={128},c[]={1};
        if(f==0)a[0]=0;
        if(f==1)a[2]=UINT32_MAX;
        if(f==2)a[0]=UINT32_MAX;
        if(f==3)b[0]=127;
        if(f==4)c[0]=2;
        EXIT_ERROR_CHECK_EQ(true,confinfer_causal_mask_shape(f==5?2:3,a,f==6?2:1,b,1,c,&rows),"Mask invalid shape accepted");
    }
}
void mask_rejections() {
    Value_t x({2,2,7}),p({2},DataType::INT32),l({1},DataType::INT32);
    CausalMask op;auto& masked=op(x,p,l);masked.requireTEE();
    Graph graph({{"x",x},{"p",p},{"l",l}},{{"y",masked.output()}});PartitionGraph parts;parts.build(graph);
    using Profile=image::ModelImagePlanProfile;
    for (auto profile:{Profile::REFERENCE,Profile::DYNAMIC_DATA,Profile::PARALLEL}) {
        UINT slots=profile==Profile::PARALLEL?4U:1U;
        image::ModelImageBuilder builder;auto im=builder.build(0xc0de0222,parts.parts(),profile,0,0,slots);
        auto bridge=bridges::createCompiledTEEBridge();EXIT_ERROR_CHECK_EQ(false,bridge&&bridge->open(),"Mask bridge");
        UINT effective=0;EXIT_ERROR_CHECK_EQ(false,bridge->configureParallelWorkers(slots,&effective),"Mask slots");
        const auto partition=im.partitionTable()[0].partition_id;
        for(UINT fault=0;fault<4;++fault){
            std::vector<uint8_t> input(28*4+3*4);float values[28],output[28];for(UINT i=0;i<28;++i)values[i]=float(i)-7;
            int32_t positions[]={0,6},length=7;
            if(fault==0)positions[1]=-1;
            if(fault==1)positions[1]=7;
            if(fault==2)length=0;
            if(fault==3)length=8;
            auto encode=[&](){std::memcpy(input.data(),values,sizeof(values));std::memcpy(input.data()+sizeof(values),positions,sizeof(positions));std::memcpy(input.data()+sizeof(values)+sizeof(positions),&length,4);};
            encode();bridges::ExecIOBlob io;io.input_data=input.data();io.input_bytes=input.size();io.input_count=3;
            io.output_data=reinterpret_cast<uint8_t*>(output);io.output_bytes=sizeof(output);io.output_count=1;
            auto execute=[&](){return slots==4?bridge->executePartitionParallel(0xc0de0222,partition,io):bridge->executePartition(0xc0de0222,partition,io);};
            EXIT_ERROR_CHECK_EQ(false,bridge->loadModelImage(0xc0de0222,im),"Mask rejection load");
            EXIT_ERROR_CHECK_EQ(true,execute(),"Mask invalid position/length accepted");
            EXIT_ERROR_CHECK_EQ(false,bridge->unloadModel(0xc0de0222,true),"Mask failed unload");
            positions[1]=6;length=7;encode();
            EXIT_ERROR_CHECK_EQ(false,bridge->loadModelImage(0xc0de0222,im),"Mask recovery load");
            EXIT_ERROR_CHECK_EQ(false,execute(),"Mask recovery execution");
            for(UINT row=0;row<4;++row)for(UINT col=0;col<7;++col){
                float expected=col<=UINT(positions[row%2])?values[row*7+col]:-INFINITY;
                EXIT_ERROR_CHECK_NE(expected,output[row*7+col],"Mask recovery output");
            }
            EXIT_ERROR_CHECK_EQ(false,bridge->unloadModel(0xc0de0222,true),"Mask recovery unload");
            std::cout<<"[causal-mask-222-reject] profile="<<UINT(profile)<<" fault="<<fault<<" passed"<<std::endl;
        }
        bridge->close();
    }
}
void mask_case(UINT heads,UINT queries,UINT capacity){
    Value_t x({heads,queries,capacity}),p({queries},DataType::INT32),l({1},DataType::INT32);
    Value_t input({heads,queries,capacity}),positions({queries},DataType::INT32),valid({1},DataType::INT32);
    input.alloc();positions.alloc();valid.alloc();
    CausalMask op;Softmax softmax(-1);auto& masked=op(x,p,l);auto& probability=softmax(masked.output());
    masked.requireTEE();probability.requireTEE();
    Graph graph({{"x",x},{"p",p},{"l",l}},{{"masked",masked.output()},{"probability",probability.output()}});
    using Profile=image::ModelImagePlanProfile;struct Config{Profile p;const char* name;UINT slots;};
    const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},
        {Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"Mask TEE backend missing");
    for(const auto& cfg:configs){
        tee->setImagePlanProfile(cfg.p);tee->setParallelWorkerCount(cfg.slots);
        Network network(graph);network.prepare();validate_all_tee_plan(network);
        image::ModelImageBuilder builder;auto im=builder.build(0xc0de0222,network.partGraph().parts(),cfg.p,0,0,cfg.slots);
        UINT kernels=0;for(UINT pi=0;pi<im.header()->partition_count;++pi){
            const auto* base=im.data()+im.partitionTable()[pi].static_off;
            const auto* ph=reinterpret_cast<const confinfer_partition_image_header_t*>(base);
            const auto* kc=reinterpret_cast<const confinfer_model_image_kernel_config_t*>(base+ph->kernel_config_off);
            for(UINT i=0;i<ph->kernel_config_count;++i)kernels+=kc[i].kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16;
        }
        EXIT_ERROR_CHECK_NE(cfg.p==Profile::REFERENCE?0U:1U,kernels,"Mask optimized path missing");
        std::vector<float> first;
        for(UINT pass=0;pass<4;++pass){
            auto* src=static_cast<float*>(input.data.ptr);auto* pos=static_cast<int32_t*>(positions.data.ptr);
            auto* length=static_cast<int32_t*>(valid.data.ptr);*length=pass==1?std::max(1U,capacity/2):capacity;
            for(UINT q=0;q<queries;++q)pos[q]=pass==1?capacity-1-q%capacity:pass==2?capacity-1:q%capacity;
            for(UINT i=0;i<input.data.shape.size;++i)src[i]=i%17?float(int((i*37)%127)-63)/16.0f:-0.0f;
            Value_t y,prob;auto start=std::chrono::steady_clock::now();network.run({&input,&positions,&valid},{&y,&prob});
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            EXIT_ERROR_CHECK_NE(input.data.shape.size,y.data.shape.size,"Mask output size");
            EXIT_ERROR_CHECK_NE(input.data.shape.size,prob.data.shape.size,"Mask probability size");
            const auto* actual=static_cast<const float*>(y.data.ptr);const auto* probs=static_cast<const float*>(prob.data.ptr);
            double maximum=0;
            for(UINT row=0;row<heads*queries;++row){
                double max_score=-INFINITY,sum=0,actual_sum=0;
                for(UINT j=0;j<capacity;++j)if(j<UINT(*length)&&j<=UINT(pos[row%queries]))max_score=std::max(max_score,double(src[row*capacity+j]));
                for(UINT j=0;j<capacity;++j)if(j<UINT(*length)&&j<=UINT(pos[row%queries]))sum+=std::exp(src[row*capacity+j]-max_score);
                for(UINT j=0;j<capacity;++j){
                    const UINT i=row*capacity+j;const bool keep=j<UINT(*length)&&j<=UINT(pos[row%queries]);
                    if(keep) { EXIT_ERROR_CHECK_NE(0,std::memcmp(actual+i,src+i,4),"Mask retained data bits changed"); }
                    else { EXIT_ERROR_CHECK_EQ(false,std::isinf(actual[i])&&actual[i]<0,"Mask suffix not negative infinity"); }
                    const double expected=keep?std::exp(src[i]-max_score)/sum:0;
                    double error=std::abs(probs[i]-expected);maximum=std::max(maximum,error);actual_sum+=probs[i];
                    EXIT_ERROR_CHECK_EQ(false,std::isfinite(probs[i])&&probs[i]>=0&&error<=2e-6+2e-5*std::abs(expected),"Mask Softmax oracle mismatch");
                    if(!keep)EXIT_ERROR_CHECK_NE(0.0f,probs[i],"Masked probability nonzero");
                }
                EXIT_ERROR_CHECK_EQ(false,std::abs(actual_sum-1)<1e-5,"Mask probability sum");
            }
            if(pass==0)first.assign(probs,probs+prob.data.shape.size);
            if(pass==3)EXIT_ERROR_CHECK_NE(0,std::memcmp(first.data(),probs,first.size()*4),"Mask resident return-to-original mismatch");
            std::cout<<"[causal-mask-222] heads="<<heads<<" queries="<<queries<<" capacity="<<capacity<<" profile="<<cfg.name
                     <<" pass="<<pass<<" max_abs_diff="<<maximum<<" run_ms="<<ms<<" passed"<<std::endl;
        }
    }
}
}
void run_causal_mask_oracle(){
    mask_contract();mask_rejections();mask_case(8,128,256);mask_case(8,1,256);
    for(UINT c:{1U,2U,3U,4U,7U,8U,15U,16U,17U,31U,32U,33U,257U})mask_case(3,3,c);
    std::cout<<"[causal-mask-222] passed"<<std::endl;
}
}
