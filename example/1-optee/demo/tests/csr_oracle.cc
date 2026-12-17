#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <core/Network.h>
#include <bridges/ExecBridge_TEE.h>
#include <image/ModelImage.h>
#include <ops.h>
#include <trustinfer.h>
#include "test_support.h"
using namespace Kernel;
using namespace Kernel::core;
namespace confinfer_demo {
namespace {
const int32_t rp[]={0,0,3,4,6},col[]={2,0,2,1,3,0};
const float weights[]={.25f,0.f,-.5f,1.f,.5f,.25f};
void set_graph(Layer& l){std::memcpy(l.param(ParamRole::CSR_ROWPTR)->ptr,rp,sizeof(rp));std::memcpy(l.param(ParamRole::CSR_COLUMNS)->ptr,col,sizeof(col));std::memcpy(l.param(ParamRole::CSR_WEIGHTS)->ptr,weights,sizeof(weights));}
void rejection(){
 Value_t symbol({4,7});CsrAggregate op(4,6);auto& l=op(symbol);l.requireTEE();set_graph(l);Graph graph({{"x",symbol}},{{"y",l.output()}});PartitionGraph parts;parts.build(graph);
 using Profile=image::ModelImagePlanProfile;
 for(auto profile:{Profile::REFERENCE,Profile::DYNAMIC_DATA,Profile::PARALLEL}){
  UINT slots=profile==Profile::PARALLEL?4U:1U;image::ModelImageBuilder b;auto im=b.build(0xc0de0219,parts.parts(),profile,0,0,slots);auto bridge=bridges::createCompiledTEEBridge();EXIT_ERROR_CHECK_EQ(false,bridge&&bridge->open(),"CSR bridge open");UINT effective=0;EXIT_ERROR_CHECK_EQ(false,bridge->configureParallelWorkers(slots,&effective),"CSR slots");
  for(UINT fault=0;fault<(profile==Profile::REFERENCE?3U:5U);++fault){
   auto bad=im;auto* descriptors=reinterpret_cast<const confinfer_model_image_param_desc_t*>(bad.data()+bad.header()->param_desc_off);
   for(UINT i=0;i<bad.header()->param_desc_count;++i){const auto& d=descriptors[i];auto* data=reinterpret_cast<int32_t*>(bad.data()+bad.header()->param_data_off+d.data_offset);
    if(fault==0 && d.role==CONFINFER_PARAM_ROLE_CSR_COLUMNS)data[0]=4;
    if(fault==1 && d.role==CONFINFER_PARAM_ROLE_CSR_ROWPTR)data[2]=-1;
    if(fault==2 && d.role==CONFINFER_PARAM_ROLE_CSR_ROWPTR)data[4]=7;
   }
   if(fault>=3){
    auto* base=bad.data()+bad.partitionTable()[0].static_off;
    auto* ph=reinterpret_cast<confinfer_partition_image_header_t*>(base);
    auto* transforms=reinterpret_cast<confinfer_model_image_transform_t*>(base+ph->transform_off);
    EXIT_ERROR_CHECK_NE(1U,ph->transform_count,"CSR test prepare count");
    if(fault==3)transforms[0].byte_size-=4;
    else transforms[0].destination_offset=UINT32_MAX-15U;
   }
   EXIT_ERROR_CHECK_EQ(false,bad.valid(),"CSR rejection must reach TEE");
   EXIT_ERROR_CHECK_EQ(true,bridge->loadModelImage(0xc0de0219,bad),"CSR invalid graph accepted");
   EXIT_ERROR_CHECK_EQ(false,bridge->loadModelImage(0xc0de0219,im),"CSR reload after rejection");
   float input[28]={},output[28]={};bridges::ExecIOBlob io;io.input_data=reinterpret_cast<const uint8_t*>(input);io.input_bytes=sizeof(input);io.input_count=1;io.output_data=reinterpret_cast<uint8_t*>(output);io.output_bytes=sizeof(output);io.output_count=1;
   bool ok=slots==4?bridge->executePartitionParallel(0xc0de0219,im.partitionTable()[0].partition_id,io):bridge->executePartition(0xc0de0219,im.partitionTable()[0].partition_id,io);
   EXIT_ERROR_CHECK_EQ(false,ok,"CSR recovery execution");EXIT_ERROR_CHECK_EQ(false,bridge->unloadModel(0xc0de0219,true),"CSR recovery unload");
   std::cout<<"[csr-219-reject] profile="<<static_cast<UINT>(profile)<<" fault="<<fault<<" passed"<<std::endl;
  }bridge->close();
 }
}
}
void run_csr_oracle(){
 rejection();
 using Profile=image::ModelImagePlanProfile;struct Config{Profile p;const char* name;UINT slots;};const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},{Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
 auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));EXIT_ERROR_CHECK_EQ(nullptr,tee,"CSR TEE backend");
 for(UINT width:{1U,7U,16U,33U,65U}){
  Value_t symbol({4,width}),input({4,width});input.alloc();CsrAggregate op(4,6);auto& l=op(symbol);l.requireTEE();set_graph(l);Graph graph({{"x",symbol}},{{"y",l.output()}});
  for(const auto& cfg:configs){tee->setImagePlanProfile(cfg.p);tee->setParallelWorkerCount(cfg.slots);Network network(graph);network.prepare();validate_all_tee_plan(network);
   for(UINT pass=0;pass<3;++pass){auto* x=static_cast<float*>(input.data.ptr);for(UINT i=0;i<4*width;++i)x[i]=float(int((i*7+pass*13)%71)-35)/64;
    Value_t output;network.run({&input},{&output});double maximum=0;for(UINT row=0;row<4;++row)for(UINT f=0;f<width;++f){double expected=0;for(INT j=rp[row];j<rp[row+1];++j)expected+=double(weights[j])*x[col[j]*width+f];float y=static_cast<float*>(output.data.ptr)[row*width+f];double e=std::abs(y-expected);maximum=std::max(maximum,e);EXIT_ERROR_CHECK_EQ(false,std::isfinite(y)&&e<1e-6,"CSR oracle mismatch");}
    std::cout<<"[csr-219] profile="<<cfg.name<<" width="<<width<<" pass="<<pass<<" max_abs_diff="<<maximum<<" passed"<<std::endl;
   }
  }
 }
 std::cout<<"[csr-219] passed"<<std::endl;
}
}
