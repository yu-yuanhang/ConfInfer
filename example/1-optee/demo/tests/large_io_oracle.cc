#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <core/Network.h>
#include <ops.h>
#include <trustinfer.h>
#include "test_support.h"
using namespace Kernel;
using namespace Kernel::core;
namespace confinfer_demo {
void run_large_io_oracle(){
 using Profile=image::ModelImagePlanProfile;struct Config{Profile p;const char* name;UINT slots;};
 const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},{Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
 auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));EXIT_ERROR_CHECK_EQ(nullptr,tee,"Large IO TEE backend");
 for(UINT total:{524288U,524289U,1048577U}){
  Value_t symbol({1}),input({1});input.alloc();ConcatParam op({total-1},0,true);auto& layer=op(symbol);layer.requireTEE();
  float* weights=static_cast<float*>(layer.param(ParamRole::WEIGHT)->ptr);for(UINT i=0;i<total-1;++i)weights[i]=float(int(i%127)-63)/64;
  Graph graph({{"input",symbol}},{{"output",layer.output()}});
  for(const auto& cfg:configs){
   tee->setImagePlanProfile(cfg.p);tee->setParallelWorkerCount(cfg.slots);Network network(graph);network.prepare();validate_all_tee_plan(network);
   for(UINT pass=0;pass<2;++pass){
    *static_cast<float*>(input.data.ptr)=pass?0.75f:-0.25f;Value_t output;
    const auto start=std::chrono::steady_clock::now();network.run({&input},{&output});
    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    EXIT_ERROR_CHECK_NE(total,output.data.shape.size,"Large IO output shape");
    auto* actual=static_cast<const float*>(output.data.ptr);
    for(UINT i=0;i<total-1;++i)EXIT_ERROR_CHECK_NE(weights[i],actual[i],"Large IO native parameter output");
    EXIT_ERROR_CHECK_NE(*static_cast<float*>(input.data.ptr),actual[total-1],"Large IO final output word");
    std::cout<<"[large-io-218] output_bytes="<<total*4<<" profile="<<cfg.name<<" pass="<<pass<<" max_abs_diff=0 run_ms="<<ms<<" passed"<<std::endl;
   }
  }
 }
 {
  constexpr UINT total=524289;
  Value_t symbol({total}),input({total});input.alloc();ReLU relu(false);auto& layer=relu(symbol);layer.requireTEE();
  Graph graph({{"input",symbol}},{{"output",layer.output()}});
  for(const auto& cfg:configs){
   tee->setImagePlanProfile(cfg.p);tee->setParallelWorkerCount(cfg.slots);Network network(graph);network.prepare();validate_all_tee_plan(network);
   for(UINT pass=0;pass<2;++pass){
    auto* x=static_cast<float*>(input.data.ptr);for(UINT i=0;i<total;++i)x[i]=float(int((i+pass*13)%127)-63)/64;
    Value_t output;const auto start=std::chrono::steady_clock::now();network.run({&input},{&output});
    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    EXIT_ERROR_CHECK_NE(total,output.data.shape.size,"Large input result shape");
    auto* y=static_cast<const float*>(output.data.ptr);for(UINT i=0;i<total;++i)EXIT_ERROR_CHECK_NE(std::max(0.0f,x[i]),y[i],"Large input/output mismatch");
    std::cout<<"[large-io-218-input] input_bytes="<<total*4<<" profile="<<cfg.name<<" pass="<<pass<<" max_abs_diff=0 run_ms="<<ms<<" passed"<<std::endl;
   }
  }
 }
 std::cout<<"[large-io-218] passed"<<std::endl;
}
}
