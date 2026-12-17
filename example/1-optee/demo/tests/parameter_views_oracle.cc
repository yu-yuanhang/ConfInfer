#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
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
using Profile=image::ModelImagePlanProfile;
float weight(UINT i) { return float(int((i*13)%31)-15)/64.0f; }
float bias(UINT i,UINT branch) { return float(int((i*3+branch*11)%19)-9)/32.0f; }
void run_views(UINT group) {
 const bool chain=group==3,has_bias=group!=2,same_bias=group!=1;
 const UINT k=7,n=chain?7:9,m=2,count=chain?32:2;
 Value_t symbol({m,k}),input({m,k});input.alloc();
 Linear first(k,n,has_bias),second(k,n,has_bias);
 auto& a=first(symbol);a.requireTEE();
 if (!chain) {
  EXIT_ERROR_CHECK_EQ(false,second.shareParameter(ParamRole::WEIGHT,a),"View weight bind");
  if(has_bias&&same_bias) EXIT_ERROR_CHECK_EQ(false,second.shareParameter(ParamRole::BIAS,a),"View bias bind");
 }
 std::vector<Layer*> linears{&a};
 for(UINT i=1;i<count;++i) {
  auto& b=chain?first(linears.back()->output()):second(symbol);b.requireTEE();linears.push_back(&b);
 }
 ReLU relu(false);auto& activation=relu(linears.back()->output());activation.requireTEE();
 ConcatParam native({n,k},0,true);
 EXIT_ERROR_CHECK_EQ(false,native.shareParameter(ParamRole::WEIGHT,a),"Native weight bind");
 auto& raw=native(symbol);raw.requireTEE();
 Graph graph;graph.addInput("input",symbol);graph.addOutput("linear",activation.output());
 graph.addOutput("native",raw.output());if(!chain)graph.addOutput("first",a.output());graph.build();
 auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
 EXIT_ERROR_CHECK_EQ(nullptr,tee,"TEE backend missing");
 struct Config{Profile profile;const char* name;UINT slots;};
 const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},
 {Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
 for(const auto& cfg:configs) {
  for(UINT i=0;i<k*n;++i)static_cast<float*>(a.param(ParamRole::WEIGHT)->ptr)[i]=weight(i);
  if(has_bias)for(UINT b=0;b<linears.size();++b)for(UINT i=0;i<n;++i)
   static_cast<float*>(linears[b]->param(ParamRole::BIAS)->ptr)[i]=bias(i,same_bias?0:b);
  tee->setImagePlanProfile(cfg.profile);tee->setParallelWorkerCount(cfg.slots);
  Network network(graph);
  if(group==4){PartitionBuildOptions options;options.maxLayers=1;network.setPartOpts(options);}
  network.prepare();validate_all_tee_plan(network);
  image::ModelImageBuilder builder;
  auto image=builder.build(0xc0de0215U,network.partGraph().parts(),cfg.profile,0,0,cfg.slots);
  EXIT_ERROR_CHECK_EQ(false,image.valid(),"View Image invalid");
  const UINT views=cfg.profile==Profile::REFERENCE?0:(same_bias?1:2);
  EXIT_ERROR_CHECK_NE(views,image.header()->parameter_view_count,"View dedup count");
  EXIT_ERROR_CHECK_NE(views?count:0,image.header()->parameter_binding_count,"View consumer count");
  for(UINT i=0;i<image.header()->param_desc_count;++i)if(image.paramDescs()[i].param_id==a.paramId(ParamRole::WEIGHT))
   EXIT_ERROR_CHECK_NE(k*n*4U,image.paramDescs()[i].storage_size,"Native weight capacity changed");
  if(group==0 && cfg.profile==Profile::DYNAMIC_DATA) {
   for(UINT bad=0;bad<3;++bad){
    auto broken=image;
    auto* v=reinterpret_cast<confinfer_model_image_parameter_view_t*>(broken.data()+broken.header()->parameter_view_off);
    if(bad==0)v[0].family=UINT32_MAX;
    if(bad==1)v[0].data_offset=broken.paramDescs()[0].data_offset;
    if(bad==2)v[0].byte_size=UINT32_MAX;
    EXIT_ERROR_CHECK_EQ(true,broken.valid(),"Invalid view layout accepted");
    std::cout<<"[parameter-views-215-layout-reject] case="<<bad<<" passed"<<std::endl;
   }
   network.teardown();
   auto bridge=bridges::createCompiledTEEBridge();
   EXIT_ERROR_CHECK_EQ(false,bridge && bridge->open(),"View rejection bridge open");
   for(UINT bad=0;bad<4;++bad){
    auto broken=image;
    auto* v=reinterpret_cast<confinfer_model_image_parameter_view_t*>(broken.data()+broken.header()->parameter_view_off);
    auto* bindings=reinterpret_cast<confinfer_model_image_parameter_binding_t*>(broken.data()+broken.header()->parameter_binding_off);
    if(bad==0)v[0].weight_id=CONFINFER_INVALID_PARAM_ID;
    if(bad==1)v[0].bias_id=v[0].weight_id;
    if(bad==2)bindings[0].view_id=broken.header()->parameter_view_count;
    if(bad==3)bindings[1]=bindings[0];
    EXIT_ERROR_CHECK_EQ(false,broken.valid(),"Rejection did not reach TEE boundary");
    EXIT_ERROR_CHECK_EQ(true,bridge->loadModelImage(0xc0de0215U,broken),"TEE accepted invalid parameter view");
    std::cout<<"[parameter-views-215-reject] case="<<bad<<" passed"<<std::endl;
   }
   EXIT_ERROR_CHECK_EQ(false,bridge->loadModelImage(0xc0de0215U,image),"Valid view reload after failures");
   EXIT_ERROR_CHECK_EQ(false,bridge->unloadModel(0xc0de0215U,true),"Valid view reload unload");
   bridge->close();
   network.prepare();
  }
  std::fill_n(static_cast<float*>(a.param(ParamRole::WEIGHT)->ptr),k*n,1000.0f);
  for(UINT pass=0;pass<2;++pass) {
   auto* x=static_cast<float*>(input.data.ptr);
   for(UINT i=0;i<m*k;++i)x[i]=float(int((i*7+pass*13)%41)-20)/32.0f;
   std::vector<double> previous(x,x+m*k),first_expected;
   for(UINT b=0;b<count;++b) {
    std::vector<double> y(m*n);
    for(UINT row=0;row<m;++row)for(UINT j=0;j<n;++j){
     double sum=has_bias?bias(j,same_bias?0:b):0;
     for(UINT z=0;z<k;++z)sum+=(chain?previous[row*k+z]:x[row*k+z])*weight(j*k+z);
     y[row*n+j]=sum;
    }
    if(!b)first_expected=y;previous=std::move(y);
   }
   Value_t output,native_output,first_output;
   std::vector<Value_t*> outs{&output,&native_output};if(!chain)outs.push_back(&first_output);
   const auto start=std::chrono::steady_clock::now();network.run(std::vector<Value_t*>{&input},outs);
   const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
   double max_abs=0;
   for(UINT i=0;i<m*n;++i){
    const double expected=std::max(0.0,previous[i]);const float actual=static_cast<float*>(output.data.ptr)[i];
    const double error=std::abs(actual-expected);max_abs=std::max(max_abs,error);
    EXIT_ERROR_CHECK_EQ(false,std::isfinite(actual)&&error<=1e-5+1e-5*std::abs(expected),"View double oracle mismatch");
    if(!chain) EXIT_ERROR_CHECK_EQ(false,std::abs(static_cast<float*>(first_output.data.ptr)[i]-first_expected[i])<=1e-5,"First view mismatch");
   }
   EXIT_ERROR_CHECK_NE((n+m)*k,native_output.data.shape.size,"Native output shape");
   auto* actual=static_cast<float*>(native_output.data.ptr);
   for(UINT i=0;i<n*k;++i)EXIT_ERROR_CHECK_NE(weight(i),actual[i],"Native data destroyed by packing");
   for(UINT i=0;i<m*k;++i)EXIT_ERROR_CHECK_NE(x[i],actual[n*k+i],"Native activation changed");
   std::cout<<"[parameter-views-215] group="<<group<<" profile="<<cfg.name<<" pass="<<pass
    <<" views="<<views<<" consumers="<<count<<" max_abs_diff="<<max_abs<<" run_ms="<<ms<<" passed"<<std::endl;
  }
 }
}
}
void run_parameter_views_oracle(){for(UINT group=0;group<5;++group)run_views(group);std::cout<<"[parameter-views-215] passed"<<std::endl;}
}
