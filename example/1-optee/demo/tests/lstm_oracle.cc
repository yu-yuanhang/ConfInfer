#include <algorithm>
#include <cmath>
#include <iostream>
#include <core/Network.h>
#include <trustinfer.h>
#include "test_support.h"
#include "awd_lstm_graph.h"
namespace confinfer_demo {
void run_lstm_oracle(){
 const UINT steps=3,width=5,hidden=7;
 AWDGraph model;Value_t xs({steps,width}),hs({1,hidden}),cs({1,hidden});
 auto& sequence=model.lstm(xs,hs,cs,steps,width,hidden);model.initialize(0x65021701U);
 Graph graph({{"x",xs},{"h",hs},{"c",cs}},{{"sequence",sequence},{"h",*model.final_h[0]},{"c",*model.final_c[0]}});
 auto data=[](Layer* l,ParamRole r){return static_cast<const float*>(l->param(r)->ptr);};
 const auto& layer=model.recurrent[0];
 std::vector<float> wi(data(layer.input,ParamRole::WEIGHT),data(layer.input,ParamRole::WEIGHT)+4*hidden*width);
 std::vector<float> wh(data(layer.hidden,ParamRole::WEIGHT),data(layer.hidden,ParamRole::WEIGHT)+4*hidden*hidden);
 std::vector<float> bi(data(layer.input,ParamRole::BIAS),data(layer.input,ParamRole::BIAS)+4*hidden);
 std::vector<float> bh(data(layer.hidden,ParamRole::BIAS),data(layer.hidden,ParamRole::BIAS)+4*hidden);
 using Profile=image::ModelImagePlanProfile;struct Config{Profile p;const char* name;UINT slots;};
 const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},{Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
 auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));EXIT_ERROR_CHECK_EQ(nullptr,tee,"LSTM TEE backend");
 Value_t x({steps,width}),h0({1,hidden}),c0({1,hidden});x.alloc();h0.alloc();c0.alloc();
 for(const auto& cfg:configs){
  tee->setImagePlanProfile(cfg.p);tee->setParallelWorkerCount(cfg.slots);Network network(graph);network.prepare();validate_all_tee_plan(network);
  for(UINT pass=0;pass<3;++pass){
   float* input=static_cast<float*>(x.data.ptr);float* ih=static_cast<float*>(h0.data.ptr);float* ic=static_cast<float*>(c0.data.ptr);
   for(UINT i=0;i<steps*width;++i)input[i]=float(int((i*7+(pass==1?13:0))%29)-14)/16;
   for(UINT i=0;i<hidden;++i){ih[i]=float(i+1)*(pass==1?-0.03f:0.02f);ic[i]=float(i+2)*(pass==1?0.04f:-0.01f);}
   std::vector<double> h(ih,ih+hidden),c(ic,ic+hidden),expected;
   for(UINT t=0;t<steps;++t){std::vector<double> gates(4*hidden);
    for(UINT j=0;j<4*hidden;++j){double v=double(bi[j])+bh[j];for(UINT k=0;k<width;++k)v+=double(wi[j*width+k])*input[t*width+k];for(UINT k=0;k<hidden;++k)v+=double(wh[j*hidden+k])*h[k];gates[j]=v;}
    for(UINT j=0;j<hidden;++j){auto sigmoid=[](double v){return 1/(1+std::exp(-v));};c[j]=sigmoid(gates[hidden+j])*c[j]+sigmoid(gates[j])*std::tanh(gates[2*hidden+j]);h[j]=sigmoid(gates[3*hidden+j])*std::tanh(c[j]);}
    expected.insert(expected.end(),h.begin(),h.end());
   }
   Value_t y,ho,co;network.run({&x,&h0,&c0},{&y,&ho,&co});double max_abs=0;
   auto check=[&](const Value_t& actual,const std::vector<double>& want){EXIT_ERROR_CHECK_NE(want.size(),size_t(actual.data.shape.size),"LSTM output size");auto* p=static_cast<const float*>(actual.data.ptr);for(size_t j=0;j<want.size();++j){double e=std::abs(p[j]-want[j]);max_abs=std::max(max_abs,e);EXIT_ERROR_CHECK_EQ(false,std::isfinite(p[j])&&e<=1e-5+1e-5*std::abs(want[j]),"LSTM independent double oracle");}};
   check(y,expected);check(ho,h);check(co,c);
   std::cout<<"[lstm-217] profile="<<cfg.name<<" pass="<<pass<<" max_abs_diff="<<max_abs<<" passed"<<std::endl;
  }
 }
 std::cout<<"[lstm-217] passed"<<std::endl;
}
}
