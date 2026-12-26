#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <core/Network.h>
#include <Kernel/generic/perf.h>
#include <image/ModelImage.h>
#include <ops.h>
#include <trustinfer.h>
#include "model_timing.h"
#include "test_support.h"
#include "cora_fixture.h"
using namespace Kernel;
using namespace Kernel::core;
namespace confinfer_demo {
namespace {
uint32_t random_state=0x007c0a;
float random_value(float scale){random_state^=random_state<<13;random_state^=random_state>>17;random_state^=random_state<<5;return (float(random_state>>8)/8388608.0f-1.0f)*scale;}
uint64_t fingerprint(const void* data,size_t n){uint64_t h=UINT64_C(14695981039346656037);auto* b=static_cast<const uint8_t*>(data);for(size_t i=0;i<n;++i){h^=b[i];h*=UINT64_C(1099511628211);}return h;}
std::vector<double> double_model(const float* x,const float* w0,const float* w1){
 std::vector<double> projection(CORA_NODES*16),hidden(projection.size()),second(CORA_NODES*7),out(second.size());
 for(UINT n=0;n<CORA_NODES;++n)for(UINT f=0;f<16;++f){double v=0;for(UINT k=0;k<1433;++k)v+=double(x[n*1433+k])*w0[f*1433+k];projection[n*16+f]=v;}
 for(UINT n=0;n<CORA_NODES;++n)for(UINT f=0;f<16;++f){double v=0;for(UINT j=cora_rowptr[n];j<cora_rowptr[n+1];++j)v+=double(cora_weights[j])*projection[cora_columns[j]*16+f];hidden[n*16+f]=std::max(0.0,v);}
 for(UINT n=0;n<CORA_NODES;++n)for(UINT f=0;f<7;++f){double v=0;for(UINT k=0;k<16;++k)v+=hidden[n*16+k]*w1[f*16+k];second[n*7+f]=v;}
 for(UINT n=0;n<CORA_NODES;++n)for(UINT f=0;f<7;++f){double v=0;for(UINT j=cora_rowptr[n];j<cora_rowptr[n+1];++j)v+=double(cora_weights[j])*second[cora_columns[j]*7+f];out[n*7+f]=v;}
 return out;
}
}
void run_model_007_gcn(){
 Value_t symbol({CORA_NODES,1433}),input({CORA_NODES,1433});input.alloc();
 Linear first(1433,16,false),second(16,7,false);CsrAggregate agg0(CORA_NODES,CORA_NNZ),agg1(CORA_NODES,CORA_NNZ);ReLU relu(false);
 auto& p0=first(symbol);auto& a0=agg0(p0.output());auto& h=relu(a0.output());auto& p1=second(h.output());
 for(auto role:{ParamRole::CSR_ROWPTR,ParamRole::CSR_COLUMNS,ParamRole::CSR_WEIGHTS})
  EXIT_ERROR_CHECK_EQ(false,agg1.shareParameter(role,a0),"GCN graph sharing failed");
 auto& a1=agg1(p1.output());for(auto* l:{&p0,&a0,&h,&p1,&a1})l->requireTEE();
 std::memcpy(a0.param(ParamRole::CSR_ROWPTR)->ptr,cora_rowptr,sizeof(cora_rowptr));
 std::memcpy(a0.param(ParamRole::CSR_COLUMNS)->ptr,cora_columns,sizeof(cora_columns));
 std::memcpy(a0.param(ParamRole::CSR_WEIGHTS)->ptr,cora_weights,sizeof(cora_weights));
 random_state=0x007c0a;auto* x=static_cast<float*>(input.data.ptr);for(UINT i=0;i<input.data.shape.size;++i)x[i]=random_value(.25f);
 auto* w0=static_cast<float*>(p0.param(ParamRole::WEIGHT)->ptr);auto* w1=static_cast<float*>(p1.param(ParamRole::WEIGHT)->ptr);
 for(UINT i=0;i<1433*16;++i)w0[i]=random_value(.02f);
 for(UINT i=0;i<16*7;++i)w1[i]=random_value(.02f);
 std::cout<<"[model-007] architecture=Kipf-Welling-GCN nodes=2708 input=1433 hidden=16 classes=7 csr_edges=13264 parameters=23040 dropout=0 bias=0 input_fnv1a64="<<std::hex<<fingerprint(x,input.data.shape.size*4U)<<" w0_fnv1a64="<<fingerprint(w0,1433*16*4)<<" w1_fnv1a64="<<fingerprint(w1,16*7*4)<<std::dec<<std::endl;
 const auto expected=double_model(x,w0,w1);Graph graph({{"features",symbol}},{{"logits",a1.output()}});
 using Profile=image::ModelImagePlanProfile;struct Config{Profile p;const char* name;UINT slots;};
 const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},{Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
 auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));EXIT_ERROR_CHECK_EQ(nullptr,tee,"GCN TEE backend");
 std::vector<float> reference;
 for(const auto& cfg:configs){
  tee->setImagePlanProfile(cfg.p);tee->setParallelWorkerCount(cfg.slots);
  {PartitionGraph parts;parts.build(graph);image::ModelImageBuilder builder;auto im=builder.build(0xc0de0007U,parts.parts(),cfg.p,0,0,cfg.slots);
   EXIT_ERROR_CHECK_EQ(false,im.valid(),"GCN Image invalid");EXIT_ERROR_CHECK_NE(5U,im.header()->param_desc_count,"GCN shared CSR duplicated");
   UINT sparse=0,packed=0;for(UINT p=0;p<im.header()->partition_count;++p){auto* b=im.partitionStatic(im.partitionTable()[p]);auto* ph=reinterpret_cast<const confinfer_partition_image_header_t*>(b);auto* units=reinterpret_cast<const confinfer_model_image_execution_unit_t*>(b+ph->execution_unit_off);auto* kernels=reinterpret_cast<const confinfer_model_image_kernel_config_t*>(b+ph->kernel_config_off);
    for(UINT u=0;u<ph->execution_unit_count;++u){UINT k=kernels[units[u].kernel_config_id].kernel_id;sparse+=k==CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM;packed+=k==CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8;}}
   EXIT_ERROR_CHECK_NE(cfg.p==Profile::REFERENCE?0U:2U,sparse,"GCN sparse path missing");EXIT_ERROR_CHECK_NE(cfg.p==Profile::REFERENCE?0U:2U,packed,"GCN linear path missing");
   std::cout<<"[model-007] profile="<<cfg.name<<" image_bytes="<<im.size()<<" parameter_bytes="<<im.header()->param_data_size<<" csr_spmm="<<sparse<<" packed_linear="<<packed<<std::endl;
  }
  Network network(graph);network.prepare();validate_all_tee_plan(network);Value_t output;
  auto stats=perf::run(std::string("model-007/")+cfg.name,[&]{network.run({&input},{&output});},model_timing());
  std::cout<<"[model-007] profile="<<cfg.name<<' '<<perf::format_stats(stats)<<std::endl;
  EXIT_ERROR_CHECK_NE(UINT(CORA_NODES*7),output.data.shape.size,"GCN output shape");auto* y=static_cast<const float*>(output.data.ptr);
  double max_abs=0,double_abs=0;
  for(UINT i=0;i<output.data.shape.size;++i){double e=std::abs(y[i]-expected[i]);double_abs=std::max(double_abs,e);EXIT_ERROR_CHECK_EQ(false,std::isfinite(y[i])&&e<=1e-5+1e-4*std::abs(expected[i]),"GCN double oracle mismatch");if(!reference.empty()){e=std::abs(double(y[i])-reference[i]);max_abs=std::max(max_abs,e);EXIT_ERROR_CHECK_EQ(true,e>1e-5+1e-4*std::abs(reference[i]),"GCN reference mismatch");}}
  if(reference.empty())reference.assign(y,y+output.data.shape.size);
  network.run({&input},{&output});for(UINT i=0;i<output.data.shape.size;++i)EXIT_ERROR_CHECK_EQ(true,std::abs(double(static_cast<float*>(output.data.ptr)[i])-expected[i])>1e-5+1e-4*std::abs(expected[i]),"GCN resident repeat mismatch");
  std::cout<<"[model-007] profile="<<cfg.name<<" max_abs_diff="<<max_abs<<" max_double_abs="<<double_abs<<" resident_repeat=passed"<<std::endl;
 }
 std::cout<<"[model-007] passed"<<std::endl;
}
}
