#include <algorithm>
#include <chrono>
#include <cmath>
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
float embedding_weight(UINT i) { return float(int((i*13)%127)-63)/128.0f; }
void embedding_rejections() {
 Value_t symbol({2},DataType::INT32);Embedding op(3,7);auto& layer=op(symbol);layer.requireTEE();
 Graph graph({{"ids",symbol}},{{"rows",layer.output()}});PartitionGraph parts;parts.build(graph);
 for(UINT i=0;i<21;++i)static_cast<float*>(layer.param(ParamRole::WEIGHT)->ptr)[i]=embedding_weight(i);
 for(auto profile:{image::ModelImagePlanProfile::REFERENCE,image::ModelImagePlanProfile::DYNAMIC_DATA,image::ModelImagePlanProfile::PARALLEL}){
  const UINT slots=profile==image::ModelImagePlanProfile::PARALLEL?4U:1U;
  image::ModelImageBuilder builder;auto im=builder.build(0xc0de0216U,parts.parts(),profile,0,0,slots);
  EXIT_ERROR_CHECK_EQ(false,im.valid(),"Embedding boundary Image invalid");
  EXIT_ERROR_CHECK_NE(1U,im.header()->partition_count,"Embedding boundary TEE partition count");
  EXIT_ERROR_CHECK_NE(CONFINFER_MODEL_IMAGE_VERSION_MINOR,im.header()->version_minor,"Embedding compiled Image ABI mismatch");
  auto bridge=bridges::createCompiledTEEBridge();EXIT_ERROR_CHECK_EQ(false,bridge&&bridge->open(),"Embedding boundary bridge");
  UINT effective=0;EXIT_ERROR_CHECK_EQ(false,bridge->configureParallelWorkers(slots,&effective),"Embedding boundary slots");
  for(int bad:{-1,3}){
   EXIT_ERROR_CHECK_EQ(false,bridge->loadModelImage(0xc0de0216U,im),"Embedding boundary load");
   int32_t ids[]={0,bad};float output[14]={};bridges::ExecIOBlob io;
   io.input_data=reinterpret_cast<const uint8_t*>(ids);io.input_bytes=sizeof(ids);io.input_count=1;
   io.output_data=reinterpret_cast<uint8_t*>(output);io.output_bytes=sizeof(output);io.output_count=1;
   const bool ok=slots==4?bridge->executePartitionParallel(0xc0de0216U,im.partitionTable()[0].partition_id,io):bridge->executePartition(0xc0de0216U,im.partitionTable()[0].partition_id,io);
   EXIT_ERROR_CHECK_EQ(true,ok,"Embedding invalid index accepted");
   EXIT_ERROR_CHECK_EQ(false,bridge->unloadModel(0xc0de0216U,true),"Embedding failed execution unload");
   EXIT_ERROR_CHECK_EQ(false,bridge->loadModelImage(0xc0de0216U,im),"Embedding reload after failure");
   ids[1]=2;
   const bool recovered=slots==4?bridge->executePartitionParallel(0xc0de0216U,im.partitionTable()[0].partition_id,io):bridge->executePartition(0xc0de0216U,im.partitionTable()[0].partition_id,io);
   EXIT_ERROR_CHECK_EQ(false,recovered,"Embedding reload execution");
   for(UINT i=0;i<14;++i)EXIT_ERROR_CHECK_NE(embedding_weight((i/7)*14+i%7),output[i],"Embedding recovery output");
   EXIT_ERROR_CHECK_EQ(false,bridge->unloadModel(0xc0de0216U,true),"Embedding recovery unload");
   std::cout<<"[embedding-216-reject] profile="<<static_cast<UINT>(profile)<<" index="<<bad<<" passed"<<std::endl;
  }
  bridge->close();
 }
}
void embedding_case(UINT group) {
 const UINT rows=group==0?32:group==1?1024:5,width=group==0?400:group==1?256:7,vocab=37;
 Value_t symbol({rows}),input({rows});symbol.data.dtype=DataType::INT32;input.data.dtype=DataType::INT32;input.alloc();
 Embedding embedding(vocab,width);auto& table=embedding(symbol);table.requireTEE();
 Linear decoder(width,vocab,true);
 EXIT_ERROR_CHECK_EQ(false,decoder.shareParameter(ParamRole::WEIGHT,table),"Embedding tied decoder binding");
 auto& projection=decoder(table.output());projection.requireTEE();
 Graph graph;graph.addInput("ids",symbol);graph.addOutput("rows",table.output());graph.addOutput("logits",projection.output());graph.build();
 using Profile=image::ModelImagePlanProfile;
 struct Config{Profile p;const char* name;UINT slots;};
 const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},{Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
 auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
 EXIT_ERROR_CHECK_EQ(nullptr,tee,"Embedding TEE backend missing");
 for(const auto& cfg:configs){
  for(UINT i=0;i<vocab*width;++i)static_cast<float*>(table.param(ParamRole::WEIGHT)->ptr)[i]=embedding_weight(i);
  for(UINT i=0;i<vocab;++i)static_cast<float*>(projection.param(ParamRole::BIAS)->ptr)[i]=float(i)/64;
  tee->setImagePlanProfile(cfg.p);tee->setParallelWorkerCount(cfg.slots);
  Network network(graph);network.prepare();validate_all_tee_plan(network);
  image::ModelImageBuilder builder;auto im=builder.build(0xc0de0216U,network.partGraph().parts(),cfg.p,0,0,cfg.slots);
  EXIT_ERROR_CHECK_EQ(false,im.valid(),"Embedding Image invalid");
  EXIT_ERROR_CHECK_NE(2U,im.header()->param_desc_count,"Embedding tied parameters duplicated");
  EXIT_ERROR_CHECK_NE(cfg.p==Profile::REFERENCE?0U:1U,im.header()->parameter_view_count,"Embedding decoder view missing");
  std::fill_n(static_cast<float*>(table.param(ParamRole::WEIGHT)->ptr),vocab*width,1000.0f);
  for(UINT pass=0;pass<3;++pass){
   auto* ids=static_cast<int32_t*>(input.data.ptr);for(UINT i=0;i<rows;++i)ids[i]=(i*11+(pass==1?17:0))%vocab;
   Value_t values,logits;
   const auto start=std::chrono::steady_clock::now();network.run({&input},{&values,&logits});
   const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
   EXIT_ERROR_CHECK_NE(rows*width,values.data.shape.size,"Embedding result shape");
   EXIT_ERROR_CHECK_NE(rows*vocab,logits.data.shape.size,"Embedding decoder shape");
   double max_abs=0;
   for(UINT row=0;row<rows;++row){
    for(UINT j=0;j<width;++j)EXIT_ERROR_CHECK_NE(embedding_weight(ids[row]*width+j),static_cast<float*>(values.data.ptr)[row*width+j],"Embedding row mismatch");
    for(UINT j=0;j<vocab;++j){
     double expected=double(j)/64;
     for(UINT k=0;k<width;++k)expected+=double(embedding_weight(ids[row]*width+k))*embedding_weight(j*width+k);
     double error=std::abs(static_cast<float*>(logits.data.ptr)[row*vocab+j]-expected);max_abs=std::max(max_abs,error);
     EXIT_ERROR_CHECK_EQ(false,std::isfinite(static_cast<float*>(logits.data.ptr)[row*vocab+j])&&error<=1e-4+1e-5*std::abs(expected),"Embedding decoder oracle mismatch");
    }
   }
   std::cout<<"[embedding-216] group="<<group<<" profile="<<cfg.name<<" pass="<<pass<<" rows="<<rows<<" width="<<width<<" max_abs_diff="<<max_abs<<" run_ms="<<ms<<" passed"<<std::endl;
  }
 }
}
}
void run_embedding_oracle(){embedding_rejections();for(UINT g=0;g<3;++g)embedding_case(g);std::cout<<"[embedding-216] passed"<<std::endl;}
}
