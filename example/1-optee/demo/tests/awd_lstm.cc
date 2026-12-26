#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <core/Network.h>
#include <Kernel/generic/perf.h>
#include <image/ModelImage.h>
#include <trustinfer.h>
#include "model_timing.h"
#include "test_support.h"
#include "awd_lstm_graph.h"
namespace confinfer_demo {
namespace {
uint64_t awd_hash(const void* data,size_t bytes){uint64_t hash=UINT64_C(14695981039346656037);auto* p=static_cast<const unsigned char*>(data);for(size_t i=0;i<bytes;++i){hash^=p[i];hash*=UINT64_C(1099511628211);}return hash;}
}
void run_model_006_awd_lstm(){
 constexpr UINT vocab=33278,embedding_width=400,steps=32;
 const UINT widths[]={1150,1150,400};
 AWDGraph model;Value_t token_symbol({steps});token_symbol.data.dtype=DataType::INT32;
 auto& embedding=model.op<Embedding>(vocab,embedding_width)(token_symbol);Value_t* sequence=&model.keep(embedding);
 std::vector<std::unique_ptr<Value_t>> state_symbols,states;
 for(UINT i=0;i<3;++i){
  for(UINT j=0;j<2;++j){state_symbols.push_back(std::make_unique<Value_t>(std::initializer_list<UINT>{1,widths[i]}));states.push_back(std::make_unique<Value_t>(std::initializer_list<UINT>{1,widths[i]}));states.back()->alloc();std::fill_n(static_cast<float*>(states.back()->data.ptr),widths[i],0.0f);}
  sequence=&model.lstm(*sequence,*state_symbols[2*i],*state_symbols[2*i+1],steps,i?widths[i-1]:embedding_width,widths[i]);
 }
 auto& decoder=model.op<Linear>(embedding_width,vocab,true);
 EXIT_ERROR_CHECK_EQ(false,decoder.shareParameter(ParamRole::WEIGHT,embedding),"AWD tied embedding/decoder");
 auto& logits=model.keep(decoder(*sequence));
 uint64_t params_hash=0;const uint64_t count=model.initialize(0x65000601U,&params_hash);
 EXIT_ERROR_CHECK_NE(UINT64_C(33556078),count,"AWD standard parameter count");
 Graph graph;graph.addInput("tokens",token_symbol);
 for(UINT i=0;i<6;++i)graph.addInput("initial_state_"+std::to_string(i),*state_symbols[i]);
 graph.addOutput("logits",logits);for(UINT i=0;i<3;++i){graph.addOutput("hidden_"+std::to_string(i),*model.final_h[i]);graph.addOutput("cell_"+std::to_string(i),*model.final_c[i]);}graph.build();
 std::cout<<"[model-006] architecture=AWD-LSTM vocab="<<vocab<<" embedding=400 hidden=1150,1150,400 layers=3 batch=1 steps=32 tied_weights=1 dropout=0 parameters="<<count<<" parameters_fnv1a64="<<std::hex<<params_hash<<std::dec<<std::endl;
 Value_t tokens({steps});tokens.data.dtype=DataType::INT32;tokens.alloc();auto* ids=static_cast<int32_t*>(tokens.data.ptr);for(UINT i=0;i<steps;++i)ids[i]=(i*997+17)%vocab;
 std::cout<<"[model-006] input_fnv1a64="<<std::hex<<awd_hash(ids,steps*sizeof(int32_t))<<std::dec<<std::endl;
 std::vector<Value_t*> inputs{&tokens};for(auto& s:states)inputs.push_back(s.get());
 using Profile=image::ModelImagePlanProfile;struct Config{Profile p;const char* name;UINT slots;};
 const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},{Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
 auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));EXIT_ERROR_CHECK_EQ(nullptr,tee,"AWD TEE backend missing");
 const bool capacity=std::getenv("CONFINFER_CAPACITY_ONLY")!=nullptr;
 std::vector<std::vector<float>> reference;
 for(const auto& cfg:configs){
  tee->setImagePlanProfile(cfg.p);tee->setParallelWorkerCount(cfg.slots);
  {
   PartitionGraph parts;parts.build(graph);image::ModelImageBuilder builder;
   auto image=builder.build(0xc0de0006U,parts.parts(),cfg.p,0,0,cfg.slots);EXIT_ERROR_CHECK_EQ(false,image.valid(),"AWD Image invalid");
   const auto* h=image.header();UINT units=0,computes=0,packed_linear=0,embedding_rows=0,gate_barriers_saved=0;
   for(UINT p=0;p<h->partition_count;++p){auto* ph=reinterpret_cast<const confinfer_partition_image_header_t*>(image.partitionStatic(image.partitionTable()[p]));units+=ph->execution_unit_count;computes+=ph->compute_count;
    auto* base=reinterpret_cast<const uint8_t*>(ph);
    auto* compute=reinterpret_cast<const confinfer_model_image_compute_t*>(base+ph->compute_off);
    for (UINT j=0;j<ph->compute_count;++j) {
     const auto& head=compute[j];
     if (head.group_kind==CONFINFER_PHASE_POINTWISE_CHAIN && head.range[0]<=head.tile[0]) {
      EXIT_ERROR_CHECK_EQ(true,head.group_span<2 || head.group_span>CONFINFER_GATE_CHAIN_MAX,"Invalid gate group");
      gate_barriers_saved+=head.group_span-1U;
     }
    }
    auto* execution=reinterpret_cast<const confinfer_model_image_execution_unit_t*>(base+ph->execution_unit_off);
    auto* configs=reinterpret_cast<const confinfer_model_image_kernel_config_t*>(base+ph->kernel_config_off);
    for(UINT u=0;u<ph->execution_unit_count;++u){const auto kernel=configs[execution[u].kernel_config_id].kernel_id;packed_linear+=kernel==CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8;embedding_rows+=kernel==CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS;}
   }
   EXIT_ERROR_CHECK_NE(cfg.p==Profile::REFERENCE?0U:100U,packed_linear,"AWD packed Linear path coverage");
   EXIT_ERROR_CHECK_NE(cfg.p==Profile::REFERENCE?0U:1U,embedding_rows,"AWD embedding path coverage");
   EXIT_ERROR_CHECK_NE(cfg.p==Profile::REFERENCE?0U:1U,h->parameter_view_count,"AWD tied decoder packing view");
   EXIT_ERROR_CHECK_NE(cfg.slots>1,gate_barriers_saved>0,"AWD gate chain coverage");
   std::cout<<"[model-006] profile="<<cfg.name<<" image_bytes="<<h->total_size<<" static_span_bytes="<<h->static_span_size<<" runtime_span_bytes="<<h->runtime_span_size<<" parameter_bytes="<<h->param_data_size<<" parameters="<<h->param_desc_count<<" views="<<h->parameter_view_count<<" partitions="<<h->partition_count<<" units="<<units<<" computes="<<computes<<" packed_linear="<<packed_linear<<" embedding_rows="<<embedding_rows<<" gate_barriers_saved="<<gate_barriers_saved<<std::endl;
  }
  if(capacity)continue;
  Network network(graph);network.prepare();validate_all_tee_plan(network);
  Value_t output,h0,c0,h1,c1,h2,c2;std::vector<Value_t*> outputs{&output,&h0,&c0,&h1,&c1,&h2,&c2};
  const auto timing=perf::run(std::string("model-006/")+cfg.name,[&](){network.run(inputs,outputs);},model_timing());
  std::cout<<"[model-006] profile="<<cfg.name<<' '<<perf::format_stats(timing)<<std::endl;
  EXIT_ERROR_CHECK_NE(steps*vocab,output.data.shape.size,"AWD all-step logits missing");
  const UINT expected_elements[]={steps*vocab,1150,1150,1150,1150,400,400};
  for(size_t o=0;o<outputs.size();++o)EXIT_ERROR_CHECK_NE(expected_elements[o],outputs[o]->data.shape.size,"AWD output/state shape");
  double max_abs=0,max_relative=0;uint64_t hash=0;
  for(size_t o=0;o<outputs.size();++o){const auto* p=static_cast<const float*>(outputs[o]->data.ptr);const UINT n=outputs[o]->data.shape.size;EXIT_ERROR_CHECK_EQ(nullptr,p,"AWD missing output");
   for(UINT j=0;j<n;++j){EXIT_ERROR_CHECK_EQ(false,std::isfinite(p[j]),"AWD nonfinite result");if(!reference.empty()){EXIT_ERROR_CHECK_NE(size_t(n),reference[o].size(),"AWD output changed shape");const double error=std::abs(double(p[j])-reference[o][j]);max_abs=std::max(max_abs,error);max_relative=std::max(max_relative,error/std::max(std::abs(double(reference[o][j])),1e-6));EXIT_ERROR_CHECK_EQ(true,error>1e-4+1e-4*std::abs(reference[o][j]),"AWD reference mismatch");}}
   hash^=awd_hash(p,size_t(n)*sizeof(float));
  }
  if(reference.empty())for(auto* out:outputs){auto* p=static_cast<const float*>(out->data.ptr);reference.emplace_back(p,p+out->data.shape.size);}
  std::cout<<"[model-006] profile="<<cfg.name<<" max_abs_diff="<<max_abs<<" max_relative_diff="<<max_relative<<" output_fnv1a64="<<std::hex<<hash<<std::dec<<std::endl;
 }
 std::cout<<(capacity?"[model-006-capacity] passed":"[model-006] passed")<<std::endl;
}
}
