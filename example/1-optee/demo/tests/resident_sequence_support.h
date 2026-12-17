#ifndef CONFINFER_DEMO_RESIDENT_SEQUENCE_H
#define CONFINFER_DEMO_RESIDENT_SEQUENCE_H
#include <bridges/ExecBridge_TEE.h>
#include <core/PartitionGraph.h>
#include <image/ModelImage.h>
#include <chrono>
#include <cstring>
#include <map>
#include <vector>
namespace confinfer_demo { namespace resident {
using namespace Kernel;using namespace Kernel::core;
using Profile=image::ModelImagePlanProfile;
struct Config {Profile profile;const char* name;UINT slots;};
inline const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},
    {Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
inline double ms(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
struct Session {
    std::unique_ptr<bridges::ExecBridge_TEE> bridge;
    std::vector<ExecPartition> parts;
    std::vector<std::map<UINT,UINT>> input_ids;
    UINT model=0xc0de0008;Config config;
    explicit Session(Graph& prefill,Graph& decode,const Config& c):config(c){
        for(Graph* g:{&prefill,&decode}){PartitionGraph pg;pg.build(*g);
            const ExecPartition* entry=nullptr;
            for(const auto& part:pg.parts())if(part.domain()==ExecutionDomain::ED_CPU_TEE){
                EXIT_ERROR_CHECK_NE(nullptr,entry,"Resident sequence requires one TEE partition per entry");
                entry=&part;
            }
            EXIT_ERROR_CHECK_EQ(nullptr,entry,"Resident entry must be TEE");
            parts.push_back(*entry);
            std::map<UINT,UINT> mapping;
            for(UINT i=0;i<g->signature().inputs.size();++i)
                mapping[g->inputBoundary()->output(i).id]=g->signature().inputs[i].value->id;
            input_ids.push_back(std::move(mapping));}
    }
    image::ModelImage build(){image::ModelImageBuilder b;return b.build(model,parts,config.profile,0,0,config.slots);}
    void load(const image::ModelImage& img){
        bridge=bridges::createCompiledTEEBridge();EXIT_ERROR_CHECK_EQ(false,bridge->open(),"Sequence bridge open");
        UINT effective=0;EXIT_ERROR_CHECK_EQ(false,bridge->configureParallelWorkers(config.slots,&effective),"Sequence workers");
        EXIT_ERROR_CHECK_NE(config.slots,effective,"Sequence effective slots");
        EXIT_ERROR_CHECK_EQ(false,bridge->loadModelImage(model,img),"Sequence load");
    }
    bool run(UINT entry,const std::map<UINT,const Value_t*>& inputs,std::map<UINT,std::vector<uint8_t>>& outputs){
        const auto& part=parts.at(entry);std::vector<uint8_t> in,out;
        for(const auto* v:part.inputs()){
            auto it=inputs.find(input_ids.at(entry).at(v->id));EXIT_ERROR_CHECK_EQ(true,it==inputs.end(),"Missing entry input");
            const auto& d=it->second->data;const size_t n=d.shape.size*d.getTypeSize();
            EXIT_ERROR_CHECK_NE(v->data.shape.size*v->data.getTypeSize(),n,"Entry input size");
            const auto* p=static_cast<const uint8_t*>(d.ptr);in.insert(in.end(),p,p+n);
        }
        size_t bytes=0;for(const auto* v:part.outputs())bytes+=v->data.shape.size*v->data.getTypeSize();out.resize(bytes);
        bridges::ExecIOBlob io;io.input_data=in.data();io.input_bytes=in.size();io.input_count=part.inputs().size();
        io.output_data=out.data();io.output_bytes=out.size();io.output_count=part.outputs().size();
        const bool ok=config.profile==Profile::PARALLEL?bridge->executePartitionParallel(model,part.id(),io):bridge->executePartition(model,part.id(),io);
        if(!ok)return false;
        size_t offset=0;outputs.clear();for(const auto* v:part.outputs()){
            const size_t n=v->data.shape.size*v->data.getTypeSize();outputs[v->id]=std::vector<uint8_t>(out.begin()+offset,out.begin()+offset+n);offset+=n;}
        return true;
    }
    void unload(){if(bridge){EXIT_ERROR_CHECK_EQ(false,bridge->unloadModel(model,true),"Sequence unload");bridge->close();bridge.reset();}}
    ~Session(){if(bridge){bridge->unloadModel(model,false);bridge->close();}}
};
}}
#endif
