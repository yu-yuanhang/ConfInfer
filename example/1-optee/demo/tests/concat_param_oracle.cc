#include <chrono>
#include <cstdio>
#include <iostream>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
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
float weight(UINT i) { return float(int(i % 127) - 63) / 64.0f; }
float position(UINT i) { return float(int(i % 31) - 15) / 128.0f; }
UINT elements(const std::vector<UINT>& shape) { UINT n=1; for (UINT x:shape) n*=x; return n; }
std::vector<float> expected_concat(const std::vector<float>& input, const std::vector<UINT>& shape,
                                 const std::vector<UINT>& parameter, UINT axis, bool first) {
    auto out_shape=shape; out_shape[axis]+=parameter[axis];
    std::vector<float> result(elements(out_shape));
    for (UINT i=0;i<result.size();++i) {
        UINT remain=i; std::vector<UINT> coord(shape.size());
        for (UINT d=shape.size();d-->0;) { coord[d]=remain%out_shape[d]; remain/=out_shape[d]; }
        bool from_param=first ? coord[axis]<parameter[axis] : coord[axis]>=shape[axis];
        if ((first && !from_param) || (!first && from_param))
            coord[axis]-=first ? parameter[axis] : shape[axis];
        const auto& source_shape=from_param ? parameter : shape;
        UINT offset=0;
        for (UINT d=0;d<shape.size();++d) offset=offset*source_shape[d]+coord[d];
        result[i]=from_param ? weight(offset) : input[offset];
    }
    return result;
}
void reject_shapes() {
    for (UINT bad=0;bad<6;++bad) {
        pid_t child=fork(); EXIT_ERROR_CHECK_EQ(-1,child,"ConcatParam fork failed");
        if (!child) {
            std::freopen("/dev/null","w",stderr);
            std::vector<UINT> shape={2,1}; INT axis=1;
            if (bad==0) shape.clear();
            if (bad==1) shape[1]=0;
            if (bad==2) axis=2;
            if (bad==3) shape[0]=3;
            if (bad==4) shape={UINT32_MAX,UINT32_MAX};
            if (bad==5) shape={1};
            Value_t input({2,3}); ConcatParam op(shape,axis); op(input); _exit(0);
        }
        int status=0; EXIT_ERROR_CHECK_NE(child,waitpid(child,&status,0),"ConcatParam wait failed");
        EXIT_ERROR_CHECK_EQ(false,WIFEXITED(status)&&WEXITSTATUS(status)==EXIT_FAILURE,
                            "ConcatParam invalid shape accepted");
    }
    std::cout<<"[concat-param-207] invalid_shapes=6 rejected"<<std::endl;
}
void run_case(UINT group,const std::vector<UINT>& shape,const std::vector<UINT>& param_shape,INT axis,bool first) {
    using Profile=image::ModelImagePlanProfile;
    struct Config { Profile profile;const char* name;UINT slots; };
    const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},
        {Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    const UINT dim=axis<0 ? axis+shape.size() : axis;
    auto once_shape=shape;once_shape[dim]+=param_shape[dim];
    const UINT width=elements(once_shape),pcount=elements(param_shape);
    Value_t symbol,input;symbol.data.shape.ndim=shape.size();symbol.data.shape.size=elements(shape);
    for (UINT d=0;d<shape.size();++d) symbol.data.shape.dims[d]=shape[d];
    input.copyDescFrom(symbol);input.alloc();
    ConcatParam concat(param_shape,axis,first);
    Reshape flatten({1,width}),restore(once_shape);BiasAdd bias(width,-1);
    auto& one=concat(symbol);auto& two=concat(one.output());
    auto& flat=flatten(one.output());auto& add=bias(flat.output());auto& positioned=restore(add.output());
    for (Layer* l:{&one,&two,&flat,&add,&positioned}) l->setExecDomain(ExecutionDomain::ED_CPU_TEE);
    EXIT_ERROR_CHECK_NE(one.paramId(ParamRole::WEIGHT),two.paramId(ParamRole::WEIGHT),"ConcatParam shared id");
    EXIT_ERROR_CHECK_NE(one.param(ParamRole::WEIGHT),two.param(ParamRole::WEIGHT),"ConcatParam shared storage");
    float* weights=static_cast<float*>(one.param(ParamRole::WEIGHT)->ptr);
    float* positions=static_cast<float*>(add.param(ParamRole::BIAS)->ptr);
    Graph graph({{"input",symbol}},{{"once",positioned.output()},{"twice",two.output()}});
    auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"TEE backend missing");
    for (const auto& cfg:configs) {
        for (UINT i=0;i<pcount;++i) weights[i]=weight(i);
        for (UINT i=0;i<width;++i) positions[i]=position(i);
        tee->setImagePlanProfile(cfg.profile);tee->setParallelWorkerCount(cfg.slots);
        Network network(graph);network.prepare();validate_all_tee_plan(network);
        image::ModelImageBuilder builder;
        auto packed=builder.build(0xc0de0207U,network.partGraph().parts(),cfg.profile,0,0,cfg.slots);
        EXIT_ERROR_CHECK_EQ(false,packed.valid(),"ConcatParam Image invalid");
        EXIT_ERROR_CHECK_NE(2U,packed.header()->param_desc_count,"ConcatParam duplicate payload");
        UINT resident=0;
        for (UINT i=0;i<packed.header()->param_desc_count;++i) {
            const auto& desc=packed.paramDescs()[i];
            if (desc.param_id==one.paramId(ParamRole::WEIGHT)) {
                ++resident;EXIT_ERROR_CHECK_NE(pcount*sizeof(float),desc.byte_size,"ConcatParam payload bytes");
                EXIT_ERROR_CHECK_NE(desc.byte_size,desc.storage_size,"ConcatParam unwanted packing");
            }
        }
        EXIT_ERROR_CHECK_NE(1U,resident,"ConcatParam resident payload missing");
        image::ModelImagePlanner planner;
        auto plan=planner.makePlan(network.partGraph().parts(),cfg.profile,{},0,cfg.slots);
        UINT paths=0;
        for (const auto& part:network.partGraph().parts()) {
            const auto* pp=plan.findPartition(part.id());if (!pp) continue;
            for (const auto& unit:pp->units)
                if (pp->kernel_configs.at(unit.kernel_config_id).kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY) ++paths;
        }
        EXIT_ERROR_CHECK_NE(cfg.profile==Profile::REFERENCE ? 0U:2U,paths,"ConcatParam optimized path missing");
        for (UINT i=0;i<pcount;++i) weights[i]=1000;
        for (UINT pass=0;pass<2;++pass) {
            std::vector<float> src(elements(shape));
            for (UINT i=0;i<src.size();++i) src[i]=float(int(i%257)-128+int(pass)*17)/32.0f;
            std::copy(src.begin(),src.end(),static_cast<float*>(input.data.ptr));
            auto expected1=expected_concat(src,shape,param_shape,dim,first);
            auto expected2=expected_concat(expected1,once_shape,param_shape,dim,first);
            for (UINT i=0;i<width;++i) expected1[i]+=position(i);
            Value_t out1,out2;auto begin=std::chrono::steady_clock::now();
            network.run({&input},{&out1,&out2});
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            const Value_t* outputs[]={&out1,&out2};const std::vector<float>* expected[]={&expected1,&expected2};
            for (UINT branch=0;branch<2;++branch) {
                const auto& out=*outputs[branch];
                EXIT_ERROR_CHECK_NE(shape.size(),out.data.shape.ndim,"ConcatParam output rank");
                for (UINT d=0;d<shape.size();++d)
                    EXIT_ERROR_CHECK_NE(shape[d]+(d==dim ? (branch+1)*param_shape[d]:0),out.data.shape.dims[d],"ConcatParam output shape");
                EXIT_ERROR_CHECK_NE(expected[branch]->size(),out.data.shape.size,"ConcatParam output count");
                auto* actual=static_cast<const float*>(out.data.ptr);EXIT_ERROR_CHECK_EQ(nullptr,actual,"ConcatParam output missing");
                for (UINT i=0;i<expected[branch]->size();++i) EXIT_ERROR_CHECK_NE((*expected[branch])[i],actual[i],"ConcatParam resident output mismatch");
            }
            std::cout<<"[concat-param-207] group="<<group<<" profile="<<cfg.name<<" pass="<<pass
                <<" copies="<<paths<<" param_bytes="<<pcount*4<<" max_abs_diff=0 run_ms="<<ms<<" passed"<<std::endl;
        }
    }
}
}
void run_concat_param_oracle() {
    reject_shapes();
    run_case(0,{1,196,192},{1,1,192},1,true);
    run_case(1,{1,196,192},{1,1,192},-2,false);
    run_case(2,{2,3,7},{2,1,7},1,true);
    run_case(3,{2,3},{2,2},-1,false);
    run_case(4,{4094},{1},0,true);
    run_case(5,{4095},{1},0,false);
    run_case(6,{4096},{1},0,true);
    run_case(7,{2,3,2,5},{2,1,2,5},1,false);
    run_case(8,{2,2,3,2,5},{2,2,1,2,5},2,true);
    run_case(9,{2,2,2,3,2,5},{2,2,2,1,2,5},-3,false);
    std::cout<<"[concat-param-207] passed"<<std::endl;
}
}
