#include "resident_sequence_support.h"
#include "test_support.h"
#include <ops.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
using namespace Kernel;using namespace Kernel::core;
namespace confinfer_demo {namespace {
constexpr UINT H=8,D=64,C=512,F=2048,R=16,CAP=256,V=50304,L=6,P=128,STEPS=32;
struct Block {
    LayerNorm ln1{{C},1e-5f,true},ln2{{C},1e-5f,true};
    Linear qkv{C,3*C,true},project{C,C,true},up{C,F,true},down{F,C,true};
    CacheRows key{CAP,H,D},value{CAP,H,D};
};
struct Entry {
    Value_t ids,reset,scale;
    std::unique_ptr<Graph> graph;
    Layer *logits=nullptr,*token=nullptr,*sequence=nullptr;
    explicit Entry(UINT n):ids({n},DataType::INT32),reset({1},DataType::INT32),scale({1}){}
};
struct Model {
    SequenceStart start{CAP};SequenceCommit commit{CAP};
    Embedding embedding{V,C},table{CAP,R};LayerNorm final_norm{{C},1e-5f,true};Linear head{C,V,false};
    std::vector<std::unique_ptr<Block>> blocks;
    std::vector<std::unique_ptr<OpSignature>> ops;
    std::vector<Layer*> parameter_layers;
    std::unique_ptr<Entry> pre,dec;
    template<class Op> Op& own(Op* p){ops.emplace_back(p);return *p;}
    Model(){for(UINT j=0;j<L;++j)blocks.emplace_back(new Block);pre=build(P,true);dec=build(1,false);initialize();}
    std::unique_ptr<Entry> build(UINT n,bool first){
        auto e=std::make_unique<Entry>(n);std::vector<Layer*> layers;
        auto keep=[&](Layer& l)->Layer&{l.requireTEE();layers.push_back(&l);return l;};
        auto& sequence=keep(start(e->ids,e->reset));
        auto& words=keep(embedding(sequence.output(0)));auto& coefficients=keep(table(sequence.output(1)));
        if(first){parameter_layers.push_back(&words);EXIT_ERROR_CHECK_EQ(false,commit.shareParameter(ParamRole::STATE,sequence),"Pythia commit state");}
        Value_t* x=&words.output();
        for(UINT index=0;index<L;++index){auto& b=*blocks[index];
            auto& n1=keep(b.ln1(*x));auto& all=keep(b.qkv(n1.output()));
            auto& split=keep(own(new Reshape({n,H,3,D}))(all.output()));
            auto& qslice=keep(own(new Slice({0,0,0,0},{n,H,1,D}))(split.output()));
            auto& kslice=keep(own(new Slice({0,0,1,0},{n,H,1,D}))(split.output()));
            auto& vslice=keep(own(new Slice({0,0,2,0},{n,H,1,D}))(split.output()));
            auto& q=keep(own(new Reshape({n,H,D}))(qslice.output()));
            auto& k=keep(own(new Reshape({n,H,D}))(kslice.output()));
            auto& v=keep(own(new Reshape({n,H,D}))(vslice.output()));
            auto& rq=keep(own(new Rotary)(q.output(),coefficients.output()));
            auto& rk=keep(own(new Rotary)(k.output(),coefficients.output()));
            auto& kc=keep(b.key(rk.output(),sequence.output(1),sequence.output(2)));
            auto& vc=keep(b.value(v.output(),sequence.output(1),sequence.output(2)));
            auto& qo=keep(own(new Transpose({1,0,2}))(rq.output()));
            auto& ko=keep(own(new Transpose({0,2,1}))(kc.output()));
            auto& score=keep(own(new MatMul)(qo.output(),ko.output()));
            auto& scaled=keep(own(new Mul)(score.output(),e->scale));
            auto& masked=keep(own(new CausalMask)(scaled.output(),sequence.output(1),sequence.output(2)));
            auto& probability=keep(own(new Softmax(-1))(masked.output()));
            auto& context=keep(own(new MatMul)(probability.output(),vc.output()));
            auto& order=keep(own(new Transpose({1,0,2}))(context.output()));
            auto& merge=keep(own(new Reshape({n,C}))(order.output()));
            auto& attn=keep(b.project(merge.output()));
            auto& n2=keep(b.ln2(*x));auto& up=keep(b.up(n2.output()));auto& gelu=keep(own(new GELU(false))(up.output()));
            auto& down=keep(b.down(gelu.output()));auto& residual=keep(own(new Add(1.0f))(down.output(),*x));
            auto& result=keep(own(new Add(1.0f))(residual.output(),attn.output()));x=&result.output();
            if(first)for(Layer* l:{&n1,&all,&attn,&n2,&up,&down})parameter_layers.push_back(l);
        }
        auto& norm=keep(final_norm(*x));auto& last=keep(own(new Slice({n-1,0},{1,C}))(norm.output()));
        auto& logits=keep(head(last.output()));auto& argmax=keep(own(new ArgMax)(logits.output()));
        auto& token=keep(commit(argmax.output(),sequence.output(2)));
        if(first){parameter_layers.push_back(&norm);parameter_layers.push_back(&logits);}
        e->logits=&logits;e->token=&token;e->sequence=&sequence;
        e->graph=std::make_unique<Graph>(std::initializer_list<GraphInputSlot>{{"tokens",e->ids},{"reset",e->reset},{"scale",e->scale}},
            std::initializer_list<GraphOutputSlot>{{"logits",logits.output()},{"token",token.output()},{"valid",sequence.output(2)}});
        if(first){auto* w=static_cast<float*>(coefficients.param(ParamRole::WEIGHT)->ptr);
            for(UINT pos=0;pos<CAP;++pos)for(UINT j=0;j<R/2;++j){const double a=pos*std::pow(10000.0,-2.0*j/R);w[pos*R+j]=std::cos(a);w[pos*R+R/2+j]=std::sin(a);}}
        return e;
    }
    void initialize(){
        UINT salt=1;uint64_t parameters=0,hash=1469598103934665603ULL;
        for(auto* layer:parameter_layers)for(auto role:{ParamRole::WEIGHT,ParamRole::BIAS}){
            const auto* p=layer->param(role);if(!p)continue;parameters+=p->shape.size;float* out=static_cast<float*>(p->ptr);
            const bool gamma=layer->type()==LayerType::LAYERNORM && role==ParamRole::WEIGHT;
            for(UINT j=0;j<p->shape.size;++j){uint32_t z=(j+1)*1664525U+salt*1013904223U;z^=z>>13;z*=2246822519U;z^=z>>16;
                out[j]=(gamma?1.0f:0.0f)+(gamma?0.1f:role==ParamRole::BIAS?0.01f:0.02f)*float(int(z%257)-128)/128.0f;
                uint32_t bits;std::memcpy(&bits,out+j,4);hash^=bits;hash*=1099511628211ULL;}
            ++salt;
        }
        EXIT_ERROR_CHECK_NE(uint64_t(70426624),parameters,"Standard Pythia parameter count");
        std::cout<<"[model-008] architecture=Pythia-70M parameters="<<parameters<<" parameters_fnv1a64="<<std::hex<<hash<<std::dec
            <<" layers=6 hidden=512 ffn=2048 heads=8 vocabulary=50304 fp32 prompt=128 generated=32 capacity=256"<<std::endl;
    }
};
}
void run_model_008_pythia(){
    Model model;
    Value_t prompt({P},DataType::INT32),dummy({1},DataType::INT32),reset({1},DataType::INT32),scale({1});
    prompt.alloc();dummy.alloc();reset.alloc();scale.alloc();
    for(UINT j=0;j<P;++j)static_cast<int32_t*>(prompt.data.ptr)[j]=(j*101+17)%V;
    *(int32_t*)dummy.data.ptr=0;*(float*)scale.data.ptr=0.125f;
    std::vector<std::vector<float>> reference;std::vector<int32_t> reference_tokens;
    for(const auto& cfg:resident::configs){
        resident::Session session(*model.pre->graph,*model.dec->graph,cfg);
        const double build_start=resident::ms();auto image=session.build();
        EXIT_ERROR_CHECK_EQ(false,image.valid(),"Pythia Image invalid");
        uint64_t state_bytes=0;
        for(UINT i=0;i<image.header()->param_desc_count;++i)
            if(image.paramDescs()[i].role==CONFINFER_PARAM_ROLE_STATE)state_bytes+=image.paramDescs()[i].storage_size;
        std::cout<<"[model-008] profile="<<cfg.name<<" image_bytes="<<image.size()<<" image_mib="<<image.size()/1048576.0
            <<" static_span_bytes="<<image.header()->static_span_size<<" runtime_span_bytes="<<image.header()->runtime_span_size
            <<" parameter_bytes="<<image.header()->param_data_size<<" state_bytes="<<state_bytes
            <<" build_ms="<<resident::ms()-build_start<<" partitions="<<image.header()->partition_count<<" slots="<<cfg.slots<<std::endl;
        EXIT_ERROR_CHECK_EQ(true,image.size()>416ULL*1024*1024,"Pythia native-VA Image admission limit");
        std::map<UINT,UINT> paths;
        UINT direct_k=0,direct_v=0;
        for(UINT pi=0;pi<image.header()->partition_count;++pi){const auto* base=image.data()+image.partitionTable()[pi].static_off;
            const auto* ph=reinterpret_cast<const confinfer_partition_image_header_t*>(base);
            const auto* u=reinterpret_cast<const confinfer_model_image_execution_unit_t*>(base+ph->execution_unit_off);
            const auto* k=reinterpret_cast<const confinfer_model_image_kernel_config_t*>(base+ph->kernel_config_off);
            for(UINT j=0;j<ph->execution_unit_count;++j)++paths[k[u[j].kernel_config_id].kernel_id];
            const auto* c=reinterpret_cast<const confinfer_model_image_compute_t*>(base+ph->compute_off);
            const auto* t=reinterpret_cast<const confinfer_model_image_transform_t*>(base+ph->transform_off);
            for(UINT j=0;j<ph->compute_count;++j){
                if(c[j].type!=CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_PACK_1D || !c[j].range[3]) continue;
                EXIT_ERROR_CHECK_NE(H*c[j].tile[0],c[j].range[0],"KV pack must assign whole heads");
                if(t[c[j].transform_id].flags==CONFINFER_MATMUL_RHS_GOI) ++direct_k;
                else ++direct_v;
            }
        }
        const UINT expected=cfg.profile==resident::Profile::REFERENCE?0U:2U*L;
        EXIT_ERROR_CHECK_NE(expected,direct_k,"Pythia K view count");
        EXIT_ERROR_CHECK_NE(expected,direct_v,"Pythia V view count");
        std::cout<<"[model-008-cache] profile="<<cfg.name<<" direct_k="<<direct_k
                 <<" direct_v="<<direct_v<<std::endl;
        std::cout<<"[model-008-kernels] profile="<<cfg.name;
        for(const auto& path:paths)std::cout<<" kernel_"<<path.first<<"="<<path.second;
        std::cout<<std::endl;
        if(cfg.profile!=resident::Profile::REFERENCE){
            EXIT_ERROR_CHECK_NE(0U,paths[CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE],"Optimized Pythia must not silently use reference units");
            EXIT_ERROR_CHECK_NE(50U,paths[CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8],"All Pythia linears optimized across entries");
            EXIT_ERROR_CHECK_NE(24U,paths[CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8],"All Pythia matmuls optimized");
            EXIT_ERROR_CHECK_NE(28U,paths[CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS],"Resident sequence and KV units");}
        if(std::getenv("CONFINFER_CAPACITY_ONLY"))continue;
        const double prepare_start=resident::ms();session.load(image);
        std::cout<<"[model-008] profile="<<cfg.name<<" prepare_ms="<<resident::ms()-prepare_start<<std::endl;
        double total=0,ttft=0,decode_ms=0,max_abs=0,max_rel=0;std::vector<int32_t> tokens;uint64_t hash=1469598103934665603ULL;
        for(UINT step=0;step<STEPS;++step){const bool prefill=step==0;auto& e=prefill?*model.pre:*model.dec;*(int32_t*)reset.data.ptr=prefill?1:0;
            std::map<UINT,const Value_t*> inputs{{e.ids.id,prefill?&prompt:&dummy},{e.reset.id,&reset},{e.scale.id,&scale}};
            std::map<UINT,std::vector<uint8_t>> outputs;const double begin=resident::ms();
            EXIT_ERROR_CHECK_EQ(false,session.run(prefill?0:1,inputs,outputs),"Full Pythia resident generation");
            const double elapsed=resident::ms()-begin;total+=elapsed;if(prefill)ttft=elapsed;else decode_ms+=elapsed;
            const auto& bytes=outputs.at(e.logits->output().id);const float* values=reinterpret_cast<const float*>(bytes.data());
            const int32_t token=*reinterpret_cast<const int32_t*>(outputs.at(e.token->output().id).data());tokens.push_back(token);
            const int32_t valid=*reinterpret_cast<const int32_t*>(outputs.at(e.sequence->output(2).id).data());
            EXIT_ERROR_CHECK_NE(int32_t(P+step),valid,"Resident Pythia effective length mismatch");
            if(cfg.profile==resident::Profile::REFERENCE){
                for(UINT j=0;j<V;++j)EXIT_ERROR_CHECK_EQ(false,std::isfinite(values[j]),"Reference logit must be finite");
                reference.emplace_back(values,values+V);reference_tokens.push_back(token);
            }
            else {EXIT_ERROR_CHECK_NE(reference_tokens[step],token,"Generated token differs from reference");
                for(UINT j=0;j<V;++j){const double diff=std::abs(double(values[j])-reference[step][j]);const double rel=diff/std::max(1e-6,std::abs(double(reference[step][j])));
                    max_abs=std::max(max_abs,diff);max_rel=std::max(max_rel,rel);
                    EXIT_ERROR_CHECK_EQ(true,!std::isfinite(values[j]) || diff>2e-4+2e-4*std::abs(reference[step][j]),"Full Pythia logit reference mismatch");}}
            hash^=uint32_t(token);hash*=1099511628211ULL;
            std::cout<<"[model-008-step] profile="<<cfg.name<<" step="<<step<<" valid="<<valid<<" token="<<token<<" elapsed_ms="<<elapsed<<std::endl;
        }
        const double unload_start=resident::ms();session.unload();
        std::cout<<std::fixed<<std::setprecision(5)<<"[model-008-result] profile="<<cfg.name<<" total_ms="<<total<<" ttft_ms="<<ttft
            <<" decode_ms="<<decode_ms<<" decode_tokens_per_s="<<31000.0/decode_ms<<std::scientific<<std::setprecision(8)<<" max_abs="<<max_abs<<" max_rel="<<max_rel
            <<std::fixed<<std::setprecision(5)<<" token_hash="<<std::hex<<hash<<std::dec<<" unload_ms="<<resident::ms()-unload_start<<" passed"<<std::endl;
    }
    std::cout<<(std::getenv("CONFINFER_CAPACITY_ONLY")?"[model-008] capacity audit completed; execution not tested":"[model-008] passed")<<std::endl;
}
}
