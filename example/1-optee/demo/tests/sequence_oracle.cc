#include "resident_sequence_support.h"
#include "test_support.h"
#include <ops.h>
#include <cmath>
#include <iostream>
using namespace Kernel;using namespace Kernel::core;
namespace confinfer_demo {
namespace {
void cache_pack_oracle(const resident::Config& cfg) {
    constexpr UINT C=9,H=4,D=12;
    CacheRows key(C,H,D), value(C,H,D);
    struct Entry {
        Transpose transpose{{0,2,1}};
        MatMul score, context;
        Value_t rows, positions, valid{{1},DataType::INT32}, query{{H,1,D}}, weights{{H,1,C}};
        UINT scores, contexts;
        std::unique_ptr<Graph> graph;

        Entry(UINT n, CacheRows& key, CacheRows& value)
            : rows({n,H,D}), positions({n},DataType::INT32) {
            auto& k=key(rows,positions,valid);
            auto& v=value(rows,positions,valid);
            auto& kt=transpose(k.output());
            auto& qk=score(query,kt.output());
            auto& pv=context(weights,v.output());
            for (auto* l : {&k,&v,&kt,&qk,&pv}) l->requireTEE();
            scores=qk.output().id;
            contexts=pv.output().id;
            graph=std::make_unique<Graph>(
                std::initializer_list<GraphInputSlot>{{"rows",rows},{"positions",positions},
                    {"valid",valid},{"query",query},{"weights",weights}},
                std::initializer_list<GraphOutputSlot>{{"scores",qk.output()},{"context",pv.output()}});
            for (auto* x : {&rows,&positions,&valid,&query,&weights}) x->alloc();
            auto* q=static_cast<float*>(query.data.ptr);
            for (UINT i=0;i<H*D;++i) q[i]=float(i%D==0);
            std::fill_n(static_cast<float*>(weights.data.ptr),H*C,1.0f);
        }
    };
    Entry pre(3,key,value), dec(1,key,value);
    resident::Session session(*pre.graph,*dec.graph,cfg);
    auto image=session.build();
    if (cfg.profile==resident::Profile::DYNAMIC_DATA) {
        for (UINT test=0;test<3;++test) {
            auto bad=image;
            auto* base=bad.partitionStatic(bad.partitionTable()[0]);
            auto* ph=reinterpret_cast<confinfer_partition_image_header_t*>(base);
            auto* c=reinterpret_cast<confinfer_model_image_compute_t*>(base+ph->compute_off);
            std::vector<confinfer_model_image_compute_t*> packs;
            for (UINT j=0;j<ph->compute_count;++j)
                if (c[j].type==CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_PACK_1D && c[j].range[3])
                    packs.push_back(c+j);
            EXIT_ERROR_CHECK_NE(2U,packs.size(),"Missing direct cache packing");
            if (!test) packs[1]->range[3]=packs[0]->range[3];
            else if (test == 1) packs[0]->tile[0]=0;
            else {
                auto* transforms = reinterpret_cast<confinfer_model_image_transform_t*>(base + ph->transform_off);
                transforms[packs[1]->transform_id].byte_size -= sizeof(uint32_t);
            }
            auto bridge=bridges::createCompiledTEEBridge();
            EXIT_ERROR_CHECK_EQ(false,bridge->open(),"Cache bridge open");
            UINT effective=0;
            EXIT_ERROR_CHECK_EQ(false,bridge->configureParallelWorkers(1,&effective),"Cache workers");
            EXIT_ERROR_CHECK_EQ(true,bridge->loadModelImage(session.model,bad),"Invalid cache plan accepted");
            bridge->close();
        }
    }
    session.load(image);
    for (UINT step=0;step<=C-2;++step) {
        const bool reset=step==C-2;
        const UINT length=reset?3:step+3, n=length==3?3:1;
        auto& e=n==3?pre:dec;
        auto row=[&](UINT t,UINT h,UINT j){return float(1+100*t+10*h+j+(reset?1000:0));};
        *static_cast<int32_t*>(e.valid.data.ptr)=length;
        for (UINT i=0;i<n;++i) {
            const UINT pos=length-n+i;
            static_cast<int32_t*>(e.positions.data.ptr)[i]=pos;
            for (UINT h=0;h<H;++h) for (UINT j=0;j<D;++j)
                static_cast<float*>(e.rows.data.ptr)[(i*H+h)*D+j]=row(pos,h,j);
        }
        std::map<UINT,std::vector<uint8_t>> out;
        EXIT_ERROR_CHECK_EQ(false,session.run(n==3?0:1,{{e.rows.id,&e.rows},{e.positions.id,&e.positions},
            {e.valid.id,&e.valid},{e.query.id,&e.query},{e.weights.id,&e.weights}},out),"Cache pack step");
        const auto* scores=reinterpret_cast<const float*>(out.at(e.scores).data());
        const auto* context=reinterpret_cast<const float*>(out.at(e.contexts).data());
        for (UINT h=0;h<H;++h) {
            for (UINT t=0;t<C;++t)
                EXIT_ERROR_CHECK_NE((t<length?row(t,h,0):0.0f),scores[h*C+t],"K cache suffix");
            for (UINT j=0;j<D;++j) {
                float sum=0;
                for (UINT t=0;t<length;++t) sum+=row(t,h,j);
                EXIT_ERROR_CHECK_NE(sum,context[h*D+j],"V cache prefix sum");
            }
        }
    }
    session.unload();
    std::cout<<"[cache-pack-223] profile="<<cfg.name<<" passed lengths=3..9,3"<<std::endl;
}

void failed_decode(const resident::Config& cfg){
    SequenceStart start(4);SequenceCommit commit(4);Embedding embedding(2,1);Linear linear(1,3,true);ArgMax max;
    Value_t a({1},DataType::INT32),b({1},DataType::INT32),ra({1},DataType::INT32),rb({1},DataType::INT32);
    auto& sa=start(a,ra);auto& ea=embedding(sa.output(0));auto& la=linear(ea.output());auto& ma=max(la.output());
    EXIT_ERROR_CHECK_EQ(false,commit.shareParameter(ParamRole::STATE,sa),"Failure state bind");auto& ca=commit(ma.output(),sa.output(2));
    auto& sb=start(b,rb);auto& eb=embedding(sb.output(0));auto& lb=linear(eb.output());auto& mb=max(lb.output());auto& cb=commit(mb.output(),sb.output(2));
    for(Layer* l:{&sa,&ea,&la,&ma,&ca,&sb,&eb,&lb,&mb,&cb})l->requireTEE();
    Graph ga({{"tokens",a},{"reset",ra}},{{"token",ca.output()},{"position",sa.output(1)}}),gb({{"tokens",b},{"reset",rb}},{{"token",cb.output()},{"position",sb.output(1)}});
    auto* w=static_cast<float*>(la.param(ParamRole::WEIGHT)->ptr);auto* bias=static_cast<float*>(la.param(ParamRole::BIAS)->ptr);
    std::fill_n(w,3,0.0f);bias[0]=bias[1]=0;bias[2]=1;
    std::fill_n(static_cast<float*>(ea.param(ParamRole::WEIGHT)->ptr),2,0.5f);
    resident::Session session(ga,gb,cfg);auto image=session.build();session.load(image);
    Value_t ids({1},DataType::INT32),reset({1},DataType::INT32);ids.alloc();reset.alloc();*(int32_t*)ids.data.ptr=1;*(int32_t*)reset.data.ptr=1;
    std::map<UINT,std::vector<uint8_t>> outputs;
    EXIT_ERROR_CHECK_EQ(false,session.run(0,{{a.id,&ids},{ra.id,&reset}},outputs),"Failure fixture initial commit");
    EXIT_ERROR_CHECK_NE(2,*reinterpret_cast<const int32_t*>(outputs.at(ca.output().id).data()),"Out of vocabulary test token");
    *(int32_t*)reset.data.ptr=0;
    EXIT_ERROR_CHECK_EQ(true,session.run(1,{{b.id,&ids},{rb.id,&reset}},outputs),"Decode embedding must reject committed invalid token");
    EXIT_ERROR_CHECK_EQ(true,session.run(1,{{b.id,&ids},{rb.id,&reset}},outputs),"Pending decode must reject before reuse");
    *(int32_t*)reset.data.ptr=1;
    EXIT_ERROR_CHECK_EQ(false,session.run(0,{{a.id,&ids},{ra.id,&reset}},outputs),"Reset must recover failed decode");session.unload();
}
}
void run_sequence_oracle(){
    constexpr UINT C=7,H=2,D=5,V=17;
    SequenceStart start(C);CacheRows cache(C,H,D);SequenceCommit commit(C);ArgMax choose;
    Embedding embedding(V,H*D);Linear projection(H*D,V,true);
    std::vector<std::unique_ptr<OpSignature>> ops;
    auto own=[&](auto* p)->auto&{ops.emplace_back(p);return *p;};
    Value_t prompt({3},DataType::INT32),decode({1},DataType::INT32),reset_pre({1},DataType::INT32),reset_dec({1},DataType::INT32);
    struct Entry{std::unique_ptr<Graph> graph;Layer *start,*cache,*logits,*token;};
    auto build=[&](Value_t& ids,Value_t& reset,UINT n,bool first){
        auto& s=start(ids,reset);auto& e=embedding(s.output(0));
        auto& view=own(new Reshape({n,H,D}))(e.output());auto& c=cache(view.output(),s.output(1),s.output(2));
        auto& firstrow=own(new Slice({0,0,0},{H,1,D}))(c.output());
        auto& last=own(new Reshape({1,H*D}))(firstrow.output());auto& logits=projection(last.output());auto& a=choose(logits.output());
        if(first)EXIT_ERROR_CHECK_EQ(false,commit.shareParameter(ParamRole::STATE,s),"Sequence state bind");
        auto& t=commit(a.output(),s.output(2));
        for(Layer* l:{&s,&e,&view,&c,&firstrow,&last,&logits,&a,&t})l->requireTEE();
        auto g=std::make_unique<Graph>(std::initializer_list<GraphInputSlot>{{"tokens",ids},{"reset",reset}},
            std::initializer_list<GraphOutputSlot>{{"cache",c.output()},{"positions",s.output(1)},{"valid",s.output(2)},{"logits",logits.output()},{"token",t.output()}});
        return Entry{std::move(g),&s,&c,&logits,&t};
    };
    auto pre=build(prompt,reset_pre,3,true);auto dec=build(decode,reset_dec,1,false);
    // Fixture distinguishes head strides, appended positions and equal maxima.
    auto* w=static_cast<float*>(pre.logits->param(ParamRole::WEIGHT)->ptr);
    EXIT_ERROR_CHECK_EQ(nullptr,w,"Projection fixture pointer");
    for(UINT i=0;i<V*H*D;++i)w[i]=float(int(i%11)-5)*0.03125f;
    auto* bias=static_cast<float*>(pre.logits->param(ParamRole::BIAS)->ptr);for(UINT j=0;j<V;++j)bias[j]=float(j)*0.005f;
    // Embedding is reachable through the reshape producer.
    auto* table=static_cast<float*>(pre.cache->input(0).producer->input(0).producer->param(ParamRole::WEIGHT)->ptr);
    for(UINT i=0;i<V*H*D;++i)table[i]=float(i+1)*0.0625f;
    Value_t p({3},DataType::INT32),d({1},DataType::INT32),r({1},DataType::INT32);p.alloc();d.alloc();r.alloc();
    auto* pi=static_cast<int32_t*>(p.data.ptr);pi[0]=2;pi[1]=4;pi[2]=1;*(int32_t*)d.data.ptr=-999;
    UINT checks=0;
    for(const auto& cfg:resident::configs){
        resident::Session session(*pre.graph,*dec.graph,cfg);auto image=session.build();session.load(image);
        std::vector<int32_t> tokens;
        for(UINT iteration=0;iteration<2;++iteration){
            tokens={2,4,1};int32_t expected=0;
            for(UINT step=0;step<5;++step){
                *(int32_t*)r.data.ptr=step==0?1:0;
                const auto& entry=step?dec:pre;const UINT which=step?1:0;
                std::map<UINT,const Value_t*> inputs{{(step?decode:prompt).id,step?&d:&p},{(step?reset_dec:reset_pre).id,&r}};
                std::map<UINT,std::vector<uint8_t>> out;EXIT_ERROR_CHECK_EQ(false,session.run(which,inputs,out),"Sequence resident step");
                if(step)tokens.push_back(expected);
                const float* got=reinterpret_cast<const float*>(out.at(entry.cache->output().id).data());
                for(UINT h=0;h<H;++h)for(UINT pos=0;pos<C;++pos)for(UINT j=0;j<D;++j){
                    const float want=pos<tokens.size()?table[tokens[pos]*H*D+h*D+j]:0;
                    EXIT_ERROR_CHECK_EQ(true,std::abs(got[(h*C+pos)*D+j]-want)>1e-6,"Cache prefix or zero suffix");}
                double max=-INFINITY;const auto* logits=reinterpret_cast<const float*>(out.at(entry.logits->output().id).data());
                for(UINT j=0;j<V;++j){double sum=bias[j];for(UINT k=0;k<H*D;++k)sum+=table[tokens.front()*H*D+k]*w[j*H*D+k];
                    EXIT_ERROR_CHECK_EQ(true,std::abs(logits[j]-sum)>1e-4,"Shared packed Linear across entries");if(sum>=max){max=sum;expected=j;}}
                EXIT_ERROR_CHECK_NE(expected,*reinterpret_cast<const int32_t*>(out.at(entry.token->output().id).data()),"TEE argmax feedback");
                EXIT_ERROR_CHECK_NE(tokens.size(),(size_t)*reinterpret_cast<const int32_t*>(out.at(entry.start->output(2).id).data()),"Committed length");++checks;
            }
            *(int32_t*)r.data.ptr=0;std::map<UINT,std::vector<uint8_t>> out;
            EXIT_ERROR_CHECK_EQ(true,session.run(1,{{decode.id,&d},{reset_dec.id,&r}},out),"Capacity overflow must reject");
        }
        *(int32_t*)r.data.ptr=1;pi[0]=-1;std::map<UINT,std::vector<uint8_t>> failed;
        EXIT_ERROR_CHECK_EQ(true,session.run(0,{{prompt.id,&p},{reset_pre.id,&r}},failed),"Invalid token must fail after start");
        *(int32_t*)r.data.ptr=0;
        EXIT_ERROR_CHECK_EQ(true,session.run(1,{{decode.id,&d},{reset_dec.id,&r}},failed),"Pending failed step must reject reuse");
        *(int32_t*)r.data.ptr=1;pi[0]=2;
        EXIT_ERROR_CHECK_EQ(false,session.run(0,{{prompt.id,&p},{reset_pre.id,&r}},failed),"Reset must recover pending sequence");
        session.unload();
        failed_decode(cfg);
        cache_pack_oracle(cfg);
        std::cout<<"[sequence-223] profile="<<cfg.name<<" passed resident_steps=10 resets=2 capacity_rejects=2"<<std::endl;
    }
    std::cout<<"[sequence-223] passed numerical_checks="<<checks<<std::endl;
}
}
