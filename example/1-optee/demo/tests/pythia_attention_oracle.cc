#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <vector>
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
constexpr UINT H=8, D=64, C=512, F=2048, R=16, CAP=256;
constexpr float EPS=1e-5f;
using Vec=std::vector<double>;
float fixture(UINT i, UINT salt) {
    uint32_t x=(i+1U)*1664525U+salt*1013904223U;
    x^=x>>13; x*=2246822519U; x^=x>>16;
    return float(int(x%257U)-128)/128.0f;
}
struct Parameter {
    Layer* layer; ParamRole role; std::vector<float> data;
    void restore() const { std::copy(data.begin(),data.end(),static_cast<float*>(layer->param(role)->ptr)); }
    void poison() const { std::fill_n(static_cast<float*>(layer->param(role)->ptr),data.size(),1234.0f); }
};
Vec linear(const Vec& x, UINT rows, UINT in, UINT out,
           const std::vector<float>& w, const std::vector<float>& b) {
    Vec y(rows*out);
    for(UINT t=0;t<rows;++t)for(UINT j=0;j<out;++j){
        double sum=b[j];
        for(UINT k=0;k<in;++k)sum+=x[t*in+k]*w[j*in+k];
        y[t*out+j]=sum;
    }
    return y;
}
Vec norm(const Vec& x, UINT rows, const std::vector<float>& g, const std::vector<float>& b) {
    Vec y(x.size());
    for(UINT t=0;t<rows;++t){
        double mean=0,var=0;
        for(UINT j=0;j<C;++j)mean+=x[t*C+j];
        mean/=C;
        for(UINT j=0;j<C;++j){double d=x[t*C+j]-mean;var+=d*d;}
        double inv=1/std::sqrt(var/C+EPS);
        for(UINT j=0;j<C;++j)y[t*C+j]=(x[t*C+j]-mean)*inv*g[j]+b[j];
    }
    return y;
}
void run_block(UINT tokens) {
    Value_t symbol({tokens,C}),input({tokens,C});input.alloc();
    Value_t positions({tokens},DataType::INT32),ids({tokens},DataType::INT32);ids.alloc();
    Value_t scalar({1}),scale({1});scale.alloc();
    const float factor=1/std::sqrt(float(D));*static_cast<float*>(scale.data.ptr)=factor;
    LayerNorm ln1({C},EPS,true),ln2({C},EPS,true);
    Linear qkv(C,3*C,true),project(C,C,true),up(C,F,true),down(F,C,true);
    Reshape split({tokens,H,3,D}),heads({tokens,H,D}),merge({tokens,C});
    Slice qs({0,0,0,0},{tokens,H,1,D}),ks({0,0,1,0},{tokens,H,1,D}),vs({0,0,2,0},{tokens,H,1,D});
    Embedding table(CAP,R);Rotary rope;
    Transpose qo({1,0,2}),ko({1,2,0}),vo({1,0,2}),oo({1,0,2});
    MatMul qk,av;Mul multiply;Softmax softmax(-1);GELU gelu(false);
    Reshape mask_flat({H,tokens*tokens}),mask_restore({H,tokens,tokens});
    BiasAdd mask(tokens*tokens,-1);Add add(1.0f);
    auto& n1=ln1(symbol);auto& all=qkv(n1.output());auto& s=split(all.output());
    auto& sq=qs(s.output());auto& sk=ks(s.output());auto& sv=vs(s.output());
    auto& qr=heads(sq.output());auto& kr=heads(sk.output());auto& vr=heads(sv.output());
    auto& coeff=table(positions);auto& rq=rope(qr.output(),coeff.output());auto& rk=rope(kr.output(),coeff.output());
    auto& q=qo(rq.output());auto& k=ko(rk.output());auto& v=vo(vr.output());
    auto& scores=qk(q.output(),k.output());auto& scaled=multiply(scores.output(),scalar);
    auto& flat=mask_flat(scaled.output());auto& masked=mask(flat.output());auto& restored=mask_restore(masked.output());
    auto& prob=softmax(restored.output());auto& attended=av(prob.output(),v.output());
    auto& order=oo(attended.output());auto& joined=merge(order.output());auto& attn=project(joined.output());
    auto& n2=ln2(symbol);auto& expanded=up(n2.output());auto& active=gelu(expanded.output());auto& ffn=down(active.output());
    auto& residual=add(ffn.output(),symbol);auto& result=add(residual.output(),attn.output());
    for(Layer* l:{&n1,&all,&s,&sq,&sk,&sv,&qr,&kr,&vr,&coeff,&rq,&rk,&q,&k,&v,&scores,&scaled,&flat,&masked,&restored,
                  &prob,&attended,&order,&joined,&attn,&n2,&expanded,&active,&ffn,&residual,&result})l->requireTEE();
    std::vector<Parameter> parameters;
    auto remember=[&](Layer& l,ParamRole role,UINT salt,float amplitude,float bias){
        const auto* p=l.param(role);Parameter entry{&l,role,std::vector<float>(p->shape.size)};
        for(UINT i=0;i<p->shape.size;++i)entry.data[i]=bias+amplitude*fixture(i,salt);
        parameters.push_back(std::move(entry));
    };
    for(Layer* l:{&all,&attn,&expanded,&ffn}){
        remember(*l,ParamRole::WEIGHT,11+parameters.size(),0.02f,0);
        remember(*l,ParamRole::BIAS,31+parameters.size(),0.01f,0);
    }
    for(Layer* l:{&n1,&n2}){
        remember(*l,ParamRole::WEIGHT,41+parameters.size(),0.1f,1);
        remember(*l,ParamRole::BIAS,51+parameters.size(),0.01f,0);
    }
    remember(coeff,ParamRole::WEIGHT,0,0,0);
    for(UINT pos=0;pos<CAP;++pos)for(UINT j=0;j<R/2;++j){
        double angle=pos*std::pow(10000.0,-2.0*j/R);
        parameters.back().data[pos*R+j]=std::cos(angle);
        parameters.back().data[pos*R+R/2+j]=std::sin(angle);
    }
    remember(masked,ParamRole::BIAS,0,0,0);
    for(UINT t=0;t<tokens;++t)for(UINT j=t+1;j<tokens;++j)parameters.back().data[t*tokens+j]=-INFINITY;
    auto param=[&](Layer& l,ParamRole role)->const std::vector<float>&{
        for(const auto& p:parameters)if(p.layer==&l&&p.role==role)return p.data;
        EXIT_ERROR_CHECK_EQ(true,true,"Pythia oracle missing parameter");return parameters[0].data;
    };
    auto affine=[&](const Vec& x,UINT in,UINT out,Layer& l){return linear(x,tokens,in,out,param(l,ParamRole::WEIGHT),param(l,ParamRole::BIAS));};
    auto normalize=[&](const Vec& x,Layer& l){return norm(x,tokens,param(l,ParamRole::WEIGHT),param(l,ParamRole::BIAS));};
    Graph graph({{"input",symbol},{"positions",positions},{"scale",scalar}},
                {{"q",qr.output()},{"k",kr.output()},{"v",vr.output()},{"rotated_q",rq.output()},
                 {"rotated_k",rk.output()},{"probabilities",prob.output()},{"ffn",ffn.output()},{"result",result.output()}});
    using Profile=image::ModelImagePlanProfile;
    struct Config {Profile profile;const char* name;UINT slots;};
    const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},
        {Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"Pythia oracle TEE backend");
    std::vector<std::vector<Vec>> expected_cache(3);
    for(const auto& cfg:configs){
        for(const auto& p:parameters)p.restore();
        tee->setImagePlanProfile(cfg.profile);tee->setParallelWorkerCount(cfg.slots);
        Network network(graph);network.prepare();validate_all_tee_plan(network);
        std::map<UINT,UINT> paths;
        {
            image::ModelImageBuilder builder;
            auto audit=builder.build(0xc0de0221,network.partGraph().parts(),cfg.profile,0,0,cfg.slots);
            EXIT_ERROR_CHECK_EQ(false,audit.valid(),"Pythia audit Image invalid");
            for(UINT pi=0;pi<audit.header()->partition_count;++pi){
                const auto* base=audit.data()+audit.partitionTable()[pi].static_off;
                const auto* ph=reinterpret_cast<const confinfer_partition_image_header_t*>(base);
                const auto* units=reinterpret_cast<const confinfer_model_image_execution_unit_t*>(base+ph->execution_unit_off);
                const auto* kernels=reinterpret_cast<const confinfer_model_image_kernel_config_t*>(base+ph->kernel_config_off);
                for(UINT u=0;u<ph->execution_unit_count;++u)++paths[kernels[units[u].kernel_config_id].kernel_id];
            }
        }
        const std::pair<UINT,UINT> expected_paths[]={
            {CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8,4},
            {CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8,2},
            {CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8,2},
            {CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16,2},
            {CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8,1},
            {CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA,1},
            {CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY,3},
            {CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS,1}};
        for(auto [id,count]:expected_paths){
            const UINT expected=cfg.profile==Profile::REFERENCE?0U:count;
            if(paths[id]!=expected)
                std::cerr<<"[pythia-block-221] kernel="<<id<<" expected="<<expected<<" actual="<<paths[id]<<std::endl;
            EXIT_ERROR_CHECK_NE(expected,paths[id],"Pythia composed optimized path");
        }
        for(const auto& p:parameters)p.poison();
        std::vector<float> prefix;
        for(UINT pass=0;pass<3;++pass){
            auto* src=static_cast<float*>(input.data.ptr);auto* pos=static_cast<int32_t*>(ids.data.ptr);
            for(UINT i=0;i<tokens*C;++i)src[i]=fixture(i,71)+(pass==1&&i/C>=tokens/2?0.25f*fixture(i,97):0);
            for(UINT t=0;t<tokens;++t)pos[t]=t+(pass==2?CAP-tokens:0);
            if(expected_cache[pass].empty()){
                Vec x(src,src+tokens*C);const auto packed=affine(normalize(x,n1),C,3*C,all);
                Vec qref(tokens*C),kref(tokens*C),vref(tokens*C);
                double layout_separation=0;
                for(UINT t=0;t<tokens;++t)for(UINT h=0;h<H;++h)for(UINT j=0;j<D;++j){
                    UINT i=(t*H+h)*D+j,p=(t*H+h)*3*D+j;
                    qref[i]=packed[p];kref[i]=packed[p+D];vref[i]=packed[p+2*D];
                    layout_separation=std::max(layout_separation,std::abs(qref[i]-packed[t*3*C+h*D+j]));
                }
                EXIT_ERROR_CHECK_EQ(false,layout_separation>1e-3,"Pythia fixture must distinguish headwise QKV");
                Vec rqr=qref,rkr=kref;
                for(UINT t=0;t<tokens;++t)for(UINT h=0;h<H;++h)for(UINT j=0;j<R/2;++j){
                    UINT i=(t*H+h)*D+j;double angle=pos[t]*std::pow(10000.0,-2.0*j/R);
                    for(auto pair:{std::pair<Vec*,const Vec*>{&rqr,&qref},{&rkr,&kref}}){
                        (*pair.first)[i]=(*pair.second)[i]*std::cos(angle)-(*pair.second)[i+R/2]*std::sin(angle);
                        (*pair.first)[i+R/2]=(*pair.second)[i]*std::sin(angle)+(*pair.second)[i+R/2]*std::cos(angle);
                    }
                }
                Vec probabilities(H*tokens*tokens,0),context(tokens*C,0);
                for(UINT h=0;h<H;++h)for(UINT t=0;t<tokens;++t){
                    UINT base=(h*tokens+t)*tokens;double maximum=-INFINITY,total=0;
                    for(UINT j=0;j<=t;++j){
                        double dot=0;
                        for(UINT k=0;k<D;++k)dot+=rqr[(t*H+h)*D+k]*rkr[(j*H+h)*D+k];
                        probabilities[base+j]=dot*factor;maximum=std::max(maximum,probabilities[base+j]);
                    }
                    for(UINT j=0;j<=t;++j){probabilities[base+j]=std::exp(probabilities[base+j]-maximum);total+=probabilities[base+j];}
                    for(UINT j=0;j<=t;++j){
                        probabilities[base+j]/=total;
                        for(UINT k=0;k<D;++k)context[(t*H+h)*D+k]+=probabilities[base+j]*vref[(j*H+h)*D+k];
                    }
                }
                const auto attention=affine(context,C,C,attn);
                auto hidden=affine(normalize(x,n2),C,F,expanded);
                for(auto& a:hidden)a=0.5*a*(1+std::erf(a/std::sqrt(2.0)));
                const auto feedforward=affine(hidden,F,C,ffn);Vec expected(tokens*C);
                for(UINT i=0;i<tokens*C;++i)expected[i]=x[i]+feedforward[i]+attention[i];
                expected_cache[pass]={std::move(qref),std::move(kref),std::move(vref),std::move(rqr),std::move(rkr),
                                      std::move(probabilities),feedforward,std::move(expected)};
            }
            Value_t aq,ak,aval,arq,ark,ap,af,ay;
            auto start=std::chrono::steady_clock::now();
            network.run({&input,&ids,&scale},{&aq,&ak,&aval,&arq,&ark,&ap,&af,&ay});
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            UINT oi=0;double maximum=0;
            for(const Value_t* output:{&aq,&ak,&aval,&arq,&ark,&ap,&af,&ay}){
                const auto& ref=expected_cache[pass][oi++];EXIT_ERROR_CHECK_NE(ref.size(),output->data.shape.size,"Pythia oracle output size");
                const auto* actual=static_cast<const float*>(output->data.ptr);EXIT_ERROR_CHECK_EQ(nullptr,actual,"Pythia oracle missing output");
                for(UINT i=0;i<ref.size();++i){
                    double diff=std::abs(actual[i]-ref[i]);maximum=std::max(maximum,diff);
                    if(!std::isfinite(actual[i])||diff>3e-5+3e-4*std::abs(ref[i])){
                        std::cerr<<"[pythia-block-221] mismatch output="<<oi-1<<" index="<<i<<" expected="<<ref[i]<<" actual="<<actual[i]<<std::endl;
                        EXIT_ERROR_CHECK_EQ(true,true,"Pythia block independent oracle mismatch");
                    }
                }
            }
            auto* probability=static_cast<const float*>(ap.data.ptr);
            for(UINT h=0;h<H;++h)for(UINT t=0;t<tokens;++t){
                double sum=0;for(UINT j=0;j<tokens;++j){
                    float p=probability[(h*tokens+t)*tokens+j];sum+=p;
                    EXIT_ERROR_CHECK_EQ(false,p>=0,"Pythia negative probability");
                    if(j>t)EXIT_ERROR_CHECK_NE(0.0f,p,"Pythia future token not masked");
                }
                EXIT_ERROR_CHECK_EQ(false,std::abs(sum-1)<1e-5,"Pythia probability row sum");
            }
            const auto* actual=static_cast<const float*>(ay.data.ptr);
            if(pass==0)prefix.assign(actual,actual+(tokens/2)*C);
            if(pass==1)for(UINT i=0;i<prefix.size();++i)EXIT_ERROR_CHECK_NE(prefix[i],actual[i],"Pythia future input changed prefix");
            std::cout<<"[pythia-block-221] tokens="<<tokens<<" profile="<<cfg.name<<" pass="<<pass
                     <<" max_abs_diff="<<maximum<<" run_ms="<<ms<<" passed"<<std::endl;
        }
    }
}
}
void run_pythia_attention_oracle(){
    std::cout<<"[pythia-block-221] standard block H=8 D=64 FFN=2048 rotary=16; no KV cache; independent double oracle atol=3e-5 rtol=3e-4"<<std::endl;
    run_block(128);run_block(1);
    std::cout<<"[pythia-block-221] passed"<<std::endl;
}
}
