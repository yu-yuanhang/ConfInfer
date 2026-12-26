#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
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
float fixture(UINT i, UINT salt) {
    unsigned x = (i + 1U) * 1664525U + salt * 1013904223U;
    x ^= x >> 13; x *= 2246822519U; x ^= x >> 16;
    return float(int(x % 257U) - 128) / 128.0f;
}
std::vector<double> linear(const std::vector<double>& x, UINT rows, UINT in,
                           UINT out, Layer& layer) {
    const float* w = static_cast<const float*>(layer.param(ParamRole::WEIGHT)->ptr);
    const float* b = static_cast<const float*>(layer.param(ParamRole::BIAS)->ptr);
    std::vector<double> y(rows * out);
    for (UINT r = 0; r < rows; ++r)
        for (UINT j = 0; j < out; ++j) {
            double sum = b[j];
            for (UINT k = 0; k < in; ++k) sum += x[r*in+k] * w[j*in+k];
            y[r*out+j] = sum;
        }
    return y;
}
void run_attention(UINT batch, UINT tokens, UINT heads, UINT depth) {
    const UINT width = heads * depth, rows = batch * tokens;
    const float eps = 1e-6f, factor = 1.0f / std::sqrt(float(depth));
    Value_t symbol({batch,tokens,width}), scalar({1});
    Value_t input({batch,tokens,width}), scale({1}); input.alloc(); scale.alloc();
    *static_cast<float*>(scale.data.ptr) = factor;
    LayerNorm norm({width},eps,true);
    Linear qkv(width,3*width,true), projection(width,width,true);
    Slice qs({0,0,0},{batch,tokens,width});
    Slice ks({0,0,width},{batch,tokens,width});
    Slice vs({0,0,2*width},{batch,tokens,width});
    Reshape split({batch,tokens,heads,depth}), merge({batch,tokens,width});
    Transpose qorder({0,2,1,3}), korder({0,2,3,1}), vorder({0,2,1,3}), outorder({0,2,1,3});
    MatMul qk, av; Mul multiply; Softmax softmax(-1); Add residual(1.0f);
    auto& ln = norm(symbol); auto& packed = qkv(ln.output());
    auto& qslice = qs(packed.output()); auto& kslice = ks(packed.output()); auto& vslice = vs(packed.output());
    auto& qr = split(qslice.output()); auto& kr = split(kslice.output()); auto& vr = split(vslice.output());
    auto& q = qorder(qr.output()); auto& k = korder(kr.output()); auto& v = vorder(vr.output());
    auto& scores = qk(q.output(),k.output()); auto& scaled = multiply(scores.output(),scalar);
    auto& probability = softmax(scaled.output()); auto& product = av(probability.output(),v.output());
    auto& reordered = outorder(product.output()); auto& joined = merge(reordered.output());
    auto& projected = projection(joined.output()); auto& result = residual(projected.output(),symbol);
    for (Layer* l : {&ln,&packed,&qslice,&kslice,&vslice,&qr,&kr,&vr,&q,&k,&v,&scores,
                     &scaled,&probability,&product,&reordered,&joined,&projected,&result})
        l->setExecDomain(ExecutionDomain::ED_CPU_TEE);
    for (Layer* l : {&packed,&projected}) {
        auto* w = l->param(ParamRole::WEIGHT); auto* b = l->param(ParamRole::BIAS);
        for (UINT i=0;i<w->shape.size;++i) static_cast<float*>(w->ptr)[i]=fixture(i,l==&packed?7:11)/32.0f;
        for (UINT i=0;i<b->shape.size;++i) static_cast<float*>(b->ptr)[i]=fixture(i,17)/64.0f;
    }
    auto* gamma = static_cast<float*>(ln.param(ParamRole::WEIGHT)->ptr);
    auto* beta = static_cast<float*>(ln.param(ParamRole::BIAS)->ptr);
    for (UINT i=0;i<width;++i) { gamma[i]=1.0f+fixture(i,19)/8.0f; beta[i]=fixture(i,23)/16.0f; }
    Graph graph({{"input",symbol},{"scale",scalar}},
                {{"normalized",ln.output()},{"probabilities",probability.output()},{"result",result.output()}});
    using Profile=image::ModelImagePlanProfile;
    struct Config { Profile profile; const char* name; UINT slots; };
    const Config configs[]={{Profile::REFERENCE,"REFERENCE",1},{Profile::DYNAMIC_DATA,"DYNAMIC_DATA",1},
        {Profile::PARALLEL,"PARALLEL_1",1},{Profile::PARALLEL,"PARALLEL_2",2},{Profile::PARALLEL,"PARALLEL_4",4}};
    auto* tee=dynamic_cast<backend::Backend_CPU_TEE*>(EXECUTOR->backend(backend::BackendKind::BK_CPU_TEE));
    EXIT_ERROR_CHECK_EQ(nullptr,tee,"Attention TEE backend missing");
    for (const auto& cfg:configs) {
        tee->setImagePlanProfile(cfg.profile); tee->setParallelWorkerCount(cfg.slots);
        Network network(graph); network.prepare(); validate_all_tee_plan(network);
        image::ModelImagePlanner planner;
        auto plan=planner.makePlan(network.partGraph().parts(),cfg.profile,{},0,cfg.slots);
        UINT matmuls=0, rhs_packs=0, packed_regions=0, goi=0;
        UINT expected_bytes=batch*heads*std::max(((tokens+7)/8)*(depth+1)*8,((depth+7)/8)*(tokens+1)*8)*sizeof(float);
        for (const auto& part:network.partGraph().parts()) {
            const auto* pp=plan.findPartition(part.id()); if (!pp) continue;
            for (const auto& tr:pp->transforms) {
                if (tr.kind!=CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS) continue;
                ++rhs_packs;
                goi += tr.flags == CONFINFER_MATMUL_RHS_GOI;
                EXIT_ERROR_CHECK_NE(CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE,tr.phase,"Attention RHS must repack during execute");
            }
            for (const auto& region:pp->memory_regions) {
                if (region.kind!=CONFINFER_MODEL_IMAGE_REGION_MATMUL_PACKED_RHS) continue;
                ++packed_regions;
                EXIT_ERROR_CHECK_NE(expected_bytes,region.size,"Attention RHS workspace must reuse maximum size");
            }
            for (const auto& unit:pp->units)
                if (pp->kernel_configs.at(unit.kernel_config_id).kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8) ++matmuls;
        }
        EXIT_ERROR_CHECK_NE(cfg.profile!=Profile::REFERENCE && depth%4U==0 ? 1U : 0U,
                            goi, "Attention RHS transpose selection");
        EXIT_ERROR_CHECK_NE(cfg.profile==Profile::REFERENCE?0U:2U,matmuls,"Attention packed MatMul paths");
        EXIT_ERROR_CHECK_NE(cfg.profile==Profile::REFERENCE?0U:2U,rhs_packs,"Attention dynamic pack count");
        EXIT_ERROR_CHECK_NE(cfg.profile==Profile::REFERENCE?0U:1U,packed_regions,"Attention shared packed workspace");
        for (UINT pass=0;pass<3;++pass) {
            auto* src=static_cast<float*>(input.data.ptr);
            std::vector<double> normalized(rows*width);
            for (UINT i=0;i<rows*width;++i) src[i]=fixture(i,31+pass*13);
            for (UINT r=0;r<rows;++r) {
                double mean=0,variance=0;
                for(UINT j=0;j<width;++j) mean+=src[r*width+j];
                mean/=width;
                for(UINT j=0;j<width;++j) { double d=src[r*width+j]-mean; variance+=d*d; }
                double inv=1.0/std::sqrt(variance/width+eps);
                for(UINT j=0;j<width;++j) normalized[r*width+j]=(src[r*width+j]-mean)*inv*gamma[j]+beta[j];
            }
            const auto all=linear(normalized,rows,width,3*width,packed);
            std::vector<double> prob(batch*heads*tokens*tokens), joined_ref(rows*width,0);
            for(UINT b=0;b<batch;++b) for(UINT h=0;h<heads;++h) for(UINT t=0;t<tokens;++t) {
                const UINT base=((b*heads+h)*tokens+t)*tokens;
                double maximum=-INFINITY,total=0;
                for(UINT s=0;s<tokens;++s) {
                    double dot=0;
                    for(UINT d=0;d<depth;++d)
                        dot+=all[(b*tokens+t)*3*width+h*depth+d]*all[(b*tokens+s)*3*width+width+h*depth+d];
                    prob[base+s]=dot*factor; maximum=std::max(maximum,prob[base+s]);
                }
                for(UINT s=0;s<tokens;++s) { prob[base+s]=std::exp(prob[base+s]-maximum); total+=prob[base+s]; }
                for(UINT s=0;s<tokens;++s) {
                    prob[base+s]/=total;
                    for(UINT d=0;d<depth;++d)
                        joined_ref[(b*tokens+t)*width+h*depth+d]+=prob[base+s]*all[(b*tokens+s)*3*width+2*width+h*depth+d];
                }
            }
            auto expected=linear(joined_ref,rows,width,width,projected);
            for(UINT i=0;i<rows*width;++i) expected[i]+=src[i];
            Value_t a,p,y;
            const auto begin=std::chrono::steady_clock::now(); network.run({&input,&scale},{&a,&p,&y});
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            double max_abs=0; UINT index=0;
            const std::vector<double>* refs[]={&normalized,&prob,&expected};
            for(const Value_t* output:{&a,&p,&y}) {
                const auto& ref=*refs[index++];
                EXIT_ERROR_CHECK_NE(ref.size(),output->data.shape.size,"Attention output size");
                const float* data=static_cast<const float*>(output->data.ptr);
                EXIT_ERROR_CHECK_EQ(nullptr,data,"Attention output missing");
                for(UINT i=0;i<ref.size();++i) {
                    const double diff=std::fabs(data[i]-ref[i]); max_abs=std::max(max_abs,diff);
                    if(!std::isfinite(data[i]) || diff>2e-5+2e-4*std::fabs(ref[i])) {
                        std::cerr<<"[attention-208] mismatch output="<<index-1<<" index="<<i<<" expected="<<ref[i]<<" actual="<<data[i]<<std::endl;
                        EXIT_ERROR_CHECK_EQ(true,true,"Attention independent oracle mismatch");
                    }
                }
            }
            std::cout<<"[attention-208] batch="<<batch<<" tokens="<<tokens<<" heads="<<heads<<" depth="<<depth
                     <<" profile="<<cfg.name<<" pass="<<pass<<" packed_matmuls="<<matmuls
                     <<" max_abs_diff="<<max_abs<<" run_ms="<<ms<<" passed"<<std::endl;
        }
    }
}
}
void run_attention_oracle() {
    std::cout<<"[attention-208] begin independent float64 oracle atol=2e-5 rtol=2e-4"<<std::endl;
    run_attention(1,197,3,64);
    run_attention(2,5,2,7);
    run_attention(1,1,1,1);
    std::cout<<"[attention-208] passed"<<std::endl;
}
}
