#pragma once
#include <memory>
#include <unordered_set>
#include <ops.h>
#include <core/Graph.h>
namespace confinfer_demo {
using namespace Kernel;
using namespace Kernel::core;
class AWDGraph {
public:
 template<class T,class... A>T& op(A&&... a){auto p=std::make_unique<T>(std::forward<A>(a)...);T& v=*p;operators.push_back(std::move(p));return v;}
 Value_t& keep(Layer& l){l.requireTEE();layers.push_back(&l);return l.output();}
 Value_t& slice(Value_t& x,UINT row,UINT col,UINT rows,UINT cols){return keep(op<Slice>(std::vector<UINT>{row,col},std::vector<UINT>{rows,cols})(x));}
 struct Recurrent {Layer* input;Layer* hidden;UINT width;};
 std::vector<Recurrent> recurrent;
 std::vector<Value_t*> final_h,final_c;
 Value_t& lstm(Value_t& x,Value_t& h0,Value_t& c0,UINT steps,UINT input_width,UINT hidden){
  auto& input_op=op<Linear>(input_width,4*hidden,true);auto& ih=input_op(x);keep(ih);
  auto& hidden_op=op<Linear>(hidden,4*hidden,true);
  Value_t* h=&h0;Value_t* c=&c0;Value_t* sequence=nullptr;
  Layer* hh_first=nullptr;
  for(UINT t=0;t<steps;++t){
   auto& hh=hidden_op(*h);keep(hh);if(!hh_first)hh_first=&hh;
   auto& xrow=slice(ih.output(),t,0,1,4*hidden);
   auto& gates=keep(op<Add>(1.0f)(xrow,hh.output()));
   auto& ip=slice(gates,0,0,1,hidden);auto& fp=slice(gates,0,hidden,1,hidden);
   auto& gp=slice(gates,0,2*hidden,1,hidden);auto& opart=slice(gates,0,3*hidden,1,hidden);
   auto& i=keep(op<Sigmoid>(false)(ip));auto& f=keep(op<Sigmoid>(false)(fp));
   auto& g=keep(op<Tanh>(false)(gp));auto& o=keep(op<Sigmoid>(false)(opart));
   auto& forget=keep(op<Mul>()(f,*c));auto& update=keep(op<Mul>()(i,g));
   c=&keep(op<Add>(1.0f)(forget,update));auto& activated=keep(op<Tanh>(false)(*c));
   h=&keep(op<Mul>()(o,activated));
   sequence=sequence?&keep(op<Concat>(0)(*sequence,*h)):h;
  }
  recurrent.push_back({&ih,hh_first,hidden});final_h.push_back(h);final_c.push_back(c);
  return *sequence;
 }
 uint64_t initialize(uint32_t seed,uint64_t* hash_out=nullptr){
  std::unordered_set<UINT> seen;uint64_t count=0,hash=UINT64_C(14695981039346656037);
  for(auto* l:layers)for(auto role:{ParamRole::WEIGHT,ParamRole::BIAS}){
   const auto* p=l->param(role);if(!p||!p->ptr||!seen.insert(l->paramId(role)).second)continue;
   auto* data=static_cast<float*>(p->ptr);
   for(UINT i=0;i<p->shape.size;++i){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;data[i]=float(int(seed&65535)-32768)/32768.0f*0.02f;}
   count+=p->shape.size;auto* bytes=reinterpret_cast<const unsigned char*>(data);
   for(size_t i=0;i<size_t(p->shape.size)*4;++i){hash^=bytes[i];hash*=UINT64_C(1099511628211);}
  }
  if(hash_out) { *hash_out=hash; }
  return count;
 }
private:
 std::vector<std::unique_ptr<OpSignature>> operators;
 std::vector<Layer*> layers;
};
}
