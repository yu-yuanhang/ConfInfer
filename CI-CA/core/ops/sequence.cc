#include <sequence.h>
#include <confinfer_sequence.h>
namespace Kernel { namespace core {
SequenceOp::SequenceOp(LayerType kind,UINT capacity,UINT heads,UINT width):OpSignature(kind),_capacity(capacity),_heads(heads),_width(width) {
    EXIT_ERROR_CHECK_EQ(true,kind!=LayerType::ARGMAX && (!capacity || capacity>INT32_MAX),"Sequence capacity invalid");
    EXIT_ERROR_CHECK_EQ(true,kind==LayerType::CACHE_ROWS && (!heads || !width || uint64_t(heads)*capacity>UINT32_MAX/4U/width),"Cache shape invalid");
}
Sequence_L* SequenceOp::create(){auto* l=new Sequence_L(_type,_capacity,_heads,_width,this);dealParams(l);_layers.push_back(l);return l;}
Layer& SequenceOp::operator()(Value_t& a){return create()->link(a);}
Layer& SequenceOp::operator()(Value_t& a,Value_t& b){return create()->link(a,b);}
Layer& SequenceOp::operator()(Value_t& a,Value_t& b,Value_t& c){return create()->link(a,b,c);}
void Sequence_L::makeParams(Params* params){
    if(type()==LayerType::ARGMAX)return;
    auto* p=type()==LayerType::CACHE_ROWS?new Data_t(PARAM_OWN_DATA,{_heads,_capacity,_width}):new Data_t(PARAM_OWN_DATA,{3});
    p->dtype=type()==LayerType::CACHE_ROWS?DataType::FP32:DataType::INT32;
    p->ptr=new char[size_t(p->shape.size)*4]();params->insert(ParamRole::STATE,p);
}
void Sequence_L::makeOutputs(){
    EXIT_ERROR_CHECK_EQ(true,_inputs.empty(),"Sequence input missing");
    auto add=[&](std::initializer_list<UINT> dims,DataType dtype){
        auto out=std::make_unique<Value_t>(dims,dtype);out->alloc();out->data.flags=PARAM_INTERMEDIATE|PARAM_OWN_DATA;
        out->producer=this;out->output_index=_outputs.size();out->kind=OutputKind::Default;_outputs.push_back(std::move(out));
    };
    _outputs.clear();
    if(type()==LayerType::SEQUENCE_START){const UINT n=_inputs[0]->data.shape.size;add({n},DataType::INT32);add({n},DataType::INT32);add({1},DataType::INT32);}
    else if(type()==LayerType::CACHE_ROWS)add({_heads,_capacity,_width},DataType::FP32);
    else if(type()==LayerType::ARGMAX)add({_inputs[0]->data.shape.dims[0]},DataType::INT32);
    else add({1},DataType::INT32);
    auto desc=[](const Data_t& v){confinfer_sequence_tensor_t t{};t.ptr=nullptr;t.dtype=static_cast<UINT>(v.dtype);t.rank=v.shape.ndim;t.count=v.shape.size;t.bytes=t.count*4;
        for(UINT d=0;d<t.rank;++d)t.dims[d]=v.shape.dims[d];return t;};
    confinfer_sequence_tensor_t x[3]{},y[3]{},st{};UINT rows=0;
    for(UINT j=0;j<_inputs.size();++j){EXIT_ERROR_CHECK_EQ(true,j>=3,"Sequence input count");x[j]=desc(_inputs[j]->data);}
    for(UINT j=0;j<_outputs.size();++j){y[j]=desc(_outputs[j]->data);}
    const auto* p=param(ParamRole::STATE);if(p){st=desc(*p);}
    EXIT_ERROR_CHECK_EQ(false,sequence_contract(static_cast<UINT>(type()),x,_inputs.size(),y,_outputs.size(),p?&st:nullptr,_capacity,&rows),"Sequence shape contract");
}
}}
