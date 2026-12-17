#include <csr.h>
#include <confinfer_csr.h>
namespace Kernel { namespace core {
CsrAggregate::CsrAggregate(UINT rows,UINT edges):OpSignature(LayerType::CSR_AGGREGATE),_rows(rows),_edges(edges){
    EXIT_ERROR_CHECK_EQ(true,rows>=INT32_MAX || edges>INT32_MAX || !confinfer_csr_packed_bytes(rows,edges),"CSR capacity invalid");
}
CsrAggregate_L::CsrAggregate_L(UINT rows,UINT edges,OpSignature* op):Layer(LayerType::CSR_AGGREGATE,op),_rows(rows),_edges(edges){}
Layer& CsrAggregate::operator()(Value_t& input){
    auto* layer=new CsrAggregate_L(_rows,_edges,this);dealParams(layer);_layers.push_back(layer);return layer->link(input);
}
void CsrAggregate_L::makeParams(Params* params){
    const ParamRole roles[]={ParamRole::CSR_ROWPTR,ParamRole::CSR_COLUMNS,ParamRole::CSR_WEIGHTS};
    for(UINT i=0;i<3;++i){
        UINT n=i==0?_rows+1:_edges;
        auto* p=new Data_t(PARAM_CONST|PARAM_OWN_DATA,{n});
        p->dtype=i==2?DataType::FP32:DataType::INT32;p->ptr=new char[size_t(n)*4]();params->insert(roles[i],p);
    }
}
void CsrAggregate_L::makeOutputs(){
    EXIT_ERROR_CHECK_NE(1U,_inputs.size(),"CSR expects one input");
    const auto& x=_inputs[0]->data;
    EXIT_ERROR_CHECK_EQ(true,x.dtype!=DataType::FP32 || x.shape.ndim!=2 || !x.shape.dims[0] || !x.shape.dims[1] ||
        uint64_t(x.shape.dims[0])*x.shape.dims[1]>INT32_MAX/4U || uint64_t(_rows)*x.shape.dims[1]>UINT32_MAX/4U,"CSR tensor shape invalid");
    auto output=std::make_unique<Value_t>(PARAM_INTERMEDIATE|PARAM_OWN_DATA);
    output->copyDescFrom(*_inputs[0]);output->data.shape.dims[0]=_rows;output->data.shape.size=_rows*x.shape.dims[1];
    output->data.flags=PARAM_INTERMEDIATE|PARAM_OWN_DATA;output->data.ptr=new char[size_t(output->data.shape.size)*4];
    output->producer=this;output->output_index=0;output->kind=OutputKind::Default;_outputs.clear();_outputs.push_back(std::move(output));
}
}}
