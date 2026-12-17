#include "cpu_ops.h"
#include <confinfer_sequence.h>
#include <sequence.h>
namespace Kernel {namespace backend {namespace cpu {
void execute_sequence(core::Layer* l,core::ExecContext_t*) {
    auto desc=[](const core::Data_t& d){EXIT_ERROR_CHECK_EQ(nullptr,d.ptr,"Sequence data missing");confinfer_sequence_tensor_t v{};v.ptr=d.ptr;v.dtype=static_cast<uint32_t>(d.dtype);v.rank=d.shape.ndim;v.count=d.shape.size;v.bytes=v.count*4;
        for(UINT j=0;j<v.rank;++j)v.dims[j]=d.shape.dims[j];return v;};
    confinfer_sequence_tensor_t x[3]{},y[3]{},st{};UINT rows=0;
    EXIT_ERROR_CHECK_EQ(true,l->inputNum()>3 || l->outputNum()>3,"Sequence IO count");
    for(UINT j=0;j<l->inputNum();++j)x[j]=desc(l->input(j).data);
    for(UINT j=0;j<l->outputNum();++j)y[j]=desc(l->output(j).data);
    const auto* typed=dynamic_cast<const core::Sequence_L*>(l);
    EXIT_ERROR_CHECK_EQ(nullptr,typed,"Sequence layer type");
    const UINT capacity=typed->capacity();
    const auto* p=l->param(core::ParamRole::STATE);if(p)st=desc(*p);
    EXIT_ERROR_CHECK_EQ(false,sequence_contract(static_cast<UINT>(l->type()),x,l->inputNum(),y,l->outputNum(),p?&st:nullptr,capacity,&rows),"Sequence contract invalid");
    EXIT_ERROR_CHECK_EQ(false,sequence_run(static_cast<UINT>(l->type()),x,y,p?&st:nullptr,0,rows,false,capacity),"Sequence state or index invalid");
}
}}}
