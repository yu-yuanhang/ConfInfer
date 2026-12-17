#include <embedding.h>
#include <confinfer_protocol.h>
#include <confinfer_embedding.h>
#include <generic/utils.h>
namespace Kernel { namespace core {
Embedding::Embedding(UINT rows, UINT width):OpSignature(LayerType::EMBEDDING),_rows(rows),_width(width) {
    EXIT_ERROR_CHECK_EQ(true,!rows || !width || uint64_t(rows)*width > UINT32_MAX/sizeof(float),"Embedding table too large");
}
Embedding_L::Embedding_L(UINT rows,UINT width,OpSignature* op):Layer(LayerType::EMBEDDING,op),_rows(rows),_width(width) {}
Layer& Embedding::operator()(Value_t& input) {
    auto* layer=new Embedding_L(_rows,_width,this);dealParams(layer);_layers.push_back(layer);return layer->link(input);
}
void Embedding_L::makeParams(Params* params) {
    auto* p=new Data_t(PARAM_CONST|PARAM_OWN_DATA,{_rows,_width});
    p->ptr=new char[size_t(_rows)*_width*sizeof(float)];
    fill_random(p->ptr,p->dtype,p->shape.size,TIMESEED);params->insert(ParamRole::WEIGHT,p);
}
void Embedding_L::makeOutputs() {
    EXIT_ERROR_CHECK_NE(1U,_inputs.size(),"Embedding expects one index tensor");
    const auto& data=_inputs[0]->data;
    EXIT_ERROR_CHECK_NE(DataType::INT32,data.dtype,"Embedding indices require INT32");
    EXIT_ERROR_CHECK_EQ(true,!data.shape.ndim || data.shape.ndim>=CONFINFER_VALUE_MAX_DIMS ||
        !data.shape.size || uint64_t(data.shape.size)*_width>UINT32_MAX/sizeof(float),"Embedding output shape invalid");
    auto output=std::make_unique<Value_t>(PARAM_INTERMEDIATE|PARAM_OWN_DATA);
    output->copyDescFrom(*_inputs[0]);output->data.dtype=DataType::FP32;
    output->data.flags=PARAM_INTERMEDIATE|PARAM_OWN_DATA;
    output->data.shape.dims[output->data.shape.ndim++]=_width;
    output->data.shape.size*=_width;
    output->data.ptr=new char[size_t(output->data.shape.size)*sizeof(float)];
    output->producer=this;output->output_index=0;output->kind=OutputKind::Default;
    _outputs.clear();_outputs.push_back(std::move(output));
}
}}
