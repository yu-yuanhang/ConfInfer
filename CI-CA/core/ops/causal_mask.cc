#include <causal_mask.h>
#include <confinfer_causal_mask.h>
namespace Kernel { namespace core {
Layer& CausalMask::operator()(Value_t& scores, Value_t& positions, Value_t& valid_length) {
    auto *layer = new CausalMask_L(this);
    dealParams(layer); _layers.push_back(layer);
    return layer->link(scores, positions, valid_length);
}
void CausalMask_L::makeOutputs() {
    EXIT_ERROR_CHECK_NE(3U, _inputs.size(), "CausalMask expects scores, positions and valid length");
    const auto& x = _inputs[0]->data;
    const auto& p = _inputs[1]->data;
    const auto& l = _inputs[2]->data;
    uint32_t rows = 0;
    EXIT_ERROR_CHECK_EQ(true, x.dtype != DataType::FP32 || p.dtype != DataType::INT32 || l.dtype != DataType::INT32 ||
        !confinfer_causal_mask_shape(x.shape.ndim,x.shape.dims,p.shape.ndim,p.shape.dims,l.shape.ndim,l.shape.dims,&rows),
        "CausalMask shape or dtype invalid");
    EXIT_ERROR_CHECK_EQ(true, uint64_t(rows)*x.shape.dims[2] != x.shape.size ||
        p.shape.size != x.shape.dims[1] || l.shape.size != 1, "CausalMask element count invalid");
    auto out = std::make_unique<Value_t>(PARAM_INTERMEDIATE | PARAM_OWN_DATA);
    out->copyDescFrom(*_inputs[0]); out->data.flags = PARAM_INTERMEDIATE | PARAM_OWN_DATA;
    out->data.ptr = new char[size_t(x.shape.size)*sizeof(float)];
    out->producer=this; out->output_index=0; out->kind=OutputKind::Default;
    _outputs.clear(); _outputs.push_back(std::move(out));
}
}}
