#include <rotary.h>
#include <confinfer_rope.h>
namespace Kernel { namespace core {
Layer& Rotary::operator()(Value_t& input, Value_t& coefficients) {
    auto *layer = new Rotary_L(this);
    dealParams(layer); _layers.push_back(layer);
    return layer->link(input, coefficients);
}
void Rotary_L::makeOutputs() {
    EXIT_ERROR_CHECK_NE(2U, _inputs.size(), "Rotary expects input and coefficients");
    const auto& x = _inputs[0]->data;
    const auto& c = _inputs[1]->data;
    uint32_t rows = 0;
    EXIT_ERROR_CHECK_EQ(true, x.dtype != DataType::FP32 || c.dtype != DataType::FP32 ||
        !confinfer_rope_shape(x.shape.ndim, x.shape.dims, c.shape.ndim, c.shape.dims, &rows),
        "Rotary shape or dtype invalid");
    EXIT_ERROR_CHECK_EQ(true, uint64_t(rows)*x.shape.dims[2] != x.shape.size ||
        uint64_t(c.shape.dims[0])*c.shape.dims[1] != c.shape.size, "Rotary element count invalid");
    auto out = std::make_unique<Value_t>(PARAM_INTERMEDIATE | PARAM_OWN_DATA);
    out->copyDescFrom(*_inputs[0]);
    out->data.flags = PARAM_INTERMEDIATE | PARAM_OWN_DATA;
    out->data.ptr = new char[size_t(x.shape.size) * sizeof(float)];
    out->producer = this; out->output_index = 0; out->kind = OutputKind::Default;
    _outputs.clear(); _outputs.push_back(std::move(out));
}
}}
