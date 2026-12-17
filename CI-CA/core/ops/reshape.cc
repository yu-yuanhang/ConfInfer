#include <confinfer_slice.h>
#include <reshape.h>

namespace Kernel {
namespace core {

namespace {
UINT normalize_dim(INT dim, UINT ndim, const char* name) {
    INT normalized = dim;
    if (normalized < 0) {
        normalized += static_cast<INT>(ndim);
    }
    EXIT_ERROR_CHECK_EQ(false,
        normalized >= 0 && normalized < static_cast<INT>(ndim),
        "%s dim out of range", name);
    return static_cast<UINT>(normalized);
}
} // namespace

Flatten_L::~Flatten_L() {}
Flatten::~Flatten() {}

Flatten_L::Flatten_L(INT startDim,
                     INT endDim,
                     OpSignature *opSignature):
    Layer(LayerType::FLATTEN, opSignature),
    _startDim(startDim),
    _endDim(endDim) {}

void Flatten_L::makeParams(Params *params) {
    (void)params;
}

void Flatten_L::makeOutputs() {
    EXIT_ERROR_CHECK_NE(1, _inputs.size(), "Flatten only supports one input");
    Value_t* input = _inputs[0];
    EXIT_ERROR_CHECK_EQ(nullptr, input, "Flatten input is nullptr");

    const DataShape_t& in_shape = input->data.shape;
    EXIT_ERROR_CHECK_EQ(0, in_shape.ndim, "Flatten input ndim must be > 0");

    const UINT start_dim = normalize_dim(_startDim, in_shape.ndim, "Flatten start");
    const UINT end_dim = normalize_dim(_endDim, in_shape.ndim, "Flatten end");
    EXIT_ERROR_CHECK_EQ(false, start_dim <= end_dim, "Flatten start_dim must be <= end_dim");

    std::unique_ptr<Value_t> out =
        std::make_unique<Value_t>(PARAM_INTERMEDIATE | PARAM_OWN_DATA);
    out->copyDescFrom(*input);
    out->data.flags = PARAM_INTERMEDIATE | PARAM_OWN_DATA;

    DataShape_t& out_shape = out->data.shape;
    UINT flattened = 1;
    for (UINT d = start_dim; d <= end_dim; ++d) {
        flattened *= in_shape.dims[d];
    }

    out_shape.ndim = in_shape.ndim - (end_dim - start_dim);
    UINT out_idx = 0;
    for (UINT d = 0; d < start_dim; ++d) {
        out_shape.dims[out_idx++] = in_shape.dims[d];
    }
    out_shape.dims[out_idx++] = flattened;
    for (UINT d = end_dim + 1; d < in_shape.ndim; ++d) {
        out_shape.dims[out_idx++] = in_shape.dims[d];
    }
    out_shape.size = in_shape.size;

    out->data.ptr = new(std::nothrow) char[out_shape.size * out->data.getTypeSize()];
    EXIT_ERROR_CHECK_EQ(nullptr, out->data.ptr, "Flatten output allocation failed");
    out->producer = this;
    out->output_index = 0;
    out->kind = OutputKind::Default;

    _outputs.clear();
    _outputs.reserve(1);
    _outputs.push_back(std::move(out));
}

UINT Flatten_L::calcWorkspaceSize() { return 0; }

Flatten::Flatten(INT start_dim, INT end_dim):
    OpSignature(LayerType::FLATTEN),
    _startDim(start_dim),
    _endDim(end_dim) {}

Layer &Flatten::operator()(Value_t &value) {
    Layer *l = (Layer *) new(std::nothrow) Flatten_L(_startDim, _endDim, this);
    EXIT_ERROR_CHECK_EQ(l, nullptr, "(new) heap allocation failed");
    dealParams(l);
    _layers.push_back(l);
    return l->link(value);
}

Reshape_L::Reshape_L(const std::vector<UINT>& shape, OpSignature* signature):
    Layer(LayerType::RESHAPE, signature), _shape(shape) {}

void Reshape_L::makeParams(Params* params) { (void)params; }

void Reshape_L::makeOutputs() {
    EXIT_ERROR_CHECK_NE(1U, _inputs.size(), "Reshape requires one input");
    const Value_t* input = _inputs[0];
    EXIT_ERROR_CHECK_EQ(nullptr, input, "Reshape input missing");
    UINT count = 1;
    for (UINT dim : _shape) {
        EXIT_ERROR_CHECK_EQ(true, count > UINT32_MAX / dim,
                            "Reshape element count overflow");
        count *= dim;
    }
    EXIT_ERROR_CHECK_NE(input->data.shape.size, count, "Reshape element count mismatch");
    EXIT_ERROR_CHECK_EQ(true, count > UINT32_MAX / input->data.getTypeSize(),
                        "Reshape byte size overflow");
    auto out = std::make_unique<Value_t>(PARAM_INTERMEDIATE | PARAM_OWN_DATA);
    out->copyDescFrom(*input);
    out->data.flags = PARAM_INTERMEDIATE | PARAM_OWN_DATA;
    out->data.shape = DataShape_t();
    out->data.shape.ndim = static_cast<UINT>(_shape.size());
    out->data.shape.size = count;
    for (UINT d = 0; d < _shape.size(); ++d) out->data.shape.dims[d] = _shape[d];
    out->data.ptr = new(std::nothrow) char[count * out->data.getTypeSize()];
    EXIT_ERROR_CHECK_EQ(nullptr, out->data.ptr, "Reshape allocation failed");
    out->producer = this;
    out->output_index = 0;
    out->kind = OutputKind::Default;
    _outputs.clear();
    _outputs.push_back(std::move(out));
}

Reshape::Reshape(const std::vector<UINT>& shape):
    OpSignature(LayerType::RESHAPE), _shape(shape) {
    EXIT_ERROR_CHECK_EQ(true, shape.empty() || shape.size() > PARAM_MAX_DIMS,
                        "Reshape rank out of range");
    for (UINT dim : shape)
        EXIT_ERROR_CHECK_EQ(0U, dim, "Reshape requires positive explicit dimensions");
}

Layer& Reshape::operator()(Value_t& value) {
    Layer* layer = new(std::nothrow) Reshape_L(_shape, this);
    EXIT_ERROR_CHECK_EQ(nullptr, layer, "Reshape layer allocation failed");
    dealParams(layer);
    _layers.push_back(layer);
    return layer->link(value);
}

Transpose_L::Transpose_L(const std::vector<UINT>& perm, OpSignature* signature):
    Layer(LayerType::TRANSPOSE, signature), _perm(perm) {}

void Transpose_L::makeOutputs() {
    EXIT_ERROR_CHECK_NE(1U, _inputs.size(), "Transpose requires one input");
    const auto* input = _inputs[0];
    EXIT_ERROR_CHECK_EQ(nullptr, input, "Transpose input missing");
    EXIT_ERROR_CHECK_NE(DataType::FP32, input->data.dtype, "Transpose requires FP32");
    EXIT_ERROR_CHECK_NE(_perm.size(), input->data.shape.ndim, "Transpose rank mismatch");
    uint64_t bytes = sizeof(float);
    for (UINT d = 0; d < _perm.size(); ++d) {
        EXIT_ERROR_CHECK_EQ(0U, input->data.shape.dims[d], "Transpose empty dimension");
        bytes *= input->data.shape.dims[d];
        EXIT_ERROR_CHECK_EQ(true, bytes > UINT32_MAX, "Transpose size overflow");
    }
    EXIT_ERROR_CHECK_NE(bytes / sizeof(float), input->data.shape.size, "Transpose size mismatch");
    auto out = std::make_unique<Value_t>(PARAM_INTERMEDIATE | PARAM_OWN_DATA);
    out->copyDescFrom(*input);
    out->data.flags = PARAM_INTERMEDIATE | PARAM_OWN_DATA;
    for (UINT d = 0; d < _perm.size(); ++d)
        out->data.shape.dims[d] = input->data.shape.dims[_perm[d]];
    out->data.ptr = new(std::nothrow) char[bytes];
    EXIT_ERROR_CHECK_EQ(nullptr, out->data.ptr, "Transpose allocation failed");
    out->producer = this; out->output_index = 0; out->kind = OutputKind::Default;
    _outputs.clear(); _outputs.push_back(std::move(out));
}

Transpose::Transpose(const std::vector<UINT>& perm):
    OpSignature(LayerType::TRANSPOSE), _perm(perm) {
    EXIT_ERROR_CHECK_EQ(true, perm.empty() || perm.size() > PARAM_MAX_DIMS,
                        "Transpose rank out of range");
    UINT seen = 0;
    for (UINT axis : perm) {
        EXIT_ERROR_CHECK_EQ(true, axis >= perm.size(), "Transpose axis out of range");
        EXIT_ERROR_CHECK_EQ(true, (seen & (1U << axis)) != 0, "Transpose duplicate axis");
        seen |= 1U << axis;
    }
}

Layer& Transpose::operator()(Value_t& value) {
    Layer* layer = new(std::nothrow) Transpose_L(_perm, this);
    EXIT_ERROR_CHECK_EQ(nullptr, layer, "Transpose layer allocation failed");
    dealParams(layer); _layers.push_back(layer);
    return layer->link(value);
}

Slice_L::Slice_L(const std::vector<UINT>& offsets, const std::vector<UINT>& sizes, OpSignature* signature):
    Layer(LayerType::SLICE, signature), _offsets(offsets), _sizes(sizes) {}
void Slice_L::makeOutputs() {
    EXIT_ERROR_CHECK_NE(1U, _inputs.size(), "Slice requires one input");
    const auto* input = _inputs[0];
    EXIT_ERROR_CHECK_EQ(nullptr, input, "Slice input missing");
    EXIT_ERROR_CHECK_NE(DataType::FP32, input->data.dtype, "Slice requires FP32");
    EXIT_ERROR_CHECK_NE(_sizes.size(), input->data.shape.ndim, "Slice rank mismatch");
    confinfer_slice_plan_t plan;
    EXIT_ERROR_CHECK_EQ(false, confinfer_plan_slice(input->data.shape.ndim,
        input->data.shape.dims, _offsets.data(), _sizes.data(), &plan), "Invalid slice bounds");
    uint32_t count = 1, input_count = 1;
    for (UINT d = 0; d < _sizes.size(); ++d) { count *= _sizes[d]; input_count *= input->data.shape.dims[d]; }
    EXIT_ERROR_CHECK_NE(input_count, input->data.shape.size, "Slice input size mismatch");
    auto out = std::make_unique<Value_t>(PARAM_INTERMEDIATE | PARAM_OWN_DATA);
    out->copyDescFrom(*input); out->data.flags = PARAM_INTERMEDIATE | PARAM_OWN_DATA;
    out->data.shape.size = count;
    for (UINT d = 0; d < _sizes.size(); ++d) out->data.shape.dims[d] = _sizes[d];
    out->data.ptr = new(std::nothrow) char[count * sizeof(float)];
    EXIT_ERROR_CHECK_EQ(nullptr, out->data.ptr, "Slice allocation failed");
    out->producer = this; out->output_index = 0; out->kind = OutputKind::Default;
    _outputs.clear(); _outputs.push_back(std::move(out));
}
Slice::Slice(const std::vector<UINT>& offsets, const std::vector<UINT>& sizes):
    OpSignature(LayerType::SLICE), _offsets(offsets), _sizes(sizes) {
    EXIT_ERROR_CHECK_EQ(true, sizes.empty() || sizes.size() > PARAM_MAX_DIMS ||
        sizes.size() != offsets.size(), "Slice rank out of range");
}
Layer& Slice::operator()(Value_t& value) {
    Layer* layer = new(std::nothrow) Slice_L(_offsets, _sizes, this);
    EXIT_ERROR_CHECK_EQ(nullptr, layer, "Slice layer allocation failed");
    dealParams(layer); _layers.push_back(layer); return layer->link(value);
}

} // namespace core
} // namespace Kernel
