#include <confinfer_causal_mask.h>
#include <confinfer_csr.h>
#include "cpu_ops.h"
#include <confinfer_embedding.h>
#include <confinfer_rope.h>
#include "math/math_utils_cpu.h"
#include <activation.h>
#include <arithmetic.h>
#include <linear.h>
#include <reshape.h>
#include <cstring>
#include <cmath>

namespace Kernel {
namespace backend {
namespace cpu {

namespace {
struct ConcatPlanEntry {
    UINT copy_size;
    UINT local_offset;
};

struct ConcatPlan {
    UINT axis;
    UINT outer;
    UINT inner;
    UINT total_axis;
    std::vector<ConcatPlanEntry> entries;
};

struct SoftmaxPlan {
    UINT axis;
};

struct MatMulPlan {
    UINT M;
    UINT N;
    UINT K;
    UINT batch;
    UINT a_stride;
    UINT b_stride;
    UINT c_stride;
};

struct LinearPlan {
    const FLOAT* weight;
    const FLOAT* bias;
    UINT in_features;
    UINT out_features;
    UINT outer;
    BOOL bias_enabled;
};

template <typename LayerT>
LayerT* checked_layer(core::Layer* layer, const char* name) {
    EXIT_ERROR_CHECK_EQ(nullptr, layer, "Layer is nullptr");
    auto* typed = dynamic_cast<LayerT*>(layer);
    EXIT_ERROR_CHECK_EQ(nullptr, typed, "%s layer type mismatch", name);
    layer->setImpl(typed);
    return typed;
}

UINT normalize_axis(INT axis, UINT ndim, const char* name) {
    if (axis < 0) {
        axis += static_cast<INT>(ndim);
    }
    EXIT_ERROR_CHECK_EQ(false, axis >= 0 && axis < static_cast<INT>(ndim), "%s dim out of range", name);
    return static_cast<UINT>(axis);
}

void delete_concat_plan(void* ptr) {
    delete static_cast<ConcatPlan*>(ptr);
}

void delete_softmax_plan(void* ptr) {
    delete static_cast<SoftmaxPlan*>(ptr);
}

void delete_matmul_plan(void* ptr) {
    delete static_cast<MatMulPlan*>(ptr);
}

void delete_linear_plan(void* ptr) {
    delete static_cast<LinearPlan*>(ptr);
}

ConcatPlan* build_concat_plan(core::Concat_L* concat) {
    core::Value_t& output = concat->output();
    const UINT axis = normalize_axis(concat->dim(), output.data.shape.ndim, "Concat");

    auto* plan = new(std::nothrow) ConcatPlan();
    EXIT_ERROR_CHECK_EQ(nullptr, plan, "Concat plan allocation failed");
    plan->axis = axis;
    plan->outer = 1;
    plan->inner = 1;
    plan->total_axis = output.data.shape.dims[axis];

    for (UINT i = 0; i < axis; ++i) {
        plan->outer *= output.data.shape.dims[i];
    }
    for (UINT i = axis + 1; i < output.data.shape.ndim; ++i) {
        plan->inner *= output.data.shape.dims[i];
    }

    plan->entries.reserve(concat->inputNum());
    UINT local_offset = 0;
    for (UINT i = 0; i < concat->inputNum(); ++i) {
        core::Value_t& value = concat->input(i);
        const UINT axis_size = value.data.shape.dims[axis];
        const UINT copy_size = axis_size * plan->inner;
        plan->entries.push_back(ConcatPlanEntry{copy_size, local_offset});
        local_offset += copy_size;
    }
    EXIT_ERROR_CHECK_NE(plan->total_axis * plan->inner, local_offset,
        "Concat plan total axis mismatch");
    return plan;
}
}

void prepare_relu(core::Layer *layer) {
    auto* relu = checked_layer<core::UnaryOp_L>(layer, "ReLU");
    EXIT_ERROR_CHECK_EQ(nullptr, relu->output().data.ptr, "ReLU output ptr is nullptr");
}

void execute_relu(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* relu = layer->impl<core::UnaryOp_L>();
    core::Value_t& input = relu->input(0);
    core::Value_t& output = relu->output();
    EXIT_ERROR_CHECK_EQ(nullptr, input.data.ptr, "ReLU input ptr is nullptr");
    math::relu_fp32(static_cast<const FLOAT*>(input.data.ptr),
                    static_cast<FLOAT*>(output.data.ptr),
                    input.data.shape.size);
}

void prepare_sigmoid(core::Layer *layer) {
    auto* sigmoid = checked_layer<core::UnaryOp_L>(layer, "Sigmoid");
    EXIT_ERROR_CHECK_EQ(nullptr, sigmoid->output().data.ptr, "Sigmoid output ptr is nullptr");
}

void execute_sigmoid(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* sigmoid = layer->impl<core::UnaryOp_L>();
    core::Value_t& input = sigmoid->input(0);
    core::Value_t& output = sigmoid->output();
    EXIT_ERROR_CHECK_EQ(nullptr, input.data.ptr, "Sigmoid input ptr is nullptr");
    math::sigmoid_fp32(static_cast<const FLOAT*>(input.data.ptr),
                       static_cast<FLOAT*>(output.data.ptr),
                       input.data.shape.size);
}

void prepare_gelu(core::Layer *layer) {
    auto* gelu = checked_layer<core::UnaryOp_L>(layer, "GELU");
    EXIT_ERROR_CHECK_EQ(nullptr, gelu->output().data.ptr, "GELU output ptr is nullptr");
}

void execute_gelu(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* gelu = layer->impl<core::UnaryOp_L>();
    core::Value_t& input = gelu->input(0);
    core::Value_t& output = gelu->output();
    EXIT_ERROR_CHECK_EQ(nullptr, input.data.ptr, "GELU input ptr is nullptr");
    const auto* src = static_cast<const FLOAT*>(input.data.ptr);
    auto* dst = static_cast<FLOAT*>(output.data.ptr);
    for (UINT i = 0; i < input.data.shape.size; ++i) {
        const double x = src[i];
        dst[i] = static_cast<FLOAT>(0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))));
    }
}

void prepare_tanh(core::Layer *layer) {
    auto* tanh = checked_layer<core::UnaryOp_L>(layer, "Tanh");
    EXIT_ERROR_CHECK_EQ(nullptr, tanh->output().data.ptr, "Tanh output ptr is nullptr");
}

void execute_tanh(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* tanh = layer->impl<core::UnaryOp_L>();
    core::Value_t& input = tanh->input(0);
    core::Value_t& output = tanh->output();
    EXIT_ERROR_CHECK_EQ(nullptr, input.data.ptr, "Tanh input ptr is nullptr");
    const auto* src = static_cast<const FLOAT*>(input.data.ptr);
    auto* dst = static_cast<FLOAT*>(output.data.ptr);
    for (UINT i = 0; i < input.data.shape.size; ++i) {
        const double x = src[i];
        dst[i] = static_cast<FLOAT>(std::tanh(x));
    }
}

void prepare_dropout(core::Layer *layer) {
    auto* dropout = checked_layer<core::UnaryOp_L>(layer, "Dropout");
    EXIT_ERROR_CHECK_EQ(nullptr, dropout->output().data.ptr, "Dropout output ptr is nullptr");
}

void execute_dropout(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* dropout = layer->impl<core::UnaryOp_L>();
    core::Value_t& input = dropout->input(0);
    core::Value_t& output = dropout->output();
    EXIT_ERROR_CHECK_EQ(nullptr, input.data.ptr, "Dropout input ptr is nullptr");
    std::memcpy(output.data.ptr, input.data.ptr,
                input.data.shape.size * input.data.getTypeSize());
}

void prepare_slice(core::Layer *layer) {
    EXIT_ERROR_CHECK_EQ(nullptr, layer->output().data.ptr, "Slice output missing");
}
void execute_slice(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    const auto* op = dynamic_cast<const core::Slice_L*>(layer);
    EXIT_ERROR_CHECK_EQ(nullptr, op, "Slice type mismatch");
    const auto& input = layer->input(0);
    auto& output = layer->output();
    const auto* src = static_cast<const char*>(input.data.ptr);
    auto* dst = static_cast<char*>(output.data.ptr);
    UINT stride[PARAM_MAX_DIMS] = {0};
    UINT step = 1;
    for (UINT d = input.data.shape.ndim; d-- > 0;) {
        stride[d] = step; step *= input.data.shape.dims[d];
    }
    for (UINT i = 0; i < output.data.shape.size; ++i) {
        UINT remaining = i, offset = 0;
        for (UINT d = output.data.shape.ndim; d-- > 0;) {
            offset += (remaining % output.data.shape.dims[d] + op->offsets()[d]) * stride[d];
            remaining /= output.data.shape.dims[d];
        }
        std::memcpy(dst + i * sizeof(float), src + offset * sizeof(float), sizeof(float));
    }
}

void prepare_transpose(core::Layer *layer) {
    EXIT_ERROR_CHECK_EQ(nullptr, layer->output().data.ptr, "Transpose output missing");
}
void execute_transpose(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    const auto* op = dynamic_cast<const core::Transpose_L*>(layer);
    EXIT_ERROR_CHECK_EQ(nullptr, op, "Transpose type mismatch");
    const auto& input = layer->input(0);
    auto& output = layer->output();
    const auto* src = static_cast<const char*>(input.data.ptr);
    auto* dst = static_cast<char*>(output.data.ptr);
    UINT stride[PARAM_MAX_DIMS] = {0};
    UINT step = 1;
    for (UINT d = input.data.shape.ndim; d-- > 0;) {
        stride[d] = step; step *= input.data.shape.dims[d];
    }
    for (UINT i = 0; i < output.data.shape.size; ++i) {
        UINT remaining = i, offset = 0;
        for (UINT d = output.data.shape.ndim; d-- > 0;) {
            offset += (remaining % output.data.shape.dims[d]) * stride[op->permutation()[d]];
            remaining /= output.data.shape.dims[d];
        }
        std::memcpy(dst + i * sizeof(float), src + offset * sizeof(float), sizeof(float));
    }
}

void prepare_flatten(core::Layer *layer) {
    auto* flatten = layer;
    EXIT_ERROR_CHECK_EQ(nullptr, flatten->output().data.ptr, "Flatten output ptr is nullptr");
}

void execute_flatten(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* flatten = layer;
    core::Value_t& input = flatten->input(0);
    core::Value_t& output = flatten->output();
    EXIT_ERROR_CHECK_EQ(nullptr, input.data.ptr, "Flatten input ptr is nullptr");
    std::memcpy(output.data.ptr, input.data.ptr,
                input.data.shape.size * input.data.getTypeSize());
}

void prepare_softmax(core::Layer *layer) {
    auto* softmax = checked_layer<core::Softmax_L>(layer, "Softmax");
    core::Value_t& input = softmax->input(0);
    core::Value_t& output = softmax->output();
    EXIT_ERROR_CHECK_EQ(nullptr, output.data.ptr, "Softmax output ptr is nullptr");
    auto* plan = new(std::nothrow) SoftmaxPlan();
    EXIT_ERROR_CHECK_EQ(nullptr, plan, "Softmax plan allocation failed");
    plan->axis = normalize_axis(softmax->dim(), input.data.shape.ndim, "Softmax");
    layer->setCache(plan, delete_softmax_plan);
}

void execute_softmax(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* softmax = layer->impl<core::Softmax_L>();
    auto* plan = layer->cache<SoftmaxPlan>();
    core::Value_t& input = softmax->input(0);
    core::Value_t& output = softmax->output();
    EXIT_ERROR_CHECK_EQ(nullptr, plan, "Softmax plan is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, input.data.ptr, "Softmax input ptr is nullptr");

    math::softmax_axis_fp32(static_cast<const FLOAT*>(input.data.ptr),
                            static_cast<FLOAT*>(output.data.ptr),
                            input.data.shape,
                            plan->axis);
}

void prepare_add(core::Layer *layer) {
    auto* add = checked_layer<core::Add_L>(layer, "Add");
    EXIT_ERROR_CHECK_EQ(nullptr, add->output().data.ptr, "Add output ptr is nullptr");
}

void execute_add(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* add = layer->impl<core::Add_L>();
    core::Value_t& lhs = add->input(0);
    core::Value_t& rhs = add->input(1);
    core::Value_t& output = add->output();
    EXIT_ERROR_CHECK_EQ(nullptr, lhs.data.ptr, "Add lhs ptr is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, rhs.data.ptr, "Add rhs ptr is nullptr");
    math::add_fp32(static_cast<const FLOAT*>(lhs.data.ptr),
                   static_cast<const FLOAT*>(rhs.data.ptr),
                   static_cast<FLOAT*>(output.data.ptr),
                   lhs.data.shape.size,
                   add->alpha());
}

void prepare_mul(core::Layer *layer) {
    auto* mul = checked_layer<core::Mul_L>(layer, "Mul");
    EXIT_ERROR_CHECK_EQ(nullptr, mul->output().data.ptr, "Mul output ptr is nullptr");
}

void execute_mul(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* mul = layer->impl<core::Mul_L>();
    core::Value_t& lhs = mul->input(0);
    core::Value_t& rhs = mul->input(1);
    core::Value_t& output = mul->output();
    const FLOAT* a = static_cast<const FLOAT*>(lhs.data.ptr);
    const FLOAT* b = static_cast<const FLOAT*>(rhs.data.ptr);
    FLOAT* dst = static_cast<FLOAT*>(output.data.ptr);
    EXIT_ERROR_CHECK_EQ(nullptr, a, "Mul lhs ptr is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, b, "Mul rhs ptr is nullptr");
    if (lhs.data.shape.size == rhs.data.shape.size) {
        for (UINT i = 0; i < lhs.data.shape.size; ++i) dst[i] = a[i] * b[i];
    } else {
        const FLOAT* vector = lhs.data.shape.size == 1U ? b : a;
        const FLOAT scalar = lhs.data.shape.size == 1U ? a[0] : b[0];
        for (UINT i = 0; i < output.data.shape.size; ++i) dst[i] = vector[i] * scalar;
    }
}

void prepare_biasadd(core::Layer *layer) {
    auto* biasadd = checked_layer<core::BiasAdd_L>(layer, "BiasAdd");
    core::Value_t& input = biasadd->input(0);
    core::Value_t& output = biasadd->output();
    const core::Data_t* bias = biasadd->param(core::ParamRole::BIAS);
    EXIT_ERROR_CHECK_EQ(nullptr, output.data.ptr, "BiasAdd output ptr is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, bias, "BiasAdd bias is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, bias->ptr, "BiasAdd bias ptr is nullptr");
    normalize_axis(biasadd->dim(), input.data.shape.ndim, "BiasAdd");
}

void execute_biasadd(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* biasadd = layer->impl<core::BiasAdd_L>();
    core::Value_t& input = biasadd->input(0);
    core::Value_t& output = biasadd->output();
    const core::Data_t* bias = biasadd->param(core::ParamRole::BIAS);
    const UINT axis = normalize_axis(biasadd->dim(), input.data.shape.ndim, "BiasAdd");
    EXIT_ERROR_CHECK_EQ(nullptr, input.data.ptr, "BiasAdd input ptr is nullptr");

    math::add_bias_axis_fp32(static_cast<const FLOAT*>(input.data.ptr),
                             static_cast<FLOAT*>(output.data.ptr),
                             static_cast<const FLOAT*>(bias->ptr),
                             input.data.shape,
                             axis);
}

void prepare_concat(core::Layer *layer) {
    auto* concat = checked_layer<core::Concat_L>(layer, "Concat");
    core::Value_t& output = concat->output();
    EXIT_ERROR_CHECK_EQ(nullptr, output.data.ptr, "Concat output ptr is nullptr");
    const UINT axis = normalize_axis(concat->dim(), output.data.shape.ndim, "Concat");
    for (UINT i = 0; i < concat->inputNum(); ++i) {
        core::Value_t& value = concat->input(i);
        EXIT_ERROR_CHECK_NE(output.data.shape.ndim, value.data.shape.ndim, "Concat input ndim mismatch");
        for (UINT d = 0; d < output.data.shape.ndim; ++d) {
            if (d == axis) {
                continue;
            }
            EXIT_ERROR_CHECK_NE(output.data.shape.dims[d], value.data.shape.dims[d],
                "Concat input shape mismatch");
        }
    }
    layer->setCache(build_concat_plan(concat), delete_concat_plan);
}

void execute_concat(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* concat = layer->impl<core::Concat_L>();
    auto* plan = layer->cache<ConcatPlan>();
    core::Value_t& output = concat->output();
    EXIT_ERROR_CHECK_EQ(nullptr, plan, "Concat plan is nullptr");
    FLOAT* out_ptr = static_cast<FLOAT*>(output.data.ptr);

    for (UINT o = 0; o < plan->outer; ++o) {
        const UINT dst_base = o * plan->total_axis * plan->inner;
        for (UINT i = 0; i < concat->inputNum(); ++i) {
            core::Value_t& value = concat->input(i);
            EXIT_ERROR_CHECK_EQ(nullptr, value.data.ptr, "Concat input ptr is nullptr");
            const FLOAT* in_ptr = static_cast<const FLOAT*>(value.data.ptr);
            const ConcatPlanEntry& entry = plan->entries[i];
            const UINT src_base = o * entry.copy_size;
            std::memcpy(out_ptr + dst_base + entry.local_offset,
                        in_ptr + src_base,
                        entry.copy_size * sizeof(FLOAT));
        }
    }
}

void prepare_matmul(core::Layer *layer) {
    auto* matmul = checked_layer<core::MatMul_L>(layer, "MatMul");
    core::Value_t& lhs = matmul->input(0);
    core::Value_t& rhs = matmul->input(1);
    core::Value_t& output = matmul->output();
    (void)lhs;
    (void)rhs;
    EXIT_ERROR_CHECK_EQ(nullptr, output.data.ptr, "MatMul output ptr is nullptr");
    auto* plan = new(std::nothrow) MatMulPlan();
    EXIT_ERROR_CHECK_EQ(nullptr, plan, "MatMul plan allocation failed");
    const core::DataShape_t& a = lhs.data.shape;
    const core::DataShape_t& b = rhs.data.shape;
    plan->M = a.dims[a.ndim - 2];
    plan->K = a.dims[a.ndim - 1];
    plan->N = b.dims[b.ndim - 1];
    plan->batch = 1;
    for (UINT i = 0; i + 2 < a.ndim; ++i) {
        plan->batch *= a.dims[i];
    }
    plan->a_stride = plan->M * plan->K;
    plan->b_stride = plan->K * plan->N;
    plan->c_stride = plan->M * plan->N;
    layer->setCache(plan, delete_matmul_plan);
}

void execute_matmul(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* matmul = layer->impl<core::MatMul_L>();
    auto* plan = layer->cache<MatMulPlan>();
    core::Value_t& lhs = matmul->input(0);
    core::Value_t& rhs = matmul->input(1);
    core::Value_t& output = matmul->output();
    EXIT_ERROR_CHECK_EQ(nullptr, plan, "MatMul plan is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, lhs.data.ptr, "MatMul lhs ptr is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, rhs.data.ptr, "MatMul rhs ptr is nullptr");
    const FLOAT* lhs_ptr = static_cast<const FLOAT*>(lhs.data.ptr);
    const FLOAT* rhs_ptr = static_cast<const FLOAT*>(rhs.data.ptr);
    FLOAT* c_ptr = static_cast<FLOAT*>(output.data.ptr);

    for (UINT i = 0; i < plan->batch; ++i) {
        math::gemm_nn(lhs_ptr + i * plan->a_stride,
                      rhs_ptr + i * plan->b_stride,
                      c_ptr + i * plan->c_stride,
                      plan->M, plan->N, plan->K);
    }
}

void prepare_linear(core::Layer *layer) {
    auto* linear = checked_layer<core::Linear_L>(layer, "Linear");
    core::Value_t& input = linear->input(0);
    core::Value_t& output = linear->output();
    const core::Data_t* weight = linear->param(core::ParamRole::WEIGHT);
    EXIT_ERROR_CHECK_EQ(nullptr, output.data.ptr, "Linear output ptr is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, weight, "Linear weight is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, weight->ptr, "Linear weight ptr is nullptr");
    if (linear->biasEnabled()) {
        const core::Data_t* bias = linear->param(core::ParamRole::BIAS);
        EXIT_ERROR_CHECK_EQ(nullptr, bias, "Linear bias is nullptr");
        EXIT_ERROR_CHECK_EQ(nullptr, bias->ptr, "Linear bias ptr is nullptr");
    }
    auto* plan = new(std::nothrow) LinearPlan();
    EXIT_ERROR_CHECK_EQ(nullptr, plan, "Linear plan allocation failed");
    plan->weight = static_cast<const FLOAT*>(weight->ptr);
    const core::Data_t* bias = linear->param(core::ParamRole::BIAS);
    plan->bias = bias ? static_cast<const FLOAT*>(bias->ptr) : nullptr;
    plan->in_features = linear->inFeatures();
    plan->out_features = linear->outFeatures();
    plan->outer = input.data.shape.size / plan->in_features;
    plan->bias_enabled = linear->biasEnabled();
    layer->setCache(plan, delete_linear_plan);
}

void execute_linear(core::Layer *layer, core::ExecContext_t *ctx) {
    (void)ctx;
    auto* linear = layer->impl<core::Linear_L>();
    auto* plan = layer->cache<LinearPlan>();
    core::Value_t& input = linear->input(0);
    core::Value_t& output = linear->output();
    EXIT_ERROR_CHECK_EQ(nullptr, plan, "Linear plan is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, input.data.ptr, "Linear input ptr is nullptr");

    math::gemm_nt(static_cast<const FLOAT*>(input.data.ptr),
                  plan->weight,
                  static_cast<FLOAT*>(output.data.ptr),
                  plan->outer,
                  plan->out_features,
                  plan->in_features);
    if (plan->bias_enabled) {
        FLOAT* out_ptr = static_cast<FLOAT*>(output.data.ptr);
        for (UINT row = 0; row < plan->outer; ++row) {
            for (UINT col = 0; col < plan->out_features; ++col) {
                out_ptr[row * plan->out_features + col] += plan->bias[col];
            }
        }
    }
}

void prepare_concat_param(core::Layer* layer) {
    checked_layer<core::ConcatParam_L>(layer, "ConcatParam")->copyPlan();
}
void execute_concat_param(core::Layer* layer, core::ExecContext_t*) {
    auto* op = layer->impl<core::ConcatParam_L>();
    const auto plan = op->copyPlan();
    confinfer_copy_concat_param(&plan, op->parameterFirst(),
        static_cast<const float*>(op->input(0).data.ptr),
        static_cast<const float*>(op->param(core::ParamRole::WEIGHT)->ptr),
        static_cast<float*>(op->output().data.ptr), 0, plan.tasks);
}

} // namespace cpu
} // namespace backend
} // namespace Kernel

namespace Kernel { namespace backend { namespace cpu {
void execute_causal_mask(core::Layer* layer, core::ExecContext_t*) {
    const auto& x=layer->input(0).data;
    EXIT_ERROR_CHECK_EQ(false,confinfer_causal_mask_reference(static_cast<const float*>(x.ptr),
        static_cast<const int32_t*>(layer->input(1).data.ptr),*static_cast<const int32_t*>(layer->input(2).data.ptr),
        static_cast<float*>(layer->output().data.ptr),x.shape.dims[1],x.shape.dims[2],0,x.shape.dims[0]*x.shape.dims[1]),
        "CausalMask invalid position or length");
}
void execute_rotary(core::Layer* layer, core::ExecContext_t*) {
    const auto& x = layer->input(0).data; const auto& c = layer->input(1).data;
    confinfer_rope_reference(static_cast<const float*>(x.ptr), static_cast<const float*>(c.ptr),
        static_cast<float*>(layer->output().data.ptr), x.shape.dims[1], x.shape.dims[2],
        c.shape.dims[1], 0, x.shape.dims[0]*x.shape.dims[1]);
}
void execute_embedding(core::Layer* layer,core::ExecContext_t*) {
    const auto& x=layer->input(0).data;const auto* w=layer->param(core::ParamRole::WEIGHT);
    auto& y=layer->output().data;
    EXIT_ERROR_CHECK_EQ(false,confinfer_embedding_copy(static_cast<const int32_t*>(x.ptr),
        static_cast<const float*>(w->ptr),static_cast<float*>(y.ptr),w->shape.dims[0],w->shape.dims[1],0,x.shape.size),
        "Embedding index outside table");
}
}}}

namespace Kernel { namespace backend { namespace cpu {
void execute_csr(core::Layer* layer,core::ExecContext_t*) {
    const auto& x=layer->input(0).data;auto& y=layer->output().data;
    auto* rp=static_cast<const int32_t*>(layer->param(core::ParamRole::CSR_ROWPTR)->ptr);
    auto* col=static_cast<const int32_t*>(layer->param(core::ParamRole::CSR_COLUMNS)->ptr);
    const auto* weights=layer->param(core::ParamRole::CSR_WEIGHTS);
    EXIT_ERROR_CHECK_EQ(false,confinfer_csr_indices(rp,col,y.shape.dims[0],x.shape.dims[0],weights->shape.size,x.shape.dims[1]),"CSR indices invalid");
    confinfer_csr_reference(rp,col,static_cast<const float*>(weights->ptr),static_cast<const float*>(x.ptr),
        static_cast<float*>(y.ptr),x.shape.dims[1],0,y.shape.dims[0]);
}
}}}
