#ifndef CONFINFER_CORE_CAUSAL_MASK_H
#define CONFINFER_CORE_CAUSAL_MASK_H
#include <core/Layer.h>
namespace Kernel { namespace core {
class CausalMask;
class CausalMask_L : public Layer {
    friend class CausalMask;
    explicit CausalMask_L(OpSignature *op) : Layer(LayerType::CAUSAL_MASK, op) {}
    void makeParams(Params*) override {}
    void makeOutputs() override;
    UINT calcWorkspaceSize() override { return 0; }
};
class CausalMask : public OpSignature {
public:
    CausalMask() : OpSignature(LayerType::CAUSAL_MASK) {}
    Layer& operator()(Value_t& scores, Value_t& positions, Value_t& valid_length);
};
}}
#endif
