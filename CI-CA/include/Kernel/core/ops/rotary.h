#ifndef CONFINFER_CORE_ROTARY_H
#define CONFINFER_CORE_ROTARY_H
#include <core/Layer.h>
namespace Kernel { namespace core {
class Rotary;
class Rotary_L : public Layer {
    friend class Rotary;
    explicit Rotary_L(OpSignature *op) : Layer(LayerType::ROTARY, op) {}
    void makeParams(Params*) override {}
    void makeOutputs() override;
    UINT calcWorkspaceSize() override { return 0; }
};
class Rotary : public OpSignature {
public:
    Rotary() : OpSignature(LayerType::ROTARY) {}
    Layer& operator()(Value_t& input, Value_t& coefficients);
};
}}
#endif
