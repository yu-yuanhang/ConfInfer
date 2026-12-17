#ifndef CONFINFER_CORE_SEQUENCE_H
#define CONFINFER_CORE_SEQUENCE_H
#include <core/Layer.h>
namespace Kernel { namespace core {
class SequenceOp;
class Sequence_L : public Layer {
    friend class SequenceOp;
    Sequence_L(LayerType kind,UINT capacity,UINT heads,UINT width,OpSignature* op):Layer(kind,op),_capacity(capacity),_heads(heads),_width(width){}
    void makeParams(Params*) override;
    void makeOutputs() override;
    UINT calcWorkspaceSize() override {return 0;}
    UINT _capacity,_heads,_width;
public:
    UINT capacity() const {return _capacity;}
};
class SequenceOp : public OpSignature {
public:
    SequenceOp(LayerType kind,UINT capacity=0,UINT heads=0,UINT width=0);
    Layer& operator()(Value_t& a);
    Layer& operator()(Value_t& a,Value_t& b);
    Layer& operator()(Value_t& a,Value_t& b,Value_t& c);
private:
    Sequence_L* create();
    UINT _capacity,_heads,_width;
public:
    UINT capacity() const {return _capacity;}
};
class SequenceStart : public SequenceOp {public: explicit SequenceStart(UINT capacity):SequenceOp(LayerType::SEQUENCE_START,capacity){}};
class CacheRows : public SequenceOp {public: CacheRows(UINT capacity,UINT heads,UINT width):SequenceOp(LayerType::CACHE_ROWS,capacity,heads,width){}};
class ArgMax : public SequenceOp {public: ArgMax():SequenceOp(LayerType::ARGMAX){}};
class SequenceCommit : public SequenceOp {public: explicit SequenceCommit(UINT capacity):SequenceOp(LayerType::SEQUENCE_COMMIT,capacity){}};
}}
#endif
