#ifndef CONFINFER_CORE_CSR_H
#define CONFINFER_CORE_CSR_H
#include <core/Layer.h>
namespace Kernel { namespace core {
class CsrAggregate;
class CsrAggregate_L:public Layer {
    friend class CsrAggregate;
    CsrAggregate_L(UINT rows,UINT edges,OpSignature* op);
    void makeParams(Params*) override;
    void makeOutputs() override;
    UINT calcWorkspaceSize() override {return 0;}
    UINT _rows,_edges;
};
class CsrAggregate:public OpSignature {
public:
    CsrAggregate(UINT rows,UINT edges);
    Layer& operator()(Value_t& input);
private:
    UINT _rows,_edges;
};
}}
#endif
