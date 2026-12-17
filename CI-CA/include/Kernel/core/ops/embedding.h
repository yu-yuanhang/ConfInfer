#ifndef CONFINFER_EMBEDDING_H
#define CONFINFER_EMBEDDING_H
#include <core/Layer.h>
namespace Kernel { namespace core {
class Embedding;
class Embedding_L : public Layer {
    friend class Embedding;
    Embedding_L(UINT rows, UINT width, OpSignature* op);
    void makeParams(Params*) override;
    void makeOutputs() override;
    UINT calcWorkspaceSize() override { return 0; }
    UINT _rows, _width;
};
class Embedding : public OpSignature {
public:
    Embedding(UINT rows, UINT width);
    Layer& operator()(Value_t& indices);
private:
    UINT _rows, _width;
};
}}
#endif
