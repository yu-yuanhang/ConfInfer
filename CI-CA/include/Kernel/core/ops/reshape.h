#ifndef __RESHAPE_H_CA__
#define __RESHAPE_H_CA__

#include <All.h>
#include <core/Layer.h>
#include <core/Param.h>

namespace Kernel {
namespace core {

class Flatten;

class Flatten_L:
virtual public Layer
{
friend class Flatten;
protected:
    Flatten_L() = delete;
    ~Flatten_L();
    Flatten_L(INT startDim,
              INT endDim,
              OpSignature *opSignature);

protected:
    void makeParams(Params *params) override;
    void makeOutputs() override;
    UINT calcWorkspaceSize() override;

public:
    INT startDim() const { return _startDim; }
    INT endDim() const { return _endDim; }

private:
    INT _startDim;
    INT _endDim;
};

class Flatten:
virtual public OpSignature {
public:
    Flatten() = delete;
    ~Flatten();
    explicit Flatten(INT start_dim = 1,
                     INT end_dim = -1);

    Layer &operator()() = delete;
    Layer &operator()(Value_t &value);

private:
    INT _startDim;
    INT _endDim;
};

class Reshape;

class Reshape_L : virtual public Layer {
    friend class Reshape;
protected:
    Reshape_L(const std::vector<UINT>& shape, OpSignature* signature);
    void makeParams(Params* params) override;
    void makeOutputs() override;
    UINT calcWorkspaceSize() override { return 0; }
private:
    std::vector<UINT> _shape;
};

class Reshape : virtual public OpSignature {
public:
    explicit Reshape(const std::vector<UINT>& shape);
    Layer& operator()(Value_t& value);
private:
    std::vector<UINT> _shape;
};

class Transpose;
class Transpose_L : virtual public Layer {
    friend class Transpose;
protected:
    Transpose_L(const std::vector<UINT>& perm, OpSignature* signature);
    void makeParams(Params*) override {}
    void makeOutputs() override;
    UINT calcWorkspaceSize() override { return 0; }
public:
    const std::vector<UINT>& permutation() const { return _perm; }
private:
    std::vector<UINT> _perm;
};
class Transpose : virtual public OpSignature {
public:
    explicit Transpose(const std::vector<UINT>& perm);
    Layer& operator()(Value_t& value);
private:
    std::vector<UINT> _perm;
};

class Slice;
class Slice_L : virtual public Layer {
    friend class Slice;
protected:
    Slice_L(const std::vector<UINT>& offsets, const std::vector<UINT>& sizes, OpSignature* signature);
    void makeParams(Params*) override {}
    void makeOutputs() override;
    UINT calcWorkspaceSize() override { return 0; }
public:
    const std::vector<UINT>& offsets() const { return _offsets; }
    const std::vector<UINT>& sizes() const { return _sizes; }
private:
    std::vector<UINT> _offsets, _sizes;
};
class Slice : virtual public OpSignature {
public:
    Slice(const std::vector<UINT>& offsets, const std::vector<UINT>& sizes);
    Layer& operator()(Value_t& value);
private:
    std::vector<UINT> _offsets, _sizes;
};

} // namespace core
} // namespace Kernel

#endif
