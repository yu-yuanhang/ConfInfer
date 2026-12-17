#ifndef __LAYER_H_CA__
#define __LAYER_H_CA__

#include <core/Param.h>
#include <memory>
#include <generic/templateList.h>
#include <generic/utils.h>

namespace Kernel {
namespace backend { class Backend; } // namespace end of backend

namespace core {
using Kernel::backend::Backend;
class Executor;
class network;
class Graph;
class OpSignature;
class Layer;
struct ExecContext_s;
typedef struct ExecContext_s ExecContext_t;

enum LayerFlags : uint32_t {
    LF_NONE             = 0,
    LF_PREFER_CPU       = 1 << 1,
    // 用不用的上这里都先保留了
    LF_PREFER_GPU       = 1 << 2,
    LF_PREFER_NPU       = 1 << 3,
    
    // 安全域相关
    LF_REQUIRE_TEE      = 1 << 4,   // 必须在 TEE 中执行

    // ......
};
#define LF_DEFAULT (LF_NONE | LF_PREFER_CPU)

enum class ExecutionDomain : uint8_t {
    ED_DEFAULT = 0,
    ED_CPU_REE,
    ED_CPU_TEE,
};

bool is_exec_domain_registered(ExecutionDomain domain);

enum class ParamRole : uint8_t {
    WEIGHT,
    BIAS,
    RUNNING_MEAN,
    RUNNING_VAR,
    CSR_ROWPTR,
    CSR_COLUMNS,
    CSR_WEIGHTS,
    STATE,
    UNKNOWN = 255
};

enum PADDING_MODE : uint32_t {
    ZEROS_PADDING = 200,
    // ......
};

// ADD / MUL / CONCAT 是 "结构级合并" 的最小完备集合
enum class LayerType : UINT {
    GRAPH_INPUT,
    GRAPH_OUTPUT,
    CONV2D,
    MAXPOOL2D,
    AVGPOOL2D,
    ADAPTIVEAVGPOOL2D,
    ADAPTIVEMAXPOOL2D,
    BATCHNORM2D,
    LAYERNORM,
    GROUPNORM,
    RELU,
    SIGMOID,
    DROPOUT,
    FLATTEN,
    BIASADD,
    MATMUL,
    LINEAR,
    SOFTMAX,
    // ...

    // 合并算子 
    ADD,
    MUL,
    CONCAT,
    GELU,
    RESHAPE,
    TRANSPOSE,
    SLICE,
    CONCAT_PARAM,
    TANH,
    EMBEDDING,
    CSR_AGGREGATE,
    ROTARY,
    CAUSAL_MASK,
    SEQUENCE_START,
    CACHE_ROWS,
    ARGMAX,
    SEQUENCE_COMMIT,
};

// Params_t 生命周期归属问题 Layer 或是 OpSignature
class Params {
friend class OpSignature;
friend class Layer;
private:
    struct Parameter {
        explicit Parameter(Data_t *value): id(detail::next_param_id()), data(value) {}
        UINT id;
        std::unique_ptr<Data_t> data;
    };
    using Binding = std::shared_ptr<Parameter>;
    Params(): id(detail::next_params_id()), refcnt(1), params(), order() {}
    ~Params() = default;
    Data_t* get(ParamRole role) const {
        auto it = params.find(role);
        return it == params.end() ? nullptr : it->second->data.get();
    }
    UINT paramId(ParamRole role) const {
        auto it = params.find(role);
        return it == params.end() ? INVALID_VALUE_U : it->second->id;
    }
    bool has(ParamRole role) const {
        return params.find(role) != params.end();
    }

    void retain() {
        // memory_order_relaxed 用于确保原子操作
        refcnt.fetch_add(1, std::memory_order_relaxed);
    }
    void release() {
        // 可能触发对象销毁 需要保证线程安全
        // fetch_sub 返回修改前的值
        if (refcnt.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete this;
        }
    }

public:
    void insert(ParamRole role, Data_t *data) {
        auto it = params.find(role);
        if (it != params.end()) {
            if (it->second->data.get() != data) it->second->data.reset(data);
        } else {
            params.emplace(role, std::make_shared<Parameter>(data));
            order.push_back(role);
        }
    }

private:
    UINT id;
    std::atomic<uint32_t> refcnt;

    std::unordered_map<ParamRole, Binding> params;
    // 参数顺序 (执行 / 序列化用) 保留字段作用
    std::vector<ParamRole> order;
};

class Layer {
// Graph 视角下只有 Layer 
friend class Backend;
friend class Executor;
friend class Graph;
friend class OpSignature;
friend class Node<Layer>;
public:
    using ExecFn = void (*)(Layer*, ExecContext_t*);
    using CacheDeleter = void (*)(void*);

protected:
    // layer 作为计算图节点 其释放并不由自己管理
    virtual ~Layer();
    Layer() = delete;
    Layer(LayerType type, OpSignature *opSignature);
    Layer(const Layer &rhs);
    inline uint32_t flags() { return _lf; }

    virtual void makeOutputs() = 0;
    virtual UINT calcWorkspaceSize() = 0;
    virtual void makeParams(Params *params) = 0;
private:
    void linkInit();    // link 过程调用派生类相关虚函数接口
    // bind_inputs 用于构建计算图结构 
    // 初始化 Layer 之间 / Layer 与 Value 之间的链接关系
    void bind_inputs(Value_t &value);
    inline void setParams(Params *params) { _params = params; }
public:
    inline LayerType type() const { return _type; }
    inline UINT id() const { return _id; }
    inline uint32_t lf() const { return _lf; }
    inline UINT workspaceSize() const { return _workspaceSize; }
    inline const Params *params() const { return _params; }
    inline const Data_t *param(ParamRole role) const {
        return _params ? _params->get(role) : nullptr;
    }
    inline UINT paramId(ParamRole role) const {
        return _params ? _params->paramId(role) : INVALID_VALUE_U;
    }
    inline const OpSignature *opSignature() const { return _opSignature; }
    // 这里需要取消拷贝构造带来的问题 
    // 理论上开发者的语义上下文中不该直接获取计算图中的具体节点
    // 所以这里拷贝构造直接 protect/private
    Layer &link() = delete;
    // 这里和可变模板函数并不冲突 单个参数会优先调用这里
    Layer &link(Value_t &value);     // 绑定某个输出
    // 这里对于多输入的情况 输入之间的顺序函数中并不检查
    template<typename... Args>
    Layer &link(Value_t &first, Args &... rest) {
        static_assert(
            (std::is_same_v<Value_t, std::remove_reference_t<Args>> && ...),
            "Layer::operator() only accepts Value_t& arguments"
        );

        // ...... inputs 数量正确性检查

        // 是否存在重复绑定的情况 
        // 判定是否存在重复绑定（同一原始数据）
        EXIT_ERROR_CHECK_EQ(true,
                            has_duplicate_address(&first, &rest...),  
                            "Duplicate Value binding detected")

        // Lambda 返回统一的 匿名函数对象
        auto bind_all = [this](Value_t& v) { bind_inputs(v); };
        bind_all(first);
        // 折叠表达式 一元右折叠 (unary right fold)
        (bind_all(rest), ...);
        
        linkInit();
        return *this;
    }
    // 取输出 (单个输出/全部同类输出)
    Value_t &input(uint32_t idx);
    inline UINT inputNum() const { return static_cast<UINT>(_inputs.size()); }
    inline UINT outputNum() const { return static_cast<UINT>(_outputs.size()); }
    Value_t &output(OutputKind kind, uint32_t slot);
    Value_t &output(OutputKind kind);
    Value_t &output(uint32_t idx);
    Value_t &output();

    std::vector<Value_t *> outputs(OutputKind kind);
    ExecutionDomain execDomain() const;
    Layer &setExecDomain(ExecutionDomain domain);
    Layer &requireTEE(bool enable = true);
    Layer &useLocal(bool enable = true);
    inline BOOL isInTEE() const { return static_cast<BOOL>(_lf & LF_REQUIRE_TEE); }
    Backend* backend() const { return _backend; }
    ExecFn exec() const { return _exec; }
    template <typename T>
    T* impl() const { return static_cast<T*>(_impl); }
    template <typename T>
    T* cache() const { return static_cast<T*>(_cache); }
    void setBackend(Backend* backend) { _backend = backend; }
    void setExec(ExecFn exec) { _exec = exec; }
    void setImpl(void* impl) { _impl = impl; }
    void setCache(void* cache, CacheDeleter deleter) {
        if (nullptr != _cache_deleter && nullptr != _cache) {
            _cache_deleter(_cache);
        }
        _cache = cache;
        _cache_deleter = deleter;
    }
    void execute(ExecContext_t* ctx) const {
        EXIT_ERROR_CHECK_EQ(nullptr, _exec, "Layer execute fn is nullptr");
        _exec(const_cast<Layer*>(this), ctx);
    }

protected:
    // 从设计原则上 Layer ID 应该是 Graph 内唯一
    // 但是这样本质上并不利于 TEE 中的 Layer 对应
    // 我们的最终目标至少需要确保 CA TA 之间的 Layer 有明确的一一对应关系
    // 这里 ID 的分配必须全局唯一
    UINT _id;
    LayerType _type;
    // 其他运行时属性 LayerFlags 
    // 逻辑上应该和 OpSignature 完全对应
    uint32_t _lf;

    // _inputsL / _outputsL 主要用于辅助构建执行顺序
    // _inputs / _outputs 用于表示计算图的逻辑结构 (Value 为边 Layer 节点)
    UINT _inputsLNum;
    UINT _outputsLNum;
    // false 表示不拥有数据所有权
    List<Layer, false> _inputsL;
    List<Layer, false> _outputsL;
    // 输入输出 (Value 级)
    // 注意: 在多输入输出的情况下 输入输出 value 之间的顺序是需要有约定的
    // 输入顺序 : 在 Layer 创建后 由调用者通过参数顺序控制
    // 输出顺序 : 控制逻辑交给对应的派生类实现
    // 注意 : 这里用 vector (而不是 unordered_set) 是为了保存输入输出之间的顺序逻辑
    std::vector<Value_t*> _inputs;    // 来自前序 Layer 的输出
    // 这里容器中不能直接存储对象 会导致 项目中的相关 Value_t* 悬空
    // unique_ptr 智能指针从原理上依然支持移动语义
    // 但是从 项目逻辑简单 计算图结构完整 的角度出发 这里并不建议任何情况下转移 Value 所有权
    std::vector<std::unique_ptr<Value_t>>  _outputs;   // 本 Layer 产生的所有输出

    // ====================================================
    UINT _workspaceSize;    // workspace Layers 共用 (单位 / B)
    Params *_params;
    // ====================================================
    Backend* _backend;
    ExecFn _exec;
    void* _impl;
    void* _cache;
    CacheDeleter _cache_deleter;

    OpSignature *_opSignature; // 便于追溯
    // 这里要考虑是否让 Layer 持有 Graph
    // ......
    static std::atomic<UINT> _counter;
};

// 用于实现算子计算描述语义 与 计算图节点 之间解耦
// 防止语义上多个相同的算子复用 破坏 有向无环图结构
// Layer 作为计算图构成的节点
// 一个 OpSignature 可以对应结算图上的多个 Layer
class OpSignature {
public:
    OpSignature() = delete;
    OpSignature(LayerType type);
    virtual ~OpSignature();
    inline uint32_t flags() { return _lf; }
    ExecutionDomain execDomain() const;
    // 这里的 setBackend 仅仅是设置 OpSignature 
    // 在图构建阶段 由该 OpSignature 创建出来的节点默认都是 对应的配置
    // 或者说 OpSignature 只负责“新节点默认后端 + 参数共享策略”
    // 区别于 Layer::setExecDomain 直接设置计算图上具体节点的执行域
    // 一旦该 OpSignature 已经创建出任何 Layer，就禁止再修改默认后端，
    // 避免模板默认值与图上已有节点的后端语义分裂。
    OpSignature &setExecDomain(ExecutionDomain domain);
    OpSignature &requireTEE(bool enable = true);
    OpSignature &useLocal(bool enable = true);
    // Bind before creating the first node; later nodes inherit the same binding.
    bool shareParameter(ParamRole role, const Layer &source);
protected:
    void dealParams(Layer *l);
protected:
    LayerType _type;
    // 其他运行时属性 LayerFlags
    uint32_t _lf;

    // layer 的释放目前最好的方式就是交给 OpSignature
    // Graph 的构建是在 Layer 构建之后 因此存在内存泄漏风险
    std::vector<Layer *> _layers;
    // 保存参数指针以获得理论上的最大化灵活性
    BOOL _ownParams;
    Params *_params;
private:
    std::unordered_map<ParamRole, Params::Binding> _parameterBindings;
};


} // namespace end of core
} // namespace end of Kernel 

#endif
