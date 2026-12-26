#include <backend/backend.h>
#include <core/Network.h>
#include <Kernel/generic/perf.h>
#include <cstring>
#include <iostream>
#include <vector>
#if ENABLE_TEE_BRIDGE
#include <bridges/ExecBridge_TEE.h>
#endif

namespace Kernel {
namespace backend {

namespace {

#if ENABLE_TEE_BRIDGE
uint32_t total_value_bytes(const std::vector<Value_t *>& values)
{
    uint32_t total = 0;

    for (Value_t *value : values) {
        EXIT_ERROR_CHECK_EQ(nullptr, value, "Value_t is nullptr");
        EXIT_ERROR_CHECK_EQ(nullptr, value->data.ptr, "Value_t data.ptr is nullptr");
        const uint64_t bytes = static_cast<uint64_t>(value->data.shape.size) *
                               value->data.getTypeSize();
        EXIT_ERROR_CHECK_EQ(true, bytes > UINT32_MAX - total, "TEE IO size exceeds protocol limit");
        total += static_cast<uint32_t>(bytes);
    }
    return total;
}

void unpack_values(const std::vector<Value_t *>& values, const std::vector<uint8_t>& blob)
{
    const uint8_t *cursor = blob.data();
    size_t remain = blob.size();

    for (Value_t *value : values) {
        EXIT_ERROR_CHECK_EQ(nullptr, value, "Value_t is nullptr");
        EXIT_ERROR_CHECK_EQ(nullptr, value->data.ptr, "Value_t data.ptr is nullptr");
        const size_t byte_size = static_cast<size_t>(value->data.shape.size) * value->data.getTypeSize();
        EXIT_ERROR_CHECK_EQ(true, byte_size > remain, "TEE output blob size is too small");
        if (byte_size > 0) {
            std::memcpy(value->data.ptr, cursor, byte_size);
            cursor += byte_size;
            remain -= byte_size;
        }
    }

    EXIT_ERROR_CHECK_NE(0u, static_cast<UINT>(remain), "TEE output blob has trailing bytes");
}

Kernel::bridges::ExecIOBlob make_exec_blob(const ExecPartition& part,
                                           std::vector<uint8_t>& input_blob,
                                           std::vector<uint8_t>& output_blob)
{
    Kernel::bridges::ExecIOBlob io_blob{};
    const auto& inputs = part.inputs();
    io_blob.input_count = static_cast<uint32_t>(inputs.size());
    io_blob.input_bytes = total_value_bytes(inputs);
    if (io_blob.input_bytes && inputs.size() == 1) {
        io_blob.input_data = static_cast<const uint8_t *>(inputs.front()->data.ptr);
    } else if (io_blob.input_bytes) {
        input_blob.reserve(io_blob.input_bytes);
        for (const auto *value : inputs) {
            const auto *data = static_cast<const uint8_t *>(value->data.ptr);
            const size_t bytes = value->data.shape.size * value->data.getTypeSize();
            input_blob.insert(input_blob.end(), data, data + bytes);
        }
        io_blob.input_data = input_blob.data();
    }
    output_blob.resize(total_value_bytes(part.outputs()));
    io_blob.output_data = output_blob.empty() ? nullptr : output_blob.data();
    io_blob.output_bytes = static_cast<uint32_t>(output_blob.size());
    io_blob.output_count = static_cast<uint32_t>(part.outputs().size());
    return io_blob;
}
#endif

UINT count_tee_partitions(const std::vector<ExecPartition>& parts)
{
    UINT count = 0;

    for (const auto& part : parts) {
        if (part.domain() == ExecutionDomain::ED_CPU_TEE) {
            ++count;
        }
    }

    return count;
}

void validate_prepare_inputs(const ExecPartition& part, const ExecContext_t *ctx)
{
    EXIT_ERROR_CHECK_EQ(true, part.domain() != ExecutionDomain::ED_CPU_TEE,
                        "Backend_CPU_TEE can only prepare TEE partitions");
    EXIT_ERROR_CHECK_EQ(nullptr, ctx, "ExecContext is nullptr");
    EXIT_ERROR_CHECK_EQ(nullptr, ctx->parts, "ExecContext parts is nullptr");
    EXIT_ERROR_CHECK_EQ(CONFINFER_INVALID_MODEL_ID, ctx->modelId,
                        "ExecContext modelId is invalid");
}

} // namespace

Backend_CPU_TEE::Backend_CPU_TEE()
#if ENABLE_TEE_BRIDGE
    : _bridge(Kernel::bridges::createCompiledTEEBridge()),
#else
    : _bridge(nullptr),
#endif
      _imageBuilder(),
      _imagePlanProfile(Kernel::image::ModelImagePlanProfile::REFERENCE),
      _parallelWorkerCount(2U),
      _runtimeImage(),
      _runtimeLoaded(false),
      _loadedModelId(CONFINFER_INVALID_MODEL_ID) {}

Backend_CPU_TEE::~Backend_CPU_TEE()
{
    resetRuntime(nullptr, false);
#if ENABLE_TEE_BRIDGE
    if (_bridge) {
        _bridge->close();
    }
#endif
}

bool Backend_CPU_TEE::isBridgeOpened() const
{
#if ENABLE_TEE_BRIDGE
    return _bridge && _bridge->ready();
#else
    return false;
#endif
}

bool Backend_CPU_TEE::hasRuntime(confinfer_model_id_t model_id) const
{
    return _runtimeLoaded && _loadedModelId == model_id;
}

void Backend_CPU_TEE::setImagePlanProfile(Kernel::image::ModelImagePlanProfile profile)
{
    EXIT_ERROR_CHECK_EQ(true, _runtimeLoaded,
                        "Backend_CPU_TEE image plan must be selected before prepare");
    _imagePlanProfile = profile;
}

Kernel::image::ModelImagePlanProfile Backend_CPU_TEE::imagePlanProfile() const
{
    return _imagePlanProfile;
}

void Backend_CPU_TEE::setParallelWorkerCount(uint32_t worker_count)
{
    EXIT_ERROR_CHECK_EQ(true, _runtimeLoaded,
                        "parallel worker count must be selected before prepare");
    EXIT_ERROR_CHECK_EQ(true, worker_count == 0U ||
                                  worker_count > CONFINFER_PARALLEL_MAX_WORKERS,
                        "parallel worker count is outside protocol limits");
    _parallelWorkerCount = worker_count;
}

// Layer* layer 版本的 prepare / execute 仅仅用于占位 
void Backend_CPU_TEE::prepare(Layer* layer)
{
    EXIT_ERROR_CHECK_EQ(nullptr, layer, "Layer is nullptr");
    EXIT_ERROR("Backend_CPU_TEE only supports partition-granularity prepare");
}

void Backend_CPU_TEE::execute(Layer* layer, ExecContext_t* ctx)
{
    EXIT_ERROR_CHECK_EQ(nullptr, layer, "Layer is nullptr");
    (void)ctx;
    EXIT_ERROR("Backend_CPU_TEE only supports partition-granularity execute");
}

void Backend_CPU_TEE::prepare(const ExecPartition& part, ExecContext_t* ctx)
{
#if ENABLE_TEE_BRIDGE
    uint32_t err_origin = 0;

    validate_prepare_inputs(part, ctx);
    if (hasRuntime(ctx->modelId) && isBridgeOpened()) {
        return;
    }
    if (_runtimeLoaded && _loadedModelId != ctx->modelId) {
        resetRuntime(ctx, false);
    }
    EXIT_ERROR_CHECK_EQ(nullptr, _bridge, "Backend_CPU_TEE bridge is nullptr");
    if (!isBridgeOpened()) {
        EXIT_ERROR_CHECK_EQ(false, _bridge->open(&err_origin),
                            "Backend_CPU_TEE failed to open TEE bridge");
    }
    EXIT_ERROR_CHECK_EQ(0U, count_tee_partitions(*ctx->parts),
                        "ExecContext parts contains no TEE partitions");
    EXIT_ERROR_CHECK_EQ(false, loadRuntime(ctx->modelId, *ctx->parts),
                        "Backend_CPU_TEE loadRuntime failed");
#else
    (void)part;
    (void)ctx;
    EXIT_ERROR("Backend_CPU_TEE prepare is unavailable because ENABLE_TEE_BRIDGE=0");
#endif
}

void Backend_CPU_TEE::execute(const ExecPartition& part, ExecContext_t* ctx)
{
    EXIT_ERROR_CHECK_EQ(true, part.domain() != ExecutionDomain::ED_CPU_TEE,
                        "Backend_CPU_TEE can only execute TEE partitions");
#if ENABLE_TEE_BRIDGE
    std::vector<uint8_t> input_blob;
    std::vector<uint8_t> output_blob;

    if (!isBridgeOpened() || !hasRuntime(ctx ? ctx->modelId : CONFINFER_INVALID_MODEL_ID)) {
        prepare(part, ctx);
    }
    EXIT_ERROR_CHECK_EQ(nullptr, _bridge, "Backend_CPU_TEE bridge is nullptr");
    const auto io_blob = make_exec_blob(part, input_blob, output_blob);
    const confinfer_partition_id_t partition_id =
        static_cast<confinfer_partition_id_t>(part.id());
    const bool executed =
        _imagePlanProfile == Kernel::image::ModelImagePlanProfile::PARALLEL ?
            _bridge->executePartitionParallel(
                ctx->modelId, partition_id, io_blob) :
            _bridge->executePartition(ctx->modelId, partition_id, io_blob);

    EXIT_ERROR_CHECK_EQ(false, executed,
                        "Backend_CPU_TEE remote partition execute failed");
    unpack_values(part.outputs(), output_blob);
#else
    (void)ctx;
    EXIT_ERROR("Backend_CPU_TEE execute is unavailable because ENABLE_TEE_BRIDGE=0");
#endif
}

bool Backend_CPU_TEE::loadRuntime(confinfer_model_id_t model_id,
                                  const std::vector<ExecPartition>& parts)
{
#if ENABLE_TEE_BRIDGE
    // 这里的校验逻辑交给调用链的上层了
    // if (0 == count_tee_partitions(parts)) {
    //     return true;
    // }
    // EXIT_ERROR_CHECK_EQ(nullptr, _bridge, "Backend_CPU_TEE bridge is nullptr");
    // EXIT_ERROR_CHECK_EQ(false, isBridgeOpened(),
    //                     "Backend_CPU_TEE loadRuntime requires opened TEE bridge");

    uint32_t execution_slots = 1U;
    if (_imagePlanProfile == Kernel::image::ModelImagePlanProfile::PARALLEL) {
        EXIT_ERROR_CHECK_EQ(false,
                            _bridge->configureParallelWorkers(
                                _parallelWorkerCount, &execution_slots),
                            "Backend_CPU_TEE cannot configure parallel workers");
    }
    _runtimeImage = _imageBuilder.build(
        model_id, parts, _imagePlanProfile, 0, 0, execution_slots);
    EXIT_ERROR_CHECK_EQ(false,
                        _bridge->loadModelImage(model_id, _runtimeImage),
                        "Backend_CPU_TEE loadModelImage failed");
    _runtimeLoaded = true;
    _loadedModelId = model_id;
    return true;
#else
    (void)model_id;
    (void)parts;
    return false;
#endif
}

bool Backend_CPU_TEE::unloadRuntime(confinfer_model_id_t model_id, bool strict)
{
#if ENABLE_TEE_BRIDGE
    bool ok = false;
    uint64_t unload_ns = 0;

    if (nullptr == _bridge) {
        if (strict) {
            EXIT_ERROR("Backend_CPU_TEE bridge is nullptr for unload");
        }
        _runtimeLoaded = false;
        _loadedModelId = CONFINFER_INVALID_MODEL_ID;
        _runtimeImage.reset();
        return false;
    }

    {
        Kernel::perf::ScopeTimer unload_timer(&unload_ns);
        ok = _bridge->unloadModel(model_id, strict);
    }
    std::cout << "[perf][ca] model=" << model_id
              << " unload_us=" << Kernel::perf::ns_to_us(unload_ns)
              << " status=" << (ok ? "ok" : "failed") << std::endl;
    if (strict) {
        EXIT_ERROR_CHECK_EQ(false, ok, "Backend_CPU_TEE unloadModel invoke failed");
    }
    if (ok || !strict) {
        _runtimeImage.reset();
        _runtimeLoaded = false;
        _loadedModelId = CONFINFER_INVALID_MODEL_ID;
    }
    return ok;
#else
    (void)model_id;
    (void)strict;
    return false;
#endif
}

void Backend_CPU_TEE::resetRuntime(ExecContext_t* ctx, bool strict)
{
    confinfer_model_id_t model_id = _loadedModelId;

    if (nullptr != ctx && ctx->modelId != CONFINFER_INVALID_MODEL_ID) {
        model_id = ctx->modelId;
    }
    if (!_runtimeLoaded && model_id == CONFINFER_INVALID_MODEL_ID) {
        return;
    }
    if (model_id == CONFINFER_INVALID_MODEL_ID) {
        _runtimeImage.reset();
        _runtimeLoaded = false;
        return;
    }
    unloadRuntime(model_id, strict);
}

} // namespace backend
} // namespace Kernel
