#include <bridges/ExecBridge_TEE.h>

#include <sched.h>
#include <cerrno>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <numeric>
#include <thread>

#if TRUSTSPAN
#include <trustspan_mem_test.h>

#include <fcntl.h>
#include <limits>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace Kernel {
namespace bridges {

namespace {

void log_exec_partition_response(
    const char *stage,
    TEEC_Result result,
    uint32_t err_origin,
    const confinfer_exec_partition_rsp_t& response)
{
    std::cerr << "[confinfer][tee] " << stage
              << " failed: teec_result=0x" << std::hex << result
              << " origin=0x" << err_origin
              << " rsp={version=" << std::dec << response.version
              << ", model_id=" << response.model_id
              << ", partition_id=" << response.partition_id
              << ", status=" << response.status
              << ", consumed_inputs=" << response.consumed_inputs
              << ", produced_outputs=" << response.produced_outputs
              << ", output_bytes=" << response.output_bytes
              << "}" << std::endl;
}

void log_parallel_response(const char *stage,
                           TEEC_Result result,
                           uint32_t err_origin,
                           uint32_t status,
                           uint32_t invocation_state)
{
    std::cerr << "[confinfer][parallel] " << stage
              << " failed: teec_result=0x" << std::hex << result
              << " origin=0x" << err_origin
              << " status=" << std::dec << status
              << " invocation_state=" << invocation_state
              << std::endl;
}

#if TRUSTSPAN
constexpr const char *kTrustSpanDevicePath = "/dev/trustspan_mem_test";


void log_trustspan_errno(const char *stage, int error_number)
{
    std::cerr << "[confinfer][trustspan] " << stage
              << " failed: errno=" << error_number
              << " (" << std::strerror(error_number) << ")" << std::endl;
}

void log_trustspan_prepare_response(const char *stage,
                                    TEEC_Result result,
                                    uint32_t err_origin,
                                    const confinfer_prepare_model_image_rsp_t& response)
{
    std::cerr << "[confinfer][trustspan] " << stage
              << " failed: teec_result=0x" << std::hex << result
              << " origin=0x" << err_origin
              << " rsp={version=" << std::dec << response.version
              << ", model_id=" << response.model_id
              << ", status=" << response.status
              << ", loaded_image_size=" << response.loaded_image_size
              << ", flags=0x" << std::hex << response.flags << std::dec
              << "}" << std::endl;
}
#endif

} // namespace

ExecBridge_TEE::ExecBridge_TEE()
    : _client(),
      _opened(false),
      _loaded_model_id(CONFINFER_INVALID_MODEL_ID) {}

ExecBridge_TEE::~ExecBridge_TEE()
{
    close();
}

bool ExecBridge_TEE::open(uint32_t *err_origin)
{
    TEEC_Result res = TEEC_SUCCESS;
    uint32_t origin = 0;

    if (_opened) {
        if (nullptr != err_origin) {
            *err_origin = 0;
        }
        return true;
    }

    res = confinfer_teec_open(&_client, &origin);
    if (nullptr != err_origin) {
        *err_origin = origin;
    }
    if (res != TEEC_SUCCESS) {
        return false;
    }

    _opened = true;
    _loaded_model_id = CONFINFER_INVALID_MODEL_ID;
    return true;
}

bool ExecBridge_TEE::ready() const
{
    return _opened;
}

void ExecBridge_TEE::close()
{
    if (!_opened) {
        return;
    }
    confinfer_teec_close(&_client);
    _opened = false;
    _loaded_model_id = CONFINFER_INVALID_MODEL_ID;
}

bool ExecBridge_TEE::executePartition(
    confinfer_model_id_t model_id,
    confinfer_partition_id_t partition_id,
    const ExecIOBlob& io_blob)
{
    confinfer_exec_partition_req_t req{};
    confinfer_exec_partition_rsp_t rsp{};
    uint32_t err_origin = 0;

    EXIT_ERROR_CHECK_EQ(false, ready(),
                        "ExecBridge_TEE session is not open");
    EXIT_ERROR_CHECK_NE(model_id, loadedModelId(),
                        "ExecBridge_TEE execute with unloaded model");

    req.version = CONFINFER_PROTOCOL_VERSION;
    req.model_id = model_id;
    req.partition_id = partition_id;
    req.input_count = io_blob.input_count;
    req.output_count = io_blob.output_count;
    req.input_bytes = io_blob.input_bytes;
    req.output_bytes = io_blob.output_bytes;
    req.flags = 0;

    const TEEC_Result result = confinfer_teec_exec_partition(
        client(), &req, io_blob.input_data, io_blob.input_bytes,
        io_blob.output_data, io_blob.output_bytes, &rsp, &err_origin);
    if (result != TEEC_SUCCESS) {
        log_exec_partition_response("execute partition", result,
                                    err_origin, rsp);
        return false;
    }

    EXIT_ERROR_CHECK_NE(CONFINFER_PROTOCOL_VERSION, rsp.version,
                        "ExecBridge_TEE exec response version mismatch");
    EXIT_ERROR_CHECK_NE(model_id, rsp.model_id,
                        "ExecBridge_TEE exec response model_id mismatch");
    EXIT_ERROR_CHECK_NE(partition_id, rsp.partition_id,
                        "ExecBridge_TEE exec response partition_id mismatch");
    EXIT_ERROR_CHECK_NE(CONFINFER_STATUS_OK, rsp.status,
                        "ExecBridge_TEE exec remote failed");
    return true;
}

bool ExecBridge_TEE::configureParallelWorkers(uint32_t requested,
                                               uint32_t *effective)
{
    uint32_t capability = 0;
    uint32_t origin = 0;
    const uint32_t online = std::max(1U, std::thread::hardware_concurrency());

    if (!effective || !ready() || requested == 0U ||
        requested > CONFINFER_PARALLEL_MAX_WORKERS ||
        confinfer_teec_parallel_capability(client(), &capability, &origin) !=
            TEEC_SUCCESS || capability == 0U) {
        return false;
    }
    _parallel_worker_count = std::min({requested, online, capability});
    *effective = _parallel_worker_count;
    std::cout << "[confinfer][parallel] slots requested=" << requested
              << " online=" << online << " tee_max=" << capability
              << " effective=" << _parallel_worker_count << std::endl;
    return true;
}

bool ExecBridge_TEE::executePartitionParallel(
    confinfer_model_id_t model_id,
    confinfer_partition_id_t partition_id,
    const ExecIOBlob& io_blob)
{
    confinfer_parallel_execute_req_t execute_req{};
    confinfer_parallel_execute_rsp_t execute_rsp{};
    uint32_t err_origin = 0;
    TEEC_Result result = TEEC_SUCCESS;
    bool workers_ok = true;
    ParallelWorkerPool *worker_pool = parallelWorkerPool();
    const uint32_t worker_count = parallelWorkerCount();
    std::vector<uint32_t> extra_worker_tiles(worker_count - 1U, 0U);
    std::vector<uint64_t> extra_worker_teec_ns(worker_count - 1U, 0U);
    ParallelInvocationCompletion slots[CONFINFER_PARALLEL_MAX_WORKERS]{};
    auto &controller = slots[0];
    uint64_t extra_dispatch_ns = 0;
    uint64_t join_ns = 0;
    uint64_t controller_teec_ns = 0;
    const auto invocation_begin = std::chrono::steady_clock::now();

    if (!ready() || loadedModelId() != model_id ||
        (worker_count > 1U && (!worker_pool || !worker_pool->attached() ||
                              worker_pool->workerCount() != worker_count)) ||
        (io_blob.input_bytes && !io_blob.input_data) ||
        (io_blob.output_bytes && !io_blob.output_data)) {
        return false;
    }

    for (uint32_t slot = 0; slot + 1U < worker_count; ++slot) {
        confinfer_parallel_worker_req_t worker_request{};
        const auto dispatch_begin = std::chrono::steady_clock::now();

        worker_request.version = CONFINFER_PROTOCOL_VERSION;
        worker_request.model_id = model_id;
        worker_request.partition_id = partition_id;
        worker_request.worker_count = worker_count;
        workers_ok = worker_pool->dispatchInvocation(slot, worker_request);
        const auto dispatch_end = std::chrono::steady_clock::now();
        extra_dispatch_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                dispatch_end - dispatch_begin).count());
        if (!workers_ok) break;
    }

    execute_req.version = CONFINFER_PROTOCOL_VERSION;
    execute_req.model_id = model_id;
    execute_req.partition_id = partition_id;
    execute_req.worker_count = worker_count;
    execute_req.input_count = io_blob.input_count;
    execute_req.input_bytes = io_blob.input_bytes;
    execute_req.output_count = io_blob.output_count;
    execute_req.output_bytes = io_blob.output_bytes;
    if (workers_ok) {
        controller.cpu_before = sched_getcpu();
        const auto begin = std::chrono::steady_clock::now();
        result = confinfer_teec_parallel_execute_profiled(
            client(), &execute_req, io_blob.input_data,
            io_blob.input_bytes, io_blob.output_data,
            io_blob.output_bytes, &execute_rsp, &controller.waits, &err_origin);
        const auto end = std::chrono::steady_clock::now();
        controller.cpu_after = sched_getcpu();
        controller_teec_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin)
                .count());
    } else {
        result = TEEC_ERROR_BAD_STATE;
    }

    for (uint32_t slot = 0; slot + 1U < worker_count; ++slot) {
        if (!worker_pool->invocationOutstanding(slot)) continue;
        auto &completion = slots[slot + 1U];
        const auto join_begin = std::chrono::steady_clock::now();
        const bool waited = worker_pool->waitInvocation(slot, &completion);
        const auto join_end = std::chrono::steady_clock::now();

        join_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                join_end - join_begin).count());
        extra_worker_teec_ns[slot] = completion.invoke_ns;
        if (!waited || completion.result != TEEC_SUCCESS ||
            completion.response.version != CONFINFER_PROTOCOL_VERSION ||
            completion.response.status != CONFINFER_STATUS_OK ||
            completion.response.model_id != model_id ||
            completion.response.partition_id != partition_id ||
            completion.response.invocation_state !=
                CONFINFER_PARALLEL_INVOCATION_ACTIVE) {
            log_parallel_response("resident worker", completion.result,
                                  completion.err_origin,
                                  completion.response.status,
                                  completion.response.invocation_state);
            workers_ok = false;
        } else {
            extra_worker_tiles[slot] = completion.response.completed_tiles;
        }
    }

    if (result != TEEC_SUCCESS ||
        execute_rsp.version != CONFINFER_PROTOCOL_VERSION ||
        execute_rsp.status != CONFINFER_STATUS_OK ||
        execute_rsp.model_id != model_id ||
        execute_rsp.partition_id != partition_id ||
        !execute_rsp.compute_count || !execute_rsp.tile_count ||
        !execute_rsp.barrier_count ||
        execute_rsp.barrier_count > execute_rsp.compute_count ||
        execute_rsp.worker_count != worker_count ||
        execute_rsp.produced_outputs != io_blob.output_count ||
        execute_rsp.output_bytes != io_blob.output_bytes ||
        execute_rsp.invocation_state !=
            CONFINFER_PARALLEL_INVOCATION_COMPLETED || !workers_ok ||
        execute_rsp.completed_tiles +
                std::accumulate(extra_worker_tiles.begin(),
                                extra_worker_tiles.end(), 0U) !=
            execute_rsp.tile_count) {
        log_parallel_response("resident execute", result, err_origin,
                              execute_rsp.status,
                              execute_rsp.invocation_state);
        return false;
    }
    const auto invocation_end = std::chrono::steady_clock::now();
    const uint64_t invocation_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            invocation_end - invocation_begin).count());
    // 汇合后才打印，避免串口阻塞改变其他线程的屏障等待次数。
    const auto print_stats = [](const ParallelInvocationCompletion &slot) {
        std::cout << " cpu_before=" << slot.cpu_before
                  << " cpu_after=" << slot.cpu_after
                  << " wait_entry=" << slot.waits.entry
                  << " wait_barrier=" << slot.waits.barrier
                  << " wait_exit=" << slot.waits.exit << std::endl;
    };
    std::cout << "[confinfer][parallel-perf] workers=" << worker_count
              << " mode=tee-resident"
              << " computes=" << execute_rsp.compute_count
              << " barriers=" << execute_rsp.barrier_count
              << " tiles=" << execute_rsp.tile_count
              << " controller_tiles=" << execute_rsp.completed_tiles
              << " extra_tiles="
              << std::accumulate(extra_worker_tiles.begin(),
                                 extra_worker_tiles.end(), 0U)
              << " invocation_us=" << invocation_ns / 1000U
              << " controller_teec_us=" << controller_teec_ns / 1000U
              << " extra_dispatch_us=" << extra_dispatch_ns / 1000U
              << " extra_teec_us="
              << std::accumulate(extra_worker_teec_ns.begin(),
                                 extra_worker_teec_ns.end(), uint64_t{0}) / 1000U
              << " join_wait_us=" << join_ns / 1000U;
    print_stats(controller);
    for (uint32_t slot = 0; slot < extra_worker_tiles.size(); ++slot) {
        std::cout << "[confinfer][parallel-slot] slot=" << slot + 1U
                  << " tiles=" << extra_worker_tiles[slot]
                  << " teec_us=" << extra_worker_teec_ns[slot] / 1000U;
        print_stats(slots[slot + 1U]);
    }
    return true;
}

bool ExecBridge_TEE_SharedMemory::loadModelImage(confinfer_model_id_t model_id,
                                            const Kernel::image::ModelImage& image)
{
    confinfer_prepare_model_image_req_t req{};
    confinfer_prepare_model_image_rsp_t rsp{};
    uint32_t err_origin = 0;
    TEEC_Result res = TEEC_SUCCESS;

    EXIT_ERROR_CHECK_EQ(false, ready(), "ExecBridge_TEE_SharedMemory session is not open");
    if (loadedModelId() == model_id) {
        return true;
    }

    const auto *header = image.header();
    const bool parallel = header &&
        header->plan_profile == CONFINFER_MODEL_IMAGE_PLAN_PARALLEL;

    req.version = CONFINFER_PROTOCOL_VERSION;
    req.model_id = model_id;
    req.image_size = static_cast<uint32_t>(image.size());
    req.flags = 0;

    if (parallel && !_worker_pool.start(parallelWorkerCount())) {
        std::cerr << "[confinfer][shared-image] worker pool start failed"
                  << std::endl;
        _worker_pool.stop();
        return false;
    }
    res = confinfer_teec_shared_image_allocate(
        client(), &_shared_image, image.size());
    if (res != TEEC_SUCCESS) {
        std::cerr << "[confinfer][shared-image] registration failed result=0x"
                  << std::hex << res << std::dec
                  << " image_size=" << image.size() << std::endl;
        _worker_pool.stop();
        return false;
    }
    std::memcpy(_shared_image.memory.buffer, image.data(), image.size());
    res = confinfer_teec_prepare_model_image_shared(
        client(), &req, &_shared_image, &rsp, &err_origin);
    if (res != TEEC_SUCCESS) {
        std::cerr << "[confinfer][shared-image] prepare failed result=0x"
                  << std::hex << res << " origin=0x" << err_origin
                  << std::dec << " image_size=" << image.size() << std::endl;
        _worker_pool.stop();
        confinfer_teec_shared_image_release(&_shared_image);
        return false;
    }

    EXIT_ERROR_CHECK_NE(CONFINFER_PROTOCOL_VERSION, rsp.version,
                        "ExecBridge_TEE_SharedMemory prepare image response version mismatch");
    EXIT_ERROR_CHECK_NE(model_id, rsp.model_id,
                        "ExecBridge_TEE_SharedMemory prepare image response model_id mismatch");
    EXIT_ERROR_CHECK_NE(CONFINFER_STATUS_OK, rsp.status,
                        "ExecBridge_TEE_SharedMemory prepare image remote failed");
    if (!rsp.region_handle || rsp.loaded_image_size != image.size() ||
        (rsp.flags & ~CONFINFER_REGION_FLAG_SHMEM) ||
        !(rsp.flags & CONFINFER_REGION_FLAG_SHMEM)) {
        std::cerr << "[confinfer][shared-image] invalid fixed-region response"
                  << std::endl;
        _worker_pool.stop();
        confinfer_teec_shared_image_release(&_shared_image);
        return false;
    }
    if (parallel && !_worker_pool.attach(
            model_id, rsp.region_handle, rsp.loaded_image_size, rsp.flags)) {
        confinfer_unload_model_req_t unload_req{};
        confinfer_unload_model_rsp_t unload_rsp{};
        unload_req.version = CONFINFER_PROTOCOL_VERSION;
        unload_req.model_id = model_id;
        (void)confinfer_teec_unload_model(
            client(), &unload_req, &unload_rsp, &err_origin);
        _worker_pool.stop();
        confinfer_teec_shared_image_release(&_shared_image);
        return false;
    }
    markModelLoaded(model_id);
    return true;
}

ExecBridge_TEE_SharedMemory::~ExecBridge_TEE_SharedMemory()
{
    if (loadedModelId() != CONFINFER_INVALID_MODEL_ID) {
        (void)unloadModel(loadedModelId(), false);
    }
    _worker_pool.stop();
    confinfer_teec_shared_image_release(&_shared_image);
}

bool ExecBridge_TEE_SharedMemory::unloadModel(confinfer_model_id_t model_id, bool strict)
{
    confinfer_unload_model_req_t req{};
    confinfer_unload_model_rsp_t rsp{};
    uint32_t err_origin = 0;
    TEEC_Result res = TEEC_SUCCESS;

    if (!ready() || loadedModelId() != model_id) {
        return !strict;
    }

    req.version = CONFINFER_PROTOCOL_VERSION;
    req.model_id = model_id;
    req.flags = 0;
    req.reserved0 = 0;

    if (!_worker_pool.detach(strict)) return false;
    res = confinfer_teec_unload_model(
        client(), &req, &rsp, &err_origin);
    if (strict) {
        EXIT_ERROR_CHECK_NE(TEEC_SUCCESS, res, "ExecBridge_TEE_SharedMemory unload model failed");
        EXIT_ERROR_CHECK_NE(CONFINFER_PROTOCOL_VERSION, rsp.version,
                            "ExecBridge_TEE_SharedMemory unload response version mismatch");
        EXIT_ERROR_CHECK_NE(model_id, rsp.model_id,
                            "ExecBridge_TEE_SharedMemory unload response model_id mismatch");
        EXIT_ERROR_CHECK_NE(CONFINFER_STATUS_OK, rsp.status,
                            "ExecBridge_TEE_SharedMemory unload remote failed");
    }
    if (res == TEEC_SUCCESS) {
        clearLoadedModel();
        _worker_pool.stop();
        confinfer_teec_shared_image_release(&_shared_image);
        return true;
    }
    return false;
}

#if TRUSTSPAN
bool ExecBridge_TEE_TrustSpan::allocateRegion(size_t size)
{
#if TRUSTSPAN
    trustspan_mem_info info{};
    int fd = -1;

    if (size == 0 || size > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    std::cerr << "[confinfer][trustspan] allocate ModelImage region: requested_bytes="
              << size << std::endl;
    releaseRegion();

    fd = ::open(kTrustSpanDevicePath, O_RDWR);
    if (fd < 0) {
        log_trustspan_errno("open trustspan device", errno);
        return false;
    }

    info.size = static_cast<__u64>(size);
    const int ioctl_result = ::ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_ALLOC, &info);
    if (ioctl_result < 0 ||
        !info.allocated || info.size < size ||
        info.size > std::numeric_limits<uint32_t>::max()) {
        if (ioctl_result < 0) {
            log_trustspan_errno("allocate model region", errno);
            std::cerr << "[confinfer][trustspan] model-region allocation request_bytes="
                      << size << std::endl;
        } else {
            std::cerr << "[confinfer][trustspan] allocate model region returned "
                      << "an invalid size or allocation state" << std::endl;
        }
        ::close(fd);
        return false;
    }

    _model_region.fd = fd;
    _model_region.phys_addr = info.phys_addr;
    _model_region.size = static_cast<uint32_t>(info.size);
    if (!mapRegion()) {
        std::cerr << "[confinfer][trustspan] mmap model region failed" << std::endl;
        (void)::ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_FREE);
        (void)::close(fd);
        _model_region = TrustSpanModelRegion{};
        return false;
    }
    return true;
#else
    (void)size;
    return false;
#endif
}

ExecBridge_TEE_TrustSpan::ExecBridge_TEE_TrustSpan()
    : ExecBridge_TEE(),
      _model_region(),
      _worker_pool() {}

ExecBridge_TEE_TrustSpan::~ExecBridge_TEE_TrustSpan()
{
    if (loadedModelId() != CONFINFER_INVALID_MODEL_ID) {
        (void)unloadModel(loadedModelId(), false);
    }
    _worker_pool.stop();
    releaseRegion();
}

bool ExecBridge_TEE_TrustSpan::copyToRegion(
    const Kernel::image::ModelImage& image)
{
    if (!image.valid() || image.empty() ||
        _model_region.ree_addr == nullptr ||
        _model_region.size < image.size()) {
        return false;
    }

    std::memcpy(_model_region.ree_addr, image.data(), image.size());
    return true;
}

bool ExecBridge_TEE_TrustSpan::mapRegion()
{
#if TRUSTSPAN
    void *ree_addr = nullptr;

    if (_model_region.fd < 0 || _model_region.size == 0 ||
        _model_region.ree_addr != nullptr) {
        return false;
    }

    ree_addr = ::mmap(nullptr, _model_region.size, PROT_READ | PROT_WRITE,
                      MAP_SHARED, _model_region.fd, 0);
    if (ree_addr == MAP_FAILED) {
        log_trustspan_errno("mmap model region", errno);
        return false;
    }
    _model_region.ree_addr = static_cast<uint8_t *>(ree_addr);
    return true;
#else
    return false;
#endif
}

bool ExecBridge_TEE_TrustSpan::unmapRegion()
{
#if TRUSTSPAN
    if (_model_region.ree_addr == nullptr) {
        return true;
    }
    if (::munmap(_model_region.ree_addr, _model_region.size) != 0) {
        log_trustspan_errno("munmap model region", errno);
        return false;
    }
    _model_region.ree_addr = nullptr;
    return true;
#else
    return false;
#endif
}

bool ExecBridge_TEE_TrustSpan::cancelSecureRegion()
{
#if TRUSTSPAN
    if (_model_region.fd < 0 ||
        ::ioctl(_model_region.fd, TRUSTSPAN_MEM_TEST_IOC_CANCEL_SECURE) < 0) {
        if (_model_region.fd >= 0) {
            log_trustspan_errno("cancel secure model region", errno);
        }
        return false;
    }
    return mapRegion();
#else
    return false;
#endif
}

void ExecBridge_TEE_TrustSpan::releaseRegion()
{
#if TRUSTSPAN
    (void)unmapRegion();
    if (_model_region.fd >= 0) {
        (void)::ioctl(_model_region.fd, TRUSTSPAN_MEM_TEST_IOC_FREE);
        (void)::close(_model_region.fd);
    }
#endif
    _model_region = TrustSpanModelRegion{};
}


// ExecBridge_TEE_TrustSpan::loadModelImage() 的职责是：
// 把 CA 侧已有的通用 ModelImage 复制到 TrustSpan 物理连续区
// 然后将该物理区安全交给 TA 并让 TA 直接解析这份 Image
bool ExecBridge_TEE_TrustSpan::loadModelImage(confinfer_model_id_t model_id,
                                              const Kernel::image::ModelImage& image)
{
    confinfer_prepare_model_image_trustspan_req_t req{};
    confinfer_prepare_model_image_rsp_t rsp{};
    uint32_t err_origin = 0;
    TEEC_Result res = TEEC_SUCCESS;
    bool model_prepared = false;
    bool region_released = false;
    bool parallel_profile = false;

    EXIT_ERROR_CHECK_EQ(false, ready(), "ExecBridge_TEE_TrustSpan session is not open");
    if (loadedModelId() == model_id) {
        return true;
    }
    if (!image.valid() || image.empty() ||
        image.size() > std::numeric_limits<uint32_t>::max()) {
        std::cerr << "[confinfer][trustspan] reject invalid ModelImage: size="
                  << image.size() << std::endl;
        return false;
    }
    parallel_profile = image.header()->plan_profile ==
        CONFINFER_MODEL_IMAGE_PLAN_PARALLEL;
    /* Probe the second TA instance before the model region is protected. */
    if (parallel_profile &&
        !_worker_pool.start(image.header()->execution_slot_count)) {
        return false;
    }
    if (!allocateRegion(image.size())) {
        releaseRegion();
        return false;
    }
    if (!copyToRegion(image)) {
        std::cerr << "[confinfer][trustspan] failed to copy ModelImage into "
                  << "the allocated region" << std::endl;
        releaseRegion();
        return false;
    }

    // 在此前的流程还是 比较 容易处理的
    // CA ModelImage -> allocateRegion -> REE mmap 得到 ree_addr -> copyToRegion
    // 但是 设计到 TA 侧的 secure handoff 就比较复杂了
    // 需要考虑 prepare 失败的情况进行 重新映射

#if TRUSTSPAN
    // REE 完成写入后必须撤销自身映射
    // 驱动只会在无 REE 映射时允许进入 secure handoff
    if (!unmapRegion()) {
        std::cerr << "[confinfer][trustspan] cannot unmap ModelImage before "
                  << "secure handoff" << std::endl;
        releaseRegion();
        return false;
    }
    if (::ioctl(_model_region.fd, TRUSTSPAN_MEM_TEST_IOC_PREPARE_SECURE) < 0) {
        log_trustspan_errno("prepare secure model region", errno);
        releaseRegion();
        return false;
    }
#endif

    req.version = CONFINFER_PROTOCOL_VERSION;
    req.model_id = model_id;
    req.image_size = static_cast<uint32_t>(image.size());
    req.flags = 0;
    req.phys_addr = _model_region.phys_addr;
    req.region_size = _model_region.size;

    res = confinfer_teec_prepare_model_image_trustspan(client(), &req, &rsp,
                                                        &err_origin);
    model_prepared = res == TEEC_SUCCESS &&
                     rsp.version == CONFINFER_PROTOCOL_VERSION &&
                     rsp.model_id == model_id &&
                     rsp.status == CONFINFER_STATUS_OK &&
                     rsp.loaded_image_size == image.size();
    if (!model_prepared) {  // prepare 失败了 必须重新映射 REE 才能继续使用这段 Region
        log_trustspan_prepare_response("TA prepare ModelImage", res, err_origin, rsp);
        // 这里是 确认 TA 是否明确告诉 REE 自己已经没有使用这段 Region 了
        region_released = rsp.version == CONFINFER_PROTOCOL_VERSION &&
                          rsp.model_id == model_id &&
                          (rsp.flags &
                           CONFINFER_PREPARE_MODEL_IMAGE_RSP_FLAG_REGION_RELEASED);
        if (region_released) {
            if (!cancelSecureRegion()) {
                std::cerr << "[confinfer][trustspan] failed to restore ModelImage "
                          << "region after TA prepare failure" << std::endl;
            }
        }
        return false;
    }

#if TRUSTSPAN
    if (::ioctl(_model_region.fd, TRUSTSPAN_MEM_TEST_IOC_MARK_PROTECTED) < 0) {
        log_trustspan_errno("mark protected model region", errno);
        // 到此为止 TA 已经成功 prepare
        // TA 已经持有 Image 的 Secure 映射
        // TF-A 已经完成 protect
        // 但 Linux 驱动执行 MARK_PROTECTED 失败
        // 后面处理就是 直接一次性全部卸载 res = confinfer_teec_unload_model(...);
        confinfer_unload_model_req_t unload_req{};
        confinfer_unload_model_rsp_t unload_rsp{};

        unload_req.version = CONFINFER_PROTOCOL_VERSION;
        unload_req.model_id = model_id;
        res = confinfer_teec_unload_model(client(), &unload_req, &unload_rsp,
                                          &err_origin);
        if (res == TEEC_SUCCESS &&
            unload_rsp.version == CONFINFER_PROTOCOL_VERSION &&
            unload_rsp.model_id == model_id &&
            unload_rsp.status == CONFINFER_STATUS_OK) { // 然后 重新 状态回滚到 unloaded 之前
            (void)cancelSecureRegion();
        }
        return false;
    }
#endif

    if (parallel_profile && (!rsp.region_handle ||
        !_worker_pool.attach(model_id, rsp.region_handle,
                            static_cast<uint32_t>(image.size())))) {
        confinfer_unload_model_req_t unload_req{};
        confinfer_unload_model_rsp_t unload_rsp{};

        unload_req.version = CONFINFER_PROTOCOL_VERSION;
        unload_req.model_id = model_id;
        (void)confinfer_teec_unload_model(client(), &unload_req, &unload_rsp,
                                          &err_origin);
#if TRUSTSPAN
        (void)::ioctl(_model_region.fd,
                      TRUSTSPAN_MEM_TEST_IOC_RELEASE_SECURE);
#endif
        releaseRegion();
        return false;
    }
    if (parallel_profile) {
        std::cout << "[confinfer][parallel] worker pool ready slots="
                  << _worker_pool.workerCount()
                  << " scheduler=tee-resident-range execution=one-entry-per-slot"
                  << std::endl;
    }

    markModelLoaded(model_id);
    return true;
}

bool ExecBridge_TEE_TrustSpan::unloadModel(confinfer_model_id_t model_id, bool strict)
{
    confinfer_unload_model_req_t req{};
    confinfer_unload_model_rsp_t rsp{};
    uint32_t err_origin = 0;
    TEEC_Result res = TEEC_SUCCESS;

    if (!ready() || loadedModelId() != model_id) {
        return !strict;
    }
    if (!_worker_pool.detach(strict)) {
        return false;
    }

    req.version = CONFINFER_PROTOCOL_VERSION;
    req.model_id = model_id;
    req.flags = 0;
    req.reserved0 = 0;

    res = confinfer_teec_unload_model(client(), &req, &rsp, &err_origin);
    if (strict) {
        EXIT_ERROR_CHECK_NE(TEEC_SUCCESS, res,
                            "ExecBridge_TEE_TrustSpan unload model failed");
        EXIT_ERROR_CHECK_NE(CONFINFER_PROTOCOL_VERSION, rsp.version,
                            "ExecBridge_TEE_TrustSpan unload response version mismatch");
        EXIT_ERROR_CHECK_NE(model_id, rsp.model_id,
                            "ExecBridge_TEE_TrustSpan unload response model_id mismatch");
        EXIT_ERROR_CHECK_NE(CONFINFER_STATUS_OK, rsp.status,
                            "ExecBridge_TEE_TrustSpan unload remote failed");
    }
    if (res != TEEC_SUCCESS ||
        rsp.version != CONFINFER_PROTOCOL_VERSION ||
        rsp.model_id != model_id ||
        rsp.status != CONFINFER_STATUS_OK) {
        return false;
    }

#if TRUSTSPAN
    // TA unload 已完成 Span PTA release 和 TF-A unprotect
    // 此时驱动才可以恢复页面的普通所有权并允许 FREE
    if (::ioctl(_model_region.fd, TRUSTSPAN_MEM_TEST_IOC_RELEASE_SECURE) < 0) {
        return false;
    }
#endif

    clearLoadedModel();
    releaseRegion();
    return true;
}

#endif

std::unique_ptr<ExecBridge_TEE> createCompiledTEEBridge()
{
#if ENABLE_TEE_BRIDGE && TRUSTSPAN
    return std::unique_ptr<ExecBridge_TEE>(new ExecBridge_TEE_TrustSpan());
#elif ENABLE_TEE_BRIDGE
    return std::unique_ptr<ExecBridge_TEE>(new ExecBridge_TEE_SharedMemory());
#else
    return nullptr;
#endif
}

} // namespace bridges
} // namespace Kernel
