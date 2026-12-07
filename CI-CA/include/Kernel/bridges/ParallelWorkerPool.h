#ifndef CONFINFER_PARALLEL_WORKER_POOL_H
#define CONFINFER_PARALLEL_WORKER_POOL_H

#include <confinfer_host.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace Kernel::bridges {

struct ParallelInvocationCompletion {
    confinfer_parallel_worker_req_t request{};
    confinfer_parallel_worker_rsp_t response{};
    TEEC_Result result = TEEC_ERROR_BAD_STATE;
    uint32_t err_origin = 0;
    uint64_t invoke_ns = 0;
};

class ParallelWorkerPool {
public:
    ParallelWorkerPool();
    ~ParallelWorkerPool();

    /* worker_count includes controller slot 0. */
    bool start(uint32_t worker_count);
    bool attach(confinfer_model_id_t model_id, uint32_t region_handle,
                uint32_t image_size, uint32_t region_flags = 0);
    bool detach(bool strict);
    bool dispatchInvocation(uint32_t extra_slot,
                            const confinfer_parallel_worker_req_t& request);
    bool waitInvocation(uint32_t extra_slot,
                        ParallelInvocationCompletion *completion);
    bool invocationOutstanding(uint32_t extra_slot) const;
    bool anyInvocationOutstanding() const;
    void stop();
    bool ready() const;
    bool attached() const;
    uint32_t workerCount() const { return _worker_count; }
    uint32_t extraWorkerCount() const;

private:
    class Slot;
    uint32_t _worker_count = 0;
    bool _attached = false;
    std::vector<std::unique_ptr<Slot>> _slots;
};

} // namespace Kernel::bridges

#endif
