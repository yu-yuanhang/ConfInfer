#include <bridges/ParallelWorkerPool.h>

#include <sched.h>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <thread>

namespace Kernel::bridges {

namespace {
thread_local int controller_cpu = -1;

bool pinCurrentThread(int cpu)
{
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0 ||
        sched_getcpu() != cpu) {
        std::cerr << "[confinfer][parallel] cannot pin CPU " << cpu << std::endl;
        return false;
    }
    return true;
}
} // namespace

bool ParallelWorkerPool::pinController(int cpu)
{
    if (!pinCurrentThread(cpu)) return false;
    controller_cpu = cpu;
    return true;
}

class ParallelWorkerPool::Slot {
public:
    Slot() = default;
    ~Slot() { stop(); }

    bool start(int cpu)
    {
        std::unique_lock lock(_mutex);
        _thread = std::thread(&Slot::threadMain, this, cpu);
        _completion_cv.wait(lock, [this] { return _command_done; });
        return _started;
    }

    bool attach(confinfer_model_id_t model_id, uint32_t region_handle,
                uint32_t image_size, uint32_t region_flags)
    {
        {
            std::lock_guard lock(_mutex);
            if (!_started || _attached || !region_handle || !image_size) return false;
            _lease = { CONFINFER_PROTOCOL_VERSION, model_id, region_handle,
                       image_size, region_flags };
        }
        return submit(Command::ATTACH);
    }

    bool detach(bool strict)
    {
        {
            std::lock_guard lock(_mutex);
            if (_invocation_outstanding) return false;
            if (!_attached) return true;
            _strict = strict;
        }
        return submit(Command::DETACH);
    }

    bool dispatch(const confinfer_parallel_worker_req_t& request)
    {
        std::lock_guard lock(_mutex);
        if (!_started || !_attached || _invocation_outstanding ||
            _command != Command::NONE) return false;
        _completion = {};
        _completion.request = request;
        _invocation_outstanding = true;
        _command = Command::RUN_INVOCATION;
        _command_done = false;
        _command_cv.notify_one();
        return true;
    }

    bool wait(ParallelInvocationCompletion *completion)
    {
        std::unique_lock lock(_mutex);
        if (!completion || !_invocation_outstanding) return false;
        _completion_cv.wait(lock, [this] { return _command_done; });
        *completion = _completion;
        _invocation_outstanding = false;
        return true;
    }

    bool outstanding() const
    {
        std::lock_guard lock(_mutex);
        return _invocation_outstanding;
    }

    bool attached() const
    {
        std::lock_guard lock(_mutex);
        return _attached;
    }

    void stop()
    {
        bool started;
        {
            std::lock_guard lock(_mutex);
            started = _started;
        }
        if (started) {
            (void)detach(false);
            (void)submit(Command::STOP);
        }
        if (_thread.joinable()) _thread.join();
    }

private:
    enum class Command { NONE, ATTACH, DETACH, RUN_INVOCATION, STOP };

    bool submit(Command command)
    {
        std::unique_lock lock(_mutex);
        if (!_started || _invocation_outstanding || _command != Command::NONE) return false;
        _command = command;
        _command_done = false;
        _command_cv.notify_one();
        _completion_cv.wait(lock, [this] { return _command_done; });
        return _command_ok;
    }

    void threadMain(int cpu)
    {
        uint32_t origin = 0;
        uint32_t max_workers = 0;
        const bool session_opened = (cpu < 0 || pinCurrentThread(cpu)) &&
            confinfer_teec_open(&_client, &origin) == TEEC_SUCCESS;
        const bool opened = session_opened &&
            confinfer_teec_parallel_capability(&_client, &max_workers, &origin) ==
                TEEC_SUCCESS && max_workers >= 2U;
        {
            std::lock_guard lock(_mutex);
            _started = opened;
            _command_ok = opened;
            _command_done = true;
        }
        _completion_cv.notify_one();
        if (!opened) {
            if (session_opened) confinfer_teec_close(&_client);
            return;
        }

        for (;;) {
            Command command;
            confinfer_model_lease_req_t lease{};
            confinfer_parallel_worker_req_t request{};
            bool strict;
            {
                std::unique_lock lock(_mutex);
                _command_cv.wait(lock, [this] { return _command != Command::NONE; });
                command = _command;
                lease = _lease;
                request = _completion.request;
                strict = _strict;
            }
            bool ok = true;
            if (command == Command::ATTACH || command == Command::DETACH) {
                confinfer_model_lease_rsp_t response{};
                const TEEC_Result result = command == Command::ATTACH ?
                    confinfer_teec_attach_model(
                        &_client, &lease, &response, &origin) :
                    confinfer_teec_detach_model(
                        &_client, &lease, &response, &origin);
                ok = result == TEEC_SUCCESS &&
                    response.version == CONFINFER_PROTOCOL_VERSION &&
                    response.status == CONFINFER_STATUS_OK &&
                    response.model_id == lease.model_id &&
                    response.region_handle == lease.region_handle;
                if (!ok && (command == Command::ATTACH || strict)) {
                    std::cerr << "[confinfer][parallel] worker lease command failed: result=0x"
                              << std::hex << result << " origin=0x" << origin
                              << " status=" << std::dec << response.status << std::endl;
                }
            } else if (command == Command::RUN_INVOCATION) {
                _completion.cpu_before = sched_getcpu();
                const auto begin = std::chrono::steady_clock::now();
                _completion.result = confinfer_teec_parallel_worker_profiled(
                    &_client, &request, &_completion.response,
                    &_completion.waits, &origin);
                const auto end = std::chrono::steady_clock::now();
                _completion.cpu_after = sched_getcpu();
                _completion.err_origin = origin;
                _completion.invoke_ns = std::chrono::duration_cast<
                    std::chrono::nanoseconds>(end - begin).count();
                ok = _completion.result == TEEC_SUCCESS;
            }
            {
                std::lock_guard lock(_mutex);
                if (ok && command == Command::ATTACH) _attached = true;
                if (ok && command == Command::DETACH) {
                    _attached = false;
                    _lease = {};
                }
                _command = Command::NONE;
                _command_ok = ok;
                _command_done = true;
                if (command == Command::STOP) _started = false;
            }
            _completion_cv.notify_one();
            if (command == Command::STOP) break;
        }
        confinfer_teec_close(&_client);
    }

    mutable std::mutex _mutex;
    std::condition_variable _command_cv;
    std::condition_variable _completion_cv;
    std::thread _thread;
    confinfer_teec_client_t _client{};
    Command _command = Command::NONE;
    bool _started = false;
    bool _command_done = false;
    bool _command_ok = false;
    bool _attached = false;
    bool _invocation_outstanding = false;
    bool _strict = false;
    confinfer_model_lease_req_t _lease{};
    ParallelInvocationCompletion _completion{};
};

ParallelWorkerPool::ParallelWorkerPool() = default;
ParallelWorkerPool::~ParallelWorkerPool() { stop(); }

bool ParallelWorkerPool::start(uint32_t worker_count)
{
    if (worker_count == 0U || worker_count > CONFINFER_PARALLEL_MAX_WORKERS)
        return false;
    if (ready()) {
        if (_worker_count == worker_count) return true;
        if (_attached || anyInvocationOutstanding()) return false;
        stop();
    }
    _worker_count = worker_count;
    for (uint32_t i = 1; i < worker_count; ++i) {
        auto slot = std::make_unique<Slot>();
        if (!slot->start(controller_cpu < 0 ? -1 : controller_cpu + static_cast<int>(i))) {
            stop();
            return false;
        }
        _slots.push_back(std::move(slot));
    }
    return true;
}

bool ParallelWorkerPool::attach(confinfer_model_id_t model_id,
                                uint32_t region_handle, uint32_t image_size,
                                uint32_t region_flags)
{
    if (!ready() || _attached) return false;
    size_t attached = 0;
    for (; attached < _slots.size(); ++attached) {
        if (!_slots[attached]->attach(model_id, region_handle, image_size,
                                      region_flags)) break;
    }
    if (attached != _slots.size()) {
        while (attached) (void)_slots[--attached]->detach(false);
        return false;
    }
    _attached = true;
    return true;
}

bool ParallelWorkerPool::detach(bool strict)
{
    if (anyInvocationOutstanding()) return false;
    bool ok = true;
    for (auto it = _slots.rbegin(); it != _slots.rend(); ++it)
        ok = (*it)->detach(strict) && ok;
    if (ok) _attached = false;
    return ok;
}

bool ParallelWorkerPool::dispatchInvocation(
    uint32_t extra_slot, const confinfer_parallel_worker_req_t& request)
{
    return extra_slot < _slots.size() && _slots[extra_slot]->dispatch(request);
}

bool ParallelWorkerPool::waitInvocation(
    uint32_t extra_slot, ParallelInvocationCompletion *completion)
{
    return extra_slot < _slots.size() && _slots[extra_slot]->wait(completion);
}

bool ParallelWorkerPool::invocationOutstanding(uint32_t extra_slot) const
{
    return extra_slot < _slots.size() && _slots[extra_slot]->outstanding();
}

bool ParallelWorkerPool::anyInvocationOutstanding() const
{
    for (const auto& slot : _slots) if (slot->outstanding()) return true;
    return false;
}

void ParallelWorkerPool::stop()
{
    (void)detach(false);
    for (auto& slot : _slots) slot->stop();
    _slots.clear();
    _worker_count = 0;
    _attached = false;
}

bool ParallelWorkerPool::ready() const
{
    return _worker_count != 0U && _slots.size() + 1U == _worker_count;
}

bool ParallelWorkerPool::attached() const { return ready() && _attached; }

uint32_t ParallelWorkerPool::extraWorkerCount() const
{
    return static_cast<uint32_t>(_slots.size());
}

} // namespace Kernel::bridges
