#include "test_support.h"

#include <confinfer_host.h>
#include <trustspan_mem_test.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace confinfer_demo {
namespace {

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void expect(TEEC_Result actual, TEEC_Result expected, const char *operation)
{
    if (actual != expected) {
        std::ostringstream message;
        message << operation << ": expected=0x" << std::hex << expected
                << " actual=0x" << actual;
        throw std::runtime_error(message.str());
    }
}

struct Client {
    confinfer_teec_client_t value{};
    ~Client() { close(); }
    void open()
    {
        uint32_t origin = 0;
        if (!value.is_open)
            expect(confinfer_teec_open(&value, &origin), TEEC_SUCCESS, "open instance");
    }
    void close()
    {
        if (value.is_open)
            confinfer_teec_close(&value);
    }
    TEEC_Result invoke(uint32_t cmd, TEEC_Operation *op = nullptr)
    {
        uint32_t origin = 0;
        return TEEC_InvokeCommand(&value.sess, cmd, op, &origin);
    }
    void panic()
    {
        uint32_t origin = 0;
        expect(confinfer_teec_parallel_platform_panic(&value, &origin),
               TEEC_ERROR_TARGET_DEAD, "expected TA panic");
        close();
    }
};

struct Status {
    uint32_t state, attachments, protects, unprotects, slot, capacity;
    uint64_t fixed_va;
};

Status status(Client& client)
{
    TEEC_Operation op{};
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_OUTPUT, TEEC_VALUE_OUTPUT,
                                    TEEC_VALUE_OUTPUT, TEEC_VALUE_OUTPUT);
    expect(client.invoke(TA_CONFINFER_CMD_PARALLEL_PLATFORM_STATUS, &op),
           TEEC_SUCCESS, "trusted registry status");
    return { op.params[0].value.a, op.params[0].value.b,
             op.params[1].value.a, op.params[1].value.b,
             op.params[2].value.a, op.params[2].value.b,
             (uint64_t(op.params[3].value.a) << 32) | op.params[3].value.b };
}

/*
 * 每个用例独占一页合成数据和两个 TA instance。最后以新 session 读取
 * PTA 的 EMPTY 状态后，才向 Linux 声明归还。遇到清理失败保留驱动中的
 * PREPARED/PROTECTED 页，不能仅因关闭 session 就猜测页已归还。
 */
struct Fixture {
    Client controller, worker;
    trustspan_mem_info memory{};
    confinfer_parallel_platform_handle_req_t handle{CONFINFER_PROTOCOL_VERSION, 0};
    Status baseline{};
    int fd = -1;
    bool allocated = false;
    bool prepared = false;
    bool marked = false;
    uint64_t va = 0;

    ~Fixture()
    {
        try { cleanup(); }
        catch (const std::exception& error) {
            std::cerr << "[platform] cleanup failed; region retained: "
                      << error.what() << std::endl;
        }
        if (fd >= 0)
            ::close(fd);
    }

    void control(unsigned long command)
    {
        if (::ioctl(fd, command) < 0)
            throw std::runtime_error(std::string("TrustSpan ioctl: ") + std::strerror(errno));
    }

    void init(uint64_t region_size = CONFINFER_PLATFORM_PAGE_BYTES,
              bool verify_ree_mapping = false)
    {
        controller.open();
        worker.open();
        baseline = status(controller);
        require(baseline.state == 0 && baseline.attachments == 0,
                "registry is not empty before probe");
        require(baseline.capacity >= 2, "platform needs two secure execution slots");
        fd = ::open("/dev/trustspan_mem_test", O_RDWR | O_CLOEXEC);
        require(fd >= 0, "cannot open TrustSpan driver");
        memory.size = region_size;
        require(::ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_ALLOC, &memory) == 0,
                "cannot allocate probe region");
        allocated = true;
        require(memory.size == region_size,
                "driver returned unexpected probe region size");
        if (verify_ree_mapping) {
            void *mapping = ::mmap(nullptr, memory.size,
                                   PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            require(mapping != MAP_FAILED, "cannot mmap probe region");
            auto *bytes = static_cast<volatile unsigned char *>(mapping);
            bytes[0] = 0x5a;
            bytes[memory.size - 1] = 0xa5;
            require(bytes[0] == 0x5a && bytes[memory.size - 1] == 0xa5,
                    "probe region endpoint mapping mismatch");
            require(::munmap(mapping, memory.size) == 0,
                    "cannot unmap probe region before secure handoff");
        }
        control(TRUSTSPAN_MEM_TEST_IOC_PREPARE_SECURE);
        prepared = true;
        confinfer_parallel_platform_create_req_t req{};
        confinfer_parallel_platform_rsp_t rsp{};
        uint32_t origin = 0;
        req.version = CONFINFER_PROTOCOL_VERSION;
        req.phys_addr = memory.phys_addr;
        req.region_size = memory.size;
        expect(confinfer_teec_parallel_platform_create(&controller.value, &req,
                                                       &rsp, &origin),
               TEEC_SUCCESS, "create");
        require(rsp.version == CONFINFER_PROTOCOL_VERSION &&
                rsp.status == CONFINFER_STATUS_OK && rsp.region_handle &&
                rsp.shared_va == baseline.fixed_va && rsp.mapped_size == memory.size,
                "controller mapping contract mismatch");
        handle.region_handle = rsp.region_handle;
        va = rsp.shared_va;
        control(TRUSTSPAN_MEM_TEST_IOC_MARK_PROTECTED);
        marked = true;
    }

    using HandleCommand = TEEC_Result (*)(confinfer_teec_client_t *,
        const confinfer_parallel_platform_handle_req_t *,
        confinfer_parallel_platform_rsp_t *, uint32_t *);

    TEEC_Result command(Client& client, HandleCommand fn, uint32_t id = 0)
    {
        auto req = handle;
        confinfer_parallel_platform_rsp_t rsp{};
        uint32_t origin = 0;
        if (id)
            req.region_handle = id;
        TEEC_Result res = fn(&client.value, &req, &rsp, &origin);
        if (res == TEEC_SUCCESS) {
            require(rsp.version == CONFINFER_PROTOCOL_VERSION &&
                    rsp.status == CONFINFER_STATUS_OK, "invalid response");
            if (fn == confinfer_teec_parallel_platform_attach)
                require(rsp.shared_va == va && rsp.mapped_size == memory.size,
                        "worker fixed VA/size mismatch");
        }
        return res;
    }

    void attach()
    {
        expect(command(worker, confinfer_teec_parallel_platform_attach),
               TEEC_SUCCESS, "worker attach");
        const auto a = status(controller);
        const auto b = status(worker);
        require(a.slot && b.slot && a.slot != b.slot && a.attachments == 2,
                "controller and worker must have distinct registered uctx slots");
    }

    void freeze(uint64_t static_size, uint64_t runtime_size,
                TEEC_Result expected = TEEC_SUCCESS)
    {
        confinfer_parallel_platform_freeze_req_t req{};
        uint32_t origin = 0;
        req.version = CONFINFER_PROTOCOL_VERSION;
        req.region_handle = handle.region_handle;
        req.static_span_size = static_size;
        req.runtime_span_offset = static_size;
        req.runtime_span_size = runtime_size;
        expect(confinfer_teec_parallel_platform_freeze_layout(
                   &controller.value, &req, &origin),
               expected, "freeze capacity probe layout");
    }

    void exchange(Client& client, uint32_t before, uint32_t after,
                  TEEC_Result expected = TEEC_SUCCESS)
    {
        TEEC_Operation op{};
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_VALUE_INOUT,
                                        TEEC_NONE, TEEC_NONE);
        op.params[0].value.a = handle.region_handle;
        op.params[1].value.a = before;
        op.params[1].value.b = after;
        expect(client.invoke(TA_CONFINFER_CMD_PARALLEL_PLATFORM_EXCHANGE, &op),
               expected, "shared page compare/exchange");
        if (expected == TEEC_SUCCESS)
            require(op.params[1].value.a == before, "shared page readback mismatch");
    }

    void counters(Client& client, uint32_t unprotects)
    {
        const auto current = status(client);
        require(uint32_t(current.protects - baseline.protects) == 1 &&
                uint32_t(current.unprotects - baseline.unprotects) == unprotects,
                "expected exactly one protect and one final unprotect");
    }

    void cleanup()
    {
        worker.close();
        controller.close();
        if (!allocated)
            return;
        controller.open();
        const auto current = status(controller);
        require(current.state == 0 && current.attachments == 0,
                "TEE still owns the probe page");
        if (prepared)
            control(marked ? TRUSTSPAN_MEM_TEST_IOC_RELEASE_SECURE
                           : TRUSTSPAN_MEM_TEST_IOC_CANCEL_SECURE);
        prepared = false;
        marked = false;
        control(TRUSTSPAN_MEM_TEST_IOC_FREE);
        allocated = false;
        controller.close();
    }

    void finish()
    {
        worker.close();
        controller.close();
        controller.open();
        const auto current = status(controller);
        require(current.state == 0 && !current.attachments, "registry cleanup incomplete");
        counters(controller, 1);
        cleanup();
    }
};

void handshake(Fixture& fixture)
{
    TEEC_Result results[2] = { TEEC_ERROR_GENERIC, TEEC_ERROR_GENERIC };
    uint32_t start[2]{}, end[2]{}, origins[2]{};
    auto run = [&](unsigned int slot, Client& client) {
        results[slot] = confinfer_teec_parallel_platform_spin(
            &client.value, 2000, &start[slot], &end[slot], &origins[slot]);
    };
    {
        /* TA 内握手自行等待对方；任何一侧未进入都会超时，线程异常也可回收。 */
        std::jthread first(run, 0, std::ref(fixture.controller));
        std::jthread second(run, 1, std::ref(fixture.worker));
    }
    expect(results[0], TEEC_SUCCESS, "controller secure rendezvous");
    expect(results[1], TEEC_SUCCESS, "worker secure rendezvous");
    std::cout << "[platform] shared-page rendezvous passed: controller=["
              << start[0] << "," << end[0] << "] worker=["
              << start[1] << "," << end[1] << "]" << std::endl;
}

void normal_lifecycle()
{
    Fixture f;
    f.init();
    f.exchange(f.worker, 0, 1, TEEC_ERROR_BAD_PARAMETERS);
    expect(f.command(f.worker, confinfer_teec_parallel_platform_attach,
                     f.handle.region_handle ^ 0x80000000U),
           TEEC_ERROR_ITEM_NOT_FOUND, "unknown handle");
    f.attach();
    expect(f.command(f.worker, confinfer_teec_parallel_platform_attach),
           TEEC_ERROR_ACCESS_CONFLICT, "duplicate attach");
    expect(f.command(f.controller, confinfer_teec_parallel_platform_detach),
           TEEC_ERROR_ACCESS_DENIED, "controller cannot detach");
    expect(f.command(f.worker, confinfer_teec_parallel_platform_release),
           TEEC_ERROR_ACCESS_DENIED, "worker cannot release");
    expect(f.command(f.controller, confinfer_teec_parallel_platform_release),
           TEEC_ERROR_BUSY, "release with attached worker");
    expect(f.worker.invoke(TA_CONFINFER_CMD_PARALLEL_PLATFORM_CHECK_WINDOW),
           TEEC_SUCCESS, "reserved window and overlapping mapping rejection");
    f.exchange(f.controller, 0, 0x11223344);
    f.exchange(f.worker, 0x11223344, 0x55667788);
    f.exchange(f.controller, 0x55667788, 0);
    handshake(f);
    expect(f.command(f.worker, confinfer_teec_parallel_platform_detach),
           TEEC_SUCCESS, "detach");
    f.exchange(f.worker, 0, 1, TEEC_ERROR_BAD_PARAMETERS);
    expect(f.command(f.worker, confinfer_teec_parallel_platform_detach),
           TEEC_ERROR_ACCESS_DENIED, "duplicate detach");
    f.attach();
    f.counters(f.controller, 0);
    expect(f.command(f.worker, confinfer_teec_parallel_platform_detach),
           TEEC_SUCCESS, "second detach");
    expect(f.command(f.controller, confinfer_teec_parallel_platform_release),
           TEEC_SUCCESS, "release");
    f.exchange(f.controller, 0, 1, TEEC_ERROR_BAD_PARAMETERS);
    expect(f.command(f.worker, confinfer_teec_parallel_platform_attach),
           TEEC_ERROR_ITEM_NOT_FOUND, "stale handle after release");
    f.finish();
}

void destroy_lifecycle(bool controller_first, bool panic, bool detach)
{
    Fixture f;
    f.init();
    f.attach();
    f.exchange(f.controller, 0, 123);
    Client& victim = controller_first ? f.controller : f.worker;
    if (panic)
        victim.panic();
    else
        victim.close();
    Client& survivor = controller_first ? f.worker : f.controller;
    f.counters(survivor, 0);
    f.exchange(survivor, 123, 456);
    if (controller_first && detach)
        expect(f.command(f.worker, confinfer_teec_parallel_platform_detach),
               TEEC_SUCCESS, "last detach after controller loss");
    else if (!controller_first)
        expect(f.command(f.controller, confinfer_teec_parallel_platform_release),
               TEEC_SUCCESS, "release after worker loss");
    f.finish();
}

void concurrent_destroy()
{
    Fixture f;
    f.init();
    f.attach();
    std::cout << "[platform] concurrent destroy: close both instances" << std::endl;
    {
        std::jthread first([&] { f.controller.close(); });
        std::jthread second([&] { f.worker.close(); });
    }
    std::cout << "[platform] concurrent destroy: both instances closed; "
                 "open observer" << std::endl;
    f.finish();
}

void capacity_lifecycle(uint64_t region_size)
{
    Fixture f;
    f.init(region_size, true);
    const uint64_t static_size = region_size / 2;
    f.freeze(static_size, region_size - static_size);
    f.attach();
    expect(f.command(f.worker, confinfer_teec_parallel_platform_detach),
           TEEC_SUCCESS, "capacity worker detach");
    expect(f.command(f.controller, confinfer_teec_parallel_platform_release),
           TEEC_SUCCESS, "capacity controller release");
    f.finish();
}

void malformed_capacity_requests()
{
    {
        Fixture f;
        f.init(8U * 1024U * 1024U, true);
        f.freeze(4U * 1024U * 1024U,
                 4U * 1024U * 1024U - CONFINFER_PLATFORM_PAGE_BYTES,
                 TEEC_ERROR_BAD_PARAMETERS);
        f.freeze(4U * 1024U * 1024U, 4U * 1024U * 1024U);
        expect(f.command(f.controller, confinfer_teec_parallel_platform_release),
               TEEC_SUCCESS, "release after malformed layout rejection");
        f.finish();
    }

    const uint64_t invalid_sizes[] = {
        CONFINFER_PLATFORM_MAX_REGION_BYTES + CONFINFER_PLATFORM_PAGE_BYTES,
        8U * 1024U * 1024U - 1U,
    };
    for (const uint64_t invalid_size : invalid_sizes) {
        Client controller;
        trustspan_mem_info memory{};
        int fd = -1;
        bool prepared = false;

        controller.open();
        fd = ::open("/dev/trustspan_mem_test", O_RDWR | O_CLOEXEC);
        require(fd >= 0, "cannot open TrustSpan driver for rejection probe");
        memory.size = CONFINFER_PLATFORM_MAX_REGION_BYTES;
        require(::ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_ALLOC, &memory) == 0,
                "cannot allocate rejection probe region");
        require(::ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_PREPARE_SECURE) == 0,
                "cannot prepare rejection probe region");
        prepared = true;

        confinfer_parallel_platform_create_req_t req{};
        confinfer_parallel_platform_rsp_t rsp{};
        uint32_t origin = 0;
        req.version = CONFINFER_PROTOCOL_VERSION;
        req.phys_addr = memory.phys_addr;
        req.region_size = invalid_size;
        expect(confinfer_teec_parallel_platform_create(
                   &controller.value, &req, &rsp, &origin),
               TEEC_ERROR_BAD_PARAMETERS, "reject invalid capacity request");

        require(::ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_CANCEL_SECURE) == 0,
                "cannot cancel rejected secure handoff");
        prepared = false;
        require(::ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_FREE) == 0,
                "cannot free rejected capacity request");
        ::close(fd);
        fd = -1;
        controller.close();
        (void)prepared;
    }
}

} // namespace

void run_parallel_platform_tests()
{
    /*
        controller_first：true 先销毁 controller，false 先销毁 worker。
        panic：true 使用 TA panic 异常销毁，false 正常关闭 session。
        detach：controller 先消失后，worker 是否通过显式 DETACH 完成最后清理。
    */
    struct Case { const char *name; void (*run)(); };
    const Case cases[] = {
        { "normal_lifecycle", normal_lifecycle },
        { "worker_close", [] { destroy_lifecycle(false, false, false); } },
        { "worker_panic", [] { destroy_lifecycle(false, true, false); } },
        { "controller_close_last_detach", [] { destroy_lifecycle(true, false, true); } },
        { "controller_panic_last_detach", [] { destroy_lifecycle(true, true, true); } },
        { "controller_close_last_destroy", [] { destroy_lifecycle(true, false, false); } },
        // { "concurrent_destroy", concurrent_destroy },
    };
    for (const auto& test : cases) {
        std::cout << "[platform] case=" << test.name << " begin" << std::endl;
        test.run();
        std::cout << "[platform] case=" << test.name
                  << " passed protect=1 unprotect=1" << std::endl;
    }
    std::cout << "[platform] stage 5.0 platform probe passed" << std::endl;
}

void run_parallel_platform_concurrent_destroy_test()
{
    std::cout << "[platform] case=concurrent_destroy begin" << std::endl;
    concurrent_destroy();
    std::cout << "[platform] case=concurrent_destroy passed protect=1 unprotect=1"
              << std::endl;
}

void run_large_model_image_capacity_tests()
{
    constexpr uint64_t mib = 1024U * 1024U;
    const uint64_t sizes[] = { 8U * mib, 32U * mib, 64U * mib,
                               96U * mib, 128U * mib };

    for (const uint64_t size : sizes) {
        std::cout << "[capacity] region_mib=" << size / mib << " begin"
                  << std::endl;
        capacity_lifecycle(size);
        std::cout << "[capacity] region_mib=" << size / mib
                  << " passed map/protect/freeze/attach/release"
                  << std::endl;
    }
    std::cout << "[capacity] repeat region_mib=128 begin" << std::endl;
    capacity_lifecycle(CONFINFER_PLATFORM_MAX_REGION_BYTES);
    malformed_capacity_requests();
    std::cout << "[capacity] trusted boundary rejection passed" << std::endl;
    std::cout << "[capacity] stage 5.6 capacity baseline passed" << std::endl;
}

} // namespace confinfer_demo
