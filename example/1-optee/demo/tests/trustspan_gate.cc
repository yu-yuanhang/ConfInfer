// Standalone TrustSpan validation: no ConfInfer runtime or CI-TA commands.
#include <tee_client_api.h>
#include <trustspan_mem_test.h>
#include "../../../../../TrustSpan/tests/tzasc_stress/ta/include/tzasc_stress.h"
#include <fcntl.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdio>
#include <stdexcept>

namespace confinfer_demo {
void run_trustspan_gate_validation()
{
    cpu_set_t previous, selected;
    if (sched_getaffinity(0, sizeof(previous), &previous))
        throw std::runtime_error("get CPU affinity");
    CPU_ZERO(&selected); CPU_SET(0, &selected);
    if (sched_setaffinity(0, sizeof(selected), &selected))
        throw std::runtime_error("pin controller CPU0");
    int fd = -1;
    bool initialized = false, opened = false, allocated = false, uncertain = false;
    TEEC_Context context{};
    TEEC_Session session{};
    volatile uint32_t *mapping = nullptr;
    trustspan_mem_info info{};
    info.size = 4096;
    auto require = [](bool ok, const char *stage) {
        if (!ok) throw std::runtime_error(stage);
    };
    auto command = [&](uint32_t cmd, TEEC_Operation *op) {
        uint32_t origin = 0;
        TEEC_Result result = TEEC_InvokeCommand(&session, cmd, op, &origin);
        if (result) std::fprintf(stderr, "gate test cmd=%u result=%#x origin=%u\n", cmd, result, origin);
        require(result == TEEC_SUCCESS, "standalone TA command failed");
    };
    auto cleanup = [&]() {
        if (mapping) munmap((void *)mapping, info.size);
        if (opened) TEEC_CloseSession(&session);
        if (initialized) TEEC_FinalizeContext(&context);
        if (uncertain)
            std::fprintf(stderr, "ownership unconfirmed: allocation retained, restart test instance\n");
        else if (allocated && ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_FREE))
            std::fprintf(stderr, "allocation release failed\n");
        if (fd >= 0) close(fd);
        sched_setaffinity(0, sizeof(previous), &previous);
    };
    try {
        std::printf("[190] controller=CPU0 test_threads=1 online_cpus=%ld Linux/OP-TEE active; not isolated single-core firmware\n", sysconf(_SC_NPROCESSORS_ONLN));
        fd = open("/dev/trustspan_mem_test", O_RDWR);
        require(fd >= 0, "open TrustSpan allocator");
        require(TEEC_InitializeContext(nullptr, &context) == TEEC_SUCCESS, "initialize TEEC");
        initialized = true;
        const TEEC_UUID uuid = TZASC_STRESS_UUID;
        uint32_t origin = 0;
        require(TEEC_OpenSession(&context, &session, &uuid, TEEC_LOGIN_PUBLIC,
                                nullptr, nullptr, &origin) == TEEC_SUCCESS,
                "open independent tzasc_stress TA (deploy it first)");
        opened = true;
        require(ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_ALLOC, &info) == 0, "allocate target");
        allocated = true;
        std::printf("[190] target=%#llx bytes=%llu; TZC protection granularity remains whole pool\n",
                    (unsigned long long)info.phys_addr, (unsigned long long)info.size);
        for (unsigned round = 0; round < 3; ++round) {
            void *p = mmap(nullptr, info.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            require(p != MAP_FAILED, "map REE target");
            mapping = static_cast<volatile uint32_t *>(p);
            for (size_t i = 0; i < info.size / 4; ++i) mapping[i] = (0x13579bdfU ^ round) ^ uint32_t(i);
            require(munmap((void *)mapping, info.size) == 0, "unmap before handover");
            mapping = nullptr;
            require(ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_PREPARE_SECURE) == 0, "prepare target");
            uncertain = true;
            TEEC_Operation op{};
            op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_VALUE_INPUT, TEEC_NONE, TEEC_NONE);
            op.params[0].value.a = info.phys_addr >> 32;
            op.params[0].value.b = info.phys_addr;
            op.params[1].value.b = info.size;
            std::printf("[190] round=%u protect entering\n", round); std::fflush(stdout);
            command(STRESS_PROTECT, &op);
            require(ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_MARK_PROTECTED) == 0, "mark protected");
            op = {};
            op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INOUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
            op.params[0].value.a = 0x13579bdfU ^ round;
            command(STRESS_VERIFY_CLEAR, &op);
            require(op.params[0].value.b == info.size / 4, "secure full-range word count");
            std::printf("[190] round=%u TEE input/write/clear verified words=%u before release\n",
                        round, op.params[0].value.b);
            command(STRESS_RELEASE, nullptr);
            require(ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_RELEASE_SECURE) == 0, "return target");
            uncertain = false;
            p = mmap(nullptr, info.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            require(p != MAP_FAILED, "remap returned target");
            mapping = static_cast<volatile uint32_t *>(p);
            for (size_t i = 0; i < info.size / 4; ++i)
                require(mapping[i] == 0, "returned zero mismatch");
            require(munmap((void *)mapping, info.size) == 0, "unmap returned target");
            mapping = nullptr;
            std::printf("[190] round=%u exact TEE read/write/clear and REE zero check passed\n", round);
        }
        require(ioctl(fd, TRUSTSPAN_MEM_TEST_IOC_FREE) == 0, "free target");
        allocated = false;
    } catch (...) { cleanup(); throw; }
    cleanup();
    std::puts("[190] passed: lifecycle/readback only; gate confirmation requires matching BL31 UART records");
}
}
