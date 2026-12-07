#!/usr/bin/env python3
"""Software ordering/failure oracle; NOT a TZC hardware model. Run from FVP root."""
from pathlib import Path
import subprocess
out = Path('CI/TrustSpan/权限切换问题验证/runs/20261123-gatekeeper')
source = Path('trusted-firmware-a/plat/arm/common/span/span_tzc.c').read_text()
a = source.index('#ifndef SPAN_TZC_GATEKEEPER')
b = source.index('/* ###########################################################################\n * End ConfInfer modification: SYS-014', a)
body = source[a:b]
pre = r'''
#include <stdint.h>
#include <stdbool.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#define PLAT_ARM_TZC_BASE 0U
#define BUILD_CONFIG_OFF 0U
#define BUILD_CONFIG_NF_SHIFT 24U
#define BUILD_CONFIG_NF_MASK 3U
#define GATE_KEEPER_OFF 8U
#define GATE_KEEPER_OS_SHIFT 16U
#define TRUSTSPAN_TZC_DYNAMIC_REGION4 4U
#define TZC_400_REGION_SIZE 32U
#define TZC_REGION_S_RDWR 3U
#define ARM_TZC_NS_DRAM_S_ACCESS 0U
#define TZC_REGION_ATTR_SEC_SHIFT 30U
#define PLAT_ARM_TZC_FILTERS 1U
#define TZC_REGION_ATTR_F_EN_SHIFT 0U
#define PLAT_ARM_TZC_NS_DEV_ACCESS 0x83038303U
static uint32_t region[6], request, status, tick, writes, closes;
static bool refuse_close, corrupt;
static uint64_t read_cntpct_el0(void) { return tick++; }
static uint64_t read_cntfrq_el0(void) { return 100; }
static void dsbsy(void) {}
static uint64_t daif;
#define DISABLE_ALL_EXCEPTIONS 15U
static uint64_t read_daif(void) { return daif; }
static void write_daif(uint64_t value) { daif = value; }
static void write_daifset(unsigned value) { daif |= value << 6; }
static void isb(void) {}
static void wfe(void) { assert(!"unexpected unrecoverable fault"); }
#define NOTICE(...) do { assert(status == request); } while (0)
static uint32_t mmio_read_32(uintptr_t address) {
    if (address == 0) return 3U << 24; /* four implemented filters */
    if (address == 8) return request | status << 16;
    assert(address >= 0x180 && address <= 0x194);
    return region[(address - 0x180) / 4];
}
static void mmio_write_32(uintptr_t address, uint32_t value) {
    if (address == 8) {
        request = value;
        if (!value) ++closes;
        if (!refuse_close || value) status = value;
        return;
    }
    assert(status == 0 && request == 0 && daif == 0x3c0); /* never update under open gate */
    assert(address == 0x190 || address == 0x194);
    ++writes;
    if (corrupt) { corrupt = false; return; } /* one lost write, rollback works */
    region[(address - 0x180) / 4] = value;
}
'''
post = r'''
static void reset(void) {
    uint32_t original[6] = {0xe0000000, 0, 0xe7ffffff, 0, 1, 0x83038303};
    memcpy(region, original, sizeof(region));
    memset((void *)&span_gate_trace, 0, sizeof(span_gate_trace));
    span_original_valid = false;
    request = status = 5; /* restore exact subset, not all four */
    tick = writes = closes = 0;
    refuse_close = corrupt = false;
}
int main(void) {
    reset();
    uint32_t original[6]; memcpy(original, region, sizeof(region));
    assert(span_gate_set_access(true) == 0);
    assert(closes == 2 && writes == 2 && status == 5);
    assert(span_gate_trace.mask == 15 && span_original_valid);
    assert(span_gate_set_access(false) == 0);
    assert(!memcmp(region, original, sizeof(region)) && status == 5);
    assert(!span_original_valid && daif == 0);
    reset(); refuse_close = true;
    assert(span_gate_set_access(true) == -1);
    assert(writes == 0 && status == 5);
    reset(); corrupt = true;
    assert(span_gate_set_access(true) == -1);
    assert(!memcmp(region, original, sizeof(region)) && status == 5);
    assert(!span_original_valid && daif == 0);
    puts("passed: closed-only writes, no-write roundtrip, exact gate/rule restore, close timeout, write mismatch rollback");
}
'''
(out / 'gate-oracle.c').write_text(pre + body + post)
subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', str(out / 'gate-oracle.c'), '-o', str(out / 'gate-oracle')], check=True)
result = subprocess.run([str(out / 'gate-oracle')], check=True, text=True, capture_output=True)
(out / 'gate-oracle.log').write_text(result.stdout)
print(result.stdout, end='')
