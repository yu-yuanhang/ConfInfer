#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <backend/confinfer_mask_backend.h>
void xnn_xx_fill_ukernel__neon_u64(size_t,size_t,void*,size_t,uint32_t);
int main(void) {
    uint32_t actual[272],expected[272];unsigned checks=0;
    for (unsigned pattern = 0; pattern < 2; ++pattern) {
        const float value = pattern ? -__builtin_inff() : 0.0f;
        const uint32_t bits = pattern ? 0xff800000U : 0U;
        for (size_t offset = 0; offset < 4; ++offset) {
            for (size_t count = 0; count <= 257; ++count) {
                for (size_t i = 0; i < 272; ++i) actual[i] = expected[i] = 0x3f012345U;
                ta_fill_fp32_neon((float*)(actual + offset), count, value);
                if (count)
                    xnn_xx_fill_ukernel__neon_u64(1, count * 4, expected + offset, count * 4, bits);
                if (memcmp(actual, expected, sizeof(actual))) {
                    fprintf(stderr, "fill mismatch pattern=%u offset=%zu count=%zu\n", pattern, offset, count);
                    return 1;
                }
                ++checks;
            }
        }
    }
    printf("[mask-fill-source] %u ARM NEON source comparisons passed\n",checks);
    return 0;
}
