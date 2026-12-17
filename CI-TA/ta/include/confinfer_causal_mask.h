#ifndef CONFINFER_CAUSAL_MASK_H
#define CONFINFER_CAUSAL_MASK_H
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
static inline bool confinfer_causal_mask_shape(uint32_t rank, const uint32_t *x,
    uint32_t pr, const uint32_t *p, uint32_t lr, const uint32_t *l, uint32_t *rows)
{
    if (!x || !p || !l || !rows || rank != 3 || pr != 1 || lr != 1 ||
        !x[0] || !x[1] || !x[2] || x[2] > INT32_MAX || p[0] != x[1] || l[0] != 1)
        return false;
    const uint64_t n = (uint64_t)x[0] * x[1];
    if (n > UINT32_MAX / 4U / x[2]) return false;
    *rows = (uint32_t)n;
    return true;
}
static inline bool confinfer_causal_mask_prefix(int32_t position, int32_t valid,
    uint32_t capacity, uint32_t *keep)
{
    if (position < 0 || (uint32_t)position >= capacity || valid <= 0 ||
        (uint32_t)valid > capacity) return false;
    *keep = (uint32_t)position + 1U;
    if (*keep > (uint32_t)valid) *keep = (uint32_t)valid;
    return true;
}
static inline bool confinfer_causal_mask_reference(const float *x, const int32_t *positions,
    int32_t valid, float *y, uint32_t queries, uint32_t capacity, uint32_t begin, uint32_t count)
{
    for (uint32_t row = begin; row < begin + count; ++row) {
        uint32_t keep;
        if (!confinfer_causal_mask_prefix(positions[row % queries], valid, capacity, &keep)) return false;
        for (uint32_t j = 0; j < capacity; ++j)
            y[(size_t)row*capacity+j] = j < keep ? x[(size_t)row*capacity+j] : -__builtin_inff();
    }
    return true;
}
#endif
