#ifndef CONFINFER_ROPE_H
#define CONFINFER_ROPE_H
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
/* x: [tokens, heads, width]; coefficients: [tokens, rotary] (cos half, sin half). */
static inline bool confinfer_rope_shape(uint32_t rank, const uint32_t *x,
    uint32_t cr, const uint32_t *c, uint32_t *rows)
{
    if (rank != 3 || cr != 2 || !x || !c || !rows ||
        !x[0] || !x[1] || !x[2] || c[0] != x[0] ||
        !c[1] || (c[1] & 1U) || c[1] > x[2]) return false;
    const uint64_t n = (uint64_t)x[0] * x[1];
    if (n > UINT32_MAX / 4U / x[2]) return false;
    *rows = (uint32_t)n;
    return true;
}
/* 参考 XNNPACK f32-vcmul scalar；NeoX rotate_pairs 的半区配对。 */
static inline void confinfer_rope_reference(const float *x, const float *c,
    float *y, uint32_t heads, uint32_t width, uint32_t rotary,
    uint32_t begin, uint32_t count)
{
    const uint32_t half = rotary / 2;
    for (uint32_t row = begin; row < begin + count; ++row) {
        const float *a = x + (size_t)row * width;
        const float *b = c + (size_t)(row / heads) * rotary;
        float *o = y + (size_t)row * width;
        for (uint32_t i = 0; i < half; ++i) {
            o[i] = a[i] * b[i] - a[i + half] * b[i + half];
            o[i + half] = a[i] * b[i + half] + a[i + half] * b[i];
        }
        for (uint32_t i = rotary; i < width; ++i) o[i] = a[i];
    }
}
#endif
