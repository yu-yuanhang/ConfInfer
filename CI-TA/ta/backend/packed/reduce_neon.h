#ifndef CONFINFER_REDUCE_NEON_H
#define CONFINFER_REDUCE_NEON_H

#include <arm_neon.h>
#include <stdint.h>

/* Reference: XNNPACK f32-rmax neon-u16-acc4. */
static inline float ta_reduce_max_u16(const float *x, uint32_t channels, float max_value)
{
    uint32_t c = 0;
    float32x4_t vmax0 = vdupq_n_f32(max_value);
    float32x4_t vmax1 = vmax0, vmax2 = vmax0, vmax3 = vmax0;
    for (; c + 16U <= channels; c += 16U) {
        vmax0 = vmaxq_f32(vmax0, vld1q_f32(x + c));
        vmax1 = vmaxq_f32(vmax1, vld1q_f32(x + c + 4U));
        vmax2 = vmaxq_f32(vmax2, vld1q_f32(x + c + 8U));
        vmax3 = vmaxq_f32(vmax3, vld1q_f32(x + c + 12U));
    }
    vmax0 = vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3));
    for (; c + 4U <= channels; c += 4U)
        vmax0 = vmaxq_f32(vmax0, vld1q_f32(x + c));
    max_value = vmaxvq_f32(vmax0);
    for (; c < channels; ++c)
        if (x[c] > max_value) max_value = x[c];
    return max_value;
}

/* Reference: XNNPACK LayerNorm graph, f32-rsum neon-u16-acc4 and vsqrdiffc. */
static inline __attribute__((always_inline)) float32x4_t ta_reduce_load4(
    const float *src, float32x4_t mean, int squared_difference)
{
    float32x4_t value = vld1q_f32(src);
    if (squared_difference) {
        value = vsubq_f32(value, mean);
        value = vmulq_f32(value, value);
    }
    return value;
}

static inline __attribute__((always_inline)) float ta_reduce_sum_u16(
    const float *src, uint32_t count, float mean, int squared_difference)
{
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const float32x4_t center = vdupq_n_f32(mean);
    uint32_t i = 0U;
    for (; count - i >= 16U; i += 16U) {
        acc0 = vaddq_f32(acc0, ta_reduce_load4(src + i + 0U, center, squared_difference));
        acc1 = vaddq_f32(acc1, ta_reduce_load4(src + i + 4U, center, squared_difference));
        acc2 = vaddq_f32(acc2, ta_reduce_load4(src + i + 8U, center, squared_difference));
        acc3 = vaddq_f32(acc3, ta_reduce_load4(src + i + 12U, center, squared_difference));
    }
    if (count - i >= 4U) {
        acc0 = vaddq_f32(acc0, ta_reduce_load4(src + i, center, squared_difference));
        i += 4U;
    }
    if (count - i >= 4U) {
        acc1 = vaddq_f32(acc1, ta_reduce_load4(src + i, center, squared_difference));
        i += 4U;
    }
    if (count - i >= 4U) {
        acc2 = vaddq_f32(acc2, ta_reduce_load4(src + i, center, squared_difference));
        i += 4U;
    }
    const float32x4_t total = vaddq_f32(vaddq_f32(acc0, acc2), vaddq_f32(acc1, acc3));
    float32x2_t result = vadd_f32(vget_low_f32(total), vget_high_f32(total));
    if (count - i >= 2U) {
        float32x2_t value = vld1_f32(src + i);
        if (squared_difference) {
            value = vsub_f32(value, vget_low_f32(center));
            value = vmul_f32(value, value);
        }
        result = vadd_f32(result, value);
        i += 2U;
    }
    result = vpadd_f32(result, result);
    if (i < count) {
        float value = src[i];
        if (squared_difference) {
            value -= mean;
            value *= value;
        }
        result = vadd_f32(result, vdup_n_f32(value));
    }
    return vget_lane_f32(result, 0);
}

#endif
