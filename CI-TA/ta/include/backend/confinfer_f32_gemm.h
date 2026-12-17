#ifndef CONFINFER_F32_GEMM_H
#define CONFINFER_F32_GEMM_H

#include <stddef.h>

struct confinfer_f32_gemm_minmax_params {
    struct {
        float min;
        float max;
    } scalar;
};

void confinfer_f32_gemm_minmax_ukernel_1x8__asm_aarch64_neonfma_cortex_a75_prfm(
    size_t mr, size_t nc, size_t kc, const float *a, size_t a_stride,
    const float *w, float *c, size_t cm_stride, size_t cn_stride,
    const struct confinfer_f32_gemm_minmax_params *params);
void confinfer_f32_gemm_minmax_ukernel_4x8__asm_aarch64_neonfma_cortex_a75_prfm(
    size_t mr, size_t nc, size_t kc, const float *a, size_t a_stride,
    const float *w, float *c, size_t cm_stride, size_t cn_stride,
    const struct confinfer_f32_gemm_minmax_params *params);

#endif
