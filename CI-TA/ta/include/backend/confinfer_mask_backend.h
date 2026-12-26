#ifndef CONFINFER_MASK_BACKEND_H
#define CONFINFER_MASK_BACKEND_H
#include <stddef.h>
void ta_fill_fp32_neon(float *output, size_t count, float value);
#endif
