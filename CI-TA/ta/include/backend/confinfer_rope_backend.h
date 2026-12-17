#ifndef CONFINFER_ROPE_BACKEND_H
#define CONFINFER_ROPE_BACKEND_H
#include <stddef.h>
void ta_rope_cmul_neon(size_t batch, const float *a, const float *b, float *output);
#endif
