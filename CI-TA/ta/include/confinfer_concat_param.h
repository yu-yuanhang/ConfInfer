#ifndef CONFINFER_CONCAT_PARAM_H
#define CONFINFER_CONCAT_PARAM_H
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
/* XNNPACK copy_nc_x32: 16 KiB per contiguous tile. */
#define CONFINFER_COPY_X32_TILE 4096U

typedef struct { int32_t axis; uint32_t parameter_first; } confinfer_concat_param_attr_t;
typedef struct {
    uint32_t axis, outer, input_row, parameter_row, input_count, parameter_count, output_count, tasks, tile;
} confinfer_concat_param_plan_t;
/* Reference: XNNPACK concatenate and unary-elementwise-nc copy_nc_x32. */
static inline bool confinfer_plan_concat_param(uint32_t rank, const uint32_t *a,
    const uint32_t *p, int32_t axis, confinfer_concat_param_plan_t *plan)
{
    if (!rank || rank > 6 || !a || !p || !plan) return false;
    if (axis < 0) axis += (int32_t)rank;
    if (axis < 0 || axis >= (int32_t)rank) return false;
    uint64_t ac = 1, pc = 1;
    uint32_t outer = 1, inner = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        if (!a[i] || !p[i] || (i != (uint32_t)axis && a[i] != p[i]) ||
            a[i] > UINT32_MAX / 4 / ac || p[i] > UINT32_MAX / 4 / pc) return false;
        ac *= a[i]; pc *= p[i];
    }
    if (ac + pc > UINT32_MAX / 4) return false;
    for (uint32_t i = 0; i < (uint32_t)axis; ++i) outer *= a[i];
    for (uint32_t i = (uint32_t)axis + 1; i < rank; ++i) inner *= a[i];
    plan->axis = (uint32_t)axis; plan->outer = outer;
    plan->input_row = a[axis] * inner; plan->parameter_row = p[axis] * inner;
    plan->input_count = (uint32_t)ac; plan->parameter_count = (uint32_t)pc;
    plan->output_count = (uint32_t)(ac + pc);
    const uint32_t row = plan->input_row > plan->parameter_row ? plan->input_row : plan->parameter_row;
    plan->tasks = outer == 1 ? plan->output_count : outer;
    plan->tile = outer == 1 ? CONFINFER_COPY_X32_TILE : (CONFINFER_COPY_X32_TILE + row - 1) / row;
    return true;
}
static inline void confinfer_copy_concat_param(const confinfer_concat_param_plan_t *p,
    bool parameter_first, const float *input, const float *parameter, float *output,
    uint32_t begin, uint32_t count)
{
    const float *first = parameter_first ? parameter : input;
    const float *second = parameter_first ? input : parameter;
    const uint32_t n1 = parameter_first ? p->parameter_row : p->input_row;
    const uint32_t n2 = parameter_first ? p->input_row : p->parameter_row;
    if (p->outer == 1) {
        const uint32_t end = begin + count;
        if (begin < n1) {
            const uint32_t stop = end < n1 ? end : n1;
            memcpy(output + begin, first + begin, (size_t)(stop - begin) * 4);
            begin = stop;
        }
        if (begin < end) memcpy(output + begin, second + begin - n1, (size_t)(end - begin) * 4);
    } else {
        for (uint32_t i = begin; i < begin + count; ++i) {
            memcpy(output + (size_t)i * (n1+n2), first + (size_t)i*n1, (size_t)n1*4);
            memcpy(output + (size_t)i * (n1+n2) + n1, second + (size_t)i*n2, (size_t)n2*4);
        }
    }
}
#endif
