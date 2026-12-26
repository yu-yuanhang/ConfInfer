#ifndef CONFINFER_TRANSPOSE_H
#define CONFINFER_TRANSPOSE_H
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#define CONFINFER_TRANSPOSE_DIMS 6U
#define CONFINFER_TRANSPOSE_X32_TILE 32U

/* NCHW -> NHWC is a batch of C by HW transposes. */
static inline uint32_t confinfer_x32_blocks(uint32_t length)
{
    return length / CONFINFER_TRANSPOSE_X32_TILE +
           (length % CONFINFER_TRANSPOSE_X32_TILE != 0);
}

enum confinfer_transpose_path {
    CONFINFER_TRANSPOSE_COPY = 0,
    CONFINFER_TRANSPOSE_X32 = 1,
    CONFINFER_TRANSPOSE_BLOCKS = 2,
};
typedef struct {
    uint32_t rank, element_bytes, path, task_count;
    uint32_t range[6], input_stride[6], output_stride[6], tile[2];
} confinfer_transpose_plan_t;
typedef struct {
    uint32_t perm[6];
    confinfer_transpose_plan_t plan;
} confinfer_transpose_attr_t;

/* Reference: XNNPACK normalize_transpose_permutation and reshape_transpose_nd. */
static inline bool confinfer_plan_transpose(uint32_t rank, const uint32_t *dims,
    const uint32_t *perm, confinfer_transpose_plan_t *plan)
{
    uint32_t shape[6] = {0}, order[6] = {0}, in[6] = {0}, out[6] = {0};
    uint32_t seen = 0, n = rank;
    uint64_t bytes = 4;
    if (!dims || !perm || !plan || !rank || rank > 6) return false;
    memset(plan, 0, sizeof(*plan));
    for (uint32_t i = 0; i < rank; ++i) {
        if (!dims[i] || perm[i] >= rank || (seen & (1U << perm[i]))) return false;
        seen |= 1U << perm[i];
        bytes *= dims[i];
        if (bytes > UINT32_MAX) return false;
        shape[i] = dims[i]; order[i] = perm[i];
    }
    for (uint32_t i = 0; i < n;) {
        uint32_t pos = 0, previous = 0;
        while (order[pos] != i) ++pos;
        if (i) while (order[previous] != i - 1) ++previous;
        if (shape[i] == 1 || (i && pos == previous + 1)) {
            if (i) shape[i - 1] *= shape[i];
            for (uint32_t j = i; j + 1 < n; ++j) shape[j] = shape[j + 1];
            for (uint32_t j = pos; j + 1 < n; ++j) order[j] = order[j + 1];
            --n;
            for (uint32_t j = 0; j < n; ++j) if (order[j] > i) --order[j];
            if (i) --i;
        } else ++i;
    }
    uint32_t element_bytes = 4;
    if (!n) { n = 1; shape[0] = 1; order[0] = 0; }
    if (order[n - 1] == n - 1) {
        element_bytes *= shape[n - 1];
        if (n > 1) --n; else shape[0] = 1;
    }
    in[n - 1] = out[n - 1] = element_bytes;
    for (uint32_t i = n - 1; i > 0; --i) {
        in[i - 1] = in[i] * shape[i];
        out[i - 1] = out[i] * shape[order[i]];
    }
    plan->path = n == 1 ? CONFINFER_TRANSPOSE_COPY :
        element_bytes == 4 ? CONFINFER_TRANSPOSE_X32 : CONFINFER_TRANSPOSE_BLOCKS;
    for (uint32_t i = 0; i + 2 < n; ++i) {
        if (order[i] == n - 1) {
            uint32_t t = order[i]; order[i] = order[n - 2]; order[n - 2] = t;
            t = out[i]; out[i] = out[n - 2]; out[n - 2] = t;
            break;
        }
    }
    plan->rank = n; plan->element_bytes = element_bytes;
    for (uint32_t i = 0; i < n; ++i) {
        plan->range[i] = shape[order[i]];
        plan->input_stride[i] = in[order[i]];
        plan->output_stride[i] = out[i];
    }
    plan->tile[0] = plan->tile[1] = 1;
    if (plan->path == CONFINFER_TRANSPOSE_X32) {
        plan->tile[0] = plan->tile[1] = CONFINFER_TRANSPOSE_X32_TILE;
    } else if (n > 1) {
        uint32_t target = 65536U / element_bytes;
        if (!target) target = 1;
        uint32_t side = 1;
        while ((side + 1) * (side + 1) <= target) ++side;
        if (side > plan->range[n - 1]) side = plan->range[n - 1];
        plan->tile[1] = side;
        plan->tile[0] = target / side;
        if (plan->tile[0] > plan->range[n - 2]) plan->tile[0] = plan->range[n - 2];
    }
    uint64_t tasks = 1;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t tile = n > 1 && i >= n - 2 ? plan->tile[i - (n - 2)] : 1;
        tasks *= (plan->range[i] - 1) / tile + 1;
    }
    if (tasks > UINT32_MAX) return false;
    plan->task_count = (uint32_t)tasks;
    return true;
}
#endif
