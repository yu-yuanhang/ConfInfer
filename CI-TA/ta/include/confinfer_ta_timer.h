#ifndef CONFINFER_TA_TIMER_H
#define CONFINFER_TA_TIMER_H

#include <tee_internal_api.h>

#include <stdint.h>

#ifndef CONFINFER_TA_ENABLE_TIMING
#define CONFINFER_TA_ENABLE_TIMING 0
#endif

#ifndef CONFINFER_TA_ENABLE_UNIT_TIMING
#define CONFINFER_TA_ENABLE_UNIT_TIMING 0
#endif

typedef struct {
    TEE_Time begin;
} confinfer_ta_timer_t;

void confinfer_ta_timer_start(confinfer_ta_timer_t *timer);
/* TEE_GetSystemTime exposes millisecond resolution, so TA logs must not claim us. */
uint64_t confinfer_ta_timer_elapsed_ms(const confinfer_ta_timer_t *timer);

#endif
