#include <confinfer_ta_timer.h>

void confinfer_ta_timer_start(confinfer_ta_timer_t *timer)
{
    if (!timer) {
        return;
    }
    TEE_GetSystemTime(&timer->begin);
}

uint64_t confinfer_ta_timer_elapsed_ms(const confinfer_ta_timer_t *timer)
{
    TEE_Time end = { 0 };
    uint64_t begin_ms = 0;
    uint64_t end_ms = 0;

    if (!timer) {
        return 0;
    }
    TEE_GetSystemTime(&end);
    begin_ms = (uint64_t)timer->begin.seconds * 1000U + timer->begin.millis;
    end_ms = (uint64_t)end.seconds * 1000U + end.millis;
    return end_ms >= begin_ms ? end_ms - begin_ms : 0;
}
