#ifndef CONFINFER_TA_CONFIG_H
#define CONFINFER_TA_CONFIG_H

/*
 * Number of consecutive tiles claimed by one atomic cursor operation.
 * Keep 1 for fine-grained XNNPACK-style dynamic balancing. Larger values are
 * intended for scheduling experiments and may hurt uneven workloads.
 */
#ifndef CONFINFER_PARALLEL_CURSOR_CLAIM_TILES
#define CONFINFER_PARALLEL_CURSOR_CLAIM_TILES 1U
#endif

#if CONFINFER_PARALLEL_CURSOR_CLAIM_TILES < 1 || \
    CONFINFER_PARALLEL_CURSOR_CLAIM_TILES > 64
#error "CONFINFER_PARALLEL_CURSOR_CLAIM_TILES must be in [1, 64]"
#endif

#endif
