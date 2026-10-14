#ifndef CONFINFER_TA_SPAN_CLIENT_H
#define CONFINFER_TA_SPAN_CLIENT_H

#include <stdbool.h>
#include <stdint.h>

#include <tee_internal_api.h>

/*
 * Span PTA is a platform service. Keep its GP session and value-parameter
 * encoding here so command handlers only own ConfInfer lifecycle decisions.
 */
TEE_Result confinfer_span_invoke(uint32_t command, uint32_t param_types,
                                 TEE_Param params[TEE_NUM_PARAMS]);

TEE_Result confinfer_span_create_model_image(uint64_t phys_addr,
                                             uint64_t region_size,
                                             uint64_t *ta_vaddr,
                                             uint32_t *span_handle,
                                             bool *region_released);
TEE_Result confinfer_span_freeze_model_layout(uint32_t span_handle,
                                              uint64_t static_span_size,
                                              uint64_t runtime_span_offset,
                                              uint64_t runtime_span_size);
TEE_Result confinfer_span_release_model_image(uint32_t span_handle);
TEE_Result confinfer_span_attach_model_image(uint32_t span_handle,
                                             uint64_t *ta_vaddr,
                                             uint64_t *mapped_size);
TEE_Result confinfer_span_detach_model_image(uint32_t span_handle);

#endif /* CONFINFER_TA_SPAN_CLIENT_H */
