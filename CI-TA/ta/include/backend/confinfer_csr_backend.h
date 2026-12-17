#ifndef CONFINFER_CSR_BACKEND_H
#define CONFINFER_CSR_BACKEND_H
#include <backend/confinfer_ta_backend_common.h>
TEE_Result ta_validate_csr_partition(ta_model_t*,ta_partition_t*);
TEE_Result ta_prepare_csr(ta_model_t*,ta_partition_t*,const confinfer_model_image_transform_t*);
TEE_Result ta_execute_csr(ta_layer_exec_ctx_t*,const uint8_t*,uint32_t,uint32_t);
struct confinfer_spmm_minmax {struct {float min,max;} scalar;};
void confinfer_spmm(size_t,size_t,const float*,const float*,const int32_t*,const uint32_t*,float*,size_t,const struct confinfer_spmm_minmax*);
#endif
