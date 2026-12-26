#include <confinfer_causal_mask.h>
#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>
#include <backend/confinfer_mask_backend.h>
#include <string.h>
static bool mask_disjoint(const ta_data_t *a, const ta_data_t *b)
{
    return (uintptr_t)a->ptr + a->byte_size <= (uintptr_t)b->ptr ||
           (uintptr_t)b->ptr + b->byte_size <= (uintptr_t)a->ptr;
}
TEE_Result ta_execute_causal_mask(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count, bool optimized)
{
    if (!ctx || ta_backend_require_layer_io(ctx,3,1) != TEE_SUCCESS ||
        ctx->layer->attr.size || ctx->layer->param_ref_count) return TEE_ERROR_BAD_PARAMETERS;
    ta_value_t *in=ta_backend_input(ctx,0), *pos=ta_backend_input(ctx,1),
        *len=ta_backend_input(ctx,2), *out=ta_backend_output(ctx,0);
    if (!in || !pos || !len || !out) return TEE_ERROR_BAD_PARAMETERS;
    const ta_data_t *x=&in->data, *p=&pos->data, *l=&len->data, *y=&out->data;
    uint32_t rows=0;
    if (!x->ptr || !p->ptr || !l->ptr || !y->ptr || x->dtype!=CONFINFER_DTYPE_FP32 ||
        p->dtype!=CONFINFER_DTYPE_INT32 || l->dtype!=CONFINFER_DTYPE_INT32 || y->dtype!=CONFINFER_DTYPE_FP32 ||
        x->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || p->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        l->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || y->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        !confinfer_causal_mask_shape(x->shape.ndim,x->shape.dims,p->shape.ndim,p->shape.dims,l->shape.ndim,l->shape.dims,&rows) ||
        x->shape.elem_count!=(uint64_t)rows*x->shape.dims[2] || x->byte_size!=x->shape.elem_count*4U ||
        p->shape.elem_count!=x->shape.dims[1] || p->byte_size!=p->shape.elem_count*4U ||
        l->shape.elem_count!=1 || l->byte_size!=4 || y->shape.ndim!=3 ||
        y->shape.elem_count!=x->shape.elem_count || y->byte_size!=x->byte_size ||
        !mask_disjoint(x,y) || !mask_disjoint(p,y) || !mask_disjoint(l,y) || begin>=rows)
        return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t d=0; d<3; ++d) if(x->shape.dims[d]!=y->shape.dims[d]) return TEE_ERROR_BAD_PARAMETERS;
    if (count==UINT32_MAX) count=rows-begin;
    if (!count || count>rows-begin) return TEE_ERROR_BAD_PARAMETERS;
    const uint32_t queries=x->shape.dims[1], capacity=x->shape.dims[2];
    const int32_t valid=*(const int32_t*)l->ptr;
    const int32_t *positions=p->ptr;
    if (!optimized) return confinfer_causal_mask_reference(x->ptr,positions,valid,y->ptr,queries,capacity,begin,count) ?
        TEE_SUCCESS : TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t row=begin; row<begin+count; ++row) {
        uint32_t keep;
        if (!confinfer_causal_mask_prefix(positions[row%queries],valid,capacity,&keep)) return TEE_ERROR_BAD_PARAMETERS;
        const float *src=(const float*)x->ptr+(size_t)row*capacity;
        float *dst=(float*)y->ptr+(size_t)row*capacity;
        memcpy(dst,src,(size_t)keep*sizeof(float));
        ta_fill_fp32_neon(dst+keep,capacity-keep,-__builtin_inff());
    }
    return TEE_SUCCESS;
}
