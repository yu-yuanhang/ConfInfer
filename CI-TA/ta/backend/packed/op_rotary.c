#include <confinfer_rope.h>
#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>
#include <backend/confinfer_rope_backend.h>
static bool rotary_disjoint(const ta_data_t *a, const ta_data_t *b)
{
    return (uintptr_t)a->ptr + a->byte_size <= (uintptr_t)b->ptr ||
           (uintptr_t)b->ptr + b->byte_size <= (uintptr_t)a->ptr;
}
TEE_Result ta_execute_rotary(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count, bool optimized)
{
    if (!ctx || ta_backend_require_layer_io(ctx,2,1) != TEE_SUCCESS ||
        ctx->layer->attr.size || ctx->layer->param_ref_count)
        return TEE_ERROR_BAD_PARAMETERS;
    ta_value_t *input = ta_backend_input(ctx,0), *coeff = ta_backend_input(ctx,1), *output = ta_backend_output(ctx,0);
    if (!input || !coeff || !output) return TEE_ERROR_BAD_PARAMETERS;
    const ta_data_t *x=&input->data, *c=&coeff->data, *y=&output->data;
    uint32_t rows=0;
    if (!x->ptr || !c->ptr || !y->ptr || x->dtype!=CONFINFER_DTYPE_FP32 ||
        c->dtype!=CONFINFER_DTYPE_FP32 || y->dtype!=CONFINFER_DTYPE_FP32 ||
        x->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || c->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        y->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        !confinfer_rope_shape(x->shape.ndim,x->shape.dims,c->shape.ndim,c->shape.dims,&rows) ||
        x->shape.elem_count!=(uint64_t)rows*x->shape.dims[2] || x->byte_size!=x->shape.elem_count*4U ||
        c->shape.elem_count!=(uint64_t)c->shape.dims[0]*c->shape.dims[1] || c->byte_size!=c->shape.elem_count*4U ||
        y->shape.ndim!=3 || y->shape.elem_count!=x->shape.elem_count || y->byte_size!=x->byte_size ||
        !rotary_disjoint(x,y) || !rotary_disjoint(c,y) || begin>=rows) return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t d=0; d<3; ++d) if(x->shape.dims[d]!=y->shape.dims[d]) return TEE_ERROR_BAD_PARAMETERS;
    if(count==UINT32_MAX) count=rows-begin;
    if(!count || count>rows-begin) return TEE_ERROR_BAD_PARAMETERS;
    const uint32_t heads=x->shape.dims[1], width=x->shape.dims[2], rotary=c->shape.dims[1];
    if (!optimized) {
        confinfer_rope_reference(x->ptr,c->ptr,y->ptr,heads,width,rotary,begin,count);
        return TEE_SUCCESS;
    }
    for (uint32_t row=begin; row<begin+count; ++row) {
        const float *a=(const float*)x->ptr+(size_t)row*width;
        const float *b=(const float*)c->ptr+(size_t)(row/heads)*rotary;
        float *out=(float*)y->ptr+(size_t)row*width;
        ta_rope_cmul_neon(rotary/2U*sizeof(float),a,b,out);
        uint32_t i=rotary;
        for (; i+1U<width; i+=2U) {
            out[i]=a[i]; out[i+1U]=a[i+1U];
        }
        if (i<width) out[i]=a[i];
    }
    return TEE_SUCCESS;
}
