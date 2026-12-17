#include <confinfer_embedding.h>
#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>
static bool embedding_disjoint(const ta_data_t *a,const ta_data_t *b)
{
    return (uintptr_t)a->ptr + a->byte_size <= (uintptr_t)b->ptr ||
           (uintptr_t)b->ptr + b->byte_size <= (uintptr_t)a->ptr;
}
TEE_Result ta_execute_embedding_rows(ta_layer_exec_ctx_t *ctx,uint32_t begin,uint32_t count)
{
    ta_value_t *input=ta_backend_input(ctx,0),*output=ta_backend_output(ctx,0);
    ta_param_t *weight=ta_backend_param_by_role(ctx,CONFINFER_PARAM_ROLE_WEIGHT);
    if(!input || !output || !weight) return TEE_ERROR_BAD_PARAMETERS;
    const ta_data_t *x=&input->data,*w=&weight->data,*y=&output->data;
    uint32_t rows=0;
    if(!x->ptr || !w->ptr || !y->ptr || x->dtype!=CONFINFER_DTYPE_INT32 ||
       w->dtype!=CONFINFER_DTYPE_FP32 || y->dtype!=CONFINFER_DTYPE_FP32 || w->shape.ndim!=2 ||
       x->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || w->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
       y->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
       !confinfer_embedding_shape(x->shape.ndim,x->shape.dims,w->shape.dims[0],w->shape.dims[1],&rows) ||
       x->shape.elem_count!=rows || x->byte_size!=rows*4U ||
       w->shape.elem_count!=(uint64_t)w->shape.dims[0]*w->shape.dims[1] || w->byte_size!=w->shape.elem_count*4U ||
       y->shape.ndim!=x->shape.ndim+1U || y->shape.dims[x->shape.ndim]!=w->shape.dims[1] ||
       y->shape.elem_count!=(uint64_t)rows*w->shape.dims[1] || y->byte_size!=y->shape.elem_count*4U ||
       !embedding_disjoint(x,y) || !embedding_disjoint(w,y) || begin>=rows)
        return TEE_ERROR_BAD_PARAMETERS;
    for(uint32_t i=0;i<x->shape.ndim;++i)if(x->shape.dims[i]!=y->shape.dims[i])return TEE_ERROR_BAD_PARAMETERS;
    if(count==UINT32_MAX)count=rows-begin;
    if(!count || count>rows-begin)return TEE_ERROR_BAD_PARAMETERS;
    return confinfer_embedding_copy(x->ptr,w->ptr,y->ptr,w->shape.dims[0],w->shape.dims[1],begin,count) ?
        TEE_SUCCESS:TEE_ERROR_BAD_PARAMETERS;
}
