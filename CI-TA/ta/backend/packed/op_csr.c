#include <confinfer_csr.h>
#include <backend/confinfer_csr_backend.h>
#include <internal/confinfer_ta_runtime_internal.h>

typedef struct {
    ta_data_t *x,*y;
    ta_param_t *rp,*col,*w;
    uint32_t rows,sources,features,edges;
} csr_context;
static bool disjoint(uint64_t a,uint64_t an,uint64_t b,uint64_t bn)
{return a+an<=b || b+bn<=a;}
static bool native_vector(const ta_param_t *p,uint32_t dtype,uint32_t count)
{
    return p && p->data.ptr && p->data.dtype==dtype && p->data.layout==CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE &&
        p->data.shape.ndim==1 && p->data.shape.dims[0]==count && p->data.shape.elem_count==count &&
        count<=UINT32_MAX/4U && p->data.byte_size==count*4U;
}
static bool describe(ta_layer_exec_ctx_t *ctx,csr_context *c)
{
    ta_value_t *x=ta_backend_input(ctx,0),*y=ta_backend_output(ctx,0);
    if(!ctx->layer || ctx->layer->layer_type!=CONFINFER_LAYER_CSR_AGGREGATE ||
       ctx->layer->attr.size || ctx->layer->input_value_count!=1 || ctx->layer->output_value_count!=1 || ctx->layer->param_ref_count!=3 || !x || !y)return false;
    c->x=&x->data;c->y=&y->data;
    if(!c->x->ptr || !c->y->ptr || c->x->dtype!=CONFINFER_DTYPE_FP32 || c->y->dtype!=CONFINFER_DTYPE_FP32 ||
       c->x->shape.ndim!=2 || c->y->shape.ndim!=2 ||
       c->x->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || c->y->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE)return false;
    c->rows=c->y->shape.dims[0];c->sources=c->x->shape.dims[0];c->features=c->x->shape.dims[1];
    if(!c->rows || !c->sources || !c->features || c->rows>=INT32_MAX ||
       (uint64_t)c->sources*c->features>INT32_MAX/4U || (uint64_t)c->rows*c->features>UINT32_MAX/4U ||
       c->y->shape.dims[1]!=c->features || c->x->shape.elem_count!=(uint64_t)c->sources*c->features ||
       c->y->shape.elem_count!=(uint64_t)c->rows*c->features ||
       c->x->byte_size!=c->x->shape.elem_count*4U || c->y->byte_size!=c->y->shape.elem_count*4U ||
       !disjoint((uintptr_t)c->x->ptr,c->x->byte_size,(uintptr_t)c->y->ptr,c->y->byte_size))return false;
    c->rp=ta_backend_param_by_role(ctx,CONFINFER_PARAM_ROLE_CSR_ROWPTR);
    c->col=ta_backend_param_by_role(ctx,CONFINFER_PARAM_ROLE_CSR_COLUMNS);
    c->w=ta_backend_param_by_role(ctx,CONFINFER_PARAM_ROLE_CSR_WEIGHTS);
    c->edges=c->w?c->w->data.shape.elem_count:0;
    return confinfer_csr_packed_bytes(c->rows,c->edges) &&
        native_vector(c->rp,CONFINFER_DTYPE_INT32,c->rows+1) &&
        native_vector(c->col,CONFINFER_DTYPE_INT32,c->edges) &&
        native_vector(c->w,CONFINFER_DTYPE_FP32,c->edges);
}
static bool transform_valid(ta_model_t *m,ta_partition_t *p,const confinfer_model_image_transform_t *t,
    const csr_context *c)
{
    const confinfer_model_image_memory_region_t *src=ta_runtime_find_partition_memory_region(p,t->source_region_id);
    const confinfer_model_image_memory_region_t *dst=ta_runtime_find_partition_memory_region(p,t->destination_region_id);
    const confinfer_model_image_param_desc_t *w=ta_model_find_param_desc(m,c->w->param_id);
    if(!src || !dst || !w || t->flags || t->kind!=CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_CSR ||
       t->phase!=CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE ||
       src->kind!=CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER || src->storage!=CONFINFER_MODEL_IMAGE_STORAGE_MODEL_PARAM_DATA ||
       src->offset || t->source_offset!=w->data_offset || t->source_size!=w->byte_size ||
       dst->kind!=CONFINFER_MODEL_IMAGE_REGION_CSR_PACKED || dst->storage!=CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME ||
       dst->lifetime!=CONFINFER_MODEL_IMAGE_LIFETIME_MODEL || dst->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_OPAQUE_WORKSPACE ||
       dst->flags!=CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED || dst->offset%16 || t->destination_offset%16 ||
       dst->offset>p->runtime_size || dst->size>p->runtime_size-dst->offset ||
       t->byte_size!=confinfer_csr_packed_bytes(c->rows,c->edges) ||
       t->destination_offset>dst->size || t->byte_size>dst->size-t->destination_offset)return false;
    for(uint32_t i=0;i<p->memory_region_count;++i){
        const confinfer_model_image_memory_region_t *other=&p->memory_regions[i];
        if(other!=dst && other->storage==CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME &&
           !disjoint(dst->offset,dst->size,other->offset,other->size))return false;
    }
    for(uint32_t i=0;i<p->value_count;++i)
        if(p->values[i].data.ptr && !disjoint((uintptr_t)(p->runtime_base+dst->offset),dst->size,
            (uintptr_t)p->values[i].data.ptr,p->values[i].data.byte_size))return false;
    for(uint32_t i=0;i<p->transform_count;++i){
        const confinfer_model_image_transform_t *other=&p->transforms[i];
        const confinfer_model_image_memory_region_t *region=ta_runtime_find_partition_memory_region(p,other->destination_region_id);
        if(other!=t && region && region->storage==CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME &&
           !disjoint((uint64_t)dst->offset+t->destination_offset,t->byte_size,
               (uint64_t)region->offset+other->destination_offset,other->byte_size))return false;
    }
    return true;
}
TEE_Result ta_validate_csr_partition(ta_model_t *m,ta_partition_t *p)
{
    for(uint32_t u=0;u<p->execution_unit_count;++u){
        const confinfer_model_image_execution_unit_t *unit=&p->execution_units[u];
        const confinfer_model_image_kernel_config_t *cfg=&p->kernel_configs[unit->kernel_config_id];
        ta_layer_t *layer=&p->layers[unit->layer_begin];
        if(layer->layer_type!=CONFINFER_LAYER_CSR_AGGREGATE && cfg->kernel_id!=CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM)continue;
        ta_layer_exec_ctx_t ctx={.model=m,.partition=p,.layer=layer};csr_context c={0};
        if(unit->layer_count!=1 || !describe(&ctx,&c) ||
           !confinfer_csr_indices(c.rp->data.ptr,c.col->data.ptr,c.rows,c.sources,c.edges,c.features))return TEE_ERROR_BAD_PARAMETERS;
        const ta_param_t *params[]={c.rp,c.col,c.w};
        for(uint32_t k=0;k<3;++k){
            const confinfer_model_image_param_desc_t *d=ta_model_find_param_desc(m,params[k]->param_id);
            if(!d || d->storage_size!=d->byte_size || d->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
               !disjoint((uintptr_t)params[k]->data.ptr,params[k]->data.byte_size,(uintptr_t)c.y->ptr,c.y->byte_size))return TEE_ERROR_BAD_PARAMETERS;
        }
        uint32_t packs=0,computes=0;
        for(uint32_t i=0;i<p->transform_count;++i){
            const confinfer_model_image_transform_t *t=&p->transforms[i];
            if(t->consumer_execution_unit_id!=u)continue;
            if(cfg->kernel_id!=CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM || t->kernel_config_id!=unit->kernel_config_id ||
               !transform_valid(m,p,t,&c))return TEE_ERROR_BAD_PARAMETERS;
            ++packs;
        }
        if(cfg->kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM){
            if(packs!=1)return TEE_ERROR_BAD_PARAMETERS;
            for(uint32_t i=0;i<p->compute_count;++i)if(p->computes[i].execution_unit_id==u){
                if(p->computes[i].type!=CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D || p->computes[i].range[0]!=c.rows)return TEE_ERROR_BAD_PARAMETERS;
                ++computes;
            }
            if(computes!=1)return TEE_ERROR_BAD_PARAMETERS;
        }else if(cfg->kernel_id!=CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE || packs)return TEE_ERROR_BAD_PARAMETERS;
    }
    return TEE_SUCCESS;
}
TEE_Result ta_prepare_csr(ta_model_t *m,ta_partition_t *p,const confinfer_model_image_transform_t *t)
{
    if(t->consumer_execution_unit_id>=p->execution_unit_count)return TEE_ERROR_BAD_PARAMETERS;
    const confinfer_model_image_execution_unit_t *u=&p->execution_units[t->consumer_execution_unit_id];
    ta_layer_exec_ctx_t ctx={.model=m,.partition=p,.layer=&p->layers[u->layer_begin]};csr_context c={0};
    if(!describe(&ctx,&c) || !transform_valid(m,p,t,&c))return TEE_ERROR_BAD_PARAMETERS;
    const confinfer_model_image_memory_region_t *region=ta_runtime_find_partition_memory_region(p,t->destination_region_id);
    float *weights=(float*)(void*)(p->runtime_base+region->offset+t->destination_offset);
    int32_t *dmap=(int32_t*)(weights+c.rows+c.edges+4U);
    const int32_t *rp=c.rp->data.ptr,*col=c.col->data.ptr;const float *w=c.w->data.ptr;
    TEE_MemFill(weights,0,t->byte_size);
    /* 参考 XNNPACK xnn_pack_f32_spmm_w；每行独立闭合地址增量。 */
    for(uint32_t row=0;row<c.rows;++row)
        for(int32_t j=rp[row];j<rp[row+1];++j){
            weights[row+j+1U]=w[j];
            int32_t next=j+1<rp[row+1]?col[j+1]:col[rp[row]];
            dmap[j]=(int32_t)(((int64_t)next-col[j])*c.features*4);
        }
    return TEE_SUCCESS;
}
TEE_Result ta_execute_csr(ta_layer_exec_ctx_t *ctx,const uint8_t *packed,uint32_t begin,uint32_t count)
{
    csr_context c={0};
    if(!describe(ctx,&c) || begin>=c.rows)return TEE_ERROR_BAD_PARAMETERS;
    if(count==UINT32_MAX)count=c.rows-begin;
    if(!count || count>c.rows-begin)return TEE_ERROR_BAD_PARAMETERS;
    const int32_t *rp=c.rp->data.ptr,*col=c.col->data.ptr;
    if(!packed){if(!confinfer_csr_indices(rp,col,c.rows,c.sources,c.edges,c.features))return TEE_ERROR_BAD_PARAMETERS;confinfer_csr_reference(rp,col,c.w->data.ptr,c.x->ptr,c.y->ptr,c.features,begin,count);return TEE_SUCCESS;}
    const float *w=(const float*)(const void*)packed;const int32_t *dmap=(const int32_t*)(w+c.rows+c.edges+4U);
    const struct confinfer_spmm_minmax limits={{-__builtin_inff(),__builtin_inff()}};
    for(uint32_t row=begin;row<begin+count;++row){
        uint32_t nnz=(uint32_t)(rp[row+1]-rp[row]);
        uint32_t first=nnz?(uint32_t)col[rp[row]]:0;
        confinfer_spmm(c.features*4U,1,(const float*)c.x->ptr+(size_t)first*c.features,
            w+row+rp[row],dmap+rp[row],&nnz,(float*)c.y->ptr+(size_t)row*c.features,c.features*4U,&limits);
    }
    return TEE_SUCCESS;
}
