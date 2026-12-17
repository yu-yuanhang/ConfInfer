#include <confinfer_sequence.h>
#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>
#include <internal/confinfer_ta_runtime_internal.h>
int32_t ta_argmax_neon(const float*,uint32_t);
static bool sequence_desc(const ta_data_t *data,confinfer_sequence_tensor_t *out)
{
    if(!data || !data->ptr || data->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || data->shape.ndim>6)return false;
    *out=(confinfer_sequence_tensor_t){.ptr=data->ptr,.dtype=data->dtype,.rank=data->shape.ndim,.count=data->shape.elem_count,.bytes=data->byte_size};
    for(uint32_t j=0;j<out->rank;++j)out->dims[j]=data->shape.dims[j];
    return true;
}
static bool sequence_context(ta_layer_exec_ctx_t *ctx,confinfer_sequence_tensor_t *x,
    confinfer_sequence_tensor_t *y,confinfer_sequence_tensor_t *state,uint32_t *rows,uint32_t *capacity)
{
    if(!ctx || !ctx->layer || ctx->layer->input_value_count>3 || ctx->layer->output_value_count>3)return false;
    const bool control=ctx->layer->layer_type==CONFINFER_LAYER_SEQUENCE_START || ctx->layer->layer_type==CONFINFER_LAYER_SEQUENCE_COMMIT;
    if(ctx->layer->attr.size!=(control?sizeof(uint32_t):0) || (control && !ctx->layer->attr.ptr))return false;
    *capacity=control?*(const uint32_t*)ctx->layer->attr.ptr:0;
    const bool has_state=ctx->layer->layer_type!=CONFINFER_LAYER_ARGMAX;
    if(ctx->layer->param_ref_count!=(has_state?1U:0U))return false;
    for(uint32_t i=0;i<ctx->layer->input_value_count;++i){ta_value_t *v=ta_backend_input(ctx,i);if(!v || !sequence_desc(&v->data,x+i))return false;}
    for(uint32_t i=0;i<ctx->layer->output_value_count;++i){ta_value_t *v=ta_backend_output(ctx,i);if(!v || !sequence_desc(&v->data,y+i))return false;}
    if(has_state){ta_param_t *p=ta_backend_param_by_role(ctx,CONFINFER_PARAM_ROLE_STATE);
        if(!p || p->role!=CONFINFER_PARAM_ROLE_STATE || !sequence_desc(&p->data,state))return false;}
    return sequence_contract(ctx->layer->layer_type,x,ctx->layer->input_value_count,y,ctx->layer->output_value_count,has_state?state:NULL,*capacity,rows);
}
TEE_Result ta_execute_sequence(ta_layer_exec_ctx_t *ctx,uint32_t begin,uint32_t count,bool optimized)
{
    confinfer_sequence_tensor_t x[3]={0},y[3]={0},state={0};uint32_t rows,capacity;
    if(!sequence_context(ctx,x,y,&state,&rows,&capacity) || begin>=rows)return TEE_ERROR_BAD_PARAMETERS;
    if(count==UINT32_MAX)count=rows-begin;
    if(!count || count>rows-begin)return TEE_ERROR_BAD_PARAMETERS;
    if(optimized && ctx->layer->layer_type==CONFINFER_LAYER_ARGMAX){
        for(uint32_t row=begin;row<begin+count;++row)((int32_t*)y->ptr)[row]=ta_argmax_neon((const float*)x->ptr+(size_t)row*x->dims[1],x->dims[1]);
        return TEE_SUCCESS;
    }
    return sequence_run(ctx->layer->layer_type,x,y,&state,begin,count,optimized,capacity)?TEE_SUCCESS:TEE_ERROR_BAD_PARAMETERS;
}
TEE_Result ta_validate_sequence_partition(ta_model_t *model,ta_partition_t *part)
{
    for(uint32_t i=0;i<part->layer_count;++i){
        ta_layer_t *l=&part->layers[i];
        if(l->layer_type<CONFINFER_LAYER_SEQUENCE_START || l->layer_type>CONFINFER_LAYER_SEQUENCE_COMMIT)continue;
        ta_layer_exec_ctx_t ctx={.model=model,.partition=part,.layer=l};
        confinfer_sequence_tensor_t x[3]={0},y[3]={0},state={0};uint32_t rows=0,capacity=0;
        if(!sequence_context(&ctx,x,y,&state,&rows,&capacity))return TEE_ERROR_BAD_PARAMETERS;
        for(uint32_t u=0;u<part->execution_unit_count;++u){
            const confinfer_model_image_execution_unit_t *unit=&part->execution_units[u];
            if(unit->layer_begin!=i)continue;
            const confinfer_model_image_kernel_config_t *cfg=&part->kernel_configs[unit->kernel_config_id];
            if(cfg->kernel_id==CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE)continue;
            const uint32_t expected=l->layer_type==CONFINFER_LAYER_ARGMAX?CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16:CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS;
            if(cfg->kernel_id!=expected || unit->layer_count!=1)return TEE_ERROR_BAD_PARAMETERS;
            uint32_t found=0;
            for(uint32_t c=0;c<part->compute_count;++c){const confinfer_model_image_compute_t *compute=&part->computes[c];
                if(compute->execution_unit_id!=unit->unit_id)continue;
                const uint32_t slots=ta_model_image_header(model)->execution_slot_count;
                if(compute->type!=CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D || compute->range[0]!=rows || !slots || compute->tile[0]!=(rows+slots-1U)/slots)return TEE_ERROR_BAD_PARAMETERS;
                ++found;
            }
            if(found!=1)return TEE_ERROR_BAD_PARAMETERS;
        }
    }
    return TEE_SUCCESS;
}
