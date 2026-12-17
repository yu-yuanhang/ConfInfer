#include <backend/confinfer_csr_backend.h>
#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>

#include <backend/confinfer_ta_backend_common.h>
#include <confinfer_ta_timer.h>

#if CONFINFER_TA_ENABLE_UNIT_TIMING
static const char *layer_type_name(uint32_t layer_type)
{
    switch (layer_type) {
    case CONFINFER_LAYER_GRAPH_INPUT: return "graph_input";
    case CONFINFER_LAYER_GRAPH_OUTPUT: return "graph_output";
    case CONFINFER_LAYER_CONV2D: return "conv2d";
    case CONFINFER_LAYER_MAXPOOL2D: return "maxpool2d";
    case CONFINFER_LAYER_AVGPOOL2D: return "avgpool2d";
    case CONFINFER_LAYER_ADAPTIVEAVGPOOL2D: return "adaptive_avgpool2d";
    case CONFINFER_LAYER_ADAPTIVEMAXPOOL2D: return "adaptive_maxpool2d";
    case CONFINFER_LAYER_BATCHNORM2D: return "batchnorm2d";
    case CONFINFER_LAYER_LAYERNORM: return "layernorm";
    case CONFINFER_LAYER_GROUPNORM: return "groupnorm";
    case CONFINFER_LAYER_RELU: return "relu";
    case CONFINFER_LAYER_SIGMOID: return "sigmoid";
    case CONFINFER_LAYER_GELU: return "gelu";
    case CONFINFER_LAYER_TANH: return "tanh";
    case CONFINFER_LAYER_CSR_AGGREGATE: return "csr_aggregate";
    case CONFINFER_LAYER_SEQUENCE_START: return "sequence_start";
    case CONFINFER_LAYER_CACHE_ROWS: return "cache_rows";
    case CONFINFER_LAYER_ARGMAX: return "argmax";
    case CONFINFER_LAYER_SEQUENCE_COMMIT: return "sequence_commit";
    case CONFINFER_LAYER_CAUSAL_MASK: return "causal_mask";
    case CONFINFER_LAYER_ROTARY: return "rotary";
    case CONFINFER_LAYER_EMBEDDING: return "embedding";
    case CONFINFER_LAYER_DROPOUT: return "dropout";
    case CONFINFER_LAYER_FLATTEN: return "flatten";
    case CONFINFER_LAYER_RESHAPE: return "reshape";
    case CONFINFER_LAYER_SLICE: return "slice";
    case CONFINFER_LAYER_TRANSPOSE: return "transpose";
    case CONFINFER_LAYER_BIASADD: return "biasadd";
    case CONFINFER_LAYER_MATMUL: return "matmul";
    case CONFINFER_LAYER_LINEAR: return "linear";
    case CONFINFER_LAYER_SOFTMAX: return "softmax";
    case CONFINFER_LAYER_ADD: return "add";
    case CONFINFER_LAYER_MUL: return "mul";
    case CONFINFER_LAYER_CONCAT: return "concat";
    case CONFINFER_LAYER_CONCAT_PARAM: return "concat_param";
    default: return "unknown";
    }
}

static const char *kernel_name(uint32_t kernel_id)
{
    switch (kernel_id) {
    case CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE:
        return "ta_execute_reference";
    case CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8:
        return "ta_execute_linear_fp32_packed_neon_4x8";
    case CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8:
        return "ta_execute_linear_relu_fp32_packed_neon_4x8";
    case CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM:
        return "ta_execute_conv2d_fp32_indirection_igemm_4x8";
    case CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM:
        return "ta_execute_conv2d_relu_fp32_indirection_igemm_4x8";
    case CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA:
        return "ta_execute_dwconv2d_fp32_9p8c_neonfma";
    case CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA:
        return "ta_execute_dwconv2d_relu_fp32_9p8c_neonfma";
    case CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON:
        return "ta_execute_relu_fp32_neon";
    case CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON:
        return "ta_execute_batchnorm2d_fp32_neon";
    case CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8:
        return "ta_execute_batchnorm2d_fp32_nhwc_neon_2x8";
    case CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE:
        return "ta_execute_maxpool2d_fp32_range";
    case CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE:
        return "ta_execute_avgpool2d_fp32_range";
    case CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8:
        return "ta_execute_add_fp32_neon_u8";
    case CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8:
        return "ta_execute_mulc_fp32_neon_u8";
    case CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8:
        return "ta_execute_mul_fp32_neon_u8";
    case CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16:
        return "ta_execute_sigmoid_fp32_neonfma_rr1_lut64_p2_u16";
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON:
        return "ta_transpose_x32_neon_tbl128";
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS:
        return "ta_transpose_contiguous_blocks";
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY:
        return "ta_transpose_copy";
    case CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY:
        return "ta_slice_contiguous_copy";
    case CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8:
        return "ta_execute_gelu_fp32_neonfma_rational_12_10_u8";
    case CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16:
        return "ta_execute_tanh_fp32_neonfma_rational_9_8_u16";
    case CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA:
        return "ta_execute_softmax_fp32_neonfma";
    case CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8:
        return "ta_execute_bias_add_fp32_neon_u8";
    case CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8:
        return "ta_execute_matmul_fp32_packed_neon_4x8";
    case CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16:
        return "ta_execute_layernorm_fp32_neon_u16";
    case CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16:
        return "ta_execute_groupnorm_fp32_neon_u16";
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C:
        return "ta_execute_adaptive_maxpool2d_fp32_nhwc_9p4c";
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C:
        return "ta_execute_adaptive_avgpool2d_fp32_nhwc_9p4c";
    case CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM: return "csr_fp32_spmm";
    case CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS: return "sequence_rows";
    case CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16: return "argmax_fp32_neon_u16";
    case CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16: return "causal_mask_fp32_neon_u16";
    case CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8: return "rotary_fp32_neon_u8";
    case CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS: return "embedding_fp32_rows";
    case CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY:
        return "ta_execute_concat_param_range";
    case CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC:
        return "ta_execute_concat_x32_copy_nc";
    case CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW:
        return "ta_execute_inference_alias_view";
    default:
        return "unknown_kernel";
    }
}
#endif

static TEE_Result default_execute_layer(const ta_backend_t *backend,
                                        ta_layer_exec_ctx_t *ctx)
{
    (void)backend;

    if (!ctx || !ctx->layer) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    switch (ctx->layer->layer_type) {
    case CONFINFER_LAYER_GRAPH_INPUT:
        return ta_execute_graph_input(ctx);
    case CONFINFER_LAYER_GRAPH_OUTPUT:
        return ta_execute_graph_output(ctx);
    case CONFINFER_LAYER_CONV2D:
        return ta_execute_conv2d_fp32(ctx);
    case CONFINFER_LAYER_MAXPOOL2D:
        return ta_execute_maxpool2d_fp32(ctx);
    case CONFINFER_LAYER_AVGPOOL2D:
        return ta_execute_avgpool2d_fp32(ctx);
    case CONFINFER_LAYER_ADAPTIVEAVGPOOL2D:
        return ta_execute_adaptive_avgpool2d_fp32(ctx);
    case CONFINFER_LAYER_ADAPTIVEMAXPOOL2D:
        return ta_execute_adaptive_maxpool2d_fp32(ctx);
    case CONFINFER_LAYER_BATCHNORM2D:
        return ta_execute_batchnorm2d_fp32(ctx);
    case CONFINFER_LAYER_LAYERNORM:
        return ta_execute_layernorm_fp32(ctx);
    case CONFINFER_LAYER_GROUPNORM:
        return ta_execute_groupnorm_fp32(ctx);
    case CONFINFER_LAYER_RELU:
        return ta_execute_relu_fp32(ctx);
    case CONFINFER_LAYER_SIGMOID:
        return ta_execute_sigmoid_fp32(ctx);
    case CONFINFER_LAYER_SLICE:
        return ta_execute_slice_reference(ctx);
    case CONFINFER_LAYER_TRANSPOSE:
        return ta_execute_transpose_reference(ctx);
    case CONFINFER_LAYER_GELU:
        return ta_execute_gelu_fp32(ctx);
    case CONFINFER_LAYER_TANH:
        return ta_execute_tanh_fp32(ctx);
    case CONFINFER_LAYER_DROPOUT:
        return ta_execute_dropout_fp32(ctx);
    case CONFINFER_LAYER_SOFTMAX:
        return ta_execute_softmax_fp32(ctx);
    case CONFINFER_LAYER_RESHAPE:
    case CONFINFER_LAYER_FLATTEN:
        return ta_execute_flatten_default(ctx);
    case CONFINFER_LAYER_BIASADD:
        return ta_execute_bias_add_fp32(ctx);
    case CONFINFER_LAYER_ADD:
        return ta_execute_add_fp32(ctx);
    case CONFINFER_LAYER_MUL:
        return ta_execute_mul_fp32(ctx);
    case CONFINFER_LAYER_CSR_AGGREGATE: return ta_execute_csr(ctx,NULL,0,UINT32_MAX);
    case CONFINFER_LAYER_SEQUENCE_START:
    case CONFINFER_LAYER_CACHE_ROWS:
    case CONFINFER_LAYER_ARGMAX:
    case CONFINFER_LAYER_SEQUENCE_COMMIT:
        return ta_execute_sequence(ctx,0,UINT32_MAX,false);
    case CONFINFER_LAYER_CAUSAL_MASK:
        return ta_execute_causal_mask(ctx,0,UINT32_MAX,false);
    case CONFINFER_LAYER_ROTARY:
        return ta_execute_rotary(ctx,0,UINT32_MAX,false);
    case CONFINFER_LAYER_EMBEDDING:
        return ta_execute_embedding_rows(ctx,0,UINT32_MAX);
    case CONFINFER_LAYER_CONCAT_PARAM:
        return ta_execute_concat_param_range(ctx, 0, UINT32_MAX);
    case CONFINFER_LAYER_CONCAT:
        return ta_execute_concat_fp32(ctx);
    case CONFINFER_LAYER_MATMUL:
        return ta_execute_matmul_fp32(ctx);
    case CONFINFER_LAYER_LINEAR:
        return ta_execute_linear_fp32(ctx);
    default:
        EMSG("unsupported TA layer_type=%u layer_id=%u",
             ctx->layer->layer_type, ctx->layer->layer_id);
        return TEE_ERROR_NOT_SUPPORTED;
    }
}

static TEE_Result execute_reference_unit(const ta_backend_t *backend,
                                         ta_model_t *model,
                                         ta_partition_t *partition,
                                         const confinfer_model_image_execution_unit_t *unit)
{
    ta_layer_exec_ctx_t ctx;
    const confinfer_model_image_kernel_config_t *config = NULL;
    uint32_t layer_index = 0;
    TEE_Result res = TEE_SUCCESS;

    if (!backend || !model || !partition || !unit ||
        unit->kernel_config_id >= partition->kernel_config_count ||
        unit->layer_begin > partition->layer_count ||
        unit->layer_count > partition->layer_count - unit->layer_begin) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    config = &partition->kernel_configs[unit->kernel_config_id];
    if (config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE) {
        return TEE_ERROR_NOT_SUPPORTED;
    }

    for (layer_index = unit->layer_begin;
         layer_index < unit->layer_begin + unit->layer_count;
         ++layer_index) {
        TEE_MemFill(&ctx, 0, sizeof(ctx));
        ctx.model = model;
        ctx.partition = partition;
        ctx.layer = &partition->layers[layer_index];

        res = backend->execute_layer(backend, &ctx);
        if (res != TEE_SUCCESS) {
            EMSG("backend execute_layer failed: layer_id=%u layer_type=%u res=0x%x",
                 ctx.layer->layer_id, ctx.layer->layer_type, res);
            return res;
        }
    }

    return TEE_SUCCESS;
}

static const confinfer_model_image_memory_region_t *find_partition_region(
    const ta_partition_t *partition, uint32_t region_id)
{
    uint32_t i = 0;

    for (i = 0; i < partition->memory_region_count; ++i) {
        if (partition->memory_regions[i].region_id == region_id) {
            return &partition->memory_regions[i];
        }
    }
    return NULL;
}

typedef struct {
    uint32_t batch_begin;
    uint32_t batch_size;
    uint32_t group_begin;
    uint32_t group_size;
    uint32_t n_begin;
    uint32_t n_size;
    uint32_t m_begin;
    uint32_t m_size;
} ta_compute_range_t;

/*
 * 每个调用只执行当前 compute range 中已由 TEE 验证的 Linear output tile。
 * 这里继续按 MR x NR 将该 tile 分解为微内核调用，以覆盖非零 begin、N/M
 * 尾块和融合后处理；range/tile 边界来自 prepare 后保留的可信 Image，
 * REE 不能在 execute 时重新提交或扩大范围。顺序与并行 executor 复用
 * 同一 kernel 和范围语义。
 */
static TEE_Result execute_packed_linear_tile(
    ta_layer_exec_ctx_t *ctx,
    const confinfer_model_image_kernel_config_t *config,
    const ta_compute_range_t *tile,
    const float *packed_weight,
    uint32_t packed_weight_bytes)
{
    uint32_t n_end = 0;
    uint32_t m_end = 0;
    uint32_t m = 0;

    if (!ctx || !config || !tile || !packed_weight ||
        config->mr != 4U || config->nr != 8U ||
        tile->batch_begin != 0U || tile->batch_size != 0U ||
        tile->group_begin != 0U || tile->group_size != 0U ||
        !tile->n_size || tile->n_begin > UINT32_MAX - tile->n_size ||
        !tile->m_size || tile->m_begin > UINT32_MAX - tile->m_size) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    n_end = tile->n_begin + tile->n_size;
    m_end = tile->m_begin + tile->m_size;

    for (m = tile->m_begin; m < m_end; m += config->mr) {
        const uint32_t m_size = m_end - m < config->mr ?
            m_end - m : config->mr;
        uint32_t n = 0;

        for (n = tile->n_begin; n < n_end; n += config->nr) {
            const uint32_t n_size = n_end - n < config->nr ?
                n_end - n : config->nr;
            TEE_Result res = TEE_ERROR_NOT_SUPPORTED;

            if (config->kernel_id ==
                    CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8) {
                res = ta_execute_linear_fp32_packed_neon_4x8_range(
                    ctx, packed_weight, packed_weight_bytes,
                    n, n_size, m, m_size);
            } else if (config->kernel_id ==
                       CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8) {
                res = ta_execute_linear_relu_fp32_packed_neon_4x8_range(
                    ctx, packed_weight, packed_weight_bytes,
                    n, n_size, m, m_size);
            }
            if (res != TEE_SUCCESS) {
                return res;
            }
        }
    }
    return TEE_SUCCESS;
}

static TEE_Result execute_packed_linear_unit(ta_model_t *model,
                                             ta_partition_t *partition,
                                             const confinfer_model_image_execution_unit_t *unit,
                                             const confinfer_model_image_kernel_config_t *config,
                                             const ta_compute_range_t *tile)
{
    const confinfer_model_image_transform_t *transform = NULL;
    const confinfer_model_image_memory_region_t *region = NULL;
    ta_param_t *weight = NULL;
    ta_layer_exec_ctx_t ctx;
    uint32_t i = 0;

    if (unit->layer_count != 1 || unit->layer_begin >= partition->layer_count) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (partition->packed_parameter_bindings &&
        partition->packed_parameter_bindings[unit->unit_id].data) {
        const ta_packed_parameter_binding_t *binding =
            &partition->packed_parameter_bindings[unit->unit_id];
        TEE_MemFill(&ctx, 0, sizeof(ctx));
        ctx.model = model; ctx.partition = partition;
        ctx.layer = &partition->layers[unit->layer_begin];
        return execute_packed_linear_tile(&ctx, config, tile, binding->data, binding->byte_size);
    }
    for (i = 0; i < partition->transform_count; ++i) {
        if (partition->transforms[i].consumer_execution_unit_id == unit->unit_id) {
            transform = &partition->transforms[i];
            break;
        }
    }
    if (!transform) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    region = find_partition_region(partition, transform->destination_region_id);
    if (!region || transform->destination_offset > region->size ||
        transform->byte_size > region->size - transform->destination_offset) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    TEE_MemFill(&ctx, 0, sizeof(ctx));
    ctx.model = model;
    ctx.partition = partition;
    ctx.layer = &partition->layers[unit->layer_begin];
    weight = ta_backend_param_by_role(&ctx, CONFINFER_PARAM_ROLE_WEIGHT);
    if (!weight || !weight->data.ptr) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    {
        const float *packed_weight = (const float *)weight->data.ptr;

        if (config->kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8) {
            return execute_packed_linear_tile(
                &ctx, config, tile, packed_weight, transform->byte_size);
        }
    }
    return TEE_ERROR_NOT_SUPPORTED;
}

static TEE_Result execute_fused_linear_relu_unit(ta_model_t *model,
                                                 ta_partition_t *partition,
                                                 const confinfer_model_image_execution_unit_t *unit,
                                                 const confinfer_model_image_kernel_config_t *config,
                                                 const ta_compute_range_t *tile)
{
    ta_layer_exec_ctx_t ctx;
    ta_layer_exec_ctx_t relu_ctx;
    const confinfer_model_image_transform_t *transform = NULL;
    const float *packed_weight = NULL;
    ta_value_t *intermediate = NULL;
    uint32_t packed_weight_bytes = 0;
    uint32_t i = 0;

    if (!model || !partition || !unit || unit->layer_count != 2 ||
        unit->layer_begin + unit->layer_count > partition->layer_count ||
        partition->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_LINEAR ||
        partition->layers[unit->layer_begin + 1].layer_type != CONFINFER_LAYER_RELU) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    TEE_MemFill(&ctx, 0, sizeof(ctx));
    ctx.model = model;
    ctx.partition = partition;
    ctx.layer = &partition->layers[unit->layer_begin];
    relu_ctx = ctx;
    relu_ctx.layer = &partition->layers[unit->layer_begin + 1U];
    intermediate = ta_backend_output(&ctx, 0);
    if (!intermediate || intermediate->data.ptr ||
        ta_backend_input(&relu_ctx, 0) != intermediate) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    if (partition->packed_parameter_bindings &&
        partition->packed_parameter_bindings[unit->unit_id].data) {
        const ta_packed_parameter_binding_t *binding =
            &partition->packed_parameter_bindings[unit->unit_id];
        return execute_packed_linear_tile(&ctx, config, tile, binding->data, binding->byte_size);
    }
    for (i = 0; i < partition->transform_count; ++i) {
        if (partition->transforms[i].consumer_execution_unit_id == unit->unit_id) {
            transform = &partition->transforms[i];
            break;
        }
    }
    if (!transform) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    {
        ta_param_t *weight = ta_backend_param_by_role(&ctx, CONFINFER_PARAM_ROLE_WEIGHT);
        if (!weight || !weight->data.ptr) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        packed_weight = (const float *)weight->data.ptr;
        packed_weight_bytes = transform->byte_size;
    }
    if (config->kernel_id ==
            CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8) {
        return execute_packed_linear_tile(
            &ctx, config, tile, packed_weight, packed_weight_bytes);
    }
    return TEE_ERROR_NOT_SUPPORTED;
}

/*
 * 从已经由 TEE 验证的 Conv output tile 派生 4x8 微范围并顺序执行。
 * batch 和 group 每次只提交一个元素，N/M 分别按 NR/MR 切分；因此该
 * 路径由一个 Conv compute range 的多个 tile 复用；顺序与并行 executor
 * 使用完全相同的 kernel 范围语义。
 */
static TEE_Result execute_packed_conv2d_tile(
    ta_layer_exec_ctx_t *ctx,
    const confinfer_model_image_kernel_config_t *config,
    const ta_compute_range_t *tile,
    const float *packed_weight,
    uint32_t packed_weight_bytes,
    const float *nhwc_input,
    const float *zero,
    const float * const *indirection,
    uint32_t indirection_bytes,
    bool relu_clamp)
{
    uint32_t batch_end = 0;
    uint32_t group_end = 0;
    uint32_t n_end = 0;
    uint32_t m_end = 0;

    if (!ctx || !config || !tile || !packed_weight || !nhwc_input || !zero ||
        !indirection || config->mr != 4U || config->nr != 8U ||
        !tile->batch_size || tile->batch_begin > UINT32_MAX - tile->batch_size ||
        !tile->group_size || tile->group_begin > UINT32_MAX - tile->group_size ||
        !tile->n_size || tile->n_begin > UINT32_MAX - tile->n_size ||
        !tile->m_size || tile->m_begin > UINT32_MAX - tile->m_size ||
        tile->n_begin % config->nr != 0U || tile->m_begin % config->mr != 0U) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    batch_end = tile->batch_begin + tile->batch_size;
    group_end = tile->group_begin + tile->group_size;
    n_end = tile->n_begin + tile->n_size;
    m_end = tile->m_begin + tile->m_size;

    for (uint32_t batch = tile->batch_begin; batch < batch_end; ++batch) {
        for (uint32_t group = tile->group_begin; group < group_end; ++group) {
            for (uint32_t m = tile->m_begin; m < m_end; m += config->mr) {
                const uint32_t m_size = m_end - m < config->mr ?
                    m_end - m : config->mr;

                for (uint32_t n = tile->n_begin; n < n_end; n += config->nr) {
                    const uint32_t n_size = n_end - n < config->nr ?
                        n_end - n : config->nr;
                    const TEE_Result res =
                        ta_execute_conv2d_fp32_indirection_igemm_4x8_range(
                            ctx, packed_weight, packed_weight_bytes,
                            nhwc_input, zero, indirection, indirection_bytes,
                            batch, 1U, group, 1U, n, n_size, m, m_size,
                            relu_clamp);

                    if (res != TEE_SUCCESS) {
                        return res;
                    }
                }
            }
        }
    }
    return TEE_SUCCESS;
}

static TEE_Result execute_packed_conv2d_unit(ta_model_t *model,
                                             ta_partition_t *partition,
                                             const confinfer_model_image_execution_unit_t *unit,
                                             const confinfer_model_image_kernel_config_t *config,
                                             const ta_compute_range_t *tile)
{
    const confinfer_model_image_transform_t *pack_transform = NULL;
    const confinfer_model_image_transform_t *indirection_transform = NULL;
    const confinfer_model_image_memory_region_t *indirection_region = NULL;
    ta_layer_exec_ctx_t ctx;
    ta_value_t *input = NULL;
    ta_param_t *weight = NULL;
    void *nhwc_input = NULL;
    void *indirection = NULL;
    void *zero = NULL;
    bool relu_clamp = false;
#if CONFINFER_TA_ENABLE_UNIT_TIMING
    confinfer_ta_timer_t igemm_timer;
#endif
    TEE_Result res = TEE_SUCCESS;

    if (!model || !partition || !unit ||
        (unit->layer_count != 1U && unit->layer_count != 2U) ||
        unit->layer_begin >= partition->layer_count) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    relu_clamp = config->kernel_id ==
                     CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM ||
                 config->kernel_id ==
                     CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA;
    if ((relu_clamp && unit->layer_count != 2U) ||
        (!relu_clamp && unit->layer_count != 1U) ||
        (relu_clamp && (unit->layer_begin + 1U >= partition->layer_count ||
                        partition->layers[unit->layer_begin + 1U].layer_type !=
                            CONFINFER_LAYER_RELU))) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    for (uint32_t i = 0; i < partition->transform_count; ++i) {
        const confinfer_model_image_transform_t *transform = &partition->transforms[i];

        if (transform->consumer_execution_unit_id == unit->unit_id &&
            transform->kind == CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER) {
            pack_transform = transform;
        } else if (transform->consumer_execution_unit_id == unit->unit_id &&
                   transform->kind ==
                       CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION) {
            indirection_transform = transform;
        }
    }
    if (!pack_transform || !indirection_transform) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    TEE_MemFill(&ctx, 0, sizeof(ctx));
    ctx.model = model;
    ctx.partition = partition;
    ctx.layer = &partition->layers[unit->layer_begin];
    input = ta_backend_input(&ctx, 0);
    weight = ta_backend_param_by_role(&ctx, CONFINFER_PARAM_ROLE_WEIGHT);
    if (relu_clamp) {
        ta_layer_exec_ctx_t relu_ctx = ctx;
        ta_value_t *intermediate = ta_backend_output(&ctx, 0);
        relu_ctx.layer = &partition->layers[unit->layer_begin + 1U];
        if (!intermediate || intermediate->data.ptr ||
            ta_backend_input(&relu_ctx, 0) != intermediate) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
    }
    if (!input || !input->data.ptr || !weight || !weight->data.ptr) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    if (input->data.layout == CONFINFER_MODEL_IMAGE_LAYOUT_NHWC) {
        nhwc_input = input->data.ptr;
    } else if (input->data.layout == CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE) {
        nhwc_input = ta_runtime_region_data(model, partition,
                                            CONFINFER_MODEL_IMAGE_REGION_CONV_NHWC_INPUT, 1);
    } else {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    indirection = ta_runtime_region_data(model, partition,
                                         CONFINFER_MODEL_IMAGE_REGION_CONV_INDIRECTION, 1);
    zero = ta_runtime_region_data(model, partition,
                                  CONFINFER_MODEL_IMAGE_REGION_CONV_ZERO, sizeof(float));
    indirection_region = find_partition_region(
        partition, CONFINFER_MODEL_IMAGE_REGION_CONV_INDIRECTION);
    if (!nhwc_input || !indirection || !zero || !indirection_region ||
        indirection_transform->destination_offset > indirection_region->size ||
        indirection_transform->byte_size > indirection_region->size -
            indirection_transform->destination_offset) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    indirection = (uint8_t *)indirection +
        indirection_transform->destination_offset;
#if CONFINFER_TA_ENABLE_UNIT_TIMING
    confinfer_ta_timer_start(&igemm_timer);
#endif
    if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA ||
        config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA) {
        res = ta_execute_dwconv2d_fp32_9p8c_range(
            &ctx, (const float *)weight->data.ptr, pack_transform->byte_size,
            (const float *)zero, (const float * const *)indirection,
            indirection_transform->byte_size, tile->batch_begin, tile->batch_size,
            tile->n_begin, tile->n_size, tile->m_begin, tile->m_size,
            relu_clamp);
    } else {
        res = execute_packed_conv2d_tile(
            &ctx, config, tile, (const float *)weight->data.ptr,
            pack_transform->byte_size, (const float *)nhwc_input,
            (const float *)zero, (const float * const *)indirection,
            indirection_transform->byte_size, relu_clamp);
    }
#if CONFINFER_TA_ENABLE_UNIT_TIMING
    if (res == TEE_SUCCESS) {
        IMSG("[perf][ta] unit=%u igemm_elapsed_ms=%llu",
             unit->unit_id,
             (unsigned long long)confinfer_ta_timer_elapsed_ms(&igemm_timer));
    }
#endif
    return res;
}

static TEE_Result execute_unit(const ta_backend_t *backend,
                               ta_model_t *model,
                               ta_partition_t *partition,
                               const confinfer_model_image_execution_unit_t *unit,
                               const ta_compute_range_t *tile)
{
    const confinfer_model_image_kernel_config_t *config = NULL;

    if (!unit || unit->kernel_config_id >= partition->kernel_config_count) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    config = &partition->kernel_configs[unit->kernel_config_id];
    switch (config->kernel_id) {
    case CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE:
        return execute_reference_unit(backend, model, partition, unit);
    case CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8:
        return execute_packed_linear_unit(model, partition, unit, config, tile);
    case CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8:
        return execute_fused_linear_relu_unit(model, partition, unit, config, tile);
    case CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8: {
        ta_layer_exec_ctx_t ctx;
        const confinfer_model_image_transform_t *pack = NULL;
        const confinfer_model_image_memory_region_t *region =
            find_partition_region(partition,
                                  CONFINFER_MODEL_IMAGE_REGION_MATMUL_PACKED_RHS);
        const float *packed = region ? (const float *)ta_runtime_region_data(
            model, partition, CONFINFER_MODEL_IMAGE_REGION_MATMUL_PACKED_RHS,
            sizeof(float)) : NULL;
        for (uint32_t i = 0; i < partition->transform_count; ++i) {
            if (partition->transforms[i].consumer_execution_unit_id == unit->unit_id &&
                partition->transforms[i].kind ==
                    CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS) {
                pack = &partition->transforms[i];
                break;
            }
        }
        if (!tile || !pack || !region || !packed || unit->layer_count != 1U ||
            pack->destination_offset > region->size ||
            pack->byte_size > region->size - pack->destination_offset)
            return TEE_ERROR_BAD_PARAMETERS;
        TEE_MemFill(&ctx, 0, sizeof(ctx));
        ctx.model = model; ctx.partition = partition;
        ctx.layer = &partition->layers[unit->layer_begin];
        return ta_execute_matmul_fp32_packed_neon_4x8_range(
            &ctx, packed + pack->destination_offset / sizeof(float),
            pack->byte_size, tile->batch_begin, tile->batch_size,
            tile->n_begin, tile->n_size, tile->m_begin, tile->m_size);
    }
    case CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM:
    case CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM:
    case CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA:
    case CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA:
        return execute_packed_conv2d_unit(model, partition, unit, config, tile);
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON:
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS:
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY:
    case CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY:
    case CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON:
    case CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA:
    case CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON:
    case CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8:
    case CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE:
    case CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C:
    case CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM:
    case CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS:
    case CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS:
    case CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY:
    case CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC:
    case CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW: {
        ta_layer_exec_ctx_t ctx;
        if (!tile || unit->layer_count != 1U ||
            unit->layer_begin >= partition->layer_count)
            return TEE_ERROR_BAD_PARAMETERS;
        TEE_MemFill(&ctx, 0, sizeof(ctx));
        ctx.model = model;
        ctx.partition = partition;
        ctx.layer = &partition->layers[unit->layer_begin];
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW) {
            ta_value_t *input = ta_backend_input(&ctx, 0);
            ta_value_t *output = ta_backend_output(&ctx, 0);
            return input && output && input->data.ptr == output->data.ptr &&
                   input->data.byte_size == output->data.byte_size ?
                       TEE_SUCCESS : TEE_ERROR_BAD_PARAMETERS;
        }
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY)
            return ta_execute_slice_range(&ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON ||
            config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS ||
            config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY)
            return ta_execute_transpose_range(&ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM) {
            for(uint32_t i=0;i<partition->transform_count;++i){
                const confinfer_model_image_transform_t *t=&partition->transforms[i];
                if(t->kind==CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_CSR && t->consumer_execution_unit_id==unit->unit_id){
                    const confinfer_model_image_memory_region_t *region=find_partition_region(partition,t->destination_region_id);
                    uint8_t *base=ta_runtime_region_data(model,partition,t->destination_region_id,1);
                    if(!region || !base || t->destination_offset>region->size || t->byte_size>region->size-t->destination_offset)return TEE_ERROR_BAD_PARAMETERS;
                    return ta_execute_csr(&ctx,base+t->destination_offset,tile->m_begin,tile->m_size);
                }
            }
            return TEE_ERROR_BAD_PARAMETERS;
        }
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS || config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16)
            return ta_execute_sequence(&ctx,tile->m_begin,tile->m_size,true);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16)
            return ta_execute_causal_mask(&ctx,tile->m_begin,tile->m_size,true);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8)
            return ta_execute_rotary(&ctx,tile->m_begin,tile->m_size,true);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS)
            return ta_execute_embedding_rows(&ctx,tile->m_begin,tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY)
            return ta_execute_concat_param_range(&ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC)
            return ta_execute_concat_x32_copy_nc_range(&ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON)
            return ta_execute_relu_fp32_neon_range(&ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8)
            return ta_execute_gelu_fp32_neonfma_u8_range(
                &ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16)
            return ta_execute_tanh_fp32_neonfma_u16_range(
                &ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16)
            return ta_execute_sigmoid_fp32_neonfma_u16_range(
                &ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA)
            return ta_execute_softmax_fp32_neonfma_range(
                &ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON)
            return ta_execute_batchnorm2d_fp32_neon_range(&ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8)
            return ta_execute_batchnorm2d_fp32_nhwc_neon_2x8_range(
                &ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16)
            return ta_execute_layernorm_fp32_neon_u16_range(
                &ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16)
            return ta_execute_groupnorm_fp32_neon_u16_range(
                &ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE ||
            config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE ||
            config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C ||
            config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C) {
            const confinfer_model_image_transform_t *setup = NULL;
            const confinfer_model_image_memory_region_t *region = NULL;
            void *base = NULL;
            for (uint32_t i = 0; i < partition->transform_count; ++i) {
                if (partition->transforms[i].consumer_execution_unit_id == unit->unit_id &&
                    partition->transforms[i].kind ==
                        CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_POOL_INDIRECTION) {
                    setup = &partition->transforms[i]; break;
                }
            }
            region = find_partition_region(partition,
                                           CONFINFER_MODEL_IMAGE_REGION_CONV_INDIRECTION);
            base = region ? ta_runtime_region_data(
                model, partition, CONFINFER_MODEL_IMAGE_REGION_CONV_INDIRECTION,
                sizeof(void *)) : NULL;
            if (!setup || !region || !base || setup->destination_offset > region->size ||
                setup->byte_size > region->size - setup->destination_offset)
                return TEE_ERROR_BAD_PARAMETERS;
            if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE ||
                config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C)
                return ta_execute_maxpool2d_fp32_nhwc_9p4c_range(
                    &ctx, (const float * const *)((uintptr_t)base + setup->destination_offset),
                    setup->byte_size, tile->m_begin, tile->m_size);
            return ta_execute_avgpool2d_fp32_nhwc_9p4c_range(
                &ctx, (const float * const *)((uintptr_t)base + setup->destination_offset),
                setup->byte_size, tile->m_begin, tile->m_size);
        }
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8)
            return ta_execute_add_fp32_neon_u8_range(&ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8)
            return ta_execute_mulc_fp32_neon_u8_range(&ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8)
            return ta_execute_mul_fp32_neon_u8_range(&ctx, tile->m_begin, tile->m_size);
        if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8)
            return ta_execute_bias_add_fp32_neon_u8_range(
                &ctx, tile->m_begin, tile->m_size);
        return TEE_ERROR_NOT_SUPPORTED;
    }
    default:
        return TEE_ERROR_NOT_SUPPORTED;
    }
}

static uint32_t divide_round_up(uint32_t n, uint32_t tile)
{
    return tile ? n / tile + (n % tile != 0U) : 0U;
}

uint32_t ta_backend_compute_tile_count(
    const confinfer_model_image_compute_t *compute)
{
    uint64_t count = 1;

    if (!compute) return 0;
    if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_LINEAR_2D) {
        count = (uint64_t)divide_round_up(compute->range[0], compute->tile[0]) *
            divide_round_up(compute->range[1], compute->tile[1]);
    } else if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_3D) {
        count = (uint64_t)compute->range[0] *
            divide_round_up(compute->range[1], compute->tile[0]) *
            divide_round_up(compute->range[2], compute->tile[1]);
    } else if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D) {
        count = (uint64_t)compute->range[0] * compute->range[1] *
            divide_round_up(compute->range[2], compute->tile[0]) *
            divide_round_up(compute->range[3], compute->tile[1]);
    } else {
        count = divide_round_up(compute->range[0], compute->tile[0]);
    }
    return count <= UINT32_MAX ? (uint32_t)count : 0U;
}

TEE_Result ta_backend_execute_compute_tile(
    const ta_backend_t *backend, ta_model_t *model, ta_partition_t *partition,
    uint32_t compute_index, uint32_t tile_index)
{
    const confinfer_model_image_compute_t *compute = NULL;
    const confinfer_model_image_execution_unit_t *unit = NULL;
    ta_compute_range_t range = { 0 };
    TEE_Result result = TEE_SUCCESS;
#if CONFINFER_TA_ENABLE_UNIT_TIMING
    confinfer_ta_timer_t unit_timer;
    const ta_layer_t *layer = NULL;
    uint32_t kernel_id = 0;
#endif

    if (!backend || !model || !model->is_registered || !partition ||
        !partition->computes || !partition->execution_units ||
        !partition->kernel_configs || compute_index >= partition->compute_count) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    compute = &partition->computes[compute_index];
    if (compute->compute_id != compute_index ||
        compute->execution_unit_id >= partition->execution_unit_count ||
        tile_index >= ta_backend_compute_tile_count(compute)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    unit = &partition->execution_units[compute->execution_unit_id];
    if (unit->layer_begin >= partition->layer_count ||
        unit->kernel_config_id >= partition->kernel_config_count) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
#if CONFINFER_TA_ENABLE_UNIT_TIMING
    layer = &partition->layers[unit->layer_begin];
    kernel_id = partition->kernel_configs[unit->kernel_config_id].kernel_id;
    confinfer_ta_timer_start(&unit_timer);
#endif

    if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_NCHW_TO_NHWC_1D ||
        compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D ||
        compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_PACK_1D) {
        const uint32_t begin = tile_index * compute->tile[0];
        result = ta_runtime_execute_setup_range(
            model, partition, compute, begin,
            compute->range[0] - begin < compute->tile[0] ?
                compute->range[0] - begin : compute->tile[0]);
    } else if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_REFERENCE) {
        result = execute_unit(backend, model, partition, unit, NULL);
    } else if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D) {
        range.m_begin = tile_index * compute->tile[0];
        range.m_size = compute->range[0] - range.m_begin < compute->tile[0] ?
            compute->range[0] - range.m_begin : compute->tile[0];
        result = execute_unit(backend, model, partition, unit, &range);
    } else if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_LINEAR_2D) {
        const uint32_t m_tiles = divide_round_up(compute->range[1], compute->tile[1]);
        const uint32_t n_index = tile_index / m_tiles;
        const uint32_t m_index = tile_index % m_tiles;
        range.n_begin = n_index * compute->tile[0];
        range.n_size = compute->range[0] - range.n_begin < compute->tile[0] ?
            compute->range[0] - range.n_begin : compute->tile[0];
        range.m_begin = m_index * compute->tile[1];
        range.m_size = compute->range[1] - range.m_begin < compute->tile[1] ?
            compute->range[1] - range.m_begin : compute->tile[1];
        result = execute_unit(backend, model, partition, unit, &range);
    } else if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_3D) {
        const uint32_t m_tiles = divide_round_up(compute->range[2], compute->tile[1]);
        const uint32_t n_tiles = divide_round_up(compute->range[1], compute->tile[0]);
        uint32_t index = tile_index;
        const uint32_t m_index = index % m_tiles; index /= m_tiles;
        const uint32_t n_index = index % n_tiles; index /= n_tiles;
        range.batch_begin = index; range.batch_size = 1U;
        range.n_begin = n_index * compute->tile[0];
        range.n_size = compute->range[1] - range.n_begin < compute->tile[0] ?
            compute->range[1] - range.n_begin : compute->tile[0];
        range.m_begin = m_index * compute->tile[1];
        range.m_size = compute->range[2] - range.m_begin < compute->tile[1] ?
            compute->range[2] - range.m_begin : compute->tile[1];
        result = execute_unit(backend, model, partition, unit, &range);
    } else if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D) {
        const uint32_t m_tiles = divide_round_up(compute->range[3], compute->tile[1]);
        const uint32_t n_tiles = divide_round_up(compute->range[2], compute->tile[0]);
        uint32_t index = tile_index;
        const uint32_t m_index = index % m_tiles; index /= m_tiles;
        const uint32_t n_index = index % n_tiles; index /= n_tiles;
        range.group_begin = index % compute->range[1];
        range.batch_begin = index / compute->range[1];
        range.batch_size = range.group_size = 1U;
        range.n_begin = n_index * compute->tile[0];
        range.n_size = compute->range[2] - range.n_begin < compute->tile[0] ?
            compute->range[2] - range.n_begin : compute->tile[0];
        range.m_begin = m_index * compute->tile[1];
        range.m_size = compute->range[3] - range.m_begin < compute->tile[1] ?
            compute->range[3] - range.m_begin : compute->tile[1];
        result = execute_unit(backend, model, partition, unit, &range);
    } else result = TEE_ERROR_BAD_PARAMETERS;
    if (result != TEE_SUCCESS) {
        EMSG("backend compute tile failed: compute=%u tile=%u type=%u transform=%u unit=%u res=0x%x",
             compute_index, tile_index, compute->type, compute->transform_id,
             unit->unit_id, result);
        return result;
    }

#if CONFINFER_TA_ENABLE_UNIT_TIMING
    IMSG("[perf][ta] compute=%u tile=%u type=%u transform=%u unit=%u op=%s "
         "kernel=%u(%s) elapsed_ms=%llu",
         compute_index, tile_index, compute->type, compute->transform_id,
         unit->unit_id,
         unit->layer_count == 1 ? layer_type_name(layer->layer_type) : "fused",
         kernel_id,
         kernel_name(kernel_id),
         (unsigned long long)confinfer_ta_timer_elapsed_ms(&unit_timer));
#endif
    return TEE_SUCCESS;
}

static TEE_Result default_execute_partition(const ta_backend_t *backend,
                                            ta_model_t *model,
                                            ta_partition_t *partition)
{
    uint32_t compute_index = 0;
    TEE_Result result = TEE_SUCCESS;
#if CONFINFER_TA_ENABLE_TIMING
    confinfer_ta_timer_t partition_timer;
#endif

    if (!backend || !model || !partition || !partition->computes ||
        !partition->execution_units || !partition->kernel_configs) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

#if CONFINFER_TA_ENABLE_TIMING
    confinfer_ta_timer_start(&partition_timer);
#endif

    {
        result = ta_runtime_initialize_execution_regions(model, partition);
        if (result != TEE_SUCCESS) {
            goto out;
        }
    }

    for (compute_index = 0; compute_index < partition->compute_count;
         ++compute_index) {
        const uint32_t tile_count = ta_backend_compute_tile_count(
            &partition->computes[compute_index]);

        if (!tile_count) {
            result = TEE_ERROR_BAD_PARAMETERS;
            goto out;
        }
        for (uint32_t tile_index = 0; tile_index < tile_count; ++tile_index) {
            result = ta_backend_execute_compute_tile(
                backend, model, partition, compute_index, tile_index);
            if (result != TEE_SUCCESS) goto out;
        }
    }

#if CONFINFER_TA_ENABLE_TIMING
    IMSG("[perf][ta] partition=%u elapsed_ms=%llu",
         partition->partition_id,
         (unsigned long long)confinfer_ta_timer_elapsed_ms(&partition_timer));
#endif

out:
    return result;
}

static const ta_backend_t g_default_backend = {
    .name = "ta_cpu_ref",
    .execute_partition = default_execute_partition,
    .execute_layer = default_execute_layer,
};

const ta_backend_t *ta_backend_default(void)
{
    return &g_default_backend;
}

TEE_Result ta_backend_execute_partition(const ta_backend_t *backend,
                                        ta_model_t *model,
                                        ta_partition_t *partition)
{
    if (!backend || !backend->execute_partition) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return backend->execute_partition(backend, model, partition);
}

