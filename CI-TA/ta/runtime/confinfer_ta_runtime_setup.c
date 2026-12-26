#include <tee_internal_api.h>

#include <backend/confinfer_ta_backend_common.h>
#include <backend/confinfer_ta_backend_ops.h>
#include <confinfer_ta_runtime.h>
#include <internal/confinfer_ta_runtime_internal.h>

/* SETUP ranges only initialize invocation-local runtime regions. */
TEE_Result ta_runtime_initialize_execution_regions(ta_model_t *model,
                                                   ta_partition_t *part)
{
    const confinfer_model_image_memory_region_t *zero_region =
        ta_runtime_find_partition_memory_region(
            part, CONFINFER_MODEL_IMAGE_REGION_CONV_ZERO);
    void *zero = NULL;

    if (!model || !part) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (!zero_region) {
        return TEE_SUCCESS;
    }
    zero = ta_runtime_partition_region_data(model, part, zero_region);
    if (!zero) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    /* zero is read-only after this point for the whole invocation. */
    TEE_MemFill(zero, 0, zero_region->size);
    return TEE_SUCCESS;
}

TEE_Result ta_runtime_execute_setup_range(
    ta_model_t *model, ta_partition_t *part,
    const confinfer_model_image_compute_t *compute,
    uint32_t range_begin, uint32_t range_size)
{
    const confinfer_model_image_execution_unit_t *unit = NULL;
    const confinfer_model_image_kernel_config_t *config = NULL;
    const confinfer_model_image_transform_t *transform = NULL;
    const confinfer_model_image_memory_region_t *source_region = NULL;
    const confinfer_model_image_memory_region_t *destination_region = NULL;
    const confinfer_model_image_conv_attr_t *attr = NULL;
    ta_layer_exec_ctx_t ctx;
    ta_value_t *input = NULL;
    ta_value_t *output = NULL;
    uint8_t *source = NULL;
    uint8_t *destination = NULL;
    uint32_t source_offset = 0;
    bool fused_conv_relu = false;

    if (!model || !part || !compute || !range_size ||
        range_begin >= compute->range[0] ||
        range_size > compute->range[0] - range_begin ||
        compute->execution_unit_id >= part->execution_unit_count ||
        compute->transform_id >= part->transform_count) {
#if CONFINFER_TA_LOG
        EMSG("setup range: invalid envelope");
#endif
        return TEE_ERROR_BAD_PARAMETERS;
    }
    unit = &part->execution_units[compute->execution_unit_id];
    if (unit->kernel_config_id >= part->kernel_config_count) {
#if CONFINFER_TA_LOG
        EMSG("setup range: invalid kernel config id");
#endif
        return TEE_ERROR_BAD_PARAMETERS;
    }
    config = &part->kernel_configs[unit->kernel_config_id];
    transform = &part->transforms[compute->transform_id];
    fused_conv_relu = config->kernel_id ==
            CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM ||
        config->kernel_id ==
            CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA;
    if ((!fused_conv_relu && unit->layer_count != 1U) ||
        (fused_conv_relu && unit->layer_count != 2U) ||
        unit->layer_begin >= part->layer_count ||
        transform->phase != CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE ||
        transform->consumer_execution_unit_id != unit->unit_id) {
#if CONFINFER_TA_LOG
        EMSG("setup range: invalid unit contract kernel=%u layers=%u kind=%u phase=%u",
             config->kernel_id, unit->layer_count, transform->kind, transform->phase);
#endif
        return TEE_ERROR_BAD_PARAMETERS;
    }
    source_region = ta_runtime_find_partition_memory_region(
        part, transform->source_region_id);
    destination_region = ta_runtime_find_partition_memory_region(
        part, transform->destination_region_id);
    if (!source_region || !destination_region) {
#if CONFINFER_TA_LOG
        EMSG("setup range: missing source/destination region");
#endif
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (transform->destination_offset > destination_region->size ||
        transform->byte_size >
            destination_region->size - transform->destination_offset) {
#if CONFINFER_TA_LOG
        EMSG("setup range: transform exceeds destination region");
#endif
        return TEE_ERROR_BAD_PARAMETERS;
    }

    TEE_MemFill(&ctx, 0, sizeof(ctx));
    ctx.model = model;
    ctx.partition = part;
    ctx.layer = &part->layers[unit->layer_begin];
    input = ta_backend_input(&ctx,
        transform->kind == CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS ? 1U : 0U);
    output = ta_backend_output(&ctx, 0);
    source = ta_runtime_partition_region_data(model, part, source_region);
    destination = ta_runtime_partition_region_data(model, part, destination_region);
    if (!input || !output || !source || !destination) {
#if CONFINFER_TA_LOG
        EMSG("setup range: missing tensor/region input=%p output=%p source=%p destination=%p",
             (void *)input, (void *)output, source, destination);
#endif
        return TEE_ERROR_BAD_PARAMETERS;
    }
    source_offset = transform->source_offset;
    if (source_region->kind == CONFINFER_MODEL_IMAGE_REGION_VALUE) {
        /* input->data.ptr already includes the value's region-relative offset. */
        source = (uint8_t *)input->data.ptr;
        source_offset = 0;
        if (!source) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
    }

    if (transform->kind == CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC) {
        if (input->data.shape.ndim != 4U || input->data.byte_size != transform->byte_size ||
            !compute->tile[0] || range_size != compute->tile[0] || range_begin % range_size)
            return TEE_ERROR_BAD_PARAMETERS;
        return ta_transform_conv2d_fp32_nchw_to_nhwc_range(
            (const float *)(source + source_offset),
            (float *)(destination + transform->destination_offset),
            input->data.shape.dims[0], input->data.shape.dims[1],
            input->data.shape.dims[2], input->data.shape.dims[3],
            range_begin / range_size, compute->tile[1]);
    }

    if (transform->kind == CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION) {
        const confinfer_model_image_memory_region_t *zero_region =
            ta_runtime_find_partition_memory_region(
                part, CONFINFER_MODEL_IMAGE_REGION_CONV_ZERO);
        uint32_t output_pixels = 0;
        uint32_t kernel_elements = 0;
        uint32_t bytes_per_m = 0;
        uint32_t physical_tile_bytes = 0;
        uint32_t logical_m = range_begin;
        uint32_t logical_m_size = range_size;
        float *zero = NULL;
        const bool depthwise = config->kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA ||
            config->kernel_id ==
                CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA;

        attr = (const confinfer_model_image_conv_attr_t *)ta_backend_attr(&ctx, sizeof(*attr));
        if (!attr || !zero_region || !attr->groups ||
            (config->kernel_id !=
                 CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM &&
             config->kernel_id !=
                 CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM &&
             config->kernel_id !=
                 CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA &&
             config->kernel_id !=
                 CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA) ||
            !config->mr ||
            !ta_runtime_mul_u32(output->data.shape.dims[2],
                                output->data.shape.dims[3], &output_pixels) ||
            !output_pixels ||
            !ta_runtime_mul_u32(attr->kernel_size[0], attr->kernel_size[1],
                                &kernel_elements) ||
            !ta_runtime_mul_u32(kernel_elements, sizeof(void *), &bytes_per_m) ||
            !bytes_per_m ||
            !ta_runtime_mul_u32(config->mr, bytes_per_m, &physical_tile_bytes)) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        if (depthwise) {
            if (logical_m >= output->data.shape.dims[2] || logical_m_size != 1U) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
            zero = (float *)ta_runtime_partition_region_data(model, part, zero_region);
            if (!zero) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
            return ta_build_dwconv2d_fp32_compressed_indirection_rows(
                attr, input, output, (const float *)(source + source_offset), zero,
                (const float **)(destination + transform->destination_offset),
                transform->byte_size, logical_m, logical_m_size);
        }
        if (logical_m >= output_pixels ||
            logical_m % config->mr != 0U ||
            logical_m_size > output_pixels - logical_m ||
            (logical_m_size % config->mr && logical_m_size != output_pixels - logical_m) ||
            (uint64_t)(logical_m / config->mr) + 1U + (logical_m_size - 1U) / config->mr >
                transform->byte_size / physical_tile_bytes) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        zero = (float *)ta_runtime_partition_region_data(model, part, zero_region);
        if (!zero) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        return ta_build_conv2d_fp32_indirection_range(
            attr, input, output,
            (const float *)(source + source_offset), zero,
            (const float **)(destination + transform->destination_offset),
            transform->byte_size,
            logical_m, logical_m_size);
    }
    if (transform->kind == CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_POOL_INDIRECTION) {
        confinfer_model_image_pool_attr_t fixed_attr;
        const confinfer_model_image_pool_attr_t *pool_attr = NULL;
        TEE_MemFill(&fixed_attr, 0, sizeof(fixed_attr));
        if (ctx.layer->layer_type == CONFINFER_LAYER_ADAPTIVEMAXPOOL2D ||
            ctx.layer->layer_type == CONFINFER_LAYER_ADAPTIVEAVGPOOL2D) {
            const confinfer_model_image_adaptive_pool_attr_t *adaptive =
                (const confinfer_model_image_adaptive_pool_attr_t *)
                    ta_backend_attr(&ctx, sizeof(*adaptive));
            if (!adaptive || adaptive->return_indices ||
                adaptive->output_ndim == 0U || adaptive->output_ndim > 2U ||
                adaptive->output_size[0] != output->data.shape.dims[2] ||
                (adaptive->output_ndim == 1U ? adaptive->output_size[0] :
                                              adaptive->output_size[1]) !=
                    output->data.shape.dims[3] ||
                !output->data.shape.dims[2] || !output->data.shape.dims[3] ||
                input->data.shape.dims[2] % output->data.shape.dims[2] != 0U ||
                input->data.shape.dims[3] % output->data.shape.dims[3] != 0U)
                return TEE_ERROR_BAD_PARAMETERS;
            fixed_attr.spatial_dim = 2U;
            fixed_attr.kernel_size[0] =
                input->data.shape.dims[2] / output->data.shape.dims[2];
            fixed_attr.kernel_size[1] =
                input->data.shape.dims[3] / output->data.shape.dims[3];
            if ((uint64_t)fixed_attr.kernel_size[0] *
                    fixed_attr.kernel_size[1] <= 1U)
                return TEE_ERROR_BAD_PARAMETERS;
            fixed_attr.stride[0] = fixed_attr.kernel_size[0];
            fixed_attr.stride[1] = fixed_attr.kernel_size[1];
            fixed_attr.dilation[0] = 1U;
            fixed_attr.dilation[1] = 1U;
            fixed_attr.padding_count = 2U;
            pool_attr = &fixed_attr;
        } else {
            pool_attr = (const confinfer_model_image_pool_attr_t *)
                ta_backend_attr(&ctx, sizeof(*pool_attr));
        }
        return ta_build_pool2d_fp32_indirection_range(
            pool_attr, input, output,
            (const float *)(source + source_offset),
            (const float **)(destination + transform->destination_offset),
            transform->byte_size, range_begin, range_size);
    }
    if (transform->kind == CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS) {
        ta_value_t *lhs = ta_backend_input(&ctx, 0);
        const uint32_t rank = lhs ? lhs->data.shape.ndim : 0U;
        const uint32_t k = rank >= 2U && rank <= CONFINFER_VALUE_MAX_DIMS ?
            lhs->data.shape.dims[rank - 1U] : 0U;
        const bool goi = transform->flags == CONFINFER_MATMUL_RHS_GOI;
        if (!k || rank > CONFINFER_VALUE_MAX_DIMS || input->data.shape.ndim != rank ||
            input->data.dtype != CONFINFER_DTYPE_FP32 ||
            input->data.shape.dims[rank - (goi ? 1U : 2U)] != k ||
            transform->flags > CONFINFER_MATMUL_RHS_GOI ||
            source_region->kind != CONFINFER_MODEL_IMAGE_REGION_VALUE ||
            destination_region->kind != CONFINFER_MODEL_IMAGE_REGION_MATMUL_PACKED_RHS ||
            transform->destination_offset % sizeof(float) != 0U)
            return TEE_ERROR_BAD_PARAMETERS;
        const uint32_t n = input->data.shape.dims[rank - (goi ? 2U : 1U)];
        const uint32_t batch = n ? input->data.shape.elem_count / k / n : 0U;
        if (!batch || (uint64_t)batch * k * n * sizeof(float) != input->data.byte_size ||
            transform->source_size != input->data.byte_size)
            return TEE_ERROR_BAD_PARAMETERS;
        const uint32_t cache = part->unit_bindings[compute->execution_unit_id].cache_peer_plus_one;
        uint32_t valid = goi ? n : k;
        if (cache) {
            if (cache > part->execution_unit_count || cache != compute->range[3] ||
                range_size != (n + 7U) / 8U || !range_size || range_begin % range_size)
                return TEE_ERROR_BAD_PARAMETERS;
            const uint32_t layer = part->execution_units[cache - 1U].layer_begin;
            if (layer >= part->layer_count) return TEE_ERROR_BAD_PARAMETERS;
            ctx.layer = &part->layers[layer];
            const ta_param_t *state = ta_backend_param_by_role(&ctx, CONFINFER_PARAM_ROLE_STATE);
            const ta_value_t *length = ta_backend_input(&ctx, 2);
            if (!state || state->role != CONFINFER_PARAM_ROLE_STATE || !state->data.ptr ||
                state->data.byte_size != input->data.byte_size || !length || !length->data.ptr ||
                length->data.byte_size != sizeof(int32_t) || length->data.dtype != CONFINFER_DTYPE_INT32)
                return TEE_ERROR_BAD_PARAMETERS;
            const int32_t rows = *(const int32_t *)length->data.ptr;
            if (rows <= 0 || (uint32_t)rows > valid) return TEE_ERROR_BAD_PARAMETERS;
            valid = (uint32_t)rows;
            source = state->data.ptr;
            source_offset = 0;
        }
        return ta_pack_matmul_rhs_fp32_x8(
            (const float *)(source + source_offset), goi, batch, cache ? valid : 0U, k, n,
            (float *)(destination + transform->destination_offset),
            transform->byte_size, range_begin, range_size);
    }
    return TEE_ERROR_NOT_SUPPORTED;
}
