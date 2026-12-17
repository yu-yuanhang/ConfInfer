#include <backend/confinfer_csr_backend.h>
#include <tee_internal_api.h>

#include <backend/confinfer_ta_backend_ops.h>
#include <confinfer_ta_runtime.h>
#include <confinfer_ta_timer.h>
#include <internal/confinfer_ta_runtime_internal.h>

/* PREPARE transforms are the sole writer of packed parameter storage. */
TEE_Result ta_runtime_apply_prepare_transforms(ta_model_t *model,
                                               ta_partition_t *part)
{
    uint32_t i = 0;
    TEE_Result res = TEE_SUCCESS;

    for (i = 0; i < part->transform_count; ++i) {
        const confinfer_model_image_transform_t *transform = &part->transforms[i];
        const confinfer_model_image_memory_region_t *source = NULL;
        const confinfer_model_image_memory_region_t *destination = NULL;
        const confinfer_model_image_execution_unit_t *unit = NULL;
        const confinfer_model_image_param_desc_t *param_desc = NULL;
        const confinfer_model_image_kernel_config_t *config = NULL;
        ta_layer_t *layer = NULL;
        ta_param_t *weight = NULL;
        uint8_t *source_base = NULL;
        uint8_t *destination_base = NULL;
        uint8_t *temporary = NULL;
        const float *src = NULL;
        float *dst = NULL;

        if (transform->consumer_execution_unit_id >= part->execution_unit_count) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        if (transform->phase != CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE) {
            continue;
        }
        if(transform->kind==CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_CSR){
            res=ta_prepare_csr(model,part,transform);
            if(res!=TEE_SUCCESS)return res;
            continue;
        }
        if (transform->kind != CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        source = ta_runtime_find_partition_memory_region(
            part, transform->source_region_id);
        destination = ta_runtime_find_partition_memory_region(
            part, transform->destination_region_id);
        if (!source || !destination) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        unit = &part->execution_units[transform->consumer_execution_unit_id];
        if (unit->kernel_config_id >= part->kernel_config_count) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        config = &part->kernel_configs[unit->kernel_config_id];
        if (unit->layer_count == 0 || unit->layer_begin >= part->layer_count ||
            unit->layer_count > part->layer_count - unit->layer_begin) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        layer = &part->layers[unit->layer_begin];
        weight = ta_runtime_find_layer_param_by_role(
            part, layer, CONFINFER_PARAM_ROLE_WEIGHT);
        param_desc = ta_model_find_param_desc(model, weight ? weight->param_id : 0);
        if (!weight || !param_desc || weight->data.dtype != CONFINFER_DTYPE_FP32 ||
            !weight->data.ptr || transform->source_offset != param_desc->data_offset ||
            transform->destination_offset != param_desc->data_offset ||
            transform->source_size != param_desc->byte_size ||
            transform->byte_size != param_desc->storage_size) {
            return TEE_ERROR_BAD_PARAMETERS;
        }

        source_base = ta_runtime_partition_region_data(model, part, source);
        destination_base = ta_runtime_partition_region_data(model, part, destination);
        if (!source_base || !destination_base) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        src = (const float *)(source_base + transform->source_offset);
        dst = (float *)(destination_base + transform->destination_offset);
        if (src != (const float *)weight->data.ptr) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        if (layer->layer_type == CONFINFER_LAYER_LINEAR) {
            const confinfer_model_image_linear_attr_t *attr =
                (const confinfer_model_image_linear_attr_t *)layer->attr.ptr;
            const uint32_t nr = 8U;
            uint32_t padded_out = 0;
            ta_param_t *bias = ta_runtime_find_layer_param_by_role(
                part, layer, CONFINFER_PARAM_ROLE_BIAS);
            const float *bias_data = NULL;
            uint64_t scratch_bytes = 0;

            if (!attr || attr->in_features == 0 || attr->out_features == 0 ||
                transform->source_size !=
                    (uint64_t)attr->in_features * attr->out_features * sizeof(float)) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
            padded_out = ((attr->out_features + nr - 1U) / nr) * nr;
            scratch_bytes = (uint64_t)nr * attr->in_features * sizeof(float);
            if ((config->kernel_id !=
                     CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8 &&
                 config->kernel_id !=
                     CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8) ||
                config->mr != 4U || config->nr != nr ||
                (attr->has_bias &&
                 (!bias || !bias->data.ptr ||
                  bias->data.dtype != CONFINFER_DTYPE_FP32 ||
                  bias->data.shape.elem_count != attr->out_features)) ||
                transform->byte_size !=
                    (attr->in_features + 1U) * padded_out * sizeof(float) ||
                scratch_bytes > UINT32_MAX) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
            bias_data = bias ? (const float *)bias->data.ptr : NULL;
            /* 参考 XNNPACK fully-connected-nc.c weights cache：相同 packing 结果只生成一次。 */
            const bool shared = weight->owner_partition_id != part->partition_id;
            ta_partition_t *packing_part = shared ?
                ta_model_find_partition(model, weight->owner_partition_id) : part;
            if (!packing_part || !packing_part->layers ||
                (shared && packing_part == part)) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
            const uint32_t packing_count = shared ? packing_part->transform_count : i;
            bool already_packed = false;
            for (uint32_t j = 0; j < packing_count; ++j) {
                const confinfer_model_image_transform_t *previous =
                    &packing_part->transforms[j];
                if (previous->phase != CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE ||
                    previous->kind != CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER ||
                    (!shared && previous->destination_region_id != transform->destination_region_id) ||
                    previous->destination_offset != transform->destination_offset) continue;
                const confinfer_model_image_execution_unit_t *previous_unit =
                    &packing_part->execution_units[previous->consumer_execution_unit_id];
                ta_layer_t *previous_layer = &packing_part->layers[previous_unit->layer_begin];
                ta_param_t *previous_weight = ta_runtime_find_layer_param_by_role(
                    packing_part, previous_layer, CONFINFER_PARAM_ROLE_WEIGHT);
                ta_param_t *previous_bias = ta_runtime_find_layer_param_by_role(
                    packing_part, previous_layer, CONFINFER_PARAM_ROLE_BIAS);
                const confinfer_model_image_linear_attr_t *previous_attr =
                    (const confinfer_model_image_linear_attr_t *)previous_layer->attr.ptr;
                if (previous_layer->layer_type != CONFINFER_LAYER_LINEAR ||
                    !previous_attr || !previous_weight ||
                    previous_weight->param_id != weight->param_id ||
                    previous_attr->in_features != attr->in_features ||
                    previous_attr->out_features != attr->out_features ||
                    previous_attr->has_bias != attr->has_bias ||
                    (bias ? bias->param_id : 0) != (previous_bias ? previous_bias->param_id : 0) ||
                    previous->source_region_id != transform->source_region_id ||
                    previous->destination_region_id != transform->destination_region_id ||
                    previous->source_offset != transform->source_offset ||
                    previous->source_size != transform->source_size ||
                    previous->byte_size != transform->byte_size) {
                    return TEE_ERROR_BAD_PARAMETERS;
                }
                if (shared) {
                    const confinfer_model_image_kernel_config_t *previous_config =
                        &packing_part->kernel_configs[previous_unit->kernel_config_id];
                    if ((previous_config->kernel_id !=
                             CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8 &&
                         previous_config->kernel_id !=
                             CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8) ||
                        previous_config->mr != 4U || previous_config->nr != nr) {
                        return TEE_ERROR_BAD_PARAMETERS;
                    }
                }
                already_packed = true;
                break;
            }
            if (shared && !already_packed) return TEE_ERROR_BAD_PARAMETERS;
            if (already_packed) continue;
            temporary = TEE_Malloc((size_t)scratch_bytes, 0);
            if (!temporary) {
                return TEE_ERROR_OUT_OF_MEMORY;
            }
            res = ta_pack_linear_fp32_packed_neon_4x8(
                src, bias_data, attr->in_features, attr->out_features, dst,
                (float *)temporary, (uint32_t)scratch_bytes);
            TEE_Free(temporary);
            if (res != TEE_SUCCESS) {
                return res;
            }
        } else if (layer->layer_type == CONFINFER_LAYER_BATCHNORM2D) {
            const confinfer_model_image_batchnorm_attr_t *attr =
                (const confinfer_model_image_batchnorm_attr_t *)layer->attr.ptr;
            const uint32_t channels = attr ? attr->num_features : 0U;
            const uint64_t packed_channels =
                (((uint64_t)channels + 7U) / 8U) * 8U;
            const uint64_t expected_source_size = (uint64_t)channels * sizeof(float);
            const uint64_t expected_packed_size =
                (uint64_t)packed_channels * 2U * sizeof(float);
            ta_param_t *bias = ta_runtime_find_layer_param_by_role(
                part, layer, CONFINFER_PARAM_ROLE_BIAS);
            ta_param_t *mean = ta_runtime_find_layer_param_by_role(
                part, layer, CONFINFER_PARAM_ROLE_RUNNING_MEAN);
            ta_param_t *variance = ta_runtime_find_layer_param_by_role(
                part, layer, CONFINFER_PARAM_ROLE_RUNNING_VAR);

            if (!attr || !channels || !attr->affine || !attr->track_running_stats ||
                (config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON &&
                 config->kernel_id !=
                     CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8) ||
                transform->source_size != expected_source_size ||
                transform->byte_size != expected_packed_size ||
                weight->data.shape.elem_count != channels ||
                !bias || !mean || !variance || !bias->data.ptr || !mean->data.ptr ||
                !variance->data.ptr || bias->data.dtype != CONFINFER_DTYPE_FP32 ||
                mean->data.dtype != CONFINFER_DTYPE_FP32 ||
                variance->data.dtype != CONFINFER_DTYPE_FP32 ||
                bias->data.shape.elem_count != channels ||
                mean->data.shape.elem_count != channels ||
                variance->data.shape.elem_count != channels) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
            temporary = TEE_Malloc((size_t)expected_source_size, 0);
            if (!temporary) return TEE_ERROR_OUT_OF_MEMORY;
            res = ta_pack_batchnorm2d_fp32_c8(
                src, (const float *)bias->data.ptr, (const float *)mean->data.ptr,
                (const float *)variance->data.ptr, attr->eps, channels, dst,
                (uint32_t)expected_packed_size, (float *)temporary,
                (uint32_t)expected_source_size);
            TEE_Free(temporary);
            if (res != TEE_SUCCESS) return res;
        } else if (layer->layer_type == CONFINFER_LAYER_CONV2D) {
            const confinfer_model_image_conv_attr_t *attr =
                (const confinfer_model_image_conv_attr_t *)layer->attr.ptr;
            const uint32_t nr = 8U;
            const uint64_t kernel_size = attr ?
                (uint64_t)attr->kernel_size[0] * attr->kernel_size[1] : 0U;
            const uint32_t in_channels_per_group = attr && attr->groups ?
                attr->in_channels / attr->groups : 0U;
            const uint32_t out_channels_per_group = attr && attr->groups ?
                attr->out_channels / attr->groups : 0U;
            const bool depthwise = config->kernel_id ==
                    CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA ||
                config->kernel_id ==
                    CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA;
            const uint64_t expected_source_size = attr ?
                (uint64_t)attr->out_channels * in_channels_per_group * kernel_size *
                    sizeof(float) : 0U;
            const uint64_t expected_packed_size = attr && out_channels_per_group ?
                (depthwise ?
                    ((uint64_t)(attr->out_channels + nr - 1U) / nr) * nr *
                        (1U + kernel_size) * sizeof(float) :
                    (uint64_t)attr->groups *
                        ((out_channels_per_group + nr - 1U) / nr) * nr *
                        (1U + kernel_size * in_channels_per_group) * sizeof(float)) : 0U;
            /* Depthwise packing is in-place and preserves the complete source
             * tensor before expanding it into the 9p8c layout. Generic IGEMM
             * only needs one NR-wide output-channel block. */
            const uint64_t scratch_bytes = depthwise ? expected_source_size :
                nr * kernel_size * in_channels_per_group * sizeof(float);
            ta_param_t *bias = ta_runtime_find_layer_param_by_role(
                part, layer, CONFINFER_PARAM_ROLE_BIAS);
            const float *bias_data = NULL;

            if (!attr || attr->spatial_dim != 2 || attr->groups == 0 ||
                attr->in_channels == 0 || attr->out_channels == 0 ||
                attr->in_channels % attr->groups != 0 ||
                attr->out_channels % attr->groups != 0 || kernel_size == 0 ||
                in_channels_per_group == 0 || out_channels_per_group == 0 ||
                weight->data.shape.elem_count !=
                    (uint64_t)attr->out_channels * in_channels_per_group * kernel_size ||
                transform->source_size != expected_source_size ||
                transform->byte_size != expected_packed_size || scratch_bytes > UINT32_MAX ||
                (config->kernel_id !=
                     CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM &&
                 config->kernel_id !=
                     CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM &&
                 config->kernel_id !=
                     CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA &&
                 config->kernel_id !=
                     CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA) ||
                config->mr != 4U || config->nr != nr ||
                (depthwise && (kernel_size != 9U || attr->groups != attr->in_channels ||
                               attr->out_channels != attr->in_channels)) ||
                (attr->has_bias &&
                 (!bias || !bias->data.ptr || bias->data.dtype != CONFINFER_DTYPE_FP32 ||
                  bias->data.shape.elem_count != attr->out_channels))) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
            bias_data = bias ? (const float *)bias->data.ptr : NULL;
            temporary = TEE_Malloc((size_t)scratch_bytes, 0);
            if (!temporary) return TEE_ERROR_OUT_OF_MEMORY;
            if (depthwise) {
                res = ta_pack_dwconv2d_fp32_9p8c(
                    src, bias_data, attr->out_channels, dst,
                    (float *)temporary, (uint32_t)scratch_bytes);
            } else {
                res = ta_pack_conv2d_fp32_goki_neon_4x8(
                    src, bias_data, attr->groups, out_channels_per_group,
                    in_channels_per_group, (uint32_t)kernel_size, dst,
                    (float *)temporary, (uint32_t)scratch_bytes);
            }
            TEE_Free(temporary);
            if (res != TEE_SUCCESS) {
                return res;
            }
        } else {
            return TEE_ERROR_NOT_SUPPORTED;
        }
    }

    return TEE_SUCCESS;
}

static bool parameter_source_is_native(ta_model_t *model,
    const confinfer_model_image_param_desc_t *desc)
{
    if (!desc || desc->dtype != CONFINFER_DTYPE_FP32 ||
        desc->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        desc->storage_size != desc->byte_size) return false;
    for (uint32_t p = 0; p < model->partition_count; ++p) {
        ta_partition_t *part = &model->partitions[p];
        for (uint32_t t = 0; t < part->transform_count; ++t) {
            const confinfer_model_image_transform_t *tr = &part->transforms[t];
            if (tr->phase != CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE) continue;
            const confinfer_model_image_memory_region_t *region =
                ta_runtime_find_partition_memory_region(part, tr->destination_region_id);
            if (!region) return false;
            if (region->storage != CONFINFER_MODEL_IMAGE_STORAGE_MODEL_PARAM_DATA) continue;
            const uint64_t begin = (uint64_t)region->offset + tr->destination_offset;
            if (begin < (uint64_t)desc->data_offset + desc->storage_size &&
                desc->data_offset < begin + tr->byte_size) return false;
        }
    }
    return true;
}

TEE_Result ta_runtime_prepare_parameter_views(ta_model_t *model)
{
    const confinfer_model_image_header_t *hdr = ta_model_image_header(model);
    const uint8_t *image = model->image_data;
    const confinfer_model_image_parameter_view_t *views =
        (const void *)(image + hdr->parameter_view_off);
    const confinfer_model_image_parameter_binding_t *bindings =
        (const void *)(image + hdr->parameter_binding_off);
    uint8_t *parameters = (uint8_t *)model->image_data + hdr->param_data_off;
    if (!hdr->parameter_view_count && !hdr->parameter_binding_count) return TEE_SUCCESS;
    if (!hdr->parameter_view_count || !hdr->parameter_binding_count)
        return TEE_ERROR_BAD_PARAMETERS;

    for (uint32_t v = 0; v < hdr->parameter_view_count; ++v) {
        const confinfer_model_image_parameter_view_t *view = &views[v];
        const confinfer_model_image_param_desc_t *w = ta_model_find_param_desc(model, view->weight_id);
        const confinfer_model_image_param_desc_t *b = view->bias_id == CONFINFER_INVALID_PARAM_ID ?
            NULL : ta_model_find_param_desc(model, view->bias_id);
        bool used = false;
        if (!parameter_source_is_native(model, w) || w->ndim != 2 ||
            !w->dims[0] || !w->dims[1] ||
            (uint64_t)w->dims[0] * w->dims[1] * sizeof(float) != w->byte_size ||
            (uint64_t)w->dims[0] * w->dims[1] != w->elem_count ||
            (((uint64_t)w->dims[0] + 7U) / 8U) * 8U *
                ((uint64_t)w->dims[1] + 1U) * sizeof(float) != view->byte_size ||
            (view->bias_id != CONFINFER_INVALID_PARAM_ID &&
             (!parameter_source_is_native(model, b) || b->ndim != 1 ||
              b->dims[0] != w->dims[0] || b->elem_count != w->dims[0] ||
              b->byte_size != (uint64_t)w->dims[0] * sizeof(float))))
            return TEE_ERROR_BAD_PARAMETERS;
        for (uint32_t j = 0; j < v; ++j)
            if (views[j].weight_id == view->weight_id && views[j].bias_id == view->bias_id)
                return TEE_ERROR_BAD_PARAMETERS;
        for (uint32_t j = 0; j < hdr->parameter_binding_count; ++j)
            if (bindings[j].view_id == v) used = true;
        if (!used) return TEE_ERROR_BAD_PARAMETERS;
    }
    for (uint32_t j = 0; j < hdr->parameter_binding_count; ++j) {
        const confinfer_model_image_parameter_binding_t *binding = &bindings[j];
        ta_partition_t *part = ta_model_find_partition(model, binding->partition_id);
        if (!part || binding->reserved0 || binding->view_id >= hdr->parameter_view_count ||
            binding->unit_id >= part->execution_unit_count) return TEE_ERROR_BAD_PARAMETERS;
        const confinfer_model_image_execution_unit_t *unit = &part->execution_units[binding->unit_id];
        const confinfer_model_image_kernel_config_t *config = &part->kernel_configs[unit->kernel_config_id];
        ta_layer_t *layer = &part->layers[unit->layer_begin];
        const confinfer_model_image_linear_attr_t *attr = layer->attr.ptr;
        const confinfer_model_image_parameter_view_t *view = &views[binding->view_id];
        const confinfer_model_image_param_desc_t *desc = ta_model_find_param_desc(model, view->weight_id);
        ta_param_t *w = ta_runtime_find_layer_param_by_role(part, layer, CONFINFER_PARAM_ROLE_WEIGHT);
        ta_param_t *b = ta_runtime_find_layer_param_by_role(part, layer, CONFINFER_PARAM_ROLE_BIAS);
        if ((config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8 &&
             config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8) ||
            config->mr != 4 || config->nr != 8 || layer->layer_type != CONFINFER_LAYER_LINEAR ||
            layer->attr.size != sizeof(*attr) || !attr || !w || w->param_id != view->weight_id ||
            attr->in_features != desc->dims[1] || attr->out_features != desc->dims[0] ||
            !!attr->has_bias != (view->bias_id != CONFINFER_INVALID_PARAM_ID) ||
            (attr->has_bias && (!b || b->param_id != view->bias_id)))
            return TEE_ERROR_BAD_PARAMETERS;
        for (uint32_t t = 0; t < part->transform_count; ++t)
            if (part->transforms[t].consumer_execution_unit_id == unit->unit_id &&
                part->transforms[t].phase == CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE)
                return TEE_ERROR_BAD_PARAMETERS;
        if (!part->packed_parameter_bindings) {
            part->packed_parameter_bindings = TEE_Malloc(
                (size_t)part->execution_unit_count * sizeof(*part->packed_parameter_bindings),
                TEE_MALLOC_FILL_ZERO);
            if (!part->packed_parameter_bindings) return TEE_ERROR_OUT_OF_MEMORY;
        }
        ta_packed_parameter_binding_t *dst = &part->packed_parameter_bindings[binding->unit_id];
        if (dst->data) return TEE_ERROR_BAD_PARAMETERS;
        dst->data = (const float *)(parameters + view->data_offset);
        dst->byte_size = view->byte_size;
    }
    if (model->worker_view) return TEE_SUCCESS;
#if CONFINFER_TA_ENABLE_TIMING
    confinfer_ta_timer_t view_timer;
    confinfer_ta_timer_start(&view_timer);
#endif
    for (uint32_t v = 0; v < hdr->parameter_view_count; ++v) {
        const confinfer_model_image_parameter_view_t *view = &views[v];
        const confinfer_model_image_param_desc_t *w = ta_model_find_param_desc(model, view->weight_id);
        const confinfer_model_image_param_desc_t *b = view->bias_id == CONFINFER_INVALID_PARAM_ID ?
            NULL : ta_model_find_param_desc(model, view->bias_id);
        const uint64_t scratch_size = (uint64_t)w->dims[1] * 8U * sizeof(float);
        if (scratch_size > UINT32_MAX) return TEE_ERROR_BAD_PARAMETERS;
        float *scratch = TEE_Malloc((size_t)scratch_size, 0);
        if (!scratch) return TEE_ERROR_OUT_OF_MEMORY;
        TEE_Result res = ta_pack_linear_fp32_packed_neon_4x8(
            (const float *)(parameters + w->data_offset),
            b ? (const float *)(parameters + b->data_offset) : NULL,
            w->dims[1], w->dims[0], (float *)(parameters + view->data_offset),
            scratch, (uint32_t)scratch_size);
        TEE_Free(scratch);
        if (res != TEE_SUCCESS) return res;
    }
#if CONFINFER_TA_ENABLE_TIMING
    IMSG("[perf][ta] parameter_views=%u transform_elapsed_ms=%llu",
         hdr->parameter_view_count, (unsigned long long)confinfer_ta_timer_elapsed_ms(&view_timer));
#endif
    return TEE_SUCCESS;
}
