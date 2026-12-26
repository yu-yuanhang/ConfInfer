#include <confinfer_causal_mask.h>
#include <backend/confinfer_csr_backend.h>
#include <confinfer_concat_param.h>
#include <confinfer_embedding.h>
#include <confinfer_rope.h>
#include <confinfer_slice.h>
#include <confinfer_transpose.h>
#include <stdbool.h>
#include <stdint.h>

#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>

#include <backend/confinfer_ta_backend_common.h>
#include <confinfer_ta_runtime.h>
#include <confinfer_ta_timer.h>
#include <internal/confinfer_ta_runtime_internal.h>

static ta_model_store_t g_model_store;

/*
 * compute 表来自不可信 Image。限制只约束单个 partition 的静态描述规模，
 * 不约束 tensor 字节数；这样 prepare 的验证内存和最坏循环次数都有上界。
 */
/*
 * image 描述符规整为较小的 runtime 数据形态
 * 避免 backend 在执行期间反复解析原始 image 结构
 */
static void ta_data_init_from_value_desc(ta_data_t *dst,
                                         const confinfer_model_image_value_desc_t *src,
                                         void *buffer)
{
    uint32_t i = 0;

    TEE_MemFill(dst, 0, sizeof(*dst));
    dst->shape.elem_count = src->elem_count;
    dst->shape.ndim = src->ndim;
    for (i = 0; i < src->ndim && i < CONFINFER_VALUE_MAX_DIMS; ++i) {
        dst->shape.dims[i] = src->dims[i];
    }
    dst->dtype = src->dtype;
    dst->location = src->location;
    dst->flags = src->flags;
    dst->layout = src->layout;
    dst->byte_size = src->byte_size;
    dst->ptr = buffer;
}

static void ta_data_init_from_param_desc(ta_data_t *dst,
                                         const confinfer_model_image_param_desc_t *src,
                                         const void *buffer)
{
    uint32_t i = 0;

    TEE_MemFill(dst, 0, sizeof(*dst));
    dst->shape.elem_count = src->elem_count;
    dst->shape.ndim = src->ndim;
    for (i = 0; i < src->ndim && i < CONFINFER_VALUE_MAX_DIMS; ++i) {
        dst->shape.dims[i] = src->dims[i];
    }
    dst->dtype = src->dtype;
    dst->location = src->location;
    dst->flags = src->flags;
    dst->layout = src->layout;
    dst->byte_size = src->byte_size;
    dst->ptr = (void *)buffer;
}

static void ta_release_layer(ta_layer_t *layer)
{
    if (!layer) {
        return;
    }
    TEE_MemFill(layer, 0, sizeof(*layer));
}

static void ta_release_value(ta_value_t *value)
{
    if (!value) {
        return;
    }
    TEE_MemFill(value, 0, sizeof(*value));
}

static void ta_release_model_image(ta_model_t *model)
{
    uint32_t i = 0;

    if (!model) {
        return;
    }
    /*
     * 先释放 runtime 视图 再释放原始 image
     * 因为视图中的许多指针有意指向 image 所拥有的字节
     */
    if (model->partitions) {
        for (i = 0; i < model->partition_count; ++i) {
            ta_partition_release(&model->partitions[i]);
        }
        TEE_Free(model->partitions);
    }
    model->partitions = NULL;
    if (model->image_data && model->image_owned) {
        TEE_Free(model->image_data);
    }
    model->image_data = NULL;
    model->image_size = 0;
    model->image_owned = 0;
    model->worker_view = 0;
    model->image_mapping_size = 0;
    model->region_handle = 0;
    model->region_flags = 0;
    model->partition_count = 0;
    model->param_count = 0;
    model->is_registered = 0;
}

static bool image_range_ok(size_t total_size, size_t offset, size_t span)
{
    return offset <= total_size && span <= total_size - offset;
}

static bool image_offset_is_aligned(uint32_t offset)
{
    return offset % CONFINFER_MODEL_IMAGE_ALIGNMENT == 0;
}

static bool image_pointer_is_aligned(const void *pointer)
{
    return pointer && (uintptr_t)pointer % CONFINFER_MODEL_IMAGE_ALIGNMENT == 0;
}

static bool image_align_up_u32(uint32_t value, uint32_t alignment,
                               uint32_t *aligned)
{
    if (!aligned || !alignment || value > UINT32_MAX - (alignment - 1u)) {
        return false;
    }
    *aligned = (value + alignment - 1u) / alignment * alignment;
    return true;
}

static bool image_mul_u32(uint32_t count, uint32_t element_size,
                          uint32_t *span)
{
    if (!span || (element_size && count > UINT32_MAX / element_size)) {
        return false;
    }
    *span = count * element_size;
    return true;
}

bool ta_runtime_align_up_u32(uint32_t value, uint32_t alignment,
                             uint32_t *aligned)
{
    return image_align_up_u32(value, alignment, aligned);
}

bool ta_runtime_mul_u32(uint32_t count, uint32_t element_size,
                        uint32_t *result)
{
    return image_mul_u32(count, element_size, result);
}

/* 按 writer 的固定顺序重算一个对齐块，拒绝范围内空洞、重叠和重排。 */
static bool image_take_aligned_block(uint32_t *cursor, uint32_t actual_offset,
                                     uint32_t span, uint32_t limit)
{
    uint32_t expected_offset = 0;

    if (!cursor || !image_align_up_u32(*cursor,
                                       CONFINFER_MODEL_IMAGE_ALIGNMENT,
                                       &expected_offset) ||
        actual_offset != expected_offset || actual_offset > limit ||
        span > limit - actual_offset) {
        return false;
    }
    *cursor = actual_offset + span;
    return true;
}

static TEE_Result validate_model_image_header(const confinfer_model_image_header_t *hdr,
                                              size_t image_size)
{
    uint32_t i = 0;
    const confinfer_model_image_partition_entry_t *entries = NULL;
    uint32_t table_span = 0;
    uint32_t param_desc_span = 0;
    uint32_t view_span = 0, binding_span = 0;
    const confinfer_model_image_parameter_view_t *views = NULL;
    uint32_t expected_static = 0;
    uint32_t expected_runtime = 0, state_cursor = 0;
    uint32_t runtime_used = 0;

    if (!hdr) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (hdr->magic != CONFINFER_MODEL_IMAGE_MAGIC ||
        hdr->version_major != CONFINFER_MODEL_IMAGE_VERSION_MAJOR ||
        hdr->version_minor != CONFINFER_MODEL_IMAGE_VERSION_MINOR ||
        hdr->header_size < sizeof(*hdr) ||
        hdr->total_size != image_size ||
        hdr->model_id == CONFINFER_INVALID_MODEL_ID ||
        !hdr->execution_slot_count ||
        hdr->execution_slot_count > CONFINFER_PARALLEL_MAX_WORKERS ||
        hdr->reserved0 ||
        !image_pointer_is_aligned(hdr)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    if (hdr->header_size != sizeof(*hdr) ||
        !hdr->static_span_size || !hdr->runtime_span_size ||
        hdr->static_span_size != hdr->runtime_span_offset ||
        hdr->static_span_size % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
        hdr->runtime_span_offset % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
        hdr->runtime_span_size % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
        !image_range_ok(image_size, hdr->runtime_span_offset,
                        hdr->runtime_span_size) ||
        hdr->runtime_span_size != hdr->total_size - hdr->runtime_span_offset) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    /* profile 选择 Image 执行语义，exec_mode 必须声明匹配的入口。 */
    if (hdr->plan_profile != CONFINFER_MODEL_IMAGE_PLAN_REFERENCE &&
        hdr->plan_profile != CONFINFER_MODEL_IMAGE_PLAN_SINGLE_CORE &&
        hdr->plan_profile != CONFINFER_MODEL_IMAGE_PLAN_SINGLE_CORE_FUSED &&
        hdr->plan_profile != CONFINFER_MODEL_IMAGE_PLAN_DYNAMIC_DATA &&
        hdr->plan_profile != CONFINFER_MODEL_IMAGE_PLAN_PARALLEL) {
        return TEE_ERROR_NOT_SUPPORTED;
    }
    if ((hdr->plan_profile == CONFINFER_MODEL_IMAGE_PLAN_PARALLEL &&
         hdr->exec_mode != CONFINFER_MODEL_IMAGE_EXEC_TEE_PARALLEL &&
         hdr->exec_mode !=
             CONFINFER_MODEL_IMAGE_EXEC_TEE_PARALLEL_TRUSTSPAN) ||
        (hdr->plan_profile != CONFINFER_MODEL_IMAGE_PLAN_PARALLEL &&
         hdr->exec_mode != CONFINFER_MODEL_IMAGE_EXEC_TEE_SINGLE)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (hdr->plan_profile != CONFINFER_MODEL_IMAGE_PLAN_PARALLEL &&
        hdr->execution_slot_count != 1U) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    if (!image_mul_u32(hdr->partition_count, sizeof(*entries), &table_span) ||
        !image_mul_u32(hdr->param_desc_count,
                       sizeof(confinfer_model_image_param_desc_t),
                       &param_desc_span)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (hdr->partition_table_size != table_span ||
        !image_align_up_u32(sizeof(*hdr), CONFINFER_MODEL_IMAGE_ALIGNMENT,
                            &expected_static) ||
        hdr->partition_table_off != expected_static) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (!image_align_up_u32(hdr->partition_table_off + table_span,
                            CONFINFER_MODEL_IMAGE_ALIGNMENT,
                            &expected_static) ||
        hdr->param_desc_off != expected_static) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (!image_range_ok(hdr->static_span_size, hdr->partition_table_off, table_span) ||
        !image_range_ok(hdr->static_span_size, hdr->param_desc_off, param_desc_span) ||
        !image_range_ok(hdr->static_span_size, hdr->param_data_off,
                        hdr->param_data_size) ||
        !image_offset_is_aligned(hdr->partition_table_off) ||
        !image_offset_is_aligned(hdr->param_desc_off) ||
        !image_offset_is_aligned(hdr->param_data_off)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    if (hdr->parameter_view_count > CONFINFER_MODEL_IMAGE_MAX_COMPUTES ||
        hdr->parameter_binding_count > CONFINFER_MODEL_IMAGE_MAX_COMPUTES ||
        !image_mul_u32(hdr->parameter_view_count, sizeof(*views), &view_span) ||
        !image_mul_u32(hdr->parameter_binding_count,
                      sizeof(confinfer_model_image_parameter_binding_t), &binding_span) ||
        !image_align_up_u32(hdr->param_desc_off + param_desc_span,
                           CONFINFER_MODEL_IMAGE_ALIGNMENT, &expected_static) ||
        hdr->parameter_view_off != expected_static ||
        !image_range_ok(hdr->static_span_size, hdr->parameter_view_off, view_span) ||
        !image_align_up_u32(hdr->parameter_view_off + view_span,
                           CONFINFER_MODEL_IMAGE_ALIGNMENT, &expected_static) ||
        hdr->parameter_binding_off != expected_static ||
        !image_range_ok(hdr->static_span_size, hdr->parameter_binding_off, binding_span))
        return TEE_ERROR_BAD_PARAMETERS;
    views = (const confinfer_model_image_parameter_view_t *)
        ((const uint8_t *)hdr + hdr->parameter_view_off);
    entries = (const confinfer_model_image_partition_entry_t *)
        (((const uint8_t *)hdr) + hdr->partition_table_off);
    {
        const confinfer_model_image_param_desc_t *descs =
            (const confinfer_model_image_param_desc_t *)
            (((const uint8_t *)hdr) + hdr->param_desc_off);
        uint32_t param_cursor = 0;

        for (i = 0; i < hdr->param_desc_count; ++i) {
            const bool state=descs[i].role==CONFINFER_PARAM_ROLE_STATE;
            if (descs[i].param_id == CONFINFER_INVALID_PARAM_ID ||
                descs[i].storage_size < descs[i].byte_size ||
                (state && descs[i].storage_size!=descs[i].byte_size) ||
                !image_take_aligned_block(state?&state_cursor:&param_cursor,
                                          descs[i].data_offset,
                                          descs[i].storage_size,
                                          state?hdr->runtime_span_size:hdr->param_data_size)) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
            for (uint32_t j = 0; j < i; ++j) {
                if (descs[j].param_id == descs[i].param_id) {
                    return TEE_ERROR_BAD_PARAMETERS;
                }
            }
        }
        for (i = 0; i < hdr->parameter_view_count; ++i) {
            if (views[i].family != CONFINFER_PARAMETER_VIEW_FP32_GOI_X8 ||
                views[i].flags || views[i].reserved0 || views[i].reserved1 || !views[i].byte_size ||
                !image_take_aligned_block(&param_cursor, views[i].data_offset,
                                         views[i].byte_size, hdr->param_data_size))
                return TEE_ERROR_BAD_PARAMETERS;
        }
        if (param_cursor != hdr->param_data_size) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
    }
    if (!image_align_up_u32(hdr->parameter_binding_off + binding_span,
                            CONFINFER_MODEL_IMAGE_ALIGNMENT,
                            &expected_static)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if(!image_align_up_u32(state_cursor,CONFINFER_MODEL_IMAGE_PAGE_SIZE,&state_cursor) || state_cursor>hdr->runtime_span_size)return TEE_ERROR_BAD_PARAMETERS;
    expected_runtime = hdr->runtime_span_offset+state_cursor;
    for (i = 0; i < hdr->partition_count; ++i) {
        const confinfer_partition_image_header_t *part_hdr = NULL;
        uint32_t j = 0;

        if (!image_align_up_u32(expected_static, CONFINFER_MODEL_IMAGE_ALIGNMENT,
                                &expected_static) ||
            !image_align_up_u32(expected_runtime, CONFINFER_MODEL_IMAGE_PAGE_SIZE,
                                &expected_runtime) ||
            entries[i].partition_id == CONFINFER_INVALID_PARTITION_ID ||
            entries[i].static_off != expected_static ||
            entries[i].runtime_off != expected_runtime ||
            entries[i].static_size < sizeof(*part_hdr) ||
            !entries[i].runtime_size ||
            !image_offset_is_aligned(entries[i].static_off) ||
            entries[i].runtime_off % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
            entries[i].runtime_size % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
            !image_range_ok(hdr->static_span_size, entries[i].static_off,
                            entries[i].static_size) ||
            entries[i].runtime_off < hdr->runtime_span_offset ||
            !image_range_ok(image_size, entries[i].runtime_off,
                            entries[i].runtime_size)) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        for (j = 0; j < i; ++j) {
            if (entries[j].partition_id == entries[i].partition_id) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
        }
        part_hdr = (const confinfer_partition_image_header_t *)
            (((const uint8_t *)hdr) + entries[i].static_off);
        if (part_hdr->magic != CONFINFER_PARTITION_IMAGE_MAGIC ||
            part_hdr->version_major != CONFINFER_MODEL_IMAGE_VERSION_MAJOR ||
            part_hdr->version_minor != CONFINFER_MODEL_IMAGE_VERSION_MINOR ||
            part_hdr->partition_id != entries[i].partition_id ||
            part_hdr->static_size != entries[i].static_size ||
            part_hdr->runtime_data_size != entries[i].runtime_size) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        if (entries[i].static_size > UINT32_MAX - expected_static ||
            entries[i].runtime_size > UINT32_MAX - expected_runtime) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        expected_static += entries[i].static_size;
        expected_runtime += entries[i].runtime_size;
    }
    runtime_used = expected_runtime - hdr->runtime_span_offset;
    if (!image_align_up_u32(expected_static, CONFINFER_MODEL_IMAGE_ALIGNMENT,
                            &expected_static) ||
        hdr->param_data_off != expected_static ||
        hdr->param_data_size > UINT32_MAX - hdr->param_data_off ||
        !image_align_up_u32(hdr->param_data_off + hdr->param_data_size,
                            CONFINFER_MODEL_IMAGE_PAGE_SIZE,
                            &expected_static) ||
        expected_static != hdr->static_span_size ||
        !image_align_up_u32(runtime_used, CONFINFER_MODEL_IMAGE_PAGE_SIZE,
                            &expected_runtime) ||
        (runtime_used ? expected_runtime : CONFINFER_MODEL_IMAGE_PAGE_SIZE) !=
            hdr->runtime_span_size) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    return TEE_SUCCESS;
}

ta_partition_t *ta_model_find_partition(ta_model_t *model,
                                        confinfer_partition_id_t partition_id)
{
    uint32_t i = 0;

    if (!model || !model->partitions) {
        return NULL;
    }
    for (i = 0; i < model->partition_count; ++i) {
        if (model->partitions[i].partition_id == partition_id) {
            return &model->partitions[i];
        }
    }
    return NULL;
}

void ta_runtime_init(void)
{
    static bool initialized = false;

    if (initialized) {
        return;
    }
    TEE_MemFill(&g_model_store, 0, sizeof(g_model_store));
    initialized = true;
}

void ta_runtime_deinit(void)
{
    ta_model_store_t *store = &g_model_store;

    while (store->model_count > 0) {
        ta_model_release(store->models[store->model_count - 1]);
    }
    TEE_MemFill(store, 0, sizeof(*store));
}

ta_model_store_t *ta_runtime_store(void)
{
    ta_runtime_init();
    return &g_model_store;
}

ta_model_t *ta_model_find(confinfer_model_id_t model_id)
{
    ta_model_store_t *store = ta_runtime_store();
    uint32_t i = 0;

    for (i = 0; i < store->model_count; ++i) {
        if (store->models[i] && store->models[i]->model_id == model_id) {
            return store->models[i];
        }
    }
    return NULL;
}

TEE_Result ta_model_ensure(confinfer_model_id_t model_id, ta_model_t **out_model)
{
    ta_model_store_t *store = ta_runtime_store();
    ta_model_t *model = NULL;

    if (!out_model || model_id == CONFINFER_INVALID_MODEL_ID) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    model = ta_model_find(model_id);
    if (model) {
        *out_model = model;
        return TEE_SUCCESS;
    }
    if (store->model_count >= CONFINFER_TA_MAX_MODELS) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }

    model = TEE_Malloc(sizeof(*model), TEE_MALLOC_FILL_ZERO);
    if (!model) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    model->model_id = model_id;
    store->models[store->model_count++] = model;
    *out_model = model;
    return TEE_SUCCESS;
}

// 不管是 trustspan=1 还是 默认条件下
// ta_model_load_image / ta_model_attach_image 都会统一调用 ta_model_install_image
static TEE_Result ta_model_install_image(
    ta_model_t *model,
    void *image_data,
    size_t image_size,
    size_t image_mapping_size,
    uint32_t image_owned,
    uint32_t worker_view)
{
    const confinfer_model_image_header_t *hdr =
        (const confinfer_model_image_header_t *)image_data;
    const confinfer_model_image_partition_entry_t *entries = NULL;
    TEE_Result res = TEE_SUCCESS;
    uint32_t i = 0;

    ta_release_model_image(model);
    model->model_id = hdr->model_id;
    model->flags = hdr->flags;
    model->partition_count = hdr->partition_count;
    model->param_count = hdr->param_desc_count;
    model->image_data = image_data;
    model->image_size = (uint32_t)image_size;
    model->image_owned = image_owned;
    model->worker_view = worker_view;
    model->image_mapping_size = image_mapping_size;
    model->is_registered = 1;
    if (model->partition_count == 0) {
        return TEE_SUCCESS;
    }

    model->partitions = TEE_Malloc(model->partition_count * sizeof(*model->partitions),
                                   TEE_MALLOC_FILL_ZERO);
    if (!model->partitions) {
        ta_release_model_image(model);
        return TEE_ERROR_OUT_OF_MEMORY;
    }

    entries = (const confinfer_model_image_partition_entry_t *)
        (((const uint8_t *)model->image_data) + hdr->partition_table_off);
    for (i = 0; i < model->partition_count; ++i) {
        res = ta_model_materialize_partition(model,
                                             entries[i].partition_id,
                                             &model->partitions[i]);
        if (res != TEE_SUCCESS) {
            ta_release_model_image(model);
            return res;
        }
    }
    res = ta_runtime_prepare_parameter_views(model);
    if (res != TEE_SUCCESS) ta_release_model_image(model);
    return res;
}

// 默认 ta_model_load_image() 仍然复制 Image 并由 TA 释放
TEE_Result ta_model_load_image(ta_model_t *model,
                               const void *image_data,
                               size_t image_size)
{
    const confinfer_model_image_header_t *hdr =
        (const confinfer_model_image_header_t *)image_data;
    void *image_copy = NULL;
    TEE_Result res = TEE_SUCCESS;

    if (!model || !image_data || image_size < sizeof(*hdr)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    res = validate_model_image_header(hdr, image_size);
    if (res != TEE_SUCCESS) {
        return res;
    }

    image_copy = TEE_Malloc(image_size, TEE_MALLOC_FILL_ZERO);
    if (!image_copy) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    ta_copy_bytes(image_copy, image_data, image_size);

    return ta_model_install_image(model, image_copy, image_size, image_size, 1,
                                  0);
}

// TrustSpan 后续调用 ta_model_attach_image() 时不分配 不复制
// 也不会在 unload 时错误 TEE_Free Span 映射
TEE_Result ta_model_attach_image(ta_model_t *model,
                                 void *image_data,
                                 size_t image_size,
                                 size_t image_mapping_size)
{
    const confinfer_model_image_header_t *hdr =
        (const confinfer_model_image_header_t *)image_data;
    TEE_Result res = TEE_SUCCESS;

    if (!model || !image_data || image_size < sizeof(*hdr) ||
        image_mapping_size < image_size) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    res = validate_model_image_header(hdr, image_size);
    if (res != TEE_SUCCESS) {
        return res;
    }

    return ta_model_install_image(model, image_data, image_size,
                                  image_mapping_size, 0, 0);
}

TEE_Result ta_model_attach_worker_image(ta_model_t *model,
                                        void *image_data,
                                        size_t image_size,
                                        size_t image_mapping_size)
{
    const confinfer_model_image_header_t *header = image_data;
    TEE_Result result = TEE_SUCCESS;

    if (!model || !image_data || image_size < sizeof(*header) ||
        image_mapping_size < image_size || header->model_id != model->model_id) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    result = validate_model_image_header(header, image_size);
    if (result != TEE_SUCCESS) {
        return result;
    }
    return ta_model_install_image(model, image_data, image_size,
                                  image_mapping_size, 0, 1);
}

const confinfer_model_image_header_t *ta_model_image_header(const ta_model_t *model)
{
    if (!model || !model->image_data || model->image_size < sizeof(confinfer_model_image_header_t)) {
        return NULL;
    }
    return (const confinfer_model_image_header_t *)model->image_data;
}

const confinfer_model_image_partition_entry_t *ta_model_partition_entry(
    const ta_model_t *model,
    confinfer_partition_id_t partition_id)
{
    const confinfer_model_image_header_t *hdr = ta_model_image_header(model);
    const confinfer_model_image_partition_entry_t *entries = NULL;
    uint32_t i = 0;

    if (!hdr) {
        return NULL;
    }
    entries = (const confinfer_model_image_partition_entry_t *)
        (((const uint8_t *)hdr) + hdr->partition_table_off);
    for (i = 0; i < hdr->partition_count; ++i) {
        if (entries[i].partition_id == partition_id) {
            return &entries[i];
        }
    }
    return NULL;
}

const confinfer_model_image_param_desc_t *ta_model_param_descs(const ta_model_t *model)
{
    const confinfer_model_image_header_t *hdr = ta_model_image_header(model);

    if (!hdr || hdr->param_desc_count == 0) {
        return NULL;
    }
    return (const confinfer_model_image_param_desc_t *)
        (((const uint8_t *)hdr) + hdr->param_desc_off);
}

const uint8_t *ta_model_param_data(const ta_model_t *model)
{
    const confinfer_model_image_header_t *hdr = ta_model_image_header(model);

    if (!hdr || hdr->param_data_size == 0) {
        return NULL;
    }
    return ((const uint8_t *)hdr) + hdr->param_data_off;
}

const uint8_t *ta_model_partition_static_data(
    const ta_model_t *model,
    const confinfer_model_image_partition_entry_t *entry)
{
    const confinfer_model_image_header_t *hdr = ta_model_image_header(model);

    if (!hdr || !entry || entry->static_size == 0) {
        return NULL;
    }
    return ((const uint8_t *)hdr) + entry->static_off;
}

const confinfer_model_image_param_desc_t *ta_model_find_param_desc(
    const ta_model_t *model,
    confinfer_param_id_t param_id)
{
    const confinfer_model_image_header_t *hdr = ta_model_image_header(model);
    const confinfer_model_image_param_desc_t *descs = ta_model_param_descs(model);
    uint32_t i = 0;

    if (!hdr || !descs || param_id == CONFINFER_INVALID_PARAM_ID) {
        return NULL;
    }
    for (i = 0; i < hdr->param_desc_count; ++i) {
        if (descs[i].param_id == param_id) {
            return &descs[i];
        }
    }
    return NULL;
}

const void *ta_model_param_buffer(const ta_model_t *model,
                                  const confinfer_model_image_param_desc_t *desc)
{
    const confinfer_model_image_header_t *hdr = ta_model_image_header(model);
    const uint8_t *data = ta_model_param_data(model);

    if (!hdr || !desc) {
        return NULL;
    }
    if (desc->byte_size == 0) {
        return NULL;
    }
    if(desc->role==CONFINFER_PARAM_ROLE_STATE) {
        if(desc->storage_size!=desc->byte_size || !image_offset_is_aligned(desc->data_offset) ||
           desc->data_offset>hdr->runtime_span_size || desc->storage_size>hdr->runtime_span_size-desc->data_offset)return NULL;
        return (const uint8_t*)hdr+hdr->runtime_span_offset+desc->data_offset;
    }
    if (!data || desc->storage_size < desc->byte_size ||
        !image_offset_is_aligned(desc->data_offset) ||
        desc->data_offset > hdr->param_data_size ||
        desc->storage_size > hdr->param_data_size - desc->data_offset) {
        return NULL;
    }
    return data + desc->data_offset;
}

static bool reference_value_ref_slice_matches(
    const confinfer_model_image_value_ref_t *actual,
    const confinfer_model_image_value_ref_t *expected,
    uint32_t count)
{
    uint32_t i = 0;

    for (i = 0; i < count; ++i) {
        if (actual[i].value_id != expected[i].value_id) {
            return false;
        }
    }
    return true;
}

/*
 * 普通 unit 仍按单 layer 校验. fused unit 只接受当前实现的
 * Linear -> ReLU 组合。compute range 可以顺序执行或由 TEE-resident
 * execution slots 并行领取 tile。
 */
static const confinfer_model_image_memory_region_t *find_memory_region(
    const ta_partition_image_view_t *view, uint32_t region_id)
{
    uint32_t i = 0;

    for (i = 0; i < view->header->memory_region_count; ++i) {
        if (view->memory_regions[i].region_id == region_id) {
            return &view->memory_regions[i];
        }
    }
    return NULL;
}

static bool is_packed_linear_kernel(uint32_t kernel_id)
{
    return kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8;
}

static bool is_fused_linear_relu_kernel(uint32_t kernel_id)
{
    return kernel_id ==
        CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8;
}

static bool is_fused_conv_relu_kernel(uint32_t kernel_id)
{
    return kernel_id ==
               CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM ||
           kernel_id ==
               CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA;
}

static bool is_depthwise_kernel(uint32_t kernel_id)
{
    return kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA ||
           kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA;
}

static bool is_packed_conv2d_kernel(uint32_t kernel_id)
{
    return kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM ||
           kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA ||
           is_fused_conv_relu_kernel(kernel_id);
}

static const confinfer_model_image_value_desc_t *find_value_desc(
    const ta_partition_image_view_t *view, confinfer_value_id_t value_id)
{
    uint32_t i = 0;

    if (!view || !view->values || value_id == 0) {
        return NULL;
    }
    for (i = 0; i < view->header->value_count; ++i) {
        if (view->values[i].value_id == value_id) {
            return &view->values[i];
        }
    }
    return NULL;
}

static bool value_storage_is_valid(
    const ta_partition_image_view_t *view,
    const confinfer_model_image_value_desc_t *value)
{
    const confinfer_model_image_memory_region_t *value_region = NULL;

    if (!view || !view->header || !value) {
        return false;
    }

    if (value->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE &&
        value->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NHWC) {
        return false;
    }

    if (value->storage == CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA) {
        value_region = find_memory_region(
            view, CONFINFER_MODEL_IMAGE_REGION_VALUE);
        return value_region &&
               value_region->kind == CONFINFER_MODEL_IMAGE_REGION_VALUE &&
               value_region->storage ==
                   CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME &&
               (value_region->flags &
                CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED) &&
               image_offset_is_aligned(value->data_offset) &&
               value->data_offset >= value_region->offset &&
               value->data_offset - value_region->offset <= value_region->size &&
               value->byte_size <= value_region->size -
                   (value->data_offset - value_region->offset);
    }
    if (value->storage == CONFINFER_MODEL_IMAGE_VALUE_STORAGE_ELIDED) {
        return value->role == CONFINFER_MODEL_IMAGE_VALUE_INTERNAL &&
               value->data_offset == CONFINFER_MODEL_IMAGE_INVALID_DATA_OFFSET;
    }
    return false;
}

static uint32_t kernel_id_for_layer_index(const ta_partition_image_view_t *view,
                                          uint32_t layer_index)
{
    uint32_t i = 0;

    if (!view || layer_index >= view->header->layer_count) {
        return CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE;
    }
    for (i = 0; i < view->header->execution_unit_count; ++i) {
        const confinfer_model_image_execution_unit_t *unit = &view->execution_units[i];

        if (layer_index >= unit->layer_begin &&
            layer_index - unit->layer_begin < unit->layer_count &&
            unit->kernel_config_id < view->header->kernel_config_count) {
            return view->kernel_configs[unit->kernel_config_id].kernel_id;
        }
    }
    return CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE;
}

static bool is_nhwc_passthrough_kernel(uint32_t kernel_id)
{
    return kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON ||
           kernel_id ==
               CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8;
}

static bool nhwc_conv_chain_value_is_valid(const ta_partition_image_view_t *view,
                                           const confinfer_model_image_value_desc_t *value)
{
    uint32_t producer_index = UINT32_MAX;
    uint32_t consumer_index = UINT32_MAX;
    uint32_t consumer_count = 0;
    uint32_t i = 0;

    if (!view || !value || value->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NHWC ||
        value->role != CONFINFER_MODEL_IMAGE_VALUE_INTERNAL ||
        value->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
        value->dtype != CONFINFER_DTYPE_FP32 || value->ndim != 4U) {
        return false;
    }
    for (i = 0; i < view->header->layer_count; ++i) {
        const confinfer_model_image_layer_io_t *io = &view->layer_ios[i];
        uint32_t j = 0;

        if (view->layers[i].layer_id == value->producer_layer_id) {
            if (io->output_ref_count != 1U ||
                view->output_refs[io->output_ref_begin].value_id != value->value_id) {
                return false;
            }
            producer_index = i;
        }
        for (j = 0; j < io->input_ref_count; ++j) {
            if (view->input_refs[io->input_ref_begin + j].value_id == value->value_id) {
                ++consumer_count;
                consumer_index = i;
            }
        }
    }
    if (producer_index == UINT32_MAX || consumer_count != 1U ||
        producer_index >= consumer_index) {
        return false;
    }
    const uint32_t producer_kernel = kernel_id_for_layer_index(view, producer_index);
    const uint32_t consumer_kernel = kernel_id_for_layer_index(view, consumer_index);
    if (!is_packed_conv2d_kernel(producer_kernel) &&
        !is_nhwc_passthrough_kernel(producer_kernel)) {
        return false;
    }
    if (!is_packed_conv2d_kernel(consumer_kernel) &&
        !is_nhwc_passthrough_kernel(consumer_kernel) &&
        consumer_kernel != CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE &&
        consumer_kernel != CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE &&
        consumer_kernel != CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C &&
        consumer_kernel != CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C) {
        return false;
    }
    if (is_nhwc_passthrough_kernel(producer_kernel)) {
        const confinfer_model_image_layer_io_t *producer_io =
            &view->layer_ios[producer_index];
        const confinfer_model_image_value_desc_t *producer_input =
            producer_io->input_ref_count == 1U ? find_value_desc(
                view, view->input_refs[producer_io->input_ref_begin].value_id) : NULL;
        if (!producer_input || producer_input->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NHWC) {
            return false;
        }
    }
    if (is_nhwc_passthrough_kernel(consumer_kernel)) {
        const confinfer_model_image_layer_io_t *consumer_io =
            &view->layer_ios[consumer_index];
        const confinfer_model_image_value_desc_t *consumer_output =
            consumer_io->output_ref_count == 1U ? find_value_desc(
                view, view->output_refs[consumer_io->output_ref_begin].value_id) : NULL;
        if (!consumer_output || consumer_output->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NHWC) {
            return false;
        }
    }
    return true;
}

static bool conv2d_output_extent(uint32_t input_extent, int32_t pad_before,
                                 int32_t pad_after, uint32_t kernel_extent,
                                 uint32_t stride, uint32_t dilation,
                                 uint32_t *output_extent)
{
    int64_t padded_extent = 0;
    int64_t effective_kernel = 0;
    int64_t numerator = 0;
    int64_t result = 0;

    if (!output_extent || input_extent == 0 || pad_before < 0 || pad_after < 0 ||
        kernel_extent == 0 || stride == 0 || dilation == 0) {
        return false;
    }

    padded_extent = (int64_t)input_extent + pad_before + pad_after;
    if ((uint64_t)(kernel_extent - 1U) >
        ((uint64_t)INT64_MAX - 1U) / dilation) {
        return false;
    }
    effective_kernel = (int64_t)(kernel_extent - 1U) * dilation + 1;
    numerator = padded_extent - effective_kernel;
    if (numerator < 0) {
        return false;
    }
    result = numerator / stride + 1;
    if (result <= 0 || result > UINT32_MAX) {
        return false;
    }

    *output_extent = (uint32_t)result;
    return true;
}

static bool fp32_value_size_is_valid(
    const confinfer_model_image_value_desc_t *value)
{
    uint64_t element_count = 1;
    uint32_t dimension = 0;

    if (!value || value->dtype != CONFINFER_DTYPE_FP32 ||
        !value->ndim || value->ndim > CONFINFER_VALUE_MAX_DIMS) {
        return false;
    }
    for (dimension = 0; dimension < value->ndim; ++dimension) {
        if (value->dims[dimension] == 0 ||
            element_count > UINT32_MAX / value->dims[dimension]) {
            return false;
        }
        element_count *= value->dims[dimension];
    }
    return element_count == value->elem_count &&
           element_count * sizeof(float) == value->byte_size;
}

static bool nchw_fp32_value_size_is_valid(
    const confinfer_model_image_value_desc_t *value)
{
    return fp32_value_size_is_valid(value) && value->ndim == 4U;
}

/* TEE 重新推导 Conv 几何形状，不接受 REE 提供的 output H/W。 */
static bool conv2d_layer_geometry_is_valid(
    const ta_partition_image_view_t *view, uint32_t layer_index)
{
    const confinfer_model_image_layer_desc_t *layer = NULL;
    const confinfer_model_image_layer_io_t *io = NULL;
    const confinfer_model_image_conv_attr_t *attr = NULL;
    const confinfer_model_image_value_desc_t *input = NULL;
    const confinfer_model_image_value_desc_t *output = NULL;
    int32_t pad_top = 0;
    int32_t pad_bottom = 0;
    int32_t pad_left = 0;
    int32_t pad_right = 0;
    uint32_t expected_height = 0;
    uint32_t expected_width = 0;

    if (!view || !view->header || !view->layers || !view->layer_ios ||
        !view->attr_blob || layer_index >= view->header->layer_count) {
        return false;
    }

    layer = &view->layers[layer_index];
    if (layer->layer_type != CONFINFER_LAYER_CONV2D) {
        return true;
    }
    io = &view->layer_ios[layer_index];
    if (layer->attr_size != sizeof(*attr) ||
        layer->attr_off > view->header->attr_blob_size ||
        layer->attr_size > view->header->attr_blob_size - layer->attr_off ||
        io->layer_id != layer->layer_id || io->input_ref_count != 1U ||
        io->output_ref_count != 1U ||
        io->input_ref_begin >= view->header->input_ref_count ||
        io->output_ref_begin >= view->header->output_ref_count) {
        return false;
    }

    attr = (const confinfer_model_image_conv_attr_t *)(view->attr_blob + layer->attr_off);
    input = find_value_desc(view, view->input_refs[io->input_ref_begin].value_id);
    output = find_value_desc(view, view->output_refs[io->output_ref_begin].value_id);
    if (!input || !output || !nchw_fp32_value_size_is_valid(input) ||
        !nchw_fp32_value_size_is_valid(output) || attr->spatial_dim != 2U ||
        attr->in_channels == 0 || attr->out_channels == 0 || attr->groups == 0 ||
        attr->has_bias > 1U ||
        (attr->padding_count != 2U && attr->padding_count != 4U) ||
        attr->kernel_size[0] == 0 || attr->kernel_size[1] == 0 ||
        attr->stride[0] == 0 || attr->stride[1] == 0 ||
        attr->dilation[0] == 0 || attr->dilation[1] == 0 ||
        input->dims[0] == 0 || input->dims[1] == 0 || input->dims[2] == 0 ||
        input->dims[3] == 0 || output->dims[0] != input->dims[0] ||
        output->dims[1] != attr->out_channels || input->dims[1] != attr->in_channels ||
        input->dims[1] % attr->groups != 0 || output->dims[1] % attr->groups != 0) {
        return false;
    }

    pad_top = attr->padding[0];
    pad_bottom = attr->padding_count == 2U ? attr->padding[0] : attr->padding[1];
    pad_left = attr->padding_count == 2U ? attr->padding[1] : attr->padding[2];
    pad_right = attr->padding_count == 2U ? attr->padding[1] : attr->padding[3];
    if (!conv2d_output_extent(input->dims[2], pad_top, pad_bottom,
                              attr->kernel_size[0], attr->stride[0],
                              attr->dilation[0], &expected_height) ||
        !conv2d_output_extent(input->dims[3], pad_left, pad_right,
                              attr->kernel_size[1], attr->stride[1],
                              attr->dilation[1], &expected_width) ||
        output->dims[2] != expected_height || output->dims[3] != expected_width) {
        return false;
    }

    return true;
}

static bool kernel_config_shape_is_valid(
    const confinfer_model_image_kernel_config_t *config)
{
    if (!config || config->flags != 0 || config->mc != 0 || config->kc != 0) {
        return false;
    }

    switch (config->kernel_id) {
    case CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_NONE &&
               config->mr == 0 && config->nr == 0 && config->nc == 0;
    case CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_FP32_PACKED_NEON_4X8:
    case CONFINFER_MODEL_IMAGE_KERNEL_LINEAR_RELU_FP32_PACKED_NEON_4X8:
    case CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM:
    case CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM:
    case CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8:
        return config->isa_flags ==
                   CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
               config->mr == 4 && config->nr == 8 &&
               config->nc != 0;
    case CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_FP32_9P8C_NEONFMA:
    case CONFINFER_MODEL_IMAGE_KERNEL_DWCONV2D_RELU_FP32_9P8C_NEONFMA:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
               config->mr == 4U && config->nr == 8U && config->nc != 0U;
    case CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
               config->mr == 1U && config->nr == 16U && config->nc == 1U;
    case CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
               config->mr == 1U && config->nr == 16U && config->nc == 1U;
    case CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
               config->mr == 2U && config->nr == 8U && config->nc != 0U;
    case CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON:
    case CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8:
    case CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8:
        return config->isa_flags ==
                   CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
               config->mr == 1U &&
               config->nr ==
                   ((config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16 ||
                     config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16) ?
                        16U :
                    (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8 ||
                     config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8 ||
                     config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8 ||
                     config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8 ||
                     config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8) ?
                        8U : 4U) &&
               config->nc != 0U && config->mc == 0U && config->kc == 0U;
    case CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE:
    case CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
               config->mr == 1U && config->nr == 4U && config->nc != 0U &&
               config->mc == 0U && config->kc == 0U;
    case CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM:
        return config->isa_flags==CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
            config->mr==1 && config->nr==1 && config->nc && !config->mc && !config->kc;
    case CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_NONE && config->mr==1 && config->nr==1 && config->nc && !config->mc && !config->kc;
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_RSUM:
    case CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_RMAX:
    case CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16:
    case CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
            config->mr == 1 && config->nr == 16 && config->nc && !config->mc && !config->kc;
    case CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
            config->mr == 1 && config->nr == 8 && config->nc && !config->mc && !config->kc;
    case CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_NONE &&
            config->mr == 1 && config->nr == 1 && config->nc && !config->mc && !config->kc;
    case CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_APPEND_X32:
    case CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC:
        if (config->nc != 1U && config->nc != CONFINFER_COPY_X32_TILE) return false;
        /* fall through */
    case CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_NONE &&
            config->mr == 1 && config->nr == 1 && config->nc > 0 && config->nc <= 4096 &&
            config->mc == 0 && config->kc == 0;
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_AARCH64_NEON_FMA &&
               config->mr == 1U && config->nr == 1U && config->nc == 1U &&
               config->mc == 0U && config->kc == 0U;
    case CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY:
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS:
    case CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY:
    case CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW:
        return config->isa_flags == CONFINFER_MODEL_IMAGE_KERNEL_ISA_NONE &&
               config->mr == 1U && config->nr == 1U && config->nc == 1U &&
               config->mc == 0U && config->kc == 0U;
    default:
        return false;
    }
}

/*
 * XNNPACK 先按 NR 的倍数选择 NC，最后以 min(NC, N) 截断，因此只有
 * “覆盖整个 N domain 的唯一 compute range”可以得到非 NR 倍数的 NC。这里必须
 * 结合可信 layer attr 验证，不能仅凭 kernel config 自身判断该尾块是否合法。
 */
static bool kernel_config_nc_is_valid(
    const confinfer_model_image_kernel_config_t *config, uint32_t n)
{
    return config && config->nr && n && config->nc <= n &&
           (config->nc == n || config->nc % config->nr == 0U);
}

static bool fused_relu_refs_match(
    const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit,
    uint32_t producer_layer_type)
{
    const confinfer_model_image_layer_io_t *linear_io = NULL;
    const confinfer_model_image_layer_io_t *relu_io = NULL;
    const confinfer_model_image_value_desc_t *intermediate = NULL;
    confinfer_value_id_t intermediate_value_id = 0;
    uint32_t i = 0;

    if (!view || !unit || unit->layer_count != 2 ||
        unit->layer_begin + unit->layer_count > view->header->layer_count) {
        return false;
    }
    if (view->layers[unit->layer_begin].layer_type != producer_layer_type ||
        view->layers[unit->layer_begin + 1].layer_type != CONFINFER_LAYER_RELU) {
        return false;
    }
    linear_io = &view->layer_ios[unit->layer_begin];
    relu_io = &view->layer_ios[unit->layer_begin + 1];
    if (linear_io->input_ref_count != 1 || linear_io->output_ref_count != 1 ||
        relu_io->input_ref_count != 1 || relu_io->output_ref_count != 1 ||
        unit->input_ref_count != linear_io->input_ref_count ||
        unit->output_ref_count != relu_io->output_ref_count ||
        view->output_refs[linear_io->output_ref_begin].value_id !=
            view->input_refs[relu_io->input_ref_begin].value_id) {
        return false;
    }
    intermediate_value_id = view->output_refs[linear_io->output_ref_begin].value_id;
    intermediate = find_value_desc(view, intermediate_value_id);
    if (!intermediate ||
        intermediate->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_ELIDED ||
        intermediate->role != CONFINFER_MODEL_IMAGE_VALUE_INTERNAL ||
        intermediate->data_offset != CONFINFER_MODEL_IMAGE_INVALID_DATA_OFFSET) {
        return false;
    }
    for (i = 0; i < unit->input_ref_count; ++i) {
        if (view->execution_unit_input_refs[unit->input_ref_begin + i].value_id !=
            view->input_refs[linear_io->input_ref_begin + i].value_id) {
            return false;
        }
    }
    for (i = 0; i < unit->output_ref_count; ++i) {
        if (view->execution_unit_output_refs[unit->output_ref_begin + i].value_id !=
            view->output_refs[relu_io->output_ref_begin + i].value_id) {
            return false;
        }
    }
    /*
     * ELIDED value 不存在可供普通 layer 读取的 data.ptr.
     * 所以它只能由 fused Linear 写出 并立刻作为 fused ReLU 的输入.
     */
    for (i = 0; i < view->header->layer_count; ++i) {
        const confinfer_model_image_layer_io_t *layer_io = &view->layer_ios[i];
        uint32_t ref_index = 0;

        for (ref_index = 0; ref_index < layer_io->input_ref_count; ++ref_index) {
            if (view->input_refs[layer_io->input_ref_begin + ref_index].value_id ==
                intermediate_value_id &&
                (i != unit->layer_begin + 1U || ref_index != 0U)) {
                return false;
            }
        }
        for (ref_index = 0; ref_index < layer_io->output_ref_count; ++ref_index) {
            if (view->output_refs[layer_io->output_ref_begin + ref_index].value_id ==
                intermediate_value_id &&
                (i != unit->layer_begin || ref_index != 0U)) {
                return false;
            }
        }
    }
    return true;
}


static bool batchnorm_unit_has_valid_prepare_pack(
    const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit)
{
    const confinfer_model_image_layer_desc_t *layer = NULL;
    const confinfer_model_image_batchnorm_attr_t *attr = NULL;
    uint64_t source_bytes = 0U;
    uint64_t packed_bytes = 0U;

    if (!view || !unit || unit->layer_count != 1U ||
        unit->layer_begin >= view->header->layer_count) return false;
    layer = &view->layers[unit->layer_begin];
    if (layer->layer_type != CONFINFER_LAYER_BATCHNORM2D ||
        layer->attr_size != sizeof(*attr) ||
        layer->attr_off > view->header->attr_blob_size ||
        layer->attr_size > view->header->attr_blob_size - layer->attr_off) return false;
    attr = (const confinfer_model_image_batchnorm_attr_t *)(
        view->attr_blob + layer->attr_off);
    if (!attr->num_features || !attr->affine || !attr->track_running_stats)
        return false;
    source_bytes = (uint64_t)attr->num_features * sizeof(float);
    packed_bytes = (((uint64_t)attr->num_features + 7U) / 8U) * 8U *
        2U * sizeof(float);
    if (source_bytes > UINT32_MAX || packed_bytes > UINT32_MAX) return false;
    for (uint32_t i = 0U; i < view->header->transform_count; ++i) {
        const confinfer_model_image_transform_t *transform = &view->transforms[i];
        if (transform->consumer_execution_unit_id == unit->unit_id &&
            transform->kind == CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER &&
            transform->phase == CONFINFER_MODEL_IMAGE_TRANSFORM_PREPARE &&
            transform->kernel_config_id == unit->kernel_config_id &&
            transform->source_region_id == CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER &&
            transform->destination_region_id == CONFINFER_MODEL_IMAGE_REGION_RAW_PARAMETER &&
            transform->source_offset == transform->destination_offset &&
            transform->source_size == source_bytes &&
            transform->byte_size == packed_bytes) return true;
    }
    return false;
}

static bool slice_compute_is_valid(const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit,
    const confinfer_model_image_kernel_config_t *config, uint32_t tasks)
{
    const confinfer_model_image_layer_io_t *io = &view->layer_ios[unit->layer_begin];
    const confinfer_model_image_layer_desc_t *layer = &view->layers[unit->layer_begin];
    if (layer->layer_type != CONFINFER_LAYER_SLICE ||
        io->input_ref_count != 1 || io->output_ref_count != 1 ||
        io->input_ref_begin >= view->header->input_ref_count ||
        io->output_ref_begin >= view->header->output_ref_count ||
        layer->attr_off % sizeof(uint32_t) ||
        layer->attr_size != sizeof(confinfer_slice_attr_t) ||
        layer->attr_off > view->header->attr_blob_size ||
        layer->attr_size > view->header->attr_blob_size - layer->attr_off) return false;
    const confinfer_model_image_value_desc_t *input = find_value_desc(view,
        view->input_refs[io->input_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *output = find_value_desc(view,
        view->output_refs[io->output_ref_begin].value_id);
    if (!input || !output || input->dtype != CONFINFER_DTYPE_FP32 ||
        output->dtype != CONFINFER_DTYPE_FP32 || input->ndim != output->ndim ||
        input->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        output->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE)
        return false;
    const confinfer_slice_attr_t *attr = (const void*)(view->attr_blob + layer->attr_off);
    confinfer_slice_plan_t expected;
    if (!confinfer_plan_slice(input->ndim, input->dims, attr->offsets, attr->sizes, &expected) ||
        memcmp(&expected, &attr->plan, sizeof(expected)) != 0 || tasks != expected.task_count)
        return false;
    uint64_t count = 1, output_count = 1;
    for (uint32_t i = 0; i < input->ndim; ++i) {
        if (output->dims[i] != attr->sizes[i]) return false;
        count *= input->dims[i]; output_count *= attr->sizes[i];
    }
    if (count != input->elem_count || count * 4 != input->byte_size ||
        output_count != output->elem_count || output_count * 4 != output->byte_size) return false;
    if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW)
        return tasks == 1U && expected.block_bytes == output->byte_size &&
            expected.input_offset <= input->byte_size &&
            output->byte_size <= input->byte_size - expected.input_offset &&
            (uint64_t)input->data_offset + expected.input_offset == output->data_offset;
    if (input->storage == output->storage &&
        (uint64_t)input->data_offset < (uint64_t)output->data_offset + output->byte_size &&
        (uint64_t)output->data_offset < (uint64_t)input->data_offset + input->byte_size)
        return false;
    return config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY;
}

static bool transpose_compute_is_valid(const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit,
    const confinfer_model_image_kernel_config_t *config, uint32_t tasks)
{
    const confinfer_model_image_layer_io_t *io = &view->layer_ios[unit->layer_begin];
    const confinfer_model_image_layer_desc_t *layer = &view->layers[unit->layer_begin];
    if (layer->layer_type != CONFINFER_LAYER_TRANSPOSE ||
        io->input_ref_count != 1 || io->output_ref_count != 1 ||
        io->input_ref_begin >= view->header->input_ref_count ||
        io->output_ref_begin >= view->header->output_ref_count ||
        layer->attr_off % sizeof(uint32_t) ||
        layer->attr_size != sizeof(confinfer_transpose_attr_t) ||
        layer->attr_off > view->header->attr_blob_size ||
        layer->attr_size > view->header->attr_blob_size - layer->attr_off) return false;
    const confinfer_model_image_value_desc_t *input = find_value_desc(view,
        view->input_refs[io->input_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *output = find_value_desc(view,
        view->output_refs[io->output_ref_begin].value_id);
    if (!input || !output || input->dtype != CONFINFER_DTYPE_FP32 ||
        output->dtype != CONFINFER_DTYPE_FP32 || input->ndim != output->ndim ||
        input->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        output->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        input->byte_size != output->byte_size || input->elem_count != output->elem_count)
        return false;
    const confinfer_transpose_attr_t *attr = (const void*)(view->attr_blob + layer->attr_off);
    confinfer_transpose_plan_t expected;
    if (!confinfer_plan_transpose(input->ndim, input->dims, attr->perm, &expected) ||
        memcmp(&expected, &attr->plan, sizeof(expected)) != 0 || tasks != expected.task_count)
        return false;
    uint64_t count = 1;
    for (uint32_t i = 0; i < input->ndim; ++i) {
        if (output->dims[i] != input->dims[attr->perm[i]]) return false;
        count *= input->dims[i];
    }
    if (count != input->elem_count || count * 4 != input->byte_size) return false;
    if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW)
        return expected.path == CONFINFER_TRANSPOSE_COPY &&
               input->data_offset == output->data_offset;
    if (input->storage == output->storage &&
        (uint64_t)input->data_offset < (uint64_t)output->data_offset + output->byte_size &&
        (uint64_t)output->data_offset < (uint64_t)input->data_offset + input->byte_size)
        return false;
    uint32_t kernel = expected.path == CONFINFER_TRANSPOSE_X32 ?
        CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON :
        expected.path == CONFINFER_TRANSPOSE_COPY ? CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY :
        CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS;
    return config->kernel_id == kernel;
}

static bool alias_unit_is_valid(const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit,
    const confinfer_model_image_kernel_config_t *config)
{
    const confinfer_model_image_layer_io_t *io = &view->layer_ios[unit->layer_begin];
    const uint32_t type = view->layers[unit->layer_begin].layer_type;
    if (unit->layer_count != 1U || io->input_ref_count != 1U || io->output_ref_count != 1U ||
        io->input_ref_begin >= view->header->input_ref_count ||
        io->output_ref_begin >= view->header->output_ref_count) return false;
    const confinfer_model_image_value_desc_t *x = find_value_desc(
        view, view->input_refs[io->input_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *y = find_value_desc(
        view, view->output_refs[io->output_ref_begin].value_id);
    if (!x || !y || x->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
        y->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
        x->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        y->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        x->dtype != y->dtype || x->kind != y->kind) return false;
    if (type == CONFINFER_LAYER_SLICE || type == CONFINFER_LAYER_TRANSPOSE) {
        if (y->role != CONFINFER_MODEL_IMAGE_VALUE_INTERNAL) return false;
        return type == CONFINFER_LAYER_SLICE ?
            slice_compute_is_valid(view, unit, config, 1U) :
            transpose_compute_is_valid(view, unit, config, 1U);
    }
    return (type == CONFINFER_LAYER_RESHAPE || type == CONFINFER_LAYER_FLATTEN ||
            type == CONFINFER_LAYER_DROPOUT) && x->elem_count == y->elem_count &&
           x->byte_size == y->byte_size && x->data_offset == y->data_offset;
}

static bool concat_compute_is_valid(const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit,
    const confinfer_model_image_compute_t *compute)
{
    const confinfer_model_image_layer_desc_t *layer = &view->layers[unit->layer_begin];
    const confinfer_model_image_layer_io_t *io = &view->layer_ios[unit->layer_begin];
    if (layer->layer_type != CONFINFER_LAYER_CONCAT || io->input_ref_count < 2 ||
        io->output_ref_count != 1 || io->output_ref_begin >= view->header->output_ref_count ||
        io->input_ref_begin > view->header->input_ref_count ||
        io->input_ref_count > view->header->input_ref_count - io->input_ref_begin ||
        layer->attr_size != sizeof(confinfer_model_image_axis_attr_t) || layer->attr_off % 4 ||
        layer->attr_off > view->header->attr_blob_size ||
        layer->attr_size > view->header->attr_blob_size - layer->attr_off) return false;
    const confinfer_model_image_value_desc_t *y =
        find_value_desc(view, view->output_refs[io->output_ref_begin].value_id);
    if (!fp32_value_size_is_valid(y) || y->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        y->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA) return false;
    const confinfer_model_image_axis_attr_t *attr = (const void *)(view->attr_blob + layer->attr_off);
    int32_t axis = attr->dim;
    if (axis < 0) axis += (int32_t)y->ndim;
    if (axis < 0 || axis >= (int32_t)y->ndim) return false;
    const bool append = view->kernel_configs[unit->kernel_config_id].kernel_id ==
        CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_APPEND_X32;
    uint32_t outer = 1, remaining = y->dims[axis], range = y->elem_count;
    for (int32_t d = 0; d < axis; ++d) outer *= y->dims[d];
    if (append && (outer != 1 || io->input_ref_count != 2)) return false;
    for (uint32_t i = 0; i < io->input_ref_count; ++i) {
        const confinfer_model_image_value_desc_t *x =
            find_value_desc(view, view->input_refs[io->input_ref_begin + i].value_id);
        if (!fp32_value_size_is_valid(x) || x->ndim != y->ndim ||
            x->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
            x->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || x->dims[axis] > remaining)
            return false;
        if (append && i == 0) {
            if (x->role != CONFINFER_MODEL_IMAGE_VALUE_INTERNAL ||
                x->storage != y->storage || x->data_offset != y->data_offset ||
                x->elem_count >= y->elem_count) return false;
            range -= x->elem_count;
        } else if (x->storage == y->storage &&
                   (uint64_t)x->data_offset < (uint64_t)y->data_offset + y->byte_size &&
                   (uint64_t)y->data_offset < (uint64_t)x->data_offset + x->byte_size)
            return false;
        for (uint32_t d = 0; d < y->ndim; ++d)
            if (d != (uint32_t)axis && x->dims[d] != y->dims[d]) return false;
        remaining -= x->dims[axis];
    }
    if (remaining) return false;
    if (compute->tile[0] == CONFINFER_COPY_X32_TILE)
        return outer == 1 && compute->range[0] == range;
    return compute->tile[0] == 1 && compute->range[0] == outer;
}

static bool pool_reduce_is_valid(const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit,
    const confinfer_model_image_compute_t *compute, uint32_t kernel_id)
{
    const confinfer_model_image_layer_desc_t *layer = &view->layers[unit->layer_begin];
    const confinfer_model_image_layer_io_t *io = &view->layer_ios[unit->layer_begin];
    const uint32_t type = kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_RSUM ?
        CONFINFER_LAYER_ADAPTIVEAVGPOOL2D : CONFINFER_LAYER_ADAPTIVEMAXPOOL2D;
    if (layer->layer_type != type || io->input_ref_count != 1 || io->output_ref_count != 1 ||
        io->input_ref_begin >= view->header->input_ref_count ||
        io->output_ref_begin >= view->header->output_ref_count ||
        layer->attr_size != sizeof(confinfer_model_image_adaptive_pool_attr_t) ||
        layer->attr_off % 4 || layer->attr_off > view->header->attr_blob_size ||
        layer->attr_size > view->header->attr_blob_size - layer->attr_off) return false;
    const confinfer_model_image_adaptive_pool_attr_t *a =
        (const void *)(view->attr_blob + layer->attr_off);
    const confinfer_model_image_value_desc_t *x =
        find_value_desc(view, view->input_refs[io->input_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *y =
        find_value_desc(view, view->output_refs[io->output_ref_begin].value_id);
    return nchw_fp32_value_size_is_valid(x) && nchw_fp32_value_size_is_valid(y) &&
        x->layout == CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE &&
        y->layout == CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE &&
        x->storage == CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA &&
        y->storage == CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA &&
        ((uint64_t)x->data_offset + x->byte_size <= y->data_offset ||
         (uint64_t)y->data_offset + y->byte_size <= x->data_offset) &&
        !a->return_indices && (a->output_ndim == 1 || a->output_ndim == 2) &&
        a->output_size[0] == y->dims[2] && a->output_size[a->output_ndim - 1] == y->dims[3] &&
        x->dims[0] == y->dims[0] && x->dims[1] == y->dims[1] &&
        x->dims[2] % y->dims[2] == 0 && x->dims[3] % y->dims[3] == 0 &&
        x->elem_count / y->elem_count > 9 && compute->range[0] == y->elem_count &&
        (compute->tile[0] == y->dims[3] || compute->tile[0] == y->elem_count ||
         (type == CONFINFER_LAYER_ADAPTIVEAVGPOOL2D && y->elem_count == y->dims[1] &&
          compute->tile[0] <= y->dims[1]));
}

static bool gemm_row_tile_is_valid(uint32_t rows, uint32_t tile, uint32_t mr)
{
    return rows && mr && tile && tile % mr == 0U &&
           (tile - mr) < rows;
}

static bool layout_compute_is_valid(const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit,
    const confinfer_model_image_compute_t *compute)
{
    const confinfer_model_image_transform_t *t = &view->transforms[compute->transform_id];
    if (compute->type == CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D) {
        if (compute->tile[1]) return false;
        if (t->kind == CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_POOL_INDIRECTION) return true;
        if (t->kind != CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION) return false;
        const confinfer_model_image_kernel_config_t *config =
            &view->kernel_configs[unit->kernel_config_id];
        if (is_depthwise_kernel(config->kernel_id)) return compute->tile[0] == 1U;
        return gemm_row_tile_is_valid(compute->range[0], compute->tile[0], config->mr);
    }
    const confinfer_model_image_layer_io_t *io = &view->layer_ios[unit->layer_begin];
    if (!io->input_ref_count || io->input_ref_begin >= view->header->input_ref_count ||
        t->kind != CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC ||
        t->source_region_id != CONFINFER_MODEL_IMAGE_REGION_VALUE ||
        t->destination_region_id != CONFINFER_MODEL_IMAGE_REGION_CONV_NHWC_INPUT ||
        t->destination_offset) return false;
    const confinfer_model_image_value_desc_t *x =
        find_value_desc(view, view->input_refs[io->input_ref_begin].value_id);
    if (!nchw_fp32_value_size_is_valid(x) || x->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        t->source_offset != x->data_offset || t->byte_size != x->byte_size ||
        t->source_size != x->byte_size) return false;
    if (!compute->tile[1])
        return compute->range[0] == x->elem_count && compute->tile[0] == x->elem_count / x->dims[0];
    return compute->tile[1] == CONFINFER_TRANSPOSE_X32_TILE && compute->tile[0] == 1 &&
        compute->range[0] == x->dims[0] * confinfer_x32_blocks(x->dims[1]) *
            confinfer_x32_blocks(x->dims[2] * x->dims[3]);
}

static bool concat_param_compute_is_valid(const ta_model_t *model,
    const ta_partition_image_view_t *view, const confinfer_model_image_execution_unit_t *unit,
    const confinfer_model_image_compute_t *compute)
{
    const confinfer_model_image_layer_desc_t *layer = &view->layers[unit->layer_begin];
    const confinfer_model_image_layer_io_t *io = &view->layer_ios[unit->layer_begin];
    if (layer->layer_type != CONFINFER_LAYER_CONCAT_PARAM || io->input_ref_count != 1 ||
        io->output_ref_count != 1 || io->param_ref_count != 1 ||
        io->input_ref_begin >= view->header->input_ref_count ||
        io->output_ref_begin >= view->header->output_ref_count ||
        io->param_ref_begin >= view->header->param_ref_count ||
        layer->attr_size != sizeof(confinfer_concat_param_attr_t) || layer->attr_off % 4 ||
        layer->attr_off > view->header->attr_blob_size ||
        layer->attr_size > view->header->attr_blob_size-layer->attr_off) return false;
    const confinfer_model_image_value_desc_t *a = find_value_desc(view,view->input_refs[io->input_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *y = find_value_desc(view,view->output_refs[io->output_ref_begin].value_id);
    const confinfer_model_image_param_ref_t *ref = &view->param_refs[io->param_ref_begin];
    const confinfer_model_image_param_desc_t *p = ta_model_find_param_desc(model,ref->param_id);
    const confinfer_concat_param_attr_t *attr = (const void*)(view->attr_blob+layer->attr_off);
    confinfer_concat_param_plan_t plan;
    if (!a || !p || !y || attr->parameter_first > 1 || ref->role != CONFINFER_PARAM_ROLE_WEIGHT ||
        p->role != CONFINFER_PARAM_ROLE_WEIGHT || a->dtype != CONFINFER_DTYPE_FP32 ||
        p->dtype != CONFINFER_DTYPE_FP32 || y->dtype != CONFINFER_DTYPE_FP32 ||
        a->ndim != p->ndim || a->ndim != y->ndim ||
        a->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || p->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        y->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        a->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
        y->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
        !confinfer_plan_concat_param(a->ndim,a->dims,p->dims,attr->axis,&plan) ||
        a->elem_count != plan.input_count || p->elem_count != plan.parameter_count ||
        y->elem_count != plan.output_count || a->byte_size != plan.input_count*4 ||
        p->byte_size != plan.parameter_count*4 || y->byte_size != plan.output_count*4 ||
        compute->range[0] != plan.tasks || compute->tile[0] != plan.tile) return false;
    for (uint32_t d = 0; d < a->ndim; ++d)
        if (y->dims[d] != a->dims[d] + (d == plan.axis ? p->dims[d] : 0)) return false;
    if ((uint64_t)a->data_offset < (uint64_t)y->data_offset+y->byte_size &&
        (uint64_t)y->data_offset < (uint64_t)a->data_offset+a->byte_size) return false;
    return true;
}

static bool causal_mask_compute_is_valid(const ta_model_t *model, const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit, const confinfer_model_image_compute_t *compute)
{
    const confinfer_model_image_layer_desc_t *layer=&view->layers[unit->layer_begin];
    const confinfer_model_image_layer_io_t *io=&view->layer_ios[unit->layer_begin];
    if(layer->layer_type!=CONFINFER_LAYER_CAUSAL_MASK || layer->attr_size ||
       io->input_ref_count!=3 || io->output_ref_count!=1 || io->param_ref_count ||
       io->input_ref_begin>view->header->input_ref_count || view->header->input_ref_count-io->input_ref_begin<3 ||
       io->output_ref_begin>=view->header->output_ref_count) return false;
    const confinfer_model_image_value_desc_t *x=find_value_desc(view,view->input_refs[io->input_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *c=find_value_desc(view,view->input_refs[io->input_ref_begin+1].value_id);
    const confinfer_model_image_value_desc_t *y=find_value_desc(view,view->output_refs[io->output_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *l=find_value_desc(view,view->input_refs[io->input_ref_begin+2].value_id);
    uint32_t rows=0;
    if(!x || !c || !l || !y || l->dtype!=CONFINFER_DTYPE_INT32 || x->dtype!=CONFINFER_DTYPE_FP32 || c->dtype!=CONFINFER_DTYPE_INT32 || y->dtype!=CONFINFER_DTYPE_FP32 ||
       x->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || c->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || y->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
       !confinfer_causal_mask_shape(x->ndim,x->dims,c->ndim,c->dims,l->ndim,l->dims,&rows) ||
       x->elem_count!=(uint64_t)rows*x->dims[2] || x->byte_size!=x->elem_count*4U ||
       c->elem_count!=x->dims[1] || c->byte_size!=c->elem_count*4U ||
       l->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || l->elem_count!=1 || l->byte_size!=4 ||
       l->storage!=CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA || y->ndim!=3 || y->elem_count!=x->elem_count || y->byte_size!=x->byte_size ||
       x->storage!=CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
       c->storage!=CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
       y->storage!=CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
       compute->range[0]!=rows) return false;
    const uint32_t slots=ta_model_image_header(model)->execution_slot_count;
    if(!slots || compute->tile[0]!=(rows+slots-1U)/slots) return false;
    for(uint32_t d=0;d<3;++d) if(x->dims[d]!=y->dims[d]) return false;
    if((uint64_t)x->data_offset<(uint64_t)y->data_offset+y->byte_size &&
       (uint64_t)y->data_offset<(uint64_t)x->data_offset+x->byte_size) return false;
    if((uint64_t)c->data_offset<(uint64_t)y->data_offset+y->byte_size &&
       (uint64_t)y->data_offset<(uint64_t)c->data_offset+c->byte_size) return false;
    if((uint64_t)l->data_offset<(uint64_t)y->data_offset+y->byte_size &&
       (uint64_t)y->data_offset<(uint64_t)l->data_offset+l->byte_size) return false;
    return true;
}

static bool rotary_compute_is_valid(const ta_model_t *model, const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit, const confinfer_model_image_compute_t *compute)
{
    const confinfer_model_image_layer_desc_t *layer=&view->layers[unit->layer_begin];
    const confinfer_model_image_layer_io_t *io=&view->layer_ios[unit->layer_begin];
    if(layer->layer_type!=CONFINFER_LAYER_ROTARY || layer->attr_size ||
       io->input_ref_count!=2 || io->output_ref_count!=1 || io->param_ref_count ||
       io->input_ref_begin>view->header->input_ref_count || view->header->input_ref_count-io->input_ref_begin<2 ||
       io->output_ref_begin>=view->header->output_ref_count) return false;
    const confinfer_model_image_value_desc_t *x=find_value_desc(view,view->input_refs[io->input_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *c=find_value_desc(view,view->input_refs[io->input_ref_begin+1].value_id);
    const confinfer_model_image_value_desc_t *y=find_value_desc(view,view->output_refs[io->output_ref_begin].value_id);
    uint32_t rows=0;
    if(!x || !c || !y || x->dtype!=CONFINFER_DTYPE_FP32 || c->dtype!=CONFINFER_DTYPE_FP32 || y->dtype!=CONFINFER_DTYPE_FP32 ||
       x->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || c->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || y->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
       !confinfer_rope_shape(x->ndim,x->dims,c->ndim,c->dims,&rows) ||
       x->elem_count!=(uint64_t)rows*x->dims[2] || x->byte_size!=x->elem_count*4U ||
       c->elem_count!=(uint64_t)c->dims[0]*c->dims[1] || c->byte_size!=c->elem_count*4U ||
       y->ndim!=3 || y->elem_count!=x->elem_count || y->byte_size!=x->byte_size ||
       x->storage!=CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
       c->storage!=CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
       y->storage!=CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
       compute->range[0]!=rows) return false;
    const uint32_t slots=ta_model_image_header(model)->execution_slot_count;
    if(!slots || compute->tile[0]!=(rows+slots-1U)/slots) return false;
    for(uint32_t d=0;d<3;++d) if(x->dims[d]!=y->dims[d]) return false;
    if((uint64_t)x->data_offset<(uint64_t)y->data_offset+y->byte_size &&
       (uint64_t)y->data_offset<(uint64_t)x->data_offset+x->byte_size) return false;
    if((uint64_t)c->data_offset<(uint64_t)y->data_offset+y->byte_size &&
       (uint64_t)y->data_offset<(uint64_t)c->data_offset+c->byte_size) return false;
    return true;
}

static bool embedding_compute_is_valid(const ta_model_t *model,
    const ta_partition_image_view_t *view,const confinfer_model_image_execution_unit_t *unit,
    const confinfer_model_image_compute_t *compute)
{
    const confinfer_model_image_layer_desc_t *layer=&view->layers[unit->layer_begin];
    const confinfer_model_image_layer_io_t *io=&view->layer_ios[unit->layer_begin];
    if(layer->layer_type!=CONFINFER_LAYER_EMBEDDING || layer->attr_size ||
       io->input_ref_count!=1 || io->output_ref_count!=1 || io->param_ref_count!=1 ||
       io->input_ref_begin>=view->header->input_ref_count || io->output_ref_begin>=view->header->output_ref_count ||
       io->param_ref_begin>=view->header->param_ref_count)return false;
    const confinfer_model_image_value_desc_t *x=find_value_desc(view,view->input_refs[io->input_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *y=find_value_desc(view,view->output_refs[io->output_ref_begin].value_id);
    const confinfer_model_image_param_ref_t *ref=&view->param_refs[io->param_ref_begin];
    const confinfer_model_image_param_desc_t *w=ta_model_find_param_desc(model,ref->param_id);
    uint32_t rows=0;
    if(!x || !y || !w || ref->role!=CONFINFER_PARAM_ROLE_WEIGHT || w->role!=CONFINFER_PARAM_ROLE_WEIGHT ||
       x->dtype!=CONFINFER_DTYPE_INT32 || y->dtype!=CONFINFER_DTYPE_FP32 || w->dtype!=CONFINFER_DTYPE_FP32 ||
       w->ndim!=2 || w->storage_size!=w->byte_size ||
       x->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE || y->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
       w->layout!=CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
       !confinfer_embedding_shape(x->ndim,x->dims,w->dims[0],w->dims[1],&rows) ||
       x->elem_count!=rows || x->byte_size!=rows*4U || y->ndim!=x->ndim+1 ||
       y->elem_count!=(uint64_t)rows*w->dims[1] || y->byte_size!=y->elem_count*4U ||
       w->elem_count!=(uint64_t)w->dims[0]*w->dims[1] || w->byte_size!=w->elem_count*4U ||
       x->storage!=CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
       y->storage!=CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
       y->dims[x->ndim]!=w->dims[1] || compute->range[0]!=rows)return false;
    for(uint32_t d=0;d<x->ndim;++d)if(x->dims[d]!=y->dims[d])return false;
    if((uint64_t)x->data_offset<(uint64_t)y->data_offset+y->byte_size &&
       (uint64_t)y->data_offset<(uint64_t)x->data_offset+x->byte_size)return false;
    const uint32_t tasks=y->elem_count>=262144U?ta_model_image_header(model)->execution_slot_count:1U;
    return compute->tile[0]==(rows+tasks-1U)/tasks;
}

static bool matmul_plan_is_valid(const ta_partition_image_view_t *view,
    const confinfer_model_image_execution_unit_t *unit,
    const confinfer_model_image_compute_t *pack,
    const confinfer_model_image_compute_t *gemm)
{
    const confinfer_model_image_layer_io_t *io = &view->layer_ios[unit->layer_begin];
    const confinfer_model_image_transform_t *tr = &view->transforms[pack->transform_id];
    if (unit->layer_count != 1 || view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_MATMUL ||
        io->input_ref_count != 2 || io->output_ref_count != 1 ||
        io->input_ref_begin > view->header->input_ref_count ||
        view->header->input_ref_count - io->input_ref_begin < 2 ||
        io->output_ref_begin >= view->header->output_ref_count ||
        gemm->type != CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_3D ||
        gemm->execution_unit_id != unit->unit_id ||
        tr->flags > CONFINFER_MATMUL_RHS_GOI ||
        tr->source_region_id != CONFINFER_MODEL_IMAGE_REGION_VALUE ||
        tr->destination_region_id != CONFINFER_MODEL_IMAGE_REGION_MATMUL_PACKED_RHS ||
        tr->destination_offset != 0) return false;
    const confinfer_model_image_value_desc_t *a = find_value_desc(view,
        view->input_refs[io->input_ref_begin].value_id);
    const confinfer_model_image_value_desc_t *b = find_value_desc(view,
        view->input_refs[io->input_ref_begin + 1U].value_id);
    const confinfer_model_image_value_desc_t *y = find_value_desc(view,
        view->output_refs[io->output_ref_begin].value_id);
    if (!fp32_value_size_is_valid(a) || !fp32_value_size_is_valid(b) ||
        !fp32_value_size_is_valid(y) || a->ndim < 2 || b->ndim != a->ndim || y->ndim != a->ndim ||
        a->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        b->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        y->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
        a->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
        b->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
        y->storage != CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA ||
        tr->source_offset != b->data_offset || tr->source_size != b->byte_size) return false;
    const uint32_t rank = a->ndim;
    const uint32_t m = a->dims[rank-2], k = a->dims[rank-1], n = y->dims[rank-1];
    const uint32_t batch = a->elem_count / m / k;
    const bool goi = tr->flags == CONFINFER_MATMUL_RHS_GOI;
    for (uint32_t d = 0; d + 2 < rank; ++d)
        if (a->dims[d] != b->dims[d] || a->dims[d] != y->dims[d]) return false;
    const uint64_t blocks = (uint64_t)batch * ((n + 7U) / 8U);
    return (!goi || k % 4U == 0) && y->dims[rank-2] == m &&
        b->dims[rank-2] == (goi ? n : k) && b->dims[rank-1] == (goi ? k : n) &&
        blocks * (k + 1U) * 8U * sizeof(float) +
            confinfer_matmul_prefix_bytes(pack->range[3] ? batch : 0U) == tr->byte_size &&
        pack->range[0] == blocks && pack->range[1] == k && pack->range[2] == n &&
        gemm->range[0] == batch && gemm->range[1] == n && gemm->range[2] == m;
}

static TEE_Result validate_compute_plan(
    const ta_partition_image_view_t *view,
    const ta_model_t *model)
{
    const confinfer_model_image_header_t *model_header = ta_model_image_header(model);
    uint32_t previous_unit = 0;
    uint32_t failure_reason __maybe_unused = 0;
    uint8_t *unit_seen = NULL;
    TEE_Result result = TEE_ERROR_BAD_PARAMETERS;

    if (!view || !view->header || !model_header ||
        !view->header->execution_unit_count || !view->header->compute_count ||
        view->header->compute_count > CONFINFER_MODEL_IMAGE_MAX_COMPUTES ||
        !view->execution_units || !view->computes || !view->kernel_configs ||
        !view->header->kernel_config_count) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    unit_seen = TEE_Malloc(view->header->execution_unit_count, TEE_MALLOC_FILL_ZERO);
    if (!unit_seen) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    for (uint32_t i = 0; i < view->header->execution_unit_count; ++i) {
        const confinfer_model_image_execution_unit_t *unit =
            &view->execution_units[i];
        const confinfer_model_image_kernel_config_t *config = NULL;
        const confinfer_model_image_layer_io_t *first_io = NULL;
        const confinfer_model_image_layer_io_t *last_io = NULL;

        if (unit->unit_id != i || unit->kernel_config_id >=
                view->header->kernel_config_count || !unit->layer_count ||
            unit->layer_begin >= view->header->layer_count ||
            unit->layer_count > view->header->layer_count - unit->layer_begin) {
            failure_reason = 1;
            goto out;
        }
        config = &view->kernel_configs[unit->kernel_config_id];
        first_io = &view->layer_ios[unit->layer_begin];
        last_io = &view->layer_ios[unit->layer_begin + unit->layer_count - 1U];
        if (unit->input_ref_begin > view->header->execution_unit_input_ref_count ||
            unit->input_ref_count > view->header->execution_unit_input_ref_count - unit->input_ref_begin ||
            unit->output_ref_begin > view->header->execution_unit_output_ref_count ||
            unit->output_ref_count > view->header->execution_unit_output_ref_count - unit->output_ref_begin ||
            first_io->input_ref_begin > view->header->input_ref_count ||
            first_io->input_ref_count > view->header->input_ref_count - first_io->input_ref_begin ||
            last_io->output_ref_begin > view->header->output_ref_count ||
            last_io->output_ref_count > view->header->output_ref_count - last_io->output_ref_begin ||
            !kernel_config_shape_is_valid(config) ||
            unit->input_ref_count != first_io->input_ref_count ||
            unit->output_ref_count != last_io->output_ref_count ||
            !reference_value_ref_slice_matches(
                &view->execution_unit_input_refs[unit->input_ref_begin],
                &view->input_refs[first_io->input_ref_begin],
                unit->input_ref_count) ||
            !reference_value_ref_slice_matches(
                &view->execution_unit_output_refs[unit->output_ref_begin],
                &view->output_refs[last_io->output_ref_begin],
                unit->output_ref_count) ||
            (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW &&
             !alias_unit_is_valid(view, unit, config)) ||
            (is_fused_linear_relu_kernel(config->kernel_id) &&
             !fused_relu_refs_match(view, unit, CONFINFER_LAYER_LINEAR)) ||
            (is_fused_conv_relu_kernel(config->kernel_id) &&
             !fused_relu_refs_match(view, unit, CONFINFER_LAYER_CONV2D))) {
            failure_reason = 3;
            goto out;
        }
        if ((config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON ||
             config->kernel_id ==
                 CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8) &&
            !batchnorm_unit_has_valid_prepare_pack(view, unit)) {
            failure_reason = 18;
            goto out;
        }
    }
    for (uint32_t i = 0; i < view->header->layer_count; ++i) {
        if (!conv2d_layer_geometry_is_valid(view, i)) {
            failure_reason = 4;
            goto out;
        }
    }
    for (uint32_t i = 0; i < view->header->value_count; ++i) {
        const confinfer_model_image_value_desc_t *value = &view->values[i];

        if (value->layout == CONFINFER_MODEL_IMAGE_LAYOUT_NHWC &&
            value->role == CONFINFER_MODEL_IMAGE_VALUE_INTERNAL &&
            !nhwc_conv_chain_value_is_valid(view, value)) {
            failure_reason = 5;
            goto out;
        }
    }
    for (uint32_t i = 0; i < view->header->compute_count; ++i) {
        const confinfer_model_image_compute_t *compute = &view->computes[i];
        const confinfer_model_image_execution_unit_t *unit = NULL;
        const confinfer_model_image_kernel_config_t *config = NULL;

        if (compute->compute_id != i ||
            compute->group_kind > CONFINFER_PHASE_POINTWISE_CHAIN ||
            compute->group_span > view->header->compute_count - i ||
            compute->execution_unit_id >= view->header->execution_unit_count ||
            (i && compute->execution_unit_id < previous_unit)) {
            failure_reason = 2;
            goto out;
        }
        previous_unit = compute->execution_unit_id;
        unit_seen[compute->execution_unit_id] = 1U;
        unit = &view->execution_units[compute->execution_unit_id];
        config = &view->kernel_configs[unit->kernel_config_id];

        switch (compute->type) {
        case CONFINFER_MODEL_IMAGE_COMPUTE_REFERENCE:
            if (config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_REFERENCE ||
                compute->transform_id != CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID ||
                compute->range[0] != 1U || compute->tile[0] != 1U ||
                compute->range[1] || compute->range[2] || compute->range[3] ||
                compute->tile[1]) {
                failure_reason = 10;
                goto out;
            }
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_LINEAR_2D:
            if ((!is_packed_linear_kernel(config->kernel_id) &&
                 !is_fused_linear_relu_kernel(config->kernel_id)) ||
                compute->transform_id != CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID ||
                !compute->range[0] || !compute->range[1] ||
                compute->range[2] || compute->range[3] ||
                !kernel_config_nc_is_valid(config, compute->range[0]) ||
                compute->tile[0] != (config->nc ? config->nc : config->nr) ||
                !gemm_row_tile_is_valid(compute->range[1], compute->tile[1], config->mr)) {
                failure_reason = 11;
                goto out;
            }
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_NCHW_TO_NHWC_1D:
        case CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D:
            if ((!is_packed_conv2d_kernel(config->kernel_id) &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C) ||
                compute->transform_id >= view->header->transform_count ||
                !compute->range[0] || !compute->tile[0] ||
                compute->range[1] || compute->range[2] || compute->range[3] ||
                !layout_compute_is_valid(view, unit, compute) ||
                view->transforms[compute->transform_id].consumer_execution_unit_id !=
                    unit->unit_id ||
                view->transforms[compute->transform_id].phase !=
                    CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE) {
                failure_reason = 12;
                goto out;
            }
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_PACK_1D:
            if (config->kernel_id !=
                    CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8 ||
                compute->transform_id >= view->header->transform_count ||
                !compute->range[0] || !compute->range[1] || !compute->range[2] ||
                compute->tile[1] || compute->range[3] > unit->unit_id ||
                compute->tile[0] != (compute->range[3] ? (compute->range[2] + 7U) / 8U : 1U) ||
                i + 1U >= view->header->compute_count ||
                !matmul_plan_is_valid(view, unit, compute, compute + 1) ||
                view->transforms[compute->transform_id].kind !=
                    CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS ||
                view->transforms[compute->transform_id].consumer_execution_unit_id !=
                    unit->unit_id) {
                failure_reason = 16;
                goto out;
            }
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_3D:
            if (!i || view->computes[i-1].type != CONFINFER_MODEL_IMAGE_COMPUTE_MATMUL_PACK_1D ||
                config->kernel_id !=
                    CONFINFER_MODEL_IMAGE_KERNEL_MATMUL_FP32_PACKED_NEON_4X8 ||
                compute->transform_id != CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID ||
                !compute->range[0] || !compute->range[1] || !compute->range[2] ||
                compute->range[3] ||
                !kernel_config_nc_is_valid(config, compute->range[1]) ||
                compute->tile[0] != (config->nc ? config->nc : config->nr) ||
                !gemm_row_tile_is_valid(compute->range[2], compute->tile[1], config->mr)) {
                failure_reason = 17;
                goto out;
            }
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D:
            if (!is_packed_conv2d_kernel(config->kernel_id) ||
                compute->transform_id != CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID ||
                !compute->range[0] || !compute->range[1] ||
                !compute->range[2] || !compute->range[3] ||
                !kernel_config_nc_is_valid(config, compute->range[2]) ||
                compute->tile[0] != (config->nc ? config->nc : config->nr) ||
                (is_depthwise_kernel(config->kernel_id) ? compute->tile[1] != config->mr :
                 !gemm_row_tile_is_valid(compute->range[3], compute->tile[1], config->mr))) {
                failure_reason = 13;
                goto out;
            }
            break;
        case CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D:
            if ((config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON &&
                 config->kernel_id !=
                     CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_CSR_FP32_SPMM &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_SEQUENCE_ROWS &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_RSUM &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_RMAX &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_ARGMAX_FP32_NEON_U16 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_APPEND_X32 &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC &&
                 config->kernel_id != CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW) ||
                unit->layer_count != 1U ||
                compute->transform_id != CONFINFER_MODEL_IMAGE_INVALID_TRANSFORM_ID ||
                !compute->range[0] || !compute->tile[0] ||
                compute->tile[0] != config->nc ||
                ((config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA ||
                  config->kernel_id ==
                      CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8 ||
                  config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16 ||
                  config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16) ?
                     !compute->range[1] : compute->range[1]) ||
                compute->range[2] || compute->range[3] ||
                compute->tile[1]) {
                failure_reason = 15;
                goto out;
            }
            if (((config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_RSUM ||
                  config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_RMAX) &&
                 !pool_reduce_is_valid(view, unit, compute, config->kernel_id)) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16 &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_TANH) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8 &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_GELU) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_RELU_FP32_NEON &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_RELU) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SIGMOID_FP32_NEONFMA_U16 &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_SIGMOID) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SOFTMAX_FP32_NEONFMA &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_SOFTMAX) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NEON &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_BATCHNORM2D) ||
                (config->kernel_id ==
                     CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8 &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_BATCHNORM2D) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MAXPOOL2D_FP32_RANGE &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_MAXPOOL2D) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_AVGPOOL2D_FP32_RANGE &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_AVGPOOL2D) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_MAXPOOL2D_FP32_9P4C &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_ADAPTIVEMAXPOOL2D) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADAPTIVE_AVGPOOL2D_FP32_9P4C &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_ADAPTIVEAVGPOOL2D) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ADD_FP32_NEON_U8 &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_ADD) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MUL_FP32_NEON_U8 &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_MUL) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_BIAS_ADD_FP32_NEON_U8 &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_BIASADD) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_LAYERNORM_FP32_NEON_U16 &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_LAYERNORM) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_GROUPNORM_FP32_NEON_U16 &&
                 view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_GROUPNORM) ||
                ((config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_X32_COPY_NC ||
                  config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_APPEND_X32) &&
                 !concat_compute_is_valid(view, unit, compute)) ||
                (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW &&
                 compute->range[0] != 1U)) {
                failure_reason = 16;
                goto out;
            }
            if (config->kernel_id ==
                    CONFINFER_MODEL_IMAGE_KERNEL_BATCHNORM2D_FP32_NHWC_NEON_2X8) {
                const confinfer_model_image_layer_io_t *bn_io =
                    &view->layer_ios[unit->layer_begin];
                const confinfer_model_image_value_desc_t *input = NULL;
                const confinfer_model_image_value_desc_t *output = NULL;
                if (bn_io->input_ref_count != 1U || bn_io->output_ref_count != 1U) {
                    failure_reason = 16;
                    goto out;
                }
                input = find_value_desc(
                    view, view->input_refs[bn_io->input_ref_begin].value_id);
                output = find_value_desc(
                    view, view->output_refs[bn_io->output_ref_begin].value_id);
                if (!input || !output || input->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NHWC ||
                    output->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NHWC ||
                    input->ndim != 4U || output->ndim != 4U ||
                    input->elem_count != output->elem_count ||
                    input->dims[1] == 0U ||
                    input->elem_count % input->dims[1] != 0U ||
                    compute->range[0] != input->elem_count / input->dims[1] ||
                    compute->range[1] != input->dims[1]) {
                    failure_reason = 16;
                    goto out;
                }
            }
            if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_GELU_FP32_NEONFMA_U8 ||
                config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TANH_FP32_NEONFMA_U16) {
                const confinfer_model_image_layer_io_t *io =
                    &view->layer_ios[unit->layer_begin];
                const confinfer_model_image_value_desc_t *input = NULL;
                const confinfer_model_image_value_desc_t *output = NULL;
                if (io->input_ref_count != 1U || io->output_ref_count != 1U) {
                    failure_reason = 16;
                    goto out;
                }
                input = find_value_desc(view, view->input_refs[io->input_ref_begin].value_id);
                output = find_value_desc(view, view->output_refs[io->output_ref_begin].value_id);
                if (!input || !output ||
                    input->dtype != CONFINFER_DTYPE_FP32 ||
                    output->dtype != CONFINFER_DTYPE_FP32 ||
                    input->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
                    output->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
                    input->elem_count != output->elem_count ||
                    input->ndim != output->ndim ||
                    compute->range[0] != input->elem_count) {
                    failure_reason = 16;
                    goto out;
                }
                for (uint32_t d = 0; d < input->ndim; ++d) {
                    if (input->dims[d] != output->dims[d]) {
                        failure_reason = 16;
                        goto out;
                    }
                }
            }
            if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_MULC_FP32_NEON_U8) {
                const confinfer_model_image_layer_io_t *io = &view->layer_ios[unit->layer_begin];
                if (view->layers[unit->layer_begin].layer_type != CONFINFER_LAYER_MUL ||
                    io->input_ref_count != 2U || io->output_ref_count != 1U) {
                    failure_reason = 16; goto out;
                }
                const confinfer_model_image_value_desc_t *a = find_value_desc(
                    view, view->input_refs[io->input_ref_begin].value_id);
                const confinfer_model_image_value_desc_t *b = find_value_desc(
                    view, view->input_refs[io->input_ref_begin + 1U].value_id);
                const confinfer_model_image_value_desc_t *y = find_value_desc(
                    view, view->output_refs[io->output_ref_begin].value_id);
                if (!a || !b || !y ||
                    a->dtype != CONFINFER_DTYPE_FP32 || b->dtype != CONFINFER_DTYPE_FP32 ||
                    y->dtype != CONFINFER_DTYPE_FP32 ||
                    a->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
                    b->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
                    y->layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE ||
                    (a->elem_count != 1U && b->elem_count != 1U) ||
                    (a->elem_count != 1U && a->elem_count != y->elem_count) ||
                    (b->elem_count != 1U && b->elem_count != y->elem_count) ||
                    y->ndim != (a->ndim > b->ndim ? a->ndim : b->ndim) ||
                    compute->range[0] != y->elem_count) {
                    failure_reason = 16; goto out;
                }
                for (uint32_t d = 0; d < y->ndim; ++d) {
                    const uint32_t ad = d < y->ndim - a->ndim ? 1U : a->dims[d - (y->ndim - a->ndim)];
                    const uint32_t bd = d < y->ndim - b->ndim ? 1U : b->dims[d - (y->ndim - b->ndim)];
                    if (y->dims[d] != (ad > bd ? ad : bd)) {
                        failure_reason = 16; goto out;
                    }
                }
            }
            if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CAUSAL_MASK_FP32_NEON_U16 &&
                !causal_mask_compute_is_valid(model,view,unit,compute)) {
                failure_reason=16;goto out;
            }
            if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_ROTARY_FP32_NEON_U8 &&
                !rotary_compute_is_valid(model,view,unit,compute)) {
                failure_reason=16;goto out;
            }
            if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_EMBEDDING_FP32_ROWS &&
                !embedding_compute_is_valid(model,view,unit,compute)) {
                failure_reason=16;goto out;
            }
            if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_CONCAT_PARAM_COPY &&
                !concat_param_compute_is_valid(model, view, unit, compute)) {
                failure_reason = 16; goto out;
            }
            if (config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_SLICE_COPY &&
                !slice_compute_is_valid(view, unit, config, compute->range[0])) {
                failure_reason = 16;
                goto out;
            }
            if ((config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_X32_NEON ||
                 config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_BLOCKS ||
                 config->kernel_id == CONFINFER_MODEL_IMAGE_KERNEL_TRANSPOSE_COPY) &&
                !transpose_compute_is_valid(view, unit, config, compute->range[0])) {
                failure_reason = 16;
                goto out;
            }
            break;
        default:
            failure_reason = 14;
            goto out;
        }
    }
    for (uint32_t i = 0; i < view->header->execution_unit_count; ++i) {
        if (!unit_seen[i] &&
            view->kernel_configs[view->execution_units[i].kernel_config_id].kernel_id !=
                CONFINFER_MODEL_IMAGE_KERNEL_INFERENCE_ALIAS_VIEW) {
            failure_reason = 20;
            goto out;
        }
    }
    for (uint32_t i = 0; i < view->header->memory_region_count; ++i) {
        const confinfer_model_image_memory_region_t *region =
            &view->memory_regions[i];
        if (region->flags != CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED ||
            region->storage == CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME) {
            if (region->storage != CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME ||
                region->offset > view->runtime_size ||
                region->size > view->runtime_size - region->offset) {
                failure_reason = 21;
                goto out;
            }
        }
    }
    result = TEE_SUCCESS;
out:
#if CONFINFER_TA_LOG
    if (result != TEE_SUCCESS && failure_reason) {
        EMSG("compute plan rejected: reason=%u", failure_reason);
    }
#endif
    TEE_Free(unit_seen);
    return result;
}

TEE_Result ta_model_open_partition_image(const ta_model_t *model,
                                         confinfer_partition_id_t partition_id,
                                         ta_partition_image_view_t *view)
{
    const confinfer_model_image_partition_entry_t *entry = NULL;
    const uint8_t *base = NULL;
    const confinfer_partition_image_header_t *hdr = NULL;
    uint32_t layer_desc_span = 0;
    uint32_t value_desc_span = 0;
    uint32_t layer_io_span = 0;
    uint32_t input_ref_span = 0;
    uint32_t output_ref_span = 0;
    uint32_t param_ref_span = 0;
    uint32_t execution_unit_span = 0;
    uint32_t execution_unit_input_ref_span = 0;
    uint32_t execution_unit_output_ref_span = 0;
    uint32_t memory_region_span = 0;
    uint32_t transform_span = 0;
    uint32_t compute_span = 0;
    uint32_t kernel_config_span = 0;
    uint32_t static_cursor = 0;

    if (!view) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    TEE_MemFill(view, 0, sizeof(*view));

    entry = ta_model_partition_entry(model, partition_id);
    if (!entry) {
        return TEE_ERROR_ITEM_NOT_FOUND;
    }

    base = ta_model_partition_static_data(model, entry);
    if (!base || entry->static_size < sizeof(*hdr) ||
        !image_pointer_is_aligned(base)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    hdr = (const confinfer_partition_image_header_t *)base;
    if (hdr->magic != CONFINFER_PARTITION_IMAGE_MAGIC ||
        hdr->partition_id != partition_id ||
        hdr->static_size != entry->static_size ||
        hdr->runtime_data_size != entry->runtime_size) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    if (!image_mul_u32(hdr->layer_count,
                       sizeof(confinfer_model_image_layer_desc_t),
                       &layer_desc_span) ||
        !image_mul_u32(hdr->value_count,
                       sizeof(confinfer_model_image_value_desc_t),
                       &value_desc_span) ||
        !image_mul_u32(hdr->layer_count,
                       sizeof(confinfer_model_image_layer_io_t),
                       &layer_io_span) ||
        !image_mul_u32(hdr->input_ref_count,
                       sizeof(confinfer_model_image_value_ref_t),
                       &input_ref_span) ||
        !image_mul_u32(hdr->output_ref_count,
                       sizeof(confinfer_model_image_value_ref_t),
                       &output_ref_span) ||
        !image_mul_u32(hdr->param_ref_count,
                       sizeof(confinfer_model_image_param_ref_t),
                       &param_ref_span) ||
        !image_mul_u32(hdr->execution_unit_count,
                       sizeof(confinfer_model_image_execution_unit_t),
                       &execution_unit_span) ||
        !image_mul_u32(hdr->execution_unit_input_ref_count,
                       sizeof(confinfer_model_image_value_ref_t),
                       &execution_unit_input_ref_span) ||
        !image_mul_u32(hdr->execution_unit_output_ref_count,
                       sizeof(confinfer_model_image_value_ref_t),
                       &execution_unit_output_ref_span) ||
        !image_mul_u32(hdr->memory_region_count,
                       sizeof(confinfer_model_image_memory_region_t),
                       &memory_region_span) ||
        !image_mul_u32(hdr->transform_count,
                       sizeof(confinfer_model_image_transform_t),
                       &transform_span) ||
        !image_mul_u32(hdr->compute_count,
                       sizeof(confinfer_model_image_compute_t),
                       &compute_span) ||
        !image_mul_u32(hdr->kernel_config_count,
                       sizeof(confinfer_model_image_kernel_config_t),
                       &kernel_config_span) ||
        hdr->input_count > UINT32_MAX - hdr->output_count ||
        hdr->input_count + hdr->output_count >
            UINT32_MAX - hdr->internal_count ||
        hdr->input_count + hdr->output_count + hdr->internal_count !=
            hdr->value_count) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (hdr->param_ref_off > hdr->static_size ||
        hdr->attr_blob_off > hdr->static_size ||
        hdr->attr_blob_off < hdr->param_ref_off ||
        hdr->attr_blob_size > hdr->static_size - hdr->attr_blob_off ||
        !image_range_ok(hdr->static_size, hdr->layer_desc_off, layer_desc_span) ||
        !image_range_ok(hdr->static_size, hdr->value_desc_off, value_desc_span) ||
        !image_range_ok(hdr->static_size, hdr->layer_io_off, layer_io_span) ||
        !image_range_ok(hdr->static_size, hdr->input_ref_off, input_ref_span) ||
        !image_range_ok(hdr->static_size, hdr->output_ref_off, output_ref_span) ||
        !image_range_ok(hdr->static_size, hdr->execution_unit_off, execution_unit_span) ||
        !image_range_ok(hdr->static_size, hdr->execution_unit_input_ref_off,
                        execution_unit_input_ref_span) ||
        !image_range_ok(hdr->static_size, hdr->execution_unit_output_ref_off,
                        execution_unit_output_ref_span) ||
        !image_range_ok(hdr->static_size, hdr->memory_region_off, memory_region_span) ||
        !image_range_ok(hdr->static_size, hdr->transform_off, transform_span) ||
        !image_range_ok(hdr->static_size, hdr->compute_off, compute_span) ||
        !image_range_ok(hdr->static_size, hdr->kernel_config_off, kernel_config_span) ||
        !image_offset_is_aligned(hdr->layer_desc_off) ||
        !image_offset_is_aligned(hdr->value_desc_off) ||
        !image_offset_is_aligned(hdr->layer_io_off) ||
        !image_offset_is_aligned(hdr->input_ref_off) ||
        !image_offset_is_aligned(hdr->output_ref_off) ||
        !image_offset_is_aligned(hdr->param_ref_off) ||
        !image_offset_is_aligned(hdr->execution_unit_off) ||
        !image_offset_is_aligned(hdr->execution_unit_input_ref_off) ||
        !image_offset_is_aligned(hdr->execution_unit_output_ref_off) ||
        !image_offset_is_aligned(hdr->memory_region_off) ||
        !image_offset_is_aligned(hdr->transform_off) ||
        !image_offset_is_aligned(hdr->compute_off) ||
        !image_offset_is_aligned(hdr->kernel_config_off) ||
        !image_offset_is_aligned(hdr->attr_blob_off)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    if (!image_range_ok(hdr->static_size, hdr->param_ref_off, param_ref_span) ||
        hdr->layer_desc_off < sizeof(*hdr) ||
        hdr->layer_desc_off > hdr->value_desc_off ||
        layer_desc_span > hdr->value_desc_off - hdr->layer_desc_off ||
        hdr->value_desc_off > hdr->layer_io_off ||
        value_desc_span > hdr->layer_io_off - hdr->value_desc_off ||
        hdr->layer_io_off > hdr->input_ref_off ||
        layer_io_span > hdr->input_ref_off - hdr->layer_io_off ||
        hdr->input_ref_off > hdr->output_ref_off ||
        input_ref_span > hdr->output_ref_off - hdr->input_ref_off ||
        hdr->output_ref_off > hdr->param_ref_off ||
        output_ref_span > hdr->param_ref_off - hdr->output_ref_off ||
        hdr->param_ref_off > hdr->execution_unit_off ||
        param_ref_span > hdr->execution_unit_off - hdr->param_ref_off ||
        hdr->execution_unit_off > hdr->execution_unit_input_ref_off ||
        execution_unit_span >
            hdr->execution_unit_input_ref_off - hdr->execution_unit_off ||
        hdr->execution_unit_input_ref_off > hdr->execution_unit_output_ref_off ||
        execution_unit_input_ref_span >
            hdr->execution_unit_output_ref_off - hdr->execution_unit_input_ref_off ||
        hdr->execution_unit_output_ref_off > hdr->memory_region_off ||
        execution_unit_output_ref_span >
            hdr->memory_region_off - hdr->execution_unit_output_ref_off ||
        hdr->memory_region_off > hdr->transform_off ||
        memory_region_span > hdr->transform_off - hdr->memory_region_off ||
        hdr->transform_off > hdr->compute_off ||
        transform_span > hdr->compute_off - hdr->transform_off ||
        hdr->compute_off > hdr->kernel_config_off ||
        compute_span > hdr->kernel_config_off - hdr->compute_off ||
        hdr->kernel_config_off > hdr->attr_blob_off ||
        kernel_config_span > hdr->attr_blob_off - hdr->kernel_config_off) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    /* 与 serialize_partition_static() 使用同一固定表顺序重新推导全部边界。 */
    static_cursor = sizeof(*hdr);
    if (!image_take_aligned_block(&static_cursor, hdr->layer_desc_off,
                                  layer_desc_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->value_desc_off,
                                  value_desc_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->layer_io_off,
                                  layer_io_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->input_ref_off,
                                  input_ref_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->output_ref_off,
                                  output_ref_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->param_ref_off,
                                  param_ref_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->execution_unit_off,
                                  execution_unit_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor,
                                  hdr->execution_unit_input_ref_off,
                                  execution_unit_input_ref_span,
                                  hdr->static_size) ||
        !image_take_aligned_block(&static_cursor,
                                  hdr->execution_unit_output_ref_off,
                                  execution_unit_output_ref_span,
                                  hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->memory_region_off,
                                  memory_region_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->transform_off,
                                  transform_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->compute_off,
                                  compute_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->kernel_config_off,
                                  kernel_config_span, hdr->static_size) ||
        !image_take_aligned_block(&static_cursor, hdr->attr_blob_off,
                                  hdr->attr_blob_size, hdr->static_size) ||
        !image_align_up_u32(static_cursor, CONFINFER_MODEL_IMAGE_ALIGNMENT,
                            &static_cursor) ||
        static_cursor != hdr->static_size) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    view->header = hdr;
    view->layers = (const confinfer_model_image_layer_desc_t *)(base + hdr->layer_desc_off);
    view->values = (const confinfer_model_image_value_desc_t *)(base + hdr->value_desc_off);
    view->layer_ios = (const confinfer_model_image_layer_io_t *)(base + hdr->layer_io_off);
    view->input_refs = (const confinfer_model_image_value_ref_t *)(base + hdr->input_ref_off);
    view->output_refs = (const confinfer_model_image_value_ref_t *)(base + hdr->output_ref_off);
    view->param_refs = (const confinfer_model_image_param_ref_t *)(base + hdr->param_ref_off);
    view->execution_units = (const confinfer_model_image_execution_unit_t *)
        (base + hdr->execution_unit_off);
    view->execution_unit_input_refs = (const confinfer_model_image_value_ref_t *)
        (base + hdr->execution_unit_input_ref_off);
    view->execution_unit_output_refs = (const confinfer_model_image_value_ref_t *)
        (base + hdr->execution_unit_output_ref_off);
    view->memory_regions = (const confinfer_model_image_memory_region_t *)
        (base + hdr->memory_region_off);
    view->transforms = (const confinfer_model_image_transform_t *)(base + hdr->transform_off);
    view->computes = (const confinfer_model_image_compute_t *)
        (base + hdr->compute_off);
    view->kernel_configs = (const confinfer_model_image_kernel_config_t *)
        (base + hdr->kernel_config_off);
    view->attr_blob = base + hdr->attr_blob_off;
    view->runtime_base = (uint8_t *)model->image_data + entry->runtime_off;
    view->runtime_size = entry->runtime_size;
    {
        const TEE_Result result =
            validate_compute_plan(view, model);

#if CONFINFER_TA_LOG
        if (result != TEE_SUCCESS) {
            const confinfer_model_image_memory_region_t *control =
                find_memory_region(
                    view, CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL);

            EMSG("ModelImage partition validation failed: partition=%u "
                 "res=0x%x computes=%u runtime_size=%u "
                 "control_size=%u",
                 partition_id, result, hdr->compute_count, entry->runtime_size,
                 control ? control->size : 0U);
        }
#endif
        return result;
    }
}

static ta_value_t *value_by_id(ta_partition_t *part, confinfer_value_id_t value_id)
{
    uint32_t i = 0;

    if (!part || value_id == 0) {
        return NULL;
    }
    for (i = 0; i < part->value_count; ++i) {
        if (part->values[i].value_id == value_id) {
            return &part->values[i];
        }
    }
    return NULL;
}

static TEE_Result build_partition_values(ta_partition_t *part,
                                         const ta_partition_image_view_t *view)
{
    uint32_t i = 0;
    uint8_t *runtime_data = NULL;

    if (view->header->value_count == 0) {
        return TEE_SUCCESS;
    }
    /*
     * 普通 value 绑定到 runtime_data 中固定的切片.
     * 融合中间 value 只有语义对象 data.ptr 保持为空. 它不能进入
     * reference backend 而是由已验证的 fused kernel 在寄存器中消除.
     */
    runtime_data = view->runtime_base;

    part->values = TEE_Malloc(view->header->value_count * sizeof(*part->values),
                              TEE_MALLOC_FILL_ZERO);
    if (!part->values) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }

    for (i = 0; i < view->header->value_count; ++i) {
        const confinfer_model_image_value_desc_t *src = &view->values[i];
        ta_value_t *dst = &part->values[i];

        dst->value_id = src->value_id;
        dst->producer_layer_id = src->producer_layer_id;
        dst->output_index = src->output_index;
        dst->kind = src->kind;
        if (!value_storage_is_valid(view, src)) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        if (src->storage == CONFINFER_MODEL_IMAGE_VALUE_STORAGE_RUNTIME_DATA) {
            ta_data_init_from_value_desc(&dst->data, src,
                                         runtime_data + src->data_offset);
        } else {
            ta_data_init_from_value_desc(&dst->data, src, NULL);
        }

        switch (src->role) {
        case CONFINFER_MODEL_IMAGE_VALUE_INPUT:
            dst->role_flags = TA_VALUE_ROLE_INPUT;
            break;
        case CONFINFER_MODEL_IMAGE_VALUE_OUTPUT:
            dst->role_flags = TA_VALUE_ROLE_OUTPUT;
            break;
        case CONFINFER_MODEL_IMAGE_VALUE_INTERNAL:
            dst->role_flags = TA_VALUE_ROLE_INTERNAL;
            break;
        default:
            return TEE_ERROR_BAD_PARAMETERS;
        }
    }
    return TEE_SUCCESS;
}

static TEE_Result bind_unit_transforms(ta_partition_t *part)
{
    if (!part->execution_unit_count ||
        part->execution_unit_count > UINT32_MAX / sizeof(*part->unit_bindings))
        return TEE_ERROR_BAD_PARAMETERS;
    part->unit_bindings = TEE_Malloc(part->execution_unit_count * sizeof(*part->unit_bindings),
                                    TEE_MALLOC_FILL_ZERO);
    if (!part->unit_bindings) return TEE_ERROR_OUT_OF_MEMORY;
    for (uint32_t i = 0; i < part->transform_count; ++i) {
        const confinfer_model_image_transform_t *t = &part->transforms[i];
        if (t->consumer_execution_unit_id >= part->execution_unit_count ||
            t->transform_id != i) return TEE_ERROR_BAD_PARAMETERS;
        ta_unit_binding_t *binding = &part->unit_bindings[t->consumer_execution_unit_id];
        switch (t->kind) {
        case CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_PARAMETER:
        case CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_MATMUL_RHS:
        case CONFINFER_MODEL_IMAGE_TRANSFORM_PACK_CSR:
            if (binding->pack) return TEE_ERROR_BAD_PARAMETERS;
            binding->pack = t;
            break;
        case CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION:
        case CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_POOL_INDIRECTION:
            if (binding->indirection) return TEE_ERROR_BAD_PARAMETERS;
            binding->indirection = t;
            break;
        case CONFINFER_MODEL_IMAGE_TRANSFORM_NCHW_TO_NHWC:
            break;
        default:
            return TEE_ERROR_BAD_PARAMETERS;
        }
    }
    return TEE_SUCCESS;
}

static TEE_Result build_partition_layers(const ta_model_t *model,
                                         ta_partition_t *part,
                                         const ta_partition_image_view_t *view)
{
    uint32_t i = 0;
    uint32_t param_base = 0;

    /*
     * 即使许多字段仍指向 image 仍展开 layer 对象
     * 因为执行代码需要稳定的 partition 局部视图
     * 无需每次执行都追踪原始表
     */
    if (part->layer_count == 0) {
        return TEE_SUCCESS;
    }

    const uint32_t inputs = view->header->input_ref_count;
    const uint32_t outputs = view->header->output_ref_count;
    if ((uint64_t)inputs + outputs > UINT32_MAX / sizeof(*part->value_refs) ||
        part->layer_count > UINT32_MAX / sizeof(*part->layers))
        return TEE_ERROR_BAD_PARAMETERS;
    if (inputs || outputs) {
        part->value_refs = TEE_Malloc((inputs + outputs) * sizeof(*part->value_refs), 0);
        if (!part->value_refs) return TEE_ERROR_OUT_OF_MEMORY;
        for (uint32_t j = 0; j < inputs + outputs; ++j) {
            const confinfer_model_image_value_ref_t *ref = j < inputs ?
                &view->input_refs[j] : &view->output_refs[j - inputs];
            part->value_refs[j] = value_by_id(part, ref->value_id);
            if (!part->value_refs[j]) return TEE_ERROR_BAD_PARAMETERS;
        }
    }
    part->layers = TEE_Malloc(part->layer_count * sizeof(*part->layers),
                              TEE_MALLOC_FILL_ZERO);
    if (!part->layers) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }

    for (i = 0; i < part->layer_count; ++i) {
        if (view->layer_ios[i].param_ref_count >
            UINT32_MAX / sizeof(*part->params) - part->param_count)
            return TEE_ERROR_BAD_PARAMETERS;
        part->param_count += view->layer_ios[i].param_ref_count;
    }
    if (part->param_count > 0) {
        part->params = TEE_Malloc(part->param_count * sizeof(*part->params),
                                  TEE_MALLOC_FILL_ZERO);
        if (!part->params) {
            return TEE_ERROR_OUT_OF_MEMORY;
        }
    }

    for (i = 0; i < part->layer_count; ++i) {
        const confinfer_model_image_layer_desc_t *src = &view->layers[i];
        const confinfer_model_image_layer_io_t *io = &view->layer_ios[i];
        ta_layer_t *dst = &part->layers[i];
        uint32_t j = 0;

        dst->layer_id = src->layer_id;
        dst->layer_type = src->layer_type;
        dst->layer_flags = src->flags;
        dst->workspace = NULL;
        dst->workspace_bytes = src->workspace_bytes;
        dst->input_value_count = io->input_ref_count;
        dst->output_value_count = io->output_ref_count;
        dst->param_ref_count = io->param_ref_count;
        if (io->input_ref_begin > inputs ||
            dst->input_value_count > inputs - io->input_ref_begin ||
            io->output_ref_begin > outputs ||
            dst->output_value_count > outputs - io->output_ref_begin ||
            io->param_ref_begin > view->header->param_ref_count ||
            dst->param_ref_count > view->header->param_ref_count - io->param_ref_begin ||
            dst->param_ref_count > part->param_count - param_base) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        dst->param_refs = view->param_refs + io->param_ref_begin;
        dst->param_begin = param_base;
        if (src->attr_size > 0) {
            if (src->attr_off > view->header->attr_blob_size ||
                src->attr_size > view->header->attr_blob_size - src->attr_off) {
                return TEE_ERROR_BAD_PARAMETERS;
            }
            dst->attr.ptr = view->attr_blob + src->attr_off;
            dst->attr.size = src->attr_size;
        }

        if (dst->param_ref_count > 0) {
            for (j = 0; j < dst->param_ref_count; ++j) {
                const confinfer_model_image_param_ref_t *ref = &dst->param_refs[j];
                const confinfer_model_image_param_desc_t *param_desc =
                    ta_model_find_param_desc(model, ref->param_id);
                ta_param_t *param = &part->params[param_base + j];
                const void *param_buffer = NULL;

                if (!param_desc) {
                    return TEE_ERROR_BAD_PARAMETERS;
                }
                param_buffer = ta_model_param_buffer(model, param_desc);
                if (!param_buffer && param_desc->byte_size > 0) {
                    return TEE_ERROR_BAD_PARAMETERS;
                }

                param->param_id = param_desc->param_id;
                param->owner_layer_id = param_desc->owner_layer_id;
                param->owner_partition_id = param_desc->owner_partition_id;
                param->flags = param_desc->flags;
                param->role = param_desc->role;
                ta_data_init_from_param_desc(&param->data,
                                             param_desc,
                                             param_buffer);
            }
            param_base += dst->param_ref_count;
        }

        if (dst->input_value_count)
            dst->inputs = part->value_refs + io->input_ref_begin;
        if (dst->output_value_count)
            dst->outputs = part->value_refs + inputs + io->output_ref_begin;
    }
    return bind_unit_transforms(part);
}

static ta_param_t *find_layer_param_by_role(ta_partition_t *part,
                                            ta_layer_t *layer,
                                            uint32_t role)
{
    uint32_t i = 0;

    if (!part || !layer || !part->params) {
        return NULL;
    }
    for (i = 0; i < layer->param_ref_count; ++i) {
        if (layer->param_refs[i].role == role) {
            return &part->params[layer->param_begin + i];
        }
    }
    return NULL;
}

ta_param_t *ta_runtime_find_layer_param_by_role(ta_partition_t *part,
                                                ta_layer_t *layer,
                                                uint32_t role)
{
    return find_layer_param_by_role(part, layer, role);
}

static const confinfer_model_image_memory_region_t *find_partition_memory_region(
    const ta_partition_t *part, uint32_t region_id)
{
    uint32_t i = 0;

    if (!part || !part->memory_regions) {
        return NULL;
    }
    for (i = 0; i < part->memory_region_count; ++i) {
        if (part->memory_regions[i].region_id == region_id) {
            return &part->memory_regions[i];
        }
    }
    return NULL;
}

static uint8_t *partition_region_data(ta_model_t *model,
                                      ta_partition_t *part,
                                      const confinfer_model_image_memory_region_t *region)
{
    const confinfer_model_image_header_t *header = ta_model_image_header(model);

    if (!model || !part || !region || !header) {
        return NULL;
    }
    if (region->storage == CONFINFER_MODEL_IMAGE_STORAGE_MODEL_PARAM_DATA) {
        return (uint8_t *)model->image_data + header->param_data_off + region->offset;
    }
    if (region->storage == CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME) {
        return part->runtime_base + region->offset;
    }
    return NULL;
}

const confinfer_model_image_memory_region_t *
ta_runtime_find_partition_memory_region(const ta_partition_t *part,
                                        uint32_t region_id)
{
    return find_partition_memory_region(part, region_id);
}

uint8_t *ta_runtime_partition_region_data(
    ta_model_t *model, ta_partition_t *part,
    const confinfer_model_image_memory_region_t *region)
{
    return partition_region_data(model, part, region);
}

void *ta_runtime_region_data(ta_model_t *model,
                             ta_partition_t *part,
                             uint32_t region_id,
                             uint32_t min_size)
{
    const confinfer_model_image_memory_region_t *region =
        find_partition_memory_region(part, region_id);

    if (!region || !(region->flags & CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED) ||
        min_size > region->size) {
        return NULL;
    }
    return partition_region_data(model, part, region);
}

TEE_Result ta_model_materialize_partition(ta_model_t *model,
                                          confinfer_partition_id_t partition_id,
                                          ta_partition_t *part)
{
    ta_partition_image_view_t view;
#if CONFINFER_TA_LOG && CONFINFER_TA_ENABLE_TIMING
    confinfer_ta_timer_t prepare_timer;
#endif
    TEE_Result res = TEE_SUCCESS;

    if (!model || !part || !model->is_registered) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    TEE_MemFill(part, 0, sizeof(*part));
    part->partition_id = CONFINFER_INVALID_PARTITION_ID;

    res = ta_model_open_partition_image(model, partition_id, &view);
    if (res != TEE_SUCCESS) {
        return res;
    }

    part->partition_id = partition_id;
    part->domain = CONFINFER_DATA_TEE;
    part->flags = view.header->flags;
    part->layer_count = view.header->layer_count;
    part->input_count = view.header->input_count;
    part->output_count = view.header->output_count;
    part->internal_count = view.header->internal_count;
    part->value_count = view.header->value_count;
    part->execution_unit_count = view.header->execution_unit_count;
    part->compute_count = view.header->compute_count;
    part->kernel_config_count = view.header->kernel_config_count;
    part->memory_region_count = view.header->memory_region_count;
    part->transform_count = view.header->transform_count;
    part->execution_units = view.execution_units;
    part->computes = view.computes;
    part->kernel_configs = view.kernel_configs;
    part->memory_regions = view.memory_regions;
    part->transforms = view.transforms;
    part->static_base = (const uint8_t *)view.header;
    part->runtime_base = view.runtime_base;
    part->runtime_size = view.runtime_size;

    {
        const confinfer_model_image_memory_region_t *control_region =
            find_partition_memory_region(
                part, CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL);

        if (!control_region ||
            control_region->storage !=
                CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME ||
            control_region->offset > part->runtime_size ||
            control_region->size >
                part->runtime_size - control_region->offset) {
            ta_partition_release(part);
            return TEE_ERROR_BAD_PARAMETERS;
        }
        part->parallel_control_base =
            part->runtime_base + control_region->offset;
        part->parallel_control_size = control_region->size;
    }

    res = build_partition_values(part, &view);
    if (res != TEE_SUCCESS) {
        ta_partition_release(part);
        return res;
    }

    res = build_partition_layers(model, part, &view);
    if (res != TEE_SUCCESS) {
        ta_partition_release(part);
        return res;
    }

    {
        const confinfer_model_image_memory_region_t *workspace_region =
            find_partition_memory_region(part, CONFINFER_MODEL_IMAGE_REGION_WORKSPACE);
        uint32_t i = 0;

        if (workspace_region &&
            (workspace_region->flags & CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED)) {
            if (workspace_region->storage !=
                    CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME ||
                workspace_region->offset > part->runtime_size ||
                workspace_region->size > part->runtime_size - workspace_region->offset) {
                ta_partition_release(part);
                return TEE_ERROR_BAD_PARAMETERS;
            }
            for (i = 0; i < part->layer_count; ++i) {
                if (part->layers[i].workspace_bytes > workspace_region->size) {
                    ta_partition_release(part);
                    return TEE_ERROR_BAD_PARAMETERS;
                }
                part->layers[i].workspace = part->runtime_base + workspace_region->offset;
            }
        }
    }

#if CONFINFER_TA_LOG && CONFINFER_TA_ENABLE_TIMING
    confinfer_ta_timer_start(&prepare_timer);
#endif
    res = ta_validate_phase_groups(part, ta_model_image_header(model)->execution_slot_count);
    if (res != TEE_SUCCESS) { ta_partition_release(part); return res; }
    res=ta_validate_sequence_partition(model,part);
    if(res!=TEE_SUCCESS){ta_partition_release(part);return res;}
    res=ta_validate_csr_partition(model,part);
    if(res!=TEE_SUCCESS){ta_partition_release(part);return res;}
    if (model->worker_view) {
        return TEE_SUCCESS;
    }
    for(uint32_t i=0;i<part->param_count;++i)
        if(part->params[i].role==CONFINFER_PARAM_ROLE_STATE)
            TEE_MemFill(part->params[i].data.ptr,0,part->params[i].data.byte_size);
    res = ta_runtime_apply_prepare_transforms(model, part);
    if (res != TEE_SUCCESS) {
        ta_partition_release(part);
        return res;
    }
    TEE_MemFill(part->parallel_control_base, 0, part->parallel_control_size);
#if CONFINFER_TA_LOG && CONFINFER_TA_ENABLE_TIMING
    IMSG("[perf][ta] prepare_partition=%u transform_elapsed_ms=%llu",
         partition_id,
         (unsigned long long)confinfer_ta_timer_elapsed_ms(&prepare_timer));
#endif

    return TEE_SUCCESS;
}

void ta_partition_release(ta_partition_t *part)
{
    uint32_t i = 0;

    if (!part) {
        return;
    }
    if (part->layers) {
        for (i = 0; i < part->layer_count; ++i) {
            ta_release_layer(&part->layers[i]);
        }
        TEE_Free(part->layers);
    }
    if (part->values) {
        for (i = 0; i < part->value_count; ++i) {
            ta_release_value(&part->values[i]);
        }
        TEE_Free(part->values);
    }
    if (part->params) {
        TEE_Free(part->params);
    }
    TEE_Free(part->value_refs);
    TEE_Free(part->unit_bindings);
    TEE_MemFill(part, 0, sizeof(*part));
    part->partition_id = CONFINFER_INVALID_PARTITION_ID;
}

ta_value_t *ta_partition_find_value_by_id(ta_partition_t *part,
                                          confinfer_value_id_t value_id)
{
    return value_by_id(part, value_id);
}

bool ta_model_invocations_are_quiescent(const ta_model_t *model)
{
    uint32_t i = 0;

    if (!model || !model->is_registered || !model->partitions) {
        return false;
    }
    for (i = 0; i < model->partition_count; ++i) {
        const ta_partition_t *part = &model->partitions[i];
        const uint32_t *control = (const uint32_t *)part->parallel_control_base;
        const uint32_t state = control && part->parallel_control_size >= 8U ?
            __atomic_load_n(&control[1], __ATOMIC_ACQUIRE) :
            CONFINFER_PARALLEL_INVOCATION_IDLE;

        if (state != CONFINFER_PARALLEL_INVOCATION_IDLE &&
            state != CONFINFER_PARALLEL_INVOCATION_COMPLETED &&
            state != CONFINFER_PARALLEL_INVOCATION_FAILED) {
            return false;
        }
    }
    return true;
}

void ta_model_release(ta_model_t *model)
{
    ta_model_store_t *store = ta_runtime_store();
    uint32_t i = 0;

    if (!model) {
        return;
    }

    ta_release_model_image(model);

    for (i = 0; i < store->model_count; ++i) {
        if (store->models[i] == model) {
            uint32_t j = i;
            for (; j + 1 < store->model_count; ++j) {
                store->models[j] = store->models[j + 1];
            }
            store->models[store->model_count - 1] = NULL;
            store->model_count -= 1;
            break;
        }
    }
    TEE_Free(model);
}
