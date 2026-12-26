#include <inttypes.h>
#include <stdint.h>
#include <tee_internal_api.h>
#include <confinfer_ta_backend.h>
#include <confinfer_ta_commands.h>
#include <confinfer_ta_config.h>
#include <confinfer_ta_runtime.h>
#include <confinfer_ta_timer.h>

#define RANGE_TIMEOUT_MS UINT32_C(30000)
#define RANGE_SPINS UINT32_C(4096)
#define RANGE_MAGIC UINT32_C(0x43524331)

typedef struct {
    uint32_t magic, state, worker_count, entered_workers;
    uint32_t exited_workers, slot_phase[4], lifecycle_reserved[7];
    uint32_t compute_index, next_tile, cursor_reserved[14];
    uint32_t barrier_arrivals, barrier_reserved[15];
    uint32_t failure, failure_reserved[15];
} range_control_t;

_Static_assert(sizeof(range_control_t) == 256, "range control cache lines");

typedef struct {
    uint32_t kind;
    uint32_t span;
    uint32_t owner_tiles;
    uint32_t logical_tiles;
} phase_group_t;

static void relax(uint32_t *spins, uint32_t *calls)
{
    __asm__ volatile("yield" ::: "memory");
    if (++*spins == RANGE_SPINS) {
        *spins = 0;
        ++*calls;
        (void)TEE_Wait(1U);
    }
}

static ta_model_t *find_model(confinfer_model_id_t id)
{
    ta_model_t *model = ta_model_find(id);
    return model && model->is_registered ? model : NULL;
}

static bool supports_parallel(const ta_model_t *model)
{
    const confinfer_model_image_header_t *header = ta_model_image_header(model);
    return model && header && !model->image_owned &&
        header->plan_profile == CONFINFER_MODEL_IMAGE_PLAN_PARALLEL &&
        (header->exec_mode == CONFINFER_MODEL_IMAGE_EXEC_TEE_PARALLEL ||
         header->exec_mode ==
             CONFINFER_MODEL_IMAGE_EXEC_TEE_PARALLEL_TRUSTSPAN);
}

static uint32_t status_for(TEE_Result result)
{
    if (result == TEE_SUCCESS) return CONFINFER_STATUS_OK;
    if (result == TEE_ERROR_ITEM_NOT_FOUND) return CONFINFER_STATUS_NOT_FOUND;
    if (result == TEE_ERROR_BUSY || result == TEE_ERROR_BAD_STATE)
        return CONFINFER_STATUS_NOT_READY;
    return CONFINFER_STATUS_BAD_REQUEST;
}

static range_control_t *get_control(ta_partition_t *partition)
{
    if (!partition || !partition->parallel_control_base ||
        partition->parallel_control_size < sizeof(range_control_t)) return NULL;
    return (range_control_t *)partition->parallel_control_base;
}

static bool wait_equal(uint32_t *value, uint32_t expected,
                       range_control_t *control, uint32_t *calls)
{
    confinfer_ta_timer_t timer;
    uint32_t spins = 0;
    confinfer_ta_timer_start(&timer);
    while (confinfer_ta_timer_elapsed_ms(&timer) < RANGE_TIMEOUT_MS) {
        if (__atomic_load_n(value, __ATOMIC_ACQUIRE) == expected) return true;
        if (__atomic_load_n(&control->failure, __ATOMIC_ACQUIRE)) return false;
        relax(&spins, calls);
    }
    return false;
}

static uint32_t divide_round_up(uint32_t value, uint32_t tile)
{
    return tile ? value / tile + (value % tile != 0U) : 0U;
}

/*
 * A generic IGEMM indirection tile and every Conv tile with the same M index
 * have a fixed producer-consumer relation.  They may be owned by one slot:
 * table writes and output writes for distinct M tiles never overlap.  The TEE
 * validates the REE-selected group before any execution.  The
 * compressed depthwise row table deliberately remains a separate phase.
 */
static bool conv_indirection_group(const ta_partition_t *partition,
                                   uint32_t phase,
                                   uint32_t worker_count,
                                   phase_group_t *group)
{
    const confinfer_model_image_compute_t *setup = NULL;
    const confinfer_model_image_compute_t *conv = NULL;
    const confinfer_model_image_execution_unit_t *unit = NULL;
    const confinfer_model_image_kernel_config_t *config = NULL;
    const confinfer_model_image_transform_t *transform = NULL;
    uint32_t owner_tiles = 0;
    uint32_t conv_tiles = 0;

    if (!partition || !group || worker_count < 2U ||
        phase + 1U >= partition->compute_count)
        return false;
    setup = &partition->computes[phase];
    conv = &partition->computes[phase + 1U];
    if (setup->type != CONFINFER_MODEL_IMAGE_COMPUTE_INDIRECTION_1D ||
        conv->type != CONFINFER_MODEL_IMAGE_COMPUTE_CONV_4D ||
        setup->execution_unit_id != conv->execution_unit_id ||
        setup->execution_unit_id >= partition->execution_unit_count ||
        setup->transform_id >= partition->transform_count)
        return false;
    unit = &partition->execution_units[setup->execution_unit_id];
    if (unit->kernel_config_id >= partition->kernel_config_count)
        return false;
    config = &partition->kernel_configs[unit->kernel_config_id];
    transform = &partition->transforms[setup->transform_id];
    if ((config->kernel_id !=
             CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_FP32_INDIRECTION_IGEMM &&
         config->kernel_id !=
             CONFINFER_MODEL_IMAGE_KERNEL_CONV2D_RELU_FP32_INDIRECTION_IGEMM) ||
        transform->kind != CONFINFER_MODEL_IMAGE_TRANSFORM_BUILD_INDIRECTION ||
        transform->phase != CONFINFER_MODEL_IMAGE_TRANSFORM_EXECUTE ||
        transform->consumer_execution_unit_id != unit->unit_id ||
        setup->range[0] != conv->range[3] ||
        setup->tile[0] != conv->tile[1])
        return false;
    owner_tiles = ta_backend_compute_tile_count(setup);
    conv_tiles = ta_backend_compute_tile_count(conv);
    if (!owner_tiles || owner_tiles < worker_count || !conv_tiles ||
        owner_tiles != divide_round_up(conv->range[3], conv->tile[1]) ||
        conv_tiles % owner_tiles || owner_tiles > UINT32_MAX - conv_tiles)
        return false;
    group->kind = CONFINFER_PHASE_CONV_INDIRECTION;
    group->span = 2U;
    group->owner_tiles = owner_tiles;
    group->logical_tiles = owner_tiles + conv_tiles;
    return true;
}

static bool same_elementwise_geometry(
    const confinfer_model_image_compute_t *first,
    const confinfer_model_image_compute_t *second)
{
    if (!first || !second ||
        first->type != CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D ||
        second->type != CONFINFER_MODEL_IMAGE_COMPUTE_ELEMENTWISE_1D)
        return false;
    for (uint32_t i = 0; i < 4U; ++i) {
        if (first->range[i] != second->range[i]) return false;
    }
    return first->tile[0] == second->tile[0] &&
        first->tile[1] == second->tile[1];
}

/* Exact value edges only. Multi-tile chains stay unary. */
static bool pointwise_edge(const ta_partition_t *partition,
                           uint32_t first_phase, uint32_t second_phase,
                           uint32_t tiles, uint32_t slots)
{
    const confinfer_model_image_compute_t *first = NULL;
    const confinfer_model_image_compute_t *second = NULL;
    const confinfer_model_image_execution_unit_t *first_unit = NULL;
    const confinfer_model_image_execution_unit_t *second_unit = NULL;
    const ta_layer_t *first_layer = NULL;
    const ta_layer_t *second_layer = NULL;
    uint32_t first_kernel = 0;
    uint32_t second_kernel = 0;

    if (!partition || second_phase >= partition->compute_count)
        return false;
    first = &partition->computes[first_phase];
    second = &partition->computes[second_phase];
    if (!same_elementwise_geometry(first, second) ||
        first->execution_unit_id >= partition->execution_unit_count ||
        second->execution_unit_id >= partition->execution_unit_count)
        return false;
    first_unit = &partition->execution_units[first->execution_unit_id];
    second_unit = &partition->execution_units[second->execution_unit_id];
    if (first_unit->layer_count != 1U || second_unit->layer_count != 1U ||
        first_unit->layer_begin >= partition->layer_count ||
        second_unit->layer_begin >= partition->layer_count ||
        first_unit->kernel_config_id >= partition->kernel_config_count ||
        second_unit->kernel_config_id >= partition->kernel_config_count)
        return false;
    first_kernel = partition->kernel_configs[
        first_unit->kernel_config_id].kernel_id;
    second_kernel = partition->kernel_configs[
        second_unit->kernel_config_id].kernel_id;
    const uint32_t inputs = confinfer_pointwise_edge_inputs(first_kernel, second_kernel, tiles, slots);
    first_layer = &partition->layers[first_unit->layer_begin];
    second_layer = &partition->layers[second_unit->layer_begin];
    if (!inputs || first_layer->output_value_count != 1U ||
        second_layer->input_value_count != inputs || !first_layer->outputs ||
        !first_layer->outputs[0] || !second_layer->inputs) return false;
    for (uint32_t i = 0; i < inputs; ++i)
        if (first_layer->outputs[0] == second_layer->inputs[i]) return true;
    return false;
}

static bool pointwise_chain_group(const ta_partition_t *partition,
                                  uint32_t phase,
                                  uint32_t worker_count,
                                  phase_group_t *group)
{
    if (!partition || !group || worker_count < 2U || phase >= partition->compute_count)
        return false;
    const uint32_t span = partition->computes[phase].group_span;
    const uint32_t tiles = ta_backend_compute_tile_count(&partition->computes[phase]);
    if (span < 2U || span > partition->compute_count - phase ||
        !tiles || tiles > UINT32_MAX / span ||
        (tiles == 1U && span > CONFINFER_GATE_CHAIN_MAX)) return false;
    for (uint32_t i = 1U; i < span; ++i)
        if (!pointwise_edge(partition, phase + i - 1U, phase + i, tiles, worker_count))
            return false;
    group->kind = CONFINFER_PHASE_POINTWISE_CHAIN;
    group->span = span;
    group->owner_tiles = tiles;
    group->logical_tiles = tiles * span;
    return true;
}

TEE_Result ta_validate_phase_groups(const ta_partition_t *partition, uint32_t slots)
{
    if (!partition || !slots || slots > 4U) return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t phase = 0; phase < partition->compute_count;) {
        const confinfer_model_image_compute_t *head = &partition->computes[phase];
        phase_group_t checked = {0};
        if (!head->group_span || head->group_span > partition->compute_count - phase)
            return TEE_ERROR_BAD_PARAMETERS;
        switch (head->group_kind) {
        case CONFINFER_PHASE_SINGLE:
            if (head->group_span != 1U) return TEE_ERROR_BAD_PARAMETERS;
            break;
        case CONFINFER_PHASE_CONV_INDIRECTION:
            if (head->group_span != 2U ||
                !conv_indirection_group(partition, phase, slots, &checked))
                return TEE_ERROR_BAD_PARAMETERS;
            break;
        case CONFINFER_PHASE_POINTWISE_CHAIN:
            if (!pointwise_chain_group(partition, phase, slots, &checked))
                return TEE_ERROR_BAD_PARAMETERS;
            break;
        default: return TEE_ERROR_BAD_PARAMETERS;
        }
        for (uint32_t i = 1U; i < head->group_span; ++i)
            if (partition->computes[phase+i].group_kind ||
                partition->computes[phase+i].group_span) return TEE_ERROR_BAD_PARAMETERS;
        phase += head->group_span;
    }
    return TEE_SUCCESS;
}

static bool load_phase_group(const ta_partition_t *partition, uint32_t phase,
                            phase_group_t *group)
{
    if (!partition || !group || phase >= partition->compute_count) return false;
    const confinfer_model_image_compute_t *head = &partition->computes[phase];
    group->kind = head->group_kind;
    group->span = head->group_span;
    group->owner_tiles = ta_backend_compute_tile_count(head);
    if (!group->span || group->span > partition->compute_count - phase ||
        !group->owner_tiles) return false;
    uint64_t logical = group->owner_tiles;
    if (group->kind == CONFINFER_PHASE_CONV_INDIRECTION)
        logical += ta_backend_compute_tile_count(&partition->computes[phase+1U]);
    else if (group->kind == CONFINFER_PHASE_POINTWISE_CHAIN)
        logical *= group->span;
    if (logical > UINT32_MAX) return false;
    group->logical_tiles = (uint32_t)logical;
    return true;
}

static TEE_Result execute_group_tile(ta_model_t *model,
                                     ta_partition_t *partition,
                                     uint32_t phase,
                                     const phase_group_t *group,
                                     uint32_t owner_tile,
                                     uint32_t *local_tiles)
{
    TEE_Result result = TEE_SUCCESS;

    result = ta_backend_execute_compute_tile(
        ta_backend_default(), model, partition, phase, owner_tile);
    if (result != TEE_SUCCESS) return result;
    ++*local_tiles;
    if (group->kind == CONFINFER_PHASE_CONV_INDIRECTION) {
        const uint32_t conv_tiles = ta_backend_compute_tile_count(
            &partition->computes[phase + 1U]);
        const uint32_t outer_tiles = conv_tiles / group->owner_tiles;

        for (uint32_t outer = 0; outer < outer_tiles; ++outer) {
            result = ta_backend_execute_compute_tile(
                ta_backend_default(), model, partition, phase + 1U,
                outer * group->owner_tiles + owner_tile);
            if (result != TEE_SUCCESS) return result;
            ++*local_tiles;
        }
    } else if (group->kind == CONFINFER_PHASE_POINTWISE_CHAIN) {
        for (uint32_t offset = 1U; offset < group->span; ++offset) {
            result = ta_backend_execute_compute_tile(
                ta_backend_default(), model, partition, phase + offset,
                owner_tile);
            if (result != TEE_SUCCESS) return result;
            ++*local_tiles;
        }
    }
    return TEE_SUCCESS;
}

static TEE_Result execute_ranges(ta_model_t *model, ta_partition_t *partition,
                                 range_control_t *control, uint32_t slot,
                                 uint32_t *local_tiles, uint32_t *calls)
{
    uint32_t spins = 0;
    *local_tiles = 0;
    if (slot >= control->worker_count || slot >= 4U)
        return TEE_ERROR_BAD_PARAMETERS;
    for (uint32_t phase = 0; phase < partition->compute_count;) {
        confinfer_ta_timer_t barrier_timer;
        phase_group_t group;
        if (!load_phase_group(partition, phase, &group))
            return TEE_ERROR_BAD_PARAMETERS;
        __atomic_store_n(&control->slot_phase[slot], phase + 1U,
                         __ATOMIC_RELEASE);
        while (__atomic_load_n(&control->compute_index, __ATOMIC_ACQUIRE) ==
               phase) {
            const uint32_t tile = __atomic_fetch_add(
                &control->next_tile, CONFINFER_PARALLEL_CURSOR_CLAIM_TILES,
                __ATOMIC_RELAXED);
            if (tile < group.owner_tiles) {
                const uint32_t remaining = group.owner_tiles - tile;
                const uint32_t claimed_tiles =
                    remaining < CONFINFER_PARALLEL_CURSOR_CLAIM_TILES ?
                    remaining : CONFINFER_PARALLEL_CURSOR_CLAIM_TILES;

                for (uint32_t claimed = 0; claimed < claimed_tiles; ++claimed) {
                    TEE_Result result = execute_group_tile(
                        model, partition, phase, &group, tile + claimed,
                        local_tiles);
                    if (result != TEE_SUCCESS) {
                        __atomic_store_n(&control->failure, result,
                                         __ATOMIC_RELEASE);
                        return result;
                    }
                }
                continue;
            }
            if (__atomic_add_fetch(&control->barrier_arrivals, 1U,
                                   __ATOMIC_ACQ_REL) == control->worker_count) {
                __atomic_store_n(&control->next_tile, 0U, __ATOMIC_RELAXED);
                __atomic_store_n(&control->barrier_arrivals, 0U,
                                 __ATOMIC_RELAXED);
                __atomic_store_n(&control->compute_index, phase + group.span,
                                 __ATOMIC_RELEASE);
            } else {
                __atomic_store_n(&control->slot_phase[slot],
                                 UINT32_C(0x80000000) | (phase + 1U),
                                 __ATOMIC_RELEASE);
                confinfer_ta_timer_start(&barrier_timer);
                while (__atomic_load_n(&control->compute_index,
                                       __ATOMIC_ACQUIRE) == phase) {
                    if (__atomic_load_n(&control->failure, __ATOMIC_ACQUIRE))
                        return TEE_ERROR_GENERIC;
                    if (confinfer_ta_timer_elapsed_ms(&barrier_timer) >=
                        RANGE_TIMEOUT_MS) {
#if CONFINFER_TA_LOG
                        EMSG("parallel barrier timeout phase=%" PRIu32
                             " slot=%" PRIu32 " arrivals=%" PRIu32
                             " progress=%08" PRIx32 "/%08" PRIx32
                             "/%08" PRIx32 "/%08" PRIx32,
                             phase, slot,
                             __atomic_load_n(&control->barrier_arrivals,
                                             __ATOMIC_ACQUIRE),
                             __atomic_load_n(&control->slot_phase[0],
                                             __ATOMIC_ACQUIRE),
                             __atomic_load_n(&control->slot_phase[1],
                                             __ATOMIC_ACQUIRE),
                             __atomic_load_n(&control->slot_phase[2],
                                             __ATOMIC_ACQUIRE),
                             __atomic_load_n(&control->slot_phase[3],
                                             __ATOMIC_ACQUIRE));
#endif
                        __atomic_store_n(&control->failure, TEE_ERROR_BUSY,
                                         __ATOMIC_RELEASE);
                        return TEE_ERROR_BUSY;
                    }
                    relax(&spins, calls);
                }
            }
            break;
        }
        if (__atomic_load_n(&control->failure, __ATOMIC_ACQUIRE))
            return TEE_ERROR_GENERIC;
        phase += group.span;
    }
    return TEE_SUCCESS;
}

TEE_Result confinfer_ta_parallel_capability(void *ctx, uint32_t types,
                                            TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_VALUE_INOUT, TEE_PARAM_TYPE_NONE,
        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    (void)ctx;
    if (types != expected || params[0].value.a != CONFINFER_PROTOCOL_VERSION ||
        params[0].value.b) return TEE_ERROR_BAD_PARAMETERS;
    params[0].value.a = CONFINFER_SECURE_EXECUTION_SLOTS <
            CONFINFER_PARALLEL_MAX_WORKERS ?
        CONFINFER_SECURE_EXECUTION_SLOTS : CONFINFER_PARALLEL_MAX_WORKERS;
    return TEE_SUCCESS;
}

TEE_Result confinfer_ta_parallel_worker(void *ctx, uint32_t types,
                                       TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT,
        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    const confinfer_parallel_worker_req_t *req = params[0].memref.buffer;
    confinfer_parallel_worker_rsp_t *rsp = params[1].memref.buffer;
    confinfer_wait_stats_t waits = { 0 };
    confinfer_parallel_worker_profile_t *profile = params[1].memref.buffer;
    const bool collect = params[1].memref.size >= sizeof(*profile);
    ta_model_t *model = NULL;
    ta_partition_t *part = NULL;
    range_control_t *control = NULL;
    confinfer_ta_timer_t timer;
    uint32_t spins = 0, local_tiles = 0;
    TEE_Result result = TEE_SUCCESS;
    (void)ctx;
    if (types != expected || params[0].memref.size != sizeof(*req) ||
        params[1].memref.size < sizeof(*rsp) || !req || !rsp ||
        req->version != CONFINFER_PROTOCOL_VERSION ||
        req->worker_count < 2U ||
        req->worker_count > CONFINFER_PARALLEL_MAX_WORKERS)
        return TEE_ERROR_BAD_PARAMETERS;
    TEE_MemFill(rsp, 0, sizeof(*rsp));
    rsp->version = CONFINFER_PROTOCOL_VERSION;
    rsp->model_id = req->model_id;
    rsp->partition_id = req->partition_id;
    rsp->worker_slot = UINT32_MAX;
    params[1].memref.size = sizeof(*rsp);
    model = find_model(req->model_id);
    part = model ? ta_model_find_partition(model, req->partition_id) : NULL;
    control = get_control(part);
    if (!model || !part || !control || !supports_parallel(model)) {
        result = TEE_ERROR_ITEM_NOT_FOUND;
        goto out;
    }
    confinfer_ta_timer_start(&timer);
    while ((__atomic_load_n(&control->state, __ATOMIC_ACQUIRE) !=
            CONFINFER_PARALLEL_INVOCATION_INITIALIZING ||
            control->worker_count != req->worker_count) &&
           confinfer_ta_timer_elapsed_ms(&timer) < RANGE_TIMEOUT_MS)
        relax(&spins, &waits.entry);
    if (control->state != CONFINFER_PARALLEL_INVOCATION_INITIALIZING) {
        result = TEE_ERROR_BUSY;
        goto out;
    }
    rsp->worker_slot = __atomic_add_fetch(
        &control->entered_workers, 1U, __ATOMIC_ACQ_REL);
    if (!wait_equal(&control->state, CONFINFER_PARALLEL_INVOCATION_ACTIVE,
                    control, &waits.entry)) {
        result = TEE_ERROR_BUSY;
        goto out;
    }
    result = execute_ranges(model, part, control, rsp->worker_slot,
                            &local_tiles, &waits.barrier);
    __atomic_fetch_add(&control->exited_workers, 1U, __ATOMIC_RELEASE);
out:
    rsp->completed_tiles = local_tiles;
    rsp->invocation_state = control ? control->state :
        CONFINFER_PARALLEL_INVOCATION_FAILED;
    if (collect) {
        profile->waits = waits;
        params[1].memref.size = sizeof(*profile);
    }
    rsp->status = status_for(result);
    return result;
}

TEE_Result confinfer_ta_parallel_execute(void *ctx, uint32_t types,
                                        TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(
        TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_INPUT,
        TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT);
    const confinfer_parallel_execute_req_t *req = params[0].memref.buffer;
    confinfer_parallel_execute_rsp_t *rsp = params[3].memref.buffer;
    confinfer_wait_stats_t waits = { 0 };
    confinfer_parallel_execute_profile_t *profile = params[3].memref.buffer;
    const bool collect = params[3].memref.size >= sizeof(*profile);
    ta_model_t *model = NULL;
    ta_partition_t *part = NULL;
    range_control_t *control = NULL;
    uint32_t input_bytes = 0, output_bytes = 0, local_tiles = 0;
    uint32_t total_tiles = 0, planned_tiles = 0, barrier_count = 0;
    TEE_Result result = TEE_SUCCESS;
    (void)ctx;
    if (types != expected || params[0].memref.size != sizeof(*req) ||
        params[3].memref.size < sizeof(*rsp) || !req || !rsp ||
        req->version != CONFINFER_PROTOCOL_VERSION || !req->worker_count ||
        req->worker_count > CONFINFER_PARALLEL_MAX_WORKERS ||
        req->input_bytes != params[1].memref.size ||
        req->output_bytes != params[2].memref.size)
        return TEE_ERROR_BAD_PARAMETERS;
    TEE_MemFill(rsp, 0, sizeof(*rsp));
    rsp->version = CONFINFER_PROTOCOL_VERSION;
    rsp->model_id = req->model_id;
    rsp->partition_id = req->partition_id;
    rsp->worker_count = req->worker_count;
    params[3].memref.size = sizeof(*rsp);
    model = find_model(req->model_id);
    part = model ? ta_model_find_partition(model, req->partition_id) : NULL;
    control = get_control(part);
    if (!model || !part || !control || !supports_parallel(model) ||
        ta_model_image_header(model)->execution_slot_count != req->worker_count) {
        result = TEE_ERROR_ITEM_NOT_FOUND;
        goto out;
    }
    result = ta_runtime_partition_input_bytes(part, &input_bytes);
    if (result == TEE_SUCCESS)
        result = ta_runtime_partition_output_bytes(part, &output_bytes);
    if (result != TEE_SUCCESS || input_bytes != req->input_bytes ||
        output_bytes != req->output_bytes ||
        req->input_count != part->input_count ||
        req->output_count != part->output_count) {
        result = TEE_ERROR_BAD_PARAMETERS;
        goto out;
    }
    for (uint32_t i = 0; i < part->compute_count; ++i) {
        uint32_t count = ta_backend_compute_tile_count(&part->computes[i]);
        if (!count || total_tiles > UINT32_MAX - count) {
            result = TEE_ERROR_BAD_PARAMETERS;
            goto out;
        }
        total_tiles += count;
    }
    for (uint32_t phase = 0; phase < part->compute_count;) {
        phase_group_t group;
        if (!load_phase_group(part, phase, &group) ||
            planned_tiles > UINT32_MAX - group.logical_tiles) {
            result = TEE_ERROR_BAD_PARAMETERS;
            goto out;
        }
        planned_tiles += group.logical_tiles;
        ++barrier_count;
        phase += group.span;
    }
    if (planned_tiles != total_tiles) {
        result = TEE_ERROR_BAD_PARAMETERS;
        goto out;
    }
    TEE_MemFill(control, 0, sizeof(*control));
    control->magic = RANGE_MAGIC;
    control->worker_count = req->worker_count;
    __atomic_store_n(&control->state,
                     CONFINFER_PARALLEL_INVOCATION_INITIALIZING,
                     __ATOMIC_RELEASE);
    if (!wait_equal(&control->entered_workers, req->worker_count - 1U,
                    control, &waits.entry)) {
        result = TEE_ERROR_BUSY;
        goto fail;
    }
    result = ta_runtime_import_partition_inputs(
        part, params[1].memref.buffer, req->input_bytes);
    if (result == TEE_SUCCESS)
        result = ta_runtime_initialize_execution_regions(model, part);
    if (result != TEE_SUCCESS) goto fail;
    __atomic_store_n(&control->state, CONFINFER_PARALLEL_INVOCATION_ACTIVE,
                     __ATOMIC_RELEASE);
    result = execute_ranges(model, part, control, 0U, &local_tiles,
                            &waits.barrier);
    if (result != TEE_SUCCESS) goto fail;
    if (!wait_equal(&control->exited_workers, req->worker_count - 1U,
                    control, &waits.exit)) {
        result = TEE_ERROR_BUSY;
        goto fail;
    }
    result = ta_runtime_export_partition_outputs(
        part, params[2].memref.buffer, output_bytes);
    if (result != TEE_SUCCESS) goto fail;
    rsp->compute_count = part->compute_count;
    rsp->tile_count = total_tiles;
    rsp->completed_tiles = local_tiles;
    rsp->produced_outputs = part->output_count;
    rsp->output_bytes = output_bytes;
    rsp->barrier_count = barrier_count;
    __atomic_store_n(&control->state, CONFINFER_PARALLEL_INVOCATION_COMPLETED,
                     __ATOMIC_RELEASE);
    goto out;
fail:
    __atomic_store_n(&control->failure, result, __ATOMIC_RELEASE);
    __atomic_store_n(&control->state, CONFINFER_PARALLEL_INVOCATION_FAILED,
                     __ATOMIC_RELEASE);
out:
    rsp->invocation_state = control ? control->state :
        CONFINFER_PARALLEL_INVOCATION_FAILED;
    if (collect) {
        profile->waits = waits;
        params[3].memref.size = sizeof(*profile);
    }
    rsp->status = status_for(result);
    return result;
}

