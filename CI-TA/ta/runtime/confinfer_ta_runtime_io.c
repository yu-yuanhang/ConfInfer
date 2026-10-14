#include <stdint.h>

#include <tee_internal_api.h>

#include <confinfer_ta_runtime.h>

static TEE_Result partition_role_bytes(const ta_partition_t *part,
                                       uint32_t role,
                                       uint32_t expected_count,
                                       uint32_t *byte_size)
{
    uint32_t total = 0;
    uint32_t seen = 0;

    if (!part || !byte_size || !part->values) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    for (uint32_t i = 0; i < part->value_count; ++i) {
        const ta_value_t *value = &part->values[i];

        if (!(value->role_flags & role)) {
            continue;
        }
        if (!value->data.ptr || value->data.byte_size > UINT32_MAX - total) {
            return TEE_ERROR_BAD_STATE;
        }
        total += value->data.byte_size;
        seen += 1;
    }
    if (seen != expected_count) {
        return TEE_ERROR_BAD_STATE;
    }
    *byte_size = total;
    return TEE_SUCCESS;
}

TEE_Result ta_runtime_partition_input_bytes(const ta_partition_t *part,
                                            uint32_t *byte_size)
{
    return partition_role_bytes(part, TA_VALUE_ROLE_INPUT,
                                part ? part->input_count : 0, byte_size);
}

TEE_Result ta_runtime_partition_output_bytes(const ta_partition_t *part,
                                             uint32_t *byte_size)
{
    return partition_role_bytes(part, TA_VALUE_ROLE_OUTPUT,
                                part ? part->output_count : 0, byte_size);
}

TEE_Result ta_runtime_import_partition_inputs(ta_partition_t *part,
                                              const uint8_t *input_blob,
                                              uint32_t input_blob_size)
{
    const uint8_t *cursor = input_blob;
    uint32_t expected_size = 0;

    if (!part || (input_blob_size && !input_blob) ||
        ta_runtime_partition_input_bytes(part, &expected_size) != TEE_SUCCESS ||
        input_blob_size != expected_size) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    for (uint32_t i = 0; i < part->value_count; ++i) {
        ta_value_t *value = &part->values[i];

        if (!(value->role_flags & TA_VALUE_ROLE_INPUT)) {
            continue;
        }
        if (value->data.byte_size) {
            TEE_MemMove(value->data.ptr, cursor, value->data.byte_size);
            cursor += value->data.byte_size;
        }
    }
    return TEE_SUCCESS;
}

TEE_Result ta_runtime_export_partition_outputs(const ta_partition_t *part,
                                               uint8_t *output_blob,
                                               uint32_t output_blob_size)
{
    uint8_t *cursor = output_blob;
    uint32_t expected_size = 0;

    if (!part || (output_blob_size && !output_blob) ||
        ta_runtime_partition_output_bytes(part, &expected_size) != TEE_SUCCESS ||
        output_blob_size != expected_size) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    for (uint32_t i = 0; i < part->value_count; ++i) {
        const ta_value_t *value = &part->values[i];

        if (!(value->role_flags & TA_VALUE_ROLE_OUTPUT)) {
            continue;
        }
        if (value->data.byte_size) {
            TEE_MemMove(cursor, value->data.ptr, value->data.byte_size);
            cursor += value->data.byte_size;
        }
    }
    return TEE_SUCCESS;
}
