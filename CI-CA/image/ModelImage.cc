#include <image/ModelImage.h>

#include <algorithm>

namespace Kernel {
namespace image {

namespace {

template<typename T>
bool range_is_inside(size_t offset, size_t span, size_t total)
{
    return offset <= total && span <= total - offset;
}

bool align_up_checked(size_t value, size_t alignment, size_t *aligned)
{
    if (!aligned || !alignment || value > SIZE_MAX - (alignment - 1U)) {
        return false;
    }
    *aligned = (value + alignment - 1U) / alignment * alignment;
    return true;
}

template<typename T>
T *offset_ptr(uint8_t *base, size_t total, size_t offset, size_t span)
{
    if (nullptr == base || !range_is_inside<T>(offset, span, total)) {
        return nullptr;
    }
    return reinterpret_cast<T *>(base + offset);
}

template<typename T>
const T *offset_ptr(const uint8_t *base, size_t total, size_t offset, size_t span)
{
    if (nullptr == base || !range_is_inside<T>(offset, span, total)) {
        return nullptr;
    }
    return reinterpret_cast<const T *>(base + offset);
}

} // namespace

ModelImage::ModelImage() : _buffer() {}

bool ModelImage::valid() const
{
    const ModelImageHeader *hdr = header();
    size_t partition_table_span = 0;
    size_t param_desc_span = 0;
    size_t expected = 0;
    size_t expected_static = 0;
    size_t expected_runtime = 0;

    if (nullptr == hdr) {
        return false;
    }
    partition_table_span = static_cast<size_t>(hdr->partition_count) *
                           sizeof(ModelImagePartitionEntry);
    param_desc_span = static_cast<size_t>(hdr->param_desc_count) *
                      sizeof(ModelImageParamDesc);
    if (hdr->magic != CONFINFER_MODEL_IMAGE_MAGIC) {
        return false;
    }
    if (hdr->version_major != CONFINFER_MODEL_IMAGE_VERSION_MAJOR) {
        return false;
    }
    if (hdr->version_minor != CONFINFER_MODEL_IMAGE_VERSION_MINOR) {
        return false;
    }
    if (hdr->plan_profile > CONFINFER_MODEL_IMAGE_PLAN_PARALLEL) {
        return false;
    }
    if (hdr->execution_slot_count == 0U ||
        hdr->execution_slot_count > CONFINFER_PARALLEL_MAX_WORKERS ||
        hdr->reserved0 ||
        (hdr->plan_profile != CONFINFER_MODEL_IMAGE_PLAN_PARALLEL &&
         hdr->execution_slot_count != 1U)) {
        return false;
    }
    if ((hdr->plan_profile == CONFINFER_MODEL_IMAGE_PLAN_PARALLEL &&
         hdr->exec_mode != CONFINFER_MODEL_IMAGE_EXEC_TEE_PARALLEL &&
         hdr->exec_mode !=
             CONFINFER_MODEL_IMAGE_EXEC_TEE_PARALLEL_TRUSTSPAN) ||
        (hdr->plan_profile != CONFINFER_MODEL_IMAGE_PLAN_PARALLEL &&
         hdr->exec_mode != CONFINFER_MODEL_IMAGE_EXEC_TEE_SINGLE)) {
        return false;
    }
    if (hdr->header_size != sizeof(ModelImageHeader)) {
        return false;
    }
    if (hdr->total_size != _buffer.size()) {
        return false;
    }
    if (0 == hdr->static_span_size || 0 == hdr->runtime_span_size ||
        hdr->static_span_size != hdr->runtime_span_offset ||
        hdr->static_span_size % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
        hdr->runtime_span_offset % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
        hdr->runtime_span_size % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
        !range_is_inside<void>(hdr->runtime_span_offset, hdr->runtime_span_size,
                               _buffer.size()) ||
        hdr->runtime_span_size != hdr->total_size - hdr->runtime_span_offset) {
        return false;
    }
    if (partition_table_span > UINT32_MAX || param_desc_span > UINT32_MAX) {
        return false;
    }
    if (!align_up_checked(sizeof(ModelImageHeader), CONFINFER_MODEL_IMAGE_ALIGNMENT,
                          &expected) || hdr->partition_table_off != expected ||
        !range_is_inside<void>(hdr->partition_table_off, partition_table_span,
                               hdr->static_span_size)) {
        return false;
    }
    if (hdr->partition_table_size != partition_table_span) {
        return false;
    }
    if (!align_up_checked(hdr->partition_table_off + partition_table_span,
                          CONFINFER_MODEL_IMAGE_ALIGNMENT, &expected) ||
        hdr->param_desc_off != expected ||
        !range_is_inside<void>(hdr->param_desc_off, param_desc_span,
                               hdr->static_span_size)) {
        return false;
    }
    if (!range_is_inside<void>(hdr->param_data_off, hdr->param_data_size,
                               hdr->static_span_size) ||
        hdr->param_data_off % CONFINFER_MODEL_IMAGE_ALIGNMENT != 0) {
        return false;
    }

    if (hdr->parameter_view_count > CONFINFER_MODEL_IMAGE_MAX_COMPUTES ||
        hdr->parameter_binding_count > CONFINFER_MODEL_IMAGE_MAX_COMPUTES ||
        !align_up_checked(hdr->param_desc_off + param_desc_span,
                          CONFINFER_MODEL_IMAGE_ALIGNMENT, &expected) ||
        hdr->parameter_view_off != expected) return false;
    const size_t view_bytes = size_t(hdr->parameter_view_count) * sizeof(ModelImageParameterView);
    const size_t binding_bytes = size_t(hdr->parameter_binding_count) * sizeof(ModelImageParameterBinding);
    if (!range_is_inside<void>(hdr->parameter_view_off, view_bytes, hdr->static_span_size) ||
        !align_up_checked(size_t(hdr->parameter_view_off) + view_bytes,
                          CONFINFER_MODEL_IMAGE_ALIGNMENT, &expected) ||
        hdr->parameter_binding_off != expected ||
        !range_is_inside<void>(hdr->parameter_binding_off, binding_bytes, hdr->static_span_size)) return false;
    const auto* views = reinterpret_cast<const ModelImageParameterView*>(
        _buffer.data() + hdr->parameter_view_off);
    const ModelImagePartitionEntry *entries = partitionTable();
    const ModelImageParamDesc *descs = paramDescs();
    if (hdr->partition_count > 0 && nullptr == entries) {
        return false;
    }
    if (hdr->param_desc_count > 0 && nullptr == descs) {
        return false;
    }
    size_t param_cursor = 0, state_cursor = 0;
    for (uint32_t i = 0; i < hdr->param_desc_count; ++i) {
        const bool state=descs[i].role==CONFINFER_PARAM_ROLE_STATE;
        size_t& cursor=state?state_cursor:param_cursor;
        const size_t size=state?hdr->runtime_span_size:hdr->param_data_size;
        if (!align_up_checked(cursor, CONFINFER_MODEL_IMAGE_ALIGNMENT,&cursor) ||
            descs[i].data_offset != cursor || descs[i].storage_size < descs[i].byte_size ||
            cursor > size || descs[i].storage_size > size-cursor ||
            (state && descs[i].storage_size!=descs[i].byte_size)) return false;
        cursor += descs[i].storage_size;
    }
    for (uint32_t i = 0; i < hdr->parameter_view_count; ++i) {
        if (views[i].family != CONFINFER_PARAMETER_VIEW_FP32_GOI_X8 ||
            views[i].flags || views[i].reserved0 || views[i].reserved1 || !views[i].byte_size ||
            !align_up_checked(param_cursor, CONFINFER_MODEL_IMAGE_ALIGNMENT, &param_cursor) ||
            views[i].data_offset != param_cursor || param_cursor > hdr->param_data_size ||
            views[i].byte_size > hdr->param_data_size - param_cursor) return false;
        param_cursor += views[i].byte_size;
    }
    if (param_cursor != hdr->param_data_size) {
        return false;
    }

    if(!align_up_checked(state_cursor,CONFINFER_MODEL_IMAGE_PAGE_SIZE,&state_cursor) || state_cursor>hdr->runtime_span_size)return false;
    expected_runtime = hdr->runtime_span_offset+state_cursor;
    if (!align_up_checked(size_t(hdr->parameter_binding_off) + binding_bytes,
                          CONFINFER_MODEL_IMAGE_ALIGNMENT, &expected_static)) {
        return false;
    }
    for (uint32_t i = 0; i < hdr->partition_count; ++i) {
        if (!align_up_checked(expected_static, CONFINFER_MODEL_IMAGE_ALIGNMENT,
                              &expected_static) ||
            !align_up_checked(expected_runtime, CONFINFER_MODEL_IMAGE_PAGE_SIZE,
                              &expected_runtime) ||
            entries[i].static_off != expected_static ||
            entries[i].runtime_off != expected_runtime ||
            entries[i].static_size < sizeof(ModelPartitionImageHeader) ||
            entries[i].runtime_size == 0 ||
            entries[i].runtime_off % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
            entries[i].runtime_size % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
            !range_is_inside<void>(entries[i].static_off, entries[i].static_size,
                                   hdr->static_span_size) ||
            !range_is_inside<void>(entries[i].runtime_off, entries[i].runtime_size,
                                   hdr->total_size) ||
            entries[i].runtime_off < hdr->runtime_span_offset) {
            return false;
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (entries[j].partition_id == entries[i].partition_id) {
                return false;
            }
        }
        const auto *part_hdr = reinterpret_cast<const ModelPartitionImageHeader *>(
            _buffer.data() + entries[i].static_off);
        if (part_hdr->magic != CONFINFER_PARTITION_IMAGE_MAGIC ||
            part_hdr->version_major != CONFINFER_MODEL_IMAGE_VERSION_MAJOR ||
            part_hdr->version_minor != CONFINFER_MODEL_IMAGE_VERSION_MINOR ||
            part_hdr->partition_id != entries[i].partition_id ||
            part_hdr->static_size != entries[i].static_size ||
            part_hdr->runtime_data_size != entries[i].runtime_size) {
            return false;
        }
        const size_t region_span =
            static_cast<size_t>(part_hdr->memory_region_count) *
            sizeof(ModelImageMemoryRegion);
        if (!range_is_inside<void>(part_hdr->memory_region_off, region_span,
                                   entries[i].static_size)) {
            return false;
        }
        const auto *regions = reinterpret_cast<const ModelImageMemoryRegion *>(
            _buffer.data() + entries[i].static_off + part_hdr->memory_region_off);
        const ModelImageMemoryRegion *control = nullptr;
        size_t runtime_payload_end = 0;
        for (uint32_t region_index = 0;
             region_index < part_hdr->memory_region_count; ++region_index) {
            const ModelImageMemoryRegion& region = regions[region_index];
            const bool is_control =
                region.kind == CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL;

            if (region.storage == CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME) {
                if (!range_is_inside<void>(region.offset, region.size,
                                           entries[i].runtime_size)) {
                    return false;
                }
                if (!is_control) {
                    runtime_payload_end = std::max(
                        runtime_payload_end,
                        static_cast<size_t>(region.offset) + region.size);
                }
            }
            if (is_control) {
                if (control || region_index + 1U != part_hdr->memory_region_count ||
                    region.region_id != CONFINFER_MODEL_IMAGE_REGION_PARALLEL_CONTROL ||
                    region.storage != CONFINFER_MODEL_IMAGE_STORAGE_PARTITION_RUNTIME ||
                    region.flags != CONFINFER_MODEL_IMAGE_REGION_FLAG_ENABLED ||
                    region.size < CONFINFER_MODEL_IMAGE_PAGE_SIZE ||
                    region.size % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
                    region.alignment != CONFINFER_MODEL_IMAGE_PAGE_SIZE ||
                    region.offset % CONFINFER_MODEL_IMAGE_PAGE_SIZE != 0 ||
                    region.lifetime != CONFINFER_MODEL_IMAGE_LIFETIME_EXECUTE ||
                    region.layout != CONFINFER_MODEL_IMAGE_LAYOUT_OPAQUE_WORKSPACE ||
                    region.layout_kernel_config_id !=
                        CONFINFER_MODEL_IMAGE_INVALID_KERNEL_CONFIG_ID) {
                    return false;
                }
                control = &region;
            }
        }
        size_t expected_control_offset = 0;
        if (!control ||
            !align_up_checked(runtime_payload_end,
                              CONFINFER_MODEL_IMAGE_PAGE_SIZE,
                              &expected_control_offset) ||
            control->offset != expected_control_offset ||
            control->size > SIZE_MAX - expected_control_offset ||
            entries[i].runtime_size !=
                expected_control_offset + control->size) {
            return false;
        }
        expected_static += entries[i].static_size;
        expected_runtime += entries[i].runtime_size;
    }
    if (!align_up_checked(expected_static, CONFINFER_MODEL_IMAGE_ALIGNMENT,
                          &expected_static) ||
        hdr->param_data_off != expected_static ||
        !align_up_checked(static_cast<size_t>(hdr->param_data_off) +
                              hdr->param_data_size,
                          CONFINFER_MODEL_IMAGE_PAGE_SIZE, &expected_static) ||
        expected_static != hdr->static_span_size) {
        return false;
    }
    const size_t runtime_used = expected_runtime - hdr->runtime_span_offset;
    if (!align_up_checked(runtime_used, CONFINFER_MODEL_IMAGE_PAGE_SIZE,
                          &expected_runtime)) {
        return false;
    }
    if (0 == expected_runtime) {
        expected_runtime = CONFINFER_MODEL_IMAGE_PAGE_SIZE;
    }
    if (expected_runtime != hdr->runtime_span_size) {
        return false;
    }
    return true;
}

const ModelImageHeader *ModelImage::header() const
{
    if (_buffer.size() < sizeof(ModelImageHeader)) {
        return nullptr;
    }
    return reinterpret_cast<const ModelImageHeader *>(_buffer.data());
}

ModelImageHeader *ModelImage::header()
{
    if (_buffer.size() < sizeof(ModelImageHeader)) {
        return nullptr;
    }
    return reinterpret_cast<ModelImageHeader *>(_buffer.data());
}

const ModelImagePartitionEntry *ModelImage::partitionTable() const
{
    const ModelImageHeader *hdr = header();
    if (nullptr == hdr) {
        return nullptr;
    }
    return offset_ptr<ModelImagePartitionEntry>(_buffer.data(),
                                                _buffer.size(),
                                                hdr->partition_table_off,
                                                hdr->partition_count * sizeof(ModelImagePartitionEntry));
}

ModelImagePartitionEntry *ModelImage::partitionTable()
{
    ModelImageHeader *hdr = header();
    if (nullptr == hdr) {
        return nullptr;
    }
    return offset_ptr<ModelImagePartitionEntry>(_buffer.data(),
                                                _buffer.size(),
                                                hdr->partition_table_off,
                                                hdr->partition_count * sizeof(ModelImagePartitionEntry));
}

const ModelImagePartitionEntry *ModelImage::findPartition(confinfer_partition_id_t partition_id) const
{
    const ModelImageHeader *hdr = header();
    const ModelImagePartitionEntry *entries = partitionTable();

    if (nullptr == hdr || nullptr == entries) {
        return nullptr;
    }
    for (uint32_t i = 0; i < hdr->partition_count; ++i) {
        if (entries[i].partition_id == partition_id) {
            return &entries[i];
        }
    }
    return nullptr;
}

ModelImagePartitionEntry *ModelImage::findPartition(confinfer_partition_id_t partition_id)
{
    ModelImageHeader *hdr = header();
    ModelImagePartitionEntry *entries = partitionTable();

    if (nullptr == hdr || nullptr == entries) {
        return nullptr;
    }
    for (uint32_t i = 0; i < hdr->partition_count; ++i) {
        if (entries[i].partition_id == partition_id) {
            return &entries[i];
        }
    }
    return nullptr;
}

const ModelImageParamDesc *ModelImage::paramDescs() const
{
    const ModelImageHeader *hdr = header();
    if (nullptr == hdr) {
        return nullptr;
    }
    return offset_ptr<ModelImageParamDesc>(_buffer.data(),
                                           _buffer.size(),
                                           hdr->param_desc_off,
                                           hdr->param_desc_count * sizeof(ModelImageParamDesc));
}

ModelImageParamDesc *ModelImage::paramDescs()
{
    ModelImageHeader *hdr = header();
    if (nullptr == hdr) {
        return nullptr;
    }
    return offset_ptr<ModelImageParamDesc>(_buffer.data(),
                                           _buffer.size(),
                                           hdr->param_desc_off,
                                           hdr->param_desc_count * sizeof(ModelImageParamDesc));
}

const uint8_t *ModelImage::paramData() const
{
    const ModelImageHeader *hdr = header();
    if (nullptr == hdr) {
        return nullptr;
    }
    return offset_ptr<uint8_t>(_buffer.data(),
                               _buffer.size(),
                               hdr->param_data_off,
                               hdr->param_data_size);
}

uint8_t *ModelImage::paramData()
{
    ModelImageHeader *hdr = header();
    if (nullptr == hdr) {
        return nullptr;
    }
    return offset_ptr<uint8_t>(_buffer.data(),
                               _buffer.size(),
                               hdr->param_data_off,
                               hdr->param_data_size);
}

const uint8_t *ModelImage::partitionStatic(const ModelImagePartitionEntry& entry) const
{
    return offset_ptr<uint8_t>(_buffer.data(),
                               _buffer.size(),
                               entry.static_off,
                               entry.static_size);
}

uint8_t *ModelImage::partitionStatic(const ModelImagePartitionEntry& entry)
{
    return offset_ptr<uint8_t>(_buffer.data(),
                               _buffer.size(),
                               entry.static_off,
                               entry.static_size);
}

const uint8_t *ModelImage::partitionRuntime(const ModelImagePartitionEntry& entry) const
{
    return offset_ptr<uint8_t>(_buffer.data(),
                               _buffer.size(),
                               entry.runtime_off,
                               entry.runtime_size);
}

uint8_t *ModelImage::partitionRuntime(const ModelImagePartitionEntry& entry)
{
    return offset_ptr<uint8_t>(_buffer.data(),
                               _buffer.size(),
                               entry.runtime_off,
                               entry.runtime_size);
}

void ModelImage::reset()
{
    _buffer.clear();
}

void ModelImage::reset(std::vector<uint8_t> bytes)
{
    _buffer = std::move(bytes);
}

} // namespace image
} // namespace Kernel
