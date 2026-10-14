#include <arm_neon.h>
#include <stdbool.h>
#include <stdint.h>

#include <tee_internal_api.h>

#include <backend/confinfer_ta_backend_common.h>

struct confinfer_f32_minmax_params {
    struct {
        float min;
        float max;
    } scalar;
};

void confinfer_f32_igemm_minmax_ukernel_4x8__asm_aarch64_neonfma_cortex_a75_prfm(
    size_t mr,
    size_t nc,
    size_t kc,
    size_t ks,
    const float * const *a,
    const float *w,
    float *c,
    size_t cm_stride,
    size_t cn_stride,
    size_t a_offset,
    const float *zero,
    const struct confinfer_f32_minmax_params *params);

/*
 * Fixed FVP path derived from XNNPACK reshape_igemm/xnn_compute_hmp_igemm and
 * the AArch64 f32 IGEMM 4x8 family. Static weights use G-O-K-I blocks with
 * NR=8. One MR-rounded spatial indirection table is shared by every batch and
 * group; execute applies the XNNPACK a_offset equivalent. See
 * docs/XNNPACK_PATH_PROVENANCE.md for the complete source mapping.
 */

#define CONFINFER_CONV_IGEMM_MR 4U
#define CONFINFER_CONV_IGEMM_NR 8U

static bool conv_range_is_inside(uint32_t begin, uint32_t size, uint32_t total)
{
    return size != 0U && begin <= total && size <= total - begin;
}

static bool conv_mul_u32(uint32_t left, uint32_t right, uint32_t *result)
{
    if (!result || (left != 0U && right > UINT32_MAX / left)) {
        return false;
    }
    *result = left * right;
    return true;
}

static bool conv2d_shape(const confinfer_model_image_conv_attr_t *attr,
                         const ta_value_t *input,
                         const ta_value_t *output,
                         uint32_t *batch,
                         uint32_t *in_channels,
                         uint32_t *in_height,
                         uint32_t *in_width,
                         uint32_t *out_channels,
                         uint32_t *out_height,
                         uint32_t *out_width,
                         uint32_t *kernel_height,
                         uint32_t *kernel_width,
                         uint32_t *stride_height,
                         uint32_t *stride_width,
                         uint32_t *dilation_height,
                         uint32_t *dilation_width,
                         uint32_t *groups,
                         int32_t *padding_top,
                         int32_t *padding_left)
{
    if (!attr || !input || !output || !batch || !in_channels || !in_height ||
        !in_width || !out_channels || !out_height || !out_width || !kernel_height ||
        !kernel_width || !stride_height || !stride_width || !dilation_height ||
        !dilation_width || !groups || !padding_top || !padding_left ||
        input->data.dtype != CONFINFER_DTYPE_FP32 ||
        output->data.dtype != CONFINFER_DTYPE_FP32 || input->data.shape.ndim != 4 ||
        output->data.shape.ndim != 4 || attr->spatial_dim != 2 ||
        (attr->padding_count != 2U && attr->padding_count != 4U)) {
        return false;
    }

    *batch = input->data.shape.dims[0];
    *in_channels = input->data.shape.dims[1];
    *in_height = input->data.shape.dims[2];
    *in_width = input->data.shape.dims[3];
    *out_channels = output->data.shape.dims[1];
    *out_height = output->data.shape.dims[2];
    *out_width = output->data.shape.dims[3];
    *kernel_height = attr->kernel_size[0];
    *kernel_width = attr->kernel_size[1];
    *stride_height = attr->stride[0];
    *stride_width = attr->stride[1];
    *dilation_height = attr->dilation[0];
    *dilation_width = attr->dilation[1];
    *groups = attr->groups;
    *padding_top = attr->padding[0];
    *padding_left = attr->padding_count == 2U ? attr->padding[1] : attr->padding[2];

    return *batch != 0 && *in_channels != 0 && *in_height != 0 && *in_width != 0 &&
           *out_channels != 0 && *out_height != 0 && *out_width != 0 &&
           *kernel_height != 0 && *kernel_width != 0 && *stride_height != 0 &&
           *stride_width != 0 && *dilation_height != 0 && *dilation_width != 0 &&
           *groups != 0 && *padding_top >= 0 && *padding_left >= 0 &&
           *in_channels == attr->in_channels && *out_channels == attr->out_channels &&
           *in_channels % *groups == 0 && *out_channels % *groups == 0;
}

static void store_nchw_row(float *output,
                           uint32_t out_channels,
                           uint32_t output_pixels,
                           uint32_t batch_index,
                           uint32_t channel_start,
                           uint32_t output_index,
                           uint32_t columns,
                           float32x4_t values_lo,
                           float32x4_t values_hi)
{
    uint32_t lane = 0;
    float values[CONFINFER_CONV_IGEMM_NR];

    vst1q_f32(values, values_lo);
    vst1q_f32(values + 4U, values_hi);

    for (lane = 0; lane < columns; ++lane) {
        output[((uint64_t)batch_index * out_channels + channel_start + lane) *
                   output_pixels + output_index] = values[lane];
    }
}

/*
 * The XNNPACK 4x8 ukernel normally stores NHWC rows directly. ConfInfer keeps
 * native NCHW values for the reference operators, so transpose a full 4x4
 * result block before storing each channel's four adjacent spatial elements.
 */
static inline __attribute__((always_inline)) void store_nchw_4x4(
    float *output,
    uint32_t out_channels,
    uint32_t output_pixels,
    uint32_t batch_index,
    uint32_t channel_start,
    uint32_t output_index,
    float32x4_t row0,
    float32x4_t row1,
    float32x4_t row2,
    float32x4_t row3)
{
    const float32x4x2_t rows01 = vtrnq_f32(row0, row1);
    const float32x4x2_t rows23 = vtrnq_f32(row2, row3);
    float *channel = output +
        ((uint64_t)batch_index * out_channels + channel_start) * output_pixels +
        output_index;

    vst1q_f32(channel, vcombine_f32(vget_low_f32(rows01.val[0]),
                                     vget_low_f32(rows23.val[0])));
    vst1q_f32(channel + output_pixels, vcombine_f32(vget_low_f32(rows01.val[1]),
                                                     vget_low_f32(rows23.val[1])));
    vst1q_f32(channel + 2U * output_pixels, vcombine_f32(vget_high_f32(rows01.val[0]),
                                                          vget_high_f32(rows23.val[0])));
    vst1q_f32(channel + 3U * output_pixels, vcombine_f32(vget_high_f32(rows01.val[1]),
                                                          vget_high_f32(rows23.val[1])));
}

static void store_nchw_igemm_tile(float *output,
                                   uint32_t out_channels,
                                   uint32_t output_pixels,
                                   uint32_t batch_index,
                                   uint32_t channel_start,
                                   uint32_t output_index,
                                   uint32_t rows,
                                   uint32_t columns,
                                   float32x4_t acc00,
                                   float32x4_t acc01,
                                   float32x4_t acc10,
                                   float32x4_t acc11,
                                   float32x4_t acc20,
                                   float32x4_t acc21,
                                   float32x4_t acc30,
                                   float32x4_t acc31)
{
    if (rows == CONFINFER_CONV_IGEMM_MR && columns >= 4U) {
        store_nchw_4x4(output, out_channels, output_pixels, batch_index,
                        channel_start, output_index, acc00, acc10, acc20, acc30);
        if (columns == CONFINFER_CONV_IGEMM_NR) {
            store_nchw_4x4(output, out_channels, output_pixels, batch_index,
                            channel_start + 4U, output_index,
                            acc01, acc11, acc21, acc31);
            return;
        }
        if (columns > 4U) {
            store_nchw_row(output, out_channels, output_pixels, batch_index,
                           channel_start + 4U, output_index, columns - 4U,
                           acc01, vdupq_n_f32(0.0f));
            store_nchw_row(output, out_channels, output_pixels, batch_index,
                           channel_start + 4U, output_index + 1U, columns - 4U,
                           acc11, vdupq_n_f32(0.0f));
            store_nchw_row(output, out_channels, output_pixels, batch_index,
                           channel_start + 4U, output_index + 2U, columns - 4U,
                           acc21, vdupq_n_f32(0.0f));
            store_nchw_row(output, out_channels, output_pixels, batch_index,
                           channel_start + 4U, output_index + 3U, columns - 4U,
                           acc31, vdupq_n_f32(0.0f));
        }
        return;
    }

    store_nchw_row(output, out_channels, output_pixels, batch_index, channel_start,
                   output_index, columns, acc00, acc01);
    if (rows > 1U) {
        store_nchw_row(output, out_channels, output_pixels, batch_index, channel_start,
                       output_index + 1U, columns, acc10, acc11);
    }
    if (rows > 2U) {
        store_nchw_row(output, out_channels, output_pixels, batch_index, channel_start,
                       output_index + 2U, columns, acc20, acc21);
    }
    if (rows > 3U) {
        store_nchw_row(output, out_channels, output_pixels, batch_index, channel_start,
                       output_index + 3U, columns, acc30, acc31);
    }
}

static inline __attribute__((always_inline)) void store_nhwc_row(
    float *output,
    uint32_t out_channels,
    uint32_t output_pixels,
    uint32_t batch_index,
    uint32_t channel_start,
    uint32_t output_index,
    uint32_t columns,
    float32x4_t values_lo,
    float32x4_t values_hi)
{
    float *row = output +
        ((uint64_t)batch_index * output_pixels + output_index) * out_channels + channel_start;

    if (columns == CONFINFER_CONV_IGEMM_NR) {
        vst1q_f32(row, values_lo);
        vst1q_f32(row + 4U, values_hi);
        return;
    }

    {
        float values[CONFINFER_CONV_IGEMM_NR];

        vst1q_f32(values, values_lo);
        vst1q_f32(values + 4U, values_hi);
        for (uint32_t lane = 0; lane < columns; ++lane) {
            row[lane] = values[lane];
        }
    }
}

static inline __attribute__((always_inline)) void store_nhwc_igemm_tile(
    float *output,
    uint32_t out_channels,
    uint32_t output_pixels,
    uint32_t batch_index,
    uint32_t channel_start,
    uint32_t output_index,
    uint32_t rows,
    uint32_t columns,
    float32x4_t acc00,
    float32x4_t acc01,
    float32x4_t acc10,
    float32x4_t acc11,
    float32x4_t acc20,
    float32x4_t acc21,
    float32x4_t acc30,
    float32x4_t acc31)
{
    store_nhwc_row(output, out_channels, output_pixels, batch_index, channel_start,
                   output_index, columns, acc00, acc01);
    if (rows > 1U) {
        store_nhwc_row(output, out_channels, output_pixels, batch_index, channel_start,
                       output_index + 1U, columns, acc10, acc11);
    }
    if (rows > 2U) {
        store_nhwc_row(output, out_channels, output_pixels, batch_index, channel_start,
                       output_index + 2U, columns, acc20, acc21);
    }
    if (rows > 3U) {
        store_nhwc_row(output, out_channels, output_pixels, batch_index, channel_start,
                       output_index + 3U, columns, acc30, acc31);
    }
}

TEE_Result ta_pack_conv2d_fp32_goki_neon_4x8(const float *weights,
                                              const float *bias,
                                              uint32_t groups,
                                              uint32_t out_channels_per_group,
                                              uint32_t in_channels_per_group,
                                              uint32_t kernel_size,
                                              float *packed_weights,
                                              float *scratch,
                                              uint32_t scratch_bytes)
{
    const uint64_t elements_per_output =
        (uint64_t)in_channels_per_group * kernel_size;
    const uint64_t scratch_bytes_required =
        CONFINFER_CONV_IGEMM_NR * elements_per_output * sizeof(float);
    const uint32_t tiles_per_group =
        (out_channels_per_group + CONFINFER_CONV_IGEMM_NR - 1U) /
        CONFINFER_CONV_IGEMM_NR;
    uint32_t group = 0;

    if (!weights || !packed_weights || !scratch || groups == 0 ||
        out_channels_per_group == 0 || in_channels_per_group == 0 || kernel_size == 0 ||
        scratch_bytes_required > UINT32_MAX || scratch_bytes < scratch_bytes_required) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    /* Write G-O-K-I blocks from the end so the larger packed representation can
     * safely replace the native O-I-K parameter storage in the ModelImage. */
    for (group = groups; group != 0; --group) {
        const uint32_t group_index = group - 1U;
        uint32_t tile = 0;

        for (tile = tiles_per_group; tile != 0; --tile) {
            const uint32_t tile_index = tile - 1U;
            const uint32_t channel_begin = tile_index * CONFINFER_CONV_IGEMM_NR;
            const uint32_t channel_count = out_channels_per_group - channel_begin <
                    CONFINFER_CONV_IGEMM_NR ?
                out_channels_per_group - channel_begin : CONFINFER_CONV_IGEMM_NR;
            const uint32_t global_channel =
                group_index * out_channels_per_group + channel_begin;
            const float *source = weights + (uint64_t)global_channel * elements_per_output;
            float *block = packed_weights +
                (uint64_t)(group_index * tiles_per_group + tile_index) *
                CONFINFER_CONV_IGEMM_NR * (elements_per_output + 1U);
            uint32_t kernel_index = 0;

            TEE_MemFill(scratch, 0, (size_t)scratch_bytes_required);
            TEE_MemMove(scratch, source,
                        (size_t)((uint64_t)channel_count * elements_per_output * sizeof(float)));
            for (uint32_t lane = 0; lane < CONFINFER_CONV_IGEMM_NR; ++lane) {
                block[lane] = lane < channel_count && bias ? bias[global_channel + lane] : 0.0f;
            }
            for (kernel_index = 0; kernel_index < kernel_size; ++kernel_index) {
                for (uint32_t input_channel = 0;
                     input_channel < in_channels_per_group; ++input_channel) {
                    float *packed = block + CONFINFER_CONV_IGEMM_NR +
                        ((uint64_t)kernel_index * in_channels_per_group + input_channel) *
                            CONFINFER_CONV_IGEMM_NR;

                    for (uint32_t lane = 0; lane < CONFINFER_CONV_IGEMM_NR; ++lane) {
                        packed[lane] = scratch[(uint64_t)lane * elements_per_output +
                            (uint64_t)input_channel * kernel_size + kernel_index];
                    }
                }
            }
        }
    }

    return TEE_SUCCESS;
}

TEE_Result ta_pack_dwconv2d_fp32_9p8c(const float *weights,
                                     const float *bias,
                                     uint32_t channels,
                                     float *packed_weights,
                                     float *scratch,
                                     uint32_t scratch_bytes)
{
    const uint32_t rounded_channels =
        (channels + CONFINFER_CONV_IGEMM_NR - 1U) / CONFINFER_CONV_IGEMM_NR *
        CONFINFER_CONV_IGEMM_NR;

    if (!weights || !packed_weights || !scratch || channels == 0U ||
        (uint64_t)channels * 9U * sizeof(float) > scratch_bytes)
        return TEE_ERROR_BAD_PARAMETERS;
    TEE_MemMove(scratch, weights, (size_t)channels * 9U * sizeof(float));
    TEE_MemFill(packed_weights, 0,
                (size_t)rounded_channels * 10U * sizeof(float));
    for (uint32_t block = 0; block < rounded_channels;
         block += CONFINFER_CONV_IGEMM_NR) {
        float *packed = packed_weights + (uint64_t)block * 10U;
        for (uint32_t lane = 0; lane < CONFINFER_CONV_IGEMM_NR; ++lane) {
            const uint32_t channel = block + lane;
            if (channel >= channels) continue;
            packed[lane] = bias ? bias[channel] : 0.0f;
            for (uint32_t k = 0; k < 9U; ++k)
            packed[CONFINFER_CONV_IGEMM_NR + k * CONFINFER_CONV_IGEMM_NR + lane] =
                    scratch[(uint64_t)channel * 9U + k];
        }
    }
    return TEE_SUCCESS;
}

static inline __attribute__((always_inline)) void transpose_x32_4x4_tbl128(
    const float *row0,
    const float *row1,
    const float *row2,
    const float *row3,
    float *output,
    uint32_t output_stride)
{
    static const uint8_t pos0[16] = {
        0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 49, 50, 51,
    };
    static const uint8_t pos1[16] = {
        4, 5, 6, 7, 20, 21, 22, 23, 36, 37, 38, 39, 52, 53, 54, 55,
    };
    static const uint8_t pos2[16] = {
        8, 9, 10, 11, 24, 25, 26, 27, 40, 41, 42, 43, 56, 57, 58, 59,
    };
    static const uint8_t pos3[16] = {
        12, 13, 14, 15, 28, 29, 30, 31, 44, 45, 46, 47, 60, 61, 62, 63,
    };
    uint8x16x4_t rows;

    rows.val[0] = vld1q_u8((const uint8_t *)row0);
    rows.val[1] = vld1q_u8((const uint8_t *)row1);
    rows.val[2] = vld1q_u8((const uint8_t *)row2);
    rows.val[3] = vld1q_u8((const uint8_t *)row3);
    vst1q_u8((uint8_t *)output, vqtbl4q_u8(rows, vld1q_u8(pos0)));
    vst1q_u8((uint8_t *)(output + output_stride),
             vqtbl4q_u8(rows, vld1q_u8(pos1)));
    vst1q_u8((uint8_t *)(output + 2U * output_stride),
             vqtbl4q_u8(rows, vld1q_u8(pos2)));
    vst1q_u8((uint8_t *)(output + 3U * output_stride),
             vqtbl4q_u8(rows, vld1q_u8(pos3)));
}

TEE_Result ta_transform_conv2d_fp32_nchw_to_nhwc_range(
    const float *source,
    float *destination,
    uint32_t batch,
    uint32_t channels,
    uint32_t height,
    uint32_t width,
    uint32_t element_begin,
    uint32_t element_size)
{
    uint32_t total_elements = 0;
    uint32_t element_end = 0;
    uint32_t spatial_size = 0;
    uint32_t batch_index = 0;
    uint32_t spatial_begin = 0;
    uint32_t spatial_count = 0;

    if (!source || !destination || source == destination || batch == 0 || channels == 0 ||
        height == 0 || width == 0 ||
        !conv_mul_u32(height, width, &spatial_size) ||
        !conv_mul_u32(batch, channels, &total_elements) ||
        !conv_mul_u32(total_elements, height, &total_elements) ||
        !conv_mul_u32(total_elements, width, &total_elements) ||
        !conv_range_is_inside(element_begin, element_size, total_elements) ||
        element_begin % channels != 0U || element_size % channels != 0U) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    element_end = element_begin + element_size;
    batch_index = element_begin / (spatial_size * channels);
    spatial_begin = element_begin / channels % spatial_size;
    spatial_count = element_size / channels;
    if (batch_index >= batch || spatial_count > spatial_size - spatial_begin ||
        element_end > (batch_index + 1U) * spatial_size * channels) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    /* XNNPACK x32 transposec on AArch64 uses a 4x4 NEON tile. NCHW->NHWC is
     * the transpose of a C x HW matrix for each batch; tails retain the same
     * scalar element mapping. */
    for (uint32_t pixel = spatial_begin;
         pixel < spatial_begin + spatial_count; pixel += 4U) {
        const uint32_t pixel_count =
            spatial_begin + spatial_count - pixel < 4U ?
            spatial_begin + spatial_count - pixel : 4U;
        uint32_t channel = 0;

        for (; channel + 4U <= channels; channel += 4U) {
            if (pixel_count == 4U) {
                const float *row0 = source +
                    ((uint64_t)batch_index * channels + channel) * spatial_size + pixel;
                const float *row1 = row0 + spatial_size;
                const float *row2 = row1 + spatial_size;
                const float *row3 = row2 + spatial_size;
                float *out = destination +
                    ((uint64_t)batch_index * spatial_size + pixel) * channels + channel;

                transpose_x32_4x4_tbl128(
                    row0, row1, row2, row3, out, channels);
                continue;
            }
            for (uint32_t p = 0; p < pixel_count; ++p) {
                for (uint32_t c = 0; c < 4U; ++c) {
                    destination[((uint64_t)batch_index * spatial_size + pixel + p) *
                                    channels + channel + c] =
                        source[((uint64_t)batch_index * channels + channel + c) *
                                   spatial_size + pixel + p];
                }
            }
        }
        for (; channel < channels; ++channel) {
            for (uint32_t p = 0; p < pixel_count; ++p) {
                destination[((uint64_t)batch_index * spatial_size + pixel + p) * channels +
                            channel] =
                    source[((uint64_t)batch_index * channels + channel) * spatial_size +
                           pixel + p];
            }
        }
    }
    return TEE_SUCCESS;
}

TEE_Result ta_build_conv2d_fp32_indirection_range(
    const confinfer_model_image_conv_attr_t *attr,
    const ta_value_t *input,
    const ta_value_t *output,
    const float *nhwc_input,
    const float *zero,
    const float **indirection,
    uint32_t indirection_bytes,
    uint32_t m_begin,
    uint32_t m_size)
{
    uint32_t batch = 0;
    uint32_t in_channels = 0;
    uint32_t in_height = 0;
    uint32_t in_width = 0;
    uint32_t out_channels = 0;
    uint32_t out_height = 0;
    uint32_t out_width = 0;
    uint32_t kernel_height = 0;
    uint32_t kernel_width = 0;
    uint32_t stride_height = 0;
    uint32_t stride_width = 0;
    uint32_t dilation_height = 0;
    uint32_t dilation_width = 0;
    uint32_t groups = 0;
    int32_t padding_top = 0;
    int32_t padding_left = 0;
    uint32_t output_pixels = 0;
    uint32_t kernel_elements = 0;
    uint32_t rounded_output_pixels = 0;
    uint32_t m_end = 0;
    uint64_t expected_bytes = 0;

    if (!nhwc_input || !zero || !indirection ||
        !conv2d_shape(attr, input, output, &batch, &in_channels, &in_height, &in_width,
                      &out_channels, &out_height, &out_width, &kernel_height, &kernel_width,
                      &stride_height, &stride_width, &dilation_height, &dilation_width, &groups,
                      &padding_top, &padding_left)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (!conv_mul_u32(out_height, out_width, &output_pixels) ||
        !conv_mul_u32(kernel_height, kernel_width, &kernel_elements) ||
        output_pixels > UINT32_MAX - (CONFINFER_CONV_IGEMM_MR - 1U)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    rounded_output_pixels = ((output_pixels + CONFINFER_CONV_IGEMM_MR - 1U) /
                             CONFINFER_CONV_IGEMM_MR) * CONFINFER_CONV_IGEMM_MR;
    expected_bytes = (uint64_t)rounded_output_pixels * kernel_elements *
        sizeof(*indirection);
    if (in_channels % groups != 0 || out_channels % groups != 0 ||
        expected_bytes != indirection_bytes ||
        !conv_range_is_inside(m_begin, m_size, output_pixels)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    m_end = m_begin + m_size;
    if (m_begin % CONFINFER_CONV_IGEMM_MR != 0U ||
        (m_end != output_pixels &&
         m_size % CONFINFER_CONV_IGEMM_MR != 0U)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    for (uint32_t tile_start = m_begin; tile_start < m_end;
         tile_start += CONFINFER_CONV_IGEMM_MR) {
        for (uint32_t kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
            for (uint32_t kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
                const uint32_t kernel_index = kernel_y * kernel_width + kernel_x;

                for (uint32_t row = 0; row < CONFINFER_CONV_IGEMM_MR; ++row) {
                    const uint32_t output_index =
                        tile_start + row < output_pixels ? tile_start + row :
                        output_pixels - 1U;
                    const uint32_t output_y = output_index / out_width;
                    const uint32_t output_x = output_index % out_width;
                    const int64_t input_y = (int64_t)output_y * stride_height +
                        (int64_t)kernel_y * dilation_height - padding_top;
                    const int64_t input_x = (int64_t)output_x * stride_width +
                        (int64_t)kernel_x * dilation_width - padding_left;
                    const uint64_t index =
                        (uint64_t)tile_start * kernel_elements +
                        (uint64_t)kernel_index * CONFINFER_CONV_IGEMM_MR + row;

                    if (input_y < 0 || input_x < 0 || input_y >= in_height ||
                        input_x >= in_width) {
                        indirection[index] = zero;
                    } else {
                        indirection[index] = nhwc_input +
                            ((uint64_t)(uint32_t)input_y * in_width +
                             (uint32_t)input_x) * in_channels;
                    }
                }
            }
        }
    }
    return TEE_SUCCESS;
}

TEE_Result ta_build_dwconv2d_fp32_compressed_indirection_rows(
    const confinfer_model_image_conv_attr_t *attr,
    const ta_value_t *input,
    const ta_value_t *output,
    const float *nhwc_input,
    const float *zero,
    const float **indirection,
    uint32_t indirection_bytes,
    uint32_t output_y_begin,
    uint32_t output_y_size)
{
    uint32_t batch = 0, in_channels = 0, in_height = 0, in_width = 0;
    uint32_t out_channels = 0, out_height = 0, out_width = 0;
    uint32_t kernel_height = 0, kernel_width = 0;
    uint32_t stride_height = 0, stride_width = 0;
    uint32_t dilation_height = 0, dilation_width = 0, groups = 0;
    int32_t padding_top = 0, padding_left = 0;
    uint32_t step_width = 0, output_step = 0, step_height = 0;
    uint64_t expected_bytes = 0;

    if (!nhwc_input || !zero || !indirection ||
        !conv2d_shape(attr, input, output, &batch, &in_channels, &in_height, &in_width,
                      &out_channels, &out_height, &out_width, &kernel_height, &kernel_width,
                      &stride_height, &stride_width, &dilation_height, &dilation_width,
                      &groups, &padding_top, &padding_left) ||
        kernel_height != 3U || kernel_width != 3U || groups != in_channels ||
        out_channels != in_channels ||
        !conv_range_is_inside(output_y_begin, output_y_size, out_height)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    step_width = dilation_width == 1U ?
        (stride_width < kernel_width ? stride_width : kernel_width) : kernel_width;
    if (!conv_mul_u32(out_width - 1U, step_width, &output_step) ||
        !conv_mul_u32(output_step, kernel_height, &step_height) ||
        step_height > UINT32_MAX - kernel_height * kernel_width) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    step_height += kernel_height * kernel_width;
    expected_bytes = (uint64_t)out_height * step_height * sizeof(*indirection);
    if (expected_bytes != indirection_bytes) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    /* XNNPACK xnn_indirection_init_dwconv2d layout: one independent compressed
     * pointer row per output row, with X-major kernel order in the table. */
    for (uint32_t output_y = output_y_begin;
         output_y < output_y_begin + output_y_size; ++output_y) {
        for (uint32_t kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
            const int64_t input_y = (int64_t)output_y * stride_height +
                (int64_t)kernel_y * dilation_height - padding_top;
            for (uint32_t output_x = 0; output_x < out_width; ++output_x) {
                for (uint32_t kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
                    const int64_t input_x = (int64_t)output_x * stride_width +
                        (int64_t)kernel_x * dilation_width - padding_left;
                    const uint64_t index = (uint64_t)output_y * step_height +
                        ((uint64_t)output_x * step_width + kernel_x) * kernel_height +
                        kernel_y;
                    indirection[index] = input_y < 0 || input_x < 0 ||
                        input_y >= in_height || input_x >= in_width ? zero :
                        nhwc_input + ((uint64_t)(uint32_t)input_y * in_width +
                                      (uint32_t)input_x) * in_channels;
                }
            }
        }
    }
    return TEE_SUCCESS;
}

TEE_Result ta_execute_conv2d_fp32_indirection_igemm_4x8_range(
    ta_layer_exec_ctx_t *ctx,
    const float *packed_weights,
    uint32_t packed_weight_bytes,
    const float *nhwc_input,
    const float *zero,
    const float * const *indirection,
    uint32_t indirection_bytes,
    uint32_t batch_begin,
    uint32_t batch_size,
    uint32_t group_begin,
    uint32_t group_size,
    uint32_t n_begin,
    uint32_t n_size,
    uint32_t m_begin,
    uint32_t m_size,
    bool relu_clamp)
{
    const confinfer_model_image_conv_attr_t *attr = NULL;
    ta_value_t *input = NULL;
    ta_value_t *output = NULL;
    uint32_t batch = 0;
    uint32_t in_channels = 0;
    uint32_t in_height = 0;
    uint32_t in_width = 0;
    uint32_t out_channels = 0;
    uint32_t out_height = 0;
    uint32_t out_width = 0;
    uint32_t kernel_height = 0;
    uint32_t kernel_width = 0;
    uint32_t stride_height = 0;
    uint32_t stride_width = 0;
    uint32_t dilation_height = 0;
    uint32_t dilation_width = 0;
    uint32_t groups = 0;
    int32_t padding_top = 0;
    int32_t padding_left = 0;
    uint32_t output_pixels = 0;
    uint32_t kernel_elements = 0;
    uint32_t rounded_output_pixels = 0;
    uint32_t in_channels_per_group = 0;
    uint32_t out_channels_per_group = 0;
    uint32_t tiles_per_group = 0;
    uint32_t batch_end = 0;
    uint32_t group_end = 0;
    uint32_t n_end = 0;
    uint32_t m_end = 0;
    uint64_t expected_packed_bytes = 0;
    uint64_t expected_indirection_bytes = 0;
    float *output_data = NULL;
    ta_layer_exec_ctx_t output_ctx;
    const struct confinfer_f32_minmax_params minmax = {
        .scalar = { relu_clamp ? 0.0f : -__builtin_inff(), __builtin_inff() },
    };

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    attr = (const confinfer_model_image_conv_attr_t *)ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0);
    output_ctx = *ctx;
    if (relu_clamp) {
        if (!ctx->partition || !ctx->layer ||
            ctx->layer + 1 >= ctx->partition->layers + ctx->partition->layer_count)
            return TEE_ERROR_BAD_PARAMETERS;
        output_ctx.layer = ctx->layer + 1;
    }
    output = ta_backend_output(&output_ctx, 0);
    if (!packed_weights || !nhwc_input || !zero || !indirection ||
        !input || !output || !input->data.ptr || !output->data.ptr ||
        (output->data.layout != CONFINFER_MODEL_IMAGE_LAYOUT_NATIVE &&
         output->data.layout != CONFINFER_MODEL_IMAGE_LAYOUT_NHWC) ||
        !conv2d_shape(attr, input, output, &batch, &in_channels, &in_height, &in_width,
                      &out_channels, &out_height, &out_width, &kernel_height, &kernel_width,
                      &stride_height, &stride_width, &dilation_height, &dilation_width, &groups,
                      &padding_top, &padding_left)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    if (!conv_mul_u32(out_height, out_width, &output_pixels) ||
        !conv_mul_u32(kernel_height, kernel_width, &kernel_elements) ||
        output_pixels > UINT32_MAX - (CONFINFER_CONV_IGEMM_MR - 1U)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    rounded_output_pixels = ((output_pixels + CONFINFER_CONV_IGEMM_MR - 1U) /
                             CONFINFER_CONV_IGEMM_MR) * CONFINFER_CONV_IGEMM_MR;
    in_channels_per_group = in_channels / groups;
    out_channels_per_group = out_channels / groups;
    tiles_per_group = (out_channels_per_group + CONFINFER_CONV_IGEMM_NR - 1U) /
        CONFINFER_CONV_IGEMM_NR;
    expected_packed_bytes = (uint64_t)groups * tiles_per_group *
        CONFINFER_CONV_IGEMM_NR *
        (1U + (uint64_t)kernel_elements * in_channels_per_group) * sizeof(float);
    expected_indirection_bytes = (uint64_t)rounded_output_pixels *
        kernel_elements * sizeof(*indirection);
    if (expected_packed_bytes != packed_weight_bytes ||
        expected_indirection_bytes != indirection_bytes ||
        input->data.shape.elem_count !=
            (uint64_t)batch * in_channels * in_height * in_width ||
        output->data.shape.elem_count !=
            (uint64_t)batch * out_channels * output_pixels ||
        !conv_range_is_inside(batch_begin, batch_size, batch) ||
        !conv_range_is_inside(group_begin, group_size, groups) ||
        !conv_range_is_inside(n_begin, n_size, out_channels_per_group) ||
        !conv_range_is_inside(m_begin, m_size, output_pixels)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    batch_end = batch_begin + batch_size;
    group_end = group_begin + group_size;
    n_end = n_begin + n_size;
    m_end = m_begin + m_size;
    if (n_begin % CONFINFER_CONV_IGEMM_NR != 0U ||
        (n_end != out_channels_per_group &&
         n_size % CONFINFER_CONV_IGEMM_NR != 0U) ||
        m_begin % CONFINFER_CONV_IGEMM_MR != 0U ||
        (m_end != output_pixels &&
         m_size % CONFINFER_CONV_IGEMM_MR != 0U)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    output_data = (float *)output->data.ptr;
    for (uint32_t n = batch_begin; n < batch_end; ++n) {
        for (uint32_t group = group_begin; group < group_end; ++group) {
            const float * const *table = indirection;
            const uint64_t input_offset =
                (uint64_t)n * in_height * in_width * in_channels +
                (uint64_t)group * in_channels_per_group;

            for (uint32_t output_tile = m_begin; output_tile < m_end;
                 output_tile += CONFINFER_CONV_IGEMM_MR) {
                const uint32_t rows = m_end - output_tile < CONFINFER_CONV_IGEMM_MR ?
                    m_end - output_tile : CONFINFER_CONV_IGEMM_MR;

                for (uint32_t output_channel = n_begin; output_channel < n_end;
                     output_channel += CONFINFER_CONV_IGEMM_NR) {
                    const uint32_t columns = n_end - output_channel <
                            CONFINFER_CONV_IGEMM_NR ?
                        n_end - output_channel : CONFINFER_CONV_IGEMM_NR;
                    const float *weights = packed_weights +
                        (uint64_t)(group * tiles_per_group +
                                   output_channel / CONFINFER_CONV_IGEMM_NR) *
                        CONFINFER_CONV_IGEMM_NR *
                        (1U + (uint64_t)kernel_elements * in_channels_per_group);

                    /* Cortex-A72 uses XNNPACK's Cortex-A75-tuned 4x8 FMA
                     * pipeline. Its packed-weight and indirection contracts
                     * are the contracts above, and NHWC makes every output
                     * row contiguous, so no adapter or output transpose is
                     * required. Native NCHW uses the same assembly kernel
                     * through the trusted tile adapter below. */
                    if (output->data.layout == CONFINFER_MODEL_IMAGE_LAYOUT_NHWC) {
                        const uint32_t channel_start =
                            group * out_channels_per_group + output_channel;
                        float *output_tile_data = output_data +
                            ((uint64_t)n * output_pixels + output_tile) * out_channels +
                            channel_start;

                        confinfer_f32_igemm_minmax_ukernel_4x8__asm_aarch64_neonfma_cortex_a75_prfm(
                            rows, columns,
                            (size_t)in_channels_per_group * sizeof(float),
                            (size_t)kernel_elements * CONFINFER_CONV_IGEMM_MR *
                                sizeof(*table),
                            table + (uint64_t)output_tile * kernel_elements,
                            weights, output_tile_data,
                            (size_t)out_channels * sizeof(float),
                            CONFINFER_CONV_IGEMM_NR * sizeof(float),
                            (size_t)input_offset * sizeof(float), zero, &minmax);
                        continue;
                    }

                    /* XNNPACK's IGEMM output ABI is row-major NHWC.  For a
                     * native NCHW boundary, compute the same 4x8 tile into a
                     * trusted stack block, then transpose/scatter that block.
                     * This retains the upstream assembly pipeline and prefetch
                     * schedule without exposing an activation transform. */
                    float scratch[CONFINFER_CONV_IGEMM_MR *
                                  CONFINFER_CONV_IGEMM_NR]
                        __attribute__((aligned(16)));
                    const uint32_t channel_start =
                        group * out_channels_per_group + output_channel;

                    confinfer_f32_igemm_minmax_ukernel_4x8__asm_aarch64_neonfma_cortex_a75_prfm(
                        rows, columns,
                        (size_t)in_channels_per_group * sizeof(float),
                        (size_t)kernel_elements * CONFINFER_CONV_IGEMM_MR *
                            sizeof(*table),
                        table + (uint64_t)output_tile * kernel_elements,
                        weights, scratch,
                        CONFINFER_CONV_IGEMM_NR * sizeof(float),
                        CONFINFER_CONV_IGEMM_NR * sizeof(float),
                        (size_t)input_offset * sizeof(float), zero, &minmax);

                    store_nchw_igemm_tile(
                        output_data, out_channels, output_pixels, n,
                        channel_start, output_tile, rows, columns,
                        vld1q_f32(scratch), vld1q_f32(scratch + 4U),
                        vld1q_f32(scratch + 8U), vld1q_f32(scratch + 12U),
                        vld1q_f32(scratch + 16U), vld1q_f32(scratch + 20U),
                        vld1q_f32(scratch + 24U), vld1q_f32(scratch + 28U));
                }
            }
        }
    }

    return TEE_SUCCESS;
}

/* XNNPACK f32-dwconv 9p8c arithmetic, HWG packing, and compressed row
 * indirection. Adjacent output columns advance by step_width * 3 pointers. */
TEE_Result ta_execute_dwconv2d_fp32_9p8c_range(
    ta_layer_exec_ctx_t *ctx, const float *packed_weights,
    uint32_t packed_weight_bytes, const float *zero,
    const float * const *indirection, uint32_t indirection_bytes,
    uint32_t batch_begin, uint32_t batch_size, uint32_t channel_begin,
    uint32_t channel_size, uint32_t output_y_begin, uint32_t output_y_size,
    bool relu_clamp)
{
    const confinfer_model_image_conv_attr_t *attr = NULL;
    ta_value_t *input = NULL;
    ta_value_t *output = NULL;
    uint32_t output_pixels = 0;
    uint32_t rounded_channels = 0;
    uint32_t step_width = 0;
    uint32_t output_step = 0;
    uint32_t step_height = 0;
    float *output_data = NULL;
    ta_layer_exec_ctx_t output_ctx;

    if (TEE_SUCCESS != ta_backend_require_layer_io(ctx, 1, 1))
        return TEE_ERROR_BAD_PARAMETERS;
    attr = (const confinfer_model_image_conv_attr_t *)ta_backend_attr(ctx, sizeof(*attr));
    input = ta_backend_input(ctx, 0);
    output_ctx = *ctx;
    if (relu_clamp) {
        if (!ctx->partition || !ctx->layer ||
            ctx->layer + 1 >= ctx->partition->layers + ctx->partition->layer_count)
            return TEE_ERROR_BAD_PARAMETERS;
        output_ctx.layer = ctx->layer + 1;
    }
    output = ta_backend_output(&output_ctx, 0);
    if (!attr || !input || !output || !packed_weights || !zero || !indirection ||
        !output->data.ptr || attr->kernel_size[0] != 3U || attr->kernel_size[1] != 3U ||
        attr->groups != attr->in_channels || attr->out_channels != attr->in_channels ||
        input->data.shape.dims[1] != attr->in_channels ||
        output->data.shape.dims[1] != attr->out_channels ||
        !conv_mul_u32(output->data.shape.dims[2], output->data.shape.dims[3],
                      &output_pixels)) return TEE_ERROR_BAD_PARAMETERS;
    rounded_channels = (attr->out_channels + 7U) / 8U * 8U;
    step_width = attr->dilation[1] == 1U ?
        (attr->stride[1] < 3U ? attr->stride[1] : 3U) : 3U;
    if (!conv_mul_u32(output->data.shape.dims[3] - 1U, step_width,
                      &output_step) ||
        !conv_mul_u32(output_step, 3U, &step_height) ||
        step_height > UINT32_MAX - 9U)
        return TEE_ERROR_BAD_PARAMETERS;
    step_height += 9U;
    if ((uint64_t)rounded_channels * 10U * sizeof(float) != packed_weight_bytes ||
        (uint64_t)output->data.shape.dims[2] * step_height * sizeof(void *) !=
            indirection_bytes ||
        !conv_range_is_inside(batch_begin, batch_size, input->data.shape.dims[0]) ||
        !conv_range_is_inside(channel_begin, channel_size, attr->out_channels) ||
        !conv_range_is_inside(output_y_begin, output_y_size,
                              output->data.shape.dims[2]) ||
        channel_begin % 8U != 0U ||
        (channel_begin + channel_size != attr->out_channels && channel_size % 8U != 0U))
        return TEE_ERROR_BAD_PARAMETERS;

    output_data = (float *)output->data.ptr;
    for (uint32_t batch = batch_begin; batch < batch_begin + batch_size; ++batch) {
        const uint64_t input_batch_offset =
            (uint64_t)batch * input->data.shape.dims[2] * input->data.shape.dims[3] *
            attr->in_channels;
        for (uint32_t output_y = output_y_begin;
             output_y < output_y_begin + output_y_size; ++output_y) {
            const uint64_t indirection_row = (uint64_t)output_y * step_height;
            for (uint32_t channel = channel_begin;
                 channel < channel_begin + channel_size; channel += 8U) {
                const uint32_t lanes = attr->out_channels - channel < 8U ?
                    attr->out_channels - channel : 8U;
                const float *weights = packed_weights + (uint64_t)channel * 10U;
                for (uint32_t output_x = 0;
                     output_x < output->data.shape.dims[3]; ++output_x) {
                    const uint32_t pixel = output_y * output->data.shape.dims[3] + output_x;
                    const uint64_t pixel_base = indirection_row +
                        (uint64_t)output_x * step_width * 3U;
                    float32x4_t lo = vld1q_f32(weights);
                    float32x4_t hi = vld1q_f32(weights + 4U);

                    for (uint32_t k = 0; k < 9U; ++k) {
                        const uint32_t kernel_y = k / 3U;
                        const uint32_t kernel_x = k % 3U;
                        const float *base =
                            indirection[pixel_base + kernel_x * 3U + kernel_y];
                        const float *values = base == zero ? NULL :
                            base + input_batch_offset + channel;
                        const float32x4_t input_lo = values ? vld1q_f32(values) :
                            vdupq_n_f32(0.0f);
                        const float32x4_t input_hi = values && lanes > 4U ?
                            vld1q_f32(values + 4U) : vdupq_n_f32(0.0f);
                        lo = vfmaq_f32(lo, input_lo,
                                      vld1q_f32(weights + 8U + k * 8U));
                        hi = vfmaq_f32(hi, input_hi,
                                      vld1q_f32(weights + 12U + k * 8U));
                    }
                    if (relu_clamp) {
                        const float32x4_t zero_vector = vdupq_n_f32(0.0f);
                        lo = vmaxq_f32(lo, zero_vector);
                        hi = vmaxq_f32(hi, zero_vector);
                    }
                    if (output->data.layout == CONFINFER_MODEL_IMAGE_LAYOUT_NHWC) {
                        store_nhwc_row(output_data, attr->out_channels, output_pixels,
                                       batch, channel, pixel, lanes, lo, hi);
                    } else {
                        store_nchw_row(output_data, attr->out_channels, output_pixels,
                                       batch, channel, pixel, lanes, lo, hi);
                    }
                }
            }
        }
    }
    return TEE_SUCCESS;
}

#undef CONFINFER_CONV_IGEMM_NR
#undef CONFINFER_CONV_IGEMM_MR
