#ifndef CONFINFER_TA_BACKEND_OPS_H
#define CONFINFER_TA_BACKEND_OPS_H

#include <confinfer_ta_backend.h>

/*
 * reference operator 始终保留为每个 layer 的可信回退实现.
 * 优化实现按 XNNPACK dispatcher/ukernel 的范围语义注册，reference 始终可回退。
 */
TEE_Result ta_execute_conv2d_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_batchnorm2d_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_layernorm_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_groupnorm_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_graph_input(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_graph_output(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_relu_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_relu_fp32_neon_range(ta_layer_exec_ctx_t *ctx,
                                           uint32_t element_begin,
                                           uint32_t element_count);
TEE_Result ta_execute_sigmoid_fp32_neonfma_u16_range(
    ta_layer_exec_ctx_t *ctx, uint32_t element_begin, uint32_t element_count);
TEE_Result ta_execute_softmax_fp32_neonfma_range(
    ta_layer_exec_ctx_t *ctx, uint32_t row_begin, uint32_t row_count);
TEE_Result ta_execute_batchnorm2d_fp32_neon_range(ta_layer_exec_ctx_t *ctx,
                                                   uint32_t element_begin,
                                                   uint32_t element_count);
TEE_Result ta_execute_batchnorm2d_fp32_nhwc_neon_2x8_range(
    ta_layer_exec_ctx_t *ctx, uint32_t row_begin, uint32_t row_count);
TEE_Result ta_pack_batchnorm2d_fp32_c8(
    const float *weight, const float *bias, const float *mean,
    const float *variance, float eps, uint32_t channels, float *packed,
    uint32_t packed_bytes, float *temporary, uint32_t temporary_bytes);
TEE_Result ta_execute_layernorm_fp32_neon_u16_range(
    ta_layer_exec_ctx_t *ctx, uint32_t row_begin, uint32_t row_count);
TEE_Result ta_execute_groupnorm_fp32_neon_u16_range(
    ta_layer_exec_ctx_t *ctx, uint32_t row_begin, uint32_t row_count);
TEE_Result ta_execute_sigmoid_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_slice_reference(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_slice_range(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count);
TEE_Result ta_execute_transpose_reference(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_transpose_range(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count);
TEE_Result ta_execute_gelu_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_gelu_fp32_neonfma_u8_range(
    ta_layer_exec_ctx_t *ctx, uint32_t element_begin, uint32_t element_count);
TEE_Result ta_execute_tanh_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_tanh_fp32_neonfma_u16_range(
    ta_layer_exec_ctx_t *ctx, uint32_t element_begin, uint32_t element_count);
TEE_Result ta_execute_dropout_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_softmax_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_add_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_mulc_fp32_neon_u8_range(ta_layer_exec_ctx_t *ctx,
                                            uint32_t begin, uint32_t count);
TEE_Result ta_execute_mul_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_add_fp32_neon_u8_range(ta_layer_exec_ctx_t *ctx,
                                              uint32_t element_begin,
                                              uint32_t element_count);
TEE_Result ta_execute_mul_fp32_neon_u8_range(ta_layer_exec_ctx_t *ctx,
                                              uint32_t element_begin,
                                              uint32_t element_count);
TEE_Result ta_execute_bias_add_fp32_neon_u8_range(ta_layer_exec_ctx_t *ctx,
                                                   uint32_t element_begin,
                                                   uint32_t element_count);
TEE_Result ta_execute_bias_add_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_sequence(ta_layer_exec_ctx_t*,uint32_t,uint32_t,bool,bool);
TEE_Result ta_validate_sequence_partition(ta_model_t*,ta_partition_t*);
TEE_Result ta_execute_causal_mask(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count, bool optimized);
TEE_Result ta_execute_rotary(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count, bool optimized);
TEE_Result ta_execute_embedding_rows(ta_layer_exec_ctx_t *ctx,uint32_t begin,uint32_t count);
TEE_Result ta_execute_concat_param_range(ta_layer_exec_ctx_t *ctx, uint32_t begin, uint32_t count);
TEE_Result ta_execute_concat_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_concat_append_x32(ta_layer_exec_ctx_t *ctx,
                                        uint32_t begin, uint32_t count, bool split);
TEE_Result ta_execute_concat_x32_copy_nc_range(ta_layer_exec_ctx_t *ctx,
                                                uint32_t begin, uint32_t count,
                                                bool contiguous);
TEE_Result ta_execute_flatten_default(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_matmul_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_pack_matmul_rhs_fp32_x8(const float *rhs, bool goi, uint32_t batch, uint32_t valid_rows,
                                         uint32_t k, uint32_t n,
                                         float *packed, uint32_t packed_bytes,
                                         uint32_t block_begin,
                                         uint32_t block_count);
TEE_Result ta_execute_matmul_fp32_packed_neon_4x8_range(
    ta_layer_exec_ctx_t *ctx, const float *packed_rhs,
    uint32_t packed_rhs_bytes, bool goi, bool cache, uint32_t batch_begin, uint32_t batch_size,
    uint32_t n_begin, uint32_t n_size, uint32_t m_begin, uint32_t m_size);
TEE_Result ta_execute_linear_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_pack_linear_fp32_packed_neon_4x8(const float *weights,
                                                const float *bias,
                                                uint32_t in_features,
                                                uint32_t out_features,
                                                float *packed_weights,
                                                float *scratch,
                                                uint32_t scratch_bytes);
TEE_Result ta_execute_linear_fp32_packed_neon_4x8_range(
    ta_layer_exec_ctx_t *ctx,
    const float *packed_weight,
    uint32_t packed_weight_bytes,
    uint32_t n_begin,
    uint32_t n_size,
    uint32_t m_begin,
    uint32_t m_size);
TEE_Result ta_execute_linear_relu_fp32_packed_neon_4x8_range(
    ta_layer_exec_ctx_t *ctx,
    const float *packed_weight,
    uint32_t packed_weight_bytes,
    uint32_t n_begin,
    uint32_t n_size,
    uint32_t m_begin,
    uint32_t m_size);
TEE_Result ta_pack_conv2d_fp32_goki_neon_4x8(const float *weights,
                                              const float *bias,
                                              uint32_t groups,
                                              uint32_t out_channels_per_group,
                                              uint32_t in_channels_per_group,
                                              uint32_t kernel_size,
                                              float *packed_weights,
                                              float *scratch,
                                              uint32_t scratch_bytes);
TEE_Result ta_pack_dwconv2d_fp32_9p8c(const float *weights, const float *bias,
                                     uint32_t channels, float *packed_weights,
                                     float *scratch, uint32_t scratch_bytes);
TEE_Result ta_transform_conv2d_fp32_nchw_to_nhwc_range(
    const float *source,
    float *destination,
    uint32_t batch,
    uint32_t channels,
    uint32_t height,
    uint32_t width,
    uint32_t block,
    uint32_t side);
TEE_Result ta_build_conv2d_fp32_indirection_range(
    const confinfer_model_image_conv_attr_t *attr,
    const ta_value_t *input,
    const ta_value_t *output,
    const float *nhwc_input,
    const float *zero,
    const float **indirection,
    uint32_t indirection_bytes,
    uint32_t m_begin,
    uint32_t m_size);
TEE_Result ta_build_dwconv2d_fp32_compressed_indirection_rows(
    const confinfer_model_image_conv_attr_t *attr,
    const ta_value_t *input,
    const ta_value_t *output,
    const float *nhwc_input,
    const float *zero,
    const float **indirection,
    uint32_t indirection_bytes,
    uint32_t output_y_begin,
    uint32_t output_y_size);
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
    bool relu_clamp);
TEE_Result ta_execute_dwconv2d_fp32_9p8c_range(
    ta_layer_exec_ctx_t *ctx, const float *packed_weights,
    uint32_t packed_weight_bytes, const float *zero,
    const float * const *indirection, uint32_t indirection_bytes,
    uint32_t batch_begin, uint32_t batch_size, uint32_t channel_begin,
    uint32_t channel_size, uint32_t output_y_begin, uint32_t output_y_size,
    bool relu_clamp);
TEE_Result ta_execute_maxpool2d_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_avgpool2d_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_adaptive_pool_reduce(ta_layer_exec_ctx_t *ctx,
                                           uint32_t begin, uint32_t count);
TEE_Result ta_execute_maxpool2d_fp32_range(ta_layer_exec_ctx_t *ctx,
                                           uint32_t output_begin,
                                           uint32_t output_count);
TEE_Result ta_execute_avgpool2d_fp32_range(ta_layer_exec_ctx_t *ctx,
                                           uint32_t output_begin,
                                           uint32_t output_count);
TEE_Result ta_build_pool2d_fp32_indirection_range(
    const confinfer_model_image_pool_attr_t *attr, const ta_value_t *input,
    const ta_value_t *output, const float *nhwc_input, const float **indirection,
    uint32_t indirection_bytes, uint32_t output_begin, uint32_t output_count);
TEE_Result ta_execute_maxpool2d_fp32_nhwc_9p4c_range(
    ta_layer_exec_ctx_t *ctx, const float * const *indirection,
    uint32_t indirection_bytes, uint32_t item_begin, uint32_t item_count);
TEE_Result ta_execute_avgpool2d_fp32_nhwc_9p4c_range(
    ta_layer_exec_ctx_t *ctx, const float * const *indirection,
    uint32_t indirection_bytes, uint32_t item_begin, uint32_t item_count);
TEE_Result ta_execute_adaptive_avgpool2d_fp32(ta_layer_exec_ctx_t *ctx);
TEE_Result ta_execute_adaptive_maxpool2d_fp32(ta_layer_exec_ctx_t *ctx);

#endif
