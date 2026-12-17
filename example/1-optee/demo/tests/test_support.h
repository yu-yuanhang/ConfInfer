#ifndef CONFINFER_DEMO_TEST_SUPPORT_H
#define CONFINFER_DEMO_TEST_SUPPORT_H

#include <core/Network.h>
#include <image/ModelImage.h>
#include <vector>

namespace confinfer_demo {
void validate_plan(const Kernel::core::Network& network,
                   Kernel::UINT expected_compute_parts = 2);
void validate_all_tee_plan(const Kernel::core::Network& network);
void print_partition_summary(const Kernel::core::Network& network);
std::vector<float> run_conv_oracle_profile(
    Kernel::core::Graph& graph, Kernel::core::Value_t& runtime_input,
    Kernel::image::ModelImagePlanProfile profile,
    const char *case_name, const char *profile_name);
void run_conv_oracle_tests();
void run_gelu_oracle();
void run_tanh_oracle();
void run_shared_linear_oracle();
void run_parameter_binding_oracle();
void run_parameter_views_oracle();
void run_embedding_oracle();
void run_lstm_oracle();
void run_large_io_oracle();
void run_model_006_awd_lstm();
void run_model_007_gcn();
void run_csr_oracle();
void run_rotary_oracle();
void run_pythia_attention_oracle();
void run_causal_mask_oracle();
void run_sequence_oracle();
void run_model_008_pythia();
void run_reshape_oracle();
void run_slice_oracle();
void run_mul_scalar_oracle();
void run_parameter_residency_oracle();
void run_concat_param_oracle();
void run_attention_oracle();
void run_matmul_oracle();
void run_softmax_oracle();
void run_layernorm_oracle();
void run_groupnorm_oracle();
void run_transpose_oracle();
void run_conv_geometry_rejection_test();
void run_conv_nhwc_chain_oracle();
void run_profile_benchmark();
void run_model_image_layout_test();
void run_compute_range_contract_test();
void run_linear_range_oracle();
void run_conv_range_oracle();
void run_parallel_invocation_oracle();
void run_parallel_linear_numeric_oracles();
void run_parallel_conv_numeric_oracles();
void run_parallel_nhwc_chain_numeric_oracle();
void run_parallel_numeric_regression();
void run_parallel_slot_scaling_regression();
void run_comprehensive_model_regression();
void run_medium_model_performance_baseline();
void run_model_001_vgg_tiny();
void run_model_002_mobilenet_v1_s();
void run_model_003_resnet18_s();
void run_model_004_densenet121_s();
void run_model_005_deit_tiny();
}
#endif
