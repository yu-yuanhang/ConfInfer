#ifdef CONFINFER_HIKEY960
#include <bridges/ParallelWorkerPool.h>
#include <cstdlib>
#endif
#include <iostream>
#include <cstring>
#include "tests/test_support.h"

namespace confinfer_demo { void run_trustspan_gate_validation(); }

int main(int argc, char **argv)
{
    using namespace confinfer_demo;
#ifdef CONFINFER_HIKEY960
    // 仅本次进程生效，预热和正式计时都沿用同一组大核。
    const char *pin = std::getenv("CONFINFER_PIN_BIG");
    if (pin && std::strcmp(pin, "1") == 0 &&
        !Kernel::bridges::ParallelWorkerPool::pinController(4))
        return 1;
#endif
    struct Test {
        const char *number;
        const char *description;
        void (*run)();
    };
    /*
     * 现场测试只输入数字，避免在串口环境中手工输入长参数。
     * 11: 已完成的基础网络、Linear、融合路径性能及数值一致性测试。
     * 22: Conv2d reference 与 dynamic data 数值 oracle 测试。
     * 33: 校验 TEE 是否拒绝被篡改的 Conv2d 几何信息。
     * 44: 校验连续 Conv2d 是否复用可信 NHWC 中间数据。
     * 77: ModelImage 两段布局和权限冻结回归。
     * 88: v1.21 compute/range/tile 契约与拒绝测试。
     * 99: Linear/Linear+ReLU 顺序 range 数值测试。
     * 111: Conv setup/compute 顺序 range 数值测试。
     * 122: TEE 驻留 range/tile 并行数值测试。
     * 133: 阶段 5.5.3 并行 Linear/Conv/setup/NHWC 数值回归。
     * 155: 阶段 5.7 1/2/4 execution slots 数值与调度基线。
     * 166: 当前已实现算子的综合模型 reference/dynamic/parallel 回归。
     * 177: 阶段 6.0 中型模型 1/2/4 slots 数值与性能基线。
     * 001-004: 阶段 6.5 四种代表性视觉骨干端到端模型测试。
     */
    const Test tests[] = {
        { "224", "GroupNorm centered variance double oracle", run_groupnorm_oracle },
        { "005", "DeiT-Tiny full 12-block transformer", run_model_005_deit_tiny },
        { "007", "Kipf-Welling GCN on Cora", run_model_007_gcn },
        { "221", "Pythia standard attention and parallel residual block", run_pythia_attention_oracle },
        { "008", "Pythia-70M full prefill and resident decode", run_model_008_pythia },
        { "223", "Resident sequence cache, reset and token feedback", run_sequence_oracle },
        { "222", "Dynamic causal mask and Softmax oracle", run_causal_mask_oracle },
        { "220", "Partial rotary embedding oracle", run_rotary_oracle },
        { "219", "CSR aggregation oracle", run_csr_oracle },
        { "006", "AWD-LSTM full three-layer recurrent model", run_model_006_awd_lstm },
        { "217", "LSTM gates and recurrent state double oracle", run_lstm_oracle },
        { "218", "Large direct and chunked IO boundaries", run_large_io_oracle },
        { "215", "Native and packed parameter views", run_parameter_views_oracle },
        { "216", "Embedding and tied decoder oracle", run_embedding_oracle },
        { "214", "Parameter binding ownership and resident double oracle", run_parameter_binding_oracle },
        { "213", "Shared Linear packing and resident double oracle", run_shared_linear_oracle },
        { "212", "Tanh double oracle, range tails and five profiles", run_tanh_oracle },
        { "211", "LayerNorm centered variance oracle", run_layernorm_oracle },
        { "210", "Softmax unrolling and normalization oracle", run_softmax_oracle },
        { "209", "MatMul assembly tails and dynamic RHS oracle", run_matmul_oracle },
        { "208", "Attention composition and dynamic RHS oracle", run_attention_oracle },
        { "206", "Resident shared position parameter and five profiles", run_parameter_residency_oracle },
        { "207", "Resident parameter concat and position composition", run_concat_param_oracle },
        { "202", "Reshape alias chain and five profiles", run_reshape_oracle },
        { "205", "Mul scalar broadcast and five profiles", run_mul_scalar_oracle },
        { "204", "Slice QKV, class tokens and five profiles", run_slice_oracle },
        { "203", "Transpose layouts, tails and five profiles", run_transpose_oracle },
        { "201", "GELU erf oracle, range tails and five profiles", run_gelu_oracle },
        { "190", "TrustSpan gate handover (independent test TA)", run_trustspan_gate_validation },
        { "11", "profile benchmark", run_profile_benchmark },
        { "22", "Conv2d numerical oracle", run_conv_oracle_tests }, // Indirection 为了优化 Conv2d 执行路径增加的地址访问机制
        { "33", "Conv2d geometry rejection", run_conv_geometry_rejection_test },    // prepare 阶段 tee Load 检查 Image 合法性
        { "44", "Conv2d NHWC chain reuse", run_conv_nhwc_chain_oracle },    // 两个连续 Conv2d 之间的中间 activation 以 NHWC 形式复用
        { "77", "ModelImage two-span layout",
          run_model_image_layout_test },
        { "88", "ModelImage v1.21 compute range contract",
          run_compute_range_contract_test },
        { "99", "Linear sequential range oracle",
          run_linear_range_oracle },
        { "111", "Conv2d sequential setup/compute range oracle",
          run_conv_range_oracle },
        { "122", "TEE-resident range/tile parallel oracle",
          run_parallel_invocation_oracle },
        { "133", "parallel numerical regression",
          run_parallel_numeric_regression },
        { "155", "configurable execution slots baseline",
          run_parallel_slot_scaling_regression },
        { "166", "mixed supported-operator model regression",
          run_comprehensive_model_regression },
        { "177", "medium model performance baseline",
          run_medium_model_performance_baseline },
        { "001", "VGG-Tiny sequential backbone", run_model_001_vgg_tiny },
        { "002", "MobileNetV1-S depthwise backbone",
          run_model_002_mobilenet_v1_s },
        { "003", "ResNet18-S residual backbone", run_model_003_resnet18_s },
        { "004", "DenseNet121-S dense backbone",
          run_model_004_densenet121_s },
    };

    if (argc == 2) {
        for (const Test& test : tests) {
            if (std::strcmp(argv[1], test.number) == 0) {
                try {
                    test.run();
                    return 0;
                } catch (const std::exception& error) {
                    std::cerr << "[test] FAILED: " << error.what() << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "usage: confinfer_demo <number>\n";
    for (const Test& test : tests)
        std::cout << "  " << test.number << " : " << test.description << '\n';
    return argc == 1 || (argc == 2 && std::strcmp(argv[1], "--help") == 0)
        ? 0 : 2;
}
