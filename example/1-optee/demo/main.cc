#include <iostream>
#include <cstring>
#include "tests/test_support.h"

int main(int argc, char **argv)
{
    using namespace confinfer_demo;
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
     * 55: 阶段 5.0 TrustSpan 共享映射和生命周期测试。
     * 66: 仅运行 controller/worker 并发销毁回收测试。
     * 77: ModelImage 两段布局和权限冻结回归。
     * 88: v1.21 compute/range/tile 契约与拒绝测试。
     * 99: Linear/Linear+ReLU 顺序 range 数值测试。
     * 111: Conv setup/compute 顺序 range 数值测试。
     * 122: TEE 驻留 range/tile 并行数值测试。
     * 133: 阶段 5.5.3 并行 Linear/Conv/setup/NHWC 数值回归。
     * 144: 阶段 5.6 8-128 MiB TrustSpan 容量与边界回归。
     * 155: 阶段 5.7 1/2/4 execution slots 数值与调度基线。
     * 166: 当前已实现算子的综合模型 reference/dynamic/parallel 回归。
     * 177: 阶段 6.0 中型模型 1/2/4 slots 数值与性能基线。
     * 001-004: 阶段 6.5 四种代表性视觉骨干端到端模型测试。
     */
    const Test tests[] = {
        { "11", "profile benchmark", run_profile_benchmark },
        { "22", "Conv2d numerical oracle", run_conv_oracle_tests }, // Indirection 为了优化 Conv2d 执行路径增加的地址访问机制
        { "33", "Conv2d geometry rejection", run_conv_geometry_rejection_test },    // prepare 阶段 tee Load 检查 Image 合法性
        { "44", "Conv2d NHWC chain reuse", run_conv_nhwc_chain_oracle },    // 两个连续 Conv2d 之间的中间 activation 以 NHWC 形式复用
        { "55", "parallel platform lifecycle", run_parallel_platform_tests },
        { "66", "parallel concurrent destroy",
          run_parallel_platform_concurrent_destroy_test },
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
        { "144", "large ModelImage capacity baseline",
          run_large_model_image_capacity_tests },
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
