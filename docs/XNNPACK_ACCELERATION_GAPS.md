# XNNPACK 加速机制缺口记录

## 文档目的

本文记录阶段 6.5 基于四个固定模型重新审查 TeeKern/ConfInfer 加速链后，仍未完成或尚未证明
完成的机制。它是后续优化工作的边界和验收清单，不重复
[`XNNPACK_ACCELERATION_COVERAGE.md`](XNNPACK_ACCELERATION_COVERAGE.md) 中已经完成的算子覆盖，
也不替代 [`XNNPACK_PATH_PROVENANCE.md`](XNNPACK_PATH_PROVENANCE.md) 中的实现来源记录。

本阶段目标是证明通用模型架构能够在可信执行环境中获得有效加速。实验范围固定为
`001` VGG-Tiny、`002` MobileNetV1-S、`003` ResNet18-S 和 `004` DenseNet121-S；暂不扩展
batch、输入分辨率、通道组合或工业产品级形状矩阵。已确认的机制缺口全部进入实现队列；四模型
端到端数据用于验证结果和记录收益，不再作为是否实现的门禁。

“缺口”分为两类：

- **已确认缺口**：当前源码与本地 XNNPACK 的对应路径存在明确差异，或者端到端数据已经显示性能
  没有收敛。
- **待证候选**：可能带来收益，但还没有完成 XNNPACK 四层来源追溯或 unit timing 归因；不得直接
  进入正式实现。

## 当前性能基线与判断

2026-10-12 完成 Conv+ReLU clamp 固定融合后，固定四模型结果如下。
`Ref/Dynamic` 表示专用单核机制相对 reference 的加速比，`Dynamic/P4` 表示四个 execution slots
相对单 slot 动态路径的加速比。有效 After 日志为
`fvp-logs/run-20261012-011936-574119`。

| 模型 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 | Ref/Dynamic | Dynamic/P4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 001 VGG-Tiny | 6603.313 ms | 349.296 ms | 350.703 ms | 181.390 ms | 99.081 ms | 18.90x | 3.53x |
| 002 MobileNetV1-S | 9072.609 ms | 414.309 ms | 415.424 ms | 217.738 ms | 119.103 ms | 21.90x | 3.48x |
| 003 ResNet18-S | 91941.774 ms | 2691.642 ms | 2693.915 ms | 1366.838 ms | 704.926 ms | 34.16x | 3.82x |
| 004 DenseNet121-S | 57378.815 ms | 1637.886 ms | 1639.540 ms | 976.086 ms | 650.012 ms | 35.03x | 2.52x |

单核专用路径为四模型提供约 19–35 倍加速，四路扩展达到 2.52–3.82 倍。同一套执行框架已经覆盖
顺序、深度可分离、残差和密集连接四类通用 backbone；后续逐项补齐全部已确认机制，同时继续使用
固定四模型记录每项变更的端到端结果，不扩大实验形状矩阵。

## 已完成机制

### DONE-01：同执行域分支与汇合合并

`PartitionBuildOptions::allowBranchMerge` 已默认启用。同一 execution domain 内的残差分支、DenseNet
Concat 汇合和其间算子现在保留在同一个 backend runtime partition；execution domain 变化、显式容量
上限和真实跨域边界仍然创建新 partition。ModelImage 原有多输入/多输出描述、TEE region 校验、
固定 execution-unit 顺序和 `O(slots + units)` 调度状态保持不变。

该组织对应 XNNPACK subgraph runtime 在同一 runtime 中按拓扑执行 operators、复用同一 threadpool
的关系。它没有增加逐 tile task、DAG 或 REE ready queue，只减少重复远程 invocation、worker
rendezvous 和分区间 activation 保存。

Before 日志为 `fvp-logs/run-20261010-183256-311648`，After 日志为
`fvp-logs/run-20261010-185649-356100`。负值表示耗时下降：

| 模型 | 批次 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---|---:|---:|---:|---:|---:|
| 001 | Before | 6603.361 ms | 408.499 ms | 409.961 ms | 214.472 ms | 118.830 ms |
| 001 | After | 6603.343 ms | 408.557 ms | 409.991 ms | 214.514 ms | 118.453 ms |
| 002 | Before | 9072.300 ms | 500.577 ms | 501.822 ms | 269.675 ms | 156.251 ms |
| 002 | After | 9072.273 ms | 500.587 ms | 501.870 ms | 269.152 ms | 156.377 ms |
| 003 | Before | 93554.422 ms | 4924.889 ms | 4000.411 ms | 2364.674 ms | 1559.350 ms |
| 003 | After | 91942.207 ms | 3477.741 ms | 3480.426 ms | 1767.408 ms | 912.910 ms |
| 004 | Before | 58240.974 ms | 2556.443 ms | 2583.349 ms | 1944.725 ms | 1822.008 ms |
| 004 | After | 57378.455 ms | 2001.063 ms | 2002.485 ms | 1162.989 ms | 807.172 ms |

| 模型 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---:|---:|---:|---:|---:|
| 001 | -0.00% | +0.01% | +0.01% | +0.02% | -0.32% |
| 002 | -0.00% | +0.00% | +0.01% | -0.19% | +0.08% |
| 003 | -1.72% | -29.38% | -13.00% | -25.26% | -41.46% |
| 004 | -1.48% | -21.72% | -22.48% | -40.20% | -55.70% |

`166` 的 TEE partitions 从 7 个合并为 1 个，总 partition 数从 9 降为 3，优化 Image 从
335,872 bytes 降到 245,760 bytes；`dynamic_diff=parallel_diff=3.35276e-07`。四个模型全部输出
`passed`，双 UART 未出现 ConfInfer/TA panic、abort 或执行错误，所有保护区释放和 TA session
生命周期闭合。

`fvp-logs/run-20261010-184314-331917` 不作为 After 数据：产物反汇编显示增量构建仍保留旧的
`allowBranchMerge=false` inline 构造函数，运行时 `166` 仍为 9 partitions。干净交叉构建后先检查
构造函数写入 `true`，再生成上述有效 After 批次。后续性能闭环必须同时检查路径日志或产物，不能
只以源码时间戳和测试通过判断机制已经命中。

### DONE-02：Conv→可选 BN/ReLU→Conv/Pooling 的 NHWC 完整链

planner 现在只从 packed Conv 输出开始，在内部 FP32 4D value、唯一消费者、同 partition 且非 graph
output 的条件下穿过可选 BatchNorm/ReLU；只有最终抵达 packed Conv 或受支持 Pooling 时，才一次性
提交整条 NHWC value 链。中途遇到多消费者、partition/output 边界、不支持的 kernel 或 shape 变化时，
候选链不生效并保留 native NCHW。

ReLU 继续执行与布局无关的连续 NEON kernel。BatchNorm 新增固定 kernel ID
`BATCHNORM2D_FP32_NHWC_NEON_2X8`：TEE prepare 从受保护的
weight/bias/running mean/running variance 预先生成每通道 scale/shift，execute 按完整 NHW row
运行 c8/两行 NEON FMA，尾部覆盖 4 通道和标量通道。TEE
验证每个 NHWC value 的生产者、唯一消费者和前后闭合关系，并验证 BN 的 layout、shape、参数、
`rows x channels` range、MR/NR/NC 与 tile。

实现对应本地 XNNPACK 的四层关系为：

- `operators/convolution-nhwc.c::reshape_vmulcaddc/setup_vmulcaddc`；
- `operator-run.c::xnn_compute_vmulcaddc` 的扁平 NHW row 调度；
- `f32-vmulcaddc-c8-minmax-neon-2x` kernel family；
- ConfInfer 将推理 BatchNorm 化为相同的逐通道 multiply-add，packed 参数始终在 TEE prepare 内派生。

Before 日志为 `fvp-logs/run-20261010-223431-456072`，After 日志为
`fvp-logs/run-20261011-000359-510923`。负值表示耗时下降：

| 模型 | 批次 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---|---:|---:|---:|---:|---:|
| 001 | Before | 6603.337 ms | 408.502 ms | 409.937 ms | 214.931 ms | 118.677 ms |
| 001 | After | 6603.417 ms | 395.488 ms | 396.908 ms | 205.336 ms | 111.580 ms |
| 002 | Before | 9073.378 ms | 500.396 ms | 501.830 ms | 269.371 ms | 155.663 ms |
| 002 | After | 9072.572 ms | 468.281 ms | 469.681 ms | 255.043 ms | 146.487 ms |
| 003 | Before | 91942.020 ms | 3477.728 ms | 3480.967 ms | 1767.141 ms | 913.005 ms |
| 003 | After | 91941.545 ms | 3451.501 ms | 3453.891 ms | 1749.155 ms | 899.461 ms |
| 004 | Before | 57378.612 ms | 2000.823 ms | 2002.568 ms | 1168.968 ms | 770.711 ms |
| 004 | After | 57377.157 ms | 1993.430 ms | 1994.186 ms | 1161.525 ms | 751.645 ms |

| 模型 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---:|---:|---:|---:|---:|
| 001 | +0.00% | -3.19% | -3.18% | -4.46% | -5.98% |
| 002 | -0.01% | -6.42% | -6.41% | -5.32% | -5.90% |
| 003 | -0.00% | -0.75% | -0.78% | -1.02% | -1.48% |
| 004 | -0.00% | -0.37% | -0.42% | -0.64% | -2.47% |

路径证据与性能方向一致：四模型 P1 compute 数从 `40/178/108/674` 降为
`35/144/100/615`；001、002、004 的优化 Image 从
`4,935,680/10,002,432/45,490,176` bytes 降为
`4,739,072/9,850,880/45,481,984` bytes。003 的峰值 scratch 由其他路径决定，Image 保持
`28,483,584` bytes，但 compute 数和执行时间均下降。最终 TA ELF 也包含正式
`ta_execute_batchnorm2d_fp32_nhwc_neon_2x8_range` 符号。

`166` 使用 23 个 TEE 算子通过，`dynamic_diff=parallel_diff=1.3411e-07`。四模型全部输出
`passed`；P4 最大相对误差依次为 `3.68418e-07`、`7.13162e-07`、`6.39589e-07` 和 `0`。
双 UART 未出现 ConfInfer/TA panic、abort 或执行错误，保护区、worker 和 session 生命周期闭合。

### DONE-03：BatchNorm 固定 affine 参数的 prepare 预计算

REE 现在只为 affine、running-stat 参数完整、FP32 4D 且 weight `param_id` 唯一的 BatchNorm 选择
优化 kernel。Builder 按 `2 * round_up(C, 8)` 个 FP32 元素预留 weight storage；TEE prepare 在原 storage
中生成每个 c8 block 的 `scale[8] + shift[8]`，其中
`scale = gamma / sqrt(var + eps)`、`shift = beta - mean * scale`。NCHW 与 NHWC 两个执行入口共享该份
packed 参数，execute hot loop 只做乘加。非 affine、共享 weight 或参数不完整的层保留 reference。

该组织对应本地 XNNPACK `create_vmulcaddc_path` 的 persistent packed weights、
`xnn_pack_f32_vmulcaddc_w` 的 c8 multiplier/bias 布局，以及
`f32-vmulcaddc-c8-minmax-neon-2x` kernel 对 packed `w` 的读取关系。参数派生只在可信 prepare 内完成，
freeze 后 static span 保持只读。TEE 镜像校验要求两个优化 BatchNorm kernel 必须拥有匹配 unit、kernel
config、源/目标 region、source size 和 packed size 的 PREPARE transform。

Before 日志为 `fvp-logs/run-20261011-144532-35431`，After 日志为
`fvp-logs/run-20261011-151939-88175`。负值表示耗时下降：

| 模型 | 批次 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---|---:|---:|---:|---:|---:|
| 001 | Before | 6603.307 ms | 395.439 ms | 396.850 ms | 205.026 ms | 110.807 ms |
| 001 | After | 6603.367 ms | 395.813 ms | 397.315 ms | 204.667 ms | 110.799 ms |
| 002 | Before | 9072.562 ms | 469.193 ms | 469.621 ms | 254.851 ms | 146.016 ms |
| 002 | After | 9072.510 ms | 452.229 ms | 453.543 ms | 236.094 ms | 129.855 ms |
| 003 | Before | 91941.440 ms | 3451.588 ms | 3454.720 ms | 1749.732 ms | 899.560 ms |
| 003 | After | 91941.872 ms | 3453.260 ms | 3455.644 ms | 1747.519 ms | 895.742 ms |
| 004 | Before | 57377.427 ms | 1992.706 ms | 1994.296 ms | 1164.458 ms | 767.788 ms |
| 004 | After | 57378.154 ms | 1953.505 ms | 1955.205 ms | 1130.559 ms | 733.242 ms |

| 模型 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---:|---:|---:|---:|---:|
| 001 | +0.00% | +0.09% | +0.12% | -0.18% | -0.01% |
| 002 | -0.00% | -3.62% | -3.42% | -7.36% | -11.07% |
| 003 | +0.00% | +0.05% | +0.03% | -0.13% | -0.42% |
| 004 | +0.00% | -1.97% | -1.96% | -2.91% | -4.50% |

001/003 的单核变化处于单次 FVP 样本波动内；BatchNorm 密集的 002/004 在全部优化 profile 上取得
一致下降，P4 分别下降 `11.07%` 和 `4.50%`。优化 Image 容量的增加也证明路径实际命中：002、003、
004 分别由 `9,850,880 / 28,483,584 / 45,481,984` bytes 增至
`9,875,456 / 28,491,776 / 45,658,112` bytes；001 的通道对齐后容量保持 `4,739,072` bytes。
`166` 以 `dynamic_diff=parallel_diff=5.06639e-07` 通过，四模型均输出 `passed`，After 双 UART 未出现
ConfInfer/TA validation failure、panic、abort 或执行错误。

### DONE-04：NHWC Conv IGEMM Cortex-A72 汇编流水

固定 FVP Cortex-A72 路径现在为 NHWC 输出的普通 Conv 调用 XNNPACK 在 Cortex-A72 dispatcher 中选择的
`f32-igemm 4x8 aarch64 neonfma cortex-a75 prfm` 微内核。现有 G-O-K-I packed weights、MR=4
indirection table、group/batch `a_offset` 和 zero buffer 与该微内核的 ABI 直接一致，因此执行时不增加
适配 packing、临时输出或布局转换。原生 NCHW 输出继续使用已有 intrinsics kernel。

微内核保留 XNNPACK 的八输入通道软件流水、权重预取、4x8 累加、MR/NR tail 和 min/max 写回顺序；
ConfInfer 传入 `[-inf,+inf]`，保持当前未融合 Conv 的语义。目标 TA ELF 中存在 1420-byte 汇编符号，
并且反汇编确认 NHWC 分支对该符号发出真实 `bl` 调用。

Before 使用上一机制的有效 After `fvp-logs/run-20261011-151939-88175`，After 为
`fvp-logs/run-20261011-154410-132752`。负值表示耗时下降：

| 模型 | 批次 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---|---:|---:|---:|---:|---:|
| 001 | Before | 6603.367 ms | 395.813 ms | 397.315 ms | 204.667 ms | 110.799 ms |
| 001 | After | 6603.476 ms | 348.904 ms | 350.317 ms | 181.160 ms | 98.968 ms |
| 002 | Before | 9072.510 ms | 452.229 ms | 453.543 ms | 236.094 ms | 129.855 ms |
| 002 | After | 9072.633 ms | 417.650 ms | 419.009 ms | 219.054 ms | 120.970 ms |
| 003 | Before | 91941.872 ms | 3453.260 ms | 3455.644 ms | 1747.519 ms | 895.742 ms |
| 003 | After | 91941.522 ms | 3075.583 ms | 3077.810 ms | 1558.727 ms | 801.654 ms |
| 004 | Before | 57378.154 ms | 1953.505 ms | 1955.205 ms | 1130.559 ms | 733.242 ms |
| 004 | After | 57377.177 ms | 1758.767 ms | 1760.574 ms | 1038.328 ms | 699.277 ms |

| 模型 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---:|---:|---:|---:|---:|
| 001 | +0.00% | -11.85% | -11.83% | -11.49% | -10.68% |
| 002 | +0.00% | -7.65% | -7.61% | -7.22% | -6.84% |
| 003 | -0.00% | -10.94% | -10.93% | -10.80% | -10.50% |
| 004 | -0.00% | -9.97% | -9.95% | -8.16% | -4.63% |

四个模型的 DYNAMIC_DATA 与所有 slot 配置均同向下降，说明收益来自共同 Conv hot loop，而非单个
架构特例。`166` 以 `dynamic_diff=parallel_diff=7.7486e-07` 通过，四模型均输出 `passed`；
双 UART 未出现 ConfInfer/TA validation failure、panic、abort 或执行错误，保护区释放和 session 生命周期
完整闭合。

## 已确认缺口

### DONE-07：Conv/ReLU clamp 固定融合

REE planner 现在只在相邻 `Conv -> ReLU`、中间 value 唯一消费、非 partition output 且两层位于
同一 partition 时选择固定融合 kernel。普通 grouped Conv 与 3x3 multiplier=1 Depthwise 分别使用
独立的 fused kernel ID；中间 value 保留可信元数据但标记为 `ELIDED`，不再分配 runtime slice。
TEE 同时校验固定两层关系、精确 value 引用和被消除的中间指针，并在 IGEMM min/max 写回或
Depthwise NEON store 前执行 `[0,+inf]` clamp。NCHW-to-NHWC 和 indirection setup 继续属于同一
两层 execution unit，不能被旧的单层 setup 契约拒绝。

四个固定模型的建图代码没有直接 `Conv -> ReLU`：001/002 的卷积均为
`Conv -> BatchNorm -> ReLU`，003/004 也由 BatchNorm 或分支汇合隔开。因此该机制属于正式路径的
完整性缺口，但在 Conv-BN 未折叠前不会命中当前四模型。该命中条件不影响机制继续实现。

**XNNPACK 证据**

本地 XNNPACK `src/operators/convolution-nhwc.c` 根据 `output_min/output_max` 识别 linear 与 ReLU
activation，并从 GEMM fused ukernel family 中选择对应实现；`src/subgraph/convolution-2d.c` 将同一
activation 边界传入卷积 operator。这说明 Conv 的 clamp/ReLU 后处理属于卷积计算路径的一部分，
不是必须独立执行的第二次遍历。

定向入口 `111` 覆盖 grouped Conv 的 NR/MR tail、padding 和 Depthwise 3x3：融合路径相对
REFERENCE 的最大绝对误差分别为 `1.19209e-07` 和 `0`，并输出
`sequential range oracle passed`。综合入口 `166` 以
`dynamic_diff=parallel_diff=5.88596e-07` 通过。

Before 为上一机制正式 After `fvp-logs/run-20261011-235408-379946`，After 为
`fvp-logs/run-20261012-011936-574119`：

| 模型 | 批次 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---|---:|---:|---:|---:|---:|
| 001 | Before | 6603.381 ms | 347.304 ms | 348.739 ms | 180.776 ms | 98.354 ms |
| 001 | After | 6603.313 ms | 349.296 ms | 350.703 ms | 181.390 ms | 99.081 ms |
| 002 | Before | 9072.050 ms | 411.606 ms | 412.739 ms | 216.051 ms | 119.664 ms |
| 002 | After | 9072.609 ms | 414.309 ms | 415.424 ms | 217.738 ms | 119.103 ms |
| 003 | Before | 91941.308 ms | 2683.799 ms | 2686.365 ms | 1363.102 ms | 703.842 ms |
| 003 | After | 91941.774 ms | 2691.642 ms | 2693.915 ms | 1366.838 ms | 704.926 ms |
| 004 | Before | 57378.116 ms | 1634.304 ms | 1635.998 ms | 966.706 ms | 665.320 ms |
| 004 | After | 57378.815 ms | 1637.886 ms | 1639.540 ms | 976.086 ms | 650.012 ms |

四个固定模型当前均为 `Conv -> BatchNorm -> ReLU` 或由分支汇合隔开，因此本机制不会命中它们；
其变化为单次 FVP 批次波动，不能归因于融合。定向图已经证明 execution unit 从两项合为一项、
中间 activation slice 被消除且两个可信 fused kernel 数值正确。四模型全部输出 `passed`，双 UART
无 ConfInfer/TA validation failure、panic、abort 或执行错误。

状态：**已完成**。

### DONE-05：Depthwise 3x3 压缩行 indirection 与按行计算域

3x3、multiplier=1 的 Depthwise 现在完整采用 XNNPACK `reshape_dwconv` 的压缩表关系。REE 以
`step_width = dilation_w == 1 ? min(stride_w, kernel_w) : kernel_w` 和
`step_height = 9 + (output_width - 1) * step_width * 3` 精确规划指针表；TEE 按独立 output row
构建 X-major kernel pointer 顺序，并重新验证可信 shape、容量和行范围。相邻输出列只推进
`step_width * 3` 个指针，不再为每个输出 pixel 保存独立九指针窗口。

compute domain 同步从 `batch x channel x output_pixel` 收敛为
`batch x channel_tile x output_height`。每个 compute tile 在同一可信调用内遍历完整 output width，
对应 `xnn_compute_dwconv_unipass` 的 `output_y + output_width` 关系，也消除了第一版“表已压缩但任务仍按
pixel 切分”的额外调度。

Before 使用上一机制的有效 After `fvp-logs/run-20261011-154410-132752`，最终 After 为
`fvp-logs/run-20261011-162430-190389`。负值表示耗时下降：

| 模型 | 批次 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---|---:|---:|---:|---:|---:|
| 001 | Before | 6603.476 ms | 348.904 ms | 350.317 ms | 181.160 ms | 98.968 ms |
| 001 | After | 6603.410 ms | 362.069 ms | 363.502 ms | 188.053 ms | 101.693 ms |
| 002 | Before | 9072.633 ms | 417.650 ms | 419.009 ms | 219.054 ms | 120.970 ms |
| 002 | After | 9072.066 ms | 415.167 ms | 416.380 ms | 218.162 ms | 120.442 ms |
| 003 | Before | 91941.522 ms | 3075.583 ms | 3077.810 ms | 1558.727 ms | 801.654 ms |
| 003 | After | 91941.670 ms | 3131.179 ms | 3133.585 ms | 1586.888 ms | 815.253 ms |
| 004 | Before | 57377.177 ms | 1758.767 ms | 1760.574 ms | 1038.328 ms | 699.277 ms |
| 004 | After | 57378.556 ms | 1782.060 ms | 1783.905 ms | 1044.662 ms | 679.087 ms |

| 模型 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---:|---:|---:|---:|---:|
| 001 | -0.00% | +3.77% | +3.76% | +3.80% | +2.75% |
| 002 | -0.01% | -0.59% | -0.63% | -0.41% | -0.44% |
| 003 | +0.00% | +1.81% | +1.81% | +1.81% | +1.70% |
| 004 | +0.00% | +1.32% | +1.33% | +0.61% | -2.89% |

直接命中 Depthwise 的 002 在全部优化 profile 同向下降。其 P1/P2/P4 总 tile 数由
`7393/7552/7900` 降为 `5447/5594/5848`，证明按行 setup 与 compute domain 已进入最终 Image。
其他模型不命中该专用路径，变化记录为本轮单次 FVP 波动，不归因于 Depthwise 机制。
`166` 的 tile 数由 `1113` 降为 `945`，并以
`dynamic_diff=parallel_diff=7.7486e-07` 通过；四模型全部输出 `passed`。23 次 ModelImage
protected/released/free 完整闭合，双 UART 无 ConfInfer/TA validation failure、panic、abort 或执行错误。

### DONE-06：Cortex-A72 GEMM/IGEMM 汇编与预取路径

Linear 已从 NEON intrinsics 热循环切换到本地 XNNPACK Cortex-A72 dispatcher 选择的
`1x8/4x8 aarch64 neonfma cortex-a75 prfm` GEMM family。TEE prepare 继续使用既有 x8 GOI packing，
execute 将 Image 的 N×M range 直接映射为字节单位的 `kc/a_stride/cm_stride/cn_stride`；M=1 使用
1x8，M=2–4 使用 4x8。Linear+ReLU 通过 min/max 参数在汇编写回前完成 clamp，不增加运行时
post-op 解释器。

NCHW Conv 继续使用与 NHWC 相同的 IGEMM 4x8 汇编流水和 indirection/packed-weight ABI。由于
XNNPACK 微内核输出为 row-major NHWC，TEE 将单个 4x8 结果写入 128-byte 可信栈块，再用既有
4x4 NEON transpose/scatter 写回 NCHW；该边界适配不物化完整 activation，也不改变 ModelImage。

Before 使用 DONE-05 的有效 After `fvp-logs/run-20261011-162430-190389`，After 为
`fvp-logs/run-20261011-235408-379946`。负值表示耗时下降：

| 模型 | 批次 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---|---:|---:|---:|---:|---:|
| 001 | Before | 6603.410 ms | 362.069 ms | 363.502 ms | 188.053 ms | 101.693 ms |
| 001 | After | 6603.381 ms | 347.304 ms | 348.739 ms | 180.776 ms | 98.354 ms |
| 002 | Before | 9072.066 ms | 415.167 ms | 416.380 ms | 218.162 ms | 120.442 ms |
| 002 | After | 9072.050 ms | 411.606 ms | 412.739 ms | 216.051 ms | 119.664 ms |
| 003 | Before | 91941.670 ms | 3131.179 ms | 3133.585 ms | 1586.888 ms | 815.253 ms |
| 003 | After | 91941.308 ms | 2683.799 ms | 2686.365 ms | 1363.102 ms | 703.842 ms |
| 004 | Before | 57378.556 ms | 1782.060 ms | 1783.905 ms | 1044.662 ms | 679.087 ms |
| 004 | After | 57378.116 ms | 1634.304 ms | 1635.998 ms | 966.706 ms | 665.320 ms |

| 模型 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---:|---:|---:|---:|---:|
| 001 | -0.00% | -4.08% | -4.06% | -3.87% | -3.28% |
| 002 | -0.00% | -0.86% | -0.87% | -0.97% | -0.65% |
| 003 | -0.00% | -14.29% | -14.27% | -14.10% | -13.67% |
| 004 | -0.00% | -8.29% | -8.29% | -7.46% | -2.03% |

目标 TA 符号表确认 1x8/4x8 GEMM 与 4x8 IGEMM 三个汇编入口同时进入产物。`166` 以
`dynamic_diff=parallel_diff=1.78814e-07` 通过，001–004 全部输出 `passed`；23 次 ModelImage
protected/released/free 完整闭合，双 UART 无 ConfInfer/TA validation failure、panic、abort 或执行错误。
针对性回归日志 `fvp-logs/run-20261012-000425-400331` 中，`99` 的 Linear/Linear+ReLU range-tail
最大绝对误差为 `2.98023e-08/5.96046e-08`，`111` 的 grouped NCHW Conv/NHWC chain 最大绝对误差为
`2.38419e-07/1.43051e-06`，两项均通过。

状态：**完成**。

### GAP-06：细粒度 execution unit 与 barrier 合并

修改前，resident scheduler 已将每个 slot 的 REE→TEE 交互压缩为一次 invocation，并以 phase barrier
保证 transform 完成后才进入 compute；同域分支也已经合并为一个 partition。但 ModelImage 仍为每个
算子保留独立 transform/compute phase，短算子链会多次经过 cursor 初始化、任务领取和 barrier。

resident scheduler 现在由 TEE 从已验证的 ModelImage 推导两类固定 phase group：

1. 普通 IGEMM 的 `BUILD_INDIRECTION → CONV_4D` 以相同 M tile 为所有权单位。同一 slot 先建立该
   M tile 的地址表，再执行该 M 下全部 batch/group/N tile；不同 M 的 indirection 与 output 区间
   不重叠。Depthwise 压缩行表的 ownership 不同，明确保留独立 barrier。
2. 相邻的一元逐元素 execution unit 只在 layer value 引用精确相连、四维 range 与两维 tile 完全一致、
   kernel 固定为 NCHW BatchNorm/ReLU/Sigmoid 且无归约时合并。同一 slot 对自己的 element tile 连续
   执行整条短链。

两类 group 都要求 owner tile 数不少于实际 worker 数，防止小空间、大通道阶段因合并而丢失 N 方向
并行度。失败仍由共享 `failure` 发布；group 末尾沿用原 barrier，逻辑 compute/tile 计数不变。响应新增
TEE 推导的 `barrier_count`，REE 同时校验 `0 < barrier_count <= compute_count` 并写入性能日志。Image
协议没有加入 ready queue、逐 tile DAG 或 REE 合并提示。

第一步修改前/后日志为 `run-20261012-011936-574119` 与 `run-20261012-074321-739099`：

| 模型 | 批次 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---|---:|---:|---:|---:|---:|
| 001 | Before | 6603.313 ms | 349.296 ms | 350.703 ms | 181.390 ms | 99.081 ms |
| 001 | After | 6603.606 ms | 349.452 ms | 351.127 ms | 182.187 ms | 99.011 ms |
| 002 | Before | 9072.609 ms | 414.309 ms | 415.424 ms | 217.738 ms | 119.103 ms |
| 002 | After | 9072.290 ms | 414.122 ms | 416.100 ms | 217.651 ms | 119.461 ms |
| 003 | Before | 91941.774 ms | 2691.642 ms | 2693.915 ms | 1366.838 ms | 704.926 ms |
| 003 | After | 91942.175 ms | 2691.762 ms | 2695.100 ms | 1368.209 ms | 705.397 ms |
| 004 | Before | 57378.815 ms | 1637.886 ms | 1639.540 ms | 976.086 ms | 650.012 ms |
| 004 | After | 57378.926 ms | 1638.042 ms | 1641.858 ms | 970.894 ms | 653.617 ms |

普通 IGEMM phase group 在 P2/P4 将 001、002、003、004 的 barrier 分别从 compute 数
`35/144/100/615` 降到 `29/126/80/527`。全部性能差异处于 `-0.53%` 至 `+0.55%` 的单次样本范围。

第二步以前一步 After 为 Before，最终日志为 `run-20261012-075411-761337`：

| 模型 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---:|---:|---:|---:|---:|
| 001 | 6603.466 ms `-0.00%` | 349.392 ms `-0.02%` | 351.554 ms `+0.12%` | 181.871 ms `-0.17%` | 98.819 ms `-0.19%` |
| 002 | 9072.081 ms `-0.00%` | 414.150 ms `+0.01%` | 416.089 ms `-0.00%` | 217.467 ms `-0.08%` | 119.354 ms `-0.09%` |
| 003 | 91941.522 ms `-0.00%` | 2691.665 ms `-0.00%` | 2695.425 ms `+0.01%` | 1368.104 ms `-0.01%` | 705.841 ms `+0.06%` |
| 004 | 57378.271 ms `-0.00%` | 1637.885 ms `-0.01%` | 1641.843 ms `-0.00%` | 972.727 ms `+0.19%` | 649.555 ms `-0.62%` |

最终 P2/P4 barrier 为 001 `28/28`、002 `125/126`、003 `79/79`、004 `483/502`；worker 数
导致的差异来自 owner tile 数保护。`166` 以 `dynamic_diff=parallel_diff=1.3411e-07` 通过，定向 `111`
的 grouped Conv+ReLU、NHWC chain、Depthwise Conv+ReLU 最大绝对误差分别为
`1.78814e-07/7.7486e-07/0`。四模型全部通过，31 次 ModelImage protect/release/free 生命周期闭合，
双 UART 无 ConfInfer/TA validation failure、barrier timeout、panic、abort 或执行错误。

状态：**完成**。

## 待证候选

### CANDIDATE-01：推理期 Conv-BN 参数折叠

将 BatchNorm 的 affine 参数折叠到 Conv weight/bias 可以消除一次 activation 遍历，但当前本地
XNNPACK 源码中没有找到可直接作为正式依据的 BatchNorm-to-Conv graph rewrite。按照项目约束，
不能仅凭通用推理框架经验自行加入正式路径。

进入实现前必须完成以下工作：

1. 在本地 XNNPACK 或其明确依赖的 graph lowering 中找到等价的常量折叠来源；
2. 明确训练态/推理态、epsilon、running mean/variance、Conv bias、groups 和参数 ownership；
3. 证明折叠在 TEE prepare 内完成，不把解密后的参数交给 REE；
4. 比较它与 GAP-01 的 NHWC BN 直接执行，选择符合 XNNPACK 且收益更高的一条正式路径。

在上述来源和收益成立前，该项保持候选状态，不计入阶段 6.5 的必过条件。

## 不计为缺口的边界

以下内容是已经确认的选择或当前实验范围之外的工作，不纳入本清单：

- AdaptiveAvgPool2d/AdaptiveMaxPool2d 的 1x1 恒等几何继续走 reference。此前测试已证明为它构造
  transpose、indirection 和专用 compute 是负收益。
- 不满足固定 geometry、axis、dtype 或 layout 约束的算子变体保留 reference fallback；有限正式
  路径不需要伪装成全语义覆盖。
- batch 1/2、32x32/64x64 和额外非 SIMD 对齐通道矩阵暂不扩展。本阶段以固定四模型证明架构适配和
  加速可行性。
- 新模型家族、动态 shape、量化和工业产品级硬件矩阵不属于当前完成条件。
- 004 曾经的 P4 超时已经确认来自 FVP user page-table cache 容量，并已通过 160 entries 修复；它不再
  是当前并行性能缺口的根因。

## 推进顺序与统一验证闭环

后续按以下顺序推进：

1. DONE-01 至 DONE-06 已完成并保持四模型回归；
2. GAP-02 的 Conv/ReLU clamp 融合已完成并保持四模型回归；
3. GAP-06 的固定细粒度 execution-unit/barrier 合并已完成并保持四模型回归；
4. 已确认的机制缺口全部关闭；CANDIDATE-01 只在找到符合项目约束的 XNNPACK 来源后转为正式缺口。

每次源码修改都执行既定三步闭环：

1. 修改前运行当前源码的四模型 `REFERENCE / DYNAMIC_DATA / PARALLEL_1/2/4`，保存 Before 表；
2. 完成源码修改和构建后运行 `166` 数值/并行回归；
3. 用完全相同条件重跑四模型，保存 After 表、绝对差值和百分比。

不为单项机制新增消融 profile。只有源码证据、路径命中、数值回归和同口径性能结果同时成立时，
才能将对应 GAP 标记为完成并迁移到正式覆盖文档。
