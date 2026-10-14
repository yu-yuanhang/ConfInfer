# 阶段 6.5 实验网络设计

## 目标与共同约束

阶段 6.5 的首要目标是证明 ConfInfer 能适配多种模型家族的图结构、shape 和算子组合。性能是
兼容性成立后的第二层结论。不能只放大现有 `177`，也不能用一个包含全部算子的人工图代替模型
适配证明。

实验分成两套矩阵：

1. **模型家族兼容性矩阵**：覆盖顺序网络、残差、多分支、密集连接、深度可分离卷积以及
   Linear/归一化网络。每个网络都必须完成建图、partition、ModelImage build、TEE prepare、
   REFERENCE 与全部优化 profile 数值比较、重复 load/execute/unload。
2. **性能与容量矩阵**：从兼容性已通过的家族中选择固定 S/M/L 规格，测量 prepare、execute、
   unload、Image 大小和并行扩展。

所有正式性能组固定使用 FP32、相同输入和参数、`REFERENCE / DYNAMIC_DATA / PARALLEL_1/2/4`
profile，预热 1 次、正式采样至少 5 次。FVP 与真实硬件分别报告，二者不能混合计算加速比。

当前平台允许单个 active ModelImage 最大 128 MiB。实验网络把 96 MiB 作为常规预算线，给
activation、indirection、parallel control、静态表和页对齐至少保留 32 MiB。参数量只用于预估；
最终准入以 Builder 输出的 Image 总字节数、各 region 大小和 128 MiB 生命周期测试为准。

参数统计包含 Conv/Linear bias（设计中注明关闭时除外）以及 BatchNorm 的 weight、bias、
running mean、running variance。原始 FP32 参数大小按 `参数量 × 4` 计算。

## 固定四模型矩阵

四个模型同时按参数量和拓扑复杂度递增。后一个模型不简单重复放大前一个模型，而是引入新的
图结构；四个模型合起来覆盖顺序、深度可分离、残差、密集连接和重复 Concat。

| 模型 | 代表架构范式 | 参数量 | 原始参数 | 主要适配证据 |
|---|---|---:|---:|---|
| Model-1 VGG-Tiny | 顺序卷积网络 | 360,852 | 1.38 MiB | 长顺序图、普通 Conv/BN/ReLU、分级 Pool、全连接 head |
| Model-2 MobileNetV1-S | 深度可分离卷积网络 | 751,140 | 2.87 MiB | depthwise、pointwise、stride stage、NHWC 链 |
| Model-3 ResNet18-S | 残差网络 | 2,825,540 | 10.78 MiB | shortcut、stage 降采样、shape 对齐、Add |
| Model-4 DenseNet121-S | 密集连接网络 | 7,139,748 | 27.24 MiB | 多级特征复用、重复 Concat、transition AvgPool |

### Model-1 VGG-Tiny

代表 VGG/经典 CNN 的顺序堆叠范式。输入为 `N x 3 x 64 x 64`，输出 100 类。三个顺序 block
的通道为 `16/32/64`，每个 block 包含两个
`3x3 Conv(bias=false) + BN + ReLU`，前两个 block 后使用 `2x2 MaxPool`。末端使用
AdaptiveAvgPool `4x4`、Flatten、`Linear(1024→256)`、ReLU、`Linear(256→100)` 和 Softmax。
参数量精确为 360,852。它验证最基础、最通用的顺序 feature extractor，而不绑定具体任务。

### Model-2 MobileNetV1-S

代表 MobileNetV1 的深度可分离卷积范式。输入为 `N x 3 x 64 x 64`，输出 100 类。使用宽度倍率
`α=2`，stage 通道为
`[32,48,64,128,192,320,640]`，重复数为 `[1,2,3,4,3,3,1]`。每个 block 使用
`3x3 depthwise + BN + ReLU + 1x1 pointwise + BN + ReLU`，stage 边界 stride 2，末端使用
AdaptiveAvgPool、Flatten、`Linear(640→100)` 和 Softmax。参数量精确为 751,140。它代表移动端
和嵌入式视觉中广泛使用的轻量 backbone 组织。

### Model-3 ResNet18-S

代表 ResNet basic block 的残差范式。输入为 `N x 3 x 64 x 64`，输出 100 类。base width 为
32，四个 stage 通道为 `32/64/128/256`，每个
stage 两个 basic block。stage 首块通过 stride 2 和 `1x1 Conv + BN` shortcut 对齐 shape，主支
使用两个 `3x3 Conv + BN`，通过 Add 合并后 ReLU。Head 为 AdaptiveAvgPool `1x1`、Flatten、
`Linear(256→100)` 和 Softmax。参数量精确为 2,825,540。它验证现代 CNN 中最常见的
skip-connection 和多 stage 结构。

### Model-4 DenseNet121-S

代表 DenseNet-BC 的密集连接范式。输入为 `N x 3 x 64 x 64`，输出 100 类。stem 为
`7x7 Conv(3→64)`；四个 dense block 的层数为 `[6,12,24,16]`，growth rate 为 32。每个 dense
layer 使用：

`BN + ReLU + 1x1 Conv(4k) + BN + ReLU + 3x3 Conv(k)`。

每层的新特征与此前全部特征沿 channel axis Concat；dense block 之间使用 compression 0.5 的
`BN + 1x1 Conv + 2x2 AvgPool` transition。最终执行 BN、ReLU、AdaptiveAvgPool、Flatten、
`Linear(1024→100)` 和 Softmax。参数量精确为 7,139,748。它验证大量长生命周期 value、多输入
Concat 和复杂图连接，是四个模型中最强的通用图结构适配样本。

这四个模型都是通用 backbone 架构的缩放实例，可以用于分类，也可以将分类 head 替换为下游
任务 head。阶段 6.5 验证的是 backbone 图结构、权重导入和可信执行的通用适配能力，不把某个
垂直行业任务当作适配成立的前提。随机权重仍只用于早期协议调试；正式结果使用统一通用数据集
训练或获得的权重，并记录训练/验证划分与 accuracy。

主实验建议统一使用 CIFAR-100，并将输入按固定预处理缩放到 `64x64`。四个模型共享完全相同的
100 类分类任务、训练/验证划分和输入 batch，因此性能差异来自架构与执行路径，而不是任务差异。
这也保留了 backbone 的通用性质：模型证明的是标准视觉表示架构可以进入 ConfInfer，不宣称只
服务于某个专用行业。

兼容性矩阵至少使用两种 batch（1、2）和两种输入空间尺寸（CNN 使用 `32x32`、`64x64`）。
当前 shape 是静态建图信息，因此这是四个独立 Image 的适配验证，不宣称单个 Image 支持动态 shape。
每个家族还要覆盖一个非 8 倍数通道，例如 6、14 或 30，用于验证 channel tail，而不是只运行
SIMD 对齐形状。

### 广泛适配的验收证据

每个家族实例必须保存以下结果：

- 图中的 layer/value 数、partition 数和 REE/TEE 边界；
- 每种 layer type 的出现次数、专用 kernel 命中次数和 reference fallback 次数；
- 完整 ModelImage、static/runtime/parameter/workspace/control region 大小；
- REFERENCE 与 DYNAMIC/PARALLEL 输出的最大绝对误差；
- batch/分辨率变化后重新建图和 Image 的结果；
- 连续至少 10 次 load/execute/unload 的生命周期结果；
- 不支持的变体必须在 REE 明确回退或在建图时明确报错，不能在 TA 内崩溃。

只有以上四个固定模型全部通过，才可以表述为“对当前算子集合和已覆盖拓扑具有广泛模型适配
能力”。入口 `166` 的 Mixed-Operator Gate 继续作为附加算子门禁，不计入四模型数量，也不单独
构成模型适配证据。

## 当前不能完整代表的模型家族

广泛适配结论必须限定在当前算子集合内。以下家族暂不进入成功样本：

- Transformer/BERT/ViT：仍缺少通用 Reshape/Transpose、attention mask 和 GELU 等完整图语义；
- EfficientNetV2/现代 MobileNet：SiLU/HardSwish、SE 路径等尚未完整表达；
- U-Net/检测与分割网络：Upsample/Resize、转置卷积和部分后处理算子尚未支持；
- RNN/LSTM/GRU：循环状态和对应 recurrent operator 尚未支持。

这些模型应记录为能力边界，不能通过删除关键层或改写成不等价网络后计为“已适配”。它们为
阶段 6.5 之后的算子扩展提供优先级依据。

## 附加门禁：Mixed-Operator Gate

用途：只做每轮源码修改后的正确性和覆盖门禁，不用于宣称真实网络性能。以入口 `166` 为基础，
保留 Conv、Depthwise、普通/Adaptive Pool、Add/Mul、Sigmoid、GroupNorm、Concat、Flatten、
Linear、MatMul、BiasAdd、LayerNorm、Dropout 和 Softmax。该图应继续输出每个优化 profile 相对
REFERENCE 的最大误差、kernel 命中计数、Image 大小和 lifecycle 结果。

## 推荐执行矩阵

按 Model-1 到 Model-4 顺序接入，每个模型先完成真实权重导入、batch 1/2 的正确性与生命周期，再运行固定性能
profile。四模型全部通过后，再统一增加 `64x64` CNN 输入和非 8 倍数通道变体。大规格失败必须
区分 Image 超限、CMA 分配、prepare 成本和 execute 错误。

每个网络至少记录：参数量和原始参数 MiB、完整 Image MiB、static/runtime/transform/control region、
kernel 命中率、prepare/execute/unload、P50/P95/min/max、1/2/4 slots tile 分布、最大绝对误差。
模型适配结论来自四模型整体；性能曲线直接按 0.36M、0.75M、2.83M、7.14M 四个规模报告，
不再另建一套 S/M/L 网络。

## DenseNet121-S 四路并行页表容量修正

2026-10-10 的固定 FVP 复现确认，原 `PARALLEL_4` 超时发生在 OP-TEE
`pgt_get_all()`，安全日志为 `Waiting for page tables`。它发生在并行命令进入 TA 之前，不是
controller/worker 启动顺序或 compute barrier 问题。优化 Image 为 56,369,152 bytes；四个隔离
ConfInfer instance 同时映射同一 TrustSpan 物理 region 时，原 100-entry user page-table cache
不足。FVP 平台现显式配置 160 entries，仍共享同一份物理参数和 activation，不复制 ModelImage。
compute barrier 同时增加 30 秒有界等待和每 slot phase 诊断，防止未来的真实执行故障永久挂起。

修正后日志为 `fvp-logs/run-20261010-095610-61143`，数值误差均为 0：

| Profile | execute |
| --- | ---: |
| REFERENCE | 58244.218 ms |
| DYNAMIC_DATA | 2557.001 ms |
| PARALLEL_1 | 2587.424 ms |
| PARALLEL_2 | 1945.286 ms |
| PARALLEL_4 | 1810.484 ms |

同轮 `166` 为 `dynamic_diff=parallel_diff=9.23872e-07` 并通过；`177` 的 REFERENCE、
DYNAMIC_DATA、PARALLEL_1/2/4 分别为 `3578.477/177.600/178.123/93.813/53.140 ms`，全部优化
profile 最大误差为 `1.80486e-35`。双 UART 没有 page-table wait、barrier timeout、panic 或
ConfInfer/TA 执行错误。

## 2026-10-12 Conv+ReLU 融合后的四模型回归

本轮新增固定 Conv+ReLU clamp 融合；四个实验网络当前均以 BatchNorm 或分支汇合隔开 Conv 与
ReLU，因此它们不直接命中该机制。端到端数据用于确认行为没有回归，机制命中由 `111` 的 grouped
Conv 和 Depthwise Conv 两个定向模型证明。Before/After 日志分别为
`fvp-logs/run-20261011-235408-379946` 和 `fvp-logs/run-20261012-011936-574119`。

| 模型 | REFERENCE | DYNAMIC_DATA | PARALLEL_1 | PARALLEL_2 | PARALLEL_4 |
|---|---:|---:|---:|---:|---:|
| 001 VGG-Tiny | 6603.313 ms | 349.296 ms | 350.703 ms | 181.390 ms | 99.081 ms |
| 002 MobileNetV1-S | 9072.609 ms | 414.309 ms | 415.424 ms | 217.738 ms | 119.103 ms |
| 003 ResNet18-S | 91941.774 ms | 2691.642 ms | 2693.915 ms | 1366.838 ms | 704.926 ms |
| 004 DenseNet121-S | 57378.815 ms | 1637.886 ms | 1639.540 ms | 976.086 ms | 650.012 ms |

四模型均输出 `passed`；`166` 为 `dynamic_diff=parallel_diff=5.88596e-07`。定向 `111` 的 grouped
Conv+ReLU 与 Depthwise Conv+ReLU 最大绝对误差分别为 `1.19209e-07` 和 `0`。双 UART 无
ConfInfer/TA validation failure、panic、abort、worker timeout 或执行错误。
