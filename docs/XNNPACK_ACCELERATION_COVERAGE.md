# ConfInfer 与 XNNPACK 加速覆盖矩阵

本文只记录已经进入 `ModelImage -> TEE runtime -> trusted kernel registry` 且完成 FVP
数值回归的正式路径。仅有 reference 实现或只在综合模型中可运行，不等于已经加速。

| 算子/组合 | XNNPACK 机制映射 | 专用 kernel | 数据移动 | 融合 | TEE range/slots | 当前状态 |
| --- | --- | --- | --- | --- | --- | --- |
| Linear FP32 | packed GEMM 1x8/4x8 | Cortex-A72 对应的汇编 FMA/预取流水 | prepare weight packing | 无 | N x M | 完成 |
| Linear + ReLU | packed GEMM + clamp post-op | Cortex-A72 对应的汇编 FMA/预取流水 | prepare weight packing | 寄存器内 ReLU | N x M | 完成 |
| Conv2d FP32 | indirection IGEMM 4x8 | NHWC/NCHW 均使用 Cortex-A72 对应的汇编 FMA/预取流水；NCHW 追加可信 4x8 tile transpose/scatter | GOKI packing、NCHW-to-NHWC、indirection、zero | 无 | batch x group x N x M | 完成 |
| Conv2d + ReLU | IGEMM/DWConv minmax clamp | 普通 Conv 4x8 IGEMM 与 Depthwise 9p8c | 中间 value 为 ELIDED，不分配或回读 activation | 寄存器写回前 `[0,+inf]` clamp | 复用对应 Conv range | 完成；仅限相邻、唯一消费、同 partition、非 graph output |
| Conv2d chain | NHWC activation lifecycle | Conv IGEMM + NHWC BN 2x8 + layout-independent ReLU | Conv→可选 BN/ReLU→Conv/Pooling 中间 NHWC 直接复用 | 布局生命周期融合 | Conv range；BN 为 NHW rows x C | 完成；唯一消费且不跨 partition 的完整链 |
| ReLU FP32 | unary f32 vclamp `[0,+inf)` | NEON u16 主循环 + vector/scalar tail | 连续 native tensor，无额外 workspace | Linear 后处理另有融合路径 | elementwise 1D | 完成 |
| Add FP32 (`alpha=1`) | binary f32 vadd | NEON u8 主循环 + vector/scalar tail | 连续 native tensor，无额外 workspace | 无 | elementwise 1D | 完成；其他 alpha 回退 reference |
| Mul FP32 | binary f32 vmul | NEON u8 主循环 + vector/scalar tail | 连续 native tensor，无额外 workspace | 无 | elementwise 1D | 完成 |
| BiasAdd FP32 | binary f32 broadcasting vadd/vaddc | NEON u8 主循环 + scalar tail | 直接读取可信 bias 参数，无额外 workspace | 无 | elementwise 1D | 完成；支持任意合法 axis |
| MaxPool2d | XNNPACK 风格 NHWC max-pooling | 独立 9p/4c NEON 主循环 + channel tail | NCHW 输入转换；Conv 的 NHWC 输出直接复用；完整 indirection table | 无 | batch x output pixel，按 output row 分块 | 非负受限 padding、dilation=1、kernel elements<=9 的专用路径完成；6-channel tail 已回归；其他形状回退 reference |
| AvgPool2d | XNNPACK 风格 NHWC average/pixelwise-average pooling | 独立 9p/4c NEON 主循环 + channel tail | NCHW 输入转换；Conv 的 NHWC 输出直接复用；完整 indirection table；边缘像素计算 divisor | 无 | batch x output pixel，按 output row 分块 | 非负受限 padding、`count_include_pad` 两种语义、dilation=1、kernel elements<=9 完成；6-channel tail 已回归；divisor override 等形状回退 reference |
| BatchNorm2d | inference affine transform / `vmulcaddc` | NCHW NEON FMA；NHWC c8/2x NEON FMA | prepare 生成共享 c8 `scale+shift` packed 参数；NHWC 链不物化 NCHW | 接入 Conv 链布局生命周期 | NCHW elementwise；NHWC 为完整 channel rows | 完成 |
| Depthwise Conv2d | 3x3、multiplier=1 命中专用路径；其他形状回退 IGEMM/reference | DWConv 9p8c NEONFMA | GHW 9p8c packing、压缩行 indirection、zero | NHWC 输入链与 NCHW/NHWC 输出 | batch x channel tile x output row | 完成 |
| Sigmoid FP32 | `f32-vsigmoid` rr1 LUT64/P2, nr2recps | NEON FMA u16 + vector/tail | 连续 native tensor，无额外 workspace | 无 | elementwise 1D | 完成 |
| Softmax FP32 | rowwise rmax + expminusmax LUT64/P2 + vmulc | NEON reduction/exp/scale + scalar tail | 连续 last-axis tensor，无额外 workspace | 无 | 每 tile 一个完整 row | 完成；非末轴回退 reference |
| LayerNorm FP32 | contiguous `rsum` + `rsum2` reductions followed by affine | NEON u16/acc4 reduction + vector affine | 无额外 workspace | 无 | complete normalization row | 完成；综合 FVP 数值/并行回归通过 |
| GroupNorm FP32 | per `(batch, group)` contiguous `rsum` + `rsum2` followed by per-channel affine | NEON u16/acc4 reduction + vector affine | 无额外 workspace | 无 | batch x group | 完成；综合 FVP 数值/并行回归通过 |
| AdaptiveAvgPool2d / AdaptiveMaxPool2d | 可整除几何严格映射为无 padding 的固定窗口 NHWC Pooling | 独立 Adaptive kernel ID，复用 9p/4c NEON hot loop | NCHW-to-NHWC、完整 indirection；Conv NHWC 可直接复用 | 无 | batch x output pixel | ModelImage v1.27 固定窗口子集；窗口元素为 2–9，且 `H_in % H_out == 0`、`W_in % W_out == 0`；1x1 恒等和任意不规则窗口保持 reference |
| Concat FP32 | XNNPACK 每输入一个 x32 Copy-NC operator | 可信 contiguous x32 row copy | 直接写入输出 axis offset | 无 | leading outer rows | 完成；任意合法 axis，非 axis 维必须相等 |
| Flatten | XNNPACK static reshape/view 语义 | inference alias-view | 输出复用输入 runtime slice | 无 | 单个可信 metadata tile | 完成；TEE 校验 dtype、元素数、字节数、layout 与 offset |
| Dropout（推理态） | identity inference semantics | inference alias-view | 输出复用输入 runtime slice | 无 | 单个可信 metadata tile | 完成；不再复制 activation |

## 当前加速机制

- 路径专用化：REE 根据公开图结构选择固定 kernel id，TEE 不搜索算法。
- 静态数据移动：Linear/Conv 权重和 BatchNorm 固定 affine 参数只在 prepare 中由 TEE packing。
- 动态数据移动：Conv/Pooling activation 转换和 indirection 均在 TEE 内完成；Conv zero buffer 仅在需要时分配；Conv→可选 BatchNorm/ReLU→Conv/Pooling 可复用 NHWC，避免中间 NCHW 物化和下一层重复 transpose。
- 融合：Linear + ReLU、普通 Conv + ReLU 和 3x3 multiplier=1 Depthwise Conv + ReLU 均使用固定 kernel ID，在寄存器写回前 clamp。
- 单核计算：Linear 使用 Cortex-A72 对应的 1x8/4x8 GEMM 汇编 FMA/预取微内核；NHWC 与 NCHW Conv
  均使用对应的 4x8 IGEMM 汇编流水，NCHW 通过可信 tile adapter 写回；ReLU、Add、Mul、BatchNorm
  （含 NHWC c8/2x）使用 AArch64 NEON；受支持的 Pooling 使用 NHWC 9p/4c NEON range kernel；其余
  形状和算子保留 reference。
- 并行：所有正式 range kernel复用 TEE-resident cursor/barrier；REE slot 每次 invocation 只进入 TEE 一次。

## 2026-10-12 Linear/NCHW Conv Cortex-A72 汇编回归

Linear 现在直接调用 XNNPACK Cortex-A72 dispatcher 对应的 1x8/4x8 GEMM prefetch 微内核，并用
min/max 参数保持 Linear+ReLU 的寄存器内融合。NCHW Conv 调用既有 4x8 IGEMM 汇编计算到可信
4x8 栈 tile，再转置散写到 channel-major 输出。Before/After 日志为
`fvp-logs/run-20261011-162430-190389` 和 `fvp-logs/run-20261011-235408-379946`。

001–004 的 DYNAMIC_DATA 分别下降 `4.08%/0.86%/14.29%/8.29%`，PARALLEL_4 分别下降
`3.28%/0.65%/13.67%/2.03%`。目标 TA 同时包含 1x8/4x8 GEMM 和 4x8 IGEMM 汇编符号；`166` 以
`dynamic_diff=parallel_diff=1.78814e-07` 通过。四模型全部通过，23 次 ModelImage 生命周期闭合，
双 UART 无 ConfInfer/TA 执行异常。针对性日志 `fvp-logs/run-20261012-000425-400331` 中，`99` 的
Linear/Linear+ReLU range-tail 最大绝对误差为 `2.98023e-08/5.96046e-08`，`111` 的 grouped NCHW
Conv/NHWC chain 最大绝对误差为 `2.38419e-07/1.43051e-06`，均通过。

## 2026-10-12 Conv+ReLU clamp 融合回归

planner 为满足相邻、唯一消费、同 partition 且非 graph output 条件的 Conv+ReLU 生成固定两层 unit，
并将中间 value 标记为 `ELIDED`。普通 IGEMM 使用 minmax 参数在写回前 clamp；Depthwise 9p8c 在
NEON accumulator 写回前 clamp。TEE 验证 fused kernel、层类型、value 引用与被消除指针；execute
setup 同步接受且仅接受这两个固定两层 kernel。

定向 `111` 的 grouped 与 depthwise 融合误差分别为 `1.19209e-07` 和 `0`；`166` 的
`dynamic_diff=parallel_diff=5.88596e-07`。Before/After 日志为
`fvp-logs/run-20261011-235408-379946` 和 `fvp-logs/run-20261012-011936-574119`。001–004 当前图均
没有直接 Conv→ReLU，因此端到端耗时只作为完整回归数据，不解释为该融合的性能收益。四模型均通过，
双 UART 无 ConfInfer/TA 执行异常。

## 2026-10-11 Depthwise 压缩行 indirection 回归

REE 与 TEE 现在共同使用 XNNPACK `reshape_dwconv` 的 `step_width/step_height` 容量和索引关系；
setup 按 output row 构建相互独立的压缩表段，compute 按 `batch x channel tile x output row` 领取任务并
在 tile 内遍历完整 output width。Before/After 日志为
`fvp-logs/run-20261011-154410-132752` 和 `fvp-logs/run-20261011-162430-190389`。

直接命中该路径的 002，其 DYNAMIC/P1/P2/P4 分别下降 `0.59%/0.63%/0.41%/0.44%`，对应总 tile 数
从 `7393/7552/7900` 降至 `5447/5594/5848`。`166` 的总 tile 数从 `1113` 降至 `945`，并以
`dynamic_diff=parallel_diff=7.7486e-07` 通过。001–004 全部通过，双 UART 无 ConfInfer/TA 执行异常，
23 次 ModelImage 生命周期完整闭合。

## 2026-10-11 NHWC Conv IGEMM 汇编微内核回归

NHWC Conv 现直接调用本地 XNNPACK 为 Cortex-A72 选择的
`f32-igemm 4x8 aarch64 neonfma cortex-a75 prfm` 微内核。现有 packed weights、indirection、
`a_offset`、zero 和 NHWC stride 与其 ABI 一致，不增加中间 buffer。目标 TA 的符号表和调用点反汇编
均确认该路径进入产物。该段记录当时的阶段状态；NCHW 输出随后在 2026-10-12 的回归中切换到同一汇编计算与可信 tile adapter。

Before/After 日志分别为 `fvp-logs/run-20261011-151939-88175` 和
`fvp-logs/run-20261011-154410-132752`。001–004 的 DYNAMIC_DATA 分别下降
`11.85%/7.65%/10.94%/9.97%`，PARALLEL_4 分别下降
`10.68%/6.84%/10.50%/4.63%`。After `166` 的
`dynamic_diff=parallel_diff=7.7486e-07`，四模型全部输出 `passed`；双 UART 无 ConfInfer/TA
panic、abort 或执行错误。

## 2026-10-11 BatchNorm prepare 预计算回归

BatchNorm 优化 kernel 现在只读取 TEE prepare 生成的 c8 `scale[8] + shift[8]`。NCHW 与 NHWC
执行入口共享同一份原地 packed weight storage；TEE 校验优化 unit 必须携带尺寸、region、unit 和
kernel config 完全匹配的 PREPARE transform。修改前/后日志分别为
`fvp-logs/run-20261011-144532-35431` 和 `fvp-logs/run-20261011-151939-88175`。

002 的 DYNAMIC/P1/P2/P4 分别下降 `3.62%/3.42%/7.36%/11.07%`，004 分别下降
`1.97%/1.96%/2.91%/4.50%`；001/003 处于单次样本波动范围。`166` 的
`dynamic_diff=parallel_diff=5.06639e-07`，四模型全部通过。

## 2026-10-11 NHWC 完整链回归

GAP-01 已完成。planner 只从 packed Conv 出发，在唯一消费、同 partition、内部 FP32 4D value
条件下向后遍历可选 BatchNorm/ReLU，并且只有最终到达 packed Conv 或受支持 Pooling 时才提交整条
NHWC 生命周期。ReLU 继续使用与布局无关的连续 NEON kernel；BatchNorm 使用固定 kernel
`BATCHNORM2D_FP32_NHWC_NEON_2X8`；TEE prepare 从受保护参数预计算并打包 scale/shift，execute
直接读取 packed 参数并按完整 NHW row 执行 c8/2x 向量乘加。TEE 重新验证生产者、唯一消费者、
链路闭合、layout、shape、range 和 tile。

修改前日志为 `fvp-logs/run-20261010-223431-456072`，修改后日志为
`fvp-logs/run-20261011-000359-510923`。四模型优化 Image 的 compute 数从
`40/178/108/674` 降为 `35/144/100/615`；001、002、004 的优化 Image 分别从
`4,935,680/10,002,432/45,490,176` bytes 降为
`4,739,072/9,850,880/45,481,984` bytes，003 因峰值 scratch 由其他路径决定而保持
`28,483,584` bytes。四模型的 DYNAMIC_DATA 分别下降
`3.19%/6.42%/0.75%/0.37%`，PARALLEL_4 分别下降
`5.98%/5.90%/1.48%/2.47%`。

`166` 以 `dynamic_diff=parallel_diff=1.3411e-07` 通过；四模型全部输出 `passed`。修改后
P4 最大相对误差依次为 `3.68418e-07`、`7.13162e-07`、`6.39589e-07` 和 `0`。双 UART
没有 ConfInfer/TA panic、abort 或执行错误，保护区、worker 和 session 生命周期闭合。

## 2026-10-08 FVP 回归

2026-10-09 的 ModelImage v1.25 归一化回归日志为
`fvp-logs/run-20261009-150330-1134650`。`confinfer_demo 166` 同时覆盖 GroupNorm 与
LayerNorm 的完整 reduction row 路径，`dynamic_diff=parallel_diff=1.78814e-07`，并输出
`mixed operator regression passed`。并行执行、unload 和 TrustSpan 生命周期闭合；双 UART 未发现
TA panic、abort 或执行错误。

同一 v1.25 源码的后续性能基线日志为 `fvp-logs/run-20261009-151054-1156288`。
`confinfer_demo 177` 的 DYNAMIC_DATA、PARALLEL_1/2/4 execute mean 分别为
`177.475/178.006/127.980/115.869 ms`；2/4 slots 相对 DYNAMIC_DATA 分别为
`1.387x/1.532x`，全部优化 profile 的 `max_abs_diff=1.80486e-35`。

ModelImage v1.26 的 Adaptive Pool 固定窗口子集回归日志为
`fvp-logs/run-20261009-151820-1180022`。`166` 同时覆盖 AdaptiveAvgPool2d 与
AdaptiveMaxPool2d，`dynamic_diff=parallel_diff=1.14739e-06`，并输出
`mixed operator regression passed`。同一镜像的 `177` 结果如下：

| Profile | Mean | P50 | P95 | 相对 DYNAMIC_DATA |
| --- | ---: | ---: | ---: | ---: |
| DYNAMIC_DATA | 178.151 ms | 178.138 ms | 178.183 ms | 1.000x |
| PARALLEL_1 | 178.648 ms | 178.655 ms | 178.668 ms | 0.997x |
| PARALLEL_2 | 135.998 ms | 120.107 ms | 166.711 ms | 1.310x |
| PARALLEL_4 | 134.548 ms | 132.970 ms | 156.335 ms | 1.324x |

全部优化 profile 的 `max_abs_diff=1.80486e-35`，阶段基线通过。P2/P4 三次采样的跨度明显大于
v1.25，本轮只记录整体结果，不据此归因到单个算子。双 UART 未发现 ConfInfer/TA panic、abort
或执行错误；所有 ModelImage 均完成解除保护、释放和 session 关闭。

ModelImage v1.27 排除了没有收益的 1x1 Adaptive Pool 专用路径。修改前日志
`run-20261009-161527-1231993`，修改后日志 `run-20261009-161936-1253069`。`177` 的
compute 数由 33 恢复为 31，P2/P4 tile 由 1640/1673 恢复为 1615/1648；DYNAMIC_DATA
为 `178.153 -> 178.221 ms`，P2 为 `135.997 -> 127.961 ms`。P4 为
`104.799 -> 117.317 ms`，但两轮三次样本均高度离散，不作为该路径的性能归因。After `166`
的 `dynamic_diff=parallel_diff=3.94881e-07`，After `177` 的全部优化 profile
`max_abs_diff=2.53124e-10`，两项均通过。

固定启动配置下执行加入 depthwise Conv，以及带 padding、include/exclude-pad
语义的专用 NHWC Pooling 后的 `confinfer_demo 166`：

- `dynamic_diff=1.2666e-07`
- `parallel_diff=1.2666e-07`
- `mixed operator regression passed`
- 同一模型覆盖普通 Conv、depthwise Conv、BatchNorm、ReLU、MaxPool 和 AvgPool
- Pooling 分区为 `3 layers / 9 computes / 246 tiles`，两个 slots 分别领取 `127/119` tiles

同一启动实例执行 `confinfer_demo 177`，三次正式采样的 execute mean 为：

| Profile | Mean | 相对 DYNAMIC_DATA |
| --- | ---: | ---: |
| REFERENCE | 3578.775 ms | 0.050x |
| DYNAMIC_DATA | 179.946 ms | 1.000x |
| PARALLEL_1 | 180.476 ms | 0.997x |
| PARALLEL_2 | 121.314 ms | 1.483x |
| PARALLEL_4 | 123.900 ms | 1.452x |

全部优化 profile 均为 `max_abs_diff=0`，测试输出 `stage 6.0 baseline passed`。双 UART 未发现
ConfInfer/TA panic、abort 或执行错误；启动期设备树 timer/GPIO 提示为平台既有非致命信息。
最新清理回归日志：`fvp-logs/run-20261008-145427-82517`。该轮 `166` 的
`dynamic_diff=parallel_diff=1.78814e-07`；`177` 的 DYNAMIC/PARALLEL_1/2/4 execute mean
分别为 `189.141/189.610/129.332/107.698 ms`，全部 `max_abs_diff=0`。

Add/Mul 正式路径回归日志：`fvp-logs/run-20261008-165341-215517`。更新后的测试 `166`
明确包含 `mul,add`，`dynamic_diff=parallel_diff=1.04308e-07`，并输出
`mixed operator regression passed`。Add 仅在 `alpha=1` 时选择 XNNPACK vadd 路径，其他
alpha 保留 reference 语义；Mul 使用 XNNPACK f32-vmul NEON u8 range 路径。

本轮证明横向算子可以组合进入可信 range 调度。DWConv 和受支持的 Pooling 已进入各自的
专用 NEON 路径；通用 grouped IGEMM、带 padding Pooling 等回退路径不等同于这些专用 kernel。

Conv→Pooling NHWC 直连回归日志：`fvp-logs/run-20261008-213747-529148`。`166` 的
`dynamic_diff=parallel_diff=1.19209e-07`，并输出 `mixed operator regression passed`。
该轮修复了 execute transform 使用已解析 value 指针后再次叠加 region-relative offset 的问题；
VALUE 来源以 `input->data.ptr` 为基址时执行偏移固定为 0，scratch region 仍使用协议偏移。

同一镜像下 `177` 的三次正式采样结果为：

| Profile | Mean | 相对 DYNAMIC_DATA |
| --- | ---: | ---: |
| REFERENCE | 3578.394 ms | 0.050x |
| DYNAMIC_DATA | 179.995 ms | 1.000x |
| PARALLEL_1 | 180.424 ms | 0.998x |
| PARALLEL_2 | 125.311 ms | 1.436x |
| PARALLEL_4 | 132.056 ms | 1.363x |

全部优化 profile 均为 `max_abs_diff=0`。FVP 上 2 slots 本轮优于 4 slots；这反映模拟器线程
调度和安全世界并发开销，不据此推断真实硬件的最优 slot 数。

Pooling 6-channel tail 回归继续使用测试 `166`：普通/Depthwise Conv 主干保持已验证的 8 通道，
Pooling 分支通过 Conv 投影到 6 通道，因此同时覆盖 4c 主循环和 2-channel tail。REFERENCE、
DYNAMIC_DATA、PARALLEL 的最终输出最大差值为 `9.68575e-08`，最终组合日志为
`fvp-logs/run-20261008-215327-571383`。

曾在同一固定 FVP 配置下消融“cursor 每次领取 4 个连续 tile”。结果 PARALLEL_2/4 分别退化到
`202.688/190.465 ms`，因此该实验未保留。原因是各 tile 实际成本并不完全相同，批量领取降低动态
负载均衡能力；当前正式实现继续按 XNNPACK threadpool 思路逐 tile 动态领取。

### Atomic cursor claim 消融

`CONFINFER_PARALLEL_CURSOR_CLAIM_TILES` 允许编译期配置每次原子领取的连续 tile 数。固定 FVP
配置、同一 `confinfer_demo 177` 模型和三次正式采样结果如下：

| Claim | PARALLEL_2 mean / P50 / P95 | PARALLEL_4 mean / P50 / P95 | 数值 |
| ---: | ---: | ---: | --- |
| 1 | 131.998 / 135.994 / 135.999 ms | 116.027 / 115.966 / 127.070 ms | 全部 diff=0 |
| 2 | 182.737 / 180.222 / 187.213 ms | 152.105 / 156.752 / 159.015 ms | 全部 diff=0 |
| 4 | 202.688 / 204.220 / 211.088 ms | 190.465 / 199.067 / 200.235 ms | 全部 diff=0 |

对应日志分别为 `fvp-logs/run-20261008-220738-594549`、
`fvp-logs/run-20261008-221239-614031` 和 `fvp-logs/run-20261008-214801-551730`。
claim 增大减少了 cursor 原子操作，但降低了不同成本 tile 之间的动态均衡能力；在当前模型与 FVP
上负收益显著，因此正式默认值保持 `1`。

### Sigmoid FP32 专用路径

正式路径依据本地 XNNPACK 固定版本的
`src/configs/unary-elementwise-config.c`、
`src/f32-vsigmoid/gen/f32-vsigmoid-neonfma-rr1-lut64-p2-nr2recps-u16.c` 和
`src/tables/exp2minus-k-over-64.c`。REE 对连续、同 shape 的 FP32 Sigmoid 选择固定 u16
kernel；TEE 使用相同 LUT64、二阶多项式和两次 reciprocal refinement，并保留 vector/tail
边界。Image 不增加 workspace 或开放式参数。

固定 FVP 配置回归日志：`fvp-logs/run-20261008-224217-644056`。

- `confinfer_demo 166`：`dynamic_diff=parallel_diff=5.58794e-08`，综合算子回归通过。
- `confinfer_demo 177`：所有优化 profile 的 `max_abs_diff=7.30211e-10`，阶段基线通过。

| Profile | Mean | 相对 DYNAMIC_DATA |
| --- | ---: | ---: |
| DYNAMIC_DATA | 180.002 ms | 1.000x |
| PARALLEL_1 | 180.512 ms | 0.997x |
| PARALLEL_2 | 133.373 ms | 1.350x |
| PARALLEL_4 | 126.607 ms | 1.422x |

本轮 secure UART 未出现 panic、abort 或 TA 执行错误。普通世界唯一的 `Initialization failed`
来自 FVP 既有的 `jitterentropy` 平台提示，与 ConfInfer 执行无关。

### Softmax FP32 专用路径

正式路径依据本地 XNNPACK 固定版本的 `src/operators/softmax-nc.c`、
`src/operator-run.c:xnn_compute_floating_point_softmax`、`src/configs/rmax-config.c`、
`src/configs/raddstoreexpminusmax-config.c` 和 `src/configs/vmul-config.c`。REE 只为连续 FP32
tensor 的末轴 Softmax 选择该 kernel；每个 range tile 独占一个完整 row，并在 TEE 内依次完成
row max、LUT64/P2 exp-minus-max 求和和 reciprocal scale。其他 axis 保留 reference 路径。

固定 FVP 配置回归日志：`fvp-logs/run-20261008-230931-672714`。

- `confinfer_demo 166`：`dynamic_diff=parallel_diff=8.19564e-08`，综合算子回归通过。
- `confinfer_demo 177`：所有优化 profile 的 `max_abs_diff=4.70235e-13`，阶段基线通过。

| Profile | Mean | 相对 DYNAMIC_DATA |
| --- | ---: | ---: |
| DYNAMIC_DATA | 177.249 ms | 1.000x |
| PARALLEL_1 | 177.770 ms | 0.997x |
| PARALLEL_2 | 128.022 ms | 1.385x |
| PARALLEL_4 | 111.955 ms | 1.583x |

该结果仅作为 FVP 正确性和调度趋势数据；最终硬件加速比仍需在真实多核平台确认。

### BiasAdd FP32 广播路径

正式路径依据本地 XNNPACK 的 `src/operators/binary-elementwise-nd.c`、
`src/configs/binary-elementwise-config.c`、`xnn_f32_vadd_ukernel__neon_u8` 和
`xnn_f32_vaddc_ukernel__neon_u8`。末轴连续 bias 使用向量对向量加法；其他 axis 按连续 inner
区间使用向量对标量广播加法。TEE 从可信参数区读取 bias，Image 不增加 workspace。

固定 FVP 配置回归日志：`fvp-logs/run-20261008-233117-713765`。

- `confinfer_demo 166`：`dynamic_diff=parallel_diff=2.01166e-07`，综合算子回归通过。
- `confinfer_demo 177`：全部优化 profile 的 `max_abs_diff=1.80486e-35`，阶段基线通过。

| Profile | Mean | 相对 DYNAMIC_DATA |
| --- | ---: | ---: |
| DYNAMIC_DATA | 177.249 ms | 1.000x |
| PARALLEL_1 | 177.737 ms | 0.997x |
| PARALLEL_2 | 126.665 ms | 1.399x |
| PARALLEL_4 | 117.158 ms | 1.513x |

### MatMul FP32 动态 RHS 路径

MatMul 现按 XNNPACK batch-matrix-multiply 的动态 RHS 组织执行：TEE invocation 内先将每个
`K x N` 右矩阵按 GIO x8 打包为 `bias[8]=0 + K * weight[8]`，barrier 后再按
`batch x N x M` 范围运行 4x8 NEON FMA GEMM。REE 只规划公开 shape、scratch 容量和 range，
不接触矩阵明文；同 rank、batch 维完全相等的现有 ConfInfer MatMul 语义是 XNNPACK 广播
batch 语义的受支持子集。

固定 FVP 配置回归日志：`fvp-logs/run-20261009-110354-997787`。

- `confinfer_demo 166`：`dynamic_diff=parallel_diff=2.16067e-07`，综合算子回归通过。
- `confinfer_demo 177`：全部优化 profile 的 `max_abs_diff=1.80486e-35`，阶段基线通过。

| Profile | Mean | 相对 DYNAMIC_DATA |
| --- | ---: | ---: |
| DYNAMIC_DATA | 177.339 ms | 1.000x |
| PARALLEL_1 | 177.828 ms | 0.997x |
| PARALLEL_2 | 145.333 ms | 1.220x |
| PARALLEL_4 | 130.511 ms | 1.359x |

### 同执行域分支与汇合合并

分区器现在默认将同一 execution domain 内的残差分支与 Concat 汇合保留在一个 backend runtime
partition 中。该组织对应 XNNPACK subgraph runtime 按拓扑执行 operators 并复用同一 threadpool；
ConfInfer 仍由 ModelImage 显式描述全部输入、输出、中间 value、execution units 和 range，TEE
继续逐项校验 region 与 kernel 约束。跨 execution domain 或显式容量限制仍会创建边界。

固定 FVP Before/After 日志分别为 `fvp-logs/run-20261010-183256-311648` 和
`fvp-logs/run-20261010-185649-356100`。`166` 的 TEE partitions 从 7 个降为 1 个，总 partitions
从 9 个降为 3 个，优化 Image 从 335,872 bytes 降为 245,760 bytes，数值差为
`3.35276e-07`。003 的 DYNAMIC/P1/P2/P4 分别下降 `29.38%/13.00%/25.26%/41.46%`；004
分别下降 `21.72%/22.48%/40.20%/55.70%`。001/002 的变化均在 `0.32%` 内。四模型数值、保护区
释放和 TA session 生命周期全部通过。
