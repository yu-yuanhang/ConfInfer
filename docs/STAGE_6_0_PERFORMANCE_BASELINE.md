# ConfInfer 阶段 6.0 性能基线

## ModelImage v1.29：Flatten/Dropout 推理别名视图

- 日期：2026-10-09。
- Before 日志：`fvp-logs/run-20261009-163722-1318964/{normal-world,secure-world}.log`。
- After 日志：`fvp-logs/run-20261009-164427-1342806/{normal-world,secure-world}.log`。
- 修改：Flatten 和推理态 Dropout 的输出复用输入 runtime slice；TEE 对单输入/单输出、native layout、dtype、元素数、字节数和相同 offset 重新校验，执行阶段不再复制张量。

| Profile | Before mean | After mean | 绝对变化 | 百分比 |
|---|---:|---:|---:|---:|
| REFERENCE | 3578.497 ms | 3578.488 ms | -0.009 ms | -0.000% |
| DYNAMIC_DATA | 178.237 ms | 177.594 ms | **-0.643 ms** | **-0.361%** |
| PARALLEL_1 | 178.720 ms | 178.065 ms | **-0.655 ms** | **-0.367%** |
| PARALLEL_2 | 126.548 ms | 125.334 ms | **-1.214 ms** | **-0.959%** |
| PARALLEL_4 | 128.087 ms | 118.557 ms | -9.530 ms | -7.440% |

After `166` 的 DYNAMIC/PARALLEL 最大误差均为 `2.6077e-06`，综合算子回归通过；优化
Image 从 `339968` 降到 `335872` bytes。`177` 的优化 Image 从 `5218304` 降到
`5206016` bytes，全部优化 profile 的最大误差为 `1.80486e-35`，阶段基线通过。P4 仍有明显
FVP 样本波动，因此只将 DYNAMIC_DATA/PARALLEL_1 的约 0.36% 改善视为稳定方向。

## ModelImage v1.28：Concat x32 Copy-NC

- Before 日志：`fvp-logs/run-20261009-162548-1274172/{normal-world,secure-world}.log`。
- After 日志：`fvp-logs/run-20261009-163722-1318964/{normal-world,secure-world}.log`。
- 修改：Concat 按 XNNPACK concatenate dispatcher 的 Copy-NC 分解，在可信侧按 outer row 和 axis offset 复制各输入。

| Profile | Before mean | After mean |
|---|---:|---:|
| REFERENCE | 3578.650 ms | 3578.497 ms |
| DYNAMIC_DATA | 178.182 ms | 178.237 ms |
| PARALLEL_1 | 178.707 ms | 178.720 ms |
| PARALLEL_2 | 134.665 ms | 126.548 ms |
| PARALLEL_4 | 114.590 ms | 128.087 ms |

After `166` 的 DYNAMIC/PARALLEL 最大误差均为 `6.07222e-07`；After `177` 全部优化
profile 的最大误差为 `1.80486e-35`。`177` 不含 Concat，P2/P4 差异只记录为 FVP 调度波动。

## ModelImage v1.27：排除 1x1 Adaptive Pool

- 日期：2026-10-09。
- Before 日志：`fvp-logs/run-20261009-161527-1231993/{normal-world,secure-world}.log`。
- After 日志：`fvp-logs/run-20261009-161936-1253069/{normal-world,secure-world}.log`。
- 修改：Adaptive Pool 固定窗口专用路径要求窗口元素数大于 1；`4x4 -> 4x4` 等恒等几何回退 reference，避免 NCHW-to-NHWC、indirection 和额外 compute/barrier。

| Profile | Before mean | After mean | 绝对变化 | 百分比 |
|---|---:|---:|---:|---:|
| REFERENCE | 3578.510 ms | 3578.529 ms | +0.019 ms | +0.001% |
| DYNAMIC_DATA | 178.153 ms | 178.221 ms | +0.069 ms | +0.039% |
| PARALLEL_1 | 178.652 ms | 178.702 ms | +0.049 ms | +0.028% |
| PARALLEL_2 | 135.997 ms | 127.961 ms | **-8.036 ms** | **-5.909%** |
| PARALLEL_4 | 104.799 ms | 117.317 ms | +12.518 ms | +11.944% |

After 的并行计划由 `33 computes` 恢复为 `31 computes`；P2/P4 tile 分别由 `1640/1673`
恢复为 `1615/1648`。DYNAMIC_DATA 和 PARALLEL_1 的变化小于 0.04%，可视为持平；P2 明确恢复。
P4 的 Before 三次样本为约 `90.9/107.5/116.0 ms`，After 为约
`104.2/112.0/135.8 ms`，两轮离散度均高，因此不把 P4 单轮均值变化归因于该路径。

After 的 `166` 得到 `dynamic_diff=parallel_diff=3.94881e-07` 并通过；`177` 全部优化
profile 的 `max_abs_diff=2.53124e-10`，阶段基线通过。双 UART 除平台既有 jitterentropy
初始化提示外无 panic、abort 或 ConfInfer/TA 错误，保护内存和 session 生命周期闭合。

## ModelImage v1.26 Adaptive Pool 固定窗口子集

- 日期：2026-10-09。
- 日志：`fvp-logs/run-20261009-151820-1180022/{normal-world,secure-world}.log`。
- 变更：AdaptiveAvgPool2d 与 AdaptiveMaxPool2d 在输入空间维可整除输出空间维、窗口元素不超过 9 时，映射到可信 NHWC indirection + 9p4c Pooling 路径。
- 测试条件：入口 `177`、1,031,008 个 FP32 参数、`2x3x16x16` 输入、预热 1 次、正式采样 3 次。

| Profile | Prepare (ms) | Mean (ms) | P50 (ms) | P95 (ms) | 相对 DYNAMIC_DATA | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|---:|
| REFERENCE | 546.919 | 3578.512 | 3578.495 | 3578.544 | 20.087x slower | - |
| DYNAMIC_DATA | 381.372 | 178.151 | 178.138 | 178.183 | 1.000x | `1.80486e-35` |
| PARALLEL_1 | 377.540 | 178.648 | 178.655 | 178.668 | 1.003x slower | `1.80486e-35` |
| PARALLEL_2 | 774.477 | 135.998 | 120.107 | 166.711 | **1.310x faster** | `1.80486e-35` |
| PARALLEL_4 | 1598.610 | 134.548 | 132.970 | 156.335 | **1.324x faster** | `1.80486e-35` |

测试输出 `stage 6.0 baseline passed`。同一轮 `166` 为
`dynamic_diff=parallel_diff=1.14739e-06` 并通过综合算子回归。P2/P4 样本波动明显，尤其 P4
的正式样本范围为 `111.743–158.932 ms`；DYNAMIC_DATA 相对 v1.25 仅增加约 0.38%，因此本轮
并行均值只作为同口径实测记录。双 UART 无 ConfInfer/TA 异常，保护内存和 session 生命周期闭合。

## ModelImage v1.25 归一化路径后续基线

- 日期：2026-10-09。
- 日志：`fvp-logs/run-20261009-151054-1156288/{normal-world,secure-world}.log`。
- 变更：LayerNorm 与 GroupNorm 接入完整 reduction row 的 NEON `rsum/rsum2 + affine` 路径。
- 测试条件保持不变：入口 `177`、1,031,008 个 FP32 参数、`2x3x16x16` 输入、预热 1 次、正式采样 3 次。

| Profile | Prepare (ms) | Mean (ms) | P50 (ms) | P95 (ms) | 相对 DYNAMIC_DATA | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|---:|
| REFERENCE | 635.855 | 3578.672 | 3578.688 | 3578.717 | 20.16x slower | - |
| DYNAMIC_DATA | 392.631 | 177.475 | 177.470 | 177.530 | 1.00x | `1.80486e-35` |
| PARALLEL_1 | 383.500 | 178.006 | 178.018 | 178.038 | 1.003x slower | `1.80486e-35` |
| PARALLEL_2 | 768.350 | 127.980 | 127.752 | 131.477 | **1.387x faster** | `1.80486e-35` |
| PARALLEL_4 | 1623.010 | 115.869 | 115.288 | 126.489 | **1.532x faster** | `1.80486e-35` |

测试输出 `stage 6.0 baseline passed`。双 UART 未发现 ConfInfer/TA panic、abort 或执行错误；
所有 ModelImage 均完成 unprotect、释放和 session 生命周期。该轮作为 v1.25 后续源码修改的直接比较基线。

从本轮开始，每次加速源码更新至少复跑现有 `166` 综合数值/并行回归和 `177` 中型模型性能基线。
新增算子不单独建立消融 profile；性能影响使用相同模型、输入、TA 编译条件、预热和采样次数与前一轮比较。

下一轮开始采用修改前后双测：源码修改前先运行 `177` 形成 Before 表，源码修改后运行 `166 + 177`
形成数值回归和 After 表。报告直接并列展示两个 Profile 表，并计算每项 mean 的绝对变化和百分比。
修改前测试必须使用当轮即将修改的工作树重新构建和启动，历史日志只能用于趋势参考，不能替代 Before 测量。

## 测试条件

- 日期：2026-10-08。
- 日志：`fvp-logs/run-20261008-145427-82517/{normal-world,secure-world}.log`。
- 入口：`./confinfer_demo 177`。
- 平台：FVP Base RevC，8 个 REE 在线 CPU，TEE 最多 4 个 execution slots。
- 模型：20 层综合 CNN，1,031,008 个 FP32 参数（3.933 MiB），输入 `2x3x16x16`。
- 采样：每个 profile 预热 1 次，正式测量 3 次。

FVP 数据用于比较软件路径和协议开销，不代表真实硬件的绝对性能。

## 结果

| Profile | Prepare (ms) | Mean (ms) | P50 (ms) | P95 (ms) | 相对 DYNAMIC_DATA | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|---:|
| REFERENCE | 531.706 | 3578.423 | 3578.435 | 3578.456 | 18.92x | - |
| DYNAMIC_DATA | 389.805 | 189.141 | 189.108 | 189.203 | 1.00x | 0 |
| PARALLEL_1 | 375.280 | 189.610 | 189.620 | 189.645 | 1.002x slower | 0 |
| PARALLEL_2 | 750.547 | 129.332 | 128.116 | 135.083 | **1.462x faster** | 0 |
| PARALLEL_4 | 1565.710 | 107.698 | 107.620 | 108.003 | **1.756x faster** | 0 |

测试最终输出 `[medium-perf] stage 6.0 baseline passed`，所有优化 profile 与 REFERENCE 完全一致。

## 当前并行语义

当前路径不再由 REE 逐 task 调用 TEE。每次 inference 中，每个 execution slot 只进入 TEE 一次；
27 个 compute phase 和约 1500 个 tile 都由 TEE 内的 barrier 与原子 tile cursor 协调。
每个 slot 本地累计完成数量，执行热路径不再为统计信息逐 tile 更新共享原子变量；cursor、barrier、
failure 和生命周期状态分别占用 cache line。

| Slots | Mean (ms) | 相对 1 slot | 典型 tile 分布 |
|---:|---:|---:|---|
| 1 | 189.610 | 1.00x | 1539 |
| 2 | 129.332 | 1.47x | 约 766 / 784 |
| 4 | 107.698 | 1.76x | 每 slot 约 386-412 |

tile 总数随 slots 略有变化，是因为每个 compute range 的 tile shape 会按并行 profile 规划，
不是重复执行。各 slot 的 tile 计数和重叠的单次 TEEC 时间证明了真实并发，而非单核顺序模拟。

## 结论

1. TEE-resident range/tile 重构已消除旧实现约 1500 次跨世界 task 调用的主要开销。
2. `PARALLEL_1` 与 `DYNAMIC_DATA` 仅相差 0.27%，说明并行框架的单 slot 热路径已接近动态单核路径。
3. `PARALLEL_4` 比 `DYNAMIC_DATA` 快约 43.0%，比 `PARALLEL_1` 快约 43.2%，当前最佳；
   不同 FVP 运行间波动较大，不能把该比例外推为硬件加速比。
4. `PARALLEL_2` 比 `DYNAMIC_DATA` 快约 31.6%；cache-line 分离和移除逐 tile 统计原子后，
   两个并行规模均出现明确收益，但仍不能把 FVP 比例直接外推到真实硬件。
5. prepare 成本随 slots 增长，主要来自额外 session/worker attach；它不在单次 execute 计时内，但短生命周期模型会受影响。
6. 下一步应在真实目标模型和硬件上分别测量 compute phase，优化 tile shape、barrier 数量和热点算子，而不是恢复 REE task 调度。
