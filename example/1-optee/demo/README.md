# 1-optee Demo

## 目标

这个目录用于生成一个最小 REE 侧测试程序：

- 构建 `CI-CA` 的 aarch64 版本 `libConfInfer.so`
- 通过 `ENABLE_TEE_BRIDGE=1` 自动挂载 TEE bridge
- 生成可放入 rootfs 的可执行文件

当前测试程序包含基础网络测试、Conv2d oracle 测试和阶段 5.0 平台测试。
现场运行时只需要输入数字参数：

```text
11  完整网络性能 benchmark
22  Conv2d reference/dynamic data 数值 oracle 测试
33  Conv2d 几何参数篡改拒绝测试
44  连续 Conv2d 的 NHWC 中间数据复用测试
55  阶段 5.0 TrustSpan 平台生命周期测试
66  controller/worker 并发销毁回收测试
77  ModelImage v1.21 两段布局与 FREEZE_LAYOUT 回归
88  ModelImage v1.21 compute range/tile 与 TEE 拒绝测试
99  Linear/Linear+ReLU compute-range 顺序数值测试
111 Conv SETUP/IGEMM compute-range 顺序数值测试
122 TEE-resident range/tile 双 slot 数值测试
133 阶段 5.5.3 并行 Linear/Conv/setup/NHWC 数值回归
144 阶段 5.6 8/32/64/96/128 MiB 连续 ModelImage 容量回归
155 阶段 5.7 可配置 1/2/4 execution slots 数值与调度基线
166 当前已实现算子的综合模型 REFERENCE/DYNAMIC_DATA/PARALLEL 回归
177 阶段 6.0 约 103 万参数中型模型与 1/2/4 slots 性能基线
```

ModelImage 当前格式为 `1.21`，所有 profile 都使用页分离的 static/runtime 两段布局。动态 profile
使用带 `kind/transform_id`、完整 compute domain 和 tile shape 的 compute-range descriptor。
阶段 5.1/5.2 最终二进制已经在 FVP 中通过 `77`、`88`、`99`、`111` 以及回归入口
`11`、`22`、`33`、`44`；关闭已知不稳定的 `concurrent_destroy` 后，阶段 5.0 入口 `55`
也已通过。
TrustSpan prepare 成功时 secure log
应出现 `froze shared layout`，用于确认 static 已在 packing 后降为只读。`55`/`66` 仍是阶段 5.0
平台 probe，不构造 ModelImage，也不验证新的两段 Image 布局。

`144` 使用独立的容量 lifecycle probe。每个大小先通过 coherent DMA/CMA 分配并在 REE 映射中
触碰首尾页，解除 REE 映射后再执行 secure create/protect、等分的 page-aligned static/runtime
freeze、worker attach/detach、release/unprotect/free。128 MiB 会重复执行一次，并检查超过
128 MiB、非页对齐 region 和错误两段总量均被拒绝。最终出现
`[capacity] stage 5.6 capacity baseline passed` 才表示本轮容量矩阵通过。

`88` 验证 v1.21 compute-range 契约。Conv 的 NCHW-to-NHWC、indirection 和计算分别形成有序
compute phase；TEE prepare 验证 domain、tile shape、execution unit 归属和 runtime region 范围，
并拒绝重叠 storage、越界 domain 与错误 compute 顺序。

`99` 顺序遍历 Image COMPUTE range。每个 range 按 `(N,M)` tile 调用
同一个 `MR=4、NR=8` packed kernel；测试分别比较无 bias Linear 和融合
Linear+ReLU 与 reference 的结果，覆盖非零 N/M 起点以及两个维度的尾块。当前 FVP 验证中两个
case 均得到 `max_abs_diff=0`，随后执行的 `11` 回归也通过。

`111` 同样不启动 worker，而是顺序执行 Conv compute phases。NCHW-to-NHWC range 以完整 batch
为 tile，共享 spatial indirection range 以 `MR-aligned M` 为 tile，IGEMM 使用
`(batch, group, N, M)` domain。首个 oracle 使用 batch=2、groups=2、每组 N=10、
M=35，并以 280 个输入元素触发第二段 NCHW 转换，覆盖非零 begin、batch/group 与 MR/NR 尾块；
随后复用 `44` 的连续 Conv 网络检查 NHWC 输出路径。
其中 M=35 的最后一个 indirection tile 在物理上写满 `MR=4` 行、逻辑上只处理剩余 3 个像素；
TA 必须验证完整物理范围，再把逻辑范围裁剪到 output pixels。该尾块校验已在
2026-09-24 修正并重新打包，最终二进制的 `111` 已在 FVP 中通过。

当前并行路径采用 TEE-resident compute-range 调度。REE pool 为每个 slot 保留独立 TEEC session，
一次推理中每个 slot 只调用一次；进入 TEE 后，slot 在 compute phase barrier 上同步并原子领取 tile。
controller 不返回 REE 分发 tile，也不存在 REE task identity、generation 或 ready queue。入口 `122`
将并行输出与 reference 比较，并输出 compute/tile 数、各 slot tile 数和单次 TEEC 时间。

其中基础性能测试使用如下 8 层网络：

1. 前 4 层保持在 `REE`
2. 后 4 层标记为 `TEE`
3. `network.prepare()` 后检查分区结果是否为 `REE + TEE`
4. `network.run()` 时走 `CI-CA -> TEE bridge -> CI-TA protocol`
5. 当前重点是验证通信链路、执行分区、数值路径和平台生命周期

## 构建

修改 `CI-CA` 后，先在仓库根目录完成一次显式交叉构建并部署共享库：

```bash
cmake -S CI/ConfInfer/CI-CA -B /tmp/confinfer_ci_ca_build_optee \
  -DCONFINFER_USE_BUILDROOT_AARCH64=ON \
  -DENABLE_TEE_BRIDGE=1 -DTRUSTSPAN=1 -DLOGCPP_EXT=0 -DRELEASE=0 \
  -DCONFINFER_DEPLOY_LIB_DIR="$PWD/out-br/target/usr/lib"
cmake --build /tmp/confinfer_ci_ca_build_optee -j4
```

再构建并部署 demo：

```bash
make -C CI/ConfInfer/example/1-optee/demo
```

构建产物：

- `.codex_build/1-optee-demo/confinfer_demo`

## 依赖

- Buildroot aarch64 toolchain
- `libteec.so`
- `/tmp/confinfer_ci_ca_build_optee/libConfInfer.so`

## 说明

- `make` 时会先执行 `CI/ConfInfer/CI-TA/scripts/sync_to_optee_examples.sh`
- `make` 会同步 CI-TA 并重新编译 demo；它只检查目标 rootfs 中是否已有 `libConfInfer.so`，不会代替
  上述 CI-CA 交叉构建。修改 header 中的 inline 默认值后尤其不能复用旧库。
- 性能测试前除检查源码和时间戳外，还必须用分区数、kernel/layout 日志、Image 结构或产物反汇编
  确认新增机制已经实际命中；未命中的批次不得作为 After 数据。
- 由于 `CI/ConfInfer/example/1-optee/demo` 在当前环境下映射到外部源码目录，实际编译产物放在仓库根目录的 `.codex_build/1-optee-demo/`
