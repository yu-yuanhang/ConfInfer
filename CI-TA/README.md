# CI-TA

## 结构定位

`CI-TA` 是 ConfInfer 的 TEE 相关源码主目录。

当前唯一源码修改入口固定为：

`/home/yyh/2.Programs/2.workplace/optee_qemuv8/optee_doc-3.22.0/CI/ConfInfer/CI-TA`

这里是唯一的源码修改入口，后续所有代码修改都应先落在这里。

当前按两种构建环境组织：

1. 本地独立交叉编译
   - 位置：当前目录
   - 目标：先在主机上编 `host` 静态库、后续再补本地实验构建链
2. OP-TEE example 工程编译
   - 位置：`/home/yyh/2.Programs/2.workplace/optee_qemuv8/optee_doc-3.22.0/optee_examples/CI-TA`
   - 目标：接入 OP-TEE 自己的 example 构建流程

## 目录说明

- `host/`
  - REE 侧 TEE client 代码
  - 产出 `libconfinfer_host.a`
- `ta/`
  - TEE 侧 TA 源码
  - `ta/include/confinfer_protocol.h` 是当前 CA/TA 共享协议头
- `toolchains/`
  - 本地独立交叉编译所需工具链说明和环境脚本
- `scripts/`
  - 构建脚本和同步脚本

## 当前原则

- 这里不保留无关模板文件
- 这里不保留 Android / CMake 兼容文件
- 这里尽量不保留生成产物
- 这里是源码主仓，`optee_examples/CI-TA` 不直接手工修改，由脚本同步

## 当前协议层状态

- ModelImage prepare、TrustSpan 映射/冻结、partition execute 和 unload 已接入真实 TA runtime/backend。
- ModelImage v1.21 只描述 execution unit、compute range 和 tile shape，不携带 REE 可投递的 task DAG。
- `ta/include/confinfer_ta_config.h` 中的
  `CONFINFER_PARALLEL_CURSOR_CLAIM_TILES` 控制一次原子 cursor 领取的连续 tile 数；默认 `1`，
  保持细粒度动态均衡。可在性能消融构建中改为 `4` 等值，但并行执行不能关闭 cursor 的原子性。
- REE worker pool 的每个 execution slot 每次推理只进入 TEE 一次；所有 slot 在 TEE 内按 compute
  phase 同步，并通过受保护的 `PARALLEL_CONTROL` 原子领取 tile，执行结束后一次返回。
- REE 只选择 execution slot 数量，不提交 kernel、地址、generation 或 tile identity。TEE prepare
  负责 Image、范围和内存安全验证，运行时热路径不重复验证 REE 调度状态。

## 常用操作

构建 host 静态库：

```bash
bash CI/ConfInfer/CI-TA/scripts/build_hostlib.sh
```

同步源码到 `optee_examples/CI-TA`：

```bash
bash CI/ConfInfer/CI-TA/scripts/sync_to_optee_examples.sh
```

仅检查同步差异：

```bash
bash CI/ConfInfer/CI-TA/scripts/sync_to_optee_examples.sh --check
```
