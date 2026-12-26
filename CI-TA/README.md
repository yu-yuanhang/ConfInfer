# CI-TA

## 结构定位

`CI-TA` 是 ConfInfer 的 TEE 相关源码主目录。

源码入口是当前项目下的 `CI/ConfInfer/CI-TA`，同步目标是同一项目下的
`optee_examples/CI-TA`。这些目录可以通过符号链接在多个项目间共享。

正式构建由当前项目的 `build/Makefile` 驱动：Buildroot 复制 `optee_examples`
到自己的包构建目录，在其中用 `O=out` 编译 TA，安装到当前项目
`out-br/target/lib/optee_armtz/`。不在 CI-TA 源码目录生成构建中间文件。
独立 host 静态库仅是辅助构建，输出到当前项目 `.codex_build/ci-ta/host/`。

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
- Android / CMake 入口供对应的上层构建系统使用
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

## 多项目路径选择

在目标项目目录中执行上述脚本，或显式指定 `PROJECT_ROOT=/path/to/project`。
脚本保留逻辑路径以识别符号链接所属的项目，不回退到固定 FVP 路径。
直接进入共享源码的物理目录而无法识别项目时，需要显式指定根目录。

- CA CMake：可指定 `-DCONFINFER_PROJECT_ROOT=/path/to/project`；工具链来自该项目的
  `out-br/host`，默认部署至该项目的 `out-br/target/usr/lib64`。
- demo：`make PROJECT_ROOT=/path/to/project`；输出在该项目 `.codex_build/1-optee-demo`，
  部署到该项目 `out-br/target/root/confinfer_demo`。
- 从其他目录用 `make -C` 进入共享源码时，应显式传入 `PROJECT_ROOT`。
- 各项目分别使用自己的 CMake 构建目录，例如 `$PROJECT_ROOT/.codex_build/ca-ts0`，
  并显式开启 `-DCONFINFER_USE_BUILDROOT_AARCH64=ON`。不要跨项目复用共享 CI 内已有的
  `build_aarch_0/CMakeCache.txt`：其中保存的是上一项目的工具链和部署路径。
- 手动调用 CI-TA 的顶层、host 或 ta Makefile 必须指定 `O` 输出目录。
  正式 Buildroot 构建原本已传入 `O=out`，不受此要求影响。

共享源码意味着同步结果对共享它的项目都可见；项目路径选择不等于复制、隔离系统源码。
整机仍使用目标项目原有的 `build/Makefile` 和平台参数，不由本目录替换构建入口。
