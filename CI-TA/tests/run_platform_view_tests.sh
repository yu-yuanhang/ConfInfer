#!/usr/bin/env bash
set -euo pipefail
test_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# 使用当前构建树的 GP ABI 头文件；生产命令代码由测试直接 include。
build_root="${CONFINFER_BUILD_ROOT:-$(cd "$test_dir/../../../.." && pwd)/FVP/FVP-3.22.0}"
export_dir="${TA_DEV_KIT_DIR:-$build_root/optee_os/out/arm/export-ta_arm64}"
test_tmp="$(mktemp -d)"
trap 'rm -rf "$test_tmp"' EXIT
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror \
    -I"$test_dir/../ta/include" -idirafter "$export_dir/include" \
    "$test_dir/platform_view_test.c" -o "$test_tmp/platform_view_test"
"$test_tmp/platform_view_test"
