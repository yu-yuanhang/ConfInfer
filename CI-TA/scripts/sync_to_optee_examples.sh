#!/usr/bin/env bash

set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
CI_TA_DIR="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"

find_repo_root_from() {
    local start="$1"
    local dir=""

    dir="$(CDPATH= cd -- "$start" && pwd)"
    while [ "$dir" != "/" ]; do
        if [ -d "$dir/optee_examples" ]; then
            printf '%s\n' "$dir"
            return 0
        fi
        dir="$(dirname "$dir")"
    done
    return 1
}

resolve_repo_root() {
    local root=""
    local source_root=""

    if [ -n "${CONFINFER_CI_TA_REPO_ROOT:-}" ]; then
        root="$(CDPATH= cd -- "$CONFINFER_CI_TA_REPO_ROOT" && pwd)"
    elif root="$(find_repo_root_from "$PWD")"; then
        :
    else
        source_root="$(CDPATH= cd -- "$CI_TA_DIR/../../.." && pwd)"
        if [ -d "$source_root/FVP/FVP-3.22.0/optee_examples" ]; then
            root="$source_root/FVP/FVP-3.22.0"
        elif [ -d "$source_root/optee_examples" ]; then
            root="$source_root"
        else
            echo "Unable to locate repo root containing optee_examples. Set CONFINFER_CI_TA_REPO_ROOT explicitly." >&2
            exit 1
        fi
    fi

    printf '%s\n' "$root"
}

REPO_ROOT="$(resolve_repo_root)"
TARGET_DIR="$REPO_ROOT/optee_examples/CI-TA"

usage() {
    cat <<'EOF'
Usage:
  bash CI/ConfInfer/CI-TA/scripts/sync_to_optee_examples.sh [--check]

Description:
  Source of truth:  CI/ConfInfer/CI-TA
  Sync target:      optee_examples/CI-TA
  The target is an exact mirror of the listed source files. Stale files are removed.

Options:
  --check   only print the source/target paths and compare the tracked sync set
EOF
}

CHECK_ONLY=0
if [ $# -gt 1 ]; then
    usage
    exit 1
fi
if [ $# -eq 1 ]; then
    case "$1" in
        --check)
            CHECK_ONLY=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage
            exit 1
            ;;
    esac
fi

TOP_FILES=(
    "README.md"
    "Makefile"
    "Android.mk"
    "CMakeLists.txt"
)

SYNC_DIRS=(
    "host"
    "ta"
)

echo "CI-TA source dir : $CI_TA_DIR"
echo "Repo root        : $REPO_ROOT"
echo "Sync target dir  : $TARGET_DIR"

sync_one() {
    local rel="$1"
    local src="$CI_TA_DIR/$rel"
    local dst="$TARGET_DIR/$rel"

    if [ ! -f "$src" ]; then
        echo "Missing source file: $src" >&2
        exit 1
    fi

    if [ "$CHECK_ONLY" -eq 1 ]; then
        if [ ! -f "$dst" ]; then
            echo "[missing] $rel"
            return
        fi
        if cmp -s "$src" "$dst"; then
            echo "[same]    $rel"
        else
            echo "[diff]    $rel"
        fi
        return
    fi

    mkdir -p "$(dirname "$dst")"
    cp -f "$src" "$dst"
    echo "[sync]    $rel"
}

collect_dir_files() {
    local dir="$1"
    (
        cd "$CI_TA_DIR/$dir"
        # TA dev kit 会在源码目录旁生成对象文件和签名二进制。
        # 镜像目录只保留源码，确保部署时使用显式构建的 TA，
        # 而不是意外残留的旧产物。
        find . -type f \
            ! -path './build/*' \
            ! -path './out/*' \
            ! -name '*.a' \
            ! -name '*.o' \
            ! -name '*.ta' \
            ! -name '*.elf' \
            ! -name '*.stripped.elf' \
            ! -name '*.dmp' \
            ! -name '*.map' \
            ! -name '*.cmd' \
            ! -name '*.d' | sort
    ) | sed "s#^\./#$dir/#"
}

collect_all_files() {
    local rel
    for rel in "${TOP_FILES[@]}"; do
        printf '%s\n' "$rel"
    done
    local dir
    for dir in "${SYNC_DIRS[@]}"; do
        collect_dir_files "$dir"
    done
}

remove_stale_files() {
    local expected_list actual_list rel
    expected_list="$(mktemp)"
    actual_list="$(mktemp)"

    trap 'rm -f "$expected_list" "$actual_list"' RETURN

    collect_all_files | sort > "$expected_list"
    (
        cd "$TARGET_DIR"
        find . -type f | sort
    ) | sed 's#^\./##' > "$actual_list"

    while IFS= read -r rel; do
        [ -n "$rel" ] || continue
        if ! grep -Fxq "$rel" "$expected_list"; then
            if [ "$CHECK_ONLY" -eq 1 ]; then
                echo "[stale]   $rel"
            else
                rm -f "$TARGET_DIR/$rel"
                echo "[remove]  $rel"
            fi
        fi
    done < "$actual_list"

    if [ "$CHECK_ONLY" -eq 0 ]; then
        for dir in "${SYNC_DIRS[@]}"; do
            find "$TARGET_DIR/$dir" -depth -type d -empty -exec rmdir {} \; 2>/dev/null || true
        done
    fi
}

for rel in "${TOP_FILES[@]}"; do
    sync_one "$rel"
done

for dir in "${SYNC_DIRS[@]}"; do
    while IFS= read -r rel; do
        [ -n "$rel" ] || continue
        sync_one "$rel"
    done <<EOF
$(collect_dir_files "$dir")
EOF
done

remove_stale_files

if [ "$CHECK_ONLY" -eq 1 ]; then
    echo "CI-TA sync check completed."
else
    echo "CI-TA source sync completed."
fi
