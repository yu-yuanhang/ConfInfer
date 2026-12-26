#!/usr/bin/env bash
set -eu

is_project() {
    [ -f "$1/build/Makefile" ] && [ -d "$1/optee_examples" ]
}

# Walk the logical path before resolving shared source-directory symlinks.
find_project() {
    local dir="$1"
    [ -d "$dir" ] || return 1
    dir="$(cd -- "$dir" && pwd -L)"
    while [ "$dir" != / ]; do
        if is_project "$dir"; then
            printf '%s\n' "$dir"
            return 0
        fi
        dir="$(dirname -- "$dir")"
    done
    return 1
}

root="${1:-${PROJECT_ROOT:-${CONFINFER_CI_TA_REPO_ROOT:-}}}"
if [ -n "$root" ]; then
    if ! is_project "$root"; then
        echo "Invalid project root: $root (expected build/Makefile and optee_examples)." >&2
        exit 1
    fi
    (cd -- "$root" && pwd -L)
    exit 0
fi
shift "$(( $# > 0 ? 1 : 0 ))"
for candidate in "$@"; do
    if find_project "$candidate"; then exit 0; fi
done
if [ -n "${PWD:-}" ] && [ "$PWD" -ef . ]; then
    if find_project "$PWD"; then exit 0; fi
fi
echo "Cannot infer the project from a shared source path. Set PROJECT_ROOT to the project containing build/Makefile." >&2
exit 1
