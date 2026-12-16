#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# Runs a command with /dev/dma_heap rebuilt as one of the layouts below. The
# command runs as root of a new user and mount namespace, without
# CAP_DAC_OVERRIDE or CAP_DAC_READ_SEARCH, with HAL_TEST_DMA_HEAP_LAYOUT set to
# the layout, and HAL_TEST_REQUIRE_NO_DMA=1 for a layout without a usable heap
# or HAL_TEST_REQUIRE_DMA=1 for a layout with one.
#
#   missing          no heap node
#   closed           a system heap node the user cannot open
#   not-a-heap       a system heap node that is not a DMA heap (/dev/null)
#   system           the system heap only
#   cma              a CMA heap only
#   reserved         a CMA heap under the name the kernel gives a CMA area
#                    sized on its command line, and the system heap
#   rockchip         a CMA heap and an uncached CMA heap under the names
#                    Rockchip kernels use, and the system heap
#   cma-broken       a CMA heap node that is not a DMA heap, and the system heap
#   uncached-broken  an uncached CMA heap node that is not a DMA heap, and a
#                    CMA heap
#
# A layout with a heap mounts one heap of this host, the first of
# /dev/dma_heap/system, /dev/dma_heap/linux,cma and /dev/dma_heap/reserved that
# this user can open, under each heap name it uses.
#
# A layout without a heap runs the command directly, with the same variables,
# when this user can open no heap and either /dev/dma_heap is missing or a
# user namespace cannot be created.
#
#   scripts/with-dma-heap-layout.sh <layout> <command> [args...]
set -euo pipefail

usage() {
    echo "usage: $0 missing|closed|not-a-heap|system|cma|reserved|rockchip|cma-broken|uncached-broken <command> [args...]" >&2
    exit 2
}

[[ $# -ge 2 ]] || usage
layout="$1"
shift

case "${layout}" in
    missing | closed | not-a-heap)
        export HAL_TEST_REQUIRE_NO_DMA=1
        unset HAL_TEST_REQUIRE_DMA
        ;;
    system | cma | reserved | rockchip | cma-broken | uncached-broken)
        export HAL_TEST_REQUIRE_DMA=1
        unset HAL_TEST_REQUIRE_NO_DMA
        ;;
    *) usage ;;
esac
export HAL_TEST_DMA_HEAP_LAYOUT="${layout}"

source_heap=""
for node in /dev/dma_heap/system /dev/dma_heap/linux,cma /dev/dma_heap/reserved; do
    if [[ -r "${node}" && -w "${node}" ]]; then
        source_heap="${node}"
        break
    fi
done
if [[ -z "${source_heap}" && "${HAL_TEST_REQUIRE_DMA:-}" == 1 ]]; then
    echo "with-dma-heap-layout: layout ${layout} needs a DMA heap this user can open" >&2
    exit 1
fi
if [[ -z "${source_heap}" ]] &&
    { [[ ! -d /dev/dma_heap ]] || ! unshare --user --map-root-user true 2>/dev/null; }; then
    echo "with-dma-heap-layout: ${layout} (no DMA heap this user can open; running without a namespace)"
    exec "$@"
fi

keep="$(mktemp -d)"
trap 'rmdir "${keep}"' EXIT

echo "with-dma-heap-layout: ${layout}"
status=0
unshare --user --map-root-user --mount --propagation private bash -euo pipefail -c '
    layout="$1" source_heap="$2" keep="$3"
    shift 3
    if [[ -n "${source_heap}" ]]; then
        mount --bind /dev/dma_heap "${keep}"
        source_heap="${keep}/${source_heap##*/}"
    fi
    mount -t tmpfs -o mode=755 none /dev/dma_heap
    node() {
        touch "/dev/dma_heap/$1"
        mount --bind "$2" "/dev/dma_heap/$1"
    }
    case "${layout}" in
        missing) ;;
        closed)
            touch /dev/dma_heap/system
            chmod 000 /dev/dma_heap/system
            ;;
        not-a-heap) node system /dev/null ;;
        system) node system "${source_heap}" ;;
        cma) node linux,cma "${source_heap}" ;;
        reserved)
            node reserved "${source_heap}"
            node system "${source_heap}"
            ;;
        rockchip)
            node cma "${source_heap}"
            node cma-uncached "${source_heap}"
            node system "${source_heap}"
            ;;
        cma-broken)
            node linux,cma /dev/null
            node system "${source_heap}"
            ;;
        uncached-broken)
            node linux,cma-uncached /dev/null
            node linux,cma "${source_heap}"
            ;;
    esac
    exec setpriv --bounding-set=-dac_override,-dac_read_search -- "$@"
' with-dma-heap-layout "${layout}" "${source_heap}" "${keep}" "$@" || status=$?
exit "${status}"
