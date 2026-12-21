#!/usr/bin/env bash
# Caller pre-command for shared rust-quick / rust-full jobs.
# Provisions the host the tests run on: installs host deps, merges crate LFS
# testdata and fetches ANGLE on Apple/Windows. On a GitHub-hosted Linux runner
# it also opens the DMA system heap to the job user and loads vivid, the
# kernel's virtual V4L2 driver, with its nodes open to the job user. It sets
# no test gate: each test binary checks the host when it starts.
#
# Environment the shared workflows guarantee to a pre-command: the caller
# checkout as working directory, GH_TOKEN / GITHUB_TOKEN, and GITHUB_ENV /
# GITHUB_PATH for exporting state to later steps.
#
#   SKIP_PACKAGES=1   skip apt and loading vivid
#   SKIP_TESTDATA=1   skip the crate testdata merge, but still export the path
set -euo pipefail

persist() {
    local key="$1" value="$2"
    if [[ -n "${GITHUB_ENV:-}" ]]; then
        echo "${key}=${value}" >> "${GITHUB_ENV}"
    fi
    export "${key}=${value}"
}

merge_testdata() {
    mkdir -p testdata
    if [[ "${SKIP_TESTDATA:-0}" == "1" ]]; then
        echo "ci-setup: skipping testdata merge (SKIP_TESTDATA)"
    else
        for dir in crates/*/testdata; do
            [[ -d "${dir}" ]] || continue
            while IFS= read -r -d '' f; do
                rel="${f#"${dir}"/}"
                if [[ -e "testdata/${rel}" ]]; then
                    echo "::error::${dir}/${rel} collides with an existing testdata/${rel}"
                    exit 1
                fi
            done < <(find "${dir}" -type f -print0)
            cp -a "${dir}/." testdata/
        done
    fi
    persist EDGEFIRST_TESTDATA_DIR "${PWD}/testdata"
}

# Puts archive.ubuntu.com first in the apt mirror list at $1 when the list's
# first mirror is an EC2 regional mirror.
prefer_archive_over_ec2_mirror() {
    local list="$1" first
    [[ -f "${list}" ]] || return 0
    first="$(awk 'NR == 1 {print $1}' "${list}")"
    [[ "${first}" == *.ec2.archive.ubuntu.com/* ]] || return 0
    echo "ci-setup: apt uses archive.ubuntu.com ahead of ${first}"
    {
        printf 'http://archive.ubuntu.com/ubuntu/\tpriority:1\n'
        awk '{print $1 "\tpriority:" NR + 1}' "${list}"
    } | sudo tee "${list}.new" >/dev/null
    sudo mv "${list}.new" "${list}"
}

# Makes the DMA system heap read-write for every user.
open_dma_heap() {
    local node=/dev/dma_heap/system
    if [[ -e "${node}" ]]; then
        sudo chmod a+rw "${node}" || echo "::warning::could not open ${node} to the job user"
    fi
}

# Installs linux-modules-extra for the running kernel, loads vivid with two
# capture devices and makes its nodes read-write for every user. A failure is
# a warning: the vivid tests then skip.
load_vivid() {
    local pkg d nodes=()
    pkg="linux-modules-extra-$(uname -r)"
    if ! apt-cache show "${pkg}" > /dev/null 2>&1; then
        echo "::warning::vivid not loaded: ${pkg} is not in the archive"
        return 0
    fi
    # The download is bounded by a timeout; the install is not.
    if ! sudo timeout --kill-after=10 180 apt-get install -y -q --download-only "${pkg}" \
        || ! sudo apt-get install -y -q "${pkg}" \
        || ! sudo modprobe vivid n_devs=2 node_types=0x1,0x1 multiplanar=1,2; then
        echo "::warning::vivid not loaded: installing ${pkg} or loading vivid failed"
        return 0
    fi
    sudo udevadm settle || echo "::warning::udevadm settle failed; vivid nodes may be missing"
    for d in /sys/class/video4linux/video*; do
        [[ "$(cat "${d}/name" 2>/dev/null)" == vivid-* ]] && nodes+=("/dev/$(basename "${d}")")
    done
    if [[ ${#nodes[@]} -eq 0 ]]; then
        echo "::warning::vivid loaded but made no nodes"
        return 0
    fi
    if ! sudo chmod a+rw "${nodes[@]}"; then
        echo "::warning::could not open the vivid nodes ${nodes[*]} to the job user"
        return 0
    fi
    echo "ci-setup: vivid nodes ${nodes[*]}"
}

os="$(uname -s)"
case "${os}" in
    Linux*)
        if [[ "${SKIP_PACKAGES:-0}" == "1" || "${RUNNER_ENVIRONMENT:-}" == "self-hosted" ]]; then
            echo "ci-setup: skipping apt (SKIP_PACKAGES or self-hosted board)"
        else
            prefer_archive_over_ec2_mirror /etc/apt/apt-mirrors.txt
            sudo apt-get update
            sudo apt-get install -y clang libclang-dev pkg-config nasm
        fi
        # Removes unused SDKs from a hosted image with less than 40 GB free.
        if [[ "${RUNNER_ENVIRONMENT:-}" == "github-hosted" ]]; then
            free_gb="$(df --output=avail -BG / | tail -1 | tr -dc '0-9')"
            if (( ${free_gb:-0} < 40 )); then
                sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL
            fi
            df -h / | tail -1
        fi
        merge_testdata
        if [[ "${RUNNER_ENVIRONMENT:-}" == "github-hosted" ]]; then
            open_dma_heap
            [[ "${SKIP_PACKAGES:-0}" == "1" ]] || load_vivid
        fi
        ;;
    Darwin*)
        merge_testdata
        bash scripts/fetch-angle.sh
        persist EDGEFIRST_ANGLE_PATH "${PWD}/target/angle/macos-flat-lib"
        ;;
    MINGW*|MSYS*|CYGWIN*|Windows_NT)
        merge_testdata
        bash scripts/fetch-angle.sh --windows
        persist EDGEFIRST_ANGLE_PATH "${PWD}/target/angle/windows-x64/bin"
        ;;
    *)
        echo "::warning::ci-setup.sh: unknown OS '${os}'; testdata merge only"
        merge_testdata
        ;;
esac
