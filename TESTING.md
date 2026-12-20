# EdgeFirst HAL — Testing Guide

**Audience:** developers contributing to EdgeFirst HAL or running tests on
target hardware.

This guide is the **cross-crate** testing reference. It covers the rules
and patterns that apply across the whole workspace — parallel
execution, on-target hardware gating, cross-compilation, optimization
validation, coverage, and the CI matrix. Crate-specific testing detail
lives in each sub-crate's `TESTING.md`:

| Crate | Per-crate testing guide |
|-------|------------------------|
| `tensor` | [crates/tensor/TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/TESTING.md) |
| `codec` | [crates/codec/TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/codec/TESTING.md) — JPEG/PNG decode correctness, allocation profiling, scalar↔SIMD parity |
| `image` | [crates/image/TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/TESTING.md) — GL gating, fp16 benches |
| `decoder` | [crates/decoder/TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/decoder/TESTING.md) |
| `tracker` | [crates/tracker/TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/TESTING.md) |
| `kernels` | [crates/kernels/TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/kernels/TESTING.md) — TFLite fixture parity, forced-tier matrix, strided views, pool concurrency |
| `tensor` / `codec` / `image` / `decoder` / `tracker` / `kernels` C APIs | [crates/tensor-capi/](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor-capi/) and sibling `*-capi` crates — C suite, header link-and-run |
| `python-*` (six wheels) | [crates/python-common/TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/python-common/TESTING.md) — maturin develop, slipcover, packaging gates |

---

## Quick Reference

> **Tests run in parallel.** nextest runs one process per test at its default thread count, and `cargo test` runs a binary's tests on libtest's default threads. A test that fails in parallel is a bug in the test or the code. See [Parallel Execution](#parallel-execution).

| Makefile target | What it does |
|-----------------|--------------|
| `make test` | Run all tests (Rust + Python + C API) with coverage |
| `make test-rust` | Run Rust tests only with `cargo-llvm-cov nextest` |
| `make test-python` | Run Python tests with pytest (and slipcover if available) |
| `make install-python` | Install the bindings from their source directories (the PEP 517 path `make test-python` uses). `PYTHON_PACKAGES=tensor` narrows it to one package — hal-full.yml's macOS job runs exactly that |
| `make test-capi-modular` | Build and test the modular C libraries |
| `make test-capi-link` | Compile headers as C11/C++17 and link-run one consumer per library |
| `make test-ontarget` | Run the suite on the board fleet over SSH. Not part of `make test` — needs the boards reachable — but it is the **only** evidence that counts for DMA, G2D and embedded-GL work. `BOARDS='imx95-frdm rpi5-hailo'` selects a subset |
| `make test-cuda` | CUDA device-pointer tests. Not part of `make test` — needs a CUDA GPU and `libcudart` at runtime, and skips cleanly without them |
| `make bench` | Run the workspace Rust benchmarks (custom `harness = false` binaries backed by [`crates/bench`](https://github.com/EdgeFirstAI/hal/tree/main/crates/bench); not Criterion) |
| `make build` | Build with coverage instrumentation (profiling profile) |
| `make check-macho` | Assert every shipped Mach-O has an 8-byte-aligned LINKEDIT string pool. Pure file parsing, so it is meaningful on any OS; `make wheel` and `make package` already run it over what they produce |
| `make format lint check` | Pre-commit gate — required before every commit |

Each modular C library also has C tests under `crates/{tensor,codec,image,decoder,tracker,kernels}-capi/tests/`.

---

## Required Toolchain

| Tool | Required | Purpose |
|------|----------|---------|
| `cargo-nextest` | Yes | Fast Rust test runner; used by `make test-rust` |
| `cargo-llvm-cov` | Yes | Coverage instrumentation; required by `make test-rust` |
| `maturin` | Yes | Build Python bindings before running Python tests |
| `psutil` | Optional | Python dependency for some test helpers |
| `slipcover` | Optional | Python branch coverage; `make test-python` falls back to plain pytest when absent |

Install the mandatory tools:

```bash
cargo install cargo-nextest
cargo install cargo-llvm-cov --locked
pip install maturin
```

Install `slipcover` into the local virtual environment for coverage:

```bash
source venv/bin/activate
pip install slipcover
```

---

## macOS Setup

The full HAL test suite assumes a CPU build by default. To exercise the
OpenGL backend on macOS the test process needs to load ANGLE's
`libEGL.dylib` / `libGLESv2.dylib` and to be code-signed with
entitlements that permit loading third-party dylibs.

> **ANGLE is open-source; our pre-built integration is public too.** ANGLE
> itself is a public Google project, and the EdgeFirst pre-built + signed
> xcframeworks are published from the **public** repo
> ([`EdgeFirstAI/angle-package`](https://github.com/EdgeFirstAI/angle-package)) —
> fetch them with `scripts/fetch-angle.sh` (no credentials needed). On
> macOS you can instead use the Homebrew tap (Option B below), or skip the
> GL tests entirely by building the CPU-only path
> (`--no-default-features --features ndarray,tracing`).

### 1. Install ANGLE

**Option A — EdgeFirst pre-built release (recommended).** The
pre-built, signed + notarized xcframeworks from the
[`EdgeFirstAI/angle-package`](https://github.com/EdgeFirstAI/angle-package/releases)
release (default tag `v2.1.28252`). The helper downloads, sha256-verifies,
extracts them into a flat-lib layout the macOS runtime can `dlopen`, and
ad-hoc re-signs the two flat dylibs (flattening a framework binary
invalidates its bundle-scoped Developer-ID signature) — so you never
re-sign manually, unlike the Homebrew path:

```bash
scripts/fetch-angle.sh
export EDGEFIRST_ANGLE_PATH=target/angle/macos-flat-lib
```

**Option B — Homebrew tap (macOS alternative).** Install
ANGLE via the third-party tap, then ad-hoc re-sign the dylibs (Homebrew's
`install_name_tool` breaks the bundled signatures — mandatory on macOS 26):

```bash
brew install startergo/angle/angle
codesign --force --sign - $(brew --prefix)/opt/angle/lib/libEGL.dylib
codesign --force --sign - $(brew --prefix)/opt/angle/lib/libGLESv2.dylib
# No EDGEFIRST_ANGLE_PATH needed — the HAL finds Homebrew's default path.
```

`scripts/test-macos.sh` and CI set `EDGEFIRST_ANGLE_PATH` automatically
when using Option A. See
[README.md § macOS GPU Acceleration](README.md#macos-gpu-acceleration)
for full details.

If a test dies with no output, check
`~/Library/Logs/DiagnosticReports/` for a crash report; the failure mode
for missing/broken ANGLE signatures is
`SIGKILL (Code Signature Invalid)`.

### 2. Sign your test binary with the right entitlements

Any binary with hardened runtime enabled that `dlopen`s third-party
dylibs needs the `disable-library-validation` entitlement, even when
those dylibs are ad-hoc signed. On Tahoe (macOS 26+) this is required
even for ad-hoc-signed binaries running outside a distribution context;
older macOS releases enforce it only for hardened-runtime builds. The
HAL ships an `entitlements.plist` covering this for its own tests and
benchmarks.

#### The easy way: `scripts/test-macos.sh`

```bash
scripts/test-macos.sh                       # full suite
scripts/test-macos.sh -E 'package(edgefirst-image)'   # one crate
scripts/test-macos.sh test_yuyv_to_rgba_opengl_macos   # one test
PROFILE=release scripts/test-macos.sh       # release tests
```

The helper builds the test binaries once, signs every binary nextest lists with the workspace `entitlements.plist`, then runs `cargo nextest run` over that build (`--binaries-metadata`) with the remaining arguments, so nothing is rebuilt after signing. Because the build is already recorded, pick tests with filters (`-E 'package(edgefirst-image)'`, a test-name pattern) rather than cargo options such as `-p`. Re-running it is idempotent (signing the same binary twice is a no-op).

`COVERAGE=1` runs the same build, sign and run instrumented under `cargo llvm-cov show-env`, in `target/llvm-cov-target`, then writes `target/coverage_rust.lcov` (`COV_LCOV` overrides the path). Every test runs once, with the ANGLE dlopen gate open.

#### The manual way

For one-off binaries (e.g. a release build of an example):

```bash
cargo build --release --example pipeline_demo
codesign --force --sign - \
  --entitlements entitlements.plist \
  ./target/release/examples/pipeline_demo
```

For ad-hoc test binaries:

```bash
find target/release/deps -maxdepth 1 -type f -perm -u+x \
  -exec codesign --force --sign - --entitlements entitlements.plist {} \;
```

### 3. Verify ANGLE is reachable

A minimal smoke test:

```bash
RUST_LOG=edgefirst_image=debug \
  cargo run --release --example pipeline_demo 2>&1 | head -20
```

You should see lines mentioning `ANGLE` and `Metal Renderer`. If you see
the CPU backend selected, ANGLE didn't load — re-check the codesign
steps above.

### 4. CI guard against silent GL skips

Every GL test self-skips when the backend is unavailable. That is right for
developer machines, but it means a broken CI GL stack (the ANGLE re-sign step
regressing, say) would ship an untested GL backend behind a green lane.
`gl_backend_available_canary` (crates/image lib tests) fails the run if
`HAL_TEST_REQUIRE_GL=1` is set and `GLProcessorThreaded::new` errors. The macOS
CI job sets it; local runs without the variable skip the canary trivially. On macOS the canary also requires `HAL_TEST_ALLOW_DLOPEN_ANGLE`, which `scripts/test-macos.sh` sets once it has signed the test binaries.

---

## Windows Setup

Windows runs the same OpenGL ES engine on ANGLE over Direct3D 11, rendering
zero-copy into D3D11 texture tensors (README § Windows GPU Acceleration). The
GL tests need ANGLE's `libEGL.dll` + `libGLESv2.dll` reachable; without them
every GL test self-skips (and `HAL_TEST_REQUIRE_GL=1` makes that a failure).

Almost everything runs on the WARP software adapter, so a box with no GPU
still covers the tier: texture allocation, EGLImage import and the zero-copy
convert paths, the float destination matrix (F16 and F32 × planar,
interleaved and RGBA), staging `map()` / `try_map()`, the completion fence
(`convert_with_fence`, `gpu_completion`, `gpu_write_value`), the blob's
reference transport, and the cross-process import (a child process re-runs the
test binary with `EF_D3D11_CHILD` set). WARP is slower than the GPU but not
different in kind; `try_map` retry loops must yield between attempts there,
because its CPU threads *are* the GPU.

The exception is CUDA. WARP has no CUDA device — `cudaD3D11GetDevice` fails,
the tensor simply has no CUDA handle, and `cuda_map()` answers `None` — so the
CUDA tests need a CUDA-capable adapter. The runtime is
loaded by name, newest first: `cudart64_13.dll`, `cudart64_12.dll`,
`cudart64_110.dll`, then the same three under `%CUDA_PATH%\bin` (where the
installer puts the one that is not on `PATH`).
`edgefirst_tensor::cuda_runtime_path()` reports which file actually opened,
and the loader test prints it.

### 1. Install ANGLE

From Git Bash (the `--windows` flag is implied on a Windows host):

```bash
bash scripts/fetch-angle.sh            # → target/angle/windows-x64/bin/{libEGL,libGLESv2}.dll
```

### 2. Run the tests

From a **Developer PowerShell for VS** (cargo must find MSVC `link.exe`;
Git Bash's `/usr/bin/link.exe` shadows it):

```powershell
pwsh scripts/test-windows.ps1 -RequireGl                       # real GPU: all crates
pwsh scripts/test-windows.ps1 -RequireGl -p edgefirst-image    # image crate only
pwsh scripts/test-windows.ps1 -Warp -RequireGl -p edgefirst-image   # no GPU: D3D11 WARP
pwsh scripts/test-windows.ps1 -RequireGl -RequireCuda -p edgefirst-tensor   # real GPU + CUDA
```

The script defaults `EDGEFIRST_ANGLE_PATH` to the fetched directory, `-Warp`
sets `EDGEFIRST_ANGLE_ADAPTER=warp` + `EDGEFIRST_ALLOW_SOFTWARE_GL=1`, and
`-RequireGl` sets `HAL_TEST_REQUIRE_GL=1`; everything after the switches is
passed to `cargo nextest run`.

`-RequireCuda` sets `HAL_TEST_REQUIRE_CUDA=1`, turning a silent
`WARNING: SKIPPED: <test> - no CUDA runtime …` in
`crates/tensor/tests/d3d11_tensor.rs`'s three D3D11 CUDA interop tests into
a failure naming the test and the reason. The
WARP-adapter skip is unaffected — it is correct by design, and those tests
check the adapter *before* the gate so an armed gate cannot convert it into a
failure.

The script arms the gate without the switch when the host looks like an NVIDIA
box (`nvidia-smi` on PATH and exiting zero, or `CUDA_PATH` set), printing
"NVIDIA driver or toolkit present: requiring CUDA coverage". That is
evidence about the *host*, not about the adapter the D3D11 device is
created on. That adapter comes from `EDGEFIRST_D3D11_ADAPTER` (or the
`EDGEFIRST_ANGLE_ADAPTER` alias), and unset means DXGI adapter 0, which on a
hybrid laptop can be the integrated GPU. Auto-detection is therefore suppressed
when WARP is the selected adapter — via `-Warp` or either variable inherited
from the shell — which prints "WARP adapter selected: not auto-requiring CUDA
coverage". On a hybrid box whose adapter 0 is not the NVIDIA one, either name
the NVIDIA adapter (`EDGEFIRST_D3D11_ADAPTER=discrete`, or a description
substring such as `RTX 3070`) or pass `-NoRequireCuda`. `-RequireCuda` passed
explicitly, and an inherited `HAL_TEST_REQUIRE_CUDA=1`, arm the gate whatever
the adapter; `-NoRequireCuda` disarms it whatever the environment.

One variable picks the adapter for both the device and ANGLE's display, since ANGLE builds its display on the HAL's device: `EDGEFIRST_D3D11_ADAPTER` is the name and `EDGEFIRST_ANGLE_ADAPTER` its alias, which is the one the script sets. Setting both to different values is not a way to drive them apart — the D3D11 name wins and the HAL logs the disagreement once — so clear a leftover `EDGEFIRST_ANGLE_ADAPTER` from the shell before reading too much into an adapter line.

Running a GL test from a bare shell rather than through the script needs the
same two variables the script sets: `EDGEFIRST_ANGLE_PATH` pointing at the
ANGLE DLLs (`cargo nextest run -p edgefirst-image fence` fails without it),
and, on WARP, `EDGEFIRST_ALLOW_SOFTWARE_GL=1` beside the adapter variable.

The C programs under each leaf's `tests/c/` run on Windows too: the leaf
tests compile, link and execute them with MSVC, and a compile, link or
run failure fails the test. `tests/c/test_d3d11.c` and image-capi's
`tests/c/test_cross_library.c` exercise the D3D11 exports this way on
a hardware adapter and on WARP. See "Per-language workflows" below for the harness,
the variables a host without a GPU needs, and how a skip is reported.

After an ANGLE upgrade or a graphics-driver update, re-run the interop probe
before trusting the tier: the extension inventory, the import routes and the
fence behaviour it measures are what the implementation is built on.

```powershell
pwsh crates/gpu-probe/windows/build.ps1 -Run          # hardware adapter
pwsh crates/gpu-probe/windows/build.ps1 -Run -Warp    # WARP
```

Both runs must report 0 FAIL.

`-Coverage` runs the same command under `cargo llvm-cov nextest --no-report` (needs `rustup component add llvm-tools-preview` and `cargo install cargo-llvm-cov --locked`). The CI lane runs the whole workspace once, on WARP, then writes the report:

```powershell
cargo llvm-cov clean --workspace
pwsh scripts/test-windows.ps1 -Coverage -Warp -RequireGl --features edgefirst-decoder/model-files --profile ci
cargo llvm-cov report --lcov --output-path target/coverage_rust.lcov
pwsh scripts/normalize-lcov-paths.ps1 target/coverage_rust.lcov          # repo-relative SF: paths for SonarCloud
```

### 3. Verify the GPU backend is active

```powershell
$env:EDGEFIRST_ANGLE_PATH = "$PWD\target\angle\windows-x64\bin"
$env:RUST_LOG = 'edgefirst_image=debug'
cargo run --release -p edgefirst-image --example pipeline_demo
```

Expect `image.gl_init{platform="windows", backend="pbo"}`, an
`ANGLE D3D11 adapter: <your GPU>` line, `ANGLE (<vendor>, <GPU> ...
Direct3D11 ...)` as the renderer, and `GLConverter created (transfer=Pbo)`.
`EDGEFIRST_ANGLE_ADAPTER` picks the adapter on multi-GPU machines (README §
Environment Variables). Under a Remote Desktop session the hardware adapter
is normally still used; check the adapter line if in doubt.

### 4. Python GPU tests

```powershell
$env:HAL_TEST_REQUIRE_GL = '1'
venv\Scripts\python.exe -m pytest tests/ -m gpu -v --tb=short
```

Use the repo's `venv\Scripts\python.exe` explicitly. The `python` on `PATH`
is a system interpreter, and a `pip install` through it puts the wheels
somewhere the suite never looks.

`tests/gpu_policy.py` skips the gpu-marked tests on Windows unless
`HAL_TEST_REQUIRE_GL=1`, and then requires a GPU-backed destination. The
Windows `edgefirst-image` wheel bundles ANGLE when built with
`EDGEFIRST_ANGLE_PATH` set, so an installed wheel needs no env var.

Export `EDGEFIRST_ANGLE_PATH` for the `maturin build` step itself, the way
`scripts/test-windows.ps1` sets it for the cargo runs — `crates/python-image/build.rs`
reads it at build time and ships the wheel CPU-only when it is unset. A wheel
built without it fails seven of the gpu-marked tests with
`create_image() yielded TensorMemory.MEM on Windows with HAL_TEST_REQUIRE_GL=1`,
since nothing in the wheel supplies ANGLE and the runtime fallback has no
`EDGEFIRST_ANGLE_PATH` to fall back to. The build says which it did: look for
the `bundling ANGLE (libEGL.dll, libGLESv2.dll)` cargo warning, or check the
installed package for `edgefirst/image/libEGL.dll`.

One asymmetry to know when writing a test: after a Python `convert`,
`convert_deferred` or `convert_with_fence`, the destination's
`gpu_completion()` reflects that convert, because the binding writes the
recorded value back onto the object the caller passed. The C API records it on
the tensor directly and needs no such step.

---

## Rust Unit Tests

Rust tests are co-located with source code in `#[cfg(test)]` modules:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_process_data_valid_input() {
        // test implementation
    }
}
```

Most crates under `crates/` carry their own Rust tests: `tensor`, `image`,
`decoder`, `tracker`, `kernels`, `hal`, `capi`, and `bench`. The `gpu-probe` crate
ships no `#[test]` modules — it is a runtime probe binary and is exercised
indirectly through the tensor/image suites it informs. The Python
extension crates are excluded from most workspace runs because they
require a live Python interpreter — see
[`crates/python-common/TESTING.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/python-common/TESTING.md).

Cross-crate integration suites live in each crate's `tests/` directory;
see the relevant per-crate `TESTING.md` for what each suite covers.

---

## On-Target Tests

Tests that exercise DMA-heap or G2D acceleration require target hardware.
They skip themselves on development machines when the required device
nodes are absent.

| Device node | What it gates |
|-------------|---------------|
| `/dev/dma_heap/linux,cma`, `/dev/dma_heap/reserved` or `/dev/dma_heap/system` | DMA-BUF tensor allocation tests |
| `/dev/galcore` | G2D hardware acceleration tests |
| `/dev/neutron0` | Neutron NPU DMA-BUF EGLImage tests |
| `/dev/dri/renderD128` (preferred) or `/dev/dri/card0` / `/dev/dri/card1` | DRM render/card node; the GL context opens the first that exists, so any one is sufficient |

The hardware-gated test pattern (a single `OnceLock<bool>` probe that
short-circuits on missing devices) is documented in
[`crates/image/TESTING.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/TESTING.md#gl-hardware-gated-tests).

### CI guard against silent DMA skips

A DMA test that finds no usable heap skips and reports `ok`, so a lane that lost its heap looks exactly like one that tested it. `HAL_TEST_REQUIRE_DMA=1` turns that skip into a failure naming the test and the reason, the way `HAL_TEST_REQUIRE_GL=1` does for GL and `HAL_TEST_REQUIRE_CUDA=1` for CUDA. The mechanism is described in [`crates/tensor/TESTING.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/TESTING.md#special-requirements).

Every Rust test binary that includes the DMA gate checks the host when it starts, before its first test, through `edgefirst-test-env` (`crates/test-env`). The check allocates, maps and reads back one page from `/dev/dma_heap/linux,cma` or else `/dev/dma_heap/system`, the heaps a DMA-BUF allocation tries, without going through `edgefirst-tensor`, and finds one of four states:

| State | Meaning | DMA tests | At launch |
|-------|---------|-----------|-----------|
| usable | a heap allocates | run; one that would skip fails | runs |
| failing | a heap is present but fails to allocate, map or read back | run, and fail | runs |
| denied | a heap refuses this user permission | skip | prints `WARNING: <binary>: no permission to use a DMA heap, so its DMA tests skip (<reason>)` |
| absent | there is no heap | skip | runs |

`HAL_TEST_REQUIRE_DMA=1` makes the DMA tests run whatever the state, and a binary whose heap is not usable runs no tests: it prints `ENVIRONMENT: <binary> cannot run its tests on this host: <reason>`, naming each heap and why it failed, and exits with status 1. `HAL_TEST_REQUIRE_NO_DMA=1` refuses a usable heap the same way, and lets every other state skip. Listing the tests (`--list`) makes no check. None of this needs Python.

CI also exports the variable, for the Python tests and the step summary, through `.github/scripts/dma-heap-setup.sh`. It opens `/dev/dma_heap/system` to the job user (`sudo chmod a+rw` where it can), runs the same check from the shell as `hal-preflight dma-heap` (the binary `$HAL_PREFLIGHT` names, or one built from the checkout with cargo), and exports `HAL_TEST_REQUIRE_DMA=1` when the heap is usable or failing. The step summary gives the state: `DMA: required (<heap>, host-coherent)`, `DMA: failing — DMA tests run and fail (<reason>)`, `DMA: denied — DMA tests skipped (<reason>)` with a warning annotation, `DMA: unavailable — DMA tests skipped (<reason>)`, or, on a host with neither `hal-preflight` nor cargo, `DMA: not checked here`. `hal-preflight dma-heap` exits 0, 1, 3 or 4 for usable, failing, denied and absent. It runs on the Linux mutation legs, the Linux extras and software-GL lanes in `hal-full.yml` and, through `.github/scripts/ci-setup.sh`, on the hosted Linux Quick/Full lanes and the board pre-command.

A host whose heap disappears or stops opening for the job user, for example after a BSP update, skips its DMA tests with a warning and stays green. On boards that must have a working heap, `scripts/on-target-run.sh` takes `HAL_ONTARGET_REQUIRE_DMA=1` (`REQUIRE_DMA=1` through `scripts/on-target-test.sh`). It then sets `HAL_TEST_REQUIRE_DMA=1` for every test whatever the check found, and fails the run up front as `NO-DMA` when the bundle's `tools/hal-preflight dma-heap` finds no usable heap, with its reason in the summary and in `dma-heap.log`. `hardware-test.yml` sets it per board entry from its `BOARD_DMA` table. The hosted lanes, the mutation legs and the CI board lane keep the behaviour the table describes.

The V4L2 capture-import tests (`crates/tensor/tests/vivid_capture_import.rs`) need the kernel's virtual capture driver, vivid. `.github/scripts/vivid-setup.sh`, also run from `ci-setup.sh`, installs `linux-modules-extra` for the hosted runner's kernel, loads vivid, opens its nodes and exports `HAL_TEST_REQUIRE_VIVID=1` only when they appear. When the archive has no modules package for the runner's kernel the tests skip and the step summary says why. It does nothing on boards and other self-hosted machines. Locally: `sudo modprobe vivid n_devs=2 node_types=0x1,0x1 multiplanar=1,2`.

A hosted-runner pass is **not** hardware validation. That heap is cached, cache-coherent system memory with no `/dev/dri` behind it, so it proves the DMA code paths run but says nothing about coherency (a missing end-of-access sync), CMA contiguity or GPU import. Only the board lanes cover those.

### DMA heap layouts

Every DMA test skips on a host without a usable heap, and the library falls back: a tensor or image allocated with no memory type lands in host memory, an explicit `TensorMemory::DmaBuf` request fails with `Error::IoError`, and `ImageProcessor` allocates and converts host images. `crates/tensor/tests/no_dma.rs`, `crates/image/tests/no_dma.rs` and `tests/test_no_dma.py` check that, and skip on a host with a heap. `HAL_TEST_REQUIRE_NO_DMA=1` turns their skip into a failure. On a host whose heap allocates, a failed DMA allocation fails the test that made it, in Rust and in Python.

`scripts/with-dma-heap-layout.sh <layout> <command>` runs a command as root of a new user and mount namespace, without `CAP_DAC_OVERRIDE`, with `/dev/dma_heap` rebuilt as one layout. It sets `HAL_TEST_DMA_HEAP_LAYOUT` to the layout, and `HAL_TEST_REQUIRE_NO_DMA=1` or `HAL_TEST_REQUIRE_DMA=1` to match it. The layouts with a heap mount one heap of this host under each name they use. A layout without a heap runs the command directly, with the same variables, when this user can open no heap and either `/dev/dma_heap` is missing or a user namespace cannot be created.

| Layout | `/dev/dma_heap` |
|--------|-----------------|
| `missing` | empty |
| `closed` | a `system` node the user cannot open |
| `not-a-heap` | a `system` node that is `/dev/null` |
| `system` | a working `system` heap |
| `cma` | a working `linux,cma` heap |
| `reserved` | a working `reserved` heap, the name the kernel gives a CMA area sized by `cma=` on its command line, and the system heap |
| `rockchip` | working `cma`, `cma-uncached` and `system` heaps |
| `cma-broken` | a `linux,cma` node that is `/dev/null`, and a working `system` heap |
| `uncached-broken` | a `linux,cma-uncached` node that is `/dev/null`, and a working `linux,cma` heap |

`make test-no-dma` runs the Rust workspace, dynamic-backend, C-API and Python tests under `missing`, `closed` and `not-a-heap`. `make test-dma-layouts` runs `crates/tensor/tests/dma_heap_layouts.rs`, which checks the memory, contiguity and errors each layout gives, under every layout against both tensor backends. The `linux-dma-layouts` job in `hal-full.yml` runs both on a hosted runner, after allowing unprivileged user namespaces and opening the runner's heap.

A DMA request larger than physical memory fails with `Error::AllocationFailed` without opening a heap; `dma::tests::a_request_larger_than_physical_memory_never_opens_a_heap` checks it with a hook that panics if a heap is opened. Below that limit the library allocates what it is asked for, so keep every DMA request in a test well under the memory available: the system heap allocates page by page, and its pages belong to no process, so the OOM killer ends other processes instead of the one allocating. In `edgefirst-tensor`'s unit tests a heap request larger than half of `MemAvailable` panics before a heap is opened. Do not probe a heap by hand with a request larger than memory. A CMA heap too small for a request is covered on hosts with a CMA heap by `a_contiguous_buffer_larger_than_the_cma_pool_fails` and `make test-dma-exhaustion`.

---

## Parallel Execution

Tests run in parallel. `cargo nextest` runs each test in its own process, as many at once as the host has CPUs, and `cargo test` uses libtest's default thread count. CI and the Makefile pass no `-j 1` to nextest. The nextest profiles in `.config/nextest.toml` do not retry a failed test, so each test runs once and a flaky test fails the lane.

A test that fails only in parallel has a bug: shared global state, a fixed temporary path or port, an environment variable it sets for other tests to read, device contention, or a timing assumption. Fix the test or the code rather than serializing it. A nextest test group with `max-threads = 1` is only for an exclusive device that a test cannot share, and `.config/nextest.toml` defines none today.

Hardware codec tests hold at most four codec sessions at once across every thread and process on the machine. Before a test opens a V4L2 or Media Foundation video codec, or a V4L2 JPEG device, it takes one slot per session it keeps open from `crates/codec/tests/common/sessions.rs`. Each slot is an exclusive `flock` on a file in the temp directory, and a test takes all its slots at once or waits. A Python test that opens a hardware codec is marked `@pytest.mark.codec_sessions(n)`, and `tests/conftest.py` takes its slots from the same files (`tests/codec_sessions.py`) for as long as it runs. A test that only needs a decoded fixture decodes it on the CPU engine: `set_engine(Engine::Cpu)` in Rust, and `EDGEFIRST_CODEC_ENGINE=cpu` for the Python image tests (`tests/image/conftest.py`), since `Engine::Auto` opens a V4L2 JPEG decoder even for a host-memory destination. The cap limits how many sessions the harness's parallelism opens on a many-core board. It is not a lock on the device: `video_concurrency.rs` opens two sessions at once on purpose, and the tests still run in parallel.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/299 -->
GL driver concurrency is handled by the HAL at run time, not by the test harness. The HAL picks a serialization policy per driver: `Full` on Vivante `galcore` (i.MX 8M Plus), Adreno (Linux KGSL), paravirtual GPUs and ANGLE, where every GL message in a process takes one global lock, and `LifecycleOnly` on Mali, V3D, Tegra and llvmpipe, where instances run GL concurrently. Separate test processes each open their own display. [`crates/image/ARCHITECTURE.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/ARCHITECTURE.md#gl-concurrency-model-serialization-policy) documents the policy.

`cargo test` runs a binary's tests as threads of one process, so tests must not share process state either. No test sets an environment variable another test reads. The GL processor, `ImageProcessor`, the decoder and kernels tier overrides and the D3D11 adapter read their variables through a lookup or a settings value that tests pass directly, and the V4L2 JPEG tests pick the CPU engine with `ImageDecoder::set_engine`. A test that checks a variable itself is the only test in its binary (`env_free`, `v4l2_probe_env`, `decoded_video_import`). The GL tests that drive the crate-internal `GLProcessorST` run it on a `GLProcessorThreaded` worker through a test hook, under the same per-driver lock as every other GL message. On a board, `scripts/on-target-run.sh` runs each test binary directly at libtest's default thread count; `HAL_ONTARGET_TEST_THREADS` sets another. The Full tier's board lane runs each `board-binaries` entry as one process with one test thread, through the shared `board-run` action.

Benchmarks are not tests. They run one at a time and on demand only: `make bench` locally, and `hardware-bench.yml` on the boards through `scripts/on-target-bench.sh`. No CI tier runs them. `ci.yml` only type-checks them (`make check-benchmarks`), and pytest deselects the `benchmark` marker by default.

---

## Running Tests Locally

### Native development (x86_64)

```bash
# 1. Run the full test suite (Rust + Python + C API) with coverage
make test

# 2. Rust tests only
make test-rust

# 3. Python tests only
make test-python

# 4. Rust tests manually with nextest
cargo nextest run --workspace --exclude edgefirst-python-tensor \
  --exclude edgefirst-python-codec --exclude edgefirst-python-image \
  --exclude edgefirst-python-decoder --exclude edgefirst-python-tracker --exclude edgefirst-python-kernels

# 5. Tests for a specific crate
cargo test -p edgefirst-image
cargo test -p edgefirst-codec
cargo test -p edgefirst-decoder
cargo test -p edgefirst-tensor
```

### Per-language workflows

Python: see
[`crates/python-common/TESTING.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/python-common/TESTING.md)
for the `maturin develop` + `pytest` + `slipcover` workflow.

C API: `make test-capi-modular` and `make test-capi-link` cover the six
libraries (`libedgefirst_{tensor,codec,image,decoder,tracker,kernels}`). Headers
live in each leaf's `include/edgefirst/*.h`.

On Windows the leaf tests compile, link and run the C programs under
`tests/c/` with MSVC. The harness finds `cl.exe` through vswhere and
`VsDevCmd.bat` itself, so any shell works — a plain PowerShell, Git
bash, or a Visual Studio developer shell, whose environment it uses
directly when one is already open. Discovery runs once per test
process and ends with a trivial program compiled and linked, so the
programs are built at the default test parallelism; each process
compiles into its own directory under `%TEMP%`.

It links the `target/debug/edgefirst_*.lib` a debug `cargo build` of
each leaf produces (the same `capi-libs` prerequisite
`make test-capi-modular` has). The build and the test run may use
different target directories: the harness looks in the one this test
binary was built into, then `CARGO_TARGET_DIR`, the workspace
`target/`, and the leaf's own `target/`.

```powershell
cargo build --manifest-path crates/tensor-capi/Cargo.toml --target-dir target
cargo test  --manifest-path crates/tensor-capi/Cargo.toml --target-dir target
```

Every skip names what was not compiled and why — the command that
failed and what the compiler printed, the directories a missing
library was looked for in, or the artifact that is older than `src/`.
A stale library in one candidate directory is passed over for a fresh
one in another, and reported only when no directory holds a fresh copy.
A host with no MSVC skips; a compile, link or run failure with a
working MSVC fails the test with the compiler's own diagnostic. So does
an aborting `assert()`, rather than a Windows Error Reporting dialog
the harness would then wait on: it sets `SEM_FAILCRITICALERRORS |
SEM_NOGPFAULTERRORBOX`, which the programs inherit.

Each test process compiles into `%TEMP%\edgefirst-capi-c-<pid>`, left
behind so a failing program can be re-run by hand from the path its
diagnostic names; the next run removes the directories of processes
that have exited.

`tests/c/test_d3d11.c` allocates a Direct3D 11 texture tensor on the
default adapter; set `EDGEFIRST_D3D11_ADAPTER=warp` on a host without
a GPU, as CI does, and `EDGEFIRST_ALLOW_SOFTWARE_GL=1` with it, or the
GL engine refuses the software renderer and image-capi's
`test_cross_library.c` converts into a host destination that hands
back no fence.

### On-demand Ultralytics discovery test

`tests/decoder/test_ultralytics_discovery.py` runs the Ultralytics
schema-inference API (`edgefirst.decoder.infer_ultralytics_schema`) against
real exports, plus a few unsupported task exports (pose, classify, OBB) to
confirm those fail gracefully with a typed error rather than a crash or a
wrong schema. It is the only test in the suite that exercises the
exporter's actual output conventions instead of captured fixtures.

This repository ships no Ultralytics code and no script that installs it.
The decoder is an independent Rust implementation that reads the *models*
those tools export — nothing upstream is vendored, linked, or
redistributed here. To run this test, export the models yourself with your
own Ultralytics installation and point the test at them:

```bash
# In your own environment, not a project one:
yolo export model=yolov8n.pt format=onnx imgsz=640
yolo export model=yolov8n.pt format=tflite imgsz=640            # -> yolov8n.tflite
yolo export model=yolov8n.pt format=tflite imgsz=640 int8=True data=coco8.yaml
# ...and the same for yolo11n / yolo26n, plus the -seg variants.
```

Name the plain TFLite export `<model>_float32.tflite` (the exporter only
adds a suffix for `int8=True`), put everything in one directory, and set
`EF_ULTRALYTICS_EXPORTS` to it — it defaults to `.ultralytics-exports/`,
which is git-ignored. Any model the test cannot find is skipped, not
failed, so a partial set is fine.

The matrix below is what the committed fixtures were captured from, which
is not every combination the API supports:

| Family | ONNX det | ONNX seg | TFLite det (f32/int8) | TFLite seg (f32/int8) |
|---|---|---|---|---|
| YOLOv8 | ✅ | ✅ | ✅ / ✅ | ✅ / ✅ |
| YOLO11 | ✅ | ✅ | — | — |
| YOLO26 | ✅ | ✅ | ✅ / — | — |

The gaps are deliberate rather than unnoticed: YOLO11 shares YOLOv8's
pre-NMS head and export conventions exactly (both infer as
`decoder_version: yolov8`), so its TFLite exports would re-cover the
YOLOv8 TFLite path. The one genuinely uncovered combination is **YOLO26
segmentation on TFLite** — end-to-end plus prototypes plus `[0,1]` box
normalization — which no export in this matrix exercises together. Every
combination in the table is also covered offline by a captured fixture
(`crates/decoder/testdata/infer/`), asserted field by field.

```bash
source venv/bin/activate && maturin develop -m crates/python-decoder/Cargo.toml && \
  EF_ULTRALYTICS_EXPORTS=/path/to/exports \
  pytest tests/decoder/test_ultralytics_discovery.py -m ultralytics -v
```

It is excluded from CI by default (`addopts = "-m 'not benchmark and not
ultralytics'"` in `pyproject.toml`): it needs exported model files that
only a developer with their own Ultralytics installation can produce, which
is not something CI should carry. Run it locally after touching `infer.rs`,
or when the export conventions change upstream. Everything it covers is
also covered offline by the captured fixtures, which CI does run.

### Disabling hardware backends

Use environment variables to isolate tests to specific backends:

| Variable | Effect |
|----------|--------|
| `HAL_TEST_REQUIRE_DMA=1` | Fail, rather than skip, any DMA test that finds no usable heap. Set by the DMA heap probe when it allocates, and on a board by `HAL_ONTARGET_REQUIRE_DMA=1`. See [CI guard against silent DMA skips](#ci-guard-against-silent-dma-skips) |
| `HAL_TEST_REQUIRE_NO_DMA=1` | Fail, rather than skip, any test of behaviour without a DMA heap that finds a usable one. Set by `scripts/with-dma-heap-layout.sh` for a layout without a heap. See [DMA heap layouts](#dma-heap-layouts) |
| `HAL_TEST_DMA_HEAP_LAYOUT=<layout>` | The `/dev/dma_heap` layout `scripts/with-dma-heap-layout.sh` built; `dma_heap_layouts.rs` skips without it. See [DMA heap layouts](#dma-heap-layouts) |
| `HAL_ONTARGET_REQUIRE_DMA=1` | On a board, `scripts/on-target-run.sh` sets `HAL_TEST_REQUIRE_DMA=1` whatever the heap probe found, and fails the run as `NO-DMA` when the probe cannot allocate. See [CI guard against silent DMA skips](#ci-guard-against-silent-dma-skips) |
| `HAL_TEST_REQUIRE_VIVID=1` | Fail, rather than skip, the vivid capture-import tests when no vivid node is found. See [CI guard against silent DMA skips](#ci-guard-against-silent-dma-skips) |
| `HAL_TEST_REQUIRE_NVJPEG=1` | Fail, rather than skip, the nvJPEG decode test (`crates/image/tests/nvjpeg_decode.rs`) when libnvjpeg, the CUDA runtime or a CUDA-backed destination is missing. The board lane sets it on a board with `libnvjpeg.so.12` in a CUDA toolkit |
| `EDGEFIRST_FORCE_BACKEND=cpu` | Force CPU-only image processing |
| `EDGEFIRST_FORCE_BACKEND=opengl` | Force OpenGL backend |
| `EDGEFIRST_FORCE_BACKEND=g2d` | Force G2D backend |
| `EDGEFIRST_DISABLE_GL=1` | Disable OpenGL even when hardware is present |
| `EDGEFIRST_DISABLE_G2D=1` | Disable G2D even when hardware is present |
| `EDGEFIRST_FORCE_TRANSFER=pbo` / `=dmabuf` / `=sync` | Force GL transfer backend |
| `EDGEFIRST_ALLOW_SOFTWARE_GL=1` | Accept a software renderer (llvmpipe/swrast) instead of rejecting it. The `software-gl-coverage` CI lane sets this; on a board it means the hardware GL stack failed to come up |
| `EDGEFIRST_GL_SERIALIZE=full` / `=lifecycle` | Pin the GL serialization policy instead of letting the driver probe choose |
| `EDGEFIRST_NV_CONVERT_PATH=sampler` / `=shader` / `=auto` | Force the NV12/16/24 GPU conversion path |
| `EDGEFIRST_GL_NO_NV_HW_FILTER=1` | Resize NV12/16/24 with the shader-filtered program instead of the hardware-filtered one (diagnostic; tests reach it per processor) |

Example — run tests without any GPU backend:

```bash
EDGEFIRST_DISABLE_GL=1 EDGEFIRST_DISABLE_G2D=1 \
  cargo test --workspace
```

### Opt-in test variables

| Variable | Effect |
|----------|--------|
| `EDGEFIRST_ENABLE_NVJPEG=1` | Opts the nvJPEG decode cells into the codec benchmark on Jetson. Off by default because the library is not on the standard loader path (`make bench-nvjpeg` sets both this and `LD_LIBRARY_PATH`). |

---

## Mutation Testing

`.github/workflows/mutants.yml` runs [cargo-mutants](https://mutants.rs) every night. It breaks the code on purpose (`+` becomes `-`, a function body becomes `Ok(())`) and re-runs the tests; a mutant the suite still passes with is a **survivor**, usually a line some test executes but nothing asserts on.

### Legs and corpora

A mutant is a property of the code as compiled, so the sweep runs on four legs:

| Leg | Runner | Packages | What only this leg compiles |
|-----|--------|----------|-----------------------------|
| linux-x86_64 | `ubuntu-24.04` | tensor, decoder, tracker, kernels | x86_64 arms |
| linux-arm64 | `ubuntu-24.04-arm` | tensor, decoder, tracker, kernels | the NEON kernels in `edgefirst-kernels` |
| macos-arm64 | `macos-latest` | tensor | `iosurface*.rs` and the Apple arms |
| windows-x86_64 | `windows-latest` | tensor | `d3d11/**` (on the WARP adapter) and the Windows arms |

The decoder, tracker and kernels have no `target_os` code, so they run on the Linux legs only. That makes two corpora, each cut into shards: `edgefirst-tensor` (16 shards, 2 a night, on all four legs) and decoder + tracker + kernels (48 shards, 6 a night, on the Linux legs). Every leg runs the same shard indices of a corpus on the same night, so the roll-up can compare legs mutant by mutant. Both sweep their corpus in 8 nights. The Linux legs run `.github/scripts/dma-heap-setup.sh` first, so DMA tests run and are required wherever the runner's heap allocates.

### How the roll-up decides

`.github/scripts/mutants_summary.py` merges the shards. cargo-mutants mutates source text and has no cfg awareness, so for each leg it first marks a mutant **unbuilt** when:

- the build phase left the mutated crate `Fresh` (the file is not in that target's dependency graph);
- the file's `mod` declaration chain is cfg'd out for the leg's target and features; or
- the mutated line sits inside a `#[cfg(...)]` item, statement, field, arm or block, or under a file-level `#![cfg(...)]`, that is false for the leg.

A mutant caught on any leg is caught. One built on no leg is listed per file under "not built" and never counted. Otherwise it survived if every leg that built it missed it. The job **fails** on any such survivor, and also when a leg left unbuilt a file its target compiles (a Windows leg with `d3d11/**` unbuilt means the leg is broken). Timeouts are reported, not gated. Until coverage catches up, red is expected and the survivor list is the work queue.

### Equivalent mutants

Some mutants cannot be killed: `|` to `^` on bit flags that never overlap, a fallback no input reaches, a function every implementor overrides. Prefer deleting the dead code. For what remains:

- **A whole function that is equivalent** (a serde `expecting`, a `Debug` impl nothing asserts on): annotate it in the source with a one-line reason.

  ```rust
  // Only reached by serde's error path; the message is not part of the contract.
  #[cfg_attr(test, mutants::skip)]
  fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { ... }
  ```

  The `mutants` crate is a dev-dependency only, so the attribute is inert in release builds and absent from the SBOM.
- **A single mutation inside a function whose other mutants are killable**: add a regex to `exclude_re` in `.cargo/mutants.toml`, one entry per mutation, each with a comment saying why it is equivalent. The attribute is function-granular and would hide the killable mutants too.

Files no leg compiles at all go in `exclude_globs` in the same file (`ahardwarebuffer.rs` today, since there is no Android runner).

### Running it locally

cargo-mutants reads `.cargo/mutants.toml` automatically. Mutate one file in place and run its crate's tests:

```bash
cargo install cargo-mutants --locked
cargo mutants -p edgefirst-tensor --file crates/tensor/src/blob.rs --in-place
# List without building:
cargo mutants -p edgefirst-tensor --file crates/tensor/src/blob.rs --list
```

`--in-place` edits your working tree and restores each file afterwards; do not interrupt it with uncommitted work in the same files. Results land in `mutants.out/` (`missed.txt`, `caught.txt`, `outcomes.json`). To prove a DMA-only kill is not a skip, run with `HAL_TEST_REQUIRE_DMA=1`; see [`crates/tensor/TESTING.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/TESTING.md#special-requirements).

The roll-up can be run over downloaded artifacts from the repo root: `gh run download <run-id>`, then `python .github/scripts/mutants_summary.py --shards <dir>`.

---

## Cross-Compilation and On-Target Testing

The project primarily targets ARM64 embedded Linux (NXP i.MX 8M Plus,
i.MX 95). Tests that exercise DMA or GPU acceleration must run on
physical hardware.

**Three ways to reach hardware.** The CI hardware lane runs a selection of
GPU/DMA binaries on five boards for every `ci:full` PR. The
[on-demand fleet workflows](#on-demand-fleet-runs) run the whole suite, or the
benchmarks, on any boards of the self-hosted fleet you name. This script runs
the whole suite over ssh on any board you can reach, which is how you catch
behaviour that differs by SoC on hardware the fleet does not have, and how a
new board is validated before it is given a fleet label. The workflow and the
script run the same bundle and the same board-side script, so their results
reproduce each other. A macOS or x86_64 development host cannot exercise
DMA-BUF, G2D or embedded GL at all, so a green local run says very little
about a change to those paths.

### The one command

Hosts are yours to supply — the script has no built-in list. Anything
reachable by `ssh <host>` works; put the connection details in
`~/.ssh/config`.

```bash
./scripts/on-target-test.sh imx95-frdm imx8mp-frdm rpi5-hailo
EDGEFIRST_TARGETS="imx95-frdm orin-nano" ./scripts/on-target-test.sh
CRATES="edgefirst-tensor" ./scripts/on-target-test.sh imx95-frdm
```

[`scripts/on-target-test.sh`](https://github.com/EdgeFirstAI/hal/blob/main/scripts/on-target-test.sh)
probes each host, cross-builds one bundle per architecture with
[`scripts/on-target-bundle.sh`](https://github.com/EdgeFirstAI/hal/blob/main/scripts/on-target-bundle.sh)
(test binaries, the C-API libraries and the two-library C program, merged
`testdata/`), copies it to each host (rsync, or tar over ssh on an image
without rsync), and runs the bundle's own
[`scripts/on-target-run.sh`](https://github.com/EdgeFirstAI/hal/blob/main/scripts/on-target-run.sh)
there: each binary at libtest's default thread count (see [Parallel Execution](#parallel-execution)), then the C-API
gates, then the Python codec tests. Those run on the bundle's own wheels, pytest and numpy under `python3 -S`, so nothing installed on the board, in its system or user site-packages, changes what they import. The bundle carries numpy for CPython 3.11 to 3.14 and the test skips, with the reason, on a board whose python3 is older or has no matching numpy. It prints a pass/fail/skip matrix with each host's passed, failed and
ignored test totals. Logs, `capabilities.txt` and `summary.json` land in
`target/on-target-results/<host>/`. It exits non-zero if any host reported a test failure, and also if a host ran no tests at all — reported as `NO-TESTS` rather than `PASS`, since a run that exercised nothing is not evidence. An unreachable host is reported as `UNREACHABLE` and does not mask a real failure elsewhere. So is a host another run is already using, as `BUSY`: each run holds a lock on the host (`<REMOTE_DIR>.lock` on the board, with the holder's name) for the whole deploy, run and fetch, because two runs against one host share its remote directory and its local results directory and would read back each other's results. A run releases only a lock whose owner file still names it, so it never removes one another run took. A lock left by a killed run is removed with the command the `BUSY` line prints, or by the board's next reboot.

A few details worth knowing:

- **Binaries come from cargo's JSON output**, not a `<hash>` glob. Globbing picks up stale binaries from earlier builds, so a run can test code other than what was just built.
- **Builds use the project's declared glibc floor** (2.35 — see
  [README § Toolchain and Platform Floors](https://github.com/EdgeFirstAI/hal/blob/main/README.md#toolchain-and-platform-floors)),
  so one binary set runs on every supported target. It is a chosen policy,
  not something derived from whichever hosts happen to answer; building
  against a newer glibc links symbols an older loader cannot resolve, and
  that failure shows up only at run time on the oldest device you own.
  Override for a one-off with `GLIBC=<version>`.
- **Per-host behaviour is probed, not named.** The run arms the gates the CI
  board lane arms from what the host has: `HAL_TEST_REQUIRE_GL=1` on a host
  with a DRM render node, and `HAL_TEST_REQUIRE_DMA=1` when the bundle's
  `tools/hal-preflight dma-heap` finds a DMA heap that allocates or one
  that is present but fails, so a GL stack or heap that should work and
  does not fails the run instead of skipping. A heap that refuses
  permission prints a warning and lets the DMA tests skip. `REQUIRE_GPU=1` also fails a host with no render node at all, as
  `NO-GPU`, where every GPU test would otherwise skip. `REQUIRE_DMA=1` does the
  same for the DMA heap: it arms `HAL_TEST_REQUIRE_DMA=1` whatever the probe
  found and fails a host whose probe cannot allocate as `NO-DMA`. Without it,
  a host whose heap does not allocate skips its DMA tests with a warning.
- **The DMA-BUF and G2D suites always build.** They probe for the hardware at
  run time and report `SKIPPED` without it; on a board the require gates turn
  that skip into a failure: `HAL_TEST_REQUIRE_DMA=1` when the DMA heap
  allocates or `REQUIRE_DMA=1` is set, `HAL_TEST_REQUIRE_G2D=1` when `libg2d.so.2` is installed. Both are
  armed automatically by `scripts/on-target-run.sh` and the CI board lane.
  `FEATURES` still reaches any other feature-gated test; spell a feature that
  is not shared by every selected package as `<pkg>/<feature>`. It applies to
  the test build only, not to the C-API leaves.
- **`FILTER` matches the test function, not the file.** It is handed to each test binary as a test-*name* filter, so a filter named after the source file — `FILTER=convert_span_feed_fields` for a test declared `fn the_convert_span_records_the_feed_fields()` — matches nothing, and every binary runs zero tests while exiting zero. That is reported as `NO-TESTS` with a non-zero exit rather than `PASS`. Check the executed count, not just the result column.

### On-demand fleet runs

Two `workflow_dispatch` workflows run on the self-hosted board fleet, one
job per board entry:

- [`hardware-test.yml`](https://github.com/EdgeFirstAI/hal/blob/main/.github/workflows/hardware-test.yml) — the whole on-target suite plus the C-API gates, with the G2D require gate armed from what each board has, `require-gpu` failing a board that has no render node, and the DMA gate set per board entry by the workflow's `BOARD_DMA` table: an entry marked `1` must have a heap that allocates or fails as `NO-DMA`, an entry marked `0` (orin-nano, which has no DMA heap) arms the gate only when its probe allocates. An entry missing from the table fails the plan job, so a new board entry needs a line there.
- [`hardware-bench.yml`](https://github.com/EdgeFirstAI/hal/blob/main/.github/workflows/hardware-bench.yml) — every benchmark case of [`scripts/on-target-bench.sh`](https://github.com/EdgeFirstAI/hal/blob/main/scripts/on-target-bench.sh); see [BENCHMARKS.md § Running Benchmarks](https://github.com/EdgeFirstAI/hal/blob/main/BENCHMARKS.md#running-benchmarks).

A board entry is a runner label, or labels joined by `+` that one runner must
all carry (`imx95-frdm+ara240`). The default, `imx8mp-evk, imx95-evk, rpi5,
orin-nano, iq9075-evk, sl1680-luna, rk3588-cm3588, mt8390-tungsten`, is one board per SoC for general HAL work: the EVK
where a family has other carriers, since FRDM boards are kept for Ara240 work
and vendor carriers for vendor tests. The summary names the runner that ran
each entry. An entry no online runner can serve is listed as unavailable
rather than queued for 24 hours, when the `FLEET_RUNNERS_TOKEN` organisation
secret (read access to self-hosted runners) is set. Board prerequisites and
how a new board is validated before it gets a label are on the Confluence
page "Self-Hosted Runner Fleet Inventory".

### Known-issue audit

Every row of [`ISSUES.md`](https://github.com/EdgeFirstAI/hal/blob/main/ISSUES.md) has a probe that re-proves it on hardware. A probe runs twice: with the workaround on, where it must pass, and with the workaround off, where a board that still has the bug shows the failure the issue documents. Probes are `#[ignore]`d tests named `known_issue_*`, in each crate's `tests/known_issue_*.rs`, built only with the `known-issues` cargo feature. That feature also compiles the switches that turn a workaround off (`edgefirst_tensor::known_issue`) and the code each switch selects; without it the switches are constant `false` and that code is not built, so no shipped build can disable a workaround. With a workaround off the library deliberately takes a path known to fail on some hardware or software versions, and those paths are not covered by tests: the feature is for development and testing only.

[`known-issues/probes.json`](https://github.com/EdgeFirstAI/hal/blob/main/known-issues/probes.json) lists the probes: the issue, the boards it applies to, the command, the environment for each mode, how the bug shows (`fail`, `crash`, `hang` or an output pattern), the timeout, whether the `off` mode can wedge the board (`hang_risk`), and whether it leaves a device unusable until the board reboots (`reboot_after_off`). A benchmark probe times the path a platform avoids against the one it prefers and reports a metric for each. `bug` may be a list when an issue documents more than one symptom, and a probe with `"workaround": false` documents a problem the code does not work around, so it runs once.

```bash
# Build the audit bundle, park each board's CI runner, run, fetch, restore.
./scripts/known-issues-sweep.sh imx95-evk=<ssh-host> rpi5=<ssh-host>
ISSUES="306 317" ./scripts/known-issues-sweep.sh imx95-evk=<ssh-host>

# On a board, from a deployed bundle:
./scripts/known-issues-audit.sh --board imx95-evk --list
./scripts/known-issues-audit.sh --board imx95-evk --issue 306 --out /tmp/report

# On the development host, from a checkout:
cargo test --release -p edgefirst-image --features known-issues --no-run
./scripts/known-issues-audit.sh --board linux-x86_64 --bin-dir target/release/deps
```

[`scripts/known-issues-sweep.sh`](https://github.com/EdgeFirstAI/hal/blob/main/scripts/known-issues-sweep.sh) takes `<board>=<ssh-host>` pairs, where `<board>` is a board name from the manifest. It takes the same per-host lock as `on-target-test.sh`, leaves a board alone when its CI runner is executing a job, stops the runner service for the run and starts it again afterwards, and writes `target/known-issues-audit/<board>/report.json` with one log per probe and mode. [`scripts/known-issues-audit.sh`](https://github.com/EdgeFirstAI/hal/blob/main/scripts/known-issues-audit.sh) is the board-side runner; it needs `python3` 3.8 or newer.

| Verdict | Meaning |
|---------|---------|
| `reproduced` | `on` passed and `off` showed the documented failure |
| `not-reproduced` | `on` and `off` both passed |
| `workaround-ineffective` | `on` showed the documented failure |
| `different-failure` | `off` failed, but not the way the issue documents |
| `measured` | a benchmark produced a metric in both modes |
| `error` | `on` failed, the probe ran no test, or its binary is missing |
| `skipped` | hang risk without `ALLOW_HANG=1`, hardware the board lacks, or the probe's own skip; `reason` says which |

Probes marked `hang_risk` are skipped unless `ALLOW_HANG=1` (`--allow-hang` on the board). The mark covers a probe whose `off` mode can wedge the GPU or makes a kernel driver fault. Run them one probe at a time (`IDS=<id>`), one board at a time, with someone able to power-cycle it. A GPU wedged in an uninterruptible wait survives `SIGKILL` and hangs every later GPU process until the board reboots. So when a hang-risk probe hangs, a probe marked `reboot_after_off` runs its `off` mode, or any probe leaves a process that cannot be killed, the runner skips the board's remaining probes and writes `needs_reboot` into the report, and the sweep reports the board as `NEEDS-REBOOT` and leaves its CI runner service disabled. It does the same when an `ALLOW_HANG=1` run is interrupted or ends without a readable report. Reboot the board, check that it works, enable the service again (`systemctl enable --now <unit>`), then run the next probe. One `not-reproduced` is evidence, not a decision: a workaround is a removal candidate only when every board its issue lists reports it on current software.

### What a given board can actually exercise

The script records each host's device nodes to
`target/on-target-results/<host>/capabilities.txt`. Read it before
concluding anything — hardware absence is common and not always obvious:

- A kernel built **without `CONFIG_DMABUF_HEAPS`** has no `/dev/dma_heap`
  at all and never will (Tegra-based boards are the usual case). Their
  zero-copy path is a vendor allocator plus CUDA, not DMA-BUF. That is a
  property of the kernel, not a setup gap.
- `/dev/dma_heap/*` is often **root-only**, so an unprivileged run gets
  `EACCES` and `is_dma_available()` returns false even though the node
  exists. A udev rule granting a group access fixes it.
- On a **Synaptics SL1680 under Torizon OS** every heap is root-only, and
  the CMA heap is named `reserved`. The README's Synaptics SL1680 on
  Torizon OS section has the udev rule; with it, the DMA heap check
  allocates and the run sets `HAL_TEST_REQUIRE_DMA=1`. The board has
  no `nm`, `readelf` or `c++filt`, so `check-single-home.sh` reports a skip.

In both cases the DMA tests skip and the suite still reports green.

### Reading the results

A **skip is not a pass.** Each board's `capabilities.txt` records the
device nodes present, so a skipped hardware test is attributable to a named
missing node. When reporting on-target results, say which board skipped
what and why — never summarise a run that skipped every DMA test as
"passing".

### Skips are warnings, unexpected allocation failures are failures

A test that cannot exercise what it tests reports a **warning**, never a silent pass:

- **Report a skip with `report_skip`.** It writes `WARNING: SKIPPED: <reason>` straight to stderr. libtest and nextest capture `println!`/`eprintln!` and show it only for failing tests, and `log::*` goes nowhere without a logger, so neither may announce a skip. The shared implementation is `crates/tensor/tests/support/outcome.rs`, `#[path]`-included wherever a crate's `test_support` cannot be reached.
- **An allocation that the host should serve must not skip.** `outcome::allocated(result, what, Expect::Succeeds)` fails the test on an error. Only an allocation that can legitimately fail on this host, named by `Expect::MayFail("<why>")`, skips with a warning. A DMA-BUF allocation is `Expect::Succeeds` whenever the heap probe says the heap is usable (`expect_dma`, or `dma_allocated` in `edgefirst-image`/`edgefirst-tensor`), so a usable heap that fails to allocate is a bug, not a skip. Plain host memory is always `Succeeds`.
- **`HAL_TEST_REQUIRE_*` turns a missing capability into a failure** on lanes that are meant to have it (see the guards above).

The warnings are audited, not just counted. The shared `test-report` action reads JUnit reports and test logs and writes to the step summary the tests skipped at run time with their reasons (`WARNING: SKIPPED:` lines and pytest skips), the tests not run (ignored, or filtered out by nextest), and the other `WARNING:` lines, with one annotation per distinct skip reason. It runs after every `hal-full` test job, in the hardware-test summary, and in the shared workflows after the Quick and Full nextest steps. On a board, the shared `board-run` action lists each binary's passed, failed, ignored and skipped counts, raises the same warnings, uploads the logs as `test-logs-<board>`, and fails a binary that ran no tests. The `ci-gate` summary lists every CI job and its result, warns when a draft pull request skipped them all, and names the jobs a ready pull request skipped. `scripts/on-target-run.sh` counts skips per binary and writes the distinct warnings to `warnings.txt` in the results directory. Cross-check a skipped hardware test against the board's `capabilities.txt` before claiming a path was exercised.

### Manual fallback

If you need to run a single binary by hand:

```bash
cargo-zigbuild test --target aarch64-unknown-linux-gnu.2.35 --release --no-run \
  -p edgefirst-tensor -p edgefirst-image
rsync -az target/aarch64-unknown-linux-gnu/release/deps/<binary> testdata imx95-frdm:/tmp/hal-tests/
ssh imx95-frdm 'cd /tmp/hal-tests && EDGEFIRST_TESTDATA_DIR=$(pwd)/testdata ./<binary>'
```

The `python-*` crates are excluded from cross-builds — PyO3 requires a
target Python installation.

**Cross-compiling the dynamic backend's tests** (`dynamic_primitives`,
`protocol_roundtrip`, and the rest of `make test-tensor-dynamic`'s
`DYNAMIC_TEST_TARGETS`) needs one more step: these link against
`libedgefirst_tensor.so`, cross-built from `crates/tensor-capi`, not the
plain `edgefirst-tensor` rlib. Under the dynamic cfg, `crates/tensor/build.rs`
links the crate's test binaries against it, honouring `EDGEFIRST_TENSOR_LIB_DIR` when set,
otherwise it derives the search path from `OUT_DIR` (the
`target/<target-triple>/<profile>` layout `cargo-zigbuild` itself produces)
— so cross-building this lane needs no hand-rolled `RUSTFLAGS`:

```bash
cargo-zigbuild build --target aarch64-unknown-linux-gnu.2.35 \
  --manifest-path crates/tensor-capi/Cargo.toml --target-dir target
cargo-zigbuild test --target aarch64-unknown-linux-gnu.2.35 --no-run \
  --config .cargo/tensor-dynamic.toml -p edgefirst-tensor \
  --test dynamic_primitives
```

Set `EDGEFIRST_TENSOR_LIB_DIR` to the directory containing
`libedgefirst_tensor.so` only when the producer build landed somewhere the
derived path can't find on its own (a different `--target-dir`, or a `.so`
fetched from elsewhere).

CI automates this flow in the Full tier (`ci.yml` + shared `rust-full.yml`)
when the PR carries `ci:full` or `ci:hardware`.
The aarch64 host archives instrumented `edgefirst-image` (opengl, G2D and DMA
test formats) and `edgefirst-tensor` as `nextest-archive-aarch64`, plus
`rust-llvm-cov-aarch64` objects. The board downloads `ci-testdata` and runs each `board-binaries` entry from the archive as one process with one test thread. Coverage profraw is merged into
`coverage-hardware.lcov`.

### iOS (build + lint the native Rust API only)

This repo's mobile responsibility on iOS is the native Rust API compiling
and linting clean for `aarch64-apple-ios` (device) and
`aarch64-apple-ios-sim` (simulator) — not a C artifact, not link-closure
validation, not runtime testing. `mobile-sdk` binds to these crates
directly via boltffi and owns everything above that line, including
validating the link closure against the ANGLE xcframeworks and the Apple
system frameworks (`IOSurface`, `CoreFoundation`, `Metal`) the HAL
references.

```bash
cargo clippy --target aarch64-apple-ios --workspace \
  --exclude gpu-probe --exclude edgefirst-python-tensor --exclude edgefirst-python-codec --exclude edgefirst-python-image --exclude edgefirst-python-decoder --exclude edgefirst-python-tracker --exclude edgefirst-python-kernels --exclude edgefirst-python-common --exclude edgefirst-bench \
  -- -D warnings
cargo build --target aarch64-apple-ios --release \
  -p edgefirst-tensor -p edgefirst-image -p edgefirst-codec -p edgefirst-decoder -p edgefirst-tracker
```

This `cargo build` succeeds without the ANGLE xcframeworks present — see
[README.md § How the GL backend resolves ANGLE on iOS](https://github.com/EdgeFirstAI/hal/blob/main/README.md#how-the-gl-backend-resolves-angle-on-ios).
`scripts/fetch-angle.sh` remains for the macOS test lane's own coverage of
the ANGLE-backed GL path; it is unrelated to iOS build verification.

---

## Validating Optimizations

This section is the **testing-level reference** for the
[Optimization Guide in README.md](https://github.com/EdgeFirstAI/hal/blob/main/README.md#optimization-guide).
Each rule in that guide has a corresponding way to verify your
integration follows it; this section documents those techniques.

### Verifying EGL image cache hits

The OpenGL backend's EGL image cache emits a summary log line at process
shutdown. Run any test or benchmark with
`RUST_LOG=edgefirst_image=debug`:

```bash
RUST_LOG=edgefirst_image=debug \
  cargo test -p edgefirst-image --test ... 2>&1 | tee cache.log
```

Look for the final line:

```text
EglImageCache stats: 999 hits, 1 misses, 1 entries remaining
```

A correctly-tuned camera pipeline reaches steady state with **misses ≈ pool depth** (one miss per unique physical buffer) and **hits ≈ frame count**. If `misses` grows linearly with frame count, review the cache key (Rule 3 in the Optimization Guide).

Churned tensor objects are not a source of misses: identities are derived from the buffer's system key and entries outlive the tensor that produced them, so a buffer re-imported fresh every frame hits the entry the first frame created. Misses that keep climbing point at the *key* rather than the tensor's lifetime — a geometry change (`configure_image` reusing a pool buffer at a new size), or a working set larger than `EDGEFIRST_EGL_CACHE_CAPACITY` evicting entries before they are reused.

### Verifying backend selection

The active backend is logged at `info` level when
`ImageProcessor::new()` succeeds:

```text
Shared EGL display initialized: kind=Wayland, transfer=DmaBuf
```

This `transfer=` field is the **initial EGL display capability probe**
and reports only `DmaBuf` or `Sync`. The effective transfer backend used
for conversions (after `Sync -> Pbo` upgrade and any
`EDGEFIRST_FORCE_TRANSFER` override) is logged when the GL converter is
created:

```text
GLConverter created (transfer=Pbo)
```

To confirm the final backend being exercised, set the corresponding
environment variable from the table below and re-run with
`RUST_LOG=edgefirst_image=debug`.

| Variable | Effect | Use to verify |
|----------|--------|---------------|
| `EDGEFIRST_FORCE_BACKEND=cpu` | CPU only — no GPU code path | Code paths that should never crash without a GPU |
| `EDGEFIRST_FORCE_BACKEND=opengl` | OpenGL only — no G2D, no CPU fallback | GL backend correctness |
| `EDGEFIRST_FORCE_BACKEND=g2d` | G2D only — fails on non-i.MX | G2D-specific format pairs |
| `EDGEFIRST_FORCE_TRANSFER=pbo` | PBO transfers even when DMA-buf is available | PBO path on Linux with DMA-buf hardware |
| `EDGEFIRST_FORCE_TRANSFER=dmabuf` | DMA-buf transfers; fails if EGLImage import fails | DMA-buf path on systems where it normally falls back |
| `EDGEFIRST_FORCE_TRANSFER=sync` | Memcpy upload/readback via `glTexImage2D` / `glReadPixels` | Non-zero-copy baseline; useful for measuring fast-path cost |

**The four PBO correctness gates need none of these.** They allocate through
`GLProcessorThreaded::create_pbo_image`, which returns a PBO regardless of what
the host's DMA-BUF import can do, and each asserts its route positively through
`convert_stats()` — one PBO source feed, zero CPU uploads, zero imports — so a
GL decline is a hard failure rather than a quiet CPU-fallback pass. They are
plain `--lib` tests and therefore already in the default run on every lane, and
they pass unforced, under `EDGEFIRST_FORCE_TRANSFER=pbo`, and under
`EDGEFIRST_FORCE_TRANSFER=dmabuf` alike:

```bash
cargo test -p edgefirst-image --lib -- --exact \
  opengl_headless::tests::gl_tests::a_pbo_view_source_converts_its_own_region_gl \
  opengl_headless::tests::gl_tests::a_pbo_view_source_converts_its_own_region_to_f32_gl \
  opengl_headless::tests::gl_tests::a_padded_pbo_source_does_not_shear_the_f32_upload \
  opengl_headless::tests::gl_tests::a_padded_pbo_destination_is_written_at_its_own_pitch
```

A GL test that compares against a CPU-computable expectation must assert `convert_fallback_count()` or its route, or it can pass without touching the GPU.

### Warm up before measuring

The first few frames through a pipeline pay one-time costs that do not
recur in steady state: the EGL image cache populates from cold, GPU
shaders are JIT-compiled and cached by the driver, and any DMA-BUF
import that succeeds at the API level still pays its first
`eglCreateImageKHR` round trip. If a benchmark starts timing on frame
0, the first measurement is biased upward by these one-time costs and
the distribution's tail is dominated by them.

The canonical pattern is to run a small warm-up loop on the same
fixtures used by the measurement loop, with the **same tensors**, the
**same decoder**, and the **same `ImageProcessor`** that the measurement
will use:

```rust
// Warm-up — same objects, results discarded
for path in fixture_paths.iter().take(WARMUP_FRAMES) {
    backend.process_one_image(path)?;
}

// Measurement — caches are now warm, GL shaders JIT-cached
for path in fixture_paths {
    let t0 = Instant::now();
    backend.process_one_image(path)?;
    record_latency(t0.elapsed());
}
```

A typical warm-up depth is 3–5 frames for the cache itself plus enough
frames to span one full buffer-pool rotation (e.g. 9 for the i.MX 8M
Plus VPU's 1080p pool). Allocate any new tensor objects **before** the
warm-up phase, not between warm-up and measurement, or the measurement
will see a fresh `BufferIdentity` and miss its own warmed cache.

### Regression testing for tensor reuse

To catch regressions where a caller starts allocating a tensor per
frame, gate the test on the cache miss count reported in the
`EglImageCache stats` log line. The pattern below is illustrative — the
`alloc_count()` accessor is **not** a stable public API. In practice,
capture the log output and parse the `H hits, M misses` summary, or use
the `bench_preproc` reuse variant as the regression baseline.

```rust
// Illustrative — alloc_count() is shown for clarity, not as a real API.
// In a real test, parse the EglImageCache stats log line instead.
#[test]
fn test_steady_state_no_realloc() {
    let _ = env_logger::builder().is_test(true).try_init();
    let mut proc = ImageProcessor::new().unwrap();
    let mut dst = proc.create_image(640, 640, PixelFormat::Rgb,
                                    DType::U8, None).unwrap();
    let src = load_image(&fixture_bytes(), Some(PixelFormat::Rgb), None).unwrap();

    // Warm-up
    proc.convert(&src, &mut dst, None).unwrap();

    // Steady state — every iteration must hit the EGL image cache.
    for _ in 0..100 {
        proc.convert(&src, &mut dst, None).unwrap();
    }
    // Drop `proc` to flush the EglImageCache stats log line. Assert in
    // the test harness that misses == 1 (the warm-up) by parsing the log.
}
```

For the C API, `make test-capi-link` is the smoke check that a consumer can
compile against each header and link the matching library.

### Verifying the inode-keyed cache (V4L2 / libcamera integrations)

When integrating the HAL into a pipeline that consumes V4L2 or libcamera
buffers, write an integration test that simulates fd recycling:

1. Open a single `dma_buf` and obtain two distinct fd numbers via
   `dup()`.
2. Import the first fd into HAL, run a `convert()`, and capture the EGL
   cache miss count.
3. Close the first fd, then import the *second* fd (which refers to the
   same physical buffer).
4. Run `convert()` again. If the calling code uses an inode-keyed
   cache, it returns the existing tensor and the miss count does not
   increase. If it uses an fd-keyed cache or skips caching entirely,
   the miss count grows by one.

The Au-Zone GStreamer elements ship with this regression test in their
own test suite; downstream integrators should write the equivalent for
their pipeline. See
[Appendix C in ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md#appendix-c-dma-buf-identity-and-tensor-caching)
for the full identity-and-caching story.

### Verifying the `from_numpy` strided fast-path

Rule 7 in the [Optimization Guide](https://github.com/EdgeFirstAI/hal/blob/main/README.md#optimization-guide)
asserts that callers should not pre-apply `np.ascontiguousarray()` — HAL
handles strided sources internally. Two regression tests in
[`tests/test_tensor.py`](https://github.com/EdgeFirstAI/hal/blob/main/tests/test_tensor.py)
pin this:

| Test | What it verifies |
|------|------------------|
| `test_from_numpy_hailort_shape` | Correctness on the HailoRT-shaped `(1, 116, 8400)` f32 transposed view (Path 3 of `copy_numpy_to_tensor_dyn`). Destination matches source element-by-element. |
| `test_from_numpy_hailort_shape_perf_sanity` | Perf bound: automatic fast path runs no more than 1.5× the manual `np.ascontiguousarray + from_numpy(contig)` workaround. |

Both run in CI. If the perf-sanity test fails, suspect a regression in
`numpy.ascontiguousarray` behaviour or in the Path-3 dispatch logic in
[`crates/python-common/src/tensor.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/python-common/src/tensor.rs).

### Verifying `MaskResolution` selection in COCO validators

Rule 8 in the [Optimization Guide](https://github.com/EdgeFirstAI/hal/blob/main/README.md#optimization-guide)
asserts that COCO / IoU evaluation must use `MaskResolution::Scaled`,
not the default `Proto`. Downstream validators should pin this with a
small assertion at the materialize call site:

```python
from edgefirst.image import MaskResolution

masks = proc.materialize_masks(
    boxes, scores, classes, proto_data,
    content_region=region,
    resolution=MaskResolution.Scaled(orig_w, orig_h),
)
# Smoke-check the contract: tile shape (h, w, 1) uint8 at orig-image
# resolution, binary {0, 255} after upsample-then-threshold.
assert masks[0].shape[2] == 1
assert masks[0].dtype == np.uint8
```

If a validator's mask-mAP regresses against a numpy / ONNX reference,
inspect this call first — the most common cause is calling
`materialize_masks` with no `resolution` argument (defaults to `Proto`)
and then thresholding the proto-resolution sigmoid in caller code
before resizing, which produces blocky binary edges.

### Zero-allocation pipeline verification

The JPEG decode → letterbox resize pipeline must perform **zero heap
allocations** in its hot loop. All buffers (decoder scratch, tensor
backing, GL resources) are sized during init and reused.

Two examples validate this:

| Example | Scope | Location |
|---------|-------|----------|
| `zero_alloc_check` | Codec-only (decode into strided tensor) | `crates/codec/examples/` |
| `pipeline_demo` | Full pipeline (decode + ImageProcessor convert) | `crates/image/examples/` |

**Verification with strace** (CPU backend — guaranteed zero `brk`/`mmap`):

```bash
cargo build --release -p edgefirst-image --example pipeline_demo
EDGEFIRST_FORCE_BACKEND=cpu strace -e brk,mmap -f \
    ./target/release/examples/pipeline_demo 2>&1 \
    | grep -A9999 'HOT LOOP START' | grep -B9999 'HOT LOOP END'
```

Expected: zero `brk` or `mmap` lines between the markers.

With the OpenGL backend, a single GPU driver `mmap` (MAP_SHARED on the
DRM render device) may appear the first time a new source dimension is
presented. This is a driver-internal resource import, not a heap
allocation. On embedded targets with DMA-BUF tensors this does not occur.

**Key implementation details for maintaining zero-allocation:**

1. **Decoder scratch buffers** (`ImageDecoder`) grow to high-water mark
   on first decode and are reused for subsequent frames.
2. **`DecodeOptions::with_exif(false)`** must be set — the EXIF parser
   allocates per call.
3. **Input tensors** must be pre-allocated large enough for the maximum
   expected image size. The decoder returns an error if the tensor is
   too small.
4. **Timing vectors** and other metadata must be pre-allocated before
   the hot loop.

**Benchmark:**

```bash
cargo bench -p edgefirst-image --bench decode_pipeline_benchmark
```

This measures decode, convert, and full pipeline (decode + convert)
latency with strided input tensors for both packed RGB (HWC) and
planar RGB (CHW) output layouts.

### Quantifying native CPU feature builds

When benchmarking with `RUSTFLAGS="-C target-feature=+fp16"` (or `+f16c`
on x86_64), confirm the kernel actually compiled to native instructions
rather than the soft-float helper:

```bash
scripts/audit_f16_codegen.sh aarch64-unknown-linux-gnu
```

The script disassembles a release build and fails if `__extendhfsf2` is
present (soft-float fallback) or if `fcvt` / `vcvtph2ps` is absent. See
[`crates/image/TESTING.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/TESTING.md#native-fp16--avx2-build-overrides-for-local-benchmarking)
for the full f16 benchmarking workflow.

---

## CUDA Tensor Mapping

This section covers how the CUDA zero-copy path (PBO → CUDA device pointer)
is tested across the workspace. Per-crate detail lives in
[`crates/tensor/TESTING.md § CUDA surface`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/TESTING.md#cuda-surface).

### GPU-independent unit tests

The CUDA surface can be fully exercised without a GPU or `libcudart`. The
`crates/tensor` suite uses a mock `CudaGlOps` trait implementation that
records calls to `register`, `map`, `unmap`, and `unregister` in-process:

| Test | What it verifies |
|------|------------------|
| Mock `CudaGlOps` — map/unmap/unregister sequence | The RAII `CudaMap` guard calls `map` on construction and `unmap` on drop; `unregister` fires when the owning handle drops |
| `Debug` impl on the handle types | No panics, no format-string UB |
| Primitive degradation | `is_cuda_available()` returns `false` and `cuda_map()` returns `None` when `libcudart` is absent (mock the absent-library path via `OnceLock` override in test) |
| ABI layout asserts | `sizeof` / `alignof` of the HAL's CUDA type wrappers match the layout defined in CUDA 12.6 `driver_types.h` (static assertions at compile time) |

Run these on any host (no CUDA hardware required):

```bash
cargo test -p edgefirst-tensor
```

### Device-pointer correctness tests (CUDA host — incl. dev PC)

These exercise the real zero-copy output path end to end:
`convert()` → `cuda_map()` → `cudaMemcpy(D2H)` → bit-compare to a CPU reference.
They run on any CUDA-capable host and are *not* part of `make test`. Without
the opt-in below they **skip cleanly** when `libcudart`, GL, or a PBO
allocation is unavailable; under `HAL_TEST_REQUIRE_CUDA=1` — which
`make test-cuda` sets whenever it locates a runtime — every one of those
skips is a failure instead of a pass. See
[`crates/image/TESTING.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/TESTING.md)
for the policy that enforces this.

| Test (`crates/image`) | Covers |
|------------------------|--------|
| `gl::tests::convert_f32_pbo_cuda_map_{roundtrip,numeric}` | RGBA→Rgb F32 PBO → device ptr; 256-byte alignment; numeric match |
| `gl::tests::jpeg_{nv12,nv16,nv24,grey}_convert_cuda_devptr` | full Jetson flow per native format: JPEG decode → NVxx/GREY → convert → PBO → `cuda_map` (colorimetry-correct) |
| C-API CUDA map (`crates/tensor-capi`) | `ef_tensor_cuda_map` and `ef_tensor_cuda_map_mut` → `ef_tensor_cuda_device_ptr` → `ef_tensor_cuda_unmap` (the writable map's unmap writes back) |

A **dev PC** typically has only the NVIDIA driver (no CUDA toolkit). Install the
runtime into the local venv and run via the Makefile, which points the HAL's
`libcudart` dlopen at it:

```bash
. venv/bin/activate
pip install nvidia-cuda-runtime-cu12   # provides libcudart.so.12
make test-cuda                         # sets LD_LIBRARY_PATH → runs the cuda tests
```

On Jetson/Orin `libcudart` is already on the system path, so `make test-cuda`
(or the cross-built binary) finds it directly — the venv lookup is skipped.

### On-target validation

The full pipeline is validated on:

| Platform | OS / CUDA / TensorRT | What was validated |
|----------|----------------------|--------------------|
| Jetson Orin-nano | L4T R36.4 / CUDA 12.6 / TRT 10.3 | PBO→CUDA output path; `convert→cuda_map→cudaMemcpy` device-ptr correctness, all native JPEG formats (NV12/NV16/NV24/GREY) `max_err=0` (CPU-into-PBO), synthetic GL-render path `max_err=2.4e-4`; device ptr 256-byte aligned. No `/dev/dma_heap` → PBO transfers. |
| Desktop GTX 1080 | CUDA 12.9 (runtime via pip) | Same device-ptr suite `max_err=0`; C-API `cuda_devptr_roundtrip` |

To run the on-target CUDA tests manually:

```bash
# Cross-compile (GPU probe + tensor tests)
cargo-zigbuild test --target aarch64-unknown-linux-gnu --release --no-run \
  --workspace --exclude edgefirst-python-tensor \
  --exclude edgefirst-python-codec --exclude edgefirst-python-image \
  --exclude edgefirst-python-decoder --exclude edgefirst-python-tracker --exclude edgefirst-python-kernels

# Deploy and run on orin-nano
scp target/aarch64-unknown-linux-gnu/release/deps/edgefirst_tensor-* \
  jetson-orin-nano:/tmp/hal-tests/
ssh jetson-orin-nano \
  'EDGEFIRST_TESTDATA_DIR=/tmp/hal-tests/testdata \
   /tmp/hal-tests/edgefirst_tensor-<hash>'
```

CI does not run a CUDA-capable hardware runner today; the on-target results
above serve as the validation baseline.

### cuda\_map → host map fallback contract

The contract `cuda_map()` returns `None` (not an error) when CUDA is
unavailable is tested explicitly:

```rust
// In CI (no libcudart): this must return None, not panic.
assert!(tensor.cuda_map().is_none());

// The host fallback must always succeed:
let host = tensor.map().expect("host map must work when CUDA map is None");
```

This ensures callers that use the recommended `cuda_map()`-then-`map()`
fallback pattern work correctly on every platform, including the i.MX 8M Plus
and macOS CI legs where CUDA is absent.

### imx8mp coverage flush-guard (`edgefirst_tensor::covguard`)

On the i.MX 8M Plus lane the Vivante EGL driver calls `abort()` during
process shutdown. Under `cargo-llvm-cov` / `-Cinstrument-coverage`, an abort
before the process writes its LLVM profile data loses all coverage for that
run. The `covguard` module (compiled only under `-Cinstrument-coverage` via
`cfg(coverage)`) installs a `SIGABRT` handler that:

1. Calls `__llvm_profile_write_file()` to flush the in-memory coverage
   counters to disk.
2. Resets the signal to the default handler and re-raises `SIGABRT` so the
   process still terminates with the correct signal and exit status.

This is transparent to normal builds and test runs. Coverage-instrumented
builds on the imx8mp CI runner pick it up automatically via the `cfg` gate;
no action required from contributors.

---

## Coverage Thresholds

| Scope | Minimum threshold |
|-------|-------------------|
| Overall workspace | 70% line coverage |
| Critical paths (tensor ops, decoder, image processing hot paths) | 90% line coverage |

Coverage is collected using `cargo-llvm-cov` for Rust (LCOV output) and
`slipcover --xml` for Python (Cobertura XML output). The two formats
are uploaded to SonarCloud separately; the merge happens on the
SonarCloud side, not in the workspace.

Coverage reports:
- Rust: `target/rust-coverage.lcov` (LCOV)
- Python: `target/python-coverage.xml` (Cobertura XML)

CI uploads merged coverage on Full and Nightly (SonarCloud). See
[`.github/workflows/README.md`](.github/workflows/README.md).

---

## CI/CD Test Matrix

See [`.github/workflows/README.md`](.github/workflows/README.md) for the Quick / Full / Nightly tiers. Unlabelled PRs run Quick only (`ubuntu-24.04`). `ci:full` runs Full (host matrix, HAL extras, scancode), the board lanes and the SonarCloud scan. `ci:hardware` runs the board lanes only, with no SonarCloud scan; add `ci:full` when you need the coverage report.

| Lane (Full) | Runner | Hardware |
|-------------|--------|----------|
| Quick / Full linux | `ubuntu-24.04` | no GPU |
| Full linux-arm | `ubuntu-24.04-arm` | no GPU |
| Full macOS | `macos-latest` | ANGLE → Metal |
| Full Windows | `windows-latest` | ANGLE → D3D11 WARP |
| Software-GL | `ubuntu-24.04` | Mesa llvmpipe |
| iOS / Android | `macos-latest` / `ubuntu-24.04` | build + lint only |
| Hardware | `imx8mp-evk` | G2D, DMA-heap, Vivante GL |
| Hardware | `imx95-evk` | G2D, DMA-heap, Mali GL |
| Hardware | `rpi5` | DMA-heap, V3D GL |
| Hardware | `orin-nano` | DMA-heap, Tegra GL |
| Hardware | `iq9075-evk` | DMA-heap, Adreno GL |

The hardware runners are the only environments where G2D and DMA-BUF tests
are fully exercised. Hardware-gated tests that return early on hosted
runners are counted as passed (not skipped) because the gate is an
explicit probe, not a `#[ignore]` attribute.

The `software-gl-coverage` lane exists because no hosted runner has a
GPU. Mesa llvmpipe runs the same GL paths with
`EDGEFIRST_ALLOW_SOFTWARE_GL=1`, and sets `HAL_TEST_REQUIRE_GL=1`, so the lane fails when GL cannot initialise. On x86_64 Linux it is the one lane that runs `edgefirst-image`: the `ci` nextest profile leaves the crate out of the Full linux lane there.

## Android On-Device Validation (Device Farm)

No CI runner can execute Android GL — the `build-android` lane builds and
lints the native Rust API only (`edgefirst-tensor`, `-image`, `-codec`,
`-decoder`, `-tracker`). Link-closure validation against the NDK system
libraries belongs to `mobile-sdk`, which binds to these crates via
boltffi. On-device correctness and performance are gated by the internal
hal-mobile Device Farm harness, which builds against the HAL and drives
its validation cells through JNI from an instrumented test.

Every pure decision the Android FFI layer relies on — lock-usage mapping,
descriptor geometry, the vendor classifier, identity interning — is additionally
host-tested in `crates/tensor/src/ahardwarebuffer_layout.rs`, so drift is caught
on every CI run even though the FFI itself only runs on-device.

**Run-level PASSED is not the gate.** Device Farm reports the run as
passed when the app harness completes; always pull the artifacts
(logcat + the exported `halvalidation-results.json`) and judge the
`GATE|`/`SWEEP|` lines and JSON.

### Validation cells

| Cell | Entry point | Gate |
|---|---|---|
| GL-vs-CPU correctness (F16 planar, RGBA8, packed RGB u8, fence handoff, wrapped import) | `_verify` | exact/tolerance oracle vs the CPU engine |
| Convert bench (pooled) | `_bench(fresh_dst=false)` | steady-state import-cache misses == 0 and `src_uploads == 0` |
| Convert bench (fresh dst) | `_bench(fresh_dst=true)` | re-import churn recorded (expected misses == iters) |
| CPU-usage sweep | `_usage_sweep` | per-`CpuAccess` map/render medians — the device's layout signature (reported) |
| Write-combined mapping | `_wc_mapping_bench` | Write vs ReadWrite rewrite medians (reported) |
| Hardware-only map contract | `_map_on_none` | deterministic `CpuAccessDenied` refusal |
| getId interning | `_getid_interning` | re-wrap window misses == 0 on API 31+; misses grow pre-31 |
| Compressed render | `_compressed_render` | `Compression::Any` destination renders and samples back to pixel parity; scheme recorded |
| QNN UBWC end-to-end | *(planned)* | UBWC-tagged context binary consumes a `Scheme(Ubwc)` destination (needs QAIRT SDK integration) |
| CL compressed-image interop | *(planned)* | `cl_qcom_compressed_image` read of the convert output (needs CL harness) |

### Device matrix

The S26 Ultra pool exists today; the rest are the target pools, chosen
to cover every (SoC vendor × GPU family × compression scheme × NPU
stack × gralloc generation) the SDK will meet — substitute same-silicon
alternatives freely against Device Farm inventory:

| Device (class) | SoC | GPU / compression | NPU / native stack | Uniquely validates |
|---|---|---|---|---|
| Samsung Galaxy S26 Ultra *(existing pool)* | Snapdragon 8 Elite gen | Adreno 8xx / UBWC | Hexagon HTP / QNN | Flagship reference; QNN UBWC end-to-end; CL compressed-image extensions |
| Samsung Galaxy S24/S25 | Snapdragon 8 Gen 3 / 8 Elite | Adreno 750/830 / UBWC | HTP / QNN | Prior-gen HTP floor for UBWC tensors (capability gating) |
| Google Pixel 8/9 | Tensor G3/G4 | Mali-G715 / AFBC | EdgeTPU via LiteRT | AFBC gralloc policy on Mali; linear-destination path; getId interning under CameraX |
| Google Pixel 10 | Tensor G5 | PowerVR DXT / PVRIC | EdgeTPU via LiteRT | PVRIC gralloc policy; least-tested driver stack |
| Samsung Galaxy A54/A55 | Exynos 1380/1480 | Mali-G68 / Xclipse 530 | ENN or NNAPI | Non-QTI Samsung gralloc; midrange bandwidth (compression wins larger, thermals tighter) |
| Galaxy S22/S23 Exynos (EU SKU) | Exynos 2200+ | Xclipse (RDNA) / DCC | ENN | DCC policy on an RDNA-derived mobile GPU |
| Dimensity 8xxx/9xxx device | MediaTek | Mali/Immortalis / AFBC | MediaTek APU / NeuroPilot | MTK gralloc AFBC policy; Neuron SDK linear zero-copy import |
| Budget floor (Galaxy A1x class) | entry Exynos/MTK/SD 6xx | Mali-G5x / Adreno 6xx | NNAPI-only | API-26/28-era gralloc; devices where compression may not engage — proves the linear fallback and its telemetry |

The sweep runs identically on every pool; per-device results become the
"compression engages for these (format, usage) classes on this silicon"
table in SDK release notes. The budget row is deliberately adversarial —
it proves `compression_fallback_count` and the correctness probes catch
devices where the optimization silently can't engage.

---

## Common Failures and Remedies

| Symptom | Likely cause | Remedy |
|---------|--------------|--------|
| Test fails only in parallel | Shared state between tests: a fixed path, a port, an environment variable set by a test | Fix the test; see [Parallel Execution](#parallel-execution) |
| `DMA-heap allocation failed` on target | CMA pool exhausted | Lower `HAL_ONTARGET_TEST_THREADS` to confirm, then find the test holding the memory |
| `cargo-nextest not found` | Tool not installed | `cargo install cargo-nextest` |
| `cargo-llvm-cov not found` | Tool not installed | `cargo install cargo-llvm-cov --locked` |
| Python tests fail with `ModuleNotFoundError` | Bindings not built | `maturin develop -m crates/python-tensor/Cargo.toml` |
| C API tests fail with `libedgefirst_tensor.so not found` | Modular C libraries not built | `make capi-libs` |
| GL tests all skip | No EGL display available | Expected on headless CI; set `DISPLAY` or use a virtual framebuffer |
| `EDGEFIRST_TESTDATA_DIR not set` panic | Running cross-compiled bench without env | Export `EDGEFIRST_TESTDATA_DIR=$(pwd)/testdata` on target |
| CI fmt / clippy failure | Local gate skipped | Run `make format lint check` before committing |
| macOS: `Cannot repair wheel, because required library @rpath/libedgefirst_tensor.0.dylib could not be located` | maturin's wheel-repair step ran. It resolves `@rpath/...` against link-time search paths and cannot see the library `crates/python-tensor/build.rs` stages into `python-source`, so it calls an already self-contained wheel unrepairable | `make test-python` sets `MATURIN_PEP517_ARGS="--auditwheel skip"`; pass the same when running `pip install crates/python-*/` by hand |
| macOS: `ImportError: dlopen(...): mis-aligned LINKEDIT string pool` | rustc strips Apple binaries with its own in-process Mach-O writer, leaving the string pool 4-byte aligned whenever the binary's `nindirectsyms` is odd; dyld on macOS 26+ rejects it | `.cargo/config.toml` hands the strip back to Apple's linker (`-C strip=none -C link-arg=-Wl,-x`). Confirm with `make check-macho`; if it is red, check nothing has overridden `RUSTFLAGS` |
