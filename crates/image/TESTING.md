# edgefirst-image Testing

## Test Layout

```
crates/image/
├── src/
│   ├── lib.rs              # Doc-tests on the public API surface
│   ├── tiling.rs           # SAHI grid geometry unit tests + span assertions (no GPU)
│   ├── test_support.rs     # DMA/G2D skip policy; box-outline fixture shared by
│   │                       # the CPU, GL and ImageProcessor box width/alpha tests
│   ├── cpu/
│   │   ├── tests.rs        # CPU backend conversion + mask tests
│   │   ├── convert.rs      # fast_image_resize-based format conversion
│   │   ├── resize.rs       # Resize kernels + filter-halo unit tests
│   │   ├── mm21.rs         # MM21 detile unit tests
│   │   └── masks.rs        # CPU mask materialization (f16 hot path)
│   ├── g2d.rs              # G2D backend tests (gated on /dev/galcore)
│   └── gl/
│       ├── render.rs       # plan_convert / lower_dst / plan_batch tables (host, no GL)
│       ├── processor/mm21.rs  # MM21 texture layout tables; GL draws of MM21
│       │                   # planes (host and DMA-BUF) match the NV12 they tile
│       └── tests.rs        # OpenGL backend tests (gated via OnceLock probe)
├── tests/
│   ├── crop_golden.rs      # Frozen per-architecture cropped-convert fixtures
│   ├── convert_span_feed_fields.rs  # src_feed/dst_feed land on image.convert.gl
│   │                       # (own binary + a global subscriber: tracing caches
│   │                       #  callsite interest per process, so a scoped one
│   │                       #  among parallel tests is unreliable)
│   ├── odd_dim_cpu.rs      # End-to-end odd-dimension CPU conversion
│   ├── dma_rgb_row_stride.rs  # Rgb DMA-BUF rows are a multiple of 64 bytes and
│   │                       # of 3; CPU and automatic converts into and out of
│   │                       # them match host memory (Linux; skips without a
│   │                       # DMA heap, follows the DMA host check)
│   ├── write_only_destinations.rs  # CPU convert never reads a Write destination
│   │                       # (pre-filled two ways through a ReadWrite alias);
│   │                       # CPU draw/convert refuse None/Write images;
│   │                       # follows the DMA host check
│   ├── uncached_device_import.rs   # GL and G2D render into / read from uncached
│   │                       # None/Write DMA-BUF images; runs where a probe
│   │                       # allocation is served uncached; follows the
│   │                       # DMA, GL and G2D host checks
│   ├── known_issue_*.rs    # Known-issue probes (gl_import, gl_perf, gl_context,
│   │                       # g2d, cpu_resize): #[ignore]d, built only with the
│   │                       # known-issues feature, run by
│   │                       # scripts/known-issues-audit.sh
│   └── data/               # crop_golden.{aarch64,x86_64}.json
└── benches/
    ├── image_benchmark.rs       # Convert/resize/rotate throughput
    ├── convert_matrix_benchmark.rs   # Full (src fmt × dst fmt × memory) convert matrix
    ├── batch_convert_benchmark.rs    # convert_deferred batch-tile assembly vs per-call
    ├── tiled_convert_benchmark.rs    # SAHI tile-crop converts; proportionality to crop size
    ├── cpu_preprocess_benchmark.rs   # CPU NV→planar preprocess breakdown
    ├── parallel_processors_benchmark.rs  # Multi-processor GL scaling S(n)
    ├── mask_benchmark.rs        # Mask decode + draw paths
    ├── mask_decode_benchmark.rs # Mask materialization vs proto-only
    ├── pipeline_benchmark.rs    # End-to-end pipeline measurements
    ├── nv_path_benchmark.rs     # NV12/16/24 sampler-vs-shader A/B (EDGEFIRST_NV_CONVERT_PATH)
    ├── decode_pipeline_benchmark.rs  # JPEG decode → letterbox convert pipeline
    ├── nvjpeg_benchmark.rs      # nvJPEG GPU decode into CUDA-backed PBO (on-target: Jetson)
    ├── opencv_benchmark.rs      # Comparison vs OpenCV reference (optional)
    ├── sanity_check.rs          # Quick smoke tests for bench harness setup
    └── common.rs                # Shared bench fixture helpers
```

## Running Tests

```bash
# Full image suite
cargo test -p edgefirst-image

# Single backend (skips others)
EDGEFIRST_DISABLE_GL=1 EDGEFIRST_DISABLE_G2D=1 \
  cargo test -p edgefirst-image

# Just the GL tests (skipped automatically without GPU)
cargo test -p edgefirst-image --lib gl::tests

# Doc-tests
cargo test -p edgefirst-image --doc
```

## Special Requirements

### Parallel execution

`edgefirst-image` tests run in parallel like the rest of the workspace ([root TESTING.md § Parallel Execution](https://github.com/EdgeFirstAI/hal/blob/main/TESTING.md#parallel-execution)), under nextest and under `cargo test`. Tests that need a GL environment setting (`EDGEFIRST_PROTO_COMPUTE`, `EDGEFIRST_GL_NO_FLOAT_LINEAR`, `EDGEFIRST_NV_CONVERT_PATH`, `EDGEFIRST_GL_SERIALIZE`) build their processor with `GLProcessorThreaded::with_env` instead of setting the variable, and the `ImageProcessor` tests do the same for `EDGEFIRST_FORCE_BACKEND`, `EDGEFIRST_DISABLE_*` and `EDGEFIRST_INTERPOLATION` with `ImageProcessor::with_config_env`. A test that needs `GLProcessorST` itself runs it through `GLProcessorThreaded::with_st`, on the worker thread and under the driver's serialization policy. Don't construct a `GLProcessorThreaded` or an `ImageProcessor` inside a `with_st` closure: under the `Full` policy the closure holds the lock the new worker waits for. See [`ARCHITECTURE.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/ARCHITECTURE.md#gl-concurrency-model-serialization-policy) for the `GL_MUTEX` implementation.

### Host checks

Each test binary checks its host itself, through the `edgefirst-test-env` crate, so `cargo test` needs no setup script. A test skips when its feature is missing, and the skip becomes a failure where the feature's tests must run: the host offers the feature, or the lane promises it with `HAL_TEST_REQUIRE_DMA=1`, `HAL_TEST_REQUIRE_GL=1`, `HAL_TEST_REQUIRE_G2D=1`, `HAL_TEST_REQUIRE_CUDA=1` or `HAL_TEST_REQUIRE_NVJPEG=1`. The failure names the test, why it would have skipped, and the reason it must run.

| Feature | The host offers it when | Lane promise |
|---------|-------------------------|--------------|
| DMA heap | a DMA heap allocates, maps and reads back | `HAL_TEST_REQUIRE_DMA=1` |
| GL | Linux: a `/dev/dri/renderD*` node this user can open, or no check where there is none and `EDGEFIRST_ALLOW_SOFTWARE_GL=1`; macOS and Windows: no host check | `HAL_TEST_REQUIRE_GL=1` |
| G2D | `libg2d.so.2` loads | `HAL_TEST_REQUIRE_G2D=1` |
| CUDA | a CUDA runtime library loads | `HAL_TEST_REQUIRE_CUDA=1` |
| nvJPEG | an nvJPEG library loads | `HAL_TEST_REQUIRE_NVJPEG=1` |

A host check that finds the feature present but failing also makes its tests required. On macOS and Windows only `HAL_TEST_REQUIRE_GL=1` makes the GL tests required. The variables are a lane's promise about its host: no setup script sets them, and `.github/scripts/ci-setup.sh` sets none. A test binary started in a lane that promises a feature the host lacks refuses to run, with one `ENVIRONMENT:` line on stderr; where the host denies this user permission to a feature, the binary warns once and that feature's tests skip.

### GL hardware-gated tests

OpenGL tests in
[`crates/image/src/gl/tests.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/tests.rs)
use `OnceLock<bool>` to probe hardware availability once and skip if absent:

```rust
static GL_AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
fn is_opengl_available() -> bool {
    *GL_AVAILABLE.get_or_init(|| GLProcessorThreaded::new(None).is_ok())
}
```

A test that requires OpenGL calls `is_opengl_available()` at the start and returns early if it returns `false`. This keeps the suite green on developer machines without GPU hardware while still exercising the full hardware path on target boards and CI runners. Where GL tests must run ([Host checks](#host-checks)), `gl_backend_available_canary` in `src/lib.rs` fails when the GL backend does not initialize, and the tests that check the requirement themselves fail instead of skipping.

The module runs on **Linux, macOS/ANGLE and Windows/ANGLE** in four tiers,
selected by per-item `cfg` gates:

| Tier | Gate | Contents |
|------|------|----------|
| Portable | none | mask/segmentation/box render, proto suite, src_rect crops, decision tables, F16 zero-copy roundtrip |
| Zero-copy | `cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))` + run-time DMA probe (fails instead of skipping where DMA tests must run) | `@Dma` fixtures that allocate on all three platforms (RGBA/BGRA/GREY/NV*/YUYV — DMA-BUF on Linux, IOSurface on macOS, D3D11 textures on Windows): pool/recycle/steady-state, NV12/YUYV references, subview no-aliasing, NV16/NV24 Path-B oracles, odd-geometry `g01–g06`/grey/64×64 GPU-vs-CPU oracles. Runs wherever `is_gpu_buffer_available()` is true, Windows included: every format the tier uses has a D3D11 texture layout |
| PBO destinations | `cfg(any(target_os = "linux", target_os = "windows"))` | PBO u8/i8/float destinations, cross-handle PBO map exclusion, `float_pbo_eligible` |
| Linux-only | `cfg(target_os = "linux")` (± the feature) | display probing, CUDA destinations, packed-RGB `@Dma` incl. the int8 odd-geometry oracles (no IOSurface FourCC for 3-byte RGB), DMA stride guards, multi-plane fd imports, Neutron scenarios, NV path-selection asserts and divergence probes |

On Windows the GL tests need ANGLE reachable (`EDGEFIRST_ANGLE_PATH` or the
DLLs next to the test binary); `scripts/test-windows.ps1` sets that up and
`-Warp` selects the D3D11 software adapter for GPU-less hosts — see the root
`TESTING.md` § Windows Setup.

The zero-copy tier probes `is_gpu_image_buffer_available()`
(`edgefirst_tensor::is_gpu_buffer_available`) instead of the Linux-flavored
`is_dma_available()`.

The six CUDA device-pointer tests in the Linux-only tier go further: where CUDA tests must run ([Host checks](#host-checks)), every skip inside those tests — no runtime, no GL, no F32 render support, a destination that didn't land on a PBO, `cuda_map()` returning `None` — is a failure instead of a pass. `make test-cuda` puts the `libcudart` it locates on `LD_LIBRARY_PATH`, where the host check finds it. `crates/image/src/gl/cuda_policy.rs` is the shared guard; a developer machine without a CUDA runtime still sees ordinary skips. The Windows counterpart is `crates/tensor/tests/d3d11_tensor.rs`'s three D3D11 CUDA interop tests, gated the same way; `scripts/test-windows.ps1 -RequireCuda` sets `HAL_TEST_REQUIRE_CUDA=1` — see [`crates/tensor/TESTING.md § Windows D3D11 CUDA interop tests`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/TESTING.md#windows-d3d11-cuda-interop-tests).

The `test_opengl_*` integration tests in `src/lib.rs` (resize, grey, a zero-copy grey source to every RGB layout,
src/dst crop, the rotation × flip × backing matrix, 10-thread bring-up,
the YUYV/VYUY zero-copy imports and the F16 GL/CPU parity check) follow the
same rules: they are gated on every GL platform (Linux, macOS, iOS,
Android, Windows), self-skip when `GLProcessorThreaded::new` fails, build
their tensor-backing lists from `is_shm_available()` /
`is_gpu_buffer_available()` rather than hard-coding `Shm`/`DmaBuf`, and the
YUV imports skip where no zero-copy backing exists for that format.
`is_gpu_buffer_available()` is true on Windows, so the zero-copy backings are
exercised there; `test_yuyv_to_rgba_opengl` runs, because YUYV has a D3D11
texture layout (`R8G8_UNORM`), while the VYUY import still self-skips — VYUY
has no entry in `crates/tensor/src/d3d11_layout.rs`.

**Android** deliberately has no `#[cfg(target_os = "android")]` test tier
in this module: no CI runner can execute Android GL, so on-device
correctness and performance are gated by the Device Farm validation
suite — see
[TESTING.md § Android On-Device Validation](https://github.com/EdgeFirstAI/hal/blob/main/TESTING.md#android-on-device-validation-device-farm)
for the cell catalog and device matrix. The portable tiers above still
cover the engine code Android shares with Linux/macOS. **Acceptance bar for newly ported tests:** green under
`EDGEFIRST_GL_SERIALIZE=full` — GitHub's macOS runners expose a
paravirtualized Metal GPU that takes the Full serialization policy.
The macOS lane runs the first two tiers, built by `scripts/test-macos.sh` with the `edgefirst-image/opengl` feature.

The Neutron-scenario tests gate on `/dev/neutron0` as a platform
discriminator for i.MX 95 with Mali GPU. This device node indicates that
large-offset DMA-BUF EGLImage imports are supported — these fail with
`EGL(BadAccess)` on Vivante (i.MX 8M Plus) even without the NPU driver.

G2D tests live in [`crates/image/src/g2d.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/g2d.rs) and always build on Linux. They check DMA and G2D availability at run time and skip without them; on a host where `libg2d.so.2` loads, or in a lane that sets `HAL_TEST_REQUIRE_G2D=1`, a G2D skip is a failure ([Host checks](#host-checks)). To exercise them on i.MX hardware:

```bash
cargo test -p edgefirst-image g2d
```

### Device-node gates

| Device node | Tests gated |
|-------------|-------------|
| `/dev/dma_heap/linux,cma`, `/dev/dma_heap/reserved` or `/dev/dma_heap/system` | DMA-BUF tensor allocation |
| `/dev/galcore` | G2D hardware acceleration |
| `/dev/neutron0` | Neutron NPU DMA-BUF EGLImage |
| `/dev/dri/renderD128` (preferred) or `/dev/dri/card0` / `/dev/dri/card1` | DRM render/card node; the GL context opens the first that exists |

### Disabling backends for isolation

| Variable | Effect |
|----------|--------|
| `EDGEFIRST_FORCE_BACKEND=cpu` | CPU-only image processing |
| `EDGEFIRST_FORCE_BACKEND=opengl` | OpenGL-only |
| `EDGEFIRST_FORCE_BACKEND=g2d` | G2D-only |
| `EDGEFIRST_DISABLE_GL=1` | Disable OpenGL even if available |
| `EDGEFIRST_DISABLE_G2D=1` | Disable G2D even if available |
| `EDGEFIRST_FORCE_TRANSFER=dmabuf` / `=pbo` / `=sync` | Force GL transfer backend (the `sync` value pins the non-zero-copy `glReadPixels` baseline used for benchmarking) |
| `EDGEFIRST_NV_CONVERT_PATH=sampler` / `=shader` / `=auto` | Force the NV12 GPU conversion path (`auto` default; see BENCHMARKS.md) |
| `EDGEFIRST_EGL_CACHE_CAPACITY=<n>` | Override the per-cache EGLImage capacity (default 16) |

Example — run tests without any GPU backend:

```bash
EDGEFIRST_DISABLE_GL=1 EDGEFIRST_DISABLE_G2D=1 \
  cargo test -p edgefirst-image
```

### Golden fixtures for cropped convert

[`tests/crop_golden.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/tests/crop_golden.rs) holds an 80-case matrix of CPU cropped-convert outputs, stored as CRC32s in `tests/data/crop_golden.<arch>.json`. It is the byte-exactness arbiter for the crop path: `cropped_convert_matches_golden` replays the matrix and fails on any change to a single output byte.

**Regenerate the fixtures only for a deliberate change to the CPU resampling.** `generate_golden` exists and is `#[ignore]`d. A crop-path change must keep the existing fixtures green; regenerating to make it pass removes the guard. When the resampling itself changes on purpose, regenerate both architecture files from the same tree and say so in the commit.

The fixtures are **per architecture**. The `yuv` crate's exact (`Professional`) YUV→RGB kernels are picked at runtime, one NEON kernel on aarch64 and AVX2 or SSE4.1 on x86_64, and the two files currently hold the same checksums: verified on an AVX2 host and on i.MX 95 (Cortex-A55) and i.MX 8M Plus (Cortex-A53) hardware. An x86_64 CPU without AVX2 **skips** the matrix test, because only the AVX2 kernel has been compared; cropped-convert correctness there is covered by the oracle-based lib tests (`fused_region_matches_general_path`, `left_edge_crop_zero_copy_*`, `crop_edge_matches_full_frame_intermediate`), which compare against references computed in the same run.

`nv_to_rgb_is_unbiased_and_within_one_level` (lib suite) pins the conversion's precision independently of any frozen bytes: every CPU NV12/NV24→RGB output must sit within one level of the exact BT.601/BT.709 matrix, in full and limited range, with a mean bias under 0.01 per channel.

### LFS testdata

JPEG/PNG fixtures and proto-mask test vectors live under `testdata/` and
are tracked via Git LFS. Tests load them through
`edgefirst_bench::testdata::read*`, which honors `EDGEFIRST_TESTDATA_DIR`.
CI sets this to `${{ github.workspace }}/testdata`. Locally, the helper
falls back to `<workspace>/testdata` so no env var is needed.

## Benchmarks

The mask rendering benchmarks use a custom in-process harness
([`edgefirst-bench`](https://github.com/EdgeFirstAI/hal/tree/main/crates/bench))
instead of Criterion to avoid GPU driver crashes from fork-based benchmarking
on i.MX 8/i.MX 95 targets.

| Benchmark | Source | What it measures |
|-----------|--------|------------------|
| `image_benchmark` | [`benches/image_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/image_benchmark.rs) | Format conversion + resize + rotation throughput per backend |
| `convert_matrix_benchmark` | [`benches/convert_matrix_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/convert_matrix_benchmark.rs) | The full (source format × destination format × memory class) convert matrix |
| `batch_convert_benchmark` | [`benches/batch_convert_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/batch_convert_benchmark.rs) | `convert_deferred` batch-tile assembly against one eager convert per tile |
| `tiled_convert_benchmark` | [`benches/tiled_convert_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/tiled_convert_benchmark.rs) | SAHI-shaped tile-crop converts; the proportionality cell checks that a crop costs in proportion to its own size, not the frame's |
| `cpu_preprocess_benchmark` | [`benches/cpu_preprocess_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/cpu_preprocess_benchmark.rs) | CPU NV→planar preprocess breakdown (colour convert vs. deinterleave) |
| `parallel_processors_benchmark` | [`benches/parallel_processors_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/parallel_processors_benchmark.rs) | Aggregate throughput with `n` concurrent `ImageProcessor`s — the `S(n)` table in ARCHITECTURE.md |
| `mask_benchmark` | [`benches/mask_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/mask_benchmark.rs) | `decode_masks/{proto,materialize}`, `draw_masks/{cpu,opengl}`, `draw_proto_masks/{cpu,opengl}`, `materialize_masks/<protos>/n<count>` and `draw_proto_masks/{auto,cpu,opengl}/<protos>/n<count>` for `i8`, `i8_nchw`, `i8_f32coef`, `i8_nchw_f32coef`, `f32` and `f16` protos |
| `mask_decode_benchmark` | [`benches/mask_decode_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/mask_decode_benchmark.rs) | NMS + mask coefficient extraction (proto-only path) vs. full materialization |
| `pipeline_benchmark` | [`benches/pipeline_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/pipeline_benchmark.rs) | End-to-end inference + decode + draw pipeline |
| `nvjpeg_benchmark` | [`benches/nvjpeg_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/nvjpeg_benchmark.rs) | nvJPEG GPU decode into CUDA-backed PBO (`codec/jpeg/nvjpeg/rgbi/*` cells; on-target only, skips cleanly without CUDA) |
| `opencv_benchmark` | [`benches/opencv_benchmark.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/benches/opencv_benchmark.rs) | Comparison vs OpenCV reference (requires `opencv` feature) |

Run on host:

```bash
cargo bench -p edgefirst-image --bench mask_benchmark
```

Cross-compile for a target (see
[`BENCHMARKS.md`](https://github.com/EdgeFirstAI/hal/blob/main/BENCHMARKS.md)
for the full deploy workflow):

```bash
cargo-zigbuild zigbuild --target aarch64-unknown-linux-gnu --release \
  -p edgefirst-image --features opengl --bench mask_benchmark
```

### Native fp16 / AVX2 build overrides for local benchmarking

The default build does **not** enable `+fp16` (aarch64) or `+f16c`
(x86_64) — distributed HAL binaries stay on each target triple's baseline
ISA so they run on older CPUs within the same triple. On aarch64 the CPU
mask kernels need no flags: the f32, f16 and i8 proto paths call the
shared NEON dot products in `edgefirst_kernels::prim::neon_mask` (f16
protos widened with the baseline `FCVTL`, `sdot` selected at run time).
On x86_64, benchmarks that need to exercise the f16 mask kernel's AVX2
intrinsic path (`fused_dot_sign_f16_slice_f16c` in
[`crates/image/src/cpu/masks.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/cpu/masks.rs))
must set `RUSTFLAGS` explicitly on a host that supports `+f16c,+fma`.

```bash
# x86_64 Haswell+ (enables the explicit _mm256_cvtph_ps intrinsic kernel
# in addition to the scalar path)
RUSTFLAGS="-C target-feature=+f16c,+fma,+avx2" \
  cargo bench -p edgefirst-image --bench mask_benchmark
```

Verify the release build actually compiled to native instructions (not the
soft-float `__extendhfsf2` helper) via
[`scripts/audit_f16_codegen.sh`](https://github.com/EdgeFirstAI/hal/blob/main/scripts/audit_f16_codegen.sh)
`<target-triple>`. Requires `cargo install cargo-show-asm`.

## Float Render Tests

GPU float preprocessing (F16/F32) is covered by gated integration and unit
tests. All skip gracefully when the required hardware or capability is absent.

| Test name | Gate | What it covers |
|-----------|------|----------------|
| `convert_f16_nchw_pbo_roundtrip` | GL available + `supported_render_dtypes().f16` | F16 `PlanarRgb` NCHW PBO: encode, render, readback, value check |
| `convert_f32_nhwc_pbo_roundtrip` | GL available + `supported_render_dtypes().f32` | F32 `Rgb` NHWC PBO: render, readback, value check |
| `convert_f32_nhwc_pbo_resize_bilinear` | GL available + `supported_render_dtypes().f32` | F32 PBO readback after bilinear resize |
| `convert_f16_nchw_dma_roundtrip` | V3D/Mali DMA-BUF + `supported_render_dtypes().f16` | F16 zero-copy DMA-BUF render path |
| `cpu_convert_u8_to_f16_planar_rgb` | none (CPU) | CPU widen: u8 resize then f16 NCHW planar layout |
| `cpu_convert_u8_to_f32_rgb` | none (CPU) | CPU widen: u8 resize then f32 NHWC layout |
| `convert_rgba_to_f16_cpu` / `*_falls_back` | GL absent or Vivante | CPU fallback engaged when GPU float unavailable |
| `supported_render_dtypes_linux_smoke` | GL available (Linux) | `supported_render_dtypes()` reports real values on Linux |
| `create_image_f32_dma_rejected` | Linux | `create_image(F32, Some(Dma))` → `NotSupported` |
| `gl_norm_tests::gl_float_normalization_matches_cpu` | GL available | ImageNet / signed normalization, top-left letterbox and output-domain pad on F32 and F16 × NHWC and NCHW, GL against the CPU converter; fails if GL declines and the CPU converts |
| `gl_norm_tests::gl_int_quantized_normalization_matches_cpu` | GL available | Quantized normalization into u8 and i8 (`Rgb`, `Rgba`, `PlanarRgb`), GL against the CPU converter; a pad whose channels differ on `PlanarRgb`; the plain i8 bias |
| `gl_norm_tests::gl_nv12_float_output_pad_matches_cpu` | GL F16 NV→planar route (DMA-BUF boards) | NV12 → F16 `PlanarRgb` two-pass with top-left placement: the output-domain pad is exactly 0.0 |
| `cpu::normalize::tests::*` | none (CPU) | NEON/scalar kernels against a scalar reference for every row length; every dtype × layout against an f64 reference; top-left placement with output pad; refusal without quantization |
| `options::tests::*` | none | Output map resolution: default float and integer maps are the plain ones, channel order, quantization, presets |

**Capability probe tool:** `crates/gpu-probe` (`cargo run -p gpu-probe --
--probe-only`) measures per-target float render capability (texture FBO
renderability, F16 DMA-BUF render, PBO readback timing) and prints a
`RenderDtypeSupport` summary. Run it on each board before enabling float
paths in production pipelines.

**Vivante skip:** tests that require GPU float are automatically skipped on
Vivante GC7000UL targets where `supported_render_dtypes()` returns
`{ f16: false, f32: false }`. The CPU fallback tests (`*_cpu`, `*_falls_back`)
verify the fallback produces correct `[0, 1]` normalized output on those hosts.

## Coverage Notes

- Participates in workspace `cargo llvm-cov`; lcov output appears under
  `crates/image/`.
- GPU-gated tests are excluded from coverage on hosts without hardware,
  which is why per-target coverage numbers vary between developer
  workstations and CI hardware runners. The hardware-test job on i.MX 8M
  Plus is the source of truth for backend-coverage parity.
- To exercise the CPU-fallback paths on a host that would otherwise
  pick OpenGL, set `EDGEFIRST_DISABLE_GL=1` locally before invoking
  `cargo test`. CI does not currently include this configuration in the
  matrix; downstream contributors covering specific fallback regressions
  may want to enable it on a per-PR basis.

### Coverage lanes and the float-render surface

SonarCloud aggregates LCOV from five lanes: **x86_64**, **aarch64**,
**macOS (Apple Silicon)**, **software-gl (Mesa llvmpipe)**, and
**i.MX 8M Plus**. A new-code line counts as covered if *any* lane hits it.
The float (F16/F32) preprocessing surface splits across lanes by where its
code can actually execute:

| Surface | Where it runs in CI coverage | Lane |
|---------|------------------------------|------|
| `classify_float_render`, `packed_rgba16f_layout`, `float_render_support`, `dma_f16_packed_layout`, `pbo_elem_count`/`pbo_shape`, `float_crop_uniforms`, `float_pbo_buffer_id` | Pure logic — runs everywhere | all |
| CPU U8→F16/F32 widen + `[0,1]` normalize fallback (`cpu/mod.rs`) | CPU — runs everywhere | all |
| **IOSurface F16 zero-copy GL render** (engine + `platform/angle.rs`, `iosurface_import.rs`) | ANGLE → Metal on the macOS runner's GPU | **macOS** |
| **Linux GL float PBO render** (`gl/processor/float.rs` `upload_float_src` / `draw_float_quad` / `convert_float_to_pbo`, `threaded.rs` PBO send/recv) | Mesa **llvmpipe** — software GL, no GPU needed, same GLSL | **software-gl** |
| **Linux GL float DMA-BUF render** (`gl/processor/float.rs` `convert_float_to_dma`) | Needs a real **V3D/Mali** GPU | *none — see ceiling below* |

The **macOS coverage lane** ([`scripts/test-macos.sh`](https://github.com/EdgeFirstAI/hal/blob/main/scripts/test-macos.sh)
`COVERAGE=1`) is what makes the IOSurface F16 render path count: macOS runs
OpenGL ES on ANGLE-over-Metal, so `test_macos_gl_pbuffer_cache_reuses_surfaces`
and the F16 IOSurface convert tests exercise the real GPU. The test binaries must be codesigned with the library-validation entitlement before they can `dlopen` ANGLE, so the script builds them instrumented, signs every one, and runs the suite once with `HAL_TEST_ALLOW_DLOPEN_ANGLE=1`, and the GL path executes under instrumentation.

The **software-gl coverage lane** runs the Linux GL backend on **Mesa
llvmpipe**. HAL normally *rejects* software renderers (they are slower than
the native CPU backend — see `GLProcessorST::new`), so this lane sets
`EDGEFIRST_ALLOW_SOFTWARE_GL=1` to opt past that rejection plus
`LIBGL_ALWAYS_SOFTWARE=1` / `EGL_PLATFORM=surfaceless` to bring up a headless
llvmpipe EGL display. llvmpipe executes the *same* RGBA16F/R32F fragment
shader the GPU would, so the `convert_f16_nchw_pbo_roundtrip` /
`convert_f32_nhwc_pbo_roundtrip` value-checks are numerically valid — this
lane genuinely covers the PBO render path (`upload_float_src`,
`draw_float_quad`, `convert_float_to_pbo`) without any GPU. On x86_64 Linux it is the one lane that runs this crate's tests, CPU and GL, and a failure fails it. The lane has no DMA heap, so the DMA tests skip there and run on the aarch64 and board lanes. To reproduce locally on a Linux host with Mesa:

```bash
LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless EDGEFIRST_ALLOW_SOFTWARE_GL=1 \
  cargo test -p edgefirst-image --lib
```

### Known ceiling: Linux GL float DMA-BUF render path

The only float-render code with no CI coverage is the **DMA-BUF zero-copy** path — `gl/processor/float.rs::convert_float_to_dma` and its EGLImage/DMA-BUF import. It binds a `DRM_FORMAT_ABGR16161616F` dma-buf as the render target, which only works on a real **V3D** (Raspberry Pi 5) or **Mali** (i.MX 95) GPU. The CI coverage matrix has no such runner (x86_64/aarch64 are headless, the i.MX 8M Plus lane is **Vivante** where float GL is *disabled*, `supported_render_dtypes()` → `{ f16: false, f32: false }`). That path is therefore covered **on-target, manually** — the `convert_f16_nchw_dma_roundtrip` test passes on rpi5-hailo and imx95-frdm — but does not contribute to the CI coverage number until a V3D/Mali board joins the coverage matrix. It is the only float-render gap; everything else (pure logic, CPU fallback, IOSurface F16, and the Linux PBO render path) is covered in CI.

## Cross-References

- Project testing patterns: [../../TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/TESTING.md)
- Validating optimizations: [TESTING.md#validating-optimizations](https://github.com/EdgeFirstAI/hal/blob/main/TESTING.md#validating-optimizations)
- GL_MUTEX rationale and resource-cleanup layers: [ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/ARCHITECTURE.md#gl-concurrency-model-serialization-policy)
- Decoder testing (proto API consumer): [../decoder/TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/decoder/TESTING.md)
- Tensor backend tests: [../tensor/TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/TESTING.md)
