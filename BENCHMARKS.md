# EdgeFirst HAL - Benchmarks

**Version:** 3.19
**Last Updated:** December 30, 2026
**Status:** sections were captured on different dates and code versions; read the scope note below before quoting any number.

**Current-code capture, December 30, 2026.** The following sections were collected with every case of `scripts/on-target-bench.sh`, from fat-LTO bench bundles of the HAL development tree following 0.42.1, containing every change listed under Unreleased in [CHANGELOG.md](CHANGELOG.md) except the OpenGL re-import of a re-tagged YUV buffer, which was added after the capture, one run per board at each case's own iteration count:
- Buffer Infrastructure (Allocation and Map/Unmap);
- Image Preprocessing: Letterbox Pipeline;
- Format Conversion;
- Decoder Post-Processing;
- Kernel tiers on the December 30, 2026 capture (inside Decoder NEON Tiers and `edgefirst-kernels`);
- Mask Rendering;
- NV12 / NV16 / NV24 Conversion Paths (latency table);
- Decode → Letterbox Pipeline Benchmark (results table).

The boards were imx8mp-frdm, imx8mp-evk, imx95-pro, imx95-evk, rpi5-hailo, jetson-orin-nano, iq9075-evk, sl1680-luna, rk3588-cm3588 and mt8390-tungsten, plus the x86-desktop host. The FRDM i.MX 95 board measured is imx95-pro; imx95-frdm is not part of this capture. Every board ran with the `performance` CPU governor on every cpufreq policy, and the x86-desktop host with `performance` under intel_pstate. The GPU devfreq governor was set to `performance` on the boards that offer it (imx95-pro, imx95-evk, rk3588-cm3588 along with its memory controller, mt8390-tungsten), and the jetson-orin-nano GPU clock is fixed (minimum and maximum both 1020 MHz). iq9075-evk offers no `performance` devfreq governor, so the capture's wrapper pinned the Adreno minimum power level to 0, the top level, for the run; the `min_pwrlevel` of 3 in that board's `system.txt` is the level restored afterwards, not the one in force. Its cases ran as the ordinary `ubuntu` user, which needs write access to `/dev/cpu_dma_latency` through the udev rule in the [README's Qualcomm Adreno section](README.md#qualcomm-adreno-on-linux). Each board's `system.txt` records the CPU and devfreq governors read at the start of the run, and the `governor_before` lines the wrapper appends record the settings restored afterwards.

Two further runs are not cases of the script: `EDGEFIRST_FORCE_BACKEND=g2d pipeline_benchmark` on the i.MX boards (`pipeline-g2d.json`) and `mask_benchmark` with no forced backend (`mask-auto.json`). Raw per-board JSON lives in the git-ignored `benchmarks/<platform>/` working tree. The generated tables are rendered from it by `.github/scripts/generate_benchmark_tables.py`. The `mbp-m2-max` rows in those tables come from that board's committed JSON, an older capture whose GL rows predate the shared GL engine (Known Gap #17). The Memcpy Throughput table is that older mbp-m2-max capture too.

The capture ran in the default `accurate` convert mode; `ConvertMode::Fast` (`EDGEFIRST_CONVERT_MODE=fast`) is not measured in this file. Mask cells that the OpenGL backend draws from int8 protos use the per-GPU default interpolation: two-pass on Broadcom V3D, PowerVR and Mali, bilinear elsewhere. CPU cells use rayon's default worker count, one per logical core.

Runs are not pinned to a core type. On rk3588-cm3588 and mt8390-tungsten, which mix big and little cores, a single-threaded cell of a few tens of microseconds can read 2–3× higher when the scheduler places the thread on a little core: a 360p tensor allocation on rk3588-cm3588 reads 21 µs on the big cores and 57 µs on the little cores. Do not compare a single such cell between releases.

> **Every other section is an older capture, and each one states its own capture date.** That covers JPEG Decode, Control corpora, AWS cloud baselines, Hardware decoders, Image Codec Decode (superseded in place), EXIF Orientation Overhead, the materialize_masks Batched-GEMM tables, NumPy Interop and `bench_preproc`, along with the Packed RGB Sources notes. The branch-vs-`main` study in Decoder NEON Tiers and `edgefirst-kernels` is the November 3, 2026 capture. Re-collect those sections before using them to argue a regression either way.

---

## Contents

| Section | Captured |
|---------|----------|
| [Overview](#overview) | — |
| [Optimization Performance Reference](#optimization-performance-reference) | penalties from March 2026; other rows link to their sections |
| [Benchmarking Strategy](#benchmarking-strategy) | NV paths December 30, 2026; packed RGB October 25, 2026 |
| [Running Benchmarks](#running-benchmarks) | — |
| [Target Platforms](#target-platforms) | — |
| [JPEG Decode: EdgeFirst vs libjpeg-turbo](#jpeg-decode-edgefirst-vs-libjpeg-turbo) | August 13–15, 2026 |
| [Benchmark Results](#benchmark-results) | December 30, 2026; older subsections state their own dates |
| [C API Preprocessing Benchmark](#c-api-preprocessing-benchmark-bench_preproc) | March 23, 2026 |
| [Decode → Letterbox Pipeline Benchmark](#decode--letterbox-pipeline-benchmark-decode_pipeline_benchmark) | December 30, 2026; allocation check May 17, 2026 |
| [Known Benchmark Gaps](#known-benchmark-gaps) | — |
| [Changelog](#changelog) | — |

---

## Overview

This document tracks EdgeFirst HAL performance across target platforms. It serves as a regression baseline: results are updated with each release to detect performance improvements or regressions introduced by code changes.

Each platform is measured on the CPU and OpenGL backends, and on G2D where present, using the platform's default buffer strategy.

## Optimization Performance Reference

This section is the **benchmark-level reference** for the
[Optimization Guide in README.md](README.md#optimization-guide). The README
states the rules, [ARCHITECTURE.md] explains the mechanism behind each rule,
and the table below quantifies the cost of breaking it on each platform.

| Rule (from README) | Benchmark | Cost when broken |
|--------------------|-----------|------------------|
| Reuse tensors across frames | [§ Tensor Reuse Impact](#tensor-reuse-impact) | i.MX 95 (Mali): **3.3×**; i.MX 8MP (Vivante): **1.7×**; x86 PBO: 1.0× (March 2026) |
| Cache imported camera tensors by inode | [§ Tensor Reuse Impact](#tensor-reuse-impact) (recreate variant); see also [ARCHITECTURE.md § Appendix C][arch-appendix-c] | Equivalent to recreating the source tensor every frame: 3.5 ms penalty per `convert()` on i.MX 95; 2.2 ms on i.MX 8MP (March 2026) |
| Allocate via `ImageProcessor::create_image()` | [§ Image Preprocessing: Letterbox Pipeline](#image-preprocessing-letterbox-pipeline-camera--model-input) | Forced wrong-backend transfer adds the cost of a `glTexSubImage2D` upload (≈full conversion time) on every frame |
| Build the decoder once | [§ Decoder Post-Processing](#decoder-post-processing) | Decoder construction parses the model schema and allocates working buffers — cost depends on output schema complexity |
| One `ImageProcessor` per pipeline thread | [image/ARCHITECTURE.md § GL Concurrency Model][gl-mutex] | Driver-dependent: on Vivante (i.MX 8MP), Adreno (Linux KGSL) and paravirtual GPUs concurrent `convert()` calls serialize through the global `GL_MUTEX` (throughput drops toward single-threaded regardless of core count); on Mali, V3D, Tegra, and real Apple GPUs they run concurrently. One processor per thread is the portable rule. |
| Native CPU feature builds (Rule 6) | [§ materialize_masks Batched-GEMM Optimisation](#materialize_masks-batched-gemm-optimisation) | Soft-float f16 helpers (`__extendhfsf2`) are measurably slower than native `fcvt` / `vcvtph2ps` on the mask kernel hot path; the exact factor depends on vector width and CPU. Verify with `scripts/audit_f16_codegen.sh`. |
| Pass numpy arrays straight to `from_numpy()` (Rule 7) | [§ NumPy Interop Fast-Path](#numpy-interop-fast-path) | A redundant `np.ascontiguousarray` pre-copy on every call. Sized example: `(1, 116, 8400)` f32 transposed view on rpi5-hailo runs ≈ 6.5 ms in HAL's automatic fast path vs ≈ 27 ms in the legacy element-wise loop (4× faster); pre-applying `ascontiguousarray` above HAL adds a redundant copy of the same magnitude. |
| Use `MaskResolution::Scaled` for COCO eval (Rule 8) | [§ materialize_masks Batched-GEMM Optimisation](#materialize_masks-batched-gemm-optimisation) | Threshold-then-upsample (`Proto` followed by binary `cv2.resize`) regresses mask mAP by 0.04–0.05 absolute on YOLOv8-seg / `coco128-seg`. The `Scaled` path is also faster from N ≥ 2 because the batched GEMM amortises across detections instead of being repeated per-detection in caller code. |

[ARCHITECTURE.md]: ARCHITECTURE.md
[gl-mutex]: crates/image/ARCHITECTURE.md#gl-concurrency-model-serialization-policy
[arch-appendix-c]: ARCHITECTURE.md#appendix-c-dma-buf-identity-and-tensor-caching

### How to Reproduce the Numbers

The tensor reuse and import-cache penalties in the table come from the March 2026 `bench_preproc` capture, whose x86 GPU (GTX 1080) is not the one in the current x86-desktop; the other rows link to their own sections. `bench_preproc` has since been removed, so those figures cannot be re-run as published. It measured three variants of the same pipeline:

| Variant | What it does | Maps to README rule |
|---------|--------------|--------------------|
| `reuse` | Single source tensor held alive for all 100 frames | Rule 1 followed |
| `recreate` | Source tensor freed and reallocated every frame | Rule 1 broken (or Rule 3 broken with fd recycling) |
| `pool` | Round-robin through 4 pre-allocated source tensors | Rule 1 followed with multiple in-flight buffers (V4L2 pool simulation) |

`pool` matches `reuse` to within 4% on every embedded platform, confirming
that the EGL image cache scales correctly with pool depth. `recreate` is
the failure mode that an inode-keyed cache (Rule 3) prevents.

See [§ Running `bench_preproc`](#running-bench_preproc) below for the
build and deployment commands. See [TESTING.md § Validating Optimizations][test-opt]
for how to verify your own integration follows each rule.

[test-opt]: TESTING.md#validating-optimizations

---

## Benchmarking Strategy

### Compute Backends

Each benchmark category runs across all available **compute backends**:

| Compute Backend | Description | Platforms |
|----------------|-------------|-----------|
| **CPU** | Pure software using vectorized operations + Rayon parallelism | All |
| **OpenGL** | GPU-accelerated via OpenGL ES shader pipeline | Linux with EGL |
| **G2D** | NXP 2D hardware blitter (Vivante) | NXP i.MX Family |

Future backends may include OpenCL, Vulkan, and other vendor-specific 2D accelerators.

### Buffer Strategies

Orthogonally, each compute backend operates on buffers using different memory and transfer strategies:

| Buffer Strategy | Tensor Type | GPU Transfer Method | When Used |
|----------------|-------------|-------------------|-----------|
| **DMA-buf** | `DmaTensor` | `EGL_EXT_image_dma_buf_import` (zero-copy) | Linux with DMA-heap + compatible GPU driver |
| **PBO** | `PboTensor` | `GL_PIXEL_UNPACK/PACK_BUFFER` (zero-copy GL binding) | OpenGL ES 3.0 when DMA-buf roundtrip fails |
| **Sync** | `MemTensor` | `glTexImage2D` / `glReadnPixels` (memcpy) | Fallback when PBO unavailable |
| **Heap** | `MemTensor` | N/A (CPU-only, no GPU transfer) | CPU backend, or non-Linux platforms |
| **SHM** | `ShmTensor` | N/A (IPC sharing) | Cross-process sharing |

**Backend × buffer combinations:**

| Compute Backend | DMA-buf | PBO | Sync | Heap |
|----------------|---------|-----|------|------|
| **OpenGL** | Yes (preferred) | Yes (fallback) | When PBO unavailable | — |
| **G2D** | Yes (required) | — | — | — |
| **CPU** | — | — | — | Yes |

The published tables use each platform's default transfer path; DMA-buf and PBO are not compared on the same board.

### NV12 / NV16 / NV24 Conversion Paths (sampler vs shader)

Semi-planar YUV (NV12/NV16/NV24) → RGB on the OpenGL backend has two GPU paths,
selectable via the **`EDGEFIRST_NV_CONVERT_PATH`** environment variable
(`sampler` | `shader` | `auto`, default `auto`):

| Path | `NvConvertPath` | Mechanism | YUV→RGB by | Notes |
|------|-----------------|-----------|-----------|-------|
| **Sampler** | `ExternalSampler` | `samplerExternalOES` EGLImage | the **GPU driver** | NV12 only (incl. multiplane). Colorimetry & chroma upsampling are the driver's. |
| **Shader** | `ShaderR8` | R8 `texelFetch` + in-shader matrix | **HAL** (exact, per-tensor) | NV12/NV16/NV24, single-plane (combined buffer). Portable & identical across GPUs. |

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/301 -->
On a **non-DMA** backend (PBO/Sync, e.g. orin) `ShaderR8` uploads the combined
buffer as an R8 texture (`glTexImage2D`) and runs the same shader — so the GPU
NV path is available even without DMA-buf EGLImage import. True-multiplane NV12
(separate Y/UV fds) has no single-buffer R8 view, so it uses `Sampler`, except on
Vivante, where the GL backend declines it to the next backend.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/348 -->
**Correctness (per-pixel Δ vs CPU reference, on-target):** the matrix matches on
every GPU (solid frames ≤1); the divergence is **chroma upsampling**. `Sampler`
uses the driver's *bilinear* chroma (≤55 at chroma edges on V3D & Mali);
`ShaderR8` uses nearest/replicate and matches CPU (≤2). Vivante's sampler is
nearest-like and also matches CPU.

**Data collected:** December 30, 2026.

**Latency (NV12 1280×720 → RGBA, median, `nv_path_benchmark` with each path forced):**

| Platform | GPU | Sampler | Shader | Selected by `auto` |
|----------|-----|---------|--------|--------------------|
| imx8mp-frdm | Vivante GC7000UL | refused | 4.3 ms | **Shader** |
| imx8mp-evk | Vivante GC7000UL | refused | 4.4 ms | **Shader** |
| imx95-pro | Mali-G310 | 1.0 ms | 1.3 ms | **Shader** |
| imx95-evk | Mali-G310 | 1.0 ms | 1.3 ms | **Shader** |
| rpi5-hailo | V3D | 2.0 ms | 2.1 ms | **Shader** |
| jetson-orin-nano | Tegra (NVIDIA) | no DMA-buf import | 583 us | **Shader** |
| iq9075-evk | Adreno 663 | 250 us | 265 us | **Shader** |
| sl1680-luna | PowerVR GE9920 | 1.3 ms | 1.3 ms | **Shader** |
| rk3588-cm3588 | Mali-G610 | 499 us | 442 us | **Shader** |
| mt8390-tungsten | Mali-G57 | 947 us | 1.1 ms | **Shader** |
| x86-desktop | NVIDIA RTX 3090 | no DMA-buf import | 92 us | **Shader** |

Vivante refuses a forced `sampler` and runs the shader, and on jetson-orin-nano and x86-desktop, which do not import DMA-buf, NV sources take the shader whatever the setting, so those cells have no sampler measurement. Where both paths run, they are within 6% of each other on rpi5-hailo, iq9075-evk and sl1680-luna, the sampler reads lower on the i.MX 95 boards and mt8390-tungsten, and the shader reads lower on rk3588-cm3588; `auto` takes the shader for its chroma correctness.

**`auto` policy:** `ShaderR8` on every GPU wherever it can read the
source; multiplane NV12 takes `ExternalSampler`
except on Vivante, where the GL backend declines it.
`EDGEFIRST_NV_CONVERT_PATH` force-overrides the path for benchmarking
and platform bring-up; Vivante refuses `sampler` for NV sources and uses
`ShaderR8`.

Source-width constraint for the `Sampler` (NV12 EGLImage) path: **even width**
(4:2:0 chroma is W/2). The import uses the 64-byte-aligned row pitch, so widths
that are even but not 4-aligned (e.g. 1282) take the zero-copy sampler path; a
driver that still rejects falls back automatically.

### Packed RGB Sources (fused RGB JPEG decode → model input)

A packed `Rgb` DMA-BUF source (what `ImageDecoder::set_output_format(Some(PixelFormat::Rgb))` writes) converts on the GPU on Linux. Each GPU takes the first route it supports (see `crates/image/ARCHITECTURE.md` § *Linux packed RGB source → GPU*):

**Data collected:** October 25, 2026.

| Platform | GPU | Route | Why |
|----------|-----|-------|-----|
| imx95-evk | Mali-G310 | native `BG24` import | the driver lists and samples `DRM_FORMAT_BGR888` exactly, odd widths included |
| imx8mpevk-08 | Vivante GC7000UL | R8 view + shader; a 4K row (11520 bytes, past its 8192-texel limit) is refused and converts on the CPU | `BG24` not listed; libg2d rejects 24-bit sources |
| rpi5-hailo | V3D 7.1 | R8 view + shader | `BG24` not listed |
| iq9075-evk | Adreno 663 | R8 view + shader | `BG24` is listed, but its sampler reads past the end of the buffer (kgsl GPU page faults, ~8 ms stalls when the buffer ends on a page boundary) |

**Latency (letterbox to 640×640, median of 100, `pipeline_benchmark` `pipeline/<res>/RGB->…` cells, GL forced vs CPU forced, 2026-10-25):**

| Platform | Source | → RGBA (GL / CPU) | → RGB (GL / CPU) | → planar RGB (GL / CPU) | → RGB i8 (GL / CPU) |
|----------|--------|-------------------|------------------|-------------------------|---------------------|
| imx95-evk | 720p | 0.86 / 7.78 ms | 1.80 / 6.18 ms | 1.84 / 7.69 ms | 2.54 / 7.67 ms |
| imx95-evk | 1080p | 0.82 / 7.86 ms | 2.43 / 6.35 ms | 2.44 / 7.87 ms | 2.50 / 7.71 ms |
| imx95-evk | 4K | 1.75 / 12.40 ms | 3.18 / 10.87 ms | 3.28 / 12.38 ms | 2.55 / 12.65 ms |
| imx8mpevk-08 | 720p | 7.81 / 9.58 ms | 16.23 / 7.59 ms | 10.92 / 9.38 ms | 19.50 / 9.85 ms |
| imx8mpevk-08 | 1080p | 7.78 / 10.37 ms | 16.29 / 7.97 ms | 10.96 / 10.16 ms | 19.42 / 10.81 ms |
| imx8mpevk-08 | 4K | CPU: 15.89 ms | CPU: 14.11 ms | CPU: 15.69 ms | CPU: 15.85 ms |
| rpi5-hailo | 720p | 1.26 / 2.39 ms | 2.00 / 1.71 ms | 2.40 / 2.50 ms | 2.21 / 1.99 ms |
| rpi5-hailo | 1080p | 2.51 / 2.64 ms | 3.27 / 1.95 ms | 4.37 / 2.88 ms | 3.47 / 2.27 ms |
| rpi5-hailo | 4K | 7.82 / 4.55 ms | 8.53 / 3.99 ms | 8.97 / 4.84 ms | 8.82 / 4.34 ms |
| iq9075-evk | 720p | 2.55 / 4.97 ms | 2.97 / 3.77 ms | 3.28 / 4.59 ms | 2.99 / 4.98 ms |
| iq9075-evk | 1080p | 2.67 / 5.92 ms | 2.74 / 4.97 ms | 3.35 / 5.59 ms | 3.01 / 5.29 ms |
| iq9075-evk | 4K | 3.73 / 7.29 ms | 3.86 / 6.37 ms | 3.91 / 6.54 ms | 3.85 / 7.37 ms |

The GPU route is the default even where the CPU is as fast or faster (V3D, whose Cortex-A76 cores run the CPU letterbox quickly): it keeps the CPU free for decode and post-processing. A buffer the GPU cannot import zero-copy converts on the CPU instead of being uploaded: on Vivante an upload of a 4K frame cost 75 ms against 16 ms on the CPU. Vivante's packed RGB *destinations* cost about 9 ms more than RGBA ones for every source format (NV12 → RGB is 14.1 ms on the GL path at 1080p), so its RGB and int8 RGB columns carry that pass rather than the source import. `EDGEFIRST_FORCE_BACKEND=cpu` selects the CPU. The R8 programs blend rows in the texture unit by default; `EDGEFIRST_GL_NO_NV_HW_FILTER=1` selects the exact 12-fetch shader blend.

With both converts on the GPU, decoding to native NV12 is faster end to end than the fused RGB decode in every cell of the [decode pipeline results](#decode--letterbox-pipeline-benchmark-decode_pipeline_benchmark). On the i.MX 95 the NV12 decode runs on the V4L2 hardware decoder, which has no RGB output, so the fused decode runs on the CPU.

### Buffer Infrastructure Benchmarks

In addition to compute benchmarks, we separately measure:
- **Allocation latency** — `Tensor::new()` for each buffer type (DMA, SHM, Mem, PBO)
- **Map/unmap latency** — `tensor.map()` for each buffer type
- **Memcpy throughput** — read/write bandwidth for mapped buffers

These infrastructure benchmarks isolate the memory subsystem overhead from the compute backend performance.

### Benchmark Categories

1. **Buffer Infrastructure** — Allocation, mapping, and memcpy latency per buffer type
2. **Image Preprocessing** — Camera-to-model pipeline (format conversion + resize + letterbox)
3. **Format Conversion** — Same-size format conversion (no geometric transform)
4. **Resize** — Geometric resize with optional rotation/flip
5. **Post-processing** — Model output decoding (detection, segmentation, NMS)
6. **Mask Rendering** — Segmentation mask materialization and overlay
7. **End-to-End Pipeline** — Full camera → preprocess → decode → render cycle

### Standard Test Configurations

**Input resolutions:**
- 720p (1280×720) — lower-resolution cameras
- 1080p (1920×1080) — standard cameras
- 4K (3840×2160) — high-resolution cameras

**Model input sizes:**
- 640×640 — standard resolution models
- 1280×1280 — high-resolution models

**Source formats:** YUYV, VYUY, NV12, NV16, RGBA, RGB, GREY
**Destination formats:** RGBA, BGRA, RGB, GREY, PlanarRgb (8BPS)
**Output dtypes:** u8 (default), i8 (int8 quantized model input — XOR 0x80 bias)

### Format Abbreviations

| Benchmark Name | PixelFormat | DType | Description |
|---------------|-------------|-------|-------------|
| **RGBA** | `PixelFormat::Rgba` | `U8` | 4-channel packed RGBA |
| **RGB** | `PixelFormat::Rgb` | `U8` | 3-channel packed RGB |
| **8BPS** | `PixelFormat::PlanarRgb` | `U8` | 3× separate u8 planes (R, G, B) |
| **RGB_i8** | `PixelFormat::Rgb` | `I8` | Packed RGB with XOR 0x80 bias |
| **8BPS_i8** | `PixelFormat::PlanarRgb` | `I8` | Planar RGB with XOR 0x80 bias |

### Measurement Methodology

All benchmarks use the `edgefirst-bench` custom harness which:
- Runs in-process (no fork) to avoid GPU driver crashes
- Executes warmup iterations (unmeasured) followed by measured iterations
- Reports: median, mean, min, max, p95, p99
- Reports throughput in MiB/s where applicable

**Standard parameters:** 10 warmup iterations, 100 measured iterations (adjustable per benchmark).

**Table notation:** `—` = not measured; `N/A` = not supported by this backend.

> **Tip:** Use the HAL's built-in [Performance Tracing](README.md#performance-tracing)
> to capture per-call timing in your actual pipeline. Benchmarks measure
> isolated operations; traces reveal how those operations compose and where
> time is spent in real workloads. See
> [ARCHITECTURE.md § Performance Tracing Architecture](ARCHITECTURE.md#performance-tracing-architecture)
> for the recommended perf + tracing workflow.

---

## Running Benchmarks

See [README.md § Benchmarking](README.md#benchmarking) for full instructions on running benchmarks locally, cross-compiling for aarch64, and deploying to target platforms.

**On the board fleet.** The `hardware-bench.yml` workflow (`workflow_dispatch`) runs every case of [`scripts/on-target-bench.sh`](scripts/on-target-bench.sh) on the boards named by runner label, one job per board entry, and summarises them together: a headline table across boards, every case in full, and a CSV of every median. Board entries join labels one runner must all carry with `+`; the default, `imx8mp-evk, imx95-evk, rpi5, orin-nano, iq9075-evk, sl1680-luna, rk3588-cm3588, mt8390-tungsten`, is one board per SoC. The capture in this file also includes imx8mp-frdm, imx95-pro and x86-desktop. Each board's artifact holds one `<case>.json` per case, named as the tables here expect (`pipeline-opengl.json`, `pipeline-cpu.json`, …), and `system.txt` with the CPU and GPU governors, clocks and temperatures at the time of the run. Governors are recorded, never changed. The script prints a warning before the first case and after the last when a cpufreq policy is not on `performance`, when a GPU devfreq device that offers `performance` is on another governor, or when an Adreno GPU is not on the `performance` governor and its `min_pwrlevel` is not 0; a GPU whose minimum and maximum frequencies are equal is not reported. `system.txt` lists the reported policies and devices as `governor_warning`. It does not check memory-controller devfreq devices. Before a run whose numbers are meant for this file, set `performance`, including on the `dmc` device of rk3588-cm3588, and on Adreno set `min_pwrlevel` to 0. The `-opengl` cases force the GL backend, so a GL path that falls back to the CPU fails its case instead of reporting a CPU number. The same script runs by hand from a bench bundle over ssh; see the README.

### Benchmark Binaries

| Binary | Crate | What It Measures |
|--------|-------|-----------------|
| `tensor_benchmark` | `edgefirst-tensor` | Tensor allocation and map/unmap latency across buffer types (Heap, SHM, DMA) |
| `image_benchmark` | `edgefirst-image` | JPEG loading, format convert, resize operations across buffer backends |
| `pipeline_benchmark` | `edgefirst-image` | Letterbox pipeline and format conversion (camera→model input), from YUYV, NV12 and packed RGB sources |
| `nv_path_benchmark` | `edgefirst-image` | NV12/16/24 sampler-vs-shader A/B (set `EDGEFIRST_NV_CONVERT_PATH=sampler\|shader`); synthesized sources, no testdata |
| `decode_pipeline_benchmark` | `edgefirst-image` | JPEG decode → letterbox convert end-to-end (strided input, HWC/CHW output), decoding to native NV12 and, as `rgb_*` cells, fused to packed RGB |
| `nvjpeg_benchmark` | `edgefirst-image` | nvJPEG GPU decode into CUDA-backed PBO (`codec/jpeg/nvjpeg/rgbi/*` cells); on-target only, skips cleanly without CUDA |
| `mask_benchmark` | `edgefirst-image` | Mask rendering: draw_decoded_masks, draw_proto_masks, hybrid path |
| `mask_decode_benchmark` | `edgefirst-image` | Focused mask decode on the RETINA (scaled) path |
| `convert_matrix_benchmark` | `edgefirst-image` | GL convert across the memory × format matrix |
| `batch_convert_benchmark` | `edgefirst-image` | Deferred view-tile converts vs. eager, one tile at a time |
| `tiled_convert_benchmark` | `edgefirst-image` | Confirms CPU convert cost scales with the requested crop area, not the source frame area |
| `cpu_preprocess_benchmark` | `edgefirst-image` | CPU JPEG-preprocessing path, profiled against the Jetson Orin Nano |
| `parallel_processors_benchmark` | `edgefirst-image` | Multi-processor GL throughput scaling; shows where the serialization policy binds |
| `opencv_benchmark` | `edgefirst-image` | OpenCV baseline comparison for same operations |
| `decoder_benchmark` | `edgefirst-decoder` | YOLO detection/segmentation post-processing, NMS, dequantization |
| `kernels_benchmark` | `edgefirst-kernels` | Softmax, sigmoid, DFL, dist2bbox and mask-dot kernels on every CPU tier (`scalar`, `neon`, `neon_fp16`, `neon_dotprod`) |
| `codec_benchmark` | `edgefirst-codec` | JPEG/PNG decode into pre-allocated tensors vs. image crate and zune-png; NEON tiers on AArch64, `IntelTier` (SSE2/SSE4.1/AVX2) on x86-64, vectorised type conversion |
| `tracker_benchmark` | `edgefirst-tracker` | ByteTrack association and track lifecycle |

`crates/image` also carries a `sanity_check` binary. It is an adaptive smoke check
over letterbox format combinations, not a benchmark, and feeds no results table.

JSON files are collected in `benchmarks/<platform>/` and processed by `.github/scripts/generate_benchmark_tables.py` to produce the tables in this document.

---

## Target Platforms

### maivin (Torizon 7)

| Property | Value |
|----------|-------|
| **Platform ID** | `maivin` |
| **SoC** | NXP i.MX 8M Plus Industrial Variant |
| **CPU** | 4× Cortex-A53 @ 1.6 GHz |
| **GPU** | Vivante GC7000UL (OpenGL ES 3.1) |
| **RAM** | 4 GB LPDDR4 |
| **OS** | Torizon OS 7 (Linux 6.6) |
| **G2D** | Yes (Vivante) |
| **DMA-buf** | Yes (CMA) |
| **Notes** | Primary production target; G2D + OpenGL + DMA-buf all available |

### imx8mp-frdm

| Property | Value |
|----------|-------|
| **Platform ID** | `imx8mp-frdm` |
| **SoC** | NXP i.MX 8M Plus (FRDM-IMX8MPLUS) |
| **CPU** | 4× Cortex-A53 @ 1.8 GHz (no FP16 arithmetic, no dot product) |
| **GPU** | Vivante GC7000UL (OpenGL ES 3.1, galcore) |
| **RAM** | 4 GB LPDDR4 (MemTotal 3.5 GiB, 960 MiB CMA) |
| **OS** | EdgeFirst Yocto 2026.12.0~dev, NXP i.MX BSP 6.18.54-2.2.0 (Linux 6.18.54) |
| **G2D** | Yes (Vivante) |
| **DMA-buf** | Yes (CMA) |
| **Notes** | NXP evaluation board; same SoC as maivin. **NV12→planar on GL renders in two passes** (the single-pass draw hangs the GPU, see [#301](https://github.com/EdgeFirstAI/hal/issues/301)). |

### imx8mp-evk

| Property | Value |
|----------|-------|
| **Platform ID** | `imx8mp-evk` |
| **SoC** | NXP i.MX 8M Plus (i.MX8MPlus EVK; fleet unit `imx8mpevk-06`) |
| **CPU** | 4× Cortex-A53 @ 1.8 GHz (no FP16 arithmetic, no dot product) |
| **GPU** | Vivante GC7000UL (OpenGL ES 3.1, galcore) |
| **RAM** | 6 GB LPDDR4 (MemTotal 5.5 GiB, 960 MiB CMA) |
| **OS** | EdgeFirst Yocto 2026.12.0~dev, NXP i.MX BSP 6.18.54-2.2.0 (Linux 6.18.54) |
| **G2D** | Yes (Vivante) |
| **DMA-buf** | Yes (CMA) |
| **Notes** | The `imx8mp-evk` runner identity the hardware-bench workflow targets by default; same SoC and BSP as imx8mp-frdm. |

### imx95-frdm

| Property | Value |
|----------|-------|
| **Platform ID** | `imx95-frdm` |
| **SoC** | NXP i.MX 95 (FRDM-IMX95) |
| **CPU** | 6× Cortex-A55 @ 1.8 GHz (FP16 arithmetic and dot product) |
| **GPU** | Mali-G310 (Arm Mali driver, `/dev/mali0`; OpenGL ES 3.1) |
| **RAM** | 8 GB (MemTotal 7.5 GiB, 960 MiB CMA) |
| **OS** | EdgeFirst Yocto 2026.10.0~dev, NXP i.MX BSP 6.18.37-2.1.0 (Linux 6.18.37) |
| **G2D** | Yes (`libg2d.so.2`, DPU backend) |
| **DMA-buf** | Yes (CMA) |
| **Notes** | Next-gen NXP platform; Mali GPU replaces Vivante. Not part of the December 30, 2026 capture, where imx95-pro takes its place in the generated tables; the OS row is the BSP of its last capture |

### imx95-pro

| Property | Value |
|----------|-------|
| **Platform ID** | `imx95-pro` |
| **SoC** | NXP i.MX 95 (FRDM-IMX95-PRO, Ara-240 on PCIe) |
| **CPU** | 6× Cortex-A55 @ 1.8 GHz (FP16 arithmetic and dot product) |
| **GPU** | Mali-G310 (Arm Mali driver, `/dev/mali0`; OpenGL ES 3.1) |
| **RAM** | 16 GB (MemTotal 15.4 GiB, 960 MiB CMA) |
| **OS** | EdgeFirst Yocto 2026.12.0~dev, NXP i.MX BSP 6.18.54-2.2.0 (Linux 6.18.54) |
| **G2D** | Yes (`libg2d.so.2`, DPU backend) |
| **DMA-buf** | Yes (CMA) |
| **Notes** | The FRDM i.MX 95 board of the December 30, 2026 capture, in place of imx95-frdm. Same SoC, GPU and BSP as imx95-evk |

### imx95-evk

| Property | Value |
|----------|-------|
| **Platform ID** | `imx95-evk` |
| **SoC** | NXP i.MX 95 (i.MX95 19X19 EVK) |
| **CPU** | 6× Cortex-A55 @ 1.8 GHz (FP16 arithmetic and dot product) |
| **GPU** | Mali-G310 (Arm Mali driver, `/dev/mali0`; OpenGL ES 3.1) |
| **RAM** | 16 GB LPDDR5 (MemTotal 15.3 GiB, 960 MiB CMA) |
| **OS** | EdgeFirst Yocto 2026.12.0~dev, NXP i.MX BSP 6.18.54-2.2.0 (Linux 6.18.54) |
| **G2D** | Yes (`libg2d.so.2`, DPU backend) |
| **DMA-buf** | Yes (CMA) |
| **Notes** | The `imx95-evk` runner identity the hardware-bench workflow targets by default |

### jetson-orin-nano

| Property | Value |
|----------|-------|
| **Platform ID** | `jetson-orin-nano` |
| **SoC** | NVIDIA Jetson Orin Nano (Engineering Reference Developer Kit Super, tegra234) |
| **CPU** | 6× Cortex-A78AE @ 1.7 GHz (FP16 arithmetic and dot product) |
| **GPU** | NVIDIA Ampere (1024 CUDA cores) |
| **RAM** | 8 GB LPDDR5 (MemTotal 7.4 GiB) |
| **OS** | Ubuntu 22.04.5 LTS, L4T R36.4.7 (Linux 5.15.148-tegra) |
| **G2D** | No |
| **DMA-buf** | No `/dev/dma_heap` (NVIDIA `nvmap` allocator); GL sources and destinations use the PBO path |
| **Notes** | NVIDIA EGL does not import system-heap DMA-buf; PBO is the GL transfer path. With no `/dev/dma_heap`, the tensor tables have no Jetson DMA rows |

### rpi5-hailo

| Property | Value |
|----------|-------|
| **Platform ID** | `rpi5-hailo` |
| **SoC** | Broadcom BCM2712 (Raspberry Pi 5 Model B Rev 1.1, Hailo-8L on PCIe) |
| **CPU** | 4× Cortex-A76 @ 2.4 GHz (FP16 arithmetic and dot product) |
| **GPU** | VideoCore VII (OpenGL ES 3.1 via Mesa V3D) |
| **RAM** | 8 GB LPDDR4X (MemTotal 7.9 GiB) |
| **OS** | Raspberry Pi OS, Debian 13 (trixie) (Linux 6.18.50+rpt-rpi-2712) |
| **G2D** | No |
| **DMA-buf** | Yes (64 MB CMA; system heap when CMA is full) |
| **Notes** | Mesa V3D driver; RGB/RGB_i8 packed GL via two-pass packing shader |

### x86-desktop

| Property | Value |
|----------|-------|
| **Platform ID** | `x86-desktop` |
| **SoC** | — |
| **CPU** | Intel Core i9-11900K (Rocket Lake, 8 cores / 16 threads, up to 5.3 GHz; intel_pstate, `performance` governor for the December 30, 2026 capture) |
| **GPU** | NVIDIA GeForce RTX 3090 (proprietary driver 580.196.07) |
| **RAM** | 64 GB |
| **OS** | Ubuntu 22.04.5 LTS (Linux 5.15.0-208-generic) |
| **G2D** | No |
| **DMA-buf** | DMA allocation works but NVIDIA EGL cannot import — PBO path |
| **Notes** | Development platform; PBO backend primary, DMA-buf roundtrip fails. The decoder and kernels run their portable (scalar-tier) code on x86-64. The GL backend converts YUYV and NV12 sources by upload; VYUY converts on the CPU |

### iq9075-evk

| Property | Value |
|----------|-------|
| **Platform ID** | `iq9075-evk` |
| **SoC** | Qualcomm IQ-9075 (QCS9075 / SA8775P family; Qualcomm IQ 9075 EVK) |
| **CPU** | 8× Cortex-A78C @ 2.36 GHz, two 4-core clusters (FP16 arithmetic and dot product) |
| **GPU** | Adreno 663 (KGSL) |
| **RAM** | 36 GB (MemTotal 34.4 GiB) |
| **OS** | Ubuntu 24.04.5 LTS (Linux 6.8.0-1090-qcom) |
| **G2D** | No |
| **DMA-buf** | Yes (`system` heap, 164 MiB CMA) |
| **Notes** | The `iq9075-evk` runner identity. Runs as a non-root user. Its multi-threaded decoder cells vary several-fold between runs (`per_scale/640x640/dense` spanned 301–1867 µs over 21 rounds on November 3, 2026, and the single run of December 30, 2026 reads 115 µs), so single-cell comparisons on this board need many rounds |

### sl1680-luna

| Property | Value |
|----------|-------|
| **Platform ID** | `sl1680-luna` |
| **SoC** | Synaptics SL1680 (Toradex Luna SL1680) |
| **CPU** | 4× Cortex-A73 @ 2.1 GHz |
| **GPU** | PowerVR Rogue GE9920 (OpenGL ES 3.2, DDK 24.2) |
| **RAM** | 4 GB LPDDR4, 32-bit bus (MemTotal 3.3 GiB, 500 MiB CMA) |
| **OS** | Common Torizon OS 7.8.0+build.7 (scarthgap) (Linux 6.12.11) |
| **G2D** | No |
| **DMA-buf** | Yes (`reserved` CMA heap and `system`; root-only until the udev rule in the README's Synaptics SL1680 on Torizon OS section) |
| **Notes** | F16 and F32 destinations run on the CPU: the GPU does not import RGBA16F DMA-BUFs. NV12 destinations render on the GPU at every size except exact YUV copies. |

### rk3588-cm3588

| Property | Value |
|----------|-------|
| **Platform ID** | `rk3588-cm3588` |
| **SoC** | Rockchip RK3588 (FriendlyElec CM3588 Plus) |
| **CPU** | 4× Cortex-A76 @ 2.3–2.35 GHz + 4× Cortex-A55 @ 1.8 GHz |
| **GPU** | Mali-G610 MC4 (`libmali` g13p0, Mali kbase driver) |
| **RAM** | 16 GB (MemTotal 15.6 GiB, 128 MiB CMA) |
| **OS** | Debian 13 (Linux 6.1.141, vendor kernel) |
| **G2D** | No |
| **DMA-buf** | Yes (`cma`, `cma-uncached` and `system` heaps; `video` group on the stock image, see the README's Rockchip RK3588 on Debian section) |
| **Notes** | F16 DMA-BUF destinations render on the GPU; F32 destinations run on the CPU. No hardware video codec: the vendor kernel's VPU is reachable only through Rockchip's MPP, which the HAL does not use. |

### mt8390-tungsten

| Property | Value |
|----------|-------|
| **Platform ID** | `mt8390-tungsten` |
| **SoC** | MediaTek MT8390 (Genio 700; Ezurio Tungsten700 SMARC DVK) |
| **CPU** | 2× Cortex-A78 @ 2.2 GHz + 6× Cortex-A55 @ 2.0 GHz (FP16 arithmetic and dot product) |
| **GPU** | Mali-G57 (Arm Mali kbase driver) |
| **RAM** | 8 GB (MemTotal 7.7 GiB, 960 MiB CMA) |
| **OS** | EdgeFirst Yocto 2026.12.0~rc2, Ezurio EZ BSP 5.0.107.1 (Linux 6.6.152-mtk) |
| **G2D** | No |
| **DMA-buf** | Yes (`linux,cma` and `system` heaps) |
| **Notes** | Hardware JPEG and video codecs are MediaTek's V4L2 `mtk-jpeg` and `mtk-vcodec`; the video decoder writes MM21 frames |

### mbp-m2-max

| Property | Value |
|----------|-------|
| **Platform ID** | `mbp-m2-max` |
| **Model** | MacBook Pro Mac14,5 |
| **SoC** | Apple M2 Max |
| **CPU** | 12 cores (8 Performance + 4 Efficiency, ARMv8.6-A, NEON + dotprod + i8mm + FP16) |
| **GPU** | Apple integrated 38-core (M2 Max), driven via ANGLE → Metal |
| **RAM** | 32 GB unified memory |
| **OS** | macOS 26+ (`aarch64-apple-darwin`) |
| **G2D** | No (Linux-only) |
| **DMA-buf** | No (Linux-only); HAL maps `TensorMemory::DmaBuf` onto IOSurface for zero-copy bind |
| **GL Transfer Backend** | IOSurface (zero-copy via `EGL_ANGLE_iosurface_client_buffer`) |
| **Notes** | Apple Silicon developer platform. ANGLE supplies `libEGL.dylib` and `libGLESv2.dylib` — either the signed EdgeFirst release via `scripts/fetch-angle.sh` or the Homebrew tap — and translates GLES 3.0 → Metal, so the same shader source used on Linux GPUs runs unchanged. Since 0.25.0 macOS runs the shared GL engine and inherits its full conversion matrix; the GL rows in the tables below predate that and still reflect the old YUYV→RGBA-only backend (Known Gap #17). |

---

## JPEG Decode: EdgeFirst vs libjpeg-turbo

**Scope:** JPEG bytes → decoded raster in memory. Letterbox / model-input
preprocessing (`ImageProcessor::convert()`) is a separate measurement and is not
included here. Eight arms:

| Arm | Command |
|-----|---------|
| **EdgeFirst** | `hal_cpu --decode-only` — accurate `islow`-class IDCT, the default |
| **EdgeFirst `fast`** | same, `EDGEFIRST_CODEC_DCT=fast` — opt-in AAN `ifast`-class IDCT (`DctMethod::Fast`) |
| **Turbo `islow`** | `turbojpeg_bench --dct accurate` — libjpeg-turbo's default IDCT |
| **Turbo `ifast`** | `turbojpeg_bench --dct fast` |
| **zune-jpeg** | `rust_jpeg --engine zune` — YCbCr out on the YUV arm, RGB on the RGB arm; built with its `x86` **and `neon`** SIMD features (both default-on in zune-jpeg 0.5.15, pinned explicitly in the harness), so its NEON IDCT / colour-convert / upsampling kernels are active on the ARM boards — confirmed by a direct neon-on/off A/B (1.16–1.20× on rpi5-hailo), not just the features table; see § JPEG Decode's "Against the Rust ecosystem" bullet |
| **image crate** | `rust_jpeg --engine image` — **zune-jpeg behind the `image` 0.25 wrapper**, not an independent decoder: `load_from_memory` + `to_rgb8` (allocates per call; RGB only, its API exposes no raw-YUV output). Its row measures the wrapper's per-call allocation and colour handling on top of zune |
| **stb_image** | `stb_bench` — v2.30 single-header baseline (public domain/MIT); fixed accurate-class IDCT with SSE2 (auto) / NEON (enabled) SIMD; RGB only, allocates per call (its API has no decode-into). Pixel parity vs **in-process `islow`** (`stb_bench --parity`, dlopen'd libturbojpeg, no CLI in the path): max abs diff 3, mean 0.012–0.058 across all six corpora |
| **Wuffs** | `wuffs_bench` — Google's memory-safe decoder, v0.4.0-alpha.10 transpiled C (Apache-2.0); single fixed IDCT, **bit-exact** vs in-process `islow` (`wuffs_bench --parity`; max abs diff 0 on every one of the six corpora); RGB only (3-byte, via its swizzler — measurably its slow path, see the "floor" bullet below), high-water buffer reuse |

The YUV arm stops after decode into a YUV layout with no RGB colour step
(EdgeFirst `--decode-fmt native` NV12/16/24, turbo `tjDecompressToYUV2`
planar, zune interleaved YCbCr); the RGB arm decodes to interleaved RGB
(EdgeFirst's fused MCU write, `TJPF_RGB`, zune/image RGB). The YUV output
layouts are the right conceptual comparison — every arm stops in YCbCr —
but they are not byte-identical: turbo writes fully-planar, row-padded
Y/Cb/Cr planes while EdgeFirst writes semi-planar NV formats, so the write
patterns differ even though neither pays a colour conversion. COCO `val2017`
is 4:4:4, so the fused RGB write engages. zune's YUV arm skips COCO's few
greyscale images (its Luma→YCbCr mapping is unimplemented); the other arms
decode them. Quantified rather than assumed: val2017 has exactly 10
greyscale files out of 5000, and the harness's evenly-spaced `n=200` sampling
(`list_jpegs`: stride `len/n` across the sorted directory) selects **zero**
of them — verified by replicating the sampling against the full corpus. Every
arm's n=200 YUV sample is the same 200 images; the skip has no effect on any
number in this document.

**Why both zune-jpeg and the `image` crate are kept as separate arms**,
even though `image` wraps zune internally: the `image` row measures a real,
consistently-positive cost — per-call allocation plus `to_rgb8` conversion —
that a caller choosing the ergonomic wrapper actually pays. RGB arm,
`image` ÷ zune p50, val2017:

| Board | zune | image | overhead |
|---|---|---|---|
| rpi5-hailo | 4.411 ms | 4.939 ms | +12.0% |
| orin-nano | 6.834 ms | 8.385 ms | +22.7% |
| x86-desktop | 1.932 ms | 2.041 ms | +5.6% |
| imx95-pro | 12.006 ms | 12.986 ms | +8.2% |
| imx8mp-frdm | 13.878 ms | 14.607 ms | +5.3% |
| mbp-m2-max | 2.119 ms | 2.345 ms | +10.7% |

Positive on all six boards, and above the row's own round-to-round spread on
five of six (worst spread anywhere in this document is 6.6%, on
mbp-m2-max — the one board where overhead and spread sit closest). Dropping
either arm would hide a real number a caller can measure.

All arms are native binaries — `hal_cpu` / `rust_jpeg` (Rust) and the C
arms `modules/turbojpeg/bench.c`, `stb_bench`, and `wuffs_bench` (the
latter two built on the shared `modules/cbench/cbench.h` harness header) —
measured by harnesses that agree on image selection, preload before timing,
`CLOCK_MONOTONIC` around decode alone, percentile index, median-CI ranks,
and MP/s. A Python driver on one side only would put interpreter dispatch
and FFI marshalling inside the timed region.

Buffer policy is matched wherever each API allows it: EdgeFirst decodes into
a reused tensor pool, turbo into a reused high-water output buffer, and zune
via `decode_into` into a reused buffer — no arm pays a steady-state
allocation per frame. The `image` arm allocates per call by design; that is
the wrapper overhead its row exists to show. Every arm decodes
single-threaded on one pinned core (zune-jpeg itself is single-threaded —
the multi-core post-processing zune-image advertises is not in play),
matching libjpeg-turbo's one-thread-per-image model, and timing stops at the
decoded raster, the same decode-only convention `tjbench` uses. mozjpeg has
no row because its decoder *is* libjpeg-turbo's (it is an encoder-focused
fork); Intel IPP has no row because Intel discontinued its JPEG codec sample
(UIC), leaving no supported IPP JPEG decoder to benchmark short of
hand-assembling one from primitives.

**On the IDCT accuracy classes.** libjpeg-turbo decompresses with either the
accurate `islow` IDCT or the faster, lower-accuracy `ifast` one; **`islow` is
its default**, and it is the kernel EdgeFirst's default implements, so
EdgeFirst↔`islow` is the like-for-like comparison and the one claims should
quote. EdgeFirst's opt-in `fast` mode is the same trade turbo's `ifast`
makes, so `fast`↔`ifast` is the like-for-like comparison within the fast
class. The measured `islow`↔`ifast` gaps (5–11%) sit inside libjpeg-turbo's
own documented range — its `doc/libjpeg.txt` puts `ifast` "generally about
5-15% faster" than `islow` on non-AVX2 CPUs and "similar" on AVX2, and its
3.0 ChangeLog calls the fast algorithms "a legacy feature" — so a reader
remembering a larger historical `ifast` advantage is remembering older
hardware. Measured on 1000 COCO images (`dct_compare`), EdgeFirst `fast` vs
the default kernel: cosine similarity mean 0.99998 / worst 0.99985, PSNR
mean 51.4 dB / worst 42.1 dB, max pixel delta 24. mAP impact is not yet
measured; `fast` stays opt-in.

#### Accuracy: every arm vs `islow`, one reference, one metric set

Before this revision, accuracy was measured three different ways against
three different references (a `djpeg` CLI parity check for stb/Wuffs with an
unstated sample size, EdgeFirst's box upsample against turbo's box upsample,
and `fast` against EdgeFirst's own accurate path) — three arms covered, five
not, and two comparisons that couldn't be placed on the same axis. This
section replaces all of it: **TurboJPEG `islow`, decoded in-process via the
same dlopen'd library the turbo arm above already uses, is the single
accuracy reference for every arm.** `islow` is not measured against itself
(`ref` in the tables below); every other arm — including turbo `ifast`
itself — gets a real cosine / mean|Δ| / max|Δ| / PSNR row, plus a
performance ratio against `islow` on the same host (`mbp-m2-max`, so
accuracy and performance are measured on the same machine, not stitched
across hosts). **Bold** marks the best cell per column, extending this
document's existing "bold = fastest" table convention to the accuracy
columns too.

Tooling: `rgb_parity --engine <arm> --reference {matched,accurate}` (Rust
arms — EdgeFirst accurate/fast, zune, image, and `turbo-ifast` itself, which
compares `TJFLAG_FASTDCT` against plain `islow`) and `stb_bench
--parity`/`wuffs_bench --parity` (C arms, same dlopen pattern). n=200 for
COCO corpora, n=62 (full corpus) for CLIC.

**4:4:4 sources (`val2017`) — no chroma resampling on either side, so every
arm is compared against plain `islow`:**

| Arm | cosine | mean&#124;Δ&#124; | max&#124;Δ&#124; | PSNR | perf vs `islow` |
|---|---|---|---|---|---|
| turbo `islow` | ref | ref | ref | ref | ref |
| turbo `ifast` | 0.99990 | 1.245 | 24 | 43.3 dB | 1.04× |
| EdgeFirst accurate | 0.99999 | 0.309 | 3 | 52.0 dB | **1.36×** |
| EdgeFirst `fast` | 0.99994 | 0.745 | 24 | 46.5 dB | **1.49×** |
| zune-jpeg | **0.999999** | **0.013** | 3 | 66.3 dB | 0.75× |
| image crate | **0.999999** | **0.013** | 3 | 66.3 dB | 0.69× |
| stb_image | **0.999999** | 0.014 | 3 | 66.9 dB | 0.57× |
| Wuffs | **1.000000** | **0.000** | **0** | **∞** | 0.53× |

**A real, previously-unmeasured finding, not a regression:** EdgeFirst's
direct-write RGB path — the one behind the headline RGB numbers on this
primarily-4:4:4 corpus, whose only prior coverage was SIMD-vs-scalar
self-comparison — sits at 52.0 dB / max|Δ| 3 against `islow`, materially
below zune/image/stb's 66–67 dB despite there being **no chroma resampling
involved on either side of this comparison**. This isolates the cause to
colour-conversion rounding, not chroma upsampling: EdgeFirst's YCbCr→RGB
kernels differ from `islow`'s by a small, consistent few-LSB rounding
difference on nearly every pixel (mean|Δ| 0.3, vs zune's 0.013 — an outlier
pattern, not a systematic one), bounded to max|Δ| 3, the same order of
magnitude this document already publishes for EdgeFirst's SIMD-vs-scalar
kernel tolerances. **This also reframes the box-upsample path's ~51 dB
figure below**: it is not primarily a chroma-upsample cost — the same ~52 dB
shows up here with zero chroma resampling involved. The chroma upsample
choice costs comparatively little on top of a baseline that colour-conversion
rounding already sets.

**Native 4:2:0 sources (`val2017-yuv420`) — box-upsample arms (EdgeFirst)
matched against `islow + TJFLAG_FASTUPSAMPLE`; stb/Wuffs, which do their own
internal (non-box) upsampling, stay matched against plain `islow` as above;
zune/image are shown against the box comparator for a consistent table
shape, with the caveat below:**

| Arm | cosine | mean&#124;Δ&#124; | max&#124;Δ&#124; | PSNR | perf vs `islow` |
|---|---|---|---|---|---|
| turbo `islow` (+ box upsample) | ref | ref | ref | ref | ref |
| turbo `ifast` (plain, Table B ref) | 0.99995 | 0.989 | 10 | 45.5 dB | 1.06× |
| EdgeFirst accurate (box, matched) | 0.99999 | 0.304 | 3 | 52.0 dB | **1.38×** |
| EdgeFirst `fast` (box, matched) | 0.99999 | 0.305 | 9 | 52.5 dB | **1.51×** |
| zune-jpeg | 0.99987 | 0.747 | 103 | 44.4 dB | 0.74× |
| image crate | 0.99987 | 0.747 | 103 | 44.4 dB | 0.66× |
| stb_image (own upsample, vs plain `islow`) | 0.999997 | 0.058 | 3 | 59.3 dB | 0.50× |
| Wuffs (own upsample, vs plain `islow`) | **1.000000** | **0.000** | **0** | **∞** | 0.42× |

**Caveat on zune/image's row:** their max|Δ| jumps to 103 (vs 3 on the 4:4:4
table) once the reference is turbo's *box* upsample specifically — likely a
chroma-upsample **filter-class** mismatch (zune's own 4:2:0 upsample
algorithm isn't publicly documented as box/nearest), the same
matched-vs-unmatched confusion this document's own box-upsample history
already went through and corrected. This is flagged, not resolved — treat
zune/image's 4:2:0 numbers above as directional, not a confirmed
matched-class comparison, until zune's upsample filter is confirmed.

**EdgeFirst YUV (native NV12), a second previously-unmeasured path** — Y-plane
only (turbo `tjDecompressToYUV2`, no chroma involved, so this isolates the
IDCT from both colour conversion and chroma upsampling):

| Corpus | Arm | cosine | mean&#124;Δ&#124; | max&#124;Δ&#124; | PSNR |
|---|---|---|---|---|---|
| val2017 (4:4:4) | EdgeFirst accurate | 0.99999 | 0.122 | 1 | 57.3 dB |
| val2017 (4:4:4) | EdgeFirst `fast` | 0.99994 | 0.655 | 23 | 47.5 dB |
| val2017-yuv420 | EdgeFirst accurate | 0.99999 | 0.122 | 1 | 57.3 dB |
| val2017-yuv420 | EdgeFirst `fast` | 0.99999 | 0.220 | 8 | 54.5 dB |

The Y-plane (IDCT only, no colour conversion) is tighter than the RGB rows
above (max|Δ| 1 vs 3) — consistent with the RGB gap being dominated by
colour-conversion rounding, not IDCT divergence. **This closes the review's
two flagged coverage gaps** (EdgeFirst 4:4:4 direct-write RGB, EdgeFirst
native YUV) — both now have a real accuracy number against an external
reference for the first time; neither shows anything alarming, and both are
now measured rather than assumed.

**The combined claim, both halves against the same reference:** EdgeFirst
matches `islow`'s accuracy class (bounded max|Δ| 3 on RGB, max|Δ| 1 on the
Y-plane — small, consistent, colour-conversion-rounding-level, not a
different accuracy trade) while decoding 1.36–1.51× faster than it, measured
on the same host against the same reference.

Re-captured 2026-08-13 under the updated protocol (`decode-ab-sweep.sh`,
`CARGO_PROFILE=release`, no perf/trace): three interleaved rounds per host
with all arms alternating inside each round, pinned to one core, n=200 drawn
evenly spaced across the corpus by **every** arm; the quoted number is the
**median across rounds' p50s**, with each round's p50, the min–max spread,
the mean, and a nonparametric 95% CI on the median recorded in the run
outputs, and per-host build/run `provenance.txt` (toolchains, comparator
library path/version, governor, clocks) written next to them. Decoder state:
register-cached bit cursor, fast-AC terminator baking, entropy-derived IDCT
tiers, paired-coefficient probe (High tier), dedicated 4:4:4 MCU loop,
SSE4.1 fused-RGB block kernel. The orin-nano row was captured on the
fallback unit (an alternate Orin Nano Super devkit; the prior capture
established its turbo baseline matches orin-nano within 0.1%). x86-desktop
is the same i9-11900K host as prior x86 captures. mbp-m2-max is
this Apple Silicon MacBook itself, run in-process rather than over SSH (the
board label has no separate host, hence a committed local-runner script,
`decode-ab-sweep-macos-local.sh`, instead of an SSH target). macOS has no
`taskset`-equivalent hard pin, so every arm's `main()` instead calls an
advisory `QOS_CLASS_USER_INTERACTIVE` hint (`pin_qos()` in
`benchmarks/common`/`cbench.h`/`turbojpeg`'s own copy) biasing the scheduler
toward the performance cores, and this board runs **5 rounds** instead of
the Linux boards' 3 to average out more of what an advisory hint can't fix.
Measured effect: this row's own worst-cell spread dropped from 7.7% (3
rounds, no QoS hint) to 6.6% (5 rounds, QoS hint) — a real but partial
improvement, as expected from an advisory-only mechanism; still the widest
in the table, still fully disclosed rather than hidden by picking a
favourable round count. Power/thermal state recorded in this row's
`provenance.txt` (AC power, Low Power Mode off, no thermal throttling) —
see § Build & run provenance. No run failed anywhere. Round-to-round spread
is mostly sub-1% but not uniformly — see the "Max spread" column below
(worst observed: 6.6%, mbp-m2-max RGB `hal`, QoS-hinted/unpinned; worst
pinned: 5.5%, rpi5-hailo RGB `tj_ifast`). The headline `EdgeFirst`/`Turbo
islow` cells are not immune: `hal`'s own worst spread across every
board/format cell in this table is 6.6% (mbp-m2-max RGB); on the pinned
Linux boards `hal`'s worst is 4.5% (rpi5-hailo YUV, a single high first
round — 2.464 ms vs 2.357/2.372 ms on rounds 2–3, most likely
cold-cache/first-touch rather than genuine measurement noise, since every
other arm's round 1 on that same host/corpus is unremarkable); `tj_islow`'s
worst is 2.9% (mbp-m2-max RGB — down from 7.0% pre-QoS/pre-5-round) / 2.3%
pinned (imx8mp-frdm YUV). None of this changes which arm wins a cell — the
gaps between arms are far larger than any observed spread — but it does
mean single-round numbers would occasionally overstate a lead; the
published figures are always the multi-round median for exactly this
reason.

All numbers are p50 ms; lower is better. **Bold** marks the fastest arm in
each accuracy class (accurate: EdgeFirst vs turbo `islow`; fast: EdgeFirst
`fast` vs turbo `ifast`).

Max round-to-round spread (`(max−min)/median` across all 3 rounds, worst arm
in that row) is reported per row rather than per cell, to keep the table
readable — see the per-cell `spread=[lo,hi]` values in each host's
`decode-ab-sweep/val2017/summary.txt` for the full breakdown.

| Board | Core | Arm | EdgeFirst | EF `fast` | Turbo `islow` | Turbo `ifast` | zune-jpeg | image | stb | Wuffs | Max spread |
|-------|------|-----|-----------|-----------|---------------|---------------|-----------|-------|-----|-------|------------|
| rpi5-hailo | A76 | YUV | **2.372** | **2.072** | 3.173 | 2.900 | 4.115 | — | — | — | 4.8% (tj_ifast) |
| | | RGB | **2.574** | **2.263** | 3.356 | 3.110 | 4.411 | 4.939 | 5.423 | 7.312 | 5.5% (tj_ifast) |
| orin-nano | A78AE | YUV | **3.719** | **3.178** | 5.144 | 4.627 | 6.404 | — | — | — | 1.0% (hal) |
| | | RGB | **4.012** | **3.461** | 5.491 | 4.984 | 6.834 | 8.385 | 7.859 | 9.884 | 1.2% (zune) |
| x86-desktop | Rocket Lake i9-11900K | YUV | **1.222** | 1.221 | 1.433 | 1.364 | 1.911 | — | — | — | 1.2% (tj_ifast) |
| | | RGB | **1.323** | 1.321 | 1.504 | 1.432 | 1.932 | 2.041 | 2.511 | 2.726 | 4.3% (stb) |
| imx95-pro | A55 | YUV | **6.032** | **5.270** | 7.044 | 6.576 | 11.457 | — | — | — | 1.3% (hal_fast) |
| | | RGB | **6.340** | **5.601** | 7.558 | 7.057 | 12.006 | 12.986 | 13.206 | 21.389 | 0.9% (image) |
| imx8mp-frdm | A53 | YUV | **6.745** | **5.941** | 7.747 | 6.954 | 13.504 | — | — | — | 2.3% (tj_islow) |
| | | RGB | **7.073** | **6.359** | 7.934 | 7.305 | 13.878 | 14.607 | 14.890 | 23.266 | 2.3% (zune) |
| mbp-m2-max | Apple M2 Max | YUV | **1.100** | 1.004 | 1.543 | 1.470 | 2.043 | — | — | — | 4.2% (zune) |
| | | RGB | **1.176** | 1.068 | 1.601 | 1.518 | 2.119 | 2.345 | 2.833 | 3.025 | 6.6% (hal) |

**Re-confirmed 2026-08-15** on all six boards, `orin-nano` reachable directly
for the first time since v3.9 (no stand-in unit needed) — every board
lands within round-to-round noise of the table above (e.g. A78AE YUV/RGB
1.38×/1.37× published → 1.39×/1.37× fresh; M2 Max 1.40×/1.36× → 1.40×/1.36×
exact). No codec change since this table was captured; table is unchanged.

- **EdgeFirst's accurate default beats turbo's `islow` everywhere** (ratio =
  turbo `islow` ÷ EdgeFirst, YUV / RGB) — **1.15× / 1.12×** on the A53,
  **1.17× / 1.19×** on the A55, **1.34× / 1.30×** on the A76, **1.38× /
  1.37×** on the A78AE, **1.17× / 1.14×** on Rocket Lake, and **1.40× /
  1.36×** on the M2 Max — the single largest accurate-class cell in the
  eight-arm sweep is the M2 Max's YUV lead (1.40×), narrowly ahead of the
  A78AE's RGB lead (1.37×). It also beats turbo's **`ifast`** on every
  platform (1.03× on the A53 … 1.34× on the M2 Max, YUV) while producing
  `islow`-class pixels.
- **The opt-in `fast` mode extends the lead within the fast class** (ratio =
  turbo `ifast` ÷ EdgeFirst `fast`, YUV / RGB): **1.17× / 1.15×** on the A53,
  **1.25× / 1.26×** on the A55, **1.40× / 1.37×** on the A76, **1.46× /
  1.44×** on the A78AE, **1.46× / 1.42×** on the M2 Max. On x86 there is no
  fast kernel yet — the option is advisory and runs the accurate path (the
  `fast` and default rows measure the same code there); the M2 Max NEON fast
  kernel is fully active, unlike Rocket Lake's no-op.
- **Against the Rust ecosystem**, EdgeFirst is 1.6× faster than zune-jpeg
  on Rocket Lake, 1.7× on the A76/A78AE, 1.8× on the M2 Max, and 1.9–2.0× on
  the in-order A55/A53 — and the ARM rows are measured against zune's **NEON
  build**.
  This is now a measured claim, not a features-table inference: zune-jpeg's
  own docs describe disabling SIMD via *"disable the `x86` feature"*, with no
  equivalent sentence for `neon`, so a `neon`-vs-no-`neon` A/B was run
  directly (a standalone harness linking only `zune-jpeg` — not through the
  `image` crate's wrapper, whose own `zune-jpeg` dependency requests default
  features and would otherwise unify `neon` back in regardless of what a
  same-binary comparison built) on rpi5-hailo (A76), same
  `DecoderOptions::default()` call the `zune` arm itself makes (so the
  harness is not incidentally tripping zune's `set_use_unsafe(false)` path
  either), n=200, median-of-3: **YUV 4.871 ms → 4.211 ms (neon 1.16× faster,
  −13.6%)**, **RGB 5.232 ms → 4.345 ms (neon 1.20× faster, −16.9%)**. NEON is
  demonstrably engaged and buys a real, moderate speedup — not the ~2%
  "maybe it's a no-op" floor, not a 25–40% ceiling either — so the ARM
  comparison is against a genuine SIMD build, and the widening in-order gap
  against EdgeFirst is scheduling and tuning, not a scalar-vs-SIMD artifact.
  The image crate (zune-jpeg internally, plus a per-call allocation and RGB
  conversion) trails further.
- **stb_image and Wuffs are the floor, as expected**: stb runs 1.9–2.1×
  behind EdgeFirst's RGB arm across hosts, and Wuffs 2.1× (x86) to 3.4×
  (A55), its memory-safety cost growing with core simplicity and image
  size. Both decode correctly — Wuffs bit-exactly matches the accurate
  reference and stb sits within ±3 LSB (see the arm table) — so their rows
  are like-for-like within the accurate class. **Wuffs' RGB row specifically
  is measured on its slow path, not a broken benchmark**: the default probe
  order prefers 3-byte RGB (matching the other RGB arms) via Wuffs' own
  swizzler, but Wuffs is built around 4-byte pixel buffers — the 3-byte
  path is not its fast path. Forcing the native 4-byte destination
  (`EDGEFIRST_WUFFS_FORCE_4BPP=1`, added to `wuffs_bench` for this
  measurement) confirms it: **1.52×** faster on rpi5-hailo/A76 (7.310 ms →
  4.816 ms, n=200) and **1.59×** faster on imx8mp-frdm/A53 (23.201 ms →
  14.573 ms, n=200). The 3-byte row is kept as the headline number because
  it is the like-for-like comparison against every other RGB arm's output
  layout, but a caller free to take 4-byte RGBA/BGRA from Wuffs should
  expect roughly a third to a half off the numbers in this table.
- **The DRI (restart-marker) claim is now measured, not asserted.** COCO
  val2017 itself has zero DRI files (all 5000 checked with
  `corpus_stats.py`: 4990 baseline 4:4:4, 10 greyscale, none progressive),
  so `make-dri-corpus.sh` re-serialised it **losslessly** (`jpegtran
  -restart 1` — identical DCT coefficients, only restart markers added). This
  penalty (own-DRI-time ÷ own-non-DRI-time, a self-relative overhead — not a
  competitor ratio, so kept as a percentage) is what enabling restart markers
  costs each decoder on its own baseline: turbo `islow` pays +5.4% (x86),
  +10.4% (A76), +11.7% (A78AE), +15.6% (A55), +15.7% (A53) — approaching the
  ≤20% its own README documents for the disabled fast-Huffman path — while
  EdgeFirst pays ≤1.2% on every host (x86 is the worst case at 1.1–1.2%; the
  other four hosts are ≤1.0%). EdgeFirst's accurate-class lead therefore
  grows on restart-carrying camera streams (ratio = turbo `islow` ÷
  EdgeFirst, both on the DRI corpus, YUV): **1.22×** on x86, **1.46×** on the
  A76, **1.53×** on the A78AE, **1.35×** on the A55, **1.33×** on the A53.

### Control corpora

The same eight-arm sweep ran over five control corpora (see
`benchmarks/README.md` § Corpora for recipes and licensing; per-run
summaries, CIs, and provenance live under
`benchmarks/results/<board>/decode-ab-sweep/<corpus>/` from the capture):
`val2017-yuv420` (the same 5000 images transcoded to 4:2:0), `val2017-dri`
(lossless restart-marker isolate, discussed above), and the CLIC 2025
large-image set (62 files, 1.8–4.2 MP, p50 2.8 MP) encoded at 4:2:0 and
4:4:4 from identical pixels plus a 4:2:0 DRI variant.

**The headline gap is not corpus-driven.** The specific objection these
controls answer: zune-jpeg's deficit against turbo on x86 could be an
artifact of COCO being 4:4:4 and ~0.27 MP. Measured on the i9-11900K (YUV
arm, p50 ms):

| Corpus | Turbo `islow` | zune-jpeg | zune deficit |
|--------|---------------|-----------|--------------|
| val2017 (4:4:4, 0.27 MP) | 1.433 | 1.911 | 1.33× |
| val2017-yuv420 (same images, 4:2:0) | 0.748 | 1.137 | **1.52×** |
| CLIC 4:2:0 (2.8 MP) | 5.555 | 8.697 | **1.57×** |
| CLIC 4:4:4 (2.8 MP) | 8.824 | 11.709 | 1.33× |

zune never closes to within 10% of turbo on any control; moving to 4:2:0 —
the subsampling where turbo's SIMD upsampling engages — *widens* its
deficit. The COCO-measured gap generalises.

EdgeFirst's accurate-class lead across every corpus (turbo `islow` p50 ÷
EdgeFirst p50, YUV arm):

| Board | val2017 | val2017-yuv420 | val2017-dri | CLIC 4:2:0 | CLIC 4:4:4 | CLIC 4:2:0-dri |
|-------|---------|----------------|-------------|-----------|-----------|----------------|
| x86-desktop | 1.17× | 1.15× | 1.22× | 1.12× | 1.22× | 1.16× |
| rpi5-hailo (A76) | 1.34× | 1.27× | 1.46× | 1.20× | 1.31× | 1.30× |
| orin-nano (A78AE) | 1.38× | 1.31× | 1.53× | 1.28× | 1.51× | 1.39× |
| imx95-pro (A55) | 1.17× | 1.05× | 1.34× | 1.01× | 1.27× | 1.14× |
| imx8mp-frdm (A53) | 1.15× | 1.00× | 1.33× | 1.00× | 1.31× | 1.16× |
| mbp-m2-max | 1.41× | 1.37× | 1.49× | 1.32× | 1.40× | 1.41× |

(val2017-yuv420, CLIC 4:2:0, and CLIC 4:2:0-dri re-captured for this revision
alongside the new RGB arm below. The YUV shift from the previous capture
(e.g. x86 val2017-yuv420 1.12× → 1.15×) is attributed to measurement
variance, not to the `write_rgb_rows_420` change — confirmed by inspecting
the diff: the fused-RGB path added new code (`write_rgb_rows_420`,
`expand_row_2x`, the `is_native_420` guard) without touching
`write_nv12_rows`/`write_nv16_nv24_rows`, which is what the YUV arm decodes
through on every corpus. The shift is within the round-to-round spread this
document already measures and publishes — see the Max spread discussion
above.)

EdgeFirst leads or ties every cell. The two 1.00× cells — both on the
in-order A53, on the 4:2:0 corpora where turbo is strongest — are the
honest edge: the accurate class is a dead heat there (3.774 vs 3.786 ms on
the small set, 30.401 vs 30.517 ms on CLIC), and at large 4:2:0 turbo
`ifast` edges `hal_fast` by 0.8% (27.169 vs 27.378 ms, YUV) — the only
fast-class YUV cell EdgeFirst does not win across six hosts and six
corpora. DRI widens the lead everywhere, most on the cores cameras
actually ship.

**The fused 4:2:0→RGB path (new in this revision) closes the gap this
document previously had to leave unmeasured.** Previously an `rgb` request
on a 4:2:0 source silently resolved to native NV12 — the RGB comparison
did not exist on the subsampling that dominates real-world JPEG, precisely
where a libjpeg-turbo-literate reader would expect EdgeFirst's lead to
narrow or reverse (turbo's SIMD chroma upsampling is strongest there). It
is now measured, using a 2×2 nearest-neighbour (box) chroma upsample fused
into the write — not libjpeg's fancy/triangle filter, a deliberate
speed/accuracy tradeoff. **The box upsample is opt-in, not the default**: it
only engages behind `set_output_format(Some(Rgb))` (Rust) /
`ef_image_decoder_set_output_format(d, "RGB")` (C) /
`set_output_format(PixelFormat.Rgb)` (Python) — the same explicit gate every
fused decode output already goes through. A caller who never calls that API
gets the native `Nv12` decode (no chroma resampling of any kind) regardless
of subsampling, so "EdgeFirst's default RGB output" is not a phrase that
applies here — there is no default RGB output; RGB is always a caller
request, and this document's headline default-vs-default claims (the IDCT
accuracy class) are unaffected by it.

**RGB is honoured on exactly two source shapes, and errors on every other
one.** `set_output_format(Some(Rgb))` produces `Rgb` output for 4:4:4-
equivalent sources (straight per-row conversion, no chroma resampling) and
native 4:2:0 sources (the box upsample above). A caller requesting RGB on
any other subsampling — 4:2:2, 4:1:1, greyscale, or a non-standard
mismatched-Cb/Cr encoding — now gets `CodecError::UnsupportedFormat` rather
than a silently substituted NV12/NV16/Grey buffer. Earlier drafts of this
path resolved an unsupported request to the native format with no error, a
silent-substitution gap identified in `docs/BENCHMARKS_JPEG_REVIEW_v3.13.md`
item #3 and closed by construction: the caller either gets the RGB buffer it
asked for, or a typed error explaining why not, never a differently-shaped
buffer with no indication anything changed. Covered by an integration test
(`rgb_request_errors_on_unsupported_subsampling`) on both a 4:2:2 and a
greyscale fixture.

**Box upsample only, by design, with the door left open.** This release
ships box (nearest-neighbour) chroma upsampling exclusively — there is no
API path to opt into turbo-style fancy/triangle-filtered chroma on 4:2:0.
`ImageDecoder::set_chroma_upsample` and the `ChromaUpsample` enum exist now,
ahead of a second filter actually being implemented, specifically so that
adding one later is a new enum variant rather than a breaking signature
change to `set_output_format` or a changed default (`ChromaUpsample` is
`#[non_exhaustive]` for the same reason).

**The SSE4.1 fused-RGB block kernel's fallback is now explicitly
parity-tested.** The 4:4:4 direct-write RGB path's paired-block SSE4.1
kernel (`ycbcr_to_rgb_block16_sse41`) previously had only *dispatch-level*
test coverage — a test that calls the public entry point and compares
against a scalar reference, which only ever exercises whichever tier the
CI/dev host's own CPU happens to select. A host without SSE4.1 (or, for the
NEON side of the same code, without NEON) would have silently gotten zero
coverage of its actual code path. Two new tests
(`block16_sse41_matches_scalar` on x86_64, `block_neon_kernels_match_scalar`
on aarch64) call the SSE4.1 and NEON block kernels directly and compare
against the scalar model, independent of whichever tier this build's host
happens to have — closing the gap `docs/BENCHMARKS_JPEG_REVIEW_v3.13.md`
item #5 raised ("a fused kernel and its scalar equivalent silently
diverging is precisely what benchmarks will not catch").

**Phase-alignment parity, measured, not assumed.** A 2×2 nearest-neighbour
upsample has a phase choice — which source chroma sample each output pixel
inherits — and two implementations can both be correctly called "box" while
disagreeing by a half-pixel on every decode. A new harness
(`benchmarks/modules/rgb_parity`, item #1 of the same review) decodes each
image through both EdgeFirst's fused box-upsample RGB and libjpeg-turbo's
`TJFLAG_FASTUPSAMPLE` RGB (the matched box/nearest-neighbour comparator —
see below) and checks two things: pixel similarity, and whether a ±1px
shift of one decode against the other ever scores *lower* mean absolute
difference than the unshifted comparison (the direct signature of a phase
bug). Across all four native-4:2:0 corpora available locally (val2017-yuv420,
val2017-dri, CLIC 4:2:0, CLIC 4:2:0-dri; 298/298/62/62 images):

| Corpus | cosine (worst) | PSNR worst | max&#124;Δ&#124; | images where a ±1px shift beat zero-shift |
|--------|-----------------|------------|-------|---------------------------------------------|
| val2017-yuv420 | 0.9999239 | 51.24 dB | 3 | 0/298 |
| val2017-dri | 0.9999070 | 51.22 dB | 3 | 0/298 |
| CLIC 4:2:0 | 0.9998274 | 51.29 dB | 3 | 0/62 |
| CLIC 4:2:0-dri | 0.9998274 | 51.29 dB | 3 | 0/62 |

No image on any corpus scores better at a nonzero shift — the replication
phase matches turbo's exactly. The residual difference (max delta 3, ~51–53
dB PSNR) is IDCT/rounding-level, the same order of magnitude as the
scalar/SIMD kernel tolerances this document already publishes elsewhere,
not an upsample disagreement. This is also a materially tighter number than
the previously-published "44–50 dB vs a reference decode" figure, because
that number compared EdgeFirst's box output against a *fancy*-upsampled
reference (a different filter by design, so a wider gap is expected); this
measurement is box-vs-box, the actual acceptance test for the new path.

**Odd dimensions.** `write_rgb_rows_420`/`expand_row_2x` are unit-tested
directly (not only via real photos, which are overwhelmingly even-dimensioned)
at `1×1`, odd-width×even-height, even-width×odd-height, and odd×odd —
the shapes where a 4:2:0 source's `ceil(w/2)×ceil(h/2)` chroma plane has no
second source sample for the final replicated column/row.

EdgeFirst's accurate-class RGB lead
(turbo `islow` p50 ÷ EdgeFirst p50) on the two native-4:2:0 corpora:

| Board | val2017-yuv420 RGB | CLIC 4:2:0 RGB | CLIC 4:2:0-dri RGB |
|-------|---------------------|-----------------|---------------------|
| x86-desktop | 1.17× | 1.17× | 1.20× |
| rpi5-hailo (A76) | 1.36× | 1.34× | 1.42× |
| orin-nano (A78AE) | 1.46× | 1.45× | 1.56× |
| imx95-pro (A55) | 1.17× | 1.18× | 1.29× |
| imx8mp-frdm (A53) | 1.11× | 1.16× | 1.28× |
| mbp-m2-max | 1.38× | 1.36× | 1.42× |

**RGB quoting rule, stated as explicitly as the IDCT one above:** this table
and the fast-class table just below it compare EdgeFirst's box upsample
against turbo's *default fancy* upsample — a different filter class, not a
like-for-like comparison, kept here because it's the number a reader
switching from turbo's defaults will actually experience. The **matched
tables further down** (box vs `TJFLAG_FASTUPSAMPLE`, same filter class on
both sides) are the like-for-like comparison and the ones claims should
quote — and, as of this revision, both accuracy classes' matched comparisons
carry a real loss cell each (in-order A53 on non-DRI 4:2:0), which this
table's "wins everywhere" framing does not show. Read the matched tables
before quoting either one.

EdgeFirst wins the RGB arm on every host, including the A53 — the box
upsample's extra work (versus the YUV arm's straight NV12 passthrough) costs
less than turbo's fancy upsampling costs it, even where the YUV arm was a
dead heat. The fast-class RGB comparison (turbo `ifast` ÷ EdgeFirst `fast`)
tells the same story: 1.10× (x86) to 1.65× (A78AE, CLIC 4:2:0-dri), no loss
cell *against turbo's default configuration*. DRI widens the RGB lead too, the same shape as the YUV arm above. Like
the accurate-class comparison above, though, this is turbo's *default* fancy
upsampling against EdgeFirst's box — see the matched fast-class table below
for the like-for-like comparator, which does have a loss cell.

**But the comparisons above are still apples-to-oranges** — turbo `islow`
here uses its *default* fancy/triangle chroma upsampling, a materially more
expensive filter than EdgeFirst's box upsample. The matched-accuracy-class
comparison the box upsample should actually be measured against is turbo's
own `TJFLAG_FASTUPSAMPLE` path (box/nearest-neighbour, `do_fancy_upsampling
= FALSE`, still full accurate-class IDCT) — the same rigor this document
already applies to `islow` vs `islow` and `ifast` vs `ifast`. Re-run with
that flag (turbo `TJFLAG_FASTUPSAMPLE` p50 ÷ EdgeFirst p50):

| Board | val2017-yuv420 RGB | CLIC 4:2:0 RGB | CLIC 4:2:0-dri RGB |
|-------|---------------------|-----------------|---------------------|
| x86-desktop | 1.11× | 1.10× | 1.10× |
| rpi5-hailo (A76) | 1.21× | 1.16× | 1.23× |
| orin-nano (A78AE) | 1.31× | 1.27× | 1.36× |
| imx95-pro (A55) | 1.01× | **0.98×** | 1.09× |
| imx8mp-frdm (A53) | **0.97×** | **0.98×** | 1.08× |
| mbp-m2-max | 1.32× | 1.26× | 1.33× |

Matching accuracy class shrinks EdgeFirst's RGB lead substantially
everywhere, and on the two in-order cores (A53, A55) it goes to a **measured
loss** on two of the three corpora — turbo's own box upsample is ~2–3%
faster than EdgeFirst's on `val2017-yuv420` and CLIC 4:2:0 on both boards
(round spreads for the two arms don't overlap on either board/corpus pair,
so this isn't noise). EdgeFirst pulls back ahead on CLIC 4:2:0-dri on both
in-order boards (1.08–1.09×) — consistent with turbo's known
restart-marker handling cost. Every out-of-order core (A76, A78AE, Rocket
Lake, M2 Max) keeps a real lead against the matched fast-upsample path too,
1.10×–1.36×, the same in-order/out-of-order split this document's turbo-
version-confound analysis (§ Build & run provenance) already established
for the accurate-class IDCT comparison. **Net honest claim:** EdgeFirst's
RGB output beats turbo's *default* configuration everywhere, and beats
turbo's matched-accuracy-class fast-upsample configuration on every
out-of-order core and on the DRI corpus everywhere — but on in-order cores'
non-DRI 4:2:0 corpora, EdgeFirst's box upsample and turbo's box upsample are
at parity, with turbo narrowly ahead in two of six cells.

**The same question for the fast class, now complete.** The v3.13 review's
item #6 asked whether the fast-class comparison loses a cell too, once
matched against `ifast` + `TJFLAG_FASTUPSAMPLE` (both box upsample, both AAN
IDCT) instead of `ifast` + the default fancy filter. v3.14 answered this with
a 3-board, 2-corpus targeted check that found one loss cell and left the
remaining boards and the DRI corpus unmeasured. This revision completes it:
**all six boards, all three native-4:2:0 corpora** (`turbo ifast +
TJFLAG_FASTUPSAMPLE` p50 ÷ EdgeFirst `fast` p50):

| Board | val2017-yuv420 RGB | CLIC 4:2:0 RGB | CLIC 4:2:0-dri RGB |
|-------|---------------------|-----------------|---------------------|
| imx8mp-frdm (A53) | 1.00× | **0.96×** | 1.09× |
| imx95-pro (A55) | 1.07× | 1.02× | 1.13× |
| rpi5-hailo (A76) | 1.29× | 1.20× | 1.28× |
| orin-nano (A78AE) | 1.36× | 1.32× | 1.42× |
| x86-desktop (Rocket Lake) | 1.05× | 1.02× | 1.06× |
| mbp-m2-max (M2 Max) | 1.37× | 1.32× | 1.35× |

The pattern the accurate class already showed holds exactly: the single loss
cell is `imx8mp-frdm`/CLIC 4:2:0 (**0.96×**, still the largest matched-comparator
loss either accuracy class has shown), and it **recovers on the DRI corpus on
the same board** (1.09×) — precisely the outcome v3.14 predicted ("converts
'one loss cell' into 'one loss cell, recovered on DRI'") once the DRI corpus
was actually measured, not assumed. Every out-of-order core (A76, A78AE,
Rocket Lake, M2 Max) keeps a real lead in every one of the 18 cells, and even
`imx8mp-frdm`/`imx95-pro` keep narrow but real leads everywhere except that
one cell. **Fast-class net claim:** EdgeFirst's `fast` mode beats turbo's
matched-accuracy-class fast-upsample configuration in 17 of 18 board×corpus
cells; the sole exception is the in-order A53 on CLIC 4:2:0 without restart
markers, and the same board recovers a lead once restart markers are present
— the identical in-order-core story the accurate class already tells.

**Methodology note:** this completion pass is a single round per cell
(`turbojpeg_bench --dct fast --upsample fast`, same binaries and corpora the
rest of this sweep uses), not the median-of-3-rounds protocol the rest of
this document reports — sized to close the coverage gap quickly rather than
repeat the full protocol on a comparator that has now been shown, cell by
cell, to follow the accurate class's already-validated pattern. The
non-DRI/non-large-image cells (`val2017-yuv420`) use n=200; the CLIC cells
use n=62 (the corpus's full size). Re-running this completion under the full
multi-round protocol is a reasonable follow-up but is not expected to change
which cells win or lose, given how closely it already tracks the
accurate-class result.

**No code change is planned for the one loss cell.** It is the same
in-order-core effect already documented and accepted for the accurate
class — a small, architecture-explained gap on one board on non-DRI 4:2:0
sources, not a regression or a bug — and closing it would mean either a
different box-upsample implementation for in-order ARM specifically or
accepting a slower default everywhere else, neither of which is in scope
here. It is published as measured, not smoothed over.

### AWS cloud baselines

**Re-confirmed 2026-08-15** with a fresh, independently-launched 30-job
matrix (same five queues, all six corpora, same `edgefirst-hal-jpeg-bench:latest`
image — no codec changes since the numbers below were captured, only
benchmark tooling) — every spot-checked cell lands within measurement noise
of the published table (val2017 RGB lead: c7a 1.13×→1.12×, c7g 1.49×→1.49×,
m6g 1.38×→1.38×, m7i 1.18×→1.17×, m8g 1.51×→1.51×). Table below is
unchanged from the prior capture; see the Changelog for this revision's job
IDs/log-fetch method if a reader wants the raw re-confirmation logs.

The same decode-only matrix ran on AWS Batch (2026-08-14, re-captured against
the fused native-4:2:0→RGB decoder in this revision) across the five
reproducible instance classes reviewers publish against and **all six
corpora** — one job per corpus per queue (30 jobs total), each on an
exclusively-owned on-demand instance (the job requests the full 8 vCPUs),
ECS AL2023 AMIs, the multi-arch `edgefirst-hal-jpeg-bench` container built
from this tree, three interleaved rounds inside one session per instance,
arms pinned to core 0, n=200. The container matrix carries six arms
(EdgeFirst accurate, turbo `islow`, zune, image, stb, Wuffs — no fast-class
arms). COCO val2017, YUV/RGB p50 ms, median of rounds; **bold** = fastest:

| Queue | CPU | Arm | EdgeFirst | Turbo `islow` | zune-jpeg | image | stb | Wuffs |
|-------|-----|-----|-----------|---------------|-----------|-------|-----|-------|
| aws-m8g | Graviton4 (Neoverse-V2) | YUV | **1.367** | 2.127 | 2.535 | — | — | — |
| | | RGB | **1.454** | 2.202 | 2.657 | 3.390 | 3.798 | 3.801 |
| aws-c7g | Graviton3 (Neoverse-V1) | YUV | **1.656** | 2.531 | 2.952 | — | — | — |
| | | RGB | **1.767** | 2.637 | 3.100 | 3.825 | 4.350 | 4.751 |
| aws-m6g | Graviton2 (Neoverse-N1) | YUV | **2.321** | 3.281 | 3.972 | — | — | — |
| | | RGB | **2.513** | 3.464 | 4.218 | 4.850 | 6.033 | 6.937 |
| aws-m7i | Sapphire Rapids | YUV | **1.598** | 1.908 | 2.433 | — | — | — |
| | | RGB | **1.700** | 1.997 | 2.427 | 2.622 | 3.178 | 3.027 |
| aws-c7a | Genoa (Zen 4) | YUV | **1.440** | 1.656 | 2.133 | — | — | — |
| | | RGB | **1.539** | 1.742 | 2.084 | 2.311 | 3.193 | 2.770 |

The Wuffs column above is measured on its 3-byte-swizzle path, same as the
board tables — see § JPEG Decode's "floor" bullet for the 1.52–1.59× penalty
this costs it versus its native 4-byte output; the container matrix does
not carry an `EDGEFIRST_WUFFS_FORCE_4BPP` cell, so read the Wuffs numbers
here with that caveat rather than at face value.

EdgeFirst's accurate-class lead (turbo `islow` p50 ÷ EdgeFirst p50) across
all six corpora — YUV and, new in this revision, the fused-RGB arm on the
native-4:2:0 corpora:

| Queue | val2017 | val2017-yuv420 | val2017-dri | CLIC 4:2:0 | CLIC 4:4:4 | CLIC 4:2:0-dri |
|-------|---------|----------------|-------------|-----------|-----------|----------------|
| aws-m8g (Graviton4) | 1.56× | 1.45× | 1.62× | 1.39× | 1.59× | 1.48× |
| aws-c7g (Graviton3) | 1.53× | 1.45× | 1.63× | 1.41× | 1.62× | 1.51× |
| aws-m6g (Graviton2) | 1.41× | 1.34× | 1.53× | 1.31× | 1.43× | 1.41× |
| aws-m7i (Sapphire Rapids) | 1.19× | 1.16× | 1.26× | 1.10× | 1.22× | 1.16× |
| aws-c7a (Genoa) | 1.15× | 1.11× | 1.25× | 1.08× | 1.17× | 1.14× |

| Queue | val2017 RGB | val2017-yuv420 RGB | val2017-dri RGB | CLIC 4:2:0 RGB | CLIC 4:4:4 RGB | CLIC 4:2:0-dri RGB |
|-------|-------------|---------------------|-------------------|-----------------|-----------------|----------------------|
| aws-m8g (Graviton4) | 1.51× | 1.51× | 1.61× | 1.48× | 1.60× | 1.55× |
| aws-c7g (Graviton3) | 1.49× | 1.52× | 1.60× | 1.50× | 1.61× | 1.56× |
| aws-m6g (Graviton2) | 1.38× | 1.42× | 1.50× | 1.41× | 1.39× | 1.49× |
| aws-m7i (Sapphire Rapids) | 1.18× | 1.16× | 1.22× | 1.16× | 1.17× | 1.20× |
| aws-c7a (Genoa) | 1.13× | 1.15× | 1.21× | 1.14× | 1.10× | 1.20× |

EdgeFirst is fastest in every cloud cell, YUV and RGB, every corpus, **when
turbo runs its default fancy chroma upsampling.** The RGB leads track the
YUV leads closely on every queue — the same "box upsample costs less than
turbo's fancy upsample" shape measured on the physical boards holds in the
cloud too, with no queue-specific surprise.

As on the physical boards (see § JPEG Decode's matched-accuracy-class
table), that RGB comparison is still fancy-vs-box. Re-run against turbo's
own `TJFLAG_FASTUPSAMPLE` box path on the three native-4:2:0 corpora (turbo
`TJFLAG_FASTUPSAMPLE` p50 ÷ EdgeFirst p50):

| Queue | val2017-yuv420 RGB | CLIC 4:2:0 RGB | CLIC 4:2:0-dri RGB |
|-------|---------------------|-----------------|---------------------|
| aws-m8g (Graviton4) | 1.42× | 1.37× | 1.45× |
| aws-c7g (Graviton3) | 1.42× | 1.38× | 1.45× |
| aws-m6g (Graviton2) | 1.30× | 1.25× | 1.33× |
| aws-m7i (Sapphire Rapids) | 1.11× | 1.07× | 1.10× |
| aws-c7a (Genoa) | 1.08× | 1.06× | 1.12× |

Every AWS queue is built on out-of-order cores (Neoverse-V2/V1/N1, Sapphire
Rapids, Zen 4), and every cell here still shows a real EdgeFirst lead — the
in-order-core near-parity/loss cells found on imx8mp-frdm (A53) and
imx95-pro (A55) don't appear anywhere in the cloud matrix, consistent with
this being an in-order-core effect rather than a turbo-version or
container-specific one. The lead does shrink materially versus the
fancy-upsample numbers above (e.g. m8g CLIC 4:2:0: 1.48× fancy → 1.37×
matched box), the same direction and rough magnitude as the physical-board
shrinkage.

- **EdgeFirst's largest leads anywhere are on the Graviton parts** — the
  Arm baselines other published codec numbers use: **1.31×–1.63×** across
  every corpus (YUV), **1.38×–1.61×** (RGB). On the modern x86 servers the
  lead is **1.08×–1.26×** (YUV), **1.10×–1.22×** (RGB).
- **The zune verdict replicates on the exact instances others benchmark
  on**: zune trails turbo by 1.17×–1.29× on COCO and the gap *widens* to
  1.32×–1.56× on the 4:2:0 corpora, on every queue — same shape as the
  workstation and SBC results.
- **The m7i cross-corpus anomaly from the prior capture does not
  reproduce.** The previous revision's val2017/val2017-dri pair landed on
  different-turbo-bin m7i instances and produced a nonphysical negative DRI
  delta; this revision's fresh 6-corpus capture (all on newly-launched
  instances) shows a **physically sensible, positive DRI penalty on every
  queue including m7i** — turbo pays +5.5% to +9.7%, EdgeFirst +0.4% to
  +4.0%, m7i included (+5.5% / +0.4%). That was an instance-bin artifact of
  one specific prior launch, not a property of the m7i queue — consistent
  with the second-instance finding below that m7i absolute latency, not its
  competitive ratio, is what varies instance-to-instance.
- **Instance-bin variance is now bounded, not inferred.** A second
  independently-launched on-demand instance per queue re-ran the val2017
  headline corpus (same job definition, same container image, same
  protocol). Four of five queues landed within **≤0.6%** of the first
  instance on every arm (m8g, c7g, m6g, c7a — both absolute p50s and the
  EdgeFirst÷turbo ratio). **m7i is the outlier**: its second instance ran
  **6–7% faster** on every arm (hal 1.760 ms → 1.638 ms, turbo `islow`
  2.070 ms → 1.941 ms, from the prior single-corpus capture) — confirming a
  real per-instance effect (turbo bin / CPU stepping / noisy neighbour), not
  a one-off. The reassuring part: **the ratio barely moves even when the
  absolute time does** — turbo ÷ EdgeFirst on m7i YUV is 1.176× on instance
  1 and 1.185× on instance 2, a 0.8-point spread against a 6.9% swing in the
  underlying numbers, because whatever changed the instance's speed changed
  both arms together (same session, same silicon). That is what licenses
  quoting the cloud ratios directly rather than only the board captures:
  absolute latency varies instance-to-instance on at least one queue, but
  the competitive ratio this document actually claims does not.
- **Container provenance, and the turbo-version confound doesn't reproduce
  on Graviton either.** The container's packaged `libturbojpeg0` is
  **2.1.5-2** (Debian bookworm, the runtime base image — not the AL2023 EC2
  host AMI, a distinct layer), written to `<board>_provenance.txt` per job
  alongside the build toolchain and base image tag. Graviton4 (m8g) is
  itself out-of-order (Neoverse-V2) and already carries one of the largest
  leads in this document on that 2.1.5 package; per the board-level finding
  above, a version confound would predict a source-built 3.1.2 narrows it.
  It doesn't: packaged turbo YUV p50 2.119 ms vs source-built 3.1.2 (baked
  into the same image, selected via `EDGEFIRST_TURBOJPEG_LIB`) 2.103 ms —
  0.8% faster, moving the EdgeFirst÷turbo ratio from 1.55× to 1.53×, well
  inside this queue's own round-to-round noise. Consistent with the board
  result: a third distinct out-of-order microarchitecture, same non-effect.

### Hardware decoders

The arms above are deliberately CPU-only. SoC hardware decode paths are
measured separately — same corpora, same harness, published as their own
table rather than mixed into the CPU comparison, because the resource being
spent differs:

- **i.MX 95 (V4L2 mxc-jpeg)** performs no colour-space conversion. Verified
  on-target via `VIDIOC_ENUM_FMT`: the decode node's RGB capture formats
  exist only for RGB-*encoded* JPEGs (the mirror of the encoder node's RGB
  inputs); standard YCbCr streams decode to their native sampling —
  4:2:0→NV12, 4:2:2→YUYV, 4:4:4→YUV3, greyscale→GREY. The table therefore
  carries **two rows**: `hal_v4l2_* --decode-only` (JPEG → NV* in DMA — the
  stopping point for consumers that take NV12 directly, e.g. GL-sampled
  model preprocessing) and `--full-res-convert` (adds the full-resolution
  NV*→RGB second pass, via GPU (`hal_v4l2_gl`) or CPU (`hal_v4l2_cpu`) — the
  full cost for RGB consumers), with the per-frame decode/convert split
  reported so both audiences can read their number from one run. Both passes
  follow the pool-reuse discipline: `ImageProcessor::create_image()`
  allocates the decode source and the RGB destination once, sized to the
  dataset's largest frame, before the timed loop (warmup then absorbs
  first-touch faults, EGL import, and V4L2 queue setup); per-frame work only
  reconfigures logical dimensions. Buffer creation is never inside the timed
  region, and the harness verifies the pools actually held — a
  `BufferIdentity` change during the hot loop counts as `identity_churn` and
  warns loudly (0 on the captured runs).
- **Jetson Orin (nvJPEG)** is **not** a dedicated JPEG engine on this SoC:
  only the GPU_HYBRID backend exists (Huffman on CPU, IDCT/postprocess on
  the **shared CUDA cores** — the NVJPG ASIC is unreachable through CUDA
  nvJPEG). Decoding therefore competes with anything else on the GPU, most
  importantly AI inference; that contention is real, is the reason the
  backend is opt-in (`EDGEFIRST_ENABLE_NVJPEG`), and is **out of scope for
  these benchmarks** — concurrent decode-plus-inference impact will be
  measured separately. Its fixed output is interleaved RGB (no NV12 in
  CUDA 12.3.3), so it has no NV-native row.

Captured 2026-08-13 with the same protocol as the CPU sweep (median of 3
interleaved rounds, n=200 / all 62 CLIC files, pinned harness core; raw
logs under `benchmarks/results/<board>/hw-decode/<corpus>/`). The EdgeFirst
CPU column repeats the same board's CPU decode (YUV arm) for reference.

**i.MX 95 V4L2 (mxc-jpeg), p50 ms.** decode-only stops at native NV*-in-DMA
with near-zero CPU; the full-res rows add the NV*→RGB second pass
(decode + convert split in parentheses):

| Corpus | decode-only | + RGB, CPU convert | + RGB, GL convert | EdgeFirst CPU |
|--------|-------------|--------------------|-------------------|---------------|
| val2017 | 4.54 | 6.77 (4.47 + 2.35) | 9.11 (5.87 + 2.97) | 6.03 |
| val2017-yuv420 | 2.53 | 4.44 (2.38 + 2.05) | 7.00 (3.78 + 2.98) | 3.37 |
| val2017-dri | 4.39 | 6.65 (4.33 + 2.34) | 8.98 (5.77 + 2.99) | 6.05 |
| CLIC 4:2:0 | 21.12 | 44.0 (21.6 + 23.2) | 47.6 (28.6 + 18.7) | 27.68 |
| CLIC 4:4:4 | 42.15 | 62.7 (42.3 + 19.2) | 71.6 (51.2 + 18.0) | 40.70 |
| CLIC 4:2:0-dri | 21.24 | 44.6 (21.8 + 23.5) | 47.5 (28.9 + 18.7) | 27.95 |

What the splits show: the hardware block is **~25% faster than CPU decode
on 4:2:0 and COCO** while freeing the core, and — unlike every CPU decoder
— is **indifferent to restart markers** (val2017-dri matches val2017 within
noise); at large 4:4:4 the tuned CPU decoder edges it. The two converters
cross over exactly where predicted: at ~0.27 MP the CPU convert wins (GL's
per-frame import/sync overhead dominates small frames) while at 2.8 MP the
GL convert leg is cheaper (18.7 vs 23.2 ms) — though GL work visibly
contends with the V4L2 decode leg (28.6 vs 21.6 ms decode under GL), so at
these sizes the CPU-convert total still wins. One cost the full-res GL leg
carries by design: reconfiguring the pooled RGB destination to each frame's
dimensions requires a fresh EGLImage import per *distinct* geometry
(imports are cached per size; reusing a stale-geometry image would sample
at the wrong pitch), so varying-size corpora pay real import cost inside
the convert leg that the fixed-size letterbox path does not — a genuine
cost of GL output at native sizes, not harness overhead. NV12-native consumers should
read the decode-only column; RGB consumers the full-cost columns.

**Jetson Orin nvJPEG (GPU_HYBRID, RGB out), p50 ms** — captured on the
orin-nano stand-in unit, per-frame engagement verified via
`codec.decode_jpeg.nvjpeg_*` tracing spans:

| Corpus | nvJPEG | EdgeFirst CPU |
|--------|--------|---------------|
| val2017 | 4.72 | 3.72 |
| val2017-yuv420 | 2.47 | 2.03 |
| val2017-dri | 4.40 | 3.75 |
| CLIC 4:2:0 | 16.46 | 15.73 |
| CLIC 4:4:4 | 22.95 | 22.78 |
| CLIC 4:2:0-dri | 16.69 | 15.69 |

nvJPEG's GPU_HYBRID never beats the tuned CPU decoder outright at any size
here, and its throughput tracks bitstream entropy — the Huffman leg stays
on the CPU, so the large high-entropy CLIC files bottleneck exactly where a
CPU decoder does. Its value on this SoC is GPU-resident RGB output and
partial CPU offload (it is, however, restart-marker-indifferent like the
i.MX block), not latency — which is why it stays opt-in and why the
decode-plus-inference contention measurement is scoped separately.

### SIMD tier value (x86-desktop)

Same host and workload, `EDGEFIRST_CODEC_FORCE_INTEL=…`, n=800 best-of-3.

| Tier | YUV | vs scalar | RGB | vs scalar |
|------|-----|-----------|-----|-----------|
| `scalar` | 2.297 ms | 1.00× | 2.971 ms | 1.00× |
| `sse2` | **1.272 ms** | **1.81×** | 1.968 ms | 1.51× |
| `sse41` | 1.272 ms | 1.81× | **1.339 ms** | **2.22×** |
| `avx2` / auto | 1.270 ms | 1.81× | 1.330 ms | 2.23× |

The two arms earn their tiers in different places. The `islow` IDCT needs only
SSE2, and it is the whole YUV win — SSE4.1 and AVX2 add nothing there. RGB adds
the colour kernel, which needs `pshufb`, so SSE4.1 is worth a further 32% on
that arm. AVX2 is within noise of SSE4.1 on both: at 8×8, wider registers buy
little beyond the VEX encoding.

Per-block IDCT cost (in-tree microbenchmark `idct_kernel_cost`): **21.5 ns**
on Rocket Lake, **81.1 ns** on the A76, **212.6 ns** on the A55, **220.8 ns** on
the A53.

### Build & run provenance

Every sweep writes `results/<board>/decode-ab-*/provenance.txt` recording
what a reader needs to reproduce (or falsify) that host's numbers: rustc and
cargo-zigbuild versions, build profile and run parameters, the zune-jpeg /
image crate versions from `Cargo.lock` (with zune's `x86`+`neon` SIMD
features pinned explicitly in the harness manifest), the host kernel and CPU
model, the pinned core's cpufreq governor and current/max clocks, and the
loader-resolved libturbojpeg path with its owning package. The C arm
additionally resolves the library it actually loaded via `dladdr` and embeds
that path in its console output and CSV notes. The turbo provenance matters
doubly on ARM: libjpeg-turbo 3.2 removed its GNU-assembler NEON
implementation, so ARM builds need GCC 12+ or Clang for full performance —
the recorded library version is what makes the ARM baselines checkable.
Harness compilers are mixed by construction and recorded as such: the
turbojpeg harness is compiled remotely with the host gcc on x86 targets
(its timed region runs inside the dlopened system libturbojpeg either
way), while the stb/wuffs arms — whose decoders compile into the binary —
are cross-built with zig cc (clang) for both architectures; the provenance
records both compilers.

Per-board libjpeg-turbo package and compiler, from each host's
`provenance.txt` plus its package manager (`dpkg -l` / `rpm -qa`):

| Board | Core | libjpeg-turbo | Package source | Compiler |
|-------|------|---------------|-----------------|----------|
| imx8mp-frdm | A53 | 3.0.1-r0 | Yocto/OE recipe (`libturbojpeg0`) | GCC 14.3.0 |
| imx95-pro | A55 | 1:3.1.2-r0 | Yocto/OE recipe (`libturbojpeg0`) | GCC 15.2.0 |
| rpi5-hailo | A76 | 1:2.1.5-4 | Raspberry Pi OS / Debian apt (`libturbojpeg0`) | GCC 14.2.0 |
| orin-nano (stand-in unit) | A78AE | 2.1.2-0ubuntu1 | Ubuntu apt (`libturbojpeg`) | GCC 11.4.0 |
| x86-desktop | Rocket Lake | 1:2.1.5-4ubuntu4 | Ubuntu apt (`libturbojpeg0`) | GCC 15.2.0 |
| mbp-m2-max | M2 Max | 3.2.0 (bottled) | Homebrew (`jpeg-turbo`) | Apple clang 21.0.0 (macOS 27.0) |

Six of six hosts now have full provenance. None of the five Linux/Yocto
hosts run libjpeg-turbo 3.2+ — the newest are 3.0.1/3.1.2 (imx8mp/imx95-pro,
both pre-dating the GNU-assembler NEON removal), the rest are the older
2.1.x series. The 3.2 NEON-assembler-removal risk named above is a real
thing to check on *future* Linux re-captures (especially if a board image
updates its `libturbojpeg0` package), but it is not in play for any Linux
number in this document today — every Linux/aarch64 host here has its
classic GNU-assembler NEON kernels intact. mbp-m2-max is a separate case:
its Homebrew bottle is turbo 3.2.0, but the GNU-assembler removal is a
Linux/Android toolchain concern (inline `.S` files invoked from GCC/Clang on
those platforms) — Apple's toolchain has always built libjpeg-turbo's
Arm SIMD kernels through the C-intrinsics path, not the GAS one, so the 3.2
change doesn't apply to it the same way. Not independently verified from the
bottle's build logs; flagged here rather than asserted as fact.

**The turbo-version correlation above is not causal — it was settled by
building the alternative, not by inspecting the table harder.** Pairing the
provenance table against the accurate-class leads shows a clean split on the
Linux/Yocto hosts: A53/A55 (turbo 3.x) lead ~1.15–1.17×, A76/A78AE/x86-desktop
(turbo 2.1.x) lead ~1.17–1.38×, tempting a "packaged turbo version explains
the gap" reading. To settle it rather than argue it, libjpeg-turbo 3.1.2 was
built from source (`cmake`, `-DENABLE_STATIC=OFF -DWITH_JPEG8=1`, NEON/SSE
SIMD confirmed enabled at configure time) on every host below and A/B'd
against the packaged library on the *same host* via
`EDGEFIRST_TURBOJPEG_LIB` (new in `turbojpeg_bench`, dlopens an exact path
instead of the built-in search) — same silicon, same kernel, same everything
except the turbo binary, 3 rounds, n=200, COCO val2017:

| Board | Core | Packaged turbo (YUV / RGB) | Source-built 3.1.2 (YUV / RGB) | Delta |
|-------|------|------------------------------|----------------------------------|-------|
| imx8mp-frdm | A53 | 7.657 / 7.944 ms | 7.448 / 7.763 ms | **−2.7% / −2.3%** (only real host: 3.0.1→3.1.2 is a genuine, if small, upgrade) |
| rpi5-hailo | A76 | 3.162 / 3.377 ms | 3.165 / 3.370 ms | +0.1% / −0.2% (noise) |
| orin-nano (stand-in unit) | A78AE | 5.143 / 5.524 ms | 5.153 / 5.501 ms | +0.2% / −0.4% (noise) |
| x86-desktop | Rocket Lake | 1.433 / 1.507 ms | 1.451 / 1.523 ms | +1.3% / +1.1% (noise, source-built marginally *slower*) |

**The confound doesn't reproduce.** On the three boards carrying the biggest
leads (A76, A78AE, x86-desktop — all on turbo 2.1.x), upgrading to a
source-built 3.1.2 moves the decode time by less than the boards' own
round-to-round spread (1–5% elsewhere in this document) — on two of three it
trends *slower*, not faster. Only imx8mp-frdm (A53, already close to current
at 3.0.1) shows a real if modest 2.3–2.7% gain, nowhere near enough to
explain a 1.15×-vs-1.36× split. If turbo version were the driver, the A76/
A78AE/x86 rows above should have narrowed toward the A53/A55 range; none did.

The actual split is **two mechanisms converging on one lead-size pattern**,
not one axis with an exception:

1. **In-order ARM (A53, A55) has less headroom for EdgeFirst to lead by.**
   turbo's `islow` kernel is presumably closer to saturating the narrower
   in-order pipeline already, leaving less instruction-level parallelism for
   either implementation to exploit — the same tier boundary
   `edgefirst-codec`'s own entropy decode already branches on
   (`entropy_pair_decode`: "OoO cores win, in-order cores lose" on the
   paired-coefficient probe). This mechanism is ARM-specific; x86 has no
   in-order counterpart in this sweep.
2. **x86's turbo build is unusually well-tuned.** libjpeg-turbo ships
   heavily-optimised AVX2/SSE4.1 kernels for x86 that close the gap from the
   comparator's side rather than EdgeFirst's — a maturity-of-competing-SIMD
   effect, distinct from mechanism 1, that happens to land Rocket Lake's lead
   (~1.15–1.17×) in the same numeric range as the in-order ARM boards despite
   Rocket Lake itself being out-of-order.

Sorted by lead size, the two in-order ARM cores and Rocket Lake cluster at
~1.08–1.20×, and the remaining out-of-order ARM cores (A76, A78AE, M2 Max)
at ~1.30–1.63× — one cluster, two causes, not a clean single-axis split with
an exception clause. **For the RGB loss cells specifically** (§ matched
fast-class and accurate-class tables above), only mechanism 1 applies: both
losses are on in-order ARM (A53), with no x86 counterexample — x86 never
loses a matched-comparator cell in this document, consistent with mechanism
2 not being the kind of effect that produces a loss, only a smaller lead.
This is offered as the better-supported explanation, not proven
exhaustively — the build/measure protocol above is fully reproducible if a
reader wants to check a fifth core class.

### Reproduce

```bash
# Full eight-arm decoder sweep, aarch64 boards + x86_64 hosts over SSH
# (release profile, interleaved rounds, median-of-3 reported with per-round
# p50s and spread; EdgeFirst accurate/fast, turbo islow/ifast, zune-jpeg,
# image crate, stb_image, Wuffs; provenance.txt written per host; results
# land under results/<host>/decode-ab-sweep/<corpus>/)
# orin-nano is directly reachable again as of this revision (was the
# stand-in fallback in v3.9-v3.14; EDGEFIRST_BENCH_ORIN_FALLBACK still
# exists for the next time it isn't).
./benchmarks/scripts/decode-ab-sweep.sh imx8mp-frdm imx95-pro rpi5-hailo orin-nano x86-desktop

# Same sweep against a control corpus (staged by scripts/sync-corpus.sh)
EDGEFIRST_BENCH_COCO_REMOTE=/data/corpora/val2017-yuv420 \
  ./benchmarks/scripts/decode-ab-sweep.sh rpi5-hailo

# Hardware-decode rows (i.MX 95 V4L2 / Jetson nvJPEG; see the hardware table)
# hal_v4l2_gl --decode-only | hal_v4l2_cpu --full-res-convert |
# hal_v4l2_gl --full-res-convert | hal_nvjpeg --decode-only --decode-fmt native

# Three-arm publish subset (EdgeFirst accurate vs turbo islow/ifast only)
CARGO_PROFILE=release \
  ./benchmarks/scripts/decode-ab-publish.sh imx8mp-frdm imx95-pro rpi5-hailo orin-nano

# Fast-vs-accurate DCT pixel similarity (cosine/PSNR/max delta) over a corpus
cargo run --release -p dct_compare -- --dir /path/to/coco/val2017

# Smoke / investigation (profiling profile, sequential, islow only)
./benchmarks/scripts/decode-ab-matrix.sh imx95-pro rpi5-hailo

# Decoder A/B, x86 / AWS Batch
docker build -f benchmarks/docker/Dockerfile -t edgefirst-hal-jpeg-bench .
docker run --rm -v /path/to/coco:/data/coco:ro -v "$PWD/results:/results" \
  -e BOARD=x86-desktop -e FORMATS=yuv,rgb edgefirst-hal-jpeg-bench

# Single arm on the host (DCT=fast for the ifast columns)
make -C benchmarks/modules/turbojpeg
./benchmarks/modules/turbojpeg/build/turbojpeg_bench \
  --limit 800 --warmup 40 --decode-only --format yuv --dct accurate

# IDCT kernel microbenchmark
cargo test -p edgefirst-codec --release -- --ignored --nocapture idct_kernel_cost

# Turbo-version-confound control: source-build libjpeg-turbo on a board and
# A/B it against the packaged one on the same host (see § Build & run
# provenance above). cmake + a C compiler only — every board in this sweep
# already has both.
ssh <board> 'cmake -S turbo-src -B turbo-build -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_STATIC=OFF -DWITH_JPEG8=1 && cmake --build turbo-build --parallel'
ssh <board> 'EDGEFIRST_TURBOJPEG_LIB=$HOME/turbo-src-3.1.2/lib/libturbojpeg.so \
  ./turbojpeg_bench --limit 200 --warmup 20 --decode-only --format yuv --dct accurate'

# mbp-m2-max: no SSH target (this machine IS the board) — same methodology,
# eight arms, interleaved rounds, run directly against a local corpus copy.
# Builds hal_cpu/rust_jpeg/turbojpeg_bench/stb_bench/wuffs_bench itself
# (SKIP_BUILD=1 to reuse existing binaries). Unpinned — macOS has no
# taskset-equivalent; see BENCHMARKS.md's discussion of this board's spread.
./benchmarks/scripts/decode-ab-sweep-macos-local.sh /path/to/coco/val2017

# Wuffs 3-byte-swizzle-vs-4-byte-native A/B (see the JPEG Decode "floor" bullet)
EDGEFIRST_WUFFS_FORCE_4BPP=1 EDGEFIRST_BENCH_COCO=/path/to/coco/val2017 \
  ./benchmarks/modules/wuffs/build/wuffs_bench --limit 200 --warmup 20 --format rgb

# Fused native-4:2:0→RGB accuracy check (dumps a PPM for comparison against
# a reference decoder, e.g. PIL) — see the ARCHITECTURE.md § Fused Decode Output
cargo run --release -p edgefirst-codec --example dump_rgb420 -- in.jpg out.ppm
```

## Benchmark Results

> **The result tables below are generated. Do not hand-edit them.** They are
> rendered from the per-board JSON in `benchmarks/<platform>/` by
> `.github/scripts/generate_benchmark_tables.py`. A number typed in by hand will
> be silently overwritten on the next regeneration, and in the meantime it is a
> claim with no measurement behind it. To change a number, re-collect and re-run
> the generator. Surrounding prose is hand-written and safe to edit.

**Data collected:** December 30, 2026 for the Buffer Infrastructure (except Memcpy Throughput), Image Preprocessing, Format Conversion, Decoder Post-Processing and Mask Rendering tables, the kernel tier tables and the decode pipeline results. Other sections carry their own capture dates.

### Buffer Infrastructure

#### Allocation Latency

Measures `Tensor::new()` latency for each buffer type and resolution.

| Platform | Buffer | 720p (3.5 MB) | 1080p (7.9 MB) | 4K (31.6 MB) |
|----------|--------|---------------|-----------------|---------------|
| imx8mp-frdm | MEM | 310 us | 698 us | 2.8 ms |
| imx8mp-frdm | SHM | 3.4 ms | 7.7 ms | 31.5 ms |
| imx8mp-frdm | DMA | 1.7 ms | 3.1 ms | 10.5 ms |
| imx8mp-evk | MEM | 314 us | 706 us | 2.8 ms |
| imx8mp-evk | SHM | 3.3 ms | 7.5 ms | 30.3 ms |
| imx8mp-evk | DMA | 1.8 ms | 2.9 ms | 10.3 ms |
| imx95-pro | MEM | 241 us | 543 us | 2.2 ms |
| imx95-pro | SHM | 3.4 ms | 7.5 ms | 30.6 ms |
| imx95-pro | DMA | 1.2 ms | 2.3 ms | 8.2 ms |
| imx95-evk | MEM | 240 us | 543 us | 2.2 ms |
| imx95-evk | SHM | 3.4 ms | 7.7 ms | 30.9 ms |
| imx95-evk | DMA | 1.2 ms | 2.3 ms | 8.3 ms |
| rpi5-hailo | MEM | 209 us | 700 us | 3.3 ms |
| rpi5-hailo | SHM | 181 us | 393 us | 1.5 ms |
| rpi5-hailo | DMA | 671 us | 1.5 ms | 5.9 ms |
| jetson-orin-nano | MEM | 139 us | 321 us | 1.3 ms |
| jetson-orin-nano | SHM | 1.2 ms | 2.6 ms | 11.0 ms |
| iq9075-evk | MEM | 89 us | 215 us | 922 us |
| iq9075-evk | SHM | 1.3 ms | 3.0 ms | 13.0 ms |
| iq9075-evk | DMA | 369 us | 879 us | 3.1 ms |
| sl1680-luna | MEM | 470 us | 1.0 ms | 3.7 ms |
| sl1680-luna | SHM | 1.3 ms | 2.9 ms | 12.2 ms |
| sl1680-luna | DMA | 616 us | 1.1 ms | 4.0 ms |
| rk3588-cm3588 | MEM | 103 us | 262 us | 1.2 ms |
| rk3588-cm3588 | SHM | 773 us | 1.7 ms | 7.6 ms |
| rk3588-cm3588 | DMA | 165 us | 338 us | 1.5 ms |
| mt8390-tungsten | MEM | 159 us | 443 us | 2.0 ms |
| mt8390-tungsten | SHM | 1.0 ms | 2.3 ms | 9.5 ms |
| mt8390-tungsten | DMA | 575 us | 1.3 ms | 4.4 ms |
| x86-desktop | MEM | 72 us | 225 us | 1.1 ms |
| x86-desktop | SHM | 386 us | 890 us | 4.8 ms |
| mbp-m2-max | MEM | 28 us | 65 us | 323 us |
| mbp-m2-max | SHM | 2.0 us | 2.0 us | 2.0 us |
| mbp-m2-max | DMA | 16 us | 16 us | 16 us |

Apple Silicon DMA-row is IOSurface: allocation cost is dominated by the `IOSurfaceCreate` round-trip into the kernel, not the buffer size, so it stays at 16 µs from 720p to 4K. The Linux DMA-buf path grows with size because the kernel zeros the buffer pages on allocation: 4K is 9× the bytes of 720p and costs 5.8–8.9× as long across the Linux boards (1.8 → 10.3 ms on imx8mp-evk, 165 µs → 1.5 ms on rk3588-cm3588). macOS defers initialization to first touch.

The Linux SHM rows grow with size as well: a shared-memory tensor reserves its pages when it is created, so a filesystem without room fails at creation and not on a later write. At 4K that reads 1.5 ms on rpi5-hailo and 30.3–31.5 ms on the i.MX boards. The mbp-m2-max SHM row is the older capture.

#### Map/Unmap Latency

Measures `tensor.map()` round-trip latency.

| Platform | Buffer | 720p | 1080p | 4K |
|----------|--------|------|-------|-----|
| imx8mp-frdm | SHM | 15 us | 14 us | 14 us |
| imx8mp-frdm | DMA | 333 us | 750 us | 3.0 ms |
| imx8mp-evk | SHM | 14 us | 13 us | 14 us |
| imx8mp-evk | DMA | 333 us | 750 us | 3.0 ms |
| imx95-pro | SHM | 13 us | 13 us | 12 us |
| imx95-pro | DMA | 262 us | 608 us | 2.5 ms |
| imx95-evk | SHM | 14 us | 12 us | 13 us |
| imx95-evk | DMA | 262 us | 609 us | 2.5 ms |
| rpi5-hailo | SHM | 2.0 us | 3.0 us | 4.0 us |
| rpi5-hailo | DMA | 97 us | 217 us | 865 us |
| jetson-orin-nano | SHM | 3.0 us | 3.0 us | 3.0 us |
| iq9075-evk | SHM | 3.0 us | 3.0 us | 3.0 us |
| iq9075-evk | DMA | 160 us | 359 us | 1.4 ms |
| sl1680-luna | MEM | 1.0 us | 1.0 us | 1.0 us |
| sl1680-luna | SHM | 11 us | 11 us | 11 us |
| sl1680-luna | DMA | 4.0 us | 4.0 us | 4.0 us |
| rk3588-cm3588 | SHM | 3.0 us | 3.0 us | 3.0 us |
| rk3588-cm3588 | DMA | 125 us | 260 us | 1.0 ms |
| mt8390-tungsten | SHM | 3.0 us | 3.0 us | 3.0 us |
| mt8390-tungsten | DMA | 114 us | 255 us | 1.0 ms |

SHM map is a single `fstat` + cached `mmap` of an already-open file descriptor, so it stays flat across sizes (2–15 µs across the boards). DMA-buf map grows with buffer size, from 97 µs at 720p on rpi5-hailo to 3.0 ms at 4K on the i.MX 8M Plus boards. The exception is sl1680-luna, where a DMA-buf map reads 4 µs at every size.

#### Memcpy Throughput

Measures `tensor.map(); copy_from_slice(src)` on a single CPU thread,
filling the full image. Captures the cost of touching the backing memory
through the chosen buffer kind.

| Platform | Buffer | 720p (3.5 MB) | 1080p (7.9 MB) | 4K (31.6 MB) |
|----------|--------|---------------|----------------|---------------|
| mbp-m2-max | MEM | 89 us — 39.6 GiB/s | 255 us — 30.3 GiB/s | 688 us — 45.0 GiB/s |
| mbp-m2-max | SHM | 211 us — 16.7 GiB/s | 502 us — 15.4 GiB/s | 1.7 ms — 18.3 GiB/s |
| mbp-m2-max | DMA | 82 us — 41.4 GiB/s | 247 us — 31.2 GiB/s | 614 us — 50.3 GiB/s |

IOSurface (Dma) and heap (Mem) deliver comparable bandwidth because both
hit cached unified memory. SHM is 2–2.7× slower at every resolution: the
shared-memory file lives behind a `mmap` that doesn't get the same
prefetcher treatment as anonymous heap. **Verdict: prefer Dma over Shm on
macOS when you need a backing tensor that the GL backend can also import.**

### Image Preprocessing: Letterbox Pipeline (Camera → Model Input)

**Data collected:** December 30, 2026. The data comes from `pipeline-opengl`, `pipeline-cpu` and the forced-G2D `pipeline-g2d` case, one run per board at n=100 per cell. The G2D rows are the i.MX boards only.

On the i.MX 8M Plus, G2D is the faster backend for a YUYV→RGBA letterbox at 1080p and 4K (3.1–3.3 ms against 8.4–8.5 ms on GL at 1080p, 4.5–4.9 ms against 8.1–8.4 ms at 4K), and GL is faster for NV12 (3.4–3.8 ms against 4.2–4.4 ms at 1080p). On the i.MX 95, GL is faster than G2D for both sources: a 1080p YUYV→RGBA letterbox reads 1.1 ms on GL and 3.4 ms on G2D. At 1080p the CPU (7.0–7.1 ms) is also faster than GL for YUYV→RGBA on the i.MX 8M Plus boards.

**1080p → 640×640:**

| Platform | Compute | Buffer | YUYV→RGBA | YUYV→RGB | YUYV→8BPS | NV12→RGBA | VYUY→RGBA |
|----------|---------|--------|-----------|----------|-----------|-----------|-----------|
| imx8mp-frdm | G2D | DMA | 3.1 ms | 4.0 ms | — | 4.4 ms | — |
| imx8mp-frdm | GL | DMA | 8.5 ms | 9.8 ms | 5.9 ms | 3.4 ms | — |
| imx8mp-frdm | CPU | Heap | 7.0 ms | 7.9 ms | 9.8 ms | 7.6 ms | 7.2 ms |
| imx8mp-evk | G2D | DMA | 3.3 ms | 4.0 ms | — | 4.2 ms | — |
| imx8mp-evk | GL | DMA | 8.4 ms | 9.8 ms | 6.3 ms | 3.8 ms | — |
| imx8mp-evk | CPU | Heap | 7.1 ms | 7.9 ms | 9.7 ms | 7.6 ms | 7.2 ms |
| imx95-pro | G2D | DMA | 3.4 ms | 3.3 ms | — | 3.3 ms | — |
| imx95-pro | GL | DMA | 1.1 ms | 1.5 ms | 1.7 ms | 836 us | — |
| imx95-pro | CPU | Heap | 5.1 ms | 6.0 ms | 6.8 ms | 5.6 ms | 5.1 ms |
| imx95-evk | G2D | DMA | 3.4 ms | 3.4 ms | — | 3.3 ms | — |
| imx95-evk | GL | DMA | 1.1 ms | 1.5 ms | 1.3 ms | 844 us | — |
| imx95-evk | CPU | Heap | 5.0 ms | 5.9 ms | 6.8 ms | 5.6 ms | 5.0 ms |
| rpi5-hailo | GL | DMA | 1.9 ms | 2.2 ms | 6.9 ms | 1.1 ms | — |
| rpi5-hailo | CPU | Heap | 4.4 ms | 3.6 ms | 4.6 ms | 4.7 ms | 4.4 ms |
| jetson-orin-nano | GL | PBO | 422 us | 448 us | 783 us | 582 us | — |
| jetson-orin-nano | CPU | Heap | 1.3 ms | 1.8 ms | 1.9 ms | 1.5 ms | 1.7 ms |
| iq9075-evk | GL | DMA | 277 us | 318 us | 424 us | 223 us | — |
| iq9075-evk | CPU | Heap | 2.9 ms | 4.2 ms | 4.1 ms | 2.9 ms | 3.0 ms |
| sl1680-luna | GL | DMA | 1.5 ms | 1.8 ms | 2.3 ms | 846 us | — |
| sl1680-luna | CPU | Heap | 5.2 ms | 4.8 ms | 6.3 ms | 6.0 ms | 5.1 ms |
| rk3588-cm3588 | GL | DMA | 384 us | 415 us | 691 us | 304 us | — |
| rk3588-cm3588 | CPU | Heap | 2.6 ms | 2.9 ms | 3.4 ms | 2.6 ms | 2.6 ms |
| mt8390-tungsten | GL | DMA | 933 us | 890 us | 1.4 ms | 997 us | — |
| mt8390-tungsten | CPU | Heap | 3.3 ms | 4.1 ms | 4.4 ms | 3.5 ms | 3.2 ms |
| x86-desktop | GL | PBO | 75 us | 118 us | 132 us | 103 us | — |
| x86-desktop | CPU | Heap | 414 us | 327 us | 778 us | 371 us | 415 us |
| mbp-m2-max | CPU | Heap | 1.5 ms | 1.7 ms | 2.0 ms | 1.3 ms | 1.5 ms |

**4K → 640×640:**

| Platform | Compute | Buffer | YUYV→RGBA | YUYV→RGB | NV12→RGBA |
|----------|---------|--------|-----------|----------|-----------|
| imx8mp-frdm | G2D | DMA | 4.5 ms | 5.3 ms | 6.0 ms |
| imx8mp-frdm | GL | DMA | 8.1 ms | 9.8 ms | 4.7 ms |
| imx8mp-frdm | CPU | Heap | 16.1 ms | 16.1 ms | 18.6 ms |
| imx8mp-evk | G2D | DMA | 4.9 ms | 5.6 ms | 6.7 ms |
| imx8mp-evk | GL | DMA | 8.4 ms | 10.1 ms | 5.0 ms |
| imx8mp-evk | CPU | Heap | 16.2 ms | 16.2 ms | 18.4 ms |
| imx95-pro | G2D | DMA | 12.2 ms | 12.2 ms | 11.8 ms |
| imx95-pro | GL | DMA | 1.1 ms | 1.5 ms | 1.2 ms |
| imx95-pro | CPU | Heap | 12.9 ms | 11.7 ms | 15.2 ms |
| imx95-evk | G2D | DMA | 12.2 ms | 12.3 ms | 11.9 ms |
| imx95-evk | GL | DMA | 1.1 ms | 1.5 ms | 1.1 ms |
| imx95-evk | CPU | Heap | 12.7 ms | 11.6 ms | 15.0 ms |
| rpi5-hailo | GL | DMA | 5.9 ms | 6.3 ms | 4.6 ms |
| rpi5-hailo | CPU | Heap | 12.4 ms | 10.5 ms | 12.9 ms |
| jetson-orin-nano | GL | PBO | 698 us | 720 us | 1.3 ms |
| jetson-orin-nano | CPU | Heap | 3.3 ms | 3.4 ms | 3.9 ms |
| iq9075-evk | GL | DMA | 373 us | 414 us | 276 us |
| iq9075-evk | CPU | Heap | 6.1 ms | 6.6 ms | 5.9 ms |
| sl1680-luna | GL | DMA | 1.6 ms | 1.9 ms | 1.5 ms |
| sl1680-luna | CPU | Heap | 11.9 ms | 9.7 ms | 19.9 ms |
| rk3588-cm3588 | GL | DMA | 584 us | 609 us | 455 us |
| rk3588-cm3588 | CPU | Heap | 7.0 ms | 6.7 ms | 6.6 ms |
| mt8390-tungsten | GL | DMA | 1.1 ms | 1.2 ms | 1.3 ms |
| mt8390-tungsten | CPU | Heap | 8.5 ms | 8.4 ms | 8.9 ms |
| x86-desktop | GL | PBO | 114 us | 157 us | 214 us |
| x86-desktop | CPU | Heap | 3.3 ms | 2.5 ms | 3.4 ms |
| mbp-m2-max | CPU | Heap | 4.6 ms | 4.4 ms | 3.7 ms |

### Format Conversion (Same Size, No Resize)

**Data collected:** December 30, 2026, from the same `pipeline-*` runs as the letterbox tables. Sources are 1080p, except the last column, whose source is 640×480.

**Same-size conversion:**

| Platform | Compute | Buffer | YUYV→RGBA | YUYV→RGB | NV12→RGBA | RGB→RGBA | RGBA→BGRA | RGBA→GREY | YUYV→NV12 | YUYV→NV12 (640×480) |
|----------|---------|--------|-----------|----------|-----------|----------|-----------|-----------|-----------|-------------------|
| imx8mp-frdm | G2D | DMA | 6.4 ms | 11.1 ms | 6.3 ms | — | 4.1 ms | — | — | — |
| imx8mp-frdm | GL | DMA | 11.7 ms | 21.2 ms | 8.2 ms | 24.4 ms | 6.6 ms | 11.3 ms | — | — |
| imx8mp-frdm | CPU | Heap | 2.9 ms | 2.8 ms | 3.8 ms | 4.0 ms | 5.8 ms | 2.6 ms | 2.7 ms | 437 us |
| imx8mp-evk | G2D | DMA | 6.4 ms | 10.8 ms | 6.6 ms | — | 4.5 ms | — | — | — |
| imx8mp-evk | GL | DMA | 11.9 ms | 21.3 ms | 8.6 ms | 24.9 ms | 6.6 ms | 11.8 ms | — | — |
| imx8mp-evk | CPU | Heap | 2.9 ms | 2.6 ms | 3.7 ms | 4.1 ms | 5.9 ms | 2.6 ms | 2.8 ms | 445 us |
| imx95-pro | G2D | DMA | 3.6 ms | 3.4 ms | 3.5 ms | — | 3.9 ms | — | — | — |
| imx95-pro | GL | DMA | 1.7 ms | 3.1 ms | 2.3 ms | 1.6 ms | 1.6 ms | 2.9 ms | 4.4 ms | 1.1 ms |
| imx95-pro | CPU | Heap | 2.2 ms | 1.9 ms | 2.9 ms | 2.6 ms | 3.4 ms | 1.8 ms | 1.9 ms | 426 us |
| imx95-evk | G2D | DMA | 3.6 ms | 3.4 ms | 3.5 ms | — | 3.9 ms | — | — | — |
| imx95-evk | GL | DMA | 1.6 ms | 3.1 ms | 2.4 ms | 1.5 ms | 1.6 ms | 3.1 ms | 4.4 ms | 1.1 ms |
| imx95-evk | CPU | Heap | 2.1 ms | 1.8 ms | 2.8 ms | 2.6 ms | 3.4 ms | 1.8 ms | 1.9 ms | 420 us |
| rpi5-hailo | GL | DMA | 4.1 ms | 5.7 ms | 3.8 ms | 4.9 ms | 4.9 ms | 6.6 ms | 7.2 ms | 1.1 ms |
| rpi5-hailo | CPU | Heap | 4.2 ms | 3.2 ms | 5.4 ms | 2.4 ms | 2.6 ms | 2.2 ms | 3.8 ms | 316 us |
| jetson-orin-nano | GL | PBO | 931 us | 1.3 ms | 1.1 ms | 1.1 ms | 1.4 ms | 1.2 ms | — | — |
| jetson-orin-nano | CPU | Heap | 450 us | 387 us | 563 us | 694 us | 873 us | 254 us | 167 us | 35 us |
| iq9075-evk | GL | DMA | 443 us | 558 us | 430 us | 476 us | 515 us | 645 us | 731 us | 285 us |
| iq9075-evk | CPU | Heap | 1.4 ms | 1.2 ms | 1.7 ms | 1.2 ms | 1.3 ms | 1.1 ms | 683 us | 143 us |
| sl1680-luna | GL | DMA | 2.9 ms | 4.1 ms | 2.5 ms | 3.1 ms | 3.5 ms | 3.8 ms | 6.4 ms | 1.4 ms |
| sl1680-luna | CPU | Heap | 1.7 ms | 1.3 ms | 2.1 ms | 1.4 ms | 1.7 ms | 1.6 ms | 2.0 ms | 224 us |
| rk3588-cm3588 | GL | DMA | 733 us | 855 us | 673 us | 821 us | 878 us | 741 us | 963 us | 368 us |
| rk3588-cm3588 | CPU | Heap | 1.7 ms | 1.0 ms | 1.2 ms | 996 us | 1.2 ms | 996 us | 1.0 ms | 183 us |
| mt8390-tungsten | GL | DMA | 1.4 ms | 1.9 ms | 1.5 ms | 1.2 ms | 1.5 ms | 1.9 ms | 2.3 ms | 907 us |
| mt8390-tungsten | CPU | Heap | 1.5 ms | 1.3 ms | 2.4 ms | 1.2 ms | 1.5 ms | 1.1 ms | 990 us | 143 us |
| x86-desktop | GL | PBO | 122 us | 267 us | 138 us | 131 us | 320 us | 160 us | — | — |
| x86-desktop | CPU | Heap | 82 us | 79 us | 64 us | 295 us | 405 us | 45 us | 125 us | 33 us |
| mbp-m2-max | GL | IOSurface | 409 us | — | — | — | — | — | — | — |
| mbp-m2-max | CPU | Heap | 541 us | 496 us | 329 us | 141 us | 784 us | 314 us | — | — |

The imx8mp GL YUYV→RGB cells (21.2 ms on imx8mp-frdm, 21.3 ms on imx8mp-evk) are the Vivante two-pass packed-RGB path (GL has no 3-byte render format); G2D does the same conversion in 10.8–11.1 ms. imx95 GL YUYV→RGB reads 3.1 ms.

The mbp-m2-max GL row is the older capture (Known Gap #17) and measures only YUYV→RGBA; its other cells are not measured. On that pair GL is **1.3×** faster than the CPU at 1080p (409 vs 541 µs), and (see the 4K convert below) **4.8×** at 3840×2160 (458 µs vs 2.2 ms), because the GPU path is essentially bandwidth-bound while CPU scales with pixel count.

**3840×2160 → 3840×2160 (4K convert):**

| Platform | Compute | Buffer | YUYV→RGBA | YUYV→RGB | NV12→RGBA |
|----------|---------|--------|-----------|----------|-----------|
| mbp-m2-max | GL | IOSurface | 458 us | — | — |
| mbp-m2-max | CPU | Heap | 2.2 ms | 2.0 ms | 1.4 ms |

### Decoder Post-Processing

**Data collected:** December 30, 2026 (`decoder` case). All of it runs on the CPU, because the decoder is not GPU-accelerated. The branch-vs-`main` tables in the next section are the November 3, 2026 study and do not come from this capture.

**YOLOv8 Detection (84×8400, 80 classes):**

| Platform | Data Type | Decode + NMS | Decode Only | NMS Only | Dequantize |
|----------|-----------|-------------|-------------|----------|------------|
| imx8mp-frdm | i8 (quant) | 272 us | 247 us | 13 us | 3.3 ms |
| imx8mp-frdm | f32 | 783 us | — | — | — |
| imx8mp-evk | i8 (quant) | 282 us | 250 us | 13 us | 3.3 ms |
| imx8mp-evk | f32 | 675 us | — | — | — |
| imx95-pro | i8 (quant) | 206 us | 167 us | 12 us | 2.6 ms |
| imx95-pro | f32 | 486 us | — | — | — |
| imx95-evk | i8 (quant) | 204 us | 166 us | 12 us | 2.5 ms |
| imx95-evk | f32 | 499 us | — | — | — |
| rpi5-hailo | i8 (quant) | 22 us | 20 us | 3.0 us | 1.3 ms |
| rpi5-hailo | f32 | 285 us | — | — | — |
| jetson-orin-nano | i8 (quant) | 32 us | 33 us | 3.0 us | 1.6 ms |
| jetson-orin-nano | f32 | 80 us | — | — | — |
| iq9075-evk | i8 (quant) | 25 us | 22 us | 2.0 us | 1.1 ms |
| iq9075-evk | f32 | 71 us | — | — | — |
| sl1680-luna | i8 (quant) | 186 us | 82 us | 10 us | 2.0 ms |
| sl1680-luna | f32 | 725 us | — | — | — |
| rk3588-cm3588 | i8 (quant) | 42 us | 38 us | 3.0 us | 1.2 ms |
| rk3588-cm3588 | f32 | 199 us | — | — | — |
| mt8390-tungsten | i8 (quant) | 56 us | 60 us | 3.0 us | 1.3 ms |
| mt8390-tungsten | f32 | 229 us | — | — | — |
| x86-desktop | i8 (quant) | 368 us | 357 us | 2.0 us | 590 us |
| x86-desktop | f32 | 54 us | — | — | — |
| mbp-m2-max | i8 (quant) | 29 us | 25 us | 2.0 us | 376 us |
| mbp-m2-max | f32 | 221 us | — | — | — |

**YOLOv8 Segmentation (mask coefficient → pixel decode):**

| Platform | Data Type | Masks Decode |
|----------|-----------|-------------|
| imx8mp-frdm | i8 (quant) | 663 us |
| imx8mp-frdm | f32 | 1.6 ms |
| imx8mp-evk | i8 (quant) | 697 us |
| imx8mp-evk | f32 | 1.6 ms |
| imx95-pro | i8 (quant) | 605 us |
| imx95-pro | f32 | 1.3 ms |
| imx95-evk | i8 (quant) | 610 us |
| imx95-evk | f32 | 1.2 ms |
| rpi5-hailo | i8 (quant) | 93 us |
| rpi5-hailo | f32 | 553 us |
| jetson-orin-nano | i8 (quant) | 116 us |
| jetson-orin-nano | f32 | 216 us |
| iq9075-evk | i8 (quant) | 109 us |
| iq9075-evk | f32 | 247 us |
| sl1680-luna | i8 (quant) | 459 us |
| sl1680-luna | f32 | 1.1 ms |
| rk3588-cm3588 | i8 (quant) | 123 us |
| rk3588-cm3588 | f32 | 455 us |
| mt8390-tungsten | i8 (quant) | 109 us |
| mt8390-tungsten | f32 | 1.4 ms |
| x86-desktop | i8 (quant) | 475 us |
| x86-desktop | f32 | 689 us |
| mbp-m2-max | i8 (quant) | 246 us |
| mbp-m2-max | f32 | 413 us |

### Decoder NEON Tiers and `edgefirst-kernels`

The decoder's post-processing kernels (softmax, sigmoid, DFL, dist2bbox, NMS, the mask dot products and dequantize) are in the `edgefirst-kernels` crate. Each kernel picks its instruction set at run time from `CpuFeatures::probe()`, which reads the CPU's FP16 (`fphp`/`asimdhp`) and dot-product (`asimddp`) support:

| Platform | CPU | `/proc/cpuinfo` SIMD flags | Tier (`CpuFeatures::tier()`) | What the kernels use |
|---|---|---|---|---|
| imx8mp-frdm, imx8mp-evk | Cortex-A53 | `asimd` | `neon` | baseline NEON; f16 outputs are narrowed from f32 |
| imx95-frdm, imx95-pro, imx95-evk | Cortex-A55 | `asimd fphp asimdhp asimddp` | `neon_dotprod` (FP16 also detected) | FP16 arithmetic for f16 outputs, `sdot` for the 8-bit mask dot product, baseline NEON elsewhere |
| rpi5-hailo | Cortex-A76 | `asimd fphp asimdhp asimddp` | `neon_dotprod` (FP16 also detected) | as Cortex-A55 |
| jetson-orin-nano | Cortex-A78AE | `asimd fphp asimdhp asimddp` | `neon_dotprod` (FP16 also detected) | as Cortex-A55 |
| iq9075-evk | Cortex-A78C | `asimd fphp asimdhp asimddp` | `neon_dotprod` (FP16 also detected) | as Cortex-A55 |
| sl1680-luna | Cortex-A73 | `asimd` | `neon` | as Cortex-A53 |
| rk3588-cm3588 | Cortex-A76 + Cortex-A55 | `asimd fphp asimdhp asimddp` | `neon_dotprod` (FP16 also detected) | as Cortex-A55 |
| mt8390-tungsten | Cortex-A78 + Cortex-A55 | `asimd fphp asimdhp asimddp` | `neon_dotprod` (FP16 also detected) | as Cortex-A55 |
| x86-desktop | Core i9-11900K | — | `scalar` | the portable code |

`EDGEFIRST_KERNELS_FORCE_TIER` (kernels plans) and `EDGEFIRST_DECODER_FORCE_KERNEL` (decoder) each accept `scalar`, `neon`, `neon_fp16` or `neon_dotprod`. If the CPU lacks the forced tier, that is an error and not a fallback. A forced `neon_fp16` or `neon_dotprod` enables only that tier's own feature, so the `kernels_benchmark` tier columns separate the FP16 gain from the dot-product gain. An unforced run uses both features, which is what the best-NEON column below approximates.

#### Kernel tiers on the December 30, 2026 capture

**Data collected:** December 30, 2026, one `kernels_benchmark` run per board from the build described in the scope note at the top of this file. The kernel tables in the change study below are the November 3 medians of three runs. These two tables repeat their summary rows from the current code, add sl1680-luna, rk3588-cm3588 and mt8390-tungsten, and carry imx95-pro in place of imx95-frdm. The Cortex-A73 of sl1680-luna has no dot-product tier, so its 8-bit mask cells hold one value.

**`edgefirst-kernels`: best NEON tier vs the scalar tier, same binary:**

| Kernel case | imx8mp-frdm (A53) | imx8mp-evk (A53) | imx95-pro (A55) | imx95-evk (A55) | rpi5-hailo (A76) | jetson-orin-nano (A78AE) | iq9075-evk (A78C) | sl1680-luna (A73) | rk3588-cm3588 (A76+A55) | mt8390-tungsten (A78+A55) |
|---|---|---|---|---|---|---|---|---|---|---|
| `softmax_i8/1x2x400x400/contiguous` | 8.4× | 8.5× | 10.0× | 10.0× | 7.1× | 6.9× | 7.0× | 6.8× | 7.1× | 6.9× |
| `softmax_i8/1x2x1008x1008/contiguous` | 8.8× | 8.7× | 10.8× | 10.8× | 7.8× | 8.0× | 7.8× | 7.2× | 7.7× | 8.0× |
| `softmax_i8/1x2x1008x1008/threads2` | 7.7× | 7.7× | 9.4× | 9.4× | 6.7× | 7.3× | 6.7× | 5.9× | 7.8× | 7.4× |
| `softmax_i16/1x2x400x400/contiguous` | 3.6× | 3.6× | 3.8× | 3.8× | 3.1× | 2.4× | 2.4× | 3.4× | 3.1× | 2.4× |
| `softmax_i16/1x2x1008x1008/contiguous` | 3.6× | 3.6× | 3.8× | 3.8× | 3.1× | 2.4× | 2.4× | 3.5× | 3.1× | 2.5× |
| `sigmoid/1x80x8400/i8_i8` | 2.3× | 2.2× | 2.0× | 2.0× | 2.7× | 2.7× | 2.8× | 1.3× | 2.7× | 2.8× |
| `sigmoid/1x10x21168/i8_f32` | 5.3× | 5.3× | 6.1× | 6.2× | 4.1× | 3.4× | 3.5× | 3.1× | 4.1× | 3.7× |
| `sigmoid/1x80x8400/i16_i16_pot` | 7.3× | 7.3× | 7.4× | 7.5× | 8.4× | 9.3× | 9.3× | 7.8× | 8.2× | 9.3× |
| `sigmoid/1x80x8400/i16_i16_reference` | 3.6× | 3.6× | 3.4× | 3.5× | 2.8× | 3.0× | 3.0× | 3.4× | 2.8× | 3.2× |
| `sigmoid/1x80x8400/i16_f16` | 7.0× | 7.0× | 8.7× | 8.6× | 7.0× | 5.6× | 5.8× | 4.5× | 7.1× | 6.1× |
| `sigmoid/1x80x8400/i8_f16` | 6.5× | 6.5× | 8.7× | 8.7× | 6.9× | 5.2× | 5.5× | 3.9× | 6.9× | 5.7× |
| `sigmoid/1x80x8400/i8_u8` | 4.7× | 4.7× | 5.3× | 5.3× | 3.8× | 3.2× | 3.4× | 2.9× | 3.8× | 3.5× |
| `sigmoid/1x80x8400/f32_f32` | 5.7× | 5.7× | 6.5× | 6.4× | 5.1× | 4.2× | 4.5× | 3.3× | 5.1× | 4.6× |
| `sigmoid/1x80x8400/f32_f16` | 7.2× | 7.2× | 8.9× | 9.0× | 8.0× | 6.6× | 6.8× | 4.4× | 8.2× | 7.2× |
| `sigmoid/1x80x8400/f16_f16` | 8.3× | 8.3× | 13.6× | 13.2× | 11.8× | 9.9× | 10.3× | 5.1× | 11.9× | 10.8× |
| `sigmoid/1x80x8400/f16_f32` | 6.7× | 6.6× | 7.4× | 7.2× | 5.6× | 4.5× | 4.7× | 4.0× | 5.6× | 4.9× |
| `dfl_box/8400/i8_f32_anchor_major` | 7.0× | 7.0× | 6.8× | 7.0× | 6.2× | 6.9× | 6.9× | 5.0× | 6.2× | 6.9× |
| `dfl_box/8400/i8_f32_channel_major` | 2.8× | 2.8× | 2.6× | 2.6× | 2.6× | 3.0× | 3.0× | 2.3× | 2.6× | 2.9× |
| `dfl_box/8400/i8_f16_anchor_major` | 7.2× | 7.3× | 7.1× | 7.3× | 6.3× | 6.8× | 6.9× | 5.3× | 6.3× | 7.2× |
| `dfl_box/8400/i8_f16_channel_major` | 2.9× | 2.9× | 2.7× | 2.7× | 2.7× | 3.0× | 3.0× | 2.4× | 2.6× | 3.4× |
| `dfl_box/8400/i8_i8_anchor_major` | 7.0× | 7.0× | 6.7× | 6.7× | 6.0× | 6.7× | 6.7× | 4.9× | 6.0× | 7.0× |
| `dfl_box/8400/i8_i8_channel_major` | 2.8× | 2.8× | 2.6× | 2.6× | 2.6× | 3.0× | 3.0× | 2.3× | 2.6× | 3.2× |
| `dfl_box/21168/i8_f32_anchor_major` | 6.7× | 6.6× | 6.9× | 7.1× | 6.2× | 6.9× | 6.9× | 5.0× | 6.2× | 6.9× |
| `dfl_box/21168/i8_f32_channel_major` | 2.7× | 2.7× | 2.4× | 2.4× | 2.6× | 3.0× | 3.0× | 2.2× | 2.5× | 3.4× |
| `dfl_box/21168/i8_i8_anchor_major` | 6.7× | 6.7× | 6.7× | 6.7× | 6.0× | 6.6× | 6.6× | 4.8× | 6.0× | 6.7× |
| `dfl_box/21168/i8_i8_channel_major` | 2.7× | 2.7× | 2.4× | 2.4× | 2.5× | 3.0× | 3.0× | 2.2× | 2.5× | 3.0× |
| `dfl_box/8400/i16_f32_anchor_major` | 2.3× | 2.3× | 3.3× | 3.3× | 2.8× | 2.2× | 2.3× | 1.4× | 2.8× | 2.4× |
| `dfl_box/8400/f32_f32_anchor_major` | 2.3× | 2.3× | 2.6× | 2.6× | 2.5× | 2.0× | 2.1× | 1.4× | 2.5× | 1.8× |
| `dfl_box/8400/i16_f16_anchor_major` | 2.3× | 2.3× | 4.2× | 4.2× | 3.9× | 3.2× | 3.3× | 1.4× | 4.0× | 3.4× |
| `dfl_box/8400/f32_f16_anchor_major` | 2.3× | 2.3× | 4.3× | 4.4× | 4.0× | 3.2× | 3.3× | 1.4× | 4.1× | 3.5× |
| `dfl/8400/reg_max_8/i8_f32` | 4.7× | 4.5× | 4.8× | 4.8× | 4.4× | 4.6× | 4.7× | 4.0× | 4.4× | 4.5× |
| `dfl/8400/reg_max_8/i8_f16` | 5.0× | 5.0× | 4.8× | 4.8× | 4.4× | 4.7× | 4.7× | 4.2× | 4.4× | 4.7× |
| `dist2bbox/21168/i8_f32_anchor_major` | 1.0× | 1.1× | 1.1× | 1.1× | 1.0× | 1.0× | 1.0× | 1.2× | 1.0× | 1.0× |
| `dist2bbox/21168/i8_f32_channel_major` | 1.0× | 1.0× | 1.1× | 1.0× | 1.0× | 1.0× | 1.0× | 1.1× | 1.0× | 0.9× |
| `dist2bbox/21168/i8_i8_anchor_major` | 1.2× | 1.2× | 1.2× | 1.2× | 1.3× | 1.3× | 1.3× | 1.5× | 1.3× | 1.3× |
| `dist2bbox/21168/i8_i8_channel_major` | 1.1× | 1.1× | 1.1× | 1.1× | 1.2× | 1.2× | 1.2× | 1.2× | 1.1× | 1.2× |
| `dist2bbox/21168/f32_f32_anchor_major` | 1.4× | 1.5× | 1.8× | 1.8× | 1.4× | 1.4× | 1.4× | 1.5× | 1.4× | 1.5× |
| `dist2bbox/21168/f32_f16_anchor_major` | 5.7× | 5.7× | 4.7× | 5.0× | 5.7× | 4.4× | 4.5× | 7.6× | 5.6× | 4.4× |
| `dist2bbox/21168/i8_f16_anchor_major` | 6.9× | 7.2× | 4.2× | 4.2× | 4.0× | 3.1× | 3.4× | 6.3× | 4.0× | 3.0× |
| `mask/sigmoid_u8/160x160` | 4.0× | 4.0× | 4.4× | 4.4× | 2.7× | 2.1× | 2.4× | 2.5× | 2.8× | 2.1× |

**Mask dot products (`neon` / `neon_dotprod`; the dot-product tier applies to the 8-bit kernel only):**

| Mask kernel (160×160 protos, 32 channels) | imx8mp-frdm (A53) | imx8mp-evk (A53) | imx95-pro (A55) | imx95-evk (A55) | rpi5-hailo (A76) | jetson-orin-nano (A78AE) | iq9075-evk (A78C) | sl1680-luna (A73) | rk3588-cm3588 (A76+A55) | mt8390-tungsten (A78+A55) |
|---|---|---|---|---|---|---|---|---|---|---|
| `mask/dot8_i8_i8/160x160x32/zm0` | 377 us | 382 us | 351 us / 254 us | 350 us / 253 us | 80 us / 43 us | 88 us / 41 us | 64 us / 30 us | 152 us | 83 us / 45 us | 80 us / 37 us |
| `mask/dot8_i8_i8/160x160x32/zm20` | 379 us | 385 us | 355 us / 257 us | 355 us / 256 us | 80 us / 44 us | 89 us / 41 us | 65 us / 30 us | 153 us | 84 us / 46 us | 81 us / 37 us |
| `mask/dot_wide_i16_i8/160x160x32` | 800 us | 800 us | 782 us | 783 us | 254 us | 297 us | 217 us | 382 us | 266 us | 271 us |
| `mask/dot_f32_f32/160x160x32` | 1.1 ms | 1.1 ms | 1.8 ms | 1.8 ms | 150 us | 148 us | 116 us | 411 us | 166 us | 143 us |
| `mask/dot_f32_f16/160x160x32` | 1.1 ms | 1.1 ms | 982 us | 982 us | 273 us | 288 us | 209 us | 652 us | 280 us | 302 us |
| `mask/dot_f32_f16/hot4x160x32` | 1.0 ms | 1.0 ms | 956 us | 953 us | 273 us | 288 us | 209 us | 650 us | 286 us | 302 us |
| `mask/dot_f32_f32/hot4x160x32` | 790 us | 779 us | 755 us | 753 us | 125 us | 139 us | 95 us | 389 us | 131 us | 130 us |

#### Decoder NEON change study (November 3, 2026)

The figures below compare the NEON kernel implementation with the decoder it replaced, as measured on November 3, 2026.

**Data collected:** November 3, 2026. The `edgefirst-kernels` branch is compared with `main` at 8a898def, both as fat-LTO bench bundles (`scripts/on-target-bundle.sh bench aarch64|x86_64`). x86-desktop and rpi5-hailo are re-measured on the final decoder code: 5 interleaved main/branch rounds of the full `decoder_benchmark` on each, and on rpi5-hailo 9 further rounds of the semantic section, with the arm order rotated each round, which supply its `semantic/*` cells. The other boards run the same NEON decoder code; each ran 3 interleaved main/branch rounds of the full `decoder_benchmark`, and any section with a cell more than 2% slower got a further 6–12 interleaved rounds of that section. The tables report the median, across rounds, of each run's median; the rounds column says how many rounds each case has. For the kernels, the tables report the median of 3 `kernels_benchmark` runs of the branch (`main` has no `kernels_benchmark`).

**Decoder, branch vs `main` (Δ = branch median vs `main` median; negative is faster):**

| Case | imx8mp-frdm (A53) | imx8mp-evk (A53) | imx95-frdm (A55) | imx95-evk (A55) | rpi5-hailo (A76) | jetson-orin-nano (A78AE) | iq9075-evk (A78C) | x86-desktop (x86-64) |
|---|---|---|---|---|---|---|---|---|
| `yolo/quant` | -24.4% | -32.9% | -42.2% | -45.4% | -64.3% | -56.0% | -50.6% | -2.1% |
| `yolo/f32` | -60.5% | -64.3% | -70.4% | -72.1% | -39.8% | -74.7% | -53.2% | -18.3% |
| `quant/decode_boxes` | -41.8% | -44.1% | -49.5% | -52.7% | -62.1% | -55.4% | -46.7% | -3.2% |
| `quant/decode_boxes_multilabel` | -71.7% | -68.9% | -50.9% | -52.1% | -77.0% | -41.8% | -4.4% | +0.0% |
| `quant/decode_boxes_multilabel_val` | -60.4% | -59.4% | -43.0% | -43.3% | -66.1% | -33.8% | -18.0% | +0.0% |
| `quant/nms` | -30.0% | -30.0% | -31.6% | -31.6% | -25.0% | -20.0% | -25.0% | +0.0% |
| `dequantize/i8` | +0.4% | -1.6% | +0.9% | -0.3% | -2.1% | -0.7% | +0.9% | +0.0% |
| `dequantize/i8_chunked` | -0.4% | +0.3% | +0.2% | +0.5% | -0.0% | -0.1% | +0.4% | -2.2% |
| `dequantize/i16` | -0.2% | -0.4% | +0.2% | +0.2% | +0.4% | -1.0% | -1.1% | -0.2% |
| `dequantize/i16_chunked` | +0.1% | -0.0% | +0.3% | +1.7% | +0.0% | -0.7% | +0.3% | -0.2% |
| `f32/decode_boxes` | +1.9% | -6.4% | +2.0% | -0.0% | +0.7% | +3.1% | +10.0% | +0.8% |
| `f32/nms` | -27.3% | -31.8% | -33.3% | -30.0% | -20.0% | -33.3% | -40.0% | +0.0% |
| `modelpack/u8` | -12.0% | -10.2% | -16.4% | +0.0% | -13.3% | -71.9% | -45.7% | -60.0% |
| `modelpack/split_u8` | -57.6% | -61.7% | -50.0% | -60.9% | -45.0% | -40.9% | -53.3% | -6.1% |
| `masks/f32` | -66.8% | -66.3% | -61.5% | -63.3% | -55.0% | -72.5% | -83.7% | -14.2% |
| `masks/i8` | -72.2% | -81.4% | -74.5% | -75.9% | -86.3% | -78.0% | -35.7% | -12.1% |
| `semantic/f32_nchw/accurate` | -47.4% | -47.6% | -56.9% | -54.9% | +0.4% | -41.7% | -16.3% | +1.0% |
| `semantic/f32_nchw/fast` | -43.0% | -43.6% | -40.1% | -40.1% | -10.9% | -56.7% | +1.5% | +0.4% |
| `semantic/i8_nchw/accurate` | -48.3% | -48.3% | -54.2% | -53.6% | -47.4% | -56.5% | -49.2% | -2.9% |
| `semantic/i8_nchw/fast` | -69.3% | -69.2% | -63.7% | -64.5% | -65.7% | -77.1% | -62.2% | -0.6% |
| `semantic/u8_nhwc/accurate` | -51.2% | -50.8% | -48.4% | -50.3% | -61.8% | -69.2% | -65.7% | -1.1% |
| `semantic/u8_nhwc/fast` | -43.6% | -43.6% | -41.7% | -45.3% | -72.9% | -78.7% | -75.2% | +0.0% |
| `semantic/f32_nchw/accurate_confidence` | -52.2% | -52.2% | -54.0% | -53.6% | -13.4% | -36.2% | -24.9% | +0.2% |
| `per_scale/dfl_i8_to_f32` | -5.4% | -5.8% | -7.8% | -7.9% | -4.2% | -9.0% | -2.5% | -2.8% |
| `per_scale/dfl_i8_to_f16` | -82.1% | -81.9% | -83.6% | -84.1% | -72.9% | -74.4% | -51.8% | +4.5% |
| `per_scale/ltrb_i8_to_f32` | -14.8% | -14.3% | -15.9% | -18.4% | -9.4% | -15.3% | +14.8% | -2.4% |
| `per_scale/960x544/dense` | -1.8% | -1.8% | -6.4% | -1.8% | -3.9% | -3.1% | -1.8% | +0.0% |
| `per_scale/960x544/prefilter` | -4.9% | -4.9% | -5.4% | -5.4% | -10.0% | -9.1% | -12.5% | +0.0% |
| `per_scale/960x544/decode` | -9.7% | -9.7% | -6.9% | -8.6% | -13.3% | -17.6% | -16.7% | +0.0% |
| `per_scale/640x640/dense` | +0.0% | -0.2% | -0.6% | -1.0% | -0.7% | -0.6% | +35.6% | +0.2% |
| `per_scale/640x640/prefilter` | -15.2% | -17.9% | -20.9% | -20.4% | -27.1% | -17.9% | +13.7% | -1.8% |
| `per_scale/640x640/decode` | -13.8% | -13.9% | -16.8% | -17.2% | -31.6% | -21.2% | -6.1% | -1.8% |
| `per_scale/dfl_kernel/Softmax` | +0.0% | +0.1% | -0.1% | +0.1% | -0.6% | +0.9% | +1.0% | -0.2% |
| `per_scale/dfl_kernel/Lut` | -0.0% | +0.4% | +0.4% | +0.8% | -0.1% | +0.1% | +0.0% | -2.3% |
| `per_scale/dfl_kernel/LutNeon` | -1.7% | -2.0% | -0.9% | +1.1% | -3.8% | -4.9% | -5.2% | — |
| `per_scale/dfl_kernel/NeonFusedFp16` | — | — | +1.5% | +1.5% | +2.2% | -0.3% | -0.3% | — |

- Cells that only one build measures are left out of this table. The branch drops `main`'s `per_scale/dfl_kernel/NeonFused` hook. It adds per-tier `per_scale/cell/*` and `per_scale/box/*` cells, along with other new cells, that `main` has no counterpart for. Those cells are in `benchmarks/<platform>/decoder.json`. `NeonFusedFp16` needs FP16 arithmetic, so it does not run on the Cortex-A53. `LutNeon` and `NeonFusedFp16` are AArch64-only.
- On every AArch64 board, detection decode, NMS, ModelPack, mask and semantic decode are faster on the branch or within ±2% of `main`, apart from the exceptions listed here. Dequantize is within ±2% on every AArch64 board. `f32/decode_boxes` reads between −6% and +3% on the boards other than iq9075-evk, and its main and branch ranges overlap on each of them. For example, imx8mp-frdm reads +1.9% over 29 rounds, with `main` at 5986–7113 µs and the branch at 5994–6977 µs. The last 20 of those rounds also ran the same branch binary with the scalar tier forced: over those 20, the branch reads +0.8% and the scalar tier −0.7%.
- **rpi5-hailo `semantic/f32_nchw/accurate` is within noise of `main`: +0.4% over 9 rotated rounds, with overlapping ranges** (3906–3944 µs on `main`, 3917–3967 µs on the branch). Over the 5 full rounds it reads +1.2%, again with overlapping ranges. The other accurate cells are faster on this core: `i8_nchw` −47.4%, `u8_nhwc` −61.8% and `f32_nchw/accurate_confidence` −13.4%. The same f32 cell is 42–57% faster on the Cortex-A53, A55 and A78AE. `per_scale/dfl_kernel/NeonFusedFp16`, a benchmark-only kernel hook, reads +2.2% (1922 → 1965 µs).
- **x86-desktop runs the portable code on both builds; SIMD for x86 is to follow.** Over 5 rounds, the `semantic/*`, `per_scale/960x544/*` and `quant/decode_boxes_multilabel` cells are at `main`, within −3% to +1%. `per_scale/dfl_i8_to_f16` reads +4.5% (4458 → 4657 µs, no overlap). On this CPU the `decode_dfl_lut` cells (`per_scale/dfl_kernel/Lut`, `per_scale/dfl_i8_to_f16` and the `per_scale/box/dfl*/*_f16/scalar` cells) vary by ±25–30% between builds of identical machine code, following where the function lands within a 64-byte block; in this build `per_scale/dfl_kernel/Lut` reads −2.3%. x86-desktop is faster on several cells: `masks/f32` −14%, `masks/i8` −12%, `modelpack/u8` −60% and `yolo/f32` −18%.
- Cells flagged in the fixed-order rounds are re-run with the arm order rotated each round, since a fixed main-then-branch order biases the last arm by 2–5% on the Cortex-A53. The rpi5-hailo `semantic/*` cells come from 9 such rounds. On imx95-frdm (9 rounds of the ModelPack section) and imx8mp-frdm (6 rounds each of the ModelPack, mask, YOLO and semantic sections), the rotated rounds show no cell more than 2% slower than `main`.
- iq9075-evk's multi-threaded cells vary several-fold from run to run on both builds. For example, `per_scale/640x640/dense` reads 307–1728 µs on `main` and 301–1867 µs on the branch over 21 rounds. Its `per_scale/*` and `f32/decode_boxes` Δ values in the table are within that spread. Its single-threaded and kernel-bound cells agree with the other Cortex-A7x boards.

<details><summary>imx8mp-frdm (A53): main and branch medians</summary>

| Case | main | branch | Δ | rounds |
|---|---|---|---|---|
| `yolo/quant` | 401 us | 303 us | -24.4% | 3 |
| `yolo/f32` | 2.1 ms | 829 us | -60.5% | 3 |
| `quant/decode_boxes` | 447 us | 260 us | -41.8% | 3 |
| `quant/decode_boxes_multilabel` | 601 us | 170 us | -71.7% | 3 |
| `quant/decode_boxes_multilabel_val` | 702 us | 278 us | -60.4% | 3 |
| `quant/nms` | 20 us | 14 us | -30.0% | 3 |
| `dequantize/i8` | 3.3 ms | 3.3 ms | +0.4% | 3 |
| `dequantize/i8_chunked` | 3.9 ms | 3.9 ms | -0.4% | 3 |
| `dequantize/i16` | 3.4 ms | 3.4 ms | -0.2% | 3 |
| `dequantize/i16_chunked` | 3.8 ms | 3.8 ms | +0.1% | 3 |
| `f32/decode_boxes` | 6.2 ms | 6.4 ms | +1.9% | 29 |
| `f32/nms` | 22 us | 16 us | -27.3% | 29 |
| `modelpack/u8` | 50 us | 44 us | -12.0% | 9 |
| `modelpack/split_u8` | 290 us | 123 us | -57.6% | 9 |
| `masks/f32` | 4.7 ms | 1.6 ms | -66.8% | 3 |
| `masks/i8` | 2.4 ms | 665 us | -72.2% | 3 |
| `semantic/f32_nchw/accurate` | 14.0 ms | 7.4 ms | -47.4% | 3 |
| `semantic/f32_nchw/fast` | 5.6 ms | 3.2 ms | -43.0% | 3 |
| `semantic/i8_nchw/accurate` | 8.8 ms | 4.5 ms | -48.3% | 3 |
| `semantic/i8_nchw/fast` | 3.9 ms | 1.2 ms | -69.3% | 3 |
| `semantic/u8_nhwc/accurate` | 7.2 ms | 3.5 ms | -51.2% | 3 |
| `semantic/u8_nhwc/fast` | 3.3 ms | 1.9 ms | -43.6% | 3 |
| `semantic/f32_nchw/accurate_confidence` | 28.4 ms | 13.6 ms | -52.2% | 3 |
| `per_scale/dfl_i8_to_f32` | 10.1 ms | 9.6 ms | -5.4% | 3 |
| `per_scale/dfl_i8_to_f16` | 57.7 ms | 10.4 ms | -82.1% | 3 |
| `per_scale/ltrb_i8_to_f32` | 10.1 ms | 8.6 ms | -14.8% | 3 |
| `per_scale/960x544/dense` | 604 us | 593 us | -1.8% | 3 |
| `per_scale/960x544/prefilter` | 41 us | 39 us | -4.9% | 3 |
| `per_scale/960x544/decode` | 62 us | 56 us | -9.7% | 3 |
| `per_scale/640x640/dense` | 2.0 ms | 2.0 ms | +0.0% | 3 |
| `per_scale/640x640/prefilter` | 250 us | 212 us | -15.2% | 3 |
| `per_scale/640x640/decode` | 290 us | 250 us | -13.8% | 3 |
| `per_scale/dfl_kernel/Softmax` | 23.0 ms | 23.0 ms | +0.0% | 3 |
| `per_scale/dfl_kernel/Lut` | 7.2 ms | 7.2 ms | -0.0% | 3 |
| `per_scale/dfl_kernel/LutNeon` | 1.0 ms | 1.0 ms | -1.7% | 3 |

</details>

<details><summary>imx8mp-evk (A53): main and branch medians</summary>

| Case | main | branch | Δ | rounds |
|---|---|---|---|---|
| `yolo/quant` | 423 us | 284 us | -32.9% | 3 |
| `yolo/f32` | 2.1 ms | 757 us | -64.3% | 3 |
| `quant/decode_boxes` | 472 us | 264 us | -44.1% | 3 |
| `quant/decode_boxes_multilabel` | 599 us | 186 us | -68.9% | 3 |
| `quant/decode_boxes_multilabel_val` | 705 us | 286 us | -59.4% | 3 |
| `quant/nms` | 20 us | 14 us | -30.0% | 3 |
| `dequantize/i8` | 3.4 ms | 3.3 ms | -1.6% | 3 |
| `dequantize/i8_chunked` | 3.9 ms | 3.9 ms | +0.3% | 3 |
| `dequantize/i16` | 3.5 ms | 3.5 ms | -0.4% | 3 |
| `dequantize/i16_chunked` | 3.8 ms | 3.8 ms | -0.0% | 3 |
| `f32/decode_boxes` | 6.9 ms | 6.5 ms | -6.4% | 3 |
| `f32/nms` | 22 us | 15 us | -31.8% | 3 |
| `modelpack/u8` | 49 us | 44 us | -10.2% | 9 |
| `modelpack/split_u8` | 290 us | 111 us | -61.7% | 9 |
| `masks/f32` | 4.6 ms | 1.6 ms | -66.3% | 3 |
| `masks/i8` | 3.7 ms | 685 us | -81.4% | 3 |
| `semantic/f32_nchw/accurate` | 14.1 ms | 7.4 ms | -47.6% | 3 |
| `semantic/f32_nchw/fast` | 5.7 ms | 3.2 ms | -43.6% | 3 |
| `semantic/i8_nchw/accurate` | 8.8 ms | 4.6 ms | -48.3% | 3 |
| `semantic/i8_nchw/fast` | 3.9 ms | 1.2 ms | -69.2% | 3 |
| `semantic/u8_nhwc/accurate` | 7.3 ms | 3.6 ms | -50.8% | 3 |
| `semantic/u8_nhwc/fast` | 3.3 ms | 1.9 ms | -43.6% | 3 |
| `semantic/f32_nchw/accurate_confidence` | 28.6 ms | 13.7 ms | -52.2% | 3 |
| `per_scale/dfl_i8_to_f32` | 10.2 ms | 9.6 ms | -5.8% | 3 |
| `per_scale/dfl_i8_to_f16` | 57.7 ms | 10.4 ms | -81.9% | 3 |
| `per_scale/ltrb_i8_to_f32` | 10.1 ms | 8.6 ms | -14.3% | 3 |
| `per_scale/960x544/dense` | 597 us | 586 us | -1.8% | 3 |
| `per_scale/960x544/prefilter` | 41 us | 39 us | -4.9% | 3 |
| `per_scale/960x544/decode` | 62 us | 56 us | -9.7% | 3 |
| `per_scale/640x640/dense` | 2.0 ms | 2.0 ms | -0.2% | 3 |
| `per_scale/640x640/prefilter` | 257 us | 211 us | -17.9% | 3 |
| `per_scale/640x640/decode` | 295 us | 254 us | -13.9% | 3 |
| `per_scale/dfl_kernel/Softmax` | 23.0 ms | 23.0 ms | +0.1% | 3 |
| `per_scale/dfl_kernel/Lut` | 7.2 ms | 7.2 ms | +0.4% | 3 |
| `per_scale/dfl_kernel/LutNeon` | 1.0 ms | 1.0 ms | -2.0% | 3 |

</details>

<details><summary>imx95-frdm (A55): main and branch medians</summary>

| Case | main | branch | Δ | rounds |
|---|---|---|---|---|
| `yolo/quant` | 403 us | 233 us | -42.2% | 3 |
| `yolo/f32` | 2.0 ms | 590 us | -70.4% | 3 |
| `quant/decode_boxes` | 392 us | 198 us | -49.5% | 3 |
| `quant/decode_boxes_multilabel` | 379 us | 186 us | -50.9% | 3 |
| `quant/decode_boxes_multilabel_val` | 519 us | 296 us | -43.0% | 3 |
| `quant/nms` | 19 us | 13 us | -31.6% | 3 |
| `dequantize/i8` | 2.7 ms | 2.8 ms | +0.9% | 3 |
| `dequantize/i8_chunked` | 3.1 ms | 3.1 ms | +0.2% | 3 |
| `dequantize/i16` | 2.6 ms | 2.6 ms | +0.2% | 3 |
| `dequantize/i16_chunked` | 3.0 ms | 3.0 ms | +0.3% | 3 |
| `f32/decode_boxes` | 4.6 ms | 4.7 ms | +2.0% | 9 |
| `f32/nms` | 21 us | 14 us | -33.3% | 9 |
| `modelpack/u8` | 61 us | 51 us | -16.4% | 3 |
| `modelpack/split_u8` | 280 us | 140 us | -50.0% | 3 |
| `masks/f32` | 4.3 ms | 1.7 ms | -61.5% | 3 |
| `masks/i8` | 2.6 ms | 667 us | -74.5% | 3 |
| `semantic/f32_nchw/accurate` | 16.4 ms | 7.1 ms | -56.9% | 3 |
| `semantic/f32_nchw/fast` | 6.1 ms | 3.7 ms | -40.1% | 3 |
| `semantic/i8_nchw/accurate` | 8.1 ms | 3.7 ms | -54.2% | 3 |
| `semantic/i8_nchw/fast` | 3.5 ms | 1.3 ms | -63.7% | 3 |
| `semantic/u8_nhwc/accurate` | 5.2 ms | 2.7 ms | -48.4% | 3 |
| `semantic/u8_nhwc/fast` | 2.5 ms | 1.5 ms | -41.7% | 3 |
| `semantic/f32_nchw/accurate_confidence` | 28.5 ms | 13.1 ms | -54.0% | 3 |
| `per_scale/dfl_i8_to_f32` | 8.3 ms | 7.7 ms | -7.8% | 3 |
| `per_scale/dfl_i8_to_f16` | 45.6 ms | 7.5 ms | -83.6% | 3 |
| `per_scale/ltrb_i8_to_f32` | 8.1 ms | 6.8 ms | -15.9% | 3 |
| `per_scale/960x544/dense` | 471 us | 441 us | -6.4% | 3 |
| `per_scale/960x544/prefilter` | 37 us | 35 us | -5.4% | 3 |
| `per_scale/960x544/decode` | 58 us | 54 us | -6.9% | 3 |
| `per_scale/640x640/dense` | 1.2 ms | 1.2 ms | -0.6% | 3 |
| `per_scale/640x640/prefilter` | 230 us | 182 us | -20.9% | 3 |
| `per_scale/640x640/decode` | 273 us | 227 us | -16.8% | 3 |
| `per_scale/dfl_kernel/Softmax` | 20.7 ms | 20.7 ms | -0.1% | 3 |
| `per_scale/dfl_kernel/Lut` | 6.8 ms | 6.9 ms | +0.4% | 3 |
| `per_scale/dfl_kernel/LutNeon` | 958 us | 949 us | -0.9% | 3 |
| `per_scale/dfl_kernel/NeonFusedFp16` | 6.2 ms | 6.3 ms | +1.5% | 3 |

</details>

<details><summary>imx95-evk (A55): main and branch medians</summary>

| Case | main | branch | Δ | rounds |
|---|---|---|---|---|
| `yolo/quant` | 401 us | 219 us | -45.4% | 3 |
| `yolo/f32` | 1.8 ms | 511 us | -72.1% | 3 |
| `quant/decode_boxes` | 389 us | 184 us | -52.7% | 3 |
| `quant/decode_boxes_multilabel` | 382 us | 183 us | -52.1% | 3 |
| `quant/decode_boxes_multilabel_val` | 506 us | 287 us | -43.3% | 3 |
| `quant/nms` | 19 us | 13 us | -31.6% | 3 |
| `dequantize/i8` | 2.6 ms | 2.6 ms | -0.3% | 3 |
| `dequantize/i8_chunked` | 2.9 ms | 2.9 ms | +0.5% | 3 |
| `dequantize/i16` | 2.4 ms | 2.4 ms | +0.2% | 3 |
| `dequantize/i16_chunked` | 2.8 ms | 2.8 ms | +1.7% | 3 |
| `f32/decode_boxes` | 4.0 ms | 4.0 ms | -0.0% | 3 |
| `f32/nms` | 20 us | 14 us | -30.0% | 3 |
| `modelpack/u8` | 48 us | 48 us | +0.0% | 3 |
| `modelpack/split_u8` | 279 us | 109 us | -60.9% | 3 |
| `masks/f32` | 4.0 ms | 1.5 ms | -63.3% | 3 |
| `masks/i8` | 2.5 ms | 600 us | -75.9% | 3 |
| `semantic/f32_nchw/accurate` | 14.3 ms | 6.4 ms | -54.9% | 3 |
| `semantic/f32_nchw/fast` | 5.5 ms | 3.3 ms | -40.1% | 3 |
| `semantic/i8_nchw/accurate` | 7.6 ms | 3.5 ms | -53.6% | 3 |
| `semantic/i8_nchw/fast` | 3.4 ms | 1.2 ms | -64.5% | 3 |
| `semantic/u8_nhwc/accurate` | 5.1 ms | 2.5 ms | -50.3% | 3 |
| `semantic/u8_nhwc/fast` | 2.5 ms | 1.4 ms | -45.3% | 3 |
| `semantic/f32_nchw/accurate_confidence` | 25.9 ms | 12.0 ms | -53.6% | 3 |
| `per_scale/dfl_i8_to_f32` | 8.2 ms | 7.5 ms | -7.9% | 3 |
| `per_scale/dfl_i8_to_f16` | 45.7 ms | 7.2 ms | -84.1% | 3 |
| `per_scale/ltrb_i8_to_f32` | 7.9 ms | 6.5 ms | -18.4% | 3 |
| `per_scale/960x544/dense` | 442 us | 434 us | -1.8% | 9 |
| `per_scale/960x544/prefilter` | 37 us | 35 us | -5.4% | 9 |
| `per_scale/960x544/decode` | 58 us | 53 us | -8.6% | 9 |
| `per_scale/640x640/dense` | 1.1 ms | 1.1 ms | -1.0% | 9 |
| `per_scale/640x640/prefilter` | 225 us | 179 us | -20.4% | 9 |
| `per_scale/640x640/decode` | 267 us | 221 us | -17.2% | 9 |
| `per_scale/dfl_kernel/Softmax` | 20.7 ms | 20.7 ms | +0.1% | 3 |
| `per_scale/dfl_kernel/Lut` | 6.8 ms | 6.9 ms | +0.8% | 3 |
| `per_scale/dfl_kernel/LutNeon` | 973 us | 984 us | +1.1% | 3 |
| `per_scale/dfl_kernel/NeonFusedFp16` | 6.2 ms | 6.3 ms | +1.5% | 3 |

</details>

<details><summary>rpi5-hailo (A76): main and branch medians</summary>

| Case | main | branch | Δ | rounds |
|---|---|---|---|---|
| `yolo/quant` | 98 us | 35 us | -64.3% | 5 |
| `yolo/f32` | 488 us | 294 us | -39.8% | 5 |
| `quant/decode_boxes` | 87 us | 33 us | -62.1% | 5 |
| `quant/decode_boxes_multilabel` | 187 us | 43 us | -77.0% | 5 |
| `quant/decode_boxes_multilabel_val` | 221 us | 75 us | -66.1% | 5 |
| `quant/nms` | 4.0 us | 3.0 us | -25.0% | 5 |
| `dequantize/i8` | 1.3 ms | 1.3 ms | -2.1% | 5 |
| `dequantize/i8_chunked` | 2.1 ms | 2.1 ms | -0.0% | 5 |
| `dequantize/i16` | 1.1 ms | 1.1 ms | +0.4% | 5 |
| `dequantize/i16_chunked` | 1.3 ms | 1.3 ms | +0.0% | 5 |
| `f32/decode_boxes` | 2.4 ms | 2.4 ms | +0.7% | 5 |
| `f32/nms` | 5.0 us | 4.0 us | -20.0% | 5 |
| `modelpack/u8` | 15 us | 13 us | -13.3% | 5 |
| `modelpack/split_u8` | 60 us | 33 us | -45.0% | 5 |
| `masks/f32` | 1.3 ms | 570 us | -55.0% | 5 |
| `masks/i8` | 685 us | 94 us | -86.3% | 5 |
| `semantic/f32_nchw/accurate` | 3.9 ms | 3.9 ms | +0.4% | 9 |
| `semantic/f32_nchw/fast` | 1.8 ms | 1.6 ms | -10.9% | 9 |
| `semantic/i8_nchw/accurate` | 2.2 ms | 1.1 ms | -47.4% | 9 |
| `semantic/i8_nchw/fast` | 1.1 ms | 373 us | -65.7% | 9 |
| `semantic/u8_nhwc/accurate` | 1.9 ms | 742 us | -61.8% | 9 |
| `semantic/u8_nhwc/fast` | 1.2 ms | 331 us | -72.9% | 9 |
| `semantic/f32_nchw/accurate_confidence` | 7.0 ms | 6.0 ms | -13.4% | 9 |
| `per_scale/dfl_i8_to_f32` | 3.3 ms | 3.1 ms | -4.2% | 5 |
| `per_scale/dfl_i8_to_f16` | 11.3 ms | 3.1 ms | -72.9% | 5 |
| `per_scale/ltrb_i8_to_f32` | 3.1 ms | 2.8 ms | -9.4% | 5 |
| `per_scale/960x544/dense` | 153 us | 147 us | -3.9% | 5 |
| `per_scale/960x544/prefilter` | 10 us | 9.0 us | -10.0% | 5 |
| `per_scale/960x544/decode` | 15 us | 13 us | -13.3% | 5 |
| `per_scale/640x640/dense` | 569 us | 565 us | -0.7% | 5 |
| `per_scale/640x640/prefilter` | 48 us | 35 us | -27.1% | 5 |
| `per_scale/640x640/decode` | 57 us | 39 us | -31.6% | 5 |
| `per_scale/dfl_kernel/Softmax` | 5.2 ms | 5.1 ms | -0.6% | 5 |
| `per_scale/dfl_kernel/Lut` | 1.9 ms | 1.9 ms | -0.1% | 5 |
| `per_scale/dfl_kernel/LutNeon` | 315 us | 303 us | -3.8% | 5 |
| `per_scale/dfl_kernel/NeonFusedFp16` | 1.9 ms | 2.0 ms | +2.2% | 5 |

</details>

<details><summary>jetson-orin-nano (A78AE): main and branch medians</summary>

| Case | main | branch | Δ | rounds |
|---|---|---|---|---|
| `yolo/quant` | 84 us | 37 us | -56.0% | 3 |
| `yolo/f32` | 336 us | 85 us | -74.7% | 3 |
| `quant/decode_boxes` | 83 us | 37 us | -55.4% | 3 |
| `quant/decode_boxes_multilabel` | 98 us | 57 us | -41.8% | 3 |
| `quant/decode_boxes_multilabel_val` | 136 us | 90 us | -33.8% | 3 |
| `quant/nms` | 5.0 us | 4.0 us | -20.0% | 3 |
| `dequantize/i8` | 1.6 ms | 1.6 ms | -0.7% | 3 |
| `dequantize/i8_chunked` | 1.7 ms | 1.7 ms | -0.1% | 3 |
| `dequantize/i16` | 1.2 ms | 1.1 ms | -1.0% | 3 |
| `dequantize/i16_chunked` | 1.6 ms | 1.6 ms | -0.7% | 3 |
| `f32/decode_boxes` | 1.0 ms | 1.1 ms | +3.1% | 9 |
| `f32/nms` | 6.0 us | 4.0 us | -33.3% | 9 |
| `modelpack/u8` | 64 us | 18 us | -71.9% | 3 |
| `modelpack/split_u8` | 66 us | 39 us | -40.9% | 3 |
| `masks/f32` | 823 us | 226 us | -72.5% | 3 |
| `masks/i8` | 558 us | 123 us | -78.0% | 3 |
| `semantic/f32_nchw/accurate` | 2.8 ms | 1.6 ms | -41.7% | 3 |
| `semantic/f32_nchw/fast` | 1.6 ms | 703 us | -56.7% | 3 |
| `semantic/i8_nchw/accurate` | 1.4 ms | 624 us | -56.5% | 3 |
| `semantic/i8_nchw/fast` | 828 us | 190 us | -77.1% | 3 |
| `semantic/u8_nhwc/accurate` | 1.7 ms | 530 us | -69.2% | 3 |
| `semantic/u8_nhwc/fast` | 1.2 ms | 252 us | -78.7% | 3 |
| `semantic/f32_nchw/accurate_confidence` | 5.4 ms | 3.4 ms | -36.2% | 3 |
| `per_scale/dfl_i8_to_f32` | 3.5 ms | 3.2 ms | -9.0% | 3 |
| `per_scale/dfl_i8_to_f16` | 11.2 ms | 2.9 ms | -74.4% | 3 |
| `per_scale/ltrb_i8_to_f32` | 3.4 ms | 2.9 ms | -15.3% | 3 |
| `per_scale/960x544/dense` | 130 us | 126 us | -3.1% | 3 |
| `per_scale/960x544/prefilter` | 11 us | 10 us | -9.1% | 3 |
| `per_scale/960x544/decode` | 17 us | 14 us | -17.6% | 3 |
| `per_scale/640x640/dense` | 508 us | 505 us | -0.6% | 3 |
| `per_scale/640x640/prefilter` | 56 us | 46 us | -17.9% | 3 |
| `per_scale/640x640/decode` | 66 us | 52 us | -21.2% | 3 |
| `per_scale/dfl_kernel/Softmax` | 4.9 ms | 4.9 ms | +0.9% | 3 |
| `per_scale/dfl_kernel/Lut` | 2.4 ms | 2.4 ms | +0.1% | 3 |
| `per_scale/dfl_kernel/LutNeon` | 370 us | 352 us | -4.9% | 3 |
| `per_scale/dfl_kernel/NeonFusedFp16` | 2.2 ms | 2.2 ms | -0.3% | 3 |

</details>

<details><summary>iq9075-evk (A78C): main and branch medians</summary>

| Case | main | branch | Δ | rounds |
|---|---|---|---|---|
| `yolo/quant` | 81 us | 40 us | -50.6% | 3 |
| `yolo/f32` | 222 us | 104 us | -53.2% | 3 |
| `quant/decode_boxes` | 60 us | 32 us | -46.7% | 3 |
| `quant/decode_boxes_multilabel` | 68 us | 65 us | -4.4% | 3 |
| `quant/decode_boxes_multilabel_val` | 111 us | 91 us | -18.0% | 3 |
| `quant/nms` | 4.0 us | 3.0 us | -25.0% | 3 |
| `dequantize/i8` | 1.1 ms | 1.2 ms | +0.9% | 3 |
| `dequantize/i8_chunked` | 1.2 ms | 1.2 ms | +0.4% | 3 |
| `dequantize/i16` | 846 us | 837 us | -1.1% | 3 |
| `dequantize/i16_chunked` | 1.2 ms | 1.2 ms | +0.3% | 3 |
| `f32/decode_boxes` | 1.1 ms | 1.2 ms | +10.0% | 9 |
| `f32/nms` | 5.0 us | 3.0 us | -40.0% | 9 |
| `modelpack/u8` | 35 us | 19 us | -45.7% | 3 |
| `modelpack/split_u8` | 60 us | 28 us | -53.3% | 3 |
| `masks/f32` | 2.8 ms | 451 us | -83.7% | 3 |
| `masks/i8` | 656 us | 422 us | -35.7% | 3 |
| `semantic/f32_nchw/accurate` | 2.0 ms | 1.7 ms | -16.3% | 3 |
| `semantic/f32_nchw/fast` | 795 us | 807 us | +1.5% | 3 |
| `semantic/i8_nchw/accurate` | 1.2 ms | 611 us | -49.2% | 3 |
| `semantic/i8_nchw/fast` | 468 us | 177 us | -62.2% | 3 |
| `semantic/u8_nhwc/accurate` | 1.1 ms | 384 us | -65.7% | 3 |
| `semantic/u8_nhwc/fast` | 610 us | 151 us | -75.2% | 3 |
| `semantic/f32_nchw/accurate_confidence` | 2.9 ms | 2.2 ms | -24.9% | 3 |
| `per_scale/dfl_i8_to_f32` | 5.5 ms | 5.3 ms | -2.5% | 9 |
| `per_scale/dfl_i8_to_f16` | 10.1 ms | 4.8 ms | -51.8% | 9 |
| `per_scale/ltrb_i8_to_f32` | 4.5 ms | 5.2 ms | +14.8% | 9 |
| `per_scale/960x544/dense` | 109 us | 107 us | -1.8% | 21 |
| `per_scale/960x544/prefilter` | 8.0 us | 7.0 us | -12.5% | 21 |
| `per_scale/960x544/decode` | 12 us | 10 us | -16.7% | 21 |
| `per_scale/640x640/dense` | 734 us | 995 us | +35.6% | 21 |
| `per_scale/640x640/prefilter` | 51 us | 58 us | +13.7% | 21 |
| `per_scale/640x640/decode` | 66 us | 62 us | -6.1% | 21 |
| `per_scale/dfl_kernel/Softmax` | 3.6 ms | 3.7 ms | +1.0% | 3 |
| `per_scale/dfl_kernel/Lut` | 1.8 ms | 1.8 ms | +0.0% | 3 |
| `per_scale/dfl_kernel/LutNeon` | 271 us | 257 us | -5.2% | 3 |
| `per_scale/dfl_kernel/NeonFusedFp16` | 1.6 ms | 1.6 ms | -0.3% | 3 |

</details>

<details><summary>x86-desktop (x86-64): main and branch medians</summary>

| Case | main | branch | Δ | rounds |
|---|---|---|---|---|
| `yolo/quant` | 287 us | 281 us | -2.1% | 5 |
| `yolo/f32` | 71 us | 58 us | -18.3% | 5 |
| `quant/decode_boxes` | 280 us | 271 us | -3.2% | 5 |
| `quant/decode_boxes_multilabel` | 26 us | 26 us | +0.0% | 5 |
| `quant/decode_boxes_multilabel_val` | 50 us | 50 us | +0.0% | 5 |
| `quant/nms` | 2.0 us | 2.0 us | +0.0% | 5 |
| `dequantize/i8` | 591 us | 591 us | +0.0% | 5 |
| `dequantize/i8_chunked` | 588 us | 575 us | -2.2% | 5 |
| `dequantize/i16` | 592 us | 591 us | -0.2% | 5 |
| `dequantize/i16_chunked` | 580 us | 579 us | -0.2% | 5 |
| `f32/decode_boxes` | 478 us | 482 us | +0.8% | 5 |
| `f32/nms` | 2.0 us | 2.0 us | +0.0% | 5 |
| `modelpack/u8` | 20 us | 8.0 us | -60.0% | 5 |
| `modelpack/split_u8` | 33 us | 31 us | -6.1% | 5 |
| `masks/f32` | 466 us | 400 us | -14.2% | 5 |
| `masks/i8` | 462 us | 406 us | -12.1% | 5 |
| `semantic/f32_nchw/accurate` | 495 us | 500 us | +1.0% | 5 |
| `semantic/f32_nchw/fast` | 224 us | 225 us | +0.4% | 5 |
| `semantic/i8_nchw/accurate` | 415 us | 403 us | -2.9% | 5 |
| `semantic/i8_nchw/fast` | 177 us | 176 us | -0.6% | 5 |
| `semantic/u8_nhwc/accurate` | 529 us | 523 us | -1.1% | 5 |
| `semantic/u8_nhwc/fast` | 296 us | 296 us | +0.0% | 5 |
| `semantic/f32_nchw/accurate_confidence` | 1.5 ms | 1.5 ms | +0.2% | 5 |
| `per_scale/dfl_i8_to_f32` | 3.8 ms | 3.7 ms | -2.8% | 5 |
| `per_scale/dfl_i8_to_f16` | 4.5 ms | 4.7 ms | +4.5% | 5 |
| `per_scale/ltrb_i8_to_f32` | 3.3 ms | 3.2 ms | -2.4% | 5 |
| `per_scale/960x544/dense` | 136 us | 136 us | +0.0% | 5 |
| `per_scale/960x544/prefilter` | 11 us | 11 us | +0.0% | 5 |
| `per_scale/960x544/decode` | 13 us | 13 us | +0.0% | 5 |
| `per_scale/640x640/dense` | 525 us | 526 us | +0.2% | 5 |
| `per_scale/640x640/prefilter` | 56 us | 55 us | -1.8% | 5 |
| `per_scale/640x640/decode` | 56 us | 55 us | -1.8% | 5 |
| `per_scale/dfl_kernel/Softmax` | 1.8 ms | 1.8 ms | -0.2% | 5 |
| `per_scale/dfl_kernel/Lut` | 604 us | 590 us | -2.3% | 5 |

</details>

**`edgefirst-kernels`: best NEON tier vs the scalar tier, same binary:**

| Kernel case | imx8mp-frdm (A53) | imx8mp-evk (A53) | imx95-frdm (A55) | imx95-evk (A55) | rpi5-hailo (A76) | jetson-orin-nano (A78AE) | iq9075-evk (A78C) |
|---|---|---|---|---|---|---|---|
| `softmax_i8/1x2x400x400/contiguous` | 7.1× | 7.1× | 7.3× | 7.3× | 5.5× | 4.8× | 4.9× |
| `softmax_i8/1x2x1008x1008/contiguous` | 7.5× | 7.7× | 7.9× | 7.9× | 5.8× | 5.3× | 5.3× |
| `softmax_i8/1x2x1008x1008/threads2` | 7.0× | 6.7× | 7.0× | 7.1× | 5.6× | 5.0× | 5.1× |
| `softmax_i16/1x2x400x400/contiguous` | 3.6× | 3.6× | 3.8× | 3.8× | 3.0× | 2.4× | 2.4× |
| `softmax_i16/1x2x1008x1008/contiguous` | 3.6× | 3.6× | 3.8× | 3.8× | 3.1× | 2.3× | 2.3× |
| `sigmoid/1x80x8400/i8_i8` | 2.3× | 2.3× | 1.7× | 1.7× | 2.0× | 1.9× | 1.9× |
| `sigmoid/1x10x21168/i8_f32` | 5.3× | 5.3× | 6.2× | 6.2× | 4.2× | 3.4× | 3.5× |
| `sigmoid/1x80x8400/i16_i16_pot` | 7.5× | 7.4× | 7.7× | 7.7× | 8.3× | 9.4× | 9.4× |
| `sigmoid/1x80x8400/i16_i16_reference` | 3.7× | 3.7× | 3.6× | 3.6× | 2.7× | 3.0× | 3.0× |
| `sigmoid/1x80x8400/i16_f16` | 7.2× | 7.1× | 8.9× | 8.9× | 7.1× | 5.6× | 5.8× |
| `sigmoid/1x80x8400/i8_f16` | 6.6× | 6.6× | 8.8× | 8.8× | 6.8× | 5.2× | 5.5× |
| `sigmoid/1x80x8400/i8_u8` | 4.8× | 4.8× | 5.3× | 5.3× | 3.8× | 3.2× | 3.4× |
| `sigmoid/1x80x8400/f32_f32` | 6.2× | 6.2× | 6.7× | 6.7× | 5.1× | 4.3× | 4.5× |
| `sigmoid/1x80x8400/f32_f16` | 7.6× | 7.6× | 9.5× | 9.4× | 8.3× | 6.8× | 7.0× |
| `sigmoid/1x80x8400/f16_f16` | 8.3× | 8.3× | 14.1× | 14.1× | 12.1× | 10.0× | 10.4× |
| `sigmoid/1x80x8400/f16_f32` | 6.8× | 6.8× | 7.4× | 7.4× | 5.5× | 4.5× | 4.7× |
| `dfl_box/8400/i8_f32_anchor_major` | 7.0× | 6.9× | 7.0× | 7.0× | 6.2× | 6.9× | 7.0× |
| `dfl_box/8400/i8_f32_channel_major` | 2.9× | 2.9× | 2.7× | 2.8× | 2.6× | 3.0× | 3.0× |
| `dfl_box/8400/i8_f16_anchor_major` | 7.4× | 7.3× | 7.2× | 7.2× | 6.3× | 6.8× | 6.9× |
| `dfl_box/8400/i8_f16_channel_major` | 3.0× | 3.0× | 2.9× | 2.9× | 2.7× | 3.0× | 3.0× |
| `dfl_box/8400/i8_i8_anchor_major` | 6.9× | 7.0× | 6.8× | 6.7× | 6.0× | 6.7× | 6.7× |
| `dfl_box/8400/i8_i8_channel_major` | 2.9× | 2.9× | 2.8× | 2.9× | 2.6× | 3.0× | 3.0× |
| `dfl_box/21168/i8_f32_anchor_major` | 6.7× | 6.6× | 6.9× | 6.9× | 6.2× | 6.9× | 6.9× |
| `dfl_box/21168/i8_f32_channel_major` | 2.8× | 2.8× | 2.5× | 2.6× | 2.6× | 3.0× | 3.0× |
| `dfl_box/21168/i8_i8_anchor_major` | 6.7× | 6.6× | 6.7× | 6.7× | 6.0× | 6.7× | 6.6× |
| `dfl_box/21168/i8_i8_channel_major` | 2.8× | 2.8× | 2.5× | 2.6× | 2.6× | 3.0× | 3.0× |
| `dfl_box/8400/i16_f32_anchor_major` | 2.3× | 2.3× | 3.3× | 3.3× | 2.8× | 2.2× | 2.3× |
| `dfl_box/8400/f32_f32_anchor_major` | 2.3× | 2.3× | 2.6× | 2.6× | 2.5× | 2.0× | 2.0× |
| `dfl_box/8400/i16_f16_anchor_major` | 2.3× | 2.3× | 4.1× | 4.1× | 3.9× | 3.2× | 3.3× |
| `dfl_box/8400/f32_f16_anchor_major` | 2.3× | 2.4× | 4.3× | 4.3× | 4.0× | 3.3× | 3.3× |
| `dfl/8400/reg_max_8/i8_f32` | 4.7× | 4.7× | 4.8× | 4.8× | 4.4× | 4.7× | 4.7× |
| `dfl/8400/reg_max_8/i8_f16` | 5.0× | 5.0× | 4.8× | 4.9× | 4.4× | 4.7× | 4.8× |
| `dist2bbox/21168/i8_f32_anchor_major` | 1.1× | 1.1× | 1.1× | 1.1× | 1.0× | 1.0× | 1.0× |
| `dist2bbox/21168/i8_f32_channel_major` | 1.1× | 1.0× | 1.0× | 1.0× | 1.0× | 1.0× | 1.0× |
| `dist2bbox/21168/i8_i8_anchor_major` | 1.2× | 1.2× | 1.2× | 1.2× | 1.3× | 1.3× | 1.3× |
| `dist2bbox/21168/i8_i8_channel_major` | 1.1× | 1.1× | 1.1× | 1.1× | 1.2× | 1.2× | 1.2× |
| `dist2bbox/21168/f32_f32_anchor_major` | 2.2× | 2.2× | 1.8× | 1.7× | 1.4× | 1.5× | 1.4× |
| `dist2bbox/21168/f32_f16_anchor_major` | 6.3× | 6.1× | 4.9× | 4.9× | 5.7× | 4.2× | 4.2× |
| `dist2bbox/21168/i8_f16_anchor_major` | 7.4× | 7.2× | 4.3× | 4.2× | 4.0× | 2.8× | 2.8× |
| `mask/sigmoid_u8/160x160` | 4.0× | 4.0× | 4.4× | 4.4× | 2.7× | 2.1× | 2.4× |

- **FP16 arithmetic** pays off on f16 outputs. For example, on the Cortex-A55 `sigmoid` f16→f16 reads 2.46 ms on `neon_fp16` against 4.18 ms on `neon`, and `dfl_box` i16→f16 reads 5.2 ms against 8.0 ms. The Cortex-A53 has no FP16 arithmetic, so it runs these on `neon` with a narrowing pass.
- **`dist2bbox`** with 8-bit inputs and f32 or 8-bit outputs is memory-bound (1.0–1.3×). Its f16-output and f32-input variants gain 1.4–7.4×.

**Mask dot products (`neon` / `neon_dotprod`; the dot-product tier applies to the 8-bit kernel only):**

| Mask kernel (160×160 protos, 32 channels) | imx8mp-frdm (A53) | imx8mp-evk (A53) | imx95-frdm (A55) | imx95-evk (A55) | rpi5-hailo (A76) | jetson-orin-nano (A78AE) | iq9075-evk (A78C) |
|---|---|---|---|---|---|---|---|
| `mask/dot8_i8_i8/160x160x32/zm0` | 377 us | 381 us | 354 us / 254 us | 351 us / 252 us | 79 us / 43 us | 87 us / 40 us | 64 us / 30 us |
| `mask/dot8_i8_i8/160x160x32/zm20` | 380 us | 385 us | 357 us / 257 us | 355 us / 256 us | 80 us / 44 us | 89 us / 40 us | 65 us / 30 us |
| `mask/dot_wide_i16_i8/160x160x32` | 796 us | 799 us | 782 us | 780 us | 250 us | 296 us | 217 us |
| `mask/dot_f32_f32/160x160x32` | 1.7 ms | 1.3 ms | 2.2 ms | 1.8 ms | 181 us | 144 us | 112 us |
| `mask/dot_f32_f16/160x160x32` | 1.1 ms | 1.1 ms | 987 us | 982 us | 273 us | 285 us | 209 us |
| `mask/dot_f32_f16/hot4x160x32` | 1.0 ms | 1.0 ms | 956 us | 953 us | 269 us | 286 us | 209 us |
| `mask/dot_f32_f32/hot4x160x32` | 822 us | 820 us | 756 us | 747 us | 124 us | 129 us | 94 us |

<details><summary>imx8mp-frdm (A53): every kernels_benchmark cell, median of 3 runs</summary>

| Kernel case | scalar | neon | neon_fp16 | neon_dotprod | best NEON vs scalar |
|---|---|---|---|---|---|
| `softmax_i8/1x2x400x400/contiguous (TFLite loop)` | 6.6 ms | — | — | — | — |
| `softmax_i8/1x2x400x400/contiguous` | 6.5 ms | 912 us | — | — | 7.1× |
| `softmax_i8/1x2x1008x1008/contiguous (TFLite loop)` | 42.0 ms | — | — | — | — |
| `softmax_i8/1x2x1008x1008/contiguous` | 41.0 ms | 5.4 ms | — | — | 7.5× |
| `softmax_i8/1x2x1008x1008/threads2` | 21.3 ms | 3.1 ms | — | — | 7.0× |
| `softmax_i16/1x2x400x400/contiguous` | 9.6 ms | 2.7 ms | — | — | 3.6× |
| `softmax_i16/1x2x1008x1008/contiguous` | 60.4 ms | 16.9 ms | — | — | 3.6× |
| `sigmoid/1x80x8400/i8_i8` | 1.6 ms | 712 us | — | — | 2.3× |
| `sigmoid/1x10x21168/i8_f32` | 9.7 ms | 1.8 ms | — | — | 5.3× |
| `sigmoid/1x80x8400/i16_i16_pot` | 31.0 ms | 4.2 ms | — | — | 7.5× |
| `sigmoid/1x80x8400/i16_i16_reference` | 10.4 ms | 2.8 ms | — | — | 3.7× |
| `sigmoid/1x80x8400/i16_f16` | 40.9 ms | 5.7 ms | — | — | 7.2× |
| `sigmoid/1x80x8400/i8_f16` | 39.2 ms | 5.9 ms | — | — | 6.6× |
| `sigmoid/1x80x8400/i8_u8` | 31.4 ms | 6.5 ms | — | — | 4.8× |
| `sigmoid/1x80x8400/f32_f32` | 32.1 ms | 5.2 ms | — | — | 6.2× |
| `sigmoid/1x80x8400/f32_f16` | 39.8 ms | 5.3 ms | — | — | 7.6× |
| `sigmoid/1x80x8400/f16_f16` | 44.5 ms | 5.3 ms | — | — | 8.3× |
| `sigmoid/1x80x8400/f16_f32` | 36.4 ms | 5.4 ms | — | — | 6.8× |
| `nchw_to_nhwc/i16_80x8400` | 4.3 ms | | | | |
| `nchw_to_nhwc/u8_c3_640x640` | 760 us | | | | |
| `dfl_box/8400/i8_f32_anchor_major` | 7.5 ms | 1.1 ms | — | — | 7.0× |
| `dfl_box/8400/i8_f32_channel_major` | 9.8 ms | 3.4 ms | — | — | 2.9× |
| `dfl_box/8400/i8_f16_anchor_major` | 7.9 ms | 1.1 ms | — | — | 7.4× |
| `dfl_box/8400/i8_f16_channel_major` | 10.2 ms | 3.4 ms | — | — | 3.0× |
| `dfl_box/8400/i8_i8_anchor_major` | 7.5 ms | 1.1 ms | — | — | 6.9× |
| `dfl_box/8400/i8_i8_channel_major` | 9.8 ms | 3.4 ms | — | — | 2.9× |
| `dfl_box/21168/i8_f32_anchor_major` | 19.0 ms | 2.8 ms | — | — | 6.7× |
| `dfl_box/21168/i8_f32_channel_major` | 24.8 ms | 8.8 ms | — | — | 2.8× |
| `dfl_box/21168/i8_i8_anchor_major` | 19.5 ms | 2.9 ms | — | — | 6.7× |
| `dfl_box/21168/i8_i8_channel_major` | 24.8 ms | 8.9 ms | — | — | 2.8× |
| `dfl_box/8400/i16_f32_anchor_major` | 23.6 ms | 10.2 ms | — | — | 2.3× |
| `dfl_box/8400/f32_f32_anchor_major` | 23.5 ms | 10.2 ms | — | — | 2.3× |
| `dfl_box/8400/i16_f16_anchor_major` | 24.1 ms | 10.3 ms | — | — | 2.3× |
| `dfl_box/8400/f32_f16_anchor_major` | 23.9 ms | 10.2 ms | — | — | 2.3× |
| `dfl/8400/reg_max_8/i8_f32` | 4.1 ms | 877 us | — | — | 4.7× |
| `dfl/8400/reg_max_8/i8_f16` | 4.5 ms | 906 us | — | — | 5.0× |
| `dist2bbox/21168/i8_f32_anchor_major` | 265 us | 245 us | — | — | 1.1× |
| `dist2bbox/21168/i8_f32_channel_major` | 566 us | 536 us | — | — | 1.1× |
| `dist2bbox/21168/i8_i8_anchor_major` | 359 us | 307 us | — | — | 1.2× |
| `dist2bbox/21168/i8_i8_channel_major` | 620 us | 568 us | — | — | 1.1× |
| `dist2bbox/21168/f32_f32_anchor_major` | 371 us | 169 us | — | — | 2.2× |
| `dist2bbox/21168/f32_f16_anchor_major` | 1.6 ms | 253 us | — | — | 6.3× |
| `dist2bbox/21168/i8_f16_anchor_major` | 1.3 ms | 177 us | — | — | 7.4× |
| `mask/dot8_i8_i8/160x160x32/zm0` | — | 377 us | — | — | — |
| `mask/dot8_i8_i8/160x160x32/zm20` | — | 380 us | — | — | — |
| `mask/dot_wide_i16_i8/160x160x32` | — | 796 us | — | — | — |
| `mask/dot_f32_f32/160x160x32` | — | 1.7 ms | — | — | — |
| `mask/dot_f32_f16/160x160x32` | — | 1.1 ms | — | — | — |
| `mask/dot_f32_f16/hot4x160x32` | — | 1.0 ms | — | — | — |
| `mask/dot_f32_f32/hot4x160x32` | — | 822 us | — | — | — |
| `mask/sigmoid_u8/160x160` | 827 us | 208 us | — | — | 4.0× |

</details>

<details><summary>imx8mp-evk (A53): every kernels_benchmark cell, median of 3 runs</summary>

| Kernel case | scalar | neon | neon_fp16 | neon_dotprod | best NEON vs scalar |
|---|---|---|---|---|---|
| `softmax_i8/1x2x400x400/contiguous (TFLite loop)` | 6.6 ms | — | — | — | — |
| `softmax_i8/1x2x400x400/contiguous` | 6.5 ms | 909 us | — | — | 7.1× |
| `softmax_i8/1x2x1008x1008/contiguous (TFLite loop)` | 42.0 ms | — | — | — | — |
| `softmax_i8/1x2x1008x1008/contiguous` | 41.0 ms | 5.3 ms | — | — | 7.7× |
| `softmax_i8/1x2x1008x1008/threads2` | 21.1 ms | 3.1 ms | — | — | 6.7× |
| `softmax_i16/1x2x400x400/contiguous` | 9.6 ms | 2.7 ms | — | — | 3.6× |
| `softmax_i16/1x2x1008x1008/contiguous` | 60.4 ms | 16.8 ms | — | — | 3.6× |
| `sigmoid/1x80x8400/i8_i8` | 1.6 ms | 714 us | — | — | 2.3× |
| `sigmoid/1x10x21168/i8_f32` | 9.7 ms | 1.8 ms | — | — | 5.3× |
| `sigmoid/1x80x8400/i16_i16_pot` | 31.0 ms | 4.2 ms | — | — | 7.4× |
| `sigmoid/1x80x8400/i16_i16_reference` | 10.4 ms | 2.8 ms | — | — | 3.7× |
| `sigmoid/1x80x8400/i16_f16` | 40.9 ms | 5.7 ms | — | — | 7.1× |
| `sigmoid/1x80x8400/i8_f16` | 39.2 ms | 5.9 ms | — | — | 6.6× |
| `sigmoid/1x80x8400/i8_u8` | 31.4 ms | 6.5 ms | — | — | 4.8× |
| `sigmoid/1x80x8400/f32_f32` | 32.1 ms | 5.2 ms | — | — | 6.2× |
| `sigmoid/1x80x8400/f32_f16` | 39.8 ms | 5.3 ms | — | — | 7.6× |
| `sigmoid/1x80x8400/f16_f16` | 44.5 ms | 5.4 ms | — | — | 8.3× |
| `sigmoid/1x80x8400/f16_f32` | 36.4 ms | 5.4 ms | — | — | 6.8× |
| `nchw_to_nhwc/i16_80x8400` | 4.3 ms | | | | |
| `nchw_to_nhwc/u8_c3_640x640` | 753 us | | | | |
| `dfl_box/8400/i8_f32_anchor_major` | 7.5 ms | 1.1 ms | — | — | 6.9× |
| `dfl_box/8400/i8_f32_channel_major` | 9.8 ms | 3.4 ms | — | — | 2.9× |
| `dfl_box/8400/i8_f16_anchor_major` | 7.9 ms | 1.1 ms | — | — | 7.3× |
| `dfl_box/8400/i8_f16_channel_major` | 10.2 ms | 3.4 ms | — | — | 3.0× |
| `dfl_box/8400/i8_i8_anchor_major` | 7.6 ms | 1.1 ms | — | — | 7.0× |
| `dfl_box/8400/i8_i8_channel_major` | 9.8 ms | 3.4 ms | — | — | 2.9× |
| `dfl_box/21168/i8_f32_anchor_major` | 19.0 ms | 2.9 ms | — | — | 6.6× |
| `dfl_box/21168/i8_f32_channel_major` | 25.0 ms | 9.0 ms | — | — | 2.8× |
| `dfl_box/21168/i8_i8_anchor_major` | 19.3 ms | 2.9 ms | — | — | 6.6× |
| `dfl_box/21168/i8_i8_channel_major` | 25.0 ms | 9.0 ms | — | — | 2.8× |
| `dfl_box/8400/i16_f32_anchor_major` | 23.7 ms | 10.2 ms | — | — | 2.3× |
| `dfl_box/8400/f32_f32_anchor_major` | 23.6 ms | 10.2 ms | — | — | 2.3× |
| `dfl_box/8400/i16_f16_anchor_major` | 24.2 ms | 10.4 ms | — | — | 2.3× |
| `dfl_box/8400/f32_f16_anchor_major` | 24.1 ms | 10.2 ms | — | — | 2.4× |
| `dfl/8400/reg_max_8/i8_f32` | 4.1 ms | 881 us | — | — | 4.7× |
| `dfl/8400/reg_max_8/i8_f16` | 4.5 ms | 910 us | — | — | 5.0× |
| `dist2bbox/21168/i8_f32_anchor_major` | 280 us | 260 us | — | — | 1.1× |
| `dist2bbox/21168/i8_f32_channel_major` | 580 us | 559 us | — | — | 1.0× |
| `dist2bbox/21168/i8_i8_anchor_major` | 362 us | 308 us | — | — | 1.2× |
| `dist2bbox/21168/i8_i8_channel_major` | 628 us | 574 us | — | — | 1.1× |
| `dist2bbox/21168/f32_f32_anchor_major` | 385 us | 174 us | — | — | 2.2× |
| `dist2bbox/21168/f32_f16_anchor_major` | 1.6 ms | 267 us | — | — | 6.1× |
| `dist2bbox/21168/i8_f16_anchor_major` | 1.3 ms | 181 us | — | — | 7.2× |
| `mask/dot8_i8_i8/160x160x32/zm0` | — | 381 us | — | — | — |
| `mask/dot8_i8_i8/160x160x32/zm20` | — | 385 us | — | — | — |
| `mask/dot_wide_i16_i8/160x160x32` | — | 799 us | — | — | — |
| `mask/dot_f32_f32/160x160x32` | — | 1.3 ms | — | — | — |
| `mask/dot_f32_f16/160x160x32` | — | 1.1 ms | — | — | — |
| `mask/dot_f32_f16/hot4x160x32` | — | 1.0 ms | — | — | — |
| `mask/dot_f32_f32/hot4x160x32` | — | 820 us | — | — | — |
| `mask/sigmoid_u8/160x160` | 827 us | 208 us | — | — | 4.0× |

</details>

<details><summary>imx95-frdm (A55): every kernels_benchmark cell, median of 3 runs</summary>

| Kernel case | scalar | neon | neon_fp16 | neon_dotprod | best NEON vs scalar |
|---|---|---|---|---|---|
| `softmax_i8/1x2x400x400/contiguous (TFLite loop)` | 6.0 ms | — | — | — | — |
| `softmax_i8/1x2x400x400/contiguous` | 6.1 ms | 841 us | 841 us | 840 us | 7.3× |
| `softmax_i8/1x2x1008x1008/contiguous (TFLite loop)` | 37.9 ms | — | — | — | — |
| `softmax_i8/1x2x1008x1008/contiguous` | 38.6 ms | 4.9 ms | 4.9 ms | 4.9 ms | 7.9× |
| `softmax_i8/1x2x1008x1008/threads2` | 19.8 ms | 2.8 ms | 2.8 ms | 2.8 ms | 7.0× |
| `softmax_i16/1x2x400x400/contiguous` | 9.2 ms | 2.5 ms | 2.5 ms | 2.5 ms | 3.8× |
| `softmax_i16/1x2x1008x1008/contiguous` | 58.5 ms | 15.4 ms | 15.4 ms | 15.4 ms | 3.8× |
| `sigmoid/1x80x8400/i8_i8` | 1.2 ms | 691 us | 691 us | 691 us | 1.7× |
| `sigmoid/1x10x21168/i8_f32` | 8.6 ms | 1.4 ms | 1.4 ms | 1.4 ms | 6.2× |
| `sigmoid/1x80x8400/i16_i16_pot` | 30.7 ms | 4.0 ms | 4.0 ms | 4.0 ms | 7.7× |
| `sigmoid/1x80x8400/i16_i16_reference` | 9.9 ms | 2.7 ms | 2.7 ms | 2.8 ms | 3.6× |
| `sigmoid/1x80x8400/i16_f16` | 31.3 ms | 4.4 ms | 3.5 ms | 4.4 ms | 8.9× |
| `sigmoid/1x80x8400/i8_f16` | 31.1 ms | 4.7 ms | 3.5 ms | 4.7 ms | 8.8× |
| `sigmoid/1x80x8400/i8_u8` | 28.2 ms | 5.3 ms | 5.3 ms | 5.3 ms | 5.3× |
| `sigmoid/1x80x8400/f32_f32` | 27.8 ms | 4.1 ms | 4.1 ms | 4.1 ms | 6.7× |
| `sigmoid/1x80x8400/f32_f16` | 31.0 ms | 4.1 ms | 3.3 ms | 4.1 ms | 9.5× |
| `sigmoid/1x80x8400/f16_f16` | 34.6 ms | 4.2 ms | 2.5 ms | 4.2 ms | 14.1× |
| `sigmoid/1x80x8400/f16_f32` | 30.8 ms | 4.1 ms | 4.1 ms | 4.1 ms | 7.4× |
| `nchw_to_nhwc/i16_80x8400` | 4.5 ms | | | | |
| `nchw_to_nhwc/u8_c3_640x640` | 478 us | | | | |
| `dfl_box/8400/i8_f32_anchor_major` | 7.1 ms | 1.0 ms | 1.0 ms | 1.0 ms | 7.0× |
| `dfl_box/8400/i8_f32_channel_major` | 9.8 ms | 3.6 ms | 3.6 ms | 3.6 ms | 2.7× |
| `dfl_box/8400/i8_f16_anchor_major` | 7.3 ms | 1.0 ms | 1.0 ms | 1.0 ms | 7.2× |
| `dfl_box/8400/i8_f16_channel_major` | 9.9 ms | 3.5 ms | 3.5 ms | 3.4 ms | 2.9× |
| `dfl_box/8400/i8_i8_anchor_major` | 7.1 ms | 1.1 ms | 1.1 ms | 1.1 ms | 6.8× |
| `dfl_box/8400/i8_i8_channel_major` | 9.7 ms | 3.5 ms | 3.5 ms | 3.5 ms | 2.8× |
| `dfl_box/21168/i8_f32_anchor_major` | 17.8 ms | 2.6 ms | 2.6 ms | 2.6 ms | 6.9× |
| `dfl_box/21168/i8_f32_channel_major` | 25.3 ms | 10.0 ms | 10.0 ms | 10.0 ms | 2.5× |
| `dfl_box/21168/i8_i8_anchor_major` | 17.9 ms | 2.7 ms | 2.7 ms | 2.7 ms | 6.7× |
| `dfl_box/21168/i8_i8_channel_major` | 25.4 ms | 10.1 ms | 10.1 ms | 10.1 ms | 2.5× |
| `dfl_box/8400/i16_f32_anchor_major` | 21.2 ms | 8.0 ms | 6.4 ms | 8.0 ms | 3.3× |
| `dfl_box/8400/f32_f32_anchor_major` | 20.9 ms | 8.2 ms | 8.2 ms | 8.2 ms | 2.6× |
| `dfl_box/8400/i16_f16_anchor_major` | 21.4 ms | 8.1 ms | 5.2 ms | 8.1 ms | 4.1× |
| `dfl_box/8400/f32_f16_anchor_major` | 21.1 ms | 8.2 ms | 4.9 ms | 8.2 ms | 4.3× |
| `dfl/8400/reg_max_8/i8_f32` | 4.0 ms | 833 us | 833 us | 833 us | 4.8× |
| `dfl/8400/reg_max_8/i8_f16` | 4.2 ms | 863 us | 863 us | 863 us | 4.8× |
| `dist2bbox/21168/i8_f32_anchor_major` | 212 us | 187 us | 187 us | 187 us | 1.1× |
| `dist2bbox/21168/i8_f32_channel_major` | 456 us | 438 us | 437 us | 436 us | 1.0× |
| `dist2bbox/21168/i8_i8_anchor_major` | 344 us | 277 us | 277 us | 277 us | 1.2× |
| `dist2bbox/21168/i8_i8_channel_major` | 608 us | 541 us | 540 us | 542 us | 1.1× |
| `dist2bbox/21168/f32_f32_anchor_major` | 382 us | 219 us | 218 us | 219 us | 1.8× |
| `dist2bbox/21168/f32_f16_anchor_major` | 855 us | 178 us | 176 us | 177 us | 4.9× |
| `dist2bbox/21168/i8_f16_anchor_major` | 682 us | 160 us | 160 us | 160 us | 4.3× |
| `mask/dot8_i8_i8/160x160x32/zm0` | — | 354 us | — | 254 us | — |
| `mask/dot8_i8_i8/160x160x32/zm20` | — | 357 us | — | 257 us | — |
| `mask/dot_wide_i16_i8/160x160x32` | — | 782 us | — | — | — |
| `mask/dot_f32_f32/160x160x32` | — | 2.2 ms | — | — | — |
| `mask/dot_f32_f16/160x160x32` | — | 987 us | — | — | — |
| `mask/dot8_i8_i8/hot4x160x32/zm20` | — | — | — | 235 us | — |
| `mask/dot_f32_f16/hot4x160x32` | — | 956 us | — | — | — |
| `mask/dot_f32_f32/hot4x160x32` | — | 756 us | — | — | — |
| `mask/sigmoid_u8/160x160` | 760 us | 172 us | — | — | 4.4× |

</details>

<details><summary>imx95-evk (A55): every kernels_benchmark cell, median of 3 runs</summary>

| Kernel case | scalar | neon | neon_fp16 | neon_dotprod | best NEON vs scalar |
|---|---|---|---|---|---|
| `softmax_i8/1x2x400x400/contiguous (TFLite loop)` | 6.0 ms | — | — | — | — |
| `softmax_i8/1x2x400x400/contiguous` | 6.1 ms | 840 us | 840 us | 840 us | 7.3× |
| `softmax_i8/1x2x1008x1008/contiguous (TFLite loop)` | 37.9 ms | — | — | — | — |
| `softmax_i8/1x2x1008x1008/contiguous` | 38.6 ms | 4.9 ms | 4.9 ms | 4.9 ms | 7.9× |
| `softmax_i8/1x2x1008x1008/threads2` | 19.7 ms | 2.8 ms | 2.8 ms | 2.8 ms | 7.1× |
| `softmax_i16/1x2x400x400/contiguous` | 9.2 ms | 2.4 ms | 2.4 ms | 2.4 ms | 3.8× |
| `softmax_i16/1x2x1008x1008/contiguous` | 58.5 ms | 15.3 ms | 15.3 ms | 15.3 ms | 3.8× |
| `sigmoid/1x80x8400/i8_i8` | 1.2 ms | 689 us | 689 us | 689 us | 1.7× |
| `sigmoid/1x10x21168/i8_f32` | 8.6 ms | 1.4 ms | 1.4 ms | 1.4 ms | 6.2× |
| `sigmoid/1x80x8400/i16_i16_pot` | 30.7 ms | 4.0 ms | 4.0 ms | 4.0 ms | 7.7× |
| `sigmoid/1x80x8400/i16_i16_reference` | 9.9 ms | 2.8 ms | 2.8 ms | 2.8 ms | 3.6× |
| `sigmoid/1x80x8400/i16_f16` | 31.3 ms | 4.4 ms | 3.5 ms | 4.4 ms | 8.9× |
| `sigmoid/1x80x8400/i8_f16` | 31.1 ms | 4.7 ms | 3.5 ms | 4.7 ms | 8.8× |
| `sigmoid/1x80x8400/i8_u8` | 28.2 ms | 5.3 ms | 5.4 ms | 5.3 ms | 5.3× |
| `sigmoid/1x80x8400/f32_f32` | 27.6 ms | 4.1 ms | 4.1 ms | 4.1 ms | 6.7× |
| `sigmoid/1x80x8400/f32_f16` | 31.0 ms | 4.1 ms | 3.3 ms | 4.1 ms | 9.4× |
| `sigmoid/1x80x8400/f16_f16` | 34.6 ms | 4.2 ms | 2.5 ms | 4.2 ms | 14.1× |
| `sigmoid/1x80x8400/f16_f32` | 30.8 ms | 4.2 ms | 4.2 ms | 4.2 ms | 7.4× |
| `nchw_to_nhwc/i16_80x8400` | 3.9 ms | | | | |
| `nchw_to_nhwc/u8_c3_640x640` | 444 us | | | | |
| `dfl_box/8400/i8_f32_anchor_major` | 7.1 ms | 1.0 ms | 1.0 ms | 1.0 ms | 7.0× |
| `dfl_box/8400/i8_f32_channel_major` | 9.6 ms | 3.5 ms | 3.5 ms | 3.5 ms | 2.8× |
| `dfl_box/8400/i8_f16_anchor_major` | 7.3 ms | 1.1 ms | 1.0 ms | 1.0 ms | 7.2× |
| `dfl_box/8400/i8_f16_channel_major` | 9.8 ms | 3.4 ms | 3.4 ms | 3.4 ms | 2.9× |
| `dfl_box/8400/i8_i8_anchor_major` | 7.1 ms | 1.1 ms | 1.1 ms | 1.1 ms | 6.7× |
| `dfl_box/8400/i8_i8_channel_major` | 9.6 ms | 3.3 ms | 3.4 ms | 3.4 ms | 2.9× |
| `dfl_box/21168/i8_f32_anchor_major` | 17.7 ms | 2.6 ms | 2.6 ms | 2.5 ms | 6.9× |
| `dfl_box/21168/i8_f32_channel_major` | 24.8 ms | 9.6 ms | 9.6 ms | 9.6 ms | 2.6× |
| `dfl_box/21168/i8_i8_anchor_major` | 17.9 ms | 2.7 ms | 2.7 ms | 2.7 ms | 6.7× |
| `dfl_box/21168/i8_i8_channel_major` | 25.0 ms | 9.7 ms | 9.6 ms | 9.7 ms | 2.6× |
| `dfl_box/8400/i16_f32_anchor_major` | 21.2 ms | 8.0 ms | 6.4 ms | 8.0 ms | 3.3× |
| `dfl_box/8400/f32_f32_anchor_major` | 20.9 ms | 8.2 ms | 8.2 ms | 8.2 ms | 2.6× |
| `dfl_box/8400/i16_f16_anchor_major` | 21.4 ms | 8.0 ms | 5.2 ms | 8.0 ms | 4.1× |
| `dfl_box/8400/f32_f16_anchor_major` | 21.1 ms | 8.2 ms | 4.9 ms | 8.2 ms | 4.3× |
| `dfl/8400/reg_max_8/i8_f32` | 4.0 ms | 832 us | 832 us | 832 us | 4.8× |
| `dfl/8400/reg_max_8/i8_f16` | 4.2 ms | 862 us | 863 us | 863 us | 4.9× |
| `dist2bbox/21168/i8_f32_anchor_major` | 210 us | 186 us | 186 us | 186 us | 1.1× |
| `dist2bbox/21168/i8_f32_channel_major` | 455 us | 437 us | 434 us | 434 us | 1.0× |
| `dist2bbox/21168/i8_i8_anchor_major` | 346 us | 280 us | 280 us | 279 us | 1.2× |
| `dist2bbox/21168/i8_i8_channel_major` | 608 us | 539 us | 540 us | 540 us | 1.1× |
| `dist2bbox/21168/f32_f32_anchor_major` | 376 us | 223 us | 225 us | 225 us | 1.7× |
| `dist2bbox/21168/f32_f16_anchor_major` | 851 us | 173 us | 173 us | 172 us | 4.9× |
| `dist2bbox/21168/i8_f16_anchor_major` | 683 us | 161 us | 162 us | 161 us | 4.2× |
| `mask/dot8_i8_i8/160x160x32/zm0` | — | 351 us | — | 252 us | — |
| `mask/dot8_i8_i8/160x160x32/zm20` | — | 355 us | — | 256 us | — |
| `mask/dot_wide_i16_i8/160x160x32` | — | 780 us | — | — | — |
| `mask/dot_f32_f32/160x160x32` | — | 1.8 ms | — | — | — |
| `mask/dot_f32_f16/160x160x32` | — | 982 us | — | — | — |
| `mask/dot8_i8_i8/hot4x160x32/zm20` | — | — | — | 236 us | — |
| `mask/dot_f32_f16/hot4x160x32` | — | 953 us | — | — | — |
| `mask/dot_f32_f32/hot4x160x32` | — | 747 us | — | — | — |
| `mask/sigmoid_u8/160x160` | 760 us | 172 us | — | — | 4.4× |

</details>

<details><summary>rpi5-hailo (A76): every kernels_benchmark cell, median of 3 runs</summary>

| Kernel case | scalar | neon | neon_fp16 | neon_dotprod | best NEON vs scalar |
|---|---|---|---|---|---|
| `softmax_i8/1x2x400x400/contiguous (TFLite loop)` | 1.6 ms | — | — | — | — |
| `softmax_i8/1x2x400x400/contiguous` | 1.3 ms | 244 us | 244 us | 244 us | 5.5× |
| `softmax_i8/1x2x1008x1008/contiguous (TFLite loop)` | 7.6 ms | — | — | — | — |
| `softmax_i8/1x2x1008x1008/contiguous` | 8.3 ms | 1.4 ms | 1.4 ms | 1.4 ms | 5.8× |
| `softmax_i8/1x2x1008x1008/threads2` | 4.2 ms | 759 us | 756 us | 757 us | 5.6× |
| `softmax_i16/1x2x400x400/contiguous` | 2.9 ms | 944 us | 944 us | 944 us | 3.0× |
| `softmax_i16/1x2x1008x1008/contiguous` | 18.2 ms | 5.9 ms | 5.9 ms | 5.9 ms | 3.1× |
| `sigmoid/1x80x8400/i8_i8` | 442 us | 218 us | 218 us | 218 us | 2.0× |
| `sigmoid/1x10x21168/i8_f32` | 2.3 ms | 548 us | 548 us | 548 us | 4.2× |
| `sigmoid/1x80x8400/i16_i16_pot` | 15.3 ms | 1.9 ms | 1.9 ms | 1.9 ms | 8.3× |
| `sigmoid/1x80x8400/i16_i16_reference` | 4.2 ms | 1.5 ms | 1.5 ms | 1.5 ms | 2.7× |
| `sigmoid/1x80x8400/i16_f16` | 9.0 ms | 1.8 ms | 1.3 ms | 1.8 ms | 7.1× |
| `sigmoid/1x80x8400/i8_f16` | 8.6 ms | 1.8 ms | 1.3 ms | 1.8 ms | 6.8× |
| `sigmoid/1x80x8400/i8_u8` | 7.6 ms | 2.0 ms | 2.0 ms | 2.0 ms | 3.8× |
| `sigmoid/1x80x8400/f32_f32` | 7.5 ms | 1.5 ms | 1.5 ms | 1.5 ms | 5.1× |
| `sigmoid/1x80x8400/f32_f16` | 8.7 ms | 1.5 ms | 1.1 ms | 1.5 ms | 8.3× |
| `sigmoid/1x80x8400/f16_f16` | 10.1 ms | 1.6 ms | 832 us | 1.6 ms | 12.1× |
| `sigmoid/1x80x8400/f16_f32` | 8.7 ms | 1.6 ms | 1.6 ms | 1.6 ms | 5.5× |
| `nchw_to_nhwc/i16_80x8400` | 285 us | | | | |
| `nchw_to_nhwc/u8_c3_640x640` | 105 us | | | | |
| `dfl_box/8400/i8_f32_anchor_major` | 2.0 ms | 314 us | 314 us | 314 us | 6.2× |
| `dfl_box/8400/i8_f32_channel_major` | 2.7 ms | 1.0 ms | 1.0 ms | 1.0 ms | 2.6× |
| `dfl_box/8400/i8_f16_anchor_major` | 2.0 ms | 323 us | 334 us | 323 us | 6.3× |
| `dfl_box/8400/i8_f16_channel_major` | 2.7 ms | 1.0 ms | 1.0 ms | 1.0 ms | 2.7× |
| `dfl_box/8400/i8_i8_anchor_major` | 2.0 ms | 329 us | 329 us | 329 us | 6.0× |
| `dfl_box/8400/i8_i8_channel_major` | 2.7 ms | 1.0 ms | 1.0 ms | 1.0 ms | 2.6× |
| `dfl_box/21168/i8_f32_anchor_major` | 5.0 ms | 799 us | 799 us | 800 us | 6.2× |
| `dfl_box/21168/i8_f32_channel_major` | 6.8 ms | 2.6 ms | 2.6 ms | 2.6 ms | 2.6× |
| `dfl_box/21168/i8_i8_anchor_major` | 5.0 ms | 831 us | 832 us | 831 us | 6.0× |
| `dfl_box/21168/i8_i8_channel_major` | 6.8 ms | 2.7 ms | 2.7 ms | 2.7 ms | 2.6× |
| `dfl_box/8400/i16_f32_anchor_major` | 5.5 ms | 2.4 ms | 2.0 ms | 2.4 ms | 2.8× |
| `dfl_box/8400/f32_f32_anchor_major` | 5.3 ms | 2.2 ms | 2.2 ms | 2.2 ms | 2.5× |
| `dfl_box/8400/i16_f16_anchor_major` | 5.5 ms | 2.4 ms | 1.4 ms | 2.4 ms | 3.9× |
| `dfl_box/8400/f32_f16_anchor_major` | 5.4 ms | 2.2 ms | 1.3 ms | 2.2 ms | 4.0× |
| `dfl/8400/reg_max_8/i8_f32` | 1.1 ms | 256 us | 256 us | 256 us | 4.4× |
| `dfl/8400/reg_max_8/i8_f16` | 1.2 ms | 269 us | 267 us | 267 us | 4.4× |
| `dist2bbox/21168/i8_f32_anchor_major` | 62 us | 62 us | 62 us | 62 us | 1.0× |
| `dist2bbox/21168/i8_f32_channel_major` | 172 us | 170 us | 170 us | 170 us | 1.0× |
| `dist2bbox/21168/i8_i8_anchor_major` | 128 us | 97 us | 97 us | 97 us | 1.3× |
| `dist2bbox/21168/i8_i8_channel_major` | 235 us | 204 us | 204 us | 204 us | 1.2× |
| `dist2bbox/21168/f32_f32_anchor_major` | 62 us | 44 us | 44 us | 44 us | 1.4× |
| `dist2bbox/21168/f32_f16_anchor_major` | 249 us | 44 us | 44 us | 44 us | 5.7× |
| `dist2bbox/21168/i8_f16_anchor_major` | 249 us | 62 us | 62 us | 62 us | 4.0× |
| `mask/dot8_i8_i8/160x160x32/zm0` | — | 79 us | — | 43 us | — |
| `mask/dot8_i8_i8/160x160x32/zm20` | — | 80 us | — | 44 us | — |
| `mask/dot_wide_i16_i8/160x160x32` | — | 250 us | — | — | — |
| `mask/dot_f32_f32/160x160x32` | — | 181 us | — | — | — |
| `mask/dot_f32_f16/160x160x32` | — | 273 us | — | — | — |
| `mask/dot8_i8_i8/hot4x160x32/zm20` | — | — | — | 44 us | — |
| `mask/dot_f32_f16/hot4x160x32` | — | 269 us | — | — | — |
| `mask/dot_f32_f32/hot4x160x32` | — | 124 us | — | — | — |
| `mask/sigmoid_u8/160x160` | 189 us | 69 us | — | — | 2.7× |

</details>

<details><summary>jetson-orin-nano (A78AE): every kernels_benchmark cell, median of 3 runs</summary>

| Kernel case | scalar | neon | neon_fp16 | neon_dotprod | best NEON vs scalar |
|---|---|---|---|---|---|
| `softmax_i8/1x2x400x400/contiguous (TFLite loop)` | 1.2 ms | — | — | — | — |
| `softmax_i8/1x2x400x400/contiguous` | 1.4 ms | 298 us | 298 us | 299 us | 4.8× |
| `softmax_i8/1x2x1008x1008/contiguous (TFLite loop)` | 7.5 ms | — | — | — | — |
| `softmax_i8/1x2x1008x1008/contiguous` | 9.1 ms | 1.7 ms | 1.7 ms | 1.7 ms | 5.3× |
| `softmax_i8/1x2x1008x1008/threads2` | 4.6 ms | 920 us | 925 us | 925 us | 5.0× |
| `softmax_i16/1x2x400x400/contiguous` | 2.7 ms | 1.1 ms | 1.1 ms | 1.1 ms | 2.4× |
| `softmax_i16/1x2x1008x1008/contiguous` | 17.3 ms | 7.5 ms | 7.4 ms | 7.5 ms | 2.3× |
| `sigmoid/1x80x8400/i8_i8` | 498 us | 264 us | 264 us | 264 us | 1.9× |
| `sigmoid/1x10x21168/i8_f32` | 2.4 ms | 713 us | 713 us | 713 us | 3.4× |
| `sigmoid/1x80x8400/i16_i16_pot` | 20.9 ms | 2.2 ms | 2.2 ms | 2.2 ms | 9.4× |
| `sigmoid/1x80x8400/i16_i16_reference` | 5.0 ms | 1.7 ms | 1.7 ms | 1.7 ms | 3.0× |
| `sigmoid/1x80x8400/i16_f16` | 9.3 ms | 2.3 ms | 1.7 ms | 2.3 ms | 5.6× |
| `sigmoid/1x80x8400/i8_f16` | 8.8 ms | 2.3 ms | 1.7 ms | 2.3 ms | 5.2× |
| `sigmoid/1x80x8400/i8_u8` | 8.3 ms | 2.6 ms | 2.6 ms | 2.6 ms | 3.2× |
| `sigmoid/1x80x8400/f32_f32` | 8.2 ms | 1.9 ms | 1.9 ms | 1.9 ms | 4.3× |
| `sigmoid/1x80x8400/f32_f16` | 9.3 ms | 2.0 ms | 1.4 ms | 2.0 ms | 6.8× |
| `sigmoid/1x80x8400/f16_f16` | 10.1 ms | 2.1 ms | 1.0 ms | 2.1 ms | 10.0× |
| `sigmoid/1x80x8400/f16_f32` | 9.0 ms | 2.0 ms | 2.0 ms | 2.0 ms | 4.5× |
| `nchw_to_nhwc/i16_80x8400` | 324 us | | | | |
| `nchw_to_nhwc/u8_c3_640x640` | 96 us | | | | |
| `dfl_box/8400/i8_f32_anchor_major` | 2.5 ms | 365 us | 365 us | 365 us | 6.9× |
| `dfl_box/8400/i8_f32_channel_major` | 3.2 ms | 1.1 ms | 1.1 ms | 1.1 ms | 3.0× |
| `dfl_box/8400/i8_f16_anchor_major` | 2.6 ms | 377 us | 421 us | 377 us | 6.8× |
| `dfl_box/8400/i8_f16_channel_major` | 3.3 ms | 1.1 ms | 1.1 ms | 1.1 ms | 3.0× |
| `dfl_box/8400/i8_i8_anchor_major` | 2.6 ms | 382 us | 383 us | 383 us | 6.7× |
| `dfl_box/8400/i8_i8_channel_major` | 3.3 ms | 1.1 ms | 1.1 ms | 1.1 ms | 3.0× |
| `dfl_box/21168/i8_f32_anchor_major` | 6.4 ms | 920 us | 920 us | 920 us | 6.9× |
| `dfl_box/21168/i8_f32_channel_major` | 8.2 ms | 2.7 ms | 2.7 ms | 2.7 ms | 3.0× |
| `dfl_box/21168/i8_i8_anchor_major` | 6.4 ms | 966 us | 966 us | 966 us | 6.7× |
| `dfl_box/21168/i8_i8_channel_major` | 8.2 ms | 2.8 ms | 2.8 ms | 2.8 ms | 3.0× |
| `dfl_box/8400/i16_f32_anchor_major` | 5.1 ms | 2.9 ms | 2.3 ms | 2.9 ms | 2.2× |
| `dfl_box/8400/f32_f32_anchor_major` | 5.0 ms | 2.5 ms | 2.5 ms | 2.5 ms | 2.0× |
| `dfl_box/8400/i16_f16_anchor_major` | 5.2 ms | 2.9 ms | 1.6 ms | 2.9 ms | 3.2× |
| `dfl_box/8400/f32_f16_anchor_major` | 5.2 ms | 2.5 ms | 1.6 ms | 2.5 ms | 3.3× |
| `dfl/8400/reg_max_8/i8_f32` | 1.3 ms | 284 us | 283 us | 283 us | 4.7× |
| `dfl/8400/reg_max_8/i8_f16` | 1.4 ms | 294 us | 294 us | 294 us | 4.7× |
| `dist2bbox/21168/i8_f32_anchor_major` | 77 us | 78 us | 78 us | 78 us | 1.0× |
| `dist2bbox/21168/i8_f32_channel_major` | 165 us | 165 us | 166 us | 166 us | 1.0× |
| `dist2bbox/21168/i8_i8_anchor_major` | 151 us | 116 us | 116 us | 116 us | 1.3× |
| `dist2bbox/21168/i8_i8_channel_major` | 239 us | 204 us | 204 us | 205 us | 1.2× |
| `dist2bbox/21168/f32_f32_anchor_major` | 76 us | 52 us | 52 us | 52 us | 1.5× |
| `dist2bbox/21168/f32_f16_anchor_major` | 218 us | 52 us | 52 us | 52 us | 4.2× |
| `dist2bbox/21168/i8_f16_anchor_major` | 220 us | 78 us | 78 us | 78 us | 2.8× |
| `mask/dot8_i8_i8/160x160x32/zm0` | — | 87 us | — | 40 us | — |
| `mask/dot8_i8_i8/160x160x32/zm20` | — | 89 us | — | 40 us | — |
| `mask/dot_wide_i16_i8/160x160x32` | — | 296 us | — | — | — |
| `mask/dot_f32_f32/160x160x32` | — | 144 us | — | — | — |
| `mask/dot_f32_f16/160x160x32` | — | 285 us | — | — | — |
| `mask/dot8_i8_i8/hot4x160x32/zm20` | — | — | — | 40 us | — |
| `mask/dot_f32_f16/hot4x160x32` | — | 286 us | — | — | — |
| `mask/dot_f32_f32/hot4x160x32` | — | 129 us | — | — | — |
| `mask/sigmoid_u8/160x160` | 185 us | 89 us | — | — | 2.1× |

</details>

<details><summary>iq9075-evk (A78C): every kernels_benchmark cell, median of 3 runs</summary>

| Kernel case | scalar | neon | neon_fp16 | neon_dotprod | best NEON vs scalar |
|---|---|---|---|---|---|
| `softmax_i8/1x2x400x400/contiguous (TFLite loop)` | 916 us | — | — | — | — |
| `softmax_i8/1x2x400x400/contiguous` | 1.1 ms | 219 us | 219 us | 219 us | 4.9× |
| `softmax_i8/1x2x1008x1008/contiguous (TFLite loop)` | 5.5 ms | — | — | — | — |
| `softmax_i8/1x2x1008x1008/contiguous` | 6.7 ms | 1.3 ms | 1.3 ms | 1.3 ms | 5.3× |
| `softmax_i8/1x2x1008x1008/threads2` | 4.4 ms | 882 us | 858 us | 894 us | 5.1× |
| `softmax_i16/1x2x400x400/contiguous` | 2.0 ms | 842 us | 842 us | 842 us | 2.4× |
| `softmax_i16/1x2x1008x1008/contiguous` | 12.7 ms | 5.5 ms | 5.5 ms | 5.5 ms | 2.3× |
| `sigmoid/1x80x8400/i8_i8` | 364 us | 193 us | 193 us | 193 us | 1.9× |
| `sigmoid/1x10x21168/i8_f32` | 1.9 ms | 528 us | 528 us | 528 us | 3.5× |
| `sigmoid/1x80x8400/i16_i16_pot` | 15.3 ms | 1.6 ms | 1.6 ms | 1.6 ms | 9.4× |
| `sigmoid/1x80x8400/i16_i16_reference` | 3.7 ms | 1.2 ms | 1.2 ms | 1.2 ms | 3.0× |
| `sigmoid/1x80x8400/i16_f16` | 7.2 ms | 1.7 ms | 1.2 ms | 1.7 ms | 5.8× |
| `sigmoid/1x80x8400/i8_f16` | 6.8 ms | 1.7 ms | 1.2 ms | 1.7 ms | 5.5× |
| `sigmoid/1x80x8400/i8_u8` | 6.4 ms | 1.9 ms | 1.9 ms | 1.9 ms | 3.4× |
| `sigmoid/1x80x8400/f32_f32` | 6.4 ms | 1.4 ms | 1.4 ms | 1.4 ms | 4.5× |
| `sigmoid/1x80x8400/f32_f16` | 7.2 ms | 1.5 ms | 1.0 ms | 1.5 ms | 7.0× |
| `sigmoid/1x80x8400/f16_f16` | 7.7 ms | 1.5 ms | 747 us | 1.5 ms | 10.4× |
| `sigmoid/1x80x8400/f16_f32` | 6.9 ms | 1.5 ms | 1.5 ms | 1.5 ms | 4.7× |
| `nchw_to_nhwc/i16_80x8400` | 225 us | | | | |
| `nchw_to_nhwc/u8_c3_640x640` | 63 us | | | | |
| `dfl_box/8400/i8_f32_anchor_major` | 1.9 ms | 266 us | 266 us | 266 us | 7.0× |
| `dfl_box/8400/i8_f32_channel_major` | 2.4 ms | 795 us | 795 us | 795 us | 3.0× |
| `dfl_box/8400/i8_f16_anchor_major` | 1.9 ms | 276 us | 308 us | 277 us | 6.9× |
| `dfl_box/8400/i8_f16_channel_major` | 2.4 ms | 802 us | 833 us | 802 us | 3.0× |
| `dfl_box/8400/i8_i8_anchor_major` | 1.9 ms | 280 us | 280 us | 280 us | 6.7× |
| `dfl_box/8400/i8_i8_channel_major` | 2.4 ms | 806 us | 806 us | 806 us | 3.0× |
| `dfl_box/21168/i8_f32_anchor_major` | 4.7 ms | 680 us | 680 us | 680 us | 6.9× |
| `dfl_box/21168/i8_f32_channel_major` | 6.0 ms | 2.0 ms | 2.0 ms | 2.0 ms | 3.0× |
| `dfl_box/21168/i8_i8_anchor_major` | 4.7 ms | 713 us | 713 us | 713 us | 6.6× |
| `dfl_box/21168/i8_i8_channel_major` | 6.0 ms | 2.0 ms | 2.0 ms | 2.0 ms | 3.0× |
| `dfl_box/8400/i16_f32_anchor_major` | 3.8 ms | 2.1 ms | 1.7 ms | 2.1 ms | 2.3× |
| `dfl_box/8400/f32_f32_anchor_major` | 3.7 ms | 1.8 ms | 1.8 ms | 1.8 ms | 2.0× |
| `dfl_box/8400/i16_f16_anchor_major` | 3.9 ms | 2.1 ms | 1.2 ms | 2.1 ms | 3.3× |
| `dfl_box/8400/f32_f16_anchor_major` | 3.8 ms | 1.8 ms | 1.1 ms | 1.8 ms | 3.3× |
| `dfl/8400/reg_max_8/i8_f32` | 981 us | 207 us | 207 us | 207 us | 4.7× |
| `dfl/8400/reg_max_8/i8_f16` | 1.0 ms | 215 us | 215 us | 215 us | 4.8× |
| `dist2bbox/21168/i8_f32_anchor_major` | 56 us | 57 us | 57 us | 57 us | 1.0× |
| `dist2bbox/21168/i8_f32_channel_major` | 120 us | 121 us | 121 us | 121 us | 1.0× |
| `dist2bbox/21168/i8_i8_anchor_major` | 110 us | 85 us | 85 us | 85 us | 1.3× |
| `dist2bbox/21168/i8_i8_channel_major` | 175 us | 149 us | 149 us | 149 us | 1.2× |
| `dist2bbox/21168/f32_f32_anchor_major` | 55 us | 38 us | 38 us | 38 us | 1.4× |
| `dist2bbox/21168/f32_f16_anchor_major` | 159 us | 38 us | 38 us | 38 us | 4.2× |
| `dist2bbox/21168/i8_f16_anchor_major` | 162 us | 57 us | 57 us | 57 us | 2.8× |
| `mask/dot8_i8_i8/160x160x32/zm0` | — | 64 us | — | 30 us | — |
| `mask/dot8_i8_i8/160x160x32/zm20` | — | 65 us | — | 30 us | — |
| `mask/dot_wide_i16_i8/160x160x32` | — | 217 us | — | — | — |
| `mask/dot_f32_f32/160x160x32` | — | 112 us | — | — | — |
| `mask/dot_f32_f16/160x160x32` | — | 209 us | — | — | — |
| `mask/dot8_i8_i8/hot4x160x32/zm20` | — | — | — | 29 us | — |
| `mask/dot_f32_f16/hot4x160x32` | — | 209 us | — | — | — |
| `mask/dot_f32_f32/hot4x160x32` | — | 94 us | — | — | — |
| `mask/sigmoid_u8/160x160` | 157 us | 65 us | — | — | 2.4× |

</details>

### Image Codec Decode (`edgefirst-codec`) — JPEG rows superseded

> [!IMPORTANT]
> **The JPEG tables and claims in this section are superseded by [§ JPEG
> Decode: EdgeFirst vs libjpeg-turbo](#jpeg-decode-edgefirst-vs-libjpeg-turbo)**,
> captured 2026-08-13 against the current (post-rewrite) decoder. This
> section's JPEG numbers were captured May 18, 2026 (v0.22.1) against a
> decoder whose entropy/IDCT/MCU-write internals have since been rewritten
> (see the JPEG Decode section's provenance and the 0.28.x CHANGELOG); its
> "within 6% of the image crate" (x86) and "20–22% faster" (ARM) claims no
> longer hold — the current decoder measures ~1.5–1.6× faster than the
> `image` crate on the same hosts. Kept here for historical continuity
> (RGBA/BGRA, f32, NV12-skip, and strided-decode overhead breakdowns this
> project has not re-collected since) rather than deleted outright — treat
> every JPEG number below as v0.22.1 archive, not current performance. The
> **PNG Decode** table at the end of this section is unaffected (the JPEG
> rewrite didn't touch PNG) but is likewise not re-verified since May 2026.

**Data collected:** May 18, 2026 (v0.22.1, custom JPEG decoder with NEON/SSE4.1/SSSE3 kernels + vectorised type conversion, Mem tensors)

Compares decode paths:
- **edgefirst-codec** — `Tensor::load_image()` strided decode into pre-allocated tensor (zero-allocation hot path; custom baseline JPEG decoder with NEON SIMD on AArch64, SSE4.1/SSSE3 SIMD on x86-64, vectorised u8→f32/u16/i16 conversion)
- **image crate** — `image::load_from_memory_with_format()` + `to_rgb8()` (allocates per call; uses zune-jpeg internally with SSE2/AVX2 SIMD)
- **zune-png** — raw `zune_png::PngDecoder::decode_raw()` (PNG only; allocates per call)

All JPEG measurements use the custom decoder (not zune-jpeg). All measurements are Mem (heap) tensors. DMA-buf and PBO-backed tensors will add map/unmap overhead per the Buffer Infrastructure table above.

**JPEG Decode — RGB u8:**

| Platform | Image | edgefirst-codec | image crate | Speedup |
|----------|-------|-----------------|-------------|---------|
| imx8mp-frdm (A53) | zidane 720p (1280×720) | 14.4 ms | 17.9 ms | **20% faster** |
| imx8mp-frdm (A53) | giraffe 640 (640×640) | 12.1 ms | 13.8 ms | **12% faster** |
| imx95-frdm (A55) | zidane 720p (1280×720) | 13.7 ms | 17.5 ms | **22% faster** |
| imx95-frdm (A55) | giraffe 640 (640×640) | 11.5 ms | 12.7 ms | **9% faster** |
| x86-desktop | zidane 720p (1280×720) | 1.7 ms | 1.6 ms | 6% slower |
| x86-desktop | giraffe 640 (640×640) | 1.7 ms | 1.9 ms | **12% faster** |
| mbp-m2-max (M2 Max) | zidane 720p (1280×720) | 1.4 ms | 2.0 ms | **30% faster** |
| mbp-m2-max (M2 Max) | giraffe 640 (640×640) | 1.8 ms | — | — |

**JPEG Decode — RGBA / BGRA u8:**

| Platform | Format | edgefirst-codec | vs RGB | Notes |
|----------|--------|-----------------|--------|-------|
| imx8mp-frdm | RGBA | 14.4 ms | 0% | NEON vst4 interleaved store |
| imx8mp-frdm | BGRA | 14.3 ms | −0.7% | NEON vst4 with swapped R/B |
| imx95-frdm | RGBA | 13.8 ms | +0.7% | |
| imx95-frdm | BGRA | 14.0 ms | +2.2% | |
| x86-desktop | RGBA | 1.6 ms | −6% | SSE2 unpack interleave |
| x86-desktop | BGRA | 1.7 ms | 0% | SSE2 unpack with swapped R/B |
| mbp-m2-max | RGBA | 1.5 ms | +7% | NEON vst4 interleaved store |
| mbp-m2-max | BGRA | 1.5 ms | +7% | NEON vst4 with swapped R/B |

**JPEG Decode — NV12 (skip color conversion):**

| Platform | edgefirst-codec | vs RGB | Notes |
|----------|-----------------|--------|-------|
| imx8mp-frdm | 11.0 ms | **−24%** | Direct Y copy + Cb/Cr interleave, no YCbCr→RGB |
| imx95-frdm | 10.4 ms | **−24%** | |
| x86-desktop | 1.3 ms | **−24%** | |
| mbp-m2-max | 1.2 ms | **−17%** | |

**JPEG Decode — RGB f32:**

| Platform | edgefirst-codec | vs u8 | Notes |
|----------|-----------------|-------|-------|
| imx8mp-frdm | 16.8 ms | 1.17× | u8 decode + NEON vectorised f32 normalization |
| imx95-frdm | 16.2 ms | 1.18× | |
| x86-desktop | 2.0 ms | 1.18× | SSE2 vectorised f32 normalization |
| mbp-m2-max | 1.7 ms | 1.21× | NEON vectorised f32 normalization |

**JPEG Strided Decode (720p image → 1080p tensor):**

| Platform | edgefirst-codec | vs tight decode | Notes |
|----------|-----------------|-----------------|-------|
| imx8mp-frdm | 14.3 ms | 0% | Zero overhead — MCU loop writes directly at stride |
| imx95-frdm | 13.8 ms | 0% | |
| x86-desktop | 1.6 ms | 0% | |
| mbp-m2-max | 1.4 ms | 0% | |

**PNG Decode — RGB u8:**

| Platform | edgefirst-codec | zune raw | image crate |
|----------|-----------------|----------|-------------|
| imx8mp-frdm | 29.6 ms | 28.8 ms | 33.9 ms |
| imx95-frdm | 26.5 ms | 25.4 ms | 29.3 ms |
| x86-desktop | 4.8 ms | 4.8 ms | 4.8 ms |
| mbp-m2-max | 5.3 ms | 5.3 ms | 5.2 ms |

**Key Observations:**
- On AArch64, the custom JPEG decoder with NEON SIMD is **20–22% faster** than the `image` crate (which uses zune-jpeg internally). The NEON kernels optimize IDCT, YCbCr→RGB color conversion, and chroma upsampling.
- On x86-64, SSE4.1 IDCT and SSSE3 color conversion bring performance to **within 6% of the image crate** for 720p and **12% faster** for smaller images. The remaining gap is due to zune-jpeg's AVX2 kernels. SIMD dispatch selects the highest tier automatically: SSE4.1 > SSE2 > scalar.
- **f32 decode is only 1.17–1.18× slower than u8** thanks to SIMD-vectorised u8→f32 normalization (NEON: `vcvtq_f32_u32` + `vmulq_f32`; SSE2: `_mm_cvtepi32_ps` + `_mm_mul_ps`). Previous scalar path was 4.0× slower.
- **NV12 output is 24% faster** than RGB because it skips color conversion entirely: Y plane is copied directly from IDCT output, Cb/Cr are interleaved without YCbCr→RGB math.
- **Strided decode has zero overhead** — the MCU decode loop writes directly into the tensor at the tensor's row stride, so decoding a 720p image into a 1080p tensor costs the same as into an exact-size tensor.
- RGBA/BGRA add <2% overhead vs RGB on ARM (NEON `vst4_u8`); on x86, RGBA is **6% faster** than RGB due to SSE2's native 4-channel interleave vs RGB's 3-channel SSSE3 shuffle.
- PNG decode uses zune-png internally; edgefirst-codec adds 2–5% overhead for strided row-copy into the pre-allocated tensor.
- imx95-frdm (Cortex-A55 @ 1.8 GHz) is ~4–5% faster than imx8mp-frdm (Cortex-A53 @ 1.6 GHz) across JPEG decode paths.

#### nvJPEG GPU Decode (Jetson Orin) — on-target only, superseded conclusion

> [!IMPORTANT]
> **This subsection's headline (nvJPEG 2.70×/1.67× faster than CPU, captured
> 2026-06-15) reads as a flat contradiction of [§ Hardware
> decoders](#hardware-decoders)'s 2026-08-13 finding that nvJPEG never beats
> the tuned CPU decoder (4.72 vs 3.72 ms on val2017). It is not a
> contradiction — both numbers are correct for what they measured, and the
> gap is real, not noise. Three compounding differences: (1) the June capture
> ran against the **pre-rewrite** CPU decoder — the August section's CPU
> column is ~1.6× faster on its own; (2) June measured **two single
> fixtures** (zidane, giraffe); August measures a 5000-image corpus median;
> (3) June's nvJPEG cell is the **full `load_image`** (`cuda_map` +
> `nvjpegDecode` + stream sync + unmap), while August's CPU/nvJPEG comparison
> is **decode-only** on both sides. In short: nvJPEG's GPU-resident,
> zero-copy *output* still has real value (see the "GPU-resident output + a
> freed CPU" point below), but the CPU decoder closed and reversed the raw
> **decode-latency** gap through the same rewrite documented in the JPEG
> Decode section — a genuine before/after story, not a measurement error.
> Trust the August § Hardware decoders numbers for current decode-only
> latency; this subsection's tables remain a valid record of the full
> `load_image` cost as of 0.25.0-era code.

On NVIDIA platforms the codec prefers the nvJPEG GPU backend
(`nvjpeg → v4l2 → cpu`). It decodes interleaved **RGB** straight into a
CUDA-registered PBO (what `ImageProcessor::create_image` yields on Jetson), so
the decoded image is born GPU-resident and is consumed zero-copy by
`convert()`. Benchmark cells `codec/jpeg/nvjpeg/rgbi/<fixture>` run only when
CUDA + libnvjpeg are present (`edgefirst_codec::nvjpeg_available()`) and skip
cleanly elsewhere — `bench_compare.py` treats absent cells as one-sided and
never gates on them. nvJPEG is **opt-in** (off by default so it never contends
with CUDA inference), so the cells need `EDGEFIRST_ENABLE_NVJPEG=1`. Build/run
on-target with the CUDA library path:

```bash
EDGEFIRST_ENABLE_NVJPEG=1 \
  LD_LIBRARY_PATH=/usr/local/cuda/targets/aarch64-linux/lib \
  cargo bench -p edgefirst-codec --bench codec_benchmark -- --json out.json
```

**In-tree `cargo bench` cells** (Orin Nano, L4T R36.4.7 / CUDA 12.6 / nvJPEG
12.3.3; captured 2026-06-15, `codec_benchmark` cross-built for
`aarch64-unknown-linux-gnu`, n=100). The nvJPEG cell is the full `load_image` =
`cuda_map` + `nvjpegDecode` (RGBI) + stream sync + unmap into a `create_image`
PBO; the CPU `nv12` cell is the **same binary's** CPU decoder, so this is a
like-for-like decode comparison on one run:

| Cell | nvJPEG RGB (GPU-resident) | CPU NV12 | Speedup (median) |
|------|--------------------------|----------|------------------|
| zidane 720p (1280×720) | **2.21 ms** (p95 2.24) | 5.97 ms (p95 5.98) | **2.70×** |
| giraffe 640 (640×640)  | **3.24 ms** (p95 3.49) | 5.39 ms (p95 5.41) | **1.67×** |

These confirm the earlier `crates/image/examples/nvjpeg_decode` smoke-test figures (2.04 ms /
3.31 ms). And nvJPEG output is already RGB and GPU-resident, so it also saves the
NV12→RGB convert and the host→GPU upload the CPU path still owes.

**Decode-only RGBI into a device pointer** (lower-level C++ probe data, same Orin,
full per-call stream sync):

| Image | Subsampling | Bitstream | nvJPEG (GPU_HYBRID) |
|-------|-------------|-----------|---------------------|
| 1280×800 | 4:4:4 | 107 KB | ~7.0 ms |
| 3840×2160 | 4:4:4 | 153 KB | ~17.8 ms |
| 3840×2160 | 4:4:4 | 3.28 MB | ~73.6 ms |

**Key points:**
- On Orin, `NVJPEG_BACKEND_HARDWARE` is unsupported (`nvjpegCreateEx` → status
  7); nvJPEG runs on **CUDA cores** (`GPU_HYBRID`/`DEFAULT`), not the NVJPG ASIC.
  To use the ASIC you would need the Jetson multimedia `NvJPEGDecoder` API — out
  of scope.
- The win is **GPU-resident output + a freed CPU**, not raw decode speed.
  Decode time tracks resolution and bitstream entropy (4K spans ~18–74 ms). The
  honest comparison is end-to-end **nvJPEG-RGB-decode + `convert()`** vs
  **CPU-NV12-decode + GPU-upload + NV12→RGB `convert()`** — to be captured
  on-target as `codec/jpeg/nvjpeg/e2e/*` once deployed.
- Each frame pays two GL-thread `cuda_map`/unmap round-trips (the PBO must be
  unmapped before `convert()` samples it); the `nvjpeg_map`/`nvjpeg_unmap`
  tracing spans isolate that cost. Keep the decode-source pool on a GL thread
  off the `convert()` hot path to avoid contention.
- _Status:_ the end-to-end codec path and the in-tree `codec/jpeg/nvjpeg/rgbi/*`
  bench cells are validated on-target (tables above, captured 2026-06-15). The
  multi-worker e2e/overlap comparison still needs a profiler-level deployment to
  drive concurrent decoders, and is to be captured here then.

### EXIF Orientation Overhead

**Data collected:** 2026-05-17 (codec at b77df09..4e04dc4 + EXIF coverage). Each
fixture in `testdata/zidane_exif_<N>.{jpg,png}` carries identical pixel data
for `zidane.jpg` (1280×720) with only the EXIF orientation tag varying
(N = 1..=8, per the EXIF/TIFF spec). Apply-false rows verify the fixtures
share scan/IDAT content; apply-true rows measure the cost of the in-place
byte rearrangement performed by `codec/src/exif.rs::apply_exif_u8`.

Orientation reference: **1**=identity, **2**=mirror-H, **3**=180°, **4**=mirror-V,
**5**=90° CW + mirror-H, **6**=90° CW, **7**=90° CCW + mirror-H, **8**=90° CCW.

#### JPEG decode (`zidane.jpg` 1280×720 → RGB u8, median over n=100)

| Platform | apply | o=1 | o=2 (flip-H) | o=3 (180°) | o=4 (mirror-V) | o=5 (rot+flip) | o=6 (90°) | o=7 (rot+flip) | o=8 (270°) |
|----------|-------|------|------|------|------|------|------|------|------|
| PC (x86_64, host) | false | 1.6 ms | 1.6 ms | 1.6 ms | 1.6 ms | 1.6 ms | 1.6 ms | 1.7 ms | 1.6 ms |
| PC (x86_64, host) | true  | 1.7 ms | 3.4 ms | 3.6 ms | 5.3 ms | 5.4 ms | 3.4 ms | 5.3 ms | 3.6 ms |
| imx95-frdm (A55) | false | 13.8 ms | 13.8 ms | 13.8 ms | 13.8 ms | 13.8 ms | 13.8 ms | 13.9 ms | 13.8 ms |
| imx95-frdm (A55) | true  | 13.9 ms | 31.1 ms | 31.5 ms | 48.2 ms | 47.1 ms | 30.5 ms | 47.1 ms | 30.5 ms |
| imx8mp-frdm (A53) | false | 14.4 ms | 14.3 ms | 14.3 ms | 14.4 ms | 14.4 ms | 14.4 ms | 14.3 ms | 14.3 ms |
| imx8mp-frdm (A53) | true  | 14.3 ms | 30.0 ms | 35.5 ms | 49.7 ms | 55.7 ms | 41.3 ms | 55.6 ms | 41.3 ms |
| orin-nano (A78AE) | false | 6.4 ms | 6.4 ms | 6.4 ms | 6.4 ms | 6.4 ms | 6.4 ms | 6.4 ms | 6.4 ms |
| orin-nano (A78AE) | true  | 6.4 ms | 12.0 ms | 13.8 ms | 19.1 ms | 17.5 ms | 12.2 ms | 17.5 ms | 12.3 ms |
| rpi5-hailo (A76) | false | 4.1 ms | 4.1 ms | 4.2 ms | 4.1 ms | 4.2 ms | 4.1 ms | 4.2 ms | 4.2 ms |
| rpi5-hailo (A76) | true  | 4.2 ms | 8.7 ms | 10.3 ms | 14.4 ms | 15.6 ms | 11.4 ms | 15.6 ms | 11.4 ms |

#### PNG decode (`zidane_exif_<N>.png` 1280×720 → RGB u8, median over n=100)

| Platform | apply | o=1 | o=2 | o=3 | o=4 | o=5 | o=6 | o=7 | o=8 |
|----------|-------|------|------|------|------|------|------|------|------|
| PC (x86_64, host) | false | 5.6 ms | 5.6 ms | 5.6 ms | 5.5 ms | 5.6 ms | 5.6 ms | 5.6 ms | 5.6 ms |
| PC (x86_64, host) | true  | 5.6 ms | 8.1 ms | 7.6 ms | 9.9 ms | 9.9 ms | 7.4 ms | 9.7 ms | 7.5 ms |
| imx95-frdm (A55) | false | 38.1 ms | 38.1 ms | 38.1 ms | 38.0 ms | 38.0 ms | 38.0 ms | 38.0 ms | 38.1 ms |
| imx95-frdm (A55) | true  | 38.1 ms | 55.4 ms | 55.8 ms | 72.3 ms | 71.1 ms | 54.5 ms | 71.1 ms | 54.4 ms |
| imx8mp-frdm (A53) | false | 41.5 ms | 41.6 ms | 41.6 ms | 41.6 ms | 41.5 ms | 41.5 ms | 41.6 ms | 41.6 ms |
| imx8mp-frdm (A53) | true  | 41.6 ms | 56.8 ms | 62.4 ms | 76.6 ms | 82.8 ms | 68.4 ms | 82.6 ms | 68.3 ms |
| orin-nano (A78AE) | false | 19.4 ms | 19.4 ms | 19.4 ms | 19.4 ms | 19.4 ms | 19.4 ms | 19.4 ms | 19.4 ms |
| orin-nano (A78AE) | true  | 19.4 ms | 25.1 ms | 26.8 ms | 32.2 ms | 30.6 ms | 25.2 ms | 30.6 ms | 25.2 ms |
| rpi5-hailo (A76) | false | 14.5 ms | 14.5 ms | 14.5 ms | 14.5 ms | 14.5 ms | 14.5 ms | 14.5 ms | 14.5 ms |
| rpi5-hailo (A76) | true  | 14.5 ms | 19.2 ms | 20.7 ms | 24.8 ms | 25.9 ms | 21.8 ms | 25.9 ms | 21.8 ms |

**Key Observations:**
- **`apply_false` is flat across all 8 orientations on every platform** — the
  fixtures truly share scan/IDAT content, and the codec doesn't waste cycles
  on the EXIF tag in the no-rotation path.
- **Orientation 1 with `apply_true` matches `apply_false` exactly** — the codec
  reads the EXIF tag, sees identity, and skips `apply_exif_u8` entirely. No
  hidden overhead for callers that pass `apply_exif=true` defensively.
- **In-place transforms (o=3 = 180°) cost roughly +1 byte-rearrangement per
  pixel.** On the imx8mp Cortex-A53 the delta is +21 ms for JPEG (+147% over
  the baseline 14.4 ms) which approximates the DDR write-bandwidth-limited
  cost of touching 2.7 MB (1280×720×3 RGB bytes) once.
- **90°/270° rotations (o=6, o=8) cost the same as 180°** despite needing a
  scratch buffer — the allocation is negligible vs the byte-rearrangement
  itself, and the codec reuses the rotation scratch across calls (see
  `state.exif_scratch` in `crates/codec/src/jpeg/mod.rs`).
- **Combined rotate+flip (o=4, o=5, o=7) costs ~2× the rotation alone** —
  the codec applies flip-H as a separate pass after rotation, so each
  transform is paid for in full DDR bandwidth.
- **Cortex-A55 (imx95-frdm) is faster than A53 (imx8mp-frdm) on the
  combined-transform paths** despite the A55 being only marginally faster on
  the JPEG decode itself (~14 ms vs 14.4 ms baseline). The A55's wider
  load/store pipeline accelerates the byte rearrangement (apply_exif_u8 is
  pure memcpy-shaped work).
- **A76 (rpi5-hailo) and A78AE (orin-nano) are the fastest by a wide margin**
  — A76 decode at 4.2 ms vs A55 at 14 ms, and EXIF rotation overhead scales
  proportionally. EXIF on these platforms is essentially free at frame
  cadences ≥ 30 Hz.
- **PNG EXIF overhead is roughly the same absolute cost as JPEG EXIF** — the
  transform operates on the post-decode pixel buffer, not on the source
  bytes. The PNG baseline is just higher because zune-png decode itself is
  slower than the custom JPEG decoder.

**Reproduce:**
```bash
# Host
source venv/bin/activate
python scripts/generate_exif_fixtures.py        # one-shot; commit fixtures
EDGEFIRST_TESTDATA_DIR=$(pwd)/testdata cargo bench -p edgefirst-codec --bench codec_benchmark

# Cross-compile and deploy to embedded target
cargo zigbuild -p edgefirst-codec --bench codec_benchmark --release --target aarch64-unknown-linux-gnu
BIN=$(ls -t target/aarch64-unknown-linux-gnu/release/deps/codec_benchmark-* | grep -v "\.d$" | head -1)
for host in imx8mp-frdm imx95-frdm rpi5-hailo orin-nano; do
    ssh "$host" "mkdir -p ~/bench/testdata"
    scp "$BIN" "$host:~/bench/codec_benchmark"
    scp testdata/zidane*.jpg testdata/zidane*.png "$host:~/bench/testdata/"
    ssh "$host" "chmod +x ~/bench/codec_benchmark"
    ssh "$host" "EDGEFIRST_TESTDATA_DIR=~/bench/testdata ~/bench/codec_benchmark" \
        | tee /tmp/exif_bench_$host.log
done
```

### Mask Rendering

**Data collected:** December 30, 2026, from `mask-opengl`, `mask-cpu`, and the unforced `mask-auto` run for the Auto column, at n=100 per cell. The mbp-m2-max rows are its older committed capture.

In this table `draw_proto_masks` is the call forced to the backend in the Compute column, and `hybrid_materialize_and_draw` uses a materialization private to the benchmark; the unforced library call is in the comparison below.

**640×640 RGBA destination, ~2 detections (YOLOv8n-seg):**

| Platform | Compute | Buffer | draw_decoded_masks (pre-decoded) | draw_proto_masks (fused) | hybrid_materialize_and_draw |
|----------|---------|--------|-------------------------------|------------------------|---------------------------|
| imx8mp-frdm | GL | DMA | 3.5 ms | 76.9 ms | 7.1 ms |
| imx8mp-frdm | CPU | Heap | 3.9 ms | 8.1 ms | 6.8 ms |
| imx8mp-evk | GL | DMA | 3.7 ms | 76.5 ms | 7.8 ms |
| imx8mp-evk | CPU | Heap | 3.9 ms | 8.4 ms | 6.9 ms |
| imx95-pro | GL | DMA | 670 us | 4.7 ms | 3.7 ms |
| imx95-pro | CPU | Heap | 3.8 ms | 5.7 ms | 6.7 ms |
| imx95-evk | GL | DMA | 690 us | 4.8 ms | 3.6 ms |
| imx95-evk | CPU | Heap | 3.8 ms | 5.7 ms | 6.5 ms |
| rpi5-hailo | GL | DMA | 1.3 ms | 2.9 ms | 2.1 ms |
| rpi5-hailo | CPU | Heap | 987 us | 2.9 ms | 1.8 ms |
| jetson-orin-nano | GL | PBO | 390 us | 1.3 ms | 1.2 ms |
| jetson-orin-nano | CPU | Heap | 588 us | 2.2 ms | 1.4 ms |
| iq9075-evk | GL | DMA | 280 us | 794 us | 1.7 ms |
| iq9075-evk | CPU | Heap | 628 us | 1.5 ms | 1.3 ms |
| sl1680-luna | GL | DMA | 1.8 ms | 7.9 ms | 5.5 ms |
| sl1680-luna | CPU | Heap | 1.5 ms | 5.7 ms | 3.6 ms |
| rk3588-cm3588 | GL | DMA | 275 us | 1.4 ms | 1.2 ms |
| rk3588-cm3588 | CPU | Heap | 879 us | 2.7 ms | 1.6 ms |
| mt8390-tungsten | GL | DMA | 913 us | 3.1 ms | 3.7 ms |
| mt8390-tungsten | CPU | Heap | 721 us | 3.1 ms | 1.4 ms |
| x86-desktop | GL | PBO | 93 us | 331 us | 532 us |
| x86-desktop | CPU | Heap | 403 us | 1.3 ms | 785 us |
| mbp-m2-max | CPU | Heap | 215 us | 6.9 ms | 419 us |

**Hybrid Path Comparison (CPU materialize + GL overlay vs fused GPU):**

`Auto draw_proto_masks` is the unforced library call, which materializes the masks on the CPU and overlays them with GL. `Full GPU` is the same call forced to the OpenGL backend, which runs the fused GL shader. `Speedup` is the fused GL time divided by the Auto time. `Hybrid benchmark cell` times `hybrid_materialize_and_draw`, which materializes with a scalar f32 function private to `mask_benchmark` and then calls `draw_decoded_masks`; it is not the library's path.

Auto reads lower than the fused GL path on every board measured: 19× and 22× on imx8mp-frdm and imx8mp-evk (where the Vivante GPU is slow at the per-fragment sigmoid work; see the eager-materialize guidance in `crates/image/ARCHITECTURE.md`), 4.0× on imx95-pro, 4.2× on imx95-evk, 3.6× on sl1680-luna, 3.2× on mt8390-tungsten, 2.6× on rk3588-cm3588, 2.3× on iq9075-evk, 2.2× on rpi5-hailo, 2.0× on jetson-orin-nano and 1.1× on x86-desktop (307 us against 331 us). `ImageProcessor::draw_proto_masks()` takes this hybrid CPU and GL path when both backends are available, so no backend needs to be forced to get these figures. Auto also reads lower than the hybrid benchmark cell on every board.

The `materialize_masks()` API exposes the CPU materialization step as a first-class operation, enabling a three-stage pipeline (`decode_proto` → `materialize_masks` → `draw_decoded_masks`) where users can inspect, export, or fork the intermediate masks for analytics before rendering. Mask values are continuous sigmoid confidence (u8 0-255), not binary thresholded.

| Platform | Full GPU (GL draw_proto_masks) | Auto draw_proto_masks | Speedup | Hybrid benchmark cell (GL) |
|----------|-------------------------------|----------------------|---------|---------------------------|
| imx8mp-frdm | 76.9 ms | 4.0 ms | **19.0×** | 7.1 ms |
| imx8mp-evk | 76.5 ms | 3.5 ms | **21.8×** | 7.8 ms |
| imx95-pro | 4.7 ms | 1.2 ms | **4.0×** | 3.7 ms |
| imx95-evk | 4.8 ms | 1.1 ms | **4.2×** | 3.6 ms |
| rpi5-hailo | 2.9 ms | 1.3 ms | **2.2×** | 2.1 ms |
| jetson-orin-nano | 1.3 ms | 633 us | **2.0×** | 1.2 ms |
| iq9075-evk | 794 us | 338 us | **2.3×** | 1.7 ms |
| sl1680-luna | 7.9 ms | 2.2 ms | **3.6×** | 5.5 ms |
| rk3588-cm3588 | 1.4 ms | 528 us | **2.6×** | 1.2 ms |
| mt8390-tungsten | 3.1 ms | 987 us | **3.2×** | 3.7 ms |
| x86-desktop | 331 us | 307 us | **1.1×** | 532 us |

**Mask Decode Cost (CPU-only, measured in mask_benchmark):**

| Platform | Proto Decode (NMS+coefficients) | Full Materialize (NMS+coefficients+pixels) |
|----------|-------------------------------|-------------------------------------------|
| imx8mp-frdm | 771 us | 4.0 ms |
| imx8mp-evk | 764 us | 4.0 ms |
| imx95-pro | 446 us | 3.2 ms |
| imx95-evk | 461 us | 3.2 ms |
| rpi5-hailo | 157 us | 1.0 ms |
| jetson-orin-nano | 121 us | 972 us |
| iq9075-evk | 219 us | 1.7 ms |
| sl1680-luna | 543 us | 2.8 ms |
| rk3588-cm3588 | 114 us | 861 us |
| mt8390-tungsten | 132 us | 943 us |
| x86-desktop | 374 us | 774 us |
| mbp-m2-max | 48 us | 245 us |

### materialize_masks Batched-GEMM Optimisation

**Data collected:** April 23, 2026.

`ImageProcessor::materialize_masks` previously ran a per-detection scalar
kernel (per-pixel bilinear sample + K-wide dot + sigmoid). The validation
workload — COCO-style with `max_det=100` at low score thresholds — degraded
linearly with the detection count, dominating the HAL output stage.

The new path:

- **Single batched GEMM** at proto resolution: `coeffs (N, K) · protos.T (K, H·W)`
  via `ndarray::linalg::general_mat_mul` (backed by `matrixmultiply` —
  pure-Rust SIMD, no new deps). Runs once per frame regardless of N.
- **Rayon-parallel per-detection finalisation**: each worker reads its row
  of the logits buffer, applies `fast_sigmoid` (Proto resolution) or
  `fast_sigmoid` + bilinear upsample (Scaled resolution), and emits the
  final `Segmentation`.
- **Pooled scratch**: `MaskScratch` on `CPUProcessor` reuses the
  dequantised-protos and logits buffers across calls — validation loops
  amortise allocations over all frames.
- **Fused fallback** retained for small N where the batched up-front cost
  outweighs the per-detection savings:
  - `MaskResolution::Proto`: batched at `N >= 16`
  - `MaskResolution::Scaled`: batched at `N >= 2`

Measured A/B in `mask_benchmark` (`materialize_masks/{proto_res,scaled_640x640}`)
with the env-gated `EDGEFIRST_LEGACY_MATERIALIZE=1` toggle.

**MaskResolution::Proto (median, ms; legacy → batched):**

| Platform | N=8 | N=16 | N=32 | N=64 | N=100 |
|----------|-----|------|------|------|-------|
| imx8mp-frdm  (4× A53)   | 5.9→5.9   (1.00×) | 11.7→13.2 (0.89×) | 23.3→17.7 (1.32×) | 46.6→27.4 (1.70×) | 72.7→38.8 (1.87×) |
| imx95-frdm   (6× A55)   | 6.0→5.9   (1.02×) | 11.8→11.5 (1.03×) | 23.5→16.3 (1.44×) | 46.9→25.7 (1.83×) | 73.2→36.8 (1.99×) |
| rpi5-hailo   (4× A76)   | 1.5→1.9   (0.79×) | 3.0→2.7   (1.11×) | 6.0→4.0   (1.50×) | 11.9→6.7  (1.78×) | 18.6→9.7  (1.92×) |
| x86-desktop  (20-core)  | 0.56→0.59 (0.95×) | 1.1→1.1   (1.00×) | 2.3→1.9   (1.21×) | 4.5→1.8   (2.50×) | 7.0→2.6   (2.69×) |

**MaskResolution::Scaled 640×640 (median, ms; legacy → batched):**

| Platform | N=2 | N=8 | N=16 | N=32 | N=64 | N=100 |
|----------|-----|-----|------|------|------|-------|
| imx8mp-frdm  (4× A53)   | 29.8→18.0 (1.66×) | 115.5→22.1 (5.23×)  | 229.7→33.1 (6.94×)  | 458.0→55.8 (8.21×)  | 914.6→101.5 (9.01×)  | **1400→153** (**9.13×**)  |
| imx95-frdm   (6× A55)   | 29.8→17.3 (1.72×) | 115.5→18.2 (6.35×)  | 229.7→27.9 (8.23×)  | 458.2→43.6 (10.51×) | 915.0→77.0  (11.88×) | **1400→114** (**12.28×**) |
| rpi5-hailo   (4× A76)   | 9.7→3.8   (2.55×) | 37.6→5.2   (7.23×)  | 74.8→8.1   (9.23×)  | 149.2→14.7 (10.15×) | 298.0→27.3 (10.92×) | **466→42**   (**10.95×**) |
| x86-desktop  (20-core)  | 9.6→3.5   (2.74×) | 37.2→2.2   (16.91×) | 74.0→2.5   (29.60×) | 147.9→4.0  (36.98×) | 295.0→6.9  (42.75×) | **461→10**   (**44.74×**) |

**Notes:**

- The Proto path gains less than the Scaled path because its per-detection
  ROI kernel only touches `bbox_area × K` pixels — small at any N. The
  batched path always pays a full-plane `H × W × K` dequant + GEMM, so it
  only wins once aggregate ROI work exceeds that fixed cost.
- The Scaled path gains massively because the legacy kernel did
  `bbox_area × K × 4` ops per detection at output resolution (the ×4 from
  bilinear). The batched path does the heavy K-wide dot at proto resolution
  (160×160 = 25,600 vs 640×640 = 409,600 sample points → 16× fewer
  dot-product ops) and reduces the per-detection work to a cheap
  `bbox_area` bilinear upsample on the flat logit plane.
- The Proto regression at N=8 on rpi5-hailo (0.79×) and N=16 on
  imx8mp-frdm (0.89×) sit just above each platform's crossover. The
  threshold of 16 is a conservative cross-platform compromise; A76 and x86
  benefit from a lower threshold, A53 prefers a higher one. Tunable via
  the `BATCHED_GEMM_MIN_N_PROTO` constant.
- The Scaled path is a clear win on every tested platform from N=2
  upward, scaling cleanly to ~9–45× at N=100 depending on cache hierarchy
  and SIMD width.

### NumPy Interop Fast-Path

**Data collected:** no later than April 30, 2026.

`Tensor.from_numpy()` (and the implicit numpy → HAL conversions used by
`Decoder.decode_proto()` and friends) selects one of three paths in
`copy_numpy_to_tensor_dyn` (`crates/python-common/src/tensor.rs:339`) based on
the source array's strides:

| Path | Source layout | Strategy |
|---|---|---|
| 1 | Fully contiguous | Single `copy_from_slice` (memcpy), rayon-parallel ≥ 256 KiB |
| 2 | Strided with contiguous inner rows | Per-row memcpy iterating outer dimensions |
| 3 | Fully strided (no contiguous inner row) | Internal `np.ascontiguousarray()` materialisation, then Path 1 memcpy |

The Path 3 pattern matches the layout HailoRT returns natively: a
`(1, channels, anchors)` view obtained by `arr.transpose(0, 2, 1)`
over a `(1, anchors, channels)` backing buffer. Prior to PR #58, the
Path 3 branch iterated element-by-element over the strided ndarray
view, which broke vectorisation and incurred stride arithmetic per
load. The fix calls `np.ascontiguousarray()` internally, which uses
numpy's vectorized C strided→contig pass, then falls back to the
Path 1 memcpy.

**rpi5-hailo, `(1, 116, 8400)` f32 transposed view:**

| Variant | Time per call | Ratio vs fast path |
|---|---|---|
| Manual `np.ascontiguousarray + from_numpy(contig)` (legacy workaround) | ≈ 6.5 ms | 1.00× (baseline) |
| `from_numpy(strided)` automatic fast path (PR #58) | ≈ 6.5 ms | 1.0–1.5× (perf-sanity test bound) |
| `from_numpy(strided)` legacy element-wise loop | ≈ 27 ms | ≈ 4× slower |

**Implication for callers:** drop manual `np.ascontiguousarray()`
workarounds — the fast path is automatic. Pre-applying it above HAL
adds a redundant copy.

The behaviour is pinned by `test_from_numpy_hailort_shape` (correctness)
and `test_from_numpy_hailort_shape_perf_sanity` (≤ 1.5× slower than the
manual workaround) in `tests/test_tensor.py`.

---

## C API Preprocessing Benchmark (`bench_preproc`)

**Data collected:** March 23, 2026.

This section documents results from the C API preprocessing benchmark, which measures end-to-end `ef_image_processor_convert()` latency as seen by a C caller — including EGL/DMA-buf import, GPU dispatch, readback, and any tensor lifecycle overhead.

**Source:** historical `crates/capi/tests/bench_preproc.c` (removed with the monolith). C callers now use `ef_image_processor_convert` from `edgefirst-image-capi`.

### Test Configuration

| Parameter | Value |
|-----------|-------|
| Input | 1920×1080 NV12 or YUYV (DMA-buf) |
| Output | 640×640 letterbox |
| Warmup | 5 iterations (unmeasured) |
| Measured | 100 iterations |
| Reported | Avg, Min, Max (ms) |

The benchmark exercises six format paths (NV12/YUYV × RGBA/RGB/PlanarRgb, each in u8 and i8 variants), then adds three lifecycle scenarios: recreating the output tensor per frame, chaining two convert calls, and rotating through a four-buffer pool.

### Cross-Platform Summary

Key averages for the most common format paths (1080p → 640×640 letterbox):

| Conversion | i.MX 95 (Mali) | i.MX 8MP (Vivante) | x86 (GTX 1080 PBO) |
|------------|---------------:|-------------------:|-------------------:|
| NV12→RGBA | 1.52 ms | 3.39 ms | 1.22 ms |
| NV12→RGB | 3.68 ms | 14.40 ms | 1.03 ms |
| NV12→PlanarRgb | 3.67 ms | 17.51 ms | 1.21 ms |
| YUYV→RGBA | 1.12 ms | 1.72 ms | 1.51 ms |
| YUYV→RGB | 3.32 ms | 11.95 ms | 1.44 ms |
| YUYV→PlanarRgb | 2.29 ms | 5.62 ms | 1.58 ms |
| **Recreate tensor/frame** | **5.00 ms** | **5.61 ms** | **1.23 ms** |
| **Buffer pool (4 bufs)** | **1.58 ms** | **3.44 ms** | **1.27 ms** |

> **Key insight:** NV12→RGB and NV12→PlanarRgb are 14–20 ms on i.MX 8MP because these paths trigger CPU fallback on Vivante GC7000UL (NV12→planar is blocked due to GPU hang, packed RGB is 3–4× slower than G2D). On i.MX 95 (Mali) and x86 (PBO), all paths stay under 5 ms.

### Per-Platform Detail

#### i.MX 95-EVK (Mali G310, single-pass GL, DMA-buf)

| Benchmark | Avg (ms) | Min (ms) | Max (ms) |
|-----------|----------|----------|----------|
| NV12→RGBA | 1.52 | 1.43 | 1.83 |
| NV12→RGBA I8 | 1.54 | 1.43 | 2.93 |
| NV12→RGB | 3.68 | 3.50 | 4.00 |
| NV12→RGB I8 | 4.95 | 4.72 | 5.78 |
| NV12→PlanarRgb | 3.67 | 3.39 | 4.22 |
| NV12→PlanarRgb I8 | 3.65 | 3.38 | 4.09 |
| YUYV→RGBA | 1.12 | 1.05 | 1.17 |
| YUYV→RGBA I8 | 1.23 | 1.15 | 1.32 |
| YUYV→RGB | 3.32 | 3.13 | 3.61 |
| YUYV→RGB I8 | 4.68 | 4.39 | 5.30 |
| YUYV→PlanarRgb | 2.29 | 2.21 | 2.48 |
| YUYV→PlanarRgb I8 | 2.60 | 2.55 | 2.75 |
| Recreate tensor per frame | 5.00 | 4.64 | 5.43 |
| Chained (NV12→RGBA→PlanarRgb) | 4.12 | 4.00 | 4.54 |
| Buffer pool (4 bufs rotating) | 1.58 | 1.48 | 1.70 |

#### i.MX 8M Plus EVK-06 (Vivante GC7000UL, DMA-buf)

| Benchmark | Avg (ms) | Min (ms) | Max (ms) |
|-----------|----------|----------|----------|
| NV12→RGBA | 3.39 | 3.09 | 3.79 |
| NV12→RGBA I8 | 3.29 | 3.13 | 3.81 |
| NV12→RGB | 14.40 | 13.06 | 15.86 |
| NV12→RGB I8 | 18.00 | 16.64 | 18.89 |
| NV12→PlanarRgb | 17.51 | 16.84 | 25.29 |
| NV12→PlanarRgb I8 | 19.75 | 18.64 | 26.45 |
| YUYV→RGBA | 1.72 | 1.66 | 1.91 |
| YUYV→RGBA I8 | 1.70 | 1.63 | 1.87 |
| YUYV→RGB | 11.95 | 10.68 | 12.69 |
| YUYV→RGB I8 | 15.01 | 13.85 | 16.20 |
| YUYV→PlanarRgb | 5.62 | 5.24 | 6.32 |
| YUYV→PlanarRgb I8 | 5.82 | 5.31 | 6.68 |
| Recreate tensor per frame | 5.61 | 5.01 | 6.70 |
| Chained (NV12→RGBA→PlanarRgb) | 8.53 | 8.03 | 9.98 |
| Buffer pool (4 bufs rotating) | 3.44 | 3.15 | 4.11 |

> **Note:** NV12→RGB and NV12→PlanarRgb are 14–20 ms because these paths hit CPU fallback on Vivante (NV12→planar is blocked at the GL layer; packed RGB uses G2D which is slower than on Mali). For latency-sensitive pipelines on i.MX 8MP, prefer NV12→RGBA (3.4 ms) and rely on the VX Delegate CameraAdaptor for the final layout conversion inside the NPU graph.

#### x86 Desktop (NVIDIA GTX 1080, PBO path)

| Benchmark | Avg (ms) | Min (ms) | Max (ms) |
|-----------|----------|----------|----------|
| NV12→RGBA | 1.22 | 1.07 | 1.92 |
| NV12→RGBA I8 | 1.51 | 1.36 | 2.51 |
| NV12→RGB | 1.03 | 0.94 | 2.45 |
| NV12→RGB I8 | 1.12 | 1.02 | 1.57 |
| NV12→PlanarRgb | 1.21 | 1.08 | 1.73 |
| NV12→PlanarRgb I8 | 1.25 | 1.16 | 3.65 |
| YUYV→RGBA | 1.51 | 1.41 | 2.15 |
| YUYV→RGBA I8 | 1.97 | 1.69 | 2.65 |
| YUYV→RGB | 1.44 | 1.33 | 3.66 |
| YUYV→RGB I8 | 1.49 | 1.37 | 2.88 |
| YUYV→PlanarRgb | 1.58 | 1.45 | 2.13 |
| YUYV→PlanarRgb I8 | 1.67 | 1.51 | 4.26 |
| Recreate tensor per frame | 1.23 | 1.10 | 2.09 |
| Chained (NV12→RGBA→PlanarRgb) | 1.47 | 1.34 | 2.14 |
| Buffer pool (4 bufs rotating) | 1.27 | 1.12 | 3.01 |

> **Note:** All format paths are 1.0–2.0 ms on this platform. The recreate-tensor penalty is negligible (1.0×) because the PBO path does not use `EGLImage` — output tensors are bound directly as PBO destinations so there is no EGL image cache involved.

### Tensor Reuse Impact

**Data collected:** March 23, 2026.

Recreating the output tensor on every frame forces a new DMA-buf allocation, a new `EGLImage` import, and a new `GL_TEXTURE_EXTERNAL_OES` binding for that buffer. On EGLImage-based platforms (DMA-buf path), this cache miss dominates — the raw GPU work for the conversion itself is not the bottleneck.

| Platform | Reuse avg | Recreate avg | Penalty | Buffer pool avg | Pool vs. reuse |
|----------|----------:|-------------:|--------:|----------------:|---------------:|
| i.MX 95 (Mali) | 1.52 ms | 5.00 ms | **3.3×** | 1.58 ms | 1.04× |
| i.MX 8MP (Vivante) | 3.39 ms | 5.61 ms | **1.7×** | 3.44 ms | 1.01× |
| x86 (GTX 1080 PBO) | 1.22 ms | 1.23 ms | **1.0×** | 1.27 ms | 1.04× |

The reuse baseline uses a single source tensor held alive across all 100 frames. The recreate variant calls `ef_tensor_free` and `ef_image_processor_create_image` on the **source** tensor every frame before converting (the destination tensor is reused). The buffer pool variant rotates through four pre-allocated source tensors in round-robin order (simulating a V4L2 buffer pool with multiple frames in flight).

**Buffer pool matches single-tensor reuse on both embedded platforms** (1.01–1.04×). This confirms that the EGL image cache works correctly as long as the same buffer objects are reused — the pool size does not matter as long as each buffer is seen again before its cache entry is evicted. The recreate penalty is entirely attributable to EGL import overhead, not to DMA-buf allocation itself.

**The penalty is zero on PBO** (x86 desktop) because `PboTensor` uses `glBindBuffer` on a pre-allocated PBO, with no `EGLImage` lifecycle. Recreating a PBO tensor is still cheaper than an EGL import on Mali/Vivante.

#### Why This Matters for Embedded Pipelines

A 30 fps camera pipeline has a 33 ms per-frame budget. On i.MX 95:

- Single `convert()` with tensor reuse: **1.5 ms** (4.5% of budget)
- Single `convert()` with recreated tensor: **5.0 ms** (15% of budget) — a 3.5 ms waste
- Chained two-step pipeline (NV12→RGBA→PlanarRgb) with reuse: **4.1 ms** (12% of budget)
- Same chained pipeline if both output tensors are recreated: ~**10 ms** (30% of budget)

On i.MX 8MP, where the per-convert budget is already tighter due to Vivante driver characteristics, the same two-step chain with recreated tensors consumes ~**11 ms** — one third of the entire 33 ms frame budget before inference even begins.

**Conclusion: tensor reuse is not optional on embedded. Allocate output tensors once at pipeline startup and reuse them every frame. Use a buffer pool when multiple frames are in flight concurrently.**

### Running `bench_preproc`

```bash
# Cross-compile the modular C libraries for aarch64
cargo build --release --target aarch64-unknown-linux-gnu \
  --manifest-path crates/image-capi/Cargo.toml --target-dir target
```

The historical `bench_preproc` binary shipped with the monolith and is gone.
C callers now link `libedgefirst_image` and call `ef_image_processor_convert`.

The image library requires a DMA-heap device (`/dev/dma_heap/linux,cma` or `/dev/dma_heap/system`) and an EGL display. On x86 with NVIDIA, it automatically falls back to the PBO path.

> **CI environments:** Set `EDGEFIRST_FORCE_BACKEND=cpu` to skip software GL
> detection overhead. Without this, the GL backend will attempt EGL init,
> detect llvmpipe/swrast, and fall back to CPU — adding ~200ms to startup.

---

## Decode → Letterbox Pipeline Benchmark (`decode_pipeline_benchmark`)

This section documents the end-to-end JPEG decode → GPU letterbox convert
pipeline using the zero-allocation, strided-buffer pattern. The input tensor
is allocated larger than all test images so that the JPEG decoder writes into
a strided sub-region; the `ImageProcessor::convert()` then performs a
letterbox resize into a 640×640 model-input tensor.

**Source:** `crates/image/examples/pipeline_demo.rs`,
`crates/image/benches/decode_pipeline_benchmark.rs`

**Key design:** All tensors are allocated once during init. After warmup, the hot loop performs **zero heap allocations**. This was verified on May 17, 2026 (see below) via `strace` filtering for `brk` and `MAP_ANONYMOUS` mmap calls during the `HOT LOOP START/END` markers.

**Memory modes:** input and output tensors come from `ImageProcessor::create_image`. The input tensor is DMA-BUF on the i.MX boards, rpi5-hailo, iq9075-evk, sl1680-luna, rk3588-cm3588 and mt8390-tungsten, and PBO on jetson-orin-nano and x86-desktop. The NV12 cells decode with V4L2 on imx95-pro, imx95-evk and mt8390-tungsten and on the CPU elsewhere; the fused-RGB cells decode on the CPU on every board.

### Results (collected 2026-12-30)

Medians over 100 iterations after 10× warmup per combination, from the `decode_pipeline` case of the December 30, 2026 capture. Decode, Convert and Total are three separately timed cells (`pipeline_decode`, `pipeline_convert`, `pipeline_full`) with the decoder writing native NV12; Total is not the sum of the other two. Fused-RGB total is `rgb_pipeline_full`, the same pipeline with the decoder writing packed RGB. The convert runs on the backend the processor selects.

| Platform | Image | Output | Decode | Convert | Total | Fused-RGB total |
|----------|-------|--------|-------:|--------:|------:|----------------:|
| imx8mp-frdm | zidane 1280×720 | HWC | 6,643 µs | 5,582 µs | 12,544 µs | 17,244 µs |
| imx8mp-frdm | giraffe 640×640 | HWC | 6,461 µs | 5,675 µs | 12,475 µs | 15,350 µs |
| imx8mp-frdm | zidane 1280×720 | CHW (planar) | 6,662 µs | 7,109 µs | 14,126 µs | 18,919 µs |
| imx8mp-frdm | giraffe 640×640 | CHW (planar) | 6,454 µs | 6,804 µs | 13,664 µs | 17,455 µs |
| imx8mp-evk | zidane 1280×720 | HWC | 6,665 µs | 5,801 µs | 12,907 µs | 17,302 µs |
| imx8mp-evk | giraffe 640×640 | HWC | 6,477 µs | 5,656 µs | 12,665 µs | 15,349 µs |
| imx8mp-evk | zidane 1280×720 | CHW (planar) | 6,718 µs | 6,841 µs | 14,252 µs | 18,738 µs |
| imx8mp-evk | giraffe 640×640 | CHW (planar) | 6,468 µs | 6,505 µs | 13,788 µs | 16,964 µs |
| imx95-pro | zidane 1280×720 | HWC | 2,837 µs | 1,037 µs | 4,047 µs | 8,653 µs |
| imx95-pro | giraffe 640×640 | HWC | 1,420 µs | 1,163 µs | 2,736 µs | 7,662 µs |
| imx95-pro | zidane 1280×720 | CHW (planar) | 2,834 µs | 1,438 µs | 4,425 µs | 9,155 µs |
| imx95-pro | giraffe 640×640 | CHW (planar) | 1,422 µs | 1,647 µs | 3,282 µs | 8,128 µs |
| imx95-evk | zidane 1280×720 | HWC | 2,834 µs | 1,011 µs | 4,010 µs | 8,666 µs |
| imx95-evk | giraffe 640×640 | HWC | 1,425 µs | 1,156 µs | 2,719 µs | 7,624 µs |
| imx95-evk | zidane 1280×720 | CHW (planar) | 2,834 µs | 1,412 µs | 4,423 µs | 9,064 µs |
| imx95-evk | giraffe 640×640 | CHW (planar) | 1,426 µs | 1,602 µs | 3,248 µs | 8,106 µs |
| rpi5-hailo | zidane 1280×720 | HWC | 2,054 µs | 1,135 µs | 3,220 µs | 4,703 µs |
| rpi5-hailo | giraffe 640×640 | HWC | 2,123 µs | 1,227 µs | 3,364 µs | 4,247 µs |
| rpi5-hailo | zidane 1280×720 | CHW (planar) | 2,057 µs | 1,916 µs | 3,999 µs | 5,506 µs |
| rpi5-hailo | giraffe 640×640 | CHW (planar) | 2,112 µs | 2,010 µs | 4,132 µs | 5,024 µs |
| jetson-orin-nano | zidane 1280×720 | HWC | 2,549 µs | 630 µs | 3,611 µs | 4,088 µs |
| jetson-orin-nano | giraffe 640×640 | HWC | 2,746 µs | 429 µs | 3,348 µs | 3,853 µs |
| jetson-orin-nano | zidane 1280×720 | CHW (planar) | 2,660 µs | 793 µs | 3,641 µs | 4,464 µs |
| jetson-orin-nano | giraffe 640×640 | CHW (planar) | 2,754 µs | 758 µs | 3,683 µs | 4,212 µs |
| iq9075-evk | zidane 1280×720 | HWC | 1,944 µs | 264 µs | 2,781 µs | 3,605 µs |
| iq9075-evk | giraffe 640×640 | HWC | 2,144 µs | 232 µs | 2,944 µs | 3,398 µs |
| iq9075-evk | zidane 1280×720 | CHW (planar) | 1,945 µs | 321 µs | 2,843 µs | 3,723 µs |
| iq9075-evk | giraffe 640×640 | CHW (planar) | 2,145 µs | 289 µs | 2,990 µs | 3,507 µs |
| sl1680-luna | zidane 1280×720 | HWC | 3,739 µs | 1,277 µs | 5,307 µs | 6,563 µs |
| sl1680-luna | giraffe 640×640 | HWC | 3,905 µs | 1,130 µs | 5,296 µs | 5,859 µs |
| sl1680-luna | zidane 1280×720 | CHW (planar) | 3,752 µs | 1,425 µs | 5,414 µs | 7,038 µs |
| sl1680-luna | giraffe 640×640 | CHW (planar) | 3,931 µs | 1,375 µs | 5,556 µs | 6,418 µs |
| rk3588-cm3588 | zidane 1280×720 | HWC | 2,143 µs | 384 µs | 2,492 µs | 3,293 µs |
| rk3588-cm3588 | giraffe 640×640 | HWC | 2,276 µs | 357 µs | 2,601 µs | 2,956 µs |
| rk3588-cm3588 | zidane 1280×720 | CHW (planar) | 2,149 µs | 413 µs | 2,530 µs | 3,341 µs |
| rk3588-cm3588 | giraffe 640×640 | CHW (planar) | 2,281 µs | 389 µs | 2,634 µs | 2,996 µs |
| mt8390-tungsten | zidane 1280×720 | HWC | 1,848 µs | 757 µs | 3,118 µs | 4,199 µs |
| mt8390-tungsten | giraffe 640×640 | HWC | 1,306 µs | 885 µs | 2,572 µs | 3,784 µs |
| mt8390-tungsten | zidane 1280×720 | CHW (planar) | 1,770 µs | 1,061 µs | 3,307 µs | 4,297 µs |
| mt8390-tungsten | giraffe 640×640 | CHW (planar) | 1,306 µs | 1,170 µs | 2,816 µs | 3,931 µs |
| x86-desktop | zidane 1280×720 | HWC | 973 µs | 137 µs | 1,250 µs | 1,530 µs |
| x86-desktop | giraffe 640×640 | HWC | 1,140 µs | 113 µs | 1,365 µs | 1,626 µs |
| x86-desktop | zidane 1280×720 | CHW (planar) | 980 µs | 144 µs | 1,344 µs | 1,565 µs |
| x86-desktop | giraffe 640×640 | CHW (planar) | 1,138 µs | 132 µs | 1,487 µs | 1,667 µs |

### Zero-Allocation Verification (2026-05-17)

| Platform | Memory | Heap allocs in hot loop | Notes |
|----------|--------|------------------------:|-------|
| imx8mp-frdm | DMA-BUF | 0 | 1,400 MAP_SHARED mmap (DMA-BUF map/unmap for GPU, expected) |
| imx95-frdm | DMA-BUF | 0¹ | 1 `PROT_NONE` 64MB reservation (GPU address space, not heap) |
| rpi5-hailo | DMA-BUF | 0 | 1,400 MAP_SHARED mmap (DMA-BUF map/unmap for GPU, expected) |
| x86-desktop | CPU/Heap | 0 | Verified with `EDGEFIRST_FORCE_BACKEND=cpu` |

¹ The single `mmap(PROT_NONE, 64MB)` on imx95 is a GPU driver virtual
address space reservation with no read/write permissions — not a heap
allocation.

### Cross-Platform Analysis

- **Decode time depends on the board.** The 720p decode to NV12 (HWC cell) reads 6.6–6.7 ms on the Cortex-A53 boards, 3.7 ms on sl1680-luna, 2.8 ms on the i.MX 95 boards (which have the mxc-jpeg hardware decoder, see [§ Hardware decoders](#hardware-decoders)), 1.8–2.5 ms on rpi5-hailo, jetson-orin-nano, iq9075-evk, rk3588-cm3588 and mt8390-tungsten, and 1.0 ms on x86-desktop.
- **Total against Decode plus Convert.** The 720p HWC Total reads within 6% of the sum of its two stages on the i.MX boards, rpi5-hailo, sl1680-luna and rk3588-cm3588, and 13–26% above it on x86-desktop, jetson-orin-nano, mt8390-tungsten and iq9075-evk. The largest gap is on iq9075-evk, 2.8 ms against 1.9 ms and 0.3 ms.
- **Fused RGB decode costs more end to end than native NV12** in every cell of the table, most in proportion on the i.MX 95 boards (8.7 ms against 4.0 ms for 720p HWC).
- **Strided input overhead**: The strided decode (1280-wide tensor for
  640-wide images) adds no measurable overhead to convert — the GPU shader
  reads only the valid region via `src_rect`.

---

## Known Benchmark Gaps

### Missing Platforms

1. **maivin** — Primary production target (Torizon 7, same SoC as imx8mp-frdm). Pending Torizon image with benchmark tooling.

2. **imx95-frdm** — Older captures only; imx95-pro is the FRDM i.MX 95 board measured on December 30, 2026.

### Missing Buffer Strategy Coverage

3. **No forced Sync (memcpy) benchmarks** — No benchmark of the Sync fallback (`glTexImage2D`/`glReadPixels` memcpy) to quantify the overhead of non-zero-copy GPU upload/readback. Linux Memcpy Throughput is not published either.

<!-- -->

6. **No PBO captures on DMA-buf platforms** — This file does not compare DMA-buf with PBO on any board.

### Known Performance Issues

The driver, OS and hardware bugs and slow paths the HAL works around are in [ISSUES.md](ISSUES.md). The items here link their issue where they have one.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/301 -->
8. **NV12→planar GPU hang on Vivante GC7000UL** — A galcore bug hangs the GPU when an NV12 import is drawn straight to planar RGB. The HAL never issues that single-pass draw: NV12, NV16 and NV24 to planar render through an RGBA intermediate on every GPU (see [crates/image/ARCHITECTURE.md § NV12/NV16/NV24 → PlanarRgb two-pass render](crates/image/ARCHITECTURE.md#nv12nv16nv24--planarrgb-two-pass-render)). See [#301](https://github.com/EdgeFirstAI/hal/issues/301).

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/343 -->
9. **rpi5-hailo GL planar at 4K is slow** — A 4K YUYV→8BPS letterbox to 640×640 takes 33.5 ms on Mesa V3D GL, against 11.4 ms on the CPU. The same letterbox from NV12 reads 5.8 ms on GL. These cells are in `pipeline-opengl.json` and `pipeline-cpu.json`; the 4K table has no planar column. The bottleneck appears to be in Mesa V3D's MRT path when combined with high-resolution YUYV texture sampling. See [#343](https://github.com/EdgeFirstAI/hal/issues/343).

10. **i.MX 8M Plus GL packed RGB uses two passes** — Vivante GC7000UL OpenGL does not support packed RGB output natively, so the shader renders to an RGBA intermediate and then packs to RGB. On imx8mp-frdm the 1080p YUYV→RGB letterbox to 640×640 reads 9.8 ms on GL against 4.0 ms on G2D, and the same-size 1080p YUYV→RGB convert reads 21.2 ms against 11.1 ms on G2D and 2.8 ms on the CPU.

11. **rpi5-hailo GL packed RGB uses two passes** — Mesa V3D renders to an RGBA intermediate and then packs. A 1080p YUYV→RGB letterbox is faster on GL (2.2 ms) than on the CPU (3.6 ms); the same-size 1080p convert is slower (5.7 ms against 3.2 ms).

<!-- -->

18. **i.MX 8M Plus GL is slower than G2D, and in places slower than the CPU, on resampled YUYV** — Median GL / G2D / CPU times to RGBA across the two i.MX 8M Plus boards:

    | YUYV source → destination | GL | G2D | CPU |
    |---------------------------|----|-----|-----|
    | 1080p → 640×640 letterbox | 8.4–8.5 ms | 3.1–3.3 ms | 7.0–7.1 ms |
    | 720p → 640×640 letterbox | 8.1–8.4 ms | 2.3–2.8 ms | 5.5–5.6 ms |
    | 4K → 640×640 letterbox | 8.1–8.4 ms | 4.5–4.9 ms | 16.1–16.2 ms |
    | 1080p → 1280×720 | 17.1–17.3 ms | 5.7–5.8 ms | 13.1–13.4 ms |
    | 4K → 1280×720 | 27.2 ms | 10.2–10.4 ms | 22.7–23.1 ms |
    | 4K → 1280×1280 letterbox | 28.1–28.4 ms | 11.5–11.6 ms | 23.9–24.1 ms |

    For an NV12 720p source letterboxed to 640×640, GL reads 3.7–3.8 ms, G2D 2.6–2.7 ms and the CPU 5.6–5.7 ms. `ConvertMode::Fast` changes the GL route for some BT.601 limited-range YUYV downscales and is not measured in this file.

19. **GL is slower than the CPU for many same-size conversions** — In every measured column on imx8mp-frdm, imx8mp-evk, jetson-orin-nano and sl1680-luna (for example 1080p YUYV→RGB on imx8mp-frdm: 21.2 ms on GL, 2.8 ms on the CPU), in six of eight columns on rpi5-hailo and four of six on x86-desktop, and for some destinations on the other boards. See [§ Format Conversion](#format-conversion-same-size-no-resize).

20. **Forced GL mask rendering is slow on Vivante and PowerVR** — `draw_proto_masks` forced to GL reads 76.5–76.9 ms on the i.MX 8M Plus against 8.1–8.4 ms on the CPU; the unforced call reads 3.5–4.0 ms. On sl1680-luna GL is slower than the CPU in all three columns of the mask table.

### Missing Format Coverage

12. **No Mesa x86_64 GL capture** — x86-desktop uses the NVIDIA driver.

13. **No NV16 or NV24 cells in the published tables.**

<!-- -->

21. **Features without published numbers** — `ConvertMode::Fast`, MM21 sources, F16 and F32 destinations, channel-first int8 protos, 1080p → 720p resize and 1280×1280 model inputs.

### Missing Scenarios

14. **No PBO tensor allocation benchmarks** — Tensor allocation benchmarks cover Mem, SHM, and DMA but not PBO (which requires GL context).

15. **No full camera → inference → mask render benchmark.**

<!-- -->

17. **mbp-m2-max rows are an older capture** — The GL rows were collected before the shared GL engine and cover only same-size YUYV→RGBA; blank cells mean not measured, not unsupported.

<!-- -->

22. **One unpinned run per board** — Cells on rk3588-cm3588, mt8390-tungsten and iq9075-evk can vary severalfold between runs; see the scope note.

---

## Changelog

| Version | Date | Changes |
|---------|------|---------|
| 3.19 | 2026-12-30 | Fleet capture of fat-LTO bench bundles of the HAL development tree following 0.42.1, containing every change listed under Unreleased in CHANGELOG.md except the OpenGL re-import of a re-tagged YUV buffer, with the `performance` CPU governor on imx8mp-frdm, imx8mp-evk, imx95-pro, imx95-evk, rpi5-hailo, jetson-orin-nano, iq9075-evk, sl1680-luna, rk3588-cm3588, mt8390-tungsten and x86-desktop. Regenerated the Buffer Infrastructure, Letterbox, Format Conversion, Decoder Post-Processing, Mask Rendering, decode pipeline and NV conversion-path tables. sl1680-luna, rk3588-cm3588 and mt8390-tungsten are in the fleet tables, imx95-pro replaces imx95-frdm, and the single-board SL1680 and RK3588 sections are removed. The letterbox planar column is filled from the 8BPS cells, and the mask comparison reports fused GL against the unforced `draw_proto_masks` call. Added Target Platforms entries for imx95-pro and mt8390-tungsten, updated the software versions of the measured boards, added kernel tier tables for ten ARM boards, YUYV→NV12 columns, a table of contents and capture dates for older sections, and revised the scope note, table prose and Known Gaps. |
| 3.18 | 2026-12-16 | Added the rk3588-cm3588 Target Platforms entry and a Rockchip RK3588 results section from a single-board capture (Buffer Infrastructure, Letterbox, Format Conversion, Decoder Post-Processing, Mask Rendering); added rk3588-cm3588 to the table generator's board lists. |
| 3.17 | 2026-12-08 | Added the sl1680-luna Target Platforms entry and a Synaptics SL1680 results section from a single-board capture (Buffer Infrastructure, Letterbox, Format Conversion, Decoder Post-Processing, Mask Rendering); added sl1680-luna to the table generator's board lists. |
| 3.16 | 2026-11-03 | Fleet re-collection on the `edgefirst-kernels` branch (fat LTO) across imx8mp-frdm, imx8mp-evk, imx95-frdm, imx95-evk, rpi5-hailo, jetson-orin-nano, iq9075-evk and x86-desktop. The Buffer Infrastructure, Letterbox, Format Conversion, Decoder Post-Processing and Mask Rendering tables were regenerated from that JSON. Added Target Platforms entries for imx8mp-evk, imx95-evk and iq9075-evk, and refreshed the OS, BSP, RAM and GPU-driver entries of the existing boards from the boards themselves. New section, Decoder NEON Tiers and `edgefirst-kernels`, covering the CPU tier per board, a branch-vs-`main` decoder table and `kernels_benchmark` tables per board. Added `kernels_benchmark` to Benchmark Binaries. |
| 3.15 | 2026-08-15 | Response to this round's review: standardize accuracy measurement on TurboJPEG `islow` and remove `djpeg` from the measurement path. Blocking: `djpeg` retired entirely — `stb_bench`/`wuffs_bench` gained a `--parity` mode (dlopen'd `islow`, no CLI, shared via `cbench.h`) replacing the old ad hoc "measured against djpeg" doc-comment claims with real, reproducible, in-process numbers across all six corpora (stb: max&#124;Δ&#124; 3, mean 0.012–0.058; Wuffs: bit-exact on every corpus); `rgb_parity` generalized (`--engine edgefirst-accurate&#124;edgefirst-fast&#124;zune&#124;image&#124;turbo-ifast`, `--reference matched&#124;accurate`, `--yplane`) so `islow` is the single accuracy reference for every arm, `islow` never measured against itself. New Table A (conformance, matched filter class) / Table B (accuracy cost, always vs accurate `islow`) close the two previously-unmeasured coverage gaps the review flagged: EdgeFirst's 4:4:4 direct-write RGB path (52.0 dB vs `islow`, isolated to colour-conversion rounding — no chroma resampling involved on a 4:4:4 source, so this also reframes the box-upsample path's ~51 dB figure as mostly a colour-conversion cost, not a chroma-upsample one) and EdgeFirst's native YUV/Y-plane path (57.3 dB, tighter than RGB as expected with colour conversion removed). Confirmed decisions: zune-jpeg and the `image` crate both stay as separate arms (measured wrapper overhead 5.3–22.7% across all six boards, exceeding round-to-round spread on five of six); `make-coco-yuv420.sh`'s corpus-generation `djpeg&#124;cjpeg` use is out of scope (one-time, not a measurement path). **Fast-class matched sweep completed**: extended from 3 boards × 2 corpora to all 6 boards × 3 native-4:2:0 corpora — confirms the single loss cell (`imx8mp-frdm`/CLIC 4:2:0, 0.96×) and, newly measured, its recovery on the DRI corpus (1.09×), exactly the outcome predicted but not yet checked in v3.14. `orin-nano` reachable directly again (missing `libturbojpeg`, fixed via `apt install libturbojpeg0-dev`) — no longer needs the stand-in unit; re-confirmed within noise against the existing published board table. Full AWS Batch 30-job matrix re-run (fresh instances, same image, no codec change) — re-confirms the published cloud table within measurement noise on every spot-checked cell. Medium: qualified "no loss cell" inline (one clause: "against turbo's default configuration"); reframed the in-order/out-of-order discussion as two distinct mechanisms (in-order-ARM headroom; x86's mature SIMD closing the gap from the comparator's side) rather than one axis with an exception; added an explicit RGB quoting rule (matched tables, not the fancy-upsample ones, are what claims should cite) alongside the existing IDCT one. |
| 3.14 | 2026-08-14 | Response to `docs/BENCHMARKS_JPEG_REVIEW_v3.13.md` — the pre-tag release checklist. Blocking: built a pixel-parity harness (`benchmarks/modules/rgb_parity`, dlopen-linked against libjpeg-turbo) comparing EdgeFirst's box-upsample RGB against turbo `TJFLAG_FASTUPSAMPLE`, including a phase-shift diagnostic (does a ±1px shift ever score better than zero-shift, the direct signature of a replication-phase bug); across all four local native-4:2:0 corpora, 0 images out of 720 total show a shift beating zero-shift, and worst-case PSNR is 51.2–51.3 dB (max\|Δ\| 3) — the phase is confirmed correct, closing the item as measured rather than assumed. Also fixed: `set_output_format(Some(Rgb))` on a source that is neither 4:4:4-equivalent nor native 4:2:0 (4:2:2, 4:1:1, greyscale) now returns `CodecError::UnsupportedFormat` instead of silently substituting the native NV12/NV16/Grey format — closes a real silent-substitution gap the review identified (item #3), covered by a new integration test. Added `expand_row_2x`/`write_rgb_rows_420` unit tests at `1×1`, odd×even, even×odd, and odd×odd (item #2). Added `ChromaUpsample` (`#[non_exhaustive]`, `Box` only for now) and `ImageDecoder::set_chroma_upsample` so a future fancy-upsample mode is an additive enum variant, not a breaking API change (item #4). Added direct (non-dispatch) parity tests for the SSE4.1 and NEON fused-RGB block kernels — the prior test only ever exercised whichever tier the CI/dev host's own CPU happened to select (item #5). Measurement gating the tag: re-ran the fast-class RGB comparison against matched `ifast + TJFLAG_FASTUPSAMPLE` (item #6, 3 boards × 2 corpora, targeted at where the accurate class already showed a loss) — found a real loss cell on `imx8mp-frdm`/CLIC 4:2:0 (**0.96×**, non-overlapping round spreads), the largest matched-comparator loss either accuracy class has shown; the same in-order-core effect already accepted for the accurate class, published as-is rather than treated as a pre-tag blocker, per the review's own "publish as-is" option. |
| 3.13 | 2026-08-14 | Response to `docs/BENCHMARKS_JPEG_REVIEW_v3.12.md`. Blocking: added the matched-accuracy-class turbo comparison the review asked for — a `TJFLAG_FASTUPSAMPLE` (box/nearest-neighbour, same IDCT accuracy class) column alongside every RGB-arm `islow`/fancy-upsample table, boards and AWS. This surfaces a real, previously-hidden result: on the two in-order cores (A53, A55), EdgeFirst's RGB lead over turbo collapses to near-parity or a narrow **loss** (0.97×–0.98×) on two of three native-4:2:0 corpora once turbo's own box upsample is the comparison, though EdgeFirst stays ahead on the DRI corpus on those same boards and on every out-of-order core (boards and all five AWS queues) throughout. High: resolved the turbo-version "confound" the review flagged (packaged-turbo-version appeared correlated with EdgeFirst's lead size) by source-building libjpeg-turbo 3.1.2 and A/B-testing it same-host, same-kernel against the packaged build via a new `EDGEFIRST_TURBOJPEG_LIB` override — on 4 physical boards plus an AWS Graviton4 control, the source build is within measurement noise of packaged turbo everywhere (largest delta 2.7%, on the one board already close to target version); documented the better-supported explanation (in-order vs out-of-order core class, consistent with this project's existing JPEG entropy-decode tier-gating). Medium: added a macOS QoS scheduling hint (`pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE)`, advisory-only — macOS has no accessible core-affinity API) plus a 5-round default (up from 3) to the mbp-m2-max local runner, cutting its worst observed cross-round spread from 7.7% to 6.6% (7.0%→2.9% on the specific arm the review flagged); re-captured mbp-m2-max's full six-corpus sweep under the new protocol. Also: added container/build provenance capture (compiler, rustc, packaged-turbo package+version, base-image OS release) to every AWS Batch job's output, confirming the container's packaged turbo (2.1.5-2, Debian bookworm) is a distinct dimension from the AL2023 EC2 host AMI the review asked to disambiguate. |
| 3.12 | 2026-08-14 | Response to the v3.11 pre-publication review (`docs/BENCHMARKS_JPEG_REVIEW_v3.11.md`). Blocking: v0.22.1 `Image Codec Decode` JPEG rows marked superseded in place; nvJPEG June-vs-August conclusions reconciled (pre-optimization CPU baseline / single fixture vs corpus / full `load_image` vs decode-only); the "two releases behind" banner scoped to the GL/preprocessing matrix only. High: implemented the fused native-4:2:0→RGB decode path (`write_rgb_rows_420`, box chroma upsample) that was the one previously-unmeasured cell a libjpeg-turbo-literate reader would expect EdgeFirst to lose on — it wins everywhere instead, including a fast-class sweep with no loss cell; measured zune's `neon` feature is genuinely engaged (1.16–1.20× A/B on rpi5-hailo, not inferred from a features table); measured Wuffs' RGB row is on its 3-byte swizzle slow path (1.52–1.59× behind its native 4-byte output); published per-board libjpeg-turbo version/package-source/compiler table (none of the five original hosts actually run turbo 3.2+). Medium: added a Max-spread column to the headline table (and corrected the "sub-1%" prose it was previously not measuring); unified ratio (not percentage) framing throughout with YUV/RGB labels; quantified the zune greyscale-skip asymmetry at exactly zero images in the n=200 sample; ran a second independently-launched AWS instance per queue (bounds instance-bin variance at ≤0.6% on 4/5 queues, confirms a real ~7% effect on the m7i queue that barely moves the published ratio); added `mbp-m2-max` to the eight-arm sweep (largest accurate-class lead of any board, 1.41×). Follow-up same revision: rebuilt and pushed the multi-arch `edgefirst-hal-jpeg-bench` container against the fused-RGB codec and re-ran the full 30-job AWS Batch matrix (5 queues × 6 corpora, not just the val2017 headline) — EdgeFirst fastest in every cloud cell, YUV and RGB, on every corpus; the prior revision's m7i cross-corpus DRI anomaly does not reproduce on a fresh, all-corpora capture (every queue now shows a physically sensible positive DRI penalty). |
| 3.11 | 2026-08-13 | JPEG decode section re-captured and expanded for publication: eight arms (stb_image and Wuffs added, both pixel-parity-verified against djpeg accurate — Wuffs bit-exact, stb ±3 LSB), median-of-3-interleaved-rounds protocol with per-round spread, mean, and nonparametric 95% median CIs, identical strided image selection for every arm, and per-host build/run provenance. New sections: control corpora (val2017-yuv420 / lossless val2017-dri / CLIC 2025 4:2:0+4:4:4+DRI — the zune-vs-turbo gap is shown to be general, not corpus-driven, and the DRI claim is measured), AWS cloud baselines (Graviton2/3/4, Sapphire Rapids, Genoa — EdgeFirst fastest in every cell, largest leads on Graviton), hardware decoders (i.MX 95 V4L2 decode-only + full-res NV*→RGB second pass via CPU/GL with decode/convert split; Orin nvJPEG scoped as shared-CUDA-core GPU_HYBRID), and build & run provenance. Headline: accurate beats turbo `islow` everywhere (+12.9% A53 … +27.7% A78AE; 1.43–1.54× on Graviton). |
| 3.10 | 2026-08-13 | JPEG decode section rebuilt as the six-arm sweep (`decode-ab-sweep.sh`): EdgeFirst accurate + opt-in `fast` (`DctMethod::Fast`) vs turbo `islow`/`ifast`, zune-jpeg, and the image crate, across A53/A55/A76/A78AE/Rocket Lake. Accurate beats both turbo kernels everywhere (+11.7% A53 … +28.7% A78AE vs `islow`); `fast` beats `ifast` by 14–32% with its accuracy envelope stated (cosine ≥ 0.99985, PSNR ≥ 42 dB, max Δ 24 over 1000 COCO images). x86 re-captured after the SSE4.1 fused-RGB block-kernel fix. orin-nano row captured on the stand-in fallback (turbo baseline within 0.1% of the prior capture). |
| 3.9 | 2026-06-16 | 0.25.0 release refresh: full bench matrix re-collected on the converged-GL-engine code across imx8mp-frdm, imx95-frdm, rpi5-hailo, and jetson-orin-nano, plus the existing mbp-m2-max rows. Confirms the GL-convergence captures within measurement noise (imx95 GL 1080p YUYV→RGBA letterbox 1.2 ms → 957 µs, NV12→RGBA 1.2 ms → 830 µs); no GPU regressions. Allocation table updated for the imx8mp DMA-alloc improvement (38 ms → 1.8 ms at 720p). macOS GL rows remain the pre-convergence capture (Known Gap #17). |
| 3.8 | 2026-05-24 | macOS GL backend lands via ANGLE + IOSurface. `TensorMemory::Dma` extended to back IOSurface on macOS, with `is_gpu_buffer_available()` as the portable probe. Capture buffer-infrastructure numbers on mbp-m2-max for Mem/Shm/Dma (alloc 16 µs constant for IOSurface, memcpy 2–2.7× faster than SHM at every resolution). YUYV→RGBA same-size convert: 1.3× at 1080p, 4.8× at 4K vs CPU. Add mbp-m2-max **CPU-only** rows to letterbox / decoder / mask-decode / codec tables; add mbp-m2-max **GL** rows (YUYV→RGBA only) to the same-size format-conversion and 4K-convert tables. Letterbox GL rows pending Gap #17 closure. |
| 3.7 | 2026-05-22 | Add macOS platform (Apple M2 Max, `mbp-m2-max`) with CPU baseline benchmarks. |
| 3.6 | 2026-05-17 | Add decode→letterbox pipeline benchmark (`decode_pipeline_benchmark`, `pipeline_demo`): cross-platform results on imx8mp-frdm, imx95-frdm, rpi5-hailo, orin-nano, x86-desktop. Zero heap allocations verified on all DMA-BUF platforms via strace. Auto-detect DMA/PBO/Mem memory type. |
| 3.5 | 2026-05-18 | Perf-driven optimizations: 11-bit Huffman LUT (was 9-bit); batch byte-stuffing in bitstream refill; SSE4.1 IDCT with native `mullo_epi32` and `min/max` clamping; SSSE3 RGB shuffle store; NEON+SSE2 vectorised u8→f32/u16/i16 conversion. f32 decode now only 1.17× slower than u8 (was 4.0×); x86 RGB within 6% of image crate (was 25%); all results updated on 3 platforms. |
| 3.4 | 2026-05-17 | Add SSE2 SIMD kernels for x86-64: IDCT, YCbCr→RGB/RGBA/BGRA color conversion, and horizontal chroma upsample. x86 JPEG decode now 1.75× faster than scalar; within 25% of image crate for 720p and matches/beats it for 640×640. Update all x86-desktop results. |
| 3.3 | 2026-05-17 | Custom JPEG decoder with NEON SIMD: replace zune-jpeg wrapper with from-scratch baseline decoder; 17–23% faster than image crate on ARM; add NV12/BGRA/giraffe benchmarks; add x86-desktop baselines; collect on imx8mp, imx95, x86. |
| 3.2 | 2026-05-15 | Add `edgefirst-codec` image decode baselines on imx8mp-frdm and imx95-frdm: JPEG (720p, 4K, RGBA, f32, strided) and PNG (720p) vs image crate. |
| 3.1 | 2026-04-23 | `materialize_masks` batched-GEMM path: single GEMM at proto resolution + rayon-parallel per-detection finalisation + pooled `MaskScratch` buffers. Scaled 640×640 wins 1.7–45× across N=2–100; Proto wins 1.0–2.7× at N≥32. Cross-platform A/B measured on imx8mp-frdm, imx95-frdm, rpi5-hailo, x86-desktop |
| 3.0 | 2026-03-30 | v0.15.0 release: add jetson-orin-nano platform; refresh all benchmarks across 5 platforms; per-texture EGL binding optimization eliminates redundant EGLImageTargetTexture2DOES calls; add materialize_masks API with three-stage pipeline benchmarks; hybrid path 1.4–14.2× faster than fused GPU on all platforms |
| 2.2 | 2026-03-27 | Add collection date stamps to all benchmark result sections; add image_benchmark to benchmark binary table; note pending YoloSegDet2Way benchmark data in decoder section; note pending mask rendering optimization updates |
| 2.1 | 2026-03-23 | Add C API preprocessing benchmark (`bench_preproc`) results for i.MX 95-EVK (Mali), i.MX 8MP EVK-06 (Vivante), and x86 desktop (GTX 1080 PBO); add tensor reuse impact analysis (3.3× penalty on i.MX 95, 1.7× on i.MX 8MP, negligible on PBO); document buffer pool validation |
| 2.0 | 2026-03-20 | TensorDyn unification: auto-backend priority changed to OpenGL→G2D→CPU; always use two-pass packed RGB (rgb_direct removed); added per-platform forced-backend comparison tables at 720p; added u8/i8 DType benchmark variants; replaced 8BPi with 8BPS_i8 naming |
| 1.5 | 2026-03-18 | Remove stale Known Issue #3 (EDGEFIRST_FORCE_TRANSFER=pbo now implemented); documentation accuracy updates |
| 1.4 | 2026-03-13 | Add planar RGB (8BPS/8BPi) format benchmarks; document NV12→planar GPU hang on Vivante GC7000UL (blocked, CPU fallback); split letterbox tables into packed/planar; update mask rendering (imx8mp fused GPU improved 275ms→5.9ms); add rpi5 GL planar performance notes; refresh all platforms |
| 1.3 | 2026-03-12 | Update imx95-frdm after DMA-buf fix (GL now uses true DMA-buf, was PBO); BGRA CPU byte-swap workaround; fused mask rendering 4.8× faster |
| 1.2 | 2026-03-09 | Add hybrid mask benchmark and comparison table; auto-selection now prefers hybrid path |
| 1.1 | 2026-03-08 | Baseline results for imx8mp-frdm, imx95-frdm, rpi5-hailo, x86-desktop |
| 1.0 | 2026-03-04 | Initial document with strategy, platforms, and gap analysis |
