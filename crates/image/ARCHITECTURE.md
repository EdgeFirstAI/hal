# edgefirst-image Architecture

## Overview

`edgefirst-image` provides hardware-accelerated image format conversion,
resizing, rotation, cropping, and segmentation-mask rendering for EdgeFirst
inference pipelines. The crate's central type is
[`ImageProcessor`](https://docs.rs/edgefirst-image/latest/edgefirst_image/struct.ImageProcessor.html),
an orchestrator that probes available hardware once at construction time and
then dispatches per-call to the most efficient backend in the chain
**OpenGL → G2D → CPU**. The processor owns the lifecycle of the GL thread,
the EGL/PBO caches, and the GPU shader programs that implement the visual
operations.

This crate carries the largest body of platform-specific code in the
EdgeFirst HAL. Most of the architectural surface area is concerned with
keeping zero-copy paths working across i.MX 8M Plus (Vivante), i.MX 95
(Mali/Panfrost), and desktop Mesa, while respecting the lifecycle and
shutdown quirks of each driver stack.

## Module Map

| Module | Source | Responsibility |
|--------|--------|----------------|
| [`lib.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/lib.rs) | local | Public surface: `ImageProcessor`, `ImageProcessorTrait`, `Rotation`, `Flip`, `Crop`, `MaskOverlay`, `save_jpeg`, and the re-exported `codec` decode API (`codec::{ImageDecoder, ImageLoad, peek_info}`) |
| [`cpu/`](https://github.com/EdgeFirstAI/hal/tree/main/crates/image/src/cpu) | local | `CPUProcessor` — fast_image_resize + rayon, plus the f16 mask kernels |
| [`tiling.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/tiling.rs) | local | SAHI input side: EvenDist `tile_grid` geometry, `TilingConfig`/`TileSpec`, and the `ImageProcessor` tiling methods (`alloc_tile_batch`, `plan_tiles`, `tile_into`, `tile_into_with_fence`, `tile_one`) that render zero-copy tile batches |
| [`g2d.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/g2d.rs) | local | `G2DProcessor` — NXP i.MX G2D 2D-engine bindings |
| [`colorimetry.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/colorimetry.rs) | local | `yuv_to_rgb_coeffs` (the six shader uniforms) and `effective_colorimetry` — the use-time resolver every backend shares |
| [`gl/`](https://github.com/EdgeFirstAI/hal/tree/main/crates/image/src/gl) | local | OpenGL backend: threaded wrapper, context, EGL+PBO caches, shaders, DMA-BUF import |
| [`gl/render.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/render.rs) | local | **Portable** pure decision tables and geometry — `lower_dst`, `plan_convert`, `region_to_viewport_top_down`, plus `region_to_viewport`, `source_uv`, and `plan_batch` reserved for the bottom-up-surface and `GL_MAX_*` chunking follow-ups. Host-tested with no GL dependency. |
| [`gl/shaders_common.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/shaders_common.rs) | local | **Portable** GLSL shared by both backends (compiled on every OS): the shared fullscreen `VERTEX_SHADER`, the PlanarRgb F16 packer, and the NV→RGBA shader (`NV_RGBA_FRAGMENT`, one divide-free body shared by both backends). Its bytes are byte-frozen by golden-file tests that run on every platform. |
| [`gl/core.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/core.rs) | local | **Portable** renderer helpers shared by both backends (no gbm/IOSurface types): `float_crop_uniforms` and its unit tests. |
| [`gl/fourcc.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/fourcc.rs) | local | `PixelFormat`→`DrmFourcc` mapping via the portable `drm_fourcc` crate (not `gbm`), so shader/format code carries no `gbm` coupling. |
| [`gl/cuda_policy.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/cuda_policy.rs) | local | Test-only CUDA skip-or-fail policy: turns a skipped precondition in the CUDA device-pointer tests into a failure when CUDA tests must run here: the host offers a CUDA runtime or the lane sets `HAL_TEST_REQUIRE_CUDA=1`. |
| [`gl/platform/mod.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/platform/mod.rs) | local | `GlPlatform` — the compile-time platform contract (display bring-up, buffer import, texture attach) + `PlatformCaps`; one impl per OS selected by the `Platform` alias (static dispatch). |
| [`gl/platform/linux.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/platform/linux.rs) | local | Linux `GlPlatform`: delegates to `context.rs`/`dma_import.rs`; owns `EglImage` and the single `eglCreateImageKHR` funnel. |
| [`gl/platform/angle.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/platform/angle.rs) | local | macOS `GlPlatform`: shared ANGLE/Metal display + per-processor contexts (`AngleDisplay`), IOSurface pbuffer imports (`IoSurfacePbuffer`), per-pass `eglBindTexImage` tracking. |
| [`gl/platform/macos.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/platform/macos.rs) | local | `ApplePlatform::{load_egl_lib, create_display}` (macOS + iOS) — ANGLE dylib discovery + Metal display bring-up, consumed by `angle.rs`. |
| [`gl/iosurface_import.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/iosurface_import.rs) | local | macOS/iOS: builds the `EGL_ANGLE_iosurface_client_buffer` attribute list and converts a tensor's IOSurface into an EGL pbuffer (consumed by `platform/angle.rs`). |
| [`gl/platform/android.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/platform/android.rs) | local | Android `GlPlatform`: native default-display EGL bring-up (no ANGLE, no GBM) + per-processor contexts (`AndroidGlContext`), AHardwareBuffer EGLImage imports (`AndroidEglImage` — persistent bindings, like Linux). |
| [`gl/ahardwarebuffer_import.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/ahardwarebuffer_import.rs) | local | Android: resolves the `EGL_ANDROID_image_native_buffer` entry points once per process and converts a tensor's AHardwareBuffer into an EGLImage — the thinnest of the three import paths (the buffer is self-describing; no attribute assembly). |
| [`error.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/error.rs) | local | `Error` (with `From<std::io::Error>` for ergonomic `?` propagation in user code) |

## Key Types and Traits

- [`ImageProcessor`](https://docs.rs/edgefirst-image/latest/edgefirst_image/struct.ImageProcessor.html) — the orchestrator. Owns CPU + G2D + GL backends and dispatches per call.
- [`ImageProcessorTrait`](https://docs.rs/edgefirst-image/latest/edgefirst_image/trait.ImageProcessorTrait.html) — the convert/draw API common to every backend.
- [`ConvertOptions`](https://docs.rs/edgefirst-image/latest/edgefirst_image/struct.ConvertOptions.html) — everything `convert(src, dst, Option<ConvertOptions>)` takes beyond the two tensors: rotation, flip, the `Crop`, the letterbox placement (`LetterboxPlacement::{Center, TopLeft}`), an output-domain pad, and the `Normalization`. `None` is the default. See [Output mapping](#output-mapping).
- [`Rotation`](https://docs.rs/edgefirst-image/latest/edgefirst_image/enum.Rotation.html), [`Flip`](https://docs.rs/edgefirst-image/latest/edgefirst_image/enum.Flip.html), [`Crop`](https://docs.rs/edgefirst-image/latest/edgefirst_image/struct.Crop.html) — **source-side** geometry: `Crop { source: Option<Region>, fit: Fit }` selects the sampled source sub-rectangle and the fit mode. `Fit = Stretch | Letterbox { pad: [u8; 4] }`; **letterbox** preserves the *source* aspect ratio while filling the requested *destination* shape, padding the remainder with `pad` (`Crop::letterbox([114, 114, 114, 255])` is the YOLO-style shorthand). When a source crop is set, the preserved aspect ratio is the *crop's*, not the full frame's. Destination placement is the destination itself (a tensor or a `view`/`batch` of one), never a `Crop` field.
- **Destination / source regions** (`dst.view(rect)` / `dst.batch(n)`, `src.view(rect)`) — a sub-region of a tensor used to target a batch tile or select a sampling window in `convert()`. The `view`/`batch` primitive is a **raw tensor** concept (it shares the parent's `BufferIdentity` and carries the sub-region — defined in [`crates/tensor/ARCHITECTURE.md` § Views and sub-regions](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/ARCHITECTURE.md#views-and-sub-regions)); the *mechanics* of consuming one live here. A region lowers to `glViewport`/`glScissor` (GL dst), the destination crop (G2D dst), an offset+stride (CPU dst), or `Crop.source` sampling (src). It is render state, not a buffer attribute, so it never re-keys the EGLImage. See [Batched preprocessing](#batched-preprocessing-building-a-batch-via-convert).
- [`MaskOverlay`](https://docs.rs/edgefirst-image/latest/edgefirst_image/struct.MaskOverlay.html) — composite control for mask-rendering APIs (`background`, `opacity`, `content_region`).
- **Preprocessing values** — `Normalization`, `NormalizationPreset`, `LetterboxPlacement`, `Fit`/`FitMode`, `Interpolation`, `PadSpace`, `PreprocessSpec` and `ContentRegion` are defined in `edgefirst-tensor` (`preprocess.rs`) and re-exported here, so the decoder can produce a `PreprocessSpec` from model metadata without this crate depending on it. `ConvertOptions::from_spec`/`with_spec` turn a spec into options, its interpolation included. `ConvertOptions::content_region` reports where a convert puts the image (the same `letterbox_rect` the backends paint) and implements `ContentRegionSource`, which the decoder's `SemanticOptions::with_convert` takes. "Letterbox" always means the fit and its pad; the normalized image rectangle is a content region.
- [`codec::ImageLoad`](https://docs.rs/edgefirst-codec/latest/edgefirst_codec/trait.ImageLoad.html) + [`codec::ImageDecoder`](https://docs.rs/edgefirst-codec/latest/edgefirst_codec/struct.ImageDecoder.html) — decode JPEG/PNG into a pre-allocated tensor at its native format (JPEG → `Nv12`/`Nv16`/`Nv24` by subsampling, or `Grey`; PNG → `Rgb`/`Rgba`/`Grey`); EXIF orientation is reported in `ImageInfo`, never applied (apply it via `convert()`). [`save_jpeg`](https://docs.rs/edgefirst-image/latest/edgefirst_image/fn.save_jpeg.html) — encode a `u8` tensor to JPEG.

## Internal Architecture

### Backend dispatch

```mermaid
classDiagram
    class ImageProcessorTrait {
        <<trait>>
        +convert(src, dst, rotation, flip, crop)
        +convert_deferred(src, dst, rotation, flip, crop)
        +flush()
        +draw_decoded_masks(dst, detections, segmentations)
        +draw_proto_masks(dst, detections, proto_data)
        +set_class_colors(colors)
        +set_box_line_width(width)
    }

    class ImageProcessor {
        cpu: Option~CPUProcessor~
        g2d: Option~G2DProcessor~
        opengl: Option~GLProcessorThreaded~ (every OS)
        +new() orchestrator with fallback chain
        +create_image(w, h, PixelFormat, DType, mem, access) GPU-optimal alloc
        +plan_tiles / alloc_tile_batch / tile_into[_with_fence] / tile_one  SAHI input tiling
    }

    class G2DProcessor { NXP i.MX G2D hardware (Linux) }
    class GLProcessorThreaded { GL dispatch: dedicated worker thread + channel (every OS) }
    class GLProcessorST { The GL engine; owns Platform::Display + GL state }
    class CPUProcessor { fast_image_resize + rayon }

    ImageProcessorTrait <|.. ImageProcessor
    ImageProcessorTrait <|.. G2DProcessor
    ImageProcessorTrait <|.. GLProcessorThreaded
    ImageProcessorTrait <|.. GLProcessorST
    ImageProcessorTrait <|.. CPUProcessor
    ImageProcessor o-- G2DProcessor
    ImageProcessor o-- GLProcessorThreaded
    ImageProcessor o-- CPUProcessor
    GLProcessorThreaded *-- GLProcessorST : owns via thread
```

The `opengl` field on
`ImageProcessor` is cfg'd to the right type per OS so the public API
shape stays uniform.

`ImageProcessor` dispatch priority is **OpenGL (GPU) → G2D (where supported)
→ CPU (always available)**, except where G2D leads: G2D is tried before OpenGL for a `u8` `Rgba` DMA-BUF source into a `u8` or `i8` DMA-BUF destination that the convert does not resize, into `Rgb` on libg2d-viv (i.MX 8M Plus) and libg2d-dpu (i.MX 95), and also into `Rgba` and `Bgra` on libg2d-viv. On those boards G2D matches the CPU exactly there and is the fastest backend:

| 1920x1080 `Rgba` source, unscaled | i.MX 8M Plus GL / CPU / G2D | i.MX 95 GL / CPU / G2D |
|---|---|---|
| into `Rgb` `u8` | 15 / 14 / 7.1 ms | 5.9 / 12 / 4.7 ms |
| into `Rgb` `i8` | 34 / 26 / 17 ms | 12 / 19 / 11 ms |
| into `Rgba` `u8` | 7.5 / 19 / 4.3 ms | 2.9 / 15 / 4.9 ms |

`G2DProcessor::leads` holds the rule, from the `libg2d*` file mapped into the process; an unrecognised library leads for nothing. `convert`, `convert_deferred`, `convert_with_fence` and the tiling batch all follow it, and `create_image` predicts G2D's CPU access for a destination it may lead for. A G2D decline continues to OpenGL and then the CPU. G2D does not lead for a convert that resizes, since its scaling filter differs from GL's and the CPU's. On libg2d-viv, G2D blits into an `Rgb` destination only where the blit covers whole rows of its image from a 64-byte boundary of its DMA-BUF: libg2d-viv writes `Rgb` rows out to the full row pitch, and refuses a destination that starts off that boundary. A view or letterbox narrower than its image's rows is declined, and G2D does not lead for it. Environment variables `EDGEFIRST_DISABLE_GL`,
`EDGEFIRST_DISABLE_G2D`, `EDGEFIRST_DISABLE_CPU` and `EDGEFIRST_FORCE_BACKEND`
override this chain at runtime; see [`README.md` Environment
Variables](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/README.md#environment-variables).

### Backend selection

A GL decline is hard or soft (`DeclineClass`). A hard decline (unsupported, a refused import, or output the GPU renders wrong) always returns `NotSupported` and is never overridden. A soft decline (a conversion the CPU runs faster or exactly) returns `NotSupported` only while the GL processor's soft declines are on (`GLProcessorThreaded::set_soft_declines`, on by default).

G2D writes a YUV-to-YUV conversion in the source's matrix and range. When the destination's differ, a destination tagged with them is a hard decline, and an untagged one is a soft decline while G2D's soft declines are on (`G2DProcessor::set_soft_declines`, on by default). With them off, G2D writes the source's colorimetry and tags the destination with it.

`ImageProcessor::with_config` turns GL and G2D soft declines on only under `ComputeBackend::Auto` with no `EDGEFIRST_FORCE_BACKEND` and a CPU backend present:

| Mode | Soft declines | Effect |
|---|---|---|
| `ComputeBackend::Auto`, no forced backend, CPU present | on | GL and G2D leave soft-declined conversions to the CPU |
| `ComputeBackend::OpenGl`, or `EDGEFIRST_FORCE_BACKEND=opengl` | off | GL renders soft-declined conversions |
| `ComputeBackend::G2d`, or `EDGEFIRST_FORCE_BACKEND=g2d` | off | G2D runs soft-declined conversions |
| Any other forced backend, or no CPU backend | off | GL and G2D run soft-declined conversions |

When the GL worker takes no message to set this, the processor drops its GL backend with a warning, or returns the error when GL is forced.

Each time the auto chain moves past a backend (a GL decline in `convert` or `convert_with_fence`, a G2D decline, or G2D skipped for its colorimetry), `FallbackLog::note` (`fallback_log.rs`) logs `convert: {backend} declined {src format} {WxH} -> {dst format} {WxH}: {reason}`, at info the first time for that backend and those formats and sizes and at debug afterwards. It holds at most 1024 shapes and clears them when full.

### TensorDyn as the image type

The image-side type system reuses [`edgefirst_tensor::TensorDyn`](https://docs.rs/edgefirst-tensor/latest/edgefirst_tensor/struct.TensorDyn.html)
as the dtype-erased image carrier. `TensorDyn` wraps a `Tensor<T>` and a
`PixelFormat`; the format describes the spatial layout, the `DType` describes
element storage. Width / height / channels are **not stored** — they
are computed from shape + format on every access. Row stride is set whenever the physical pitch differs from the logical minimum:
always for semi-planar (NV12/NV16/NV24) tensors, which carry a 64-byte-aligned
`row_stride` from `configure_image`/`image()`; and for packed formats whose
natural pitch is not the aligned one (e.g. odd-width RGBA on macOS IOSurface, or
a 600-wide `Rgb` DMA-BUF, whose 1800-byte row gets a 1920-byte stride: a packed
DMA-BUF row is a multiple of 64 bytes and of the pixel size).
The canonical accessor is `effective_row_stride()` — it returns the stored stride
when set, or the tight minimum otherwise.  Several callers name the same concept
differently: `grid_row_stride`, `row_stride`, `bytes_per_row`, `tex_width`, and
`pitch_width` all refer to this single physical row pitch value.

Every CPU writer must take its pitch from that accessor (via
`cpu::tensor_row_stride`) and confine each write to that row's pixel bytes,
which `cpu::logical_surface` reports. Assuming `width * bpp`, or treating the
mapped slice as one flat buffer, is wrong twice over for a `Tensor::view()`
destination: its pitch is the **parent's**, and the bytes past each row are the
parent's neighbouring columns rather than dead padding. `cpu::for_each_row` is
the shared row-confined walk for source/destination pairs.

The byte size of the backing allocation is `total_combined_height * row_stride`,
**not** the element-count product of the shape.  `total_combined_height` is the
combined luma + chroma row count (`PixelFormat::combined_plane_height()`), e.g.
`H + ceil(H/2)` for NV12, `2H` for NV16, `3H` for NV24.

`row_stride` is required for padded DMA-BUF imports where the producer's stride
differs from `width * bytes_per_pixel`.

| Format | Tensor shape | Notes |
|--------|--------------|-------|
| `Rgb`, `Rgba`, `Bgra`, `Grey`, `Yuyv`, `Vyuy` | `[H, W, C]` | Interleaved (channels-last) |
| `PlanarRgb`, `PlanarRgba` | `[C, H, W]` | Channels-first |
| `Nv12` | `[H + ceil(H/2), W]` | 4:2:0 — Y plane (H rows) + UV (ceil(H/2) rows); `3H/2` for even H, exact for odd H |
| `Nv16` | `[H*2, W]` | 4:2:2 — Y plane (H rows) + UV (H rows) |
| `Nv24` | `[H*3, W]` | 4:4:4 — Y plane (H rows) + full-res CbCr (2H rows; each chroma row is 2W bytes wide spanning two stride-rows, i.e. `uv_rows_per_luma=2`). IOSurface width must be the 64-aligned pitch to avoid ANGLE addressing past the declared width. |

> **NV24 multiplane** (`from_planes`) is **not yet supported** — use a
> contiguous NV24 tensor (combined single allocation). NV12, NV16 and MM21
> have multiplane paths, and MM21 has no other.

For multi-plane DMA-BUF NV12/NV16 (V4L2 `NV12M` from VPU/NeoISP), Y and UV
live in separate allocations. `Tensor::from_planes(luma, chroma,
PixelFormat::Nv12)` keeps each plane's fd independent for zero-copy GPU
import via per-plane EGL attributes (`DMA_BUF_PLANE0_FD` / `DMA_BUF_PLANE1_FD`).

`Mm21` (MediaTek's tiled NV12) has only the two-plane form: a luma tensor of
`[H, W]` and a chroma tensor of `[ceil(H/2), W]`, sharing one row stride that
is a multiple of 16. `from_planes` records the stride on both planes and
extends the chroma plane to `align32(H) / 2` rows, so each plane maps whole
tile rows (`PixelFormat::tile_padded_rows`).

### `create_image()` and zero-copy memory selection

`ImageProcessor::create_image()` is the preferred way to allocate destination
tensors for `convert()`. It selects the optimal backend based on a probe done
at `ImageProcessor::new()` time:

```mermaid
flowchart TD
    Create["create_image(w, h, PixelFormat, DType, mem, access)"]
    ExplicitDma{explicit Dma?}
    F32Dma{dtype == F32?}
    DMA{DMA-buf roundtrip<br/>verified at init?}
    FloatPBO{GL float capable<br/>for this dtype?}
    BytePBO{OpenGL PBO<br/>available?}
    Mem[MemTensor<br/>heap fallback]

    Create --> ExplicitDma
    ExplicitDma -->|Yes| F32Dma
    F32Dma -->|Yes| NotSupported["Error::NotSupported<br/>(no F32 DRM fourcc)"]
    F32Dma -->|No| UseDMA["DmaTensor<br/>Zero-copy EGLImage import"]
    ExplicitDma -->|No / auto| DMA
    DMA -->|Yes| UseDMA
    DMA -->|No| FloatPBO
    FloatPBO -->|Yes, F16 or F32| UseFloatPBO["Float PboTensor<br/>(F16 NCHW or F32 NHWC)"]
    FloatPBO -->|No| BytePBO
    BytePBO -->|Yes, u8/i8| UsePBO["PboTensor<br/>Zero-copy GL buffer binding"]
    BytePBO -->|No| Mem

    style UseDMA fill:#90ee90
    style UseFloatPBO fill:#c8e6c9
    style UsePBO fill:#87ceeb
    style Mem fill:#ffeb9c
    style NotSupported fill:#ffcccc
```

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/319 -->
| Backend | When selected | GPU transfer | Platforms |
|---------|---------------|--------------|-----------|
| DMA-buf | GPU supports `EGL_EXT_image_dma_buf_import`; dtype != F32 | Zero-copy: GPU reads/writes the DMA buffer directly | NXP i.MX 95 (Mali/Panfrost), RPi 5 (V3D) |
| Float PBO | `supported_render_dtypes().f16/f32` true; dtype F16 or F32 | `GL_PIXEL_PACK_BUFFER` readback | V3D, Mali, Tegra; macOS F16 via IOSurface |
| u8/i8 PBO | GLES 3.0 available, DMA-buf roundtrip fails; dtype U8/I8 | Zero-copy GL: `GL_PIXEL_UNPACK_BUFFER` / `GL_PIXEL_PACK_BUFFER` | NVIDIA desktop, hosts without DMA-heap permissions |
| Mem | No GPU or GL unavailable; float GPU cap absent | CPU `memcpy` via `glTexImage2D` / `glReadPixels` | Universal fallback; `convert()` uses CPU path |

**Note:** when `memory: None` is passed with a float dtype and GPU float
support is absent, allocation falls through to `Mem` without error.
[`convert`](https://docs.rs/edgefirst-image/latest/edgefirst_image/trait.ImageProcessorTrait.html#tymethod.convert)
then uses the CPU path — it never returns an error due to float
capability.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/319 -->
**Why PBO matters:** on desktop Linux with NVIDIA GPUs, DMA-buf allocation
succeeds (`/dev/dma_heap/system`) but the NVIDIA EGL driver cannot import
those buffers — the `verify_dma_buf_roundtrip()` check catches this at init.
Without PBO, every `convert()` would fall back to CPU `memcpy` for upload and
readback. PBO keeps the data in GPU-accessible memory, enabling the same
zero-copy shader pipeline used on DMA platforms.

**CPU access and the ImageDesc path.** Every constructor takes a `CpuAccess` declaration covering all CPU access, this crate's included (hardware access is implied; see [`crates/tensor/ARCHITECTURE.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/ARCHITECTURE.md#cpu-access-declaration-cpuaccess)).

`create_image` and `alloc_tile_batch` add to the caller's declaration what this processor's own convert may do to the destination on the CPU. Each backend reports its need through a `dst_cpu_access` (`gl/threaded.rs`, `g2d.rs`, `cpu::convert_dst_access`), and `ImageProcessor::producer_access` combines them through `predicted_cpu_access`; the rules are in the `create_image` rustdoc. A write-only map is valid only for a pass that overwrites the whole buffer, so partial writes (views, a G2D `Rgb` letterbox border, a placement with no fill colour) and read-back passes (`I8` bias, BGRA swizzle) need `ReadWrite`. A GPU-rendered destination keeps the caller's declaration, so `None` stays compression-eligible. The backends check caller tensors up front, and when GL or G2D declines a convert whose CPU fallback is refused, the auto chain returns `Error::CpuFallbackDenied` with the GPU's reasons.

`create_image_desc(&ImageDesc)` is the full-featured variant: without a compression or contiguous request it is exactly `create_image` (the negotiation above applies). With `Compression::{Any, Scheme(..)}` the allocation goes straight to the platform allocator — the layout decision belongs to gralloc, and the request's guards and fallback counting live in `Tensor::image_desc`. A compression request with auto memory promotes to the platform's zero-copy allocation first. A contiguous request (`ImageDesc::with_contiguous`) also skips the negotiation: it is a DMA-BUF from the Linux CMA heap at the same row pitch, or an error naming the heap, with no fallback to the system heap, a PBO or host memory.

### Zero-copy telemetry

The zero-copy contract is guarded by process- and processor-level
counters, all designed for the same steady-state assertion: a healthy
pipeline holds them flat after warmup.

| Counter | Scope | Fires when |
|---|---|---|
| `convert_fallback_count()` | processor | the auto chain's GL backend declined and the frame fell through toward G2D/CPU |
| `ConvertStats.src_uploads` (via `convert_stats()`) | GL backend | a convert fed its source by CPU map+upload instead of zero-copy import |
| `egl_cache_stats().total_misses()` | GL backend | an EGLImage import was created rather than reused (per-frame re-import churn when it grows in steady state) |
| `compression_fallback_count()` (mirror of `edgefirst_tensor::compression_fallback_count`) | process | a `Compression::Any` request resolved linear |

The Device Farm bench cells assert `src_uploads == 0` and
`cache_misses == 0` across their steady-state windows; the same
assertions are available to applications.

### GL transfer backend selection

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/319 -->
| Backend | Detection | GPU upload | GPU readback |
|---------|-----------|------------|--------------|
| `DmaBuf` | `verify_dma_buf_roundtrip()` passes (Linux) | `EGL_EXT_image_dma_buf_import` (zero-copy) | EGLImage export (zero-copy) |
| `IOSurface` | macOS + `EGL_ANGLE_iosurface_client_buffer` present | `eglCreatePbufferFromClientBuffer(EGL_IOSURFACE_ANGLE)` + `eglBindTexImage` (zero-copy) | Same pbuffer is the FBO color attachment; CPU readback via `IOSurfaceLock` |
| `Pbo` | GLES 3.0 available, DMA-buf fails | `GL_PIXEL_UNPACK_BUFFER` | `GL_PIXEL_PACK_BUFFER` |
| `Sync` | Final fallback | `glTexImage2D` (host pointer) | `glReadPixels` (host pointer) |

`DmaBuf` and `IOSurface` are both zero-copy paths, just with different
EGL extensions backing them — the choice is platform-bound and the
processor doesn't need a runtime predicate to tell them apart.

### GL platform seam (`gl/platform/`)

One GL engine (`GLProcessorST` behind the `GLProcessorThreaded` worker
wrapper) runs on every OS. Platform differences are confined to the
[`GlPlatform`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/gl/platform/mod.rs)
trait — the compile-time porting contract, selected per build by the
`Platform` type alias (static dispatch: no vtable on the per-frame
path, no type parameters leaking into the engine):

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/319 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/323 -->
| Contract item | Linux (`platform/linux.rs`) | macOS (`platform/angle.rs`) | Android (`platform/android.rs`) | Windows (`platform/windows.rs`) |
|---|---|---|---|---|
| `Display` | `GlContext` (GBM/PlatformDevice/Default EGL + surfaceless context) | `AngleDisplay` (private per-processor context on the shared ANGLE/Metal display) | `AndroidGlContext` (private per-processor context on the shared native default display) | `D3d11Display` (private per-processor context on the shared ANGLE/Direct3D 11 display, built on the tensor crate's device with `eglCreateDeviceANGLE`; the adapter is that crate's choice) |
| `Import` / `ImportHandle` | `EglImage` / `egl::Image` (DMA-BUF) | `IoSurfacePbuffer` / `egl::Surface` | `AndroidEglImage` / `egl::Image` (AHardwareBuffer) | `D3d11EglImage` / `egl::Image` (`EGL_ANGLE_image_d3d11_texture`) |
| `import_buffer` / `import_buffer_nv_r8` / `import_buffer_packed` | `eglCreateImageKHR` attribute assembly (`dma_import.rs`, 64-byte stride invariant, multi-plane NV12) | `eglCreatePbufferFromClientBuffer` (`iosurface_import.rs` layouts) | `eglGetNativeClientBufferANDROID` → `eglCreateImageKHR` (`ahardwarebuffer_import.rs`; self-describing buffer, no attribute assembly; NV R8 needs the API-29 `R8_UNORM` format and errors today) | EGLImage over the tensor's `ID3D11Texture2D` (`d3d11_import.rs` attributes) |
| `attach_tex_image_2d` (+`_external`, `_renderbuffer`) | `glEGLImageTargetTexture2DOES` (persistent — binding-skip cache applies) | `eglBindTexImage`, recorded and released by `end_gpu_pass` after the engine's sync point (binding-skip cache applies within a pass, so every tile of a batch renders into the parent's one binding) | `glEGLImageTargetTexture2DOES` (persistent — binding-skip cache applies, like Linux) | `glEGLImageTargetTexture2DOES`, re-issued per use (`end_gpu_pass` has nothing to release) |
| `NV12_DST` / `import_nv12_dst` | `true`: a single-plane destination imports `NvDstPlanes::Combined` (one R8 EGLImage, pitch × `h + h/2`), a multiplane one `Split` (R8 luma, R8 chroma) (`dma_import.rs`) | `true`: an IOSurface destination imports `Combined` (one R8 pbuffer over the surface's physical dimensions); a multiplane one over a planar IOSurface imports `Split` (plane 0 as `GL_RED`, plane 1 as `GL_RG` at half width and height); one that starts at a buffer offset is refused | `false` / `NotSupported` | `false` / `NotSupported` |
| `tex_binding_epoch` / `EXTERNAL_OES` | constant / `true` | the count of `end_gpu_pass` calls, so a binding is skipped within the pass that made it and re-made after the release / `false` (no `samplerExternalOES` on ANGLE — those four programs are not even built) | constant / `false` (the driver exposes external-OES, but the YUV sampling flip awaits on-device camera validation) | `None` / `false` (ANGLE has no `samplerExternalOES`; bindings are re-made on every use because ANGLE does not observe writes made to the texture outside GL and a kept binding samples stale content) |
| `load_gl_once` | once-per-process via this display's `eglGetProcAddress` | no-op (loaded at shared-display init) | no-op (loaded at shared-display init) | no-op (loaded at shared-display init) |
| Transfer backend | `DmaBuf` → `Pbo` when the DMA-BUF round-trip probe fails (desktop NVIDIA) | `IOSurface` | `AHardwareBuffer` | `D3d11Texture` |
| `native_fence_sync` / `export_completion_fence` | the display's extension string has `EGL_ANDROID_native_fence_sync` and `EGL_KHR_fence_sync` / a sync-file fd from `eglDupNativeFenceFDANDROID` (`native_fence.rs`) | `false` / none | as Linux | the device supports `ID3D11Fence` / an event handle for the signalled value |

`PlatformCaps` (transfer backend, float render support, `serialize_gl`,
`external_oes`, `native_fence_sync`) is captured once per processor at worker startup and
feeds the pure decision tables — platform differences never appear as
new `cfg` branches inside the engine.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/299 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/320 -->
`serialize_gl` selects between running several processors' GL work in parallel and serializing every message process-wide, and it is decided by `requires_full_serialization` from the GL_RENDERER string. Parallelism is validated on **Mali G310, V3D and Tegra/Orin only**; Vivante (driver races), ANGLE (per-draw state lost under concurrent contexts) and Adreno on the proprietary Linux KGSL driver (foreign DMA-BUF mappings unmapped under concurrent contexts) are serialized. Adding a driver to the parallel set means running it through `tests/gl_concurrent_stress.rs` first.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/321 -->
ANGLE over Direct3D 11 (Windows) needs one step more than the Full policy. That backend keeps a single `StateManager11` per display and only re-syncs a context's GL state onto the shared D3D device from `eglMakeCurrent`; with every processor's context permanently current on its own thread, alternating processors — even fully serialized — would render with the previous context's viewport/bindings. The trait therefore has a `begin_gpu_pass` hook the dispatch wrapper calls before every message: the Windows leaf releases and re-makes its context current whenever a different context issued the last commands (a process-global `LAST_ACTIVE_CONTEXT`); Linux, Metal and Android implement it as a no-op. Windows also takes the non-Linux message mutex around processor bring-up and teardown, because the D3D11 immediate context is not safe to drive from two threads at once (concurrent bring-up crashes with an access violation). Every context creation and destruction clears the marker as well: a new context on a recycled address would otherwise be mistaken for the one that issued the last commands, and skip the re-sync it needs.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/306 -->
`RendererTraits::mali` is a second GL_RENDERER-derived policy bit,
independent of `is_vivante`: on i.MX 95 the EGL DMA-BUF import silently
samples zeros from a source whose `EGL_DMA_BUF_PLANE0_OFFSET_EXT` is not
64-byte aligned — no EGL error at all (measured at offsets 32 and 2080 of a
256-byte pitch, against 64/256/2048 which sample correctly). V3D
imports every one of the same offsets correctly; Tegra/Orin is
unmeasured, having no DMA heap to build a DMA-BUF source on.
A packed source is not imported at that offset. `DmaImportAttrs::from_tensor` imports a
packed source from the largest 64-byte-aligned base a whole number of pixels
below its plane offset — the step is `lcm(64, bpp)`, so RGB walks back by 192
and not 64, because a 64-byte floor lands mid-pixel for a 3-byte texel — and
widens the import by that remainder in texels at the unchanged pitch. The
tensor's pixel `(x, y)` is then import texel `(x + x_shift_px, y)`, and
`GlPlatform::import_origin` carries the shift to the engine, which folds it
into the sampling rectangle beside the extent it already folded
(`render::ImportMap`, and the same `scale_roi_to_import` /
`scale_uv_rect_to_import` / `sample_clamp_rect` the Windows pool-narrowing case
uses). The rebase runs on every driver rather than only Mali, so the path is
exercised wherever an unaligned source runs; an aligned offset yields a zero
shift. Two declines remain: an offset that is
not a whole number of pixels (an imported or caller-set pitch need not be a
multiple of 3; a HAL-allocated one is) and a widened row that would run past
the pitch (`rebase_fits_pitch`).

`rejects_unaligned_import_offset` therefore guards only the imports the rebase
could not move, and it is asked about the offset the import will actually
present rather than the one the tensor carries. `resolve_source_plane0` is the
single answer both sides read: `from_tensor` builds the import from it, and the
gate reads the same function through `source_import_plane0_offset`, so an
exemption keyed on the format alone cannot wave through a shape the rebase
declined — a 64-wide RGBA window into a tight 256-byte pitch, or a 100-wide RGB
surface whose 320-byte stride puts a view at byte 323. Both of those reach Mali
unaligned if the gate guesses, and both sample zeros silently; the two sides are
held together by `the_gate_reads_the_offset_the_import_presents`, which asserts
the resolver's answer equals the `plane0_offset` `from_tensor` actually puts in
the import over five real DMA shapes.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/311 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/312 -->
Adreno on the Linux KGSL driver misreads the same unaligned offsets (measured
on IQ-9075: 2080, 6176 and 16416 wrong, 2048 and 16384 correct) and shares the
gate through `misplaces_unaligned_offsets`. It differs from Mali in two more
ways, each handled where the import is decided. An unaligned **destination**
base is accepted and rendered to the wrong place, so a destination the rebase
below cannot move is predicted and lowered to the mapped-texture readback
(`misrenders_unaligned_dst`, which Mali-G57 shares). And a two-buffer semi-planar source
(chroma in its own DMA-BUF) imports only the first buffer, so it is declined and
uploaded; a single-buffer NV12 stays zero-copy.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/365 -->
Mesa llvmpipe, a software rasterizer the GL backend runs on only with `EDGEFIRST_ALLOW_SOFTWARE_GL=1`, writes an imported render target as it writes its own textures: in aligned 16-byte stores, and in whole groups of 4 rows, loading up to 3 rows past the last one. An imported **destination** whose row pitch is not a multiple of 16 bytes, or whose buffer ends before its rows rounded up to a multiple of 4, faults in the rasterizer with no GL error first. On a software renderer `convert_via_engine` therefore checks every plane the zero-copy plan would import (`software_raster_faults`): packed formats and `Grey` at the tensor's pitch over `height` rows, a packed `Rgb` destination reinterpreted as RGBA8 over `height` rows, a planar destination over `channels * height` rows, a single-plane NV12 destination over `height + height / 2` rows, and a two-plane one per plane, each against the DMA-BUF's size from the plane's offset. A destination that fails lowers to the mapped-texture readback, and an NV12 destination, which renders only zero-copy, returns `NotSupported`. The zero-copy float route applies the same check (`software_raster_faults_on_float`) to the float destination's own import, at its plane offset and row stride over the rows of its packed surface; it has no readback to lower to, so a destination that fails returns `NotSupported` and the CPU converts it. Images the HAL allocates have a 64-byte pitch, so only a caller's pitch or an allocation whose page rounding leaves fewer than 3 spare rows (a 601x399 `Rgba` image) pays the readback.

NV is the format that matters among the ones the rebase never covers: the
combined-plane R8 import's pitch **is** its width (`tex_width`), so widening it
would overlap every row with the next, and the alternative of a uniform shift
makes the shader address luma at `y * tex_width + x + shift` — a per-texel
integer divide and modulo, exactly what `nv_rgba_body_divfree`
avoids (3.3x on Vivante GC7000UL), and one that leaves the final chroma row's
last bytes outside the import. NV sources at an unaligned offset keep the
decline and upload the combined plane through the R8 shader. YUYV/VYUY are
excluded for a different reason: their two-byte texels carry a two-pixel
macropixel phase a texel shift would break. Every plane offset the two-plane
NV12 import passes to EGL is still checked, not only plane 0 — a contiguous
import derives plane 1 as `plane0_offset + pitch * height`
(`nv12_plane1_offset`), which a `from_fd`-adopted buffer's unpadded pitch can
leave unaligned while plane 0 is fine, and chroma alone sampling zeros is a
colour shift rather than a black frame. The R8 entry point needs plane 0 only,
binding the combined plane as one R8 texture.

Because the Linux import can be wider than the logical image, the two `GL_TEXTURE_EXTERNAL_OES` camera programs (`draw_camera_texture_to_rgb_planar`, `draw_camera_texture_eglimage`) carry the same `src_extent` clamp as the `sampler2D` programs — the condition `GlPlatform::import_extent`'s contract puts on any leaf that reports a narrowed extent and has external-OES programs. A coordinate routed through `clamp()` depends on its precision qualifier: at the default `mediump`, Mali's fp16 ALU quantizes the sampled coordinate to about 0.625 texel at 1280 wide, which `LINEAR` smears across the whole frame. Every shader that computes on `tc` declares it `highp`, pinned by `mod tc_precision` in `gl/shaders.rs`; the rule tracks the name `tc` only, so a sample coordinate under another name needs its own check.

A `Grey` source is an R8 import, which an external sampler returns as (l, 0, 0, 1). The two camera programs therefore swizzle it on the texture: `draw_camera_texture_eglimage` points G and B at R for the draw and restores identity afterwards, and `draw_camera_texture_to_rgb_planar` draws every colour plane from R. GLES leaves `GL_TEXTURE_SWIZZLE_*` undefined on external textures, but every Linux driver the HAL runs on (Mali-G310, Vivante GC7000UL, V3D, Adreno 663) honours it, which the planar draw depends on for every source format; `test_opengl_grey_zero_copy_source_to_rgb` pins it on every GL platform. The import gate checks the pitch a `Grey` import uses rather than its width, so a pool tensor's 64-byte pitch keeps an odd-width image (638 wide at pitch 640) on the zero-copy path; a tight `Grey` pitch still needs a width divisible by 4.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/306 -->
**Destinations** at an unaligned base differ by driver. Mali-G310 on i.MX 95 and V3D render them correctly, and Vivante refuses them with an error (`eglCreateImage` returns `EGL_BAD_ACCESS` at offset 2080 while 2048 renders). Adreno renders them to the wrong place. Mali-G57 on the Genio 700 accepts the import, then faults the GPU job on the first draw into it at any offset that is not a multiple of 64 (every offset from 4 to 60 past a boundary, for `Rgba` and `Grey` alike): `glGetError` reports `GL_OUT_OF_MEMORY` (0x505), the kernel logs a job fault and sometimes resets the GPU, and the GL context returns 0x505 for every later call, whatever it draws into.

So a destination import starts at a 64-byte boundary wherever it can, on every driver. `render::dst_import` resolves where an import starts and the band the destination fills in it: on Linux a `view()`/`batch()` of whole rows of its parent that keeps the parent's row pitch and starts at a 64-byte aligned offset imports those rows alone, from its own plane offset, so its render target is the size of the tile; any other `view()`/`batch()` imports its root parent, from the parent's own byte offset, with the view as its band; a whole tensor imports from its plane offset. On Linux an unaligned start then moves down to the aligned base below it (`dma_import::resolve_dst_base`), the import widens by the difference, and the destination becomes a band starting that many pixels in, the same placement a view gets. The band reaches every consumer through the one resolution: the import attributes, the import cache key, the band `glViewport` and the scissor that limits letterbox clears to the band, so nothing outside the destination's bytes is drawn. The overlay setup (`setup_draw_renderbuffer_dma`) sets the same band viewport and scissors the overlay's clear to it. It covers `Rgba`, `Bgra` and `Grey`, and `PlanarRgb` and `PlanarRgba`, whose planes import as one R8 surface and share the shift. A planar import's width must be a multiple of 16 pixels, so it widens further to the next multiple when the rounded row fits the pitch and its last row stays inside the buffer, and keeps its own offset otherwise. It needs room in the pitch for the widened row and byte elements; a tight pitch, a packed `Rgb`, NV12 or float destination keeps its own offset. On Mali-G57 (`UNALIGNED_DST_MISRENDERS`, the list another Mali joins once it is measured to fault) and Adreno such a destination is not imported (`rejected_dst_plane`): `convert_via_engine` lowers it to the mapped-texture readback, an NV12 destination returns `NotSupported` naming the unaligned plane before a render plan is chosen, and the import functions refuse it as well, so the zero-copy float route declines it to the CPU. The same applies to an NV12 destination whose separately imported chroma tensor starts at an unaligned offset; a contiguous NV12 destination imports its luma and chroma rows as one surface, so only its own offset counts. On other GPUs the import is attempted at its own offset. Turning off the workaround for #306 or for #311 turns the destination rebase off as well, so each issue's probe imports its destinations at their own offsets.

**A reported failure needs no prediction.** The destination arms fall back the way the source arms do: `bind_dst` lowers to the mapped-texture path — render to a texture, read back through `map()` at the destination's offset and pitch — when the zero-copy setup fails, whatever the driver and whatever its reason, warning once per buffer and counting the decline in `ConvertStats::dst_import_fallbacks`. The guard covers the whole setup, not just `eglCreateImage`: attaching the image to the texture and the FBO can fail after the import succeeded, and nothing has been written to the destination yet either way. A GL error from the draw itself, after the import and its attachment succeeded, gets the same treatment one level up: `convert_via_engine` drops the import, counts the fallback, remembers the import so it is not drawn into again while the tensor it was refused for is alive (`cache::RefusedImports`, which holds each tensor's `BufferIdentity::weak` guard and drops the entries of tensors that are gone), and runs the convert again through the mapped-texture readback. An NV12 destination renders only into a zero-copy import, so a failed draw into one drops and remembers its plane imports and returns `NotSupported` for the CPU, and so does a failed draw into a zero-copy float destination (`render_float_dst`). Every destination import consults that list before its cache lookup, so a later convert, float convert or `draw_decoded_masks`/`draw_proto_masks` on the same buffer takes its own fallback instead of importing it again. Only the render into the attached destination counts: an attachment that fell back to the readback, a source that failed to open, and an intermediate pass rendered before the destination is attached, report their own errors. A GL error pending before the first write into the destination is reported as such, after the draw restores the state it set, such as the external texture's swizzle. That recovers a driver that reports the error and keeps its context. It cannot recover a GPU fault that loses the context, which is why the Mali-G57 destinations above are predicted rather than tried. The rebase costs nothing, so it runs on every driver; the decline costs a copy, so it runs only on the GPUs measured to need it.

The one destination question that must still be asked **before** the import
is `Platform::dst_import_places`, because the import it guards *succeeds* and
places the destination wrongly, producing no error to fall back from: ANGLE
over a D3D11 texture or an IOSurface binds a whole buffer from its origin, so
a destination rebuilt from a descriptor — carrying a plane offset but no
`view_origin` to lower to a viewport — would be rendered at the buffer's
origin. That question is about the offset **its own** import bases at, and
the two destination routes differ. `bind_dst` imports through
`Platform::import_buffer(.., for_dst = true)`, which imports what
`render::dst_import` resolves and places the destination by viewport, so that
site asks `render::dst_import` and a tile view is never gated however unaligned
its own bytes are.
`convert_via_engine`'s packed-RGB plan and the zero-copy float paths import
through `import_buffer_packed`, which passes `plane_offset()` straight to EGL
with no collapse, so those sites ask the raw offset.

A packed-RGB or planar `view()`/`batch()` destination is refused before the
lowering is chosen at all, because neither route can place one: the zero-copy
band is a `glViewport` in destination pixels that the `W*3/4` packed surface
does not have, and the mapped route's readback writes `dst_w`-wide rows at the
parent's pitch. Keying that refusal on the lowering would leave it reading a
decision a refused import can still change underneath it.

The packed-RGB plan asks for its destination import in `convert_via_engine`,
before pass 1 renders, rather than in the pass 2 that uses it: a
texture-lowered RGB destination is a different plan (one genuine RGB pass, no
`W*3/4` reinterpretation), so a refusal has to re-plan, and re-planning after
pass 1 would throw its work away. The import is cached, so pass 2's own call
is a hit. The float paths have no mapped-texture readback to lower to —
`read_pixels_into` packs `UNSIGNED_BYTE` — so a refused float destination
propagates and `ImageProcessor` runs the CPU converter.

For a `view()` destination the mapped-texture path renders into an offscreen
texture that is the tile, at origin (0, 0), so it does not carry the band
`glScissor` that places a tile inside a shared parent import, and its readback
places each row at the destination's pitch and writes nothing between the
rows — for a view those bytes are the parent's columns to the right of the
tile.

An NV source whose R8 import is refused for its unaligned offset, or by the
ANGLE leaves' own offset refusal, uploads the combined plane through the R8
shader rather than falling to `draw_src_texture`, which has no NV arm.

**Porting checklist (Windows/ANGLE-D3D11 is a leaf, not a
fork):** implement the trait (`init_display` over a shared ANGLE display
+ per-processor context, the three import methods, the attach calls,
`load_gl_once`), add the `Platform` alias arm — `rustc` rejects a partial
port via the trait + const assert, and the engine cannot be forked because
it reaches buffers only through `Platform::*`. The Windows leaf
additionally owns the DLL loader (`EDGEFIRST_ANGLE_PATH` → next to the
loading module → next to the executable → default search path). It does
**not** own the device or the adapter: the tensor crate creates the one
process `ID3D11Device` and selects its adapter
(`EDGEFIRST_D3D11_ADAPTER`, alias `EDGEFIRST_ANGLE_ADAPTER`), and this
leaf builds its display on that device with `eglCreateDeviceANGLE` — ANGLE
imports textures only from its own device, and every texture tensor lives
on the tensor crate's. The completion fence is the other half of that
split: `export_completion_fence` flushes GL and asks the tensor crate's
device to signal, and `record_completion` stamps the signalled value onto the
destination (`Tensor::set_gpu_write`) after every convert, deferred ones
included, so a D3D12 or CUDA consumer waits on the fence instead of a
blocking sync.

The platform-independent pieces live in modules compiled on every OS:
`gl::shaders_common` (the GLSL sources, including the NV→RGBA and
YUYV→RGBA bodies, byte-frozen by golden tests), `gl::core`,
`gl::cache` (`ImportCache<Platform::Import>` keyed by the
platform-neutral `BufferImportKey`), and `gl::resources`. `gbm` is
referenced only by `gl/context.rs` and `error.rs`.

The EGL flow itself differs by platform:

```mermaid
sequenceDiagram
    participant Tensor as Tensor (Dma)
    participant Backend as GL processor
    participant Driver as EGL+GLES driver

    Note over Tensor,Driver: Linux (DMA-BUF)
    Tensor->>Backend: clone_fd() → dmabuf fd
    Backend->>Driver: eglCreateImageKHR(<br/>EGL_LINUX_DMA_BUF_EXT, fd, ...)
    Driver-->>Backend: EGLImage handle
    Backend->>Driver: glEGLImageTargetTexture2DOES<br/>(tex_id, image)
    Note right of Backend: cached in EglImageCache<br/>by BufferIdentity

    Note over Tensor,Driver: macOS (IOSurface)
    Tensor->>Backend: iosurface_ref() → IOSurfaceRef
    Backend->>Driver: eglCreatePbufferFromClientBuffer(<br/>EGL_IOSURFACE_ANGLE, surface, ...)
    Driver-->>Backend: EGLSurface (pbuffer)
    Backend->>Driver: eglBindTexImage(<br/>pbuf, EGL_BACK_BUFFER)
    Note right of Backend: cached in ImportCache<br/>by BufferImportKey

    Note over Tensor,Driver: Android (AHardwareBuffer)
    Tensor->>Backend: hardware_buffer_ptr() → AHardwareBuffer*
    Backend->>Driver: eglGetNativeClientBufferANDROID(buffer)
    Backend->>Driver: eglCreateImageKHR(<br/>EGL_NATIVE_BUFFER_ANDROID,<br/>{EGL_IMAGE_PRESERVED})
    Driver-->>Backend: EGLImage handle
    Backend->>Driver: glEGLImageTargetTexture2DOES<br/>(tex_id, image)
    Note right of Backend: cached in ImportCache<br/>by BufferImportKey<br/>(persistent, like Linux)
```

The destination handling mirrors the source: on Linux the same
`EGLImage` can back an FBO color attachment via
`glFramebufferTexture2D`. On macOS the same pbuffer is sampled *and*
serves as the render target — `eglBindTexImage` makes it texture-
addressable while `glFramebufferTexture2D` makes it framebuffer-
addressable. Both bindings are valid simultaneously because ANGLE's
Metal backend reference-counts the underlying Metal texture.

### Linux NV12 / NV16 / NV24 → RGB convert (Path A / Path B)

Semi-planar YUV sources reach the GPU on Linux via one of two zero-copy
DMA-BUF import paths, selected by format (`processor/mod.rs::convert_to`):

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/301 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/317 -->
- **Path A — driver hardware-YUV (`samplerExternalOES`).** The two-plane
  DMA-BUF is imported as an `EGL_LINUX_DMA_BUF_EXT` EGLImage with a YUV DRM
  FourCC and sampled through `samplerExternalOES`; the driver does the
  YUV→RGB. `auto` takes it for multiplane NV12, which Path B cannot import;
  `EDGEFIRST_NV_CONVERT_PATH=sampler` forces it for single-plane NV12. On
  Vivante GC7000UL the GL backend samples no NV source through it: a forced
  `sampler` takes Path B, and a multiplane NV12 or NV16 source is a hard
  decline to the next backend, logged at warn once per format and size. It is *not* used for
  NV16/NV24 on the embedded drivers: `samplerExternalOES` either rejects the
  4:2:2/4:4:4 FourCC (Vivante: `EGL(BadMatch)`) or samples it incorrectly
  (Mali/V3D produce wrong pixels). `pixel_format_to_drm` therefore maps only
  NV12 among the semi-planar formats.
- **Path B — hand-written R8 `texelFetch` shader.** The *combined* semi-planar
  buffer is imported as a single-plane **R8** EGLImage (one `texelFetch`-able
  `TEXTURE_2D`; combined height = luma `H` + chroma rows: NV12 `ceil(H/2)`,
  NV16 `H`, NV24 `2H`). A core GL ES 3.0 shader (`generate_nv_to_rgba_*` in
  `gl/shaders.rs`, no `GL_OES_EGL_image_external` extension) does the YUV→RGB
  with direct 2D addressing — uniforms `chroma_shift` and `chroma_lines`, no
  per-pixel integer divide/modulo (the divide/modulo form is ~3.3× slower on
  Vivante GC7000UL, which is texture-fetch-bound for this kernel). This is the
  path **NV16 and NV24** use on all GPUs.

### Linux MM21 → RGB convert

An `Mm21` source is drawn by its own fragment programs (`MM21_RGBA_*` in
`gl/shaders_common.rs`, through `processor/mm21.rs::draw_mm21_source`). The
tiles are in raster order, `T = (stride / 16) * (align32(H) / 32)` of them
per plane: 512-byte luma tiles (16x32 pixels) and 256-byte chroma tiles (16x16 bytes).
Each plane is imported as an `R8` EGLImage that holds `2^group` tiles per
texture row, `(512 << group) x (T >> group)` for luma and
`(256 << group) x (T >> group)` for chroma; `group` (`Mm21Layout`) is the
smallest power of two that divides the tile columns and keeps both sides
within `GL_MAX_TEXTURE_SIZE`. The shader turns a pixel's `(x, y)` into a
texel with shifts and masks only, then does the same YUV→RGB as Path B, so
the nearest and bilinear programs reuse the NV bodies and an `Mm21` source
converts exactly as the NV12 it tiles. The planes are cached per buffer in
`tiled_egl_cache` (`GlCacheStats::tiled`); a host-memory source is uploaded
into the same textures.
`last_nv_convert_path` is `ShaderR8`. A zero-copy planar destination takes
the two-pass route (`TwoPassNvPlanar`), since no single-pass planar program
reads tiles.

Both paths feed the dtype-appropriate output render: u8/i8
RGB(A) into a zero-copy DMA target for the quantized NPU targets (imx8mp vx,
imx95 Neutron), or the RGBA8→PlanarRgb-F16 packer for the F16 targets
(Tegra/orin, macOS). `last_nv_convert_path` records which path ran
(`ExternalSampler`/`ShaderR8`/`Cpu`) so tests and the profiler can assert no silent CPU
fallback for a DMA NV* source.

### Linux packed RGB source → GPU (native `BG24` / R8 view)

A packed `Rgb` DMA-BUF source (three bytes per pixel, as the fused RGB JPEG decode writes) has no GPU texel format on most drivers, so `draw_rgb_dma_source` takes the first zero-copy import the GPU allows:

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/310 -->
1. **Native `BG24` import** (`RgbSourcePath::Native`) where `eglQueryDmaBufFormatsEXT` lists `DRM_FORMAT_BGR888` and the GPU reads it correctly (`rgb_native_import`): one RGB texel per pixel through `samplerExternalOES`, filtered by the texture unit. Mali-G310 today. Adreno lists `BG24` but its sampler reads past the end of the buffer, raising kgsl GPU page faults and multi-millisecond stalls whenever the buffer ends on a page boundary, so it is excluded. Vivante GC7000UL and V3D do not list it.
2. **R8 view** (`RgbSourcePath::R8Import`): the buffer imported as one R8 texture `row_stride` texels wide and `height` rows tall (`DmaImportAttrs::from_tensor_nv_r8`, cached with the NV imports), each pixel assembled from its three bytes by the `RGB_R8_RGBA_*` programs (`gl/shaders_common.rs`). The program follows the `NvSampling` the draw needs:

   | `NvSampling` | When | Fetches per pixel |
   |---|---|---|
   | `Single` | No resize, or `Interpolation::Nearest` | 3 `NEAREST` |
   | `Hardware` | Bilinear resize (default) | 6 `LINEAR`: each byte column sampled at its centre so only rows blend; the shader blends the two columns |
   | `Shader` | Bilinear resize with `EDGEFIRST_GL_NO_NV_HW_FILTER=1` | 12 `NEAREST`: four exact pixels blended in the shader |

   Taps use `texture()` at texel centres rather than `texelFetch`, which Vivante runs about 1.8× faster; a 1/1024-texel nudge keeps the `Hardware` column taps off the previous byte, which is another channel. An EGL import is not bound by `GL_MAX_TEXTURE_SIZE` the way an upload is: V3D (limit 4096) imports and samples a 1080p row's 5760 bytes exactly.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/347 -->
Where the driver refuses both imports (Vivante refuses a 4K row, 11520 bytes against its 8192-texel limit; Mali and Adreno an unaligned plane offset), the GL convert returns `NotSupported` and the CPU converts the buffer. It does not upload: uploading a 4K frame on Vivante costs 75 ms against 16 ms for the CPU convert.

**Prefer JPEG → NV12 → `convert()`.** This route keeps an RGB source off the CPU, but it does not make the fused RGB decode the faster workflow: decoding to native NV12 and converting on the GPU stays faster end to end on every board measured (`decode_pipeline_benchmark`, BENCHMARKS.md § *Decode → Letterbox Pipeline Benchmark*). The NV12 decode writes half the bytes, runs on the V4L2 hardware decoder where there is one (i.MX 95, which has no RGB output), and leaves YUV→RGB to the same draw as the resize, where the fused decode does it on the CPU. HAL clients should keep decoding to NV12 and use the fused RGB decode only when they need RGB pixels from the decode itself.

`last_rgb_source_path` records the route for tests. A planar or float destination renders the RGBA intermediate first (`TwoPassNvPlanar`, `convert_nv_to_float_two_pass`), as for NV sources. Other platforms store packed RGB as an RGBA8888 surface `W·3/4` texels wide, which has no import route yet, so an `Rgb` surface source there converts on the CPU.

### Grey destinations

A `Grey` render target (`GL_RED`) keeps only the red channel of a draw, so a colour source has to arrive there as luma. The GL backend writes what the CPU backend writes:

| Source | Result | GL route |
|---|---|---|
| `Rgb`, `Rgba` | BT.601 full-range luma | `ConvertPlan::TwoPassGrey`: pass 1 renders the RGBA intermediate through the ordinary packed convert, whatever route the source takes; pass 2 (`LUMA_2D_*`) writes its luma 1:1 into the destination |
| `Nv12`, `Nv16`, `Nv24` (single plane) | Y, limited range expanded to full | one pass through the NV programs with the chroma coefficients zeroed (`YuvToRgbCoeffs::luma_only`), always `ShaderR8`: the external sampler returns the driver's RGB, and on Vivante the sampler into an R8 target hangs the GPU |
| `Yuyv` DMA-BUF (Linux) | as NV | the R8 view of the buffer through the `YUYV_LUMA_R8_*` programs, which read each pixel's Y byte with the packed-RGB sampling bodies; a refused import declines to the CPU |
| `Yuyv` upload or IOSurface attach | as NV | the YUYV program with the chroma coefficients zeroed: the pair programs for an even-width upload, the `GL_RG` program for an odd-width upload or an IOSurface attach |
| `Grey` | a copy | one pass |
| multiplane `Nv12` | as NV | declines to the CPU: only the external sampler reads it |

A limited-range bilinear luma resize (NV or YUYV) filters in the shader, never through `NvSampling::Hardware`: the texture unit blends raw Y before the range expansion clamps its footroom to black, so rows of Y=0 and Y=32 would blend to 0 where the CPU gives about 10. Full-range luma needs no clamp and keeps the hardware filter.

The letterbox colour of a `Grey` destination becomes its luma (`CPUProcessor::rgba_to_grey`) in every channel before the output mapping is resolved, so the pad matches the CPU's whichever pass clears it, quantized destinations included; an output-domain pad (`pad_output`) recovers channel 0's sample into all three. Integer mapping uses channel 0's parameters, the only channel a `Grey` destination has.

### NV12 destinations

A u8 `Nv12` destination renders on GL only as a zero-copy import on a platform with `GlPlatform::NV12_DST` (Linux DMA-BUF, macOS IOSurface; a destination is single-plane or two-plane on Linux, single-plane or two-plane over a planar IOSurface on macOS); `dst_format_renderable` declines it in host or PBO memory, and `convert_via_engine` declines an i8 one and a `view()`/`batch()` one. `convert_to_nv12` declines, in `nv12_admit`, an odd width or height, a conversion `nv12_dst_decline` declines under the GPU's `Nv12DstPolicy` (the GPU named by its `GL_RENDERER`), a placement without a fill colour whose edges are odd, and one the platform cannot place or import or whose import does not hold the image. NV12 destination imports are cached in `dst_egl_cache`, one entry for a `Combined` destination and one per plane for a `Split` one; `egl_cache_stats().dst` counts them. The NV12 programs build on the first NV12 destination that reaches them; a failed build is logged once and declines that and every later NV12 destination, leaving other conversions on GL. The CPU then converts. `GlPlatform::import_nv12_dst` returns the render targets as `NvDstPlanes`:

| Variant | Surfaces | Luma pass | Chroma pass |
|---|---|---|---|
| `Combined { plane, width, height }` | one R8 surface, `width` = pitch, `height` = `h + h/2` | viewport rows `0..h` | viewport rows `h..h + h/2`, `chroma_row = h` |
| `Split { luma, chroma, chroma_rows, chroma_format }` | R8 luma `w × h`; chroma is R8 interleaved `w × chroma_rows` (`h/2`), or RG8 `w/2 × h/2`, one texel per 2x2 block, on ANGLE's planar surfaces | the luma surface | the chroma surface, `chroma_row = 0` |

`Nv12DstPolicy::for_renderer` sets each GPU's policy from its `RendererTraits`, checked in the order of the rows below. A same-size conversion has no resize, crop, placement, flip or rotation; an exact YUV copy is a same-size one from an NV12, YUYV or VYUY source that resolves to the destination's matrix and range. Hard declines apply always; soft declines apply while soft declines are on (see *Backend selection*).

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/304 -->
| GPU | Same-size | Resized | Exact YUV copies | Reason |
|---|---|---|---|---|
| Adreno | GL from 1920x1080 up, CPU below | GL | CPU | GL's fixed cost loses to the CPU on small frames |
| Mali | GL | GL | GL | GL is faster at every size |
| ANGLE (macOS) | GL from 1600x900 up, CPU below | GL | CPU | GL's fixed cost loses to the CPU on small frames |
| Vivante | CPU | GL, except from YUYV or VYUY | CPU | GL is slower than the CPU for same-size frames; a YUYV or VYUY source renders wrong, so it is a hard decline |
| Software rasterizer | hard decline | hard decline | hard decline | no accelerated NV12 destination |
| Any other GPU | CPU (soft) | CPU (soft) | CPU (soft) | not measured |

`ConvertPlan::ThreePassNv12` (`convert_to_nv12`):

1. The source renders into the RGBA intermediate through the ordinary packed convert, with every resize, crop, letterbox, flip and rotation.
2. `NV12_LUMA_FRAGMENT` writes Y 1:1 from the intermediate through the fullscreen quad.
3. `NV12_CHROMA_R8_FRAGMENT` writes U at even and V at odd columns from the mean of each 2x2 block, addressed by `texelFetch` on `gl_FragCoord` less `chroma_row`.

Framebuffer row 0 is memory row 0 on the destination import and on the intermediate, so both passes read intermediate row `y` for destination row `y`. The destination's width and height are even (an odd one is declined), so every 2x2 block lies inside the intermediate.

The coefficients are `colorimetry::rgb_to_yuv_coeffs` of `effective_colorimetry` of the destination, as on the CPU. A placement with a fill colour first clears the luma rows to the colour's encoded Y and draws its encoded U and V with `NV12_CHROMA_FILL_FRAGMENT`, both from `CPUProcessor::rgba_to_yuyv`; any placement then scissors the luma pass to its band and the chroma pass to the band rounded outward to whole chroma samples, as the CPU fills it. A placement with no fill colour must have even edges. A refused destination import declines as `NotSupported` and counts in `ConvertStats::dst_import_fallbacks`. `GLProcessorThreaded::dst_cpu_access` reports NV12 destinations as declined, so `create_image` keeps the CPU write access the fallback needs.

### macOS GL backend (unified engine over ANGLE)

macOS runs the same `GLProcessorThreaded` engine as Linux: each
`ImageProcessor` owns a dedicated worker thread holding a private ANGLE
context on the process-global Metal display (made current once, held
for the thread's life). The engine handles the macOS-specific
conversion shapes through the shared seam:

- **Sources** attach zero-copy as `TEXTURE_2D` (`eglBindTexImage`):
  RGBA/Grey through `draw_src_texture`'s attach mode, YUYV through the
  portable `GL_RG` `sampler2D` shader in `shaders_common`, NV* through
  the same R8 `texelFetch` ShaderR8 path Linux uses (Path A's
  `samplerExternalOES` does not exist on ANGLE — `EXTERNAL_OES = false`
  routes around it at compile time). A multiplane NV12 source over a
  planar IOSurface (`TensorDyn::from_planar_iosurface`) imports per
  plane instead: plane 0 as `GL_RED`, plane 1 as `GL_RG`, sampled
  through the native-plane route Windows uses, with hardware chroma
  sampling.
- **Destinations** attach the IOSurface pbuffer to the engine's FBO; a
  multiplane NV12 destination over a planar IOSurface attaches plane 0
  (R8) and plane 1 (RG8, one texel per 2x2 block), leaving padding
  between the planes untouched;
  heap destinations read back via `glReadPixels` exactly as on Linux.
- **NV* → PlanarRgb F16** (the model-input convert) is the engine's
  portable fused two-pass (`convert_nv_to_planar_float_two_pass`) — it
  also runs on Linux DMA-BUF f16 targets. The intermediate is the
  shared GPU texture (`packed_rgb_intermediate_tex`): zero-copy source
  → GPU → texture → GPU → zero-copy destination, no host transit.

macOS thereby has the engine's full conversion matrix (resize/letterbox everywhere, rotation/flip, int8, masks, view/batch tiling). Unsupported pairs return `NotSupported` and fall back to CPU. Each new IOSurface-renderable format needs:
- A FourCC entry for the destination layout in
  `tensor::iosurface::image_fourcc_and_bpe`. (For RGBA the FourCC is
  `'RGBA'` — not `'BGRA'` — so the CPU readback sees the bytes in the
  same order the tensor's logical `PixelFormat` reports. Mapping
  Rgba to `'BGRA'` looks correct under the GL pipeline but produces a
  silent channel swap on CPU readback; the existing similarity test
  catches it.)
- A matching `EGL_TEXTURE_INTERNAL_FORMAT_ANGLE` entry in
  `gl/iosurface_import.rs::ImageLayout::gl_internal_format` (the GL
  texture format must agree with the IOSurface FourCC — ANGLE
  validates this at `eglCreatePbufferFromClientBuffer` time).

### Colorimetry

YUV→RGB on every backend is driven by the source tensor's per-tensor
[`Colorimetry`](#colorimetry-1) (matrix + range), resolved at use-time; RGB→YUV
and YUV→YUV encode with the destination's own resolved colorimetry:

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/348 -->
- **Path B** (Linux R8 `texelFetch`, NV12/NV16/NV24) and the **macOS** NV
  shader compute the matrix *in the fragment shader* from six colorimetry
  uniforms (`y_offset`, `y_scale`, `c_vr`, `c_ug`, `c_vg`, `c_ub`) produced by
  `colorimetry::yuv_to_rgb_coeffs`. Correct on every GPU regardless of driver
  EGL-hint support (verified on Vivante GC7000UL, Mali-G310, V3D).
- **Path A** (`samplerExternalOES`, driver YUV) sets the matching EGL
  `YUV_COLOR_SPACE_HINT` / `SAMPLE_RANGE_HINT` from the resolved colorimetry.
  Hint-ignoring drivers (Vivante) apply a fixed BT.601-limited matrix
  regardless. `auto` takes Path B for single-plane NV12 on every GPU.
  Multiplane NV12, which Path B cannot import,
  takes Path A, except on Vivante, where the GL backend declines it.
- Packed **YUYV/VYUY**: the **macOS** YUYV shader threads the same six
  colorimetry uniforms as the NV path (`yuv_to_rgb_coeffs`), so an untagged
  720p source resolves to BT.709 limited and matches the camera fixture (~0.997
  on ANGLE). On **Linux** a single-plane YUYV DMA-BUF is imported as RGBA at half its
  width, one texel per pixel pair (Y0, U, Y1, V), and the pair programs thread
  the same six uniforms: `YUYV_PAIRS_2D_*` reads one pair per output pixel
  with `NEAREST` sampling, and `YUYV_PAIRS_BILINEAR_2D_*`, for a draw that
  rescales under bilinear interpolation, converts the four pixels around the
  sample point, each with its own pair's chroma, and blends them in RGB with
  every tap clamped to the crop. A convert that resamples a zero-copy YUYV
  DMA-BUF into more destination pixels than its source region holds, or on
  Vivante into fewer and more than a third of them, first
  converts the region unscaled into a view at the origin of an RGBA DMA-BUF
  staging image the processor keeps, then resamples that rectangle of the
  staging image as an `Rgba` source. The staging image grows to the widest and
  tallest region converted so far and is reused for every smaller one, so
  regions of changing sizes share one allocation and one import. An even-width
  upload takes the same programs.
  An odd-width YUYV DMA-BUF, or one whose pair import the driver refuses, takes
  Path A with the EGL hints.

See the [Colorimetry](#colorimetry-1) section for the full design.

### Output mapping

`options::OutputMap::resolve` folds the convert's `Normalization` (`(x - mean) / std` on 0–255 values, RGB order) and, for a u8 or i8 destination, the destination's `Quantization` into one per-channel affine on 8-bit samples, in the destination's channel order:

- float: `y = x * scale + offset`;
- integer: `clamp(floor(x * scale + offset + 0.5) + zero_point, lo, hi)`, stored as the low byte. Rounding is half up, before the integer zero point is added, which matches the GL shaders, so the CPU and GL paths agree on ties.

Alpha maps to `x / 255` for float destinations and stays the raw byte for integer ones. An integer destination without quantization uses scale 1/255 and zero point 0 (u8) or -128 (i8), which is the plain copy and the `x ^ 0x80` bias; a non-default normalization on one is `InvalidOptions`. When the resolved map equals that plain mapping and no output-domain pad is set, `output_map_for` returns `None` and every backend runs its unmapped path.

- **CPU** (`cpu/normalize.rs`) converts into the u8 scratch, then maps it row by row: NEON on aarch64 (48-byte blocks against a 12-lane coefficient pattern, which covers 1-, 3- and 4-channel packed rows and a planar plane), scalar elsewhere, with the same unfused arithmetic. An output-domain pad is written over the letterbox band afterwards.
- **GL float** shaders apply `sample * norm_scale + norm_offset` (`FloatNorm`, set per convert; identity is exact) and write the precomputed pad.
- **GL integer**: every int8 program is linked in two builds from one source. The default build compiles `quantize()` as the plain `(q + 128) mod 256` bias in literals, so a convert without a mapping runs a shader with no mapping uniforms. The mapped build (`#define QUANT_MAPPED`, linked on the first mapped convert) reads the coefficients as uniforms: per-program state that `load_int_quant` uploads only when a convert's mapping differs from the loaded one, with the rounding offset and zero point folded in (clamp bounds shifted by the zero point, the wrap to a negative stored byte as one `step`). `use_int8_set` swaps the builds, with the uniform locations each draw caches, between the processor's int8 fields and `int8_alt`. Literals matter on Vivante, where the int8 draws are ALU-bound: the uniform build costs 10-13% on planar output there. A mapped u8 destination renders through the int8 programs. The planar draws swizzle each plane's channel into `.r`, so `set_plane_quant` points a mapped program at that plane's colour coefficients for each plane draw. The letterbox `glClear` writes the mapped pad bytes.
- An **output-domain pad** on an integer destination is first replaced by the pixel pad that maps to it exactly (`OutputMap::sample_for`), when every channel has one, so every route renders it, two-pass ones included; otherwise a two-pass route (pass 1 pads with a pixel colour, pass 2 maps it) declines and the CPU writes it. The NV→float two-pass route samples its pass-2 letterbox rectangle 1:1 from the intermediate and writes the pad outside it, so it takes either pad. GL also declines a mapped `Bgra` integer destination.
- **G2D** declines any non-default mapping.

### Resampling and source crops

`ConvertOptions::interpolation` (`Interpolation::{Nearest, Bilinear}`; `Bicubic` and `Area`, which describe reference pipelines, run `Bilinear` with a warning logged once per mode) selects how a convert resamples when the source region and the destination differ in size. Options without one use the processor's setting, `ImageProcessorConfig::interpolation` or `set_interpolation` (default `Bilinear`). `EDGEFIRST_INTERPOLATION`, read once when the processor is created, overrides both. The dispatcher resolves the mode into the options it hands each backend, and each backend applies it for that convert only (the GL worker receives it with the convert message), so processors shared by models with different filters need no per-model reconfiguration. `set_interpolation` reaches the backends only when the mode changes. Bilinear uses half-pixel centres, the OpenCV `INTER_LINEAR` convention that detectors are trained with. A convert that does not resize reads each source pixel exactly in either mode.

- **GL texture paths** (packed sources, the external sampler, the float path) set the source texture's `MIN`/`MAG` filter to `LINEAR` or `NEAREST`.
- **GL NV Path B** picks one of three program families per draw, on the CPU from the draw geometry. There is no uniform branch: Vivante GC7000UL does not reliably honour one, and on V3D and Adreno the untaken half slows every draw.

  | `NvSampling` | When | Fetches per pixel |
  |---|---|---|
  | `Single` | No resize, or `Interpolation::Nearest` | 3 (`texelFetch` of Y, U, V) |
  | `Hardware` | Bilinear resize, chroma plane bindable | 2 `LINEAR` samples: Y from the combined R8 plane, (U, V) from a GR88 import of the chroma plane or an RG8 upload |
  | `HardwareYuv` | Bilinear resize of an NV12 import where the chroma view is refused and the GPU has `GL_EXT_YUV_target` (Mali-G310, whose import formats include no two-channel 8-bit format), and the source has at most ten pixels per output pixel: the import's cost grows with the whole source, so a stronger downscale is cheaper in `Shader` | 1 `LINEAR` sample of the NV12 import through `__samplerExternal2DY2YEXT`, which returns raw (Y, U, V) for the in-shader matrix |
  | `Shader` | Bilinear resize, chroma view refused (unaligned chroma offset on Mali/Adreno, non-Linux platforms), or `EDGEFIRST_GL_NO_NV_HW_FILTER=1` | 12: four `Single` conversions blended in RGB |

  A **two-plane source** (a native `DXGI_FORMAT_NV12` texture on Windows; `GlPlatform::nv_native_planes` reports its luma extent) has no combined plane: its luma import is plane 0 alone and its chroma is only plane 1, so every draw of it takes `Hardware`, with both textures `NEAREST` when the draw does not resize, which reads the same texels `Single` does. Its luma and chroma scales come from the planes' own extents, so a narrowed pool tensor samples inside its logical image. When the chroma plane cannot be imported, the source is uploaded through `map()`, which lays it out as the combined plane.

  `Hardware` interpolates chroma on its own grid, centred on the luma pixels each sample covers (JPEG siting). `Shader` and the CPU backend instead replicate each chroma sample across its luma pixels before blending. The two agree closely on natural content and part on chroma that changes every one or two samples.
- **GL packed RGB sources** read through the R8 view take the same three samplings with their own programs (see *Linux packed RGB source → GPU*); the hardware-assisted one blends rows in the texture unit and columns in the shader.
- **GL YUYV pairs** are sampled `NEAREST`. A draw that rescales under `Bilinear` takes the bilinear pair program, which converts the four pixels around the sample point and blends them in RGB, as NV `Shader` does; every other draw reads one pair per output pixel. A zero-copy YUYV DMA-BUF resampled into more pixels than its source region holds, or on Vivante into fewer than it holds and more than a third of them (`stages_yuyv_resample`), is converted unscaled into an RGBA staging image first, and the staging image is resampled through `LINEAR`. Under `ConvertMode::Fast` (`set_convert_mode`, `EDGEFIRST_CONVERT_MODE=fast`) on Vivante, a bilinear downscale of a zero-copy YUYV source that resolves to BT.601 limited range is drawn through the external sampler instead (`fast_yuyv_sampler`), whose fixed decode is that matrix and range.
- **G2D** scales with a fixed hardware filter. Under `Nearest` it declines converts that resize, so GL or the CPU backend runs them.
- **CPU** uses `fast_image_resize`: `Nearest`, or `Interpolation(Bilinear)` for `Bilinear`. Its kernel keeps two taps per axis at every scale, so it matches `INTER_LINEAR` and the GL paths on downscale as well as upscale (the adaptive `Convolution(Bilinear)` would anti-alias below 1×, as PIL does).

**Source crops.** A crop's texture coordinates span its true edges, so a crop drawn 1:1 (a SAHI tile) samples exactly on its texels. What keeps a `LINEAR` kernel inside the crop is a clamp of each sample point to the crop's half-texel-inset rectangle (`render::sample_clamp_rect_within`, the `src_extent` uniform), not an inset of the coordinates. An inset changes the crop's scale: it shifts every sample of a 1:1 crop by up to half a texel and stretches a resized one. A draw that does not rescale samples an RGB-family source `NEAREST`, so a 1:1 crop copies its texels on GPUs whose `LINEAR` weights blend a neighbour into a sample a fraction of a texel off centre. The NV programs clamp each tap to the crop in the same way.

### ANGLE constant gotchas

The `EGL_ANGLE_iosurface_client_buffer` extension uses these
constants (lifted from `ANGLE/include/EGL/eglext_angle.h`):

| Constant | Value | Purpose |
|----------|-------|---------|
| `EGL_IOSURFACE_ANGLE` | `0x3454` | Client buffer type passed to `eglCreatePbufferFromClientBuffer`. |
| `EGL_IOSURFACE_PLANE_ANGLE` | `0x345A` | Which IOSurface plane to bind (0 for single-plane, separate calls for NV12 Y/UV). |
| `EGL_TEXTURE_RECTANGLE_ANGLE` | `0x345B` | Texture target for the pbuffer — but **most callers want 2D, not rectangle**. |
| `EGL_TEXTURE_TYPE_ANGLE` | `0x345C` | GL type token for shader sampling (`GL_UNSIGNED_BYTE` etc). **Easy to confuse with 0x345B.** |
| `EGL_TEXTURE_INTERNAL_FORMAT_ANGLE` | `0x345D` | GL internal format the IOSurface bytes are interpreted as (`GL_RG`, `GL_RGBA`, `GL_BGRA_EXT`). |
| `EGL_BIND_TO_TEXTURE_TARGET_ANGLE` | `0x348D` | Required EGL config attribute: must equal `EGL_TEXTURE_2D` for the pbuffer to be `eglBindTexImage`-able. |

Swapping 0x345B and 0x345C compiles and fails only at runtime, as an `EGL_BAD_ATTRIBUTE`.

### GL thread architecture

`GLProcessorThreaded` is the public, thread-safe wrapper. It spawns a
dedicated OS thread that owns the EGL context and all GL state
(`GLProcessorST`). Operations are sent as `GLProcessorMessage` enum
variants through a channel and block on a oneshot reply. This design is
required because EGL contexts are thread-local — every GL call must happen
on the thread that created the context.

The one exception is a PBO map/unmap/delete issued **by the GL worker itself**,
mid-message. The context is already current on that thread, and sending would
block on the capacity-1 queue the thread is the only consumer of, so the
operation runs inline instead. See `GL_WORKER` in `gl/threaded.rs`: the worker
id is matched so a worker only ever services its own context inline, and the
mapped-buffer set is thread-local so the inline and message paths share one
view of what is mapped.

A PBO owned by one worker and mapped from **another** is refused under the
`Full` serialization policy: the mapping thread holds the process-wide
per-message lock the owning worker needs in order to answer, so the send would
never be replied to. Under `LifecycleOnly` there is no such lock and the map
goes through the channel as usual.

The [`PboOps`](https://docs.rs/edgefirst-tensor/latest/edgefirst_tensor/trait.PboOps.html)
trait bridges the tensor crate and the GL thread. `PboTensor` (defined in
the tensor crate) holds an `Arc<dyn PboOps>`; the image crate's
`GlPboOps` implementation of that trait is what owns the `WeakSender` to
the GL-thread channel. When the tensor needs to map / unmap / delete the
PBO, it calls into the `PboOps` impl, which sends a message through the
channel. The weak sender ensures PBO tensors don't prevent GL thread
shutdown — see
[`crates/tensor/ARCHITECTURE.md#pbo-tensors-and-the-weaksender-pattern`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/ARCHITECTURE.md#pbo-tensors-and-the-weaksender-pattern).

**This crate is the client side of the callback channel.** The GL buffer and
the GL worker thread belong to `edgefirst-image` and stay here; the tensor
crate never makes a GL call on either backend. What `Tensor::from_pbo` hands
across is the channel — an `ef_client_state` (an opaque context plus a
`retain`/`release` pair) and the buffer's two op functions — over which
`libedgefirst_tensor` builds real PBO storage. `retain` and `release` govern
that channel and nothing else: this crate's own destructor stays the sole
caller of `glDeleteBuffers`.

What comes back is deliberately narrow. Every PBO call site in this crate
reads exactly two facts off a tensor, `pbo_id()` and `pbo_is_mapped()`, and
those two are the whole surface. No call lends a `PboTensor<T>`: the `dynamic`
backend has no `PboTensor<T>` to lend once the buffer lives in the library,
and a borrow that exists on only one backend cannot be the signature this
crate compiles against on both.

### GL programs

`GLProcessorST` compiles and links each GL program the first time a draw needs it, not when the processor is created. Each program is a `LazyProgram` (`gl/resources.rs`) holding its fragment source, a setup function that loads its constant uniforms and resolves the uniform locations its draws read, and a cell for the linked program or the failure. Linking leaves the previously bound program bound. A link runs inside the message that needs it: under the per-message lock with the `Full` policy, and in parallel across processors with `LifecycleOnly`.

A program that fails to build logs a warning once and is never rebuilt. Every conversion that draws with it returns `Error::NotSupported`, which `ImageProcessor` treats like any other GL decline, and conversions that draw with other programs stay on GL.

Two kinds of uniform state outlive a draw, and a program takes the current values as it links:

- the `colors` and `opacity` of the segmentation and colour programs (`DrawUniforms`), which `set_class_colors` and the draw calls upload to the linked programs and hold for the rest;
- the `quantize()` coefficients of the mapped int8 programs (`QuantPrograms`), where each mapped program registers as it links.

Some programs build earlier. The Y2Y NV programs link at creation where `GL_EXT_YUV_target` is present, since whether they build decides `NvSampling::HardwareYuv`. The proto repack compute program builds at creation with `EDGEFIRST_PROTO_COMPUTE=1`. The NV12 destination programs build together on the first NV12 destination.

### GLES 3.1 context and the optional compute path

At context creation time, the GL thread attempts a GLES 3.1 context first;
on failure it falls back to GLES 3.0 (no compute shaders).

When GLES 3.1 is available, an opt-in compute shader path can perform the
HWC→CHW proto-tensor repack on the GPU. Enable it with
`EDGEFIRST_PROTO_COMPUTE=1`. If compilation fails at runtime, the
implementation logs a warning and falls back to CPU repack transparently —
no API changes.

### Destination lowering (`bind_dst`)

Every u8/i8 `convert()` lowers its destination through one seam: the pure
classifier `render::lower_dst(zero_copy_import, dst_memory)` picks the
lowering and `bind_dst()` performs the GL work, returning a `DstTarget`
that tells the engine what completes the convert.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/307 -->
| Lowering | Destination | Render target | Completion |
|----------|-------------|---------------|------------|
| `ZeroCopy` | DMA (with EGL dma_buf import) | dst's own EGLImage (texture-FBO; a renderbuffer when `EDGEFIRST_OPENGL_RENDERSURFACE=1`) | none — render writes the buffer |
| `TexturePbo` | PBO | offscreen texture seeded from the PBO via UNPACK | `glReadPixels` into the PBO PACK binding |
| `TextureMem` | Mem/Shm (or DMA without import, or a PBO another processor allocated) | offscreen texture seeded from the mapped tensor | `glReadPixels` into the mapped tensor |

One `convert_via_engine` executes every u8/i8 convert: the pure plan table
`render::plan_convert(src_fmt, src_host, dst_fmt, lowering)` picks one of the five plans.

| Plan | Selected when | Why |
|------|---------------|-----|
| `TwoPassPackedRgb` | `dst_fmt == Rgb` on a `ZeroCopy` lowering | GL has no 3-byte render format, so pass 2 packs into the destination reinterpreted as RGBA8 at `W*3/4 × H`. Texture lowerings render genuine RGB in one pass and stay `SinglePass`. |
| `TwoPassNvPlanar` | any planar `dst_fmt` on a texture lowering (`TextureMem`/`TexturePbo`), **or** a source with no import (Mem/Shm/PBO) or an NV12/NV16/NV24/MM21 source into a planar destination on any lowering | Pass 1 is the ordinary `convert_to` packed path (which handles every source format, including a heap source, on every platform); pass 2 deinterleaves RGBA into the planes and reads back through the same `DstTarget` `SinglePass` uses. |
| `TwoPassGrey` | a `Grey` destination from an `Rgb`, `Rgba` or `Bgra` source | See *Grey destinations*. |
| `ThreePassNv12` | an `Nv12` destination on a `ZeroCopy` lowering | See *NV12 destinations*. An `Nv12` destination on a texture lowering is declined to the CPU. |
| `SinglePass` | everything else | One render pass into the bound target, then the lowering's readback. |

The `TwoPassNvPlanar` gate is a *capability* fact, not a Vivante carve-out:
the single-pass planar shader (`draw_camera_texture_to_rgb_planar`) is built
only where `Platform::EXTERNAL_OES` is true — never on ANGLE or Android — and
even on Linux, where it is built, its source import is unconditionally
DMA-only. A texture-lowered planar destination therefore has no single-pass
route for *any* source format, and semi-planar NV has none even zero-copy
(no multi-plane EGLImage/IOSurface binding for the planar shader). Only
non-NV → planar on a zero-copy destination keeps the proven single-pass
EXTERNAL_OES route. The Vivante GC7000UL single-pass GPU hang
is subsumed by the same plan rather than gated separately.

Single-pass converts share the same `bind_dst → render → readback` body for every src/dst memory combination. The two-pass functions are render strategies, not duplicated dispatch.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/342 -->
**Source feeds.** Every draw feeds its source one of three ways, counted in
`ConvertStats` and named by `src_feed`: `import` (a DMA-BUF attached as the
texture's storage), `pbo` (a PBO read through `GL_PIXEL_UNPACK_BUFFER`, a
copy the GPU makes), or `upload` (a CPU map uploaded with `TexImage2D`). The
last two share one primitive, `Texture::upload` with an `UploadSource`, used
by the packed arm of `draw_src_texture` (RGB, RGBA, Grey, and YUYV as an
RGBA pair texture at an even width, or an RG8 texture at an odd one), the NV R8 combined-plane upload in
`draw_nv_texture_2d`, and the float source feed. So a PBO or host source
reaches the same shaders as an imported one on every plan: YUYV and NV12
from a PBO are how a Jetson, which has no DMA-BUF import, converts camera
formats on the GPU. On a Vivante GPU with zero-copy import,
`check_src_format_supported` declines YUYV from host memory or a PBO, and NV
from a PBO, to the CPU: uploading such a source there is up to 3.4x slower
than the CPU converter. Mali, Adreno and V3D upload them, which is faster
than the CPU. Such a source is one the DMA-BUF heap could not place; the
DMA-BUF allocator takes the system heap when CMA is full, so that case is
rare.

A PBO is fed through the unpack binding only when this processor allocated
it. GL buffer names belong to a context and each processor's context shares
nothing, so another processor's PBO, or one wrapped with
`ef_tensor_wrap_pbo`, names a different buffer here. `OwnedPbos` records the
`PboOpsVtable` address of every PBO a `GLProcessorThreaded` hands out, with a
`Weak` of that allocation's ops so a freed address is never matched. The
vtable lives in the allocation's shared handle, so every `view()` reports it on
both tensor backends; a `BufferIdentity` cannot serve, since its id is derived
from the buffer name alone and the dynamic backend derives a fresh one per
handle. Any other PBO is read, and as a destination
written, through its own map, which the owning worker serves. Both decision tables
(`lower_dst`, `plan_convert`) are host-tested in `render.rs` with no GL
dependency, so a new platform changes capability *inputs*, never the
tables.

**Planar render-target geometry.** A planar destination's render target is
full `dst_w × (dst_h · channels)` single-channel R8 — the planar shader draws
each plane as one full-width quad, so there is no `/4` texel packing to
compensate for. Sizing the target at `dst_w/4`
has no shader that packs four plane bytes per texel and silently
truncates. The `W*3/4` reinterpretation belongs to `TwoPassPackedRgb` alone.

**The PBO lowering never maps:** a `PboMap` message sent from the GL thread goes back to the queue that thread itself drains, and is serviced inline (see the GL thread architecture section); the lowering does not map. `bind_dst` seeds the render texture by binding the PBO as `GL_PIXEL_UNPACK_BUFFER` and calling `glTexImage2D` with the view's byte offset into that buffer (GL reads directly from the PBO; the argument is an offset, not a pointer, and a null there would make every view of one PBO upload the parent's origin), and the readback targets the PACK binding. Mem tensors map directly — no channel round-trip — so the `TextureMem` lowering may map freely.

**Int8 letterbox bias is lowering-independent:** the int8 fragment shader
maps rendered pixels (`quantize()`) and no readback un-maps them, so the
letterbox clear colour is pre-mapped (`int8_bias_clear`: the convert's mapped
pad, else the plain `^ 0x80`) on every lowering alike.

### CUDA registration of PBO tensors (u8 and float)

A PBO-backed tensor can be registered with CUDA and accessed as a device
pointer — no host copy. Both directions use this: a **float** convert
destination written via `glReadPixels(GL_PIXEL_PACK_BUFFER)` and bound to
TensorRT (below), and a **u8** source (e.g. an RGB destination the codec's
nvJPEG backend decodes into via `cuda_map()`, then GL samples for `convert()`).

**Registration** happens on the GL worker thread at `create_image()` time via
`cudaGraphicsGLRegisterBuffer`, for **both** the u8 PBO path (`create_pbo_image`)
and the float PBO path (`create_pbo_image_dtype`) — `register_pbo_cuda` is called
from each. It is **best-effort**: without libcudart (or if the GL context is not
CUDA-interop-capable, e.g. a Mesa software context) it is a no-op and the tensor
remains a normal CPU/GL buffer. There is **no lazy path** — if a PBO was not
registered at creation, `cuda_map()` returns `None` (and CUDA consumers such as
the nvJPEG backend transparently fall back). The registration persists for the
lifetime of the `PboTensor` and is shared across all `cuda_map()` calls on it.

**Aliasing rule**: while `CudaMap` is alive, GL must not write into the PBO.
The aliasing rule is a caller convention enforced by the scoped `CudaMap`
guard lifetime: the caller maps per inference and drops the guard before
the next `convert()` call. The guard's `Drop` impl returns the PBO to GL
(via `cudaGraphicsUnmapResources`) so the next `convert()` can write into
it. No runtime check in the GL worker tracks active CUDA maps.

**Thread constraints**: `cudaGraphicsMapResources` (called on each
`cuda_map()`) must run on the GL-context thread. The resulting device
pointer is usable from any thread via the per-device CUDA primary context.
The `CudaGlOps` trait routes the map/unmap calls through the existing GL
thread channel, the same mechanism used by `PboOps` for PBO map/unmap.

**Drop order**: `CudaGraphicsResource` (the registered handle) is owned
inside `PboTensor` in a field declared before the PBO's GL object ID. Rust's
field-drop order guarantees `cudaGraphicsUnregisterResource` runs before
`glDeleteBuffers`, satisfying the CUDA–GL interop spec requirement.

For the full CUDA type model, `CudaHandle` variants (GlBuffer vs
ExternalMem), and DMA-BUF import path, see
[`crates/tensor/ARCHITECTURE.md § Zero-copy CUDA tensor mapping`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/ARCHITECTURE.md#zero-copy-cuda-tensor-mapping).

### CUDA → TensorRT integration contract

The supported zero-copy hand-off to a CUDA/TensorRT client is the **output**
path: allocate the convert destination through `create_image()` (a GPU **PBO**),
`convert()` into it, then `cuda_map()` and bind the device pointer:

```text
decode/import → src → convert(src → dst = create_image(PlanarRgb|Rgb, F16|F32))
             → CudaMap m = dst.cuda_map()
             → trt_context.setInputTensorAddress(name, m.device_ptr())
             → enqueueV3(stream)
```

Contract the client must honour:

- **Lifetime.** The destination tensor *and* the live `CudaMap` guard must
  outlive every `enqueueV3` that reads the pointer. Drop the guard only after
  the inference stream has synchronised (`cudaStreamSynchronize` or the
  set-input-consumed event). Dropping it early returns the PBO to GL.
- **Synchronisation.** `convert()` finishes its GL work before `cuda_map()`
  returns, so the device buffer is ready when bound. The producer (HAL convert)
  and the consumer (TRT) are otherwise on independent streams; the guarantee is
  "convert complete → map → enqueue". Shared-stream / external-semaphore
  pipelining is a future optimisation.
- **Layout / alignment.** The output is tight (no row padding) NCHW planar F16
  (`PlanarRgb`) or NHWC `Rgb` F32 — `CudaMap::len()` equals the logical byte
  size. The device pointer is **256-byte aligned**, satisfying TensorRT's
  `setInputTensorAddress` requirement.

**Jetson (Orin) note.** Orin has no `/dev/dma_heap`, so semi-planar YUV sources
have no GPU convert path (that needs a DMA-BUF EGLImage). The CPU JPEG decoder
emits native **NV12 / NV16 / NV24 / GREY** into an `mmap`'d PBO; `convert()`
runs on the **CPU** (colorimetry-correct) and writes the result into the
CUDA-registered output PBO, which is then `cuda_map`'d — the zero-copy is the
*output* to TensorRT, not the decode. This is exercised end-to-end per format by
`gl::tests::jpeg_{nv12,nv16,nv24,grey}_convert_cuda_devptr` (verified on GTX 1080
and Tegra Orin) and the C-API `cuda_devptr_roundtrip` test.

**DMA-BUF → CUDA import (`cudaImportExternalMemory`, `ExternalMem`)** is a
separate, **experimental** path used only when a tensor is *both* a self-owned
DMA-BUF *and* on a CUDA device. NVIDIA documents `cudaImportExternalMemory` on a
dma-buf/opaque fd as **unsupported on Tegra/Orin** (use the EGLImage interop
instead); it is left in place for discrete-x86 experimentation but is **not** the
Jetson path and is not part of the supported contract above.

### Batched preprocessing: building a batch via convert()

Inference engines that support batching expect a single, fully-assembled
`[N, H, W, C]` (or planar `[N, C, H, W]`) input tensor — not N separate
buffers stitched together at invoke time. The HAL builds that batch
**forward**, calling `convert()` once per source image into a distinct *tile*
of one reused destination tensor, rather than reconstructing it backward from
per-element sub-views.

```text
jpeg/png ─► source ─► convert ─► (batch tile n) ─► invoke ─► output ─► decode
            (codec sets        (glViewport+scissor     (full        (batch-aware:
             shape/stride/      into dst.batch(n);       batched)     whole-map +
             format)            each call imports                     ndarray index)
                                its own offset+id)
```

- **Source.** The codec decodes an arbitrary-resolution JPEG/PNG into a
  pre-allocated source tensor whose buffer may be larger than needed, then sets
  that tensor's `shape`, `row_stride` (GPU-aligned: 64 B embedded, 192 B for packed `Rgb`, 256 B Nvidia),
  and `PixelFormat` to match what was decoded (`Nv12`/`Nv16`/`Nv24`/`Grey`, or
  `Rgb` for PNG). A distinct (dims, stride, format) source legitimately mints a
  fresh source EGLImage.
- **Convert into a tile.** A batch is assembled by calling `convert(src,
  dst.batch(n), …)` (or `dst.view(region)`) once per source image, or — for one
  import + one sync — `convert_deferred(src, dst.batch(n), …)` in a loop then a
  single `flush()`. On Linux a `view`/`batch` sub-view that spans whole rows
  of its parent is imported on its own, at its own plane offset and size, so
  each tile renders into a target of its own size and its import is cached
  under the tile's geometry. Any other sub-view resolves its **parent**
  (`view_origin` = parent dims + the tile's origin): the GL backend keys the
  destination EGLImage on the **parent** identity+geometry, sibling tiles
  share **one** import, and each is a `glViewport`/`glScissor` band into it.
  `convert_deferred` defers the
  per-tile `glFinish`; `flush` issues one `finish_via_fence`. `N` is the leading
  dimension prepended to the base layout (packed `[N,H,W,C]` or planar
  `[N,C,H,W]`), so a tile is element *n*, contiguous in memory either way (a
  row-band in the physical render target).
- **Source sub-rectangle.** `src.view(region)` (equivalently `Crop.source`)
  selects a sampling window, lowering to `src_rect_uv` — it adjusts UV sampling,
  not the imported texture, so it does not re-key the source EGLImage.
- **Letterbox.** Letterbox is a **resize mode** (`Crop { fit: Fit::Letterbox }`),
  not a placement: it preserves the *source* aspect ratio while filling the
  requested *destination* shape (the tile, or the whole tensor for `N==1`),
  padding the remainder. The backend clears the destination region to the
  background, then renders the aspect-preserved content within it — identically
  whether the destination is a view/tile or the whole tensor.

A view is **render state, not a buffer attribute**: it carries the parent tensor
plus a `Region`, shares the parent's `BufferIdentity`, and never enters the
EGLImage cache key. Per backend:

| Backend | Destination tile lowering | Note |
|---------|---------------------------|------|
| OpenGL  | `glViewport`+`glScissor` to the tile rect on the parent FBO/EGLImage | scissor isolates the clear |
| G2D     | the tile is the destination crop rectangle of the blit | the blit's destination address and stride come from the tile; only a row stride that isn't a whole number of pixels is rejected up front, and any other tile G2D can't take fails the blit like any G2D error |
| CPU     | a base `offset` + the **parent's** `row_stride` into the parent buffer | the writer strides by the parent pitch, not a tile-local tight stride |

**Accelerated `convert()` outputs an RGB-family colour (`Grey` / `Rgb` / `Rgba` / `Bgra`), packed `HWC` or planar `CHW`, plus `Nv12` on GL** (see *NV12 destinations*) — chroma is otherwise a *source* concern, and the G2D path renders `Yuyv` destinations and declines `Nv12`/`Nv16` ones, plus a YUV-to-YUV pair with a different matrix or range (see *Backend selection*). NPUs require packed/aligned inputs and models are trained to match. (The CPU backend also renders `Yuyv` from `Yuyv`, `Nv12`, `Rgb`, `Rgba` and `Grey`, `Vyuy` from `Vyuy`, and `Nv16` and `Nv12` from `Yuyv`, `Vyuy`, `Nv12`, `Rgb`, `Rgba` and `Grey` (`Nv12` also from `Nv16` and `Nv24`), so such a convert is correct but lands on the CPU unless the GL backend takes it. The CPU backend also takes a `Bgra` source to every destination it takes from `Rgba`, by swizzling it into an `Rgba` scratch first; `Bgra` to `Bgra` stays in `Bgra`. It takes an `Mm21` source to every destination it takes from `Nv12`, by detiling it into an `Nv12` scratch first (`cpu/mm21.rs`). The GL backend refuses `Bgra` sources, so under `Auto` a `Bgra` source lands on the CPU, IOSurface-backed ones included, except that G2D can take a `Bgra` to `Bgra` blit.) The `Rgb` output uses the "4-into-3" packing trick (four RGB pixels written as three RGBA texels); `Grey` renders to `GL_RED` (see *Grey destinations*).

**Packed vs planar tiles.** Both are contiguous (`N` is outermost), so a tile is
a row-band in the *physical render target* either way:
- **Packed `HWC`** dst: element *n* occupies physical rows `[n·H, (n+1)·H)`; the
  "4-into-3" packing is horizontal and composes with the vertical band.
- **Planar `CHW`** dst (e.g. `PlanarRgb` F16): the packer renders into a packed
  render target (RGBA16F `(W/4, 3H)` per element); element *n*'s slab is the
  row-band `[n·3H, (n+1)·3H)` of that target. The per-tile pack pass writes into
  element *n*'s band — the tile viewport/scissor is computed in
  **packed-render-target** coordinates, not logical `[C,H,W]`.

OpenGL destination-tile obligations:

- **Scissor every clear.** `glViewport` clips the rendered quad but **not**
  `glClear`. When every tile shares the background, clear the **whole** batched
  destination **once** before the loop (a full-surface fast-clear); per-tile
  scissored clears (`glEnable(GL_SCISSOR_TEST)` + `glScissor(tile)`) apply only
  when tiles differ in background. A clear must never wipe a sibling tile.
- **Top-down destination band.** The destination DMA EGLImage is **top-down**:
  GL framebuffer row 0 maps to memory row 0 (verified on-target — a tile rendered
  at GL `y` lands in memory band `y`), because the renderer's texcoords already
  flip the sampled image upright. So tile *n*'s `glViewport`/`glScissor` y is just
  its top-left `region.y` (= `n·H`), **not** a bottom-left `parent_h − (y+H)`
  flip. (`gl/render.rs::region_to_viewport` encodes the bottom-left flip for a
  *bottom-up* surface and is not used by this top-down DMA path.)
- **Sync once per batch.** A plain `convert()` ends with `glFinish()`, so a loop of N converts incurs N pipeline syncs. `convert_deferred` defers that finish on every render route (the single-pass route, the packed-RGB, planar, grey and NV12 multi-pass routes and the float routes) and `flush()` issues a single `finish_via_fence` for the whole batch; the CUDA map path auto-flushes a pending batch before handing the device the buffer. A readback into a `Mem` destination is synchronous, since `glReadPixels` into client memory waits for the render. A readback into a PBO is deferred too, unless its rows are then re-laid out in a CPU mapping of the PBO. `tile_into_with_fence` replaces the single sync with one native fence where the platform exports one.
  **Current limit:** the band lowering handles the single-pass geometry only. A
  `view`/`batch` destination on a zero-copy lowering whose format is packed
  `Rgb` or any planar layout reinterprets the render-target geometry
  (`W*3/4 × H`, `H*3` bands), which the band path does not yet compute, so the
  GL backend declines it and the tile falls through to CPU.

**Source import churn.** Each distinct source re-imports (~100–300 µs); across a
run that is O(images) unless bounded. Reuse a fixed-capacity ring of source
tensors sized to the codec's decode-ahead depth and re-`configure_image()` them so
the live source EGLImages stay warm and bounded. Reconfiguring a reused buffer
must re-import at the new geometry: because the cache key includes the import
geometry (`width`/`height`/`row_stride`/`format`) alongside `BufferIdentity.id`
and `chroma_id`, a buffer reused at a new size **re-keys to a fresh import**
rather than returning a *stale* image.

Edge contracts (testable invariants):

- An out-of-bounds `view(region)` / `batch(n ≥ N)` returns an error, never clamps.
- Two regions sharing one `BufferIdentity` used as **src and dst** of the same
  `convert()` is **undefined** (the GL backend binds the whole EGLImage as both
  texture and FBO), even if their rects are disjoint.
- `batch(0)` on an `N==1` tensor is observably identical to the whole tensor.
- Filling tile *n* never alters tile *m≠n* (scissor isolation); unfilled tiles of
  a partially-assembled batch have undefined contents.
- Master oracle for every tile: a tile equals a standalone full-buffer
  `convert()` of the same source into a fresh single-image destination.

### SAHI input tiling (`tiling.rs`)

Small-object detection in a 4K frame runs the model at its native input
resolution over an overlapping grid of native-resolution crops — SAHI
(Slicing Aided Hyper Inference). `tiling.rs` is the input half of that; the
detection-merge half lives in `edgefirst_decoder::tiling`, and the two share
one `TilePlacement` type (re-exported here) so the lift back to full-frame
coordinates cannot drift from the crop that produced it.

**Grid.** `tile_grid` lays a uniform row-major grid using **EvenDist**
spacing. `overlap_ratio`
is a *minimum*: the step is `floor(tile · (1 − overlap))` and the origins are
then redistributed evenly, so the first tile starts at 0, the last lands
exactly on `frame − tile`, and every tile is full-size. Realized overlap is
always at least the requested ratio. There is no flush-to-edge or clip
alternative — one spacing method, no configurability. An axis whose frame
extent is no larger than the tile yields a single whole-frame crop.

**Three entry points, one geometry.**

| Method | GPU work | Destination | Use |
|---|---|---|---|
| `plan_tiles(src_w, src_h, &cfg)` | none — pure geometry | — | Size pools up front; drive a pipelined tile stream |
| `alloc_tile_batch(n, &cfg, …)` | allocation only | one tall `tile_w × (n · tile_h)` parent via `create_image` | Reused per frame |
| `tile_into(&src, &mut batch, &cfg)` | one deferred convert per tile, then a single `flush` | row-band `view` of the tall parent | Whole frame in one batch |
| `tile_into_with_fence(&src, &mut batch, &cfg)` | as `tile_into`, with one native fence for the batch in place of the CPU wait | row-band `view` of the tall parent | Whole frame in one batch, handed to a consumer that waits on the fence |
| `tile_one(&src, &mut slot, &placement, &cfg)` | one deferred convert, caller flushes | a caller-owned model-input slot | Overlap preprocessing with inference |

**Preprocessing.** `TilingConfig::with_options` sets the `ConvertOptions`
every tile is converted with (fit, placement, pad, normalization; rotation
and flip are refused); each tile replaces the source crop with its own.
`plan_tiles` takes each tile's `TilePlacement::content_region` from
`ConvertOptions::content_region` against the frame, so the decoder's lift
inverts exactly the rectangle the tile convert paints, for either placement.

**The zero-copy property rests on how the source crop is selected.** Each
tile passes its crop as `ConvertOptions::source(region)` — sampling the whole-frame
tensor through texture coordinates — and **never** as `src.view(region)`. A
viewed source would mint one EGLImage import per tile and turn `N` tiles into
`N` imports. On V3D, which converts the whole of an imported source to its
texture layout for every draw, the GL backend makes that view itself for an
`Rgba` or `Grey` source whose crop covers at most half of it
(`GLProcessorST::src_window`), and the import cache keys each window by its
own offset and size. A destination tile that spans whole rows of its parent
is imported on its own on Linux; other sibling tiles share the parent's
import and are selected by `glViewport`/`glScissor` (see
[Batched preprocessing](#batched-preprocessing-building-a-batch-via-convert)).
`tile_into` therefore costs roughly one GPU sync for the whole frame rather
than one per tile.

`render_tile` renders into a row band when the destination holds at least `placement.count · tile_h` rows and the band is not the whole destination; otherwise it converts into the destination directly. `TilePlacement` geometry arriving from the C and Python bindings is validated in `placement_to_source_region`: negative, non-finite, fractional, or zero-extent values are rejected rather than truncated.

### CPU cropped convert (the tiling fallback)

When no GPU accepts the pair, tiles land on the CPU backend, and a crop that
costs a whole-frame decode per tile is `N`× the work it should be. Two
mechanisms keep the cost proportional to the crop.

**Fused NV → planar strip path.** `convert_nv_to_planar_fused` decodes YUV
into packed RGB one cache-resident 32-row strip at a time and NEON-
deinterleaves each strip straight into the destination planes, so the
full-size packed intermediate never round-trips through DRAM. It takes an
optional source `region`. Exactly two shapes reach it: the whole-frame case
(no crop, destination the same size as the source) and a **scale-identity**
crop — crop extent equal to the destination extent, no rotation or flip, full
destination placement, and a chroma-aligned origin. Any other shape (a real
resize, a partial destination placement, a misaligned origin) falls through
to the general pipeline. Nothing is ever snapped or shifted into alignment.

Alignment follows the subsampling: NV12 (4:2:0) needs an even `left` *and*
`top`, NV16 (4:2:2) only an even `left`, NV24 (4:4:4) neither. A crop whose
`left` is 0 — the whole frame and every left-edge tile — slices the parent
planes directly and stays zero-copy, because each stride-sized chunk the
`yuv` crate walks is a real, fully-owned source row. The one exception is
NV12 at odd height that is not flush with the source's bottom edge: the
crate's 4:2:0 odd-last-row handling reads `chunks_exact(2·stride)
.remainder()`, which is the region's own last row only when the slice holds
exactly `height` rows, so that case packs. Every non-zero `left` packs.
Chroma scratch rows round up to an even byte count
(`out_w.div_ceil(2) * 2`) for NV12/NV16, leaving room for the trailing U+V
pair an odd-width crop still needs.

**Resize halo.** For everything that does resize, the pre-resize intermediate is sized to the crop rather than the frame (`pre_resize_region` → `extract_nv_region`, the `image.convert.cpu.extract_region` span). `fast_image_resize` clamps its filter window to the *image* bounds, not the crop rect, so a cropped convert legitimately samples a margin of real neighbouring pixels; reproducing that margin — the halo — is what lets the intermediate shrink without changing a single output byte.

The halo is computed, not assumed. The HAL's `Bilinear` uses `Interpolation(Bilinear)`, which holds a fixed `support` regardless of scale; `Convolution`, whose adaptive radius is `support · max(scale, 1)`, is modelled for completeness, and shows why a fixed radius would be wrong. `filter_halo` reads the support from the configured `ResizeAlg` (`Box` 0.5, `Bilinear`/`Hamming` 1, `CatmullRom`/`Mitchell` 2, `Gaussian`/`Lanczos3` 3, `Custom` from the filter itself) and derives the reach as `ceil(radius − scale/2)`. An algorithm it cannot model (`SuperSampling`, or anything a future upstream release adds) returns `None` and the caller keeps the full-frame intermediate and its unchanged output.

`HALO_SLACK = 1` is added to every modelled reach, and the path depends on it. Growing the extracted rect beyond the filter's true reach cannot change an output pixel — the extra columns are never sampled — but a *zero* halo can: an already-chroma-aligned crop would grow by nothing, the rebased source rect would become the whole intermediate, `needs_resize` would flip to false, and control would pass to `flip_rotate_ndarray_pf`, which assumes tightly-packed destination rows and so bypasses the padded-destination destride. Only `Nearest` has a zero reach of its own, and the slack keeps it off that path.

Byte-exactness across this whole path is frozen by the per-architecture
golden fixtures in `tests/crop_golden.rs` — see
[`TESTING.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/TESTING.md#golden-fixtures-for-cropped-convert).

### CPU backend threading

The CPU backend runs its parallel work on rayon's global pool. Every parallel path cuts the destination into row bands that the pool's threads take as they become free, so a faster core takes more bands than a slower one. A band is a whole number of rows, each band writes its own rows only, and the bytes written are the same for any band size and any thread count, including one.

**Format conversions.** `for_each_band` and `for_each_nv12_band` in `cpu/convert.rs` cut a conversion whose rows are independent into bands of `ceil(16384 / width)` rows, rounded up to an even count for a 4:2:0 plane, and call the conversion kernel once for each band. An image under 131072 pixels, a pool of one thread, and an image no taller than one band are a single call on the calling thread.

| Conversion | Runs |
|---|---|
| NV12, NV16, NV24 → RGB, RGBA | In bands |
| YUYV, VYUY → RGB, RGBA | In bands |
| RGB, RGBA → NV12 | In bands |
| RGBA → GREY | In bands |
| YUYV, VYUY → NV12 | In bands on a machine with equal cores; a single call on one with unequal cores |
| RGB ↔ RGBA | A single call |
| RGBA ↔ BGRA | A single pass on the calling thread that exchanges the first and third byte of each pixel |
| Same-format copy | A row copy on the calling thread |
| Every other pair | A single call |

A BGRA destination of any other source is the RGBA conversion above followed by the in-place byte exchange on the calling thread.

**Unequal cores.** `cores_differ` reads `/sys/devices/system/cpu/cpu<N>/cpu_capacity` for every CPU, and `cpufreq/cpuinfo_max_freq` in the same directories, once for the process. The cores are unequal when the lowest value of either file is under four fifths of the highest. A machine that exposes neither file, and every system other than Linux and Android, has equal cores. A `CPUProcessor` takes the answer when it is created.

**Bilinear resize on unequal cores.** `fast_image_resize` cuts each pass of a resize into as many equal parts as the pool has threads. On a machine with unequal cores `Resampler::in_bands` in `cpu/resize.rs` runs every bilinear resize that resamples both axes in its place, in the resampler's own order, vertical then horizontal:

- **Vertical pass.** `bilinear_tap` and `bilinear_span` compute the resampler's tap positions, weights and fixed-point precision for the crop, and `blend_rows` applies them: each intermediate row is the weighted sum of two or three source rows, rounded and clamped as the resampler does. Rows are computed in bands of `ceil(16384 / source width)` rows.
- **Horizontal pass.** The intermediate rows are cut into four row groups, each a multiple of four times the thread count in rows, and each group is one `fast_image_resize` call that resamples the horizontal axis only. The resampler cuts a group into up to one part for each thread, and the pool's threads take the parts as they become free.
- **Intermediate.** The vertical pass writes into `resize_rows`, a retained buffer of output-height rows that hold only the source columns the horizontal taps read: the crop's columns and the taps at its edges. The horizontal pass reads the rows as an image of that width with the crop moved to its left edge. `narrowed_taps_match` checks that the resampler's fixed-point horizontal taps over those columns alone are the taps over the whole source width; for a crop where they differ the rows hold the whole source width and the crop keeps its place.
- **Small resizes.** An output under 65536 pixels runs both passes on the calling thread with a single resampler call.

The path writes the bytes `fast_image_resize` writes for the same resize; `resizes_for_unequal_cores_match_the_resampler` compares the two over stretched, letterboxed, cropped, rotated and flipped converts of every pixel size. Nearest-neighbour resizes, resizes of one axis, and every resize on a machine with equal cores are a single `fast_image_resize` call, which the resampler threads itself.

**Flip and rotation.** `flip_rotate_ndarray_pf` reduces a flip and a rotation to one mapping, `PixelWalk`: destination pixel `(y, x)` is source pixel `origin + y * row_step + x * col_step`, counted in pixels of the tight source. A row whose column step is 1 is copied whole, a row whose column step is -1 is copied pixel by pixel in reverse, and a quarter turn fills eight destination rows together so that each read takes eight adjacent source pixels. An image of 131072 pixels or more runs its rows, or its eight-row tiles, across the pool.

### EGL image cache

The OpenGL backend maintains three independent LRU caches of EGLImages —
`src_egl_cache` for source tensors, `dst_egl_cache` for destination tensors,
and `nv_r8_egl_cache` for the Path-B single-plane R8 source imports (keyed
identically to `src_egl_cache` but holding R8 imports, so the two never
collide on the same buffer). `egl_cache_stats()` reports all three
separately. The full key (`EglCacheKey`) is the tensor's **`BufferIdentity.id`**
(plus `chroma_id` for multi-plane sources) **and the imported geometry**
(`width`, `height`, `row_stride`, `format`) — the geometry distinguishes a
pooled buffer reused at a new size via `configure_image`. A `view()`/`batch()`
destination that imports its parent keys on the **parent**: it contributes
the parent's geometry and `plane_offset = 0`, so sibling tiles collapse to
the parent's single cached EGLImage and are selected with
`glViewport`/`glScissor`; one of whole rows on Linux keys on its own offset
and size, as its own EGLImage (see [Batched preprocessing](#batched-preprocessing-building-a-batch-via-convert)).
A non-zero `plane_offset` participates in the key only for a genuine
offset-distinct *import* — a foreign DMA-BUF whose data starts past the fd
origin, or a multi-plane chroma plane — never as a batch-tiling mechanism.

`BufferIdentity` is defined in
[`crates/tensor/src/lib.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/src/lib.rs)
and pairs a globally unique monotonic ID with an `Arc<()>` liveness guard:

```text
BufferIdentity {
    id:    u64,     // unique per allocation; new value from each from_fd() call
    guard: Arc<()>, // cache entries hold Weak<()>; when tensor drops, weak dies
}
```

When a tensor is freed, its `Arc<()>` guard drops. The cache holds only a
`Weak<()>` reference, so `sweep()` detects dead entries without an explicit
removal call.

| Pattern | Cache behaviour | Performance |
|---------|----------------|-------------|
| Same tensor object reused across frames | Hit on every frame | Fast — no EGLImage re-import |
| New tensor wrapping the same fd each frame | Miss on every frame | Slow — re-imports each call |
| `dst` of call N reused as `src` of call N+1 | Hit in both caches | Two separate entries, no collision |

Key implications:

- `ef_tensor_builder_wrap()` always allocates a new
  `BufferIdentity`. Callers that re-wrap the same fd each frame will see a
  cache miss every `convert()`. **Hold the tensor alive across frames.**
- Content written into a DMA-BUF between calls (e.g. by a V4L2 decoder) is
  visible on the next call. EGLImage is a handle to live physical memory,
  not a snapshot.
- The `last_bound_src_egl` optimization skips
  `glEGLImageTargetTexture2DOES` when the source EGLImage has not changed
  between consecutive calls. Safe — the texture already points at the
  correct DMA-BUF memory.
- A `glFinish()` is issued at the end of every `convert()`. This guarantees
  GPU reads of source and writes to destination are complete before return,
  making it safe to chain calls and to read the destination immediately after.

See [Appendix C: DMA-BUF Identity and Tensor Caching](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md#appendix-c-dma-buf-identity-and-tensor-caching)
in the project ARCHITECTURE.md for the cross-crate cache story (V4L2
fd recycling, inode-keyed cache, GStreamer adaptor integration).

### NV12/NV16/NV24 → PlanarRgb two-pass render

A single-pass semi-planar-YUV → PlanarRgb shader causes a GPU hang on the
Vivante GC7000UL (NXP i.MX 8M Plus).
The two-pass split is the plan for every NV\* → planar convert on every GPU, for the
capability reasons in [Destination lowering](#destination-lowering-bind_dst):

```text
Pass 1:  NV12/NV16/NV24 → RGBA (intermediate)
         All geometry: resize, crop, rotation, flip, letterbox
Pass 2:  RGBA → PlanarRgb (at destination resolution)
         Deinterleaves RGBA to three planes via sampler2D variants
```

Pass 1 renders into the `packed_rgb_intermediate_tex` texture, which the packed-RGB plan also uses. Pass 2 uses the same shader infrastructure as direct RGBA → PlanarRgb, and classifies its target through the same `bind_dst` seam `SinglePass` uses, so a heap or PBO destination reads back identically. The function is `convert_nv_to_planar_two_pass`; selection is `render::plan_convert`'s, not an `is_vivante` branch.

**Multi-pass invariant.** Every multi-pass GL flow keeps its intermediate
GPU-resident — a pass renders into an engine-internal texture that the
next pass samples; a pass never reads back so a later pass can re-upload.
The four pass-structured flows and their intermediates:

| Flow | Intermediate | Sync between passes |
|---|---|---|
| `convert_to_packed_rgb` | `packed_rgb_intermediate_tex` | none (same-context ordering) |
| `convert_nv_to_planar_two_pass` | `packed_rgb_intermediate_tex` | none |
| `convert_nv_to_planar_float_two_pass` | `packed_rgb_intermediate_tex` | none (one fence at end) |
| `render_proto_int8_two_pass` | `proto_dequant_texture` (RGBA16F array, persistent FBO) | none |

`glReadPixels` appears only at **endpoints** (a heap/PBO destination the
caller handed us); uploads appear only at **ingestion** (a tensor source
the caller handed us). Anything between source bind and destination
write stays on the GPU.

## Mask Rendering

YOLO segmentation models produce **proto masks** (shared basis at reduced
resolution, typically 160×160) and per-detection **mask coefficients**:

```text
mask_raw[i] = coefficients[i] @ protos       # (proto_h, proto_w)
```

The image crate exposes three rendering pipelines paired with the decoder's
mask APIs:

| Workflow | Decoder source (public API) | Image-side render | Best for |
|----------|-----------------------------|-------------------|----------|
| Materialized | [`Decoder::decode()`](https://docs.rs/edgefirst-decoder/latest/edgefirst_decoder/struct.Decoder.html#method.decode) | `draw_decoded_masks` | Already have mask matrices |
| Fused proto path | [`Decoder::decode_proto()`](https://docs.rs/edgefirst-decoder/latest/edgefirst_decoder/struct.Decoder.html#method.decode_proto) | `draw_proto_masks` | Real-time overlay from protos; see the backend table below |
| Tracked materialized | [`Decoder::decode_tracked()`](https://docs.rs/edgefirst-decoder/latest/edgefirst_decoder/struct.Decoder.html#method.decode_tracked) (via [`edgefirst-tracker`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/)) | `draw_masks_tracked` | Single-call decode + track + render |
| Tracked proto | [`Decoder::decode_proto_tracked()`](https://docs.rs/edgefirst-decoder/latest/edgefirst_decoder/struct.Decoder.html#method.decode_proto_tracked) | `draw_proto_masks` (with track-augmented detections) | Tracked overlay from protos |

### Which backend draws `draw_proto_masks`

`ImageProcessor::draw_proto_masks` does not run the fused shader unless OpenGL is forced. The path depends on the backends the processor holds and on `EDGEFIRST_FORCE_BACKEND`:

| Processor | Path | Mask |
|-----------|------|------|
| Default, CPU and OpenGL present | Hybrid: `CPUProcessor::materialize_segmentations` builds each detection's mask over its proto crop, then OpenGL `draw_decoded_masks` overlays them. If the overlay fails the fused CPU draw runs. | Binary, at proto resolution, scaled by the overlay |
| Default, no OpenGL | Fused CPU draw | Per destination pixel, bilinear over the protos |
| Default, no detections, G2D present | G2D | None |
| Forced `opengl` | Fused OpenGL draw (`render_proto_segmentation`) | Per destination pixel, in the fragment shader |
| Forced `cpu` | Fused CPU draw | Per destination pixel, bilinear over the protos |

The fused CPU draw is a scalar loop over every destination pixel of every box and is two orders of magnitude slower than the hybrid path; a CPU-only caller gets the hybrid path's speed from `materialize_masks` followed by `draw_decoded_masks`.

Proto formats each path accepts:

| Protos | Coefficients | Hybrid (CPU materialize) | Fused OpenGL | Fused CPU |
|--------|--------------|--------------------------|--------------|-----------|
| `i8` NHWC | `i8`, `i16` | NEON exact integer kernels | CPU repack, `RGBA8I` | Scalar |
| `i8` NHWC | `f32`, `f16` | NEON f32 kernel | CPU repack, `RGBA8I` | Scalar |
| `i8` NCHW | `i8` | NEON exact integer kernel on the planes | CPU repack, `RGBA8I`; direct `R8I` upload for the two-pass mode except on Vivante and PowerVR | Scalar |
| `i8` NCHW | `f32`, `f16` | NEON f32 kernel on the planes, a scalar loop off aarch64; transposed to NHWC first with per-channel quantization | CPU repack, `RGBA8I`; direct `R8I` upload for the two-pass mode except on Vivante and PowerVR | Scalar |
| `i8` NCHW | `i16` | Channel-major scalar loop | CPU repack, `RGBA8I`; direct `R8I` upload for the two-pass mode except on Vivante and PowerVR | Scalar |
| `f32`, `f16` NHWC | `f32`, `f16` | NEON f32 kernel | Repack to `R32F` or `RGBA16F` | Scalar |
| `f32`, `f16` NCHW | any | `NotSupported` | `NotSupported` | Scalar |

`mask_benchmark` measures every cell as `materialize_masks/<protos>/n<count>` and `draw_proto_masks/<backend>/<protos>/n<count>`.

### MaskOverlay

```rust,ignore
pub struct MaskOverlay<'a> {
    pub background: Option<&'a TensorDyn>, // blit before drawing masks
    pub opacity: f32,                       // 0.0 invisible, 1.0 opaque
    pub content_region: Option<[f32; 4]>,  // [xmin, ymin, xmax, ymax] in
                                            // model-input normalized space;
                                            // maps decoder output back to
                                            // original image coords when set
    pub color_mode: ColorMode,             // Class | Instance | Track
                                            // (Track currently behaves
                                            //  like Instance — see below)
}
```

### Box outlines and palette

Both draw calls render each detection's box before its mask. Box style is
processor state, set alongside the palette rather than per call, so it reaches
every drawing backend the same way `set_class_colors` does (GL, the threaded
GL wrapper and CPU; G2D refuses both) and the C draw signatures stay fixed:

- **Width.** `set_box_line_width(width)` sets the outline thickness in
  destination pixels (default `DEFAULT_BOX_LINE_WIDTH`, 3; 0 is
  `Error::InvalidOptions`). The outline lies outside the box edges, so the box
  interior is never covered, and is clipped at the image border. GL draws it
  as a quad ring `width` pixels beyond the normalized box; CPU rounds the box
  to pixel edges and fills the same `width` pixels on each side, writing each
  outline pixel once.
- **Alpha.** Masks and boxes read the same 20-entry palette, and both blend
  over the destination with the colour's alpha × `MaskOverlay::opacity`
  (GL `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` on RGB, destination alpha kept; CPU
  the same integer blend as the mask fill). The default palette's alpha is
  0.7, so default boxes are 70% opaque on every backend.

### Fused proto→pixel algorithm (`draw_proto_masks`)

Instead of computing the matmul at proto resolution and upsampling the
result, the fused path upsamples the proto field itself and evaluates the
dot product at every output pixel:

```text
For each output pixel (x, y) inside detection bbox at 640×640:
    bilinear_sample(protos, proto_coords(x, y))  → 32 interpolated values
    dot(coefficients, interpolated_protos)        → raw logit
    sigmoid(raw)                                  → mask value [0, 1]
    threshold at 0.5 → blend color onto pixel
```

Algebraically equivalent to bilinear-after-matmul (both bilinear
interpolation and the dot product are linear), but avoids materializing the
intermediate tensors. Key design choices:

- **No proto-resolution crop** — the full 160×160 proto field is sampled,
  avoiding the boundary erosion artifact of crop-before-upsample approaches.
- **Sigmoid after interpolation** — sigmoid is nonlinear, so applying it
  after spatial operations preserves dynamic range through interpolation.
- The draw path uses the sigmoid value directly for alpha-blend weighting.

This is mathematically equivalent to Ultralytics' `retina_masks=True`
(`process_mask_native`) for binary mask output. Empirical validation across
26 matched detections on COCO val2017 confirms **0.993 mean mask IoU**
between the two methods.

### CPU implementation

`CPUProcessor::draw_proto_masks` evaluates the fused algorithm for one destination row at a time. A row applies every detection whose box covers it, in detection order, so overlapping boxes blend in the same order on every row. When the boxes cover 4096 pixels or more in total the rows run across rayon's global pool; below that they run on the calling thread. Channel-last protos are read as four contiguous slices of one value per proto, and channel-first protos one value at a time at the plane stride. A pixel is drawn when its logit is zero or above and skipped when it is below -1e-6; the sigmoid is evaluated only for a logit between the two and for NaN, where its rounded value decides.

### GPU implementation (OpenGL)

Draw path (`draw_proto_masks`) — sigmoid shaders with alpha blending:

The fragment shader computes `sigmoid(logit)` and blends the detection color
onto the framebuffer using `GL_SRC_ALPHA / GL_ONE_MINUS_SRC_ALPHA`. The GPU
renders one quad per detection; the fragment shader evaluates the mask at
every output pixel.

#### Shader variants

The variant is chosen by the pure `proto_dispatch::plan_proto` table —
`(proto dtype, layout, compute availability, GL_OES_texture_float_linear,
int8 interpolation mode) → ProtoPlan { upload, program, count_uniform }`
— host-tested exhaustively, the same shape as `render::plan_convert` and
`float_dispatch::classify_float_render`. All uploads land in one shared
immutable `TexStorage3D` array recreated on any (dims, internal-format)
change (`ensure_proto_texture`).

| Plan (upload / program) | Proto storage | Interpolation | Notes |
|---------|---------------|---------------|-------|
| `I8CpuRepack` / int8-nearest | `RGBA8I` quantized (4 protos/layer) | Nearest `texelFetch` | One fetch per layer. |
| `I8CpuRepack` / int8-bilinear | `RGBA8I` quantized (4 protos/layer) | Manual 4-tap bilinear | The int8 mode a processor starts with, except on V3D, PowerVR and Mali. Four fetches per layer. |
| `I8Layers` / int8-two-pass | `R8I` quantized | Hardware `GL_LINEAR` after the dequant pass | Channel-first (`ProtoLayout::Nchw`) int8 protos, uploaded as they are with no repack, with or without `EDGEFIRST_PROTO_COMPUTE`, except on Vivante and PowerVR. Channel-first float protos return `NotSupported`. |
| `I8LayersRepack` / (any int8 program) | `RGBA8I` quantized (4 protos/layer) | As selected | Channel-first int8 protos, repacked on the CPU: the nearest and bilinear modes everywhere, the two-pass mode on Vivante and PowerVR. |
| `I8Compute` / (any int8 program) | `R8I` data via SSBO → `R32I` | As selected | GLES 3.1 compute HWC→CHW repack; opt-in via `EDGEFIRST_PROTO_COMPUTE=1`. |
| `I8…` / int8-two-pass | dequant render → `RGBA16F` | Hardware `GL_LINEAR` | The int8 mode a processor starts with on V3D, PowerVR and Mali (`default_int8_mode`). Dequant pass into a persistent, dims-gated FBO texture; tail layer zero-guarded for `num_protos % 4 != 0`. |
| `F32R32f` / f32 | `R32F` float | Hardware `GL_LINEAR` | Requires `GL_OES_texture_float_linear`. |
| `F32ToRgba16f` / f16 | `RGBA16F` (4 protos/layer) | Hardware `GL_LINEAR` | Capability fallback when float-linear is absent (force for testing: `EDGEFIRST_GL_NO_FLOAT_LINEAR=1`). |
| `F16Rgba16f` / f16 | `RGBA16F` (4 protos/layer) | Hardware `GL_LINEAR` | Native-f16 protos; never widened to f32. |

Control quantized proto interpolation via
`processor.set_int8_interpolation_mode(...)`.

> **G2D limitation:** the NXP G2D hardware accelerator does not support
> mask rendering. It draws only zero-detection frames, with `g2d_clear` or
> `g2d_blit`, and `ComputeBackend::Auto` sends those frames to G2D first.
> A `draw_*` call with detections returns `NotImplemented` on G2D. Use an
> OpenGL-capable processor (pass an `egl_display`) or fall back to CPU
> rendering for frames with detections.

#### Vivante shader performance cliff and the eager-materialize workaround

The fused OpenGL `draw_proto_masks` path (a processor forced to
`opengl`) runs on Mali / Panfrost (i.MX 95) and on desktop GPUs, where the per-pixel
sigmoid + dot product runs comfortably under real-time even at large
detection counts. **On Vivante GC7000UL (i.MX 8M Plus)** the same
shader can fall off a cliff for models with many detections or large
proto fields, reaching multi-second per-frame latency. The driver's
fragment-shader scheduling on this part does not amortise the
per-quad-per-pixel work the way mainline GPUs do.

The safe pattern on Vivante (and as a defensive choice for any
deployment that may run on it) is to **materialise masks once on the
CPU** via `materialize_masks` immediately after decode, free the proto
data, and then render with the cheap `draw_decoded_masks` blit:

```rust,ignore
// On the decode thread:
let masks = processor.materialize_masks(
    &detections,
    &proto_data,
    letterbox_norm, // Option<[f32; 4]>
    MaskResolution::Scaled { width: dst_w, height: dst_h },
)?;
drop(proto_data); // free the proto tensor immediately

// On the render thread (or the same thread, just later):
processor.draw_decoded_masks(&mut frame, &detections, &masks, overlay)?;
```

`materialize_masks` runs the same batched-GEMM kernel exercised by
`mask_benchmark` (see [`TESTING.md`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/TESTING.md#benchmarks)),
which is well-amortised across detections; `draw_decoded_masks`
becomes a cheap RGBA blit. The combined CPU + GPU cost on i.MX 8M
Plus is comfortably real-time at typical COCO detection counts. On
Mali / desktop GPUs, switching back to the fused `draw_proto_masks`
is straightforward — the data flow is the same up to the choice of
render call.

On aarch64 the CPU materialize kernels take their dot products from `edgefirst_kernels::prim::neon_mask`, shared with the decoder's materialized masks, one proto-crop row at a time. `i8` coefficients with `i8` protos (per-tensor zero points) get the exact i32 logit `Σ (c − zp_c)(p − zp_p)`: for NHWC protos `sdot` on CPUs with FEAT_DotProd (detected at run time) and `smull` + `sadalp` otherwise, and for NCHW protos at proto resolution `smlal` over the planes (`mask_dot8_nchw_neon`), with no per-frame proto-sum pass, so every mask value is the exact sign of the integer logit; zero points outside i8 or more than 32767 channels take the scalar i32 loop, exact only while the logit and its partial terms fit in i32. `f32` and `f16` protos (and `i8` protos with float coefficients, NCHW ones read plane by plane at proto resolution without a transpose) get an f32 FMA dot product, `f16` widened with `FCVTL`; a mask value can then differ from the x86 build's sequential sum only where the exact logit is within `(3K + 12)·2⁻²⁴·Σ|c·p|` of the threshold. `i16` coefficients with `i8` NHWC protos and a coefficient zero point take the shared exact wide kernel (`mask_dot_wide_nhwc_neon`, i64) at proto resolution, and sum each pixel's protos inside the image's own NEON dot product when scaled, so neither path sums every proto pixel per call; symmetric `i16` coefficients and NCHW protos keep their own NEON and channel-major kernels.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/316 -->
## Retained Buffers

`ImageProcessor` keeps the intermediate buffers its convert and draw paths need between calls, under the contract in [the tensor crate's retained buffers](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/ARCHITECTURE.md#retained-buffers): a buffer grows to the largest width and the largest height a path has requested of it and is reused for any request within both. The exceptions are in the OpenGL table: render targets are reallocated at the requested size when the format changes, and source upload, prototype and segmentation textures are reallocated when their dimensions change. No other buffer is freed inside a convert. `buffer_stats()` lists every buffer the processor holds, the CPU backend's entries first and then the OpenGL backend's; G2D keeps none, and a backend that was not created lists nothing. `release_buffers()` frees them on every backend, releases the others when one fails, and returns the first error; the counts are kept, and the next convert allocates what it needs again. In C they are `ef_image_processor_buffer_stats` and `ef_image_processor_release_buffers`, and in Python `ImageProcessor.buffer_stats()` and `release_buffers()`.

**Warm-up.** To allocate up front, run each convert path the application uses at its largest destination size with the full `W`×`H` frame, the crop (1, 1, `W`−1, `H`−1), a near-full strict sub-region crop such as (8, 8, `W`−16, `H`−16), a full-width band such as (0, 8, `W`, `H`−16) and a full-height column such as (8, 0, `W`−16, `H`), and once with a destination the size of the source; for a 1920×1080 frame the crops are (1, 1, 1919, 1079), (8, 8, 1904, 1064), (0, 8, 1920, 1064) and (8, 0, 1904, 1080). A route through the OpenGL intermediate textures is also run once at each further destination size the application uses. Later converts of that frame size and smaller crops grow none of the buffers below and reserve nothing; the CPU resampler still builds its coefficient tables on each call.

**CPU backend (`"cpu"`).** Every entry is `Heap` memory unless noted.

| Name | Holds |
|---|---|
| `resizer` | `fast_image_resize`'s retained intermediate image and coefficient tables. `bytes` is the retained intermediate. |
| `resize_rows` | The vertically resampled rows of a two-axis bilinear resize on a machine with unequal cores |
| `widen_scratch` | The `u8` image in the destination's format and size for the `u8` to float widen path |
| `resize_destride_scratch` | A tight copy of a padded resize source |
| `resize_dst_destride_scratch` | The tight resize output for a padded destination, copied out at the destination's stride |
| `flip_rotate` | The resize output of a rotated or flipped resize, before the rotation or flip |
| `nv_strip_scratch` | One row strip of packed RGB for the fused NV to planar path |
| `nv_strip_y_pack`, `nv_strip_uv_pack` | Tight copies of the strip's luma and chroma rows for a fused NV to planar crop |
| `mm21_nv12` | The NV12 image an MM21 source is detiled into before it is converted |
| `normalize_row_scratch` | One `f32` row for the normalized `F16` output path |
| `convert_tmp`, `convert_tmp2` | The format-converted and the resized intermediates of the multi-step convert |
| `convert_src_sub` | A crop-sized copy of an NV source in its own format |
| `bgra_src_scratch`, `bgra_rgba` | RGBA copies of a BGRA source |
| `packed_yuv_rgb` | The RGB intermediate of a packed YUV source converted to a planar destination |

The resampler allocates its intermediate image and coefficient tables itself, with the infallible allocator. Before a resize whose intermediate image exceeds the retained one, the CPU backend reserves and frees that much memory and returns `AllocationFailed` when the reservation is refused, before the resampler runs. For bilinear interpolation the intermediate image's size is computed as follows, verified against `fast_image_resize` 6.1.0 and 6.2.0: the source columns from the first output pixel's first non-zero tap to the last output pixel's last, by the destination region's height, by the pixel size, plus one pixel. Nearest-neighbour resizes have none. A unit test compares that size with the resampler's retained bytes over random geometries. The reservation is the larger of the intermediate image and twice the retained one, plus the per-output-pixel tables of each resampled axis. A resize whose intermediate image fits the retained one reserves only coefficient tables larger than every earlier reservation, so crops of any position within the warmed-up sizes, such as tiles or a moving region of interest, reserve nothing.

On a machine with unequal cores a two-axis bilinear resize does not use the resampler's intermediate image. Its intermediate is `resize_rows`, of sampled columns × output height × pixel size bytes, where the sampled columns are the crop width plus the taps at its edges, or the source width for a crop whose narrowed taps differ. It grows in place by a fallible exact reservation; a refused growth returns `AllocationFailed` and leaves the buffer and its contents as they were.

**OpenGL backend (`"opengl"`).** Every entry is `GpuTexture` memory except `readback_scratch` (`Heap`) and `yuyv_stage`, whose memory is that of its image.

| Name | Holds | Growth |
|---|---|---|
| `yuyv_stage` | The RGBA image a YUYV DMA-BUF region is converted into before a bilinear resample: a magnified region on every GPU and, on Vivante, a region reduced into more than a third of its pixels, unless `ConvertMode::Fast` draws that downscale through the driver's YUV sampler | Largest width and height |
| `packed_rgb_intermediate` | The intermediate textures of the routes that render through one: packed RGB destinations (`convert_to_packed_rgb`), NV12 destinations (`convert_to_nv12`), and the two-pass routes to planar (`convert_nv_to_planar_two_pass`), grey (`convert_to_grey_two_pass`) and float (`convert_nv_to_float_two_pass`) destinations | Up to four textures, each allocated at a destination's size; a destination reuses the smallest that holds it with at most twice its texels, and with four held the smallest that holds it, or replaces the least recently used. `release_buffers()` deletes them all |
| `render_texture` | The render target of a destination in host memory or a PBO | Largest width and height per format; reallocated at the requested size when the format changes |
| `float_render_texture` | The render target of a float destination | As `render_texture` |
| `readback_scratch` | The RGBA staging buffer of an indirect readback | Largest size |
| `source_texture`, `nv_luma_texture`, `nv_chroma_texture` | Source uploads | Reallocated when the dimensions change; on Adreno the NV textures are recreated for every upload |
| `mm21_luma_texture`, `mm21_chroma_texture` | Uploads of the tiled planes of an MM21 source that is not imported | Reallocated when the dimensions change |
| `proto_texture`, `proto_dequant_texture`, `proto_ssbo` | Mask prototypes, their dequantized copy, and the compute path's prototype buffer | Reallocated when the dimensions change |
| `segmentation_texture` | Segmentation masks | Reallocated when the dimensions change; recreated when a ModelPack mask follows an instance mask or the reverse |

A GL allocation that fails with `GL_OUT_OF_MEMORY` when a texture or buffer grows is `AllocationFailed { bytes }`; the texture is recreated empty and the processor stays usable. The fallback chain treats it as any other backend error. `release_buffers` on the GL worker first completes the work already issued, then frees every listed texture and buffer and recreates the framebuffers and the textures that render into or sample imported buffers; afterwards no GL object keeps a freed buffer alive.

**Allocation failure.** Every allocation sized by a frame, a crop, a mask count or a caller's array is fallible and returns `Error::AllocationFailed { bytes }`; a tensor allocation failure converts to it with its size. `tile_grid` returns `Result<Vec<TileSpec>>`.

### Calls that can still end the process

Each site below carries an `// ABORT:` comment at the call.

- `src/cpu/resize.rs`, `fast_image_resize::Resizer::resize` in `Resampler::run` and `Resampler::in_bands` (2 calls): the resampler's coefficient tables, reserved ahead only when they exceed every earlier reservation, and its per-chunk allocations end the process when they fail.

## Process-Shutdown Resource Cleanup

The OpenGL headless renderer
([`crates/image/src/gl/`](https://github.com/EdgeFirstAI/hal/tree/main/crates/image/src/gl))
loads EGL and OpenGL ES via dynamically loaded shared libraries
(`libEGL.so.1`, `libGLESv2.so`). When the process exits — particularly from
a Python interpreter running PyO3 extensions — EGL resource cleanup can
crash with heap corruption, segfaults, or panics. This is a well-documented
industry-wide problem with no clean solution.

The crash arises from a fundamental conflict between four systems:

1. **Python finalization order is non-deterministic.** During
   `Py_FinalizeEx()`, Python destroys modules and objects in arbitrary
   order. A PyO3 `#[pyclass]` wrapping `GlContext` may have its Rust `Drop`
   invoked after dependent state is gone.
2. **Linux `atexit` handler ordering is unreliable.** glibc's
   `__cxa_finalize` interacts with `dlclose` in non-deterministic ways
   between handlers registered by different shared libraries
   ([glibc #21032](https://sourceware.org/bugzilla/show_bug.cgi?id=21032)).
3. **Mesa's `_eglAtExit` use-after-free.** Mesa's atexit handler frees
   per-thread EGL state (`_EGLThreadInfo`). If `Drop` calls
   `eglReleaseThread()` after this handler runs, it dereferences freed
   memory ([Ubuntu Bug #1946621](https://bugs.launchpad.net/ubuntu/+source/mesa/+bug/1946621)).
4. **Vendor EGL driver bugs.** Some vendor drivers (Qualcomm Adreno, older
   NVIDIA) misbehave during cleanup. The `catch_unwind` guard absorbs
   driver-side panics.

### Defense-in-depth solution

```text
┌─────────────────────────────────────────────────────────┐
│ Layer 1: Box::leak — EGL library handle                 │
│   Prevents dlclose from unmapping shared library code   │
├─────────────────────────────────────────────────────────┤
│ Layer 2: ManuallyDrop<Rc<Egl>> — EGL instance           │
│   Prevents khronos-egl Drop from calling                │
│   eglReleaseThread() into freed Mesa state              │
├─────────────────────────────────────────────────────────┤
│ Layer 3: catch_unwind — EGL cleanup calls               │
│   Catches panics from eglDestroyContext/eglMakeCurrent  │
│   if function pointers are invalidated                  │
├─────────────────────────────────────────────────────────┤
│ Layer 4: Skip eglTerminate entirely                     │
│   Display lives in a process-global OnceLock and is     │
│   intentionally leaked; eglTerminate is never called    │
└─────────────────────────────────────────────────────────┘
```

`GlContext::drop` calls `eglMakeCurrent(EGL_NO_CONTEXT)` and
`eglDestroyContext` inside `catch_unwind`, then intentionally skips
dropping the `Rc<Egl>` wrapper. The EGL library handle is leaked via
`Box::leak` at load time so it is never `dlclose`'d. The EGL display
itself lives in the `SHARED_DISPLAY` `OnceLock` (`SharedEglDisplay`) and
is never terminated — the EGL spec ref-counts `eglTerminate` against
`eglInitialize`, but calling it from `GlContext::drop` would tear the
display down for every other live `GlContext` in the process, so the
HAL leaks it on purpose.

### Industry precedent

- **Chromium/ANGLE** skips full EGL teardown on GPU process exit, treating
  cleanup as more dangerous than no cleanup during shutdown.
- **wgpu** wraps `glow::Context` in `ManuallyDrop` and loads EGL with
  `RTLD_NODELETE` to prevent library unloading. The `khronos-egl` crate
  itself adopted `RTLD_NOW | RTLD_NODELETE` after
  [khronos-egl #14](https://github.com/timothee-haudebourg/khronos-egl/issues/14),
  citing the same glibc root cause.
- **Smithay** supports skipping `eglTerminate` via a feature flag for the
  same class of driver bugs.

### Limitations

`catch_unwind` catches Rust panics but cannot catch fatal signals
(`SIGABRT`, `SIGSEGV`, `SIGBUS`) from heap corruption inside the C driver.
The defense layers prevent the most common failure modes, but a
sufficiently broken driver can still crash the process. The Vivante EGL
driver calls `abort()` at process exit (in coverage builds,
`crates/tensor/src/covguard.rs` flushes the profile on that abort), and several image processors living
at once on Vivante can abort with `double free or corruption`.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/325 -->
### G2D resource cleanup

On NXP i.MX, `libg2d.so.2` and `libEGL.so.1` share kernel state through the
Vivante `galcore` device (`/dev/galcore`). When both libraries are loaded,
calling `dlclose` on either one can trigger heap corruption (`corrupted
double-linked list`) during process exit — the atexit handlers from the
shared `galcore` driver become inconsistent.

The first `G2DProcessor::new` in a process loads `libg2d.so.2` once more with `RTLD_NODELETE` and leaks that handle, so the `dlclose` each `G2DProcessor` drop makes never unmaps the library or the driver libraries it pulls in. Their code stays mapped for the life of the process. That covers the OpenCL helper threads libg2d starts in `g2d_open`, which keep running after `g2d_close`, and the per-thread destructors that run when a thread exits. Contexts are still closed with `g2d_close`; only the library handle is leaked.

`G2DProcessor` is dropped normally everywhere, benchmarks included; the
EGL `Box::leak` (Layer 1) keeps shared `galcore` state intact.

### Resource cleanup policy

- **EGL displays** — never terminated. The process-global
  `SharedEglDisplay` is created once via `OnceLock` and leaked on
  process exit. `eglTerminate` is the *EGL way* to release a display
  but in practice causes driver crashes (see the defense-in-depth
  section above), so the HAL never calls it.
- **EGL contexts** — `eglDestroyContext` in `GlContext::drop`, inside
  `catch_unwind`. No EGL surfaces are created — the HAL uses
  surfaceless contexts (`EGL_KHR_surfaceless_context` +
  `EGL_KHR_no_config_context`) and renders exclusively through FBOs
  backed by EGLImages.
- **DMA buffers** — fd `close()` in `Drop`.
- **G2D contexts** — `g2d_close` in `G2DProcessor::drop`. `g2d_open` and `g2d_close` run under one process-wide lock, so processors on different threads never open or close a context at the same time.

Intentional leaks: the EGL library handle (`Box::leak`), the `Rc<Egl>`
wrapper (`ManuallyDrop`), and the shared EGL display
(`SHARED_DISPLAY: OnceLock`). All three are process-lifetime objects;
the OS reclaims them at exit. GPU contexts, DMA buffers, and G2D
contexts are released eagerly by their `Drop` impls.

## GL Concurrency Model (serialization policy)

Multiple `ImageProcessor` instances coexist in one process, each owning a
dedicated GL worker thread and its own EGL context (held current for the
thread's life) on the process-global shared display. Whether those
workers execute GPU work **in parallel** is a per-driver policy decided
when the worker starts:

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/299 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/308 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/315 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/320 -->
| Driver | Policy | Effect |
|---|---|---|
| Vivante `galcore` (i.MX 8M Plus) | `Full` | Every message acquires the global `GL_MUTEX` — all instances serialize. |
| Adreno on Linux (proprietary KGSL driver, e.g. IQ-9075 / Adreno 663) | `Full` | Its `eglCreateImage` maps 16 KiB of every imported buffer into the process through `msm_gbm.so`. When the driver releases the image (in `eglDestroyImage`, or when a texture is re-targeted away from it), `libeglSubDriverWayland.so` unmaps that range and `msm_gbm.so` then unmaps it **again**, destroying any mapping another thread created there in between: a thread stack, `/etc/ld.so.cache`, a kgsl buffer or a tensor mapping. When the first GL processor's `GL_VENDOR` is Qualcomm and its `GL_RENDERER` is Adreno, on aarch64 Linux with both the proprietary `msm_gbm.so` and a `libeglSubDriver*.so` loaded, `gl/adreno_unmap.rs` points the `mmap`/`mmap64`/`munmap` GOT slots of `msm_gbm.so` and the `munmap` slot of each `libeglSubDriver*.so` at hooks that record `msm_gbm.so`'s mappings and drop its second `munmap` of a range the subdriver already unmapped on the same thread. Any other driver, Mesa freedreno included, and a process with only one of the two libraries loaded, is patched nowhere. `egl_image_releases_leave_other_threads_mappings_mapped` checks it. `Full` and `edgefirst_tensor::pin::with_cpu_mappings_excluded`, run around every `eglDestroyImage` against a shared lock held across every tensor `mmap` (in a `dynamic` build through `ef_tensor_with_cpu_mappings_excluded`), still apply. |
| Virtualized GPUs (`Paravirtual`/`virtio` in `GL_RENDERER`) | `Full` | Concurrent GL across contexts mis-renders on paravirtual Metal (observed on GitHub macOS runners: ~60–86% of output bytes diverge under parallel converts). Messages serialize on a process-global mutex (macOS has no lifecycle lock — ANGLE serializes display entry points internally). |
| ANGLE (`angle` in `GL_RENDERER`, which includes every macOS GL context) | `Full` | Messages serialize on a process-global mutex; per-draw state is lost under concurrent contexts. |
| Mali/Panfrost, V3D, Tegra, llvmpipe | `LifecycleOnly` | Messages run unlocked; instances execute GL concurrently on the same GPU. |
| Android (Adreno/Mali system drivers) | `LifecycleOnly` | Messages run unlocked. Android's system EGL is specification-conformant thread-safe, so there is also no Linux-style lifecycle lock around context bring-up (same reasoning as ANGLE's internal serialization); this claim is device-validated by the Device Farm harness. |

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/346 -->
Override with `EDGEFIRST_GL_SERIALIZE=full|lifecycle` — `full` is the
escape hatch for unknown-bad drivers (or tiny-convert-heavy
multi-processor workloads on Tegra, below); `lifecycle` forces
parallelism for experiments.

Under `Full`, a worker completes any deferred draw it still has pending before it answers a message and releases the lock, so no other context runs while a batch is half drawn and no caller sees a reply while its draw is still queued. The same holds for a convert that fails after its draw and for a message that panics: the worker completes every command they issued before it answers and releases the lock. A `convert_deferred` on a `Full` worker is therefore finished when it returns, and `flush` has nothing left to sync. `tile_into` sends all its tiles and the sync as one message, so it keeps one import and one sync per batch under every policy.

`tile_into_with_fence` sends all its tiles and the fence export as one message. The fence takes the place of the sync: the worker submits the batch's device signals, flushes every GL command the batch issued and exports one native fence covering them, so nothing is pending when the lock is released and another processor's GL never runs between the batch's draws and their submission. Where the platform exports no fence, or the export fails, or a tile was declined, the worker runs the blocking sync instead and the call returns no fence. On Linux the fence is the `EGL_ANDROID_native_fence_sync` sync-file fd, exported where the display's extension string has it with `EGL_KHR_fence_sync` (Vivante, Adreno and the other `Full` drivers included), so the same rule applies there: the batch is submitted before the lock is released.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/299 -->
### Why Vivante serializes

EGL/GLES specify that independent contexts on separate threads must not
interfere; Vivante `galcore` violates this — concurrent `eglInitialize`,
`eglCreateContext`, DMA-BUF import ioctls, and runtime GL from multiple
threads corrupt driver-internal state (SIGSEGV at offset `0x18` in
`galcore` ioctl, futex deadlocks).

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/314 -->
### What stays globally serialized everywhere

1. **Initialization** — `GLProcessorST::new()` (display probe/creation,
   context setup, the Y2Y NV program build, DMA-BUF roundtrip verification).
   Also makes the once-per-process GL function-pointer load race-free.
2. **Teardown** — `GLProcessorST::drop()` → `GlContext::drop()`
   (`eglDestroyContext` serialization; the initialized shared display is
   never terminated).
3. **EGLImage create/destroy** — a dedicated short `EGL_IMAGE_MUTEX`
   (display-level EGL ops; a separate mutex because `Full`-policy
   workers already hold `GL_MUTEX` at creation time). Zero steady-state
   cost: imports are cache-miss-only after warmup.

All mutexes recover from poisoning via `unwrap_or_else(into_inner)` so a
panicked instance does not poison the others.

### Measured scaling (parallel_processors_benchmark, 2026-06)

`S(n)` = aggregate throughput with `n` processors ÷ single-processor
baseline, NV12 720p → RGB 640×640 letterbox (DMA):

| Board | S(2) | S(4) | Notes |
|---|---|---|---|
| imx95 (Mali G310) | 2.00 | 2.05 | near-ideal until GPU saturates |
| rpi5 (V3D) | 1.16 | 1.16 | V3D saturates ≈750 conv/s |
| orin (Tegra) | 1.08 | 1.17 | |
| imx8mp (Vivante, `Full`) | 1.03 | 1.04 | flat by design |
| macOS (Apple M2 Max, ANGLE/Metal) | 1.98 | 3.05 | per-processor ANGLE contexts; zero-copy NV12→RGBA cell S(4)=3.16, F16 model-input cell S(2)=1.52 / S(4)=3.13 |

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/346 -->
Dispatch-dominated 64×64 converts additionally show rpi5 S(4)=2.24 and
imx95 S(4)=1.52 — but **Tegra collapses on that degenerate cell**
(S(2)=0.26): per-convert syncs force GPU context switches between active
contexts and the ~0.45 ms switch cost dwarfs sub-100 µs converts
(corroborated: `EDGEFIRST_GL_SERIALIZE=full` restores the cell to 0.83).
Realistic converts scale positively on the same board; use the `full`
override if a deployment really does hammer tiny converts from many
processors on Tegra.

Correctness under parallelism is pinned by
`test_parallel_processors_unique_outputs` (4 processors × distinct
inputs × barrier × per-processor oracles, run on every lane) and the
ignored on-demand `stress_parallel_processors_oracle` board tool.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/341 -->
## GL CPU Wake Latency (Adreno on Linux)

On Adreno with the Linux KGSL driver, a GL operation's completion reaches the caller through several thread wake-ups: the caller hands the message to the GL worker, the GPU completion interrupt wakes the `kgsl_dispatcher` kernel thread, which wakes `kgsl-events`, which wakes the worker blocked in `glFinish`, which replies to the caller. While the GPU runs, the cpuidle governor puts those cores into idle states whose exit latency is 1.45–1.76 ms on the IQ-9075, and each wake-up then costs 300–500 µs.

`GLProcessorThreaded` holds a process-wide CPU latency request on `/dev/cpu_dma_latency` (`gl/cpu_latency.rs`) from the moment it sends a GPU-bound message (`convert`, `convert_deferred`, `flush`, `convert_with_fence`, `tile_into`, `tile_into_with_fence`, `draw_decoded_masks`, `draw_proto_masks`) until the reply arrives. The request is reference-counted across processors: the first holder writes 0 µs, the last one releases it. Between operations the cores reach their deep idle states as usual.

| | Policy |
|---|---|
| Default | On for Adreno (`PlatformCaps::cpu_latency_qos`), off for every other renderer |
| Override | `EDGEFIRST_GL_CPU_LATENCY=on` or `off`, read when the processor is created |
| Without write access to the device | One info log naming the device; operations run without the request, and on Adreno the worker's terminal waits (`float::finish_polling`) and the caller's wait for the reply (`threaded::recv_reply`) poll for up to `cpu_latency::SPIN_BUDGET` before they sleep (`PlatformCaps::spin_wait`) |
| Polling override | `EDGEFIRST_GL_SPIN_WAIT=on` or `off`, read when the processor is created |

Measurements and the udev setup for running without root are in the [README](https://github.com/EdgeFirstAI/hal/blob/main/README.md#qualcomm-adreno-on-linux).

## Tracing Spans

`ImageProcessor::convert()`, `materialize_masks()`, and `draw_decoded_masks()`
emit a [`tracing::trace_span!`] tree describing the backend-dispatch decision
and every internal pass. Spans are captured by
[`edgefirst_tensor::trace::start_tracing`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/src/trace.rs)
into Chrome JSON for Perfetto and cost a single relaxed atomic load per call
site when no subscriber is active.

### Naming convention

Span names follow `<crate>.<function>[.<operation>[.<sub-operation>]]`:

- **`<crate>.<function>`** — top-level span: the public function the user
  invoked (`image.convert`, `image.materialize_masks`, `image.draw_decoded_masks`).
- **`<crate>.<function>.<operation>`** — meaningful internal work; backend
  dispatch within `convert()` lives at this level
  (`image.convert.gl`, `image.convert.g2d`; the CPU backend emits no
  span at this level — see the note under the tree).
- **`<crate>.<function>.<operation>.<sub-operation>`** — further
  decomposition where it aids optimisation (`image.convert.gl.pack_rgb.pass1_rgba`,
  `image.convert.cpu.format_convert`).

A span is worth adding when the work inside it is meaningful for
optimisation and has enough complexity to justify the overhead — roughly
500 µs on Cortex-A53 as a guideline.

### Span tree

```text
image.gl_init                                           [once per shared display — macOS/ANGLE and Android bring-up]
fields: platform, backend

image.convert                                           [user-facing fn, orchestrator]
│ fields: src_fmt, dst_fmt, src_memory, dst_memory, rotation, flip
│
├── image.convert.gl                                    [OpenGL backend, picked first]
│   │ fields: src_fmt, dst_fmt, is_int8, src_memory, dst_memory, src_feed (import | pbo | upload),
│   │         dst_feed (zero_copy | mapped_texture | pbo)
│   │         src_feed and dst_feed are recorded on this span for both the u8 and float routes
│   ├── image.convert.gl.engine                         ← plan + destination lowering for the convert ({plan, lowering, src_pbo})
│   ├── image.convert.gl.egl_import                     ← one actual eglCreateImageKHR (cache miss only; zero in steady state)
│   ├── image.convert.gl.pack_rgb.pass1_rgba            ← NV* → intermediate RGBA (resize + crop + flip)
│   ├── image.convert.gl.pack_rgb.pass2_pack            ← intermediate RGBA → packed RGB (3:4 width ratio)
│   ├── image.convert.gl.nv_to_planar.pass1_rgba        ← 2-pass: NV12/NV16/NV24 → intermediate RGBA
│   ├── image.convert.gl.nv_to_planar.pass2_deinterleave ← 2-pass: RGBA → PlanarRgb planes
│   ├── image.convert.gl.grey.pass1_rgba                ← 2-pass: Rgb/Rgba → intermediate RGBA
│   ├── image.convert.gl.grey.pass2_luma                ← 2-pass: RGBA → Grey (BT.601 luma)
│   ├── image.convert.gl.nv12.pass1_rgba                ← 3-pass: any source → intermediate RGBA
│   ├── image.convert.gl.nv12.pass2_luma                ← 3-pass: RGBA → NV12 luma
│   ├── image.convert.gl.nv12.pass3_chroma              ← 3-pass: RGBA → NV12 interleaved chroma
│   └── image.convert.gl.nv_to_planar_float             ← fused two-pass: NV12/NV16/NV24 → PlanarRgb F16 (macOS IOSurface + Linux DMA-BUF f16)
│
├── image.convert.g2d                                   [NXP i.MX G2D backend, picked second]
│   fields: src_fmt, dst_fmt
│
└── (image.convert.cpu)                                 [universal fallback — grouping only, no span of this name is emitted]
    ├── image.convert.cpu.format_convert                ← per-pixel format conversion
    │   │ fields: from, to, pass = "pre_resize" | "direct" | "post_resize"
    │   └── image.convert.cpu.extract_region             ← NV12/NV16/NV24 sub-rect copy feeding a "pre_resize" convert
    │       fields: region_w, region_h
    └── image.convert.cpu.resize_flip_rotate            ← fast_image_resize + rayon

image.flush                                             [user-facing fn — batch sync]
└── image.flush.gl                                      ← single finish_via_fence for a deferred batch
    fields: pending

image.draw_decoded_masks                                [user-facing fn]
fields: n_detections, n_segmentations

image.draw.gl.proto                                     [fused GL proto-segmentation render]
fields: dtype, upload, program, num_protos, detections

image.materialize_masks                                 [user-facing fn]
│ fields: n_detections, mode = "proto" | "scaled", width?, height?
├── image.materialize_masks.kernel_i8                   ← i8 coeff × i8 proto, proto-resolution
├── image.materialize_masks.kernel_i16xi8               ← i16 coeff × i8 proto, proto-resolution
├── image.materialize_masks.kernel_i8_scaled            ← i8 coeff × i8 proto, scaled to dst W×H
└── image.materialize_masks.kernel_i16xi8_scaled        ← i16 coeff × i8 proto, scaled to dst W×H
    fields: n, proto_h, proto_w, num_protos, layout, (width, height for *_scaled)

image.plan_tiles                                        [user-facing fn — SAHI tile grid + placement geometry, no GPU]
fields: tiles, overlap

image.tile_into                                         [user-facing fn — renders every tile into a shared tall-parent batch]
│ fields: tiles
├── image.plan_tiles                                    ← grid + placement geometry for this frame
└── (per tile) render_tile → convert_deferred            ← enters the image.convert.* tree above (dst_tile = row-band index)

image.tile_into_with_fence                              [user-facing fn — as image.tile_into, with one native fence for the batch]
│ fields: tiles
├── image.plan_tiles
└── (per tile) render_tile → convert_deferred

image.tile_one                                          [user-facing fn — renders exactly one tile into a caller-owned slot]
│ fields: index, count
└── render_tile → convert_deferred                       ← enters the image.convert.* tree above
```

> The CPU backend has no top-level `image.convert.cpu` span of its own; the
> CPU dispatch enters via `image.convert.cpu.format_convert` and/or
> `image.convert.cpu.resize_flip_rotate` directly. Parent in the trace is
> `image.convert`.
>
> `image.tile_into` and `image.tile_one` do not themselves open `image.convert`:
> each per-tile render goes through `convert_deferred`, which on the GL path
> enters `image.convert.gl` directly (the outer `image.convert` span is
> skipped on the deferred fast path) and on the CPU/G2D fallback goes through
> `image.convert` as usual.

### What each span measures (mapped to the `convert()` inner workings)

| Span                                                   | What is happening inside | Key observations |
|--------------------------------------------------------|--------------------------|------------------|
| `image.gl_init`                                        | One-time shared-display bring-up: ANGLE dylib discovery + Metal display on macOS/iOS, system EGL default display on Android. An `info_span`, not a trace span. | Fires once per process, not per processor. A second occurrence means the `OnceLock` was re-entered — worth investigating. Linux brings its display up through `context.rs` and emits no span here. |
| `image.convert`                                        | Orchestration: probe backends, pick OpenGL → G2D → CPU, dispatch. | The `src_memory` and `dst_memory` fields reveal whether you're on a zero-copy DMA-buf path, the PBO path, or the heap fallback. Cache-miss EGLImage imports show up as outliers here when callers reuse fds without reusing tensors. |
| `image.convert.gl`                                     | The chosen GL backend's full shader pipeline: bind/import source, set up FBO/renderbuffer, run conversion shader, `glFinish`. | First call at a new (src_fmt, dst_fmt, dims) tuple includes shader compile/link cost. Steady-state cost is dominated by the GPU draw and the `glFinish` at the end. Both feed fields land on `image.convert.gl` itself for **u8 and float converts**, and both are recorded on every one — including the single-pass planar route, whose source import is unconditional: `src_feed` (`import` / `pbo` / `upload`) says how the source was fed, `dst_feed` (`zero_copy` / `mapped_texture` / `pbo`) how the output reached the destination. The float route enters this span before dispatch (`convert_float_to_*`, `convert_nv_to_float_two_pass`) with `is_int8 = false`. `dst_feed` is recorded where the route is committed, not where the destination is bound, so a bind the engine then re-plans away from does not put a stale value on the span. On the float route that commit is the zero-copy FBO draw (`zero_copy`) or the PBO pack readback (`pbo`). `dst_feed` is deliberately not an import-refusal marker — it is recorded in `bind_dst`, the one place a `DstTarget` is decided, plus the packed-RGB plan's pre-flight, which is the only destination import that does not go through it. A field that appeared only on the refused route would read as "zero-copy" whenever it was absent, which is how an ordinary texture-lowered convert, or a DMA destination that `dst_import_places` pre-lowered without attempting an import, could pass for a zero-copy one in a trace. `ConvertStats::dst_import_fallbacks` is the refusal count. Anything but `import` on a DMA source means the frame paid a copy. The recording sites take the span's handle rather than `Span::current()`, which inside the engine names `image.convert.gl.engine` (and on the two-pass plans a pass span); `tracing` drops a record against a field the span does not declare, so a record through `Span::current()` there is silently lost. Use `ConvertStats` (`src_imports` / `src_pbo_uploads` / `src_uploads` / `zero_copy_declines` / `dst_import_fallbacks`) for counts on any route. |
| `image.convert.gl.engine`                              | The convert engine's decision record: which `ConvertPlan` (`SinglePass` / `TwoPassPackedRgb` / `TwoPassNvPlanar` / `TwoPassGrey` / `ThreePassNv12`) and which destination lowering (`ZeroCopy` / `TextureMem` / `TexturePbo`) this convert took, plus whether the source is PBO-backed. | The plan/lowering pair maps 1:1 onto the GL work performed — filter traces by these fields to isolate one lowering's latency. Both decisions are pure host-tested tables in `render.rs` (`plan_convert`, `lower_dst`). |
| `image.convert.gl.egl_import`                          | One actual `eglCreateImageKHR` — every EGLImage creation (DMA-BUF, NV R8, RGB renderbuffer, NV12 destination paths) funnels through this single choke point. | The cache-behaviour observable: a steady-state frame loop over a fixed buffer pool must emit zero of these after warmup. Any per-frame occurrence means the EGLImage cache stopped hitting (key drift, geometry churn, or pool misuse). The `GLProcessorThreaded::egl_cache_stats()` counters (`src`/`dst`/`nv_r8` hits/misses; `dst` includes NV12 destination imports) are the assertable form, pinned by the `dma_pool_steady_state_zero_imports` test. |
| `image.convert.gl.pack_rgb.pass1_rgba`                 | NV12 → intermediate RGBA texture (full geometry: resize, crop, rotation, flip, letterbox). | Reused for the "packed RGB" output path (DMA destination with 3-byte-per-pixel width × 3 / 4 render geometry). |
| `image.convert.gl.pack_rgb.pass2_pack`                 | Intermediate RGBA → RGB DMA destination via the packed shader. | Only the second pass touches the DMA buffer; the first pass renders into the cached intermediate texture. |
| `image.convert.gl.nv_to_planar.pass1_rgba`             | NV12/NV16/NV24 → intermediate RGBA — pass 1 of the `TwoPassNvPlanar` plan. | Selected by `render::plan_convert` for every NV\* → planar convert on every GPU, and for any source → planar on a texture lowering. |
| `image.convert.gl.nv_to_planar.pass2_deinterleave`     | RGBA → PlanarRgb / PlanarRgba via `sampler2D` deinterleave shader. | Includes the optional `XOR 0x80` int8-bias step when the destination is `DType::I8`. |
| `image.convert.gl.grey.pass1_rgba`                     | Rgb/Rgba → intermediate RGBA — pass 1 of the `TwoPassGrey` plan (full geometry, through whatever route the source takes). | Selected by `render::plan_convert` for every RGB-family source into a `Grey` destination; see *Grey destinations*. |
| `image.convert.gl.grey.pass2_luma`                     | Intermediate RGBA → Grey destination, BT.601 luma 1:1. | Applies the int8 mapping with channel 0's parameters. |
| `image.convert.gl.nv12.pass1_rgba`                     | Any source → intermediate RGBA — pass 1 of the `ThreePassNv12` plan (full geometry). | See *NV12 destinations*. |
| `image.convert.gl.nv12.pass2_luma`                     | Intermediate RGBA → NV12 luma rows (fill colour first when letterboxed). | |
| `image.convert.gl.nv12.pass3_chroma`                   | Intermediate RGBA → NV12 chroma rows, 2x2 mean. | |
| `image.convert.gl.nv_to_planar_float`                  | Fused NV12/NV16/NV24 → PlanarRgb F16 with a GPU-resident intermediate: pass 1 renders NV→RGBA with the caller's full geometry into the shared intermediate texture (`packed_rgb_intermediate_tex`), pass 2 packs it 1:1 through the RGBA16F float shader into the zero-copy destination. The pixels never visit the host between the zero-copy source and the zero-copy destination. Portable (macOS IOSurface + Linux DMA-BUF f16 targets). | Emitted by `convert_nv_to_planar_float_two_pass`. |
| `image.convert.g2d`                                    | NXP 2D hardware engine doing format conversion + resize + rotation + flip + letterbox in one DMA-DMA blit. | Available on Linux hosts where `libg2d.so.2` loads (i.MX 8M Plus, 8M Mini, i.MX 95). Synchronous on the G2D driver; the span includes the driver's blocking wait. |
| `image.convert.cpu.format_convert`                     | Per-pixel format conversion (e.g. NV12 → RGB, RGBA → BGRA). The `pass` field tells you whether this ran before, after, or instead of resize. | `pre_resize` indicates the source needed conversion to RGB/RGBA/GREY before `fast_image_resize` could run; `direct` indicates no resize was needed; `post_resize` indicates the destination format differed from the intermediate. |
| `image.convert.cpu.extract_region`                     | `extract_nv_region`: copies the halo-grown crop rectangle out of an NV12/NV16/NV24 source into a small same-format tensor, so the unmodified format converters can decode just the crop instead of the whole frame. | Nested inside a `pass = "pre_resize"` `format_convert` span. Isolates the per-tile extraction cost (the SAHI tiling hot path) from the decode cost that follows it in the same `format_convert` span; see `pre_resize_region`. |
| `image.convert.cpu.resize_flip_rotate`                 | `fast_image_resize::Resizer` + rayon parallel slice, with composed flip/rotate/letterbox geometry. | The bulk of CPU `convert()` cost. The CPU backend is selected only when neither GL nor G2D accepts the (src, dst) format pair. |
| `image.plan_tiles`                                     | `tile_grid` (EvenDist SAHI grid) + per-tile `TilePlacement` construction for a `src_w`×`src_h` frame. Pure host computation, no GPU/CPU pixel work. | The `tiles` field is the realized tile count for this frame/config pair (can exceed the naive `ceil(frame/tile)` estimate under heavy overlap); `overlap` is the requested minimum. Called once per frame by `tile_into`, or directly by a pipelined caller sizing its own tile stream. |
| `image.tile_into`                                      | Renders every tile of one frame into a shared tall packed-parent batch, one deferred `render_tile` per tile, then a single `flush`. | `tiles` mirrors `plan_tiles`' count for the same call. Per-tile cost is attributed via the nested `image.convert.*` (or `image.convert.gl.*`) spans that `render_tile` opens, in tile-index order. |
| `image.tile_into_with_fence`                           | As `image.tile_into`, with one native fence for the batch in place of the final sync. | `tiles` as for `image.tile_into`. |
| `image.tile_one`                                       | Renders exactly one tile of a frame into a caller-owned slot (e.g. a ring buffer entry), deferred — the caller controls the flush cadence. | `index`/`count` identify which tile of the frame this is, letting a pipelined runtime attribute cost per tile without a `tile_into` batch. Holds no frame-wide state — all geometry rides in the `TilePlacement` argument. |
| `image.draw_decoded_masks`                             | Per-detection alpha-blend of `Segmentation` mask onto the destination image (CPU or GL depending on backend). | When backend == GL, this dispatches to the shader-based mask blit. |
| `image.draw.gl.proto`                                  | The fused GL proto-segmentation render: proto texture upload + per-detection quad draws. The `upload` / `program` fields record the `ProtoPlan` chosen by the pure `proto_dispatch::plan_proto` table (e.g. `I8CpuRepack`/`Int8Bilinear`, `F32R32f`/`F32`, `F16Rgba16f`/`F16`), alongside `dtype`, `num_protos`, and `detections`. | Filter by `upload` to isolate one upload strategy's latency. Steady-state at fixed proto dims re-uploads via `TexSubImage3D` into the immutable `TexStorage3D` allocation (the `ensure_proto_texture` gate); re-allocation happens only on dims/format churn. |
| `image.materialize_masks`                              | Wrapper around the four `kernel_*` spans, paired with letterbox inversion and bbox-clipped row iteration. `mode = "proto"` returns proto-resolution masks; `mode = "scaled"` resamples to `(width, height)`. | Use the proto-resolution mode when you only need IoU computation against ground truth at the proto grid (the default Ultralytics evaluation mode). |
| `image.materialize_masks.kernel_i8`                    | Fused i8 dequant + i8 × i8 → i32 matmul + sigmoid at proto resolution. NEON FP16 on aarch64. | The fastest path; avoids producing an intermediate f32 protos buffer. |
| `image.materialize_masks.kernel_i16xi8`                | i16 coeff dequant + i16 × i8 → i32 matmul. Used when mask coefficients are stored at i16. | Preserves the i16 dynamic range that an i8 coeff dequant would lose. |
| `image.materialize_masks.kernel_i8_scaled`             | Same fused i8 path, but per-output-pixel bilinear sample of the proto field (no intermediate proto-resolution mask). | Algebraically equivalent to `process_mask_native` from Ultralytics (`retina_masks=True`); empirical mask IoU 0.993 vs. Ultralytics on COCO val2017. |
| `image.materialize_masks.kernel_i16xi8_scaled`         | i16 variant of the above scaled kernel. | Same shape and algorithm; different coefficient dtype. |

[`tracing::trace_span!`]: https://docs.rs/tracing/latest/tracing/macro.trace_span.html

## Colorimetry

### The three-axis problem

A YCbCr (YUV) buffer cannot be converted to RGB correctly without knowing three
independent properties, and a mismatch on any of them corrupts the result:

1. **Matrix** — the luma/chroma coefficients: **BT.601** (SD/JPEG), **BT.709**
   (HD), or **BT.2020** (UHD/HDR). A wrong matrix rotates the chroma plane,
   tinting saturated colours (greens↔magentas) while greys stay correct.
2. **Range / quantization** — **full** (a.k.a. JFIF / "PC" / extended, luma
   0–255) vs **limited** (a.k.a. studio / "video", luma 16–235). A wrong range
   crushes blacks and clips/washes highlights and shifts overall contrast.
3. **Transfer function / primaries** — gamma and gamut. These matter for display
   and tone-mapping but are *not* used by the YCbCr→RGB matrix itself, so the HAL
   can ignore them for conversion (they would matter for an HDR pipeline).

So the HAL's conversion correctness reduces to picking the right **(matrix,
range)** pair for each source buffer.

### What each producer emits

Per source, on the four target boards (from kernel driver source, NXP/NVIDIA/RPi docs, libcamera and the V4L2 colorspace spec — sources below):

| Source | Matrix | Range | Signalling / notes |
|--------|--------|-------|--------------------|
| **JPEG** (all platforms) | **BT.601** | **Full (JFIF)** | Standard-defined; i.MX `mxc-jpeg` hard-codes `ycbcr_enc=601, quantization=FULL`. The codec can always tag its output 601-full with high confidence. |
| **Video decode** (H.264/H.265/AV1) | per-stream | per-stream | **VUI-signalled** (`matrix_coefficients`, `video_full_range_flag`), *not* a silicon constant. HD/4K usually 709-limited, SD 601-limited. **Recurring bug:** decoders/buffers often default/allocate as 601 even when the stream is 709 (Jetson allocates bt601 by default; GStreamer "wants bt709" negotiation). Must read the signalled value, never infer from pixel format. |
| **i.MX camera/ISI** (imx95, imx8mp) | BT.601 | full *or* limited | ISI driver default is 601 **limited**, but real YUV sensors advertise **full** and propagate up as `colorspace:jpeg` (601 full). ISP (NEO on imx95, ISP8000 on imx8mp) output is tuning-dependent. No resolution dependence in the ISI itself. |
| **Pi 5 camera** (RP1 + PiSP, libcamera) | 601 or 709 | full or limited | Chosen by request type + resolution: RGB/stills/preview → `Sycc` (**601 full**); YUV <720 lines → `Smpte170m` (601 limited); YUV ≥720 → `Rec709` (**709 limited**). |
| **Orin Nano** (NVDEC / NVJPG) | baked into format enum | baked into enum | NVIDIA encodes (matrix,range) into `NvBufSurfaceColorFormat`: suffix `_709`=BT.709, `_2020`=BT.2020, `_ER`=full range, none=601-limited. NVJPG (HW JPEG) → 601 full (`_ER`). NVDEC decode-only (no NVENC). |

Cross-cutting truths:
- **JPEG is unambiguous (601 full).**
- **Video is VUI-driven** — colorimetry must be read from the bitstream and
  carried, not inferred.
- **Camera is BT.601 matrix** (709 only on the Pi5 HD-YUV path); **range varies**
  and is signalled by the producer (V4L2 `quantization` / libcamera `ColorSpace`).
- **Producers signal it** — V4L2 (`ycbcr_enc` + `quantization`), libcamera
  (`ColorSpace`), bitstream VUI, and NvBufSurface all expose matrix+range. NVIDIA
  bakes it into the format enum; V4L2/libcamera keep it in separate fields (the
  model the HAL mirrors).

### Implementation

#### `Colorimetry` type on the tensor

`edgefirst_tensor::Colorimetry` is a four-axis struct — `{ space, transfer,
encoding, range }` — where every axis is `Option<_>` (`None` = unknown/unset).
The enums (`ColorSpace`, `ColorTransfer`, `ColorEncoding`, `ColorRange`) are
videostream-aligned and `#[non_exhaustive]`. Tensors and `TensorDyn` carry an
`Option<Colorimetry>`. `None` means undefined; the tensor layer never fills it. `ImageProcessor::convert` tags an untagged YUV destination (see below).

Helper constructors:
- `Colorimetry::jfif()` — sRGB primaries + sRGB transfer + BT.601 encoding +
  full range (standard JPEG/JFIF).
- `Colorimetry::from_v4l2(colorspace, xfer, ycbcr_enc, quantization, is_rgb_or_hsv)`
  — converts the four V4L2 kernel constants to the HAL's decoupled enum values.
  A V4L2 `DEFAULT` (0) `ycbcr_enc`/`quantization` is resolved, matching the
  kernel's `V4L2_MAP_*_DEFAULT` rules, rather than being left undefined:
  `quantization` is full range for an RGB/HSV format, whatever the
  colorspace, and for `V4L2_COLORSPACE_JPEG`; limited for a YUV format in any
  other recognised colorspace; and unset (`None`) for a YUV format in a
  `DEFAULT` or unrecognised colorspace, so the at-use height heuristic
  decides. `ycbcr_enc` follows the colorspace (e.g. `V4L2_COLORSPACE_JPEG` →
  BT.601) and is likewise unset for a `DEFAULT` or unrecognised one.
  `PixelFormat::is_rgb_or_hsv()` gives the flag for a HAL format.

#### Producers

| Producer | Colorimetry set |
|----------|-----------------|
| Codec JPEG decode (CPU + V4L2 HW) | `Colorimetry::jfif()` — BT.601 full-range, always |
| PNG decode (`Rgb`/`Rgba`) | sRGB primaries + sRGB transfer + full range |
| PNG decode (`Grey`) | full range only |
| `ImageProcessor::import_image(..., colorimetry)` | caller-supplied; client adaptors fill it from the producer's signalling (V4L2 `ycbcr_enc`/`quantization`, libcamera `ColorSpace`, bitstream VUI, NvBufSurface format suffix) |

The HAL has no native Mac/Windows capture; all camera/stream sources go through `import_image` on client adaptors.

#### `convert()` and the `effective_colorimetry` resolver

`convert()` never mutates the source tensor. It calls a pure
`effective_colorimetry()` function at use-time that fills only the axes that are
`None` on the tensor, using a height heuristic:

- **Height ≥ 720 → BT.709, limited range** (HD convention)
- **Height < 720 → BT.601, limited range** (SD convention)

Per-axis: a tensor's explicitly set axes win; only the missing axes get the
heuristic value.

Every YUV destination (`Nv12`, `Nv16`, `Yuyv`, `Vyuy`) is encoded with its own
resolved colorimetry; the source's colorimetry is never inherited. After a
successful convert, an untagged YUV destination is tagged with the colorimetry
it was encoded with (`tag_yuv_destination`), in Python too; a failed convert
leaves the tag unchanged. A same-size YUV→YUV conversion copies bytes only when
source and destination resolve to the same matrix and range (`same_yuv_coding`),
and otherwise re-encodes through RGBA. A `Vyuy` destination that would need
re-encoding returns `NotSupported`.

#### Backend colorimetry support

| Backend | Matrix | Range | Notes |
|---------|--------|-------|-------|
| CPU (`cpu/convert.rs`) | BT.601 / BT.709 / BT.2020 | Full / Limited | Fully correct — YUV→RGB and the NV12/NV16 encoders pass the resolved matrix + range to the `yuv` crate; the YUYV encoder uses `YuyvEncodeCoeffs`, which is built from `rgb_to_yuv_coeffs` |
| GL NV12/NV16/NV24 (Path B, Linux R8 + macOS) | BT.601 / BT.709 / BT.2020 | Full / Limited | Fully correct — YUV→RGB is computed **in the fragment shader** from six per-tensor colorimetry uniforms (`yuv_to_rgb_coeffs`); the combined semi-planar buffer is imported as one R8 `texelFetch` texture. Verified on Vivante GC7000UL, Mali-G310, and V3D. |
| GL Path A / YUYV (driver `samplerExternalOES`) | driver-selected via EGL hints | Full / Limited (driver-honored) | The import sets `YUV_COLOR_SPACE_HINT` / `SAMPLE_RANGE_HINT` from the resolved colorimetry. Hint-honoring drivers (e.g. Tegra) are correct; on hint-ignoring drivers (Vivante) single-plane NV12 takes Path B. A single-plane even-width YUYV DMA-BUF takes the pair programs, which compute the matrix from the source's colorimetry. |
| GL RGB→NV12 destination (`ThreePassNv12`) | BT.601 / BT.709 / BT.2020 | Full / Limited | RGB→YUV in the fragment shader from `rgb_to_yuv_coeffs` of the destination's effective colorimetry. |
| G2D (`g2d.rs`) | BT.601 / BT.709 | — | **Limitation:** `g2d-sys` exposes only `set_bt601_colorspace()` / `set_bt709_colorspace()` (matrix only). Full-range and BT.2020 YUV cannot be expressed. G2D **declines** full-range or BT.2020 YUV conversions, and a YUV→YUV pair whose matrix or range differ, unless soft declines are off and the destination is untagged (see *Backend selection*); the dispatch falls through to GL or CPU. |

#### C and Python surfaces

| Layer | API |
|-------|-----|
| C | packed colorimetry via `ef_tensor_set_colorimetry` / `ef_tensor_builder_colorimetry`; wrap imported frames with `ef_tensor_builder_wrap` |
| Python | `Colorimetry` class + enum constants; `tensor.colorimetry` property; `import_image(colorimetry=...)` |

Client adaptors (GStreamer elements, libcamera pipelines, etc.) use the C or
Python surface to supply colorimetry from the producer's signalling into
`import_image`, so `convert()` receives an accurately tagged tensor.

### Sources

- V4L2 colorspaces (JPEG = sRGB+601+full; SMPTE170M = 601 limited; default-mapping
  macros): <https://docs.kernel.org/userspace-api/media/v4l/colorspaces-defs.html>,
  <https://docs.kernel.org/userspace-api/media/v4l/colorspaces-details.html>
- i.MX `mxc-jpeg` (601 full hard-coded) and `imx8-isi` defaults (`MXC_ISI_DEF_*`):
  <https://github.com/torvalds/linux/tree/master/drivers/media/platform/nxp>
- Chips&Media Wave6 VUI→V4L2 mapping (i.MX95 VPU, RFC v5):
  <https://patchwork.kernel.org/project/linux-media/patch/20260415092529.577-5-nas.chung@chipsnmedia.com/>
- Hantro stateless decoder (imx8mp VPU; userspace parses VUI):
  <https://docs.kernel.org/userspace-api/media/v4l/dev-stateless-decoder.html>
- libcamera `ColorSpace` presets (Sycc/Smpte170m/Rec709) and Pi pipeline handler:
  <https://github.com/raspberrypi/libcamera/blob/main/src/libcamera/color_space.cpp>
- Pi 5 BCM2712 codec list (HEVC HW decode only; no H.264/JPEG HW):
  <https://www.raspberrypi.com/documentation/computers/processors.html>
- NVIDIA `NvBufSurfaceColorFormat` (matrix/range baked via `_709`/`_2020`/`_ER`):
  <https://docs.nvidia.com/metropolis/deepstream/dev-guide/sdk-api/nvbufsurface_8h_source.html>

## Performance Considerations

| Optimization | Why it matters |
|--------------|----------------|
| Reuse tensors across frames | Each new tensor allocates a fresh `BufferIdentity`. The EGL image cache is keyed by `BufferIdentity.id`/`chroma_id` plus the import geometry (`width`/`height`/`row_stride`/`format`). New ID → cache miss → full `eglCreateImageKHR` import (~100–300 µs). Hold tensors alive. Batch tiles key on the parent's identity+geometry, so the destination EGLImage is imported once and reused across the tile loop. |
| Allocate via `create_image()` | The processor selects DMA-buf, PBO, or heap based on the runtime GPU probe at `new()` time. Bypassing with `Tensor::new(memory=...)` forces a slow transfer path on every `convert()`. |
| One `ImageProcessor` per pipeline; more pipelines = more processors | Each instance owns its OpenGL context, dedicated GL thread, and per-thread caches (the EGL display is process-global and shared). On Mali, V3D, Tegra, and llvmpipe, instances execute GPU work **in parallel** (see "GL Concurrency Model" — measured up to S(4)=2.05 aggregate scaling on Mali); only Vivante, Adreno (Linux KGSL), ANGLE and virtualized GPUs serialize across instances. Within one instance, work is serialized on its own thread — share a processor across threads only behind your own queue. |
| Native CPU feature builds (Rule 6) | A build-time concern. `RUSTFLAGS` controls whether the f16 mask kernel at [`crates/image/src/cpu/masks.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/src/cpu/masks.rs) compiles to native widening instructions or to the soft-float `__extendhfsf2` helper. Distributed binaries stay on triple baseline ISA; benchmark hosts opt in via `RUSTFLAGS` overrides. |

See the [Optimization Guide](https://github.com/EdgeFirstAI/hal/blob/main/README.md#optimization-guide)
in the project README for the user-facing rules and validation patterns.

## Inter-Crate Interfaces

| Direction | Crate | Interface |
|-----------|-------|-----------|
| Depends on | [`edgefirst-tensor`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/) | `TensorDyn`, `Tensor<T>`, `BufferIdentity`, `PboOps` impl |
| Depends on (unconditional) | [`edgefirst-decoder-abi`](https://github.com/EdgeFirstAI/hal/blob/main/crates/decoder-abi/) | `DetectBox`, `Segmentation` and the other plain values `draw_*` renders — the header-only value crate, not the model decoder |
| Depends on (feature `codec`, on by default) | [`edgefirst-codec`](https://github.com/EdgeFirstAI/hal/blob/main/crates/codec/) | JPEG/PNG decode helpers for tests, benches and examples; off in `image-capi` and `python-image` |
| Depends on (feature `decode`, off by default) | [`edgefirst-decoder`](https://github.com/EdgeFirstAI/hal/blob/main/crates/decoder/) | the decoder-taking convenience wrappers `draw_masks` / `draw_masks_tracked` only; the generic `draw_decoded_masks` / `draw_proto_masks` surface is unconditional |
| Depends on (feature `tracker`) | [`edgefirst-tracker`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/) | `Tracker<DetectBox>` for `draw_masks_tracked` |
| Consumed by | [`edgefirst-image-capi`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image-capi/) | C bindings for `ImageProcessor` and rendering APIs (does **not** bridge to Python) |
| Consumed by | [`crates/python-image`](https://github.com/EdgeFirstAI/hal/blob/main/crates/python-image/) | the `edgefirst.image` wheel, via the shared `python-common` binding rlib (does not go through the C API) |

## Platform-Specific Notes

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/339 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/304 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/307 -->
| Platform | Backends available | Float preprocessing | Notes |
|----------|--------------------|---------------------|-------|
| Linux NXP i.MX 8M Plus (Vivante GC7000UL) | OpenGL, G2D, CPU | CPU only (float disabled) | NV12/NV16/NV24 → PlanarRgb requires the two-pass workaround; single-plane NV12/NV16/NV24 use the Path B R8 shader; the GL backend declines multiplane NV12 and NV16 sources; packed RGB sources use the R8 view (libg2d rejects 24-bit sources); GPU float disabled (170–320 ms readback); NV12 destinations: a resized conversion renders on GL unless its source is YUYV or VYUY; every other conversion runs on the CPU |
| Linux NXP i.MX 95 (Mali-G310 / Panfrost) | OpenGL, G2D, CPU | F16 PBO + DMA-BUF; F32 PBO | Concurrent GL works; `EDGEFIRST_OPENGL_RENDERSURFACE=1` required for Neutron NPU DMA-BUF destinations; NV12 destinations render on GL at every size, including exact YUV copies |
| Linux Qualcomm (Adreno) | OpenGL, CPU | — | NV12 destinations render on GL from 1920x1080 up and when resized; smaller same-size conversions and exact YUV copies run on the CPU |
| Linux RPi 5 (V3D / Broadcom) | OpenGL, CPU | F16 PBO + DMA-BUF; F32 PBO | |
| Linux Rockchip RK3588 (Mali-G610, vendor `libmali`) | OpenGL, CPU | F16 DMA-BUF; F32 CPU only | NV12 destinations render on GL at every size |
| Linux Synaptics SL1680 (PowerVR Rogue GE9920) | OpenGL, CPU | CPU only (the display does not list RGBA16F imports) | NV12 destinations render on GL at every size; exact YUV copies run on the CPU; a packed source row wider than `GL_MAX_TEXTURE_SIZE` (8192) bytes runs on the CPU |
| Linux Tegra Orin / NVIDIA (orin-nano) | OpenGL (PBO path), CPU | F16 PBO; F32 PBO — **PBO → CUDA zero-copy implemented** (`cuda_map()` maps the PBO to a device pointer on the GL worker thread; TensorRT reads directly from device memory) | DMA-buf import unsupported; PBO path provides zero-copy to CUDA |
| Linux desktop / Mesa x86_64 | OpenGL, CPU | GPU-dependent | DMA-heap permission required for DMA path |
| macOS (Apple Silicon, ANGLE installed) | OpenGL (ANGLE → Metal), CPU | F16 `PlanarRgb` IOSurface zero-copy; F32 not supported | YUYV → RGBA, GREY → RGBA, NV12/NV16/NV24 → RGBA, NV12/NV16/NV24 → PlanarRgb F16 (two-pass), and RGBA → PlanarRgb F16 all run on the GPU. IOSurface `width == 64-aligned pitch` (`semi_planar_surface_dims`) is required so ANGLE does not address texels beyond the declared width — NV24's chroma row is 2W bytes and would otherwise spill into padding columns. Any imported source → NV12 IOSurface destination (`ThreePassNv12`; a same-size conversion of fewer than 1600x900 pixels, or an exact YUV copy, stays on the CPU). A multiplane NV12 tensor over a planar IOSurface (`TensorDyn::from_planar_iosurface`) is sampled per plane as a source and rendered per plane as an NV12 destination. Other convert pairs fall back to CPU. |
| macOS (no ANGLE) | CPU | CPU only | `GLProcessorThreaded::new()` fails at `ImageProcessor::new()` time (ANGLE dylib not found); the GPU dispatch is never attempted. |
| Android (API 26+, Adreno/Mali) | OpenGL (native EGL), CPU | F16 `PlanarRgb` AHardwareBuffer zero-copy (RGBA16F packing, same layout as macOS); F32 gated on `GL_EXT_color_buffer_float` | Zero-copy formats: RGBA8, packed RGB u8/i8 (RGB-in-RGBA8888 texel packing via `packed_rgb888_layout`, the INT8 NPU input layout), and RGBA16F/planar-F16. Sources import zero-copy on the same formats; the float family imports its RGBA source per-frame (see `feed_float_src`). NPU handoff is direct: `hardware_buffer_ptr()` + `convert_with_fence()` (`EGL_ANDROID_native_fence_sync`); gralloc pitch padding is recorded on the tensor (`recorded_row_stride`/`copy_to_flat` for flat consumers). Grey/NV single-plane import needs the API-29 `R8_UNORM` format, BGRA has no AHardwareBuffer format, and YUV camera buffers await the external-OES sampling flip — those fall back to CPU conversion; explicit `Some(Dma)` requests for unmapped formats error (`InvalidArgument`) instead of degrading. Generic (non-image) tensors allocate as BLOB buffers. Hardware-only destinations (`CpuAccess::None`) are eligible for gralloc vendor tile compression (UBWC/AFBC/PVRIC/DCC — request via `create_image_desc` + `Compression::Any`, outcome on `Tensor::compression()`); only Qualcomm's QNN consumes compressed input natively (UBWC data formats declared at context-binary preparation) — every other NPU stack takes the linear zero-copy dma-buf that the default produces. Validated on-device via the hal-mobile Device Farm harness (Galaxy S26 Ultra). |
| Other Unix | CPU | CPU only | No GPU/G2D |

## Cross-References

- Project architecture: [../../ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md)
- Tensor architecture (DMA-BUF, BufferIdentity, PboOps): [../tensor/ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/ARCHITECTURE.md)
- Decoder architecture (proto mask APIs): [../decoder/ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/decoder/ARCHITECTURE.md)
- DMA-BUF identity story: [ARCHITECTURE.md#appendix-c-dma-buf-identity-and-tensor-caching](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md#appendix-c-dma-buf-identity-and-tensor-caching)
- Optimization guide: [README.md#optimization-guide](https://github.com/EdgeFirstAI/hal/blob/main/README.md#optimization-guide)
- Performance tracing usage: [README.md#performance-tracing](https://github.com/EdgeFirstAI/hal/blob/main/README.md#performance-tracing)
