# edgefirst-image

[![Crates.io](https://img.shields.io/crates/v/edgefirst-image.svg)](https://crates.io/crates/edgefirst-image)
[![Documentation](https://docs.rs/edgefirst-image/badge.svg)](https://docs.rs/edgefirst-image)
[![License](https://img.shields.io/crates/l/edgefirst-image.svg)](LICENSE)

**High-performance image processing for edge AI inference pipelines.**

This crate provides hardware-accelerated image loading, format conversion, resizing, rotation, and cropping operations optimized for ML preprocessing workflows.

## Role in edgefirst-hal

`edgefirst-image` sits at the centre of the EdgeFirst HAL workspace, owning
the GPU/G2D/CPU dispatch and segmentation-mask rendering. Its dependency
neighbours:

- Depends on [`edgefirst-tensor`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/) for `TensorDyn`, `BufferIdentity`, and the `PboOps` trait it implements for the GL backend.
- Depends unconditionally on [`edgefirst-decoder`](https://github.com/EdgeFirstAI/hal/blob/main/crates/decoder/) for `DetectBox`, `Segmentation`, and the proto-mask data feeding `draw_proto_masks` (there is no opt-out feature flag).
- Optionally depends on [`edgefirst-tracker`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/) (feature `tracker`) for `draw_masks_tracked`.
- Bridged to C via [`edgefirst-image-capi`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image-capi/) (`libedgefirst_image`, `edgefirst/image.h`).
- Bridged to Python via [`crates/python-image`](https://github.com/EdgeFirstAI/hal/blob/main/crates/python-image/).

## Features

- **Multiple backends** — Automatic selection: OpenGL (GPU) → G2D (NXP i.MX) → CPU (fallback)
- **Format conversion** — RGB/RGBA/BGRA/GREY, planar RGB(A), semi-planar NV12/NV16/NV24, MediaTek's tiled MM21, packed YUYV/VYUY; NV12, NV16, YUYV and VYUY as destinations; `Bgra` sources convert on the CPU
- **Geometric transforms** — Source crop, resize, letterbox, rotate (90° increments), flip
- **Zero-copy integration** — Works with `edgefirst-tensor` DMA-BUF, IOSurface, AHardwareBuffer, PBO, and SHM buffers
- **Tiled preprocessing** — SAHI grids for small-object detection in 4K frames
- **JPEG/PNG support** — Load and save with EXIF orientation handling

## Quick Start

```rust
use edgefirst_image::{save_jpeg, ConvertOptions, ImageProcessor, ImageProcessorTrait};
use edgefirst_codec::{peek_info, ImageDecoder, ImageLoad};
use edgefirst_tensor::{CpuAccess, PixelFormat, DType, Tensor, TensorDyn, TensorMemory};

// Decode an image into its native format. The codec reports the source's
// native pixel format (JPEG -> NV12/GREY, PNG -> RGB/RGBA/GREY) and sizes,
// then configures the destination tensor during the decode.
let bytes = std::fs::read("input.jpg")?;
let info = peek_info(&bytes)?;
let mut decoder = ImageDecoder::new();
let mut src = Tensor::<u8>::image(info.width, info.height, info.format, Some(TensorMemory::Mem),
    CpuAccess::ReadWrite)?;
src.load_image(&mut decoder, &bytes)?;
let src = TensorDyn::from(src);

// Create processor (auto-selects best backend)
let mut processor = ImageProcessor::new()?;

// Create destination with desired size and format (the convert below
// handles NV12 -> RGBA colour conversion, resize, and letterboxing)
let mut dst =
    processor.create_image(640, 640, PixelFormat::Rgba, DType::U8, None, CpuAccess::ReadWrite)?;

// Convert with resize and letterboxing (preserve aspect ratio, grey pad);
// `None` instead of options converts the whole source, stretched
processor.convert(
    &src,
    &mut dst,
    Some(ConvertOptions::new().letterbox([114, 114, 114, 255])),
)?;

// Save result
save_jpeg(&dst, "output.jpg", 90)?;
```

## Normalization and quantized inputs

`ConvertOptions` also carries the pixel value mapping, so a model input is written in the form the model expects in the same pass. Normalization is `(x - mean) / std` on 0-255 values, with the `edgefirst.json` presets (`unsigned`, the default `x / 255`; `signed`; `raw`; `imagenet`) or explicit coefficients:

```rust,ignore
use edgefirst_image::{ConvertOptions, LetterboxPlacement, Normalization};

// SegFormer: ImageNet normalization, image at the top-left, pad 0.0 after
// normalization.
let opts = ConvertOptions::new()
    .letterbox([0, 0, 0, 255])
    .placement(LetterboxPlacement::TopLeft)
    .pad_output([0.0; 4])
    .normalization(Normalization::imagenet());
processor.convert(&src, &mut model_input, Some(opts))?;
```

Float destinations (F32, F16; NHWC `Rgb` or NCHW `PlanarRgb`) receive the normalized values. A u8 or i8 destination with a non-default normalization must carry quantization (`set_quantization`); the result is quantized with it as `clamp(floor(y / scale + 0.5) + zero_point)`, so normalization and the NPU input quantization happen in one pass. Without normalization an i8 destination keeps the plain `x - 128` mapping. The pad is the RGBA pixel given to `letterbox` mapped like the image, or the `pad_output` values as written.

Interpolation is per convert too: `ConvertOptions::interpolation` resamples that convert with its own filter, and options without one use the processor's (`ImageProcessorConfig::interpolation` / `set_interpolation`). One processor can therefore serve models with different filters without either clobbering the other. `Bicubic` and `Area` run as `Bilinear`, with a warning logged once per mode.

A model's whole preprocessing can come from its metadata: `edgefirst_decoder::model_config` resolves it into an `edgefirst_tensor::PreprocessSpec` (re-exported here), and `ConvertOptions::from_spec` returns the matching options — normalization, fit, placement, pad and interpolation. `content_region` reports where the convert puts the image, for mapping detections and class maps back to the source.

```rust,ignore
let spec = config.preprocessing; // from edgefirst-decoder's model_config
let opts = ConvertOptions::from_spec(&spec)?;
processor.convert(&src, &mut model_input, Some(opts))?;
let region = opts.content_region(src_w, src_h, model_w, model_h)?;
// region.normalized feeds SemanticOptions::with_content_region / unletter_norm
```

The CPU path (NEON on aarch64) and the GL path apply the mapping; G2D does not, and declines such converts.

## Backends

| Backend | Platform | Hardware | Notes |
|---------|----------|----------|-------|
| G2D | Linux (NXP i.MX 8M Plus / 8M Mini) | 2D blit engine | Fastest for NXP platforms; no mask rendering |
| OpenGL | Linux, macOS/iOS, Android, Windows | GPU | One engine everywhere behind the `GlPlatform` seam: EGL/GBM + DMA-BUF on Linux, ANGLE→Metal + IOSurface on Apple, native EGL + AHardwareBuffer on Android, ANGLE→Direct3D 11 + D3D11 texture transfers on Windows, PBO the fallback where a format has no texture layout (`EDGEFIRST_ANGLE_PATH` for the DLLs; `EDGEFIRST_D3D11_ADAPTER`, alias `EDGEFIRST_ANGLE_ADAPTER`, for the adapter — see the root README § Windows GPU Acceleration) |
| CPU | All | SIMD (NEON / AVX2, rayon) | Portable fallback, always available |

On the CPU backend, conversions, flip, rotation, resize and mask drawing run on a thread pool whose worker count follows `RAYON_NUM_THREADS` (default: all cores); which pool is used is unspecified and may change.

## Supported Formats

| Format | Description | Channels |
|--------|-------------|----------|
| `PixelFormat::Rgba` | 32-bit RGBA | 4 |
| `PixelFormat::Rgb` | 24-bit RGB | 3 |
| `PixelFormat::Nv12` | YUV 4:2:0 semi-planar | 1.5 |
| `PixelFormat::Nv16` | YUV 4:2:2 semi-planar | 2 |
| `PixelFormat::Nv24` | YUV 4:4:4 semi-planar | 3 |
| `PixelFormat::Yuyv` | YUV 4:2:2 packed | 2 |
| `PixelFormat::Grey` | 8-bit grayscale | 1 |
| `PixelFormat::PlanarRgb` | Planar RGB | 3 |
| `PixelFormat::Vyuy` | YUV 4:2:2 packed (VYUY order) | 2 |
| `PixelFormat::Bgra` | 32-bit BGRA | 4 |
| `PixelFormat::PlanarRgba` | Planar RGBA | 4 |
| `PixelFormat::Mm21` | YUV 4:2:0 in 16x32-pixel luma and 16x16-byte chroma tiles (MediaTek decoders), source only | 1.5 |

`Yuyv`, `Vyuy`, `Nv16` and `Nv12` are also conversion destinations; an `Nv12` destination must have even width and height. A YUV destination is encoded with its own colorimetry, and an untagged one is tagged with it after the conversion. The OpenGL backend renders `Nv12` into DMA-BUF (Linux) and IOSurface (macOS) destinations; which conversions it takes is described in [ARCHITECTURE.md § Backend selection](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/ARCHITECTURE.md#backend-selection).

Note: Int8 variants (e.g. packed RGB int8, planar RGB int8) use `DType::I8` with the corresponding `PixelFormat` rather than separate format constants.

## Feature Flags

- `opengl` (default) — Enable the OpenGL backend.
- `tracker` — Enable multi-object tracking in `draw_masks_tracked()`. Requires `features = ["tracker"]` in your dependency declaration.
- `opencv` — Build the OpenCV comparison benchmark. Needs a system OpenCV install.

The decoder dependency is unconditional — there is no feature flag to opt out
of detection-box and mask rendering.

## Environment Variables

Backend selection:

- `EDGEFIRST_FORCE_BACKEND` — Force a single backend: `cpu`, `g2d`, or `opengl`. Disables the fallback chain, and makes the `EDGEFIRST_DISABLE_*` variables inert.
- `EDGEFIRST_DISABLE_GL` / `EDGEFIRST_DISABLE_G2D` / `EDGEFIRST_DISABLE_CPU` — Set to `1` to drop that backend from the chain.
- `EDGEFIRST_ALLOW_SOFTWARE_GL` — Set to `1` to run the OpenGL backend on a software renderer, which is otherwise rejected.

Memory and transfer:

- `EDGEFIRST_FORCE_TRANSFER` — Force the GPU transfer method: `dmabuf`, `pbo`, or `sync`.
- `EDGEFIRST_EGL_CACHE_CAPACITY` — Per-cache EGLImage capacity (default 16).
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/307 -->
- `EDGEFIRST_OPENGL_RENDERSURFACE` — Set to `1` to use renderbuffer-backed EGLImages for DMA destinations. Needed for zero-copy rendering into i.MX 95 / Mali-G310 Neutron NPU DMA-BUF destinations; without it a refused texture attachment falls back to a mapped-texture readback. Defaults to `0` (texture path).

Conversion behaviour:

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/301 -->
- `EDGEFIRST_INTERPOLATION` — `bilinear` (default) or `nearest`: how `convert()` resamples when it resizes, overriding `ImageProcessorConfig::interpolation` and every per-convert `ConvertOptions::interpolation`. Read when the processor is created. See [ARCHITECTURE.md § Resampling and source crops](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/ARCHITECTURE.md#resampling-and-source-crops).
- `EDGEFIRST_NV_CONVERT_PATH` — `auto` (default), `sampler`, or `shader`. Pins the NV12 GPU conversion path for A/B measurement. Vivante refuses `sampler` and uses the shader. On Vivante the GL backend declines a multiplane NV12 or NV16 source (separate luma and chroma planes), whatever this is set to; the conversion falls through to the next backend.
- `EDGEFIRST_GL_SERIALIZE` — `full` or `lifecycle`. Overrides the per-driver GL serialization policy.
- `EDGEFIRST_GL_CPU_LATENCY` — Exactly `on` or `off` (case-sensitive; any other value is ignored). Read when the processor is created. Whether GL operations hold a CPU wake-latency request on `/dev/cpu_dma_latency` (Linux) while they run; on by default for Adreno. The device must be writable by the process. See [Qualcomm Adreno on Linux](https://github.com/EdgeFirstAI/hal/blob/main/README.md#qualcomm-adreno-on-linux) for granting access without root.
- `EDGEFIRST_CONVERT_MODE` — `accurate` (default) or `fast`, in any case; an unrecognised value is ignored with a warning. Read when the processor is created. Under `accurate` a convert takes only routes the HAL classes as accurate; under `fast` it may also take a faster route whose output differs from the accurate route's by at most six 8-bit levels per channel. Takes precedence over `ImageProcessor::set_convert_mode`; `ImageProcessor::convert_mode` returns the mode in effect. Which routes sit behind `fast` depends on the backend and the GPU; at present, OpenGL on a Vivante GPU draws a bilinear downscale of a zero-copy BT.601 limited-range YUYV source through the driver's YUV sampler, and a processor without OpenGL has none.
- `EDGEFIRST_GL_SPIN_WAIT` — Exactly `on` or `off` (case-sensitive; any other value is ignored). Read when the processor is created. Whether the GL worker and the calling thread poll for a GPU operation's completion for up to 4 ms before they sleep; on by default on Linux for Adreno when the wake-latency request is enabled and the device cannot be written.
- `EDGEFIRST_PROTO_COMPUTE` — Set to `1` to enable the experimental GLES 3.1 compute shader path for proto repack. Requires GLES 3.1 hardware.
- `RAYON_NUM_THREADS` — Worker count of the thread pool the CPU backend runs on (default: all cores).

## Segmentation Mask Rendering

Three rendering pipelines for YOLO instance segmentation masks:

### MaskOverlay

`MaskOverlay` controls how segmentation masks are composited onto the destination image:

```rust,ignore
use edgefirst_image::MaskOverlay;

// Default: no background replacement, full opacity
let overlay = MaskOverlay::default();

// With a background image and 50% transparent masks
let overlay = MaskOverlay {
    background: Some(&bg_tensor),
    opacity: 0.5,
    ..MaskOverlay::default()
};
```

Fields:
- `background: Option<&TensorDyn>` — Optional tensor to blit into `dst` before drawing masks. Must match `dst`'s shape and format, and must not alias `dst` (an aliased pair returns `Error::AliasedBuffers`). `None` clears `dst` instead.
- `opacity: f32` — Scales mask alpha in the range `0.0` (invisible) to `1.0` (fully opaque, default).
- `content_region: Option<[f32; 4]>` — where the image content sits in the model input, `[xmin, ymin, xmax, ymax]` normalized (`None` when it fills the input). When set, decoder output is mapped back to the original image's coordinates. Build it from the same `ConvertOptions` you gave `convert()` with `MaskOverlay::with_convert_options`.
- `color_mode: ColorMode` — `Class` (default, colour per class label), `Instance` (colour per detection index), or `Track` (reserved for track IDs; behaves like `Instance` today).

### draw_masks()

Convenience method that decodes model outputs, runs NMS, and draws segmentation masks in a single call:

```rust,ignore
let boxes = processor.draw_masks(&decoder, &outputs, &mut frame, MaskOverlay::default())?;
```

### draw_masks_tracked()

Like `draw_masks()` but integrates a `Tracker` for maintaining object identities across frames. The tracker runs after NMS but before mask extraction. Requires the `tracker` feature flag.

```rust,ignore
#[cfg(feature = "tracker")]
let (boxes, tracks) = processor.draw_masks_tracked(
    &decoder,
    &mut tracker,
    timestamp_ns,
    &outputs,
    &mut frame,
    MaskOverlay::default(),
)?;
```

Returns `(Vec<DetectBox>, Vec<TrackInfo>)`.

### Fused GPU Proto Path (`draw_proto_masks`)

Computes `sigmoid(coefficients @ protos)` per-pixel in a fragment shader — no intermediate mask materialization. Preferred for real-time overlay.

```rust,ignore
let mut detections = Vec::new();
if let Some(proto_data) = decoder.decode_proto(&outputs, &mut detections)? {
    processor.draw_proto_masks(&mut frame, &detections, &proto_data, MaskOverlay::default())?;
}
```

### Hybrid CPU+GPU Path

The CPU materializes binary masks with `materialize_masks()`, then OpenGL blits
them via `draw_decoded_masks()`. This is the recommended pattern on Vivante
GC7000UL (i.MX 8M Plus), where the fused fragment shader falls off a
performance cliff at high detection counts:

```rust,ignore
use edgefirst_image::MaskResolution;

let masks = processor.materialize_masks(
    &detections,
    &proto_data,
    overlay.content_region,
    MaskResolution::Scaled { width: dst_w, height: dst_h },
)?;
drop(proto_data); // free the proto tensor immediately

processor.draw_decoded_masks(&mut frame, &detections, &masks, MaskOverlay::default())?;
```

### Shader Variants

| Variant | Proto Format | Interpolation |
|---------|-------------|---------------|
| int8-nearest | R8I quantized | Nearest neighbor |
| int8-bilinear | R8I quantized | Manual 4-tap bilinear |
| int8-two-pass | R8I quantized, dequantized into RGBA16F | Hardware GL_LINEAR after the dequantizing pass |
| f32 | R32F float | Hardware GL_LINEAR |
| f16 | R16F half | Hardware GL_LINEAR |

### Int8 Interpolation Mode

Control quantized proto interpolation quality:

```rust,ignore
processor.set_int8_interpolation_mode(Int8InterpolationMode::Bilinear);
```

The modes are `Int8InterpolationMode::Nearest`, `Bilinear` and `TwoPass`. A processor starts with `TwoPass` on Broadcom V3D, PowerVR and Mali GPUs and with `Bilinear` on every other. In C the call is `ef_image_processor_set_int8_interpolation` with an `EF_INT8_INTERPOLATION_*` code, and in Python `ImageProcessor.set_int8_interpolation` with `"nearest"`, `"bilinear"` or `"twopass"`.

See [BENCHMARKS.md](https://github.com/EdgeFirstAI/hal/blob/main/BENCHMARKS.md) for per-platform performance numbers.

## Zero-Copy Model Input

Use `create_image()` to allocate the destination tensor with the processor's
optimal memory backend (DMA-buf, PBO, or system memory). This enables
zero-copy GPU paths that direct `Tensor::new()` allocation cannot achieve:

```rust,ignore
let mut dst =
    processor.create_image(640, 640, PixelFormat::Rgb, DType::U8, None, CpuAccess::ReadWrite)?;
processor.convert(&src, &mut dst, Some(ConvertOptions::new().letterbox([114, 114, 114, 255])))?;
```

If you need to write into a pre-allocated buffer with a specific memory type
(e.g. an NPU-bound tensor), you can still use direct allocation:

```rust,ignore
let mut model_input = Tensor::<u8>::new(&[640, 640, 3], None, None)?;
model_input.set_format(PixelFormat::Rgb)?;
let mut dst = TensorDyn::from(model_input);
processor.convert(&src, &mut dst, Some(ConvertOptions::new().letterbox([114, 114, 114, 255])))?;
```

## Tiled Preprocessing (SAHI)

For small-object detection in high-resolution frames (e.g. 4K), run the model at
its native tile resolution over an overlapping grid of native-resolution crops —
**SAHI** (Slicing Aided Hyper Inference). `ImageProcessor` renders every tile into
a single tall packed batch tensor with **one** GL import and **one** flush, so the
N tiles cost roughly one GPU sync rather than N.

```rust,ignore
use edgefirst_image::TilingConfig;
use edgefirst_tensor::{CpuAccess, DType, PixelFormat};

// 640x640 tiles, >=20% overlap (the minimum; actual overlap is redistributed
// evenly so every tile is full-size and the last tile lands flush at frame-tile).
let cfg = TilingConfig::new(640, 640).with_overlap(0.2);

// plan_tiles is pure geometry (no GPU): use its length to size the batch.
let placements = processor.plan_tiles(src_w, src_h, &cfg)?;

// One tall destination: tile_w wide, N*tile_h tall — N tiles stacked
// vertically. Allocate once, reuse per frame.
let mut batch = processor.alloc_tile_batch(
    placements.len(), &cfg,
    PixelFormat::Rgb, DType::U8, None, CpuAccess::None,
)?;

// Render all tiles (deferred convert per tile + single flush). Returns the same
// placements mapping each tile band back to full-frame coordinates.
let placements = processor.tile_into(&src, &mut batch, &cfg)?;
```

To hand the batch to its consumer without blocking on the GPU, use `tile_into_with_fence`. It renders the same tiles and returns the placements with an `Option<CompletionFence>`. On Linux and Android the fence is a sync-file fd, where the EGL display has `EGL_ANDROID_native_fence_sync`, and on Windows an event handle; it signals when every tile is complete and the GPU has finished reading `src`, and the caller owns it. Keep `src` unmodified until it signals. `None` means the tiles are already complete, as they are on macOS and iOS, on an EGL display without the extension, or when a backend other than OpenGL rendered them.

```rust,ignore
let (placements, fence) = processor.tile_into_with_fence(&src, &mut batch, &cfg)?;
if let Some(fence) = fence {
    // The consumer of `batch` waits on `fence` before reading it.
}
```

Each tile selects its source crop by **sampling** the whole-frame tensor (texture
coordinates), never by viewing it — a viewed source would mint one EGLImage import
per tile and defeat the zero-copy property. The destination tiles are sibling views
of one parent buffer rendered as `glViewport`/`glScissor` bands.

> **Batch-format limit.** The GL band lowering handles single-pass geometry
> only. A zero-copy (DMA) batch destination in packed `Rgb` or any planar
> layout reinterprets the render-target shape (`W*3/4 × H`, `H*3` bands), which
> the band path does not yet compute, so GL declines those tiles and each one
> falls back to CPU. Batch in `Rgba`, `Bgra`, or `Grey` to stay on the batched
> GPU path today, or use `tile_one` — it writes whole slots rather than bands,
> so it is not subject to this limit at any format.

For pipelined I/O (overlapping preprocessing, inference, and collection), use
`tile_one` to render into a caller-owned model-input slot (e.g. one slot of a ring)
instead of the batched `tile_into`:

```rust,ignore
let placements = processor.plan_tiles(src_w, src_h, &cfg)?; // pure, no GPU
let mut slot = processor.create_image(
    cfg.tile_w, cfg.tile_h, PixelFormat::Rgb, DType::U8, None, CpuAccess::None,
)?;
for p in &placements {
    processor.tile_one(&src, &mut slot, p, &cfg)?; // deferred: caller owns sync
    processor.flush()?;                            // flush per-slot or per-ring cadence
    // ... submit slot for inference, collect output keyed by p.index ...
}
```

`plan_tiles` is pure geometry (no GPU work) so a profiler can size pools up front;
`tile_one` issues one deferred convert into a caller-owned slot so tiles overlap
with inference. The returned `TilePlacement` values are consumed by the decoder's
`lift_tile_boxes` / `TiledFrameAccumulator` to merge per-tile detections back into
full-frame results (see the `edgefirst-decoder` README).

## Zero-Copy External Buffer (Linux)

When integrating with an NPU delegate (e.g. VxDelegate) that owns its own
DMA-BUF buffers, use `import_image()` to render directly into the
delegate's buffer — eliminating the `memcpy` between HAL's buffer and the
delegate's buffer:

```rust,ignore
use edgefirst_tensor::PlaneDescriptor;

// Render into VxDelegate's DMA-BUF — zero copies
let pd = PlaneDescriptor::new(vx_fd.as_fd())?;  // dups fd — caller keeps ownership
let mut dst = processor.import_image(
    pd,
    None,               // chroma plane, for multiplane NV12/NV16
    640, 640,
    PixelFormat::Rgb,
    DType::U8,
    None,               // colorimetry: supply the producer's signalling for YUV sources
)?;
processor.convert(&src, &mut dst, Some(ConvertOptions::new().letterbox([114, 114, 114, 255])))?;
// dst's backing memory is vx_fd — no memcpy needed
```

For the reverse direction (HAL allocates, consumer imports):

```rust,ignore
let hal_dst =
    processor.create_image(640, 640, PixelFormat::Rgb, DType::U8, None, CpuAccess::ReadWrite)?;
let fd = hal_dst.dmabuf_clone()?;  // Error if not DMA-backed
vxdelegate.register_buffer(fd)?;
```

**Performance tip:** When rotating through a pool of DMA-BUFs (e.g. 2-3
from VxDelegate), create the `TensorDyn` wrappers once at init and reuse
them across frames. This avoids EGL image cache misses (~100-300us each).

## Multiplane NV12/NV16

For V4L2 multi-planar DMA-BUF buffers (separate Y and UV file descriptors):

```rust,ignore
let img = Tensor::from_planes(y_tensor, uv_tensor, PixelFormat::Nv12)?;
let src = TensorDyn::from(img);
processor.convert(&src, &mut dst, None)?;
```

The OpenGL backend imports each plane's DMA-BUF fd separately for zero-copy GPU access.

## MM21 (MediaTek tiled NV12)

MediaTek's video decoders write MM21: NV12 laid out in 16x32-pixel luma tiles and 16x16-byte interleaved Cb/Cr tiles, each plane in a buffer of its own, padded to whole tile rows. An MM21 image is always two planes:

```rust,ignore
let img = Tensor::from_planes(y_tensor, uv_tensor, PixelFormat::Mm21)?;
```

The OpenGL backend imports both planes as `R8` textures and detiles in the fragment shader, so a decoded frame converts without a copy. The CPU backend detiles into an NV12 scratch image, then converts that. MM21 is a source format only.

## Documentation

- Architecture overview: [ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/ARCHITECTURE.md)
- Testing guide: [TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/TESTING.md)
- Full API reference: [docs.rs/edgefirst-image](https://docs.rs/edgefirst-image)
- Project README: [../../README.md](https://github.com/EdgeFirstAI/hal/blob/main/README.md)

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](https://github.com/EdgeFirstAI/hal/blob/main/LICENSE) for details.

<img referrerpolicy="no-referrer" src="https://px.edgefirst.ai/a.png?x-pxid=37aa7de2-6935-484e-b31d-9fd9a57fcd63" alt="" width="1" height="1" style="position:absolute; width:1px; height:1px; opacity:0; pointer-events:none;" />
