# EdgeFirst Codec Architecture

## Overview

The `edgefirst-codec` crate provides image decoding into pre-allocated
tensor buffers. It is designed for real-time vision pipelines where the
anti-pattern of allocating new output buffers on every frame must be
avoided.

The core principle: **allocate once at init, decode in the hot loop**.

A second principle drives the data path: by default the decoder emits each
image in its **native pixel format** and does nothing else — no colour
conversion, no resize, no rotation. JPEG decodes to the NV format matching its
own chroma sampling — `Nv12` (4:2:0), `Nv16` (4:2:2), `Nv24` (4:4:4) — or
`Grey` (greyscale); PNG decodes to `Rgb` / `Rgba` / `Grey`. Everything beyond
raw decode — colour-space conversion, EXIF orientation, resize, crop — belongs
to [`ImageProcessor::convert()`](../image), which runs on the GPU where
available. This keeps the decode path branch-free and lets a single
`convert()` fold all the geometry/colour work into one pass.

One exception: `ImageDecoder::set_output_format` lets a caller opt into a **pure CPU fused decode output** — `Rgb` (4:4:4 or native 4:2:0 sources) or `Nv12` (any colour source) — where the conversion happens inside the software MCU write stage (not a GPU hybrid). Callers still run `ImageProcessor::convert()` afterward for model-input preprocessing. See [Fused Decode Output](#fused-decode-output-opt-in-pure-cpu).

## Crate Position in the Workspace

```
edgefirst-tensor ← edgefirst-codec ← edgefirst-image (re-export)
                                    ← edgefirst-hal (re-export)
                                    ← crates/python (bindings)
```

`edgefirst-codec` depends only on `edgefirst-tensor` plus `zune-png`
(for PNG decoding) and `kamadak-exif` (for reading EXIF orientation). JPEG
decoding uses a custom from-scratch decoder with no external dependencies.
The two default-on hardware features add a little on Linux — `v4l2` pulls
`nix` and `libc` (Linux-target only), `nvjpeg` pulls `libloading` — and both
compile to nothing elsewhere. Neither adds a link-time GPU dependency:
`nvjpeg` resolves `libnvjpeg.so.12` through `dlopen` at runtime. The crate has
no dependency on `edgefirst-image` or any GPU libraries, keeping the
dependency graph clean.

## Module Map

| Module       | Purpose                                         |
|--------------|-------------------------------------------------|
| `lib.rs`     | Crate root, public re-exports                   |
| `error.rs`   | `CodecError` enum (capacity / dtype / unsupported / IO / V4L2 / no device / invalid config or input / device / timeout) |
| `pixel.rs`   | `ImagePixel` trait (u8, u16, i8, i16, f32)      |
| `options.rs` | `ImageInfo` struct (decoded metadata + reported EXIF orientation) |
| `exif.rs`    | EXIF orientation parsing → `(rotation_degrees, flip_horizontal)`; never applied |
| `decoder.rs` | `ImageDecoder` struct, magic-byte format detection, decode dispatch |
| `traits.rs`  | `ImageLoad` extension trait for Tensor/TensorDyn|
| `jpeg/`      | Custom baseline JPEG decoder + V4L2 / nvJPEG backends (see below) |
| `png.rs`     | Native-format PNG decode with 8-bit and native 16-bit paths |

### JPEG Module Map (`jpeg/`)

| Module           | Purpose                                              |
|------------------|------------------------------------------------------|
| `mod.rs`         | `JpegDecoderState`, `decode_jpeg_into<T>()`, `native_format()` + `resolve_output_format()`, nvJPEG→V4L2→CPU dispatch seam, EXIF reporting |
| `types.rs`       | `Component`, `SamplingFactor`, `ImageHeader`, `QuantTable`, `ZIGZAG` |
| `markers.rs`     | SOF/SOS/DQT/DHT/DRI/APP marker parsing               |
| `bitstream.rs`   | 64-bit bit buffer with FF/00 byte-stuffing, bulk refill |
| `cpu.rs`         | Runtime `NeonTier` / `IntelTier` probes: Huffman lookahead width, entropy prefetch, and SIMD kernel selection per micro-architecture / ISA |
| `huffman.rs`     | Tier-sized lookahead Huffman LUT + combined code+magnitude fast-AC LUT, `decode_block()` emitting quantised `i16` coefficients |
| `color.rs`       | Fused YCbCr→RGB row conversion (Q14 `SQRDMULH` / matching SSE4.1 `qrdmulh`, NEON + Intel + bit-exact scalar) |
| `idct.rs`        | IDCT dispatcher (scalar/NEON/x86 via `NeonTier`/`IntelTier`); kernels dequantise internally |
| `idct/fast.rs`   | Opt-in AAN `ifast`-class IDCT (`DctMethod::Fast`, off by default): AAN scale factors folded into the dequant table, four Q15 `SQDMULH` constants, 16-bit lanes end to end; scalar reference + NEON kernel, bit-exact to each other. COCO-measured accuracy vs the default kernel: cosine ≥ 0.99985, PSNR ≥ 42 dB, max pixel delta 24 |
| `idct/scalar.rs` | Two-pass Loeffler 8×8 IDCT with DC-only fast path; the reference every SIMD kernel is asserted against, so it wraps and saturates where the vector kernels are forced to |
| `idct/neon.rs`   | NEON 8×8 IDCT on 16-bit coefficients: 8-lane dequant, lane-indexed `vmull` Loeffler butterfly, sparse bottom-row/right-column shortcuts, register-resident workspace |
| `idct/sse2.rs`   | x86 8×8 IDCT: 16-bit-lane `islow` Loeffler, `pmullw` dequant + `pmaddwd` butterflies (shared by all Intel tiers) |
| `idct/avx2.rs`   | VEX-encoded build of the `sse2.rs` kernel |
| `mcu.rs`         | MCU decode loops — dedicated 4:4:4 1×1 direct loop (`decode_image_444_direct`: tables resolved to plain locals, no sampling loops; the generic loop's frame spills past the register file and costs 4–8% on every core) + generic sampling loop — `McuScratch`, native `Grey`/`Nv12`/`Nv16`/`Nv24` row writes, fused `Rgb`/`Nv12` writes (NEON/SSE chroma downsample for `Nv12`; `write_rgb_rows_420` box-upsamples native 4:2:0 chroma into `Rgb`), chroma downsample for the non-matching subsamplings (`avg_block`) |
| `v4l2/`          | Optional Linux hardware JPEG backend (see below)     |
| `nvjpeg/`        | Optional nvJPEG GPU backend (Linux + CUDA, see below) |

Both hardware backends expose crate-level runtime probes —
`edgefirst_codec::v4l2_available()` (opens and drops the first working
decoder device; honours `EDGEFIRST_DISABLE_V4L2`) and
`edgefirst_codec::nvjpeg_available()` (honours the `EDGEFIRST_ENABLE_NVJPEG`
opt-in) — for consumers that must fail fast rather than silently fall back
to the CPU decoder (e.g. the hardware-decode benchmark arms). Routing note:
hardware decoders are only attempted when no fused output is requested
(`allow_hw = output_fmt == native_fmt`); a fused `Rgb`/`Nv12` preference
selects the CPU decoder even when a hardware backend is available. nvJPEG,
whose fixed output is interleaved RGB, engages under a `native` request and
reconfigures the destination to `Rgb` itself.

### nvJPEG Backend Module Map (`jpeg/nvjpeg/`, Linux + `nvjpeg` feature)

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/318 -->
| Module        | Purpose                                                |
|---------------|--------------------------------------------------------|
| `mod.rs`      | `NvJpegProbe` lifecycle, persistent `NvJpegContext` (handle/state/stream), `try_decode()` tri-state, decode-into-PBO-device-pointer (RGB), circuit breaker |
| `loader.rs`   | `dlopen` of `libnvjpeg.so.12` (explicit CUDA paths; requires `nvjpeg*` symbols to reject the libjpeg-turbo decoy), `OnceLock` table, `EDGEFIRST_ENABLE_NVJPEG` opt-in (**default off**) |
| `ffi.rs`      | Hand-rolled `#[repr(C)]` `nvjpegImage_t`, enums/consts, `extern "C"` fn-pointer typedefs (verified vs the on-target `nvjpeg.h` 12.3.3) |

### V4L2 Backend Module Map (`jpeg/v4l2/`, Linux + `v4l2` feature)

| Module        | Purpose                                                |
|---------------|--------------------------------------------------------|
| `mod.rs`      | `V4l2Probe` lifecycle, persistent streaming session, `try_decode()` orchestration, DMABUF capture targets (zero-copy + scratch), JPEG metadata stripping, NEON YUV24→NV24 deinterleave |
| `device.rs`   | Capability-based probe: env overrides, streaming M2M nodes from `/dev/video*`, JPEG on the OUTPUT queue |
| `format.rs`   | `classify()` the driver-chosen CAPTURE FourCC → `CapKind` (`Nv12` / `Grey` / 4:4:4-packed) |

V4L2 access goes through the [`edgefirst-v4l2`](https://github.com/EdgeFirstAI/v4l2-rs) crate, shared with the EdgeFirst camera SDK: `device` for discovery and formats, `m2m` for the OUTPUT and CAPTURE queues (allocation, the mapped OUTPUT buffer, DMABUF import, waits), `events` for the source-change wait and drain, and `uapi` for the format structs. The crate's queues track which buffers the driver holds, so the decoder refuses to stage a JPEG into an OUTPUT buffer that is still queued.

### Engines (`engine.rs`)

`Codec`, `Engine`, `Direction`, `Transfer`, `Capability` and `capabilities()`. Every family resolves its engine through `engines_to_try`: an explicit engine is used alone (`NoDevice` when this build lacks it), and `Engine::Auto` takes the family's own list of present engines, in the platform's order, narrowed and reordered by `EDGEFIRST_CODEC_ENGINE`. `capabilities()` asks each backend: `video::v4l2::capabilities` (encoder and decoder nodes, by the same checks `open` makes), `video::mf::capabilities` (transforms by input subtype; each candidate that opening would give a device manager over HAL's D3D11 device is activated and given one, so a GPU transfer is reported only where the transform takes it), and `jpeg::capabilities`.

### Still-Image Encoder (`encoder.rs`)

`ImageEncoder` encodes JPEG. The CPU path feeds `jpeg-encoder` through its `ImageBuffer` trait straight from the mapped tensor: each row is handed over as full-resolution Y, Cb and Cr, chroma repeated across its subsampled block, and the encoder's sampling factor (2x2 for NV12, 2x1 for NV16 and YUYV) averages it back, so the file keeps the source's chroma without an intermediate image. Limited-range sources go through two 256-entry tables to full range. On Linux the V4L2 path opens an MJPEG `VideoEncoder` on the V4L2 engine for the source's geometry and quality and keeps it until they change; under `Auto` a host-memory source goes straight to the CPU, and any failure there (a format the device does not take) passes the image to the CPU.

### Video Module Map (`video/`)

| Module          | Purpose                                              |
|-----------------|------------------------------------------------------|
| `mod.rs`        | `VideoEncoder`, `EncoderConfig` and its H.264 profile, level and bitrate types, `FrameOptions`, `EncodedFrame`, the `EncoderBackend` seam; `VideoDecoder`, `DecoderConfig`, `OutputPool`, `StreamInfo`, `DecodeEvent`, `DecodedFrame` (returns its buffer on drop), the `DecoderBackend` seam |
| `h264.rs`       | Annex B framing: NAL unit types, SPS/PPS extraction, `AccessUnit` classification (IDR, parameter sets, trailing NAL units that belong to the previous access unit), `access_units()` splitting; Annex B to and from AVCC |
| `h264_syntax.rs` | SPS, PPS and slice header parsers, the reorder depth an SPS implies, and picture order count |
| `copy.rs`       | Plane geometry and strided copies of NV12, YUYV and packed pictures, shared by the V4L2, Media Foundation and VideoToolbox backends |
| `v4l2/mod.rs`   | Capability-based discovery of stateful M2M nodes (env override, then `/dev/video*`), `M2mDevice`, busy codec nodes reported as errors |
| `v4l2/media.rs` | Whether a video node is a codec, from the media controller graph of its device (`MEDIA_IOC_G_TOPOLOGY`) |
| `v4l2/encoder.rs` | `V4l2Encoder` (Linux + `v4l2` feature): format and control setup, DMA-BUF import of the source planes and crops, copy of other sources into a staging buffer of the device's layout, `create_source`, PTS mapping, header caching, `ENCODER_CMD` drain and stream reset |
| `v4l2/decoder.rs` | `V4l2Decoder` (Linux + `v4l2` feature): bitstream queue, `SOURCE_CHANGE` handling, CAPTURE pool by DMA-BUF import or export, NV12 or MM21 frame tensors over the padded buffers, one access unit in flight, `DECODER_CMD` drain and queue restart, reopen on reset |
| `mf/mod.rs`     | Media Foundation platform (Windows + `media-foundation` feature): `mfplat.dll` resolved at run time, COM apartment per thread, `MFStartup` hold, transform enumeration with the environment filter, media type helpers |
| `mf/transform.rs` | `Transform`: one synchronous or asynchronous MFT driven from the caller's thread (event polling, input credits, output sample allocation, stream-change renegotiation, drain and restart) |
| `mf/encoder.rs` | `MfEncoder`: output and input types with the profile and level fallbacks, `ICodecAPI` rate control, tight copy of the source into a sample, forced key frames, PTS by sample time, header caching |
| `mf/decoder.rs` | `MfDecoder`: NV12 output, layout from the output type (aperture, stride, colorimetry), pictures waiting in Media Foundation memory, copy into the D3D11 or host pool, pool growth for drain bursts |
| `vt/mod.rs`     | VideoToolbox platform (macOS and iOS, `videotoolbox` feature): the encoder list, `capabilities()`, the CoreVideo pixel format codes, `OSStatus` errors |
| `vt/ffi.rs`     | Declarations of the VideoToolbox, CoreMedia, CoreVideo, IOSurface and CoreFoundation calls and keys the backend uses; `CfOwned`, the owning CoreFoundation reference |
| `vt/color.rs`   | `Colorimetry` to and from CoreVideo colour attachments |
| `vt/encoder.rs` | `VtEncoder`: the two input routes, source colorimetry, session start and reset, `EncoderInfo`; `encoder/session.rs` has the compression session, its properties, the output callback and the in-flight frames, and `encoder/submit.rs` the submission thread |
| `vt/decoder.rs` | `VtDecoder`: access units to length-prefixed samples, the decompression session, the reorder queue by picture order count, the two pools |

## Key Design Decisions

### Native-Format Output

The decoder writes the image's native pixel format and configures the
destination tensor to match (`Tensor::configure_image(w, h, format)`), within
the tensor's existing allocation:

- **JPEG**, 3-component colour → the NV format matching the source's chroma
  sampling, so nothing is resampled: 4:2:0 → `Nv12`, 4:2:2 → `Nv16`, 4:4:4 →
  `Nv24` (Y plane + interleaved Cb/Cr in each case). Exotic subsamplings
  (4:1:1, 4:1:0, or Cb and Cr sampled differently from each other) are the only
  cases that resample, block-averaging down to `Nv12`.
- **JPEG**, 1-component → `Grey`.
- **PNG** → `Rgb` / `Rgba` / `Grey` per the source colorspace.

JPEG output is `u8` only — the NV formats and `Grey` are byte layouts — so a
non-`u8` destination is rejected with `CodecError::UnsupportedDtype`. The PNG
path supports the full set of tensor element types (see below).

No colour conversion, resize, or rotation happens here (unless the caller
opts into a fused output, below). Callers that need `Rgb`/`Rgba`/`Bgra`, a
resize, or EXIF orientation applied run `ImageProcessor::convert()` on the
native decode.

### Fused Decode Output (opt-in, pure CPU)

`ImageDecoder::set_output_format(Some(fmt))` requests a conversion **inside
the MCU write stage** of the **software** JPEG decoder, where the IDCT output
is still hot in cache — one CPU pass instead of decode-to-NV followed by a
full-image colour step. This is **not** a GPU hybrid path and is unrelated to
nvJPEG: whenever the resolved output differs from native, the V4L2 and nvJPEG
backends are bypassed so the CPU path can honour the preference.

`resolve_output_format()` honours the preference only where it is a pure win
and silently falls back to native otherwise, so callers can set it
unconditionally:

- **`Rgb`** — 4:4:4 colour JPEGs (every component at full resolution, so no
  chroma resampling is needed) and native 4:2:0 colour JPEGs (`mcu::is_native_420`:
  luma 2×2, both chroma 1×1 — the dominant real-world subsampling). For 4:4:4,
  standard 1×1 sampling converts each MCU through the `color.rs` YCbCr→RGB
  kernel as it is produced (no planar scratch); other 4:4:4 MCU sizes still
  convert a full MCU-row band via `write_rgb_rows`. The kernel is Q14 fixed
  point on the `SQRDMULH` rounding-doubling high-half multiply (baseline
  ASIMD, so the same kernel runs A53 → Apple Silicon), `vst3` interleaved
  stores, and a scalar path that reproduces the arithmetic bit-for-bit. For
  native 4:2:0, `write_rgb_rows_420` does a 2×2 **nearest-neighbour (box)**
  chroma upsample — not libjpeg's fancy/triangle filter — into two reused
  `McuScratch` rows, then calls the same `ycbcr_to_rgb_row` kernel (one
  upsample pass serves the 2 luma rows a chroma sample covers, since
  nearest-neighbour repeats it vertically too). Box upsampling is a
  deliberate speed tradeoff, measured at 44–50 dB PSNR / max pixel delta
  20–24 against PIL's fancy-upsampled reference on the COCO-family test
  fixtures (`examples/dump_rgb420.rs`) — comparable to the existing
  accurate-vs-`fast`-DCT accuracy cost (see BENCHMARKS.md). Other
  subsamplings (4:2:2, 4:1:1, ...) fall back to native NV output.
- **`Nv12`** — any colour JPEG. 4:2:0 passes through; 4:4:4 is 2×2
  box-averaged and 4:2:2 vertically averaged with NEON row kernels at the
  write stage.

Callers still run [`ImageProcessor::convert()`](../image) on the fused result
for model-input preprocessing (letterbox / resize / EXIF orientation / further
format work). With fused RGB that convert step is typically a pure resize —
the colour conversion already happened in the decode write stage. Measured
end-to-end (decode + 640×640 letterbox, COCO): ~1 ms/frame faster than NV24 +
convert on Cortex-A53, ~0.3–0.4 ms on A55/A76/A78AE. The fused RGB output
clears the destination's colorimetry; fused NV12 keeps JFIF BT.601 full-range
like any native NV output.

### EXIF Orientation Is Reported, Not Applied

`markers.rs` (JPEG APP1) and `zune-png` (`eXIf` chunk) surface the EXIF
orientation tag, which `exif.rs` maps to `(rotation_degrees, flip_horizontal)`
and returns in `ImageInfo`. The decoder **never** rotates or flips: it writes
the source's native, unrotated pixels and dimensions. The caller applies the
reported transform downstream (typically via the same `convert()` call that
does colour conversion and resize). This avoids a redundant in-place rotation
pass in the decode hot loop.

### One Engine Vocabulary, No CPU Video

The image and video families share `Codec` and `Engine`, so a caller can ask any codec object for an engine and get the same answer shape: success, `Unsupported(UnsupportedFeature::Codec)` when the engine cannot run the codec, or `NoDevice` when the engine is absent. Video runs only on platform engines (V4L2, Media Foundation, VideoToolbox): HAL carries no CPU video codec, so a codec the platform cannot run is an error rather than a slow fallback. A platform engine may use software of its own (Microsoft's H.264 encoder where the GPU has none), which `EncoderInfo::hardware` reports. Still images keep HAL's CPU decoder as an engine of their own (`Engine::Cpu`), last in `Auto`'s order.

Under `Auto` a hardware JPEG decoder passes an image it cannot take (a fused output format, a destination it cannot write) to the next engine; named explicitly, the same case is `Unsupported`. `EDGEFIRST_CODEC_ENGINE` is a list rather than a single engine so that one setting can steer video (`media-foundation`) without leaving JPEG with no engine (`media-foundation,cpu`).

Transfer is reported twice: `Capability::transfer` is the best case for an engine and device, known without a stream; `EncoderInfo::transfer` and `StreamInfo::transfer` are what the open stream does, which can depend on the source or pool (a host-memory pool, an encoder that holds frames).

An encoder's H.264 profile and level are requests, and `EncoderInfo::profile` and `EncoderInfo::level` report what the stream carries. At `new()` they are what the backend set: V4L2 reads its profile and level controls back, Media Foundation reports the pair its output type took, and VideoToolbox the profile and level of the session's profile-level constant. `VideoEncoder` replaces them with the latest SPS it returns in any access unit, the last one among the NAL units before the first slice. Neither is a reason to refuse a configuration. A profile asked for is tried first, then each lower profile from the highest down, then each higher profile from the lowest up (`H264Profile::candidates`, in the order Constrained Baseline, Baseline, Main, High), and the device default when none is taken; a profile left unset is High, else the device default. The V4L2 backend takes the first candidate its profile control's menu lists and holds once set, the Media Foundation backend the first output type the transform accepts (each candidate at its target level, then at the transform's default level), and the VideoToolbox backend the first profile-level constant the session accepts. The profile used is logged at debug level when it is not the one asked for. A level the device does not write is reported as the stream's level.

### Hardware Decode Tried Before CPU (Linux)

On Linux, `decode_jpeg_into` dispatches through a three-tier priority —
**nvJPEG → V4L2 → CPU**:

1. With the `nvjpeg` feature **and** `EDGEFIRST_ENABLE_NVJPEG` set (opt-in,
   off by default — see [nvJPEG GPU Backend](#nvjpeg-gpu-backend)), if a CUDA
   device + `libnvjpeg` are present **and** the destination is a CUDA-backed
   tensor (a PBO on Jetson), the nvJPEG GPU backend decodes interleaved RGB
   straight into the tensor's device pointer.
2. Otherwise, with the `v4l2` feature, the V4L2 hardware backend (native
   NV12/Grey/NV24) — see [V4L2 Hardware Backend](#v4l2-hardware-backend).
3. Otherwise the from-scratch CPU decoder.

Each tier returns `Ok(None)` (not applicable) or a `Fallback` error to cascade
to the next. On non-Linux targets, or with both features disabled, the seams
compile to nothing and the CPU decoder always runs.

### Standalone `ImageDecoder` Struct

The decoder is a standalone struct rather than being embedded in
`ImageProcessor` or stored in thread-local state. This gives callers explicit
ownership and composability — one decoder per pipeline stage, no hidden global
state. Its `JpegDecoderState` holds the reusable MCU scratch and (on Linux) the
lazily-probed nvJPEG and V4L2 backends — including nvJPEG's persistent
handle/state/stream — all amortised across frames.

```rust
let mut decoder = ImageDecoder::new();
// Scratch buffers and the hardware session amortize across calls
loop {
    let info = tensor.load_image(&mut decoder, &bytes)?;
}
```

### `ImageLoad` Extension Trait

The primary user-facing API is the `ImageLoad` trait, implemented for both
`Tensor<T>` (where `T: ImagePixel`) and `TensorDyn`. This keeps the tensor
types in `edgefirst-tensor` unaware of codec internals.

### `&[u8]` as the Hot Path

The decode pipeline takes `&[u8]` as input — the most common case (memory-
mapped files, network buffers, camera frames). `Read`-based wrappers buffer
into `ImageDecoder.input_buffer` before delegating to the `&[u8]` path.

### Strided Output

Decoders write row-by-row using the tensor's `effective_row_stride()`. This
supports tensors with GPU pitch alignment padding (e.g., 64-byte alignment
for Mali DMA-BUF import). The stride gap bytes are untouched.

```
Tensor buffer layout (1280×720 Grey, 64-byte aligned stride = 1280):
┌──────────────────────────────┬────┐
│ row 0: 1280×1 = 1280 bytes  │ 0  │  ← no padding (1280 % 64 == 0)
├──────────────────────────────┼────┤
│ row 1: 1280×1 = 1280 bytes  │ 0  │
├──────────────────────────────┼────┤
│ ...                          │    │
└──────────────────────────────┴────┘
```

For misaligned widths (e.g., 641 pixels Grey = 641 bytes, padded to 704):
```
┌────────────────────────┬──────────┐
│ row 0: 641 bytes       │ 63 pad   │  ← stride = 704
├────────────────────────┼──────────┤
│ row 1: 641 bytes       │ 63 pad   │
└────────────────────────┴──────────┘
```

### Works Best with `ImageProcessor::create_image()`

While `ImageLoad` works with any `Tensor<T>` or `TensorDyn`, optimal
performance requires tensors allocated by `ImageProcessor::create_image()`:

- **DMA-BUF backing**: zero-copy path to GPU for `convert()`, and the V4L2
  zero-copy decode path
- **PBO backing**: when GL is the active transfer path
- **GPU pitch alignment**: row stride padded for Mali DMA-BUF import
- **CPU access declaration**: decode targets are CPU-written — allocate them with `CpuAccess::Write` (the decode loop maps via `map_write()`, which selects a write-oriented mapping / dma-buf sync direction, and is the cheapest correct choice on every backend, including a Windows D3D11 texture written to a partial window). `ReadWrite` also works — the decode loop falls back to `map_mut()` only when `map_write()` reports `Error::PartialWriteRequiresReadWrite` (a `CpuAccess::ReadWrite`-declared D3D11 texture keeps a staging copy that a write-only partial window cannot publish through safely) — but otherwise declares reads the decoder never performs. A destination declared `Read` or `None` is refused before the CPU decoder runs, with `CodecError::Tensor(Error::CpuAccessDenied)` (`CodecError::cpu_access_denied()` finds it). When the V4L2 zero-copy decode is declined and the declaration refuses the scratch copy-out, the decode returns that refusal rather than falling back to the CPU decoder.

Free-standing `Tensor::new()` or `Tensor::image()` works but:
- Cannot produce PBO tensors (requires GL context)
- May not have GPU-aligned pitch (works, but `convert()` may use CPU path)
- Is never eligible for V4L2 zero-copy (which requires a DMA-backed tensor)

The decoded tensor is the **source** stage of the batched-preprocessing
pipeline: `convert()` then renders it (resize / letterbox / format) into a
tile of the batched `[N, …]` model input (packed `NHWC` or planar `NCHW`). A
decode target reused across frames (a source pool) re-imports correctly because
`configure_image()` invalidates its cached EGLImage entry — a stable
`BufferIdentity` with changed geometry must not return the previous frame's GPU
import. See
[project `ARCHITECTURE.md` § Batched Preprocessing](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md#batched-preprocessing).

### Tensor Dimensions After Decode

When a smaller image (e.g., 640×480) is decoded into a larger tensor
(e.g., 1920×1080), the decoder reconfigures the tensor's logical shape to the
decoded dimensions within the same physical allocation. `ImageInfo` reports the
decoded dimensions. Callers use `Crop` with `ImageProcessor::convert()` to
process the decoded region and apply any reported EXIF orientation:

```rust
let info = tensor.load_image(&mut decoder, &bytes)?;
let rot = Rotation::from_degrees_clockwise(info.rotation_degrees as usize);
let flip = if info.flip_horizontal { Flip::Horizontal } else { Flip::None };
// The decode reconfigured the tensor's logical shape to the decoded
// dimensions, so a whole-source crop covers exactly the decoded region.
processor.convert(&tensor, &mut dst, Some(ConvertOptions::new().rotation(rot).flip(flip)))?;
```

## Decode Pipeline

### JPEG Decode Flow

The custom baseline JPEG decoder processes images through these stages:

1. **Marker parsing** (`markers.rs`): parse SOF0, DQT, DHT, DRI, SOS, APP1
   segments. Quantisation tables are built from DQT; Huffman LUTs are taken
   from `JpegDecoderState`'s `HuffmanCache` when the DHT payload matches the
   previous frame (moved, not cloned), otherwise rebuilt. EXIF orientation is
   read and reported only.
2. **Native format + capacity** (`mod.rs`): derive the native format
   (`native_format()`: 1 component → `Grey`; 3 components → `Nv24`/`Nv16`/`Nv12`
   from the chroma-to-luma sampling ratio) and reconfigure the destination
   tensor via `configure_image()`, which errors with `InsufficientCapacity` if
   the image exceeds the tensor's allocation.
3. **Hardware attempt** (Linux + `v4l2`): try `V4l2Probe::try_decode()`. On
   success it returns the `ImageInfo`; on `Fallback` (no device / unsupported
   capture format / transient hardware failure) the CPU path below runs.
4. **MCU decode loop** (`mcu.rs`): for each MCU row:
   a. **Huffman decode** (`huffman.rs`): tier-sized lookahead LUT decodes DC/AC
      coefficients into a quantised `i16[64]` block (libjpeg-turbo `JCOEF`
      model — the entropy loop is multiply-free).
   b. **IDCT** (`idct/`): two-pass Loeffler 8×8 IDCT with a DC-only fast path
      dequantises on load and converts frequency coefficients → spatial
      component samples.
   c. **Write** (`mcu.rs`): `write_grey_rows` copies the luma plane for
      `Grey`; `write_nv12_rows` writes the Y plane and the interleaved Cb/Cr
      plane, downsampling chroma to 4:2:0 via `avg_block` (passthrough for an
      already-4:2:0 source, block-average for 4:2:2 / 4:4:4 / 4:4:0). Standard
      4:4:4 (1×1 sampling) writes NV24 UV per MCU (`write_nv24_uv_block`) so
      chroma never lands in the planar scratch. With fused `Rgb` on that same
      1×1 path, `ycbcr_to_rgb_blocks` converts paired 8×8 MCUs through
      `color.rs` (16-pixel `vst3q_u8` NEON, one dispatch per pair) instead of
      a second full-row pass. Other fused RGB on a 4:4:4-equivalent source
      still uses `write_rgb_rows`; fused RGB on a native 4:2:0 source uses
      `write_rgb_rows_420` (box chroma upsample, see [Fused Decode
      Output](#fused-decode-output-opt-in-pure-cpu)). All write at the
      tensor's `effective_row_stride()`.
5. **Return** `ImageInfo` with decoded dimensions, native format, row stride,
   and the reported EXIF orientation.

**Untrusted input.** Everything above runs on attacker-controlled bytes, so
three places take deliberate care:

- **DHT counts** (`huffman.rs`) are checked against Kraft's inequality before
  the lookahead table is filled. The fill indexes by code value shifted up to
  the table width, so an oversubscribed level — three 1-bit codes, say — walks
  off the end of the allocation; the segment is rejected instead.
- **A truncated scan** (`bitstream.rs`, `mcu.rs`) cannot be caught block by
  block: the buffer zero-pads past end-of-data, and zero is both a valid DC
  code and a valid EOB, so a scan that simply stops decodes as well-formed
  empty blocks. `BitStream::overran()` records that a consumer was handed bits
  the file never held, and the scan loop turns that into `InvalidData`.
- **Coefficient × quantiser** can overflow the 16-bit lanes the IDCT kernels
  dequantise into (JPEG syntax allows 1023 × 255). Every kernel including the
  scalar reference absorbs that as defined wrapping/saturating arithmetic —
  see `IdctFn` for what is and is not guaranteed about the resulting pixels.

**Key optimisations:**
- `JpegDecoderState` persists across frames — `McuScratch` buffers grow to the
  high-water mark and are reused. Huffman LUTs live in `HuffmanCache` and are
  moved into the parse result for the decode, then restored: when the DHT
  payload is unchanged (typical of a camera stream), the second frame onwards
  allocates nothing for table construction. After the first decode at a given
  resolution, the JPEG decoder performs zero heap allocations (per-scan Huffman
  table pointers and DC predictors live in fixed-size stack arrays).
- Combined **fast-AC LUT** (stb_image model): where a Huffman code *and* its
  magnitude bits both fit in the tier's lookahead window, a single table hit
  yields the sign-extended coefficient, zero-run, and total bits to consume —
  one peek + one consume per coefficient on the fast path, for DC and AC
  alike. Size-0 symbols are baked in rather than treated as misses: DC size 0
  (predictor unchanged) is a plain value-0 hit, ZRL is a run-15/value-0 hit
  (the written zero lands in a slot the clear discipline already guarantees is
  zero), and **EOB carries a run-0xFF sentinel** that pushes `k` past 63 so the
  block decoder's existing bounds branch resolves end-of-block — the common
  block exit costs no extra hot-path compare and never touches the two-step
  LUT. Only long codes (> `fast_bits`) still fall back.
- **Paired-coefficient probe** (`HuffmanTable::pair_ac`, `NeonTier::High`
  only): decodes up to two coefficients per table hit when both fit the
  lookahead window (~54% of COCO AC coefficients at 10 bits). Singles bake as
  phantom pairs (value-0 second write into the next undecoded slot, `k`
  advanced by `(val2 != 0)` — branchless) so the probe keeps the single
  table's ~94% hit rate. A pair whose first coefficient lands on zigzag 63
  rewinds to a single via the `fast_ac` probe: the entry's second symbol was
  built from the next block's bits. Per-tier because in-order A53/A55 retire
  the phantom overhead with no OoO slack to hide it (measured −1-3%), while
  the A76 gains ~2.7%; the instantiation is selected once per decode as a fn
  pointer — keeping a second live call site in the MCU loop costs ~7% on the
  A53.
- **Register-resident bit cursor** (`BitCursor`): the block decoder copies the `BitStream` state into a function-local cursor and commits it back on every exit. `&mut BitStream` is caller-visible memory, so through it `avail` is written back to the struct on every decoded coefficient; the cursor keeps the whole bit buffer in registers (libjpeg-turbo `BITREAD_LOAD_STATE`/`SAVE_STATE` discipline). `decode_block` is `#[inline(never)]` to keep its register-allocation problem out of the MCU loop's already-spilling frame — inlined, it costs ~20% of A53 decode time (7.68 → 9.23 ms p50 on imx8mp COCO).
- **Entropy-derived IDCT sparsity** (`BlockInfo::last_k`): the highest zigzag
  index written is a free by-product of the scan order, and because zigzag
  fills the top-left corner first, a small `last_k` proves whole regions zero.
  The NEON kernel picks a tier from it without re-deriving sparsity from the
  coefficient vectors (`last_k ≤ 1` DC-broadcast left half, `≤ 9` sparse
  butterfly, `≤ 13` full-left/zero-right, else the value-detection kernel),
  loading only the rows that participate — 64-bit `vld1_s16` loads on the
  proven-sparse tiers, which matches the Cortex-A53's 64-bit load path. The
  de-zigzag table is padded (`ZIGZAG_EXT[320]`) so the natural-index load can
  issue before the bounds branch instead of address-stalling the coefficient
  store.
- Runtime **`NeonTier`** / **`IntelTier`** (`cpu.rs`): one binary picks Huffman
  lookahead width, entropy prefetch distance, and SIMD kernels per
  micro-architecture / ISA. AArch64 uses HWCAP `dotprod`/`i8mm` plus a Linux
  sysfs MIDR probe that promotes big out-of-order cores (A76/A78AE/X1…) that
  HWCAP alone cannot distinguish from the A55. x86_64 probes `avx2` >
  `sse4.1` > `sse2`. Override with `EDGEFIRST_CODEC_FORCE_NEON=…` or
  `EDGEFIRST_CODEC_FORCE_INTEL=scalar|sse2|sse41|avx2` for A/B.
- Dequantisation lives inside the IDCT kernels (turbo `JCOEF` model): the
  entropy decoder emits raw quantised `i16` coefficients (128-byte block clear,
  no per-coefficient multiply) and the SIMD kernels dequantise 8 lanes at a
  time on load.
- DC-only IDCT fast path: when all 63 AC coefficients are zero, the IDCT reduces
  to a constant fill (single multiply + shift). The NEON 8×8 kernel further
  special-cases each 4×8 half whose rows 1–7 are zero (turbo islow case 2).
- On AArch64 the MCU loop binds the NEON IDCT as a fn-item (direct `bl` per
  block) rather than an `IdctFn` pointer; other ISAs still select a pointer
  once at decode start.

### NV Output Path

For a colour JPEG the decoder produces a semi-planar NV format directly,
skipping any YCbCr→RGB conversion:

- The Y plane is copied from the IDCT luma output at the tensor's row stride
  (or written directly during IDCT for full MCU-row bands).
- The Cb/Cr components are interleaved pair-wise into the UV plane that follows
  the Y plane, at the source's own chroma resolution. Standard 4:4:4 (1×1)
  interleaves each 8×8 chroma block as it is produced (`write_nv24_uv_block`);
  4:2:2 and non-1×1 4:4:4 still gather a planar MCU-row band then `vst2`
  a full row. `avg_block` downsamples first only for the exotic subsamplings
  that have no matching NV format.

These NV formats are the codec's only colour output. The chroma carries the
source's JFIF (BT.601 full-range) colorimetry; mapping that to RGB is the
downstream `convert()` step's responsibility, not the codec's.

### Chroma Subsampling Support

The Cb/Cr components are decoded at their native sampling and downsampled to
4:2:0 when written into `Nv12`:

| Source sampling | Description              | Native output            |
|-----------------|--------------------------|--------------------------|
| 4:2:0           | Horizontal + vertical 2× | `Nv12` (passthrough, no resample) |
| 4:2:2           | Horizontal 2×            | `Nv16` (passthrough, no resample) |
| 4:4:4           | No subsampling           | `Nv24` (passthrough, no resample) |
| 4:4:0, 4:1:1, 4:1:0, mismatched Cb/Cr | Everything else | `Nv12` via `avg_block` block-average |
| Greyscale       | Single component         | No chroma (`Grey` output) |

The passthrough rows are the point: `native_format()` reads the chroma-to-luma
sampling ratio and picks the NV format that already matches, so the common
cases never touch `avg_block` at all. It runs only for the last row, where no
NV format fits the source.

### IDCT and Write-Path SIMD Kernels

SIMD is used for IDCT, fused YCbCr→RGB (`color.rs`), UV interleave, and chroma
downsample (`mcu.rs`). Native NV output still skips RGB for the usual decode
path; fused RGB and exotic NV12 averaging take the color/downsample kernels.

**NEON (AArch64)** — gated by `NeonTier` +
`std::arch::is_aarch64_feature_detected!("neon")`:

| Kernel   | Strategy                                          | Throughput              |
|----------|---------------------------------------------------|-------------------------|
| **IDCT** | 16-bit coefficients end-to-end (libjpeg-turbo `jidctint-neon` model): 8-lane `vmulq_s16` dequant, Loeffler butterfly via `vmull_s16`/`vmlal_s16` 16×16→32 multiplies, `vrshrn` descale, register-resident `int16x8` workspace (no memory round-trip), `trn`-based 16-bit and 8-bit 8×8 transposes. Sparse shortcuts skip the butterfly for all-zero bottom rows (pass 1) and all-zero right columns (both passes); a further per-half DC-only path (rows 1–7 of a 4×8 half all zero) broadcasts `saturate(dequant(row0) << PASS1_BITS)`, matching turbo's islow special case 2 — the remaining in-order gap after whole-block DC-only is taken in the MCU loop. DC-only fills 8 bytes via `vdup`/`vst1` | 8 columns per pass-1 sweep, 8 rows per pass-2 sweep |

The butterfly constants are held in two `int16x8` registers and addressed by
lane (`vmull_laneq_s16`), not splatted per multiply: the butterfly is inlined
four times, so `vdup_n_s16(FIX_x)` at each use site costs 64 `dup`s per block.
The `black_box` on the constant pointers in `idct_8x8_neon_inner` is what makes
that stick — see the comment there.
| **Color / UV** | Q14 `SQRDMULH` YCbCr→RGB; `vst2` UV interleave; NEON 2×2 / 1×2 chroma downsample | 8–16 samples/iter |

**x86-64** — gated by `IntelTier` (`EDGEFIRST_CODEC_FORCE_INTEL` for A/B):

| Kernel   | Tier   | Strategy                                          | Throughput              |
|----------|--------|---------------------------------------------------|-------------------------|
| **IDCT** | SSE2 / SSE4.1 / AVX2 | 16-bit-lane `islow` Loeffler: `pmullw` dequant folded into the load, every butterfly term a `pmaddwd` | whole 8-wide row per register |
| **Color** | SSE4.1 / AVX2 | Bit-exact Q14 `qrdmulh` matching the scalar/NEON model | 16 pixels/iter |
| **UV** | SSE2+ | Unpack interleave; SSE2 2×2 / 1×2 truncating downsample | 8–16 samples/iter |

All three x86 tiers share one IDCT kernel. In 16-bit lanes a 128-bit register
already holds a full row of eight coefficients, and `pmaddwd` needs only SSE2,
so SSE4.1 has nothing to add and a 256-bit *single-block* kernel would only buy
lane-crossing shuffles; AVX2 gets the same code VEX-encoded. Genuine 256-bit
width would require processing two blocks side by side. The constant pairs are
an exact integer regrouping of the scalar butterfly, so all tiers are bit-exact
with `idct/scalar.rs`.

### PNG Decode Flow

1. Parse PNG headers via `zune-png` → dimensions, colorspace, bit depth, and the
   `eXIf` orientation tag (reported only).
2. Map the colorspace to the native `PixelFormat` (Luma/LumaA → `Grey`, RGB →
   `Rgb`, RGBA → `Rgba`) and reconfigure the tensor via `configure_image()`.
3. Choose a decode strategy based on the target type and source bit depth:
   - **u8/i8 targets**: `decode_into` the decoder's `png_scratch` — fast u8 path with optional XOR for i8 and LumaA→Grey alpha stripping.
   - **u16/i16/f32 targets**: `decode_into` `png_scratch` at the PNG's bit depth in native byte order, preserving native 16-bit data from 16-bit PNGs.
4. Row-copy from decoded data → tensor buffer at stride offsets, with pixel-type
   conversion via `from_u8()` / `from_u16()` per source depth.
5. Return `ImageInfo` with decoded dimensions and reported EXIF orientation.

### Format Auto-Detection

The decoder inspects magic bytes:
- `FF D8 FF` → JPEG
- `89 50 4E 47` → PNG
- Otherwise → `CodecError::InvalidData`

## V4L2 Hardware Backend

On Linux, the `v4l2` feature (default-on) adds a mem2mem hardware JPEG-decode
backend in `jpeg/v4l2/`. It drives any device that exposes a JPEG decoder
through the standard V4L2 M2M API; the lead target is i.MX `mxc-jpeg`
(`/dev/video11`) but nothing about the node, driver, or output format is
hardcoded.

### Discovery (capability-based, portable)

`V4l2Probe` is probed lazily on the first JPEG decode and at most once per
`ImageDecoder`. `device.rs`:

1. Honours `EDGEFIRST_DISABLE_V4L2=1` (skip → CPU) and
   `EDGEFIRST_CODEC_V4L2_DEVICE=<path>` (probe only that node); otherwise
   enumerates `/dev/video*` in numeric order and keeps the streaming M2M nodes.
2. `VIDIOC_QUERYCAP` (honouring `V4L2_CAP_DEVICE_CAPS`) requires
   `V4L2_CAP_STREAMING` and an M2M capability; the node is opened
   non-blocking. (Single-planar-only M2M devices currently fall back to CPU.)
3. `VIDIOC_ENUM_FMT` on the OUTPUT (coded) queue must advertise
   `V4L2_PIX_FMT_JPEG` — this, not the device name, is the "is this a JPEG
   decoder" test. Nodes without JPEG are skipped (so camera, HEVC/H264, and
   ISI-M2M nodes on the same board are correctly rejected).

### Persistent streaming session (DMABUF-only CAPTURE)

The CAPTURE queue always uses `V4L2_MEMORY_DMABUF`, where `REQBUFS` is
allocation-free vb2 bookkeeping (measured 5-8 µs on i.MX95) — the buffers are
ours, imported at `QBUF` time. The OUTPUT (coded) buffer is one MMAP buffer
allocated once with headroom (`OUT_SIZE_FLOOR`, 2 MiB) that survives geometry
changes. Hardware decode therefore requires DMA buffer allocation (dma_heap),
in line with the HAL's DMABUF-centric design; platforms without it fail fast
to the CPU decoder. There is no cheap MMAP alternative: `S_FMT` returns
`EBUSY` while MMAP buffers exist on a queue, so an MMAP CAPTURE would re-pay a
~110 ms kernel buffer reallocation on every geometry change.

`decode()` picks one of three tiers per frame:

- **reuse** — same geometry, native format, and (for zero-copy) destination
  pitch: stage the JPEG, `QBUF`, done.
- **reconfigure** — geometry changed: `STREAMOFF(CAPTURE)` → `REQBUFS(0)` →
  stage + `QBUF` the JPEG (OUTPUT keeps streaming) → `SOURCE_CHANGE` wait →
  `G_FMT` (with a stale-geometry guard) → renegotiate → `REQBUFS(1, DMABUF)`
  → `STREAMON`. ~1 ms of ioctls; any failure recovers with a full rebuild.
  It needs a device that reports the new geometry before a CAPTURE buffer is
  queued. MediaTek's `mtk-jpeg` parses a JPEG on a streaming session only
  once a CAPTURE buffer is queued, so its geometry changes rebuild; a device
  that sends no `SOURCE_CHANGE` within the wait is treated the same way from
  then on. A JPEG the device returns flagged as an error instead of
  reporting its geometry (`mtk-jpeg` refuses sampling factors other than
  2x2/1x1/1x1 and 2x1/1x1/1x1) is passed on at once.
- **rebuild** — first frame, OUTPUT overflow, or recovery: full teardown and
  setup of both queues.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/335 -->
Per-image lifecycle: stage the JPEG into the OUTPUT buffer (see metadata
stripping below) → bounded `DQEVENT` drain after `SOURCE_CHANGE` (an unbounded
drain hangs — capped at `MAX_EVENTS`) → `G_FMT(CAPTURE)` for the driver-chosen
format and MCU-rounded dimensions → queue the CAPTURE dmabuf → poll/`DQBUF` →
copy out if needed (cropped to the logical image) → recycle the OUTPUT buffer.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/328 -->
### JPEG staging strips metadata segments

The i.MX `mxc-jpeg` bitstream parser does not skip APPn payloads by their
length field: an APP13 (Photoshop IRB) carrying an embedded thumbnail JPEG
(nested SOI/SOF/SOS markers) wedges the hardware until the decode timeout.
`stage_jpeg()` drops APP1–APP13/APP15 and COM segments during the
OUTPUT-buffer copy that happens anyway, keeping JFIF APP0 and Adobe APP14
(whose transform flag changes component-colour interpretation). A stream that
doesn't parse as plain marker segments is staged verbatim.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/390 -->
### Greyscale JPEGs on mtk-jpeg

MediaTek's `mtk-jpeg` lists no greyscale CAPTURE format, and after it parses a greyscale (one-component) JPEG its `G_FMT(CAPTURE)` dereferences NULL in the kernel, which leaves the device unusable until a power cycle. `probe_node()` records the driver, and `try_decode()` passes a greyscale JPEG on before anything reaches the device: `Engine::Auto` decodes it on the CPU and `Engine::V4l2` returns `Unsupported`.

### Capture targets

`format.rs::classify()` maps the driver's CAPTURE FourCC to a `CapKind`
(`NV12`/`NV12M` → `Nv12`, `GREY` → `Grey`, `YUV24` → 4:4:4-packed,
`YUV420`/`YUV420M` → planar 4:2:0, `YUV422P`/`YUV422M` → planar 4:2:2). A
multi-plane CAPTURE is renegotiated to contiguous `NV12` via `S_FMT` — the
driver's *default* `NV12M` 2-plane layout does **not** compose into one
buffer. A driver that keeps a three-plane planar format (`mtk-jpeg` offers
only `YUV420M` and `YUV422M`) decodes into one scratch buffer per plane. Two
decode targets, tried in order:

- **Zero-copy (`CaptureTarget::DstDma`):** when the destination is a DMA
  tensor with MCU(16)-aligned dimensions and the driver accepts a single-plane
  contiguous CAPTURE (`V4L2_PIX_FMT_NV12`/`GREY`) at the tensor pitch, the
  tensor's dmabuf fd is imported as the CAPTURE buffer and the hardware
  decodes straight in — no copy.
- **Scratch (`CaptureTarget::Scratch`):** the hardware decodes into
  persistent codec-owned DMA scratch buffers, one per CAPTURE plane (each
  grown geometrically to its high-water mark, kept across stream resets),
  then the planes are copied out cropped: `Nv12`/`Grey` row copies, the
  NEON-accelerated YUV24→NV24 deinterleave for 4:4:4 JPEGs
  (`vld3q`/`vst2q`, 16 px/iteration), or Cb and Cr of a planar format
  interleaved into `Nv12` (4:2:0) or `Nv16` (4:2:2). A planar capture whose
  format is not the one asked for (`mtk-jpeg` decodes a 4:4:4 JPEG to
  `YUV422M`) is passed on before the decode.

A 4:4:4 JPEG requested as `Nv12` (and only then) attempts an `S_FMT(NV12)`
negotiation so the hardware downconverts; an `Nv24` request keeps the
driver's YUV3 and deinterleaves, preserving chroma resolution and the
native-format contract with the CPU decoder.

### Fallback & recovery

`try_decode()` returns `Ok(Some(info))` on a hardware decode, `Ok(None)` when no
device is available, or `Err(V4l2Decode::Fallback(reason))` on a transient
failure (the device is reset and the caller transparently runs the CPU decoder
on the same tensor). `Fatal` is reserved for deterministic input errors. After
`MAX_CONSECUTIVE_FAILURES` (8) the device is demoted to CPU for the rest of the
session (circuit breaker).

### ABI note

The UAPI structs must match the kernel's `sizeof`: a wrong size yields the wrong ioctl request number → `ENOTTY` → a silent CPU fallback that makes parity tests pass trivially. `edgefirst-v4l2` checks every struct's size and union offsets at compile time against values generated from the kernel headers on x86_64 and aarch64, and tests each ioctl request number against `videodev2.h`. On-target `strace` remains the end-to-end check of the ioctl sequence — see `TESTING.md`.

## Video Encoder (`video`)

`video::VideoEncoder` is a thin front over an internal `EncoderBackend` trait, with a V4L2 backend on Linux, a Media Foundation backend on Windows (see [Media Foundation backend](#media-foundation-backend-windows)) and a VideoToolbox backend on macOS and iOS (see [VideoToolbox backend](#videotoolbox-backend-macos-and-ios)). The Linux backend (`video/v4l2/encoder.rs`) drives a V4L2 stateful encoder (`dev-encoder.rst`) through `edgefirst-v4l2`.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/329 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/331 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/333 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/374 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/375 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/376 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/377 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/387 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/404 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/405 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/406 -->
- **Discovery is by capability.** Any streaming M2M node whose CAPTURE queue
  lists H.264 and whose OUTPUT queue lists the input format qualifies. Names are
  never used to find a device: `vsi_v4l2` on the i.MX 8M Plus leaves its sysfs
  name empty.
- **Driver quirks.** Behaviour a driver's V4L2 interface does not report is
  keyed by the `VIDIOC_QUERYCAP` driver name (`v4l2::Quirks`). The Synaptics
  SL1680 VPU has five: `berlin-h1-venc` and `syna-v4g-vdec` list
  `V4L2_MEMORY_DMABUF` but take only DMA-BUFs registered with the vendor's
  buffer manager, `/dev/berlin-bm` (see below); `berlin-h1-venc`
  applies no control while streaming, `V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME`
  included; it faults in the kernel when a second stream on one open file
  stops; it encodes the Baseline profile whatever
  `V4L2_CID_MPEG_VIDEO_H264_PROFILE` selects, at a level of its own, so a Main
  or High request writes Baseline, and `EncoderInfo` reports no
  profile or level until the stream's first SPS; and its `MMAP` CAPTURE buffers come with dirty
  CPU cache lines, which the encoder drops with a read-write
  `DMA_BUF_IOCTL_SYNC` on each buffer's export before first queueing it.
  MediaTek's `mtk-vcodec-enc` built outside the kernel tree, on the Genio
  700 (MT8390), has four, and is told apart from the in-tree driver of the
  same name by a card beginning `platform:`: with an OUTPUT frame interval
  set before `STREAMON` it encodes a profile and level of its own, so the
  encoder sets the interval after `STREAMON`; without an interval set before
  `STREAMON` it writes a VUI `num_units_in_tick` of zero, so the encoder
  writes the configured frame rate into each SPS it returns; it writes at least the level
  its picture size in macroblocks calls for, so the encoder raises a level
  below that floor, asked for or chosen, to the floor and sets it, so the
  level `EncoderInfo` reports from `new()` is the one the stream carries; and it reads OUTPUT rows at the format width
  whatever `bytesperline` it accepts, so a source with padded rows sets an
  OUTPUT format as wide as the row and an `S_SELECTION` crop to the
  configured size, and is copied where the device refuses either.
- **The CAPTURE `sizeimage` is one 4:2:0 picture,** rounded up to a page and
  at least 64 KiB, which the device may adjust.
- **Configuration happens at `new()`** (coded format, size check by `TRY_FMT`,
  frame interval, controls); **buffers wait for the first frame**, whose row
  stride is asked for as the OUTPUT `bytesperline`. The format the device sets
  in reply (`bytesperline` per plane, the format height and `sizeimage`) is the
  layout it reads every source of the stream in. The format may round the
  size up to whole macroblocks (`berlin-h1-venc` sets 1920x1088 for
  1920x1080); each SPS the device emits must then crop to the configured
  size, or `encode()` returns `InvalidConfig`.
- **NV12 uses `NV12M` (two V4L2 planes) where offered.** Each plane is a
  DMA-BUF with its own `data_offset`, so a crop moves the luma and chroma start
  independently, and a chroma plane in its own allocation works. The one-plane
  `NV12` layout places chroma `bytesperline × height` after the luma start,
  with the height of the format the device set, so it takes a crop in place
  only when the source's planes happen to be that far apart.
- **A source the device cannot read in place is copied.** The source is
  imported when it is a DMA-BUF whose row strides, plane gap and buffer sizes
  match the device's layout. Anything else (another stride, a tight NV12 image
  on a device that pads its rows, a crop the layout cannot express, host
  memory) is copied on the CPU into a staging DMA-BUF of the device's layout,
  allocated on first use and reused. The last row of each plane is repeated
  down to the format height. The copy is logged at info the first time for a
  source shape and at debug after that, and `EncoderInfo::transfer` reports
  `CpuCopy` while sources are copied. `VideoEncoder::create_source` allocates
  a source in the device's layout, which is always imported. `msm_vidc` on the
  IQ-9075 needs this: it sets `bytesperline` to the width rounded up to 128
  bytes and the format height to the height rounded up to 32 rows, whatever
  the source has. The codec crate cannot use `edgefirst-image` for the copy
  (that crate depends on this one), so it runs on the CPU.
- **Registered buffers on the SL1680.** `v4l2::buffer_manager` opens `/dev/berlin-bm` for a decoder given a provided pool, and `/dev/berlin-bm` with `/dev/dma_heap/CMA-CUST-reserved` for an encoder whose quirks need registration. `BM_IOC_ALLOC_PT` registers a DMA-BUF from a cust heap (`CMA-CUST-reserved`, `system_cust`, `system-cust-uncached`) for as long as the DMA-BUF lives; registering it again does nothing, and any other DMA-BUF is `EBADF`. The VPU fetches the registration when it attaches the buffer, whichever process registered it. `berlin-h1-venc` also needs contiguous memory: it reads in place only a source whose every DMA-BUF the fdinfo `exp_name` names `CMA-CUST-reserved` and that registers, and `create_source` allocates there and registers. With both open the OUTPUT queue is DMABUF, and any other source is copied into registered `CMA-CUST-reserved` staging buffers, one per V4L2 plane, reused for every copied source; `encode()` returns once the device has read it. Every source is queued in OUTPUT buffer 0: the firmware refuses a DMA-BUF in a slot other than the one it was first queued in. Without either the OUTPUT queue is MMAP, mapped once per stream, and every source is copied into it; `EncoderInfo::transfer` reports `CpuCopy` from the start. The first failure to open either node is logged at info.
- **Busy codec nodes are errors.** A node that fails to open with `ENOMEM`,
  `EBUSY` or `EAGAIN` (`msm_vidc` refuses a session past its limit with
  `ENOMEM`) is kept as a candidate when the media controller of its device
  names it a codec: its interface links to an entity, or one data-linked to
  it, of function `MEDIA_ENT_F_PROC_VIDEO_ENCODER` or `_DECODER`, as
  `v4l2_m2m_register_media_controller` builds the graph. The graph is read
  from `/dev/mediaN` without opening the node. When no other node opens,
  `VideoEncoder::new` and `VideoDecoder::new` return that
  `CodecError::Device` rather than `NoDevice`. A busy node on a device
  without a media controller (a camera, `vsi_v4l2`, Wave6) is skipped, so a
  board without a free codec still reports `NoDevice`.
- **`encode()` waits until the device has read the source** (its OUTPUT buffer
  is dequeued), because it only borrows the tensor; then it waits briefly for
  the access unit so latency stays at one frame.
- **PTS.** vb2 stores timestamps as nanoseconds but hands them back as a
  `timeval`, so only microseconds survive. Each source is tagged with a
  sequence number as its timestamp and the caller's `u64` PTS is looked up when
  the access unit returns.
- **Headers.** `HEADER_MODE` is set to join headers with the first frame where
  the device has it. Header repeat uses `REPEAT_SEQ_HEADER` (`vsi_v4l2`) or
  `PREPEND_SPSPPS_TO_IDR` (Wave6), whichever exists. `vsi_v4l2` repeats them
  only at GOP starts, and a device with neither control (`berlin-h1-venc`)
  emits them only with the first IDR of a stream, so the backend keeps the
  last SPS/PPS it saw and prepends them to any IDR without them. Picture-less buffers are folded into the right
  access unit by NAL type (§7.4.1.2.3): parameter sets, SEI and delimiters into
  the next, end of sequence/stream and filler into the previous (`vsi_v4l2`
  sends an end-of-sequence buffer when drained).
- **Drain.** `flush()` sends `V4L2_ENC_CMD_STOP` and collects until a buffer
  carries `V4L2_BUF_FLAG_LAST` or `DQBUF` returns `EPIPE`. Drivers differ on how
  a drained encoder resumes (Wave6 ignores `V4L2_ENC_CMD_START`), so the
  backend tears the queues down and the next frame starts a new stream, which
  also opens it with an IDR.
- **Forced key frames** set `V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME` before the
  source is queued. On a device that applies no control while streaming the
  backend drains instead, keeping the drained access units for the caller,
  and the forced frame opens a new stream.
- **Teardown frees the buffers.** A reset, a drop and a failed start stop both
  queues and free their buffers with `VIDIOC_REQBUFS(0)` before the device is
  closed. `msm_vidc` on the IQ-9075 keeps an encoder session whose file is
  closed with buffers still allocated, and refuses new sessions past 32. On a
  device that streams once per open file (`berlin-h1-venc`) the node is
  opened and configured again before each new stream.

## Video Decoder

`video::VideoDecoder` fronts an internal `DecoderBackend` trait in the same way. The V4L2 backend (`video/v4l2/decoder.rs`) drives a stateful decoder (`dev-decoder.rst`).

- **CAPTURE formats.** The backend takes the first the device writes of `NV12` (one buffer), `NV12M` (luma and chroma in two buffers) and `MM21`, MediaTek's tiled NV12 in two buffers; `capabilities()` lists what each decoder can write. `NV12M` frames are `Nv12` tensors and `MM21` frames `Mm21` tensors, both built with `from_planes`. A device that writes two buffers needs two-plane tensors in an `OutputPool::Provided`. An `MM21` frame whose visible rectangle does not start at the origin is refused, since a tile has no row-major offset.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/403 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/334 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/374 -->
- **Resolution changes.** The driver reports `V4L2_EVENT_SOURCE_CHANGE` and flags the last CAPTURE buffer of the old format with `V4L2_BUF_FLAG_LAST`. Drivers deliver the two in either order, or in the same wake-up (`msm_vidc` on the IQ-9075), so the backend reads pending events before it dequeues pictures and again when it dequeues the last buffer. A change that arrives after the last buffer is applied at once. MediaTek's `mtk-vcodec-dec` flags no buffer last: it returns every picture of the old format before the event, so the backend dequeues what is ready and applies the change on the event. Only then is the CAPTURE queue freed and set up for the new format.
- **Held frames.** A frame of the old format keeps its buffer. A provided buffer that a held frame still shows is left out of the new queue until that frame drops.
- **Pools on a device that takes only registered DMA-BUFs.** On `syna-v4g-vdec` an allocated pool is exported from MMAP CAPTURE buffers (`VIDIOC_EXPBUF`) without trying an import first. Every DMA-BUF of a provided pool is registered with `/dev/berlin-bm` at `new()`, before anything is queued; when the node cannot be opened or a buffer does not register (one not from a cust heap), the pool is `Unsupported(DmaBufImport)`.
- **Coded size.** `StreamInfo::coded_width`/`coded_height` come from the SPS whose cropped size is the visible size, since some drivers (`syna-v4g-vdec`) set the CAPTURE format to the visible size; the CAPTURE format is used when no SPS matches.

## MJPEG

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/407 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/408 -->
MJPEG reuses the H.264 backends where the platform's model fits. On V4L2 the stateful encoder takes a JPEG CAPTURE format (`V4L2_PIX_FMT_JPEG`, else `MJPEG`): the H.264 controls and access-unit parsing are skipped, `V4L2_CID_JPEG_COMPRESSION_QUALITY` is set, and every CAPTURE buffer is one key-frame picture. MediaTek's `mtk-jpeg-enc` ends a drain with an empty buffer flagged last whose `bytesused` is its whole length and which holds the data and timestamp it last held, so on that device a last buffer whose timestamp matches no source still in flight carries no picture. It also runs no job on an open file after a drain, whatever `V4L2_ENC_CMD_START` or streaming both queues off and on again, so the encoder opens the device again for each stream after the first there. Decoding goes through `video::v4l2::mjpeg`, a thin `DecoderBackend` over the image path's V4L2 JPEG decoder (`ImageDecoder` on `Engine::V4l2`) that decodes each picture into a pool tensor and returns it at once; a size or format change rebuilds an allocated pool. On Media Foundation the decoder takes `MFVideoFormat_MJPG`, hardware transforms first (NVIDIA's MJPEG decoder is D3D11-aware, so its pictures take the same GPU copy as DXVA H.264). MJPEG decoders need a frame size on the input type, so the decoder opens with a placeholder size and, when a picture of another size arrives, drains and sets the picture's size (`Transform::change_input_type`). Windows has no MJPEG encoder transform, so MJPEG encoding is `Unsupported` there.

## Media Foundation backend (Windows)

`video/mf/` implements `EncoderBackend` and `DecoderBackend`, the traits the V4L2 backend implements, with the Media Foundation H.264 transforms.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/322 -->
- **Loading.** `mfplat.dll` is opened from System32 at run time and its six
  flat functions resolved, so the crate has no load-time Media Foundation
  import (checked with `dumpbin /imports`). Windows N without the Media Feature
  Pack loads it and reports `NoDevice`. COM interfaces come from the `windows`
  crate, at the version the tensor crate uses.
- **Threads.** Every call runs on the caller's thread, joined to the COM MTA once per thread. Hardware encoders are asynchronous MFTs: their `METransformNeedInput`/`METransformHaveOutput` events are polled with `MF_EVENT_FLAG_NO_WAIT` rather than delivered to callbacks, so no D3D11 readback or upload runs on a Media Foundation work queue. After a drain an asynchronous MFT asks for input again only after `MFT_MESSAGE_NOTIFY_START_OF_STREAM`.
- **Memory.** A transform that is D3D11-aware gets a DXGI device manager over
  HAL's own D3D11 device (`MFT_MESSAGE_SET_D3D_MANAGER`, before the media
  types), so pixels stay on the GPU; NV12 D3D11 tensors are native
  `DXGI_FORMAT_NV12` textures (see `edgefirst-tensor`), the surface the
  transforms read and write. A transform without D3D11 support (Microsoft's
  software encoder; Microsoft's decoder on an adapter without video decoding,
  such as WARP) moves pixels through system memory instead: an API-level
  software fallback, never software in HAL.
- **Encoder.** Hardware transforms are tried first, then Microsoft's
  software encoder; the first that takes the output and input types wins.
  Rate control (CBR, mean bitrate), GOP, no B-frames and low-latency mode go
  through `ICodecAPI` before the output type, as Microsoft's encoder requires.
  A refused level falls back to the transform's default, asked for or not.
  A refused profile falls back to the next candidate the caller's profile
  gives, then to the transform's default; a refused High the caller left
  unset falls back to the transform's default. Only a transform that takes
  no output type at all refuses the configuration. On a D3D11 encoder every frame is a
  texture sample (`MFCreateDXGISurfaceBuffer`). A native NV12 source of the
  configured size is read in place when the encoder returns each frame's
  access unit at once (NVENC): `encode` waits for it, so the encoder has read
  the source when the call returns. Otherwise -- a crop, a host tensor, or an
  encoder that holds frames until more input arrives (Microsoft's AVC DX12
  encoder) -- the source is copied into one of a ring of native NV12 textures,
  on the GPU (`CopySubresourceRegion`) or by a CPU write, and that texture
  stays the encoder's until its access unit comes back; the ring grows to the
  encoder's depth. The first frame always takes the copy and decides which
  kind of encoder this is; an in-place frame that does not come back within
  50 ms is drained out of the encoder before `encode` returns, and the encoder
  switches to copying. Sample times are sequence numbers in
  frame periods, mapped back to the caller's PTS. SPS and PPS cached from the
  stream (or the output type's `MF_MT_MPEG_SEQUENCE_HEADER`) are inserted
  after the access unit delimiter of any IDR sent without them.
- **Decoder.** Microsoft's decoder only, unless the environment filter picks
  another. With the device manager it decodes on the GPU (DXVA) into a
  texture array of its own: about nine `DECODER`-bound slices, no NT handle,
  and it ignores `MF_SA_MINIMUM_OUTPUT_SAMPLE_COUNT`. Holding its output
  samples stops it for good, so each picture is copied
  (`CopySubresourceRegion`, about 47 us at 1080p on the RTX 3070) into a free
  native NV12 pool tensor, the tensor records a fence value behind the copy,
  and the sample is released at once. A picture finished while every pool
  tensor is held is copied into a parking texture until one is free; the next
  `decode()` fails with `PoolExhausted` before taking its access unit until
  then. `CODECAPI_AVLowLatencyMode` (a `VT_UI4`) makes the decoder release
  each picture as soon as reordering allows; without it, it holds every
  picture until drained. Output type changes (`MF_E_TRANSFORM_STREAM_CHANGE`)
  queue a format marker before the next picture, and `Reconfigured` is sent
  when the visible size, stride or colorimetry differs. If the caller holds
  no frame and a drain releases more pictures than the pool has free, an
  allocated pool grows by one rather than fail on every call.
- **Provided pools** must be NV12 images of the visible size. A D3D11 texture
  cannot be described as a smaller image, so the pool cannot follow a size
  change; the VideoToolbox backend refuses a size change the same way.

## VideoToolbox backend (macOS and iOS)

`video/vt/` implements `EncoderBackend` and `DecoderBackend` with VideoToolbox's H.264 compression and decompression sessions. The frameworks are linked at build time. There is no MJPEG.

- **Threads and callbacks.** In steady state `encode()` never waits for VideoToolbox. A frame goes to a submission thread (`vt-encode`), the only caller of `VTCompressionSessionEncodeFrame`, which submits frames in order with the frame's sequence number as its ref-con. The output callback runs on a VideoToolbox thread: it turns the sample into an Annex B access unit with the PTS recorded for that sequence number, releases the frame's held source, and queues the unit. `encode()` returns the oldest queued unit, and `flush()` drains the submission queue, then calls `VTCompressionSessionCompleteFrames`. A few waits stay inside `encode()`. After a session error it discards the submission queue, which waits for an `EncodeFrame` call in progress, and invalidates the session. It creates a session (`VTCompressionSessionCreate` and `PrepareToEncodeFrames`) on the frame after a reset, and on a stream's first frame when its colour needs another pool format, or differs from the colour of a session that has already encoded frames. `open()` builds a `420v` session, so the first frame of every full-range stream creates one. On the copy route `CVPixelBufferPoolCreatePixelBuffer` allocates a surface when the pool has none free. And it takes the state lock, which the output callback holds briefly while it parses an access unit. The decoder submits from the caller's thread. Its output callback only queues the decoded pixel buffer under the access unit's sequence number, and `flush()` and a format change wait for the session's asynchronous frames.
- **Input routes.** A source whose IOSurface is a whole `420v`, `420f`, `yuvs` or `yuvf` surface of the configured size, with the luma and chroma planes where the pixel format puts them and the tensor's row strides equal to the surface's (`IOSurfaceGetBytesPerRowOfPlane`, or `IOSurfaceGetBytesPerRow` for a packed surface), is wrapped in a pixel buffer (`CVPixelBufferCreateWithIOSurface`) and submitted without a copy. Anything else, including every crop, is copied into a pixel buffer from the session's pool (`copy.rs`). The route is taken only when the session bounds its frame delay. The encoder asks for `MaxFrameDelayCount` 4 and treats the session as bounded if the set succeeds or the property reads back a value from 0 to 4. On Apple silicon Macs the hardware encoder does. Apple's software encoder (virtual machines, the iOS simulator) accepts no bound and holds many frames before its first output, so its sessions copy every source.
- **Source lifetime and the bound.** A source read in place is held from submission until its frame leaves the session: the pixel buffer wrapper is retained and the surface's use count is raised (`IOSurfaceIncrementUseCount`), so `IOSurfaceIsInUse` is true and CoreVideo pools do not hand the surface out again. The output callback drops the hold when it emits or drops the frame; a reset, a flush and a drop of the encoder release what remains. At most `MAX_IN_FLIGHT` (8) sources are held; past that `encode()` returns `CodecError::Timeout` and takes nothing. The copy route returns `Timeout` once `MAX_QUEUED_COPIES` (8) copied frames wait for the submission thread. `EncoderInfo::transfer` is the route of the last frame, `CpuCopy` before the first.
- **Session.** One session per colorimetry. Its properties are the average bitrate and data rate limits, the expected frame rate, the key frame interval, the profile and level (the first profile-level constant the session takes, trying the candidates of the profile asked for, else High, each at its target level and then at its automatic level, which is also used where VideoToolbox has no constant for the target level; the encoder's defaults when the session takes none), no frame reordering, the colour primaries, transfer function and matrix, and a frame delay of 4. A frame after a flush or an error is an IDR. A session error is recorded by the callback or the submission thread, and the next `encode()` or `flush()` returns it and starts a new session.
- **Colorimetry.** The source's tag, then, for a CoreVideo surface, its range (`420v` and `yuvs` limited, `420f` and `yuvf` full) and, for the axes still unset, the colour attachments of a pixel buffer over the surface, on either route, then the height rule (`Colorimetry::with_height_defaults`). A tag that contradicts the surface's range is `InvalidInput`, and so is a tagged axis with no CoreVideo value on the running platform (`ColorTransfer::Linear` on iOS). The result must match for every frame of a stream. The session is recreated when the first frame needs another pool format (full range), and its colour properties make VideoToolbox write the colour description into the stream.
- **Decoder input.** Each access unit's SPS and PPS update a `ParameterSets`; the pair the picture's slice refers to builds the format description, rebuilt only when their bytes change. The sample is the access unit in AVCC form (`annex_b_to_avcc`). `Reconfigured` follows a size or colorimetry change.
- **Reorder queue.** VideoToolbox returns pictures in decode order. They wait in a queue keyed by output epoch and picture order count (`PocCounter`), and leave it in display order once more than the SPS's reorder depth (`Sps::reorder_depth`) are waiting. Pictures of an earlier epoch (before an IDR) leave first, and a flush releases them all.
- **Pools.** With `OutputPool::Allocate`, each slot holds the decoder's own pixel buffer and lends it as a multiplane NV12 tensor over its IOSurface; the buffer stays in the slot until the `DecodedFrame` drops, so VideoToolbox's pool does not reuse it. `PoolExhausted` is returned, before the access unit is taken, when the caller holds every slot and a picture is waiting; a pool grows by one when the caller holds nothing and a drain releases more pictures than it has free. With `OutputPool::Provided`, each picture is copied into the next free tensor (`copy_into_image`) and its pixel buffer is released at once; the tensors must be NV12 images of the visible size, and the pool neither grows nor follows a size change. `decode()` lends what such a pool can take and keeps the rest waiting. `flush()` lends every waiting picture or none: `PoolExhausted` while the caller holds the tensors it needs, `InvalidConfig` when the pool holds fewer tensors than the pictures waiting.
- **Decoder colorimetry.** The session asks for `420f` output when the SPS's VUI says full range and `420v` otherwise. A picture's colorimetry is its pixel buffer's colour attachments with the range of its pixel format.

## nvJPEG GPU Backend

`jpeg/nvjpeg/` offloads JPEG decode to the CUDA nvJPEG library on NVIDIA
platforms (lead target: Jetson Orin). When enabled it is preferred ahead of
V4L2/CPU, but it is **opt-in and off by default** (`EDGEFIRST_ENABLE_NVJPEG`,
see [Discovery](#discovery-dlopen-capability-based)) so it never silently
contends with CUDA inference. It is entirely `dlopen`-based — no link-time CUDA
dependency, so one binary runs on Jetson (nvJPEG), i.MX (V4L2), and a laptop
(CPU).

### Discovery (dlopen, capability-based)

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/345 -->
<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/318 -->
`loader.rs` opens `libnvjpeg.so.12`, trying explicit CUDA install paths first
(the soname is not on JetPack's default loader path) and **requiring** the
`nvjpeg*` symbols to resolve — this rejects the libjpeg-turbo *decoy*
(`/usr/lib/.../nvidia/libnvjpeg.so`) that shares the name but exports `jpeg_*`.
nvJPEG is **opt-in and off by default** — it decodes on the same GPU as CUDA
inference (TensorRT etc.), so sharing the device can cost a concurrent inference
engine more than the decode speedup returns. Set `EDGEFIRST_ENABLE_NVJPEG=1`
(`true`/`yes`) to enable it on decode-bound workloads or where no concurrent GPU
compute runs. (V4L2 stays opt-out via `EDGEFIRST_DISABLE_V4L2`: it is a separate
hardware block and does not contend with CUDA.) The `NvJpegProbe` (on
`JpegDecoderState`) is probed once per `ImageDecoder`; a ready `NvJpegContext`
persists the nvJPEG handle, a reusable decode state (keeping nvJPEG's internal
device scratch hot), and **one CUDA stream per decoder** so concurrent decode
workers do not serialise on the default stream.

### RGB output — a deliberate exception to the native-format contract

Unlike the CPU/V4L2 paths (native NV12/Grey/NV24, never colour-converted), the nvJPEG path emits packed **`Rgb`** via `NVJPEG_OUTPUT_RGBI`. nvJPEG performs the YCbCr→RGB on the GPU at near-zero marginal cost, the result is GPU-resident, and `ImageProcessor::convert()` accepts an `Rgb` source directly (removing the downstream NV12→RGB step). `Rgbi` maps onto `PixelFormat::Rgb`. The backend reconfigures the destination NV12→Rgb and, on any post-reconfigure failure, restores the native format so the V4L2/CPU fall-through writes into a correctly-shaped tensor. (The L4T nvJPEG 12.3.3 build has no `NVJPEG_OUTPUT_NV12`, so RGB is also the only single-call option here.)

### PBO + `cuda_map` zero-copy chain

The destination is a `TensorMemory::Pbo` tensor — what
`ImageProcessor::create_image` yields on Jetson (no dma-heap) — whose CUDA
GL-buffer registration is mapped to a device pointer via `Tensor::cuda_map()`.
nvJPEG decodes a single interleaved RGB plane into that pointer (honouring any
batch `plane_offset`), the stream is synchronised, and the PBO is unmapped so
`convert()` can sample it. The nvJPEG row pitch is read back from
`Tensor::effective_row_stride()` *after* the `Rgb` reconfigure rather than
assumed — `configure_image` keeps a PBO tight (`width*3`) but rounds a
CUDA-backed DMA destination up to a 192-byte-aligned pitch (a multiple of 64 bytes and of the 3-byte pixel), and writing at the
wrong pitch would shear the rows `convert()` then samples. Because
`cuda_map`/unmap on a GL-buffer route to the GL worker thread that owns the PBO,
each frame pays **two GL-thread round-trips** (map + unmap). The capacity of the
packed RGB write is bounds-checked against the mapping length explicitly —
`configure_image` does not guard a packed format on GL (PBO) memory — and an
NV12-sized buffer too small for 3 B/px RGB falls back to V4L2/CPU rather than
erroring.

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/345 -->
### Orin: GPU_HYBRID, not the NVJPG ASIC

On Orin the dedicated-hardware backend (`NVJPEG_BACKEND_HARDWARE`) is
unsupported (`nvjpegCreateEx` returns status 7), so the context uses
`NVJPEG_BACKEND_DEFAULT` (GPU-hybrid: CUDA-core Huffman). The throughput win is
**GPU-resident output + freed CPU**, not raw decode speed (measured RGBI
decode-only: 720p 4:4:4 ~7 ms; 4K ~18–74 ms, entropy-dependent). Whether it
beats CPU-decode-NV12 + GPU-upload is a per-resolution call, gated on the
on-target `codec/jpeg/nvjpeg/*` benchmarks.

### Overlap model

Per-decoder CUDA streams let concurrent decode workers interleave on the GPU;
the primary throughput mechanism is pipeline overlap via the consumer's ring
buffer (decode worker N+1 runs while worker N's frame is converted).
Intra-frame CUDA/GL overlap on the single Orin GPU is unproven and must be
trace-verified. To keep the per-frame `cuda_map` round-trips off the `convert()`
hot path, the consumer should own the decode-source pool on a GL thread distinct
from the convert GL thread (a consumer-side concern).

### Fallback & recovery

`try_decode()` returns `Ok(None)` when nvJPEG is unavailable or the destination
is not CUDA-backed (untouched tensor → V4L2/CPU), `Err(Fallback)` on a transient
nvJPEG error (the native format is restored and the CPU decoder — which handles
progressive/non-baseline JPEGs nvJPEG rejects — runs on the same tensor), and
`Fatal` for deterministic tensor errors. After `MAX_CONSECUTIVE_FAILURES` (8)
the backend is demoted for the rest of the session (circuit breaker).

## Tracing Spans

`ImageDecoder::decode_into` (and the trait-method `Tensor::load_image`) emits a
[`tracing::trace_span!`] tree describing each phase of the JPEG/PNG decode.
Spans are captured by
[`edgefirst_tensor::trace::start_tracing`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/src/trace.rs)
into Chrome JSON for Perfetto. The cost when no subscriber is active is a single
relaxed atomic load per call site.

### Naming convention

Span names follow `<crate>.<function>[.<operation>]`:

- **`<crate>.<function>`** — top-level span: the public function the user
  invoked. The codec exposes format-specific entry points (`codec.decode_jpeg`,
  `codec.decode_png`) selected automatically from the magic bytes, and
  `codec.encode_jpeg` for `ImageEncoder`.
- **`<crate>.<function>.<operation>`** — meaningful internal work
  (`codec.decode_jpeg.parse_markers`, `codec.decode_jpeg.mcu_loop`).

### Span tree

```text
codec.decode_jpeg                                       [user-facing fn]
│ fields: dtype = "u8", n_bytes
│
├── codec.decode_jpeg.parse_markers                     ← parse SOF0/DQT/DHT/DRI/SOS/APP1, read EXIF orientation
├── codec.decode_jpeg.nvjpeg                            ← nvJPEG GPU decode into the PBO device pointer (RGB)
│   │ fields: w, h, n_bytes, target = "rgbi"
│   ├── codec.decode_jpeg.nvjpeg_map                    ← cuda_map(): GL-thread round-trip → device pointer
│   ├── codec.decode_jpeg.nvjpeg_submit                 ← nvjpegDecode enqueue on the per-decoder stream
│   ├── codec.decode_jpeg.nvjpeg_sync                   ← cudaStreamSynchronize (GPU decode time)
│   └── codec.decode_jpeg.nvjpeg_unmap                  ← drop(CudaMap): GL-thread round-trip, PBO freed for convert()
├── codec.decode_jpeg.v4l2_rebuild                      ← full V4L2 session setup (first frame, OUTPUT overflow, recovery)
│   fields: w, h
├── codec.decode_jpeg.v4l2_reconfigure                  ← CAPTURE-only retarget on geometry change (~1 ms, DMABUF)
│   fields: w, h
├── codec.decode_jpeg.v4l2_collect                      ← per-frame QBUF → poll → DQBUF (hardware decode wait)
│   │ field: target = "dst_dma" | "scratch"
│   └── codec.decode_jpeg.v4l2_copy_out                 ← scratch → tensor write (absent on the zero-copy target)
│       field: kind = "nv12" | "grey" | "yuv24_to_nv24"
└── codec.decode_jpeg.mcu_loop                          ← Huffman + IDCT + write stage (CPU path only)
    ├── codec.decode_jpeg.mcu_row.huffman_idct          ← per MCU-row entropy + IDCT (4:4:4 1×1 also writes NV24 UV / fused RGB here)
    ├── codec.decode_jpeg.write_nv12 / write_nv16 / write_nv24 / write_grey / write_rgb
        (write_nv24 / write_rgb absent for standard 1×1 4:4:4 — those writes are folded into huffman_idct)

codec.decode_png                                        [user-facing fn]
│ fields: dtype, n_bytes
│
└── codec.decode_png.zune_decode                        ← delegate to zune-png
    field: path = "u8" | "native_u16"

codec.encode_jpeg                                       [user-facing fn: ImageEncoder::encode_into]
```

The `nvjpeg*`, `v4l2_*`, and `mcu_loop` spans are mutually exclusive — exactly
one backend handles a given JPEG. An nvJPEG frame shows the `nvjpeg` subtree
(and no `v4l2_*`/`mcu_loop`); a V4L2 frame shows the `v4l2_*` spans; a CPU frame
(no GPU/device, non-Linux, or a hardware fallback) shows only `mcu_loop`. A
steady-state V4L2 frame shows only `v4l2_collect` (the reuse path);
`v4l2_reconfigure` appears on geometry changes and `v4l2_rebuild` on the first
frame or error recovery. For nvJPEG, `nvjpeg_sync` is the GPU decode time and
`nvjpeg_map`/`nvjpeg_unmap` isolate the per-frame GL-thread round-trip cost.

### What each span measures

| Span                              | What is happening inside | Reference equivalent |
|-----------------------------------|--------------------------|----------------------|
| `codec.decode_jpeg`               | Full JPEG decode: marker parsing then either the V4L2 hardware decode or the CPU MCU loop, writing the native NV format or `Grey`. | Baseline JPEG decode per ITU T.81. |
| `codec.decode_jpeg.parse_markers` | Walk the JPEG byte stream once: parse SOF0, DQT, DHT, DRI, SOS, and APP1 (EXIF) segments; build Huffman LUTs and quant tables; read the EXIF orientation tag. | Equivalent to libjpeg's `jpeg_read_header` + DHT/DQT table builds. |
| `codec.decode_jpeg.nvjpeg`        | The nvJPEG GPU decode: map the PBO, `nvjpegGetImageInfo`, decode interleaved `Rgb` into the device pointer, synchronise, unmap. `target = "rgbi"`. Absent when V4L2/CPU decodes. | nvJPEG single-image GPU decode (`nvjpegDecode`). |
| `codec.decode_jpeg.nvjpeg_map` / `nvjpeg_unmap` | The `cuda_map()` / drop round-trips to the PBO's owning GL worker thread (`cudaGraphicsMapResources` / `Unmap`). Isolates the per-frame GL-thread interop cost. | CUDA-GL interop buffer map/unmap. |
| `codec.decode_jpeg.nvjpeg_submit` / `nvjpeg_sync` | `nvjpegDecode` enqueue on the per-decoder CUDA stream, then `cudaStreamSynchronize`. `nvjpeg_sync`'s duration is the GPU decode time (resolution/entropy dependent). | Async CUDA decode + stream sync. |
| `codec.decode_jpeg.mcu_loop`      | The CPU core loop: per MCU row, Huffman-decode (quantised `i16`) → dequantising two-pass Loeffler IDCT (scalar / NEON / x86 islow) → native `Grey`/`Nv12`/`Nv16`/`Nv24` write (or the fused `Rgb`/`Nv12` write), strided into the tensor. Allocation-free after warmup. Absent when hardware decodes. Child spans: `mcu_row.huffman_idct`, `write_nv12` / `write_nv16` / `write_nv24` / `write_grey` / `write_rgb`. | Equivalent to libjpeg's `jpeg_read_scanlines` loop, IDCT handwritten and SIMD-dispatched. |
| `codec.decode_jpeg.v4l2_rebuild`  | Full V4L2 stream setup: OUTPUT buffer allocation + mmap + `STREAMON`, JPEG staging, `SOURCE_CHANGE` wait, CAPTURE format negotiation, `REQBUFS(DMABUF)`, `STREAMON`. Runs on the first frame, OUTPUT overflow, or error recovery. | A stateful V4L2 decoder session open + format negotiation. |
| `codec.decode_jpeg.v4l2_reconfigure` | The geometry-change hot path: `STREAMOFF`/`REQBUFS(0)` on CAPTURE only, JPEG staging + `QBUF` while OUTPUT keeps streaming, `SOURCE_CHANGE` wait, `G_FMT` stale-geometry guard, renegotiation, `REQBUFS(1, DMABUF)`, `STREAMON`. ~1 ms — DMABUF makes `REQBUFS` allocation-free, vs ~110 ms for an MMAP buffer reallocation. | The V4L2 stateful-decoder dynamic-resolution-change sequence. |
| `codec.decode_jpeg.v4l2_collect`  | The per-frame hardware decode: queue the CAPTURE dmabuf (`target` names where the hardware writes — the destination tensor for zero-copy, or the persistent scratch), poll for completion, dequeue both buffers. Dominated by the hardware decode itself. | A V4L2 M2M `QBUF` → `poll` → `DQBUF` cycle. |
| `codec.decode_jpeg.v4l2_copy_out` | Scratch → tensor write, cropped to the logical image: `nv12`/`grey` strided row copies, or the NEON-accelerated `yuv24_to_nv24` deinterleave for 4:4:4 captures. Absent on the zero-copy target. | A libyuv-style plane copy / deinterleave. |
| `codec.decode_png`                | Full PNG decode: header parse, native or 8-bit `zune-png` decode, native-format row write. | PNG decode per ISO/IEC 15948 (RFC 2083). |
| `codec.decode_png.zune_decode`    | The bulk of PNG cost: zlib inflate + PNG filter reversal inside [`zune-png`](https://docs.rs/zune-png). `path = "u8"` is the strided-output fast path; `path = "native_u16"` preserves 16-bit-per-channel PNGs for u16/i16/f32 tensor targets. | Equivalent to libpng's `png_read_image`. |

[`tracing::trace_span!`]: https://docs.rs/tracing/latest/tracing/macro.trace_span.html

## Supported Pixel Formats

| Output Format | JPEG | PNG  | Notes                              |
|---------------|------|------|------------------------------------|
| Nv12          | ✓    | —    | 4:2:0 colour JPEG (and the fallback for exotic subsamplings): Y + interleaved UV. Also the fused-output target for any colour JPEG (opt-in). |
| Nv16          | ✓    | —    | 4:2:2 colour JPEG: Y + interleaved UV at half horizontal chroma |
| Nv24          | ✓    | —    | 4:4:4 colour JPEG: Y + interleaved UV at full resolution |
| Grey          | ✓    | ✓    | Single luma component              |
| Rgb           | opt-in | ✓  | PNG native; JPEG via the fused 4:4:4 output (`set_output_format`) |
| Rgba          | —    | ✓    | Native PNG RGBA                    |

`Rgba`/`Bgra` from a JPEG, `Rgb` from non-4:4:4 JPEGs, and any resize/rotation
come from `ImageProcessor::convert()` applied to the native decode — they are
deliberately not codec responsibilities.

## Supported Source Features

The codec implements a **strict subset** of the JPEG and PNG specifications.
Inputs that fall outside the subset surface a typed
`CodecError::Unsupported(UnsupportedFeature)`. See the per-feature table in
[`README.md`](README.md#decoder-limitations) for the full matrix and the typed
error variant that each rejected case carries.

The codec does **not** transparently fall back to another *software* decoder for
unsupported inputs and does **not** transcode them. (The V4L2→CPU fallback is a
different mechanism: both decoders implement the same strict subset and produce
identical native output; the fallback only changes *where* the supported decode
runs.) The contract is "accept this strict subset; reject everything else with a
precise typed error."

## Data Type Support

JPEG decodes to `u8` only (the native NV formats and `Grey` are byte
layouts); a non-`u8` destination is
rejected with `CodecError::UnsupportedDtype`. PNG supports the full set:

| Type  | PNG (8-bit source)   | PNG (16-bit source) |
|-------|----------------------|---------------------|
| `u8`  | Direct copy          | `>> 8`              |
| `u16` | `* 257` scaling      | Direct copy         |
| `i8`  | XOR 0x80             | `(>> 8) XOR 0x80`  |
| `i16` | `* 257` then XOR     | XOR 0x8000          |
| `f32` | `/ 255.0`            | `/ 65535.0`         |

### XOR Trick for Signed Types

Signed integer decoding uses a bit-flip to convert unsigned pixel data into the
signed range, which is the standard approach for ML quantization:

- **i8**: `(u8_value ^ 0x80) as i8` — maps `0→-128`, `128→0`, `255→127`
- **i16**: `(u16_value ^ 0x8000) as i16` — maps `0→-32768`, `32768→0`, `65535→32767`

### u16 Scaling from u8

When 8-bit PNG data is decoded into `u16`, each byte is scaled to the full
16-bit range: `u8_value as u16 * 257`. This maps `0→0`, `128→32896`, `255→65535`
exactly (257 = 0x0101).

## Scratch Buffer Strategy

`ImageDecoder` keeps the buffers a decode needs between decodes, under the contract in [the tensor crate's retained buffers](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/ARCHITECTURE.md#retained-buffers): each grows to the largest size a decode has requested and is reused; none shrinks or is freed inside a decode. `buffer_stats()` lists them, each attributed to the backend `"codec"`, and `release_buffers()` frees them, keeping the counts. In C they are `ef_image_decoder_buffer_stats` and `ef_image_decoder_release_buffers`. In Python they are the module functions `edgefirst.codec.buffer_stats()` and `release_buffers()`, which act on the calling thread's decoder, the one `decode_into`, `decode_file_into` and `Tensor.decode_image` use.

| Name | Memory | Holds |
|---|---|---|
| `png_scratch` | `Heap` | The pixels zune-png decodes into, at the PNG's bit depth |
| `input_buffer` | `Heap` | The bytes of a `Read` source |
| `mcu_scratch` | `Heap` | The per-component IDCT output for one MCU row band, and the upsample rows |
| `huffman_cache` | `Heap` | The eight DHT slots: Huffman tables and their payload copies, reused while a DHT is unchanged |
| `v4l2_output_buffer` | `DriverMapped` | The V4L2 JPEG decoder's OUTPUT buffer, which the driver allocates and maps; listed once the V4L2 decoder is open |
| `v4l2_capture_scratch` | `DmaBuf` | The DMA-BUF the V4L2 JPEG decoder decodes into when it cannot decode into the destination; listed once the V4L2 decoder is open |

The nvJPEG library's state and a GL PBO destination are owned by the library or the caller and are not listed.

**Warm-up.** To allocate up front, decode before the steady state one JPEG of each chroma subsampling the application will see, at the largest width and height and with Huffman tables at least as large as those of later images; one PNG of each pixel format and bit depth, at the largest width and height; and, when decoding from a `Read` source, the largest file. Later decodes of images no larger allocate nothing in these buffers.

**Allocation failure.** Every allocation sized by an image, a file, a marker or a driver's list is fallible and returns `CodecError::AllocationFailed { bytes }`; a tensor allocation failure converts to it with its size. EXIF orientation is read in place from the APP1 segment, with no copy. `capabilities()` returns `Result<Vec<Capability>>`.

### Allocation Sources by Layer

| Layer                    | After Warmup     | Notes                        |
|--------------------------|------------------|------------------------------|
| JPEG `McuScratch`        | No allocations   | Grows to high-water mark     |
| JPEG Huffman/quant tables| No allocations   | Tables reused while the DHT is unchanged; otherwise rebuilt in place |
| JPEG IDCT workspace      | No allocations   | Stack-allocated (`[i32; 64]` scalar/SSE; NEON keeps it in registers) |
| JPEG native row write    | No allocations   | Strided into pre-allocated tensor |
| V4L2 streaming session   | No allocations   | OUTPUT buffer + DMA scratch persist; geometry changes are ioctl-only |
| PNG pixels               | No allocations   | Decoded into `png_scratch` |
| zune-png `decode_headers()` | 1 buffer / call | Copies the compressed image data |
| zune-png `decode_into()` | 1 buffer / call  | Inflates the image          |

### Calls that can still end the process

Each site below carries an `// ABORT:` comment at the call.

- `src/png.rs`, zune-png `decode_headers` in `peek_png_info` and `decode_png_into` (2 calls): copies the compressed image data into a buffer it grows to the data's size, and ends the process when that allocation fails.
- `src/png.rs`, zune-png `decode_into` in `decode_png_u8` and `decode_png_wide` (2 calls): inflates the image into a buffer of its decoded size, and ends the process when that allocation fails.
- `src/encoder.rs`, jpeg-encoder `encode` and `encode_image` in `encode_jpeg_cpu` (1 call): allocates a buffer per component of up to 16 image rows, and ends the process when that allocation fails.
- `src/video/v4l2/mod.rs`, edgefirst-v4l2 `Device::open` in `try_open`, `Device::formats` in `lists` and `device::enumerate` in `candidates` (3 calls): copy the path and the driver's capability strings, collect the formats the driver lists, and list `/dev/video*`, and end the process when one of those allocations fails.
- `src/video/v4l2/decoder.rs`, edgefirst-v4l2 `controls::query_all` in `open`, `Queue::request` in `start`, `import_allocated`, `import_provided` and `export`, `Queue::map` in `start`, and `events::drain` in `handle_events` (7 calls): collect the driver's controls and their menus, a flag per buffer the driver grants, a mapping per plane, and up to `MAX_EVENTS` events, and end the process when one of those allocations fails.
- `src/video/v4l2/encoder.rs`, edgefirst-v4l2 `controls::query_all` in `configure`, and `Queue::request` and `Queue::map` (for each queue) in `start` (4 calls): as in the video decoder.
- `src/jpeg/v4l2/device.rs`, edgefirst-v4l2 `device::enumerate` in `candidate_nodes`, and `Device::open` and `Device::formats` in `probe_node` (3 calls): as in the video backend's discovery.
- `src/jpeg/v4l2/mod.rs`, edgefirst-v4l2 `events::drain` in `await_source_change`, `Queue::request` in `rebuild_stream` and `start_capture`, and `Queue::map` in `rebuild_stream` (4 calls): as in the video decoder.
