# EdgeFirst Codec Testing

## Test Organization

### Unit Tests

Inline `#[cfg(test)]` modules in each source file:

| Module                | Tests                                               |
|-----------------------|-----------------------------------------------------|
| `decoder.rs`          | Format detection, capacity validation, error paths  |
| `exif.rs`             | EXIF orientation tag → `(rotation_degrees, flip_horizontal)` mapping; default for no-EXIF |
| `pixel.rs`            | `ImagePixel::from_u8`/`from_u16` for all 5 types     |
| `png.rs`              | Colorspace → `PixelFormat` mapping, u8/u16 correctness |
| `jpeg/bitstream.rs`   | Bit read, byte-stuffing, sign extension             |
| `jpeg/huffman.rs`     | Table build, symbol decode, block decode; malformed DHT rejection (truncated values, oversubscribed code lengths) |
| `jpeg/markers.rs`     | Minimal JPEG parse, invalid data rejection          |
| `jpeg/mcu.rs`         | `avg_block` chroma downsampling (passthrough + 2×2 average); UV interleave / downsample SIMD parity; truncated scan rejected rather than decoded as zero blocks; fused `Rgb` matches NV24/NV12 decode + row conversion for both 4:4:4 and native 4:2:0 sources (`expand_row_2x` box upsample); fused `Rgb` rejected for non-4:4:4/non-4:2:0 subsamplings (e.g. true 4:2:2) |
| `jpeg/color.rs`       | YCbCr→RGB scalar vs float (±1); dispatch bit-exact vs scalar |
| `jpeg/cpu.rs`         | `NeonTier` / `IntelTier` probe sanity + entropy helpers |
| `jpeg/idct/scalar.rs` | DC-only shortcut, known coefficient IDCT            |
| `jpeg/idct/{neon,sse2,avx2}.rs` | Scalar↔SIMD parity per kernel (bit-exact on x86, ±1 on NEON); NEON also covers per-half DC-only (row-0-only, left-DC/right-AC) |
| `jpeg/idct.rs`        | Selected-tier dispatch; coefficients that overflow the 16-bit dequant neither panic under overflow checks nor write outside the block |
| `jpeg/v4l2/format.rs` | `classify()` CAPTURE FourCC → `CapKind`             |
| `jpeg/v4l2/mod.rs`    | Backend helpers (geometry/format negotiation logic) |
| `tests/v4l2_jpeg.rs` (`v4l2_available_probe_honours_disable_env`) | Public `v4l2_available()` probe (Linux lanes; compile-time `false` elsewhere): answers without panicking, `EDGEFIRST_DISABLE_V4L2` forces `false` — the fail-fast guard for the `hal_v4l2_*` benchmark arms |
| `jpeg/nvjpeg/mod.rs`  | Graceful degradation without a GPU: a non-CUDA destination falls through untouched, an unavailable or unprobed probe returns `None` without writing the tensor, circuit-breaker threshold sanity |

### Integration Tests

Located in `crates/codec/tests/`:

| File                    | What It Tests                                      |
|-------------------------|----------------------------------------------------|
| `decode_jpeg.rs`        | JPEG → native `Nv12`/`Nv16`/`Nv24`/`Grey`, pixel accuracy vs the `image` crate, strided decode, capacity/error handling, reuse patterns, non-`u8` rejection; `DctMethod::Fast` decodes and stays close to `Accurate` while off by default (`fast_dct_mode_close_to_accurate_and_off_by_default`) |
| `decode_png.rs`         | PNG → Tensor<u8/u16/i8/i16/f32>, native colorspace |
| `decode_tensordyn.rs`   | TensorDyn decode for all dtypes, file path API     |
| `exif_orientations.rs`  | End-to-end EXIF orientation reporting (JPEG + PNG): native dims preserved, `(rotation_degrees, flip_horizontal)` per tag |
| `v4l2_jpeg.rs`          | Device-gated hardware decode: NV12 parity vs CPU, persistent streaming loop, DMA-BUF zero-copy (skips cleanly when no V4L2 JPEG device / dma_heap) |
| `v4l2_jpeg_reconfigure.rs` | One decoder reconfigured for each image's geometry and subsampling keeps its file descriptor count steady. It is the binary's only test, as it counts the whole process's `/proc/self/fd` |
| `video_encode.rs`       | Device-gated H.264 encoding (see [Video Encoder Verification](#video-encoder-verification)) |
| `video_decode.rs`       | Device-gated H.264 decoding (see [Video Decoder Verification](#video-decoder-verification)) |
| `video_concurrency.rs`  | Device-gated sessions at once: two encoders on two threads, each stream decoded and compared with its own source; an encoder and a decoder on two threads; two processes encoding at once (the test runs itself again as the two children, told apart by `EDGEFIRST_CODEC_TEST_CHILD`) |
| `known_issue_codec.rs`  | Known-issue probes for the V4L2, nvJPEG and Media Foundation workarounds: `#[ignore]`d, built only with the `known-issues` feature, run by `scripts/known-issues-audit.sh` (see [TESTING.md § Known-issue audit](https://github.com/EdgeFirstAI/hal/blob/main/TESTING.md#known-issue-audit)) |

### Test Images

Tests use images from the workspace `testdata/` directory:

| Image               | Format | Size      | Notes                       |
|---------------------|--------|-----------|-----------------------------|
| `zidane.jpg`        | JPEG   | 1280×720  | Standard colour test image (decodes to NV12) |
| `person.jpg`        | JPEG   | 4256×2532 | Large image, capacity test  |
| `giraffe.jpg`       | JPEG   | 640×427   | Smaller image               |
| `jaguar.jpg`        | JPEG   | varies    | Reuse pattern test          |
| `grey.jpg`          | JPEG   | 1024×681  | Greyscale image (decodes to Grey) |
| `zidane.png`        | PNG    | 1280×720  | PNG version of zidane       |
| `zidane_exif_<1-8>.jpg`/`.png` | JPEG/PNG | 1280×720 | Same pixels, varying only the EXIF orientation tag (1–8) |

## Running Tests

```bash
# All codec tests
cargo test -p edgefirst-codec

# Or with nextest (process-isolated; preferred in CI)
cargo nextest run -p edgefirst-codec

# Unit tests only
cargo test -p edgefirst-codec --lib

# Specific test
cargo test -p edgefirst-codec decode_zidane_nv12
```

Tests run in parallel; see the root [TESTING.md § Parallel Execution](../../TESTING.md#parallel-execution). A test that opens a hardware codec first takes a slot per session from `tests/common/sessions.rs` (`sessions::take(n)`), which keeps at most four hardware sessions open at once across every test thread and process. A test that only needs a decoded picture decodes on `Engine::Cpu`: under `Engine::Auto` a V4L2 JPEG decoder takes even a host-memory destination.

The `v4l2_jpeg.rs` tests are device-gated: they skip cleanly unless a V4L2 JPEG
M2M device is present, so they pass on any host and exercise hardware only on a
target that has one (e.g. imx95-frdm `/dev/video11`).

## Test Patterns

### Native Format

The decoder emits the source's native format; tests assert the tensor is
configured accordingly. A colour JPEG maps to the NV format matching its own
chroma sampling (the 4:2:0 test images below give `Nv12`), a greyscale JPEG to
`Grey`:

```rust
let info = tensor.load_image(&mut decoder, &jpeg)?;
assert_eq!(info.format, PixelFormat::Nv12);
assert_eq!((info.width, info.height), (1280, 720));
```

### Capacity Validation

Tests verify that decoding into a too-small tensor returns
`CodecError::InsufficientCapacity` with correct image and tensor dimensions:

```rust
let result = tensor.load_image(&mut decoder, &jpeg);
assert!(matches!(result, Err(CodecError::InsufficientCapacity { .. })));
```

### Non-`u8` JPEG Rejection

JPEG decodes to `u8`-only native formats; a non-`u8` destination is rejected:

```rust
let mut tensor = Tensor::<f32>::image(w, h, PixelFormat::Nv12, Some(Mem), CpuAccess::Write)?;
let result = tensor.load_image(&mut decoder, &jpeg);
assert!(matches!(result, Err(CodecError::UnsupportedDtype(_))));
```

The same holds for an unsupported `TensorDyn` dtype:

```rust
let mut tensor = TensorDyn::image(w, h, fmt, DType::I32, Some(Mem), CpuAccess::Write).unwrap();
let result = tensor.load_image(&mut decoder, &data);
assert!(result.is_err());
```

### EXIF Orientation Reporting

Tests decode images that differ only in EXIF orientation tag and assert the
dimensions stay native (unrotated) while `ImageInfo` carries the expected
transform:

```rust
let info = tensor.load_image(&mut decoder, &testdata("zidane_exif_3.jpg"))?;
assert_eq!((info.width, info.height), (1280, 720)); // never rotated
assert_eq!(info.rotation_degrees, 180);
assert_eq!(info.flip_horizontal, false);
```

### Hot-Loop Reuse Pattern

Tests decode multiple different images into the same pre-allocated tensor,
verifying each decode succeeds and reconfigures the tensor:

```rust
let mut tensor = Tensor::<u8>::image(4256, 2532, PixelFormat::Nv12, Some(Mem), CpuAccess::Write).unwrap();
for name in &["zidane.jpg", "giraffe.jpg", "jaguar.jpg"] {
    let info = tensor.load_image(&mut decoder, &testdata(name)).unwrap();
    assert!(info.width > 0);
}
```

### PNG Type-Conversion Validation

The PNG path supports all tensor element types. Tests verify the conversions:

- **f32 normalization**: `Tensor<f32>` decode produces values in `[0.0, 1.0]`.
- **u16 scaling**: 8-bit PNG into `u16` produces exact multiples of 257 (proving
  the `u8 * 257` scaling).
- **i8/i16 XOR consistency**: decode the same PNG into `u8` and `i8` and verify
  `i8_pixel == (u8_pixel ^ 0x80) as i8`, confirming the fast XOR path matches the
  generic `ImagePixel::from_u8()` conversion.

## Allocation Profiling

A key design goal of the codec is zero heap allocations in the JPEG decode hot
path after warmup. The custom JPEG decoder (`JpegDecoderState`) achieves this by
reusing all scratch buffers across frames; on Linux the V4L2 backend keeps its
streaming session and buffers set up across frames.

### Profiling Methodology

Use the included `zero_alloc_check` example to measure allocation behaviour
under `strace`:

```bash
cargo build --release -p edgefirst-codec --example zero_alloc_check
strace -e brk,mmap -f ./target/release/examples/zero_alloc_check 2>&1 \
    | grep -A9999 'HOT LOOP START' | grep -B9999 'HOT LOOP END'
```

This traces `brk` and `mmap` syscalls (proxies for heap allocations) during 100
decode iterations of the same JPEG into a pre-allocated `Tensor<u8>`.

### Expected Results

With the custom CPU JPEG decoder, the hot loop should show **zero** `brk`/`mmap`
syscalls after the warmup iteration. All buffers (`McuScratch`, tensor buffer)
are pre-allocated during warmup and reused.

**Note:** the EXIF orientation read (`kamadak-exif`) allocates when an APP1/EXIF
segment is present. The codec always reads orientation (it reports it in
`ImageInfo`); there is no opt-out, so a JPEG carrying EXIF contributes one
allocation per decode. Strip EXIF upstream if a JPEG source must be fully
allocation-free in the hot loop.

### Allocation Sources by Layer

| Layer                    | After Warmup     | Notes                        |
|--------------------------|------------------|------------------------------|
| JPEG `McuScratch`        | No allocations   | Grows to high-water mark     |
| JPEG Huffman/quant tables| No allocations   | LUTs reused when DHT unchanged; otherwise rebuilt from marker data |
| JPEG IDCT workspace      | No allocations   | Stack-allocated `[i32; 64]`  |
| JPEG native row write    | No allocations   | Strided into pre-allocated tensor |
| V4L2 streaming session   | No allocations   | OUTPUT buffer + DMA scratch persist; geometry changes are ioctl-only |
| EXIF reader              | 1 `Vec` / call   | Only when APP1/`eXIf` present |
| zune-png `decode()`      | 1 `Vec` / call   | Returns owned `Vec<u16/u8>`  |
| zune-png `decode_into()` | ~3 `brk` / call  | Internal filter state        |

### Maintaining Zero-Allocation Discipline

When modifying the JPEG decode path:
- **Do not** add `Vec::new()`, `vec![]`, `String::new()`, `Box::new()`, or any
  allocating operation inside the per-frame decode logic
- **Do** reuse `McuScratch` buffers (they grow via `resize()` only if the new
  image is larger than any previously seen)
- **Do** pre-size any new buffers at init time and add them to `McuScratch` or
  `JpegDecoderState`
- If a new allocation is unavoidable, document it in ARCHITECTURE.md
- Run the `zero_alloc_check` example under `strace` to verify changes do not
  introduce new allocation sources

For full pipeline validation (JPEG decode → ImageProcessor letterbox convert),
see the `pipeline_demo` example in `crates/image/examples/` and the
`decode_pipeline_benchmark` in `crates/image/benches/`. See
[`TESTING.md`](../../TESTING.md#zero-allocation-pipeline-verification) at the
workspace root for strace verification instructions.

## V4L2 Hardware Backend Verification

The raw V4L2 ioctl ABI cannot be verified by host unit tests — a struct whose
size differs from the kernel's yields the wrong ioctl request number and a
silent CPU fallback that makes parity tests pass trivially. The only reliable
verification is on-target `strace`:

```bash
# Cross-compile the device-gated test
cargo zigbuild --test v4l2_jpeg --target aarch64-unknown-linux-gnu

# On the target (e.g. imx95-frdm), run under strace and confirm the real
# lifecycle: S_FMT(JPEG) … REQBUFS … STREAMON … QBUF … DQEVENT … G_FMT …
# CAPTURE QBUF … DQBUF=0 (decode complete).
strace -f -e trace=ioctl ./v4l2_jpeg-*
```

Persistence is proven by a single CAPTURE `REQBUFS` versus N `DQBUF`s across a
multi-frame loop; zero-copy by `QBUF` with `V4L2_MEMORY_DMABUF` and a
byte-match against the MMAP path.

## Video Encoder Verification

<!-- known-issue: https://github.com/EdgeFirstAI/hal/issues/333 -->
`tests/video_encode.rs` needs a V4L2 H.264 encoder and a DMA-BUF heap, and
prints `SKIPPED` and passes without them (every x86 CI host). On a board it
encodes 60 frames of moving 1080p NV12 with a forced key frame, checks that
every frame comes back once with its PTS, that the first and the forced frame
are IDRs with SPS/PPS, and that `encode()` keeps up with 30 fps; it also checks
a 720p crop of a 1080p source, reuse after `flush()` and a size mismatch, and
that 40 encoders opened and dropped one after another (half before their drain)
all open, more than `msm_vidc`'s 32 sessions. `video_decode.rs` does the same
for decoders. Two
tests decode what they encode with the hardware decoder and compare it with the
source (above 30 dB PSNR): a crop of a host-memory source, which every encoder
copies, and a `create_source()` image, which V4L2 must read in place
(`EncoderInfo::transfer` is `ZeroCopy`). On a device whose layout differs from
`TensorDyn::image` (`msm_vidc` on the IQ-9075), the other tests take the copy.

```bash
# Cross-compile (release, so the 30 fps check measures the encoder)
cargo zigbuild --release -p edgefirst-codec --test video_encode \
    --example video-encode --target aarch64-unknown-linux-gnu.2.35

# On the target, with its CI runner taken offline first:
EDGEFIRST_VIDEO_OUT=$HOME/video-out ./video_encode-* --nocapture
```

`EDGEFIRST_VIDEO_OUT` keeps each stream (`<test>.h264`) and the first source
picture (`<test>.nv12`). Decoding them on a workstation proves the stream and
the crop offsets:

```bash
ffprobe -v error -count_frames -show_entries stream=profile,width,height,nb_read_frames nv12_1080p.h264
ffmpeg -i nv12_crop_720p.h264 -f rawvideo -pix_fmt nv12 -s 1280x720 -i nv12_crop_720p.nv12 \
    -lavfi psnr -frames:v 1 -f null -
```

A correct crop gives a PSNR above 35 dB; a wrong plane offset falls to about 10 dB.

| Board | Driver | 1080p NV12 per frame | First-frame PSNR (1080p / crop) |
|-------|--------|----------------------|---------------------------------|
| imx95-evk | Wave6 (`/dev/video10`) | 3.6 ms | 45.1 / 48.1 dB |
| imx8mpevk-06 | `vsi_v4l2` (`/dev/video0`) | 5.9 ms | 37.7 / 44.2 dB |

## Video Decoder Verification

`tests/video_decode.rs` needs a V4L2 H.264 decoder and a DMA-BUF heap, and
prints `SKIPPED` and passes without them. On a board it decodes the
`testdata/h264_*.h264` fixtures and compares every picture with a hash of
ffmpeg's decode of the same stream: Main profile with B-frames, and a
mid-stream resolution change. It also covers a provided pool (including frames
held across the change), pool exhaustion and recovery, reuse after `flush()`,
and a stream from the hardware encoder. An MM21 frame (MediaTek) is hashed
over the same bytes, read out of its tiles (`common/pictures.rs`), and a
decoder that writes MM21 gets a provided pool of two-plane tensors.
`crates/image/tests/decoded_video_import.rs` checks that decoded frames convert
on the GPU without a copy, and compares the first frame with a contiguous
NV12 copy (for MM21, the CPU backend's detile).

The Full tier's board lanes run `video_encode`, `video_decode` and
`decoded_video_import` (`board-binaries` in `.github/workflows/ci.yml`). To run
them by hand:

```bash
cargo zigbuild --release -p edgefirst-codec --test video_decode \
    --target aarch64-unknown-linux-gnu.2.35

# On the target, with its CI runner taken offline first:
EDGEFIRST_TESTDATA_DIR=$HOME/testdata ./video_decode-*
```

## Windows (Media Foundation)

`tests/video_encode.rs` and `tests/video_decode.rs` gate on
`is_gpu_buffer_available()`, which on Windows creates the D3D11 device, so on
Windows they run against the Media Foundation backend and skip only where Media
Foundation or its H.264 transforms are missing. The decoder's FFmpeg hashes
hold there too: Microsoft's decoder is bit-exact. On Windows a provided pool is
NV12 images of the stream's size, and
`frames_held_across_a_resolution_change_keep_their_provided_buffers` skips,
since such a pool cannot follow a size change.

```powershell
cargo test --release -p edgefirst-codec --test video_encode --test video_decode -- --nocapture

# Microsoft's software encoder on the WARP adapter, as on a runner without a GPU
$env:EDGEFIRST_CODEC_MF_ENCODER = "software"; $env:EDGEFIRST_D3D11_ADAPTER = "warp"
cargo test -p edgefirst-codec --test video_encode --test video_decode
```

| Machine | Encoder | Source | 1080p NV12 per `encode()` |
|---------|---------|--------|---------------------------|
| RTX 3070, Windows 11 | NVIDIA H.264 Encoder MFT | read in place | 3.2 ms |
| RTX 3070, Windows 11 | Microsoft AVC DX12 Encoder | GPU copy into its ring | 2.6 ms |
| RTX 3070, Windows 11 | H264 Encoder MFT (software) | CPU copy | 3.0 ms |

`EDGEFIRST_CODEC_MF_ENCODER=nvidia|dx12|software` runs the suite against each; the decoder suite runs on DXVA on a GPU and in system memory on WARP.

## macOS and iOS (VideoToolbox)

`tests/video_encode.rs`, `tests/video_decode.rs` and `tests/engines.rs` run against VideoToolbox on macOS, and the backend's own tests are the `video::vt::tests` filter. `scripts/test-macos.sh` builds, signs and runs them under nextest:

```bash
scripts/test-macos.sh -p edgefirst-codec
scripts/test-macos.sh -p edgefirst-codec -E 'test(video::vt::tests)'
```

These tests run in parallel with the rest of the suite. Each takes a slot per VideoToolbox session it holds at once (`sessions::take(n)`), the same four slots the V4L2 and Media Foundation tests share. `sustains_4k_at_30_fps_zero_copy` takes all four, so no other session shares the encoder while it runs.

Each encoder test logs the encoder it opened and whether it is hardware (`Apple H.264 (HW) hardware true`). The `test-macos` lane of `hal-full.yml` may have only Apple's software encoder. That encoder does not bound its frame delay, so it copies every source:

- The zero-copy tests (`video::vt::tests::zero_copy`, except the routing and copy-route ones) skip, with a reason that names the encoder. `sustains_4k_at_30_fps_zero_copy` also skips on any software encoder, since it can't keep up.
- `corevideo_sources_take_the_route_the_session_allows` checks the copy route instead: `EncoderInfo::transfer` is `CpuCopy`, and the source isn't in use after `encode()` returns.
- A hardware encoder session that doesn't bound its frame delay fails these tests rather than skipping them.

## Benchmarks

See `crates/codec/benches/codec_benchmark.rs` for performance benchmarks.

Benchmark comparisons:
- `edgefirst-codec` custom JPEG decoder vs `image` crate
- `edgefirst-codec` vs raw `zune-png` (PNG overhead of strided copy)
- Strided vs tight decode (measures stride padding overhead)

### CPU-tier A/B

Force the software JPEG ISA / micro-arch policy for apples-to-apples A/B:

```bash
# AArch64
EDGEFIRST_CODEC_FORCE_NEON=scalar|baseline|plus|high \
  cargo bench -p edgefirst-codec --bench codec_benchmark

# x86_64
EDGEFIRST_CODEC_FORCE_INTEL=scalar|sse2|sse41|avx2 \
  cargo bench -p edgefirst-codec --bench codec_benchmark
```

The same env vars apply to `hal_cpu` under `benchmarks/` and to the
`benchmarks/docker` image entrypoint.

The nvJPEG GPU decode benchmark cells (`codec/jpeg/nvjpeg/rgbi/*`) that measure
JPEG decode into a CUDA-backed PBO live in `crates/image/benches/nvjpeg_benchmark.rs`
(run with `cargo bench -p edgefirst-image --bench nvjpeg_benchmark`). They require
`ImageProcessor` to allocate the CUDA destination, so they belong in
`edgefirst-image` which owns that type.

```bash
# Run codec benchmarks
cargo bench -p edgefirst-codec

# Cross-compile for target hardware
cargo-zigbuild test --target aarch64-unknown-linux-gnu --release --no-run \
    -p edgefirst-codec --bench codec_benchmark
```

Results are collected in `benchmarks/imx8mp-frdm/codec_benchmark.json` and
`benchmarks/imx95-frdm/codec_benchmark.json`. See
[BENCHMARKS.md](../../BENCHMARKS.md) for analysis.

## Cross-Compiled Test Execution

Integration tests use the `EDGEFIRST_TESTDATA_DIR` environment variable to
locate test images when running on target hardware (where `CARGO_MANIFEST_DIR`
does not exist):

```bash
# On target device
export EDGEFIRST_TESTDATA_DIR=/tmp/testdata
scp -r testdata/ root@target:/tmp/testdata
./decode_jpeg-*
```
