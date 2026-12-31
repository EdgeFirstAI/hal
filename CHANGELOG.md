# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.43.0] - 2026-12-31

### Added

- **Channel-first int8 protos on OpenGL (`edgefirst-image`).** `draw_proto_masks` on the OpenGL backend draws `ProtoData` whose int8 protos are `ProtoLayout::Nchw`, as the decoder returns them for a model with channel-first int8 protos such as an RKNN one. In the two-pass mode on GPUs other than Vivante and PowerVR the protos are uploaded as they are, one per texture layer; in the nearest and bilinear modes, and in the two-pass mode on Vivante and PowerVR, they are repacked four per texture layer. It returned `NotSupported` before, and still does for channel-first float protos.
- **`ConvertMode` (`edgefirst-image`, `libedgefirst_image`, `edgefirst.image`).** `ImageProcessor::set_convert_mode` (`ef_image_processor_set_convert_mode`, `ImageProcessor.set_convert_mode` in Python) and `EDGEFIRST_CONVERT_MODE=accurate|fast` choose between `ConvertMode::Accurate`, the default, and `ConvertMode::Fast`. Under `Accurate` a convert takes only routes the HAL classes as accurate; under `Fast` it may also take a faster route whose output differs from the accurate route's by at most six 8-bit levels per channel. Which routes sit behind `Fast` depends on the backend and the GPU. At present there is one: the OpenGL backend on Vivante draws bilinear downscales of zero-copy BT.601 limited-range YUYV through the driver's YUV sampler. The environment variable is read when the processor is created, matches in any case, takes precedence over the setter, and logs a warning for a value it does not recognise. `ImageProcessor::convert_mode` (`ef_image_processor_convert_mode`, `ImageProcessor.convert_mode()` in Python) returns the mode in effect, which is `Accurate` on a processor without OpenGL. Python has a `ConvertMode` enum, and `set_convert_mode` takes a member, its name or its integer code.
- **Int8 proto interpolation in C (`libedgefirst_image`).** `ef_image_processor_set_int8_interpolation` selects how the OpenGL backend samples int8 proto textures, with the `EF_INT8_INTERPOLATION_NEAREST`, `EF_INT8_INTERPOLATION_BILINEAR` and `EF_INT8_INTERPOLATION_TWO_PASS` codes of the new `ef_int8_interpolation` enum.
- **Channel-first int8 protos on the CPU (`edgefirst-image`).** A processor forced to the CPU, or one without OpenGL, draws `ProtoData` with `ProtoLayout::Nchw` protos in `draw_proto_masks`; it returned `InvalidShape` before. On aarch64, `materialize_masks` at proto resolution and the default `draw_proto_masks` read channel-first int8 protos plane by plane with the NEON kernels, with int8 or float mask coefficients, in place of a scalar loop and a per-call transpose to channel-last.
- **The `reserved` CMA heap (`edgefirst-tensor`).** DMA-BUF allocation takes physically contiguous memory from `/dev/dma_heap/reserved` when there is no `/dev/dma_heap/linux,cma`: the kernel gives its default CMA area that name when the `cma=` command-line parameter sizes it, as on the Synaptics SL1680. Contiguous requests (`ImageDesc::with_contiguous(true)`) succeed there; ordinary requests come from the system heap, and from CMA first only where it is `linux,cma`. An error for a missing CMA heap names both paths. `scripts/with-dma-heap-layout.sh` has a `reserved` layout, which `make test-dma-layouts` runs.
- **Rockchip RK3588 on Debian (`edgefirst-image`).** The OpenGL backend runs on the RK3588's Mali-G610 with Arm's `libmali`, as the FriendlyElec CM3588 Plus Debian 13 image ships it, and imports DMA-BUF buffers zero-copy. F16 destinations render on the GPU and F32 destinations run on the CPU. The README's Rockchip RK3588 on Debian section lists every device node the HAL uses on the board, with recipes for other users, systemd services and containers, and BENCHMARKS.md has the board's results.
- **Synaptics SL1680 on Torizon OS (`edgefirst-image`).** The OpenGL backend runs on the SL1680's PowerVR Rogue GE9920. NV12 destinations render on the GPU at every size, except exact YUV copies, which run on the CPU. The README's Synaptics SL1680 on Torizon OS section lists every device node the HAL uses on the board, and covers the udev rule that gives the DMA heaps, the VPU's buffer manager `/dev/berlin-bm` and the NPU to the `video` group, with recipes for other users, systemd services, containers and TorizonCore Builder images.
- **H.264 on the Synaptics SL1680 (`edgefirst-codec`).** `VideoEncoder` and `VideoDecoder` drive the SL1680's VPU (`berlin-h1-venc`, `syna-v4g-vdec`). With read and write access to `/dev/berlin-bm`, `VideoEncoder::create_source` returns an image from `/dev/dma_heap/CMA-CUST-reserved` that the VPU reads in place (`Transfer::ZeroCopy`); other sources are copied. The decoder returns its own exported DMA-BUFs (`OutputMemory::Exported`), and decodes into an `OutputPool::Provided` pool whose buffers come from `CMA-CUST-reserved` or `system_cust`. Without that access the encoder copies every source and reports `Transfer::CpuCopy` from the start, and the decoder refuses a provided pool; the HAL logs once, at info level, which access it needs. The encoder writes the Baseline profile only, at a level the device chooses, whatever profile or level is asked for, and `EncoderInfo` reports both from the stream's first SPS. It drops the CPU cache lines of each bitstream buffer before the VPU first writes it, and copies a source whose two NV12 planes share one DMA-BUF.
- **`UnsupportedFeature::DmaBufImport` (`edgefirst-codec`).** `VideoDecoder::new` returns `CodecError::Unsupported(UnsupportedFeature::DmaBufImport)` for an `OutputPool::Provided` pool the device cannot import; the C API returns `ENOTSUP`.
- **NC1HWC2 outputs (`edgefirst-decoder`).** A schema output can carry `"layout": "nc1hwc2"`, the channel-blocked native output layout of Rockchip RKNN NPUs: `shape` is the physical `[N, C1, H, W, C2]` and `dshape` names the logical batch, channel, height and width axes, in that order, with the logical channel count, which may be less than `C1 * C2`. Per-scale split heads decode NC1HWC2 boxes, scores and mask-coefficient children, and NC1HWC2 protos, in place: only the anchors being decoded are read, and the padding channels are not. `SchemaV2::validate` rejects an NC1HWC2 output whose shape, dshape or channel count does not fit the layout, and returns `NotSupported` for one with a batch above 1 or per-channel quantization; the builder returns `NotSupported` for an NC1HWC2 output outside a per-scale split head or on a role it does not read. Score and mask-coefficient children with different channel counts are rejected. `schema::TensorLayout` is the new field's type. The block width is the shape's `C2`, 16 for RKNN int8 outputs and 8 for float16 ones. The layout describes the tensor an engine hands to the decoder: a model's `edgefirst.json` describes its logical outputs without `layout`, and the engine that binds an output in its native layout sets `layout` and the physical `shape` before building the decoder. A future layout whose physical rank equals the logical rank comes with a `schema_version` increase.
- **`join_axis` on logical outputs (`edgefirst-decoder`).** A logical output with physical children can carry `"join_axis"`, an index into its `shape`: the children, which carry no `stride`, are dequantized each with its own quantization and joined in declaration order along that axis, and the result is decoded as the logical output. This decodes a flat detection output split along its anchor axis, such as an RKNN model's `output0` split into one output per stride. When that output is a detection or segmentation output, the schema's only typed output besides an unsplit `protos` output without `padding` axes, the decoder reads each child in place, integer children with their own quantization and float16, float32 and float64 children in their own type, and runs NMS once over their candidates, without joining them. Segmentation masks and `ProtoData` use each detection's coefficients from its own child; with integer children, `decode_proto` returns float32 mask coefficients. `boxes` and `scores` outputs each joined along the anchor axis into the same parts, with a `mask_coefs` output joined the same way beside an unsplit `protos` output, are read in place the same way, each part's boxes, scores and mask coefficients with their own quantization: an RKNN model that keeps each logical output as one output per stride. `SchemaV2::validate` rejects `join_axis` on an output without children, outside the logical shape, with a child that carries `stride`, or with children that do not make up the logical shape. Without `join_axis`, children without `stride` are joined along the channel axis as before. `schema::LogicalOutput` has a public `join_axis: Option<usize>` field.
- **Unquantized per-scale children (`edgefirst-decoder`).** A per-scale child without a `quantization` block, such as a float16 output, is decoded as its `dtype`; the builder no longer requires `quantization.dtype` on it.
- **`rockchip` DMA heap layout.** `scripts/with-dma-heap-layout.sh` and `make test-dma-layouts` run with the `cma`, `cma-uncached` and `system` heaps of Rockchip kernels.
- **MM21 images (`edgefirst-tensor`, `libedgefirst_tensor`, `edgefirst.tensor`).** `PixelFormat::Mm21` is MediaTek's tiled NV12: 16x32-pixel luma tiles and 16x16-byte chroma tiles, each plane in a buffer of its own and padded to whole tile rows. It is built with `Tensor::from_planes` (`ef_tensor_from_planes` with `"MM21"`, `PixelFormat.Mm21` in Python), which checks the shared row stride and the padded plane sizes: each plane holds the stride times its padded row count from `PixelFormat::tile_padded_rows` (1088 luma and 544 chroma rows at 1080p), not times its visible height. The image keeps the row stride its planes were joined with, and `ef_tensor_plane_count` and `ef_tensor_plane_at` describe the two buffers. `PixelFormat::tile_layout` returns the tile geometry as a `TileLayout` (`TileLayout::MM21`), and `PixelFormat::tile_padded_rows` gives the padded row counts.
- **MM21 sources in convert (`edgefirst-image`).** `ImageProcessor::convert` takes `Mm21` sources to every destination it takes from `Nv12`. The OpenGL backend imports both planes as `R8` textures and detiles in the fragment shader, so a decoded frame converts without a copy; the CPU backend detiles into an NV12 scratch image first. `GlCacheStats::tiled` counts the plane imports.
- **MM21 decoding (`edgefirst-codec`).** The V4L2 H.264 decoder takes `MM21` CAPTURE buffers from a device that writes no NV12, such as MediaTek's `mtk-vcodec-dec`, and returns `Mm21` frames. `capabilities()` lists every format a V4L2 decoder writes.

### Changed

- **Test binaries check their own host.** Each Rust test binary checks the features it uses (DMA heap, GPU render node, G2D, CUDA runtime, nvJPEG, vivid) through the test-only `edgefirst-test-env` crate before its first test. A feature the host has must work, so its tests run and fail where they cannot; a feature the host lacks, or refuses this user, skips with a warning. `HAL_TEST_REQUIRE_<FEATURE>=1` is a lane's promise: a binary on a host that breaks it refuses to run with an `ENVIRONMENT:` line, which `scripts/on-target-run.sh` reports as the run's result. The Python tests apply the same rule to the DMA heap and the GPU. `.github/scripts/dma-heap-setup.sh`, `.github/scripts/vivid-setup.sh`, the `hal-preflight` binary, `HAL_ONTARGET_REQUIRE_GPU`, `HAL_ONTARGET_REQUIRE_DMA` and the `NO-GPU` and `NO-DMA` results are removed.
- **CPU image processing runs across the thread pool (`edgefirst-image`).** On the CPU backend, conversions from NV12, NV16, NV24, YUYV and VYUY to RGB and RGBA, from RGB and RGBA to NV12, and from RGBA to GREY run in row bands on the thread pool for images of 131,072 pixels and larger; YUYV and VYUY to NV12 does so on machines whose cores have equal capacity. Flip and rotation copy rows directly and run on the pool for large images. `draw_proto_masks` draws rows in parallel and reads channel-last protos contiguously. RGBA to BGRA is a single pass. Output is unchanged. The work runs on a thread pool whose worker count follows `RAYON_NUM_THREADS` (default: all cores); which pool is used is unspecified and may change.
- **CPU bilinear resize on cores of unequal capacity (`edgefirst-image`).** On a machine whose slowest core has under four fifths of the capacity of its fastest, such as the RK3588 or the MT8390, a two-axis bilinear resize runs its vertical pass in small row bands that idle threads take over, so the fast cores do more of the work. Output is unchanged, and machines with equal cores resize as before. The intermediate rows on such machines hold the crop's columns by the output height and are reported as `resize_rows` in `buffer_stats()`.
- **CPU mapping of a DMA-BUF tensor is kept (`edgefirst-tensor`).** A DMA-BUF tensor maps its buffer on the first `map` and keeps the mapping until the tensor is dropped, instead of mapping and unmapping on every call. A map made while another map of the tensor is live gets a mapping of its own, so two live maps have distinct addresses as before. `DMA_BUF_IOCTL_SYNC` still brackets every map.
- **Coded size from the SPS (`edgefirst-codec`).** On V4L2, `StreamInfo`'s coded size is read from the stream's SPS instead of the device's capture format, which some devices set to the visible size.
- **Schema outputs (`edgefirst-decoder`).** Breaking: `schema::LogicalOutput` and `schema::PhysicalOutput` have a public `layout: Option<TensorLayout>` field, and both, with `schema::TensorLayout`, are `#[non_exhaustive]`. Code outside the crate can no longer build them with a struct literal; parse them from JSON or update the fields of a parsed schema. A `match` over `TensorLayout` needs a wildcard arm.
- **Per-scale outputs that share a shape (`edgefirst-decoder`).** Per-scale children of different roles with one shape, such as the box and score children of an NHWC head with 64 classes or of an NC1HWC2 int8 head with 33 to 64, are bound as merged outputs are: the tensor named like the child, else the only one of its shape, else the one at its schema position when every output is passed. They were bound first-fit, so scores passed before boxes were silently swapped; tensors neither named nor passed in schema order are now an `InvalidConfig` error. `per_scale::apply_schema_quant` takes a tensor by name when several schema outputs share its shape, and returns `InvalidShape` when none carries the name; it gave every such output the first tensor of that shape.
- **Greedy NMS on NEON (`edgefirst-decoder`).** NMS tests each box against the boxes kept so far instead of every later box, in the f32 and FP16 kernels; a pass that stops at `max_det` reads no box after its last kept one. The kept boxes and their order are unchanged.
- **Prototype buffers are reused (`edgefirst-decoder`, `edgefirst-tensor`).** `Decoder::decode_proto` copies contiguous `i8`, `f32` and `f16` prototypes into a buffer that returns to the decoder when the `ProtoData` tensor is dropped; a decoder keeps at most two, and `Decoder::release_buffers` frees them while `ProtoData` already returned stays valid. A quantized frame without detections takes its zeroed prototypes from the held buffers. `edgefirst_tensor::TensorRecycler` is the new type that hands out such host-memory tensors, zero-filled through `tensor_zeroed`. The Python and C APIs allocate per decode as before.
- **Candidate selection (`edgefirst-decoder`).** Row-major float candidate filters run on the thread pool from 65,536 scores, the row argmax skips rows whose maximum is below the threshold, quantized candidates are ordered by a counting sort when their scores span few values, and ModelPack split decode of 8-bit outputs reads sigmoids from a 256-entry table. Results are unchanged. `Tensor::from_slice` copies once instead of zero-filling first.
- **Benchmarks.** Each `decode_pipeline_benchmark` cell decodes with one engine on a platform: V4L2 into a DMA-BUF where it decodes every test image, the CPU otherwise, and the `rgb_` cells always on the CPU; and `decoder/f32/decode_boxes` no longer times a buffer clone.
- **gpu-probe** lists every node in `/dev/dma_heap` with whether the process can read and write it, in place of a fixed list of names.
- **`GlCacheStats` has a `tiled` field and is `#[non_exhaustive]` (`edgefirst-image`).** Code outside the crate can no longer build the struct with a literal or match it exhaustively.
- **Intermediate textures of the OpenGL backend (`edgefirst-image`).** The OpenGL backend keeps up to four intermediate textures for the routes that render through one (packed RGB and NV12 destinations, and the two-pass routes to planar, grey and float destinations), each sized to a destination, instead of one texture grown to the largest destination seen. A convert into a small destination no longer clears a large texture after a convert into a large one. `release_buffers` frees them all. Pre-allocating the intermediate storage takes one convert per destination size.
- **Int8 prototype masks on OpenGL (`edgefirst-image`).** `draw_proto_masks` on the OpenGL backend uploads int8 protos four per texture layer: channel-last protos in every mode, and channel-first ones in the nearest and bilinear modes and, on Vivante and PowerVR, in the two-pass mode. Output is unchanged.
- **`view()` and `batch()` destinations on OpenGL (`edgefirst-image`).** On Linux a `view()`/`batch()` destination that spans whole rows of its parent, keeps the parent's row pitch and starts at a 64-byte aligned offset is imported on its own, at its own offset and size, so a convert into such a tile no longer scales with the parent's size. Each tile holds its own entry in the import cache.
- **YUYV downscale on Vivante (`edgefirst-image`).** A bilinear YUYV downscale into more than a third of the source's pixels converts unscaled into the RGBA staging image and resamples that.
- **Cropped sources on Broadcom V3D (`edgefirst-image`).** A cropped zero-copy `Rgba` or `Grey` source whose crop covers at most half the source is imported as its crop alone.
- **Int8 prototype mask default per GPU (`edgefirst-image`).** Int8 proto masks default to two-pass interpolation on Broadcom V3D, PowerVR and Mali GPUs and to bilinear elsewhere. `set_int8_interpolation_mode` still selects a mode explicitly.
- **Polling wait on Adreno (`edgefirst-image`).** On Linux, when the CPU wake-latency request is enabled and `/dev/cpu_dma_latency` cannot be written, the GL worker and the calling thread poll for a GPU operation's completion for up to 4 ms before they sleep. `EDGEFIRST_GL_SPIN_WAIT=on|off` overrides it on any GPU.

### Fixed

- **OpenGL imports of a re-tagged YUV buffer (`edgefirst-image`).** A zero-copy YUV source whose colorimetry changes between converts is imported again with its new matrix and range, where the earlier import was reused.
- **Tracked decoding of merged outputs (`edgefirst-decoder`).** `decode_tracked` and `decode_proto_tracked` decode a schema whose physical children are merged, such as ARA-2 `boxes_xy` and `boxes_wh` children, the way `decode` does. They read the children as the logical tensors and failed with `InvalidConfig` or `InvalidShape`.
- **Tracked masks on the per-scale and merge-program paths (`edgefirst-decoder`).** `decode_tracked` and `decode_proto_tracked` keep each segmentation mask, and each row of `ProtoData` mask coefficients, with its own box. The boxes with a live track come first, each with its mask, followed by the boxes of tracks this frame did not update, which have none, as on the other tracked paths. Masks were left in decode order while boxes were replaced by the tracker's active tracks.
- **ModelPack outputs with a `padding` axis in merged schemas (`edgefirst-decoder`).** In a schema whose physical children are merged, ModelPack outputs keep their `padding` axes, as schema lowering does, so ModelPack `boxes` such as `[1, N, 1, 4]` are found. Decoding failed with `InvalidShape`.
- **aarch64 Linux builds for glibc older than 2.30 (`edgefirst-image`).** The Adreno mapping hooks read the thread id through the `gettid` system call instead of glibc's `gettid()`, which glibc added in 2.30. A program built for an older glibc, such as a manylinux2014 wheel (glibc 2.17), failed to link with `undefined symbol: gettid` once link-time optimization merged the call into the standard library's weak reference.
- **Float destinations on GPUs that cannot import them (`edgefirst-image`).** Where the EGL display lists its importable DMA-BUF formats without the RGBA16F format, as on PowerVR, `GLProcessorThreaded::supported_render_dtypes` reports no F16 or F32 render, and F16 and F32 destinations are converted on the CPU. They failed with `EGL(BadMatch)`.
- **Packed sources wider than the PowerVR texture limit (`edgefirst-image`).** On PowerVR, a packed `Rgb` or `Yuyv` DMA-BUF source whose row is wider than `GL_MAX_TEXTURE_SIZE` bytes is not imported as an R8 view, and the convert falls back to the CPU. A 3840x2160 `Rgb` source failed with `OpenGl("0x502")`.
- **Mask draws on PowerVR (`edgefirst-image`).** A mask draw with no detections and no background now clears the destination when the previous draw did the same; the driver dropped the second clear. A mask draw into a packed `Rgb` DMA-BUF image renders into a texture and reads it back, since the driver writes only part of a 24-bit render target.
- **Uploaded NV sources after an imported one on PowerVR (`edgefirst-image`).** An NV12, NV16 or NV24 source in host memory converted after a DMA-BUF source now uploads into new luma and chroma textures; the driver kept sampling the imported planes, so the conversion was wrong.
- **DMA-BUF allocation log noise (`edgefirst-tensor`).** Where the GPU's render node does not import DMA-BUFs through DRM PRIME, as on PowerVR, the first refused import is logged at warn and the rest at debug, instead of a warning for every allocation.
- **SL1680 H.264 key frames (`edgefirst-codec`).** On the SL1680 every IDR carries the SPS and PPS, which the device writes only before the first, and a frame encoded with a forced key frame is an IDR; the device ignores the request while streaming, so the encoder drains and starts a new stream for it.
- **`check-single-home.sh` on a host without binutils.** Without `nm`, `readelf` or `c++filt` the script reported every exported C function as missing. It now prints which tools are missing and exits 2 before the symbol and link checks, and `scripts/on-target-run.sh` reports that as a skip with the reason.
- **Greyscale JPEGs on MediaTek (`edgefirst-codec`).** With MediaTek's `mtk-jpeg` decoder, a greyscale JPEG is decoded on the CPU under `Engine::Auto`, and `Engine::V4l2` refuses it with `CodecError::Unsupported`. The driver dereferenced NULL in the kernel and the JPEG decoder stayed unusable until a power cycle.
- **MJPEG encoding on MediaTek (`edgefirst-codec`).** With MediaTek's `mtk-jpeg-enc` encoder, `VideoEncoder::flush` returns only the encoded pictures, and the encoder keeps encoding after a flush. Each flush returned an extra picture, the size of a whole buffer and holding zeros or an earlier picture, and every picture after the first flush timed out.
- **Rockchip CMA heap names (`edgefirst-tensor`).** A physically contiguous DMA-BUF request tries the CMA heap as `linux,cma`, then `reserved`, then `cma`, the name Rockchip kernels use. Buffers declared `None` or `Write` try the uncached CMA heap as `linux,cma-uncached`, then `cma-uncached`. A heap node that exists but does not open is passed over for the next name, and the error when none opens names every path tried. On an RK3588, a contiguous request failed as if the board had no CMA heap, and buffers declared `None` or `Write` came from the cached system heap instead of uncached CMA.
- **`ef_tensor_builder_wrap` closed the caller's fd when it ran out of memory (`libedgefirst_tensor`).** When the tensor handle could not be allocated, `ef_tensor_builder_wrap` returned `NULL` with `ENOMEM` after closing the caller's fd, which its contract leaves open. A caller that then closed it, as `TensorDyn::from_fd` does in the C libraries and Python packages, closed the same number twice. The fd is now closed only once the handle exists.

## [0.42.1] - 2026-12-15

### Fixed

- **`tile_one` with a single-tile plan (`edgefirst-image`, `libedgefirst_image`, `edgefirst.image`).** When `plan_tiles` returned one tile, as it does for a frame that fits in a tile, `tile_one` into a tile-sized slot rendered through a view of the whole slot. It failed for a planar or semi-planar slot such as `PlanarRgb` or `Nv12`, and on OpenGL every slot other than a `u8` or `i8` DMA buffer in `Rgba`, `Bgra` or `Grey` was converted on the CPU. The tile now renders straight into the slot on the backend `convert` uses, so its pixels can differ from 0.42.0 by the rounding difference between the CPU and the GPU.

## [0.42.0] - 2026-12-07

### Added

- **CI lists skipped tests with their reasons.** The shared `test-report` action, which replaces `.github/scripts/test_warnings.py`, writes to each job's step summary the tests skipped at run time with their reasons, the tests not run (ignored, or filtered out by nextest) and the other `WARNING:` lines, with a warning annotation per distinct skip reason. Every `hal-full` test job and the hardware-test summary run it, and the shared Quick, Full and board jobs run it after their tests; board jobs also list each binary's counts and fail a binary that ran no tests. In `hal-full` it covers the Python, C-API, dynamic-backend, DMA-layout and macOS GPU Python tests. `ci-gate` lists every job's result, warns when a draft pull request skipped them all, and names the jobs a ready pull request skipped. `gl_concurrent_stress`, whose tests are all ignored, is no longer on the board list.
- **`make test-no-dma` and `make test-dma-layouts`.** `scripts/with-dma-heap-layout.sh` runs a command with `/dev/dma_heap` rebuilt, in a user and mount namespace, as one of seven layouts: no heap, a closed heap, a node that is not a heap, the system heap alone, a CMA heap alone, a broken CMA heap beside the system heap, and a broken uncached CMA heap beside a CMA heap. `make test-no-dma` runs the Rust, dynamic-backend, C-API and Python tests under each layout without a usable heap, with `HAL_TEST_REQUIRE_NO_DMA=1`, which fails a test of behaviour without a heap that finds one. `make test-dma-layouts` checks the memory, contiguity and errors of DMA allocations under every layout, against both tensor backends.
- **NV12 destinations in convert (`edgefirst-image`).** `ImageProcessor::convert` writes `Nv12` destinations from YUYV, VYUY, NV12, NV16, NV24, RGB, RGBA and Grey sources. Destinations can be single-plane or two-plane, and conversions can resize, crop, flip, rotate and letterbox. The destination's width and height must be even.
- **OpenGL NV12 destinations (`edgefirst-image`).** The OpenGL backend renders NV12 destinations into DMA-BUF (Linux) and IOSurface (macOS) images.
- **Soft declines (`edgefirst-image`).** `GLProcessorThreaded::set_soft_declines` controls whether the GL backend leaves conversions the CPU runs faster or exactly to a CPU fallback.
- **G2D soft declines (`edgefirst-image`).** `G2DProcessor::set_soft_declines` controls whether G2D leaves conversions the CPU runs exactly to a CPU fallback.
- **Fallback logging (`edgefirst-image`).** Every backend fallback is logged at info the first time for a conversion shape, and at debug afterwards.
- **CPU wake-latency request around GL operations (`edgefirst-image`, Linux).** On Adreno, `GLProcessorThreaded` holds a CPU latency request on `/dev/cpu_dma_latency` while a convert, flush or mask draw is in flight, so the cores relaying the GPU's completion do not enter deep idle states mid-operation. On the IQ-9075 a 30 fps YUYV 1080p to RGBA 720p convert takes 1.3 ms instead of 3.2–4.3 ms. `EDGEFIRST_GL_CPU_LATENCY=on|off` overrides the per-renderer default. The process needs write access to the device; without it the HAL logs once at info that GPU operations run with extra latency and that write access to `/dev/cpu_dma_latency` is needed for optimal performance, and runs as before. The README's Qualcomm Adreno on Linux section covers granting access to a group or user with a udev rule.
- **Planar IOSurface wrapping (`edgefirst-tensor`, macOS and iOS).** `TensorDyn::from_planar_iosurface` wraps a CoreVideo IOSurface as image tensors. A `420v` or `420f` surface becomes a multiplane NV12 tensor whose luma and chroma each wrap the surface at their plane's offset and row stride, whether or not the planes are contiguous. A `yuvs` or `yuvf` surface becomes one YUYV tensor and a `BGRA` surface one BGRA tensor, at the surface's row pitch. Any other pixel format returns `InvalidArgument` naming its FourCC, and a plane that does not hold its image or an NV12 surface with an odd width or height returns `InvalidShape`. The wrap does not set colorimetry; the caller sets it.
- **Planar IOSurface NV12 on ANGLE (`edgefirst-image`, macOS and iOS).** A multiplane NV12 source over a planar IOSurface is sampled plane by plane, luma as `GL_RED` and chroma as `GL_RG`, with hardware chroma sampling. NV12 conversions render into a multiplane NV12 destination over a planar IOSurface: luma into plane 0 and chroma into plane 1 at half width and height, leaving any padding between the planes untouched.
- **BGRA sources (`edgefirst-image`).** `ImageProcessor` and `CPUProcessor` convert `Bgra` sources (including BGRA IOSurfaces on macOS) to every destination they take from `Rgba`; GL declines BGRA sources so they run on the CPU.
- **Fenced tile batches (`edgefirst-image`, `libedgefirst_image`, `edgefirst.image`).** `ImageProcessor::tile_into_with_fence` renders every tile as `tile_into` does and returns the placements with an `Option<CompletionFence>`: one native fence for the whole batch instead of a CPU wait for the GPU. `None` means the tiles are complete. In C, `ef_image_processor_tile_into_fence` returns a sync-file fd in `*fence_fd` (`-1` when the tiles completed), and `ef_image_processor_tile_into_fence_handle` returns a Windows event handle in `*fence` (`NULL` when they completed). In Python, `ImageProcessor.tile_into_with_fence` returns `(placements, fence)`. The caller owns the fence.
- **Native completion fences on Linux (`edgefirst-image`).** `convert_with_fence` and `tile_into_with_fence` return a sync-file fd on Linux when the EGL display has `EGL_ANDROID_native_fence_sync` and `EGL_KHR_fence_sync`, as on Android. Without them, or when the export fails, the work completes and the fence is `None` as before.
- **Encoder sources (`edgefirst-codec`, `libedgefirst_codec`, `edgefirst.codec`).** `VideoEncoder::create_source` allocates a source tensor in the layout the encoder reads in place, so the encode needs no copy. In C it is `ef_video_encoder_create_source`, and in Python `VideoEncoder.create_source()`.
- **VideoToolbox H.264 engine (`edgefirst-codec`, macOS and iOS).** Feature `videotoolbox`, on by default. `Engine::VideoToolbox` encodes NV12 and YUYV and decodes to NV12, and `Engine::Auto` picks it there. A CoreVideo `420v`, `420f`, `yuvs` or `yuvf` source of the configured size may be read in place; it is when the session bounds its frame delay, which the hardware encoder does. Apple's software encoder doesn't, so there and for every other source the frame is copied. `EncoderInfo::transfer` reports the route. `encode()` never waits: it returns `CodecError::Timeout` and doesn't take the frame when eight in-place sources are in flight or eight copied frames are queued. Decoded pictures are VideoToolbox's own pixel buffers, lent as multiplane NV12 tensors, or copied into a provided pool. The encoder writes the source's colour description into the stream; a source tagged with a colour value CoreVideo cannot describe on the running platform, such as `ColorTransfer::Linear` on iOS, makes `encode()` return `CodecError::InvalidInput`.
- **`Colorimetry::with_height_defaults` (`edgefirst-tensor`).** Fills missing axes by the frame height, the rule `edgefirst-image` applies to untagged tensors.
- **Known issues index (`ISSUES.md`).** Lists the driver, OS, library and hardware bugs and slow paths the HAL works around. Each has a public GitHub issue with the `known-issue` label, and every file that carries its workaround links to it. `make lint` and CI warn when the links, `ISSUES.md` and the issues' states disagree.
- **Known-issue switches and probes (`edgefirst-tensor`, `edgefirst-codec`, `edgefirst-image`).** Feature `known-issues`, off by default, lets a workaround for an issue in `ISSUES.md` be switched off and builds the hardware probes that do so. With it, `edgefirst_tensor::known_issue::workaround_off` and `workaround_part_off` turn one workaround off, selected by `KNOWN_ISSUE_MODE`, `KNOWN_ISSUE` and `KNOWN_ISSUE_PART`; without it they always return `false` and the code they select is not built. The feature is for development and testing only: with a workaround off the library takes a path known to fail on some hardware or software versions, and those paths are not covered by tests. `known-issues/probes.json` lists the probes, and `scripts/known-issues-audit.sh` runs those that apply to a board and writes a report. Probes that can hang a board run only with `--allow-hang`.
- **Buffer statistics and release (`edgefirst-image`, `edgefirst-codec`, `libedgefirst_image`, `libedgefirst_codec`, `edgefirst.image`, `edgefirst.codec`).** `ImageProcessor` and `ImageDecoder` keep the intermediate buffers their calls need, each grown to the largest size a call has requested and reused after that. `buffer_stats()` lists them, with the backend that owns each, its name, its memory kind, the bytes it holds and how often it was allocated and used, and `release_buffers()` frees them. A dummy call at the largest size allocates them up front. In C they are `ef_image_processor_buffer_stats`, `ef_image_processor_release_buffers`, `ef_image_decoder_buffer_stats` and `ef_image_decoder_release_buffers`. In Python they are `ImageProcessor.buffer_stats()` and `release_buffers()`, and the module functions `edgefirst.codec.buffer_stats()` and `release_buffers()`, which act on the calling thread's decoder.
- **`BufferStats` and `BufferMemory` (`edgefirst-tensor`, `libedgefirst_tensor`).** `BufferStats` describes one retained buffer. `BufferMemory` names where its storage lives: `Heap`, `Shm`, `DmaBuf`, `GpuTexture`, or `DriverMapped` for a buffer a driver allocates and maps, such as a V4L2 OUTPUT buffer. `ScratchVec`, `ScratchImage` and `BufferCounters` implement the grow-only contract for the other crates. On Linux and in host memory, a `ScratchImage` view has the shape and row stride `TensorDyn::image` gives that size and format in the held memory, whatever the image held before. While its dtype, memory and access stay the same, the bytes a `ScratchImage` holds never decrease until it is released. In C they are `ef_buffer_stats` and `ef_buffer_memory`, declared in `tensor.h`.
- **Allocation failure errors (`edgefirst-tensor`, `edgefirst-image`, `edgefirst-codec`, `edgefirst-decoder`, `edgefirst-kernels`, `edgefirst-tracker`).** Each error type has an `AllocationFailed { bytes }` variant carrying the size requested, `usize::MAX` for a size that overflows. Allocations sized by an image, a tensor, a file, a model or a caller's array return it instead of ending the process. `TrackerError` is new, with this one variant. `edgefirst_image::Error` converts a codec allocation failure, and a codec's tensor allocation failure, to its own `AllocationFailed` instead of wrapping it in `Error::Codec`. The `edgefirst_tensor::alloc` module holds the fallible helpers the crates share.
- **Last-error size and message in every C library (`libedgefirst_tensor`, `libedgefirst_image`, `libedgefirst_decoder`, `libedgefirst_codec`, `libedgefirst_kernels`, `libedgefirst_tracker`).** Each library has `ef_*_last_error_message()` and `ef_*_last_error_bytes()`; after a failure with `errno` `ENOMEM`, the latter returns the size of the allocation that failed.
- **`ef_tensor_string_free` (`libedgefirst_tensor`).** Frees the strings `libedgefirst_tensor` returns.
- **Quiet panic hook in every C library (`libedgefirst_image`, `libedgefirst_decoder`, `libedgefirst_codec`, `libedgefirst_kernels`, `libedgefirst_tracker`).** The first guarded call installs a panic hook that logs the payload through `log` at `error` level instead of printing it; `EF_PANIC_VERBOSE=1` also runs the previous hook, as in `libedgefirst_tensor`.
- **Tiled accumulator merge (`edgefirst-decoder`).** `TiledFrameAccumulator::merge` and `merge_normalized` return the merged detections without consuming the accumulator; `finalize` and `finalize_normalized` call them.
- **`protocol::fill_c_byte_strides` (`edgefirst-tensor`).** Writes the strides of `protocol::c_byte_strides` into a caller's slice without allocating.
- **`Quantization::try_clone` (`edgefirst-tensor`).** Copies a quantization, returning `AllocationFailed` when its scales or zero-points cannot be copied.

### Changed

- **Memory of a tensor or image with no memory type (`edgefirst-tensor`, all bindings).** `Tensor::new`, `TensorDyn::new`, `Tensor::image` and `Tensor::image_desc` with no memory type allocate host memory (`TensorMemory::Mem`) on every platform, as `Tensor(shape)` in Python and `ef_tensor_builder_alloc` in C already did. They tried a DMA-BUF (a Linux DMA heap buffer, or an IOSurface on macOS and iOS) first. A DMA-BUF comes from `Some(TensorMemory::DmaBuf)`, `mem=TensorMemory.DMABUF` in Python, a contiguous or compressed image request, `Tensor::image_with_stride`, wrapping an existing buffer, or `ImageProcessor::create_image`, which is unchanged.
- **YUV destination colorimetry (`edgefirst-image`).** An untagged YUV destination is encoded with the colorimetry its height implies, and is tagged with it after the conversion, in Python too.
- **Same-size YUV-to-YUV conversion (`edgefirst-image`).** The conversion copies bytes only when both sides have the same matrix and range; otherwise it re-encodes. A VYUY destination that would need re-encoding returns `NotSupported`.
- **G2D YUV-to-YUV conversion (`edgefirst-image`).** G2D writes a YUV-to-YUV conversion in the source's matrix and range. When the destination's differ, G2D declines a destination tagged with them, and declines an untagged one under `ComputeBackend::Auto`, leaving it to the CPU. Under `ComputeBackend::G2d` or `EDGEFIRST_FORCE_BACKEND=g2d` it converts into the untagged destination and tags it with the source's colorimetry.
- **G2D even-size padding (`edgefirst-image`).** G2D rounds a chroma-subsampled blit up to even dimensions only with libg2d-dpu (i.MX 95), or when the loaded libg2d does not name its implementation. With libg2d-viv (i.MX 8M Plus) odd sizes are blitted as they are, so an odd-height NV12 blit with a destination rectangle stays on G2D.
- **Forced OpenGL (`edgefirst-image`).** `ComputeBackend::OpenGl` and `EDGEFIRST_FORCE_BACKEND=opengl` render conversions that `ComputeBackend::Auto` leaves to the CPU for speed.
- **Uploaded YUV sources on zero-copy GPUs (`edgefirst-image`).** On Mali, Adreno and V3D, the GL backend uploads and converts a YUYV source held in host memory or a PBO, and an NV source held in a PBO, where it used to leave them to the CPU. On Vivante those sources still go to the CPU, which is faster there.
- **GL program builds (`edgefirst-image`).** An `ImageProcessor` compiles each GL program the first time a conversion or draw needs it, not all of them when it is created. A program that fails to build declines only the conversions that use it; the others stay on GL.
- **BGRA destinations on OpenGL (`edgefirst-image`).** A BGRA destination in host memory or a PBO is rendered into a BGRA texture and read back as BGRA, without the CPU swapping red and blue. Where the driver cannot read BGRA back, the readback still swaps, and without `GL_EXT_texture_format_BGRA8888` the destination still renders into an RGBA texture.
- **Destination import fallbacks (`edgefirst-image`).** `ConvertStats::dst_import_fallbacks` also counts NV12 destinations converted on the CPU.
- **`convert_with_fence` on Linux (`edgefirst-image`).** On a display with `EGL_ANDROID_native_fence_sync`, it now returns `Some(fence)` instead of blocking. Until the fence signals, the destination is not ready and the GPU may still be reading the source: keep the source unmodified, and don't hand its buffer back to its producer (a V4L2 capture queue, for example), until then. A caller that read the destination straight after the call, or re-queued its source as soon as the call returned, must now wait on the fence it gets back, then close it. The same applies to `tile_into_with_fence` and the C and Python fenced entry points.
- **Deferred converts on every OpenGL route (`edgefirst-image`).** A deferred convert (`convert_deferred`, and the tiles of `tile_into` and `tile_one`) now leaves the GPU wait to the batch's single sync on the packed-RGB, planar, grey and NV12 multi-pass routes, the float routes and readbacks into PBO destinations, as the single-pass route already did. A readback into a host-memory destination still completes before the call returns.
- **NV12 conversion path (`edgefirst-image`).** `EDGEFIRST_NV_CONVERT_PATH=auto` takes the HAL's NV12 shader for single-plane NV12 sources on every GPU, Vivante included.
- **Busy V4L2 codec (`edgefirst-codec`).** A V4L2 codec that cannot be opened because it is busy or out of sessions returns `CodecError::Device` instead of `CodecError::NoDevice` when no other codec opens. A busy node counts as a codec only when its media controller describes it as one.
- **Two-plane tensors between Python packages (`edgefirst.tensor`, `edgefirst.image`, `edgefirst.codec`).** `__edgefirst_tensor__` raises `NotImplementedError` for a tensor whose chroma plane is a separate tensor (NV12M, chroma at an offset from `import_image`, a decoded frame or an encoder source), instead of exporting only its luma plane, which the receiving package misread. Such a tensor cannot yet be passed to another package: a `VideoDecoder` frame passed to `ImageProcessor.convert` or `tile_into` raises. Within one package it works as before.
- **VideoToolbox in the C API and Python bindings.** They include the VideoToolbox engine on macOS and iOS.
- **Packed DMA-BUF row stride (`edgefirst-tensor`, `edgefirst-image`).** On Linux, a packed image allocated as a DMA-BUF has a row stride that is a multiple of 64 bytes and of the pixel size. `Rgb` rows step by 192 bytes: a 600-wide `Rgb` image has a 1920-byte stride, where it had 1856. Strides of 1, 2, 4, 8 and 16-byte pixels are unchanged. G2D converts into every `Rgb` DMA-BUF the HAL allocates. `PixelFormat::dma_row_stride`, `PixelFormat::dma_row_alignment` and `DMA_ROW_ALIGNMENT` give the rule.
- **G2D first for unscaled RGBA conversions (`edgefirst-image`, i.MX).** In `ComputeBackend::Auto`, an unscaled conversion from an `Rgba` DMA-BUF into a `u8` or `i8` DMA-BUF tries G2D before OpenGL where G2D is exact and faster: into `Rgb` on the i.MX 8M Plus and i.MX 95, and into `Rgba` and `Bgra` on the i.MX 8M Plus. A 1080p `Rgba` to `Rgb` convert takes 7 ms instead of 15 ms on the i.MX 8M Plus. Scaled conversions and YUV sources still try OpenGL first.
- **Faster YUV and RGB conversions on Vivante (`edgefirst-image`, i.MX 8M Plus).** The OpenGL backend reads a YUYV source as pixel pairs, draws unscaled NV12 with a single nearest-sample program, and packs `Rgb` destinations in fewer texture reads. At 1080p, YUYV to `Rgba` takes 12 ms instead of 37 ms, NV12 to `Rgb` 18 ms instead of 52 ms, and `Rgba` to `Rgb` 15 ms instead of 37 ms.
- **G2D declines on i.MX (`edgefirst-image`).** G2D returns `NotSupported`, and the next backend converts, for blits the i.MX G2D libraries get wrong: a rotation or flip from `Rgba` into unpadded `Rgb` rows and an `Rgb` destination narrower than whole rows of its image on the i.MX 8M Plus, a rotation combined with a flip on the i.MX 95, and on the i.MX 95 a chroma-subsampled blit that starts at an odd pixel or is rotated or flipped with an odd edge. G2D also declines an `Rgb` destination that does not start on a 64-byte boundary on the i.MX 8M Plus, which libg2d refuses.
- **C return convention (`libedgefirst_tensor`, `libedgefirst_image`, `libedgefirst_decoder`, `libedgefirst_codec`, `libedgefirst_kernels`, `libedgefirst_tracker`).** Breaking: every entry point runs under a guard. A failure returns `-1` or `NULL` with `errno` set, `ENOMEM` for an allocation; a caught panic returns the same with `errno` `EIO` and the last-error message `"internal error"`; a success leaves `errno` as the caller set it. On Windows a failure sets the C runtime's `errno` and then `SetLastError`. The ABI versions are now: tensor 3, image 6, decoder 5, codec 4, kernels 2, tracker 2.
- **C last-error functions (`libedgefirst_codec`, `libedgefirst_kernels`).** Breaking: `ef_codec_last_error` is removed; use `ef_codec_last_error_message`. `ef_kernels_last_error` is renamed `ef_kernels_last_error_message`. A panic in `libedgefirst_kernels` sets `errno` `EIO` instead of `EINVAL`.
- **`ef_tensor_name` (`libedgefirst_tensor`).** Breaking: the returned string is freed with `ef_tensor_string_free` instead of `free(3)`. It returns `NULL` with `errno` `ENOMEM` when the copy cannot be allocated, and a NUL byte in the name comes back as `?`.
- **`PboTensor::from_pbo` deletes the buffer on error (`edgefirst-tensor`).** Every error deletes the GL buffer through the given `PboOps`, so a failed PBO image creation no longer keeps GPU memory until the context is destroyed; callers must not delete it again.
- **`size_t` in the C headers (`libedgefirst_tensor`, `libedgefirst_image`, `libedgefirst_decoder`, `libedgefirst_codec`, `libedgefirst_tracker`).** Sizes, counts and lengths are declared `size_t` instead of `uintptr_t`, as `libedgefirst_kernels` already declared them, including `ef_merge_config.max_det` and `ef_tile_placement.index` and `count` in `edgefirst/detect.h`. The two types have the same width on every supported target, so the ABI is unchanged; C code that passes a `uintptr_t *` where a `size_t *` is now declared may need a cast or a type change.
- **`ef_codec_save_jpeg` (`libedgefirst_codec`).** Encodes on the CPU engine of `ImageEncoder` into memory, then writes the file. A failed encode writes no file, and an encode that cannot grow its output returns `ENOMEM` with the size in `ef_codec_last_error_bytes()`.
- **`ef_tensor_from_d3d11_texture` names (`libedgefirst_tensor`, Windows).** A `name` that is not UTF-8 returns `NULL` with `errno` `EINVAL` instead of importing the texture unnamed.
- **Image C API (`libedgefirst_image`).** Breaking: `ef_align_width_for_pixel_format` returns 0 with `errno` `EINVAL` for a `NULL` or unknown format or an unknown dtype. `ef_mask_list_data` returns a non-`NULL` pointer for an empty list. An allocation failure sets `ENOMEM`; an `InvalidArgument`, `InvalidSize`, `InvalidShape` or `ShapeMismatch` tensor error `EINVAL`; a `NotImplemented` tensor error and `ForcedBackendUnavailable` `ENOTSUP`; an I/O error whose OS error code is 0 `EIO` instead of 0.
- **Decoder C API (`libedgefirst_decoder`).** Breaking: a caught panic leaves `*err_out` untouched. `ef_tiled_frame_accumulator_is_complete` and `ef_tiled_frame_accumulator_remaining` return `EINVAL` for an accumulator already finalized. A failed `ef_tiled_frame_accumulator_finalize` keeps the pushed tiles, so the call may be made again. `ef_decoder_decode_proto` returns `NULL` with `errno` unchanged when the model has no prototypes; set `errno` to 0 before the call to tell that apart from a failure. `ef_detect_box_list_data` and `ef_segmentation_list_data` return a non-`NULL` pointer for an empty list, so `NULL` always means a failure. `ef_segmentation_list_data` returns `EACCES` for a mask not declared CPU-readable and `ENOMEM` when its views cannot be allocated, and `ef_segmentation_to_mask` returns `EACCES` for a mask not declared CPU-readable.
- **Video queues on `ENOMEM` (`libedgefirst_codec`).** No event or access unit is lost when an output queue cannot grow. When `ef_video_decoder_decode`, `ef_video_decoder_flush` or `ef_video_encoder_flush` cannot grow its queue for the batch it produced, it holds the batch and returns 0. While a held batch cannot be queued, the next decode, encode or flush returns -1 with `ENOMEM` before it calls the codec; pulling with `ef_video_decoder_next_event` or `ef_video_encoder_next_packet` makes room and releases the held batch. `ef_video_encoder_encode` also returns `ENOMEM` before the frame is encoded when the queue has no room for its access unit: pull access units, then encode the frame again.
- **Tracker C API (`libedgefirst_tracker`).** Breaking: functions that returned an `errno` code return `-1` with `errno` set. `ef_bytetrack_update` returns `NULL` with `errno` `ENOMEM` when the frame's storage or its track list cannot be allocated, with the size in `ef_tracker_last_error_bytes()`. Every failure leaves the tracker unchanged, so the frame may be submitted again.
- **Fallible Rust APIs (`edgefirst-tensor`, `edgefirst-image`, `edgefirst-codec`, `edgefirst-decoder`, `edgefirst-kernels`, `edgefirst-tracker`).** Breaking: these return `Result` where they returned the value: `Tensor::quantization` and `TensorDyn::quantization` (`Result<Option<&Quantization>>`); `TensorDesc::len` (`Result<u64>`, `InvalidShape` when the count overflows `u64`); `protocol::c_byte_strides` (`Result<Vec<i64>>`); `BlobView::shape` and `BlobView::strides`, and `write_strings` and `write_plane`; `edgefirst_image::tile_grid`; `edgefirst_codec::capabilities`; `edgefirst_kernels::prim::grids::make_anchor_grid` (`Result<AnchorGrid>`, the same pair of arrays); `Tracker::update` and `Tracker::get_active_tracks`; `ConstantVelocityXYAHModel2::gating_distance` (a `Vec` instead of a `DVector`); the decoder's `TiledFrameAccumulator::new`, `push_tile`, `finalize` and `finalize_normalized`, `merge_tiled_detections`, `dequantize_ndarray`, the `nms_*`, `postprocess_*` and candidate helpers, `postprocess_modelpack_split_float` and `modelpack_segmentation_to_mask`.
- **`BlobError::AllocationFailed` (`edgefirst-tensor`).** Breaking: `BlobError` has an `AllocationFailed { bytes }` variant, returned when the parsed records cannot be allocated, with `usize::MAX` for a size that overflows. A `match` over `BlobError` needs an arm for it.
- **Attention scratch overflow (`edgefirst-kernels`, `libedgefirst_kernels`).** `AttentionI8Plan::scratch` returns `KernelError::AllocationFailed { bytes: usize::MAX }` instead of `InvalidArgument` when the scratch size overflows `usize`, and `ef_attention_scratch_new` returns `ENOMEM` with `ef_kernels_last_error_bytes()` at `SIZE_MAX` instead of `EINVAL`.
- **Python errors (`edgefirst.tensor`, `edgefirst.image`, `edgefirst.codec`, `edgefirst.decoder`, `edgefirst.kernels`, `edgefirst.tracker`).** An allocation that fails raises `MemoryError("cannot allocate N bytes")`, and a panic raises `RuntimeError("internal error")`, instead of `PanicException`, `RuntimeError` or ending the process. A `Tensor` whose shape overflows the byte size raises `MemoryError`. `Rotation.degrees_clockwise` raises `ValueError` for an angle that is not a multiple of 90.
- **Model configuration allocation failures (`edgefirst-decoder`, `libedgefirst_decoder`, `edgefirst.decoder`).** An ONNX metadata entry, a ZIP trailer or a ZIP trailer entry that cannot be read into memory returns `ModelConfigError::Schema(DecoderError::AllocationFailed { bytes })`, with the message `cannot allocate N bytes`, instead of ending the process or, for a trailer entry, skipping it; in C `ef_model_config_resolve` sets `ENOMEM` with the size in `ef_decoder_last_error_bytes()`, and in Python it raises `MemoryError`. This holds whether or not the bytes are declared ONNX. A ZIP trailer entry that inflates to more or fewer bytes than it declares is skipped.
- **DMA-BUF allocation failure (`edgefirst-tensor`, Linux).** A DMA heap's `ENOMEM`, from the contiguous request, the system heap or the CMA fallback, is `AllocationFailed` instead of `IoError`.
- **Shared-memory tensors (`edgefirst-tensor`, Linux).** A shared-memory tensor reserves its pages when it is created: a filesystem without room returns `AllocationFailed` at creation instead of raising `SIGBUS` on a later write.

### Removed

- **`EDGEFIRST_TENSOR_FORCE_MEM` (`edgefirst-tensor`).** The variable is no longer read; a tensor with no memory type is host memory.
- **`ColorimetryMode` (`edgefirst-image`).** `ColorimetryMode`, `ImageProcessorConfig::colorimetry`, `ImageProcessor::set_colorimetry_mode` and `EDGEFIRST_COLORIMETRY` are removed. NV12 conversion always applies the source's own colorimetry, so the setting no longer changed any conversion path.

### Fixed

- **DMA requests larger than physical memory (`edgefirst-tensor`, Linux).** A DMA-BUF allocation larger than the machine's memory went to the system DMA heap, which allocated it page by page until the kernel's OOM killer ended other processes. It fails with `Error::AllocationFailed` without opening a heap.
- **Separate chroma planes in the C libraries and Python packages (`libedgefirst_image`, `libedgefirst_codec`, `edgefirst.image`, `edgefirst.codec`).** An NV12 or NV16 image whose chroma is a tensor of its own with no recorded row stride, such as one imported with `ImageProcessor.import_image(..., chroma_fd=...)` and no `chroma_stride`, read its chroma at a row stride equal to the chroma buffer's size. Converting it failed on the CPU, and OpenGL uploaded it instead of importing it. The chroma is read at the image's width, as in Rust.
- **OpenGL mask draws and converts on one `Rgb` DMA-BUF image (`edgefirst-image`).** A `draw_decoded_masks` or `draw_proto_masks` call on a packed `Rgb` DMA-BUF image that a convert had written, or a convert into one a draw had used, rendered into the other call's import of the image, which has a different size and pixel layout, and wrote the wrong bytes. Each call imports the image in its own layout.
- **CPU rotation and flips into padded rows (`edgefirst-image`).** `CPUProcessor` writes a rotated or flipped image at the destination's row stride; into a destination with padded rows, such as a DMA-BUF whose natural row is not 64-byte aligned, it wrote the rows back to back and sheared the image. A 90 or 270-degree rotation combined with a flip into a non-square destination converts instead of failing.
- **OpenGL rotation with a flip (`edgefirst-image`).** With a 90 or 270 degree rotation, OpenGL mirrored the other axis.
- **OpenGL unscaled source crops (`edgefirst-image`).** An unscaled crop at an offset into a wide source was up to 20 levels off on Mali at 1920 pixels wide, and 1 level off on Adreno and V3D; it copies the source exactly on every GPU.
- **YUYV DMA-BUF sources on OpenGL (`edgefirst-image`).** OpenGL converts a YUYV DMA-BUF source with the source's own matrix and range on every GPU, scaled or not. Unscaled on Mali it was up to 47 levels off; resized on Vivante, a 1080p BT.709 frame had 44% of values more than 2 levels off, up to 16. Both are within 1 level of the exact conversion unscaled, and fewer than 1% of values differ from the CPU by more than 2 levels when resized.
- **CPU `Rgb` to `Rgba` alpha on aarch64 (`edgefirst-image`).** The last `width % 16` pixels of each row had alpha 0; they are opaque.
- **YUV encoder rounding (`edgefirst-image`).** RGB to YUYV and NV16 conversions, and YUV letterbox fills, no longer wrap a Y, U or V value that rounds to 256 to 0.
- **Letterbox at odd edges (`edgefirst-image`).** In a letterbox from an RGB, RGBA or YUV source into NV16 or YUYV, the chroma pair that straddles an odd edge of the placed image is encoded from its two pixels instead of being overwritten by the fill colour. In YUYV, the image's last column is no longer replaced by the fill colour when the placed image starts on an odd column.
- **Semi-planar images at an odd width one short of the row alignment (`edgefirst-tensor`).** An NV12, NV16 or NV24 image tensor on an IOSurface, AHardwareBuffer or D3D11 texture now always records its row stride, so `map()` spans the whole buffer. A 639-wide JPEG decoded into such a tensor failed with `destination buffer … < required`.
- **IOSurface pins and backing pitch at a plane offset (`edgefirst-tensor`, macOS and iOS).** A host pin of an IOSurface tensor that starts at a plane offset begins at that offset instead of at the surface base. A planar IOSurface wrapped as a tensor no longer takes the surface's meaningless whole-surface bytes per row as its backing pitch.
- **Letterbox pad on BGRA destinations (`edgefirst-image`).** The CPU letterbox pad on `Bgra` destinations now comes out in the requested colour; red and blue were swapped.
- **GPU lockup on Vivante (`edgefirst-image`, i.MX 8M Plus).** NV12 sources no longer go through the driver's external sampler, which could lock up the GPU until a reboot after a Grey or NV12 destination was rendered. Single-plane NV12 uses the HAL's NV12 shader, and `EDGEFIRST_NV_CONVERT_PATH=sampler` is refused on Vivante with a warning. The GL backend declines multiplane NV12 and NV16 sources on Vivante, with a warning, and the next backend converts them.
- **Crashes on Qualcomm Adreno (`edgefirst-image`, Linux).** Releasing an EGLImage could crash any thread of the process: the Adreno EGL driver unmapped one of its 16 KiB mappings twice, which could remove memory another thread had mapped in between. The GL backend now drops the driver's second unmap.
- **Mesa llvmpipe crashes (`edgefirst-image`, Linux).** With `EDGEFIRST_ALLOW_SOFTWARE_GL=1`, converting into a DMA-BUF destination whose row pitch is not a multiple of 16 bytes, or whose buffer has too few spare rows, no longer crashes llvmpipe.
- **`tile_into` beside another processor (`edgefirst-image`).** On drivers where the HAL serializes GL across processors (Vivante, Adreno on Linux, ANGLE and virtualized GPUs), another processor's GL could run between the draws of a `tile_into` batch and corrupt its tiles. A batch now renders its tiles and syncs them in one turn on the GL lock, and a worker completes its deferred draws before it releases the lock, so a separate `convert_deferred` on those drivers is complete when it returns. On those drivers a call that fails returns its error only after the GPU has finished writing the destination.
- **Zero-copy tiles on macOS (`edgefirst-image`).** Every tile of a `tile_into` or `tile_into_with_fence` batch into an IOSurface renders into the parent surface. The second and later tiles were read back through a CPU mapping, because re-binding the parent failed with `BadAccess`. A source IOSurface sampled by several converts in one batch is bound once.
- **GPU destinations through the shared tensor library (`edgefirst-tensor`, macOS and iOS).** In the Python bindings and the C libraries, a draw or convert into a newly allocated IOSurface destination could render into an earlier destination that had since been freed, leaving the new one untouched. Each IOSurface tensor is now identified by its surface.
- **G2D on the i.MX 8M Plus (`edgefirst-image`).** `libg2d` stays loaded for the life of the process, and opening and closing G2D contexts takes a process-wide lock. Unloading the library while its OpenCL helper threads were still running could crash the process.
- **V4L2 decoder resolution change (`edgefirst-codec`).** The H.264 decoder no longer stalls at a mid-stream resolution change when the driver reports the change with the last buffer of the old resolution, as `msm_vidc` on the IQ-9075 does.
- **V4L2 encoder source layout (`edgefirst-codec`).** The H.264 encoder refused NV12 sources whose row stride or height padding differed from the device's (1080p and 320x240 on the IQ-9075), and crops on one-plane NV12 devices. It now copies such sources into a buffer in the device's layout. A source from `create_source` is read in place.
- **V4L2 encoder sessions (`edgefirst-codec`).** Dropping or resetting an encoder frees its buffers before it closes the device. `msm_vidc` on the IQ-9075 kept every encoder session closed with buffers allocated, and refused new ones after 32.
- **Two-plane tensors in Python calls that release the GIL (`edgefirst.image`, `edgefirst.codec`).** Within one package, `ImageProcessor.convert`, `convert_with_fence`, `convert_deferred`, `tile_into`, `tile_into_with_fence` and `VideoEncoder.encode` read a tensor whose chroma plane is a separate tensor as a one-plane image two thirds of its height. They now use it as it is, holding the GIL for the call.
- **G2D blits past an odd-sized destination (`edgefirst-image`).** With libg2d-dpu, a chroma-subsampled G2D blit into an odd-height or odd-width destination `view()`, or into a letterbox placement with an odd width, no longer writes one row or column outside it; G2D declines it and the next backend converts it.
- **G2D BGRA destinations (`edgefirst-image`).** G2D converts RGBA, YUYV, NV12 and BGRA sources into BGRA destinations. Every such conversion used to fail in G2D with `InvalidFormat("BGRA")` and fall back to the next backend.
- **Allocation failures and panics ending the process (all crates).** An allocation a call cannot make, or a panic inside a C entry point or Python method, returns an error instead of aborting the process or unwinding into C. The dependency calls that can still end the process when an allocation fails are listed under "Calls that can still end the process" in each crate's `ARCHITECTURE.md`.
- **Buffers reused across sizes (`edgefirst-image`, `edgefirst-codec`).** `ImageProcessor` and `ImageDecoder` keep their internal buffers between calls; each grows to the largest size requested and is reused for smaller requests, instead of being reallocated per call or whenever the size changes. The OpenGL source upload, prototype and segmentation textures are reallocated when their dimensions change, and render targets when the format changes.
- **ByteTrack boxes with fewer than four columns (`edgefirst.tracker`).** `ByteTrack.update` raises `ValueError` instead of panicking.
- **Position-only gating distance (`edgefirst-tracker`).** `gating_distance` with `only_position` set returns the distances instead of panicking.
- **EGL procedure names with a NUL (`edgefirst-egl`).** `Instance::get_proc_address` returns `None` for a name with an interior NUL instead of panicking.
- **`ef_tensor_from_planes` with one handle for both planes (`libedgefirst_tensor`).** Passing the same tensor as `luma` and `chroma` returns `NULL` with `errno` `EINVAL` instead of freeing the tensor twice and aborting.
- **Caller strings in C error messages (`libedgefirst_tensor`, `libedgefirst_image`, `libedgefirst_decoder`).** A format name, file path, or override key or value that a message repeats is cut to its first 64 bytes, as `libedgefirst_codec` already did.
- **`ef_codec_save_jpeg` with padded rows (`libedgefirst_codec`).** `ef_codec_save_jpeg` writes images whose rows are padded, such as DMA-BUF RGB, correctly, where it wrote them sheared.
- **Alternating mask kinds on OpenGL (`edgefirst-image`).** Drawing a ModelPack segmentation after an instance-segmentation mask on the same `ImageProcessor`, or the reverse, failed with GL error `0x502` or drew no mask; both draw.
- **OpenGL conversion after a float render (`edgefirst-image`).** A conversion into a DMA-BUF destination that follows a float conversion into a PBO destination used to render into the float conversion's target and leave its own destination unchanged when an earlier conversion had already rendered into that destination; it now renders into its own destination.

## [0.41.0] - 2026-11-16

### Added

- **`DecodeDtype::native()` and `Decoder::decode_dtype()` (`edgefirst-decoder`).** `native()` is the dtype a builder decodes in when none is set: `F16` on a CPU with FP16 arithmetic (AArch64 `fphp`/`asimdhp`, such as the Cortex-A55, A76 and A78), `F32` on any other. `decode_dtype()` reports the dtype a per-scale decoder uses.
- **`decoder_benchmark` section `Per-Scale-Dtype`.** F32 against F16 decode on the captured yolov8n, yolo11n and yolo26n frames at a deployment and a validation threshold, with the mean time inside each tracing span; `--filter <text>` selects cases.
- **Codec engines and capabilities (`edgefirst-codec`).** `Codec` names the image and video formats (`Jpeg`, `Png`, `H264`, `Mjpeg`, `Hevc`, `Vp8`, `Vp9`, `Av1`) and `Engine` what runs them (`Auto`, `V4l2`, `MediaFoundation`, `VideoToolbox`, `NvJpeg`, `Cpu`). `EncoderConfig` and `DecoderConfig` gain an `engine` field, `new(codec, ..)` constructors and `with_engine`; `ImageDecoder` gains `set_engine` and `engine`. `Engine::Auto` keeps today's choice; a named engine is used alone and fails with `CodecError::Unsupported(UnsupportedFeature::Codec { .. })` for a codec it cannot run, or `CodecError::NoDevice` when this platform or build lacks it. `EDGEFIRST_CODEC_ENGINE` lists, in order, the engines `Auto` may use. `capabilities()` lists each engine's devices, codecs, directions, pixel formats, hardware or software, and best-case `Transfer` (`ZeroCopy`, `GpuCopy`, `CpuCopy`).
- **`ImageEncoder`: JPEG still images from tensors (`edgefirst-codec`).** `encode` and `encode_into` write NV12, NV16, YUYV, Grey, RGB and RGBA tensors at any row stride as JPEG on the CPU, or on a V4L2 hardware JPEG encoder for DMA-BUF sources; `set_quality` (1 to 100, `DEFAULT_JPEG_QUALITY` 85) and `set_engine`.
- **MJPEG in `VideoEncoder` and `VideoDecoder` (`edgefirst-codec`).** `Codec::Mjpeg` encodes on V4L2 JPEG encoders (`EncoderConfig::quality`) and decodes on the V4L2 JPEG decoder and on Media Foundation (NVIDIA's MJPEG decoder on the GPU, otherwise Microsoft's), one JPEG picture per call, following size changes. Windows has no MJPEG encoder, so MJPEG encoding there is `Unsupported`.
- **Codec C API for engines, capabilities, JPEG encoding and video (`libedgefirst_codec`).** `ef_codec_capabilities_new` lists what this machine's engines do; `ef_image_decoder_set_engine` picks the JPEG decoder; `ef_image_encoder` encodes JPEG from a tensor; `ef_video_encoder` (configured through `ef_video_encoder_config`) encodes H.264 and MJPEG from tensors, and `ef_video_decoder` decodes them into `ef_video_frame`s whose pictures are tensors, from a pool the decoder allocates or the caller provides. Encoded access units and decoder events are pulled one at a time. `ef_codec_last_error` gives the reason for the calling thread's last failure. On Windows the library now includes the Media Foundation engine. `ef_codec_abi_version` is 3.
- **`TensorDyn::as_raw` (`edgefirst-tensor`, dynamic backend).** Lends a tensor's C handle without giving up ownership, for C APIs that pass a tensor they keep.
- **Python API for engines, capabilities, JPEG encoding and video (`edgefirst.codec`).** `capabilities()` lists what this machine's engines do, as `Capability` values naming the `Engine`, `Codec`, `Direction`, pixel formats and `Transfer`. `ImageEncoder` encodes JPEG from a tensor of any `edgefirst.*` package. `VideoEncoder` encodes H.264 and MJPEG to `EncodedFrame`s and reports its `EncoderInfo`; `VideoDecoder` decodes them into `Frame`s, which are `Tensor`s over the decoder's pool whose buffer goes back when the frame is no longer referenced, alongside a `StreamInfo` when the stream's format becomes known or changes. A decoder can also write the caller's own tensors. `access_units()` splits an H.264 byte stream. Codec failures raise `CodecError` subclasses (`NoDeviceError`, `UnsupportedError`, `PoolExhaustedError`, `CodecTimeoutError`, `InvalidConfigError`, `InvalidInputError`, `InvalidDataError`). Encoding and decoding release the GIL. On Windows the wheel now includes the Media Foundation engine.
- **`TensorDyn::share` (`edgefirst-tensor`, dynamic backend).** A second owner of the same tensor handle.
- **Transfer reporting for open streams (`edgefirst-codec`).** `VideoEncoder::info()` returns an `EncoderInfo` (engine, device, hardware, how sources reach the encoder); `StreamInfo` gains `engine` and `transfer`; `VideoDecoder::engine()`.
- **H.264 encode and decode on Windows (`edgefirst-codec`, `media-foundation` feature, on by default).** `VideoEncoder` and `VideoDecoder` run on the Media Foundation H.264 transforms: the GPU's encoder (NVENC, Quick Sync, AMF, or Microsoft's DX12 encoder) where the driver registers one, otherwise Microsoft's software encoder, and Microsoft's decoder on the GPU (DXVA). Pixels stay on the GPU: an encoder reads native NV12 D3D11 tensors in place, or a GPU copy of them when the source is cropped or the encoder holds frames, and each decoded picture is copied GPU to GPU into a pool of NV12 D3D11 tensors with a recorded fence value. Without DXVA or a D3D11 device the transforms fall back to system memory. `EDGEFIRST_CODEC_MF_ENCODER` and `EDGEFIRST_CODEC_MF_DECODER` select transforms by name, `hardware` or `software`. `mfplat.dll` is loaded at run time, so the crate still loads on Windows N editions, where the codecs report `NoDevice`. On Windows a provided decoder pool must hold NV12 images of the stream's visible size.
- **`model.end2end` in the decoder schema (`edgefirst-decoder`).** `SchemaV2` reads `end2end` from the schema's `model` block (`schema::ModelSpec`). `false` on a `decoder_version: yolo26` model selects the decoder's NMS path for the export made without embedded NMS, whose head is the YOLOv8 one; `true` makes a `yolo26` head that is not end-to-end an error.
- **`D3d11ImageLayout::is_native_nv12()` and `mapped_rows()` (`edgefirst-tensor`).** Whether a texture tensor is a native two-plane NV12 texture, and how many rows a CPU map of it has (1.5 times `texture_height` for native NV12); with `d3d11_layout::DXGI_FORMAT_NV12` and `d3d11_layout::combined_semi_planar_layout`.

### Changed

- **Comments, messages and documentation state what the code does.** Comments and doc comments across the repository lose their reasons, decision history, measurements and plan, ticket and pull-request labels; public API documentation keeps the caller's contract. Assert, log and error messages lose issue and ticket references, so their text changes. The Markdown documents lose version-keyed notes and histories.
- **`scripts/check-single-home.sh` output and options.** Each result prints as `PASS` or `FAIL` with its description, without a gate id. `G13_MIN_TESTS` is renamed `DIFFERENTIAL_MIN_TESTS`. `--on-target` skips the footprint, Miri and Python-extension checks; `scripts/on-target-run.sh` runs the script with it and uses its exit status. The differential workflow's job is named `Backend comparison (static vs. dynamic, test for test)`.
- **The per-scale decoder decodes in F16 on FP16 CPUs by default (`edgefirst-decoder`).** A `DecoderBuilder` that is not given `with_decode_dtype` now uses `DecodeDtype::native()` instead of `F32`, so on a Cortex-A55/A76/A78 the boxes and scores of a per-scale model are f16-rounded: about a quarter pixel at 640 and 1e-4 in score against `F32` on the Model Zoo yolov8n, yolo11n and yolo26n smart exports. `with_decode_dtype(DecodeDtype::F32)` restores the previous output, as does `EDGEFIRST_DECODER_FORCE_KERNEL=neon` for the C and Python bindings. Other CPUs keep `F32`.
- **`DecodeDtype` covers boxes and scores only.** Mask coefficients and protos of a per-scale segmentation model are decoded to f32 in either dtype, so an `F16` decode no longer rounds them to f16 and widens them back, and the `decoder.per_scale_run.widen_f32` span is gone. `F16` boxes and scores reach the candidate filter and NMS without a widening pass.
- **FP16 NMS for `F16` decodes.** On a CPU with FP16 arithmetic, an NMS pass over more than 64 boxes (one class's boxes under class-aware NMS) of an `F16` per-scale decode tests eight boxes per vector in FP16 on box centres and sizes, which keeps the extent of a small box wherever it lies; a pair within about 2⁻⁹ of the IoU threshold may be decided differently than in f32. Smaller passes, a pass holding a box too thin for f16 areas, and every other decode path keep the f32 tests.
- **Faster candidate filter and NMS (`edgefirst-decoder`).** Class-aware NMS over more than 64 boxes runs each class on its own and skips the cross-class tests, with the same detections; float candidates are sorted by a packed key instead of a parallel sort; the multi-label filter scans contiguous row-major scores in one pass; 8-bit per-scale scores are read from a 256-entry table built by the score kernel; and the score prefilter prefetches the rows it gathers. On an i.MX 95 (Cortex-A55) a multi-label validation decode at a 0.001 threshold of a captured yolov8n frame (1,380 candidates) takes 1.5 ms in F16 and 1.6 ms in F32, from 3.6 ms; a dense 640x640 80-class per-scale decode takes 0.6 ms, from 1.1 ms.
- **Image decoding errnos in C (`libedgefirst_codec`).** `ef_image_decoder_decode_into` and `ef_image_decoder_decode_file_into` answer `EBADMSG` for data that is not a decodable image, `ENOTSUP` for an unsupported feature or format, and `ENOENT` for a missing file, where they answered `EIO`.
- **`VideoCodec` is deprecated in favour of `Codec` (`edgefirst-codec`).** It remains as an alias, so `VideoCodec::H264` still compiles. `CodecError::Unsupported` now displays as `unsupported: ...` rather than `unsupported image feature: ...`, since it also reports codecs an engine cannot run.
- **NV12 D3D11 tensors are native two-plane textures (`edgefirst-tensor`, Windows).** An NV12 image of even width and height is allocated as a `DXGI_FORMAT_NV12` texture of the image's size instead of a combined-plane `R8` texture 1.5 times its height, so textures from Media Foundation and other D3D11 video producers wrap without a copy, and the HAL's can be handed to them. The shape, `row_stride()` and CPU maps are unchanged: a map still shows luma rows, then chroma rows, at one pitch. `d3d11_layout()` and `ef_tensor_d3d11_layout` report `dxgi_format` 103 with the luma grid as the texture size. `from_d3d11_texture` and `from_d3d11_shared_handle` accept native NV12 textures and still accept a combined-plane `R8` texture for an even NV12 image; odd sizes, NV16 and NV24 keep the combined plane. A native NV12 tensor reconfigured for a smaller frame (`configure_image`) keeps the frame's chroma at the top of the texture's chroma plane, and CPU maps still show the frame's own combined plane. A writable map of a window at an offset in a write-only native NV12 tensor is refused, because such a texture is uploaded whole. `cuda_map` and `cuda_map_mut` cover both planes (CUDA 11.2 or later), laid out as the combined plane.
- **GL samples native NV12 textures plane by plane (`edgefirst-image`, Windows).** The luma and chroma planes are imported as separate images and drawn with the hardware-filtered NV program; converts that do not resize match the CPU converter as before.
- **A provided decoder pool must hold distinct buffers (`edgefirst-codec`, `libedgefirst_codec`).** `VideoDecoder::new` returns `CodecError::InvalidConfig` for an `OutputPool::Provided` that holds one buffer twice, as the same tensor or two tensors over it, and `ef_video_decoder_new_with_pool` answers `EINVAL`, leaving the caller's references as they were. Such a pool let the decoder write a picture over one still in use.
- **`ef_codec_save_jpeg` refuses an image wider or taller than 65535 (`libedgefirst_codec`).** It answers `ENOTSUP` where it wrote a JPEG of the truncated size, and every failure of a codec C call now leaves a reason in `ef_codec_last_error`.
- **Codec errors in Python are `edgefirst.codec.CodecError` subclasses (`edgefirst.codec`).** `decode_into`, `decode_file_into` and `Tensor.decode_image` raise `InvalidDataError` for data that is not a decodable image and `UnsupportedError` for an unsupported feature, where they raised a plain `RuntimeError` whose message began `Format error:`. `CodecError` is a `RuntimeError`, so existing handlers still catch them. `Tensor` can now be subclassed.
- **A missing G2D library is logged at debug level (`edgefirst-image`).** `ImageProcessor::new()` no longer warns on hosts without `libg2d.so.2`; a G2D library that is installed and does not load (a missing dependency, a file the loader rejects) still warns, as does a G2D that loads and fails to start. GL errors raised while the processor probes DMA-BUF support are logged at debug level as well.

### Fixed

- **A video decoder pool the V4L2 device cannot cover is refused (`edgefirst-codec`, `libedgefirst_codec`, `edgefirst.codec`).** A device may grant fewer capture buffers than a pool needs; the i.MX 95's Wave6 decoder, asked for more than its 31, grants only its minimum. The decoder went on with the shorter pool, so a caller that asked to hold 33 frames could hold one and met `PoolExhausted` partway through the stream. `VideoDecoder::decode` now returns `CodecError::InvalidConfig` naming the buffers granted and needed (`EINVAL` in C, `InvalidConfigError` in Python) once the stream's format is known, for allocated and provided pools alike.
- **`create_image` documentation on padded planar DMA-BUF images (`edgefirst-image`).** The docs said only packed images are padded to the 64-byte GPU pitch. Planar and semi-planar DMA-BUF images are padded too, and report the pitch through `row_stride()`: a 672-wide `PlanarRgb` image has 704-byte rows. A consumer that needs tight planes reads at the stride or uses `copy_to_flat`.
- **Outputs that share a shape are bound by name or configured position (`edgefirst-decoder`).** When two configured outputs have the same shape, each role takes the tensor named like its output, else the only tensor of that shape, else the tensor at its configured position when every configured output was passed. Callers that passed same-shape tensors in role order (boxes before scores, scores before classes) against a configuration listing them otherwise must now pass them in configured order or name them. Models whose outputs all differ in shape are unaffected.
- **Decoder no longer swaps outputs that share a shape (`edgefirst-decoder`).** A split detector with four classes (scores shaped like the boxes) or a segmentation model with as many classes as protos (scores shaped like the mask coefficients) had whichever tensor came first bound to both lookups' first role, decoding garbage without an error. Same-shape outputs that neither a name nor a full set in configured order settles are now refused with an error naming the roles and the shape, and one that is missing is reported by role. A schema with split children that lists two same-shape logical outputs out of role order decodes correctly too. ModelPack detection heads of one shape are each decoded from their own tensor instead of all from the first, and a ModelPack segmentation output shaped like a detection output no longer reads that output's tensor.
- **`decoder_version: yolo26` with a pre-NMS head builds (`edgefirst-decoder`).** Such a schema failed with `Yolo26 Segmentation Detection must have num_features be 6 + num_protos`. The decoder now follows `model.end2end` when the schema states it, and otherwise decodes a tagged head that cannot be end-to-end with its own NMS. A two-class model must state `"end2end": false`: its pre-NMS head is as wide as an end-to-end row and is otherwise taken as end-to-end.
## [0.40.0] - 2026-11-05

### Added

- **int8 TFLite operator plans (`edgefirst-kernels`).** `BinaryI8Plan` (`ADD`, `SUB`, `MUL`), `MatMulI8Plan` (`BATCH_MATMUL`, 1×1 `CONV_2D`) and `AttentionI8Plan` (fused `MUL → BATCH_MATMUL → SOFTMAX → BATCH_MATMUL`, with a caller-owned `AttentionScratch`) reproduce TFLite's int8 kernels; `SoftmaxDotI8Plan` fuses a YOLO DFL softmax with its projection. NEON kernels on every tier, with `sdot` on dotprod CPUs.
- **`TfliteKernels` and `Activation`.** Which TFLite kernels a plan reproduces (`NeonRuy`, `NeonGemmlowp`, `Ruy`, `Reference`), and a fused TFLite activation.
- **C and Python bindings for the new plans.** `ef_binary_i8_plan_*`, `ef_matmul_i8_plan_*`, `ef_softmax_dot_i8_plan_*`, `ef_attention_i8_plan_*` and `ef_attention_scratch_*`, and the matching `edgefirst.kernels` classes.

### Changed

- **Faster NEON int8 softmax and 8-bit lookup tables.** `SoftmaxI8Plan` runs 16-element rows sixteen at a time and builds only the needed part of each row's output table; `LutI8Plan` handles windowed tables and transposed views by tiles. Results stay within the NEON tier's ±1 LSB; `LutI8Plan` results are unchanged.

## [0.39.0] - 2026-11-03

### Added

- **`edgefirst-kernels` crate (EDGEAI-2348).** Framework-neutral CPU kernels over caller-owned strided views, depending only on `half` and `tracing`: each plan validates in `new` (`KernelError::Unsupported` doubles as a capability check), then `run`s without allocating, from several threads at once, on the calling thread or a caller-supplied `Pool`, emitting one `kernels.<op>` tracing span per call.
- **int8 and int16 softmax (`edgefirst-kernels`).** `SoftmaxI8Plan` reproduces TFLite's int8 `SOFTMAX` (the float-table kernel: scalar bit for bit with glibc `expf`, NEON within ±1 LSB); `SoftmaxI16Plan` reproduces its int16 `SOFTMAX` bit for bit on every tier.
- **Sigmoid and 8-bit lookup tables (`edgefirst-kernels`).** `SigmoidPlan` takes and produces `i8`, `u8`, `i16`, `u16`, `f16` and `f32`, bit-identical to TFLite's int8, uint8 and int16 `LOGISTIC`; `LutI8Plan` applies any 256-entry table to `i8`/`u8` tensors.
- **YOLO box decode (`edgefirst-kernels`).** `DflPlan`, `Dist2BboxPlan` and `DflBoxPlan` decode a whole concatenated multi-level anchor axis in one call, anchor-major or transposed, with `f32`/`f16` outputs equal to the decoder's and integer outputs rounded once (within ±1 LSB of float64).
- **NEON on every op path (`edgefirst-kernels`).** On aarch64 every plan runs a NEON kernel for every input and output type pair and quantization variant, native FP16 kernels for `f16` outputs on FP16 CPUs where they are faster (`DflPlan` from 8-bit inputs and `Dist2BboxPlan` round the f32 result once instead), and `nchw_to_nhwc` and the `convert` dequantizers are NEON for every element size; the scalar tier is the non-NEON fallback and the reference, and `tests/neon_coverage.rs` gates it.
- **`EDGEFIRST_KERNELS_FORCE_TIER`.** Forces the CPU tier (`scalar`, `neon`, `neon_fp16`, `neon_dotprod`) every kernel plan is built for; a tier the CPU lacks makes plan creation fail instead of falling back.
- **C library `libedgefirst_kernels` (`edgefirst/kernels.h`, `edgefirst-kernels.pc`).** `ef_<op>_plan_new` / `_run` / `_free` for every plan, `ef_kernel_view` tensors with element strides, an optional `ef_kernel_pool` callback, and errno plus `ef_kernels_last_error()`; it links no other HAL library and ships in the C archive.
- **Python package `edgefirst-kernels` (`edgefirst.kernels`).** One class per plan, with `run(input, output, *, threads=None)` on NumPy arrays of any non-negative strides and the GIL released; it installs without `edgefirst-tensor`.

### Changed

- **The decoder's compute kernels live in `edgefirst-kernels` (`edgefirst-decoder`).** Its dequant, sigmoid, softmax, DFL, dist2bbox, anchor-grid and transpose primitives and the CPU feature probe moved to `edgefirst-kernels` (dequant and the NCHW→NHWC transpose are public as `edgefirst_kernels::convert`); scalar-tier decode results are unchanged, on NEON f16 outputs, f16/f32 inputs and per-channel DFL boxes are within the documented tolerances and materialized instance masks within 1 of the scalar tier, dequantize-only integer outputs equal the scalar tier's, and `EDGEFIRST_DECODER_FORCE_KERNEL` still selects the decoder's tier. Materialized instance masks (`decode` of a segmentation model) now honour `EDGEFIRST_DECODER_FORCE_KERNEL` too: an unavailable or unknown forced tier makes that `decode` fail with `ForcedKernelUnavailable`. Per-channel DFL boxes whose scale or zero-point count does not match the bins fail with `InvalidConfig` on every tier, and a per-scale level whose box input or output does not match the level's anchors fails with `InvalidShape` before anything is written.
- **NEON candidate selection and dequantize on the YOLO paths (`edgefirst-decoder`).** On aarch64 `postprocess_boxes_{index_,multilabel_index_,multilabel_,}{float,quant}` take NEON kernels from `edgefirst_kernels::prim::neon_candidates` for `i8`, `u8`, `i16`, `u16`, `f32` and `f16` scores: the transposed score view runs a register-tiled argmax over the class columns (over anchor ranges on the rayon pool above 65,536 scores, as the float row scan already did), contiguous rows a NEON row argmax, and multi-label a NEON threshold scan; `dequantize_cpu`, `dequantize_cpu_chunked`, `dequantize_ndarray` and the merge path's padded-row dequantize take NEON for `i8`/`u8`/`i16`/`u16` into `f32` and `f16`. Every result equals the scalar code bit for bit (ties still go to the last class, NaN scores behave as before), the tier follows `EDGEFIRST_DECODER_FORCE_KERNEL`, and 32-bit integer and `f64` inputs stay scalar. A `decode` that runs these paths (legacy YOLO detection and segmentation, ModelPack, schema-v2 merged outputs) now fails with `ForcedKernelUnavailable` when the forced tier is one the CPU lacks or an unknown name, as per-scale and mask decodes do; the public `dequantize_cpu*`, `dequantize_ndarray` and `postprocess_boxes_*` functions run the scalar code in that case.
- **NEON NMS and ModelPack decode (`edgefirst-decoder`).** On aarch64 the greedy NMS (`nms_float`, `nms_int`, their `extra` and class-aware variants, and every decode's NMS step) runs `edgefirst_kernels::prim::neon_nms`, testing four later boxes per vector against each kept box over coordinate arrays, with the scalar loop's keep/suppress decisions and output order on every input, NaN, infinite and zero-area boxes included (fewer than 16 boxes, or 20 in a direct call, keep the scalar loop, which is faster there); `jaccard_batch4` uses the same kernel and now equals `jaccard` on NaN coordinates too. ModelPack split detection decodes each anchor row in one NEON pass (dequantize, the same fast sigmoid, box transform, objectness-weighted class scores) for `i8`, `u8`, `i16`, `u16`, `f32` and `f16` outputs, over row ranges on the rayon pool for large outputs, without the intermediate dequantized and sigmoid tensors; ModelPack segmentation converts `i8`, `i16`, `u16`, `i32` and `u32` maps to `u8` and normalizes `f32` and `f16` maps with NEON (native FP16 for `f16` on FP16 CPUs), and `segmentation_to_mask`'s per-pixel argmax is NEON. Every result equals the scalar code bit for bit and the tier follows `EDGEFIRST_DECODER_FORCE_KERNEL`: a ModelPack segmentation decode now also fails with `ForcedKernelUnavailable` under a tier the CPU lacks or an unknown name, while the public NMS functions, `jaccard_batch4` and `segmentation_to_mask` run the scalar code.
- **NEON semantic segmentation decode (`edgefirst-decoder`).** On aarch64 `decode_semantic` runs `edgefirst_kernels::prim::neon_semantic` for `i8`, `u8`, `i16`, `u16`, `f32` and `f16` scores: the per-pixel class argmax of planar maps streams each class's row segment against a running best kept in L1, interleaved (NHWC) maps are transposed a tile at a time first, and `f16` scores compare with FP16 instructions on FP16 CPUs; the softmax confidence, single-channel threshold and confidence, nearest and bilinear resampling (output rows that repeat a source row are copied), the boundary cells of accurate mode (corner gather, candidate selection and interpolated argmax), the per-channel dequantize and class-map inputs are NEON too. Class maps and every confidence except the sigmoid ones equal the scalar code bit for bit; the sigmoid confidence (`activation_required: sigmoid`, and single-channel logits) uses a polynomial `exp` and is within 2⁻²¹ of the scalar value, relative to it. The tier follows `EDGEFIRST_DECODER_FORCE_KERNEL`, and a semantic decode now fails with `ForcedKernelUnavailable` under a tier the CPU lacks or an unknown name.
- **CPU mask materialization uses the shared NEON mask kernels (`edgefirst-image`).** On aarch64 the CPU `materialize_masks` paths (proto resolution and scaled) take their dot products from `edgefirst_kernels::prim::neon_mask`: `i8` coefficients with `i8` protos still give the exact sign of the integer logit, while `f32`/`f16` protos and `i8` protos with float coefficients sum in a different order, so a mask value can differ only where the exact logit is within `(3K + 12)·2⁻²⁴·Σ|c·p|` of the threshold (K channels). `i16` coefficients with `i8` NHWC protos and a coefficient zero point no longer sum every proto pixel per call: proto-resolution masks take the shared exact wide kernel and scaled masks sum each pixel's protos inside their dot product, with the same masks.

## [0.38.2] - 2026-10-28

### Fixed

- **GL `convert()` of a `Grey` DMA-BUF source fills every colour channel (`edgefirst-image`, Linux).** It produced red-only output on every GPU and now matches the CPU; odd-width `Grey` sources at an aligned pitch also stay on the GPU.

## [0.38.1] - 2026-10-27

### Changed

- **Packed RGB DMA-BUF sources convert on the GPU (`edgefirst-image`, Linux).** A packed `Rgb` source in DMA-BUF memory, such as a fused RGB JPEG decode, used to convert on the CPU. The GL backend now imports it natively where the GPU reads the 24-bit `BG24` format (Mali-G310), and elsewhere as an R8 view of the buffer that a shader assembles three bytes per pixel (Vivante GC7000UL, V3D, Adreno, where the `BG24` import reads past the end of the buffer). A buffer neither import accepts (a 4K row on Vivante, an unaligned plane offset on Mali or Adreno) still converts on the CPU, which is faster than uploading it. Bilinear resizes blend rows in the texture unit and columns in the shader by default (`EDGEFIRST_GL_NO_NV_HW_FILTER=1` selects the exact shader blend). Crop, letterbox, rotation, flip and packed, planar, int8 and F16 destinations are covered. Other platforms still convert such a source on the CPU. Decoding a JPEG to its native NV12 and converting that on the GPU remains faster overall on every board measured (for example 3.7 ms against 5.2 ms per 720p frame on a Raspberry Pi 5, and 5.9 ms against 14.3 ms on an i.MX 95, whose hardware decoder has no RGB output), so clients should keep favouring the NV12 workflow and reserve the fused RGB decode for when they need RGB pixels from the decode itself.
- **Dependencies updated.** Every lockfile, including the standalone C API crates', takes the latest semver-compatible releases (`rustix` 1.1.6, and `zip` 9.1.2 for the `model-files` feature of `edgefirst-decoder`); `pyo3` stays on 0.29 to keep the Python 3.8 abi3 wheels.

### Fixed

- **CPU YUV→RGB conversion is exact (`edgefirst-image`).** NV12, NV16 and NV24 sources convert to RGB on the CPU within one level of the exact BT.601/BT.709 matrix, with no bias. Previously the output was off by up to two levels and biased by up to half a level per channel, in opposite directions on Cortex-A53 cores and on everything else, so CPU and GL preprocessing disagreed. On COCO val2017 with yolov8n-seg, CPU-preprocessed box AP50-95 changes by +0.021 pp, and CPU and GL agree on all but 0.41% of confident boxes (1.06% before). The conversion is 5–9% faster on i.MX 8M Plus; on newer Arm cores a 720p letterbox takes 0.3–1.5 ms longer (Orin Nano 2.9 → 3.6 ms).
- **GL `convert()` into a `Grey` destination writes luma (`edgefirst-image`).** A colour source converted into `Grey` on the OpenGL backend produced its red channel; it now produces the same luma as the CPU backend (see `crates/image/ARCHITECTURE.md`, Grey destinations).
- **A GL source import refused after a letterbox clear no longer races the CPU fallback (`edgefirst-image`).** When the GL backend refused a source import after queuing a letterbox clear on a zero-copy DMA-BUF destination, the CPU conversion that followed could write the buffer while the clear was still pending, so pad pixels could overwrite converted ones. The GL backend now waits for queued work before falling back, and the planar route imports its source before clearing.

## [0.38.0] - 2026-10-25

### Added

- **Box line width.** `ImageProcessorTrait::set_box_line_width(width)` sets the thickness, in destination pixels, of the box outlines drawn by `draw_decoded_masks` and `draw_proto_masks` on the GL and CPU backends; the default stays 3 (`DEFAULT_BOX_LINE_WIDTH`) and 0 is `Error::InvalidOptions`. G2D returns `NotImplemented`, as it does for `set_class_colors`. Python: `ImageProcessor.set_box_line_width(width)` (`ValueError` for 0). C: `ef_image_processor_set_box_line_width` (`EINVAL` for 0).
- **Display pipeline examples for C and Python.** `crates/image-capi/examples/display_pipeline.c` and `crates/python-image/examples/display_pipeline.py` build the display path on a device: the GPU renders the frame and boxes into a hardware-only DMA-BUF canvas for the compositor, a CPU-written overlay uses a write-only image, and the decoder turns a captured model's outputs into boxes. Each step prints PASS or FAIL, with decode and draw timings.

### Changed

- **DmaBuf tensors declared `CpuAccess::None` or `CpuAccess::Write` are allocated from the uncached CMA heap when available (`edgefirst-tensor`).** On Linux, `Tensor::image`, `ImageDesc`, `image_with_stride` and `ImageProcessor::create_image` (and the C and Python image constructors) try `/dev/dma_heap/linux,cma-uncached` first for such images, then the cached CMA heap and the system heap as before; `Read` and `ReadWrite` images are unchanged. Devices that map these buffers (G2D, a compositor, GPU import) no longer clean and invalidate the CPU cache over them on every access, and CPU writes to them are write-combined. The declaration is enforced on every CPU map, the HAL's own included, so these buffers are never read by the CPU. The heap that served an allocation is logged at debug level.
- **Box outlines take the palette's alpha.** The alpha of each `set_class_colors` colour now sets the box outline's coverage as well as the mask's: boxes blend over the image with the colour's alpha scaled by the draw's `opacity`, so colours with alpha below 255 now draw translucent boxes where GL drew them opaque after `set_class_colors`. The CPU backend now blends boxes the same way, where it drew them opaque and ignored `opacity`; with the default palette (alpha 0.7) its boxes are 70% opaque, as GL's already were. Pass alpha 255 for opaque boxes. Masks are unchanged. `ef_image_abi_version` is 5.
- **The per-scale score prefilter runs for every level size (`edgefirst-decoder`).** A level whose anchor count is not a multiple of the 16-anchor pack, such as the 60x34 and 30x17 levels of a 960x544 input, used to send the whole frame to the dense decode. The prefilter now packs the level's whole groups and decodes its trailing partial group whole, with the same detections as the dense decode.
- **8-bit DFL boxes decode through an exp table (`edgefirst-decoder`).** Per-scale int8 and uint8 DFL box tensors with per-tensor quantization find each side's largest bin in the integer domain and weigh the bins through a 256-entry `exp` table built once per level, with the four sides in NEON lanes on aarch64. On an i.MX 95 (Cortex-A55) the box kernel takes about 120 ns per anchor, down from about 760 ns for the FP16 softmax kernel, and its boxes are within 4e-6 grid units of an f64 softmax where the FP16 kernel's were up to 8e-3 off. f16 decode output now uses the same kernel; 16-bit and per-channel quantized boxes are unchanged. A box scale that is not finite and positive, which the table cannot represent, is decoded by the max-subtracted softmax as before.
- **The dense per-scale decode spreads its work evenly over the rayon pool (`edgefirst-decoder`).** It ran the first level on one thread and each other level on another, so the largest level set the wall time. Each input is now mapped once and the levels are cut into pieces of similar size on 16-anchor boundaries, with identical results for any thread count; frames under 2,048 anchors stay on the calling thread. On an i.MX 95 a dense 960x544 decode takes 0.47 ms (1.6 ms before) and a dense 640x640 80-class decode 1.7 ms (6.0 ms).
- **Per-scale integer scores take the fused f32 sigmoid on FP16 cores (`edgefirst-decoder`).** CPUs with FP16 arithmetic dequantized scores and then ran an FP16 sigmoid in a second pass; they now use the single fused f32 pass that other NEON CPUs use, which is also more accurate. On an i.MX 95 a dense 640x640 80-class decode drops from 1.7 ms to 1.1 ms of wall time and from 9.3 ms to 6.2 ms of CPU time.
- **The score prefilter scans raw scores in blocks (`edgefirst-decoder`).** It tests 64 raw scores at a time for one at the threshold's floor and examines only the rows of blocks that hold one; a prefiltered 640x640 80-class frame takes 0.24 ms on an i.MX 95 (1.7 ms before).
- **Small float candidate filters run on the calling thread (`edgefirst-decoder`).** `postprocess_boxes_float`, `postprocess_boxes_index_float` and `postprocess_boxes_multilabel_index_float` (and their callers, including the per-scale decode) filter fewer than 65,536 score elements without rayon, whose workers spent several times the filter's own CPU time waking and spinning. On an i.MX 95 this removes about 440 µs of CPU time per prefiltered 960x544 `decode`, which now takes 60 µs of wall and CPU time (8.6 ms of wall and 12 ms of CPU in 0.37.0, with the other changes above).
- **Dependencies updated.** `argminmax` moves from 0.6 to 0.7 and `zip` from 8 to 9 (the `model-files` feature of `edgefirst-decoder`; a ZIP trailer entry whose name is not valid UTF-8 is now skipped). Every lockfile, including the standalone C API crates', takes the latest semver-compatible releases; `pyo3` stays on 0.29 to keep the Python 3.8 abi3 wheels.

## [0.37.0] - 2026-10-23

This release breaks the API: the preprocessing types move to `edgefirst-tensor`, "letterbox" now only means a fit with a pad colour, interpolation becomes a convert option, and several old APIs are removed. Consumers must move as a set; the C ABI versions are bumped.

### Added

- **Model configuration discovery (`edgefirst-decoder` `model_config`, EDGEAI-2357).** `resolve_model_config(path, signals, overrides)` returns a `ResolvedModelConfig`: schema, labels, model family, task, semantic decode mode, a `PreprocessSpec`, and where each value came from (`provenance`, `describe()`).
  - Sources, highest first, each filling only unset fields:
    1. embedded `edgefirst.json`, then its sidecar plus `labels.txt` (the legacy `validation.normalization` / `validation.preprocessing` now back `input.preprocessing`); an `edgefirst.json` without outputs leaves the schema to a later source;
    2. embedded, then sidecar, Hugging Face `config.json` + `preprocessor_config.json`;
    3. Ultralytics metadata;
    4. Hugging Face tensor names (`pixel_values` → `logits`), as guesses;
    5. defaults.
  - Containers are read without a runtime. ONNX `metadata_props` (`edgefirst`, legacy `edgefirst.json`, `labels`, `hf_config`, `hf_preprocessor_config`) are read by a protobuf field walk that skips the graph. ZIP trailers (TFLite associated files, HEF, DVM, TensorRT) are read behind the opt-in `model-files` feature, which the C library and Python wheel enable; only the file's tail, the central directory and the text entries are read.
  - A `config.json` is used only when it is a Hugging Face config. `*ForSemanticSegmentation` architectures map to the semantic decoder; other architectures are `UnsupportedArchitecture`.
  - `ModelOverrides` (`task`, `normalize`, `resize`, `decode`, `labels`) parse one grammar built on the shared vocabulary names (`normalize=unsigned|signed|raw|imagenet|R,G,B/R,G,B`, `resize=stretch|letterbox|letterbox-center|letterbox-topleft`), and `describe()` prints those keys in it. A bare `letterbox` follows the model family's convention.
  - Class names from every source (`edgefirst.json`, `labels.txt`, ONNX `labels`, Hugging Face `id2label`/`label2id`, Ultralytics `names`, the `labels` override) have leading and trailing whitespace trimmed, so ADE20K's `"bed "` resolves to `"bed"`. A discovered source whose class names are unusable (a name empty after trimming, a malformed `id2label`, or a count that disagrees with `num_labels` or with the class count the outputs state or imply) is ignored with a warning and a note naming the source and index (e.g. `id2label[7]`), and the next source supplies the labels; when none does, the labels are empty with a warning. The count is the one the decoder builder derives, for every model type whose outputs carry one (semantic, Ultralytics and ModelPack detection and segmentation); a ModelPack segmentation output counts its channels less the trailing background channel, and end-to-end detections and class maps carry none. A `labels` override whose count disagrees is a `ModelConfigError::LabelCountMismatch { expected, found }` for every such model type, no longer only for semantic models; in Python it is a `LabelCountMismatchError` (an `OverrideError` with `expected` and `found`), and in C `ef_model_config_resolve` sets `ERANGE`. End-to-end detections and class maps state no class count, so there an override of any length is accepted and the caller checks it. Ultralytics `names` with the wrong count no longer stop resolution: the schema is laid out from the `labels` override's count, or from the one output whose class count fits, and the names are ignored with a note; when two outputs could hold the detections, resolution fails with an ambiguous-layout error naming those two remedies. Names repeated ignoring case add a note.
  - `ModelSources::new().with_embedded(..).with_sidecar(..).with_signals(..)` feeds `resolve_sources` from already-read files.
  - Python: `resolve_model_config`, `ModelSignals`, `ModelOverrides`, `ResolvedModelConfig`, `PreprocessSpec`, `ConfigSource`, `ModelFamily`, `ModelTask`, `ConfigField`, and the `ModelConfigError` (`ValueError`) exceptions `OverrideError`, `UnresolvedConfigError` and `UnsupportedModelError` (also `NotImplementedError`). C: `ef_model_config_*`, `ef_model_overrides_*`, `ef_preprocess_spec` and `ef_preprocess_spec_default()`; `ef_model_config_resolve` sets `ENODATA` when nothing supplies a required piece.
- **Shared preprocessing values (`edgefirst-tensor`).** `PreprocessSpec`, `ContentRegion`, the `ContentRegionSource` trait, `letterbox_rect`, `broadcast_rgb`, `Normalization::unit_mean_std`, `PadSpace` and `Interpolation::{Bicubic, Area}`. `ConvertOptions::from_spec`/`with_spec` build convert options from a spec, interpolation included. Python: `ConvertOptions.from_spec`, `Interpolation`, `PadSpace`. C: `ef_convert_options_from_spec`, `EF_INTERPOLATION_*`, `EF_PAD_SPACE_*`.
- **Per-convert interpolation.** `ConvertOptions::interpolation` overrides the processor's setting for one convert, so models sharing a processor keep their own resampling. Bicubic and area log one warning per mode and run bilinear. Python: `ConvertOptions(interpolation=)`. C: `ef_convert_options_set_interpolation`.
- **Content region.** `ConvertOptions::content_region` reports where a convert puts the image, computed by the code that paints it, and `SemanticOptions::with_convert` takes it for semantic decode. Python: `ConvertOptions.content_region`, `ContentRegion`. C: `ef_convert_options_content_region`.
- **Tiling with preprocessing.** `TilingConfig::with_options` converts every tile with the given options. Python: `TilingConfig(options=)`. C: `plan_tiles`, `tile_into` and `tile_one` take an `ef_convert_options *`.

### Changed

- **Preprocessing types live in `edgefirst-tensor`.** `Normalization`, `NormalizationPreset`, `LetterboxPlacement`, `Fit`, `FitMode` and `Interpolation` moved there; `edgefirst-image` re-exports them at the same paths. They are `#[non_exhaustive]`, like `ConfigSource`, `ModelFamily`, `ModelTask`, `ConfigField` and `DecodeMode`. `Normalization::mean_std` returns the tensor error and requires a positive `std`.
- **Decoder schema.** `schema::Normalization` is renamed `NormalizationConfig`; `schema::ResizeMode` is replaced by the tensor `FitMode`; `DecodeMode` gains `as_str`/`from_str_code`. The schema uses the shared `NormalizationPreset`, `LetterboxPlacement`, `Interpolation` and `PadSpace`.
- **"Letterbox" means the fit and its pad; the image rectangle is a content region.** `ConvertOptions::letterbox(pad)` and `ef_convert_options_set_letterbox` keep their names and select the fit.
  - Rust: `SemanticOptions::with_letterbox` → `with_content_region`; `MaskOverlay::letterbox`, `TilePlacement::letterbox` and the `materialize_masks` argument → `content_region`.
  - Python: `decode_semantic`, the mask-drawing APIs and `TilePlacement` take `content_region=`; the old `letterbox=` keyword is not accepted there (`convert(letterbox=<pad colour>)` is unchanged).
  - C: `ef_semantic_options_set_content_region`, `ef_tile_placement.has_content_region`/`content_region`, and the draw APIs' `content_region` parameter.
- **C ABI versions.** `ef_decoder_abi_version` 4, `ef_image_abi_version` 4. `ef_tiling_config` is now `{tile_w, tile_h, overlap_ratio}`; callers move `fit`, `pad` and placement into an `ef_convert_options` passed to `plan_tiles`, `tile_into` and `tile_one`.
- **Letterbox placement is spelled `topleft`.** `LetterboxPlacement::TopLeft` reads and writes as `topleft` in `edgefirst.json` (`input.preprocessing.letterbox.placement`), the `resize` override (`letterbox-topleft`) and Python string arguments. `top_left` is no longer accepted, so `edgefirst.json` files written by 0.36.0 with a top-left placement must be updated, and files written by this release do not load in 0.36.0. Numeric codes and the C `EF_LETTERBOX_PLACEMENT_TOP_LEFT` constant are unchanged.
- **Python placements.** Placement arguments accept `"center"`/`"topleft"` and their codes, and `set_interpolation` accepts all four interpolations.

### Removed

- `ConvertOptions::with_preprocessing` (feature `decode`); use `ConvertOptions::from_spec` with a `PreprocessSpec`.
- `TilingConfig::fit`, `pad` and `with_fit` (Python `TilingConfig(fit=, pad=)`, C `ef_tiling_config.fit`/`pad`); use `with_options`.
- Python `edgefirst.image.Normalization`. `Tensor.normalize_to_numpy` takes a `NormalizationPreset`, and `ConvertOptions(normalization=)` and `convert(normalization=)` take a `NormalizationPreset`, its name, or `(mean, std)`.

### Fixed

- **Tiling lost the content region and ignored placement.** A letterboxed tile away from the frame origin had no content region recorded, because its crop was checked against the tile size instead of the frame, so its boxes lifted to the wrong place. Tile content regions were also always computed centred.
- **V4L2 H.264 encoder ignored the requested profile on the i.MX 8M Plus.** `edgefirst-codec` now applies the encoder controls before setting the CAPTURE (coded) format, because the `vsi_v4l2` driver reset the profile to Constrained Baseline when that format was set. The profile and level are read back after the format is set and applied again where a driver changed them. The encoder also turns on frame- and macroblock-level rate control alongside constant bitrate; `vsi_v4l2` left both off and encoded every frame at a fixed QP, so the requested bitrate was not held. `Bitrate::Auto`, the default, now targets 0.16 bits per pixel within 1 to 100 Mbps (about 10 Mbps at 1080p30) with the same rate control, where it used to leave the device's defaults; `EncoderConfig::target_bitrate()` returns the target either variant resolves to. An unset `profile` now selects High, and an unset `level` the lowest level of ITU-T H.264 Annex A that covers the frame size, each frame dimension, macroblock rate and target bitrate, where the device used its own defaults (Constrained Baseline on `vsi_v4l2`); both are best effort, so a device without those controls keeps its defaults. `EncoderConfig::target_profile()`, `EncoderConfig::target_level()` and `H264Level::lowest_for()` expose the choice.

## [0.36.0] - 2026-10-21

### Added

- **Python: `__tensor_backend__` on `edgefirst.tensor`, `.codec`, `.image` and `.decoder`.** Reports the edgefirst-tensor backend the extension was built against: `"dynamic"` for every wheel, which shares the `libedgefirst_tensor` that `edgefirst-tensor` bundles.
- **Normalization and quantized model inputs in `convert` (`edgefirst-image`, EDGEAI-2330).** `ConvertOptions` carries a per-channel `Normalization`, `(x - mean) / std` on 0–255 values, with the `edgefirst.json` presets (`Normalization::unsigned`, the default; `signed`; `raw`; `imagenet`) or explicit coefficients. Float destinations receive the normalized values; a u8 or i8 destination with a non-default normalization is quantized with its own `Quantization` in the same pass, as `clamp(floor(y / scale + 0.5) + zero_point)`. Applied by the CPU path (NEON on aarch64) and by the GL float shaders and int8 programs; G2D declines such converts. The GL int8 programs link a second, mapped build on the first mapped convert, so a convert without normalization or quantization runs the same int8 shaders as before. `Error::InvalidOptions` reports a normalization on an integer destination without quantization.
  - Letterbox placement: `LetterboxPlacement::{Center, TopLeft}`; `MaskOverlay::with_convert_options` maps the result back for either.
  - Output-domain pad: `ConvertOptions::pad_output` writes the pad as given (quantized for integer destinations) instead of mapping the pixel pad.
  - `ConvertOptions::with_preprocessing` (feature `decode`) reads a model's `input.preprocessing`.
  - GL renders F32 `PlanarRgb` and F16 `Rgb` into PBO destinations, so all four F32/F16 × NCHW/NHWC layouts have a GL path.
  - Python: `ConvertOptions`, `LetterboxPlacement` and `NormalizationPreset`, and the keyword-only `convert` arguments `options`, `letterbox_placement`, `pad_output` and `normalization`. C: `ef_convert_options` with `ef_convert_options_new`/`_free`/`_set_*`, `ef_letterbox_placement` and `ef_normalization`.
- **GL `PlanarRgba` destinations (`edgefirst-image`).** u8 and i8 `PlanarRgba` render on the GPU like `PlanarRgb`, as four stacked single-channel planes, zero-copy into a DMA-BUF or read back from heap and PBO memory; before, they always ran on the CPU. An integer alpha plane stays the raw byte, as on the CPU.
- **`TensorMemory::D3d11Texture` (code 6).** Names a Windows D3D11 texture specifically, as `IoSurface` does for IOSurface. No backend allocates or reports it; Windows still allocates and reports `DmaBuf`, and requesting it fails with `NotImplemented`. C: `EF_STORAGE_KIND_D3D11_TEXTURE`. Python: `TensorMemory.D3D11_TEXTURE`.
- **`CpuAccess::code()`, `from_code()`, `as_str()` and `from_str_code()`.** `CpuAccess` is declared through the shared vocabulary like `TensorMemory`, so its codes (`None`=0, `Read`=1, `Write`=2, `ReadWrite`=3) and strings (`none`, `read`, `write`, `readwrite`) have one declaration. The C `ef_cpu_access` enumerators are checked against it at build time.
- **`code()`, `from_code()` and `all()` on `ColorSpace`, `ColorTransfer`, `ColorEncoding` and `ColorRange`.** The four colorimetry axes are declared through the shared vocabulary, so each axis's code is the byte `Colorimetry::pack` writes and `ef_tensor_colorimetry` returns. The codes and the schema strings are unchanged.
- **C: `ef_compression_request`.** Names the values `ef_tensor_image_desc_set_compression` takes and `ef_image_desc_view.compression` reports: `EF_COMPRESSION_REQUEST_NONE` (0), `_ANY` (1) and `_SCHEME` (2). The values are unchanged.
- **Semantic segmentation decoder (`edgefirst-decoder`, EDGEAI-2164).** New `semantic` module: per-pixel class scores (`segmentation`, `[C, h, w]` in any axis order named by `dshape`; f32, f16, u8, i8, u16, i16) or a class map from an in-graph argmax (`masks`; u8, u16, i32, u32, i64) decode into a caller-supplied `[H, W]` class map of u8 (up to 256 classes) or u16, at any resolution.
  - Each output pixel maps through the letterbox region of the model input (`SemanticOptions::with_letterbox`, normalized `[xmin, ymin, xmax, ymax]`, any placement), so the padding is cropped and the class map covers the original image.
  - `DecodeMode::Accurate` bilinearly upsamples every class (PyTorch `align_corners` semantics) and takes the argmax; pixels whose low-resolution neighbours agree skip the interpolation, and boundary pixels interpolate only the classes that can win, so the result is exact. `DecodeMode::Fast` takes the argmax at the model's resolution and upsamples the class map with pixel-centre nearest sampling. The schema's `decode_mode` is the default; `SemanticOptions::with_mode` overrides it. Ties go to the lowest class, as `torch.argmax`.
  - On SegFormer-B1 ADE20K val (2,000 images), accurate is within 0.01 mIoU points of the mmseg two-step reference at all three input shapes, and fast costs 0.12–0.13 points.
  - Per-tensor quantized scores decode on the stored integers; per-channel quantization along the class axis is dequantized first. Single-channel outputs are thresholded (`threshold`, a probability under `activation_applied: sigmoid`, else a logit) into classes 0 and 1.
  - An optional `[H, W]` f32 or u8 confidence map receives the winning class's probability, computed at the model's resolution and upsampled.
  - `activation_required` is applied after resampling, as reference pipelines do: it leaves the class map unchanged and selects the confidence (softmax maximum, or the winner's sigmoid). Declaring both `activation_applied` and `activation_required`, softmax on a single channel, or `tanh` is an error.
  - Inputs are mapped read-only and may carry a padded row pitch; `dshape` must agree with `shape` in rank, sizes and distinct axis names, as for other outputs.
  - `Decoder::decode_semantic` and `Decoder::semantic` serve schemas with a `decoder: semantic` output, programmatic configurations with a `DecoderType::Semantic` output (Python `Decoder.new_from_outputs`, C `ef_decoder_params_add_output`), and ModelPack segmentation outputs (fast by default, keeping the output's `activation_applied`); `decode` returns `NotSupported` for a semantic model. `ModelType::Semantic` marks such a decoder. Tensors bind by name, then shape, then schema position.
  - `DecodeMode::code`/`from_code`: `Accurate` 0, `Fast` 1.
  - Python: `Decoder.decode_semantic(model_output, dst, confidence=None, *, mode=None, letterbox=None)`, `Decoder.semantic_classes`, `Decoder.semantic_mode` and `DecodeMode`. C: `ef_decoder_decode_semantic`, `ef_decoder_semantic_classes`, `ef_semantic_options` with `ef_semantic_options_new`/`_free`/`_set_mode`/`_set_letterbox`, and `ef_decode_mode`.
- **Semantic segmentation metadata (`edgefirst-decoder` schema, EDGEAI-2329).** Additive to `schema_version: 2`.
  - `input.preprocessing` parses into `InputSpec::preprocessing`: `normalization` as a preset (`unsigned`, `signed`, `raw`, `imagenet`) or per-channel `mean`/`std` on 0–255 values, `resize` (`stretch`, `letterbox`), `interpolation`, and `letterbox` with `placement` (`center`, `top_left`), `pad` and `pad_space` (`pixel`, `normalized`). `Normalization::mean_std` resolves either form to per-channel coefficients, and `SchemaV2::validate` checks them.
  - `decoder: semantic` (`DecoderKind::Semantic` and `DecoderType::Semantic`, code 2; C `EF_DECODER_TYPE_SEMANTIC`, Python `DecoderType.Semantic`) and the output fields `upsample` (`method`, `align_corners`), `decode_mode` (`accurate`, `fast`), `threshold` and `background_index`, held in `LogicalOutput::semantic`.
  - Reserved mask-classification outputs: types `class_logits` and `mask_logits`, the `num_queries` dimension (`EF_DIM_NAME_NUM_QUERIES`, 11), and the `no_object_index` and `mask_activation` fields. They parse but are not decoded yet.
  - `int64` dtype (`DType::Int64`) for class maps from an in-graph argmax. C: `EF_INFER_DTYPE_INT64` (an alias of `EF_DTYPE_I64`). Python and schema JSON: `"i64"`, with `"int64"` also accepted.
  - `to_legacy_config_outputs` returns `NotSupported` for the semantic decoder and the reserved types.
- **Hardware H.264 encoding (`edgefirst-codec`, new `video` module).** `VideoEncoder` compresses image tensors with any V4L2 stateful memory-to-memory encoder, found by capability (i.MX 8M Plus `vsi_v4l2`, i.MX 95 Wave6). `EDGEFIRST_CODEC_V4L2_ENCODER` names the device node to use.
  - DMA-BUF sources are imported without a copy. NV12 goes through the two-plane `NV12M` layout where the device offers it, so `FrameOptions::crop` encodes a region of a larger source and separately allocated chroma planes work. `encode()` returns once the device has read the source.
  - `EncoderConfig` sets the size, input format, frame rate, bitrate, GOP, profile and level. `repeat_headers` puts the SPS and PPS on every IDR, including forced key frames (`FrameOptions::keyframe`) on devices that repeat them only at the start of a GOP.
  - `EncodedFrame` carries the Annex B access unit, a key-frame flag and the caller's PTS, which is returned unchanged even though V4L2 keeps timestamps at microsecond resolution.
  - `flush()` drains the encoder with `V4L2_ENC_CMD_STOP` and returns every pending access unit; the next frame starts a new stream with an IDR.
  - Example `video-encode`, and device-gated tests in `crates/codec/tests/video_encode.rs`.
- **Hardware H.264 decoding (`edgefirst-codec` `video` module).** `VideoDecoder` decodes access units with any V4L2 stateful memory-to-memory decoder, found by capability (i.MX 8M Plus `vsi_v4l2`, i.MX 95 Wave6). `EDGEFIRST_CODEC_V4L2_DECODER` names the device node to use, and `access_units()` splits an Annex B byte stream.
  - `decode()` returns every `DecodeEvent` that is ready: decoded pictures in presentation order with the caller's PTS, and `Reconfigured` with the `StreamInfo` (visible size, crop in the coded picture, colorimetry, pool) when the stream's format becomes known or changes mid-stream.
  - A `DecodedFrame` lends an NV12 DMA-BUF tensor of the visible picture over the device's buffer, without a copy; the buffer goes back to the device when the frame is dropped. Frames import into the image crate's GPU paths without a copy.
  - `OutputPool::Allocate { count }` sizes the pool for the frames the caller holds, plus the device's minimum and one buffer to decode into; `OutputPool::Provided` decodes into the caller's DMA-BUFs. Where a device will not import DMA-BUFs, its own buffers are exported instead (`StreamInfo::memory`).
  - `flush()` drains with `V4L2_DEC_CMD_STOP` and restarts both queues; the next access unit starts a new sequence.
  - Example `video-decode`, device-gated tests in `crates/codec/tests/video_decode.rs` that compare every picture with a reference decode, and `crates/image/tests/decoded_video_import.rs` for the GPU import.
- **Named C codes for every image and decoder option.** `edgefirst/image.h` declares `ef_rotation`, `ef_flip`, `ef_color_mode`, `ef_fit` and `ef_compute_backend`; `edgefirst/decoder.h` declares `ef_nms`, `ef_decoder_type`, `ef_decoder_version`, `ef_output_type`, `ef_dim_name`, `ef_match_metric`, `ef_merge_mode` and `ef_model_source`. The functions keep their `uint32_t` parameters.
- **One numbering per option vocabulary (`edgefirst-image`, `edgefirst-decoder`).** `Rotation`, `Flip`, `ColorMode`, `ComputeBackend`, the new `FitMode` (with `Fit::mode` and `Fit::from_mode`), `Nms`, `DecoderType`, `DecoderVersion`, the new `configs::OutputType` (with `ConfigOutput::output_type`), `DimName`, `MatchMetric`, `MergeMode` and `ModelSource` now carry `code()`, `from_code()`, `as_str()`, `from_str_code()` and `all()`. The C enumerators and the Python enum values are checked against `code()` when the bindings are built. `configs::NMS_OFF_CODE` (0) is the code for no NMS, and `Nms::option_code` / `Nms::from_option_code` convert `Option<Nms>`. `schema::DType`, `schema::NmsMode`, `schema::DecoderVersion` and `schema::DecoderKind` take their codes from the same declarations.

### Changed

- **Per-scale decode skips anchors below the score threshold (`edgefirst-decoder`, EDGEAI-2349).** Before decoding, each anchor's raw integer class scores are compared with the score threshold mapped into the quantized domain, and only the anchors that can reach it have their boxes, scores and mask coefficients decoded. Detections are unchanged. On a VisDrone YOLOv8n 1344×768 smart model on i.MX 95, at the validation threshold of 0.001, about 9% of the anchors are decoded and the per-scale stage drops from 16.9 to 3.7 ms per frame. Float score outputs, and score thresholds of 0 or 1, are decoded in full as before.
- **Breaking (Rust): the tensor backend is no longer a Cargo feature.** Rust consumers always get the statically linked implementation and name nothing. The dynamic backend, which the C libraries and Python wheels use to share one `libedgefirst_tensor`, is selected by `--cfg edgefirst_tensor_dynamic`, set only for those builds by a `.cargo/config.toml` in each of their crate directories (see ARCHITECTURE.md, Tensor Backend Selection). Migration: remove `"static"` from any `features` list naming it on `edgefirst-tensor`, `-codec`, `-image`, `-decoder` or `-tracker`; `default-features = false, features = ["static"]` becomes `default-features = false`.
- **The C libraries and Python wheels are built from their crate directories.** `image-capi`, `codec-capi`, `decoder-capi` and the `tensor`, `codec`, `image` and `decoder` wheels select the dynamic backend through their own `.cargo/config.toml`, which Cargo and maturin read when run from that directory (`make capi-libs`, `make package`, `make wheel`, `make install-python` and `pip install crates/python-<name>/` do). From the repository root they need `--config .cargo/tensor-dynamic.toml` and fail with a message naming the fix otherwise. `tensor-capi` refuses the dynamic backend.
- **Release artifacts link with fat LTO in a single codegen unit.** The `release` profile, used for the published C libraries, wheels and crates' release builds, sets `lto = "fat"` and `codegen-units = 1`; the five C libraries total about a fifth less. `release` now runs only for shipped artifacts: CI and test builds, including the PR packaging smoke tests, use the `profiling` profile (thin LTO, line tables), and `make package PACKAGE_PROFILE=profiling` packages a test build.
- **`edgefirst-image`: faster CPU normalization and output-pad fill.** The f32 affine kernel and the letterbox pad fill no longer rely on inlining to vectorize, so they stay fast under fat LTO; a 720p NV12 → 640×640 normalized planar f32 convert takes 1.05 ms instead of 1.41 ms on x86_64.
- **A test that cannot exercise what it tests reports `WARNING: SKIPPED: <reason>`, and an allocation the host should serve fails the test instead of skipping it.** A DMA-BUF allocation must succeed whenever the heap probe says the heap is usable. Only an allocation that can legitimately fail on the host skips, with a warning. `.github/scripts/test_warnings.py` collects the warnings into the CI step summary, and `scripts/on-target-run.sh` lists them per board. See TESTING.md.
- **Breaking (`edgefirst-image`): `convert`, `convert_deferred` and `convert_with_fence` take `Option<ConvertOptions>`** in place of `rotation`, `flip` and `crop`; `None` is the default convert. `ConvertOptions::new().rotation(r).flip(f).crop(c)` rebuilds the old arguments. `MaskOverlay::with_letterbox_crop(&crop, ..)` is now `with_convert_options(&options, ..)`. `Rotation` and `Flip` implement `Default`. Python keeps its positional arguments.
- **Breaking (C ABI): the convert functions take `const ef_convert_options *`** in place of `rotation`, `flip` and `const ef_crop *`, and `ef_crop` is removed. Unknown codes are refused by the setters. A convert whose options cannot apply to the destination returns `EINVAL` rather than `EIO`. `ef_image_abi_version` is now 3.
- **`edgefirst-image`: an i8 or u8 destination's `Quantization` now shapes its output.** A destination carrying quantization other than scale 1/255 with zero point -128 (i8) or 0 (u8) is quantized with it, on the CPU or GL path; before, it got the plain mapping regardless.
- **Breaking: the cross-package tensor descriptor's `kind` uses the `TensorMemory` codes, and `ABI_VERSION` is 2.** `TensorDesc::kind` had its own numbering, in which 1 meant DMA-BUF while `TensorMemory` code 1 is `Shm`. `protocol::kind` now re-exports the `TensorMemory` wire constants: `MEM`=0, `SHM`=1, `DMABUF`=2, `IOSURFACE`=3, `PBO`=4, `CUDA`=5, `D3D11_TEXTURE`=6. `kind::HOST` is replaced by `kind::MEM` and `kind::SHM`, which a producer now reports separately, and `TensorDesc::is_host()` tests for either. `kind::CUDA_DEVICE` is renamed `kind::CUDA`. A `DmaBuf` tensor still reports the concrete backing: `DMABUF` on Linux and Android, `IOSURFACE` on macOS and iOS, `D3D11_TEXTURE` on Windows. An importer refuses a version-1 descriptor, so `edgefirst.*` Python packages from this release do not exchange tensors with packages from 0.35.x or earlier. The capsule name (`edgefirst_tensor_v2`) and layout are unchanged.
- **Breaking: `PixelFormat::to_fourcc()` returns V4L2 pixel format codes.** `Rgb` is now `RGB3` (was `RGB `), `Rgba` is `AB24` (was `RGBA`), `Bgra` is `AR24` (was `BGRA`) and `Grey` is `GREY` (was `Y800`); the YUV formats are unchanged. `from_fourcc()` accepts the new codes only. The descriptor's `fourcc` field carries the same codes. `PixelFormat`'s `Display` text is unchanged.
- **Breaking (`edgefirst-tensor-abi`): `EfStorageKind::D3d11Texture` and `EfCompressionRequest`.** `EfStorageKind` gains a variant, which breaks an exhaustive `match` on it.
- **Breaking (`edgefirst-decoder`): schema additions for semantic segmentation.** `InputSpec` gains `preprocessing` and `LogicalOutput` gains `semantic`, so struct literals need the new fields (`None` and `Default::default()`). `DecoderKind`, `DecoderType`, `LogicalType`, `PhysicalType`, `DType` and `DimName` gain variants, which breaks exhaustive `match`es.
- **Breaking (`edgefirst-codec`):** `CodecError` gains `NoDevice`, `InvalidConfig`, `InvalidInput`, `Device` and `Timeout` for video encoding, and `PoolExhausted` for video decoding. Exhaustive `match`es on `CodecError` need new arms.
- **Breaking (Python): `Flip` and `Nms` use the C numbering.** `Flip.Vertical` is now 1 and `Flip.Horizontal` 2, matching `EF_FLIP_*`; they were swapped. `Nms.Auto` is now 1, `Nms.ClassAware` 2 and `Nms.ClassAgnostic` 3, matching `EF_NMS_*`; they were 2, 1 and 0. Code that uses the members by name is unaffected; code that passes or compares their integer values must be updated.
- **Breaking (C ABI): model I/O dtype codes are the tensor dtype codes.** `ef_infer_signals_add_input` and `ef_infer_signals_add_output` take an `EF_DTYPE_*` code. `EF_INFER_DTYPE_*` are now aliases of `EF_DTYPE_*` instead of `0x100`–`0x107`; code compiled against the old header passes values that are now `EINVAL` and must be rebuilt. `EF_DTYPE_U64` and `EF_DTYPE_F64` are `EINVAL`. `ef_decoder_abi_version` is now 3.
- **Breaking (C API): unknown option codes are refused.** An unknown `color_mode` passed to `ef_image_processor_draw_decoded_masks` or `ef_image_processor_draw_proto_masks` returns `EINVAL`; it was drawn as `EF_COLOR_MODE_CLASS`. An unknown `ef_tiling_config.fit` makes the tiling functions fail; any non-zero value used to mean letterbox. An unknown `dims` code passed to `ef_decoder_params_add_output` returns `-1`; it was read as an unrecognised axis. `EF_DIM_NAME_UNKNOWN` (10) still names one. `ef_image_abi_version` is now 2; the decoder change is covered by `ef_decoder_abi_version` 3.
- **Breaking (schema JSON): model dtypes are written with the tensor dtype names.** `schema::DType` serializes as `"i8"`, `"u8"`, `"i16"`, `"u16"`, `"i32"`, `"u32"`, `"f16"`, `"f32"` and `"i64"`, the strings `edgefirst_tensor::DType::as_str` uses; it wrote `"int8"`, `"uint8"`, ... `"float32"`, `"int64"`. Both spellings are accepted when reading a schema and by the Python `infer_ultralytics_schema`, so existing `edgefirst.json` files still load. A consumer that reads JSON produced by the HAL, such as the inferred schema, sees the new names.
- **Breaking: CPU access declarations are enforced, and the default is `ReadWrite`.** A tensor's `CpuAccess` covers all CPU access to it, including the HAL's own CPU work (the CPU image backend, G2D's CPU post-passes, codec decodes, decoder outputs). A CPU map, pin or sync bracket whose direction it does not cover — a read of a `Write` or `None` tensor, a write of a `Read` or `None` tensor — fails with the new `Error::CpuAccessDenied { declared, requested }` on both tensor backends; it was a warning on the Rust side.
  - Default: `ReadWrite` everywhere: `CpuAccess::default()`, `ImageDesc::new` and `ef_tensor_image_desc_new`, and the Python `Tensor.image`, `ImageProcessor.create_image`, `alloc_tile_batch`, `Tensor.from_d3d11_texture` and `from_d3d11_shared_handle` (`access="readwrite"`). `None`, `Read` and `Write` remain explicit modes for shared memory, DMA-BUF, IOSurface and Windows NT handles.
  - Cost of the default on GPU-only pipelines: a D3D11 import or allocation creates a staging texture; an Android gralloc allocation requests `CPU_READ_OFTEN | CPU_WRITE_OFTEN`, which may give linear, CPU-cached memory without vendor tiling or compression; a DMA-BUF gets a cached mapping with both sync directions. Linux DMA-BUF allocation is unchanged. Pass `access="none"` (`CpuAccess::None`) for buffers only hardware touches. A compression request (`Compression`/Python `compression=`) needs `access="none"` passed explicitly, in Rust and Python alike.
  - Write-only maps: a `Write` map is valid only for a pass that overwrites the whole buffer. `TensorTrait` gains `cpu_access`, `view_origin`, `is_view`, `write_access`, `map_for_write` and `map_for_partial_write`; `map_for_write` maps a whole tensor `Write` on a write-only declaration and a view `ReadWrite`, and `map_for_partial_write` always maps `ReadWrite`. A tensor rebuilt from a view's descriptor is a view too: the descriptor reports the new `VIEW` flag bit and `import_descriptor` marks the alias with the new `Tensor::mark_view` (C `ef_tensor_mark_view`, read with `ef_tensor_is_view`), so a Python convert into a `Write`-declared view is refused as it is in Rust.
  - `create_image` and `alloc_tile_batch` add to the declaration what the processor's own convert may do to the image as a destination on the CPU: `Write` when it may fill the whole image (CPU backend, host memory, a format or F16/F32 dtype the GPU does not render), and `ReadWrite` when a pass reads back what it wrote or writes only part of it (an `I8` destination through the CPU or G2D, a `Bgra` destination through the CPU, a G2D `Rgb` letterbox border). `alloc_tile_batch` adds any predicted write as `ReadWrite`, since tiles are written through views. A PBO image is always `ReadWrite`. Nothing is added for use as a convert source or for a CPU mask draw.
  - Up-front checks: a CPU `convert` (source `Read`; destination `Write`, or `ReadWrite` for a view, a placement with no fill colour, the `I8` bias and the BGRA swizzle), a G2D `convert` (`ReadWrite` for `I8` and for an `Rgb` letterbox border), a CPU mask draw (destination `ReadWrite`), `decode_into` on the CPU decoders and the V4L2 scratch copy-out (`Write`) and `decode_semantic` (input `Read`, outputs `Write`) refuse an uncovered caller tensor before doing any work. A V4L2 decode whose zero-copy path is declined and whose copy-out the declaration refuses returns `CpuAccessDenied` instead of falling back to the CPU decoder, and resets the device stream without counting a hardware failure.
  - A destination left without CPU access needs the GPU to accept the whole convert: when GL or G2D declines it and the CPU fallback is refused for access, `convert` returns the new `Error::CpuFallbackDenied { declined, denied }` naming the GPU's reason.
  - The cross-package descriptor reports the declaration in three new `flags` bits (`CPU_ACCESS_DECLARED`, `CPU_READ`, `CPU_WRITE`), and `import_descriptor` narrows the imported alias to it with the new `restrict_cpu_access` (C `ef_tensor_restrict_cpu_access`), which never widens, so a Python or C alias refuses what its producer refuses. A Windows D3D11 texture import opens the texture with the producer's declaration, so a `Write`-declared texture is imported without a staging texture.
  - **Rust:** new helpers `CpuAccess::require`, `union` and `intersection`, and `cpu_access_denied()` on `edgefirst_tensor::Error`, `edgefirst_image::Error`, `CodecError` and `DecoderError`, which finds the refusal in any form. `DecoderError` implements `From<edgefirst_tensor::Error>`. The new variants `edgefirst_tensor::Error::CpuAccessDenied`, `edgefirst_image::Error::CpuFallbackDenied` and `DecoderError::Tensor` break exhaustive `match`es on those enums. `map_for_write` is a `TensorTrait` method, so callers need the trait in scope. `map()` and `map_mut()` ask for `ReadWrite` and fail on a `Read`- or `Write`-declared tensor; use `map_read()` or `map_for_write()`. The `CpuAccess::None` refusal message is `<op>: CpuAccess::None is not a CPU access direction`.
  - **Python:** a refused access raises `PermissionError` (an `OSError`) instead of `RuntimeError`, from maps, pins, `convert`, the draw and tiling calls, `Tensor.decode_image`/`decode_image_file`, `decode_into`, and `Decoder.decode`, `decode_tracked`, `decode_proto` and `decode_semantic`. `Tensor.map()`/`try_map()`, whose default is `"readwrite"`, raise on a `"read"`- or `"write"`-declared tensor; pass `access=`. The new read-only `Tensor.declared_cpu_access` reports the declaration (`"none"`, `"read"`, `"write"` or `"readwrite"`).
  - **C:** see the C ABI entries below.
  - Migration: declare the access you use, or rely on the new `ReadWrite` default; code that relied on `None` as the default must pass it explicitly. On Android, pass `None` for buffers you never map.
- **`edgefirst-image`: CPU `Interpolation::Bilinear` samples two taps per axis at every scale**, matching the GL backend and OpenCV `INTER_LINEAR`; it was antialiased below 1×, as PIL is. CPU downscales are sharper and their output bytes change, and the cropped-convert golden fixtures are regenerated; upscales are unchanged.
- **Breaking (C ABI): image, codec and decoder functions return `EACCES` for a refused CPU access.** `ef_image_processor_convert`, `_convert_deferred`, `_convert_fence`, `_convert_fence_handle`, both draw calls, `ef_image_processor_tile_one`, `ef_image_decoder_decode_into`, `ef_codec_save_jpeg`, `ef_dequantize`, `ef_decoder_decode`, `ef_decoder_decode_tracked` and `ef_decoder_decode_semantic` return `EACCES` where they returned `EIO` or `EBADMSG`. `ef_image_processor_tile_into` sets `errno` when it returns `NULL`: `EINVAL` for bad arguments, `EACCES` for a refusal, otherwise the image errno.
- **Breaking (C ABI): image errors map to one errno set.** The convert, draw and tiling calls return `ENOTSUP` for an unsupported format, an unsupported or unimplemented operation, or no converter (they returned `EIO`), and `EINVAL` for an invalid crop, an invalid shape or a tensor with no pixel format. A `BGRA` background onto a zero-copy draw destination returns `ENOTSUP` (it returned `EIO`).
- **Breaking (C ABI): CPU access declarations are enforced, and `ef_tensor_abi_version` is now 2.** `ef_tensor_map`, `ef_tensor_try_map` and `ef_tensor_sync_for_*` return `EACCES`, and `ef_tensor_copy_to` `-EACCES`, with a message naming both accesses, for any direction the tensor's declared `ef_cpu_access` does not cover — reads included; only writes were refused before. `ef_tensor_image_desc_new` defaults to `EF_CPU_ACCESS_READ_WRITE` (it was `EF_CPU_ACCESS_NONE`), so a compression request must set `EF_CPU_ACCESS_NONE` explicitly. `ef_unplanned_cpu_access_count` is removed (see Removed). `ef_tensor_cpu_access` reads the declaration and `ef_tensor_restrict_cpu_access` narrows it; `ef_tensor_is_view` reports a view, including one `ef_tensor_mark_view` marked after a descriptor import.

### Removed

- **Breaking (Rust, C ABI): `unplanned_cpu_access_count()` and C `ef_unplanned_cpu_access_count` are removed.** No CPU access can exceed its declaration any more, so there is nothing to count (see Changed). `ef_tensor_abi_version` is now 2.
- **The `static` and `dynamic` Cargo features** of `edgefirst-tensor`, and the `static` feature of `edgefirst-codec`, `edgefirst-image`, `edgefirst-decoder` and `edgefirst-tracker` (see Changed).
- **The `dma_test_formats` and `g2d_test_formats` features of `edgefirst-image`.** The DMA-BUF and G2D test tiers always build and skip at run time without the hardware; `HAL_TEST_REQUIRE_DMA=1` and the new `HAL_TEST_REQUIRE_G2D=1` turn those skips into failures.
- **The `dynamic-test-link` feature of `edgefirst-tensor`.** Under the dynamic backend the crate's own test binaries now always link `libedgefirst_tensor`.

### Fixed

- **`edgefirst-image` did not compile without its `opengl` feature.** `ImageProcessor::convert_with_fence` returns `CompletionFence`, which was only exported with `opengl`; the type is now always exported. The nightly lane checks every pair of features again.
- **`edgefirst-codec`: building `edgefirst-image` (or another crate that depends on the codec with `default-features = false`) on its own failed to compile the codec.** The codec chose between two code paths with its own `static` feature, because `edgefirst-tensor`'s static and dynamic backends offered different methods. Both backends now offer `TensorDyn::chroma_dyn`, `TensorDyn::dmabuf` and an inherent `Tensor::from_fd`, so the codec has no backend-specific code. CI now checks each published crate on its own (`make check-standalone`).
- **`edgefirst-image`: a GL `PlanarRgb`/`PlanarRgba` letterbox whose pad channels differ left the band unfilled.** The single-pass planar route (DMA-BUF destinations) filled the band only when all channels of the pad were equal, so a pad such as `[0, 64, 255, 255]` left it holding the destination's previous contents. Each plane is now filled with its own value.

## [0.35.0] - 2026-10-12

### Added

- **Physically contiguous DMA-BUF on request, and a query for it (`edgefirst-tensor`, `edgefirst-image`).** Capture engines without an IOMMU, such as the i.MX 8M Plus ISI, can only write into physically contiguous memory, and since 0.33 a DMA-BUF allocation silently falls back to the non-contiguous system heap when the CMA heap is full.
  - `ImageDesc::with_contiguous(true)` allocates from the CMA heap only, through `Tensor::image_desc`, `TensorDyn::image_desc` and `ImageProcessor::create_image_desc`. When there is no CMA heap or it cannot fit the image, allocation fails with an error naming `/dev/dma_heap/linux,cma` instead of falling back to the system heap, a PBO or host memory. Default allocations are unchanged.
  - `Tensor::contiguity()` and `TensorDyn::contiguity()` return the new `Contiguity`: `Contiguous` for CMA, `NonContiguous` for the system heap, and `Unknown` for an imported fd and every other kind of memory.
  - C: `ef_tensor_image_desc_set_contiguous`, `ef_tensor_image_desc_contiguous`, `ef_tensor_contiguity` and the `ef_contiguity` enum.
  - Python: `Tensor.contiguity`, and `contiguous=True` on `Tensor.image` and `ImageProcessor.create_image`.
- **`PixelFormat::is_rgb_or_hsv()`.** Reports whether a format is RGB or HSV, the flag `Colorimetry::from_v4l2` now takes. `Rgb`, `Rgba`, `Bgra`, `PlanarRgb` and `PlanarRgba` are; `Grey` and the YUV formats are not.

### Changed

- **Breaking: `Colorimetry::from_v4l2` takes `is_rgb_or_hsv`.** The flag says whether the negotiated format's pixel encoding is RGB or HSV. It is the fifth argument in Rust and Python (`Colorimetry.from_v4l2`). In C it comes before `out` in `ef_codec_colorimetry_from_v4l2`, and `ef_codec_abi_version` is now 2.

### Fixed

- **Segmentation masks from models with uint8 or uint16 prototype outputs are no longer noise.** The decoder narrowed every non-int8 prototype tensor to int8 by keeping the low byte, while still applying the tensor's own scale and zero point. QNN models converted with the logical split, which output uint16 (w8a16) or uint8 (w8a8) prototypes, lost most of their mask accuracy: yolov8n-seg on the IQ-9075 scored 11.2 mask mAP50-95 instead of 29.3. Such prototypes are now dequantized exactly. Models with int8 or float prototypes, including every TFLite model, are unaffected.
- **An RGB V4L2 format with `quantization = DEFAULT` is full range.** `Colorimetry::from_v4l2` resolved a `DEFAULT` quantization from the colorspace alone, so an RGB camera reporting sRGB was published as limited range. It now follows the kernel's `V4L2_MAP_QUANTIZATION_DEFAULT`: a `DEFAULT` quantization is full range for an RGB/HSV format, whatever the colorspace, and for `V4L2_COLORSPACE_JPEG`; limited for a YUV format in any other recognised colorspace; and unset for a YUV format in a `DEFAULT` or unrecognised colorspace, so the at-use height heuristic decides.

## [0.34.1] - 2026-10-07

### Fixed

- **Resizing NV12 DMA-BUF sources on Mali (i.MX 95) was up to 2.4x slower in 0.34.0.** Mali imports no two-channel 8-bit format, so the hardware-filtered bilinear resize could not bind the chroma plane and fell back to the shader blend. On GPUs with `GL_EXT_YUV_target`, these resizes now sample one NV12 import as raw YUV through the texture unit and apply the exact colour matrix in the shader.

## [0.34.0] - 2026-10-06

### Added

- **`Interpolation` control for `convert()`.** `ImageProcessorConfig::interpolation` takes `Interpolation::Bilinear` (default) or `Interpolation::Nearest`; `ImageProcessor::set_interpolation` changes it, and `EDGEFIRST_INTERPOLATION=nearest|bilinear` overrides both. It is also exposed in Python (`ImageProcessor(interpolation=...)`, `set_interpolation`) and the C API (`ef_image_processor_set_interpolation`). The CPU backend switches its resizer and the GL backend its source filtering. G2D's scaling filter is fixed, so under `Nearest` G2D declines converts that resize and leaves them to GL or the CPU backend. Converts that do not resize read each source pixel exactly in either mode. `GlCacheStats::nv_uv` reports the new cache of chroma-plane imports used by hardware-filtered NV resizes, and its totals include it.

### Changed

- **`edgefirst-codec` uses `edgefirst-v4l2` for V4L2.** The V4L2 JPEG backend uses the shared `edgefirst-v4l2` crate for device discovery, its buffer queues, events and UAPI definitions. Its private copies of these are gone, and `edgefirst-codec` no longer depends on `nix` or `libc` directly. Decoding is unchanged.
  - The decoder opens the device non-blocking.
  - It refuses to stage a JPEG into an OUTPUT buffer the driver still holds.
  - After a failed setup it also releases queues it had started, so the next decode starts clean instead of failing until the circuit breaker trips.

### Fixed

- **GL conversion from NV12, NV16 and NV24 used nearest-neighbour sampling when it resized.** The in-shader YUV path read one source texel per output pixel. It is the default on NVIDIA, Mali, V3D, Tegra and Adreno, and Vivante takes it in `ColorimetryMode::Exact`. Letterbox, upscale and downscale converts therefore came out aliased: on VisDrone, YOLOv8n scored 0.012–0.026 mAP50-95 below the CPU backend. These converts now resample bilinearly with half-pixel centres, which matches OpenCV `INTER_LINEAR`. The texture units do the filtering, sampling luma from the combined plane and chroma from a view of the chroma plane. Where that view cannot be bound, a shader blend takes over; `EDGEFIRST_GL_NO_NV_HW_FILTER=1` forces it. Converts that do not resize are unchanged.
- **GL converts of a source crop were shifted and blurred.** The filtered GL paths mapped a crop's edges half a texel inward, to keep sampling inside the crop. This changed the crop's scale. A crop drawn at its own size, such as a SAHI tile, was sampled up to half a pixel off and blurred: a one-pixel checkerboard came out grey. Resized crops were stretched by the same amount. Crops now map from their true edges, and each sample is clamped to the crop instead. 1:1 crops are exact, and resized crops resample with OpenCV `INTER_LINEAR` geometry. This applies to every GL source path, including the i.MX 8M Plus NV12 default.

## [0.33.0] - 2026-09-30

### Added

- **Multi-label decode on every NMS decode path** (`edgefirst-decoder`). `DecoderBuilder::with_multi_label(true)` now applies to split, quantized, 2-way, detection-only and ModelPack detection models, for both `decode` and `decode_proto`, not only fused float and per-scale models. With NMS disabled, multi-label no longer turns NMS back on. Quantized multi-label candidate selection reads the transposed score layout of a DMA-BUF output one contiguous class column at a time.
- **`Decoder::decode_for_tracking`** decodes one label per box whatever the decoder's multi-label setting, for callers that feed an external tracker. The Python `Decoder.decode_tracked` uses it.
- **`multi_label` in the Python decoder and the C API.** Every `Decoder` constructor takes `multi_label=`, and `Decoder.multi_label` reports the setting. C callers set it with `ef_decoder_params_set_multi_label` and read it back with `ef_decoder_multi_label`, which also reflects a model that declares it in metadata.
- **Qualcomm Adreno on Linux** (proprietary KGSL driver, validated on IQ-9075 / Adreno 663). The GL backend detects Adreno from `GL_RENDERER`/`EGL_VENDOR` and applies these fallbacks automatically. None of them apply on Android.
  - Uses the GBM EGL display; the EGL device-platform display crashes in `eglQueryString` on this driver.
  - Serializes GL across processors, and guards tensor `mmap`s against `eglDestroyImage`, which unmaps its driver mapping twice. The C API exposes this guard as `ef_tensor_with_cpu_mappings_excluded`, so a consumer linking `libedgefirst_tensor` shares the library's single guard.
  - Declines DMA-BUF imports at plane offsets that are not 64-byte aligned (sources and destinations), and semi-planar sources whose chroma is a separate DMA-BUF.
  - Uploads NV planes into a fresh texture rather than one that held an EGLImage.
  - Creates single-channel render targets with the sized `GL_R8` format.
  - Reports no GL float render support on a zero-copy backend, so float output goes to the CPU.

- **On-demand hardware tests and benchmarks across the board fleet** (`hardware-test.yml`, `hardware-bench.yml`, both `workflow_dispatch`). One job per board entry: a runner label, or labels joined by `+` that one runner must all carry (`imx95-frdm+ara240`). The default is one board per SoC, `imx8mp-evk, imx95-evk, rpi5, orin-nano, iq9075-evk`. The tests workflow runs the whole on-target suite plus the C-API gates, where the CI hardware lane runs a selection; the bench workflow runs every benchmark case and summarises medians across boards, with a CSV of every median. Each summary names the runner that ran each entry. With the `FLEET_RUNNERS_TOKEN` organisation secret, an entry no online runner carries is reported as unavailable instead of queuing for 24 hours.
- `scripts/on-target-bundle.sh` builds the self-contained bundle a board runs (tests: binaries, C-API libraries, G3 and gate sources; bench: benchmark binaries; both with merged testdata), and `scripts/on-target-run.sh` and `scripts/on-target-bench.sh` run it on the board. The fleet workflows and `scripts/on-target-test.sh` use the same bundle and scripts.

### Fixed

- **YUYV and NV12 sources in a PBO were converted on the CPU on a Jetson.** Without DMA-BUF import, `create_image` backs every source with a PBO, and the GL backend refused YUYV and NV12 from one ("PBO upload not supported", "NV R8 upload cannot map a PBO source", "Opengl doesn't support YUYV source texture"). Those are the formats cameras deliver. Where the platform has no zero-copy import, a PBO or host-memory YUYV/NV12 source now reaches the same shaders as an imported one on every route (packed, packed RGB, planar, and their int8 variants), copied on the GPU from the buffer rather than through a CPU map: 4-12x faster than the CPU converter on Orin Nano. Where the platform has zero-copy import, such sources stay on the CPU, which beats the upload there (Mesa V3D's PBO upload runs well behind it).
- **A 4K frame on a Raspberry Pi 5 lost DMA-BUF.** Its CMA pool is 64 MB, and a DMA-BUF allocation that CMA could not fit failed rather than trying the system heap, so `create_image` fell back to a PBO. DMA-BUF allocation now takes the system heap when the CMA heap is absent or full. System-heap memory is not physically contiguous; a consumer that cannot import it declines it as it declines any other import.
- **A PBO from another processor was bound by name in the wrong GL context.** GL buffer names belong to a context, and each processor has its own. Converting from or into a PBO that another processor allocated, or one wrapped with `ef_tensor_wrap_pbo`, read or wrote whichever buffer had that name in this context, or failed with a GL error. Such a PBO is now read and written through its own map, which the owning processor serves.
- **A planar GL convert after a packed-RGB one wrote wrong second and third planes on Vivante.** The packed-RGB route left its intermediate texture bound to texture unit 1, and the planar route, which samples the same texture on unit 0 through a per-plane swizzle, then produced wrong G and B planes (off by up to 173) for every later planar convert on that processor. The packed-RGB route now unbinds it.
- The float path's upload from host memory ignored a padded source pitch and sheared every row after the first.
- **`max_det` and `pre_nms_top_k` were ignored on some decode paths.** Flat and split YOLO detection models capped `Decoder::decode` output at the output `Vec`'s capacity (300 for `Vec::new()`) instead of `max_det`, and never applied `pre_nms_top_k`. YOLO26 end-to-end models also capped at the `Vec` capacity, and ModelPack detection never applied `pre_nms_top_k`. Every path now uses the decoder's `max_det` and `pre_nms_top_k`; the output `Vec`'s capacity is only an allocation hint, as documented. The `pre_nms_top_k` half of this changes detection-only output; see Changed.
- **With NMS bypassed, `max_det` kept the first anchors, not the best boxes** (`edgefirst-decoder`). `nms = None` on YOLO detection and ModelPack models truncated to `max_det` in anchor order. It now keeps the `max_det` highest-scoring boxes and returns them in descending score order, as the NMS paths and the segmentation paths already did.
- **Equal scores at the `pre_nms_top_k` cut were chosen arbitrarily.** The cut now keeps the lower anchor index among equal scores, so the candidates that reach NMS are reproducible against a reference decoder.
- **`ef_decoder_params_new` defaulted `max_det` to 100** (`libedgefirst_decoder`), not the library default of 300 it documents and the Rust builder and Python use. It is now 300; a C caller that relied on the old value gets up to 300 detections per frame, and `ef_decoder_params_set_max_det(p, 100)` keeps the old cap.
- **Quantized 2-way YOLO segmentation models could not be decoded.** `decode`, `decode_proto` and `decode_tracked` passed the detection tensor to candidate selection without transposing it, tripping a shape assertion for any real model. `decode` also left the mask-coefficient tensor untransposed, so mask generation failed a shape check whenever the anchor count differed from the prototype count. Both tensors are now transposed as in the split quantized path.
- A two-plane NV source whose GL import is refused now reports the import's reason instead of a misleading "draw_src_texture does not support Nv12".
- **`ef_tensor_builder_wrap` closed the caller's fd on some failures.** It adopted the handle before building the tensor, so a handle `from_fd` refused, or a format the builder could not apply, was closed on the way out while the other failures left it open. The dynamic backend's `TensorDyn::from_fd` closes the fd itself whenever `wrap` fails, and aborted on the double close ("IO Safety violation: owned file descriptor already closed"). `wrap` now adopts the handle only when it returns a tensor; on any failure the handle stays open and remains the caller's.
- **GL convert from a host-memory source into a DMA planar destination failed** on drivers that accept the destination import (Mali, V3D). The single-pass planar shader can only read a DMA source, so the convert ended with "OpenGL EGLImage requires DMA tensor, got Mem" and fell back to the CPU. A `Mem`/`Shm` source into a planar destination now takes the two-pass route, whose first pass uploads it. Vivante masked this: it refuses an unaligned destination import, and that refusal already re-planned the convert.

- **Blob import dropped per-channel zero points.** An asymmetric per-channel quantized tensor exported with `blob::export` came back from `blob::import` as symmetric. Import now rebuilds `Quantization::per_channel` when zero points are present. Quantization the header declares but cannot be rebuilt (bad axis, mismatched counts) is an `InvalidArgument` error rather than a silently unquantized tensor.
- **Blob reference-mode import lost quantization** on both the Unix and D3D11 paths.
- **Some valid blobs could not be parsed.** The strings region was padded relative to its own start rather than the blob, so an export whose quantization arrays ended 4-byte aligned (e.g. per-tensor symmetric) failed `BlobView::parse`.
- **Padded planar tensors reported the wrong plane stride.** For `[C, H, W]` with a row stride, the descriptor, blob and `ef_tensor_strides` now report `[row_stride * H, row_stride, esz]`, agreeing with the plane table and the mapped layout. Previously `strides[0]` was the tight `H * W * esz` (descriptor, blob) or the row stride (C API). A padded batched `[N, ...]` image now steps `N` over one padded image, and `batch(n)` starts at that padded offset rather than at `n` tight images, which put the element inside the previous element's padding. A single image blob refuses a batched tensor instead of describing it as one image.
- **Python planar and semi-planar tensors with a padded pitch.** The buffer protocol (`memoryview`, `np.asarray`, `TensorMap.numpy()`) padded only the outermost stride, so a planar `[C, H, W]` view started each plane inside the previous plane's row padding. `from_numpy` assumed one padded row per pixel of height and refused padded planar tensors, and semi-planar ones whose combined `H*k` rows exceed the height. Both now use the same strides as the descriptor, including a one-row image whose pitch exceeds its whole logical size. `from_numpy` refuses a pitch that is not a whole number of elements rather than truncating it.
- **`Tensor::width()`/`height()` on a batched `[N, H, W, C]` image** returned H as the width, which gave `batch()` and strided maps the wrong pitch. They now describe one element of a batched tensor and return `None` for ranks that are not an image (previously a panic on a flattened formatted tensor). Strided maps and `copy_to_flat` of a batched packed tensor now cover all `N * H` rows.
- **`configure_image` could keep a stale row stride** when reconfiguring to the same format, reporting a pitch below the new width's minimum.
- A reference import whose producer pitch the format refuses is now an error instead of being ignored.
- DRM ioctl request codes are built with nix's `request_code_*` macros instead of hand-rolled x86/ARM encoding.

### Changed

- **`scripts/on-target-test.sh` runs one invocation per host at a time.** Two runs against the same host shared its remote directory and its local results directory, so one could read back the other's results: a `PASS` with a fraction of the suite, as a filtered run's 31 tests were reported for another run's `rpi5-hailo`. Each host is now locked for the whole deploy, run and fetch, and a host another run holds is reported as `BUSY` with the holder's name instead.
- **`hardware-bench.yml` gives each board 120 minutes**, up from 90: the i.MX 8M Plus (Cortex-A53) took 60 minutes for every case.
- **Class-aware NMS is the default** (`edgefirst-decoder`). `Nms::Auto` resolves to `ClassAware` when the model config does not set `nms`, and `Nms::default()` is `ClassAware`, matching trainer validation (ModelPack, Ultralytics) and COCO evaluation. Overlapping objects of different classes (a person on a bicycle) are no longer suppressed against each other. A v1 config that says `"nms": "auto"` now takes this default instead of becoming class-agnostic. Configs that set `nms: class_agnostic` are unaffected. The C and Python ABI is unchanged but output changes: `ef_decoder_params_set_nms(p, 1)`, the C default, and `Nms.Auto`, the Python default, now mean class-aware NMS for a config without `nms`, so deployed ModelPack models and v1 `"nms": "auto"` models return more boxes where objects of different classes overlap.
- **ModelPack detection honours the NMS mode.** ModelPack detection models (flat and split) previously ran class-agnostic NMS regardless of the configured mode; they now use the decoder's resolved mode, and `nms = None` bypasses NMS as it does for YOLO. A ModelPack config with no `nms` key (older YAML/JSON configs) therefore now gets class-aware NMS; exports that declare `"nms": "class_agnostic"` keep class-agnostic NMS.
- **Multi-label decode can be declared in `edgefirst.json`.** The optional top-level `nms_multi_label` key enables it for a model; `with_multi_label`, the Python `multi_label` argument and `ef_decoder_params_set_multi_label` override it. This replaces the 0.25.2 rule that multi-label was builder-only. Because a model file can now switch every untracked `decode` (including `ef_decoder_decode` and the Python `decode`) to validation decode, building a decoder whose multi-label comes from metadata logs a warning naming `nms_multi_label`. `decode_tracked`, `decode_proto_tracked` and the Python `decode_tracked` always decode one label per box and log a warning once per decoder when it has multi-label enabled, instead of failing a `debug_assert`.
- **`pre_nms_top_k` now caps detection-only models** (`edgefirst-decoder`, C API, Python). Flat and split YOLO detection and ModelPack detection used to send every score-passing candidate to NMS; they now keep the top `pre_nms_top_k` by score first, as the segmentation paths did. With the default of 300 this drops candidates on any frame where more than 300 pass the score threshold, typically only at validation thresholds (~0.001). Set `pre_nms_top_k` to `0` (unbounded) for validation, or to at least the anchor count under argmax decode. Equal scores at the cut keep the lower anchor index.
- **Multi-label decode defaults `pre_nms_top_k` to 30 000** (`edgefirst-decoder`, C API, Python), Ultralytics' `max_nms`, when multi-label is on (from the API or `nms_multi_label`) and the cap was not set explicitly; multi-label emits up to anchors × classes candidates, which 300 would truncate. An explicit `with_pre_nms_top_k`, `ef_decoder_params_set_pre_nms_top_k` or `decoder.pre_nms_top_k` still wins, and `0` means unbounded everywhere. The tracking entry points (`decode_tracked`, `decode_proto_tracked`, `decode_for_tracking`, Python `decode_tracked`) decode argmax, so they keep the 300 default unless the cap was set explicitly. In Python, assigning `decoder.pre_nms_top_k` makes the cap explicit for every decode (even if it equals a default), reading it returns the cap `decode` uses, and assigning `None` restores the defaults. The new `DEFAULT_PRE_NMS_TOP_K` and `MULTI_LABEL_PRE_NMS_TOP_K` constants name both defaults. The C API no longer passes its own 300 to the builder, so it follows the same rule.
- **Multi-label decode honours an explicit class-agnostic NMS mode** (`edgefirst-decoder`). Multi-label decode used to switch any enabled NMS to class-aware. It now runs the decoder's resolved mode over the multi-label candidates, as Ultralytics `non_max_suppression(multi_label=True, agnostic=True)` does: `with_nms(Some(Nms::ClassAgnostic))`, `nms=Nms.ClassAgnostic`, `ef_decoder_params_set_nms(p, 3)` or a config's `"nms": "class_agnostic"` now suppresses across the classes of one anchor. With no mode set, NMS resolves to class-aware and multi-label keeps every class, as before.
- **Breaking Rust API changes** (`edgefirst-decoder`): `SchemaV2` and `ConfigOutputs` gain a public `nms_multi_label` field and are now `#[non_exhaustive]`, so code outside the crate can no longer build them with struct literals (even with `..Default::default()`): start from `SchemaV2::new()` / `ConfigOutputs::new(outputs)` / `Default::default()` or a parser, then assign the public fields. Later optional fields (such as a `tiling` section) will then not be breaking; `NmsMode::from_v1` returns `Option<NmsMode>` (`None` for `Nms::Auto`); `Nms::default()` is `ClassAware`; `Decoder::pre_nms_top_k` is now `Option<usize>`: `None` (the default) is resolved per decode by the new `Decoder::pre_nms_top_k_for(multi_label)` (30 000 for a multi-label decode, 300 for argmax, including tracking), and `Some(n)` is an explicit cap every decode uses as given (`Some(0)` unbounded), so code that read or assigned a `usize` must read `pre_nms_top_k_for(decoder.multi_label())` or assign `Some(n)`. `Nms::Auto` must be resolved by `DecoderBuilder::build`: assigning `Some(Nms::Auto)` to the public `Decoder::nms` field directly now trips a `debug_assert!` at decode in debug builds (release builds treat it as class-aware).
- `TensorTrait::capacity_bytes` and `TensorTrait::set_logical_shape` no longer have default bodies; every implementor provides them.
- `edgefirst_tensor::protocol::c_byte_strides` is public: the one stride convention shared by the descriptor, the blob and the C API.
- **`scripts/on-target-test.sh` deploys one bundle and runs it on the board.** Its options and summary are unchanged; the summary now also gives each host's passed, failed and ignored test totals. It arms `HAL_TEST_REQUIRE_DMA` when the board's DMA heap allocates, as the CI board lane does, so a heap that should work and does not fails instead of skipping. `REQUIRE_GPU=1` fails a host with no render node (`NO-GPU`) instead of letting every GPU test skip. A host without `rsync` gets the bundle by tar over ssh instead of failing to sync.
- **CI on-target lane runs on four boards**: `imx8mp-evk` (Vivante), `imx95-evk` (Mali), `rpi5` (V3D) and `orin-nano` (Tegra). It replaces the retired `nxp-imx8mp-latest` label, which no runner answers any more. The board archive is linked against glibc 2.35 so it loads on Ubuntu 22.04 (JetPack 6). Board jobs now fail when a board with a render node cannot bring up GL (`HAL_TEST_REQUIRE_GL`), as `scripts/on-target-test.sh` already did. Tests that need a zero-copy buffer treat its absence as a failure only where one must exist: under `HAL_TEST_REQUIRE_DMA`, or under `HAL_TEST_REQUIRE_GL` on a Linux host with a DMA heap. The Jetson has no heap, so they skip there.
- **`make verify-version` runs the check `release.yml` and `publish.yml` gate on** (`.github/scripts/verify_version.py`) instead of a separate, weaker shell check. The script now also checks the standalone C API crates' version requirements on the internal crates they build from, and the internal crate versions in their own `Cargo.lock`. A 0.x requirement matches only its own minor series, so a `"0.32.0"` requirement left behind by a 0.33.0 bump makes the crate unresolvable, and nothing flagged it.
- **Dependencies updated.** `opencv` moves from 0.99 to 0.101 (the optional `opencv` feature, used only by the `opencv_benchmark` comparison benchmark). Every lockfile, including the standalone C API crates', takes the latest semver-compatible releases.

### Removed

- `benchmark.yml`. It ran four benchmarks on the i.MX 8M Plus only and scraped their text output; `hardware-bench.yml` replaces it.

## [0.32.1] - 2026-09-18

A CI/CD-only release. No library, binding or C API change: every entry below is about how hal is built and published, and this release exists to exercise that chain end to end for the first time.

### Changed

- The release is now three workflows with one action each, and **a tag deploys without building**. `release.yml` triggers on a push to `release/X.Y.Z` and builds every wheel, C-API archive and the SBOM; `tag-release.yml` creates the annotated `vX.Y.Z` tag on merge, and refuses to create one unless that build is green for the commit being merged; a new `publish.yml` triggers on the tag, resolves the run that built the artifacts, verifies its tree matches the tag's, and publishes to PyPI, crates.io and GitHub Releases without compiling anything.

  `release.yml` previously built and published on the tag and had no `pull_request` trigger, so its build ran at the one point in the process nothing could test it. Five of the nine release tags to date failed, and every one of those was a build failure at deploy time rather than a publishing failure: v0.32.0 failed three times in a row on a runner image without `git-lfs`, then the same image without a C compiler, then a `rust-toolchain.toml` component conflict, and `Build wheels (aarch64-linux)` had already failed the same way in v0.29.1 and v0.29.2. Each retry required deleting and re-pushing a tag the release ruleset exists to make immutable. Those failures now appear on the release PR.

  Artifacts are bound to the tag by **tree SHA rather than commit SHA**, since a squash merge changes the commit and not the tree, and are held for 30 days because the release-PR-to-tag gap is human-paced. A missing, expired or mismatched artifact fails the publish; there is no fallback to a build.

- Build provenance is attested where the artifacts are built rather than where they are uploaded. Attesting a downloaded file describes the download; attesting it at build time describes the build that produced what consumers receive.

- `cargo publish` remains on the tag path and is the single exception to "the tag builds nothing", because it has no pre-built input. `--no-verify` keeps the verification compile off that path, and the release branch has already packaged the same tree.

- Quick lints the aarch64 target again. `skip-cross-clippy` was switched on because the shared per-target pass took a fixed argument list and hal's six PyO3 crates cannot cross-compile without an interpreter for the target — so the escape hatch cost hal aarch64 clippy coverage entirely, on a repository whose products are aarch64. The pass now takes the same exclusions the host pass uses, and runs check-only without the `opencv` feature, since opencv-sys probes for a target-native OpenCV that is not installed.

- Quick also runs `actionlint` and the organisation's SHA-pin policy over `.github/`, which arrives with the shared workflows rather than being configured here. The 21 findings it reported are fixed rather than suppressed: unquoted `$GITHUB_STEP_SUMMARY` / `$GITHUB_ENV` / `$GITHUB_OUTPUT` redirects, `export X=$(...)` masking the command's exit status, `for x in $(find ...)` splitting on whitespace in a path, and `sha256sum *` reading a leading-dash filename as an option. The maturin argument lists became arrays, so the expansion is quoted and the `--sdist` filtering is an explicit comparison rather than a substring removal, and the matrix value reaches the script through `env` rather than being interpolated into it. `read -ra` still splits on whitespace without interpreting quotes, which is what the unquoted expansion did too — every value in that matrix is a bare flag, and the step records what to do if one ever is not. One `xargs -0 sh -c '...'` keeps its single quotes with a scoped `shellcheck disable` and the reason, because `$1` there belongs to the inner shell.

- `release.yml` keeps the packaged `.crate` files as artifacts. `publish.yml` runs `cargo publish --no-verify`, and skipping the verification compile on the tag path is only defensible because packaging was exercised on a branch a human reviewed — these are the record of exactly what that packaging produced. `cargo publish` packages from source and cannot consume them, so they are provenance rather than an input.

- The wheel build uses the shared `maturin-build` action for installing maturin, running the builds and checking each wheel's version, instead of hal's own copy of each. The matrix, the ANGLE fetch, the `lld` install, the per-package staging and the two post-build assertions stay here, because they are hal's: an action composes into the job hal already has, where a reusable workflow would have needed a hook for each of them. `--sdist` moved from the lane arguments to `tracker`'s entry in the build list, which is where it belongs — it is per package *and* per lane, and expressing only half of that in the lane arguments is what made the old loop strip it by substring.

  Provenance is still generated by hal rather than by the action (`attest: false`), because the action attests as soon as it has built and these wheels are not shippable until the layout and Mach-O checks have passed. Provenance for a wheel an assertion is about to reject is provenance for something nobody can install.

  maturin is no longer named per lane. The action derives it from the runner OS, which is what it is a property of — `maturin[patchelf,zig]` on the two Linux lanes and plain `maturin` on macOS and Windows, exactly what the matrix used to spell out.

- **Release notes were never extracted.** The awk range `/## \[VERSION\]/,/^## \[/` ends on the first line matching its second pattern — and the heading it starts on matches that too, so the range was always a single record, which the body then skipped with `next`. Every release since that step was written shipped empty notes: **v0.32.0's GitHub Release body is zero characters.** The `|| echo "Release $VERSION"` fallback never fired, because awk exits 0 when it prints nothing. Replaced with `.github/scripts/extract_release_notes.py`, which requires a complete version token — a prefix match would take the `## [1.2.30]` section for release 1.2.3 — and exits non-zero when the section is absent, so the failure is loud rather than an empty release body.

  Found by the `publish.yml` rehearsal on this release branch, before any tag existed. It is the first defect the rehearsal has caught, and it had been shipping unnoticed for at least one release.

### Operational

- **PyPI and crates.io Trusted Publishers must be re-pointed from `release.yml` to `publish.yml` before the next tag.** Both match a publisher on the workflow filename, so all five PyPI distributions and all ten crates will fail to upload until their publisher configuration names the new file. A `publish.yml` rehearsal does not catch this, because a rehearsal skips the upload.

## [0.32.0] - 2026-09-17

### Security

- Updated Cargo dependencies, which clears [RUSTSEC-2026-0204](https://rustsec.org/advisories/RUSTSEC-2026-0204) — an invalid pointer dereference in `crossbeam-epoch`'s `fmt::Pointer` implementation for `Atomic` and `Shared`. The crate reaches this tree transitively through `crossbeam-deque`; the advisory is cleared by `crossbeam-epoch` 0.9.21.


### Added

- **CoreML as a recognized model container for schema inference.** `infer_ultralytics_schema` now accepts a CoreML (`.mlpackage` / `.mlmodelc`) no-NMS export and resolves its box coordinates as pixel-space, matching ONNX — established by source-tracing the Ultralytics CoreML exporter and confirmed by the same runtime magnitude measurement that pinned ONNX and TFLite. A `nms=True` CoreML export produces Apple's own NMS-pipeline artifact instead, which is refused rather than resolved. Available from Rust (`ModelSource::CoreMl`), Python (`source="coreml"`), and C (`ef_infer_signals_new(3)`).
- `rust-toolchain.toml` pins the toolchain to 1.94.0 with `rustfmt` and `clippy`, so a checkout builds and lints against the same compiler CI uses without anyone selecting one.
- `make notice` regenerates NOTICE. `make sbom` validates it rather than regenerating it.

### Changed

- CI builds and tests only on the stable toolchain pinned in `rust-toolchain.toml`. The coverage lane was the last place Rust nightly was used; it now measures the same configuration that ships. The `#[cfg(nightly)]` native-f16 path in the Python bindings still exists and can be built locally, but CI makes no guarantee about it — `build_info()` reports which implementation is compiled in.

- The `profiling` profile carries line tables instead of full debug info (`debug = "line-tables-only"`). Profiles and stack traces still resolve to file and line; binaries are substantially smaller.
- `make sbom` writes to `sbom/` and enforces the same license policy as CI, fetched from EdgeFirstAI/.github. hal's own copy had drifted, so the two could reach different verdicts on the same dependency tree.
- Pull requests run a quick lint, format and unit-test pass by default. Add the `ci:full` label for the full platform matrix, or `ci:hardware` for the on-target board run. See CONTRIBUTING.md.
- `make format` and `make lint` run ruff over `crates/python-common` too, matching `ci.yml`'s `ruff-paths` exactly. ruff lints Python blocks inside Markdown, and that crate's three `.md` files were the gap — a bad snippet there passed locally and failed the Quick tier.
- The Makefile runs this repo's helper scripts through a probed `$(PYTHON)` rather than a hard-coded `python3`. Git Bash on a Windows dev box often has only `python`, and `python3` there may be the Microsoft Store stub, which exits 49 with "Python was not found" instead of failing to resolve — so the probe runs each candidate rather than trusting `command -v`, the same rule `scripts/package-capi.sh` already applied. This reaches `make wheel`, `make sbom` and `make package`, which previously created their artifacts and then failed on the check that follows.
- `[tool.ruff] required-version` sets a `>=0.16.7` floor. ruff 0.15.8 reports five `F403`s on the `edgefirst.*` star re-exports that 0.16.7 does not, so a stale local ruff failed a gate `main` passes; the floor names the version mismatch instead of the symptom. CI pins the same version through the shared workflow's `ruff-version` input, so `uvx` no longer resolves whatever the runner's uv cache happens to hold.

### Fixed

- **A board run that executed no tests is reported as `NO-TESTS` with a non-zero exit, not `PASS`.** `FILTER` is handed to each test binary as a test-*name* filter, so a filter matching the source file rather than the test function inside it leaves every binary printing "running 0 tests" and exiting zero, which counted as a pass. The skip check beside it cannot catch that: it greps each log for `SKIPPED`, and a binary that ran nothing has nothing to skip. A binary running no test now reports it, and a host where every binary ran nothing fails, naming the filter that matched nothing.

- **NOTICE names every third-party project requiring attribution, up from 234 of 246.** Eight were absent because NOTICE predated the dependency bumps introducing them. `libloading` (ISC) and `zlib-rs` (Zlib) were dropped by an attribution set covering only Apache-2.0, the BSD family and MIT. `dma-heap` was dropped because it sets `license-file` rather than `license`, so CycloneDX emits `{"name": "Unknown", "text": ...}` for it while the extractor read only `license.id` and SPDX expressions. The extractor now reads `license.name` when it is a recognised identifier and otherwise identifies the licence from its embedded text; a licence it cannot place is attributed as `Unclassified` rather than discarded. A free-form name such as `MIT License` no longer counts as identification, which would skip the text that can place it.

- **`make sbom` resolves the same dependency graph everywhere.** The shared policy script merges every `*.cdx.json` under the tree, and those are gitignored build residue, so a working tree carrying scans from an earlier graph produced a different answer than a fresh checkout — 360 components against 237, including versions no lockfile pins. Scans are now written under a run-unique name and only those are merged. The sweep itself moved to the shared script (EdgeFirstAI/.github), which resolves a graph per shipped target and per workspace-excluded C-API manifest, so `make sbom`, the `NOTICE attribution` job and the SBOM attached to a release compute one graph from one implementation. The published release SBOM gains the `windows-*` crates and the five `-capi` leaves, which a host-only workspace scan cannot reach. Targets are enumerated rather than using cargo-cyclonedx's `all`, which disables platform filtering and pulls in `[target."cfg(...)"]` blocks for cfgs no build sets.

- **A component requiring attribution but missing from NOTICE fails `make sbom`, and a `NOTICE attribution` job runs the same check on every pull request touching code.** The gate asks `generate_notice.py --check` what the generator would write rather than reading the shared validator's warning, which covers every component regardless of licence while the generator omits those asking for no attribution — gating on the warning would fail on a component NOTICE is correct to omit, with no way to clear it. Matching on name and version also catches a dependency bump that left NOTICE naming the old one. The job sits on the Quick trigger rather than the Full tier, which runs only when the `ci:full` label is applied.

- **`make test-python` builds a wheel on macOS again (#199).** The target installs through `pip install crates/python-*/`, which drives maturin's PEP 517 backend — the one maturin call site in the repo that takes no CLI flags of its own, so it was also the only one whose wheel-repair step still ran. On macOS that step fails with `Cannot repair wheel, because required library @rpath/libedgefirst_tensor.0.dylib could not be located`. The library is not missing: `crates/python-tensor/build.rs` stages it into `python-source` and the extension carries `-rpath,@loader_path`, but maturin's repair resolves `@rpath/...` against link-time search paths only and cannot see what is about to be packaged, so it declares an already self-contained wheel unrepairable. The loop now passes `MATURIN_PEP517_ARGS="--auditwheel skip"`, matching `build-python`, `wheel` and release.yml's wheel job. Linux never hit it because maturin skips auditwheel entirely under the `--compatibility off` pip's invocation carries; the macOS dylib-repair path has no such opt-out. The install loop is now its own `make install-python` target, narrowable with `PYTHON_PACKAGES=tensor`, and hal-full.yml's macOS job runs it plus an import — so the source-directory install path is gated nightly for the first time. Python was already tested nightly (the Linux job runs the full suite, the macOS job the `-m gpu` subset), but both install from `maturin build` output; `pip install <dir>/` ran in no lane, which is why this survived.

- **Release builds no longer produce Mach-O images dyld refuses to load (#200).** `[profile.release] strip = true` makes rustc strip Apple binaries with its own in-process Mach-O writer rather than shelling out to Apple's `strip(1)`, and that writer places the string table immediately after the indirect symbol table with no padding. Indirect symbol entries are four bytes, so any binary whose `nindirectsyms` is odd gets a 4-byte-aligned `stroff`, and dyld on macOS 26+ rejects the image: `ImportError: dlopen(..._tensor.cpython-314-darwin.so, 0x0002): mis-aligned LINKEDIT string pool, fileOffset=0x0019070C`. The parity is a coin flip per binary, so this was latent across every release Mach-O the workspace produces, not a property of one crate — at 0.31.0 `_tensor` (435) and `_decoder` (493) were odd and unloadable while the other three extensions were even and fine by luck. `maturin build --release` is release.yml's wheel path, so it reached published macOS wheels. `.cargo/config.toml` now hands the strip back to Apple's linker on both macOS triples (`-C strip=none -C link-arg=-Wl,-x`), which pads correctly; `-x` is strictly less destructive than the `strip=symbols` the profile asked for, and costs ~6% of artifact size rather than the ~39% of dropping the strip altogether. The iOS triples carry the same two flags — same Mach-O, same rustc writer — measured at +7% on a real `aarch64-apple-ios` link (1.26 MB → 1.35 MB); this repo builds only rlibs for iOS today, so they are inert until something links, and `mobile-sdk` needs the same pair on its side. Android deliberately does not: it is ELF, which has no LINKEDIT segment and no string-pool alignment rule, and `-Wl,-x` means `--discard-all` to lld rather than what rustc's strip does — measured on a real `aarch64-linux-android` link, rustc's strip drops `.symtab` outright for 1.32 MB while the flags put every global symbol back for 3.30 MB, a 2.5× cost to fix a defect ELF cannot have. Debug backtraces are unaffected (function names and `file:line` both verified). `scripts/check_macho_alignment.py` is the regression gate — pure file parsing, so it is meaningful on any runner — wired into `make wheel`, `make package`, a new `make check-macho`, release.yml's wheel job, and `tests/packaging/test_macho_alignment.py`.

- **The GL float convert route now enters `image.convert.gl` and records `src_feed`/`dst_feed` (#185).** F16/F32 destinations returned before the convert span was opened, so `feed_float_src` recorded against a span that did not declare the fields and `tracing` dropped them. The span is entered on the float dispatch with the same field set as the u8 engine, and recording sites use that handle.

- **The Windows ANGLE D3D11 WARP GL test job is a required check (#186).** The step was `continue-on-error: true`, so a failed nextest run still showed a green PR check. Failures now fail the job. Coverage LCOV still uploads on failure.

- **Dynamic `TensorDyn` is a cache-only lens over `libedgefirst_tensor` (0.32.0 Stages C–E).** Multiplane is answered with `ef_tensor_is_multiplane` / `ef_tensor_chroma`; CUDA registration attaches through `ef_tensor_cuda_attach` (frozen `ef_client_state`, no new `repr(C)` struct and no `edgefirst_tensor_v3`). `from_raw` after `from_planes` or CUDA attach no longer drops that state. `ef_tensor_wrap_host` refusals set `errno` and `ef_tensor_last_error_class` like `wrap_pbo`. Capsule keepalive / `PboOpsVtable` layout is unchanged.

- **The nightly mutation-testing roll-up failed on its own report rather than on a result.** It listed survivors with `cat shards/mutants-shard-*/mutants.out/missed.txt | head -60` under `set -euo pipefail`: past sixty survivors `head` closes the pipe, `cat` takes `SIGPIPE`, `pipefail` propagates the non-zero status and `set -e` aborts the step — after the summary has already been written, so the run showed a red X beside a complete report. The two runs with fourteen survivors passed; the run with a hundred and sixty-eight failed. The roll-up now reads each shard's `outcomes.json` through `.github/scripts/mutants_summary.py` with no pipeline to truncate, and reports the night as a mermaid pie, a table saying what each outcome means, files ranked by survival rate, and every survivor grouped under its file and function with the diff no test noticed. The job fails when a mutant survives, which is what the lane is for, and no longer fails when nothing is wrong.

- **110 mutants that survived the decoder's suite are now caught: mutations the whole suite passed with.** The largest single group was `to_xyxy_float`, twenty of them. Both `XYXY` and `XYWH` overrode `ndarray_to_xyxy_float` with a hand-inlined copy of their own `to_xyxy_float` body, and that override is what the float postprocessors call, so the trait default was the only route to the slice method and nothing took it — the mutations survived in a conversion neither the tests nor production reached. The overrides are gone, so there is one implementation per type, the postprocessors reach it through the trait default, and it is tested directly. The class-aware and `_extra` NMS variants had `max_det` truncation tests but no suppression test, so a loop that stopped at the first survivor, suppressed across classes instead of within one, or marked a suppressed box with `1.0` instead of `-1.0` all went unnoticed. The score threshold is a floor and no test sat a score exactly on it. `Quantization::try_from` asserted only the error variant, which the catch-all arm produces too, so guard mutations that skipped the intended match arm still passed. `postprocess_modelpack_split_float` had no direct test at all. Of the fifty-eight still surviving, none is a test gap: thirty-three are in `#[cfg(target_arch = "aarch64")]` code an x86_64 build never compiles, and the rest are equivalent mutants — `identity()` against a `Default` that is the same value, `survivors += 1` guarded by a `.take(cap)` that makes the early break unobservable, capacity arithmetic that only sizes a `Vec`, and layout dispatch whose two paths agree by design.

- **Mutation testing never reached the decoder's NEON code, and reported it as untested rather than unreached.** cargo-mutants mutates source, not the compiled crate, so it happily mutated `arg_max_i8`, `fast_arg_max`'s dispatch, the column-max kernels and all of `per_scale/kernels` on an x86_64 runner that never builds them; thirty-three mutants came back surviving when no test that ran there could have caught them. Every shard now runs on `ubuntu-24.04-arm` as well, and the roll-up merges the sweeps: a mutant is caught when any architecture's tests caught it and survives only when every architecture that tested it let it through, so neither lane reports the other's `#[cfg]`-gated code as a test gap. Survivors carry the architectures that ran them.

- **A GL conversion could hang the calling pipeline outright, roughly one run
  in five on desktop NVIDIA.** Whenever a convert's *source* tensor was
  PBO-backed, the GL worker mapped it mid-convert (`handle_image_convert` ->
  `draw_src_texture` -> `map_read` -> `PboHandle::acquire_map` ->
  `GlPboOps::map_buffer`), and that map was posted to the worker's own message
  channel — the queue that same thread is the only consumer of. With the
  channel's capacity of one already taken, the worker blocked sending to
  itself and never returned; every other caller then piled up behind it and
  the whole pipeline stopped, with no timeout anywhere to break it. The
  process stayed alive and idle, which made it look like a lost reply rather
  than a deadlock. A PBO map issued from the worker thread that owns the
  context is now performed inline — the context is already current there — so
  it no longer round-trips through the channel. Each processor carries an id
  so a worker only ever services its own context inline, and the mapped-buffer
  set moved to that thread's state so the inline and message paths cannot
  double-map a buffer. The inline path keeps the channel path's failure
  contract: a GL panic still rolls back the buffer's map reservation and
  poisons the context, and is not allowed to unwind into
  `PboHandle::acquire_map`, which would strand that handle mid-map and park
  every later map on it forever. Measured on an RTX-class desktop: 2 hangs in
  10 runs before, 0 in 30 after. Targets reaching the GPU through DMA-BUF
  zero-copy or CPU staging — the embedded boards — were never affected, since their convert
  sources are not PBO-backed.

- **A convert whose PBO source came from a different `ImageProcessor` could
  hang on drivers that serialize GL per message** — Vivante/galcore, ANGLE on
  Windows, virtualized GPUs, and anything run under
  `EDGEFIRST_GL_SERIALIZE=full`. The converting worker holds a process-wide
  lock for the whole message and sent the map to the worker owning the buffer;
  that worker needs the same lock to answer, so neither side moved. The
  cross-context case is now refused with an error naming the owning processor
  rather than hanging. Platforms on the `LifecycleOnly` policy hold no such
  lock and still service these maps through the channel unchanged. This
  predates the fix above and was found while reviewing it.

## [0.31.0] - 2026-09-08

### Fixed

- **Masks rendered by the non-default two-pass int8 proto mode varied from run
  to run (#184).** `draw_proto_masks` enables blending to composite its mask
  quads over the destination, and `Int8InterpolationMode::TwoPass` ran its
  dequantization pass with that blending still switched on. That pass is not a
  composite: it packs four dequantized protos into one RGBA16F texel, so its
  alpha channel carries a proto as data rather than coverage. Blended, three
  protos of every group of four came out scaled by the fourth, and the fourth
  was never written at all — so those protos, and every mask sampling them,
  read whatever the texture allocation happened to contain. That is why the
  same binary scored 0.74 to 0.75 against the bilinear mode when the test ran
  alone and passed inside the full suite: the recycled memory differed, and a
  pass was luck. Blending is now disabled for the dequantization pass and
  restored for the pass that does composite. Measured against the bilinear
  mode after the fix, bit-identical across three isolated runs on each board:
  0.9957 on i.MX 8M Plus (Vivante GC7000UL), 0.9982 on i.MX 95 (Mali G310) and
  0.9962 on Raspberry Pi 5 (V3D 7.1). The default interpolation mode was never
  affected, and neither was any float proto path.

  The proto mask draw now also leaves blending disabled when it returns, as
  the decoded mask draw already did, so the overlay's blend function no longer
  applies to the next operation on the same processor.

- **A `view()` destination on the GPU's mapped-texture readback got the wrong
  pixels and wrote over its parent (#177).** The mapped-texture lowering
  renders into an offscreen texture that *is* the tile, at origin (0, 0), and
  places the tile afterwards by reading back through the view's `map()` at the
  parent's pitch. It nevertheless inherited the band `glScissor` that places a
  tile inside a shared zero-copy parent import, which clipped away the tile's
  own left and top edges — those pixels kept whatever the previous frame had
  left in the reused texture. The readback then wrote outside the view as well:
  `glReadPixels` packs its rows tight, so the read filled the head of the
  view's window and the rows were re-spaced to the parent's pitch afterwards,
  leaving the read's own tail in the gaps between them, which for a view are
  the parent's columns to the right of the tile. Measured on i.MX 8M Plus with
  a 320x240 view of a 512x320 parent: 4416 wrong tile pixels at view origin
  (8, 8), 23552 at (64, 32), and 28800 parent pixels overwritten per convert at
  every origin including (0, 0).

  The band now reaches the renderer only where the render target really is the
  shared parent import, and the readback places each row at the pitch and
  writes nothing between them — through `GL_PACK_ROW_LENGTH` where the pitch is
  a whole number of pixels (what the PBO readback has always done) and
  otherwise by reading the frame tight into the existing scratch buffer. Both
  defects are ordinary software errors, not driver behaviour: the issue's
  Vivante attribution was an artefact of how it was found, since the commit
  that exposed the path routed only Vivante down it, so Mali and V3D were green
  for want of ever entering it.

- **A zero-copy destination the driver refuses now falls back instead of
  failing the convert (#175).** A failed *source* import has always lowered to
  the upload path; a failed *destination* import was propagated as the
  convert's error, which is why the driver that refuses one had to be predicted
  by name. `bind_dst` now lowers to the mapped-texture readback when the
  zero-copy setup fails — the import, the attach, or the framebuffer binding —
  and the packed-RGB plan asks for its destination import before pass 1 renders
  so a refusal re-plans rather than throwing pass 1 away. The lowering the
  engine decided is what `bind_dst` binds, rather than being re-derived from
  the placement rule, so a re-plan is honoured instead of silently
  contradicted. The decline is warned once per buffer and counted in
  `ConvertStats::dst_import_fallbacks`, the destination-side twin of
  `zero_copy_declines`, and recorded as `dst_feed` on the `image.convert.gl`
  span.

  The Vivante predicate is gone with it: `eglCreateImage` returning
  `EGL_BAD_ACCESS` for a destination at an offset that is not 64-byte aligned
  is now simply the fallback's trigger, so a future driver quirk of the same
  kind needs no new trait. What stays is `dst_import_places`, which asks
  whether an import would *succeed but place the destination wrongly* (ANGLE
  binds a whole buffer from its origin) — a wrong placement produces no error
  to fall back from. The Mali source-offset rule stays for the same reason: it
  predicts a driver that samples zeros silently. Float destinations still
  decline to the CPU converter when their import is refused; there is no
  mapped-texture readback for a float DMA destination to lower to.

  **A refused destination import is retried on every convert.** Nothing
  remembers the refusal, so an unaligned destination on i.MX 8M Plus pays one
  failed `eglCreateImage` per frame rather than skipping the attempt the way
  the removed predicate did. Measured on that board — 1280x720 RGBA into a
  320x240 tile at an unaligned offset in a 640x480 parent, 200 frames after
  warmup — the retry costs about 28 us on a 3.29 ms convert, or 0.9%. What a
  refusal does cost is the copy it falls back to: 3.29 ms against 0.71 ms for
  the same convert into an aligned destination the driver imports. That is the
  price of a destination the GPU will not render into directly, not of the
  retry.

  A packed-RGB or planar `view()`/`batch()` destination is now refused before
  the lowering is chosen rather than after. Neither route can place one — the
  zero-copy band is a viewport in destination pixels the `W*3/4` packed
  surface does not have, and the readback writes `dst_w`-wide rows — and
  keying the refusal on the lowering left it reading a decision a refused
  import can still change underneath it.

- **Bright highlights rendered as black on Cortex-A53 CPU conversion.** Any
  NV12/NV16/NV24 → RGB(A) convert on a core without the ARMv8.1 `rdm` feature
  — Cortex-A53/A35-class, which includes the i.MX8MP — takes the `yuv` crate's
  `Fast` kernel, and that kernel accumulates each channel in a non-saturating
  signed 16-bit lane. Super-white luma (above the limited-range white point
  235) combined with strong chroma pushes the accumulator past `i16::MAX`; it
  wraps negative and the final saturating narrow emits 0, so the brightest
  pixel in a frame comes out black instead of clipping to white. Decoded video
  reaches that range routinely — a specular highlight is enough.

  `cpu/convert.rs` now caps luma at the white point before the fast kernel, on
  that path only. The plane is scanned with a vectorized chunked max-reduction
  and copied only when the frame really carries super-white luma, so an
  in-range frame keeps byte-identical output and pays 8% (6.06 → 6.56
  ns/pixel, 1920×1080 NV12 → RGBA on an i.MX8MP); a frame that would otherwise
  be wrong pays 26%. Clipping super-white is an approximation bounded at ~23
  levels, against the 255 the unguarded kernel got wrong, and 235 is
  limited-range white so a conforming frame never reaches it. The exact
  alternative, running the accurate kernel on these cores, costs ~2× on every
  frame. Full range and the accurate kernel are untouched — neither can
  overflow.

  Exposed by the G2D odd-dimension tests (`d01_nv12_odd_w_g2d_vs_cpu`,
  `d03_nv12_odd_both_g2d_vs_cpu`), which had never run in CI and failed at
  `max_diff=255` on the imx8mp lane's first execution in four months. The
  divergence was the CPU *reference*, not G2D: G2D was correct throughout, and
  the residual against a correct reference is 23–24 across widths 63–81, well
  inside the tests' existing bound. Upstream `yuv` 0.8.17 does not fix the
  kernel.

- **BREAKING (Python interop): the tensor capsule now carries quantization,
  and is renamed `edgefirst_tensor_v2`.** An int8 `ProtoData` produced by
  `edgefirst.decoder` could not be used by `edgefirst.image` at all:
  `materialize_masks` refused it with `I8 mask_coefficients require
  quantization metadata`, and `draw_proto_masks` and the fused
  `Decoder.draw_onto` failed identically. The `_v1` payload carried only a
  `TensorDesc`, which has no quantization field, so `import_tensor_capsule`'s
  `TensorDyn::import_descriptor` rebuilt the prototype tensors without the
  scales the int8 fast path reads off them. Every NPU segmentation model is
  quantized, so this was segmentation-from-Python entirely, not an edge case.

  `TensorCapsulePayload` gains a `#[repr(C)] QuantDesc` — length, channel
  axis, and pointers to the scale/zero-point arrays, borrowed from an
  `Arc<Quantization>` the payload owns, since per-channel quantization is
  variable-length and cannot be inlined. The consumer copies the values out
  during import. Per INTEROP.md's Versioning rule a payload layout change
  takes the capsule name with it, so `edgefirst_tensor_v1` becomes
  `edgefirst_tensor_v2`: a 0.30.0 producer meeting a `_v2` consumer is
  rejected at the name check, before any byte of the mismatched payload is
  read, rather than misread.

  Quantization deliberately does **not** go into `TensorDesc`. That
  descriptor is also the C ABI's, and the modular C libraries pass real
  `ef_tensor` handles into one shared `libedgefirst_tensor.so` — nothing
  there rebuilds a tensor from a descriptor, so nothing there loses the
  metadata. `ABI_VERSION` and the C headers are unchanged.

- **`interop::reconstruct` dropped quantization on the same-module path
  too.** `TensorArg::NativeRef` and `ProtoDataArg::into_raw_access`
  reconstruct an independent `TensorDyn` from a descriptor — deliberately, so
  a GIL-released region never aliases a live `PyTensor` — which lost the
  same metadata even when producer and consumer were one package. It now
  clones the quantization straight off the source tensor; no wire format is
  involved on that path.

- **A DMA-backed `Tensor.view()` converted the wrong pixels.** The same root
  cause, found while fixing the above, with a worse symptom: silently wrong
  data instead of a refusal. `TensorDesc` has no field for the plane offset,
  so a tensor rebuilt from a descriptor came back addressing the *parent*
  buffer's origin rather than the sub-region `view()` asked for.
  `ImageProcessor.convert(t.view(region), dst)` returned the top-left tile
  of the parent image, with no error. DMA-BUF is the preferred backing on
  Linux, so this hit the embedded targets by default; `MEM`/`SHM` views were
  unaffected, because a host import rebuilds from the producer's pinned
  pointer, which already addresses the view.

  `TensorCapsulePayload` gains a `plane_offset`, and `interop::reconstruct`
  clones it across for the same-module path, which had the identical bug.
  It is applied only to a handle-based import, which re-derives its base
  from the whole parent buffer; applying it to a `HOST` import would advance
  past the sub-region a second time. Both directions are covered by
  `test_view_converts_its_own_sub_region_not_the_parents_origin`.

  **Fixed on Linux DMA-BUF, on IOSurface (macOS/iOS) and on D3D11
  (Windows).** `Tensor::set_plane_offset` now syncs the storage-internal
  offset for `Mem`, Linux `Dma`, Apple `Dma` and Windows `Dma`, so a
  reconstructed IOSurface or D3D11 view addresses its own sub-region rather
  than the parent buffer's origin. `MEM`/`SHM` were never affected (they take
  the pinned-pointer path), Android fails the import outright rather than
  reconstructing, and a PBO image's `view()` comes back as host memory so it
  never reaches the PBO arm. See `interop::apply_plane_offset`'s doc comment
  for the per-backing accounting.

  The IOSurface half was easy to miss because `IoSurfaceTensor::view` always
  set its own `view_offset` correctly — a *freshly created* view was right on
  every platform, and only restoring an offset onto a tensor rebuilt from a
  `TensorDesc` was broken. `TensorStorage::Dma` compounds that: it is a
  cfg-multiplexed *name* rather than one type, so the `cfg(target_os =
  "linux")` arm did not fail to compile elsewhere, it silently became a
  fall-through.

  The fix is a set/clear pair, not a single arm: `set_format` drops the
  offset when the format changes, through the same Linux-gated match, so
  making only the setter take effect would have left `plane_offset()`
  reporting `None` while `map()` still started at the old offset — trading a
  lost window for a stale one. (`reshape`'s clear site needed nothing:
  `IoSurfaceTensor::reshape` zeroes its own `view_offset`.) Three regression
  tests in `edgefirst-tensor` pin it —
  `set_plane_offset_moves_the_iosurface_map_window` for the restore,
  `nested_iosurface_subviews_do_not_compound_their_plane_offset` for the
  double-apply the restore risks, and
  `set_format_clears_the_iosurface_map_window` for the clear — all on the
  macOS CI lane, which runs the Rust suite the Python interop tests cannot
  reach there.

  Two more IOSurface gaps surfaced in review of that fix and are closed
  here. `restore_imported_row_stride` was `HOST | DMABUF` only, so a real
  capsule import of an IOSurface view kept the window's tight row over a
  pitched surface; the merged test had hidden it by restoring the stride
  by hand. An IOSurface's `bytesPerRow` is a property of the shared
  surface — unlike a D3D11 staging pitch, which stays excluded — so the
  producer's stride is now restored, bounded by the surface's capacity.
  And ANGLE over IOSurface binds plane 0 from the surface origin with no
  offset attribute, exactly as ANGLE over D3D11 does, so a *fresh* source
  `view()` was sampled from the parent's origin on the zero-copy path; the
  Apple leaf now shares Windows' `refuse_offset_source` and uploads such a
  source through `map()`. The convert test allocates a real image surface
  (its Apple source had been a one-row byte-bag ANGLE could not bind, so it
  never reached the zero-copy import) and reconstructs through
  `import_descriptor` on both platforms. The convert engine now asks
  `dst_import_places` for two more destination imports: the packed-RGB
  two-pass plan lowers one it cannot place to the mapped-texture path, whose
  readback writes through `map()` at the offset, the same as `bind_dst`; the
  float zero-copy path has no such texture to lower to, so it declines
  outright and `ImageProcessor`'s CPU fallback handles it instead, pinned on
  macOS by `reconstructed_planar_dst.rs`. The packed-RGB path has no
  platform pin: no ANGLE leaf can allocate a zero-copy RGB destination to
  test it against (IOSurface falls back to a byte-bag ANGLE cannot bind;
  D3D11 has no 24-bit format), and Linux places the offset itself, so it is
  verified by reasoning and by the Linux suite staying unchanged. And the NV
  R8 upload no longer adds the plane offset on top of `map()`, which already
  starts at the offset on every backing, pinned by
  `offset_nv_source_upload.rs`.

  The D3D11 half had a different shape, and needed three parts. A view's
  descriptor was not reconstructed at the wrong origin, it was *refused*: the
  `D3D11_TEXTURE` import checks the descriptor's shape against the texture's
  own geometry, and a window is neither of the two spellings it accepted. The
  import now takes a packed window as a third spelling, opens the whole
  texture and narrows it to the window, with `Tensor::set_logical_shape`
  keeping the texture's pitch as the row stride while it does.

  That adoption is not D3D11-specific: `set_logical_shape` now keeps the
  backing's own pitch for every backing that reports one — IOSurface and
  Android `AHardwareBuffer` as well — matching what `configure_image`
  already did, and reachable through `ef_tensor_set_logical_shape`. Same
  rule, one place.

  The storage arms then follow the IOSurface pair — plus one at
  `reshape`'s clear site, because `D3d11TextureTensor::reshape` does not
  zero its own offset — and the pins refuse an offset past the backing
  rather than trusting a descriptor's value. Last, and the part no
  `map()` test could see: the ANGLE D3D11 import binds the whole texture
  from its origin and cannot express an offset, so the GL engine sampled
  every offset *source* from the texture's top-left — a *fresh* `view()`
  converted the parent's origin on Windows, not only a reconstructed one.
  The engine's ANGLE leaves (D3D11 and IOSurface) refuse to attach a
  source carrying a plane offset and the engine uploads it through
  `map()`, which honours the offset. A *destination* rebuilt from a
  descriptor has the same problem from the other side: it carries the
  offset but not the `view_origin` a `view()` would have given it, so the
  engine has no viewport to place it by and the render would land at the
  texture's origin. The engine now asks the platform whether a zero-copy
  destination import can place the tensor (`GlPlatform::dst_import_places`),
  and lowers one it cannot to the mapped texture path, whose readback writes
  through `map()` at the offset. A single-row window keeps `view()`'s tight
  row stride when a descriptor narrows it (`Tensor::set_logical_shape`), so
  it maps in the texture's last row, and the offset is applied as the
  producer measured it: the consumer opens the same texture on the same
  adapter, so its staging pitch is the same, and the descriptor's stride is
  not a pitch to translate it by. Pinned by eight `d3d11` tests in
  `crates/tensor/tests/d3d11_tensor.rs` and the Windows arm of
  `crates/image/tests/reconstructed_view_convert.rs`, on the Windows CI
  lanes.
- **Mali sampled zeros from a source view at an unaligned DMA-BUF offset.**
  On i.MX 95 the EGL DMA-BUF import silently returns zeros when
  `EGL_DMA_BUF_PLANE0_OFFSET_EXT` is not 64-byte aligned — a 16×16 source
  `view()` at (8, 8) of a 256-byte-pitched RGBA image converted to black
  while (0, 8) and (16, 0) were fine, and V3D handled every origin. The GL
  engine now recognises Mali from `GL_RENDERER` and declines a *source*
  import at such an offset, uploading the window through `map()` instead;
  destinations are unaffected (a view imports its parent at offset 0).
  Pinned by `offset_source_view_alignment.rs` on imx95, imx8mp and rpi5.
  Those views are zero-copy again as of #170: the import starts at the
  64-byte-aligned base below the offset, widened by the remainder in pixels,
  and the engine folds that shift into the sampling rectangle. (#165, #170)
- **A refused zero-copy NV source ended on the CPU.** When the R8 import of
  an NV12/16/24 source was declined — the ANGLE leaves' offset refusal, or
  the Mali rule above — the engine fell to `draw_src_texture`, which has no
  NV arm, so the convert left the GPU entirely. Both NV import-failure arms
  now upload the combined plane through the same R8 shader. On i.MX 8M Plus
  this is what a single-plane NV12 source at an unaligned plane offset now
  takes: Vivante's `Auto` policy sends it to the external sampler, whose EGL
  refuses the offset, and the convert stays on the GPU through the R8 shader
  on an upload instead of dropping to the CPU. Vivante also refuses a
  *destination* import at an unaligned offset outright, with
  `EGL(BadAccess)`, which used to fail the convert; the engine now lowers
  such a destination to the mapped-texture path, whose readback writes
  through `map()` at the offset. (#166)
- **A test asserted padding no readback promises.**
  `gl_padded_pbo_dst_rows_land_at_the_declared_stride` required the bytes
  between pitched rows to stay untouched; Vivante writes them while packing
  rows at `GL_PACK_ROW_LENGTH`, and the read-tight-and-spread route always
  left leftovers there. The test now asserts the pixel bytes of every row at
  the declared pitch, which is the contract. CI's imx8mp lane never ran that
  binary, which is why the desk found it first. (#167)

- **CUDA tests passed without running.** `cuda.rs`'s runtime probe listed
  `libcudart.so.12` and `.so.11.0` only, and current NVIDIA pip toolkits ship
  `libcudart.so.13` with no unversioned symlink — so `is_cuda_available()`
  returned false and all six CUDA tests reported `SKIP: no libcudart`
  followed by `ok` on any CUDA 13 host. The soname is now probed, and
  `HAL_TEST_REQUIRE_CUDA=1` (set by `make test-cuda` whenever it located a
  runtime) makes such a skip a failure rather than a silent pass.

- **A `view()` of a PBO-backed image read as all zeros, from every Python
  package.** On a machine with OpenGL but no working zero-copy DMA-BUF
  import -- an NVIDIA desktop, where the EGL import fails with GL `0x502`
  -- `ImageProcessor.create_image` returns a PBO, and
  `ImageProcessor.convert(img.view(region), dst)` produced an empty
  destination with no error. Under the `dynamic` backend (which all five
  wheels use) a PBO tensor was a full-sized *host placeholder* with the real
  GL buffer held in a Rust field beside it; `view()` went through the C ABI,
  which never saw that field, so the view was a window onto the placeholder.

  A PBO is now real storage inside `libedgefirst_tensor`. The GL buffer
  stays the client's -- the library never makes a GL call -- and what
  crosses is the callback channel: a new frozen `ef_client_state` (`ctx`,
  `retain`, `release`) plus the buffer's map/unmap functions, through the
  new `ef_tensor_wrap_pbo`. `ef_tensor_pbo_id`, `ef_tensor_pbo_is_mapped`
  and `ef_tensor_pbo_vtable` read back what a GL consumer needs. `retain`
  and `release` govern the *channel* only: the client's own destructor stays
  the sole caller of `glDeleteBuffers`, and a view now keeps the buffer
  alive after its parent tensor is gone. (#162)

- **`set_plane_offset` was a no-op on PBO and shared-memory storage.** The
  last reachable arms of the same issue class as the IOSurface and D3D11
  fixes above: a `PboTensor` carries a `view_offset` its own `map()` adds and
  its own `view()` sets, and a `ShmTensor` carries the same offset, but
  nothing wrote either back, so restoring an offset onto an already-built
  tensor left the map at the parent's origin. `set_format` gains the paired
  clear on both; `reshape` needs none for PBO, since `PboTensor::reshape`
  zeroes the offset itself. The three mutator matches are now exhaustive
  rather than ending in a catch-all, so a new backing has to state its
  behaviour instead of silently doing nothing. (#161)

- **`Tensor::from_pbo` allocated the PBO's whole byte count as host RAM.**
  66,355,200 bytes (~63.3 MiB) for a 4K RGBA16F surface, purely to own a
  handle with the right metadata for a buffer whose data already lives on
  the GPU. Gone with the placeholder; the test that measured it is inverted
  rather than deleted, so a reintroduction fails loudly.

- **A GL convert of a PBO view uploaded the parent's origin.** With a buffer
  bound to `GL_PIXEL_UNPACK_BUFFER`, `glTexImage2D`'s `pixels` argument is a
  byte offset into that buffer, and both the u8 and the float source paths
  passed `NULL`. Every view of one PBO therefore converted the same top-left
  tile, and a padded PBO sheared because `GL_UNPACK_ROW_LENGTH` was left at
  the tight row. Both paths now pass the view's byte offset and the
  effective row stride. Pre-existing on the `static` backend; the `dynamic`
  backend only reached it once the storage-kind demotion above stopped
  masking it.

- **A PBO view rebuilt from its capsule lost the parent's row pitch.**
  `restore_imported_row_stride` restored a producer's stride for the `HOST`,
  `DMABUF` and IOSurface kinds but excluded `PBO`, so a reconstructed view
  of a padded PBO read at the tight row and sheared. A PBO destination pre-
  seed had the matching gap on the readback pitch. Also pre-existing on the
  `static` backend.

- **A PBO sub-view now refuses `reshape` cleanly.** A reshape must fill the
  whole GL allocation, so a sub-view cannot honour one; it returns an error
  and leaves the map window intact rather than accepting the call and
  reading the wrong bytes.

- **The imx8mp hardware lane executed zero Rust tests, silently, since
  2026-05-14 (`a87ae59c`).** The artifact-restoring `chmod +x` named
  `hardware-test-binaries/`, a directory the artifact stopped shipping the
  day that commit switched to `hardware-test-binaries-stripped/`; the glob
  matched nothing, the error was swallowed by `2>/dev/null || true`, and
  every binary then failed the loop's `[[ -x ]]` guard in complete silence
  -- no `=== Running`, no `=== Skipping`, and the JUnit generator reported
  `tests="0"` with nothing downstream asserting a floor. Four months of a
  green-but-empty gate. Fixed by naming the directory the loop actually
  iterates, dropping the error suppression so a real mismatch fails loudly
  instead of vanishing, and adding a zero-tests guard plus a `--min-tests`
  floor on the generated JUnit XML (also applied to the aarch64 runner's
  identical step). The lane now also runs 15 integration binaries
  (`crates/image/tests/*.rs`'s GL binaries and `crates/tensor/tests/*.rs`'s
  DMA-BUF-touching ones) that previously fell into a CPU-only skip branch
  unconditionally, and every crate's `testdata/` (not just the repository
  root's) is shipped to the boards and to CI's own testdata artifact, so
  fixtures under a crate-local `testdata/` directory reach on-target runs
  the same way root-level fixtures already did. The JUnit generator now
  counts executed tests from libtest's own `test result:` summary lines
  rather than from a per-test regex that could not span a test's interleaved
  log output: on the lane's first real run that regex named 574 of the 778
  cases the summaries account for, so the floor moved with logging verbosity
  as much as with test count. Both the reported count and the floor are now
  the summary-line total (757 executed on that run), and the recovered cases
  appear in the XML.
- **A hardware-gated test that returned early after `eprintln!`-ing its
  skip reason reported bare `ok`, indistinguishable from having actually
  run.** libtest captures `println!`/`eprintln!` and replays it only for a
  *failing* test, so the reason was silently discarded on every passing
  skip -- both locally and on the boards. Every such site across
  `edgefirst-image`, `edgefirst-tensor`, `edgefirst-codec`, and
  `edgefirst-decoder` now writes `SKIPPED: <reason>` directly to stderr,
  bypassing libtest's capture hook, so `scripts/on-target-test.sh`'s
  per-board skip count (and a human reading captured CI logs) can actually
  see it.
- **Cross-building `edgefirst-tensor`'s `dynamic` backend test lane for a
  board needed a hand-rolled `RUSTFLAGS`.** `crates/tensor/build.rs`'s
  `dynamic-test-link` feature hardcoded a link-search path relative to this
  crate's own manifest directory, which is wrong for any cross (`--target`)
  build. It now honours `EDGEFIRST_TENSOR_LIB_DIR` when set and otherwise
  derives the search path from `OUT_DIR`, matching whatever `target/
  <profile>` or `target/<target-triple>/<profile>` layout the actual build
  used.
- **`test_merge_tiled_detections_releases_the_gil`'s 20% gap floor failed
  on a two-vCPU hosted CI runner** that measured a real, repeatable ~17-19%
  gap for a short CPU-bound op -- a headroom shortfall on that runner, not
  a regression (a GIL-holding mutation still measures a gap near 0% under
  the same harness). Lowered to 10%, which still discriminates a genuine
  hold from a genuine release by roughly an order of magnitude.

### Changed

- **`Tensor::as_pbo()` is removed** (Rust API; pre-1.0, so removed rather
  than deprecated). It lent a `PboTensor<T>`, which the `dynamic` backend no
  longer has -- the buffer lives in `libedgefirst_tensor`. Every caller read
  exactly two facts off that borrow, so those are the API:
  `Tensor::pbo_id() -> Option<u32>` and
  `Tensor::pbo_is_mapped() -> Option<bool>`, on both backends. The C ABI
  gains four symbols (102 declarations become 106) and one by-value struct
  frozen at 24 bytes; nothing existing moves, so `ef_tensor_abi_version()`
  stays `1`.

- **`pin_host` on a PBO-backed tensor is now refused on the `dynamic`
  backend**, as it always was on `static`; both report the same message. The
  user-visible consequence is in Python: requesting the tensor capsule with
  an explicit access on a PBO-backed tensor now raises, where it previously
  returned a capsule whose descriptor carried a host address in the field
  consumers read as the PBO op-vtable pointer. The `access=None` form, which
  is what `convert` uses, is unaffected.

- **A packed DMA-BUF source at an unaligned plane offset is zero-copy again.**
  Where 0.31.0 declined such a source on Mali and uploaded it through `map()`,
  the GL engine now imports it from the largest 64-byte-aligned base a whole
  number of pixels below the offset — `lcm(64, bpp)`, so RGB steps by 192 —
  widens the import by the remainder in texels at the same pitch, and folds
  the shift into the sampling rectangle through the new
  `GlPlatform::import_origin`, beside the extent it already folded. Aligned
  offsets are untouched. RGBA/BGRA/RGB/Grey sources only: NV's combined-plane
  R8 import has no room to widen (its pitch is its width) and keeps the upload,
  YUYV carries a two-pixel macropixel phase, and destinations are unchanged.
  The two external-OES camera programs gained the sample clamp the `sampler2D`
  ones already had. Pinned on imx95 (Mali), imx8mp (Vivante) and rpi5 (V3D) by
  `offset_source_view_alignment.rs`, which now asserts the route was an import
  and not an upload. (#170)

- **The Mali offset gate asks about the offset the import will present.** A
  gate keyed on the pixel format alone would exempt sources the rebase cannot
  actually move — a 64-wide RGBA window into a tight 256-byte pitch, whose
  widened row would run past the pitch, and a 100-wide RGB surface whose
  64-byte-padded 320-byte stride puts a view at byte 323, which is not a whole
  number of pixels — and both would then import unaligned on Mali and sample
  zeros silently, where 0.31.0 declined and uploaded. `resolve_source_plane0`
  is now the one place the decision lives: the import is built from it and the
  gate reads the same function, held together by a test that asserts the two
  agree over five real DMA shapes. (#170)

- **A clamped sample coordinate is computed at `highp`.** The `tc` varying
  defaulted to `mediump`, which was harmless while it only reached
  `texture()`; routing it through the new `clamp()` put it on Mali's fp16 ALU,
  quantizing the coordinate to about 0.625 texel at 1280 wide, which `LINEAR`
  then smeared across the whole frame (max_diff 50 on i.MX 95, flat, not an
  edge artifact). Every shader that computes on `tc` declares it `highp`,
  including two that predate this change, pinned by name — not by count — in
  `mod tc_precision`. The rule tracks the name `tc`; a sample coordinate under
  another name needs its own recorded decision. (#170)

- `scripts/on-target-test.sh` takes a `FEATURES` variable, applied to the test
  build only. Feature-gated tests such as the `dma_test_formats` DMA-BUF import
  suite otherwise never ran on a board, although CI's hardware lane builds
  them; `FEATURES=edgefirst-image/dma_test_formats` is what verified this
  change's gated tests on the three boards. See TESTING.md.

- A malformed quantization descriptor in a tensor capsule is now reported
  rather than silently treated as "no quantization". Conflating the two is
  what made the bug above hard to place: the failure resurfaced later as the
  consumer's own "requires quantization metadata", which names the symptom
  and not the cause.

- The capsule name-mismatch error now names version skew as a likely cause.
  After the first-ever capsule rename, a 0.30.0 `edgefirst.tensor` beside a
  0.31.0 `edgefirst.image` is the most probable reason a consumer sees it,
  and the old text told the user their object was unsupported instead.

## [0.30.0] - 2026-09-07

### Added

- **Windows zero-copy tensors.** `TensorMemory::DmaBuf` on Windows is an `ID3D11Texture2D` on a HAL-owned D3D11 device that ANGLE renders with (`crates/tensor/src/d3d11/`). `ImageProcessor::create_image` allocates textures first; the GL engine imports them as EGLImages (`EGL_ANGLE_image_d3d11_texture`) re-attached per frame (persistent bindings sample stale content over a D3D11 EGLImage); `map()` goes through a staging copy whose pitch is the tensor's row stride; F16 and F32 planar, interleaved and RGBA float destinations render zero-copy. CUDA reads textures as external memory (`cuda_map`, one device copy per map; `cuda_map_mut` writes back). Every convert records a D3D11 fence value on its destination; `convert_with_fence` returns an event handle on Windows; `gpu_completion` hands GPU consumers the fence handle and value; `gpu_write_value` is the value alone, for a consumer that already holds the process fence. Textures are shared through NT handles (`d3d11_shared_handle`, `from_d3d11_shared_handle`), across processes through `ef_tensor_export` / `ef_tensor_import` (handles duplicated on import), and across independently linked packages through the new `D3D11_TEXTURE` protocol kind; copies of the tensor crate in one process share one device. A host that already owns a D3D11 device can install it with `edgefirst_tensor::d3d11::use_external_device` (`ef_d3d11_use_external_device`, `edgefirst.tensor.d3d11_use_external_device`) before anything creates the HAL's, so HAL tensors are allocated on the caller's device; `ef_d3d11_device` hands back whichever device is in force. The full surface exists in Rust, the C API (`ef_d3d11_*`, `ef_tensor_d3d11_*`, `ef_tensor_gpu_completion`, `ef_tensor_gpu_write_value`, `ef_tensor_set_gpu_write`, `ef_tensor_from_d3d11_*`, `ef_tensor_try_map`, `ef_tensor_cuda_map_mut`, `ef_image_processor_convert_fence_handle`) and Python. `EDGEFIRST_D3D11_ADAPTER` joins `EDGEFIRST_ANGLE_ADAPTER` (both valid). Measured on an RTX 3070 and on WARP (internal design record).
- `Tensor::try_map` / `try_map_with` (non-blocking map) and `cuda_map_mut` on every platform, in Rust, C and Python.
- The tensor-capi and image-capi C tests (`tests/c/*.c`) now compile, link and run on Windows from any shell. The harness locates MSVC itself (vswhere + `VsDevCmd.bat`, or the current developer shell), compiles with `/W4 /WX`, and links `target/debug/edgefirst_tensor.lib` (image-capi: `edgefirst_image.lib` plus the tensor DLL's import library). Previously they looked for `libedgefirst_tensor.a` and skipped on every Windows host. Discovery happens once per test process and each process compiles into its own scratch directory, so the programs build at the default test parallelism; the libraries are looked for in the target directory the test binary itself was built into, then `CARGO_TARGET_DIR`, the workspace `target/` and the leaf's own. Every skip names its reason -- the command that failed and what it printed, the directories searched, or the stale artifact (a stale copy in one candidate directory is passed over for a fresh one in another) -- and the export checks (`the_dynamic_symbol_table_carries_only_ef_symbols`, `the_two_libraries_export_no_symbol_in_common`, the shipped-artifact name) read `dumpbin /exports` and the MSVC artifact names on Windows instead of skipping. A CPU map of a D3D11 texture tensor now queues a GPU-side wait on the write `set_gpu_write` recorded before its staging refresh, so a map is ordered behind whatever context produced the texture's contents. The Windows CI lane builds the debug leaves before its best-effort leaf test step and selects WARP with software GL so `test_d3d11.c`'s Windows arm and `test_cross_library.c` execute there (TESTING.md § Per-language workflows).
- `MergeMode` for the tiled-detection merge: `KeepBest` (suppression) or `Union` (enclosing union). Rust `edgefirst_decoder::tiling::MergeMode` / `MergeConfig::mode`, Python `edgefirst.decoder.MergeMode` / `MergeConfig(mode=...)`, and C `ef_merge_config.mode`.

### Changed

- C headers state every platform-tied export's platform with a `Platforms:` line and a preamble section; the `edgefirst.tensor` and `edgefirst.image` stubs carry the same `Platforms:` sections. `ef_image_processor_convert_fence` is declared on every platform (`ENOTSUP` off Unix). `ImageProcessor::convert_with_fence` is no longer Unix-only.
- Under the dynamic backend (the Python wheels, and any consumer built with the `dynamic` feature) `cuda_map()` / `cuda_map_mut()` now reach a CUDA registration the library made for the tensor — D3D11 textures on Windows, DMA-BUF tensors on CUDA-capable Linux hosts through `try_init_dma_cuda` — where they answered `None` before. `TensorDyn::cuda()` still reports only an in-process registration, so consumers gate on the map returning `Some`, not on `cuda()`.
- The Python `convert`, `convert_deferred` and `convert_with_fence` bindings write the recorded GPU completion back onto the destination object the caller passed, so a foreign destination's `gpu_completion()` reflects the convert that just wrote it. The C API records on the tensor directly and needs no such step.
- Supersedes two 0.29.0 statements: `tests/gpu_policy.py` now requires a GPU-backed `create_image()` destination (a D3D11 texture, or a PBO) under `HAL_TEST_REQUIRE_GL=1`, and Windows GPU destinations are D3D11 textures rather than PBO transfers (`is_gpu_buffer_available()` is true on Windows).
- **Tiled merge default is keep-best suppression; the enclosing union is opt-in (`MergeMode::Union`).** `merge_tiled_detections` and `TiledFrameAccumulator` used to replace every group of same-class boxes matched at IoS ≥ 0.5 with the group's enclosing union carrying the max score. On the Ocean Cleanup ADIS 4K validation set (5823 frames, one evaluator; TOP2-836) that union cost about 0.05 AP50 on every frame, tiled or not: whole frame with plain NMS 0.491 AP50, the same predictions after the union merge 0.437, the same IoS-0.5 class-aware matching keeping the highest-scoring box unchanged 0.490; a 28-tile pipeline 0.500 with keep-best at a 0.001 floor versus 0.442 with the union. Only ~5 % of boxes are touched, but a union inflates true positives past IoU 0.5 and swallows small low-score true positives lying mostly inside a larger same-class box; the seam-split case the union was built for is negligible next to that. The default now keeps the best box of each group unchanged -- never grown or rescored -- and drops the rest; ordering, class-aware matching against the original base box, `score_threshold` and `max_det` are unchanged, and `Union` stays bit-exact with the previous behaviour. **Rust:** `MergeConfig` gains a public `mode` field, so a downstream crate that builds it with an exhaustive struct literal must add `mode` or switch to `..MergeConfig::default()`; the struct is deliberately left constructible (not `#[non_exhaustive]`) so functional-update syntax keeps working. **C:** `ef_merge_config` gains a `mode` field in the 4-byte tail pad it already had, so the struct is still 32 bytes and no other field's offset moved; `ef_merge_config_default` fills it with keep-best, and `mode = 1` restores the union. **This is a minor-version ABI break and must ship in 0.30.0, not a 0.29 patch:** `ef_merge_config` shipped without `mode` in every 0.29 release (0.29.0 through 0.29.4), and a caller built against that header never initialised the tail pad this release reads. **`ef_decoder_abi_version` is now 2.** No symbol or struct layout changed — which is exactly why the probe had to move: `ef_merge_tiled_detections` and `ef_tiled_frame_accumulator_new` return different box geometry than version 1 did, and a caller that drops in this library gets no link error and no size mismatch to warn them.

### Fixed

- **Documentation review for 0.30.0.** Every claim below was checked against the code, not just re-read:
  - `CONTRIBUTING.md` said "Windows is compile-check only — CI runs `cargo check` there and nothing more" (twice). Windows has had three full lanes since 0.29.0 — `build-and-test-windows` (clippy, the Rust suite with coverage, the modular C-API tests, the wheel build and layout check, gpu-marked pytest on WARP), `test-windows-warp` (the image crate's GL tests on ANGLE D3D11 WARP), and `package-windows-capi` (release C-API build, package and smoke). The prerequisites, the ANGLE notes (which named only macOS/iOS, though Windows needs ANGLE just as much) and the CI section now describe what actually runs.
  - README's headline Features listed neither the D3D11 texture among the zero-copy backings nor Windows among the supported platforms, and scoped zero-copy CUDA to Jetson; the `edgefirst-tensor` row of the component table listed four of its seven memory backings.
  - README's internal dependency graph drew `edgefirst-image → edgefirst-decoder` as a required edge, and `crates/image/ARCHITECTURE.md` called it "unconditional". It is the `decode` feature and it is **off by default** — that decoupling is the point of 0.29.0's `Decoder.draw_onto`. Both now show the real edges, including the required `edgefirst-decoder-abi` and the correctly-gated `codec`, `tracker` and Linux-only `g2d-sys`.
  - `ARCHITECTURE.md`'s tracing field catalog described spans that are not emitted. `image.gl_init` fires only on macOS/iOS, Android and Windows — Linux brings its display up in `context.rs` and emits none — so the `platform` list no longer advertises `"linux"` and the `backend` list is the three import mechanisms that exist (`"iosurface"` / `"ahardwarebuffer"` / `"d3d11"`), not the per-convert transfer choice it was conflated with. `tensor.map` records `memory` in two nested spans, an outer `TensorMemory` variant from the generic `Tensor::map_impl` that every map has and an inner string from the platform-native backings; only the inner one had been described. `*_memory` listed a `Dma` variant that does not exist (`DmaBuf`), and omitted `IoSurface`, `Pbo` and `Cuda`. The span-name table gained `python.convert_with_fence` (added this release) alongside `convert_deferred` / `flush` / `tile_one`, and the fused `codec.decode_jpeg.write_*` family from 0.28.2. The source-tree listing was missing `tensor-abi/`, `tensor-ffi/`, `decoder-abi/` and `python-tracker/`.
  - **`tests/docs/test_span_catalog.py` now pins the tracing catalog to the source**, so this class of drift cannot return. Four directions: every span name the catalog lists is emitted somewhere; every quoted field value it documents is recorded by some span macro; every span the source emits appears in a crate's `ARCHITECTURE.md`; and the `*_memory` row lists exactly the `TensorMemory` variants. Writing it immediately found two more errors the manual review had missed — the catalog offered `image.convert.cpu` as the span identifying a CPU-serviced convert, but the CPU backend opens no span at that level (only `image.convert.cpu.*` sub-steps, so the row now says so), and `python.decode_proto` was emitted but documented nowhere. That second one had been invisible to hand-checking because its `trace_span!` puts the name on the following line, which an eyeball grep anchored to `!("` never sees. The field-value check deliberately searches span-macro arguments rather than the whole source: `"linux"` occurs in hundreds of `#[cfg(target_os = "linux")]` attributes, so a corpus-wide search would have accepted the exact stale value the check exists to reject.
  - Four dead documentation links to `crates/hal/`, `crates/python/` and `tensor_dyn.rs` — all removed or moved by 0.29.0's modular split — in the tracker, image and tensor architecture documents. Every relative and in-repo link in the 66 tracked markdown files now resolves.
  - `crates/tracker/README.md` showed two identical `edgefirst-decoder` dependency snippets under "or when depending on the decoder directly"; the first had been `edgefirst-hal` before the umbrella crate was deleted. Stale `0.28` / `0.29` pins in the decoder, tracker and egl READMEs now read `0.30`.
  - The `edgefirst.image` stub gained the `Platforms:` section on `convert_with_fence` that the C header has carried since this release's header pass.
- `ImageProcessor::draw_decoded_masks` and `draw_proto_masks` (and `set_class_colors`, which feeds them) reach the OpenGL backend on Windows, macOS, iOS and Android. Their GL arms were gated `target_os = "linux"` while `convert`'s were not, so those platforms drew on the CPU: a `create_image()` texture reported no `gpu_completion()` after a draw, and a draw into a read-only D3D11 texture failed because the CPU backend mapped it for writing. The GL draw path now records a completion on the destination the way a convert does (`GlPlatform::record_completion`), so a drawn texture carries a fence value; the Python `draw_proto_masks` publishes it onto the caller's object as `draw_decoded_masks` already did. The forced-OpenGL draw scenario test runs on every `opengl` platform. `ImageProcessor::set_class_colors` now reaches every available backend in the auto chain instead of returning at the first that accepts, and returns the first error: the palette is state a later draw reads, and which backend that draw lands on is not known when the colours are set, so a backend that never received them rendered the default palette silently. A forced backend still receives them alone.
- GL mask draws onto a zero-copy destination (a D3D11 texture, an IOSurface, a Linux dma-buf) with a host-memory background lost the background: the upload path swapped the host readback texture in as the colour attachment, so the frame never reached the destination. The background is now drawn into the destination framebuffer through the 2D source texture (zero-copy attach where the platform imports as `TEXTURE_2D`, upload otherwise), which also gives Windows and macOS a texture-backed background; the EGLImage blit stays on external-OES platforms. One case changes from silence to an error rather than to correct output: a `Bgra` background onto a zero-copy destination now returns `NotSupported`, because the 2D source draw has no `Bgra` arm and the CPU fallback renders only `Rgba`/`Rgb`, where before it returned `Ok` with the destination unwritten. A `Bgra` destination with no background is unaffected.
- A GL mask draw into a `view()`/`batch()` destination, or one carrying a `plane_offset`, is declined. This is the policy `convert` already applies: a sub-region destination is lowered to a band only on the u8/i8 zero-copy path, and only for a convert. Two of the draw's three arms could not place one. The zero-copy arm sets `glViewport(0, 0, w, h)` on the imported parent surface with none of the band lowering the convert path does, so the frame landed in the parent's first rows, and the PBO readback writes at buffer offset 0, which `plan_pbo_readback` already refused. The Mem readback could place one (a view's mapping starts at the view origin with the parent's pitch) and now goes to the CPU backend instead, so the draw carries one rule rather than a per-arm one. A forced-OpenGL draw into a view returns `NotSupported`.

## [0.29.4] - 2026-09-04

### Fixed

- **Release pipeline: crates.io publish order.** The `v0.29.3` tag push was the first to reach the crates.io publish job — every wheel (PyPI) and GitHub Release step succeeded — but that job's hardcoded dependency-order list published `edgefirst-image` before `edgefirst-decoder` and `edgefirst-tracker`, which `edgefirst-image` optionally depends on (`crates/image/Cargo.toml`). `cargo publish` resolves the full dependency graph while packaging, even with `--no-verify` and even for non-default optional dependencies, so it failed selecting a version for `edgefirst-decoder = "^0.29.3"` before that crate had been published. Reordered so `edgefirst-image` publishes last. Note for posterity: `edgefirst-decoder-abi`, `edgefirst-tensor-abi`, `edgefirst-tensor-ffi`, `edgefirst-egl`, `edgefirst-gl`, `edgefirst-tensor`, and `edgefirst-codec` are permanently published on crates.io at `0.29.3` (crates.io never allows removing/replacing a version); `edgefirst-decoder`, `edgefirst-tracker`, and `edgefirst-image` never published at that version, so no partial or broken crate exists at `0.29.3` — just an incomplete version set, superseded by this release.

## [0.29.3] - 2026-09-04

### Fixed

- **Python 3.8–3.10 wheels (`abi3-py38`) failed to compile.** `TensorMapT::element_size()` (`crates/python-common/src/tensor.rs`) was gated `#[cfg(any(not(Py_LIMITED_API), Py_3_11))]`, but its caller in the abi3-py38 build of `HostPin::numpy()` is gated with the exact logical opposite (`#[cfg(all(Py_LIMITED_API, not(Py_3_11)))]`) — the method was compiled out precisely in the one configuration that calls it. `element_size()` is now unconditional (pure `size_of` arithmetic, no PyO3 dependency), matching its sibling accessors on the same type. Introduced alongside the modular Python wheels in 0.29.0; never previously visible because every release attempt since (0.29.0, 0.29.1, 0.29.2) failed earlier in the pipeline before reaching this build step, so no published wheel was ever affected.
- **Release pipeline.** The `v0.29.2` tag push was the first to get far enough to hit the bug above; nothing published under `v0.29.0`, `v0.29.1`, or `v0.29.2` (each failed before any publish job ran), so no compatibility break results from skipping straight to this release.
- **CI never compiled the `abi3-py38` Python bindings.** Every `cargo clippy --workspace` invocation in `test.yml` excludes the five `python-*` crates entirely, and every `maturin build` anywhere in this repo's CI only ever passes `--features abi3-py311`. `abi3-py38` (the other of the two mutually exclusive ABI configs every wheel ships) was compiled by nothing short of release.yml's tag-triggered publish build — how the bug above reached three release attempts before anything caught it. Added `make lint-python-abi3-py38` (clippy, `-p` per crate to avoid `edgefirst-tensor`'s static/dynamic feature conflict, same pattern as `lint-tensor-dynamic`), wired into `make lint` and the x86_64 CI lane, so this ABI config is checked on every PR from now on. Along the way, fixed the pre-existing clippy findings this newly-run lint surfaced in `crates/python-common` (two feature-conditional unused imports, a manual `Option::map`, an over-complex pickle-tuple return type) — `python-common` had never been linted at all before, under either ABI.

## [0.29.2] - 2026-09-04

### Fixed

- **Release pipeline.** The `v0.29.1` tag push failed release.yml again: PR #151/#154 fixed the missing-`lld` link failure on the `build-capi` job's `aarch64-linux` runner, but the `build-wheels` job's `aarch64-linux` entry runs on the same `ubuntu-22.04-arm` runner and hits the identical `collect2: fatal error: cannot find 'ld'` through `python-tensor`'s `build.rs`, which nested-builds the workspace-excluded `edgefirst-tensor-capi` crate. Installs `lld` there too. Nothing published under `v0.29.1` (the other `build-wheels` matrix entries were cancelled and every publish job was skipped), so no compatibility break results from this release.

## [0.29.1] - 2026-09-04

### Fixed

- **Release pipeline.** `release.yml`'s `v0.29.0` tag push failed after publishing partway through; this release re-runs the same pipeline with the underlying build gaps closed:
  - The Python wheel build's `--sdist` flag was applied to every package, including `edgefirst-tensor`, `edgefirst-codec`, `edgefirst-image`, and `edgefirst-decoder` — maturin builds a `--sdist` wheel from the freshly generated sdist rather than the live tree, and their sdists cannot see `python-tensor`'s `build.rs` invocation of the workspace-excluded `crates/tensor-capi` (only reachable via a build-script subprocess, not a real Cargo dependency). Scoped `--sdist` to `edgefirst-tracker`, the one package that doesn't need it.
  - The aarch64-linux modular C API build failed to link (`cannot find 'ld'`): `ubuntu-22.04-arm` runners don't ship `lld`, which is rustc's default linker on Linux. Installs it explicitly, matching the existing `test.yml` aarch64 lane.
  - `.github/scripts/verify_version.py` read repo files with the platform's default encoding, which is `cp1252` on Windows runners; `CHANGELOG.md`'s em dashes raised `UnicodeDecodeError`. Reads are now explicitly UTF-8.
  - `scripts/smoke-capi-archive.sh` compiled the cross-built `x86_64-macos` archive's smoke test for the host's default architecture; on Apple Silicon `macos-latest` runners that silently links an arm64 stub against an x86_64 `.dylib` and fails hard at the INSTALL.txt example. The script now picks `-arch` from the archive's target triple and skips execution (compile+link only) when cross-arch.
- **`test-differential` (G13).** The nightly differential-testing gate always failed:
  - `python-tracker` lacked the `tracing`/`static`/`dynamic` no-op stub features the Makefile's `--features` loop passes uniformly across `PYTHON_CRATES`, so the `venv-static` build hard-errored.
  - `test_python_wheel_dt_needed_libedgefirst_tensor` assumed a dynamic tensor backend; it now branches on the backend actually installed in the venv under test.

## [0.29.0] - 2026-09-02

### Added

- **Ultralytics schema inference.** Vanilla Ultralytics YOLOv8/YOLO11/YOLO26 ONNX and TFLite exports can now be decoded without an embedded `edgefirst.json`: the new schema-inference API reads the model's own metadata and tensor shapes to configure the decoder, including YOLO26's NMS-free outputs. Available from Rust (`edgefirst_decoder::infer_ultralytics_schema`), C (`ef_infer_*`), and Python (`edgefirst.decoder.infer_ultralytics_schema`). The inferred schema pins the NMS mode to class-aware for pre-NMS heads, matching Ultralytics' own `agnostic=False`; ambiguities it cannot measure — an uncharacterized container's box convention, per-channel quantization the decoder cannot consume — are typed errors rather than defaults.
- **Windows GPU acceleration.** The OpenGL ES engine now runs on Windows (x86_64) on [ANGLE](https://github.com/google/angle) over Direct3D 11, via a new `GlPlatform` leaf (`crates/image/src/gl/platform/windows.rs`). GPU destinations are PBO tensors (the desktop-Linux NVIDIA path); there is no zero-copy buffer kind on Windows yet, so `is_gpu_buffer_available()` stays `false` and D3D11 shared-texture tensors (and CUDA via D3D11 interop) are a follow-on. The loader searches `EDGEFIRST_ANGLE_PATH`, then next to the loading module (wheel `.pyd` / C archive DLL), then next to the executable, then the default DLL search path. `EDGEFIRST_ANGLE_ADAPTER` selects the D3D11 adapter (`hardware`, `warp`, `discrete`, a LUID, or a description substring) through DXGI enumeration; WARP is classified as a software renderer (`EDGEFIRST_ALLOW_SOFTWARE_GL=1` to opt in). Validated on an NVIDIA GeForce RTX 3070 (`ANGLE (NVIDIA, ... Direct3D11 ...)`).
- `scripts/fetch-angle.sh --windows` fetches `angle-windows-x64-<tag>.zip` (`bin/libEGL.dll` + `libGLESv2.dll`, import libs, headers) from the same `EdgeFirstAI/angle-package` release tag as the xcframeworks; `scripts/test-windows.ps1` runs the Rust suite with ANGLE reachable (`-Warp`, `-RequireGl`).
- The Windows `edgefirst-image` wheel and the Windows C archive bundle ANGLE next to `_image.pyd` / `edgefirst_image.dll` when built with `EDGEFIRST_ANGLE_PATH` set (CI does), so `pip install edgefirst-image` and the C zip get the GPU backend with no setup. The C archive carries ANGLE's licence under `share/licenses/angle/`.
- CI: the Windows lane now runs clippy, the Rust test suite (GL self-skipping), the image crate's GL tests on ANGLE D3D11 WARP (best-effort), the modular C-API tests (best-effort), the C archive smoke, the wheel build + layout check, and the gpu-marked pytest on WARP (best-effort), replacing the previous `cargo check`-only job. Both Rust passes run under cargo-llvm-cov and the merged LCOV (`coverage-windows`, made repo-relative by `scripts/normalize-lcov-paths.ps1`) feeds the SonarCloud job like the other platforms. Release builds fetch ANGLE for the Windows wheel and C archive rows.
- **Modular C API.** Five independently installable libraries: `libedgefirst_tensor.so` (`edgefirst/tensor.h`), `libedgefirst_codec.so`, `libedgefirst_image.so`, `libedgefirst_decoder.so`, `libedgefirst_tracker.so`. Siblings link `libedgefirst_tensor.so` at load time instead of embedding a second tensor copy. A JPEG-only C consumer ships tensor + codec only. Tracker takes detections as a plain `ef_detect_box` array and links neither tensor nor decoder.
- **Modular Python wheels.** `edgefirst-tensor`, `edgefirst-codec`, `edgefirst-image`, `edgefirst-decoder`, and `edgefirst-tracker` under the `edgefirst.` namespace. Extensions link one shared `libedgefirst_tensor.so`; they do not embed it. A JPEG-only user installs `edgefirst-codec` + `edgefirst-tensor`.
- **`static` / `dynamic` backend on `edgefirst-tensor`.** Mutually exclusive. `static` (default) is the real implementation for Rust consumers. `dynamic` wraps the opaque C handle so a cdylib can call `ef_tensor_*` instead of compiling a private copy. `--all-features` does not build this crate.
- **GIL released** on long Python operations (`convert`, `decode`, `decode_image`, tiling finalize, and related). `ImageProcessor.convert` takes `&self` so concurrent calls on one processor do not fail the PyO3 borrow.
- **Tiled inference C API** on `libedgefirst_decoder` (`ef_tiled_frame_accumulator`, `ef_lift_tile_boxes`, `ef_merge_tiled_detections`). Tile planning that needs an `ImageProcessor` stays on `libedgefirst_image`.
- **Tensor blob** (`edgefirst_tensor::blob`) — size-prefixed, append-only serialization with reference and inline transport modes.
- **`TensorDyn::from_iosurface_id`** — IOSurface counterpart to `from_fd`.

### Changed

- `GlPlatform::export_completion_fence` and the `convert_with_fence` plumbing carry a platform-neutral `CompletionFence` handle (`OwnedFd` on Unix, `OwnedHandle` on Windows). `ImageProcessor::convert_with_fence` remains Unix-only public API.
- `GlPlatform` gains a `begin_gpu_pass` hook run before every message. ANGLE/D3D11 uses it to re-make a processor's context current when another processor's context issued the previous commands (that backend keeps one state manager per display and re-syncs only on `eglMakeCurrent`); Linux, ANGLE/Metal and Android implement it as a no-op. Windows also serializes processor bring-up/teardown with the per-message mutex.
- The PBO readback path honours the ES 3.0 read-format guarantee: when `RGB`/`RED` is not the implementation-defined pair (ANGLE), it reads RGBA into the scratch buffer and repacks into the mapped PBO instead of failing with `GL_INVALID_OPERATION`.
- `tests/gpu_policy.py`: on Windows the gpu-marked tests skip unless `HAL_TEST_REQUIRE_GL=1`, and then require a PBO-backed `create_image()` destination.
- The `test_opengl_*` integration tests in `crates/image/src/lib.rs` (resize, grey, crops, rotation × flip × backing matrix, 10-thread bring-up, YUYV/VYUY zero-copy imports, F16 GL/CPU parity) were gated `target_os = "linux"` since before the platform seam; they now compile and run on macOS (ANGLE/Metal, IOSurface in the zero-copy slot), iOS, Android and Windows (ANGLE/D3D11, PBO). The backing lists are built from `is_shm_available()` / `is_gpu_buffer_available()` instead of hard-coding `Shm` and `DmaBuf`, so the zero-copy YUV imports self-skip on Windows until D3D11 texture tensors land.
- **BREAKING (C):** the monolithic `libedgefirst_hal` / `edgefirst/hal.h` is removed. Include the per-library header (`edgefirst/tensor.h`, `codec.h`, `image.h`, `decoder.h`, `tracker.h`, `detect.h`) and link the matching `.so`.
- **BREAKING:** `edgefirst-tensor` requires exactly one of `static` or `dynamic`. `--no-default-features` alone is a `compile_error!`.
- **BREAKING (C):** `ef_tensor_builder_wrap` rejects plane fields it cannot represent (`offset` is carried; `used != size` is `EBADMSG`; non-zero `modifier` is `EDOM`; a second unrepresentable plane is `ENOTSUP`) instead of silently dropping them.
- **BREAKING:** `TensorDesc` strides are bytes, not elements. `PixelFormat::image_shape` is renamed `allocation_shape`; `addressing_shape` / `plane_table` cover the logical grid and per-plane geometry.
- **Python:** entry points accept any object implementing the `__edgefirst_tensor__` capsule, so a tensor from `edgefirst.image` can be decoded or converted from another package without a copy.
- Detection boxes, masks, and related plain values are declared in header-only `edgefirst/detect.h` (crate `edgefirst-decoder-abi`). `decoder.h`, `image.h`, and `tracker.h` include it. Image draws those primitives; it does not depend on the model decoder.
- **BREAKING (Python):** fused decode+draw is `Decoder.draw_onto(processor, ...)` so `edgefirst-image` no longer depends on `edgefirst-decoder`. ByteTrack lives in `edgefirst-tracker`.
- **C archive:** shared libraries only — no `libedgefirst_*.a`. Linux is `edgefirst-hal-<version>-<target>.tar.gz`; Windows and macOS are `.zip`. Windows layout is `bin/edgefirst_*.dll` plus `lib/edgefirst_*.lib` import libraries (cargo's `*.dll.lib` and the Rust staticlib stay in `target/` and are not published).

### Fixed

- Windows wheels: `crates/python-tensor/build.rs` and the codec/image/decoder build scripts hard-coded Unix library names (`libedgefirst_tensor.so`/`.dylib`) and `-Wl,-rpath` link args and could not build on MSVC; they now link `edgefirst_tensor.dll.lib` verbatim (never the Rust staticlib) and bundle `edgefirst_tensor.dll`. The codec/image/decoder packages register the tensor package directory with `os.add_dll_directory` on Windows (Python 3.8+ does not search `PATH` for extension-module dependencies). `scripts/check_wheel_layout.py` accepts the Windows library name.
- README no longer claims the macOS wheels bundle ANGLE (no code does; set `EDGEFIRST_ANGLE_PATH` there).
- `HostView.numpy()` (and other tensor→numpy conversions) honour DMA row padding, matching `memoryview`.
- Dynamic-backend gaps that returned a wrong answer or silently skipped DMA import (`as_dma()`, `create_image(dtype="int8")`, batch-NULL mapping).
- pkg-config files derive `prefix` from `${pcfiledir}` so an archive extracted outside `/usr` still compiles.

## [0.28.3] - 2026-08-15

### Fixed

- **Tiled (SAHI) pre-processing no longer drops frames when several workers
  crop the same image at once** (`edgefirst-image`). The CPU resize path
  mapped its *source* read-write, which claims a PBO's exclusive CPU
  mapping — so when a second pre-processing worker started a tile of the
  same source frame, its map failed with `PboMapped` and the whole parent
  frame was abandoned. It now takes the shared read-only mapping that
  0.28.1's read-sharing work (`fix(tensor): let read-only PBO maps share
  one GL mapping`) added for exactly this case; that change covered the GL
  upload path, but this CPU fallback still asked for a writable map even
  though it only ever reads the source. Affected hosts running tiled
  inference with more than one pre-processing worker on the PBO transfer
  path — that is, wherever DMA-buf is unavailable and the GL backend
  declines the destination — where it showed up as intermittent skipped
  frames and, because an abandoned frame produces no prediction,
  depressed accuracy. Unchanged on hosts using DMA-buf transfers.
## [0.28.2] - 2026-08-13

### Added
- **Opt-in fast JPEG IDCT and fused decode output** (`edgefirst-codec`):
  `ImageDecoder::set_dct_method(DctMethod::Fast)` selects an AAN
  `ifast`-class kernel (roughly an eighth of the multiplies of the default
  `Accurate`/`islow` kernel; NEON-only, advisory elsewhere — non-NEON tiers,
  the V4L2/nvJPEG hardware decoders, and PNG keep their normal accurate
  path). The NEON kernel is bit-exact with its scalar reference; accuracy
  against the accurate kernel on 1000 COCO images measures cosine mean
  0.9999807 / worst 0.9998482, PSNR mean 51.4 dB / worst 42.1 dB, max pixel
  delta 24. Off by default; `EDGEFIRST_CODEC_DCT=fast` flips a **new**
  decoder's default for A/B runs. `ImageDecoder::set_output_format(Some(Rgb
  | Nv12))` fuses colour conversion or chroma downsampling into the MCU
  write stage instead of a second pass (4:4:4 JPEGs to interleaved `Rgb`;
  colour JPEGs to `Nv12` with 2×2-average or vertical chroma downsampling),
  so a caller's subsequent `convert()` becomes a pure resize; native output
  (`Nv12`/`Nv16`/`Nv24`/`Grey`) stays the default, and V4L2/nvJPEG are
  bypassed whenever the resolved output differs from native. New
  `edgefirst_codec::v4l2_available()` reports whether a V4L2 hardware JPEG
  decoder (e.g. i.MX `mxc-jpeg`) is present and not opted out via
  `EDGEFIRST_DISABLE_V4L2`, without decoding anything — for benchmarks and
  callers that need to fail fast instead of silently falling back to CPU.
  Reaches the C and Python surfaces too: `HalDctMethod` +
  `hal_codec_set_dct_method()`, `hal_codec_set_output_format()` /
  `hal_codec_reset_output_format()` (configuring the thread-local decoder
  behind `hal_tensor_decode_image()`), and `hal_is_v4l2_available()`; Python's
  `DctMethod` + `set_dct_method()`, `set_output_format(format=None)`
  (`None` restores native output), and `is_v4l2_available()`, all
  documented in `edgefirst_hal.pyi`.

### Changed

- **JPEG software decoder rewritten for both in-order and out-of-order
  cores** (`edgefirst-codec`): entropy decode, the MCU loop, and the IDCT
  dispatch were restructured around per-target profiling on Cortex-A53/A55
  (imx8mp/imx95), A76 (rpi5), A78AE (Orin Nano), and x86 Rocket Lake.
  Entropy decode — 52–58% of decode time in every profile — now runs on a
  register-resident 64-bit bit buffer with bulk 8-byte refill, a combined
  code+magnitude fast-AC Huffman LUT (one peek and one consume per
  coefficient), and zero per-decode heap allocations; `decode_block` is
  `#[inline(never)]` and holds its bitstream state in registers across every
  exit (letting it inline into the MCU loop's frame cost ~20% on the A53). A
  paired-coefficient probe (`NeonTier::High` only) decodes up to two
  coefficients per Huffman-table hit. The IDCT is rewritten in 16-bit lanes
  throughout on the libjpeg-turbo `islow` shape — the x86 kernel needs only
  SSE2 now (`idct/sse41.rs` removed), aarch64 NEON no longer rebuilds its
  Loeffler constants per block, a dedicated 4:4:4 1×1 loop drops the generic
  loop's spilled frame, and an SSE4.1 paired-block kernel fixes the fused-RGB
  write on x86 falling to scalar colour conversion. Every kernel remains
  bit-exact with its scalar reference. Net effect, decode-only vs.
  libjpeg-turbo's own default `islow` IDCT (COCO val2017, best-of-3): rpi5
  A76 +18.8% YUV / +19.3% RGB, x86 Rocket Lake +6.5% / +8.2%, imx95 A55
  −0.5% / +1.5%, imx8mp A53 −4.8% / −2.9% — the accurate decoder now beats
  libjpeg-turbo's `islow` **and** its fast `ifast` IDCT on every platform
  measured, while still producing `islow`-class pixels. Hardening added
  while fuzzing the rewrite: Huffman tables are validated against Kraft's
  inequality at build time, a truncated entropy-coded scan is rejected
  rather than decoded from zero-padding, and the IDCT range contract now
  holds through the DC-only shortcut in every kernel.

### Fixed

- **Several threads can now read one PBO-backed tensor at the same time**
  (`edgefirst-tensor`): a PBO allowed exactly one CPU mapping, so a second
  `map_read()` of the same buffer failed with `PboMapped` even though
  read-only holders cannot disturb one another. Any pipeline that fans one
  source buffer out across worker threads hit this — most visibly tiled
  (SAHI) pre-processing, where several workers convert different crops of
  the same decoded frame and all but one failed, taking their whole frame
  down with them. Read-only maps now share one GL mapping and are
  refcounted, unmapping when the last holder drops. Writable maps are
  unchanged and still exclusive in both directions: a writer will not join
  readers, and a reader will not join a writer.

## [0.28.1] - 2026-08-08

### Fixed

- **Silently wrong pixels under concurrent GL on macOS** (`edgefirst-image`):
  when one process ran several `ImageProcessor`s with GL work in flight at
  once, a convert could execute with the per-draw state it had programmed
  lost — a tiled convert's source region reset to identity, so the
  destination received the whole source stretched into the tile instead of
  the requested crop, or received nothing at all. Wrong output, no error.
  ANGLE (the only GL implementation on macOS) was taking the parallel
  serialization policy without ever having been validated for it; the policy
  was measured on Mali, V3D and Tegra only. ANGLE now serializes GL messages
  process-wide, as Vivante and paravirtual GPUs already did.
  `EDGEFIRST_GL_SERIALIZE=lifecycle` restores the old behaviour for anyone
  re-measuring. This costs throughput only where one process drives several
  processors concurrently — a single-processor pipeline is unaffected — and
  no other platform's policy changes.

- **CPU format converts into a destination view** (`edgefirst-image`): a
  `convert()` whose destination was a `Tensor::view()` of a **wider** parent
  wrote its rows tightly packed into the head of the parent buffer instead of
  at the parent's row pitch, so a 16×8 view of a 64×48 RGBA parent landed as a
  64×2 band and left the rest of the view untouched. The 0.28.0 fix covered the
  resize path; the pure format-convert writers still assumed `width × bpp`. The
  packed writers (`Rgb`/`Rgba`/`Bgra`/`Grey`/`Yuyv`), the same-format copy, the
  BGRA channel swizzle, the letterbox border fill, the int8 bias, and the
  float widen now all take the destination's real pitch and confine each write
  to that row's pixels, so neither stride padding nor the pixels beside a view
  are touched. Previously `Rgba`→`Rgba` and `Rgb`→`Rgb` into a view failed
  outright with `InvalidShape` rather than mis-writing. Output into an
  exact-sized destination is unchanged, byte for byte — except for odd-width
  YUYV, which was already wrong and is corrected below.
- **Odd-width YUYV destinations** (`edgefirst-image`): `Rgb`/`Rgba`/`Grey` →
  `Yuyv` encoded each 4-byte `[Y0,U,Y1,V]` macropixel by walking the whole
  destination buffer as one run, which paired chroma **across row boundaries**
  at an odd width — every row after the first took its U/V from the wrong
  pixels, and the final two bytes of the buffer were never written at all.
  Each row is now encoded independently, and the trailing unpaired pixel an odd
  width leaves over gets its own `[Y, U]` written (a row is `width × 2` bytes,
  which structurally has no room for that pixel's `V`). The letterbox border
  fill had the same gap — it filled in whole macropixels and never touched the
  trailing pixel's bytes — and now fills it under the same rule. Even widths
  are unaffected.

## [0.28.0] - 2026-08-06

### Added

- **Tracing spans on the tiling path** (`edgefirst-image`, `edgefirst-decoder`):
  `image.plan_tiles`, `image.tile_one`, `image.tile_into`,
  `decoder.tiled.lift`, and `decoder.tiled.merge` are now first-class spans,
  and `image.convert.cpu.extract_region` covers the CPU crop-extraction
  step introduced below. Matches the crate's existing convention that every
  HAL code path is traced.
- **`tiled_convert_benchmark`** (`edgefirst-image`): a self-contained
  on-target benchmark demonstrating that CPU convert cost scales with the
  requested crop/tile area rather than the source frame area — full-frame
  4032×2268 NV12 → 640×640 versus an equivalent 640×640 crop taken from the
  same frame (scale-identity fused path and a 2× downscale halo path). An
  informational fourth group repeats the same cells on the OpenGL backend.

### Changed

- **GL renders `PlanarRgb` into heap (`Mem`) destinations** (`edgefirst-image`):
  previously any planar destination outside DMA-BUF memory made the GL
  backend decline the whole convert to CPU. GL now renders `PlanarRgb` into
  heap destinations too, via a generalized two-pass plan shared across all
  source formats, closing a latent geometry bug where the non-DMA planar
  target was sized to a quarter of the destination width.
- **CPU converts are proportional to the requested crop, not the source
  frame** (`edgefirst-image`): the CPU pre-resize intermediate is now sized
  to the crop plus an adaptive filter halo instead of the full frame, and
  the fused NV→planar path accepts a source region directly (gated on scale
  identity with chroma-aligned origins), so a small crop out of a large
  frame no longer pays for decoding/resizing pixels outside the crop.
  Byte-identical to the prior full-frame behaviour on all existing NV-family
  golden outputs; see `tiled_convert_benchmark` above for the resulting
  proportionality.
- **`Tensor::from_fd()` now identifies both buffer types positively**
  (TOP2-833). An fd that is neither a DMA-BUF nor tmpfs/shm is rejected with
  the new `Error::UnknownBufferType(magic)` instead of being assumed to be
  shared memory. Previously any unrecognized fd fell through to the SHM
  branch, which could succeed nonsensically — a pipe fd imported as a
  zero-length tensor rather than erroring. Callers importing fds backed by
  other filesystems (e.g. a regular file, or a `MFD_HUGETLB` memfd) will now
  see an error where they previously got a tensor.
- **`hal_tensor_from_fd()` reports per-variant errnos** (TOP2-833). The C
  API previously collapsed every import failure to `EIO`. It now maps
  caller-fault conditions to `EINVAL` — including an fd whose buffer type
  cannot be determined, which means the fd is the wrong *kind* of object
  rather than an I/O failure — an undersized buffer to `ENOSPC`, and
  unsupported operations to `ENOTSUP`, matching the convention already used
  by `hal_tile_*` and the image entry points. Code branching on `EIO` from
  this function needs updating; code that only checks for `NULL` is
  unaffected.

### Fixed

- **CPU resize into a padded destination view** (`edgefirst-image`): the
  CPU resize path now honours the destination's view geometry (offset and
  stride) instead of writing as if the view were the whole buffer, so
  resizing into a sub-rectangle of a larger padded tensor no longer
  corrupts neighboring rows.
- **DMA-BUF fds imported as shared memory, silently forfeiting zero-copy**
  (TOP2-833). `Tensor::from_fd()` classified an incoming fd by the *minor*
  number of its `st_dev`, treating a hardcoded `9 | 10` as "this is a
  DMA-BUF". Those minors come from `get_anon_bdev()`, an IDA shared by every
  anonymous pseudo-filesystem (pipefs, sockfs, nsfs, bdev, tracefs, ...),
  first-come-first-served during boot — so the value a DMA-BUF lands on
  depends on kernel config, driver load order, initramfs use, and kernel
  version. It is not part of any ABI. A genuine DMA-BUF is minor 12 on x86
  desktop and minor 8 on the ADIS Verdin; both missed `9 | 10` and were
  imported as `ShmTensor`. Because a DMA-BUF is mmap-able, the wrong branch
  produced a working-but-not-DMA tensor, which surfaced downstream as
  `ImageProcessor::import_image` rejecting the buffer with "requires
  DMA-backed fd, got Shm". Classification is now by filesystem magic
  (`DMA_BUF_MAGIC` / `TMPFS_MAGIC` from `include/uapi/linux/magic.h`), which
  is stable UAPI.
- **`edgefirst_hal.TensorMap` raised `AttributeError`** (Python): the
  class returned by `Tensor.map()` was never registered on the module, so
  `isinstance` checks and annotations against it were impossible. It is
  now registered (instances still come only from `map()`).
- **Documentation examples that no longer compiled or ran.** The complete
  documentation review (below) found and corrected phantom APIs across
  the language surfaces: `Tensor.load` / `ef.Rect` / `Rotation.Rotate90`
  (Python), `hal_tensor_load_file` / `HAL_TENSOR_DMA` (C, including seven
  stale doc-comment references shipped in the generated `hal.h` —
  comment-only regeneration, no ABI change), crate-private
  `decode_quantized` / `decode_yolo_det` presented as public Rust API,
  `Crop::new(x, y, w, h)` for a zero-argument constructor, and
  `create_image` / `hal_import_image` calls missing their trailing
  `CpuAccess` / colorimetry arguments. All replacement examples compile
  or run against the real API.

### Documentation

- **Complete documentation review across all crates and API surfaces.**
  Every markdown document (READMEs, ARCHITECTURE, TESTING, CONTRIBUTING,
  BENCHMARKS, workflows) plus the Rust, Python, and C API docs was
  cross-checked against the implementation and rewritten for accuracy and
  clarity: all tracing-span catalogs now match the emitted dotted span
  names; `.pyi` stub parity restored (`TensorMemory.DMA` available on
  macOS via IOSurface, `Decoder.input_dims` added, `float16` accepted,
  docstrings repositioned for IDEs); the Python-vs-Rust/C `tile_grid`
  argument-order difference is documented; SAHI tiled inference gained
  root-README onboarding with verified Rust and Python examples; the
  workflows README was rebuilt from the actual CI matrix; and known
  limitations are stated explicitly (packed-RGB tile batches fall back to
  per-tile CPU conversion on zero-copy lowerings).

## [0.27.1] - 2026-08-01

### Fixed

- **EGL dynamic loader undefined behavior and iOS `libEGL` resolution**
  (EDGEAI-1353). The dynamic EGL dispatch-table loader read each resolved
  symbol through a reference to a dead stack temporary — on iOS Release
  codegen this materialized NULL dispatch entries, jumping to address 0 on
  first EGL call on-device. Symbol addresses are now stored via a direct
  transmute with a real null check (`DlSymUnknown`), with permanent
  named-panic slot guards on the generated accessors so any future NULL
  entry fails symbolized instead of jumping to 0. iOS `libEGL` resolution
  now scans the dyld image list and `dlopen`s by exact path instead of
  `Library::this()` (`dlopen(NULL)`), which cannot see plugin-linked ANGLE
  in XCTest runner / Device Farm topologies and silently returns NULL from
  `dlsym`. Also fixes the Windows build, where `libloading`'s
  `os::windows::Symbol::into_raw()` returns `FARPROC` rather than a data
  pointer and doesn't cast the same way as the Unix path.
- Stale `hal_import_image()` doc-comment `@code` examples in the C API
  (and the generated `hal.h`) that predated the `colorimetry` parameter —
  copy-pasting them produced a compile error from the missing 8th
  argument.

## [0.27.0] - 2026-07-15

### Added

- **SAHI-style input tiling (zero-copy) for small-object detection in
  high-resolution frames.** A frame is covered by a uniform overlapping grid of
  model-input-sized tiles, each preprocessed zero-copy, decoded per tile, then
  lifted to full-frame coordinates and merged.
  - `edgefirst-image`: `TilingConfig`, `TileSpec`, `tile_grid` (EvenDist
    spacing — `overlap_ratio` is a *minimum*, realized overlap is redistributed
    evenly so all tiles are full-size), and `ImageProcessor::{alloc_tile_batch,
    plan_tiles, tile_into, tile_one}`. `tile_into` renders all tiles into one
    tall GL-importable parent with a single flush; `tile_one` is the deferred
    per-tile primitive for a pipelined/streaming runtime.
  - `edgefirst-decoder`: new `tiling` module — `TilePlacement` (the shared
    input↔output contract), `MatchMetric` (IOU/IOS), `MergeConfig`,
    `lift_tile_boxes`, `merge_tiled_detections` (GREEDYNMM with IOS, mirroring
    ModelPack `metrics/tiled.py`), `unletter_norm`, and `TiledFrameAccumulator`
    (streaming fan-in that collects after the final tile, idempotent per tile
    index). New `float` helpers `intersection_area`, `box_area`, `iou_value`,
    `ios_value`.
  - Fully wired into the Python and C APIs.

## [0.26.0] - 2026-07-11

### Changed

- **BREAKING: image constructors require a `CpuAccess` declaration.**
  `Tensor::image`/`image_with_stride`/`image_with_capacity`,
  `TensorDyn::image`/`image_with_stride`, `ImageProcessor::create_image`,
  capi `hal_tensor_new_image` + `hal_image_processor_create_image` (new
  `HalCpuAccess` enum), and Python `create_image`/`Tensor.image`
  (keyword `access`, strict `"none"` default) all take the declared CPU
  involvement. Hardware (GPU/NPU/ISP/codec) access is always implied;
  CPU access is the opt-in that selects the mapping mode (write-combined
  for `Write`, cached/read-only locks and dma-buf sync direction for
  `Read`) and, on Android, the gralloc CPU usage bits — a hardware-only
  (`None`) buffer is eligible for vendor tile compression. Mapping
  beyond the declaration stays best-effort but warns once per buffer and
  counts in the new `unplanned_cpu_access_count()`
  (`hal_unplanned_cpu_access_count`); Android hardware-only buffers
  refuse CPU maps deterministically.

  Migration: append the access argument to every image-constructor call —
  `CpuAccess::ReadWrite` reproduces the previous implicit behavior
  byte-for-byte; declare precisely (`Write` for decode targets, `Read`
  for verification readers, `None` for hardware-only destinations) to
  pick up the cheaper mappings. `map()` itself is unchanged (ReadWrite
  semantics); the new `map_with`/`map_read`/`map_write`/`map_mut` are
  opt-in. Python scripts that call `map()`/`numpy()` must pass
  `access="readwrite"` (the default is strict `"none"`).

### Added

- **Tile-compression image metadata and the `ImageDesc` creation path.**
  `Compression::{Any, Scheme(..)}` requests and the recorded
  `CompressionScheme::{Ubwc, Afbc, Pvric, Dcc}` become optional image
  metadata (sibling to colorimetry; preserved by `configure_image`,
  inherited by views). `ImageDesc` + `Tensor::image_desc` /
  `TensorDyn::image_desc` / `ImageProcessor::create_image_desc` carry
  the request (capi: opaque `hal_image_desc_*` handle,
  `hal_tensor_new_image_desc`, `hal_image_processor_create_image_desc`,
  `hal_tensor_compression`, `hal_platform_compression_support`; Python:
  `compression=` keyword + `Tensor.compression`). `Any` resolves linear
  with a counted fallback (`compression_fallback_count()`); `Scheme`
  errors on mismatch. The device scheme is classified from
  `ro.hardware.egl` (host-tested table).
- **Android `BufferIdentity` interning on `AHardwareBuffer_getId`**
  (API 31+, dlsym-resolved): every re-wrap of the same buffer shares one
  identity, so CameraX/ImageReader re-wrap pipelines hit the EGLImage
  import cache in steady state; API 26–30 keeps fresh-per-wrap
  identities (correct, uncached, visible in miss counters).
- **Device Farm validation cells** for the access/compression/identity
  surface: CPU-usage sweep, write-combined mapping bench, hardware-only
  map contract, getId-interning window, and compressed-render
  round-trip (internal hal-mobile Device Farm harness).
- **Android support: AHardwareBuffer zero-copy tensor storage and a native
  OpenGL ES backend** (min API 26, `aarch64-linux-android` +
  `x86_64-linux-android`). Android becomes the third `GlPlatform`
  implementation, following the architecture validated on-device by the
  Phase-1 `hal-mobile` probe (Galaxy S26 Ultra):
  - **`AHardwareBufferTensor`** fills the `TensorMemory::Dma` slot (the role
    DMA-BUF plays on Linux and IOSurface on macOS/iOS): raw
    `libnativewindow` FFI (stable NDK ABI since API 26), lock/unlock CPU
    maps carrying the GPU↔CPU coherency contract, gralloc-stride-aware
    geometry, BLOB byte-bags for generic tensors, and RGBA8/RGBA16F image
    buffers sharing the planar-F16 RGBA16F packing with the macOS path. New
    public API: `Tensor::from_hardware_buffer`, `hardware_buffer_ptr`,
    `hardware_buffer_physical_dims` (+ `TensorDyn` equivalents),
    `image_ahardwarebuffer_layout`, `is_ahardwarebuffer_available`.
  - **`AndroidEgl` GL backend**: native default-display EGL (no ANGLE, no
    GBM) with per-processor contexts; zero-copy import via
    `EGL_ANDROID_image_native_buffer` with **persistent** texture bindings
    (like Linux DMA-BUF, so the binding-skip cache applies). New
    `TransferBackend::AHardwareBuffer`.
  - **Android build & link validation**: new `scripts/build-android.sh`
    and `scripts/validate-android-link.sh` (links the production C API
    staticlib against the NDK system libraries and checks the API-26
    EGL/GLES stub exports with `llvm-nm`), and a `build-android` CI lane
    (clippy + build + link validation for both ABIs, pinned NDK r27c).
    On-device validation (GL-vs-CPU oracles, convert benchmarks with
    import-cache miss gates) runs via the internal hal-mobile AWS Device
    Farm harness.
  - Deferred follow-ups (fall back to CPU today): YUV camera buffers
    (external-OES sampling), Grey/NV single-plane zero-copy (`R8_UNORM`
    needs API 29), and shared-memory *allocation* (bionic has no
    `shm_open`; importing an existing segment via `from_fd` works).
- **True end-to-end zero-copy on the float convert paths + NPU-direct
  output surface** (all platforms; measured on macOS/ANGLE and on-device):
  - **Float-path zero-copy source import**: the F16/F32 render family
    previously CPU-uploaded its RGBA source every frame on every platform
    (the largest silent zero-copy degrade found by a full engine audit —
    ~3.2 ms/frame at 1080p on-device). `feed_float_src` now imports
    Dma-backed sources as EGLImages with a per-driver fallback chain
    (escape hatch: `EDGEFIRST_GL_NO_FLOAT_SRC_IMPORT=1`). macOS medians:
    720p RGBA→PlanarF16 762→363 µs (2.1×), 1080p 1422→351 µs (4.1×).
  - **`ConvertStats` telemetry**: per-feed counters (`src_imports`,
    `src_pbo_uploads`, `src_uploads`, `zero_copy_declines`) via
    `GLProcessorThreaded::convert_stats()`, a `src_feed` field on the
    `image.convert.gl` span, `ImageProcessor::convert_fallback_count()`,
    and warn-once (per buffer) NV import failures — every silent fallback
    is now loud and countable.
  - **Explicit-Dma contract**: `Some(TensorMemory::Dma)` image requests
    with no zero-copy mapping now return `InvalidArgument` on
    macOS/Android instead of silently allocating a byte-bag no GL import
    can bind (semi-planar u8 on macOS keeps its designed `'L008'` R8
    mapping).
  - **Packed RGB u8/i8 zero-copy on Android AND macOS** (the INT8 NPU
    input layout): new `packed_rgb888_layout` shared by allocation and
    render ((W·3/4, H) RGBA8888 texels), wired into both the
    AHardwareBuffer format table and the IOSurface FourCC table (on
    macOS this replaces the accidental `'L008'` byte-bag the two-pass
    shader used to bind); I8 rides the same layout on both platforms.
    The packed-RGB GL correctness tests now run on macOS too.
  - **NPU-direct C API**: `hal_tensor_from_hardware_buffer`,
    `hal_tensor_hardware_buffer_ptr`/`_physical_dims`,
    `hal_tensor_recorded_row_stride`, `hal_tensor_effective_row_stride`,
    and `hal_tensor_copy_to_flat` (+ `Tensor/TensorDyn::copy_to_flat`) —
    consume the convert output with zero CPU readback, with the padded-
    pitch flatness contract documented (README § NPU-direct output).
  - **GL→NPU fence export**: `convert_with_fence` /
    `hal_image_processor_convert_fence` return an
    `EGL_ANDROID_native_fence_sync` fd instead of blocking in `glFinish`,
    so the NPU waits on the GPU directly
    (`ANeuralNetworksExecution_startComputeWithDependencies`); platforms
    without native fences keep the blocking contract and return no fd.
  - Float-draw micro-optimizations: uniform locations cached per program
    and the constant full-screen quad moved to static VBOs.

## [0.25.3] - 2026-06-24

### Changed

- **Dependency hygiene: abandoned crates vendored or replaced, dependency tree
  unified.** No behavioral change — decoder outputs are bit-identical and the
  GPU paths are unchanged; this release only refreshes and tidies what the
  workspace carries and statically analyses.
  - **`khronos-egl` 6.0.0 → vendored `edgefirst-egl`** (`crates/egl`): the
    upstream crate is dormant (last release 2023). Vendored as a maintained,
    dynamic-only fork (imported as `edgefirst_egl`) with the static-linking
    path, `pkg-config` build dependency, and `build.rs` removed. The public API
    is unchanged, so consumers only needed the import identifier renamed.
    glutin/glow were ruled out — neither provides the EGLImage/dmabuf import the
    HAL relies on, and glutin is itself still on `libloading` 0.8.
  - **`gls` 0.1.6 → vendored `edgefirst-gl`** (`crates/gl`): the upstream crate
    is abandoned (last release 2021). Vendored as a trimmed fork (imported as
    `edgefirst_gl`) carrying only the surface the HAL uses — the raw GLES 3.2 +
    EGLImage bindings, 12 safe wrappers, and the `Error` type — which drops its
    `nalgebra`, `serde`, `libc`, and `winapi` dependencies. The result has no
    runtime dependencies. A full glow migration was rejected (~2730 call sites,
    paradigm shift, GPU re-validation, and it would not remove the raw EGLImage
    extension code). Both vendored crates have no path-only deps and are ready
    to publish to crates.io standalone.
  - **`fast-math` dropped** (`edgefirst-decoder`): upstream abandoned (last
    release 2019). Its sole use — an approximate sigmoid in the ModelPack
    decoder — now calls a bit-for-bit vendored Schraudolph `exp_raw`
    (MIT/Apache-2.0, Huon Wilson), so decoder outputs stay byte-identical to
    prior releases (verified by the existing golden-value and cross-path
    decoder tests).
  - **`serde_yaml` → `serde_yaml_ng`**: the original (dtolnay) is archived and
    deprecated; the API-identical maintained continuation is aliased via a
    package rename so all `serde_yaml::` paths are unchanged.
  - **`libloading` unified on 0.9** and **`g2d-sys` 1.3.1 / `edgefirst-gbm`
    0.19** bumped: the updated Au-Zone crates drop their stale transitive pins,
    collapsing the duplicate dependency tree — single `libloading` 0.9 (0.8.9
    gone), `nix` 0.31.3 (0.29 gone), `rustix` 1.x (0.38 gone), `ndarray` 0.17.2
    (0.16 gone) — and removing the stale `linux-raw-sys` 0.4.15 and entire
    `windows-*` 0.52 set that drm/gbm previously dragged in.
  - **Comprehensive `cargo update`** across the tree (`cbindgen` 0.29.2 →
    0.29.4 regenerates the C API header, plus ~15 in-semver bumps). `jiff` is
    pinned to 0.2.24 to keep an unmaintained `proc-macro-error2`
    (RUSTSEC-2026-0173) out of the lockfile as a phantom; `cargo audit` remains
    at the single pre-existing `paste` phantom.

## [0.25.2] - 2026-06-23

### Added

- **Validation-accurate multi-label box decode** (`edgefirst-decoder`): an
  opt-in decode mode (`DecoderBuilder::with_multi_label`, default `false`) that
  recovers a systematic accuracy delta versus the Ultralytics validator. It
  emits one candidate per class above threshold per anchor (matching Ultralytics
  `val multi_label=True`) instead of an argmax single class, reusing the shared
  anchor index so the mask-coefficient row is not duplicated. The shared f32
  seam forces class-aware NMS so per-class duplicates do not cross-suppress.
  Builder-only (never embedded in `edgefirst.json`); a `debug_assert` keeps the
  tracked decode paths on argmax so ByteTrack's IoU-only matching does not spawn
  phantom tracks. Default **off**, so deployment and tracking output is
  byte-for-byte unchanged. Measured +0.56 pp box / +0.45 pp mask mAP on COCO
  val2017 (yolov8n-seg).

### Fixed

- **Per-channel DFL quantization is now always honored** (`edgefirst-decoder`):
  the per-scale box DFL head reads the box tensor's quantization metadata each
  frame and dequantizes per-channel whenever the model is per-channel quantized,
  rather than collapsing to a single per-tensor scale (which flattened the wide
  anchor-free distance distribution — worst on yolo26, ~1.6–4.7 pp INT8 mAP
  loss). The per-tensor scalar fast path is still selected automatically for
  genuinely per-tensor (or float) tensors; per-channel kernels cover
  `i8`/`u8`/`i16`/`u16` (f32 and f16) and are allocation-free on the decode hot
  path. This supersedes the short-lived opt-in `with_dfl_per_channel` builder
  flag introduced in PR #122 — honoring per-channel quantization is never
  optional.

### Changed

- **Dependencies upgraded to latest** across the workspace. Notable major
  upgrades: `pyo3`, `pyo3-build-config`, `numpy`, and `pythonize` 0.28 → 0.29
  (in lockstep); `nalgebra` 0.34 → 0.35; `opencv` 0.98 → 0.99; `zip` 2 → 8;
  `safetensors` 0.7 → 0.8; `ctor` 0.4 → 1.0; and `turbojpeg` 0.5 → 1.4. Patch
  and minor bumps were applied to `ctor`, `libc`, `log`, `nix`, `rand`,
  `rayon`, `serde_json`, `tokio`, `uuid`, and `yuv`. Source changes were
  limited to the `ctor` 1.0 `#[ctor(unsafe)]` requirement and a `libloading`
  deref; no behavioural changes.
  - `libloading` is held at `0.8.x`: `khronos-egl` 6.0.0 (the latest release)
    depends on `libloading ^0.8` and the GL backend shares a
    `libloading::Library` handle with its `Dynamic` EGL instance, so a 0.9 bump
    would split the `Library` type across the crate boundary. To be revisited
    when `khronos-egl` ships a `libloading` 0.9 build.
  - `numpy` 0.29 is pinned to `ndarray` 0.17.2 (the workspace version) so its
    `IntoPyArray`/`ToPyArray` conversions resolve against the same `ndarray` the
    rest of the workspace uses; `lapjv` continues to use `ndarray` 0.16.

### Documentation

- **Corrected the GL serialization (`GL_MUTEX`) docs** in `README.md`,
  `BENCHMARKS.md`, and the umbrella `ARCHITECTURE.md`, which still described
  serialization as universal (the pre-2026-06 behavior). GL command
  serialization is now a per-driver policy — `Full` (global `GL_MUTEX`) only on
  Vivante `galcore` (i.MX 8M Plus) and virtualized/paravirtual GPUs, and
  `LifecycleOnly` (concurrent execution) on Mali/Panfrost, V3D, Tegra,
  llvmpipe, and real Apple GPUs. The summaries now match the canonical
  description in `crates/image/ARCHITECTURE.md § GL Concurrency Model` and the
  stale `#gl-command-serialization-gl_mutex` cross-doc anchors were repointed.

## [0.25.1] - 2026-06-17

### Fixed

- **Circular dev-dependency between `edgefirst-codec` and `edgefirst-image`**:
  the nvJPEG GPU decode benchmark (`bench_nvjpeg`) was moved from
  `edgefirst-codec`'s bench suite to a new `nvjpeg_benchmark` in
  `edgefirst-image`, where it naturally belongs (it needs `ImageProcessor` to
  allocate the CUDA-backed destination tensor, and `image` already depends on
  `codec`). This removes the dev-dep cycle that prevented `cargo publish` from
  packaging the crates without a `sed`-based workaround in the release workflow.

## [0.25.0] - 2026-06-16

### Removed

- **Dead legacy per-scale merge path** (`edgefirst-decoder`): removed the
  superseded `LogicalMerge::PerScale` schema-v2 merge arm and the now-orphaned
  `decoder/dfl.rs` module (−1187 LOC, no behaviour change). Per-scale FPN/DFL
  decoding is unaffected — it runs through the live `per_scale/` subsystem,
  which claims those schemas at build time; the `boxes` `reg_max` value is now
  sourced from `PerScalePlan`.

### Documentation

- **Tracker API documentation** (`edgefirst-tracker`): full rustdoc for the
  public tracking API (`DetectionBox`/`Tracker` traits, `TrackInfo`,
  `ByteTrack`, the Kalman motion model) plus a tracing span catalog in its
  `ARCHITECTURE.md`.
- The converged OpenGL engine (a single engine on Linux and macOS) is now
  described in `ARCHITECTURE.md`, and was revalidated on-target across Mali-G310
  (i.MX 95), V3D (RPi 5), NVIDIA Tegra Orin, and Vivante GC7000UL (i.MX 8M Plus)
  — 359 GL tests, 0 failures on each.

### Changed

- **Unified tensor backend `view()`** (`edgefirst-tensor`): the per-backend
  `view`/`subview` implementations are unified onto the `TensorTrait` contract
  (`subview` collapses five backend match arms into one), preserving the
  `BufferIdentity`-sharing invariant that GL EGLImage import reuse relies on.
- **Cached CPU convert intermediates** (`edgefirst-image`): the multi-step
  CPU convert pipeline (pre-resize format-convert and the resized-RGB
  scratch used by letterbox/resize) now reuses two `CPUProcessor`-held
  buffers across frames instead of allocating — and `alloc_zeroed`-clearing
  — a fresh full-frame buffer per call. Each consumer fully overwrites the
  region it reads, so reused (non-zeroed) contents are never observed, and
  output is unchanged. Measured on Orin Nano (interleaved A/B, NV12 1280×720
  → 640×640 letterbox): median −8% (2.7→2.5 ms) and, more importantly, the
  tail flattens (p95 3.3→2.6 ms, max 5.2→2.8 ms) by removing the per-frame
  mmap/page-fault spikes.
- **Strip-fused CPU NV→PlanarRgb conversion** (`edgefirst-image`): the
  no-resize NV12/NV16/NV24 → `PlanarRgb`/`PlanarRgba` conversion now decodes
  the YUV source into packed RGB one cache-resident row strip at a time
  (into a `CPUProcessor`-cached scratch) and NEON-deinterleaves each strip
  straight into the destination planes. The full-size packed-RGB
  intermediate no longer round-trips through DRAM and is no longer
  reallocated per frame, so the strip stays hot in L2 between the YUV decode
  and the deinterleave. Output is byte-for-byte identical to the previous
  two-pass path (NV12 4:2:0 replicates one chroma row across two luma rows,
  so strip boundaries do not change the per-row chroma pairing — verified
  across NV12/16/24, planar/planar-RGBA, and odd dimensions). Measured on
  Orin Nano (CPU backend, 1280×720, no resize): NV12→PlanarRgb a further
  −21% on top of the NEON deinterleave (≈ −46% vs the original scalar
  path). The letterbox path is unchanged (its resize step requires the
  full packed buffer).
- **NEON-accelerated CPU packed↔planar conversion and float widen**
  (`edgefirst-image`): the CPU `pack_to_planar` scatter (RGB/RGBA →
  `PlanarRgb`/`PlanarRgba` — the JPEG→NV→planar model-input path on the
  Jetson Orin CPU pipeline) now uses a single-pass NEON `vld3`/`vld4`
  deinterleave (one hardware-deinterleaving load reads the packed source
  once and splits the channels) instead of a per-plane scalar gather that
  re-read the source once per plane. The U8→F32 `/255` normalisation widen
  uses NEON `vmovl`/`vcvtq`/`vdivq` (bit-identical to the scalar form), and
  the U8→F16 widen gains a native half-precision kernel
  (`ucvtf.8h`+`fdiv.8h`) selected at runtime on FEAT_FP16 CPUs (e.g. the
  Orin's Cortex-A78AE), with a scalar fallback elsewhere (forceable via
  `EDGEFIRST_IMAGE_NO_FP16`). The deinterleave is memory-bandwidth-bound,
  so it now runs serially (the previous per-plane rayon fan-out added
  scheduling overhead without a throughput gain); the rare arbitrary
  channel-mapping path keeps its parallel fallback. Measured on Orin Nano
  (CPU backend, 1280×720 → 640×640 letterbox): NV12→PlanarRgb −25%,
  letterbox→PlanarRgb −9%, letterbox→PlanarRgb F16 −24% (F16 is now faster
  than F32 for model input). Output is unchanged for the integer/F32 paths
  and within ~1 f16 ULP for the native F16 path. NEON is baseline on
  aarch64; non-aarch64 targets keep the scalar path.
- **BREAKING — unified GL processor on macOS** (`edgefirst-image`):
  `ImageProcessor` on macOS now drives the same `GLProcessorThreaded`
  engine as Linux, with a dedicated worker thread and a private ANGLE
  context per processor on the shared Metal display. `MacosGlProcessor`
  is removed from the public API. Multiple `ImageProcessor` instances
  run GL work in parallel on macOS (the previous backend serialized all
  instances on one shared context), `ImageProcessorConfig::egl_display`
  exists on both platforms (ignored with a debug log on macOS), and
  `set_colorimetry_mode` / `set_int8_interpolation_mode` /
  `CacheStats` / `GlCacheStats` / `EglDisplayKind` are available on
  macOS. The IOSurface conversion paths run zero-copy through the
  engine (sources attach as `TEXTURE_2D`; YUYV via a portable
  `sampler2D` shader), and macOS inherits the engine's full conversion
  matrix — resize/letterbox for every format pair, rotation/flip, int8,
  masks — where the legacy backend was same-size YUYV/NV→RGBA only.
  Measured parallel scaling on Apple Silicon: NV12→RGBA zero-copy
  S(2)=1.62 / S(4)=3.16, F16 model-input path S(2)=1.52 / S(4)=3.13.

### Added

- **`cpu_preprocess_benchmark`** (`edgefirst-image`): a self-contained
  on-target benchmark for the CPU JPEG-preprocessing path (NV12/NV16/NV24
  → RGB / PlanarRgb / PlanarRgb-F32 / PlanarRgb-F16, same-size and
  letterbox), used to characterise and gate the Orin CPU pipeline. Sources
  are synthesised (no testdata), and it honours `EDGEFIRST_FORCE_BACKEND`,
  `EDGEFIRST_BENCH_ITERS`, and `EDGEFIRST_BENCH_ONLY` for `perf` profiling
  of individual cells.
- **Fused NV12/NV16/NV24 → PlanarRgb F16 GL convert** (`edgefirst-image`):
  the model-input conversion (YUV source → letterboxed planar F16
  tensor) now runs as two GL passes inside one `convert()` call on every
  platform with F16 render support — macOS IOSurface and Linux DMA-BUF
  alike (previously macOS-only via the legacy backend, CPU on Linux).
  The intermediate between the passes is a GPU-resident texture: the
  pixel path is zero-copy source → GPU → texture → GPU → zero-copy
  destination, with no host round-trip and no synchronization between
  the passes (same-context command ordering). Guarded by a
  cross-platform oracle against the CPU reference and a backend
  assertion that proves the GL engine did the work.

### Fixed

- **Virtualized GPUs get the Full GL serialization policy**
  (`edgefirst-image`): on paravirtual Metal (e.g. GitHub's macOS CI
  runners, macOS VMs) concurrent GL across per-processor contexts
  mis-renders — parallel converts produced 60–86% diverged output
  bytes against each processor's own sequential oracle. Renderers
  matching `Paravirtual`/`virtio` in `GL_RENDERER` now serialize
  per-message like Vivante (`EDGEFIRST_GL_SERIALIZE=lifecycle`
  overrides); real Apple GPUs keep full parallelism. Surfaced by the
  parallel-correctness gate once the `glReadnPixels` fix below made
  its converts genuinely GPU-executed on macOS.

- **GL readbacks on macOS used an ES 3.2-only entry point**
  (`edgefirst-image`): every heap-destination readback called
  `glReadnPixels`, which ANGLE/Metal (ES 3.0) rejects with
  `GL_INVALID_OPERATION` — the engine errored on any Mem-destination
  convert, mask draw, or PBO readback on macOS and silently fell back
  to CPU. All readbacks now use plain `glReadPixels` (core since ES
  2.0, identical semantics — the destination size is validated by
  construction), so heap-destination paths genuinely run on the GPU
  on macOS. Guarded by a new direct-engine regression test, and the
  fused-convert oracle / backend-assertion tests are strengthened so
  a GL failure can no longer hide behind the CPU fallback.

- **GL proto-mask texture lifecycle** (`edgefirst-image`): two latent bugs
  with one root cause. (1) The experimental GLES 3.1 compute-shader proto
  repack (`EDGEFIRST_PROTO_COMPUTE=1`) rendered garbage masks on every
  conformant driver — `glBindImageTexture` requires immutable-format
  textures in ES 3.1, so its `imageStore` writes never landed. (2)
  Alternating proto dtypes (int8 ↔ float) on one processor raised
  `GL_INVALID_VALUE`: the float paths re-allocated the shared proto
  texture without updating the dims gate, so the next int8 upload wrote
  into an incompatible allocation. Proto textures are now immutable
  `TexStorage3D` allocations recreated on any dims/format change, which
  also gives the f32/f16 paths the re-upload fast path they lacked (they
  re-ran `glTexImage3D` on every call) and fixes an undefined
  `texelFetch` past the array depth in the int8 two-pass dequant shader
  when `num_protos % 4 != 0`.

### Changed

- **Issue #106 closed — imx8mp GL drift reclaimed and documented**:
  `image_benchmark` regains the same-size 1080p RGBA→BGRA / RGBA→GREY
  cells as permanent drift sentinels, verified back at the v0.15.0
  numbers on imx8mp (7.7 / 7.9 ms, from 13.8 / 14.9 ms at the
  2026-06-09 drift capture). BENCHMARKS.md's GL convert, letterbox, and
  mask tables are re-collected on the convergence engine with per-table
  capture notes (imx95 YUYV→RGB 1080p halved to 5.7 ms; the mask hybrid
  path is ~3× faster than the stale v0.15.0 figures).
- **GL proto-segmentation render internals** (`edgefirst-image`): the
  per-dtype render variants collapsed into one plan-driven path selected
  by a pure, host-tested decision table (`proto_dispatch::plan_proto`).
  The int8 two-pass dequant target and FBO are now persistent and
  dims-gated instead of re-created per call, and per-detection /
  per-dispatch uniform locations are cached instead of looked up by
  string each draw. New `image.draw.gl.proto` tracing span records the
  chosen upload strategy and program. No public API change; outputs are
  unchanged (pinned by new cross-dtype, fallback, compute, churn, and
  interpolation-mode regression tests).

### Added

- **Parallel `ImageProcessor` execution on non-Vivante GPUs**
  (`edgefirst-image`): the process-global GL lock is now a per-driver
  serialization policy. On Vivante (i.MX 8M Plus) every operation still
  serializes globally (the galcore driver is not thread-safe across
  contexts); on Mali, V3D, Tegra, llvmpipe — and any platform without a
  known-bad driver — multiple `ImageProcessor` instances now genuinely
  execute GPU work in parallel, each on its own dedicated thread and GL
  context. Measured aggregate scaling for a 720p NV12→RGB letterbox:
  Mali G310 S(4)=2.05, V3D S(4)=1.16, Tegra S(4)=1.17 (Vivante flat by
  design). `EDGEFIRST_GL_SERIALIZE=full|lifecycle` overrides the policy
  (`full` also mitigates a measured Tegra context-switch collapse on
  degenerate tiny-convert multi-processor workloads). New
  `parallel_processors_benchmark` and a cross-wire-sensitive parallel
  correctness test demonstrate and pin the behavior; processor
  creation/teardown and EGLImage create/destroy remain briefly
  serialized on every platform.
- **`ColorimetryMode` (`Fast` | `Exact`) + `EDGEFIRST_COLORIMETRY`**
  (`edgefirst-image`): the colorimetry/performance trade-off is now an
  explicit knob. `ImageProcessorConfig::colorimetry` (default
  `ColorimetryMode::Fast`, issue #106 policy) or the
  `EDGEFIRST_COLORIMETRY=fast|exact` environment variable (which takes
  precedence and pins the mode for the processor's lifetime). **Behavior
  change on Vivante (i.MX 8M Plus):** under `auto`, single-plane 4-aligned
  NV12 sources now take the hardware external sampler for *every*
  colorimetry by default (~12× faster: 2.5 ms vs 29 ms at 720p; the
  driver applies its fixed BT.601-limited matrix, approximate for
  non-BT.601-limited sources). `ColorimetryMode::Exact` restores the
  previous behavior (sampler only when the driver matrix matches the
  source exactly, colorimetry-exact in-shader matrix otherwise). All other
  GPUs are unaffected — the exact in-shader path is already the fast path
  there.
- **DMABUF V4L2 hardware JPEG decode** (`edgefirst-codec`): the CAPTURE queue
  now imports DMA buffers instead of allocating MMAP buffers, so a geometry
  change costs ~1 ms of ioctls instead of a ~110 ms kernel buffer
  reallocation. Two decode targets, tried in order: zero-copy into the
  destination DMA tensor (MCU-aligned NV12/GREY), or a persistent codec-owned
  DMA scratch with copy-out (NEON YUV24→NV24 deinterleave for 4:4:4). The
  OUTPUT (coded) buffer is allocated once with headroom and survives geometry
  changes. Hardware decode requires DMA buffer allocation (dma_heap), in line
  with the HAL's DMABUF-centric design; platforms without it use the CPU
  decoder. i.MX95, COCO val 5K (~1000 distinct resolutions): decode mean
  128.7 ms → 7.0 ms, 2.5× faster than the CPU decoder; raw hardware
  throughput ~350 FPS at 720p (`probe_decode_throughput`). New `v4l2_scan`
  example flags images that decode slowly through the hardware path.
- **Batched preprocessing — `convert_deferred()` + `flush()`** (`edgefirst-image`,
  C API, Python): render `N` model inputs into row-band views of one batched
  destination as **one GPU import + one sync**. Loop
  `convert_deferred(src, &mut dst.batch(n), …)` then call `flush()` once. A
  `view()`/`batch()` destination resolves its **parent** (the new
  `Tensor::view_origin()` snapshot), so the OpenGL backend keys the destination
  EGLImage on the parent identity+geometry — every sibling tile shares a single
  import and renders to its band via `glViewport`/`glScissor` (the tile offset is
  render state, never a cache key). `convert_deferred` skips the per-tile
  `glFinish`; `flush` issues one `finish_via_fence`; the CUDA `cuda_map` path
  auto-flushes a pending batch before mapping, so device reads never see an
  in-flight render. Non-GL backends (CPU/G2D) run an eager per-tile convert and
  treat `flush` as a no-op. C API: `hal_image_processor_convert_deferred()` /
  `hal_image_processor_flush()`; Python: `ImageProcessor.convert_deferred()` /
  `.flush()`. **v1 scope:** the single-pass `Rgba`/`Bgra`/`Grey` u8/i8 DMA path;
  two-pass packed-`Rgb`, planar, non-DMA/PBO/float GL, G2D, and macOS GL decline a
  view destination and fall back to the CPU backend (correct via offset + parent
  stride). Validated on-target (rpi5/V3D, orin-nano/CUDA, i.MX95, i.MX8MP/Vivante).
- **GPU NV12/NV16/NV24 conversion on non-DMA (heap/PBO) backends**
  (`edgefirst-image`): the in-shader R8 (`ShaderR8`) path now also runs when
  DMA-BUF EGLImage import is unavailable (e.g. NVIDIA Jetson Orin) by uploading
  the combined semi-planar buffer as an R8 texture, replacing the CPU fallback.
- **`EDGEFIRST_NV_CONVERT_PATH`** (`sampler` | `shader` | `auto`,
  `edgefirst-image`): selects the NV12 GPU conversion path. `auto` (default)
  prefers the portable, colorimetry-exact in-shader `ShaderR8`, except
  BT.601-limited single-plane NV12 on Vivante (where the hardware sampler is
  ~12× faster and colorimetry-correct). `sampler`/`shader` force a path for
  benchmarking and platform bring-up.
- **`EDGEFIRST_EGL_CACHE_CAPACITY`** (`edgefirst-image`): overrides the per-cache
  EGLImage capacity (default 64) for high-cardinality varied-geometry streams.
- `nv_path_benchmark` (`edgefirst-image`): cross-platform `sampler`-vs-`shader`
  NV12/16/24 A/B benchmark (synthesized sources, no testdata required).
- `Tensor::subview()` / `TensorDyn::subview()` (`edgefirst-tensor`): zero-copy
  sub-region views that share the parent's allocation (`Mem` heap `Arc` or `Dma`
  fd) and map at a byte offset, for assembling a batch into one buffer. N views
  into one parent share the buffer (no copy) and write independently;
  disjointness of simultaneously-mapped mutable windows is the caller's contract.
  Wired through the Python bindings (`Tensor.subview()`, the `plane_offset`
  property, `set_plane_offset()` — a view exposes the full NumPy buffer-protocol
  surface via `map()`/`from_numpy()` like any tensor) and the C API
  (`hal_tensor_subview`, `hal_tensor_plane_offset`, `hal_tensor_set_plane_offset`).
- V4L2 hardware JPEG decode backend (`edgefirst-codec`, Linux, default-on
  `v4l2` feature). Capability-based probe drives any device exposing a JPEG
  decoder through the standard V4L2 mem2mem API (lead target i.MX `mxc-jpeg`),
  emitting the codec's native `NV12`/`GREY`. It is tried **before** the
  software decoder and falls back transparently when no device is present, the
  capture format is unsupported, or a per-image hardware failure occurs; a
  circuit breaker demotes a repeatedly-failing device to CPU. A persistent
  streaming session is kept across frames, and DMA-backed tensors with
  MCU(16)-aligned dimensions get a zero-copy path (the hardware decodes straight
  into the tensor's dmabuf). Env vars: `EDGEFIRST_DISABLE_V4L2=1` to force CPU,
  `EDGEFIRST_CODEC_V4L2_DEVICE=<node>` to probe a specific device.
- `Tensor::configure_image()` / `Tensor::image_with_capacity()` /
  `capacity_bytes()` / `set_logical_shape()` and `TensorDyn::configure_image()`
  (`edgefirst-tensor`): capacity-aware reconfiguration of an existing allocation
  to a decoded image's dimensions and pixel format, erroring with
  `InsufficientCapacity` when the image exceeds the allocation.
- `PixelFormat::Nv24` (semi-planar YUV 4:4:4) is now exposed in the **C** and
  **Python** bindings (`HAL_PIXEL_FORMAT_NV24` / `PixelFormat.Nv24`), reaching
  parity with the core enum. Previously a 4:4:4 JPEG decoded to the core's
  `Nv24` but the Python binding raised `unsupported pixel format: Nv24` on
  peek/decode and the C binding silently mis-reported it as `RGB`. Clients can
  now peek, decode, and convert 4:4:4 (and 4:2:2 `Nv16`) sources through both
  APIs. A C-API round-trip test now asserts every core `PixelFormat` has a
  distinct `HalPixelFormat` mapping (no silent fallback).
- EXIF orientation reporting in `ImageInfo` (`rotation_degrees`,
  `flip_horizontal`) for both JPEG and PNG, plus `peek_info()` to read it
  without decoding pixels.
- C decode API EXIF out-params: `hal_tensor_decode_image()` and
  `hal_tensor_decode_image_file()` gained `out_rotation_degrees` /
  `out_flip_horizontal` (both accept `NULL`).
- **Zero-copy CUDA tensor mapping** — `ImageProcessor::convert()` float PBO
  output is now directly consumable by CUDA/TensorRT consumers with no host
  round-trip on CUDA-capable devices (Jetson Orin-series, desktop CUDA GPUs).
  The PBO produced by the GL render path is registered with CUDA via
  `cudaGraphicsGLRegisterBuffer` on the GL worker thread; the resulting device
  pointer is valid from any thread via the per-device CUDA primary context.
  A DMA-BUF import path (`cudaImportExternalMemory(OpaqueFd)`) is also
  provided for externally allocated DMA-BUF-backed tensors.
  CUDA support is loaded at runtime via `dlopen("libcudart.so")` — no
  link-time dependency, no compile-time feature gate.
  - **Rust**: `Tensor::cuda_map() -> Option<CudaMap>`, `TensorDyn::cuda_map()`,
    `is_cuda_available() -> bool`, `Tensor::cuda()`. `CudaMap` is a scoped
    RAII guard exposing `device_ptr()` / `len()`; dropping it releases the
    PBO for the next `convert()`.
  - **C API**: `hal_is_cuda_available()`, `hal_tensor_cuda_map()`,
    `hal_tensor_cuda_device_ptr()` (size via `out_size` out-param),
    `hal_tensor_cuda_unmap()`.
  - **Python**: `edgefirst_hal.is_cuda_available()`,
    `Tensor.cuda_map() -> CudaMap | None` — a `with`-block context manager
    exposing `.device_ptr` and `.size`.
  Validated on Jetson Orin-nano (O5/O6/O8) on L4T R36.4 / CUDA 12.6 / TRT 10.3
  (numeric max\_err 0.00024 vs CPU reference) and desktop RTX 3090.
- **imx8mp coverage flush-guard** (`edgefirst_tensor::covguard`) — a
  `SIGABRT` handler compiled in under `-Cinstrument-coverage` that flushes
  the LLVM profile to disk before re-raising the signal. Prevents coverage
  loss on the i.MX 8M Plus CI lane where the Vivante EGL driver calls
  `abort()` during process shutdown.
- **F16 zero-copy preprocessing on macOS via ANGLE + RGBA16F-packed
  IOSurface.** RGBA8 input → PlanarRgb F16 output runs end-to-end on
  the GPU and writes directly into an IOSurface that ORT consumes as
  `&[f16]` over the locked base address — no CPU normalize pass, no
  HWC→CHW transpose, no copy. Validated end-to-end through the
  EdgeFirst profiler against 18 Studio sessions across YOLOv5 / YOLOv8
  / YOLO11 / YOLO26 (n / s / m sizes) on CoreML ANE and Metal GPU
  execution providers on Apple Silicon (M-series). AP50 delta vs the
  ONNX-CPU FP32 baseline is in the ±0.07 noise floor on every
  configuration; inference latency ranges from 2.9 ms (YOLOv5n on
  Metal GPU, ~340 FPS) to 19.5 ms (YOLO11m on ANE) without any CPU
  preprocessing overhead. Drives the four pinned-compute-unit
  `--provider coreml-{cpu,gpu,ane}` modes that ship in the matching
  EdgeFirst profiler release.
- `ImageProcessor::supported_render_dtypes()` introspection returning
  a `RenderDtypeSupport { f32, f16 }` struct that reports the GPU's
  `GL_EXT_color_buffer_float` and `GL_EXT_color_buffer_half_float`
  probe results. Consumers query this once at startup to decide
  whether to engage the IOSurface fast path or fall back to CPU
  staging. The `f16` flag is the operative one for the IOSurface
  render path; see the per-field doc on `RenderDtypeSupport` for the
  ANGLE-specific caveat on `f32`.
- `Tensor::<half::f16>::image(W, H, PixelFormat::PlanarRgb,
  Some(TensorMemory::Dma))` allocates an RGBA16F-packed IOSurface
  sized `(W/4, 3*H)` — four contiguous f16 planar elements packed
  per RGBA16F pixel. The contiguous byte layout matches the tensor's
  `[3, H, W]` shape exactly so ORT (or any NCHW consumer) sees the
  data with no transpose. `W % 4 == 0` is required and validated at
  allocation; non-multiples produce `InvalidShape` with the
  alignment requirement spelled out.
- `MacosGlProcessor::convert_rgba8_to_planar_float` — a one-pass
  fragment shader that resizes, normalizes, and transposes RGBA8
  IOSurface input to a PlanarRgb F16 IOSurface destination with
  full letterbox crop support (`src_rect_uv`, `dst_rect_px`,
  `pad_color` uniforms). Wired into the standard
  `ImageProcessor::convert` dispatch on
  `(Rgba, PlanarRgb, F16)`.
- `image_iosurface_layout(format, dtype)` re-export for the GL
  backend — single source of truth for the
  `(PixelFormat, DType) → (FourCC, bytes_per_element)` mapping.
- Re-export of `half::f16` from the tensor crate root so downstream
  crates can write `Tensor::<edgefirst_tensor::f16>::image(...)`
  without taking a direct `half` dependency.
- Linux GPU float preprocessing: F16 NCHW (`PlanarRgb`) and F32 NHWC
  (`Rgb`) via PBO readback, plus F16 zero-copy DMA-BUF render on
  V3D/Mali GPUs. Enables low-copy `convert()` output for HailoRT (F32)
  and TensorRT (F16) consumers.
- `gpu-probe`: F16/F32 float render-target capability probe (texture-FBO
  renderability, F16 dma-buf render, PBO readback timing).
- `gpu-probe`: `probe_nv_dmabuf` module — imports a DMA-BUF as a combined R8
  EGLImage (NV12/NV16/NV24), runs the Path B `texelFetch` shader, and reports
  whether semi-planar YUV DMA-BUF import succeeds on the platform.
- `ImageProcessor::supported_render_dtypes()` now reports real GPU
  float-render capability on Linux (previously always reported none).
- 4-axis `Colorimetry` (`space`/`transfer`/`encoding`/`range`, each `Option`)
  carried on `Tensor`/`TensorDyn` (`edgefirst-tensor`). Set automatically by the
  codec (JPEG → JFIF/BT.601-full, PNG Rgb/Rgba → sRGB+full, PNG Grey → full) and
  by `ImageProcessor::import_image` (caller supplies colorimetry from the
  producer's signalling). C surface: `hal_colorimetry` struct,
  `hal_tensor_set_colorimetry` / `hal_tensor_colorimetry`,
  `hal_colorimetry_from_v4l2`, `hal_import_image` colorimetry param. Python
  surface: `Colorimetry` class + enums, `tensor.colorimetry` property,
  `import_image(colorimetry=...)`.
- **macOS NV12/NV16/NV24 GPU conversion.** `MacosGlProcessor` now converts
  NV12/NV16/NV24 → RGBA and NV12/NV16/NV24 → PlanarRgb F16 entirely on the
  GPU via the R8 IOSurface `texelFetch` shader. Previously semi-planar sources
  fell back to the CPU YUV→RGB path on macOS. The two-pass NV* → PlanarRgb F16
  path runs under a single GL session
  (`image.convert.gl.macos.nv_to_planar` span).
- **Python `TensorMap` strided buffer protocol.** `TensorMap.__getbuffer__`
  now exposes the physical `effective_row_stride()` as the NumPy buffer's outer
  stride for image tensors with row padding (DMA / GPU tensors). Previously the
  tight logical stride was always reported, causing `np.asarray(memoryview(m))`
  to produce a sheared array for padded NV12/NV16/NV24 or RGBA tensors.

### Changed

- **Single source for the YUV↔RGB matrix/range constants** (`edgefirst-tensor`,
  `edgefirst-image`). The BT.601/709/2020 luma weights `(kr, kb)` and the
  full/limited-range luma/chroma swings are now defined once, as
  `ColorEncoding::luma_weights()` (→ `MatrixWeights`) and
  `ColorRange::scaling()` (→ `RangeScaling`) on the core colorimetry types. The
  in-shader GL coefficients (`yuv_to_rgb_coeffs`) and the hand-rolled
  fixed-point CPU YUYV encoders both derive from this source instead of carrying
  private duplicate tables, so a coefficient change is made in exactly one
  place. Output is byte-identical (verified by the existing encode goldens and a
  new absolute-value coefficient test).
- **Documented colorimetry transfer-function limitation.** The `ColorTransfer`
  (gamma / TRC) axis is stored, propagated, and round-tripped but is **not
  applied** by any conversion backend; all YUV↔RGB paths operate on the matrix
  and range only and assume the platform-native transfer curve. HDR curves
  (PQ / HLG) are therefore not tone-mapped. This is now called out on the type.
- `convert()` now honors each tensor's `Colorimetry`, resolving unknown axes at
  use-time via an SD/HD height heuristic (height ≥ 720 → BT.709, else BT.601;
  limited range when unknown) without mutating the tensor. CPU and OpenGL backends
  are fully colorimetry-correct (matrix + range). G2D applies the matrix
  (`set_bt601/709_colorspace`) but cannot express full-range or BT.2020 via
  `g2d-sys`; G2D declines those combinations and the dispatch falls back to
  GL/CPU.
- **Breaking:** `edgefirst-codec` now decodes to the image's native format only
  — JPEG → `Nv12` (4:2:0 chroma subsampling) / `Nv16` (4:2:2) / `Nv24` (4:4:4)
  or `Grey` (greyscale); PNG → `Rgb`/`Rgba`/`Grey`. The decoder configures the
  destination tensor's dimensions and format to match and never colour-converts,
  resizes, or rotates. Use `ImageProcessor::convert()` for `Rgb`/`Rgba`/`Bgra`,
  resize, and applying the reported EXIF orientation.
  JPEG decodes to `u8` only (non-`u8` destinations return `UnsupportedDtype`).
- **Breaking:** EXIF orientation is reported, never applied by the codec; the
  decoded pixels and dimensions are the source's native, unrotated values.
- **Breaking:** the C and Python decode APIs drop the output-`format`
  parameter; the decode configures the tensor to the native format, which the
  caller inspects (e.g. `hal_tensor_pixel_format()`) and converts as needed.
- **(Potentially breaking)** `Tensor::<T>::image()` is now bounded
  `T: 'static` so the runtime `DType` can be derived from `T` via the
  new internal `dtype_of::<T>()` helper (`TypeId`-based, hence the
  `'static` requirement). Every numeric type HAL ships, and every
  primitive numeric type, already satisfies `'static`, so in-tree and
  typical external callers are unaffected. The bound does, however,
  exclude any user-defined element type that borrows non-`'static`
  references even while satisfying `Num + Clone + Debug + Send +
  Sync` — such a type would no longer compile through `image()`. We
  judge this combination to be vanishingly rare for pixel element
  types, but it is a real API constraint, not a no-op.
- `Tensor::<T>::image(.., Some(TensorMemory::Dma))` now **rejects**
  combinations whose natural row pitch isn't 64-byte aligned with a
  clear `InvalidArgument` error that names the alignment requirement
  and suggests the next-aligned width. The previous behaviour
  silently fell through to a generic `L008` byte-bag IOSurface that
  any GL importer later rejected with the opaque `EGL_BAD_ATTRIBUTE`
  — a debugging poison-trap that surfaced during the profiler
  IOSurface bring-up. `memory=None` (auto-select) keeps the
  graceful SHM/Mem fallback; only **explicit** `Dma` requests fail
  loudly.
- `IoSurfaceTensor::new_image` takes a `dtype: DType` argument and
  routes planar F16 destinations through the RGBA16F-packed geometry
  (`width/4 × channels*height`). Internal change — public callers go
  through `Tensor::<T>::image()` which threads the dtype
  automatically.
- `PbufferCacheKey` in the macOS GL backend now includes a
  `dtype_disc` field so a tensor handed to the processor as
  `Tensor<u8>` and the same surface seen later as
  `Tensor<half::f16>` no longer alias under the previous
  `(id, format)` key.
- `eglCreatePbufferFromClientBuffer` failure now reports the full
  EGL attribute set (FourCC, internal format, GL type,
  bytes-per-element, surface dimensions) alongside the raw EGL
  error code. The opaque `EGL_BAD_ATTRIBUTE` message that surfaced
  during bring-up gave no path to the actual root cause; the
  enriched message names every input that the kernel rejected.
- **Tracing span rename** — the Vivante two-pass span pair
  `image.convert.gl.nv12_to_planar.{pass1_rgba,pass2_deinterleave}` is renamed
  to `image.convert.gl.nv_to_planar.{pass1_rgba,pass2_deinterleave}` to reflect
  that the two-pass workaround now covers NV12/NV16/NV24, not just NV12. Saved
  Perfetto queries targeting the old names will need updating.

### Removed

- **Breaking:** `DecodeOptions` and the `opts` parameter on all
  decode/load/peek APIs.
- **Breaking:** the `edgefirst-image` `load_image()` free function. Decode via
  the re-exported `codec::{ImageDecoder, ImageLoad}` into a pre-allocated tensor
  instead.
- The in-codec YCbCr→RGB/RGBA/BGRA colour kernels, chroma-upsample kernels, and
  SIMD type-conversion path (these moved to `ImageProcessor::convert()`); the
  JPEG CPU path now writes native `NV12`/`NV16`/`NV24`/`GREY` directly.
- **Breaking (internal types):** the per-memory backing types
  `MemTensor`/`MemMap`, `DmaTensor`/`DmaMap`, `ShmTensor`/`ShmMap`, and
  `IoSurfaceTensor`/`IoSurfaceMap` are no longer re-exported from
  `edgefirst-tensor` — they are implementation details. Allocate `Tensor<T>` /
  `TensorDyn` and `map()` them instead. The PBO extension point
  (`PboTensor`/`PboMap`/`PboMapping`/`PboOps`) and `image_iosurface_layout`
  remain public.

### Fixed

- **V4L2: JPEGs with embedded-thumbnail metadata no longer wedge `mxc-jpeg`**
  (`edgefirst-codec`). The i.MX bitstream parser does not length-skip APPn
  segments, so an APP13 (Photoshop IRB) carrying a nested thumbnail JPEG
  stalled the hardware until the 2 s decode timeout (deterministic on COCO val
  `000000122046.jpg`). Metadata segments — except JFIF APP0 and Adobe APP14 —
  are now stripped while staging the bitstream into the OUTPUT buffer.

- **macOS YUYV→RGBA now honors per-tensor colorimetry** (`edgefirst-image`).
  The macOS ANGLE YUYV shader baked BT.601 full-range coefficients into GLSL;
  it now derives its YUV→RGB matrix + range from the source tensor's resolved
  colorimetry via six uniforms, like the NV path. An untagged 720p source
  resolves to BT.709 limited, raising camera-fixture similarity from 0.9733 to
  0.9973 on ANGLE. The relaxed `feature/colorimetry WIP` test tolerances are
  re-justified against measured data (CPU/GL/macOS tightened; G2D reclassified
  as a structural fixed-point bound, not a WIP delta), and new BT.2020 (CPU) and
  BT.601-vs-BT.709 (Python) pixel-difference tests guard the per-source matrix.

### Changed

- **GL backend portability refactor** (`edgefirst-image`, internal). Decoupled
  the shader/format code from `gbm` by taking `DrmFourcc` from the portable
  `drm-fourcc` crate — `gbm` is now referenced only by the GBM EGL-display
  backend (`gl/context.rs`) and two error variants. Unified the Linux and macOS
  NV12/16/24→RGBA shaders onto one divide-free body in the new portable
  `gl::shaders_common` (faster-or-neutral on Apple ANGLE; the divide-free form
  avoids per-fragment integer modulo of a variable divisor), guarded by a
  byte-identity golden test that runs on every platform. Added portable
  `gl::core` (shared `float_crop_uniforms`) and `gl::fourcc`, and removed the
  macOS-only `IoSurfaceF16Nchw` variant from the shared float-path enum. No
  user-visible behavior change beyond the YUYV fix above.

- **Heap (`Mem`) tensor allocation no longer eagerly memsets every element**
  (`edgefirst-tensor`). `MemBacking::zeroed` had regressed to
  `(0..n).map(UnsafeCell::new).collect()`, which allocates uninitialised then
  writes every element — committing every page up front. It now allocates via
  `alloc_zeroed` (calloc) when `T::zero()` is the all-zeros bit pattern (every
  primitive numeric type), so the kernel returns lazily-zeroed pages. This backs
  every `Tensor::image(.., Mem)` and the per-call image intermediates the CPU
  converter allocates, restoring the pre-regression allocation latency.
- **CPU packed-YUV → GREY ignored the source row stride** (`edgefirst-image`).
  `Yuyv`/`Vyuy` → `Grey` chunked the flat mapped buffer with a fixed 16-byte
  stride, so a padded source (DMA-BUF, V4L2 hardware decode, or pitch-aligned
  `create_image`) read luma from per-row padding and produced misaligned/garbage
  output. Both paths now iterate rows honouring `effective_row_stride`, matching
  the other `*_to_grey` converters.
- **CPU planar → packed read-back ignored stride** (`edgefirst-image`).
  `PlanarRgb`/`PlanarRgba` → `Rgb`/`Rgba` derived plane boundaries from
  `mapped_len / channels` and walked each plane as if tightly packed, corrupting
  output for strided/padded planar sources. The four converters now share a
  single stride-aware `planar_to_packed` helper that derives plane offsets from
  `height × row_stride` and reads each row at its true offset.
- **CPU NV24 → GREY truncated multiplane sources** (`edgefirst-image`).
  `convert_nv24_to_grey` computed the luma height as `shape[0] / 3` before the
  multiplane check, so a true-multiplane NV24 tensor (separate luma/chroma
  allocations) produced only the top third of its rows. The height is now
  resolved inside the multiplane branch, matching `convert_nv24_to_rgb`.
- **CUDA external-memory handle drop called `cudaFree` on a mapped pointer**
  (`edgefirst-tensor`). `CudaHandle::Drop` for an imported DMA-BUF (`ExternalMem`)
  called `cudaFree` on the pointer returned by `cudaExternalMemoryGetMappedBuffer`
  before destroying the external-memory object. CUDA frees that buffer together
  with the external-memory object, so the extra `cudaFree` is disallowed and can
  corrupt driver bookkeeping / double-free. Drop now only calls
  `cudaDestroyExternalMemory`.
- **GPU EGLImage source cache stale-geometry read (recycled DMA-BUF pools).**
  The OpenGL source EGLImage cache keyed only on buffer identity + plane offset.
  A pooled DMA-BUF tensor reconfigured between converts (`configure_image`, e.g.
  a decode pool reused at a new width/format/stride per frame) reused the cached
  EGLImage imported at the *previous* geometry, so the GPU sampled at the wrong
  pitch — producing wrong/garbage output (deterministic single-threaded,
  nondeterministic under parallel decode). The cache key now carries
  `width`/`height`/`row_stride`/`format`, so a content/geometry change is a
  distinct entry. Constant-geometry reuse still hits the cache (no perf change).
- **GPU NV16/NV24 zero-copy convert on Linux/embedded GLES.** NV16 (4:2:2) and
  NV24 (4:4:4) DMA-BUF sources previously had no GPU path and silently fell back
  to the CPU YUV→RGB converter (the dominant cost in preprocessing on embedded
  GPUs). They now convert on the GPU zero-copy via "Path B": the combined
  semi-planar buffer is imported as a single-plane R8 EGLImage and a hand-written
  `texelFetch` shader (core GL ES 3.0, no `GL_OES_EGL_image_external` extension)
  does the YUV→RGB. The shader uses direct 2D addressing (no per-pixel integer
  divide/modulo), which is essential on Vivante (≈3.3× over the naive form).
  NV12 continues to use the proven Path A (`samplerExternalOES` hardware-YUV),
  because `samplerExternalOES` does not correctly sample 4:2:2/4:4:4 on the
  embedded drivers. The output dtype is target-appropriate (u8/i8 RGB for the
  quantized NPU targets, F16 PlanarRgb on Tegra/macOS). Validated on Vivante
  GC7000UL, Mali-G310, V3D, and Tegra. BT.601 full-range (interim colorimetry).
- PBO-backed tensors now implement a capacity-based `set_logical_shape` (and
  `capacity_bytes`), matching `Mem`/`Shm`/`DMA`/`IOSurface`. Previously PBO fell
  back to the strict-`reshape` default (exact element match), so an oversized
  reusable pool could not be `configure_image`d to a smaller image. This broke
  the native-chroma decode pool on PBO-backed hosts (e.g. Linux PCs / Jetson
  without `/dev/dma_heap`), where reconfiguring the `3·H` GREY pool to a smaller
  `NV12`/`NV16`/`NV24` shape failed with a `ShapeMismatch`. DMA-backed pools were
  unaffected.
- GPU and heap sub-region views (`view()`/`batch()`) render to their windows
  without aliasing. The OpenGL EGLImage import keys on the view's **parent**
  identity+geometry, so all sibling views of one DMA-BUF share a single import and
  each renders to its sub-rect via `glViewport`/`glScissor` — the tile offset is
  render state, not part of the cache key — which is what enables one-import
  batched render-to-DMA-BUF (see `convert_deferred`/`flush` above). Heap (`Mem`)
  tensors map correctly at non-zero offsets, and the shared backing uses
  interior-mutable cells so disjoint sub-views carry correct write provenance.
- Odd-height NV12 from the V4L2 hardware JPEG decoder no longer drops its last
  chroma row (the MMAP copy used `final_h / 2`; now `ceil(final_h / 2)`).
- **NV12 odd-dimension support.** The JPEG decoder previously rejected any
  colour JPEG whose width *or* height was odd with `NV12 requires even
  dimensions`, breaking common photo/COCO images (e.g. 640×483, 375×500).
  `PixelFormat::Nv12` now handles odd dimensions:
  - **Odd height** is represented directly: the combined-plane shape is
    `H + ceil(H/2)` rows (luma + chroma), which equals the classic `3H/2` for
    even heights and stays exact for odd ones (e.g. 483 → 725 rows).
  - **Odd width** rounds the buffer width up to even (a chroma-interleaving
    requirement — one `(U, V)` pair per two luma columns has no whole-byte form
    at odd width). The true odd width is reported by the decoder in `ImageInfo`
    and trimmed by a `convert()` crop; `width()` reports the even buffer width.
    This matches the standard even-width NV12 representation used by V4L2,
    cameras, and most codecs, and avoids a row stride (strided NV12 buffers
    cannot be CPU-mapped on non-Linux platforms).

  The contiguous NV12 `convert()` CPU kernels (`Nv12`→`Rgb`/`Rgba`/`Grey`) are
  now stride- and logical-height-aware, so externally-allocated padded NV12
  buffers convert correctly too.

- **Strided CPU mapping for Mem/Shm/IOSurface tensors.** `Tensor::map()`
  previously rejected any strided tensor on non-Linux with "CPU mapping of
  strided tensors is not supported on this platform (DMA backing is
  Linux-only)". That was an unimplemented path, not a platform limit. `map()`
  now exposes the full row-padded buffer for row-stride iteration across every
  HAL-owned storage, mirroring the self-allocated Linux DMA path:
  - **Mem / Shm** (all platforms): validates `row_stride × rows` against the
    allocation capacity.
  - **IOSurface** (macOS): plumbs `IOSurfaceGetBytesPerRow`; the
    `IOSurfaceLock` already yields the surface base address, so the strided
    view is genuinely zero-copy (no staging buffer). Image-formatted surfaces
    carry their 64-aligned `bytes_per_row` as the tensor's row stride, and
    `Tensor::image()` now allocates a **padded zero-copy IOSurface** for packed
    formats whose width isn't 64-aligned (RGBA/BGRA/YUYV and packed F16) instead
    of falling back to SHM — GL imports via the surface pitch and the CPU maps
    via the strided path. Formats without an IOSurface FourCC (Rgb/Grey u8) and
    the flat-consumed planar-F16 packing still require an aligned pitch.

  Imported DMA-BUFs (external allocator layout) and PBO storages remain
  GPU-path only.

- **Linux reports real capability.** `ImageProcessor::supported_render_dtypes()`
  returns the GPU's actual `GL_EXT_color_buffer_half_float` /
  `GL_EXT_color_buffer_float` probe results on Linux. Vivante GC7000UL
  always returns `{ f16: false, f32: false }` (float readback 170–320 ms —
  disabled); V3D/Mali and Tegra report the extensions they expose.
  `convert()` to F16/F32 destinations never errors — it falls back to CPU
  when the GPU float path is unavailable.
- **No F32 IOSurface path (macOS).** ANGLE's
  `EGL_ANGLE_iosurface_client_buffer` extension specifies exactly
  one float `(type, internal_format)` pair —
  `(GL_HALF_FLOAT, GL_RGBA)` = RGBA16F. Every `(GL_FLOAT, *)`
  combination is rejected with `EGL_BAD_ATTRIBUTE` even when
  `GL_EXT_color_buffer_float` is present. `image_iosurface_layout`
  therefore returns `None` for any F32 combination; callers that
  request F32 IOSurface allocation get an explicit `NotImplemented`
  error and fall back to SHM/Mem + CPU staging.
- **F32 DMA-BUF not supported (all platforms).** No 32-bit-float DRM
  fourcc exists; `create_image(memory: Some(Dma), dtype: F32)` returns
  `NotSupported`. F32 uses PBO transfer instead.
- **PlanarRgb only on the convert dispatch.** The RGBA16F-packed
  fragment shader and viewport are sized for 3 channel planes.
  `MacosGlProcessor::supports()` and the convert dispatch currently
  reject `(Rgba, PlanarRgba)` to avoid mis-rendering the alpha plane.
- **CPU float fallback is always present.** When the GL and G2D backends
  cannot handle a float destination (unsupported combo, rotation set, or
  unavailable hardware), `ImageProcessor::convert()` falls back to CPU
  for any pixel-format pair. Resize is performed at u8 precision before
  widening to F16/F32; normalization is `[0, 1]`.

### Fixed

- **ModelPack segmentation decoder rejected valid models** (DE-2651, DE-2628):
  `Decoder` construction failed with `InvalidConfig("Segmentation dshape missing
  required dimension NumClasses")` — and, when the segmentation output was
  consequently dropped, `InvalidConfig("Invalid ModelPack model outputs")` — for
  ModelPack models whose segmentation `dshape` tagged the canonical NHWC channel
  axis with something other than `num_classes` (e.g. `num_protos`, the cloud
  validator's shape-inference fallback for `.keras` exports). `verify_modelpack_seg`
  now requires only the spatial dshape axes by name and infers the class count
  from the canonical NHWC channel axis (`shape[3]`) when `num_classes` is absent,
  preferring an explicit `num_classes` tag when present. Structural dshape
  integrity remains enforced by `validate_output_layout`. (Back-ported to the
  0.22.x line as 0.22.2.)
- **Unknown dshape axis names no longer fail metadata parsing** (DE-2651):
  `DimName` gained a catch-all `Unknown` variant, so an unrecognised axis name
  (e.g. older ModelPack exports tagging the input dshape channel axis
  `channels`) is preserved as `Unknown` — keeping the dshape length aligned with
  the shape and sorting the axis to the canonical tail — instead of rejecting the
  entire decoder build.

## [0.24.2] - 2026-05-28

### Fixed

- GL overlay channel-permuted background on i.MX targets:
  `GLProcessorST::draw_camera_texture_to_rgb_planar` and its `_2d`
  intermediate variant set `GL_TEXTURE_SWIZZLE_R` to `GL_RED`,
  `GL_GREEN`, `GL_BLUE` across three loop iterations so the single-
  channel R8 output of each pass picks up the matching source
  component, but returned with the swizzle parked at `GL_BLUE` (the
  last iteration's value). On NXP Vivante GC7000 and Mali Valhall
  drivers — both of which honour `GL_TEXTURE_SWIZZLE_*` on
  `GL_TEXTURE_EXTERNAL_OES` despite the GLES spec leaving it
  undefined — the residual swizzle persisted into the next sampler
  read of the long-lived `camera_eglimage_texture`, including the
  bg blit inside `draw_decoded_masks`. Every overlay pixel landed
  with `canvas.R := src.B` while G/B/A stayed correct, producing
  the characteristic green-on-warm / magenta-on-cool tint on the
  overlay background in the saved JPEG. Mesa ignored the swizzle on
  external textures, so the CI golden image
  (`testdata/output_render_gl.jpg`) was clean and the unit test
  using `giraffe.jpg` did not surface the bug.

  Both paths now restore `GL_TEXTURE_SWIZZLE_R` to `GL_RED` before
  returning, keeping the texture's per-channel swizzle at the GLES
  identity. `TEXTURE_SWIZZLE_G/B/A` are not touched inside either
  function, so a single `glTexParameteri` call per path is enough
  to restore identity. Verified end-to-end through the
  `ara2-rs` `yolov8` example on `imx8mp-frdm` (Vivante GC7000Lite)
  and `imx95-frdm` (Mali Valhall): both produced the expected
  natural-colour overlay with clean green bounding boxes after the
  fix, and both reproduced the `canvas.R := src.B` corruption
  without it.

## [0.24.1] - 2026-05-26

### Fixed

- GStreamer bridge double-normalized detections: `Decoder::normalized_boxes()`
  returned `Some(false)` ("pixel-space") even for paths that had already
  divided bbox channels by `(W, H)` via `yolo::maybe_normalize_boxes_in_place`,
  causing callers reading `Some(false)` to divide a second time and
  collapse detections to ~0.

  **Root cause.** Before this release, `maybe_normalize_boxes_in_place`
  was absent from the tracker entry points (`decode_tracked`,
  `decode_tracked_proto`) and from the proto entry points for the
  seg/mask/proto model families. The helper was also missing entirely
  from `YoloSplitSegDet` and `YoloSegDet2Way` paths. The accessor had
  no way to report the actual post-decode coordinate space.

  **Implementation fix.** `maybe_normalize_boxes_in_place` is now called
  uniformly across every entry point for four paths:

  1. **Per-scale decoders** (schema-v2 per-scale layout, DFL/LTRB
     dist2bbox path): unchanged from 0.24.0; already normalized
     uniformly.
  2. **`ModelType::YoloSegDet`**: helper added to
     `process_tracked_yolo_segmentation!` and
     `process_tracked_yolo_segdet_float`.
  3. **`ModelType::YoloSplitSegDet`**: helper added to
     `process_tracked_yolo_segmentation_split!` and
     `process_tracked_yolo_segdet_split_float`; `_proto` variants
     updated; `impl_yolo_split_segdet_float_proto` signature extended
     to accept `normalized` and `input_dims`.
  4. **`ModelType::YoloSegDet2Way`**: helper added to
     `process_tracked_yolo_segmentation_2way!` and the inline
     tracked-2way float helpers; `_proto` variants updated.

  Total new call sites: 8 (7 in `postprocess.rs`, 1 in `yolo.rs`).

  **Accessor fix.** `Decoder::normalized_boxes()` now reports the
  post-decode coordinate space for all four paths. The
  `legacy_path_normalizes_uniformly()` predicate was extended to cover
  `YoloSegDet`, `YoloSplitSegDet`, and `YoloSegDet2Way` (previously
  only `YoloSegDet`). When the schema declares `normalized: false` and
  `input_dims` is a valid non-zero pair, the accessor returns
  `Some(true)` rather than the raw `Some(false)`.

  **Intentional raw-flag paths.** Detection-only (`YoloDet`,
  `YoloSplitDet`), end-to-end YOLO (`YoloEndToEnd*`), `ModelPack*`, and
  the schema-v2 merge program return the raw schema annotation unchanged.
  These paths have distinct coordinate conventions or lack the protobox
  safety-net coupling. Callers receiving `Some(false)` from these model
  types must call `input_dims()` and divide themselves.

  Callers must not re-normalize when the accessor reports `Some(true)`.

## [0.24.0] - 2026-05-25

### Added

- `hal_tensor_set_quantization(tensor, scale, zero_point)` — C API to
  attach per-tensor affine quantization metadata to an integer tensor.
  Required when wrapping framework buffers (e.g. NNStreamer `GstMemory`
  outputs) that carry no quant of their own before feeding them to a
  schema-driven `hal_decoder_decode_proto()` call. The C boundary
  actively validates inputs that the Rust `Quantization::per_tensor`
  constructor does not: `scale` must be finite and strictly positive
  (NaN, ±∞, zero, negative all reject with `EINVAL`); `zero_point`
  must fit the tensor's integer dtype range (e.g. `0..=255` for `u8`,
  `-128..=127` for `i8`); float tensors reject with `EINVAL`.

### Changed

- **C decoder errno mapping rewritten.** `hal_decoder_decode`,
  `hal_decoder_decode_proto`, and `hal_decoder_decode_tracked`
  previously collapsed every `DecoderError` variant to `EIO`, masking
  caller-side preconditions as "internal" faults. A new
  `errno_for_decoder_error()` mapper now splits the variants:
  - **`EINVAL` (caller-side input is malformed or incomplete)** —
    `InvalidShape`, `InvalidConfig`, `NoConfig`, `DtypeMismatch`,
    `QuantMissing`, `Yaml`, `Json`, `NotSupported`, `NDArrayShape`.
  - **`EIO` (internal/library fault the caller cannot fix)** —
    `Internal`, `KernelDispatchUnreachable`, `ForcedKernelUnavailable`.

  In particular, **missing per-tensor quantization on integer decoder
  inputs now surfaces as `EINVAL` instead of `EIO`**, so operators
  triaging GStreamer / NNStreamer pipelines can read the upstream
  wiring bug directly rather than as a hardware/library failure. The
  full `DecoderError` variant is still logged via `log::error!` for
  diagnostics.

- Doxygen `@par Errors` blocks on the three decoder entry points
  reworded to describe the new caller-vs-internal split.

## [0.23.2] - 2026-05-21

### Changed

- **Tracing span rename — observable surface, not API.** All
  `tracing::trace_span!` call sites across the workspace adopt a uniform
  `<crate>.<function>[.<operation>[.<sub-operation>]]` naming convention
  (snake_case, dotted). The `<function>` component is the public user-facing
  function the trace was rooted at (`decoder.decode`, `image.convert`,
  `codec.decode_jpeg`, …); inner spans nest under it. Shared internal
  building blocks reached from multiple top-level functions
  (`decoder.per_scale_run`, `decoder.nms_get_boxes`) omit the function prefix
  because a single source location can only carry one static name — the
  parent span in the recorded trace identifies the caller. New spans should
  follow the rough guideline of >500 µs on Cortex-A53 to justify the
  instrumentation.

  Span names appear as labels in Perfetto / Chrome traces; any saved query,
  dashboard, or filter that targets the old names will need updating. See
  the per-crate ARCHITECTURE.md "Tracing Spans" sections for the
  authoritative mapping.

  Notable replacements (full list in the per-crate docs):

  | Old name (collision) | New name |
  |---|---|
  | `decode` (4 YOLO entry points + 2 segdet inner kernels) | `decoder.decode.yolo_{quant,float}_{flat,split}` and `decoder.nms_get_boxes` |
  | `score_filter` / `top_k` / `nms` / `box_dequant` | `decoder.nms_get_boxes.{score_filter,top_k,suppress,dequant_boxes}` |
  | `process_masks` | `decoder.decode.process_masks` |
  | `extract_proto` | `decoder.decode_proto.extract_proto_data` |
  | `per_scale_decode` and `box` / `score` / `mc` | `decoder.per_scale_run` and `decoder.per_scale_run.level.{boxes,scores,mask_coefs}` |
  | `per_scale_bridge::*` | `decoder.{decode.per_scale_to_masks,decode_proto.per_scale_to_proto_data,per_scale_run.widen_f32}` |
  | `Decoder::decode` / `Decoder::decode_proto` | `decoder.{decode,decode_proto}` |
  | `image_convert` / `draw_masks` | `image.{convert,draw_decoded_masks}` |
  | `g2d_convert` / `gl_convert` | `image.convert.{g2d,gl}` |
  | `gl_pass1_to_rgba` / `gl_pass2_pack_rgb` / `gl_pass2_to_planar` | `image.convert.gl.{pack_rgb.pass1_rgba,pack_rgb.pass2_pack,nv12_to_planar.pass1_rgba,nv12_to_planar.pass2_deinterleave}` |
  | `cpu_format_convert` / `cpu_resize` | `image.convert.cpu.{format_convert,resize_flip_rotate}` |
  | `materialize_masks` / `mask_i8_fastpath` / `mask_i16_i8_fastpath` | `image.materialize_masks` and `image.materialize_masks.{kernel_i8,kernel_i16xi8,kernel_i8_scaled,kernel_i16xi8_scaled}` |
  | `tracker_update` / `predict` / `match_*` | `tracker.update` and `tracker.update.{predict,match_high_conf,match_low_conf}` |
  | `tensor_alloc` / `tensor_map` | `tensor.{alloc,map}` |
  | `py_*` | `python.*` |

### Added

- Tracing spans in the `edgefirst-codec` crate (previously had none):
  `codec.decode_jpeg`, `codec.decode_png`, plus inner spans
  `codec.decode_jpeg.{parse_markers,mcu_loop,apply_exif,type_convert}` and
  `codec.decode_png.zune_decode`. The JPEG marker-parse, MCU decode loop,
  and EXIF rotation phases are now individually visible in Perfetto.
- `tracing` workspace dependency added to `edgefirst-codec`.
- "Tracing Spans" sections in `crates/decoder/ARCHITECTURE.md`,
  `crates/image/ARCHITECTURE.md`, and `crates/codec/ARCHITECTURE.md` —
  authoritative span tree + per-span operation description, satisfying the
  cross-reference promise made in `README.md#performance-tracing`.

## [0.23.1] - 2026-05-19

### Fixed

- GL texture sampling now applies a half-texel inset to `src_rect` texture
  coordinates, preventing `GL_LINEAR` bilinear interpolation from bleeding
  into padding pixels when decoding into reused strided buffers via
  `load_image`. All non-DMA upload paths (`draw_src_texture`,
  `draw_src_texture_from_pbo`) and the EGLImage path now also set
  `GL_CLAMP_TO_EDGE` as secondary defense.

## [0.23.0] - 2026-05-17

### Added

- `edgefirst_codec::peek_info()` — parse JPEG/PNG headers and return image
  dimensions/format without decoding pixels. Used to allocate a tensor sized
  to the image before calling `decode_into`/`load_image`. Returns
  post-rotation dimensions when `apply_exif=true` and the image carries a
  90°/270° orientation tag.
- Python `Tensor.peek_image_info(data)` and `Tensor.peek_image_info_file(path)`
  staticmethods, mirroring the Rust `peek_info` API.
- EXIF orientation handling for PNG images on the u8 decode path (uses the
  `eXIf` chunk surfaced by zune-png and the shared `apply_exif_u8` helper).
- `Error::Codec(CodecError)` variant on `edgefirst_image::Error` with a
  `From<CodecError>` conversion.
- `CodecError::Unsupported(UnsupportedFeature)` variant + `UnsupportedFeature`
  enum exposing typed variants for features the codec doesn't implement:
  `ProgressiveJpeg`, `ArithmeticCodedJpeg`, `LosslessJpeg`,
  `HierarchicalJpeg`, `JpegPrecision { bits }`, `JpegComponentCount`,
  `JpegChromaSubsampling`. Callers can pattern-match instead of grepping
  error strings.
- SOF marker recognition for all JPEG variants (SOF1/3/5/6/7/9/10/11/13/14/15)
  — previously these fell through to the "unknown marker" path and were
  silently skipped; now they return a precise `Unsupported(...)` error.
- JPEG chroma subsampling sanity check: rejects images whose chroma rate
  exceeds luma (a division-by-zero hazard in the chroma upsampler / NV12
  writer with adversarial input).
- NV12 output with odd width or odd height is now rejected up front
  (`CodecError::InvalidData(...)`). The NV12 chroma plane is defined
  only for even dimensions; the prior path silently truncated the
  right/bottom chroma column.
- Scalar↔SIMD parity tests for all 8 JPEG SIMD kernels (IDCT
  NEON/SSE2/SSE4.1, color NEON/SSE2/SSSE3, chroma upsample NEON/SSE2).
  26 inline tests with deterministic synthetic inputs and ±1 LSB
  tolerance, gated on the right `target_arch` + runtime feature
  detection. Catches arithmetic divergence that end-to-end image tests
  (which tolerate ±12 LSB) silently masked.
- Codec integration tests for typed `Unsupported(ProgressiveJpeg)`,
  odd-width NV12 rejection, and partial-MCU bottom-edge correctness.
- EXIF orientation fixtures (`testdata/zidane_exif_<N>.{jpg,png}` for
  N=1..=8) generated by `scripts/generate_exif_fixtures.py`. All 8 JPEG
  variants share identical scan data and all 8 PNG variants share
  identical IDAT data — only the EXIF/eXIf orientation tag differs.
- `crates/codec/tests/exif_orientations.rs`: 22 end-to-end tests
  covering both JPEG and PNG paths. Each orientation is checked against
  an in-test oracle (explicit per-pixel `(nx, ny)` mapping) with SAD=0
  required, plus `apply_false`-invariance and `peek_info` dim-swap
  assertions for the 90°/270° cases.
- `bench_exif_overhead` group in `codec_benchmark` measuring decode time
  for all 8 orientations × {apply_false, apply_true} × {JPEG, PNG} on
  every supported target. Results for PC + imx8mp-frdm + imx95-frdm +
  rpi5-hailo + orin-nano are tabulated in `BENCHMARKS.md` under
  "EXIF Orientation Overhead".
- GL PBO regression tests (`test_gl_convert_any_to_pbo_no_deadlock`,
  `test_gl_convert_pbo_to_pbo_no_deadlock`) — explicit liveness coverage
  for the deadlock fixed in commit c494fae.
- `codec` rows added to the root `ARCHITECTURE.md` and `TESTING.md`
  per-crate index tables.
- `crates/codec/README.md` "Decoder Limitations" section with a complete
  table of unsupported JPEG/PNG features, each mapped to the typed
  `CodecError::Unsupported(...)` variant that the rejection carries.
- `crates/codec/ARCHITECTURE.md` "Supported Source Features" section
  cross-referencing the limitations table and stating the codec's
  contract ("accept this strict subset; reject everything else with a
  precise typed error").

### Changed

- **EXIF rotation in the codec u8 fast path is now correct on rotated
  destination tensors.** Previously the decoder wrote native-dimension rows
  into a post-rotation-sized tensor with the post-rotation stride, causing
  silent row overlap. The decode now lands in a native-stride scratch buffer,
  is rotated in place, then stride-copied into the destination — including
  pitch-padded DMA tensors.
- `edgefirst_codec::exif::read_exif_orientation()` now strips the JPEG APP1
  `"Exif\0\0"` identifier before handing the TIFF block to kamadak-exif. The
  prior parse silently returned "no rotation" for every real-world JPEG.
- Color JPEGs can now decode to `PixelFormat::Grey` (Y-plane copy, chroma
  ignored). Previously the codec returned `UnsupportedFormat(Grey)` for
  multi-component input.
- EXIF helpers (`read_exif_orientation`, `apply_exif_u8`) moved from the
  JPEG submodule into a shared `crate::exif` module so JPEG and PNG paths
  share one implementation. `apply_exif_u8` parameter renamed `channels` →
  `bytes_per_pixel` to reflect that the routine is byte-width agnostic.

### Removed

- **Breaking change.** Removed the legacy `edgefirst_image::load_image`,
  `load_jpeg`, and `load_png` functions, along with the C
  `hal_tensor_load_image`, `hal_tensor_load_image_file`, `hal_tensor_load_jpeg`,
  `hal_tensor_load_png` symbols and the Python `Tensor.load`,
  `Tensor.load_from_bytes` staticmethods. Decode now goes through the
  `edgefirst_codec` API: `peek_info` → allocate tensor → `decode_into` /
  `Tensor.decode_image`. This makes per-frame allocations explicit and lets
  the decoder write directly into pitch-padded DMA tensors.
- `zune-jpeg` is no longer a runtime dependency of `edgefirst-image`; it is
  retained only as a `[dev-dependencies]` entry in `edgefirst-codec` for
  oracle parity tests/benchmarks.
- `zune-png` is no longer a direct dependency of `edgefirst-image`
  (`edgefirst-codec` continues to depend on it for PNG decoding).
- Removed unused `edgefirst-image` internal helpers `rotate_flip_to_dyn`,
  `copy_packed_to_padded_dma`, and `read_exif_orientation` (their only
  callers were the now-removed `load_image` family).
- Removed `Error::JpegDecoding(zune_jpeg::errors::DecodeErrors)` and
  `Error::PngDecoding(zune_png::error::PngDecodeErrors)` variants on
  `edgefirst_image::Error`; codec errors now surface via `Error::Codec`.
- `DecodeOptions::scale_denom` and `DecodeOptions::with_scale()`. The field
  was declared and documented but never read by any decode path — calling
  `with_scale(2)` silently produced a full-resolution decode. Removed
  rather than leave a public-API trap.

### Fixed

- Codec EXIF orientation parsing now actually fires on real-world JPEGs (it
  was a silent no-op for every JPEG whose APP1 segment carried the standard
  `"Exif\0\0"` prefix).
- NV12 odd-dimension safety: NV12 requires even width and height by definition
  (one Cb/Cr pair per 2×2 luma block). Previously `chroma_w = img_w / 2`
  silently truncated the right-most chroma column on odd-width images,
  producing a magenta/green edge artefact. The decoder now rejects odd
  NV12 dimensions up front with `InvalidData("NV12 requires even dimensions
  …")` rather than silently mis-decoding.
- AC Huffman coefficient size is bounded to the spec maximum of 10 bits.
  Crafted Huffman tables can produce symbols up to size 15, which previously
  fed `read_bits(15)` and `extend` past the spec range, then multiplied by
  the quant table to overflow i32 silently.
- JPEG with component count ∉ {1, 3} is rejected up front with
  `Unsupported(JpegComponentCount { components })`. Previously a 4-component
  CMYK JPEG would index `hdr.components[0..3]` and silently misinterpret
  the 4th component as Cr.
- `ImageDecoder::decode_from_reader{,_dyn}` no longer clones the input
  buffer on every call (split-borrow via a new private `decode_into_inner`
  free function). Restores the documented "allocate once, decode many"
  invariant on the file/`Read` path used by Python/C surfaces.

## [0.22.1] - 2026-05-15

### Added

- **NEON SIMD optimizations for decoder post-processing pipeline** (DE-2557):
  tiered dispatch with runtime CPU feature detection (NeonBase, FP16, DotProd,
  I8MM). Key kernels:
  - Fused softmax+weighted_sum: eliminates intermediate memory traffic by
    computing in-register (2 passes instead of 5, saves 256 memory ops per
    anchor).
  - NEON weighted_sum with DotProd (`udot`) and I8MM (`usmmla`) fast paths.
  - Vectorized dist2bbox (LTRB to XYXY) processing 4 boxes per iteration.
  - Fused dequant+sigmoid with FP16 narrowing variant for A55+.
  - NMS `jaccard_batch4`: vectorized IoU for 4 candidates simultaneously.
  - Benchmark gains vs v0.22.0: **1.60–1.67×** on i.MX 8M Plus (A53),
    **1.08–1.10×** on i.MX 95 (A55).

- Apple Silicon NEON optimizations enabled for macOS CI (`+dotprod`, `+i8mm`
  target features for `aarch64-apple-darwin`).

- `BoundingBox` is now `#[repr(C)]` with compile-time size/alignment asserts,
  guaranteeing 4 contiguous f32 fields for SIMD `vld1q_f32` loads.

### Changed

- Test fixtures migrated from `include_bytes!`/`include_str!` to runtime
  reads via `edgefirst_bench::testdata` helper. Reduces binary sizes and
  allows testdata to live outside the compiled artifact.

- CI: upgraded GitHub Actions to latest upstream versions, x86_64 runners
  to `ubuntu-22.04-xlarge`, and added binary stripping for hardware
  deployment artifacts.

### Fixed

- `logical_to_legacy_config_output` squeezing the padding dimension for
  ModelPack "boxes" output shape, causing `RuntimeError "Invalid ModelPack
  Boxes shape [1, 1935, 4]"`. Added a condition to skip squeeze when the
  decoder type is ModelPack (DE-2490).

## [0.22.0] - 2026-05-11

### Breaking Changes

- `DecoderBuilder` default NMS mode changed from `Nms::ClassAgnostic` to
  `Nms::Auto`. `Nms::Auto` resolves from the model config (e.g.
  `edgefirst.json`) and falls back to `ClassAgnostic` when no config
  specifies a mode. Runtime behaviour is identical for callers that did
  not previously set NMS via config — but downstream code with exhaustive
  matches on `Nms` must add the new `Auto` variant.

- Python `Decoder` constructors (`__init__`, `from_outputs`,
  `from_json_str`, `from_yaml_str`) now default the `nms` parameter to
  `Nms.Auto` instead of `Nms.ClassAgnostic`.

### Added

- **`Nms::Auto` variant** for the NMS configuration enum. Lets the
  decoder resolve NMS mode from the model config at build time, falling
  back to `ClassAgnostic`. Exposed across all bindings:
  - Rust: `configs::Nms::Auto`
  - Python: `Nms.Auto`
  - C: `HAL_NMS_AUTO`

- **`hal_decoder_params_set_pre_nms_top_k()`** and
  **`hal_decoder_params_set_max_det()`** — new C API functions to
  configure the pre-NMS top-K and post-NMS detection cap. Previously
  only accessible from Rust/Python.

- **Native i16 mask coefficient support** with optimized i16×i8 integer
  dot-product kernel. Avoids f32 widening for models that emit 16-bit
  quantized mask coefficients (e.g. INT16-calibrated segmentation heads).

- **NCHW proto layout** in the mask decode f32-fallback path for i8
  protos. Previously only the integer fast-path handled NCHW protos.

- Layout-coverage decoder test fixtures (`testdata/decoder/`) and
  improved `parse_edgefirst` example with NCHW/logical/smart schema
  variants.

- Extended `pre_nms_top_k` documentation across Rust, Python, and C
  bindings explaining deployment vs COCO mAP evaluation trade-offs.

### Fixed

- `DecoderBuilder::with_nms()` now properly overrides the config-derived
  NMS default. Previously an explicit `with_nms(ClassAware)` could be
  silently replaced by the config's NMS setting.

- i16 quantization fallback in mask decode: when i16 coefficients lack
  quantization metadata, the decoder now correctly falls through to the
  f32 dequant path instead of panicking.

## [0.21.0] - 2026-05-08

### Breaking Changes

- The eight public NMS functions in `crate::float` and `crate::byte`
  (`nms_float`, `nms_extra_float`, `nms_class_aware_float`,
  `nms_extra_class_aware_float`, `nms_int`, `nms_extra_int`,
  `nms_class_aware_int`, `nms_extra_class_aware_int`) gained a
  `max_det: Option<usize>` parameter immediately after `iou`. Pass
  `None` to preserve pre-0.20.1 behaviour (full O(N²) suppression).
  Pass `Some(n)` to early-terminate the greedy loop after `n` survivors
  are confirmed; survivors are guaranteed to match the top-`n`-by-score
  result of full NMS because the sorted input puts higher scores first.
  All in-tree `Decoder` paths and the `decode_yolo_*` wrappers thread
  the post-NMS cap through automatically; the breaking change only
  affects callers that import these functions directly.

- The four ModelPack decode functions in `crate::modelpack`
  (`decode_modelpack_det`, `decode_modelpack_float`,
  `decode_modelpack_split_quant`, `decode_modelpack_split_float`) and the
  `ModelPackDetectionConfig` struct are now `pub(crate)`. Use the
  `Decoder` struct API instead. Previously these functions also used
  `output_boxes.capacity()` as a post-NMS detection cap, which caused
  `Vec::new()` callers to silently receive zero detections.
  `Decoder::decode` now threads `Decoder::max_det` (default 300) into
  all ModelPack paths, consistent with the YOLO decode paths.

### Changed

- `Decoder::decode` / `decode_proto` / `decode_yolo_*` now skip the
  full O(N²) NMS suppression once `max_det` survivors are confirmed.
  No mAP impact (early-term survivors are identical to the top-`max_det`
  of full NMS), measurable latency win on dense scenes (large
  pre-NMS candidate sets).

- Workspace dependency refresh. No public API changes.
  - `ndarray` 0.16.1 → 0.17.2 (new `ArrayRef`/`LayoutRef`/`RawRef`
    types available; existing concrete `Array{1..4}` / `ArrayView*`
    usage unchanged).
  - `ndarray-stats` 0.6.0 → 0.7.0 (tracks ndarray 0.17).
  - `pyo3` / `pyo3-build-config` 0.26 → 0.28.3, `numpy` 0.26 → 0.28.0,
    `pythonize` 0.26 → 0.28.0. Forced by ndarray bump (numpy 0.28 is
    the first release supporting ndarray 0.17). All PyO3 0.27/0.28
    migration items addressed: `#[pyclass(from_py_object)]` opt-in
    added for `Clone` types, `Bound::from_owned_ptr_or_err` replaces
    `Py::from_owned_ptr_or_err`, `.cast()` replaces `.downcast()`.
    No deprecation warnings remain.
  - `nalgebra` 0.32.6 → 0.34.2. `Allocator<R, U8, U8>` /
    `Allocator<R, U8>` trait bounds in `tracker::kalman` migrated
    to the 2-generic form (`Allocator<U8, U8>` / `Allocator<U8>`)
    after the Scalar generic was removed in nalgebra 0.33.
  - `nix` 0.30.1 → 0.31.2.
  - `opencv` 0.95 → 0.98.2.
  - `safetensors` 0.4 → 0.7.0 (already pinned to 0.7 in
    `crates/decoder`; workspace alignment).
  - `fast_image_resize` 5.5.0 → 6.0.0.
  - `image-compare` 0.4.2 → 0.5.0.
  - `jpeg-encoder` 0.6.1 → 0.7.0.
  - `lapjv` 0.2.1 → 0.3.0.
  - `yuv` 0.8.12 → 0.8.14.
  - `zune-jpeg` 0.4.21 → 0.5.15, `zune-png` 0.4.10 → 0.5.2,
    `zune-core` 0.4 → 0.5. JPEG/PNG load paths in
    `crates/image/src/lib.rs` migrated to wrap the input slice in
    `ZCursor::new(...)` (the new `ZByteReaderTrait` no longer impls
    on `&[u8]` directly) and drop the `get_` prefix on
    `output_colorspace` / `info` / `colorspace` accessors.
  - `cargo update` lock refresh: `rayon` 1.11→1.12, `tokio` 1.50→1.52,
    `uuid` 1.22→1.23, plus assorted patch bumps.

### Deferred

- `libloading` 0.8 → 0.9: blocked by `khronos-egl 6.0.0` pinning
  `libloading ^0.8`. Will revisit when khronos-egl ships a release
  that supports libloading 0.9.
- `ctor` 0.4 → 1.0.x: 1.0 was tagged 4 days before this release after
  hopping through 0.5–0.13 in the prior week. Holding off until the
  surface stabilises.

## [0.20.0] - 2026-05-06

### Breaking Changes

- **`crate::yolo` is now a private module.** All `decode_yolo_*` and
  `impl_yolo_*` free functions plus the `MAX_NMS_CANDIDATES` /
  `DEFAULT_MAX_DETECTIONS` constants are `pub(crate)`. The
  `yolo_segmentation_to_mask` helper is also private. The supported
  decoder API surface is `Decoder` + `DecoderBuilder`; external
  callers that reached into `crate::yolo::*` (e.g. the
  `impl_yolo_segdet_quant_proto` direct entry point) must migrate to
  `Decoder::decode` / `Decoder::decode_proto`. Building a `Decoder`
  with `DecoderBuilder::with_config_yolo_segdet` (or `with_schema`)
  reaches the same kernels with the schema-derived quant, normalize,
  and input-dim plumbing wired in.
- `crate::yolo::decode_segdet_f32` and `crate::yolo::decode_segdet_quant`
  (private helpers consumed by the segmentation decode pipeline)
  changed return type from `Vec<(DetectBox, Array3<u8>)>` to
  `Vec<(DetectBox, BoundingBox, Array3<u8>)>`. The new middle element
  is the proto-grid-aligned roi reported back so `Segmentation`
  bounds can describe the cropped tensor independently of the bbox
  (EDGEAI-1304 follow-up). Module is now `pub(crate)` so this affects
  the in-tree `decoder/postprocess.rs` callers only.
- Behavioural change for callers that exploited the pre-EDGEAI-1302
  `output_boxes.capacity()` cap as a per-call detection limit:
  `Decoder::decode()` and `Decoder::decode_proto()` now ignore
  capacity entirely and bound the output by `Decoder::max_det` (set
  via `DecoderBuilder::with_max_det`, default 300). Migrate by setting
  the cap on the builder; the previous workaround silently dropped
  detections to zero when `Vec::new()` was passed.
- Behavioural change for callers that worked around EDGEAI-1303 by
  patching pixel-space boxes to `[0, 1]` in-graph (e.g. a final
  `Mul([1/W, 1/W, 1/W, 1/W])` node): if the schema also declares
  `Detection::normalized = false` and the input spec carries known
  W/H, the decoder will now divide a second time, producing
  `[0, 1/W²]`-scale boxes that fail to decode. Migrate by removing
  the in-graph workaround OR setting `normalized: true` in the
  schema.

### Added

- `DecoderBuilder::with_input_dims(width, height)` setter, plus
  `Decoder::input_dims()` accessor, mirroring the existing
  `with_*` / `*_boxes()` pair for the `normalized` flag. Lets
  callers building from `add_output(...)` (programmatic) or
  config files without an `input` block opt into EDGEAI-1303
  normalization without rewriting their schema. Schema-derived
  dims are still picked up automatically; the explicit setter
  takes precedence so callers can correct misdeclared schemas.
  Mirrored in the Python and C bindings:
  - Python: every `PyDecoder` constructor (`__init__`,
    `Decoder.from_outputs`, `Decoder.from_json_str`,
    `Decoder.from_yaml_str`) gained an `input_dims=None` keyword
    argument; `Decoder.input_dims` is exposed as a read-only
    property next to `Decoder.normalized_boxes`.
  - C: `hal_decoder_params_set_input_dims(params, width, height)`
    and `hal_decoder_input_dims(decoder, *width, *height)` for
    the setter and accessor respectively.
- New `per_scale` decoder subsystem for schema-v2 per-scale models.
  Supports DFL (yolov8 / yolo11) and LTRB (yolo26) box encodings, all
  combinations of i8/u8/i16/u16/f16/f32 inputs and f32/f16 outputs.
  Selected automatically when the schema declares per-scale children;
  legacy `merge::PerScale` path is deprecated and errors loudly.
- Per-scale subsystem now supports both **NHWC and NCHW children** via
  named-axis dshape lookup. NCHW children are transposed to a per-dtype
  scratch buffer (`LayoutScratch`) before the existing NHWC kernel
  dispatch, keeping kernel coverage uniform for NEON optimization.
- **NEON 16x16 byte tile transpose** for the NCHW → NHWC scratch
  step, replacing the scalar walk for `u8` / `i8` inputs when
  `c >= 16` and `h*w >= 16`. Uses the canonical 4-stage TRN1/TRN2
  pattern (`.16b` → `.8h` → `.4s` → `.2d`) to permute a 16-byte tile
  in registers. Targets the Ara-240 NCHW path; NHWC inputs (TFLite,
  the canonical fixtures) skip the transpose entirely and are
  unaffected.
- **NEON (Tier 1) kernels** for the per-scale subsystem on
  aarch64. Adds `kernels::neon_baseline` with NEON i8/u8/i16/u16 → f32
  dequant primitives (FMA-fused affine), NEON sigmoid f32 (vbslq
  blend), and NEON softmax f32 (3-pass max/exp/normalize). All
  `BoxLevelDispatch` / `ScoreLevelDispatch` / `MaskCoefDispatch` /
  `ProtoDispatch` enums carry `*NeonBase` variants; `select()` picks
  NEON when `CpuFeatures::neon_baseline` is true. Bit-correct against
  scalar oracle within 1-2 ulp envelope.
- **Polynomial NEON `expf` (f32, 4-lane)** replaces lane-extract
  scalar libm `expf` in NEON sigmoid + softmax. Cephes 5-degree
  minimax with split-`ln2` range reduction and IEEE-754 exponent-bit
  injection of `2^k`. Profiling revealed libm `expf` was 58% of
  decode time on Cortex-A53 — the polynomial drops decode 74 ms →
  37 ms (50%) on imx8mp-evk with mAP unchanged at 0.417.
- **Polynomial NEON `expf` (f16, 8-lane)** for ARMv8.2-A
  Cortex-A55+ targets (i.MX95, RPi5, Jetson Orin). Uses
  `.arch_extension fp16` inline-asm escape hatch since Rust 1.94
  stable does not expose the FP16 NEON intrinsics. New
  `*NeonFp16` dispatch tier sits above `NeonBase`; selected when
  `CpuFeatures::neon_fp16` is detected. Inputs clamped to ±10 to
  keep `2^k` injection inside f16's 5-bit-exponent range. Drops
  imx95-evk decode 29.5 ms → 23.5 ms (-20%) on top of the f32
  polynomial.
- **Per-level rayon parallelization** for the per-scale pipeline.
  Each FPN level's box / score / mc work runs on a separate thread;
  the heaviest level (index 0, 80x80 grid) runs on the calling
  thread to avoid one round-trip barrier. Level-scoped disjoint
  slices are pre-split via iterative `split_at_mut`. Activates only
  when all levels are NHWC (NCHW would need per-level scratch).
  Drops imx8mp 36.9 ms → 30.8 ms (Cortex-A53, 4 cores) and
  imx95 23.5 ms → 20.5 ms (Cortex-A55, 6 cores).
- **End-to-end NEON speedups** vs original libm scalar `expf`:
  imx8mp-evk 74.4 ms → 30.8 ms (2.42×); imx95-evk ~60 ms →
  20.5 ms (~2.93×). coco128 box mAP@[0.5:0.95] holds at 0.417
  across all variants (within rounding of the FP32 reference).
- **Perfetto / Chrome-trace spans** throughout the per-scale
  subsystem: `per_scale_decode`, `resolve_bindings`, per-level
  `level`, and per-role `box` / `score` / `mc` / `protos`. Drove
  the hotspot analysis.
- `DecoderBuilder::with_decode_dtype` for choosing f32 or f16 outputs
  through the per-scale pipeline.
- `per_scale::apply_schema_quant` helper that walks a schema-v2
  document and attaches per-tensor `Quantization` to integer input
  tensors via shape match.  Use when the upstream inference layer
  hasn't already attached quantization metadata.
- `EDGEFIRST_DECODER_FORCE_KERNEL` env var for forcing the decoder's
  kernel tier (`scalar`, `neon`/`neon_baseline`; `neon_fp16` and
  `neon_dotprod` are recognised but not yet wired to kernels).
- New `BoxEncoding::Direct` serde alias `"ltrb"` so yolo26 schemas
  (which declare `"encoding": "ltrb"`) deserialize correctly.
- Per-scale baseline benchmarks (`decoder/per_scale/dfl_i8_to_f32`,
  `dfl_i8_to_f16`, `ltrb_i8_to_f32`) in `decoder_benchmark`.
- `testdata/decoder/<model>.safetensors` reference fixtures backed by
  git-lfs (`yolov8n-seg`, `yolo11n-seg`, `yolo26n-seg`), with
  `scripts/decoder_generate_fixture.py` for regeneration. Each fixture
  bundles raw int8 outputs, per-stage NumPy reference intermediates,
  post-NMS detections, the patched schema (with `dshape` synthesized
  on logical parents), and a Markdown narrative under
  `__metadata__["documentation_md"]`. New parity tests in
  `crates/decoder/tests/per_scale_parity.rs` (smoke / end-to-end /
  pre-NMS) consume the fixtures via `tests/common/per_scale_fixture.rs`
  and the `Decoder::_testing_run_per_scale_pre_nms` capture entry
  point.

### Changed

- Per-scale schemas now apply sigmoid activation on score logits when
  the schema declares `activation_required: sigmoid` on the per-scale
  children (previously omitted by `merge.rs::execute_per_scale`).
- Per-scale → legacy bridge (`per_scale_bridge::widen_to_f32`) is now
  hybrid: zero-copy borrow when the per-scale buffer is already `f32`
  (the default for `DecodeDtype::F32`), and one owned allocation only
  when widening from `f16`. Previously each decode unconditionally
  copied boxes/scores/mask_coefs/protos to fresh `Vec`s — for a
  yolov8-seg model that's ~7 MB/decode of avoidable allocation. Both
  `Decoder::decode` and `Decoder::decode_proto` and the per-scale
  bridge now also emit `tracing::trace_span!` spans
  (`Decoder::decode`, `per_scale_bridge::widen_to_f32` with a
  `kind=f32_borrow|f16_widen` attribute, `nms_get_boxes`,
  `process_masks`, `extract_proto_data`) so callers can profile each
  stage independently.

### Fixed

- yolo26 LTRB-encoded per-scale boxes now decode correctly. Previously
  `merge.rs::plan_dfl` only handled DFL encoding and yolo26 schemas
  failed at plan time.
- Per-scale TFLite schemas no longer require validator NumPy-NMS
  fallback; the HAL handles them natively.
- `Decoder::decode()` and `Decoder::decode_proto()` no longer treat
  `output_boxes.capacity()` as a `max_det` cap on **any** of the
  legacy YOLO paths (`YoloSegDet` combined-output, `YoloSplitSegDet`
  three-output, `YoloSegDet2Way` split-detection). The post-NMS
  detection count is now bounded only by `Decoder::max_det` (default
  300, set via `DecoderBuilder::with_max_det`); capacity is purely an
  allocation hint. Previously, callers passing `Vec::new()` (capacity
  0) silently received zero detections, and callers passing
  `Vec::with_capacity(N)` got an implicit per-call cap of `N`
  (EDGEAI-1302). See **Breaking Changes** above for the workaround-migration
  note.
- `Decoder::decode()` no longer overwrites post-NMS bbox coordinates
  with the proto-grid-quantized roi from `protobox`. Returned bboxes
  are now bit-identical to those `Decoder::decode_proto()` produces
  for the same input. Previously, `decode()` snapped every coordinate
  to a `1/160` grid, producing bit-identical duplicates on cluttered
  scenes and corrupting same-class IoU evaluation (EDGEAI-1304). The
  accompanying `Segmentation` bounds (`xmin/ymin/xmax/ymax`) now
  describe the proto-grid-aligned crop region of the returned mask
  tensor, so the bbox and the mask region are independently
  consistent with their respective data.
- HAL decoder now honours `Detection::normalized: false` across the
  combined-`Detection` path **and** the three-output split path
  (`Boxes` + `Scores` + `MaskCoefficients` + `Protos`) used by
  vanilla Ultralytics ONNX `--export-split` exports. When the
  schema declares pixel-space boxes and the model input dimensions
  are known (extracted from `input.shape` / `input.dshape` in v2
  schemas), the decoder divides bbox channels by `(W, H)` before
  NMS so `protobox` and IoU semantics see normalized coords. The
  fallback handles partially-named dshapes (e.g. only `Width`
  declared) by NHWC-positional inference of the missing axis instead
  of silently disabling normalization (EDGEAI-1303). The `protobox`
  rejection message now distinguishes "schema missing input spec"
  from "schema declares normalized incorrectly" so the recommended
  fix is actionable. See **Breaking Changes** above for the
  in-graph-workaround migration note.

## [0.19.0] - 2026-05-05

### Breaking Changes

- **`MaskResolution::Proto` and `MaskResolution::Scaled` now return binary
  `{0, 255}` masks** instead of continuous sigmoid `[0, 255]` values. The
  sign-threshold optimization (`dot > 0 → 255`) gives the same segmentation
  result as `sigmoid(dot) > 0.5` but eliminates the sigmoid computation
  entirely. Callers that relied on intermediate confidence values should apply
  custom sigmoid to the raw `ProtoData` tensor (via `decode_proto()`).
- **`impl_yolo_segdet_quant_proto` and `impl_yolo_split_segdet_quant_get_boxes`**
  gained `pre_nms_top_k` and `max_det` parameters. Downstream Rust callers
  using these internal APIs must update their call sites.
- **`ProtoData.protos` shape depends on layout.** When
  `ProtoData.layout == ProtoLayout::Nchw`, the tensor shape is
  `[num_protos, H, W]` instead of `[H, W, num_protos]`. Python callers should
  check the new `ProtoData.layout` property; C callers should use
  `hal_proto_data_layout()`.

### Added

- **Comprehensive tracing instrumentation** across all HAL crates for
  Perfetto/Chrome JSON profiling. Spans cover decode pipeline, mask
  materialization, image conversion (per-pass), tracker update, tensor
  allocation, and Python/C entry points. Enabled by default; near-zero
  overhead (single atomic load per span site) when no subscriber is active.
- `hal.Tracing(path)` Python context manager and `hal_start_tracing()` /
  `hal_stop_tracing()` C API for capturing trace sessions viewable at
  <https://ui.perfetto.dev/>.
- `TracingError::SessionExhausted` variant to distinguish "session already
  used" from "currently active" and "user-installed subscriber" errors.
- `ProtoData.layout` property in Python and `hal_proto_data_layout()` in C API
  to query proto tensor memory layout (NHWC vs NCHW).
- Pre-NMS top-K filtering (`Decoder.pre_nms_top_k`) to reduce O(N²) NMS cost.
  Default: 300. Skipped when `nms=None` (bypass mode).
- `Decoder.max_det` to cap post-NMS output count (default: 300, matches
  Ultralytics convention).
- NEON-accelerated column-major argmax for quantized score tensors on aarch64,
  with automatic fallback to row-major for models with > 255 classes.
- NCHW proto layout detection — skips the 3.1 ms NCHW→NHWC transpose on
  Cortex-A53/A55 when the model outputs protos in channel-first order.
- x86_64 F16C+FMA vectorized kernel for f16 proto mask materialization
  (sign-threshold variant).

### Changed

- `tracing` Cargo feature is now enabled by default in `edgefirst-hal`,
  `edgefirst-hal-capi`, and the Python crate. Trace capture remains opt-in
  at runtime (call `start_tracing()` to begin recording).
- C API tracing functions (`hal_start_tracing`, `hal_stop_tracing`,
  `hal_is_tracing_active`) are always exported regardless of feature flags;
  return `ENOSYS` when compiled without `tracing` feature.
- Python `Tracing` class is always available; raises `RuntimeError` when
  tracing feature is not compiled in.
- `pre_nms_top_k` is now ignored when `nms=None` (NMS bypass mode preserves
  all above-threshold candidates).
- Detection output is always sorted by descending score after NMS for
  deterministic ordering.
- Python `max_boxes` parameter now enforces a hard output limit (truncates
  boxes, masks, and tracks to `max_boxes` after decode).
- `decode_proto()` allocates proto tensors with the correct shape and layout
  even when zero detections survive NMS (previously the shape did not reflect
  the model's physical layout for NCHW protos).
- Column-major argmax gracefully falls back to row-major when models have
  > 255 classes (previously panicked with an assertion failure).

### Fixed

- NCHW stride detection now uses exact stride matching `[W, 1, H*W]` instead
  of the overly broad `strides()[2] > 1` check that could misclassify
  arbitrary strided views as contiguous NCHW buffers.
- Mutex poisoning in tracing API no longer causes process-wide panics
  (uses `unwrap_or_else(|e| e.into_inner())` recovery pattern).

## [0.18.1] - 2026-05-01

### Performance

- **Restore `materialize_masks` parallelism + logit-precompute (regressed
  by PR #51).** PR #54 originally added rayon `par_iter` across
  detections plus a batched-GEMM-style precompute that hoisted the
  K-wide dot-product out of the per-output-pixel inner loop. PR #51
  (EDGEAI-1244 f16 dispatch refactor) inadvertently rewrote both
  `materialize_segmentations` (Proto) and `materialize_scaled_segmentations`
  (Scaled) to use serial `.iter()` and per-output-pixel bilinear-sample-
  then-dot, silently dropping both optimisations. Restoring them:
  - `materialize_segmentations`: rayon parallel across detections, with
    the proto-tensor `map()` guard acquired once per call instead of
    once per detection.
  - `materialize_scaled_segmentations`: rayon parallel across detections
    plus a per-detection logit-precompute pass — for each detection,
    compute f32 logits at every proto-plane ROI pixel via a single
    K-wide dot, then bilinear-interpolate the scalar logit at every
    output pixel before applying sigmoid + threshold. Crucially the
    bilinear upsample still operates on continuous logits, not on the
    sigmoid-quantised u8, so accuracy is preserved.
  Measured on imx8mp-frdm with the corrected ara2-validator on
  coco128-seg (N=119 avg detections per image, max_det=300,
  score_threshold=0.001):
    `materialize_hal` mean **569 ms → 33 ms (17× faster)**;
    mask mAP unchanged at 0.3220 (vs the dvapi/numpy reference's 0.3221
    — 0.0001 absolute drift).

### Changed

- **`Tensor.from_numpy()` fast path for fully-strided sources.** A numpy
  view that is non-contiguous *and* has no contiguous trailing
  dimension (e.g. `(1, 116, 8400)` produced by `arr.transpose(0, 2, 1)`
  on a `(1, 8400, 116)` backing buffer — the layout HailoRT returns
  natively) previously fell back to per-element strided iteration in
  Path 3. On rpi5-hailo this measured ~27 ms/call versus ~6.5 ms when
  the caller pre-applied `np.ascontiguousarray()`. Path 3 now performs
  that materialization internally via `np.ascontiguousarray()`, whose
  vectorized C strided→contig pass is dramatically faster than
  ndarray's stride-respecting iterator. Callers that maintained a
  manual `np.ascontiguousarray(...)` workaround can now drop it; the
  fast path is automatic.

### Documentation

- **Optimization Guide refresh: NumPy interop and `MaskResolution`
  doctrine.** The cross-document Optimization Guide gains two new
  rules and matching cost-table rows:
  - **Rule 7 — NumPy interop:** pass numpy arrays straight to
    `Tensor.from_numpy()`; do not pre-`ascontiguousarray()`. Documents
    the three internal paths (`copy_numpy_to_tensor_dyn`), the narrow
    case where pre-materialising still helps (a single strided view
    fed many times), and the rpi5-hailo numbers (≈ 6.5 ms automatic
    fast path vs ≈ 27 ms legacy element-wise loop).
  - **Rule 8 — `MaskResolution` selection:** for COCO / IoU evaluation
    use `MaskResolution::Scaled(orig_w, orig_h)`. The default
    `MaskResolution::Proto` returns continuous sigmoid values at proto
    resolution; if a downstream caller thresholds those *before*
    upsampling (the natural-looking but wrong order), edges become
    blocky and mask mAP regresses by 0.04–0.05 absolute on YOLOv8-seg
    / `coco128-seg`. `Scaled` performs the upsample inside HAL's
    batched-GEMM kernel and thresholds afterwards.
  Touches `README.md` (rule table + Rule 7/8 sections),
  `BENCHMARKS.md` (cost table + NumPy Interop Fast-Path section),
  `ARCHITECTURE.md` (three-path strategy under Python Bindings), and
  `TESTING.md` (validation pointers to `test_from_numpy_hailort_shape`
  and `MaskResolution.Scaled` smoke checks).

## [0.18.0] - 2026-04-25

### Added

- **Native f16 support for decoder output tensors.** The YOLO
  segmentation decoder now accepts `Tensor<half::f16>` for proto
  masks and mask coefficients natively, alongside the existing `f32`
  and `i8+quantization` paths. Targets the Orin Nano TensorRT-fp16
  engine (`yolo26x-seg-t-2592-fp16.engine`) and any future f16-output
  model. On ARMv8.2-FP16 (Orin Cortex-A78AE) and x86_64+F16C
  (Haswell+) the scalar kernel lowers `half::f16::to_f32()` to a
  single `fcvt` / `vcvtph2ps`; x86_64 additionally gets an explicit
  `_mm256_cvtph_ps` + `_mm256_fmadd_ps` intrinsic kernel for
  deterministic 8-lane codegen. On Cortex-A53 (imx8mp, no FP16
  hardware) the fallback path calls the soft-float `__extendhfsf2`
  helper per proto load — correctness-preserving at reduced
  throughput. Resolves EDGEAI-1244.

- **`edgefirst_tensor::Quantization` as unified tensor-level
  metadata.** Covers all four modes defined by the edgefirst.json
  spec: per-tensor symmetric, per-tensor asymmetric, per-channel
  symmetric, per-channel asymmetric. Fallible constructors
  (`per_tensor`, `per_tensor_symmetric`, `per_channel`,
  `per_channel_symmetric`) reject length-mismatched / empty inputs
  at construction with structured `Error::QuantizationInvalid`.

- **Type-gated quantization accessors on `Tensor<T>`.** The sealed
  `IntegerType` trait restricts `Tensor::<T>::quantization()`,
  `set_quantization()`, `with_quantization()`, `clear_quantization()`
  to integer `T` (`u8/i8/u16/i16/u32/i32/u64/i64`). Float `T`
  (`f16/f32/f64`) has no accessor — `Tensor::<f32>::quantization()`
  fails to compile. A compile-fail doctest anchors the invariant.

- **`QuantMode` dispatch enum** for kernel entry. Matches once at the
  kernel boundary to pick a monomorphized inner kernel
  (per-tensor vs. per-channel), avoiding `&Quantization` polymorphism
  in hot loops.

- **CPU mask kernel per-channel quantization support.** The fused
  dequant + dot + sigmoid kernel handles per-channel scales on axis 2
  (the channel dimension) in addition to per-tensor. Other
  per-channel axes return `Error::NotSupported`.

- **TensorDyn proto-data access through the C API.**
  `hal_proto_data_take_protos()` and
  `hal_proto_data_take_mask_coefficients()` transfer ownership of
  each tensor out of a `HalProtoData*`. Subsequent calls for the
  same field return NULL. Design motivated by `TensorDyn` not
  implementing `Clone`.

- **`HalTensorQuant` opaque handle** (C API) with accessors
  `hal_quantization_{kind, scale_len, scale_at, zero_point_at,
  is_symmetric, axis}`. Obtained via `hal_tensor_quantization()`;
  returns NULL for float or unquantized integer tensors. Named
  distinctly from the pre-existing flat `HalQuantization` struct
  (legacy decoder-side scalar quantization plumbing).

- **Python `Quantization` pyclass** with staticmethod constructors
  and property accessors for all four modes.

- **Python `Tensor.quantization` property and
  `set_quantization_{per_tensor,per_tensor_symmetric,per_channel,
  per_channel_symmetric}` / `clear_quantization` methods.** Float
  tensors raise on set.

- **Python `ProtoData.take_protos()` and `take_mask_coefficients()`**
  consuming accessors returning `Optional[Tensor]`.

- **Build configuration:** `.cargo/config.toml` enables `+fp16` on
  `aarch64-apple-darwin` only (every Apple Silicon M-series chip has
  FEAT_FP16; Intel Macs build under `x86_64-apple-darwin` which is
  unaffected). All other targets keep their baseline ISA so a single
  distributed binary stays portable across older CPUs within the same
  triple. Developers benchmarking on hosts with richer ISAs (Orin fp16,
  x86_64 F16C) opt in via `RUSTFLAGS` — see `README.md` and
  `TESTING.md`. Runtime CPU-feature detection + dynamic dispatch for
  broader enablement is deferred to a future release.

- **`scripts/audit_f16_codegen.sh`** validates that the f16 kernel's
  release disassembly contains `fcvt` / `vcvtph2ps` (not
  `__extendhfsf2`) on the target, for developers verifying a local
  benchmarking build.

- **Batched-GEMM `materialize_masks` path** for COCO-style validation
  workloads (high `max_det`, low score threshold). A single batched
  GEMM at proto resolution
  (`coeffs (N, K) · protos.T (K, H·W)`) replaces the per-detection
  scalar kernel via `ndarray::linalg::general_mat_mul`
  (`matrixmultiply` backend, no new deps), with rayon-parallel
  per-detection finalisation and a `MaskScratch` pool on
  `CPUProcessor` to amortise the ~3 MB f32 dequant across frames.
  Per-detection fused kernels remain the small-N fallback (Proto
  N ≥ 16, Scaled N ≥ 2). Cross-platform A/B at N=100 scaled
  640×640: imx8mp 1.4 s → 153 ms (9.1×), imx95 1.4 s → 114 ms
  (12.3×), rpi5-hailo 466 ms → 42 ms (10.9×), x86 desktop 461 ms
  → 10 ms (44.7×). Full table in `BENCHMARKS.md`.

- **NEON kernels for the scaled-resolution mask path on aarch64.**
  `fill_scaled_tile_neon` processes 4 output pixels per iteration
  along the bbox row (4-wide `vld1q_f32` corner gather, FMA
  bilinear, `u32x4 → u16x4 → u8x4` pack); `dequant_i8_to_f32_neon`
  converts 16 i8 → 16 f32 per iteration with the standard
  `sxtl/scvtf/fsub/fmul` cascade. Dispatch fast-path skips ndarray
  indexing via `Array::as_slice()`; the float branch collapses to a
  single `copy_from_slice`. Non-aarch64 keeps the scalar path.
  Stacked on the batched-GEMM win, this brings i.MX 95 N=100 scaled
  640×640 from 1400 ms → 44 ms — a cumulative **31×** speedup.

- **Schema v2 logical *and* physical outputs may omit `type`.**
  `LogicalOutput.type_` and `PhysicalOutput.type_` are now
  `Option<*Type>` with `#[serde(default, skip_serializing_if =
  "Option::is_none")]`. Typeless outputs are carried in the schema
  for round-trip but filtered out of the legacy `ConfigOutputs`
  produced by `to_legacy_config_outputs`, and skipped by
  `DecodeProgram::try_from_schema` so the merge path stays aligned
  with the legacy outputs the decoder consumes. Encodes the design
  principle "decoders find the outputs they know about; they
  shouldn't care about outputs they don't, as long as they can
  capture the ones they require." Models that ship auxiliary
  / diagnostic tensors alongside the YOLO heads now parse without
  pre-emptive serde errors. Five regression tests cover the parse,
  round-trip, filter, and physical-uniqueness-skip behaviours.

- **`load_png` now accepts any converter-reachable destination
  format.** Greyscale PNGs (Luma) load directly as
  `PixelFormat::Grey`; LumaA is normalised inline (alpha stripped);
  RGB ↔ Grey, Grey → Rgba/Bgra, etc. dispatch through
  `CPUProcessor::convert_format_pf`. Previously `load_png` rejected
  anything other than Rgb/Rgba with `NotImplemented`, forcing
  callers off PNG for greyscale inputs. JPEG already supported Grey.

- **`make wheel` target builds release Python wheels via maturin
  with `--zig` and `--compatibility manylinux2014`.** `TARGET=<triple>`
  selects cross-compile targets; `PYABI=py38|py311` produces an
  abi3 stable-ABI wheel using the existing features in
  `crates/python/Cargo.toml`.

- **`hal_image_processor_draw_proto_masks` C API.** Fused GPU-
  accelerated proto-mask rendering: takes pre-decoded boxes and raw
  `HalProtoData*` from the decoder and computes
  `mask_coeff @ protos` at full output resolution via the GLES 3.1
  compute-shader path with bilinear sampling. Lets
  `edgefirstoverlay`'s fused rendering path skip the intermediate
  160×160 materialize + upscale.

### Changed

- **`ProtoData` now holds two `TensorDyn` fields** (`protos` and
  `mask_coefficients`) instead of a custom `ProtoTensor` enum + flat
  `Vec<Vec<f32>>` coefficient list. Deleted the `ProtoTensor` enum
  and `IntoProtoTensor` trait — a single generic `FloatProtoElem`
  impl chain now routes `f16 / f32 / f64` inputs through
  `Tensor::from_slice` / `Tensor::from_arrayview3` without unsafe
  TypeId casts. The quantized `i8` proto path attaches its per-tensor
  quantization metadata via `Tensor::<i8>::with_quantization()`
  directly.

- **Mem-backed tensors accept zero-element shapes** (`[0, N]`). The
  tracker path's genuine "no detections this frame" sentinel now
  produces a zero-row coefficient tensor rather than a placeholder
  1-row tensor. DMA-backed storage continues to reject zero-size.

- **CPU mask kernels hoist tensor maps out of the per-detection
  loop** (fixes the ~3-13 MB per-detection allocation flagged in
  code review). `materialize_segmentations`,
  `materialize_scaled_segmentations`, and `draw_proto_masks` dispatch
  on `TensorDyn::dtype()` once and call slice-native kernels
  (`fused_dequant_dot_sigmoid_i8_slice`, `fused_dot_sigmoid_f32_slice`,
  `fused_dot_sigmoid_f16_slice`) for the inner work.

- **GL renderer dispatches on `TensorDyn::dtype()`** and returns
  `Error::NotSupported` for per-channel quantization (GL shader-side
  per-channel is deferred). CPU path handles per-channel; callers
  should fall back to CPU when the GL renderer rejects.

- **Schema v2 `Quantization` now converts cleanly to
  `edgefirst_tensor::Quantization`** via `TryFrom<&schema::Quantization>`,
  covering all four modes.

- **`ConfigOutput::MaskCoefficients` serde tag renamed to `mask_coefs`
  with `mask_coefficients` kept as a backward-compatible alias.** The v2
  spec vocabulary uses `mask_coefs`; the legacy v1 spelling
  (`mask_coefficients`) continues to parse unchanged so existing models
  and fixtures are not affected.

- **`ImageProcessor::materialize_masks` and
  `CPUProcessor::materialize_{segmentations,scaled_segmentations}`
  now take `&mut self`** so the batched-GEMM path can hold its
  `MaskScratch` borrow across the call. **Source-breaking for
  Rust callers that hold `ImageProcessor` / `CPUProcessor` by shared
  reference.** Python and C API call sites are unchanged. The
  `draw_proto_masks` hybrid path was updated so the CPU borrow is
  scoped before the GL borrow.

- **`load_jpeg`, `load_png`, and `rotate_flip_to_dyn` pad row stride
  to GPU alignment when materialising into DMA storage on Linux.**
  Mali G310 (i.MX 95) rejects `eglCreateImage` from DMA-BUFs whose
  `PLANE0_PITCH_EXT` is not a multiple of 64 bytes, surfacing as
  `EGL_BAD_ALLOC` and silently falling back to CPU texture upload
  (~2× slowdown on COCO validation). The decoder now stages the
  image into a tightly-packed Mem buffer at natural pitch then
  row-copies into a pitch-padded DMA tensor allocated via
  `Tensor::image_with_stride`. Shared helpers
  `padded_dma_pitch_for` and `copy_packed_to_padded_dma` cover both
  load paths plus the EXIF rotate/flip fixup. Non-Linux targets and
  callers requesting non-DMA memory take the natural-pitch fast
  path unchanged.

- **`DmaImportAttrs::from_tensor` accepts non-4-aligned widths for
  4-bpp packed formats (`Rgba`, `Bgra`).** The pre-existing
  `width % 4 == 0` check was rejecting dataset-loader widths like
  375 / 427 / 443 even though their natural pitch (`width × 4`)
  is trivially 4-byte aligned and the DRM `ABGR8888`/`ARGB8888`
  fourcc spec imposes no pixel-alignment requirement. The check
  remains in force for `Rgb` (3 bpp) and `Grey` (1 bpp) where the
  natural pitch only word-aligns at multiples of 4. Verified
  end-to-end on Vivante GC7000UL (imx8mp), Mali G310 (imx95), V3D
  7.1 (rpi5-hailo), and Tegra (orin-nano).

- **Scaled-resolution mask kernel skips redundant work.**
  `scaled_segmentations_*` thresholds at `sigmoid > 0.5`, which is
  monotonically equivalent to `acc > 0` — the
  `fast_sigmoid` call (and the i8 path's positive-`scale` multiply)
  is dropped. `MaskScratch::compute_logits` now grows its dequant /
  logits buffers on demand instead of `Vec::resize(n, 0.0)` every
  frame, since the buffers are immediately overwritten by the
  dequant loop and the GEMM (`beta=0.0`). On i.MX 95 these two
  changes amount to a further 12–17 % win on the scaled path.

- **GL and CPU mask kernels reclassify per-channel-on-non-channel-axis
  rejections from `InvalidShape` to `NotSupported`,** and the
  `num_protos > 64` path in `fused_dequant_dot_sigmoid_i8_slice` now
  allocates a heap scratch buffer instead of erroring. Production
  models stay within the stack-scratch fast path; larger models work
  correctly at slightly higher per-call cost.

- **GL `render_proto_segmentation` no longer rebuilds
  `Vec<Vec<f32>>` mask coefficients or `to_owned()` clones the
  proto tensor on every frame.** Sub-helpers
  (`render_proto_detection_quads`,
  `render_proto_segmentation_{int8,f32,f16,f16_native}`,
  `render_proto_int8_two_pass`, and the two `repack_protos_*`
  helpers) take flat `&[f32]` coefficients with a `num_protos`
  stride and `ndarray::ArrayView3<'_, T>` for protos. F32 coeffs +
  F32 protos: zero hot-path heap allocations. F16 coeffs widen
  once into a flat `Vec<f32>`.

- **Schema v2 → legacy lowering rejects malformed
  `Quantization::Deserialize` shapes.** `Quantization::validate()`
  now defends against constructors bypassed via `Deserialize`:
  empty `scale`, per-tensor with multi-element `zero_point`, and
  per-channel with `zero_point.len() != scale.len()` are all
  rejected with structured `Error::QuantizationInvalid`.

### Fixed

- **Physical-order contract for `shape` / `dshape` in output configuration
  (EDGEAI-1288).** Two production bugs — TFLite YOLOv8-seg vertical-stripe
  mask corruption on i.MX 8M Plus and Ara-2 anchor-first split-tensor
  mis-decode — were both caused by ambiguity in how `shape` and `dshape`
  were interpreted relative to the producer's physical buffer layout. HAL
  now enforces a single, explicit rule: **`shape` and `dshape` passed to
  `hal_decoder_params_add_output` (or their YAML/JSON equivalents) must
  be in physical memory order, outermost axis first.** HAL derives
  C-contiguous strides from `shape` and wraps the buffer with those
  strides directly; when `dshape` is present HAL uses it to permute the
  stride tuple into the decoder's canonical logical order — no bytes are
  moved. Callers who omit `dshape` assert that `shape` is already
  canonical for the output role. The size-heuristic in `protos_to_hwc`
  (which tried to infer NCHW vs NHWC from channel-count comparisons) has
  been removed; producers with a non-canonical physical layout must now
  declare it explicitly via `dshape`. Validation at
  `DecoderBuilder::build` time catches size mismatches between `shape`
  and `dshape` entries with a clear error. **Non-breaking for all
  in-tree callers**, which already declared physical order; callers that
  relied on the removed heuristic must add an explicit `dshape`.
- **Python `Decoder(dict)` constructor now accepts schema v2 metadata.**
  `PyDecoder::new` previously routed every dict through the legacy
  `ConfigOutputs` deserialiser, producing the misleading *"invalid type:
  map, expected tuple struct QuantTuple"* error when given v2 documents
  produced by `tflite-converter` ≥ v0.3.0. A smart constructor now
  discriminates on the authoritative `schema_version` field: `>= 2`
  routes to `DecoderBuilder::with_schema(SchemaV2)`, which supports
  object-form quantization, per-channel quantization, split logical
  outputs, and the full v2 type vocabulary. Legacy documents (no
  `schema_version`, or `schema_version: 1`) continue through the
  unchanged legacy path. The string constructors
  (`new_from_json_str` / `new_from_yaml_str`) already went through the
  v2 path; only the dict constructor was broken. Reference: EDGEAI-1081.

- **Schema v2 `shape` no longer truncates to `[]` when `dshape` is
  omitted.** `squeeze_padding_dims` zipped `shape` against a `keep`
  mask derived from `dshape`. With `dshape` defaulting to empty
  (its `#[serde(default)]` representation for logical outputs that
  omit named dims), `zip` returned an empty iterator and silently
  produced `shape = []`, which then failed `verify_yolo_split_*`
  rank checks with the misleading `Invalid Yolo Split Boxes shape
  []`. The bug only surfaced via `Decoder({...})` and the JSON/YAML
  constructors that lower v2 → legacy; `Decoder.new_from_outputs`
  bypassed the lowering and worked. Two regression tests anchor the
  helper directly and the integration path through
  `to_legacy_config_outputs`.

- **`materialize_segmentations` / `materialize_scaled_segmentations`
  now return `Error::InvalidShape` when `detect.len() !=
  mask_coefficients.len()`,** replacing the fused path's silent
  `zip` truncation and pre-empting the `scratch.logits(N, HW)`
  slice panic in the batched path.

- **`copy_packed_to_padded_dma` validates `src` / `dst` width /
  height / format up front and uses `saturating_mul` consistently
  in error format strings.** The bounds check itself was already
  saturating, but the error path re-multiplied with `*` and
  panicked in debug builds on overflow, turning an intended `Err`
  return into a panic during error reporting.

- **`padded_dma_pitch_for(memory: None)` now respects
  `is_dma_available()`.** Previously the helper treated `None` as
  "caller wants DMA" and routed `load_jpeg` / `load_png` /
  `rotate_flip_to_dyn` into the pitch-padded DMA path
  unconditionally. On Linux systems where DMA isn't available
  (sandboxed CI, missing `/dev/dma_heap`, permission-denied
  containers), this forced `image_with_stride(..., None)` to fail
  allocating DMA instead of falling back to SHM/Mem like
  `image(..., None)` does.

- **`draw_proto_masks_impl` no longer silently returns `Ok(())`
  on shape mismatch.** Rank or `num_protos` mismatch on
  `mask_coefficients` now surfaces `Error::InvalidShape`; only
  the genuine "no detections this frame" case
  (`coeff_shape[0] == 0`) short-circuits to `Ok(())`. Matches the
  GL renderer's behaviour.

- **`PyDecoder::new` schema_version parsing surfaces overflow,
  negatives, and non-numeric values as a Python `RuntimeError:
  invalid schema_version: ...`** instead of silently truncating
  via `as_u64()` + `as u32` or being mapped to `None`.
  `serde_json::from_value::<u32>` does the typed parse directly.

- **Ara-2 CHW dimension ordering in v2 schema merge program.** The
  Ara-2 `tensor_filter` reports physical-tensor dimensions in native
  CHW order rather than NNStreamer's innermost-first convention,
  which caused exact-shape matching in the merge program to miss
  matches and surface as `EIO` errors on v2 schema models with
  protos. Two fixes: (1) `decode_proto()` now also runs the merge
  program when one is compiled (previously only `decode()` did);
  (2) `find_and_dequantize` falls back to element-count matching
  with axis-permutation detection (`find_axis_permutation`) when
  exact-shape lookup fails, transposing the matched tensor into
  the expected layout before dequantization. `execute_merge`,
  `execute_channel_concat`, and `execute_per_scale` use the
  permutation-aware lookup. All 286 existing decoder tests still
  pass; new unit tests cover identity / NCHW↔NHWC / stripped-unit-
  dim / already-used-tensor / no-match cases.

### Not in this release

- GL shader-side per-channel dequantization (CPU handles it; GL
  returns `NotSupported`). Deferred pending a future ticket.
- Continuous perf validation in CI. No FP16-capable CI runner is
  available; local benchmarks are documented in `TESTING.md`.
  Tracked as EDGEAI-1247.
- Runtime CPU-feature detection + dynamic dispatch for richer ISAs
  (aarch64 FEAT_FP16 on non-Apple, x86_64 F16C / FMA / AVX2). The
  default build stays on each target's baseline ISA so a single
  distributed binary remains portable; local benchmarking uses
  `RUSTFLAGS` opt-in per `README.md` / `TESTING.md`. Dynamic dispatch
  is the prerequisite for enabling these ISAs on shipped binaries.

## [0.17.0] - 2026-04-21

### Added

- **`MaskResolution` enum and `resolution` parameter on
  `ImageProcessor.materialize_masks`.** When set to
  `MaskResolution.Scaled(width, height)`, HAL upsamples the full
  proto plane once (correct edge-clamp bilinear) and returns
  per-detection binary `uint8 {0, 255}` masks at the target
  resolution — interchangeable with the existing continuous-sigmoid
  Proto masks via the same `> 127` threshold. Letterbox-aware: when
  `letterbox` is `Some`, `(width, height)` are interpreted as
  original-content pixel dims and the inverse letterbox transform is
  applied during upsample. Resolves the YOLOv8-seg mAP collapse
  observed on Hailo+HAL when per-tile `ImageProcessor.convert()`
  upsampling leaks edge activations across tile boundaries; callers
  currently relying on `decode() + ImageProcessor.convert()` per-tile
  resize should migrate to
  `decode_proto() + materialize_masks(MaskResolution.Scaled)`.
  Reference: EDGEAI-759.

- **HailoRT split-output DFL decode support.** The schema-v2 `boxes`
  logical output with `encoding: dfl` and per-scale physical children
  is now accepted end-to-end. At compile time the decoder extracts
  `reg_max` from the first child (validated uniform across children)
  and pre-computes per-FPN-level anchor grids with the Ultralytics
  `+0.5` centre offset; at decode time the per-scale merge runs a
  numerically stable softmax + weighted-sum + `dist2bbox` per child,
  collapsing the `4 × reg_max` feature axis to 4 xcycwh pixel-
  coordinate channels before concat. The merged `(1, 4, total_anchors)`
  tensor flows through the existing Ultralytics split-decoder
  unchanged. Reference: `HAILORT_DECODER.md`, EDGEAI-759.

- **DFL primitives module (`edgefirst_decoder::decoder::dfl`).**
  Pure-function building blocks — `make_anchor_grid`, `dfl_bins`,
  `softmax_inplace`, `decode_dfl_level` — operating on `&[f32]` so
  they're trivially unit-testable and SIMD-ready. Seven unit tests
  mirror validator-side pytest vectors (uniform/concentrated DFL
  distributions, row-major anchor ordering, large-logit numerical
  stability).

- **Hailo YOLOv8-seg reference fixture
  (`testdata/hailo_yolov8seg_edgefirst.json`).** Canonical schema-v2
  example with three FPN scales (strides 8/16/32), DFL-encoded boxes,
  sigmoid-pre-applied per-class scores, per-scale mask coefficients,
  and NHWC protos. Used by end-to-end numerical-parity tests that
  mirror `scripts/decode_hailo_split.py::test_synthetic` from
  `edgefirst-validator @ feature/DE-823-hailort`.

- **Schema v2 metadata parser (`edgefirst_decoder::schema`).** New
  data-only module implementing the two-layer logical/physical output
  model from the updated `edgefirst.json` specification. Logical outputs
  describe semantics (`encoding`, `score_format`, `normalized`,
  `decoder`); physical children describe quantization mechanics
  (`dtype`, per-channel `quantization`, `stride`, `scale_index`,
  `activation_applied` / `activation_required`). At most one level of
  nesting permitted. Supports all converter decompositions in the spec
  (flat TFLite, ARA-2 `boxes_xy`/`boxes_wh`, Hailo per-scale per-FPN).

- **Parse-time v1 compatibility shim.** `SchemaV2::parse_json` and
  `SchemaV2::parse_yaml` auto-detect legacy metadata (missing
  `schema_version` or `schema_version: 1`) and convert to v2 in memory,
  so the internal decoder only ever sees v2. Files declaring a
  `schema_version` higher than the supported maximum are rejected with
  `DecoderError::NotSupported` instead of being silently parsed against
  the wrong grammar. Rust callers can invoke `SchemaV2::from_v1`
  directly when they already hold a deserialized v1 `ConfigOutputs`.

- **Per-channel quantization support.** `schema::Quantization`
  represents both per-tensor (scalar `scale`) and per-channel (array
  `scale` with `axis`) quantization, matching the ONNX / TFLite
  conventions. Deserializer accepts either scalar or array inline.

- **Explicit `DType`, `Activation`, `BoxEncoding`, `ScoreFormat`
  enums.** Replaces v1's inference-by-shape with explicit metadata so
  that future schema changes (heterogeneous `reg_max`, per-level DFL
  bins, new activations) do not require decoder dispatch changes.

- **`DecoderBuilder::with_schema`.** New builder entry point that
  accepts a `schema::SchemaV2` (parsed from file / JSON / YAML, or
  constructed programmatically) and compiles it into a decoder.
  Validates the schema, derives a `DecodeProgram` for any logical
  outputs with physical children, and downconverts the logical-level
  metadata to the legacy dispatch representation. Flat v2 schemas run
  through the existing decode kernels unchanged; schemas with
  `encoding: dfl` combined with per-scale children are decoded by the
  merge path (see the HailoRT DFL entry above). Flat DFL (no
  children) remains unsupported — the HAL's DFL kernel only runs
  inside the per-scale merge.

- **Physical → logical merge path at decode time.** `Decoder::decode`
  now executes the compiled `DecodeProgram` when present,
  dequantizing physical children with per-tensor `(scale, zp)` and
  producing one `ArrayD<f32>` per logical output. Two merge
  strategies implemented:
  - `ChannelConcat` for channel sub-splits (ARA-2 `boxes_xy` /
    `boxes_wh`): concat along the logical channel axis.
  - `PerScale` for FPN per-scale splits: sort children stride-
    ascending, permute each from its declared layout (NHWC or NCHW
    per its own `dshape`) to canonical `(batch, features, H×W)`,
    concat along the anchor axis, reshape/transpose into the
    logical output shape.

  Duplicate-shape sibling children (the ARA-2 case where `boxes_xy`
  and `boxes_wh` share `[1, 2, 8400]`) are bound in declared child
  order via a used-index list — callers pass tensors positionally in
  schema traversal order until name-keyed decode lands.

- **Schema-driven decoding rejects unsupported features early.**
  `NotSupported`/`InvalidConfig` errors flagged at build time for:
  flat DFL-encoded boxes (no children — the HAL's DFL kernel only
  runs inside the per-scale merge), heterogeneous `reg_max` across
  FPN children, per-channel quant on a split child, missing
  `dshape` on per-scale children, mixed per-scale + channel sub-
  split decompositions on the same logical output.

- **ARA-2 DVM `padding` dim support.** Schema-v2 metadata emitted by
  the ARA-2 converter declares a trailing `padding: 1` axis on most
  logical outputs (e.g. `[1, 4, 8400, 1]` for boxes, `[1, 80, 8400,
  1]` for scores). Both the legacy-config downconversion and the
  merge-program execution now squeeze these axes deterministically
  from `dshape`, so the legacy rank-3 dispatch sees the shapes it
  expects. Verified against real `model.dvm` metadata from
  `edgefirst-studio-ara2` INT8 and INT16 builds (round-trip parse,
  validate, build, decode-smoke all pass).

- **`DecoderBuilder::build` auto-detects schema v2 JSON / YAML.**
  `with_config_json_str` and `with_config_yaml_str` (and therefore the
  Python `Decoder.new_from_json_str` / `new_from_yaml_str` static
  constructors) now route through `SchemaV2::parse_json` /
  `parse_yaml`, so v2 metadata reaches the native `DecodeProgram` merge
  path without a Python-side flattening pass. v1 metadata still builds
  unchanged via the in-memory `from_v1` shim. Validators that previously
  unpacked v2 `boxes_xy` / `boxes_wh` and re-quantized to a shared
  scale on every frame can drop that work and pass the raw
  `edgefirst.json` directly to the HAL.

### Performance

- **`MAX_NMS_CANDIDATES` pre-NMS top-K cap (Ultralytics-aligned, 30 000).**
  At very low score thresholds (e.g. `t=0.01` on YOLOv8 with
  8400 anchors × 80 classes), nearly the full 672 000-entry score grid
  used to feed O(n²) NMS and a per-survivor 32×25 600 mask matmul,
  producing minutes-per-frame decode times on dense images. Both the
  float and quantized split-segdet paths now sort the above-threshold
  candidate list by score and truncate to 30 000 before NMS. Default
  thresholds (≥0.25) almost never reach the cap, so this is a
  silent worst-case improvement, not a behaviour change.

### Fixed

- **`Tensor.from_numpy` panic on pitch-aligned destinations
  (`STRIDES_BUG`).** When `ImageProcessor.create_image` allocates a
  DMA-BUF or PBO buffer whose row stride is rounded up to a 64-byte
  GPU alignment boundary, the mapped backing slice is longer than
  `Image.size` (the logical `width × height × bpp`). The old
  `from_numpy` did a single `copy_from_slice` from a numpy array
  sized off `Image.size` and panicked on the length mismatch — which
  triggered every time `edgefirst-validator` resized YOLOv8-seg
  per-instance masks (mask widths come from box coordinates, almost
  never 64-byte-aligned). `from_numpy` now detects pitch-aligned
  destinations via `Tensor.row_stride`, copies row-by-row into the
  padded buffer, and only raises on genuine shape/dtype mismatches.

### Added

- **`Tensor.row_stride` Python property.** Reports the actual row
  pitch in bytes for image tensors. For images allocated via
  `create_image`, this reflects any DMA pitch-alignment padding
  applied to the row. Lets downstream code distinguish padded from
  unpadded allocations without guessing.

## [0.16.4] - 2026-04-17

### Fixed

- **`draw_decoded_masks` / `draw_proto_masks` now always produce the full
  output frame.** Previously these functions returned `Ok(())` without
  touching `dst` when the detection list was empty, silently relying on
  the caller having pre-cleared the destination — an invariant that is
  nowhere documented and false for recycled buffers in triple-buffered
  display pipelines. The new contract writes `dst` in every case:

  | detections | background | output                               |
  |------------|------------|--------------------------------------|
  | none       | none       | dst cleared to `0x00000000`          |
  | none       | set        | dst ← background                     |
  | set        | none       | masks drawn over cleared dst         |
  | set        | set        | masks drawn over background          |

- **Backend-native base-layer rendering.** Each backend now owns base
  layer production with its appropriate hardware primitive:

  - G2D: `g2d_clear` for empty-frame no-bg, `g2d_blit` for empty-frame
    with bg. The prior release returned `NotImplemented` for every G2D
    call, breaking forced-G2D entirely. G2D still returns
    `NotImplemented` when detections/segmentations are present (no
    rasterizer).
  - OpenGL: `glClear(0)` when no bg; GPU DMA-BUF EGLImage blit when bg
    is DMA-backed; direct `glTexImage2D` upload of bg into the render
    texture when bg is non-DMA memory (previously the non-DMA path
    memcpy'd bg into `dst`, which was then overwritten by the
    subsequent framebuffer readback — a pre-existing latent bug).
  - CPU: buffer fill / memcpy as the terminal fallback.

- **Removed CPU `copy_from_slice` from the accelerated dispatch paths.**
  The old `MaskOverlay::apply_background` helper memcpy'd the background
  through a mapped DMA buffer before delegating to GL/CPU, defeating the
  zero-copy architecture and forcing cache-maintenance ops on both
  surfaces every zero-detection frame. The helper is deleted; GL and G2D
  handle bg with hardware primitives, CPU handles it as a terminal
  fallback only.

- **Auto dispatch prefers G2D for empty frames.** A zero-detection frame
  on a platform with G2D available now completes in a single `g2d_clear`
  or `g2d_blit` op, avoiding GL renderbuffer setup + readback each frame
  in a triple-buffered display loop.

### Tests

- Added a 4-scenario × 4-backend (auto, cpu, opengl, g2d) pixel-verified
  test matrix. Every test pre-fills `dst` with a distinctive dirty
  pattern so any lingering "caller must clear" assumption fails loudly.
  Full suite passes on imx8mp-frdm (Vivante GC7000UL + G2D) and
  imx95-frdm (Mali-G310 + G2D via DPU).

- Updated `test_segmentation_yolo` (CPU + GL) to use
  `MaskOverlay::with_background` instead of pre-loading the camera frame
  into `dst`, matching the new output contract and the pattern used by
  the C API / Python callers.

## [0.16.3] - 2026-04-13

### Fixed

- **Mali Valhall DMA-BUF pitch alignment (i.MX 95).** `eglCreateImageKHR`
  on Mali Valhall (e.g. Mali-G310 on i.MX 95) rejects every DMA-BUF whose
  row pitch is not a multiple of 64 bytes, returning `EGL_BAD_ALLOC`.
  The HAL was gracefully falling through to the non-DMA CPU readback
  path, which is 10–20× slower and indistinguishable from "DMA worked
  but rendered nothing." This affected `draw_decoded_masks` and
  `draw_proto_masks` on i.MX 95 for any canvas whose
  `width × bytes_per_pixel` was not 64-aligned (e.g. crowd-scene canvases
  at 3004×1688 RGBA8 → pitch 12016, 16-aligned, fail). Convert paths
  were unaffected because their source buffers come from
  libcamera/v4l2, which already align to the GPU's preferred pitch.

  `ImageProcessor::create_image` now silently pads the **row stride**
  (not the logical width) so the resulting DMA-BUF satisfies
  `GPU_DMA_BUF_PITCH_ALIGNMENT_BYTES` (64). Following the V4L2 / DRM
  / GStreamer convention, the tensor's logical `width()` / `height()`
  continue to report the user-requested values and the padding is
  carried by `row_stride()` / `effective_row_stride()`. Callers that
  iterate pixel rows must use the stride (not `width × bpp`) for row
  offsets; the CPU mapping spans the full `stride × height` bytes.
  Verified on i.MX 95: crowd canvas (3004×1688 RGBA8) draw drops from
  91 ms → 9.26 ms (~10× faster), with `tensor.width() == 3004` and
  `tensor.effective_row_stride() == 12032`.

  New tensor primitives power this:
  - `Tensor::image_with_stride(width, height, format, row_stride, memory)`
    and `TensorDyn::image_with_stride(...)` allocate a DMA-backed
    image with an explicit row stride that may exceed the natural
    `width × channels × sizeof(T)` pitch. Currently DMA-only and
    packed-formats-only.
  - `DmaTensor::new_with_byte_size` decouples the allocation byte
    count from `shape.product()` so the backing DMA-BUF can be sized
    to `row_stride × height` bytes while the logical shape remains
    `[height, width, channels]`.
  - `DmaMap::new_with_byte_size` exposes the full padded mmap via
    `as_slice()` / `as_mut_slice()` so CPU iteration respects the
    stride without going past the end of the returned slice.
  - `Tensor::map()` now allows CPU mapping of self-allocated strided
    DMA tensors (previously rejected). Foreign strided imports
    (`from_fd` + `set_row_stride`, the V4L2/GStreamer case) continue
    to be GPU-only as before — the external allocator owns the layout
    and HAL cannot validate CPU access expectations.

### Performance

- **`render_yolo_segmentation` per-instance overhead.** The hot inner
  loop of `draw_decoded_masks` paid for four `glTexParameteri` calls,
  a `Vec<u8>` heap allocation + 1 px CPU zero-pad copy, and a
  `glFinish` after every draw. All four are now eliminated or hoisted
  out of the per-instance loop:
  - `setup_yolo_segmentation_pass` runs once before the batch and sets
    program/texture/parameters.
  - The CPU pad is gone; texel-centre UVs (`0.5/w` to `(w-0.5)/w`)
    keep bilinear sampling strictly inside the uploaded mask region.
    The fragment shader's existing `smoothstep(0.5, 0.65)` provides
    the edge antialiasing the pad used to proxy for.
  - Internal format switched from unsized `GL_RED` to sized `GL_R8`.
  - `glFinish` per instance is now branched on `is_vivante`. Vivante's
    immediate-mode driver regresses ~2× without the periodic drain;
    Mali Valhall's TBDR pipeline regresses ~30% *with* it (every
    flush forces a tile store-unload of the framebuffer). The split
    lets each driver win.

  Combined with the alignment fix above, the Kinara `yolov8.rs` example
  on imx95 with `crowd.png` (39 detections) drops Draw stage from
  135.89 ms → ~10 ms end-to-end. imx8mp Vivante crowd Draw is unchanged
  at ~38 ms in this release; further improvement requires the Tier 2-a
  mask pool work (separate effort).

### Added

- **One-time slow-path warning.** `draw_decoded_masks` and
  `draw_proto_masks` now emit a single warn-level log the first time
  they fall back from the DMA fast path to the CPU readback path,
  identifying the call site, the failing setup function, and the
  underlying error. The message specifically calls out Mali's 64-byte
  pitch requirement so the next regression has a direct pointer at the
  cause. Subsequent fallbacks are demoted to debug-level.

- **Trace-level draw-path diagnostics.** Both draw entry points log at
  `log::trace!` level when entering, and report which path was taken
  (DMA fast path / PBO / non-DMA fallback). Gated on
  `log::log_enabled!(Trace)` so the formatting cost is a single
  integer compare when trace logging is disabled.

- **GPU pitch alignment helpers exposed to all language bindings** so
  callers that allocate their own DMA-BUFs (GStreamer plugins, V4L2 ring
  buffers, custom video pipelines) can size them to satisfy Mali's
  64-byte requirement without having to hard-code the constant. The
  helpers all delegate to a single overflow-safe Rust implementation
  that returns the original width unchanged (with a warn-level log) if
  the rounded value would overflow `usize`, so callers can rely on the
  returned width being **at least** the requested width.

  | Language | Symbols |
  | --- | --- |
  | Rust | `edgefirst_image::align_width_for_gpu_pitch`, `edgefirst_image::primary_plane_bpp`, `edgefirst_image::GPU_DMA_BUF_PITCH_ALIGNMENT_BYTES` |
  | C | `hal_align_width_for_gpu_pitch`, `hal_align_width_for_pixel_format`, `hal_gpu_dma_buf_pitch_alignment_bytes` |
  | Python | `edgefirst_hal.align_width_for_gpu_pitch`, `edgefirst_hal.align_width_for_pixel_format`, `edgefirst_hal.gpu_dma_buf_pitch_alignment_bytes` |

  The `*_for_pixel_format` variants in C and Python derive bytes-per-pixel
  from a `HalPixelFormat`/`PyPixelFormat` + dtype so callers don't have
  to remember per-format BPPs. Unit tests cover RGBA8/BGRA8, RGB888,
  Grey/u8, NV12 luma, zero-input edge cases, and overflow-extreme widths
  (up to `usize::MAX`).

- **`mask_benchmark` diagnostic mode.** `MASK_BENCH_DIAG=1` bypasses the
  timing loop and runs a single `draw_decoded_masks` + `draw_proto_masks`
  pair against a real DMA-allocated destination, dumps the rendered
  bytes to `/tmp/mask_decoded.rgba` / `/tmp/mask_proto.rgba`, and reports
  call latency. `MASK_BENCH_DST_W` and `MASK_BENCH_DST_H` env vars
  override the canvas dimensions for reproducing arbitrary caller
  sizing.

- **`bench_mask_pool` POC bench in `gpu-probe`.** Standalone GL-only
  proof-of-concept that compares the per-instance baseline against an
  instanced `GL_TEXTURE_2D_ARRAY` + `glDrawElementsInstanced` path at
  N ∈ {2, 5, 10, 20, 40, 80}. Includes pixel-level cross-validation and
  a separate `readback_640x640_rgba8` measurement. Used for the Tier 2-a
  mask pool design validation.

## [0.16.2] - 2026-04-10

### Fixed

- **C API release packaging — proper SOVERSION symlink chain.** The release
  pipeline now ships the C shared library as a standard GNU/Linux versioned
  symlink chain:

  ```
  libedgefirst_hal.so          → libedgefirst_hal.so.0
  libedgefirst_hal.so.0        → libedgefirst_hal.so.0.16    (name matches DT_SONAME)
  libedgefirst_hal.so.0.16     → libedgefirst_hal.so.0.16.2
  libedgefirst_hal.so.0.16.2   (real file)
  ```

  Previously the release archive contained flat symlinks that all pointed
  directly at the realname file instead of chaining through the MAJOR and
  MAJOR.MINOR levels. `DT_SONAME` inside the ELF remains
  `libedgefirst_hal.so.0` (major only), matching convention used by glibc,
  OpenSSL, zlib, etc., so the dynamic linker resolves dependents through the
  chain at runtime. The SOVERSION rationale is now documented in
  `crates/capi/build.rs`.

## [0.16.1] - 2026-04-08

### Added

- **NV12 DMA-BUF plane configuration tests** — comprehensive test coverage
  for all three NV12 EGL import scenarios: true multiplane (separate
  DMA-BUFs, libcamera style), same-fd multiplane (dup'd fds with offset,
  V4L2/GStreamer style), and contiguous single-fd (UV computed from luma
  geometry). Unit tests verify `DmaImportAttrs` plane resolution and EGL
  attribute serialization; integration tests exercise the full
  `import_image` → `eglCreateImage` → `convert()` render path for each
  scenario and compare pixel output against a contiguous NV12 reference.
  Validated on Mali G310 (i.MX 95), Vivante GC7000UL (i.MX 8MP), and
  V3D 7.1 (RPi5).

### Changed

- **Extracted `DmaImportAttrs` from EGL import path** — the plane
  resolution and EGL attribute-building logic in `create_image_from_dma2`
  is now a standalone `DmaImportAttrs` struct with `from_tensor()` and
  `to_egl_attribs()` methods. This separates the testable attribute
  construction from the actual `eglCreateImage` call. No public API
  change; the struct is module-internal (`pub(super)`).

## [0.16.0] - 2026-04-02

### Changed

- **Test parametrization overhaul (EDGEAI-1219)** — consolidated
  repetitive test code via macros and parametrize decorators while
  expanding coverage:
  - Decoder: 16 tracked segdet tests collapsed into two macro families
    (`real_data_tracked_test!`, `e2e_tracked_test!`), ~950 line reduction.
  - Python: 10 dtype tests replaced with single `@pytest.mark.parametrize`
    `test_dtype` function, ~250 line reduction.
  - C API tests integrated into `make test` via new `test-capi` target.

### Added

- **`Tensor.from_numpy()` method** — type-safe copy from any numpy array
  into a HAL tensor. Accepts all numeric dtypes (uint8 through float64
  and float16). Supports contiguous, strided, and negative-stride arrays
  with three optimized copy paths:
  1. Fully contiguous → `copy_from_slice` (memcpy).
  2. Strided outer with contiguous inner rows → row-by-row memcpy with
     O(n_rows) stride-computed offsets (no element iteration).
  3. Fully strided → per-element copy via ndarray iterator.
  All paths release the GIL and parallelize via rayon above 256 KiB.

- **Tracker benchmark** — `crates/tracker/benches/tracker_benchmark.rs`
  measuring ByteTrack update latency (1/10/50/100 detections),
  100-frame warm-state scenario, and isolated Kalman predict/update.

- **import\_image benchmark** — DMA-BUF import at 1080p/4K resolutions
  for RGBA and NV12 formats. Skips gracefully on non-DMA platforms.

- **PlaneDescriptor stride/offset tests** — import\_image with padded
  stride, aligned stride, NV12 multiplane with offset, stride-too-small
  error case. All DMA-gated.

- **Python mask rendering tests** — `draw_decoded_masks` with empty
  input, multiple boxes, `ColorMode.Instance`, opacity scaling, and
  `draw_masks` fused decode+render path.

- **Error Display tests** — `TensorError`, `ImageError`, `DecoderError`
  Display formatting verified for all constructible variants.

- **Tracker test expansion** — 14 → 38 unit tests. New coverage for
  ByteTrack two-stage matching, builder method effects, degenerate
  inputs, 100-detection scaling. Kalman filter prediction accuracy,
  numerical stability (1000 cycles), gating distance edge cases.

- **MemTensor and ShmTensor unit tests** — both had zero tests. Added
  new/map/reshape/error-path tests for MemTensor and
  new/map/from_fd-roundtrip/reshape tests for ShmTensor.

- **VYUY and NV16 format conversion tests** — added VYUY→Grey,
  VYUY→PlanarRgb, VYUY→NV16, NV16→RGB, NV16→RGBA via existing
  `generate_conversion_tests!` macro.

- **Dequantization ground truth test** — `test_dequant_ground_truth`
  verifies `dequantize_cpu` and `dequantize_cpu_chunked` against
  hand-computed expected values for four (scale, zero_point) combinations
  including i8 boundary values.

### Fixed

- **Python `Tensor.from_fd()` double-close bug** — `from_fd` used
  `OwnedFd::from_raw_fd()` which took ownership of the caller's fd. If
  Python code called `os.close(fd)` afterward (the natural pattern), it
  triggered a double-close; if the fd number was reused before the tensor
  was dropped, the tensor would close an unrelated fd. Now dups the fd at
  the FFI boundary via `BorrowedFd::borrow_raw()` +
  `try_clone_to_owned()`, matching the contract already used by
  `import_image` (Python) and `hal_tensor_from_fd` (C API). Updated
  `.pyi` stub to document the caller-retains-ownership contract.

- **Unstable zero-copy perf assertions** — `test_dma_zero_copy_perf`
  and `test_shm_zero_copy_perf` increased to 50 iterations with 1ms
  noise floor and 1.5× margin to prevent flaky failures on fast
  hardware.

- **Python `.pyi` stub missing from PyPI wheels** — the type stub file
  was excluded from wheels built with `maturin --sdist` because the
  sdist did not include it. Added explicit `[tool.maturin] include` for
  the `.pyi` file. Also fixed a README conflict in the sdist by
  overriding the workspace readme with the crate-local one.

- **fd leak in `from_fd` test** — `tensor_from_fd_func` now closes the
  dup returned by `.fd` after passing it to `from_fd()`, matching the
  caller-retains-ownership contract.

### Removed

- **`Tensor.copy_from_numpy()`** — removed in favor of `from_numpy()`,
  which is a strict superset supporting all numeric dtypes, arbitrary
  tensor shapes, strided arrays, and GIL-released parallel copies.

## [0.15.2] - 2026-04-01

### Fixed

- **Vivante galcore kernel deadlock on multi-thread EGL init** — creating
  multiple `ImageProcessor` instances with the OpenGL backend on separate
  threads caused a kernel-level deadlock on Vivante GC7000UL (i.MX8M Plus).
  Each `GlContext` opened a fresh DRM fd and created an independent EGL
  display; galcore deadlocked when a second DRM fd was opened while the
  first display was active. Fix: share a single EGL display (and its
  backing GBM device / DRM fd) across all `GlContext` instances via a
  process-wide `OnceLock<SharedEglDisplay>` singleton. The display is
  intentionally never terminated (same leak pattern as `EGL_LIB` and
  `SHARED_DRM_FD`). `GL_MUTEX` is retained for serializing GL operations.

- **`probe_egl_displays()` galcore safety** — when a shared EGL display
  already exists, `probe_egl_displays()` now returns only the cached
  display kind instead of opening additional DRM fds (which would trigger
  the galcore deadlock).

### Changed

- `GlContext` no longer owns the EGL display — the `display` field changed
  from `EglDisplayType` (owned enum with GBM device) to `egl::Display`
  (copyable handle from the shared singleton). `GlContext::drop` no longer
  calls `eglTerminate`.

### Added

- `test_probe_then_create_gl_context` — validates that `probe_egl_displays()`
  populates the shared display and subsequent `GLProcessorThreaded::new()`
  reuses it.

- Un-ignored `test_opengl_10_threads` — the shared display fix eliminates
  the Vivante galcore deadlock that caused the hang.

## [0.15.1] - 2026-03-31

### Fixed

- **Multi-thread EGL/GL deadlock** — creating multiple `ImageProcessor`
  instances on separate threads caused SIGSEGV and deadlocks on Vivante
  `galcore` (i.MX8M Plus) and `EGL(NotInitialized)` errors on Broadcom V3D
  (Raspberry Pi 5). Root cause: these GPU drivers are not thread-safe for
  concurrent EGL/GL operations even with independent displays and contexts.
  Added a global `GL_MUTEX` that serializes all OpenGL initialization,
  command dispatch, and teardown across `GLProcessorST` instances. Mali-G310
  (i.MX95) was unaffected but benefits from the safety guarantee.

### Added

- Three multi-thread GPU integration tests:
  `test_multiple_image_processors_same_thread`,
  `test_multiple_image_processors_separate_threads`, and
  `test_image_processors_concurrent_operations` (barrier-synchronized
  concurrent resize across 4 threads). Validated on Vivante GC7000UL,
  Mali-G310, and Broadcom V3D 7.1.10.2.

- `GL_MUTEX` documentation in ARCHITECTURE.md covering problem, solution,
  per-driver behavior, and performance implications.

## [0.15.0] - 2026-03-30

### Added

- **Three-stage segmentation pipeline API** — new `materialize_masks()` on
  `ImageProcessor` exposes CPU mask materialization as a first-class operation,
  enabling `decode_proto` → `materialize_masks` → `draw_decoded_masks` with
  user access to intermediate masks for analytics, IoU computation, or export.
  Mask values are continuous sigmoid confidence (u8 0-255), not binary
  thresholded. Exposed in Rust, Python (`ProtoData`, `ColorMode`,
  `Decoder.decode_proto`, `ImageProcessor.materialize_masks`), and C
  (`hal_decoder_decode_proto`, `hal_proto_data_free`,
  `hal_image_processor_materialize_masks`, `hal_color_mode` enum) APIs.

- **`ColorMode` enum** — controls whether mask colors are assigned by class
  label (`Class`, default), detection index (`Instance`), or track ID
  (`Track`). Added as parameter to `draw_decoded_masks`, `draw_masks`, and
  `draw_masks_tracked` across all API layers.

- **`letterbox` parameter** on `draw_decoded_masks`, `draw_masks`, and
  `draw_masks_tracked` — enables letterbox coordinate unmapping directly in
  the rendering step. Propagated through the GL threaded message channel.

- **Jetson Orin Nano platform** — benchmark data collected and added to
  BENCHMARKS.md; `benchmark_common.py` updated with platform configs.

### Changed

- **Per-texture EGL binding state tracking** — moved EGL binding cache keys
  from three processor-level fields (`last_bound_dst_egl`,
  `last_bound_draw_dst_egl`, `last_bound_src_egl`) onto the `Texture` struct
  itself (`bound_egl_key`). Eliminates cross-path cache invalidation bugs,
  reduces maintenance from 6 manual invalidation sites to 2 helper methods
  (`invalidate_dst_textures`, `invalidate_src_textures`). Fixed latent bug
  where `setup_renderbuffer_non_dma` / `setup_renderbuffer_from_pbo` could
  skip necessary `EGLImageTargetTexture2DOES` calls after non-DMA → DMA
  transition.

- **`EglImageCache::sweep()` returns `bool`**, `evict_lru()` returns `bool`
  and simplified (removed redundant nested `if let`).

- **C API breaking changes** — `hal_image_processor_draw_decoded_masks`,
  `hal_image_processor_draw_masks`, and `hal_image_processor_draw_masks_tracked`
  gain `letterbox` and `color_mode` parameters. Callers must update call sites.

- **BENCHMARKS.md v3.0** — refreshed all benchmarks across 5 platforms with
  v0.15.0 code; hybrid path 1.4-14.2× faster than fused GPU on all platforms.

### Fixed

- **`decode_proto` for detection-only models** — `decode_quantized_proto`,
  `decode_float_proto`, and both tracked variants now properly decode
  detection boxes instead of returning empty `output_boxes` with `Ok(None)`.

- **`Segmentation` doc comment** — corrected from "binary per-instance mask"
  to "continuous sigmoid confidence values quantized to u8".

- **`GLProcessorThreaded` letterbox propagation** — `DrawDecodedMasks` and
  `DrawProtoMasks` message variants now carry the `letterbox` field instead
  of hardcoding `None`.

- **`test_disable_env_var` race condition** — saves/restores
  `EDGEFIRST_FORCE_BACKEND` to prevent interference with parallel tests.

- **C API `materialize_masks` error mapping** — `NoConverter` maps to
  `ENOTSUP` instead of `EIO`.

## [0.14.1] - 2026-03-29

### Added

- **On-target Neutron DMA-BUF inference regression test** (`test_neutron_dmabuf_infer`) —
  new C test that exercises the full HAL write → `hal_invoke()` → output
  validation path over a live Neutron DMA-BUF, with a corresponding
  `make test_neutron_dmabuf_infer` target. Requires
  `NEUTRON_ENABLE_ZERO_COPY=1` and a real delegate + model on target.

- **ARCHITECTURE.md Appendix C: DMA-BUF Identity and Tensor Caching** —
  documents why DMA-BUF fd numbers are unreliable as cache keys (fd numbers
  recycle across buffer pool cycles), `fstat(fd).st_ino` as the correct
  stable identity, `(inode, offset)` keying for multi-plane buffers,
  cache warm-up / steady-state behaviour table (i.MX 95 figures), and
  the reference implementation pattern from `edgefirstcameraadaptor`.
  Bumps ARCHITECTURE.md version 3.0 → 3.1.

### Fixed

- **`DmaTensor::from_fd()` skips DRM attachment for foreign (imported) fds** —
  previously every `from_fd()` call attempted `DRM_IOCTL_PRIME_FD_TO_HANDLE`
  on the imported fd. For fds exported by other kernel drivers (e.g. the
  Neutron NPU), this ioctl fails because the fd is not owned by the DRM
  device; the resulting error was silently ignored but added unnecessary ioctl
  overhead on every import. Foreign fd cache coherency is the responsibility
  of the exporting kernel driver. (`crates/tensor/src/dma.rs`)

- **`DmaTensor::try_clone()` preserves imported/owned distinction** —
  cloning an imported `DmaTensor` now consistently produces another imported
  tensor (no DRM attachment), matching the semantics of `from_fd()`.

## [0.14.0] - 2026-03-28

### Added

- **`HalCameraAdaptorFormatInfo`** (EDGEAI-1189) — new struct added to the
  camera adaptor delegate ABI that describes a camera adaptor's channel
  mapping and V4L2 FourCC code: `input_channels` (`int`),
  `output_channels` (`int`), and `fourcc` (`char[8]`, NUL-terminated V4L2
  FourCC string, at most 4 bytes + NUL). Populated by the delegate's
  `hal_camera_adaptor_get_format_info()` callback.

- **YOLO-SEG 2-way split decoder** (`ModelType::YoloSegDet2Way`) — supports
  TFLite INT8 segmentation models with 3 outputs: a combined detection tensor
  `[1, nc+4, N]` (boxes + scores), a separate mask-coefficient tensor
  `[1, 32, N]`, and a prototype-mask tensor `[1, H/4, W/4, 32]`.  The
  builder auto-selects this variant when `Detection` + `MaskCoefficients` +
  `Protos` outputs are provided.  Supported in all decode paths (float,
  quantized, and proto variants), including all tracked decode paths
  (`decode_tracked_quantized`, `decode_tracked_float`,
  `decode_tracked_quantized_proto`, `decode_tracked_float_proto`, and the
  public `decode_tracked` / `decode_proto_tracked` wrappers).

- **`MaskOverlay` compositing options** for `draw_decoded_masks()` and
  `draw_proto_masks()` — new `overlay` parameter with two controls:
  - `background: Option<&TensorDyn>` — when set, copies the background
    image into `dst` before compositing masks, allowing masks to be
    rendered over a separate frame.
  - `opacity: f32` (default `1.0`) — scales the alpha of every rendered
    mask and bounding box color; `0.5` produces semi-transparent overlays.

  Available in Rust, Python (`background=None, opacity=1.0` keyword args
  on `ImageProcessor.draw_masks()` and `ImageProcessor.draw_decoded_masks()`),
  and C (`hal_image_processor_draw_masks()` gains `background` and
  `opacity` params). All 7 GL fragment shaders updated with `uniform float
  opacity`.

- **GLES 3.1 context upgrade** — EGL context creation now requests
  GLES 3.1 (compute shaders) with automatic fallback to 3.0.

### Changed

- **`ImageProcessorTrait::draw_decoded_masks()` and `draw_proto_masks()`** gain a
  new `overlay: MaskOverlay<'_>` parameter. Implementors must update their
  trait impls. Pass `MaskOverlay::default()` for backward-compatible
  behaviour.

- **Fused `draw_masks` moved from Decoder to ImageProcessor** — the fused
  decode+render path is now owned by ImageProcessor (which owns the GPU).
  - **Python**: `Decoder.draw_masks()` removed. Use
    `ImageProcessor.draw_masks(decoder, model_output, dst, ...)`.
    The method now accepts an optional `tracker=` keyword argument for
    tracked inference. `decoder.decode()` now accepts `List[Tensor]`
    (previously `List[np.ndarray]`).
  - **C API**: `hal_decoder_draw_masks()` and `hal_decoder_decode_tracked_draw_masks()`
    removed. Use `hal_image_processor_draw_masks()` and
    `hal_image_processor_draw_masks_tracked()` (processor is now the
    first parameter).
  - **Rust**: Trait methods were renamed (`draw_masks` → `draw_decoded_masks`,
    `draw_masks_proto` → `draw_proto_masks`) and gained an `overlay` parameter.

- **C API `hal_image_processor_draw_masks()`** gains `background`
  (`const hal_tensor*`, pass `NULL` for none) and `opacity` (`float`, pass
  `1.0` for none) parameters. Existing C callers must update.

### Performance

- **Fused dequant+matmul kernel** for `materialize_segmentations()` —
  computes `mask_coeff @ protos` directly from the i8 proto tensor without
  allocating a 3.1 MB f32 copy. Includes fast sigmoid approximation
  (~10× faster than libm `expf`) and 4-way loop unrolling.
  Hybrid path speedup: 1.25–1.34× across all targets.

- **Zero-copy i8 proto extraction** — `extract_proto_data_quant()` uses
  `TypeId` specialization to avoid per-element `as_()` conversion when
  the proto tensor is already `i8`; uses flat `to_owned()` memcpy instead.

- **`SendablePtr` for `ProtoData`** in the GL threaded path — eliminates
  an 819 KB–3.3 MB deep clone per frame.

- **`glTexSubImage3D` fast path** — proto texture dimensions are tracked;
  reuses the existing GL texture object when dimensions match (every frame
  after the first), avoiding driver-side reallocation.

- **Cached opacity uniform** — skips 28 redundant GL state changes per
  frame on the default `opacity=1.0` path.

- **GLES 3.1 compute shader for HWC→CHW proto repack** — opt-in via
  `EDGEFIRST_PROTO_COMPUTE=1`. Uploads HWC i8 data to an SSBO and
  transposes to `GL_TEXTURE_2D_ARRAY` via compute dispatch. 2.2–2.4×
  speedup on the fused GL proto path (imx8mp, imx95).

### Removed

- **`decode_masks` / `decode_masks_atlas` atlas-based mask readback path** —
  removed the entire atlas decode pipeline which was too slow on embedded
  targets (435 ms on imx8mp Vivante GC7000UL). This removes:
  - `hal_decoder_decode_masks()` C API function
  - `Decoder.decode_masks()` Python method and type stub
  - `ImageProcessorTrait::decode_masks_atlas()` Rust trait method
  - `MaskRegion` and `MaskResult` types
  - Three GL logit-threshold shaders (`proto_mask_logit_*`)
  - Mask FBO, PBO, and atlas rendering infrastructure in the GL backend
  - `bench_decode_masks_atlas` benchmark

  Use `draw_proto_masks()` for GPU-accelerated mask overlay, or
  `materialize_segmentations()` + `draw_decoded_masks()` for the hybrid
  CPU decode path.

- **Python static helper methods on `Decoder`** — the following static/class
  methods have been removed. Use the `Decoder` instance API instead:
  - `Decoder.decode_yolo_det()`
  - `Decoder.decode_yolo_segdet()`
  - `Decoder.decode_modelpack_det()`
  - `Decoder.decode_modelpack_det_split()`
  - `Decoder.dequantize()`
  - `Decoder.segmentation_to_mask()`

- **`ArrayViewDQuantized` made private** (`pub(crate)`) — use the `TensorDyn`
  API for all decode inputs. Downstream crates that referenced
  `ArrayViewDQuantized` directly must migrate to `TensorDyn`.

### Migration Guide

This section summarises all breaking changes introduced in this release and
shows before/after code for each one.

#### Python

```python
# --- decode() input type changed ---
# Before: decoder.decode([np_array0, np_array1])
# After:  decoder.decode([hal_tensor0, hal_tensor1])   # List[Tensor]

# --- draw_masks moved from Decoder to ImageProcessor ---
# Before: decoder.draw_masks(outputs, processor, dst)
# After:  processor.draw_masks(decoder, outputs, dst)
# With tracking:
#         processor.draw_masks(decoder, outputs, dst, tracker=tracker)

# --- decode_masks() removed ---
# Before: decoder.decode_masks(outputs, processor)
# After:  decoder.decode(outputs)  # mask data is part of the decode() result

# --- Static methods removed ---
# Before: Decoder.decode_yolo_det(outputs, ...)
#         Decoder.decode_yolo_segdet(outputs, ...)
#         Decoder.decode_modelpack_det(outputs, ...)
#         Decoder.decode_modelpack_det_split(outputs, ...)
#         Decoder.dequantize(tensor)
#         Decoder.segmentation_to_mask(seg)
# After:  Use the Decoder instance API:
#         decoder = Decoder(config, score_threshold, iou_threshold)
#         boxes, segs = decoder.decode(outputs)
```

#### C

```c
/* --- draw_masks moved to ImageProcessor --- */
/* Before: hal_decoder_draw_masks(decoder, processor, outputs, n, dst, &boxes); */
/* After:  hal_image_processor_draw_masks(processor, decoder, outputs, n, dst,
                                          NULL, 1.0, &boxes);
   (new background + opacity params; pass NULL and 1.0 for old behaviour)      */

/* --- Tracked draw_masks also moved --- */
/* Before: hal_decoder_decode_tracked_draw_masks(decoder, tracker, ts, processor, ...); */
/* After:  hal_image_processor_draw_masks_tracked(processor, decoder, tracker, ts, ...); */

/* --- decode_masks removed --- */
/* Before: hal_decoder_decode_masks(decoder, processor, outputs, n, w, h,
                                    &boxes, &masks);                            */
/* After:  hal_decoder_decode(decoder, outputs, n, &boxes, &segs);             */
```

#### Rust

```rust
// --- Trait method renames (ImageProcessorTrait implementors) ---
// draw_masks       → draw_decoded_masks
// draw_masks_proto → draw_proto_masks
// Both gain an `overlay: MaskOverlay<'_>` parameter.
// Pass MaskOverlay::default() for backward-compatible behaviour.

// --- New primary API on ImageProcessor ---
// processor.draw_masks(&decoder, &outputs, &mut dst, overlay)

// --- Decoder now accepts TensorDyn ---
// Before: decoder.decode(&[&array_view_dquantized, ...], &mut boxes, &mut masks)
// After:  decoder.decode(&[&tensor0, &tensor1], &mut boxes, &mut masks)
// (previously required ArrayViewDQuantized / ArrayViewD<T>)

// --- ArrayViewDQuantized is now pub(crate) ---
// Use TensorDyn API instead. ArrayViewDQuantized is no longer part of the
// public API surface.
```

## [0.13.2] - 2026-03-26

### Fixed

- GL destination EGLImage renderbuffer path added to fix `GL_OUT_OF_MEMORY` (0x505) on non-dma_heap DMA-BUF buffers (e.g. Neutron NPU on i.MX 95). In 0.13.x the default remains the texture path for compatibility; set `EDGEFIRST_OPENGL_RENDERSURFACE=1` to opt in. This will become the automatic default on supported platforms in a future release after broader testing.
- Allow CPU mapping of offset DMA tensors for G2D I8 post-processing at non-zero buffer offsets
- DrmAttachment failure log level: warn for self-allocated buffers, debug for imported (external) buffers

## [0.13.1] - 2026-03-26

### Fixed

- DMA-BUF `plane_offset` not applied in G2D and OpenGL destination paths
- Validate row stride is a multiple of bytes-per-pixel in G2D

## [0.13.0] - 2026-03-25

### Added

- **Integrated object tracking in decoder** (`decode_tracked`) — fused
  decode+track pipeline that applies ByteTrack multi-object tracking to
  decoded detections, maintaining persistent track IDs across frames with
  Kalman-filtered location smoothing. Available across all language bindings:

  | Layer | New APIs |
  |-------|----------|
  | Rust | `decode_tracked_quantized()`, `decode_tracked_float()`, `decode_tracked_quantized_proto()`, `decode_tracked_float_proto()` |
  | C | `hal_decoder_decode_tracked()`, `hal_decoder_decode_tracked_draw_masks()` |
  | Python | `Decoder.decode_tracked()` |

- **ByteTrack tracker API** — standalone tracker with configurable confidence
  thresholds, IOU matching, and track lifespan. New types `TrackInfo` (UUID,
  smoothed location, timestamps, update count) and `ActiveTrackInfo` (track
  info + raw detection). Available in Rust, C (`hal_bytetrack_*` functions),
  and Python (`ByteTrack` class).

- **Delegate DMA-BUF API type definitions** (EDGEAI-1189) — C ABI contract
  for zero-copy NPU integration. Defines `hal_dmabuf_tensor_info` struct
  (96 bytes, no padding on LP64) and function signatures for delegate
  implementors: `hal_dmabuf_is_supported()`, `hal_dmabuf_get_tensor_info()`,
  `hal_dmabuf_sync_for_device()`, `hal_dmabuf_sync_for_cpu()`. Forward-
  compatible via `info_size` parameter. Types only — function implementations
  are provided by delegate libraries (e.g. `edgefirst-tflite`).

### Fixed

- Panics, null dereference, and unsafe implementations identified during
  code review of the tracker integration (EDGEAI-1022)

## [0.12.0] - 2026-03-24

### Added

- **Row stride and plane offset for DMA-BUF tensors** — tensors from
  `import_image` now carry per-plane stride and offset metadata, propagated
  end-to-end into EGL `DMA_BUF_PLANE*_PITCH` / `PLANE*_OFFSET` attributes.
  This enables correct GPU rendering of V4L2 buffers with row padding
  (e.g. `bytesperline=2048` on a 1920-wide frame). New APIs:

  | Layer | New APIs |
  |-------|----------|
  | Rust | `set_row_stride()`, `with_row_stride()`, `effective_row_stride()`, `set_plane_offset()`, `plane_offset()` |
  | C | `hal_plane_descriptor_set_stride()`, `hal_plane_descriptor_set_offset()`, `hal_tensor_row_stride()` |
  | Python | `import_image(..., stride=, offset=, chroma_stride=, chroma_offset=)` |

  Changing the pixel format to a different value via `set_format()` clears
  stored stride and offset; re-setting the same format preserves both.
  `Tensor::map()` rejects strided or offset tensors to prevent incorrect
  CPU access on padded buffers.

- **VYUY pixel format** (`PixelFormat::Vyuy`) — packed YUV 4:2:2 with VYUY
  byte order. Available in Rust, C (`HAL_PIXEL_FORMAT_VYUY`), and Python.
  Note: EGL DMA-BUF import produces incorrect output on Vivante (~0.28
  SSIM); the GL backend auto-falls back to the CPU/G2D path for this format.

- **Software OpenGL renderer rejection** — the GL backend detects
  llvmpipe/softpipe/swrast at init and returns `Error::NotSupported`,
  causing the auto-detection fallback chain to select CPU or G2D instead.

- **GL thread panic safety** — the OpenGL worker thread now wraps all
  message handlers in `catch_unwind`. A caught panic sets a `poisoned` flag;
  all subsequent GL calls return `Error::Internal` instead of hanging.

- **C API preprocessing benchmark** (`bench_preproc.c`) — reference for
  GStreamer/V4L2 integrators covering seven DMA-BUF import patterns, a
  format conversion matrix, and a two-stage chained pipeline.

### Removed

- **`hal_tensor_from_planes()`** — use `hal_import_image()` with separate
  `hal_plane_descriptor_new()` descriptors instead. The new API supports
  per-plane stride/offset and is processor-aware (EGL cache compatible).

### Changed

- **Contiguous NV12 UV offset is stride-aware** — the UV plane byte offset
  for single-fd NV12 is now `effective_row_stride() * height` instead of
  `width * height`, fixing corrupted chroma on padded buffers.

- **Multiplane `import_image` rejects unsupported dtypes** — only `U8` and
  `I8` are valid for multiplane NV12 imports; other dtypes return
  `Error::NotSupported` instead of silently producing a wrong-type tensor.

### Fixed

- **NV12 UV sampling incorrect for padded buffers** — V4L2 buffers with
  stride > width caused corrupted chroma because the UV plane offset passed
  to EGL was computed from width, not from the actual stride.

- **`hal_import_image` double-free** — passing the same pointer as both
  `image` and `chroma` caused UB. Now returns `EINVAL`.

## [0.11.0] - 2026-03-22

### Added

- **Zero-copy external buffer import** (`import_image`) across Rust, C,
  and Python APIs. Enables GPU rendering directly into a caller-owned
  DMA-BUF — eliminating the `memcpy` between HAL's output buffer and an
  NPU delegate's input buffer. Supports per-plane stride and offset for
  padded allocators (V4L2, GStreamer). The caller retains ownership of
  the fd; HAL borrows it via `dup(fd)`.

  **Rust:**
  ```rust,ignore
  use edgefirst_tensor::PlaneDescriptor;
  let pd = PlaneDescriptor::new(vx_fd.as_fd())?.with_stride(bytesperline);
  let mut dst = processor.import_image(pd, None, 640, 640, PixelFormat::Rgb, DType::U8)?;
  processor.convert(&src, &mut dst, Rotation::None, Flip::None, Crop::letterbox())?;
  ```

  **Python:**
  ```python
  dst = processor.import_image(vx_fd, 640, 640, ef.PixelFormat.Rgb, stride=bytesperline)
  processor.convert(src, dst)
  ```

  **C:**
  ```c
  struct hal_plane_descriptor *pd = hal_plane_descriptor_new(vx_fd);
  hal_plane_descriptor_set_stride(pd, bytesperline);
  struct hal_tensor *dst = hal_import_image(proc, pd, NULL,
                                             640, 640,
                                             HAL_PIXEL_FORMAT_RGB, HAL_DTYPE_U8);
  ```

  Returns `Error::NotSupported` if the fd is not DMA-backed (e.g. POSIX
  shm fd), ensuring the zero-copy contract is enforced at the API boundary.

- **Tensor pixel-format metadata** — `TensorDyn::set_format()` and
  `TensorDyn::with_format()` attach a `PixelFormat` to any tensor,
  enabling `convert()` to use raw tensors created via `from_fd()` or
  `Tensor::new()` as image destinations without going through
  `create_image()`. Shape validation ensures the format matches the
  tensor dimensions. Available in Python (`Tensor.set_format()`) and
  C (`hal_tensor_set_format()`).

- **DMA-BUF fd accessors** — `TensorDyn::dmabuf()` (borrows the fd) and
  `TensorDyn::dmabuf_clone()` (returns an owned duplicate) for exporting
  HAL-allocated DMA-BUF buffers to external consumers.
  `Tensor::<T>::dmabuf()` provides the same on typed tensors. Available
  in Python (`Tensor.dmabuf_clone()`) and C (`hal_tensor_dmabuf_clone()`).

  Use case: HAL allocates via `create_image()`, consumer imports the fd:
  ```rust,ignore
  let hal_dst = processor.create_image(640, 640, PixelFormat::Rgb, DType::U8, None)?;
  let fd = hal_dst.dmabuf_clone()?;  // Error if not DMA-backed
  delegate.register_buffer(fd)?;
  ```

- PyPI README (`crates/python/README.md`) with quick-start, zero-copy
  external buffer examples, and platform support matrix

### Removed

- **`hal_image_processor_convert_ref`** — removed from Rust, C header, and
  ARCHITECTURE.md. This function was redundant with the `hal_tensor_set_format()`
  + `hal_image_processor_convert()` two-step and had been a recurring source of
  safety bugs (use-after-free in v0.9, unsound `ptr::read`/`ManuallyDrop` in
  v0.10.0). Callers should use:
  ```c
  hal_tensor_set_format(dst, format);
  hal_image_processor_convert(proc, src, dst, rotation, flip, crop);
  ```

### Fixed

- Corrected errno mapping for `hal_import_image`: `InvalidShape` / `NotAnImage`
  and `Tensor(InvalidArgument/InvalidShape/ShapeMismatch)` map to `EINVAL`
  (not `EIO`); `UnsupportedFormat` / `NotSupported` map to `ENOTSUP`

## [0.10.0] - 2026-03-20

### Changed

- **BREAKING: Unified Tensor API** — `TensorImage` removed from all APIs.
  The `Tensor` type is now the single tensor type across Rust, C, and Python.
  - **Python**: `TensorImage(w, h, fmt)` → `Tensor.image(w, h, fmt)`;
    `TensorImage.load()` → `Tensor.load()`; `FourCC` → `PixelFormat`
  - **C**: `hal_tensor_image_*` functions replaced by `hal_tensor_*` equivalents
    (e.g., `hal_tensor_new_image()`, `hal_tensor_load_image()`,
    `hal_tensor_width()`, `hal_tensor_pixel_format()`);
    `HalTensorImage` removed — use `HalTensor` for all tensors
  - **Rust**: `TensorDyn` is the unified type-erased tensor;
    `PyTensor` and `HalTensor` now wrap `TensorDyn` directly

### Added

- `TensorDyn::new()`, `TensorDyn::from_fd()`, `TensorDyn::size()`,
  `TensorDyn::memory()`, `TensorDyn::reshape()`, `TensorDyn::clone_fd()`
  methods for complete type-erased tensor operations
- `HalDtype::F16` variant in C API for float16 tensor support
- NV12 even-height validation in `Tensor::image()`
- Semi-planar shape constraint validation in `Tensor::set_format()`
- **`dtype` parameter on `create_image()`** across Rust, C, and Python APIs.
  Supports `DType::I8` / `"int8"` for direct signed int8 tensor output;
  PBO-backed images support `u8` and `i8` byte-sized types, other dtypes
  prefer DMA-buf when available and fall back to system memory
- **Int8 GPU shaders** for all GL render paths (DMA, non-DMA, non-DMA
  planar, PBO-to-PBO). The fragment shader applies XOR 0x80 bias on the
  GPU, eliminating the CPU readback + XOR post-pass for ~2× faster int8
  letterbox pipeline on GPU-capable platforms
- Comprehensive `trace`-level logging in the convert dispatch path for
  profiling backend selection and per-stage timing
- **Dual Python wheel builds** (`abi3-py311` and `abi3-py38`). Python 3.11+
  users get zero-copy buffer protocol support; Python 3.8–3.10 users get a
  compatible fallback. Pip automatically selects the best wheel

- **C logging API** (`hal_log_init_file`, `hal_log_init_callback`) —
  two new C functions for initialising HAL logging from C/C++ callers.
  `hal_log_init_file(FILE*, HalLogLevel)` writes formatted log lines to a
  `FILE*` (typically `stderr`).
  `hal_log_init_callback(HalLogCallback, void*, HalLogLevel)` routes
  each log record to a user-supplied callback, enabling integration with
  GStreamer, syslog, or other logging frameworks. Only the first call per
  process takes effect; subsequent calls return `-1` with `errno = EALREADY`

### Fixed

- EGL image cache evict-before-create causing unnecessary cache churn
  and potential fd accumulation on GREY format fallback
- Use-after-free in `hal_image_processor_convert_ref` (replaced
  `Box::from_raw` with `ptr::read` + `ManuallyDrop`)
- Missing `return Ok(())` in stable `normalize_to_float_16` RGBA path
  that caused double-processing
- Clippy `iflet_redundant_pattern_matching` and `collapsible_match` lints
- Broken `FourCC` imports and variant casing in Python tests
- Stale `.display()` calls in G2D tests and duplicate `.as_u8()` in GL tests
- Int8 letterbox bias on all four GL render paths — `glClear` bypasses the
  fragment shader, so `crop.dst_color` must be XOR'd on the CPU side before
  calling `glClearColor`
- Alpha-channel preservation in CPU and G2D int8 XOR bias — now skips
  alpha bytes for Rgba/Bgra formats, matching GL shader behavior
- GL auto-backend priority: OpenGL is now preferred over G2D when both
  are available
- Pinned Rust toolchain versions in CI to prevent profraw format corruption
  across build/coverage-processing jobs; `--failure-mode=all` for
  `llvm-profdata merge` to skip corrupted profraw files from GPU driver
  crashes

## [0.9.1] - 2026-03-10

### Added

- **BGRA destination format**: `create_image()` and `convert()` now accept
  BGRA as a destination format for Cairo/Wayland compositing (ARGB32 on
  little-endian). Supported natively on OpenGL (via `GL_BGRA`) and G2D
  (`G2D_BGRA8888`); CPU backend uses R/B channel swizzle after RGBA
  conversion. Available in Rust (`PixelFormat::Bgra`), Python (`PixelFormat.Bgra`),
  and C (fourcc `"BGRA"`). `draw_masks()` and `draw_masks_proto()` support
  BGRA destination images on the OpenGL backend; CPU mask rendering
  accepts only RGBA/RGB destinations.

- **`EDGEFIRST_FORCE_BACKEND` environment variable**: forces `ImageProcessor`
  to initialize only the specified backend (`cpu`, `g2d`, or `opengl`) with
  no fallback chain. Useful for benchmarking individual backends in isolation.

- **Hybrid CPU+GL mask rendering path**: `draw_masks_proto()` now materializes
  segmentations on CPU via `materialize_segmentations()` then composites via
  OpenGL, which is 2.5–27× faster than the previous full-GPU path across
  tested platforms (imx8mp, imx95, rpi5, x86).

- **`CPUProcessor::materialize_segmentations()`**: new public method that
  computes per-detection segmentation masks from raw prototype data without
  rendering them onto an image.

- **Platform benchmark infrastructure**: migrated all benchmarks from Divan to
  `edgefirst-bench` with JSON output support (`BenchSuite`), added dedicated
  benchmark binaries (`tensor_benchmark`, `pipeline_benchmark`,
  `mask_benchmark`, `decoder_benchmark`, `opencv_benchmark`), and added
  benchmark data collection scripts and `BENCHMARKS.md` results document.

- **Test coverage for new APIs**: 21 new tests covering NORM_LIMIT regression
  (protobox), `materialize_segmentations`, `EDGEFIRST_FORCE_BACKEND` env var,
  hybrid mask path error handling, `decode_*_proto` functions, and GL smoke
  tests.

### Fixed

- **YOLO NORM_LIMIT too restrictive**: relaxed `NORM_LIMIT` from 1.01 to 2.0
  in `protobox()` to allow YOLO models that legitimately predict bounding box
  coordinates slightly > 1.0 for objects near frame edges. Coordinates > 2.0
  still return `InvalidShape` to catch un-normalized pixel-space boxes.

### Changed

- ARCHITECTURE.md updated to v2.6: documents hybrid mask path, benchmark
  infrastructure, and `EDGEFIRST_FORCE_BACKEND` env var
- README.md updated with benchmarking section and quick-reference commands

## [0.9.0] - 2026-03-04

### Added

- **`hal_decoder_draw_masks()` C API function**: fused decode+render path
  that mirrors the Python `Decoder.draw_masks()` binding — takes decoder,
  processor, raw model outputs, and destination image; returns rendered overlay
  and detection boxes in a single call. Internally selects proto-based GPU
  matmul path for seg models, with automatic fallback to decoded-mask rendering
  for detection-only models.

- **`hal_decoder_decode_masks()` C API function**: decodes segmentation model
  outputs and returns per-detection pixel masks at the specified output
  resolution. Mirrors the Python `Decoder.decode_masks()` binding.

- **PBO (Pixel Buffer Object) tensor backend** (`edgefirst-tensor`):
  `PboTensor<T>` provides GPU-native buffer storage for platforms where DMA-buf
  is unavailable (e.g. NVIDIA desktop GPUs). PBO tensors are managed by the
  OpenGL thread via a `WeakSender` channel that allows clean shutdown without
  blocking on orphaned tensors.

- **`ImageProcessor::create_image()`** factory method that probes GPU
  capabilities at initialization and selects the optimal memory backend:
  DMA-buf > PBO > heap memory. This is now the preferred way to allocate
  images for use with `convert()`. Available in Rust, Python
  (`ImageProcessor.create_image()`), and C
  (`hal_image_processor_create_image()`).

- **PBO convert paths** for all source/destination combinations:
  `convert_pbo_to_pbo()` (both PBO), `convert_any_to_pbo()` (Mem/DMA source
  to PBO destination), and `convert_pbo_to_mem()` (PBO source to Mem
  destination). All paths use direct GL buffer bindings
  (`GL_PIXEL_UNPACK_BUFFER` / `GL_PIXEL_PACK_BUFFER`) to avoid the deadlock
  that would occur if the GL thread called `tensor.map()` on a PBO tensor.

- **`hal_image_processor_create_image()`** C API function with documentation,
  null-safety checks, and errno-based error reporting

- **Python `ImageProcessor.create_image()`** method with format parameter
  defaulting to RGBA

- Python tests: `test_create_image`, `test_create_image_formats`,
  `test_create_image_convert`, `test_create_image_roundtrip`

- C API tests: `test_image_processor_create_image`,
  `test_image_processor_create_image_null_params`,
  `test_image_processor_create_image_convert`

- Rust integration test: `test_convert_pbo_to_pbo` exercising PBO-to-PBO
  conversion with SSIM comparison against CPU reference

### Fixed

- **GL thread shutdown hang**: `GlPboOps` used a strong `Sender` clone that
  kept the GL thread's message channel alive after `GLProcessorThreaded` was
  dropped, causing `handle.join()` to block indefinitely. Changed to
  `WeakSender` so the channel closes when the last `ImageProcessor` reference
  is dropped.

- **PBO-to-PBO deadlock**: `convert_pbo_to_pbo()` called `draw_src_texture()`
  which invoked `tensor.map()` on the GL thread, sending a message back to
  itself. Added `draw_src_texture_from_pbo()` that binds the source PBO as
  `GL_PIXEL_UNPACK_BUFFER` with a NULL `glTexImage2D` pointer for zero-copy
  upload.

- **Mixed PBO/Mem deadlock**: `convert_dest_non_dma()` called
  `dst.tensor().map()` on the GL thread for PBO destinations. Added dedicated
  `convert_any_to_pbo()` and `convert_pbo_to_mem()` methods that use GL buffer
  bindings instead of tensor mapping.

### Changed

- **Mask API renamed for clarity** — API names now use consistent verbs:
  `decode` = get mask data back, `draw` = overlay onto image. The compound
  names that accumulated during iterative optimization have been replaced
  with shorter, intent-revealing names across all language bindings:

  **Renamed methods:**

  | Layer | Old Name | New Name |
  |-------|----------|----------|
  | Rust trait | `render_from_protos()` | `draw_masks_proto()` |
  | Rust trait | `render_to_image()` | `draw_masks()` |
  | Rust trait | `render_masks_from_protos()` | `decode_masks_atlas()` |
  | Rust enum | `ImageRenderProtos` | `DrawMasksProto` |
  | Rust enum | `ImageRender` | `DrawMasks` |
  | Rust enum | `RenderMasksFromProtos` | `DecodeMasksAtlas` |
  | Python `Decoder` | `decode_and_render()` | `draw_masks()` |
  | Python `ImageProcessor` | `render_to_image()` | `draw_masks()` |
  | C API | `hal_image_processor_render_to_image()` | `hal_image_processor_draw_masks()` |

  **New methods (no previous equivalent):**

  | Layer | New Name |
  |-------|----------|
  | Python `Decoder` | `decode_masks()` |
  | C API | `hal_decoder_draw_masks()` |
  | C API | `hal_decoder_decode_masks()` |

  **Migration guide:**
  - **Python users**: rename `decoder.decode_and_render(...)` →
    `decoder.draw_masks(...)` and `processor.render_to_image(...)` →
    `processor.draw_masks(...)`; `decoder.decode_masks(...)` is new
  - **C users**: rename `hal_image_processor_render_to_image()` →
    `hal_image_processor_draw_masks()`; `hal_decoder_draw_masks()` and
    `hal_decoder_decode_masks()` are new
  - **Rust users**: rename `render_from_protos()` → `draw_masks_proto()`,
    `render_to_image()` → `draw_masks()`, and
    `render_masks_from_protos()` → `decode_masks_atlas()` on `ImageProcessorTrait`
    implementors

- **`Decoder.decode_masks()` return type changed** — now returns individual
  per-detection masks as `List[ndarray]` (each shape `(H, W)`, uint8) instead
  of the raw atlas tuple. The atlas packing is now an internal optimization.

- ARCHITECTURE.md updated to v2.4: documents PBO tensor architecture,
  `create_image()` backend selection, PBO convert dispatch table, and
  `WeakSender` shutdown design

- README.md updated: `create_image()` presented as preferred image allocation
  method with usage guidance for Rust, Python, and C; DMA-buf permission
  requirements; platform GPU support table

## [0.8.0] - 2026-02-24

### Added

- GPU segmentation mask atlas rendering: `decode_masks()` Python binding and
  `render_mask_atlas()` on `ImageProcessorTrait` with GL, CPU, and G2D (stub)
  backends — renders all masks in a single GPU pass with one PBO readback,
  eliminating CPU mask computation and per-mask GL resize roundtrips
- EGL display probe and override API: `probe_egl_displays()`, `EglDisplayKind` enum,
  `EglDisplayInfo` struct, and `ImageProcessor::with_config()` constructor in Rust;
  `EglDisplayKind`, `EglDisplayInfo`, `probe_egl_displays()`, and
  `ImageProcessor(egl_display=...)` in Python — enables selecting or avoiding specific
  EGL display types on problematic hardware (e.g. Vivante GBM on i.MX8)
- Python API for programmatic decoder configuration (EDGEAI-774): `DecoderType`,
  `DecoderVersion`, `DimName` enums, `Output` class with factory methods
  (`detection`, `boxes`, `scores`, `protos`, `segmentation`, `mask_coefficients`,
  `mask`), and `Decoder.new_from_outputs()` constructor
- Decoder builder API with programmatic output configuration and C API refactoring
  to opaque `hal_decoder_params` pattern with setter functions
- `yolov8` serde alias for `DecoderType::Ultralytics` so old model metadata
  with `decoder: yolov8` deserializes without migration
- Dict-format `dshape` deserialization in decoder configs: accepts both
  array-of-single-key-dicts (`[{"batch": 1}, ...]`) and array-of-tuples formats
- Segmentation pipeline comparison script (`example_seg_pipeline.py`): end-to-end
  OpenCV vs HAL decode vs HAL fused benchmark for YOLOv8-seg INT8 TFLite

### Fixed

- NV16 handling in `TensorImage::new()`, `width()`, `height()`, `channels()`:
  constructor created wrong 3D shape instead of 2D `[H*2, W]`, and accessors
  only special-cased NV12, causing index-out-of-bounds panics
- NV12/NV16 in `TensorImageRef::from_borrowed_tensor`: expected all formats to
  have 3D tensor shapes, causing index-out-of-bounds panic for semi-planar
  formats via the borrowed reference path (`hal_image_processor_convert_ref`)

## [0.7.0] - 2026-02-17

### Added

- NV12/NV16 2D tensor support: `TensorImage::from_tensor()` now accepts 2D
  tensors with shapes [H*3/2, W] for NV12 and [H*2, W] for NV16, with
  shape validation and format-specific documentation
- C API: `hal_tensor_image_from_tensor()` with dtype/ndim validation,
  `hal_tensor_image_map_create()`, and `HalTensor::ndim()` helper
- C API: pkg-config (`edgefirst-hal.pc`) and SOVERSION support with standard
  GNU/Linux versioned shared library symlinks in release archives
- Shared DRM render node file descriptor (via `OnceLock`) across all DMA-buf
  PRIME imports, avoiding deadlocks on Vivante with concurrent V4L2/VPU usage
- EGL/GL shutdown cleanup architecture documentation in ARCHITECTURE.md with
  root cause analysis and industry cross-references

### Fixed

- EGL/GL cleanup crashes during process shutdown: defense-in-depth strategy
  using `Box::leak` (prevent `dlclose`), `ManuallyDrop` (skip
  `eglReleaseThread`), `catch_unwind` (catch panics from invalidated function
  pointers), and omitted `eglTerminate` (avoid Vivante double-free)
- OpenGL EGL initialization: reorder GBM/DRM probe before default display to
  avoid blocking when Wayland compositor is not running
- Test suite: DMA permission guards for rootless CI, Python test runner
  migration to pytest, pre-commit hook enforcement
- C API test failures after SOVERSION change
- Decoder: remove incorrect `#[serde(flatten)]` on `Protos.quantization`

## [0.6.2] - 2026-02-13

### Added

- `TensorImage.from_fd()` Python method to create tensor images from
  file descriptors (Linux only), enabling zero-copy DMA-buf sharing
  with external processes
- Linux aarch64 (ARM64) Python wheels built natively on `ubuntu-22.04-arm`
  with `manylinux2014` compatibility, published to PyPI and GitHub Releases

### Changed

- PyO3 stable ABI is now opt-in via `abi3-py311` and `abi3-py38` Cargo
  features instead of being the default; CI workflows pass
  `--features abi3-py311` to build portable wheels for Python 3.11+
  while local development builds target the exact installed Python version

## [0.6.1] - 2026-02-13

### Added

- Linux aarch64 (ARM64) Python wheels built natively on `ubuntu-22.04-arm`
  with `manylinux2014` compatibility, published to PyPI and GitHub Releases

### Fixed

- Enable PyO3 stable ABI (`abi3-py311`) so wheels are recognized as compatible
  binary distributions by pip on Python 3.11+ instead of falling back to
  source builds

## [0.6.0] - 2026-02-13

### Changed

- Migrate `g2d-sys` from local crate to published `g2d-sys 1.2.0` from crates.io
  (now maintained at [github.com/EdgeFirstAI/g2d-rs](https://github.com/EdgeFirstAI/g2d-rs))
- G2D `convert` now calls `g2d.finish()` once after queuing all operations
  (clear + blit), reducing GPU synchronization barriers from 2 to 1 per frame
- Letterbox clear is now controlled by the caller via `Crop::dst_color`:
  `Some(color)` clears the destination with the specified color before blit,
  `None` skips the clear (preserving whatever is in the destination buffer,
  enabling custom backgrounds or caller-managed clearing)
- Always use hardware `g2d_clear` for supported pixel formats (2-byte and
  4-byte formats); CPU fallback only for RGB888 which G2D does not support
- Move benchmarks from `test.yml` to dedicated `benchmark.yml` workflow
  triggered on-demand via `workflow_dispatch` with QuickChart result charts

### Fixed

- Implement DRM PRIME attachment for DMA-buf cache coherency — `DMA_BUF_IOCTL_SYNC`
  was previously a no-op on cached CMA heaps because no `dma_buf_attach` existed.
  Each `DmaTensor` now creates a persistent DRM attachment via
  `DRM_IOCTL_PRIME_FD_TO_HANDLE` to enable proper cache invalidation and flushing

### Added

- `DrmAttachment` struct in `edgefirst-tensor` for persistent DRM PRIME imports
- Realistic letterbox pipeline benchmarks (`bench_letterbox_pipeline`) comparing
  CPU vs G2D vs OpenGL for 1080p/4K YUYV/NV12 → 640×640 RGBA letterbox resize
- `CPUProcessor::fill_image_outside_crop` is now public

## [0.5.2] - 2026-02-12

### Changed

- Consolidate all scripts to `.github/scripts/` for CI/CD automation
- Migrate `AGENTS.md` to `.github/copilot-instructions.md` (GitHub Copilot standard location)
- Add detailed release process documentation with version verification steps
- Update commit message guidelines: JIRA keys not required for housekeeping tasks

## [0.5.1] - 2026-02-11

### Changed

- GitHub release workflow improvements for trusted publishing

## [0.5.0] - 2026-02-09

First published release of EdgeFirst HAL to [crates.io](https://crates.io) and [PyPI](https://pypi.org).

### Core Crates

- **`edgefirst-hal`** - Main HAL crate re-exporting tensor, image, and decoder functionality
- **`edgefirst-tensor`** - Zero-copy tensor memory management with DMA-heap, shared memory,
  and heap allocation backends
- **`edgefirst-image`** - High-performance image processing with hardware-accelerated conversion
  and resizing (G2D, OpenGL ES, CPU fallback)
- **`edgefirst-decoder`** - ML model output decoder for YOLO (v5/v8/v11/v26) and ModelPack
  object detection and instance segmentation with NMS
- **`edgefirst-tracker`** - ByteTrack multi-object tracking with Kalman filtering
- **`g2d-sys`** - Low-level FFI bindings for NXP i.MX G2D 2D graphics acceleration

### Added

- **Tensor Memory Management** (`edgefirst-tensor`):
  - Zero-copy memory buffers with DMA-heap, shared memory, and heap backends
  - `TensorImage` for loading JPEG/PNG images into tensor-backed memory
  - DMA buffer synchronization controls and file descriptor management
  - `is_dma_available()` public API for runtime capability detection
  - ndarray integration (optional, enabled by default)
  - Cross-platform support: Linux DMA/SHM, macOS/Windows heap fallback

- **Image Processing** (`edgefirst-image`):
  - Format conversion: YUYV, NV12, NV16, RGB, RGBA, GREY, Planar RGB/RGBA (8BPS)
  - Hardware-accelerated resize via NXP G2D and OpenGL ES 3.0
  - CPU fallback converter for all platforms
  - Source and destination crop with letterboxing and fill color
  - Rotation (0/90/180/270) and horizontal/vertical flip
  - EXIF-aware automatic image orientation
  - Normalization modes: signed (-1..1), unsigned (0..1), raw, with f16 support
  - Multi-threaded normalization with rayon
  - Automatic converter selection: tries all available backends (G2D, OpenGL, CPU)
  - OpenGL renders to texture with dedicated thread for stability
  - GBM dynamic loading via `edgefirst-gbm` for EGL surface management
  - Segmentation mask and bounding box overlay rendering (OpenGL, G2D, CPU)

- **Model Decoder** (`edgefirst-decoder`):
  - YOLO v5/v8/v11 object detection decoding with class-aware and class-agnostic NMS
  - YOLO v26 detection support with architecture version disambiguation
  - YOLO instance segmentation with quantized mask decoding (f32, i8, i32)
  - ModelPack detection and segmentation decoding
  - Split decoder for models with separate box and class outputs
  - End-to-end model support (models with built-in NMS)
  - Configuration via YAML/JSON files and EdgeFirst Model Metadata format
  - Configurable score threshold, IoU threshold, and NMS mode
  - Dequantization support for int8/uint8/int32 quantized model outputs
  - Generic decode API with automatic model type and architecture detection

- **Multi-Object Tracker** (`edgefirst-tracker`):
  - ByteTrack algorithm with Kalman filtering
  - Configurable track birth/death thresholds
  - IoU-based association with LAPJV assignment

- **Python Bindings** (`edgefirst-hal` on PyPI):
  - PyO3-based Python API with numpy and f16 integration
  - `TensorImage` for image loading, format query, and tensor memory control
  - `ImageProcessor` for format conversion, resize, crop, and normalization
  - `Decoder` for YOLO/ModelPack model output post-processing
  - Config creation from Python dictionaries via pythonize
  - `PyArrayLike` inputs (accepts both numpy arrays and Python lists)
  - File descriptor management (`from_fd`, `fd` property)
  - Destination crop and fill color controls
  - Python type stubs (`.pyi`) for IDE autocompletion
  - Support for Python 3.8+ (ABI3) and 3.11+ (ABI3-311)

- **NXP G2D Bindings** (`g2d-sys`):
  - FFI bindings for NXP i.MX G2D hardware 2D acceleration
  - Dynamic loading via `libloading` for runtime availability detection
  - Version-aware API support (legacy and modern G2D, imx95)

- **Platform Support**:
  - Linux x86_64 and aarch64 with full hardware acceleration
  - macOS (Apple Silicon and x86_64) with CPU-only processing
  - Windows with heap memory tensors and CPU processing
  - NXP i.MX8/i.MX9 with G2D and OpenGL ES hardware acceleration

- **CI/CD Infrastructure**:
  - GitHub Actions workflows for testing, coverage, and releases
  - Multi-platform CI: x86_64, aarch64, macOS ARM
  - On-target hardware testing with NXP i.MX boards
  - Multi-platform Python wheel builds (Linux manylinux2014, macOS, Windows)
  - PyPI trusted publishing with OIDC
  - SBOM generation and license compliance checking
  - Comprehensive Criterion and Divan benchmark suites
  - Shared benchmark module with common test utilities

- **Publishing**:
  - All workspace crates published to crates.io
  - `edgefirst-gbm` / `edgefirst-gbm-sys` published as standalone crates for GBM
    dynamic loading support (fork of Smithay/gbm.rs)
  - Comprehensive crate documentation with README, keywords, and categories
  - API documentation with doc-tests for all public interfaces

### Notes

- Python bindings are distributed via PyPI only (`publish = false` for the Python crate)
- `g2d-sys` maintains its own version (1.0.1) independent of the workspace
- `edgefirst-gbm` 0.18.1 and `edgefirst-gbm-sys` 0.4.1 are published separately
  from the [EdgeFirstAI/gbm.rs](https://github.com/EdgeFirstAI/gbm.rs) repository
- Apache-2.0 license with NOTICE file for third-party attributions
