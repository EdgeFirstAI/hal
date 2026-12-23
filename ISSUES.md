# Known Issues

This is the index of the driver, OS, library and hardware problems the HAL works around: bugs, and paths that work but are slow enough, or inexact enough, that a platform prefers not to use them. Each one has a public GitHub issue with the `known-issue` label, which holds the details: what's affected, the symptom, how the HAL detects and works around it, and when it was last confirmed. Every file that carries a workaround has a tag linking its issue, and the Code column lists those files.

Something a platform clearly doesn't support, such as a DMA heap it lacks, an extension a GPU doesn't offer or a format a driver refuses, isn't listed here. To add, skip a test for, or retire a known issue, see [Known Issues and Workarounds](CONTRIBUTING.md#known-issues-and-workarounds) in `CONTRIBUTING.md`.

## Vivante

| Issue | Affects | Code |
|---|---|---|
| [#299 Vivante: concurrent GL from several contexts corrupts galcore state](https://github.com/EdgeFirstAI/hal/issues/299) | galcore, i.MX 8M Plus | `README.md`, `TESTING.md`, `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/threaded.rs`, `crates/image/tests/known_issue_gl_context.rs` |
| [#300 Vivante: a second DRM fd or EGL display deadlocks galcore](https://github.com/EdgeFirstAI/hal/issues/300) | galcore, i.MX 8M Plus | `crates/image/src/gl/context.rs`, `crates/image/tests/known_issue_gl_context.rs`, `crates/tensor/src/dmabuf.rs` |
| [#301 Vivante: samplerExternalOES over NV12 hangs the GPU with R8 render targets](https://github.com/EdgeFirstAI/hal/issues/301) | galcore 6.4.11, i.MX 8M Plus | `BENCHMARKS.md`, `README.md`, `crates/image/ARCHITECTURE.md`, `crates/image/README.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/render.rs`, `crates/image/src/gl/tests.rs`, `crates/image/tests/decoded_video_import.rs` |
| [#303 Vivante: EGL driver aborts at process exit, losing coverage profiles](https://github.com/EdgeFirstAI/hal/issues/303) | Vivante EGL, i.MX 8M Plus | `crates/image/tests/known_issue_gl_context.rs`, `crates/tensor/src/covguard.rs` |
| [#304 Vivante: YUYV and VYUY sources render NV12 destinations with wrong luma](https://github.com/EdgeFirstAI/hal/issues/304) | Vivante GC7000UL, i.MX 8M Plus | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/tests.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#305 Vivante: VYUY DMA-BUF import produces wrong output](https://github.com/EdgeFirstAI/hal/issues/305) | Vivante GC7000UL, i.MX 8M Plus | `BENCHMARKS.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#347 Vivante: packed RGB rows wider than 8192 texels cannot be imported](https://github.com/EdgeFirstAI/hal/issues/347) | Vivante GC7000UL, i.MX 8M Plus | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#339 Vivante: float render and readback take 170-320 ms per frame](https://github.com/EdgeFirstAI/hal/issues/339) | Vivante GC7000UL, i.MX 8M Plus | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/float.rs`, `crates/image/src/gl/tests.rs`, `crates/image/src/lib.rs`, `crates/image/tests/known_issue_gl_perf.rs` |
| [#340 Vivante: instanced mask draws regress about 2x without a glFinish per instance](https://github.com/EdgeFirstAI/hal/issues/340) | Vivante GC7000UL, i.MX 8M Plus | `crates/gpu-probe/src/bench_mask_pool.rs`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_perf.rs` |

## Mali

| Issue | Affects | Code |
|---|---|---|
| [#306 Mali: DMA-BUF import at a plane offset that is not 64-byte aligned samples zeros (G310) or faults the GPU on render (G57)](https://github.com/EdgeFirstAI/hal/issues/306) | Mali-G310, i.MX 95; Mali-G57, Genio 700 | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/dma_import.rs`, `crates/image/src/gl/processor/mm21.rs`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#307 Mali: texture-FBO attachment of a non-dma_heap DMA-BUF fails with GL_OUT_OF_MEMORY](https://github.com/EdgeFirstAI/hal/issues/307) | Mali-G310, i.MX 95 | `README.md`, `crates/image/ARCHITECTURE.md`, `crates/image/README.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/tests.rs`, `crates/image/tests/known_issue_gl_import.rs` |

## Adreno

| Issue | Affects | Code |
|---|---|---|
| [#308 Adreno: releasing an EGLImage unmaps a driver mapping twice](https://github.com/EdgeFirstAI/hal/issues/308) | Adreno 663, Dragonwing IQ-9075 | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/adreno_unmap.rs`, `crates/image/src/gl/platform/linux.rs`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/tests.rs`, `crates/image/tests/known_issue_gl_context.rs`, `crates/tensor-capi/src/map.rs`, `crates/tensor/src/dma.rs`, `crates/tensor/src/pin.rs`, `crates/tensor/src/shm.rs` |
| [#309 Adreno: EGL device-platform display crashes in eglQueryString](https://github.com/EdgeFirstAI/hal/issues/309) | Adreno EGL, Dragonwing IQ-9075 | `crates/gpu-probe/src/egl_context.rs`, `crates/image/src/gl/context.rs`, `crates/image/tests/known_issue_gl_context.rs` |
| [#310 Adreno: native BG24 import reads past the end of the buffer](https://github.com/EdgeFirstAI/hal/issues/310) | Adreno KGSL, Dragonwing IQ-9075 | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#311 Adreno: DMA-BUF imports at unaligned plane offsets are misread or misplaced](https://github.com/EdgeFirstAI/hal/issues/311) | Adreno KGSL, Dragonwing IQ-9075 | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/dma_import.rs`, `crates/image/src/gl/processor/mm21.rs`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#312 Adreno: a two-buffer NV12 source imports only the first buffer](https://github.com/EdgeFirstAI/hal/issues/312) | Adreno KGSL, Dragonwing IQ-9075 | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#313 Adreno: glTexImage2D does not orphan a texture that is an EGLImage sibling](https://github.com/EdgeFirstAI/hal/issues/313) | Adreno KGSL, Dragonwing IQ-9075 | `crates/image/src/gl/processor/mm21.rs`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/tests.rs`, `crates/image/tests/buffer_reuse.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#341 Adreno: idle CPU cores add 1-3 ms to every GL operation's completion](https://github.com/EdgeFirstAI/hal/issues/341) | Adreno KGSL, Dragonwing IQ-9075 | `README.md`, `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/cpu_latency.rs`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/threaded.rs`, `crates/image/tests/known_issue_gl_perf.rs` |

## V3D

| Issue | Affects | Code |
|---|---|---|
| [#314 V3D: concurrent EGL display initialization fails with EGL_NOT_INITIALIZED](https://github.com/EdgeFirstAI/hal/issues/314) | V3D (Mesa), Raspberry Pi 5 | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/context.rs`, `crates/image/src/gl/threaded.rs`, `crates/image/tests/known_issue_gl_context.rs` |
| [#342 V3D: PBO upload of YUYV and NV sources is slower than the CPU converter](https://github.com/EdgeFirstAI/hal/issues/342) | V3D (Mesa), Raspberry Pi 5 | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_perf.rs` |
| [#343 V3D: GL planar RGB output from YUYV at 4K is slower than the CPU](https://github.com/EdgeFirstAI/hal/issues/343) | V3D (Mesa), Raspberry Pi 5 | `BENCHMARKS.md`, `crates/image/tests/known_issue_gl_perf.rs` |

## PowerVR

| Issue | Affects | Code |
|---|---|---|
| [#372 PowerVR: a clear-only framebuffer pass after another clear-only pass is dropped](https://github.com/EdgeFirstAI/hal/issues/372) | PowerVR Rogue GE9920, DDK 24.2, Synaptics SL1680 | `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#373 PowerVR: a 24-bit BG24 DMA-BUF render target is only partly written](https://github.com/EdgeFirstAI/hal/issues/373) | PowerVR Rogue GE9920, DDK 24.2, Synaptics SL1680 | `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#379 PowerVR: glTexImage2D does not orphan a texture that is an EGLImage sibling](https://github.com/EdgeFirstAI/hal/issues/379) | PowerVR Rogue GE9920, DDK 24.2, Synaptics SL1680 | `crates/image/src/gl/processor/mm21.rs`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/tests.rs`, `crates/image/tests/buffer_reuse.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#386 PowerVR: fence descriptors are closed in batches, not after each convert](https://github.com/EdgeFirstAI/hal/issues/386) | PowerVR Rogue GE9920, DDK 24.2, Synaptics SL1680 | `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/buffer_reuse.rs`, `crates/image/tests/known_issue_gl_context.rs` |

## Mesa llvmpipe

| Issue | Affects | Code |
|---|---|---|
| [#365 Mesa llvmpipe: imported DMA-BUF render targets fault at a row pitch not a multiple of 16 or a height not a multiple of 4](https://github.com/EdgeFirstAI/hal/issues/365) | llvmpipe (Mesa 26.0.8, LLVM 21.1.8), x86_64 Linux | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |

## macOS

| Issue | Affects | Code |
|---|---|---|
| [#315 macOS: Apple Paravirtual GPU mis-renders concurrent GL contexts](https://github.com/EdgeFirstAI/hal/issues/315) | Apple Paravirtual GPU, virtualized macOS | `README.md`, `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/threaded.rs`, `crates/image/tests/known_issue_gl_context.rs` |

## EGL

| Issue | Affects | Code |
|---|---|---|
| [#316 EGL: EGL and GL teardown at process exit crashes on several stacks](https://github.com/EdgeFirstAI/hal/issues/316) | Mesa, glibc and other EGL stacks | `crates/egl/src/lib.rs`, `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/context.rs`, `crates/image/src/gl/platform/android.rs`, `crates/image/src/gl/platform/macos.rs`, `crates/image/src/gl/platform/windows.rs`, `crates/image/tests/known_issue_gl_context.rs` |
| [#317 EGL: Mali and V3D import NV16 and NV24 DMA-BUFs but sample wrong pixels](https://github.com/EdgeFirstAI/hal/issues/317) | Mali-G310, V3D (Mesa) | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/dma_import.rs`, `crates/image/src/gl/fourcc.rs`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |

## GLES

| Issue | Affects | Code |
|---|---|---|
| [#348 GLES: samplerExternalOES YUV conversion is driver-defined](https://github.com/EdgeFirstAI/hal/issues/348) | Mali-G310, V3D (Mesa), Vivante GC7000UL | `BENCHMARKS.md`, `README.md`, `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_perf.rs` |

## NVIDIA

| Issue | Affects | Code |
|---|---|---|
| [#318 NVIDIA: JetPack's libnvjpeg.so on the default path is libjpeg-turbo, not nvJPEG](https://github.com/EdgeFirstAI/hal/issues/318) | JetPack 6, Jetson Orin | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/jpeg/nvjpeg/loader.rs`, `crates/codec/tests/known_issue_codec.rs` |
| [#319 NVIDIA: GeForce proprietary EGL imports a DMA-BUF but reads back zeros](https://github.com/EdgeFirstAI/hal/issues/319) | NVIDIA proprietary EGL, GeForce on Linux | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/tests/known_issue_gl_import.rs` |
| [#345 NVIDIA: nvJPEG on Jetson Orin decodes on the CUDA cores and competes with inference](https://github.com/EdgeFirstAI/hal/issues/345) | nvJPEG, Jetson Orin | `README.md`, `crates/codec/ARCHITECTURE.md`, `crates/codec/src/jpeg/nvjpeg/loader.rs`, `crates/codec/src/jpeg/nvjpeg/mod.rs`, `crates/codec/tests/known_issue_codec.rs` |
| [#346 NVIDIA: Tegra Orin slows down when several processors run tiny GL converts](https://github.com/EdgeFirstAI/hal/issues/346) | Tegra GPU, Jetson Orin | `crates/image/ARCHITECTURE.md`, `crates/image/tests/known_issue_gl_perf.rs` |

## ANGLE

| Issue | Affects | Code |
|---|---|---|
| [#320 ANGLE: concurrent contexts lose per-draw state, so GL is serialized on ANGLE](https://github.com/EdgeFirstAI/hal/issues/320) | ANGLE on Metal and Direct3D 11 | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/processor/mod.rs`, `crates/image/src/gl/threaded.rs`, `crates/image/tests/gl_concurrent_stress.rs`, `crates/image/tests/known_issue_gl_context.rs` |
| [#321 ANGLE: Direct3D 11 re-syncs a context's state only in eglMakeCurrent](https://github.com/EdgeFirstAI/hal/issues/321) | ANGLE Direct3D 11, Windows | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/platform/windows.rs`, `crates/image/src/gl/threaded.rs`, `crates/image/tests/known_issue_gl_context.rs` |
| [#323 ANGLE: D3D11 texture writes made outside GL are not seen through a kept EGLImage binding](https://github.com/EdgeFirstAI/hal/issues/323) | ANGLE Direct3D 11, Windows | `crates/image/ARCHITECTURE.md`, `crates/image/src/gl/platform/windows.rs`, `crates/image/tests/known_issue_gl_context.rs` |

## Media Foundation

| Issue | Affects | Code |
|---|---|---|
| [#322 Media Foundation: the H.264 decoder stops for good when output samples are held](https://github.com/EdgeFirstAI/hal/issues/322) | H.264 decoder MFT, Windows | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/mf/decoder.rs`, `crates/codec/src/video/mf/mod.rs`, `crates/codec/tests/known_issue_codec.rs` |

## Windows

| Issue | Affects | Code |
|---|---|---|
| [#324 Windows: CUDA import of a D3D11 texture fails unless its size covers driver padding](https://github.com/EdgeFirstAI/hal/issues/324) | CUDA D3D11 interop, Windows | `crates/tensor/TESTING.md`, `crates/tensor/src/cuda.rs`, `crates/tensor/tests/d3d11_tensor.rs` |

## G2D

| Issue | Affects | Code |
|---|---|---|
| [#325 G2D: libg2d's helper threads outlive `g2d_close`, so unloading libg2d crashes](https://github.com/EdgeFirstAI/hal/issues/325) | libg2d-viv, i.MX 8M Plus | `crates/image/ARCHITECTURE.md`, `crates/image/src/g2d.rs`, `crates/image/tests/known_issue_g2d.rs` |
| [#326 G2D: i.MX 95 DPU garbles chroma-subsampled blits with an odd width or height](https://github.com/EdgeFirstAI/hal/issues/326) | libg2d-dpu, i.MX 95 | `crates/image/src/g2d.rs`, `crates/image/tests/known_issue_g2d.rs` |
| [#349 G2D: YUV to RGB output differs from the exact matrix by up to 24 levels](https://github.com/EdgeFirstAI/hal/issues/349) | libg2d-viv, i.MX 8M Plus | `crates/image/src/g2d.rs`, `crates/image/tests/known_issue_g2d.rs` |
| [#360 G2D: i.MX 8M Plus libg2d-viv ignores flips and rotations from RGBA into unpadded RGB rows](https://github.com/EdgeFirstAI/hal/issues/360) | libg2d-viv, i.MX 8M Plus | `crates/image/src/g2d.rs`, `crates/image/tests/known_issue_g2d.rs` |
| [#361 G2D: i.MX 95 libg2d-dpu mishandles a rotation combined with a flip](https://github.com/EdgeFirstAI/hal/issues/361) | libg2d-dpu, i.MX 95 | `crates/image/src/g2d.rs`, `crates/image/src/lib.rs`, `crates/image/tests/known_issue_g2d.rs` |
| [#363 G2D: i.MX 8M Plus libg2d-viv writes RGB destination rows out to the full row pitch](https://github.com/EdgeFirstAI/hal/issues/363) | libg2d-viv, i.MX 8M Plus | `crates/image/src/g2d.rs`, `crates/image/tests/known_issue_g2d.rs` |

## mxc-jpeg

| Issue | Affects | Code |
|---|---|---|
| [#328 mxc-jpeg: an APPn segment holding JPEG markers wedges the decoder](https://github.com/EdgeFirstAI/hal/issues/328) | mxc-jpeg, i.MX 95 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/jpeg/v4l2/mod.rs`, `crates/codec/tests/known_issue_codec.rs` |
| [#335 mxc-jpeg: VIDIOC_DQEVENT keeps returning the same event](https://github.com/EdgeFirstAI/hal/issues/335) | mxc-jpeg, i.MX 95 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/jpeg/v4l2/mod.rs`, `crates/codec/tests/known_issue_codec.rs` |

## Wave6

| Issue | Affects | Code |
|---|---|---|
| [#329 Wave6: the encoder does not resume on V4L2_ENC_CMD_START after a drain](https://github.com/EdgeFirstAI/hal/issues/329) | Wave6 encoder, i.MX 95 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/tests/known_issue_codec.rs` |
| [#332 Wave6: a decoder asked for more than 31 capture buffers gets only its minimum](https://github.com/EdgeFirstAI/hal/issues/332) | Wave6 decoder, i.MX 95 | `crates/codec/src/video/v4l2/decoder.rs`, `crates/codec/tests/known_issue_codec.rs` |

## vsi_v4l2

| Issue | Affects | Code |
|---|---|---|
| [#330 vsi_v4l2: setting the CAPTURE format resets the H.264 profile](https://github.com/EdgeFirstAI/hal/issues/330) | vsi_v4l2 encoder, i.MX 8M Plus | `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/tests/known_issue_codec.rs` |
| [#331 vsi_v4l2: SPS and PPS repeat only at GOP starts, so a forced IDR lacks them](https://github.com/EdgeFirstAI/hal/issues/331) | vsi_v4l2 encoder, i.MX 8M Plus | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/tests/known_issue_codec.rs` |

## Synaptics VPU

| Issue | Affects | Code |
|---|---|---|
| [#374 Synaptics VPU: V4L2 DMA-BUF import takes only buffers registered with the berlin_bm buffer manager, under extra encoder limits](https://github.com/EdgeFirstAI/hal/issues/374) | berlin-h1-venc, syna-v4g-vdec, Synaptics SL1680 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/buffer_manager.rs`, `crates/codec/src/video/v4l2/decoder.rs`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/engines.rs`, `crates/codec/tests/known_issue_v4l2_synaptics.rs`, `crates/codec/tests/video_decode.rs`, `crates/codec/tests/video_encode.rs` |
| [#375 Synaptics H1: the encoder ignores key frame controls while streaming](https://github.com/EdgeFirstAI/hal/issues/375) | berlin-h1-venc, Synaptics SL1680 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_synaptics.rs` |
| [#376 Synaptics H1: stopping a second stream on one device file oopses the kernel](https://github.com/EdgeFirstAI/hal/issues/376) | berlin-h1-venc, Synaptics SL1680 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_synaptics.rs` |
| [#377 Synaptics H1: the encoder lists Main and High but encodes only Baseline](https://github.com/EdgeFirstAI/hal/issues/377) | berlin-h1-venc, Synaptics SL1680 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_synaptics.rs` |
| [#387 Synaptics H1: CAPTURE buffers reach the encoder with dirty cache lines that overwrite the bitstream](https://github.com/EdgeFirstAI/hal/issues/387) | berlin-h1-venc, Synaptics SL1680 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_synaptics.rs` |
| [#378 Synaptics V4G: H.264 Baseline decode gives different pictures from run to run](https://github.com/EdgeFirstAI/hal/issues/378) | syna-v4g-vdec, Synaptics SL1680 | `crates/codec/tests/known_issue_v4l2_synaptics.rs`, `crates/codec/tests/v4l2_buffer_manager.rs`, `crates/codec/tests/video_decode.rs` |

## MediaTek codecs

| Issue | Affects | Code |
|---|---|---|
| [#390 mtk-jpeg: decoding a greyscale JPEG oopses the kernel](https://github.com/EdgeFirstAI/hal/issues/390) | mtk-jpeg, MediaTek Genio 700 (MT8390), RITY 25.1, kernel 6.6.92 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/jpeg/v4l2/device.rs`, `crates/codec/src/jpeg/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_mediatek.rs`, `crates/codec/tests/v4l2_jpeg.rs` |
| [#403 mtk-vcodec-dec: a mid-stream resolution change flags no CAPTURE buffer last](https://github.com/EdgeFirstAI/hal/issues/403) | mtk-vcodec-dec, MediaTek Genio 700 (MT8390), EdgeFirst Yocto 2026.12.0 (Ezurio BSP 5.0.107.1), kernel 6.6.152 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/decoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_mediatek.rs` |
| [#404 mtk-vcodec-enc (out-of-tree): OUTPUT rows are read at the frame width, whatever bytesperline it reports](https://github.com/EdgeFirstAI/hal/issues/404) | mtk-vcodec-enc (out-of-tree), MediaTek Genio 700 (MT8390), EdgeFirst Yocto 2026.12.0 (Ezurio BSP 5.0.107.1), kernel 6.6.152 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_mediatek.rs` |
| [#405 mtk-vcodec-enc (out-of-tree): no default frame rate, so the SPS timing has num_units_in_tick 0](https://github.com/EdgeFirstAI/hal/issues/405) | mtk-vcodec-enc (out-of-tree), MediaTek Genio 700 (MT8390), EdgeFirst Yocto 2026.12.0 (Ezurio BSP 5.0.107.1), kernel 6.6.152 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_mediatek.rs` |
| [#406 mtk-vcodec-enc (out-of-tree): vpud writes an H.264 profile and level of its own](https://github.com/EdgeFirstAI/hal/issues/406) | mtk-vcodec-enc (out-of-tree) and vpud, MediaTek Genio 700 (MT8390), EdgeFirst Yocto 2026.12.0 (Ezurio BSP 5.0.107.1), kernel 6.6.152 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_mediatek.rs` |
| [#407 mtk-jpeg-enc: the empty buffer that ends a drain reports a full payload](https://github.com/EdgeFirstAI/hal/issues/407) | mtk-jpeg-enc, MediaTek Genio 700 (MT8390), EdgeFirst Yocto 2026.12.0 (Ezurio BSP 5.0.107.1), kernel 6.6.152 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_mediatek.rs` |
| [#408 mtk-jpeg-enc: no job runs after a drain until the device is opened again](https://github.com/EdgeFirstAI/hal/issues/408) | mtk-jpeg-enc, MediaTek Genio 700 (MT8390), EdgeFirst Yocto 2026.12.0 (Ezurio BSP 5.0.107.1), kernel 6.6.152 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/src/video/v4l2/mod.rs`, `crates/codec/tests/known_issue_v4l2_mediatek.rs` |

## msm_vidc

| Issue | Affects | Code |
|---|---|---|
| [#333 msm_vidc: an encoder closed with buffers allocated keeps its session](https://github.com/EdgeFirstAI/hal/issues/333) | msm_vidc, Dragonwing IQ-9075 | `crates/codec/ARCHITECTURE.md`, `crates/codec/TESTING.md`, `crates/codec/src/video/v4l2/encoder.rs`, `crates/codec/tests/known_issue_codec.rs` |
| [#334 msm_vidc: SOURCE_CHANGE arrives with the last buffer, and poll goes quiet](https://github.com/EdgeFirstAI/hal/issues/334) | msm_vidc, Dragonwing IQ-9075 | `crates/codec/ARCHITECTURE.md`, `crates/codec/src/video/v4l2/decoder.rs`, `crates/codec/tests/known_issue_codec.rs` |

## Toolchain

| Issue | Affects | Code |
|---|---|---|
| [#336 Toolchain: rustc's Mach-O strip leaves a misaligned string table that dyld rejects](https://github.com/EdgeFirstAI/hal/issues/336) | rustc 1.94 strip, Apple targets | `.cargo/config.toml`, `.github/workflows/hal-full.yml`, `.github/workflows/release.yml`, `Makefile`, `known-issues/macho-string-table-alignment.sh`, `scripts/check_macho_alignment.py`, `tests/packaging/test_macho_alignment.py` |
| [#337 Toolchain: GNU ld on aarch64 Linux rejects rustc's version script with exports.map](https://github.com/EdgeFirstAI/hal/issues/337) | GNU ld, aarch64 Linux | `crates/tensor-capi/build.rs`, `known-issues/gnu-ld-version-script.sh` |

## fast_image_resize

| Issue | Affects | Code |
|---|---|---|
| [#338 fast_image_resize: crop filter taps read pixels outside the crop rectangle](https://github.com/EdgeFirstAI/hal/issues/338) | fast_image_resize 6.0.0 | `crates/image/src/cpu/resize.rs`, `crates/image/tests/known_issue_cpu_resize.rs` |

## yuv

| Issue | Affects | Code |
|---|---|---|
| [#362 yuv: aarch64 rgb_to_rgba writes alpha 0 for the last width % 16 pixels of each row](https://github.com/EdgeFirstAI/hal/issues/362) | yuv 0.8.20, 0.8.21 on aarch64 | `crates/image/src/cpu/convert.rs`, `crates/image/tests/known_issue_cpu_yuv.rs` |
