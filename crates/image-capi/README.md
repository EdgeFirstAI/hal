<!--
SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
SPDX-License-Identifier: Apache-2.0
-->

# edgefirst-image (C API)

Hardware-accelerated image conversion, scaling and colour handling across GL,
G2D and CPU backends. Ships as `libedgefirst_image` with `edgefirst/image.h`.

```sh
cc my_app.c $(pkg-config --cflags --libs edgefirst-image) -o my_app
```

`edgefirst-image` requires `edgefirst-tensor`: using this library means handling
tensors, so `image.h` includes `edgefirst/tensor.h` and the pkg-config pulls the
tensor library in.

## Usage

```c
ef_image_processor *p = ef_image_processor_new();

ef_tensor *src = ef_image_processor_create_image(p, 1920, 1080, "NV12",
                                                 EF_DTYPE_U8,
                                                 EF_STORAGE_KIND_DMA_BUF,
                                                 /* CpuAccess::None */ 0);
ef_tensor *dst = ef_image_processor_create_image(p, 640, 480, "rgb8",
                                                 EF_DTYPE_U8,
                                                 EF_STORAGE_KIND_DMA_BUF, 0);

ef_image_processor_convert(p, src, dst, NULL); /* NULL: default options */

ef_tensor_free(src);
ef_tensor_free(dst);
ef_image_processor_free(p);
```

Tensors from here are ordinary tensors — read them with `ef_tensor_shape`,
release them with `ef_tensor_free`. There is no separate image-tensor type, and
one from `ef_tensor_new()` works here just as well.

## Example: a display pipeline

[`examples/display_pipeline.c`](examples/display_pipeline.c) renders a camera frame and detection boxes into a hardware-only (`EF_CPU_ACCESS_NONE`) DMA-BUF canvas, ready to hand to a Wayland compositor by fd, keeps a CPU-written overlay in an `EF_CPU_ACCESS_WRITE` image, decodes captured model outputs with the decoder library, and checks that the library refuses CPU reads of both images. It prints each check and the decode and draw timings. Build it against the tensor, image and decoder libraries, for example cross-compiled for an aarch64 board with the libraries from `cargo-zigbuild build --release --target aarch64-unknown-linux-gnu` (see `scripts/on-target-bundle.sh`):

```sh
zig cc -std=c11 -O2 -target aarch64-linux-gnu.2.35 -o display_pipeline \
    crates/image-capi/examples/display_pipeline.c \
    -Icrates/image-capi/include -Icrates/tensor-capi/include \
    -Icrates/decoder-capi/include -Icrates/decoder-abi/include \
    -L$LIBDIR -ledgefirst_image -ledgefirst_decoder -ledgefirst_tensor \
    -Wl,-rpath,'$ORIGIN'
```

`crates/python-image/examples/display_pipeline.py` is the same walk-through in Python.

## Errors

Every function that returns `int` returns 0 on success and -1 with `errno` set on failure. Every function that returns a pointer returns `NULL` with `errno` set on failure. Functions that return a count or a width document their failure value in `image.h`. `EINVAL` is an invalid argument, `ENOMEM` an allocation failure, `ENOTSUP` work no backend supports, `EACCES` a tensor whose declared CPU access does not cover the work, and `EIO` an internal error. `ef_image_last_error_message()` returns a one-line reason for the calling thread's last failure, for a log line, and `ef_image_last_error_bytes()` the size of the allocation that failed.

```c
if (ef_image_processor_convert(p, src, dst, NULL) != 0) {
    fprintf(stderr, "convert: %s (errno %d)\n", ef_image_last_error_message(), errno);
}
```

## Buffer statistics

A processor keeps intermediate buffers between converts. `ef_image_processor_buffer_stats` reports each one as an `ef_buffer_stats`, declared in `edgefirst/tensor.h`: its backend and name, its `ef_buffer_memory` kind, the bytes it holds, and its allocation and use counts. Call it with `NULL` and a capacity of 0 to learn the count; it fails with `ENOSPC` and sets the count. `ef_image_processor_release_buffers` frees them all and keeps the counts; the next convert allocates what it needs again. With the OpenGL backend, a processor that has converted to more than four destination sizes through its intermediate textures (packed RGB and NV12 destinations, and the two-pass routes to planar, grey and float destinations) since the last release can take longer to convert a destination that shares a larger intermediate texture.

```c
size_t n = 0;
ef_image_processor_buffer_stats(p, NULL, 0, &n);
ef_buffer_stats stats[64];
if (n <= 64 && ef_image_processor_buffer_stats(p, stats, 64, &n) == 0) {
    for (size_t i = 0; i < n; i++)
        printf("%s/%s: %ju bytes\n", stats[i].backend, stats[i].name, (uintmax_t)stats[i].bytes);
}
ef_image_processor_release_buffers(p);
```

## Convert options

`NULL` options convert the whole source, stretched, with float outputs mapped as `x / 255`. An `ef_convert_options` handle adds rotation, flip, a source rectangle, a letterbox with its placement and pad, normalization, and interpolation:

```c
ef_convert_options *o = ef_convert_options_new();
const uint8_t pad[4] = {0, 0, 0, 255};
const float pad_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
ef_convert_options_set_letterbox(o, pad);
ef_convert_options_set_letterbox_placement(o, EF_LETTERBOX_PLACEMENT_TOP_LEFT);
ef_convert_options_set_pad_output(o, pad_out);
ef_convert_options_set_normalization_preset(o, EF_NORMALIZATION_IMAGENET);
ef_convert_options_set_interpolation(o, EF_INTERPOLATION_NEAREST);
ef_image_processor_convert(p, src, dst, o);
ef_convert_options_free(o);
```

`ef_convert_options_content_region(o, src_w, src_h, dst_w, dst_h, pixels, normalized)` reports where a convert with `o` puts the image: `[x, y, width, height]` in destination pixels and `[xmin, ymin, xmax, ymax]` normalized, the exact rectangle the convert paints. The normalized form is what the draw functions' `content_region` argument and the decoder's `ef_semantic_options_set_content_region` take.

Options without an interpolation resample with the processor's (`ef_image_processor_set_interpolation`); `EF_INTERPOLATION_BICUBIC` and `EF_INTERPOLATION_AREA` run as bilinear, logged once per mode, and `EDGEFIRST_INTERPOLATION` overrides both. Because the filter travels with the options, one processor can serve several models without reconfiguring it between them.

`ef_image_processor_set_convert_mode` takes an `EF_CONVERT_MODE_*` code: under `EF_CONVERT_MODE_ACCURATE` (the default) a convert takes only routes the library classes as accurate, and under `EF_CONVERT_MODE_FAST` it may also take a faster route whose output differs from the accurate route's by at most six 8-bit levels per channel. `EDGEFIRST_CONVERT_MODE`, read when the processor is created, takes precedence, and `ef_image_processor_convert_mode` reports the mode in effect. `ef_image_processor_set_int8_interpolation` takes an `EF_INT8_INTERPOLATION_*` code for how the OpenGL backend samples int8 proto textures; a processor starts with two-pass on Broadcom V3D, PowerVR and Mali GPUs and with bilinear on every other.

Normalization is `(x - mean) / std` on 0-255 values (`ef_convert_options_set_normalization` takes explicit coefficients). A u8 or i8 destination with a non-default normalization must carry quantization (`ef_tensor_quantization_set`); the result is quantized with it, and the convert fails with `EINVAL` without it. The setters fail with `EINVAL` for an unknown code and leave the options unchanged.

## Model preprocessing

A model's preprocessing arrives as an `ef_preprocess_spec` — fit, letterbox placement and pad, normalization mean/std on 0-255 values, interpolation, input size — declared in header-only `edgefirst/detect.h`. `libedgefirst_decoder`'s `ef_model_config_preprocessing` fills one from the model's own configuration (see that library's README); a caller may also start from `ef_preprocess_spec_default()` (unsigned normalization, centred letterbox padded with pixel 114, bilinear) and set fields by hand.

```c
ef_preprocess_spec spec;
ef_model_config_preprocessing(cfg, &spec);        /* libedgefirst_decoder */

ef_convert_options *o = ef_convert_options_from_spec(&spec);
if (o) {
    ef_image_processor_convert(p, frame, input, o);
    ef_convert_options_free(o);
}
```

`ef_convert_options_from_spec` builds the options — normalization, fit, placement, pad and interpolation. It returns `NULL` with `errno` `EINVAL` for an unknown code, a zero `std` or a pixel pad outside 0-255.

## Tiling

`ef_tiling_config` holds the tile geometry. How each tile is converted is the `const ef_convert_options *` that `ef_image_processor_plan_tiles`, `_tile_into` and `_tile_one` take beside it (`NULL` stretches each tile); pass the same options to the plan and the render. With a letterbox, every `ef_tile_placement` carries its `content_region`. Options that rotate or flip are `EINVAL`.

`ef_image_processor_tile_into_fence` renders the tiles as `ef_image_processor_tile_into` does and returns a sync-fence fd in `*fence_fd` instead of blocking. On Windows, `ef_image_processor_tile_into_fence_handle` returns an event handle in `*fence`. The caller owns the fence and closes it. `-1` (or `NULL`) means the tiles already completed, and is not an error. Each entry point returns `NULL` with `errno` `ENOTSUP` off its platform.

## What actually needs a processor

Only PBO allocation, because a PBO is a GL object and only the context owner can
create one. `mem`, `shm` and `dmabuf` are all available from
`libedgefirst-tensor` alone, and a V4L2 or libcamera buffer is wrapped there
too. Once a tensor exists its origin stops mattering.

## Converting a tensor from somewhere else

`convert` accepts a source or destination minted by any EdgeFirst library, backed
any way it likes — host memory, dma-buf or PBO. There is no re-import step and no
case this library has to refuse, because every EdgeFirst library reaches the same
tensor implementation in `libedgefirst_tensor.so`: a handle minted by one is the
same object to all of them, not a compatible copy that has to be translated.

## Asynchronous convert

`ef_image_processor_convert_fence` returns a sync-fence fd instead of blocking,
for the GL to NPU handoff. The caller owns the descriptor and must close it.
`-1` means the platform has no native fence and the convert already completed —
not an error. Linux and Android return a descriptor where the EGL display has `EGL_ANDROID_native_fence_sync`; macOS and iOS return `-1`. The fence also covers the GPU's reads of the source, so keep the source unmodified, and do not hand its buffer back to its producer (a V4L2 capture queue, for example), until it signals. `ef_image_processor_tile_into_fence` does the same for a tile batch (see [Tiling](#tiling)).

<img referrerpolicy="no-referrer" src="https://px.edgefirst.ai/a.png?x-pxid=37aa7de2-6935-484e-b31d-9fd9a57fcd63" alt="" width="1" height="1" style="position:absolute; width:1px; height:1px; opacity:0; pointer-events:none;" />
