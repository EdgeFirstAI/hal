#ifndef EDGEFIRST_IMAGE_H
#define EDGEFIRST_IMAGE_H

/**
 * @file image.h
 * @brief EdgeFirst image processing C API
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Au-Zone Technologies. All Rights Reserved.
 *
 * Hardware-accelerated image processing: conversion, scaling and colour
 * handling across GL, G2D and CPU backends.
 *
 * `ef_image_processor_create_image` returns an `ef_tensor`. A PBO-backed
 * tensor is allocated only through a processor.
 *
 * A tensor from here is an ordinary `ef_tensor`. There is one tensor
 * header, `edgefirst/tensor.h`. Detection primitives used when drawing
 * masks live in header-only `edgefirst/detect.h`.
 *
 * Platform-specific entry points. Each is declared on every platform and
 * refuse at run time off their platform. Each function states its
 * platforms on a "Platforms:" line:
 *   - Linux, macOS, iOS, Android: ef_image_processor_convert_fence and
 *     ef_image_processor_tile_into_fence (sync-fence fd; a fence is
 *     returned on Linux and Android where the EGL display has
 *     EGL_ANDROID_native_fence_sync)
 *   - Windows: ef_image_processor_convert_fence_handle and
 *     ef_image_processor_tile_into_fence_handle (event handle)
 */

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "edgefirst/detect.h"
#include "edgefirst/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief An opaque image processor.
 */
typedef struct ef_image_processor ef_image_processor;

/**
 * @brief Opaque convert options.
 *
 * Built with `ef_convert_options_new` and the `ef_convert_options_set_*`
 * setters, freed with `ef_convert_options_free`. `NULL` where options are
 * accepted means the defaults.
 */
typedef struct ef_convert_options ef_convert_options;

/** @brief An owned list of materialized masks. */
typedef struct ef_mask_list ef_mask_list;

/** @brief Opaque list of tile specs from `ef_tile_grid`. */
typedef struct ef_tile_spec_list ef_tile_spec_list;

/** @brief Opaque list of tile placements from plan/tile_into. */
typedef struct ef_tile_placement_list ef_tile_placement_list;


/* Generated with cbindgen:0.29.4 */

/* WARNING: The generated portion of this file is produced by cbindgen. Do not modify it directly. */

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>



/**
 * A quarter-turn rotation, for `ef_image_processor_convert` and friends.
 */
enum ef_rotation
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  EF_ROTATION_NONE = 0,
  EF_ROTATION_CLOCKWISE90 = 1,
  EF_ROTATION_ROTATE180 = 2,
  EF_ROTATION_COUNTER_CLOCKWISE90 = 3,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_rotation ef_rotation;
#else
typedef uint32_t ef_rotation;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * A mirror, for `ef_image_processor_convert` and friends.
 */
enum ef_flip
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  EF_FLIP_NONE = 0,
  /**
   * Mirror top to bottom.
   */
  EF_FLIP_VERTICAL = 1,
  /**
   * Mirror left to right.
   */
  EF_FLIP_HORIZONTAL = 2,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_flip ef_flip;
#else
typedef uint32_t ef_flip;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * How a mask's palette colour is chosen, for the draw functions.
 */
enum ef_color_mode
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * By class label.
   */
  EF_COLOR_MODE_CLASS = 0,
  /**
   * By detection index.
   */
  EF_COLOR_MODE_INSTANCE = 1,
  /**
   * By track ID.
   */
  EF_COLOR_MODE_TRACK = 2,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_color_mode ef_color_mode;
#else
typedef uint32_t ef_color_mode;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * How a convert trades accuracy for speed, for
 * `ef_image_processor_set_convert_mode` and
 * `ef_image_processor_convert_mode`.
 */
enum ef_convert_mode
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * A convert takes only routes the library classes as accurate.
   */
  EF_CONVERT_MODE_ACCURATE = 0,
  /**
   * A convert may also take a faster route whose output differs from the
   * accurate route's by at most six 8-bit levels per channel.
   */
  EF_CONVERT_MODE_FAST = 1,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_convert_mode ef_convert_mode;
#else
typedef uint32_t ef_convert_mode;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * How int8 proto textures are sampled when masks are drawn, for
 * `ef_image_processor_set_int8_interpolation`.
 */
enum ef_int8_interpolation
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * The nearest texel.
   */
  EF_INT8_INTERPOLATION_NEAREST = 0,
  /**
   * Four neighbouring texels with bilinear weights computed in the shader.
   */
  EF_INT8_INTERPOLATION_BILINEAR = 1,
  /**
   * A dequantizing pass into a float texture, then a linearly filtered
   * pass.
   */
  EF_INT8_INTERPOLATION_TWO_PASS = 2,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_int8_interpolation ef_int8_interpolation;
#else
typedef uint32_t ef_int8_interpolation;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * The backend `ef_image_processor_new_with_backend` forces.
 */
enum ef_compute_backend
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Auto-detect, with the fallback chain.
   */
  EF_COMPUTE_BACKEND_AUTO = 0,
  /**
   * CPU only.
   */
  EF_COMPUTE_BACKEND_CPU = 1,
  /**
   * G2D only.
   */
  EF_COMPUTE_BACKEND_G2D = 2,
  /**
   * OpenGL only.
   */
  EF_COMPUTE_BACKEND_OPEN_GL = 3,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_compute_backend ef_compute_backend;
#else
typedef uint32_t ef_compute_backend;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * A named normalization, `(x - mean) / std` on 0-255 values, for
 * `ef_convert_options_set_normalization_preset`.
 */
enum ef_normalization
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * `x / 255`, giving `[0, 1]`.
   */
  EF_NORMALIZATION_UNSIGNED = 0,
  /**
   * `x / 127.5 - 1`, giving `[-1, 1]`.
   */
  EF_NORMALIZATION_SIGNED = 1,
  /**
   * `x`, giving `[0, 255]`.
   */
  EF_NORMALIZATION_RAW = 2,
  /**
   * ImageNet mean and standard deviation.
   */
  EF_NORMALIZATION_IMAGENET = 3,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum ef_normalization ef_normalization;
#else
typedef uint32_t ef_normalization;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Static tiling geometry. Seed with [`ef_tiling_config_default`].
 *
 * How each tile is converted (fit, letterbox placement and pad,
 * normalization) is the `const ef_convert_options *` the tiling functions
 * take beside it; `NULL` stretches each tile with the default mapping.
 */
typedef struct ef_tiling_config {
  size_t tile_w;
  size_t tile_h;
  float overlap_ratio;
} ef_tiling_config;

/**
 * One tile's native-frame crop and grid coordinates.
 */
typedef struct ef_tile_spec {
  uint32_t x;
  uint32_t y;
  uint32_t width;
  uint32_t height;
  size_t index;
  size_t row;
  size_t col;
} ef_tile_spec;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * ABI version of this library's C surface.
 *
 * Incremented when the C ABI breaks; adding an exported function does not
 * change it.
 *
 * @return the version; this call cannot fail.
 */
uint32_t ef_image_abi_version(void);

/**
 * Draw boxes and decoded masks onto `dst`.
 *
 * On Windows the destination's `ef_tensor_gpu_completion` reflects this draw
 * afterwards, as it does after a convert.
 *
 * A `BGRA` background onto a zero-copy destination (a D3D11 texture, an
 * IOSurface, a dma-buf) fails with `ENOTSUP`.
 *
 * `content_region` is `NULL` or four floats: where the image sits in the
 * model input as normalized `[xmin, ymin, xmax, ymax]`
 * (`ef_convert_options_content_region`), used to map boxes and masks back
 * to the image.
 *
 * `color_mode` is an `EF_COLOR_MODE_*` code; any other value is `EINVAL`.
 * A CPU draw into a `dst` not declared `EF_CPU_ACCESS_READ_WRITE`, or with a
 * `background` not declared readable, is `EACCES`.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for an invalid argument or
 * aliased buffers, `ENOTSUP` for a format no backend draws, `EACCES` as
 * above, `ENOMEM` when an allocation fails, otherwise `EIO` or the
 * backend's errno.
 *
 * # Safety
 * `p`, `dst` and `background` must be `NULL` or live; `boxes` `NULL` or
 * `n_boxes` boxes; `masks` `NULL` or `n_masks` masks, each over
 * `width * height` bytes; `content_region` `NULL` or four floats.
 */
int ef_image_processor_draw_decoded_masks(ef_image_processor *p,
                                          ef_tensor *dst,
                                          const ef_detect_box *boxes,
                                          size_t n_boxes,
                                          const ef_segmentation *masks,
                                          size_t n_masks,
                                          const ef_tensor *background,
                                          float opacity,
                                          const float *content_region,
                                          uint32_t color_mode);

/**
 * Draw proto masks onto `dst`. `protos` and `coeffs` are borrowed, not taken.
 *
 * On Windows the destination's `ef_tensor_gpu_completion` reflects this draw
 * afterwards, as it does after a convert.
 *
 * The same `BGRA` background restriction, `content_region`, `color_mode`
 * validation, `EACCES` rule and return values as
 * `ef_image_processor_draw_decoded_masks`; `EINVAL` also for a `NULL`
 * `protos` or `coeffs` or a `layout` other than 0 (NHWC) or 1 (NCHW).
 *
 * # Safety
 * Tensor handles must be `NULL` or live for the call; `boxes` `NULL` or
 * `n_boxes` boxes; `content_region` `NULL` or four floats.
 */
int ef_image_processor_draw_proto_masks(ef_image_processor *p,
                                        ef_tensor *dst,
                                        const ef_detect_box *boxes,
                                        size_t n_boxes,
                                        ef_tensor *protos,
                                        ef_tensor *coeffs,
                                        uint32_t layout,
                                        const ef_tensor *background,
                                        float opacity,
                                        const float *content_region,
                                        uint32_t color_mode);

/**
 * Materialize per-instance masks from proto tensors. `content_region` as
 * for `ef_image_processor_draw_decoded_masks`.
 *
 * @return a list to free with [`ef_mask_list_free`], or `NULL` with `errno`
 * set: `EINVAL` for a `NULL` processor, boxes, `protos` or `coeffs` or an
 * unknown `layout`, `ENOMEM` when an allocation fails, otherwise `EIO` or
 * the backend's errno.
 *
 * # Safety
 * Handles must be `NULL` or live; `boxes` `NULL` or `n_boxes` boxes;
 * `content_region` `NULL` or four floats.
 */
ef_mask_list *ef_image_processor_materialize_masks(ef_image_processor *p,
                                                   const ef_detect_box *boxes,
                                                   size_t n_boxes,
                                                   ef_tensor *protos,
                                                   ef_tensor *coeffs,
                                                   uint32_t layout,
                                                   const float *content_region);

/**
 * Number of masks.
 *
 * @return the count, or 0 with `errno` set: `EINVAL` for `NULL`, `EIO` on
 * an internal error. 0 is also a count: set `errno` to 0 before the call
 * to tell the two apart.
 *
 * # Safety
 * `l` must be `NULL` or a live handle from this library.
 */
size_t ef_mask_list_len(const ef_mask_list *l);

/**
 * Borrow the masks as `ef_mask_list_len` `ef_segmentation` values, valid
 * until the list is freed. An empty list returns a non-`NULL` pointer that
 * must not be dereferenced.
 *
 * @return the masks, or `NULL` with `errno` set: `EINVAL` for `NULL`,
 * `EACCES` when a mask cannot be read on the CPU, `ENOMEM` when an
 * allocation fails, `EIO` on any other failure or an internal error.
 *
 * # Safety
 * `l` must be `NULL` or a live handle from this library.
 */
const ef_segmentation *ef_mask_list_data(ef_mask_list *l);

/**
 * Free a mask list. `NULL` is a no-op.
 *
 * A failure sets `errno` to `EIO` and records `"internal error"`.
 *
 * # Safety
 * `l` must be `NULL` or have come from this library, and must not be used
 * afterwards.
 */
void ef_mask_list_free(ef_mask_list *l);

/**
 * Advisory detail for the calling thread's last failing `image-capi` call,
 * `""` if none has failed yet.
 *
 * The returned pointer is valid only until this thread's next failing
 * `image-capi` call (or the thread's exit); a caller that wants to keep
 * the text must copy it out before calling in again. The string is a log
 * line and is not meant to be parsed. A call that caught an internal panic
 * records `"internal error"`.
 *
 * Every failing call sets `errno`. On Windows it also sets
 * `GetLastError()` to the same value, after `errno`: read
 * `GetLastError()` when the caller's C runtime is not this library's.
 *
 * @return the message; never `NULL`. Sets no `errno`.
 *
 * # Safety
 * The returned pointer must not be read after this thread makes another
 * `image-capi` call, or after this thread exits.
 */
const char *ef_image_last_error_message(void);

/**
 * The size in bytes of the allocation the calling thread's last failing
 * `image-capi` call could not make.
 *
 * Thread-local, set by every failing call, unchanged by a successful one.
 * Read it immediately after the call that failed with `errno` `ENOMEM`,
 * before making another.
 *
 * @return the byte count; `SIZE_MAX` when the size overflowed. 0 when
 *         nothing has failed yet, when the last failure was not an
 *         allocation failure, or when it reported no size. Sets no `errno`.
 *
 * # Safety
 * Safe to call at any time.
 */
size_t ef_image_last_error_bytes(void);

/**
 * Create a processor, probing the platform's converters.
 *
 * @return a processor to free with [`ef_image_processor_free`], or `NULL`
 * with `errno` set: `ENOMEM` when an allocation fails, `ENOTSUP` when no
 * converter is available, `EIO` on any other failure or an internal error.
 */
ef_image_processor *ef_image_processor_new(void);

/**
 * Free a processor. `NULL` is a no-op.
 *
 * A failure sets `errno` to `EIO` and records `"internal error"`.
 *
 * # Safety
 * `p` must be `NULL` or have come from [`ef_image_processor_new`] or
 * [`ef_image_processor_new_with_backend`], and must not be used afterwards.
 */
void ef_image_processor_free(ef_image_processor *p);

/**
 * Allocate an image, returning a tensor.
 *
 * `format` is the wire descriptor (`"NV12"`, `"rgb8"`) that
 * `ef_tensor_builder_format` takes. `dtype` and `access` are the shared
 * integer codes.
 *
 * `storage` selects the backing; `EF_STORAGE_KIND_PBO` allocates a PBO. The
 * result is an `ef_tensor`: read it with `ef_tensor_shape`, release it with
 * `ef_tensor_free`.
 *
 * The returned tensor's `ef_tensor_cpu_access` may be wider than `access`:
 * what this processor's own convert may do to it as a destination on the
 * CPU is added, `EF_CPU_ACCESS_WRITE` when it may fill the whole image and
 * `EF_CPU_ACCESS_READ_WRITE` for passes that read back or write part of it
 * (`EF_DTYPE_I8`, a CPU `bgra8` swizzle, a G2D `rgb8` letterbox border). A
 * PBO image is always `EF_CPU_ACCESS_READ_WRITE`. Nothing is added for use
 * as a convert source or for a CPU mask draw; declare those yourself.
 *
 * `EF_CPU_ACCESS_NONE` and `EF_CPU_ACCESS_WRITE` DMA-BUF images come from
 * the uncached CMA heap where available (see `ef_cpu_access`). A display
 * canvas the GPU renders and a compositor shows, and an overlay the CPU
 * writes whole, are both such images:
 *
 * ```c
 * ef_image_processor *p = ef_image_processor_new();
 * ef_tensor *frame = ef_image_processor_create_image(
 *     p, 1920, 1080, "rgba8", EF_DTYPE_U8, EF_STORAGE_KIND_DMA_BUF, EF_CPU_ACCESS_NONE);
 * ef_tensor *canvas = ef_image_processor_create_image(
 *     p, 1920, 1080, "rgba8", EF_DTYPE_U8, EF_STORAGE_KIND_DMA_BUF, EF_CPU_ACCESS_NONE);
 *
 * const uint8_t colors[1][4] = {{255, 96, 0, 160}}; // translucent boxes
 * ef_image_processor_set_class_colors(p, colors, 1);
 * ef_image_processor_set_box_line_width(p, 2);
 *
 * ef_image_processor_convert(p, camera, frame, NULL);
 * ef_image_processor_draw_decoded_masks(p, canvas, boxes, n_boxes, NULL, 0, frame,
 *                                       1.0f, NULL, 0);
 *
 * // Hand the canvas to the compositor (Wayland linux-dmabuf).
 * int fd = ef_tensor_clone_fd(canvas);
 * int64_t stride = ef_tensor_row_stride(canvas);
 *
 * // A label strip the CPU renders: written whole, never read back.
 * ef_tensor *overlay = ef_image_processor_create_image(
 *     p, 640, 64, "rgba8", EF_DTYPE_U8, EF_STORAGE_KIND_DMA_BUF, EF_CPU_ACCESS_WRITE);
 * struct ef_tensor_view v;
 * ef_tensor_map(overlay, EF_CPU_ACCESS_WRITE, &v); // EF_CPU_ACCESS_READ fails: EACCES
 * ```
 *
 * @return a tensor the caller owns, or `NULL` with `errno` set: `EINVAL`
 * for a `NULL` processor, a zero size, or a `NULL` or unknown `format`,
 * `dtype` or `access`; `ENOMEM` when an allocation fails; `ENOTSUP` for an
 * image this platform cannot allocate; `EIO` on any other failure or an
 * internal error.
 *
 * # Safety
 * `p` must be `NULL` or a live processor; `format` must be `NULL` or a
 * NUL-terminated string.
 */
ef_tensor *ef_image_processor_create_image(ef_image_processor *p,
                                           size_t width,
                                           size_t height,
                                           const char *format,
                                           uint32_t dtype,
                                           uint32_t storage,
                                           uint32_t access);

/**
 * Allocate the image an `ef_tensor_image_desc` request describes.
 *
 * The request is not consumed and may be reused.
 *
 * The declared access is widened as for `ef_image_processor_create_image`,
 * except for a compression request, which keeps `EF_CPU_ACCESS_NONE`.
 *
 * @return a tensor the caller owns, or `NULL` with `errno` set: `EINVAL`
 * for a `NULL` argument, an unrecognized code in the request, or a
 * compression request other than `EF_COMPRESSION_REQUEST_ANY`; the codes
 * [`ef_image_processor_create_image`] sets otherwise.
 *
 * # Safety
 * `p` and `d` must be `NULL` or live.
 */
ef_tensor *ef_image_processor_create_image_desc(ef_image_processor *p,
                                                const ef_tensor_image_desc *d);

/**
 * New default convert options. Free with [`ef_convert_options_free`].
 *
 * @return the options, or `NULL` with `errno` `EIO` on an internal error.
 */
ef_convert_options *ef_convert_options_new(void);

/**
 * Free options from [`ef_convert_options_new`] or
 * [`ef_convert_options_from_spec`]. `NULL` is a no-op.
 *
 * A failure sets `errno` to `EIO` and records `"internal error"`.
 *
 * # Safety
 * `o` must be `NULL` or a live handle, not used afterwards.
 */
void ef_convert_options_free(ef_convert_options *o);

/**
 * Rotate the output: an `EF_ROTATION_*` code.
 *
 * @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
 * `EIO` on an internal error.
 *
 * # Safety
 * `o` must be `NULL` or a live handle.
 */
int ef_convert_options_set_rotation(ef_convert_options *o, uint32_t rotation);

/**
 * Flip the output: an `EF_FLIP_*` code.
 *
 * @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
 * `EIO` on an internal error.
 *
 * # Safety
 * `o` must be `NULL` or a live handle.
 */
int ef_convert_options_set_flip(ef_convert_options *o, uint32_t flip);

/**
 * Sample only this rectangle of the source, in pixels. A zero `width` or
 * `height` samples the whole source.
 *
 * @return 0, or -1 with `errno` `EINVAL` for `NULL`, or `EIO` on an
 * internal error.
 *
 * # Safety
 * `o` must be `NULL` or a live handle.
 */
int ef_convert_options_set_source(ef_convert_options *o,
                                  uint32_t x,
                                  uint32_t y,
                                  uint32_t width,
                                  uint32_t height);

/**
 * Letterbox: keep the source aspect ratio and pad the rest with the RGBA
 * pixel `pad`, mapped like the image. `NULL` stretches instead.
 *
 * @return 0, or -1 with `errno` `EINVAL` for a `NULL` handle, or `EIO` on an
 * internal error.
 *
 * # Safety
 * `o` must be `NULL` or a live handle; `pad` `NULL` or four bytes.
 */
int ef_convert_options_set_letterbox(ef_convert_options *o, const uint8_t *pad);

/**
 * Where a letterboxed image sits: an `EF_LETTERBOX_PLACEMENT_*` code.
 *
 * @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
 * `EIO` on an internal error.
 *
 * # Safety
 * `o` must be `NULL` or a live handle.
 */
int ef_convert_options_set_letterbox_placement(ef_convert_options *o, uint32_t placement);

/**
 * Pad a letterbox with these four values as written to the destination
 * (after normalization; quantized for integer destinations) instead of
 * mapping the pixel pad.
 *
 * @return 0, or -1 with `errno` `EINVAL` for a `NULL` handle or `pad`, or
 * `EIO` on an internal error.
 *
 * # Safety
 * `o` must be `NULL` or a live handle; `pad` must be `NULL` or four floats.
 */
int ef_convert_options_set_pad_output(ef_convert_options *o, const float *pad);

/**
 * Normalize with a preset: an `EF_NORMALIZATION_*` code.
 *
 * @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
 * `EIO` on an internal error.
 *
 * # Safety
 * `o` must be `NULL` or a live handle.
 */
int ef_convert_options_set_normalization_preset(ef_convert_options *o, uint32_t preset);

/**
 * Normalize as `(x - mean) / std` on 0-255 values, `n` values each: 1 for
 * every channel or 3 for RGB.
 *
 * @return 0, or -1 with `errno` `EINVAL` for `NULL`, another `n`, a
 * non-finite mean or a zero or non-finite std, or `EIO` on an internal
 * error.
 *
 * # Safety
 * `o` must be `NULL` or a live handle; `mean` and `std` must be `NULL` or
 * hold `n` floats.
 */
int ef_convert_options_set_normalization(ef_convert_options *o,
                                         const float *mean,
                                         const float *std,
                                         size_t n);

/**
 * Resample with this interpolation when a convert with `o` resizes, instead
 * of the processor's (see [`ef_image_processor_set_interpolation`]): an
 * `EF_INTERPOLATION_*` code. `EF_INTERPOLATION_BICUBIC` and
 * `EF_INTERPOLATION_AREA` run as bilinear, logged once per mode. The
 * `EDGEFIRST_INTERPOLATION` environment variable, when set, overrides it.
 *
 * @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
 * `EIO` on an internal error.
 *
 * # Safety
 * `o` must be `NULL` or a live handle.
 */
int ef_convert_options_set_interpolation(ef_convert_options *o, uint32_t mode);

/**
 * Options that apply a model's preprocessing: its normalization, fit,
 * letterbox placement, pad and interpolation (bicubic and area run as
 * bilinear). `spec` usually comes from the decoder library's
 * `ef_model_config_preprocessing`.
 *
 * @return options to free with [`ef_convert_options_free`], or `NULL` with
 * `errno` set: `EINVAL` for a `NULL` spec, an unknown code, a zero or
 * non-finite `std`, or a pad outside 0-255 in pixel space; `EIO` on an
 * internal error.
 *
 * # Safety
 * `spec` must be `NULL` or valid for reads.
 */
ef_convert_options *ef_convert_options_from_spec(const ef_preprocess_spec *spec);

/**
 * Where a convert with `o` puts the image content in a `dst_w`x`dst_h`
 * destination for a `src_w`x`src_h` source: the whole destination for a
 * stretch, the letterbox rectangle otherwise, the same pixels the convert
 * paints. Pass `normalized_out` to `ef_semantic_options_set_content_region`
 * or the draw functions' `content_region`.
 *
 * `pixels_out` (`NULL` to skip) receives `[x, y, width, height]` in
 * destination pixels; `normalized_out` (`NULL` to skip) receives
 * `[xmin, ymin, xmax, ymax]` normalized by the destination size.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` handle, a zero
 * size, or a source crop outside the source; `EIO` on an internal error.
 *
 * # Safety
 * `o` must be `NULL` or live; `pixels_out` and `normalized_out` `NULL` or
 * four writable elements.
 */
int ef_convert_options_content_region(const ef_convert_options *o,
                                      size_t src_w,
                                      size_t src_h,
                                      size_t dst_w,
                                      size_t dst_h,
                                      uint32_t *pixels_out,
                                      float *normalized_out);

/**
 * Convert `src` into `dst`, scaling, converting colour and rotating as needed.
 *
 * `src` and `dst` may come from any EdgeFirst library. `options` may be
 * `NULL` for the defaults.
 *
 * The processor keeps the intermediate buffers its converts need and
 * reuses them; `ef_image_processor_release_buffers` frees them. With the
 * OpenGL backend, a processor that has converted to more than four
 * destination sizes through its intermediate textures (packed RGB and NV12
 * destinations, and the two-pass routes to planar, grey and float
 * destinations) since that release can take longer to convert a destination
 * that shares a larger intermediate texture.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument,
 * options that cannot apply to `dst` (such as a normalization on an
 * integer destination without quantization), an invalid crop or shape, or
 * a tensor with no pixel format; `ENOTSUP` when no backend supports the
 * conversion; `EACCES` when a tensor's declared `ef_cpu_access` does not
 * cover the CPU pass, including when GL/G2D declined the convert and the
 * CPU fallback was refused; `ENOMEM` when an allocation fails; otherwise
 * `EIO` or the backend's errno.
 *
 * # Safety
 * `p`, `src` and `dst` must be `NULL` or live handles; `options` `NULL` or
 * live.
 */
int ef_image_processor_convert(ef_image_processor *p,
                               const ef_tensor *src,
                               ef_tensor *dst,
                               const ef_convert_options *options);

/**
 * Like [`ef_image_processor_convert`], but does not wait for the GPU.
 *
 * @return 0, or -1 with the `errno` values [`ef_image_processor_convert`]
 * sets.
 *
 * # Safety
 * `p`, `src` and `dst` must be `NULL` or live handles; `options` `NULL` or
 * live.
 */
int ef_image_processor_convert_deferred(ef_image_processor *p,
                                        const ef_tensor *src,
                                        ef_tensor *dst,
                                        const ef_convert_options *options);

/**
 * DMA-BUF row pitch alignment the GL backend requires, in bytes.
 *
 * @return the alignment, or 0 with `errno` `EIO` on an internal error.
 */
size_t ef_gpu_dma_buf_pitch_alignment_bytes(void);

/**
 * Round `width` up so `width * bpp` meets the GPU pitch alignment. A zero
 * `width` or `bpp` returns `width`.
 *
 * @return the aligned width, or 0 with `errno` `EIO` on an internal error.
 * A zero `width` also returns 0: set `errno` to 0 before the call to tell
 * the two apart.
 */
size_t ef_align_width_for_gpu_pitch(size_t width, size_t bpp);

/**
 * Align `width` for `format` (`"NV12"`, `"rgba8"`, …) and `dtype`. A
 * format with no primary plane returns `width`.
 *
 * @return the aligned width, or 0 with `errno` set: `EINVAL` for a `NULL`
 * or unknown `format` or an unknown `dtype`, `EIO` on an internal error. A
 * zero `width` returns 0 and leaves `errno` unchanged: set `errno` to 0
 * before the call to tell the two apart.
 *
 * # Safety
 * `format` must be `NULL` or a NUL-terminated string.
 */
size_t ef_align_width_for_pixel_format(size_t width, const char *format, uint32_t dtype);

/**
 * Create a processor forced to one backend.
 *
 * `backend` is an `EF_COMPUTE_BACKEND_*` code. A forced backend disables the
 * fallback chain: the call fails when the backend is unavailable.
 *
 * @return a processor to free with [`ef_image_processor_free`], or `NULL`
 * with `errno` set: `EINVAL` for an unknown code, `ENOTSUP` when the
 * backend is unavailable here, `ENOMEM` when an allocation fails, `EIO` on
 * any other failure or an internal error.
 */
ef_image_processor *ef_image_processor_new_with_backend(uint32_t backend);

/**
 * Set the RGBA palette used when drawing class masks and boxes.
 *
 * The palette is copied; the caller may free its array after the call.
 *
 * The alpha byte sets the coverage of both the mask fill and the box
 * outline: each is blended over `dst` with `alpha / 255` scaled by the
 * draw's `opacity`, so `255` draws opaque boxes and lower values translucent
 * ones. The destination's alpha channel is left as the base layer set it.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument, zero
 * colours, or a palette a backend refuses; `EIO` on an internal error.
 *
 * # Safety
 * `p` must be `NULL` or a live processor; `colors` must be `NULL` or point
 * to `count` RGBA quads.
 */
int ef_image_processor_set_class_colors(ef_image_processor *p,
                                        const uint8_t (*colors)[4],
                                        size_t count);

/**
 * Set the thickness, in `dst` pixels, of the box outlines drawn by
 * `ef_image_processor_draw_decoded_masks` and
 * `ef_image_processor_draw_proto_masks`.
 *
 * The outline is drawn outside the box edges and clipped at the image
 * border. The default is 3. Applies to every drawing backend the processor
 * holds.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or a
 * zero `width`, `ENOTSUP` when the processor's backend does not draw (G2D),
 * `EIO` on an internal error.
 *
 * # Safety
 * `p` must be `NULL` or a live processor.
 */
int ef_image_processor_set_box_line_width(ef_image_processor *p, uint32_t width);

/**
 * Set how `ef_image_processor_convert` resamples when it resizes, for
 * converts whose options do not set their own
 * ([`ef_convert_options_set_interpolation`]).
 *
 * `mode` is an `EF_INTERPOLATION_*` code: `EF_INTERPOLATION_BILINEAR` (the
 * default; half-pixel centres, as OpenCV `INTER_LINEAR`) or
 * `EF_INTERPOLATION_NEAREST`. `EF_INTERPOLATION_BICUBIC` and
 * `EF_INTERPOLATION_AREA` are accepted and run as bilinear, logged once per
 * mode. Applies to every backend the processor holds; the
 * `EDGEFIRST_INTERPOLATION` environment variable (`nearest` | `bilinear`),
 * read when the processor is created, overrides it.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or an
 * unknown mode, `EIO` when a backend cannot apply the mode or on an
 * internal error.
 *
 * # Safety
 * `p` must be `NULL` or a live processor.
 */
int ef_image_processor_set_interpolation(ef_image_processor *p, uint32_t mode);

/**
 * Set how `ef_image_processor_convert` trades accuracy for speed.
 *
 * `mode` is an `EF_CONVERT_MODE_*` code. Under `EF_CONVERT_MODE_ACCURATE`
 * (the default) a convert takes only routes the library classes as
 * accurate. Under `EF_CONVERT_MODE_FAST` it may also take a faster route
 * whose output differs from the accurate route's by at most six 8-bit
 * levels per channel. Which routes sit behind the fast mode depends on the
 * backend and the GPU. At present there is one: the OpenGL backend on a
 * Vivante GPU draws a zero-copy YUYV source that is BT.601 limited range
 * through the driver's YUV sampler when the convert downscales under
 * bilinear interpolation.
 *
 * The `EDGEFIRST_CONVERT_MODE` environment variable (`accurate` | `fast`,
 * in any case), read when the processor is created, takes precedence: when
 * it names a mode, this call keeps that mode. A processor without OpenGL
 * ignores the call.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or an
 * unknown mode, `EIO` when a backend cannot apply the mode or on an
 * internal error.
 *
 * # Safety
 * `p` must be `NULL` or a live processor.
 */
int ef_image_processor_set_convert_mode(ef_image_processor *p, uint32_t mode);

/**
 * Get the mode `ef_image_processor_convert` runs under.
 *
 * `*mode_out` receives an `EF_CONVERT_MODE_*` code: the mode the
 * `EDGEFIRST_CONVERT_MODE` environment variable names, else the last one
 * `ef_image_processor_set_convert_mode` set, else
 * `EF_CONVERT_MODE_ACCURATE`. A processor without OpenGL reports
 * `EF_CONVERT_MODE_ACCURATE`.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or a
 * `NULL` `mode_out`, `EIO` on an internal error. `*mode_out` is unchanged
 * on failure.
 *
 * # Safety
 * `p` must be `NULL` or a live processor; `mode_out` `NULL` or writable.
 */
int ef_image_processor_convert_mode(const ef_image_processor *p, uint32_t *mode_out);

/**
 * Set how int8 proto textures are sampled when the OpenGL backend draws
 * quantized (int8) proto segmentation masks.
 *
 * `mode` is an `EF_INT8_INTERPOLATION_*` code:
 * `EF_INT8_INTERPOLATION_NEAREST`, `EF_INT8_INTERPOLATION_BILINEAR` or
 * `EF_INT8_INTERPOLATION_TWO_PASS`. A processor starts with two-pass on
 * Broadcom V3D, PowerVR and Mali GPUs and with bilinear on every other. A
 * processor without OpenGL ignores the call.
 *
 * Platforms: Linux, macOS, iOS, Android, Windows.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or an
 * unknown mode, `ENOTSUP` off the platforms above, `EIO` when the backend
 * cannot apply the mode or on an internal error.
 *
 * # Safety
 * `p` must be `NULL` or a live processor.
 */
int ef_image_processor_set_int8_interpolation(ef_image_processor *p, uint32_t mode);

/**
 * Flush any queued GPU work and wait for it.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor, `EIO`
 * when the flush fails or on an internal error.
 *
 * # Safety
 * `p` must be `NULL` or a live processor.
 */
int ef_image_processor_flush(ef_image_processor *p);

/**
 * Platforms: Linux, macOS, iOS, Android.
 *
 * Convert, returning a sync-fence fd instead of blocking on the GPU.
 *
 * `*fence_fd` receives a descriptor the caller owns and must close, or `-1`
 * when the platform has no native fence and the convert completed
 * synchronously. Linux and Android return a descriptor where the EGL
 * display has `EGL_ANDROID_native_fence_sync`; macOS and iOS return `-1`.
 *
 * The fence also covers the GPU's reads of `src`: keep the source
 * unmodified, and do not hand its buffer back to its producer (a V4L2
 * capture queue, for example), until the fence signals.
 *
 * `options` as for [`ef_image_processor_convert`].
 *
 * @return 0, or -1 with `errno` set: the values
 * [`ef_image_processor_convert`] sets, `EINVAL` for a `NULL` `fence_fd`,
 * and `ENOTSUP` off Unix. `*fence_fd` is `-1` on failure.
 *
 * # Safety
 * `p`, `src`, `dst` must be `NULL` or live handles; `fence_fd` must be
 * `NULL` or writable.
 */
int ef_image_processor_convert_fence(ef_image_processor *p,
                                     const ef_tensor *src,
                                     ef_tensor *dst,
                                     const ef_convert_options *options,
                                     int *fence_fd);

/**
 * Platforms: Windows.
 *
 * Convert, returning an event handle instead of blocking on the GPU. The
 * event is set when the destination is complete; the caller owns it and
 * closes it with `CloseHandle`. `*fence` is `NULL` when the convert
 * completed synchronously (no fence on this display).
 *
 * The fence also covers the GPU's reads of `src`: keep the source
 * unmodified, and do not hand its buffer back to its producer (a V4L2
 * capture queue, for example), until the fence signals.
 *
 * `options` as for [`ef_image_processor_convert`].
 *
 * @return 0, or -1 with `errno` set: the values
 * [`ef_image_processor_convert`] sets, `EINVAL` for a `NULL` `fence`, and
 * `ENOTSUP` off Windows. `*fence` is `NULL` on failure.
 *
 * # Safety
 * `p`, `src`, `dst` must be `NULL` or live handles; `fence` must be `NULL`
 * or writable.
 */
int ef_image_processor_convert_fence_handle(ef_image_processor *p,
                                            const ef_tensor *src,
                                            ef_tensor *dst,
                                            const ef_convert_options *options,
                                            void **fence);

/**
 * Free every internal buffer [`ef_image_processor_buffer_stats`] lists, on
 * every backend the processor holds. Allocation and use counts are kept,
 * and the next convert allocates the buffers it needs again.
 *
 * Every backend is released even when one fails.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor;
 * `ENOMEM` when an allocation fails; otherwise `EIO` or the backend's
 * `errno`.
 *
 * # Safety
 * `p` must be `NULL` or a live processor.
 */
int ef_image_processor_release_buffers(ef_image_processor *p);

/**
 * Usage of every internal buffer the processor holds: one entry per
 * buffer, the CPU backend's first, then the OpenGL backend's when the
 * processor holds one. Entries name the backend `"cpu"` or `"opengl"`; the
 * `ef_buffer_stats` type and `ef_buffer_memory` codes are declared in
 * `edgefirst/tensor.h`.
 *
 * Writes `*count`, the number of entries, and when `capacity` is at least
 * that, the entries to `out`. A call with `out` `NULL` and `capacity` 0
 * asks for the count.
 *
 * ```c
 * size_t n = 0;
 * ef_image_processor_buffer_stats(p, NULL, 0, &n); // -1, ENOSPC
 * ef_buffer_stats *stats = calloc(n, sizeof *stats);
 * if (stats && ef_image_processor_buffer_stats(p, stats, n, &n) == 0) {
 *     for (size_t i = 0; i < n; i++)
 *         printf("%s/%s: %ju bytes\n", stats[i].backend, stats[i].name,
 *                (uintmax_t)stats[i].bytes);
 * }
 * free(stats);
 * ```
 *
 * @return 0 with `*count` entries written, or -1 with `errno` set:
 * `ENOSPC` when `capacity` is less than the count, with `*count` set to the
 * count and nothing written to `out` (including a count query, unless the
 * processor holds no buffers); `EINVAL` for a `NULL` processor or `count`,
 * or a `NULL` `out` with a non-zero `capacity`; `ENOMEM` when an
 * allocation fails; otherwise `EIO` or the backend's `errno`. `*count` is
 * unchanged on any failure but `ENOSPC`.
 *
 * # Safety
 * `p` must be `NULL` or a live processor; `out` must be `NULL` or hold
 * `capacity` writable entries; `count` must be `NULL` or writable.
 */
int ef_image_processor_buffer_stats(const ef_image_processor *p,
                                    ef_buffer_stats *out,
                                    size_t capacity,
                                    size_t *count);

/**
 * Deploy defaults: tile size = model input, overlap 0.2.
 *
 * @return the config, or an all-zero config with `errno` `EIO` on an
 * internal error.
 */
struct ef_tiling_config ef_tiling_config_default(size_t tile_w, size_t tile_h);

/**
 * EvenDist tile grid. Free with [`ef_tile_spec_list_free`].
 *
 * @return the list, or `NULL` with `errno` set: `EINVAL` for a zero tile
 * size or an overlap outside `[0, 1)`, `ENOMEM` when the grid cannot be
 * allocated, `EIO` on an internal error.
 */
ef_tile_spec_list *ef_tile_grid(size_t frame_h,
                                size_t frame_w,
                                size_t tile_h,
                                size_t tile_w,
                                float overlap_ratio);

/**
 * Number of tile specs.
 *
 * @return the count, or 0 with `errno` set: `EINVAL` for `NULL`, `EIO` on
 * an internal error. 0 is also a count: set `errno` to 0 before the call
 * to tell the two apart.
 *
 * # Safety
 * `list` must be `NULL` or a live handle from this library.
 */
size_t ef_tile_spec_list_len(const ef_tile_spec_list *list);

/**
 * Copy one tile spec into `out`.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument or an
 * `index` past the end, `EIO` on an internal error.
 *
 * # Safety
 * `list` must be `NULL` or live; `out` `NULL` or writable.
 */
int ef_tile_spec_list_get(const ef_tile_spec_list *list, size_t index, struct ef_tile_spec *out);

/**
 * Free a tile-spec list. `NULL` is a no-op.
 *
 * A failure sets `errno` to `EIO` and records `"internal error"`.
 *
 * # Safety
 * `list` must be `NULL` or have come from this library, and must not be
 * used afterwards.
 */
void ef_tile_spec_list_free(ef_tile_spec_list *list);

/**
 * Number of tile placements.
 *
 * @return the count, or 0 with `errno` set: `EINVAL` for `NULL`, `EIO` on
 * an internal error. 0 is also a count: set `errno` to 0 before the call
 * to tell the two apart.
 *
 * # Safety
 * `list` must be `NULL` or a live handle from this library.
 */
size_t ef_tile_placement_list_len(const ef_tile_placement_list *list);

/**
 * Copy one tile placement into `out`.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument or an
 * `index` past the end, `EIO` on an internal error.
 *
 * # Safety
 * `list` must be `NULL` or live; `out` `NULL` or writable.
 */
int ef_tile_placement_list_get(const ef_tile_placement_list *list,
                               size_t index,
                               ef_tile_placement *out);

/**
 * Free a tile-placement list. `NULL` is a no-op.
 *
 * A failure sets `errno` to `EIO` and records `"internal error"`.
 *
 * # Safety
 * `list` must be `NULL` or have come from this library, and must not be
 * used afterwards.
 */
void ef_tile_placement_list_free(ef_tile_placement_list *list);

/**
 * Allocate a tall packed batch that stacks `n` tiles.
 *
 * The declared access is widened as for `ef_image_processor_create_image`;
 * any predicted CPU write is added as `EF_CPU_ACCESS_READ_WRITE`.
 *
 * @return a tensor the caller owns, or `NULL` with `errno` set: `EINVAL`
 * for a `NULL` argument, an unknown `format`, `dtype` or `access`, or an
 * invalid config; the codes `ef_image_processor_create_image` sets
 * otherwise.
 *
 * # Safety
 * `p` and `config` must be `NULL` or live; `format` `NULL` or a
 * NUL-terminated wire code.
 */
ef_tensor *ef_image_processor_alloc_tile_batch(ef_image_processor *p,
                                               size_t n,
                                               const struct ef_tiling_config *config,
                                               const char *format,
                                               uint32_t dtype,
                                               uint32_t storage,
                                               uint32_t access);

/**
 * Plan tile placements for a frame. Free with [`ef_tile_placement_list_free`].
 *
 * `options` (`NULL` for a plain stretch) are the convert options every tile
 * is rendered with; a letterboxing one gives each placement a content
 * region. Pass the same options to [`ef_image_processor_tile_into`] or
 * [`ef_image_processor_tile_one`].
 *
 * @return the list, or `NULL` with `errno` set: `EINVAL` for a `NULL`
 * argument, a zero tile size, an overlap outside `[0, 1)`, or options that
 * rotate or flip; `ENOMEM` when an allocation fails; `EIO` on an internal
 * error.
 *
 * # Safety
 * `p` and `config` must be `NULL` or live; `options` `NULL` or live.
 */
ef_tile_placement_list *ef_image_processor_plan_tiles(ef_image_processor *p,
                                                      size_t src_w,
                                                      size_t src_h,
                                                      const struct ef_tiling_config *config,
                                                      const ef_convert_options *options);

/**
 * Render every tile of `src` into `dst`, each converted with `options`
 * (`NULL` for a plain stretch) sampling the tile's crop.
 *
 * @return a placement list to free with [`ef_tile_placement_list_free`], or
 * `NULL` with `errno` set: `EINVAL` for bad arguments or options that rotate
 * or flip, `EACCES` when a tensor's declared CPU access does not cover the
 * CPU pass, otherwise the values `ef_image_processor_convert` sets.
 *
 * # Safety
 * Pointers must be `NULL` or live.
 */
ef_tile_placement_list *ef_image_processor_tile_into(ef_image_processor *p,
                                                     const ef_tensor *src,
                                                     ef_tensor *dst,
                                                     const struct ef_tiling_config *config,
                                                     const ef_convert_options *options);

/**
 * Platforms: Linux, macOS, iOS, Android.
 *
 * Render every tile of `src` into `dst` as [`ef_image_processor_tile_into`]
 * does, returning a sync-fence fd instead of blocking on the GPU.
 *
 * `*fence_fd` receives a descriptor the caller owns and must close, or `-1`
 * when the tiles completed synchronously, as they do where the platform has
 * no native fence. Linux and Android return a descriptor where the EGL
 * display has `EGL_ANDROID_native_fence_sync`; macOS and iOS return `-1`.
 *
 * The fence also covers the GPU's reads of `src`: keep the source
 * unmodified, and do not hand its buffer back to its producer (a V4L2
 * capture queue, for example), until the fence signals.
 *
 * @return a placement list to free with [`ef_tile_placement_list_free`], or
 * `NULL` with `errno` set: the values [`ef_image_processor_tile_into`]
 * sets, `EINVAL` for a `NULL` `fence_fd`, and `ENOTSUP` off Unix.
 * `*fence_fd` is `-1` on failure.
 *
 * # Safety
 * Pointers must be `NULL` or live; `fence_fd` must be `NULL` or writable.
 */
ef_tile_placement_list *ef_image_processor_tile_into_fence(ef_image_processor *p,
                                                           const ef_tensor *src,
                                                           ef_tensor *dst,
                                                           const struct ef_tiling_config *config,
                                                           const ef_convert_options *options,
                                                           int *fence_fd);

/**
 * Platforms: Windows.
 *
 * Render every tile of `src` into `dst` as [`ef_image_processor_tile_into`]
 * does, returning an event handle instead of blocking on the GPU. The event
 * is set when every tile is complete; the caller owns it and closes it with
 * `CloseHandle`. `*fence` is `NULL` when the tiles completed synchronously,
 * as they do where this display has no fence.
 *
 * The fence also covers the GPU's reads of `src`: keep the source
 * unmodified, and do not hand its buffer back to its producer (a V4L2
 * capture queue, for example), until the fence signals.
 *
 * @return a placement list to free with [`ef_tile_placement_list_free`], or
 * `NULL` with `errno` set: the values [`ef_image_processor_tile_into`]
 * sets, `EINVAL` for a `NULL` `fence`, and `ENOTSUP` off Windows. `*fence`
 * is `NULL` on failure.
 *
 * # Safety
 * Pointers must be `NULL` or live; `fence` must be `NULL` or writable.
 */
ef_tile_placement_list *ef_image_processor_tile_into_fence_handle(ef_image_processor *p,
                                                                  const ef_tensor *src,
                                                                  ef_tensor *dst,
                                                                  const struct ef_tiling_config *config,
                                                                  const ef_convert_options *options,
                                                                  void **fence);

/**
 * Render one planned tile of `src` into `dst`, converted with `options`
 * (`NULL` for a plain stretch) sampling the tile's crop.
 *
 * @return 0, or -1 with `errno` set: `EINVAL` for bad arguments or options
 * that rotate or flip, otherwise the values `ef_image_processor_convert`
 * sets (`EACCES` for a refused CPU access).
 *
 * # Safety
 * Pointers must be `NULL` or live.
 */
int ef_image_processor_tile_one(ef_image_processor *p,
                                const ef_tensor *src,
                                ef_tensor *dst,
                                const ef_tile_placement *placement,
                                const struct ef_tiling_config *config,
                                const ef_convert_options *options);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* EDGEFIRST_IMAGE_H */
