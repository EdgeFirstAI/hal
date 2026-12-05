/* SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
 * SPDX-License-Identifier: Apache-2.0
 *
 * Links and runs against libedgefirst_image and libedgefirst_tensor. */
#include <edgefirst/image.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* A preprocessing spec as ef_model_config_preprocessing (libedgefirst_decoder)
 * fills it: a centred letterbox, pad 114, ImageNet normalization. */
static ef_preprocess_spec letterbox_spec(void) {
    ef_preprocess_spec spec = ef_preprocess_spec_default();
    spec.width = 640;
    spec.height = 640;
    const float mean[3] = { 123.675f, 116.28f, 103.53f };
    const float std[3] = { 58.395f, 57.12f, 57.375f };
    memcpy(spec.mean, mean, sizeof mean);
    memcpy(spec.std, std, sizeof std);
    spec.interpolation = EF_INTERPOLATION_BICUBIC; /* runs as bilinear */
    return spec;
}

static int spec_to_content_region(ef_image_processor *p) {
    ef_preprocess_spec spec = letterbox_spec();
    ef_convert_options *o = ef_convert_options_from_spec(&spec);
    if (!o) {
        fprintf(stderr, "FAIL: ef_convert_options_from_spec\n");
        return 1;
    }
    uint32_t px[4] = { 0 };
    float norm[4] = { 0 };
    int rc = 0;
    if (ef_convert_options_set_interpolation(o, EF_INTERPOLATION_NEAREST) != 0
        || ef_convert_options_set_interpolation(o, 4) != -1 || errno != EINVAL) {
        fprintf(stderr, "FAIL: ef_convert_options_set_interpolation\n"); rc = 1;
    }
    if (ef_convert_options_content_region(o, 1920, 1080, 640, 640, px, norm) != 0) {
        fprintf(stderr, "FAIL: ef_convert_options_content_region\n"); rc = 1;
    } else if (px[0] != 0 || px[1] != 140 || px[2] != 640 || px[3] != 360
               || norm[1] != 0.21875f || norm[3] != 0.78125f) {
        fprintf(stderr, "FAIL: content region %u,%u %ux%u\n", px[0], px[1], px[2], px[3]); rc = 1;
    }

    /* Every tile of a letterboxed plan carries the content region. */
    ef_tiling_config cfg = ef_tiling_config_default(640, 640);
    ef_tile_placement_list *plan = ef_image_processor_plan_tiles(p, 1500, 400, &cfg, o);
    if (!plan || ef_tile_placement_list_len(plan) < 3) {
        fprintf(stderr, "FAIL: plan_tiles with options\n"); rc = 1;
    } else {
        ef_tile_placement t;
        if (ef_tile_placement_list_get(plan, 1, &t) != 0 || !t.has_content_region) {
            fprintf(stderr, "FAIL: a letterboxed tile has no content region\n"); rc = 1;
        }
    }
    ef_tile_placement_list_free(plan);
    ef_convert_options_free(o);

    spec.fit = 7;
    errno = 0;
    if (ef_convert_options_from_spec(&spec) != NULL || errno != EINVAL) {
        fprintf(stderr, "FAIL: an unknown fit code was accepted\n"); rc = 1;
    }
    return rc;
}

/* Every entry the processor reports, in `out`; their number, or -1. */
static long read_stats(ef_image_processor *p, ef_buffer_stats *out, size_t capacity) {
    size_t n = 0;
    errno = 0;
    int rc = ef_image_processor_buffer_stats(p, NULL, 0, &n);
    if (n > 0 && (rc != -1 || errno != ENOSPC)) {
        fprintf(stderr, "FAIL: a count query returned %d errno %d\n", rc, errno);
        return -1;
    }
    if (n > capacity) {
        fprintf(stderr, "FAIL: %ju entries exceed the test's %ju\n", (uintmax_t) n,
                (uintmax_t) capacity);
        return -1;
    }
    size_t written = 0;
    if (ef_image_processor_buffer_stats(p, out, capacity, &written) != 0 || written != n) {
        fprintf(stderr, "FAIL: buffer_stats errno %d: %s\n", errno,
                ef_image_last_error_message());
        return -1;
    }
    return (long) n;
}

/* Convert, read the statistics, release, and read them again. With
 * `cpu_only` every entry must be a CPU heap buffer; otherwise the CPU
 * entries come first and every OpenGL entry is checked as well. Returns 0
 * on success and sets `*gl_entries` to the number of OpenGL entries and
 * `*gl_held` to the bytes they held before the release. */
static int convert_stats_release(ef_image_processor *p, int cpu_only, long *gl_entries,
                                 uintmax_t *gl_held) {
    *gl_entries = 0;
    *gl_held = 0;
    uint32_t storage = EF_STORAGE_KIND_DMA_BUF;
    ef_tensor *src = NULL, *dst = NULL;
    if (!cpu_only) {
        src = ef_image_processor_create_image(p, 640, 480, "rgba8", EF_DTYPE_U8, storage,
                                              EF_CPU_ACCESS_READ_WRITE);
        dst = ef_image_processor_create_image(p, 320, 240, "rgb8", EF_DTYPE_U8, storage,
                                              EF_CPU_ACCESS_READ_WRITE);
    }
    if (!src || !dst) {
        ef_tensor_free(src);
        ef_tensor_free(dst);
        storage = EF_STORAGE_KIND_MEM;
        src = ef_image_processor_create_image(p, 640, 480, "rgba8", EF_DTYPE_U8, storage,
                                              EF_CPU_ACCESS_READ_WRITE);
        dst = ef_image_processor_create_image(p, 320, 240, "rgb8", EF_DTYPE_U8, storage,
                                              EF_CPU_ACCESS_READ_WRITE);
    }
    int rc = 0;
    if (!src || !dst || ef_image_processor_convert(p, src, dst, NULL) != 0) {
        fprintf(stderr, "FAIL: convert before buffer_stats (errno %d)\n", errno);
        rc = 1;
    }
    ef_tensor_free(src);
    ef_tensor_free(dst);
    if (rc != 0) return rc;

    ef_buffer_stats before[64], after[64];
    long n = read_stats(p, before, 64);
    if (n <= 0 || strcmp(before[0].backend, "cpu") != 0) {
        fprintf(stderr, "FAIL: the processor's first entry is not a cpu buffer\n");
        return 1;
    }
    size_t held = 0;
    int past_cpu = 0;
    for (long i = 0; i < n; i++) {
        int is_cpu = strcmp(before[i].backend, "cpu") == 0;
        int is_gl = strcmp(before[i].backend, "opengl") == 0;
        if (cpu_only && (!is_cpu || before[i].memory != EF_BUFFER_MEMORY_HEAP)) {
            fprintf(stderr, "FAIL: entry %ld is %s/%s memory %u, not a cpu heap buffer\n",
                    i, before[i].backend, before[i].name, before[i].memory);
            rc = 1;
        }
        if (!is_cpu && !is_gl) {
            fprintf(stderr, "FAIL: entry %ld has backend %s\n", i, before[i].backend);
            rc = 1;
        }
        if (is_cpu && past_cpu) {
            fprintf(stderr, "FAIL: cpu entry %ld follows another backend's\n", i);
            rc = 1;
        }
        past_cpu |= !is_cpu;
        if (is_gl) {
            *gl_entries += 1;
            *gl_held += before[i].bytes;
            if (strcmp(before[i].name, "unknown") == 0) {
                fprintf(stderr, "FAIL: opengl entry %ld has no name\n", i);
                rc = 1;
            }
        }
        held += before[i].bytes;
    }
    if (held == 0) {
        fprintf(stderr, "FAIL: the convert left no buffer held\n");
        rc = 1;
    }

    size_t count = 0;
    ef_buffer_stats one[1];
    errno = 0;
    if (ef_image_processor_buffer_stats(p, one, 1, &count) != -1 || errno != ENOSPC
        || count != (size_t) n) {
        fprintf(stderr, "FAIL: a capacity of 1 gave errno %d count %ju\n", errno,
                (uintmax_t) count);
        rc = 1;
    }

    if (ef_image_processor_release_buffers(p) != 0) {
        fprintf(stderr, "FAIL: release_buffers errno %d\n", errno);
        return 1;
    }
    if (read_stats(p, after, 64) != n) return 1;
    for (long i = 0; i < n; i++) {
        if (strcmp(after[i].backend, before[i].backend) != 0
            || strcmp(after[i].name, before[i].name) != 0 || after[i].bytes != 0
            || after[i].allocations != before[i].allocations) {
            fprintf(stderr, "FAIL: %s/%s after release: %ju bytes, %llu allocations\n",
                    after[i].backend, after[i].name, (uintmax_t) after[i].bytes,
                    (unsigned long long) after[i].allocations);
            rc = 1;
        }
    }

    errno = 0;
    if (ef_image_processor_release_buffers(NULL) != -1 || errno != EINVAL
        || ef_image_last_error_message()[0] == '\0') {
        fprintf(stderr, "FAIL: a NULL processor was not refused with EINVAL\n");
        rc = 1;
    }
    return rc;
}

/* A refused allocation is ENOMEM with its size; a success leaves errno. */
static int errno_contract(ef_image_processor *p) {
    int rc = 0;
#if SIZE_MAX > 0xFFFFFFFFu
    const size_t side = (size_t) 1 << 24;
    errno = 0;
    ef_tensor *huge = ef_image_processor_create_image(p, side, side, "rgba8", EF_DTYPE_U8,
                                                      EF_STORAGE_KIND_MEM,
                                                      EF_CPU_ACCESS_READ_WRITE);
    if (huge != NULL || errno != ENOMEM || ef_image_last_error_bytes() != side * side * 4) {
        fprintf(stderr, "FAIL: a %zux%zu image gave errno %d bytes %zu\n", side, side, errno,
                ef_image_last_error_bytes());
        ef_tensor_free(huge);
        rc = 1;
    }
#endif
    ef_tensor *src = ef_image_processor_create_image(p, 320, 240, "rgba8", EF_DTYPE_U8,
                                                     EF_STORAGE_KIND_MEM,
                                                     EF_CPU_ACCESS_READ_WRITE);
    ef_tensor *dst = ef_image_processor_create_image(p, 160, 120, "rgb8", EF_DTYPE_U8,
                                                     EF_STORAGE_KIND_MEM,
                                                     EF_CPU_ACCESS_READ_WRITE);
    errno = EEXIST;
    if (!src || !dst || ef_image_processor_convert(p, src, dst, NULL) != 0 || errno != EEXIST) {
        fprintf(stderr, "FAIL: a successful convert left errno %d\n", errno);
        rc = 1;
    }
    errno = EEXIST;
    if (ef_align_width_for_pixel_format(0, "rgba8", EF_DTYPE_U8) != 0 || errno != EEXIST) {
        fprintf(stderr, "FAIL: a zero width changed errno to %d\n", errno);
        rc = 1;
    }
    ef_tensor_free(src);
    ef_tensor_free(dst);
    return rc;
}

int main(void) {
    if (ef_image_abi_version() != 6) {
        fprintf(stderr, "FAIL: ef_image_abi_version() = %u, expected 6\n",
                (unsigned) ef_image_abi_version());
        return 1;
    }

    struct ef_image_processor *p = ef_image_processor_new_with_backend(EF_COMPUTE_BACKEND_CPU);
    if (!p) { fprintf(stderr, "FAIL: ef_image_processor_new_with_backend returned NULL\n"); return 1; }
    int rc = spec_to_content_region(p);
    rc |= errno_contract(p);
    long gl_entries = 0;
    uintmax_t gl_held = 0;
    rc |= convert_stats_release(p, 1, &gl_entries, &gl_held);
    ef_image_processor_free(p);
    if (rc != 0) return 1;

    p = ef_image_processor_new();
    if (!p) { fprintf(stderr, "FAIL: ef_image_processor_new returned NULL\n"); return 1; }
    rc = convert_stats_release(p, 0, &gl_entries, &gl_held);
    ef_image_processor_free(p);
    if (rc != 0) return 1;
    printf("buffer statistics: %ld opengl entries checked, %ju bytes held before release\n",
           gl_entries, gl_held);
    printf("PASS: image links and runs\n");
    return 0;
}
