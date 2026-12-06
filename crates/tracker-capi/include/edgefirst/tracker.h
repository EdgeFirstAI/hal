#ifndef EDGEFIRST_TRACKER_H
#define EDGEFIRST_TRACKER_H

/**
 * @file tracker.h
 * @brief EdgeFirst multi-object tracking C API
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Au-Zone Technologies. All Rights Reserved.
 *
 * Associates detections across frames, giving each object a stable identity.
 *
 * Takes detections as a `(const ef_detect_box *, size_t)` pair, the view
 * `ef_detect_box_list_data()`/`_len()` give back. `ef_detect_box` is
 * declared in edgefirst/detect.h.
 *
 * A caught panic is EIO with the message "internal error", and its payload is
 * logged at error level through the Rust `log` facade.
 */

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "edgefirst/detect.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief An opaque tracker.
 */
typedef struct ef_bytetrack ef_bytetrack;

/** @brief An opaque list of tracks. */
typedef struct ef_track_info_list ef_track_info_list;


/* Generated with cbindgen:0.29.4 */

/* WARNING: The generated portion of this file is produced by cbindgen. Do not modify it directly. */

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/**
 * One track: a stable identity, its predicted location, and its history.
 */
typedef struct ef_track_info {
  /**
   * Stable identity for this track, as raw UUID bytes. Format it with
   * [`ef_uuid_to_string`].
   */
  uint8_t uuid[16];
  /**
   * Smoothed predicted location, XYXY normalized.
   */
  float location[4];
  /**
   * How many times this track has been updated.
   */
  int32_t count;
  /**
   * Nanosecond timestamp when the track was created.
   */
  uint64_t created;
  /**
   * Nanosecond timestamp of the most recent update.
   */
  uint64_t last_updated;
} ef_track_info;

/**
 * ABI version of this library's C surface.
 *
 * It is bumped by any change to the layout of a C type and by any change to
 * the meaning of a return value.
 */
uint32_t ef_tracker_abi_version(void);

/**
 * Create a tracker with explicit parameters.
 *
 * @param track_update  Smoothness of track updates; higher is more stable,
 *                      lower more responsive.
 * @param high_thresh   Confidence above which a detection can start a track.
 * @param match_thresh  IoU required to match a detection to a track.
 * @return a tracker the caller must free with `ef_bytetrack_free`, or `NULL`
 *         with `errno` set to `EIO` on an internal error.
 */
ef_bytetrack *ef_bytetrack_new(float track_update, float high_thresh, float match_thresh);

/**
 * Create a tracker with the library's defaults.
 *
 * @return a tracker the caller must free with `ef_bytetrack_free`, or `NULL`
 *         with `errno` set to `EIO` on an internal error.
 */
ef_bytetrack *ef_bytetrack_new_default(void);

/**
 * Free a tracker. Freeing `NULL` is a no-op.
 *
 * Returns nothing. An internal error leaves the last error
 * `"internal error"` and `errno` `EIO`.
 *
 * # Safety
 * `t` must be `NULL` or have come from this library.
 */
void ef_bytetrack_free(ef_bytetrack *t);

/**
 * Advance the tracker by one frame.
 *
 * `timestamp` is in nanoseconds and must be monotonic; the tracker uses it for
 * track age and expiry.
 *
 * @return a track list the caller must free with `ef_track_info_list_free`, or
 *         `NULL` with `errno` set: `EINVAL` for a null tracker or a null
 *         `detections` with a nonzero `count`; `ENOMEM` when the frame's
 *         storage or its track list cannot be allocated, with the size in
 *         `ef_tracker_last_error_bytes()`. On every failure the tracker is
 *         unchanged, so the frame may be submitted again.
 *
 * # Safety
 * `detections` must point to `count` readable elements, or be `NULL` when
 * `count` is 0. Obtain them from `ef_detect_box_list_data`.
 */
ef_track_info_list *ef_bytetrack_update(ef_bytetrack *t,
                                        const ef_detect_box *detections,
                                        size_t count,
                                        uint64_t timestamp);

/**
 * Every track currently alive, without advancing the tracker.
 *
 * @return a track list the caller must free with `ef_track_info_list_free`, or
 *         `NULL` with `errno` set: `EINVAL` for a null tracker; `ENOMEM` when
 *         the list cannot be allocated, with the size in
 *         `ef_tracker_last_error_bytes()`.
 *
 * # Safety
 * `t` must be live.
 */
ef_track_info_list *ef_bytetrack_active_tracks(const ef_bytetrack *t);

/**
 * Number of tracks.
 *
 * @return the count, or 0 with `errno` set to `EINVAL` for a `NULL` list.
 *         Set `errno` to 0 before the call to tell a failure from an empty
 *         list.
 *
 * # Safety
 * `l` must be `NULL` or valid.
 */
size_t ef_track_info_list_len(const ef_track_info_list *l);

/**
 * Copy track `index` into `out`.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` for a null argument or an
 *         out-of-range index.
 *
 * # Safety
 * `out` must be writable.
 */
int ef_track_info_list_get(const ef_track_info_list *l, size_t index, struct ef_track_info *out);

/**
 * Free a track list. Freeing `NULL` is a no-op.
 *
 * Returns nothing. An internal error leaves the last error
 * `"internal error"` and `errno` `EIO`.
 *
 * # Safety
 * `l` must be `NULL` or have come from this library.
 */
void ef_track_info_list_free(ef_track_info_list *l);

/**
 * Format a track's UUID into `out` as 36 characters plus a NUL.
 *
 * `out` must have room for 37 bytes.
 *
 * @return 0 on success, or -1 with `errno` `EINVAL` on a null argument.
 *
 * # Safety
 * `uuid` must be 16 readable bytes; `out` must be 37 writable bytes.
 */
int ef_uuid_to_string(const uint8_t *uuid, char *out);

/**
 * Message of the calling thread's last failed tracker call, `""` if none has failed.
 *
 * A successful call leaves it unchanged. The pointer is valid until the same thread's next
 * failing tracker call; copy the text out if it must outlive that.
 *
 * @return A NUL-terminated string; never NULL. Sets no `errno`.
 */
const char *ef_tracker_last_error_message(void);

/**
 * The size in bytes of the allocation the calling thread's last failing tracker call could
 * not make.
 *
 * A successful call leaves it unchanged. Read it immediately after the call that failed with
 * `errno` `ENOMEM`, before making another.
 *
 * @return The byte count; `SIZE_MAX` when the size overflowed. 0 when nothing has failed,
 *         when the last failure was not an allocation failure, or when it reported no size.
 *         Sets no `errno`.
 */
size_t ef_tracker_last_error_bytes(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* EDGEFIRST_TRACKER_H */
