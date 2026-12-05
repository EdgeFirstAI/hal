/* SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
 * SPDX-License-Identifier: Apache-2.0
 *
 * Links and runs against libedgefirst_tracker only. */
#include <edgefirst/tracker.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    struct ef_bytetrack *t = ef_bytetrack_new_default();
    if (!t) { fprintf(stderr, "FAIL: ef_bytetrack_new_default returned NULL\n"); return 1; }
    struct ef_track_info_list *l = ef_bytetrack_active_tracks(t);
    if (!l) { fprintf(stderr, "FAIL: active_tracks returned NULL\n"); return 2; }
    if (ef_tracker_abi_version() != 2) { fprintf(stderr, "FAIL: abi version\n"); return 3; }

    errno = EEXIST;
    if (ef_track_info_list_len(l) != 0 || errno != EEXIST) { fprintf(stderr, "FAIL: success changed errno\n"); return 4; }
    if (ef_tracker_last_error_message() == NULL) { fprintf(stderr, "FAIL: last error is NULL\n"); return 5; }

    errno = 0;
    if (ef_bytetrack_update(NULL, NULL, 0, 0) != NULL || errno != EINVAL) { fprintf(stderr, "FAIL: NULL tracker\n"); return 6; }
    errno = 0;
    if (ef_bytetrack_update(t, NULL, 1, 0) != NULL || errno != EINVAL) { fprintf(stderr, "FAIL: NULL detections\n"); return 7; }
    errno = 0;
    if (ef_track_info_list_get(l, 0, NULL) != -1 || errno != EINVAL) { fprintf(stderr, "FAIL: NULL out\n"); return 8; }
    errno = 0;
    if (ef_uuid_to_string(NULL, NULL) != -1 || errno != EINVAL) { fprintf(stderr, "FAIL: NULL uuid\n"); return 9; }
    if (ef_tracker_last_error_bytes() != 0) { fprintf(stderr, "FAIL: bytes after EINVAL\n"); return 10; }

    if (sizeof(size_t) == 8) {
        struct ef_detect_box d = {0};
        const size_t element_bytes = 32; /* the library's per-detection staging size */
        size_t count = (size_t)(SIZE_MAX / 2) / element_bytes + 1;
        errno = 0;
        if (ef_bytetrack_update(t, &d, count, 0) != NULL || errno != ENOMEM) { fprintf(stderr, "FAIL: ENOMEM\n"); return 11; }
        if (ef_tracker_last_error_bytes() != count * element_bytes) { fprintf(stderr, "FAIL: ENOMEM bytes\n"); return 12; }
    }
    printf("PASS: tracker links and runs (%zu active)\n", ef_track_info_list_len(l));
    ef_track_info_list_free(l);
    ef_bytetrack_free(t);
    return 0;
}
