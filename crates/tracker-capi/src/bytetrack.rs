// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! ByteTrack: associating detections across frames.

use std::ffi::{c_char, c_int};

use edgefirst_decoder_abi::EfDetectBox;
use edgefirst_tracker::bytetrack::ByteTrack;
use edgefirst_tracker::{ByteTrackBuilder, DetectionBox, TrackInfo, Tracker, TrackerError};

use crate::error::{ffi, guard_value, guard_void, CError};

/// Plain detection value for the C surface: six scalars per box.
#[derive(Debug, Clone, Copy)]
struct CDetectBox {
    bbox: [f32; 4],
    score: f32,
    label: usize,
}

impl DetectionBox for CDetectBox {
    fn bbox(&self) -> [f32; 4] {
        self.bbox
    }
    fn score(&self) -> f32 {
        self.score
    }
    fn label(&self) -> usize {
        self.label
    }
}

/// An opaque tracker.
pub struct EfByteTrack {
    inner: ByteTrack<CDetectBox>,
}

/// One track: a stable identity, its predicted location, and its history.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct EfTrackInfo {
    /// Stable identity for this track, as raw UUID bytes. Format it with
    /// [`ef_uuid_to_string`].
    pub uuid: [u8; 16],
    /// Smoothed predicted location, XYXY normalized.
    pub location: [f32; 4],
    /// How many times this track has been updated.
    pub count: i32,
    /// Nanosecond timestamp when the track was created.
    pub created: u64,
    /// Nanosecond timestamp of the most recent update.
    pub last_updated: u64,
}

impl From<&TrackInfo> for EfTrackInfo {
    fn from(t: &TrackInfo) -> Self {
        Self {
            uuid: *t.uuid.as_bytes(),
            location: t.tracked_location,
            count: t.count,
            created: t.created,
            last_updated: t.last_updated,
        }
    }
}

/// An owned list of tracks.
pub struct EfTrackInfoList {
    tracks: Vec<TrackInfo>,
}

/// Copies `count` detections from `detections` into a fallibly allocated `Vec`.
///
/// # Safety
/// `detections` must point to `count` readable elements.
unsafe fn copy_detections(
    detections: *const EfDetectBox,
    count: usize,
) -> Result<Vec<CDetectBox>, CError> {
    let mut boxes: Vec<CDetectBox> = Vec::new();
    boxes
        .try_reserve_exact(count)
        .map_err(|_| TrackerError::AllocationFailed {
            bytes: count.saturating_mul(std::mem::size_of::<CDetectBox>()),
        })?;
    if count != 0 {
        // SAFETY: the caller guarantees `count` readable elements.
        let src = unsafe { std::slice::from_raw_parts(detections, count) };
        boxes.extend(src.iter().map(|b| CDetectBox {
            bbox: [b.xmin, b.ymin, b.xmax, b.ymax],
            score: b.score,
            label: b.label as usize,
        }));
    }
    Ok(boxes)
}

#[cfg(test)]
thread_local! {
    /// Makes the track list reservation request an impossible capacity.
    static REFUSE_TRACKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// An empty `Vec` with room for `capacity` tracks.
fn reserve_tracks(capacity: usize) -> Result<Vec<TrackInfo>, CError> {
    #[cfg(test)]
    let request = if REFUSE_TRACKS.with(std::cell::Cell::get) {
        usize::MAX
    } else {
        capacity
    };
    #[cfg(not(test))]
    let request = capacity;
    let mut out: Vec<TrackInfo> = Vec::new();
    out.try_reserve_exact(request)
        .map_err(|_| TrackerError::AllocationFailed {
            bytes: capacity.saturating_mul(std::mem::size_of::<TrackInfo>()),
        })?;
    Ok(out)
}

/// Create a tracker with explicit parameters.
///
/// @param track_update  Smoothness of track updates; higher is more stable,
///                      lower more responsive.
/// @param high_thresh   Confidence above which a detection can start a track.
/// @param match_thresh  IoU required to match a detection to a track.
/// @return a tracker the caller must free with `ef_bytetrack_free`, or `NULL`
///         with `errno` set to `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_bytetrack_new(
    track_update: f32,
    high_thresh: f32,
    match_thresh: f32,
) -> *mut EfByteTrack {
    guard_value(std::ptr::null_mut(), || {
        Ok(Box::into_raw(Box::new(EfByteTrack {
            inner: ByteTrackBuilder::new()
                .track_update(track_update)
                .track_high_conf(high_thresh)
                .track_iou(match_thresh)
                .build(),
        })))
    })
}

/// Create a tracker with the library's defaults.
///
/// @return a tracker the caller must free with `ef_bytetrack_free`, or `NULL`
///         with `errno` set to `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_bytetrack_new_default() -> *mut EfByteTrack {
    guard_value(std::ptr::null_mut(), || {
        Ok(Box::into_raw(Box::new(EfByteTrack {
            inner: ByteTrackBuilder::new().build(),
        })))
    })
}

/// Free a tracker. Freeing `NULL` is a no-op.
///
/// Returns nothing. An internal error leaves the last error
/// `"internal error"` and `errno` `EIO`.
///
/// # Safety
/// `t` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_bytetrack_free(t: *mut EfByteTrack) {
    guard_void(|| {
        if !t.is_null() {
            // SAFETY: the caller guarantees `t` came from this library.
            drop(unsafe { Box::from_raw(t) });
        }
    })
}

/// Advance the tracker by one frame.
///
/// `timestamp` is in nanoseconds and must be monotonic; the tracker uses it for
/// track age and expiry.
///
/// @return a track list the caller must free with `ef_track_info_list_free`, or
///         `NULL` with `errno` set: `EINVAL` for a null tracker or a null
///         `detections` with a nonzero `count`; `ENOMEM` when the frame's
///         storage or its track list cannot be allocated, with the size in
///         `ef_tracker_last_error_bytes()`. On every failure the tracker is
///         unchanged, so the frame may be submitted again.
///
/// # Safety
/// `detections` must point to `count` readable elements, or be `NULL` when
/// `count` is 0. Obtain them from `ef_detect_box_list_data`.
#[no_mangle]
pub unsafe extern "C" fn ef_bytetrack_update(
    t: *mut EfByteTrack,
    detections: *const EfDetectBox,
    count: usize,
    timestamp: u64,
) -> *mut EfTrackInfoList {
    guard_value(std::ptr::null_mut(), || {
        if t.is_null() {
            return Err(CError::Invalid("the tracker is NULL"));
        }
        if detections.is_null() && count != 0 {
            return Err(CError::Invalid("detections is NULL with a nonzero count"));
        }
        // SAFETY: the caller guarantees `count` readable elements.
        let boxes = unsafe { copy_detections(detections, count) }?;
        let mut tracks = reserve_tracks(count)?;
        // SAFETY: `t` is non-null and live per the caller.
        let results = unsafe { &mut *t }.inner.update(&boxes, timestamp)?;
        tracks.extend(results.into_iter().flatten());
        Ok(Box::into_raw(Box::new(EfTrackInfoList { tracks })))
    })
}

/// Every track currently alive, without advancing the tracker.
///
/// @return a track list the caller must free with `ef_track_info_list_free`, or
///         `NULL` with `errno` set: `EINVAL` for a null tracker; `ENOMEM` when
///         the list cannot be allocated, with the size in
///         `ef_tracker_last_error_bytes()`.
///
/// # Safety
/// `t` must be live.
#[no_mangle]
pub unsafe extern "C" fn ef_bytetrack_active_tracks(t: *const EfByteTrack) -> *mut EfTrackInfoList {
    guard_value(std::ptr::null_mut(), || {
        if t.is_null() {
            return Err(CError::Invalid("the tracker is NULL"));
        }
        // SAFETY: `t` is non-null and live per the caller.
        let active = unsafe { &*t }.inner.get_active_tracks()?;
        let mut tracks = reserve_tracks(active.len())?;
        tracks.extend(active.into_iter().map(|a| a.info));
        Ok(Box::into_raw(Box::new(EfTrackInfoList { tracks })))
    })
}

/// Number of tracks.
///
/// @return the count, or 0 with `errno` set to `EINVAL` for a `NULL` list.
///         Set `errno` to 0 before the call to tell a failure from an empty
///         list.
///
/// # Safety
/// `l` must be `NULL` or valid.
#[no_mangle]
pub unsafe extern "C" fn ef_track_info_list_len(l: *const EfTrackInfoList) -> usize {
    guard_value(0, || {
        if l.is_null() {
            return Err(CError::Invalid("the track list is NULL"));
        }
        // SAFETY: `l` is non-null and valid per the caller.
        Ok(unsafe { &*l }.tracks.len())
    })
}

/// Copy track `index` into `out`.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a null argument or an
///         out-of-range index.
///
/// # Safety
/// `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn ef_track_info_list_get(
    l: *const EfTrackInfoList,
    index: usize,
    out: *mut EfTrackInfo,
) -> c_int {
    ffi(|| {
        if l.is_null() || out.is_null() {
            return Err(CError::Invalid("the track list or the output is NULL"));
        }
        // SAFETY: `l` is non-null and valid per the caller.
        let t = unsafe { &*l }
            .tracks
            .get(index)
            .ok_or(CError::Invalid("the track index is out of range"))?;
        // SAFETY: `out` is non-null and writable per the caller.
        unsafe { *out = EfTrackInfo::from(t) };
        Ok(())
    })
}

/// Free a track list. Freeing `NULL` is a no-op.
///
/// Returns nothing. An internal error leaves the last error
/// `"internal error"` and `errno` `EIO`.
///
/// # Safety
/// `l` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_track_info_list_free(l: *mut EfTrackInfoList) {
    guard_void(|| {
        if !l.is_null() {
            // SAFETY: the caller guarantees `l` came from this library.
            drop(unsafe { Box::from_raw(l) });
        }
    })
}

/// Format a track's UUID into `out` as 36 characters plus a NUL.
///
/// `out` must have room for 37 bytes.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` on a null argument.
///
/// # Safety
/// `uuid` must be 16 readable bytes; `out` must be 37 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn ef_uuid_to_string(uuid: *const u8, out: *mut c_char) -> c_int {
    ffi(|| {
        if uuid.is_null() || out.is_null() {
            return Err(CError::Invalid("the uuid or the output is NULL"));
        }
        let mut bytes = [0u8; 16];
        // SAFETY: `uuid` is 16 readable bytes per the caller.
        bytes.copy_from_slice(unsafe { std::slice::from_raw_parts(uuid, 16) });
        let mut buf = [0u8; 37];
        uuid::Uuid::from_bytes(bytes)
            .hyphenated()
            .encode_lower(&mut buf[..36]);
        // SAFETY: `out` is 37 writable bytes per the caller.
        unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr() as *const c_char, out, buf.len()) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tracker_can_be_created_and_freed() {
        unsafe {
            let t = ef_bytetrack_new_default();
            assert!(!t.is_null());
            ef_bytetrack_free(t);
            let t = ef_bytetrack_new(0.5, 0.6, 0.7);
            assert!(!t.is_null());
            ef_bytetrack_free(t);
            ef_bytetrack_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn a_detection_becomes_a_track_with_a_stable_identity() {
        unsafe {
            let t = ef_bytetrack_new_default();
            let mut first = [0u8; 16];
            for frame in 0..2u64 {
                let dets = [EfDetectBox {
                    xmin: 0.10,
                    ymin: 0.10,
                    xmax: 0.30,
                    ymax: 0.30,
                    score: 0.95,
                    label: 1,
                }];
                let list = ef_bytetrack_update(t, dets.as_ptr(), dets.len(), frame * 33_000_000);
                assert!(!list.is_null());
                if frame == 1 {
                    assert_eq!(ef_track_info_list_len(list), 1, "one object, one track");
                    let mut info = EfTrackInfo::default();
                    assert_eq!(ef_track_info_list_get(list, 0, &mut info), 0);
                    assert_ne!(info.uuid, [0u8; 16], "a track must have an identity");
                    first = info.uuid;
                }
                ef_track_info_list_free(list);
            }
            let active = ef_bytetrack_active_tracks(t);
            if ef_track_info_list_len(active) > 0 {
                let mut info = EfTrackInfo::default();
                ef_track_info_list_get(active, 0, &mut info);
                assert_eq!(info.uuid, first, "identity must persist across frames");
            }
            ef_track_info_list_free(active);
            ef_bytetrack_free(t);
        }
    }

    #[test]
    fn null_arguments_are_errors_not_crashes() {
        unsafe {
            let mut out = EfTrackInfo::default();
            errno::set_errno(errno::Errno(0));
            assert!(ef_bytetrack_update(std::ptr::null_mut(), std::ptr::null(), 0, 0).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            let t = ef_bytetrack_new_default();
            errno::set_errno(errno::Errno(0));
            assert!(ef_bytetrack_update(t, std::ptr::null(), 5, 0).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            // An empty frame.
            let empty = ef_bytetrack_update(t, std::ptr::null(), 0, 0);
            assert!(!empty.is_null(), "an empty detection set is a valid frame");
            ef_track_info_list_free(empty);
            ef_bytetrack_free(t);
            errno::set_errno(errno::Errno(0));
            assert!(ef_bytetrack_active_tracks(std::ptr::null()).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            errno::set_errno(errno::Errno(0));
            assert_eq!(ef_track_info_list_len(std::ptr::null()), 0);
            assert_eq!(errno::errno().0, libc::EINVAL);
            errno::set_errno(errno::Errno(0));
            assert_eq!(ef_track_info_list_get(std::ptr::null(), 0, &mut out), -1);
            assert_eq!(errno::errno().0, libc::EINVAL);
            ef_track_info_list_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn a_uuid_formats_to_36_characters_plus_nul() {
        unsafe {
            let bytes = [0xABu8; 16];
            let mut buf = [0 as c_char; 37];
            assert_eq!(ef_uuid_to_string(bytes.as_ptr(), buf.as_mut_ptr()), 0);
            let s = std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
            assert_eq!(s.len(), 36, "hyphenated UUID is 36 chars");
            assert_eq!(s.matches('-').count(), 4);
            errno::set_errno(errno::Errno(0));
            assert_eq!(ef_uuid_to_string(std::ptr::null(), buf.as_mut_ptr()), -1);
            assert_eq!(errno::errno().0, libc::EINVAL);
        }
    }

    #[test]
    fn a_successful_call_leaves_errno_as_the_caller_set_it() {
        unsafe {
            errno::set_errno(errno::Errno(libc::EEXIST));
            let t = ef_bytetrack_new_default();
            assert!(!t.is_null());
            let list = ef_bytetrack_active_tracks(t);
            assert!(!list.is_null());
            assert_eq!(errno::errno().0, libc::EEXIST);
            assert_eq!(ef_track_info_list_len(list), 0);
            assert_eq!(errno::errno().0, libc::EEXIST);
            let mut info = EfTrackInfo::default();
            assert_eq!(ef_track_info_list_get(list, 5, &mut info), -1);
            errno::set_errno(errno::Errno(libc::EEXIST));
            ef_track_info_list_free(list);
            ef_bytetrack_free(t);
            assert_eq!(errno::errno().0, libc::EEXIST);
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_detection_count_that_cannot_be_allocated_is_enomem_with_its_size() {
        unsafe {
            let t = ef_bytetrack_new_default();
            let det = EfDetectBox {
                xmin: 0.0,
                ymin: 0.0,
                xmax: 0.1,
                ymax: 0.1,
                score: 0.9,
                label: 0,
            };
            let count = (isize::MAX as usize) / std::mem::size_of::<CDetectBox>() + 1;
            errno::set_errno(errno::Errno(0));
            assert!(ef_bytetrack_update(t, &det, count, 0).is_null());
            assert_eq!(errno::errno().0, libc::ENOMEM);
            assert_eq!(
                crate::error::ef_tracker_last_error_bytes(),
                count * std::mem::size_of::<CDetectBox>()
            );
            assert_eq!(
                last_message(),
                format!(
                    "cannot allocate {} bytes",
                    count * std::mem::size_of::<CDetectBox>()
                )
            );
            ef_bytetrack_free(t);
        }
    }

    fn last_message() -> String {
        // SAFETY: the pointer is read before this thread calls in again.
        unsafe { std::ffi::CStr::from_ptr(crate::error::ef_tracker_last_error_message()) }
            .to_string_lossy()
            .into_owned()
    }

    /// The identity, update count and last update of every active track.
    unsafe fn snapshot(t: *const EfByteTrack) -> Vec<([u8; 16], i32, u64)> {
        let list = unsafe { ef_bytetrack_active_tracks(t) };
        assert!(!list.is_null());
        let n = unsafe { ef_track_info_list_len(list) };
        let mut out = Vec::new();
        for i in 0..n {
            let mut info = EfTrackInfo::default();
            assert_eq!(unsafe { ef_track_info_list_get(list, i, &mut info) }, 0);
            out.push((info.uuid, info.count, info.last_updated));
        }
        unsafe { ef_track_info_list_free(list) };
        out
    }

    #[test]
    fn a_refused_track_list_leaves_the_tracker_unchanged() {
        unsafe {
            let t = ef_bytetrack_new_default();
            let dets = [EfDetectBox {
                xmin: 0.10,
                ymin: 0.10,
                xmax: 0.30,
                ymax: 0.30,
                score: 0.95,
                label: 1,
            }];
            for frame in 0..2u64 {
                let l = ef_bytetrack_update(t, dets.as_ptr(), dets.len(), frame * 33_000_000);
                assert!(!l.is_null());
                ef_track_info_list_free(l);
            }
            let before = snapshot(t);
            assert!(!before.is_empty());

            REFUSE_TRACKS.with(|r| r.set(true));
            errno::set_errno(errno::Errno(0));
            let refused = ef_bytetrack_update(t, dets.as_ptr(), dets.len(), 66_000_000);
            REFUSE_TRACKS.with(|r| r.set(false));
            assert!(refused.is_null());
            assert_eq!(errno::errno().0, libc::ENOMEM);
            let bytes = std::mem::size_of::<TrackInfo>();
            assert_eq!(crate::error::ef_tracker_last_error_bytes(), bytes);
            assert_eq!(last_message(), format!("cannot allocate {bytes} bytes"));
            assert_eq!(
                snapshot(t),
                before,
                "a refused frame leaves the tracker as it was"
            );

            let again = ef_bytetrack_update(t, dets.as_ptr(), dets.len(), 66_000_000);
            assert!(!again.is_null(), "the refused frame can be submitted again");
            assert_eq!(ef_track_info_list_len(again), 1);
            ef_track_info_list_free(again);
            assert_ne!(snapshot(t), before);
            ef_bytetrack_free(t);
        }
    }
}
