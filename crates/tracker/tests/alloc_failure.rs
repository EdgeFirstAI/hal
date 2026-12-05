// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Tracker calls under a refusing allocator return
//! [`TrackerError::AllocationFailed`] and leave the tracker as it was, so the
//! next call matches a tracker that never saw the refused frame.
//!
//! Every test holds [`SERIAL`] for its whole body. A refused call runs armed
//! at [`THRESHOLD`]; everything else runs disarmed.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

use edgefirst_alloc_fault::{
    fail_allocations_from, failed_allocations, FailingAllocator, THRESHOLD,
};
use edgefirst_tracker::kalman::{ConstantVelocityXYAHModel2, GatingDistanceMetric};
use edgefirst_tracker::{
    ActiveTrackInfo, ByteTrack, ByteTrackBuilder, DetectionBox, MockDetection, TrackInfo, Tracker,
    TrackerError,
};
use nalgebra::{Dyn, OMatrix, U4};
use std::sync::{Mutex, MutexGuard};

#[global_allocator]
static ALLOCATOR: FailingAllocator = FailingAllocator;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// `n` disjoint unit-spaced boxes of score 0.9, each moved by `shift`.
fn grid(n: usize, shift: f32) -> Vec<MockDetection> {
    let side = (n as f32).sqrt().ceil() as usize;
    (0..n)
        .map(|i| {
            let x = (i % side) as f32 + shift;
            let y = (i / side) as f32 + shift;
            MockDetection::new([x, y, x + 0.8, y + 0.8], 0.9, 0)
        })
        .collect()
}

fn tracker() -> ByteTrack<MockDetection> {
    ByteTrackBuilder::new().build()
}

/// Everything in a [`TrackInfo`] but the identity.
fn fields(info: &TrackInfo) -> ([f32; 4], i32, u64, u64) {
    (
        info.tracked_location,
        info.count,
        info.created,
        info.last_updated,
    )
}

fn assert_updates_equal(got: &[Option<TrackInfo>], want: &[Option<TrackInfo>]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.as_ref().map(fields), w.as_ref().map(fields));
    }
}

fn assert_active_equal(
    got: &[ActiveTrackInfo<MockDetection>],
    want: &[ActiveTrackInfo<MockDetection>],
) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert_eq!(fields(&g.info), fields(&w.info));
        assert_eq!(g.last_box.bbox(), w.last_box.bbox());
    }
}

/// Warms a tracker with `warm` at time 1, refuses an update with `refused` at
/// time 2, then checks that an update with `next` at time 3 and the active
/// tracks match a copy taken before the refused update.
fn refused_update_leaves_the_tracker_unchanged(
    warm: &[MockDetection],
    refused: &[MockDetection],
    next: &[MockDetection],
) {
    let mut tracker = tracker();
    if !warm.is_empty() {
        tracker.update(warm, 1).unwrap();
    }
    let mut reference = tracker.clone();

    let before = failed_allocations();
    let armed = {
        let _armed = fail_allocations_from(THRESHOLD);
        tracker.update(refused, 2)
    };
    assert!(
        matches!(armed, Err(TrackerError::AllocationFailed { .. })),
        "expected AllocationFailed, got {armed:?}"
    );
    assert!(failed_allocations() > before, "no allocation was refused");
    assert_eq!(tracker.frame_count, reference.frame_count);
    assert_eq!(tracker.tracklets.len(), reference.tracklets.len());

    let got = tracker.update(next, 3).unwrap();
    let want = reference.update(next, 3).unwrap();
    assert_updates_equal(&got, &want);
    assert_eq!(tracker.frame_count, reference.frame_count);
    assert_active_equal(
        &tracker.get_active_tracks().unwrap(),
        &reference.get_active_tracks().unwrap(),
    );
    for (g, w) in tracker.tracklets.iter().zip(&reference.tracklets) {
        if w.created == 1 {
            assert_eq!(g.id, w.id);
        }
    }
}

#[test]
fn refused_first_frame_then_repeat_tracks_every_box() {
    let _serial = serial();
    let boxes = grid(5_000, 0.0);
    let mut tracker = tracker();
    let before = failed_allocations();
    let armed = {
        let _armed = fail_allocations_from(THRESHOLD);
        tracker.update(&boxes, 1)
    };
    assert!(
        matches!(armed, Err(TrackerError::AllocationFailed { .. })),
        "expected AllocationFailed, got {armed:?}"
    );
    assert!(failed_allocations() > before, "no allocation was refused");
    assert_eq!(tracker.frame_count, 0);
    assert!(tracker.tracklets.is_empty());

    let got = tracker.update(&boxes, 1).unwrap();
    let want = self::tracker().update(&boxes, 1).unwrap();
    assert_updates_equal(&got, &want);
    assert!(got.iter().all(Option::is_some));
    assert_eq!(tracker.tracklets.len(), boxes.len());
}

#[test]
fn refused_per_detection_storage_leaves_the_tracker_unchanged() {
    let _serial = serial();
    refused_update_leaves_the_tracker_unchanged(&grid(50, 0.0), &grid(5_000, 0.0), &grid(60, 0.05));
}

#[test]
fn refused_cost_matrix_leaves_the_tracker_unchanged() {
    let _serial = serial();
    refused_update_leaves_the_tracker_unchanged(&grid(50, 0.0), &grid(300, 0.02), &grid(60, 0.05));
}

#[test]
fn refused_tracklet_storage_leaves_the_tracker_unchanged() {
    let _serial = serial();
    refused_update_leaves_the_tracker_unchanged(&[], &grid(200, 0.0), &grid(60, 0.05));
}

#[test]
fn a_warmed_update_reuses_its_cost_matrix() {
    let _serial = serial();
    let mut tracker = tracker();
    let boxes = grid(300, 0.0);
    tracker.update(&boxes, 1).unwrap();
    tracker.update(&grid(300, 0.02), 2).unwrap();
    let low: Vec<MockDetection> = grid(300, 0.04)
        .into_iter()
        .map(|b| MockDetection::new(b.bbox(), 0.5, 0))
        .collect();
    let before = failed_allocations();
    let armed = {
        let _armed = fail_allocations_from(THRESHOLD);
        tracker.update(&low, 3).map(|v| v.len())
    };
    assert_eq!(armed, Ok(300));
    assert_eq!(failed_allocations(), before);
}

#[test]
fn refused_active_tracks_then_repeat_lists_them() {
    let _serial = serial();
    let mut tracker = tracker();
    tracker.update(&grid(2_000, 0.0), 1).unwrap();
    let before = failed_allocations();
    let armed = {
        let _armed = fail_allocations_from(THRESHOLD);
        tracker.get_active_tracks().map(|v| v.len())
    };
    assert!(
        matches!(armed, Err(TrackerError::AllocationFailed { .. })),
        "expected AllocationFailed, got {armed:?}"
    );
    assert!(failed_allocations() > before, "no allocation was refused");
    assert_eq!(tracker.get_active_tracks().unwrap().len(), 2_000);
}

#[test]
fn refused_gating_distances_then_repeat_computes_them() {
    let _serial = serial();
    let mut filter = ConstantVelocityXYAHModel2::new(&[0.5, 0.5, 1.0, 0.5], 0.25);
    filter.predict();
    let rows = THRESHOLD / size_of::<f32>() + 1;
    let measurements = OMatrix::<f32, Dyn, U4>::from_fn(rows, |r, c| (r + c) as f32 * 1e-3);
    for metric in [
        GatingDistanceMetric::Gaussian,
        GatingDistanceMetric::Mahalanobis,
    ] {
        let before = failed_allocations();
        let armed = {
            let _armed = fail_allocations_from(THRESHOLD);
            filter
                .gating_distance(&measurements, false, metric)
                .map(|v| v.len())
        };
        assert!(
            matches!(armed, Err(TrackerError::AllocationFailed { .. })),
            "expected AllocationFailed, got {armed:?}"
        );
        assert!(failed_allocations() > before, "no allocation was refused");
        let got = filter
            .gating_distance(&measurements, false, metric)
            .unwrap();
        assert_eq!(got.len(), rows);
    }
}
