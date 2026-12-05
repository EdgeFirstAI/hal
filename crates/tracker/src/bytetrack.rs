// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! ByteTrack: two-pass detection-to-tracklet association.
//!
//! [`ByteTrack`] is the crate's implementation of the [`Tracker`] trait.
//! Each [`Tracker::update`] call predicts every tracklet forward with its
//! Kalman filter, then matches detections in two passes: high-confidence
//! detections (score >= `track_high_conf`) against all tracklets first, then
//! the leftover low-confidence detections against whatever went unmatched.
//!
//! Both passes solve the assignment with LAPJV over an IoU cost matrix.
//! Unmatched detections spawn tracklets; tracklets that go
//! `track_extra_lifespan` without a match are deleted.
//!
//! Build one with [`ByteTrackBuilder`]; see the crate root for a worked
//! example.

use crate::{
    alloc, kalman::ConstantVelocityXYAHModel2, ActiveTrackInfo, DetectionBox, TrackInfo, Tracker,
    TrackerError,
};
use lapjv::{lapjv, Matrix};
use log::trace;
use uuid::Uuid;

/// Builder for [`ByteTrack`] with fluent setter methods.
///
/// [`ByteTrackBuilder::new`] (or `Default::default()`) starts from the
/// defaults; [`ByteTrackBuilder::build`] constructs the tracker.
///
/// # Example
///
/// ```rust
/// use edgefirst_tracker::bytetrack::ByteTrackBuilder;
///
/// let tracker = ByteTrackBuilder::new()
///     .track_high_conf(0.5)          // accept more low-quality detections
///     .track_extra_lifespan(1_000_000_000) // keep lost tracks for 1 s
///     .build::<edgefirst_tracker::MockDetection>();
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ByteTrackBuilder {
    track_extra_lifespan: u64,
    track_high_conf: f32,
    track_iou: f32,
    track_update: f32,
}

impl Default for ByteTrackBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteTrackBuilder {
    /// Creates a new ByteTrackBuilder with default parameters.
    /// These defaults are:
    /// - track_high_conf: 0.7
    /// - track_iou: 0.25
    /// - track_update: 0.25
    /// - track_extra_lifespan: 500_000_000 (0.5 seconds)
    /// # Examples
    /// ```rust
    /// use edgefirst_tracker::{bytetrack::ByteTrackBuilder, Tracker, MockDetection};
    /// let mut tracker = ByteTrackBuilder::new().build();
    /// assert_eq!(tracker.track_high_conf, 0.7);
    /// assert_eq!(tracker.track_iou, 0.25);
    /// assert_eq!(tracker.track_update, 0.25);
    /// assert_eq!(tracker.track_extra_lifespan, 500_000_000);
    /// # let boxes = Vec::<MockDetection>::new();
    /// # tracker.update(&boxes, 0).unwrap();
    /// ```
    pub fn new() -> Self {
        Self {
            track_high_conf: 0.7,
            track_iou: 0.25,
            track_update: 0.25,
            track_extra_lifespan: 500_000_000,
        }
    }

    /// Sets the extra lifespan for tracks in nanoseconds.
    pub fn track_extra_lifespan(mut self, lifespan: u64) -> Self {
        self.track_extra_lifespan = lifespan;
        self
    }

    /// Sets the high confidence threshold for tracking.
    pub fn track_high_conf(mut self, conf: f32) -> Self {
        self.track_high_conf = conf;
        self
    }

    /// Sets the IOU threshold for tracking.
    pub fn track_iou(mut self, iou: f32) -> Self {
        self.track_iou = iou;
        self
    }

    /// Sets the update rate for the Kalman filter.
    pub fn track_update(mut self, update: f32) -> Self {
        self.track_update = update;
        self
    }

    /// Builds the ByteTrack tracker with the specified parameters.
    /// # Examples
    /// ```rust
    /// use edgefirst_tracker::{bytetrack::ByteTrackBuilder, Tracker, MockDetection};
    /// let mut tracker = ByteTrackBuilder::new()
    ///     .track_high_conf(0.8)
    ///     .track_iou(0.3)
    ///     .track_update(0.2)
    ///     .track_extra_lifespan(1_000_000_000)
    ///     .build();
    /// assert_eq!(tracker.track_high_conf, 0.8);
    /// assert_eq!(tracker.track_iou, 0.3);
    /// assert_eq!(tracker.track_update, 0.2);
    /// assert_eq!(tracker.track_extra_lifespan, 1_000_000_000);
    /// # let boxes = Vec::<MockDetection>::new();
    /// # tracker.update(&boxes, 0).unwrap();
    /// ```
    pub fn build<T: DetectionBox>(self) -> ByteTrack<T> {
        ByteTrack {
            track_extra_lifespan: self.track_extra_lifespan,
            track_high_conf: self.track_high_conf,
            track_iou: self.track_iou,
            track_update: self.track_update,
            tracklets: Vec::new(),
            frame_count: 0,
            cost_buffer: Vec::new(),
        }
    }
}

/// ByteTrack multi-object tracker, the concrete [`Tracker`] implementation.
///
/// Construct it with [`ByteTrackBuilder`]; the derived `Default` zeroes the
/// public fields.
///
/// # Algorithm overview
///
/// Each call to [`Tracker::update`] runs a two-pass IoU matching loop:
///
/// 1. **Predict.** Every active tracklet's Kalman filter advances one step,
///    predicting where the object should appear this frame.
/// 2. **High-confidence pass.** Detections scoring ≥ `track_high_conf` are
///    assigned to existing tracklets via LAPJV linear assignment on an IoU cost
///    matrix (cells below `track_iou` are set to `INVALID_MATCH`).
/// 3. **Low-confidence pass.** Remaining unmatched tracklets are tried against
///    all remaining detections (any score).
/// 4. **Expire.** Tracklets whose `last_updated` is more than `track_extra_lifespan`
///    nanoseconds behind `timestamp` are removed.
/// 5. **Spawn.** Unmatched high-confidence detections spawn new tracklets.
///
/// # Thread safety
///
/// `ByteTrack<T>` is `Send + Sync` (provided `T: Send + Sync`). Mutable
/// methods take `&mut self`; callers that share a tracker across threads must
/// serialize with an external mutex.
#[allow(dead_code)]
#[derive(Default, Debug, Clone)]
pub struct ByteTrack<T: DetectionBox> {
    /// How long (in nanoseconds) a tracklet may go unmatched before it is
    /// deleted. Default: 500 ms (500_000_000 ns).
    pub track_extra_lifespan: u64,

    /// Minimum detection score to enter the high-confidence matching pass and
    /// to spawn new tracklets. Default: 0.7.
    pub track_high_conf: f32,

    /// Minimum IoU required for a detection–tracklet assignment to be accepted.
    /// Pairs below this threshold are set to `INVALID_MATCH` in the cost matrix.
    /// Default: 0.25.
    pub track_iou: f32,

    /// Kalman filter measurement gain (0–1). Lower values trust the Kalman
    /// prediction more; higher values follow the raw detection more closely.
    /// Default: 0.25.
    pub track_update: f32,

    /// All currently active tracklets (matched or unmatched-but-not-expired).
    pub tracklets: Vec<Tracklet<T>>,

    /// Running count of frames processed since the tracker was created.
    /// Incremented on every [`Tracker::update`] call, including empty frames.
    pub frame_count: i32,

    /// Storage of the cost matrix, grown to the largest matrix so far.
    cost_buffer: Vec<f32>,
}

/// Internal state for one tracked object.
///
/// Not part of the public API contract. The public view of a tracklet is
/// [`TrackInfo`] (returned by [`Tracker::update`]) or [`ActiveTrackInfo`]
/// (returned by [`Tracker::get_active_tracks`]).
#[derive(Debug, Clone)]
pub struct Tracklet<T: DetectionBox> {
    /// Globally unique identifier, assigned at tracklet creation and preserved
    /// until the tracklet is deleted. Surfaced via [`TrackInfo::uuid`].
    pub id: Uuid,

    /// Kalman filter modeling the tracklet's position and velocity in XYAH
    /// space (`[x_center, y_center, aspect, height]` + their derivatives).
    pub filter: ConstantVelocityXYAHModel2<f32>,

    /// Number of frames this tracklet has been matched to a detection. Starts
    /// at 1 on the frame of creation. Surfaced via [`TrackInfo::count`].
    pub count: i32,

    /// Timestamp passed to [`Tracker::update`] on the frame this tracklet was
    /// created. Surfaced via [`TrackInfo::created`].
    pub created: u64,

    /// Timestamp passed to [`Tracker::update`] on the most recent frame this
    /// tracklet was matched to a detection. Tracklets are deleted when
    /// `timestamp - last_updated > track_extra_lifespan`.
    pub last_updated: u64,

    /// The raw detection box from the most recent match. Surfaced via
    /// [`ActiveTrackInfo::last_box`]. Not Kalman-smoothed.
    pub last_box: T,
}

impl<T: DetectionBox> Tracklet<T> {
    fn update(&mut self, detect_box: &T, ts: u64) {
        self.count += 1;
        self.last_updated = ts;
        self.filter.update(&xyxy_to_xyah(&detect_box.bbox()));
        self.last_box = detect_box.clone();
    }

    /// Return the current Kalman-predicted bounding box in XYXY format.
    ///
    /// Projects the filter's 8-D XYAH mean into 4-D measurement space and
    /// converts back to `[xmin, ymin, xmax, ymax]`.  This is the value
    /// surfaced in [`TrackInfo::tracked_location`].
    pub fn get_predicted_location(&self) -> [f32; 4] {
        let projected = self.filter.project().0;
        let predicted_xyah = projected.as_slice();
        xyah_to_xyxy(predicted_xyah)
    }
}

fn xyxy_to_xyah(vaal_box: &[f32; 4]) -> [f32; 4] {
    let x = (vaal_box[2] + vaal_box[0]) / 2.0;
    let y = (vaal_box[3] + vaal_box[1]) / 2.0;
    let w = (vaal_box[2] - vaal_box[0]).max(EPSILON);
    let h = (vaal_box[3] - vaal_box[1]).max(EPSILON);
    let a = w / h;

    [x, y, a, h]
}

fn xyah_to_xyxy(xyah: &[f32]) -> [f32; 4] {
    assert!(xyah.len() >= 4);
    let [x, y, a, h] = xyah[0..4] else {
        unreachable!()
    };
    let w = h * a;
    [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0]
}

const INVALID_MATCH: f32 = 1000000.0;
const EPSILON: f32 = 0.00001;

fn iou(box1: &[f32], box2: &[f32]) -> f32 {
    let intersection = (box1[2].min(box2[2]) - box1[0].max(box2[0])).max(0.0)
        * (box1[3].min(box2[3]) - box1[1].max(box2[1])).max(0.0);

    let union = (box1[2] - box1[0]) * (box1[3] - box1[1])
        + (box2[2] - box2[0]) * (box2[3] - box2[1])
        - intersection;

    if union <= EPSILON {
        return 0.0;
    }

    intersection / union
}

fn box_cost<T: DetectionBox>(
    track: &Tracklet<T>,
    new_box: &T,
    distance: f32,
    score_threshold: f32,
    iou_threshold: f32,
) -> f32 {
    let _ = distance;

    if new_box.score() < score_threshold {
        return INVALID_MATCH;
    }

    // IoU between the predicted box and the detection box.
    let predicted_xyah = track.filter.mean.as_slice();
    let expected = xyah_to_xyxy(predicted_xyah);
    let iou = iou(&expected, &new_box.bbox());
    if iou < iou_threshold {
        return INVALID_MATCH;
    }
    (1.5 - new_box.score()) + (1.5 - iou)
}

impl<T: DetectionBox> ByteTrack<T> {
    /// The cost of assigning detection `x` to tracklet `y`; `0.0` outside the
    /// detections or tracklets of the square cost matrix.
    fn cost(
        &self,
        boxes: &[T],
        (x, y): (usize, usize),
        score_threshold: f32,
        iou_threshold: f32,
        box_filter: &[bool],
        track_filter: &[bool],
    ) -> f32 {
        if x < boxes.len() && y < self.tracklets.len() {
            if box_filter[x] || track_filter[y] {
                INVALID_MATCH
            } else {
                box_cost(
                    &self.tracklets[y],
                    &boxes[x],
                    0.0,
                    score_threshold,
                    iou_threshold,
                )
            }
        } else {
            0.0
        }
    }

    /// A `dims` × `dims` cost matrix over the cost buffer, which grows when it
    /// holds fewer than `dims * dims` elements and stays empty until
    /// [`Self::restore_costs`] returns it. The buffer is unchanged when its
    /// growth fails.
    fn take_costs(&mut self, dims: usize) -> Result<Matrix<f32>, TrackerError> {
        let len = dims
            .checked_mul(dims)
            .ok_or(TrackerError::AllocationFailed { bytes: usize::MAX })?;
        let mut data = std::mem::take(&mut self.cost_buffer);
        if data.len() < len {
            if data.try_reserve(len - data.len()).is_err() {
                self.cost_buffer = data;
                return Err(alloc::failed::<f32>(len));
            }
            #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
            data.resize(len, 0.0);
        } else {
            data.truncate(len);
        }
        Matrix::from_shape_vec((dims, dims), data).map_err(|_| alloc::failed::<f32>(len))
    }

    /// Returns the storage of `costs` to the cost buffer.
    fn restore_costs(&mut self, costs: Matrix<f32>) {
        self.cost_buffer = costs.into_raw_vec_and_offset().0;
    }

    /// Writes into `costs` the cost of every detection–tracklet pair.
    fn fill_costs(
        &self,
        costs: &mut Matrix<f32>,
        boxes: &[T],
        score_threshold: f32,
        matched: &[bool],
        tracked: &[bool],
    ) {
        for (xy, c) in costs.indexed_iter_mut() {
            *c = self.cost(boxes, xy, score_threshold, self.track_iou, matched, tracked);
        }
    }

    /// Process assignments from linear assignment and update tracking state.
    /// Returns true if any matches were made.
    #[allow(clippy::too_many_arguments)]
    fn process_assignments(
        &mut self,
        assignments: &[usize],
        boxes: &[T],
        costs: &Matrix<f32>,
        matched: &mut [bool],
        tracked: &mut [bool],
        matched_info: &mut [Option<TrackInfo>],
        timestamp: u64,
        log_assignments: bool,
    ) {
        for (i, &x) in assignments.iter().enumerate() {
            if i >= boxes.len() || x >= self.tracklets.len() {
                continue;
            }

            if costs[(i, x)] >= INVALID_MATCH {
                continue;
            }

            if matched[i] || tracked[x] {
                continue;
            }

            if log_assignments {
                trace!(
                    "Cost: {} Box: {:#?} UUID: {} Mean: {}",
                    costs[(i, x)],
                    boxes[i],
                    self.tracklets[x].id,
                    self.tracklets[x].filter.mean
                );
            }

            matched[i] = true;
            matched_info[i] = Some(TrackInfo {
                uuid: self.tracklets[x].id,
                count: self.tracklets[x].count,
                created: self.tracklets[x].created,
                tracked_location: self.tracklets[x].get_predicted_location(),
                last_updated: timestamp,
            });
            tracked[x] = true;
            self.tracklets[x].update(&boxes[i], timestamp);
        }
    }

    /// Remove expired tracklets based on timestamp.
    fn remove_expired_tracklets(&mut self, timestamp: u64) {
        for i in (0..self.tracklets.len()).rev() {
            let expiry = self.tracklets[i].last_updated + self.track_extra_lifespan;
            if expiry < timestamp {
                trace!("Tracklet removed: {:?}", self.tracklets[i].id);
                let _ = self.tracklets.swap_remove(i);
            }
        }
    }

    /// Create new tracklets from unmatched high-confidence boxes.
    fn create_new_tracklets(
        &mut self,
        boxes: &[T],
        high_conf_indices: &[usize],
        matched: &[bool],
        matched_info: &mut [Option<TrackInfo>],
        timestamp: u64,
    ) {
        for &i in high_conf_indices {
            if matched[i] {
                continue;
            }

            let id = Uuid::new_v4();
            let new_tracklet = Tracklet {
                id,
                filter: ConstantVelocityXYAHModel2::new(
                    &xyxy_to_xyah(&boxes[i].bbox()),
                    self.track_update,
                ),
                last_updated: timestamp,
                count: 1,
                created: timestamp,
                last_box: boxes[i].clone(),
            };
            matched_info[i] = Some(TrackInfo {
                uuid: new_tracklet.id,
                count: new_tracklet.count,
                created: new_tracklet.created,
                tracked_location: new_tracklet.get_predicted_location(),
                last_updated: timestamp,
            });
            self.tracklets.push(new_tracklet);
        }
    }
}

impl<T> Tracker<T> for ByteTrack<T>
where
    T: DetectionBox,
{
    fn update(
        &mut self,
        boxes: &[T],
        timestamp: u64,
    ) -> Result<Vec<Option<TrackInfo>>, TrackerError> {
        let span = tracing::trace_span!(
            "tracker.update",
            n_detections = boxes.len(),
            n_tracklets = self.tracklets.len(),
            timestamp,
        );
        let _enter = span.enter();

        // Identify high-confidence detections
        let high_conf_ind: Vec<usize> = alloc::try_collect(
            boxes
                .iter()
                .enumerate()
                .filter(|(_, b)| b.score() >= self.track_high_conf)
                .map(|(x, _)| x),
        )?;

        let mut matched = alloc::try_vec_filled(boxes.len(), false)?;
        let mut tracked = alloc::try_vec_filled(self.tracklets.len(), false)?;
        let mut matched_info = alloc::try_vec_filled(boxes.len(), None)?;

        // The cost matrix is square.
        let mut costs = if self.tracklets.is_empty() {
            None
        } else {
            Some(self.take_costs(boxes.len().max(self.tracklets.len()))?)
        };
        if self.tracklets.try_reserve(high_conf_ind.len()).is_err() {
            if let Some(costs) = costs {
                self.restore_costs(costs);
            }
            return Err(alloc::failed::<Tracklet<T>>(
                self.tracklets.len().saturating_add(high_conf_ind.len()),
            ));
        }

        self.frame_count += 1;

        if let Some(costs) = &mut costs {
            {
                let _s = tracing::trace_span!("tracker.update.predict").entered();
                for track in &mut self.tracklets {
                    track.filter.predict();
                }
            }

            // First pass: match high-confidence detections
            {
                let _s = tracing::trace_span!("tracker.update.match_high_conf").entered();
                self.fill_costs(costs, boxes, self.track_high_conf, &matched, &tracked);
                // ABORT: lapjv::lapjv allocates its working and result vectors,
                // each as long as a side of `costs`, with the infallible
                // allocator; the process aborts when one cannot be allocated.
                if let Ok(ans) = lapjv(costs) {
                    self.process_assignments(
                        &ans.0,
                        boxes,
                        costs,
                        &mut matched,
                        &mut tracked,
                        &mut matched_info,
                        timestamp,
                        false,
                    );
                }
            }

            // Second pass: match remaining tracklets to low-confidence detections
            let _s = tracing::trace_span!("tracker.update.match_low_conf").entered();
            self.fill_costs(costs, boxes, 0.0, &matched, &tracked);
            // ABORT: lapjv::lapjv allocates its working and result vectors,
            // each as long as a side of `costs`, with the infallible
            // allocator; the process aborts when one cannot be allocated.
            if let Ok(ans) = lapjv(costs) {
                self.process_assignments(
                    &ans.0,
                    boxes,
                    costs,
                    &mut matched,
                    &mut tracked,
                    &mut matched_info,
                    timestamp,
                    true,
                );
            }
        }
        if let Some(costs) = costs {
            self.restore_costs(costs);
        }

        self.remove_expired_tracklets(timestamp);

        self.create_new_tracklets(
            boxes,
            &high_conf_ind,
            &matched,
            &mut matched_info,
            timestamp,
        );

        Ok(matched_info)
    }

    fn get_active_tracks(&self) -> Result<Vec<ActiveTrackInfo<T>>, TrackerError> {
        alloc::try_collect(self.tracklets.iter().map(|t| ActiveTrackInfo {
            info: TrackInfo {
                uuid: t.id,
                tracked_location: t.get_predicted_location(),
                count: t.count,
                created: t.created,
                last_updated: t.last_updated,
            },
            last_box: t.last_box.clone(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    #[test]
    fn test_vaalbox_xyah_roundtrip() {
        let box1 = [0.0134, 0.02135, 0.12438, 0.691];
        let xyah = xyxy_to_xyah(&box1);
        let box2 = xyah_to_xyxy(&xyah);

        assert!((box1[0] - box2[0]).abs() < f32::EPSILON);
        assert!((box1[1] - box2[1]).abs() < f32::EPSILON);
        assert!((box1[2] - box2[2]).abs() < f32::EPSILON);
        assert!((box1[3] - box2[3]).abs() < f32::EPSILON);
    }

    #[test]
    fn test_iou_identical_boxes() {
        let box1 = [0.1, 0.1, 0.5, 0.5];
        let box2 = [0.1, 0.1, 0.5, 0.5];
        let result = iou(&box1, &box2);
        assert!(
            (result - 1.0).abs() < 0.001,
            "IOU of identical boxes should be 1.0"
        );
    }

    #[test]
    fn test_iou_no_overlap() {
        let box1 = [0.0, 0.0, 0.2, 0.2];
        let box2 = [0.5, 0.5, 0.7, 0.7];
        let result = iou(&box1, &box2);
        assert!(result < 0.001, "IOU of non-overlapping boxes should be ~0");
    }

    #[test]
    fn test_iou_partial_overlap() {
        let box1 = [0.0, 0.0, 0.5, 0.5];
        let box2 = [0.25, 0.25, 0.75, 0.75];
        let result = iou(&box1, &box2);
        assert!(result > 0.1 && result < 0.2, "IOU should be ~0.14");
    }

    #[test]
    fn test_bytetrack_new() {
        let tracker: ByteTrack<MockDetection> = ByteTrackBuilder::new().build();
        assert_eq!(tracker.frame_count, 0);
        assert!(tracker.tracklets.is_empty());
        assert_eq!(tracker.track_high_conf, 0.7);
        assert_eq!(tracker.track_iou, 0.25);
    }

    #[test]
    fn test_bytetrack_single_detection_creates_tracklet() {
        let mut tracker = ByteTrackBuilder::new().build();
        let detections = vec![MockDetection::new([0.1, 0.1, 0.3, 0.3], 0.9, 0)];

        let results = tracker.update(&detections, 1000).unwrap();

        assert_eq!(results.len(), 1);
        assert!(
            results[0].is_some(),
            "High-confidence detection should create tracklet"
        );
        assert_eq!(tracker.tracklets.len(), 1);
        assert_eq!(tracker.frame_count, 1);
    }

    #[test]
    fn test_bytetrack_low_confidence_no_tracklet() {
        let mut tracker = ByteTrackBuilder::new().build();
        // Score below track_high_conf (0.7)
        let detections = vec![MockDetection::new([0.1, 0.1, 0.3, 0.3], 0.5, 0)];

        let results = tracker.update(&detections, 1000).unwrap();

        assert_eq!(results.len(), 1);
        assert!(
            results[0].is_none(),
            "Low-confidence detection should not create tracklet"
        );
        assert!(tracker.tracklets.is_empty());
    }

    #[test]
    fn test_bytetrack_tracking_across_frames() {
        let mut tracker = ByteTrackBuilder::new().build();

        // Frame 1: create a tracklet.
        let det1 = vec![MockDetection::new([0.2, 0.2, 0.4, 0.4], 0.9, 0)];
        let res1 = tracker.update(&det1, 1000).unwrap();
        assert!(res1[0].is_some());
        let uuid1 = res1[0].unwrap().uuid;
        assert_eq!(tracker.tracklets.len(), 1);
        assert_eq!(tracker.tracklets[0].count, 1);

        // Frame 2: same location.
        let det2 = vec![MockDetection::new([0.2, 0.2, 0.4, 0.4], 0.9, 0)];
        let res2 = tracker.update(&det2, 2000).unwrap();
        assert!(res2[0].is_some());
        let info2 = res2[0].unwrap();

        assert_eq!(tracker.tracklets.len(), 1, "Should still have one tracklet");
        assert_eq!(info2.uuid, uuid1, "Should match same tracklet");
        assert_eq!(tracker.tracklets[0].count, 2, "Internal count should be 2");
    }

    #[test]
    fn test_bytetrack_multiple_detections() {
        let mut tracker = ByteTrackBuilder::new().build();

        let detections = vec![
            MockDetection::new([0.1, 0.1, 0.2, 0.2], 0.9, 0),
            MockDetection::new([0.5, 0.5, 0.6, 0.6], 0.85, 0),
            MockDetection::new([0.8, 0.8, 0.9, 0.9], 0.95, 0),
        ];

        let results = tracker.update(&detections, 1000).unwrap();

        assert_eq!(results.len(), 3);
        assert!(results.iter().all(|r| r.is_some()));
        assert_eq!(tracker.tracklets.len(), 3);
    }

    #[test]
    fn test_bytetrack_tracklet_expiry() {
        let mut tracker = ByteTrackBuilder::new().build();
        tracker.track_extra_lifespan = 1000;

        // Create tracklet
        let det1 = vec![MockDetection::new([0.1, 0.1, 0.3, 0.3], 0.9, 0)];
        tracker.update(&det1, 1000).unwrap();
        assert_eq!(tracker.tracklets.len(), 1);

        // Update with no detections after the lifespan.
        let empty: Vec<MockDetection> = vec![];
        tracker.update(&empty, 3000).unwrap();

        assert!(tracker.tracklets.is_empty(), "Tracklet should have expired");
    }

    /// `n` disjoint boxes of score 0.9 on a row, each moved by `shift`.
    fn row_of_boxes(n: usize, shift: f32) -> Vec<MockDetection> {
        (0..n)
            .map(|i| {
                let x = i as f32 + shift;
                MockDetection::new([x, shift, x + 0.8, shift + 0.8], 0.9, 0)
            })
            .collect()
    }

    #[test]
    fn a_reused_cost_buffer_tracks_as_a_fresh_one() {
        let mut reused = ByteTrackBuilder::new().build();
        let mut fresh = ByteTrackBuilder::new().build();
        let frames = [(12, 0.0), (3, 0.02), (20, 0.04), (7, 0.06), (20, 0.08)];
        for (ts, &(n, shift)) in (1u64..).zip(&frames) {
            let boxes = row_of_boxes(n, shift);
            fresh.cost_buffer = Vec::new();
            let got = reused.update(&boxes, ts).unwrap();
            let want = fresh.update(&boxes, ts).unwrap();
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(
                    g.map(|g| (g.tracked_location, g.count, g.created)),
                    w.map(|w| (w.tracked_location, w.count, w.created))
                );
            }
        }
        assert!(reused.cost_buffer.capacity() >= 20 * 20);
    }

    #[test]
    fn test_bytetrack_get_active_tracks() {
        let mut tracker = ByteTrackBuilder::new().build();

        let detections = vec![
            MockDetection::new([0.1, 0.1, 0.2, 0.2], 0.9, 0),
            MockDetection::new([0.5, 0.5, 0.6, 0.6], 0.85, 0),
        ];
        tracker.update(&detections, 1000).unwrap();

        let active = tracker.get_active_tracks().unwrap();
        assert_eq!(active.len(), 2);
        assert!(active.iter().all(|t| t.info.count == 1));
        assert!(active.iter().all(|t| t.info.created == 1000));
    }

    #[test]
    fn test_bytetrack_empty_detections() {
        let mut tracker = ByteTrackBuilder::new().build();
        let empty: Vec<MockDetection> = vec![];

        let results = tracker.update(&empty, 1000).unwrap();

        assert!(results.is_empty());
        assert!(tracker.tracklets.is_empty());
        assert_eq!(tracker.frame_count, 1);
    }

    #[test]
    fn test_two_stage_matching() {
        let mut tracker = ByteTrackBuilder::new().build();

        // Frame 1: high-confidence detection creates a tracklet
        let det1 = vec![MockDetection::new([0.2, 0.2, 0.4, 0.4], 0.9, 0)];
        let res1 = tracker.update(&det1, 1_000_000).unwrap();
        assert!(res1[0].is_some());
        let uuid1 = res1[0].unwrap().uuid;
        assert_eq!(tracker.tracklets.len(), 1);

        // Frame 2: same location, low confidence (0.3, below `track_high_conf`).
        let det2 = vec![MockDetection::new([0.2, 0.2, 0.4, 0.4], 0.3, 0)];
        let res2 = tracker.update(&det2, 2_000_000).unwrap();
        assert!(
            res2[0].is_some(),
            "Low-conf detection should match existing tracklet via second stage"
        );
        assert_eq!(
            res2[0].unwrap().uuid,
            uuid1,
            "Should match the same tracklet"
        );
        assert_eq!(
            tracker.tracklets.len(),
            1,
            "No new tracklet should be created"
        );
        assert_eq!(
            tracker.tracklets[0].count, 2,
            "Tracklet count should increment"
        );
    }

    #[test]
    fn test_builder_track_extra_lifespan() {
        let lifespan_default = 500_000_000; // 0.5 seconds (default)
        let lifespan_extended = 2_000_000_000; // 2 seconds

        let mut tracker_default: ByteTrack<MockDetection> = ByteTrackBuilder::new().build();
        let mut tracker_extended: ByteTrack<MockDetection> = ByteTrackBuilder::new()
            .track_extra_lifespan(lifespan_extended)
            .build();

        assert_eq!(tracker_default.track_extra_lifespan, lifespan_default);
        assert_eq!(tracker_extended.track_extra_lifespan, lifespan_extended);

        let ts_start = 1_000_000_000u64; // 1 second
        let det = vec![MockDetection::new([0.2, 0.2, 0.4, 0.4], 0.9, 0)];

        tracker_default.update(&det, ts_start).unwrap();
        tracker_extended.update(&det, ts_start).unwrap();
        assert_eq!(tracker_default.tracklets.len(), 1);
        assert_eq!(tracker_extended.tracklets.len(), 1);

        // Advance 1 s with no detections.
        let ts_after = ts_start + 1_000_000_000;
        let empty: Vec<MockDetection> = vec![];
        tracker_default.update(&empty, ts_after).unwrap();
        tracker_extended.update(&empty, ts_after).unwrap();

        assert!(
            tracker_default.tracklets.is_empty(),
            "Default tracker should have expired the tracklet"
        );
        assert_eq!(
            tracker_extended.tracklets.len(),
            1,
            "Extended tracker should still have the tracklet"
        );
    }

    #[test]
    fn test_builder_track_high_conf() {
        let mut tracker: ByteTrack<MockDetection> =
            ByteTrackBuilder::new().track_high_conf(0.9).build();
        assert_eq!(tracker.track_high_conf, 0.9);

        // Detection with score 0.8 is below the 0.9 threshold
        let det_low = vec![MockDetection::new([0.1, 0.1, 0.3, 0.3], 0.8, 0)];
        let res = tracker.update(&det_low, 1000).unwrap();
        assert!(
            res[0].is_none(),
            "Score 0.8 should not create a tracklet with threshold 0.9"
        );
        assert!(tracker.tracklets.is_empty());

        // Detection with score 0.95 is above the 0.9 threshold
        let det_high = vec![MockDetection::new([0.1, 0.1, 0.3, 0.3], 0.95, 0)];
        let res = tracker.update(&det_high, 2000).unwrap();
        assert!(
            res[0].is_some(),
            "Score 0.95 should create a tracklet with threshold 0.9"
        );
        assert_eq!(tracker.tracklets.len(), 1);
    }

    #[test]
    fn test_builder_track_iou() {
        let mut tracker: ByteTrack<MockDetection> = ByteTrackBuilder::new().track_iou(0.8).build();

        // Frame 1: two well-separated detections
        let det1 = vec![
            MockDetection::new([0.1, 0.1, 0.3, 0.3], 0.9, 0),
            MockDetection::new([0.5, 0.5, 0.7, 0.7], 0.9, 0),
        ];
        tracker.update(&det1, 1000).unwrap();
        assert_eq!(tracker.tracklets.len(), 2);

        // Frame 2: the first detection is shifted slightly.
        let det2 = vec![
            MockDetection::new([0.15, 0.15, 0.35, 0.35], 0.9, 0),
            MockDetection::new([0.5, 0.5, 0.7, 0.7], 0.9, 0),
        ];
        let res2 = tracker.update(&det2, 2000).unwrap();
        assert_eq!(res2.len(), 2);

        assert!(
            tracker.tracklets.len() >= 3,
            "Shifted detection should create a new tracklet with tight IOU threshold, got {} tracklets",
            tracker.tracklets.len()
        );
    }

    #[test]
    fn test_degenerate_zero_area_box() {
        let mut tracker = ByteTrackBuilder::new().build();
        let det = vec![
            MockDetection::new([0.5, 0.1, 0.5, 0.3], 0.9, 0), // zero width
            MockDetection::new([0.1, 0.1, 0.3, 0.3], 0.9, 0), // normal box
        ];
        let results = tracker.update(&det, 1000).unwrap();
        assert_eq!(results.len(), 2);

        let zero_box = [0.5, 0.1, 0.5, 0.3];
        let normal_box = [0.1, 0.1, 0.3, 0.3];
        let iou_val = iou(&zero_box, &normal_box);
        assert!(
            iou_val < EPSILON,
            "IOU with a zero-area box should be ~0, got {iou_val}"
        );
    }

    #[test]
    fn test_degenerate_high_velocity() {
        let mut tracker = ByteTrackBuilder::new().build();

        // Frame 1: detection at top-left
        let det1 = vec![MockDetection::new([0.1, 0.1, 0.2, 0.2], 0.9, 0)];
        let res1 = tracker.update(&det1, 1_000_000).unwrap();
        assert!(res1[0].is_some());
        let uuid1 = res1[0].unwrap().uuid;
        assert_eq!(tracker.tracklets.len(), 1);

        // Frame 2: detection at bottom-right (huge displacement)
        let det2 = vec![MockDetection::new([0.8, 0.8, 0.9, 0.9], 0.9, 0)];
        let res2 = tracker.update(&det2, 2_000_000).unwrap();
        assert!(res2[0].is_some());

        assert_eq!(
            tracker.tracklets.len(),
            2,
            "Far-displaced detection should create a new tracklet"
        );
        assert_ne!(
            res2[0].unwrap().uuid,
            uuid1,
            "New detection should have a different UUID"
        );
    }

    #[test]
    fn test_many_detections_100() {
        let mut tracker = ByteTrackBuilder::new().build();

        // Generate 100 non-overlapping small boxes spread across [0, 1]
        let detections: Vec<MockDetection> = (0..100)
            .map(|i| {
                let x = (i % 10) as f32 * 0.1;
                let y = (i / 10) as f32 * 0.1;
                MockDetection::new([x, y, x + 0.05, y + 0.05], 0.9, 0)
            })
            .collect();

        let results = tracker.update(&detections, 1000).unwrap();
        assert_eq!(results.len(), 100);
        assert!(
            results.iter().all(|r| r.is_some()),
            "All 100 high-confidence detections should create tracklets"
        );
        assert_eq!(
            tracker.tracklets.len(),
            100,
            "Should have 100 active tracklets"
        );
    }

    #[test]
    fn test_tracklet_count_increments_each_frame() {
        let mut tracker = ByteTrackBuilder::new().build();
        let det = vec![MockDetection::new([0.2, 0.2, 0.4, 0.4], 0.9, 0)];

        for frame in 1..=5 {
            tracker.update(&det, frame * 1000).unwrap();
        }

        assert_eq!(tracker.tracklets.len(), 1);
        assert_eq!(
            tracker.tracklets[0].count, 5,
            "Tracklet count should equal number of frames it was matched"
        );
    }

    #[test]
    fn test_tracklet_created_timestamp_preserved() {
        let mut tracker = ByteTrackBuilder::new().build();
        let det = vec![MockDetection::new([0.2, 0.2, 0.4, 0.4], 0.9, 0)];

        tracker.update(&det, 1000).unwrap();
        tracker.update(&det, 2000).unwrap();
        tracker.update(&det, 3000).unwrap();

        let active = tracker.get_active_tracks().unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(
            active[0].info.created, 1000,
            "Created timestamp should remain at the first frame"
        );
        assert_eq!(
            active[0].info.last_updated, 3000,
            "Last updated should be the most recent frame"
        );
    }

    #[test]
    fn test_mixed_confidence_detections() {
        // Mix of high and low confidence detections in a single frame
        let mut tracker = ByteTrackBuilder::new().build();
        let det = vec![
            MockDetection::new([0.1, 0.1, 0.2, 0.2], 0.9, 0), // high
            MockDetection::new([0.3, 0.3, 0.4, 0.4], 0.3, 0), // low
            MockDetection::new([0.5, 0.5, 0.6, 0.6], 0.85, 0), // high
            MockDetection::new([0.7, 0.7, 0.8, 0.8], 0.1, 0), // low
        ];

        let results = tracker.update(&det, 1000).unwrap();
        assert_eq!(results.len(), 4);

        assert!(
            results[0].is_some(),
            "High-conf detection should create tracklet"
        );
        assert!(
            results[1].is_none(),
            "Low-conf detection should not create tracklet"
        );
        assert!(
            results[2].is_some(),
            "High-conf detection should create tracklet"
        );
        assert!(
            results[3].is_none(),
            "Low-conf detection should not create tracklet"
        );
        assert_eq!(tracker.tracklets.len(), 2);
    }

    #[test]
    fn test_iou_contained_box() {
        // One box fully contains the other
        let outer = [0.0, 0.0, 1.0, 1.0];
        let inner = [0.25, 0.25, 0.75, 0.75];
        let result = iou(&outer, &inner);
        assert!(
            (result - 0.25).abs() < 0.01,
            "IOU of contained box should be inner_area/outer_area = 0.25, got {result}"
        );
    }

    #[test]
    fn test_xyxy_to_xyah_square_box() {
        let square = [0.1, 0.2, 0.3, 0.4];
        let xyah = xyxy_to_xyah(&square);
        assert!((xyah[0] - 0.2).abs() < 1e-5, "Center x should be 0.2");
        assert!((xyah[1] - 0.3).abs() < 1e-5, "Center y should be 0.3");
        assert!(
            (xyah[2] - 1.0).abs() < 1e-5,
            "Aspect ratio of square should be 1.0"
        );
        assert!((xyah[3] - 0.2).abs() < 1e-5, "Height should be 0.2");
    }

    #[test]
    fn test_frame_count_increments() {
        let mut tracker = ByteTrackBuilder::new().build();
        let empty: Vec<MockDetection> = vec![];

        for _ in 0..10 {
            tracker.update(&empty, 0).unwrap();
        }

        assert_eq!(
            tracker.frame_count, 10,
            "Frame count should increment each update"
        );
    }

    #[test]
    fn test_tracklet_predicted_location_near_detection() {
        let mut tracker = ByteTrackBuilder::new().build();
        let det = vec![MockDetection::new([0.2, 0.2, 0.4, 0.4], 0.9, 0)];
        tracker.update(&det, 1000).unwrap();

        let pred = tracker.tracklets[0].get_predicted_location();
        assert!(
            (pred[0] - 0.2).abs() < 0.1,
            "Predicted xmin should be near 0.2, got {}",
            pred[0]
        );
        assert!(
            (pred[1] - 0.2).abs() < 0.1,
            "Predicted ymin should be near 0.2, got {}",
            pred[1]
        );
        assert!(
            (pred[2] - 0.4).abs() < 0.1,
            "Predicted xmax should be near 0.4, got {}",
            pred[2]
        );
        assert!(
            (pred[3] - 0.4).abs() < 0.1,
            "Predicted ymax should be near 0.4, got {}",
            pred[3]
        );
    }
}
