// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use crate::alloc::{memory_error_or, try_collect, try_push, try_vec_with_capacity, SeqArg};
use edgefirst_py_guard::py_guard;
use std::{
    fmt,
    sync::{Arc, Mutex},
};

use edgefirst_tracker::{
    ActiveTrackInfo, ByteTrack, ByteTrackBuilder, DetectionBox, TrackInfo, Tracker, TrackerError,
};
use numpy::{PyArrayLike1, PyArrayLike2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    pyclass, pymethods, PyErr, PyResult, Python,
};
use uuid::Uuid;

/// Box type local to this module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TrackBox {
    bbox: [f32; 4],
    score: f32,
    label: usize,
}

impl DetectionBox for TrackBox {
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

#[pyclass(
    name = "TrackInfo",
    str,
    eq,
    from_py_object,
    module = "edgefirst.tracker"
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyTrackInfo {
    pub track: TrackInfo,
}

impl From<TrackInfo> for PyTrackInfo {
    fn from(track: TrackInfo) -> Self {
        Self { track }
    }
}
impl fmt::Display for PyTrackInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.track)
    }
}

#[py_guard]
#[pymethods]
impl PyTrackInfo {
    #[new]
    pub fn new(
        uuid: String,
        tracked_location: [f32; 4],
        count: i32,
        created: u64,
        last_updated: u64,
    ) -> PyResult<Self> {
        Ok(Self {
            track: TrackInfo {
                uuid: Uuid::parse_str(&uuid).map_err(|e| PyValueError::new_err(e.to_string()))?,
                tracked_location,
                count,
                created,
                last_updated,
            },
        })
    }

    #[getter]
    pub fn uuid(&self) -> String {
        self.track.uuid.to_string()
    }

    #[getter]
    pub fn tracked_location(&self) -> [f32; 4] {
        self.track.tracked_location
    }

    #[getter]
    pub fn count(&self) -> i32 {
        self.track.count
    }

    #[getter]
    pub fn created(&self) -> u64 {
        self.track.created
    }

    #[getter]
    pub fn last_updated(&self) -> u64 {
        self.track.last_updated
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.track)
    }
}

#[pyclass(
    name = "ActiveTrackInfo",
    str,
    eq,
    from_py_object,
    module = "edgefirst.tracker"
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyActiveTrackInfo {
    pub(crate) track: ActiveTrackInfo<TrackBox>,
}

impl From<ActiveTrackInfo<TrackBox>> for PyActiveTrackInfo {
    fn from(track: ActiveTrackInfo<TrackBox>) -> Self {
        Self { track }
    }
}
impl fmt::Display for PyActiveTrackInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.track)
    }
}

#[py_guard]
#[pymethods]
impl PyActiveTrackInfo {
    #[new]
    pub fn new(
        track_info: PyTrackInfo,
        bbox: [f32; 4],
        score: f32,
        label: usize,
    ) -> PyResult<Self> {
        let detect_box = TrackBox { bbox, score, label };
        Ok(Self {
            track: ActiveTrackInfo {
                info: track_info.track,
                last_box: detect_box,
            },
        })
    }

    #[getter]
    pub fn info(&self) -> PyTrackInfo {
        self.track.info.into()
    }

    #[getter]
    pub fn last_box(&self) -> ([f32; 4], f32, usize) {
        let last_box = self.track.last_box;
        (last_box.bbox, last_box.score, last_box.label)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.track)
    }
}

#[pyclass(name = "ByteTrack", from_py_object, module = "edgefirst.tracker")]
#[derive(Clone)]
pub struct PyByteTrack {
    pub(crate) tracker: Arc<Mutex<ByteTrack<TrackBox>>>,
}

unsafe impl Send for PyByteTrack {}
unsafe impl Sync for PyByteTrack {}

type AssociatedDetections = (
    Vec<[f32; 4]>,
    Vec<f32>,
    Vec<usize>,
    Vec<PyTrackInfo>,
    Vec<usize>,
);

/// The Python exception for a tracker error.
fn tracker_err(e: TrackerError) -> PyErr {
    memory_error_or(e, |e| PyRuntimeError::new_err(e.to_string()))
}

impl Tracker<TrackBox> for PyByteTrack {
    fn update(
        &mut self,
        boxes: &[TrackBox],
        timestamp_ns: u64,
    ) -> Result<Vec<Option<TrackInfo>>, TrackerError> {
        let mut tracker = self
            .tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.update(boxes, timestamp_ns)
    }

    fn get_active_tracks(&self) -> Result<Vec<ActiveTrackInfo<TrackBox>>, TrackerError> {
        let tracker = self
            .tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.get_active_tracks()
    }
}

#[py_guard]
#[pymethods]
impl PyByteTrack {
    #[new]
    #[pyo3(signature = (high_conf=0.7, iou=0.25, update=0.25, lifespan_ns=500_000_000))]
    pub fn new(high_conf: f32, iou: f32, update: f32, lifespan_ns: u64) -> Self {
        let update = update.clamp(0.0, 1.0);
        Self {
            tracker: Arc::new(Mutex::new(
                ByteTrackBuilder::new()
                    .track_high_conf(high_conf)
                    .track_iou(iou)
                    .track_update(update)
                    .track_extra_lifespan(lifespan_ns)
                    .build(),
            )),
        }
    }

    /// Kalman update plus the live/coasting rewrite in one `py.detach`.
    /// Returns tracked boxes/scores/classes, `TrackInfo` objects, and the
    /// detection indices whose masks to keep. `Decoder.decode_tracked` calls
    /// this via `getattr`.
    pub fn _associate_detections(
        &mut self,
        py: Python<'_>,
        boxes: SeqArg<[f32; 4]>,
        scores: SeqArg<f32>,
        labels: SeqArg<usize>,
        timestamp_ns: u64,
    ) -> PyResult<AssociatedDetections> {
        let tracker = Arc::clone(&self.tracker);
        py.detach(move || {
            let detections: Vec<TrackBox> = try_collect(
                boxes
                    .into_iter()
                    .zip(scores)
                    .zip(labels)
                    .map(|((bbox, score), label)| TrackBox { bbox, score, label }),
            )?;
            let mut tracker = tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let live = tracker
                .update(&detections, timestamp_ns)
                .map_err(tracker_err)?;
            let active = tracker.get_active_tracks().map_err(tracker_err)?;
            let capacity = live.len().saturating_add(active.len());
            let mut out_boxes = try_vec_with_capacity(capacity)?;
            let mut out_scores = try_vec_with_capacity(capacity)?;
            let mut out_classes = try_vec_with_capacity(capacity)?;
            let mut out_tracks = try_vec_with_capacity(capacity)?;
            let mut mask_idx = try_vec_with_capacity(live.len())?;
            for (i, (det, track)) in detections.iter().zip(live).enumerate() {
                let Some(ti) = track else { continue };
                out_boxes.push(ti.tracked_location);
                out_scores.push(det.score);
                out_classes.push(det.label);
                out_tracks.push(PyTrackInfo { track: ti });
                mask_idx.push(i);
            }
            for at in active {
                if at.info.last_updated == timestamp_ns {
                    continue;
                }
                out_boxes.push(at.info.tracked_location);
                out_scores.push(at.last_box.score);
                out_classes.push(at.last_box.label);
                out_tracks.push(PyTrackInfo { track: at.info });
            }
            Ok((out_boxes, out_scores, out_classes, out_tracks, mask_idx))
        })
    }

    pub fn update(
        &mut self,
        py: Python<'_>,
        boxes: PyArrayLike2<f32>,
        scores: PyArrayLike1<f32>,
        labels: PyArrayLike1<usize>,
        timestamp_ns: u64,
    ) -> PyResult<Vec<Option<PyTrackInfo>>> {
        let boxes = boxes.as_array();
        if boxes.ncols() < 4 {
            return Err(PyValueError::new_err(format!(
                "boxes must have at least 4 columns, got {}",
                boxes.ncols()
            )));
        }
        let boxes: Vec<TrackBox> = try_collect(
            boxes
                .rows()
                .into_iter()
                .zip(scores.as_array().iter())
                .zip(labels.as_array().iter())
                .map(|((bbox, score), label)| TrackBox {
                    bbox: [bbox[0], bbox[1], bbox[2], bbox[3]],
                    score: *score,
                    label: *label,
                }),
        )?;
        let tracker = Arc::clone(&self.tracker);
        py.detach(move || {
            let mut tracks = try_vec_with_capacity(boxes.len())?;
            let mut tracker = tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for t in tracker.update(&boxes, timestamp_ns).map_err(tracker_err)? {
                try_push(&mut tracks, t.map(|track| PyTrackInfo { track }))?;
            }
            Ok(tracks)
        })
    }

    pub fn get_active_tracks(&self, py: Python<'_>) -> PyResult<Vec<PyActiveTrackInfo>> {
        let tracker = Arc::clone(&self.tracker);
        py.detach(move || {
            let tracker = tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            try_collect(
                tracker
                    .get_active_tracks()
                    .map_err(tracker_err)?
                    .into_iter()
                    .map(|ti| ti.into()),
            )
        })
    }
}
