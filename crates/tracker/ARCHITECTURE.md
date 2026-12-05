# edgefirst-tracker Architecture

## Overview

`edgefirst-tracker` provides multi-object tracking algorithms for associating
detections across video frames. Today it ships a single algorithm,
**ByteTrack**, with Kalman-smoothed trajectory prediction and two-pass
detection association. The crate is generic over the detection box type, so it
plugs into any pipeline that produces XYXY bounding boxes with a confidence
score and a class label.

## Module Map

| Module | Source | Responsibility |
|--------|--------|----------------|
| [`lib.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/src/lib.rs) | local | `Tracker` and `DetectionBox` traits, `TrackInfo`, `ActiveTrackInfo` |
| [`bytetrack.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/src/bytetrack.rs) | local | `ByteTrack<T>` and `ByteTrackBuilder`; tracklet lifecycle and association |
| [`kalman.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/src/kalman.rs) | local | Kalman filter for box-state prediction and update |

## Key Types and Traits

- [`Tracker<T>`](https://docs.rs/edgefirst-tracker/latest/edgefirst_tracker/trait.Tracker.html) — minimal trait every tracker implements (`update` + `get_active_tracks`).
- [`DetectionBox`](https://docs.rs/edgefirst-tracker/latest/edgefirst_tracker/trait.DetectionBox.html) — trait detection types implement so the tracker can read XYXY boxes, scores, and labels without copying.
- [`TrackInfo`](https://docs.rs/edgefirst-tracker/latest/edgefirst_tracker/struct.TrackInfo.html) — per-track metadata returned by `update`: UUID, Kalman-smoothed location, age, timestamps.
- [`ActiveTrackInfo<T>`](https://docs.rs/edgefirst-tracker/latest/edgefirst_tracker/struct.ActiveTrackInfo.html) — `TrackInfo` paired with the last raw detection box for inspection.
- [`ByteTrack<T>`](https://docs.rs/edgefirst-tracker/latest/edgefirst_tracker/bytetrack/struct.ByteTrack.html) / [`ByteTrackBuilder`](https://docs.rs/edgefirst-tracker/latest/edgefirst_tracker/bytetrack/struct.ByteTrackBuilder.html) — concrete tracker plus a builder for tunable thresholds.
- [`TrackerError`](https://docs.rs/edgefirst-tracker/latest/edgefirst_tracker/enum.TrackerError.html) — the error `update` and `get_active_tracks` return; `AllocationFailed { bytes }` is its one variant.

## Internal Architecture

### Class layout

```mermaid
classDiagram
    class ByteTrack {
        +update(detections) TrackInfo[]
        +get_active_tracks() ActiveTrackInfo[]
    }

    class Tracklet {
        +UUID uuid
        +KalmanFilter filter
        +i32 track_count
        +Timestamps timestamps
    }

    ByteTrack *-- Tracklet : manages
```

### Tracking flow

Each call to `ByteTrack::update` runs through a fixed pipeline:

```mermaid
flowchart TD
    NewFrame[New frame detections]
    Predict[Predict tracklet positions<br/>Kalman forward step]
    Cost[Compute cost matrix<br/>IoU between predictions and detections]
    Hungarian[LAPJV linear assignment<br/>optimal global match]

    Matched[Matched: update tracklet]
    UnmatchedDet[Unmatched detection: create new tracklet]
    UnmatchedTrack[Unmatched tracklet: increment lost count]

    CheckLost{Lost > extra_lifespan?}
    Delete[Delete tracklet]
    Keep[Keep tracklet]

    NewFrame --> Predict
    Predict --> Cost
    Cost --> Hungarian
    Hungarian --> Matched
    Hungarian --> UnmatchedDet
    Hungarian --> UnmatchedTrack
    UnmatchedTrack --> CheckLost
    CheckLost -->|Yes| Delete
    CheckLost -->|No| Keep

    style Matched fill:#90ee90
    style UnmatchedDet fill:#87ceeb
    style Delete fill:#ffcccb
```

The two-pass nature of ByteTrack means high-confidence detections are matched
first (using `track_high_conf` as the gating threshold); on the second pass,
remaining low-confidence detections are tried against still-unmatched
tracklets to recover briefly occluded objects without admitting noise into the
high-confidence pool.

### Kalman filter state

Each tracklet owns a constant-velocity Kalman filter modelling box state as
`[x_center, y_center, aspect, height, ẋ, ẏ, ȧ, ḣ]`. The `track_update`
parameter on the builder controls the gain — lower values trust the predicted
trajectory more, higher values trust the new measurement more. See
[`crates/tracker/src/kalman.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/src/kalman.rs)
for the matrix definitions.

### Allocation failure

`Tracker::update` and `Tracker::get_active_tracks` return `Result<_, TrackerError>`. `TrackerError::AllocationFailed { bytes }` reports an allocation the frame needed and could not make, with `bytes` the size requested and `usize::MAX` for one that overflows. `ByteTrack::update` makes every allocation of the frame before it changes any state: the per-detection index and flag vectors, the cost matrix and the room for new tracklets. A failed update leaves the tracker as it was, and the same frame can be submitted again.

`ByteTrack` keeps one buffer between frames: the cost matrix's storage. It grows to the largest `dims * dims` a frame has needed, where `dims` is the larger of the frame's detection count and the tracker's tracklet count, and never shrinks; a frame within that size allocates no cost matrix. To allocate it up front, run one update whose detection or tracklet count is the largest the application will see. The tracker has no buffer-statistics or release call: the buffer is freed when the tracker is dropped.

`ConstantVelocityXYAHModel2::gating_distance` returns `Result<Vec<R>, TrackerError>`; the result vector is its only allocation.

### Calls that can still end the process

Each site below carries an `// ABORT:` comment at the call.

- `src/bytetrack.rs`, `lapjv::lapjv` in `update`, once per assignment pass (2 calls): allocates its working and result vectors, each as long as a side of the cost matrix, with the infallible allocator, and ends the process when one cannot be allocated.

## Performance Considerations

- **No GPU code paths.** ByteTrack is a CPU-only, single-threaded
  algorithm — the crate does not depend on Rayon. The cost matrix uses
  [`lapjv`](https://docs.rs/lapjv) which is small enough that a single
  thread comfortably handles realtime workloads at ≤300 simultaneous
  tracks.
- **UUID generation** uses [`uuid`](https://docs.rs/uuid)'s `v4` random
  generator. This is a per-track one-time cost (~hundreds of ns), not a
  per-frame cost.
- **Tracing spans** are emitted via [`tracing`](https://docs.rs/tracing) on
  the `update` hot path; they cost a single relaxed atomic load when no
  subscriber is installed. See the
  [Performance Tracing](https://github.com/EdgeFirstAI/hal/blob/main/README.md#performance-tracing)
  section of the project README for capture and viewing instructions.

## Tracing Span Catalogue

All spans emitted by this crate. The catalogue exactly matches the `tracing::trace_span!`
call sites in `crates/tracker/src/bytetrack.rs` (no spans are emitted in `kalman.rs`).

| Span name | Source | When it fires | Fields |
|-----------|-------------|---------------|--------|
| `tracker.update` | [`bytetrack.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/src/bytetrack.rs), `Tracker::update` for `ByteTrack` | Once per `Tracker::update` call, wraps the entire update pipeline | `n_detections` (input box count), `n_tracklets` (active tracklets at entry), `timestamp` |
| `tracker.update.predict` | [`bytetrack.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/src/bytetrack.rs), `Tracker::update` for `ByteTrack` | Kalman predict step — fires only when tracklets exist; skipped on empty tracker | (none) |
| `tracker.update.match_high_conf` | [`bytetrack.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/src/bytetrack.rs), `Tracker::update` for `ByteTrack` | First-pass LAPJV assignment (high-confidence detections vs all tracklets) — fires only when tracklets exist | (none) |
| `tracker.update.match_low_conf` | [`bytetrack.rs`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker/src/bytetrack.rs), `Tracker::update` for `ByteTrack` | Second-pass LAPJV assignment (remaining unmatched detections vs remaining unmatched tracklets) — fires only when tracklets exist | (none) |

The three child spans are sequential and non-overlapping within `tracker.update`.
In the Perfetto timeline they appear as adjacent slices inside the parent span.
Tracklet expiry and new-tracklet spawning happen after the spans close and do
not have their own instrumentation.

## Inter-Crate Interfaces

The tracker crate's only `edgefirst-*` dependency is an optional
[`edgefirst-tensor`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/),
pulled in by the default `tensor-boxes` feature — the orphan-rule home for
`impl DetectionBox for DetectBox`. It is off in the C leaf, so
`libedgefirst_tracker` links no tensor at all. Nothing here
depends on the model decoder.

It is consumed by:

- [`edgefirst-decoder`](https://github.com/EdgeFirstAI/hal/blob/main/crates/decoder/) (feature `tracker`) — exposes `decode_tracked()` which accepts any `Tracker<DetectBox>` implementation.
- [`edgefirst-image`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/) (feature `tracker`) — adds `draw_masks_tracked()` for rendering masks for tracked detections and returning track info. `ColorMode::Track` aliases `ColorMode::Instance` (detection-order colouring); a per-UUID palette is not implemented.
- [`edgefirst-tracker-capi`](https://github.com/EdgeFirstAI/hal/blob/main/crates/tracker-capi/) — `libedgefirst_tracker`, which takes plain `ef_detect_box` values (`--no-default-features`, so neither tensor nor decoder is linked).
- [`crates/python-tracker`](https://github.com/EdgeFirstAI/hal/blob/main/crates/python-tracker/) — the standalone `edgefirst-tracker` wheel, the one of the five that links no `libedgefirst_tensor.so`.

The boundary type is the [`DetectionBox`](https://docs.rs/edgefirst-tracker/latest/edgefirst_tracker/trait.DetectionBox.html)
trait; the decoder's `DetectBox` implements it, but any third-party detection
type can plug in by implementing the trait.

## Cross-References

- Project architecture: [../../ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md)
- Decoder integration: [../decoder/ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/decoder/ARCHITECTURE.md)
- Image-side consumer (`draw_masks_tracked`): [../image/ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/ARCHITECTURE.md)
- Performance tracing usage: [README.md#performance-tracing](https://github.com/EdgeFirstAI/hal/blob/main/README.md#performance-tracing)
