// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Shared DetectBox ↔ numpy conversions used by image drawing and decoder
//! tiling merge.

use crate::alloc::{memory_error, try_collect, try_collect_results, try_to_vec};
#[cfg(feature = "test-hooks")]
use edgefirst_py_guard::py_guard;
use edgefirst_tensor::{BoundingBox, DetectBox, Segmentation};
#[cfg(feature = "decoder")]
use ndarray::{Array1, Array2};
use ndarray::{Array3, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
#[cfg(feature = "decoder")]
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[cfg(feature = "decoder")]
pub(crate) type PyDetOutput<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<usize>>,
);

pub(crate) fn numpy_to_detect_boxes(
    bbox: &PyReadonlyArray2<f32>,
    scores: &PyReadonlyArray1<f32>,
    classes: &PyReadonlyArray1<usize>,
) -> PyResult<Vec<DetectBox>> {
    if bbox.shape()[1] != 4 {
        return Err(PyValueError::new_err("bbox shape must be (N, 4)"));
    }
    if bbox.shape()[0] != scores.shape()[0] || bbox.shape()[0] != classes.shape()[0] {
        return Err(PyValueError::new_err(
            "bbox, scores, classes must have the same length",
        ));
    }
    let bbox: ArrayView2<f32> = bbox.as_array();
    let scores: ArrayView1<f32> = scores.as_array();
    let classes: ArrayView1<usize> = classes.as_array();
    views_to_detect_boxes(bbox, scores, classes)
}

/// GIL-free conversion from owned/viewed arrays. Callers that need to
/// release the GIL must copy out of numpy first, then call this inside
/// [`Python::detach`].
///
/// # Errors
///
/// `MemoryError` when the boxes cannot be allocated.
pub(crate) fn views_to_detect_boxes(
    bbox: ArrayView2<f32>,
    scores: ArrayView1<f32>,
    classes: ArrayView1<usize>,
) -> PyResult<Vec<DetectBox>> {
    try_collect(
        bbox.rows()
            .into_iter()
            .zip(scores)
            .zip(classes)
            .map(|((b, s), c)| DetectBox {
                bbox: BoundingBox::new(b[0], b[1], b[2], b[3]),
                score: *s,
                label: *c,
            }),
    )
}

#[cfg(feature = "decoder")]
pub(crate) fn convert_detect_box<'py>(
    py: Python<'py>,
    output_boxes: &[DetectBox],
) -> PyResult<PyDetOutput<'py>> {
    let num_boxes = output_boxes.len();
    let boxes = try_collect(output_boxes.iter().flat_map(|b| <[f32; 4]>::from(b.bbox)))?;
    let scores = try_collect(output_boxes.iter().map(|b| b.score))?;
    let classes = try_collect(output_boxes.iter().map(|b| b.label))?;
    let boxes = Array2::from_shape_vec((num_boxes, 4), boxes)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let scores = Array1::from_vec(scores);
    let classes = Array1::from_vec(classes);
    Ok((
        boxes.into_pyarray(py),
        scores.into_pyarray(py),
        classes.into_pyarray(py),
    ))
}

/// Each mask as a `(H, W, C)` uint8 numpy array holding a copy of its data.
///
/// # Errors
///
/// `MemoryError` naming the mask's byte size when the copy cannot be
/// allocated, `ValueError` for a mask that is not a rank-3 uint8 tensor.
pub(crate) fn convert_seg_mask<'py>(
    py: Python<'py>,
    output_masks: &[Segmentation],
) -> PyResult<Vec<Bound<'py, PyArray3<u8>>>> {
    try_collect_results(output_masks.iter().map(|x| {
        use edgefirst_tensor::{TensorMapTrait as _, TensorTrait as _};
        let &[h, w, c] = x.segmentation.shape() else {
            return Err(PyValueError::new_err("a mask is not rank 3"));
        };
        let len = h
            .checked_mul(w)
            .and_then(|n| n.checked_mul(c))
            .ok_or_else(|| memory_error(usize::MAX))?;
        let t = x
            .segmentation
            .as_u8()
            .ok_or_else(|| PyValueError::new_err("a mask is not uint8"))?;
        let m = t.map_read().map_err(crate::tensor::Error::from)?;
        let data = m
            .as_slice()
            .get(..len)
            .ok_or_else(|| PyValueError::new_err("a mask is smaller than its shape"))?;
        let mask = Array3::from_shape_vec((h, w, c), try_to_vec(data)?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(mask.into_pyarray(py))
    }))
}

/// Converts a zeroed `(height, width, channels)` uint8 mask with the decoder's
/// mask conversion while Rust allocations of `fail_from` bytes or more fail;
/// a `fail_from` of 0 fails none.
#[cfg(feature = "test-hooks")]
#[py_guard]
#[pyfunction]
pub fn _mask_to_numpy(
    py: Python<'_>,
    height: usize,
    width: usize,
    channels: usize,
    fail_from: usize,
) -> PyResult<Bound<'_, PyArray3<u8>>> {
    let mask = Segmentation {
        xmin: 0.0,
        ymin: 0.0,
        xmax: 1.0,
        ymax: 1.0,
        segmentation: edgefirst_tensor::TensorDyn::new(
            &[height, width, channels],
            edgefirst_tensor::DType::U8,
            Some(edgefirst_tensor::TensorMemory::Mem),
            None,
        )
        .map_err(crate::tensor::Error::from)?,
    };
    let armed = edgefirst_alloc_fault::fail_allocations_from(fail_from);
    let converted = convert_seg_mask(py, std::slice::from_ref(&mask));
    drop(armed);
    converted?
        .pop()
        .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("no mask converted"))
}
