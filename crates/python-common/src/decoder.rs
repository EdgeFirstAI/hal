// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use crate::alloc::{
    memory_error_or, try_collect, try_extend_from_slice, try_push, try_vec_with_capacity, SeqArg,
};
use edgefirst_decoder::schema::DecodeMode;
use edgefirst_decoder::semantic::SemanticOptions;
use edgefirst_decoder::{
    configs, configs::Nms, schema::SchemaV2, ConfigOutput, ConfigOutputs, Decoder, DecoderBuilder,
};
use edgefirst_py_guard::py_guard;
use edgefirst_tensor::{DetectBox, ProtoData, ProtoLayout, Segmentation};

/// NMS (Non-Maximum Suppression) mode for filtering overlapping detections.
///
/// - `ClassAgnostic` — suppress overlapping boxes regardless of class label
/// - `ClassAware` — only suppress boxes that share the same class label AND
///   overlap (default)
/// - `Auto` — take the mode from the model config, else `ClassAware`
///
/// Pass `None` to bypass NMS entirely (for end-to-end models with embedded
/// NMS).
#[pyo3::pyclass(name = "Nms", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyNms {
    /// Use the model config (e.g. ``edgefirst.json``) to decide NMS mode,
    /// falling back to :attr:`ClassAware` when no config specifies one.
    Auto = 1,
    /// Only suppress boxes with the same class label that overlap (default)
    ClassAware = 2,
    /// Suppress overlapping boxes regardless of class label
    ClassAgnostic = 3,
}

// Compile-time checks that each discriminant equals the shared code. Code 0
// is NMS off, which Python spells `None`.
const _: () = {
    assert!(PyNms::Auto as u32 == Nms::Auto.code());
    assert!(PyNms::ClassAware as u32 == Nms::ClassAware.code());
    assert!(PyNms::ClassAgnostic as u32 == Nms::ClassAgnostic.code());
};

#[py_guard]
#[pyo3::pymethods]
impl PyNms {
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyNms> for Nms {
    fn from(py: PyNms) -> Self {
        match py {
            PyNms::ClassAgnostic => Nms::ClassAgnostic,
            PyNms::ClassAware => Nms::ClassAware,
            PyNms::Auto => Nms::Auto,
        }
    }
}

impl From<Nms> for PyNms {
    fn from(nms: Nms) -> Self {
        match nms {
            Nms::ClassAgnostic => PyNms::ClassAgnostic,
            Nms::ClassAware => PyNms::ClassAware,
            Nms::Auto => PyNms::Auto,
        }
    }
}

/// Semantic segmentation decode mode.
#[pyo3::pyclass(name = "DecodeMode", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyDecodeMode {
    /// Upsample the scores of every class, then take the argmax.
    Accurate = 0,
    /// Take the argmax at the model's output resolution, then upsample the
    /// class map with nearest-neighbour sampling.
    Fast = 1,
}

const _: () = {
    assert!(PyDecodeMode::Accurate as u32 == DecodeMode::Accurate.code());
    assert!(PyDecodeMode::Fast as u32 == DecodeMode::Fast.code());
};

#[py_guard]
#[pyo3::pymethods]
impl PyDecodeMode {
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyDecodeMode> for DecodeMode {
    fn from(mode: PyDecodeMode) -> Self {
        match mode {
            PyDecodeMode::Accurate => DecodeMode::Accurate,
            PyDecodeMode::Fast => DecodeMode::Fast,
        }
    }
}

impl From<DecodeMode> for PyDecodeMode {
    fn from(mode: DecodeMode) -> Self {
        match mode {
            DecodeMode::Fast => PyDecodeMode::Fast,
            _ => PyDecodeMode::Accurate,
        }
    }
}

/// Decoder type — selects the post-processing algorithm family.
#[pyo3::pyclass(name = "DecoderType", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyDecoderType {
    /// Ultralytics YOLO models (YOLOv5, YOLOv8, YOLO11, YOLO26)
    Ultralytics = 0,
    /// ModelPack models
    ModelPack = 1,
    /// Generic semantic segmentation (not decoded by this HAL version)
    Semantic = 2,
}

const _: () = {
    assert!(PyDecoderType::Ultralytics as u32 == configs::DecoderType::Ultralytics.code());
    assert!(PyDecoderType::ModelPack as u32 == configs::DecoderType::ModelPack.code());
    assert!(PyDecoderType::Semantic as u32 == configs::DecoderType::Semantic.code());
};

#[py_guard]
#[pyo3::pymethods]
impl PyDecoderType {
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyDecoderType> for configs::DecoderType {
    fn from(py: PyDecoderType) -> Self {
        match py {
            PyDecoderType::Ultralytics => configs::DecoderType::Ultralytics,
            PyDecoderType::ModelPack => configs::DecoderType::ModelPack,
            PyDecoderType::Semantic => configs::DecoderType::Semantic,
        }
    }
}

impl From<configs::DecoderType> for PyDecoderType {
    fn from(dt: configs::DecoderType) -> Self {
        match dt {
            configs::DecoderType::Ultralytics => PyDecoderType::Ultralytics,
            configs::DecoderType::ModelPack => PyDecoderType::ModelPack,
            configs::DecoderType::Semantic => PyDecoderType::Semantic,
        }
    }
}

/// Decoder version for Ultralytics models.
///
/// Specifies the YOLO architecture version, which determines the decoding
/// strategy:
/// - `Yolov5`, `Yolov8`, `Yolo11`: Traditional models requiring external NMS
/// - `Yolo26`: End-to-end models with NMS embedded in the model architecture
#[pyo3::pyclass(name = "DecoderVersion", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyDecoderVersion {
    /// YOLOv5 - anchor-based decoder, requires external NMS
    Yolov5 = 0,
    /// YOLOv8 - anchor-free DFL decoder, requires external NMS
    Yolov8 = 1,
    /// YOLO11 - anchor-free DFL decoder, requires external NMS
    Yolo11 = 2,
    /// YOLO26 - end-to-end model with embedded NMS
    Yolo26 = 3,
}

const _: () = {
    assert!(PyDecoderVersion::Yolov5 as u32 == configs::DecoderVersion::Yolov5.code());
    assert!(PyDecoderVersion::Yolov8 as u32 == configs::DecoderVersion::Yolov8.code());
    assert!(PyDecoderVersion::Yolo11 as u32 == configs::DecoderVersion::Yolo11.code());
    assert!(PyDecoderVersion::Yolo26 as u32 == configs::DecoderVersion::Yolo26.code());
};

#[py_guard]
#[pyo3::pymethods]
impl PyDecoderVersion {
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyDecoderVersion> for configs::DecoderVersion {
    fn from(py: PyDecoderVersion) -> Self {
        match py {
            PyDecoderVersion::Yolov5 => configs::DecoderVersion::Yolov5,
            PyDecoderVersion::Yolov8 => configs::DecoderVersion::Yolov8,
            PyDecoderVersion::Yolo11 => configs::DecoderVersion::Yolo11,
            PyDecoderVersion::Yolo26 => configs::DecoderVersion::Yolo26,
        }
    }
}

impl From<configs::DecoderVersion> for PyDecoderVersion {
    fn from(dv: configs::DecoderVersion) -> Self {
        match dv {
            configs::DecoderVersion::Yolov5 => PyDecoderVersion::Yolov5,
            configs::DecoderVersion::Yolov8 => PyDecoderVersion::Yolov8,
            configs::DecoderVersion::Yolo11 => PyDecoderVersion::Yolo11,
            configs::DecoderVersion::Yolo26 => PyDecoderVersion::Yolo26,
        }
    }
}

/// Named dimension for model output tensors.
///
/// Used with `dshape` to give semantic meaning to each dimension,
/// enabling the decoder to validate and interpret the tensor layout.
#[pyo3::pyclass(name = "DimName", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyDimName {
    /// Batch dimension (typically 1)
    Batch = 0,
    /// Spatial height
    Height = 1,
    /// Spatial width
    Width = 2,
    /// Number of object classes
    NumClasses = 3,
    /// Number of features per box (e.g. 4 coords + N classes)
    NumFeatures = 4,
    /// Number of candidate boxes / anchors
    NumBoxes = 5,
    /// Number of segmentation prototype channels
    NumProtos = 6,
    /// Product of anchors and features (ModelPack split format)
    NumAnchorsXFeatures = 7,
    /// Padding dimension
    Padding = 8,
    /// Box coordinate dimension (typically 4)
    BoxCoords = 9,
    /// Query axis of mask-classification outputs
    NumQueries = 11,
}

// Compile-time checks that each discriminant equals the shared code.
// `DimName.Unknown` (code 10) is not exposed to Python.
const _: () = {
    use configs::DimName;
    assert!(PyDimName::Batch as u32 == DimName::Batch.code());
    assert!(PyDimName::Height as u32 == DimName::Height.code());
    assert!(PyDimName::Width as u32 == DimName::Width.code());
    assert!(PyDimName::NumClasses as u32 == DimName::NumClasses.code());
    assert!(PyDimName::NumFeatures as u32 == DimName::NumFeatures.code());
    assert!(PyDimName::NumBoxes as u32 == DimName::NumBoxes.code());
    assert!(PyDimName::NumProtos as u32 == DimName::NumProtos.code());
    assert!(PyDimName::NumAnchorsXFeatures as u32 == DimName::NumAnchorsXFeatures.code());
    assert!(PyDimName::Padding as u32 == DimName::Padding.code());
    assert!(PyDimName::BoxCoords as u32 == DimName::BoxCoords.code());
    assert!(PyDimName::NumQueries as u32 == DimName::NumQueries.code());
};

#[py_guard]
#[pyo3::pymethods]
impl PyDimName {
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyDimName> for configs::DimName {
    fn from(py: PyDimName) -> Self {
        match py {
            PyDimName::Batch => configs::DimName::Batch,
            PyDimName::Height => configs::DimName::Height,
            PyDimName::Width => configs::DimName::Width,
            PyDimName::NumClasses => configs::DimName::NumClasses,
            PyDimName::NumFeatures => configs::DimName::NumFeatures,
            PyDimName::NumBoxes => configs::DimName::NumBoxes,
            PyDimName::NumProtos => configs::DimName::NumProtos,
            PyDimName::NumAnchorsXFeatures => configs::DimName::NumAnchorsXFeatures,
            PyDimName::Padding => configs::DimName::Padding,
            PyDimName::BoxCoords => configs::DimName::BoxCoords,
            PyDimName::NumQueries => configs::DimName::NumQueries,
        }
    }
}

/// A model output configuration for programmatic decoder setup.
///
/// Use the static factory methods (`detection`, `boxes`, `scores`, etc.) to
/// create outputs, then pass them to `Decoder.new_from_outputs()`.
///
/// Shape can be specified as either:
/// - `shape`: anonymous integer dimensions (e.g. `[1, 25200, 85]`)
/// - `dshape`: named dimensions (e.g. `[(DimName.Batch, 1), ...]`)
///
/// Provide one or the other, not both. If `dshape` is provided, `shape` is
/// derived automatically.
#[pyclass(name = "Output", from_py_object, module = "edgefirst.decoder")]
#[derive(Debug, Clone)]
pub struct PyOutput {
    inner: ConfigOutput,
}

type ShapeDshape = (Vec<usize>, Vec<(configs::DimName, usize)>);

/// Helper: parse shape/dshape parameters and return (shape, dshape).
fn parse_shape_dshape(
    shape: Option<SeqArg<usize>>,
    dshape: Option<SeqArg<(PyDimName, usize)>>,
) -> PyResult<ShapeDshape> {
    match (shape, dshape) {
        (Some(_), Some(_)) => Err(pyo3::exceptions::PyValueError::new_err(
            "Provide either 'shape' or 'dshape', not both",
        )),
        (None, None) => Err(pyo3::exceptions::PyValueError::new_err(
            "Either 'shape' or 'dshape' must be provided",
        )),
        (Some(s), None) => Ok((s.0, Vec::new())),
        (None, Some(ds)) => {
            let dshape = try_collect(ds.iter().map(|(name, size)| ((*name).into(), *size)))?;
            // `shape` is left empty; `DecoderBuilder::add_output()` derives it from
            // `dshape`.
            Ok((Vec::new(), dshape))
        }
    }
}

#[py_guard]
#[pymethods]
impl PyOutput {
    /// Create a detection output (combined boxes + scores in one tensor).
    #[staticmethod]
    #[pyo3(signature = (shape=None, dshape=None, decoder=PyDecoderType::Ultralytics))]
    fn detection(
        shape: Option<SeqArg<usize>>,
        dshape: Option<SeqArg<(PyDimName, usize)>>,
        decoder: PyDecoderType,
    ) -> PyResult<Self> {
        let (shape, dshape) = parse_shape_dshape(shape, dshape)?;
        Ok(Self {
            inner: ConfigOutput::Detection(configs::Detection {
                decoder: decoder.into(),
                shape,
                dshape,
                ..Default::default()
            }),
        })
    }

    /// Create a boxes-only output (split detection format).
    #[staticmethod]
    #[pyo3(signature = (shape=None, dshape=None, decoder=PyDecoderType::Ultralytics))]
    fn boxes(
        shape: Option<SeqArg<usize>>,
        dshape: Option<SeqArg<(PyDimName, usize)>>,
        decoder: PyDecoderType,
    ) -> PyResult<Self> {
        let (shape, dshape) = parse_shape_dshape(shape, dshape)?;
        Ok(Self {
            inner: ConfigOutput::Boxes(configs::Boxes {
                decoder: decoder.into(),
                shape,
                dshape,
                ..Default::default()
            }),
        })
    }

    /// Create a scores-only output (split detection format).
    #[staticmethod]
    #[pyo3(signature = (shape=None, dshape=None, decoder=PyDecoderType::Ultralytics))]
    fn scores(
        shape: Option<SeqArg<usize>>,
        dshape: Option<SeqArg<(PyDimName, usize)>>,
        decoder: PyDecoderType,
    ) -> PyResult<Self> {
        let (shape, dshape) = parse_shape_dshape(shape, dshape)?;
        Ok(Self {
            inner: ConfigOutput::Scores(configs::Scores {
                decoder: decoder.into(),
                shape,
                dshape,
                ..Default::default()
            }),
        })
    }

    /// Create a protos output (segmentation prototype tensor).
    #[staticmethod]
    #[pyo3(signature = (shape=None, dshape=None, decoder=PyDecoderType::Ultralytics))]
    fn protos(
        shape: Option<SeqArg<usize>>,
        dshape: Option<SeqArg<(PyDimName, usize)>>,
        decoder: PyDecoderType,
    ) -> PyResult<Self> {
        let (shape, dshape) = parse_shape_dshape(shape, dshape)?;
        Ok(Self {
            inner: ConfigOutput::Protos(configs::Protos {
                decoder: decoder.into(),
                shape,
                dshape,
                ..Default::default()
            }),
        })
    }

    /// Create a segmentation output.
    #[staticmethod]
    #[pyo3(signature = (shape=None, dshape=None, decoder=PyDecoderType::Ultralytics))]
    fn segmentation(
        shape: Option<SeqArg<usize>>,
        dshape: Option<SeqArg<(PyDimName, usize)>>,
        decoder: PyDecoderType,
    ) -> PyResult<Self> {
        let (shape, dshape) = parse_shape_dshape(shape, dshape)?;
        Ok(Self {
            inner: ConfigOutput::Segmentation(configs::Segmentation {
                decoder: decoder.into(),
                shape,
                dshape,
                ..Default::default()
            }),
        })
    }

    /// Create a mask coefficients output.
    #[staticmethod]
    #[pyo3(signature = (shape=None, dshape=None, decoder=PyDecoderType::Ultralytics))]
    fn mask_coefficients(
        shape: Option<SeqArg<usize>>,
        dshape: Option<SeqArg<(PyDimName, usize)>>,
        decoder: PyDecoderType,
    ) -> PyResult<Self> {
        let (shape, dshape) = parse_shape_dshape(shape, dshape)?;
        Ok(Self {
            inner: ConfigOutput::MaskCoefficients(configs::MaskCoefficients {
                decoder: decoder.into(),
                shape,
                dshape,
                ..Default::default()
            }),
        })
    }

    /// Create a classes output (class label indices for end-to-end split models).
    #[staticmethod]
    #[pyo3(signature = (shape=None, dshape=None, decoder=PyDecoderType::Ultralytics))]
    fn classes(
        shape: Option<SeqArg<usize>>,
        dshape: Option<SeqArg<(PyDimName, usize)>>,
        decoder: PyDecoderType,
    ) -> PyResult<Self> {
        let (shape, dshape) = parse_shape_dshape(shape, dshape)?;
        Ok(Self {
            inner: ConfigOutput::Classes(configs::Classes {
                decoder: decoder.into(),
                shape,
                dshape,
                ..Default::default()
            }),
        })
    }

    /// Create a mask output.
    #[staticmethod]
    #[pyo3(signature = (shape=None, dshape=None, decoder=PyDecoderType::Ultralytics))]
    fn mask(
        shape: Option<SeqArg<usize>>,
        dshape: Option<SeqArg<(PyDimName, usize)>>,
        decoder: PyDecoderType,
    ) -> PyResult<Self> {
        let (shape, dshape) = parse_shape_dshape(shape, dshape)?;
        Ok(Self {
            inner: ConfigOutput::Mask(configs::Mask {
                decoder: decoder.into(),
                shape,
                dshape,
                ..Default::default()
            }),
        })
    }

    /// Set quantization parameters for this output. Returns self for chaining.
    #[pyo3(signature = (scale, zero_point))]
    fn with_quantization(self_: Bound<'_, Self>, scale: f32, zero_point: i32) -> Bound<'_, Self> {
        let quant = Some(configs::QuantTuple(scale, zero_point));
        match &mut self_.borrow_mut().inner {
            ConfigOutput::Detection(c) => c.quantization = quant,
            ConfigOutput::Boxes(c) => c.quantization = quant,
            ConfigOutput::Scores(c) => c.quantization = quant,
            ConfigOutput::Protos(c) => c.quantization = quant,
            ConfigOutput::Segmentation(c) => c.quantization = quant,
            ConfigOutput::MaskCoefficients(c) => c.quantization = quant,
            ConfigOutput::Mask(c) => c.quantization = quant,
            ConfigOutput::Classes(c) => c.quantization = quant,
        }
        self_
    }

    /// Set anchors for this output (detection outputs only). Returns self for chaining.
    #[pyo3(signature = (anchors))]
    fn with_anchors(
        self_: Bound<'_, Self>,
        anchors: SeqArg<[f32; 2]>,
    ) -> PyResult<Bound<'_, Self>> {
        match &mut self_.borrow_mut().inner {
            ConfigOutput::Detection(c) => {
                c.anchors = Some(anchors.0);
                Ok(self_)
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err(
                "with_anchors() is only valid for detection outputs",
            )),
        }
    }

    /// Set the normalized flag for this output (detection/boxes outputs only).
    /// Returns self for chaining.
    #[pyo3(signature = (normalized))]
    fn with_normalized(self_: Bound<'_, Self>, normalized: bool) -> PyResult<Bound<'_, Self>> {
        match &mut self_.borrow_mut().inner {
            ConfigOutput::Detection(c) => {
                c.normalized = Some(normalized);
                Ok(self_)
            }
            ConfigOutput::Boxes(c) => {
                c.normalized = Some(normalized);
                Ok(self_)
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err(
                "with_normalized() is only valid for detection or boxes outputs",
            )),
        }
    }
}

use crate::detect_boxes::{convert_detect_box, convert_seg_mask, PyDetOutput};
use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::types::{PyAnyMethods, PyDict, PyList};
use pyo3::{pyclass, pymethods, Bound, PyAny, PyErr, PyRef, PyResult, Python};

pub type PySegDetOutput<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<usize>>,
    Vec<Bound<'py, PyArray3<u8>>>,
);

pub type PySegDetTrackedOutput<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<usize>>,
    Vec<Bound<'py, PyArray3<u8>>>,
    Bound<'py, PyAny>,
);

type PyAssociatedDetections<'py> = (
    SeqArg<[f32; 4]>,
    SeqArg<f32>,
    SeqArg<usize>,
    SeqArg<Bound<'py, PyAny>>,
    SeqArg<usize>,
);

/// The Python exception for a decoder error: `MemoryError` naming the bytes
/// for an allocation failure, `PermissionError` for a CPU access refusal,
/// else `RuntimeError`.
pub(crate) fn decode_err(e: impl Into<edgefirst_decoder::DecoderError>) -> PyErr {
    memory_error_or(e.into(), |e| {
        crate::tensor::runtime_or_permission_error(e.cpu_access_denied().is_some(), e.to_string())
    })
}

/// Decode to Rust boxes/masks.
fn decode_native(
    decoder: &Decoder,
    py: Python<'_>,
    model_output: Vec<Bound<'_, PyAny>>,
    max_boxes: usize,
    for_tracking: bool,
) -> PyResult<(Vec<DetectBox>, Vec<Segmentation>)> {
    let run = |refs: &[&edgefirst_tensor::TensorDyn],
               boxes: &mut Vec<DetectBox>,
               masks: &mut Vec<Segmentation>| {
        if for_tracking {
            decoder.decode_for_tracking(refs, boxes, masks)
        } else {
            decoder.decode(refs, boxes, masks)
        }
    };
    let model_output: Vec<crate::interop::TensorArg> = model_output
        .iter()
        .map(|o| crate::interop::TensorArg::extract(o, None))
        .collect::<PyResult<_>>()?;
    let (mut output_boxes, mut output_masks) = if model_output
        .iter()
        .all(crate::interop::TensorArg::can_detach)
    {
        let raw_inputs: Vec<crate::interop::RawTensorAccess> = model_output
            .into_iter()
            .map(|t| t.into_raw_access())
            .collect::<PyResult<_>>()?;
        py.detach(move || {
            let tensor_refs: Vec<&edgefirst_tensor::TensorDyn> =
                raw_inputs.iter().map(|t| t.as_ref()).collect();
            let mut output_boxes = try_vec_with_capacity(max_boxes)?;
            let mut output_masks = try_vec_with_capacity(max_boxes)?;
            run(&tensor_refs, &mut output_boxes, &mut output_masks).map_err(decode_err)?;
            Ok::<_, PyErr>((output_boxes, output_masks))
        })?
    } else {
        let tensor_refs: Vec<&edgefirst_tensor::TensorDyn> =
            model_output.iter().map(|t| t.as_ref()).collect();
        let mut output_boxes = try_vec_with_capacity(max_boxes)?;
        let mut output_masks = try_vec_with_capacity(max_boxes)?;
        run(&tensor_refs, &mut output_boxes, &mut output_masks).map_err(decode_err)?;
        (output_boxes, output_masks)
    };
    output_boxes.truncate(max_boxes);
    output_masks.truncate(max_boxes);
    Ok((output_boxes, output_masks))
}

/// Opaque prototype data from a segmentation model's decode step.
///
/// Holds raw mask coefficients and prototype tensors produced by
/// :meth:`Decoder.decode_proto`. Pass to
/// :meth:`ImageProcessor.materialize_masks` to compute per-instance masks, or
/// to :meth:`ImageProcessor.draw_masks` for fused GPU rendering.
///
/// For detection-only models, :meth:`Decoder.decode_proto` returns ``None``
/// instead of a ``ProtoData`` instance.
#[pyclass(name = "ProtoData", module = "edgefirst.decoder")]
pub struct PyProtoData(pub(crate) ProtoData);

#[py_guard]
#[pymethods]
impl PyProtoData {
    /// Take ownership of the prototype masks tensor.
    ///
    /// Returns a Tensor whose shape depends on :attr:`layout`:
    ///
    /// - ``"nhwc"``: shape is ``(H, W, num_protos)``
    /// - ``"nchw"``: shape is ``(num_protos, H, W)``
    ///
    /// For quantized models, the returned tensor carries quantization metadata
    /// accessible via the ``quantization`` property.
    ///
    /// Consumes the proto data's ``protos`` field — subsequent calls
    /// return ``None``.
    fn take_protos(&mut self) -> Option<crate::tensor::PyTensor> {
        let taken = std::mem::replace(&mut self.0.protos, empty_sentinel_tensor_dyn());
        if is_empty_sentinel(&taken) {
            self.0.protos = taken;
            return None;
        }
        Some(crate::tensor::PyTensor(taken))
    }

    /// Take ownership of the per-detection mask coefficients tensor.
    ///
    /// Returns a Tensor with shape ``(num_detections, num_protos)``.
    ///
    /// Consumes the proto data's ``mask_coefficients`` field — subsequent
    /// calls return ``None``.
    fn take_mask_coefficients(&mut self) -> Option<crate::tensor::PyTensor> {
        let taken = std::mem::replace(&mut self.0.mask_coefficients, empty_sentinel_tensor_dyn());
        if is_empty_sentinel(&taken) {
            self.0.mask_coefficients = taken;
            return None;
        }
        Some(crate::tensor::PyTensor(taken))
    }

    /// Physical memory layout of the prototype tensor.
    ///
    /// Returns ``"nhwc"`` when protos shape is ``(H, W, K)`` or ``"nchw"``
    /// when shape is ``(K, H, W)``. Use this to interpret the tensor returned
    /// by :meth:`take_protos`.
    #[getter]
    fn layout(&self) -> &'static str {
        match self.0.layout {
            ProtoLayout::Nhwc => "nhwc",
            ProtoLayout::Nchw => "nchw",
        }
    }

    /// Producer half of the cross-package ``ProtoData`` protocol.
    ///
    /// Returns the ``mask_coefficients`` and ``protos`` tensors as
    /// ``edgefirst_tensor_v2`` capsules, as ``Tensor.__edgefirst_tensor__()``
    /// returns for each, plus the prototype layout as a string.
    ///
    /// Both tensors are pinned for host reads.
    fn __edgefirst_protodata__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, pyo3::types::PyCapsule>,
        Bound<'py, pyo3::types::PyCapsule>,
        &'static str,
    )> {
        let mask_coefficients = tensor_capsule(py, &self.0.mask_coefficients)?;
        let protos = tensor_capsule(py, &self.0.protos)?;
        let layout = match self.0.layout {
            ProtoLayout::Nhwc => "nhwc",
            ProtoLayout::Nchw => "nchw",
        };
        Ok((mask_coefficients, protos, layout))
    }
}

/// Build an ``edgefirst_tensor_v2`` capsule for `tensor`, pinned for host
/// reads. The payload is the `crate::interop::TensorCapsulePayload` that
/// `PyTensor::__edgefirst_tensor__` produces.
fn tensor_capsule<'py>(
    py: Python<'py>,
    tensor: &edgefirst_tensor::TensorDyn,
) -> PyResult<Bound<'py, pyo3::types::PyCapsule>> {
    use edgefirst_tensor::CpuAccess;
    crate::interop::exportable(tensor)?;
    let pin = tensor.pin_host(CpuAccess::Read).map_err(decode_err)?;
    let desc = tensor.descriptor_pinned(Some(&pin));
    // The payload owns an `Arc` of the quantization, whose arrays `quant`
    // borrows.
    let quant_keepalive = tensor
        .quantization()
        .and_then(|q| q.map(edgefirst_tensor::Quantization::try_clone).transpose())
        .map_err(crate::tensor::Error::from)?
        .map(std::sync::Arc::new);
    let payload = crate::interop::TensorCapsulePayload {
        desc,
        quant: quant_keepalive
            .as_deref()
            .map_or_else(crate::interop::QuantDesc::absent, |q| {
                crate::interop::QuantDesc::borrowing(q)
            }),
        plane_offset: tensor.plane_offset().unwrap_or(0) as u64,
        pin: Some(pin),
        pbo_keepalive: tensor.pbo_keepalive(),
        quant_keepalive,
    };
    pyo3::types::PyCapsule::new_with_value(py, payload, c"edgefirst_tensor_v2").map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("failed to build tensor capsule: {e}"))
    })
}

fn empty_sentinel_tensor_dyn() -> edgefirst_tensor::TensorDyn {
    use edgefirst_tensor::{Tensor, TensorMemory};
    let t = Tensor::<u8>::new(&[0], Some(TensorMemory::Mem), Some("__taken__"))
        .expect("sentinel allocation never fails");
    t.into()
}

fn is_empty_sentinel(t: &edgefirst_tensor::TensorDyn) -> bool {
    t.dtype() == edgefirst_tensor::DType::U8 && t.shape() == [0] && t.name() == "__taken__"
}

/// ``(boxes, scores, classes, proto_data)`` where ``proto_data`` is ``None``
/// for detection-only models.
pub type PyProtoDetOutput<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<usize>>,
    Option<PyProtoData>,
);

#[pyclass(name = "Decoder", module = "edgefirst.decoder")]
pub struct PyDecoder {
    pub(crate) decoder: Decoder,
}

unsafe impl Send for PyDecoder {}
unsafe impl Sync for PyDecoder {}

#[py_guard]
#[pymethods]
impl PyDecoder {
    /// Create a new Decoder from a configuration dictionary.
    ///
    /// Args:
    ///     config: Model output configuration dictionary.
    ///     score_threshold: Score threshold for filtering detections (default
    ///         ``0.1``).
    ///     iou_threshold: IoU threshold for NMS (default ``0.7``).
    ///     nms: NMS mode - ``Nms.Auto`` (default, uses config or
    ///         ``ClassAware``), ``Nms.ClassAgnostic``, ``Nms.ClassAware``,
    ///         or ``None`` to bypass NMS.
    ///     input_dims: Optional ``(width, height)`` model input override
    ///         consumed by the box normalization path. When set,
    ///         takes precedence over schema-derived dims; pass when building
    ///         from a config that does not declare an input shape but the
    ///         model emits pixel-space boxes (``Detection.normalized = False``).
    ///     multi_label: Emit one box per class above ``score_threshold``
    ///         instead of one per anchor (validation decode). ``None``
    ///         (default) uses the config's ``nms_multi_label``, else ``False``.
    ///         :meth:`decode_tracked` always uses one label per box.
    #[new]
    #[pyo3(signature = (config, score_threshold=0.1, iou_threshold=0.7, nms=PyNms::Auto, input_dims=None, multi_label=None))]
    pub fn new(
        config: Bound<PyAny>,
        score_threshold: f32,
        iou_threshold: f32,
        nms: Option<PyNms>,
        input_dims: Option<(usize, usize)>,
        multi_label: Option<bool>,
    ) -> PyResult<Self> {
        let nms: Option<Nms> = nms.map(Into::into);
        let mut builder = DecoderBuilder::default()
            .with_score_threshold(score_threshold)
            .with_iou_threshold(iou_threshold)
            .with_nms(nms);
        if let Some((w, h)) = input_dims {
            builder = builder.with_input_dims(w, h);
        }
        if let Some(v) = multi_label {
            builder = builder.with_multi_label(v);
        }

        // The `schema_version` field selects the v2 or legacy path; v1 and
        // version-less dicts take the legacy path.
        let value: serde_json::Value = pythonize::depythonize(&config)?;
        let schema_version: Option<u32> = value
            .get("schema_version")
            .cloned()
            .map(serde_json::from_value::<u32>)
            .transpose()
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("invalid schema_version: {e}"))
            })?;

        let decoder = if schema_version.is_some_and(|v| v >= 2) {
            let schema = SchemaV2::from_json_value(value).map_err(decode_err)?;
            builder.with_schema(schema).build()
        } else {
            let legacy: ConfigOutputs = serde_json::from_value(value)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e}")))?;
            builder.with_config(legacy).build()
        };

        match decoder {
            Ok(decoder) => Ok(Self { decoder }),
            Err(e) => Err(pyo3::exceptions::PyRuntimeError::new_err(format!("{e:#?}"))),
        }
    }

    /// Create a new Decoder from a list of Output objects.
    ///
    /// Args:
    ///     outputs: List of Output objects describing the model outputs.
    ///     score_threshold: Score threshold for filtering detections (default
    ///         ``0.25``).
    ///     iou_threshold: IoU threshold for NMS (default ``0.45``).
    ///     nms: NMS mode - ``Nms.Auto`` (default, ``ClassAware``),
    ///         ``Nms.ClassAgnostic``, ``Nms.ClassAware``, or ``None`` to bypass
    ///         NMS.
    ///     decoder_version: Optional decoder version for Ultralytics models.
    ///     input_dims: Optional ``(width, height)`` model input override.
    ///         See :meth:`__init__` for semantics.
    ///     multi_label: Emit one box per class above ``score_threshold``
    ///         instead of one per anchor (validation decode). ``None``
    ///         (default) leaves it off.
    ///         :meth:`decode_tracked` always uses one label per box.
    #[staticmethod]
    #[pyo3(signature = (outputs, score_threshold=0.25, iou_threshold=0.45, nms=PyNms::Auto, decoder_version=None, input_dims=None, multi_label=None))]
    pub fn new_from_outputs(
        outputs: SeqArg<PyRef<PyOutput>>,
        score_threshold: f32,
        iou_threshold: f32,
        nms: Option<PyNms>,
        decoder_version: Option<PyDecoderVersion>,
        input_dims: Option<(usize, usize)>,
        multi_label: Option<bool>,
    ) -> PyResult<Self> {
        let nms: Option<Nms> = nms.map(Into::into);
        let mut builder = DecoderBuilder::default()
            .with_score_threshold(score_threshold)
            .with_iou_threshold(iou_threshold)
            .with_nms(nms);
        for output in outputs {
            builder = builder.add_output(output.inner.clone());
        }
        if let Some(version) = decoder_version {
            builder = builder.with_decoder_version(version.into());
        }
        if let Some((w, h)) = input_dims {
            builder = builder.with_input_dims(w, h);
        }
        if let Some(v) = multi_label {
            builder = builder.with_multi_label(v);
        }
        match builder.build() {
            Ok(decoder) => Ok(Self { decoder }),
            Err(e) => Err(pyo3::exceptions::PyRuntimeError::new_err(format!("{e:#?}"))),
        }
    }

    /// Create a new Decoder from a JSON configuration string.
    ///
    /// Args:
    ///     json_str: JSON-encoded model configuration (v1 or v2 schema).
    ///     score_threshold: Score threshold for filtering detections (default
    ///         ``0.1``).
    ///     iou_threshold: IoU threshold for NMS (default ``0.7``).
    ///     nms: NMS mode - ``Nms.Auto`` (default, uses config or
    ///         ``ClassAware``), ``Nms.ClassAgnostic``, ``Nms.ClassAware``,
    ///         or ``None`` to bypass NMS.
    ///     input_dims: Optional ``(width, height)`` model input override.
    ///         See :meth:`__init__` for semantics.
    ///     multi_label: Emit one box per class above ``score_threshold``
    ///         instead of one per anchor (validation decode). ``None``
    ///         (default) uses the config's ``nms_multi_label``, else ``False``.
    ///         :meth:`decode_tracked` always uses one label per box.
    #[staticmethod]
    #[pyo3(signature = (json_str, score_threshold=0.1, iou_threshold=0.7, nms=PyNms::Auto, input_dims=None, multi_label=None))]
    pub fn new_from_json_str(
        json_str: &str,
        score_threshold: f32,
        iou_threshold: f32,
        nms: Option<PyNms>,
        input_dims: Option<(usize, usize)>,
        multi_label: Option<bool>,
    ) -> PyResult<Self> {
        let nms: Option<Nms> = nms.map(Into::into);
        let mut builder = DecoderBuilder::default()
            .with_score_threshold(score_threshold)
            .with_iou_threshold(iou_threshold)
            .with_nms(nms)
            .with_config_json_str(json_str.to_string());
        if let Some((w, h)) = input_dims {
            builder = builder.with_input_dims(w, h);
        }
        if let Some(v) = multi_label {
            builder = builder.with_multi_label(v);
        }
        match builder.build() {
            Ok(decoder) => Ok(Self { decoder }),
            Err(e) => Err(pyo3::exceptions::PyRuntimeError::new_err(format!("{e:#?}"))),
        }
    }

    /// Create a new Decoder from a YAML configuration string.
    ///
    /// Args:
    ///     yaml_str: YAML-encoded model configuration (v1 or v2 schema).
    ///     score_threshold: Score threshold for filtering detections (default
    ///         ``0.1``).
    ///     iou_threshold: IoU threshold for NMS (default ``0.7``).
    ///     nms: NMS mode - ``Nms.Auto`` (default, uses config or
    ///         ``ClassAware``), ``Nms.ClassAgnostic``, ``Nms.ClassAware``,
    ///         or ``None`` to bypass NMS.
    ///     input_dims: Optional ``(width, height)`` model input override.
    ///         See :meth:`__init__` for semantics.
    ///     multi_label: Emit one box per class above ``score_threshold``
    ///         instead of one per anchor (validation decode). ``None``
    ///         (default) uses the config's ``nms_multi_label``, else ``False``.
    ///         :meth:`decode_tracked` always uses one label per box.
    #[staticmethod]
    #[pyo3(signature = (yaml_str, score_threshold=0.1, iou_threshold=0.7, nms=PyNms::Auto, input_dims=None, multi_label=None))]
    pub fn new_from_yaml_str(
        yaml_str: &str,
        score_threshold: f32,
        iou_threshold: f32,
        nms: Option<PyNms>,
        input_dims: Option<(usize, usize)>,
        multi_label: Option<bool>,
    ) -> PyResult<Self> {
        let nms: Option<Nms> = nms.map(Into::into);
        let mut builder = DecoderBuilder::default()
            .with_score_threshold(score_threshold)
            .with_iou_threshold(iou_threshold)
            .with_nms(nms)
            .with_config_yaml_str(yaml_str.to_string());
        if let Some((w, h)) = input_dims {
            builder = builder.with_input_dims(w, h);
        }
        if let Some(v) = multi_label {
            builder = builder.with_multi_label(v);
        }
        match builder.build() {
            Ok(decoder) => Ok(Self { decoder }),
            Err(e) => Err(pyo3::exceptions::PyRuntimeError::new_err(format!("{e:#?}"))),
        }
    }

    /// Decode model outputs into ``(boxes, scores, classes, masks)`` tuples.
    ///
    /// Args:
    ///     model_output: List of output :class:`Tensor` from model inference.
    ///     max_boxes: Per-call cap applied after the decoder's own
    ///         :attr:`max_det` (default 300). The smaller of the two wins.
    ///         ``max_boxes`` also pre-allocates the box and mask buffers.
    ///         Default ``100``. See :attr:`max_det` for the decoder-side cap
    ///         and :attr:`pre_nms_top_k` for the pre-NMS candidate cap.
    ///
    /// Returns:
    ///     Tuple ``(boxes, scores, classes, masks)`` where ``boxes`` is a
    ///     ``(N, 4)`` ``float32`` array of ``[xmin, ymin, xmax, ymax]``
    ///     coords, ``scores`` is ``(N,)`` ``float32``, and ``classes`` is
    ///     ``(N,)`` ``uintp``. Consult :attr:`normalized_boxes` for the
    ///     coordinate space of ``boxes``.
    ///
    ///     ``masks`` is a list of N ``(H, W, C)`` ``uint8`` arrays at
    ///     prototype resolution, empty for detection-only models. Instance
    ///     segmentation gives ``C == 1`` (binary, threshold at 128);
    ///     semantic segmentation gives ``C == num_classes`` (per-pixel
    ///     scores, take ``argmax`` over the last axis).
    #[pyo3(signature = (model_output, max_boxes=100))]
    pub fn decode<'py>(
        self_: PyRef<'py, Self>,
        model_output: SeqArg<Bound<'py, PyAny>>,
        max_boxes: usize,
    ) -> PyResult<PySegDetOutput<'py>> {
        let _span =
            tracing::trace_span!("python.decode", n_tensors = model_output.len(), max_boxes)
                .entered();
        let py = self_.py();
        let (output_boxes, output_masks) =
            decode_native(&self_.decoder, py, model_output.0, max_boxes, false)?;
        let (boxes, scores, classes) = convert_detect_box(py, &output_boxes)?;
        let masks = convert_seg_mask(py, &output_masks)?;
        Ok((boxes, scores, classes, masks))
    }

    #[pyo3(signature = (tracker, timestamp, model_output, max_boxes=100))]
    pub fn decode_tracked<'py>(
        self_: PyRef<'py, Self>,
        tracker: &Bound<'py, PyAny>,
        timestamp: u64,
        model_output: SeqArg<Bound<'py, PyAny>>,
        max_boxes: usize,
    ) -> PyResult<PySegDetTrackedOutput<'py>> {
        let py = self_.py();
        let (output_boxes, output_masks) =
            decode_native(&self_.decoder, py, model_output.0, max_boxes, true)?;

        // A tracker with `_associate_detections` (ByteTrack) associates through
        // it; any other tracker goes through its Python `update`.
        let boxes: Vec<[f32; 4]> =
            try_collect(output_boxes.iter().map(|b| <[f32; 4]>::from(b.bbox)))?;
        let scores: Vec<f32> = try_collect(output_boxes.iter().map(|b| b.score))?;
        let classes: Vec<usize> = try_collect(output_boxes.iter().map(|b| b.label))?;
        if let Ok(assoc) = tracker.getattr("_associate_detections") {
            let result = assoc.call1((boxes, scores, classes, timestamp))?;
            let (out_boxes, out_scores, out_classes, track_objs, mask_idx): PyAssociatedDetections<
                'py,
            > = result.extract()?;
            let mut out_masks = try_vec_with_capacity(mask_idx.len())?;
            for i in mask_idx {
                if let Some(mask) = output_masks.get(i) {
                    out_masks.extend(convert_seg_mask(py, std::slice::from_ref(mask))?);
                }
            }
            let num = out_scores.len();
            let boxes_flat: Vec<f32> = try_collect(out_boxes.into_iter().flatten())?;
            let boxes_arr = Array2::from_shape_vec((num, 4), boxes_flat).map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("tracked boxes reshape: {e}"))
            })?;
            let tracks_out = PyList::new(py, track_objs)?;
            return Ok((
                boxes_arr.into_pyarray(py),
                Array1::from_vec(out_scores.0).into_pyarray(py),
                Array1::from_vec(out_classes.0).into_pyarray(py),
                out_masks,
                tracks_out.into_any(),
            ));
        }

        let (boxes, scores, classes) = convert_detect_box(py, &output_boxes)?;
        let masks = convert_seg_mask(py, &output_masks)?;
        let update_tracks =
            tracker.call_method1("update", (&boxes, &scores, &classes, timestamp))?;

        let Ok(get_active_tracks) = tracker.getattr("get_active_tracks") else {
            return Ok((boxes, scores, classes, masks, update_tracks));
        };
        let active = get_active_tracks.call0()?;

        let b: PyReadonlyArray2<f32> = boxes.extract()?;
        let s: PyReadonlyArray1<f32> = scores.extract()?;
        let c: PyReadonlyArray1<usize> = classes.extract()?;
        let b = b.as_array();
        let s = s.as_array();
        let c = c.as_array();
        let n = b.shape()[0];

        let mut out_boxes: Vec<f32> = Vec::new();
        let mut out_scores: Vec<f32> = Vec::new();
        let mut out_classes: Vec<usize> = Vec::new();
        let mut out_masks: Vec<Bound<'py, PyArray3<u8>>> = Vec::new();
        let mut out_track_objs: Vec<Bound<'py, PyAny>> = Vec::new();

        for (i, item) in update_tracks.try_iter()?.enumerate() {
            let item = item?;
            if item.is_none() || i >= n {
                continue;
            }
            let loc: [f32; 4] = item.getattr("tracked_location")?.extract()?;
            try_extend_from_slice(&mut out_boxes, &loc)?;
            try_push(&mut out_scores, s[i])?;
            try_push(&mut out_classes, c[i])?;
            if let Some(mask) = masks.get(i) {
                try_push(&mut out_masks, mask.clone())?;
            }
            try_push(&mut out_track_objs, item)?;
        }

        for item in active.try_iter()? {
            let item = item?;
            let info = item.getattr("info")?;
            let last_updated: u64 = info.getattr("last_updated")?.extract()?;
            if last_updated == timestamp {
                continue;
            }
            let loc: [f32; 4] = info.getattr("tracked_location")?.extract()?;
            let (_bbox, score, label): ([f32; 4], f32, usize) =
                item.getattr("last_box")?.extract()?;
            try_extend_from_slice(&mut out_boxes, &loc)?;
            try_push(&mut out_scores, score)?;
            try_push(&mut out_classes, label)?;
            try_push(&mut out_track_objs, info)?;
        }

        let num = out_scores.len();
        let boxes_arr = Array2::from_shape_vec((num, 4), out_boxes).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("tracked boxes reshape: {e}"))
        })?;
        let scores_arr = Array1::from_vec(out_scores);
        let classes_arr = Array1::from_vec(out_classes);
        let tracks_out = PyList::new(py, out_track_objs)?;
        Ok((
            boxes_arr.into_pyarray(py),
            scores_arr.into_pyarray(py),
            classes_arr.into_pyarray(py),
            out_masks,
            tracks_out.into_any(),
        ))
    }

    /// Decode model outputs and draw onto ``processor`` (an
    /// ``edgefirst.image.ImageProcessor``). Calls ``draw_proto_masks`` when
    /// the model yields prototype data, otherwise ``draw_decoded_masks``.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (processor, model_output, dst, background=None, opacity=1.0, content_region=None, color_mode=None))]
    pub fn draw_onto<'py>(
        self_: PyRef<'py, Self>,
        processor: &Bound<'py, PyAny>,
        model_output: SeqArg<Bound<'py, PyAny>>,
        dst: &Bound<'py, PyAny>,
        background: Option<&Bound<'py, PyAny>>,
        opacity: f32,
        content_region: Option<crate::content_region::ContentRegionArg>,
        color_mode: Option<&Bound<'py, PyAny>>,
        py: Python<'py>,
    ) -> PyResult<PyDetOutput<'py>> {
        let (boxes, scores, classes, proto) = Self::decode_proto(self_, model_output, 100)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("opacity", opacity)?;
        if let Some(bg) = background {
            kwargs.set_item("background", bg)?;
        }
        if let Some(region) = crate::content_region::normalized(content_region) {
            kwargs.set_item("content_region", region)?;
        }
        if let Some(cm) = color_mode {
            kwargs.set_item("color_mode", cm)?;
        }
        if let Some(proto) = proto {
            processor.call_method(
                "draw_proto_masks",
                (dst, &boxes, &scores, &classes, proto),
                Some(&kwargs),
            )?;
        } else {
            let empty_masks: Vec<Bound<'py, PyAny>> = Vec::new();
            processor.call_method(
                "draw_decoded_masks",
                (dst, &boxes, &scores, &classes, empty_masks),
                Some(&kwargs),
            )?;
        }
        Ok((boxes, scores, classes))
    }

    /// Decode the model's semantic segmentation output into a class map.
    ///
    /// Each pixel of ``dst`` is mapped through the content region of the
    /// model input, so letterbox padding is cropped and ``dst`` covers the
    /// original image at any resolution.
    ///
    /// Args:
    ///     model_output: The model's output tensors, from this or another
    ///         ``edgefirst.*`` package. The semantic output is found by
    ///         name, by shape, or by its position when all outputs are
    ///         passed.
    ///     dst: ``(H, W)`` class map to write, ``uint8`` (up to 256 classes)
    ///         or ``uint16``.
    ///     confidence: Optional ``(H, W)`` ``float32`` or ``uint8`` map that
    ///         receives the winning class's probability (``uint8`` scaled to
    ///         255). Computed at the model's resolution and upsampled, so it
    ///         is approximate and meant for overlays.
    ///     mode: ``DecodeMode.Accurate`` or ``DecodeMode.Fast``; ``None``
    ///         uses the model's ``decode_mode``.
    ///     content_region: Where the image content sits in the model input:
    ///         normalized ``(xmin, ymin, xmax, ymax)``, or an object with a
    ///         ``normalized`` attribute such as the ``ContentRegion`` from
    ///         ``edgefirst.image.ConvertOptions.content_region``. ``None``
    ///         when the image fills the input.
    ///
    /// Raises:
    ///     RuntimeError: The model has no semantic output, or the tensors
    ///         do not match it.
    #[pyo3(signature = (model_output, dst, confidence=None, *, mode=None, content_region=None))]
    pub fn decode_semantic<'py>(
        self_: PyRef<'py, Self>,
        model_output: SeqArg<Bound<'py, PyAny>>,
        dst: &Bound<'py, PyAny>,
        confidence: Option<&Bound<'py, PyAny>>,
        mode: Option<PyDecodeMode>,
        content_region: Option<crate::content_region::ContentRegionArg>,
    ) -> PyResult<()> {
        let _span = tracing::trace_span!("python.decode_semantic").entered();
        let py = self_.py();
        let mut options = SemanticOptions::new();
        if let Some(mode) = mode {
            options = options.with_mode(mode.into());
        }
        if let Some(region) = crate::content_region::normalized(content_region) {
            options = options.with_content_region(region);
        }
        let inputs: Vec<crate::interop::TensorArg> = model_output
            .iter()
            .map(|o| crate::interop::TensorArg::extract(o, None))
            .collect::<PyResult<_>>()?;
        let dst = crate::interop::TensorArg::extract_mut(dst, None)?;
        let confidence = confidence
            .map(|c| crate::interop::TensorArg::extract_mut(c, None))
            .transpose()?;
        let decoder = &self_.decoder;
        let detachable = inputs.iter().all(crate::interop::TensorArg::can_detach)
            && dst.can_detach()
            && confidence.as_ref().is_none_or(|c| c.can_detach());
        if detachable {
            let inputs: Vec<crate::interop::RawTensorAccess> = inputs
                .into_iter()
                .map(|t| t.into_raw_access())
                .collect::<PyResult<_>>()?;
            let mut dst = dst.into_raw_access()?;
            let mut confidence = confidence.map(|c| c.into_raw_access()).transpose()?;
            let (dst, confidence) = (&mut dst, &mut confidence);
            py.detach(move || {
                let refs: Vec<&edgefirst_tensor::TensorDyn> =
                    inputs.iter().map(|t| t.as_ref()).collect();
                decoder
                    .decode_semantic(
                        &refs,
                        dst.as_mut(),
                        confidence.as_mut().map(|c| c.as_mut()),
                        &options,
                    )
                    .map_err(decode_err)
            })
        } else {
            let (mut dst, mut confidence) = (dst, confidence);
            let refs: Vec<&edgefirst_tensor::TensorDyn> =
                inputs.iter().map(|t| t.as_ref()).collect();
            decoder
                .decode_semantic(
                    &refs,
                    dst.as_mut(),
                    confidence.as_mut().map(|c| c.as_mut()),
                    &options,
                )
                .map_err(decode_err)
        }
    }

    /// Number of classes of the model's semantic output: the channel count,
    /// ``2`` for a single thresholded channel, ``0`` for a class map, and
    /// ``None`` when the model has no semantic output.
    #[getter]
    fn semantic_classes(&self) -> Option<usize> {
        self.decoder.semantic().map(|s| s.classes())
    }

    /// Default decode mode of the model's semantic output, ``None`` when
    /// the model has no semantic output.
    #[getter]
    fn semantic_mode(&self) -> Option<PyDecodeMode> {
        self.decoder.semantic().map(|s| s.mode().into())
    }

    /// Decode model outputs into detection boxes and optional prototype data.
    ///
    /// For segmentation models, returns a :class:`ProtoData` instance that can
    /// be passed to :meth:`ImageProcessor.materialize_masks` to compute
    /// per-instance masks for analytics, export, or IoU computation. For
    /// detection-only models, returns ``None`` for ``proto_data`` but still
    /// populates detection boxes.
    ///
    /// Args:
    ///     model_output: List of output :class:`Tensor` from model inference.
    ///     max_boxes: Pre-allocates ``output_boxes`` capacity. The
    ///         detection-count cap is the decoder's :attr:`max_det` (default
    ///         300). Default ``100``.
    ///
    /// Returns:
    ///     Tuple ``(boxes, scores, classes, proto_data)`` where ``proto_data``
    ///     is ``None`` for detection-only models. ``boxes`` is ``(N, 4)``
    ///     ``numpy.ndarray``, ``scores`` is ``(N,)`` ``float32``, ``classes``
    ///     is ``(N,)`` ``int64``.
    #[pyo3(signature = (model_output, max_boxes=100))]
    pub fn decode_proto<'py>(
        self_: PyRef<'py, Self>,
        model_output: SeqArg<Bound<'py, PyAny>>,
        max_boxes: usize,
    ) -> PyResult<PyProtoDetOutput<'py>> {
        let _span = tracing::trace_span!(
            "python.decode_proto",
            n_tensors = model_output.len(),
            max_boxes,
        )
        .entered();
        let py = self_.py();
        let model_output: Vec<crate::interop::TensorArg> = model_output
            .iter()
            .map(|o| crate::interop::TensorArg::extract(o, None))
            .collect::<PyResult<_>>()?;
        let (output_boxes, proto_data) = if model_output
            .iter()
            .all(crate::interop::TensorArg::can_detach)
        {
            // Run the decode with the GIL released; `self_`'s guard stays alive
            // across it.
            let raw_inputs: Vec<crate::interop::RawTensorAccess> = model_output
                .into_iter()
                .map(|t| t.into_raw_access())
                .collect::<PyResult<_>>()?;
            let decoder: &Decoder = &self_.decoder;
            py.detach(move || {
                let tensor_refs: Vec<&edgefirst_tensor::TensorDyn> =
                    raw_inputs.iter().map(|t| t.as_ref()).collect();
                let mut output_boxes = try_vec_with_capacity(max_boxes)?;
                let proto_data = decoder
                    .decode_proto(&tensor_refs, &mut output_boxes)
                    .map_err(decode_err)?;
                Ok::<_, PyErr>((output_boxes, proto_data))
            })?
        } else {
            // A PBO-backed model output: decode with the GIL held.
            let tensor_refs: Vec<&edgefirst_tensor::TensorDyn> =
                model_output.iter().map(|t| t.as_ref()).collect();
            let mut output_boxes = try_vec_with_capacity(max_boxes)?;
            let proto_data = self_
                .decoder
                .decode_proto(&tensor_refs, &mut output_boxes)
                .map_err(decode_err)?;
            (output_boxes, proto_data)
        };
        // `output_boxes` and `proto_data.mask_coefficients` have the same row
        // count.
        let (boxes, scores, classes) = convert_detect_box(py, &output_boxes)?;
        Ok((boxes, scores, classes, proto_data.map(PyProtoData)))
    }

    #[getter(score_threshold)]
    fn get_score_threshold(&self) -> PyResult<f32> {
        Ok(self.decoder.score_threshold)
    }

    #[setter(score_threshold)]
    fn set_score_threshold(&mut self, value: f32) -> PyResult<()> {
        self.decoder.score_threshold = value;
        Ok(())
    }

    #[getter(iou_threshold)]
    fn get_iou_threshold(&self) -> PyResult<f32> {
        Ok(self.decoder.iou_threshold)
    }

    #[setter(iou_threshold)]
    fn set_iou_threshold(&mut self, value: f32) -> PyResult<()> {
        self.decoder.iou_threshold = value;
        Ok(())
    }

    /// Get the NMS mode.
    /// Returns Nms.ClassAgnostic, Nms.ClassAware, or None if NMS is bypassed.
    #[getter(nms)]
    fn get_nms(&self) -> Option<PyNms> {
        self.decoder.nms.map(|nms| nms.into())
    }

    /// Whether :meth:`decode` emits one box per class above the score
    /// threshold instead of one per anchor. :meth:`decode_tracked` ignores
    /// it and always uses one label per box.
    #[getter(multi_label)]
    fn get_multi_label(&self) -> bool {
        self.decoder.multi_label()
    }

    /// Maximum number of candidates fed into NMS after score filtering;
    /// ``0`` means no limit.
    /// Reading it returns the cap :meth:`decode` uses. Unset, that is 300,
    /// or 30000 (Ultralytics' ``max_nms``) when :attr:`multi_label` is on,
    /// and :meth:`decode_tracked` (always argmax) uses 300. Assigning an
    /// ``int`` makes the cap explicit: every decode, tracked included, uses
    /// it as given, even if it equals a default. Assigning ``None`` returns
    /// to the defaults.
    ///
    /// Deployment::
    ///
    ///     decoder.score_threshold = 0.25
    ///     # decoder.pre_nms_top_k = 300  (default, appropriate)
    ///
    /// COCO mAP evaluation::
    ///
    ///     decoder.score_threshold = 0.001
    ///     decoder.pre_nms_top_k = 0      # no limit
    ///     decoder.max_det = 300
    #[getter(pre_nms_top_k)]
    fn get_pre_nms_top_k(&self) -> usize {
        self.decoder.pre_nms_top_k_for(self.decoder.multi_label())
    }

    #[setter(pre_nms_top_k)]
    fn set_pre_nms_top_k(&mut self, value: Option<usize>) -> PyResult<()> {
        self.decoder.pre_nms_top_k = value;
        Ok(())
    }

    /// Maximum number of detections returned after NMS.
    /// Matches the Ultralytics max_det parameter. Default: 300.
    #[getter(max_det)]
    fn get_max_det(&self) -> usize {
        self.decoder.max_det
    }

    #[setter(max_det)]
    fn set_max_det(&mut self, value: usize) -> PyResult<()> {
        self.decoder.max_det = value;
        Ok(())
    }

    /// The coordinate format of the boxes the decoder returns.
    ///
    /// - ``True``: Boxes are in normalized ``[0, 1]`` coordinates
    /// - ``False``: Boxes are in pixel coordinates relative to model input
    /// - ``None``: Unknown, caller must infer (e.g., check if any
    ///   coordinate > 1.0)
    ///
    /// For per-scale decoders and for combined-output, split-output and
    /// two-way segmentation models, this reports the coordinate space after
    /// decoding: when the schema declares ``normalized: false`` and
    /// :attr:`input_dims` is a valid ``(W, H)`` tuple, the decoder divides
    /// by ``(W, H)`` and this returns ``True``; when :attr:`input_dims` is
    /// ``None`` or zero, it returns ``False``.
    ///
    /// All other decoders (detection-only, end-to-end YOLO, and ModelPack)
    /// return the schema annotation. For ``False`` from these model types,
    /// divide by :attr:`input_dims` to obtain ``[0, 1]`` coordinates.
    ///
    /// Do not re-normalize when this returns ``True``.
    #[getter(normalized_boxes)]
    fn get_normalized_boxes(&self) -> Option<bool> {
        self.decoder.normalized_boxes()
    }

    /// Model input dimensions ``(width, height)`` consumed by the box
    /// normalization path.
    ///
    /// Set via the ``input_dims`` constructor argument, or taken from the
    /// schema's ``input.shape`` / ``input.dshape`` when building from a v2
    /// schema. On the per-scale path and on the combined, split, and two-way
    /// segmentation paths, when the schema declares pixel-space outputs and
    /// ``input_dims`` is a valid tuple, the decoder divides post-NMS box
    /// coordinates by ``(W, H)`` before mask cropping and
    /// :attr:`normalized_boxes` reports ``True``. All other decode paths
    /// (detection-only, end-to-end YOLO, ModelPack) do not apply this
    /// division. When ``None``, no path divides.
    #[getter(input_dims)]
    fn get_input_dims(&self) -> Option<(usize, usize)> {
        self.decoder.input_dims()
    }

    /// Producer half of the cross-package decoder protocol.
    ///
    /// The capsule borrows this decoder: it is valid only for the duration
    /// of the call it is passed into, and must not be stored.
    ///
    /// The capsule carries a raw pointer to the `Decoder` with its `size_of`
    /// and `align_of`. The consumer (`interop::DecoderArg::extract`)
    /// dereferences the pointer only when both match its own `Decoder`.
    fn __edgefirst_decoder__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyCapsule>> {
        let ptr: *const edgefirst_decoder::Decoder = &self.decoder;
        let payload = crate::interop::DecoderCapsulePayload {
            ptr: ptr as usize,
            decoder_size: std::mem::size_of::<edgefirst_decoder::Decoder>(),
            decoder_align: std::mem::align_of::<edgefirst_decoder::Decoder>(),
        };
        pyo3::types::PyCapsule::new_with_value(py, payload, c"edgefirst_decoder_v1").map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "failed to build decoder capsule: {e}"
            ))
        })
    }
}
