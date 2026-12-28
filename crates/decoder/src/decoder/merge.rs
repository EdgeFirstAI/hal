// SPDX-FileCopyrightText: Copyright 2025-2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Physical-to-logical tensor merge path for schema v2.
//!
//! When a v2 metadata document declares that a logical output is split into
//! physical children, the logical tensor is reassembled before it is handed
//! to the float-path decoders.
//!
//! A [`DecodeProgram`] captures the per-logical recipe derived from the
//! schema at build time. At decode time the program runs against the
//! actual input tensors and produces one `ArrayD<f32>` per logical
//! output, ordered to match the schema's `outputs[]`.
//!
//! # Supported merges
//!
//! | Strategy | Trigger | Operation |
//! |---|---|---|
//! | [`LogicalMerge::Direct`] | logical has no children | find tensor by shape, dequantize to f32 |
//! | [`LogicalMerge::Concat`] | children lack `stride` (e.g. ARA-2 `boxes_xy` + `boxes_wh`) | dequantize each, concat along `join_axis`, else along the channel axis |
//!
//! A detection output joined along its `num_boxes` axis, as the schema's only
//! typed output besides an unsplit `protos` output without padding axes, is
//! not merged: [`DecodeProgram::bind_anchor_join`] binds its children and the
//! protos for a decode that reads each in place. `boxes` and `scores` outputs
//! each joined along `num_boxes`, with a `mask_coefs` output joined the same
//! way beside such a `protos` output, are bound by
//! [`DecodeProgram::bind_split_join`] instead.
//!
//! Per-scale FPN splits (children carrying `stride`) are handled by
//! [`crate::per_scale::PerScalePlan`], not here.
//!
//! # Not supported
//!
//! - Per-channel quantization on split children: only per-tensor scalar
//!   `(scale, zero_point)` is consumed.
//! - `activation_required: sigmoid` on a child is not applied during merge.

use ndarray::{Array, ArrayD, Axis, IxDyn};

use crate::configs::DimName;
use crate::schema::{self, padding_axes, squeeze_padding_dims, LogicalOutput, SchemaV2};

use super::tensor_bridge::{padded_strides, strided_view};
use crate::neon_dispatch::Isa;
use crate::{alloc, dequantize_cpu_on, DecoderError, DecoderResult, Quantization};
use edgefirst_tensor::{DType, TensorDyn, TensorMapTrait, TensorTrait};
use num_traits::AsPrimitive;

/// Compiled merge program for one schema v2 document.
///
/// The program holds one [`LogicalMerge`] per entry in
/// [`SchemaV2::outputs`], in schema order. [`DecodeProgram::execute`]
/// produces the matching vector of merged `f32` logical tensors.
#[derive(Debug, Clone)]
pub(crate) struct DecodeProgram {
    merges: Vec<LogicalMerge>,
    /// The detection output joined along its `num_boxes` axis, when the
    /// schema has one.
    anchor_join: Option<AnchorJoin>,
    /// The `boxes`, `scores` and `mask_coefs` outputs each joined along
    /// their `num_boxes` axis, when the schema has them.
    split_join: Option<SplitJoin>,
}

/// A detection output joined along its `num_boxes` axis: its children in
/// declaration order, and the shape of the schema's unsplit `protos` output,
/// if any.
#[derive(Debug, Clone)]
struct AnchorJoin {
    children: Vec<PhysicalBinding>,
    protos_shape: Option<Vec<usize>>,
}

/// The inputs bound to an [`AnchorJoin`]: each child's tensor with its
/// quantization, `None` for a float child, and the protos tensor.
pub(crate) struct JoinedInputs<'a> {
    pub(crate) parts: Vec<BoundPart<'a>>,
    pub(crate) protos: Option<&'a TensorDyn>,
}

/// `boxes` and `scores` outputs, and a `mask_coefs` output if any, each
/// joined along its `num_boxes` axis into the same parts: each role's
/// children in declaration order, the roles in schema order, and the shape
/// of the schema's unsplit `protos` output, present with `mask_coefs`.
#[derive(Debug, Clone)]
struct SplitJoin {
    roles: Vec<(SplitRole, Vec<PhysicalBinding>)>,
    protos_shape: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitRole {
    Boxes,
    Scores,
    MaskCoefs,
}

/// One part's tensor with its quantization, `None` for a float tensor.
pub(crate) type BoundPart<'a> = (&'a TensorDyn, Option<Quantization>);

/// The inputs bound to a [`SplitJoin`]: each role's parts in declaration
/// order, `mask_coefs` empty without a `mask_coefs` output, and the protos
/// tensor.
pub(crate) struct SplitJoinedInputs<'a> {
    pub(crate) boxes: Vec<BoundPart<'a>>,
    pub(crate) scores: Vec<BoundPart<'a>>,
    pub(crate) mask_coefs: Vec<BoundPart<'a>>,
    pub(crate) protos: Option<&'a TensorDyn>,
}

/// Binds schema outputs to the inputs of a joined decode, each to the first
/// unbound input of its exact shape.
struct Binder<'i, 'a> {
    inputs: &'i [&'a TensorDyn],
    used: Vec<usize>,
    /// The float dtype of the bound tensors, `None` for integer tensors,
    /// once one is bound.
    class: Option<Option<DType>>,
}

impl<'i, 'a> Binder<'i, 'a> {
    fn new(inputs: &'i [&'a TensorDyn]) -> DecoderResult<Self> {
        Ok(Self {
            inputs,
            used: alloc::try_vec_with_capacity(inputs.len())?,
            class: None,
        })
    }

    /// The first unbound input of `shape`, or `None` when there is none or
    /// it mixes integer and float dtypes, or float dtypes, with the tensors
    /// already bound.
    fn take(&mut self, shape: &[usize]) -> DecoderResult<Option<&'a TensorDyn>> {
        let inputs = self.inputs;
        let Some(i) =
            (0..inputs.len()).find(|i| !self.used.contains(i) && inputs[*i].shape() == shape)
        else {
            return Ok(None);
        };
        let t = inputs[i];
        let class = is_float(t).then(|| t.dtype());
        if self.class.is_some_and(|c| c != class) {
            return Ok(None);
        }
        self.class = Some(class);
        alloc::try_push(&mut self.used, i)?;
        Ok(Some(t))
    }

    /// The tensors of `children`, in order, each with its quantization, or
    /// `None` when one has no input or is an integer tensor without
    /// quantization.
    fn take_parts(
        &mut self,
        children: &[PhysicalBinding],
    ) -> DecoderResult<Option<Vec<BoundPart<'a>>>> {
        let mut parts = alloc::try_vec_with_capacity(children.len())?;
        for child in children {
            let Some(t) = self.take(&child.shape)? else {
                return Ok(None);
            };
            let quant = match (is_float(t), child.quant) {
                (true, _) => None,
                (false, Some(q)) => Some(q),
                (false, None) => return Ok(None),
            };
            alloc::try_push(&mut parts, (t, quant))?;
        }
        Ok(Some(parts))
    }

    /// The tensor of the protos output, if the schema has one: `Some(None)`
    /// without one, `None` when it has no input.
    fn take_protos(
        &mut self,
        shape: Option<&Vec<usize>>,
    ) -> DecoderResult<Option<Option<&'a TensorDyn>>> {
        match shape {
            Some(shape) => Ok(self.take(shape)?.map(Some)),
            None => Ok(Some(None)),
        }
    }
}

fn is_float(t: &TensorDyn) -> bool {
    matches!(t.dtype(), DType::F16 | DType::F32 | DType::F64)
}

/// One merge recipe per logical output.
#[derive(Debug, Clone)]
enum LogicalMerge {
    /// The logical output is the physical tensor: dequantized to `f32`, with
    /// its `padding` axes squeezed.
    Direct {
        #[allow(dead_code)]
        name: Option<String>,
        /// Physical tensor shape — used to bind the input tensor.
        shape: Vec<usize>,
        /// Axes (in the physical shape) to drop after dequant, in descending
        /// order.
        padding_axes: Vec<usize>,
        quant: Option<Quantization>,
    },
    /// Children without `stride`, each dequantized and concatenated along
    /// `axis`: the logical output's `join_axis`, else its channel axis
    /// (e.g. ARA-2 xy + wh).
    Concat {
        children: Vec<PhysicalBinding>,
        logical_shape: Vec<usize>,
        axis: usize,
        /// Padding axis indices (descending) to squeeze from the
        /// merged tensor before emitting.
        padding_axes: Vec<usize>,
    },
}

#[derive(Debug, Clone)]
struct PhysicalBinding {
    shape: Vec<usize>,
    quant: Option<Quantization>,
}

impl DecodeProgram {
    /// Build a decode program for a schema v2 document, if any logical
    /// output has physical children.
    ///
    /// Returns `Ok(None)` when the schema is flat (no children anywhere).
    /// Returns an error if the schema uses unsupported features
    /// (per-channel quantization, missing dshape, DFL encoding on split
    /// boxes).
    ///
    /// Typeless logical outputs are skipped. The returned program emits one
    /// merged tensor per typed logical output in schema order, as
    /// [`SchemaV2::to_legacy_config_outputs`] does.
    pub fn try_from_schema(schema: &SchemaV2) -> DecoderResult<Option<Self>> {
        let needs_merge = schema
            .outputs
            .iter()
            .any(|l| l.type_.is_some() && !l.outputs.is_empty());
        if !needs_merge {
            return Ok(None);
        }
        let merges = alloc::try_collect_results(
            schema
                .outputs
                .iter()
                .filter(|l| l.type_.is_some())
                .map(plan_logical),
        )?;
        Ok(Some(Self {
            merges,
            anchor_join: plan_anchor_join(schema)?,
            split_join: plan_split_join(schema)?,
        }))
    }

    /// The children of a detection output joined along its `num_boxes`
    /// axis and the schema's `protos` output, each bound to the first
    /// unbound input of its exact shape, children in declaration order.
    ///
    /// Returns `Ok(None)` when the program has no such output, when a child
    /// or the protos has no input of its exact shape, when the bound tensors
    /// mix integer and float dtypes or different float dtypes, or when an
    /// integer child has no quantization.
    pub(crate) fn bind_anchor_join<'a>(
        &self,
        inputs: &[&'a TensorDyn],
    ) -> DecoderResult<Option<JoinedInputs<'a>>> {
        let Some(join) = &self.anchor_join else {
            return Ok(None);
        };
        let mut binder = Binder::new(inputs)?;
        let Some(parts) = binder.take_parts(&join.children)? else {
            return Ok(None);
        };
        let Some(protos) = binder.take_protos(join.protos_shape.as_ref())? else {
            return Ok(None);
        };
        Ok(Some(JoinedInputs { parts, protos }))
    }

    /// The children of `boxes`, `scores` and `mask_coefs` outputs each
    /// joined along its `num_boxes` axis and the schema's `protos` output,
    /// each bound to the first unbound input of its exact shape: the roles
    /// in schema order, each role's children in declaration order, then the
    /// protos.
    ///
    /// Returns `Ok(None)` under the conditions of
    /// [`Self::bind_anchor_join`].
    pub(crate) fn bind_split_join<'a>(
        &self,
        inputs: &[&'a TensorDyn],
    ) -> DecoderResult<Option<SplitJoinedInputs<'a>>> {
        let Some(join) = &self.split_join else {
            return Ok(None);
        };
        let mut binder = Binder::new(inputs)?;
        let (mut boxes, mut scores, mut mask_coefs) = (Vec::new(), Vec::new(), Vec::new());
        for (role, children) in &join.roles {
            let Some(parts) = binder.take_parts(children)? else {
                return Ok(None);
            };
            match role {
                SplitRole::Boxes => boxes = parts,
                SplitRole::Scores => scores = parts,
                SplitRole::MaskCoefs => mask_coefs = parts,
            }
        }
        let Some(protos) = binder.take_protos(join.protos_shape.as_ref())? else {
            return Ok(None);
        };
        Ok(Some(SplitJoinedInputs {
            boxes,
            scores,
            mask_coefs,
            protos,
        }))
    }

    /// Run the program against the provided tensors, producing one
    /// merged `ArrayD<f32>` per logical output in schema order.
    ///
    /// Each `Direct` output or physical child consumes one input from
    /// `inputs` by shape match. When several children share a shape, each
    /// takes the first un-consumed tensor, so `inputs` must be in the
    /// declared schema-child order.
    pub fn execute(&self, inputs: &[&TensorDyn]) -> DecoderResult<Vec<ArrayD<f32>>> {
        let mut used = alloc::try_vec_with_capacity(inputs.len())?;
        alloc::try_collect_results(
            self.merges
                .iter()
                .map(|m| execute_merge(m, inputs, &mut used)),
        )
    }
}

fn plan_logical(logical: &LogicalOutput) -> DecoderResult<LogicalMerge> {
    if logical.outputs.is_empty() {
        let pad = dropped_padding_axes(logical);
        return Ok(LogicalMerge::Direct {
            name: logical.name.clone(),
            shape: logical.shape.clone(),
            padding_axes: pad,
            quant: logical
                .quantization
                .as_ref()
                .map(schema_quant_to_runtime)
                .transpose()?,
        });
    }

    let first_has_stride = logical.outputs[0].stride.is_some();
    if first_has_stride {
        Err(DecoderError::NotSupported(format!(
            "logical `{}` has per-scale (strided) children but the schema was \
             not claimed by the per-scale subsystem; mixed per-scale + \
             channel-sub-split schemas are not supported by the merge path",
            logical.name.as_deref().unwrap_or("<anonymous>")
        )))
    } else {
        plan_concat(logical)
    }
}

fn plan_anchor_join(schema: &SchemaV2) -> DecoderResult<Option<AnchorJoin>> {
    let mut detection = None;
    let mut protos_shape = None;
    for logical in schema.outputs.iter().filter(|l| l.type_.is_some()) {
        match logical.type_ {
            Some(schema::LogicalType::Detection) if detection.is_none() => {
                detection = Some(logical);
            }
            Some(schema::LogicalType::Protos)
                if protos_shape.is_none()
                    && logical.outputs.is_empty()
                    && padding_axes(&logical.dshape).is_empty() =>
            {
                protos_shape = Some(logical.shape.clone());
            }
            _ => return Ok(None),
        }
    }
    let Some(logical) = detection else {
        return Ok(None);
    };
    if anchor_join_axis(logical).is_none() {
        return Ok(None);
    }
    Ok(Some(AnchorJoin {
        children: alloc::try_collect_results(logical.outputs.iter().map(physical_binding))?,
        protos_shape,
    }))
}

/// The `num_boxes` axis of `logical` when it is a rank-3 output joined along
/// it.
fn anchor_join_axis(logical: &LogicalOutput) -> Option<usize> {
    let axis = logical.join_axis?;
    let (name, _) = logical.dshape.get(axis)?;
    (logical.shape.len() == 3 && *name == DimName::NumBoxes).then_some(axis)
}

/// The size of each child of `logical` along `axis`.
fn part_anchors(logical: &LogicalOutput, axis: usize) -> impl Iterator<Item = Option<usize>> + '_ {
    logical
        .outputs
        .iter()
        .map(move |child| child.shape.get(axis).copied())
}

fn plan_split_join(schema: &SchemaV2) -> DecoderResult<Option<SplitJoin>> {
    let mut found: Vec<(SplitRole, &LogicalOutput, usize)> = alloc::try_vec_with_capacity(3)?;
    let mut protos_shape = None;
    for logical in schema.outputs.iter().filter(|l| l.type_.is_some()) {
        let role = match logical.type_ {
            Some(schema::LogicalType::Boxes) => SplitRole::Boxes,
            Some(schema::LogicalType::Scores) => SplitRole::Scores,
            Some(schema::LogicalType::MaskCoefs) => SplitRole::MaskCoefs,
            Some(schema::LogicalType::Protos)
                if protos_shape.is_none()
                    && logical.outputs.is_empty()
                    && padding_axes(&logical.dshape).is_empty() =>
            {
                protos_shape = Some(logical.shape.clone());
                continue;
            }
            _ => return Ok(None),
        };
        let Some(axis) = anchor_join_axis(logical) else {
            return Ok(None);
        };
        if found.iter().any(|(r, ..)| *r == role) {
            return Ok(None);
        }
        alloc::try_push(&mut found, (role, logical, axis))?;
    }
    let has = |role| found.iter().any(|(r, ..)| *r == role);
    if !has(SplitRole::Boxes) || !has(SplitRole::Scores) {
        return Ok(None);
    }
    if has(SplitRole::MaskCoefs) != protos_shape.is_some() {
        return Ok(None);
    }
    let Some(&(_, first, first_axis)) = found.first() else {
        return Ok(None);
    };
    if found
        .iter()
        .skip(1)
        .any(|&(_, logical, axis)| !part_anchors(first, first_axis).eq(part_anchors(logical, axis)))
    {
        return Ok(None);
    }
    let roles = alloc::try_collect_results(found.iter().map(|(role, logical, _)| {
        alloc::try_collect_results(logical.outputs.iter().map(physical_binding))
            .map(|children| (*role, children))
    }))?;
    Ok(Some(SplitJoin {
        roles,
        protos_shape,
    }))
}

fn plan_concat(logical: &LogicalOutput) -> DecoderResult<LogicalMerge> {
    let children = alloc::try_collect_results(logical.outputs.iter().map(physical_binding))?;
    let axis = match logical.join_axis {
        Some(axis) => axis,
        None => channel_axis_in_logical(logical)?,
    };
    let pad = dropped_padding_axes(logical);
    let logical_shape = if pad.is_empty() {
        logical.shape.clone()
    } else {
        squeeze_padding_dims(logical.shape.clone(), logical.dshape.clone()).0
    };
    Ok(LogicalMerge::Concat {
        children,
        logical_shape,
        axis,
        padding_axes: pad,
    })
}

/// Positions of the `padding` axes of `logical`, descending, that the merged
/// output drops: none on a ModelPack output, whose decoder keeps them.
fn dropped_padding_axes(logical: &LogicalOutput) -> Vec<usize> {
    if logical.layout.is_none() && logical.decoder == Some(schema::DecoderKind::ModelPack) {
        Vec::new()
    } else {
        padding_axes(&logical.dshape)
    }
}

fn physical_binding(p: &schema::PhysicalOutput) -> DecoderResult<PhysicalBinding> {
    let quant = p
        .quantization
        .as_ref()
        .map(schema_quant_to_runtime)
        .transpose()?;
    Ok(PhysicalBinding {
        shape: p.shape.clone(),
        quant,
    })
}

fn schema_quant_to_runtime(q: &schema::Quantization) -> DecoderResult<Quantization> {
    if q.is_per_channel() {
        return Err(DecoderError::NotSupported(format!(
            "per-channel quantization (axis {:?}, {} scales) is not yet \
             supported by the HAL merge path",
            q.axis,
            q.scale.len(),
        )));
    }
    Ok(Quantization::new(
        *q.scale.first().unwrap_or(&0.0),
        q.zero_point_at(0),
    ))
}

fn channel_axis_in_logical(logical: &LogicalOutput) -> DecoderResult<usize> {
    if !logical.dshape.is_empty() {
        for (i, (name, _)) in logical.dshape.iter().enumerate() {
            if matches!(
                name,
                DimName::BoxCoords
                    | DimName::NumFeatures
                    | DimName::NumClasses
                    | DimName::NumProtos
                    | DimName::NumAnchorsXFeatures
            ) {
                return Ok(i);
            }
        }
    }
    Err(DecoderError::InvalidConfig(format!(
        "logical `{}` has channel-sub-split children; `dshape` must name \
         a channel axis (box_coords, num_features, num_classes, num_protos)",
        logical.name.as_deref().unwrap_or("<anonymous>")
    )))
}

// =============================================================================
// Execution
// =============================================================================

fn execute_merge(
    merge: &LogicalMerge,
    inputs: &[&TensorDyn],
    used: &mut Vec<usize>,
) -> DecoderResult<ArrayD<f32>> {
    match merge {
        LogicalMerge::Direct {
            shape,
            padding_axes,
            quant,
            ..
        } => {
            let mut arr = find_and_dequantize(inputs, shape, *quant, used)?;
            for &ax in padding_axes {
                if ax < arr.ndim() && arr.shape()[ax] == 1 {
                    arr = arr.remove_axis(Axis(ax));
                }
            }
            Ok(arr)
        }
        LogicalMerge::Concat {
            children,
            logical_shape,
            axis,
            padding_axes,
        } => execute_concat(inputs, children, logical_shape, *axis, padding_axes, used),
    }
}

/// Locate the first un-consumed input tensor with the given shape and record
/// its index in `used`.
fn find_unused_tensor_by_shape<'a>(
    inputs: &'a [&'a TensorDyn],
    shape: &[usize],
    used: &mut Vec<usize>,
) -> DecoderResult<&'a TensorDyn> {
    for (i, t) in inputs.iter().enumerate() {
        if used.contains(&i) {
            continue;
        }
        if t.shape() == shape {
            alloc::try_push(used, i)?;
            return Ok(*t);
        }
    }
    Err(DecoderError::InvalidShape(format!(
        "no remaining input tensor matches shape {shape:?} (already \
         bound tensors are excluded; pass inputs in schema child order, \
         or use name-keyed decode once available)"
    )))
}

/// Find tensor by shape, dequantize to f32, and transpose to match the
/// expected shape if needed.
///
/// Tries an exact shape match first, then an element-count match with an
/// axis permutation derived by matching dimension sizes between the tensor's
/// shape and the expected shape. A tensor with fewer dimensions is padded
/// with trailing 1s before matching.
fn find_and_dequantize(
    inputs: &[&TensorDyn],
    expected_shape: &[usize],
    quant: Option<Quantization>,
    used: &mut Vec<usize>,
) -> DecoderResult<ArrayD<f32>> {
    // Exact shape match
    if let Ok(t) = find_unused_tensor_by_shape(inputs, expected_shape, used) {
        return tensor_to_f32(t, quant);
    }

    // Element-count match with axis permutation
    let expected_count = alloc::shape_len(expected_shape)?;
    for (i, t) in inputs.iter().enumerate() {
        if used.contains(&i) {
            continue;
        }
        if alloc::shape_len(t.shape()).ok() != Some(expected_count) {
            continue;
        }
        // Pad tensor shape with trailing 1s to match expected ndim
        let mut padded_shape = alloc::try_to_vec(t.shape())?;
        while padded_shape.len() < expected_shape.len() {
            alloc::try_push(&mut padded_shape, 1)?;
        }
        if let Some(perm) = find_axis_permutation(&padded_shape, expected_shape)? {
            alloc::try_push(used, i)?;
            let arr = tensor_to_f32(t, quant)?;
            // Reshape to padded ndim (adds trailing unit dims, no data move)
            let mut arr = if arr.ndim() < expected_shape.len() {
                // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
                // axes, and aborts when that allocation fails.
                arr.into_shape_with_order(IxDyn(&padded_shape))
                    .map_err(DecoderError::NDArrayShape)?
            } else {
                arr
            };
            // Transposes the axes to the expected shape and copies into
            // standard layout.
            // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
            // axes, and aborts when that allocation fails.
            arr = arr.permuted_axes(IxDyn(&perm));
            if !arr.is_standard_layout() {
                arr = alloc::standard_layout_copy(arr.view())?;
            }
            debug_assert_eq!(arr.shape(), expected_shape);
            return Ok(arr);
        }
    }

    Err(DecoderError::InvalidShape(format!(
        "no remaining input tensor matches shape {expected_shape:?} \
         (tried exact match and element-count + permutation; already \
         bound tensors are excluded)"
    )))
}

/// Find the axis permutation that transforms `from` into `to`.
///
/// Returns `None` if no permutation exists (different multiset of
/// dimension sizes or different lengths). Repeated dimension sizes are
/// matched in order.
fn find_axis_permutation(from: &[usize], to: &[usize]) -> DecoderResult<Option<Vec<usize>>> {
    if from.len() != to.len() {
        return Ok(None);
    }
    let n = from.len();
    let mut perm = alloc::try_vec_filled(n, 0usize)?;
    let mut bound = alloc::try_vec_filled(n, false)?;
    for (i, &target_dim) in to.iter().enumerate() {
        let mut found = false;
        for (j, &source_dim) in from.iter().enumerate() {
            if !bound[j] && source_dim == target_dim {
                perm[i] = j;
                bound[j] = true;
                found = true;
                break;
            }
        }
        if !found {
            return Ok(None);
        }
    }
    Ok(Some(perm))
}

/// Dequantize (if integer) or cast (if float) a TensorDyn to an owned
/// `ArrayD<f32>` matching the tensor's shape. f16 is widened to f32.
fn tensor_to_f32(t: &TensorDyn, quant: Option<Quantization>) -> DecoderResult<ArrayD<f32>> {
    let shape = alloc::try_to_vec(t.shape())?;
    let strides = padded_strides(t)?;
    let map_fail = |e: edgefirst_tensor::Error| {
        DecoderError::from_map(e, |e| DecoderError::Internal(format!("tensor map: {e}")))
    };
    let typed_fail = || DecoderError::Internal(format!("tensor is not {:?}", t.dtype()));
    match t.dtype() {
        DType::F16 => {
            let tensor = t.as_typed::<half::f16>().ok_or_else(typed_fail)?;
            let m = tensor.map_read().map_err(map_fail)?;
            if strides.is_some() {
                let view = strided_view(&shape, strides.as_deref(), m.as_slice())?;
                return alloc::mapv(&view, half::f16::to_f32);
            }
            // f16 → f32 widening via the `half` crate.
            use half::slice::HalfFloatSliceExt;
            let total = alloc::shape_len(&shape)?;
            let src = m.as_slice().get(..total).ok_or_else(|| {
                DecoderError::InvalidShape(format!("f16 tensor maps fewer than {total} elements"))
            })?;
            let mut out = alloc::try_vec_filled(total, 0.0_f32)?;
            src.convert_to_f32_slice(&mut out);
            // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
            // axes, and aborts when that allocation fails.
            Ok(Array::from_shape_vec(IxDyn(&shape), out)?)
        }
        DType::F32 => {
            let tensor = t.as_typed::<f32>().ok_or_else(typed_fail)?;
            let m = tensor.map_read().map_err(map_fail)?;
            let view = strided_view(&shape, strides.as_deref(), m.as_slice())?;
            alloc::to_owned(&view)
        }
        DType::F64 => {
            let tensor = t.as_typed::<f64>().ok_or_else(typed_fail)?;
            let m = tensor.map_read().map_err(map_fail)?;
            let view = strided_view(&shape, strides.as_deref(), m.as_slice())?;
            alloc::mapv(&view, |v| v as f32)
        }
        DType::U8 | DType::I8 | DType::U16 | DType::I16 | DType::U32 | DType::I32 => {
            dequantize_integer_tensor(t, quant, &shape, strides.as_deref())
        }
        other => Err(DecoderError::NotSupported(format!(
            "merge: unsupported tensor dtype {other:?}"
        ))),
    }
}

fn dequantize_integer_tensor(
    t: &TensorDyn,
    quant: Option<Quantization>,
    shape: &[usize],
    strides: Option<&[usize]>,
) -> DecoderResult<ArrayD<f32>> {
    let quant = quant.unwrap_or(Quantization::new(1.0, 0));
    let total = alloc::shape_len(shape)?;
    let mut out = alloc::try_vec_filled(total, 0.0_f32)?;
    let isa = Isa::current()?;
    macro_rules! dq {
        ($ty:ty) => {{
            let tensor = t
                .as_typed::<$ty>()
                .ok_or_else(|| DecoderError::Internal(format!("tensor is not {:?}", t.dtype())))?;
            let m = tensor.map_read().map_err(|e| {
                DecoderError::from_map(e, |e| DecoderError::Internal(format!("tensor map: {e}")))
            })?;
            match strides {
                None => {
                    let src = m.as_slice().get(..total).ok_or_else(|| {
                        DecoderError::InvalidShape(format!(
                            "tensor maps fewer than {total} elements"
                        ))
                    })?;
                    dequantize_cpu_on(isa, src, quant, &mut out);
                }
                Some(s) => {
                    // Rejects a shape and strides that do not fit the map.
                    strided_view(shape, strides, m.as_slice())?;
                    dequantize_strided(isa, m.as_slice(), shape, s, quant, &mut out)?;
                }
            }
        }};
    }
    match t.dtype() {
        DType::U8 => dq!(u8),
        DType::I8 => dq!(i8),
        DType::U16 => dq!(u16),
        DType::I16 => dq!(i16),
        DType::U32 => dq!(u32),
        DType::I32 => dq!(i32),
        other => {
            return Err(DecoderError::NotSupported(format!(
                "merge: {other:?} is not an integer dtype"
            )))
        }
    }
    // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
    // axes, and aborts when that allocation fails.
    let arr = Array::from_shape_vec(IxDyn(shape), out)?;
    Ok(arr)
}

/// Dequantizes `src`, addressed through `strides`, into the packed `out` one run of contiguous
/// trailing dimensions at a time.
fn dequantize_strided<T: AsPrimitive<f32>>(
    isa: Isa,
    src: &[T],
    shape: &[usize],
    strides: &[usize],
    quant: Quantization,
    out: &mut [f32],
) -> DecoderResult<()> {
    let mut split = shape.len().min(strides.len());
    let mut inner = 1usize;
    while let (Some(&s), Some(&d)) = (
        strides.get(split.wrapping_sub(1)),
        shape.get(split.wrapping_sub(1)),
    ) {
        if s != inner {
            break;
        }
        split -= 1;
        inner = inner.saturating_mul(d);
    }
    if inner == 0 || out.is_empty() {
        return Ok(());
    }
    let short = || DecoderError::InvalidShape(format!("tensor maps fewer elements than {shape:?}"));
    let mut index = alloc::try_vec_filled(split, 0usize)?;
    for chunk in out.chunks_exact_mut(inner) {
        let start = index
            .iter()
            .zip(strides)
            .map(|(&i, &s)| i.saturating_mul(s))
            .fold(0usize, usize::saturating_add);
        let run = src
            .get(start..start.saturating_add(inner))
            .ok_or_else(short)?;
        dequantize_cpu_on(isa, run, quant, chunk);
        for (i, &n) in index.iter_mut().zip(shape).rev() {
            *i += 1;
            if *i < n {
                break;
            }
            *i = 0;
        }
    }
    Ok(())
}

/// Concatenate children along `axis`.
///
/// For ARA-2: children `boxes_xy` and `boxes_wh` each shape `[1, 2,
/// 8400, 1]`; logical shape `[1, 4, 8400, 1]`; `axis = 1`. For a logical
/// detection output split per stride: children `[1, 84, 6400]`,
/// `[1, 84, 1600]` and `[1, 84, 400]`; logical shape `[1, 84, 8400]`;
/// `axis = 2`.
fn execute_concat(
    inputs: &[&TensorDyn],
    children: &[PhysicalBinding],
    logical_shape: &[usize],
    axis: usize,
    padding_axes: &[usize],
    used: &mut Vec<usize>,
) -> DecoderResult<ArrayD<f32>> {
    let mut parts = alloc::try_vec_with_capacity(children.len())?;
    for child in children {
        parts.push(find_and_dequantize(
            inputs,
            &child.shape,
            child.quant,
            used,
        )?);
    }
    let views = alloc::try_collect(parts.iter().map(|a| a.view()))?;
    let mut merged = alloc::concatenate(Axis(axis), &views)?;
    // Drop padding axes, in descending order.
    for &ax in padding_axes {
        if ax < merged.ndim() && merged.shape()[ax] == 1 {
            merged = merged.remove_axis(Axis(ax));
        }
    }
    if merged.shape() != logical_shape {
        return Err(DecoderError::InvalidShape(format!(
            "concat produced shape {:?} but logical expected {:?}",
            merged.shape(),
            logical_shape
        )));
    }
    Ok(merged)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::schema::{
        BoxEncoding, DType, DecoderKind, LogicalOutput, LogicalType, PhysicalOutput, PhysicalType,
        Quantization as SchemaQuant, SchemaV2, ScoreFormat,
    };
    use edgefirst_tensor::{Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait};

    fn make_u8_tensor(shape: &[usize], values: &[u8]) -> TensorDyn {
        let t = Tensor::<u8>::new(shape, Some(TensorMemory::Mem), None).unwrap();
        let mut m = t.map().unwrap();
        let slice = m.as_mut_slice();
        slice[..values.len()].copy_from_slice(values);
        drop(m);
        t.into()
    }

    fn make_i16_tensor(shape: &[usize], values: &[i16]) -> TensorDyn {
        let t = Tensor::<i16>::new(shape, Some(TensorMemory::Mem), None).unwrap();
        let mut m = t.map().unwrap();
        let slice = m.as_mut_slice();
        slice[..values.len()].copy_from_slice(values);
        drop(m);
        t.into()
    }

    fn make_f32_tensor(shape: &[usize], values: &[f32]) -> TensorDyn {
        let t = Tensor::<f32>::new(shape, Some(TensorMemory::Mem), None).unwrap();
        let mut m = t.map().unwrap();
        let slice = m.as_mut_slice();
        slice[..values.len()].copy_from_slice(values);
        drop(m);
        t.into()
    }

    fn make_f16_tensor(shape: &[usize], values: &[f32]) -> TensorDyn {
        let t = Tensor::<half::f16>::new(shape, Some(TensorMemory::Mem), None).unwrap();
        let mut m = t.map().unwrap();
        let slice = m.as_mut_slice();
        for (dst, &src) in slice.iter_mut().zip(values.iter()) {
            *dst = half::f16::from_f32(src);
        }
        drop(m);
        t.into()
    }

    #[test]
    fn tensor_to_f32_widens_f16_natively() {
        let t = make_f16_tensor(&[2, 3], &[1.0, -2.0, 0.5, 0.25, -0.125, 4.0]);
        let arr = super::tensor_to_f32(&t, None).unwrap();
        assert_eq!(arr.shape(), &[2, 3]);
        let flat: Vec<f32> = arr.iter().copied().collect();
        assert_eq!(flat, vec![1.0, -2.0, 0.5, 0.25, -0.125, 4.0]);
    }

    /// A `[2, 3, 1]` region view of a 4-wide Grey image whose padding column holds `pad`.
    macro_rules! padded_grey {
        ($ty:ty, $values:expr, $pad:expr) => {{
            let parent = Tensor::<$ty>::image(
                4,
                2,
                edgefirst_tensor::PixelFormat::Grey,
                Some(TensorMemory::Mem),
                edgefirst_tensor::CpuAccess::ReadWrite,
            )
            .unwrap();
            {
                let mut m = parent.map().unwrap();
                let dst = m.as_mut_slice();
                dst.fill($pad);
                for (row, src) in $values.chunks_exact(3).enumerate() {
                    dst[row * 4..row * 4 + 3].copy_from_slice(src);
                }
            }
            let view = parent
                .view(edgefirst_tensor::Region::new(0, 0, 3, 2))
                .unwrap();
            assert_eq!(view.shape(), &[2, 3, 1]);
            assert_eq!(view.row_stride(), Some(4 * std::mem::size_of::<$ty>()));
            TensorDyn::from(view)
        }};
    }

    #[test]
    fn tensor_to_f32_skips_row_padding_of_integer_input() {
        let values: [u8; 6] = [10, 20, 30, 40, 50, 60];
        let padded = padded_grey!(u8, values, 0xEE);
        let packed = make_u8_tensor(&[2, 3, 1], &values);
        let q = Some(Quantization::new(0.5, 10));
        let got = super::tensor_to_f32(&padded, q).unwrap();
        assert_eq!(got, super::tensor_to_f32(&packed, q).unwrap());
        assert_eq!(
            got.iter().copied().collect::<Vec<_>>(),
            [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
        );
    }

    #[test]
    fn tensor_to_f32_skips_row_padding_of_float_inputs() {
        let values = [1.0_f32, -2.0, 0.5, 0.25, -0.125, 4.0];
        let padded = padded_grey!(f32, values, f32::NAN);
        let got = super::tensor_to_f32(&padded, None).unwrap();
        assert_eq!(got.shape(), &[2, 3, 1]);
        assert_eq!(got.iter().copied().collect::<Vec<_>>(), values);

        let values_f16 = values.map(half::f16::from_f32);
        let padded = padded_grey!(half::f16, values_f16, half::f16::NAN);
        let got = super::tensor_to_f32(&padded, None).unwrap();
        assert_eq!(got.shape(), &[2, 3, 1]);
        assert_eq!(got.iter().copied().collect::<Vec<_>>(), values);
    }

    /// The strided dequantize equals gathering the view and dequantizing it on every tier; a short source is an error.
    #[test]
    fn dequantize_strided_matches_the_gathered_view_on_every_tier() {
        let src: Vec<i16> = (0..400).map(|v| (v * 37 % 2001) as i16 - 1000).collect();
        let q = Quantization::new(0.01, -5);
        let cases: [(&[usize], &[usize]); 5] = [
            (&[3, 2, 5], &[13, 5, 1]),
            (&[2, 3, 1], &[4, 1, 1]),
            (&[1, 2, 40, 1], &[200, 40, 1, 1]),
            (&[4, 3], &[1, 4]),
            (&[2, 2, 2, 7], &[97, 31, 7, 1]),
        ];
        for (features, isa) in crate::neon_dispatch::tiers() {
            for (shape, strides) in cases {
                let view = strided_view(shape, Some(strides), &src).unwrap();
                let want: Vec<f32> = view
                    .iter()
                    .map(|&d| d as f32 * q.scale + -(q.zero_point as f32) * q.scale)
                    .collect();
                let mut got = vec![f32::NAN; want.len()];
                super::dequantize_strided(isa, &src, shape, strides, q, &mut got).unwrap();
                assert_eq!(got, want, "{shape:?} {strides:?} on {features}");
            }
            let mut out = vec![0.0f32; 30];
            assert!(super::dequantize_strided(
                isa,
                &src[..20],
                &[3, 2, 5],
                &[13, 5, 1],
                q,
                &mut out
            )
            .is_err());
        }
    }

    /// An integer tensor's dequantize fails with `ForcedKernelUnavailable` under a tier the CPU lacks or does not know.
    #[test]
    fn integer_tensor_dequantize_fails_on_an_unavailable_forced_tier() {
        use crate::per_scale::kernels::{decoder_cpu_features_from, forced_for_test};
        let values: [u8; 6] = [10, 20, 30, 40, 50, 60];
        let tensors = [
            padded_grey!(u8, values, 0xEE),
            make_u8_tensor(&[2, 3, 1], &values),
        ];
        let q = Some(Quantization::new(0.5, 10));
        let bad = ["wibble", "neon", "neon_fp16", "neon_dotprod"]
            .into_iter()
            .filter(|t| decoder_cpu_features_from(Some(t)).is_err());
        for tier in bad {
            for t in &tensors {
                let r = forced_for_test::with(tier, || super::tensor_to_f32(t, q));
                assert!(
                    matches!(r, Err(DecoderError::ForcedKernelUnavailable { .. })),
                    "{tier}: {r:?}"
                );
            }
        }
    }

    fn per_tensor_q(scale: f32, zp: i32, dt: DType) -> SchemaQuant {
        SchemaQuant {
            scale: vec![scale],
            zero_point: Some(vec![zp]),
            axis: None,
            dtype: Some(dt),
        }
    }

    /// Typeless logical outputs are left out of the DecodeProgram, as `to_legacy_config_outputs` leaves them out.
    #[test]
    fn typeless_logical_not_included_in_decode_program() {
        let schema = SchemaV2 {
            schema_version: 2,
            outputs: vec![
                // User-managed: no type, flat.
                LogicalOutput {
                    name: Some("user_custom".into()),
                    type_: None,
                    shape: vec![1, 32],
                    dshape: vec![],
                    decoder: None,
                    encoding: None,
                    score_format: None,
                    normalized: None,
                    anchors: None,
                    stride: None,
                    dtype: None,
                    quantization: None,
                    outputs: vec![],
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                    semantic: Default::default(),
                    join_axis: None,
                },
                // Typed boxes with a single merged child (triggers program).
                LogicalOutput {
                    name: Some("boxes".into()),
                    type_: Some(LogicalType::Boxes),
                    shape: vec![1, 4, 3],
                    dshape: vec![
                        (DimName::Batch, 1),
                        (DimName::BoxCoords, 4),
                        (DimName::NumBoxes, 3),
                    ],
                    decoder: Some(DecoderKind::Ultralytics),
                    encoding: Some(BoxEncoding::Direct),
                    score_format: None,
                    normalized: Some(true),
                    anchors: None,
                    stride: None,
                    dtype: None,
                    quantization: None,
                    outputs: vec![PhysicalOutput {
                        name: "boxes_raw".into(),
                        type_: Some(PhysicalType::Boxes),
                        shape: vec![1, 4, 3],
                        dshape: vec![
                            (DimName::Batch, 1),
                            (DimName::BoxCoords, 4),
                            (DimName::NumBoxes, 3),
                        ],
                        dtype: DType::Float32,
                        quantization: None,
                        stride: None,
                        scale_index: None,
                        activation_applied: None,
                        activation_required: None,
                        layout: None,
                    }],
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                    semantic: Default::default(),
                    join_axis: None,
                },
            ],
            ..Default::default()
        };

        let program = DecodeProgram::try_from_schema(&schema)
            .unwrap()
            .expect("typed boxes has children → program must be Some");

        let legacy = schema.to_legacy_config_outputs().unwrap();
        assert_eq!(legacy.outputs.len(), 1);

        // The program emits one merged tensor, for the typed `boxes`.
        let boxes_tensor = make_f32_tensor(&[1, 4, 3], &[1.0; 12]);
        let inputs: Vec<&TensorDyn> = vec![&boxes_tensor];
        let merged = program.execute(&inputs).unwrap();
        assert_eq!(
            merged.len(),
            1,
            "decode program must emit one tensor per typed logical, not \
             per schema-order logical (would otherwise misalign with \
             legacy ConfigOutputs passed to decode_float)"
        );
    }

    #[test]
    fn flat_schema_has_no_decode_program() {
        let schema = SchemaV2 {
            schema_version: 2,
            outputs: vec![LogicalOutput {
                name: Some("boxes".into()),
                type_: Some(LogicalType::Boxes),
                shape: vec![1, 4, 8400],
                dshape: vec![
                    (DimName::Batch, 1),
                    (DimName::BoxCoords, 4),
                    (DimName::NumBoxes, 8400),
                ],
                decoder: Some(DecoderKind::Ultralytics),
                encoding: Some(BoxEncoding::Direct),
                score_format: None,
                normalized: Some(true),
                anchors: None,
                stride: None,
                dtype: Some(DType::Float32),
                quantization: None,
                outputs: vec![],
                activation_applied: None,
                activation_required: None,
                layout: None,
                semantic: Default::default(),
                join_axis: None,
            }],
            ..Default::default()
        };
        let program = DecodeProgram::try_from_schema(&schema).unwrap();
        assert!(program.is_none());
    }

    fn joined_detection(join_axis: usize) -> SchemaV2 {
        let dshape = |anchors| {
            vec![
                (DimName::Batch, 1),
                (DimName::NumFeatures, 6),
                (DimName::NumBoxes, anchors),
            ]
        };
        let child = |name: &str, anchors, scale| PhysicalOutput {
            name: name.into(),
            type_: None,
            shape: vec![1, 6, anchors],
            dshape: dshape(anchors),
            dtype: DType::Int16,
            quantization: Some(per_tensor_q(scale, 0, DType::Int16)),
            stride: None,
            scale_index: None,
            activation_applied: None,
            activation_required: None,
            layout: None,
        };
        let mut schema = SchemaV2::default();
        schema.outputs.push(LogicalOutput {
            name: Some("output0".into()),
            type_: Some(LogicalType::Detection),
            shape: vec![1, 6, 5],
            dshape: dshape(5),
            decoder: Some(DecoderKind::Ultralytics),
            encoding: None,
            score_format: None,
            normalized: Some(true),
            anchors: None,
            stride: None,
            dtype: None,
            quantization: None,
            outputs: vec![child("a", 3, 0.5), child("b", 2, 0.25)],
            activation_applied: None,
            activation_required: None,
            layout: None,
            semantic: Default::default(),
            join_axis: Some(join_axis),
        });
        schema
    }

    #[test]
    fn anchor_join_binds_quantized_children_in_declaration_order() {
        let program = DecodeProgram::try_from_schema(&joined_detection(2))
            .unwrap()
            .unwrap();
        let a = make_i16_tensor(&[1, 6, 3], &[0; 18]);
        let b = make_i16_tensor(&[1, 6, 2], &[0; 12]);
        let parts = program.bind_anchor_join(&[&b, &a]).unwrap().unwrap().parts;
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].0.shape(), &[1, 6, 3]);
        assert_eq!(parts[0].1.unwrap().scale, 0.5);
        assert_eq!(parts[1].0.shape(), &[1, 6, 2]);
        assert_eq!(parts[1].1.unwrap().scale, 0.25);

        let fa = make_f32_tensor(&[1, 6, 3], &[0.0; 18]);
        let fb = make_f32_tensor(&[1, 6, 2], &[0.0; 12]);
        let parts = program
            .bind_anchor_join(&[&fa, &fb])
            .unwrap()
            .unwrap()
            .parts;
        assert!(parts.iter().all(|(_, q)| q.is_none()));
        assert!(program.bind_anchor_join(&[&a, &fb]).unwrap().is_none());
        assert!(program.bind_anchor_join(&[&a]).unwrap().is_none());
    }

    #[test]
    fn anchor_join_needs_the_num_boxes_axis() {
        let mut schema = joined_detection(2);
        let logical = &mut schema.outputs[0];
        logical.shape = vec![1, 12, 5];
        logical.dshape[1].1 = 12;
        logical.dshape[2].1 = 5;
        for child in &mut logical.outputs {
            child.shape = vec![1, 6, 5];
            child.dshape[2].1 = 5;
        }
        logical.join_axis = Some(1);
        let program = DecodeProgram::try_from_schema(&schema).unwrap().unwrap();
        let a = make_i16_tensor(&[1, 6, 5], &[0; 30]);
        let b = make_i16_tensor(&[1, 6, 5], &[0; 30]);
        assert!(program.bind_anchor_join(&[&a, &b]).unwrap().is_none());
    }

    /// `boxes` and `scores` outputs joined along `num_boxes` from children
    /// of 3 and 2 anchors, the scores of `score_parts` anchors.
    fn joined_boxes_and_scores(score_parts: [usize; 2]) -> SchemaV2 {
        let joined = |type_, dim, rows: usize, parts: [usize; 2], scale: f32| {
            let dshape = |anchors| {
                vec![
                    (DimName::Batch, 1),
                    (dim, rows),
                    (DimName::NumBoxes, anchors),
                ]
            };
            let child = |i: usize, anchors| PhysicalOutput {
                name: format!("part_{i}"),
                type_: None,
                shape: vec![1, rows, anchors],
                dshape: dshape(anchors),
                dtype: DType::Int16,
                quantization: Some(per_tensor_q(scale * (i + 1) as f32, 0, DType::Int16)),
                stride: None,
                scale_index: None,
                activation_applied: None,
                activation_required: None,
                layout: None,
            };
            LogicalOutput {
                name: None,
                type_: Some(type_),
                shape: vec![1, rows, 5],
                dshape: dshape(5),
                decoder: Some(DecoderKind::Ultralytics),
                encoding: None,
                score_format: None,
                normalized: Some(true),
                anchors: None,
                stride: None,
                dtype: None,
                quantization: None,
                outputs: vec![child(0, parts[0]), child(1, parts[1])],
                activation_applied: None,
                activation_required: None,
                layout: None,
                semantic: Default::default(),
                join_axis: Some(2),
            }
        };
        let mut schema = SchemaV2::default();
        schema.outputs.push(joined(
            LogicalType::Boxes,
            DimName::BoxCoords,
            4,
            [3, 2],
            0.5,
        ));
        schema.outputs.push(joined(
            LogicalType::Scores,
            DimName::NumClasses,
            7,
            score_parts,
            0.125,
        ));
        schema
    }

    #[test]
    fn split_join_binds_each_role_in_declaration_order() {
        let program = DecodeProgram::try_from_schema(&joined_boxes_and_scores([3, 2]))
            .unwrap()
            .unwrap();
        let boxes = [
            make_i16_tensor(&[1, 4, 3], &[0; 12]),
            make_i16_tensor(&[1, 4, 2], &[0; 8]),
        ];
        let scores = [
            make_i16_tensor(&[1, 7, 3], &[0; 21]),
            make_i16_tensor(&[1, 7, 2], &[0; 14]),
        ];
        let bound = program
            .bind_split_join(&[&scores[1], &boxes[1], &scores[0], &boxes[0]])
            .unwrap()
            .unwrap();
        let shapes = |parts: &[BoundPart<'_>]| -> Vec<Vec<usize>> {
            parts.iter().map(|(t, _)| t.shape().to_vec()).collect()
        };
        let scales = |parts: &[BoundPart<'_>]| -> Vec<f32> {
            parts.iter().map(|(_, q)| q.unwrap().scale).collect()
        };
        assert_eq!(shapes(&bound.boxes), [[1, 4, 3], [1, 4, 2]]);
        assert_eq!(scales(&bound.boxes), [0.5, 1.0]);
        assert_eq!(shapes(&bound.scores), [[1, 7, 3], [1, 7, 2]]);
        assert_eq!(scales(&bound.scores), [0.125, 0.25]);
        assert!(bound.mask_coefs.is_empty());
        assert!(bound.protos.is_none());
        assert!(program.bind_split_join(&[&boxes[0]]).unwrap().is_none());

        let float_scores = [
            make_f32_tensor(&[1, 7, 3], &[0.0; 21]),
            make_f32_tensor(&[1, 7, 2], &[0.0; 14]),
        ];
        let mixed = [&boxes[0], &boxes[1], &float_scores[0], &float_scores[1]];
        assert!(program.bind_split_join(&mixed).unwrap().is_none());
        assert!(program
            .bind_split_join(&[&boxes[0], &boxes[1], &scores[0]])
            .unwrap()
            .is_none());
    }

    #[test]
    fn split_join_binds_equal_shaped_roles_in_schema_order() {
        let mut schema = joined_boxes_and_scores([3, 2]);
        let scores = &mut schema.outputs[1];
        scores.shape[1] = 4;
        scores.dshape[1].1 = 4;
        for child in &mut scores.outputs {
            child.shape[1] = 4;
            child.dshape[1].1 = 4;
        }
        schema.outputs.swap(0, 1);
        let program = DecodeProgram::try_from_schema(&schema).unwrap().unwrap();
        let tensors = [
            make_i16_tensor(&[1, 4, 3], &[0; 12]),
            make_i16_tensor(&[1, 4, 2], &[0; 8]),
            make_i16_tensor(&[1, 4, 3], &[0; 12]),
            make_i16_tensor(&[1, 4, 2], &[0; 8]),
        ];
        let refs: Vec<&TensorDyn> = tensors.iter().collect();
        let bound = program.bind_split_join(&refs).unwrap().unwrap();
        let bound_to = |parts: &[BoundPart<'_>]| -> Vec<usize> {
            parts
                .iter()
                .map(|(t, _)| refs.iter().position(|r| std::ptr::eq(*r, *t)).unwrap())
                .collect()
        };
        assert_eq!(bound_to(&bound.scores), [0, 1]);
        assert_eq!(bound_to(&bound.boxes), [2, 3]);
        assert_eq!(bound.scores[0].1.unwrap().scale, 0.125);
        assert_eq!(bound.boxes[0].1.unwrap().scale, 0.5);
    }

    #[test]
    fn split_join_needs_every_role_in_the_same_parts() {
        let program = DecodeProgram::try_from_schema(&joined_boxes_and_scores([4, 1]))
            .unwrap()
            .unwrap();
        let tensors = [
            make_i16_tensor(&[1, 4, 3], &[0; 12]),
            make_i16_tensor(&[1, 4, 2], &[0; 8]),
            make_i16_tensor(&[1, 7, 4], &[0; 28]),
            make_i16_tensor(&[1, 7, 1], &[0; 7]),
        ];
        let refs: Vec<&TensorDyn> = tensors.iter().collect();
        assert!(program.bind_split_join(&refs).unwrap().is_none());
    }

    #[test]
    fn channel_concat_merges_xy_and_wh_to_logical_shape() {
        // ARA-2 style: boxes_xy + boxes_wh → [1, 4, 3]
        let boxes_logical = LogicalOutput {
            name: Some("boxes".into()),
            type_: Some(LogicalType::Boxes),
            shape: vec![1, 4, 3],
            dshape: vec![
                (DimName::Batch, 1),
                (DimName::BoxCoords, 4),
                (DimName::NumBoxes, 3),
            ],
            decoder: Some(DecoderKind::Ultralytics),
            encoding: Some(BoxEncoding::Direct),
            score_format: None,
            normalized: Some(true),
            anchors: None,
            stride: None,
            dtype: None,
            quantization: None,
            outputs: vec![
                PhysicalOutput {
                    name: "xy".into(),
                    type_: Some(PhysicalType::BoxesXy),
                    shape: vec![1, 2, 3],
                    dshape: vec![
                        (DimName::Batch, 1),
                        (DimName::BoxCoords, 2),
                        (DimName::NumBoxes, 3),
                    ],
                    dtype: DType::Int16,
                    quantization: Some(per_tensor_q(0.01, 0, DType::Int16)),
                    stride: None,
                    scale_index: None,
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                },
                PhysicalOutput {
                    name: "wh".into(),
                    type_: Some(PhysicalType::BoxesWh),
                    shape: vec![1, 2, 3],
                    dshape: vec![
                        (DimName::Batch, 1),
                        (DimName::BoxCoords, 2),
                        (DimName::NumBoxes, 3),
                    ],
                    dtype: DType::Int16,
                    quantization: Some(per_tensor_q(0.02, 0, DType::Int16)),
                    stride: None,
                    scale_index: None,
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                },
            ],
            activation_applied: None,
            activation_required: None,
            layout: None,
            semantic: Default::default(),
            join_axis: None,
        };
        // A schema whose two children have distinct shapes.
        let mut schema = SchemaV2::default();
        schema.outputs.push(LogicalOutput {
            shape: vec![1, 3, 3],
            dshape: vec![
                (DimName::Batch, 1),
                (DimName::BoxCoords, 3),
                (DimName::NumBoxes, 3),
            ],
            outputs: vec![
                PhysicalOutput {
                    name: "xy".into(),
                    type_: Some(PhysicalType::BoxesXy),
                    shape: vec![1, 1, 3],
                    dshape: vec![
                        (DimName::Batch, 1),
                        (DimName::BoxCoords, 1),
                        (DimName::NumBoxes, 3),
                    ],
                    dtype: DType::Int16,
                    quantization: Some(per_tensor_q(0.01, 0, DType::Int16)),
                    stride: None,
                    scale_index: None,
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                },
                PhysicalOutput {
                    name: "wh".into(),
                    type_: Some(PhysicalType::BoxesWh),
                    shape: vec![1, 2, 3],
                    dshape: vec![
                        (DimName::Batch, 1),
                        (DimName::BoxCoords, 2),
                        (DimName::NumBoxes, 3),
                    ],
                    dtype: DType::Int16,
                    quantization: Some(per_tensor_q(0.02, 0, DType::Int16)),
                    stride: None,
                    scale_index: None,
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                },
            ],
            ..boxes_logical
        });

        let program = DecodeProgram::try_from_schema(&schema).unwrap().unwrap();

        let xy = make_i16_tensor(&[1, 1, 3], &[100, 200, 300]);
        let wh = make_i16_tensor(&[1, 2, 3], &[10, 20, 30, 40, 50, 60]);
        let inputs: Vec<&TensorDyn> = vec![&xy, &wh];
        let merged = program.execute(&inputs).unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].shape(), &[1, 3, 3]);
        // xy dequant: 0.01 * value → [1.0, 2.0, 3.0]
        // wh dequant: 0.02 * value → [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
        // Merged along channel axis (1):
        //   channel 0: xy → [1.0, 2.0, 3.0]
        //   channel 1: wh[0] → [0.2, 0.4, 0.6]
        //   channel 2: wh[1] → [0.8, 1.0, 1.2]
        let arr = &merged[0];
        assert!((arr[[0, 0, 0]] - 1.0).abs() < 1e-5);
        assert!((arr[[0, 0, 2]] - 3.0).abs() < 1e-5);
        assert!((arr[[0, 1, 0]] - 0.2).abs() < 1e-5);
        assert!((arr[[0, 2, 2]] - 1.2).abs() < 1e-5);
    }

    #[test]
    fn direct_logical_with_float_tensor_pass_through() {
        // A flat logical (no children) with a float32 tensor.
        let schema = SchemaV2 {
            schema_version: 2,
            outputs: vec![
                LogicalOutput {
                    name: Some("boxes".into()),
                    type_: Some(LogicalType::Boxes),
                    shape: vec![1, 4, 3],
                    dshape: vec![
                        (DimName::Batch, 1),
                        (DimName::BoxCoords, 4),
                        (DimName::NumBoxes, 3),
                    ],
                    decoder: Some(DecoderKind::Ultralytics),
                    encoding: Some(BoxEncoding::Direct),
                    score_format: None,
                    normalized: Some(true),
                    anchors: None,
                    stride: None,
                    dtype: Some(DType::Float32),
                    quantization: None,
                    outputs: vec![],
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                    semantic: Default::default(),
                    join_axis: None,
                },
                // A split logical.
                LogicalOutput {
                    name: Some("scores".into()),
                    type_: Some(LogicalType::Scores),
                    shape: vec![1, 2, 3],
                    dshape: vec![
                        (DimName::Batch, 1),
                        (DimName::NumClasses, 2),
                        (DimName::NumBoxes, 3),
                    ],
                    decoder: Some(DecoderKind::Ultralytics),
                    encoding: None,
                    score_format: Some(ScoreFormat::PerClass),
                    normalized: None,
                    anchors: None,
                    stride: None,
                    dtype: None,
                    quantization: None,
                    outputs: vec![
                        PhysicalOutput {
                            name: "s0".into(),
                            type_: Some(PhysicalType::Scores),
                            shape: vec![1, 1, 3],
                            dshape: vec![
                                (DimName::Batch, 1),
                                (DimName::NumClasses, 1),
                                (DimName::NumBoxes, 3),
                            ],
                            dtype: DType::Uint8,
                            quantization: Some(per_tensor_q(0.5, 0, DType::Uint8)),
                            stride: None,
                            scale_index: None,
                            activation_applied: None,
                            activation_required: None,
                            layout: None,
                        },
                        PhysicalOutput {
                            name: "s1".into(),
                            type_: Some(PhysicalType::Scores),
                            shape: vec![1, 1, 3],
                            dshape: vec![
                                (DimName::Batch, 1),
                                (DimName::NumClasses, 1),
                                (DimName::NumBoxes, 3),
                            ],
                            dtype: DType::Uint8,
                            quantization: Some(per_tensor_q(0.25, 0, DType::Uint8)),
                            stride: None,
                            scale_index: None,
                            activation_applied: None,
                            activation_required: None,
                            layout: None,
                        },
                    ],
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                    semantic: Default::default(),
                    join_axis: None,
                },
            ],
            ..Default::default()
        };

        let program = DecodeProgram::try_from_schema(&schema).unwrap().unwrap();
        let boxes = make_f32_tensor(
            &[1, 4, 3],
            &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
        );
        let s0 = make_u8_tensor(&[1, 1, 3], &[2, 4, 6]);
        let s1 = make_u8_tensor(&[1, 1, 3], &[8, 16, 24]);
        let inputs: Vec<&TensorDyn> = vec![&boxes, &s0, &s1];
        let merged = program.execute(&inputs).unwrap();
        assert_eq!(merged.len(), 2);
        // Direct boxes: pass-through f32.
        assert!((merged[0][[0, 0, 0]] - 0.1).abs() < 1e-6);
        assert!((merged[0][[0, 3, 2]] - 1.2).abs() < 1e-6);
        // Concat scores:
        //   s0 dequant 0.5 → [1.0, 2.0, 3.0]
        //   s1 dequant 0.25 → [2.0, 4.0, 6.0]
        //   merged on axis=1: channel 0 from s0, channel 1 from s1
        assert!((merged[1][[0, 0, 0]] - 1.0).abs() < 1e-6);
        assert!((merged[1][[0, 0, 2]] - 3.0).abs() < 1e-6);
        assert!((merged[1][[0, 1, 0]] - 2.0).abs() < 1e-6);
        assert!((merged[1][[0, 1, 2]] - 6.0).abs() < 1e-6);
    }

    #[test]
    fn dequantize_affine_reference_values_match_validator() {
        // `(q - zp) × scale` with scale=0.130, zp=70: (0 - 70)×0.130 = -9.10,
        // (70 - 70)×0.130 = 0, (255 - 70)×0.130 = 24.05.
        let schema = SchemaV2 {
            schema_version: 2,
            outputs: vec![
                LogicalOutput {
                    name: Some("scores".into()),
                    type_: Some(LogicalType::Scores),
                    shape: vec![1, 1, 3],
                    dshape: vec![
                        (DimName::Batch, 1),
                        (DimName::NumClasses, 1),
                        (DimName::NumBoxes, 3),
                    ],
                    decoder: Some(DecoderKind::Ultralytics),
                    encoding: None,
                    score_format: Some(ScoreFormat::PerClass),
                    normalized: None,
                    anchors: None,
                    stride: None,
                    dtype: Some(DType::Uint8),
                    quantization: Some(per_tensor_q(0.130, 70, DType::Uint8)),
                    outputs: vec![],
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                    semantic: Default::default(),
                    join_axis: None,
                },
                LogicalOutput {
                    // A second logical, which gives the schema a DecodeProgram.
                    name: Some("boxes".into()),
                    type_: Some(LogicalType::Boxes),
                    shape: vec![1, 4, 3],
                    dshape: vec![
                        (DimName::Batch, 1),
                        (DimName::BoxCoords, 4),
                        (DimName::NumBoxes, 3),
                    ],
                    decoder: Some(DecoderKind::Ultralytics),
                    encoding: Some(BoxEncoding::Direct),
                    score_format: None,
                    normalized: Some(true),
                    anchors: None,
                    stride: None,
                    dtype: None,
                    quantization: None,
                    outputs: vec![
                        PhysicalOutput {
                            name: "b0".into(),
                            type_: Some(PhysicalType::BoxesXy),
                            shape: vec![1, 2, 3],
                            dshape: vec![
                                (DimName::Batch, 1),
                                (DimName::BoxCoords, 2),
                                (DimName::NumBoxes, 3),
                            ],
                            dtype: DType::Float32,
                            quantization: None,
                            stride: None,
                            scale_index: None,
                            activation_applied: None,
                            activation_required: None,
                            layout: None,
                        },
                        PhysicalOutput {
                            name: "b1".into(),
                            type_: Some(PhysicalType::BoxesWh),
                            shape: vec![1, 2, 3],
                            dshape: vec![
                                (DimName::Batch, 1),
                                (DimName::BoxCoords, 2),
                                (DimName::NumBoxes, 3),
                            ],
                            dtype: DType::Float32,
                            quantization: None,
                            stride: None,
                            scale_index: None,
                            activation_applied: None,
                            activation_required: None,
                            layout: None,
                        },
                    ],
                    activation_applied: None,
                    activation_required: None,
                    layout: None,
                    semantic: Default::default(),
                    join_axis: None,
                },
            ],
            ..Default::default()
        };
        let program = DecodeProgram::try_from_schema(&schema).unwrap().unwrap();
        let scores = make_u8_tensor(&[1, 1, 3], &[0, 70, 255]);
        let xy = make_f32_tensor(&[1, 2, 3], &[0.0f32; 6]);
        let wh = make_f32_tensor(&[1, 2, 3], &[0.0f32; 6]);
        let inputs: Vec<&TensorDyn> = vec![&scores, &xy, &wh];
        let merged = program.execute(&inputs).unwrap();
        let scores_out = &merged[0];
        assert!(
            (scores_out[[0, 0, 0]] - (-9.10)).abs() < 1e-4,
            "{}",
            scores_out[[0, 0, 0]]
        );
        assert!(
            (scores_out[[0, 0, 1]] - 0.00).abs() < 1e-4,
            "{}",
            scores_out[[0, 0, 1]]
        );
        assert!(
            (scores_out[[0, 0, 2]] - 24.05).abs() < 1e-3,
            "{}",
            scores_out[[0, 0, 2]]
        );
    }

    // ------------------------------------------------------------------
    // find_and_dequantize: permutation-aware fallback tests
    // ------------------------------------------------------------------

    #[test]
    fn find_and_dequantize_exact_match_preferred() {
        let t = make_f32_tensor(&[1, 3, 4], &[1.0; 12]);
        let inputs: Vec<&TensorDyn> = vec![&t];
        let mut used = Vec::new();
        let arr = find_and_dequantize(&inputs, &[1, 3, 4], None, &mut used).unwrap();
        assert_eq!(arr.shape(), &[1, 3, 4]);
        assert_eq!(used, vec![0]);
    }

    #[test]
    fn find_and_dequantize_permuted_nchw_to_nhwc() {
        // Tensor is NCHW [1, 3, 2, 2]; expected is NHWC [1, 2, 2, 3].
        //
        // Data in C-contiguous NCHW order (channel-major):
        //   C0: [[1, 2], [3, 4]]
        //   C1: [[5, 6], [7, 8]]
        //   C2: [[9, 10], [11, 12]]
        let t = make_f32_tensor(
            &[1, 3, 2, 2],
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        );
        let inputs: Vec<&TensorDyn> = vec![&t];
        let mut used = Vec::new();
        let arr = find_and_dequantize(&inputs, &[1, 2, 2, 3], None, &mut used).unwrap();
        assert_eq!(arr.shape(), &[1, 2, 2, 3]);
        // Pixel (0,0) has channels [1, 5, 9]; pixel (0,1) has [2, 6, 10].
        assert_eq!(arr[[0, 0, 0, 0]], 1.0);
        assert_eq!(arr[[0, 0, 0, 1]], 5.0);
        assert_eq!(arr[[0, 0, 0, 2]], 9.0);
        assert_eq!(arr[[0, 0, 1, 0]], 2.0);
        assert_eq!(arr[[0, 0, 1, 1]], 6.0);
        assert_eq!(arr[[0, 0, 1, 2]], 10.0);
        assert_eq!(arr[[0, 1, 0, 0]], 3.0);
        assert_eq!(arr[[0, 1, 0, 1]], 7.0);
        assert_eq!(arr[[0, 1, 0, 2]], 11.0);
    }

    #[test]
    fn find_and_dequantize_stripped_trailing_unit_dim() {
        // Tensor shape [1, 6]; expected shape [1, 6, 1].
        let t = make_f32_tensor(&[1, 6], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
        let inputs: Vec<&TensorDyn> = vec![&t];
        let mut used = Vec::new();
        let arr = find_and_dequantize(&inputs, &[1, 6, 1], None, &mut used).unwrap();
        assert_eq!(arr.shape(), &[1, 6, 1]);
        assert_eq!(arr[[0, 0, 0]], 10.0);
        assert_eq!(arr[[0, 5, 0]], 60.0);
    }

    #[test]
    fn find_and_dequantize_skips_already_used() {
        // Two tensors with the same element count; the first is consumed.
        let t0 = make_f32_tensor(&[2, 3], &[0.0; 6]);
        let t1 = make_f32_tensor(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let inputs: Vec<&TensorDyn> = vec![&t0, &t1];
        let mut used = vec![0]; // t0 already consumed
        let arr = find_and_dequantize(&inputs, &[2, 3], None, &mut used).unwrap();
        assert_eq!(arr.shape(), &[2, 3]);
        assert!(used.contains(&1));
        // t1 is [3, 2] permuted to [2, 3]: rows of t1 become columns
        assert_eq!(arr[[0, 0]], 1.0);
        assert_eq!(arr[[0, 1]], 3.0);
        assert_eq!(arr[[0, 2]], 5.0);
        assert_eq!(arr[[1, 0]], 2.0);
        assert_eq!(arr[[1, 1]], 4.0);
        assert_eq!(arr[[1, 2]], 6.0);
    }

    #[test]
    fn find_and_dequantize_no_match_returns_error() {
        let t = make_f32_tensor(&[2, 5], &[0.0; 10]);
        let inputs: Vec<&TensorDyn> = vec![&t];
        let mut used = Vec::new();
        let result = find_and_dequantize(&inputs, &[3, 4], None, &mut used);
        assert!(result.is_err());
    }

    // ------------------------------------------------------------------
    // find_axis_permutation unit tests
    // ------------------------------------------------------------------

    #[test]
    fn find_axis_permutation_identity() {
        let perm = find_axis_permutation(&[1, 3, 4], &[1, 3, 4]).unwrap();
        assert_eq!(perm, Some(vec![0, 1, 2]));
    }

    #[test]
    fn find_axis_permutation_nchw_to_nhwc() {
        // NCHW [1, 3, 2, 2] → NHWC [1, 2, 2, 3]
        // Perm should map: out[0]=in[0], out[1]=in[2], out[2]=in[3], out[3]=in[1]
        let perm = find_axis_permutation(&[1, 3, 2, 2], &[1, 2, 2, 3]).unwrap();
        assert_eq!(perm, Some(vec![0, 2, 3, 1]));
    }

    #[test]
    fn find_axis_permutation_no_match() {
        assert_eq!(find_axis_permutation(&[1, 3, 4], &[1, 4, 5]).unwrap(), None);
    }

    #[test]
    fn find_axis_permutation_different_lengths() {
        assert_eq!(find_axis_permutation(&[1, 3], &[1, 3, 1]).unwrap(), None);
    }
}
