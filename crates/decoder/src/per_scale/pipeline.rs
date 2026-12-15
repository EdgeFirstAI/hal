// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Per-frame tensor binding (shape match) and live quantization
//! reading from `TensorDyn`.

use crate::per_scale::plan::PerScalePlan;
use crate::{alloc, DecoderError, DecoderResult, Quantization};
use edgefirst_tensor::{DType, TensorDyn};

#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct LevelBindings<'a> {
    pub(crate) boxes: &'a TensorDyn,
    pub(crate) scores: &'a TensorDyn,
    pub(crate) mask_coefs: Option<&'a TensorDyn>,
}

#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct FrameBindings<'a> {
    pub(crate) levels: Vec<LevelBindings<'a>>,
    pub(crate) protos: Option<&'a TensorDyn>,
}

/// Read quantization from the bound tensor for an integer dtype, or
/// return `Quantization::identity()` for float dtypes.
#[allow(dead_code)]
pub(crate) fn quant_from_tensor(
    t: &TensorDyn,
    role: &'static str,
    level: usize,
) -> DecoderResult<Quantization> {
    fn convert_quant(q: &edgefirst_tensor::Quantization) -> Quantization {
        // The first scale (default 1.0) and the first zero point (default 0).
        Quantization {
            scale: q.scale().first().copied().unwrap_or(1.0),
            zero_point: q.zero_point().and_then(|z| z.first().copied()).unwrap_or(0),
        }
    }
    macro_rules! quant {
        ($ty:ty, $dtype:ident) => {
            t.as_typed::<$ty>()
                .expect("dtype checked")
                .quantization()?
                .map(convert_quant)
                .ok_or(DecoderError::QuantMissing {
                    dtype: DType::$dtype,
                    role,
                    level,
                })
        };
    }
    match t.dtype() {
        DType::I8 => quant!(i8, I8),
        DType::U8 => quant!(u8, U8),
        DType::I16 => quant!(i16, I16),
        DType::U16 => quant!(u16, U16),
        DType::F16 | DType::F32 => Ok(Quantization::identity()),
        other => Err(DecoderError::DtypeMismatch {
            expected: DType::I8,
            actual: other,
            role,
            level,
        }),
    }
}

/// Read per-channel quantization from the bound box tensor for DFL decode.
///
/// Returns `Ok(None)` when the tensor carries per-tensor quant or is a float
/// tensor (`F16`, `F32`). Returns `Ok(Some((scales, zps)))`, borrowed from
/// the tensor's quantization, when per-channel quant is present; an empty
/// `zps` slice means every zero point is 0. Returns `Err(QuantMissing)` when
/// no quantization is attached to an integer tensor.
pub(crate) fn box_per_channel_quant_from_tensor(
    t: &TensorDyn,
    level: usize,
) -> DecoderResult<Option<(&[f32], &[i32])>> {
    /// Borrow per-channel `(scales, zps)` from a `Quantization` if it is
    /// per-channel, otherwise return `None`. An empty `zps` means every zero
    /// point is 0.
    fn extract(q: &edgefirst_tensor::Quantization) -> Option<(&[f32], &[i32])> {
        if !q.is_per_channel() {
            return None;
        }
        Some((q.scale(), q.zero_point().unwrap_or(&[])))
    }
    macro_rules! quant {
        ($ty:ty, $dtype:ident) => {
            match t.as_typed::<$ty>().expect("dtype checked").quantization()? {
                Some(q) => Ok(extract(q)),
                None => Err(DecoderError::QuantMissing {
                    dtype: DType::$dtype,
                    role: "boxes",
                    level,
                }),
            }
        };
    }
    match t.dtype() {
        DType::I8 => quant!(i8, I8),
        DType::U8 => quant!(u8, U8),
        DType::I16 => quant!(i16, I16),
        DType::U16 => quant!(u16, U16),
        // Float tensors use the per-tensor (identity) path.
        DType::F16 | DType::F32 => Ok(None),
        other => Err(DecoderError::DtypeMismatch {
            expected: DType::I8,
            actual: other,
            role: "boxes",
            level,
        }),
    }
}

/// Find the first un-consumed input tensor matching `expected` shape.
/// Marks the matched tensor's index in `used` so subsequent calls skip it.
#[allow(dead_code)]
pub(crate) fn bind_one<'a>(
    inputs: &'a [&'a TensorDyn],
    used: &mut [bool],
    expected: &[usize],
    role: &'static str,
    level: usize,
) -> DecoderResult<&'a TensorDyn> {
    for (i, t) in inputs.iter().enumerate() {
        if !used[i] && t.shape() == expected {
            used[i] = true;
            return Ok(*t);
        }
    }
    Err(DecoderError::InvalidShape(format!(
        "per-scale {role} (level {level}): no remaining tensor matches {expected:?}"
    )))
}

/// Resolve all per-frame bindings for a given plan.
#[allow(dead_code)]
pub(crate) fn resolve_bindings<'a>(
    plan: &PerScalePlan,
    inputs: &'a [&'a TensorDyn],
) -> DecoderResult<FrameBindings<'a>> {
    let mut used = alloc::try_vec_filled(inputs.len(), false)?;
    let mut levels = alloc::try_vec_with_capacity(plan.levels.len())?;
    for (li, lvl) in plan.levels.iter().enumerate() {
        let boxes = bind_one(inputs, &mut used, &lvl.box_shape, "boxes", li)?;
        let scores = bind_one(inputs, &mut used, &lvl.score_shape, "scores", li)?;
        let mask_coefs = match &lvl.mc_shape {
            Some(s) => Some(bind_one(inputs, &mut used, s, "mask_coefs", li)?),
            None => None,
        };
        levels.push(LevelBindings {
            boxes,
            scores,
            mask_coefs,
        });
    }
    let protos = if let Some(s) = &plan.proto_shape {
        Some(bind_one(inputs, &mut used, s, "protos", 0)?)
    } else {
        None
    };
    Ok(FrameBindings { levels, protos })
}

use crate::per_scale::blocked::{gather_anchors_view, gather_range_view, Blocked};
use crate::per_scale::kernels::dispatch::TransposeDispatch;
use crate::per_scale::kernels::dispatch::{DstSliceMut, InputView};
use crate::per_scale::outputs::LayoutScratch;
use crate::per_scale::outputs::{
    boxes_level_slice_of, mask_coefs_level_slice_of, scores_level_slice_of, Buffer, BufferRef,
    DecodedOutputBuffers, DecodedOutputsRef,
};
use crate::per_scale::plan::Layout;
use crate::per_scale::prefilter::{
    gather_rows, raw_score_floor, select_anchors, select_anchors_blocked, LevelScratch,
    PACK_ANCHORS,
};
use crate::per_scale::score_lut::ScoreTable;
use edgefirst_kernels::prim::dfl_lut::DflExpTable;
use edgefirst_tensor::{CpuAccess, TensorMapTrait, TensorTrait};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Run the per-scale decode pipeline for one frame's inputs. Writes
/// into `buffers` and returns a borrowed view.
///
/// With a `score_threshold` the prefilter decodes only the anchors that
/// can reach it (see [`crate::per_scale::prefilter`]); frames it cannot
/// bound, such as float score tensors, are decoded densely.
#[allow(dead_code)]
pub(crate) fn run<'a>(
    plan: &PerScalePlan,
    buffers: &'a mut DecodedOutputBuffers,
    inputs: &[&TensorDyn],
    score_threshold: Option<f32>,
) -> DecoderResult<DecodedOutputsRef<'a>> {
    let _outer = tracing::trace_span!(
        "decoder.per_scale_run",
        n_levels = plan.levels.len(),
        encoding = ?plan.box_encoding,
        nc = plan.num_classes,
        nm = plan.num_mask_coefs,
    )
    .entered();
    let bind = {
        let _s = tracing::trace_span!("decoder.per_scale_run.resolve_bindings").entered();
        resolve_bindings(plan, inputs)?
    };

    // The dense NHWC and NC1HWC2 decode splits the levels into pieces for
    // the rayon pool; a plan with an NCHW level decodes its levels
    // sequentially.
    let mut dfl = std::mem::take(&mut buffers.dfl_tables);
    let mut score = std::mem::take(&mut buffers.score_tables);
    let levels = update_dfl_tables(plan, &bind, &mut dfl)
        .and_then(|()| update_score_tables(plan, &bind, &mut score))
        .and_then(|()| {
            let tables = LevelTables {
                dfl: &dfl,
                score: &score,
            };
            let kept = match score_threshold {
                Some(t) => run_levels_prefiltered(plan, &bind, buffers, tables, t)?,
                None => None,
            };
            Ok(match kept {
                Some(n) => n,
                None => {
                    let any_nchw = plan.levels.iter().any(|l| l.layout == Layout::Nchw);
                    if !any_nchw {
                        run_levels_parallel(plan, &bind, buffers, tables)?;
                    } else {
                        run_levels_sequential(plan, &bind, buffers, tables)?;
                    }
                    plan.total_anchors
                }
            })
        });
    buffers.dfl_tables = dfl;
    buffers.score_tables = score;
    let total_anchors = levels?;

    // Protos: a single tensor. NCHW and NC1HWC2 protos are copied into the
    // NHWC scratch before dequant.
    if let (Some(proto_input), Some(proto_dispatch)) = (bind.protos, plan.proto_dispatch) {
        let _s = tracing::trace_span!("decoder.per_scale_run.protos").entered();
        let q = quant_from_tensor(proto_input, "protos", 0)?;
        let proto_layout = plan.proto_layout.unwrap_or(Layout::Nhwc);
        let DecodedOutputBuffers {
            protos: ref mut proto_buf,
            layout_scratch,
            ..
        } = buffers;
        let dst = proto_buf
            .as_mut()
            .and_then(|a| a.as_slice_mut())
            .map(DstSliceMut::F32)
            .ok_or_else(|| {
                DecoderError::Internal(
                    "protos buffer absent but plan declared proto_dispatch".into(),
                )
            })?;
        if proto_layout != Layout::Nhwc {
            let nhwc = plan.proto_nhwc_shape.as_ref().ok_or_else(|| {
                DecoderError::Internal("non-NHWC protos but proto_nhwc_shape is None".into())
            })?;
            let (h, w, c) = (nhwc[1], nhwc[2], nhwc[3]);
            with_mapped_or_transposed_input(
                proto_input,
                "protos",
                0,
                proto_layout,
                h,
                w,
                c,
                layout_scratch,
                plan.transpose,
                |input| proto_dispatch.run(input, q, dst),
            )?;
        } else {
            with_mapped_input(proto_input, "protos", 0, |input| {
                proto_dispatch.run(input, q, dst)
            })?;
        }
    }

    Ok(make_outputs_ref(buffers, plan, total_anchors))
}

/// Point each level's DFL exp table at its box tensor's scale, when the box
/// kernel weighs bins through one. A table is rebuilt only when the scale
/// changes.
fn update_dfl_tables(
    plan: &PerScalePlan,
    bind: &FrameBindings<'_>,
    tables: &mut Vec<DflExpTable>,
) -> DecoderResult<()> {
    if !plan.box_dispatch.uses_exp_table() {
        return Ok(());
    }
    for (li, lvl_bind) in bind.levels.iter().enumerate() {
        let mut scale = quant_from_tensor(lvl_bind.boxes, "boxes", li)?.scale;
        if !DflExpTable::supports(scale) {
            // The box kernel falls back to the softmax; keep a valid table.
            scale = 1.0;
        }
        match tables.get_mut(li) {
            Some(t) => t.update(scale),
            None => alloc::try_push(tables, DflExpTable::new(scale))?,
        }
    }
    Ok(())
}

/// The per-level lookup tables of a frame.
#[derive(Clone, Copy)]
struct LevelTables<'a> {
    dfl: &'a [DflExpTable],
    score: &'a [ScoreTable],
}

/// Point each level's score table at its score tensor's dtype and quantization.
fn update_score_tables(
    plan: &PerScalePlan,
    bind: &FrameBindings<'_>,
    tables: &mut Vec<ScoreTable>,
) -> DecoderResult<()> {
    alloc::reserve_output(tables, bind.levels.len())?;
    tables.resize_with(bind.levels.len(), ScoreTable::default);
    for (li, (lvl_bind, table)) in bind.levels.iter().zip(tables.iter_mut()).enumerate() {
        let dtype = lvl_bind.scores.dtype();
        let q = match dtype {
            DType::I8 | DType::U8 => quant_from_tensor(lvl_bind.scores, "scores", li)?,
            _ => Quantization::identity(),
        };
        let Some(level) = plan.levels.get(li) else {
            continue;
        };
        table.update(plan, level, dtype, q)?;
    }
    Ok(())
}

/// Decode one level's scores: from its table when it has one, else with the score kernel.
fn run_score_kernel(
    plan: &PerScalePlan,
    table: Option<&ScoreTable>,
    input: InputView<'_>,
    q: Quantization,
    level: &crate::per_scale::plan::LevelPlan,
    dst: DstSliceMut<'_>,
) -> DecoderResult<()> {
    let dst = match table {
        Some(table) => match table.decode(&input, dst) {
            Some(dst) => dst,
            None => return Ok(()),
        },
        None => dst,
    };
    plan.score_dispatch.run(
        input,
        q,
        plan.num_classes,
        level,
        plan.score_activation,
        dst,
    )
}

/// Run the box kernel for one level, choosing the per-channel DFL kernel
/// when the box tensor carries per-channel quantization.
fn run_box_kernel(
    plan: &PerScalePlan,
    level: &crate::per_scale::plan::LevelPlan,
    boxes: &TensorDyn,
    li: usize,
    table: Option<&DflExpTable>,
    input: InputView<'_>,
    dst: DstSliceMut<'_>,
) -> DecoderResult<()> {
    if plan.box_encoding == crate::schema::BoxEncoding::Dfl {
        if let Some((scales, zps)) = box_per_channel_quant_from_tensor(boxes, li)? {
            return plan.box_per_channel.run(input, scales, zps, level, dst);
        }
    }
    let q = quant_from_tensor(boxes, "boxes", li)?;
    plan.box_dispatch.run(input, q, level, table, dst)
}

/// Prefiltered per-level loop: select the anchors whose raw scores can
/// reach `threshold`, gather their rows, and decode only those, packing
/// each level's survivors after the previous level's in the output
/// buffers. A level's tail (the anchors after its last whole
/// [`crate::per_scale::prefilter::PACK_ANCHORS`] group) is decoded whole after its packed survivors.
/// Returns the number of anchors decoded, or `None` (with the outputs
/// untouched) when the threshold cannot be mapped onto every level's raw
/// scores and the caller must decode densely.
///
/// Runs on the calling thread.
fn run_levels_prefiltered(
    plan: &PerScalePlan,
    bind: &FrameBindings<'_>,
    buffers: &mut DecodedOutputBuffers,
    tables: LevelTables<'_>,
    threshold: f32,
) -> DecoderResult<Option<usize>> {
    if buffers.prefilter.len() != plan.levels.len() {
        buffers.prefilter =
            alloc::try_collect_results(plan.levels.iter().map(LevelScratch::for_level))?;
    }
    for (li, lvl_bind) in bind.levels.iter().enumerate() {
        let dtype = lvl_bind.scores.dtype();
        if !matches!(dtype, DType::I8 | DType::U8 | DType::I16 | DType::U16) {
            return Ok(None);
        }
        let q = quant_from_tensor(lvl_bind.scores, "scores", li)?;
        let floor = raw_score_floor(
            &mut buffers.prefilter[li],
            &plan.score_dispatch,
            dtype,
            plan.out_dtype,
            q,
            plan.score_activation,
            threshold,
        )?;
        match floor {
            Some(floor) => buffers.prefilter[li].frame_floor = (q, floor),
            None => return Ok(None),
        }
    }
    // Checks the declared read access of every level's boxes and mask
    // coefficients up front.
    for lvl_bind in &bind.levels {
        lvl_bind.boxes.cpu_access().require(CpuAccess::Read)?;
        if let Some(mc) = lvl_bind.mask_coefs {
            mc.cpu_access().require(CpuAccess::Read)?;
        }
    }

    let _span = tracing::trace_span!(
        "decoder.per_scale_run.prefilter",
        threshold,
        kept = tracing::field::Empty,
    )
    .entered();
    let DecodedOutputBuffers {
        boxes,
        scores,
        mask_coefs,
        layout_scratch,
        prefilter,
        ..
    } = buffers;

    let nc = plan.num_classes;
    let nm = plan.num_mask_coefs;
    let mut offset = 0;
    for (li, lvl_bind) in bind.levels.iter().enumerate() {
        let lvl = &plan.levels[li];
        let scratch = &mut prefilter[li];
        let (score_q, floor) = scratch.frame_floor;
        let body = scratch.body;
        let tail = scratch.tail.w;
        let _level_span = tracing::trace_span!(
            "decoder.per_scale_run.level",
            li = li,
            stride = lvl.stride,
            anchors = lvl.h * lvl.w,
            kept = tracing::field::Empty,
        )
        .entered();

        with_level_rows(
            lvl_bind.scores,
            "scores",
            li,
            lvl.layout,
            lvl.h,
            lvl.w,
            nc,
            layout_scratch,
            plan.transpose,
            |input| {
                input.select(nc, body, floor, &mut scratch.anchors, &plan.cpu_features)?;
                let kept = scratch.pack(lvl)?;
                if kept > 0 {
                    let packed = input.gather(nc, &scratch.anchors, &mut scratch.scores)?;
                    let dst = scores_level_slice_of(scores, offset, scratch.anchors.len(), nc);
                    let table = tables.score.get(li);
                    run_score_kernel(plan, table, packed, score_q, &scratch.plan, dst)?;
                }
                if tail > 0 {
                    let dst = scores_level_slice_of(scores, offset + kept, tail, nc);
                    let rows = input.range(body, tail, nc, &mut scratch.scores)?;
                    let table = tables.score.get(li);
                    run_score_kernel(plan, table, rows, score_q, &scratch.tail, dst)?;
                }
                Ok(())
            },
        )?;
        let kept = scratch.kept;
        let k = kept + tail;
        _level_span.record("kept", k);
        if k == 0 {
            continue;
        }
        let packed_len = scratch.anchors.len();

        let box_channels = box_channel_count_for_level(lvl);
        with_level_rows(
            lvl_bind.boxes,
            "boxes",
            li,
            lvl.layout,
            lvl.h,
            lvl.w,
            box_channels,
            layout_scratch,
            plan.transpose,
            |input| {
                if kept > 0 {
                    let packed =
                        input.gather(box_channels, &scratch.anchors, &mut scratch.boxes)?;
                    let dst = boxes_level_slice_of(boxes, offset, packed_len);
                    let table = tables.dfl.get(li);
                    run_box_kernel(plan, &scratch.plan, lvl_bind.boxes, li, table, packed, dst)?;
                }
                if tail > 0 {
                    let rows = input.range(body, tail, box_channels, &mut scratch.boxes)?;
                    let dst = boxes_level_slice_of(boxes, offset + kept, tail);
                    let table = tables.dfl.get(li);
                    run_box_kernel(plan, &scratch.tail, lvl_bind.boxes, li, table, rows, dst)?;
                }
                Ok(())
            },
        )?;

        if let (Some(mc_input), Some(mc_dispatch), Some(mc_buf)) =
            (lvl_bind.mask_coefs, plan.mc_dispatch, mask_coefs.as_mut())
        {
            if nm > 0 {
                let q = quant_from_tensor(mc_input, "mask_coefs", li)?;
                with_level_rows(
                    mc_input,
                    "mask_coefs",
                    li,
                    lvl.layout,
                    lvl.h,
                    lvl.w,
                    nm,
                    layout_scratch,
                    plan.transpose,
                    |input| {
                        if kept > 0 {
                            let packed =
                                input.gather(nm, &scratch.anchors, &mut scratch.mask_coefs)?;
                            let dst = mask_coefs_level_slice_of(mc_buf, offset, packed_len, nm);
                            mc_dispatch.run(packed, q, nm, &scratch.plan, dst)?;
                        }
                        if tail > 0 {
                            let rows = input.range(body, tail, nm, &mut scratch.mask_coefs)?;
                            let dst = mask_coefs_level_slice_of(mc_buf, offset + kept, tail, nm);
                            mc_dispatch.run(rows, q, nm, &scratch.tail, dst)?;
                        }
                        Ok(())
                    },
                )?;
            }
        }
        offset += k;
    }
    _span.record("kept", offset);
    Ok(Some(offset))
}

/// Sequential per-level loop (NCHW path: `layout_scratch` is shared).
fn run_levels_sequential(
    plan: &PerScalePlan,
    bind: &FrameBindings<'_>,
    buffers: &mut DecodedOutputBuffers,
    tables: LevelTables<'_>,
) -> DecoderResult<()> {
    // Each iteration maps the level's bound tensors. NCHW children are
    // transposed into `buffers.layout_scratch` and read as NHWC.
    for (li, lvl_bind) in bind.levels.iter().enumerate() {
        let lvl = &plan.levels[li];
        let _level_span = tracing::trace_span!(
            "decoder.per_scale_run.level",
            li = li,
            stride = lvl.stride,
            h = lvl.h,
            w = lvl.w,
            anchors = lvl.h * lvl.w,
            layout = ?lvl.layout,
        )
        .entered();
        let DecodedOutputBuffers {
            boxes,
            scores,
            mask_coefs,
            layout_scratch,
            ..
        } = buffers;

        // Boxes: DFL or LTRB depending on plan.box_encoding.
        {
            let _s = tracing::trace_span!("decoder.per_scale_run.level.boxes", encoding = ?plan.box_encoding)
                .entered();
            let dst = boxes_level_slice_of(boxes, lvl.anchor_offset, lvl.h * lvl.w);
            let box_channels = box_channel_count_for_level(lvl);
            if plan.box_encoding == crate::schema::BoxEncoding::Dfl {
                match box_per_channel_quant_from_tensor(lvl_bind.boxes, li)? {
                    Some((scales, zps)) => {
                        with_mapped_or_transposed_input(
                            lvl_bind.boxes,
                            "boxes",
                            li,
                            lvl.layout,
                            lvl.h,
                            lvl.w,
                            box_channels,
                            layout_scratch,
                            plan.transpose,
                            |input| plan.box_per_channel.run(input, scales, zps, lvl, dst),
                        )?;
                    }
                    None => {
                        // Per-tensor fallback (tensor has per-tensor quant or is float).
                        let q = quant_from_tensor(lvl_bind.boxes, "boxes", li)?;
                        with_mapped_or_transposed_input(
                            lvl_bind.boxes,
                            "boxes",
                            li,
                            lvl.layout,
                            lvl.h,
                            lvl.w,
                            box_channels,
                            layout_scratch,
                            plan.transpose,
                            |input| {
                                plan.box_dispatch
                                    .run(input, q, lvl, tables.dfl.get(li), dst)
                            },
                        )?;
                    }
                }
            } else {
                let q = quant_from_tensor(lvl_bind.boxes, "boxes", li)?;
                with_mapped_or_transposed_input(
                    lvl_bind.boxes,
                    "boxes",
                    li,
                    lvl.layout,
                    lvl.h,
                    lvl.w,
                    box_channels,
                    layout_scratch,
                    plan.transpose,
                    |input| {
                        plan.box_dispatch
                            .run(input, q, lvl, tables.dfl.get(li), dst)
                    },
                )?;
            }
        }

        // Scores: dequant + optional sigmoid.
        {
            let _s = tracing::trace_span!("decoder.per_scale_run.level.scores", activation = ?plan.score_activation).entered();
            let q = quant_from_tensor(lvl_bind.scores, "scores", li)?;
            let dst =
                scores_level_slice_of(scores, lvl.anchor_offset, lvl.h * lvl.w, plan.num_classes);
            with_mapped_or_transposed_input(
                lvl_bind.scores,
                "scores",
                li,
                lvl.layout,
                lvl.h,
                lvl.w,
                plan.num_classes,
                layout_scratch,
                plan.transpose,
                |input| run_score_kernel(plan, tables.score.get(li), input, q, lvl, dst),
            )?;
        }

        // Mask coefs: dequant.
        if let (Some(mc_input), Some(mc_dispatch), Some(num_mc_gt0)) = (
            lvl_bind.mask_coefs,
            plan.mc_dispatch,
            Some(plan.num_mask_coefs).filter(|&n| n > 0),
        ) {
            let _s = tracing::trace_span!("decoder.per_scale_run.level.mask_coefs").entered();
            let q = quant_from_tensor(mc_input, "mask_coefs", li)?;
            let mc_buf = mask_coefs.as_mut().ok_or_else(|| {
                DecoderError::Internal(
                    "mask_coefs buffer absent but plan declared mc_dispatch".into(),
                )
            })?;
            let dst =
                mask_coefs_level_slice_of(mc_buf, lvl.anchor_offset, lvl.h * lvl.w, num_mc_gt0);
            with_mapped_or_transposed_input(
                mc_input,
                "mask_coefs",
                li,
                lvl.layout,
                lvl.h,
                lvl.w,
                num_mc_gt0,
                layout_scratch,
                plan.transpose,
                |input| mc_dispatch.run(input, q, num_mc_gt0, lvl, dst),
            )?;
        }
    }
    Ok(())
}

/// Frames with fewer anchors than this decode on the calling thread.
const PARALLEL_MIN_ANCHORS: usize = 2048;

/// The largest piece of an NC1HWC2 level, in anchors: a multiple of
/// [`PACK_ANCHORS`]. Each piece's rows are copied into a per-thread tile
/// before its kernels run.
const TILE_ANCHORS: usize = 128;

/// A run of one level's anchors, decoded as one task of the dense parallel
/// path. `start` is a multiple of [`PACK_ANCHORS`].
#[derive(Debug)]
pub(crate) struct Piece {
    level: usize,
    start: usize,
    /// The level's plan cut down to the piece's anchors.
    plan: crate::per_scale::plan::LevelPlan,
}

/// The pieces of every level for `threads` rayon threads, in anchor order.
/// Each level is cut into pieces of about `total / (2 * threads)` anchors;
/// a single thread takes each level whole. NC1HWC2 pieces are at most
/// [`TILE_ANCHORS`] long.
///
/// # Errors
///
/// [`DecoderError::AllocationFailed`] when the pieces cannot be allocated.
pub(crate) fn split_into_pieces(plan: &PerScalePlan, threads: usize) -> DecoderResult<Vec<Piece>> {
    let target = plan
        .total_anchors
        .div_ceil(2 * threads.max(1))
        .next_multiple_of(PACK_ANCHORS);
    let mut pieces = Vec::new();
    for (li, lvl) in plan.levels.iter().enumerate() {
        let n = lvl.h * lvl.w;
        let count = if threads > 1 {
            (n + target / 2) / target
        } else {
            1
        };
        let mut len = n.div_ceil(count.max(1)).next_multiple_of(PACK_ANCHORS);
        if lvl.layout == Layout::Nc1hwc2 {
            len = len.min(TILE_ANCHORS);
        }
        let mut start = 0;
        while start < n {
            let end = (start + len).min(n);
            alloc::try_push(
                &mut pieces,
                Piece {
                    level: li,
                    start,
                    plan: crate::per_scale::plan::LevelPlan {
                        stride: lvl.stride,
                        h: 1,
                        w: end - start,
                        reg_max: lvl.reg_max,
                        anchor_offset: lvl.anchor_offset + start,
                        grid_x: alloc::try_to_vec(&lvl.grid_x[start..end])?.into_boxed_slice(),
                        grid_y: alloc::try_to_vec(&lvl.grid_y[start..end])?.into_boxed_slice(),
                        box_shape: lvl.box_shape.clone(),
                        score_shape: lvl.score_shape.clone(),
                        mc_shape: lvl.mc_shape.clone(),
                        layout: Layout::Nhwc,
                    },
                },
            )?;
            start = end;
        }
    }
    Ok(pieces)
}

/// One level's inputs, mapped for the duration of a frame.
struct LevelMaps<'a> {
    boxes: MappedInput<'a>,
    scores: MappedInput<'a>,
    mask_coefs: Option<MappedInput<'a>>,
}

/// One piece's work: its outputs and the inputs it reads.
struct PieceWork<'p, 'o> {
    piece: &'p Piece,
    boxes: DstSliceMut<'o>,
    scores: DstSliceMut<'o>,
    mask_coefs: Option<DstSliceMut<'o>>,
}

/// Dense loop for NHWC and NC1HWC2 levels. Every input is mapped once on
/// the calling thread and the levels are decoded in [`Piece`]s, on the rayon
/// pool when the frame has at least [`PARALLEL_MIN_ANCHORS`] anchors. An
/// NC1HWC2 piece's rows are copied into the tile of the thread decoding it.
fn run_levels_parallel(
    plan: &PerScalePlan,
    bind: &FrameBindings<'_>,
    buffers: &mut DecodedOutputBuffers,
    tables: LevelTables<'_>,
) -> DecoderResult<()> {
    let threads = if plan.total_anchors < PARALLEL_MIN_ANCHORS {
        1
    } else {
        rayon::current_num_threads()
    };
    if buffers.pieces.0 != threads {
        buffers.pieces = (threads, split_into_pieces(plan, threads)?);
    }
    let blocked = plan.levels.iter().any(|l| l.layout == Layout::Nc1hwc2);
    if blocked && buffers.tiles.len() != threads {
        buffers.tiles =
            alloc::try_collect((0..threads).map(|_| Mutex::new(LayoutScratch::default())))?;
    }
    let maps = alloc::try_collect_results(bind.levels.iter().enumerate().map(|(li, lvl_bind)| {
        Ok(LevelMaps {
            boxes: map_input(lvl_bind.boxes, "boxes", li)?,
            scores: map_input(lvl_bind.scores, "scores", li)?,
            mask_coefs: match (lvl_bind.mask_coefs, plan.num_mask_coefs) {
                (Some(mc), nm) if nm > 0 => Some(map_input(mc, "mask_coefs", li)?),
                _ => None,
            },
        })
    }))?;

    let DecodedOutputBuffers {
        boxes,
        scores,
        mask_coefs,
        pieces,
        tiles,
        ..
    } = buffers;
    let pieces = &pieces.1;
    let tiles = &tiles[..];
    let spans = |per_anchor: usize| -> DecoderResult<Vec<(usize, usize)>> {
        alloc::try_collect(
            pieces
                .iter()
                .map(|p| (p.plan.anchor_offset * per_anchor, p.plan.w * per_anchor)),
        )
    };
    let nm = plan.num_mask_coefs;
    let box_dsts = split_buffer_into_levels(boxes, &spans(4)?)?;
    let score_dsts = split_buffer_into_levels(scores, &spans(plan.num_classes)?)?;
    let mut mc_dsts = match mask_coefs.as_mut() {
        Some(mc) if nm > 0 => alloc::try_collect(
            split_buffer_into_levels(mc, &spans(nm)?)?
                .into_iter()
                .map(Some),
        )?,
        _ => Vec::new(),
    };
    alloc::reserve_output(&mut mc_dsts, pieces.len())?;
    mc_dsts.resize_with(pieces.len(), || None);
    let work: Vec<PieceWork<'_, '_>> = alloc::try_collect(
        pieces
            .iter()
            .zip(box_dsts)
            .zip(score_dsts)
            .zip(mc_dsts)
            .map(|(((piece, boxes), scores), mask_coefs)| PieceWork {
                piece,
                boxes,
                scores,
                mask_coefs,
            }),
    )?;

    let run = |w: PieceWork<'_, '_>| {
        let li = w.piece.level;
        let tables = (tables.dfl.get(li), tables.score.get(li));
        decode_piece(plan, &bind.levels[li], &maps[li], tables, tiles, w)
    };
    if threads == 1 {
        work.into_iter().try_for_each(run)
    } else {
        use rayon::prelude::*;
        work.into_par_iter().try_for_each(run)
    }
}

/// The tile of the calling thread.
fn lock_tile(tiles: &[Mutex<LayoutScratch>]) -> DecoderResult<MutexGuard<'_, LayoutScratch>> {
    let i = rayon::current_thread_index().unwrap_or(0) % tiles.len().max(1);
    let tile = tiles
        .get(i)
        .ok_or_else(|| DecoderError::Internal("nc1hwc2 level without tile scratch".into()))?;
    Ok(tile.lock().unwrap_or_else(PoisonError::into_inner))
}

/// One role's rows of `piece`, `row` elements per anchor: a slice of an
/// NHWC input, or with a `tile`, the piece's anchors of the NC1HWC2 input of
/// `shape` copied into it.
#[allow(clippy::too_many_arguments)]
fn piece_rows<'v>(
    map: &'v MappedInput<'_>,
    shape: &[usize],
    anchors: usize,
    piece: &Piece,
    row: usize,
    tile: Option<&'v mut LayoutScratch>,
    role: &'static str,
    level: usize,
) -> DecoderResult<InputView<'v>> {
    let view = map.view();
    match tile {
        None => {
            let start = piece.start * row;
            Ok(view.slice(start..start + piece.plan.w * row))
        }
        Some(tile) => {
            let g = Blocked::new(shape, anchors, row, view.len(), role, level)?;
            gather_range_view(&view, g, piece.start, piece.plan.w, row, tile)
        }
    }
}

/// Box, score and mask-coefficient decode of one [`Piece`].
fn decode_piece(
    plan: &PerScalePlan,
    lvl_bind: &LevelBindings<'_>,
    maps: &LevelMaps<'_>,
    (table, score_table): (Option<&DflExpTable>, Option<&ScoreTable>),
    tiles: &[Mutex<LayoutScratch>],
    work: PieceWork<'_, '_>,
) -> DecoderResult<()> {
    let PieceWork {
        piece,
        boxes,
        scores,
        mask_coefs,
    } = work;
    let (li, lvl) = (piece.level, &piece.plan);
    let level = &plan.levels[li];
    let anchors = level.h * level.w;
    let mut tile = match level.layout {
        Layout::Nc1hwc2 => Some(lock_tile(tiles)?),
        Layout::Nhwc | Layout::Nchw => None,
    };
    let _span = tracing::trace_span!(
        "decoder.per_scale_run.level",
        li = li,
        start = piece.start,
        anchors = lvl.w,
    )
    .entered();
    {
        let _s = tracing::trace_span!("decoder.per_scale_run.level.boxes", encoding = ?plan.box_encoding)
            .entered();
        let input = piece_rows(
            &maps.boxes,
            &level.box_shape,
            anchors,
            piece,
            box_channel_count_for_level(lvl),
            tile.as_deref_mut(),
            "boxes",
            li,
        )?;
        run_box_kernel(plan, lvl, lvl_bind.boxes, li, table, input, boxes)?;
    }
    {
        let _s = tracing::trace_span!("decoder.per_scale_run.level.scores", activation = ?plan.score_activation)
            .entered();
        let q = quant_from_tensor(lvl_bind.scores, "scores", li)?;
        let input = piece_rows(
            &maps.scores,
            &level.score_shape,
            anchors,
            piece,
            plan.num_classes,
            tile.as_deref_mut(),
            "scores",
            li,
        )?;
        run_score_kernel(plan, score_table, input, q, lvl, scores)?;
    }
    if let (Some(mc_input), Some(mc_map), Some(mc_dispatch), Some(dst)) = (
        lvl_bind.mask_coefs,
        maps.mask_coefs.as_ref(),
        plan.mc_dispatch,
        mask_coefs,
    ) {
        let _s = tracing::trace_span!("decoder.per_scale_run.level.mask_coefs").entered();
        let q = quant_from_tensor(mc_input, "mask_coefs", li)?;
        let nm = plan.num_mask_coefs;
        let mc_shape = level.mc_shape.as_deref().unwrap_or_default();
        let input = piece_rows(
            mc_map,
            mc_shape,
            anchors,
            piece,
            nm,
            tile.as_deref_mut(),
            "mask_coefs",
            li,
        )?;
        mc_dispatch.run(input, q, nm, lvl, dst)?;
    }
    Ok(())
}

/// Split a `Buffer` into N disjoint sub-views, one per level. The
/// `(start, len)` spans must be in increasing order and must lie
/// fully inside the buffer (caller's responsibility).
fn split_buffer_into_levels<'a>(
    buf: &'a mut crate::per_scale::outputs::Buffer,
    spans: &[(usize, usize)],
) -> DecoderResult<Vec<crate::per_scale::kernels::dispatch::DstSliceMut<'a>>> {
    use crate::per_scale::kernels::dispatch::DstSliceMut;
    use crate::per_scale::outputs::Buffer;
    let mut out = alloc::try_vec_with_capacity(spans.len())?;
    match buf {
        Buffer::F32(v) => {
            let mut remaining: &mut [f32] = v.as_mut_slice();
            let mut cursor = 0usize;
            for &(start, len) in spans {
                let skip = start - cursor;
                let (_, after_skip) = remaining.split_at_mut(skip);
                let (chunk, rest) = after_skip.split_at_mut(len);
                out.push(DstSliceMut::F32(chunk));
                remaining = rest;
                cursor = start + len;
            }
        }
        Buffer::F16(v) => {
            let mut remaining: &mut [half::f16] = v.as_mut_slice();
            let mut cursor = 0usize;
            for &(start, len) in spans {
                let skip = start - cursor;
                let (_, after_skip) = remaining.split_at_mut(skip);
                let (chunk, rest) = after_skip.split_at_mut(len);
                out.push(DstSliceMut::F16(chunk));
                remaining = rest;
                cursor = start + len;
            }
        }
    }
    Ok(out)
}

/// Compute box-channel count for a level for the transpose dispatcher.
///
/// DFL: `4 * reg_max` (boxes carry the raw DFL bin distributions).
/// LTRB / Direct: 4 (boxes carry the four LTRB grid-unit distances directly).
fn box_channel_count_for_level(lvl: &crate::per_scale::plan::LevelPlan) -> usize {
    4 * lvl.reg_max
}

/// Map a `TensorDyn`'s underlying slice. If the level's layout is NCHW,
/// transpose it into the appropriate per-dtype scratch in
/// `layout_scratch` and pass an NHWC `InputView` over the scratch to
/// the closure; an NC1HWC2 input's `c` logical channels are copied into it
/// the same way. NHWC inputs pass through unchanged.
///
/// The transpose is the plan's [`TransposeDispatch`]: NEON on NEON tiers, the element loop on
/// the scalar tier.
#[allow(clippy::too_many_arguments)]
fn with_mapped_or_transposed_input<F>(
    t: &TensorDyn,
    role: &'static str,
    level: usize,
    layout: Layout,
    h: usize,
    w: usize,
    c: usize,
    scratch: &mut LayoutScratch,
    transpose: TransposeDispatch,
    f: F,
) -> DecoderResult<()>
where
    F: FnOnce(InputView<'_>) -> DecoderResult<()>,
{
    match layout {
        Layout::Nhwc => return with_mapped_input(t, role, level, f),
        Layout::Nc1hwc2 => {
            let anchors = alloc::mul(h, w)?;
            let m = map_input(t, role, level)?;
            let view = m.view();
            let g = Blocked::new(t.shape(), anchors, c, view.len(), role, level)?;
            return f(gather_range_view(&view, g, 0, anchors, c, scratch)?);
        }
        Layout::Nchw => {}
    }

    // NCHW path: read source bytes via TensorMap, transpose into the
    // per-dtype scratch, and pass an InputView over the scratch.
    reject_padded_input(t, role, level)?;
    let n = alloc::mul(alloc::mul(h, w)?, c)?;
    let map_fail = |e: edgefirst_tensor::Error| map_failure(e, role, level);
    macro_rules! nchw {
        ($ty:ty, $ensure:ident, $variant:ident) => {{
            let tensor = t.as_typed::<$ty>().expect("dtype checked");
            let m = tensor.map_read().map_err(map_fail)?;
            let src = m.as_slice();
            if src.len() != n {
                return Err(DecoderError::InvalidShape(format!(
                    "{role} (level {level}): NCHW src len {} != h*w*c {n}",
                    src.len()
                )));
            }
            let dst = scratch.$ensure(n)?;
            transpose.run(src, h, w, c, dst);
            f(InputView::$variant(dst))
        }};
    }
    match t.dtype() {
        DType::I8 => nchw!(i8, ensure_i8, I8),
        DType::U8 => nchw!(u8, ensure_u8, U8),
        DType::I16 => nchw!(i16, ensure_i16, I16),
        DType::U16 => nchw!(u16, ensure_u16, U16),
        DType::F16 => nchw!(half::f16, ensure_f16, F16),
        DType::F32 => nchw!(f32, ensure_f32, F32),
        other => Err(DecoderError::DtypeMismatch {
            expected: edgefirst_tensor::DType::I8,
            actual: other,
            role,
            level,
        }),
    }
}

/// A level input as the prefilter reads it: NHWC rows, or an NC1HWC2
/// tensor read in place.
#[derive(Clone, Copy)]
enum LevelRows<'v> {
    Nhwc(InputView<'v>),
    Blocked(InputView<'v>, Blocked),
}

impl<'v> LevelRows<'v> {
    /// The anchors of `0..body` with a raw score at or above `floor`, into
    /// `anchors`; see [`select_anchors`].
    fn select(
        &self,
        nc: usize,
        body: usize,
        floor: i32,
        anchors: &mut Vec<u32>,
        features: &crate::per_scale::kernels::CpuFeatures,
    ) -> DecoderResult<()> {
        match self {
            LevelRows::Nhwc(v) => {
                select_anchors(&v.slice(0..body * nc), nc, floor, anchors, features)
            }
            LevelRows::Blocked(v, g) => select_anchors_blocked(v, *g, nc, body, floor, anchors),
        }
    }

    /// The `row`-element rows of `anchors`, packed into `scratch`.
    fn gather<'s>(
        &self,
        row: usize,
        anchors: &[u32],
        scratch: &'s mut LayoutScratch,
    ) -> DecoderResult<InputView<'s>> {
        match self {
            LevelRows::Nhwc(v) => gather_rows(v, row, anchors, scratch),
            LevelRows::Blocked(v, g) => gather_anchors_view(v, *g, anchors, row, scratch),
        }
    }

    /// The `row`-element rows of anchors `start .. start + n`: a slice of
    /// NHWC rows, or NC1HWC2 rows copied into `scratch`.
    fn range<'s>(
        &self,
        start: usize,
        n: usize,
        row: usize,
        scratch: &'s mut LayoutScratch,
    ) -> DecoderResult<InputView<'s>>
    where
        'v: 's,
    {
        match self {
            LevelRows::Nhwc(v) => Ok(v.slice(start * row..(start + n) * row)),
            LevelRows::Blocked(v, g) => gather_range_view(v, *g, start, n, row, scratch),
        }
    }
}

/// [`with_mapped_or_transposed_input`] for the prefilter: an NC1HWC2 input
/// is mapped and handed over in place.
#[allow(clippy::too_many_arguments)]
fn with_level_rows<F>(
    t: &TensorDyn,
    role: &'static str,
    level: usize,
    layout: Layout,
    h: usize,
    w: usize,
    c: usize,
    scratch: &mut LayoutScratch,
    transpose: TransposeDispatch,
    f: F,
) -> DecoderResult<()>
where
    F: FnOnce(LevelRows<'_>) -> DecoderResult<()>,
{
    match layout {
        Layout::Nc1hwc2 => {
            let m = map_input(t, role, level)?;
            let view = m.view();
            let g = Blocked::new(t.shape(), alloc::mul(h, w)?, c, view.len(), role, level)?;
            f(LevelRows::Blocked(view, g))
        }
        Layout::Nhwc | Layout::Nchw => with_mapped_or_transposed_input(
            t,
            role,
            level,
            layout,
            h,
            w,
            c,
            scratch,
            transpose,
            |v| f(LevelRows::Nhwc(v)),
        ),
    }
}

/// Refuse an input whose rows carry a padded pitch.
fn reject_padded_input(t: &TensorDyn, role: &'static str, level: usize) -> DecoderResult<()> {
    match crate::decoder::tensor_bridge::padded_strides(t)? {
        None => Ok(()),
        Some(_) => Err(DecoderError::NotSupported(format!(
            "{role} (level {level}): per-scale decode requires a tightly packed input, \
             got row stride {:?} for shape {:?}",
            t.row_stride(),
            t.shape()
        ))),
    }
}

/// The error for a failed input map of `role` at `level`.
fn map_failure(e: edgefirst_tensor::Error, role: &str, level: usize) -> DecoderError {
    DecoderError::from_map(e, |e| {
        DecoderError::Internal(format!("tensor map failed for {role} (level {level}): {e}"))
    })
}

/// A tensor mapped read-only, holding its map for as long as it lives.
enum MappedInput<'a> {
    I8(edgefirst_tensor::HostView<'a, i8>),
    U8(edgefirst_tensor::HostView<'a, u8>),
    I16(edgefirst_tensor::HostView<'a, i16>),
    U16(edgefirst_tensor::HostView<'a, u16>),
    F16(edgefirst_tensor::HostView<'a, half::f16>),
    F32(edgefirst_tensor::HostView<'a, f32>),
}

impl MappedInput<'_> {
    fn view(&self) -> InputView<'_> {
        match self {
            MappedInput::I8(m) => InputView::I8(m.as_slice()),
            MappedInput::U8(m) => InputView::U8(m.as_slice()),
            MappedInput::I16(m) => InputView::I16(m.as_slice()),
            MappedInput::U16(m) => InputView::U16(m.as_slice()),
            MappedInput::F16(m) => InputView::F16(m.as_slice()),
            MappedInput::F32(m) => InputView::F32(m.as_slice()),
        }
    }
}

/// Map a `TensorDyn` read-only as an [`InputView`] source.
fn map_input<'a>(
    t: &'a TensorDyn,
    role: &'static str,
    level: usize,
) -> DecoderResult<MappedInput<'a>> {
    reject_padded_input(t, role, level)?;
    macro_rules! mapped {
        ($ty:ty, $variant:ident) => {{
            let tensor = t.as_typed::<$ty>().expect("dtype checked");
            let m = tensor.map_read().map_err(|e| map_failure(e, role, level))?;
            Ok(MappedInput::$variant(m))
        }};
    }
    match t.dtype() {
        DType::I8 => mapped!(i8, I8),
        DType::U8 => mapped!(u8, U8),
        DType::I16 => mapped!(i16, I16),
        DType::U16 => mapped!(u16, U16),
        DType::F16 => mapped!(half::f16, F16),
        DType::F32 => mapped!(f32, F32),
        other => Err(DecoderError::DtypeMismatch {
            expected: edgefirst_tensor::DType::I8,
            actual: other,
            role,
            level,
        }),
    }
}

/// Map a `TensorDyn`'s underlying slice read-only and call the closure with
/// an `InputView`. The map is dropped when the closure returns.
fn with_mapped_input<F>(t: &TensorDyn, role: &'static str, level: usize, f: F) -> DecoderResult<()>
where
    F: FnOnce(InputView<'_>) -> DecoderResult<()>,
{
    f(map_input(t, role, level)?.view())
}

/// Build a `DecodedOutputsRef` borrowing the first `total_anchors`
/// anchors of the buffers.
fn make_outputs_ref<'a>(
    buffers: &'a DecodedOutputBuffers,
    plan: &PerScalePlan,
    total_anchors: usize,
) -> DecodedOutputsRef<'a> {
    let prefix = |b: &'a Buffer, per_anchor: usize| match b {
        Buffer::F32(v) => BufferRef::F32(&v[..total_anchors * per_anchor]),
        Buffer::F16(v) => BufferRef::F16(&v[..total_anchors * per_anchor]),
    };
    let boxes = prefix(&buffers.boxes, 4);
    let scores = prefix(&buffers.scores, plan.num_classes);
    let mask_coefs = buffers.mask_coefs.as_ref().and_then(|b| match b {
        Buffer::F32(v) => v.get(..total_anchors * plan.num_mask_coefs),
        Buffer::F16(_) => None,
    });
    let protos = buffers.protos.as_ref().map(|p| p.view());
    DecodedOutputsRef {
        boxes,
        scores,
        mask_coefs,
        protos,
        total_anchors,
        num_classes: plan.num_classes,
        num_mask_coefs: plan.num_mask_coefs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use edgefirst_tensor::{Tensor, TensorMemory};

    /// Build a small TensorDyn with the given shape and dtype.
    fn mk_i8_tensor(shape: &[usize]) -> TensorDyn {
        let t = Tensor::<i8>::new(shape, Some(TensorMemory::Mem), None).unwrap();
        t.into()
    }

    fn mk_f32_tensor(shape: &[usize]) -> TensorDyn {
        let t = Tensor::<f32>::new(shape, Some(TensorMemory::Mem), None).unwrap();
        t.into()
    }

    #[test]
    fn quant_from_tensor_returns_identity_for_float() {
        let t = mk_f32_tensor(&[1, 2, 2, 4]);
        let q = quant_from_tensor(&t, "boxes", 0).unwrap();
        assert_eq!(q, Quantization::identity());
    }

    #[test]
    fn quant_from_tensor_errors_for_unattached_int8() {
        let t = mk_i8_tensor(&[1, 2, 2, 4]);
        let r = quant_from_tensor(&t, "boxes", 0);
        assert!(matches!(
            r,
            Err(DecoderError::QuantMissing {
                dtype: DType::I8,
                ..
            })
        ));
    }

    #[test]
    fn quant_from_tensor_reads_attached_int8() {
        use edgefirst_tensor::Quantization as TQ;
        let mut t = Tensor::<i8>::new(&[1, 2, 2, 4], Some(TensorMemory::Mem), None).unwrap();
        t.set_quantization(TQ::per_tensor(0.1, -10)).unwrap();
        let dyn_t: TensorDyn = t.into();
        let q = quant_from_tensor(&dyn_t, "boxes", 0).unwrap();
        assert!((q.scale - 0.1).abs() < 1e-7);
        assert_eq!(q.zero_point, -10);
    }

    /// `bind_one` errors when no remaining tensor matches the requested shape.
    #[test]
    fn bind_one_errors_on_no_shape_match() {
        let t1 = mk_f32_tensor(&[1, 1, 1, 4]);
        let inputs = vec![&t1];
        let mut used = vec![false];
        let r = bind_one(&inputs, &mut used, &[1, 99, 99, 4], "boxes", 0);
        assert!(r.is_err());
    }

    /// `bind_one` consumes the first match; the second call won't reuse it.
    #[test]
    fn bind_one_consumes_match_via_used_array() {
        let t1 = mk_f32_tensor(&[1, 2, 2, 4]);
        let t2 = mk_f32_tensor(&[1, 2, 2, 4]); // same shape as t1
        let inputs = vec![&t1, &t2];
        let mut used = vec![false; 2];

        let r1 = bind_one(&inputs, &mut used, &[1, 2, 2, 4], "boxes", 0);
        assert!(r1.is_ok());
        assert_eq!(used, vec![true, false]);

        let r2 = bind_one(&inputs, &mut used, &[1, 2, 2, 4], "scores", 0);
        assert!(r2.is_ok());
        assert_eq!(used, vec![true, true]);

        let r3 = bind_one(&inputs, &mut used, &[1, 2, 2, 4], "mc", 0);
        assert!(r3.is_err()); // none left
    }

    #[test]
    fn run_smoke_test_constructs_decoder_with_correctly_sized_buffers() {
        use crate::per_scale::DecodeDtype;
        use crate::per_scale::PerScaleDecoder;
        use crate::schema::SchemaV2;

        let json =
            edgefirst_bench::testdata::read_to_string("per_scale/synthetic_yolov8n_schema.json");
        let schema: SchemaV2 = serde_json::from_str(&json).unwrap();
        let plan = PerScalePlan::try_from_schema(&schema, DecodeDtype::F32)
            .unwrap()
            .unwrap();

        let decoder = PerScaleDecoder::new(plan).unwrap();
        match &decoder.buffers.boxes {
            crate::per_scale::outputs::Buffer::F32(v) => {
                assert_eq!(
                    v.len(),
                    4 * (8400 + crate::per_scale::prefilter::PACK_ANCHORS - 1)
                )
            }
            _ => panic!("expected F32 boxes buffer"),
        }
    }

    #[test]
    fn run_with_int8_inputs_and_attached_quant() {
        use crate::per_scale::outputs::BufferRef;
        use crate::per_scale::DecodeDtype;
        use crate::per_scale::PerScaleDecoder;
        use crate::schema::SchemaV2;
        use edgefirst_tensor::Quantization as TQ;
        use edgefirst_tensor::{Tensor, TensorMemory};

        let json =
            edgefirst_bench::testdata::read_to_string("per_scale/synthetic_yolov8n_schema.json");
        let schema: SchemaV2 = serde_json::from_str(&json).unwrap();
        let plan = PerScalePlan::try_from_schema(&schema, DecodeDtype::F32)
            .unwrap()
            .unwrap();

        // Build i8 inputs for all 10 physical tensors with attached quant.
        let mut inputs_owned: Vec<TensorDyn> = Vec::new();
        for lvl in &plan.levels {
            // boxes
            let mut t = Tensor::<i8>::new(&lvl.box_shape, Some(TensorMemory::Mem), None).unwrap();
            t.set_quantization(TQ::per_tensor(0.1, 0)).unwrap();
            inputs_owned.push(t.into());
            // scores
            let mut t = Tensor::<i8>::new(&lvl.score_shape, Some(TensorMemory::Mem), None).unwrap();
            t.set_quantization(TQ::per_tensor(0.1, 0)).unwrap();
            inputs_owned.push(t.into());
            // mask_coefs
            if let Some(s) = &lvl.mc_shape {
                let mut t = Tensor::<i8>::new(s, Some(TensorMemory::Mem), None).unwrap();
                t.set_quantization(TQ::per_tensor(0.1, 0)).unwrap();
                inputs_owned.push(t.into());
            }
        }
        // protos
        if let Some(s) = &plan.proto_shape {
            let mut t = Tensor::<i8>::new(s, Some(TensorMemory::Mem), None).unwrap();
            t.set_quantization(TQ::per_tensor(0.1, 0)).unwrap();
            inputs_owned.push(t.into());
        }
        let inputs: Vec<&TensorDyn> = inputs_owned.iter().collect();

        let mut decoder = PerScaleDecoder::new(plan).unwrap();
        let result = decoder.run(&inputs, None);
        assert!(
            result.is_ok(),
            "run should succeed on zero-i8 inputs: {result:?}"
        );
        let outputs = result.unwrap();
        assert_eq!(outputs.total_anchors, 8400);
        assert_eq!(outputs.num_classes, 80);
        assert_eq!(outputs.num_mask_coefs, 32);

        // Every box value is finite.
        if let BufferRef::F32(v) = &outputs.boxes {
            for (i, &b) in v.iter().enumerate() {
                assert!(b.is_finite(), "box[{i}] = {b} not finite");
            }
        }
    }

    /// Pieces tile every level in order from pack-aligned starts, in pieces of similar size.
    #[test]
    fn pieces_tile_each_level_from_pack_aligned_starts() {
        use crate::per_scale::DecodeDtype;
        use crate::schema::SchemaV2;
        let json =
            edgefirst_bench::testdata::read_to_string("per_scale/synthetic_yolov8n_schema.json");
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        for logical in v["outputs"].as_array_mut().unwrap() {
            if let Some(children) = logical.get_mut("outputs").and_then(|c| c.as_array_mut()) {
                for child in children {
                    let stride = child["stride"].as_u64().unwrap() as usize;
                    child["shape"][1] = (544 / stride).into();
                    child["shape"][2] = (960 / stride).into();
                    child["dshape"][1]["height"] = (544 / stride).into();
                    child["dshape"][2]["width"] = (960 / stride).into();
                }
            }
        }
        let schema: SchemaV2 = serde_json::from_value(v).unwrap();
        let plan = PerScalePlan::try_from_schema(&schema, DecodeDtype::F32)
            .unwrap()
            .unwrap();
        assert_eq!(plan.total_anchors, 10710);
        for threads in [1, 2, 6, 8] {
            let pieces = split_into_pieces(&plan, threads).unwrap();
            let mut next = 0;
            for p in &pieces {
                let lvl = &plan.levels[p.level];
                assert_eq!(p.start % PACK_ANCHORS, 0);
                assert_eq!(p.plan.anchor_offset, next, "{threads} threads");
                assert_eq!(p.plan.anchor_offset, lvl.anchor_offset + p.start);
                assert_eq!(p.plan.grid_x[..], lvl.grid_x[p.start..p.start + p.plan.w]);
                assert_eq!(p.plan.grid_y[..], lvl.grid_y[p.start..p.start + p.plan.w]);
                next += p.plan.w;
            }
            assert_eq!(next, plan.total_anchors);
            let largest = pieces.iter().map(|p| p.plan.w).max().unwrap();
            if threads == 1 {
                assert_eq!(pieces.len(), plan.levels.len());
            } else {
                assert!(
                    pieces.len() >= threads,
                    "{threads} threads: {}",
                    pieces.len()
                );
                assert!(largest <= 2 * plan.total_anchors / pieces.len());
            }
        }
    }

    #[test]
    fn padded_row_input_is_rejected_on_both_layouts() {
        let parent = edgefirst_tensor::Tensor::<i8>::image(
            4,
            2,
            edgefirst_tensor::PixelFormat::Grey,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let view: TensorDyn = parent
            .view(edgefirst_tensor::Region::new(0, 0, 3, 2))
            .unwrap()
            .into();
        assert_eq!(view.row_stride(), Some(4));

        let r = with_mapped_input(&view, "boxes", 0, |_| Ok(()));
        assert!(matches!(r, Err(DecoderError::NotSupported(_))), "{r:?}");

        let mut scratch = crate::per_scale::outputs::LayoutScratch::default();
        let r = with_mapped_or_transposed_input(
            &view,
            "boxes",
            0,
            Layout::Nchw,
            3,
            1,
            2,
            &mut scratch,
            TransposeDispatch::Scalar,
            |_| Ok(()),
        );
        assert!(matches!(r, Err(DecoderError::NotSupported(_))), "{r:?}");

        let packed = mk_i8_tensor(&[2, 3, 1]);
        assert!(with_mapped_input(&packed, "boxes", 0, |_| Ok(())).is_ok());
    }
}
