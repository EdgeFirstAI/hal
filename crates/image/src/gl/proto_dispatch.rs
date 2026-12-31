//! Decision table for the GL proto-segmentation render path.
//!
//! `plan_proto` maps `(proto dtype, layout, capabilities, interpolation
//! mode)` to a [`ProtoPlan`]: which upload strategy feeds the proto
//! texture, which shader program samples it, and which count uniform that
//! program consumes. The table is GL-free.
//!
//! `dequant_coeffs` widens the integer mask-coefficient dtypes to the f32
//! uniforms the GL shaders consume.

use edgefirst_tensor::ProtoLayout;
use edgefirst_tensor::{DType, QuantMode};

use super::Int8InterpolationMode;

/// How proto layers reach the GPU texture (all paths land in the shared
/// immutable `TexStorage3D` allocation via `ensure_proto_texture`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProtoUpload {
    /// HWC int8 bytes to an SSBO; a GLES 3.1 compute shader transposes
    /// into the R32I texture via `imageStore`.
    I8Compute,
    /// CPU HWC repack packing 4 protos per RGBA8I layer.
    I8CpuRepack,
    /// CHW int8 bytes uploaded as R8I as they are, one proto per layer.
    I8Layers,
    /// CPU CHW repack packing 4 protos per RGBA8I layer.
    I8LayersRepack,
    /// CPU HWC→CHW repack, uploaded as R32F (one proto per layer).
    F32R32f,
    /// f32→f16 repack packing 4 protos per RGBA16F layer, for GPUs without
    /// `GL_OES_texture_float_linear`.
    F32ToRgba16f,
    /// Native-f16 shuffle packing 4 protos per RGBA16F layer.
    F16Rgba16f,
}

impl ProtoUpload {
    /// Whether the upload stores int8 protos 4 per RGBA8I layer.
    pub(super) fn packs_int8(self) -> bool {
        matches!(self, Self::I8CpuRepack | Self::I8LayersRepack)
    }
}

/// Which shader program samples the proto texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProtoProgram {
    Int8Nearest,
    Int8Bilinear,
    /// Two-pass: dequant int8→RGBA16F render, then the f16 program with
    /// hardware GL_LINEAR.
    Int8TwoPass,
    F32,
    /// The RGBA16F-packed program — shared by the f32 fallback and the
    /// native f16 path.
    F16,
}

/// Which layer-count uniform the selected program consumes: `num_protos`
/// (one proto per layer) or `num_layers` (4 protos packed per RGBA layer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CountUniform {
    NumProtos,
    NumLayers,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ProtoPlan {
    pub(super) upload: ProtoUpload,
    pub(super) program: ProtoProgram,
    pub(super) count_uniform: CountUniform,
}

/// Decide the proto render plan.
///
/// * `compute_active` — the processor compiled the proto-repack compute
///   program (GLES 3.1 compute present and `EDGEFIRST_PROTO_COMPUTE=1`).
/// * `has_float_linear` — `GL_OES_texture_float_linear` (possibly forced
///   off via `EDGEFIRST_GL_NO_FLOAT_LINEAR`).
/// * `direct_layers` — the two-pass mode uploads channel-first int8 protos
///   as they are, one per layer, instead of repacking them.
///
/// # Errors
///
/// An NCHW layout of a dtype other than int8 returns `NotSupported`; an
/// unsupported proto dtype returns `InvalidShape`.
pub(super) fn plan_proto(
    proto_dtype: DType,
    layout: ProtoLayout,
    compute_active: bool,
    has_float_linear: bool,
    direct_layers: bool,
    int8_mode: Int8InterpolationMode,
) -> crate::Result<ProtoPlan> {
    if layout == ProtoLayout::Nchw && proto_dtype != DType::I8 {
        return Err(crate::Error::NotSupported(
            "GL segmentation path does not yet support NCHW float proto layout; \
             caller should use CPU fallback"
                .into(),
        ));
    }

    let plan = match proto_dtype {
        DType::I8 => {
            let upload = if layout == ProtoLayout::Nchw {
                match int8_mode {
                    Int8InterpolationMode::TwoPass if direct_layers => ProtoUpload::I8Layers,
                    _ => ProtoUpload::I8LayersRepack,
                }
            } else if compute_active {
                ProtoUpload::I8Compute
            } else {
                ProtoUpload::I8CpuRepack
            };
            let program = match int8_mode {
                Int8InterpolationMode::Nearest => ProtoProgram::Int8Nearest,
                Int8InterpolationMode::Bilinear => ProtoProgram::Int8Bilinear,
                Int8InterpolationMode::TwoPass => ProtoProgram::Int8TwoPass,
            };
            // The packed layers count by layer, the others by proto.
            let count_uniform = if upload.packs_int8() {
                CountUniform::NumLayers
            } else {
                CountUniform::NumProtos
            };
            ProtoPlan {
                upload,
                program,
                count_uniform,
            }
        }
        DType::F32 => {
            if has_float_linear {
                ProtoPlan {
                    upload: ProtoUpload::F32R32f,
                    program: ProtoProgram::F32,
                    count_uniform: CountUniform::NumProtos,
                }
            } else {
                ProtoPlan {
                    upload: ProtoUpload::F32ToRgba16f,
                    program: ProtoProgram::F16,
                    count_uniform: CountUniform::NumLayers,
                }
            }
        }
        DType::F16 => ProtoPlan {
            upload: ProtoUpload::F16Rgba16f,
            program: ProtoProgram::F16,
            count_uniform: CountUniform::NumLayers,
        },
        other => {
            return Err(crate::Error::InvalidShape(format!(
                "GL seg path: proto dtype {other:?} not supported"
            )));
        }
    };
    Ok(plan)
}

/// The `(height, width, channels)` of a rank-3 proto tensor of `shape` in
/// `layout`.
///
/// # Errors
///
/// `InvalidShape` when `shape` is not rank 3 or its height or width is zero.
pub(super) fn proto_dims(
    shape: &[usize],
    layout: ProtoLayout,
) -> crate::Result<(usize, usize, usize)> {
    let &[a, b, c] = shape else {
        return Err(crate::Error::InvalidShape(format!(
            "protos tensor must be rank-3, got {shape:?}"
        )));
    };
    let (height, width, channels) = match layout {
        ProtoLayout::Nhwc => (a, b, c),
        ProtoLayout::Nchw => (b, c, a),
    };
    if height == 0 || width == 0 {
        return Err(crate::Error::InvalidShape(format!(
            "protos tensor has no texels, got {shape:?}"
        )));
    }
    Ok((height, width, channels))
}

/// HWC → layer-first repack: one proto per texture layer
/// (`out[k][y][x] = in[y][x][k]`).
///
/// # Errors
///
/// `AllocationFailed` when the output cannot be allocated.
pub(super) fn repack_layers<T: Copy + Default>(
    protos: ndarray::ArrayView3<'_, T>,
) -> crate::Result<Vec<T>> {
    let (height, width, num_protos) = protos.dim();
    let mut out = edgefirst_tensor::alloc::try_vec_filled(
        elements(&[height, width, num_protos])?,
        T::default(),
    )?;
    for k in 0..num_protos {
        for y in 0..height {
            for x in 0..width {
                out[k * height * width + y * width + x] = protos[[y, x, k]];
            }
        }
    }
    Ok(out)
}

/// HWC → RGBA-packed layers: 4 values per texel of each layer
/// (`out[k / 4][y][x][k % 4] = in[y][x][k]`), zero-padded tail channels when
/// the channel count is not a multiple of 4. Returns the values and the
/// layer count.
///
/// # Errors
///
/// `AllocationFailed` when the output cannot be allocated.
pub(super) fn repack_rgba_layers<T: Copy + Default>(
    protos: &[T],
    (height, width, num_protos): (usize, usize, usize),
) -> crate::Result<(Vec<T>, usize)> {
    let num_layers = num_protos.div_ceil(4);
    let texels = elements(&[height, width])?;
    let layer_len = elements(&[texels, 4])?;
    let mut out =
        edgefirst_tensor::alloc::try_vec_filled(elements(&[layer_len, num_layers])?, T::default())?;
    if num_protos == 0 || texels == 0 {
        return Ok((out, num_layers));
    }
    for (layer, plane) in out.chunks_exact_mut(layer_len).enumerate() {
        let first = layer * 4;
        let live = (num_protos - first).min(4);
        let pixels = plane
            .chunks_exact_mut(4)
            .zip(protos.chunks_exact(num_protos));
        if live == 4 {
            for (texel, pixel) in pixels {
                texel.copy_from_slice(&pixel[first..first + 4]);
            }
        } else {
            for (texel, pixel) in pixels {
                texel[..live].copy_from_slice(&pixel[first..first + live]);
            }
        }
    }
    Ok((out, num_layers))
}

/// CHW → RGBA-packed layers: 4 values per texel of each layer
/// (`out[k / 4][y][x][k % 4] = in[k][y][x]`), zero-padded tail channels when
/// the channel count is not a multiple of 4. Returns the values and the
/// layer count.
///
/// # Errors
///
/// `AllocationFailed` when the output cannot be allocated.
pub(super) fn repack_planes_rgba_layers<T: Copy + Default>(
    protos: &[T],
    (num_protos, height, width): (usize, usize, usize),
) -> crate::Result<(Vec<T>, usize)> {
    let num_layers = num_protos.div_ceil(4);
    let texels = elements(&[height, width])?;
    let layer_len = elements(&[texels, 4])?;
    let mut out =
        edgefirst_tensor::alloc::try_vec_filled(elements(&[layer_len, num_layers])?, T::default())?;
    if texels == 0 {
        return Ok((out, num_layers));
    }
    for (layer, quads) in out
        .chunks_exact_mut(layer_len)
        .zip(protos.chunks(texels * 4))
    {
        let mut planes = quads.chunks_exact(texels);
        match (planes.next(), planes.next(), planes.next(), planes.next()) {
            (Some(a), Some(b), Some(c), Some(d)) => {
                for (texel, (((a, b), c), d)) in
                    layer.chunks_exact_mut(4).zip(a.iter().zip(b).zip(c).zip(d))
                {
                    texel.copy_from_slice(&[*a, *b, *c, *d]);
                }
            }
            _ => {
                for (channel, plane) in quads.chunks_exact(texels).enumerate() {
                    for (texel, value) in layer.chunks_exact_mut(4).zip(plane) {
                        texel[channel] = *value;
                    }
                }
            }
        }
    }
    Ok((out, num_layers))
}

/// The product of `dims`.
///
/// # Errors
///
/// `AllocationFailed { bytes: usize::MAX }` when the product overflows.
fn elements(dims: &[usize]) -> crate::Result<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(crate::Error::AllocationFailed { bytes: usize::MAX })
}

/// HWC → RGBA16F-packed layers: 4 protos per layer, zero-padded tail
/// channels when `num_protos % 4 != 0`. Returns the raw f16 bits as bytes
/// plus the layer count. `conv` converts one source element to `f16`.
///
/// # Errors
///
/// `AllocationFailed` when the output cannot be allocated.
pub(super) fn repack_rgba_f16_layers<S: Copy>(
    protos: ndarray::ArrayView3<'_, S>,
    conv: impl Fn(S) -> half::f16,
) -> crate::Result<(Vec<u8>, usize)> {
    let (height, width, num_protos) = protos.dim();
    let num_layers = num_protos.div_ceil(4);
    // Each layer is H*W*4 half-floats, each half-float is 2 bytes.
    let layer_stride = height * width * 4;
    let mut buf = edgefirst_tensor::alloc::try_vec_filled(
        elements(&[height, width, 4, num_layers, 2])?,
        0u8,
    )?;

    for y in 0..height {
        for x in 0..width {
            for k in 0..num_layers * 4 {
                let val = if k < num_protos {
                    conv(protos[[y, x, k]])
                } else {
                    half::f16::ZERO
                };
                let layer = k / 4;
                let channel = k % 4;
                let at = (layer * layer_stride + y * width * 4 + x * 4 + channel) * 2;
                buf[at..at + 2].copy_from_slice(&val.to_bits().to_ne_bytes());
            }
        }
    }
    Ok((buf, num_layers))
}

/// Widen integer mask coefficients to the f32 the GL shaders consume,
/// applying per-tensor dequantization. `None` quantization is a plain
/// cast. Per-channel modes are rejected.
pub(super) fn dequant_coeffs<T: Copy + Into<f32>>(
    vals: &[T],
    mode: Option<QuantMode<'_>>,
    dtype_label: &str,
) -> crate::Result<Vec<f32>> {
    let (scale, zp) = match mode {
        None => (1.0_f32, 0.0_f32),
        Some(QuantMode::PerTensor { scale, zero_point }) => (scale, zero_point as f32),
        Some(QuantMode::PerTensorSymmetric { scale }) => (scale, 0.0),
        Some(other) => {
            return Err(crate::Error::NotSupported(format!(
                "{dtype_label} mask_coefficients quantization mode {other:?} \
                 not supported on GL seg path"
            )));
        }
    };
    Ok(edgefirst_tensor::alloc::try_collect(
        vals.iter().map(|&v| (v.into() - zp) * scale),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODES: [Int8InterpolationMode; 3] = [
        Int8InterpolationMode::Nearest,
        Int8InterpolationMode::Bilinear,
        Int8InterpolationMode::TwoPass,
    ];

    /// Every (dtype, capability, mode) row of the table.
    #[test]
    fn plan_proto_full_table() {
        for compute in [false, true] {
            for linear in [false, true] {
                // I8: upload follows compute_active, program follows mode.
                for mode in MODES {
                    let plan =
                        plan_proto(DType::I8, ProtoLayout::Nhwc, compute, linear, true, mode)
                            .unwrap();
                    assert_eq!(
                        plan.upload,
                        if compute {
                            ProtoUpload::I8Compute
                        } else {
                            ProtoUpload::I8CpuRepack
                        }
                    );
                    assert_eq!(
                        plan.program,
                        match mode {
                            Int8InterpolationMode::Nearest => ProtoProgram::Int8Nearest,
                            Int8InterpolationMode::Bilinear => ProtoProgram::Int8Bilinear,
                            Int8InterpolationMode::TwoPass => ProtoProgram::Int8TwoPass,
                        }
                    );
                    assert_eq!(
                        plan.count_uniform,
                        if compute {
                            CountUniform::NumProtos
                        } else {
                            CountUniform::NumLayers
                        }
                    );
                }

                // F32: float-linear picks native R32F or the RGBA16F fallback.
                for mode in MODES {
                    let plan =
                        plan_proto(DType::F32, ProtoLayout::Nhwc, compute, linear, true, mode)
                            .unwrap();
                    if linear {
                        assert_eq!(plan.upload, ProtoUpload::F32R32f);
                        assert_eq!(plan.program, ProtoProgram::F32);
                        assert_eq!(plan.count_uniform, CountUniform::NumProtos);
                    } else {
                        assert_eq!(plan.upload, ProtoUpload::F32ToRgba16f);
                        assert_eq!(plan.program, ProtoProgram::F16);
                        assert_eq!(plan.count_uniform, CountUniform::NumLayers);
                    }
                }

                // F16: one row regardless of capabilities.
                for mode in MODES {
                    let plan =
                        plan_proto(DType::F16, ProtoLayout::Nhwc, compute, linear, true, mode)
                            .unwrap();
                    assert_eq!(plan.upload, ProtoUpload::F16Rgba16f);
                    assert_eq!(plan.program, ProtoProgram::F16);
                    assert_eq!(plan.count_uniform, CountUniform::NumLayers);
                }
            }
        }
    }

    #[test]
    fn plan_proto_uploads_nchw_int8_as_layers_or_packed() {
        for compute in [false, true] {
            for mode in [
                Int8InterpolationMode::Nearest,
                Int8InterpolationMode::Bilinear,
                Int8InterpolationMode::TwoPass,
            ] {
                let nchw =
                    plan_proto(DType::I8, ProtoLayout::Nchw, compute, true, true, mode).unwrap();
                let nhwc =
                    plan_proto(DType::I8, ProtoLayout::Nhwc, compute, true, true, mode).unwrap();
                let packed =
                    plan_proto(DType::I8, ProtoLayout::Nchw, compute, true, false, mode).unwrap();
                assert_eq!(packed.upload, ProtoUpload::I8LayersRepack);
                assert_eq!(packed.count_uniform, CountUniform::NumLayers);
                let two_pass = mode == Int8InterpolationMode::TwoPass;
                assert_eq!(
                    nchw.upload,
                    if two_pass {
                        ProtoUpload::I8Layers
                    } else {
                        ProtoUpload::I8LayersRepack
                    }
                );
                assert_eq!(nchw.program, nhwc.program);
                assert_eq!(
                    nchw.count_uniform,
                    if two_pass {
                        CountUniform::NumProtos
                    } else {
                        CountUniform::NumLayers
                    }
                );
            }
        }
    }

    #[test]
    fn plan_proto_rejects_nchw_for_float_dtypes() {
        for dtype in [DType::F32, DType::F16] {
            let err = plan_proto(
                dtype,
                ProtoLayout::Nchw,
                false,
                true,
                true,
                Int8InterpolationMode::Bilinear,
            )
            .unwrap_err();
            assert!(
                matches!(err, crate::Error::NotSupported(ref m) if m.contains("NCHW")),
                "{dtype:?}: {err:?}"
            );
        }
    }

    #[test]
    fn plan_proto_rejects_unsupported_dtypes() {
        for dtype in [DType::U8, DType::I16, DType::I32, DType::F64] {
            let err = plan_proto(
                dtype,
                ProtoLayout::Nhwc,
                false,
                true,
                true,
                Int8InterpolationMode::Bilinear,
            )
            .unwrap_err();
            assert!(
                matches!(err, crate::Error::InvalidShape(ref m) if m.contains("not supported")),
                "{dtype:?}: {err:?}"
            );
        }
    }

    #[test]
    fn repack_rgba_layers_of_no_texels_is_empty() {
        for dims in [(0, 160, 32), (160, 0, 32), (0, 0, 5)] {
            let (out, layers) = repack_rgba_layers::<i8>(&[], dims).unwrap();
            assert!(out.is_empty(), "{dims:?}");
            assert_eq!(layers, dims.2.div_ceil(4), "{dims:?}");
        }
        for dims in [(32, 0, 160), (32, 160, 0), (5, 0, 0)] {
            let (out, layers) = repack_planes_rgba_layers::<i8>(&[], dims).unwrap();
            assert!(out.is_empty(), "{dims:?}");
            assert_eq!(layers, dims.0.div_ceil(4), "{dims:?}");
        }
    }

    #[test]
    fn proto_dims_reads_each_layout_and_rejects_an_empty_plane() {
        use edgefirst_tensor::ProtoLayout::{Nchw, Nhwc};
        assert_eq!(proto_dims(&[160, 120, 32], Nhwc).unwrap(), (160, 120, 32));
        assert_eq!(proto_dims(&[32, 160, 120], Nchw).unwrap(), (160, 120, 32));
        for (shape, layout) in [
            (&[0usize, 160, 32][..], Nhwc),
            (&[160, 0, 32], Nhwc),
            (&[32, 0, 160], Nchw),
            (&[32, 160, 0], Nchw),
            (&[160, 160], Nhwc),
        ] {
            assert!(
                matches!(
                    proto_dims(shape, layout),
                    Err(crate::Error::InvalidShape(_))
                ),
                "{shape:?} {layout:?}"
            );
        }
    }

    #[test]
    fn repack_rgba_layers_packs_quads_and_zero_pads_tail() {
        // 2x3x6 HWC: value encodes (y, x, k) as y*100 + x*10 + k + 1.
        let (h, w, k) = (2usize, 3usize, 6usize);
        let data: Vec<i32> = (0..h * w * k)
            .map(|i| {
                let (y, x, c) = (i / (w * k), (i / k) % w, i % k);
                (y * 100 + x * 10 + c + 1) as i32
            })
            .collect();
        let (out, layers) = repack_rgba_layers(&data, (h, w, k)).unwrap();
        assert_eq!(layers, 2);
        assert_eq!(out.len(), layers * h * w * 4);
        for layer in 0..layers {
            for y in 0..h {
                for x in 0..w {
                    for c in 0..4 {
                        let proto = layer * 4 + c;
                        let want = if proto < k {
                            (y * 100 + x * 10 + proto + 1) as i32
                        } else {
                            0
                        };
                        assert_eq!(out[((layer * h + y) * w + x) * 4 + c], want);
                    }
                }
            }
        }
        let (empty, layers) = repack_rgba_layers::<i8>(&[], (0, 0, 0)).unwrap();
        assert!(empty.is_empty());
        assert_eq!(layers, 0);
    }

    #[test]
    fn repack_planes_rgba_layers_matches_the_hwc_repack() {
        for k in [1usize, 4, 6, 8, 32] {
            let (h, w) = (3usize, 5usize);
            let hwc: Vec<i8> = (0..h * w * k).map(|i| (i * 7 % 251) as i8).collect();
            let mut chw = vec![0i8; hwc.len()];
            for (i, v) in hwc.iter().enumerate() {
                let (p, c) = (i / k, i % k);
                chw[c * h * w + p] = *v;
            }
            let from_hwc = repack_rgba_layers(&hwc, (h, w, k)).unwrap();
            let from_chw = repack_planes_rgba_layers(&chw, (k, h, w)).unwrap();
            assert_eq!(from_chw, from_hwc, "{k} protos");
        }
        let (empty, layers) = repack_planes_rgba_layers::<i8>(&[], (0, 0, 0)).unwrap();
        assert!(empty.is_empty());
        assert_eq!(layers, 0);
    }

    #[test]
    fn repack_layers_transposes_hwc_to_layer_first() {
        // 2x2x3 HWC: value encodes (y, x, k) as y*100 + x*10 + k.
        let data: Vec<i32> = (0..2 * 2 * 3)
            .map(|i| {
                let (y, x, k) = (i / 6, (i / 3) % 2, i % 3);
                y * 100 + x * 10 + k
            })
            .collect();
        let view = ndarray::ArrayView3::from_shape((2, 2, 3), &data).unwrap();
        let out = repack_layers(view).unwrap();
        assert_eq!(out.len(), 12);
        for k in 0..3 {
            for y in 0..2 {
                for x in 0..2 {
                    assert_eq!(out[k * 4 + y * 2 + x] as usize, y * 100 + x * 10 + k);
                }
            }
        }
    }

    #[test]
    fn repack_rgba_f16_layers_packs_quads_and_zero_pads_tail() {
        // 1x2x6 HWC → 2 RGBA layers, the last two channels of layer 1
        // zero-padded.
        let data: Vec<f32> = (0..2 * 6).map(|i| i as f32).collect();
        let view = ndarray::ArrayView3::from_shape((1, 2, 6), &data).unwrap();
        let (bytes, num_layers) = repack_rgba_f16_layers(view, half::f16::from_f32).unwrap();
        assert_eq!(num_layers, 2);
        let halves: Vec<half::f16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let layer_stride = 2 * 4; // H*W*4 per layer
        for x in 0..2 {
            for k in 0..8 {
                let expected = if k < 6 { (x * 6 + k) as f32 } else { 0.0 };
                let got = halves[(k / 4) * layer_stride + x * 4 + (k % 4)].to_f32();
                assert_eq!(got, expected, "x={x} k={k}");
            }
        }

        // The native-f16 identity conversion produces the same packing.
        let data_f16: Vec<half::f16> = data.iter().map(|v| half::f16::from_f32(*v)).collect();
        let view_f16 = ndarray::ArrayView3::from_shape((1, 2, 6), &data_f16).unwrap();
        let (bytes_native, layers_native) = repack_rgba_f16_layers(view_f16, |v| v).unwrap();
        assert_eq!(layers_native, 2);
        assert_eq!(bytes_native, bytes);
    }

    #[test]
    fn dequant_coeffs_per_tensor() {
        let vals: [i8; 4] = [-115, 0, 20, 127];
        let out = dequant_coeffs(
            &vals,
            Some(QuantMode::PerTensor {
                scale: 0.5,
                zero_point: 20,
            }),
            "I8",
        )
        .unwrap();
        assert_eq!(out, vec![-67.5, -10.0, 0.0, 53.5]);
    }

    #[test]
    fn dequant_coeffs_symmetric_and_passthrough() {
        let vals: [i16; 3] = [-2, 0, 2];
        let sym = dequant_coeffs(
            &vals,
            Some(QuantMode::PerTensorSymmetric { scale: 0.25 }),
            "I16",
        )
        .unwrap();
        assert_eq!(sym, vec![-0.5, 0.0, 0.5]);

        let plain = dequant_coeffs(&vals, None, "I16").unwrap();
        assert_eq!(plain, vec![-2.0, 0.0, 2.0]);
    }

    #[test]
    fn dequant_coeffs_rejects_per_channel() {
        let vals: [i8; 2] = [1, 2];
        let scales = [0.5_f32];
        let err = dequant_coeffs(
            &vals,
            Some(QuantMode::PerChannelSymmetric {
                scales: &scales,
                axis: 0,
            }),
            "I8",
        )
        .unwrap_err();
        assert!(
            matches!(err, crate::Error::NotSupported(ref m) if m.contains("quantization mode")),
            "{err:?}"
        );
    }
}
