// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use crate::Error;
use log::error;
use std::ffi::{c_char, CString};
use std::ptr::null;
use std::str::FromStr;

pub(super) fn compile_shader_from_str(
    shader: u32,
    shader_source: &str,
    shader_name: &str,
) -> Result<(), ()> {
    let src = match CString::from_str(shader_source) {
        Ok(v) => v,
        Err(_) => return Err(()),
    };
    let src_ptr = src.as_ptr();
    unsafe {
        edgefirst_gl::gl::ShaderSource(shader, 1, &raw const src_ptr, null());
        edgefirst_gl::gl::CompileShader(shader);
        let mut is_compiled = 0;
        edgefirst_gl::gl::GetShaderiv(
            shader,
            edgefirst_gl::gl::COMPILE_STATUS,
            &raw mut is_compiled,
        );
        if is_compiled == 0 {
            let mut max_length = 0;
            edgefirst_gl::gl::GetShaderiv(
                shader,
                edgefirst_gl::gl::INFO_LOG_LENGTH,
                &raw mut max_length,
            );
            let msg = match edgefirst_tensor::alloc::try_vec_filled(max_length.max(0) as usize, 0u8)
            {
                Ok(mut error_log) => {
                    edgefirst_gl::gl::GetShaderInfoLog(
                        shader,
                        max_length,
                        &raw mut max_length,
                        error_log.as_mut_ptr() as *mut c_char,
                    );
                    CString::from_vec_with_nul(error_log)
                        .ok()
                        .and_then(|c| c.into_string().ok())
                        .unwrap_or_else(|| "<non-UTF8 shader log>".to_string())
                }
                Err(e) => format!("<shader log not read: {e}>"),
            };
            error!("Shader '{}' failed: {:?}\n", shader_name, msg);
            edgefirst_gl::gl::DeleteShader(shader);
            return Err(());
        }
        Ok(())
    }
}

/// While one is alive, GL errors on this thread are logged at debug level.
/// The error is returned either way.
pub(super) struct ProbeScope {
    outer: bool,
}

thread_local! {
    static PROBING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl ProbeScope {
    pub(super) fn enter() -> Self {
        Self {
            outer: PROBING.replace(true),
        }
    }
}

impl Drop for ProbeScope {
    fn drop(&mut self) {
        PROBING.set(self.outer);
    }
}

/// The level a GL error is logged at on this thread.
fn gl_error_level() -> log::Level {
    if PROBING.get() {
        log::Level::Debug
    } else {
        log::Level::Error
    }
}

pub(super) fn check_gl_error(name: &str, line: u32) -> Result<(), Error> {
    unsafe {
        let err = edgefirst_gl::gl::GetError();
        if err != edgefirst_gl::gl::NO_ERROR {
            log::log!(gl_error_level(), "GL Error: {name}:{line}: {err:#X}");
            return Err(Error::OpenGl(format!("{err:#X}")));
        }
    }
    Ok(())
}

/// The result of the texture or buffer storage call just issued for `bytes`
/// bytes: `AllocationFailed { bytes }` when GL reports `GL_OUT_OF_MEMORY`,
/// `OpenGl` for any other GL error.
pub(super) fn check_gl_storage(bytes: usize, name: &str, line: u32) -> Result<(), Error> {
    let err = unsafe { edgefirst_gl::gl::GetError() };
    match err {
        edgefirst_gl::gl::NO_ERROR => Ok(()),
        edgefirst_gl::gl::OUT_OF_MEMORY => {
            log::log!(
                gl_error_level(),
                "GL Error: {name}:{line}: out of memory for {bytes} bytes"
            );
            Err(Error::AllocationFailed { bytes })
        }
        _ => {
            log::log!(gl_error_level(), "GL Error: {name}:{line}: {err:#X}");
            Err(Error::OpenGl(format!("{err:#X}")))
        }
    }
}

pub(super) fn generate_vertex_shader() -> &'static str {
    super::shaders_common::VERTEX_SHADER
}

/// `sampler2D` source blit. `src_extent` is the rectangle a sample may reach
/// (`render::sample_clamp_rect`): the logical image's share of the texture,
/// inset by half a texel. `src_extent` and `tc` are `highp`.
pub(super) fn generate_texture_fragment_shader() -> &'static str {
    "\
#version 300 es

precision mediump float;
uniform sampler2D tex;
uniform highp vec4 src_extent;
in vec3 fragPos;
in highp vec2 tc;

out vec4 color;

void main(){
    color = texture(tex, clamp(tc, src_extent.xy, src_extent.zw));
}
"
}

/// `samplerExternalOES` source blit for EGLImage sources. `src_extent` is the
/// rectangle a sample may reach (`render::sample_clamp_rect`), as in
/// [`generate_texture_fragment_shader`].
pub(super) fn generate_texture_fragment_shader_yuv() -> &'static str {
    "\
#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
uniform samplerExternalOES tex;
uniform highp vec4 src_extent;
in vec3 fragPos;
in highp vec2 tc;

out vec4 color;

void main(){
    color = texture(tex, clamp(tc, src_extent.xy, src_extent.zw));
}
"
}

/// Planar RGB shader using `samplerExternalOES` for EGLImage sources. The
/// `_2d` variant ([`generate_planar_rgb_shader_2d`]) uses `sampler2D`.
pub(super) fn generate_planar_rgb_shader() -> &'static str {
    "\
#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
uniform samplerExternalOES tex;
uniform highp vec4 src_extent;
in vec3 fragPos;
in highp vec2 tc;

out vec4 color;

void main(){
    color = texture(tex, clamp(tc, src_extent.xy, src_extent.zw));
}
"
}

/// Int8 variant of [`generate_texture_fragment_shader`]. Quantizes each RGB
/// channel to uint8, applies XOR 0x80 bias via `(q + 128) mod 256`, then
/// normalizes back. For 2D texture sources bound as `sampler2D`;
/// external-OES sources use [`generate_texture_int8_shader_yuv`].
pub(super) fn generate_texture_int8_shader() -> &'static str {
    "\
#version 300 es
precision highp float;
uniform sampler2D tex;
uniform vec4 src_extent;
in vec3 fragPos;
in vec2 tc;

out vec4 color;

#ifdef QUANT_MAPPED
uniform highp vec3 q_scale;   // q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi)
uniform highp vec3 q_offset;
uniform highp vec3 q_lo;
uniform highp vec3 q_hi;
uniform highp vec3 q_zero;    // zero point / 255; q_wrap marks a negative stored value
uniform highp vec3 q_wrap;
highp vec3 quantize(highp vec3 v) {
    highp vec3 q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi);
    return q * (1.0 / 255.0) + q_zero + step(q, q_wrap) * (256.0 / 255.0);
}
#else
// The plain XOR 0x80 bias, `(q + 128) mod 256`, as the CPU `byte ^ 0x80`.
highp vec3 quantize(highp vec3 v) {
    highp vec3 q = floor(v * 255.0 + 0.5);
    return mod(q + 128.0, 256.0) / 255.0;
}
#endif

void main(){
    vec4 c = texture(tex, clamp(tc, src_extent.xy, src_extent.zw));
    color = vec4(quantize(c.rgb), c.a);
}
"
}

/// Int8 variant of [`generate_texture_fragment_shader_yuv`]. Applies XOR 0x80 bias
/// to each RGB channel (uint8 → int8 conversion).
/// Used for single-pass int8 output with external OES sources (YUV EGLImage).
/// Carries the same `src_extent` clamp.
pub(super) fn generate_texture_int8_shader_yuv() -> &'static str {
    "\
#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform samplerExternalOES tex;
uniform highp vec4 src_extent;
in vec3 fragPos;
in vec2 tc;

out vec4 color;

#ifdef QUANT_MAPPED
uniform highp vec3 q_scale;   // q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi)
uniform highp vec3 q_offset;
uniform highp vec3 q_lo;
uniform highp vec3 q_hi;
uniform highp vec3 q_zero;    // zero point / 255; q_wrap marks a negative stored value
uniform highp vec3 q_wrap;
highp vec3 quantize(highp vec3 v) {
    highp vec3 q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi);
    return q * (1.0 / 255.0) + q_zero + step(q, q_wrap) * (256.0 / 255.0);
}
#else
// The plain XOR 0x80 bias, `(q + 128) mod 256`, as the CPU `byte ^ 0x80`.
highp vec3 quantize(highp vec3 v) {
    highp vec3 q = floor(v * 255.0 + 0.5);
    return mod(q + 128.0, 256.0) / 255.0;
}
#endif

void main(){
    vec4 c = texture(tex, clamp(tc, src_extent.xy, src_extent.zw));
    color = vec4(quantize(c.rgb), c.a);
}
"
}

/// Int8 variant of [`generate_planar_rgb_shader`]. Applies XOR 0x80 bias
/// to each RGB channel (uint8 → int8 conversion) using the bit-exact
/// quantize+mod approach: `floor(v * 255 + 0.5) + 128 mod 256 / 255`.
/// Carries the same `src_extent` clamp.
pub(super) fn generate_planar_rgb_int8_shader() -> &'static str {
    "\
#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform samplerExternalOES tex;
uniform highp vec4 src_extent;
in vec3 fragPos;
in vec2 tc;

out vec4 color;

#ifdef QUANT_MAPPED
uniform highp vec3 q_scale;   // q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi)
uniform highp vec3 q_offset;
uniform highp vec3 q_lo;
uniform highp vec3 q_hi;
uniform highp vec3 q_zero;    // zero point / 255; q_wrap marks a negative stored value
uniform highp vec3 q_wrap;
highp vec3 quantize(highp vec3 v) {
    highp vec3 q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi);
    return q * (1.0 / 255.0) + q_zero + step(q, q_wrap) * (256.0 / 255.0);
}
#else
// The plain XOR 0x80 bias, `(q + 128) mod 256`, as the CPU `byte ^ 0x80`.
highp vec3 quantize(highp vec3 v) {
    highp vec3 q = floor(v * 255.0 + 0.5);
    return mod(q + 128.0, 256.0) / 255.0;
}
#endif

void main(){
    vec4 c = texture(tex, clamp(tc, src_extent.xy, src_extent.zw));
    color = vec4(quantize(c.rgb), c.a);
}
"
}

/// 2D-sampler variant of [`generate_planar_rgb_shader`]. Uses `sampler2D`
/// to source from intermediate RGBA textures, and writes the channel the
/// one-hot `pick` selects to every output channel.
pub(super) fn generate_planar_rgb_shader_2d() -> &'static str {
    "\
#version 300 es
precision mediump float;
uniform sampler2D tex;
uniform vec4 pick;
in vec3 fragPos;
in highp vec2 tc;

out vec4 color;

void main(){
    color = vec4(dot(texture(tex, tc), pick));
}
"
}

/// Int8 variant of [`generate_planar_rgb_shader_2d`]. Applies XOR 0x80 bias
/// to the channel the one-hot `pick` selects (uint8 → int8 conversion) using
/// the bit-exact quantize+mod approach: `floor(v * 255 + 0.5) + 128 mod 256 / 255`.
pub(super) fn generate_planar_rgb_int8_shader_2d() -> &'static str {
    "\
#version 300 es
precision highp float;
uniform sampler2D tex;
uniform vec4 pick;
in vec3 fragPos;
in highp vec2 tc;

out vec4 color;

#ifdef QUANT_MAPPED
uniform highp vec3 q_scale;   // q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi)
uniform highp vec3 q_offset;
uniform highp vec3 q_lo;
uniform highp vec3 q_hi;
uniform highp vec3 q_zero;    // zero point / 255; q_wrap marks a negative stored value
uniform highp vec3 q_wrap;
highp vec3 quantize(highp vec3 v) {
    highp vec3 q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi);
    return q * (1.0 / 255.0) + q_zero + step(q, q_wrap) * (256.0 / 255.0);
}
#else
// The plain XOR 0x80 bias, `(q + 128) mod 256`, as the CPU `byte ^ 0x80`.
highp vec3 quantize(highp vec3 v) {
    highp vec3 q = floor(v * 255.0 + 0.5);
    return mod(q + 128.0, 256.0) / 255.0;
}
#endif

void main(){
    vec4 c = vec4(dot(texture(tex, tc), pick));
    color = vec4(quantize(c.rgb), c.a);
}
"
}

/// this shader requires a reshape of the segmentation output tensor to (H, W,
/// C/4, 4)
pub(super) fn generate_segmentation_shader() -> &'static str {
    "\
#version 300 es
precision mediump float;
precision mediump sampler2DArray;

uniform sampler2DArray tex;
uniform vec4 colors[20];
uniform int background_index;
uniform float opacity;

in vec3 fragPos;
in highp vec2 tc;
in vec4 fragColor;

out vec4 color;

float max_arg(const in vec4 args, out int argmax) {
    if (args[0] >= args[1] && args[0] >= args[2] && args[0] >= args[3]) {
        argmax = 0;
        return args[0];
    }
    if (args[1] >= args[0] && args[1] >= args[2] && args[1] >= args[3]) {
        argmax = 1;
        return args[1];
    }
    if (args[2] >= args[0] && args[2] >= args[1] && args[2] >= args[3]) {
        argmax = 2;
        return args[2];
    }
    argmax = 3;
    return args[3];
}

void main() {
    mediump int layers = textureSize(tex, 0).z;
    float max_all = -4.0;
    int max_ind = 0;
    for (int i = 0; i < layers; i++) {
        vec4 d = texture(tex, vec3(tc, i));
        int max_ind_ = 0;
        float max_ = max_arg(d, max_ind_);
        if (max_ <= max_all) { continue; }
        max_all = max_;
        max_ind = i*4 + max_ind_;
    }
    if (max_ind == background_index) {
        discard;
    }
    max_ind = max_ind % 20;
    vec4 c = colors[max_ind];
    color = vec4(c.rgb, c.a * opacity);
}
"
}

pub(super) fn generate_instanced_segmentation_shader() -> &'static str {
    "\
#version 300 es
precision mediump float;
uniform sampler2D mask0;
uniform vec4 colors[20];
uniform int class_index;
uniform float opacity;
in vec3 fragPos;
in vec2 tc;
in vec4 fragColor;

out vec4 color;
void main() {
    float r0 = texture(mask0, tc).r;
    float edge = smoothstep(0.5, 0.65, r0);
    if (edge <= 0.0) {
        discard;
    }
    vec4 c = colors[class_index % 20];
    color = vec4(c.rgb, c.a * edge * opacity);
}
"
}

pub(super) fn generate_proto_segmentation_shader() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp sampler2DArray;

uniform sampler2DArray proto_tex;  // ceil(num_protos/4) layers, RGBA = 4 channels per layer
uniform vec4 mask_coeff[8];        // 32 coefficients packed as 8 vec4s
uniform vec4 colors[20];
uniform int class_index;
uniform int num_layers;
uniform float opacity;

in vec2 tc;
out vec4 color;

void main() {
    float acc = 0.0;
    for (int i = 0; i < num_layers; i++) {
        // texture() returns bilinearly interpolated proto values (GL_LINEAR)
        acc += dot(mask_coeff[i], texture(proto_tex, vec3(tc, float(i))));
    }
    float mask = 1.0 / (1.0 + exp(-acc));  // sigmoid
    if (mask < 0.5) discard;
    vec4 c = colors[class_index % 20];
    color = vec4(c.rgb, c.a * opacity);
}
"
}

/// Int8 proto shader — nearest-neighbor only.
///
/// Uses `texelFetch()` at the nearest texel, with no interpolation.
///
/// Layout: `GL_R8I` texture with 1 proto per layer (32 layers).
/// Mask coefficients packed as `vec4[8]`, indexed `mask_coeff[k/4][k%4]`.
pub(super) fn generate_proto_segmentation_shader_int8_nearest() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp int;
precision highp isampler2DArray;

uniform isampler2DArray proto_tex;  // 32 layers, R channel = 1 proto per layer
uniform vec4 mask_coeff[8];         // 32 coefficients packed as 8 vec4s
uniform vec4 colors[20];
uniform int class_index;
uniform int num_protos;
uniform float proto_scale;
uniform float proto_scaled_zp;      // -zero_point * scale
uniform float opacity;

in vec2 tc;
out vec4 color;

void main() {
    ivec3 tex_size = textureSize(proto_tex, 0);
    int ix = clamp(int(tc.x * float(tex_size.x)), 0, tex_size.x - 1);
    int iy = clamp(int(tc.y * float(tex_size.y)), 0, tex_size.y - 1);

    float acc = 0.0;
    for (int k = 0; k < num_protos; k++) {
        float raw = float(texelFetch(proto_tex, ivec3(ix, iy, k), 0).r);
        float val = raw * proto_scale + proto_scaled_zp;
        acc += mask_coeff[k / 4][k % 4] * val;
    }
    float mask = 1.0 / (1.0 + exp(-acc));
    if (mask < 0.5) discard;
    vec4 c = colors[class_index % 20];
    color = vec4(c.rgb, c.a * opacity);
}
"
}

/// Int8 proto shader — shader-based bilinear interpolation.
///
/// Uses `texelFetch()` to fetch 4 neighboring texels per fragment, dequantizes
/// each, and computes bilinear weights from `fract(tc * textureSize)`.
///
/// Layout: `GL_R8I` texture with 1 proto per layer (32 layers).
pub(super) fn generate_proto_segmentation_shader_int8_bilinear() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp int;
precision highp isampler2DArray;

uniform isampler2DArray proto_tex;  // 32 layers, R channel = 1 proto per layer
uniform vec4 mask_coeff[8];         // 32 coefficients packed as 8 vec4s
uniform vec4 colors[20];
uniform int class_index;
uniform int num_protos;
uniform float proto_scale;
uniform float proto_scaled_zp;      // -zero_point * scale
uniform float opacity;

in vec2 tc;
out vec4 color;

void main() {
    ivec3 tex_size = textureSize(proto_tex, 0);
    // Compute continuous position (matching GL_LINEAR convention: center at +0.5)
    vec2 pos = tc * vec2(tex_size.xy) - 0.5;
    vec2 f = fract(pos);
    ivec2 p0 = ivec2(floor(pos));
    ivec2 p1 = p0 + 1;
    // Clamp to texture bounds
    p0 = clamp(p0, ivec2(0), tex_size.xy - 1);
    p1 = clamp(p1, ivec2(0), tex_size.xy - 1);

    float w00 = (1.0 - f.x) * (1.0 - f.y);
    float w10 = f.x * (1.0 - f.y);
    float w01 = (1.0 - f.x) * f.y;
    float w11 = f.x * f.y;

    float acc = 0.0;
    for (int k = 0; k < num_protos; k++) {
        float r00 = float(texelFetch(proto_tex, ivec3(p0.x, p0.y, k), 0).r);
        float r10 = float(texelFetch(proto_tex, ivec3(p1.x, p0.y, k), 0).r);
        float r01 = float(texelFetch(proto_tex, ivec3(p0.x, p1.y, k), 0).r);
        float r11 = float(texelFetch(proto_tex, ivec3(p1.x, p1.y, k), 0).r);
        float interp = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
        float val = interp * proto_scale + proto_scaled_zp;
        acc += mask_coeff[k / 4][k % 4] * val;
    }
    float mask = 1.0 / (1.0 + exp(-acc));
    if (mask < 0.5) discard;
    vec4 c = colors[class_index % 20];
    color = vec4(c.rgb, c.a * opacity);
}
"
}

/// Int8 dequantization pass shader (pass 1 of the two-pass path).
///
/// Reads `GL_R8I` texel, dequantizes, and writes float to `GL_RGBA16F` render
/// target. This shader processes 4 protos at a time (packing into RGBA).
/// After this pass, the f16 shader reads the dequantized texture with
/// `GL_LINEAR`.
pub(super) fn generate_proto_dequant_shader_int8() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp int;
precision highp isampler2DArray;

uniform isampler2DArray proto_tex;  // 32 layers of R8I (1 proto per layer)
uniform float proto_scale;
uniform float proto_scaled_zp;      // -zero_point * scale
uniform int base_layer;             // first proto index for this output layer (0, 4, 8, ...)

in vec2 tc;
out vec4 color;

void main() {
    ivec3 tex_size = textureSize(proto_tex, 0);
    int ix = clamp(int(tc.x * float(tex_size.x)), 0, tex_size.x - 1);
    int iy = clamp(int(tc.y * float(tex_size.y)), 0, tex_size.y - 1);

    vec4 result;
    for (int c = 0; c < 4; c++) {
        int layer = base_layer + c;
        // Tail guard: when num_protos % 4 != 0 the last output layer's
        // trailing channels have no source proto. texelFetch beyond the
        // array depth is undefined in GLSL ES (a NaN there would survive
        // the zero coefficients downstream: NaN * 0 = NaN), so emit an
        // explicit zero proto instead.
        if (layer < tex_size.z) {
            float raw = float(texelFetch(proto_tex, ivec3(ix, iy, layer), 0).r);
            result[c] = raw * proto_scale + proto_scaled_zp;
        } else {
            result[c] = 0.0;
        }
    }
    color = result;
}
"
}

/// Int8 proto shader over packed layers, nearest texel.
///
/// Layout: `GL_RGBA8I` texture with 4 protos per layer, a tail layer padded
/// with zeros. Mask coefficients packed as `vec4[8]`, one `vec4` per layer.
pub(super) fn generate_proto_segmentation_shader_int8_packed_nearest() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp int;
precision highp isampler2DArray;

uniform isampler2DArray proto_tex;  // RGBA = 4 protos per layer
uniform vec4 mask_coeff[8];         // 32 coefficients packed as 8 vec4s
uniform vec4 colors[20];
uniform int class_index;
uniform int num_layers;
uniform float proto_scale;
uniform float proto_scaled_zp;      // -zero_point * scale
uniform float opacity;

in vec2 tc;
out vec4 color;

void main() {
    ivec3 tex_size = textureSize(proto_tex, 0);
    int ix = clamp(int(tc.x * float(tex_size.x)), 0, tex_size.x - 1);
    int iy = clamp(int(tc.y * float(tex_size.y)), 0, tex_size.y - 1);

    float acc = 0.0;
    for (int i = 0; i < num_layers; i++) {
        vec4 raw = vec4(texelFetch(proto_tex, ivec3(ix, iy, i), 0));
        vec4 val = raw * proto_scale + proto_scaled_zp;
        vec4 m = mask_coeff[i];
        acc += m.x * val.x;
        acc += m.y * val.y;
        acc += m.z * val.z;
        acc += m.w * val.w;
    }
    float mask = 1.0 / (1.0 + exp(-acc));
    if (mask < 0.5) discard;
    vec4 c = colors[class_index % 20];
    color = vec4(c.rgb, c.a * opacity);
}
"
}

/// Int8 proto shader over packed layers, shader-computed bilinear weights
/// over the 4 neighbouring texels.
///
/// Layout as [`generate_proto_segmentation_shader_int8_packed_nearest`].
pub(super) fn generate_proto_segmentation_shader_int8_packed_bilinear() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp int;
precision highp isampler2DArray;

uniform isampler2DArray proto_tex;  // RGBA = 4 protos per layer
uniform vec4 mask_coeff[8];         // 32 coefficients packed as 8 vec4s
uniform vec4 colors[20];
uniform int class_index;
uniform int num_layers;
uniform float proto_scale;
uniform float proto_scaled_zp;      // -zero_point * scale
uniform float opacity;

in vec2 tc;
out vec4 color;

void main() {
    ivec3 tex_size = textureSize(proto_tex, 0);
    vec2 pos = tc * vec2(tex_size.xy) - 0.5;
    vec2 f = fract(pos);
    ivec2 p0 = ivec2(floor(pos));
    ivec2 p1 = p0 + 1;
    p0 = clamp(p0, ivec2(0), tex_size.xy - 1);
    p1 = clamp(p1, ivec2(0), tex_size.xy - 1);

    float w00 = (1.0 - f.x) * (1.0 - f.y);
    float w10 = f.x * (1.0 - f.y);
    float w01 = (1.0 - f.x) * f.y;
    float w11 = f.x * f.y;

    float acc = 0.0;
    for (int i = 0; i < num_layers; i++) {
        vec4 r00 = vec4(texelFetch(proto_tex, ivec3(p0.x, p0.y, i), 0));
        vec4 r10 = vec4(texelFetch(proto_tex, ivec3(p1.x, p0.y, i), 0));
        vec4 r01 = vec4(texelFetch(proto_tex, ivec3(p0.x, p1.y, i), 0));
        vec4 r11 = vec4(texelFetch(proto_tex, ivec3(p1.x, p1.y, i), 0));
        vec4 interp = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
        vec4 val = interp * proto_scale + proto_scaled_zp;
        vec4 m = mask_coeff[i];
        acc += m.x * val.x;
        acc += m.y * val.y;
        acc += m.z * val.z;
        acc += m.w * val.w;
    }
    float mask = 1.0 / (1.0 + exp(-acc));
    if (mask < 0.5) discard;
    vec4 c = colors[class_index % 20];
    color = vec4(c.rgb, c.a * opacity);
}
"
}

/// Int8 dequantization pass shader over packed layers (pass 1 of the
/// two-pass path): writes layer `layer` of a `GL_RGBA8I` texture,
/// dequantized, to a `GL_RGBA16F` render target. `live` is 1.0 for each
/// channel that holds a proto and 0.0 for a padded one.
pub(super) fn generate_proto_dequant_shader_int8_packed() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp int;
precision highp isampler2DArray;

uniform isampler2DArray proto_tex;  // RGBA = 4 protos per layer
uniform float proto_scale;
uniform float proto_scaled_zp;      // -zero_point * scale
uniform int layer;
uniform vec4 live;

in vec2 tc;
out vec4 color;

void main() {
    ivec3 tex_size = textureSize(proto_tex, 0);
    int ix = clamp(int(tc.x * float(tex_size.x)), 0, tex_size.x - 1);
    int iy = clamp(int(tc.y * float(tex_size.y)), 0, tex_size.y - 1);
    vec4 raw = vec4(texelFetch(proto_tex, ivec3(ix, iy, layer), 0));
    color = (raw * proto_scale + proto_scaled_zp) * live;
}
"
}

/// F32 proto shader — direct R32F texture with hardware bilinear filtering.
///
/// Same structure as int8 bilinear shader but uses `texture()` for hardware
/// interpolation (requires `GL_OES_texture_float_linear`). No dequantization.
///
/// Layout: `GL_R32F` texture with 1 proto per layer (32 layers).
pub(super) fn generate_proto_segmentation_shader_f32() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp sampler2DArray;

uniform sampler2DArray proto_tex;  // 32 layers, R channel = 1 proto per layer
uniform vec4 mask_coeff[8];        // 32 coefficients packed as 8 vec4s
uniform vec4 colors[20];
uniform int class_index;
uniform int num_protos;
uniform float opacity;

in vec2 tc;
out vec4 color;

void main() {
    float acc = 0.0;
    for (int k = 0; k < num_protos; k++) {
        // texture() returns bilinearly interpolated proto value (GL_LINEAR on R32F)
        float val = texture(proto_tex, vec3(tc, float(k))).r;
        acc += mask_coeff[k / 4][k % 4] * val;
    }
    float mask = 1.0 / (1.0 + exp(-acc));
    if (mask < 0.5) discard;
    vec4 c = colors[class_index % 20];
    color = vec4(c.rgb, c.a * opacity);
}
"
}

/// Tightly-packed NHWC F32 fragment shader.
///
/// Render target is a single-channel `R32F` texture sized `(W*3, H)`:
/// each output texel holds exactly one float for one `(pixel, channel)` pair.
/// The mapping is `channel = x % 3`, `pixel_x = x / 3`, `pixel_y = y`,
/// so the linear read-out of the rendered texture produces a tightly-packed
/// `[H, W, 3]` F32 buffer (NHWC order, one image in the batch).
///
/// The RGBA8 source texture is fetched via a `sampler2D`, which normalizes
/// values to `[0, 1]`. Letterboxing is applied using `dst_rect_px` (the
/// active image region in pixel coords); pixels outside that rectangle are
/// filled with `pad_color`.
///
/// Source sampling uses an output-pixel-center offset (`+0.5`).
pub(super) fn generate_packed_f32_nhwc_shader() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp int;
uniform sampler2D u_tex;        // RGBA8 source, normalized fetch -> [0,1]
uniform vec4 src_rect_uv;       // (origin_u, origin_v, size_u, size_v)
uniform vec4 src_extent;        // (u_min, v_min, u_max, v_max) a sample may reach
uniform vec4 dst_rect_px;       // (origin_x, origin_y, w, h) in pixel space
uniform vec4 pad_color;         // per-channel pad value as written (RGBA)
uniform vec4 norm_scale;        // output = sample * norm_scale + norm_offset
uniform vec4 norm_offset;
out float frag_value;
void main() {
    int ox = int(gl_FragCoord.x);
    int oy = int(gl_FragCoord.y);
    int channel = ox % 3;
    int px = ox / 3;
    int py = oy;
    bool inside = (float(px) >= dst_rect_px.x) &&
                  (float(px) <  dst_rect_px.x + dst_rect_px.z) &&
                  (float(py) >= dst_rect_px.y) &&
                  (float(py) <  dst_rect_px.y + dst_rect_px.w);
    if (!inside) {
        frag_value = (channel == 0) ? pad_color.r
                   : (channel == 1) ? pad_color.g : pad_color.b;
        return;
    }
    float u = (float(px) + 0.5 - dst_rect_px.x) / dst_rect_px.z;
    float v = (float(py) + 0.5 - dst_rect_px.y) / dst_rect_px.w;
    vec2 src_uv = clamp(src_rect_uv.xy + vec2(u, v) * src_rect_uv.zw,
                        src_extent.xy, src_extent.zw);
    vec4 rgba = texture(u_tex, src_uv) * norm_scale + norm_offset;
    frag_value = (channel == 0) ? rgba.r
               : (channel == 1) ? rgba.g : rgba.b;
}
"
}

/// RGBA8 → packed planar-float fragment shader (`PlanarRgb` / `PlanarRgba`,
/// F16 or F32).
///
/// The render target is a single `RGBA16F` (F16) or `RGBA32F` (F32) texture
/// sized `(W/4, C*H)`. Each output texel packs 4 float channel samples into
/// its four components, so a linear readout of the rendered texture produces
/// a tightly-packed `[C, H, W]` buffer (CHW order, one plane per row-band).
/// Width `W` must be a multiple of 4.
///
/// The `sampler2D` fetch normalizes RGBA8 to `[0, 1]`. Letterboxing is
/// applied via `dst_rect_px`; pixels outside that rectangle are filled with
/// `pad_color`.
///
/// Returns [`super::shaders_common::PLANAR_RGB_F16_PACKED_FRAGMENT`].
pub(super) fn generate_planar_rgb_f16_packed_shader() -> &'static str {
    super::shaders_common::PLANAR_RGB_F16_PACKED_FRAGMENT
}

/// RGBA8 → packed interleaved-float fragment shader (`Rgb`, F16 or F32) for
/// the `(W*3/4, H)` zero-copy render surface.
///
/// Returns [`super::shaders_common::FLOAT_NHWC_PACKED_FRAGMENT`].
pub(super) fn generate_float_nhwc_packed_shader() -> &'static str {
    super::shaders_common::FLOAT_NHWC_PACKED_FRAGMENT
}

/// RGBA8 → float `Rgba` fragment shader for the `(W, H)` zero-copy render
/// surface (one texel per pixel, no packing).
///
/// Returns [`super::shaders_common::FLOAT_RGBA_FRAGMENT`].
pub(super) fn generate_float_rgba_shader() -> &'static str {
    super::shaders_common::FLOAT_RGBA_FRAGMENT
}

pub(super) fn generate_color_shader() -> &'static str {
    "\
#version 300 es
precision mediump float;
uniform vec4 colors[20];
uniform int class_index;
uniform float opacity;

out vec4 color;
void main() {
    int index = class_index % 20;
    vec4 c = colors[index];
    color = vec4(c.rgb, c.a * opacity);
}
"
}

/// Vertex shader of the packing pass. For the packed texel at column `x`,
/// `ta` and `tb` interpolate to source pixels `floor(4x / 3)` and the one
/// after it under `NEAREST`, and `fract(pv) * 3` to `x mod 3`. `src_dx` is
/// one source texel in texture coordinates.
pub(super) fn generate_packed_rgba8_vertex_shader() -> &'static str {
    "\
#version 300 es
layout(location = 0) in vec3 pos;
layout(location = 1) in vec2 texCoord;
uniform highp float src_dx;
out highp vec2 ta;
out highp vec2 tb;
out highp float pv;
void main() {
    ta = texCoord - vec2(0.5 * src_dx, 0.0);
    tb = texCoord + vec2(0.5 * src_dx, 0.0);
    pv = texCoord.x * 0.25 / src_dx;
    gl_Position = vec4(pos, 1.0);
}
"
}

/// Packed RGB -> RGBA8 packing shader (2D source, pass 2), over
/// [`generate_packed_rgba8_vertex_shader`]: each output texel holds four
/// consecutive bytes of the RGB rows.
pub(super) fn generate_packed_rgba8_shader_2d() -> &'static str {
    "\
#version 300 es
precision mediump float;
uniform mediump sampler2D tex;
in highp vec2 ta;
in highp vec2 tb;
in highp float pv;
out vec4 color;
void main() {
    vec4 s0 = texture(tex, ta);
    vec4 s1 = texture(tex, tb);
    highp float phase = floor(fract(pv) * 3.0);
    vec4 p0 = vec4(s0.rgb, s1.r);
    vec4 p1 = vec4(s0.gb, s1.rg);
    vec4 p2 = vec4(s0.b, s1.rgb);
    color = phase < 0.5 ? p0 : (phase < 1.5 ? p1 : p2);
}
"
}

/// Packed RGB -> RGBA8 packing shader with int8 XOR 0x80 bias (2D source, pass 2).
///
/// Same packing logic and vertex shader as [`generate_packed_rgba8_shader_2d`], with the XOR
/// 0x80 bias applied via quantize+mod: `floor(v * 255 + 0.5) + 128 mod 256 /
/// 255`.
pub(super) fn generate_packed_rgba8_int8_shader_2d() -> &'static str {
    "\
#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D tex;
in highp vec2 ta;
in highp vec2 tb;
in highp float pv;
out vec4 color;

#ifdef QUANT_MAPPED
uniform highp vec3 q_scale;   // q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi)
uniform highp vec3 q_offset;
uniform highp vec3 q_lo;
uniform highp vec3 q_hi;
uniform highp vec3 q_zero;    // zero point / 255; q_wrap marks a negative stored value
uniform highp vec3 q_wrap;
highp vec3 quantize(highp vec3 v) {
    highp vec3 q = clamp(floor(v * q_scale + q_offset), q_lo, q_hi);
    return q * (1.0 / 255.0) + q_zero + step(q, q_wrap) * (256.0 / 255.0);
}
#else
// The plain XOR 0x80 bias, `(q + 128) mod 256`, as the CPU `byte ^ 0x80`.
vec4 int8_bias(vec4 v) {
    vec4 q = floor(v * 255.0 + 0.5);
    return mod(q + 128.0, 256.0) / 255.0;
}
#endif

void main() {
    vec4 s0 = texture(tex, ta);
    vec4 s1 = texture(tex, tb);
    int phase = int(floor(fract(pv) * 3.0));
    // The channels by phase, then the int8 bias.
#ifdef QUANT_MAPPED
    // Quantize per pixel: a packed texel mixes channels by phase.
    vec3 q0 = quantize(s0.rgb);
    vec3 q1 = quantize(s1.rgb);
    if (phase == 0) {
        color = vec4(q0.r, q0.g, q0.b, q1.r);
    } else if (phase == 1) {
        color = vec4(q0.g, q0.b, q1.r, q1.g);
    } else {
        color = vec4(q0.b, q1.r, q1.g, q1.b);
    }
#else
    if (phase == 0) {
        color = int8_bias(vec4(s0.r, s0.g, s0.b, s1.r));
    } else if (phase == 1) {
        color = int8_bias(vec4(s0.g, s0.b, s1.r, s1.g));
    } else {
        color = int8_bias(vec4(s0.b, s1.r, s1.g, s1.b));
    }
#endif
}
"
}

/// Semi-planar YUV (NV12/NV16/NV24) → RGBA from an R8 `sampler2D` (ES 3.0 core).
///
/// The combined semi-planar buffer is imported as a single-plane R8 EGLImage
/// (width = `effective_row_stride`, height = luma_h + chroma_h) and bound as
/// `TEXTURE_2D`.  Y and UV texels are addressed directly with `texelFetch`,
/// parameterised by uniforms so one program serves all three subsamplings.
///
/// Uniforms:
///   * `img_size`     — logical (W, H); Y plane occupies rows [0, H).
///   * `tex_width`    — R8 texture width (= even buffer width / effective stride).
///   * `chroma_shift` — (cx, cy) right-shifts: NV12=(1,1), NV16=(1,0), NV24=(0,0).
///   * `chroma_lines`  — R8 buffer rows per image-chroma-row: NV12/NV16=1,
///     NV24=2 (NV24's 2W-byte CbCr row wraps at `tex_width`, spanning 2 rows;
///     the shader's `carry` term handles the wrap).
///
/// Vertex varying is `tc` (vec2, matching `generate_vertex_shader`).
///
/// Returns `shaders_common::NV_RGBA_FRAGMENT`.
pub(super) fn generate_nv_to_rgba_shader_2d() -> &'static str {
    super::shaders_common::NV_RGBA_FRAGMENT
}

/// Int8 variant of [`generate_nv_to_rgba_shader_2d`], used when the
/// destination dtype is i8.
pub(super) fn generate_nv_to_rgba_int8_shader_2d() -> &'static str {
    super::shaders_common::NV_RGBA_INT8_FRAGMENT
}

/// Bilinear variant of [`generate_nv_to_rgba_shader_2d`], used when the draw
/// rescales the source crop.
pub(super) fn generate_nv_to_rgba_bilinear_shader_2d() -> &'static str {
    super::shaders_common::NV_RGBA_BILINEAR_FRAGMENT
}

/// Int8 variant of [`generate_nv_to_rgba_bilinear_shader_2d`].
pub(super) fn generate_nv_to_rgba_bilinear_int8_shader_2d() -> &'static str {
    super::shaders_common::NV_RGBA_BILINEAR_INT8_FRAGMENT
}

/// Hardware-filtered variant of [`generate_nv_to_rgba_bilinear_shader_2d`],
/// used when the chroma plane is bound as its own texture.
pub(super) fn generate_nv_to_rgba_hw_bilinear_shader_2d() -> &'static str {
    super::shaders_common::NV_RGBA_HW_BILINEAR_FRAGMENT
}

/// Int8 variant of [`generate_nv_to_rgba_hw_bilinear_shader_2d`].
pub(super) fn generate_nv_to_rgba_hw_bilinear_int8_shader_2d() -> &'static str {
    super::shaders_common::NV_RGBA_HW_BILINEAR_INT8_FRAGMENT
}

/// Y2Y variant of the bilinear NV shader, sampling an NV12 import
/// through `GL_EXT_YUV_target`.
pub(super) fn generate_nv_to_rgba_y2y_shader() -> &'static str {
    super::shaders_common::NV_RGBA_Y2Y_FRAGMENT
}

/// Int8 variant of [`generate_nv_to_rgba_y2y_shader`].
pub(super) fn generate_nv_to_rgba_y2y_int8_shader() -> &'static str {
    super::shaders_common::NV_RGBA_Y2Y_INT8_FRAGMENT
}

/// Packed RGB → RGBA from an R8 view of the buffer, for draws that do not
/// rescale. See `shaders_common::RGB_R8_RGBA_FRAGMENT`.
pub(super) fn generate_rgb_r8_to_rgba_shader_2d() -> &'static str {
    super::shaders_common::RGB_R8_RGBA_FRAGMENT
}

/// Int8 variant of [`generate_rgb_r8_to_rgba_shader_2d`].
pub(super) fn generate_rgb_r8_to_rgba_int8_shader_2d() -> &'static str {
    super::shaders_common::RGB_R8_RGBA_INT8_FRAGMENT
}

/// Shader-filtered bilinear variant of [`generate_rgb_r8_to_rgba_shader_2d`].
pub(super) fn generate_rgb_r8_to_rgba_bilinear_shader_2d() -> &'static str {
    super::shaders_common::RGB_R8_RGBA_BILINEAR_FRAGMENT
}

/// Int8 variant of [`generate_rgb_r8_to_rgba_bilinear_shader_2d`].
pub(super) fn generate_rgb_r8_to_rgba_bilinear_int8_shader_2d() -> &'static str {
    super::shaders_common::RGB_R8_RGBA_BILINEAR_INT8_FRAGMENT
}

/// Hardware-assisted bilinear variant of
/// [`generate_rgb_r8_to_rgba_shader_2d`]: rows blended by the texture unit.
pub(super) fn generate_rgb_r8_to_rgba_hw_bilinear_shader_2d() -> &'static str {
    super::shaders_common::RGB_R8_RGBA_HW_BILINEAR_FRAGMENT
}

/// Int8 variant of [`generate_rgb_r8_to_rgba_hw_bilinear_shader_2d`].
pub(super) fn generate_rgb_r8_to_rgba_hw_bilinear_int8_shader_2d() -> &'static str {
    super::shaders_common::RGB_R8_RGBA_HW_BILINEAR_INT8_FRAGMENT
}

/// HWC → layer-first (CHW) repack compute shader for int8 protos.
///
/// Reads proto data from an SSBO in row-major HWC layout `(H, W, num_protos)`.
/// Writes to a `GL_R32I` `GL_TEXTURE_2D_ARRAY` with one proto per layer via
/// `imageStore`. Each workgroup thread handles one `(x, y)` position and
/// writes all `num_protos` layers.
///
/// The SSBO stores raw `i8` bytes packed as `int[]` (4 bytes per element).
/// The shader extracts individual bytes and sign-extends them.
///
/// Requires GLES 3.1+.
pub(super) fn generate_proto_repack_compute_shader() -> &'static str {
    "\
#version 310 es
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer ProtoSSBO {
    int packed_data[];
};

layout(r32i, binding = 0) writeonly uniform highp iimage2DArray dst_tex;

uniform int width;
uniform int height;
uniform int num_protos;

void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);

    if (x >= width || y >= height) return;

    int base = (y * width + x) * num_protos;

    for (int k = 0; k < num_protos; k++) {
        int byte_offset = base + k;
        int word_idx = byte_offset >> 2;
        int byte_idx = byte_offset & 3;
        int word = packed_data[word_idx];
        int val = (word >> (byte_idx * 8)) & 0xFF;
        if (val >= 128) val -= 256;
        imageStore(dst_tex, ivec3(x, y, k), ivec4(val, 0, 0, 0));
    }
}
"
}

/// An int8 shader built with the uniform output mapping of its `quantize()`:
/// `QUANT_MAPPED` defined after the `#version` line.
pub(super) fn quant_mapped(src: &str) -> String {
    match src.split_once('\n') {
        Some((version, rest)) => format!("{version}\n#define QUANT_MAPPED\n{rest}"),
        None => src.to_owned(),
    }
}

#[cfg(test)]
mod quant_build_tests {
    /// Every int8 shader carries both `quantize()` builds; the mapped build keeps `#version` first.
    #[test]
    fn int8_shaders_build_both_ways() {
        let int8 = [
            super::generate_texture_int8_shader(),
            super::generate_texture_int8_shader_yuv(),
            super::generate_planar_rgb_int8_shader(),
            super::generate_planar_rgb_int8_shader_2d(),
            super::generate_packed_rgba8_int8_shader_2d(),
            super::generate_nv_to_rgba_int8_shader_2d(),
            super::generate_nv_to_rgba_bilinear_int8_shader_2d(),
            super::generate_nv_to_rgba_hw_bilinear_int8_shader_2d(),
            super::generate_nv_to_rgba_y2y_int8_shader(),
            super::super::shaders_common::YUYV_RGBA_2D_INT8_FRAGMENT,
        ];
        for src in int8 {
            assert!(src.contains("#ifdef QUANT_MAPPED"), "{src}");
            let mapped = super::quant_mapped(src);
            let mut lines = mapped.lines();
            assert!(lines.next().unwrap().starts_with("#version"));
            assert_eq!(lines.next(), Some("#define QUANT_MAPPED"));
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tc_precision {
    /// Every shader this module can link, paired with its source: each
    /// generator here, plus the `shaders_common` fragment constants that
    /// carry a `tc` and are linked directly.
    fn all_shaders() -> Vec<(&'static str, &'static str)> {
        vec![
            ("generate_vertex_shader", super::generate_vertex_shader()),
            (
                "generate_packed_rgba8_vertex_shader",
                super::generate_packed_rgba8_vertex_shader(),
            ),
            (
                "generate_texture_fragment_shader",
                super::generate_texture_fragment_shader(),
            ),
            (
                "generate_texture_fragment_shader_yuv",
                super::generate_texture_fragment_shader_yuv(),
            ),
            (
                "generate_planar_rgb_shader",
                super::generate_planar_rgb_shader(),
            ),
            (
                "generate_texture_int8_shader",
                super::generate_texture_int8_shader(),
            ),
            (
                "generate_texture_int8_shader_yuv",
                super::generate_texture_int8_shader_yuv(),
            ),
            (
                "generate_planar_rgb_int8_shader",
                super::generate_planar_rgb_int8_shader(),
            ),
            (
                "generate_planar_rgb_shader_2d",
                super::generate_planar_rgb_shader_2d(),
            ),
            (
                "generate_planar_rgb_int8_shader_2d",
                super::generate_planar_rgb_int8_shader_2d(),
            ),
            (
                "generate_segmentation_shader",
                super::generate_segmentation_shader(),
            ),
            (
                "generate_instanced_segmentation_shader",
                super::generate_instanced_segmentation_shader(),
            ),
            (
                "generate_proto_segmentation_shader",
                super::generate_proto_segmentation_shader(),
            ),
            (
                "generate_proto_segmentation_shader_int8_nearest",
                super::generate_proto_segmentation_shader_int8_nearest(),
            ),
            (
                "generate_proto_segmentation_shader_int8_bilinear",
                super::generate_proto_segmentation_shader_int8_bilinear(),
            ),
            (
                "generate_proto_dequant_shader_int8",
                super::generate_proto_dequant_shader_int8(),
            ),
            (
                "generate_proto_segmentation_shader_int8_packed_nearest",
                super::generate_proto_segmentation_shader_int8_packed_nearest(),
            ),
            (
                "generate_proto_segmentation_shader_int8_packed_bilinear",
                super::generate_proto_segmentation_shader_int8_packed_bilinear(),
            ),
            (
                "generate_proto_dequant_shader_int8_packed",
                super::generate_proto_dequant_shader_int8_packed(),
            ),
            (
                "generate_proto_segmentation_shader_f32",
                super::generate_proto_segmentation_shader_f32(),
            ),
            (
                "generate_packed_f32_nhwc_shader",
                super::generate_packed_f32_nhwc_shader(),
            ),
            (
                "generate_planar_rgb_f16_packed_shader",
                super::generate_planar_rgb_f16_packed_shader(),
            ),
            (
                "generate_float_nhwc_packed_shader",
                super::generate_float_nhwc_packed_shader(),
            ),
            (
                "generate_float_rgba_shader",
                super::generate_float_rgba_shader(),
            ),
            ("generate_color_shader", super::generate_color_shader()),
            (
                "generate_packed_rgba8_shader_2d",
                super::generate_packed_rgba8_shader_2d(),
            ),
            (
                "generate_packed_rgba8_int8_shader_2d",
                super::generate_packed_rgba8_int8_shader_2d(),
            ),
            (
                "generate_nv_to_rgba_shader_2d",
                super::generate_nv_to_rgba_shader_2d(),
            ),
            (
                "generate_nv_to_rgba_int8_shader_2d",
                super::generate_nv_to_rgba_int8_shader_2d(),
            ),
            (
                "generate_nv_to_rgba_bilinear_shader_2d",
                super::generate_nv_to_rgba_bilinear_shader_2d(),
            ),
            (
                "generate_nv_to_rgba_bilinear_int8_shader_2d",
                super::generate_nv_to_rgba_bilinear_int8_shader_2d(),
            ),
            (
                "generate_nv_to_rgba_hw_bilinear_shader_2d",
                super::generate_nv_to_rgba_hw_bilinear_shader_2d(),
            ),
            (
                "generate_nv_to_rgba_hw_bilinear_int8_shader_2d",
                super::generate_nv_to_rgba_hw_bilinear_int8_shader_2d(),
            ),
            (
                "generate_nv_to_rgba_y2y_shader",
                super::generate_nv_to_rgba_y2y_shader(),
            ),
            (
                "generate_nv_to_rgba_y2y_int8_shader",
                super::generate_nv_to_rgba_y2y_int8_shader(),
            ),
            (
                "generate_rgb_r8_to_rgba_shader_2d",
                super::generate_rgb_r8_to_rgba_shader_2d(),
            ),
            (
                "generate_rgb_r8_to_rgba_int8_shader_2d",
                super::generate_rgb_r8_to_rgba_int8_shader_2d(),
            ),
            (
                "generate_rgb_r8_to_rgba_bilinear_shader_2d",
                super::generate_rgb_r8_to_rgba_bilinear_shader_2d(),
            ),
            (
                "generate_rgb_r8_to_rgba_bilinear_int8_shader_2d",
                super::generate_rgb_r8_to_rgba_bilinear_int8_shader_2d(),
            ),
            (
                "generate_rgb_r8_to_rgba_hw_bilinear_shader_2d",
                super::generate_rgb_r8_to_rgba_hw_bilinear_shader_2d(),
            ),
            (
                "generate_rgb_r8_to_rgba_hw_bilinear_int8_shader_2d",
                super::generate_rgb_r8_to_rgba_hw_bilinear_int8_shader_2d(),
            ),
            (
                "generate_proto_repack_compute_shader",
                super::generate_proto_repack_compute_shader(),
            ),
            // Linked straight from the constant, with no generator wrapper.
            (
                "YUYV_RGBA_2D_FRAGMENT",
                super::super::shaders_common::YUYV_RGBA_2D_FRAGMENT,
            ),
            (
                "YUYV_RGBA_2D_INT8_FRAGMENT",
                super::super::shaders_common::YUYV_RGBA_2D_INT8_FRAGMENT,
            ),
            (
                "YUYV_PAIRS_2D_FRAGMENT",
                super::super::shaders_common::YUYV_PAIRS_2D_FRAGMENT,
            ),
            (
                "YUYV_PAIRS_2D_INT8_FRAGMENT",
                super::super::shaders_common::YUYV_PAIRS_2D_INT8_FRAGMENT,
            ),
            (
                "NV_RGBA_FRAGMENT",
                super::super::shaders_common::NV_RGBA_FRAGMENT,
            ),
            (
                "NV_RGBA_INT8_FRAGMENT",
                super::super::shaders_common::NV_RGBA_INT8_FRAGMENT,
            ),
            (
                "NV_RGBA_BILINEAR_FRAGMENT",
                super::super::shaders_common::NV_RGBA_BILINEAR_FRAGMENT,
            ),
            (
                "NV_RGBA_BILINEAR_INT8_FRAGMENT",
                super::super::shaders_common::NV_RGBA_BILINEAR_INT8_FRAGMENT,
            ),
            (
                "NV_RGBA_HW_BILINEAR_FRAGMENT",
                super::super::shaders_common::NV_RGBA_HW_BILINEAR_FRAGMENT,
            ),
            (
                "NV_RGBA_HW_BILINEAR_INT8_FRAGMENT",
                super::super::shaders_common::NV_RGBA_HW_BILINEAR_INT8_FRAGMENT,
            ),
            (
                "NV_RGBA_HW_NEAREST_INT8_FRAGMENT",
                super::super::shaders_common::NV_RGBA_HW_NEAREST_INT8_FRAGMENT,
            ),
            (
                "MM21_RGBA_FRAGMENT",
                super::super::shaders_common::MM21_RGBA_FRAGMENT,
            ),
            (
                "MM21_RGBA_INT8_FRAGMENT",
                super::super::shaders_common::MM21_RGBA_INT8_FRAGMENT,
            ),
            (
                "MM21_RGBA_BILINEAR_FRAGMENT",
                super::super::shaders_common::MM21_RGBA_BILINEAR_FRAGMENT,
            ),
            (
                "MM21_RGBA_BILINEAR_INT8_FRAGMENT",
                super::super::shaders_common::MM21_RGBA_BILINEAR_INT8_FRAGMENT,
            ),
            (
                "NV_RGBA_Y2Y_FRAGMENT",
                super::super::shaders_common::NV_RGBA_Y2Y_FRAGMENT,
            ),
            (
                "NV_RGBA_Y2Y_INT8_FRAGMENT",
                super::super::shaders_common::NV_RGBA_Y2Y_INT8_FRAGMENT,
            ),
            (
                "RGB_R8_RGBA_FRAGMENT",
                super::super::shaders_common::RGB_R8_RGBA_FRAGMENT,
            ),
            (
                "RGB_R8_RGBA_INT8_FRAGMENT",
                super::super::shaders_common::RGB_R8_RGBA_INT8_FRAGMENT,
            ),
            (
                "RGB_R8_RGBA_BILINEAR_FRAGMENT",
                super::super::shaders_common::RGB_R8_RGBA_BILINEAR_FRAGMENT,
            ),
            (
                "RGB_R8_RGBA_BILINEAR_INT8_FRAGMENT",
                super::super::shaders_common::RGB_R8_RGBA_BILINEAR_INT8_FRAGMENT,
            ),
            (
                "RGB_R8_RGBA_HW_BILINEAR_FRAGMENT",
                super::super::shaders_common::RGB_R8_RGBA_HW_BILINEAR_FRAGMENT,
            ),
            (
                "RGB_R8_RGBA_HW_BILINEAR_INT8_FRAGMENT",
                super::super::shaders_common::RGB_R8_RGBA_HW_BILINEAR_INT8_FRAGMENT,
            ),
            (
                "YUYV_LUMA_R8_FRAGMENT",
                super::super::shaders_common::YUYV_LUMA_R8_FRAGMENT,
            ),
            (
                "YUYV_LUMA_R8_INT8_FRAGMENT",
                super::super::shaders_common::YUYV_LUMA_R8_INT8_FRAGMENT,
            ),
            (
                "YUYV_LUMA_R8_BILINEAR_FRAGMENT",
                super::super::shaders_common::YUYV_LUMA_R8_BILINEAR_FRAGMENT,
            ),
            (
                "YUYV_LUMA_R8_BILINEAR_INT8_FRAGMENT",
                super::super::shaders_common::YUYV_LUMA_R8_BILINEAR_INT8_FRAGMENT,
            ),
            (
                "YUYV_LUMA_R8_HW_BILINEAR_FRAGMENT",
                super::super::shaders_common::YUYV_LUMA_R8_HW_BILINEAR_FRAGMENT,
            ),
            (
                "YUYV_LUMA_R8_HW_BILINEAR_INT8_FRAGMENT",
                super::super::shaders_common::YUYV_LUMA_R8_HW_BILINEAR_INT8_FRAGMENT,
            ),
            (
                "LUMA_2D_FRAGMENT",
                super::super::shaders_common::LUMA_2D_FRAGMENT,
            ),
            (
                "LUMA_2D_INT8_FRAGMENT",
                super::super::shaders_common::LUMA_2D_INT8_FRAGMENT,
            ),
            (
                "NV12_LUMA_FRAGMENT",
                super::super::shaders_common::NV12_LUMA_FRAGMENT,
            ),
            (
                "NV12_CHROMA_R8_FRAGMENT",
                super::super::shaders_common::NV12_CHROMA_R8_FRAGMENT,
            ),
            (
                "YUYV_PAIRS_BILINEAR_2D_FRAGMENT",
                super::super::shaders_common::YUYV_PAIRS_BILINEAR_2D_FRAGMENT,
            ),
            (
                "YUYV_PAIRS_BILINEAR_2D_INT8_FRAGMENT",
                super::super::shaders_common::YUYV_PAIRS_BILINEAR_2D_INT8_FRAGMENT,
            ),
        ]
    }

    /// `src` with `//` and `/* */` comments stripped.
    fn strip_comments(src: &str) -> String {
        let b = src.as_bytes();
        let mut out = String::with_capacity(src.len());
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            } else if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(b.len());
            } else {
                out.push(b[i] as char);
                i += 1;
            }
        }
        out
    }

    /// Byte offsets of every occurrence of the identifier `tc` — `tc` with a
    /// non-identifier character (or nothing) on each side, so `tc.x` counts
    /// and `tcoord` does not.
    fn tc_identifier_offsets(src: &str) -> Vec<usize> {
        let b = src.as_bytes();
        let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        let mut out = Vec::new();
        let mut i = 0;
        while let Some(k) = src[i..].find("tc") {
            let at = i + k;
            let before_ok = at == 0 || !ident(b[at - 1]);
            let after_ok = at + 2 >= b.len() || !ident(b[at + 2]);
            if before_ok && after_ok {
                out.push(at);
            }
            i = at + 2;
        }
        out
    }

    /// How many of those occurrences are `tc` handed verbatim to a texture
    /// fetch: the exact shape `texture(<sampler>, tc)`.
    fn verbatim_fetch_count(src: &str) -> usize {
        let mut n = 0;
        let mut i = 0;
        while let Some(k) = src[i..].find("texture(") {
            let at = i + k + "texture(".len();
            let rest = &src[at..];
            let name_len = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(0);
            if name_len > 0 && rest[name_len..].starts_with(", tc)") {
                n += 1;
            }
            i = at;
        }
        n
    }

    /// The effective precision of the `in ... vec2 tc;` declaration, and
    /// whether the shader does anything with `tc` beyond handing it straight
    /// to a texture fetch. `None` when the shader has no `tc` input.
    fn tc_precision_and_use(src: &str) -> Option<(&'static str, bool)> {
        let src = &strip_comments(src);
        let decl = src
            .lines()
            .find(|l| l.trim_start().starts_with("in ") && l.trim_end().ends_with("vec2 tc;"))?;
        let declared = if decl.contains("highp") {
            Some("highp")
        } else if decl.contains("mediump") {
            Some("mediump")
        } else if decl.contains("lowp") {
            Some("lowp")
        } else {
            None
        };
        let file_default = src
            .lines()
            .find_map(|l| l.trim().strip_prefix("precision ")?.strip_suffix(" float;"))
            .map(|p| match p {
                "highp" => "highp",
                "mediump" => "mediump",
                "lowp" => "lowp",
                _ => "unknown",
            })
            .unwrap_or("unknown");
        let effective = declared.unwrap_or(file_default);
        // Every `tc` outside the declaration line, minus the ones that are a
        // verbatim `texture(sampler, tc)` argument.
        let in_decl = tc_identifier_offsets(decl).len();
        let total = tc_identifier_offsets(src).len() - in_decl;
        Some((effective, total > verbatim_fetch_count(src)))
    }

    /// Every vertex shader computes at `highp`, so the coordinates it passes
    /// on are not rounded to fp16 before interpolation.
    #[test]
    fn vertex_shaders_compute_at_highp() {
        let vertex_shaders = [
            ("generate_vertex_shader", super::generate_vertex_shader()),
            (
                "generate_packed_rgba8_vertex_shader",
                super::generate_packed_rgba8_vertex_shader(),
            ),
            (
                "NV_HW_NEAREST_VERTEX_SHADER",
                super::super::shaders_common::NV_HW_NEAREST_VERTEX_SHADER,
            ),
        ];
        for (name, src) in vertex_shaders {
            let src = strip_comments(src);
            assert!(src.contains("gl_Position"), "{name} is not a vertex shader");
            let default = src
                .lines()
                .find_map(|l| l.trim().strip_prefix("precision ")?.strip_suffix(" float;"));
            assert!(
                matches!(default, None | Some("highp")),
                "{name} sets its default float precision to {default:?}"
            );
            for line in src.lines().map(str::trim) {
                let Some(decl) = line.strip_prefix("out ") else {
                    continue;
                };
                assert!(
                    !decl.starts_with("mediump") && !decl.starts_with("lowp"),
                    "{name} declares `{line}`"
                );
            }
        }
    }

    /// A shader that does arithmetic on `tc` declares it `highp`.
    #[test]
    fn shaders_that_compute_on_tc_declare_it_highp() {
        let mut offenders = Vec::new();
        let mut checked = 0;
        for (name, src) in all_shaders() {
            let Some((precision, computes)) = tc_precision_and_use(src) else {
                continue;
            };
            checked += 1;
            if computes && precision != "highp" {
                offenders.push(format!("{name} (tc is {precision})"));
            }
        }
        // Cross-check the line parser against a substring test.
        let expected = all_shaders()
            .iter()
            .filter(|(_, src)| {
                [
                    "in vec2 tc;",
                    "in highp vec2 tc;",
                    "in mediump vec2 tc;",
                    "in lowp vec2 tc;",
                ]
                .iter()
                .any(|d| src.contains(d))
            })
            .count();
        assert_eq!(
            checked, expected,
            "the declaration parser matched {checked} shaders but {expected} contain an \
             `in ... vec2 tc;` declaration — the parser stopped matching one"
        );
        assert!(
            offenders.is_empty(),
            "these shaders do arithmetic on a `tc` that is not `highp`; on Mali the \
             fp16 ALU quantizes the sampled coordinate to a 2^-11 step, which is \
             0.625 texel on a 1280-wide source, and the measured shift was 0.40 \
             texel -- a truncation, not a rounding, so the error does not halve: \
             {offenders:?}"
        );
    }

    /// Every shader name the sources declare: each function in this file
    /// whose name starts with `generate_`, at any visibility, plus each
    /// `shaders_common` constant ending `_FRAGMENT` whose body carries a
    /// `tc`.
    fn shader_names_in_source() -> Vec<String> {
        let mut names = Vec::new();
        let this = include_str!("shaders.rs");
        let mut i = 0;
        // Match definitions (the `fn` keyword), not calls.
        while let Some(k) = this[i..].find("fn generate_") {
            let at = i + k + "fn ".len();
            let rest = &this[at..];
            let n = rest.find('(').unwrap_or(0);
            if n > 0
                && rest[..n]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                names.push(rest[..n].to_string());
            }
            i = at;
        }
        let common = include_str!("shaders_common.rs");
        let mut i = 0;
        while let Some(k) = common[i..].find("const ") {
            let at = i + k + "const ".len();
            let rest = &common[at..];
            let n = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(0);
            let name = &rest[..n];
            // `_FRAGMENT` also filters out GLSL's own `const` declarations.
            if n > 0 && name.ends_with("_FRAGMENT") {
                let body = &common[at + n..];
                let end = body.find("\npub(crate) const ").unwrap_or(body.len());
                // A constant assembled with `concat!` from `macro_rules!`
                // literals declares its inputs in those macros.
                let own = &body[..end];
                let declares_tc = own.contains("vec2 tc;")
                    || own.match_indices("!()").any(|(bang, _)| {
                        let start = own[..bang]
                            .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .map_or(0, |p| p + 1);
                        let def = format!("macro_rules! {} ", &own[start..bang]);
                        common.find(&def).is_some_and(|at| {
                            let text = &common[at + def.len()..];
                            let len = text.find("\nmacro_rules! ").unwrap_or(text.len());
                            text[..len].contains("vec2 tc;")
                        })
                    });
                if declares_tc {
                    names.push(name.to_string());
                }
            }
            i = at;
        }
        names
    }

    /// [`all_shaders`] names every shader the sources declare, with no omission or duplicate.
    #[test]
    fn the_list_names_every_shader() {
        let listed: Vec<String> = all_shaders().iter().map(|(n, _)| n.to_string()).collect();
        let mut unique = listed.clone();
        unique.sort();
        let dup_len = unique.len();
        unique.dedup();
        let duplicates: Vec<&String> = if unique.len() == dup_len {
            Vec::new()
        } else {
            listed
                .iter()
                .filter(|n| listed.iter().filter(|m| m == n).count() > 1)
                .collect()
        };
        assert!(
            duplicates.is_empty(),
            "`all_shaders` lists these names more than once: {duplicates:?}"
        );

        let mut declared = shader_names_in_source();
        declared.sort();
        declared.dedup();
        let missing: Vec<&String> = declared.iter().filter(|n| !unique.contains(n)).collect();
        let extra: Vec<&String> = unique.iter().filter(|n| !declared.contains(n)).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "`all_shaders` is out of step with the sources. Declared but not listed \
             (add them, so they are precision-checked): {missing:?}. Listed but not \
             declared (renamed or removed): {extra:?}"
        );
    }

    /// The `tc` identifier scan does not match a longer identifier.
    #[test]
    fn tc_scan_matches_the_identifier_only() {
        assert_eq!(tc_identifier_offsets("tc").len(), 1);
        assert_eq!(tc_identifier_offsets("tc.x * 2.0").len(), 1);
        assert_eq!(tc_identifier_offsets("vec3(tc, i)").len(), 1);
        assert_eq!(tc_identifier_offsets("tcoord + stc + tc_2").len(), 0);
        assert_eq!(verbatim_fetch_count("texture(tex, tc)"), 1);
        assert_eq!(verbatim_fetch_count("texture(tex, clamp(tc, a, b))"), 0);
        assert_eq!(verbatim_fetch_count("texture(tex, vec3(tc, i))"), 0);
    }

    /// A commented-out verbatim sample is not counted.
    #[test]
    fn a_commented_out_sample_does_not_mask_an_arithmetic_use() {
        let src = "\
#version 300 es
precision mediump float;
uniform sampler2D tex;
in vec2 tc;
out vec4 color;
void main(){
    // color = texture(tex, tc);
    color = texture(tex, clamp(tc, vec2(0.0), vec2(1.0)));
}
";
        assert_eq!(verbatim_fetch_count(&strip_comments(src)), 0);
        assert_eq!(
            tc_precision_and_use(src),
            Some(("mediump", true)),
            "the commented sample must not hide the clamp"
        );

        // The block-comment form, and a comment that is the only use.
        let only_comment = "\
#version 300 es
precision mediump float;
in vec2 tc;
void main(){ /* texture(tex, tc) */ color = vec4(0.0); }
";
        assert_eq!(tc_precision_and_use(only_comment), Some(("mediump", false)));
    }
}

#[cfg(test)]
mod probe_scope_tests {
    use super::{gl_error_level, ProbeScope};

    /// A probe logs GL errors at debug level while it lasts, nested or not, then restores the level.
    #[test]
    fn gl_errors_are_logged_at_debug_inside_a_probe() {
        assert_eq!(gl_error_level(), log::Level::Error);
        {
            let _probe = ProbeScope::enter();
            assert_eq!(gl_error_level(), log::Level::Debug);
            drop(ProbeScope::enter());
            assert_eq!(gl_error_level(), log::Level::Debug);
        }
        assert_eq!(gl_error_level(), log::Level::Error);
    }
}
