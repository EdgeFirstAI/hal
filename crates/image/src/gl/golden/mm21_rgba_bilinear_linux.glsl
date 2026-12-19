#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D src;
uniform highp sampler2D uv_tex;
uniform ivec2 img_size;
// Tiles across one image row, and log2 of the tiles per texture row.
uniform int tile_cols;
uniform int tile_group;
// Inclusive texel bounds (x0, y0, x1, y1) of the source crop: every tap is
// clamped to them.
uniform ivec4 src_rect;
// Per-tensor colorimetry (YUV→RGB matrix + range), set by draw_nv_texture_2d
// from the source tensor's resolved colorimetry.
uniform float y_offset;
uniform float y_scale;
uniform float c_vr;
uniform float c_ug;
uniform float c_vg;
uniform float c_ub;
in vec3 fragPos;
in vec2 tc;
out vec4 color;

// Floors expanded luma at 0; the top is not capped.
vec3 nv_yuv_to_rgb(float yv, float u, float v) {
    float yp = max((yv - y_offset) * y_scale, 0.0);
    float up = u - 128.0 / 255.0;
    float vp = v - 128.0 / 255.0;
    return clamp(vec3(yp + c_vr * vp, yp - c_ug * up - c_vg * vp, yp + c_ub * up), 0.0, 1.0);
}

// The texel holding byte (x, y) of a plane of 16-byte-wide tiles
// `1 << h_shift` rows tall.
ivec2 mm21_texel(int x, int y, int h_shift) {
    int t = (y >> h_shift) * tile_cols + (x >> 4);
    int b = ((y & ((1 << h_shift) - 1)) << 4) | (x & 15);
    int g = t & ((1 << tile_group) - 1);
    return ivec2((g << (h_shift + 4)) | b, t >> tile_group);
}

vec3 nv_rgb(int x, int y) {
    float yv = texelFetch(src, mm21_texel(x, y, 5), 0).r;
    ivec2 c = mm21_texel(x & ~1, y >> 1, 4);
    float u = texelFetch(uv_tex, c, 0).r;
    float v = texelFetch(uv_tex, c + ivec2(1, 0), 0).r;
    return nv_yuv_to_rgb(yv, u, v);
}

void main() {
    vec2 p = tc * vec2(img_size) - 0.5;
    vec2 p0 = floor(p);
    vec2 f = p - p0;
    ivec2 i0 = clamp(ivec2(p0), src_rect.xy, src_rect.zw);
    ivec2 i1 = clamp(ivec2(p0) + 1, src_rect.xy, src_rect.zw);
    vec3 rgb = mix(mix(nv_rgb(i0.x, i0.y), nv_rgb(i1.x, i0.y), f.x),
                   mix(nv_rgb(i0.x, i1.y), nv_rgb(i1.x, i1.y), f.x), f.y);
    color = vec4(rgb, 1.0);
}
