#ifndef TEXTURE_GLSL
#define TEXTURE_GLSL

#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require

#define USE_STOCH_TEXTURE_FILTERING 1

#include "types.h"

vec3 rgbe_to_rgb(vec4 rgbe) {
    const float f = exp2(255.0 * rgbe.w - 128.0);
    return rgbe.xyz * f;
}

// s_ args are wave-uniform, v_ args vary per lane; a _Uniform sampler with a divergent handle is undefined, not slow.

#if BINDLESS

layout(binding = TEXTURES_SAMPLER_SLOT) uniform sampler g_sampler;
layout(set = 1, binding = 0) uniform texture2D g_textures[];

// lod selection at the material sites; the samplers below size their own fetch
ivec2 texSize(const uint s_index) {
    return textureSize(g_textures[s_index & 0x00ffffff], 0);
}

vec4 UnpackTexel(vec4 res, const bool ycocg, const bool srgb) {
    if (ycocg) {
        res.rgb = YCoCg_to_RGB(res);
        res.a = 1.0;
    }
    if (srgb) {
        res.rgb = srgb_to_linear(res.rgb);
    }
    return res;
}

vec4 SampleBilinear_Uniform(const uint s_index, const vec2 v_uvs, const int v_lod, const vec2 v_rand, const bool s_maybe_YCoCg,
                            const bool s_maybe_SRGB) {
    const uint tex = s_index & 0x00ffffff;
#if USE_STOCH_TEXTURE_FILTERING
    const ivec2 size = max(textureSize(g_textures[tex], 0) >> v_lod, ivec2(1, 1));
    vec4 res = textureLod(sampler2D(g_textures[tex], g_sampler), v_uvs + (v_rand - 0.5) / vec2(size), float(v_lod));
#else // USE_STOCH_TEXTURE_FILTERING
    vec4 res = textureLod(sampler2D(g_textures[tex], g_sampler), v_uvs, float(v_lod));
#endif // USE_STOCH_TEXTURE_FILTERING
    return UnpackTexel(res, s_maybe_YCoCg && (s_index & TEX_YCOCG_BIT) != 0, s_maybe_SRGB && (s_index & TEX_SRGB_BIT) != 0);
}

vec4 SampleBilinear_NonUniform(const uint v_index, const vec2 v_uvs, const int v_lod, const vec2 v_rand, const bool v_maybe_YCoCg,
                               const bool v_maybe_SRGB) {
    const uint tex = v_index & 0x00ffffff;
#if USE_STOCH_TEXTURE_FILTERING
    const ivec2 size = max(textureSize(g_textures[nonuniformEXT(tex)], 0) >> v_lod, ivec2(1, 1));
    vec4 res = textureLod(sampler2D(g_textures[nonuniformEXT(tex)], g_sampler), v_uvs + (v_rand - 0.5) / vec2(size), float(v_lod));
#else // USE_STOCH_TEXTURE_FILTERING
    vec4 res = textureLod(sampler2D(g_textures[nonuniformEXT(tex)], g_sampler), v_uvs, float(v_lod));
#endif // USE_STOCH_TEXTURE_FILTERING
    return UnpackTexel(res, v_maybe_YCoCg && (v_index & TEX_YCOCG_BIT) != 0, v_maybe_SRGB && (v_index & TEX_SRGB_BIT) != 0);
}

vec4 SampleBilinear_Uniform(const uint s_index, const vec2 v_uvs, const int v_lod, const vec2 v_rand) {
    return SampleBilinear_Uniform(s_index, v_uvs, v_lod, v_rand, false, false);
}

vec4 SampleBilinear_NonUniform(const uint v_index, const vec2 v_uvs, const int v_lod, const vec2 v_rand) {
    return SampleBilinear_NonUniform(v_index, v_uvs, v_lod, v_rand, false, false);
}

// env map: the handle index comes from Params, so it is uniform in every dispatch
vec3 SampleLatlong_RGBE(const uint s_index, ivec2 s_tex_size, const vec3 v_dir, const float s_y_rotation, const vec2 v_rand) {
    const float theta = acos(clamp(v_dir[1], -1.0, 1.0)) / PI;
    const float r = sqrt(v_dir[0] * v_dir[0] + v_dir[2] * v_dir[2]);

    float phi = atan(v_dir[2], v_dir[0]) + s_y_rotation;
    if (phi < 0) {
        phi += 2 * PI;
    }
    if (phi > 2 * PI) {
        phi -= 2 * PI;
    }

    const float u = fract(0.5 * phi / PI);

    const uint tex = (s_index & 0x00ffffff);

#if USE_STOCH_TEXTURE_FILTERING
    const vec2 uvs = vec2(u, theta) + (v_rand / s_tex_size);
    const vec4 p00 = textureLod(sampler2D(g_textures[tex], g_sampler), uvs, 0.0);
    return rgbe_to_rgb(p00);
#else // USE_STOCH_TEXTURE_FILTERING
    const vec2 uvs = vec2(u, theta) * vec2(s_tex_size);

    const vec4 p00 = texelFetchOffset(g_textures[tex], ivec2(uvs), 0, ivec2(0, 0));
    const vec4 p01 = texelFetchOffset(g_textures[tex], ivec2(uvs), 0, ivec2(1, 0));
    const vec4 p10 = texelFetchOffset(g_textures[tex], ivec2(uvs), 0, ivec2(0, 1));
    const vec4 p11 = texelFetchOffset(g_textures[tex], ivec2(uvs), 0, ivec2(1, 1));

    const vec2 k = fract(uvs);

    const vec3 _p00 = rgbe_to_rgb(p00), _p01 = rgbe_to_rgb(p01);
    const vec3 _p10 = rgbe_to_rgb(p10), _p11 = rgbe_to_rgb(p11);

    const vec3 p0X = _p01 * k[0] + _p00 * (1 - k[0]);
    const vec3 p1X = _p11 * k[0] + _p10 * (1 - k[0]);

    return (p1X * k[1] + p0X * (1 - k[1]));
#endif // USE_STOCH_TEXTURE_FILTERING
}

vec3 SampleLatlong_RGBE(const uint s_index, const vec3 v_dir, const float s_y_rotation, const vec2 v_rand) {
    ivec2 s_tex_size = textureSize(g_textures[s_index & 0x00ffffff], 0);
    return SampleLatlong_RGBE(s_index, s_tex_size, v_dir, s_y_rotation, v_rand);
}

#else // BINDLESS

layout(std430, binding = TEXTURES_BUF_SLOT) readonly buffer Textures {
    atlas_texture_t g_textures[];
};

layout(binding = TEXTURE_ATLASES_SLOT) uniform sampler2DArray g_atlases[9];

// lod selection needs the mode-agnostic size: the atlas path reads it from the record
ivec2 texSize(const uint s_index) {
    const atlas_texture_t t = g_textures[s_index];
    const int w = int(t.size & ATLAS_TEX_WIDTH_BITS);
    const int h = int((t.size >> 16) & ATLAS_TEX_HEIGHT_BITS);
    return ivec2(w, h);
}

vec2 TransformUV(const vec2 v_uv, const vec2 v_px_off, const atlas_texture_t t, const int v_mip_level) {
    const vec2 pos = vec2(float(t.pos[v_mip_level] & 0xffff), float((t.pos[v_mip_level] >> 16) & 0xffff));
    vec2 size = {float(t.size & ATLAS_TEX_WIDTH_BITS), float((t.size >> 16) & ATLAS_TEX_HEIGHT_BITS)};
    if (((t.size >> 16) & ATLAS_TEX_MIPS_BIT) != 0) {
        size = vec2(float((t.size & ATLAS_TEX_WIDTH_BITS) >> v_mip_level),
                    float(((t.size >> 16) & ATLAS_TEX_HEIGHT_BITS) >> v_mip_level));
        size = max(size, vec2(MIN_ATLAS_TEXTURE_SIZE));
    }
    const vec2 uv = fract(v_uv + (v_px_off / size));
    return pos + uv * size;
}

vec4 UnpackAtlasTexel(vec4 res, const atlas_texture_t t, const bool ycocg, const bool srgb) {
    if (ycocg && ((t.size >> 16) & ATLAS_TEX_YCOCG_BIT) != 0) {
        res.rgb = YCoCg_to_RGB(res);
        res.a = 1.0;
    }
    if (srgb && (t.size & ATLAS_TEX_SRGB_BIT) != 0) {
        res.rgb = srgb_to_linear(res.rgb);
    }
    return res;
}

vec4 SampleBilinear_Uniform(const uint s_index, const vec2 v_uvs, const int v_lod, const vec2 v_rand, const bool s_maybe_YCoCg,
                            const bool s_maybe_SRGB) {
    const atlas_texture_t s_t = g_textures[s_index];

#if USE_STOCH_TEXTURE_FILTERING
    vec2 _uvs = TransformUV(v_uvs, v_rand - 0.5, s_t, v_lod) / vec2(TEXTURE_ATLAS_SIZE);
#else // USE_STOCH_TEXTURE_FILTERING
    // NOTE: This branch is incorrect now!
    vec2 _uvs = TransformUV(v_uvs, vec2(0.0), s_t, v_lod) / vec2(TEXTURE_ATLAS_SIZE);
#endif // USE_STOCH_TEXTURE_FILTERING

    const float page = float((s_t.page[v_lod / 4] >> (v_lod % 4) * 8) & 0xff);
    vec4 res = textureLod(g_atlases[s_t.atlas], vec3(_uvs, page), 0.0);
    return UnpackAtlasTexel(res, s_t, s_maybe_YCoCg && ((s_t.size >> 16) & ATLAS_TEX_YCOCG_BIT) != 0,
                            s_maybe_SRGB && (s_t.size & ATLAS_TEX_SRGB_BIT) != 0);
}

vec4 SampleBilinear_NonUniform(const uint v_index, const vec2 v_uvs, const int v_lod, const vec2 v_rand, const bool v_maybe_YCoCg,
                               const bool v_maybe_SRGB) {
    const atlas_texture_t v_t = g_textures[v_index];

#if USE_STOCH_TEXTURE_FILTERING
    vec2 _uvs = TransformUV(v_uvs, v_rand - 0.5, v_t, v_lod) / vec2(TEXTURE_ATLAS_SIZE);
#else // USE_STOCH_TEXTURE_FILTERING
    // NOTE: This branch is incorrect now!
    vec2 _uvs = TransformUV(v_uvs, vec2(0.0), v_t, v_lod) / vec2(TEXTURE_ATLAS_SIZE);
#endif // USE_STOCH_TEXTURE_FILTERING

    const float page = float((v_t.page[v_lod / 4] >> (v_lod % 4) * 8) & 0xff);
    vec4 res = textureLod(g_atlases[nonuniformEXT(v_t.atlas)], vec3(_uvs, page), 0.0);
    return UnpackAtlasTexel(res, v_t, v_maybe_YCoCg && ((v_t.size >> 16) & ATLAS_TEX_YCOCG_BIT) != 0,
                            v_maybe_SRGB && (v_t.size & ATLAS_TEX_SRGB_BIT) != 0);
}

vec4 SampleBilinear_Uniform(const uint s_index, const vec2 v_uvs, const int v_lod, const vec2 v_rand) {
    return SampleBilinear_Uniform(s_index, v_uvs, v_lod, v_rand, false, false);
}

vec4 SampleBilinear_NonUniform(const uint v_index, const vec2 v_uvs, const int v_lod, const vec2 v_rand) {
    return SampleBilinear_NonUniform(v_index, v_uvs, v_lod, v_rand, false, false);
}

vec3 SampleLatlong_RGBE(const atlas_texture_t t, const vec3 v_dir, float s_y_rotation, const vec2 v_rand) {
    const float theta = acos(clamp(v_dir[1], -1.0, 1.0)) / PI;
    float phi = atan(v_dir[2], v_dir[0]) + s_y_rotation;
    if (phi < 0) {
        phi += 2 * PI;
    }
    if (phi > 2 * PI) {
        phi -= 2 * PI;
    }

    const float u = fract(0.5 * phi / PI);
    // jitter phase and wrap must match the CPU/bindless fetch: [0,1) texels + Repeat wrap, computed in texel space
    vec2 uvs = TransformUV(vec2(u, theta), v_rand, t, 0);
    const int page = int(t.page[0] & 0xff);

#if USE_STOCH_TEXTURE_FILTERING
    const vec4 p00 = texelFetch(g_atlases[t.atlas], ivec3(uvs, page), 0);
    return rgbe_to_rgb(p00);
#else // USE_STOCH_TEXTURE_FILTERING
    const vec4 p00 = texelFetchOffset(g_atlases[t.atlas], ivec3(uvs, page), 0, ivec2(0, 0));
    const vec4 p01 = texelFetchOffset(g_atlases[t.atlas], ivec3(uvs, page), 0, ivec2(1, 0));
    const vec4 p10 = texelFetchOffset(g_atlases[t.atlas], ivec3(uvs, page), 0, ivec2(0, 1));
    const vec4 p11 = texelFetchOffset(g_atlases[t.atlas], ivec3(uvs, page), 0, ivec2(1, 1));

    const vec2 k = fract(uvs);

    const vec3 _p00 = rgbe_to_rgb(p00), _p01 = rgbe_to_rgb(p01);
    const vec3 _p10 = rgbe_to_rgb(p10), _p11 = rgbe_to_rgb(p11);

    const vec3 p0X = _p01 * k[0] + _p00 * (1 - k[0]);
    const vec3 p1X = _p11 * k[0] + _p10 * (1 - k[0]);

    return (p1X * k[1] + p0X * (1 - k[1]));
#endif // USE_STOCH_TEXTURE_FILTERING
}

#endif // BINDLESS

#endif // TEXTURE_GLSL
