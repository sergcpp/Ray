#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_KHR_shader_subgroup_ballot : require

#include "shade_interface.h"
#include "bucket_common.h"
#include "common.glsl"
#include "envmap.glsl"
#include "texture.glsl"
#include "light_bvh.glsl"
#include "traverse_bvh.glsl"
#if CACHE_UPDATE || CACHE_QUERY
    #include "spatial_radiance_cache.glsl"
#endif

layout(push_constant) uniform UniformParams {
    Params g_params;
};

layout(std430, binding = HITS_BUF_SLOT) readonly buffer Hits {
    hit_data_t g_hits[];
};

layout(std430, binding = RAYS_BUF_SLOT) readonly buffer Rays {
    ray_data_t g_rays[];
};

#if !PRIMARY
layout(std430, binding = SORT_RAY_INDICES_BUF_SLOT) readonly buffer SortRayIndices {
    uint g_sort_ray_indices[];
};
#endif

// bucket-partitioned shade: bucket_perm maps bucket position -> slot index (sort slots for
// secondary, pixel slots for primary); bucket_scan writes the range offsets into the scratch.
// Every shade variant (cache-Update included) is dispatched through the partition, so all
// variants declare these four buffers.
layout(std430, binding = BUCKET_PERM_BUF_SLOT) readonly buffer BucketPerm {
    uint g_bucket_perm[];
};
layout(std430, binding = BUCKET_SCRATCH_BUF_SLOT) readonly buffer BucketScratch {
    uint g_bucket_scratch[];
};
layout(std430, binding = BUCKET_KEYS_BUF_SLOT) readonly buffer BucketKeys {
    uint g_bucket_keys[];
};
layout(std430, binding = MIX_WEIGHTS_BUF_SLOT) readonly buffer MixWeights {
    float g_mix_weights[];
};

layout(std430, binding = LIGHTS_BUF_SLOT) readonly buffer Lights {
    light_t g_lights[];
};

layout(std430, binding = LI_INDICES_BUF_SLOT) readonly buffer LiIndices {
    uint g_li_indices[];
};

layout(std430, binding = TRIS_BUF_SLOT) readonly buffer Tris {
    tri_accel_t g_tris[];
};

layout(std430, binding = TRI_MATERIALS_BUF_SLOT) readonly buffer TriMaterials {
    uint g_tri_materials[];
};

layout(std430, binding = MATERIALS_BUF_SLOT) readonly buffer Materials {
    material_t g_materials[];
};

layout(std430, binding = MESH_INSTANCES_BUF_SLOT) readonly buffer MeshInstances {
    mesh_instance_t g_mesh_instances[];
};

layout(std430, binding = VERTICES_BUF_SLOT) readonly buffer Vertices {
    vertex_t g_vertices[];
};

layout(std430, binding = VTX_INDICES_BUF_SLOT) readonly buffer VtxIndices {
    uint g_vtx_indices[];
};

layout(std430, binding = RANDOM_SEQ_BUF_SLOT) readonly buffer Random {
    uint g_random_seq[];
};

layout(std430, binding = LIGHT_CWNODES_BUF_SLOT) readonly buffer CWNodes {
    light_cwbvh_node_t g_light_cwnodes[];
};

// light tree leaf payloads: meta4 rank -> light index (see light_cwbvh_node_t::prim_base)
layout(std430, binding = LIGHT_LEAF_PRIMS_BUF_SLOT) readonly buffer LightLeafPrims {
    uint g_light_leaf_prims[];
};

layout(binding = ENV_QTREE_TEX_SLOT) uniform texture2D g_env_qtree;

layout(binding = SHEEN_LTC_LUT_SLOT) uniform sampler2D g_sheen_ltc_lut;
layout(binding = GGX_E_LUT_SLOT) uniform sampler2D g_ggx_E_lut;
layout(binding = GGX_EAVG_LUT_SLOT) uniform sampler2D g_ggx_Eavg_lut;
layout(binding = GGX_E_GLASS_LUT_SLOT) uniform sampler3D g_ggx_E_glass_lut;
layout(binding = GGX_E_GLASS_INV_LUT_SLOT) uniform sampler3D g_ggx_E_glass_inv_lut;
layout(binding = GGX_EAVG_GLASS_LUT_SLOT) uniform sampler2D g_ggx_Eavg_glass_lut;
layout(binding = GGX_EAVG_GLASS_INV_LUT_SLOT) uniform sampler2D g_ggx_Eavg_glass_inv_lut;

#if CACHE_QUERY
layout(std430, binding = CACHE_ENTRIES_BUF_SLOT) readonly buffer CacheEntries {
    uvec2 g_cache_entries[];
};

layout(std430, binding = CACHE_VOXELS_BUF_SLOT) readonly buffer CacheVoxels {
    uvec4 g_cache_voxels[];
};

bool hash_map_find(const uint64_t hash_key, inout uint cache_entry, out uint bucket_offset) {
    const uint base_slot = hash_map_base_slot(hash_key);
    for (bucket_offset = 0; bucket_offset < HASH_GRID_HASH_MAP_BUCKET_SIZE; ++bucket_offset) {
        const uint64_t stored_hash_key = (uint64_t(g_cache_entries[base_slot + bucket_offset].y) << 32u) | g_cache_entries[base_slot + bucket_offset].x;
        if (stored_hash_key == hash_key) {
            cache_entry = base_slot + bucket_offset;
            return true;
        }
    }
    return false;
}

uint find_entry(const vec3 p, const vec3 n, const cache_grid_params_t params) {
    const uint64_t hash_key = compute_hash(p, n, params);
    uint cache_entry = HASH_GRID_INVALID_CACHE_ENTRY, collisions_count;
    hash_map_find(hash_key, cache_entry, collisions_count);
    return cache_entry;
}

#endif

layout(binding = OUT_IMG_SLOT, rgba32f) uniform image2D g_out_img;

layout(std430, binding = OUT_RAYS_BUF_SLOT) writeonly buffer OutRays {
    ray_data_t g_out_rays[];
};

layout(std430, binding = OUT_SH_RAYS_BUF_SLOT) writeonly buffer OutShRays {
    shadow_ray_t g_out_sh_rays[];
};

layout(std430, binding = INOUT_COUNTERS_BUF_SLOT) buffer InoutCounters {
    uint g_inout_counters[];
};

#if OUTPUT_BASE_COLOR
    layout(binding = OUT_BASE_COLOR_IMG_SLOT, rgba32f) uniform image2D g_out_base_color_img;
#endif
#if OUTPUT_DEPTH_NORMALS || CACHE_UPDATE
    layout(binding = OUT_DEPTH_NORMALS_IMG_SLOT, rgba32f) uniform image2D g_out_depth_normals_img;
#endif

vec2 get_scrambled_2d_rand(const uint dim, const uint seed, const int _sample) {
    const uint i_seed = hash_combine(seed, dim),
               x_seed = hash_combine(seed, 2 * dim + 0),
               y_seed = hash_combine(seed, 2 * dim + 1);

    const uint shuffled_dim = uint(nested_uniform_scramble_base2(dim, seed) & (RAND_DIMS_COUNT - 1));
    const uint shuffled_i = uint(nested_uniform_scramble_base2(_sample, i_seed) & (RAND_SAMPLES_COUNT - 1));
    return vec2(scramble_unorm(x_seed, g_random_seq[shuffled_dim * 2 * RAND_SAMPLES_COUNT + 2 * shuffled_i + 0]),
                scramble_unorm(y_seed, g_random_seq[shuffled_dim * 2 * RAND_SAMPLES_COUNT + 2 * shuffled_i + 1]));
}

float pow5(float v) { return (v * v) * (v * v) * v; }

float schlick_weight(float u) {
    const float m = saturate(1.0 - u);
    return pow5(m);
}

float fresnel_dielectric_cos(float cosi, float eta) {
    // compute fresnel reflectance without explicitly computing the refracted direction
    float c = abs(cosi);
    float g = eta * eta - 1 + c * c;
    float result;

    if (g > 0) {
        g = sqrt(g);
        float A = (g - c) / (g + c);
        float B = (c * (g + c) - 1) / (c * (g - c) + 1);
        result = 0.5 * A * A * (1 + B * B);
    } else {
        result = 1.0; // TIR (no refracted component)
    }

    return result;
}

vec2 calc_alpha(const float roughness, const float anisotropy, const float regularize_alpha) {
    const float roughness2 = sqr(roughness);
    const float aspect = sqrt(1.0 - 0.9 * anisotropy);

    vec2 alpha = vec2(roughness2 / aspect, roughness2 * aspect);
    [[flatten]] if (alpha.x < regularize_alpha) {
        alpha.x = clamp(2 * alpha.x, 0.25 * regularize_alpha, regularize_alpha);
    }
    [[flatten]] if (alpha.y < regularize_alpha) {
        alpha.y = clamp(2 * alpha.y, 0.25 * regularize_alpha, regularize_alpha);
    }
    return alpha;
}

float safe_sqrtf(float f) { return sqrt(max(f, 0.0)); }

float F0_from_IOR(float ior) { return sqr((ior - 1.0) / (ior + 1.0)); }

// F82-tint Fresnel model used by Blender/Cycles for metallic Principled BSDF
vec3 fresnel_f82tint_B(const vec3 f0, const vec3 tint) {
    const float f = 6.0 / 7.0;
    const float f5 = sqr(sqr(f)) * f;
    const vec3 f_schlick = mix(f0, vec3(1.0), f5);
    return f_schlick * (7.0 / (f5 * f)) * (vec3(1.0) - tint);
}

vec3 fresnel_f82(const float cosi, const vec3 f0, const vec3 b) {
    const float s = saturate(1.0 - cosi);
    const float s5 = sqr(sqr(s)) * s;
    const vec3 f_schlick = mix(f0, vec3(1.0), s5);
    return saturate(f_schlick - b * (cosi * s5 * s));
}

float oren_nayar_G(const float cos_theta) {
    if (cos_theta < 1e-6) {
        return (0.5 * PI - 2.0 / 3.0) - cos_theta;
    }
    const float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    const float theta = portable_acosf(clamp(cos_theta, -1.0, 1.0));
    return sin_theta * (theta - 2.0 / 3.0 - sin_theta * cos_theta) +
           2.0 / 3.0 * (sin_theta / cos_theta) * (1.0 - sqr(sin_theta) * sin_theta);
}

void sheen_local_frame(const vec3 N, const vec3 V, out vec3 T, out vec3 B) {
    const vec3 proj = V - N * dot(N, V);
    const float len2 = dot(proj, proj);
    if (len2 > 1e-8) {
        T = proj / sqrt(len2);
    } else {
        T = abs(N.x) > abs(N.z) ? normalize(vec3(-N.y, N.x, 0.0)) : normalize(vec3(0.0, -N.z, N.y));
    }
    B = cross(N, T);
}

// Map a saturated [0,1] coordinate to a normalized texture coordinate so that hardware
// bilinear filtering reproduces the reference lerp over index space [0, res-1].
float lut_uv(const float coord, const float res) { return (saturate(coord) * (res - 1.0) + 0.5) / res; }

vec4 sheen_ltc_lookup(const float cosNI, const float roughness) {
    return textureLod(g_sheen_ltc_lut, vec2(lut_uv(cosNI, 32.0), lut_uv(roughness, 32.0)), 0.0);
}

float ggx_E_lookup(const float ndotv, const float rough) {
    return textureLod(g_ggx_E_lut, vec2(lut_uv(rough, 32.0), lut_uv(ndotv, 32.0)), 0.0).x;
}

float ggx_Eavg_lookup(const float rough) {
    return textureLod(g_ggx_Eavg_lut, vec2(lut_uv(rough, 32.0), 0.5), 0.0).x;
}

float ggx_glass_z_uv(const float ior) {
    const float folded = (ior < 1.0) ? (1.0 / ior) : ior;
    return lut_uv(sqrt(abs((folded - 1.0) / (folded + 1.0))), 16.0);
}

float ggx_E_glass_lookup(const float ndotv, const float rough, const float ior) {
    const vec3 uvw = vec3(lut_uv(rough, 16.0), lut_uv(ndotv, 16.0), ggx_glass_z_uv(ior));
    return (ior > 1.0) ? textureLod(g_ggx_E_glass_lut, uvw, 0.0).x : textureLod(g_ggx_E_glass_inv_lut, uvw, 0.0).x;
}

float ggx_Eavg_glass_lookup(const float rough, const float ior) {
    const vec2 uv = vec2(lut_uv(rough, 16.0), ggx_glass_z_uv(ior));
    return (ior > 1.0) ? textureLod(g_ggx_Eavg_glass_lut, uv, 0.0).x : textureLod(g_ggx_Eavg_glass_inv_lut, uv, 0.0).x;
}

// Taken from Cycles
vec3 ensure_valid_reflection(vec3 Ng, vec3 I, vec3 N) {
    const vec3 R = 2 * dot(N, I) * N - I;

    // Reflection rays may always be at least as shallow as the incoming ray.
    const float threshold = min(0.9 * dot(Ng, I), 0.01);
    if (dot(Ng, R) >= threshold) {
        return N;
    }

    // Form coordinate system with Ng as the Z axis and N inside the X-Z-plane.
    // The X axis is found by normalizing the component of N that's orthogonal to Ng.
    // The Y axis isn't actually needed.
    const float NdotNg = dot(N, Ng);
    const vec3 X = normalize(N - NdotNg * Ng);

    // Calculate N.z and N.x in the local coordinate system.
    //
    // The goal of this computation is to find a N' that is rotated towards Ng just enough
    // to lift R' above the threshold (here called t), therefore dot(R', Ng) = t.
    //
    // According to the standard reflection equation,
    // this means that we want dot(2*dot(N', I)*N' - I, Ng) = t.
    //
    // Since the Z axis of our local coordinate system is Ng, dot(x, Ng) is just x.z, so we get
    // 2*dot(N', I)*N'.z - I.z = t.
    //
    // The rotation is simple to express in the coordinate system we formed -
    // since N lies in the X-Z-plane, we know that N' will also lie in the X-Z-plane,
    // so N'.y = 0 and therefore dot(N', I) = N'.x*I.x + N'.z*I.z .
    //
    // Furthermore, we want N' to be normalized, so N'.x = sqrt(1 - N'.z^2).
    //
    // With these simplifications,
    // we get the final equation 2*(sqrt(1 - N'.z^2)*I.x + N'.z*I.z)*N'.z - I.z = t.
    //
    // The only unknown here is N'.z, so we can solve for that.
    //
    // The equation has four solutions in general:
    //
    // N'.z = +-sqrt(0.5*(+-sqrt(I.x^2*(I.x^2 + I.z^2 - t^2)) + t*I.z + I.x^2 + I.z^2)/(I.x^2 + I.z^2))
    // We can simplify this expression a bit by grouping terms:
    //
    // a = I.x^2 + I.z^2
    // b = sqrt(I.x^2 * (a - t^2))
    // c = I.z*t + a
    // N'.z = +-sqrt(0.5*(+-b + c)/a)
    //
    // Two solutions can immediately be discarded because they're negative so N' would lie in the
    // lower hemisphere.

    const float Ix = dot(I, X), Iz = dot(I, Ng);
    const float Ix2 = sqr(Ix), Iz2 = sqr(Iz);
    const float a = Ix2 + Iz2;

    const float b = safe_sqrtf(Ix2 * (a - (threshold * threshold)));
    const float c = Iz * threshold + a;

    // Evaluate both solutions.
    // In many cases one can be immediately discarded (if N'.z would be imaginary or larger than
    // one), so check for that first. If no option is viable (might happen in extreme cases like N
    // being in the wrong hemisphere), give up and return Ng.
    const float fac = 0.5 / a;
    const float N1_z2 = fac * (b + c), N2_z2 = fac * (-b + c);
    bool valid1 = (N1_z2 > 1e-5) && (N1_z2 <= (1.0 + 1e-5));
    bool valid2 = (N2_z2 > 1e-5) && (N2_z2 <= (1.0 + 1e-5));

    vec2 N_new;
    if (valid1 && valid2) {
        // If both are possible, do the expensive reflection-based check.
        const vec2 N1 = vec2(safe_sqrtf(1.0 - N1_z2), safe_sqrtf(N1_z2));
        const vec2 N2 = vec2(safe_sqrtf(1.0 - N2_z2), safe_sqrtf(N2_z2));

        const float R1 = 2 * (N1[0] * Ix + N1[1] * Iz) * N1[1] - Iz;
        const float R2 = 2 * (N2[0] * Ix + N2[1] * Iz) * N2[1] - Iz;

        valid1 = (R1 >= 1e-5);
        valid2 = (R2 >= 1e-5);
        if (valid1 && valid2) {
            // If both solutions are valid, return the one with the shallower reflection since it will be
            // closer to the input (if the original reflection wasn't shallow, we would not be in this
            // part of the function).
            N_new = (R1 < R2) ? N1 : N2;
        } else {
            // If only one reflection is valid (= positive), pick that one.
            N_new = (R1 > R2) ? N1 : N2;
        }
    } else if (valid1 || valid2) {
        // Only one solution passes the N'.z criterium, so pick that one.
        const float Nz2 = valid1 ? N1_z2 : N2_z2;
        N_new = vec2(safe_sqrtf(1.0 - Nz2), safe_sqrtf(Nz2));
    } else {
        return Ng;
    }

    return N_new[0] * X + N_new[1] * Ng;
}

// "Stratified Sampling of Spherical Triangles" https://www.graphics.cornell.edu/pubs/1995/Arv95c.pdf
// Based on https://www.shadertoy.com/view/4tGGzd
float SampleSphericalTriangle(const vec3 P, const vec3 p1, const vec3 p2, const vec3 p3, const vec2 Xi, out vec3 out_dir) {
    // setup spherical triangle
    const vec3 A = normalize(p1 - P), B = normalize(p2 - P), C = normalize(p3 - P);

    // duplicated projected vertices (dup pos or P collinear with an edge) degrade the angle algebra
    // (area becomes a garbage passing angle) and make the s/t divisions hit exact 0/0
    if (dot(A, B) >= 1.0 || dot(A, C) >= 1.0 || dot(B, C) >= 1.0) {
        return 0.0;
    }

    // calculate internal angles of spherical triangle: alpha, beta and gamma
    const vec3 BA = orthogonalize(A, B - A);
    const vec3 CA = orthogonalize(A, C - A);
    const vec3 AB = orthogonalize(B, A - B);
    const vec3 CB = orthogonalize(B, C - B);
    const vec3 BC = orthogonalize(C, B - C);
    const vec3 AC = orthogonalize(C, A - C);

    const float alpha = angle_between(BA, CA);
    const float beta = angle_between(AB, CB);
    const float gamma = angle_between(BC, AC);

    // solid angle: atan2 form; when P ~ in the light plane num/den are cancellation residue -> keep the (exact) excess form
    const float num = abs(dot(A, cross(B, C)));
    const float den = 1.0 + dot(A, B) + dot(B, C) + dot(A, C);
    const float excess = alpha + beta + gamma - PI;
    const float area = (num * num + den * den >= 1e-6) ? 2.0 * portable_atan2f(num, den) : excess;
    if (!(area > SPHERICAL_AREA_THRESHOLD)) {
        return 0.0;
    }

    // calculate arc lengths for edges of spherical triangle
    const float b = portable_acosf(clamp(dot(C, A), -1.0, 1.0));
    const float c = portable_acosf(clamp(dot(A, B), -1.0, 1.0));

    // Use one random variable to select the new area
    const float area_S = Xi.x * area;

    // Save the sine and cosine of the angle delta
    const vec2 sincos_area = portable_sincos(area_S - alpha);
    const float p = sincos_area[0];
    const float q = sincos_area[1];

    // Compute the pair(u; v) that determines sin(beta_s) and cos(beta_s)
    const vec2 sincos_alpha = portable_sincos(alpha);
    const float u = q - sincos_alpha[1];
    const float v = p + sincos_alpha[0] * portable_cos(c);

    // Compute the s coordinate as normalized arc length from A to C_s
    const float denom = (v * p + u * q) * sincos_alpha[0];
    // exact-zero denoms (coplanar/edge degenerates) do occur here: ratio 0 reproduces the guarded +-0 quotient
    const float a1 = denom != 0.0 ? (((v * q - u * p) * sincos_alpha[1] - v) / denom) : 0.0;
    const float s = (1.0 / b) * portable_acosf(clamp(a1, -1.0, 1.0));

    // Compute the third vertex of the sub - triangle
    const vec3 C_s = slerp(A, C, s);

    // Compute the t coordinate using C_s and Xi[1]
    const float b0 = dot(C_s, B);
    const float denom2 = portable_acosf(clamp(b0, -1.0, 1.0));
    const float c0 = 1.0 - Xi.y * (1.0 - dot(C_s, B));
    // C_s landing on B gives denom2 == 0 with an always-0 numerator (portable_acosf(1) == 0): keep t = 0 out of 0/0
    const float t = denom2 != 0.0 ? portable_acosf(clamp(c0, -1.0, 1.0)) / denom2 : 0.0;

    // Construct the corresponding point on the sphere.
    out_dir = slerp(B, C_s, t);

    // return pdf
    return (1.0 / area);
}

// "An Area-Preserving Parametrization for Spherical Rectangles"
// https://www.arnoldrenderer.com/research/egsr2013_spherical_rectangle.pdf
// NOTE: no precomputation is done, everything is calculated in-place
float SampleSphericalRectangle(const vec3 P, const vec3 light_pos, const vec3 axis_u,
                               const vec3 axis_v, const vec2 Xi, out vec3 out_p) {
    const vec3 corner = light_pos - 0.5 * axis_u - 0.5 * axis_v;

    float axisu_len, axisv_len;
    const vec3 x = normalize_len(axis_u, axisu_len), y = normalize_len(axis_v, axisv_len);
    vec3 z = cross(x, y);

    // compute rectangle coords in local reference system
    const vec3 dir = corner - P;
    float z0 = dot(dir, z);
    // flip z to make it point against Q
    if (z0 > 0.0) {
        z = -z;
        z0 = -z0;
    }
    const float x0 = dot(dir, x);
    const float y0 = dot(dir, y);
    const float x1 = x0 + axisu_len;
    const float y1 = y0 + axisv_len;
    // compute internal angles (gamma_i)
    const vec4 diff = vec4(x0, y1, x1, y0) - vec4(x1, y0, x0, y1);
    vec4 nz = vec4(y0, x1, y1, x0) * diff;
    nz = nz / sqrt(z0 * z0 * diff * diff + nz * nz);
    const float g0 = portable_asinf(clamp(-nz.x * nz.y, -1.0, 1.0));
    const float g1 = portable_asinf(clamp(-nz.y * nz.z, -1.0, 1.0));
    const float g2 = portable_asinf(clamp(-nz.z * nz.w, -1.0, 1.0));
    const float g3 = portable_asinf(clamp(-nz.w * nz.x, -1.0, 1.0));
    // compute predefined constants
    const float b0 = nz.x;
    const float b1 = nz.z;
    const float b0sq = b0 * b0;
    // -sum(gamma_asin): acos form subtracts 2*PI from four near-PI/2 angles -> cancellation near the gate
    const float area = -(g0 + g1 + g2 + g3);
    // all-|nz| saturated -> grazing (z0 << edge dists): angle algebra garbage even above the area gate
    const vec4 nzs = nz * nz;
    if (!(area > SPHERICAL_AREA_THRESHOLD) || min(min(nzs.x, nzs.y), min(nzs.z, nzs.w)) > 0.99999) {
        return 0.0f;
    }

    // compute cu
    // au = r*area + g2 + g3 is the old (r*area + 2*PI - g2_acos - g3_acos) - PI: sin/cos flip sign, hence + b1
    const float au = Xi.x * area + g2 + g3;
    const vec2 sincos_au = portable_sincos(au);
    const float fu = (sincos_au[1] * b0 + b1) / sincos_au[0];
    float cu = 1.0 / sqrt(fu * fu + b0sq) * (fu > 0.0 ? 1.0 : -1.0);
    cu = clamp(cu, -1.0, 1.0);
    // compute xu
    float xu = -(cu * z0) / max(sqrt(1.0 - cu * cu), 1e-7);
    xu = clamp(xu, x0, x1);
    // compute yv
    const float z0sq = z0 * z0;
    const float y0sq = y0 * y0;
    const float y1sq = y1 * y1;
    const float d = sqrt(xu * xu + z0sq);
    const float h0 = y0 / sqrt(d * d + y0sq);
    const float h1 = y1 / sqrt(d * d + y1sq);
    const float hv = h0 + Xi.y * (h1 - h0), hv2 = hv * hv;
    const float yv = (hv2 < 1.0 - 1e-6) ? (hv * d) / sqrt(1.0 - hv2) : y1;

    // transform (xu, yv, z0) to world coords
    out_p = P + xu * x + yv * y + z0 * z;

    return (1.0 / area);
}

struct lobe_weights_t {
    float diffuse, sheen, specular, clearcoat, refraction;
};

lobe_weights_t get_lobe_weights(const float base_color_lum, const float sheen_lum, const float spec_color_lum,
                                const float specular, const float metallic, const float transmission,
                                const float clearcoat) {
    lobe_weights_t weights;

    // taken from Cycles
    weights.diffuse = base_color_lum * (1.0 - metallic) * (1.0 - transmission);
    const float final_transmission = transmission * (1.0 - metallic);
    weights.specular =
        (specular != 0.0 || metallic != 0.0) ? spec_color_lum * (1.0 - final_transmission) : 0.0;
    weights.clearcoat = clearcoat * (1.0 - metallic);
    weights.refraction = final_transmission * base_color_lum;
    // sheen sits on top of the stack (like in Cycles), not attenuated by metallic/transmission
    weights.sheen = sheen_lum;

    const float total_weight =
        weights.diffuse + weights.sheen + weights.specular + weights.clearcoat + weights.refraction;
    if (total_weight != 0.0) {
        weights.diffuse /= total_weight;
        weights.sheen /= total_weight;
        weights.specular /= total_weight;
        weights.clearcoat /= total_weight;
        weights.refraction /= total_weight;
    }

    return weights;
}

vec3 rotate_around_axis(vec3 p, vec3 axis, float angle) {
    const vec2 sincos_theta = portable_sincos(angle);
    const float costheta = sincos_theta[1];
    const float sintheta = sincos_theta[0];
    vec3 r;

    r[0] = ((costheta + (1.0 - costheta) * axis[0] * axis[0]) * p[0]) +
           (((1.0 - costheta) * axis[0] * axis[1] - axis[2] * sintheta) * p[1]) +
           (((1.0 - costheta) * axis[0] * axis[2] + axis[1] * sintheta) * p[2]);

    r[1] = (((1.0 - costheta) * axis[0] * axis[1] + axis[2] * sintheta) * p[0]) +
           ((costheta + (1.0 - costheta) * axis[1] * axis[1]) * p[1]) +
           (((1.0 - costheta) * axis[1] * axis[2] - axis[0] * sintheta) * p[2]);

    r[2] = (((1.0 - costheta) * axis[0] * axis[2] - axis[1] * sintheta) * p[0]) +
           (((1.0 - costheta) * axis[1] * axis[2] + axis[0] * sintheta) * p[1]) +
           ((costheta + (1.0 - costheta) * axis[2] * axis[2]) * p[2]);

    return r;
}

vec3 offset_ray(vec3 p, vec3 n) {
    const float Origin = 1.0 / 32.0;
    const float FloatScale = 1.0 / 65536.0;
    const float IntScale = 128.0; // 256.0;

    const ivec3 of_i = ivec3(IntScale * n);

    const vec3 p_i = vec3(intBitsToFloat(floatBitsToInt(p[0]) + ((p[0] < 0.0) ? -of_i[0] : of_i[0])),
                          intBitsToFloat(floatBitsToInt(p[1]) + ((p[1] < 0.0) ? -of_i[1] : of_i[1])),
                          intBitsToFloat(floatBitsToInt(p[2]) + ((p[2] < 0.0) ? -of_i[2] : of_i[2])));

    return vec3(abs(p[0]) < Origin ? fma(FloatScale, n[0], p[0]) : p_i[0],
                abs(p[1]) < Origin ? fma(FloatScale, n[1], p[1]) : p_i[1],
                abs(p[2]) < Origin ? fma(FloatScale, n[2], p[2]) : p_i[2]);
}

// http://jcgt.org/published/0007/04/01/paper.pdf
vec3 SampleVNDF_Hemisphere_CrossSect(const vec3 Vh, float U1, float U2) {
    // orthonormal basis (with special case if cross product is zero)
    const float lensq = Vh[0] * Vh[0] + Vh[1] * Vh[1];
    const vec3 T1 =
        lensq > 0.0 ? vec3(-Vh[1], Vh[0], 0.0) * inversesqrt(lensq) : vec3(1.0, 0.0, 0.0);
    const vec3 T2 = cross(Vh, T1);
    // parameterization of the projected area
    const float r = sqrt(U1);
    const float phi = 2.0 * PI * U2;
    const vec2 sincos_phi = portable_sincos(phi);
    const float t1 = r * sincos_phi[1];
    float t2 = r * sincos_phi[0];
    const float s = 0.5 * (1.0 + Vh[2]);
    t2 = (1.0 - s) * sqrt(1.0 - t1 * t1) + s * t2;
    // reprojection onto hemisphere
    const vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    // normalization will be done later
    return Nh;
}

// Concentric square->disk map: the return value is the disk radius (its square is the uniform radial CDF)
// and out_dir the disk point's unit direction, so callers apply their own radial CDF with no division.
float concentric_disk(const vec2 u, out vec2 out_dir) {
    const vec2 s = 2.0 * u - vec2(1.0);

    // s == (0, 0) exactly (u == (0.5, 0.5)) would divide by zero; any direction is valid there
    float theta, r;
    if (abs(s[0]) > abs(s[1])) {
        r = s[0];
        theta = 0.25 * PI * (s[1] / (s[0] != 0.0 ? s[0] : 1.0));
    } else {
        r = s[1];
        theta = 0.5 * PI - 0.25 * PI * (s[0] / (s[1] != 0.0 ? s[1] : 1.0));
    }

    // r is signed (that is how the square's left half reaches -x): the disk point is r*(cos,sin), so the
    // sign belongs to the direction, not the radius, or callers that use only the direction flip azimuth
    const vec2 sincos_theta = portable_sincos(theta);
    const float sign = (r < 0.0) ? -1.0 : 1.0;
    out_dir = vec2(sign * sincos_theta[1], sign * sincos_theta[0]); // (cos, sin)
    return abs(r);
}

// https://arxiv.org/pdf/2306.05044.pdf
vec3 SampleVNDF_Hemisphere_SphCap(const vec3 Vh, const vec2 rand) {
    // sample a spherical cap in (-Vh.z, 1]
    vec2 dir;
    const float r = concentric_disk(rand, dir);
    const float z = fma(1.0 - r * r, 1.0 + Vh.z, -Vh.z);
    const float radius = sqrt(saturate(1.0 - z * z));
    const vec3 c = vec3(dir.x * radius, dir.y * radius, z);
    // normalization will be done later
    return c + Vh;
}

// https://gpuopen.com/download/publications/Bounded_VNDF_Sampling_for_Smith-GGX_Reflections.pdf
vec3 SampleVNDF_Hemisphere_SphCap_Bounded(const vec3 Ve, const vec3 Vh, const vec2 alpha, const vec2 rand) {
    // sample a spherical cap in (-Vh.z, 1]
    vec2 dir;
    const float r = concentric_disk(rand, dir);
    const float a = saturate(min(alpha.x, alpha.y));
    const float s = 1.0 + length(Ve.xy);
    const float a2 = a * a, s2 = s * s;
    const float k = (1.0 - a2) * s2 / (s2 + a2 * Ve.z * Ve.z);
    const float b = (Ve.z > 0.0) ? k * Vh.z : Vh.z;
    const float z = fma(1.0 - r * r, 1.0f + b, -b);
    const float radius = sqrt(saturate(1.0 - z * z));
    const vec3 c = vec3(dir.x * radius, dir.y * radius, z);
    // normalization will be done later
    return c + Vh;
}

vec3 SampleGGX_VNDF(const vec3 Ve, const vec2 alpha, const vec2 rand) {
    // transforming the view direction to the hemisphere configuration
    const vec3 Vh = normalize(vec3(alpha.x * Ve[0], alpha.y * Ve[1], Ve[2]));
    // sample the hemisphere
    const vec3 Nh = SampleVNDF_Hemisphere_SphCap(Vh, rand);
    // transforming the normal back to the ellipsoid configuration
    const vec3 Ne = normalize(vec3(alpha.x * Nh[0], alpha.y * Nh[1], max(0.0, Nh[2])));
    return Ne;
}

vec3 SampleGGX_VNDF_Bounded(const vec3 Ve, vec2 alpha, vec2 rand) {
    // transforming the view direction to the hemisphere configuration
    const vec3 Vh = normalize(vec3(alpha.x * Ve[0], alpha.y * Ve[1], Ve.z));
    // sample the hemisphere
    const vec3 Nh = SampleVNDF_Hemisphere_SphCap_Bounded(Ve, Vh, alpha, rand);
    // transforming the normal back to the ellipsoid configuration
    const vec3 Ne = normalize(vec3(alpha.x * Nh[0], alpha.y * Nh[1], max(0.0, Nh[2])));
    return Ne;
}

float GGX_VNDF_Reflection_Bounded_PDF(const float D, const vec3 view_dir_ts, const vec2 alpha) {
    const vec2 ai = alpha * view_dir_ts.xy;
    const float len2 = dot(ai, ai);
    const float t = sqrt(len2 + view_dir_ts.z * view_dir_ts.z);
    if (view_dir_ts.z >= 0.0) {
        const float a = saturate(min(alpha.x, alpha.y));
        const float s = 1.0 + length(view_dir_ts.xy);
        const float a2 = a * a, s2 = s * s;
        const float k = (1.0 - a2) * s2 / (s2 + a2 * view_dir_ts.z * view_dir_ts.z);
        return D / (2.0 * (k * view_dir_ts.z + t));
    }
    return D * (t - view_dir_ts.z) / (2.0 * len2);
}

// Smith shadowing function
float G1_lambda(vec3 Ve, vec2 alpha2) {
    return (-1.0 + sqrt(1.0 + (alpha2.x * sqr(Ve[0]) + alpha2.y * sqr(Ve[1])) / sqr(Ve[2]))) / 2.0;
}

float G1(vec3 Ve, vec2 alpha) {
    const float lambda = G1_lambda(Ve, alpha * alpha);
    return 1.0 / (1.0 + lambda);
}

float D_GTR1(float NDotH, float a) {
    if (a >= 1.0) {
        return 1.0 / PI;
    }
    const float a2 = sqr(a);
    const float t = 1.0 + (a2 - 1.0) * NDotH * NDotH;
    return (a2 - 1.0) / (PI * log(a2) * t);
}

float D_GTR2(const float N_dot_H, const float a) {
    const float a2 = sqr(a);
    const float t = 1.0 + (a2 - 1.0) * N_dot_H * N_dot_H;
    return a2 / (PI * t * t);
}

float D_GGX(const vec3 H, const vec2 alpha) {
    if (H[2] == 0.0) {
        return 0.0;
    }
    const float sx = -H[0] / (H[2] * alpha.x);
    const float sy = -H[1] / (H[2] * alpha.y);
    const float s1 = 1.0 + sx * sx + sy * sy;
    const float cos_theta_h4 = H[2] * H[2] * H[2] * H[2];
    return 1.0 / ((s1 * s1) * PI * alpha.x * alpha.y * cos_theta_h4);
}

vec3 world_from_tangent(vec3 T, vec3 B, vec3 N, vec3 V) {
    return V[0] * T + V[1] * B + V[2] * N;
}

vec3 tangent_from_world(vec3 T, vec3 B, vec3 N, vec3 V) {
    return vec3(dot(V, T), dot(V, B), dot(V, N));
}

float exchange(inout float old_value, float new_value) {
    float temp = old_value;
    old_value = new_value;
    return temp;
}

bool exchange(inout bool old_value, bool new_value) {
    bool temp = old_value;
    old_value = new_value;
    return temp;
}

void push_ior_stack(inout float stack[4], const float val) {
    if (stack[0] < 0.0) {
        stack[0] = val;
        return;
    }
    if (stack[1] < 0.0) {
        stack[1] = val;
        return;
    }
    if (stack[2] < 0.0) {
        stack[2] = val;
        return;
    }
    // replace the last value regardless of sign
    stack[3] = val;
}

float pop_ior_stack(inout float stack[4], float default_value) {
    if (stack[3] > 0.0) {
        return exchange(stack[3], -1.0);
    }
    if (stack[2] > 0.0) {
        return exchange(stack[2], -1.0);
    }
    if (stack[1] > 0.0) {
        return exchange(stack[1], -1.0);
    }
    if (stack[0] > 0.0) {
        return exchange(stack[0], -1.0);
    }
    return default_value;
}

float peek_ior_stack(float stack[4], bool skip_first, float default_value) {
    if (stack[3] > 0.0) {
        if (!exchange(skip_first, false)) {
            return stack[3];
        }
    }
    if (stack[2] > 0.0) {
        if (!exchange(skip_first, false)) {
            return stack[2];
        }
    }
    if (stack[1] > 0.0) {
        if (!exchange(skip_first, false)) {
            return stack[1];
        }
    }
    if (stack[0] > 0.0) {
        if (!exchange(skip_first, false)) {
            return stack[0];
        }
    }
    return default_value;
}

float spread_attenuation(const vec3 D, const vec3 light_fwd, const float tan_half_spread,
                         const float spread_normalization) {
    const float tan_a = tan_angle(-D, light_fwd);
    return max((tan_half_spread - tan_a) * spread_normalization, 0.0);
}

// Spread-footprint sampling-domain clamp (CPU mirror: Ray::Ref::spread_clamp_rect). Shape args are
// pre-set to the light's own; false = footprint misses the emitter -> contribution is exactly 0.
bool spread_clamp_rect(const vec3 P, const float tan_half_spread, inout vec3 pos, inout vec3 u, inout vec3 v,
                       inout float area) {
    const vec3 fwd = normalize(cross(u, v));
    const float len_u = length(u), len_v = length(v);
    const vec3 un = u * (1.0 / len_u), vn = v * (1.0 / len_v);
    const float t = dot(fwd, P - pos);
    const vec3 closest = P - t * fwd;
    const float r = t * tan_half_spread;
    const float su = dot(un, closest - pos), sv = dot(vn, closest - pos);
    const float min_u = max(su - r, -0.5 * len_u), max_u = min(su + r, 0.5 * len_u);
    const float min_v = max(sv - r, -0.5 * len_v), max_v = min(sv + r, 0.5 * len_v);
    if (min_u >= max_u || min_v >= max_v) {
        return false;
    }
    const float lu = max_u - min_u, lv = max_v - min_v;
    pos = pos + un * (0.5 * (min_u + max_u)) + vn * (0.5 * (min_v + max_v));
    u = un * lu;
    v = vn * lv;
    area = lu * lv;
    return true;
}

// Disk clamp modes: 0 miss, 1 keep whole disk, 2 footprint circle, 3 sub-rect covering the circle-pair lens
int spread_clamp_disk(const vec3 P, const float tan_half_spread, inout vec3 pos, inout vec3 u, inout vec3 v,
                      inout float area) {
    const vec3 fwd = normalize(cross(u, v));
    const float len_u = length(u), len_v = length(v);
    const vec3 un = u * (1.0 / len_u), vn = v * (1.0 / len_v);
    const float t = dot(fwd, P - pos);
    const vec3 closest = P - t * fwd;
    const float r = t * tan_half_spread;
    if (r <= 0.0) {
        return 0;
    }
    bool pick_spread = false;
    if (len_u == len_v) {
        const float rr = 0.5 * len_u;
        const vec3 off = pos - closest;
        const float dist = length(off);
        if (dist >= rr + r) {
            return 0;
        }
        pick_spread = (dist <= abs(rr - r)) && (r < rr);
        if (dist > abs(rr - r)) {
            const float lu = rr + r - dist;
            // lens bounding-box transverse extent: chord through both circle centers' frame
            const float lv = (abs(sqr(rr) - sqr(r)) >= sqr(dist))
                ? 2.0 * min(rr, r)
                : sqrt(max(sqr(2.0 * r) - sqr(dist + (sqr(r) - sqr(rr)) / dist), 0.0));
            if (lu * lv < min(PI * rr * rr, PI * r * r)) {
                const vec3 au = off * (1.0 / dist), av = cross(fwd, au);
                pos = 0.5 * (pos + closest + au * (r - rr));
                u = au * lu;
                v = av * lv;
                area = lu * lv;
                return 3;
            }
            pick_spread = (PI * r * r < PI * rr * rr);
        }
    } else {
        const float su = dot(un, closest - pos), sv = dot(vn, closest - pos);
        const float min_u = max(su - r, -0.5 * len_u), max_u = min(su + r, 0.5 * len_u);
        const float min_v = max(sv - r, -0.5 * len_v), max_v = min(sv + r, 0.5 * len_v);
        if (min_u >= max_u || min_v >= max_v) {
            return 0;
        }
        const float lu = max_u - min_u, lv = max_v - min_v;
        if (lu * lv < min(0.25 * PI * len_u * len_v, PI * r * r)) {
            pos = pos + un * (0.5 * (min_u + max_u)) + vn * (0.5 * (min_v + max_v));
            u = un * lu;
            v = vn * lv;
            area = lu * lv;
            return 3;
        }
        pick_spread = (PI * r * r < 0.25 * PI * len_u * len_v);
    }
    if (pick_spread) {
        pos = pos + un * dot(un, closest - pos) + vn * dot(vn, closest - pos);
        u = un * (2.0 * r);
        v = vn * (2.0 * r);
        area = PI * r * r;
        return 2;
    }
    return 1;
}

float BRDF_PrincipledDiffuse(vec3 V, vec3 N, vec3 L, vec3 H, float roughness) {
    const float N_dot_L = dot(N, L);
    const float N_dot_V = dot(N, V);
    if (N_dot_L <= 0.0) {
        return 0.0;
    }

    const float FL = schlick_weight(N_dot_L);
    const float FV = schlick_weight(N_dot_V);

    const float L_dot_H = dot(L, H);
    const float Fd90 = 0.5 + 2.0 * L_dot_H * L_dot_H * roughness;
    const float Fd = mix(1.0, Fd90, FL) * mix(1.0, Fd90, FV);

    return Fd;
}

vec4 Evaluate_OrenDiffuse_BSDF(vec3 V, vec3 N, vec3 L, float roughness, vec3 base_color) {
    const float sigma = roughness;
    const float a = 1.0 / (PI + sigma * (0.5 * PI - 2.0 / 3.0));
    const float b = sigma * a;

    const float nl = max(dot(N, L), 0.0);
    const float nv = max(dot(N, V), 0.0);

    if (b <= 0.0) {
        vec4 ret;
        ret.xyz = base_color * (nl / PI);
        ret.w = nl / PI;
        return ret;
    }

    // Energy-preserving (multi-scatter) Oren-Nayar (Fujii/Jimenez)
    const float Eavg = a * PI + ((2.0 * PI - 5.6) / 3.0) * b;
    const vec3 albedo = base_color;
    const vec3 Ems = (1.0 / PI) * (albedo * albedo) * (Eavg / (1.0 - Eavg)) /
                     (vec3(1.0) - albedo * (1.0 - Eavg));

    const float Ev = a * PI + b * oren_nayar_G(nv);
    const vec3 ms_term = Ems * (1.0 - Ev);

    float t = dot(L, V) - nl * nv;
    if (t > 0.0) {
        t /= max(nl, nv) + FLT_MIN;
    }
    const float single_scatter = a + b * t;

    const float E1 = a * PI + b * oren_nayar_G(nl);
    const vec3 multi_scatter = ms_term * (1.0 - E1);

    const vec3 diff_col = nl * (vec3(single_scatter) + multi_scatter);

    vec4 ret;
    ret.xyz = base_color * diff_col;
    ret.w = nl / PI;
    return ret;
}

vec4 Sample_OrenDiffuse_BSDF(vec3 T, vec3 B, vec3 N, vec3 I, float roughness,
                             vec3 base_color, vec2 rand, out vec3 out_V) {
    vec2 dir;
    const float r = concentric_disk(rand, dir);
    const float z = sqrt(max(1.0 - r * r, 0.0));
    vec3 V = vec3(r * dir.x, r * dir.y, z); // in tangent-space

    out_V = world_from_tangent(T, B, N, V);
    return Evaluate_OrenDiffuse_BSDF(-I, N, out_V, roughness, base_color);
}

vec4 Evaluate_PrincipledSheen_BSDF(vec3 V, vec3 N, vec3 L, float sheen_roughness) {
    vec3 T, B;
    sheen_local_frame(N, V, T, B);

    const float cosNI = max(dot(N, V), 0.0);
    const vec4 ab = sheen_ltc_lookup(cosNI, sheen_roughness);
    if (abs(ab.x) < 1e-5 || ab.z < 1e-5) {
        return vec4(0.0);
    }

    const vec3 local_L = tangent_from_world(T, B, N, L);

    const float lenSqr = sqr(ab.x * local_L.x + ab.y * local_L.z) + sqr(ab.x * local_L.y) + sqr(local_L.z);
    const float val = (1.0 / PI) * max(local_L.z, 0.0) * sqr(ab.x / lenSqr);

    return vec4(val * ab.z, val * ab.z, val * ab.z, val);
}

vec4 Sample_PrincipledSheen_BSDF(vec3 T, vec3 B, vec3 N, vec3 I, float sheen_roughness, vec2 rand,
                                 out vec3 out_V) {
    const vec3 V = -I;
    vec3 lT, lB;
    sheen_local_frame(N, V, lT, lB);

    const float cosNI = max(dot(N, V), 0.0);
    const vec4 ab = sheen_ltc_lookup(cosNI, sheen_roughness);
    if (abs(ab.x) < 1e-5 || ab.z < 1e-5) {
        out_V = vec3(0.0);
        return vec4(0.0);
    }

    vec2 dir;
    const float r = concentric_disk(rand, dir);
    const float diskZ = sqrt(max(1.0 - r * r, 0.0));

    const vec3 local_L = normalize(vec3(r * dir.x - diskZ * ab.y, r * dir.y, diskZ * ab.x));
    out_V = world_from_tangent(lT, lB, N, local_L);

    const float lenSqr = sqr(ab.x * local_L.x + ab.y * local_L.z) + sqr(ab.x * local_L.y) + sqr(local_L.z);
    const float val = (1.0 / PI) * local_L.z * sqr(ab.x / lenSqr);

    return vec4(val * ab.z, val * ab.z, val * ab.z, val);
}

vec4 Evaluate_PrincipledDiffuse_BSDF(vec3 V, vec3 N, vec3 L, float roughness, vec3 base_color, vec3 sheen_color, bool uniform_sampling) {
    float weight, pdf;
    if (uniform_sampling) {
        weight = 2 * dot(N, L);
        pdf = 0.5 / PI;
    } else {
        weight = 1.0;
        pdf = dot(N, L) / PI;
    }

    vec3 H = normalize(L + V);
    if (dot(V, H) < 0.0) {
        H = -H;
    }

    vec3 diff_col = base_color * (weight * BRDF_PrincipledDiffuse(V, N, L, H, roughness));

    const float FH = PI * schlick_weight(dot(L, H));
    diff_col += FH * sheen_color;

    return vec4(diff_col, pdf);
}

vec4 Sample_PrincipledDiffuse_BSDF(vec3 T, vec3 B, vec3 N, vec3 I, float roughness, vec3 base_color,
                                   vec3 sheen_color, bool uniform_sampling, const vec2 rand,
                                   out vec3 out_V) {
    vec2 dir;
    const float r = concentric_disk(rand, dir);
    const float q = r * r;

    vec3 V;
    if (uniform_sampling) {
        const float radius = sqrt(max(1.0 - q * q, 0.0));
        V = vec3(dir.x * radius, dir.y * radius, q); // in tangent-space
    } else {
        V = vec3(r * dir.x, r * dir.y, sqrt(max(1.0 - q, 0.0))); // in tangent-space
    }

    out_V = world_from_tangent(T, B, N, V);
    return Evaluate_PrincipledDiffuse_BSDF(-I, N, out_V, roughness, base_color, sheen_color, uniform_sampling);
}

vec4 Evaluate_GGXSpecular_BSDF(const vec3 view_dir_ts, const vec3 sampled_normal_ts,
                               const vec3 reflected_dir_ts, const vec2 alpha, const float spec_ior,
                               const float spec_F0, const vec3 spec_col, const vec3 spec_col_90,
                               const float metallic, const vec3 metallic_f0, const vec3 metallic_f82_b,
                               const bool preserve_energy) {
    const float D = D_GGX(sampled_normal_ts, alpha);
    const vec2 alpha2 = alpha * alpha;
    const float G = 1.0 / (1.0 + G1_lambda(view_dir_ts, alpha2) + G1_lambda(reflected_dir_ts, alpha2));

    const float cos_theta_i = dot(view_dir_ts, sampled_normal_ts);
    const float FH = (fresnel_dielectric_cos(cos_theta_i, spec_ior) - spec_F0) / (1.0 - spec_F0);
    const vec3 dielectric_F = mix(spec_col, spec_col_90, FH);
    vec3 F = dielectric_F;
    if (metallic > 0.0) {
        F = mix(dielectric_F, fresnel_f82(cos_theta_i, metallic_f0, metallic_f82_b), metallic);
    }

    const float denom = 4.0 * abs(view_dir_ts[2] * reflected_dir_ts[2]);
    F *= (denom != 0.0) ? (D * G / denom) : 0.0;
    F *= max(reflected_dir_ts[2], 0.0);

    if (preserve_energy) {
        const float rough = sqrt(sqrt(alpha.x * alpha.y));
        const float E = ggx_E_lookup(max(view_dir_ts[2], 0.0), rough);
        const float Eavg = ggx_Eavg_lookup(rough);
        const float missing = (1.0 - E) / E;
        const vec3 Fss = clamp(mix(spec_col, metallic_f0, metallic), vec3(0.0), vec3(0.999));
        const vec3 Fms = Fss * Eavg / (vec3(1.0) - Fss * (1.0 - Eavg));
        F *= vec3(1.0) + Fms * missing;
    }

    const float pdf = GGX_VNDF_Reflection_Bounded_PDF(D, view_dir_ts, alpha);
    return vec4(F, pdf);
}

vec4 Sample_GGXSpecular_BSDF(vec3 T, vec3 B, vec3 N, vec3 I, const vec2 alpha, const float spec_ior,
                             const float spec_F0, const vec3 spec_col, const vec3 spec_col_90,
                             const float metallic, const vec3 metallic_f0, const vec3 metallic_f82_b,
                             const bool preserve_energy, const vec2 rand, out vec3 out_V) {
    [[dont_flatten]] if (alpha.x * alpha.y < 1e-7) {
        const vec3 V = reflect(I, N);
        const float cos_theta_i = dot(V, N);
        const float FH = (fresnel_dielectric_cos(cos_theta_i, spec_ior) - spec_F0) / (1.0 - spec_F0);
        vec3 F = mix(spec_col, spec_col_90, FH);
        if (metallic > 0.0) {
            F = mix(F, fresnel_f82(cos_theta_i, metallic_f0, metallic_f82_b), metallic);
        }
        out_V = V;
        return vec4(F[0] * 1e6f, F[1] * 1e6f, F[2] * 1e6f, 1e6f);
    }

    const vec3 view_dir_ts = normalize(tangent_from_world(T, B, N, -I));
    const vec3 sampled_normal_ts = SampleGGX_VNDF_Bounded(view_dir_ts, alpha, rand);

    const vec3 reflected_dir_ts = normalize(reflect(-view_dir_ts, sampled_normal_ts));

    out_V = world_from_tangent(T, B, N, reflected_dir_ts);
    return Evaluate_GGXSpecular_BSDF(view_dir_ts, sampled_normal_ts, reflected_dir_ts, alpha, spec_ior,
                                     spec_F0, spec_col, spec_col_90, metallic, metallic_f0, metallic_f82_b,
                                     preserve_energy);
}

vec4 Evaluate_GGXRefractionSpecular_BSDF(const vec3 view_dir_ts, const vec3 sampled_normal_ts,
                                         const vec3 reflected_dir_ts, const vec2 alpha,
                                         const float spec_ior, const float spec_F0, const vec3 spec_col,
                                         const vec3 spec_col_90, const bool preserve_energy) {
    const float D = D_GGX(sampled_normal_ts, alpha);
    const vec2 alpha2 = alpha * alpha;
    const float G = 1.0 / (1.0 + G1_lambda(view_dir_ts, alpha2) + G1_lambda(reflected_dir_ts, alpha2));

    const float cos_theta_i = dot(view_dir_ts, sampled_normal_ts);
    const float FH = (fresnel_dielectric_cos(cos_theta_i, spec_ior) - spec_F0) / (1.0 - spec_F0);
    vec3 F = mix(spec_col, spec_col_90, FH);
    F *= fresnel_dielectric_cos(cos_theta_i, spec_ior);

    const float denom = 4.0 * abs(view_dir_ts[2] * reflected_dir_ts[2]);
    F *= (denom != 0.0) ? (D * G / denom) : 0.0;
    F *= max(reflected_dir_ts[2], 0.0);

    if (preserve_energy) {
        const float rough = sqrt(sqrt(alpha.x * alpha.y));
        const float E = ggx_E_glass_lookup(max(view_dir_ts[2], 0.0), rough, spec_ior);
        const float Eavg = ggx_Eavg_glass_lookup(rough, spec_ior);
        const float missing = (1.0 - E) / E;
        const vec3 Fss = clamp(spec_col, vec3(0.0), vec3(0.999));
        const vec3 Fms = Fss * Eavg / (vec3(1.0) - Fss * (1.0 - Eavg));
        F *= vec3(1.0) + Fms * missing;
    }

    float pdf = (D * max(cos_theta_i, 0.0)) /
                (abs(view_dir_ts[2]) * (1.0 + G1_lambda(view_dir_ts, alpha2)));
    const float div = 4.0 * cos_theta_i;
    if (div != 0.0) {
        pdf /= div;
    }
    return vec4(F, pdf);
}

vec4 Sample_GGXRefractionSpecular_BSDF(vec3 T, vec3 B, vec3 N, vec3 I, const vec2 alpha,
                                       const float spec_ior, const float spec_F0, const vec3 spec_col,
                                       const vec3 spec_col_90, const bool preserve_energy,
                                       const vec2 rand, out vec3 out_V) {
    [[dont_flatten]] if (alpha.x * alpha.y < 1e-7) {
        const vec3 V = reflect(I, N);
        const float cos_theta_i = dot(V, N);
        const float FH = (fresnel_dielectric_cos(cos_theta_i, spec_ior) - spec_F0) / (1.0 - spec_F0);
        vec3 F = mix(spec_col, spec_col_90, FH);
        F *= fresnel_dielectric_cos(cos_theta_i, spec_ior);
        out_V = V;
        return vec4(F[0] * 1e6f, F[1] * 1e6f, F[2] * 1e6f, 1e6f);
    }

    const vec3 view_dir_ts = normalize(tangent_from_world(T, B, N, -I));
    const vec3 sampled_normal_ts = SampleGGX_VNDF(view_dir_ts, alpha, rand);

    const vec3 reflected_dir_ts = normalize(reflect(-view_dir_ts, sampled_normal_ts));

    out_V = world_from_tangent(T, B, N, reflected_dir_ts);
    return Evaluate_GGXRefractionSpecular_BSDF(view_dir_ts, sampled_normal_ts, reflected_dir_ts, alpha,
                                               spec_ior, spec_F0, spec_col, spec_col_90, preserve_energy);
}

vec4 Evaluate_PrincipledClearcoat_BSDF(vec3 view_dir_ts, vec3 sampled_normal_ts, vec3 reflected_dir_ts,
                                       float coat_roughness2, float coat_ior, float coat_F0) {
    const float D = D_GGX(sampled_normal_ts, vec2(coat_roughness2));
    const float alpha2 = sqr(coat_roughness2);
    const float G = 1.0 / (1.0 + G1_lambda(view_dir_ts, vec2(alpha2)) + G1_lambda(reflected_dir_ts, vec2(alpha2)));

    const float FH = (fresnel_dielectric_cos(dot(reflected_dir_ts, sampled_normal_ts), coat_ior) - coat_F0) /
                     (1.0 - coat_F0);
    float F = mix(coat_F0, 1.0, FH);

    const float denom = 4.0 * abs(view_dir_ts[2]) * abs(reflected_dir_ts[2]);
    F *= (denom != 0.0) ? D * G / denom : 0.0;
    F *= max(reflected_dir_ts[2], 0.0);

    const float pdf = GGX_VNDF_Reflection_Bounded_PDF(D, view_dir_ts, vec2(coat_roughness2));
    return vec4(F, F, F, pdf);
}

vec4 Sample_PrincipledClearcoat_BSDF(vec3 T, vec3 B, vec3 N, vec3 I, float coat_roughness2,
                                     float coat_ior, float coat_F0, const vec2 rand,
                                     out vec3 out_V) {
    [[dont_flatten]] if (sqr(coat_roughness2) < 1e-7) {
        const vec3 V = reflect(I, N);

        const float FH = (fresnel_dielectric_cos(dot(V, N), coat_ior) - coat_F0) / (1.0 - coat_F0);
        const float F = mix(coat_F0, 1.0, FH);

        out_V = V;
        return vec4(F * 1e6f, F * 1e6f, F * 1e6f, 1e6f);
    }

    const vec3 view_dir_ts = normalize(tangent_from_world(T, B, N, -I));
    const vec3 sampled_normal_ts = SampleGGX_VNDF_Bounded(view_dir_ts, vec2(coat_roughness2), rand);

    const vec3 reflected_dir_ts = normalize(reflect(-view_dir_ts, sampled_normal_ts));

    out_V = world_from_tangent(T, B, N, reflected_dir_ts);

    return Evaluate_PrincipledClearcoat_BSDF(view_dir_ts, sampled_normal_ts, reflected_dir_ts, coat_roughness2,
                                             coat_ior, coat_F0);
}

vec4 Evaluate_GGXRefraction_BSDF(const vec3 view_dir_ts, const vec3 sampled_normal_ts,
                                 const vec3 refr_dir_ts, const vec2 alpha, const float eta,
                                 const vec3 refr_col, const bool fresnel, const bool preserve_energy) {
    const float Vz = view_dir_ts[2], Lz = refr_dir_ts[2];
    if (Lz >= 0.0 || Vz <= 0.0 || alpha.x * alpha.y < 1e-7) {
        return vec4(0.0);
    }

    const float VoH = dot(view_dir_ts, sampled_normal_ts);
    const float LoH = dot(refr_dir_ts, sampled_normal_ts);
    if (VoH <= 0.0 || LoH >= 0.0) {
        return vec4(0.0);
    }

    const float D = D_GGX(sampled_normal_ts, alpha);
    const vec2 alpha2 = alpha * alpha;
    const float G1o_lambda = G1_lambda(refr_dir_ts, alpha2), G1i_lambda = G1_lambda(view_dir_ts, alpha2);

    const float denom = LoH + eta * VoH;
    const float jacobian = -LoH / sqr(denom);

    const float F = fresnel ? fresnel_dielectric_cos(VoH, 1.0 / eta) : 0.0;

    const float common_term = D * VoH * jacobian;
    const float bsdf = (1.0 - F) * common_term / (Vz * (1.0 + G1o_lambda + G1i_lambda));
    const float pdf = common_term / (Vz * (1.0 + G1i_lambda));

    vec3 ret = bsdf * refr_col;
    if (preserve_energy) {
        const float rough = sqrt(sqrt(alpha.x * alpha.y));
        const float ior = 1.0 / eta;
        const float E = ggx_E_glass_lookup(max(Vz, 0.0), rough, ior);
        const float Eavg = ggx_Eavg_glass_lookup(rough, ior);
        const float missing = (1.0 - E) / E;
        const vec3 Fss = clamp(refr_col, vec3(0.0), vec3(0.999));
        const vec3 Fms = Fss * Eavg / (vec3(1.0) - Fss * (1.0 - Eavg));
        ret *= vec3(1.0) + Fms * missing;
    }

    return vec4(ret, pdf);
}

vec4 Sample_GGXRefraction_BSDF(const vec3 T, const vec3 B, const vec3 N, const vec3 I, const vec2 alpha,
                               const float eta, const vec3 refr_col, const bool fresnel,
                               const bool preserve_energy, const vec2 rand, out vec4 out_V) {
    [[dont_flatten]] if (alpha.x * alpha.y < 1e-7) {
        const float cosi = -dot(I, N);
        const float cost2 = 1.0 - eta * eta * (1.0 - cosi * cosi);
        if (cost2 < 0) {
            return vec4(0.0);
        }
        const float m = eta * cosi - sqrt(cost2);
        const vec3 V = normalize(eta * I + m * N);
        const float F = fresnel ? fresnel_dielectric_cos(cosi, 1.0 / eta) : 0.0;

        out_V = vec4(V[0], V[1], V[2], m);
        return vec4(refr_col[0] * (1.0 - F) * 1e6f, refr_col[1] * (1.0 - F) * 1e6f,
                    refr_col[2] * (1.0 - F) * 1e6f, 1e6f);
    }

    const vec3 view_dir_ts = normalize(tangent_from_world(T, B, N, -I));
    const vec3 sampled_normal_ts = SampleGGX_VNDF(view_dir_ts, alpha, rand);

    const float cosi = dot(view_dir_ts, sampled_normal_ts);
    const float cost2 = 1.0 - eta * eta * (1.0 - cosi * cosi);
    if (cost2 < 0) {
        return vec4(0.0);
    }
    const float m = eta * cosi - sqrt(cost2);
    const vec3 refr_dir_ts = normalize(-eta * view_dir_ts + m * sampled_normal_ts);

    const vec4 F = Evaluate_GGXRefraction_BSDF(view_dir_ts, sampled_normal_ts, refr_dir_ts, alpha, eta,
                                               refr_col, fresnel, preserve_energy);

    const vec3 V = world_from_tangent(T, B, N, refr_dir_ts);
    out_V = vec4(V[0], V[1], V[2], m);
    return F;
}

struct light_sample_t {
    vec3 col, L, lp;
    float area, dist_mul, pdf;
    uint ray_flags;
    bool cast_shadow, from_env;
};

void create_tbn(const vec3 N, out vec3 out_T, out vec3 out_B) {
    vec3 U;
    [[flatten]] if (abs(N[1]) < 0.999) {
        U = vec3(0.0, 1.0, 0.0);
    } else {
        U = vec3(1.0, 0.0, 0.0);
    }

    out_T = normalize(cross(U, N));
    out_B = cross(N, out_T);
}

vec3 map_to_cone(float r1, float r2, vec3 N, float radius) {
    const vec2 offset = 2.0 * vec2(r1, r2) - vec2(1.0);

    if (offset[0] == 0.0 && offset[1] == 0.0) {
        return N;
    }

    float theta, r;

    if (abs(offset[0]) > abs(offset[1])) {
        r = offset[0];
        theta = 0.25 * PI * (offset[1] / offset[0]);
    } else {
        r = offset[1];
        theta = 0.5 * PI * (1.0 - 0.5 * (offset[0] / offset[1]));
    }

    const vec2 sincos_theta = portable_sincos(theta);
    const vec2 uv = vec2(radius * r * sincos_theta[1], radius * r * sincos_theta[0]);

    vec3 LT, LB;
    create_tbn(normalize(N), LT, LB);

    return N + uv[0] * LT + uv[1] * LB;
}

float sphere_intersection(const vec3 center, const float radius, const vec3 ro, const vec3 rd) {
    const vec3 oc = ro - center;
    const float a = dot(rd, rd);
    const float b = 2 * dot(oc, rd);
    const float c = dot(oc, oc) - radius * radius;
    const float discriminant = b * b - 4 * a * c;
    return (-b - sqrt(max(discriminant, 0.0f))) / (2 * a);
}

void SampleLightSource(vec3 P, vec3 T, vec3 B, vec3 N, vec3 N_pick, const float rand_pick_light, const vec2 rand_light_uv,
                       const vec2 rand_tex_uv, inout light_sample_t ls) {
    float u1 = rand_pick_light;

#if USE_HIERARCHICAL_NEE
    float factor = 1.0;
    uint cur = 0; // start from root
    while ((cur & LEAF_NODE_BIT) == 0) {
        const light_cwbvh_node_t n = g_light_cwnodes[cur];

        float importance[8];
        const float total_importance = calc_lnode_importance(n, P, N_pick, importance);
        [[dont_flatten]] if (total_importance == 0.0) {
            // failed to find lightsource for sampling
            return;
        }

        // normalize
        [[unroll]] for (int j = 0; j < 8; ++j) {
            importance[j] /= total_importance;
        }

        float importance_cdf[9];
        importance_cdf[0] = 0.0;
        [[unroll]] for (int j = 0; j < 8; ++j) {
            importance_cdf[j + 1] = importance_cdf[j] + importance[j];
        }
        // make sure cdf ends with 1.0
        [[unroll]] for (int j = 0; j < 8; ++j) {
            [[flatten]] if (importance_cdf[j + 1] == importance_cdf[8]) {
                importance_cdf[j + 1] = 1.01;
            }
        }

        int next = 0;
        [[unroll]] for (int j = 1; j < 9; ++j) {
            if (importance_cdf[j] <= u1) {
                ++next;
            }
        }

        u1 = fract((u1 - importance_cdf[next]) / importance[next]);
        // Implicit child addressing + meta4 leaf payloads (CWBVH layout): the 0x40 meta bit marks
        // a leaf child resolved through the parent's contiguous light_leaf_prims block
        const uint meta = cwbvh_meta(n, uint(next));
        if ((meta & 0x40u) != 0u) {
            cur = g_light_leaf_prims[n.prim_base + (meta & 0x3fu)];
        } else {
            cur = cwbvh_internal_child(n, uint(next));
        }
        factor *= importance[next];
    }
    const uint light_index = (cur & PRIM_INDEX_BITS);
    factor = (1.0 / factor);
#else
    uint light_index = min(uint(u1 * g_params.li_count), uint(g_params.li_count - 1));
    u1 = u1 * float(g_params.li_count) - float(light_index);
    light_index = g_li_indices[light_index];
    const float factor = float(g_params.li_count);
#endif

    const light_t l = g_lights[light_index];

    ls.col = uintBitsToFloat(l.type_and_param0.yzw);
    ls.cast_shadow = LIGHT_CAST_SHADOW(l);
    ls.from_env = false;
    ls.ray_flags = 0;

    const uint l_type = LIGHT_TYPE(l);
    [[dont_flatten]] if (l_type == LIGHT_TYPE_SPHERE) {
        const float r1 = rand_light_uv.x, r2 = rand_light_uv.y;

        vec3 light_normal = l.SPH_POS - P;
        float d;
        light_normal = normalize_len(light_normal, d);

        if (d > l.SPH_RADIUS) {
            const float temp = sqrt(d * d - l.SPH_RADIUS * l.SPH_RADIUS);
            const float disk_radius = (temp * l.SPH_RADIUS) / d;
            float disk_dist = l.SPH_RADIUS > 0.0 ? ((temp * disk_radius) / l.SPH_RADIUS) : d;
            const vec3 sampled_dir = normalize_len(map_to_cone(r1, r2, disk_dist * light_normal, disk_radius), disk_dist);

            if (l.SPH_RADIUS > 0.0) {
                const float ls_dist = sphere_intersection(l.SPH_POS, l.SPH_RADIUS, P, sampled_dir);

                const vec3 light_surf_pos = P + sampled_dir * ls_dist;
                const vec3 light_forward = normalize(light_surf_pos - l.SPH_POS);

                const float sampled_area = PI * disk_radius * disk_radius;
                const float cos_theta = dot(sampled_dir, light_normal);

                ls.lp = offset_ray(light_surf_pos, light_forward);
                ls.pdf = (disk_dist * disk_dist) / (sampled_area * cos_theta);
            } else {
                ls.lp = l.SPH_POS;
                ls.pdf = (disk_dist * disk_dist) / PI;
            }

            ls.L = sampled_dir;
            ls.area = PI * disk_radius * disk_radius;
            ls.ray_flags = LIGHT_RAY_VISIBILITY(l);

            if (!LIGHT_VISIBLE(l)) {
                ls.area = 0.0;
            }

            [[dont_flatten]] if (l.SPH_SPOT > 0.0) {
                const float _dot = -dot(ls.L, l.SPH_DIR);
                if (_dot > 0.0) {
                    const float _angle = acos(saturate(_dot));
                    ls.col *= saturate((l.SPH_SPOT - _angle) / l.SPH_BLEND);
                } else {
                    ls.col *= 0.0;
                }
            }
        }
    } else [[dont_flatten]] if (l_type == LIGHT_TYPE_DIR) {
        ls.L = l.DIR_DIR;
        ls.area = 0.0;
        ls.pdf = 1.0;
        ls.dist_mul = MAX_DIST;
        [[dont_flatten]] if (l.DIR_TAN_ANGLE != 0.0) {
            const float r1 = rand_light_uv.x, r2 = rand_light_uv.y;

            const float radius = l.DIR_TAN_ANGLE;
            ls.L = normalize(map_to_cone(r1, r2, ls.L, radius));
            ls.area = PI * radius * radius;

            const float cos_theta = dot(ls.L, l.DIR_DIR);
            ls.pdf = 1.0 / (ls.area * cos_theta);
        }
        ls.lp = P + ls.L;
        ls.ray_flags = LIGHT_RAY_VISIBILITY(l);

        if (!LIGHT_VISIBLE(l)) {
            ls.area = 0.0;
        }
    } else [[dont_flatten]] if (l_type == LIGHT_TYPE_RECT) {
        const vec3 light_pos = l.RECT_POS;
        const vec3 light_u = l.RECT_U, light_v = l.RECT_V;
        const vec3 light_forward = normalize(cross(light_u, light_v));

        vec3 cpos = light_pos, cu = light_u, cv = light_v;
        float carea = l.RECT_AREA;
        bool in_cone = true;
        if (l.RECT_SPREAD_NORMALIZATION > 0.0) {
            in_cone = spread_clamp_rect(P, l.RECT_TAN_HALF_SPREAD, cpos, cu, cv, carea);
        }

        vec3 lp;
        float pdf = 0.0;

        if (in_cone) {
#if USE_SPHERICAL_AREA_LIGHT_SAMPLING
            pdf = SampleSphericalRectangle(P, cpos, cu, cv, rand_light_uv, lp);
            if (pdf <= 0.0)
#endif
            {
                const float r1 = rand_light_uv.x - 0.5, r2 = rand_light_uv.y - 0.5;
                lp = cpos + cu * r1 + cv * r2;
            }
        } else {
            lp = cpos;
        }

        float ls_dist;
        ls.L = normalize_len(lp - P, ls_dist);
        ls.ray_flags = LIGHT_RAY_VISIBILITY(l);

        const float cos_theta = dot(-ls.L, light_forward);
        if (in_cone && cos_theta > 0.0) {
            ls.lp = offset_ray(lp, light_forward);
            ls.pdf = (pdf > 0.0) ? pdf : (ls_dist * ls_dist) / (carea * cos_theta);
            ls.area = carea;
            if (!LIGHT_VISIBLE(l)) {
                ls.area = 0.0;
            }
            [[dont_flatten]] if (LIGHT_SKY_PORTAL(l)) {
                vec3 env_col = g_params.env_col.xyz;
                const uint env_map = floatBitsToUint(g_params.env_col.w);
                if (env_map != 0xffffffff) {
#if BINDLESS
                    env_col *= SampleLatlong_RGBE(env_map, ivec2(g_params.env_map_res >> 16u, g_params.env_map_res & 0xffff), ls.L, g_params.env_rotation, rand_tex_uv);
#else
                    env_col *= SampleLatlong_RGBE(g_textures[env_map], ls.L, g_params.env_rotation, rand_tex_uv);
#endif
                }
                ls.col *= env_col;
                ls.from_env = true;
            }
            if (l.RECT_SPREAD_NORMALIZATION > 0.0) {
                ls.col *= spread_attenuation(ls.L, light_forward, l.RECT_TAN_HALF_SPREAD, l.RECT_SPREAD_NORMALIZATION);
            }
        }
    } else [[dont_flatten]] if (l_type == LIGHT_TYPE_DISK) {
        const vec3 light_pos = l.DISK_POS;
        const vec3 light_u = l.DISK_U;
        const vec3 light_v = l.DISK_V;

        vec3 cpos = light_pos, cu = light_u, cv = light_v;
        float carea = l.DISK_AREA;
        int mode = 1;
        if (l.DISK_SPREAD_NORMALIZATION > 0.0) {
            mode = spread_clamp_disk(P, l.DISK_TAN_HALF_SPREAD, cpos, cu, cv, carea);
        }

        vec3 lp;
        if (mode == 3) {
            lp = cpos + cu * (rand_light_uv.x - 0.5) + cv * (rand_light_uv.y - 0.5);
        } else {
            vec2 offset = 2.0 * rand_light_uv - vec2(1.0);
            if (offset[0] != 0.0 || offset[1] != 0.0) {
                float theta, r;
                if (abs(offset[0]) > abs(offset[1])) {
                    r = offset[0];
                    theta = 0.25 * PI * (offset[1] / offset[0]);
                } else {
                    r = offset[1];
                    theta = 0.5 * PI - 0.25 * PI * (offset[0] / offset[1]);
                }

                const vec2 sincos_theta = portable_sincos(theta);

                offset[0] = 0.5 * r * sincos_theta[1];
                offset[1] = 0.5 * r * sincos_theta[0];
            }

            lp = cpos + cu * offset[0] + cv * offset[1];
        }
        if (mode == 0) {
            lp = cpos;
        }

        const vec3 light_forward = normalize(cross(light_u, light_v));

        ls.lp = offset_ray(lp, light_forward);
        float ls_dist;
        ls.L = normalize_len(lp - P, ls_dist);
        ls.area = l.DISK_AREA;
        ls.ray_flags = LIGHT_RAY_VISIBILITY(l);

        const float cos_theta = dot(-ls.L, light_forward);
        [[flatten]] if (mode != 0 && cos_theta > 0.0) {
            ls.pdf = (ls_dist * ls_dist) / (carea * cos_theta);
        }

        if (!LIGHT_VISIBLE(l)) {
            ls.area = 0.0;
        }
        if (mode == 0) {
            ls.area = 0.0;
        }

        [[dont_flatten]] if (LIGHT_SKY_PORTAL(l)) {
            vec3 env_col = g_params.env_col.xyz;
            const uint env_map = floatBitsToUint(g_params.env_col.w);
            if (env_map != 0xffffffff) {
#if BINDLESS
                env_col *= SampleLatlong_RGBE(env_map, ivec2(g_params.env_map_res >> 16u, g_params.env_map_res & 0xffff), ls.L, g_params.env_rotation, rand_tex_uv);
#else
                env_col *= SampleLatlong_RGBE(g_textures[env_map], ls.L, g_params.env_rotation, rand_tex_uv);
#endif
            }
            ls.col *= env_col;
            ls.from_env = true;
        }
        if (l.DISK_SPREAD_NORMALIZATION > 0.0) {
            ls.col *= spread_attenuation(ls.L, light_forward, l.DISK_TAN_HALF_SPREAD, l.DISK_SPREAD_NORMALIZATION);
            if (mode != 0) {
                // sub-rect / circle domains can stick out of the emitter: those points radiate nothing
                const float len_u = length(light_u), len_v = length(light_v);
                const vec3 un = light_u * (1.0 / len_u), vn = light_v * (1.0 / len_v);
                const vec3 inplane = lp - light_pos;
                const float su = dot(un, inplane), sv = dot(vn, inplane);
                const float eps_u = (0.5 + 1e-7) * len_u + 1e-6, eps_v = (0.5 + 1e-7) * len_v + 1e-6;
                if (sqr(su / eps_u) + sqr(sv / eps_v) > 1.0) {
                    ls.pdf = 0.0;
                    ls.area = 0.0;
                }
            }
        }
    } else [[dont_flatten]] if (l_type == LIGHT_TYPE_LINE) {
        const vec3 light_pos = l.LINE_POS;
        const vec3 light_dir = l.LINE_V;

        const float r1 = rand_light_uv.x, r2 = rand_light_uv.y;

        const vec3 center_to_surface = P - light_pos;

        vec3 light_u = normalize(cross(center_to_surface, light_dir));
        vec3 light_v = cross(light_u, light_dir);

        const float phi = PI * r1;
        const vec2 sincos_phi = portable_sincos(phi);
        const vec3 normal = sincos_phi[1] * light_u - sincos_phi[0] * light_v;

        const vec3 lp = light_pos + normal * l.LINE_RADIUS + (r2 - 0.5) * light_dir * l.LINE_HEIGHT;

        ls.lp = lp;
        float ls_dist;
        ls.L = normalize_len(lp - P, ls_dist);

        ls.area = 0.5 * l.LINE_AREA;
        ls.ray_flags = LIGHT_RAY_VISIBILITY(l);

        const float cos_theta = -dot(ls.L, normal);
        [[flatten]] if (cos_theta > 0.0) {
            ls.pdf = (ls_dist * ls_dist) / (ls.area * cos_theta);
        }

        if (!LIGHT_VISIBLE(l)) {
            ls.area = 0.0;
        }
    } else [[dont_flatten]] if (l_type == LIGHT_TYPE_TRI) {
        const uint ltri_index = floatBitsToUint(l.TRI_TRI_INDEX);
        const mesh_instance_t lmi = g_mesh_instances[floatBitsToUint(l.TRI_MI_INDEX)];

        const vertex_t v1 = g_vertices[g_vtx_indices[ltri_index * 3 + 0]];
        const vertex_t v2 = g_vertices[g_vtx_indices[ltri_index * 3 + 1]];
        const vertex_t v3 = g_vertices[g_vtx_indices[ltri_index * 3 + 2]];

        const vec3 p1 = (lmi.xform * vec4(v1.p[0], v1.p[1], v1.p[2], 1.0)).xyz,
                   p2 = (lmi.xform * vec4(v2.p[0], v2.p[1], v2.p[2], 1.0)).xyz,
                   p3 = (lmi.xform * vec4(v3.p[0], v3.p[1], v3.p[2], 1.0)).xyz;
        const vec2 uv1 = vec2(v1.t[0], v1.t[1]),
                   uv2 = vec2(v2.t[0], v2.t[1]),
                   uv3 = vec2(v3.t[0], v3.t[1]);

        const vec3 e1 = p2 - p1, e2 = p3 - p1;
        float light_fwd_len;
        vec3 light_forward = normalize_len(cross(e1, e2), light_fwd_len);
        ls.area = 0.5 * light_fwd_len;
        ls.ray_flags = LIGHT_RAY_VISIBILITY(l);

        vec3 lp;
        vec2 luvs;
        float pdf;

#if USE_SPHERICAL_AREA_LIGHT_SAMPLING
        // Spherical triangle sampling
        pdf = SampleSphericalTriangle(P, p1, p2, p3, rand_light_uv, ls.L);
        if (pdf > 0.0) {
            // find u, v of intersection point
            const vec3 pvec = cross(ls.L, e2);
            const vec3 tvec = P - p1, qvec = cross(tvec, e1);

            const float inv_det = 1.0 / dot(e1, pvec);
            const float tri_u = dot(tvec, pvec) * inv_det, tri_v = dot(ls.L, qvec) * inv_det;

            lp = (1.0 - tri_u - tri_v) * p1 + tri_u * p2 + tri_v * p3;
            luvs = (1.0 - tri_u - tri_v) * uv1 + tri_u * uv2 + tri_v * uv3;
        } else
#endif
        {
            // Flat triangle sampling
            const float r1 = sqrt(rand_light_uv.x), r2 = rand_light_uv.y;

            luvs = uv1 * (1.0 - r1) + r1 * (uv2 * (1.0 - r2) + uv3 * r2);
            lp = p1 * (1.0 - r1) + r1 * (p2 * (1.0 - r2) + p3 * r2);

            float ls_dist;
            ls.L = normalize_len(lp - P, ls_dist);

            const float cos_theta = -dot(ls.L, light_forward);
            pdf = (ls_dist * ls_dist) / (ls.area * cos_theta);
        }

        float cos_theta = -dot(ls.L, light_forward);
        ls.lp = offset_ray(lp, cos_theta >= 0.0 ? light_forward : -light_forward);
        if (LIGHT_DOUBLE_SIDED(l)) { // doublesided
            cos_theta = abs(cos_theta);
        }
        [[dont_flatten]] if (cos_theta > 0.0) {
            ls.pdf = pdf;
            const uint tex_index = floatBitsToUint(l.TRI_TEX_INDEX);
            if (tex_index != 0xffffffff) {
                ls.col *= SampleBilinear_NonUniform(tex_index, luvs, 0 /* lod */, rand_tex_uv, true /* YCoCg */, true /* SRGB */).xyz;
            }
        }
    } else [[dont_flatten]] if (l_type == LIGHT_TYPE_ENV) {
        const float rx = rand_light_uv.x, ry = rand_light_uv.y;

        vec4 dir_and_pdf;
        if (g_params.env_qtree_levels > 0) {
            // Sample environment using quadtree
            dir_and_pdf = Sample_EnvQTree(g_params.env_rotation, g_env_qtree, g_params.env_qtree_levels, u1, rx, ry);
        } else {
            // Sample environment as hemishpere
            vec2 dir;
            const float r = concentric_disk(vec2(rx, ry), dir);
            const float q = r * r;
            const float radius = sqrt(max(1.0 - q * q, 0.0));
            vec3 V = vec3(dir.x * radius, dir.y * radius, q); // in tangent-space

            dir_and_pdf.xyz = world_from_tangent(T, B, N, V);
            dir_and_pdf.w = 0.5 / PI;
        }

        ls.L = dir_and_pdf.xyz;
        ls.col *= g_params.env_col.xyz;

        const uint env_map = floatBitsToUint(g_params.env_col.w);
        if (env_map != 0xffffffff) {
#if BINDLESS
            ls.col *= SampleLatlong_RGBE(env_map, ivec2(g_params.env_map_res >> 16u, g_params.env_map_res & 0xffff), ls.L, g_params.env_rotation, rand_tex_uv);
#else
            ls.col *= SampleLatlong_RGBE(g_textures[env_map], ls.L, g_params.env_rotation, rand_tex_uv);
#endif
        }

        ls.area = 1.0;
        ls.lp = P + ls.L;
        ls.dist_mul = MAX_DIST;
        ls.pdf = dir_and_pdf.w;
        ls.from_env = true;
        ls.ray_flags = LIGHT_RAY_VISIBILITY(l);
    }

    if ((ls.col[0] + ls.col[1] + ls.col[2]) < FLT_EPS) {
        ls.pdf = 0.0;
    }
    ls.pdf /= factor;
}

const uint SM_STACK_SIZE = 12;
shared uint g_stack[LOCAL_GROUP_SIZE_X * LOCAL_GROUP_SIZE_Y][SM_STACK_SIZE];
uint g_stack_spill[MAX_STACK_SIZE - SM_STACK_SIZE];
shared float g_stack_factors[LOCAL_GROUP_SIZE_X * LOCAL_GROUP_SIZE_Y][SM_STACK_SIZE];
float g_stack_factors_spill[MAX_STACK_SIZE - SM_STACK_SIZE];

float EvalTriLightFactor(const vec3 P, uint tri_index) {
    uint stack_size = 0;
    STACK_PUSH2(0, 1.0);

    while (stack_size != 0) {
        uint cur = 0;
        float cur_factor = 0.0;
        STACK_POP2(cur, cur_factor);

        if ((cur & LEAF_NODE_BIT) == 0) {
            const light_cwbvh_node_t n = g_light_cwnodes[cur];

            float importance[8];
            // geometry at surf.P (the pick CDF point); unweighted basis - tri-light emission is two-sided,
            // grazing weights here would inflate BSDF-hit MIS weights
            const float total_importance = calc_lnode_importance_contained(n, P, P, importance);

            // Drain the candidate mask with findLSB() so only the non-zero-importance children are
            // visited (slot order preserved).
            uint cand_mask = 0u;
            for (uint j = 0; j < 8; ++j) {
                if (importance[j] > 0.0) {
                    cand_mask |= 1u << j;
                }
            }

            while (cand_mask != 0u) {
                const uint j = uint(findLSB(cand_mask)); // findLSB() returns a signed int - cast it
                cand_mask &= cand_mask - 1u;             // clears the lowest set bit in one op

                const float child_factor = cur_factor * importance[j] / total_importance;
                const uint meta = cwbvh_meta(n, j);
                if ((meta & 0x80u) != 0u) {
                    STACK_PUSH2(cwbvh_internal_child(n, j), child_factor);
                } else {
                    // leaf light: meta4 rank -> the parent's contiguous payload block
                    STACK_PUSH2(g_light_leaf_prims[n.prim_base + (meta & 0x3fu)], child_factor);
                }
            }
        } else {
            const int light_index = int(cur & PRIM_INDEX_BITS);

            light_t l = g_lights[light_index];
            if (LIGHT_TYPE(l) == LIGHT_TYPE_TRI && floatBitsToUint(l.TRI_TRI_INDEX) == tri_index) {
                // needed triangle found
                return 1.0 / cur_factor;
            }
        }
    }

    return 1.0;
}

vec3 Evaluate_EnvColor(const ray_data_t ray, const float pdf_factor, const vec2 tex_rand) {
    const vec3 rd = vec3(ray.d[0], ray.d[1], ray.d[2]);
#if PRIMARY
    vec3 env_col = g_params.back_col.xyz;
    const uint env_map = floatBitsToUint(g_params.back_col.w);
    const uint env_map_res = g_params.back_map_res;
    const float env_map_rotation = g_params.back_rotation;
#else
    vec3 env_col = is_indirect(ray.depth) ? g_params.env_col.xyz : g_params.back_col.xyz;
    const uint env_map = is_indirect(ray.depth) ? floatBitsToUint(g_params.env_col.w) : floatBitsToUint(g_params.back_col.w);
    const uint env_map_res = is_indirect(ray.depth) ? g_params.env_map_res : g_params.back_map_res;
    const float env_map_rotation = is_indirect(ray.depth) ? g_params.env_rotation : g_params.back_rotation;
#endif
    if (env_map != 0xffffffff) {
#if BINDLESS
        env_col *= SampleLatlong_RGBE(env_map, ivec2(env_map_res >> 16u, env_map_res & 0xffff), rd, env_map_rotation, tex_rand);
#else
        env_col *= SampleLatlong_RGBE(g_textures[env_map], rd, env_map_rotation, tex_rand);
#endif
    }

#if USE_NEE
    if (g_params.env_light_index != 0xffffffff && pdf_factor >= 0.0 && is_indirect(ray.depth)) {
        if (g_params.env_qtree_levels > 0) {
            const float light_pdf = Evaluate_EnvQTree(env_map_rotation, g_env_qtree, g_params.env_qtree_levels, rd) / pdf_factor;
            const float bsdf_pdf = ray.pdf;

            const float mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            env_col *= mis_weight;
        } else {
            const float light_pdf = 0.5 / (PI * pdf_factor);
            const float bsdf_pdf = ray.pdf;

            const float mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            env_col *= mis_weight;
        }
    }
#endif

    return env_col;
}

vec3 Evaluate_LightColor(const ray_data_t ray, const hit_data_t inter, const vec2 tex_rand) {
    const vec3 ro = vec3(ray.o[0], ray.o[1], ray.o[2]);
    const vec3 rd = vec3(ray.d[0], ray.d[1], ray.d[2]);

    const vec3 P = ro + inter.t * rd;

    const light_t l = g_lights[-inter.obj_index - 1];
#if USE_HIERARCHICAL_NEE
    const float pdf_factor = (1.0 / inter.u);
#else
    const float pdf_factor = float(g_params.li_count);
#endif

    vec3 lcol = uintBitsToFloat(l.type_and_param0.yzw);
    [[dont_flatten]] if (LIGHT_SKY_PORTAL(l)) {
        vec3 env_col = g_params.env_col.xyz;
        const uint env_map = floatBitsToUint(g_params.env_col.w);
        if (env_map != 0xffffffff) {
#if BINDLESS
            env_col *= SampleLatlong_RGBE(env_map, ivec2(g_params.env_map_res >> 16u, g_params.env_map_res & 0xffff), rd, g_params.env_rotation, tex_rand);
#else
            env_col *= SampleLatlong_RGBE(g_textures[env_map], rd, g_params.env_rotation, tex_rand);
#endif
        }
        lcol *= env_col;
    }

    const uint l_type = LIGHT_TYPE(l);
    if (l_type == LIGHT_TYPE_SPHERE) {
        float d;
        const vec3 disk_normal = normalize_len(l.SPH_POS - ro, d);

        if (d > l.SPH_RADIUS) {
            const float temp = sqrt(d * d - l.SPH_RADIUS * l.SPH_RADIUS);
            const float disk_radius = (temp * l.SPH_RADIUS) / d;
            const float disk_dist = l.SPH_RADIUS > 0.0 ? ((temp * disk_radius) / l.SPH_RADIUS) : d;

            const float sampled_area = PI * disk_radius * disk_radius;
            const float cos_theta = dot(rd, disk_normal);

            const float light_pdf = (disk_dist * disk_dist) / (sampled_area * cos_theta * pdf_factor);
            const float bsdf_pdf = ray.pdf;

            const float mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            lcol *= mis_weight;

            [[dont_flatten]] if (l.SPH_SPOT > 0.0 && l.SPH_BLEND > 0.0) {
                const float _dot = -dot(rd, l.SPH_DIR);
                const float _angle = acos(saturate(_dot));
                [[flatten]] if (l.SPH_BLEND > 0.0) {
                    lcol *= saturate((l.SPH_SPOT - _angle) / l.SPH_BLEND);
                }
            }
        }
    } else if (l_type == LIGHT_TYPE_DIR) {
        const float radius = l.DIR_TAN_ANGLE;
        const float light_area = PI * radius * radius;

        const float cos_theta = dot(rd, l.DIR_DIR);

        const float light_pdf = 1.0 / (light_area * cos_theta * pdf_factor);
        const float bsdf_pdf = ray.pdf;

        const float mis_weight = power_heuristic(bsdf_pdf, light_pdf);
        lcol *= mis_weight;
    } else if (l_type == LIGHT_TYPE_RECT) {
        const vec3 light_pos = l.RECT_POS;
        const vec3 light_u = l.RECT_U, light_v = l.RECT_V;
        const vec3 light_forward = normalize(cross(light_u, light_v));

        if (l.RECT_SPREAD_NORMALIZATION > 0.0) {
            lcol *= spread_attenuation(rd, light_forward, l.RECT_TAN_HALF_SPREAD, l.RECT_SPREAD_NORMALIZATION);
        }

        vec3 cpos = light_pos, cu = light_u, cv = light_v;
        float carea = l.RECT_AREA;
        bool in_cone = true;
        if (l.RECT_SPREAD_NORMALIZATION > 0.0) {
            in_cone = spread_clamp_rect(ro, l.RECT_TAN_HALF_SPREAD, cpos, cu, cv, carea);
        }

        float light_pdf = 0.0;
        if (in_cone) {
#if USE_SPHERICAL_AREA_LIGHT_SAMPLING
            vec3 _unused;
            light_pdf = SampleSphericalRectangle(ro, cpos, cu, cv, vec2(0.0), _unused) / pdf_factor;
#endif
            if (light_pdf == 0.0) {
                const float light_area = carea;
                const float cos_theta = dot(rd, light_forward);
                light_pdf = (inter.t * inter.t) / (light_area * cos_theta * pdf_factor);
            }
        }

        const float bsdf_pdf = ray.pdf;
        const float mis_weight = power_heuristic(bsdf_pdf, light_pdf);
        lcol *= mis_weight;
    } else if (l_type == LIGHT_TYPE_DISK) {
        const vec3 light_pos = l.DISK_POS;
        const vec3 light_u = l.DISK_U, light_v = l.DISK_V;
        const vec3 light_forward = normalize(cross(light_u, light_v));

        if (l.DISK_SPREAD_NORMALIZATION > 0.0) {
            lcol *= spread_attenuation(rd, light_forward, l.DISK_TAN_HALF_SPREAD, l.DISK_SPREAD_NORMALIZATION);
        }

        vec3 cpos = light_pos, cu = light_u, cv = light_v;
        float carea = l.DISK_AREA;
        bool in_cone = true;
        if (l.DISK_SPREAD_NORMALIZATION > 0.0) {
            in_cone = (spread_clamp_disk(ro, l.DISK_TAN_HALF_SPREAD, cpos, cu, cv, carea) != 0);
        }

        const float light_area = carea;
        const float cos_theta = dot(rd, light_forward);

        const float light_pdf = in_cone ? (inter.t * inter.t) / (light_area * cos_theta * pdf_factor) : 0.0;
        const float bsdf_pdf = ray.pdf;

        const float mis_weight = power_heuristic(bsdf_pdf, light_pdf);
        lcol *= mis_weight;
    } else if (l_type == LIGHT_TYPE_LINE) {
        const vec3 light_pos = l.LINE_POS;
        const vec3 light_dir = l.LINE_V;
        const float light_area = 0.5 * l.LINE_AREA;

        const vec3 hit_pos = ro + inter.t * rd;
        const vec3 to_hit = hit_pos - light_pos;
        const vec3 normal = normalize(to_hit - dot(to_hit, light_dir) * light_dir);

        const float cos_theta = -dot(rd, normal);

        const float light_pdf = (inter.t * inter.t) / (light_area * cos_theta * pdf_factor);
        const float bsdf_pdf = ray.pdf;

        const float mis_weight = power_heuristic(bsdf_pdf, light_pdf);
        lcol *= mis_weight;
    }
    return lcol;
}

struct surface_t {
    vec3 P, T, B, N, plane_N;
    vec2 uvs;
};

vec3 Evaluate_DiffuseNode(const light_sample_t ls, const ray_data_t ray, const surface_t surf,
                          const vec3 base_color, const float roughness,
                          const bool use_mis, inout shadow_ray_t sh_r) {
    const vec3 I = vec3(ray.d[0], ray.d[1], ray.d[2]);

    const vec4 diff_col = Evaluate_OrenDiffuse_BSDF(-I, surf.N, ls.L, roughness, base_color);
    const float bsdf_pdf = diff_col[3];

    float mis_weight = 1.0;
    if (use_mis && ls.area > 0.0) {
        mis_weight = power_heuristic(ls.pdf, bsdf_pdf);
    }

    const vec3 lcol = ls.col * diff_col.xyz * (mis_weight / ls.pdf);

    [[dont_flatten]] if (!ls.cast_shadow) {
        // apply light immediately
        return lcol;
    }

    // schedule shadow ray
    vec3 new_o = offset_ray(surf.P, surf.plane_N);
    sh_r.o[0] = new_o[0]; sh_r.o[1] = new_o[1]; sh_r.o[2] = new_o[2];
    sh_r.c[0] = lcol[0]; sh_r.c[1] = lcol[1]; sh_r.c[2] = lcol[2];
    sh_r.xy = ray.xy;
    sh_r.depth = ray.depth;

    return vec3(0.0);
}

void Sample_DiffuseNode(const ray_data_t ray, const surface_t surf, const vec3 base_color,
                        const float roughness, const vec2 rand, inout ray_data_t new_ray) {
    const vec3 I = vec3(ray.d[0], ray.d[1], ray.d[2]);

    vec3 V;
    const vec4 F = Sample_OrenDiffuse_BSDF(surf.T, surf.B, surf.N, I, roughness, base_color, rand, V);

    new_ray.depth = pack_ray_type(RAY_TYPE_DIFFUSE);
    new_ray.depth |= mask_ray_depth(ray.depth) + pack_ray_depth(1, 0, 0, 0);

    vec3 new_o = offset_ray(surf.P, surf.plane_N);
    new_ray.o[0] = new_o[0]; new_ray.o[1] = new_o[1]; new_ray.o[2] = new_o[2];
    new_ray.d[0] = V[0]; new_ray.d[1] = V[1]; new_ray.d[2] = V[2];

    new_ray.c[0] = F[0] / F[3];
    new_ray.c[1] = F[1] / F[3];
    new_ray.c[2] = F[2] / F[3];
    new_ray.pdf = F[3];
    new_ray.cone_spread += MAX_CONE_SPREAD_INCREMENT;
}

vec3 Evaluate_GlossyNode(const light_sample_t ls, const ray_data_t ray, const surface_t surf,
                         const vec3 base_color, const float roughness, const float regularize_alpha,
                         const bool use_mis, inout shadow_ray_t sh_r) {
    const vec3 I = vec3(ray.d[0], ray.d[1], ray.d[2]);
    const vec3 H = normalize(ls.L - I);

    const vec3 view_dir_ts = tangent_from_world(surf.T, surf.B, surf.N, -I);
    const vec3 light_dir_ts = tangent_from_world(surf.T, surf.B, surf.N, ls.L);
    const vec3 sampled_normal_ts = tangent_from_world(surf.T, surf.B, surf.N, H);

    const vec2 alpha = calc_alpha(roughness, 0.0, regularize_alpha);
    if (alpha.x * alpha.y < 1e-7f) {
        return vec3(0.0);
    }

    const vec4 spec_col = Evaluate_GGXSpecular_BSDF(
        view_dir_ts, sampled_normal_ts, light_dir_ts, alpha, 1.0, 0.0, base_color, base_color,
        0.0, base_color, base_color, true);
    const float bsdf_pdf = spec_col[3];

    float mis_weight = 1.0;
    if (use_mis && ls.area > 0.0) {
        mis_weight = power_heuristic(ls.pdf, bsdf_pdf);
    }
    const vec3 lcol = ls.col * spec_col.rgb * (mis_weight / ls.pdf);

    [[dont_flatten]] if (!ls.cast_shadow) {
        // apply light immediately
        return lcol;
    }

    // schedule shadow ray
    vec3 new_o = offset_ray(surf.P, surf.plane_N);
    sh_r.o[0] = new_o[0]; sh_r.o[1] = new_o[1]; sh_r.o[2] = new_o[2];
    sh_r.c[0] = lcol[0];
    sh_r.c[1] = lcol[1];
    sh_r.c[2] = lcol[2];
    sh_r.xy = ray.xy;
    sh_r.depth = ray.depth;

    return vec3(0.0);
}

void Sample_GlossyNode(const ray_data_t ray, const surface_t surf, const vec3 base_color,
                       const float roughness, const float regularize_alpha,
                       const vec2 rand, inout ray_data_t new_ray) {
    const vec3 I = vec3(ray.d[0], ray.d[1], ray.d[2]);
    const vec2 alpha = calc_alpha(roughness, 0.0, regularize_alpha);

    vec3 V;
    const vec4 F = Sample_GGXSpecular_BSDF(surf.T, surf.B, surf.N, I, alpha, 1.0, 0.0, base_color, base_color,
                                           0.0, base_color, base_color, true, rand, V);

    new_ray.depth = pack_ray_type(RAY_TYPE_SPECULAR);
    new_ray.depth |= mask_ray_depth(ray.depth) + pack_ray_depth(0, 1, 0, 0);

    vec3 new_o = offset_ray(surf.P, surf.plane_N);
    new_ray.o[0] = new_o[0]; new_ray.o[1] = new_o[1]; new_ray.o[2] = new_o[2];
    new_ray.d[0] = V[0]; new_ray.d[1] = V[1]; new_ray.d[2] = V[2];

    new_ray.c[0] = F[0] / F[3];
    new_ray.c[1] = F[1] / F[3];
    new_ray.c[2] = F[2] / F[3];
    new_ray.pdf = F[3];
    new_ray.cone_spread += MAX_CONE_SPREAD_INCREMENT * min(alpha.x, alpha.y);
}

vec3 Evaluate_RefractiveNode(const light_sample_t ls, const ray_data_t ray, const surface_t surf,
                             const vec3 base_color, const float roughness, const float regularize_alpha,
                             const float eta, const bool use_mis, inout shadow_ray_t sh_r) {
    const vec3 I = vec3(ray.d[0], ray.d[1], ray.d[2]);
    const vec3 H = normalize(ls.L - I * eta);
    const vec3 view_dir_ts = tangent_from_world(surf.T, surf.B, surf.N, -I);
    const vec3 light_dir_ts = tangent_from_world(surf.T, surf.B, surf.N, ls.L);
    const vec3 sampled_normal_ts = tangent_from_world(surf.T, surf.B, surf.N, H);

    const vec4 refr_col =
        Evaluate_GGXRefraction_BSDF(view_dir_ts, sampled_normal_ts, light_dir_ts,
                                    calc_alpha(roughness, 0.0, regularize_alpha), eta, base_color, false, false);
    const float bsdf_pdf = refr_col[3];

    float mis_weight = 1.0;
    if (use_mis && ls.area > 0.0) {
        mis_weight = power_heuristic(ls.pdf, bsdf_pdf);
    }
    const vec3 lcol = ls.col * refr_col.rgb * (mis_weight / ls.pdf);

    [[dont_flatten]] if (!ls.cast_shadow) {
        // apply light immediately
        return lcol;
    }

    // schedule shadow ray
    vec3 new_o = offset_ray(surf.P, -surf.plane_N);
    sh_r.o[0] = new_o[0]; sh_r.o[1] = new_o[1]; sh_r.o[2] = new_o[2];
    sh_r.c[0] = lcol[0]; sh_r.c[1] = lcol[1]; sh_r.c[2] = lcol[2];
    sh_r.xy = ray.xy;
    sh_r.depth = ray.depth;

    return vec3(0.0);
}

void Sample_RefractiveNode(const ray_data_t ray, const surface_t surf, const vec3 base_color,
                           const float roughness, const float regularize_alpha, const bool is_backfacing, const float int_ior,
                           const float ext_ior, const vec2 rand, inout ray_data_t new_ray) {
    const vec3 I = vec3(ray.d[0], ray.d[1], ray.d[2]);
    const vec2 alpha = calc_alpha(roughness, 0.0, regularize_alpha);
    const float eta = is_backfacing ? (int_ior / ext_ior) : (ext_ior / int_ior);

    vec4 _V;
    const vec4 F = Sample_GGXRefraction_BSDF(surf.T, surf.B, surf.N, I, alpha, eta, base_color, false, false, rand, _V);

    const vec3 V = _V.xyz;
    const float m = _V[3];

    new_ray.depth = pack_ray_type(RAY_TYPE_REFR);
    new_ray.depth |= mask_ray_depth(ray.depth) + pack_ray_depth(0, 0, 1, 0);

    new_ray.c[0] = F[0] / F[3];
    new_ray.c[1] = F[1] / F[3];
    new_ray.c[2] = F[2] / F[3];
    new_ray.pdf = F[3];

    if (!is_backfacing) {
        // Entering the surface, push new value
        push_ior_stack(new_ray.ior, int_ior);
    } else {
        // Exiting the surface, pop the last ior value
        pop_ior_stack(new_ray.ior, 1.0);
    }

    vec3 new_o = offset_ray(surf.P, -surf.plane_N);
    new_ray.o[0] = new_o[0]; new_ray.o[1] = new_o[1]; new_ray.o[2] = new_o[2];
    new_ray.d[0] = V[0]; new_ray.d[1] = V[1]; new_ray.d[2] = V[2];
    new_ray.cone_spread += MAX_CONE_SPREAD_INCREMENT * min(alpha.x, alpha.y);
}

struct diff_params_t {
    vec3 base_color;
    vec3 sheen_color;
    float roughness;
    float sheen_roughness;
};

struct spec_params_t {
    vec3 tmp_col;
    float roughness;
    float ior;
    float fresnel_ior;
    float F0;
    float anisotropy;
    float metallic;
    vec3 metal_f0;
    vec3 metal_f82_b;
};

struct coat_params_t {
    float weight;
    float roughness;
    float ior;
    float F0;
};

struct transmission_params_t {
    float eta;
    bool backfacing;
};

vec3 Evaluate_PrincipledNode(const light_sample_t ls, const ray_data_t ray,
                             const surface_t surf, const lobe_weights_t lobe_weights,
                             const diff_params_t diff, const spec_params_t spec,
                             const coat_params_t coat, const transmission_params_t trans,
                             const float metallic, const float transmission, const float N_dot_L,
                             const bool use_mis, const float regularize_alpha,
                             inout shadow_ray_t sh_r) {
    const vec3 I = vec3(ray.d[0], ray.d[1], ray.d[2]);

    vec3 lcol = vec3(0.0);
    float bsdf_pdf = 0.0;

    vec3 H;
    [[flatten]] if (N_dot_L > 0.0) {
        H = normalize(ls.L - I);
    } else {
        H = normalize(ls.L - I * trans.eta);
    }

    const vec3 view_dir_ts = tangent_from_world(surf.T, surf.B, surf.N, -I);
    const vec3 light_dir_ts = tangent_from_world(surf.T, surf.B, surf.N, ls.L);
    const vec3 sampled_normal_ts = tangent_from_world(surf.T, surf.B, surf.N, H);

    [[dont_flatten]] if (lobe_weights.diffuse > 0.0 && N_dot_L > 0.0 && (ls.ray_flags & RAY_TYPE_DIFFUSE_BIT) != 0) {
        vec4 diff_col = Evaluate_OrenDiffuse_BSDF(-I, surf.N, ls.L, diff.roughness, diff.base_color);
        bsdf_pdf += lobe_weights.diffuse * diff_col[3];

        const float FH_sampled =
            (fresnel_dielectric_cos(dot(view_dir_ts, sampled_normal_ts), spec.fresnel_ior) - spec.F0) /
            (1.0 - spec.F0);
        const vec3 spec_col_sampled = mix(spec.tmp_col, vec3(1.0), FH_sampled);
        const vec3 diff_spec_atten_sampled = clamp(vec3(1.0) - spec_col_sampled, vec3(0.0), vec3(1.0));

        diff_col.rgb *= (1.0 - metallic) * (1.0 - transmission) * diff_spec_atten_sampled;

        lcol += ls.col * diff_col.rgb / ls.pdf;
    }

    [[dont_flatten]] if (lobe_weights.sheen > 0.0 && N_dot_L > 0.0 && (ls.ray_flags & RAY_TYPE_DIFFUSE_BIT) != 0) {
        vec4 sheen_col = Evaluate_PrincipledSheen_BSDF(-I, surf.N, ls.L, diff.sheen_roughness);
        bsdf_pdf += lobe_weights.sheen * sheen_col[3];
        sheen_col.rgb *= diff.sheen_color;

        lcol += ls.col * sheen_col.rgb / ls.pdf;
    }

    const vec2 spec_alpha = calc_alpha(spec.roughness, spec.anisotropy, regularize_alpha);
    [[dont_flatten]] if (lobe_weights.specular > 0.0 && spec_alpha.x * spec_alpha.y >= 1e-7 && N_dot_L > 0.0 && (ls.ray_flags & RAY_TYPE_SPECULAR_BIT) != 0) {
        const vec4 spec_col = Evaluate_GGXSpecular_BSDF(
            view_dir_ts, sampled_normal_ts, light_dir_ts, spec_alpha, spec.fresnel_ior, spec.F0, spec.tmp_col,
            vec3(1.0), spec.metallic, spec.metal_f0, spec.metal_f82_b, true);
        bsdf_pdf += lobe_weights.specular * spec_col[3];
        lcol += ls.col * spec_col.rgb / ls.pdf;
    }

    const vec2 coat_alpha = calc_alpha(coat.roughness, 0.0, regularize_alpha);
    [[dont_flatten]] if (lobe_weights.clearcoat > 0.0 && coat_alpha.x * coat_alpha.y >= 1e-7 && N_dot_L > 0.0 && (ls.ray_flags & RAY_TYPE_SPECULAR_BIT) != 0) {
        const vec4 coat_col = Evaluate_PrincipledClearcoat_BSDF(
            view_dir_ts, sampled_normal_ts, light_dir_ts, coat_alpha.x, coat.ior, coat.F0);
        bsdf_pdf += lobe_weights.clearcoat * coat_col[3];
        lcol += ls.col * coat_col.rgb * coat.weight / ls.pdf;
    }

    [[dont_flatten]] if (lobe_weights.refraction > 0.0) {
        const vec2 refr_spec_alpha = calc_alpha(spec.roughness, 0.0, regularize_alpha);
        const float trans_fresnel = fresnel_dielectric_cos(dot(view_dir_ts, sampled_normal_ts), 1.0 / trans.eta);
        [[dont_flatten]] if (refr_spec_alpha.x * refr_spec_alpha.y >= 1e-7 && N_dot_L > 0.0 && (ls.ray_flags & RAY_TYPE_SPECULAR_BIT) != 0) {
            const vec4 spec_col = Evaluate_GGXRefractionSpecular_BSDF(
                view_dir_ts, sampled_normal_ts, light_dir_ts, refr_spec_alpha, 1.0 / trans.eta,
                F0_from_IOR(1.0 / trans.eta), vec3(1.0), vec3(1.0), true);
            bsdf_pdf += lobe_weights.refraction * trans_fresnel * spec_col[3];
            lcol += ls.col * spec_col.rgb / ls.pdf;
        }
        [[dont_flatten]] if (refr_spec_alpha.x * refr_spec_alpha.y >= 1e-7 && N_dot_L < 0.0 && (ls.ray_flags & RAY_TYPE_REFR_BIT) != 0) {
            const vec4 refr_col = Evaluate_GGXRefraction_BSDF(
                view_dir_ts, sampled_normal_ts, light_dir_ts, refr_spec_alpha, trans.eta,
                sqrt(diff.base_color), true, true);
            bsdf_pdf += lobe_weights.refraction * (1.0 - trans_fresnel) * refr_col[3];
            lcol += ls.col * refr_col.rgb / ls.pdf;
        }
    }

    float mis_weight = 1.0;
    [[flatten]] if (use_mis && ls.area > 0.0) {
        mis_weight = power_heuristic(ls.pdf, bsdf_pdf);
    }
    lcol *= mis_weight;

    [[dont_flatten]] if (!ls.cast_shadow) {
        // apply light immediately
        return lcol;
    }

    // schedule shadow ray
    vec3 new_o = offset_ray(surf.P, N_dot_L < 0.0 ? -surf.plane_N : surf.plane_N);
    sh_r.o[0] = new_o[0]; sh_r.o[1] = new_o[1]; sh_r.o[2] = new_o[2];
    sh_r.c[0] = lcol[0]; sh_r.c[1] = lcol[1]; sh_r.c[2] = lcol[2];
    sh_r.xy = ray.xy;
    sh_r.depth = ray.depth;

    return vec3(0.0);
}

void Sample_PrincipledNode(const ray_data_t ray, const surface_t surf,
                           const lobe_weights_t lobe_weights, const diff_params_t diff,
                           const spec_params_t spec, const coat_params_t coat,
                           const transmission_params_t trans, const float metallic, const float transmission,
                           const vec2 rand, float lobe_rand, const float regularize_alpha,
                           inout ray_data_t new_ray) {
    const vec3 I = vec3(ray.d[0], ray.d[1], ray.d[2]);

    const int diff_depth = get_diff_depth(ray.depth), spec_depth = get_spec_depth(ray.depth),
                           refr_depth = get_refr_depth(ray.depth), transp_depth = get_transp_depth(ray.depth);
    // NOTE: transparency depth is not accounted here
    const int total_depth = diff_depth + spec_depth + refr_depth;

    [[dont_flatten]] if (lobe_rand < lobe_weights.diffuse) {
        //
        // Diffuse lobe
        //
        if (diff_depth < get_diff_depth(g_params.max_ray_depth) && total_depth < g_params.max_total_depth) {
            vec3 V;
            vec4 F = Sample_OrenDiffuse_BSDF(surf.T, surf.B, surf.N, I, diff.roughness, diff.base_color, rand, V);
            const float pdf = F[3] * lobe_weights.diffuse;

            const vec3 view_dir_ts = normalize(tangent_from_world(surf.T, surf.B, surf.N, -I));
            const vec2 spec_alpha = calc_alpha(spec.roughness, spec.anisotropy, regularize_alpha);
            vec3 sampled_normal_ts = vec3(0.0, 0.0, 1.0);
            if (spec_alpha.x * spec_alpha.y >= 1e-7) {
                sampled_normal_ts = SampleGGX_VNDF(view_dir_ts, spec_alpha, rand);
            }
            const float FH_sampled =
                (fresnel_dielectric_cos(dot(view_dir_ts, sampled_normal_ts), spec.fresnel_ior) - spec.F0) /
                (1.0 - spec.F0);
            const vec3 spec_col_sampled = mix(spec.tmp_col, vec3(1.0), FH_sampled);
            const vec3 diff_spec_atten_sampled = clamp(vec3(1.0) - spec_col_sampled, vec3(0.0), vec3(1.0));

            F.rgb *= (1.0 - metallic) * (1.0 - transmission) * diff_spec_atten_sampled;

            new_ray.depth = pack_ray_type(RAY_TYPE_DIFFUSE);
            new_ray.depth |= mask_ray_depth(ray.depth) + pack_ray_depth(1, 0, 0, 0);

            const vec3 new_o = offset_ray(surf.P, surf.plane_N);
            new_ray.o[0] = new_o[0]; new_ray.o[1] = new_o[1]; new_ray.o[2] = new_o[2];
            new_ray.d[0] = V[0]; new_ray.d[1] = V[1]; new_ray.d[2] = V[2];

            new_ray.c[0] = F[0] / pdf;
            new_ray.c[1] = F[1] / pdf;
            new_ray.c[2] = F[2] / pdf;
            new_ray.pdf = pdf;
            new_ray.cone_spread += MAX_CONE_SPREAD_INCREMENT;
        }
    } else [[dont_flatten]] if (lobe_rand < lobe_weights.diffuse + lobe_weights.sheen) {
        //
        // Sheen lobe
        //
        if (diff_depth < get_diff_depth(g_params.max_ray_depth) && total_depth < g_params.max_total_depth) {
            vec3 V;
            vec4 F = Sample_PrincipledSheen_BSDF(surf.T, surf.B, surf.N, I, diff.sheen_roughness, rand, V);
            const float pdf = F[3] * lobe_weights.sheen;

            F.rgb *= diff.sheen_color;

            new_ray.depth = pack_ray_type(RAY_TYPE_DIFFUSE);
            new_ray.depth |= mask_ray_depth(ray.depth) + pack_ray_depth(1, 0, 0, 0);

            const vec3 new_o = offset_ray(surf.P, surf.plane_N);
            new_ray.o[0] = new_o[0]; new_ray.o[1] = new_o[1]; new_ray.o[2] = new_o[2];
            new_ray.d[0] = V[0]; new_ray.d[1] = V[1]; new_ray.d[2] = V[2];

            new_ray.c[0] = F[0] / pdf;
            new_ray.c[1] = F[1] / pdf;
            new_ray.c[2] = F[2] / pdf;
            new_ray.pdf = pdf;
            new_ray.cone_spread += MAX_CONE_SPREAD_INCREMENT;
        }
    } else [[dont_flatten]] if (lobe_rand < lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.specular) {
        //
        // Main specular lobe
        //
        if (spec_depth < get_spec_depth(g_params.max_ray_depth) && total_depth < g_params.max_total_depth) {
            const vec2 alpha = calc_alpha(spec.roughness, spec.anisotropy, regularize_alpha);
            vec3 V;
            vec4 F = Sample_GGXSpecular_BSDF(surf.T, surf.B, surf.N, I, alpha, spec.fresnel_ior, spec.F0,
                                             spec.tmp_col, vec3(1.0), spec.metallic, spec.metal_f0,
                                             spec.metal_f82_b, true, rand, V);
            const float pdf = F[3] * lobe_weights.specular;

            new_ray.depth = pack_ray_type(RAY_TYPE_SPECULAR);
            new_ray.depth |= mask_ray_depth(ray.depth) + pack_ray_depth(0, 1, 0, 0);

            new_ray.c[0] = F[0] / pdf;
            new_ray.c[1] = F[1] / pdf;
            new_ray.c[2] = F[2] / pdf;
            new_ray.pdf = pdf;

            const vec3 new_o = offset_ray(surf.P, surf.plane_N);
            new_ray.o[0] = new_o[0]; new_ray.o[1] = new_o[1]; new_ray.o[2] = new_o[2];
            new_ray.d[0] = V [0]; new_ray.d[1] = V[1]; new_ray.d[2] = V[2];
            new_ray.cone_spread += MAX_CONE_SPREAD_INCREMENT * min(alpha.x, alpha.y);
        }
    } else [[dont_flatten]] if (lobe_rand < lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.specular + lobe_weights.clearcoat) {
        //
        // Clearcoat lobe (secondary specular)
        //
        if (spec_depth < get_spec_depth(g_params.max_ray_depth) && total_depth < g_params.max_total_depth) {
            const float alpha = calc_alpha(coat.roughness, 0.0, regularize_alpha).x;
            vec3 V;
            vec4 F = Sample_PrincipledClearcoat_BSDF(surf.T, surf.B, surf.N, I, alpha,
                                                     coat.ior, coat.F0, rand, V);
            const float pdf = F[3] * lobe_weights.clearcoat;

            new_ray.depth = pack_ray_type(RAY_TYPE_SPECULAR);
            new_ray.depth |= mask_ray_depth(ray.depth) + pack_ray_depth(0, 1, 0, 0);

            new_ray.c[0] = coat.weight * F[0] / pdf;
            new_ray.c[1] = coat.weight * F[1] / pdf;
            new_ray.c[2] = coat.weight * F[2] / pdf;
            new_ray.pdf = pdf;

            const vec3 new_o = offset_ray(surf.P, surf.plane_N);
            new_ray.o[0] = new_o[0]; new_ray.o[1] = new_o[1]; new_ray.o[2] = new_o[2];
            new_ray.d[0] = V[0]; new_ray.d[1] = V[1]; new_ray.d[2] = V[2];
            new_ray.cone_spread += MAX_CONE_SPREAD_INCREMENT * alpha;
        }
    } else /*if (lobe_rand < lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.specular + lobe_weights.clearcoat + lobe_weights.refraction)*/ {
        //
        // Refraction/reflection lobes
        //
        const float alpha = calc_alpha(spec.roughness, 0.0, regularize_alpha).x;

        const vec3 view_dir_ts = normalize(tangent_from_world(surf.T, surf.B, surf.N, -I));
        vec3 sampled_normal_ts = vec3(0.0, 0.0, 1.0);
        if (sqr(alpha) >= 1e-7) {
            sampled_normal_ts = SampleGGX_VNDF(view_dir_ts, vec2(alpha), rand);
        }
        const float trans_fresnel = fresnel_dielectric_cos(dot(view_dir_ts, sampled_normal_ts), 1.0 / trans.eta);

        lobe_rand -= lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.specular + lobe_weights.clearcoat;
        lobe_rand /= lobe_weights.refraction;
        [[dont_flatten]] if (((lobe_rand >= trans_fresnel && refr_depth < get_refr_depth(g_params.max_ray_depth)) ||
                                (lobe_rand < trans_fresnel && spec_depth < get_spec_depth(g_params.max_ray_depth))) &&
                                total_depth < g_params.max_total_depth) {
            vec4 F;
            vec3 V;
            [[dont_flatten]] if (lobe_rand < trans_fresnel) {
                F = Sample_GGXRefractionSpecular_BSDF(surf.T, surf.B, surf.N, I, vec2(alpha), 1.0 / trans.eta,
                                                      F0_from_IOR(1.0 / trans.eta), vec3(1.0), vec3(1.0), true, rand, V);
                F[3] *= trans_fresnel;

                new_ray.depth = pack_ray_type(RAY_TYPE_SPECULAR);
                new_ray.depth |= mask_ray_depth(ray.depth) + pack_ray_depth(0, 1, 0, 0);

                const vec3 new_o = offset_ray(surf.P, surf.plane_N);
                new_ray.o[0] = new_o[0]; new_ray.o[1] = new_o[1]; new_ray.o[2] = new_o[2];
                new_ray.cone_spread += MAX_CONE_SPREAD_INCREMENT * alpha;
            } else {
                vec4 _V;
                F = Sample_GGXRefraction_BSDF(surf.T, surf.B, surf.N, I, vec2(alpha),
                                              trans.eta, sqrt(diff.base_color), true, true, rand, _V);
                V = _V.xyz;
                F[3] *= (1.0 - trans_fresnel);

                new_ray.depth = pack_ray_type(RAY_TYPE_REFR);
                new_ray.depth |= mask_ray_depth(ray.depth) + pack_ray_depth(0, 0, 1, 0);

                const vec3 new_o = offset_ray(surf.P, -surf.plane_N);
                new_ray.o[0] = new_o[0]; new_ray.o[1] = new_o[1]; new_ray.o[2] = new_o[2];
                new_ray.cone_spread += MAX_CONE_SPREAD_INCREMENT * alpha;

                if (!trans.backfacing) {
                    // Entering the surface, push new value
                    push_ior_stack(new_ray.ior, spec.ior);
                } else {
                    // Exiting the surface, pop the last ior value
                    pop_ior_stack(new_ray.ior, 1.0);
                }
            }

            const float pdf = F[3] * lobe_weights.refraction;

            new_ray.c[0] = F[0] / pdf;
            new_ray.c[1] = F[1] / pdf;
            new_ray.c[2] = F[2] / pdf;
            new_ray.pdf = pdf;

            new_ray.d[0] = V[0]; new_ray.d[1] = V[1]; new_ray.d[2] = V[2];
        }
    }
}

// BUCKET variants: the key pass routed the resolved material type (Mix chains included), so the
// arm chain folds to the single arm of the bucket. No Mix (4) variant; deferred sky (7) compiles
// for the primary image pass only, where the zero store is the base shade_sky adds the sky onto.
#if !defined(BUCKET)
#error "shade.comp.glsl only compiles as a -DBUCKET permutation"
#elif BUCKET <= 6
#define BUCKET_KIND 1 // material bucket: the arm chain folds
#elif BUCKET == 8
#define BUCKET_KIND 2 // area light: the light body is the whole function
#elif BUCKET == 10
#define BUCKET_KIND 3 // simple sky: the inline env body is the whole function
#elif BUCKET == 9 && (CACHE_UPDATE || PRIMARY)
#define BUCKET_KIND 4 // zero body: still stored (Update deposits it; the image pass needs a clean base)
#elif BUCKET == 7 && PRIMARY && !CACHE_UPDATE
#define BUCKET_KIND 4 // zero body: shade_sky (Primary) adds the deferred sky radiance on top of it
#else
#error "no shade variant for BUCKET=4, for deferred sky outside the primary image pass, or for void in a secondary image pass"
#endif


vec3 ShadeSurface(const int ray_slot, const hit_data_t inter, const ray_data_t ray, inout vec3 out_base_color,
                  inout vec3 out_normals, inout float out_feature_w) {
    const vec3 ro = vec3(ray.o[0], ray.o[1], ray.o[2]);
    const vec3 rd = vec3(ray.d[0], ray.d[1], ray.d[2]);

    const int diff_depth = get_diff_depth(ray.depth), spec_depth = get_spec_depth(ray.depth),
                           refr_depth = get_refr_depth(ray.depth), transp_depth = get_transp_depth(ray.depth);
    // NOTE: transparency depth is not accounted here
    const int total_depth = diff_depth + spec_depth + refr_depth;

    const uint px_hash = hash(ray.xy);
    const uint rand_hash = hash_combine(px_hash, g_params.rand_seed);

    const uint rand_dim = RAND_DIM_BASE_COUNT + (total_depth + transp_depth) * RAND_DIM_BOUNCE_COUNT;

    const vec2 tex_rand = get_scrambled_2d_rand(rand_dim + RAND_DIM_TEX, rand_hash, g_params.iteration - 1);

#if BUCKET_KIND == 4
    // zero contribution (void hit, or deferred sky whose radiance shade_sky adds later): main()
    // still stores, so the sample base is clean and the feature temps get their zero-store.
    return vec3(0.0);
#elif BUCKET_KIND == 3
    // key-routed simple-sky lane: the inline env body is the whole function, like the CPU
    // ShadeSkySimpleSample body
#if USE_HIERARCHICAL_NEE
    const float sky_pdf_factor = (total_depth < g_params.max_total_depth) ? (1.0 / inter.u) : -1.0;
#else
    const float sky_pdf_factor = (total_depth < g_params.max_total_depth) ? float(g_params.li_count) : -1.0;
#endif

    vec3 sky_col = Evaluate_EnvColor(ray, sky_pdf_factor, tex_rand);
#if !CACHE_UPDATE
    sky_col *= vec3(ray.c[0], ray.c[1], ray.c[2]);
#endif

    const float sky_sum = sky_col.r + sky_col.g + sky_col.b;
    if (sky_sum > g_params.limit_direct) {
        sky_col *= (g_params.limit_direct / sky_sum);
    }

    return sky_col;
#elif BUCKET_KIND == 2
    // key-routed area-light lane: the light eval is the whole function, like the CPU
    // ShadeAreaLightSample body
    vec3 light_col = Evaluate_LightColor(ray, inter, tex_rand);
#if !CACHE_UPDATE
    light_col *= vec3(ray.c[0], ray.c[1], ray.c[2]);
#endif

    const float light_sum = light_col.r + light_col.g + light_col.b;
    if (light_sum > g_params.limit_direct) {
        light_col *= (g_params.limit_direct / light_sum);
    }

    return light_col;
#else
    // material bucket: the key routed every miss / area-light / void lane to its own bucket
    // (verified by RAY_BUCKET_VERIFY), so this body only ever sees a surface hit
    const vec3 I = rd;

    surface_t surf;
    surf.P = ro + inter.t * rd;

    const bool is_backfacing = (inter.prim_index < 0);
    const uint tri_index = is_backfacing ? -inter.prim_index - 1 : inter.prim_index;

    // the key resolved front/back and the mix chain; broadcast first so the compiler scalarizes the
    // record load and every texture handle derived from it (the padded cell gives one key per group)
    material_t mat = g_materials[g_bucket_keys[subgroupBroadcastFirst(ray_slot)] & MATERIAL_INDEX_BITS];

    const mesh_instance_t mi = g_mesh_instances[inter.obj_index];

    const vertex_t v1 = g_vertices[g_vtx_indices[tri_index * 3 + 0]];
    const vertex_t v2 = g_vertices[g_vtx_indices[tri_index * 3 + 1]];
    const vertex_t v3 = g_vertices[g_vtx_indices[tri_index * 3 + 2]];

    const vec3 p1 = vec3(v1.p[0], v1.p[1], v1.p[2]);
    const vec3 p2 = vec3(v2.p[0], v2.p[1], v2.p[2]);
    const vec3 p3 = vec3(v3.p[0], v3.p[1], v3.p[2]);

    const float w = 1.0 - inter.u - inter.v;
    surf.N = normalize(vec3(v1.n[0], v1.n[1], v1.n[2]) * w +
                       vec3(v2.n[0], v2.n[1], v2.n[2]) * inter.u +
                       vec3(v3.n[0], v3.n[1], v3.n[2]) * inter.v);
    surf.uvs = vec2(v1.t[0], v1.t[1]) * w +
               vec2(v2.t[0], v2.t[1]) * inter.u +
               vec2(v3.t[0], v3.t[1]) * inter.v;

    float pa;
    surf.plane_N = normalize_len(cross(vec3(p2 - p1), vec3(p3 - p1)), pa);

    surf.B = vec3(v1.b[0], v1.b[1], v1.b[2]) * w +
             vec3(v2.b[0], v2.b[1], v2.b[2]) * inter.u +
             vec3(v3.b[0], v3.b[1], v3.b[2]) * inter.v;
    surf.T = cross(surf.B, surf.N);

    if (is_backfacing) {
        // the key already routed void lanes and resolved the back material
        surf.plane_N = -surf.plane_N;
        surf.N = -surf.N;
        surf.B = -surf.B;
        surf.T = -surf.T;
    }

    surf.plane_N = TransformNormal(surf.plane_N, mi.inv_xform);
    surf.N = TransformNormal(surf.N, mi.inv_xform);
    surf.B = TransformNormal(surf.B, mi.inv_xform);
    surf.T = TransformNormal(surf.T, mi.inv_xform);

    // normalize vectors (scaling might have been applied)
    surf.plane_N = normalize(surf.plane_N);
    surf.N = normalize(surf.N);
    surf.B = normalize(surf.B);
    surf.T = normalize(surf.T);

    const float ta = abs((v2.t[0] - v1.t[0]) * (v3.t[1] - v1.t[1]) -
                         (v3.t[0] - v1.t[0]) * (v2.t[1] - v1.t[1]));

    const float cone_width = ray.cone_width + ray.cone_spread * inter.t;

    float lambda = 0.5 * log2(ta / pa);
    lambda += log2(cone_width);
    // lambda += 0.5 * fast_log2(tex_res.x * tex_res.y);
    // lambda -= fast_log2(std::abs(dot(I, plane_N)));

    const float ext_ior = peek_ior_stack(ray.ior, is_backfacing, 1.0 /* default_value */);

    vec3 col = vec3(0.0);

    const vec2 mix_term_rand = get_scrambled_2d_rand(rand_dim + RAND_DIM_BSDF_PICK, rand_hash, g_params.iteration - 1);
    // the key pass ran the mix-chain walk and wrote the resolved selection weight
    float mix_weight = g_mix_weights[ray_slot];

    // apply normal map
    [[dont_flatten]] if (mat.textures[NORMALS_TEXTURE] != 0xffffffff) {
        vec3 normals = vec3(SampleBilinear_Uniform(mat.textures[NORMALS_TEXTURE], surf.uvs, 0, tex_rand).xy, 1.0);
        normals = normals * 2.0 - 1.0;
        // only the RECONSTRUCT_Z flag is mode-specific: bindless packs it in the index, atlas in the record
#if BINDLESS
        const bool reconstruct_z = (mat.textures[NORMALS_TEXTURE] & TEX_RECONSTRUCT_Z_BIT) != 0;
#else
        const bool reconstruct_z = (g_textures[mat.textures[NORMALS_TEXTURE]].size & ATLAS_TEX_RECONSTRUCT_Z_BIT) != 0;
#endif
        if (reconstruct_z) {
            normals.z = sqrt(1.0 - dot(normals.xy, normals.xy));
        }
        vec3 in_normal = surf.N;
        surf.N = normalize(normals[0] * surf.T + normals[2] * surf.N + normals[1] * surf.B);
        if ((mat.normal_map_strength_unorm & 0xffff) != 0xffff) {
            surf.N = normalize(in_normal + (surf.N - in_normal) * unpack_unorm_16(mat.normal_map_strength_unorm & 0xffff));
        }
        surf.N = ensure_valid_reflection(surf.plane_N, -I, surf.N);
    }

#if 0
    //create_tbn_matrix(N, _tangent_from_world);
#else
    // Find radial tangent in local space
    const vec3 P_ls = p1 * w + p2 * inter.u + p3 * inter.v;
    // rotate around Y axis by 90 degrees in 2d
    vec3 tangent = vec3(-P_ls[2], 0.0, P_ls[0]);
    tangent = TransformNormal(tangent, mi.inv_xform);
    if (length2(cross(tangent, surf.N)) == 0.0) {
        tangent = TransformNormal(P_ls, mi.inv_xform);
    }
    if (mat.tangent_rotation_or_strength != 0.0) {
        tangent = rotate_around_axis(tangent, surf.N, mat.tangent_rotation_or_strength);
    }

    surf.B = normalize(cross(tangent, surf.N));
    surf.T = cross(surf.N, surf.B);
#endif

#if CACHE_QUERY
    if (BUCKET != EmissiveNode) {
        cache_grid_params_t params;
        params.cam_pos_curr = g_params.cam_pos_and_exposure.xyz;
        params.log_base = RAD_CACHE_GRID_LOGARITHM_BASE;
        params.scale = RAD_CACHE_GRID_SCALE;
        params.exposure = g_params.cam_pos_and_exposure.w;

        const vec2 cache_rand = get_scrambled_2d_rand(rand_dim + RAND_DIM_CACHE, rand_hash, g_params.iteration - 1);

        const uint grid_level = calc_grid_level(surf.P, params);
        const float voxel_size = calc_voxel_size(grid_level, params);

        bool use_cache = cone_width > mix(1.0, 1.5, cache_rand.x) * voxel_size;
        use_cache = use_cache && (inter.t > mix(1.0, 2.0, cache_rand.y) * voxel_size);
        if (use_cache) {
            const uint cache_entry = find_entry(surf.P, surf.plane_N, params);
            if (cache_entry != HASH_GRID_INVALID_CACHE_ENTRY) {
                const uvec4 voxel = g_cache_voxels[cache_entry];
                const cache_voxel_t unpacked = unpack_voxel_data(voxel);
                if (unpacked.sample_count > RAD_CACHE_SAMPLE_COUNT_THRESHOLD) {
                    vec3 color = unpacked.radiance;
                    color /= params.exposure;
                    color *= vec3(ray.c[0] * mix_weight, ray.c[1] * mix_weight, ray.c[2] * mix_weight);
                    return color;
                }
            }
        }
    }
#endif

#if USE_NEE
    light_sample_t ls;
    ls.col = ls.L = vec3(0.0);
    ls.area = ls.pdf = 0.0;
    ls.dist_mul = 1.0;
    if (/*pi.should_add_direct_light() &&*/ g_params.li_count != 0 && BUCKET != EmissiveNode) {
        const float rand_pick_light = get_scrambled_2d_rand(rand_dim + RAND_DIM_LIGHT_PICK, rand_hash, g_params.iteration - 1).x;
        const vec2 rand_light_uv = get_scrambled_2d_rand(rand_dim + RAND_DIM_LIGHT, rand_hash, g_params.iteration - 1);

        // refractive/Principled-transmissive events legitimately sample behind-surface lights; weight/cull off there
        const vec3 pick_N = (BUCKET == RefractiveNode || (BUCKET == PrincipledNode && (mat.metallic_and_transmission >> 16u) != 0u))
                                ? vec3(0.0)
                                : surf.N;
        SampleLightSource(surf.P, surf.T, surf.B, surf.N, pick_N, rand_pick_light, rand_light_uv, tex_rand, ls);
    }
    const float N_dot_L = dot(surf.N, ls.L);
#endif

    vec3 base_color = vec3(mat.base_color[0], mat.base_color[1], mat.base_color[2]);
    [[dont_flatten]] if (mat.textures[BASE_TEXTURE] != 0xffffffff) {
        const float base_lod = get_texture_lod(texSize(mat.textures[BASE_TEXTURE]), lambda);
        base_color *= SampleBilinear_Uniform(mat.textures[BASE_TEXTURE], surf.uvs, int(base_lod), tex_rand, true /* YCoCg */, true /* SRGB */).rgb;
    }

    out_base_color = base_color;
#if !CACHE_UPDATE
    out_normals = surf.N;
#else
    out_normals = surf.plane_N;
#endif

    vec3 tint_color = vec3(0.0);

    const float base_color_lum = lum(base_color);
    [[flatten]] if (base_color_lum > 0.0) {
        tint_color = base_color / base_color_lum;
    }

    float roughness = unpack_unorm_16(mat.roughness_and_anisotropic & 0xffff);
    [[dont_flatten]] if (mat.textures[ROUGH_TEXTURE] != 0xffffffff) {
        const float roughness_lod = get_texture_lod(texSize(mat.textures[ROUGH_TEXTURE]), lambda);
        roughness *= SampleBilinear_Uniform(mat.textures[ROUGH_TEXTURE], surf.uvs, int(roughness_lod), tex_rand, false /* YCoCg */, true /* SRGB */).r;
    }
#if CACHE_UPDATE
    roughness = max(roughness, RAD_CACHE_MIN_ROUGHNESS);
#endif

    const vec2 rand_bsdf_uv = get_scrambled_2d_rand(rand_dim + RAND_DIM_BSDF, rand_hash, g_params.iteration - 1);

    ray_data_t new_ray;
    new_ray.c[0] = new_ray.c[1] = new_ray.c[2] = 0.0;
    new_ray.fw[0] = new_ray.fw[1] = new_ray.fw[2] = 0.0;
    [[unroll]] for (int i = 0; i < 4; ++i) {
        new_ray.ior[i] = ray.ior[i];
    }
    new_ray.cone_width = cone_width;
    new_ray.cone_spread = ray.cone_spread;
    new_ray.xy = ray.xy;
    new_ray.pdf = 0.0;

    shadow_ray_t sh_r;
    sh_r.c[0] = sh_r.c[1] = sh_r.c[2] = 0.0;
    sh_r.depth = ray.depth;
    sh_r.xy = ray.xy;

    ///

    const float regularize_alpha = (get_diff_depth(ray.depth) > 0) ? g_params.regularize_alpha : 0.0;

    // guide-feature blend state, mirrors Ref::ShadeSurface continuous blend:
    // default is a fully-diffuse hit deferring base_color
    float feature_w = 1.0;
    vec3 feat_defer_col = base_color;

    [[dont_flatten]] if (BUCKET == DiffuseNode) {
#if USE_NEE
        [[dont_flatten]] if (ls.pdf > 0.0 && (ls.ray_flags & RAY_TYPE_DIFFUSE_BIT) != 0 && N_dot_L > 0.0) {
            col += Evaluate_DiffuseNode(ls, ray, surf, base_color, roughness,
                                        (total_depth < g_params.max_total_depth), sh_r);
        }
#endif
        [[dont_flatten]] if (diff_depth < get_diff_depth(g_params.max_ray_depth) && total_depth < g_params.max_total_depth) {
            Sample_DiffuseNode(ray, surf, base_color, roughness, rand_bsdf_uv, new_ray);
        }
    } else [[dont_flatten]] if (BUCKET == GlossyNode) {
        // single specular closure: write-vs-defer blend from its diffuse share alone
        feature_w = smoothstep(0.0, 0.5, smoothstep(0.0, 0.15, roughness * roughness));
#if USE_NEE
        [[dont_flatten]] if (ls.pdf > 0.0 && (ls.ray_flags & RAY_TYPE_SPECULAR_BIT) != 0 && N_dot_L > 0.0) {
            col += Evaluate_GlossyNode(ls, ray, surf, base_color, roughness, regularize_alpha,
                                       (total_depth < g_params.max_total_depth), sh_r);
        }
#endif
        [[dont_flatten]] if (spec_depth < get_spec_depth(g_params.max_ray_depth) && total_depth < g_params.max_total_depth) {
            Sample_GlossyNode(ray, surf, base_color, roughness, regularize_alpha, rand_bsdf_uv, new_ray);
        }
    } else [[dont_flatten]] if (BUCKET == RefractiveNode) {
        feature_w = smoothstep(0.0, 0.5, smoothstep(0.0, 0.15, roughness * roughness));
#if USE_NEE
        [[dont_flatten]] if (ls.pdf > 0.0 && (ls.ray_flags & RAY_TYPE_REFR_BIT) != 0 && N_dot_L < 0.0) {
            const float eta = is_backfacing ? (mat.ior / ext_ior) : (ext_ior / mat.ior);
            col += Evaluate_RefractiveNode(ls, ray, surf, base_color, roughness, regularize_alpha, eta,
                                           (total_depth < g_params.max_total_depth), sh_r);
        }
#endif
        [[dont_flatten]] if (refr_depth < get_refr_depth(g_params.max_ray_depth) && total_depth < g_params.max_total_depth) {
            Sample_RefractiveNode(ray, surf, base_color, roughness, regularize_alpha, is_backfacing, mat.ior, ext_ior, rand_bsdf_uv,
                                  new_ray);
        }
    } else [[dont_flatten]] if (BUCKET == EmissiveNode) {
        float mis_weight = 1.0;
#if USE_NEE && !PRIMARY
        [[dont_flatten]] if ((mat.flags & MAT_FLAG_IMP_SAMPLE) != 0) {
#if USE_HIERARCHICAL_NEE
            // TODO: maybe this can be done more efficiently
            const float pdf_factor = EvalTriLightFactor(surf.P, tri_index);
#else
            const float pdf_factor = float(g_params.li_count);
#endif

            const vec3 p1 = vec3(v1.p[0], v1.p[1], v1.p[2]),
                       p2 = vec3(v2.p[0], v2.p[1], v2.p[2]),
                       p3 = vec3(v3.p[0], v3.p[1], v3.p[2]);

            float light_forward_len;
            vec3 light_forward = normalize_len((mi.xform * vec4(cross(p2 - p1, p3 - p1), 0.0)).xyz, light_forward_len);
            const float tri_area = 0.5 * light_forward_len;

            const float cos_theta = abs(dot(I, light_forward)); // abs for doublesided light
            if (cos_theta > 0.0) {
                float light_pdf;
#if USE_SPHERICAL_AREA_LIGHT_SAMPLING
                const vec3 P = (mi.inv_xform * vec4(ro, 1.0)).xyz;

                vec3 _unused;
                light_pdf = SampleSphericalTriangle(P, p1, p2, p3, vec2(0.0), _unused) / pdf_factor;
                if (light_pdf == 0.0)
#endif // USE_SPHERICAL_AREA_LIGHT_SAMPLING
                {
                    light_pdf = (inter.t * inter.t) / (tri_area * cos_theta * pdf_factor);
                }
                const float bsdf_pdf = ray.pdf;

                mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            }
        }
#endif
        col += mis_weight * mat.tangent_rotation_or_strength * base_color;
    } else [[dont_flatten]] if (BUCKET == PrincipledNode) {
        float metallic = unpack_unorm_16(mat.metallic_and_transmission & 0xffff);
        [[dont_flatten]] if (mat.textures[METALLIC_TEXTURE] != 0xffffffff) {
            const float metallic_lod = get_texture_lod(texSize(mat.textures[METALLIC_TEXTURE]), lambda);
            metallic *= SampleBilinear_Uniform(mat.textures[METALLIC_TEXTURE], surf.uvs, int(metallic_lod), tex_rand).r;
        }

        float ior_level = unpack_unorm_16(mat.ior_level_and_specular_tint0 & 0xffff);
        [[dont_flatten]] if (mat.textures[IOR_LEVEL_TEXTURE] != 0xffffffff) {
            const uint ior_level_tex = mat.textures[IOR_LEVEL_TEXTURE];
            const float ior_level_lod = get_texture_lod(texSize(ior_level_tex), lambda);
            vec4 ior_level_color = SampleBilinear_Uniform(ior_level_tex, surf.uvs, int(ior_level_lod), tex_rand);
            [[flatten]] if ((ior_level_tex & TEX_SRGB_BIT) != 0) {
                ior_level_color.rgb = srgb_to_linear(ior_level_color.rgb);
            }
            ior_level *= ior_level_color.r;
        }

        const float diffuse_roughness = unpack_unorm_16(mat.diffuse_and_sheen & 0xffff);
        const float sheen_roughness = unpack_unorm_16(mat.sheen_roughness_and_sheen_tint0 & 0xffff);
        const vec3 specular_tint = vec3(unpack_unorm_16((mat.ior_level_and_specular_tint0 >> 16) & 0xffff),
                                        unpack_unorm_16(mat.specular_tint12 & 0xffff),
                                        unpack_unorm_16((mat.specular_tint12 >> 16) & 0xffff));
        const float transmission = unpack_unorm_16((mat.metallic_and_transmission >> 16) & 0xffff);
        const float coat_weight = unpack_unorm_16(mat.coat_weight_and_coat_roughness & 0xffff);
        const float coat_roughness = unpack_unorm_16((mat.coat_weight_and_coat_roughness >> 16) & 0xffff);
        const float sheen = unpack_unorm_16((mat.diffuse_and_sheen >> 16) & 0xffff);
        const vec3 sheen_tint = vec3(unpack_unorm_16((mat.sheen_roughness_and_sheen_tint0 >> 16) & 0xffff),
                                     unpack_unorm_16(mat.sheen_tint12 & 0xffff),
                                     unpack_unorm_16((mat.sheen_tint12 >> 16) & 0xffff));

        diff_params_t diff;
        diff.base_color = base_color;
        diff.sheen_color = sheen * sheen_tint;
        diff.roughness = diffuse_roughness;
        diff.sheen_roughness = sheen_roughness;

        spec_params_t spec;
        const float base_F0 = fresnel_dielectric_cos(1.0, mat.ior);
        spec.F0 = clamp(2.0 * ior_level * base_F0, 0.0, 0.9999);
        const float sqrt_F0 = sqrt(spec.F0);
        spec.fresnel_ior = (1.0 + sqrt_F0) / (1.0 - sqrt_F0);
        spec.tmp_col = mix(spec.F0 * specular_tint, base_color, metallic);
        spec.roughness = roughness;
        spec.ior = mat.ior;
        spec.anisotropy = unpack_unorm_16((mat.roughness_and_anisotropic >> 16) & 0xffff);
        spec.metallic = metallic;
        spec.metal_f0 = base_color;
        spec.metal_f82_b = fresnel_f82tint_B(spec.metal_f0, specular_tint);

        coat_params_t coat;
        coat.weight = coat_weight;
        coat.roughness = coat_roughness;
        coat.ior = mat.coat_ior;
        coat.F0 = fresnel_dielectric_cos(1.0, mat.coat_ior);

        transmission_params_t trans;
        trans.eta = is_backfacing ? (mat.ior / ext_ior) : (ext_ior / mat.ior);
        trans.backfacing = is_backfacing;

        // Approximation of FH (using shading normal)
        const float FN = (fresnel_dielectric_cos(dot(I, surf.N), spec.fresnel_ior) - spec.F0) / (1.0 - spec.F0);

        const vec3 approx_spec_col = mix(spec.tmp_col, vec3(1.0), FN);
        const float spec_color_lum = lum(approx_spec_col);
        // matches Cycles' sheen closure sample_weight = average(sheen_weight * sheen_tint)
        const float sheen_lum = lum(diff.sheen_color);

        lobe_weights_t lobe_weights =
            get_lobe_weights(base_color_lum, sheen_lum, spec_color_lum, ior_level, metallic, transmission, coat_weight);

        // guide-feature blend: closure diffuse shares via smooth GGX alpha (calc_alpha gives
        // alpha_x*alpha_y = roughness^4, so geometric mean alpha = roughness^2, anisotropy-free)
        const float spec_ss = smoothstep(0.0, 0.15, roughness * roughness);
        const float coat_ss = smoothstep(0.0, 0.15, coat_roughness * coat_roughness);
        const float share = lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.clearcoat * coat_ss +
                            (lobe_weights.specular + lobe_weights.refraction) * spec_ss;
        feature_w = smoothstep(0.0, 0.5, share);
        // Deferral albedo = estimated closure albedo: hemispherical Fresnel for
        // dielectrics, full tint once transmission closes the energy loop (F+T=1)
        feat_defer_col = mix(mix(spec.F0, 1.0, FN) * specular_tint, base_color, metallic);
        feat_defer_col = mix(feat_defer_col, base_color, transmission);

#if USE_NEE
        [[dont_flatten]] if (ls.pdf > 0.0) {
            col += Evaluate_PrincipledNode(ls, ray, surf, lobe_weights, diff, spec, coat, trans, metallic, transmission, N_dot_L,
                                           (total_depth < g_params.max_total_depth), regularize_alpha, sh_r);
        }
#endif
        Sample_PrincipledNode(ray, surf, lobe_weights, diff, spec, coat, trans, metallic, transmission, rand_bsdf_uv,
                              mix_term_rand.x, regularize_alpha, new_ray);
    }

    // guide-feature aux outputs (mirror Ref::ShadeSurface): the hit writes feature_w of its
    // (chain-tinted) albedo and weighted normal; deferred part rides the ray.fw chain
    [[unroll]] for (int i = 0; i < 3; ++i) {
        out_base_color[i] = base_color[i] * ray.fw[i];
#if !CACHE_UPDATE
        const float n_scale = feature_w * (ray.fw[0] + ray.fw[1] + ray.fw[2]) * (1.0 / 3.0);
        out_normals[i] = surf.N[i] * n_scale;
#endif
    }
    out_feature_w = feature_w;

    // the deferred (1-feature_w) specular-ish albedo continues the feature chain on the next
    // bounce; refracted chains carry absorption tint
    [[flatten]] if (new_ray.pdf > 0.0) {
        const vec3 feat = get_ray_type(new_ray.depth) == RAY_TYPE_REFR ? base_color : feat_defer_col;
        const float defer_w = 1.0 - feature_w;
        [[unroll]] for (int i = 0; i < 3; ++i) {
            new_ray.fw[i] = ray.fw[i] * feat[i] * defer_w;
        }
    }

#if USE_PATH_TERMINATION
    const bool can_terminate_path = total_depth > g_params.min_total_depth;
#else
    const bool can_terminate_path = false;
#endif

#if !CACHE_UPDATE
    new_ray.c[0] *= ray.c[0] * mix_weight; new_ray.c[1] *= ray.c[1] * mix_weight; new_ray.c[2] *= ray.c[2] * mix_weight;
#endif
    const float lum = max(new_ray.c[0], max(new_ray.c[1], new_ray.c[2]));
    const float p = mix_term_rand.y;
    const float q = can_terminate_path ? max(0.05, 1.0 - lum) : 0.0;
    [[dont_flatten]] if (p >= q && lum > 0.0 && new_ray.pdf > 0.0) {
        new_ray.pdf = min(new_ray.pdf, 1e6f);
        new_ray.c[0] /= (1.0 - q);
        new_ray.c[1] /= (1.0 - q);
        new_ray.c[2] /= (1.0 - q);
        const uint index = atomicAdd(g_inout_counters[0], 1);
        g_out_rays[index] = new_ray;
    }

#if USE_NEE
    #if !CACHE_UPDATE
        sh_r.c[0] *= ray.c[0] * mix_weight; sh_r.c[1] *= ray.c[1] * mix_weight; sh_r.c[2] *= ray.c[2] * mix_weight;
    #endif
    const float sh_lum = max(sh_r.c[0], max(sh_r.c[1], sh_r.c[2]));
    [[dont_flatten]] if (sh_lum > 0.0) {
        // actual ray direction accouning for bias from both ends
        float sh_dist;
        const vec3 to_light = normalize_len(ls.lp - vec3(sh_r.o[0], sh_r.o[1], sh_r.o[2]), sh_dist);
        sh_dist *= ls.dist_mul;
        if (ls.from_env) {
            // NOTE: hacky way to identify env ray
            sh_dist = -sh_dist;
        }
        sh_r.d[0] = to_light[0]; sh_r.d[1] = to_light[1]; sh_r.d[2] = to_light[2];
        sh_r.dist = sh_dist;
        const uint index = atomicAdd(g_inout_counters[2], 1);
        g_out_sh_rays[index] = sh_r;
    }
#endif

#if !CACHE_UPDATE
    col *= vec3(ray.c[0] * mix_weight, ray.c[1] * mix_weight, ray.c[2] * mix_weight);
#else
    // the cache store excludes throughput, so it keeps the chain selection weight explicitly
    col *= mix_weight;
#endif

    const float sum = col.r + col.g + col.b;
    if (sum > g_params.limit_indirect) {
        col *= (g_params.limit_indirect / sum);
    }

    return col;
#endif // BUCKET_KIND == 2 / 3 bodies above
}

layout (local_size_x = LOCAL_GROUP_SIZE_X, local_size_y = LOCAL_GROUP_SIZE_Y, local_size_z = 1) in;

void main() {
#if !INDIRECT
    if (gl_GlobalInvocationID.x >= g_params.rect.z || gl_GlobalInvocationID.y >= g_params.rect.w) {
        return;
    }

    const int x = int(g_params.rect.x + gl_GlobalInvocationID.x);
    const int y = int(g_params.rect.y + gl_GlobalInvocationID.y);

    const int index = int(gl_GlobalInvocationID.y * g_params.rect.z) + x;
    const int ray_index = index;
#else
    const int wg_index = int(gl_WorkGroupID.x * 64 + gl_LocalInvocationIndex);
    // per-bucket dispatch: the range lives GPU-side in the scan scratch, the bucket id is compiled in
    const int base = int(g_bucket_scratch[BUCKET_SCRATCH_OFFSETS_OFF + BUCKET]);
    const int end = int(g_bucket_scratch[BUCKET_SCRATCH_OFFSETS_OFF + BUCKET + 1]);
    if (base + wg_index >= end) {
        return;
    }
    const int index = int(g_bucket_perm[base + wg_index]);
    // the scan pads each cell range to a whole group; a pad invocation shades nothing
    if (index == int(BUCKET_PAD_SLOT)) {
        return;
    }

#if PRIMARY
    const int ray_index = index;
#else // PRIMARY
    const int ray_index = int(g_sort_ray_indices[index]);
#endif // PRIMARY

    const int x = int((g_rays[ray_index].xy >> 16) & 0xffff);
    const int y = int(g_rays[ray_index].xy & 0xffff);
#endif

    const hit_data_t inter = g_hits[index];
    const ray_data_t ray = g_rays[ray_index];

    vec3 base_color = vec3(0.0), normals = vec3(0.0);
    // -1: no surface shading happened (sky / area light / cache hit early-out)
    float feature_w = -1.0;
    vec3 col = ShadeSurface(index, inter, ray, base_color, normals, feature_w);

#if !PRIMARY && !CACHE_UPDATE
    col += imageLoad(g_out_img, ivec2(x, y)).rgb;
#endif
    imageStore(g_out_img, ivec2(x, y), vec4(col, 1.0));
#if OUTPUT_BASE_COLOR && !CACHE_UPDATE
    // guide features: per-sample chain portions accumulate into the tile temps (primary
    // stores, secondaries add); MixIncremental folds the cross-iteration running mean
    if (feature_w > 0.0) {
        const float norm_factor = max(max(base_color.x, max(base_color.y, base_color.z)), 1.0);
        const vec4 portion = vec4(base_color * feature_w / norm_factor, feature_w);
    #if PRIMARY
        imageStore(g_out_base_color_img, ivec2(x, y), portion);
    #else
        imageStore(g_out_base_color_img, ivec2(x, y), imageLoad(g_out_base_color_img, ivec2(x, y)) + portion);
    #endif
    }
    #if PRIMARY
    else {
        imageStore(g_out_base_color_img, ivec2(x, y), vec4(0.0));
    }
    #endif
#endif
#if OUTPUT_DEPTH_NORMALS && !CACHE_UPDATE
    #if PRIMARY
        vec4 dn_val = vec4(0.0);
        if (feature_w >= 0.0)
            dn_val = vec4(normals, inter.t);
        imageStore(g_out_depth_normals_img, ivec2(x, y), dn_val);
    #else
        if (feature_w > 0.0)
            imageStore(g_out_depth_normals_img, ivec2(x, y),
                       imageLoad(g_out_depth_normals_img, ivec2(x, y)) + vec4(normals, 0.0));
    #endif
#endif
#if CACHE_UPDATE
    imageStore(g_out_depth_normals_img, ivec2(x, y), vec4(normals, inter.t));
#endif
}
