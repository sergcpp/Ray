#version 450
#extension GL_GOOGLE_include_directive : require

// Bucket key pass: GLSL mirror of Ref::get_hit_bucket (ShadeRef.cpp) - keep the two in lockstep,
// a divergent key silently shades a different material permutation.

#include "bucket_key_interface.h"
#include "common.glsl"
// the mix-chain walk samples the mix texture, so both passes need the texture bindings
#include "texture.glsl"

layout(push_constant) uniform UniformParams {
    Params g_params;
};

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

// SKY_LIST makes this kernel a counter[4] writer (the deferred-sky list moves out of shade)
#if SKY_LIST
layout(std430, binding = COUNTERS_BUF_SLOT) buffer Counters {
#else
layout(std430, binding = COUNTERS_BUF_SLOT) readonly buffer Counters {
#endif
    uint g_counters[];
};

layout(std430, binding = HITS_BUF_SLOT) readonly buffer Hits {
    hit_data_t g_hits[];
};

layout(std430, binding = RAYS_BUF_SLOT) readonly buffer Rays {
    ray_data_t g_rays[];
};

#if !PRIMARY
layout(std430, binding = SORT_RAY_INDICES_BUF_SLOT) readonly buffer SortIndices {
    uint g_sort_ray_indices[];
};
#endif

// the mix-chain walk needs the surface prologue inputs in both passes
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

layout(std430, binding = TRI_MATERIALS_BUF_SLOT) readonly buffer TriMaterials {
    uint g_tri_materials[];
};

layout(std430, binding = MATERIALS_BUF_SLOT) readonly buffer Materials {
    material_t g_materials[];
};

layout(std430, binding = MATERIAL_BUCKETS_BUF_SLOT) readonly buffer MaterialBuckets {
    uint g_material_buckets[];
};

layout(std430, binding = BUCKET_GRID_BUF_SLOT) buffer BucketGrid {
    uint g_bucket_grid[];
};

layout(std430, binding = OUT_KEYS_BUF_SLOT) writeonly buffer OutKeys {
    uint g_out_keys[];
};

layout(std430, binding = OUT_SKY_RAYS_BUF_SLOT) writeonly buffer OutSkyRays {
    uint g_out_sky_rays[];
};

layout(std430, binding = MIX_WEIGHTS_BUF_SLOT) writeonly buffer MixWeights {
    float g_mix_weights[];
};

// verbatim copies of the shade pass helpers the mix walk consumes - the picks must stay
// bit-identical to ShadeSurface's chain walk or the resolved leaf diverges from the old goldens
vec2 get_scrambled_2d_rand(const uint dim, const uint seed, const int _sample) {
    const uint i_seed = hash_combine(seed, dim),
               x_seed = hash_combine(seed, 2 * dim + 0),
               y_seed = hash_combine(seed, 2 * dim + 1);

    const uint shuffled_dim = uint(nested_uniform_scramble_base2(dim, seed) & (RAND_DIMS_COUNT - 1));
    const uint shuffled_i = uint(nested_uniform_scramble_base2(_sample, i_seed) & (RAND_SAMPLES_COUNT - 1));
    return vec2(scramble_unorm(x_seed, g_random_seq[shuffled_dim * 2 * RAND_SAMPLES_COUNT + 2 * shuffled_i + 0]),
                scramble_unorm(y_seed, g_random_seq[shuffled_dim * 2 * RAND_SAMPLES_COUNT + 2 * shuffled_i + 1]));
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

void main() {
    const uint index = gl_WorkGroupID.x * 64u + gl_LocalInvocationID.x;
    if (index >= g_counters[g_params.counter])
        return;

    const int cells = g_params.key_space * NUM_SHADING_BUCKETS;
    const hit_data_t inter = g_hits[index];
    // hits are slot-space; secondary rays arrive permuted, like the shade pass reads them
    #if PRIMARY
    const ray_data_t ray = g_rays[index];
    #else
    const ray_data_t ray = g_rays[g_sort_ray_indices[index]];
    #endif

    int bucket;
    uint mat_index = 0;
    float mix_weight = 1.0;

    if (inter.v < 0.0) {
        // the Update pass runs no deferred-sky pass, so a miss there must take the inline env path
        #if !CACHE_UPDATE
        if (ray.cone_spread < g_params.sky_map_spread_angle)
            bucket = BUCKET_SKY_DEFERRED;
        else
        #endif
            bucket = BUCKET_SKY_SIMPLE;
    } else if (inter.obj_index < 0) {
        // one cell for all area lights: the body takes its light record from the hit, and a scene can
        // hold one tri-light per emissive triangle (bistro_night: 65k), which the grid cannot afford
        bucket = BUCKET_AREA_LIGHT;
    } else {
        const bool is_backfacing = (inter.prim_index < 0);
        const uint tri_index = is_backfacing ? uint(-inter.prim_index - 1) : uint(inter.prim_index);

        if (is_backfacing && ((g_tri_materials[tri_index] >> 16u) & 0xffff) == 0xffff) {
            bucket = BUCKET_VOID;
        } else {
            mat_index = (is_backfacing ? (g_tri_materials[tri_index] >> 16u) : g_tri_materials[tri_index]) & MATERIAL_INDEX_BITS;
            bucket = int(g_material_buckets[mat_index]);

            if (bucket == MixNode) {
                // resolve the chain exactly like ShadeSurface: same prologue values, rand dims and
                // walk - the leaf bucket/index and the chain weight replace the Mix key
                material_t mat = g_materials[mat_index];

                const mesh_instance_t mi = g_mesh_instances[inter.obj_index];
                const vertex_t v1 = g_vertices[g_vtx_indices[tri_index * 3 + 0]];
                const vertex_t v2 = g_vertices[g_vtx_indices[tri_index * 3 + 1]];
                const vertex_t v3 = g_vertices[g_vtx_indices[tri_index * 3 + 2]];

                const float w = 1.0 - inter.u - inter.v;
                vec3 N = normalize(vec3(v1.n[0], v1.n[1], v1.n[2]) * w +
                                   vec3(v2.n[0], v2.n[1], v2.n[2]) * inter.u +
                                   vec3(v3.n[0], v3.n[1], v3.n[2]) * inter.v);
                if (is_backfacing) {
                    N = -N;
                }
                N = normalize(TransformNormal(N, mi.inv_xform));

                const vec2 uvs = vec2(v1.t[0], v1.t[1]) * w +
                                 vec2(v2.t[0], v2.t[1]) * inter.u +
                                 vec2(v3.t[0], v3.t[1]) * inter.v;
                const vec3 I = vec3(ray.d[0], ray.d[1], ray.d[2]);

                const uint px_hash = hash(ray.xy);
                const uint rand_hash = hash_combine(px_hash, g_params.rand_seed);

                const int diff_depth = get_diff_depth(ray.depth), spec_depth = get_spec_depth(ray.depth),
                                       refr_depth = get_refr_depth(ray.depth), transp_depth = get_transp_depth(ray.depth);
                const uint rand_dim = RAND_DIM_BASE_COUNT + (diff_depth + spec_depth + refr_depth + transp_depth) * RAND_DIM_BOUNCE_COUNT;

                const vec2 tex_rand = get_scrambled_2d_rand(rand_dim + RAND_DIM_TEX, rand_hash, g_params.iteration - 1);
                float chain_rand = get_scrambled_2d_rand(rand_dim + RAND_DIM_MIX_PICK, rand_hash, g_params.iteration - 1).x;
                const float ext_ior = peek_ior_stack(ray.ior, is_backfacing, 1.0 /* default_value */);

                while (mat.type == MixNode) {
                    float mix_val = mat.tangent_rotation_or_strength;
                    if (mat.textures[BASE_TEXTURE] != 0xffffffff) {
                        mix_val *= SampleBilinear_NonUniform(mat.textures[BASE_TEXTURE], uvs, 0, tex_rand, true /* YCoCg */, true /* SRGB */).r;
                    }

                    const float eta = is_backfacing ? (ext_ior / max(mat.ior, FLT_EPS)) : (mat.ior / max(ext_ior, FLT_EPS));
                    const float RR = mat.ior != 0.0 ? fresnel_dielectric_cos(dot(I, N), eta) : 1.0;

                    mix_val *= saturate(RR);

                    if (chain_rand > mix_val) {
                        mix_weight *= (mat.flags & MAT_FLAG_MIX_ADD) != 0 ? 1.0 / max(1.0 - mix_val, FLT_EPS) : 1.0;

                        mat_index = mat.textures[MIX_MAT1];
                        mat = g_materials[mat_index];
                        chain_rand = (chain_rand - mix_val) / max(1.0 - mix_val, FLT_EPS);
                    } else {
                        mix_weight *= (mat.flags & MAT_FLAG_MIX_ADD) != 0 ? 1.0 / max(mix_val, FLT_EPS) : 1.0;

                        mat_index = mat.textures[MIX_MAT2];
                        mat = g_materials[mat_index];
                        chain_rand = chain_rand / max(mix_val, FLT_EPS);
                    }
                }

                bucket = int(mat.type);
            }
        }
    }

    // an out-of-range bucket (a 11th eShadingNode, a mis-derived LUT entry) must not index the grid
    if (bucket >= NUM_SHADING_BUCKETS) {
        bucket = BUCKET_VOID;
    }

    const uint key = mat_index & MATERIAL_INDEX_BITS;
    g_out_keys[index] = (uint(bucket) << BUCKET_KEY_SHIFT) | key;
    atomicAdd(g_bucket_grid[BUCKET_GRID_HIST_REGION * cells + bucket * uint(g_params.key_space) + key], 1u);
    g_mix_weights[index] = mix_weight;

    #if SKY_LIST
    // exactly one sky-list writer per pass: both passes build it here, so no shade variant
    // compiles DETAILED_SKY
    if (bucket == BUCKET_SKY_DEFERRED) {
        const uint pos = atomicAdd(g_counters[4], 1u);
        g_out_sky_rays[pos] = index;
    }
    #endif
}
