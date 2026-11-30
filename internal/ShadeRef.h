#pragma once

#include "CoreRef.h"

namespace Ray::Ref {
fvec4 SampleGGX_VNDF(const fvec4 &Ve, fvec2 alpha, fvec2 rand);
fvec4 SampleGGX_VNDF_Bounded(const fvec4 &Ve, fvec2 alpha, fvec2 rand);

float fresnel_dielectric_cos(float cosi, float eta);

// BRDFs
float BRDF_PrincipledDiffuse(const fvec4 &V, const fvec4 &N, const fvec4 &L, const fvec4 &H, float roughness);

fvec4 Evaluate_OrenDiffuse_BSDF(const fvec4 &V, const fvec4 &N, const fvec4 &L, float roughness,
                                const fvec4 &base_color);
fvec4 Sample_OrenDiffuse_BSDF(const fvec4 &T, const fvec4 &B, const fvec4 &N, const fvec4 &I, float roughness,
                              const fvec4 &base_color, fvec2 rand, fvec4 &out_V);

fvec4 Evaluate_PrincipledDiffuse_BSDF(const fvec4 &V, const fvec4 &N, const fvec4 &L, float roughness,
                                      const fvec4 &base_color, const fvec4 &sheen_color, bool uniform_sampling);
fvec4 Sample_PrincipledDiffuse_BSDF(const fvec4 &T, const fvec4 &B, const fvec4 &N, const fvec4 &I, float roughness,
                                    const fvec4 &base_color, const fvec4 &sheen_color, bool uniform_sampling,
                                    fvec2 rand, fvec4 &out_V);

// LTC-based multi-scatter sheen (Zeltner et al. 2022), builds its own local frame aligned to the view azimuth
fvec4 Evaluate_PrincipledSheen_BSDF(const fvec4 &V, const fvec4 &N, const fvec4 &L, float sheen_roughness);
fvec4 Sample_PrincipledSheen_BSDF(const fvec4 &N, const fvec4 &I, float sheen_roughness, fvec2 rand, fvec4 &out_V);

fvec4 Evaluate_GGXSpecular_BSDF(const fvec4 &view_dir_ts, const fvec4 &sampled_normal_ts, const fvec4 &reflected_dir_ts,
                                fvec2 alpha, float spec_ior, float spec_F0, const fvec4 &spec_col,
                                const fvec4 &spec_col_90, float metallic, const fvec4 &metallic_f0,
                                const fvec4 &metallic_f82_b, bool preserve_energy);
fvec4 Sample_GGXSpecular_BSDF(const fvec4 &T, const fvec4 &B, const fvec4 &N, const fvec4 &I, fvec2 alpha,
                              float spec_ior, float spec_F0, const fvec4 &spec_col, const fvec4 &spec_col_90,
                              fvec2 rand, float metallic, const fvec4 &metallic_f0, const fvec4 &metallic_f82_b,
                              bool preserve_energy, fvec4 &out_V);

fvec4 Evaluate_GGXRefractionSpecular_BSDF(const fvec4 &view_dir_ts, const fvec4 &sampled_normal_ts,
                                          const fvec4 &reflected_dir_ts, fvec2 alpha, float spec_ior, float spec_F0,
                                          const fvec4 &spec_col, const fvec4 &spec_col_90, bool preserve_energy);
fvec4 Sample_GGXRefractionSpecular_BSDF(const fvec4 &T, const fvec4 &B, const fvec4 &N, const fvec4 &I, fvec2 alpha,
                                        float spec_ior, float spec_F0, const fvec4 &spec_col, const fvec4 &spec_col_90,
                                        fvec2 rand, bool preserve_energy, fvec4 &out_V);

fvec4 Evaluate_GGXRefraction_BSDF(const fvec4 &view_dir_ts, const fvec4 &sampled_normal_ts, const fvec4 &refr_dir_ts,
                                  fvec2 alpha, float eta, const fvec4 &refr_col, bool fresnel, bool preserve_energy);
fvec4 Sample_GGXRefraction_BSDF(const fvec4 &T, const fvec4 &B, const fvec4 &N, const fvec4 &I, fvec2 alpha, float eta,
                                const fvec4 &refr_col, fvec2 rand, bool fresnel, bool preserve_energy, fvec4 &out_V);

fvec4 Evaluate_PrincipledClearcoat_BSDF(const fvec4 &view_dir_ts, const fvec4 &sampled_normal_ts,
                                        const fvec4 &reflected_dir_ts, float coat_roughness2, float coat_ior,
                                        float coat_F0);
fvec4 Sample_PrincipledClearcoat_BSDF(const fvec4 &T, const fvec4 &B, const fvec4 &N, const fvec4 &I,
                                      float coat_roughness2, float coat_ior, float coat_F0, fvec2 rand, fvec4 &out_V);

// Evaluate individual nodes
fvec4 Evaluate_DiffuseNode(const light_sample_t &ls, const ray_data_t &ray, const surface_t &surf,
                           const fvec4 &base_color, float roughness, bool use_mis, shadow_ray_t &sh_r);
void Sample_DiffuseNode(const ray_data_t &ray, const surface_t &surf, const fvec4 &base_color, float roughness,
                        fvec2 rand, ray_data_t &new_ray);

fvec4 Evaluate_GlossyNode(const light_sample_t &ls, const ray_data_t &ray, const surface_t &surf,
                          const fvec4 &base_color, float roughness, float regularize_alpha, bool use_mis,
                          shadow_ray_t &sh_r);
void Sample_GlossyNode(const ray_data_t &ray, const surface_t &surf, const fvec4 &base_color, float roughness,
                       float regularize_alpha, fvec2 rand, ray_data_t &new_ray);

fvec4 Evaluate_RefractiveNode(const light_sample_t &ls, const ray_data_t &ray, const surface_t &surf,
                              const fvec4 &base_color, float roughness, float regularize_alpha, float eta, bool use_mis,
                              shadow_ray_t &sh_r);
void Sample_RefractiveNode(const ray_data_t &ray, const surface_t &surf, const fvec4 &base_color, float roughness,
                           float regularize_alpha, bool is_backfacing, float int_ior, float ext_ior, fvec2 rand,
                           ray_data_t &new_ray);

struct diff_params_t {
    fvec4 base_color;
    fvec4 sheen_color;
    float roughness;
    float sheen_roughness;
};

struct spec_params_t {
    fvec4 tmp_col;
    float roughness;
    float ior;
    float fresnel_ior;
    float F0;
    float anisotropy;
    float metallic;
    fvec4 metal_f0;
    fvec4 metal_f82_b;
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

struct lobe_weights_t {
    float diffuse, sheen, specular, clearcoat, refraction;
};

fvec4 Evaluate_PrincipledNode(const light_sample_t &ls, const ray_data_t &ray, const surface_t &surf,
                              const lobe_weights_t &lobe_weights, const diff_params_t &diff, const spec_params_t &spec,
                              const coat_params_t &coat, const transmission_params_t &trans, float metallic,
                              float transmission, float N_dot_L, bool use_mis, float regularize_alpha,
                              shadow_ray_t &sh_r);
void Sample_PrincipledNode(const pass_settings_t &ps, const ray_data_t &ray, const surface_t &surf,
                           const lobe_weights_t &lobe_weights, const diff_params_t &diff, const spec_params_t &spec,
                           const coat_params_t &coat, const transmission_params_t &trans, float metallic,
                           float transmission, fvec2 rand, float lobe_rand, float regularize_alpha,
                           ray_data_t &new_ray);

// Shade
// Bucket keys + permutation for per-type shading invocation. Keys come from static scene data only
// (tri_materials + material type); a Mix-rooted hit has its chain resolved here, so the shade body never
// runtime-switches on material type and out_mix_weights carries the chain weight. out_counts must be
// pre-zeroed; ComputeHitBuckets only adds into it.
// cache_mode decides whether a miss defers sky: the Update pass never does (its miss radiance feeds
// cache propagation inline), so it must not key the zero-radiance SKY_DEFERRED bucket.
void ComputeHitBuckets(Span<const hit_data_t> inters, Span<const ray_data_t> rays, eSpatialCacheMode cache_mode,
                       const scene_data_t &sc, const Cpu::TexStorageBase *const textures[], const uint32_t rand_seq[],
                       uint32_t rand_seed, int iteration, Span<uint32_t> out_keys, Span<float> out_mix_weights,
                       uint32_t out_counts[NUM_SHADING_BUCKETS]);
// rays/hits are never moved - perm[] is the fetch order (perm[dest] = source index, stable per bucket).
// pad_to aligns each bucket range to a ray packet (the SIMD shade reads whole packets); pad slots carry
// sentinel_lane, a neutral source slot (mask == 0, v < 0).
void BuildBucketPermutation(Span<const uint32_t> keys, const uint32_t counts[NUM_SHADING_BUCKETS], Span<uint32_t> perm,
                            uint32_t out_offsets[NUM_SHADING_BUCKETS + 1], uint32_t pad_to = 1,
                            uint32_t sentinel_lane = 0);
// mat_indices: resolved material key per ray of the range, aligned with the gathered rays/hits
// (the range is a contiguous slice of the gathered arrays, so range position == index); only read
// when bucket >= 0
void ShadePrimary(const pass_settings_t &ps, Span<const hit_data_t> inters, Span<const ray_data_t> rays, int bucket,
                  Span<const uint32_t> mat_indices, Span<const float> mix_weights, const uint32_t rand_seq[],
                  uint32_t rand_seed, int iteration, eSpatialCacheMode cache_mode, const scene_data_t &sc,
                  const Cpu::TexStorageBase *const textures[], ray_data_t *out_secondary_rays,
                  int *out_secondary_rays_count, shadow_ray_t *out_shadow_rays, int *out_shadow_rays_count, int img_w,
                  float mix_factor, color_rgba_t *out_color, color_rgba_t *out_base_color,
                  color_rgba_t *out_depth_normal);
void ShadeSecondary(const pass_settings_t &ps, float clamp_direct, Span<const hit_data_t> inters,
                    Span<const ray_data_t> rays, int bucket, Span<const uint32_t> mat_indices,
                    Span<const float> mix_weights, const uint32_t rand_seq[], uint32_t rand_seed, int iteration,
                    eSpatialCacheMode cache_mode, const scene_data_t &sc, const Cpu::TexStorageBase *const textures[],
                    ray_data_t *out_secondary_rays, int *out_secondary_rays_count, shadow_ray_t *out_shadow_rays,
                    int *out_shadow_rays_count, int img_w, color_rgba_t *out_color, color_rgba_t *out_base_color,
                    color_rgba_t *out_depth_normal);
} // namespace Ray::Ref
