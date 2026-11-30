#pragma once
//  This file is compiled many times for different simd architectures (SSE, NEON...).
//  Macro 'NS' defines a namespace in which everything will be located, so it should be set before including this file.
//  Macros 'USE_XXX' define template instantiation of simd_vec classes.
//  Template parameter S defines width of vectors used. Usualy it is equal to ray packet size.

#include <array>
#include <type_traits>
#include <vector>

#include <cassert>
#include <cfloat>
#include <cstdlib>

#include "simd/simd.h"

#include "Convolution.h"
#include "TextureStorageCPU.h"
#include "Trig.h"

#pragma warning(push)
#pragma warning(disable : 4127) // conditional expression is constant
#pragma warning(disable : 6326) // potential comparison of a constant with another constant
#pragma warning(disable : 6262) // function uses a lot of stack

namespace Ray {
// Precomputed energy-compensation / LTC tables (defined in Core.cpp)
extern const float __sheen_ltc_lut[32][32][4];
extern const float ggx_E[][32];
extern const float ggx_Eavg[32];
extern const float ggx_E_glass[][16][16];
extern const float ggx_E_glass_inv[][16][16];
extern const float ggx_Eavg_glass[][16];
extern const float ggx_Eavg_glass_inv[][16];

#if defined(RAY_ENABLE_ASM_CONV)
// generated kernels (scripts/gen_conv_asm.py): all 16 passes; fp32 x86 bit-identical to the C++
// path, NEON + AVX512-FP16 GPU-parity (f16 tensors/weights/accumulation).
#define RAY_ASM_CONV_DECL(sym)                                                                                         \
    extern "C" void sym(const float *data, int rect_x, int rect_y, int rect_w, int rect_h, int stride,                 \
                        const float *weights, const float *biases, float *output, int output_stride);
#define RAY_ASM_CONV_DECL16(sym)                                                                                       \
    extern "C" void sym(const uint16_t *data, int rect_x, int rect_y, int rect_w, int rect_h, int stride,              \
                        const uint16_t *weights, const uint16_t *biases, uint16_t *output, int output_stride);
// pass 0: fp32 staged network input, fp16 tensor output
#define RAY_ASM_CONV_DECL_F16OUT(sym)                                                                                  \
    extern "C" void sym(const float *data, int rect_x, int rect_y, int rect_w, int rect_h, int stride,                 \
                        const uint16_t *weights, const uint16_t *biases, uint16_t *output, int output_stride);
// pass 15: fp16 tensor input, fp32 output (final denoised image)
#define RAY_ASM_CONV_DECL_F16IN(sym)                                                                                   \
    extern "C" void sym(const uint16_t *data, int rect_x, int rect_y, int rect_w, int rect_h, int stride,              \
                        const uint16_t *weights, const uint16_t *biases, float *output, int output_stride);
// 2-input concat kernels (passes 7/9/11/13, PreOp1=Upsample)
#define RAY_ASM_CC2_DECL(sym)                                                                                          \
    extern "C" void sym(const float *data1, const float *data2, int rect_x, int rect_y, int rect_w, int rect_h,        \
                        int stride1, int stride2, const float *weights, const float *biases, float *output,            \
                        int output_stride);
#define RAY_ASM_CC2_DECL16(sym)                                                                                        \
    extern "C" void sym(const uint16_t *data1, const uint16_t *data2, int rect_x, int rect_y, int rect_w, int rect_h,  \
                        int stride1, int stride2, const uint16_t *weights, const uint16_t *biases, uint16_t *output,   \
                        int output_stride);
// pass 13: fp16 tensor data1 + C++-staged fp32 aux (3+3+3ch)
#define RAY_ASM_CC2_DECL_MIX(sym)                                                                                      \
    extern "C" void sym(const uint16_t *data1, const float *data2, int rect_x, int rect_y, int rect_w, int rect_h,     \
                        int stride1, int stride2, const uint16_t *weights, const uint16_t *biases, uint16_t *output,   \
                        int output_stride);
// clang-format off
#define RAY_ASM_F16_SET(isa)                                                                                           \
    RAY_ASM_CONV_DECL_F16OUT(ray_conv0_##isa##_f16)                                                                     \
    RAY_ASM_CONV_DECL16(ray_conv1_##isa##_f16)                                                                         \
    RAY_ASM_CONV_DECL16(ray_conv2_##isa##_f16)                                                                         \
    RAY_ASM_CONV_DECL16(ray_conv3_##isa##_f16)                                                                         \
    RAY_ASM_CONV_DECL16(ray_conv4_##isa##_f16)                                                                         \
    RAY_ASM_CONV_DECL16(ray_conv5_##isa##_f16)                                                                         \
    RAY_ASM_CONV_DECL16(ray_conv6_##isa##_f16)                                                                         \
    RAY_ASM_CONV_DECL16(ray_conv8_##isa##_f16)                                                                         \
    RAY_ASM_CONV_DECL16(ray_conv12_##isa##_f16)                                                                        \
    RAY_ASM_CONV_DECL16(ray_conv14_##isa##_f16)                                                                        \
    RAY_ASM_CONV_DECL_F16IN(ray_conv15_##isa##_f16)                                                                    \
    RAY_ASM_CC2_DECL16(ray_conv7_##isa##_f16)                                                                          \
    RAY_ASM_CC2_DECL16(ray_conv9_##isa##_f16)                                                                          \
    RAY_ASM_CC2_DECL16(ray_conv11_##isa##_f16)                                                                         \
    RAY_ASM_CC2_DECL_MIX(ray_conv13_##isa##_f16)
// fp32 tensor family (all x86 archs: tensor_t = float there, no native FP16 FMA)
#define RAY_ASM_F32_SET(isa)                                                                                           \
    RAY_ASM_CONV_DECL(ray_conv0_##isa)                                                                                 \
    RAY_ASM_CONV_DECL(ray_conv1_##isa)                                                                                 \
    RAY_ASM_CONV_DECL(ray_conv2_##isa)                                                                                 \
    RAY_ASM_CONV_DECL(ray_conv3_##isa)                                                                                 \
    RAY_ASM_CONV_DECL(ray_conv4_##isa)                                                                                 \
    RAY_ASM_CONV_DECL(ray_conv5_##isa)                                                                                 \
    RAY_ASM_CONV_DECL(ray_conv6_##isa)                                                                                 \
    RAY_ASM_CONV_DECL(ray_conv8_##isa)                                                                                 \
    RAY_ASM_CONV_DECL(ray_conv12_##isa)                                                                                \
    RAY_ASM_CONV_DECL(ray_conv14_##isa)                                                                                \
    RAY_ASM_CONV_DECL(ray_conv15_##isa)                                                                                \
    RAY_ASM_CC2_DECL(ray_conv7_##isa)                                                                                  \
    RAY_ASM_CC2_DECL(ray_conv9_##isa)                                                                                  \
    RAY_ASM_CC2_DECL(ray_conv11_##isa)                                                                                 \
    RAY_ASM_CC2_DECL(ray_conv13_##isa)
RAY_ASM_F32_SET(avx2)
RAY_ASM_F32_SET(avx512)
RAY_ASM_F32_SET(avx1)
RAY_ASM_F32_SET(sse41)
RAY_ASM_F16_SET(neon)
// AVX512-FP16 renderer kernels: ray_conv<N>_avx512_f16 symbols (generated ISA name avx512f16)
RAY_ASM_F16_SET(avx512)
#undef RAY_ASM_F16_SET
#undef RAY_ASM_F32_SET
// clang-format on
#undef RAY_ASM_CONV_DECL
#undef RAY_ASM_CONV_DECL16
#undef RAY_ASM_CONV_DECL_F16OUT
#undef RAY_ASM_CONV_DECL_F16IN
#undef RAY_ASM_CC2_DECL
#undef RAY_ASM_CC2_DECL16
#undef RAY_ASM_CC2_DECL_MIX
#endif

//
// Useful macros for debugging
//
#define USE_NEE 1
#define USE_HIERARCHICAL_NEE 1
#define USE_PATH_TERMINATION 1
// #define FORCE_TEXTURE_LOD 0
#define USE_STOCH_TEXTURE_FILTERING 1
#define USE_SPHERICAL_AREA_LIGHT_SAMPLING 1

namespace Cpu {
class TexStorageBase;
template <typename T, int N> class TexStorageLinear;
template <typename T, int N> class TexStorageTiled;
template <typename T, int N> class TexStorageSwizzled;
using TexStorageRGBA = TexStorageSwizzled<uint8_t, 4>;
using TexStorageRGB = TexStorageSwizzled<uint8_t, 3>;
using TexStorageRG = TexStorageSwizzled<uint8_t, 2>;
using TexStorageR = TexStorageSwizzled<uint8_t, 1>;
} // namespace Cpu
namespace NS {
// Up to 4x4 rays
// [ 0] [ 1] [ 4] [ 5]
// [ 2] [ 3] [ 6] [ 7]
// [ 8] [ 9] [12] [13]
// [10] [11] [14] [15]
alignas(64) const int rays_layout_x[] = {0, 1, 0, 1,  // NOLINT
                                         2, 3, 2, 3,  // NOLINT
                                         0, 1, 0, 1,  // NOLINT
                                         2, 3, 2, 3}; // NOLINT
alignas(64) const int rays_layout_y[] = {0, 0, 1, 1,  // NOLINT
                                         0, 0, 1, 1,  // NOLINT
                                         2, 2, 3, 3,  // NOLINT
                                         2, 2, 3, 3}; // NOLINT

// Usefull to make index argument for a gather instruction
alignas(64) const int ascending_counter[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

template <int S> struct ray_data_t {
    // active rays mask
    ivec<S> mask;
    // origins of rays in packet
    fvec<S> o[3];
    // directions of rays in packet
    fvec<S> d[3], pdf;
    // throughput color of ray
    fvec<S> c[3];
    // stack of ior values
    fvec<S> ior[4];
    // ray cone params
    fvec<S> cone_width, cone_spread;
    // feature throughput
    fvec<S> fw[3];
    // 16-bit pixel coordinates of rays in packet ((x << 16) | y)
    uvec<S> xy;
    // four 8-bit ray depth counters
    uvec<S> depth;
};

template <int S> struct shadow_ray_t {
    // active rays mask
    ivec<S> mask;
    // origins of rays in packet
    fvec<S> o[3];
    // four 8-bit ray depth counters
    uvec<S> depth;
    // directions of rays in packet
    fvec<S> d[3], dist;
    // throughput color of ray
    fvec<S> c[3];
    // 16-bit pixel coordinates of rays in packet ((x << 16) | y)
    uvec<S> xy;
};

template <int S> struct hit_data_t {
    ivec<S> obj_index;
    ivec<S> prim_index;
    fvec<S> t, u, v;

    explicit hit_data_t(eUninitialize) {}
    force_inline hit_data_t() {
        obj_index = {-1};
        prim_index = {-1};
        t = MAX_DIST;
        u = 0.0f;
        v = -1.0f; // negative v means 'no intersection'
    }
};

template <int S> struct surface_t {
    fvec<S> P[3] = {0.0f, 0.0f, 0.0f}, T[3], B[3], N[3], plane_N[3];
    fvec<S> uvs[2];

    force_inline surface_t() = default;
};

template <int S> struct light_sample_t {
    fvec<S> col[3] = {0.0f, 0.0f, 0.0f}, L[3] = {0.0f, 0.0f, 0.0f}, lp[3] = {0.0f, 0.0f, 0.0f};
    fvec<S> area = 0.0f, dist_mul = 1.0f, pdf = 0.0f;
    ivec<S> ray_flags = 0;
    // TODO: merge these two into bitflags
    ivec<S> cast_shadow = -1, from_env = 0;

    force_inline light_sample_t() = default;
};

template <int S> force_inline uvec<S> mask_ray_depth(const uvec<S> depth) { return depth & 0x0fffffff; }
force_inline uint32_t pack_ray_type(const int ray_type) {
    assert(ray_type < 0xf);
    return uint32_t(ray_type << 28);
}
template <int S>
force_inline uvec<S> pack_depth(const ivec<S> &diff_depth, const ivec<S> &spec_depth, const ivec<S> &refr_depth,
                                const ivec<S> &transp_depth) {
    assert((diff_depth >= 0x7f).all_zeros() && (spec_depth >= 0x7f).all_zeros() && (refr_depth >= 0x7f).all_zeros() &&
           (transp_depth >= 0x7f).all_zeros());
    uvec<S> ret = 0u;
    ret |= uvec<S>(diff_depth) << 0u;
    ret |= uvec<S>(spec_depth) << 7u;
    ret |= uvec<S>(refr_depth) << 14u;
    ret |= uvec<S>(transp_depth) << 21u;
    return ret;
}
template <int S> force_inline ivec<S> get_diff_depth(const uvec<S> &depth) { return ivec<S>(depth & 0x7f); }
template <int S> force_inline ivec<S> get_spec_depth(const uvec<S> &depth) { return ivec<S>(depth >> 7) & 0x7f; }
template <int S> force_inline ivec<S> get_refr_depth(const uvec<S> &depth) { return ivec<S>(depth >> 14) & 0x7f; }
template <int S> force_inline ivec<S> get_transp_depth(const uvec<S> &depth) { return ivec<S>(depth >> 21) & 0x7f; }
template <int S> force_inline ivec<S> get_total_depth(const uvec<S> &depth) {
    return get_diff_depth(depth) + get_spec_depth(depth) + get_refr_depth(depth) + get_transp_depth(depth);
}
template <int S> force_inline ivec<S> get_ray_type(const uvec<S> &depth) { return ivec<S>(depth >> 28) & 0xf; }

// Core.h smoothstep with edge0 == 0 (guide-feature blend); div keeps it IEEE bit-stable across archs
template <int S> force_inline fvec<S> smoothstep_from0(const fvec<S> &x, const float edge) {
    const fvec<S> t = clamp(x / fvec<S>{edge}, fvec<S>{0.0f}, fvec<S>{1.0f});
    return t * t * (fvec<S>{3.0f} - 2.0f * t);
}

template <int S> force_inline ivec<S> is_indirect(const uvec<S> &depth) {
    // not only transparency ray
    return ivec<S>((depth & 0x001fffff) != 0u);
}

// Generating rays
template <int DimX, int DimY>
void GeneratePrimaryRays(const camera_t &cam, const rect_t &r, int w, int h, const uint32_t rand_seq[],
                         uint32_t rand_seed, const float filter_table[], int iteration,
                         const uint16_t required_samples[], aligned_vector<ray_data_t<DimX * DimY>> &out_rays,
                         aligned_vector<hit_data_t<DimX * DimY>> &out_inters);
template <int DimX, int DimY>
void SampleMeshInTextureSpace(int iteration, int obj_index, int uv_layer, const mesh_t &mesh, const mesh_instance_t &mi,
                              const uint32_t *vtx_indices, const vertex_t *vertices, const rect_t &r, int w, int h,
                              const uint32_t rand_seq[], aligned_vector<ray_data_t<DimX * DimY>> &out_rays,
                              aligned_vector<hit_data_t<DimX * DimY>> &out_inters);

// Applies the index map: lane l of out packet i is ray perm[i*S + l]; returns the active packet count
template <int S> int GatherRays(Span<const ray_data_t<S>> rays, const uint32_t perm[], Span<ray_data_t<S>> out_rays);
// The hit twin of GatherRays: same lane-granular fetch order, so rays and hits stay paired by slot
template <int S>
int GatherHits(Span<const hit_data_t<S>> inters, const uint32_t perm[], Span<hit_data_t<S>> out_inters);
// Per-lane bucket keys from static scene data only; mask-off lanes get
// BUCKET_NONE and are left out of the counts. out_counts must be pre-zeroed. NOT the REF key yet:
// the SIMD key stays static (Mix roots keep the Mix bucket), the textures/rand/mws params
// keep the shared BuildBuckets plumbing compiling.
template <int S>
void ComputeHitBuckets(Span<const hit_data_t<S>> inters, Span<const ray_data_t<S>> rays, eSpatialCacheMode cache_mode,
                       const scene_data_t &sc, const Cpu::TexStorageBase *const textures[], const uint32_t rand_seq[],
                       uint32_t rand_seed, int iteration, uint32_t out_keys[], float out_mix_weights[],
                       uint32_t out_counts[NUM_SHADING_BUCKETS]);
// Sorting rays: produces the index map scan_values[dest] = source ray index, rays are never reordered in place
template <int S>
int SortRays_CPU(Span<const ray_data_t<S>> rays, const float root_min[3], const float cell_size[3],
                 uvec<S> hash_values[], uint32_t scan_values[], ray_chunk_t chunks[], ray_chunk_t chunks_temp[]);
template <int S>
int SortRays_GPU(Span<const ray_data_t<S>> rays, const float root_min[3], const float cell_size[3],
                 uvec<S> hash_values[], int head_flags[], uint32_t scan_values[], ray_chunk_t chunks[],
                 ray_chunk_t chunks_temp[], uint32_t skeleton[]);

// Intersect primitives
template <int S>
bool IntersectTris_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                              const tri_accel_t *tris, uint32_t num_tris, int obj_index, hit_data_t<S> &out_inter);
template <int S>
bool IntersectTris_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                              const tri_accel_t *tris, int tri_start, int tri_end, int obj_index,
                              hit_data_t<S> &out_inter);
template <int S>
bool IntersectTris_ClosestHit(const float o[3], const float d[3], int i, const tri_accel_t *tris, int tri_start,
                              int tri_end, int obj_index, hit_data_t<S> &out_inter);
template <int S>
bool IntersectTris_ClosestHit(const float o[3], const float d[3], const mtri_accel_t *mtris, int tri_start, int tri_end,
                              int &inter_prim_index, float &inter_t, float &inter_u, float &inter_v);
template <int S>
bool IntersectTris_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask, const tri_accel_t *tris,
                          uint32_t num_tris, int obj_index, hit_data_t<S> &out_inter);
template <int S>
bool IntersectTris_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask, const tri_accel_t *tris,
                          int tri_start, int tri_end, int obj_index, hit_data_t<S> &out_inter);
template <int S>
bool IntersectTris_AnyHit(const float o[3], const float d[3], int i, const tri_accel_t *tris,
                          const tri_mat_data_t *materials, const uint32_t *indices, int tri_start, int tri_end,
                          int obj_index, hit_data_t<S> &out_inter);
template <int S>
bool IntersectTris_AnyHit(const float o[3], const float d[3], const mtri_accel_t *mtris,
                          const tri_mat_data_t *materials, const uint32_t *indices, int tri_start, int tri_end,
                          int &inter_prim_index, float &inter_t, float &inter_u, float &inter_v);

// Traverse acceleration structure
template <int S>
bool Traverse_TLAS_WithStack_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const uvec<S> &ray_flags,
                                        const ivec<S> &ray_mask, const bvh_node_t *nodes, uint32_t node_index,
                                        const mesh_instance_t *mesh_instances, const mesh_t *meshes,
                                        const tri_accel_t *tris, const uint32_t *tri_indices, hit_data_t<S> &inter);
template <int S>
bool Traverse_TLAS_WithStack_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const uvec<S> &ray_flags,
                                        const ivec<S> &ray_mask, const cwbvh_node_t *nodes, uint32_t node_index,
                                        const uint32_t *leaf_prims, const mesh_instance_t *mesh_instances,
                                        const mesh_t *meshes, const mtri_accel_t *mtris, const uint32_t *tri_indices,
                                        hit_data_t<S> &inter);
template <int S>
ivec<S> Traverse_TLAS_WithStack_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3], int ray_type, const ivec<S> &ray_mask,
                                       const bvh_node_t *nodes, uint32_t node_index,
                                       const mesh_instance_t *mesh_instances, const mesh_t *meshes,
                                       const tri_accel_t *tris, const tri_mat_data_t *materials,
                                       const uint32_t *tri_indices, hit_data_t<S> &inter);
template <int S>
ivec<S> Traverse_TLAS_WithStack_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3], int ray_type, const ivec<S> &ray_mask,
                                       const cwbvh_node_t *nodes, uint32_t node_index, const uint32_t *leaf_prims,
                                       const mesh_instance_t *mesh_instances, const mesh_t *meshes,
                                       const mtri_accel_t *mtris, const tri_mat_data_t *materials,
                                       const uint32_t *tri_indices, hit_data_t<S> &inter);
// traditional bvh traversal with stack for inner nodes
template <int S>
bool Traverse_BLAS_WithStack_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                                        const bvh_node_t *nodes, uint32_t node_index, const tri_accel_t *tris,
                                        const uint32_t *tri_indices, int obj_index, hit_data_t<S> &inter);
template <int S>
bool Traverse_BLAS_WithStack_ClosestHit(const float ro[3], const float rd[3], const cwbvh_node_t *nodes,
                                        uint32_t node_index, const mtri_accel_t *mtris, const uint32_t *tri_indices,
                                        int &inter_prim_index, float &inter_t, float &inter_u, float &inter_v);
// returns 0 - no hit, 1 - hit, 2 - solid hit (no need to check for transparency)
template <int S>
ivec<S> Traverse_BLAS_WithStack_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                                       const bvh_node_t *nodes, uint32_t node_index, const tri_accel_t *tris,
                                       const tri_mat_data_t *materials, const uint32_t *tri_indices, int obj_index,
                                       hit_data_t<S> &inter);
template <int S>
int Traverse_BLAS_WithStack_AnyHit(const float ro[3], const float rd[3], const cwbvh_node_t *nodes, uint32_t node_index,
                                   const mtri_accel_t *mtris, const tri_mat_data_t *materials,
                                   const uint32_t *tri_indices, int &inter_prim_index, float &inter_t, float &inter_u,
                                   float &inter_v);

// BRDFs
template <int S>
fvec<S> BRDF_PrincipledDiffuse(const fvec<S> V[3], const fvec<S> N[3], const fvec<S> L[3], const fvec<S> H[3],
                               const fvec<S> &roughness);

template <int S>
void Evaluate_OrenDiffuse_BSDF(const fvec<S> V[3], const fvec<S> N[3], const fvec<S> L[3], const fvec<S> &roughness,
                               const fvec<S> base_color[3], fvec<S> out_color[4]);
template <int S>
void Sample_OrenDiffuse_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> I[3],
                             const fvec<S> &roughness, const fvec<S> base_color[3], const fvec<S> &rand_u,
                             const fvec<S> &rand_v, fvec<S> out_V[3], fvec<S> out_color[4]);

template <int S>
void Evaluate_PrincipledDiffuse_BSDF(const fvec<S> V[3], const fvec<S> N[3], const fvec<S> L[3],
                                     const fvec<S> &roughness, const fvec<S> base_color[3],
                                     const fvec<S> sheen_color[3], bool uniform_sampling, fvec<S> out_color[4]);
template <int S>
void Sample_PrincipledDiffuse_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> I[3],
                                   const fvec<S> &roughness, const fvec<S> base_color[3], const fvec<S> sheen_color[3],
                                   bool uniform_sampling, const fvec<S> rand[2], fvec<S> out_V[3],
                                   fvec<S> out_color[4]);

// LTC-based multi-scatter sheen (Zeltner et al. 2022), builds its own local frame aligned to the view azimuth
template <int S>
void Evaluate_PrincipledSheen_BSDF(const fvec<S> V[3], const fvec<S> N[3], const fvec<S> L[3],
                                   const fvec<S> &sheen_roughness, fvec<S> out_color[4]);
template <int S>
void Sample_PrincipledSheen_BSDF(const fvec<S> N[3], const fvec<S> I[3], const fvec<S> &sheen_roughness,
                                 const fvec<S> rand[2], fvec<S> out_V[3], fvec<S> out_color[4]);

template <int S>
void Evaluate_GGXSpecular_BSDF(const fvec<S> view_dir_ts[3], const fvec<S> sampled_normal_ts[3],
                               const fvec<S> reflected_dir_ts[3], const fvec<S> alpha[2], const fvec<S> &spec_ior,
                               const fvec<S> &spec_F0, const fvec<S> spec_col[3], const fvec<S> spec_col_90[3],
                               const fvec<S> &metallic, const fvec<S> metallic_f0[3], const fvec<S> metallic_f82_b[3],
                               fvec<S> out_color[4]);
template <int S>
void Sample_GGXSpecular_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> I[3],
                             const fvec<S> alpha[2], const fvec<S> &spec_ior, const fvec<S> &spec_F0,
                             const fvec<S> spec_col[3], const fvec<S> spec_col_90[3], const fvec<S> rand[2],
                             const fvec<S> &metallic, const fvec<S> metallic_f0[3], const fvec<S> metallic_f82_b[3],
                             fvec<S> out_V[3], fvec<S> out_color[4]);

template <int S>
void Evaluate_GGXRefractionSpecular_BSDF(const fvec<S> view_dir_ts[3], const fvec<S> sampled_normal_ts[3],
                                         const fvec<S> reflected_dir_ts[3], const fvec<S> alpha[2],
                                         const fvec<S> &spec_ior, const fvec<S> &spec_F0, const fvec<S> spec_col[3],
                                         const fvec<S> spec_col_90[3], fvec<S> out_color[4]);
template <int S>
void Sample_GGXRefractionSpecular_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> I[3],
                                       const fvec<S> alpha[2], const fvec<S> &spec_ior, const fvec<S> &spec_F0,
                                       const fvec<S> spec_col[3], const fvec<S> spec_col_90[3], const fvec<S> rand[2],
                                       fvec<S> out_V[3], fvec<S> out_color[4]);

template <int S>
void Evaluate_GGXRefraction_BSDF(const fvec<S> view_dir_ts[3], const fvec<S> sampled_normal_ts[3],
                                 const fvec<S> refr_dir_ts[3], const fvec<S> alpha[2], const fvec<S> &eta,
                                 const fvec<S> refr_col[3], bool fresnel, bool preserve_energy, fvec<S> out_color[4]);
template <int S>
void Sample_GGXRefraction_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> I[3],
                               const fvec<S> alpha[2], const fvec<S> &eta, const fvec<S> refr_col[3],
                               const fvec<S> rand[2], bool fresnel, bool preserve_energy, fvec<S> out_V[4],
                               fvec<S> out_color[4]);

template <int S>
void Evaluate_PrincipledClearcoat_BSDF(const fvec<S> view_dir_ts[3], const fvec<S> sampled_normal_ts[3],
                                       const fvec<S> reflected_dir_ts[3], const fvec<S> &clearcoat_roughness2,
                                       const fvec<S> &clearcoat_ior, const fvec<S> &clearcoat_F0, fvec<S> out_color[4]);
template <int S>
void Sample_PrincipledClearcoat_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> I[3],
                                     const fvec<S> &clearcoat_roughness2, const fvec<S> &clearcoat_ior,
                                     const fvec<S> &clearcoat_F0, const fvec<S> rand[2], fvec<S> out_V[3],
                                     fvec<S> out_color[4]);

template <int S>
fvec<S> Evaluate_EnvQTree(float y_rotation, const fvec4 *const *qtree_mips, int qtree_levels, const fvec<S> L[3]);
template <int S>
void Sample_EnvQTree(float y_rotation, const fvec4 *const *qtree_mips, int qtree_levels, const fvec<S> &rand,
                     const fvec<S> &rx, const fvec<S> &ry, fvec<S> out_V[4]);

// Transform
template <int S>
void TransformRay(const fvec<S> ro[3], const fvec<S> rd[3], const float *xform, fvec<S> out_ro[3], fvec<S> out_rd[3]);
template <int S> void TransformPoint(const fvec<S> p[3], const float *xform, fvec<S> out_p[3]);
template <int S> void TransformPoint(const fvec<S> xform[16], fvec<S> out_p[3]);
template <int S> void TransformDirection(const fvec<S> xform[16], fvec<S> p[3]);
template <int S> void TransformNormal(const fvec<S> n[3], const float *inv_xform, fvec<S> out_n[3]);
template <int S> void TransformNormal(const fvec<S> n[3], const fvec<S> inv_xform[16], fvec<S> out_n[3]);
template <int S> void TransformNormal(const fvec<S> inv_xform[16], fvec<S> inout_n[3]);

void TransformRay(const float ro[3], const float rd[3], const float *xform, float out_ro[3], float out_rd[3]);

template <int S> void CanonicalToDir(const fvec<S> p[2], float y_rotation, fvec<S> out_d[3]);
template <int S> void DirToCanonical(const fvec<S> d[3], float y_rotation, fvec<S> out_p[2]);

template <int S>
void rotate_around_axis(const fvec<S> p[3], const fvec<S> axis[3], const fvec<S> &angle, fvec<S> out_p[3]);

// Sample texture
template <int S>
void SampleNearest(const Cpu::TexStorageBase *const textures[], uint32_t index, const fvec<S> uvs[2],
                   const fvec<S> &lod, const ivec<S> &mask, fvec<S> out_rgba[4]);
template <int S>
void SampleBilinear(const Cpu::TexStorageBase *const textures[], uint32_t index, const fvec<S> uvs[2],
                    const ivec<S> &lod, const fvec<S> rand[2], const ivec<S> &mask, fvec<S> out_rgba[4]);
template <int S>
void SampleTrilinear(const Cpu::TexStorageBase *const textures[], uint32_t index, const fvec<S> uvs[2],
                     const fvec<S> &lod, const fvec<S> rand[2], const ivec<S> &mask, fvec<S> out_rgba[4]);
template <int S>
void SampleLatlong_RGBE(const Cpu::TexStorageRGBA &storage, uint32_t index, const fvec<S> dir[3], float y_rotation,
                        const fvec<S> rand[2], const ivec<S> &mask, fvec<S> out_rgb[3]);

// Trace rays through scene hierarchy
template <int S>
void IntersectScene(ray_data_t<S> &r, int min_transp_depth, int max_transp_depth, const uint32_t rand_seq[],
                    uint32_t rand_seed, int iteration, const scene_data_t &sc, uint32_t root_index,
                    const Cpu::TexStorageBase *const textures[], hit_data_t<S> &inter);
template <int S>
void IntersectScene(const shadow_ray_t<S> &r, int max_transp_depth, const scene_data_t &sc, uint32_t node_index,
                    const uint32_t rand_seq[], uint32_t rand_seed, int iteration,
                    const Cpu::TexStorageBase *const textures[], fvec<S> rc[3]);

// Pick point on any light source for evaluation
template <int S>
void SampleLightSource(const fvec<S> P[3], const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3],
                       const uvec<S> &ray_n_oct, const scene_data_t &sc, const Cpu::TexStorageBase *const tex_atlases[],
                       const fvec<S> &rand_pick_light, const fvec<S> rand_light_uv[2], const fvec<S> rand_tex_uv[2],
                       ivec<S> ray_mask, light_sample_t<S> &ls);

// Account for visible lights contribution
template <int S>
void IntersectAreaLights(const ray_data_t<S> &r, Span<const light_t> lights, Span<const light_cwbvh_node_t> nodes,
                         Span<const uint32_t> leaf_lights, hit_data_t<S> &inout_inter);
template <int S>
fvec<S> IntersectAreaLights(const shadow_ray_t<S> &r, Span<const light_t> lights, Span<const light_cwbvh_node_t> nodes,
                            Span<const uint32_t> leaf_lights);
template <int S>
fvec<S> EvalTriLightFactor(const fvec<S> P[3], const ivec<S> &mask, const ivec<S> &tri_index,
                           Span<const light_t> lights, Span<const light_cwbvh_node_t> nodes,
                           Span<const uint32_t> leaf_lights);

template <int S>
void TraceRays(Span<ray_data_t<S>> rays, int min_transp_depth, int max_transp_depth, const scene_data_t &sc,
               uint32_t root_index, bool trace_lights, const Cpu::TexStorageBase *const textures[],
               const uint32_t rand_seq[], uint32_t random_seed, int iteration, Span<hit_data_t<S>> out_inter);
template <int S>
void TraceShadowRays(Span<const shadow_ray_t<S>> rays, int max_transp_depth, float clamp_val, const scene_data_t &sc,
                     uint32_t root_index, const uint32_t rand_seq[], uint32_t random_seed, int iteration,
                     const Cpu::TexStorageBase *const textures[], int img_w, color_rgba_t *out_color);

// Get environment collor at direction
template <int S>
void Evaluate_EnvColor(const ray_data_t<S> &ray, const ivec<S> &mask, const environment_t &env,
                       const Cpu::TexStorageRGBA &tex_storage, const fvec<S> &pdf_factor, const fvec<S> rand[2],
                       fvec<S> env_col[4]);
// Get light color at intersection point
template <int S>
void Evaluate_LightColor(const fvec<S> P[3], const ray_data_t<S> &ray, const ivec<S> &mask, const hit_data_t<S> &inter,
                         const environment_t &env, Span<const light_t> lights, uint32_t lights_count,
                         const Cpu::TexStorageRGBA &tex_storage, const fvec<S> rand[2], fvec<S> light_col[3]);

// Evaluate individual nodes
template <int S>
ivec<S> Evaluate_DiffuseNode(const light_sample_t<S> &ls, const ray_data_t<S> &ray, const ivec<S> &mask,
                             const surface_t<S> &surf, const fvec<S> base_color[3], const fvec<S> &roughness,
                             const ivec<S> &mis_mask, fvec<S> out_col[3], shadow_ray_t<S> &sh_r);
template <int S>
void Sample_DiffuseNode(const ray_data_t<S> &ray, const ivec<S> &mask, const surface_t<S> &surf,
                        const fvec<S> base_color[3], const fvec<S> &roughness, const fvec<S> &rand_u,
                        const fvec<S> &rand_v, ray_data_t<S> &new_ray);

template <int S>
ivec<S> Evaluate_GlossyNode(const light_sample_t<S> &ls, const ray_data_t<S> &ray, ivec<S> mask,
                            const surface_t<S> &surf, const fvec<S> base_color[3], const fvec<S> &roughness,
                            const fvec<S> &regularize_alpha, const ivec<S> &mis_mask, fvec<S> out_col[3],
                            shadow_ray_t<S> &sh_r);
template <int S>
void Sample_GlossyNode(const ray_data_t<S> &ray, const ivec<S> &mask, const surface_t<S> &surf,
                       const fvec<S> base_color[3], const fvec<S> &roughness, const fvec<S> &regularize_alpha,
                       const fvec<S> rand[2], ray_data_t<S> &new_ray);

template <int S>
ivec<S> Evaluate_RefractiveNode(const light_sample_t<S> &ls, const ray_data_t<S> &ray, const ivec<S> &mask,
                                const surface_t<S> &surf, const fvec<S> base_color[3], const fvec<S> &roughness,
                                const fvec<S> &regularize_alpha, const fvec<S> &eta, const ivec<S> &mis_mask,
                                fvec<S> out_col[3], shadow_ray_t<S> &sh_r);
template <int S>
void Sample_RefractiveNode(const ray_data_t<S> &ray, const ivec<S> &mask, const surface_t<S> &surf,
                           const fvec<S> base_color[3], const fvec<S> &roughness, const fvec<S> &regularize_alpha,
                           const ivec<S> &is_backfacing, const fvec<S> &int_ior, const fvec<S> &ext_ior,
                           const fvec<S> rand[2], ray_data_t<S> &new_ray);

template <int S> struct diff_params_t {
    fvec<S> base_color[3];
    fvec<S> sheen_color[3];
    fvec<S> roughness;
    fvec<S> sheen_roughness;
};

template <int S> struct spec_params_t {
    fvec<S> tmp_col[3];
    fvec<S> roughness;
    fvec<S> ior;
    fvec<S> fresnel_ior;
    fvec<S> F0;
    fvec<S> anisotropy;
    fvec<S> metallic;
    fvec<S> metal_f0[3];
    fvec<S> metal_f82_b[3];
};

template <int S> struct coat_params_t {
    fvec<S> weight;
    fvec<S> roughness;
    fvec<S> ior;
    fvec<S> F0;
};

template <int S> struct transmission_params_t {
    fvec<S> eta;
    ivec<S> backfacing;
};

template <int S> struct lobe_weights_t {
    fvec<S> diffuse, sheen, specular, clearcoat, refraction;
};

template <int S>
ivec<S> Evaluate_PrincipledNode(const light_sample_t<S> &ls, const ray_data_t<S> &ray, const ivec<S> &mask,
                                const surface_t<S> &surf, const lobe_weights_t<S> &lobe_weights,
                                const diff_params_t<S> &diff, const spec_params_t<S> &spec,
                                const coat_params_t<S> &coat, const transmission_params_t<S> &trans,
                                const fvec<S> &metallic, float transmission, const fvec<S> &N_dot_L,
                                const ivec<S> &mis_mask, const fvec<S> &regularize_alpha, fvec<S> out_col[3],
                                shadow_ray_t<S> &sh_r);
template <int S>
void Sample_PrincipledNode(const pass_settings_t &ps, const ray_data_t<S> &ray, const ivec<S> &mask,
                           const surface_t<S> &surf, const lobe_weights_t<S> &lobe_weights,
                           const diff_params_t<S> &diff, const spec_params_t<S> &spec, const coat_params_t<S> &coat,
                           const transmission_params_t<S> &trans, const fvec<S> &metallic, float transmission,
                           const fvec<S> rand[2], fvec<S> lobe_rand, const fvec<S> &regularize_alpha,
                           ivec<S> &secondary_mask, ray_data_t<S> &new_ray);

// Shade

// The material-bucket body: the chain-aware key resolved the Mix root, so no Mix walk and no runtime
// type dispatch - the arm and the material-conditioned guards are fixed by Bucket (see Constants.inl).
// The key's chain selection weight rides in mws and folds into throughput at the shade terminals.
template <int S, int Bucket>
void ShadeSurface(const pass_settings_t &ps, const float limits[2], eSpatialCacheMode cache_mode,
                  const uint32_t rand_seq[], uint32_t rand_seed, int iteration, const hit_data_t<S> &inter,
                  const ray_data_t<S> &ray, [[maybe_unused]] uint32_t ray_index, const uint32_t mat_indices[],
                  const float mws[], const scene_data_t &sc, const Cpu::TexStorageBase *const tex_atlases[],
                  fvec<S> out_rgba[4], ray_data_t<S> out_secondary_rays[], int *out_secondary_rays_count,
                  shadow_ray_t<S> out_shadow_rays[], int *out_shadow_rays_count, fvec<S> out_base_color[4],
                  fvec<S> out_depth_normals[4]);
// Bodies for the non-material buckets: wide-cone sky miss, area-light hit, and nothing at all.
template <int S>
void ShadeSkySimpleSample(const pass_settings_t &ps, const float limits[2], eSpatialCacheMode cache_mode,
                          const hit_data_t<S> &inter, const ray_data_t<S> &ray, const uint32_t rand_seq[],
                          uint32_t rand_seed, int iteration, const scene_data_t &sc,
                          const Cpu::TexStorageBase *const textures[], fvec<S> out_rgba[4]);
template <int S>
void ShadeAreaLightSample(const float limits[2], eSpatialCacheMode cache_mode, const hit_data_t<S> &inter,
                          const ray_data_t<S> &ray, const uint32_t rand_seq[], uint32_t rand_seed, int iteration,
                          const scene_data_t &sc, const Cpu::TexStorageBase *const textures[], fvec<S> out_rgba[4]);
template <int S> void ShadeZeroSample(fvec<S> out_rgba[4]);
// One compiled variant per bucket: the packet loop + image writes around the bucket-fixed body.
template <int S, int Bucket>
void ShadePrimarySamples(const pass_settings_t &ps, Span<const hit_data_t<S>> inters, Span<const ray_data_t<S>> rays,
                         Span<const uint32_t> mat_indices, Span<const float> mws, const uint32_t rand_seq[],
                         uint32_t rand_seed, int iteration, eSpatialCacheMode cache_mode, const scene_data_t &sc,
                         const Cpu::TexStorageBase *const textures[], ray_data_t<S> *out_secondary_rays,
                         int *out_secondary_rays_count, shadow_ray_t<S> *out_shadow_rays, int *out_shadow_rays_count,
                         int img_w, float mix_factor, color_rgba_t *out_color, color_rgba_t *out_base_color,
                         color_rgba_t *out_depth_normals);
template <int S, int Bucket>
void ShadeSecondarySamples(const pass_settings_t &ps, float clamp_direct, Span<const hit_data_t<S>> inters,
                           Span<const ray_data_t<S>> rays, Span<const uint32_t> mat_indices, Span<const float> mws,
                           const uint32_t rand_seq[], uint32_t rand_seed, int iteration, eSpatialCacheMode cache_mode,
                           const scene_data_t &sc, const Cpu::TexStorageBase *const textures[],
                           ray_data_t<S> *out_secondary_rays, int *out_secondary_rays_count,
                           shadow_ray_t<S> *out_shadow_rays, int *out_shadow_rays_count, int img_w,
                           color_rgba_t *out_color, color_rgba_t *out_base_color, color_rgba_t *out_depth_normals);
template <int S>
void ShadePrimary(const pass_settings_t &ps, Span<const hit_data_t<S>> inters, Span<const ray_data_t<S>> rays,
                  int bucket, Span<const uint32_t> mat_indices, Span<const float> mws, const uint32_t rand_seq[],
                  uint32_t rand_seed, int iteration, eSpatialCacheMode cache_mode, const scene_data_t &sc,
                  const Cpu::TexStorageBase *const textures[], ray_data_t<S> *out_secondary_rays,
                  int *out_secondary_rays_count, shadow_ray_t<S> *out_shadow_rays, int *out_shadow_rays_count,
                  int img_w, float mix_factor, color_rgba_t *out_color, color_rgba_t *out_base_color,
                  color_rgba_t *out_depth_normals);
template <int S>
void ShadeSecondary(const pass_settings_t &ps, float clamp_direct, Span<const hit_data_t<S>> inters,
                    Span<const ray_data_t<S>> rays, int bucket, Span<const uint32_t> mat_indices, Span<const float> mws,
                    const uint32_t rand_seq[], uint32_t rand_seed, int iteration, eSpatialCacheMode cache_mode,
                    const scene_data_t &sc, const Cpu::TexStorageBase *const textures[],
                    ray_data_t<S> *out_secondary_rays, int *out_secondary_rays_count, shadow_ray_t<S> *out_shadow_rays,
                    int *out_shadow_rays_count, int img_w, color_rgba_t *out_color, color_rgba_t *out_base_color,
                    color_rgba_t *out_depth_normal);

template <int S>
void ShadeSky(const pass_settings_t &ps, float limit, Span<const hit_data_t<S>> inters, Span<const ray_data_t<S>> rays,
              const scene_data_t &sc, int iteration, int img_w, color_rgba_t *out_color);

// Radiance caching
template <int S>
void SpatialCacheUpdate(const cache_grid_params_t &params, Span<const hit_data_t<S>> inters,
                        Span<const ray_data_t<S>> rays, Span<cache_data_t> cache_data, const color_rgba_t radiance[],
                        const color_rgba_t depth_normals[], int img_w, Span<uint64_t> entries,
                        Span<packed_cache_voxel_t> voxels_curr);

class SIMDPolicyBase {
  public:
    using RayDataType = ray_data_t<RPSize>;
    using ShadowRayType = shadow_ray_t<RPSize>;
    using HitDataType = hit_data_t<RPSize>;
    using RayHashType = uvec<RPSize>;
    // UNet tensor storage: f16 on aarch64 NEON + AVX512-FP16 (GPU-parity f16 conv); plain x86
    // stays fp32 - F16C is convert-only, f16 walks measured 3-21% slower than fp32 on SKX.
#if defined(RAY_ENABLE_ASM_CONV) && defined(USE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    using tensor_t = uint16_t;
#elif defined(RAY_NEON_FP16_CONV) && defined(__aarch64__)
    using tensor_t = uint16_t;
#elif defined(USE_AVX512_FP16)
    using tensor_t = uint16_t;
#else
    using tensor_t = float;
#endif
    // conv weights+biases element type: f16 exactly where the conv consumers take f16
    using unet_w_t = tensor_t;
    // pass 0/13 staging buffer element type: the asm kernels pack f32->f16 in-kernel, the C++
    // f16 path wants pre-rounded f16 staging
#if defined(RAY_ENABLE_ASM_CONV)
    using unet_stage_t = float;
#else
    using unet_stage_t = tensor_t;
#endif

    // one shade slot is a whole ray packet: bucket ranges are padded to this many lanes
    static constexpr int ray_lanes = RPSize;

  protected:
    static force_inline void GeneratePrimaryRays(const camera_t &cam, const rect_t &r, const int w, const int h,
                                                 const uint32_t rand_seq[], const uint32_t rand_seed,
                                                 const float filter_table[], const int iteration,
                                                 const uint16_t required_samples[],
                                                 aligned_vector<RayDataType> &out_rays,
                                                 aligned_vector<HitDataType> &out_inters) {
        NS::GeneratePrimaryRays<RPDimX, RPDimY>(cam, r, w, h, rand_seq, rand_seed, filter_table, iteration,
                                                required_samples, out_rays, out_inters);
    }

    static force_inline void SampleMeshInTextureSpace(int iteration, int obj_index, int uv_layer, const mesh_t &mesh,
                                                      const mesh_instance_t &mi, const uint32_t *vtx_indices,
                                                      const vertex_t *vertices, const rect_t &r, int w, int h,
                                                      const uint32_t rand_seq[], aligned_vector<RayDataType> &out_rays,
                                                      aligned_vector<HitDataType> &out_inters) {
        NS::SampleMeshInTextureSpace<RPDimX, RPDimY>(iteration, obj_index, uv_layer, mesh, mi, vtx_indices, vertices, r,
                                                     w, h, rand_seq, out_rays, out_inters);
    }

    static force_inline void TraceRays(Span<RayDataType> rays, int min_transp_depth, int max_transp_depth,
                                       const scene_data_t &sc, uint32_t root_index, bool trace_lights,
                                       const Cpu::TexStorageBase *const textures[], const uint32_t rand_seq[],
                                       const uint32_t rand_seed, const int iteration, Span<HitDataType> out_inter) {
        NS::TraceRays<RPSize>(rays, min_transp_depth, max_transp_depth, sc, root_index, trace_lights, textures,
                              rand_seq, rand_seed, iteration, out_inter);
    }

    static force_inline void TraceShadowRays(Span<const ShadowRayType> rays, int max_transp_depth, float clamp_val,
                                             const scene_data_t &sc, uint32_t node_index, const uint32_t rand_seq[],
                                             const uint32_t rand_seed, const int iteration,
                                             const Cpu::TexStorageBase *const textures[], int img_w,
                                             color_rgba_t *out_color) {
        NS::TraceShadowRays<RPSize>(rays, max_transp_depth, clamp_val, sc, node_index, rand_seq, rand_seed, iteration,
                                    textures, img_w, out_color);
    }

    static force_inline int GatherRays(Span<const RayDataType> rays, const uint32_t perm[],
                                       Span<RayDataType> out_rays) {
        return NS::GatherRays<RPSize>(rays, perm, out_rays);
    }

    static force_inline int GatherHits(Span<const HitDataType> inters, const uint32_t perm[],
                                       Span<HitDataType> out_inters) {
        return NS::GatherHits<RPSize>(inters, perm, out_inters);
    }

    static force_inline void ComputeHitBuckets(Span<const HitDataType> inters, Span<const RayDataType> rays,
                                               eSpatialCacheMode cache_mode, const scene_data_t &sc,
                                               const Cpu::TexStorageBase *const textures[], const uint32_t rand_seq[],
                                               const uint32_t rand_seed, const int iteration, uint32_t out_keys[],
                                               float out_mix_weights[], uint32_t out_counts[NUM_SHADING_BUCKETS]) {
        NS::ComputeHitBuckets<RPSize>(inters, rays, cache_mode, sc, textures, rand_seq, rand_seed, iteration, out_keys,
                                      out_mix_weights, out_counts);
    }

    static force_inline int SortRays_CPU(Span<const RayDataType> rays, const float root_min[3],
                                         const float cell_size[3], RayHashType hash_values[], uint32_t scan_values[],
                                         ray_chunk_t chunks[], ray_chunk_t chunks_temp[]) {
        return NS::SortRays_CPU<RPSize>(rays, root_min, cell_size, hash_values, scan_values, chunks, chunks_temp);
    }

    static force_inline int SortRays_GPU(Span<const RayDataType> rays, const float root_min[3],
                                         const float cell_size[3], RayHashType hash_values[], int head_flags[],
                                         uint32_t scan_values[], ray_chunk_t chunks[], ray_chunk_t chunks_temp[],
                                         uint32_t skeleton[]) {
        return NS::SortRays_GPU<RPSize>(rays, root_min, cell_size, hash_values, head_flags, scan_values, chunks,
                                        chunks_temp, skeleton);
    }

    static force_inline void ShadePrimary(const pass_settings_t &ps, Span<const HitDataType> inters,
                                          Span<const RayDataType> rays, int bucket, Span<const uint32_t> mat_indices,
                                          Span<const float> mws, const uint32_t rand_seq[], const uint32_t rand_seed,
                                          const int iteration, const eSpatialCacheMode cache_mode,
                                          const scene_data_t &sc, const Cpu::TexStorageBase *const textures[],
                                          RayDataType *out_secondary_rays, int *out_secondary_rays_count,
                                          ShadowRayType *out_shadow_rays, int *out_shadow_rays_count, int img_w,
                                          float mix_factor, color_rgba_t *out_color, color_rgba_t *out_base_color,
                                          color_rgba_t *out_depth_normal) {
        NS::ShadePrimary<RPSize>(ps, inters, rays, bucket, mat_indices, mws, rand_seq, rand_seed, iteration, cache_mode,
                                 sc, textures, out_secondary_rays, out_secondary_rays_count, out_shadow_rays,
                                 out_shadow_rays_count, img_w, mix_factor, out_color, out_base_color, out_depth_normal);
    }

    static force_inline void
    ShadeSecondary(const pass_settings_t &ps, const float clamp_direct, Span<const HitDataType> inters,
                   Span<const RayDataType> rays, int bucket, Span<const uint32_t> mat_indices, Span<const float> mws,
                   const uint32_t rand_seq[], const uint32_t rand_seed, const int iteration,
                   const eSpatialCacheMode cache_mode, const scene_data_t &sc,
                   const Cpu::TexStorageBase *const textures[], RayDataType *out_secondary_rays,
                   int *out_secondary_rays_count, ShadowRayType *out_shadow_rays, int *out_shadow_rays_count, int img_w,
                   color_rgba_t *out_color, color_rgba_t *out_base_color, color_rgba_t *out_depth_normal) {
        NS::ShadeSecondary<RPSize>(ps, clamp_direct, inters, rays, bucket, mat_indices, mws, rand_seq, rand_seed,
                                   iteration, cache_mode, sc, textures, out_secondary_rays, out_secondary_rays_count,
                                   out_shadow_rays, out_shadow_rays_count, img_w, out_color, out_base_color,
                                   out_depth_normal);
    }

    static force_inline void ShadeSkyPrimary(const pass_settings_t &ps, Span<const HitDataType> inters,
                                             Span<const RayDataType> rays, const scene_data_t &sc, const int iteration,
                                             const int img_w, color_rgba_t *out_color) {
        const float limit = (ps.clamp_direct != 0.0f) ? 3.0f * ps.clamp_direct : FLT_MAX;
        NS::ShadeSky(ps, limit, inters, rays, sc, iteration, img_w, out_color);
    }

    static force_inline void ShadeSkySecondary(const pass_settings_t &ps, const float clamp_direct,
                                               Span<const HitDataType> inters, Span<const RayDataType> rays,
                                               const scene_data_t &sc, const int iteration, const int img_w,
                                               color_rgba_t *out_color) {
        const float limit = (clamp_direct != 0.0f) ? 3.0f * clamp_direct : FLT_MAX;
        NS::ShadeSky(ps, limit, inters, rays, sc, iteration, img_w, out_color);
    }

    static force_inline void SpatialCacheUpdate(const cache_grid_params_t &params, Span<const HitDataType> inters,
                                                Span<const RayDataType> rays, Span<cache_data_t> cache_data,
                                                const color_rgba_t radiance[], const color_rgba_t depth_normals[],
                                                int img_w, Span<uint64_t> entries,
                                                Span<packed_cache_voxel_t> voxels_curr) {
        NS::SpatialCacheUpdate<RPSize>(params, inters, rays, cache_data, radiance, depth_normals, img_w, entries,
                                       voxels_curr);
    }

    template <int InChannels, int OutChannels, int OutPxPitch = OutChannels, ePostOp PostOp = ePostOp::None,
              eActivation Activation = eActivation::ReLU, class TD, class TO, class TW>
    static force_inline void Convolution3x3(const TD data[], const rect_t &rect, const int w, const int h,
                                            const int stride, const TW weights[], const TW biases[], TO output[],
                                            const int output_stride) {
// asm kernels: explicit per-arch branch below so an arch without kernels fails to compile rather
// than bind another arch's family; AVX512-FP16/NEON kernels are GPU-parity (not bit-identical).
#if defined(RAY_ENABLE_ASM_CONV)
#define RAY_ASM_CAT2(a, b) a##b
#define RAY_ASM_CAT(a, b) RAY_ASM_CAT2(a, b)
#if defined(USE_AVX512_FP16)
#define RAY_ASM_CONV_RP 16
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx512_f16)
#elif defined(USE_AVX512)
#define RAY_ASM_CONV_RP 16
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx512)
#elif defined(USE_AVX2)
#define RAY_ASM_CONV_RP 8
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx2)
#elif defined(USE_AVX)
#define RAY_ASM_CONV_RP 8
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx1)
#elif defined(USE_NEON)
#define RAY_ASM_CONV_RP 4
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _neon), _f16)
#elif defined(USE_SSE41)
#define RAY_ASM_CONV_RP 4
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _sse41)
#endif
        // (pass, in, out, pitch) table; pitch == OutChannels except pass 15 (RGB + pad)
#define RAY_ASM_CONV_CASE(n, ic, oc, pitch)                                                                            \
    if constexpr (InChannels == (ic) && OutChannels == (oc) && OutPxPitch == (pitch)) {                                \
        RAY_ASM_CONV(n)(data, rect.x, rect.y, rect.w, rect.h, stride, weights, biases, output, output_stride);         \
        return;                                                                                                        \
    }
        // the generated kernels match each policy's tensor storage (tensor_t: uint16_t on the f16
        // archs, where the _f16 symbol family above is bound; float on AVX1/SSE4.1)
        if constexpr (RPSize == RAY_ASM_CONV_RP && std::is_same_v<TD, tensor_t> && std::is_same_v<TO, tensor_t> &&
                      PostOp == ePostOp::None && Activation == eActivation::ReLU) {
            RAY_ASM_CONV_CASE(5, 80, 96, 96)    // pass 5
            RAY_ASM_CONV_CASE(6, 96, 96, 96)    // passes 6 and 10 (same channel config)
            RAY_ASM_CONV_CASE(8, 112, 112, 112) // pass 8
            RAY_ASM_CONV_CASE(12, 64, 64, 64)   // pass 12
            RAY_ASM_CONV_CASE(14, 64, 32, 32)   // pass 14
        }
        if constexpr (RPSize == RAY_ASM_CONV_RP && std::is_same_v<TD, tensor_t> && std::is_same_v<TO, tensor_t> &&
                      PostOp == ePostOp::Downsample && Activation == eActivation::ReLU) {
            RAY_ASM_CONV_CASE(1, 32, 32, 32) // pass 1
            RAY_ASM_CONV_CASE(2, 32, 48, 48) // pass 2
            RAY_ASM_CONV_CASE(3, 48, 64, 64) // pass 3
            RAY_ASM_CONV_CASE(4, 64, 80, 80) // pass 4
        }
        if constexpr (RPSize == RAY_ASM_CONV_RP && std::is_same_v<TD, tensor_t> && std::is_same_v<TO, float> &&
                      PostOp == ePostOp::HDRTransfer && Activation == eActivation::ReLU) {
            RAY_ASM_CONV_CASE(15, 32, 3, 4) // pass 15 (final output, HDR transfer post-op)
        }
#undef RAY_ASM_CAT2
#undef RAY_ASM_CAT
#undef RAY_ASM_CONV_RP
#undef RAY_ASM_CONV
#undef RAY_ASM_CONV_CASE
#endif
        // C++ f16 kernels exist only with hw NEON f16 (RAY_NEON_FP16_CONV): an f16-tensor policy
        // must bind an asm family or the config is broken. TO deduced (pass 15 ends in float).
        if constexpr (std::is_same_v<TD, float> && std::is_same_v<TO, float>)
            NS::Convolution3x3<RPSize, InChannels, OutChannels, OutPxPitch, PostOp, Activation>(
                data, rect, w, h, stride, weights, biases, output, output_stride);
#if (defined(RAY_NEON_FP16_CONV) || defined(RAY_AVX512_FP16_CONV)) && !defined(RAY_ENABLE_ASM_CONV)
        else if constexpr (std::is_same_v<TD, tensor_t> && std::is_same_v<TW, unet_w_t>)
            NS::Convolution3x3<RPSize, InChannels, OutChannels, OutPxPitch, PostOp, Activation, tensor_t, unet_w_t, TO>(
                data, rect, w, h, stride, weights, biases, output, output_stride);
#endif
        else {
            assert(!"fp16 UNet tensor conv has no matching asm kernel");
            std::abort();
        }
    }

    template <int InChannels1, int InChannels2, int InChannels3, int PxPitch, int OutChannels,
              ePreOp PreOp1 = ePreOp::None, ePreOp PreOp2 = ePreOp::None, ePreOp PreOp3 = ePreOp::None,
              ePostOp PostOp = ePostOp::None, eActivation Activation = eActivation::ReLU, class TO, class TW>
    static force_inline void
    Convolution3x3(const float data1[], const float data2[], const float data3[], const rect_t &rect, const int in_w,
                   const int in_h, const int w, const int h, const int stride, const TW weights[], const TW biases[],
                   TO output[], const int output_stride, aligned_vector<unet_stage_t, 64> &temp_data) {
// pass 0: C++ staging + generated walk over the staged 9-channel buffer (see StageConv3x3). The
// staged buffer is rect-relative (1px halo); the asm kernel addresses data absolutely, so hand it
// the base that maps absolute (x,y) onto the halo: staged + In123 * ((1-ry)*s + (1-rx)).
#if defined(RAY_ENABLE_ASM_CONV)
#define RAY_ASM_CAT2(a, b) a##b
#define RAY_ASM_CAT(a, b) RAY_ASM_CAT2(a, b)
#if defined(USE_AVX512_FP16)
#define RAY_ASM_CONV_RP 16
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx512_f16)
#elif defined(USE_AVX512)
#define RAY_ASM_CONV_RP 16
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx512)
#elif defined(USE_AVX2)
#define RAY_ASM_CONV_RP 8
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx2)
#elif defined(USE_AVX)
#define RAY_ASM_CONV_RP 8
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx1)
#elif defined(USE_NEON)
#define RAY_ASM_CONV_RP 4
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _neon), _f16)
#elif defined(USE_SSE41)
#define RAY_ASM_CONV_RP 4
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _sse41)
#endif
        if constexpr (RPSize == RAY_ASM_CONV_RP && std::is_same_v<TO, tensor_t> && InChannels1 == 3 &&
                      InChannels2 == 3 && InChannels3 == 3 && PxPitch == 4 && OutChannels == 32 &&
                      PreOp1 == ePreOp::HDRTransfer && PreOp2 == ePreOp::None && PreOp3 == ePreOp::PositiveNormalize &&
                      PostOp == ePostOp::None && Activation == eActivation::ReLU) {
            NS::StageConv3x3<InChannels1, InChannels2, InChannels3, PxPitch, PreOp1, PreOp2, PreOp3>(
                data1, data2, data3, rect, in_w, in_h, stride, temp_data);
            const int In123 = InChannels1 + InChannels2 + InChannels3, s123 = rect.w + 2;
            const float *staged = temp_data.data() + In123 * ((1 - rect.y) * s123 + (1 - rect.x));
            RAY_ASM_CONV(0)(staged, rect.x, rect.y, rect.w, rect.h, s123, weights, biases, output, output_stride);
            return;
        }
#undef RAY_ASM_CAT2
#undef RAY_ASM_CAT
#undef RAY_ASM_CONV_RP
#undef RAY_ASM_CONV
#endif
        // inputs are always the C++-staged buffer (float, or pre-rounded f16 in the C++ f16 mode);
        // only the output tensor type varies
        if constexpr (std::is_same_v<TO, float>)
            NS::Convolution3x3<RPSize, InChannels1, InChannels2, InChannels3, PxPitch, OutChannels, PreOp1, PreOp2,
                               PreOp3, PostOp, Activation>(data1, data2, data3, rect, in_w, in_h, w, h, stride, weights,
                                                           biases, output, output_stride, temp_data);
#if (defined(RAY_NEON_FP16_CONV) || defined(RAY_AVX512_FP16_CONV)) && !defined(RAY_ENABLE_ASM_CONV)
        else if constexpr (std::is_same_v<TO, tensor_t> && std::is_same_v<TW, unet_w_t>)
            NS::Convolution3x3<RPSize, InChannels1, InChannels2, InChannels3, PxPitch, OutChannels, PreOp1, PreOp2,
                               PreOp3, PostOp, Activation, unet_w_t, tensor_t, unet_stage_t>(
                data1, data2, data3, rect, in_w, in_h, w, h, stride, weights, biases, output, output_stride, temp_data);
#endif
        else {
            assert(!"fp16 UNet tensor conv has no matching asm kernel");
            std::abort();
        }
    }

    template <int InChannels1, int InChannels2, int OutChannels, ePreOp PreOp1 = ePreOp::None,
              ePostOp PostOp = ePostOp::None, eActivation Activation = eActivation::ReLU, class TD, class TO, class TW>
    static force_inline void ConvolutionConcat3x3(const TD data1[], const TD data2[], const rect_t &rect, const int w,
                                                  const int h, const int stride1, const int stride2, const TW weights[],
                                                  const TW biases[], TO output[], const int output_stride) {
// asm kernels: explicit per-arch branch below so an arch without kernels fails to compile rather
// than bind another arch's family; AVX512-FP16/NEON kernels are GPU-parity (not bit-identical).
#if defined(RAY_ENABLE_ASM_CONV)
#define RAY_ASM_CAT2(a, b) a##b
#define RAY_ASM_CAT(a, b) RAY_ASM_CAT2(a, b)
#if defined(USE_AVX512_FP16)
#define RAY_ASM_CONV_RP 16
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx512_f16)
#elif defined(USE_AVX512)
#define RAY_ASM_CONV_RP 16
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx512)
#elif defined(USE_AVX2)
#define RAY_ASM_CONV_RP 8
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx2)
#elif defined(USE_AVX)
#define RAY_ASM_CONV_RP 8
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx1)
#elif defined(USE_NEON)
#define RAY_ASM_CONV_RP 4
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _neon), _f16)
#elif defined(USE_SSE41)
#define RAY_ASM_CONV_RP 4
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _sse41)
#endif
        // (pass, in1, in2, out) table; only the Upsample-concat denoise passes have asm kernels
#define RAY_ASM_CC2_CASE(n, ic1, ic2, oc)                                                                              \
    if constexpr (InChannels1 == (ic1) && InChannels2 == (ic2) && OutChannels == (oc)) {                               \
        RAY_ASM_CONV(n)(data1, data2, rect.x, rect.y, rect.w, rect.h, stride1, stride2, weights, biases, output,       \
                        output_stride);                                                                                \
        return;                                                                                                        \
    }
        if constexpr (RPSize == RAY_ASM_CONV_RP && std::is_same_v<TD, tensor_t> && std::is_same_v<TO, tensor_t> &&
                      PreOp1 == ePreOp::Upsample && PostOp == ePostOp::None && Activation == eActivation::ReLU) {
            RAY_ASM_CC2_CASE(7, 96, 64, 112) // pass 7
            RAY_ASM_CC2_CASE(9, 112, 48, 96) // pass 9
            RAY_ASM_CC2_CASE(11, 96, 32, 64) // pass 11
        }
#undef RAY_ASM_CAT2
#undef RAY_ASM_CAT
#undef RAY_ASM_CONV_RP
#undef RAY_ASM_CONV
#undef RAY_ASM_CC2_CASE
#endif
        if constexpr (std::is_same_v<TD, float> && std::is_same_v<TO, float>)
            NS::ConvolutionConcat3x3<RPSize, InChannels1, InChannels2, OutChannels, PreOp1, PostOp, Activation>(
                data1, data2, rect, w, h, stride1, stride2, weights, biases, output, output_stride);
#if (defined(RAY_NEON_FP16_CONV) || defined(RAY_AVX512_FP16_CONV)) && !defined(RAY_ENABLE_ASM_CONV)
        else if constexpr (std::is_same_v<TD, tensor_t> && std::is_same_v<TO, tensor_t> && std::is_same_v<TW, unet_w_t>)
            NS::ConvolutionConcat3x3<RPSize, InChannels1, InChannels2, OutChannels, PreOp1, PostOp, Activation,
                                     tensor_t, tensor_t, unet_w_t, tensor_t>(data1, data2, rect, w, h, stride1, stride2,
                                                                             weights, biases, output, output_stride);
#endif
        else {
            assert(!"fp16 UNet tensor conv has no matching asm kernel");
            std::abort();
        }
    }

    template <int InChannels1, int InChannels2, int InChannels3, int InChannels4, int PxPitch2, int OutChannels,
              ePreOp PreOp1 = ePreOp::None, ePreOp PreOp2 = ePreOp::None, ePreOp PreOp3 = ePreOp::None,
              ePreOp PreOp4 = ePreOp::None, ePostOp PostOp = ePostOp::None, eActivation Activation = eActivation::ReLU,
              class TD, class TO, class TW>
    static force_inline void
    ConvolutionConcat3x3(const TD data1[], const float data2[], const float data3[], const float data4[],
                         const rect_t &rect, const int w, const int h, const int w2, const int h2, const int stride1,
                         const int stride2, const TW weights[], const TW biases[], TO output[], const int output_stride,
                         aligned_vector<unet_stage_t, 64> &temp_data) {
// pass 13: C++ staging of the three aux inputs + generated concat walk (data1 with Upsample
// addressing + the staged 9-channel buffer via the absolute base pointer, see the pass-0 hook).
#if defined(RAY_ENABLE_ASM_CONV)
#define RAY_ASM_CAT2(a, b) a##b
#define RAY_ASM_CAT(a, b) RAY_ASM_CAT2(a, b)
#if defined(USE_AVX512_FP16)
#define RAY_ASM_CONV_RP 16
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx512_f16)
#elif defined(USE_AVX512)
#define RAY_ASM_CONV_RP 16
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx512)
#elif defined(USE_AVX2)
#define RAY_ASM_CONV_RP 8
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx2)
#elif defined(USE_AVX)
#define RAY_ASM_CONV_RP 8
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _avx1)
#elif defined(USE_NEON)
#define RAY_ASM_CONV_RP 4
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _neon), _f16)
#elif defined(USE_SSE41)
#define RAY_ASM_CONV_RP 4
#define RAY_ASM_CONV(n) RAY_ASM_CAT(RAY_ASM_CAT(ray_conv, n), _sse41)
#endif
        if constexpr (RPSize == RAY_ASM_CONV_RP && std::is_same_v<TD, tensor_t> && std::is_same_v<TO, tensor_t> &&
                      InChannels1 == 64 && InChannels2 == 3 && InChannels3 == 3 && InChannels4 == 3 && PxPitch2 == 4 &&
                      OutChannels == 64 && PreOp1 == ePreOp::Upsample && PostOp == ePostOp::None &&
                      Activation == eActivation::ReLU) {
            NS::StageConvConcat3x3<InChannels2, InChannels3, InChannels4, PxPitch2, PreOp2, PreOp3, PreOp4>(
                data2, data3, data4, rect, w2, h2, stride2, temp_data);
            const int In234 = InChannels2 + InChannels3 + InChannels4, s234 = rect.w + 2;
            const float *staged = temp_data.data() + In234 * ((1 - rect.y) * s234 + (1 - rect.x));
            RAY_ASM_CONV(13)(data1, staged, rect.x, rect.y, rect.w, rect.h, stride1, s234, weights, biases, output,
                             output_stride);
            return;
        }
#undef RAY_ASM_CAT2
#undef RAY_ASM_CAT
#undef RAY_ASM_CONV_RP
#undef RAY_ASM_CONV
#endif
        if constexpr (std::is_same_v<TD, float> && std::is_same_v<TO, float>)
            NS::ConvolutionConcat3x3<RPSize, InChannels1, InChannels2, InChannels3, InChannels4, PxPitch2, OutChannels,
                                     PreOp1, PreOp2, PreOp3, PreOp4, PostOp, Activation>(
                data1, data2, data3, data4, rect, w, h, w2, h2, stride1, stride2, weights, biases, output,
                output_stride, temp_data);
#if (defined(RAY_NEON_FP16_CONV) || defined(RAY_AVX512_FP16_CONV)) && !defined(RAY_ENABLE_ASM_CONV)
        else if constexpr (std::is_same_v<TD, tensor_t> && std::is_same_v<TO, tensor_t> && std::is_same_v<TW, unet_w_t>)
            NS::ConvolutionConcat3x3<RPSize, InChannels1, InChannels2, InChannels3, InChannels4, PxPitch2, OutChannels,
                                     PreOp1, PreOp2, PreOp3, PreOp4, PostOp, Activation, tensor_t, unet_w_t, tensor_t,
                                     unet_stage_t>(data1, data2, data3, data4, rect, w, h, w2, h2, stride1, stride2,
                                                   weights, biases, output, output_stride, temp_data);
#endif
        else {
            assert(!"fp16 UNet tensor conv has no matching asm kernel");
            std::abort();
        }
    }

    static force_inline void ClearBorders(const rect_t &rect, int w, int h, bool downscaled, int out_channels,
                                          tensor_t output[]) {
        NS::ClearBorders(rect, w, h, downscaled, out_channels, output);
    }
};
} // namespace NS
} // namespace Ray

///////////////////////////////////////////////////////////////////////////////////////////////////

#include <cassert>

namespace Ray {
namespace NS {
template <int S> force_inline fvec<S> safe_sqrt(const fvec<S> &a) { return sqrt(max(a, 0.0f)); }

template <int S> force_inline void safe_normalize(fvec<S> v[3]) {
    fvec<S> l = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    // load-bearing: mask-off lanes keep their values; l's eps stub prevents 0/0 on degenerate vectors
    const fvec<S> mask = (l != 0.0f);
    where(~mask, l) = FLT_EPS;

    where(mask, v[0]) /= l;
    where(mask, v[1]) /= l;
    where(mask, v[2]) /= l;
}

template <int S> force_inline fvec<S> safe_sqrtf(const fvec<S> &f) { return sqrt(max(f, 0.0f)); }

#define sqr(x) ((x) * (x))

#define _dot(x, y) ((x)[0] * (y)[0] + (x)[1] * (y)[1] + (x)[2] * (y)[2])

template <int S>
force_inline ivec<S> IntersectTri(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                                  const tri_accel_t &tri, uint32_t prim_index, hit_data_t<S> &inter) {
    const fvec<S> det = _dot(rd, tri.n_plane);
    const fvec<S> dett = tri.n_plane[3] - _dot(ro, tri.n_plane);

    const ivec<S> imask = simd_cast(dett >= 0.0f) != simd_cast(det * inter.t - dett >= 0.0f);
    if (imask.all_zeros()) {
        return ivec<S>{0};
    }

    const fvec<S> p[3] = {det * ro[0] + dett * rd[0], det * ro[1] + dett * rd[1], det * ro[2] + dett * rd[2]};
    const fvec<S> detu = _dot(p, tri.u_plane) + det * tri.u_plane[3];
    const ivec<S> imask1 = simd_cast(detu >= 0.0f) != simd_cast(det - detu >= 0.0f);
    if (imask1.all_zeros()) {
        return ivec<S>{0};
    }

    const fvec<S> detv = _dot(p, tri.v_plane) + det * tri.v_plane[3];
    const ivec<S> imask2 = simd_cast(detv >= 0.0f) != simd_cast(det - detu - detv >= 0.0f);
    if (imask2.all_zeros()) {
        return ivec<S>{0};
    }

    const fvec<S> rdet = 1.0f / det;
    const fvec<S> t = dett * rdet;

    const fvec<S> bar_u = detu * rdet;
    const fvec<S> bar_v = detv * rdet;

    const fvec<S> &fmask = simd_cast(imask);

    where(imask, inter.prim_index) = ivec<S>{reinterpret_cast<const int &>(prim_index)};
    where(fmask, inter.t) = t;
    where(fmask, inter.u) = bar_u;
    where(fmask, inter.v) = bar_v;

    return imask;
}

#undef _dot

template <int S>
force_inline bool IntersectTri(const float o[3], const float d[3], int i, const tri_accel_t &tri,
                               const uint32_t prim_index, hit_data_t<S> &inter) {
#define _sign_of(f) (((f) >= 0) ? 1 : -1)
#define _dot(x, y) ((x)[0] * (y)[0] + (x)[1] * (y)[1] + (x)[2] * (y)[2])

    const float det = _dot(d, tri.n_plane);
    const float dett = tri.n_plane[3] - _dot(o, tri.n_plane);
    if (_sign_of(dett) != _sign_of(det * inter.t[i] - dett)) {
        return false;
    }

    const float p[3] = {det * o[0] + dett * d[0], det * o[1] + dett * d[1], det * o[2] + dett * d[2]};

    const float detu = _dot(p, tri.u_plane) + det * tri.u_plane[3];
    if (_sign_of(detu) != _sign_of(det - detu)) {
        return false;
    }

    const float detv = _dot(p, tri.v_plane) + det * tri.v_plane[3];
    if (_sign_of(detv) != _sign_of(det - detu - detv)) {
        return false;
    }

    const float rdet = (1.0f / det);
    const float t = dett * rdet;

    if (t > 0.0f && t < inter.t[i]) {
        inter.prim_index[i] = (det < 0.0f) ? int(prim_index) : -int(prim_index) - 1;
        inter.t[i] = t;
        inter.u[i] = detu * rdet;
        inter.v[i] = detv * rdet;

        return true;
    }

    return false;

#undef _dot
#undef _sign_of
}

template <int S>
bool IntersectTri(const float ro[3], const float rd[3], const mtri_accel_t &tri, const uint32_t prim_index,
                  int &inter_prim_index, float &inter_t, float &inter_u, float &inter_v) {
    ivec<S> _mask = 0, _prim_index = 0;
    fvec<S> _t = inter_t, _u = 0.0f, _v = 0.0f;

    for (int i = 0; i < 8; i += S) {
        const fvec<S> det = rd[0] * fvec<S>{&tri.n_plane[0][i], vector_aligned} +
                            rd[1] * fvec<S>{&tri.n_plane[1][i], vector_aligned} +
                            rd[2] * fvec<S>{&tri.n_plane[2][i], vector_aligned};
        const fvec<S> dett =
            fvec<S>{&tri.n_plane[3][i], vector_aligned} - ro[0] * fvec<S>{&tri.n_plane[0][i], vector_aligned} -
            ro[1] * fvec<S>{&tri.n_plane[1][i], vector_aligned} - ro[2] * fvec<S>{&tri.n_plane[2][i], vector_aligned};

        // compare sign bits
        ivec<S> is_active_lane = ~srai(simd_cast(dett ^ (det * _t - dett)), 31);
        if (is_active_lane.all_zeros()) {
            continue;
        }

        const fvec<S> p[3] = {det * ro[0] + dett * rd[0], det * ro[1] + dett * rd[1], det * ro[2] + dett * rd[2]};

        const fvec<S> detu =
            p[0] * fvec<S>{&tri.u_plane[0][i], vector_aligned} + p[1] * fvec<S>{&tri.u_plane[1][i], vector_aligned} +
            p[2] * fvec<S>{&tri.u_plane[2][i], vector_aligned} + det * fvec<S>{&tri.u_plane[3][i], vector_aligned};

        // compare sign bits
        is_active_lane &= ~srai(simd_cast(detu ^ (det - detu)), 31);
        if (is_active_lane.all_zeros()) {
            continue;
        }

        const fvec<S> detv =
            p[0] * fvec<S>{&tri.v_plane[0][i], vector_aligned} + p[1] * fvec<S>{&tri.v_plane[1][i], vector_aligned} +
            p[2] * fvec<S>{&tri.v_plane[2][i], vector_aligned} + det * fvec<S>{&tri.v_plane[3][i], vector_aligned};

        // compare sign bits
        is_active_lane &= ~srai(simd_cast(detv ^ (det - detu - detv)), 31);
        if (is_active_lane.all_zeros()) {
            continue;
        }

        // det == 0 => lane inactive, but the products below still evaluate: inf denom kills dett * inf INVALID
        const fvec<S> rdet = fvec<S>{1.0f} / select(det != 0.0f, det, fvec<S>{INFINITY});

        ivec<S> prim = -(int(prim_index) + ivec<S>{&ascending_counter[i], vector_aligned}) - 1;
        where(det < 0.0f, prim) = int(prim_index) + ivec<S>{&ascending_counter[i], vector_aligned};

        _mask |= is_active_lane;
        where(is_active_lane, _prim_index) = prim;
        where(is_active_lane, _t) = dett * rdet;
        where(is_active_lane, _u) = detu * rdet;
        where(is_active_lane, _v) = detv * rdet;
    }

    long mask = _mask.movemask();
    if (!mask) {
        return false;
    }

    const long i1 = GetFirstBit(mask);
    mask = ClearBit(mask, i1);

    long min_i = i1;
    inter_prim_index = _prim_index[i1];
    inter_t = _t[i1];
    inter_u = _u[i1];
    inter_v = _v[i1];

    if (mask == 0) { // Only one triangle was hit
        return true;
    }

    do {
        const long i2 = GetFirstBit(mask);
        mask = ClearBit(mask, i2);

        if (_t[i2] < _t[min_i]) {
            inter_prim_index = _prim_index[i2];
            inter_t = _t[i2];
            inter_u = _u[i2];
            inter_v = _v[i2];
            min_i = i2;
        }
    } while (mask != 0);

    return true;
}

template <>
bool IntersectTri<16>(const float ro[3], const float rd[3], const mtri_accel_t &tri, const uint32_t prim_index,
                      int &inter_prim_index, float &inter_t, float &inter_u, float &inter_v) {
    ivec<8> _mask = 0, _prim_index = 0;
    fvec<8> _t = inter_t, _u = 0.0f, _v = 0.0f;

    { // intersect 8 triangles
        const fvec<8> det = rd[0] * fvec<8>{&tri.n_plane[0][0], vector_aligned} +
                            rd[1] * fvec<8>{&tri.n_plane[1][0], vector_aligned} +
                            rd[2] * fvec<8>{&tri.n_plane[2][0], vector_aligned};
        const fvec<8> dett =
            fvec<8>{&tri.n_plane[3][0], vector_aligned} - ro[0] * fvec<8>{&tri.n_plane[0][0], vector_aligned} -
            ro[1] * fvec<8>{&tri.n_plane[1][0], vector_aligned} - ro[2] * fvec<8>{&tri.n_plane[2][0], vector_aligned};

        // compare sign bits
        ivec<8> is_active_lane = ~srai(simd_cast(dett ^ (det * _t - dett)), 31);
        if (!is_active_lane.all_zeros()) {
            const fvec<8> p[3] = {det * ro[0] + dett * rd[0], det * ro[1] + dett * rd[1], det * ro[2] + dett * rd[2]};

            const fvec<8> detu = p[0] * fvec<8>{&tri.u_plane[0][0], vector_aligned} +
                                 p[1] * fvec<8>{&tri.u_plane[1][0], vector_aligned} +
                                 p[2] * fvec<8>{&tri.u_plane[2][0], vector_aligned} +
                                 det * fvec<8>{&tri.u_plane[3][0], vector_aligned};

            // compare sign bits
            is_active_lane &= ~srai(simd_cast(detu ^ (det - detu)), 31);
            if (!is_active_lane.all_zeros()) {
                const fvec<8> detv = p[0] * fvec<8>{&tri.v_plane[0][0], vector_aligned} +
                                     p[1] * fvec<8>{&tri.v_plane[1][0], vector_aligned} +
                                     p[2] * fvec<8>{&tri.v_plane[2][0], vector_aligned} +
                                     det * fvec<8>{&tri.v_plane[3][0], vector_aligned};

                // compare sign bits
                is_active_lane &= ~srai(simd_cast(detv ^ (det - detu - detv)), 31);
                if (!is_active_lane.all_zeros()) {
                    // det == 0 => lane inactive, but the products below still evaluate: inf denom kills INVALID
                    const fvec<8> rdet = fvec<8>{1.0f} / select(det != 0.0f, det, fvec<8>{INFINITY});

                    ivec<8> prim = -(int(prim_index) + ivec<8>{&ascending_counter[0], vector_aligned}) - 1;
                    where(det < 0.0f, prim) = int(prim_index) + ivec<8>{&ascending_counter[0], vector_aligned};

                    _mask |= is_active_lane;
                    where(is_active_lane, _prim_index) = prim;
                    where(is_active_lane, _t) = dett * rdet;
                    where(is_active_lane, _u) = detu * rdet;
                    where(is_active_lane, _v) = detv * rdet;
                }
            }
        }
    }

    long mask = _mask.movemask();
    if (!mask) {
        return false;
    }

    const long i1 = GetFirstBit(mask);
    mask = ClearBit(mask, i1);

    long min_i = i1;
    inter_prim_index = _prim_index[i1];
    inter_t = _t[i1];
    inter_u = _u[i1];
    inter_v = _v[i1];

    if (mask == 0) { // Only one triangle was hit
        return true;
    }

    do {
        const long i2 = GetFirstBit(mask);
        mask = ClearBit(mask, i2);

        if (_t[i2] < _t[min_i]) {
            inter_prim_index = _prim_index[i2];
            inter_t = _t[i2];
            inter_u = _u[i2];
            inter_v = _v[i2];
            min_i = i2;
        }
    } while (mask != 0);

    return true;
}

template <int S>
force_inline ivec<S> bbox_test(const fvec<S> o[3], const fvec<S> inv_d[3], const fvec<S> &t, const float _bbox_min[3],
                               const float _bbox_max[3]) {
    fvec<S> low, high, tmin, tmax;

    low = inv_d[0] * (_bbox_min[0] - o[0]);
    high = inv_d[0] * (_bbox_max[0] - o[0]);
    tmin = min(low, high);
    tmax = max(low, high);

    low = inv_d[1] * (_bbox_min[1] - o[1]);
    high = inv_d[1] * (_bbox_max[1] - o[1]);
    tmin = max(tmin, min(low, high));
    tmax = min(tmax, max(low, high));

    low = inv_d[2] * (_bbox_min[2] - o[2]);
    high = inv_d[2] * (_bbox_max[2] - o[2]);
    tmin = max(tmin, min(low, high));
    tmax = min(tmax, max(low, high));
    tmax *= 1.00000024f;

    const fvec<S> mask = (tmin <= tmax) & (tmin <= t) & (tmax > 0.0f);
    return reinterpret_cast<const ivec<S> &>(mask);
}

template <int S>
force_inline ivec<S> bbox_test_fma(const fvec<S> inv_d[3], const fvec<S> inv_d_o[3], const fvec<S> &t,
                                   const float _bbox_min[3], const float _bbox_max[3]) {
    fvec<S> low, high, tmin, tmax;

    low = fmsub(inv_d[0], _bbox_min[0], inv_d_o[0]);
    high = fmsub(inv_d[0], _bbox_max[0], inv_d_o[0]);
    tmin = min(low, high);
    tmax = max(low, high);

    low = fmsub(inv_d[1], _bbox_min[1], inv_d_o[1]);
    high = fmsub(inv_d[1], _bbox_max[1], inv_d_o[1]);
    tmin = max(tmin, min(low, high));
    tmax = min(tmax, max(low, high));

    low = fmsub(inv_d[2], _bbox_min[2], inv_d_o[2]);
    high = fmsub(inv_d[2], _bbox_max[2], inv_d_o[2]);
    tmin = max(tmin, min(low, high));
    tmax = min(tmax, max(low, high));
    tmax *= 1.00000024f;

    fvec<S> mask = (tmin <= tmax) & (tmin <= t) & (tmax > 0.0f);

    return simd_cast(mask);
}

template <int S>
force_inline void bbox_test_oct(const float inv_d[3], const float inv_d_o[3], const float t, const fvec<S> bbox_min[3],
                                const fvec<S> bbox_max[3], ivec<S> &out_mask, fvec<S> &out_dist) {
    fvec<S> low, high, tmin, tmax;

    low = fmsub(inv_d[0], bbox_min[0], inv_d_o[0]);
    high = fmsub(inv_d[0], bbox_max[0], inv_d_o[0]);
    tmin = min(low, high);
    tmax = max(low, high);

    low = fmsub(inv_d[1], bbox_min[1], inv_d_o[1]);
    high = fmsub(inv_d[1], bbox_max[1], inv_d_o[1]);
    tmin = max(tmin, min(low, high));
    tmax = min(tmax, max(low, high));

    low = fmsub(inv_d[2], bbox_min[2], inv_d_o[2]);
    high = fmsub(inv_d[2], bbox_max[2], inv_d_o[2]);
    tmin = max(tmin, min(low, high));
    tmax = min(tmax, max(low, high));
    tmax *= 1.00000024f;

    const fvec<S> fmask = (tmin <= tmax) & (tmin <= t) & (tmax > 0.0f);
    out_mask = reinterpret_cast<const ivec<S> &>(fmask);
    out_dist = tmin;
}

template <int S>
force_inline long bbox_test_oct(const float inv_d[3], const float inv_d_o[3], const float t, const float bbox_min[3][8],
                                const float bbox_max[3][8], float out_dist[8]) {
    fvec<S> low, high, tmin, tmax;
    long res = 0;

    static const int LanesCount = (8 / S);

    UNROLLED_FOR_R(i, LanesCount, {
        low = fmsub(inv_d[0], fvec<S>{&bbox_min[0][S * i], vector_aligned}, inv_d_o[0]);
        high = fmsub(inv_d[0], fvec<S>{&bbox_max[0][S * i], vector_aligned}, inv_d_o[0]);
        tmin = min(low, high);
        tmax = max(low, high);

        low = fmsub(inv_d[1], fvec<S>{&bbox_min[1][S * i], vector_aligned}, inv_d_o[1]);
        high = fmsub(inv_d[1], fvec<S>{&bbox_max[1][S * i], vector_aligned}, inv_d_o[1]);
        tmin = max(tmin, min(low, high));
        tmax = min(tmax, max(low, high));

        low = fmsub(inv_d[2], fvec<S>{&bbox_min[2][S * i], vector_aligned}, inv_d_o[2]);
        high = fmsub(inv_d[2], fvec<S>{&bbox_max[2][S * i], vector_aligned}, inv_d_o[2]);
        tmin = max(tmin, min(low, high));
        tmax = min(tmax, max(low, high));
        tmax *= 1.00000024f;

        const fvec<S> fmask = (tmin <= tmax) & (tmin <= t) & (tmax > 0.0f);
        res <<= S;
        res |= simd_cast(fmask).movemask();
        tmin.store_to(&out_dist[S * i], vector_aligned);
    })

    return res;
}

template <>
force_inline long bbox_test_oct<16>(const float inv_d[3], const float inv_d_o[3], const float t,
                                    const float bbox_min[3][8], const float bbox_max[3][8], float out_dist[8]) {
    fvec<8> low = fmsub(inv_d[0], fvec<8>{&bbox_min[0][0], vector_aligned}, inv_d_o[0]);
    fvec<8> high = fmsub(inv_d[0], fvec<8>{&bbox_max[0][0], vector_aligned}, inv_d_o[0]);
    fvec<8> tmin = min(low, high);
    fvec<8> tmax = max(low, high);

    low = fmsub(inv_d[1], fvec<8>{&bbox_min[1][0], vector_aligned}, inv_d_o[1]);
    high = fmsub(inv_d[1], fvec<8>{&bbox_max[1][0], vector_aligned}, inv_d_o[1]);
    tmin = max(tmin, min(low, high));
    tmax = min(tmax, max(low, high));

    low = fmsub(inv_d[2], fvec<8>{&bbox_min[2][0], vector_aligned}, inv_d_o[2]);
    high = fmsub(inv_d[2], fvec<8>{&bbox_max[2][0], vector_aligned}, inv_d_o[2]);
    tmin = max(tmin, min(low, high));
    tmax = min(tmax, max(low, high));
    tmax *= 1.00000024f;

    const fvec<8> fmask = (tmin <= tmax) & (tmin <= t) & (tmax > 0.0f);

    long res = simd_cast(fmask).movemask();
    tmin.store_to(&out_dist[0], vector_aligned);

    return res;
}

template <int S>
force_inline void bbox_test_oct(const float p[3], const fvec<S> bbox_min[3], const fvec<S> bbox_max[3],
                                ivec<S> &out_mask) {
    const fvec<S> mask = (bbox_min[0] < p[0]) & (bbox_max[0] > p[0]) & (bbox_min[1] < p[1]) & (bbox_max[1] > p[1]) &
                         (bbox_min[2] < p[2]) & (bbox_max[2] > p[2]);
    out_mask = simd_cast(mask);
}

template <int S>
force_inline long bbox_test_oct(const float p[3], const float bbox_min[3][8], const float bbox_max[3][8]) {
    long res = 0;

    static const int LanesCount = (8 / S);

    UNROLLED_FOR_R(i, LanesCount, {
        const fvec<S> fmask = (fvec<S>{&bbox_min[0][S * i], vector_aligned} <= p[0]) &
                              (fvec<S>{&bbox_max[0][S * i], vector_aligned} >= p[0]) &
                              (fvec<S>{&bbox_min[1][S * i], vector_aligned} <= p[1]) &
                              (fvec<S>{&bbox_max[1][S * i], vector_aligned} >= p[1]) &
                              (fvec<S>{&bbox_min[2][S * i], vector_aligned} <= p[2]) &
                              (fvec<S>{&bbox_max[2][S * i], vector_aligned} >= p[2]);

        res <<= S;
        res |= simd_cast(fmask).movemask();
    })

    return res;
}

template <>
force_inline long bbox_test_oct<16>(const float p[3], const float bbox_min[3][8], const float bbox_max[3][8]) {
    const fvec<8> fmask =
        (fvec<8>{&bbox_min[0][0], vector_aligned} <= p[0]) & (fvec<8>{&bbox_max[0][0], vector_aligned} >= p[0]) &
        (fvec<8>{&bbox_min[1][0], vector_aligned} <= p[1]) & (fvec<8>{&bbox_max[1][0], vector_aligned} >= p[1]) &
        (fvec<8>{&bbox_min[2][0], vector_aligned} <= p[2]) & (fvec<8>{&bbox_max[2][0], vector_aligned} >= p[2]);
    return simd_cast(fmask).movemask();
}

force_inline bool bbox_test(const float inv_d[3], const float inv_do[3], const float t, const float bbox_min[3],
                            const float bbox_max[3]) {
    float lo_x = inv_d[0] * bbox_min[0] - inv_do[0];
    float hi_x = inv_d[0] * bbox_max[0] - inv_do[0];
    if (lo_x > hi_x) {
        const float tmp = lo_x;
        lo_x = hi_x;
        hi_x = tmp;
    }

    float lo_y = inv_d[1] * bbox_min[1] - inv_do[1];
    float hi_y = inv_d[1] * bbox_max[1] - inv_do[1];
    if (lo_y > hi_y) {
        const float tmp = lo_y;
        lo_y = hi_y;
        hi_y = tmp;
    }

    float lo_z = inv_d[2] * bbox_min[2] - inv_do[2];
    float hi_z = inv_d[2] * bbox_max[2] - inv_do[2];
    if (lo_z > hi_z) {
        const float tmp = lo_z;
        lo_z = hi_z;
        hi_z = tmp;
    }

    float tmin = lo_x > lo_y ? lo_x : lo_y;
    if (lo_z > tmin) {
        tmin = lo_z;
    }
    float tmax = hi_x < hi_y ? hi_x : hi_y;
    if (hi_z < tmax) {
        tmax = hi_z;
    }
    tmax *= 1.00000024f;

    return tmin <= tmax && tmin <= t && tmax > 0;
}

template <int S>
force_inline ivec<S> bbox_test(const fvec<S> p[3], const float _bbox_min[3], const float _bbox_max[3]) {
    const fvec<S> mask = (p[0] > _bbox_min[0]) & (p[0] < _bbox_max[0]) & (p[1] > _bbox_min[1]) & (p[1] < _bbox_max[1]) &
                         (p[2] > _bbox_min[2]) & (p[2] < _bbox_max[2]);
    return reinterpret_cast<const ivec<S> &>(mask);
}

template <int S>
force_inline ivec<S> bbox_test(const fvec<S> o[3], const fvec<S> inv_d[3], const fvec<S> &t, const bvh_node_t &node) {
    return bbox_test(o, inv_d, t, node.bbox_min, node.bbox_max);
}

template <int S>
force_inline ivec<S> bbox_test_fma(const fvec<S> inv_d[3], const fvec<S> inv_d_o[3], const fvec<S> &t,
                                   const bvh_node_t &node) {
    return bbox_test_fma(inv_d, inv_d_o, t, node.bbox_min, node.bbox_max);
}

template <int S> force_inline ivec<S> bbox_test(const fvec<S> p[3], const bvh_node_t &node) {
    return bbox_test(p, node.bbox_min, node.bbox_max);
}

template <int S>
force_inline uint32_t near_child(const fvec<S> rd[3], const ivec<S> &ray_mask, const bvh_node_t &node) {
    const fvec<S> dir_neg_fmask = rd[node.prim_count >> 30] < 0.0f;
    const auto dir_neg_imask = reinterpret_cast<const ivec<S> &>(dir_neg_fmask);
    if (dir_neg_imask.all_zeros(ray_mask)) {
        return node.left_child;
    } else {
        assert(and_not(dir_neg_imask, ray_mask).all_zeros());
        return (node.right_child & RIGHT_CHILD_BITS);
    }
}

force_inline uint32_t other_child(const bvh_node_t &node, uint32_t cur_child) {
    return node.left_child == cur_child ? (node.right_child & RIGHT_CHILD_BITS) : node.left_child;
}

force_inline bool is_leaf_node(const bvh_node_t &node) { return (node.prim_index & LEAF_NODE_BIT) != 0; }
force_inline bool is_leaf_node(const wbvh_node_t &node) { return (node.child[0] & LEAF_NODE_BIT) != 0; }

template <int S> force_inline ivec<S> load_cwbvh_bytes(const uint8_t *p) {
    if constexpr (S >= 8) {
        return ivec<S>::load_u8x8(p);
    } else {
        return ivec<S>::load_u8x4(p);
    }
}

template <int S> force_inline ivec<S> load_cwbvh_halfs(const uint16_t *p) {
    if constexpr (S >= 8) {
        return ivec<S>::load_u16x8(p);
    } else {
        return ivec<S>::load_u16x4(p);
    }
}

// Reconstruct 2^e by placing e into the float exponent field (CWBVH paper trick)
force_inline float pow2FromExp(int e) {
    const int bits = (e + 127) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// Compressed traversal stack entry (CWBVH paper): entry = (child_base, pending internal hits in
// visit order at bits 8..15 | the node's internal-child mask at bits 0..7)
struct cwbvh_stack_entry_t {
    uint32_t node_index;
    uint32_t pending_mask;
};

// Compressed light stack entry (CWBVH paper, light-tree analogue of cwbvh_stack_entry_t):
// child_base + pending internal children (visit-order mask at bits 8..15, the node's
// internal-child mask at bits 0..7) resolve children without reloading the node
struct light_cwbvh_stack_entry_t {
    uint32_t child_base;
    uint32_t masks_L;
    uint8_t q[8];
};

// Encode an importance ratio (0, 1] into the q grid; saturates at 2^-15.94
force_inline uint8_t light_factor_q(const float ratio) {
    const float q = -16.0f * log2f(ratio);
    const int qi = int(q + 0.5f);
    return uint8_t(qi < 0 ? 0 : (qi > 255 ? 255 : qi));
}

force_inline float pow2_int(const int e) {
    const int32_t bits = (e + 127) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// factor = 2^(-L/16): exponent bitcast + fraction LUT; saturate past the float exponent range
force_inline float light_factor_decode(const uint32_t L) {
    static const float frac[16] = {1.0f,      0.957603f, 0.917004f, 0.878459f, 0.841801f, 0.806934f,
                                   0.773763f, 0.742217f, 0.712243f, 0.683772f, 0.656720f, 0.631027f,
                                   0.606614f, 0.583414f, 0.561384f, 0.540482f};
    const int e = int(L >> 4);
    if (e >= 127) {
        return 0.0f;
    }
    return pow2_int(-e) * frac[L & 15u];
}

// 1.0f / factor for the decoded domain (EvalTriLightFactor's return value)
force_inline float light_factor_recip(const uint32_t L) {
    static const float frac_inv[16] = {1.0f,      1.044274f, 1.090508f, 1.138362f, 1.187877f, 1.239120f,
                                       1.292397f, 1.347793f, 1.405423f, 1.465382f, 1.527752f, 1.592627f,
                                       1.660101f, 1.730295f, 1.803312f, 1.879302f};
    const int e = int(L >> 4);
    if (e >= 128) {
        return FLT_MAX;
    }
    return pow2_int(e) * frac_inv[L & 15u];
}

template <int S>
force_inline long cwbvh_hit_mask(const cwbvh_node_t &n, const float inv_d[3], const float neg_inv_do[3], float t) {
    constexpr int G = S < 8 ? S : 8;
    constexpr int NG = 8 / G;

    const fvec<G> base[3] = {fvec<G>{n.bbox_min[0]}, fvec<G>{n.bbox_min[1]}, fvec<G>{n.bbox_min[2]}};
    // CWBVH-style box test: fold the node's power-of-two extent (ch_exp) into the inverse ray
    // direction so that each child plane only needs one FMA from its quantized byte value.
    const fvec<G> adj_inv[3] = {fvec<G>{pow2FromExp(n.ch_exp[0]) * inv_d[0]},
                                fvec<G>{pow2FromExp(n.ch_exp[1]) * inv_d[1]},
                                fvec<G>{pow2FromExp(n.ch_exp[2]) * inv_d[2]}};
    const fvec<G> orig_term[3] = {base[0] * inv_d[0] - neg_inv_do[0], base[1] * inv_d[1] - neg_inv_do[1],
                                  base[2] * inv_d[2] - neg_inv_do[2]};

    long result = 0;
    for (int g = 0; g < NG; ++g) {
        const uint8_t *off_min[3] = {n.ch_bbox_min[0] + g * G, n.ch_bbox_min[1] + g * G, n.ch_bbox_min[2] + g * G};
        const uint8_t *off_max[3] = {n.ch_bbox_max[0] + g * G, n.ch_bbox_max[1] + g * G, n.ch_bbox_max[2] + g * G};

        const ivec<G> qmin[3] = {load_cwbvh_bytes<G>(off_min[0]), load_cwbvh_bytes<G>(off_min[1]),
                                 load_cwbvh_bytes<G>(off_min[2])};
        const ivec<G> qmax[3] = {load_cwbvh_bytes<G>(off_max[0]), load_cwbvh_bytes<G>(off_max[1]),
                                 load_cwbvh_bytes<G>(off_max[2])};

        fvec<G> low, high, tmin, tmax;

        low = fvec<G>(qmin[0]) * adj_inv[0] + orig_term[0];
        high = fvec<G>(qmax[0]) * adj_inv[0] + orig_term[0];
        tmin = min(low, high);
        tmax = max(low, high);

        low = fvec<G>(qmin[1]) * adj_inv[1] + orig_term[1];
        high = fvec<G>(qmax[1]) * adj_inv[1] + orig_term[1];
        tmin = max(tmin, min(low, high));
        tmax = min(tmax, max(low, high));

        low = fvec<G>(qmin[2]) * adj_inv[2] + orig_term[2];
        high = fvec<G>(qmax[2]) * adj_inv[2] + orig_term[2];
        tmin = max(tmin, min(low, high));
        tmax = min(tmax, max(low, high));
        tmax *= 1.00000024f;

        // padding slots are filtered via meta4 (a zero meta byte marks an empty slot); unlike
        // the light tree, scene children always have finite boxes, so no degenerate-box
        // handling is needed here
        const ivec<G> meta = load_cwbvh_bytes<G>(reinterpret_cast<const uint8_t *>(n.meta4) + g * G);
        const ivec<G> valid = meta != ivec<G>{0};

        const fvec<G> fmask = (tmin <= tmax) & (tmin <= t) & (tmax > 0.0f);
        const ivec<G> mask = reinterpret_cast<const ivec<G> &>(fmask) & valid;

        result |= mask.movemask() << (g * G);
    }
    return result;
}

template <int S>
force_inline long light_cwbvh_hit_mask(const light_cwbvh_node_t &n, const float inv_d[3], const float neg_inv_do[3],
                                       float t, uint32_t type_mask, float bbox_min[3][8], float bbox_max[3][8]) {
    constexpr int G = S < 8 ? S : 8;
    constexpr int NG = 8 / G;

    const fvec<G> base[3] = {fvec<G>{n.bbox_min[0]}, fvec<G>{n.bbox_min[1]}, fvec<G>{n.bbox_min[2]}};
    // CWBVH-style box test: fold the node's power-of-two extent (ch_exp) into the inverse ray
    // direction (light trees are built with pow2 quantization, like the scene trees)
    const fvec<G> step[3] = {fvec<G>{pow2FromExp(n.ch_exp[0])}, fvec<G>{pow2FromExp(n.ch_exp[1])},
                             fvec<G>{pow2FromExp(n.ch_exp[2])}};
    const fvec<G> adj_inv[3] = {step[0] * inv_d[0], step[1] * inv_d[1], step[2] * inv_d[2]};
    const fvec<G> orig_term[3] = {base[0] * inv_d[0] - neg_inv_do[0], base[1] * inv_d[1] - neg_inv_do[1],
                                  base[2] * inv_d[2] - neg_inv_do[2]};

    long result = 0;
    fvec<G> qminv[NG][3], qmaxv[NG][3];
    ivec<G> reals[NG];
    for (int g = 0; g < NG; ++g) {
        const uint8_t *off_min[3] = {n.ch_bbox_min[0] + g * G, n.ch_bbox_min[1] + g * G, n.ch_bbox_min[2] + g * G};
        const uint8_t *off_max[3] = {n.ch_bbox_max[0] + g * G, n.ch_bbox_max[1] + g * G, n.ch_bbox_max[2] + g * G};

        const ivec<G> qmin[3] = {load_cwbvh_bytes<G>(off_min[0]), load_cwbvh_bytes<G>(off_min[1]),
                                 load_cwbvh_bytes<G>(off_min[2])};
        const ivec<G> qmax[3] = {load_cwbvh_bytes<G>(off_max[0]), load_cwbvh_bytes<G>(off_max[1]),
                                 load_cwbvh_bytes<G>(off_max[2])};

        // invalid slots (bitmask/type filter miss) are masked out; degenerate (infinite-box) slots
        // keep infinite boxes so that directional / environment lights still hit
        const ivec<G> bm = load_cwbvh_bytes<G>(n.ch_bitmask + g * G) & ivec<G>{int(type_mask)};
        const ivec<G> valid = bm != ivec<G>{0};
        const ivec<G> real = ~((qmin[0] == ivec<G>{255}) & (qmax[0] == ivec<G>{0}));

        fvec<G> low, high, tmin, tmax;

        low = fvec<G>(qmin[0]) * adj_inv[0] + orig_term[0];
        high = fvec<G>(qmax[0]) * adj_inv[0] + orig_term[0];
        tmin = min(low, high);
        tmax = max(low, high);

        low = fvec<G>(qmin[1]) * adj_inv[1] + orig_term[1];
        high = fvec<G>(qmax[1]) * adj_inv[1] + orig_term[1];
        tmin = max(tmin, min(low, high));
        tmax = min(tmax, max(low, high));

        low = fvec<G>(qmin[2]) * adj_inv[2] + orig_term[2];
        high = fvec<G>(qmax[2]) * adj_inv[2] + orig_term[2];
        tmin = max(tmin, min(low, high));
        tmax = min(tmax, max(low, high));
        tmax *= 1.00000024f;

        tmin = select(real, tmin, fvec<G>{-MAX_DIST});
        tmax = select(real, tmax, fvec<G>{MAX_DIST});

        const fvec<G> fmask = (tmin <= tmax) & (tmin <= t) & (tmax > 0.0f);
        const ivec<G> mask = reinterpret_cast<const ivec<G> &>(fmask) & valid;

        for (int i = 0; i < 3; ++i) {
            qminv[g][i] = fvec<G>(qmin[i]);
            qmaxv[g][i] = fvec<G>(qmax[i]);
        }
        reals[g] = real;
        result |= mask.movemask() << (g * G);
    }

    if (result) {
        for (int g = 0; g < NG; ++g) {
            for (int i = 0; i < 3; ++i) {
                const fvec<G> mn = select(reals[g], base[i] + qminv[g][i] * step[i], fvec<G>{-MAX_DIST});
                const fvec<G> mx = select(reals[g], base[i] + qmaxv[g][i] * step[i], fvec<G>{MAX_DIST});

                mn.store_to(&bbox_min[i][g * G], vector_aligned);
                mx.store_to(&bbox_max[i][g * G], vector_aligned);
            }
        }
    }

    return result;
}

template <int S, int StackSize> struct TraversalStateStack_Multi {
    struct {
        ivec<S> mask;
        uint32_t stack[StackSize];
        uint32_t stack_size;
    } queue[S];

    force_inline void push_children(const fvec<S> rd[3], const bvh_node_t &node) {
        const fvec<S> dir_neg_mask = rd[node.prim_count >> 30] < 0.0f;
        const auto mask1 = simd_cast(dir_neg_mask) & queue[index].mask;
        if (mask1.all_zeros()) {
            queue[index].stack[queue[index].stack_size++] = (node.right_child & RIGHT_CHILD_BITS);
            queue[index].stack[queue[index].stack_size++] = node.left_child;
        } else {
            const ivec<S> mask2 = and_not(mask1, queue[index].mask);
            if (mask2.all_zeros()) {
                queue[index].stack[queue[index].stack_size++] = node.left_child;
                queue[index].stack[queue[index].stack_size++] = (node.right_child & RIGHT_CHILD_BITS);
            } else {
                queue[num].stack_size = queue[index].stack_size;
                memcpy(queue[num].stack, queue[index].stack, sizeof(uint32_t) * queue[index].stack_size);
                queue[num].stack[queue[num].stack_size++] = (node.right_child & RIGHT_CHILD_BITS);
                queue[num].stack[queue[num].stack_size++] = node.left_child;
                queue[num].mask = mask2;
                num++;
                queue[index].stack[queue[index].stack_size++] = node.left_child;
                queue[index].stack[queue[index].stack_size++] = (node.right_child & RIGHT_CHILD_BITS);
                queue[index].mask = mask1;
            }
        }
    }

    force_inline void push_children(const bvh_node_t &node) {
        queue[index].stack[queue[index].stack_size++] = node.left_child;
        queue[index].stack[queue[index].stack_size++] = (node.right_child & RIGHT_CHILD_BITS);
        assert(queue[index].stack_size < StackSize);
    }

    int index = 0, num = 1;
};

struct stack_entry_t {
    uint32_t index;
    float dist;
};

struct light_stack_entry_t {
    uint32_t index;
    float dist;
    float factor;
};

template <int StackSize, typename T = stack_entry_t> class TraversalStateStack_Single {
  public:
    T stack[StackSize];
    uint32_t stack_size = 0;

    template <class... Args> force_inline void push(Args &&...args) {
        stack[stack_size++] = {std::forward<Args>(args)...};
        assert(stack_size < StackSize && "Traversal stack overflow!");
    }

    force_inline T pop() {
        return stack[--stack_size];
        assert(stack_size >= 0 && "Traversal stack underflow!");
    }

    force_inline uint32_t pop_index() { return stack[--stack_size].index; }

    force_inline bool empty() const { return stack_size == 0; }

    void sort_top3() {
        assert(stack_size >= 3);
        const uint32_t i = stack_size - 3;

        if (stack[i].dist > stack[i + 1].dist) {
            if (stack[i + 1].dist > stack[i + 2].dist) {
                return;
            } else if (stack[i].dist > stack[i + 2].dist) {
                std::swap(stack[i + 1], stack[i + 2]);
            } else {
                const T tmp = stack[i];
                stack[i] = stack[i + 2];
                stack[i + 2] = stack[i + 1];
                stack[i + 1] = tmp;
            }
        } else {
            if (stack[i].dist > stack[i + 2].dist) {
                std::swap(stack[i], stack[i + 1]);
            } else if (stack[i + 2].dist > stack[i + 1].dist) {
                std::swap(stack[i], stack[i + 2]);
            } else {
                const T tmp = stack[i];
                stack[i] = stack[i + 1];
                stack[i + 1] = stack[i + 2];
                stack[i + 2] = tmp;
            }
        }

        assert(stack[stack_size - 3].dist >= stack[stack_size - 2].dist &&
               stack[stack_size - 2].dist >= stack[stack_size - 1].dist);
    }

    void sort_top4() {
        assert(stack_size >= 4);
        const uint32_t i = stack_size - 4;

        if (stack[i + 0].dist < stack[i + 1].dist) {
            std::swap(stack[i + 0], stack[i + 1]);
        }
        if (stack[i + 2].dist < stack[i + 3].dist) {
            std::swap(stack[i + 2], stack[i + 3]);
        }
        if (stack[i + 0].dist < stack[i + 2].dist) {
            std::swap(stack[i + 0], stack[i + 2]);
        }
        if (stack[i + 1].dist < stack[i + 3].dist) {
            std::swap(stack[i + 1], stack[i + 3]);
        }
        if (stack[i + 1].dist < stack[i + 2].dist) {
            std::swap(stack[i + 1], stack[i + 2]);
        }

        assert(stack[stack_size - 4].dist >= stack[stack_size - 3].dist &&
               stack[stack_size - 3].dist >= stack[stack_size - 2].dist &&
               stack[stack_size - 2].dist >= stack[stack_size - 1].dist);
    }

    void sort_topN(int count) {
        assert(stack_size >= uint32_t(count));
        const int start = int(stack_size - count);

        for (int i = start + 1; i < int(stack_size); i++) {
            const T key = stack[i];

            int j = i - 1;

            while (j >= start && stack[j].dist < key.dist) {
                stack[j + 1] = stack[j];
                j--;
            }

            stack[j + 1] = key;
        }

#ifndef NDEBUG
        for (int j = 0; j < count - 1; j++) {
            assert(stack[stack_size - count + j].dist >= stack[stack_size - count + j + 1].dist);
        }
#endif
    }
};

template <int S>
void comp_aux_inv_values(const fvec<S> o[3], const fvec<S> d[3], fvec<S> inv_d[3], fvec<S> inv_d_o[3]) {
    for (int i = 0; i < 3; i++) {
        const fvec<S> denom = select(abs(d[i]) > FLT_EPS, d[i], copysign(fvec<S>{FLT_EPS}, d[i]));

        inv_d[i] = 1.0f / denom;
        inv_d_o[i] = o[i] * inv_d[i];
    }
}

void comp_aux_inv_values(const float o[3], const float d[3], float inv_d[3], float inv_d_o[3]) {
    for (int i = 0; i < 3; ++i) {
        inv_d[i] = 1.0f / ((fabsf(d[i]) > FLT_EPS) ? d[i] : copysignf(FLT_EPS, d[i]));
        inv_d_o[i] = inv_d[i] * o[i];
    }
}

template <int S> force_inline fvec<S> dot3(const fvec<S> v1[3], const fvec<S> v2[3]) {
    return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
}

template <int S> force_inline fvec<S> dot3(const fvec<S> v1[3], const float v2[3]) {
    return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
}

template <int S> force_inline fvec<S> dot3(const float v1[3], const fvec<S> v2[3]) {
    return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
}

force_inline float dot3(const float v1[3], const float v2[3]) { return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]; }

template <int S> force_inline void cross(const fvec<S> v1[3], const fvec<S> v2[3], fvec<S> res[3]) {
    res[0] = v1[1] * v2[2] - v1[2] * v2[1];
    res[1] = v1[2] * v2[0] - v1[0] * v2[2];
    res[2] = v1[0] * v2[1] - v1[1] * v2[0];
}

template <int S> force_inline void cross(const fvec<S> v1[3], const float v2[3], fvec<S> res[3]) {
    res[0] = v1[1] * v2[2] - v1[2] * v2[1];
    res[1] = v1[2] * v2[0] - v1[0] * v2[2];
    res[2] = v1[0] * v2[1] - v1[1] * v2[0];
}

force_inline void cross(const float v1[3], const float v2[3], float res[3]) {
    res[0] = v1[1] * v2[2] - v1[2] * v2[1];
    res[1] = v1[2] * v2[0] - v1[0] * v2[2];
    res[2] = v1[0] * v2[1] - v1[1] * v2[0];
}

template <int S> force_inline fvec<S> normalize(fvec<S> v[3]) {
    const fvec<S> l = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    v[0] = v[0] / max(l, FLT_EPS);
    v[1] = v[1] / max(l, FLT_EPS);
    v[2] = v[2] / max(l, FLT_EPS);
    return l;
}

force_inline void normalize(float v[3]) {
    const float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    v[0] /= l;
    v[1] /= l;
    v[2] /= l;
}

template <int S> force_inline fvec<S> length2(const fvec<S> v[3]) { return (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

template <int S> force_inline fvec<S> length(const fvec<S> v[3]) { return sqrt(length2(v)); }

template <int S> force_inline fvec<S> length2_2d(const fvec<S> v[2]) { return v[0] * v[0] + v[1] * v[1]; }

template <int S> force_inline fvec<S> distance(const fvec<S> p1[3], const fvec<S> p2[3]) {
    const fvec<S> temp[3] = {p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]};
    return length(temp);
}

template <int S> force_inline fvec<S> distance(const fvec<S> p1[3], const float p2[3]) {
    const fvec<S> temp[3] = {p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]};
    return length(temp);
}

template <int S> force_inline fvec<S> distance2(const fvec<S> p1[3], const fvec<S> p2[3]) {
    const fvec<S> temp[3] = {p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]};
    return length2(temp);
}

template <int S> force_inline fvec<S> distance2(const fvec<S> p1[3], const float p2[3]) {
    const fvec<S> temp[3] = {p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]};
    return length2(temp);
}

template <int S> force_inline fvec<S> pow(const float base, const fvec<S> exponent) {
    fvec<S> ret;
    UNROLLED_FOR_S(i, S, { ret.template set<i>(pow(base, exponent[i])); })
    return ret;
}

template <int S> force_inline fvec<S> log_base(const fvec<S> &x, const float base) { return log(x) / logf(base); }

template <int S> force_inline fvec<S> calc_voxel_size(const uvec<S> &grid_level, const cache_grid_params_t &params) {
    return pow(params.log_base, fvec<S>(grid_level)) / (params.scale * powf(params.log_base, HASH_GRID_LEVEL_BIAS));
}

uint32_t find_entry(Span<const uint64_t> entries, const fvec4 &p, const fvec4 &n, const cache_grid_params_t &params);

template <int S> force_inline uvec<S> hash(uvec<S> x) {
    // finalizer from murmurhash3
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

template <int S> force_inline uvec<S> hash_combine(const uvec<S> &seed, const uvec<S> &v) {
    return seed ^ (v + (seed << 6) + (seed >> 2));
}

template <int S> force_inline uvec<S> hash_combine(const uvec<S> &seed, const uint32_t v) {
    return seed ^ (v + (seed << 6) + (seed >> 2));
}

template <int S> force_inline uvec<S> reverse_bits(uvec<S> x) {
    x = (((x & 0xaaaaaaaa) >> 1) | ((x & 0x55555555) << 1));
    x = (((x & 0xcccccccc) >> 2) | ((x & 0x33333333) << 2));
    x = (((x & 0xf0f0f0f0) >> 4) | ((x & 0x0f0f0f0f) << 4));
    x = (((x & 0xff00ff00) >> 8) | ((x & 0x00ff00ff) << 8));
    return ((x >> 16) | (x << 16));
}

template <int S> force_inline uvec<S> laine_karras_permutation(uvec<S> x, const uvec<S> &seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

template <int S> force_inline uvec<S> nested_uniform_scramble_base2(uvec<S> x, const uvec<S> &seed) {
    x = reverse_bits(x);
    x = laine_karras_permutation(x, seed);
    x = reverse_bits(x);
    return x;
}

template <int S> force_inline fvec<S> scramble_flt(const uvec<S> &seed, const fvec<S> &val) {
    uvec<S> u = uvec<S>(val * 16777216.0f) << 8;
    u = nested_uniform_scramble_base2(u, seed);
    return fvec<S>(u >> 8) / 16777216.0f;
}

template <int S> force_inline fvec<S> scramble_unorm(const uvec<S> &seed, uvec<S> val) {
    val = nested_uniform_scramble_base2(val, seed);
    return fvec<S>(val >> 8) / 16777216.0f;
}

template <int S>
std::array<fvec<S>, 2> get_scrambled_2d_rand(const uvec<S> &dim, const uvec<S> &seed, const int sample,
                                             const uint32_t rand_seq[]) {
    const uvec<S> i_seed = hash_combine(seed, dim), x_seed = hash_combine(seed, 2 * dim + 0u),
                  y_seed = hash_combine(seed, 2 * dim + 1);

    const auto shuffled_dim = ivec<S>(nested_uniform_scramble_base2(dim, seed) & (RAND_DIMS_COUNT - 1));
    const auto shuffled_i =
        ivec<S>(nested_uniform_scramble_base2(uvec<S>(uint32_t(sample)), i_seed) & (RAND_SAMPLES_COUNT - 1));

    std::array<fvec<S>, 2> out_val;
    out_val[0] = scramble_unorm(x_seed, gather(rand_seq, shuffled_dim * 2 * RAND_SAMPLES_COUNT + 2 * shuffled_i + 0));
    out_val[1] = scramble_unorm(y_seed, gather(rand_seq, shuffled_dim * 2 * RAND_SAMPLES_COUNT + 2 * shuffled_i + 1));
    return out_val;
}

// Gram-Schmidt method
template <int S> force_inline void orthogonalize(const fvec<S> a[3], const fvec<S> b[3], fvec<S> out_v[3]) {
    // we assume that a is normalized
    const fvec<S> temp = dot3(a, b);
    UNROLLED_FOR(i, 3, { out_v[i] = b[i] - temp * a[i]; })
    normalize(out_v);
}

template <int S> force_inline fvec<S> acos(const fvec<S> &v) {
    fvec<S> ret;
    UNROLLED_FOR_S(i, S, { ret.set(i, acosf(v[i])); })
    return ret;
}

template <int S> force_inline fvec<S> asin(const fvec<S> &v) {
    fvec<S> ret;
    UNROLLED_FOR_S(i, S, { ret.set(i, asinf(v[i])); })
    return ret;
}

template <int S>
force_inline void slerp(const fvec<S> start[3], const fvec<S> end[3], const fvec<S> &percent, fvec<S> out_v[3]) {
    // Dot product - the cosine of the angle between 2 vectors.
    fvec<S> cos_theta = dot3(start, end);
    // Clamp it to be in the range of Acos()
    // This may be unnecessary, but floating point
    // precision can be a fickle mistress.
    cos_theta = clamp(cos_theta, -1.0f, 1.0f);
    // Acos(dot) returns the angle between start and end,
    // And multiplying that by percent returns the angle between
    // start and the final result.
    const fvec<S> theta = acos(cos_theta) * percent;
    fvec<S> relative_vec[3];
    UNROLLED_FOR(i, 3, { relative_vec[i] = end[i] - start[i] * cos_theta; })
    safe_normalize(relative_vec);
    // Orthonormal basis
    // The final result.
    fvec<S> sincos_theta[2];
    portable_sincos(theta, sincos_theta[0], sincos_theta[1]);
    UNROLLED_FOR(i, 3, { out_v[i] = start[i] * sincos_theta[1] + relative_vec[i] * sincos_theta[0]; })
}

// Equivalent to acosf(dot(a, b)), but more numerically stable
// Taken from PBRT source code
template <int S> fvec<S> angle_between(const fvec<S> v1[3], const fvec<S> v2[3]) {
    const fvec<S> dot_mask = dot3(v1, v2) < 0.0f;

    fvec<S> arg[3];
    UNROLLED_FOR(i, 3, {
        arg[i] = v2[i] - v1[i];
        where(dot_mask, arg[i]) = v1[i] + v2[i];
    })

    fvec<S> ret = 2 * portable_asinf(length(arg) / 2);
    where(dot_mask, ret) = PI - ret;
    return ret;
}

template <int S> force_inline fvec<S> acos_positive_tail(const fvec<S> &x) {
    return (((x + 2.71850395f) * x + 14.7303705f)) * (0.00393401226f * ((x - 8.60734272f) * x + 27.0927486f)) *
           sqrt(1 - x);
}

template <int S> force_inline fvec<S> acos_negative_tail(const fvec<S> &x) {
    return PI - (((x - 2.71850395f) * x + 14.7303705f)) * (0.00393401226f * ((x + 8.60734272f) * x + 27.0927486f)) *
                    sqrt(1 + x);
}

template <int S> force_inline fvec<S> portable_acosf(const fvec<S> &x) {
    const fvec<S> mask1 = (x < -0.62f);
    const fvec<S> mask2 = (x <= 0.62f);

    fvec<S> ret;

    where(mask1, ret) = acos_negative_tail(x);

    const fvec<S> x2 = x * x;
    where(~mask1 & mask2, ret) =
        (PI / 2) - x -
        (0.0700945929f * x * ((x2 + 1.57144082f) * x2 + 1.25210774f)) * (x2 * ((x2 - 1.53757966f) * x2 + 1.89929986f));

    where(~mask1 & ~mask2, ret) = acos_positive_tail(x);

    return ret;
}

// "Stratified Sampling of Spherical Triangles"
// https://www.graphics.cornell.edu/pubs/1995/Arv95c.pdf
// Based on https://www.shadertoy.com/view/4tGGzd
template <int S>
fvec<S> SampleSphericalTriangle(const fvec<S> P[3], const fvec<S> p1[3], const fvec<S> p2[3], const fvec<S> p3[3],
                                const fvec<S> Xi[2], fvec<S> out_dir[3]) {
    // setup spherical triangle
    fvec<S> A[3], B[3], C[3];
    UNROLLED_FOR(i, 3, { A[i] = p1[i] - P[i]; })
    UNROLLED_FOR(i, 3, { B[i] = p2[i] - P[i]; })
    UNROLLED_FOR(i, 3, { C[i] = p3[i] - P[i]; })
    normalize(A);
    normalize(B);
    normalize(C);

    fvec<S> BA[3], CA[3], AB[3], CB[3], BC[3], AC[3];
    // calculate internal angles of spherical triangle: alpha, beta and gamma
    for (int i = 0; i < 3; ++i) {
        BA[i] = B[i] - A[i];
        CA[i] = C[i] - A[i];
        AB[i] = A[i] - B[i];
        CB[i] = C[i] - B[i];
        BC[i] = B[i] - C[i];
        AC[i] = A[i] - C[i];
    }
    orthogonalize(A, BA, BA);
    orthogonalize(A, CA, CA);
    orthogonalize(B, AB, AB);
    orthogonalize(B, CB, CB);
    orthogonalize(C, BC, BC);
    orthogonalize(C, AC, AC);
    const fvec<S> alpha = angle_between(BA, CA);
    const fvec<S> beta = angle_between(AB, CB);
    const fvec<S> gamma = angle_between(BC, AC);

    // solid angle: atan2 form; when P ~ in the light plane num/den are cancellation residue -> keep the (exact) excess
    // form
    fvec<S> BxC[3];
    cross(B, C, BxC);
    const fvec<S> num = abs(dot3(A, BxC));
    const fvec<S> den = 1.0f + dot3(A, B) + dot3(B, C) + dot3(A, C);
    const fvec<S> excess = alpha + beta + gamma - PI;
    const fvec<S> area = select(num * num + den * den >= 1e-6f, 2.0f * portable_atan2f(num, den), excess);
    ivec<S> mask = simd_cast(area > SPHERICAL_AREA_THRESHOLD);
    // duplicated projected vertices (dup pos or P collinear with an edge) degrade the angle algebra
    // (area becomes a garbage passing angle), so drop those lanes before the divisions
    mask &= simd_cast((dot3(A, B) < 1.0f) & (dot3(A, C) < 1.0f) & (dot3(B, C) < 1.0f));
    if (mask.all_zeros()) {
        return 0.0f;
    }

    if (out_dir) {
        // calculate arc lengths for edges of spherical triangle
        const fvec<S> b = portable_acosf(clamp(dot3(C, A), -1.0f, 1.0f));
        const fvec<S> c = portable_acosf(clamp(dot3(A, B), -1.0f, 1.0f));

        // Use one random variable to select the new area
        const fvec<S> area_S = Xi[0] * area;

        // Save the sine and cosine of the angle delta
        fvec<S> sincos_area[2];
        portable_sincos(area_S - alpha, sincos_area[0], sincos_area[1]);
        const fvec<S> p = sincos_area[0];
        const fvec<S> q = sincos_area[1];

        // Compute the pair(u; v) that determines sin(beta_s) and cos(beta_s)
        fvec<S> sincos_alpha[2];
        portable_sincos(alpha, sincos_alpha[0], sincos_alpha[1]);
        const fvec<S> u = q - sincos_alpha[1];
        const fvec<S> v = p + sincos_alpha[0] * portable_cos(c);

        // Compute the s coordinate as normalized arc length from A to C_s
        const fvec<S> denom = ((v * p + u * q) * sincos_alpha[0]);
        // exact-zero denoms (coplanar/edge degenerates) do occur here: inf denom reproduces the old guarded +-0
        // quotient
        const fvec<S> s = fvec<S>{1.0f} / select(mask, b, fvec<S>{1.0f}) *
                          portable_acosf(clamp(((v * q - u * p) * sincos_alpha[1] - v) /
                                                   select(denom != 0.0f, denom, fvec<S>{INFINITY}),
                                               -1.0f, 1.0f));

        // Compute the third vertex of the sub - triangle.
        fvec<S> C_s[3];
        slerp(A, C, s, C_s);

        // Compute the t coordinate using C_s and Xi[1]
        const fvec<S> denom2 = portable_acosf(clamp(dot3(C_s, B), -1.0f, 1.0f));
        // C_s landing on B gives denom2 == 0 with an always-0 numerator: predicate the quotient directly
        const fvec<S> t = portable_acosf(clamp(1.0f - Xi[1] * (1.0f - dot3(C_s, B)), -1.0f, 1.0f)) /
                          select(denom2 != 0.0f, denom2, fvec<S>{INFINITY});

        // Construct the corresponding point on the sphere
        slerp(B, C_s, t, out_dir);
    }

    return select(mask, 1.0f / area, fvec<S>{0.0f});
}

// "An Area-Preserving Parametrization for Spherical Rectangles"
// https://www.arnoldrenderer.com/research/egsr2013_spherical_rectangle.pdf
// NOTE: no precomputation is done, everything is calculated in-place
template <int S>
fvec<S> SampleSphericalRectangle(const fvec<S> P[3], const fvec<S> light_pos[3], const fvec<S> axis_u[3],
                                 const fvec<S> axis_v[3], const fvec<S> Xi[2], fvec<S> out_p[3]) {
    fvec<S> corner[3], x[3], y[3], z[3];
    UNROLLED_FOR(i, 3, {
        corner[i] = light_pos[i] - 0.5f * axis_u[i] - 0.5f * axis_v[i];
        x[i] = axis_u[i];
        y[i] = axis_v[i];
    })

    const fvec<S> axisu_len = normalize(x), axisv_len = normalize(y);
    cross(x, y, z);

    // compute rectangle coords in local reference system
    fvec<S> dir[3];
    UNROLLED_FOR(i, 3, { dir[i] = corner[i] - P[i]; })
    fvec<S> z0 = dot3(dir, z);
    // flip z to make it point against Q
    UNROLLED_FOR(i, 3, { where(z0 > 0.0f, z[i]) = -z[i]; })
    where(z0 > 0.0f, z0) = -z0;

    const fvec<S> x0 = dot3(dir, x);
    const fvec<S> y0 = dot3(dir, y);
    const fvec<S> x1 = x0 + axisu_len;
    const fvec<S> y1 = y0 + axisv_len;

    // compute internal angles (gamma_i)
    fvec<S> diff[4] = {x0 - x1, y1 - y0, x1 - x0, y0 - y1}, nz[4] = {y0, x1, y1, x0};
    UNROLLED_FOR(i, 4, {
        nz[i] *= diff[i];
        nz[i] /= sqrt(z0 * z0 * diff[i] * diff[i] + nz[i] * nz[i]);
    })
    const fvec<S> g0 = portable_asinf(clamp(-nz[0] * nz[1], -1.0f, 1.0f));
    const fvec<S> g1 = portable_asinf(clamp(-nz[1] * nz[2], -1.0f, 1.0f));
    const fvec<S> g2 = portable_asinf(clamp(-nz[2] * nz[3], -1.0f, 1.0f));
    const fvec<S> g3 = portable_asinf(clamp(-nz[3] * nz[0], -1.0f, 1.0f));
    // compute predefined constants
    const fvec<S> b0 = nz[0];
    const fvec<S> b1 = nz[2];
    const fvec<S> b0sq = b0 * b0;
    // -sum(gamma_asin): acos form subtracts 2*PI from four near-PI/2 angles -> cancellation near the gate
    const fvec<S> area = -(g0 + g1 + g2 + g3);
    ivec<S> mask = simd_cast(area > SPHERICAL_AREA_THRESHOLD);
    // all-|nz| saturated -> grazing (z0 << edge dists): angle algebra garbage even above the area gate
    mask &= simd_cast(min(min(nz[0] * nz[0], nz[1] * nz[1]), min(nz[2] * nz[2], nz[3] * nz[3])) <= 0.99999f);
    if (mask.all_zeros()) {
        return 0.0f;
    }

    if (out_p) {
        // compute cu
        // au = r*area + g2 + g3 is the old (r*area + 2*PI - g2_acos - g3_acos) - PI: sin/cos flip sign, hence + b1
        const fvec<S> au = Xi[0] * area + g2 + g3;
        fvec<S> sincos_au[2];
        portable_sincos(au, sincos_au[0], sincos_au[1]);
        // mask-off (degenerate) lanes still divide: predicate the denominator, their point is dropped at the pdf select
        const fvec<S> fu = (sincos_au[1] * b0 + b1) / select(mask, sincos_au[0], fvec<S>{1.0f});
        fvec<S> cu = 1.0f / sqrt(fu * fu + b0sq);
        where(fu <= 0.0f, cu) = -cu;
        cu = clamp(cu, -1.0f, 1.0f);
        // compute xu
        fvec<S> xu = -(cu * z0) / max(sqrt(1.0f - cu * cu), 1e-7f);
        xu = min(max(xu, x0), x1);
        // compute yv
        const fvec<S> z0sq = z0 * z0;
        const fvec<S> y0sq = y0 * y0;
        const fvec<S> y1sq = y1 * y1;
        const fvec<S> d = sqrt(xu * xu + z0sq);
        const fvec<S> h0 = y0 / sqrt(d * d + y0sq);
        const fvec<S> h1 = y1 / sqrt(d * d + y1sq);
        const fvec<S> hv = h0 + Xi[1] * (h1 - h0), hv2 = hv * hv;
        fvec<S> yv = y1;
        // the gate below is write-only: sqrt() still runs on hv2 > 1 lanes, so clamp it and predicate the denom
        where(hv2 < 1.0f - 1e-6f, yv) = (hv * d) / max(safe_sqrt(1.0f - hv2), FLT_EPS);

        // transform (xu, yv, z0) to world coords
        UNROLLED_FOR(i, 3, { out_p[i] = P[i] + xu * x[i] + yv * y[i] + z0 * z[i]; })
    }

    return select(mask, 1.0f / area, fvec<S>{0.0f});
}

force_inline float floor(float x) { return float(int(x) - (x < 0.0f)); }

template <int S>
force_inline void reflect(const fvec<S> I[3], const fvec<S> N[3], const fvec<S> &dot_N_I, fvec<S> res[3]) {
    res[0] = I[0] - 2.0f * dot_N_I * N[0];
    res[1] = I[1] - 2.0f * dot_N_I * N[1];
    res[2] = I[2] - 2.0f * dot_N_I * N[2];
}

force_inline float pow5(const float v) { return (v * v) * (v * v) * v; }

force_inline void TransformPoint(const float p[3], const float *xform, float out_p[3]) {
    out_p[0] = xform[0] * p[0] + xform[4] * p[1] + xform[8] * p[2] + xform[12];
    out_p[1] = xform[1] * p[0] + xform[5] * p[1] + xform[9] * p[2] + xform[13];
    out_p[2] = xform[2] * p[0] + xform[6] * p[1] + xform[10] * p[2] + xform[14];
}

force_inline void TransformDirection(const float d[3], const float *xform, float out_d[3]) {
    out_d[0] = xform[0] * d[0] + xform[4] * d[1] + xform[8] * d[2];
    out_d[1] = xform[1] * d[0] + xform[5] * d[1] + xform[9] * d[2];
    out_d[2] = xform[2] * d[0] + xform[6] * d[1] + xform[10] * d[2];
}

template <int S> force_inline fvec<S> pow5(const fvec<S> &v) { return (v * v) * (v * v) * v; }

template <int S> uvec<S> get_ray_hash(const ray_data_t<S> &r, const float root_min[3], const float cell_size[3]) {
    ivec<S> x = clamp(ivec<S>((r.o[0] - root_min[0]) / cell_size[0]), 0, 255),
            y = clamp(ivec<S>((r.o[1] - root_min[1]) / cell_size[1]), 0, 255),
            z = clamp(ivec<S>((r.o[2] - root_min[2]) / cell_size[2]), 0, 255);

    ivec<S> omega_index = clamp(ivec<S>((1.0f + r.d[2]) / omega_step), 0, 32),
            phi_index_i = clamp(ivec<S>((1.0f + r.d[1]) / phi_step), 0, 16),
            phi_index_j = clamp(ivec<S>((1.0f + r.d[0]) / phi_step), 0, 16);

    // Masked gather feeds the 256-entry tables: the inactive lanes must keep ~0 (they sort last), and
    // masking also keeps them from reading the table with indeterminate indices. Live indices are 0..255 by the clamps.
    const ivec<S> ones{-1};
    ivec<S> ux = gather(ones, morton_table_256, r.mask, x), uy = gather(ones, morton_table_256, r.mask, y),
            uz = gather(ones, morton_table_256, r.mask, z);

    ivec<S> o{-1}, p{-1};
    UNROLLED_FOR_S(i, S, {
        if (r.mask[i]) {
            o.template set<i>(morton_table_16[int(omega_table[omega_index.template get<i>()])]);
            p.template set<i>(
                morton_table_16[int(phi_table[phi_index_i.template get<i>()][phi_index_j.template get<i>()])]);
        }
    })

    // simd operators are not defined across int/unsigned vectors, so the composition is done in ivec and reinterpreted
    return static_cast<uvec<S>>((o << 25) | (p << 24) | (uy << 2) | (uz << 1) | (ux << 0));
}

void _radix_sort_lsb(ray_chunk_t *begin, ray_chunk_t *end, ray_chunk_t *begin1, unsigned maxshift) {
    ray_chunk_t *end1 = begin1 + (end - begin);

    for (unsigned shift = 0; shift <= maxshift; shift += 8) {
        size_t count[0x100] = {};
        for (ray_chunk_t *p = begin; p != end; p++) {
            count[(p->hash >> shift) & 0xFF]++;
        }
        ray_chunk_t *bucket[0x100], *q = begin1;
        for (int i = 0; i < 0x100; q += count[i++]) {
            bucket[i] = q;
        }
        for (ray_chunk_t *p = begin; p != end; p++) {
            *bucket[(p->hash >> shift) & 0xFF]++ = *p;
        }
        std::swap(begin, begin1);
        std::swap(end, end1);
    }
}

force_inline void radix_sort(ray_chunk_t *begin, ray_chunk_t *end, ray_chunk_t *begin1) {
    _radix_sort_lsb(begin, end, begin1, 24);
}

template <int S> force_inline fvec<S> construct_float(const ivec<S> &_m) {
    const ivec<S> ieeeMantissa = {0x007FFFFF}; // binary32 mantissa bitmask
    const ivec<S> ieeeOne = {0x3F800000};      // 1.0 in IEEE binary32

    ivec<S> m = _m & ieeeMantissa; // Keep only mantissa bits (fractional part)
    m = m | ieeeOne;               // Add fractional part to 1.0

    const fvec<S> f = simd_cast(m); // Range [1:2]
    return f - fvec<S>{1.0f};       // Range [0:1]
}

force_inline float fast_log2(float val) {
    // From https://stackoverflow.com/questions/9411823/fast-log2float-x-implementation-c
    union {
        float val;
        int32_t x;
    } u = {val};
    auto log_2 = float(((u.x >> 23) & 255) - 128);
    u.x &= ~(255 << 23);
    u.x += 127 << 23;
    log_2 += ((-0.34484843f) * u.val + 2.02466578f) * u.val - 0.67487759f;
    return log_2;
}

template <int S> force_inline fvec<S> fast_log2(const fvec<S> &val) {
    // From https://stackoverflow.com/questions/9411823/fast-log2float-x-implementation-c
    union {
        fvec<S> val;
        ivec<S> x;
    } u = {val};
    fvec<S> log_2 = fvec<S>(((u.x >> 23) & 255) - 128);
    u.x &= ~(255 << 23);
    u.x += 127 << 23;
    log_2 += ((-0.34484843f) * u.val + 2.02466578f) * u.val - 0.67487759f;
    return log_2;
}
template <int S> force_inline fvec<S> lum(const fvec<S> color[3]) {
    return 0.212671f * color[0] + 0.715160f * color[1] + 0.072169f * color[2];
}

template <int S> force_inline void srgb_to_linear(const fvec<S> in_col[4], fvec<S> out_col[4]) {
    UNROLLED_FOR(i, 3, {
        out_col[i] = select(in_col[i] > 0.04045f, pow((in_col[i] + 0.055f) / 1.055f, 2.4f), in_col[i] / 12.92f);
    })
    out_col[3] = in_col[3];
}

template <int S> force_inline void YCoCg_to_RGB(const fvec<S> in_col[4], fvec<S> out_col[3]) {
    const fvec<S> scale = (in_col[2] * (255.0f / 8.0f)) + 1.0f;
    const fvec<S> Y = in_col[3];
    const fvec<S> Co = (in_col[0] - (0.5f * 256.0f / 255.0f)) / scale;
    const fvec<S> Cg = (in_col[1] - (0.5f * 256.0f / 255.0f)) / scale;

    out_col[0] = saturate(Y + Co - Cg);
    out_col[1] = saturate(Y + Cg);
    out_col[2] = saturate(Y - Co - Cg);
}

template <int S>
fvec<S> get_texture_lod(const Cpu::TexStorageBase *textures[], const uint32_t index, const fvec<S> duv_dx[2],
                        const fvec<S> duv_dy[2], const ivec<S> &mask) {
#if FORCE_TEXTURE_LOD
    const fvec<S> lod = float(FORCE_TEXTURE_LOD);
#else
    float sz[2];
    textures[index >> 28]->GetFRes(int(index & 0x00ffffff), 0, sz);

    const fvec<S> _duv_dx[2] = {duv_dx[0] * sz[0], duv_dx[1] * sz[1]};
    const fvec<S> _duv_dy[2] = {duv_dy[0] * sz[0], duv_dy[1] * sz[1]};

    const fvec<S> _diagonal[2] = {_duv_dx[0] + _duv_dy[0], _duv_dx[1] + _duv_dy[1]};

    const fvec<S> dim = min(min(length2_2d(_duv_dx), length2_2d(_duv_dy)), length2_2d(_diagonal));

    fvec<S> lod = 0.5f * fast_log2(dim) - 1.0f;

    where(lod < 0.0f, lod) = 0.0f;
    where(lod > float(MAX_MIP_LEVEL), lod) = float(MAX_MIP_LEVEL);
#endif
    return lod;
}

template <int S>
fvec<S> get_texture_lod(const Cpu::TexStorageBase *const textures[], const uint32_t index, const fvec<S> &lambda,
                        const ivec<S> &mask) {
#if FORCE_TEXTURE_LOD
    const fvec<S> lod = float(FORCE_TEXTURE_LOD);
#else
    float sz[2];
    textures[index >> 28]->GetFRes(int(index & 0x00ffffff), 0, sz);

    fvec<S> lod = 0.0f;

    UNROLLED_FOR_S(i, S, {
        if (reinterpret_cast<const ivec<S> &>(mask).template get<i>()) {
            lod.template set<i>(lambda.template get<i>() + 0.5f * fast_log2(sz[0] * sz[1]) - 1.0f);
        }
    })

    where(lod < 0.0f, lod) = 0.0f;
    where(lod > float(MAX_MIP_LEVEL), lod) = float(MAX_MIP_LEVEL);
#endif
    return lod;
}

template <int S>
fvec<S> get_texture_lod(const ivec<S> &width, const ivec<S> &height, const fvec<S> duv_dx[2], const fvec<S> duv_dy[2],
                        const ivec<S> &mask) {
#if FORCE_TEXTURE_LOD
    const fvec<S> lod = float(FORCE_TEXTURE_LOD);
#else
    const fvec<S> _duv_dx[2] = {duv_dx[0] * fvec<S>(width), duv_dx[1] * fvec<S>(height)};
    const fvec<S> _duv_dy[2] = {duv_dy[0] * fvec<S>(width), duv_dy[1] * fvec<S>(height)};

    const fvec<S> _diagonal[2] = {_duv_dx[0] + _duv_dy[0], _duv_dx[1] + _duv_dy[1]};

    const fvec<S> dim = min(min(length2_2d(_duv_dx), length2_2d(_duv_dy)), length2_2d(_diagonal));

    fvec<S> lod = 0.0f;

    UNROLLED_FOR_S(i, S, {
        if (reinterpret_cast<const ivec<S> &>(mask).template get<i>()) {
            lod.template set<i>(0.5f * fast_log2(dim.template get<i>()) - 1.0f);
        }
    })

    where(lod < 0.0f, lod) = 0.0f;
    where(lod > float(MAX_MIP_LEVEL), lod) = float(MAX_MIP_LEVEL);
#endif
    return lod;
}

template <int S>
fvec<S> get_texture_lod(const ivec<S> &width, const ivec<S> &height, const fvec<S> &lambda, const ivec<S> &mask) {
#if FORCE_TEXTURE_LOD
    const fvec<S> lod = float(FORCE_TEXTURE_LOD);
#else
    fvec<S> lod;

    UNROLLED_FOR_S(i, S, {
        if (reinterpret_cast<const ivec<S> &>(mask).template get<i>()) {
            lod[i] = lambda.template get<i>() + 0.5f * fast_log2(width * height) - 1.0f;
        } else {
            lod[i] = 0.0f;
        }
    })

    where(lod < 0.0f, lod) = 0.0f;
    where(lod > float(MAX_MIP_LEVEL), lod) = float(MAX_MIP_LEVEL);
#endif
    return lod;
}

template <int S> force_inline fvec<S> conv_unorm_16(const ivec<S> &v) { return fvec<S>(v) / 65535.0f; }

template <int S>
void FetchTransformAndRecalcBasis(const mesh_instance_t *sc_mesh_instances, const ivec<S> &mi_index,
                                  const fvec<S> P_ls[3], fvec<S> inout_plane_N[3], fvec<S> inout_N[3],
                                  fvec<S> inout_B[3], fvec<S> inout_T[3], fvec<S> inout_tangent[3],
                                  fvec<S> inout_ro_ls[3], fvec<S> out_transform[16]) {
    const float *transforms = &sc_mesh_instances[0].xform[0];
    const float *inv_transforms = &sc_mesh_instances[0].inv_xform[0];
    const int MeshInstancesStride = sizeof(mesh_instance_t) / sizeof(float);

    fvec<S> inv_transform[16];
    UNROLLED_FOR(i, 16, {
        out_transform[i] = gather(transforms + i, mi_index * MeshInstancesStride);
        inv_transform[i] = gather(inv_transforms + i, mi_index * MeshInstancesStride);
    })

    fvec<S> temp[3];
    cross(inout_tangent, inout_N, temp);
    const fvec<S> mask = length2(temp) == 0.0f;
    UNROLLED_FOR(i, 3, { where(mask, inout_tangent[i]) = P_ls[i]; })

    TransformNormal(inv_transform, inout_plane_N);
    TransformNormal(inv_transform, inout_N);
    TransformNormal(inv_transform, inout_B);
    TransformNormal(inv_transform, inout_T);
    TransformNormal(inv_transform, inout_tangent);
    TransformPoint(inv_transform, inout_ro_ls);
}

template <int S>
void FetchVertexAttribute3(const float *attribs, const ivec<S> vtx_indices[3], const fvec<S> &u, const fvec<S> &v,
                           const fvec<S> &w, fvec<S> out_A[3]) {
    static const int VtxStride = sizeof(vertex_t) / sizeof(float);

    const fvec<S> A1[3] = {gather(attribs + 0, vtx_indices[0] * VtxStride),
                           gather(attribs + 1, vtx_indices[0] * VtxStride),
                           gather(attribs + 2, vtx_indices[0] * VtxStride)};
    const fvec<S> A2[3] = {gather(attribs + 0, vtx_indices[1] * VtxStride),
                           gather(attribs + 1, vtx_indices[1] * VtxStride),
                           gather(attribs + 2, vtx_indices[1] * VtxStride)};
    const fvec<S> A3[3] = {gather(attribs + 0, vtx_indices[2] * VtxStride),
                           gather(attribs + 1, vtx_indices[2] * VtxStride),
                           gather(attribs + 2, vtx_indices[2] * VtxStride)};

    UNROLLED_FOR(i, 3, { out_A[i] = A1[i] * w + A2[i] * u + A3[i] * v; })
}

template <int S> void EnsureValidReflection(const fvec<S> Ng[3], const fvec<S> I[3], fvec<S> inout_N[3]) {
    fvec<S> R[3];
    UNROLLED_FOR(i, 3, { R[i] = 2.0f * dot3(inout_N, I) * inout_N[i] - I[i]; })

    // Reflection rays may always be at least as shallow as the incoming ray.
    const fvec<S> threshold = min(0.9f * dot3(Ng, I), 0.01f);

    const ivec<S> early_mask = simd_cast(dot3(Ng, R) < threshold);
    if (early_mask.all_zeros()) {
        return;
    }

    // Form coordinate system with Ng as the Z axis and N inside the X-Z-plane.
    // The X axis is found by normalizing the component of N that's orthogonal to Ng.
    // The Y axis isn't actually needed.
    const fvec<S> NdotNg = dot3(inout_N, Ng);

    fvec<S> X[3];
    UNROLLED_FOR(i, 3, { X[i] = inout_N[i] - NdotNg * Ng[i]; })
    safe_normalize(X);

    const fvec<S> Ix = dot3(I, X), Iz = dot3(I, Ng);
    const fvec<S> Ix2 = sqr(Ix), Iz2 = sqr(Iz);
    const fvec<S> a = Ix2 + Iz2;

    const fvec<S> b = safe_sqrtf(Ix2 * (a - (threshold * threshold)));
    const fvec<S> c = Iz * threshold + a;

    // Evaluate both solutions.
    // In many cases one can be immediately discarded (if N'.z would be imaginary or larger than
    // one), so check for that first. If no option is viable (might happen in extreme cases like N
    // being in the wrong hemisphere), give up and return Ng.
    const fvec<S> fac = fvec<S>{0.5f} / select(a != 0.0f, a, copysign(fvec<S>{FLT_EPS}, a));
    const fvec<S> N1_z2 = fac * (b + c), N2_z2 = fac * (-b + c);

    ivec<S> valid1 = simd_cast((N1_z2 > 1e-5f) & (N1_z2 <= (1.0f + 1e-5f)));
    ivec<S> valid2 = simd_cast((N2_z2 > 1e-5f) & (N2_z2 <= (1.0f + 1e-5f)));

    fvec<S> N_new[2] = {};

    if ((valid1 & valid2).not_all_zeros()) {
        // If both are possible, do the expensive reflection-based check.
        const fvec<S> N1[2] = {safe_sqrtf(1.0f - N1_z2), safe_sqrtf(N1_z2)};
        const fvec<S> N2[2] = {safe_sqrtf(1.0f - N2_z2), safe_sqrtf(N2_z2)};

        const fvec<S> R1 = 2 * (N1[0] * Ix + N1[1] * Iz) * N1[1] - Iz;
        const fvec<S> R2 = 2 * (N2[0] * Ix + N2[1] * Iz) * N2[1] - Iz;

        valid1 = simd_cast(R1 >= 1e-5f);
        valid2 = simd_cast(R2 >= 1e-5f);

        const ivec<S> mask = valid1 & valid2;

        const ivec<S> mask1 = mask & simd_cast(R1 < R2);
        UNROLLED_FOR(i, 2, { where(mask1, N_new[i]) = N1[i]; })
        const ivec<S> mask2 = mask & ~simd_cast(R1 < R2);
        UNROLLED_FOR(i, 2, { where(mask2, N_new[i]) = N2[i]; })

        const ivec<S> mask3 = ~mask & simd_cast(R1 > R2);
        UNROLLED_FOR(i, 2, { where(mask3, N_new[i]) = N1[i]; })
        const ivec<S> mask4 = ~mask & ~simd_cast(R1 > R2);
        UNROLLED_FOR(i, 2, { where(mask4, N_new[i]) = N2[i]; })
    }

    if ((valid1 | valid2).not_all_zeros()) {
        const ivec<S> exclude = ~(valid1 & valid2);

        // Only one solution passes the N'.z criterium, so pick that one.
        const fvec<S> Nz2 = select(valid1, N1_z2, N2_z2);

        where(exclude & (valid1 | valid2), N_new[0]) = safe_sqrtf(1.0f - Nz2);
        where(exclude & (valid1 | valid2), N_new[1]) = safe_sqrtf(Nz2);
    }

    UNROLLED_FOR(i, 3, {
        where(early_mask, inout_N[i]) = N_new[0] * X[i] + N_new[1] * Ng[i];
        where(early_mask & ~valid1 & ~valid2, inout_N[i]) = Ng[i];
    })
}

template <int S>
force_inline void world_from_tangent(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> V[3],
                                     fvec<S> out_V[3]) {
    UNROLLED_FOR(i, 3, { out_V[i] = V[0] * T[i] + V[1] * B[i] + V[2] * N[i]; })
}

template <int S>
force_inline void tangent_from_world(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> V[3],
                                     fvec<S> out_V[3]) {
    out_V[0] = dot3(V, T);
    out_V[1] = dot3(V, B);
    out_V[2] = dot3(V, N);
}

template <int S> force_inline fvec<S> cos(const fvec<S> &v) {
    fvec<S> ret;
    UNROLLED_FOR_S(i, S, { ret.template set<i>(cosf(v.template get<i>())); })
    return ret;
}

template <int S> force_inline fvec<S> sin(const fvec<S> &v) {
    fvec<S> ret;
    UNROLLED_FOR_S(i, S, { ret.template set<i>(sinf(v.template get<i>())); })
    return ret;
}

template <int S>
force_inline std::array<fvec<S>, 2> calc_alpha(const fvec<S> &roughness, const fvec<S> &anisotropy,
                                               const fvec<S> &regularize_alpha) {
    const fvec<S> roughness2 = sqr(roughness);
    const fvec<S> aspect = sqrt(1.0f - 0.9f * anisotropy);

    std::array<fvec<S>, 2> out_alpha;
    out_alpha[0] = (roughness2 / aspect);
    out_alpha[1] = (roughness2 * aspect);

    where(out_alpha[0] < regularize_alpha, out_alpha[0]) =
        clamp(2 * out_alpha[0], 0.25f * regularize_alpha, regularize_alpha);
    where(out_alpha[1] < regularize_alpha, out_alpha[1]) =
        clamp(2 * out_alpha[1], 0.25f * regularize_alpha, regularize_alpha);

    return out_alpha;
}

template <int S> force_inline fvec<S> F0_from_IOR(const fvec<S> &ior) {
    const fvec<S> t = (ior - 1.0f) / (ior + 1.0f); // ior >= 0 => denom >= 1
    return t * t;
}

// F82-tint Fresnel model used by Blender/Cycles for metallic Principled BSDF
template <int S> force_inline void fresnel_f82tint_B(const fvec<S> f0[3], const fvec<S> tint[3], fvec<S> out_b[3]) {
    const float f = 6.0f / 7.0f;
    const float f5 = (f * f) * (f * f) * f;
    UNROLLED_FOR(i, 3, {
        const fvec<S> f_schlick = mix(f0[i], fvec<S>{1.0f}, f5);
        out_b[i] = f_schlick * (7.0f / (f5 * f)) * (1.0f - tint[i]);
    })
}

template <int S>
force_inline void fresnel_f82(const fvec<S> &cosi, const fvec<S> f0[3], const fvec<S> b[3], fvec<S> out_col[3]) {
    const fvec<S> s = saturate(1.0f - cosi);
    const fvec<S> s5 = (s * s) * (s * s) * s;
    UNROLLED_FOR(i, 3, {
        const fvec<S> f_schlick = mix(f0[i], fvec<S>{1.0f}, s5);
        out_col[i] = saturate(f_schlick - b[i] * (cosi * s5 * s));
    })
}

template <int S> fvec<S> oren_nayar_G(const fvec<S> &cos_theta) {
    const fvec<S> sin_theta = safe_sqrt(1.0f - cos_theta * cos_theta);
    const fvec<S> theta = portable_acosf(clamp(cos_theta, -1.0f, 1.0f));
    const fvec<S> big =
        sin_theta * (theta - 2.0f / 3.0f - sin_theta * cos_theta) +
        (2.0f / 3.0f) * (sin_theta / max(cos_theta, FLT_EPS)) * (1.0f - (sin_theta * sin_theta) * sin_theta);
    const fvec<S> small = fvec<S>{0.5f * PI - 2.0f / 3.0f} - cos_theta;
    return select(cos_theta < 1e-6f, small, big);
}

// __sheen_ltc_lut[roughness_index][cosNI_index] = {transformA, transformB, albedo, 0}
template <int S> void sheen_ltc_lookup(const fvec<S> &cosNI, const fvec<S> &roughness, fvec<S> out_lut[4]) {
    const int res = 32;
    const fvec<S> x = saturate(cosNI) * float(res - 1);
    const fvec<S> y = saturate(roughness) * float(res - 1);

    const ivec<S> x0 = min(ivec<S>(x), res - 1), x1 = min(x0 + 1, res - 1);
    const ivec<S> y0 = min(ivec<S>(y), res - 1), y1 = min(y0 + 1, res - 1);
    const fvec<S> tx = x - fvec<S>(x0), ty = y - fvec<S>(y0);

    const ivec<S> o00 = (y0 * res + x0) * 4, o10 = (y0 * res + x1) * 4;
    const ivec<S> o01 = (y1 * res + x0) * 4, o11 = (y1 * res + x1) * 4;

    const fvec<S> w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty);
    const fvec<S> w01 = (1.0f - tx) * ty, w11 = tx * ty;

    const float *base = &Ray::__sheen_ltc_lut[0][0][0];
    UNROLLED_FOR(ch, 4, {
        const fvec<S> c00 = gather(base + ch, o00);
        const fvec<S> c10 = gather(base + ch, o10);
        const fvec<S> c01 = gather(base + ch, o01);
        const fvec<S> c11 = gather(base + ch, o11);
        out_lut[ch] = w00 * c00 + w10 * c10 + w01 * c01 + w11 * c11;
    })
}

template <int S> void sheen_local_frame(const fvec<S> N[3], const fvec<S> V[3], fvec<S> T[3], fvec<S> B[3]) {
    const fvec<S> ndotv = dot3(N, V);
    fvec<S> proj[3] = {V[0] - N[0] * ndotv, V[1] - N[1] * ndotv, V[2] - N[2] * ndotv};
    const fvec<S> len2 = dot3(proj, proj);

    // axis-picked fallback (used where the view is aligned with the normal)
    const fvec<S> use_x = abs(N[0]) > abs(N[2]);
    fvec<S> fb[3] = {select(use_x, -N[1], fvec<S>{0.0f}), select(use_x, N[0], -N[2]),
                     select(use_x, fvec<S>{0.0f}, N[1])};
    safe_normalize(fb);

    const fvec<S> proj_len = safe_sqrt(len2);
    UNROLLED_FOR(i, 3,
                 { T[i] = select(len2 > 1e-8f, proj[i] / select(proj_len != 0.0f, proj_len, fvec<S>{1.0f}), fb[i]); })
    cross(N, T, B);
}

// Bilinear lookup into ggx_E[ndotv_row][rough_col]
template <int S> fvec<S> ggx_E_lookup(const fvec<S> &ndotv, const fvec<S> &rough) {
    const int res = 32;
    const fvec<S> x = saturate(rough) * float(res - 1);
    const fvec<S> y = saturate(ndotv) * float(res - 1);

    const ivec<S> x0 = min(ivec<S>(x), res - 1), x1 = min(x0 + 1, res - 1);
    const ivec<S> y0 = min(ivec<S>(y), res - 1), y1 = min(y0 + 1, res - 1);
    const fvec<S> tx = x - fvec<S>(x0), ty = y - fvec<S>(y0);

    const float *base = &Ray::ggx_E[0][0];
    const fvec<S> c00 = gather(base, y0 * res + x0), c10 = gather(base, y0 * res + x1);
    const fvec<S> c01 = gather(base, y1 * res + x0), c11 = gather(base, y1 * res + x1);

    return (1.0f - tx) * (1.0f - ty) * c00 + tx * (1.0f - ty) * c10 + (1.0f - tx) * ty * c01 + tx * ty * c11;
}

// Linear lookup into ggx_Eavg[rough]
template <int S> fvec<S> ggx_Eavg_lookup(const fvec<S> &rough) {
    const int res = 32;
    const fvec<S> x = saturate(rough) * float(res - 1);
    const ivec<S> x0 = min(ivec<S>(x), res - 1), x1 = min(x0 + 1, res - 1);
    const fvec<S> tx = x - fvec<S>(x0);
    const float *base = &Ray::ggx_Eavg[0];
    return (1.0f - tx) * gather(base, x0) + tx * gather(base, x1);
}

template <int S>
force_inline fvec<S> trilerp_gather(const float *base, const ivec<S> off[8], const fvec<S> &tx, const fvec<S> &ty,
                                    const fvec<S> &tz) {
    const fvec<S> c000 = gather(base, off[0]), c100 = gather(base, off[1]);
    const fvec<S> c010 = gather(base, off[2]), c110 = gather(base, off[3]);
    const fvec<S> c001 = gather(base, off[4]), c101 = gather(base, off[5]);
    const fvec<S> c011 = gather(base, off[6]), c111 = gather(base, off[7]);
    const fvec<S> c00 = c000 + tx * (c100 - c000), c10 = c010 + tx * (c110 - c010);
    const fvec<S> c01 = c001 + tx * (c101 - c001), c11 = c011 + tx * (c111 - c011);
    const fvec<S> c0 = c00 + ty * (c10 - c00), c1 = c01 + ty * (c11 - c01);
    return c0 + tz * (c1 - c0);
}

template <int S> fvec<S> ggx_E_glass_lookup(const fvec<S> &ndotv, const fvec<S> &rough, const fvec<S> &ior_in) {
    const int res = 16;
    fvec<S> ior = ior_in;
    where(ior_in < 1.0f, ior) = fvec<S>{1.0f} / max(ior_in, FLT_EPS);

    const fvec<S> x = saturate(rough) * float(res - 1);
    const fvec<S> y = saturate(ndotv) * float(res - 1);
    const fvec<S> z = safe_sqrt(abs((ior - 1.0f) / (ior + 1.0f))) * float(res - 1); // ior >= 0 => denom >= 1

    const ivec<S> x0 = min(ivec<S>(x), res - 1), x1 = min(x0 + 1, res - 1);
    const ivec<S> y0 = min(ivec<S>(y), res - 1), y1 = min(y0 + 1, res - 1);
    const ivec<S> z0 = min(ivec<S>(z), res - 1), z1 = min(z0 + 1, res - 1);
    const fvec<S> tx = x - fvec<S>(x0), ty = y - fvec<S>(y0), tz = z - fvec<S>(z0);

    const int sz = res * res, sy = res;
    const ivec<S> off[8] = {(z0 * sz + y0 * sy) + x0, (z0 * sz + y0 * sy) + x1, (z0 * sz + y1 * sy) + x0,
                            (z0 * sz + y1 * sy) + x1, (z1 * sz + y0 * sy) + x0, (z1 * sz + y0 * sy) + x1,
                            (z1 * sz + y1 * sy) + x0, (z1 * sz + y1 * sy) + x1};

    const fvec<S> res_upper = trilerp_gather(&Ray::ggx_E_glass[0][0][0], off, tx, ty, tz);
    const fvec<S> res_lower = trilerp_gather(&Ray::ggx_E_glass_inv[0][0][0], off, tx, ty, tz);
    return select(ior_in > 1.0f, res_upper, res_lower);
}

template <int S> fvec<S> ggx_Eavg_glass_lookup(const fvec<S> &rough, const fvec<S> &ior_in) {
    const int res = 16;
    fvec<S> ior = ior_in;
    where(ior_in < 1.0f, ior) = fvec<S>{1.0f} / max(ior_in, FLT_EPS);

    const fvec<S> x = saturate(rough) * float(res - 1);
    const fvec<S> z = safe_sqrt(abs((ior - 1.0f) / (ior + 1.0f))) * float(res - 1); // ior >= 0 => denom >= 1

    const ivec<S> x0 = min(ivec<S>(x), res - 1), x1 = min(x0 + 1, res - 1);
    const ivec<S> z0 = min(ivec<S>(z), res - 1), z1 = min(z0 + 1, res - 1);
    const fvec<S> tx = x - fvec<S>(x0), tz = z - fvec<S>(z0);

    const ivec<S> o00 = z0 * res + x0, o01 = z0 * res + x1, o10 = z1 * res + x0, o11 = z1 * res + x1;

    const float *base_u = &Ray::ggx_Eavg_glass[0][0], *base_l = &Ray::ggx_Eavg_glass_inv[0][0];
    const fvec<S> cu0 = gather(base_u, o00) + tx * (gather(base_u, o01) - gather(base_u, o00));
    const fvec<S> cu1 = gather(base_u, o10) + tx * (gather(base_u, o11) - gather(base_u, o10));
    const fvec<S> cl0 = gather(base_l, o00) + tx * (gather(base_l, o01) - gather(base_l, o00));
    const fvec<S> cl1 = gather(base_l, o10) + tx * (gather(base_l, o11) - gather(base_l, o10));

    return select(ior_in > 1.0f, cu0 + tz * (cu1 - cu0), cl0 + tz * (cl1 - cl0));
}

//
// From "A Fast and Robust Method for Avoiding Self-Intersection"
//
template <int S> void offset_ray(const fvec<S> p[3], const fvec<S> n[3], fvec<S> out_p[3]) {
    static const float Origin = 1.0f / 32.0f;
    static const float FloatScale = 1.0f / 65536.0f;
    static const float IntScale = 128.0f; // 256.0f;

    ivec<S> of_i[3] = {ivec<S>{IntScale * n[0]}, ivec<S>{IntScale * n[1]}, ivec<S>{IntScale * n[2]}};
    UNROLLED_FOR(i, 3, { where(p[i] < 0.0f, of_i[i]) = -of_i[i]; })

    const fvec<S> p_i[3] = {simd_cast(simd_cast(p[0]) + of_i[0]), simd_cast(simd_cast(p[1]) + of_i[1]),
                            simd_cast(simd_cast(p[2]) + of_i[2])};

    UNROLLED_FOR(i, 3, {
        out_p[i] = p_i[i];
        where(abs(p[i]) < Origin, out_p[i]) = fmadd(fvec<S>{FloatScale}, n[i], p[i]);
    })
}

// http://jcgt.org/published/0007/04/01/paper.pdf
template <int S>
void SampleVNDF_Hemisphere_CrossSect(const fvec<S> Vh[3], const fvec<S> &U1, const fvec<S> &U2, fvec<S> out_Nh[3]) {
    // orthonormal basis (with special case if cross product is zero)
    const fvec<S> lensq = Vh[0] * Vh[0] + Vh[1] * Vh[1];

    fvec<S> T1[3] = {{1.0f}, {0.0f}, {0.0f}};
    const fvec<S> denom = safe_sqrt(lensq);
    // pred on the denom itself: lensq == 0 implies safe_sqrt gives 0 and Vh.xy == 0 too (0/0)
    const fvec<S> t1_den = select(denom != 0.0f, denom, fvec<S>{1.0f});
    where(lensq > 0.0f, T1[0]) = -Vh[1] / t1_den;
    where(lensq > 0.0f, T1[1]) = Vh[0] / t1_den;

    fvec<S> T2[3];
    cross(Vh, T1, T2);
    // parameterization of the projected area
    const fvec<S> r = sqrt(U1);
    const fvec<S> phi = 2.0f * PI * U2;
    fvec<S> sin_phi, cos_phi;
    portable_sincos(phi, sin_phi, cos_phi);
    const fvec<S> t1 = r * cos_phi;
    fvec<S> t2 = r * sin_phi;
    const fvec<S> s = 0.5f * (1.0f + Vh[2]);
    t2 = (1.0f - s) * sqrt(1.0f - t1 * t1) + s * t2;
    // reprojection onto hemisphere
    UNROLLED_FOR(i, 3, { out_Nh[i] = t1 * T1[i] + t2 * T2[i] + sqrt(max(0.0f, 1.0f - t1 * t1 - t2 * t2)) * Vh[i]; })
}

// Concentric square->disk map: the return value is the disk radius (its square is the uniform radial CDF)
// and out_cos/out_sin the disk point's unit direction, so callers apply their own radial CDF with no division.
template <int S> fvec<S> concentric_disk(const fvec<S> &u, const fvec<S> &v, fvec<S> &out_cos, fvec<S> &out_sin) {
    const fvec<S> sx = 2.0f * u - 1.0f;
    const fvec<S> sy = 2.0f * v - 1.0f;

    const fvec<S> mask = abs(sx) > abs(sy);
    const fvec<S> r = select(mask, sx, sy);
    const fvec<S> num = select(mask, sy, sx);
    // sx == sy == 0 (u == v == 0.5 exactly) would divide by zero; any direction is valid there
    const fvec<S> ratio = num / select(r != 0.0f, r, fvec<S>{1.0f});
    const fvec<S> theta = select(mask, 0.25f * PI * ratio, 0.5f * PI - 0.25f * PI * ratio);

    // r is signed (that is how the square's left half reaches -x): the disk point is r*(cos,sin), so the
    // sign belongs to the direction, not the radius, or callers that use only the direction flip azimuth
    portable_sincos(theta, out_sin, out_cos);
    const fvec<S> neg_r = r < 0.0f;
    out_cos = select(neg_r, -out_cos, out_cos);
    out_sin = select(neg_r, -out_sin, out_sin);
    return abs(r);
}

// https://arxiv.org/pdf/2306.05044.pdf
template <int S> void SampleVNDF_Hemisphere_SphCap(const fvec<S> Vh[3], const fvec<S> rand[2], fvec<S> out_Nh[3]) {
    fvec<S> cs, sn;
    const fvec<S> r = concentric_disk(rand[0], rand[1], cs, sn);
    const fvec<S> z = fmadd(1.0f - r * r, 1.0f + Vh[2], -Vh[2]);
    const fvec<S> radius = sqrt(saturate(1.0f - z * z));
    out_Nh[0] = Vh[0] + cs * radius;
    out_Nh[1] = Vh[1] + sn * radius;
    out_Nh[2] = Vh[2] + z;
}

// https://gpuopen.com/download/publications/Bounded_VNDF_Sampling_for_Smith-GGX_Reflections.pdf
template <int S>
void SampleVNDF_Hemisphere_SphCap_Bounded(const fvec<S> Ve[3], const fvec<S> Vh[3], const fvec<S> alpha[2],
                                          const fvec<S> rand[2], fvec<S> out_Nh[3]) {
    // sample a spherical cap in (-Vh.z, 1]
    fvec<S> cs, sn;
    const fvec<S> r = concentric_disk(rand[0], rand[1], cs, sn);
    const fvec<S> a = saturate(min(alpha[0], alpha[1]));
    const fvec<S> s = 1.0f + sqrt(Ve[0] * Ve[0] + Ve[1] * Ve[1]);
    const fvec<S> a2 = a * a, s2 = s * s;
    const fvec<S> k = (1.0f - a2) * s2 / (s2 + a2 * Ve[2] * Ve[2]);
    const fvec<S> b = select(Ve[2] > 0.0f, k * Vh[2], Vh[2]);
    const fvec<S> z = fmadd(1.0f - r * r, 1.0f + b, -b);
    const fvec<S> radius = sqrt(saturate(1.0f - z * z));
    out_Nh[0] = Vh[0] + cs * radius;
    out_Nh[1] = Vh[1] + sn * radius;
    out_Nh[2] = Vh[2] + z;
}

// Input Ve: view direction
// Input alpha_x, alpha_y: roughness parameters
// Input U1, U2: uniform random numbers
// Output Ne: normal sampled with PDF D_Ve(Ne) = G1(Ve) * max(0, dot(Ve, Ne)) * D(Ne) / Ve.z
template <int S>
void SampleGGX_VNDF(const fvec<S> Ve[3], const fvec<S> alpha[2], const fvec<S> rand[2], fvec<S> out_V[3]) {
    // transforming the view direction to the hemisphere configuration
    fvec<S> Vh[3] = {alpha[0] * Ve[0], alpha[1] * Ve[1], Ve[2]};
    safe_normalize(Vh);
    // sample the hemisphere
    fvec<S> Nh[3];
    SampleVNDF_Hemisphere_SphCap(Vh, rand, Nh);
    // transforming the normal back to the ellipsoid configuration
    out_V[0] = alpha[0] * Nh[0];
    out_V[1] = alpha[1] * Nh[1];
    out_V[2] = max(0.0f, Nh[2]);
    safe_normalize(out_V);
}

template <int S>
void SampleGGX_VNDF_Bounded(const fvec<S> Ve[3], const fvec<S> alpha[2], const fvec<S> rand[2], fvec<S> out_V[3]) {
    // transforming the view direction to the hemisphere configuration
    fvec<S> Vh[3] = {alpha[0] * Ve[0], alpha[1] * Ve[1], Ve[2]};
    safe_normalize(Vh);
    // sample the hemisphere
    fvec<S> Nh[3];
    SampleVNDF_Hemisphere_SphCap_Bounded(Ve, Vh, alpha, rand, Nh);
    // transforming the normal back to the ellipsoid configuration
    out_V[0] = alpha[0] * Nh[0];
    out_V[1] = alpha[1] * Nh[1];
    out_V[2] = max(0.0f, Nh[2]);
    safe_normalize(out_V);
}

template <int S>
fvec<S> GGX_VNDF_Reflection_Bounded_PDF(const fvec<S> &D, const fvec<S> view_dir_ts[3], const fvec<S> alpha[2]) {
    const fvec<S> ai[2] = {alpha[0] * view_dir_ts[0], alpha[1] * view_dir_ts[1]};
    const fvec<S> len2 = ai[0] * ai[0] + ai[1] * ai[1];
    const fvec<S> t = sqrt(len2 + view_dir_ts[2] * view_dir_ts[2]);

    fvec<S> ret = D * ((t - view_dir_ts[2]) / max(2.0f * len2, FLT_EPS));

    const fvec<S> a = saturate(min(alpha[0], alpha[1]));
    const fvec<S> s = 1.0f + sqrt(view_dir_ts[0] * view_dir_ts[0] + view_dir_ts[1] * view_dir_ts[1]);
    const fvec<S> a2 = a * a, s2 = s * s;
    const fvec<S> k = (1.0f - a2) * s2 / (s2 + a2 * view_dir_ts[2] * view_dir_ts[2]);
    const fvec<S> den2 = 2.0f * (k * view_dir_ts[2] + t);
    // gate on the denominator, not the vz branch leg: alpha-0 lanes with vz == 0 hit den2 == 0 & D == 0
    // (REF twin is plain here, so live lanes are provably nonzero - only mask-off lanes take the 1.0)
    where(view_dir_ts[2] >= 0.0f, ret) = D / select(den2 != 0.0f, den2, fvec<S>{1.0f});

    return ret;
}

// Smith shadowing function. Takes already-squared alpha
template <int S> force_inline fvec<S> G1_lambda(const fvec<S> Ve[3], const fvec<S> &alpha2_x, const fvec<S> &alpha2_y) {
    return (-1.0f +
            safe_sqrt(1.0f + (alpha2_x * Ve[0] * Ve[0] + alpha2_y * Ve[1] * Ve[1]) / max(Ve[2] * Ve[2], FLT_EPS))) /
           2.0f;
}

template <int S> force_inline fvec<S> G1(const fvec<S> Ve[3], fvec<S> alpha_x, fvec<S> alpha_y) {
    return 1.0f / (1.0f + G1_lambda(Ve, alpha_x * alpha_x, alpha_y * alpha_y));
}

template <int S> fvec<S> D_GTR1(const fvec<S> &NDotH, const fvec<S> &a) {
    const fvec<S> a2 = sqr(a);
    const fvec<S> t = 1.0f + (a2 - 1.0f) * NDotH * NDotH;
    const fvec<S> den = PI * log(a2) * t;
    return select(a < 1.0f, (a2 - 1.0f) / select(den != 0.0f, den, fvec<S>{1.0f}), fvec<S>{1.0f / PI});
}

template <int S> fvec<S> D_GGX(const fvec<S> H[3], const fvec<S> &alpha_x, const fvec<S> &alpha_y) {
    const fvec<S> sx = -H[0] / select(H[2] * alpha_x != 0.0f, H[2] * alpha_x, fvec<S>{INFINITY});
    const fvec<S> sy = -H[1] / select(H[2] * alpha_y != 0.0f, H[2] * alpha_y, fvec<S>{INFINITY});
    const fvec<S> s1 = 1.0f + sx * sx + sy * sy;
    const fvec<S> cos_theta_h4 = H[2] * H[2] * H[2] * H[2];
    return select(H[2] != 0.0f, fvec<S>{1.0f} / max((s1 * s1) * PI * alpha_x * alpha_y * cos_theta_h4, FLT_EPS),
                  fvec<S>{0.0f});
}

template <int S> void create_tbn(const fvec<S> N[3], fvec<S> out_T[3], fvec<S> out_B[3]) {
    fvec<S> U[3] = {1.0f, 0.0f, 0.0f};
    where(N[1] < 0.999f, U[0]) = 0.0f;
    where(N[1] < 0.999f, U[1]) = 1.0f;

    cross(U, N, out_T);
    safe_normalize(out_T);

    cross(N, out_T, out_B);
}

template <int S>
void map_to_cone(const fvec<S> &r1, const fvec<S> &r2, const fvec<S> N[3], const fvec<S> &radius, fvec<S> out_V[3]) {
    const fvec<S> offset[2] = {2.0f * r1 - 1.0f, 2.0f * r2 - 1.0f};

    UNROLLED_FOR(i, 3, { out_V[i] = N[i]; })

    // offset == 0 (exact rand 0.5s) => REF returns N early: predicated denoms keep both branch legs out of 0/0
    const ivec<S> off1_nz = simd_cast(offset[1] != 0.0f), off0_nz = simd_cast(offset[0] != 0.0f);
    fvec<S> r = offset[1];
    fvec<S> theta = 0.5f * PI * (1.0f - 0.5f * offset[0] / select(off1_nz, offset[1], fvec<S>{1.0f}));

    where(abs(offset[0]) > abs(offset[1]), r) = offset[0];
    where(abs(offset[0]) > abs(offset[1]), theta) = 0.25f * PI * offset[1] / select(off0_nz, offset[0], fvec<S>{1.0f});

    fvec<S> sincos_theta[2];
    portable_sincos(theta, sincos_theta[0], sincos_theta[1]);
    const fvec<S> uv[2] = {radius * r * sincos_theta[1], radius * r * sincos_theta[0]};

    fvec<S> normalized_N[3] = {N[0], N[1], N[2]};
    normalize(normalized_N);

    fvec<S> LT[3], LB[3];
    create_tbn(normalized_N, LT, LB);

    UNROLLED_FOR(i, 3, { out_V[i] = N[i] + uv[0] * LT[i] + uv[1] * LB[i]; })

    const fvec<S> mask = (offset[0] == 0.0f & offset[1] == 0.0f);
    UNROLLED_FOR(i, 3, { where(mask, out_V[i]) = N[i]; })
}

template <int S>
force_inline fvec<S> sphere_intersection(const float center[3], const float radius, const fvec<S> ro[3],
                                         const fvec<S> rd[3]) {
    const fvec<S> oc[3] = {ro[0] - center[0], ro[1] - center[1], ro[2] - center[2]};
    const fvec<S> a = dot3(rd, rd);
    const fvec<S> b = 2 * dot3(oc, rd);
    const fvec<S> c = dot3(oc, oc) - radius * radius;
    const fvec<S> discriminant = b * b - 4 * a * c;
    // degenerate lanes exist (shading point on the light sphere => rd == 0 after normalize, num == 0):
    // keep the old eps floor, verbatim
    return (-b - safe_sqrt(discriminant)) / max(2 * a, FLT_EPS);
}

template <int S> force_inline fvec<S> schlick_weight(const fvec<S> &u) {
    const fvec<S> m = saturate(1.0f - u);
    return pow5(m);
}

force_inline float fresnel_dielectric_cos(float cosi, float eta) {
    // compute fresnel reflectance without explicitly computing the refracted direction
    float c = fabsf(cosi);
    float g = eta * eta - 1 + c * c;
    float result;

    if (g > 0) {
        g = sqrtf(g);
        float A = (g - c) / (g + c);
        float B = (c * (g + c) - 1) / (c * (g - c) + 1);
        result = 0.5f * A * A * (1 + B * B);
    } else {
        result = 1.0f; /* TIR (no refracted component) */
    }

    return result;
}

template <int S> fvec<S> fresnel_dielectric_cos(const fvec<S> &cosi, const fvec<S> &eta) {
    // compute fresnel reflectance without explicitly computing the refracted direction
    fvec<S> c = abs(cosi);
    fvec<S> g = eta * eta - 1 + c * c;
    const fvec<S> mask = (g > 0.0f);

    g = safe_sqrt(g);
    // safe_sqrt clamps TIR lanes to g == 0, then c == 1 makes B's denom exact 0/0: predicate off-gate lanes
    const fvec<S> A = (g - c) / select(g + c != 0.0f, g + c, fvec<S>{1.0f});
    const fvec<S> Bden = c * (g - c) + 1;
    const fvec<S> B = (c * (g + c) - 1) / select(Bden != 0.0f, Bden, fvec<S>{1.0f});

    return select(mask, 0.5f * A * A * (1 + B * B), fvec<S>{1.0f} /* TIR (no refracted component) */);
}

template <int S>
void get_lobe_weights(const fvec<S> &base_color_lum, const fvec<S> &sheen_lum, const fvec<S> &spec_color_lum,
                      const fvec<S> &specular, const fvec<S> &metallic, const float transmission, const float clearcoat,
                      lobe_weights_t<S> &out_weights) {
    // taken from Cycles
    out_weights.diffuse = base_color_lum * (1.0f - metallic) * (1.0f - transmission);
    const fvec<S> final_transmission = transmission * (1.0f - metallic);
    out_weights.specular = 0.0f;

    auto temp_mask = (specular != 0.0f | metallic != 0.0f);
    where(temp_mask, out_weights.specular) = spec_color_lum * (1.0f - final_transmission);

    out_weights.clearcoat = clearcoat * (1.0f - metallic);
    out_weights.refraction = final_transmission * base_color_lum;
    // sheen sits on top of the stack (like in Cycles), not attenuated by metallic/transmission
    out_weights.sheen = sheen_lum;

    const fvec<S> total_weight =
        out_weights.diffuse + out_weights.sheen + out_weights.specular + out_weights.clearcoat + out_weights.refraction;

    // mirror the GPU lobe gate (shade.comp if (total != 0)): mask-off lanes divide, but total == 0 means
    // all five numerators are 0 too - denom predication keeps the 0/0 INVALID out, values stay 0 like old guard
    const ivec<S> total_nonzero = simd_cast(total_weight != 0.0f);
    const fvec<S> w_denom = select(total_nonzero, total_weight, fvec<S>{1.0f});
    where(total_nonzero, out_weights.diffuse) = out_weights.diffuse / w_denom;
    where(total_nonzero, out_weights.sheen) = out_weights.sheen / w_denom;
    where(total_nonzero, out_weights.specular) = out_weights.specular / w_denom;
    where(total_nonzero, out_weights.clearcoat) = out_weights.clearcoat / w_denom;
    where(total_nonzero, out_weights.refraction) = out_weights.refraction / w_denom;
}

template <int S> force_inline fvec<S> power_heuristic(const fvec<S> &a, const fvec<S> &b) {
    // load-bearing clamp: both pdfs == 0 (light miss / zero pdfs) is routine, mis_weight must come out 0
    const fvec<S> t = a * a;
    return t / max(b * b + t, FLT_EPS);
}

template <int S>
force_inline ivec<S> quadratic(const fvec<S> &a, const fvec<S> &b, const fvec<S> &c, fvec<S> &t0, fvec<S> &t1) {
    const fvec<S> d = b * b - 4.0f * a * c;
    const fvec<S> sqrt_d = safe_sqrt(d);
    const fvec<S> q = select(b < 0.0f, -0.5f * (b - sqrt_d), -0.5f * (b + sqrt_d));
    // load-bearing eps sign-preserving guards: degenerate quad (a == 0) and zero root (c == 0 => q == 0)
    t0 = q / select(a != 0.0f, a, copysign(fvec<S>{FLT_EPS}, a));
    t1 = c / select(q != 0.0f, q, copysign(fvec<S>{FLT_EPS}, q));
    return simd_cast(d >= 0.0f);
}

template <int S> force_inline fvec<S> ngon_rad(const fvec<S> &theta, const float n) {
    // TODO: Simplify!
    return portable_cos(fvec<S>{PI / n}) /
           portable_cos(theta - (2.0f * PI / n) * floor((n * theta + PI) / (2.0f * PI)));
}

template <int S>
void get_pix_dirs(const float w, const float h, const camera_t &cam, const float k, const float fov_k, const fvec<S> &x,
                  const fvec<S> &y, const fvec<S> origin[3], fvec<S> d[3]) {
    fvec<S> _dx = 2 * fov_k * (x / w + cam.shift[0] / k) - fov_k;
    fvec<S> _dy = 2 * fov_k * (-y / h + cam.shift[1]) + fov_k;

    d[0] = cam.origin[0] + k * _dx * cam.side[0] + _dy * cam.up[0] + cam.fwd[0] * cam.focus_distance;
    d[1] = cam.origin[1] + k * _dx * cam.side[1] + _dy * cam.up[1] + cam.fwd[1] * cam.focus_distance;
    d[2] = cam.origin[2] + k * _dx * cam.side[2] + _dy * cam.up[2] + cam.fwd[2] * cam.focus_distance;

    d[0] = d[0] - origin[0];
    d[1] = d[1] - origin[1];
    d[2] = d[2] - origin[2];

    normalize(d);
}

template <int S> void push_ior_stack(const ivec<S> &_mask, fvec<S> stack[4], const fvec<S> &val) {
    fvec<S> active_lanes = simd_cast(_mask);
    for (int n = 0; n < 3; ++n) {
        const fvec<S> mask = active_lanes & (stack[n] < 0.0f);
        where(mask, stack[n]) = val;
        active_lanes &= ~mask;
    }
    // slot 3: replace regardless of sign
    where(active_lanes, stack[3]) = val;
}

template <int S> fvec<S> pop_ior_stack(const ivec<S> &_mask, fvec<S> stack[4], const fvec<S> &default_value = {1.0f}) {
    fvec<S> ret = default_value;
    fvec<S> active_lanes = simd_cast(_mask);
    for (int n = 3; n >= 0; --n) {
        const fvec<S> mask = active_lanes & (stack[n] > 0.0f);
        where(mask, ret) = stack[n];
        where(mask, stack[n]) = -1.0f;
        active_lanes &= ~mask;
    }
    return ret;
}

template <int S>
fvec<S> peek_ior_stack(const fvec<S> stack[4], const ivec<S> &_skip_first, const fvec<S> &default_value = {1.0f}) {
    fvec<S> ret = default_value;
    fvec<S> skip_first = simd_cast(_skip_first);
    fvec<S> mask = (stack[3] > 0.0f);
    mask &= ~std::exchange(skip_first, skip_first & ~mask);
    where(mask, ret) = stack[3];
    fvec<S> active_lanes = ~mask;
    for (int n = 2; n >= 0; --n) {
        mask = active_lanes & (stack[n] > 0.0f);
        mask &= ~std::exchange(skip_first, skip_first & ~mask);
        where(mask, ret) = stack[n];
        active_lanes &= ~mask;
    }
    return ret;
}

template <int S> fvec<S> approx_atan2(const fvec<S> &y, const fvec<S> &x) {
    fvec<S> t0, t1, t3, t4;

    t3 = abs(x);
    t1 = abs(y);
    t0 = max(t3, t1);
    t1 = min(t3, t1);
    t3 = 1.0f / select(t0 != 0.0f, t0, fvec<S>{FLT_EPS}); // atan2(0,0): t1 * inf would be INVALID
    t3 = t1 * t3;

    t4 = t3 * t3;
    t0 = -0.013480470f;
    t0 = t0 * t4 + 0.057477314f;
    t0 = t0 * t4 - 0.121239071f;
    t0 = t0 * t4 + 0.195635925f;
    t0 = t0 * t4 - 0.332994597f;
    t0 = t0 * t4 + 0.999995630f;
    t3 = t0 * t3;

    where(abs(y) > abs(x), t3) = 1.570796327f - t3;
    where(x < 0.0f, t3) = 3.141592654f - t3;
    where(y < 0.0f, t3) = -t3;

    return t3;
}

template <int S>
force_inline fvec<S> cos_sub_clamped(const fvec<S> &sinTheta_a, const fvec<S> &cosTheta_a, const fvec<S> &sinTheta_b,
                                     const fvec<S> &cosTheta_b) {
    fvec<S> ret = cosTheta_a * cosTheta_b + sinTheta_a * sinTheta_b;
    where(cosTheta_a > cosTheta_b, ret) = 1.0f;
    return ret;
}

template <int S>
force_inline fvec<S> sin_sub_clamped(const fvec<S> &sinTheta_a, const fvec<S> &cosTheta_a, const fvec<S> &sinTheta_b,
                                     const fvec<S> &cosTheta_b) {
    fvec<S> ret = sinTheta_a * cosTheta_b - cosTheta_a * sinTheta_b;
    where(cosTheta_a > cosTheta_b, ret) = 0.0f;
    return ret;
}

force_inline fvec4 decode_oct_dir(const uint32_t oct) {
    fvec4 ret = 0.0f;
    ret.set<0>(-1.0f + 2.0f * float((oct >> 16) & 0x0000ffff) / 65535.0f);
    ret.set<1>(-1.0f + 2.0f * float(oct & 0x0000ffff) / 65535.0f);
    ret.set<2>(1.0f - fabsf(ret.get<0>()) - fabsf(ret.get<1>()));
    if (ret.get<2>() < 0.0f) {
        const float temp = ret.get<0>();
        ret.set<0>((1.0f - fabsf(ret.get<1>())) * copysignf(1.0f, temp));
        ret.set<1>((1.0f - fabsf(temp)) * copysignf(1.0f, ret.get<1>()));
    }
    return normalize(ret);
}

template <int S> force_inline std::array<fvec<S>, 3> decode_oct_dir(const uvec<S> &oct) {
    const uvec<S> x = (oct >> 16) & 0x0000ffff;
    const uvec<S> y = oct & 0x0000ffff;
    std::array<fvec<S>, 3> out_dir;
    out_dir[0] = -1.0f + 2.0f * fvec<S>(x) / 65535.0f;
    out_dir[1] = -1.0f + 2.0f * fvec<S>(y) / 65535.0f;
    out_dir[2] = 1.0f - abs(out_dir[0]) - abs(out_dir[1]);
    const fvec<S> temp = out_dir[0];
    where(out_dir[2] < 0.0f, out_dir[0]) = (1.0f - abs(out_dir[1])) * copysign(1.0f, temp);
    where(out_dir[2] < 0.0f, out_dir[1]) = (1.0f - abs(temp)) * copysign(1.0f, out_dir[1]);
    normalize(out_dir.data());
    return out_dir;
}

force_inline fvec2 decode_cosines(const uint32_t val) {
    const uvec2 ab = uvec2((val >> 16) & 0x0000ffff, (val & 0x0000ffff));
    return 2.0f * (fvec2(ab) / 65534.0f) - 1.0f;
}

template <int S> force_inline std::array<fvec<S>, 2> decode_cosines(const uvec<S> &val) {
    const uvec<S> a = (val >> 16) & 0x0000ffff;
    const uvec<S> b = (val & 0x0000ffff);
    std::array<fvec<S>, 2> ret;
    ret[0] = 2.0f * (fvec<S>(a) / 65534.0f) - 1.0f;
    ret[1] = 2.0f * (fvec<S>(b) / 65534.0f) - 1.0f;
    return ret;
}

// 8-bit packed variants (compact light tree: axis is an oct pair, cos_omega_ne a cos pair)
force_inline fvec4 decode_oct_dir8(const uint16_t oct) {
    fvec4 ret = 0.0f;
    ret.set<0>(-1.0f + 2.0f * float((oct >> 8) & 0xff) / 255.0f);
    ret.set<1>(-1.0f + 2.0f * float(oct & 0xff) / 255.0f);
    ret.set<2>(1.0f - fabsf(ret.get<0>()) - fabsf(ret.get<1>()));
    if (ret.get<2>() < 0.0f) {
        const float temp = ret.get<0>();
        ret.set<0>((1.0f - fabsf(ret.get<1>())) * copysignf(1.0f, temp));
        ret.set<1>((1.0f - fabsf(temp)) * copysignf(1.0f, ret.get<1>()));
    }
    return normalize(ret);
}

template <int S> force_inline std::array<fvec<S>, 3> decode_oct_dir8(const ivec<S> &oct) {
    const ivec<S> x = (oct >> 8) & 0xff;
    const ivec<S> y = oct & 0xff;
    std::array<fvec<S>, 3> out_dir;
    out_dir[0] = -1.0f + 2.0f * fvec<S>(x) / 255.0f;
    out_dir[1] = -1.0f + 2.0f * fvec<S>(y) / 255.0f;
    out_dir[2] = 1.0f - abs(out_dir[0]) - abs(out_dir[1]);
    const fvec<S> temp = out_dir[0];
    where(out_dir[2] < 0.0f, out_dir[0]) = (1.0f - abs(out_dir[1])) * copysign(1.0f, temp);
    where(out_dir[2] < 0.0f, out_dir[1]) = (1.0f - abs(temp)) * copysign(1.0f, out_dir[1]);
    normalize(out_dir.data());
    return out_dir;
}

// Origin normal for light-tree culling: bit16 validity + Ray::EncodeOctDir8 oct8 pair; 0 (zero-initialized ray) = cull
// disabled
force_inline fvec4 decode_n_oct(const uint32_t n_oct) {
    return n_oct != 0u ? decode_oct_dir8(uint16_t(n_oct & 0xffffu)) : fvec4(0.0f);
}

template <int S> force_inline std::array<fvec<S>, 3> decode_n_oct(const uvec<S> &n_oct) {
    const std::array<fvec<S>, 3> dir = decode_oct_dir8<S>(ivec<S>(n_oct & 0xffffu));
    const ivec<S> valid = ivec<S>(n_oct != 0u);
    std::array<fvec<S>, 3> out;
    UNROLLED_FOR(j, 3, { out[j] = 0.0f; })
    UNROLLED_FOR(j, 3, { where(valid, out[j]) = dir[j]; })
    return out;
}

template <int S> force_inline uvec<S> encode_n_oct(const fvec<S> N[3]) {
    // mirrors Ref::encode_n_oct bit-for-bit per lane (bit16 validity + EncodeOctDir8 packing); guarded denom keeps
    // masked-off lanes trap-free
    const fvec<S> sum = abs(N[0]) + abs(N[1]) + abs(N[2]);
    const fvec<S> v0 = N[0] / max(sum, FLT_EPS), v1 = N[1] / max(sum, FLT_EPS), v2 = N[2] / max(sum, FLT_EPS);
    fvec<S> x = v0, y = v1;
    where(v2 < 0.0f, x) = (1.0f - abs(v1)) * copysign(1.0f, v0);
    where(v2 < 0.0f, y) = (1.0f - abs(v0)) * copysign(1.0f, v1);
    const uvec<S> packed = (uvec<S>(255.0f * max(min((x + 1.0f) / 2.0f, 1.0f), 0.0f) + 0.5f) << 8) |
                           uvec<S>(255.0f * max(min((y + 1.0f) / 2.0f, 1.0f), 0.0f) + 0.5f);
    return (packed | uvec<S>(0x10000u)) & uvec<S>(simd_cast(sum > 0.0f));
}

force_inline fvec2 decode_cosines8(const uint16_t val) {
    const uvec2 ab = uvec2((val >> 8) & 0xff, val & 0xff);
    return 2.0f * (fvec2(ab) / 254.0f) - 1.0f;
}

template <int S> force_inline std::array<fvec<S>, 2> decode_cosines8(const ivec<S> &val) {
    const ivec<S> a = (val >> 8) & 0xff;
    const ivec<S> b = val & 0xff;
    std::array<fvec<S>, 2> ret;
    ret[0] = 2.0f * (fvec<S>(a) / 254.0f) - 1.0f;
    ret[1] = 2.0f * (fvec<S>(b) / 254.0f) - 1.0f;
    return ret;
}

// Child flux of the compact light tree: 8-bit fraction of the parent's flux, cube-coded
template <int S> force_inline fvec<S> decode_flux(const uint8_t *p) {
    const fvec<S> v = fvec<S>(load_cwbvh_bytes<S>(p)) * (1.0f / 255.0f);
    return v * v * v;
}

// oct8 n_oct quantization angular error is ~0.011 rad; the cull must clear it to stay conservative
constexpr float OCT8_CULL_MARGIN = 0.02f;
// grazing-weight floor: guards grazing importance collapsing to exactly 0; measured floor 0 vs 0.05 is golden-neutral
constexpr float GRAZE_W_FLOOR = 0.05f;

template <int S>
void calc_lnode_importance(const light_cwbvh_node_t &n, const float bbox_min[3][8], const float bbox_max[3][8],
                           const float P[3], float importance[8]) {
    for (int i = 0; i < 8; i += S) {
        fvec<S> imp = decode_flux<S>(&n.flux[i]);

        const ivec<S> mask = simd_cast(fvec<S>{&bbox_min[0][i], vector_aligned} > -MAX_DIST);
        if (mask.not_all_zeros()) {
            const std::array<fvec<S>, 3> axis = decode_oct_dir8<S>(load_cwbvh_halfs<S>(&n.axis[i]));
            const fvec<S> ext[3] = {fvec<S>{&bbox_max[0][i], vector_aligned} - fvec<S>{&bbox_min[0][i], vector_aligned},
                                    fvec<S>{&bbox_max[1][i], vector_aligned} - fvec<S>{&bbox_min[1][i], vector_aligned},
                                    fvec<S>{&bbox_max[2][i], vector_aligned} -
                                        fvec<S>{&bbox_min[2][i], vector_aligned}};
            const fvec<S> extent = 0.5f * length(ext);

            const fvec<S> pc[3] = {
                0.5f * (fvec<S>{&bbox_min[0][i], vector_aligned} + fvec<S>{&bbox_max[0][i], vector_aligned}),
                0.5f * (fvec<S>{&bbox_min[1][i], vector_aligned} + fvec<S>{&bbox_max[1][i], vector_aligned}),
                0.5f * (fvec<S>{&bbox_min[2][i], vector_aligned} + fvec<S>{&bbox_max[2][i], vector_aligned})};
            fvec<S> wi[3] = {P[0] - pc[0], P[1] - pc[1], P[2] - pc[2]};
            fvec<S> dist2 = dot3(wi, wi);
            fvec<S> dist = sqrt(dist2);
            UNROLLED_FOR(j, 3, { wi[j] = wi[j] / max(dist, FLT_EPS); })

            const fvec<S> v_len2 = max(dist2, extent);

            const fvec<S> cos_omega_w = dot3(axis.data(), wi);
            const fvec<S> sin_omega_w = safe_sqrt(1.0f - cos_omega_w * cos_omega_w);

            fvec<S> cos_omega_b = safe_sqrt(1.0f - (extent * extent) / max(dist2, FLT_EPS));
            where(dist2 < extent * extent, cos_omega_b) = -1.0f;
            const fvec<S> sin_omega_b = sqrt(1.0f - cos_omega_b * cos_omega_b);

            const std::array<fvec<S>, 2> cos_omega_ne = decode_cosines8<S>(load_cwbvh_halfs<S>(&n.cos_omega_ne[i]));
            const fvec<S> sin_omega_n = sqrt(1.0f - cos_omega_ne[0] * cos_omega_ne[0]);

            const fvec<S> cos_omega_x = cos_sub_clamped(sin_omega_w, cos_omega_w, sin_omega_n, cos_omega_ne[0]);
            const fvec<S> sin_omega_x = sin_sub_clamped(sin_omega_w, cos_omega_w, sin_omega_n, cos_omega_ne[0]);
            const fvec<S> cos_omega = cos_sub_clamped(sin_omega_x, cos_omega_x, sin_omega_b, cos_omega_b);

            where(mask, imp) *= select(cos_omega > cos_omega_ne[1], (cos_omega / v_len2), fvec<S>{0.0f});
        }

        imp.store_to(&importance[i], vector_aligned);
    }
}

template <int S>
void calc_lnode_importance(const light_cwbvh_node_t &n, const fvec<S> P[3], const fvec<S> N[3], fvec<S> importance[8]) {
    // Unpack bounds (pow2 step, same encoding as the box test)
    const float decode_step[3] = {pow2FromExp(n.ch_exp[0]), pow2FromExp(n.ch_exp[1]), pow2FromExp(n.ch_exp[2])};
    alignas(32) float bbox_min[3][8], bbox_max[3][8];
    const ivec<S> has_n = simd_cast(abs(N[0]) + abs(N[1]) + abs(N[2]) > fvec<S>{0.0f});
    for (int i = 0; i < 8; ++i) {
        bbox_min[0][i] = bbox_min[1][i] = bbox_min[2][i] = -MAX_DIST;
        bbox_max[0][i] = bbox_max[1][i] = bbox_max[2][i] = MAX_DIST;
        if (n.ch_bbox_min[0][i] != 0xff || n.ch_bbox_max[0][i] != 0) {
            bbox_min[0][i] = n.bbox_min[0] + n.ch_bbox_min[0][i] * decode_step[0];
            bbox_min[1][i] = n.bbox_min[1] + n.ch_bbox_min[1][i] * decode_step[1];
            bbox_min[2][i] = n.bbox_min[2] + n.ch_bbox_min[2][i] * decode_step[2];

            bbox_max[0][i] = n.bbox_min[0] + n.ch_bbox_max[0][i] * decode_step[0];
            bbox_max[1][i] = n.bbox_min[1] + n.ch_bbox_max[1][i] * decode_step[1];
            bbox_max[2][i] = n.bbox_min[2] + n.ch_bbox_max[2][i] * decode_step[2];
        }
    }

    for (int i = 0; i < 8; ++i) {
        const fvec<S> fv = float(n.flux[i]) * (1.0f / 255.0f);
        fvec<S> imp = fv * fv * fv;

        if (bbox_min[0][i] > -MAX_DIST) {
            const fvec4 axis = decode_oct_dir8(n.axis[i]);
            const float ext[3] = {bbox_max[0][i] - bbox_min[0][i], bbox_max[1][i] - bbox_min[1][i],
                                  bbox_max[2][i] - bbox_min[2][i]};
            const float extent = 0.5f * sqrtf(ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]);

            const float pc[3] = {0.5f * (bbox_min[0][i] + bbox_max[0][i]), 0.5f * (bbox_min[1][i] + bbox_max[1][i]),
                                 0.5f * (bbox_min[2][i] + bbox_max[2][i])};
            fvec<S> wi[3] = {P[0] - pc[0], P[1] - pc[1], P[2] - pc[2]};
            const fvec<S> dist2 = dot3(wi, wi);
            const fvec<S> dist = sqrt(dist2);
            UNROLLED_FOR(j, 3, { wi[j] = wi[j] / max(dist, FLT_EPS); })

            const fvec<S> v_len2 = max(dist2, extent);

            const fvec<S> cos_omega_w = dot3(value_ptr(axis), wi);
            const fvec<S> sin_omega_w = safe_sqrt(1.0f - cos_omega_w * cos_omega_w);

            fvec<S> cos_omega_b = safe_sqrt(1.0f - (extent * extent) / max(dist2, FLT_EPS));
            where(dist2 < extent * extent, cos_omega_b) = -1.0f;
            const fvec<S> sin_omega_b = sqrt(1.0f - cos_omega_b * cos_omega_b);

            const fvec2 cos_omega_ne = decode_cosines8(n.cos_omega_ne[i]);
            const float sin_omega_n = sqrtf(1.0f - cos_omega_ne.get<0>() * cos_omega_ne.get<0>());

            const fvec<S> cos_omega_x =
                cos_sub_clamped(sin_omega_w, cos_omega_w, fvec<S>{sin_omega_n}, fvec<S>{cos_omega_ne.get<0>()});
            const fvec<S> sin_omega_x =
                sin_sub_clamped(sin_omega_w, cos_omega_w, fvec<S>{sin_omega_n}, fvec<S>{cos_omega_ne.get<0>()});
            const fvec<S> cos_omega = cos_sub_clamped(sin_omega_x, cos_omega_x, sin_omega_b, cos_omega_b);

            imp *= select(cos_omega > cos_omega_ne.get<1>(), cos_omega / max(v_len2, FLT_EPS), fvec<S>{0.0f});

            // grazing weight: cos(min footprint angle) on the child's bounding sphere; the plane-support test
            // with the oct8 margin does the culling. N == 0 (gate-off lanes) disables both
            const fvec<S> cos_i = fvec<S>{0.0f} - (N[0] * wi[0] + N[1] * wi[1] + N[2] * wi[2]);
            const fvec<S> sin_i = safe_sqrt(1.0f - cos_i * cos_i);
            fvec<S> w = cos_sub_clamped(sin_i, cos_i, sin_omega_b, cos_omega_b);
            where(cos_i >= cos_omega_b, w) = 1.0f;
            where(has_n, imp) *= max(w, fvec<S>{GRAZE_W_FLOOR});
            const fvec<S> plane_back = N[0] * (pc[0] - P[0]) + N[1] * (pc[1] - P[1]) + N[2] * (pc[2] - P[2]) +
                                       0.5f * (ext[0] * abs(N[0]) + ext[1] * abs(N[1]) + ext[2] * abs(N[2]));
            where(has_n & simd_cast(plane_back < -OCT8_CULL_MARGIN * (dist + 2.0f * extent)), imp) = 0.0f;
        }

        importance[i] = imp;
    }
}

template <int S> uvec<S> calc_grid_level(const fvec<S> p[3], const cache_grid_params_t &params) {
    const fvec<S> dist2 = distance2(p, params.cam_pos_curr);
    const fvec<S> ret =
        clamp(floor(0.5 * log_base(dist2, params.log_base) + HASH_GRID_LEVEL_BIAS), 1.0f, HASH_GRID_LEVEL_BIT_MASK);
    return uvec<S>(ret);
}

// guard is semantic, not exception-only: dot == +-0 must clamp, else spread_attenuation gets -inf -> inf attenuation
template <int S> fvec<S> tan_angle(const fvec<S> a[3], const fvec<S> b[3]) {
    fvec<S> temp[3];
    cross(a, b, temp);
    const fvec<S> d = dot3(a, b);
    return length(temp) / select(d != 0.0f, d, copysign(fvec<S>{FLT_EPS}, d));
}

template <int S> fvec<S> tan_angle(const fvec<S> a[3], const float b[3]) {
    fvec<S> temp[3];
    cross(a, b, temp);
    const fvec<S> d = dot3(a, b);
    return length(temp) / select(d != 0.0f, d, copysign(fvec<S>{FLT_EPS}, d));
}

template <int S>
fvec<S> spread_attenuation(const fvec<S> D[3], const fvec<S> light_fwd[3], const float tan_half_spread,
                           const float spread_normalization) {
    const fvec<S> temp[3] = {-D[0], -D[1], -D[2]};
    const fvec<S> tan_a = tan_angle(temp, light_fwd);
    return max((tan_half_spread - tan_a) * spread_normalization, 0.0f);
}

template <int S>
fvec<S> spread_attenuation(const fvec<S> D[3], const float light_fwd[3], const float tan_half_spread,
                           const float spread_normalization) {
    const fvec<S> temp[3] = {-D[0], -D[1], -D[2]};
    const fvec<S> tan_a = tan_angle(temp, light_fwd);
    return max((tan_half_spread - tan_a) * spread_normalization, 0.0f);
}

template <int S> struct spread_shape_t {
    fvec<S> pos[3], u[3], v[3], area;
    ivec<S> ok, subrect;
};

// Spread-footprint domain clamp, bit-mirror of Ray::Ref::spread_clamp_rect; ok=false lanes
// contribute exactly zero at P (caller must zero pdf).
template <int S> void spread_clamp_rect(const fvec<S> P[3], const light_t &l, spread_shape_t<S> &sh) {
    UNROLLED_FOR(i, 3, {
        sh.pos[i] = l.rect.pos[i];
        sh.u[i] = l.rect.u[i];
        sh.v[i] = l.rect.v[i];
    })
    sh.area = l.rect.area;
    sh.ok = simd_cast(fvec<S>{1.0f} > fvec<S>{0.0f});
    sh.subrect = simd_cast(fvec<S>{0.0f} > fvec<S>{1.0f});
    if (l.rect.spread_normalization <= 0.0f)
        return; // identity shape, all lanes ok

    float fwd0[3];
    cross(l.rect.u, l.rect.v, fwd0);
    normalize(fwd0);
    const float len_u = sqrtf(l.rect.u[0] * l.rect.u[0] + l.rect.u[1] * l.rect.u[1] + l.rect.u[2] * l.rect.u[2]);
    const float len_v = sqrtf(l.rect.v[0] * l.rect.v[0] + l.rect.v[1] * l.rect.v[1] + l.rect.v[2] * l.rect.v[2]);
    const fvec<S> un0[3] = {l.rect.u[0] * (1.0f / len_u), l.rect.u[1] * (1.0f / len_u), l.rect.u[2] * (1.0f / len_u)};
    const fvec<S> vn0[3] = {l.rect.v[0] * (1.0f / len_v), l.rect.v[1] * (1.0f / len_v), l.rect.v[2] * (1.0f / len_v)};

    fvec<S> dP[3];
    UNROLLED_FOR(i, 3, { dP[i] = P[i] - sh.pos[i]; })
    const fvec<S> t = dot3(dP, fwd0);
    const fvec<S> r = t * l.rect.tan_half_spread;
    fvec<S> closest[3];
    UNROLLED_FOR(i, 3, { closest[i] = P[i] - t * fvec<S>{fwd0[i]}; })
    fvec<S> dc[3];
    UNROLLED_FOR(i, 3, { dc[i] = closest[i] - sh.pos[i]; })
    const fvec<S> su = dot3(dc, un0), sv = dot3(dc, vn0);
    const fvec<S> minu = max(su - r, fvec<S>{-0.5f * len_u}), maxu = min(su + r, fvec<S>{0.5f * len_u});
    const fvec<S> minv = max(sv - r, fvec<S>{-0.5f * len_v}), maxv = min(sv + r, fvec<S>{0.5f * len_v});
    sh.ok = ~simd_cast((minu >= maxu) | (minv >= maxv));

    const fvec<S> lu_ = maxu - minu, lv_ = maxv - minv;
    UNROLLED_FOR(i, 3, {
        where(sh.ok, sh.pos[i]) =
            sh.pos[i] + un0[i] * (fvec<S>{0.5f} * (minu + maxu)) + vn0[i] * (fvec<S>{0.5f} * (minv + maxv));
        where(sh.ok, sh.u[i]) = un0[i] * lu_;
        where(sh.ok, sh.v[i]) = vn0[i] * lv_;
    })
    where(sh.ok, sh.area) = lu_ * lv_;
}

template <int S> void spread_clamp_disk(const fvec<S> P[3], const light_t &l, spread_shape_t<S> &sh) {
    UNROLLED_FOR(i, 3, {
        sh.pos[i] = l.disk.pos[i];
        sh.u[i] = l.disk.u[i];
        sh.v[i] = l.disk.v[i];
    })
    sh.area = l.disk.area;
    sh.ok = simd_cast(fvec<S>{1.0f} > fvec<S>{0.0f});
    sh.subrect = simd_cast(fvec<S>{0.0f} > fvec<S>{1.0f});
    if (l.disk.spread_normalization <= 0.0f)
        return; // identity shape, all lanes ok

    float fwd0[3];
    cross(l.disk.u, l.disk.v, fwd0);
    normalize(fwd0);
    const float len_u = sqrtf(l.disk.u[0] * l.disk.u[0] + l.disk.u[1] * l.disk.u[1] + l.disk.u[2] * l.disk.u[2]);
    const float len_v = sqrtf(l.disk.v[0] * l.disk.v[0] + l.disk.v[1] * l.disk.v[1] + l.disk.v[2] * l.disk.v[2]);
    const fvec<S> un0[3] = {l.disk.u[0] * (1.0f / len_u), l.disk.u[1] * (1.0f / len_u), l.disk.u[2] * (1.0f / len_u)};
    const fvec<S> vn0[3] = {l.disk.v[0] * (1.0f / len_v), l.disk.v[1] * (1.0f / len_v), l.disk.v[2] * (1.0f / len_v)};

    fvec<S> dP[3];
    UNROLLED_FOR(i, 3, { dP[i] = P[i] - sh.pos[i]; })
    const fvec<S> t = dot3(dP, fwd0);
    const fvec<S> r = t * l.disk.tan_half_spread;
    sh.ok = simd_cast(r > fvec<S>{0.0f});

    fvec<S> closest[3];
    UNROLLED_FOR(i, 3, { closest[i] = P[i] - t * fvec<S>{fwd0[i]}; })
    fvec<S> dc[3];
    UNROLLED_FOR(i, 3, { dc[i] = closest[i] - sh.pos[i]; })
    const fvec<S> su = dot3(dc, un0), sv = dot3(dc, vn0);

    ivec<S> do_bbox, do_spread;
    if (len_u == len_v) {
        const float rr = 0.5f * len_u;
        fvec<S> off[3];
        UNROLLED_FOR(i, 3, { off[i] = fvec<S>{l.disk.pos[i]} - closest[i]; })
        const fvec<S> dist = length(off);
        sh.ok &= simd_cast(dist < fvec<S>{rr} + r);
        const fvec<S> dev = abs(fvec<S>{rr} - r);
        const ivec<S> inside = simd_cast(dist <= dev) & simd_cast(r < fvec<S>{rr}) & sh.ok;
        const ivec<S> intersect = simd_cast(dist > dev) & sh.ok;
        const fvec<S> sel_dist = select(dist != fvec<S>{0.0f}, dist, fvec<S>{1.0f});

        const fvec<S> lu_ = fvec<S>{rr} + r - dist;
        const ivec<S> wide = simd_cast(abs(fvec<S>{rr * rr} - r * r) >= dist * dist);
        const fvec<S> chord = dist + (r * r - fvec<S>{rr * rr}) / sel_dist;
        const fvec<S> lv_ = select(wide, fvec<S>{2.0f} * min(fvec<S>{rr}, r),
                                   sqrt(max(fvec<S>{4.0f} * r * r - chord * chord, fvec<S>{0.0f})));
        do_bbox = intersect & simd_cast(lu_ * lv_ < min(fvec<S>{PI * rr * rr}, fvec<S>{PI} * r * r));
        do_spread = (inside | (intersect & ~do_bbox & simd_cast(fvec<S>{PI} * r * r < fvec<S>{PI * rr * rr}))) & sh.ok;
        if (do_bbox.not_all_zeros()) {
            const fvec<S> fwdS[3] = {fvec<S>{fwd0[0]}, fvec<S>{fwd0[1]}, fvec<S>{fwd0[2]}};
            fvec<S> au[3], av[3];
            UNROLLED_FOR(i, 3, { au[i] = off[i] * (fvec<S>{1.0f} / sel_dist); })
            cross(fwdS, au, av);
            UNROLLED_FOR(i, 3, {
                where(do_bbox, sh.pos[i]) =
                    fvec<S>{0.5f} * (fvec<S>{l.disk.pos[i]} + closest[i] + au[i] * (r - fvec<S>{rr}));
                where(do_bbox, sh.u[i]) = au[i] * lu_;
                where(do_bbox, sh.v[i]) = av[i] * lv_;
            })
            where(do_bbox, sh.area) = lu_ * lv_;
            sh.subrect = do_bbox;
        }
    } else {
        const fvec<S> minu = max(su - r, fvec<S>{-0.5f * len_u}), maxu = min(su + r, fvec<S>{0.5f * len_u});
        const fvec<S> minv = max(sv - r, fvec<S>{-0.5f * len_v}), maxv = min(sv + r, fvec<S>{0.5f * len_v});
        sh.ok &= ~simd_cast((minu >= maxu) | (minv >= maxv));
        const fvec<S> lu_ = maxu - minu, lv_ = maxv - minv;
        do_bbox = sh.ok & simd_cast(lu_ * lv_ < min(fvec<S>{0.25f * PI * len_u * len_v}, fvec<S>{PI} * r * r));
        do_spread = sh.ok & ~do_bbox & simd_cast(fvec<S>{PI} * r * r < fvec<S>{0.25f * PI * len_u * len_v});
        if (do_bbox.not_all_zeros()) {
            UNROLLED_FOR(i, 3, {
                where(do_bbox, sh.pos[i]) =
                    sh.pos[i] + un0[i] * (fvec<S>{0.5f} * (minu + maxu)) + vn0[i] * (fvec<S>{0.5f} * (minv + maxv));
                where(do_bbox, sh.u[i]) = un0[i] * lu_;
                where(do_bbox, sh.v[i]) = vn0[i] * lv_;
            })
            where(do_bbox, sh.area) = lu_ * lv_;
            sh.subrect = do_bbox;
        }
    }
    if (do_spread.not_all_zeros()) {
        UNROLLED_FOR(i, 3, {
            where(do_spread, sh.pos[i]) = sh.pos[i] + un0[i] * su + vn0[i] * sv;
            where(do_spread, sh.u[i]) = un0[i] * (fvec<S>{2.0f} * r);
            where(do_spread, sh.v[i]) = vn0[i] * (fvec<S>{2.0f} * r);
        })
        where(do_spread, sh.area) = fvec<S>{PI} * r * r;
    }
}

} // namespace NS
} // namespace Ray

template <int DimX, int DimY>
void Ray::NS::GeneratePrimaryRays(const camera_t &cam, const rect_t &rect, int w, int h, const uint32_t rand_seq[],
                                  const uint32_t rand_seed, const float filter_table[], const int iteration,
                                  const uint16_t required_samples[], aligned_vector<ray_data_t<DimX * DimY>> &out_rays,
                                  aligned_vector<hit_data_t<DimX * DimY>> &out_inters) {
    const int S = DimX * DimY;
    static_assert(S <= 16, "!");

    const float k = float(w) / float(h);

    const float temp = tanf(0.5f * cam.fov * PI / 180.0f);
    const float fov_k = temp * cam.focus_distance;
    const float spread_angle = atanf(2.0f * temp / float(h));

    const auto off_x = ivec<S>{rays_layout_x, vector_aligned}, off_y = ivec<S>{rays_layout_y, vector_aligned};

    const int x_res = (rect.w + DimX - 1) / DimX, y_res = (rect.h + DimY - 1) / DimY;

    size_t i = 0;
    out_rays.resize(x_res * y_res);
    out_inters.resize(x_res * y_res);

    for (int y = rect.y; y < rect.y + rect.h; y += DimY) {
        for (int x = rect.x; x < rect.x + rect.w; x += DimX) {
            ray_data_t<S> &out_r = out_rays[i];

            const ivec<S> ixx = x + off_x, iyy = y + off_y;
            const ivec<S> ixx_clamped = min(ixx, w - 1), iyy_clamped = min(iyy, h - 1);

            ivec<S> req_samples = INT_MAX;
            if (required_samples) {
                UNROLLED_FOR_S(j, S, {
                    req_samples.template set<j>(
                        required_samples[iyy_clamped.template get<j>() * w + ixx_clamped.template get<j>()]);
                })
            }

            out_r.mask = (ixx < w) & (iyy < h) & (req_samples >= iteration);

            auto fxx = fvec<S>(ixx), fyy = fvec<S>(iyy);

            const uvec<S> px_hash = hash(uvec<S>((ixx << 16) | iyy));
            const uvec<S> rand_hash = hash_combine(px_hash, rand_seed);

            std::array<fvec<S>, 2> filter_rand =
                get_scrambled_2d_rand(uvec<S>(uint32_t(RAND_DIM_FILTER)), rand_hash, iteration - 1, rand_seq);
            if (cam.filter != ePixelFilter::Box) {
                filter_rand[0] *= float(FILTER_TABLE_SIZE - 1);
                filter_rand[1] *= float(FILTER_TABLE_SIZE - 1);

                const ivec<S> index_x = min(ivec<S>(filter_rand[0]), FILTER_TABLE_SIZE - 1),
                              index_y = min(ivec<S>(filter_rand[1]), FILTER_TABLE_SIZE - 1);

                const ivec<S> nindex_x = min(index_x + 1, FILTER_TABLE_SIZE - 1),
                              nindex_y = min(index_y + 1, FILTER_TABLE_SIZE - 1);

                const fvec<S> tx = filter_rand[0] - fvec<S>(index_x), ty = filter_rand[1] - fvec<S>(index_y);

                const fvec<S> data0_x = gather(filter_table, index_x), data1_x = gather(filter_table, nindex_x);
                const fvec<S> data0_y = gather(filter_table, index_y), data1_y = gather(filter_table, nindex_y);

                filter_rand[0] = (1.0f - tx) * data0_x + tx * data1_x;
                filter_rand[1] = (1.0f - ty) * data0_y + ty * data1_y;
            }

            fxx += filter_rand[0];
            fyy += filter_rand[1];

            fvec<S> offset[2] = {0.0f, 0.0f};
            if (cam.fstop > 0.0f) {
                const std::array<fvec<S>, 2> lens_rand =
                    get_scrambled_2d_rand(uvec<S>(uint32_t(RAND_DIM_LENS)), rand_hash, iteration - 1, rand_seq);

                offset[0] = 2.0f * lens_rand[0] - 1.0f;
                offset[1] = 2.0f * lens_rand[1] - 1.0f;

                const ivec<S> off1_nz = simd_cast(offset[1] != 0.0f), off0_nz = simd_cast(offset[0] != 0.0f);
                fvec<S> r = offset[1],
                        theta = 0.5f * PI - 0.25f * PI * offset[0] / select(off1_nz, offset[1], fvec<S>{1.0f});
                where(abs(offset[0]) > abs(offset[1]), r) = offset[0];
                where(abs(offset[0]) > abs(offset[1]), theta) =
                    0.25f * PI * offset[1] / select(off0_nz, offset[0], fvec<S>{1.0f});

                if (cam.lens_blades) {
                    r *= ngon_rad(theta, float(cam.lens_blades));
                }

                theta += cam.lens_rotation;

                fvec<S> sincos_theta[2];
                portable_sincos(theta, sincos_theta[0], sincos_theta[1]);

                const ivec<S> mask = simd_cast(offset[0] != 0.0f | offset[1] != 0.0f);
                where(mask, offset[0]) = 0.5f * r * sincos_theta[1] / cam.lens_ratio;
                where(mask, offset[1]) = 0.5f * r * sincos_theta[0];

                const float coc = 0.5f * (cam.focal_length / cam.fstop);
                offset[0] *= coc * cam.sensor_height;
                offset[1] *= coc * cam.sensor_height;
            }

            const fvec<S> _origin[3] = {{cam.origin[0] + cam.side[0] * offset[0] + cam.up[0] * offset[1]},
                                        {cam.origin[1] + cam.side[1] * offset[0] + cam.up[1] * offset[1]},
                                        {cam.origin[2] + cam.side[2] * offset[0] + cam.up[2] * offset[1]}};

            fvec<S> _d[3], _dx[3], _dy[3];
            get_pix_dirs(float(w), float(h), cam, k, fov_k, fxx, fyy, _origin, _d);
            get_pix_dirs(float(w), float(h), cam, k, fov_k, fxx + 1.0f, fyy, _origin, _dx);
            get_pix_dirs(float(w), float(h), cam, k, fov_k, fxx, fyy + 1.0f, _origin, _dy);

            const fvec<S> clip_start = cam.clip_start / dot3(_d, cam.fwd);

            for (int j = 0; j < 3; j++) {
                out_r.d[j] = _d[j];
                out_r.o[j] = _origin[j] + _d[j] * clip_start;
                out_r.c[j] = {1.0f};
                out_r.fw[j] = {1.0f};
            }

            // air ior is implicit
            out_r.ior[0] = out_r.ior[1] = out_r.ior[2] = out_r.ior[3] = -1.0f;

            out_r.cone_width = 0.0f;
            out_r.cone_spread = spread_angle;

            out_r.pdf = {1e6f};
            out_r.xy = uvec<S>((ixx << 16) | iyy);
            out_r.depth = pack_ray_type(RAY_TYPE_CAMERA);
            out_r.depth |= pack_depth(ivec<S>{0}, ivec<S>{0}, ivec<S>{0}, ivec<S>{0});

            hit_data_t<S> &out_i = out_inters[i++];
            out_i = {};
            out_i.t = (cam.clip_end / dot3(_d, cam.fwd)) - clip_start;
        }
    }

    out_rays.resize(i);
    out_inters.resize(i);
}

template <int DimX, int DimY>
void Ray::NS::SampleMeshInTextureSpace(int iteration, int obj_index, int uv_layer, const mesh_t &mesh,
                                       const mesh_instance_t &mi, const uint32_t *vtx_indices, const vertex_t *vertices,
                                       const rect_t &r, int width, int height, const uint32_t rand_seq[],
                                       aligned_vector<ray_data_t<DimX * DimY>> &out_rays,
                                       aligned_vector<hit_data_t<DimX * DimY>> &out_inters) {
    const int S = DimX * DimY;
    static_assert(S <= 16, "!");

    out_rays.resize(r.w * r.h / S + ((r.w * r.h) % S != 0));
    out_inters.resize(out_rays.size());

    const auto off_x = ivec<S>{rays_layout_x}, off_y = ivec<S>{rays_layout_y};

    size_t count = 0;
    for (int y = r.y; y < r.y + r.h - (r.h & (DimY - 1)); y += DimY) {
        for (int x = r.x; x < r.x + r.w - (r.w & (DimX - 1)); x += DimX) {
            const ivec<S> ixx = x + off_x, iyy = ivec<S>(y) + off_y;

            ray_data_t<S> &out_ray = out_rays[count];
            hit_data_t<S> &out_inter = out_inters[count];
            count++;

            out_ray.xy = uvec<S>((ixx << 16) | iyy);
            out_ray.c[0] = out_ray.c[1] = out_ray.c[2] = 1.0f;
            out_ray.fw[0] = out_ray.fw[1] = out_ray.fw[2] = 1.0f;
            out_ray.cone_width = 0.0f;
            out_ray.cone_spread = 0.0f;
            out_inter.v = -1.0f;
        }
    }

    const ivec4 irect_min = {r.x, r.y, 0, 0}, irect_max = {r.x + r.w - 1, r.y + r.h - 1, 0, 0};
    const fvec4 size = {float(width), float(height), 0.0f, 0.0f};

    for (uint32_t tri = mesh.tris_index; tri < mesh.tris_index + mesh.tris_count; tri++) {
        const vertex_t &v0 = vertices[vtx_indices[tri * 3 + 0]];
        const vertex_t &v1 = vertices[vtx_indices[tri * 3 + 1]];
        const vertex_t &v2 = vertices[vtx_indices[tri * 3 + 2]];

        // TODO: use uv_layer
        const auto t0 = fvec4{v0.t[0], 1.0f - v0.t[1], 0.0f, 0.0f} * size;
        const auto t1 = fvec4{v1.t[0], 1.0f - v1.t[1], 0.0f, 0.0f} * size;
        const auto t2 = fvec4{v2.t[0], 1.0f - v2.t[1], 0.0f, 0.0f} * size;

        fvec4 bbox_min = t0, bbox_max = t0;

        bbox_min = min(bbox_min, t1);
        bbox_min = min(bbox_min, t2);

        bbox_max = max(bbox_max, t1);
        bbox_max = max(bbox_max, t2);

        ivec4 ibbox_min = ivec4(bbox_min), ibbox_max = ivec4{int(roundf(bbox_max[0])), int(roundf(bbox_max[1])), 0, 0};

        if (ibbox_max[0] < irect_min[0] || ibbox_max[1] < irect_min[1] || ibbox_min[0] > irect_max[0] ||
            ibbox_min[1] > irect_max[1]) {
            continue;
        }

        ibbox_min = max(ibbox_min, irect_min);
        ibbox_max = min(ibbox_max, irect_max);

        ibbox_min.set<0>(ibbox_min[0] - (ibbox_min[0] % DimX));
        ibbox_min.set<1>(ibbox_min[1] - (ibbox_min[1] % DimY));
        ibbox_max.set<0>(ibbox_max[0] + (((ibbox_max[0] + 1) % DimX) ? (DimX - (ibbox_max[0] + 1) % DimX) : 0));
        ibbox_max.set<1>(ibbox_max[1] + (((ibbox_max[1] + 1) % DimY) ? (DimY - (ibbox_max[1] + 1) % DimY) : 0));

        const fvec4 d01 = t0 - t1, d12 = t1 - t2, d20 = t2 - t0;

        float area = d01[0] * d20[1] - d20[0] * d01[1];
        if (area < FLT_EPS) {
            continue;
        }

        const float inv_area = 1.0f / area;

        for (int y = ibbox_min[1]; y <= ibbox_max[1]; y += DimY) {
            for (int x = ibbox_min[0]; x <= ibbox_max[0]; x += DimX) {
                const ivec<S> ixx = x + off_x, iyy = ivec<S>(y) + off_y;

                const int ndx = ((y - r.y) / DimY) * (r.w / DimX) + (x - r.x) / DimX;
                ray_data_t<S> &out_ray = out_rays[ndx];
                hit_data_t<S> &out_inter = out_inters[ndx];

                // NOTE: temporarily broken
                fvec<S> rxx = 0.0f;
                fvec<S> ryy = 0.0f;

                // UNROLLED_FOR_S(i, S, {
                //     float _unused;
                //     rxx.template set<i>(modff(rand_seq[RAND_DIM_FILTER_U] + rxx.template get<i>(), &_unused));
                //     ryy.template set<i>(modff(rand_seq[RAND_DIM_FILTER_V] + ryy.template get<i>(), &_unused));
                // })

                const fvec<S> fxx = fvec<S>{ixx} + rxx, fyy = fvec<S>{iyy} + ryy;

                fvec<S> u = d01[0] * (fyy - t0[1]) - d01[1] * (fxx - t0[0]),
                        v = d12[0] * (fyy - t1[1]) - d12[1] * (fxx - t1[0]),
                        w = d20[0] * (fyy - t2[1]) - d20[1] * (fxx - t2[0]);

                const fvec<S> fmask = (u >= -FLT_EPS) & (v >= -FLT_EPS) & (w >= -FLT_EPS);
                const ivec<S> imask = simd_cast(fmask);

                if (imask.not_all_zeros()) {
                    u *= inv_area;
                    v *= inv_area;
                    w *= inv_area;

                    const fvec<S> _p[3] = {v0.p[0] * v + v1.p[0] * w + v2.p[0] * u,
                                           v0.p[1] * v + v1.p[1] * w + v2.p[1] * u,
                                           v0.p[2] * v + v1.p[2] * w + v2.p[2] * u},
                                  _n[3] = {v0.n[0] * v + v1.n[0] * w + v2.n[0] * u,
                                           v0.n[1] * v + v1.n[1] * w + v2.n[1] * u,
                                           v0.n[2] * v + v1.n[2] * w + v2.n[2] * u};

                    fvec<S> p[3], n[3];

                    TransformPoint(_p, mi.xform, p);
                    TransformNormal(_n, mi.inv_xform, n);

                    UNROLLED_FOR(i, 3, { where(fmask, out_ray.o[i]) = p[i] + n[i]; })
                    UNROLLED_FOR(i, 3, { where(fmask, out_ray.d[i]) = -n[i]; })
                    // where(fmask, out_ray.ior) = 1.0f;
                    where(fmask, out_ray.depth) = pack_ray_type(RAY_TYPE_DIFFUSE);
                    where(fmask, out_ray.depth) |= pack_depth(ivec<S>{0}, ivec<S>{0}, ivec<S>{0}, ivec<S>{0});

                    where(imask, out_inter.prim_index) = tri;
                    where(imask, out_inter.obj_index) = obj_index;
                    where(fmask, out_inter.t) = 1.0f;
                    where(fmask, out_inter.u) = w;
                    where(fmask, out_inter.v) = u;
                }
            }
        }
    }
}

// Applies the index map produced by SortRays_CPU: lane l of out packet i is ray perm[i*S + l]
template <int S>
int Ray::NS::GatherRays(Span<const ray_data_t<S>> rays, const uint32_t perm[], Span<ray_data_t<S>> out_rays) {
    const int rays_count = int(out_rays.size());
    assert(rays_count <= int(rays.size()));

    // Every ray_data_t field is an array of 4-byte lanes, so a single word-offset index vector feeds all
    // gathers: word(ray) = (ray >> log2(S)) * struct_words + (ray & (S-1)); the field picks the base address.
    // gather() is the hardware instruction on AVX2/AVX512 and the portable per-lane form elsewhere.
    constexpr int struct_words = int(sizeof(ray_data_t<S>) / 4);
    constexpr int lane_bits = (S == 4 ? 2 : (S == 8 ? 3 : (S == 16 ? 4 : 0)));
    static_assert((1 << lane_bits) == S, "ray packet size must be a power of two");

    const char *const rb = reinterpret_cast<const char *>(rays.data());
    const int *const f_mask = reinterpret_cast<const int *>(rb + offsetof(ray_data_t<S>, mask));
    const float *const f_o = reinterpret_cast<const float *>(rb + offsetof(ray_data_t<S>, o));
    const float *const f_d = reinterpret_cast<const float *>(rb + offsetof(ray_data_t<S>, d));
    const float *const f_c = reinterpret_cast<const float *>(rb + offsetof(ray_data_t<S>, c));
    const float *const f_fw = reinterpret_cast<const float *>(rb + offsetof(ray_data_t<S>, fw));
    const float *const f_ior = reinterpret_cast<const float *>(rb + offsetof(ray_data_t<S>, ior));
    const float *const f_pdf = reinterpret_cast<const float *>(rb + offsetof(ray_data_t<S>, pdf));
    const float *const f_cw = reinterpret_cast<const float *>(rb + offsetof(ray_data_t<S>, cone_width));
    const float *const f_cs = reinterpret_cast<const float *>(rb + offsetof(ray_data_t<S>, cone_spread));
    const unsigned *const f_xy = reinterpret_cast<const unsigned *>(rb + offsetof(ray_data_t<S>, xy));
    const unsigned *const f_depth = reinterpret_cast<const unsigned *>(rb + offsetof(ray_data_t<S>, depth));

    for (int i = 0; i < rays_count; i++) {
        const ivec<S> src{reinterpret_cast<const int *>(&perm[i * S])};
        const ivec<S> idx = ((src >> lane_bits) * struct_words) + (src & (S - 1));

        ray_data_t<S> &dst = out_rays[i];
        dst.mask = gather(f_mask, idx);
        // Inactive lanes hash to ~0 (get_ray_hash), so they sort last: the first fully-inactive
        // output packet ends the sorted array and the gather loop with it.
        if (dst.mask.all_zeros()) {
            return i;
        }

        UNROLLED_FOR(k, 3, { dst.o[k] = gather(f_o + k * S, idx); })
        UNROLLED_FOR(k, 3, { dst.d[k] = gather(f_d + k * S, idx); })
        UNROLLED_FOR(k, 3, { dst.c[k] = gather(f_c + k * S, idx); })
        UNROLLED_FOR(k, 3, { dst.fw[k] = gather(f_fw + k * S, idx); })
        UNROLLED_FOR(k, 4, { dst.ior[k] = gather(f_ior + k * S, idx); })

        dst.pdf = gather(f_pdf, idx);
        dst.cone_width = gather(f_cw, idx);
        dst.cone_spread = gather(f_cs, idx);
        dst.xy = gather(f_xy, idx);
        dst.depth = gather(f_depth, idx);
    }

    return rays_count;
}

// The hit twin of GatherRays: hits carry no self-index, so shading pairs them with rays purely by slot.
// No early exit: padding slots are part of the fetch order (they read the neutral tail slot).
template <int S>
int Ray::NS::GatherHits(Span<const hit_data_t<S>> inters, const uint32_t perm[], Span<hit_data_t<S>> out_inters) {
    const int hits_count = int(out_inters.size());
    assert(hits_count <= int(inters.size()));

    constexpr int struct_words = int(sizeof(hit_data_t<S>) / 4);
    constexpr int lane_bits = (S == 4 ? 2 : (S == 8 ? 3 : (S == 16 ? 4 : 0)));
    static_assert((1 << lane_bits) == S, "hit packet size must be a power of two");

    const char *const hb = reinterpret_cast<const char *>(inters.data());
    const int *const f_obj = reinterpret_cast<const int *>(hb + offsetof(hit_data_t<S>, obj_index));
    const int *const f_prim = reinterpret_cast<const int *>(hb + offsetof(hit_data_t<S>, prim_index));
    const float *const f_t = reinterpret_cast<const float *>(hb + offsetof(hit_data_t<S>, t));
    const float *const f_u = reinterpret_cast<const float *>(hb + offsetof(hit_data_t<S>, u));
    const float *const f_v = reinterpret_cast<const float *>(hb + offsetof(hit_data_t<S>, v));

    for (int i = 0; i < hits_count; i++) {
        const ivec<S> src{reinterpret_cast<const int *>(&perm[i * S])};
        const ivec<S> idx = ((src >> lane_bits) * struct_words) + (src & (S - 1));

        hit_data_t<S> &dst = out_inters[i];
        dst.obj_index = gather(f_obj, idx);
        dst.prim_index = gather(f_prim, idx);
        dst.t = gather(f_t, idx);
        dst.u = gather(f_u, idx);
        dst.v = gather(f_v, idx);
    }

    return hits_count;
}

namespace Ray {
namespace NS {
// SIMD form of Ref::resolve_mix_chain: resolves Mix-rooted hits to their leaf material + chain weight.
// The prologue reproduces exactly the surface data the old runtime walk consumed (N for the Fresnel RR,
// uvs + lambda for the mip sample), so the picks stay bit-identical. mix_lanes selects the walking lanes.
template <int S>
static void resolve_mix_chain(const hit_data_t<S> &inter, const ray_data_t<S> &ray, const scene_data_t &sc,
                              const Cpu::TexStorageBase *const textures[], const uint32_t rand_seq[],
                              const uint32_t rand_seed, const int iteration, const ivec<S> &is_backfacing,
                              const ivec<S> &tri_index, ivec<S> mix_lanes, ivec<S> &mat_index, ivec<S> &mat_type,
                              fvec<S> &mix_weight) {
    static const int MatDWORDStride = int(sizeof(material_t) / sizeof(int));
    const ivec<S> mix_rooted = mix_lanes;

    const fvec<S> *I = ray.d;

    const ivec<S> safe_tri_index = select(mix_lanes, tri_index, ivec<S>{0});
    const ivec<S> vtx_indices[3] = {gather(reinterpret_cast<const int *>(sc.vtx_indices + 0), safe_tri_index * 3),
                                    gather(reinterpret_cast<const int *>(sc.vtx_indices + 1), safe_tri_index * 3),
                                    gather(reinterpret_cast<const int *>(sc.vtx_indices + 2), safe_tri_index * 3)};

    const fvec<S> w = 1.0f - inter.u - inter.v;

    fvec<S> p1[3], p2[3], p3[3], P_ls[3];
    { // Fetch vertex positions
        const float *vtx_positions = &sc.vertices[0].p[0];
        const int VtxPositionsStride = sizeof(vertex_t) / sizeof(float);

        UNROLLED_FOR(i, 3, {
            p1[i] = gather(vtx_positions + i, vtx_indices[0] * VtxPositionsStride);
            p2[i] = gather(vtx_positions + i, vtx_indices[1] * VtxPositionsStride);
            p3[i] = gather(vtx_positions + i, vtx_indices[2] * VtxPositionsStride);

            P_ls[i] = p1[i] * w + p2[i] * inter.u + p3[i] * inter.v;
        })
    }

    fvec<S> N[3], B[3], T[3], plane_N[3], uvs[2];
    FetchVertexAttribute3(&sc.vertices[0].n[0], vtx_indices, inter.u, inter.v, w, N);
    safe_normalize(N);

    fvec<S> u1[2], u2[2], u3[2];
    { // Fetch vertex uvs
        const float *vtx_uvs = &sc.vertices[0].t[0];
        const int VtxUVStride = sizeof(vertex_t) / sizeof(float);

        UNROLLED_FOR(i, 2, {
            u1[i] = gather(vtx_uvs + i, vtx_indices[0] * VtxUVStride);
            u2[i] = gather(vtx_uvs + i, vtx_indices[1] * VtxUVStride);
            u3[i] = gather(vtx_uvs + i, vtx_indices[2] * VtxUVStride);

            uvs[i] = u1[i] * w + u2[i] * inter.u + u3[i] * inter.v;
        })
    }

    { // calc planar normal
        fvec<S> e21[3], e31[3];
        UNROLLED_FOR(i, 3, {
            e21[i] = p2[i] - p1[i];
            e31[i] = p3[i] - p1[i];
        })
        cross(e21, e31, plane_N);
    }
    const fvec<S> pa = normalize(plane_N);

    FetchVertexAttribute3(&sc.vertices[0].b[0], vtx_indices, inter.u, inter.v, w, B);
    cross(B, N, T);

    UNROLLED_FOR(i, 3, {
        where(is_backfacing, plane_N[i]) = -plane_N[i];
        where(is_backfacing, N[i]) = -N[i];
        where(is_backfacing, B[i]) = -B[i];
        where(is_backfacing, T[i]) = -T[i];
    })

    fvec<S> tangent[3] = {-P_ls[2], {0.0f}, P_ls[0]};

    const ivec<S> obj_index = select(mix_lanes, inter.obj_index, ivec<S>{0});
    fvec<S> transform[16], ro_ls[3] = {ray.o[0], ray.o[1], ray.o[2]};
    FetchTransformAndRecalcBasis(sc.mesh_instances, obj_index, P_ls, plane_N, N, B, T, tangent, ro_ls, transform);

    safe_normalize(plane_N);
    safe_normalize(N);
    safe_normalize(B);
    safe_normalize(T);

    const fvec<S> ta = abs((u2[0] - u1[0]) * (u3[1] - u1[1]) - (u3[0] - u1[0]) * (u2[1] - u1[1]));

    const fvec<S> cone_width = ray.cone_width + ray.cone_spread * inter.t;

    fvec<S> lambda = 0.5f * fast_log2(ta / pa);
    lambda += fast_log2(cone_width);

    const fvec<S> ext_ior = peek_ior_stack(ray.ior, is_backfacing);

    const ivec<S> diff_depth = get_diff_depth(ray.depth), spec_depth = get_spec_depth(ray.depth),
                  refr_depth = get_refr_depth(ray.depth), transp_depth = get_transp_depth(ray.depth);
    const ivec<S> total_depth = diff_depth + spec_depth + refr_depth;
    const auto rand_dim = uvec<S>(RAND_DIM_BASE_COUNT + (total_depth + transp_depth) * RAND_DIM_BOUNCE_COUNT);
    const uvec<S> rand_hash = hash_combine(hash(ray.xy), rand_seed);

    const std::array<fvec<S>, 2> tex_rand =
        get_scrambled_2d_rand(rand_dim + RAND_DIM_TEX, rand_hash, iteration - 1, rand_seq);
    fvec<S> chain_rand =
        get_scrambled_2d_rand(rand_dim + unsigned(RAND_DIM_MIX_PICK), rand_hash, iteration - 1, rand_seq)[0];

    // resolve mix material
    while (mix_lanes.not_all_zeros()) {
        const float *mix_values = &sc.materials[0].strength;
        fvec<S> mix_val = gather(mix_values, mat_index * MatDWORDStride);

        const int *base_textures = reinterpret_cast<const int *>(&sc.materials[0].textures[BASE_TEXTURE]);
        const ivec<S> base_texture = gather(base_textures, mat_index * MatDWORDStride);

        const ivec<S> has_texture = (base_texture != -1) & mix_lanes;
        if (has_texture.not_all_zeros()) {
            ivec<S> ray_queue[S];
            ray_queue[0] = has_texture;

            int index = 0, num = 1;
            while (index != num) {
                const long mask = ray_queue[index].movemask();
                const uint32_t first_t = base_texture[GetFirstBit(mask)];

                const ivec<S> same_t = (base_texture == first_t);
                const ivec<S> diff_t = and_not(same_t, ray_queue[index]);

                if (diff_t.not_all_zeros()) {
                    ray_queue[index] &= same_t;
                    ray_queue[num++] = diff_t;
                }

                const fvec<S> base_lod = get_texture_lod(textures, first_t, lambda, ray_queue[index]);

                fvec<S> tex_color[4] = {};
                SampleBilinear(textures, first_t, uvs, ivec<S>(base_lod), tex_rand.data(), ray_queue[index], tex_color);
                if (first_t & TEX_YCOCG_BIT) {
                    YCoCg_to_RGB(tex_color, tex_color);
                }
                if (first_t & TEX_SRGB_BIT) {
                    srgb_to_linear(tex_color, tex_color);
                }

                where(ray_queue[index], mix_val) *= tex_color[0];

                ++index;
            }
        }

        const float *iors = &sc.materials[0].ior;

        const fvec<S> ior = gather(iors, mat_index * MatDWORDStride);

        const fvec<S> eta = select(is_backfacing, ext_ior / max(ior, FLT_EPS), ior / max(ext_ior, FLT_EPS));
        const fvec<S> RR = select(ior != 0.0f, fresnel_dielectric_cos(dot3(I, N), eta), fvec<S>{1.0f});

        mix_val *= saturate(RR);

        const ivec<S> use_mat1 = simd_cast(chain_rand > mix_val) & mix_lanes;
        const ivec<S> use_mat2 = ~use_mat1 & mix_lanes;

        const int *all_mat_flags = reinterpret_cast<const int *>(&sc.materials[0].flags);
        const ivec<S> is_add = (gather(all_mat_flags, mat_index * MatDWORDStride) & MAT_FLAG_MIX_ADD) != 0;

        const int *all_mat_textures = reinterpret_cast<const int *>(&sc.materials[0].textures[0]);
        const ivec<S> mat1_index = gather(&all_mat_textures[MIX_MAT1], mat_index * MatDWORDStride);
        const ivec<S> mat2_index = gather(&all_mat_textures[MIX_MAT2], mat_index * MatDWORDStride);

        where(is_add & use_mat1, mix_weight) = mix_weight / max(1.0f - mix_val, FLT_EPS);
        where(use_mat1, mat_index) = mat1_index;
        where(use_mat1, chain_rand) = (chain_rand - mix_val) / max(1.0f - mix_val, FLT_EPS);

        where(is_add & use_mat2, mix_weight) = mix_weight / max(mix_val, FLT_EPS);
        where(use_mat2, mat_index) = mat2_index;
        where(use_mat2, chain_rand) = chain_rand / max(mix_val, FLT_EPS);

        mat_type = gather(reinterpret_cast<const int *>(sc.material_buckets.data()), mat_index) & 0xff;
        mix_lanes = mix_rooted & (mat_type == int(eShadingNode::Mix));
    }
}
} // namespace NS
} // namespace Ray

// Bucket key per lane: static scene data (tri_materials + material type) plus the chain-aware Mix
// resolution, the SIMD form of Ref::get_hit_bucket: a Mix-rooted hit resolves to its leaf bucket here,
// so the shade bodies never see a Mix and never walk the chain.
template <int S>
void Ray::NS::ComputeHitBuckets(Span<const hit_data_t<S>> inters, Span<const ray_data_t<S>> rays,
                                eSpatialCacheMode cache_mode, const scene_data_t &sc,
                                const Cpu::TexStorageBase *const textures[], const uint32_t rand_seq[],
                                const uint32_t rand_seed, const int iteration, uint32_t out_keys[],
                                float out_mix_weights[], uint32_t out_counts[NUM_SHADING_BUCKETS]) {
    // the Update pass runs no deferred-sky range, so its misses must key as the inline env path
    const ivec<S> defer_gate = cache_mode != eSpatialCacheMode::Update ? ivec<S>{-1} : ivec<S>{0};

    for (int i = 0; i < int(rays.size()); i++) {
        const ray_data_t<S> &ray = rays[i];
        const hit_data_t<S> &inter = inters[i];

        const ivec<S> is_live_lane = (ray.mask != 0);
        const ivec<S> is_backfacing = (inter.prim_index < 0);

        // sky and area-light lanes need no scene tables: an empty scene can have null tri_materials
        const ivec<S> is_surface = simd_cast(inter.v >= 0.0f);
        const ivec<S> is_geom_hit = is_surface & (inter.obj_index >= 0) & is_live_lane;
        const ivec<S> sky_bucket = select(simd_cast(ray.cone_spread < sc.env.sky_map_spread_angle) & defer_gate,
                                          ivec<S>{BUCKET_SKY_DEFERRED}, ivec<S>{BUCKET_SKY_SIMPLE});
        ivec<S> bucket = select(is_surface, ivec<S>{BUCKET_AREA_LIGHT}, sky_bucket);
        ivec<S> mat_index = ivec<S>{0};
        fvec<S> mix_weight = 1.0f;

        if (!is_geom_hit.all_zeros()) {
            // mask-off and non-triangle lanes carry a prim_index that is not a triangle index
            const ivec<S> tri_index = select(is_backfacing, -inter.prim_index - 1, inter.prim_index);
            const ivec<S> safe_tri_index = select(is_geom_hit, tri_index, ivec<S>{0});

            const ivec<S> packed_mi = gather(reinterpret_cast<const int *>(sc.tri_materials), safe_tri_index);
            const ivec<S> no_back_mi = ((packed_mi >> 16) & 0xffff) == 0xffff;

            where(~is_backfacing, mat_index) = packed_mi & 0xffff;
            where(is_backfacing, mat_index) = packed_mi >> 16;
            mat_index &= ivec<S>((MATERIAL_INDEX_BITS << 16) | MATERIAL_INDEX_BITS);
            where(is_backfacing & no_back_mi, mat_index) = 0; // the 0xffff marker is not a material index

            ivec<S> mat_type = gather(reinterpret_cast<const int *>(sc.material_buckets.data()), mat_index) & 0xff;
#ifndef NDEBUG
            // the LUT is indexed straight from tri_materials, so a bad index is an out-of-range gather
            assert((((mat_index < 0) | (mat_index >= int(sc.material_buckets.size()))) & is_geom_hit).all_zeros());
#endif
            // precedence mirrors Ref::get_hit_bucket: material type, then the no-back-material void
            where(is_geom_hit, bucket) = mat_type;
            where(is_geom_hit & is_backfacing & no_back_mi, bucket) = ivec<S>{BUCKET_VOID};

            // chain-aware key: a Mix-rooted hit resolves to its leaf bucket + chain weight right here
            const ivec<S> mix_rooted = is_geom_hit & ~no_back_mi & (mat_type == int(eShadingNode::Mix));
            if (mix_rooted.not_all_zeros()) {
                resolve_mix_chain<S>(inter, ray, sc, textures, rand_seq, rand_seed, iteration, is_backfacing, tri_index,
                                     mix_rooted, mat_index, mat_type, mix_weight);
                where(mix_rooted, bucket) = mat_type;
            }
        }

        for (int lane = 0; lane < S; ++lane) {
            // mask-off lanes must not key as sky: they are dropped, not shaded
            if (!ray.mask[lane]) {
                out_keys[i * S + lane] = uint32_t(BUCKET_NONE) << BUCKET_KEY_SHIFT;
                continue;
            }
            const int b = bucket[lane];
            assert(b >= 0 && b < NUM_SHADING_BUCKETS);
            out_keys[i * S + lane] =
                (uint32_t(b) << BUCKET_KEY_SHIFT) | (uint32_t(mat_index[lane]) & MATERIAL_INDEX_BITS);
            out_mix_weights[i * S + lane] = mix_weight[lane];
            out_counts[b]++;
        }
    }
}

template <int S>
int Ray::NS::SortRays_CPU(Span<const ray_data_t<S>> rays, const float root_min[3], const float cell_size[3],
                          uvec<S> hash_values[], uint32_t scan_values[], ray_chunk_t chunks[],
                          ray_chunk_t chunks_temp[]) {
    // From "Fast Ray Sorting and Breadth-First Packet Traversal for GPU Ray Tracing" [2010]
    const int rays_count = int(rays.size());

    // compute ray hash values
    for (int i = 0; i < rays_count; i++) {
        hash_values[i] = get_ray_hash(rays[i], root_min, cell_size);
    }

    size_t chunks_count = 0;

    // compress codes into spans of indentical values (makes sorting stage faster)
    unsigned *flat_hash_values = value_ptr(hash_values[0]);
    for (int start = 0, end = 1; end <= rays_count * S; end++) {
        if (end == (rays_count * S) || (flat_hash_values[start] != flat_hash_values[end])) {
            chunks[chunks_count].hash = flat_hash_values[start];
            chunks[chunks_count].base = start;
            chunks[chunks_count++].size = end - start;
            start = end;
        }
    }

    radix_sort(&chunks[0], &chunks[0] + chunks_count, &chunks_temp[0]);

    // decompress sorted spans into the index map: scan_values[dest] = source ray index. Rays are never
    // reordered here - GatherRays applies the map - so hash_values keep their unsorted order.
    size_t counter = 0;
    for (uint32_t i = 0; i < chunks_count; i++) {
        for (uint32_t j = 0; j < chunks[i].size; j++) {
            scan_values[counter++] = chunks[i].base + j;
        }
    }

    assert(counter == size_t(rays_count) * S);
    return rays_count;
}

template <int S>
int Ray::NS::SortRays_GPU(Span<const ray_data_t<S>> rays, const float root_min[3], const float cell_size[3],
                          uvec<S> hash_values[], int head_flags[], uint32_t scan_values[], ray_chunk_t chunks[],
                          ray_chunk_t chunks_temp[], uint32_t skeleton[]) {
    // From "Fast Ray Sorting and Breadth-First Packet Traversal for GPU Ray Tracing" [2010]
    const int rays_count = int(rays.size());
    if (rays_count == 0) {
        return 0;
    }

    // compute ray hash values
    for (int i = 0; i < rays_count; i++) {
        hash_values[i] = get_ray_hash(rays[i], root_min, cell_size);
    }

    // set head flags
    head_flags[0] = 1;
    for (int i = 1; i < rays_count * S; i++) {
        head_flags[i] = hash_values[i / S][i % S] != hash_values[(i - 1) / S][(i - 1) % S];
    }

    int chunks_count = 0;

    { // perform exclusive scan on head flags
        uint32_t cur_sum = 0;
        for (int i = 0; i < rays_count * S; i++) {
            scan_values[i] = cur_sum;
            cur_sum += head_flags[i];
        }
        chunks_count = int(cur_sum);
    }

    // init ray chunks hash and base index
    for (int i = 0; i < rays_count * S; i++) {
        if (head_flags[i]) {
            chunks[scan_values[i]].hash = hash_values[i / S][i % S];
            chunks[scan_values[i]].base = uint32_t(i);
        }
    }

    // init ray chunks size
    for (int i = 0; i < chunks_count - 1; i++) {
        chunks[i].size = chunks[i + 1].base - chunks[i].base;
    }
    chunks[chunks_count - 1].size = uint32_t(rays_count) * S - chunks[chunks_count - 1].base;

    radix_sort(chunks, chunks + chunks_count, chunks_temp);

    { // perform exclusive scan on chunks size
        uint32_t cur_sum = 0;
        for (int i = 0; i < chunks_count; i++) {
            scan_values[i] = cur_sum;
            cur_sum += chunks[i].size;
        }
    }

    std::fill(skeleton, skeleton + rays_count * S, 1);
    std::fill(head_flags, head_flags + rays_count * S, 0);

    // init skeleton and head flags array
    for (int i = 0; i < chunks_count; i++) {
        skeleton[scan_values[i]] = chunks[i].base;
        head_flags[scan_values[i]] = 1;
    }

    { // segmented scan of the skeleton array yields the index map: scan_values[dest] = source ray index
      // (chunk heads seed the sum with the source base, the rest count up by 1) - GatherRays applies it
        uint32_t cur_sum = 0;
        for (int i = 0; i < rays_count * S; i++) {
            if (head_flags[i]) {
                cur_sum = 0;
            }
            cur_sum += skeleton[i];
            scan_values[i] = cur_sum;
        }
    }

    // trailing inactive packets are dropped by GatherRays, not here
    return rays_count;
}

template <int S>
bool Ray::NS::IntersectTris_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                                       const tri_accel_t *tris, uint32_t num_tris, int obj_index,
                                       hit_data_t<S> &out_inter) {
    hit_data_t<S> inter = {Uninitialize};
    inter.obj_index = {reinterpret_cast<const int &>(obj_index)};
    inter.t = out_inter.t;
    inter.v = -1.0f;

    for (uint32_t i = 0; i < num_tris; i++) {
        _IntersectTri(ro, rd, ray_mask, tris[i], i, inter);
    }

    const ivec<S> inter_mask = simd_cast(inter.v >= 0.0f);

    where(inter_mask, out_inter.obj_index) = inter.obj_index;
    where(inter_mask, out_inter.prim_index) = inter.prim_index;

    out_inter.t = inter.t; // already contains min value

    where(inter_mask, out_inter.u) = inter.u;
    where(inter_mask, out_inter.v) = inter.v;

    return inter_mask.not_all_zeros();
}

template <int S>
bool Ray::NS::IntersectTris_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                                       const tri_accel_t *tris, const int tri_start, const int tri_end,
                                       const int obj_index, hit_data_t<S> &out_inter) {
    hit_data_t<S> inter{Uninitialize};
    inter.obj_index = {reinterpret_cast<const int &>(obj_index)};
    inter.t = out_inter.t;
    inter.v = -1.0f;

    for (int i = tri_start; i < tri_end; ++i) {
        IntersectTri(ro, rd, ray_mask, tris[i], i, inter);
    }

    const ivec<S> inter_mask = simd_cast(inter.v >= 0.0f);

    where(inter_mask, out_inter.obj_index) = inter.obj_index;
    where(inter_mask, out_inter.prim_index) = inter.prim_index;

    out_inter.t = inter.t; // already contains min value

    where(inter_mask, out_inter.u) = inter.u;
    where(inter_mask, out_inter.v) = inter.v;

    return inter_mask.not_all_zeros();
}

template <int S>
bool Ray::NS::IntersectTris_ClosestHit(const float o[3], const float d[3], int i, const tri_accel_t *tris,
                                       const int tri_start, const int tri_end, const int obj_index,
                                       hit_data_t<S> &out_inter) {
    bool res = false;

    for (int j = tri_start; j < tri_end; j++) {
        res |= _IntersectTri(o, d, i, tris[j], j, out_inter);
    }

    if (res) {
        out_inter.obj_index[i] = obj_index;
    }

    return res;
}

template <int S>
bool Ray::NS::IntersectTris_ClosestHit(const float o[3], const float d[3], const mtri_accel_t *mtris,
                                       const int tri_start, const int tri_end, int &inter_prim_index, float &inter_t,
                                       float &inter_u, float &inter_v) {
    bool res = false;

    for (int j = tri_start / 8; j < (tri_end + 7) / 8; ++j) {
        res |= IntersectTri<S>(o, d, mtris[j], j * 8, inter_prim_index, inter_t, inter_u, inter_v);
    }

    return res;
}

template <int S>
bool Ray::NS::IntersectTris_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                                   const tri_accel_t *tris, uint32_t num_tris, int obj_index,
                                   hit_data_t<S> &out_inter) {
    hit_data_t<S> inter = {Uninitialize};
    inter.obj_index = {reinterpret_cast<const int &>(obj_index)};
    inter.t = out_inter.t;
    inter.v = -1.0f;

    for (uint32_t i = 0; i < num_tris; i++) {
        _IntersectTri(ro, rd, ray_mask, tris[i], i, inter);
    }

    const ivec<S> inter_mask = simd_cast(inter.v >= 0.0f);

    where(inter_mask, out_inter.obj_index) = inter.obj_index;
    where(inter_mask, out_inter.prim_index) = inter.prim_index;

    out_inter.t = inter.t; // already contains min value

    where(inter_mask, out_inter.u) = inter.u;
    where(inter_mask, out_inter.v) = inter.v;

    return inter_mask.not_all_zeros();
}

template <int S>
bool Ray::NS::IntersectTris_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                                   const tri_accel_t *tris, const int tri_start, const int tri_end, const int obj_index,
                                   hit_data_t<S> &out_inter) {
    hit_data_t<S> inter{Uninitialize};
    inter.obj_index = {reinterpret_cast<const int &>(obj_index)};
    inter.t = out_inter.t;
    inter.v = -1.0f;

    for (int i = tri_start; i < tri_end; ++i) {
        IntersectTri(ro, rd, ray_mask, tris[i], i, inter);
    }

    const ivec<S> inter_mask = simd_cast(inter.v >= 0.0f);

    where(inter_mask, out_inter.obj_index) = inter.obj_index;
    where(inter_mask, out_inter.prim_index) = inter.prim_index;

    out_inter.t = inter.t; // already contains min value

    where(inter_mask, out_inter.u) = inter.u;
    where(inter_mask, out_inter.v) = inter.v;

    return inter_mask.not_all_zeros();
}

template <int S>
bool Ray::NS::IntersectTris_AnyHit(const float o[3], const float d[3], int i, const tri_accel_t *tris,
                                   const tri_mat_data_t *materials, const uint32_t *indices, const int tri_start,
                                   const int tri_end, const int obj_index, hit_data_t<S> &out_inter) {
    bool res = false;

    for (int j = tri_start; j < tri_end; j++) {
        res |= _IntersectTri(o, d, i, tris[j], j, out_inter);
    }

    if (res) {
        out_inter.obj_index[i] = obj_index;
    }

    return res;
}

template <int S>
bool Ray::NS::IntersectTris_AnyHit(const float o[3], const float d[3], const mtri_accel_t *mtris,
                                   const tri_mat_data_t *materials, const uint32_t *indices, const int tri_start,
                                   const int tri_end, int &inter_prim_index, float &inter_t, float &inter_u,
                                   float &inter_v) {
    bool res = false;

    for (int j = tri_start / 8; j < (tri_end + 7) / 8; j++) {
        res |= IntersectTri<S>(o, d, mtris[j], j * 8, inter_prim_index, inter_t, inter_u, inter_v);
    }

    return res;
}

template <int S>
bool Ray::NS::Traverse_TLAS_WithStack_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const uvec<S> &ray_flags,
                                                 const ivec<S> &ray_mask, const bvh_node_t *nodes, uint32_t node_index,
                                                 const mesh_instance_t *mesh_instances, const mesh_t *meshes,
                                                 const tri_accel_t *tris, const uint32_t *tri_indices,
                                                 hit_data_t<S> &inter) {
    bool res = false;

    fvec<S> inv_d[3], inv_d_o[3];
    comp_aux_inv_values(ro, rd, inv_d, inv_d_o);

    TraversalStateStack_Multi<S, MAX_STACK_SIZE> st;

    st.queue[0].mask = ray_mask;
    st.queue[0].stack_size = 0;
    st.queue[0].stack[st.queue[0].stack_size++] = node_index;

    while (st.index < st.num) {
        uint32_t *stack = &st.queue[st.index].stack[0];
        uint32_t &stack_size = st.queue[st.index].stack_size;
        while (stack_size) {
            uint32_t cur = stack[--stack_size];

            ivec<S> mask1 = bbox_test_fma(inv_d, inv_d_o, inter.t, nodes[cur]) & st.queue[st.index].mask;
            if (mask1.all_zeros()) {
                continue;
            }

            ivec<S> mask2 = and_not(mask1, st.queue[st.index].mask);
            if (mask2.not_all_zeros()) {
                st.queue[st.num].mask = mask2;
                st.queue[st.num].stack_size = stack_size;
                memcpy(st.queue[st.num].stack, st.queue[st.index].stack, sizeof(uint32_t) * stack_size);
                st.num++;
                st.queue[st.index].mask = mask1;
            }

            if (!is_leaf_node(nodes[cur])) {
                st.push_children(rd, nodes[cur]);
            } else {
                assert(nodes[cur].prim_count == 1);
                const uint32_t prim_index = (nodes[cur].prim_index & PRIM_INDEX_BITS);

                const mesh_instance_t &mi = mesh_instances[prim_index];

                const ivec<S> _ray_mask = ivec<S>((mi.ray_visibility & ray_flags) != 0u) & st.queue[st.index].mask;
                if (_ray_mask.all_zeros()) {
                    continue;
                }

                fvec<S> _ro[3], _rd[3];
                TransformRay(ro, rd, mi.inv_xform, _ro, _rd);

                res |= Traverse_BLAS_WithStack_ClosestHit(_ro, _rd, _ray_mask, nodes, mi.node_index, tris, tri_indices,
                                                          int(prim_index), inter);
            }
        }
        st.index++;
    }

    // resolve primitive index indirection
    const ivec<S> is_backfacing = (inter.prim_index < 0);
    where(is_backfacing, inter.prim_index) = -inter.prim_index - 1;

    inter.prim_index = gather(reinterpret_cast<const int *>(tri_indices), inter.prim_index);
    where(is_backfacing, inter.prim_index) = -inter.prim_index - 1;

    return res;
}

template <int S>
bool Ray::NS::Traverse_TLAS_WithStack_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const uvec<S> &ray_flags,
                                                 const ivec<S> &ray_mask, const cwbvh_node_t *nodes,
                                                 uint32_t node_index, const uint32_t *leaf_prims,
                                                 const mesh_instance_t *mesh_instances, const mesh_t *meshes,
                                                 const mtri_accel_t *mtris, const uint32_t *tri_indices,
                                                 hit_data_t<S> &inter) {
    bool res = false;

    fvec<S> inv_d[3], inv_d_o[3];
    comp_aux_inv_values(ro, rd, inv_d, inv_d_o);

    alignas(S * 4) float _ro[3][S], _rd[3][S];
    ro[0].store_to(_ro[0], vector_aligned);
    ro[1].store_to(_ro[1], vector_aligned);
    ro[2].store_to(_ro[2], vector_aligned);
    rd[0].store_to(_rd[0], vector_aligned);
    rd[1].store_to(_rd[1], vector_aligned);
    rd[2].store_to(_rd[2], vector_aligned);

    alignas(S * 4) int ray_masks[S], inter_prim_index[S], inter_obj_index[S];
    alignas(S * 4) float inter_t[S], inter_u[S], inter_v[S];
    ray_mask.store_to(ray_masks, vector_aligned);
    inter.prim_index.store_to(inter_prim_index, vector_aligned);
    inter.obj_index.store_to(inter_obj_index, vector_aligned);
    inter.t.store_to(inter_t, vector_aligned);
    inter.u.store_to(inter_u, vector_aligned);
    inter.v.store_to(inter_v, vector_aligned);

    alignas(S * 4) unsigned _ray_flags[S];
    ray_flags.store_to(_ray_flags, vector_aligned);

    for (int ri = 0; ri < S; ri++) {
        if (!ray_masks[ri]) {
            continue;
        }

        // recombine in AoS layout
        const float r_o[3] = {_ro[0][ri], _ro[1][ri], _ro[2][ri]}, r_d[3] = {_rd[0][ri], _rd[1][ri], _rd[2][ri]};
        const float _inv_d[3] = {inv_d[0][ri], inv_d[1][ri], inv_d[2][ri]},
                    _inv_d_o[3] = {inv_d_o[0][ri], inv_d_o[1][ri], inv_d_o[2][ri]};

        const uint32_t flip_bits = (r_d[0] < 0.0f ? 1u : 0u) | (r_d[1] < 0.0f ? 2u : 0u) | (r_d[2] < 0.0f ? 4u : 0u);
        // branchless XOR-permutation gates for the visit-order mask swizzle (see TRAVERSE below)
        const uint32_t f0 = 0u - (flip_bits & 1u), f1 = 0u - ((flip_bits >> 1) & 1u), f2 = 0u - ((flip_bits >> 2) & 1u);

        TraversalStateStack_Single<MAX_STACK_SIZE, cwbvh_stack_entry_t> st;
        st.push(node_index, 0u);

        while (!st.empty()) {
            const cwbvh_stack_entry_t cur = st.pop();
            uint32_t node_ref = cur.node_index;

            if (cur.pending_mask != 0) {
                // resume a tested node: bsf picks the nearest pending internal child, popc
                // addresses it from child_base - no node reload, no box re-test
                const uint32_t imask = cur.pending_mask & 0xFFu;
                const uint32_t vmask = cur.pending_mask >> 8;
                const long k = GetFirstBit(vmask);
                const uint32_t slot = uint32_t(k) ^ flip_bits;
                const uint32_t rest = vmask & ~(1u << k);
                if (rest != 0) {
                    st.push(cur.node_index, (rest << 8) | imask);
                }
                node_ref = cur.node_index + popc8(imask & ((1u << slot) - 1u));
            }

        TRAVERSE:
            if ((node_ref & LEAF_NODE_BIT) == 0) {
                const cwbvh_node_t &n = nodes[node_ref];
                const long mask = cwbvh_hit_mask<S>(n, _inv_d, _inv_d_o, inter_t[ri]);
                if (mask == 0) {
                    continue;
                }
                const uint32_t imask = cwbvh_internal_mask(n);
                // drain the hit leaf children right away: meta4 gives each leaf's rank into the
                // parent's contiguous leaf_prims block (mesh instance references)
                for (uint32_t lm = uint32_t(mask) & ~imask; lm != 0;) {
                    const long i = GetFirstBit(lm);
                    lm &= ~(1u << i);
                    const uint32_t meta = (n.meta4[i >> 2] >> (8 * (i & 3))) & 0xFFu;
                    const uint32_t prim_index = leaf_prims[n.prim_base + (meta & 0x3Fu)] & PRIM_INDEX_BITS;

                    const mesh_instance_t &mi = mesh_instances[prim_index];
                    if ((mi.ray_visibility & _ray_flags[ri]) == 0) {
                        continue;
                    }

                    float tr_ro[3], tr_rd[3];
                    TransformRay(r_o, r_d, mi.inv_xform, tr_ro, tr_rd);

                    const bool lres = Traverse_BLAS_WithStack_ClosestHit<S>(tr_ro, tr_rd, nodes, mi.node_index, mtris,
                                                                            tri_indices, inter_prim_index[ri],
                                                                            inter_t[ri], inter_u[ri], inter_v[ri]);
                    if (lres) {
                        inter_obj_index[ri] = int(prim_index);
                    }
                    res |= lres;
                }
                // internal children: swizzle the hit mask into visit order (index XOR with the
                // direction sign bits = three conditional bit-pair swaps, branchless), descend
                // into the nearest one and push the rest as one compressed entry
                const uint32_t internal_hits = uint32_t(mask) & imask;
                if (internal_hits == 0) {
                    continue;
                }
                uint32_t m = internal_hits;
                uint32_t d = ((m >> 1) ^ m) & 0x55u & f0;
                m ^= d | (d << 1);
                d = ((m >> 2) ^ m) & 0x33u & f1;
                m ^= d | (d << 2);
                d = ((m >> 4) ^ m) & 0x0Fu & f2;
                m ^= d | (d << 4);
                const long k = GetFirstBit(m);
                const uint32_t slot = uint32_t(k) ^ flip_bits;
                const uint32_t rest = m & ~(1u << k);
                if (rest != 0) {
                    st.push(cwbvh_child_base(n), (rest << 8) | imask);
                }
                node_ref = cwbvh_internal_child(n, slot);
                goto TRAVERSE;
            } else {
                const uint32_t prim_index = (node_ref & PRIM_INDEX_BITS);

                const mesh_instance_t &mi = mesh_instances[prim_index];
                if ((mi.ray_visibility & _ray_flags[ri]) == 0) {
                    continue;
                }

                float tr_ro[3], tr_rd[3];
                TransformRay(r_o, r_d, mi.inv_xform, tr_ro, tr_rd);

                const bool lres =
                    Traverse_BLAS_WithStack_ClosestHit<S>(tr_ro, tr_rd, nodes, mi.node_index, mtris, tri_indices,
                                                          inter_prim_index[ri], inter_t[ri], inter_u[ri], inter_v[ri]);
                if (lres) {
                    inter_obj_index[ri] = int(prim_index);
                }
                res |= lres;
            }
        }
    }

    inter.prim_index = ivec<S>{inter_prim_index, vector_aligned};
    inter.obj_index = ivec<S>{inter_obj_index, vector_aligned};
    inter.t = fvec<S>{inter_t, vector_aligned};
    inter.u = fvec<S>{inter_u, vector_aligned};
    inter.v = fvec<S>{inter_v, vector_aligned};

    // resolve primitive index indirection
    ivec<S> prim_index = (ray_mask & inter.prim_index);

    const ivec<S> is_backfacing = (prim_index < 0);
    where(is_backfacing, prim_index) = -prim_index - 1;

    where(ray_mask, inter.prim_index) = gather(reinterpret_cast<const int *>(tri_indices), prim_index);
    where(ray_mask & is_backfacing, inter.prim_index) = -inter.prim_index - 1;

    return res;
}

template <int S>
Ray::NS::ivec<S> Ray::NS::Traverse_TLAS_WithStack_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3], int ray_type,
                                                         const ivec<S> &ray_mask, const bvh_node_t *nodes,
                                                         uint32_t node_index, const mesh_instance_t *mesh_instances,
                                                         const mesh_t *meshes, const tri_accel_t *tris,
                                                         const tri_mat_data_t *materials, const uint32_t *tri_indices,
                                                         hit_data_t<S> &inter) {
    const int ray_vismask = (1u << ray_type);

    ivec<S> solid_hit_mask = {0};

    fvec<S> inv_d[3], inv_d_o[3];
    comp_aux_inv_values(ro, rd, inv_d, inv_d_o);

    TraversalStateStack_Multi<S, MAX_STACK_SIZE> st;

    st.queue[0].mask = ray_mask;
    st.queue[0].stack_size = 0;
    st.queue[0].stack[st.queue[0].stack_size++] = node_index;

    while (st.index < st.num) {
        uint32_t *stack = &st.queue[st.index].stack[0];
        uint32_t &stack_size = st.queue[st.index].stack_size;
        while (stack_size) {
            const uint32_t cur = stack[--stack_size];

            ivec<S> mask1 = bbox_test_fma(inv_d, inv_d_o, inter.t, nodes[cur]) & st.queue[st.index].mask;
            if (mask1.all_zeros()) {
                continue;
            }

            ivec<S> mask2 = and_not(mask1, st.queue[st.index].mask);
            if (mask2.not_all_zeros()) {
                st.queue[st.num].mask = mask2;
                st.queue[st.num].stack_size = stack_size;
                memcpy(st.queue[st.num].stack, st.queue[st.index].stack, sizeof(uint32_t) * stack_size);
                st.num++;
                st.queue[st.index].mask = mask1;
            }

            if (!is_leaf_node(nodes[cur])) {
                st.push_children(rd, nodes[cur]);
            } else {
                assert(nodes[cur].prim_count == 1);
                const uint32_t prim_index = (nodes[cur].prim_index & PRIM_INDEX_BITS);

                const mesh_instance_t &mi = mesh_instances[prim_index];
                if ((mi.ray_visibility & ray_vismask) == 0) {
                    continue;
                }

                const ivec<S> _ray_mask = st.queue[st.index].mask;

                fvec<S> _ro[3], _rd[3];
                TransformRay(ro, rd, mi.inv_xform, _ro, _rd);

                solid_hit_mask |= Traverse_BLAS_WithStack_AnyHit(_ro, _rd, _ray_mask, nodes, mi.node_index, tris,
                                                                 materials, tri_indices, int(prim_index), inter);
            }
        }
        st.index++;
    }

    // resolve primitive index indirection
    ivec<S> prim_index = (ray_mask & inter.prim_index);

    const ivec<S> is_backfacing = (prim_index < 0);
    where(is_backfacing, prim_index) = -prim_index - 1;

    where(ray_mask, inter.prim_index) = gather(reinterpret_cast<const int *>(tri_indices), prim_index);
    where(ray_mask & is_backfacing, inter.prim_index) = -inter.prim_index - 1;

    return solid_hit_mask;
}

template <int S>
Ray::NS::ivec<S> Ray::NS::Traverse_TLAS_WithStack_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3], int ray_type,
                                                         const ivec<S> &ray_mask, const cwbvh_node_t *nodes,
                                                         uint32_t node_index, const uint32_t *leaf_prims,
                                                         const mesh_instance_t *mesh_instances, const mesh_t *meshes,
                                                         const mtri_accel_t *mtris, const tri_mat_data_t *materials,
                                                         const uint32_t *tri_indices, hit_data_t<S> &inter) {
    const int ray_vismask = (1u << ray_type);

    ivec<S> solid_hit_mask = {0};

    fvec<S> inv_d[3], inv_d_o[3];
    comp_aux_inv_values(ro, rd, inv_d, inv_d_o);

    alignas(S * 4) int ray_masks[S], inter_prim_index[S];
    alignas(S * 4) float inter_t[S], inter_u[S], inter_v[S];
    ray_mask.store_to(ray_masks, vector_aligned);
    inter.prim_index.store_to(inter_prim_index, vector_aligned);
    inter.t.store_to(inter_t, vector_aligned);
    inter.u.store_to(inter_u, vector_aligned);
    inter.v.store_to(inter_v, vector_aligned);

    for (int ri = 0; ri < S; ri++) {
        if (!ray_masks[ri]) {
            continue;
        }

        // recombine in AoS layout
        const float r_o[3] = {ro[0][ri], ro[1][ri], ro[2][ri]}, r_d[3] = {rd[0][ri], rd[1][ri], rd[2][ri]};
        const float _inv_d[3] = {inv_d[0][ri], inv_d[1][ri], inv_d[2][ri]},
                    _inv_d_o[3] = {inv_d_o[0][ri], inv_d_o[1][ri], inv_d_o[2][ri]};

        // Direction-ordered traversal (CWBVH paper): morton slot order + ray-sign swizzle, no sorting
        const uint32_t flip_bits = (r_d[0] < 0.0f ? 1u : 0u) | (r_d[1] < 0.0f ? 2u : 0u) | (r_d[2] < 0.0f ? 4u : 0u);
        const uint32_t f0 = 0u - (flip_bits & 1u), f1 = 0u - ((flip_bits >> 1) & 1u), f2 = 0u - ((flip_bits >> 2) & 1u);

        TraversalStateStack_Single<MAX_STACK_SIZE, cwbvh_stack_entry_t> st;
        st.push(node_index, 0u);

        bool solid_hit = false;
        while (!st.empty() && !solid_hit) {
            const cwbvh_stack_entry_t cur = st.pop();
            uint32_t node_ref = cur.node_index;

            if (cur.pending_mask != 0) {
                // resume a tested node: bsf picks the nearest pending internal child, popc
                // addresses it from child_base - no node reload, no box re-test
                const uint32_t imask = cur.pending_mask & 0xFFu;
                const uint32_t vmask = cur.pending_mask >> 8;
                const long k = GetFirstBit(vmask);
                const uint32_t slot = uint32_t(k) ^ flip_bits;
                const uint32_t rest = vmask & ~(1u << k);
                if (rest != 0) {
                    st.push(cur.node_index, (rest << 8) | imask);
                }
                node_ref = cur.node_index + popc8(imask & ((1u << slot) - 1u));
            }

        TRAVERSE:
            if ((node_ref & LEAF_NODE_BIT) == 0) {
                const cwbvh_node_t &n = nodes[node_ref];
                const long mask = cwbvh_hit_mask<S>(n, _inv_d, _inv_d_o, inter_t[ri]);
                if (mask == 0) {
                    continue;
                }
                const uint32_t imask = cwbvh_internal_mask(n);
                // drain the hit leaf children right away: meta4 gives each leaf's rank into the
                // parent's contiguous leaf_prims block (mesh instance references)
                for (uint32_t lm = uint32_t(mask) & ~imask; lm != 0;) {
                    const long i = GetFirstBit(lm);
                    lm &= ~(1u << i);
                    const uint32_t meta = (n.meta4[i >> 2] >> (8 * (i & 3))) & 0xFFu;
                    const uint32_t prim_index = leaf_prims[n.prim_base + (meta & 0x3Fu)] & PRIM_INDEX_BITS;

                    const mesh_instance_t &mi = mesh_instances[prim_index];
                    if ((mi.ray_visibility & ray_vismask) == 0) {
                        continue;
                    }

                    float tr_ro[3], tr_rd[3];
                    TransformRay(r_o, r_d, mi.inv_xform, tr_ro, tr_rd);

                    const int hit_type = Traverse_BLAS_WithStack_AnyHit<S>(tr_ro, tr_rd, nodes, mi.node_index, mtris,
                                                                           materials, tri_indices, inter_prim_index[ri],
                                                                           inter_t[ri], inter_u[ri], inter_v[ri]);
                    if (hit_type) {
                        inter.obj_index.set(ri, int(prim_index));
                    }
                    if (hit_type == 2) {
                        solid_hit_mask.set(ri, -1);
                        solid_hit = true;
                        break;
                    }
                }
                if (solid_hit) {
                    break;
                }
                // internal children: swizzle into visit order, descend nearest, push rest
                const uint32_t internal_hits = uint32_t(mask) & imask;
                if (internal_hits == 0) {
                    continue;
                }
                uint32_t m = internal_hits;
                uint32_t d = ((m >> 1) ^ m) & 0x55u & f0;
                m ^= d | (d << 1);
                d = ((m >> 2) ^ m) & 0x33u & f1;
                m ^= d | (d << 2);
                d = ((m >> 4) ^ m) & 0x0Fu & f2;
                m ^= d | (d << 4);
                const long k = GetFirstBit(m);
                const uint32_t slot = uint32_t(k) ^ flip_bits;
                const uint32_t rest = m & ~(1u << k);
                if (rest != 0) {
                    st.push(cwbvh_child_base(n), (rest << 8) | imask);
                }
                node_ref = cwbvh_internal_child(n, slot);
                goto TRAVERSE;
            } else {
                const uint32_t prim_index = (node_ref & PRIM_INDEX_BITS);

                const mesh_instance_t &mi = mesh_instances[prim_index];
                if ((mi.ray_visibility & ray_vismask) == 0) {
                    continue;
                }

                float tr_ro[3], tr_rd[3];
                TransformRay(r_o, r_d, mi.inv_xform, tr_ro, tr_rd);

                const int hit_type =
                    Traverse_BLAS_WithStack_AnyHit<S>(tr_ro, tr_rd, nodes, mi.node_index, mtris, materials, tri_indices,
                                                      inter_prim_index[ri], inter_t[ri], inter_u[ri], inter_v[ri]);
                if (hit_type) {
                    inter.obj_index.set(ri, int(prim_index));
                }
                if (hit_type == 2) {
                    solid_hit_mask.set(ri, -1);
                    break;
                }
            }

            if (solid_hit_mask[ri]) {
                break;
            }
        }
    }

    inter.prim_index = ivec<S>{inter_prim_index, vector_aligned};
    inter.t = fvec<S>{inter_t, vector_aligned};
    inter.u = fvec<S>{inter_u, vector_aligned};
    inter.v = fvec<S>{inter_v, vector_aligned};

    // resolve primitive index indirection
    const ivec<S> is_backfacing = (inter.prim_index < 0);
    where(is_backfacing, inter.prim_index) = -inter.prim_index - 1;

    inter.prim_index = gather(reinterpret_cast<const int *>(tri_indices), inter.prim_index);
    where(is_backfacing, inter.prim_index) = -inter.prim_index - 1;

    return solid_hit_mask;
}

template <int S>
bool Ray::NS::Traverse_BLAS_WithStack_ClosestHit(const fvec<S> ro[3], const fvec<S> rd[3], const ivec<S> &ray_mask,
                                                 const bvh_node_t *nodes, uint32_t node_index, const tri_accel_t *tris,
                                                 const uint32_t *tri_indices, int obj_index, hit_data_t<S> &inter) {
    bool res = false;

    fvec<S> inv_d[3], inv_d_o[3];
    comp_aux_inv_values(ro, rd, inv_d, inv_d_o);

    TraversalStateStack_Multi<S, MAX_STACK_SIZE> st;

    st.queue[0].mask = ray_mask;
    st.queue[0].stack_size = 0;
    st.queue[0].stack[st.queue[0].stack_size++] = node_index;

    while (st.index < st.num) {
        uint32_t *stack = &st.queue[st.index].stack[0];
        uint32_t &stack_size = st.queue[st.index].stack_size;
        while (stack_size) {
            uint32_t cur = stack[--stack_size];

            ivec<S> mask1 = bbox_test_fma(inv_d, inv_d_o, inter.t, nodes[cur]) & st.queue[st.index].mask;
            if (mask1.all_zeros()) {
                continue;
            }

            ivec<S> mask2 = and_not(mask1, st.queue[st.index].mask);
            if (mask2.not_all_zeros()) {
                st.queue[st.num].mask = mask2;
                st.queue[st.num].stack_size = stack_size;
                memcpy(st.queue[st.num].stack, st.queue[st.index].stack, sizeof(uint32_t) * stack_size);
                st.num++;
                st.queue[st.index].mask = mask1;
            }

            if (!is_leaf_node(nodes[cur])) {
                st.push_children(rd, nodes[cur]);
            } else {
                const int tri_start = int(nodes[cur].prim_index & PRIM_INDEX_BITS),
                          tri_end = int(tri_start + nodes[cur].prim_count);
                res |= IntersectTris_ClosestHit(ro, rd, st.queue[st.index].mask, tris, tri_start, tri_end, obj_index,
                                                inter);
            }
        }
        st.index++;
    }

    return res;
}

template <int S>
bool Ray::NS::Traverse_BLAS_WithStack_ClosestHit(const float ro[3], const float rd[3], const cwbvh_node_t *nodes,
                                                 uint32_t node_index, const mtri_accel_t *mtris,
                                                 const uint32_t *tri_indices, int &inter_prim_index, float &inter_t,
                                                 float &inter_u, float &inter_v) {
    bool res = false;

    float _inv_d[3], _inv_d_o[3];
    comp_aux_inv_values(ro, rd, _inv_d, _inv_d_o);

    // Direction-ordered traversal (CWBVH paper): morton slot order + ray-sign swizzle, no sorting
    const uint32_t flip_bits = (rd[0] < 0.0f ? 1u : 0u) | (rd[1] < 0.0f ? 2u : 0u) | (rd[2] < 0.0f ? 4u : 0u);
    const uint32_t f0 = 0u - (flip_bits & 1u), f1 = 0u - ((flip_bits >> 1) & 1u), f2 = 0u - ((flip_bits >> 2) & 1u);

    TraversalStateStack_Single<MAX_STACK_SIZE, cwbvh_stack_entry_t> st;
    st.push(node_index, 0u);

    while (!st.empty()) {
        const cwbvh_stack_entry_t cur = st.pop();
        uint32_t node_ref = cur.node_index;

        if (cur.pending_mask != 0) {
            // resume a tested node: bsf picks the nearest pending internal child, popc
            // addresses it from child_base - no node reload, no box re-test
            const uint32_t imask = cur.pending_mask & 0xFFu;
            const uint32_t vmask = cur.pending_mask >> 8;
            const long k = GetFirstBit(vmask);
            const uint32_t slot = uint32_t(k) ^ flip_bits;
            const uint32_t rest = vmask & ~(1u << k);
            if (rest != 0) {
                st.push(cur.node_index, (rest << 8) | imask);
            }
            node_ref = cur.node_index + popc8(imask & ((1u << slot) - 1u));
        }

    TRAVERSE:
        if ((node_ref & LEAF_NODE_BIT) == 0) {
            const cwbvh_node_t &n = nodes[node_ref];
            const long mask = cwbvh_hit_mask<S>(n, _inv_d, _inv_d_o, inter_t);
            if (mask == 0) {
                continue;
            }
            const uint32_t imask = cwbvh_internal_mask(n);
            // drain the hit leaf children right away: contiguous leaf blocks, tri_start is
            // arithmetic (prim_base + 8 * meta4 rank), no load
            for (uint32_t lm = uint32_t(mask) & ~imask; lm != 0;) {
                const long i = GetFirstBit(lm);
                lm &= ~(1u << i);
                const uint32_t meta = (n.meta4[i >> 2] >> (8 * (i & 3))) & 0xFFu;
                [[maybe_unused]] const int tri_start = int(n.prim_base + 8u * (meta & 0x3Fu));
                assert((tri_start % 8) == 0);
                res |= IntersectTri<S>(ro, rd, mtris[tri_start / 8], tri_start, inter_prim_index, inter_t, inter_u,
                                       inter_v);
            }
            // internal children: swizzle into visit order, descend nearest, push rest
            const uint32_t internal_hits = uint32_t(mask) & imask;
            if (internal_hits == 0) {
                continue;
            }
            uint32_t m = internal_hits;
            uint32_t d = ((m >> 1) ^ m) & 0x55u & f0;
            m ^= d | (d << 1);
            d = ((m >> 2) ^ m) & 0x33u & f1;
            m ^= d | (d << 2);
            d = ((m >> 4) ^ m) & 0x0Fu & f2;
            m ^= d | (d << 4);
            const long k = GetFirstBit(m);
            const uint32_t slot = uint32_t(k) ^ flip_bits;
            const uint32_t rest = m & ~(1u << k);
            if (rest != 0) {
                st.push(cwbvh_child_base(n), (rest << 8) | imask);
            }
            node_ref = cwbvh_internal_child(n, slot);
            goto TRAVERSE;
        } else {
            [[maybe_unused]] const int tri_start = int(node_ref & PRIM_INDEX_BITS);
            assert((tri_start % 8) == 0);
            res |=
                IntersectTri<S>(ro, rd, mtris[tri_start / 8], tri_start, inter_prim_index, inter_t, inter_u, inter_v);
        }
    }

    return res;
}

template <int S>
Ray::NS::ivec<S> Ray::NS::Traverse_BLAS_WithStack_AnyHit(const fvec<S> ro[3], const fvec<S> rd[3],
                                                         const ivec<S> &ray_mask, const bvh_node_t *nodes,
                                                         uint32_t node_index, const tri_accel_t *tris,
                                                         const tri_mat_data_t *materials, const uint32_t *tri_indices,
                                                         int obj_index, hit_data_t<S> &inter) {
    ivec<S> solid_hit_mask = 0;

    fvec<S> inv_d[3], inv_d_o[3];
    comp_aux_inv_values(ro, rd, inv_d, inv_d_o);

    TraversalStateStack_Multi<S, MAX_STACK_SIZE> st;

    st.queue[0].mask = ray_mask;
    st.queue[0].stack_size = 0;
    st.queue[0].stack[st.queue[0].stack_size++] = node_index;

    while (st.index < st.num) {
        uint32_t *stack = &st.queue[st.index].stack[0];
        uint32_t &stack_size = st.queue[st.index].stack_size;
        while (stack_size) {
            const uint32_t cur = stack[--stack_size];

            const ivec<S> mask1 = bbox_test_fma(inv_d, inv_d_o, inter.t, nodes[cur]) & st.queue[st.index].mask;
            if (mask1.all_zeros()) {
                continue;
            }

            const ivec<S> mask2 = and_not(mask1, st.queue[st.index].mask);
            if (mask2.not_all_zeros()) {
                st.queue[st.num].mask = mask2;
                st.queue[st.num].stack_size = stack_size;
                memcpy(st.queue[st.num].stack, st.queue[st.index].stack, sizeof(uint32_t) * stack_size);
                st.num++;
                st.queue[st.index].mask = mask1;
            }

            if (!is_leaf_node(nodes[cur])) {
                st.push_children(rd, nodes[cur]);
            } else {
                const int tri_start = nodes[cur].prim_index & PRIM_INDEX_BITS,
                          tri_end = tri_start + nodes[cur].prim_count;
                [[maybe_unused]] const bool hit_found =
                    IntersectTris_AnyHit(ro, rd, st.queue[st.index].mask, tris, tri_start, tri_end, obj_index, inter);
                /*if (hit_found) {
                    const bool is_backfacing = inter.prim_index < 0;
                    const uint32_t prim_index = is_backfacing ? -inter.prim_index - 1 : inter.prim_index;

                    if ((!is_backfacing && (materials[tri_indices[prim_index]].front_mi & MATERIAL_SOLID_BIT)) ||
                        (is_backfacing && (materials[tri_indices[prim_index]].back_mi & MATERIAL_SOLID_BIT))) {
                        return true;
                    }
                }
                res |= hit_found;*/
            }
        }
        st.index++;
    }

    return solid_hit_mask;
}

template <int S>
int Ray::NS::Traverse_BLAS_WithStack_AnyHit(const float ro[3], const float rd[3], const cwbvh_node_t *nodes,
                                            uint32_t node_index, const mtri_accel_t *mtris,
                                            const tri_mat_data_t *materials, const uint32_t *tri_indices,
                                            int &inter_prim_index, float &inter_t, float &inter_u, float &inter_v) {
    bool res = false;

    float _inv_d[3], _inv_d_o[3];
    comp_aux_inv_values(ro, rd, _inv_d, _inv_d_o);

    // Direction-ordered traversal (CWBVH paper): morton slot order + ray-sign swizzle, no sorting
    const uint32_t flip_bits = (rd[0] < 0.0f ? 1u : 0u) | (rd[1] < 0.0f ? 2u : 0u) | (rd[2] < 0.0f ? 4u : 0u);
    const uint32_t f0 = 0u - (flip_bits & 1u), f1 = 0u - ((flip_bits >> 1) & 1u), f2 = 0u - ((flip_bits >> 2) & 1u);

    TraversalStateStack_Single<MAX_STACK_SIZE, cwbvh_stack_entry_t> st;
    st.push(node_index, 0u);

    while (!st.empty()) {
        const cwbvh_stack_entry_t cur = st.pop();
        uint32_t node_ref = cur.node_index;

        if (cur.pending_mask != 0) {
            // resume a tested node: bsf picks the nearest pending internal child, popc
            // addresses it from child_base - no node reload, no box re-test
            const uint32_t imask = cur.pending_mask & 0xFFu;
            const uint32_t vmask = cur.pending_mask >> 8;
            const long k = GetFirstBit(vmask);
            const uint32_t slot = uint32_t(k) ^ flip_bits;
            const uint32_t rest = vmask & ~(1u << k);
            if (rest != 0) {
                st.push(cur.node_index, (rest << 8) | imask);
            }
            node_ref = cur.node_index + popc8(imask & ((1u << slot) - 1u));
        }

    TRAVERSE:
        if ((node_ref & LEAF_NODE_BIT) == 0) {
            const cwbvh_node_t &n = nodes[node_ref];
            const long mask = cwbvh_hit_mask<S>(n, _inv_d, _inv_d_o, inter_t);
            if (mask == 0) {
                continue;
            }
            const uint32_t imask = cwbvh_internal_mask(n);
            // drain the hit leaf children right away: contiguous leaf blocks, tri_start is
            // arithmetic (prim_base + 8 * meta4 rank), no load
            for (uint32_t lm = uint32_t(mask) & ~imask; lm != 0;) {
                const long i = GetFirstBit(lm);
                lm &= ~(1u << i);
                const uint32_t meta = (n.meta4[i >> 2] >> (8 * (i & 3))) & 0xFFu;
                [[maybe_unused]] const int tri_start = int(n.prim_base + 8u * (meta & 0x3Fu));
                assert((tri_start % 8) == 0);
                const bool hit_found = IntersectTri<S>(ro, rd, mtris[tri_start / 8], tri_start, inter_prim_index,
                                                       inter_t, inter_u, inter_v);
                if (hit_found) {
                    const bool is_backfacing = inter_prim_index < 0;
                    const uint32_t prim_index = is_backfacing ? -inter_prim_index - 1 : inter_prim_index;

                    if ((!is_backfacing && (materials[tri_indices[prim_index]].front_mi & MATERIAL_SOLID_BIT)) ||
                        (is_backfacing && (materials[tri_indices[prim_index]].back_mi & MATERIAL_SOLID_BIT))) {
                        return 2;
                    }
                }
                res |= hit_found;
            }
            // internal children: swizzle into visit order, descend nearest, push rest
            const uint32_t internal_hits = uint32_t(mask) & imask;
            if (internal_hits == 0) {
                continue;
            }
            uint32_t m = internal_hits;
            uint32_t d = ((m >> 1) ^ m) & 0x55u & f0;
            m ^= d | (d << 1);
            d = ((m >> 2) ^ m) & 0x33u & f1;
            m ^= d | (d << 2);
            d = ((m >> 4) ^ m) & 0x0Fu & f2;
            m ^= d | (d << 4);
            const long k = GetFirstBit(m);
            const uint32_t slot = uint32_t(k) ^ flip_bits;
            const uint32_t rest = m & ~(1u << k);
            if (rest != 0) {
                st.push(cwbvh_child_base(n), (rest << 8) | imask);
            }
            node_ref = cwbvh_internal_child(n, slot);
            goto TRAVERSE;
        } else {
            [[maybe_unused]] const int tri_start = int(node_ref & PRIM_INDEX_BITS);
            assert((tri_start % 8) == 0);
            const bool hit_found =
                IntersectTri<S>(ro, rd, mtris[tri_start / 8], tri_start, inter_prim_index, inter_t, inter_u, inter_v);
            if (hit_found) {
                const bool is_backfacing = inter_prim_index < 0;
                const uint32_t prim_index = is_backfacing ? -inter_prim_index - 1 : inter_prim_index;

                if ((!is_backfacing && (materials[tri_indices[prim_index]].front_mi & MATERIAL_SOLID_BIT)) ||
                    (is_backfacing && (materials[tri_indices[prim_index]].back_mi & MATERIAL_SOLID_BIT))) {
                    return 2;
                }
            }
            res |= hit_found;
        }
    }

    return res ? 1 : 0;
}

template <int S>
Ray::NS::fvec<S> Ray::NS::BRDF_PrincipledDiffuse(const fvec<S> V[3], const fvec<S> N[3], const fvec<S> L[3],
                                                 const fvec<S> H[3], const fvec<S> &roughness) {
    const fvec<S> N_dot_L = dot3(N, L);
    const fvec<S> N_dot_V = dot3(N, V);

    const fvec<S> FL = schlick_weight(N_dot_L);
    const fvec<S> FV = schlick_weight(N_dot_V);

    const fvec<S> L_dot_H = dot3(L, H);
    const fvec<S> Fd90 = 0.5f + 2.0f * L_dot_H * L_dot_H * roughness;
    const fvec<S> Fd = mix(fvec<S>{1.0f}, Fd90, FL) * mix(fvec<S>{1.0f}, Fd90, FV);

    return select(N_dot_L > 0.0f, Fd, fvec<S>{0.0f});
}

template <int S>
void Ray::NS::Evaluate_OrenDiffuse_BSDF(const fvec<S> V[3], const fvec<S> N[3], const fvec<S> L[3],
                                        const fvec<S> &roughness, const fvec<S> base_color[3], fvec<S> out_color[4]) {
    const fvec<S> sigma = roughness;
    const fvec<S> a = fvec<S>{1.0f} / (PI + sigma * (0.5f * PI - 2.0f / 3.0f));
    const fvec<S> b = sigma * a;

    const fvec<S> nl = max(dot3(N, L), 0.0f);
    const fvec<S> nv = max(dot3(N, V), 0.0f);

    // multi-scatter energy-preserving Oren-Nayar (Cycles)
    const fvec<S> Eavg = a * PI + ((2.0f * PI - 5.6f) / 3.0f) * b;
    const fvec<S> Ev = a * PI + b * oren_nayar_G(nv);
    const fvec<S> E1 = a * PI + b * oren_nayar_G(nl);

    fvec<S> t = dot3(L, V) - nl * nv;
    where(t > 0.0f, t) = t / (max(nl, nv) + FLT_MIN);
    const fvec<S> single_scatter = a + b * t;

    UNROLLED_FOR(i, 3, {
        // b == 0 (sigma 0) => Eavg == 1.0 exactly: predicated denom keeps mask-off Lambert lanes out of inf * 0 NaN
        const fvec<S> Ems = (1.0f / PI) * (base_color[i] * base_color[i]) *
                            (Eavg / select(b > 0.0f, max(fvec<S>{1.0f} - Eavg, FLT_EPS), fvec<S>{1.0f})) *
                            (fvec<S>{1.0f} / max(1.0f - base_color[i] * (1.0f - Eavg), FLT_EPS));
        const fvec<S> multi_scatter = Ems * (1.0f - Ev) * (1.0f - E1);
        fvec<S> col = base_color[i] * nl * (single_scatter + multi_scatter);
        // roughness == 0 (b <= 0): plain Lambert
        where(b <= 0.0f, col) = base_color[i] * (nl / PI);
        out_color[i] = col;
    })
    out_color[3] = nl / PI;
}

template <int S>
void Ray::NS::Sample_OrenDiffuse_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> I[3],
                                      const fvec<S> &roughness, const fvec<S> base_color[3], const fvec<S> &rand_u,
                                      const fvec<S> &rand_v, fvec<S> out_V[3], fvec<S> out_color[4]) {
    fvec<S> cs, sn;
    const fvec<S> r = concentric_disk(rand_u, rand_v, cs, sn);
    const fvec<S> z = sqrt(max(1.0f - r * r, 0.0f)); // cosine-weighted hemisphere

    const fvec<S> V[3] = {r * cs, r * sn, z}; // in tangent-space
    world_from_tangent(T, B, N, V, out_V);

    const fvec<S> neg_I[3] = {-I[0], -I[1], -I[2]};
    Evaluate_OrenDiffuse_BSDF(neg_I, N, out_V, roughness, base_color, out_color);
}

template <int S>
void Ray::NS::Evaluate_PrincipledDiffuse_BSDF(const fvec<S> V[3], const fvec<S> N[3], const fvec<S> L[3],
                                              const fvec<S> &roughness, const fvec<S> base_color[3],
                                              const fvec<S> sheen_color[3], const bool uniform_sampling,
                                              fvec<S> out_color[4]) {
    fvec<S> weight, pdf;
    if (uniform_sampling) {
        weight = 2 * dot3(N, L);
        pdf = 0.5f / PI;
    } else {
        weight = 1.0f;
        pdf = dot3(N, L) / PI;
    }

    fvec<S> H[3] = {L[0] + V[0], L[1] + V[1], L[2] + V[2]};
    safe_normalize(H);

    const fvec<S> dot_VH = dot3(V, H);
    UNROLLED_FOR(i, 3, { where(dot_VH < 0.0f, H[i]) = -H[i]; })

    weight *= BRDF_PrincipledDiffuse(V, N, L, H, roughness);
    UNROLLED_FOR(i, 3, { out_color[i] = base_color[i] * weight; })

    const fvec<S> FH = PI * schlick_weight(dot3(L, H));
    UNROLLED_FOR(i, 3, { out_color[i] += FH * sheen_color[i]; })
    out_color[3] = pdf;
}

template <int S>
void Ray::NS::Sample_PrincipledDiffuse_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3],
                                            const fvec<S> I[3], const fvec<S> &roughness, const fvec<S> base_color[3],
                                            const fvec<S> sheen_color[3], const bool uniform_sampling,
                                            const fvec<S> rand[2], fvec<S> out_V[3], fvec<S> out_color[4]) {
    fvec<S> cs, sn;
    const fvec<S> r = concentric_disk(rand[0], rand[1], cs, sn);
    const fvec<S> q = r * r;

    fvec<S> V[3];
    if (uniform_sampling) {
        const fvec<S> radius = sqrt(max(1.0f - q * q, 0.0f));

        // in tangent-space
        V[0] = cs * radius;
        V[1] = sn * radius;
        V[2] = q;
    } else {
        // in tangent-space
        V[0] = r * cs;
        V[1] = r * sn;
        V[2] = sqrt(max(1.0f - q, 0.0f));
    }

    world_from_tangent(T, B, N, V, out_V);

    const fvec<S> neg_I[3] = {-I[0], -I[1], -I[2]};
    Evaluate_PrincipledDiffuse_BSDF(neg_I, N, out_V, roughness, base_color, sheen_color, uniform_sampling, out_color);
}

template <int S>
void Ray::NS::Evaluate_PrincipledSheen_BSDF(const fvec<S> V[3], const fvec<S> N[3], const fvec<S> L[3],
                                            const fvec<S> &sheen_roughness, fvec<S> out_color[4]) {
    fvec<S> T[3], B[3];
    sheen_local_frame(N, V, T, B);

    const fvec<S> cosNI = max(dot3(N, V), 0.0f);
    fvec<S> ab[4]; // {transformA, transformB, albedo, 0}
    sheen_ltc_lookup(cosNI, sheen_roughness, ab);

    const fvec<S> invalid = (abs(ab[0]) < 1e-5f) | (ab[2] < 1e-5f);

    fvec<S> local_L[3];
    tangent_from_world(T, B, N, L, local_L);

    const fvec<S> lenSqr = sqr(ab[0] * local_L[0] + ab[1] * local_L[2]) + sqr(ab[0] * local_L[1]) + sqr(local_L[2]);
    // lenSqr == 0 requires ab[0] == 0 => invalid mask covers it: keep max() clamp for live lanes, 1.0 for the exact-0
    // lane
    const fvec<S> val =
        (1.0f / PI) * max(local_L[2], 0.0f) * sqr(ab[0] / select(lenSqr != 0.0f, max(lenSqr, FLT_EPS), fvec<S>{1.0f}));

    UNROLLED_FOR(i, 3, { out_color[i] = select(invalid, fvec<S>{0.0f}, val * ab[2]); })
    out_color[3] = select(invalid, fvec<S>{0.0f}, val);
}

template <int S>
void Ray::NS::Sample_PrincipledSheen_BSDF(const fvec<S> N[3], const fvec<S> I[3], const fvec<S> &sheen_roughness,
                                          const fvec<S> rand[2], fvec<S> out_V[3], fvec<S> out_color[4]) {
    const fvec<S> V[3] = {-I[0], -I[1], -I[2]};
    fvec<S> T[3], B[3];
    sheen_local_frame(N, V, T, B);

    const fvec<S> cosNI = max(dot3(N, V), 0.0f);
    fvec<S> ab[4]; // {transformA, transformB, albedo, 0}
    sheen_ltc_lookup(cosNI, sheen_roughness, ab);

    const fvec<S> invalid = (abs(ab[0]) < 1e-5f) | (ab[2] < 1e-5f);

    fvec<S> cs, sn;
    const fvec<S> r = concentric_disk(rand[0], rand[1], cs, sn);
    const fvec<S> diskZ = sqrt(max(1.0f - r * r, 0.0f)); // cosine-weighted hemisphere sample, warped below

    fvec<S> local_L[3] = {r * cs - diskZ * ab[1], r * sn, diskZ * ab[0]};
    safe_normalize(local_L);
    world_from_tangent(T, B, N, local_L, out_V);

    const fvec<S> lenSqr = sqr(ab[0] * local_L[0] + ab[1] * local_L[2]) + sqr(ab[0] * local_L[1]) + sqr(local_L[2]);
    const fvec<S> val =
        (1.0f / PI) * local_L[2] * sqr(ab[0] / select(lenSqr != 0.0f, max(lenSqr, FLT_EPS), fvec<S>{1.0f}));

    UNROLLED_FOR(i, 3, { out_color[i] = select(invalid, fvec<S>{0.0f}, val * ab[2]); })
    out_color[3] = select(invalid, fvec<S>{0.0f}, val);
    UNROLLED_FOR(i, 3, { where(invalid, out_V[i]) = 0.0f; })
}

template <int S>
void Ray::NS::Evaluate_GGXSpecular_BSDF(const fvec<S> view_dir_ts[3], const fvec<S> sampled_normal_ts[3],
                                        const fvec<S> reflected_dir_ts[3], const fvec<S> alpha[2],
                                        const fvec<S> &spec_ior, const fvec<S> &spec_F0, const fvec<S> spec_col[3],
                                        const fvec<S> spec_col_90[3], const fvec<S> &metallic,
                                        const fvec<S> metallic_f0[3], const fvec<S> metallic_f82_b[3],
                                        fvec<S> out_color[4]) {
    const fvec<S> D = D_GGX(sampled_normal_ts, alpha[0], alpha[1]);

    const fvec<S> alpha2_x = alpha[0] * alpha[0], alpha2_y = alpha[1] * alpha[1];
    const fvec<S> G =
        1.0f / (1.0f + G1_lambda(view_dir_ts, alpha2_x, alpha2_y) + G1_lambda(reflected_dir_ts, alpha2_x, alpha2_y));

    const fvec<S> cos_theta_i = dot3(view_dir_ts, sampled_normal_ts);
    const fvec<S> FH = (fresnel_dielectric_cos(cos_theta_i, spec_ior) - spec_F0) / (1.0f - spec_F0);

    fvec<S> F[3];
    UNROLLED_FOR(i, 3, { F[i] = mix(spec_col[i], spec_col_90[i], FH); })

    // metallic F82-tint Fresnel blended in by metallic weight
    const ivec<S> has_metal = simd_cast(metallic > 0.0f);
    if (has_metal.not_all_zeros()) {
        fvec<S> metal_F[3];
        fresnel_f82(cos_theta_i, metallic_f0, metallic_f82_b, metal_F);
        UNROLLED_FOR(i, 3, { where(has_metal, F[i]) = mix(F[i], metal_F[i], metallic); })
    }

    const fvec<S> denom = 4.0f * abs(view_dir_ts[2] * reflected_dir_ts[2]);
    UNROLLED_FOR(i, 3, {
        F[i] = select(denom != 0.0f, F[i] * ((D * G) / select(denom != 0.0f, denom, fvec<S>{1.0f})), fvec<S>{0.0f});
    })
    UNROLLED_FOR(i, 3, { F[i] *= max(reflected_dir_ts[2], 0.0f); })

    { // energy compensation (Kulla & Conty)
        const fvec<S> rough = sqrt(sqrt(alpha[0] * alpha[1]));
        const fvec<S> E = ggx_E_lookup(max(view_dir_ts[2], 0.0f), rough);
        const fvec<S> Eavg = ggx_Eavg_lookup(rough);
        const fvec<S> missing = (1.0f - E) / E;
        UNROLLED_FOR(i, 3, {
            const fvec<S> Fss = clamp(mix(spec_col[i], metallic_f0[i], metallic), 0.0f, 0.999f);
            const fvec<S> Fms = Fss * Eavg / (1.0f - Fss * (1.0f - Eavg));
            F[i] *= 1.0f + Fms * missing;
        })
    }

    const fvec<S> pdf = GGX_VNDF_Reflection_Bounded_PDF(D, view_dir_ts, alpha);

    UNROLLED_FOR(i, 3, { out_color[i] = F[i]; })
    out_color[3] = pdf;
}

template <int S>
void Ray::NS::Sample_GGXSpecular_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> I[3],
                                      const fvec<S> alpha[2], const fvec<S> &spec_ior, const fvec<S> &spec_F0,
                                      const fvec<S> spec_col[3], const fvec<S> spec_col_90[3], const fvec<S> rand[2],
                                      const fvec<S> &metallic, const fvec<S> metallic_f0[3],
                                      const fvec<S> metallic_f82_b[3], fvec<S> out_V[3], fvec<S> out_color[4]) {
    const ivec<S> is_mirror = simd_cast(alpha[0] * alpha[1] < 1e-7f);
    if (is_mirror.not_all_zeros()) {
        reflect(I, N, dot3(N, I), out_V);
        const fvec<S> cos_theta_i = dot3(out_V, N);
        const fvec<S> FH = (fresnel_dielectric_cos(cos_theta_i, spec_ior) - spec_F0) / (1.0f - spec_F0);
        fvec<S> F[3];
        UNROLLED_FOR(i, 3, { F[i] = mix(spec_col[i], spec_col_90[i], FH); })
        const ivec<S> has_metal = simd_cast(metallic > 0.0f);
        if (has_metal.not_all_zeros()) {
            fvec<S> metal_F[3];
            fresnel_f82(cos_theta_i, metallic_f0, metallic_f82_b, metal_F);
            UNROLLED_FOR(i, 3, { where(has_metal, F[i]) = mix(F[i], metal_F[i], metallic); })
        }
        UNROLLED_FOR(i, 3, { out_color[i] = F[i] * 1e6f; })
        out_color[3] = 1e6f;
    }

    const ivec<S> is_glossy = ~is_mirror;
    if (is_glossy.all_zeros()) {
        return;
    }

    const fvec<S> nI[3] = {-I[0], -I[1], -I[2]};

    fvec<S> view_dir_ts[3];
    tangent_from_world(T, B, N, nI, view_dir_ts);
    safe_normalize(view_dir_ts);

    fvec<S> sampled_normal_ts[3];
    SampleGGX_VNDF_Bounded(view_dir_ts, alpha, rand, sampled_normal_ts);

    const fvec<S> dot_N_V = -dot3(sampled_normal_ts, view_dir_ts);
    fvec<S> reflected_dir_ts[3];
    const fvec<S> _view_dir_ts[3] = {-view_dir_ts[0], -view_dir_ts[1], -view_dir_ts[2]};
    reflect(_view_dir_ts, sampled_normal_ts, dot_N_V, reflected_dir_ts);
    safe_normalize(reflected_dir_ts);

    fvec<S> glossy_V[3], glossy_F[4];
    world_from_tangent(T, B, N, reflected_dir_ts, glossy_V);
    Evaluate_GGXSpecular_BSDF(view_dir_ts, sampled_normal_ts, reflected_dir_ts, alpha, spec_ior, spec_F0, spec_col,
                              spec_col_90, metallic, metallic_f0, metallic_f82_b, glossy_F);

    UNROLLED_FOR(i, 3, { where(is_glossy, out_V[i]) = glossy_V[i]; })
    UNROLLED_FOR(i, 4, { where(is_glossy, out_color[i]) = glossy_F[i]; })
}

template <int S>
void Ray::NS::Evaluate_GGXRefractionSpecular_BSDF(const fvec<S> view_dir_ts[3], const fvec<S> sampled_normal_ts[3],
                                                  const fvec<S> reflected_dir_ts[3], const fvec<S> alpha[2],
                                                  const fvec<S> &spec_ior, const fvec<S> &spec_F0,
                                                  const fvec<S> spec_col[3], const fvec<S> spec_col_90[3],
                                                  fvec<S> out_color[4]) {
    const fvec<S> D = D_GGX(sampled_normal_ts, alpha[0], alpha[1]);

    const fvec<S> alpha2_x = alpha[0] * alpha[0], alpha2_y = alpha[1] * alpha[1];
    const fvec<S> G1i_lambda = G1_lambda(view_dir_ts, alpha2_x, alpha2_y);
    const fvec<S> G = 1.0f / (1.0f + G1i_lambda + G1_lambda(reflected_dir_ts, alpha2_x, alpha2_y));

    const fvec<S> cos_theta_i = dot3(view_dir_ts, sampled_normal_ts);

    const fvec<S> FH = (fresnel_dielectric_cos(cos_theta_i, spec_ior) - spec_F0) / (1.0f - spec_F0);
    fvec<S> F[3];
    UNROLLED_FOR(i, 3, { F[i] = mix(spec_col[i], spec_col_90[i], FH); })

    // extra Fresnel weight (reflection off a glass interface)
    const fvec<S> fr = fresnel_dielectric_cos(cos_theta_i, spec_ior);
    UNROLLED_FOR(i, 3, { F[i] *= fr; })

    const fvec<S> denom = 4.0f * abs(view_dir_ts[2] * reflected_dir_ts[2]);
    UNROLLED_FOR(i, 3, {
        F[i] = select(denom != 0.0f, F[i] * ((D * G) / select(denom != 0.0f, denom, fvec<S>{1.0f})), fvec<S>{0.0f});
    })
    UNROLLED_FOR(i, 3, { F[i] *= max(reflected_dir_ts[2], 0.0f); })

    { // glass energy compensation (Kulla & Conty)
        const fvec<S> rough = sqrt(sqrt(alpha[0] * alpha[1]));
        const fvec<S> E = ggx_E_glass_lookup(max(view_dir_ts[2], 0.0f), rough, spec_ior);
        const fvec<S> Eavg = ggx_Eavg_glass_lookup(rough, spec_ior);
        const fvec<S> missing = (1.0f - E) / E;
        UNROLLED_FOR(i, 3, {
            const fvec<S> Fss = clamp(spec_col[i], 0.0f, 0.999f);
            const fvec<S> Fms = Fss * Eavg / (1.0f - Fss * (1.0f - Eavg));
            F[i] *= 1.0f + Fms * missing;
        })
    }

    fvec<S> pdf = (D * max(cos_theta_i, 0.0f)) / max(abs(view_dir_ts[2]) * (1.0f + G1i_lambda), FLT_EPS);
    const fvec<S> div = 4.0f * cos_theta_i;
    where(div != 0.0f, pdf) = pdf / select(div != 0.0f, div, fvec<S>{1.0f});

    UNROLLED_FOR(i, 3, { out_color[i] = F[i]; })
    out_color[3] = pdf;
}

template <int S>
void Ray::NS::Sample_GGXRefractionSpecular_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3],
                                                const fvec<S> I[3], const fvec<S> alpha[2], const fvec<S> &spec_ior,
                                                const fvec<S> &spec_F0, const fvec<S> spec_col[3],
                                                const fvec<S> spec_col_90[3], const fvec<S> rand[2], fvec<S> out_V[3],
                                                fvec<S> out_color[4]) {
    const ivec<S> is_mirror = simd_cast(alpha[0] * alpha[1] < 1e-7f);
    if (is_mirror.not_all_zeros()) {
        reflect(I, N, dot3(N, I), out_V);
        const fvec<S> cos_theta_i = dot3(out_V, N);
        const fvec<S> FH = (fresnel_dielectric_cos(cos_theta_i, spec_ior) - spec_F0) / (1.0f - spec_F0);
        const fvec<S> fr = fresnel_dielectric_cos(cos_theta_i, spec_ior);
        UNROLLED_FOR(i, 3, { out_color[i] = mix(spec_col[i], spec_col_90[i], FH) * fr * 1e6f; })
        out_color[3] = 1e6f;
    }

    const ivec<S> is_glossy = ~is_mirror;
    if (is_glossy.all_zeros()) {
        return;
    }

    const fvec<S> nI[3] = {-I[0], -I[1], -I[2]};
    fvec<S> view_dir_ts[3];
    tangent_from_world(T, B, N, nI, view_dir_ts);
    safe_normalize(view_dir_ts);

    fvec<S> sampled_normal_ts[3];
    SampleGGX_VNDF(view_dir_ts, alpha, rand, sampled_normal_ts);

    const fvec<S> dot_N_V = -dot3(sampled_normal_ts, view_dir_ts);
    fvec<S> reflected_dir_ts[3];
    const fvec<S> _view_dir_ts[3] = {-view_dir_ts[0], -view_dir_ts[1], -view_dir_ts[2]};
    reflect(_view_dir_ts, sampled_normal_ts, dot_N_V, reflected_dir_ts);
    safe_normalize(reflected_dir_ts);

    fvec<S> glossy_V[3], glossy_F[4];
    world_from_tangent(T, B, N, reflected_dir_ts, glossy_V);
    Evaluate_GGXRefractionSpecular_BSDF(view_dir_ts, sampled_normal_ts, reflected_dir_ts, alpha, spec_ior, spec_F0,
                                        spec_col, spec_col_90, glossy_F);

    UNROLLED_FOR(i, 3, { where(is_glossy, out_V[i]) = glossy_V[i]; })
    UNROLLED_FOR(i, 4, { where(is_glossy, out_color[i]) = glossy_F[i]; })
}

template <int S>
void Ray::NS::Evaluate_GGXRefraction_BSDF(const fvec<S> view_dir_ts[3], const fvec<S> sampled_normal_ts[3],
                                          const fvec<S> refr_dir_ts[3], const fvec<S> alpha[2], const fvec<S> &eta,
                                          const fvec<S> refr_col[3], const bool fresnel, const bool preserve_energy,
                                          fvec<S> out_color[4]) {
    const fvec<S> Vz = view_dir_ts[2], Lz = refr_dir_ts[2];
    const fvec<S> VoH = dot3(view_dir_ts, sampled_normal_ts);
    const fvec<S> LoH = dot3(refr_dir_ts, sampled_normal_ts);

    const fvec<S> is_valid = (Lz < 0.0f) & (Vz > 0.0f) & (alpha[0] * alpha[1] >= 1e-7f) & (VoH > 0.0f) & (LoH < 0.0f);

    const fvec<S> D = D_GGX(sampled_normal_ts, alpha[0], alpha[1]);

    const fvec<S> alpha2_x = alpha[0] * alpha[0], alpha2_y = alpha[1] * alpha[1];
    const fvec<S> G1o_lambda = G1_lambda(refr_dir_ts, alpha2_x, alpha2_y);
    const fvec<S> G1i_lambda = G1_lambda(view_dir_ts, alpha2_x, alpha2_y);

    const fvec<S> denom = LoH + eta * VoH;
    const fvec<S> jacobian = -LoH / max(denom * denom, FLT_EPS);

    fvec<S> F = 0.0f;
    if (fresnel) {
        F = fresnel_dielectric_cos(VoH, fvec<S>{1.0f} / max(eta, FLT_EPS));
    }

    const fvec<S> common = D * VoH * jacobian;
    const fvec<S> bsdf = (1.0f - F) * common / select(Vz != 0.0f, Vz * (1.0f + G1o_lambda + G1i_lambda), fvec<S>{1.0f});
    const fvec<S> pdf = common / select(Vz != 0.0f, Vz * (1.0f + G1i_lambda), fvec<S>{1.0f});

    fvec<S> ret[3];
    UNROLLED_FOR(i, 3, { ret[i] = bsdf * refr_col[i]; })

    if (preserve_energy) {
        const fvec<S> rough = sqrt(sqrt(alpha[0] * alpha[1]));
        const fvec<S> ior = fvec<S>{1.0f} / max(eta, FLT_EPS);
        const fvec<S> E = ggx_E_glass_lookup(max(Vz, 0.0f), rough, ior);
        const fvec<S> Eavg = ggx_Eavg_glass_lookup(rough, ior);
        const fvec<S> missing = (1.0f - E) / E;
        UNROLLED_FOR(i, 3, {
            const fvec<S> Fss = clamp(refr_col[i], 0.0f, 0.999f);
            const fvec<S> Fms = Fss * Eavg / (1.0f - Fss * (1.0f - Eavg));
            ret[i] *= 1.0f + Fms * missing;
        })
    }

    UNROLLED_FOR(i, 3, { out_color[i] = select(is_valid, ret[i], fvec<S>{0.0f}); })
    out_color[3] = select(is_valid, pdf, fvec<S>{0.0f});
}

template <int S>
void Ray::NS::Sample_GGXRefraction_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3], const fvec<S> I[3],
                                        const fvec<S> alpha[2], const fvec<S> &eta, const fvec<S> refr_col[3],
                                        const fvec<S> rand[2], const bool fresnel, const bool preserve_energy,
                                        fvec<S> out_V[4], fvec<S> out_color[4]) {
    const ivec<S> is_mirror = simd_cast(alpha[0] * alpha[1] < 1e-7f);
    if (is_mirror.not_all_zeros()) {
        const fvec<S> cosi = -dot3(I, N);
        const fvec<S> cost2 = 1.0f - eta * eta * (1.0f - cosi * cosi);

        const fvec<S> m = eta * cosi - safe_sqrt(cost2);
        UNROLLED_FOR(i, 3, { out_V[i] = eta * I[i] + m * N[i]; })
        safe_normalize(out_V);

        fvec<S> F = 0.0f;
        if (fresnel) {
            F = fresnel_dielectric_cos(cosi, fvec<S>{1.0f} / max(eta, FLT_EPS));
        }

        out_V[3] = m;
        UNROLLED_FOR(i, 3, { out_color[i] = select(cost2 >= 0.0f, refr_col[i] * (1.0f - F) * 1e6f, fvec<S>{0.0f}); })
        out_color[3] = select(cost2 >= 0.0f, fvec<S>{1e6f}, fvec<S>{0.0f});
    }

    const ivec<S> is_glossy = ~is_mirror;
    if (is_glossy.all_zeros()) {
        return;
    }

    const fvec<S> neg_I[3] = {-I[0], -I[1], -I[2]};

    fvec<S> view_dir_ts[3];
    tangent_from_world(T, B, N, neg_I, view_dir_ts);
    safe_normalize(view_dir_ts);

    fvec<S> sampled_normal_ts[3];
    SampleGGX_VNDF(view_dir_ts, alpha, rand, sampled_normal_ts);

    const fvec<S> cosi = dot3(view_dir_ts, sampled_normal_ts);
    const fvec<S> cost2 = 1.0f - eta * eta * (1.0f - cosi * cosi);

    UNROLLED_FOR(i, 4, { where(is_glossy, out_color[i]) = 0.0f; })

    const ivec<S> cost2_positive = simd_cast(cost2 >= 0.0f);
    if ((is_glossy & cost2_positive).not_all_zeros()) {
        const fvec<S> m = eta * cosi - safe_sqrt(cost2);
        fvec<S> refr_dir_ts[3];
        UNROLLED_FOR(i, 3, { refr_dir_ts[i] = -eta * view_dir_ts[i] + m * sampled_normal_ts[i]; })
        safe_normalize(refr_dir_ts);

        fvec<S> glossy_V[3], glossy_F[4];
        world_from_tangent(T, B, N, refr_dir_ts, glossy_V);
        Evaluate_GGXRefraction_BSDF(view_dir_ts, sampled_normal_ts, refr_dir_ts, alpha, eta, refr_col, fresnel,
                                    preserve_energy, glossy_F);

        UNROLLED_FOR(i, 3, { where(is_glossy & cost2_positive, out_V[i]) = glossy_V[i]; })
        UNROLLED_FOR(i, 4, { where(is_glossy & cost2_positive, out_color[i]) = glossy_F[i]; })
    }
}

template <int S>
void Ray::NS::Evaluate_PrincipledClearcoat_BSDF(const fvec<S> view_dir_ts[3], const fvec<S> sampled_normal_ts[3],
                                                const fvec<S> reflected_dir_ts[3], const fvec<S> &clearcoat_roughness2,
                                                const fvec<S> &clearcoat_ior, const fvec<S> &clearcoat_F0,
                                                fvec<S> out_color[4]) {
    const fvec<S> alpha[2] = {clearcoat_roughness2, clearcoat_roughness2};
    const fvec<S> D = D_GGX(sampled_normal_ts, alpha[0], alpha[1]);
    const fvec<S> alpha2 = clearcoat_roughness2 * clearcoat_roughness2;
    const fvec<S> G =
        1.0f / (1.0f + G1_lambda(view_dir_ts, alpha2, alpha2) + G1_lambda(reflected_dir_ts, alpha2, alpha2));

    const fvec<S> FH =
        (fresnel_dielectric_cos(dot3(reflected_dir_ts, sampled_normal_ts), clearcoat_ior) - clearcoat_F0) /
        (1.0f - clearcoat_F0);
    fvec<S> F = mix(clearcoat_F0, fvec<S>{1.0f}, FH);

    const fvec<S> denom = 4.0f * abs(view_dir_ts[2]) * abs(reflected_dir_ts[2]);
    F = select(denom != 0.0f, (F * D * G) / select(denom != 0.0f, denom, fvec<S>{1.0f}), fvec<S>{0.0f});
    F *= max(reflected_dir_ts[2], 0.0f);

    const fvec<S> pdf = GGX_VNDF_Reflection_Bounded_PDF(D, view_dir_ts, alpha);

    UNROLLED_FOR(i, 3, { out_color[i] = F; })
    out_color[3] = pdf;
}

template <int S>
void Ray::NS::Sample_PrincipledClearcoat_BSDF(const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3],
                                              const fvec<S> I[3], const fvec<S> &clearcoat_roughness2,
                                              const fvec<S> &clearcoat_ior, const fvec<S> &clearcoat_F0,
                                              const fvec<S> rand[2], fvec<S> out_V[3], fvec<S> out_color[4]) {
    const ivec<S> is_mirror = simd_cast(sqr(clearcoat_roughness2) < 1e-7f);
    if (is_mirror.not_all_zeros()) {
        reflect(I, N, dot3(N, I), out_V);

        const fvec<S> FH =
            (fresnel_dielectric_cos(dot3(out_V, N), clearcoat_ior) - clearcoat_F0) / (1.0f - clearcoat_F0);
        const fvec<S> F = mix(clearcoat_F0, fvec<S>{1.0f}, FH);

        UNROLLED_FOR(i, 3, { out_color[i] = F * 1e6f; })
        out_color[3] = 1e6f;
    }

    const ivec<S> is_glossy = ~is_mirror;
    if (is_glossy.all_zeros()) {
        return;
    }

    const fvec<S> neg_I[3] = {-I[0], -I[1], -I[2]};

    fvec<S> view_dir_ts[3];
    tangent_from_world(T, B, N, neg_I, view_dir_ts);
    safe_normalize(view_dir_ts);

    fvec<S> sampled_normal_ts[3], alpha[2] = {clearcoat_roughness2, clearcoat_roughness2};
    SampleGGX_VNDF_Bounded(view_dir_ts, alpha, rand, sampled_normal_ts);

    const fvec<S> dot_N_V = -dot3(sampled_normal_ts, view_dir_ts);
    fvec<S> reflected_dir_ts[3];
    const fvec<S> _view_dir_ts[3] = {-view_dir_ts[0], -view_dir_ts[1], -view_dir_ts[2]};
    reflect(_view_dir_ts, sampled_normal_ts, dot_N_V, reflected_dir_ts);
    safe_normalize(reflected_dir_ts);

    world_from_tangent(T, B, N, reflected_dir_ts, out_V);

    fvec<S> glossy_F[4];
    Evaluate_PrincipledClearcoat_BSDF(view_dir_ts, sampled_normal_ts, reflected_dir_ts, clearcoat_roughness2,
                                      clearcoat_ior, clearcoat_F0, glossy_F);

    UNROLLED_FOR(i, 4, { where(is_glossy, out_color[i]) = glossy_F[i]; })
}

template <int S>
Ray::NS::fvec<S> Ray::NS::Evaluate_EnvQTree(const float y_rotation, const fvec4 *const *qtree_mips,
                                            const int qtree_levels, const fvec<S> L[3]) {
    int res = 2;
    int lod = qtree_levels - 1;

    fvec<S> p[2];
    DirToCanonical(L, -y_rotation, p);
    fvec<S> factor = 1.0f;

    while (lod >= 0) {
        const ivec<S> x = clamp(ivec<S>(p[0] * float(res)), 0, res - 1);
        const ivec<S> y = clamp(ivec<S>(p[1] * float(res)), 0, res - 1);

        ivec<S> index = 0;
        index |= (x & 1) << 0;
        index |= (y & 1) << 1;

        const ivec<S> qx = x / 2;
        const ivec<S> qy = y / 2;

        fvec<S> quad[4] = {};
        UNROLLED_FOR_S(i, S, {
            const fvec4 q = qtree_mips[lod][qy.template get<i>() * res / 2 + qx.template get<i>()];

            quad[0].template set<i>(q.template get<0>());
            quad[1].template set<i>(q.template get<1>());
            quad[2].template set<i>(q.template get<2>());
            quad[3].template set<i>(q.template get<3>());
        })
        const fvec<S> total = quad[0] + quad[1] + quad[2] + quad[3];

        const ivec<S> mask = simd_cast(total > 0.0f);
        if (mask.all_zeros()) {
            break;
        }

        where(mask, factor) *=
            4.0f * gather(value_ptr(quad[0]), index * S + ivec<S>(ascending_counter, vector_aligned)) / total;

        --lod;
        res *= 2;
    }

    return factor / (4.0f * PI);
}

template <int S>
void Ray::NS::Sample_EnvQTree(float y_rotation, const fvec4 *const *qtree_mips, int qtree_levels, const fvec<S> &rand,
                              const fvec<S> &rx, const fvec<S> &ry, fvec<S> out_V[4]) {
    int res = 2;
    float step = 1.0f / float(res);

    fvec<S> sample = rand;
    int lod = qtree_levels - 1;

    fvec<S> origin[2] = {{0.0f}, {0.0f}};
    fvec<S> factor = 1.0f;

    while (lod >= 0) {
        const ivec<S> qx = ivec<S>(origin[0] * float(res)) / 2;
        const ivec<S> qy = ivec<S>(origin[1] * float(res)) / 2;

        fvec<S> quad[4] = {};
        UNROLLED_FOR_S(i, S, {
            const fvec4 q = qtree_mips[lod][qy.template get<i>() * res / 2 + qx.template get<i>()];

            quad[0].template set<i>(q.template get<0>());
            quad[1].template set<i>(q.template get<1>());
            quad[2].template set<i>(q.template get<2>());
            quad[3].template set<i>(q.template get<3>());
        })

        const fvec<S> top_left = quad[0];
        const fvec<S> top_right = quad[1];
        fvec<S> partial = top_left + quad[2];
        const fvec<S> total = partial + top_right + quad[3];

        const ivec<S> mask = simd_cast(total > 0.0f);
        if (mask.all_zeros()) {
            break;
        }

        fvec<S> boundary = partial / total;

        ivec<S> index = 0;

        { // left or right decision
            const ivec<S> left_mask = simd_cast(sample < boundary);

            where(left_mask, sample) /= boundary;
            where(left_mask, boundary) = top_left / partial;

            partial = total - partial;
            where(~left_mask & mask, origin[0]) += step;
            where(~left_mask, sample) = (sample - boundary) / (1.0f - boundary);
            where(~left_mask, boundary) = top_right / partial;
            where(~left_mask, index) |= (1 << 0);
        }

        { // bottom or up decision
            const ivec<S> bottom_mask = simd_cast(sample < boundary);

            where(bottom_mask, sample) /= boundary;

            where(~bottom_mask & mask, origin[1]) += step;
            where(~bottom_mask, sample) = (sample - boundary) / (1.0f - boundary);
            where(~bottom_mask, index) |= (1 << 1);
        }

        where(mask, factor) *=
            4.0f * gather(value_ptr(quad[0]), index * S + ivec<S>(ascending_counter, vector_aligned)) / total;

        --lod;
        res *= 2;
        step *= 0.5f;
    }

    origin[0] += 2.0f * step * rx;
    origin[1] += 2.0f * step * ry;

    CanonicalToDir(origin, y_rotation, out_V);
    out_V[3] = factor / (4.0f * PI);
}

template <int S>
void Ray::NS::TransformRay(const fvec<S> ro[3], const fvec<S> rd[3], const float *xform, fvec<S> out_ro[3],
                           fvec<S> out_rd[3]) {
    out_ro[0] = ro[0] * xform[0] + ro[1] * xform[4] + ro[2] * xform[8] + xform[12];
    out_ro[1] = ro[0] * xform[1] + ro[1] * xform[5] + ro[2] * xform[9] + xform[13];
    out_ro[2] = ro[0] * xform[2] + ro[1] * xform[6] + ro[2] * xform[10] + xform[14];

    out_rd[0] = rd[0] * xform[0] + rd[1] * xform[4] + rd[2] * xform[8];
    out_rd[1] = rd[0] * xform[1] + rd[1] * xform[5] + rd[2] * xform[9];
    out_rd[2] = rd[0] * xform[2] + rd[1] * xform[6] + rd[2] * xform[10];
}

void Ray::NS::TransformRay(const float ro[3], const float rd[3], const float *xform, float out_ro[3], float out_rd[3]) {
    out_ro[0] = ro[0] * xform[0] + ro[1] * xform[4] + ro[2] * xform[8] + xform[12];
    out_ro[1] = ro[0] * xform[1] + ro[1] * xform[5] + ro[2] * xform[9] + xform[13];
    out_ro[2] = ro[0] * xform[2] + ro[1] * xform[6] + ro[2] * xform[10] + xform[14];

    out_rd[0] = rd[0] * xform[0] + rd[1] * xform[4] + rd[2] * xform[8];
    out_rd[1] = rd[0] * xform[1] + rd[1] * xform[5] + rd[2] * xform[9];
    out_rd[2] = rd[0] * xform[2] + rd[1] * xform[6] + rd[2] * xform[10];
}

template <int S> void Ray::NS::TransformPoint(const fvec<S> p[3], const float *xform, fvec<S> out_p[3]) {
    out_p[0] = xform[0] * p[0] + xform[4] * p[1] + xform[8] * p[2] + xform[12];
    out_p[1] = xform[1] * p[0] + xform[5] * p[1] + xform[9] * p[2] + xform[13];
    out_p[2] = xform[2] * p[0] + xform[6] * p[1] + xform[10] * p[2] + xform[14];
}

template <int S> void Ray::NS::TransformPoint(const fvec<S> xform[16], fvec<S> p[3]) {
    const fvec<S> temp0 = xform[0] * p[0] + xform[4] * p[1] + xform[8] * p[2] + xform[12];
    const fvec<S> temp1 = xform[1] * p[0] + xform[5] * p[1] + xform[9] * p[2] + xform[13];
    const fvec<S> temp2 = xform[2] * p[0] + xform[6] * p[1] + xform[10] * p[2] + xform[14];

    p[0] = temp0;
    p[1] = temp1;
    p[2] = temp2;
}

template <int S> void Ray::NS::TransformDirection(const fvec<S> xform[16], fvec<S> p[3]) {
    const fvec<S> temp0 = xform[0] * p[0] + xform[4] * p[1] + xform[8] * p[2];
    const fvec<S> temp1 = xform[1] * p[0] + xform[5] * p[1] + xform[9] * p[2];
    const fvec<S> temp2 = xform[2] * p[0] + xform[6] * p[1] + xform[10] * p[2];

    p[0] = temp0;
    p[1] = temp1;
    p[2] = temp2;
}

template <int S> void Ray::NS::TransformNormal(const fvec<S> n[3], const float *inv_xform, fvec<S> out_n[3]) {
    out_n[0] = n[0] * inv_xform[0] + n[1] * inv_xform[1] + n[2] * inv_xform[2];
    out_n[1] = n[0] * inv_xform[4] + n[1] * inv_xform[5] + n[2] * inv_xform[6];
    out_n[2] = n[0] * inv_xform[8] + n[1] * inv_xform[9] + n[2] * inv_xform[10];
}

template <int S> void Ray::NS::TransformNormal(const fvec<S> n[3], const fvec<S> inv_xform[16], fvec<S> out_n[3]) {
    out_n[0] = n[0] * inv_xform[0] + n[1] * inv_xform[1] + n[2] * inv_xform[2];
    out_n[1] = n[0] * inv_xform[4] + n[1] * inv_xform[5] + n[2] * inv_xform[6];
    out_n[2] = n[0] * inv_xform[8] + n[1] * inv_xform[9] + n[2] * inv_xform[10];
}

template <int S> void Ray::NS::TransformNormal(const fvec<S> inv_xform[16], fvec<S> inout_n[3]) {
    fvec<S> temp0 = inout_n[0] * inv_xform[0] + inout_n[1] * inv_xform[1] + inout_n[2] * inv_xform[2];
    fvec<S> temp1 = inout_n[0] * inv_xform[4] + inout_n[1] * inv_xform[5] + inout_n[2] * inv_xform[6];
    fvec<S> temp2 = inout_n[0] * inv_xform[8] + inout_n[1] * inv_xform[9] + inout_n[2] * inv_xform[10];

    inout_n[0] = temp0;
    inout_n[1] = temp1;
    inout_n[2] = temp2;
}

template <int S> void Ray::NS::CanonicalToDir(const fvec<S> p[2], float y_rotation, fvec<S> out_d[3]) {
    const fvec<S> cos_theta = 2 * p[0] - 1;
    fvec<S> phi = 2 * PI * p[1] + y_rotation;
    where(phi < 0.0f, phi) += 2 * PI;
    where(phi > 2 * PI, phi) -= 2 * PI;

    const fvec<S> sin_theta = sqrt(1 - cos_theta * cos_theta);

    const fvec<S> sin_phi = sin(phi);
    const fvec<S> cos_phi = cos(phi);

    out_d[0] = sin_theta * cos_phi;
    out_d[1] = cos_theta;
    out_d[2] = -sin_theta * sin_phi;
}

template <int S> void Ray::NS::DirToCanonical(const fvec<S> d[3], float y_rotation, fvec<S> out_p[2]) {
    const fvec<S> cos_theta = clamp(d[1], -1.0f, 1.0f);

    fvec<S> phi;
    UNROLLED_FOR_S(i, S, { phi.template set<i>(-atan2f(d[2].template get<i>(), d[0].template get<i>())); })

    phi += y_rotation;
    where(phi < 0.0f, phi) += 2 * PI;
    where(phi > 2 * PI, phi) -= 2 * PI;

    out_p[0] = (cos_theta + 1.0f) / 2.0f;
    out_p[1] = phi / (2.0f * PI);
}

template <int S>
void Ray::NS::rotate_around_axis(const fvec<S> p[3], const fvec<S> axis[3], const fvec<S> &angle, fvec<S> out_p[3]) {
    fvec<S> costheta, sintheta;
    portable_sincos(angle, sintheta, costheta);

    const fvec<S> temp0 = ((costheta + (1.0f - costheta) * axis[0] * axis[0]) * p[0]) +
                          (((1.0f - costheta) * axis[0] * axis[1] - axis[2] * sintheta) * p[1]) +
                          (((1.0f - costheta) * axis[0] * axis[2] + axis[1] * sintheta) * p[2]);

    const fvec<S> temp1 = (((1.0f - costheta) * axis[0] * axis[1] + axis[2] * sintheta) * p[0]) +
                          ((costheta + (1.0f - costheta) * axis[1] * axis[1]) * p[1]) +
                          (((1.0f - costheta) * axis[1] * axis[2] - axis[0] * sintheta) * p[2]);

    const fvec<S> temp2 = (((1.0f - costheta) * axis[0] * axis[2] - axis[1] * sintheta) * p[0]) +
                          (((1.0f - costheta) * axis[1] * axis[2] + axis[0] * sintheta) * p[1]) +
                          ((costheta + (1.0f - costheta) * axis[2] * axis[2]) * p[2]);

    out_p[0] = temp0;
    out_p[1] = temp1;
    out_p[2] = temp2;
}

template <int S>
void Ray::NS::SampleNearest(const Cpu::TexStorageBase *const textures[], const uint32_t index, const fvec<S> uvs[2],
                            const fvec<S> &lod, const ivec<S> &mask, fvec<S> out_rgba[4]) {
    const Cpu::TexStorageBase &storage = *textures[index >> 28];
    auto _lod = (ivec<S>)lod;

    where(_lod > MAX_MIP_LEVEL, _lod) = MAX_MIP_LEVEL;

    for (int j = 0; j < S; j++) {
        if (!mask[j]) {
            continue;
        }

        const auto &pix = storage.Fetch(index & 0x00ffffff, uvs[0][j], uvs[1][j], _lod[j]);

        UNROLLED_FOR(i, 4, { out_rgba[i].set(j, static_cast<float>(pix.v[i])); })
    }

    const float k = 1.0f / 255.0f;
    UNROLLED_FOR(i, 4, { out_rgba[i] *= k; })
}

template <int S>
void Ray::NS::SampleBilinear(const Cpu::TexStorageBase *const textures[], const uint32_t index, const fvec<S> uvs[2],
                             const ivec<S> &lod, const fvec<S> rand[2], const ivec<S> &mask, fvec<S> out_rgba[4]) {
    const Cpu::TexStorageBase &storage = *textures[index >> 28];

    const int tex = int(index & 0x00ffffff);

    fvec<S> _uvs[2];
    _uvs[0] = fract(uvs[0]);
    _uvs[1] = fract(uvs[1]);

    for (int i = 0; i < S; i++) {
        if (!mask[i]) {
            continue;
        }

        float img_size[2];
        storage.GetFRes(tex, lod[i], img_size);

        _uvs[0].set(i, _uvs[0][i] * img_size[0] - 0.5f);
        _uvs[1].set(i, _uvs[1][i] * img_size[1] - 0.5f);
    }

#if USE_STOCH_TEXTURE_FILTERING
    // Jitter UVs
    _uvs[0] += rand[0];
    _uvs[1] += rand[1];

    for (int i = 0; i < S; ++i) {
        if (!mask[i]) {
            continue;
        }

        const auto &p00 = storage.Fetch(tex, int(_uvs[0][i]), int(_uvs[1][i]), lod[i]);

        out_rgba[0].set(i, p00.v[0]);
        out_rgba[1].set(i, p00.v[1]);
        out_rgba[2].set(i, p00.v[2]);
        out_rgba[3].set(i, p00.v[3]);
    }
#else  // USE_STOCH_TEXTURE_FILTERING
    const fvec<S> k[2] = {fract(_uvs[0]), fract(_uvs[1])};

    fvec<S> p0[4] = {}, p1[4] = {};

    for (int i = 0; i < S; ++i) {
        if (!mask[i]) {
            continue;
        }

        const auto &p00 = storage.Fetch(tex, int(_uvs[0][i]), int(_uvs[1][i]), lod[i]);
        const auto &p01 = storage.Fetch(tex, int(_uvs[0][i] + 1), int(_uvs[1][i]), lod[i]);
        const auto &p10 = storage.Fetch(tex, int(_uvs[0][i]), int(_uvs[1][i] + 1), lod[i]);
        const auto &p11 = storage.Fetch(tex, int(_uvs[0][i] + 1), int(_uvs[1][i] + 1), lod[i]);

        p0[0].set(i, p01.v[0] * k[0][i] + p00.v[0] * (1 - k[0][i]));
        p0[1].set(i, p01.v[1] * k[0][i] + p00.v[1] * (1 - k[0][i]));
        p0[2].set(i, p01.v[2] * k[0][i] + p00.v[2] * (1 - k[0][i]));
        p0[3].set(i, p01.v[3] * k[0][i] + p00.v[3] * (1 - k[0][i]));

        p1[0].set(i, p11.v[0] * k[0][i] + p10.v[0] * (1 - k[0][i]));
        p1[1].set(i, p11.v[1] * k[0][i] + p10.v[1] * (1 - k[0][i]));
        p1[2].set(i, p11.v[2] * k[0][i] + p10.v[2] * (1 - k[0][i]));
        p1[3].set(i, p11.v[3] * k[0][i] + p10.v[3] * (1 - k[0][i]));
    }

    where(mask, out_rgba[0]) = (p1[0] * k[1] + p0[0] * (1.0f - k[1]));
    where(mask, out_rgba[1]) = (p1[1] * k[1] + p0[1] * (1.0f - k[1]));
    where(mask, out_rgba[2]) = (p1[2] * k[1] + p0[2] * (1.0f - k[1]));
    where(mask, out_rgba[3]) = (p1[3] * k[1] + p0[3] * (1.0f - k[1]));
#endif // USE_STOCH_TEXTURE_FILTERING
}

template <int S>
void Ray::NS::SampleTrilinear(const Cpu::TexStorageBase *const textures[], const uint32_t index, const fvec<S> uvs[2],
                              const fvec<S> &lod, const fvec<S> rand[2], const ivec<S> &mask, fvec<S> out_rgba[4]) {
    fvec<S> col1[4];
    SampleBilinear(textures, index, uvs, (ivec<S>)floor(lod), rand, mask, col1);
    fvec<S> col2[4];
    SampleBilinear(textures, index, uvs, (ivec<S>)ceil(lod), rand, mask, col2);

    const fvec<S> k = fract(lod);
    UNROLLED_FOR(i, 4, { out_rgba[i] = col1[i] * (1.0f - k) + col2[i] * k; })
}

template <int S>
void Ray::NS::SampleLatlong_RGBE(const Cpu::TexStorageRGBA &storage, const uint32_t index, const fvec<S> dir[3],
                                 const float y_rotation, const fvec<S> rand[2], const ivec<S> &mask,
                                 fvec<S> out_rgb[3]) {
    const fvec<S> y = clamp(dir[1], -1.0f, 1.0f);

    fvec<S> theta = 0.0f, phi = 0.0f;
    UNROLLED_FOR_S(i, S, {
        if (mask.template get<i>()) {
            theta.template set<i>(acosf(y.template get<i>()) / PI);
            phi.template set<i>(atan2f(dir[2].template get<i>(), dir[0].template get<i>()) + y_rotation);
        }
    })
    where(phi < 0.0f, phi) += 2 * PI;
    where(phi > 2 * PI, phi) -= 2 * PI;

    const fvec<S> u = fract(0.5f * phi / PI);

    const int tex = int(index & 0x00ffffff);
    float sz[2];
    storage.GetFRes(tex, 0, sz);

    fvec<S> uvs[2] = {u * sz[0], theta * sz[1]};

#if USE_STOCH_TEXTURE_FILTERING
    uvs[0] += rand[0];
    uvs[1] += rand[1];

    const ivec<S> iuvs[2] = {ivec<S>(uvs[0]), ivec<S>(uvs[1])};

    for (int i = 0; i < S; i++) {
        if (!mask[i]) {
            continue;
        }

        const auto &p00 = storage.Get(tex, iuvs[0][i], iuvs[1][i], 0);

        const float f = exp2f(float(p00.v[3]) - 128.0f);
        out_rgb[0].set(i, to_norm_float(p00.v[0]) * f);
        out_rgb[1].set(i, to_norm_float(p00.v[1]) * f);
        out_rgb[2].set(i, to_norm_float(p00.v[2]) * f);
    }
#else  // USE_STOCH_TEXTURE_FILTERING
    const fvec<S> k[2] = {fract(uvs[0]), fract(uvs[1])};

    fvec<S> _p00[3] = {}, _p01[3] = {}, _p10[3] = {}, _p11[3] = {};

    for (int i = 0; i < S; i++) {
        if (!mask[i]) {
            continue;
        }

        const auto &p00 = storage.Get(tex, int(uvs[0][i] + 0), int(uvs[1][i] + 0), 0);
        const auto &p01 = storage.Get(tex, int(uvs[0][i] + 1), int(uvs[1][i] + 0), 0);
        const auto &p10 = storage.Get(tex, int(uvs[0][i] + 0), int(uvs[1][i] + 1), 0);
        const auto &p11 = storage.Get(tex, int(uvs[0][i] + 1), int(uvs[1][i] + 1), 0);

        float f = exp2f(float(p00.v[3]) - 128.0f);
        _p00[0].set(i, to_norm_float(p00.v[0]) * f);
        _p00[1].set(i, to_norm_float(p00.v[1]) * f);
        _p00[2].set(i, to_norm_float(p00.v[2]) * f);

        f = exp2f(float(p01.v[3]) - 128.0f);
        _p01[0].set(i, to_norm_float(p01.v[0]) * f);
        _p01[1].set(i, to_norm_float(p01.v[1]) * f);
        _p01[2].set(i, to_norm_float(p01.v[2]) * f);

        f = exp2f(float(p10.v[3]) - 128.0f);
        _p10[0].set(i, to_norm_float(p10.v[0]) * f);
        _p10[1].set(i, to_norm_float(p10.v[1]) * f);
        _p10[2].set(i, to_norm_float(p10.v[2]) * f);

        f = exp2f(float(p11.v[3]) - 128.0f);
        _p11[0].set(i, to_norm_float(p11.v[0]) * f);
        _p11[1].set(i, to_norm_float(p11.v[1]) * f);
        _p11[2].set(i, to_norm_float(p11.v[2]) * f);
    }

    const fvec<S> p0X[3] = {_p01[0] * k[0] + _p00[0] * (1 - k[0]), _p01[1] * k[0] + _p00[1] * (1 - k[0]),
                            _p01[2] * k[0] + _p00[2] * (1 - k[0])};
    const fvec<S> p1X[3] = {_p11[0] * k[0] + _p10[0] * (1 - k[0]), _p11[1] * k[0] + _p10[1] * (1 - k[0]),
                            _p11[2] * k[0] + _p10[2] * (1 - k[0])};

    out_rgb[0] = p1X[0] * k[1] + p0X[0] * (1.0f - k[1]);
    out_rgb[1] = p1X[1] * k[1] + p0X[1] * (1.0f - k[1]);
    out_rgb[2] = p1X[2] * k[1] + p0X[2] * (1.0f - k[1]);
#endif // USE_STOCH_TEXTURE_FILTERING
}

template <int S>
void Ray::NS::IntersectScene(ray_data_t<S> &r, const int min_transp_depth, const int max_transp_depth,
                             const uint32_t rand_seq[], const uint32_t rand_seed, const int iteration,
                             const scene_data_t &sc, const uint32_t root_index,
                             const Cpu::TexStorageBase *const textures[], hit_data_t<S> &inter) {
    fvec<S> ro[3] = {r.o[0], r.o[1], r.o[2]};

    const uvec<S> ray_flags = uvec<S>(1 << get_ray_type(r.depth));

    const uvec<S> px_hash = hash(r.xy);
    const uvec<S> rand_hash = hash_combine(px_hash, rand_seed);

    auto rand_dim = uvec<S>(RAND_DIM_BASE_COUNT + get_total_depth(r.depth) * RAND_DIM_BOUNCE_COUNT);

    ivec<S> keep_going = r.mask;
    while (keep_going.not_all_zeros()) {
        const fvec<S> t_val = inter.t;

        if (sc.cwnodes) {
            NS::Traverse_TLAS_WithStack_ClosestHit(ro, r.d, ray_flags, keep_going, sc.cwnodes, root_index,
                                                   sc.leaf_prims, sc.mesh_instances, sc.meshes, sc.mtris,
                                                   sc.tri_indices, inter);
        } else {
            // NS::Traverse_TLAS_WithStack_ClosestHit(ro, r.d, ray_flags, keep_going, sc.nodes, root_index,
            //                                        sc.mesh_instances, sc.meshes, sc.tris,
            //                                        sc.tri_indices, inter);
        }

        keep_going &= simd_cast(inter.v >= 0.0f);
        if (keep_going.all_zeros()) {
            break;
        }

        ivec<S> tri_index = inter.prim_index;
        const ivec<S> is_backfacing = (tri_index < 0);
        where(is_backfacing, tri_index) = -tri_index - 1;

        ivec<S> mat_index = gather(reinterpret_cast<const int *>(sc.tri_materials), tri_index);

        where(~is_backfacing, mat_index) = mat_index & 0xffff; // use front material index
        where(is_backfacing, mat_index) = mat_index >> 16;     // use back material index
        where(~keep_going, mat_index) = 0xffff;

        const ivec<S> solid_hit = (mat_index & MATERIAL_SOLID_BIT) != 0;
        keep_going &= ~solid_hit;
        if (keep_going.all_zeros()) {
            break;
        }

        mat_index &= MATERIAL_INDEX_BITS;

        const fvec<S> w = 1.0f - inter.u - inter.v;

        const ivec<S> vtx_indices[3] = {gather(reinterpret_cast<const int *>(sc.vtx_indices + 0), tri_index * 3),
                                        gather(reinterpret_cast<const int *>(sc.vtx_indices + 1), tri_index * 3),
                                        gather(reinterpret_cast<const int *>(sc.vtx_indices + 2), tri_index * 3)};

        fvec<S> uvs[2];

        { // Fetch vertex uvs
            const float *vtx_uvs = &sc.vertices[0].t[0];
            const int VtxUVsStride = sizeof(vertex_t) / sizeof(float);

            UNROLLED_FOR(i, 2, {
                const fvec<S> temp1 = gather(vtx_uvs + i, vtx_indices[0] * VtxUVsStride);
                const fvec<S> temp2 = gather(vtx_uvs + i, vtx_indices[1] * VtxUVsStride);
                const fvec<S> temp3 = gather(vtx_uvs + i, vtx_indices[2] * VtxUVsStride);

                uvs[i] = temp1 * w + temp2 * inter.u + temp3 * inter.v;
            })
        }

        const std::array<fvec<S>, 2> mix_term_rand =
            get_scrambled_2d_rand(rand_dim + unsigned(RAND_DIM_MIX_PICK), rand_hash, iteration - 1, rand_seq);

        const std::array<fvec<S>, 2> tex_rand =
            get_scrambled_2d_rand(rand_dim + RAND_DIM_TEX, rand_hash, iteration - 1, rand_seq);

        fvec<S> trans_r = mix_term_rand[0];

        { // resolve material
            ivec<S> ray_queue[S];
            int index = 0, num = 1;

            ray_queue[0] = keep_going;

            while (index != num) {
                const int mask = ray_queue[index].movemask();
                uint32_t first_mi = mat_index[GetFirstBit(mask)];

                ivec<S> same_mi = (mat_index == first_mi);
                ivec<S> diff_mi = and_not(same_mi, ray_queue[index]);

                if (diff_mi.not_all_zeros()) {
                    ray_queue[num++] = diff_mi;
                }

                ray_queue[index] &= same_mi;

                if (first_mi != 0xffff) {
                    const material_t *mat = &sc.materials[first_mi];

                    while (mat->type == eShadingNode::Mix) {
                        fvec<S> _mix_val = 1.0f;

                        const uint32_t first_t = mat->textures[BASE_TEXTURE];
                        if (first_t != 0xffffffff) {
                            fvec<S> mix[4] = {};
                            SampleBilinear(textures, first_t, uvs, {0}, tex_rand.data(), same_mi, mix);
                            if (first_t & TEX_YCOCG_BIT) {
                                YCoCg_to_RGB(mix, mix);
                            }
                            if (first_t & TEX_SRGB_BIT) {
                                srgb_to_linear(mix, mix);
                            }
                            _mix_val *= mix[0];
                        }
                        _mix_val *= mat->strength;

                        first_mi = 0xffff;

                        for (int i = 0; i < S; i++) {
                            if (!same_mi[i]) {
                                continue;
                            }

                            float mix_val = _mix_val[i];

                            if (trans_r[i] > mix_val) {
                                mat_index.set(i, mat->textures[MIX_MAT1]);
                                trans_r.set(i, (trans_r[i] - mix_val) / fmaxf(1.0f - mix_val, FLT_EPS));
                            } else {
                                mat_index.set(i, mat->textures[MIX_MAT2]);
                                trans_r.set(i, trans_r[i] / fmaxf(mix_val, FLT_EPS));
                            }

                            if (first_mi == 0xffff) {
                                first_mi = mat_index[i];
                            }
                        }

                        const ivec<S> _same_mi = (mat_index == first_mi);
                        diff_mi = and_not(_same_mi, same_mi);
                        same_mi = _same_mi;

                        if (diff_mi.not_all_zeros()) {
                            ray_queue[num++] = diff_mi;
                        }

                        ray_queue[index] &= same_mi;

                        mat = &sc.materials[first_mi];
                    }

                    if (mat->type != eShadingNode::Transparent) {
                        where(ray_queue[index], keep_going) = 0;
                        index++;
                        continue;
                    }

#if USE_PATH_TERMINATION
                    const ivec<S> can_terminate_path = get_transp_depth(r.depth) > min_transp_depth;
#else
                    const ivec<S> can_terminate_path = 0;
#endif
                    const fvec<S> lum = max(r.c[0], max(r.c[1], r.c[2]));
                    const fvec<S> &p = mix_term_rand[1];
                    fvec<S> q = 0.0f;
                    where(can_terminate_path, q) = max(0.05f, 1.0f - lum);

                    const ivec<S> _terminate =
                        simd_cast(p < q) | simd_cast(lum == 0.0f) | (get_transp_depth(r.depth) + 1 >= max_transp_depth);

                    UNROLLED_FOR(i, 3, {
                        where(ray_queue[index] & _terminate, r.c[i]) = 0.0f;
                        // q == 1 only on terminate lanes (lum == 0): predicate denom, discarded anyway
                        where(ray_queue[index] & ~_terminate, r.c[i]) *=
                            mat->base_color[i] / select(_terminate, fvec<S>{1.0f}, 1.0f - q);
                    })

                    keep_going &= ~_terminate;
                }

                index++;
            }
        }

        const fvec<S> t = inter.t + HIT_BIAS;
        UNROLLED_FOR(i, 3, { where(keep_going, ro[i]) += r.d[i] * t; })

        // discard current intersection
        where(keep_going, inter.v) = -1.0f;
        where(keep_going, inter.t) = t_val - inter.t;

        where(keep_going, r.depth) += pack_depth(ivec<S>{0}, ivec<S>{0}, ivec<S>{0}, ivec<S>{1});

        rand_dim += RAND_DIM_BOUNCE_COUNT;
    }

    inter.t += distance(r.o, ro);
}

template <int S>
void Ray::NS::TraceRays(Span<ray_data_t<S>> rays, int min_transp_depth, int max_transp_depth, const scene_data_t &sc,
                        uint32_t root_index, bool trace_lights, const Cpu::TexStorageBase *const textures[],
                        const uint32_t rand_seq[], const uint32_t rand_seed, const int iteration,
                        Span<hit_data_t<S>> out_inter) {
    for (int i = 0; i < rays.size(); ++i) {
        ray_data_t<S> &r = rays[i];
        hit_data_t<S> &inter = out_inter[i];

        IntersectScene(r, min_transp_depth, max_transp_depth, rand_seq, rand_seed, iteration, sc, root_index, textures,
                       inter);
        if (trace_lights && sc.visible_lights_count) {
            IntersectAreaLights(r, sc.lights, sc.light_cwnodes, sc.light_leaf_prims, inter);
        }
    }
}

template <int S>
void Ray::NS::TraceShadowRays(Span<const shadow_ray_t<S>> rays, int max_transp_depth, float _clamp_val,
                              const scene_data_t &sc, const uint32_t root_index, const uint32_t rand_seq[],
                              const uint32_t rand_seed, const int iteration,
                              const Cpu::TexStorageBase *const textures[], int img_w, color_rgba_t *out_color) {
    const float limit = (_clamp_val != 0.0f) ? 3.0f * _clamp_val : FLT_MAX;
    for (int i = 0; i < rays.size(); ++i) {
        const shadow_ray_t<S> &sh_r = rays[i];

        fvec<S> rc[3];
        IntersectScene(sh_r, max_transp_depth, sc, root_index, rand_seq, rand_seed, iteration, textures, rc);
        if (sc.blocker_lights_count) {
            const fvec<S> k = IntersectAreaLights(sh_r, sc.lights, sc.light_cwnodes, sc.light_leaf_prims);
            UNROLLED_FOR(j, 3, { rc[j] *= k; })
        }
        const fvec<S> sum = rc[0] + rc[1] + rc[2];
        UNROLLED_FOR(j, 3, { where(sum > limit, rc[j]) = (rc[j] * limit) / max(sum, FLT_EPS); })

        const uvec<S> x = sh_r.xy >> 16, y = sh_r.xy & 0x0000FFFF;

        // TODO: match layouts!
        UNROLLED_FOR_S(j, S, {
            if (sh_r.mask.template get<j>()) {
                auto old_val = fvec4(out_color[y.template get<j>() * img_w + x.template get<j>()].v, vector_aligned);
                old_val += fvec4(rc[0].template get<j>(), rc[1].template get<j>(), rc[2].template get<j>(), 0.0f);
                old_val.store_to(out_color[y.template get<j>() * img_w + x.template get<j>()].v, vector_aligned);
            }
        })
    }
}

template <int S>
void Ray::NS::IntersectScene(const shadow_ray_t<S> &r, const int max_transp_depth, const scene_data_t &sc,
                             const uint32_t node_index, const uint32_t rand_seq[], const uint32_t rand_seed,
                             const int iteration, const Cpu::TexStorageBase *const textures[], fvec<S> rc[3]) {
    fvec<S> ro[3] = {r.o[0], r.o[1], r.o[2]};
    UNROLLED_FOR(i, 3, { rc[i] = r.c[i]; })
    fvec<S> dist = select(r.dist >= 0.0f, r.dist, fvec<S>{MAX_DIST});
    ivec<S> depth = get_transp_depth(r.depth);

    const uvec<S> px_hash = hash(r.xy);
    const uvec<S> rand_hash = hash_combine(px_hash, rand_seed);

    auto rand_dim = uvec<S>(RAND_DIM_BASE_COUNT + get_total_depth(r.depth) * RAND_DIM_BOUNCE_COUNT);

    ivec<S> keep_going = simd_cast(dist > HIT_EPS) & r.mask;
    while (keep_going.not_all_zeros()) {
        hit_data_t<S> inter;
        inter.t = dist;

        ivec<S> solid_hit;
        if (sc.cwnodes) {
            solid_hit = Traverse_TLAS_WithStack_AnyHit(ro, r.d, RAY_TYPE_SHADOW, keep_going, sc.cwnodes, node_index,
                                                       sc.leaf_prims, sc.mesh_instances, sc.meshes, sc.mtris,
                                                       sc.tri_materials, sc.tri_indices, inter);
        } else {
            assert(false);
            solid_hit = 0;
            // solid_hit = Traverse_TLAS_WithStack_AnyHit(ro, r.d, RAY_TYPE_SHADOW, keep_going, sc.nodes, node_index,
            //                                            sc.mesh_instances, sc.meshes, sc.tris,
            //                                            sc.tri_materials, sc.tri_indices, inter);
        }

        const ivec<S> terminate_mask = solid_hit | (depth > max_transp_depth);
        UNROLLED_FOR(i, 3, { where(terminate_mask, rc[i]) = 0.0f; })

        keep_going &= simd_cast(inter.v >= 0.0f) & ~terminate_mask;
        if (keep_going.all_zeros()) {
            break;
        }

        const fvec<S> w = 1.0f - inter.u - inter.v;

        ivec<S> tri_index = inter.prim_index;
        const ivec<S> is_backfacing = (tri_index < 0);
        where(is_backfacing, tri_index) = -tri_index - 1;

        const ivec<S> vtx_indices[3] = {gather(reinterpret_cast<const int *>(sc.vtx_indices + 0), tri_index * 3),
                                        gather(reinterpret_cast<const int *>(sc.vtx_indices + 1), tri_index * 3),
                                        gather(reinterpret_cast<const int *>(sc.vtx_indices + 2), tri_index * 3)};

        fvec<S> sh_uvs[2];

        { // Fetch vertex uvs
            const float *vtx_uvs = &sc.vertices[0].t[0];
            const int VtxUVsStride = sizeof(vertex_t) / sizeof(float);

            UNROLLED_FOR(i, 2, {
                const fvec<S> temp1 = gather(vtx_uvs + i, vtx_indices[0] * VtxUVsStride);
                const fvec<S> temp2 = gather(vtx_uvs + i, vtx_indices[1] * VtxUVsStride);
                const fvec<S> temp3 = gather(vtx_uvs + i, vtx_indices[2] * VtxUVsStride);

                sh_uvs[i] = temp1 * w + temp2 * inter.u + temp3 * inter.v;
            })
        }

        const std::array<fvec<S>, 2> tex_rand =
            get_scrambled_2d_rand(rand_dim + RAND_DIM_TEX, rand_hash, iteration - 1, rand_seq);

        ivec<S> mat_index = gather(reinterpret_cast<const int *>(sc.tri_materials), tri_index) &
                            ivec<S>((MATERIAL_INDEX_BITS << 16) | MATERIAL_INDEX_BITS);

        where(~is_backfacing, mat_index) = mat_index & 0xffff; // use front material index
        where(is_backfacing, mat_index) = mat_index >> 16;     // use back material index
        where(inter.v < 0.0f, mat_index) = 0xffff;

        { // resolve material
            ivec<S> ray_queue[S];
            int index = 0, num = 1;

            ray_queue[0] = simd_cast(inter.v >= 0.0f);

            while (index != num) {
                const int mask = ray_queue[index].movemask();
                const uint32_t first_mi = mat_index[GetFirstBit(mask)];

                ivec<S> same_mi = (mat_index == first_mi);
                ivec<S> diff_mi = and_not(same_mi, ray_queue[index]);

                if (diff_mi.not_all_zeros()) {
                    ray_queue[num] = diff_mi;
                    num++;
                }

                if (first_mi != 0xffff) {
                    struct {
                        uint32_t index;
                        fvec<S> weight;
                    } stack[16];
                    int stack_size = 0;

                    stack[stack_size++] = {first_mi, 1.0f};

                    fvec<S> throughput[3] = {};

                    while (stack_size--) {
                        const material_t *mat = &sc.materials[stack[stack_size].index];
                        const fvec<S> weight = stack[stack_size].weight;

                        // resolve mix material
                        if (mat->type == eShadingNode::Mix) {
                            fvec<S> mix_val = mat->strength;
                            const uint32_t first_t = mat->textures[BASE_TEXTURE];
                            if (first_t != 0xffffffff) {
                                fvec<S> mix[4] = {};
                                SampleBilinear(textures, first_t, sh_uvs, {0}, tex_rand.data(), same_mi, mix);
                                if (first_t & TEX_YCOCG_BIT) {
                                    YCoCg_to_RGB(mix, mix);
                                }
                                if (first_t & TEX_SRGB_BIT) {
                                    srgb_to_linear(mix, mix);
                                }
                                mix_val *= mix[0];
                            }

                            stack[stack_size++] = {mat->textures[MIX_MAT1], weight * (1.0f - mix_val)};
                            stack[stack_size++] = {mat->textures[MIX_MAT2], weight * mix_val};
                        } else if (mat->type == eShadingNode::Transparent) {
                            UNROLLED_FOR(i, 3, { throughput[i] += weight * mat->base_color[i]; })
                        }
                    }

                    UNROLLED_FOR(i, 3, { where(same_mi & keep_going, rc[i]) *= throughput[i]; })
                }

                index++;
            }
        }

        fvec<S> t = inter.t + HIT_BIAS;
        UNROLLED_FOR(i, 3, { ro[i] += r.d[i] * t; })
        dist -= t;

        where(keep_going, depth) += 1;

        // update mask
        keep_going &= simd_cast(dist > HIT_EPS) & simd_cast(lum(rc) >= FLT_EPS);

        rand_dim += RAND_DIM_BOUNCE_COUNT;
    }
}

// Pick point on any light source for evaluation
template <int S>
void Ray::NS::SampleLightSource(const fvec<S> P[3], const fvec<S> T[3], const fvec<S> B[3], const fvec<S> N[3],
                                const uvec<S> &ray_n_oct, const scene_data_t &sc,
                                const Cpu::TexStorageBase *const textures[], const fvec<S> &rand_pick_light,
                                const fvec<S> rand_light_uv[2], const fvec<S> rand_tex_uv[2], ivec<S> ray_mask,
                                light_sample_t<S> &ls) {
    fvec<S> ri = rand_pick_light;

#if USE_HIERARCHICAL_NEE
    ivec<S> light_index = -1;
    fvec<S> factor = 1.0f;
    // caller-provided quantized origin normal for the light-tree cull (0-lane = cull disabled)
    const std::array<fvec<S>, 3> octN = decode_n_oct<S>(ray_n_oct);

    { // Traverse light tree structure
        struct {
            ivec<S> mask;
            uint32_t i;
        } queue[S];

        queue[0].mask = ray_mask;
        queue[0].i = 0; // start from root

        int index = 0, num = 1;
        while (index != num) {
            uint32_t i = queue[index].i;
            for (;;) {
                const light_cwbvh_node_t &n = sc.light_cwnodes[i];
                fvec<S> importance[8];
                calc_lnode_importance(n, P, octN.data(), importance);

                fvec<S> total_importance = importance[0];
                UNROLLED_FOR(j, 7, { total_importance += importance[j + 1]; })

                queue[index].mask &= simd_cast(total_importance > 0.0f);
                if (queue[index].mask.all_zeros()) {
                    // failed to find lightsource for sampling
                    break;
                }

                fvec<S> factors[8];
                UNROLLED_FOR(j, 8, { factors[j] = importance[j] / max(total_importance, FLT_EPS); })

                fvec<S> factors_cdf[9] = {};
                UNROLLED_FOR(j, 8, { factors_cdf[j + 1] = factors_cdf[j] + factors[j]; })
                // make sure cdf ends with 1.0
                UNROLLED_FOR(j, 8, { where(factors_cdf[j + 1] == factors_cdf[8], factors_cdf[j + 1]) = 1.01f; })

                ivec<S> next = 0;
                UNROLLED_FOR(j, 8, { where(factors_cdf[j + 1] <= ri, next) += 1; })
                assert((next >= 8).all_zeros());

                const int first_next = next[GetFirstBit(queue[index].mask.movemask())];

                const ivec<S> same_next = (next == first_next);
                const ivec<S> diff_next = and_not(same_next, queue[index].mask);

                if (diff_next.not_all_zeros()) {
                    queue[index].mask &= same_next;
                    // TODO: Avoid visiting node twice!
                    queue[num++] = {diff_next, i};
                }

                where(queue[index].mask, ri) =
                    fract((ri - factors_cdf[first_next]) / max(factors[first_next], FLT_EPS));
                where(queue[index].mask, factor) *= factors[first_next];

                const uint32_t meta = (n.meta4[first_next >> 2] >> (8 * (first_next & 3))) & 0xFFu;
                if (meta & 0x40u) {
                    where(queue[index].mask, light_index) =
                        int(sc.light_leaf_prims[n.prim_base + (meta & 0x3Fu)] & PRIM_INDEX_BITS);
                    break;
                }
                i = cwbvh_internal_child(n, first_next);
            }

            ++index;
        }
    }

    ray_mask &= (light_index != -1);
    if (ray_mask.all_zeros()) {
        // failed to find lightsources for sampling
        return;
    }
    factor = 1.0f / factor;
#else
    ivec<S> light_index = min(ivec<S>{ri * float(sc.li_indices.size())}, int(sc.li_indices.size() - 1));
    ri = ri * float(sc.li_indices.size()) - fvec<S>(light_index);
    light_index = gather(reinterpret_cast<const int *>(sc.li_indices.data()), light_index);
    const fvec<S> factor = float(sc.li_indices.size());
#endif

    ivec<S> ray_queue[S];
    ray_queue[0] = ray_mask;

    int index = 0, num = 1;
    while (index != num) {
        const long _mask = ray_queue[index].movemask();
        const uint32_t first_li = light_index[GetFirstBit(_mask)];

        const ivec<S> same_li = (light_index == first_li);
        const ivec<S> diff_li = and_not(same_li, ray_queue[index]);

        if (diff_li.not_all_zeros()) {
            ray_queue[index] &= same_li;
            ray_queue[num++] = diff_li;
        }

        const light_t &l = sc.lights[first_li];

        UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.col[i]) = l.col[i]; })
        where(ray_queue[index], ls.cast_shadow) = l.cast_shadow ? -1 : 0;

        if (l.type == LIGHT_TYPE_SPHERE) {
            const fvec<S> r1 = rand_light_uv[0], r2 = rand_light_uv[1];

            const float *center = l.sph.pos;
            fvec<S> light_normal[3] = {center[0] - P[0], center[1] - P[1], center[2] - P[2]};
            const fvec<S> d = normalize(light_normal);

            { // Discard points inside of light
                const ivec<S> mask = simd_cast(d > l.sph.radius);
                UNROLLED_FOR(i, 3, { where(~mask & ray_queue[index], ls.col[i]) = 0.0f; })
            }

            const fvec<S> temp = safe_sqrt(d * d - l.sph.radius * l.sph.radius);
            const fvec<S> disk_radius = (temp * l.sph.radius) / d;
            fvec<S> disk_dist = l.sph.radius > 0.0f ? ((temp * disk_radius) / l.sph.radius) : d;

            fvec<S> surf_to_disk[3];
            UNROLLED_FOR(i, 3, { surf_to_disk[i] = disk_dist * light_normal[i]; })

            fvec<S> sampled_dir[3];
            map_to_cone(r1, r2, surf_to_disk, disk_radius, sampled_dir);
            disk_dist = normalize(sampled_dir);

            if (l.sph.radius > 0.0f) {
                const fvec<S> ls_dist = sphere_intersection(center, l.sph.radius, P, sampled_dir);

                const fvec<S> light_surf_pos[3] = {P[0] + sampled_dir[0] * ls_dist, P[1] + sampled_dir[1] * ls_dist,
                                                   P[2] + sampled_dir[2] * ls_dist};
                fvec<S> light_forward[3] = {light_surf_pos[0] - center[0], light_surf_pos[1] - center[1],
                                            light_surf_pos[2] - center[2]};
                normalize(light_forward);

                fvec<S> lp_biased[3];
                offset_ray(light_surf_pos, light_forward, lp_biased);

                const fvec<S> sampled_area = PI * disk_radius * disk_radius;
                const fvec<S> cos_theta = dot3(sampled_dir, light_normal);

                UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.lp[i]) = lp_biased[i]; })
                where(ray_queue[index], ls.pdf) = (disk_dist * disk_dist) / max(sampled_area * cos_theta, FLT_EPS);
            } else {
                UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.lp[i]) = center[i]; })
                where(ray_queue[index], ls.pdf) = (disk_dist * disk_dist) / PI;
            }

            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.L[i]) = sampled_dir[i]; })
            where(ray_queue[index], ls.area) = PI * disk_radius * disk_radius;
            where(ray_queue[index], ls.ray_flags) = l.ray_visibility;

            if (!l.visible) {
                where(ray_queue[index], ls.area) = 0.0f;
            }

            if (l.sph.spot > 0.0f) {
                fvec<S> _dot = min(-ls.L[0] * l.sph.dir[0] - ls.L[1] * l.sph.dir[1] - ls.L[2] * l.sph.dir[2], 1.0f);
                ivec<S> mask = simd_cast(_dot > 0.0f);
                if (mask.not_all_zeros()) {
                    fvec<S> _angle = 0.0f;
                    UNROLLED_FOR_S(i, S, {
                        if (mask.template get<i>()) {
                            _angle.template set<i>(acosf(_dot.template get<i>()));
                        }
                    })
                    const fvec<S> k = saturate((l.sph.spot - _angle) / l.sph.blend);
                    UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.col[i]) *= k; })
                }
                UNROLLED_FOR(i, 3, { where(~mask & ray_queue[index], ls.col[i]) = 0.0f; })
            }
        } else if (l.type == LIGHT_TYPE_DIR) {
            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.L[i]) = l.dir.dir[i]; })
            where(ray_queue[index], ls.area) = 0.0f;
            where(ray_queue[index], ls.pdf) = 1.0f;
            where(ray_queue[index], ls.dist_mul) = MAX_DIST;
            if (l.dir.tan_angle != 0.0f) {
                const float radius = l.dir.tan_angle;

                fvec<S> V[3];
                map_to_cone(rand_light_uv[0], rand_light_uv[1], ls.L, fvec<S>{radius}, V);
                safe_normalize(V);

                UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.L[i]) = V[i]; })
                where(ray_queue[index], ls.area) = PI * radius * radius;

                const fvec<S> cos_theta = dot3(ls.L, l.dir.dir);
                where(ray_queue[index], ls.pdf) = fvec<S>{1.0f} / max(ls.area * cos_theta, FLT_EPS);
            }
            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.lp[i]) = P[i] + ls.L[i]; })
            where(ray_queue[index], ls.ray_flags) = l.ray_visibility;

            if (!l.visible) {
                where(ray_queue[index], ls.area) = 0.0f;
            }
        } else if (l.type == LIGHT_TYPE_RECT) {
            fvec<S> lp[3];
            spread_shape_t<S> sh;
            spread_clamp_rect<S>(P, l, sh);
#if USE_SPHERICAL_AREA_LIGHT_SAMPLING
            fvec<S> pdf = SampleSphericalRectangle(P, sh.pos, sh.u, sh.v, rand_light_uv, lp);
            const ivec<S> invalid_pdf = ray_queue[index] & simd_cast(pdf <= 0.0f);
            if (invalid_pdf.not_all_zeros())
#endif
            {
                const fvec<S> r1 = rand_light_uv[0] - 0.5f, r2 = rand_light_uv[1] - 0.5f;
                UNROLLED_FOR(i, 3, { lp[i] = sh.pos[i] + sh.u[i] * r1 + sh.v[i] * r2; })
            }

            fvec<S> to_light[3];
            UNROLLED_FOR(i, 3, { to_light[i] = lp[i] - P[i]; })
            const fvec<S> ls_dist = normalize(to_light);

            float light_forward[3];
            cross(l.rect.u, l.rect.v, light_forward);
            normalize(light_forward);

            fvec<S> lp_biased[3], _light_forward[3] = {light_forward[0], light_forward[1], light_forward[2]};
            offset_ray(lp, _light_forward, lp_biased);
            UNROLLED_FOR(i, 3, {
                where(ray_queue[index], ls.lp[i]) = lp_biased[i];
                where(ray_queue[index], ls.L[i]) = to_light[i];
            })

            where(ray_queue[index], ls.area) = sh.area;
            where(ray_queue[index], ls.ray_flags) = l.ray_visibility;

            const fvec<S> cos_theta =
                -ls.L[0] * light_forward[0] - ls.L[1] * light_forward[1] - ls.L[2] * light_forward[2];
            where(invalid_pdf, pdf) = (ls_dist * ls_dist) / max(ls.area * cos_theta, FLT_EPS);
            where(cos_theta <= 0.0f, pdf) = 0.0f;
            where(ray_queue[index], ls.pdf) = pdf;
            where(ray_queue[index] & ~sh.ok, ls.pdf) = 0.0f;
            where(ray_queue[index] & ~sh.ok, ls.area) = 0.0f;

            if (!l.visible) {
                where(ray_queue[index], ls.area) = 0.0f;
            }

            if (l.sky_portal != 0) {
                fvec<S> env_col[3] = {sc.env.env_col[0], sc.env.env_col[1], sc.env.env_col[2]};
                if (sc.env.env_map != 0xffffffff) {
                    fvec<S> tex_col[3];
                    SampleLatlong_RGBE(*static_cast<const Cpu::TexStorageRGBA *>(textures[0]), sc.env.env_map, ls.L,
                                       sc.env.env_map_rotation, rand_tex_uv, ray_queue[index], tex_col);
                    UNROLLED_FOR(i, 3, { env_col[i] *= tex_col[i]; })
                }
                UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.col[i]) *= sc.env.env_col[i]; })
                where(ray_queue[index], ls.from_env) = -1;
            }
            if (l.rect.spread_normalization > 0.0f) {
                const fvec<S> att =
                    spread_attenuation(ls.L, _light_forward, l.rect.tan_half_spread, l.rect.spread_normalization);
                UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.col[i]) *= att; })
            }
        } else if (l.type == LIGHT_TYPE_DISK) {
            spread_shape_t<S> sh;
            spread_clamp_disk<S>(P, l, sh);

            fvec<S> offset[2] = {2.0f * rand_light_uv[0] - 1.0f, 2.0f * rand_light_uv[1] - 1.0f};
            const ivec<S> mask = simd_cast(offset[0] != 0.0f | offset[1] != 0.0f);
            if (mask.not_all_zeros()) {
                const ivec<S> off1_nz = simd_cast(offset[1] != 0.0f), off0_nz = simd_cast(offset[0] != 0.0f);
                fvec<S> theta = 0.5f * PI - 0.25f * PI * offset[0] / select(off1_nz, offset[1], fvec<S>{1.0f}),
                        r = offset[1];

                where(abs(offset[0]) > abs(offset[1]), r) = offset[0];
                where(abs(offset[0]) > abs(offset[1]), theta) =
                    0.25f * PI * offset[1] / select(off0_nz, offset[0], fvec<S>{1.0f});

                fvec<S> sincos_theta[2];
                portable_sincos(theta, sincos_theta[0], sincos_theta[1]);

                where(mask, offset[0]) = 0.5f * r * sincos_theta[1];
                where(mask, offset[1]) = 0.5f * r * sincos_theta[0];
            }

            fvec<S> lp[3] = {sh.pos[0] + sh.u[0] * offset[0] + sh.v[0] * offset[1],
                             sh.pos[1] + sh.u[1] * offset[0] + sh.v[1] * offset[1],
                             sh.pos[2] + sh.u[2] * offset[0] + sh.v[2] * offset[1]};
            if (sh.subrect.not_all_zeros()) {
                // lens-bbox lanes sample the covering quad uniformly
                const fvec<S> r1 = rand_light_uv[0] - 0.5f, r2 = rand_light_uv[1] - 0.5f;
                UNROLLED_FOR(i, 3, { where(sh.subrect, lp[i]) = sh.pos[i] + sh.u[i] * r1 + sh.v[i] * r2; })
            }

            fvec<S> to_light[3];
            UNROLLED_FOR(i, 3, { to_light[i] = lp[i] - P[i]; })
            const fvec<S> ls_dist = normalize(to_light);

            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.L[i]) = to_light[i]; })
            where(ray_queue[index], ls.area) = sh.area;
            where(ray_queue[index], ls.ray_flags) = l.ray_visibility;

            float light_forward[3];
            cross(l.disk.u, l.disk.v, light_forward);
            normalize(light_forward);

            fvec<S> lp_biased[3], _light_forward[3] = {light_forward[0], light_forward[1], light_forward[2]};
            offset_ray(lp, _light_forward, lp_biased);
            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.lp[i]) = lp_biased[i]; })

            const fvec<S> cos_theta =
                -ls.L[0] * light_forward[0] - ls.L[1] * light_forward[1] - ls.L[2] * light_forward[2];
            fvec<S> pdf = (ls_dist * ls_dist) / max(ls.area * cos_theta, FLT_EPS);
            where(cos_theta <= 0.0f, pdf) = 0.0f;
            where(ray_queue[index], ls.pdf) = pdf;
            where(ray_queue[index] & ~sh.ok, ls.pdf) = 0.0f;
            where(ray_queue[index] & ~sh.ok, ls.area) = 0.0f;

            if (!l.visible) {
                where(ray_queue[index], ls.area) = 0.0f;
            }

            if (l.sky_portal != 0) {
                fvec<S> env_col[3] = {sc.env.env_col[0], sc.env.env_col[1], sc.env.env_col[2]};
                if (sc.env.env_map != 0xffffffff) {
                    fvec<S> tex_col[3];
                    SampleLatlong_RGBE(*static_cast<const Cpu::TexStorageRGBA *>(textures[0]), sc.env.env_map, ls.L,
                                       sc.env.env_map_rotation, rand_tex_uv, ray_queue[index], tex_col);
                    UNROLLED_FOR(i, 3, { env_col[i] *= tex_col[i]; })
                }
                UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.col[i]) *= sc.env.env_col[i]; })
                where(ray_queue[index], ls.from_env) = -1;
            }
            if (l.disk.spread_normalization > 0.0f) {
                const fvec<S> att =
                    spread_attenuation(ls.L, _light_forward, l.disk.tan_half_spread, l.disk.spread_normalization);
                UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.col[i]) *= att; })

                // clamped sub-rect / circle domains can stick out of the emitter: those points radiate nothing
                const float len_u =
                    sqrtf(l.disk.u[0] * l.disk.u[0] + l.disk.u[1] * l.disk.u[1] + l.disk.u[2] * l.disk.u[2]);
                const float len_v =
                    sqrtf(l.disk.v[0] * l.disk.v[0] + l.disk.v[1] * l.disk.v[1] + l.disk.v[2] * l.disk.v[2]);
                const fvec<S> un0[3] = {l.disk.u[0] * (1.0f / len_u), l.disk.u[1] * (1.0f / len_u),
                                        l.disk.u[2] * (1.0f / len_u)};
                const fvec<S> vn0[3] = {l.disk.v[0] * (1.0f / len_v), l.disk.v[1] * (1.0f / len_v),
                                        l.disk.v[2] * (1.0f / len_v)};
                fvec<S> inplane[3];
                UNROLLED_FOR(i, 3, { inplane[i] = lp[i] - fvec<S>{l.disk.pos[i]}; })
                const fvec<S> su = dot3(inplane, un0), sv = dot3(inplane, vn0);
                const fvec<S> epsu = fvec<S>{(0.5f + 1e-7f) * len_u + 1e-6f};
                const fvec<S> epsv = fvec<S>{(0.5f + 1e-7f) * len_v + 1e-6f};
                const ivec<S> off_shape =
                    simd_cast((su / epsu) * (su / epsu) + (sv / epsv) * (sv / epsv) > fvec<S>{1.0f});
                const ivec<S> reject = ray_queue[index] & sh.ok & off_shape;
                where(reject, ls.pdf) = 0.0f;
                where(reject, ls.area) = 0.0f;
            }
        } else if (l.type == LIGHT_TYPE_LINE) {
            fvec<S> center_to_surface[3];
            UNROLLED_FOR(i, 3, { center_to_surface[i] = P[i] - l.line.pos[i]; })

            const float *light_dir = l.line.v;

            fvec<S> light_u[3] = {center_to_surface[1] * light_dir[2] - center_to_surface[2] * light_dir[1],
                                  center_to_surface[2] * light_dir[0] - center_to_surface[0] * light_dir[2],
                                  center_to_surface[0] * light_dir[1] - center_to_surface[1] * light_dir[0]};
            normalize(light_u);

            const fvec<S> light_v[3] = {light_u[1] * light_dir[2] - light_u[2] * light_dir[1],
                                        light_u[2] * light_dir[0] - light_u[0] * light_dir[2],
                                        light_u[0] * light_dir[1] - light_u[1] * light_dir[0]};

            const fvec<S> phi = PI * rand_light_uv[0];
            fvec<S> sin_phi, cos_phi;
            portable_sincos(phi, sin_phi, cos_phi);

            const fvec<S> normal[3] = {cos_phi * light_u[0] - sin_phi * light_v[0],
                                       cos_phi * light_u[1] - sin_phi * light_v[1],
                                       cos_phi * light_u[2] - sin_phi * light_v[2]};

            const fvec<S> lp[3] = {
                l.line.pos[0] + normal[0] * l.line.radius + (rand_light_uv[1] - 0.5f) * light_dir[0] * l.line.height,
                l.line.pos[1] + normal[1] * l.line.radius + (rand_light_uv[1] - 0.5f) * light_dir[1] * l.line.height,
                l.line.pos[2] + normal[2] * l.line.radius + (rand_light_uv[1] - 0.5f) * light_dir[2] * l.line.height};

            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.lp[i]) = lp[i]; })

            fvec<S> to_light[3];
            UNROLLED_FOR(i, 3, { to_light[i] = lp[i] - P[i]; })
            const fvec<S> ls_dist = normalize(to_light);

            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.L[i]) = to_light[i]; })
            const fvec<S> light_area = 0.5f * l.line.area;
            where(ray_queue[index], ls.area) = light_area;
            where(ray_queue[index], ls.ray_flags) = l.ray_visibility;

            const fvec<S> cos_theta = -dot3(ls.L, normal);
            fvec<S> pdf = (ls_dist * ls_dist) / max(light_area * cos_theta, FLT_EPS);
            where(cos_theta <= 0.0f, pdf) = 0.0f;
            where(ray_queue[index], ls.pdf) = pdf;

            if (!l.visible) {
                where(ray_queue[index], ls.area) = 0.0f;
            }
        } else if (l.type == LIGHT_TYPE_TRI) {
            const mesh_instance_t &lmi = sc.mesh_instances[l.tri.mi_index];
            const uint32_t ltri_index = l.tri.tri_index;

            const vertex_t &v1 = sc.vertices[sc.vtx_indices[ltri_index * 3 + 0]],
                           &v2 = sc.vertices[sc.vtx_indices[ltri_index * 3 + 1]],
                           &v3 = sc.vertices[sc.vtx_indices[ltri_index * 3 + 2]];

            float p1[3], p2[3], p3[3];
            TransformPoint(v1.p, lmi.xform, p1);
            TransformPoint(v2.p, lmi.xform, p2);
            TransformPoint(v3.p, lmi.xform, p3);

            const fvec<S> vp1[3] = {p1[0], p1[1], p1[2]}, vp2[3] = {p2[0], p2[1], p2[2]},
                          vp3[3] = {p3[0], p3[1], p3[2]};

            const float e1[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]},
                        e2[3] = {p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2]};
            float light_forward[3];
            cross(e1, e2, light_forward);

            const float light_fwd_len =
                sqrtf(light_forward[0] * light_forward[0] + light_forward[1] * light_forward[1] +
                      light_forward[2] * light_forward[2]);
            where(ray_queue[index], ls.area) = 0.5f * light_fwd_len;
            UNROLLED_FOR(i, 3, { light_forward[i] /= light_fwd_len; })
            where(ray_queue[index], ls.ray_flags) = l.ray_visibility;

            fvec<S> lp[3] = {};
            fvec<S> luvs[2] = {};
            fvec<S> pdf = {};

#if USE_SPHERICAL_AREA_LIGHT_SAMPLING
            // Spherical triangle sampling
            fvec<S> dir[3];
            pdf = SampleSphericalTriangle(P, vp1, vp2, vp3, rand_light_uv, dir);
            const ivec<S> pdf_positive = ray_queue[index] & simd_cast(pdf > 0.0f);
            if (pdf_positive.not_all_zeros()) {
                // find u, v, t of intersection point
                fvec<S> pvec[3];
                cross(dir, e2, pvec);
                fvec<S> tvec[3];
                UNROLLED_FOR(i, 3, { tvec[i] = P[i] - p1[i]; })
                fvec<S> qvec[3];
                cross(tvec, e1, qvec);

                const fvec<S> det = dot3(e1, pvec);
                // coplanar P => det == 0: inf denom gives exact-0 inv (old safe_div value), kills 0 * inf INVALID
                const fvec<S> inv_det = fvec<S>{1.0f} / select(det != 0.0f, det, fvec<S>{INFINITY});
                const fvec<S> tri_u = dot3(tvec, pvec) * inv_det, tri_v = dot3(dir, qvec) * inv_det;

                UNROLLED_FOR(i, 3, {
                    where(pdf_positive, lp[i]) = (1.0f - tri_u - tri_v) * p1[i] + tri_u * p2[i] + tri_v * p3[i];
                })
                UNROLLED_FOR(i, 2, {
                    where(pdf_positive, luvs[i]) = (1.0f - tri_u - tri_v) * v1.t[i] + tri_u * v2.t[i] + tri_v * v3.t[i];
                })

                UNROLLED_FOR(i, 3, { where(pdf_positive, ls.L[i]) = dir[i]; })
            }
            const ivec<S> pdf_negative = ray_queue[index] & ~pdf_positive;
#else  // USE_SPHERICAL_AREA_LIGHT_SAMPLING
            const ivec<S> pdf_negative = -1;
#endif // USE_SPHERICAL_AREA_LIGHT_SAMPLING
            if (pdf_negative.not_all_zeros()) {
                // Simple area sampling
                const fvec<S> r1 = sqrt(rand_light_uv[0]), r2 = rand_light_uv[1];

                UNROLLED_FOR(i, 2, {
                    where(pdf_negative, luvs[i]) = v1.t[i] * (1.0f - r1) + r1 * (v2.t[i] * (1.0f - r2) + v3.t[i] * r2);
                })
                UNROLLED_FOR(i, 3, {
                    where(pdf_negative, lp[i]) = p1[i] * (1.0f - r1) + r1 * (p2[i] * (1.0f - r2) + p3[i] * r2);
                })

                fvec<S> to_light[3] = {lp[0] - P[0], lp[1] - P[1], lp[2] - P[2]};
                const fvec<S> ls_dist = normalize(to_light);

                UNROLLED_FOR(i, 3, { where(pdf_negative, ls.L[i]) = to_light[i]; })
                const fvec<S> cos_theta = -dot3(ls.L, light_forward);
                // old guarded max(fd, FLT_EPS) denom kept: mask-off lanes still divide, ls_dist can be exactly 0
                where(pdf_negative, pdf) =
                    (ls_dist * ls_dist) / select(pdf_negative, max(ls.area * cos_theta, FLT_EPS), fvec<S>{1.0f});
            }

            fvec<S> cos_theta = -dot3(ls.L, light_forward);

            fvec<S> lp_biased[3], vlight_forward[3] = {light_forward[0], light_forward[1], light_forward[2]};
            UNROLLED_FOR(i, 3, { where(cos_theta < 0.0f, vlight_forward[i]) = -vlight_forward[i]; })
            offset_ray(lp, vlight_forward, lp_biased);
            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.lp[i]) = lp_biased[i]; })
            if (l.doublesided) {
                cos_theta = abs(cos_theta);
            }
            ivec<S> accept = simd_cast(cos_theta > 0.0f) & ray_queue[index];
            if (accept.not_all_zeros()) {
                where(accept, ls.pdf) = pdf;
                if (l.tri.tex_index != 0xffffffff) {
                    fvec<S> tex_col[4] = {};
                    SampleBilinear(textures, l.tri.tex_index, luvs, ivec<S>{0}, rand_tex_uv, accept, tex_col);
                    if (l.tri.tex_index & TEX_YCOCG_BIT) {
                        YCoCg_to_RGB(tex_col, tex_col);
                    }
                    if (l.tri.tex_index & TEX_SRGB_BIT) {
                        srgb_to_linear(tex_col, tex_col);
                    }
                    UNROLLED_FOR(i, 3, { where(accept, ls.col[i]) *= tex_col[i]; })
                }
            }
        } else if (l.type == LIGHT_TYPE_ENV) {
            fvec<S> dir_and_pdf[4];
            if (sc.env.qtree_levels) {
                // Sample environment using quadtree
                const auto *qtree_mips = reinterpret_cast<const fvec4 *const *>(sc.env.qtree_mips);

                Sample_EnvQTree(sc.env.env_map_rotation, qtree_mips, sc.env.qtree_levels, ri, rand_light_uv[0],
                                rand_light_uv[1], dir_and_pdf);
            } else {
                // Sample environment as hemishpere
                fvec<S> cs, sn;
                const fvec<S> r = concentric_disk(rand_light_uv[0], rand_light_uv[1], cs, sn);
                const fvec<S> q = r * r;
                const fvec<S> radius = sqrt(max(1.0f - q * q, 0.0f));

                const fvec<S> V[3] = {cs * radius, sn * radius, q}; // in tangent-space
                world_from_tangent(T, B, N, V, dir_and_pdf);
                dir_and_pdf[3] = 0.5f / PI;
            }

            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.L[i]) = dir_and_pdf[i]; })

            fvec<S> tex_col[3] = {1.0f, 1.0f, 1.0f};
            if (sc.env.env_map != 0xffffffff) {
                SampleLatlong_RGBE(*static_cast<const Cpu::TexStorageRGBA *>(textures[0]), sc.env.env_map, ls.L,
                                   sc.env.env_map_rotation, rand_tex_uv, ray_queue[index], tex_col);
            }
            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.col[i]) *= sc.env.env_col[i] * tex_col[i]; })

            where(ray_queue[index], ls.area) = 1.0f;
            UNROLLED_FOR(i, 3, { where(ray_queue[index], ls.lp[i]) = P[i] + ls.L[i]; })
            where(ray_queue[index], ls.dist_mul) = MAX_DIST;
            where(ray_queue[index], ls.pdf) = dir_and_pdf[3];
            where(ray_queue[index], ls.from_env) = -1;
            where(ray_queue[index], ls.ray_flags) = l.ray_visibility;
        }

        ++index;
    }

    const ivec<S> temp_mask = simd_cast((ls.col[0] + ls.col[1] + ls.col[2]) < FLT_EPS);
    where(ray_mask & temp_mask, ls.pdf) = 0.0f;
    where(ray_mask, ls.pdf) /= factor;
}

template <int S>
void Ray::NS::IntersectAreaLights(const ray_data_t<S> &r, Span<const light_t> lights,
                                  Span<const light_cwbvh_node_t> nodes, Span<const uint32_t> leaf_lights,
                                  hit_data_t<S> &inout_inter) {
    const int SS = S <= 8 ? S : 8;

    fvec<S> inv_d[3], inv_d_o[3];
    comp_aux_inv_values(r.o, r.d, inv_d, inv_d_o);

    alignas(S * 4) int ray_masks[S];
    alignas(S * 4) float inter_t[S];
    r.mask.store_to(ray_masks, vector_aligned);
    inout_inter.t.store_to(inter_t, vector_aligned);

    const uvec<S> _ray_flags = uvec<S>(1 << get_ray_type(r.depth));
    alignas(S * 4) uint32_t ray_flags[S];
    _ray_flags.store_to(ray_flags, vector_aligned);

    // NOTE: triangle lights are processed separately
    static uint32_t LightTypesMask = (1u << LIGHT_TYPE_SPHERE) | (1u << LIGHT_TYPE_DIR) | (1u << LIGHT_TYPE_LINE) |
                                     (1u << LIGHT_TYPE_RECT) | (1u << LIGHT_TYPE_DISK) | (1u << LIGHT_TYPE_ENV);

    for (int ri = 0; ri < S; ri++) {
        if (!ray_masks[ri]) {
            continue;
        }

        // recombine in AoS layout
        const float _ro[3] = {r.o[0][ri], r.o[1][ri], r.o[2][ri]}, _rd[3] = {r.d[0][ri], r.d[1][ri], r.d[2][ri]},
                    _inv_d[3] = {inv_d[0][ri], inv_d[1][ri], inv_d[2][ri]},
                    _inv_d_o[3] = {inv_d_o[0][ri], inv_d_o[1][ri], inv_d_o[2][ri]};

        // Direction-ordered compressed-stack traversal (CWBVH paper), same shape as the scene
        // tree traversals: morton slot order + ray direction sign bits give the visit order
        const uint32_t flip_bits = (_rd[0] < 0.0f ? 1u : 0u) | (_rd[1] < 0.0f ? 2u : 0u) | (_rd[2] < 0.0f ? 4u : 0u);
        const uint32_t f0 = 0u - (flip_bits & 1u), f1 = 0u - ((flip_bits >> 1) & 1u), f2 = 0u - ((flip_bits >> 2) & 1u);

        TraversalStateStack_Single<MAX_STACK_SIZE, light_cwbvh_stack_entry_t> st;
        st.push(0u /* root_index */, 0u /* masks_L */);

        while (!st.empty()) {
            const light_cwbvh_stack_entry_t cur = st.pop();
            uint32_t node_ref = cur.child_base;
            uint32_t L = cur.masks_L >> 16;

            if ((cur.masks_L & 0xFFFFu) != 0) {
                // resume a tested node: bsf picks the nearest pending internal child, popc
                // addresses it from child_base - no node reload, no box re-test
                const uint32_t imask = cur.masks_L & 0xFFu;
                const uint32_t vmask = (cur.masks_L >> 8) & 0xFFu;
                const long k = GetFirstBit(vmask);
                const uint32_t slot = uint32_t(k) ^ flip_bits;
                const uint32_t rest = vmask & ~(1u << k);
                if (rest != 0) {
                    st.push(light_cwbvh_stack_entry_t{
                        cur.child_base,
                        (rest << 8) | imask | (L << 16),
                        {cur.q[0], cur.q[1], cur.q[2], cur.q[3], cur.q[4], cur.q[5], cur.q[6], cur.q[7]}});
                }
                L += cur.q[slot];
                node_ref = cur.child_base + popc8(imask & ((1u << slot) - 1u));
            }

        TRAVERSE:
            if ((node_ref & LEAF_NODE_BIT) == 0) {
                const light_cwbvh_node_t &n = nodes[node_ref];

                alignas(32) float bbox_min[3][8], bbox_max[3][8];
                long mask =
                    light_cwbvh_hit_mask<SS>(n, _inv_d, _inv_d_o, inter_t[ri], LightTypesMask, bbox_min, bbox_max);
                if (mask == 0) {
                    continue;
                }

                fvec<SS> importance[8 / SS];
                calc_lnode_importance<SS>(n, bbox_min, bbox_max, _ro, value_ptr(importance[0]));

                fvec<SS> total_importance_v = 0.0f;
                UNROLLED_FOR_S(i, 8 / SS, {
                    mask &= ~(simd_cast(importance[i] == 0.0).movemask() << (i * SS));
                    total_importance_v += importance[i];
                })
                if (!mask) {
                    continue;
                }

                const float total_importance = hsum(total_importance_v);
                // vectorized divide (per-lane IEEE-identical to the scalar divides)
                alignas(32) float factors[8];
                UNROLLED_FOR_S(i, 8 / SS,
                               { (importance[i] / total_importance).store_to(&factors[i * SS], vector_aligned); })
                uint8_t q[8] = {};
                for (uint32_t hm = uint32_t(mask); hm != 0;) {
                    const long i = GetFirstBit(hm);
                    hm &= ~(1u << i);
                    q[i] = light_factor_q(factors[i]);
                }

                const uint32_t node_imask = cwbvh_internal_mask(n);
                // drain the hit leaf lights right away: meta4 gives each leaf's rank into the
                // parent's contiguous light block
                for (uint32_t lm = uint32_t(mask) & ~node_imask; lm != 0;) {
                    const long li = GetFirstBit(lm);
                    lm &= ~(1u << li);
                    const uint32_t meta = (n.meta4[li >> 2] >> (8 * (li & 3))) & 0xFFu;
                    const int light_index = int(leaf_lights[n.prim_base + (meta & 0x3Fu)] & PRIM_INDEX_BITS);
                    const float factor = light_factor_decode(L + q[li]);
                    const light_t &l = lights[light_index];
                    if (!l.visible || (l.ray_visibility & ray_flags[ri]) == 0) {
                        continue;
                    }
                    // Portal lights affect only missed rays
                    // TODO: actually process multiple rays
                    ivec<S> ray_mask = 0;
                    ray_mask.set(ri, -1);
                    ray_mask &= ~(ivec<S>{l.sky_portal ? -1 : 0} & simd_cast(inout_inter.v >= 0.0f));
                    if (ray_mask.all_zeros()) {
                        continue;
                    }

                    const fvec<S> no_shadow = simd_cast(l.cast_shadow ? ivec<S>{0} : ivec<S>{-1});
                    if (l.type == LIGHT_TYPE_SPHERE) {
                        const fvec<S> op[3] = {l.sph.pos[0] - r.o[0], l.sph.pos[1] - r.o[1], l.sph.pos[2] - r.o[2]};
                        const fvec<S> b = dot3(op, r.d);
                        fvec<S> det = b * b - dot3(op, op) + l.sph.radius * l.sph.radius;

                        ivec<S> imask = simd_cast(det >= 0.0f) & ray_mask;
                        if (imask.not_all_zeros()) {
                            det = safe_sqrt(det);
                            const fvec<S> t1 = b - det, t2 = b + det;

                            fvec<S> mask1 = (t1 > HIT_EPS) & ((t1 < inout_inter.t) | no_shadow) & simd_cast(imask);
                            const fvec<S> mask2 =
                                (t2 > HIT_EPS) & ((t2 < inout_inter.t) | no_shadow) & simd_cast(imask) & ~mask1;

                            if (l.sph.spot > 0.0f) {
                                const fvec<S> _dot =
                                    min(-r.d[0] * l.sph.dir[0] - r.d[1] * l.sph.dir[1] - r.d[2] * l.sph.dir[2], 1.0f);
                                mask1 &= (_dot > 0.0f);
                                const ivec<S> imask1 = simd_cast(mask1);
                                if (imask1.not_all_zeros()) {
                                    fvec<S> _angle = 0.0f;
                                    UNROLLED_FOR_S(i, S, {
                                        if (imask1.template get<i>()) {
                                            _angle.template set<i>(acosf(_dot.template get<i>()));
                                        }
                                    })
                                    mask1 &= (_angle <= l.sph.spot);
                                }
                            }

                            where(mask1 | mask2, inout_inter.v) = 0.0f;
                            where(mask1 | mask2, inout_inter.obj_index) = -light_index - 1;
                            where(mask1, inout_inter.t) = t1;
                            where(mask2, inout_inter.t) = t2;
                            where(mask1 | mask2, inout_inter.u) = factor;
                            inout_inter.t.store_to(inter_t, vector_aligned);
                        }
                    } else if (l.type == LIGHT_TYPE_DIR) {
                        const fvec<S> cos_theta = dot3(r.d, l.dir.dir);
                        const ivec<S> imask = simd_cast(cos_theta > portable_cos(fvec<S>{l.dir.angle})) & ray_mask &
                                              (simd_cast(inout_inter.v < 0.0f) | simd_cast(no_shadow));
                        where(imask, inout_inter.v) = 0.0f;
                        where(imask, inout_inter.obj_index) = -light_index - 1;
                        where(imask, inout_inter.t) = 1.0f / cos_theta;
                        where(imask, inout_inter.u) = factor;
                        inout_inter.t.store_to(inter_t, vector_aligned);
                    } else if (l.type == LIGHT_TYPE_RECT) {
                        float light_fwd[3];
                        cross(l.rect.u, l.rect.v, light_fwd);
                        normalize(light_fwd);

                        const float plane_dist = dot3(light_fwd, l.rect.pos);

                        const fvec<S> cos_theta = dot3(r.d, light_fwd);
                        const fvec<S> t =
                            (plane_dist - dot3(light_fwd, r.o)) / select(cos_theta < 0.0f, cos_theta, fvec<S>{-1.0f});

                        const ivec<S> imask =
                            simd_cast((cos_theta < 0.0f) & (t > HIT_EPS) & ((t < inout_inter.t) | no_shadow)) &
                            ray_mask;
                        if (imask.not_all_zeros()) {
                            const float dot_u = dot3(l.rect.u, l.rect.u);
                            const float dot_v = dot3(l.rect.v, l.rect.v);

                            const fvec<S> p[3] = {fmadd(r.d[0], t, r.o[0]), fmadd(r.d[1], t, r.o[1]),
                                                  fmadd(r.d[2], t, r.o[2])};
                            const fvec<S> vi[3] = {p[0] - l.rect.pos[0], p[1] - l.rect.pos[1], p[2] - l.rect.pos[2]};

                            const fvec<S> a1 = dot3(l.rect.u, vi) / dot_u;
                            const fvec<S> a2 = dot3(l.rect.v, vi) / dot_v;

                            const fvec<S> temp[3] = {-r.d[0], -r.d[1], -r.d[2]};
                            const fvec<S> tan_angl = tan_angle(temp, light_fwd);

                            const fvec<S> final_mask = (a1 >= -0.5f & a1 <= 0.5f) & (a2 >= -0.5f & a2 <= 0.5f) &
                                                       (tan_angl < l.rect.tan_half_spread) & simd_cast(imask);

                            where(final_mask, inout_inter.v) = 0.0f;
                            where(final_mask, inout_inter.obj_index) = -light_index - 1;
                            where(final_mask, inout_inter.t) = t;
                            where(final_mask, inout_inter.u) = factor;
                            inout_inter.t.store_to(inter_t, vector_aligned);
                        }
                    } else if (l.type == LIGHT_TYPE_DISK) {
                        float light_fwd[3];
                        cross(l.disk.u, l.disk.v, light_fwd);
                        normalize(light_fwd);

                        const float plane_dist = dot3(light_fwd, l.disk.pos);

                        const fvec<S> cos_theta = dot3(r.d, light_fwd);
                        const fvec<S> t =
                            (plane_dist - dot3(light_fwd, r.o)) / select(cos_theta < 0.0f, cos_theta, fvec<S>{-1.0f});

                        const ivec<S> imask =
                            simd_cast((cos_theta < 0.0f) & (t > HIT_EPS) & ((t < inout_inter.t) | no_shadow)) &
                            ray_mask;
                        if (imask.not_all_zeros()) {
                            const float dot_u = dot3(l.disk.u, l.disk.u);
                            const float dot_v = dot3(l.disk.v, l.disk.v);

                            const fvec<S> p[3] = {fmadd(r.d[0], t, r.o[0]), fmadd(r.d[1], t, r.o[1]),
                                                  fmadd(r.d[2], t, r.o[2])};
                            const fvec<S> vi[3] = {p[0] - l.disk.pos[0], p[1] - l.disk.pos[1], p[2] - l.disk.pos[2]};

                            const fvec<S> a1 = dot3(l.disk.u, vi) / dot_u;
                            const fvec<S> a2 = dot3(l.disk.v, vi) / dot_v;

                            const fvec<S> temp[3] = {-r.d[0], -r.d[1], -r.d[2]};
                            const fvec<S> tan_angl = tan_angle(temp, light_fwd);

                            const fvec<S> final_mask = (sqrt(a1 * a1 + a2 * a2) <= 0.5f) &
                                                       (tan_angl < l.disk.tan_half_spread) & simd_cast(imask);

                            where(final_mask, inout_inter.v) = 0.0f;
                            where(final_mask, inout_inter.obj_index) = -light_index - 1;
                            where(final_mask, inout_inter.t) = t;
                            where(final_mask, inout_inter.u) = factor;
                            inout_inter.t.store_to(inter_t, vector_aligned);
                        }
                    } else if (l.type == LIGHT_TYPE_LINE) {
                        const float *light_dir = l.line.v;

                        float light_v[3];
                        cross(l.line.u, light_dir, light_v);

                        fvec<S> _ro1[3] = {r.o[0] - l.line.pos[0], r.o[1] - l.line.pos[1], r.o[2] - l.line.pos[2]};
                        const fvec<S> ro[3] = {dot3(_ro1, light_dir), dot3(_ro1, l.line.u), dot3(_ro1, light_v)};
                        const fvec<S> rd[3] = {dot3(r.d, light_dir), dot3(r.d, l.line.u), dot3(r.d, light_v)};

                        const fvec<S> A = rd[2] * rd[2] + rd[1] * rd[1];
                        const fvec<S> B = 2.0f * (rd[2] * ro[2] + rd[1] * ro[1]);
                        const fvec<S> C = ro[2] * ro[2] + ro[1] * ro[1] - l.line.radius * l.line.radius;

                        fvec<S> t0, t1;
                        ivec<S> imask = quadratic(A, B, C, t0, t1);
                        imask &= simd_cast(t0 > HIT_EPS) & simd_cast(t1 > HIT_EPS);

                        const fvec<S> t = min(t0, t1);
                        const fvec<S> p[3] = {fmadd(rd[0], t, ro[0]), fmadd(rd[1], t, ro[1]), fmadd(rd[2], t, ro[2])};

                        imask &= simd_cast(abs(p[0]) < 0.5f * l.line.height) &
                                 simd_cast((t < inout_inter.t) | no_shadow) & ray_mask;

                        where(imask, inout_inter.v) = 0.0f;
                        where(imask, inout_inter.obj_index) = -light_index - 1;
                        where(imask, inout_inter.t) = t;
                        where(imask, inout_inter.u) = factor;
                        inout_inter.t.store_to(inter_t, vector_aligned);
                    } else if (l.type == LIGHT_TYPE_ENV) {
                        // NOTE: mask remains empty
                        where(simd_cast(inout_inter.v < 0.0f) & ray_mask, inout_inter.obj_index) = -light_index - 1;
                        where(simd_cast(inout_inter.v < 0.0f) & ray_mask, inout_inter.u) = factor;
                    }
                }

                // internal children: swizzle the hit mask into visit order (index XOR with the
                // direction sign bits = three conditional bit-pair swaps, branchless), descend
                // into the nearest one and push the rest as one compressed entry
                const uint32_t internal_hits = uint32_t(mask) & node_imask;
                if (internal_hits == 0) {
                    continue;
                }
                uint32_t m = internal_hits;
                uint32_t d = ((m >> 1) ^ m) & 0x55u & f0;
                m ^= d | (d << 1);
                d = ((m >> 2) ^ m) & 0x33u & f1;
                m ^= d | (d << 2);
                d = ((m >> 4) ^ m) & 0x0Fu & f2;
                m ^= d | (d << 4);
                const long k = GetFirstBit(m);
                const uint32_t slot = uint32_t(k) ^ flip_bits;
                const uint32_t rest = m & ~(1u << k);
                if (rest != 0) {
                    st.push(light_cwbvh_stack_entry_t{cwbvh_child_base(n),
                                                      (rest << 8) | node_imask | (L << 16),
                                                      {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]}});
                }
                L += q[slot];
                node_ref = cwbvh_internal_child(n, slot);
                goto TRAVERSE;
            }
        }
    }
}

template <int S>
Ray::NS::fvec<S> Ray::NS::IntersectAreaLights(const shadow_ray_t<S> &r, Span<const light_t> lights,
                                              Span<const light_cwbvh_node_t> nodes, Span<const uint32_t> leaf_lights) {
    fvec<S> inv_d[3], inv_d_o[3];
    comp_aux_inv_values(r.o, r.d, inv_d, inv_d_o);

    const fvec<S> rdist = abs(r.dist);
    const ivec<S> env_ray = simd_cast(r.dist < 0.0f);
    fvec<S> ret = 1.0f;

    ivec<S> ray_mask = r.mask;

    alignas(S * 4) int ray_masks[S];
    alignas(S * 4) float inter_t[S];
    ray_mask.store_to(ray_masks, vector_aligned);
    rdist.store_to(inter_t, vector_aligned);

    static uint32_t LightTypesMask = (1u << LIGHT_TYPE_RECT) | (1u << LIGHT_TYPE_DISK);

    for (int ri = 0; ri < S; ri++) {
        if (!ray_masks[ri]) {
            continue;
        }

        // recombine in AoS layout
        const float _rd[3] = {r.d[0][ri], r.d[1][ri], r.d[2][ri]};
        const float _inv_d[3] = {inv_d[0][ri], inv_d[1][ri], inv_d[2][ri]},
                    _inv_d_o[3] = {inv_d_o[0][ri], inv_d_o[1][ri], inv_d_o[2][ri]};

        const uint32_t flip_bits = (_rd[0] < 0.0f ? 1u : 0u) | (_rd[1] < 0.0f ? 2u : 0u) | (_rd[2] < 0.0f ? 4u : 0u);
        const uint32_t f0 = 0u - (flip_bits & 1u), f1 = 0u - ((flip_bits >> 1) & 1u), f2 = 0u - ((flip_bits >> 2) & 1u);

        TraversalStateStack_Single<MAX_STACK_SIZE, cwbvh_stack_entry_t> st;
        st.push(0u /* root_index */, 0u);

        while (!st.empty() && ray_masks[ri]) {
            const cwbvh_stack_entry_t cur = st.pop();
            uint32_t node_ref = cur.node_index;

            if (cur.pending_mask != 0) {
                // resume a tested node: bsf picks the nearest pending internal child, popc
                // addresses it from child_base - no node reload, no box re-test
                const uint32_t imask = cur.pending_mask & 0xFFu;
                const uint32_t vmask = cur.pending_mask >> 8;
                const long k = GetFirstBit(vmask);
                const uint32_t slot = uint32_t(k) ^ flip_bits;
                const uint32_t rest = vmask & ~(1u << k);
                if (rest != 0) {
                    st.push(cur.node_index, (rest << 8) | imask);
                }
                node_ref = cur.node_index + popc8(imask & ((1u << slot) - 1u));
            }

        TRAVERSE:
            if ((node_ref & LEAF_NODE_BIT) == 0) {
                const light_cwbvh_node_t &n = nodes[node_ref];

                alignas(32) float bbox_min[3][8], bbox_max[3][8];
                const long mask =
                    light_cwbvh_hit_mask<S>(n, _inv_d, _inv_d_o, inter_t[ri], LightTypesMask, bbox_min, bbox_max);
                if (mask == 0) {
                    continue;
                }
                const uint32_t node_imask = cwbvh_internal_mask(n);
                // drain the hit leaf lights right away
                for (uint32_t lm = uint32_t(mask) & ~node_imask; lm != 0;) {
                    const long li = GetFirstBit(lm);
                    lm &= ~(1u << li);
                    const uint32_t meta = (n.meta4[li >> 2] >> (8 * (li & 3))) & 0xFFu;
                    const int light_index = int(leaf_lights[n.prim_base + (meta & 0x3Fu)] & PRIM_INDEX_BITS);
                    const light_t &l = lights[light_index];
                    if ((l.ray_visibility & RAY_TYPE_SHADOW_BIT) == 0) {
                        continue;
                    }
                    const ivec<S> portal_mask = l.sky_portal ? env_ray : -1;
                    if (l.type == LIGHT_TYPE_RECT) {
                        float light_fwd[3];
                        cross(l.rect.u, l.rect.v, light_fwd);
                        normalize(light_fwd);

                        const float plane_dist = dot3(light_fwd, l.rect.pos);

                        const fvec<S> cos_theta = dot3(r.d, light_fwd);
                        const fvec<S> t =
                            (plane_dist - dot3(light_fwd, r.o)) / select(cos_theta < 0.0f, cos_theta, fvec<S>{-1.0f});

                        const ivec<S> imask =
                            simd_cast((cos_theta < 0.0f) & (t > HIT_EPS) & (t < rdist)) & portal_mask & ray_mask;
                        if (imask.not_all_zeros()) {
                            const float dot_u = dot3(l.rect.u, l.rect.u);
                            const float dot_v = dot3(l.rect.v, l.rect.v);

                            const fvec<S> p[3] = {fmadd(r.d[0], t, r.o[0]), fmadd(r.d[1], t, r.o[1]),
                                                  fmadd(r.d[2], t, r.o[2])};
                            const fvec<S> vi[3] = {p[0] - l.rect.pos[0], p[1] - l.rect.pos[1], p[2] - l.rect.pos[2]};

                            const fvec<S> a1 = dot3(l.rect.u, vi) / dot_u;
                            const fvec<S> a2 = dot3(l.rect.v, vi) / dot_v;

                            const fvec<S> temp[3] = {-r.d[0], -r.d[1], -r.d[2]};
                            const fvec<S> tan_angl = tan_angle(temp, light_fwd);

                            const fvec<S> final_mask = (a1 >= -0.5f & a1 <= 0.5f) & (a2 >= -0.5f & a2 <= 0.5f) &
                                                       (tan_angl < l.rect.tan_half_spread) & simd_cast(imask);

                            ray_mask &= ~simd_cast(final_mask);
                            where(final_mask, ret) = 0.0f;
                            ray_mask.store_to(ray_masks, vector_aligned);
                        }
                    } else if (l.type == LIGHT_TYPE_DISK) {
                        float light_fwd[3];
                        cross(l.disk.u, l.disk.v, light_fwd);
                        normalize(light_fwd);

                        const float plane_dist = dot3(light_fwd, l.disk.pos);

                        const fvec<S> cos_theta = dot3(r.d, light_fwd);
                        const fvec<S> t =
                            (plane_dist - dot3(light_fwd, r.o)) / select(cos_theta < 0.0f, cos_theta, fvec<S>{-1.0f});

                        const ivec<S> imask =
                            simd_cast((cos_theta < 0.0f) & (t > HIT_EPS) & (t < rdist)) & portal_mask & ray_mask;
                        if (imask.not_all_zeros()) {
                            const float dot_u = dot3(l.disk.u, l.disk.u);
                            const float dot_v = dot3(l.disk.v, l.disk.v);

                            const fvec<S> p[3] = {fmadd(r.d[0], t, r.o[0]), fmadd(r.d[1], t, r.o[1]),
                                                  fmadd(r.d[2], t, r.o[2])};
                            const fvec<S> vi[3] = {p[0] - l.disk.pos[0], p[1] - l.disk.pos[1], p[2] - l.disk.pos[2]};

                            const fvec<S> a1 = dot3(l.disk.u, vi) / dot_u;
                            const fvec<S> a2 = dot3(l.disk.v, vi) / dot_v;

                            const fvec<S> temp[3] = {-r.d[0], -r.d[1], -r.d[2]};
                            const fvec<S> tan_angl = tan_angle(temp, light_fwd);

                            const fvec<S> final_mask = (sqrt(a1 * a1 + a2 * a2) <= 0.5f) &
                                                       (tan_angl < l.disk.tan_half_spread) & simd_cast(imask);

                            ray_mask &= ~simd_cast(final_mask);
                            where(final_mask, ret) = 0.0f;
                            ray_mask.store_to(ray_masks, vector_aligned);
                        }
                    }
                }

                // internal children: swizzle the hit mask into visit order, descend into the
                // nearest one and push the rest as one compressed entry
                const uint32_t internal_hits = uint32_t(mask) & node_imask;
                if (internal_hits == 0) {
                    continue;
                }
                uint32_t m = internal_hits;
                uint32_t d = ((m >> 1) ^ m) & 0x55u & f0;
                m ^= d | (d << 1);
                d = ((m >> 2) ^ m) & 0x33u & f1;
                m ^= d | (d << 2);
                d = ((m >> 4) ^ m) & 0x0Fu & f2;
                m ^= d | (d << 4);
                const long k = GetFirstBit(m);
                const uint32_t slot = uint32_t(k) ^ flip_bits;
                const uint32_t rest = m & ~(1u << k);
                if (rest != 0) {
                    st.push(cwbvh_child_base(n), (rest << 8) | node_imask);
                }
                node_ref = cwbvh_internal_child(n, slot);
                goto TRAVERSE;
            }
        }
    }

    return ret;
}

template <int S>
Ray::NS::fvec<S> Ray::NS::EvalTriLightFactor(const fvec<S> P[3], const ivec<S> &_mask, const ivec<S> &tri_index,
                                             Span<const light_t> lights, Span<const light_cwbvh_node_t> nodes,
                                             Span<const uint32_t> leaf_lights) {
    const int SS = S <= 8 ? S : 8;

    fvec<S> ret = 1.0f;

    for (int ri = 0; ri < S; ri++) {
        if (!_mask[ri]) {
            continue;
        }

        // recombine in AoS layout
        const float _p[3] = {P[0][ri], P[1][ri], P[2][ri]};

        TraversalStateStack_Single<MAX_STACK_SIZE, light_cwbvh_stack_entry_t> st;
        st.push(0u /* root_index */, 0u /* masks_L */);

        bool found = false;
        while (!st.empty() && !found) {
            const light_cwbvh_stack_entry_t cur = st.pop();
            uint32_t node_ref = cur.child_base;
            uint32_t L = cur.masks_L >> 16;

            if ((cur.masks_L & 0xFFFFu) != 0) {
                // resume a tested node: bsf picks the next pending internal child, popc addresses
                // it from child_base - no node reload, no containment re-test
                const uint32_t imask = cur.masks_L & 0xFFu;
                const uint32_t vmask = (cur.masks_L >> 8) & 0xFFu;
                const long k = GetFirstBit(vmask);
                const uint32_t rest = vmask & ~(1u << k);
                if (rest != 0) {
                    st.push(light_cwbvh_stack_entry_t{
                        cur.child_base,
                        (rest << 8) | imask | (L << 16),
                        {cur.q[0], cur.q[1], cur.q[2], cur.q[3], cur.q[4], cur.q[5], cur.q[6], cur.q[7]}});
                }
                L += cur.q[k];
                node_ref = cur.child_base + popc8(imask & ((1u << k) - 1u));
            }

        TRAVERSE:
            if ((node_ref & LEAF_NODE_BIT) == 0) {
                const light_cwbvh_node_t &n = nodes[node_ref];

                // Unpack bounds (pow2 quantization: the step comes from ch_exp)
                const float step[3] = {pow2FromExp(n.ch_exp[0]), pow2FromExp(n.ch_exp[1]), pow2FromExp(n.ch_exp[2])};
                alignas(32) float bbox_min[3][8], bbox_max[3][8];
                for (int i = 0; i < 8; ++i) {
                    bbox_min[0][i] = bbox_min[1][i] = bbox_min[2][i] = -MAX_DIST;
                    bbox_max[0][i] = bbox_max[1][i] = bbox_max[2][i] = MAX_DIST;
                    if (n.ch_bbox_min[0][i] != 0xff || n.ch_bbox_max[0][i] != 0) {
                        bbox_min[0][i] = n.bbox_min[0] + n.ch_bbox_min[0][i] * step[0];
                        bbox_min[1][i] = n.bbox_min[1] + n.ch_bbox_min[1][i] * step[1];
                        bbox_min[2][i] = n.bbox_min[2] + n.ch_bbox_min[2][i] * step[2];

                        bbox_max[0][i] = n.bbox_min[0] + n.ch_bbox_max[0][i] * step[0];
                        bbox_max[1][i] = n.bbox_min[1] + n.ch_bbox_max[1][i] * step[1];
                        bbox_max[2][i] = n.bbox_min[2] + n.ch_bbox_max[2][i] * step[2];
                    }
                }

                long mask = bbox_test_oct<S>(_p, bbox_min, bbox_max);
                if (mask == 0) {
                    continue;
                }
                alignas(32) float importance[8];
                // plane point is surf.P (the pick CDF point); unweighted basis - see REF EvalTri note
                calc_lnode_importance<SS>(n, bbox_min, bbox_max, _p, importance);

                float total_importance = 0.0f;
                UNROLLED_FOR(j, 8, { total_importance += importance[j]; })
                if (total_importance == 0.0f) {
                    continue;
                }
                uint8_t q[8] = {};
                for (uint32_t hm = uint32_t(mask); hm != 0;) {
                    const long i = GetFirstBit(hm);
                    hm &= ~(1u << i);
                    if (importance[i] == 0.0f) {
                        mask &= ~(1u << i);
                    } else {
                        q[i] = light_factor_q(importance[i] / total_importance);
                    }
                }
                if (mask == 0) {
                    continue;
                }

                const uint32_t imask = cwbvh_internal_mask(n);
                // drain the contained leaf lights right away
                for (uint32_t lm = uint32_t(mask) & ~imask; lm != 0;) {
                    const long i = GetFirstBit(lm);
                    lm &= ~(1u << i);
                    const uint32_t meta = (n.meta4[i >> 2] >> (8 * (i & 3))) & 0xFFu;
                    const int light_index = int(leaf_lights[n.prim_base + (meta & 0x3Fu)] & PRIM_INDEX_BITS);
                    const light_t &l = lights[light_index];
                    if (l.type == LIGHT_TYPE_TRI && l.tri.tri_index == tri_index[ri]) {
                        // needed triangle found
                        ret.set(ri, light_factor_recip(L + q[i]));
                        found = true;
                        break;
                    }
                }
                if (found) {
                    break;
                }
                const uint32_t internal_hits = uint32_t(mask) & imask;
                if (internal_hits == 0) {
                    continue;
                }
                const long k = GetFirstBit(internal_hits);
                const uint32_t rest = internal_hits & ~(1u << k);
                if (rest != 0) {
                    st.push(light_cwbvh_stack_entry_t{cwbvh_child_base(n),
                                                      (rest << 8) | imask | (L << 16),
                                                      {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]}});
                }
                L += q[k];
                node_ref = cwbvh_internal_child(n, k);
                goto TRAVERSE;
            }
        }
    }

    return ret;
}

template <int S>
void Ray::NS::Evaluate_EnvColor(const ray_data_t<S> &ray, const ivec<S> &mask, const environment_t &env,
                                const Cpu::TexStorageRGBA &tex_storage, const fvec<S> &pdf_factor,
                                const fvec<S> rand[2], fvec<S> env_col[4]) {
    const uint32_t env_map = env.env_map;
    const float env_map_rotation = env.env_map_rotation;
    const ivec<S> env_map_mask = is_indirect(ray.depth);

    if ((mask & env_map_mask).not_all_zeros()) {
        UNROLLED_FOR(i, 3, { env_col[i] = 1.0f; })
        if (env_map != 0xffffffff) {
            SampleLatlong_RGBE(tex_storage, env_map, ray.d, env_map_rotation, rand, (mask & env_map_mask), env_col);
        }
#if USE_NEE
        const ivec<S> mis_mask =
            ivec<S>((env.light_index != 0xffffffff) ? -1 : 0) & simd_cast(pdf_factor >= 0.0f) & env_map_mask;
        if (mis_mask.not_all_zeros()) {
            if (env.qtree_levels) {
                const auto *qtree_mips = reinterpret_cast<const fvec4 *const *>(env.qtree_mips);

                const fvec<S> light_pdf =
                    Evaluate_EnvQTree(env_map_rotation, qtree_mips, env.qtree_levels, ray.d) / pdf_factor;
                const fvec<S> bsdf_pdf = ray.pdf;

                const fvec<S> mis_weight = power_heuristic(bsdf_pdf, light_pdf);
                UNROLLED_FOR(i, 3, { where(mis_mask, env_col[i]) *= mis_weight; })
            } else {
                const fvec<S> light_pdf = 0.5f / (PI * pdf_factor);
                const fvec<S> bsdf_pdf = ray.pdf;

                const fvec<S> mis_weight = power_heuristic(bsdf_pdf, light_pdf);
                UNROLLED_FOR(i, 3, { where(mis_mask, env_col[i]) *= mis_weight; })
            }
        }
#endif
    }
    UNROLLED_FOR(i, 3, { where(env_map_mask, env_col[i]) *= env.env_col[i]; })

    const uint32_t back_map = env.back_map;
    const float back_map_rotation = env.back_map_rotation;
    const ivec<S> back_map_mask = ~env_map_mask;

    if (back_map != 0xffffffff && (mask & back_map_mask).not_all_zeros()) {
        fvec<S> back_col[3] = {};
        SampleLatlong_RGBE(tex_storage, back_map, ray.d, back_map_rotation, rand, (mask & back_map_mask), back_col);
        UNROLLED_FOR(i, 3, { where(back_map_mask, env_col[i]) = back_col[i]; })
    }
    UNROLLED_FOR(i, 3, { where(back_map_mask, env_col[i]) *= env.back_col[i]; })
}

template <int S>
void Ray::NS::Evaluate_LightColor(const fvec<S> P[3], const ray_data_t<S> &ray, const ivec<S> &_mask,
                                  const hit_data_t<S> &inter, const environment_t &env, Span<const light_t> lights,
                                  const uint32_t lights_count, const Cpu::TexStorageRGBA &tex_storage,
                                  const fvec<S> rand[2], fvec<S> light_col[3]) {
#if USE_HIERARCHICAL_NEE
    // inter.u == 0 on no-pick lanes: predicated denom keeps pdf_factor finite, IEEE inf would poison cos_theta*pdf
    // (0*inf)
    const fvec<S> pdf_factor = 1.0f / select(inter.u > 0.0f, inter.u, fvec<S>{FLT_EPS});
#else
    const float pdf_factor = float(lights_count);
#endif

    ivec<S> ray_queue[S];
    ray_queue[0] = _mask;

    int index = 0, num = 1;
    while (index != num) {
        const int mask = ray_queue[index].movemask();
        const uint32_t first_li = inter.obj_index[GetFirstBit(mask)];

        const ivec<S> same_li = (inter.obj_index == first_li);
        const ivec<S> diff_li = and_not(same_li, ray_queue[index]);

        if (diff_li.not_all_zeros()) {
            ray_queue[index] &= same_li;
            ray_queue[num++] = diff_li;
        }

        const light_t &l = lights[-int(first_li) - 1];

        fvec<S> lcol[3] = {l.col[0], l.col[1], l.col[2]};
        if (l.sky_portal) {
            UNROLLED_FOR(i, 3, { lcol[i] *= env.env_col[i]; })
            if (env.env_map != 0xffffffff) {
                fvec<S> tex_col[3];
                SampleLatlong_RGBE(tex_storage, env.env_map, ray.d, env.env_map_rotation, rand, ray_queue[index],
                                   tex_col);
                UNROLLED_FOR(i, 3, { lcol[i] *= tex_col[i]; })
            }
        }

        if (l.type == LIGHT_TYPE_SPHERE) {
            const float *light_pos = l.sph.pos;
            fvec<S> disk_normal[3] = {light_pos[0] - ray.o[0], light_pos[1] - ray.o[1], light_pos[2] - ray.o[2]};
            const fvec<S> d = normalize(disk_normal);
            const ivec<S> temp_mask = simd_cast(d > l.sph.radius);

            const fvec<S> temp = safe_sqrt(d * d - l.sph.radius * l.sph.radius);
            const fvec<S> disk_radius = (temp * l.sph.radius) / d;
            const fvec<S> disk_dist = (l.sph.radius > 0.0f) ? ((temp * disk_radius) / l.sph.radius) : d;

            const fvec<S> sampled_area = PI * disk_radius * disk_radius;
            const fvec<S> cos_theta = dot3(ray.d, disk_normal);

            // signed-eps clamp verbatim: cos_theta < 0 is a real backfacing hit, max() would zero mis_weight
            const fvec<S> pdf_den = sampled_area * cos_theta * pdf_factor;
            const fvec<S> light_pdf =
                (disk_dist * disk_dist) / select(pdf_den != 0.0f, pdf_den, copysign(fvec<S>{FLT_EPS}, pdf_den));
            const fvec<S> bsdf_pdf = ray.pdf;

            const fvec<S> mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            UNROLLED_FOR(i, 3, { where(temp_mask, lcol[i]) *= mis_weight; })

            if (l.sph.spot > 0.0f && l.sph.blend > 0.0f) {
                const fvec<S> _dot = -(ray.d[0] * l.sph.dir[0] + ray.d[1] * l.sph.dir[1] + ray.d[2] * l.sph.dir[2]);
                assert((ray_queue[index] & simd_cast(_dot <= 0.0f)).all_zeros());

                fvec<S> _angle = 0.0f;
                UNROLLED_FOR_S(i, S, {
                    if (ray_queue[index].template get<i>()) {
                        _angle.template set<i>(acosf(_dot.template get<i>()));
                    }
                })
                assert((ray_queue[index] & simd_cast(_angle > l.sph.spot)).all_zeros());
                if (l.sph.blend > 0.0f) {
                    const fvec<S> spot_weight = saturate((l.sph.spot - _angle) / l.sph.blend);
                    UNROLLED_FOR(i, 3, { lcol[i] *= spot_weight; })
                }
            }
        } else if (l.type == LIGHT_TYPE_DIR) {
            const float radius = l.dir.tan_angle;
            const float light_area = PI * radius * radius;

            const fvec<S> cos_theta = dot3(ray.d, l.dir.dir);

            // signed-eps clamp is load-bearing here: at exact cos_theta == 0 the old guard's +-8.5e6 pdf
            // yields mis_weight ~ bsdf^2/7.2e13 (a real sun contribution); plain inf would zero it
            const fvec<S> pdf_den = light_area * cos_theta * pdf_factor;
            const fvec<S> light_pdf =
                fvec<S>{1.0f} / select(pdf_den != 0.0f, pdf_den, copysign(fvec<S>{FLT_EPS}, pdf_den));
            const fvec<S> bsdf_pdf = ray.pdf;

            const fvec<S> mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            UNROLLED_FOR(i, 3, { lcol[i] *= mis_weight; })
        } else if (l.type == LIGHT_TYPE_RECT) {
            float light_fwd[3];
            cross(l.rect.u, l.rect.v, light_fwd);
            normalize(light_fwd);

            if (l.rect.spread_normalization > 0.0f) {
                const fvec<S> att =
                    spread_attenuation(ray.d, light_fwd, l.rect.tan_half_spread, l.rect.spread_normalization);
                UNROLLED_FOR(i, 3, { lcol[i] *= att; })
            }

            const fvec<S> cos_theta = dot3(ray.d, light_fwd);

            spread_shape_t<S> sh;
            spread_clamp_rect<S>(ray.o, l, sh);

            fvec<S> light_pdf = 0.0f;
#if USE_SPHERICAL_AREA_LIGHT_SAMPLING
            light_pdf = SampleSphericalRectangle<S>(ray.o, sh.pos, sh.u, sh.v, nullptr, nullptr) / pdf_factor;
#endif
            const fvec<S> pdf_den = sh.area * cos_theta * pdf_factor;
            where(light_pdf == 0.0f, light_pdf) =
                (inter.t * inter.t) / select(pdf_den != 0.0f, pdf_den, copysign(fvec<S>{FLT_EPS}, pdf_den));
            where(~sh.ok, light_pdf) = 0.0f;
            const fvec<S> bsdf_pdf = ray.pdf;

            const fvec<S> mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            UNROLLED_FOR(i, 3, { lcol[i] *= mis_weight; })
        } else if (l.type == LIGHT_TYPE_DISK) {
            float light_fwd[3];
            cross(l.disk.u, l.disk.v, light_fwd);
            normalize(light_fwd);

            if (l.disk.spread_normalization > 0.0f) {
                const fvec<S> att =
                    spread_attenuation(ray.d, light_fwd, l.disk.tan_half_spread, l.disk.spread_normalization);
                UNROLLED_FOR(i, 3, { lcol[i] *= att; })
            }

            const fvec<S> cos_theta = dot3(ray.d, light_fwd);

            spread_shape_t<S> sh;
            spread_clamp_disk<S>(ray.o, l, sh);

            const fvec<S> pdf_den = sh.area * cos_theta * pdf_factor;
            fvec<S> light_pdf =
                (inter.t * inter.t) / select(pdf_den != 0.0f, pdf_den, copysign(fvec<S>{FLT_EPS}, pdf_den));
            where(~sh.ok, light_pdf) = 0.0f;
            const fvec<S> bsdf_pdf = ray.pdf;

            const fvec<S> mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            UNROLLED_FOR(i, 3, { lcol[i] *= mis_weight; })
        } else if (l.type == LIGHT_TYPE_LINE) {
            const float *light_pos = l.line.pos;
            const float *light_dir = l.line.v;
            const float light_area = 0.5f * l.line.area;

            fvec<S> hit_pos[3], to_hit[3];
            UNROLLED_FOR(i, 3, {
                hit_pos[i] = ray.o[i] + inter.t * ray.d[i];
                to_hit[i] = hit_pos[i] - light_pos[i];
            })
            const fvec<S> proj = dot3(to_hit, light_dir);
            fvec<S> normal[3] = {to_hit[0] - proj * light_dir[0], to_hit[1] - proj * light_dir[1],
                                 to_hit[2] - proj * light_dir[2]};
            safe_normalize(normal);

            const fvec<S> cos_theta = -dot3(ray.d, normal);

            const fvec<S> pdf_den = light_area * cos_theta * pdf_factor;
            const fvec<S> light_pdf =
                (inter.t * inter.t) / select(pdf_den != 0.0f, pdf_den, copysign(fvec<S>{FLT_EPS}, pdf_den));
            const fvec<S> bsdf_pdf = ray.pdf;

            const fvec<S> mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            UNROLLED_FOR(i, 3, { lcol[i] *= mis_weight; })
        }

        where(ray_queue[index], light_col[0]) = lcol[0];
        where(ray_queue[index], light_col[1]) = lcol[1];
        where(ray_queue[index], light_col[2]) = lcol[2];

        ++index;
    }
};

template <int S>
Ray::NS::ivec<S> Ray::NS::Evaluate_DiffuseNode(const light_sample_t<S> &ls, const ray_data_t<S> &ray,
                                               const ivec<S> &mask, const surface_t<S> &surf,
                                               const fvec<S> base_color[3], const fvec<S> &roughness,
                                               const ivec<S> &mis_mask, fvec<S> out_col[3], shadow_ray_t<S> &sh_r) {
    const fvec<S> nI[3] = {-ray.d[0], -ray.d[1], -ray.d[2]};

    fvec<S> diff_col[4];
    Evaluate_OrenDiffuse_BSDF(nI, surf.N, ls.L, roughness, base_color, diff_col);
    const fvec<S> &bsdf_pdf = diff_col[3];

    const fvec<S> mis_weight =
        select(mis_mask & simd_cast(ls.area > 0.0f), power_heuristic(ls.pdf, bsdf_pdf), fvec<S>{1.0f});

    fvec<S> P_biased[3];
    offset_ray(surf.P, surf.plane_N, P_biased);

    UNROLLED_FOR(i, 3, { where(mask, sh_r.o[i]) = P_biased[i]; })
    UNROLLED_FOR(i, 3, {
        const fvec<S> temp = ls.col[i] * diff_col[i] * (mis_weight / max(ls.pdf, FLT_EPS));
        where(mask, sh_r.c[i]) = temp;
        where(mask & ~ls.cast_shadow, out_col[i]) += temp;
    })

    return (mask & ls.cast_shadow);
}

template <int S>
void Ray::NS::Sample_DiffuseNode(const ray_data_t<S> &ray, const ivec<S> &mask, const surface_t<S> &surf,
                                 const fvec<S> base_color[3], const fvec<S> &roughness, const fvec<S> &rand_u,
                                 const fvec<S> &rand_v, ray_data_t<S> &new_ray) {
    fvec<S> V[3], F[4];
    Sample_OrenDiffuse_BSDF(surf.T, surf.B, surf.N, ray.d, roughness, base_color, rand_u, rand_v, V, F);

    where(mask, new_ray.depth) = pack_ray_type(RAY_TYPE_DIFFUSE);
    where(mask, new_ray.depth) |=
        mask_ray_depth(ray.depth) + pack_depth(ivec<S>{1}, ivec<S>{0}, ivec<S>{0}, ivec<S>{0});

    fvec<S> P_biased[3];
    offset_ray(surf.P, surf.plane_N, P_biased);

    UNROLLED_FOR(i, 3, {
        where(mask, new_ray.o[i]) = P_biased[i];
        where(mask, new_ray.d[i]) = V[i];
        where(mask, new_ray.c[i]) = F[i] / F[3];
    })
    where(mask, new_ray.pdf) = F[3];
    where(mask, new_ray.cone_spread) += MAX_CONE_SPREAD_INCREMENT;
}

template <int S>
Ray::NS::ivec<S> Ray::NS::Evaluate_GlossyNode(const light_sample_t<S> &ls, const ray_data_t<S> &ray, ivec<S> mask,
                                              const surface_t<S> &surf, const fvec<S> base_color[3],
                                              const fvec<S> &roughness, const fvec<S> &regularize_alpha,
                                              const ivec<S> &mis_mask, fvec<S> out_col[3], shadow_ray_t<S> &sh_r) {
    const fvec<S> nI[3] = {-ray.d[0], -ray.d[1], -ray.d[2]};
    fvec<S> H[3] = {ls.L[0] - ray.d[0], ls.L[1] - ray.d[1], ls.L[2] - ray.d[2]};
    safe_normalize(H);

    fvec<S> view_dir_ts[3], light_dir_ts[3], sampled_normal_ts[3];
    tangent_from_world(surf.T, surf.B, surf.N, nI, view_dir_ts);
    tangent_from_world(surf.T, surf.B, surf.N, ls.L, light_dir_ts);
    tangent_from_world(surf.T, surf.B, surf.N, H, sampled_normal_ts);

    const std::array<fvec<S>, 2> alpha = calc_alpha(roughness, fvec<S>{0.0f}, regularize_alpha);
    mask &= simd_cast(alpha[0] * alpha[1] >= 1e-7f);

    fvec<S> spec_col[4];
    Evaluate_GGXSpecular_BSDF(view_dir_ts, sampled_normal_ts, light_dir_ts, alpha.data(), fvec<S>{1.0f}, fvec<S>{0.0f},
                              base_color, base_color, fvec<S>{0.0f} /* metallic */, base_color, base_color, spec_col);
    const fvec<S> &bsdf_pdf = spec_col[3];

    const fvec<S> mis_weight =
        select(mis_mask & simd_cast(ls.area > 0.0f), power_heuristic(ls.pdf, bsdf_pdf), fvec<S>{1.0f});

    fvec<S> P_biased[3];
    offset_ray(surf.P, surf.plane_N, P_biased);

    UNROLLED_FOR(i, 3, { where(mask, sh_r.o[i]) = P_biased[i]; })
    UNROLLED_FOR(i, 3, {
        const fvec<S> temp = ls.col[i] * spec_col[i] * (mis_weight / max(ls.pdf, FLT_EPS));
        where(mask, sh_r.c[i]) = temp;
        where(mask & ~ls.cast_shadow, out_col[i]) += temp;
    })

    return (mask & ls.cast_shadow);
}

template <int S>
void Ray::NS::Sample_GlossyNode(const ray_data_t<S> &ray, const ivec<S> &mask, const surface_t<S> &surf,
                                const fvec<S> base_color[3], const fvec<S> &roughness, const fvec<S> &regularize_alpha,
                                const fvec<S> rand[2], ray_data_t<S> &new_ray) {
    const std::array<fvec<S>, 2> alpha = calc_alpha(roughness, fvec<S>{0.0f}, regularize_alpha);

    fvec<S> V[3], F[4];
    Sample_GGXSpecular_BSDF(surf.T, surf.B, surf.N, ray.d, alpha.data(), fvec<S>{1.0f}, fvec<S>{0.0f}, base_color,
                            base_color, rand, fvec<S>{0.0f} /* metallic */, base_color, base_color, V, F);

    where(mask, new_ray.depth) = pack_ray_type(RAY_TYPE_SPECULAR);
    where(mask, new_ray.depth) |=
        mask_ray_depth(ray.depth) + pack_depth(ivec<S>{0}, ivec<S>{1}, ivec<S>{0}, ivec<S>{0});

    fvec<S> P_biased[3];
    offset_ray(surf.P, surf.plane_N, P_biased);

    UNROLLED_FOR(i, 3, {
        where(mask, new_ray.o[i]) = P_biased[i];
        where(mask, new_ray.d[i]) = V[i];
        where(mask, new_ray.c[i]) = F[i] * (1.0f / max(F[3], FLT_EPS));
    })
    where(mask, new_ray.pdf) = F[3];
    where(mask, new_ray.cone_spread) += MAX_CONE_SPREAD_INCREMENT * min(alpha[0], alpha[1]);
}

template <int S>
Ray::NS::ivec<S> Ray::NS::Evaluate_RefractiveNode(const light_sample_t<S> &ls, const ray_data_t<S> &ray,
                                                  const ivec<S> &mask, const surface_t<S> &surf,
                                                  const fvec<S> base_color[3], const fvec<S> &roughness,
                                                  const fvec<S> &regularize_alpha, const fvec<S> &eta,
                                                  const ivec<S> &mis_mask, fvec<S> out_col[3], shadow_ray_t<S> &sh_r) {
    const fvec<S> nI[3] = {-ray.d[0], -ray.d[1], -ray.d[2]};
    fvec<S> H[3] = {ls.L[0] - ray.d[0] * eta, ls.L[1] - ray.d[1] * eta, ls.L[2] - ray.d[2] * eta};
    safe_normalize(H);

    fvec<S> view_dir_ts[3], light_dir_ts[3], sampled_normal_ts[3];
    tangent_from_world(surf.T, surf.B, surf.N, nI, view_dir_ts);
    tangent_from_world(surf.T, surf.B, surf.N, ls.L, light_dir_ts);
    tangent_from_world(surf.T, surf.B, surf.N, H, sampled_normal_ts);

    fvec<S> refr_col[4];
    const std::array<fvec<S>, 2> alpha = calc_alpha(roughness, fvec<S>{0.0f}, regularize_alpha);
    Evaluate_GGXRefraction_BSDF(view_dir_ts, sampled_normal_ts, light_dir_ts, alpha.data(), fvec<S>{eta}, base_color,
                                false /* fresnel */, false /* preserve_energy */, refr_col);
    const fvec<S> &bsdf_pdf = refr_col[3];

    const fvec<S> mis_weight =
        select(mis_mask & simd_cast(ls.area > 0.0f), power_heuristic(ls.pdf, bsdf_pdf), fvec<S>{1.0f});

    fvec<S> P_biased[3];
    const fvec<S> _plane_N[3] = {-surf.plane_N[0], -surf.plane_N[1], -surf.plane_N[2]};
    offset_ray(surf.P, _plane_N, P_biased);

    UNROLLED_FOR(i, 3, { where(mask, sh_r.o[i]) = P_biased[i]; })
    UNROLLED_FOR(i, 3, {
        const fvec<S> temp = ls.col[i] * refr_col[i] * (mis_weight / max(ls.pdf, FLT_EPS));
        where(mask, sh_r.c[i]) = temp;
        where(mask & ~ls.cast_shadow, out_col[i]) += temp;
    })

    return (mask & ls.cast_shadow);
}

template <int S>
void Ray::NS::Sample_RefractiveNode(const ray_data_t<S> &ray, const ivec<S> &mask, const surface_t<S> &surf,
                                    const fvec<S> base_color[3], const fvec<S> &roughness,
                                    const fvec<S> &regularize_alpha, const ivec<S> &is_backfacing,
                                    const fvec<S> &int_ior, const fvec<S> &ext_ior, const fvec<S> rand[2],
                                    ray_data_t<S> &new_ray) {
    const fvec<S> eta = select(is_backfacing, (int_ior / ext_ior), (ext_ior / int_ior));

    fvec<S> V[4], F[4];
    const std::array<fvec<S>, 2> alpha = calc_alpha(roughness, fvec<S>{0.0f}, regularize_alpha);
    Sample_GGXRefraction_BSDF(surf.T, surf.B, surf.N, ray.d, alpha.data(), eta, base_color, rand, false /* fresnel */,
                              false /* preserve_energy */, V, F);

    where(mask, new_ray.depth) = pack_ray_type(RAY_TYPE_REFR);
    where(mask, new_ray.depth) |=
        mask_ray_depth(ray.depth) + pack_depth(ivec<S>{0}, ivec<S>{0}, ivec<S>{1}, ivec<S>{0});

    fvec<S> P_biased[3];
    const fvec<S> _plane_N[3] = {-surf.plane_N[0], -surf.plane_N[1], -surf.plane_N[2]};
    offset_ray(surf.P, _plane_N, P_biased);

    UNROLLED_FOR(i, 3, {
        where(mask, new_ray.o[i]) = P_biased[i];
        where(mask, new_ray.d[i]) = V[i];
        where(mask, new_ray.c[i]) = F[i] * (1.0f / max(F[3], FLT_EPS));
    })

    pop_ior_stack(is_backfacing & mask, new_ray.ior);
    push_ior_stack(~is_backfacing & mask, new_ray.ior, int_ior);

    where(mask, new_ray.pdf) = F[3];
    where(mask, new_ray.cone_spread) += MAX_CONE_SPREAD_INCREMENT * min(alpha[0], alpha[1]);
}

template <int S>
Ray::NS::ivec<S> Ray::NS::Evaluate_PrincipledNode(const light_sample_t<S> &ls, const ray_data_t<S> &ray,
                                                  const ivec<S> &mask, const surface_t<S> &surf,
                                                  const lobe_weights_t<S> &lobe_weights, const diff_params_t<S> &diff,
                                                  const spec_params_t<S> &spec, const coat_params_t<S> &coat,
                                                  const transmission_params_t<S> &trans, const fvec<S> &metallic,
                                                  const float transmission, const fvec<S> &N_dot_L,
                                                  const ivec<S> &mis_mask, const fvec<S> &regularize_alpha,
                                                  fvec<S> out_col[3], shadow_ray_t<S> &sh_r) {
    const fvec<S> nI[3] = {-ray.d[0], -ray.d[1], -ray.d[2]};

    const ivec<S> _is_backfacing = simd_cast(N_dot_L < 0.0f);
    const ivec<S> _is_frontfacing = simd_cast(N_dot_L > 0.0f);

    fvec<S> lcol[3] = {0.0f, 0.0f, 0.0f};
    fvec<S> bsdf_pdf = 0.0f;

    fvec<S> H[3];
    UNROLLED_FOR(i, 3, { H[i] = select(_is_frontfacing, ls.L[i] - ray.d[i], ls.L[i] - ray.d[i] * trans.eta); })
    safe_normalize(H);

    const fvec<S> spec_col_90[3] = {1.0f, 1.0f, 1.0f};

    fvec<S> view_dir_ts[3], light_dir_ts[3], sampled_normal_ts[3];
    tangent_from_world(surf.T, surf.B, surf.N, nI, view_dir_ts);
    tangent_from_world(surf.T, surf.B, surf.N, ls.L, light_dir_ts);
    tangent_from_world(surf.T, surf.B, surf.N, H, sampled_normal_ts);

    const ivec<S> eval_diff_lobe =
        simd_cast(lobe_weights.diffuse > 0.0f) & ((ls.ray_flags & RAY_TYPE_DIFFUSE_BIT) != 0) & _is_frontfacing & mask;
    if (eval_diff_lobe.not_all_zeros()) {
        fvec<S> diff_col[4];
        Evaluate_OrenDiffuse_BSDF(nI, surf.N, ls.L, diff.roughness, diff.base_color, diff_col);

        where(eval_diff_lobe, bsdf_pdf) += lobe_weights.diffuse * diff_col[3];

        // spec.F0 is clamped <= 0.9999 => 1-F0 >= 1e-4 (REF twin plain)
        const fvec<S> FH_sampled =
            (fresnel_dielectric_cos(dot3(view_dir_ts, sampled_normal_ts), spec.fresnel_ior) - spec.F0) /
            (1.0f - spec.F0);
        UNROLLED_FOR(i, 3, {
            const fvec<S> spec_col_sampled = mix(spec.tmp_col[i], fvec<S>{1.0f}, FH_sampled);
            const fvec<S> diff_spec_atten_sampled = clamp(1.0f - spec_col_sampled, fvec<S>{0.0f}, fvec<S>{1.0f});
            diff_col[i] *= (1.0f - metallic) * (1.0f - transmission) * diff_spec_atten_sampled;
            where(eval_diff_lobe, lcol[i]) += (ls.col[i] * diff_col[i]) / max(ls.pdf, FLT_EPS);
        })
    }

    const ivec<S> eval_sheen_lobe =
        simd_cast(lobe_weights.sheen > 0.0f) & ((ls.ray_flags & RAY_TYPE_DIFFUSE_BIT) != 0) & _is_frontfacing & mask;
    if (eval_sheen_lobe.not_all_zeros()) {
        fvec<S> sheen_col[4];
        Evaluate_PrincipledSheen_BSDF(nI, surf.N, ls.L, diff.sheen_roughness, sheen_col);

        where(eval_sheen_lobe, bsdf_pdf) += lobe_weights.sheen * sheen_col[3];
        UNROLLED_FOR(i, 3, {
            sheen_col[i] *= diff.sheen_color[i];
            where(eval_sheen_lobe, lcol[i]) += (ls.col[i] * sheen_col[i]) / max(ls.pdf, FLT_EPS);
        })
    }

    const std::array<fvec<S>, 2> spec_alpha = calc_alpha(spec.roughness, spec.anisotropy, regularize_alpha);
    const ivec<S> eval_spec_lobe = simd_cast(lobe_weights.specular > 0.0f) &
                                   ((ls.ray_flags & RAY_TYPE_SPECULAR_BIT) != 0) &
                                   simd_cast(spec_alpha[0] * spec_alpha[1] >= 1e-7f) & _is_frontfacing & mask;
    if (eval_spec_lobe.not_all_zeros()) {
        fvec<S> spec_col[4], _alpha[2] = {max(spec_alpha[0], 1e-7f), max(spec_alpha[1], 1e-7f)};
        Evaluate_GGXSpecular_BSDF(view_dir_ts, sampled_normal_ts, light_dir_ts, _alpha, spec.fresnel_ior, spec.F0,
                                  spec.tmp_col, spec_col_90, spec.metallic, spec.metal_f0, spec.metal_f82_b, spec_col);

        where(eval_spec_lobe, bsdf_pdf) += lobe_weights.specular * spec_col[3];

        UNROLLED_FOR(i, 3, { where(eval_spec_lobe, lcol[i]) += (ls.col[i] * spec_col[i]) / max(ls.pdf, FLT_EPS); })
    }

    const std::array<fvec<S>, 2> coat_alpha = calc_alpha(coat.roughness, fvec<S>{0.0f}, regularize_alpha);
    const ivec<S> eval_coat_lobe = simd_cast(lobe_weights.clearcoat > 0.0f) &
                                   ((ls.ray_flags & RAY_TYPE_SPECULAR_BIT) != 0) &
                                   simd_cast(coat_alpha[0] * coat_alpha[1] >= 1e-7f) & _is_frontfacing & mask;
    if (eval_coat_lobe.not_all_zeros()) {
        fvec<S> clearcoat_col[4];
        Evaluate_PrincipledClearcoat_BSDF(view_dir_ts, sampled_normal_ts, light_dir_ts, coat_alpha[0], coat.ior,
                                          coat.F0, clearcoat_col);

        where(eval_coat_lobe, bsdf_pdf) += lobe_weights.clearcoat * clearcoat_col[3];

        UNROLLED_FOR(i, 3, {
            where(eval_coat_lobe, lcol[i]) += (coat.weight * ls.col[i] * clearcoat_col[i]) / max(ls.pdf, FLT_EPS);
        })
    }

    const ivec<S> refraction_active = simd_cast(lobe_weights.refraction > 0.0f) & mask;
    if (refraction_active.not_all_zeros()) {
        const std::array<fvec<S>, 2> refr_spec_alpha = calc_alpha(spec.roughness, fvec<S>{0.0f}, regularize_alpha);
        const fvec<S> trans_fresnel = fresnel_dielectric_cos(dot3(view_dir_ts, sampled_normal_ts), 1.0f / trans.eta);

        const ivec<S> eval_refr_spec_lobe =
            simd_cast(lobe_weights.refraction > 0.0f) & ((ls.ray_flags & RAY_TYPE_SPECULAR_BIT) != 0) &
            simd_cast(refr_spec_alpha[0] * refr_spec_alpha[1] >= 1e-7f) & _is_frontfacing & mask;
        if (eval_refr_spec_lobe.not_all_zeros()) {
            const fvec<S> refr_eta = 1.0f / trans.eta;
            fvec<S> spec_col[4];
            Evaluate_GGXRefractionSpecular_BSDF(view_dir_ts, sampled_normal_ts, light_dir_ts, refr_spec_alpha.data(),
                                                refr_eta, F0_from_IOR(refr_eta), spec_col_90, spec_col_90, spec_col);
            where(eval_refr_spec_lobe, bsdf_pdf) += lobe_weights.refraction * trans_fresnel * spec_col[3];

            UNROLLED_FOR(i, 3,
                         { where(eval_refr_spec_lobe, lcol[i]) += (ls.col[i] * spec_col[i]) / max(ls.pdf, FLT_EPS); })
        }

        const ivec<S> eval_refr_trans_lobe =
            simd_cast(lobe_weights.refraction > 0.0f) & ((ls.ray_flags & RAY_TYPE_REFR_BIT) != 0) &
            simd_cast(refr_spec_alpha[0] * refr_spec_alpha[1] >= 1e-7f) & _is_backfacing & mask;
        if (eval_refr_trans_lobe.not_all_zeros()) {
            const fvec<S> refr_base_col[3] = {sqrt(diff.base_color[0]), sqrt(diff.base_color[1]),
                                              sqrt(diff.base_color[2])};
            fvec<S> refr_col[4];
            Evaluate_GGXRefraction_BSDF(view_dir_ts, sampled_normal_ts, light_dir_ts, refr_spec_alpha.data(), trans.eta,
                                        refr_base_col, true /* fresnel */, true /* preserve_energy */, refr_col);
            where(eval_refr_trans_lobe, bsdf_pdf) += lobe_weights.refraction * (1.0f - trans_fresnel) * refr_col[3];

            UNROLLED_FOR(i, 3,
                         { where(eval_refr_trans_lobe, lcol[i]) += (ls.col[i] * refr_col[i]) / max(ls.pdf, FLT_EPS); })
        }
    }

    const fvec<S> mis_weight =
        select(mis_mask & simd_cast(ls.area > 0.0f), power_heuristic(ls.pdf, bsdf_pdf), fvec<S>{1.0f});
    UNROLLED_FOR(i, 3, { where(mask, lcol[i]) *= mis_weight; })

    ///
    fvec<S> P_biased[3];
    offset_ray(surf.P, surf.plane_N, P_biased);

    const fvec<S> neg_plane_N[3] = {-surf.plane_N[0], -surf.plane_N[1], -surf.plane_N[2]};
    fvec<S> back_P_biased[3];
    offset_ray(surf.P, neg_plane_N, back_P_biased);

    UNROLLED_FOR(i, 3, {
        where(N_dot_L < 0.0f, P_biased[i]) = back_P_biased[i];
        where(mask, sh_r.o[i]) = P_biased[i];
    })
    UNROLLED_FOR(i, 3, {
        where(mask, sh_r.c[i]) = lcol[i];
        where(mask & ~ls.cast_shadow, out_col[i]) += lcol[i];
    })

    return (mask & ls.cast_shadow);
}

template <int S>
void Ray::NS::Sample_PrincipledNode(const pass_settings_t &ps, const ray_data_t<S> &ray, const ivec<S> &mask,
                                    const surface_t<S> &surf, const lobe_weights_t<S> &lobe_weights,
                                    const diff_params_t<S> &diff, const spec_params_t<S> &spec,
                                    const coat_params_t<S> &coat, const transmission_params_t<S> &trans,
                                    const fvec<S> &metallic, const float transmission, const fvec<S> rand[2],
                                    fvec<S> lobe_rand, const fvec<S> &regularize_alpha, ivec<S> &secondary_mask,
                                    ray_data_t<S> &new_ray) {
    const ivec<S> diff_depth = get_diff_depth(ray.depth), spec_depth = get_spec_depth(ray.depth),
                  refr_depth = get_refr_depth(ray.depth);
    // NOTE: transparency depth is not accounted here
    const ivec<S> total_depth = diff_depth + spec_depth + refr_depth;

    const fvec<S> spec_col_90[3] = {1.0f, 1.0f, 1.0f};

    const ivec<S> sample_diff_lobe = (diff_depth < ps.max_diff_depth) & (total_depth < ps.max_total_depth) &
                                     simd_cast(lobe_rand < lobe_weights.diffuse) & mask;
    if (sample_diff_lobe.not_all_zeros()) {
        fvec<S> V[3], F[4];
        Sample_OrenDiffuse_BSDF(surf.T, surf.B, surf.N, ray.d, diff.roughness, diff.base_color, rand[0], rand[1], V, F);
        F[3] *= lobe_weights.diffuse;

        // attenuate diffuse by the specular layer that sits on top of it
        const fvec<S> nI[3] = {-ray.d[0], -ray.d[1], -ray.d[2]};
        fvec<S> view_dir_ts[3];
        tangent_from_world(surf.T, surf.B, surf.N, nI, view_dir_ts);
        safe_normalize(view_dir_ts);
        const std::array<fvec<S>, 2> spec_alpha = calc_alpha(spec.roughness, spec.anisotropy, regularize_alpha);
        fvec<S> sampled_normal_ts[3] = {0.0f, 0.0f, 1.0f};
        const ivec<S> use_vndf = simd_cast(spec_alpha[0] * spec_alpha[1] >= 1e-7f);
        if (use_vndf.not_all_zeros()) {
            fvec<S> vndf_n[3];
            SampleGGX_VNDF(view_dir_ts, spec_alpha.data(), rand, vndf_n);
            UNROLLED_FOR(i, 3, { where(use_vndf, sampled_normal_ts[i]) = vndf_n[i]; })
        }
        // spec.F0 is clamped <= 0.9999 => 1-F0 >= 1e-4 (REF twin plain)
        const fvec<S> FH_sampled =
            (fresnel_dielectric_cos(dot3(view_dir_ts, sampled_normal_ts), spec.fresnel_ior) - spec.F0) /
            (1.0f - spec.F0);

        UNROLLED_FOR(i, 3, {
            const fvec<S> spec_col_sampled = mix(spec.tmp_col[i], fvec<S>{1.0f}, FH_sampled);
            const fvec<S> diff_spec_atten_sampled = clamp(1.0f - spec_col_sampled, fvec<S>{0.0f}, fvec<S>{1.0f});
            F[i] *= (1.0f - metallic) * (1.0f - transmission) * diff_spec_atten_sampled;
        })

        fvec<S> new_p[3];
        offset_ray(surf.P, surf.plane_N, new_p);

        where(sample_diff_lobe, new_ray.depth) = pack_ray_type(RAY_TYPE_DIFFUSE);
        where(sample_diff_lobe, new_ray.depth) |=
            mask_ray_depth(ray.depth) + pack_depth(ivec<S>{1}, ivec<S>{0}, ivec<S>{0}, ivec<S>{0});

        UNROLLED_FOR(i, 3, {
            where(sample_diff_lobe, new_ray.o[i]) = new_p[i];
            where(sample_diff_lobe, new_ray.d[i]) = V[i];
            where(sample_diff_lobe, new_ray.c[i]) = F[i] / max(F[3], FLT_EPS);
        })
        where(sample_diff_lobe, new_ray.pdf) = F[3];
        where(sample_diff_lobe, new_ray.cone_spread) += MAX_CONE_SPREAD_INCREMENT;

        assert((secondary_mask & sample_diff_lobe).all_zeros());
        secondary_mask |= sample_diff_lobe;
    }

    const ivec<S> sample_sheen_lobe = (diff_depth < ps.max_diff_depth) & (total_depth < ps.max_total_depth) &
                                      simd_cast(lobe_rand >= lobe_weights.diffuse) &
                                      simd_cast(lobe_rand < lobe_weights.diffuse + lobe_weights.sheen) & mask;
    if (sample_sheen_lobe.not_all_zeros()) {
        fvec<S> V[3], F[4];
        Sample_PrincipledSheen_BSDF(surf.N, ray.d, diff.sheen_roughness, rand, V, F);
        F[3] *= lobe_weights.sheen;

        UNROLLED_FOR(i, 3, { F[i] *= diff.sheen_color[i]; })

        fvec<S> new_p[3];
        offset_ray(surf.P, surf.plane_N, new_p);

        where(sample_sheen_lobe, new_ray.depth) = pack_ray_type(RAY_TYPE_DIFFUSE);
        where(sample_sheen_lobe, new_ray.depth) |=
            mask_ray_depth(ray.depth) + pack_depth(ivec<S>{1}, ivec<S>{0}, ivec<S>{0}, ivec<S>{0});

        UNROLLED_FOR(i, 3, {
            where(sample_sheen_lobe, new_ray.o[i]) = new_p[i];
            where(sample_sheen_lobe, new_ray.d[i]) = V[i];
            where(sample_sheen_lobe, new_ray.c[i]) = F[i] / max(F[3], FLT_EPS);
        })
        where(sample_sheen_lobe, new_ray.pdf) = F[3];
        where(sample_sheen_lobe, new_ray.cone_spread) += MAX_CONE_SPREAD_INCREMENT;

        assert((secondary_mask & sample_sheen_lobe).all_zeros());
        secondary_mask |= sample_sheen_lobe;
    }

    const ivec<S> sample_spec_lobe =
        (spec_depth < ps.max_spec_depth) & (total_depth < ps.max_total_depth) &
        simd_cast(lobe_rand >= lobe_weights.diffuse + lobe_weights.sheen) &
        simd_cast(lobe_rand < lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.specular) & mask;
    if (sample_spec_lobe.not_all_zeros()) {
        fvec<S> V[3], F[4];
        const std::array<fvec<S>, 2> alpha = calc_alpha(spec.roughness, spec.anisotropy, regularize_alpha);
        Sample_GGXSpecular_BSDF(surf.T, surf.B, surf.N, ray.d, alpha.data(), spec.fresnel_ior, spec.F0, spec.tmp_col,
                                spec_col_90, rand, spec.metallic, spec.metal_f0, spec.metal_f82_b, V, F);
        F[3] *= lobe_weights.specular;

        fvec<S> new_p[3];
        offset_ray(surf.P, surf.plane_N, new_p);

        where(sample_spec_lobe, new_ray.depth) = pack_ray_type(RAY_TYPE_SPECULAR);
        where(sample_spec_lobe, new_ray.depth) |=
            mask_ray_depth(ray.depth) + pack_depth(ivec<S>{0}, ivec<S>{1}, ivec<S>{0}, ivec<S>{0});

        UNROLLED_FOR(i, 3, {
            where(sample_spec_lobe, new_ray.o[i]) = new_p[i];
            where(sample_spec_lobe, new_ray.d[i]) = V[i];
            where(sample_spec_lobe, new_ray.c[i]) = F[i] / max(F[3], FLT_EPS);
        })
        where(sample_spec_lobe, new_ray.pdf) = F[3];
        where(sample_spec_lobe, new_ray.cone_spread) += MAX_CONE_SPREAD_INCREMENT * min(alpha[0], alpha[1]);

        assert(((sample_spec_lobe & mask) != sample_spec_lobe).all_zeros());
        assert((secondary_mask & sample_spec_lobe).all_zeros());
        secondary_mask |= sample_spec_lobe;
    }

    const ivec<S> sample_coat_lobe =
        (spec_depth < ps.max_spec_depth) & (total_depth < ps.max_total_depth) &
        simd_cast(lobe_rand >= lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.specular) &
        simd_cast(lobe_rand <
                  lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.specular + lobe_weights.clearcoat) &
        mask;
    if (sample_coat_lobe.not_all_zeros()) {
        fvec<S> V[3], F[4];
        const std::array<fvec<S>, 2> alpha = calc_alpha(coat.roughness, fvec<S>{0.0f}, regularize_alpha);
        Sample_PrincipledClearcoat_BSDF(surf.T, surf.B, surf.N, ray.d, alpha[0], coat.ior, coat.F0, rand, V, F);
        F[3] *= lobe_weights.clearcoat;

        fvec<S> new_p[3];
        offset_ray(surf.P, surf.plane_N, new_p);

        where(sample_coat_lobe, new_ray.depth) = pack_ray_type(RAY_TYPE_SPECULAR);
        where(sample_coat_lobe, new_ray.depth) |=
            mask_ray_depth(ray.depth) + pack_depth(ivec<S>{0}, ivec<S>{1}, ivec<S>{0}, ivec<S>{0});

        UNROLLED_FOR(i, 3, {
            where(sample_coat_lobe, new_ray.o[i]) = new_p[i];
            where(sample_coat_lobe, new_ray.d[i]) = V[i];
            where(sample_coat_lobe, new_ray.c[i]) = coat.weight * F[i] * (1.0f / max(F[3], FLT_EPS));
        })
        where(sample_coat_lobe, new_ray.pdf) = F[3];
        where(sample_coat_lobe, new_ray.cone_spread) += MAX_CONE_SPREAD_INCREMENT * min(alpha[0], alpha[1]);

        assert((secondary_mask & sample_coat_lobe).all_zeros());
        secondary_mask |= sample_coat_lobe;
    }

    ivec<S> sample_trans_lobe = simd_cast(lobe_rand >= lobe_weights.diffuse + lobe_weights.sheen +
                                                           lobe_weights.specular + lobe_weights.clearcoat) &
                                (total_depth < ps.max_total_depth) & mask;
    if (sample_trans_lobe.not_all_zeros()) {
        const std::array<fvec<S>, 2> alpha = calc_alpha(spec.roughness, fvec<S>{0.0f}, regularize_alpha);

        const fvec<S> nI[3] = {-ray.d[0], -ray.d[1], -ray.d[2]};
        fvec<S> view_dir_ts[3];
        tangent_from_world(surf.T, surf.B, surf.N, nI, view_dir_ts);
        safe_normalize(view_dir_ts);
        fvec<S> sampled_normal_ts[3] = {0.0f, 0.0f, 1.0f};
        const ivec<S> use_vndf = simd_cast(alpha[0] * alpha[1] >= 1e-7f);
        if (use_vndf.not_all_zeros()) {
            fvec<S> vndf_n[3];
            SampleGGX_VNDF(view_dir_ts, alpha.data(), rand, vndf_n);
            UNROLLED_FOR(i, 3, { where(use_vndf, sampled_normal_ts[i]) = vndf_n[i]; })
        }
        const fvec<S> trans_fresnel = fresnel_dielectric_cos(dot3(view_dir_ts, sampled_normal_ts), 1.0f / trans.eta);

        lobe_rand -= lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.specular + lobe_weights.clearcoat;
        lobe_rand = lobe_rand / max(lobe_weights.refraction, FLT_EPS);

        const ivec<S> spec_branch = simd_cast(lobe_rand < trans_fresnel);
        sample_trans_lobe &=
            ((~spec_branch & (refr_depth < ps.max_refr_depth)) | (spec_branch & (spec_depth < ps.max_spec_depth)));

        fvec<S> F[4] = {}, V[3] = {};

        const ivec<S> sample_trans_spec_lobe = spec_branch & sample_trans_lobe;
        if (sample_trans_spec_lobe.not_all_zeros()) {
            const fvec<S> refr_eta = 1.0f / trans.eta;
            fvec<S> temp_V[3], temp_F[4];
            Sample_GGXRefractionSpecular_BSDF(surf.T, surf.B, surf.N, ray.d, alpha.data(), refr_eta,
                                              F0_from_IOR(refr_eta), spec_col_90, spec_col_90, rand, temp_V, temp_F);
            temp_F[3] *= trans_fresnel;

            fvec<S> new_p[3];
            offset_ray(surf.P, surf.plane_N, new_p);

            where(sample_trans_spec_lobe, new_ray.depth) = pack_ray_type(RAY_TYPE_SPECULAR);
            where(sample_trans_spec_lobe, new_ray.depth) |=
                mask_ray_depth(ray.depth) + pack_depth(ivec<S>{0}, ivec<S>{1}, ivec<S>{0}, ivec<S>{0});

            UNROLLED_FOR(i, 4, { where(sample_trans_spec_lobe, F[i]) = temp_F[i]; })
            UNROLLED_FOR(i, 3, {
                where(sample_trans_spec_lobe, V[i]) = temp_V[i];
                where(sample_trans_spec_lobe, new_ray.o[i]) = new_p[i];
            })
            where(sample_trans_spec_lobe, new_ray.cone_spread) += MAX_CONE_SPREAD_INCREMENT * min(alpha[0], alpha[1]);
        }

        const ivec<S> sample_trans_refr_lobe = ~sample_trans_spec_lobe & sample_trans_lobe;
        if (sample_trans_refr_lobe.not_all_zeros()) {
            const fvec<S> refr_base_col[3] = {sqrt(diff.base_color[0]), sqrt(diff.base_color[1]),
                                              sqrt(diff.base_color[2])};
            fvec<S> temp_F[4], temp_V[4];
            Sample_GGXRefraction_BSDF(surf.T, surf.B, surf.N, ray.d, alpha.data(), trans.eta, refr_base_col, rand,
                                      true /* fresnel */, true /* preserve_energy */, temp_V, temp_F);
            temp_F[3] *= (1.0f - trans_fresnel);

            const fvec<S> _plane_N[3] = {-surf.plane_N[0], -surf.plane_N[1], -surf.plane_N[2]};
            fvec<S> new_p[3];
            offset_ray(surf.P, _plane_N, new_p);

            where(sample_trans_refr_lobe, new_ray.depth) = pack_ray_type(RAY_TYPE_REFR);
            where(sample_trans_refr_lobe, new_ray.depth) |=
                mask_ray_depth(ray.depth) + pack_depth(ivec<S>{0}, ivec<S>{0}, ivec<S>{1}, ivec<S>{0});

            UNROLLED_FOR(i, 4, { where(sample_trans_refr_lobe, F[i]) = temp_F[i]; })
            UNROLLED_FOR(i, 3, {
                where(sample_trans_refr_lobe, V[i]) = temp_V[i];
                where(sample_trans_refr_lobe, new_ray.o[i]) = new_p[i];
            })
            where(sample_trans_refr_lobe, new_ray.cone_spread) += MAX_CONE_SPREAD_INCREMENT * min(alpha[0], alpha[1]);

            pop_ior_stack(trans.backfacing & sample_trans_refr_lobe, new_ray.ior);
            push_ior_stack(~trans.backfacing & sample_trans_refr_lobe, new_ray.ior, spec.ior);
        }

        F[3] *= lobe_weights.refraction;

        UNROLLED_FOR(i, 3, {
            where(sample_trans_lobe, new_ray.d[i]) = V[i];
            where(sample_trans_lobe, new_ray.c[i]) = F[i] / max(F[3], FLT_EPS);
        })
        where(sample_trans_lobe, new_ray.pdf) = F[3];

        assert((sample_trans_spec_lobe & sample_trans_refr_lobe).all_zeros());
        assert((secondary_mask & sample_trans_lobe).all_zeros());
        secondary_mask |= sample_trans_lobe;
    }
}

template <int S, int Bucket>
void Ray::NS::ShadeSurface(const pass_settings_t &ps, const float limits[2], const eSpatialCacheMode cache_mode,
                           const uint32_t rand_seq[], const uint32_t rand_seed, const int iteration,
                           const hit_data_t<S> &inter, const ray_data_t<S> &ray,
                           [[maybe_unused]] const uint32_t ray_index, const uint32_t mat_indices[], const float mws[],
                           const scene_data_t &sc, const Cpu::TexStorageBase *const textures[], fvec<S> out_rgba[4],
                           ray_data_t<S> out_secondary_rays[], int *out_secondary_rays_count,
                           shadow_ray_t<S> out_shadow_rays[], int *out_shadow_rays_count, fvec<S> out_base_color[4],
                           fvec<S> out_depth_normals[4]) {
    out_rgba[0] = out_rgba[1] = out_rgba[2] = {0.0f};
    out_rgba[3] = {1.0f};

    // used to randomize random sequence among pixels
    const uvec<S> px_hash = hash(ray.xy);
    const uvec<S> rand_hash = hash_combine(px_hash, rand_seed);

    const ivec<S> diff_depth = get_diff_depth(ray.depth), spec_depth = get_spec_depth(ray.depth),
                  refr_depth = get_refr_depth(ray.depth), transp_depth = get_transp_depth(ray.depth);
    // NOTE: transparency depth is not accounted here
    const ivec<S> total_depth = diff_depth + spec_depth + refr_depth;

    // offset of the sequence
    const auto rand_dim = uvec<S>(RAND_DIM_BASE_COUNT + (total_depth + transp_depth) * RAND_DIM_BOUNCE_COUNT);

    const std::array<fvec<S>, 2> tex_rand =
        get_scrambled_2d_rand(rand_dim + RAND_DIM_TEX, rand_hash, iteration - 1, rand_seq);

    // the chain selection weight from the key: 1.0 unless this lane's root material was a Mix
    const fvec<S> mw = fvec<S>(reinterpret_cast<const float *>(mws));

    // a material-bucket range holds misses only in its pad lanes (mask 0), whose radiance is never stored
    assert((simd_cast(inter.v < 0.0f) & ray.mask).all_zeros());

    ivec<S> is_active_lane = simd_cast(inter.v >= 0.0f);
    if (is_active_lane.all_zeros()) {
        return;
    }

    const fvec<S> *I = ray.d;

    surface_t<S> surf;
    UNROLLED_FOR(i, 3, { where(inter.v >= 0.0f, surf.P[i]) = fmadd(inter.t, ray.d[i], ray.o[i]); })

    assert((is_active_lane & (inter.obj_index < 0) & ray.mask).all_zeros());

    const ivec<S> is_backfacing = (inter.prim_index < 0);
    const ivec<S> tri_index = select(is_backfacing, -inter.prim_index - 1, inter.prim_index);

    const ivec<S> obj_index = select(is_active_lane, inter.obj_index, ivec<S>{0});

    // an active lane is a real geometry hit, so a reached body has a non-empty material table
    // (pad lanes key mat 0, valid whenever any active lane exists)
    assert(sc.materials.data() != nullptr);

    // the key pass resolved front/back, the void case and the Mix chain, so no tri_materials walk here
    const ivec<S> mat_index = ivec<S>(reinterpret_cast<const int *>(mat_indices));
#ifndef NDEBUG
    // a key/shade disagreement silently shades another material, so re-derive the static index and compare;
    // Mix-rooted lanes carry the chain-resolved index, so only their resolved type is checked
    ivec<S> key_mi = gather(reinterpret_cast<const int *>(sc.tri_materials), tri_index);
    where(~is_active_lane, key_mi) = 0;
    where(~is_backfacing, key_mi) = key_mi & MATERIAL_INDEX_BITS;
    where(is_backfacing, key_mi) = key_mi >> 16;
    key_mi &= MATERIAL_INDEX_BITS;
    const ivec<S> key_type =
        gather(reinterpret_cast<const int *>(&sc.materials[0].type), key_mi * (sizeof(material_t) / sizeof(int))) &
        0xff;
    assert(((key_mi != mat_index) & is_active_lane & ray.mask & (key_type != int(eShadingNode::Mix))).all_zeros());
    const ivec<S> mat_type =
        gather(reinterpret_cast<const int *>(&sc.materials[0].type), mat_index * (sizeof(material_t) / sizeof(int))) &
        0xff;
    assert(((mat_type != Bucket) & is_active_lane & ray.mask).all_zeros());
#endif

    const ivec<S> vtx_indices[3] = {gather(reinterpret_cast<const int *>(sc.vtx_indices + 0), tri_index * 3),
                                    gather(reinterpret_cast<const int *>(sc.vtx_indices + 1), tri_index * 3),
                                    gather(reinterpret_cast<const int *>(sc.vtx_indices + 2), tri_index * 3)};

    const fvec<S> w = 1.0f - inter.u - inter.v;

    fvec<S> p1[3], p2[3], p3[3], P_ls[3];
    { // Fetch vertex positions
        const float *vtx_positions = &sc.vertices[0].p[0];
        const int VtxPositionsStride = sizeof(vertex_t) / sizeof(float);

        UNROLLED_FOR(i, 3, {
            p1[i] = gather(vtx_positions + i, vtx_indices[0] * VtxPositionsStride);
            p2[i] = gather(vtx_positions + i, vtx_indices[1] * VtxPositionsStride);
            p3[i] = gather(vtx_positions + i, vtx_indices[2] * VtxPositionsStride);

            P_ls[i] = p1[i] * w + p2[i] * inter.u + p3[i] * inter.v;
        })
    }

    FetchVertexAttribute3(&sc.vertices[0].n[0], vtx_indices, inter.u, inter.v, w, surf.N);
    safe_normalize(surf.N);

    fvec<S> u1[2], u2[2], u3[2];
    { // Fetch vertex uvs
        const float *vtx_uvs = &sc.vertices[0].t[0];
        const int VtxUVStride = sizeof(vertex_t) / sizeof(float);

        UNROLLED_FOR(i, 2, {
            u1[i] = gather(vtx_uvs + i, vtx_indices[0] * VtxUVStride);
            u2[i] = gather(vtx_uvs + i, vtx_indices[1] * VtxUVStride);
            u3[i] = gather(vtx_uvs + i, vtx_indices[2] * VtxUVStride);

            surf.uvs[i] = u1[i] * w + u2[i] * inter.u + u3[i] * inter.v;
        })
    }

    { // calc planar normal
        fvec<S> e21[3], e31[3];
        UNROLLED_FOR(i, 3, {
            e21[i] = p2[i] - p1[i];
            e31[i] = p3[i] - p1[i];
        })
        cross(e21, e31, surf.plane_N);
    }
    const fvec<S> pa = normalize(surf.plane_N);

    FetchVertexAttribute3(&sc.vertices[0].b[0], vtx_indices, inter.u, inter.v, w, surf.B);
    cross(surf.B, surf.N, surf.T);

    UNROLLED_FOR(i, 3, {
        where(is_backfacing, surf.plane_N[i]) = -surf.plane_N[i];
        where(is_backfacing, surf.N[i]) = -surf.N[i];
        where(is_backfacing, surf.B[i]) = -surf.B[i];
        where(is_backfacing, surf.T[i]) = -surf.T[i];
    })

    fvec<S> tangent[3] = {-P_ls[2], {0.0f}, P_ls[0]};

    fvec<S> transform[16], ro_ls[3] = {ray.o[0], ray.o[1], ray.o[2]};
    FetchTransformAndRecalcBasis(sc.mesh_instances, obj_index, P_ls, surf.plane_N, surf.N, surf.B, surf.T, tangent,
                                 ro_ls, transform);

    // normalize vectors (scaling might have been applied)
    safe_normalize(surf.plane_N);
    safe_normalize(surf.N);
    safe_normalize(surf.B);
    safe_normalize(surf.T);

    //////////////////////////////////

    const fvec<S> ta = abs((u2[0] - u1[0]) * (u3[1] - u1[1]) - (u3[0] - u1[0]) * (u2[1] - u1[1]));

    const fvec<S> cone_width = ray.cone_width + ray.cone_spread * inter.t;

    fvec<S> lambda = 0.5f * fast_log2(ta / pa);
    lambda += fast_log2(cone_width);
    // lambda += 0.5 * fast_log2(tex_res.x * tex_res.y);
    // lambda -= fast_log2(abs(dot3(I, surf.plane_N)));

    //////////////////////////////////

    static const int MatDWORDStride = sizeof(material_t) / sizeof(float);

    const fvec<S> ext_ior = peek_ior_stack(ray.ior, is_backfacing);

    const std::array<fvec<S>, 2> mix_term_rand =
        get_scrambled_2d_rand(rand_dim + unsigned(RAND_DIM_BSDF_PICK), rand_hash, iteration - 1, rand_seq);

    { // apply normal map
        const int *norm_textures = reinterpret_cast<const int *>(&sc.materials[0].textures[NORMALS_TEXTURE]);
        const ivec<S> normals_texture = gather(norm_textures, mat_index * MatDWORDStride);

        const ivec<S> has_texture = (normals_texture != -1) & is_active_lane;
        if (has_texture.not_all_zeros()) {
            ivec<S> ray_queue[S];
            ray_queue[0] = has_texture;

            fvec<S> normals_tex[4] = {{0.0f}, {1.0f}, {0.0f}, {0.0f}};
            ivec<S> reconstruct_z = 0;

            int index = 0, num = 1;
            while (index != num) {
                const long mask = ray_queue[index].movemask();
                const uint32_t first_t = normals_texture[GetFirstBit(mask)];

                const ivec<S> same_t = (normals_texture == first_t);
                const ivec<S> diff_t = and_not(same_t, ray_queue[index]);

                if (diff_t.not_all_zeros()) {
                    ray_queue[index] &= same_t;
                    ray_queue[num++] = diff_t;
                }

                SampleBilinear(textures, first_t, surf.uvs, ivec<S>{0}, tex_rand.data(), ray_queue[index], normals_tex);
                if (first_t & TEX_RECONSTRUCT_Z_BIT) {
                    reconstruct_z |= ray_queue[index];
                }

                ++index;
            }

            UNROLLED_FOR(i, 2, { normals_tex[i] = normals_tex[i] * 2.0f - 1.0f; })
            normals_tex[2] = 1.0f;
            if (reconstruct_z.not_all_zeros()) {
                where(reconstruct_z, normals_tex[2]) =
                    safe_sqrt(1.0f - normals_tex[0] * normals_tex[0] - normals_tex[1] * normals_tex[1]);
            }

            fvec<S> new_normal[3];
            UNROLLED_FOR(i, 3, {
                new_normal[i] = normals_tex[0] * surf.T[i] + normals_tex[2] * surf.N[i] + normals_tex[1] * surf.B[i];
            })
            normalize(new_normal);

            const int *normalmap_strengths = reinterpret_cast<const int *>(&sc.materials[0].normal_map_strength_unorm);
            const ivec<S> normalmap_strength = gather(normalmap_strengths, mat_index * MatDWORDStride) & 0xffff;

            const fvec<S> fstrength = conv_unorm_16(normalmap_strength);
            UNROLLED_FOR(i, 3, { new_normal[i] = surf.N[i] + (new_normal[i] - surf.N[i]) * fstrength; })
            normalize(new_normal);

            const fvec<S> nI[3] = {-I[0], -I[1], -I[2]};
            EnsureValidReflection(surf.plane_N, nI, new_normal);

            UNROLLED_FOR(i, 3, { where(has_texture, surf.N[i]) = new_normal[i]; })
        }
    }

#if 0

#else
    fvec<S> tangent_rotation;
    { // fetch anisotropic rotations
        const float *tangent_rotations = &sc.materials[0].tangent_rotation;
        tangent_rotation = gather(tangent_rotations, mat_index * MatDWORDStride);
    }

    const ivec<S> has_rotation = simd_cast(tangent_rotation != 0.0f);
    if (has_rotation.not_all_zeros()) {
        rotate_around_axis(tangent, surf.N, tangent_rotation, tangent);
    }

    cross(tangent, surf.N, surf.B);
    safe_normalize(surf.B);
    cross(surf.N, surf.B, surf.T);
#endif

    if (cache_mode == eSpatialCacheMode::Query && Bucket != int(eShadingNode::Emissive)) {
        const std::array<fvec<S>, 2> cache_rand =
            get_scrambled_2d_rand(rand_dim + unsigned(RAND_DIM_CACHE), rand_hash, iteration - 1, rand_seq);

        const uvec<S> grid_level = calc_grid_level(surf.P, sc.spatial_cache_grid);
        const fvec<S> voxel_size = calc_voxel_size(grid_level, sc.spatial_cache_grid);

        ivec<S> use_cache = simd_cast(cone_width > mix(fvec<S>{1.0f}, fvec<S>{1.5f}, cache_rand[0]) * voxel_size);
        use_cache &= simd_cast(inter.t > mix(fvec<S>{1.0f}, fvec<S>{2.0f}, cache_rand[1]) * voxel_size);
        use_cache &= is_active_lane;
        if (use_cache.not_all_zeros()) {
            for (int i = 0; i < S; ++i) {
                if (use_cache[i] == 0) {
                    continue;
                }

                const fvec4 P = {surf.P[0][i], surf.P[1][i], surf.P[2][i], 0.0f};
                const fvec4 plane_N = {surf.plane_N[0][i], surf.plane_N[1][i], surf.plane_N[2][i], 0.0f};

                use_cache.set(i, 0);

                const uint32_t cache_entry = find_entry(sc.spatial_cache_entries, P, plane_N, sc.spatial_cache_grid);
                if (cache_entry != HASH_GRID_INVALID_CACHE_ENTRY) {
                    const packed_cache_voxel_t &voxel = sc.spatial_cache_voxels[cache_entry];
                    const cache_voxel_t unpacked = unpack_voxel_data(voxel);
                    if (unpacked.sample_count > RAD_CACHE_SAMPLE_COUNT_THRESHOLD) {
                        fvec4 color = fvec4{unpacked.radiance[0], unpacked.radiance[1], unpacked.radiance[2], 0.0f};
                        color /= sc.spatial_cache_grid.exposure;
                        color *= fvec4{ray.c[0][i] * mw[i], ray.c[1][i] * mw[i], ray.c[2][i] * mw[i], 0.0f};

                        out_rgba[0].set(i, color[0]);
                        out_rgba[1].set(i, color[1]);
                        out_rgba[2].set(i, color[2]);
                        out_rgba[3].set(i, 1.0f);
                        use_cache.set(i, -1);
                    }
                }
            }
        }

        is_active_lane &= ~use_cache;
        if (is_active_lane.all_zeros()) {
            return;
        }
    }

    // refractive/Principled-transmissive events legitimately sample behind-surface lights; cull off there
    uvec<S> ray_n_oct;
    if constexpr (Bucket == int(eShadingNode::Refractive)) {
        ray_n_oct = 0u;
    } else if constexpr (Bucket == int(eShadingNode::Principled)) {
        const int *transmission_unorms = reinterpret_cast<const int *>(&sc.materials[0].transmission_unorm);
        const ivec<S> refractive_mat = (gather(transmission_unorms, mat_index * MatDWORDStride) & 0xffff) != 0;
        ray_n_oct = encode_n_oct<S>(surf.N) & uvec<S>(~refractive_mat);
    } else {
        ray_n_oct = encode_n_oct<S>(surf.N);
    }

#if USE_NEE
    light_sample_t<S> ls;
    if constexpr (Bucket != int(eShadingNode::Emissive)) {
        if (!sc.light_cwnodes.empty()) {
            const fvec<S> rand_pick_light =
                get_scrambled_2d_rand(rand_dim + RAND_DIM_LIGHT_PICK, rand_hash, iteration - 1, rand_seq)[0];
            const std::array<fvec<S>, 2> rand_light_uv =
                get_scrambled_2d_rand(rand_dim + RAND_DIM_LIGHT, rand_hash, iteration - 1, rand_seq);

            SampleLightSource(surf.P, surf.T, surf.B, surf.N, ray_n_oct, sc, textures, rand_pick_light,
                              rand_light_uv.data(), tex_rand.data(), is_active_lane, ls);
        }
    }
    const fvec<S> N_dot_L = dot3(surf.N, ls.L);
#endif

    fvec<S> base_color[3];
    { // Fetch material base color
        const float *base_colors = &sc.materials[0].base_color[0];
        UNROLLED_FOR(i, 3, { base_color[i] = gather(base_colors + i, mat_index * MatDWORDStride); })

        const int *base_textures = reinterpret_cast<const int *>(&sc.materials[0].textures[BASE_TEXTURE]);
        const ivec<S> base_texture = gather(base_textures, mat_index * MatDWORDStride);

        const ivec<S> has_texture = (base_texture != -1) & is_active_lane;
        if (has_texture.not_all_zeros()) {
            ivec<S> ray_queue[S];
            ray_queue[0] = has_texture;

            int index = 0, num = 1;
            while (index != num) {
                const long mask = ray_queue[index].movemask();
                const uint32_t first_t = base_texture[GetFirstBit(mask)];

                const ivec<S> same_t = (base_texture == first_t);
                const ivec<S> diff_t = and_not(same_t, ray_queue[index]);

                if (diff_t.not_all_zeros()) {
                    ray_queue[index] &= same_t;
                    ray_queue[num++] = diff_t;
                }

                const fvec<S> base_lod = get_texture_lod(textures, first_t, lambda, ray_queue[index]);

                fvec<S> tex_color[4] = {};
                SampleBilinear(textures, first_t, surf.uvs, ivec<S>(base_lod), tex_rand.data(), ray_queue[index],
                               tex_color);
                if (first_t & TEX_YCOCG_BIT) {
                    YCoCg_to_RGB(tex_color, tex_color);
                }
                if (first_t & TEX_SRGB_BIT) {
                    srgb_to_linear(tex_color, tex_color);
                }

                UNROLLED_FOR(i, 3, { where(ray_queue[index], base_color[i]) *= tex_color[i]; })

                ++index;
            }
        }
    }

    fvec<S> tint_color[3] = {{0.0f}, {0.0f}, {0.0f}};

    const fvec<S> base_color_lum = lum(base_color);
    UNROLLED_FOR(i, 3, { where(base_color_lum > 0.0f, tint_color[i]) = base_color[i] / max(base_color_lum, FLT_EPS); })

    fvec<S> roughness;
    { // fetch material roughness
        const int *roughnesses = reinterpret_cast<const int *>(&sc.materials[0].roughness_unorm);
        roughness = conv_unorm_16(gather(roughnesses, mat_index * MatDWORDStride) & 0xffff);

        const int *roughness_textures = reinterpret_cast<const int *>(&sc.materials[0].textures[ROUGH_TEXTURE]);
        const ivec<S> roughness_texture = gather(roughness_textures, mat_index * MatDWORDStride);

        const ivec<S> has_texture = (roughness_texture != -1) & is_active_lane;
        if (has_texture.not_all_zeros()) {
            ivec<S> ray_queue[S];
            ray_queue[0] = has_texture;

            int index = 0, num = 1;
            while (index != num) {
                const long mask = ray_queue[index].movemask();
                const uint32_t first_t = roughness_texture[GetFirstBit(mask)];

                const ivec<S> same_t = (roughness_texture == first_t);
                const ivec<S> diff_t = and_not(same_t, ray_queue[index]);

                if (diff_t.not_all_zeros()) {
                    ray_queue[index] &= same_t;
                    ray_queue[num++] = diff_t;
                }

                const fvec<S> roughness_lod = get_texture_lod(textures, first_t, lambda, ray_queue[index]);

                fvec<S> roughness_color[4] = {};
                SampleBilinear(textures, first_t, surf.uvs, ivec<S>(roughness_lod), tex_rand.data(), ray_queue[index],
                               roughness_color);
                if (first_t & TEX_SRGB_BIT) {
                    srgb_to_linear(roughness_color, roughness_color);
                }
                where(ray_queue[index], roughness) *= roughness_color[0];

                ++index;
            }
        }
    }
    if (cache_mode == eSpatialCacheMode::Update && Bucket != int(eShadingNode::Diffuse)) {
        roughness = max(roughness, RAD_CACHE_MIN_ROUGHNESS);
    }

    fvec<S> col[3] = {0.0f, 0.0f, 0.0f};

    const std::array<fvec<S>, 2> rand_uv =
        get_scrambled_2d_rand(rand_dim + RAND_DIM_BSDF, rand_hash, iteration - 1, rand_seq);

    ivec<S> secondary_mask = {0}, shadow_mask = {0};

    ray_data_t<S> &new_ray = out_secondary_rays[*out_secondary_rays_count];
    new_ray.o[0] = new_ray.o[1] = new_ray.o[2] = 0.0f;
    new_ray.d[0] = new_ray.d[1] = new_ray.d[2] = 0.0f;
    new_ray.pdf = 0.0f;
    UNROLLED_FOR(i, 4, { new_ray.ior[i] = ray.ior[i]; })
    new_ray.c[0] = new_ray.c[1] = new_ray.c[2] = 0.0f;
    new_ray.fw[0] = new_ray.fw[1] = new_ray.fw[2] = 0.0f;
    new_ray.cone_width = cone_width;
    new_ray.cone_spread = ray.cone_spread;
    new_ray.xy = ray.xy;
    new_ray.depth = uvec<S>{0u};

    shadow_ray_t<S> &sh_r = out_shadow_rays[*out_shadow_rays_count];
    sh_r = {};
    sh_r.depth = ray.depth;
    sh_r.xy = ray.xy;

    fvec<S> regularize_alpha = 0.0f;
    where(get_diff_depth(ray.depth) > 0, regularize_alpha) = ps.regularize_alpha;

    // guide-feature blend state: material chunks overwrite via where() below; default is a
    // fully-diffuse hit deferring base_color
    fvec<S> feature_w = {1.0f};
    fvec<S> feat_defer_col[3];
    UNROLLED_FOR(i, 3, { feat_defer_col[i] = base_color[i]; })

    { // Sample materials
        ivec<S> ray_queue[S];
        ray_queue[0] = is_active_lane;

        ivec<S> lanes_processed = 0;

        int index = 0, num = 1;
        while (index != num) {
            const long mask = ray_queue[index].movemask();
            const uint32_t first_mi = mat_index[GetFirstBit(mask)];

            const ivec<S> same_mi = (mat_index == first_mi);
            const ivec<S> diff_mi = and_not(same_mi, ray_queue[index]);

            if (diff_mi.not_all_zeros()) {
                ray_queue[index] &= same_mi;
                ray_queue[num++] = diff_mi;
            }

            assert((lanes_processed & ray_queue[index]).all_zeros());
            lanes_processed |= ray_queue[index];

            const material_t *mat = &sc.materials[first_mi];

            assert(int(mat->type) == Bucket);
            // arms selected by the compile-time bucket: the shape a -DBUCKET= permutation compiles to
            if constexpr (Bucket == int(eShadingNode::Diffuse)) {
#if USE_NEE
                const ivec<S> eval_light = simd_cast(ls.pdf > 0.0f) & ((ls.ray_flags & RAY_TYPE_DIFFUSE_BIT) != 0) &
                                           simd_cast(N_dot_L > 0.0f) & ray_queue[index];
                if (eval_light.not_all_zeros()) {
                    assert((shadow_mask & eval_light).all_zeros());
                    shadow_mask |= Evaluate_DiffuseNode(ls, ray, eval_light, surf, base_color, roughness,
                                                        (total_depth < ps.max_total_depth), col, sh_r);
                }
#endif
                const ivec<S> gen_ray =
                    (diff_depth < ps.max_diff_depth) & (total_depth < ps.max_total_depth) & ray_queue[index];
                if (gen_ray.not_all_zeros()) {
                    Sample_DiffuseNode(ray, gen_ray, surf, base_color, roughness, rand_uv[0], rand_uv[1], new_ray);
                    assert((secondary_mask & gen_ray).all_zeros());
                    secondary_mask |= gen_ray;
                }
            } else if constexpr (Bucket == int(eShadingNode::Glossy)) {
                // single specular closure: write-vs-defer blend from its diffuse share alone
                where(ray_queue[index], feature_w) =
                    smoothstep_from0(smoothstep_from0(roughness * roughness, 0.15f), 0.5f);
#if USE_NEE
                const ivec<S> eval_light = simd_cast(ls.pdf > 0.0f) & ((ls.ray_flags & RAY_TYPE_SPECULAR_BIT) != 0) &
                                           simd_cast(N_dot_L > 0.0f) & ray_queue[index];
                if (eval_light.not_all_zeros()) {
                    assert((shadow_mask & eval_light).all_zeros());
                    shadow_mask |= Evaluate_GlossyNode(ls, ray, eval_light, surf, base_color, roughness,
                                                       regularize_alpha, (total_depth < ps.max_total_depth), col, sh_r);
                };
#endif

                const ivec<S> gen_ray =
                    (spec_depth < ps.max_spec_depth) & (total_depth < ps.max_total_depth) & ray_queue[index];
                if (gen_ray.not_all_zeros()) {
                    Sample_GlossyNode(ray, gen_ray, surf, base_color, roughness, regularize_alpha, rand_uv.data(),
                                      new_ray);
                    assert((secondary_mask & gen_ray).all_zeros());
                    secondary_mask |= gen_ray;
                }
            } else if constexpr (Bucket == int(eShadingNode::Refractive)) {
                where(ray_queue[index], feature_w) =
                    smoothstep_from0(smoothstep_from0(roughness * roughness, 0.15f), 0.5f);
#if USE_NEE
                const ivec<S> eval_light = simd_cast(ls.pdf > 0.0f) & ((ls.ray_flags & RAY_TYPE_REFR_BIT) != 0) &
                                           simd_cast(N_dot_L < 0.0f) & ray_queue[index];
                if (eval_light.not_all_zeros()) {
                    assert((shadow_mask & eval_light).all_zeros());
                    const fvec<S> eta = select(is_backfacing, mat->ior / ext_ior, ext_ior / mat->ior);
                    shadow_mask |=
                        Evaluate_RefractiveNode(ls, ray, eval_light, surf, base_color, roughness, regularize_alpha, eta,
                                                (total_depth < ps.max_total_depth), col, sh_r);
                }
#endif
                const ivec<S> gen_ray =
                    (refr_depth < ps.max_refr_depth) & (total_depth < ps.max_total_depth) & ray_queue[index];
                if (gen_ray.not_all_zeros()) {
                    Sample_RefractiveNode(ray, gen_ray, surf, base_color, roughness, regularize_alpha, is_backfacing,
                                          fvec<S>{mat->ior}, ext_ior, rand_uv.data(), new_ray);
                    assert((secondary_mask & gen_ray).all_zeros());
                    secondary_mask |= gen_ray;
                }
            } else if constexpr (Bucket == int(eShadingNode::Emissive)) {
                fvec<S> mis_weight = 1.0f;
#if USE_NEE
                if ((ray.depth & 0x00ffffff).not_all_zeros() && (mat->flags & MAT_FLAG_IMP_SAMPLE)) {
#if USE_HIERARCHICAL_NEE
                    const fvec<S> pdf_factor = EvalTriLightFactor(surf.P, ray_queue[index], tri_index, sc.lights,
                                                                  sc.light_cwnodes, sc.light_leaf_prims);
#else  // USE_HIERARCHICAL_NEE
                    const float pdf_factor = float(sc.li_indices.size());
#endif // USE_HIERARCHICAL_NEE

                    const fvec<S> v1[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]},
                                  v2[3] = {p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2]};

                    fvec<S> light_forward[3];
                    cross(v1, v2, light_forward);
                    TransformDirection(transform, light_forward);
                    const fvec<S> tri_area = 0.5f * normalize(light_forward);

                    const fvec<S> cos_theta = abs(dot3(I, light_forward));
                    const ivec<S> emissive_mask =
                        ray_queue[index] & simd_cast(cos_theta > 0.0f) & (ivec<S>(ray.depth & 0x00ffffff) != 0);
                    if (emissive_mask.not_all_zeros()) {
#if USE_SPHERICAL_AREA_LIGHT_SAMPLING
                        fvec<S> light_pdf =
                            SampleSphericalTriangle<S>(ro_ls, p1, p2, p3, nullptr, nullptr) / pdf_factor;
                        where(light_pdf == 0.0f, light_pdf) =
                            (inter.t * inter.t) / max(tri_area * cos_theta * pdf_factor, FLT_EPS);
#else  // USE_SPHERICAL_AREA_LIGHT_SAMPLING
                        const fvec<S> light_pdf = (inter.t * inter.t) / max(tri_area * cos_theta * pdf_factor, FLT_EPS);
#endif // USE_SPHERICAL_AREA_LIGHT_SAMPLING
                        const fvec<S> &bsdf_pdf = ray.pdf;

                        where(emissive_mask, mis_weight) = power_heuristic(bsdf_pdf, light_pdf);
                    }
                }
#endif // USE_NEE
                UNROLLED_FOR(i, 3, { where(ray_queue[index], col[i]) += mis_weight * mat->strength * base_color[i]; })
            } else if constexpr (Bucket == int(eShadingNode::Principled)) {
                fvec<S> metallic = unpack_unorm_16(mat->metallic_unorm);
                if (mat->textures[METALLIC_TEXTURE] != 0xffffffff) {
                    const uint32_t metallic_tex = mat->textures[METALLIC_TEXTURE];
                    const fvec<S> metallic_lod = get_texture_lod(textures, metallic_tex, lambda, ray_queue[index]);
                    fvec<S> metallic_color[4] = {};
                    SampleBilinear(textures, metallic_tex, surf.uvs, ivec<S>(metallic_lod), tex_rand.data(),
                                   ray_queue[index], metallic_color);

                    metallic *= metallic_color[0];
                }

                fvec<S> ior_level = unpack_unorm_16(mat->ior_level_unorm);
                if (mat->textures[IOR_LEVEL_TEXTURE] != 0xffffffff) {
                    const uint32_t ior_level_tex = mat->textures[IOR_LEVEL_TEXTURE];
                    const fvec<S> ior_level_lod = get_texture_lod(textures, ior_level_tex, lambda, ray_queue[index]);
                    fvec<S> ior_level_color[4] = {};
                    SampleBilinear(textures, ior_level_tex, surf.uvs, ivec<S>(ior_level_lod), tex_rand.data(),
                                   ray_queue[index], ior_level_color);
                    if (ior_level_tex & TEX_SRGB_BIT) {
                        srgb_to_linear(ior_level_color, ior_level_color);
                    }
                    ior_level *= ior_level_color[0];
                }

                const float diffuse_roughness = unpack_unorm_16(mat->diffuse_roughness_unorm);
                const float sheen_roughness = unpack_unorm_16(mat->sheen_roughness_unorm);
                const fvec<S> specular_tint[3] = {unpack_unorm_16(mat->specular_tint_unorm[0]),
                                                  unpack_unorm_16(mat->specular_tint_unorm[1]),
                                                  unpack_unorm_16(mat->specular_tint_unorm[2])};
                const float transmission = unpack_unorm_16(mat->transmission_unorm);
                const float coat_weight = unpack_unorm_16(mat->coat_weight_unorm);
                const float coat_roughness = unpack_unorm_16(mat->coat_roughness_unorm);
                const float sheen = unpack_unorm_16(mat->sheen_unorm);
                const fvec<S> sheen_tint[3] = {unpack_unorm_16(mat->sheen_tint_unorm[0]),
                                               unpack_unorm_16(mat->sheen_tint_unorm[1]),
                                               unpack_unorm_16(mat->sheen_tint_unorm[2])};

                diff_params_t<S> diff;
                UNROLLED_FOR(i, 3, { diff.base_color[i] = base_color[i]; })
                UNROLLED_FOR(i, 3, { diff.sheen_color[i] = sheen * sheen_tint[i]; })
                diff.roughness = diffuse_roughness;
                diff.sheen_roughness = sheen_roughness;

                spec_params_t<S> spec;
                const fvec<S> base_F0 = fresnel_dielectric_cos(fvec<S>{1.0f}, fvec<S>{mat->ior});
                spec.F0 = clamp(2.0f * ior_level * base_F0, fvec<S>{0.0f}, fvec<S>{0.9999f});
                const fvec<S> sqrt_F0 = sqrt(spec.F0);
                spec.fresnel_ior = (1.0f + sqrt_F0) / (1.0f - sqrt_F0); // F0 <= 0.9999 => denom >= 1e-4
                UNROLLED_FOR(i, 3, { spec.tmp_col[i] = mix(spec.F0 * specular_tint[i], base_color[i], metallic); })
                spec.roughness = roughness;
                spec.ior = mat->ior;
                spec.anisotropy = unpack_unorm_16(mat->anisotropic_unorm);
                spec.metallic = metallic;
                UNROLLED_FOR(i, 3, { spec.metal_f0[i] = base_color[i]; })
                fresnel_f82tint_B(spec.metal_f0, specular_tint, spec.metal_f82_b);

                coat_params_t<S> coat;
                coat.weight = coat_weight;
                coat.roughness = coat_roughness;
                coat.ior = mat->coat_ior;
                coat.F0 = fresnel_dielectric_cos(fvec<S>{1.0f}, coat.ior);

                transmission_params_t<S> trans;
                trans.eta = select(is_backfacing, (mat->ior / ext_ior), (ext_ior / mat->ior));
                trans.backfacing = is_backfacing;

                // Approximation of FH (using shading normal)
                const fvec<S> FN =
                    (fresnel_dielectric_cos(dot3(I, surf.N), spec.fresnel_ior) - spec.F0) / (1.0f - spec.F0);

                fvec<S> approx_spec_col[3];
                UNROLLED_FOR(i, 3, { approx_spec_col[i] = mix(spec.tmp_col[i], fvec<S>{1.0f}, FN); })

                const fvec<S> spec_color_lum = lum(approx_spec_col);
                // matches Cycles' sheen closure sample_weight = average(sheen_weight * sheen_tint)
                const fvec<S> sheen_lum = lum(diff.sheen_color);

                lobe_weights_t<S> lobe_weights;
                get_lobe_weights(base_color_lum, sheen_lum, spec_color_lum, ior_level, metallic, transmission,
                                 coat_weight, lobe_weights);

                // guide-feature blend: closure diffuse shares via smooth GGX alpha (calc_alpha gives
                // alpha_x*alpha_y = roughness^4, so geometric mean alpha = roughness^2, anisotropy-free)
                {
                    const fvec<S> spec_ss = smoothstep_from0(roughness * roughness, 0.15f);
                    const fvec<S> coat_ss = smoothstep_from0(fvec<S>{coat_roughness * coat_roughness}, 0.15f);
                    const fvec<S> share = lobe_weights.diffuse + lobe_weights.sheen + lobe_weights.clearcoat * coat_ss +
                                          (lobe_weights.specular + lobe_weights.refraction) * spec_ss;
                    where(ray_queue[index], feature_w) = smoothstep_from0(share, 0.5f);
                    // Deferral albedo = estimated closure albedo: hemispherical Fresnel for
                    // dielectrics, full tint once transmission closes the energy loop (F+T=1)
                    UNROLLED_FOR(i, 3, {
                        where(ray_queue[index], feat_defer_col[i]) =
                            mix(mix(spec.F0, fvec<S>{1.0f}, FN) * specular_tint[i], base_color[i], metallic);
                    })
                    UNROLLED_FOR(i, 3, {
                        where(ray_queue[index], feat_defer_col[i]) =
                            mix(feat_defer_col[i], base_color[i], transmission);
                    })
                }

#if USE_NEE
                const ivec<S> eval_light = simd_cast(ls.pdf > 0.0f) & ray_queue[index];
                if (eval_light.not_all_zeros()) {
                    assert((shadow_mask & eval_light).all_zeros());
                    shadow_mask |= Evaluate_PrincipledNode(
                        ls, ray, eval_light, surf, lobe_weights, diff, spec, coat, trans, metallic, transmission,
                        N_dot_L, (total_depth < ps.max_total_depth), regularize_alpha, col, sh_r);
                }
#endif
                Sample_PrincipledNode(ps, ray, ray_queue[index], surf, lobe_weights, diff, spec, coat, trans, metallic,
                                      transmission, rand_uv.data(), mix_term_rand[0], regularize_alpha, secondary_mask,
                                      new_ray);
            } // TransparentNode has no arm

            ++index;
        }
    }

    if (out_base_color) {
        if (cache_mode != eSpatialCacheMode::Update) {
            UNROLLED_FOR(i, 3, { where(is_active_lane, out_base_color[i]) = base_color[i] * ray.fw[i]; })
            where(is_active_lane, out_base_color[3]) = feature_w;
        } else {
            UNROLLED_FOR(i, 3, { where(is_active_lane, out_base_color[i]) = base_color[i]; })
        }
    }
    if (out_depth_normals) {
        if (cache_mode != eSpatialCacheMode::Update) {
            // normal feature: N * feature_w * avg(throughput)
            const fvec<S> n_scale = feature_w * ((ray.fw[0] + ray.fw[1] + ray.fw[2]) * (1.0f / 3.0f));
            UNROLLED_FOR(i, 3, { where(is_active_lane, out_depth_normals[i]) = surf.N[i] * n_scale; })
        } else {
            UNROLLED_FOR(i, 3, { where(is_active_lane, out_depth_normals[i]) = surf.plane_N[i]; })
        }
        where(is_active_lane, out_depth_normals[3]) = inter.t;
    }

    // the deferred (1-feature_w) specular-ish albedo continues the feature chain on the next
    // bounce; refracted chains carry absorption tint
    const ivec<S> gen_chain = simd_cast(new_ray.pdf > 0.0f);
    const ivec<S> refr_chain = (get_ray_type(new_ray.depth) == RAY_TYPE_REFR) & gen_chain;
    if (gen_chain.not_all_zeros()) {
        const fvec<S> defer_w = fvec<S>{1.0f} - feature_w;
        UNROLLED_FOR(i, 3, {
            const fvec<S> feat = select(refr_chain, base_color[i], feat_defer_col[i]);
            where(gen_chain, new_ray.fw[i]) = ray.fw[i] * (feat * defer_w);
        })
    }

#if USE_PATH_TERMINATION
    const ivec<S> can_terminate_path = total_depth > int(ps.min_total_depth);
#else
    const ivec<S> can_terminate_path = 0;
#endif

    if (cache_mode != eSpatialCacheMode::Update) {
        UNROLLED_FOR(i, 3, { new_ray.c[i] *= ray.c[i] * mw; })
    }
    const fvec<S> lum = max(new_ray.c[0], max(new_ray.c[1], new_ray.c[2]));
    const fvec<S> &p = mix_term_rand[1];
    const fvec<S> q = select(can_terminate_path, max(0.05f, 1.0f - lum), fvec<S>{0.0f});

    secondary_mask &= simd_cast(p >= q) & simd_cast(lum > 0.0f) & simd_cast(new_ray.pdf > 0.0f);
    if (secondary_mask.not_all_zeros()) {
        UNROLLED_FOR(i, 3, { new_ray.c[i] = new_ray.c[i] / max(1.0f - q, FLT_EPS); })

        // TODO: check if this is needed
        new_ray.pdf = min(new_ray.pdf, 1e6f);

        // TODO: get rid of this!
        UNROLLED_FOR(i, 3, { where(~secondary_mask, new_ray.d[i]) = 0.0f; })

        (*out_secondary_rays_count)++;
        new_ray.mask = secondary_mask;
    }

#if USE_NEE
    if (shadow_mask.not_all_zeros()) {
        if (cache_mode != eSpatialCacheMode::Update) {
            UNROLLED_FOR(i, 3, { sh_r.c[i] *= ray.c[i] * mw; })
        }
        // actual ray direction accouning for bias from both ends
        fvec<S> to_light[3];
        UNROLLED_FOR(i, 3, { to_light[i] = ls.lp[i] - sh_r.o[i]; })
        sh_r.dist = normalize(to_light);
        UNROLLED_FOR(i, 3, { where(shadow_mask, sh_r.d[i]) = to_light[i]; })
        sh_r.dist *= ls.dist_mul;
        // NOTE: hacky way to identify env ray
        where(ls.from_env & shadow_mask, sh_r.dist) = -sh_r.dist;

        (*out_shadow_rays_count)++;
        sh_r.mask = shadow_mask;
    }
#endif

    if (cache_mode != eSpatialCacheMode::Update) {
        UNROLLED_FOR(i, 3, { where(is_active_lane, col[i]) *= ray.c[i] * mw; })
    } else {
        // the cache store excludes throughput, so it keeps the chain selection weight explicitly
        UNROLLED_FOR(i, 3, { where(is_active_lane, col[i]) *= mw; })
    }

    const fvec<S> sum = col[0] + col[1] + col[2];
    UNROLLED_FOR(i, 3, {
        where(sum > limits[1], col[i]) = (col[i] * limits[1]) / max(sum, FLT_EPS);
        where(is_active_lane, out_rgba[i]) = col[i];
    })
    where(is_active_lane, out_rgba[3]) = 1.0f;
}

// SKY_SIMPLE: wide-cone miss, the inline env path.
template <int S>
void Ray::NS::ShadeSkySimpleSample(const pass_settings_t &ps, const float limits[2], const eSpatialCacheMode cache_mode,
                                   const hit_data_t<S> &inter, const ray_data_t<S> &ray, const uint32_t rand_seq[],
                                   const uint32_t rand_seed, const int iteration, const scene_data_t &sc,
                                   const Cpu::TexStorageBase *const textures[], fvec<S> out_rgba[4]) {
    out_rgba[0] = out_rgba[1] = out_rgba[2] = {0.0f};
    out_rgba[3] = {1.0f};

    const uvec<S> px_hash = hash(ray.xy);
    const uvec<S> rand_hash = hash_combine(px_hash, rand_seed);

    const ivec<S> diff_depth = get_diff_depth(ray.depth), spec_depth = get_spec_depth(ray.depth),
                  refr_depth = get_refr_depth(ray.depth), transp_depth = get_transp_depth(ray.depth);
    const ivec<S> total_depth = diff_depth + spec_depth + refr_depth;
    const auto rand_dim = uvec<S>(RAND_DIM_BASE_COUNT + (total_depth + transp_depth) * RAND_DIM_BOUNCE_COUNT);

    const std::array<fvec<S>, 2> tex_rand =
        get_scrambled_2d_rand(rand_dim + unsigned(RAND_DIM_TEX), rand_hash, iteration - 1, rand_seq);

    assert((simd_cast(inter.v < 0.0f) & ray.mask).not_all_zeros());
    const ivec<S> ino_hit = simd_cast(inter.v < 0.0f);
    const fvec<S> pdf_factor = select(total_depth < ps.max_total_depth,
#if USE_HIERARCHICAL_NEE
                                      1.0f / select(inter.u > 0.0f, inter.u, fvec<S>{FLT_EPS}),
#else
                                      float(sc.li_indices.size()),
#endif
                                      fvec<S>{-1.0f});

    fvec<S> env_col[4] = {{1.0f}, {1.0f}, {1.0f}, {1.0f}};
    Evaluate_EnvColor(ray, ino_hit, sc.env, *static_cast<const Cpu::TexStorageRGBA *>(textures[0]), pdf_factor,
                      tex_rand.data(), env_col);
    if (cache_mode != eSpatialCacheMode::Update) {
        UNROLLED_FOR(i, 3, { env_col[i] = ray.c[i] * env_col[i]; })
    }

    const fvec<S> sum = env_col[0] + env_col[1] + env_col[2];
    UNROLLED_FOR(i, 3, {
        where(sum > limits[0], env_col[i]) = (env_col[i] * limits[0]) / max(sum, FLT_EPS);
        where(ino_hit, out_rgba[i]) = env_col[i];
    })
    where(ino_hit, out_rgba[3]) = env_col[3];
}

// AREA_LIGHT: Evaluate_LightColor path for area-light hits.
template <int S>
void Ray::NS::ShadeAreaLightSample(const float limits[2], const eSpatialCacheMode cache_mode,
                                   const hit_data_t<S> &inter, const ray_data_t<S> &ray, const uint32_t rand_seq[],
                                   const uint32_t rand_seed, const int iteration, const scene_data_t &sc,
                                   const Cpu::TexStorageBase *const textures[], fvec<S> out_rgba[4]) {
    out_rgba[0] = out_rgba[1] = out_rgba[2] = {0.0f};
    out_rgba[3] = {1.0f};

    const uvec<S> px_hash = hash(ray.xy);
    const uvec<S> rand_hash = hash_combine(px_hash, rand_seed);

    const ivec<S> diff_depth = get_diff_depth(ray.depth), spec_depth = get_spec_depth(ray.depth),
                  refr_depth = get_refr_depth(ray.depth), transp_depth = get_transp_depth(ray.depth);
    const ivec<S> total_depth = diff_depth + spec_depth + refr_depth;
    const auto rand_dim = uvec<S>(RAND_DIM_BASE_COUNT + (total_depth + transp_depth) * RAND_DIM_BOUNCE_COUNT);

    const std::array<fvec<S>, 2> tex_rand =
        get_scrambled_2d_rand(rand_dim + unsigned(RAND_DIM_TEX), rand_hash, iteration - 1, rand_seq);

    const ivec<S> is_light_hit = simd_cast(inter.v >= 0.0f) & (inter.obj_index < 0);
    assert((is_light_hit & ray.mask).not_all_zeros());

    fvec<S> P[3] = {0.0f, 0.0f, 0.0f};
    UNROLLED_FOR(i, 3, { where(inter.v >= 0.0f, P[i]) = fmadd(inter.t, ray.d[i], ray.o[i]); })

    fvec<S> light_col[3] = {};
    Evaluate_LightColor(P, ray, is_light_hit, inter, sc.env, sc.lights, uint32_t(sc.li_indices.size()),
                        *static_cast<const Cpu::TexStorageRGBA *>(textures[0]), tex_rand.data(), light_col);
    if (cache_mode != eSpatialCacheMode::Update) {
        UNROLLED_FOR(i, 3, { light_col[i] = ray.c[i] * light_col[i]; })
    }

    const fvec<S> sum = light_col[0] + light_col[1] + light_col[2];
    UNROLLED_FOR(i, 3, {
        where(sum > limits[0], light_col[i]) = (light_col[i] * limits[0]) / max(sum, FLT_EPS);
        where(is_light_hit, out_rgba[i]) = light_col[i];
    })
    where(is_light_hit, out_rgba[3]) = 1.0f;
}

// VOID and SKY_DEFERRED: the surface body contributes nothing for these hits (the deferred color
// arrives later from the SKY_DEFERRED bucket's ShadeSky pass).
template <int S> void Ray::NS::ShadeZeroSample(fvec<S> out_rgba[4]) {
    out_rgba[0] = out_rgba[1] = out_rgba[2] = out_rgba[3] = {0.0f};
}

// One compiled variant of the primary shade loop per bucket: the packet loop + the image writes,
// calling the bucket-fixed shade body. Instantiated through the variant table below.
template <int S, int Bucket>
void Ray::NS::ShadePrimarySamples(const pass_settings_t &ps, Span<const hit_data_t<S>> inters,
                                  Span<const ray_data_t<S>> rays, Span<const uint32_t> mat_indices,
                                  Span<const float> mws, const uint32_t rand_seq[], const uint32_t rand_seed,
                                  const int iteration, const eSpatialCacheMode cache_mode, const scene_data_t &sc,
                                  const Cpu::TexStorageBase *const textures[], ray_data_t<S> *out_secondary_rays,
                                  int *out_secondary_rays_count, shadow_ray_t<S> *out_shadow_rays,
                                  int *out_shadow_rays_count, int img_w, float mix_factor, color_rgba_t *out_color,
                                  color_rgba_t *out_base_color, color_rgba_t *out_depth_normals) {
    const float limits[2] = {(ps.clamp_direct != 0.0f) ? 3.0f * ps.clamp_direct : FLT_MAX,
                             (ps.clamp_direct != 0.0f) ? 3.0f * ps.clamp_direct : FLT_MAX};
    for (int i = 0; i < inters.size(); ++i) {
        const ray_data_t<S> &r = rays[i];
        const hit_data_t<S> &inter = inters[i];

        fvec<S> col[4] = {}, base_color[4] = {}, depth_normal[4] = {};
        // the chain-aware key resolved Mix roots, so every bucket here has its compiled body
        if constexpr (Bucket == BUCKET_VOID || Bucket == BUCKET_SKY_DEFERRED) {
            ShadeZeroSample<S>(col);
        } else if constexpr (Bucket == BUCKET_SKY_SIMPLE) {
            ShadeSkySimpleSample<S>(ps, limits, cache_mode, inter, r, rand_seq, rand_seed, iteration, sc, textures,
                                    col);
        } else if constexpr (Bucket == BUCKET_AREA_LIGHT) {
            ShadeAreaLightSample<S>(limits, cache_mode, inter, r, rand_seq, rand_seed, iteration, sc, textures, col);
        } else {
            ShadeSurface<S, Bucket>(ps, limits, cache_mode, rand_seq, rand_seed, iteration, inter, r, i,
                                    mat_indices.data() + i * S, mws.data() + i * S, sc, textures, col,
                                    out_secondary_rays, out_secondary_rays_count, out_shadow_rays,
                                    out_shadow_rays_count, base_color, depth_normal);
        }

        const uvec<S> x = r.xy >> 16, y = r.xy & 0x0000FFFF;

        // TODO: match layouts!
        for (int j = 0; j < S; ++j) {
            if (r.mask[j]) {
                // clang-format off
                UNROLLED_FOR(k, 4, {
                    out_color[y[j] * img_w + x[j]].v[k] = col[k][j];
                })
                // clang-format on
                if (out_base_color) {
                    if (cache_mode != eSpatialCacheMode::Update) {
                        // see Ref::ShadePrimary: fold the running mean once, add this hit's feature_w portion
                        auto old_val = fvec4(out_base_color[y[j] * img_w + x[j]].v, vector_aligned);
                        old_val -= old_val * mix_factor;
                        auto new_val = fvec4{base_color[0][j], base_color[1][j], base_color[2][j], 0.0f};
                        const float norm_factor =
                            fmaxf(fmaxf(new_val.get<0>(), new_val.get<1>()), fmaxf(new_val.get<2>(), 1.0f));
                        new_val /= norm_factor;
                        new_val.set<3>(1.0f);
                        old_val += new_val * (base_color[3][j] * mix_factor);
                        old_val.store_to(out_base_color[y[j] * img_w + x[j]].v, vector_aligned);
                    } else {
                        UNROLLED_FOR(k, 3, { out_base_color[y[j] * img_w + x[j]].v[k] = base_color[k][j]; })
                    }
                }
                if (out_depth_normals) {
                    if (cache_mode != eSpatialCacheMode::Update) {
                        auto old_val = fvec4(out_depth_normals[y[j] * img_w + x[j]].v, vector_aligned);
                        old_val -= old_val * mix_factor;
                        // rgb is pre-scaled by feature_w*avg(fw) in ShadeSurface, w carries inter.t
                        old_val +=
                            fvec4{depth_normal[0][j], depth_normal[1][j], depth_normal[2][j], depth_normal[3][j]} *
                            mix_factor;
                        old_val.store_to(out_depth_normals[y[j] * img_w + x[j]].v, vector_aligned);
                    } else {
                        UNROLLED_FOR(k, 4, { out_depth_normals[y[j] * img_w + x[j]].v[k] = depth_normal[k][j]; })
                    }
                }
            }
        }
    }
}

// bucket -> compiled shade variant: the CPU twin of the per-bucket -DBUCKET shader permutations.
// Mix (slot 4) is empty: the chain-aware key resolves Mix roots; SKY_DEFERRED and VOID take the
// zero body, SKY_SIMPLE and AREA_LIGHT their own.
template <int S>
void Ray::NS::ShadePrimary(const pass_settings_t &ps, Span<const hit_data_t<S>> inters, Span<const ray_data_t<S>> rays,
                           const int bucket, Span<const uint32_t> mat_indices, Span<const float> mws,
                           const uint32_t rand_seq[], const uint32_t rand_seed, const int iteration,
                           const eSpatialCacheMode cache_mode, const scene_data_t &sc,
                           const Cpu::TexStorageBase *const textures[], ray_data_t<S> *out_secondary_rays,
                           int *out_secondary_rays_count, shadow_ray_t<S> *out_shadow_rays, int *out_shadow_rays_count,
                           int img_w, float mix_factor, color_rgba_t *out_color, color_rgba_t *out_base_color,
                           color_rgba_t *out_depth_normals) {
    static constexpr decltype(&ShadePrimarySamples<S, BUCKET_SKY_DEFERRED>) variants[NUM_SHADING_BUCKETS] = {
        &ShadePrimarySamples<S, int(eShadingNode::Diffuse)>,
        &ShadePrimarySamples<S, int(eShadingNode::Glossy)>,
        &ShadePrimarySamples<S, int(eShadingNode::Refractive)>,
        &ShadePrimarySamples<S, int(eShadingNode::Emissive)>,
        nullptr, // Mix never keys here: the chain-aware key resolves the root
        &ShadePrimarySamples<S, int(eShadingNode::Transparent)>,
        &ShadePrimarySamples<S, int(eShadingNode::Principled)>,
        &ShadePrimarySamples<S, BUCKET_SKY_DEFERRED>,
        &ShadePrimarySamples<S, BUCKET_AREA_LIGHT>,
        &ShadePrimarySamples<S, BUCKET_VOID>,
        &ShadePrimarySamples<S, BUCKET_SKY_SIMPLE>,
    };

    assert(bucket >= 0 && bucket < NUM_SHADING_BUCKETS && variants[bucket] != nullptr);
    variants[bucket](ps, inters, rays, mat_indices, mws, rand_seq, rand_seed, iteration, cache_mode, sc, textures,
                     out_secondary_rays, out_secondary_rays_count, out_shadow_rays, out_shadow_rays_count, img_w,
                     mix_factor, out_color, out_base_color, out_depth_normals);
}

template <int S, int Bucket>
void Ray::NS::ShadeSecondarySamples(const pass_settings_t &ps, const float clamp_direct,
                                    Span<const hit_data_t<S>> inters, Span<const ray_data_t<S>> rays,
                                    Span<const uint32_t> mat_indices, Span<const float> mws, const uint32_t rand_seq[],
                                    const uint32_t rand_seed, const int iteration, const eSpatialCacheMode cache_mode,
                                    const scene_data_t &sc, const Cpu::TexStorageBase *const textures[],
                                    ray_data_t<S> *out_secondary_rays, int *out_secondary_rays_count,
                                    shadow_ray_t<S> *out_shadow_rays, int *out_shadow_rays_count, int img_w,
                                    color_rgba_t *out_color, color_rgba_t *out_base_color,
                                    color_rgba_t *out_depth_normals) {
    const float limits[2] = {(clamp_direct != 0.0f) ? 3.0f * clamp_direct : FLT_MAX,
                             (ps.clamp_indirect != 0.0f) ? 3.0f * ps.clamp_indirect : FLT_MAX};
    const float mix_factor = 1.0f / float(iteration);
    for (int i = 0; i < inters.size(); ++i) {
        const ray_data_t<S> &r = rays[i];
        const hit_data_t<S> &inter = inters[i];

        fvec<S> col[4] = {}, base_color[4] = {}, depth_normal[4] = {};
        // the chain-aware key resolved Mix roots, so every bucket here has its compiled body
        if constexpr (Bucket == BUCKET_VOID || Bucket == BUCKET_SKY_DEFERRED) {
            ShadeZeroSample<S>(col);
        } else if constexpr (Bucket == BUCKET_SKY_SIMPLE) {
            ShadeSkySimpleSample<S>(ps, limits, cache_mode, inter, r, rand_seq, rand_seed, iteration, sc, textures,
                                    col);
        } else if constexpr (Bucket == BUCKET_AREA_LIGHT) {
            ShadeAreaLightSample<S>(limits, cache_mode, inter, r, rand_seq, rand_seed, iteration, sc, textures, col);
        } else {
            ShadeSurface<S, Bucket>(ps, limits, cache_mode, rand_seq, rand_seed, iteration, inter, r, i,
                                    mat_indices.data() + i * S, mws.data() + i * S, sc, textures, col,
                                    out_secondary_rays, out_secondary_rays_count, out_shadow_rays,
                                    out_shadow_rays_count, base_color, depth_normal);
        }

        const uvec<S> x = r.xy >> 16, y = r.xy & 0x0000FFFF;

        // TODO: match layouts!
        for (int j = 0; j < S; ++j) {
            if (r.mask[j]) {
                if (cache_mode != eSpatialCacheMode::Update) {
                    auto old_val = fvec4(out_color[y[j] * img_w + x[j]].v, vector_aligned);
                    old_val += fvec4(col[0][j], col[1][j], col[2][j], 0.0f);
                    old_val.store_to(out_color[y[j] * img_w + x[j]].v, vector_aligned);
                } else {
                    UNROLLED_FOR(k, 4, { out_color[y[j] * img_w + x[j]].v[k] = col[k][j]; })
                }
                const bool has_feature = base_color[3][j] > 0.0f;
                if (out_base_color) {
                    if (cache_mode != eSpatialCacheMode::Update) {
                        // guide features accumulate across the whole chain; primary hit folded (1-mf) already
                        if (has_feature) {
                            color_rgba_t &dst = out_base_color[y[j] * img_w + x[j]];
                            const float norm_factor =
                                fmaxf(fmaxf(fmaxf(base_color[0][j], base_color[1][j]), base_color[2][j]), 1.0f);
                            const float portion_w = base_color[3][j] * mix_factor;
                            UNROLLED_FOR(k, 3, { dst.v[k] += (base_color[k][j] / norm_factor) * portion_w; })
                            dst.v[3] += portion_w;
                        }
                    } else {
                        UNROLLED_FOR(k, 3, { out_base_color[y[j] * img_w + x[j]].v[k] = base_color[k][j]; })
                    }
                }
                if (out_depth_normals) {
                    if (cache_mode != eSpatialCacheMode::Update) {
                        if (has_feature) {
                            color_rgba_t &dst = out_depth_normals[y[j] * img_w + x[j]];
                            UNROLLED_FOR(k, 3, { dst.v[k] += depth_normal[k][j] * mix_factor; })
                        }
                    } else {
                        UNROLLED_FOR(k, 4, { out_depth_normals[y[j] * img_w + x[j]].v[k] = depth_normal[k][j]; })
                    }
                }
            }
        }
    }
}

template <int S>
void Ray::NS::ShadeSecondary(const pass_settings_t &ps, const float clamp_direct, Span<const hit_data_t<S>> inters,
                             Span<const ray_data_t<S>> rays, const int bucket, Span<const uint32_t> mat_indices,
                             Span<const float> mws, const uint32_t rand_seq[], const uint32_t rand_seed,
                             const int iteration, const eSpatialCacheMode cache_mode, const scene_data_t &sc,
                             const Cpu::TexStorageBase *const textures[], ray_data_t<S> *out_secondary_rays,
                             int *out_secondary_rays_count, shadow_ray_t<S> *out_shadow_rays,
                             int *out_shadow_rays_count, int img_w, color_rgba_t *out_color,
                             color_rgba_t *out_base_color, color_rgba_t *out_depth_normals) {
    static constexpr decltype(&ShadeSecondarySamples<S, BUCKET_SKY_DEFERRED>) variants[NUM_SHADING_BUCKETS] = {
        &ShadeSecondarySamples<S, int(eShadingNode::Diffuse)>,
        &ShadeSecondarySamples<S, int(eShadingNode::Glossy)>,
        &ShadeSecondarySamples<S, int(eShadingNode::Refractive)>,
        &ShadeSecondarySamples<S, int(eShadingNode::Emissive)>,
        nullptr, // Mix never keys here: the chain-aware key resolves the root
        &ShadeSecondarySamples<S, int(eShadingNode::Transparent)>,
        &ShadeSecondarySamples<S, int(eShadingNode::Principled)>,
        &ShadeSecondarySamples<S, BUCKET_SKY_DEFERRED>,
        &ShadeSecondarySamples<S, BUCKET_AREA_LIGHT>,
        &ShadeSecondarySamples<S, BUCKET_VOID>,
        &ShadeSecondarySamples<S, BUCKET_SKY_SIMPLE>,
    };

    assert(bucket >= 0 && bucket < NUM_SHADING_BUCKETS && variants[bucket] != nullptr);
    variants[bucket](ps, clamp_direct, inters, rays, mat_indices, mws, rand_seq, rand_seed, iteration, cache_mode, sc,
                     textures, out_secondary_rays, out_secondary_rays_count, out_shadow_rays, out_shadow_rays_count,
                     img_w, out_color, out_base_color, out_depth_normals);
}

template <int S>
void Ray::NS::ShadeSky(const pass_settings_t &ps, float limit, Span<const hit_data_t<S>> inters,
                       Span<const ray_data_t<S>> rays, const scene_data_t &sc, int iteration, int img_w,
                       color_rgba_t *out_color) {
    assert(inters.size() == rays.size());
    if (rays.empty()) {
        return;
    }

    // the range is the SKY_DEFERRED bucket: only its trailing pad packets are not deferred-sky rays
    const float env_map_rotation =
        is_indirect(rays[0].depth).template get<0>() ? sc.env.env_map_rotation : sc.env.back_map_rotation;

    const uint32_t rand_seed = Ref::hash(iteration);
    for (uint32_t i = 0, n = uint32_t(rays.size()); i < n; ++i) {
        const ray_data_t<S> &r = rays[i];
        const hit_data_t<S> &inter = inters[i];

        const uvec<S> x = (r.xy >> 16) & 0x0000ffff;
        const uvec<S> y = r.xy & 0x0000ffff;

        const uvec<S> px_hash = hash(r.xy);
        const uvec<S> rand_hash = hash_combine(px_hash, rand_seed);

        const ivec<S> mask =
            r.mask & simd_cast(inter.v < 0.0f) & simd_cast(r.cone_spread < sc.env.sky_map_spread_angle);
        assert(mask.not_all_zeros());

        const fvec<S> I[3] = {r.d[0] * cosf(env_map_rotation) - r.d[2] * sinf(env_map_rotation), r.d[1],
                              r.d[0] * sinf(env_map_rotation) + r.d[2] * cosf(env_map_rotation)};

        fvec<S> pdf_factor = -1.0f;
        where(get_total_depth(r.depth) < ps.max_total_depth, pdf_factor) =
#if USE_HIERARCHICAL_NEE
            1.0f / select(inter.u > 0.0f, inter.u, fvec<S>{FLT_EPS});
#else
            float(sc.li_indices.size());
#endif

        fvec<S> mis_weight = 1.0f;
#if USE_NEE
        const ivec<S> mis_mask =
            ivec<S>((sc.env.light_index != 0xffffffff) ? -1 : 0) & simd_cast(pdf_factor >= 0.0f) & mask;
        if (mis_mask.not_all_zeros()) {
            if (sc.env.qtree_levels) {
                const auto *qtree_mips = reinterpret_cast<const fvec4 *const *>(sc.env.qtree_mips);

                const fvec<S> light_pdf =
                    Evaluate_EnvQTree(env_map_rotation, qtree_mips, sc.env.qtree_levels, r.d) / pdf_factor;
                const fvec<S> bsdf_pdf = r.pdf;

                mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            } else {
                const fvec<S> light_pdf = 0.5f / (PI * pdf_factor);
                const fvec<S> bsdf_pdf = r.pdf;

                mis_weight = power_heuristic(bsdf_pdf, light_pdf);
            }
        }
#endif

        for (int j = 0; j < S; ++j) {
            if (!mask[j]) {
                continue;
            }

            const Ref::fvec4 _I = Ref::fvec4{I[0][j], I[1][j], I[2][j], 0.0f};

            Ref::fvec4 color = 0.0f;
            if (!sc.dir_lights.empty()) {
                for (const uint32_t li_index : sc.dir_lights) {
                    const light_t &l = sc.lights[li_index];

                    const Ref::fvec4 light_dir = {l.dir.dir[0], l.dir.dir[1], l.dir.dir[2], 0.0f};
                    Ref::fvec4 light_col = {l.col[0], l.col[1], l.col[2], 0.0f};
                    Ref::fvec4 light_col_point = light_col;
                    if (l.dir.tan_angle != 0.0f) {
                        const float radius = l.dir.tan_angle;
                        light_col_point *= (PI * radius * radius);
                    }
                    if (l.dir.angle < SKY_SUN_MIN_ANGLE) {
                        const float div = PI * tanf(SKY_SUN_MIN_ANGLE) * tanf(SKY_SUN_MIN_ANGLE);
                        light_col = light_col_point / div;
                    }

                    color += Ref::IntegrateScattering(sc.env.atmosphere,
                                                      Ref::fvec4{0.0f, sc.env.atmosphere.viewpoint_height, 0.0f, 0.0f},
                                                      _I, MAX_DIST, light_dir, l.dir.angle, light_col, light_col_point,
                                                      sc.sky_transmittance_lut, sc.sky_multiscatter_lut, rand_hash[j]);
                }
            } else if (sc.env.atmosphere.stars_brightness > 0.0f) {
                // Use fake lightsource (to light up the moon)
                const Ref::fvec4 light_dir = {0.0f, -1.0f, 0.0f, 0.0f},
                                 light_col = {144809.859f, 129443.617f, 127098.89f, 0.0f};

                color += Ref::IntegrateScattering(sc.env.atmosphere,
                                                  Ref::fvec4{0.0f, sc.env.atmosphere.viewpoint_height, 0.0f, 0.0f}, _I,
                                                  MAX_DIST, light_dir, 0.0f, light_col, light_col,
                                                  sc.sky_transmittance_lut, sc.sky_multiscatter_lut, rand_hash[j]);
            }

            color *= mis_weight[j];
            color *= Ref::fvec4{r.c[0][j], r.c[1][j], r.c[2][j], 0.0f};
            const float sum = hsum(color);
            if (sum > limit) {
                color *= (limit / sum);
            }

            out_color[y[j] * img_w + x[j]].v[0] += color[0];
            out_color[y[j] * img_w + x[j]].v[1] += color[1];
            out_color[y[j] * img_w + x[j]].v[2] += color[2];
            out_color[y[j] * img_w + x[j]].v[3] = 1.0f;
        }
    }
}

namespace Ray {
namespace NS {
force_inline fvec4 make_fvec3(const float *f) { return fvec4{f[0], f[1], f[2], 0.0f}; }

// TODO: Avoid duplication!
force_inline constexpr uint32_t hash_jenkins32(uint32_t a) {
    a = (a + 0x7ed55d16) + (a << 12);
    a = (a ^ 0xc761c23c) ^ (a >> 19);
    a = (a + 0x165667b1) + (a << 5);
    a = (a + 0xd3a2646c) ^ (a << 9);
    a = (a + 0xfd7046c5) + (a << 3);
    a = (a ^ 0xb55a4f09) ^ (a >> 16);
    return a;
}

force_inline uint32_t hash64(const uint64_t hash_key) {
    return hash_jenkins32(uint32_t((hash_key >> 0) & 0xffffffff)) ^
           hash_jenkins32(uint32_t((hash_key >> 32) & 0xffffffff));
}

void accumulate_cache_voxel(packed_cache_voxel_t &voxel, const fvec4 &r, const uint32_t sample_data) {
    const fvec4 rc = clamp(r, fvec4(0.0f), fvec4(RAD_CACHE_RADIANCE_CLAMP));
    const uvec4 data = uvec4(rc * RAD_CACHE_RADIANCE_SCALE);

    if (data.get<0>()) {
        Ray_InterlockedExchangeAdd(&voxel.v[0], data.get<0>());
    }
    if (data.get<1>()) {
        Ray_InterlockedExchangeAdd(&voxel.v[1], data.get<1>());
    }
    if (data.get<2>()) {
        Ray_InterlockedExchangeAdd(&voxel.v[2], data.get<2>());
    }
    if (sample_data) {
        Ray_InterlockedExchangeAdd(&voxel.v[3], sample_data);
    }
}

uint32_t calc_grid_level(const fvec4 &p, const cache_grid_params_t &params) {
    const float distance = length(make_fvec3(params.cam_pos_curr) - p);
    const float ret = Ray::clamp(floorf(Ray::log_base(distance, params.log_base) + HASH_GRID_LEVEL_BIAS), 1.0f,
                                 HASH_GRID_LEVEL_BIT_MASK);
    return uint32_t(ret);
}

ivec4 calc_grid_position_log(fvec4 p, const cache_grid_params_t &params) {
    p += HASH_GRID_POSITION_BIAS;

    const uint32_t grid_level = calc_grid_level(p, params);
    const float voxel_size = calc_voxel_size(grid_level, params);
    ivec4 grid_position = ivec4(floor(p / voxel_size));
    grid_position.set<3>(grid_level);
    return grid_position;
}

uint64_t compute_hash(const fvec4 &p, const fvec4 &n, const cache_grid_params_t &params) {
    const uvec4 grid_pos = uvec4(calc_grid_position_log(p, params));

    uint64_t hash_key =
        ((uint64_t(grid_pos.get<0>()) & HASH_GRID_POSITION_BIT_MASK) << (HASH_GRID_POSITION_BIT_COUNT * 0)) |
        ((uint64_t(grid_pos.get<1>()) & HASH_GRID_POSITION_BIT_MASK) << (HASH_GRID_POSITION_BIT_COUNT * 1)) |
        ((uint64_t(grid_pos.get<2>()) & HASH_GRID_POSITION_BIT_MASK) << (HASH_GRID_POSITION_BIT_COUNT * 2)) |
        ((uint64_t(grid_pos.get<3>()) & HASH_GRID_LEVEL_BIT_MASK) << (HASH_GRID_POSITION_BIT_COUNT * 3));

    if (HASH_GRID_USE_NORMALS) {
        const uint32_t normal_bits = (n.get<0>() + HASH_GRID_NORMAL_BIAS >= 0 ? 0 : 1) +
                                     (n.get<1>() + HASH_GRID_NORMAL_BIAS >= 0 ? 0 : 2) +
                                     (n.get<2>() + HASH_GRID_NORMAL_BIAS >= 0 ? 0 : 4);
        hash_key |= (uint64_t(normal_bits) << (HASH_GRID_POSITION_BIT_COUNT * 3 + HASH_GRID_LEVEL_BIT_COUNT));
    }

    return hash_key;
}

force_inline uint32_t hash_map_base_slot(const uint64_t hash_key) {
    const uint32_t hash = hash64(hash_key);
    const uint32_t slot = hash % HASH_GRID_CACHE_ENTRIES_COUNT;

    return std::min(slot, HASH_GRID_CACHE_ENTRIES_COUNT - HASH_GRID_HASH_MAP_BUCKET_SIZE);
}

bool hash_map_insert(Span<uint64_t> entries, const uint64_t hash_key, uint32_t &cache_entry) {
    const uint32_t base_slot = hash_map_base_slot(hash_key);
    for (uint32_t bucket_offset = 0; bucket_offset < HASH_GRID_HASH_MAP_BUCKET_SIZE; ++bucket_offset) {
        const uint64_t prev_hash_key =
            Ray_InterlockedCompareExchange64(&entries[base_slot + bucket_offset], hash_key, HASH_GRID_INVALID_HASH_KEY);
        if (prev_hash_key == HASH_GRID_INVALID_HASH_KEY || prev_hash_key == hash_key) {
            cache_entry = base_slot + bucket_offset;
            return true;
        }
    }
    return false;
}

bool hash_map_find(Span<const uint64_t> entries, const uint64_t hash_key, uint32_t &cache_entry,
                   uint32_t &bucket_offset) {
    const uint32_t base_slot = hash_map_base_slot(hash_key);
    for (bucket_offset = 0; bucket_offset < HASH_GRID_HASH_MAP_BUCKET_SIZE; ++bucket_offset) {
        const uint64_t stored_hash_key = entries[base_slot + bucket_offset];
        if (stored_hash_key == hash_key) {
            cache_entry = base_slot + bucket_offset;
            return true;
        }
    }
    return false;
}

uint32_t insert_entry(Span<uint64_t> entries, const fvec4 &p, const fvec4 &n, const cache_grid_params_t &params) {
    const uint64_t hash_key = compute_hash(p, n, params);
    uint32_t cache_entry = HASH_GRID_INVALID_CACHE_ENTRY;
    hash_map_insert(entries, hash_key, cache_entry);
    return cache_entry;
}

uint32_t find_entry(Span<const uint64_t> entries, const fvec4 &p, const fvec4 &n, const cache_grid_params_t &params) {
    const uint64_t hash_key = compute_hash(p, n, params);
    uint32_t cache_entry = HASH_GRID_INVALID_CACHE_ENTRY, collisions_count;
    hash_map_find(entries, hash_key, cache_entry, collisions_count);
    return cache_entry;
}

} // namespace NS
} // namespace Ray

template <int S>
void Ray::NS::SpatialCacheUpdate(const cache_grid_params_t &params, Span<const hit_data_t<S>> inters,
                                 Span<const ray_data_t<S>> rays, Span<cache_data_t> cache_data,
                                 const color_rgba_t radiance[], const color_rgba_t depth_normals[], int img_w,
                                 Span<uint64_t> entries, Span<packed_cache_voxel_t> voxels_curr) {
    for (int i = 0; i < int(inters.size()); ++i) {
        const ray_data_t<S> &r = rays[i];
        const hit_data_t<S> &inter = inters[i];

        const uvec<S> _x = (r.xy >> 16) & 0x0000ffff;
        const uvec<S> _y = r.xy & 0x0000ffff;

        const fvec<S> *I = r.d;
        const fvec<S> *ro = r.o;

        fvec<S> _P[3];
        UNROLLED_FOR(j, 3, { _P[j] = ro[j] + inter.t * I[j]; })

        // TODO: Optimize this!
        for (int j = 0; j < S; ++j) {
            if (r.mask[j] == 0) {
                continue;
            }

            const uint32_t x = _x[j];
            const uint32_t y = _y[j];

            const fvec4 P = {_P[0][j], _P[1][j], _P[2][j], 0.0f};
            const fvec4 N = fvec4{depth_normals[y * img_w + x].v};
            fvec4 rad = fvec4{radiance[y * img_w + x].v} * params.exposure;

            cache_data_t &cache = cache_data[y * (img_w / RAD_CACHE_DOWNSAMPLING_FACTOR) + x];
            cache.sample_weight[0][0] *= r.c[0][j];
            cache.sample_weight[0][1] *= r.c[1][j];
            cache.sample_weight[0][2] *= r.c[2][j];
            if (inter.v[j] < 0.0f || inter.obj_index[j] < 0 || cache.path_len == RAD_CACHE_PROPAGATION_DEPTH) {
                for (int k = 0; k < cache.path_len; ++k) {
                    rad *= make_fvec3(cache.sample_weight[k]);
                    if (cache.cache_entries[k] != HASH_GRID_INVALID_CACHE_ENTRY) {
                        accumulate_cache_voxel(voxels_curr[cache.cache_entries[k]], rad, 0);
                    }
                }
            } else {
                for (int k = cache.path_len; k > 0; --k) {
                    cache.cache_entries[k] = cache.cache_entries[k - 1];
                    memcpy(cache.sample_weight[k], cache.sample_weight[k - 1], 3 * sizeof(float));
                }

                cache.sample_weight[0][0] = cache.sample_weight[0][1] = cache.sample_weight[0][2] = 1.0f;
                cache.cache_entries[0] = insert_entry(entries, P, N, params);
                if (cache.cache_entries[0] != HASH_GRID_INVALID_CACHE_ENTRY) {
                    accumulate_cache_voxel(voxels_curr[cache.cache_entries[0]], rad, 1);
                }
                ++cache.path_len;

                for (int k = 1; k < cache.path_len; ++k) {
                    rad *= make_fvec3(cache.sample_weight[k]);
                    if (cache.cache_entries[k] != HASH_GRID_INVALID_CACHE_ENTRY) {
                        accumulate_cache_voxel(voxels_curr[cache.cache_entries[k]], rad, 0);
                    }
                }
            }
        }
    }
}

#undef sqr

#undef USE_NEE
#undef USE_PATH_TERMINATION
#undef FORCE_TEXTURE_LOD
#undef USE_STOCH_TEXTURE_FILTERING

#pragma warning(pop)
