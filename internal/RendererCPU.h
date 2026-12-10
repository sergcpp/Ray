#pragma once

#include <algorithm>
#include <chrono>
#include <functional>
#include <mutex>
#include <random>
#include <type_traits>

#include "../Log.h"
#include "../RendererBase.h"
#include "AtmosphereRef.h"
#include "CDFUtils.h"
#include "CoreRef.h"
#include "DenoiseRef.h"
#include "RadCacheRef.h"
#include "SceneCPU.h"
#include "ShadeRef.h"
#include "TonemapRef.h"
#include "UNetFilter.h"

#define DEBUG_ADAPTIVE_SAMPLING 0

namespace Ray {
int round_up(int v, int align);

void WritePFM(std::string_view base_name, const float values[], int w, int h, int channels);

namespace Ref {
class SIMDPolicy {
  public:
    using RayDataType = Ref::ray_data_t;
    using ShadowRayType = Ref::shadow_ray_t;
    using HitDataType = Ref::hit_data_t;
    using RayHashType = uint32_t;
    using tensor_t = float;     // the reference renderer keeps fp32 UNet tensors
    using unet_w_t = float;     // REF conv: fp32 weights/biases (no asm kernels)
    using unet_stage_t = float; // pass 0/13 staging buffer element type (always fp32 for REF)

    static constexpr int ray_lanes = 1; // one ray per shade slot (SIMD policies use the packet width)

  protected:
    static force_inline eRendererType type() { return eRendererType::Reference; }

    static force_inline void GeneratePrimaryRays(const camera_t &cam, const rect_t &r, int w, int h,
                                                 const uint32_t rand_seq[], const uint32_t rand_seed,
                                                 const float filter_table[], const int iteration,
                                                 const uint16_t required_samples[],
                                                 aligned_vector<Ref::ray_data_t> &out_rays,
                                                 aligned_vector<Ref::hit_data_t> &out_inters) {
        Ref::GeneratePrimaryRays(cam, r, w, h, rand_seq, rand_seed, filter_table, iteration, required_samples, out_rays,
                                 out_inters);
    }

    static force_inline void SampleMeshInTextureSpace(int iteration, int obj_index, int uv_layer, const mesh_t &mesh,
                                                      const mesh_instance_t &mi, const uint32_t *vtx_indices,
                                                      const vertex_t *vertices, const rect_t &r, int w, int h,
                                                      const uint32_t rand_seq[], aligned_vector<ray_data_t> &out_rays,
                                                      aligned_vector<hit_data_t> &out_inters) {
        Ref::SampleMeshInTextureSpace(iteration, obj_index, uv_layer, mesh, mi, vtx_indices, vertices, r, w, h,
                                      rand_seq, out_rays, out_inters);
    }

    static force_inline void IntersectScene(Span<ray_data_t> rays, int min_transp_depth, int max_transp_depth,
                                            const uint32_t rand_seq[], const uint32_t random_seed, const int iteration,
                                            const scene_data_t &sc, uint32_t root_index,
                                            const Cpu::TexStorageBase *const textures[], Span<hit_data_t> out_inter) {
        Ref::IntersectScene(rays, min_transp_depth, max_transp_depth, rand_seq, random_seed, iteration, sc, root_index,
                            textures, out_inter);
    }

    static force_inline void TraceRays(Span<ray_data_t> rays, int min_transp_depth, int max_transp_depth,
                                       const scene_data_t &sc, uint32_t node_index, bool trace_lights,
                                       const Cpu::TexStorageBase *const textures[], const uint32_t rand_seq[],
                                       const uint32_t random_seed, const int iteration, Span<hit_data_t> out_inter) {
        Ref::TraceRays(rays, min_transp_depth, max_transp_depth, sc, node_index, trace_lights, textures, rand_seq,
                       random_seed, iteration, out_inter);
    }

    static force_inline void TraceShadowRays(Span<const shadow_ray_t> rays, int max_transp_depth, float clamp_val,
                                             const scene_data_t &sc, uint32_t node_index, const uint32_t rand_seq[],
                                             const uint32_t random_seed, const int iteration,
                                             const Cpu::TexStorageBase *const textures[], int img_w,
                                             color_rgba_t *out_color) {
        Ref::TraceShadowRays(rays, max_transp_depth, clamp_val, sc, node_index, rand_seq, random_seed, iteration,
                             textures, img_w, out_color);
    }

    static force_inline int GatherRays(Span<const ray_data_t> rays, const uint32_t perm[], Span<ray_data_t> out_rays) {
        return Ref::GatherRays(rays, perm, out_rays);
    }

    static force_inline int GatherHits(Span<const hit_data_t> inters, const uint32_t perm[],
                                       Span<hit_data_t> out_inters) {
        return Ref::GatherHits(inters, perm, out_inters);
    }

    static force_inline void ComputeHitBuckets(Span<const hit_data_t> inters, Span<const ray_data_t> rays,
                                               eSpatialCacheMode cache_mode, const scene_data_t &sc,
                                               const Cpu::TexStorageBase *const textures[], const uint32_t rand_seq[],
                                               const uint32_t rand_seed, const int iteration, uint32_t out_keys[],
                                               float out_mix_weights[], uint32_t out_hist[], const uint32_t key_space) {
        Ref::ComputeHitBuckets(inters, rays, cache_mode, sc, textures, rand_seq, rand_seed, iteration,
                               {out_keys, uint32_t(rays.size())}, {out_mix_weights, uint32_t(rays.size())}, out_hist,
                               key_space);
    }

    static force_inline int SortRays_CPU(Span<const ray_data_t> rays, const float root_min[3], const float cell_size[3],
                                         uint32_t hash_values[], uint32_t scan_values[], ray_chunk_t chunks[],
                                         ray_chunk_t chunks_temp[]) {
        return Ref::SortRays_CPU(rays, root_min, cell_size, hash_values, scan_values, chunks, chunks_temp);
    }

    static force_inline int SortRays_GPU(Span<const ray_data_t> rays, const float root_min[3], const float cell_size[3],
                                         uint32_t hash_values[], int head_flags[], uint32_t scan_values[],
                                         ray_chunk_t chunks[], ray_chunk_t chunks_temp[], uint32_t skeleton[]) {
        return Ref::SortRays_GPU(rays, root_min, cell_size, hash_values, head_flags, scan_values, chunks, chunks_temp,
                                 skeleton);
    }

    static force_inline void
    ShadePrimary(const pass_settings_t &ps, Span<const hit_data_t> inters, Span<const ray_data_t> rays, int bucket,
                 Span<const uint32_t> mat_indices, Span<const float> mix_weights, const uint32_t rand_seq[],
                 const uint32_t rand_seed, const int iteration, const eSpatialCacheMode cache_mode,
                 const scene_data_t &sc, const Cpu::TexStorageBase *const textures[], ray_data_t *out_secondary_rays,
                 int *out_secondary_rays_count, shadow_ray_t *out_shadow_rays, int *out_shadow_rays_count, int img_w,
                 float mix_factor, color_rgba_t *out_color, color_rgba_t *out_base_color,
                 color_rgba_t *out_depth_normal) {
        Ref::ShadePrimary(ps, inters, rays, bucket, mat_indices, mix_weights, rand_seq, rand_seed, iteration,
                          cache_mode, sc, textures, out_secondary_rays, out_secondary_rays_count, out_shadow_rays,
                          out_shadow_rays_count, img_w, mix_factor, out_color, out_base_color, out_depth_normal);
    }

    static force_inline void ShadeSecondary(const pass_settings_t &ps, const float clamp_direct,
                                            Span<const hit_data_t> inters, Span<const ray_data_t> rays, int bucket,
                                            Span<const uint32_t> mat_indices, Span<const float> mix_weights,
                                            const uint32_t rand_seq[], const uint32_t rand_seed, const int iteration,
                                            const eSpatialCacheMode cache_mode, const scene_data_t &sc,
                                            const Cpu::TexStorageBase *const textures[], ray_data_t *out_secondary_rays,
                                            int *out_secondary_rays_count, shadow_ray_t *out_shadow_rays,
                                            int *out_shadow_rays_count, int img_w, color_rgba_t *out_color,
                                            color_rgba_t *out_base_color, color_rgba_t *out_depth_normal) {
        Ref::ShadeSecondary(ps, clamp_direct, inters, rays, bucket, mat_indices, mix_weights, rand_seq, rand_seed,
                            iteration, cache_mode, sc, textures, out_secondary_rays, out_secondary_rays_count,
                            out_shadow_rays, out_shadow_rays_count, img_w, out_color, out_base_color, out_depth_normal);
    }

    static force_inline void ShadeSkyPrimary(const pass_settings_t &ps, Span<const hit_data_t> inters,
                                             Span<const ray_data_t> rays, const scene_data_t &sc, const int iteration,
                                             const int img_w, color_rgba_t *out_color) {
        Ref::ShadeSkyPrimary(ps, inters, rays, sc, iteration, img_w, out_color);
    }

    static force_inline void ShadeSkySecondary(const pass_settings_t &ps, const float clamp_direct,
                                               Span<const hit_data_t> inters, Span<const ray_data_t> rays,
                                               const scene_data_t &sc, const int iteration, const int img_w,
                                               color_rgba_t *out_color) {
        Ref::ShadeSkySecondary(ps, clamp_direct, inters, rays, sc, iteration, img_w, out_color);
    }

    static force_inline void SpatialCacheUpdate(const cache_grid_params_t &params, Span<const hit_data_t> inters,
                                                Span<const ray_data_t> rays, Span<cache_data_t> cache_data,
                                                const color_rgba_t radiance[], const color_rgba_t depth_normals[],
                                                int img_w, Span<uint64_t> entries,
                                                Span<packed_cache_voxel_t> voxels_curr) {
        Ref::SpatialCacheUpdate(params, inters, rays, cache_data, radiance, depth_normals, img_w, entries, voxels_curr);
    }

    template <int InChannels, int OutChannels, int OutPxPitch = OutChannels, ePostOp PostOp = ePostOp::None,
              eActivation Activation = eActivation::ReLU>
    static force_inline void Convolution3x3(const float data[], const rect_t &rect, const int w, const int h,
                                            const int stride, const float weights[], const float biases[],
                                            float output[], const int output_stride) {
        Ref::Convolution3x3<InChannels, OutChannels, OutPxPitch, PostOp, Activation>(data, rect, w, h, stride, weights,
                                                                                     biases, output, output_stride);
    }

    template <int InChannels1, int InChannels2, int InChannels3, int PxPitch, int OutChannels,
              ePreOp PreOp1 = ePreOp::None, ePreOp PreOp2 = ePreOp::None, ePreOp PreOp3 = ePreOp::None,
              ePostOp PostOp = ePostOp::None, eActivation Activation = eActivation::ReLU>
    static force_inline void Convolution3x3(const float data1[], const float data2[], const float data3[],
                                            const rect_t &rect, const int in_w, const int in_h, const int w,
                                            const int h, const int stride, const float weights[], const float biases[],
                                            float output[], const int output_stride,
                                            aligned_vector<float, 64> &temp_data) {
        Ref::Convolution3x3<InChannels1, InChannels2, InChannels3, PxPitch, OutChannels, PreOp1, PreOp2, PreOp3, PostOp,
                            Activation>(data1, data2, data3, rect, in_w, in_h, w, h, stride, weights, biases, output,
                                        output_stride, temp_data);
    }

    template <int InChannels1, int InChannels2, int OutChannels, ePreOp PreOp1 = ePreOp::None,
              ePostOp PostOp = ePostOp::None, eActivation Activation = eActivation::ReLU>
    static force_inline void ConvolutionConcat3x3(const float data1[], const float data2[], const rect_t &rect,
                                                  const int w, const int h, const int stride1, const int stride2,
                                                  const float weights[], const float biases[], float output[],
                                                  const int output_stride) {
        Ref::ConvolutionConcat3x3<InChannels1, InChannels2, OutChannels, PreOp1, PostOp, Activation>(
            data1, data2, rect, w, h, stride1, stride2, weights, biases, output, output_stride);
    }

    template <int InChannels1, int InChannels2, int InChannels3, int InChannels4, int PxPitch2, int OutChannels,
              ePreOp PreOp1 = ePreOp::None, ePreOp PreOp2 = ePreOp::None, ePreOp PreOp3 = ePreOp::None,
              ePreOp PreOp4 = ePreOp::None, ePostOp PostOp = ePostOp::None, eActivation Activation = eActivation::ReLU>
    static force_inline void ConvolutionConcat3x3(const float data1[], const float data2[], const float data3[],
                                                  const float data4[], const rect_t &rect, const int w, const int h,
                                                  const int w2, const int h2, const int stride1, const int stride2,
                                                  const float weights[], const float biases[], float output[],
                                                  const int output_stride, aligned_vector<float, 64> &temp_data) {
        Ref::ConvolutionConcat3x3<InChannels1, InChannels2, InChannels3, InChannels4, PxPitch2, OutChannels, PreOp1,
                                  PreOp2, PreOp3, PreOp4, PostOp, Activation>(data1, data2, data3, data4, rect, w, h,
                                                                              w2, h2, stride1, stride2, weights, biases,
                                                                              output, output_stride, temp_data);
    }

    static force_inline void ClearBorders(const rect_t &rect, int w, int h, bool downscaled, int out_channels,
                                          float output[]) {
        Ref::ClearBorders(rect, w, h, downscaled, out_channels, output);
    }
};
} // namespace Ref
namespace Cpu {
template <typename SIMDPolicy> class Renderer : public RendererBase, private SIMDPolicy {
    ILog *log_;

    bool use_tex_compression_, use_spatial_cache_, sort_rays_gpu_;
    aligned_vector<color_rgba_t, 16> full_buf_, half_buf_, base_color_buf_, depth_normals_buf_, temp_buf_, final_buf_,
        raw_filtered_buf_;
    std::vector<uint16_t> required_samples_;

    std::mutex mtx_;

    stats_t stats_ = {0};
    unsigned long long denoise_span_start_us_ = ~0ull, denoise_span_end_us_ = 0;
    int w_ = 0, h_ = 0;

    ePixelFilter filter_table_filter_ = ePixelFilter(-1);
    float filter_table_width_ = 0.0f;
    std::vector<float> filter_table_;
    void UpdateFilterTable(ePixelFilter filter, float filter_width);

    Ref::tonemap_params_t tonemap_params_;
    float variance_threshold_ = 0.0f;

    std::vector<cache_data_t> temp_cache_data_;

    aligned_vector<float, 64> unet_weights_;
    aligned_vector<uint16_t, 64> unet_weights16_; // f16 conv consumers (NEON asm kernels or C++ f16 kernels)
    unet_weight_offsets_t unet_offsets_;
    bool unet_alias_memory_ = true;
    using tensor_t = typename SIMDPolicy::tensor_t; // fp32 or fp16 per policy (SIMDPolicyBase::tensor_t)
    using unet_w_t = typename SIMDPolicy::unet_w_t; // conv weights+biases element type
    aligned_vector<tensor_t, 64> unet_tensors_heap_;
    struct {
        tensor_t *encConv0 = nullptr;
        tensor_t *pool1 = nullptr;
        tensor_t *pool2 = nullptr;
        tensor_t *pool3 = nullptr;
        tensor_t *pool4 = nullptr;
        tensor_t *enc_conv5a = nullptr;
        tensor_t *upsample4 = nullptr;
        tensor_t *dec_conv4a = nullptr;
        tensor_t *upsample3 = nullptr;
        tensor_t *dec_conv3a = nullptr;
        tensor_t *upsample2 = nullptr;
        tensor_t *dec_conv2a = nullptr;
        tensor_t *upsample1 = nullptr;
        tensor_t *dec_conv1a = nullptr;
        tensor_t *dec_conv1b = nullptr;
    } unet_tensors_;
    SmallVector<int, 16> unet_alias_dependencies_[UNetFilterPasses];
    void UpdateUNetFilterMemory();

    // The CPU run-compression sort is the default; the GPU head-flag form also needs lane-sized scratch
    template <typename PD>
    void SortSecondaryRays(PD &p, Span<const typename SIMDPolicy::RayDataType> rays, const float root_min[3],
                           const float cell_size[3]) const {
        if (sort_rays_gpu_) {
            // head_flags/skeleton are one entry per ray lane: the bound scan_values/chunks are already sized to
            p.head_flags.resize(p.scan_values.size());
            p.skeleton.resize(p.scan_values.size());
            SIMDPolicy::SortRays_GPU(rays, root_min, cell_size, &p.hash_values[0], &p.head_flags[0], &p.scan_values[0],
                                     &p.chunks[0], &p.chunks_temp[0], &p.skeleton[0]);
        } else {
            SIMDPolicy::SortRays_CPU(rays, root_min, cell_size, &p.hash_values[0], &p.scan_values[0], &p.chunks[0],
                                     &p.chunks_temp[0]);
        }
    }

    // Bucket keys + fetch order per (bucket, key) cell, padded to whole ray packets: pad slots fetch the
    // neutral packet appended here. offsets[] and the return value are in packets, like the shade's spans.
    template <typename PD>
    uint32_t BuildBuckets(PD &p, aligned_vector<typename SIMDPolicy::RayDataType> &rays,
                          aligned_vector<typename SIMDPolicy::HitDataType> &inters, const scene_data_t &sc,
                          uint32_t active_pkts, eSpatialCacheMode cache_mode, const uint32_t rand_seq[],
                          const uint32_t rand_seed, const int iteration, const Cpu::TexStorageBase *const textures[],
                          uint32_t offsets[NUM_SHADING_BUCKETS + 1]) {
        constexpr uint32_t lanes = uint32_t(SIMDPolicy::ray_lanes);
        // One neutral pad slot right behind the active run: the padded run's length is only known after the
        // key pass, so the scratch grows again below.
        const uint32_t pad_slot = active_pkts;
        if (rays.size() < pad_slot + 1) {
            rays.resize(pad_slot + 1);
        }
        if (inters.size() < pad_slot + 1) {
            inters.resize(pad_slot + 1);
        }
        // mask 0 shades nothing; keyed as a miss (v < 0) with a unit direction so the sky-simple body takes
        // its env path and a material body returns before the material walk instead of shading a fake hit.
        rays[pad_slot] = typename SIMDPolicy::RayDataType{};
        rays[pad_slot].d[2] = -1.0f;
        inters[pad_slot] = typename SIMDPolicy::HitDataType{};
        inters[pad_slot].v = -1.0f;
        const uint32_t sentinel = pad_slot * lanes; // first lane of the shared pad slot

        const uint32_t active_lanes = active_pkts * lanes;
        // only the sentinel source is read outside the active range: every pad entry points at it
        p.bucket_keys.resize(active_lanes + lanes);
        std::fill(p.bucket_keys.begin() + active_lanes, p.bucket_keys.end(), 0u); // pad slots key as mat 0
        p.bucket_key_mws.resize(active_lanes + lanes);
        std::fill(p.bucket_key_mws.begin() + active_lanes, p.bucket_key_mws.end(), 1.0f);
        // The (bucket, key) counter grid - key is a material index; the non-material buckets all key 0.
        const uint32_t key_space = uint32_t(sc.material_buckets.size()) + 1;
        assert(key_space <= (1u << 14) && "material keys must fit the 14-bit tri_materials packing");
        p.bucket_hist.assign(NUM_SHADING_BUCKETS * key_space, 0u);
        // Each non-empty grid cell is padded up to a whole packet, so the perm needs at most (lanes - 1)
        // extra lanes per cell - a bound set by the scene's key count, not by the ray count.
        p.bucket_perm.resize(active_lanes + (lanes - 1) * NUM_SHADING_BUCKETS * key_space);
        // the counting pass only adds into the grid, like the GPU counter buffer
        SIMDPolicy::ComputeHitBuckets({inters.data(), active_pkts}, {rays.data(), active_pkts}, cache_mode, sc,
                                      textures, rand_seq, rand_seed, iteration, p.bucket_keys.data(),
                                      p.bucket_key_mws.data(), p.bucket_hist.data(), key_space);
        Ref::BuildBucketPermutation({p.bucket_keys.data(), active_lanes}, p.bucket_hist.data(), key_space,
                                    {p.bucket_perm.data(), p.bucket_perm.size()}, offsets, lanes, sentinel);
        for (int b = 0; b <= NUM_SHADING_BUCKETS; ++b) {
            offsets[b] /= lanes; // perm stays lane-granular, the shade ranges are packet-granular
        }
        // the Update pass runs no deferred-sky range, so its key must never produce that bucket
        assert(cache_mode != eSpatialCacheMode::Update ||
               offsets[BUCKET_SKY_DEFERRED] == offsets[BUCKET_SKY_DEFERRED + 1]);
        // the chain-aware key resolves Mix roots, so the Mix bucket must stay empty
        assert(offsets[int(eShadingNode::Mix)] == offsets[int(eShadingNode::Mix) + 1]);

        const uint32_t gathered_pkts = offsets[NUM_SHADING_BUCKETS];
        // A padded run is longer than its source run and the sort stage gathers it back into these
        // buffers, so the ray/hit scratch keeps the high-water mark of the runs any stage can produce.
        if (rays.size() < gathered_pkts + 1) {
            rays.resize(gathered_pkts + 1);
        }
        if (inters.size() < gathered_pkts + 1) {
            inters.resize(gathered_pkts + 1);
        }
        // padded ranges hold a few more packets than the original run: keep the shade outputs sized for them
        if (p.secondary_rays.size() < gathered_pkts) {
            p.secondary_rays.resize(gathered_pkts);
        }
        if (p.shadow_rays.size() < gathered_pkts) {
            p.shadow_rays.resize(gathered_pkts);
        }
        // the sort scratch is sized off the ray scratch and the primary rect: the sort writes one
        // scan_values entry per lane of the (padded, so longer) run it sorts
        if (p.scan_values.size() < rays.size() * lanes) {
            p.scan_values.resize(rays.size() * lanes);
            p.chunks.resize(rays.size() * lanes);
            p.chunks_temp.resize(rays.size() * lanes);
        }
        if (p.hash_values.size() < rays.size()) {
            p.hash_values.resize(rays.size());
        }

        p.gathered_rays.resize(gathered_pkts);
        p.gathered_hits.resize(gathered_pkts);
        // GatherRays stops at the first all-mask-off output packet: if a bucket range held a whole pad
        // packet, the hit gather (no such early exit) would desync from the ray gather. See the pad-slot key.
        [[maybe_unused]] const int ray_pkts = SIMDPolicy::GatherRays({rays.data(), rays.size()}, p.bucket_perm.data(),
                                                                     {p.gathered_rays.data(), gathered_pkts});
        assert(ray_pkts == int(gathered_pkts));
        SIMDPolicy::GatherHits({inters.data(), inters.size()}, p.bucket_perm.data(),
                               {p.gathered_hits.data(), gathered_pkts});
        p.gathered_mat.resize(gathered_pkts * lanes);
        p.gathered_mw.resize(gathered_pkts * lanes);
        for (uint32_t j = 0, n = gathered_pkts * lanes; j < n; ++j) {
            p.gathered_mat[j] = p.bucket_keys[p.bucket_perm[j]] & MATERIAL_INDEX_BITS;
            p.gathered_mw[j] = p.bucket_key_mws[p.bucket_perm[j]];
        }

        return gathered_pkts;
    }

  public:
    Renderer(const settings_t &s, ILog *log);

    eRendererType type() const override { return SIMDPolicy::type(); }

    ILog *log() const override { return log_; }

    std::string_view device_name() const override { return "CPU"; }

    bool is_spatial_caching_enabled() const override { return use_spatial_cache_; }

    std::pair<int, int> size() const override { return std::pair{w_, h_}; }

    color_data_rgba_t get_pixels_ref() const override { return {final_buf_.data(), w_}; }
    color_data_rgba_t get_raw_pixels_ref() const override { return {raw_filtered_buf_.data(), w_}; }
    color_data_rgba_t get_aux_pixels_ref(const eAUXBuffer buf) const override {
        if (buf == eAUXBuffer::BaseColor) {
            return {base_color_buf_.data(), w_};
        } else if (buf == eAUXBuffer::DepthNormals) {
            return color_data_rgba_t{depth_normals_buf_.data(), w_};
        } else if (buf == eAUXBuffer::Variance) {
            return color_data_rgba_t{temp_buf_.data(), w_};
        }
        return {};
    }

    const shl1_data_t *get_sh_data_ref() const override { return nullptr; }

    void Resize(const int w, const int h) override {
        if (w_ != w || h_ != h) {
            full_buf_.assign(w * h, {});
            full_buf_.shrink_to_fit();
            half_buf_.assign(w * h, {});
            half_buf_.shrink_to_fit();
            base_color_buf_.assign(w * h, {});
            base_color_buf_.shrink_to_fit();
            depth_normals_buf_.assign(w * h, {});
            depth_normals_buf_.shrink_to_fit();
            required_samples_.assign(w * h, 0xffff);
            required_samples_.shrink_to_fit();
            temp_buf_.assign(w * h, {});
            temp_buf_.shrink_to_fit();
            final_buf_.assign(w * h, {});
            final_buf_.shrink_to_fit();
            raw_filtered_buf_.assign(w * h, {});
            raw_filtered_buf_.shrink_to_fit();

            if (use_spatial_cache_) {
                temp_cache_data_.assign((w / RAD_CACHE_DOWNSAMPLING_FACTOR) * (h / RAD_CACHE_DOWNSAMPLING_FACTOR), {});
                temp_cache_data_.shrink_to_fit();
            }

            w_ = w;
            h_ = h;

            UpdateUNetFilterMemory();
        }
    }

    void Clear(const color_rgba_t &c) override {
        full_buf_.assign(w_ * h_, c);
        half_buf_.assign(w_ * h_, c);
        required_samples_.assign(w_ * h_, 0xffff);
    }

    SceneBase *CreateScene() override;
    void RenderScene(const SceneBase &scene, RegionContext &region) override;
    void DenoiseImage(const RegionContext &region) override;
    void DenoiseImage(int pass, const RegionContext &region) override;

    void UpdateSpatialCache(const SceneBase &scene, RegionContext &region) override;
    void ResolveSpatialCache(const SceneBase &scene,
                             const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) override;
    void ResetSpatialCache(const SceneBase &scene,
                           const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) override;

    void GetStats(stats_t &st) override { st = stats_; }
    void ResetStats() override {
        stats_ = {0};
        denoise_span_start_us_ = ~0ull;
        denoise_span_end_us_ = 0;
    }

    unet_filter_properties_t
    InitUNetFilter(bool alias_memory,
                   const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) override;
};
} // namespace Cpu
namespace Ref {
using Renderer = Cpu::Renderer<Ref::SIMDPolicy>;
}
} // namespace Ray

namespace Ray::Cpu {
template <typename SIMDPolicy> struct PassData {
    aligned_vector<typename SIMDPolicy::RayDataType> primary_rays;
    aligned_vector<typename SIMDPolicy::RayDataType> secondary_rays;
    aligned_vector<typename SIMDPolicy::ShadowRayType> shadow_rays;
    aligned_vector<typename SIMDPolicy::HitDataType> intersections;

    aligned_vector<color_rgba_t, 16> temp_final_buf;
    aligned_vector<color_rgba_t, 16> variance_buf;
    aligned_vector<color_rgba_t, 16> filtered_variance_buf;
    aligned_vector<color_rgba_t, 16> feature_buf1, feature_buf2;
    aligned_vector<typename SIMDPolicy::unet_stage_t, 64>
        temp_data; // pass 0/13 UNet staging (float, or f16 in C++ f16 mode)

    aligned_vector<typename SIMDPolicy::RayHashType> hash_values;
    std::vector<int> head_flags;
    std::vector<uint32_t> scan_values;

    std::vector<uint32_t> bucket_keys; // (bucket << BUCKET_KEY_SHIFT) | material (or light) key
    std::vector<uint32_t> bucket_hist; // (bucket * key_space + key) counter grid, the GPU counter-buffer twin
    std::vector<uint32_t> bucket_perm; // fetch order inside a bucket: perm[dest] = source lane index
    aligned_vector<typename SIMDPolicy::RayDataType> gathered_rays; // bucket-permuted shade input
    aligned_vector<typename SIMDPolicy::HitDataType> gathered_hits;
    aligned_vector<uint32_t, 64> gathered_mat; // material key per gathered lane (key pass, not the shade body)
    std::vector<float> bucket_key_mws;         // chain weight per keyed lane (only Mix-rooted lanes resolve != 1)
    aligned_vector<float, 64> gathered_mw;     // chain weight per gathered lane

    std::vector<ray_chunk_t> chunks, chunks_temp;
    std::vector<uint32_t> skeleton;
};

template <typename SIMDPolicy> PassData<SIMDPolicy> &get_per_thread_pass_data() {
    static thread_local PassData<SIMDPolicy> per_thread_pass_data;
    return per_thread_pass_data;
}

} // namespace Ray::Cpu

template <typename SIMDPolicy>
Ray::Cpu::Renderer<SIMDPolicy>::Renderer(const settings_t &s, ILog *log)
    : log_(log), use_tex_compression_(s.use_tex_compression), use_spatial_cache_(s.use_spatial_cache),
      sort_rays_gpu_(s.sort_rays_gpu) {
    log->Info("============================================================================");
    log->Info("Compression  is %s", use_tex_compression_ ? "enabled" : "disabled");
    log->Info("SpatialCache is %s", use_spatial_cache_ ? "enabled" : "disabled");
    log->Info("============================================================================");

    Resize(s.w, s.h);

#if 0 // Prepare GGX energy compensation LUTs
    float ggx_E[32][32] = {};
    std::string ggx_E_str;

    float ggx_Eavg[32] = {};
    std::string ggx_Eavg_str;

    static const int SampleCountSqrt = 128;
    float eavg_accum[32] = {};
    for (int y = 0; y < 32; ++y) {
        ggx_E_str += "{ ";
        for (int x = 0; x < 32; ++x) {
            const float rough = Ref::clamp(float(x) / 31.0f, 0.001f, 1.0f);
            const float ndotv = Ref::clamp(float(y) / 31.0f, 0.001f, 1.0f);

            const Ref::fvec2 alpha = Ref::sqr(rough);

            float result = 0.0f;
            for (int j = 0; j < SampleCountSqrt; ++j) {
                for (int i = 0; i < SampleCountSqrt; ++i) {
                    const Ref::fvec2 rand = {(i + 0.5f) / SampleCountSqrt, (j + 0.5f) / SampleCountSqrt};

                    const Ref::fvec4 T = Ref::fvec4{1.0f, 0.0f, 0.0f, 0.0f};
                    const Ref::fvec4 B = Ref::fvec4{0.0f, 1.0f, 0.0f, 0.0f};
                    const Ref::fvec4 N = Ref::fvec4{0.0f, 0.0f, 1.0f, 0.0f};
                    const Ref::fvec4 I = -Ref::fvec4{sqrtf(1.0f - sqr(ndotv)), 0.0f, ndotv, 0.0f};

                    Ref::fvec4 V;
                    Ref::fvec4 res = Ref::Sample_GGXSpecular_BSDF(T, B, N, I, alpha, 0.99f, 0.04f, Ref::fvec4{1.0f},
                                                                  Ref::fvec4{1.0f}, rand, 0.0f, Ref::fvec4{0.0f},
                                                                  Ref::fvec4{0.0f}, false, V);
                    if (res.get<3>() > 0.0f) {
                        res /= res.get<3>();
                        result += res.get<0>();
                    }
                }
            }
            ggx_E[y][x] = Ref::clamp(result / (SampleCountSqrt * SampleCountSqrt), 0.0f, 1.0f);

            ggx_E_str += std::to_string(ggx_E[y][x]);
            ggx_E_str += "f, ";

            // Eavg(rough) = 2 * Integral[0,1] E(ndotv, rough) * ndotv d(ndotv) (Kulla & Conty), reusing the
            // E(ndotv, rough) samples computed above on the same ndotv grid instead of a separate MC pass.
            eavg_accum[x] += 2.0f * ndotv * ggx_E[y][x];
        }
        ggx_E_str += "},\n";
    }
    for (int x = 0; x < 32; ++x) {
        ggx_Eavg[x] = Ref::clamp(eavg_accum[x] / 32.0f, 0.0f, 1.0f);

        ggx_Eavg_str += std::to_string(ggx_Eavg[x]);
        ggx_Eavg_str += "f, ";
    }

    float ggx_E_glass[16][16][16] = {}, ggx_E_glass_inv[16][16][16];
    std::string ggx_E_glass_str, ggx_E_glass_inv_str;

    float ggx_Eavg_glass[16][16] = {}, ggx_Eavg_glass_inv[16][16] = {};
    std::string ggx_Eavg_glass_str, ggx_Eavg_glass_inv_str;

    for (int z = 0; z < 16; ++z) {
        const float sqrt_f0 = sqr(Ref::clamp(float(z) / 15.0f, 0.0001f, 0.99f));
        const float ior = (1.0f + sqrt_f0) / (1.0f - sqrt_f0);

        // Eavg(rough, z) = 2 * Integral[0,1] E(ndotv, rough, z) * ndotv d(ndotv) (Kulla & Conty),
        // reusing the E(ndotv, rough, z) samples computed below on the same ndotv grid.
        float eavg_accum[16] = {}, eavg_accum_inv[16] = {};

        ggx_E_glass_str += "{\n";
        ggx_E_glass_inv_str += "{\n";
        for (int y = 0; y < 16; ++y) {
            ggx_E_glass_str += "    { ";
            ggx_E_glass_inv_str += "    { ";
            for (int x = 0; x < 16; ++x) {
                const float rough = Ref::clamp(float(x) / 15.0f, 0.001f, 1.0f);
                const float ndotv = Ref::clamp(float(y) / 15.0f, 0.001f, 1.0f);

                const Ref::fvec2 alpha = Ref::sqr(rough);

                float result = 0.0f, result_inv = 0.0f;
                for (int j = 0; j < SampleCountSqrt; ++j) {
                    for (int i = 0; i < SampleCountSqrt; ++i) {
                        const Ref::fvec2 rand = {(i + 0.5f) / SampleCountSqrt, (j + 0.5f) / SampleCountSqrt};

                        const Ref::fvec4 T = Ref::fvec4{1.0f, 0.0f, 0.0f, 0.0f};
                        const Ref::fvec4 B = Ref::fvec4{0.0f, 1.0f, 0.0f, 0.0f};
                        const Ref::fvec4 N = Ref::fvec4{0.0f, 0.0f, 1.0f, 0.0f};
                        const Ref::fvec4 I = -Ref::fvec4{sqrtf(1.0f - sqr(ndotv)), 0.0f, ndotv, 0.0f};

                        // NOTE: Fresnel split for reflection/refraction is already accounted inside of sampling
                        // functions

                        Ref::fvec4 V;
                        Ref::fvec4 F =
                            Ref::Sample_GGXRefractionSpecular_BSDF(T, B, N, I, alpha, ior, Ref::sqr(sqrt_f0),
                                                                   Ref::fvec4{1.0f}, Ref::fvec4{1.0f}, rand, false, V);
                        if (F.get<3>() > 0.0f) {
                            F /= F.get<3>();
                            result += F.get<0>();
                        }

                        F = Ref::Sample_GGXRefraction_BSDF(T, B, N, I, alpha, 1.0f / ior, Ref::fvec4{1.0f}, rand, true,
                                                           false, V);
                        if (F.get<3>() > 0.0f) {
                            F /= F.get<3>();
                            result += F.get<0>();
                        }

                        //

                        const float inv_ior = 1.0f / ior;
                        const float f0 = Ref::sqr((inv_ior - 1.0f) / (inv_ior + 1.0f));
                        F = Ref::Sample_GGXRefractionSpecular_BSDF(T, B, N, I, alpha, inv_ior, f0, Ref::fvec4{1.0f},
                                                                   Ref::fvec4{1.0f}, rand, false, V);
                        if (F.get<3>() > 0.0f) {
                            F /= F.get<3>();
                            result_inv += F.get<0>();
                        }

                        F = Ref::Sample_GGXRefraction_BSDF(T, B, N, I, alpha, 1.0f / inv_ior, Ref::fvec4{1.0f}, rand,
                                                           true, false, V);
                        if (F.get<3>() > 0.0f) {
                            F /= F.get<3>();
                            result_inv += F.get<0>();
                        }
                    }
                }
                ggx_E_glass[z][y][x] = Ref::saturate(result / (SampleCountSqrt * SampleCountSqrt));
                ggx_E_glass_inv[z][y][x] = Ref::saturate(result_inv / (SampleCountSqrt * SampleCountSqrt));

                ggx_E_glass_str += std::to_string(ggx_E_glass[z][y][x]);
                ggx_E_glass_str += "f, ";
                ggx_E_glass_inv_str += std::to_string(ggx_E_glass_inv[z][y][x]);
                ggx_E_glass_inv_str += "f, ";

                eavg_accum[x] += 2.0f * ndotv * ggx_E_glass[z][y][x];
                eavg_accum_inv[x] += 2.0f * ndotv * ggx_E_glass_inv[z][y][x];
            }
            ggx_E_glass_str += "},\n";
            ggx_E_glass_inv_str += "},\n";
        }
        ggx_E_glass_str += "},\n";
        ggx_E_glass_inv_str += "},\n";

        ggx_Eavg_glass_str += "{ ";
        ggx_Eavg_glass_inv_str += "{ ";
        for (int x = 0; x < 16; ++x) {
            ggx_Eavg_glass[z][x] = Ref::saturate(eavg_accum[x] / 16.0f);
            ggx_Eavg_glass_inv[z][x] = Ref::saturate(eavg_accum_inv[x] / 16.0f);

            ggx_Eavg_glass_str += std::to_string(ggx_Eavg_glass[z][x]);
            ggx_Eavg_glass_str += "f, ";
            ggx_Eavg_glass_inv_str += std::to_string(ggx_Eavg_glass_inv[z][x]);
            ggx_Eavg_glass_inv_str += "f, ";
        }
        ggx_Eavg_glass_str += "},\n";
        ggx_Eavg_glass_inv_str += "},\n";
    }
#endif
}

template <typename SIMDPolicy> Ray::SceneBase *Ray::Cpu::Renderer<SIMDPolicy>::CreateScene() {
    const bool use_wide_bvh = (type() != eRendererType::Reference);
    const bool use_compact_bvh = (type() != eRendererType::Reference);
    return new Cpu::Scene(log_, use_wide_bvh, use_compact_bvh, use_tex_compression_, use_spatial_cache_);
}

template <typename SIMDPolicy>
void Ray::Cpu::Renderer<SIMDPolicy>::RenderScene(const SceneBase &scene, RegionContext &region) {
    using namespace std::chrono;

    const auto &s = dynamic_cast<const Cpu::Scene &>(scene);

    std::shared_lock<std::shared_timed_mutex> scene_lock(s.mtx_);

    const camera_t &cam = s.cams_[s.current_cam()._index];
    const float cam_exposure = std::pow(2.0f, cam.exposure);

    ++region.iteration;

    cache_grid_params_t cache_grid_params;
    memcpy(cache_grid_params.cam_pos_curr, cam.origin, 3 * sizeof(float));
    cache_grid_params.exposure = cam_exposure;

    const scene_data_t sc_data = {s.env_,
                                  s.mesh_instances_.empty() ? nullptr : &s.mesh_instances_[0],
                                  s.meshes_.empty() ? nullptr : &s.meshes_[0],
                                  s.vtx_indices_.empty() ? nullptr : &s.vtx_indices_[0],
                                  s.vertices_.empty() ? nullptr : &s.vertices_[0],
                                  s.nodes_.empty() ? nullptr : &s.nodes_[0],
                                  s.wnodes_.empty() ? nullptr : &s.wnodes_[0],
                                  s.cwnodes_.empty() ? nullptr : &s.cwnodes_[0],
                                  s.leaf_prims_.empty() ? nullptr : &s.leaf_prims_[0],
                                  s.tris_.empty() ? nullptr : &s.tris_[0],
                                  s.tri_indices_.empty() ? nullptr : &s.tri_indices_[0],
                                  s.mtris_.data(),
                                  s.tri_materials_.empty() ? nullptr : &s.tri_materials_[0],
                                  s.materials_.empty() ? nullptr : &s.materials_[0],
                                  {s.material_buckets_},
                                  {s.lights_.data(), s.lights_.capacity()},
                                  {s.li_indices_},
                                  {s.dir_lights_},
                                  s.visible_lights_count_,
                                  s.blocker_lights_count_,
                                  {s.light_nodes_},
                                  {s.light_cwnodes_},
                                  {s.light_leaf_prims_},
                                  {s.sky_transmittance_lut_},
                                  {s.sky_multiscatter_lut_},
                                  cache_grid_params,
                                  {s.spatial_cache_entries_},
                                  {s.spatial_cache_voxels_prev_}};

    const uint32_t tlas_root = s.tlas_root_;

    float root_min[3], root_max[3], cell_size[3];
    s.GetBounds(root_min, root_max);
    for (int i = 0; i < 3; ++i) {
        cell_size[i] = (root_max[i] - root_min[i]) / 255;
    }

    const rect_t &rect = region.rect();

    { // Check filter table
        // TODO: Skip locking here
        std::lock_guard<std::mutex> _(mtx_);
        if (cam.filter != filter_table_filter_ || cam.filter_width != filter_table_width_) {
            UpdateFilterTable(cam.filter, cam.filter_width);
            filter_table_filter_ = cam.filter;
            filter_table_width_ = cam.filter_width;
        }
    }

    PassData<SIMDPolicy> &p = get_per_thread_pass_data<SIMDPolicy>();

    // make sure we will not use stale values
    get_per_thread_BCCache<1>().Invalidate();
    get_per_thread_BCCache<2>().Invalidate();
    get_per_thread_BCCache<4>().Invalidate();

    const auto time_start = high_resolution_clock::now();
    time_point<high_resolution_clock> time_after_ray_gen;

    const uint32_t *rand_seq = __pmj02_samples;
    const uint32_t rand_seed = Ref::hash((region.iteration - 1) / RAND_SAMPLES_COUNT);

    if (cam.type != eCamType::Geo) {
        SIMDPolicy::GeneratePrimaryRays(cam, rect, w_, h_, rand_seq, rand_seed, filter_table_.data(), region.iteration,
                                        required_samples_.data(), p.primary_rays, p.intersections);

        time_after_ray_gen = high_resolution_clock::now();

        if (tlas_root != 0xffffffff) {
            SIMDPolicy::TraceRays(p.primary_rays, cam.pass_settings.min_transp_depth,
                                  cam.pass_settings.max_transp_depth, sc_data, tlas_root, false, s.tex_storages_,
                                  rand_seq, rand_seed, region.iteration, p.intersections);
        }
    } else {
        const mesh_instance_t &mi = sc_data.mesh_instances[cam.mi_index];
        SIMDPolicy::SampleMeshInTextureSpace(region.iteration, int(cam.mi_index), int(cam.uv_index),
                                             sc_data.meshes[mi.mesh_index], mi, sc_data.vtx_indices, sc_data.vertices,
                                             rect, w_, h_, rand_seq, p.primary_rays, p.intersections);

        time_after_ray_gen = high_resolution_clock::now();
    }

    // factor used to compute incremental average
    const float mix_factor = 1.0f / float(region.iteration);

    const auto time_after_prim_trace = high_resolution_clock::now();

    p.secondary_rays.resize(p.primary_rays.size());
    p.shadow_rays.resize(p.primary_rays.size());

    int secondary_rays_count = 0, shadow_rays_count = 0;

    const eSpatialCacheMode cache_mode = use_spatial_cache_ ? eSpatialCacheMode::Query : eSpatialCacheMode::None;

    constexpr uint32_t lanes = uint32_t(SIMDPolicy::ray_lanes);

    uint32_t bucket_offsets[NUM_SHADING_BUCKETS + 1];
    const uint32_t prim_gathered_pkts =
        BuildBuckets(p, p.primary_rays, p.intersections, sc_data, uint32_t(p.primary_rays.size()), cache_mode, rand_seq,
                     rand_seed, region.iteration, s.tex_storages_, bucket_offsets);
    const Span<typename SIMDPolicy::HitDataType> prim_shade_inters{p.gathered_hits.data(), prim_gathered_pkts};
    const Span<typename SIMDPolicy::RayDataType> prim_shade_rays{p.gathered_rays.data(), prim_gathered_pkts};
    for (int bi = 0; bi < NUM_SHADING_BUCKETS; ++bi) {
        const uint32_t b0 = bucket_offsets[bi], b1 = bucket_offsets[bi + 1];
        if (b0 == b1) {
            continue;
        }
        SIMDPolicy::ShadePrimary(cam.pass_settings, prim_shade_inters.subspan(b0, b1 - b0),
                                 prim_shade_rays.subspan(b0, b1 - b0), bi,
                                 Span<const uint32_t>{p.gathered_mat.data() + b0 * lanes, (b1 - b0) * lanes},
                                 Span<const float>{p.gathered_mw.data() + b0 * lanes, (b1 - b0) * lanes}, rand_seq,
                                 rand_seed, region.iteration, cache_mode, sc_data, s.tex_storages_,
                                 &p.secondary_rays[0], &secondary_rays_count, &p.shadow_rays[0], &shadow_rays_count, w_,
                                 mix_factor, temp_buf_.data(), base_color_buf_.data(), depth_normals_buf_.data());
        if (bi == BUCKET_SKY_DEFERRED) {
            // sky is just a bucket: its deferred pass runs in-place over the contiguous range
            SIMDPolicy::ShadeSkyPrimary(cam.pass_settings, prim_shade_inters.subspan(b0, b1 - b0),
                                        prim_shade_rays.subspan(b0, b1 - b0), sc_data, region.iteration, w_,
                                        temp_buf_.data());
        }
    }

    const auto time_after_prim_shade = high_resolution_clock::now();

    SIMDPolicy::TraceShadowRays(Span<typename SIMDPolicy::ShadowRayType>{p.shadow_rays.data(), shadow_rays_count},
                                cam.pass_settings.max_transp_depth, cam.pass_settings.clamp_direct, sc_data, tlas_root,
                                rand_seq, rand_seed, region.iteration, s.tex_storages_, w_, temp_buf_.data());

    const auto time_after_prim_shadow = high_resolution_clock::now();
    duration<double, std::micro> secondary_sort_time{}, secondary_trace_time{}, secondary_shade_time{},
        secondary_shadow_time{};

    p.hash_values.resize(p.primary_rays.size());
    // sized off the ray scratch as well as the rect: the bucketized shade stage emits a padded
    // (longer) run, and the sort writes one scan_values entry per lane of the run it sorts
    const uint32_t lane_bound = std::max(uint32_t(round_up(rect.w, 4) * round_up(rect.h, 4)),
                                         uint32_t(p.primary_rays.size()) * uint32_t(SIMDPolicy::ray_lanes));
    p.scan_values.resize(lane_bound);
    p.chunks.resize(lane_bound);
    p.chunks_temp.resize(lane_bound);

    for (int bounce = 1; bounce <= cam.pass_settings.max_total_depth && secondary_rays_count; ++bounce) {
        const auto time_secondary_sort_start = high_resolution_clock::now();

        SortSecondaryRays(p, Span<const typename SIMDPolicy::RayDataType>{&p.secondary_rays[0], secondary_rays_count},
                          root_min, cell_size);

        // the gather materializes the sorted order in p.primary_rays - the previous generation, dead by now
        secondary_rays_count = SIMDPolicy::GatherRays(
            Span<const typename SIMDPolicy::RayDataType>{&p.secondary_rays[0], secondary_rays_count}, &p.scan_values[0],
            Span<typename SIMDPolicy::RayDataType>{&p.primary_rays[0], secondary_rays_count});

#if 0 // debug hash values
        static std::vector<fvec3> color_table;
        if (color_table.empty()) {
            for (int i = 0; i < 1024; i++) {
                color_table.emplace_back(float(rand()) / RAND_MAX, float(rand()) / RAND_MAX, float(rand()) / RAND_MAX);
            }
        }

        for (int i = 0; i < secondary_rays_count; i++) {
            const auto &r = p.primary_rays[i];

            const int x = r.id.x;
            const int y = r.id.y;

            const fvec3 &c = color_table[hash(p.hash_values[p.scan_values[i]]) % 1024];

            color_rgba_t col = { c[0], c[1], c[2], 1.0f };
            temp_buf_.SetPixel(x, y, col);
        }
#endif

        const auto time_secondary_trace_start = high_resolution_clock::now();

        for (int i = 0; i < secondary_rays_count; i++) {
            p.intersections[i] = {};
        }

        SIMDPolicy::TraceRays(Span<typename SIMDPolicy::RayDataType>{p.primary_rays.data(), secondary_rays_count},
                              cam.pass_settings.min_transp_depth, cam.pass_settings.max_transp_depth, sc_data,
                              tlas_root, true, s.tex_storages_, rand_seq, rand_seed, region.iteration, p.intersections);

        const auto time_secondary_shade_start = high_resolution_clock::now();

        int rays_count = secondary_rays_count;
        secondary_rays_count = shadow_rays_count = 0;

        // Use direct clamping value only for the first intersection with lightsource
        const float clamp_direct = (bounce == 1) ? cam.pass_settings.clamp_direct : cam.pass_settings.clamp_indirect;

        uint32_t sec_bucket_offsets[NUM_SHADING_BUCKETS + 1];
        const uint32_t sec_gathered_pkts =
            BuildBuckets(p, p.primary_rays, p.intersections, sc_data, uint32_t(rays_count), cache_mode, rand_seq,
                         rand_seed, region.iteration, s.tex_storages_, sec_bucket_offsets);
        const Span<typename SIMDPolicy::HitDataType> sec_shade_inters{p.gathered_hits.data(), sec_gathered_pkts};
        const Span<typename SIMDPolicy::RayDataType> sec_shade_rays{p.gathered_rays.data(), sec_gathered_pkts};
        for (int bi = 0; bi < NUM_SHADING_BUCKETS; ++bi) {
            const uint32_t b0 = sec_bucket_offsets[bi], b1 = sec_bucket_offsets[bi + 1];
            if (b0 == b1) {
                continue;
            }
            SIMDPolicy::ShadeSecondary(cam.pass_settings, clamp_direct, sec_shade_inters.subspan(b0, b1 - b0),
                                       sec_shade_rays.subspan(b0, b1 - b0), bi,
                                       Span<const uint32_t>{p.gathered_mat.data() + b0 * lanes, (b1 - b0) * lanes},
                                       Span<const float>{p.gathered_mw.data() + b0 * lanes, (b1 - b0) * lanes},
                                       rand_seq, rand_seed, region.iteration, cache_mode, sc_data, s.tex_storages_,
                                       &p.secondary_rays[0], &secondary_rays_count, &p.shadow_rays[0],
                                       &shadow_rays_count, w_, temp_buf_.data(), base_color_buf_.data(),
                                       depth_normals_buf_.data());
            if (bi == BUCKET_SKY_DEFERRED) {
                // sky is just a bucket: its deferred pass runs in-place over the contiguous range
                SIMDPolicy::ShadeSkySecondary(cam.pass_settings, clamp_direct, sec_shade_inters.subspan(b0, b1 - b0),
                                              sec_shade_rays.subspan(b0, b1 - b0), sc_data, region.iteration, w_,
                                              temp_buf_.data());
            }
        }

        const auto time_secondary_shadow_start = high_resolution_clock::now();

        SIMDPolicy::TraceShadowRays(Span<typename SIMDPolicy::ShadowRayType>{p.shadow_rays.data(), shadow_rays_count},
                                    cam.pass_settings.max_transp_depth, cam.pass_settings.clamp_indirect, sc_data,
                                    tlas_root, rand_seq, rand_seed, region.iteration, s.tex_storages_, w_,
                                    temp_buf_.data());

        const auto time_secondary_shadow_end = high_resolution_clock::now();
        secondary_sort_time += duration<double, std::micro>{time_secondary_trace_start - time_secondary_sort_start};
        secondary_trace_time += duration<double, std::micro>{time_secondary_shade_start - time_secondary_trace_start};
        secondary_shade_time += duration<double, std::micro>{time_secondary_shadow_start - time_secondary_shade_start};
        secondary_shadow_time += duration<double, std::micro>{time_secondary_shadow_end - time_secondary_shadow_start};
    }

    scene_lock.unlock();

    Ref::tonemap_params_t tonemap_params;
    tonemap_params.view_transform = cam.view_transform;
    tonemap_params.inv_gamma = (1.0f / cam.gamma);

    Ref::fvec4 exposure = cam_exposure;
    exposure.set<3>(1.0f);

    const float variance_threshold =
        region.iteration > cam.pass_settings.min_samples
            ? 0.5f * cam.pass_settings.variance_threshold * cam.pass_settings.variance_threshold
            : 0.0f;

    {
        std::lock_guard<std::mutex> _(mtx_);

        stats_.time_primary_ray_gen_us +=
            (unsigned long long)duration<double, std::micro>{time_after_ray_gen - time_start}.count();
        stats_.time_primary_trace_us +=
            (unsigned long long)duration<double, std::micro>{time_after_prim_trace - time_after_ray_gen}.count();
        stats_.time_primary_shade_us +=
            (unsigned long long)duration<double, std::micro>{time_after_prim_shade - time_after_prim_trace}.count();
        stats_.time_primary_shadow_us +=
            (unsigned long long)duration<double, std::micro>{time_after_prim_shadow - time_after_prim_shade}.count();
        stats_.time_secondary_sort_us += (unsigned long long)secondary_sort_time.count();
        stats_.time_secondary_trace_us += (unsigned long long)secondary_trace_time.count();
        stats_.time_secondary_shade_us += (unsigned long long)secondary_shade_time.count();
        stats_.time_secondary_shadow_us += (unsigned long long)secondary_shadow_time.count();

        tonemap_params_ = tonemap_params;
        variance_threshold_ = variance_threshold;
    }

    const bool is_class_a = popcount(uint32_t(region.iteration - 1) & 0xaaaaaaaa) & 1;
    const float half_mix_factor = 1.0f / float((region.iteration + 1) / 2);
    for (int y = rect.y; y < rect.y + rect.h; ++y) {
        for (int x = rect.x; x < rect.x + rect.w; ++x) {
            if (required_samples_[y * w_ + x] < region.iteration) {
                continue;
            }

            const auto new_val = Ref::fvec4{temp_buf_[y * w_ + x].v, Ref::vector_aligned} * exposure;
            // accumulate full buffer
            Ref::fvec4 cur_val_full = {full_buf_[y * w_ + x].v, Ref::vector_aligned};
            cur_val_full += (new_val - cur_val_full) * mix_factor;
            cur_val_full.store_to(full_buf_[y * w_ + x].v, Ref::vector_aligned);
            if (is_class_a) {
                // accumulate half buffer
                Ref::fvec4 cur_val_half = {half_buf_[y * w_ + x].v, Ref::vector_aligned};
                cur_val_half += (new_val - cur_val_half) * half_mix_factor;
                cur_val_half.store_to(half_buf_[y * w_ + x].v, Ref::vector_aligned);
            }
        }
    }

    for (int y = rect.y; y < rect.y + rect.h; ++y) {
        for (int x = rect.x; x < rect.x + rect.w; ++x) {
            auto full_val = Ref::fvec4{full_buf_[y * w_ + x].v, Ref::vector_aligned};
            auto half_val = Ref::fvec4{half_buf_[y * w_ + x].v, Ref::vector_aligned};

            // Store as denosed result until DenoiseImage method will be called
            full_val.store_to(raw_filtered_buf_[y * w_ + x].v, Ref::vector_aligned);

            const Ref::fvec4 tonemapped_res = Tonemap(tonemap_params, full_val);
            tonemapped_res.store_to(final_buf_[y * w_ + x].v, Ref::vector_aligned);

            const Ref::fvec4 p1 = reversible_tonemap(max(2.0f * full_val - half_val, 0.0f));
            const Ref::fvec4 p2 = reversible_tonemap(half_val);

            const Ref::fvec4 variance = 0.5f * (p1 - p2) * (p1 - p2);
            variance.store_to(temp_buf_[y * w_ + x].v, Ref::vector_aligned);

#if DEBUG_ADAPTIVE_SAMPLING
            if (cam.pass_settings.variance_threshold != 0.0f && required_samples_[y * w_ + x] >= region.iteration &&
                (region.iteration % 5) == 0) {
                final_buf_[y * w_ + x].v[0] = 1.0f;
                full_buf_[y * w_ + x].v[0] = 1.0f;
            }
#endif

            if (simd_cast(variance >= variance_threshold).not_all_zeros()) {
                required_samples_[y * w_ + x] = region.iteration + 1;
            }
        }
    }
}

template <typename SIMDPolicy> void Ray::Cpu::Renderer<SIMDPolicy>::DenoiseImage(const RegionContext &region) {
    using namespace std::chrono;
    const auto denoise_start = high_resolution_clock::now();

    const rect_t &rect = region.rect();

    // TODO: determine radius precisely!
    const int EXT_RADIUS = 8;
    const rect_t rect_ext = {rect.x - EXT_RADIUS, rect.y - EXT_RADIUS, rect.w + 2 * EXT_RADIUS,
                             rect.h + 2 * EXT_RADIUS};

    PassData<SIMDPolicy> &p = get_per_thread_pass_data<SIMDPolicy>();
    p.temp_final_buf.resize(rect_ext.w * rect_ext.h);
    p.variance_buf.resize(rect_ext.w * rect_ext.h);
    p.filtered_variance_buf.resize(rect_ext.w * rect_ext.h);
    p.feature_buf1.resize(rect_ext.w * rect_ext.h);
    p.feature_buf2.resize(rect_ext.w * rect_ext.h);

#define FETCH_FINAL_BUF(_x, _y)                                                                                        \
    Ref::fvec4(full_buf_[std::min(std::max(_y, 0), h_ - 1) * w_ + std::min(std::max(_x, 0), w_ - 1)].v,                \
               Ref::vector_aligned)
#define FETCH_VARIANCE(_x, _y)                                                                                         \
    Ref::fvec4(temp_buf_[std::min(std::max(_y, 0), h_ - 1) * w_ + std::min(std::max(_x, 0), w_ - 1)].v,                \
               Ref::vector_aligned)

    static const float GaussWeights[] = {0.2270270270f, 0.1945945946f, 0.1216216216f, 0.0540540541f, 0.0162162162f};

    for (int y = 0; y < rect_ext.h; ++y) {
        const int yy = rect_ext.y + y;
        for (int x = 0; x < rect_ext.w; ++x) {
            const int xx = rect_ext.x + x;
            const Ref::fvec4 center_col = reversible_tonemap(FETCH_FINAL_BUF(xx, yy));
            center_col.store_to(p.temp_final_buf[y * rect_ext.w + x].v, Ref::vector_aligned);

            const Ref::fvec4 center_val = FETCH_VARIANCE(xx, yy);

            Ref::fvec4 res = center_val * GaussWeights[0];
            UNROLLED_FOR(i, 4, {
                res += FETCH_VARIANCE(xx - i + 1, yy) * GaussWeights[i + 1];
                res += FETCH_VARIANCE(xx + i + 1, yy) * GaussWeights[i + 1];
            })

            res = max(res, center_val);
            res.store_to(p.variance_buf[y * rect_ext.w + x].v, Ref::vector_aligned);
        }
    }

#undef FETCH_VARIANCE
#undef FETCH_FINAL_BUF

#define FETCH_BASE_COLOR(_x, _y)                                                                                       \
    base_color_buf_[std::min(std::max(_y, 0), h_ - 1) * w_ + std::min(std::max(_x, 0), w_ - 1)]
#define FETCH_DEPTH_NORMALS(_x, _y)                                                                                    \
    depth_normals_buf_[std::min(std::max(_y, 0), h_ - 1) * w_ + std::min(std::max(_x, 0), w_ - 1)]

    for (int y = 4; y < rect_ext.h - 4; ++y) {
        for (int x = 4; x < rect_ext.w - 4; ++x) {
            const Ref::fvec4 center_val = {p.variance_buf[(y + 0) * rect_ext.w + x].v, Ref::vector_aligned};

            Ref::fvec4 res = center_val * GaussWeights[0];
            UNROLLED_FOR(i, 4, {
                res += Ref::fvec4(p.variance_buf[(y - i + 1) * rect_ext.w + x].v, Ref::vector_aligned) *
                       GaussWeights[i + 1];
                res += Ref::fvec4(p.variance_buf[(y + i + 1) * rect_ext.w + x].v, Ref::vector_aligned) *
                       GaussWeights[i + 1];
            })

            res = max(res, center_val);
            res.store_to(p.filtered_variance_buf[y * rect_ext.w + x].v, Ref::vector_aligned);

            p.feature_buf1[y * rect_ext.w + x] = FETCH_BASE_COLOR(rect_ext.x + x, rect_ext.y + y);
            p.feature_buf2[y * rect_ext.w + x] = FETCH_DEPTH_NORMALS(rect_ext.x + x, rect_ext.y + y);
        }
    }

#undef FETCH_BASE_COLOR
#undef FETCH_DEPTH_NORMALS

    Ref::tonemap_params_t tonemap_params;
    float variance_threshold;

    {
        std::lock_guard<std::mutex> _(mtx_);
        tonemap_params = tonemap_params_;
        variance_threshold = variance_threshold_;
    }

    for (int y = 0; y < rect.h; ++y) {
        const int yy = rect.y + y;
        for (int x = 0; x < rect.w; ++x) {
            const int xx = rect.x + x;

            const Ref::fvec4 variance = {p.filtered_variance_buf[(y + EXT_RADIUS) * rect_ext.w + (x + EXT_RADIUS)].v,
                                         Ref::vector_aligned};
            if (simd_cast(variance >= variance_threshold).not_all_zeros()) {
                required_samples_[yy * w_ + xx] = region.iteration + 1;
            }
        }
    }

    const int NLM_WINDOW_SIZE = 7;
    const int NLM_NEIGHBORHOOD_SIZE = 3;

    static_assert(EXT_RADIUS >= (NLM_WINDOW_SIZE - 1) / 2 + (NLM_NEIGHBORHOOD_SIZE - 1) / 2, "!");

    Ref::JointNLMFilter<NLM_WINDOW_SIZE, NLM_NEIGHBORHOOD_SIZE>(
        p.temp_final_buf.data(), rect_t{EXT_RADIUS, EXT_RADIUS, rect.w, rect.h}, rect_ext.w, 1.0f, 0.45f,
        p.filtered_variance_buf.data(), !p.feature_buf1.empty() ? p.feature_buf1.data() : nullptr, 64.0f,
        !p.feature_buf2.empty() ? p.feature_buf2.data() : nullptr, 32.0f, rect, w_, raw_filtered_buf_.data());

    for (int y = rect.y; y < rect.y + rect.h; ++y) {
        for (int x = rect.x; x < rect.x + rect.w; ++x) {
            auto col = Ref::fvec4(raw_filtered_buf_[y * w_ + x].v, Ref::vector_aligned);
            col = Ref::reversible_tonemap_invert(col);
            col.store_to(raw_filtered_buf_[y * w_ + x].v, Ref::vector_aligned);
            col = Tonemap(tonemap_params, col);
            col.store_to(final_buf_[y * w_ + x].v, Ref::vector_aligned);
        }
    }

    const auto denoise_end = high_resolution_clock::now();

    {
        std::lock_guard<std::mutex> _(mtx_);
        stats_.time_denoise_us += (unsigned long long)duration<double, std::micro>{denoise_end - denoise_start}.count();
        const auto start_us =
            (unsigned long long)duration<double, std::micro>{denoise_start.time_since_epoch()}.count();
        const auto end_us = (unsigned long long)duration<double, std::micro>{denoise_end.time_since_epoch()}.count();
        denoise_span_start_us_ = std::min(denoise_span_start_us_, start_us);
        denoise_span_end_us_ = std::max(denoise_span_end_us_, end_us);
        if (denoise_span_end_us_ > denoise_span_start_us_) {
            stats_.time_denoise_span_us = denoise_span_end_us_ - denoise_span_start_us_;
        }
    }
}

template <typename SIMDPolicy>
void Ray::Cpu::Renderer<SIMDPolicy>::DenoiseImage(const int pass, const RegionContext &region) {
    using namespace std::chrono;
    const auto denoise_start = high_resolution_clock::now();

    const int w_rounded = round_up(w_, 16);
    const int h_rounded = round_up(h_, 16);

    rect_t r = region.rect();
    assert((r.x & 1) == 0 && (r.y & 1) == 0);
    assert((r.x + r.w == w_ || (r.w & 1) == 0) && (r.y + r.h == h_ || (r.h & 1) == 0));
    if (pass < 15) {
        r.w = round_up(r.w, 16);
        r.h = round_up(r.h, 16);
    }

    PassData<SIMDPolicy> &p = get_per_thread_pass_data<SIMDPolicy>();

    // NEON asm kernels consume the f16 weights+bias mirror packed in InitUNetFilter (GPU parity)
    const unet_w_t *weights;
    if constexpr (std::is_same_v<unet_w_t, uint16_t>)
        weights = unet_weights16_.data();
    else
        weights = unet_weights_.data();
    const unet_weight_offsets_t *offsets = &unet_offsets_;

    switch (pass) {
    case 0: {
        SIMDPolicy::template Convolution3x3<3, 3, 3, 4, 32, ePreOp::HDRTransfer, ePreOp::None,
                                            ePreOp::PositiveNormalize>(
            &full_buf_[0].v[0], &base_color_buf_[0].v[0], &depth_normals_buf_[0].v[0], r, w_, h_, w_rounded, h_rounded,
            w_, &weights[offsets->enc_conv0_weight], &weights[offsets->enc_conv0_bias],
            unet_tensors_.encConv0 + (w_rounded + 3) * 32, w_rounded + 2, p.temp_data);
        SIMDPolicy::ClearBorders(r, w_rounded, h_rounded, false, 32, unet_tensors_.encConv0);
        break;
    }
    case 1: {
        SIMDPolicy::template Convolution3x3<32, 32, 32, Ray::ePostOp::Downsample>(
            unet_tensors_.encConv0 + (w_rounded + 3) * 32, r, w_rounded, h_rounded, w_rounded + 2,
            &weights[offsets->enc_conv1_weight], &weights[offsets->enc_conv1_bias],
            unet_tensors_.pool1 + (w_rounded / 2 + 3) * 32, w_rounded / 2 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded, h_rounded, true, 32, unet_tensors_.pool1);
        break;
    }
    case 2: {
        r.x = r.x / 2;
        r.y = r.y / 2;
        r.w = (r.w + 1) / 2;
        r.h = (r.h + 1) / 2;
        SIMDPolicy::template Convolution3x3<32, 48, 48, Ray::ePostOp::Downsample>(
            unet_tensors_.pool1 + (w_rounded / 2 + 3) * 32, r, w_rounded / 2, h_rounded / 2, w_rounded / 2 + 2,
            &weights[offsets->enc_conv2_weight], &weights[offsets->enc_conv2_bias],
            unet_tensors_.pool2 + (w_rounded / 4 + 3) * 48, w_rounded / 4 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 2, h_rounded / 2, true, 48, unet_tensors_.pool2);
        break;
    }
    case 3: {
        r.x = r.x / 4;
        r.y = r.y / 4;
        r.w = (r.w + 3) / 4;
        r.h = (r.h + 3) / 4;
        SIMDPolicy::template Convolution3x3<48, 64, 64, Ray::ePostOp::Downsample>(
            unet_tensors_.pool2 + (w_rounded / 4 + 3) * 48, r, w_rounded / 4, h_rounded / 4, w_rounded / 4 + 2,
            &weights[offsets->enc_conv3_weight], &weights[offsets->enc_conv3_bias],
            unet_tensors_.pool3 + (w_rounded / 8 + 3) * 64, w_rounded / 8 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 4, h_rounded / 4, true, 64, unet_tensors_.pool3);
        break;
    }
    case 4: {
        r.x = r.x / 8;
        r.y = r.y / 8;
        r.w = (r.w + 7) / 8;
        r.h = (r.h + 7) / 8;
        SIMDPolicy::template Convolution3x3<64, 80, 80, Ray::ePostOp::Downsample>(
            unet_tensors_.pool3 + (w_rounded / 8 + 3) * 64, r, w_rounded / 8, h_rounded / 8, w_rounded / 8 + 2,
            &weights[offsets->enc_conv4_weight], &weights[offsets->enc_conv4_bias],
            unet_tensors_.pool4 + (w_rounded / 16 + 3) * 80, w_rounded / 16 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 8, h_rounded / 8, true, 80, unet_tensors_.pool4);
        break;
    }
    case 5: {
        r.x = r.x / 16;
        r.y = r.y / 16;
        r.w = (r.w + 15) / 16;
        r.h = (r.h + 15) / 16;
        SIMDPolicy::template Convolution3x3<80, 96>(
            unet_tensors_.pool4 + (w_rounded / 16 + 3) * 80, r, w_rounded / 16, h_rounded / 16, w_rounded / 16 + 2,
            &weights[offsets->enc_conv5a_weight], &weights[offsets->enc_conv5a_bias],
            unet_tensors_.enc_conv5a + (w_rounded / 16 + 3) * 96, w_rounded / 16 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 16, h_rounded / 16, false, 96, unet_tensors_.enc_conv5a);
        break;
    }
    case 6: {
        r.x = r.x / 16;
        r.y = r.y / 16;
        r.w = (r.w + 15) / 16;
        r.h = (r.h + 15) / 16;
        SIMDPolicy::template Convolution3x3<96, 96>(
            unet_tensors_.enc_conv5a + (w_rounded / 16 + 3) * 96, r, w_rounded / 16, h_rounded / 16, w_rounded / 16 + 2,
            &weights[offsets->enc_conv5b_weight], &weights[offsets->enc_conv5b_bias],
            unet_tensors_.upsample4 + (w_rounded / 16 + 3) * 96, w_rounded / 16 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 16, h_rounded / 16, false, 96, unet_tensors_.upsample4);
        break;
    }
    case 7: {
        r.x = r.x / 8;
        r.y = r.y / 8;
        r.w = (r.w + 7) / 8;
        r.h = (r.h + 7) / 8;
        SIMDPolicy::template ConvolutionConcat3x3<96, 64, 112, Ray::ePreOp::Upsample>(
            unet_tensors_.upsample4 + (w_rounded / 16 + 3) * 96, unet_tensors_.pool3 + (w_rounded / 8 + 3) * 64, r,
            w_rounded / 8, h_rounded / 8, w_rounded / 16 + 2, w_rounded / 8 + 2, &weights[offsets->dec_conv4a_weight],
            &weights[offsets->dec_conv4a_bias], unet_tensors_.dec_conv4a + (w_rounded / 8 + 3) * 112,
            w_rounded / 8 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 8, h_rounded / 8, false, 112, unet_tensors_.dec_conv4a);
        break;
    }
    case 8: {
        r.x = r.x / 8;
        r.y = r.y / 8;
        r.w = (r.w + 7) / 8;
        r.h = (r.h + 7) / 8;
        SIMDPolicy::template Convolution3x3<112, 112>(
            unet_tensors_.dec_conv4a + (w_rounded / 8 + 3) * 112, r, w_rounded / 8, h_rounded / 8, w_rounded / 8 + 2,
            &weights[offsets->dec_conv4b_weight], &weights[offsets->dec_conv4b_bias],
            unet_tensors_.upsample3 + (w_rounded / 8 + 3) * 112, w_rounded / 8 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 8, h_rounded / 8, false, 112, unet_tensors_.upsample3);
        break;
    }
    case 9: {
        r.x = r.x / 4;
        r.y = r.y / 4;
        r.w = (r.w + 3) / 4;
        r.h = (r.h + 3) / 4;
        SIMDPolicy::template ConvolutionConcat3x3<112, 48, 96, Ray::ePreOp::Upsample>(
            unet_tensors_.upsample3 + (w_rounded / 8 + 3) * 112, unet_tensors_.pool2 + (w_rounded / 4 + 3) * 48, r,
            w_rounded / 4, h_rounded / 4, w_rounded / 8 + 2, w_rounded / 4 + 2, &weights[offsets->dec_conv3a_weight],
            &weights[offsets->dec_conv3a_bias], unet_tensors_.dec_conv3a + (w_rounded / 4 + 3) * 96, w_rounded / 4 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 4, h_rounded / 4, false, 96, unet_tensors_.dec_conv3a);
        break;
    }
    case 10: {
        r.x = r.x / 4;
        r.y = r.y / 4;
        r.w = (r.w + 3) / 4;
        r.h = (r.h + 3) / 4;
        SIMDPolicy::template Convolution3x3<96, 96>(
            unet_tensors_.dec_conv3a + (w_rounded / 4 + 3) * 96, r, w_rounded / 4, h_rounded / 4, w_rounded / 4 + 2,
            &weights[offsets->dec_conv3b_weight], &weights[offsets->dec_conv3b_bias],
            unet_tensors_.upsample2 + (w_rounded / 4 + 3) * 96, w_rounded / 4 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 4, h_rounded / 4, false, 96, unet_tensors_.upsample2);
        break;
    }
    case 11: {
        r.x = r.x / 2;
        r.y = r.y / 2;
        r.w = (r.w + 1) / 2;
        r.h = (r.h + 1) / 2;
        SIMDPolicy::template ConvolutionConcat3x3<96, 32, 64, Ray::ePreOp::Upsample>(
            unet_tensors_.upsample2 + (w_rounded / 4 + 3) * 96, unet_tensors_.pool1 + (w_rounded / 2 + 3) * 32, r,
            w_rounded / 2, h_rounded / 2, w_rounded / 4 + 2, w_rounded / 2 + 2, &weights[offsets->dec_conv2a_weight],
            &weights[offsets->dec_conv2a_bias], unet_tensors_.dec_conv2a + (w_rounded / 2 + 3) * 64, w_rounded / 2 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 2, h_rounded / 2, false, 64, unet_tensors_.dec_conv2a);
        break;
    }
    case 12: {
        r.x = r.x / 2;
        r.y = r.y / 2;
        r.w = (r.w + 1) / 2;
        r.h = (r.h + 1) / 2;
        SIMDPolicy::template Convolution3x3<64, 64>(
            unet_tensors_.dec_conv2a + (w_rounded / 2 + 3) * 64, r, w_rounded / 2, h_rounded / 2, w_rounded / 2 + 2,
            &weights[offsets->dec_conv2b_weight], &weights[offsets->dec_conv2b_bias],
            unet_tensors_.upsample1 + (w_rounded / 2 + 3) * 64, w_rounded / 2 + 2);
        SIMDPolicy::ClearBorders(r, w_rounded / 2, h_rounded / 2, false, 64, unet_tensors_.upsample1);
        break;
    }
    case 13: {
        SIMDPolicy::template ConvolutionConcat3x3<64, 3, 3, 3, 4, 64, Ray::ePreOp::Upsample, Ray::ePreOp::HDRTransfer,
                                                  Ray::ePreOp::None, Ray::ePreOp::PositiveNormalize>(
            unet_tensors_.upsample1 + (w_rounded / 2 + 3) * 64, &full_buf_[0].v[0], &base_color_buf_[0].v[0],
            &depth_normals_buf_[0].v[0], r, w_rounded, h_rounded, w_, h_, w_rounded / 2 + 2, w_,
            &weights[offsets->dec_conv1a_weight], &weights[offsets->dec_conv1a_bias],
            unet_tensors_.dec_conv1a + (w_rounded + 3) * 64, w_rounded + 2, p.temp_data);
        SIMDPolicy::ClearBorders(r, w_rounded, h_rounded, false, 64, unet_tensors_.dec_conv1a);
        break;
    }
    case 14: {
        SIMDPolicy::template Convolution3x3<64, 32>(unet_tensors_.dec_conv1a + (w_rounded + 3) * 64, r, w_rounded,
                                                    h_rounded, w_rounded + 2, &weights[offsets->dec_conv1b_weight],
                                                    &weights[offsets->dec_conv1b_bias],
                                                    unet_tensors_.dec_conv1b + (w_rounded + 3) * 32, w_rounded + 2);
        SIMDPolicy::ClearBorders(r, w_rounded, h_rounded, false, 32, unet_tensors_.dec_conv1b);
        break;
    }
    case 15: {
        SIMDPolicy::template Convolution3x3<32, 3, 4, ePostOp::HDRTransfer>(
            unet_tensors_.dec_conv1b + (w_rounded + 3) * 32, r, w_, h_, w_rounded + 2,
            &weights[offsets->dec_conv0_weight], &weights[offsets->dec_conv0_bias], &raw_filtered_buf_[0].v[0], w_);

        Ref::tonemap_params_t tonemap_params;

        {
            std::lock_guard<std::mutex> _(mtx_);
            tonemap_params = tonemap_params_;
        }

        for (int y = r.y; y < r.y + r.h; ++y) {
            for (int x = r.x; x < r.x + r.w; ++x) {
                auto col = Ref::fvec4(raw_filtered_buf_[y * w_ + x].v, Ref::vector_aligned);
                col = Tonemap(tonemap_params, col);
                col.store_to(final_buf_[y * w_ + x].v, Ref::vector_aligned);
            }
        }

        break;
    }
    }

    const auto denoise_end = high_resolution_clock::now();

    {
        std::lock_guard<std::mutex> _(mtx_);
        stats_.time_denoise_us += (unsigned long long)duration<double, std::micro>{denoise_end - denoise_start}.count();
        const auto start_us =
            (unsigned long long)duration<double, std::micro>{denoise_start.time_since_epoch()}.count();
        const auto end_us = (unsigned long long)duration<double, std::micro>{denoise_end.time_since_epoch()}.count();
        denoise_span_start_us_ = std::min(denoise_span_start_us_, start_us);
        denoise_span_end_us_ = std::max(denoise_span_end_us_, end_us);
        if (denoise_span_end_us_ > denoise_span_start_us_) {
            stats_.time_denoise_span_us = denoise_span_end_us_ - denoise_span_start_us_;
        }
    }
}

template <typename SIMDPolicy>
void Ray::Cpu::Renderer<SIMDPolicy>::UpdateSpatialCache(const SceneBase &scene, RegionContext &region) {
    using namespace std::chrono;

    if (!use_spatial_cache_) {
        return;
    }

    const auto &s = dynamic_cast<const Cpu::Scene &>(scene);

    std::shared_lock<std::shared_timed_mutex> scene_lock(s.mtx_);

    ++region.cache_iteration;

    camera_t cam = s.cams_[s.current_cam()._index];
    cam.fstop = 0.0f;
    cam.filter = ePixelFilter::Box;

    cache_grid_params_t cache_grid_params;
    memcpy(cache_grid_params.cam_pos_curr, cam.origin, 3 * sizeof(float));
    cache_grid_params.exposure = std::pow(2.0f, cam.exposure);

    const scene_data_t sc_data = {s.env_,
                                  s.mesh_instances_.empty() ? nullptr : &s.mesh_instances_[0],
                                  s.meshes_.empty() ? nullptr : &s.meshes_[0],
                                  s.vtx_indices_.empty() ? nullptr : &s.vtx_indices_[0],
                                  s.vertices_.empty() ? nullptr : &s.vertices_[0],
                                  s.nodes_.empty() ? nullptr : &s.nodes_[0],
                                  s.wnodes_.empty() ? nullptr : &s.wnodes_[0],
                                  s.cwnodes_.empty() ? nullptr : &s.cwnodes_[0],
                                  s.leaf_prims_.empty() ? nullptr : &s.leaf_prims_[0],
                                  s.tris_.empty() ? nullptr : &s.tris_[0],
                                  s.tri_indices_.empty() ? nullptr : &s.tri_indices_[0],
                                  s.mtris_.data(),
                                  s.tri_materials_.empty() ? nullptr : &s.tri_materials_[0],
                                  s.materials_.empty() ? nullptr : &s.materials_[0],
                                  {s.material_buckets_},
                                  {s.lights_.data(), s.lights_.capacity()},
                                  {s.li_indices_},
                                  {s.dir_lights_},
                                  s.visible_lights_count_,
                                  s.blocker_lights_count_,
                                  {s.light_nodes_},
                                  {s.light_cwnodes_},
                                  {s.light_leaf_prims_},
                                  {s.sky_transmittance_lut_},
                                  {s.sky_multiscatter_lut_},
                                  cache_grid_params,
                                  {s.spatial_cache_entries_},
                                  {s.spatial_cache_voxels_prev_}};

    const uint32_t tlas_root = s.tlas_root_;

    float root_min[3], root_max[3], cell_size[3];
    s.GetBounds(root_min, root_max);
    UNROLLED_FOR(i, 3, { cell_size[i] = (root_max[i] - root_min[i]) / 255; })

    rect_t rect = region.rect();
    rect.x /= RAD_CACHE_DOWNSAMPLING_FACTOR;
    rect.y /= RAD_CACHE_DOWNSAMPLING_FACTOR;
    rect.w /= RAD_CACHE_DOWNSAMPLING_FACTOR;
    rect.h /= RAD_CACHE_DOWNSAMPLING_FACTOR;

    PassData<SIMDPolicy> &p = get_per_thread_pass_data<SIMDPolicy>();

    // make sure we will not use stale values
    get_per_thread_BCCache<1>().Invalidate();
    get_per_thread_BCCache<2>().Invalidate();
    get_per_thread_BCCache<4>().Invalidate();

    const auto time_start = high_resolution_clock::now();

    const uint32_t *rand_seq = __pmj02_samples;
    const uint32_t rand_seed = Ref::hash(Ref::hash((region.cache_iteration - 1) / RAND_SAMPLES_COUNT));

    if (cam.type != eCamType::Geo) {
        SIMDPolicy::GeneratePrimaryRays(cam, rect, (w_ / RAD_CACHE_DOWNSAMPLING_FACTOR),
                                        (h_ / RAD_CACHE_DOWNSAMPLING_FACTOR), rand_seq, rand_seed, nullptr,
                                        region.cache_iteration, nullptr, p.primary_rays, p.intersections);
        if (tlas_root != 0xffffffff) {
            SIMDPolicy::TraceRays(p.primary_rays, cam.pass_settings.min_transp_depth,
                                  cam.pass_settings.max_transp_depth, sc_data, tlas_root, false, s.tex_storages_,
                                  rand_seq, rand_seed, region.cache_iteration, p.intersections);
        }
    } else {
        assert(false && "Unsupported camera type!");
    }

    p.secondary_rays.resize(p.primary_rays.size());
    p.shadow_rays.resize(p.primary_rays.size());

    int secondary_rays_count = 0, shadow_rays_count = 0;

    constexpr uint32_t lanes = uint32_t(SIMDPolicy::ray_lanes);

    uint32_t bucket_offsets[NUM_SHADING_BUCKETS + 1];
    const uint32_t upd_gathered_pkts = BuildBuckets(
        p, p.primary_rays, p.intersections, sc_data, uint32_t(p.primary_rays.size()), eSpatialCacheMode::Update,
        rand_seq, rand_seed, region.cache_iteration, s.tex_storages_, bucket_offsets);
    const Span<typename SIMDPolicy::HitDataType> upd_shade_inters{p.gathered_hits.data(), upd_gathered_pkts};
    const Span<typename SIMDPolicy::RayDataType> upd_shade_rays{p.gathered_rays.data(), upd_gathered_pkts};
    for (int bi = 0; bi < NUM_SHADING_BUCKETS; ++bi) {
        const uint32_t b0 = bucket_offsets[bi], b1 = bucket_offsets[bi + 1];
        if (b0 == b1) {
            continue;
        }
        SIMDPolicy::ShadePrimary(cam.pass_settings, upd_shade_inters.subspan(b0, b1 - b0),
                                 upd_shade_rays.subspan(b0, b1 - b0), bi,
                                 Span<const uint32_t>{p.gathered_mat.data() + b0 * lanes, (b1 - b0) * lanes},
                                 Span<const float>{p.gathered_mw.data() + b0 * lanes, (b1 - b0) * lanes}, rand_seq,
                                 rand_seed, region.cache_iteration, eSpatialCacheMode::Update, sc_data, s.tex_storages_,
                                 &p.secondary_rays[0], &secondary_rays_count, &p.shadow_rays[0], &shadow_rays_count, w_,
                                 1.0f, temp_buf_.data(), nullptr, raw_filtered_buf_.data());
    }

    SIMDPolicy::TraceShadowRays(Span<typename SIMDPolicy::ShadowRayType>{p.shadow_rays.data(), shadow_rays_count},
                                cam.pass_settings.max_transp_depth, cam.pass_settings.clamp_direct, sc_data, tlas_root,
                                rand_seq, rand_seed, region.cache_iteration, s.tex_storages_, w_, temp_buf_.data());

    rect_fill<cache_data_t>(temp_cache_data_, (w_ / RAD_CACHE_DOWNSAMPLING_FACTOR), rect, cache_data_t{});
    SIMDPolicy::SpatialCacheUpdate(cache_grid_params, upd_shade_inters, upd_shade_rays, temp_cache_data_,
                                   temp_buf_.data(), raw_filtered_buf_.data(), w_, s.spatial_cache_entries_,
                                   s.spatial_cache_voxels_curr_);

    p.hash_values.resize(p.primary_rays.size());
    // sized off the ray scratch as well as the rect: the bucketized shade stage emits a padded
    // (longer) run, and the sort writes one scan_values entry per lane of the run it sorts
    const uint32_t lane_bound = std::max(uint32_t(round_up(rect.w, 4) * round_up(rect.h, 4)),
                                         uint32_t(p.primary_rays.size()) * uint32_t(SIMDPolicy::ray_lanes));
    p.scan_values.resize(lane_bound);
    p.chunks.resize(lane_bound);
    p.chunks_temp.resize(lane_bound);

    for (int bounce = 1; bounce <= cam.pass_settings.max_total_depth && secondary_rays_count; ++bounce) {
        SortSecondaryRays(p, Span<const typename SIMDPolicy::RayDataType>{&p.secondary_rays[0], secondary_rays_count},
                          root_min, cell_size);
        // the gather materializes the sorted order in p.primary_rays - the previous generation, dead by now
        secondary_rays_count = SIMDPolicy::GatherRays(
            Span<const typename SIMDPolicy::RayDataType>{&p.secondary_rays[0], secondary_rays_count}, &p.scan_values[0],
            Span<typename SIMDPolicy::RayDataType>{&p.primary_rays[0], secondary_rays_count});

        for (int i = 0; i < secondary_rays_count; i++) {
            p.intersections[i] = {};
        }

        auto rays = Span<typename SIMDPolicy::RayDataType>{p.primary_rays.data(), secondary_rays_count};
        auto intersections = Span<typename SIMDPolicy::HitDataType>{p.intersections.data(), secondary_rays_count};

        SIMDPolicy::TraceRays(rays, cam.pass_settings.min_transp_depth, cam.pass_settings.max_transp_depth, sc_data,
                              tlas_root, true, s.tex_storages_, rand_seq, rand_seed, region.cache_iteration,
                              p.intersections);

        secondary_rays_count = 0;
        shadow_rays_count = 0;

        // Use direct clamping value only for the first intersection with lightsource
        const float clamp_direct = (bounce == 1) ? cam.pass_settings.clamp_direct : cam.pass_settings.clamp_indirect;

        uint32_t sec_bucket_offsets[NUM_SHADING_BUCKETS + 1];
        const uint32_t sec_gathered_pkts =
            BuildBuckets(p, p.primary_rays, p.intersections, sc_data, uint32_t(rays.size()), eSpatialCacheMode::Update,
                         rand_seq, rand_seed, region.cache_iteration, s.tex_storages_, sec_bucket_offsets);
        const Span<typename SIMDPolicy::HitDataType> sec_shade_inters{p.gathered_hits.data(), sec_gathered_pkts};
        const Span<typename SIMDPolicy::RayDataType> sec_shade_rays{p.gathered_rays.data(), sec_gathered_pkts};
        for (int bi = 0; bi < NUM_SHADING_BUCKETS; ++bi) {
            const uint32_t b0 = sec_bucket_offsets[bi], b1 = sec_bucket_offsets[bi + 1];
            if (b0 == b1) {
                continue;
            }
            SIMDPolicy::ShadeSecondary(cam.pass_settings, clamp_direct, sec_shade_inters.subspan(b0, b1 - b0),
                                       sec_shade_rays.subspan(b0, b1 - b0), bi,
                                       Span<const uint32_t>{p.gathered_mat.data() + b0 * lanes, (b1 - b0) * lanes},
                                       Span<const float>{p.gathered_mw.data() + b0 * lanes, (b1 - b0) * lanes},
                                       rand_seq, rand_seed, region.cache_iteration, eSpatialCacheMode::Update, sc_data,
                                       s.tex_storages_, &p.secondary_rays[0], &secondary_rays_count, &p.shadow_rays[0],
                                       &shadow_rays_count, w_, temp_buf_.data(), nullptr, raw_filtered_buf_.data());
        }

        SIMDPolicy::TraceShadowRays(Span<typename SIMDPolicy::ShadowRayType>{p.shadow_rays.data(), shadow_rays_count},
                                    cam.pass_settings.max_transp_depth, cam.pass_settings.clamp_indirect, sc_data,
                                    tlas_root, rand_seq, rand_seed, region.cache_iteration, s.tex_storages_, w_,
                                    temp_buf_.data());

        SIMDPolicy::SpatialCacheUpdate(cache_grid_params, sec_shade_inters, sec_shade_rays, temp_cache_data_,
                                       temp_buf_.data(), raw_filtered_buf_.data(), w_, s.spatial_cache_entries_,
                                       s.spatial_cache_voxels_curr_);
    }

    scene_lock.unlock();

    const auto time_end = high_resolution_clock::now();

    {
        std::lock_guard<std::mutex> _(mtx_);
        stats_.time_cache_update_us += (unsigned long long)duration<double, std::micro>{time_end - time_start}.count();
    }
}

template <typename SIMDPolicy>
void Ray::Cpu::Renderer<SIMDPolicy>::ResolveSpatialCache(
    const SceneBase &scene, const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) {
    using namespace std::chrono;

    if (!use_spatial_cache_) {
        return;
    }

    const auto &s = dynamic_cast<const Cpu::Scene &>(scene);

    const auto time_start = high_resolution_clock::now();

    std::shared_lock<std::shared_timed_mutex> scene_lock(s.mtx_);

    const camera_t &cam = s.cams_[s.current_cam()._index];

    cache_grid_params_t params;
    memcpy(params.cam_pos_curr, cam.origin, 3 * sizeof(float));
    memcpy(params.cam_pos_prev, s.spatial_cache_cam_pos_prev_, 3 * sizeof(float));

    static const int ResolvePortion = 32768;
    assert((s.spatial_cache_entries_.size() % ResolvePortion) == 0);
    const int JobsCount = int(s.spatial_cache_entries_.size() / ResolvePortion);

    parallel_for(0, JobsCount, [&](const int i) {
        Ref::SpatialCacheResolve(params, s.spatial_cache_entries_, s.spatial_cache_voxels_curr_,
                                 s.spatial_cache_voxels_prev_, i * ResolvePortion, ResolvePortion);
    });

    std::swap(s.spatial_cache_voxels_prev_, s.spatial_cache_voxels_curr_);
    parallel_for(0, JobsCount, [&](const int i) {
        auto it = begin(s.spatial_cache_voxels_curr_) + i * ResolvePortion;
        std::fill(it, it + ResolvePortion, packed_cache_voxel_t{});
    });

    // Store previous camera position
    memcpy(s.spatial_cache_cam_pos_prev_, cam.origin, 3 * sizeof(float));

    scene_lock.unlock();

    const auto time_end = high_resolution_clock::now();

    {
        std::lock_guard<std::mutex> _(mtx_);
        stats_.time_cache_resolve_us += (unsigned long long)duration<double, std::micro>{time_end - time_start}.count();
    }
}

template <typename SIMDPolicy>
void Ray::Cpu::Renderer<SIMDPolicy>::ResetSpatialCache(
    const SceneBase &scene, const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) {
    if (!use_spatial_cache_) {
        return;
    }

    const auto &s = dynamic_cast<const Cpu::Scene &>(scene);

    std::shared_lock<std::shared_timed_mutex> scene_lock(s.mtx_);

    static const int ResetPortion = 32768 * 4;
    assert((s.spatial_cache_entries_.size() % ResetPortion) == 0);
    const int JobsCount = int(s.spatial_cache_entries_.size() / ResetPortion);

    parallel_for(0, JobsCount, [&](const int i) {
        auto it = begin(s.spatial_cache_voxels_prev_) + i * ResetPortion;
        std::fill(it, it + ResetPortion, packed_cache_voxel_t{});
    });
}

template <typename SIMDPolicy>
void Ray::Cpu::Renderer<SIMDPolicy>::UpdateFilterTable(ePixelFilter filter, float filter_width) {
    float (*filter_func)(float v, float width);

    switch (filter) {
    case ePixelFilter::Box:
        filter_func = filter_box;
        filter_width = 1.0f;
        break;
    case ePixelFilter::Gaussian:
        filter_func = filter_gaussian;
        filter_width *= 3.0f;
        break;
    case ePixelFilter::BlackmanHarris:
        filter_func = filter_blackman_harris;
        filter_width *= 2.0f;
        break;
    default:
        assert(false && "Unknown filter!");
    }

    filter_table_ =
        Ray::CDFInverted(FILTER_TABLE_SIZE, 0.0f, filter_width * 0.5f,
                         std::bind(filter_func, std::placeholders::_1, filter_width), true /* make_symmetric */);
}

template <typename SIMDPolicy>
Ray::unet_filter_properties_t Ray::Cpu::Renderer<SIMDPolicy>::InitUNetFilter(
    const bool alias_memory, const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) {
    const int total_count = SetupUNetWeights<float>(8, nullptr, nullptr);
    unet_weights_.resize(total_count);
    SetupUNetWeights(8, &unet_offsets_, unet_weights_.data());
    if constexpr (std::is_same_v<unet_w_t, uint16_t>) {
        // pack f16 weights+biases once at load, like the GPU path: SetupUNetWeights<uint16_t> rewrites
        // unet_offsets_ for the f16 layout (el_align 128 - all block bases 256 B aligned)
        unet_weights16_.resize(SetupUNetWeights<uint16_t>(8, nullptr, nullptr));
        SetupUNetWeights(8, &unet_offsets_, unet_weights16_.data());
    }

    unet_alias_memory_ = alias_memory;
    UpdateUNetFilterMemory();

    unet_filter_properties_t out_props;
    out_props.pass_count = UNetFilterPasses;
    constexpr size_t dep_slots = std::size(out_props.alias_dependencies[0]);
    for (int i = 0; i < UNetFilterPasses; ++i) {
        assert(unet_alias_dependencies_[i].size() <= dep_slots);
        std::fill(&out_props.alias_dependencies[i][0], &out_props.alias_dependencies[i][0] + dep_slots, -1);
        for (int j = 0; j < int(unet_alias_dependencies_[i].size()) && j < int(dep_slots); ++j) {
            out_props.alias_dependencies[i][j] = unet_alias_dependencies_[i][j];
        }
    }
    return out_props;
}

template <typename SIMDPolicy> void Ray::Cpu::Renderer<SIMDPolicy>::UpdateUNetFilterMemory() {
    unet_tensors_heap_ = {};
    if (unet_weights_.empty()) {
        return;
    }

    unet_filter_tensors_t tensors;
    const int required_memory = SetupUNetFilter(w_, h_, unet_alias_memory_, false, tensors, unet_alias_dependencies_);

#ifndef NDEBUG
    // Poison with quiet NaN: 0x7FC0 is the fp16 NaN pattern when tensors are stored as halfs
    if constexpr (std::is_same_v<tensor_t, float>)
        unet_tensors_heap_.resize(required_memory, NAN);
    else
        unet_tensors_heap_.resize(required_memory, tensor_t(0x7FC0));
#else
    unet_tensors_heap_.resize(required_memory, tensor_t(0));
#endif

    unet_tensors_.encConv0 = unet_tensors_heap_.data() + tensors.enc_conv0_offset;
    unet_tensors_.pool1 = unet_tensors_heap_.data() + tensors.pool1_offset;
    unet_tensors_.pool2 = unet_tensors_heap_.data() + tensors.pool2_offset;
    unet_tensors_.pool3 = unet_tensors_heap_.data() + tensors.pool3_offset;
    unet_tensors_.pool4 = unet_tensors_heap_.data() + tensors.pool4_offset;
    unet_tensors_.enc_conv5a = unet_tensors_heap_.data() + tensors.enc_conv5a_offset;
    unet_tensors_.upsample4 = unet_tensors_heap_.data() + tensors.upsample4_offset;
    unet_tensors_.dec_conv4a = unet_tensors_heap_.data() + tensors.dec_conv4a_offset;
    unet_tensors_.upsample3 = unet_tensors_heap_.data() + tensors.upsample3_offset;
    unet_tensors_.dec_conv3a = unet_tensors_heap_.data() + tensors.dec_conv3a_offset;
    unet_tensors_.upsample2 = unet_tensors_heap_.data() + tensors.upsample2_offset;
    unet_tensors_.dec_conv2a = unet_tensors_heap_.data() + tensors.dec_conv2a_offset;
    unet_tensors_.upsample1 = unet_tensors_heap_.data() + tensors.upsample1_offset;
    unet_tensors_.dec_conv1a = unet_tensors_heap_.data() + tensors.dec_conv1a_offset;
    unet_tensors_.dec_conv1b = unet_tensors_heap_.data() + tensors.dec_conv1b_offset;
}
