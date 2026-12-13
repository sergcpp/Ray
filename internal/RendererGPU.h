
namespace Ray {
// Energy-compensation / sheen LUTs (defined once in Core.cpp via __ggx_energy_compensation.inl / __sheen_ltc.inl)
extern const float __sheen_ltc_lut[32][32][4];
extern const float ggx_E[][32];
extern const float ggx_Eavg[32];
extern const float ggx_E_glass[][16][16];
extern const float ggx_E_glass_inv[][16][16];
extern const float ggx_Eavg_glass[][16];
extern const float ggx_Eavg_glass_inv[][16];
} // namespace Ray

namespace Ray::NS {
class ImageAtlas;
class AccStructure;
struct BindlessTexData;

struct scene_data_t {
    const environment_t &env;
    const Buffer &mesh_instances;
    Span<const mesh_t> meshes;
    const Buffer &vtx_indices;
    const Buffer &vertices;
    const Buffer &nodes;
    const Buffer &leaf_prims;
    const Buffer &tris;
    const Buffer &tri_indices;
    const Buffer &tri_materials;
    const Buffer &materials;
    const Buffer &material_buckets;
    Span<const ImageAtlas> tex_atlases;
    const Buffer &atlas_textures;
    const SparseStorage<light_t> &lights;
    const Buffer &li_indices;
    const int li_count;
    Span<const uint32_t> dir_lights;
    const uint32_t visible_lights_count;
    const uint32_t blocker_lights_count;
    const Buffer &light_cwnodes;
    const Buffer &light_leaf_prims;
    const AccStructure &rt_tlas;
    const Image &env_qtree;
    int env_qtree_levels;
    const cache_grid_params_t &spatial_cache_grid;
    const Buffer &spatial_cache_entries;
    const Buffer &spatial_cache_voxels;
    const Buffer &atmosphere_params;
    const Image &transmittance_lut;
    const Image &multiscatter_lut;
    const Image &moon_tex;
    const Image &weather_tex;
    const Image &cirrus_tex;
    const Image &curl_tex;
    const Image &noise3d_tex;
};

class Renderer : public RendererBase {
  protected:
    std::unique_ptr<Context> ctx_;
    GpuCommandBuffer external_cmd_buf_;

    struct {
        Shader prim_rays_gen_simple, prim_rays_gen_adaptive;
        Shader intersect_scene_indirect, intersect_scene_primary, intersect_area_lights;
        // -DBUCKET permutations indexed by bucket id; slots 4 / 7 / 9 stay empty in the image-pass
        // tables (Mix is resolved by the key, deferred-sky lanes go to shade_sky, void lanes
        // contribute nothing). The cache-Update tables leave 4 / 7 empty but fill 9: there the
        // deposit kernel records every surface hit, so a void lane must still store black.
        Shader shade_primary_bucket[NUM_SHADING_BUCKETS], shade_primary_cache_query_bucket[NUM_SHADING_BUCKETS];
        Shader shade_secondary_bucket[NUM_SHADING_BUCKETS], shade_secondary_cache_query_bucket[NUM_SHADING_BUCKETS];
        Shader shade_primary_cache_update_bucket[NUM_SHADING_BUCKETS],
            shade_secondary_cache_update_bucket[NUM_SHADING_BUCKETS];
        Shader shade_sky, shade_sky_primary;
        Shader intersect_scene_shadow, prepare_indir_args, mix_incremental, postprocess, filter_variance, nlm_filter,
            debug_rt;
        Shader sort_local;
        Shader bucket_key_primary, bucket_key_secondary, bucket_key_primary_update, bucket_key_secondary_update;
        Shader bucket_scan, bucket_scatter;
        Shader intersect_scene_rchit, intersect_scene_rmiss, intersect_scene_indirect_rgen,
            intersect_scene_indirect_rgen_primary;
        Shader convolution_Img_9_32, convolution_32_32_Downsample, convolution_32_48_Downsample,
            convolution_48_64_Downsample, convolution_64_80_Downsample, convolution_64_64, convolution_64_32,
            convolution_80_96, convolution_96_96, convolution_112_112, convolution_concat_96_64_112,
            convolution_concat_112_48_96, convolution_concat_96_32_64, convolution_concat_64_9_64, convolution_32_3_img;
        Shader spatial_cache_update, spatial_cache_update_perm, spatial_cache_resolve;
    } sh_;

    struct {
        Program prim_rays_gen_simple, prim_rays_gen_adaptive;
        Program intersect_scene_indirect, intersect_scene_primary, intersect_area_lights;
        Program shade_primary_bucket[NUM_SHADING_BUCKETS], shade_primary_cache_query_bucket[NUM_SHADING_BUCKETS];
        Program shade_secondary_bucket[NUM_SHADING_BUCKETS], shade_secondary_cache_query_bucket[NUM_SHADING_BUCKETS];
        Program shade_primary_cache_update_bucket[NUM_SHADING_BUCKETS],
            shade_secondary_cache_update_bucket[NUM_SHADING_BUCKETS];
        Program shade_sky, shade_sky_primary;
        Program intersect_scene_shadow, prepare_indir_args, mix_incremental, postprocess, filter_variance, nlm_filter,
            debug_rt;
        Program sort_local;
        Program bucket_key_primary, bucket_key_secondary, bucket_key_primary_update, bucket_key_secondary_update;
        Program bucket_scan, bucket_scatter;
        Program intersect_scene_indirect_rtpipe, intersect_scene_indirect_rtpipe_primary;
        Program convolution_Img_9_32, convolution_32_32_Downsample, convolution_32_48_Downsample,
            convolution_48_64_Downsample, convolution_64_80_Downsample, convolution_64_64, convolution_64_32,
            convolution_80_96, convolution_96_96, convolution_112_112, convolution_concat_96_64_112,
            convolution_concat_112_48_96, convolution_concat_96_32_64, convolution_concat_64_9_64, convolution_32_3_img;
        Program spatial_cache_update, spatial_cache_update_perm, spatial_cache_resolve;
    } prog_;

    struct {
        Pipeline prim_rays_gen_simple, prim_rays_gen_adaptive;
        Pipeline intersect_scene_indirect, intersect_scene_primary, intersect_area_lights;
        Pipeline shade_primary_bucket[NUM_SHADING_BUCKETS], shade_primary_cache_query_bucket[NUM_SHADING_BUCKETS];
        Pipeline shade_secondary_bucket[NUM_SHADING_BUCKETS], shade_secondary_cache_query_bucket[NUM_SHADING_BUCKETS];
        Pipeline shade_primary_cache_update_bucket[NUM_SHADING_BUCKETS],
            shade_secondary_cache_update_bucket[NUM_SHADING_BUCKETS];
        Pipeline shade_sky, shade_sky_primary;
        Pipeline intersect_scene_shadow, prepare_indir_args, mix_incremental, postprocess, filter_variance, nlm_filter,
            debug_rt;
        Pipeline sort_local;
        Pipeline bucket_key_primary, bucket_key_secondary, bucket_key_primary_update, bucket_key_secondary_update;
        Pipeline bucket_scan, bucket_scatter;
        Pipeline intersect_scene_indirect_rtpipe, intersect_scene_indirect_rtpipe_primary;
        Pipeline convolution_Img_9_32, convolution_32_32_Downsample, convolution_32_48_Downsample,
            convolution_48_64_Downsample, convolution_64_80_Downsample, convolution_64_64, convolution_64_32,
            convolution_80_96, convolution_96_96, convolution_112_112, convolution_concat_96_64_112,
            convolution_concat_112_48_96, convolution_concat_96_32_64, convolution_concat_64_9_64, convolution_32_3_img;
        Pipeline spatial_cache_update, spatial_cache_update_perm, spatial_cache_resolve;
    } pi_;

    bool InitPipelines(ILog *log, const std::function<void(int, int, ParallelForFunction &&)> &parallel_for);

    // Bindless enable policy is shared; backends add capabilities on top of this if needed
    bool DecideBindless_(const settings_t &s) const { return s.use_bindless && ctx_->max_sampled_images() >= 16384u; }

    // The same blob-selection rule was duplicated in every backend's InitPipelines table;
    // subgroup-only since the GPU renderer constructor requires subgroups
    Span<const uint8_t> PickShader(Span<const uint8_t> bindless_shader, Span<const uint8_t> atlas_shader) const {
        return use_bindless_ ? bindless_shader : atlas_shader;
    }

    int w_ = 0, h_ = 0;
    bool use_hwrt_ = false, use_bindless_ = false, use_tex_compression_ = false, use_fp16_ = false,
         use_coop_matrix_ = false, use_spatial_cache_ = false;

    ePixelFilter filter_table_filter_ = ePixelFilter(-1);
    float filter_table_width_ = 0.0f;
    Buffer filter_table_;
    void UpdateFilterTable(CommandBuffer cmd_buf, ePixelFilter filter, float filter_width);

    // TODO: Optimize these!
    Image temp_buf0_, full_buf_, half_buf_, final_buf_, raw_filtered_buf_;
    Image temp_buf1_, base_color_buf_;
    Image temp_depth_normals_buf_, depth_normals_buf_;
    Image required_samples_buf_;

    Sampler zero_border_sampler_;

    Image tonemap_lut_;
    eViewTransform loaded_view_transform_ = eViewTransform::Standard;

    Image sheen_ltc_lut_, ggx_e_lut_, ggx_eavg_lut_, ggx_e_glass_lut_, ggx_e_glass_inv_lut_, ggx_eavg_glass_lut_,
        ggx_eavg_glass_inv_lut_;

    Buffer random_seq_buf_, prim_rays_buf_, secondary_rays_buf_, shadow_rays_buf_, prim_hits_buf_, ray_hashes_bufs_[2];
    Buffer counters_buf_, indir_args_buf_[2];
    // bucket partition (per-material-type shade permutations): key pass output, permuted slot order,
    // the padded range offsets shade reads, the per-(bucket, key) histogram + scatter cursors grid,
    // and the per-slot mix-chain weight the key computes for the shade variants
    Buffer bucket_keys_buf_, bucket_perm_buf_, bucket_scratch_buf_, bucket_grid_buf_, bucket_mix_weights_buf_;
    // (bucket, key) grid row stride: material count + 1, from the scene (0 = not sized yet)
    uint32_t key_space_ = 0;

    static_assert(BUCKET_SCRATCH_SIZE == NUM_SHADING_BUCKETS + 1,
                  "bucket scratch holds one range offset per bucket + the grand total");

    Buffer temp_cache_data_buf_, temp_lock_buf_;

    Buffer pixel_readback_buf_, base_color_readback_buf_, depth_normals_readback_buf_, variance_readback_buf_;
    mutable bool pixel_readback_is_tonemapped_ = false;
    mutable bool frame_dirty_ = true, base_color_dirty_ = true, depth_normals_dirty_ = true, variance_dirty_ = true;

    const color_rgba_t *frame_pixels_ = nullptr, *base_color_pixels_ = nullptr, *depth_normals_pixels_ = nullptr,
                       *variance_pixels_ = nullptr;
    std::vector<shl1_data_t> sh_data_host_;

    Buffer unet_weights_;
    unet_weight_offsets_t unet_offsets_;
    bool unet_alias_memory_ = true;
    Buffer unet_tensors_heap_;
    unet_filter_tensors_t unet_tensors_ = {};
    SmallVector<int, 16> unet_alias_dependencies_[UNetFilterPasses];
    bool InitUNetFilterPipelines(const std::function<void(int, int, ParallelForFunction &&)> &parallel_for);
    void UpdateUNetFilterMemory(CommandBuffer cmd_buf);

    void InitEnergyCompensationLUTs();

    struct {
        eViewTransform view_transform;
        float inv_gamma;
    } tonemap_params_;
    float variance_threshold_ = 0.0f;

    struct {
        int cache_update[2];
        int cache_resolve[2];
        int primary_ray_gen[2];
        int primary_trace[2];
        int primary_shade[2];
        int primary_shadow[2];
        SmallVector<int, MAX_BOUNCES * 2> secondary_sort;
        SmallVector<int, MAX_BOUNCES * 2> secondary_trace;
        SmallVector<int, MAX_BOUNCES * 2> secondary_shade;
        SmallVector<int, MAX_BOUNCES * 2> secondary_shadow;
        int denoise[2];
    } timestamps_[MaxFramesInFlight] = {};

    // VK/DX query ids index into the pool of the slot that recorded them, so a denoise interval is
    // readable only when that slot is read back again; a ring, since each frame marks a new slot.
    SmallVector<int, MaxFramesInFlight> denoise_pending_frames_;

    void MarkDenoisePending_() {
        denoise_pending_frames_.push_back(ctx_->backend_frame);
        if (denoise_pending_frames_.size() > MaxFramesInFlight) {
            denoise_pending_frames_.erase(denoise_pending_frames_.begin());
        }
    }

    void HarvestDenoiseStats_() {
        int pending_idx = -1;
        for (int i = 0; i < int(denoise_pending_frames_.size()); ++i) {
            if (denoise_pending_frames_[i] == ctx_->backend_frame) {
                pending_idx = i;
                break;
            }
        }
        if (pending_idx < 0) {
            return;
        }
        stats_.time_denoise_us = ctx_->GetTimestampIntervalDurationUs(timestamps_[ctx_->backend_frame].denoise[0],
                                                                      timestamps_[ctx_->backend_frame].denoise[1]);
        stats_.time_denoise_span_us = stats_.time_denoise_us;
        denoise_pending_frames_.erase(denoise_pending_frames_.begin() + pending_idx);
    }

    stats_t stats_ = {0};

    void kernel_GeneratePrimaryRays(CommandBuffer cmd_buf, const camera_t &cam, uint32_t rand_seed, const rect_t &rect,
                                    int img_w, int img_h, const Buffer &rand_seq, const Buffer &filter_table,
                                    int iteration, bool adaptive, const Image &req_samples_img,
                                    const Buffer &inout_counters, const Buffer &out_rays);
    void kernel_IntersectScene(CommandBuffer cmd_buf, const Buffer &indir_args, int indir_args_index,
                               const Buffer &counters, const pass_settings_t &ps, const scene_data_t &sc_data,
                               const Buffer &rand_seq, uint32_t rand_seed, int iteration, uint32_t node_index,
                               const float cam_fwd[3], float clip_dist, Span<const ImageAtlas> tex_atlases,
                               const BindlessTexData &bindless_tex, const Buffer &rays, const Buffer *sort_perm,
                               const Buffer &out_hits);
    void kernel_IntersectScene_RTPipe(CommandBuffer cmd_buf, const Buffer &indir_args, int indir_args_index,
                                      const pass_settings_t &ps, const scene_data_t &sc_data, const Buffer &rand_seq,
                                      uint32_t rand_seed, int iteration, uint32_t node_index, const float cam_fwd[3],
                                      float clip_dist, Span<const ImageAtlas> tex_atlases,
                                      const BindlessTexData &bindless_tex, const Buffer &rays, const Buffer *sort_perm,
                                      const Buffer &out_hits);
    void kernel_IntersectSceneShadow(CommandBuffer cmd_buf, const pass_settings_t &ps, const Buffer &indir_args,
                                     int indir_args_index, const Buffer &counters, const scene_data_t &sc_data,
                                     const Buffer &rand_seq, uint32_t rand_seed, int iteration, uint32_t node_index,
                                     float clamp_val, Span<const ImageAtlas> tex_atlases,
                                     const BindlessTexData &bindless_tex, const Buffer &sh_rays, const Image &out_img);
    void kernel_IntersectAreaLights(CommandBuffer cmd_buf, const scene_data_t &sc_data, const Buffer &indir_args,
                                    const Buffer &counters, const Buffer &rays, const Buffer &sort_perm,
                                    const Buffer &inout_hits);
    void kernel_ShadePrimaryHits(CommandBuffer cmd_buf, const pass_settings_t &ps, eSpatialCacheMode cache,
                                 const environment_t &env, const Buffer &indir_args, int indir_args_index,
                                 const Buffer &hits, const Buffer &rays, const scene_data_t &sc_data,
                                 const Buffer &rand_seq, uint32_t rand_seed, int iteration, const rect_t &rect,
                                 Span<const ImageAtlas> tex_atlases, const BindlessTexData &bindless_tex,
                                 const Image &out_img, const Buffer &out_rays, const Buffer &out_sh_rays,
                                 const Buffer &inout_counters, const Image &out_base_color,
                                 const Image &out_depth_normals, const Buffer &bucket_perm,
                                 const Buffer &bucket_scratch, int bucket_id, bool transition_resources);
    void kernel_ShadeSecondaryHits(CommandBuffer cmd_buf, const pass_settings_t &ps, eSpatialCacheMode cache_usage,
                                   float clamp_direct, const environment_t &env, const Buffer &indir_args,
                                   int indir_args_index, const Buffer &hits, const Buffer &rays,
                                   const scene_data_t &sc_data, const Buffer &rand_seq, uint32_t rand_seed,
                                   int iteration, Span<const ImageAtlas> tex_atlases,
                                   const BindlessTexData &bindless_tex, const Image &out_img, const Buffer &out_rays,
                                   const Buffer &out_sh_rays, const Buffer &sort_perm, const Buffer &inout_counters,
                                   const Image &out_base_color, const Image &out_depth_normals,
                                   const Buffer &bucket_perm, const Buffer &bucket_scratch, int bucket_id,
                                   bool transition_resources);
    void kernel_ShadeSky(CommandBuffer cmd_buf, const pass_settings_t &ps, float limit, const environment_t &env,
                         const Buffer &indir_args, int indir_args_index, const Buffer &hits, const Buffer &rays,
                         const Buffer &ray_indices, const Buffer *sort_perm, const Buffer &counters,
                         const scene_data_t &sc_data, int iteration, const Image &out_img);
    void kernel_ShadeSkyPrimary(CommandBuffer cmd_buf, const pass_settings_t &ps, const environment_t &env,
                                const Buffer &indir_args, int indir_args_index, const Buffer &hits, const Buffer &rays,
                                const Buffer &ray_indices, const Buffer &counters, const scene_data_t &sc_data,
                                int iteration, const Image &out_img);
    void kernel_ShadeSkySecondary(CommandBuffer cmd_buf, const pass_settings_t &ps, float clamp_direct,
                                  const environment_t &env, const Buffer &indir_args, int indir_args_index,
                                  const Buffer &hits, const Buffer &rays, const Buffer &ray_indices,
                                  const Buffer &sort_perm, const Buffer &counters, const scene_data_t &sc_data,
                                  int iteration, const Image &out_img);
    void kernel_PrepareIndirArgs(CommandBuffer cmd_buf, const Buffer &inout_counters, const Buffer &out_indir_args);
    void kernel_BucketKey(CommandBuffer cmd_buf, const Buffer &indir_args, int indir_args_index,
                          const environment_t &env, const Buffer &counters, int counter_index, const Buffer &hits,
                          const Buffer &rays, const Buffer *sort_perm, const scene_data_t &sc_data,
                          const Buffer &rand_seq, uint32_t rand_seed, int iteration, Span<const ImageAtlas> tex_atlases,
                          const BindlessTexData &bindless_tex, const Buffer &inout_grid, const Buffer &out_keys,
                          const Buffer &out_sky_rays, const Buffer &out_mix_weights, bool cache_update);
    void kernel_BucketScan(CommandBuffer cmd_buf, const Buffer &inout_scratch, const Buffer &inout_grid,
                           const Buffer &out_indir_args, const Buffer &out_perm);
    void kernel_BucketScatter(CommandBuffer cmd_buf, const Buffer &indir_args, int indir_args_index,
                              const Buffer &counters, int counter_index, const Buffer &keys, const Buffer &inout_grid,
                              const Buffer &out_perm);
    // The (bucket, key) grid and the perm's pad slack scale with the scene's material count,
    // so they are sized (and re-sized) from the scene, not from the resolution.
    void EnsureBucketPartition_(uint32_t materials_count);
    uint32_t BucketPermEntries_() const;
    void kernel_MixIncremental(CommandBuffer cmd_buf, float mix_factor, float half_mix_factor, const rect_t &rect,
                               int iteration, float exposure, const Image &temp_img, const Image &temp_base_color,
                               const Image &temp_depth_normals, const Image &req_samples, const Image &out_full_img,
                               const Image &out_half_img, const Image &out_base_color, const Image &out_depth_normals);
    void kernel_Postprocess(CommandBuffer cmd_buf, const Image &full_buf, const Image &half_buf, float inv_gamma,
                            const rect_t &rect, float variance_threshold, int iteration, const Image &out_pixels,
                            const Image &out_variance, const Image &out_req_samples) const;
    void kernel_FilterVariance(CommandBuffer cmd_buf, const Image &img_buf, const rect_t &rect,
                               float variance_threshold, int iteration, const Image &out_variance,
                               const Image &out_req_samples);
    void kernel_NLMFilter(CommandBuffer cmd_buf, const Image &img_buf, const Image &var_buf, float alpha, float damping,
                          const Image &base_color_img, float base_color_weight, const Image &depth_normals_img,
                          float depth_normals_weight, const Image &out_raw_img, eViewTransform view_transform,
                          float inv_gamma, const rect_t &rect, const Image &out_img);
    void kernel_Convolution(CommandBuffer cmd_buf, int in_channels, int out_channels, const Image &img_buf1,
                            const Image &img_buf2, const Image &img_buf3, const Sampler &sampler, const rect_t &rect,
                            int w, int h, const Buffer &weights, uint32_t weights_offset, uint32_t biases_offset,
                            const Buffer &out_buf, uint32_t output_offset, int output_stride,
                            const Image &out_debug_img = {});
    void kernel_Convolution(CommandBuffer cmd_buf, int in_channels, int out_channels, const Buffer &input_buf,
                            uint32_t input_offset, int input_stride, const rect_t &rect, int w, int h,
                            const Buffer &weights, uint32_t weights_offset, uint32_t biases_offset,
                            const Buffer &out_buf, uint32_t output_offset, int output_stride, bool downsample,
                            const Image &out_debug_img = {});
    void kernel_Convolution(CommandBuffer cmd_buf, int in_channels, int out_channels, const Buffer &input_buf,
                            uint32_t input_offset, int input_stride, float inv_gamma, const rect_t &rect, int w, int h,
                            const Buffer &weights, uint32_t weights_offset, uint32_t biases_offset,
                            const Image &out_img, const Image &out_tonemapped_img);
    void kernel_ConvolutionConcat(CommandBuffer cmd_buf, int in_channels1, int in_channels2, int out_channels,
                                  const Buffer &input_buf1, uint32_t input_offset1, int input_stride1, bool upscale1,
                                  const Buffer &input_buf2, uint32_t input_offset2, int input_stride2,
                                  const rect_t &rect, int w, int h, const Buffer &weights, uint32_t weights_offset,
                                  uint32_t biases_offset, const Buffer &out_buf, uint32_t output_offset,
                                  int output_stride, const Image &out_debug_img = {});
    void kernel_ConvolutionConcat(CommandBuffer cmd_buf, int in_channels1, int in_channels2, int out_channels,
                                  const Buffer &input_buf1, uint32_t input_offset1, int input_stride1, bool upscale1,
                                  const Image &img_buf1, const Image &img_buf2, const Image &img_buf3,
                                  const Sampler &sampler, const rect_t &rect, int w, int h, const Buffer &weights,
                                  uint32_t weights_offset, uint32_t biases_offset, const Buffer &out_buf,
                                  uint32_t output_offset, int output_stride, const Image &out_debug_img = {});
    void kernel_SortLocal(CommandBuffer cmd_buf, const Buffer &indir_args, int indir_args_index, const Buffer &rays,
                          const float root_min[3], const float cell_size[3], const Buffer &counters, int counter_index,
                          const Buffer &out_hashes);
    void kernel_DebugRT(CommandBuffer cmd_buf, const scene_data_t &sc_data, uint32_t node_index, const Buffer &rays,
                        const Image &out_pixels);
    void kernel_SpatialCacheUpdate(CommandBuffer cmd_buf, const cache_grid_params_t &params, const Buffer &indir_args,
                                   int indir_args_index, const Buffer &counters, int counter_index,
                                   const Buffer &inters, const Buffer &rays, const Buffer *sort_perm,
                                   const Buffer &cache_data, const Image &radiance_img, const Image &depth_normals_img,
                                   const Buffer &inout_entries, const Buffer &inout_voxels_curr,
                                   const Buffer &inout_lock_buf);
    void kernel_SpatialCacheResolve(CommandBuffer cmd_buf, const cache_grid_params_t &params,
                                    const Buffer &inout_entries, const Buffer &inout_voxels_curr,
                                    const Buffer &voxels_prev);

    void TransitionSceneResources(CommandBuffer cmd_buf, const scene_data_t &sc_data) const;

    int RadixSort(CommandBuffer cmd_buf, const Buffer &indir_args, Buffer hashes[2], const Buffer &rays,
                  const float root_min[3], const float cell_size[3]);

    color_data_rgba_t get_pixels_ref(bool tonemap) const;

  public:
    Renderer(const settings_t &s, ILog *log, const std::function<void(int, int, ParallelForFunction &&)> &parallel_for);
    ~Renderer() override;

    eRendererType type() const override;

    ILog *log() const override { return ctx_->log(); }

    std::string_view device_name() const override;

    bool is_hwrt() const override { return use_hwrt_; }

    bool is_spatial_caching_enabled() const override { return use_spatial_cache_; }

    std::pair<int, int> size() const override { return std::pair{w_, h_}; }

    color_data_rgba_t get_pixels_ref() const override { return get_pixels_ref(true); }
    color_data_rgba_t get_raw_pixels_ref() const override { return get_pixels_ref(false); }
    color_data_rgba_t get_aux_pixels_ref(eAUXBuffer buf) const override;

    const shl1_data_t *get_sh_data_ref() const override { return &sh_data_host_[0]; }

    GpuImage get_native_raw_pixels() const override;

    void set_native_raw_pixels_state(const eGPUResState state) override {
        raw_filtered_buf_.resource_state = eResState(state);
    }

    void set_command_buffer(const GpuCommandBuffer cmd_buf) override {
        // external_cmd_buf_ is honored by VK only - DX has no such hook, MTL interop is not implemented
        external_cmd_buf_ = cmd_buf;
        ctx_->frame_cpu_synced[cmd_buf.index] = false;
    }

    void Resize(int w, int h) override;
    void Clear(const color_rgba_t &c) override;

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
    void ResetStats() override { stats_ = {0}; }

    unet_filter_properties_t
    InitUNetFilter(bool alias_memory,
                   const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) override;
};
} // namespace Ray::NS

inline Ray::NS::Renderer::~Renderer() {
    pixel_readback_buf_.Unmap();
    if (base_color_readback_buf_) {
        base_color_readback_buf_.Unmap();
    }
    if (depth_normals_readback_buf_) {
        depth_normals_readback_buf_.Unmap();
    }
    if (variance_readback_buf_) {
        variance_readback_buf_.Unmap();
    }
}

inline Ray::SceneBase *Ray::NS::Renderer::CreateScene() {
    return new NS::Scene(ctx_.get(), use_hwrt_, use_bindless_, use_tex_compression_, use_spatial_cache_);
}

inline void Ray::NS::Renderer::Resize(const int w, const int h) {
    if (w_ == w && h_ == h) {
        return;
    }

    // must precede BucketPermEntries_() below: it sizes bucket_perm_buf_ from w_/h_
    w_ = w;
    h_ = h;

    const int num_pixels = w * h;

    { // Frame images
        ImgParams params;
        params.w = w;
        params.h = h;
        params.format = eFormat::RGBA32F;
        params.usage = Bitmask<eImgUsage>(eImgUsage::Sampled) | eImgUsage::Storage | eImgUsage::Transfer;
        params.sampling.wrap = eWrap::ClampToEdge;

        temp_buf0_ = Image{"Temp Image 0", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
        temp_buf1_ = Image{"Temp Image 1", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
        full_buf_ = Image{"Full Image", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
        half_buf_ = Image{"Half Image [1]", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
        base_color_buf_ = Image{"Base Color Image", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
        temp_depth_normals_buf_ =
            Image{"Temp Depth-Normals Image", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
        depth_normals_buf_ = Image{"Depth-Normals Image", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
        final_buf_ = Image{"Final Image", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
        raw_filtered_buf_ =
            Image{"Raw Filtered Final Image", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
        { // Image that holds required sample count per pixel
            ImgParams uparams = params;
            uparams.format = eFormat::R16UI;
            required_samples_buf_ =
                Image{"Required samples Image", ctx_.get(), uparams, ctx_->default_mem_allocs(), ctx_->log()};
        }
    }

    { // Sampler with black border
        SamplingParams params;
        params.wrap = eWrap::ClampToBorder;
        zero_border_sampler_ = Sampler{ctx_.get(), params};
    }

    if (frame_pixels_) {
        pixel_readback_buf_.Unmap();
        frame_pixels_ = nullptr;
    }
    pixel_readback_buf_ = Buffer{"Px Readback Buf", ctx_.get(), eBufType::Readback,
                                 uint32_t(round_up(4 * w * sizeof(float), ImageDataPitchAlignment) * h)};
    frame_pixels_ = (const color_rgba_t *)pixel_readback_buf_.Map(true /* persistent */);

    if (base_color_readback_buf_) {
        base_color_readback_buf_.Unmap();
        base_color_pixels_ = nullptr;
    }
    base_color_readback_buf_ = Buffer{"Base Color Stage Buf", ctx_.get(), eBufType::Readback,
                                      uint32_t(round_up(4 * w * sizeof(float), ImageDataPitchAlignment) * h)};
    base_color_pixels_ = (const color_rgba_t *)base_color_readback_buf_.Map(true /* persistent */);
    if (depth_normals_readback_buf_) {
        depth_normals_readback_buf_.Unmap();
        depth_normals_pixels_ = nullptr;
    }
    depth_normals_readback_buf_ = Buffer{"Depth Normals Stage Buf", ctx_.get(), eBufType::Readback,
                                         uint32_t(round_up(4 * w * sizeof(float), ImageDataPitchAlignment) * h)};
    depth_normals_pixels_ = (const color_rgba_t *)depth_normals_readback_buf_.Map(true /* persistent */);
    if (variance_readback_buf_) {
        variance_readback_buf_.Unmap();
        variance_pixels_ = nullptr;
    }
    variance_readback_buf_ = Buffer{"Variance Stage Buf", ctx_.get(), eBufType::Readback,
                                    uint32_t(round_up(4 * w * sizeof(float), ImageDataPitchAlignment) * h)};
    variance_pixels_ = (const color_rgba_t *)variance_readback_buf_.Map(true /* persistent */);

    prim_rays_buf_ =
        Buffer{"Primary Rays", ctx_.get(), eBufType::Storage, uint32_t(sizeof(Types::ray_data_t) * num_pixels)};
    secondary_rays_buf_ =
        Buffer{"Secondary Rays", ctx_.get(), eBufType::Storage, uint32_t(sizeof(Types::ray_data_t) * num_pixels)};
    shadow_rays_buf_ =
        Buffer{"Shadow Rays", ctx_.get(), eBufType::Storage, uint32_t(sizeof(Types::shadow_ray_t) * num_pixels)};
    prim_hits_buf_ =
        Buffer{"Primary Hits", ctx_.get(), eBufType::Storage, uint32_t(sizeof(Types::hit_data_t) * num_pixels)};

    ray_hashes_bufs_[0] =
        Buffer{"Sort Indices #0", ctx_.get(), eBufType::Storage, uint32_t(sizeof(uint32_t) * num_pixels)};
    ray_hashes_bufs_[1] =
        Buffer{"Sort Indices #1", ctx_.get(), eBufType::Storage, uint32_t(sizeof(uint32_t) * num_pixels)};

    bucket_keys_buf_ = Buffer{"Bucket Keys", ctx_.get(), eBufType::Storage, uint32_t(sizeof(uint32_t) * num_pixels)};
    bucket_perm_buf_ =
        Buffer{"Bucket Perm", ctx_.get(), eBufType::Storage, uint32_t(sizeof(uint32_t) * BucketPermEntries_())};
    bucket_mix_weights_buf_ =
        Buffer{"Bucket Mix Weights", ctx_.get(), eBufType::Storage, uint32_t(sizeof(float) * num_pixels)};

    if (use_spatial_cache_) {
        const int cache_w = w / RAD_CACHE_DOWNSAMPLING_FACTOR, cache_h = h / RAD_CACHE_DOWNSAMPLING_FACTOR;
        temp_cache_data_buf_ = Buffer{"Temp Cache Data", ctx_.get(), eBufType::Storage,
                                      uint32_t(sizeof(cache_data_t) * cache_w * cache_h)};
        if (!ctx_->int64_atomics_supported()) {
            temp_lock_buf_ = Buffer{"Temp Lock Buffer", ctx_.get(), eBufType::Storage,
                                    uint32_t(sizeof(uint32_t) * HASH_GRID_CACHE_ENTRIES_COUNT)};
        }
    }

    if (unet_tensors_heap_) {
        CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
        UpdateUNetFilterMemory(cmd_buf);
        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
    }

    Clear(color_rgba_t{});
}

inline uint32_t Ray::NS::Renderer::BucketPermEntries_() const {
    // every used (bucket, key) cell pads up to a whole invocation: at most pad_unit-1 slots per cell
    return w_ * h_ + (BUCKET_PAD_UNIT - 1u) * NUM_SHADING_BUCKETS * key_space_;
}

inline void Ray::NS::Renderer::EnsureBucketPartition_(const uint32_t materials_count) {
    // keys are material indices; the non-material buckets all key 0, so the grid row is material-sized
    assert(materials_count < (1u << 14) && "material keys must fit the 14-bit tri_materials packing");
    const uint32_t key_space = materials_count + 1;
    if (key_space <= key_space_) {
        return;
    }

    // grown generously: a scene adds materials while it loads, and a resize is a queue drain
    key_space_ = round_up(key_space, 256u);
    const uint32_t grid_size = 2u * key_space_ * NUM_SHADING_BUCKETS * uint32_t(sizeof(uint32_t));

    bucket_grid_buf_ = Buffer{"Bucket Grid", ctx_.get(), eBufType::Storage, grid_size};
    bucket_perm_buf_.Resize(uint32_t(sizeof(uint32_t) * BucketPermEntries_()));

    CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
    // the key pass atomicAdd's into the histogram, so it must start zeroed
    bucket_grid_buf_.Fill(0, grid_size, 0, cmd_buf);
    EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
}

inline void Ray::NS::Renderer::UpdateFilterTable(CommandBuffer cmd_buf, const ePixelFilter filter, float filter_width) {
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

    // TODO: Avoid unnecessary copy
    const std::vector<float> filter_table =
        Ray::CDFInverted(FILTER_TABLE_SIZE, 0.0f, filter_width * 0.5f,
                         std::bind(filter_func, std::placeholders::_1, filter_width), true /* make_symmetric */);

    Buffer stage_buf("Filter Table Stage", ctx_.get(), eBufType::Upload, FILTER_TABLE_SIZE * sizeof(float));
    { // Update stage buffer
        uint8_t *stage_data = stage_buf.Map();
        memcpy(stage_data, filter_table.data(), FILTER_TABLE_SIZE * sizeof(float));
        stage_buf.Unmap();
    }

    filter_table_ = Buffer{"Filter Table", ctx_.get(), eBufType::Storage, FILTER_TABLE_SIZE * sizeof(float)};

    CopyBufferToBuffer(stage_buf, 0, filter_table_, 0, FILTER_TABLE_SIZE * sizeof(float), cmd_buf);
}

#pragma warning(push)
#pragma warning(disable : 6262) // Function uses a lot of stack

inline Ray::unet_filter_properties_t
Ray::NS::Renderer::InitUNetFilter(const bool alias_memory,
                                  const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) {
    CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());

    Buffer temp_upload_buf;

    if (use_fp16_) {
        const int total_count = SetupUNetWeights<uint16_t>(16, nullptr, nullptr);

        temp_upload_buf =
            Buffer{"UNet Weights CBN Upload", ctx_.get(), eBufType::Upload, uint32_t(total_count * sizeof(uint16_t))};
        unet_weights_ =
            Buffer{"UNet Weights CBN", ctx_.get(), eBufType::Storage, uint32_t(total_count * sizeof(uint16_t))};

        uint16_t *out_weights = (uint16_t *)temp_upload_buf.Map();
        SetupUNetWeights(16, &unet_offsets_, out_weights);
        temp_upload_buf.Unmap();

        CopyBufferToBuffer(temp_upload_buf, 0, unet_weights_, 0, sizeof(uint16_t) * total_count, cmd_buf);
    } else {
        const int total_count = SetupUNetWeights<float>(16, nullptr, nullptr);

        temp_upload_buf =
            Buffer{"UNet Weights CBN Upload", ctx_.get(), eBufType::Upload, uint32_t(total_count * sizeof(float))};
        unet_weights_ =
            Buffer{"UNet Weights CBN", ctx_.get(), eBufType::Storage, uint32_t(total_count * sizeof(float))};

        float *out_weights = (float *)temp_upload_buf.Map();
        SetupUNetWeights(16, &unet_offsets_, out_weights);
        temp_upload_buf.Unmap();

        CopyBufferToBuffer(temp_upload_buf, 0, unet_weights_, 0, sizeof(float) * total_count, cmd_buf);
    }

    const TransitionInfo res_transitions[] = {{&unet_weights_, eResState::ShaderResource}};
    TransitionResourceStates(cmd_buf, AllStages, AllStages, res_transitions);

    unet_alias_memory_ = alias_memory;
    UpdateUNetFilterMemory(cmd_buf);

    EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());

    const int el_sz = use_fp16_ ? sizeof(uint16_t) : sizeof(float);

    temp_upload_buf.FreeImmediate();

    unet_offsets_.enc_conv0_weight *= el_sz;
    unet_offsets_.enc_conv0_bias *= el_sz;
    unet_offsets_.enc_conv1_weight *= el_sz;
    unet_offsets_.enc_conv1_bias *= el_sz;
    unet_offsets_.enc_conv2_weight *= el_sz;
    unet_offsets_.enc_conv2_bias *= el_sz;
    unet_offsets_.enc_conv3_weight *= el_sz;
    unet_offsets_.enc_conv3_bias *= el_sz;
    unet_offsets_.enc_conv4_weight *= el_sz;
    unet_offsets_.enc_conv4_bias *= el_sz;
    unet_offsets_.enc_conv5a_weight *= el_sz;
    unet_offsets_.enc_conv5a_bias *= el_sz;
    unet_offsets_.enc_conv5b_weight *= el_sz;
    unet_offsets_.enc_conv5b_bias *= el_sz;
    unet_offsets_.dec_conv4a_weight *= el_sz;
    unet_offsets_.dec_conv4a_bias *= el_sz;
    unet_offsets_.dec_conv4b_weight *= el_sz;
    unet_offsets_.dec_conv4b_bias *= el_sz;
    unet_offsets_.dec_conv3a_weight *= el_sz;
    unet_offsets_.dec_conv3a_bias *= el_sz;
    unet_offsets_.dec_conv3b_weight *= el_sz;
    unet_offsets_.dec_conv3b_bias *= el_sz;
    unet_offsets_.dec_conv2a_weight *= el_sz;
    unet_offsets_.dec_conv2a_bias *= el_sz;
    unet_offsets_.dec_conv2b_weight *= el_sz;
    unet_offsets_.dec_conv2b_bias *= el_sz;
    unet_offsets_.dec_conv1a_weight *= el_sz;
    unet_offsets_.dec_conv1a_bias *= el_sz;
    unet_offsets_.dec_conv1b_weight *= el_sz;
    unet_offsets_.dec_conv1b_bias *= el_sz;
    unet_offsets_.dec_conv0_weight *= el_sz;
    unet_offsets_.dec_conv0_bias *= el_sz;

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

    if (!pi_.convolution_Img_9_32) {
        if (!InitUNetFilterPipelines(parallel_for)) {
            throw std::runtime_error("Error initializing pipeline!");
        }
        // Release shader modules
        sh_ = {};
    }

    return out_props;
}

#pragma warning(pop)

inline void Ray::NS::Renderer::UpdateUNetFilterMemory(CommandBuffer cmd_buf) {
    unet_tensors_heap_ = {};
    if (!unet_weights_) {
        return;
    }

    const int el_sz = use_fp16_ ? sizeof(uint16_t) : sizeof(float);

    const int required_memory =
        SetupUNetFilter(w_, h_, unet_alias_memory_, true, unet_tensors_, unet_alias_dependencies_);
    unet_tensors_heap_ = Buffer{"UNet Tensors", ctx_.get(), eBufType::Storage, uint32_t(required_memory * el_sz)};

    if (use_fp16_) {
#ifndef NDEBUG
        const uint32_t fill_val = (f32_to_f16(NAN) << 16) | f32_to_f16(NAN);
#else
        const uint32_t fill_val = 0;
#endif
        unet_tensors_heap_.Fill(0, required_memory * el_sz, fill_val, cmd_buf);
    } else {
#ifndef NDEBUG
        const float fill_val = NAN;
#else
        const float fill_val = 0.0f;
#endif
        unet_tensors_heap_.Fill(0, required_memory * el_sz, reinterpret_cast<const uint32_t &>(fill_val), cmd_buf);
    }

    unet_tensors_.enc_conv0_offset *= el_sz;
    unet_tensors_.enc_conv0_size *= el_sz;
    unet_tensors_.pool1_offset *= el_sz;
    unet_tensors_.pool1_size *= el_sz;
    unet_tensors_.pool2_offset *= el_sz;
    unet_tensors_.pool2_size *= el_sz;
    unet_tensors_.pool3_offset *= el_sz;
    unet_tensors_.pool3_size *= el_sz;
    unet_tensors_.pool4_offset *= el_sz;
    unet_tensors_.pool4_size *= el_sz;
    unet_tensors_.enc_conv5a_offset *= el_sz;
    unet_tensors_.enc_conv5a_size *= el_sz;
    unet_tensors_.upsample4_offset *= el_sz;
    unet_tensors_.upsample4_size *= el_sz;
    unet_tensors_.dec_conv4a_offset *= el_sz;
    unet_tensors_.dec_conv4a_size *= el_sz;
    unet_tensors_.upsample3_offset *= el_sz;
    unet_tensors_.upsample3_size *= el_sz;
    unet_tensors_.dec_conv3a_offset *= el_sz;
    unet_tensors_.dec_conv3a_size *= el_sz;
    unet_tensors_.upsample2_offset *= el_sz;
    unet_tensors_.upsample2_size *= el_sz;
    unet_tensors_.dec_conv2a_offset *= el_sz;
    unet_tensors_.dec_conv2a_size *= el_sz;
    unet_tensors_.upsample1_offset *= el_sz;
    unet_tensors_.upsample1_size *= el_sz;
    unet_tensors_.dec_conv1a_offset *= el_sz;
    unet_tensors_.dec_conv1a_size *= el_sz;
    unet_tensors_.dec_conv1b_offset *= el_sz;
    unet_tensors_.dec_conv1b_size *= el_sz;
}

inline void Ray::NS::Renderer::TransitionSceneResources(CommandBuffer cmd_buf, const scene_data_t &sc_data) const {
    SmallVector<TransitionInfo, 16> res_transitions;

    for (const auto &tex_atlas : sc_data.tex_atlases) {
        if (tex_atlas.resource_state != eResState::ShaderResource) {
            res_transitions.emplace_back(&tex_atlas, eResState::ShaderResource);
        }
    }

    if (sc_data.vtx_indices && sc_data.vtx_indices.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.vtx_indices, eResState::ShaderResource);
    }
    if (sc_data.vertices && sc_data.vertices.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.vertices, eResState::ShaderResource);
    }
    if (sc_data.nodes && sc_data.nodes.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.nodes, eResState::ShaderResource);
    }
    if (sc_data.leaf_prims && sc_data.leaf_prims.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.leaf_prims, eResState::ShaderResource);
    }
    if (sc_data.tris && sc_data.tris.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.tris, eResState::ShaderResource);
    }
    if (sc_data.tri_indices && sc_data.tri_indices.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.tri_indices, eResState::ShaderResource);
    }
    if (sc_data.tri_materials && sc_data.tri_materials.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.tri_materials, eResState::ShaderResource);
    }
    if (sc_data.materials && sc_data.materials.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.materials, eResState::ShaderResource);
    }
    if (sc_data.material_buckets && sc_data.material_buckets.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.material_buckets, eResState::ShaderResource);
    }
    if (sc_data.atlas_textures && sc_data.atlas_textures.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.atlas_textures, eResState::ShaderResource);
    }
    if (!sc_data.lights.empty() && sc_data.lights.gpu_buf().resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.lights.gpu_buf(), eResState::ShaderResource);
    }
    if (sc_data.li_indices && sc_data.li_indices.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.li_indices, eResState::ShaderResource);
    }
    if (sc_data.env_qtree.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.env_qtree, eResState::ShaderResource);
    }
    if (sc_data.atmosphere_params.resource_state != eResState::UniformBuffer) {
        res_transitions.emplace_back(&sc_data.atmosphere_params, eResState::UniformBuffer);
    }
    if (sc_data.transmittance_lut.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.transmittance_lut, eResState::ShaderResource);
    }
    if (sc_data.multiscatter_lut.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.multiscatter_lut, eResState::ShaderResource);
    }
    if (sc_data.moon_tex && sc_data.moon_tex.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.moon_tex, eResState::ShaderResource);
    }
    if (sc_data.weather_tex && sc_data.weather_tex.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.weather_tex, eResState::ShaderResource);
    }
    if (sc_data.cirrus_tex && sc_data.cirrus_tex.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.cirrus_tex, eResState::ShaderResource);
    }
    if (sc_data.curl_tex && sc_data.curl_tex.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.curl_tex, eResState::ShaderResource);
    }
    if (sc_data.noise3d_tex.handle() && sc_data.noise3d_tex.resource_state != eResState::ShaderResource) {
        res_transitions.emplace_back(&sc_data.noise3d_tex, eResState::ShaderResource);
    }

    TransitionResourceStates(cmd_buf, AllStages, AllStages, res_transitions);
}

inline void Ray::NS::Renderer::InitEnergyCompensationLUTs() {
    auto upload_lut = [&](Image &img, const char *name, const float *data, const int w, const int h, const int d,
                          const eFormat format) {
        ImgParams params = {};
        params.w = w;
        params.h = h;
        params.d = (d == 1) ? 0 : d;
        params.format = format;
        params.usage = Bitmask<eImgUsage>(eImgUsage::Sampled) | eImgUsage::Transfer;
        params.sampling.filter = eFilter::Bilinear; // hardware linear filtering (trilinear for the 3D tables)
        params.sampling.wrap = eWrap::ClampToEdge;

        img = Image{name, ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};

        const int bpp = (format == eFormat::RGBA32F) ? 16 : 4;
        const int row_len = w * bpp;
        const int row_pitch = round_up(row_len, ImageDataPitchAlignment);
        const int data_len = row_pitch * h * d;

        CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());

        Buffer stage_buf{name, ctx_.get(), eBufType::Upload, uint32_t(data_len)};
        uint8_t *mapped_ptr = stage_buf.Map();
        const uint8_t *src = reinterpret_cast<const uint8_t *>(data);
        for (int row = 0; row < h * d; ++row) {
            memcpy(&mapped_ptr[row * row_pitch], &src[row * row_len], row_len);
        }
        stage_buf.Unmap();

        img.SetSubImage(0, 0, 0, 0, w, h, d, format, stage_buf, cmd_buf, 0, row_len * h * d);

        const TransitionInfo res_transitions[] = {{&img, eResState::ShaderResource}};
        TransitionResourceStates(cmd_buf, AllStages, AllStages, res_transitions);

        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
        stage_buf.FreeImmediate();
    };

    upload_lut(sheen_ltc_lut_, "Sheen LTC LUT", &__sheen_ltc_lut[0][0][0], 32, 32, 1, eFormat::RGBA32F);
    upload_lut(ggx_e_lut_, "GGX E LUT", &ggx_E[0][0], 32, 32, 1, eFormat::R32F);
    upload_lut(ggx_eavg_lut_, "GGX Eavg LUT", &ggx_Eavg[0], 32, 1, 1, eFormat::R32F);
    upload_lut(ggx_e_glass_lut_, "GGX E Glass LUT", &ggx_E_glass[0][0][0], 16, 16, 16, eFormat::R32F);
    upload_lut(ggx_e_glass_inv_lut_, "GGX E Glass Inv LUT", &ggx_E_glass_inv[0][0][0], 16, 16, 16, eFormat::R32F);
    upload_lut(ggx_eavg_glass_lut_, "GGX Eavg Glass LUT", &ggx_Eavg_glass[0][0], 16, 16, 1, eFormat::R32F);
    upload_lut(ggx_eavg_glass_inv_lut_, "GGX Eavg Glass Inv LUT", &ggx_Eavg_glass_inv[0][0], 16, 16, 1, eFormat::R32F);
}

inline int Ray::NS::Renderer::RadixSort(CommandBuffer cmd_buf, const Buffer &indir_args, Buffer _hashes[2],
                                        const Buffer &rays, const float root_min[3], const float cell_size[3]) {
    DebugMarker _0(ctx_.get(), cmd_buf, "Radix Sort");

    // Block-local sort: one dispatch, no cross-block coordination; result lands in _hashes[1].
    kernel_SortLocal(cmd_buf, indir_args, 6, rays, root_min, cell_size, counters_buf_, 6, _hashes[1]);
    return 1;
}
