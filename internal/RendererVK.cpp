#include "RendererVK.h"

#include <functional>
#include <utility>

#include "CDFUtils.h"
#include "Core.h"
#include "SceneVK.h"
#include "UNetFilter.h"
#include "inflate/Inflate.h"

#include "Vk/BufferVK.h"
#include "Vk/DebugMarkerVK.h"
#include "Vk/DrawCallVK.h"
#include "Vk/ImageVK.h"
#include "Vk/PipelineVK.h"
#include "Vk/ProgramVK.h"
#include "Vk/SamplerVK.h"
#include "Vk/ShaderVK.h"

#include "../Log.h"

#include "shaders/bucket_common.h"
#include "shaders/sort_common.h"
#include "shaders/types.h"

#define DEBUG_HWRT 0
#define RUN_IN_LOCKSTEP 0
#define ENABLE_RT_PIPELINE 0

static_assert(sizeof(Types::tri_accel_t) == sizeof(Ray::tri_accel_t));
static_assert(sizeof(Types::bvh_node_t) == sizeof(Ray::bvh_node_t));
static_assert(sizeof(Types::bvh2_node_t) == sizeof(Ray::bvh2_node_t));
static_assert(sizeof(Types::light_bvh_node_t) == sizeof(Ray::light_bvh_node_t));
static_assert(sizeof(Types::light_wbvh_node_t) == sizeof(Ray::light_wbvh_node_t));
static_assert(sizeof(Types::cwbvh_node_t) == sizeof(Ray::cwbvh_node_t));
static_assert(offsetof(Types::cwbvh_node_t, ch_bbox_min) == offsetof(Ray::cwbvh_node_t, ch_bbox_min));
static_assert(offsetof(Types::cwbvh_node_t, ch_bbox_max) == offsetof(Ray::cwbvh_node_t, ch_bbox_max));
static_assert(offsetof(Types::cwbvh_node_t, ch_exp) == offsetof(Ray::cwbvh_node_t, ch_exp));
static_assert(offsetof(Types::cwbvh_node_t, child_base_imask) == offsetof(Ray::cwbvh_node_t, child_base_imask));
static_assert(offsetof(Types::cwbvh_node_t, prim_base) == offsetof(Ray::cwbvh_node_t, prim_base));
static_assert(offsetof(Types::cwbvh_node_t, meta4_0) == offsetof(Ray::cwbvh_node_t, meta4[0]));
static_assert(offsetof(Types::cwbvh_node_t, meta4_1) == offsetof(Ray::cwbvh_node_t, meta4[1]));
static_assert(sizeof(Types::light_cwbvh_node_t) == sizeof(Ray::light_cwbvh_node_t));
static_assert(sizeof(Types::vertex_t) == sizeof(Ray::vertex_t));
static_assert(sizeof(Types::mesh_t) == sizeof(Ray::mesh_t));
static_assert(sizeof(Types::mesh_instance_t) == sizeof(Ray::mesh_instance_t));
static_assert(sizeof(Types::light_t) == sizeof(Ray::light_t));
static_assert(sizeof(Types::material_t) == sizeof(Ray::material_t));
static_assert(sizeof(Types::atlas_texture_t) == sizeof(Ray::atlas_texture_t));
static_assert(sizeof(Types::ray_chunk_t) == sizeof(Ray::ray_chunk_t));
static_assert(sizeof(Types::atmosphere_params_t) == sizeof(Ray::atmosphere_params_t));

static_assert(Types::LIGHT_TYPE_SPHERE == Ray::LIGHT_TYPE_SPHERE);
static_assert(Types::LIGHT_TYPE_DIR == Ray::LIGHT_TYPE_DIR);
static_assert(Types::LIGHT_TYPE_LINE == Ray::LIGHT_TYPE_LINE);
static_assert(Types::LIGHT_TYPE_RECT == Ray::LIGHT_TYPE_RECT);
static_assert(Types::LIGHT_TYPE_DISK == Ray::LIGHT_TYPE_DISK);
static_assert(Types::LIGHT_TYPE_TRI == Ray::LIGHT_TYPE_TRI);
static_assert(Types::FILTER_BOX == int(Ray::ePixelFilter::Box));
static_assert(Types::FILTER_GAUSSIAN == int(Ray::ePixelFilter::Gaussian));
static_assert(Types::FILTER_BLACKMAN_HARRIS == int(Ray::ePixelFilter::BlackmanHarris));
static_assert(Types::FILTER_TABLE_SIZE == Ray::FILTER_TABLE_SIZE);

static_assert(int(Ray::eGPUResState::RenderTarget) == int(Ray::Vk::eResState::RenderTarget));
static_assert(int(Ray::eGPUResState::UnorderedAccess) == int(Ray::Vk::eResState::UnorderedAccess));
static_assert(int(Ray::eGPUResState::DepthRead) == int(Ray::Vk::eResState::DepthRead));
static_assert(int(Ray::eGPUResState::DepthWrite) == int(Ray::Vk::eResState::DepthWrite));
static_assert(int(Ray::eGPUResState::ShaderResource) == int(Ray::Vk::eResState::ShaderResource));
static_assert(int(Ray::eGPUResState::CopyDst) == int(Ray::Vk::eResState::CopyDst));
static_assert(int(Ray::eGPUResState::CopySrc) == int(Ray::Vk::eResState::CopySrc));

namespace Ray {
extern const int LUT_DIMS;
extern const uint32_t *transform_luts[];
namespace Vk {
#include "shaders/output/bucket_key_primary.comp.spv.inl"
#include "shaders/output/bucket_key_primary_bindless.comp.spv.inl"
#include "shaders/output/bucket_key_primary_update.comp.spv.inl"
#include "shaders/output/bucket_key_primary_update_bindless.comp.spv.inl"
#include "shaders/output/bucket_key_secondary.comp.spv.inl"
#include "shaders/output/bucket_key_secondary_bindless.comp.spv.inl"
#include "shaders/output/bucket_key_secondary_update.comp.spv.inl"
#include "shaders/output/bucket_key_secondary_update_bindless.comp.spv.inl"
#include "shaders/output/bucket_scan.comp.spv.inl"
#include "shaders/output/bucket_scatter.comp.spv.inl"
#include "shaders/output/convolution_112_112_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_112_112_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_112_112_fp16.comp.spv.inl"
#include "shaders/output/convolution_112_112_fp32.comp.spv.inl"
#include "shaders/output/convolution_32_32_Downsample_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_32_32_Downsample_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_32_32_Downsample_fp16.comp.spv.inl"
#include "shaders/output/convolution_32_32_Downsample_fp32.comp.spv.inl"
#include "shaders/output/convolution_32_3_img_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_32_3_img_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_32_3_img_fp16.comp.spv.inl"
#include "shaders/output/convolution_32_3_img_fp32.comp.spv.inl"
#include "shaders/output/convolution_32_48_Downsample_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_32_48_Downsample_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_32_48_Downsample_fp16.comp.spv.inl"
#include "shaders/output/convolution_32_48_Downsample_fp32.comp.spv.inl"
#include "shaders/output/convolution_48_64_Downsample_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_48_64_Downsample_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_48_64_Downsample_fp16.comp.spv.inl"
#include "shaders/output/convolution_48_64_Downsample_fp32.comp.spv.inl"
#include "shaders/output/convolution_64_32_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_64_32_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_64_32_fp16.comp.spv.inl"
#include "shaders/output/convolution_64_32_fp32.comp.spv.inl"
#include "shaders/output/convolution_64_64_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_64_64_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_64_64_fp16.comp.spv.inl"
#include "shaders/output/convolution_64_64_fp32.comp.spv.inl"
#include "shaders/output/convolution_64_80_Downsample_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_64_80_Downsample_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_64_80_Downsample_fp16.comp.spv.inl"
#include "shaders/output/convolution_64_80_Downsample_fp32.comp.spv.inl"
#include "shaders/output/convolution_80_96_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_80_96_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_80_96_fp16.comp.spv.inl"
#include "shaders/output/convolution_80_96_fp32.comp.spv.inl"
#include "shaders/output/convolution_96_96_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_96_96_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_96_96_fp16.comp.spv.inl"
#include "shaders/output/convolution_96_96_fp32.comp.spv.inl"
#include "shaders/output/convolution_Img_9_32_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_Img_9_32_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_Img_9_32_fp16.comp.spv.inl"
#include "shaders/output/convolution_Img_9_32_fp32.comp.spv.inl"
#include "shaders/output/convolution_concat_112_48_96_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_concat_112_48_96_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_concat_112_48_96_fp16.comp.spv.inl"
#include "shaders/output/convolution_concat_112_48_96_fp32.comp.spv.inl"
#include "shaders/output/convolution_concat_64_9_64_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_concat_64_9_64_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_concat_64_9_64_fp16.comp.spv.inl"
#include "shaders/output/convolution_concat_64_9_64_fp32.comp.spv.inl"
#include "shaders/output/convolution_concat_96_32_64_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_concat_96_32_64_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_concat_96_32_64_fp16.comp.spv.inl"
#include "shaders/output/convolution_concat_96_32_64_fp32.comp.spv.inl"
#include "shaders/output/convolution_concat_96_64_112_coop_16x16x16_CF16.comp.spv.inl"
#include "shaders/output/convolution_concat_96_64_112_coop_8x8x16_CF32.comp.spv.inl"
#include "shaders/output/convolution_concat_96_64_112_fp16.comp.spv.inl"
#include "shaders/output/convolution_concat_96_64_112_fp32.comp.spv.inl"
#include "shaders/output/debug_rt.comp.spv.inl"
#include "shaders/output/filter_variance.comp.spv.inl"
#include "shaders/output/intersect_area_lights.comp.spv.inl"
#include "shaders/output/intersect_scene.rchit.spv.inl"
#include "shaders/output/intersect_scene.rmiss.spv.inl"
#include "shaders/output/intersect_scene_indirect.rgen.spv.inl"
#include "shaders/output/intersect_scene_indirect_hwrt_atlas.comp.spv.inl"
#include "shaders/output/intersect_scene_indirect_hwrt_atlas_primary.comp.spv.inl"
#include "shaders/output/intersect_scene_indirect_hwrt_bindless.comp.spv.inl"
#include "shaders/output/intersect_scene_indirect_hwrt_bindless_primary.comp.spv.inl"
#include "shaders/output/intersect_scene_indirect_primary.rgen.spv.inl"
#include "shaders/output/intersect_scene_indirect_swrt_atlas_subgroup.comp.spv.inl"
#include "shaders/output/intersect_scene_indirect_swrt_atlas_subgroup_primary.comp.spv.inl"
#include "shaders/output/intersect_scene_indirect_swrt_bindless_subgroup.comp.spv.inl"
#include "shaders/output/intersect_scene_indirect_swrt_bindless_subgroup_primary.comp.spv.inl"
#include "shaders/output/intersect_scene_shadow_hwrt_atlas.comp.spv.inl"
#include "shaders/output/intersect_scene_shadow_hwrt_bindless.comp.spv.inl"
#include "shaders/output/intersect_scene_shadow_swrt_atlas_subgroup.comp.spv.inl"
#include "shaders/output/intersect_scene_shadow_swrt_bindless_subgroup.comp.spv.inl"
#include "shaders/output/mix_incremental.comp.spv.inl"
#include "shaders/output/nlm_filter.comp.spv.inl"
#include "shaders/output/postprocess.comp.spv.inl"
#include "shaders/output/prepare_indir_args.comp.spv.inl"
#include "shaders/output/primary_ray_gen_adaptive.comp.spv.inl"
#include "shaders/output/primary_ray_gen_simple.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket0.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket1.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket10.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket2.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket3.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket5.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket6.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket7.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket8.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_bucket9.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket0.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket1.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket10.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket2.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket3.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket5.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket6.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket7.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket8.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_query_bucket9.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_update_bucket0.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_update_bucket1.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_update_bucket10.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_update_bucket2.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_update_bucket3.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_update_bucket5.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_update_bucket6.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_update_bucket8.comp.spv.inl"
#include "shaders/output/shade_primary_atlas_cache_update_bucket9.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket0.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket1.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket10.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket2.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket3.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket5.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket6.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket7.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket8.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_bucket9.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket0.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket1.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket10.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket2.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket3.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket5.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket6.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket7.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket8.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_query_bucket9.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_update_bucket0.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_update_bucket1.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_update_bucket10.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_update_bucket2.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_update_bucket3.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_update_bucket5.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_update_bucket6.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_update_bucket8.comp.spv.inl"
#include "shaders/output/shade_primary_bindless_cache_update_bucket9.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_bucket0.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_bucket1.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_bucket10.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_bucket2.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_bucket3.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_bucket5.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_bucket6.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_bucket8.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_query_bucket0.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_query_bucket1.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_query_bucket10.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_query_bucket2.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_query_bucket3.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_query_bucket5.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_query_bucket6.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_query_bucket8.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_update_bucket0.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_update_bucket1.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_update_bucket10.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_update_bucket2.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_update_bucket3.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_update_bucket5.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_update_bucket6.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_update_bucket8.comp.spv.inl"
#include "shaders/output/shade_secondary_atlas_cache_update_bucket9.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_bucket0.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_bucket1.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_bucket10.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_bucket2.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_bucket3.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_bucket5.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_bucket6.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_bucket8.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_query_bucket0.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_query_bucket1.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_query_bucket10.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_query_bucket2.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_query_bucket3.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_query_bucket5.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_query_bucket6.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_query_bucket8.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_update_bucket0.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_update_bucket1.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_update_bucket10.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_update_bucket2.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_update_bucket3.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_update_bucket5.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_update_bucket6.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_update_bucket8.comp.spv.inl"
#include "shaders/output/shade_secondary_bindless_cache_update_bucket9.comp.spv.inl"
#include "shaders/output/shade_sky.comp.spv.inl"
#include "shaders/output/shade_sky_primary.comp.spv.inl"
#include "shaders/output/sort_local.comp.spv.inl"
#include "shaders/output/spatial_cache_resolve.comp.spv.inl"
#include "shaders/output/spatial_cache_update.comp.spv.inl"
#include "shaders/output/spatial_cache_update_compat.comp.spv.inl"
#include "shaders/output/spatial_cache_update_perm.comp.spv.inl"
#include "shaders/output/spatial_cache_update_perm_compat.comp.spv.inl"
} // namespace Vk
void WritePFM(std::string_view base_name, const float values[], int w, int h, int channels);
} // namespace Ray

#if 0
#undef FAR
#include <zlib.h>

#pragma comment(lib, "zlibstatic.lib")

namespace Ray {
std::vector<uint8_t> deflate_data(const uint8_t *data, const int len) {
    z_stream stream = {};

    int ret = deflateInit(&stream, Z_DEFAULT_COMPRESSION);
    if (ret != Z_OK) {
        return {};
    }

    stream.next_in = (Bytef *)data;
    stream.avail_in = len;

    std::vector<uint8_t> out_data;
    uint8_t temp_buf[4096];

    do {
        stream.next_out = temp_buf;
        stream.avail_out = sizeof(temp_buf);

        ret = deflate(&stream, Z_FINISH);
        if (ret == Z_STREAM_ERROR) {
            return {};
        }

        const int count = sizeof(temp_buf) - stream.avail_out;
        out_data.insert(end(out_data), temp_buf, temp_buf + count);
    } while (stream.avail_out == 0);

    return out_data;
}
}
#endif

#define NS Vk
#include "RendererGPU.h"
#include "RendererGPU_kernels.h"
#undef NS

namespace Ray::Vk {
void BindBindlessExtra(Context &ctx, CommandBuffer cmd_buf, const Pipeline &pipeline,
                       const BindlessTexData &bindless_tex, SmallVector<Binding, 32> & /*bindings*/) {
    assert(bindless_tex.descr_set);
    ctx.api().vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout(), 1, 1,
                                      &bindless_tex.descr_set, 0, nullptr);
}
} // namespace Ray::Vk

Ray::Vk::Renderer::Renderer(const settings_t &s, ILog *log,
                            const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) {
    ctx_ = std::make_unique<Context>();
    const bool res = ctx_->Init(log, s.vk_device, s.vk_functions, s.preferred_device, s.validation_level);
    if (!res) {
        throw std::runtime_error("Error initializing vulkan context!");
    }

    assert(Types::RAND_SAMPLES_COUNT == Ray::RAND_SAMPLES_COUNT);
    assert(Types::RAND_DIMS_COUNT == Ray::RAND_DIMS_COUNT);

    use_hwrt_ = (s.use_hwrt && ctx_->ray_query_supported());
    use_bindless_ = DecideBindless_(s);
    use_tex_compression_ = s.use_tex_compression;
    use_fp16_ = ctx_->fp16_supported();
    if (!ctx_->subgroup_supported()) {
        throw std::runtime_error("Vulkan device does not support subgroups!");
    }
    use_coop_matrix_ = ctx_->coop_mat_properties().MSize != 0;
    use_spatial_cache_ = s.use_spatial_cache && ctx_->int64_supported();
    log->Info("HWRT         is %s", use_hwrt_ ? "enabled" : "disabled");
    log->Info("Bindless     is %s", use_bindless_ ? "enabled" : "disabled");
    log->Info("Compression  is %s", use_tex_compression_ ? "enabled" : "disabled");
    log->Info("Float16      is %s", use_fp16_ ? "enabled" : "disabled");
    if (use_coop_matrix_) {
        const char *coop_mat_desc = nullptr;
        const auto &p = ctx_->coop_mat_properties();
        if (p.MSize == 16 && p.NSize == 16 && p.KSize == 16 &&
            p.CType == VkComponentTypeKHR::VK_COMPONENT_TYPE_FLOAT16_KHR) {
            coop_mat_desc = "16x16x16_CF16";
        } else if (p.MSize == 8 && p.NSize == 8 && p.KSize == 16 &&
                   p.CType == VkComponentTypeKHR::VK_COMPONENT_TYPE_FLOAT32_KHR) {
            coop_mat_desc = "8x8x16_CF32";
        }
        log->Info("CoopMatrix   is enabled (%s)", coop_mat_desc);
    } else {
        log->Info("CoopMatrix   is disabled");
    }
    log->Info("SpatialCache is %s", use_spatial_cache_ ? "enabled" : "disabled");
    log->Info("============================================================================");

    if (!InitPipelines(log, parallel_for)) {
        throw std::runtime_error("Error initializing vulkan pipelines!");
    }

    random_seq_buf_ = Buffer{"Random Seq", ctx_.get(), eBufType::Storage,
                             uint32_t(RAND_DIMS_COUNT * 2 * RAND_SAMPLES_COUNT * sizeof(uint32_t))};
    counters_buf_ = Buffer{"Counters", ctx_.get(), eBufType::Storage, sizeof(uint32_t) * 32};
    bucket_scratch_buf_ =
        Buffer{"Bucket Scratch", ctx_.get(), eBufType::Storage, sizeof(uint32_t) * BUCKET_SCRATCH_SIZE};
    indir_args_buf_[0] =
        Buffer{"Indir Args (1/2)", ctx_.get(), eBufType::Indirect, 32 * sizeof(DispatchIndirectCommand)};
    indir_args_buf_[1] =
        Buffer{"Indir Args (2/2)", ctx_.get(), eBufType::Indirect, 32 * sizeof(DispatchIndirectCommand)};

    { // zero out counters, upload random sequence
        CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());

        const uint32_t zeros[32] = {};
        counters_buf_.UpdateImmediate(0, 32 * sizeof(uint32_t), zeros, cmd_buf);

        const uint32_t bucket_zeros[BUCKET_SCRATCH_SIZE] = {};
        bucket_scratch_buf_.UpdateImmediate(0, sizeof(bucket_zeros), bucket_zeros, cmd_buf);

        Buffer temp_upload_buf{"Temp upload buf", ctx_.get(), eBufType::Upload, random_seq_buf_.size()};
        { // update stage buffer
            uint8_t *mapped_ptr = temp_upload_buf.Map();
            memcpy(mapped_ptr, __pmj02_samples, RAND_DIMS_COUNT * 2 * RAND_SAMPLES_COUNT * sizeof(uint32_t));
            temp_upload_buf.Unmap();
        }

        CopyBufferToBuffer(temp_upload_buf, 0, random_seq_buf_, 0,
                           RAND_DIMS_COUNT * 2 * RAND_SAMPLES_COUNT * sizeof(uint32_t), cmd_buf);

        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());

        temp_upload_buf.FreeImmediate();
    }

    { // create tonemap LUT texture
        ImgParams params = {};
        params.w = params.h = params.d = LUT_DIMS;
        params.usage = Bitmask<eImgUsage>(eImgUsage::Sampled) | eImgUsage::Transfer;
        params.format = eFormat::RGB10_A2;
        params.sampling.filter = eFilter::Bilinear;
        params.sampling.wrap = eWrap::ClampToEdge;

        tonemap_lut_ = Image{"Tonemap LUT", ctx_.get(), params, ctx_->default_mem_allocs(), ctx_->log()};
    }

    InitEnergyCompensationLUTs();

    Renderer::Resize(s.w, s.h);
}

Ray::eRendererType Ray::Vk::Renderer::type() const { return eRendererType::Vulkan; }

std::string_view Ray::Vk::Renderer::device_name() const { return ctx_->device_properties().deviceName; }

void Ray::Vk::Renderer::Clear(const color_rgba_t &c) {
    CommandBuffer cmd_buf = {};
    if (external_cmd_buf_.vk_cmd_buf) {
        ctx_->backend_frame = external_cmd_buf_.index;
        cmd_buf = external_cmd_buf_.vk_cmd_buf;
    } else {
        cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
    }

    const TransitionInfo img_transitions[] = {{&full_buf_, ResStateForClear},
                                              {&half_buf_, ResStateForClear},
                                              {&final_buf_, ResStateForClear},
                                              {&raw_filtered_buf_, ResStateForClear},
                                              {&base_color_buf_, ResStateForClear},
                                              {&depth_normals_buf_, ResStateForClear},
                                              {&required_samples_buf_, ResStateForClear}};
    TransitionResourceStates(cmd_buf, AllStages, AllStages, img_transitions);

    ClearColorImage(full_buf_, c.v, cmd_buf);
    ClearColorImage(half_buf_, c.v, cmd_buf);
    ClearColorImage(final_buf_, c.v, cmd_buf);
    ClearColorImage(raw_filtered_buf_, c.v, cmd_buf);

    static const float rgba_zero[] = {0.0f, 0.0f, 0.0f, 0.0f};
    ClearColorImage(base_color_buf_, rgba_zero, cmd_buf);
    ClearColorImage(depth_normals_buf_, rgba_zero, cmd_buf);

    { // Clear integer texture
        static const uint32_t rgba[4] = {0xffff, 0xffff, 0xffff, 0xffff};
        ClearColorImage(required_samples_buf_, rgba, cmd_buf);
    }

    if (!external_cmd_buf_.vk_cmd_buf) {
        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
    }
}

void Ray::Vk::Renderer::RenderScene(const SceneBase &scene, RegionContext &region) {
    const auto &s = dynamic_cast<const Vk::Scene &>(scene);
    // the partition grid and the perm pad slack scale with the scene, not the resolution
    EnsureBucketPartition_(uint32_t(s.material_buckets_.size()));

    float root_min[3], cell_size[3];
    for (int i = 0; i < 3; ++i) {
        root_min[i] = s.tlas_root_node_.bbox_min[i];
        const float extent = s.tlas_root_node_.bbox_max[i] - root_min[i];
        // HWRT keeps tlas_root_ empty but keeps the bbox valid; guard the empty-scene case
        cell_size[i] = extent > 0.0f ? extent / 255.0f : 1.0f;
    }

    ++region.iteration;

    const Ray::camera_t &cam = s.cams_[s.current_cam()._index];
    const float cam_exposure = std::pow(2.0f, cam.exposure);

    // TODO: Use common command buffer for all uploads
    if (cam.filter != filter_table_filter_ || cam.filter_width != filter_table_width_) {
        CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());

        UpdateFilterTable(cmd_buf, cam.filter, cam.filter_width);
        filter_table_filter_ = cam.filter;
        filter_table_width_ = cam.filter_width;

        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
    }

    if (loaded_view_transform_ != cam.view_transform) {
        if (cam.view_transform != eViewTransform::Standard) {
            CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());

            const uint32_t data_len = LUT_DIMS * LUT_DIMS * LUT_DIMS * sizeof(uint32_t);
            Buffer temp_upload_buf{"Temp tonemap LUT upload", ctx_.get(), eBufType::Upload, data_len};
            { // update stage buffer
                uint32_t *mapped_ptr = reinterpret_cast<uint32_t *>(temp_upload_buf.Map());
                const uint32_t *lut = transform_luts[int(cam.view_transform)];

                memcpy(mapped_ptr, lut, data_len);

                temp_upload_buf.Unmap();
            }

            const TransitionInfo res_transitions[] = {{&temp_upload_buf, eResState::CopySrc},
                                                      {&tonemap_lut_, eResState::CopyDst}};
            TransitionResourceStates(cmd_buf, AllStages, AllStages, res_transitions);

            tonemap_lut_.SetSubImage(0, 0, 0, 0, LUT_DIMS, LUT_DIMS, LUT_DIMS, eFormat::RGB10_A2, temp_upload_buf,
                                     cmd_buf, 0, data_len);

            EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf,
                                  ctx_->temp_command_pool());

            temp_upload_buf.FreeImmediate();
        }
        loaded_view_transform_ = cam.view_transform;
    }

    cache_grid_params_t cache_grid_params;
    memcpy(cache_grid_params.cam_pos_curr, cam.origin, 3 * sizeof(float));
    cache_grid_params.exposure = cam_exposure;

    CommandBuffer cmd_buf = {};
    if (external_cmd_buf_.vk_cmd_buf) {
        ctx_->backend_frame = external_cmd_buf_.index;
        cmd_buf = external_cmd_buf_.vk_cmd_buf;
    }

#if !RUN_IN_LOCKSTEP
    if (!external_cmd_buf_.vk_cmd_buf) {
        ctx_->api().vkWaitForFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame), VK_TRUE,
                                    UINT64_MAX);
        ctx_->api().vkResetFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame));
    }
#endif

    const bool reset_queries = !ctx_->frame_cpu_synced[ctx_->backend_frame] || RUN_IN_LOCKSTEP;
    if (!ctx_->frame_cpu_synced[ctx_->backend_frame] || RUN_IN_LOCKSTEP) {
        ctx_->ReadbackTimestampQueries(ctx_->backend_frame);
        HarvestDenoiseStats_();
        ctx_->DestroyDeferredResources(ctx_->backend_frame);
        ctx_->default_descr_alloc()->Reset();
        ctx_->frame_cpu_synced[ctx_->backend_frame] = true;
    }

    stats_.time_primary_ray_gen_us = ctx_->GetTimestampIntervalDurationUs(
        timestamps_[ctx_->backend_frame].primary_ray_gen[0], timestamps_[ctx_->backend_frame].primary_ray_gen[1]);
    stats_.time_primary_trace_us = ctx_->GetTimestampIntervalDurationUs(
        timestamps_[ctx_->backend_frame].primary_trace[0], timestamps_[ctx_->backend_frame].primary_trace[1]);
    stats_.time_primary_shade_us = ctx_->GetTimestampIntervalDurationUs(
        timestamps_[ctx_->backend_frame].primary_shade[0], timestamps_[ctx_->backend_frame].primary_shade[1]);
    stats_.time_primary_shadow_us = ctx_->GetTimestampIntervalDurationUs(
        timestamps_[ctx_->backend_frame].primary_shadow[0], timestamps_[ctx_->backend_frame].primary_shadow[1]);

    stats_.time_secondary_sort_us = 0;
    for (int i = 0; i < int(timestamps_[ctx_->backend_frame].secondary_sort.size()); i += 2) {
        stats_.time_secondary_sort_us +=
            ctx_->GetTimestampIntervalDurationUs(timestamps_[ctx_->backend_frame].secondary_sort[i + 0],
                                                 timestamps_[ctx_->backend_frame].secondary_sort[i + 1]);
    }

    stats_.time_secondary_trace_us = 0;
    for (int i = 0; i < int(timestamps_[ctx_->backend_frame].secondary_trace.size()); i += 2) {
        stats_.time_secondary_trace_us +=
            ctx_->GetTimestampIntervalDurationUs(timestamps_[ctx_->backend_frame].secondary_trace[i + 0],
                                                 timestamps_[ctx_->backend_frame].secondary_trace[i + 1]);
    }

    stats_.time_secondary_shade_us = 0;
    for (int i = 0; i < int(timestamps_[ctx_->backend_frame].secondary_shade.size()); i += 2) {
        stats_.time_secondary_shade_us +=
            ctx_->GetTimestampIntervalDurationUs(timestamps_[ctx_->backend_frame].secondary_shade[i + 0],
                                                 timestamps_[ctx_->backend_frame].secondary_shade[i + 1]);
    }

    stats_.time_secondary_shadow_us = 0;
    for (int i = 0; i < int(timestamps_[ctx_->backend_frame].secondary_shadow.size()); i += 2) {
        stats_.time_secondary_shadow_us +=
            ctx_->GetTimestampIntervalDurationUs(timestamps_[ctx_->backend_frame].secondary_shadow[i + 0],
                                                 timestamps_[ctx_->backend_frame].secondary_shadow[i + 1]);
    }

#if RUN_IN_LOCKSTEP
    cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
#else
    if (!cmd_buf) {
        VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        cmd_buf = ctx_->draw_cmd_buf(ctx_->backend_frame);
        ctx_->api().vkBeginCommandBuffer(cmd_buf, &begin_info);
    }
#endif

    DebugMarker render_scene_marker(ctx_.get(), cmd_buf, "Ray::RenderScene");

    if (reset_queries) {
        ctx_->api().vkCmdResetQueryPool(cmd_buf, ctx_->query_pool(ctx_->backend_frame), 0, MaxTimestampQueries);
    }

    //////////////////////////////////////////////////////////////////////////////////

    const scene_data_t sc_data = {s.env_,
                                  s.mesh_instances_.gpu_buf(),
                                  {s.meshes_.data(), s.meshes_.capacity()},
                                  s.vtx_indices_.gpu_buf(),
                                  s.vertices_.gpu_buf(),
                                  s.nodes_.gpu_buf(),
                                  s.leaf_prims_.gpu_buf(),
                                  s.tris_.gpu_buf(),
                                  s.tri_indices_.gpu_buf(),
                                  s.tri_materials_.gpu_buf(),
                                  s.materials_.gpu_buf(),
                                  s.material_buckets_buf_,
                                  s.tex_atlases_,
                                  s.atlas_textures_.gpu_buf(),
                                  s.lights_,
                                  s.li_indices_.buf(),
                                  int(s.li_indices_.size()),
                                  s.dir_lights_,
                                  s.visible_lights_count_,
                                  s.blocker_lights_count_,
                                  s.light_cwnodes_.buf(),
                                  s.light_leaf_prims_.buf(),
                                  s.rt_tlas_,
                                  s.env_map_qtree_.tex,
                                  int(s.env_map_qtree_.mips.size()),
                                  cache_grid_params,
                                  s.spatial_cache_entries_.buf(),
                                  s.spatial_cache_voxels_prev_.buf(),
                                  s.atmosphere_params_buf_,
                                  s.sky_transmittance_lut_tex_,
                                  s.sky_multiscatter_lut_tex_,
                                  s.sky_moon_tex_,
                                  s.sky_weather_tex_,
                                  s.sky_cirrus_tex_,
                                  s.sky_curl_tex_,
                                  s.sky_noise3d_tex_};
    TransitionSceneResources(cmd_buf, sc_data);

    VkMemoryBarrier mem_barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mem_barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mem_barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    ctx_->api().vkCmdPipelineBarrier(
        cmd_buf,
        (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR) &
            ctx_->supported_stages_mask(),
        (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR) &
            ctx_->supported_stages_mask(),
        0, 1, &mem_barrier, 0, nullptr, 0, nullptr);

    const rect_t rect = region.rect();
    const uint32_t rand_seed = Ref::hash((region.iteration - 1) / RAND_SAMPLES_COUNT);

    { // generate primary rays
        DebugMarker _(ctx_.get(), cmd_buf, "GeneratePrimaryRays");
        timestamps_[ctx_->backend_frame].primary_ray_gen[0] = ctx_->WriteTimestamp(cmd_buf, true);
        kernel_GeneratePrimaryRays(cmd_buf, cam, rand_seed, rect, w_, h_, random_seq_buf_, filter_table_,
                                   region.iteration, true, required_samples_buf_, counters_buf_, prim_rays_buf_);
        timestamps_[ctx_->backend_frame].primary_ray_gen[1] = ctx_->WriteTimestamp(cmd_buf, false);
    }

    const bool use_rt_pipeline = (use_hwrt_ && ENABLE_RT_PIPELINE);

    { // prepare indirect args
        DebugMarker _(ctx_.get(), cmd_buf, "PrepareIndirArgs");
        kernel_PrepareIndirArgs(cmd_buf, counters_buf_, indir_args_buf_[0]);
    }

#if DEBUG_HWRT
    { // debug
        DebugMarker _(cmd_buf, "Ray::Debug HWRT");
        kernel_DebugRT(cmd_buf, sc_data, macro_tree_root, prim_rays_buf_, temp_buf_);
    }
#else
    { // trace primary rays
        DebugMarker _(ctx_.get(), cmd_buf, "IntersectScenePrimary");
        timestamps_[ctx_->backend_frame].primary_trace[0] = ctx_->WriteTimestamp(cmd_buf, true);
        if (use_rt_pipeline) {
            kernel_IntersectScene_RTPipe(cmd_buf, indir_args_buf_[0], 1, cam.pass_settings, sc_data, random_seq_buf_,
                                         rand_seed, region.iteration, s.tlas_root_, cam.fwd,
                                         cam.clip_end - cam.clip_start, s.tex_atlases_, s.bindless_tex_data_,
                                         prim_rays_buf_, nullptr, prim_hits_buf_);
        } else {
            kernel_IntersectScene(cmd_buf, indir_args_buf_[0], 0, counters_buf_, cam.pass_settings, sc_data,
                                  random_seq_buf_, rand_seed, region.iteration, s.tlas_root_, cam.fwd,
                                  cam.clip_end - cam.clip_start, s.tex_atlases_, s.bindless_tex_data_, prim_rays_buf_,
                                  nullptr, prim_hits_buf_);
        }
        timestamps_[ctx_->backend_frame].primary_trace[1] = ctx_->WriteTimestamp(cmd_buf, false);
    }

    const eSpatialCacheMode cache_mode = use_spatial_cache_ ? eSpatialCacheMode::Query : eSpatialCacheMode::None;

    timestamps_[ctx_->backend_frame].primary_shade[0] = ctx_->WriteTimestamp(cmd_buf, true);

    { // bucket partition (primary): the key pass also owns the deferred-sky list here
        DebugMarker _(ctx_.get(), cmd_buf, "Bucket Partition (Primary)");
        kernel_BucketKey(cmd_buf, indir_args_buf_[0], 0, sc_data.env, counters_buf_, 1, prim_hits_buf_, prim_rays_buf_,
                         nullptr, sc_data, random_seq_buf_, rand_seed, region.iteration, s.tex_atlases_,
                         s.bindless_tex_data_, bucket_grid_buf_, bucket_keys_buf_, ray_hashes_bufs_[0],
                         bucket_mix_weights_buf_, false);
        kernel_BucketScan(cmd_buf, bucket_scratch_buf_, bucket_grid_buf_, indir_args_buf_[0], bucket_perm_buf_);
        kernel_BucketScatter(cmd_buf, indir_args_buf_[0], 6, counters_buf_, 1, bucket_keys_buf_, bucket_grid_buf_,
                             bucket_perm_buf_);
    }

    { // shade primary hits: one indirect dispatch per bucket range (args at indir slots
      // 7..7+NUM_SHADING_BUCKETS-1)
        DebugMarker _(ctx_.get(), cmd_buf, "ShadePrimaryHits");
        bool first_bucket_dispatch = true;
        for (int bucket = 0; bucket < NUM_SHADING_BUCKETS; ++bucket) {
            // Mix roots were resolved by the key. Deferred-sky (7) and void (9) lanes shade nothing,
            // but their store is the sample base: without it shade_sky adds the sky onto stale temp
            if (bucket == BUCKET_MIX) {
                continue;
            }
            kernel_ShadePrimaryHits(
                cmd_buf, cam.pass_settings, cache_mode, s.env_, indir_args_buf_[0], 7 + bucket, prim_hits_buf_,
                prim_rays_buf_, sc_data, random_seq_buf_, rand_seed, region.iteration, rect, s.tex_atlases_,
                s.bindless_tex_data_, temp_buf0_, secondary_rays_buf_, shadow_rays_buf_, counters_buf_, temp_buf1_,
                temp_depth_normals_buf_, bucket_perm_buf_, bucket_scratch_buf_, bucket, first_bucket_dispatch);
            first_bucket_dispatch = false;
        }
    }

    { // prepare indirect args
        DebugMarker _(ctx_.get(), cmd_buf, "PrepareIndirArgs");
        kernel_PrepareIndirArgs(cmd_buf, counters_buf_, indir_args_buf_[0]);
    }

    if (sc_data.env.sky_map_spread_angle > 0.0f) {
        DebugMarker _(ctx_.get(), cmd_buf, "ShadeSkyPrimary");
        kernel_ShadeSkyPrimary(cmd_buf, cam.pass_settings, s.env_, indir_args_buf_[0], 4, prim_hits_buf_,
                               prim_rays_buf_, ray_hashes_bufs_[0], counters_buf_, sc_data, region.iteration,
                               temp_buf0_);
    }

    timestamps_[ctx_->backend_frame].primary_shade[1] = ctx_->WriteTimestamp(cmd_buf, false);

    { // trace shadow rays
        DebugMarker _(ctx_.get(), cmd_buf, "TraceShadow");
        timestamps_[ctx_->backend_frame].primary_shadow[0] = ctx_->WriteTimestamp(cmd_buf, true);
        kernel_IntersectSceneShadow(cmd_buf, cam.pass_settings, indir_args_buf_[0], 2, counters_buf_, sc_data,
                                    random_seq_buf_, rand_seed, region.iteration, s.tlas_root_,
                                    cam.pass_settings.clamp_direct, s.tex_atlases_, s.bindless_tex_data_,
                                    shadow_rays_buf_, temp_buf0_);
        timestamps_[ctx_->backend_frame].primary_shadow[1] = ctx_->WriteTimestamp(cmd_buf, false);
    }

    timestamps_[ctx_->backend_frame].secondary_sort.clear();
    timestamps_[ctx_->backend_frame].secondary_trace.clear();
    timestamps_[ctx_->backend_frame].secondary_shade.clear();
    timestamps_[ctx_->backend_frame].secondary_shadow.clear();

    for (int bounce = 1; bounce <= cam.pass_settings.max_total_depth; ++bounce) {
        timestamps_[ctx_->backend_frame].secondary_sort.push_back(ctx_->WriteTimestamp(cmd_buf, true));

        const int perm_index =
            RadixSort(cmd_buf, indir_args_buf_[0], ray_hashes_bufs_, secondary_rays_buf_, root_min, cell_size);
        Buffer &sort_perm = ray_hashes_bufs_[perm_index];
        // the perm must survive the shade pass, so the sky-ray list goes to the other buffer
        Buffer &sky_rays_buf = ray_hashes_bufs_[1 - perm_index];

        timestamps_[ctx_->backend_frame].secondary_sort.push_back(ctx_->WriteTimestamp(cmd_buf, false));

        timestamps_[ctx_->backend_frame].secondary_trace.push_back(ctx_->WriteTimestamp(cmd_buf, true));
        { // trace secondary rays
            DebugMarker _(ctx_.get(), cmd_buf, "IntersectSceneSecondary");
            if (use_rt_pipeline) {
                kernel_IntersectScene_RTPipe(cmd_buf, indir_args_buf_[0], 1, cam.pass_settings, sc_data,
                                             random_seq_buf_, rand_seed, region.iteration, s.tlas_root_, nullptr, -1.0f,
                                             s.tex_atlases_, s.bindless_tex_data_, secondary_rays_buf_, &sort_perm,
                                             prim_hits_buf_);
            } else {
                kernel_IntersectScene(cmd_buf, indir_args_buf_[0], 0, counters_buf_, cam.pass_settings, sc_data,
                                      random_seq_buf_, rand_seed, region.iteration, s.tlas_root_, nullptr, -1.0f,
                                      s.tex_atlases_, s.bindless_tex_data_, secondary_rays_buf_, &sort_perm,
                                      prim_hits_buf_);
            }
        }

        if (sc_data.visible_lights_count) {
            DebugMarker _(ctx_.get(), cmd_buf, "IntersectAreaLights");
            kernel_IntersectAreaLights(cmd_buf, sc_data, indir_args_buf_[0], counters_buf_, secondary_rays_buf_,
                                       sort_perm, prim_hits_buf_);
        }

        { // bucket partition (secondary)
            DebugMarker _(ctx_.get(), cmd_buf, "Bucket Partition");
            kernel_BucketKey(cmd_buf, indir_args_buf_[0], 0, sc_data.env, counters_buf_, 1, prim_hits_buf_,
                             secondary_rays_buf_, &sort_perm, sc_data, random_seq_buf_, rand_seed, region.iteration,
                             s.tex_atlases_, s.bindless_tex_data_, bucket_grid_buf_, bucket_keys_buf_, sky_rays_buf,
                             bucket_mix_weights_buf_, false);
            kernel_BucketScan(cmd_buf, bucket_scratch_buf_, bucket_grid_buf_, indir_args_buf_[0], bucket_perm_buf_);
            kernel_BucketScatter(cmd_buf, indir_args_buf_[0], 6, counters_buf_, 1, bucket_keys_buf_, bucket_grid_buf_,
                                 bucket_perm_buf_);
        }

        timestamps_[ctx_->backend_frame].secondary_trace.push_back(ctx_->WriteTimestamp(cmd_buf, false));

        timestamps_[ctx_->backend_frame].secondary_shade.push_back(ctx_->WriteTimestamp(cmd_buf, true));

        const float clamp_val = (bounce == 1) ? cam.pass_settings.clamp_direct : cam.pass_settings.clamp_indirect;
        { // shade secondary hits: one indirect dispatch per bucket range (scan writes the args at indir slots
          // 7..7+NUM_SHADING_BUCKETS-1)
            DebugMarker _(ctx_.get(), cmd_buf, "ShadeSecondaryHits");
            bool first_bucket_dispatch = true;
            for (int bucket = 0; bucket < NUM_SHADING_BUCKETS; ++bucket) {
                // deferred-sky lanes are shaded by shade_sky (the key pass builds the list), void
                // lanes contribute zero and Mix roots were resolved by the key - all skip the dispatch
                if (bucket == BUCKET_SKY_DEFERRED || bucket == BUCKET_VOID || bucket == BUCKET_MIX) {
                    continue;
                }
                kernel_ShadeSecondaryHits(cmd_buf, cam.pass_settings, cache_mode, clamp_val, s.env_, indir_args_buf_[0],
                                          7 + bucket, prim_hits_buf_, secondary_rays_buf_, sc_data, random_seq_buf_,
                                          rand_seed, region.iteration, s.tex_atlases_, s.bindless_tex_data_, temp_buf0_,
                                          prim_rays_buf_, shadow_rays_buf_, sort_perm, counters_buf_, temp_buf1_,
                                          temp_depth_normals_buf_, bucket_perm_buf_, bucket_scratch_buf_, bucket,
                                          first_bucket_dispatch);
                first_bucket_dispatch = false;
            }
        }

        { // prepare indirect args
            DebugMarker _(ctx_.get(), cmd_buf, "PrepareIndirArgs");
            kernel_PrepareIndirArgs(cmd_buf, counters_buf_, indir_args_buf_[0]);
        }

        if (sc_data.env.sky_map_spread_angle > 0.0f) {
            DebugMarker _(ctx_.get(), cmd_buf, "ShadeSkySecondary");
            kernel_ShadeSkySecondary(cmd_buf, cam.pass_settings, clamp_val, s.env_, indir_args_buf_[0], 4,
                                     prim_hits_buf_, secondary_rays_buf_, sky_rays_buf, sort_perm, counters_buf_,
                                     sc_data, region.iteration, temp_buf0_);
        }

        timestamps_[ctx_->backend_frame].secondary_shade.push_back(ctx_->WriteTimestamp(cmd_buf, false));

        { // trace shadow rays
            DebugMarker _(ctx_.get(), cmd_buf, "TraceShadow");
            timestamps_[ctx_->backend_frame].secondary_shadow.push_back(ctx_->WriteTimestamp(cmd_buf, true));
            kernel_IntersectSceneShadow(cmd_buf, cam.pass_settings, indir_args_buf_[0], 2, counters_buf_, sc_data,
                                        random_seq_buf_, rand_seed, region.iteration, s.tlas_root_,
                                        cam.pass_settings.clamp_indirect, s.tex_atlases_, s.bindless_tex_data_,
                                        shadow_rays_buf_, temp_buf0_);
            timestamps_[ctx_->backend_frame].secondary_shadow.push_back(ctx_->WriteTimestamp(cmd_buf, false));
        }

        std::swap(secondary_rays_buf_, prim_rays_buf_);
    }
#endif

    { // prepare result
        DebugMarker _(ctx_.get(), cmd_buf, "Prepare Result");

        // factor used to compute incremental average
        const float mix_factor = 1.0f / float(region.iteration);
        const float half_mix_factor = 1.0f / float((region.iteration + 1) / 2);

        kernel_MixIncremental(cmd_buf, mix_factor, half_mix_factor, rect, region.iteration, cam_exposure, temp_buf0_,
                              temp_buf1_, temp_depth_normals_buf_, required_samples_buf_, full_buf_, half_buf_,
                              base_color_buf_, depth_normals_buf_);
    }

    { // output final buffer, prepare variance
        DebugMarker _(ctx_.get(), cmd_buf, "Postprocess frame");

        tonemap_params_.view_transform = cam.view_transform;
        tonemap_params_.inv_gamma = (1.0f / cam.gamma);

        variance_threshold_ = region.iteration > cam.pass_settings.min_samples
                                  ? 0.5f * cam.pass_settings.variance_threshold * cam.pass_settings.variance_threshold
                                  : 0.0f;

        kernel_Postprocess(cmd_buf, full_buf_, half_buf_, tonemap_params_.inv_gamma, rect, variance_threshold_,
                           region.iteration, final_buf_, temp_buf0_, required_samples_buf_);
        // Also store as denosed result until Denoise method will be called
        const TransitionInfo img_transitions[] = {{&full_buf_, eResState::CopySrc},
                                                  {&raw_filtered_buf_, eResState::CopyDst}};
        TransitionResourceStates(cmd_buf, AllStages, AllStages, img_transitions);
        CopyImageToImage(cmd_buf, full_buf_, 0, rect.x, rect.y, raw_filtered_buf_, 0, rect.x, rect.y, rect.w, rect.h);
    }

    render_scene_marker.End();

#if RUN_IN_LOCKSTEP
    EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
#else
    if (!external_cmd_buf_.vk_cmd_buf) {
        ctx_->api().vkEndCommandBuffer(cmd_buf);

        const int prev_frame = (ctx_->backend_frame + MaxFramesInFlight - 1) % MaxFramesInFlight;

        VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};

        const VkSemaphore wait_semaphores[] = {ctx_->render_finished_semaphore(prev_frame)};
        const VkPipelineStageFlags wait_stages[] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};

        if (ctx_->render_finished_semaphore_is_set[prev_frame]) {
            submit_info.waitSemaphoreCount = 1;
            submit_info.pWaitSemaphores = wait_semaphores;
            submit_info.pWaitDstStageMask = wait_stages;
        }

        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &ctx_->draw_cmd_buf(ctx_->backend_frame);

        submit_info.signalSemaphoreCount = 1;
        submit_info.pSignalSemaphores = &ctx_->render_finished_semaphore(ctx_->backend_frame);

        const VkResult res = ctx_->api().vkQueueSubmit(ctx_->graphics_queue(), 1, &submit_info,
                                                       ctx_->in_flight_fence(ctx_->backend_frame));
        if (res != VK_SUCCESS) {
            ctx_->log()->Error("Failed to submit into a queue!");
        }

        ctx_->frame_cpu_synced[ctx_->backend_frame] = false;
        ctx_->render_finished_semaphore_is_set[ctx_->backend_frame] = true;
        ctx_->render_finished_semaphore_is_set[prev_frame] = false;

        ctx_->backend_frame = (ctx_->backend_frame + 1) % MaxFramesInFlight;
    }
#endif

#if 0
    { // debug-only partition check (VK); costs a queue wait per frame
        ctx_->api().vkQueueWaitIdle(ctx_->graphics_queue());

        CommandBuffer vcmd = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
        const uint32_t N = uint32_t(w_ * h_), perm_entries = BucketPermEntries_();
        Buffer vbuf{"Bucket Verify Buf", ctx_.get(), eBufType::Readback,
                    uint32_t(BUCKET_SCRATCH_SIZE + 32 + N + perm_entries) * uint32_t(sizeof(uint32_t)) +
                        uint32_t(N * sizeof(Ref::hit_data_t))};

        const TransitionInfo vt[] = {
            {&bucket_scratch_buf_, eResState::CopySrc}, {&counters_buf_, eResState::CopySrc},
            {&bucket_keys_buf_, eResState::CopySrc},    {&bucket_perm_buf_, eResState::CopySrc},
            {&prim_hits_buf_, eResState::CopySrc},      {&vbuf, eResState::CopyDst}};
        TransitionResourceStates(vcmd, AllStages, AllStages, vt);

        CopyBufferToBuffer(bucket_scratch_buf_, 0, vbuf, 0, uint32_t(BUCKET_SCRATCH_SIZE * sizeof(uint32_t)), vcmd);
        CopyBufferToBuffer(counters_buf_, 0, vbuf, uint32_t(BUCKET_SCRATCH_SIZE * sizeof(uint32_t)),
                           uint32_t(32 * sizeof(uint32_t)), vcmd);
        CopyBufferToBuffer(bucket_keys_buf_, 0, vbuf, uint32_t((BUCKET_SCRATCH_SIZE + 32) * sizeof(uint32_t)),
                           uint32_t(N * sizeof(uint32_t)), vcmd);
        CopyBufferToBuffer(bucket_perm_buf_, 0, vbuf, uint32_t((BUCKET_SCRATCH_SIZE + 32 + N) * sizeof(uint32_t)),
                           uint32_t(perm_entries * sizeof(uint32_t)), vcmd);
        CopyBufferToBuffer(prim_hits_buf_, 0, vbuf,
                           uint32_t((BUCKET_SCRATCH_SIZE + 32 + N + perm_entries) * sizeof(uint32_t)),
                           uint32_t(N * sizeof(Ref::hit_data_t)), vcmd);

        InsertReadbackMemoryBarrier(ctx_->api(), vcmd);
        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), vcmd, ctx_->temp_command_pool());

        const uint32_t *v = (const uint32_t *)vbuf.Map(false);
        const uint32_t *vs = v, *vc = vs + BUCKET_SCRATCH_SIZE, *vk = vc + 32, *vp = vk + N;
        const Ref::hit_data_t *vh = (const Ref::hit_data_t *)(vp + perm_entries);
        const uint32_t total = vs[BUCKET_SCRATCH_OFFSETS_OFF + NUM_SHADING_BUCKETS];

        // real slots must not repeat and must stay inside the key buffer; a sub-rect primary range
        // holds render-rect pixel slots, so the bound is the buffer extent N, not the lane count.
        bool ok = total <= perm_entries;
        uint32_t real = 0;
        for (uint32_t i = 0; ok && i < total; ++i) {
            if (vp[i] != BUCKET_PAD_SLOT) {
                ++real;
            }
        }
        std::vector<uint8_t> seen(N, 0);
        for (uint32_t i = 0; ok && i < total; ++i) {
            if (vp[i] == BUCKET_PAD_SLOT) {
                continue;
            }
            if (vp[i] >= N || seen[vp[i]]) {
                ok = false;
                break;
            }
            seen[vp[i]] = 1;
        }

        // the layout contract the shade's uniform fast path relies on: every aligned 64-lane
        // invocation lies in exactly one (bucket, key) cell, and its pads trail the real lanes
        uint32_t hist[NUM_SHADING_BUCKETS] = {};
        for (int b = 0; ok && b < NUM_SHADING_BUCKETS; ++b) {
            const uint32_t off = vs[BUCKET_SCRATCH_OFFSETS_OFF + b], end = vs[BUCKET_SCRATCH_OFFSETS_OFF + b + 1];
            if (off % BUCKET_PAD_UNIT != 0u || end % BUCKET_PAD_UNIT != 0u) {
                ok = false;
                break;
            }
            for (uint32_t i = off; ok && i < end; i += BUCKET_PAD_UNIT) {
                bool have_key = false, saw_pad = false;
                uint32_t inv_key = 0, bad_shape = 0;
                for (uint32_t j = i; j < i + BUCKET_PAD_UNIT; ++j) {
                    if (vp[j] == BUCKET_PAD_SLOT) {
                        saw_pad = true;
                        continue;
                    }
                    if (saw_pad) {
                        ok = false; // a real lane after a pad: the invocation straddles two cells
                        break;
                    }
                    const uint32_t key_word = vk[vp[j]];
                    if (int(key_word >> BUCKET_KEY_SHIFT) != b || (have_key && key_word != inv_key)) {
                        ok = false;
                        break;
                    }
                    if (b < BUCKET_SKY_DEFERRED) {
                        const Ref::hit_data_t &h = vh[vp[j]];
                        if (h.v < 0.0f || h.obj_index < 0) {
                            ++bad_shape;
                        }
                    }
                    inv_key = key_word;
                    have_key = true;
                    ++hist[b];
                }
                if (bad_shape) {
                    printf("BUCKET %u: %u lanes with miss/area-light hit shape!\n", unsigned(b), bad_shape);
                }
                if (!have_key) {
                    ok = false; // a whole-pad invocation: the shade dispatch runs out of real work
                    break;
                }
            }
        }
        // the chain-aware key resolves every Mix root, so bucket 4 must stay empty
        if (ok && hist[BUCKET_MIX] != 0) {
            printf("BUCKET 4 (Mix): %u unresolved Mix roots!\n", hist[BUCKET_MIX]);
            ok = false;
        }
        printf("BUCKET VERIFY: total=%u real=%u hist=[", total, real);
        for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
            printf("%u%s", hist[b], b + 1 < NUM_SHADING_BUCKETS ? "," : "");
        }
        printf("] %s\n", ok ? "OK" : "FAIL");
        printf("  counters[0]=%u [1]=%u\n", vc[0], vc[1]);
        printf("  offsets=[");
        for (int b = 0; b <= NUM_SHADING_BUCKETS; ++b) {
            printf("%u%s", vs[BUCKET_SCRATCH_OFFSETS_OFF + b], b < NUM_SHADING_BUCKETS ? "," : "");
        }
        printf(" ] key_space=%u\n", key_space_);
        fflush(stdout);
        vbuf.Unmap();
    }
#endif

    frame_dirty_ = base_color_dirty_ = depth_normals_dirty_ = variance_dirty_ = true;
}

void Ray::Vk::Renderer::DenoiseImage(const RegionContext &region) {
    CommandBuffer cmd_buf = {};
    if (external_cmd_buf_.vk_cmd_buf) {
        ctx_->backend_frame = external_cmd_buf_.index;
        cmd_buf = external_cmd_buf_.vk_cmd_buf;
    }
#if !RUN_IN_LOCKSTEP
    if (!external_cmd_buf_.vk_cmd_buf) {
        ctx_->api().vkWaitForFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame), VK_TRUE,
                                    UINT64_MAX);
        ctx_->api().vkResetFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame));
    }
#endif

    const bool reset_queries = !ctx_->frame_cpu_synced[ctx_->backend_frame] || RUN_IN_LOCKSTEP;
    if (!ctx_->frame_cpu_synced[ctx_->backend_frame] || RUN_IN_LOCKSTEP) {
        ctx_->ReadbackTimestampQueries(ctx_->backend_frame);
        HarvestDenoiseStats_();
        ctx_->DestroyDeferredResources(ctx_->backend_frame);
        ctx_->default_descr_alloc()->Reset();
    }

#if RUN_IN_LOCKSTEP
    cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
#else
    if (!cmd_buf) {
        VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        ctx_->api().vkBeginCommandBuffer(ctx_->draw_cmd_buf(ctx_->backend_frame), &begin_info);
        cmd_buf = ctx_->draw_cmd_buf(ctx_->backend_frame);
    }
#endif

    DebugMarker denoise_marker(ctx_.get(), cmd_buf, "Ray::DenoiseImage");

    if (reset_queries) {
        ctx_->api().vkCmdResetQueryPool(cmd_buf, ctx_->query_pool(ctx_->backend_frame), 0, MaxTimestampQueries);
    }

    //////////////////////////////////////////////////////////////////////////////////

    timestamps_[ctx_->backend_frame].denoise[0] = ctx_->WriteTimestamp(cmd_buf, true);

    const rect_t &rect = region.rect();

    const auto &raw_variance = temp_buf0_;
    const auto &filtered_variance = temp_buf1_;

    { // Filter variance
        DebugMarker _(ctx_.get(), cmd_buf, "Filter Variance");
        kernel_FilterVariance(cmd_buf, raw_variance, rect, variance_threshold_, region.iteration, filtered_variance,
                              required_samples_buf_);
    }

    { // Apply NLM Filter
        DebugMarker _(ctx_.get(), cmd_buf, "NLM Filter");
        kernel_NLMFilter(cmd_buf, full_buf_, filtered_variance, 1.0f, 0.45f, base_color_buf_, 64.0f, depth_normals_buf_,
                         32.0f, raw_filtered_buf_, tonemap_params_.view_transform, tonemap_params_.inv_gamma, rect,
                         final_buf_);
    }

    timestamps_[ctx_->backend_frame].denoise[1] = ctx_->WriteTimestamp(cmd_buf, false);
    MarkDenoisePending_();

    //////////////////////////////////////////////////////////////////////////////////

    denoise_marker.End();

#if RUN_IN_LOCKSTEP
    EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
#else
    if (!external_cmd_buf_.vk_cmd_buf) {
        ctx_->api().vkEndCommandBuffer(cmd_buf);

        const int prev_frame = (ctx_->backend_frame + MaxFramesInFlight - 1) % MaxFramesInFlight;

        VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};

        const VkSemaphore wait_semaphores[] = {ctx_->render_finished_semaphore(prev_frame)};
        const VkPipelineStageFlags wait_stages[] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};

        if (ctx_->render_finished_semaphore_is_set[prev_frame]) {
            submit_info.waitSemaphoreCount = 1;
            submit_info.pWaitSemaphores = wait_semaphores;
            submit_info.pWaitDstStageMask = wait_stages;
        }

        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &ctx_->draw_cmd_buf(ctx_->backend_frame);

        submit_info.signalSemaphoreCount = 1;
        submit_info.pSignalSemaphores = &ctx_->render_finished_semaphore(ctx_->backend_frame);

        const VkResult res = ctx_->api().vkQueueSubmit(ctx_->graphics_queue(), 1, &submit_info,
                                                       ctx_->in_flight_fence(ctx_->backend_frame));
        if (res != VK_SUCCESS) {
            ctx_->log()->Error("Failed to submit into a queue!");
        }

        ctx_->frame_cpu_synced[ctx_->backend_frame] = false;
        ctx_->render_finished_semaphore_is_set[ctx_->backend_frame] = true;
        ctx_->render_finished_semaphore_is_set[prev_frame] = false;

        ctx_->backend_frame = (ctx_->backend_frame + 1) % MaxFramesInFlight;
    }
#endif
}

void Ray::Vk::Renderer::DenoiseImage(const int pass, const RegionContext &region) {
    CommandBuffer cmd_buf = {};
    if (external_cmd_buf_.vk_cmd_buf) {
        ctx_->backend_frame = external_cmd_buf_.index;
        cmd_buf = external_cmd_buf_.vk_cmd_buf;
    }
    if (pass == 0) {
#if !RUN_IN_LOCKSTEP
        if (!external_cmd_buf_.vk_cmd_buf) {
            ctx_->api().vkWaitForFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame), VK_TRUE,
                                        UINT64_MAX);
            ctx_->api().vkResetFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame));
        }
#endif
        const bool reset_queries = !ctx_->frame_cpu_synced[ctx_->backend_frame] || RUN_IN_LOCKSTEP;
        if (!ctx_->frame_cpu_synced[ctx_->backend_frame] || RUN_IN_LOCKSTEP) {
            ctx_->ReadbackTimestampQueries(ctx_->backend_frame);
            HarvestDenoiseStats_();
            ctx_->DestroyDeferredResources(ctx_->backend_frame);
            ctx_->default_descr_alloc()->Reset();
            ctx_->frame_cpu_synced[ctx_->backend_frame] = true;
        }

#if RUN_IN_LOCKSTEP
        cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
#else
        if (!external_cmd_buf_.vk_cmd_buf) {
            VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

            cmd_buf = ctx_->draw_cmd_buf(ctx_->backend_frame);
            ctx_->api().vkBeginCommandBuffer(cmd_buf, &begin_info);
        }
#endif
        if (reset_queries) {
            ctx_->api().vkCmdResetQueryPool(cmd_buf, ctx_->query_pool(ctx_->backend_frame), 0, MaxTimestampQueries);
        }
#ifdef RAY_ENABLE_GPU_DEBUG
        VkDebugUtilsLabelEXT label = {VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
        label.pLabelName = "Ray::DenoiseImage";
        label.color[0] = label.color[1] = label.color[2] = label.color[3] = 1.0f;
        ctx_->api().vkCmdBeginDebugUtilsLabelEXT(cmd_buf, &label);
#endif

        timestamps_[ctx_->backend_frame].denoise[0] = ctx_->WriteTimestamp(cmd_buf, true);
    } else {
#if RUN_IN_LOCKSTEP
        cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
#else
        if (!cmd_buf) {
            cmd_buf = ctx_->draw_cmd_buf(ctx_->backend_frame);
        }
#endif
    }

    //////////////////////////////////////////////////////////////////////////////////

    const int w_rounded = round_up(w_, 16);
    const int h_rounded = round_up(h_, 16);

    rect_t r = region.rect();
    if (pass < 15) {
        r.w = round_up(r.w, 16);
        r.h = round_up(r.h, 16);
    }

    Buffer *weights = &unet_weights_;
    const unet_weight_offsets_t *offsets = &unet_offsets_;

    // NOTE: timings captured for 513x513 resolution on RTX2070 SUPER

    switch (pass) {
    case 0: { // fp32 1.12ms, fp16 1.08ms, coop 0.43ms
        const int output_stride = round_up(w_rounded + 1, 16) + 1;
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 9 32");
        kernel_Convolution(cmd_buf, 9, 32, full_buf_, base_color_buf_, depth_normals_buf_, zero_border_sampler_, r,
                           w_rounded, h_rounded, *weights, offsets->enc_conv0_weight, offsets->enc_conv0_bias,
                           unet_tensors_heap_, unet_tensors_.enc_conv0_offset, output_stride);
    } break;
    case 1: { // fp32 5.47ms, fp16 5.49ms, coop 0.59ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 32 32 Downscale");
        const int input_stride = round_up(w_rounded + 1, 16) + 1, output_stride = round_up(w_rounded / 2 + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 32, 32, unet_tensors_heap_, unet_tensors_.enc_conv0_offset, input_stride, r,
                           w_rounded, h_rounded, *weights, offsets->enc_conv1_weight, offsets->enc_conv1_bias,
                           unet_tensors_heap_, unet_tensors_.pool1_offset, output_stride, true);
    } break;
    case 2: { // fp32 2.09ms, fp16 2.09ms, coop 0.28ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 32 48 Downscale");
        r.x = r.x / 2;
        r.y = r.y / 2;
        r.w = (r.w + 1) / 2;
        r.h = (r.h + 1) / 2;

        const int input_stride = round_up(w_rounded / 2 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 4 + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 32, 48, unet_tensors_heap_, unet_tensors_.pool1_offset, input_stride, r,
                           w_rounded / 2, h_rounded / 2, *weights, offsets->enc_conv2_weight, offsets->enc_conv2_bias,
                           unet_tensors_heap_, unet_tensors_.pool2_offset, output_stride, true);
    } break;
    case 3: { // fp32 1.14ms, fp16 1.02ms, coop 0.16ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 48 64 Downscale");
        r.x = r.x / 4;
        r.y = r.y / 4;
        r.w = (r.w + 3) / 4;
        r.h = (r.h + 3) / 4;

        const int input_stride = round_up(w_rounded / 4 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 8 + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 48, 64, unet_tensors_heap_, unet_tensors_.pool2_offset, input_stride, r,
                           w_rounded / 4, h_rounded / 4, *weights, offsets->enc_conv3_weight, offsets->enc_conv3_bias,
                           unet_tensors_heap_, unet_tensors_.pool3_offset, output_stride, true);
    } break;
    case 4: { // fp32 0.53ms, fp16 0.55ms, coop 0.13ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 64 80 Downscale");
        r.x = r.x / 8;
        r.y = r.y / 8;
        r.w = (r.w + 7) / 8;
        r.h = (r.h + 7) / 8;

        const int input_stride = round_up(w_rounded / 8 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 16 + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 64, 80, unet_tensors_heap_, unet_tensors_.pool3_offset, input_stride, r,
                           w_rounded / 8, h_rounded / 8, *weights, offsets->enc_conv4_weight, offsets->enc_conv4_bias,
                           unet_tensors_heap_, unet_tensors_.pool4_offset, output_stride, true);
    } break;
    case 5: { // fp32 0.31ms, fp16 0.29ms, coop 0.06ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 80 96");
        r.x = r.x / 16;
        r.y = r.y / 16;
        r.w = (r.w + 15) / 16;
        r.h = (r.h + 15) / 16;

        const int input_stride = round_up(w_rounded / 16 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 16 + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 80, 96, unet_tensors_heap_, unet_tensors_.pool4_offset, input_stride, r,
                           w_rounded / 16, h_rounded / 16, *weights, offsets->enc_conv5a_weight,
                           offsets->enc_conv5a_bias, unet_tensors_heap_, unet_tensors_.enc_conv5a_offset, output_stride,
                           false);
    } break;
    case 6: { // fp32 0.36ms, fp16 0.38ms, coop 0.07ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 96 96");
        r.x = r.x / 16;
        r.y = r.y / 16;
        r.w = (r.w + 15) / 16;
        r.h = (r.h + 15) / 16;

        const int input_stride = round_up(w_rounded / 16 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 16 + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 96, 96, unet_tensors_heap_, unet_tensors_.enc_conv5a_offset, input_stride, r,
                           w_rounded / 16, h_rounded / 16, *weights, offsets->enc_conv5b_weight,
                           offsets->enc_conv5b_bias, unet_tensors_heap_, unet_tensors_.upsample4_offset, output_stride,
                           false);
    } break;
    case 7: { // fp32 1.83ms, fp16 1.72ms, coop 0.51ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution Concat 96 64 112");
        r.x = r.x / 8;
        r.y = r.y / 8;
        r.w = (r.w + 7) / 8;
        r.h = (r.h + 7) / 8;

        const int input_stride1 = round_up(w_rounded / 16 + 1, 16) + 1,
                  input_stride2 = round_up(w_rounded / 8 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 8 + 1, 16) + 1;
        kernel_ConvolutionConcat(cmd_buf, 96, 64, 112, unet_tensors_heap_, unet_tensors_.upsample4_offset,
                                 input_stride1, true, unet_tensors_heap_, unet_tensors_.pool3_offset, input_stride2, r,
                                 w_rounded / 8, h_rounded / 8, *weights, offsets->dec_conv4a_weight,
                                 offsets->dec_conv4a_bias, unet_tensors_heap_, unet_tensors_.dec_conv4a_offset,
                                 output_stride);
    } break;
    case 8: { // fp32 1.27ms, fp16 1.17ms, coop 0.14ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 112 112");
        r.x = r.x / 8;
        r.y = r.y / 8;
        r.w = (r.w + 7) / 8;
        r.h = (r.h + 7) / 8;

        const int input_stride = round_up(w_rounded / 8 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 8 + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 112, 112, unet_tensors_heap_, unet_tensors_.dec_conv4a_offset, input_stride, r,
                           w_rounded / 8, h_rounded / 8, *weights, offsets->dec_conv4b_weight, offsets->dec_conv4b_bias,
                           unet_tensors_heap_, unet_tensors_.upsample3_offset, output_stride, false);
    } break;
    case 9: { // fp32 5.12ms, fp16 4.65ms, coop 1.44ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution Concat 112 48 96");
        r.x = r.x / 4;
        r.y = r.y / 4;
        r.w = (r.w + 3) / 4;
        r.h = (r.h + 3) / 4;

        const int input_stride1 = round_up(w_rounded / 8 + 1, 16) + 1,
                  input_stride2 = round_up(w_rounded / 4 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 4 + 1, 16) + 1;
        kernel_ConvolutionConcat(cmd_buf, 112, 48, 96, unet_tensors_heap_, unet_tensors_.upsample3_offset,
                                 input_stride1, true, unet_tensors_heap_, unet_tensors_.pool2_offset, input_stride2, r,
                                 w_rounded / 4, h_rounded / 4, *weights, offsets->dec_conv3a_weight,
                                 offsets->dec_conv3a_bias, unet_tensors_heap_, unet_tensors_.dec_conv3a_offset,
                                 output_stride);
    } break;
    case 10: { // fp32 3.54ms, fp16 3.41ms, coop 0.31ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 96 96");
        r.x = r.x / 4;
        r.y = r.y / 4;
        r.w = (r.w + 3) / 4;
        r.h = (r.h + 3) / 4;

        const int input_stride = round_up(w_rounded / 4 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 4 + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 96, 96, unet_tensors_heap_, unet_tensors_.dec_conv3a_offset, input_stride, r,
                           w_rounded / 4, h_rounded / 4, *weights, offsets->dec_conv3b_weight, offsets->dec_conv3b_bias,
                           unet_tensors_heap_, unet_tensors_.upsample2_offset, output_stride, false);
    } break;
    case 11: { // fp32 11.27ms, fp16 10.31ms, coop 2.61ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution Concat 96 32 64");
        r.x = r.x / 2;
        r.y = r.y / 2;
        r.w = (r.w + 1) / 2;
        r.h = (r.h + 1) / 2;

        const int input_stride1 = round_up(w_rounded / 4 + 1, 16) + 1,
                  input_stride2 = round_up(w_rounded / 2 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 2 + 1, 16) + 1;
        kernel_ConvolutionConcat(cmd_buf, 96, 32, 64, unet_tensors_heap_, unet_tensors_.upsample2_offset, input_stride1,
                                 true, unet_tensors_heap_, unet_tensors_.pool1_offset, input_stride2, r, w_rounded / 2,
                                 h_rounded / 2, *weights, offsets->dec_conv2a_weight, offsets->dec_conv2a_bias,
                                 unet_tensors_heap_, unet_tensors_.dec_conv2a_offset, output_stride);
    } break;
    case 12: { // fp32 5.65ms, fp16 5.71ms, coop 0.59ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 64 64");
        r.x = r.x / 2;
        r.y = r.y / 2;
        r.w = (r.w + 1) / 2;
        r.h = (r.h + 1) / 2;

        const int input_stride = round_up(w_rounded / 2 + 1, 16) + 1,
                  output_stride = round_up(w_rounded / 2 + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 64, 64, unet_tensors_heap_, unet_tensors_.dec_conv2a_offset, input_stride, r,
                           w_rounded / 2, h_rounded / 2, *weights, offsets->dec_conv2b_weight, offsets->dec_conv2b_bias,
                           unet_tensors_heap_, unet_tensors_.upsample1_offset, output_stride, false);
    } break;
    case 13: { // fp32 30.45ms, fp16 30.62ms, coop 6.74ms
        const int input_stride = round_up(w_rounded / 2 + 1, 16) + 1, output_stride = round_up(w_rounded + 1, 16) + 1;
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution Concat 64 9 64");
        kernel_ConvolutionConcat(cmd_buf, 64, 9, 64, unet_tensors_heap_, unet_tensors_.upsample1_offset, input_stride,
                                 true, full_buf_, base_color_buf_, depth_normals_buf_, zero_border_sampler_, r,
                                 w_rounded, h_rounded, *weights, offsets->dec_conv1a_weight, offsets->dec_conv1a_bias,
                                 unet_tensors_heap_, unet_tensors_.dec_conv1a_offset, output_stride);
    } break;
    case 14: { // fp32 11.05ms, fp16 11.22ms, coop 1.06ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 64 32");
        const int input_stride = round_up(w_rounded + 1, 16) + 1, output_stride = round_up(w_rounded + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 64, 32, unet_tensors_heap_, unet_tensors_.dec_conv1a_offset, input_stride, r,
                           w_rounded, h_rounded, *weights, offsets->dec_conv1b_weight, offsets->dec_conv1b_bias,
                           unet_tensors_heap_, unet_tensors_.dec_conv1b_offset, output_stride, false);
    } break;
    case 15: { // fp32 1.66ms, fp16 1.62ms, coop 0.33ms
        DebugMarker _(ctx_.get(), cmd_buf, "Convolution 32 3 Img ");
        const int input_stride = round_up(w_rounded + 1, 16) + 1;
        kernel_Convolution(cmd_buf, 32, 3, unet_tensors_heap_, unet_tensors_.dec_conv1b_offset, input_stride,
                           tonemap_params_.inv_gamma, r, w_, h_, *weights, offsets->dec_conv0_weight,
                           offsets->dec_conv0_bias, raw_filtered_buf_, final_buf_);
    } break;
    }

    //////////////////////////////////////////////////////////////////////////////////

    if (pass == 15) {
        timestamps_[ctx_->backend_frame].denoise[1] = ctx_->WriteTimestamp(cmd_buf, false);
        MarkDenoisePending_();

#ifdef RAY_ENABLE_GPU_DEBUG
        ctx_->api().vkCmdEndDebugUtilsLabelEXT(cmd_buf);
#endif

#if RUN_IN_LOCKSTEP
        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
#else
        if (!external_cmd_buf_.vk_cmd_buf) {
            ctx_->api().vkEndCommandBuffer(cmd_buf);

            ///

            const int prev_frame = (ctx_->backend_frame + MaxFramesInFlight - 1) % MaxFramesInFlight;

            VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};

            const VkSemaphore wait_semaphores[] = {ctx_->render_finished_semaphore(prev_frame)};
            const VkPipelineStageFlags wait_stages[] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};

            if (ctx_->render_finished_semaphore_is_set[prev_frame]) {
                submit_info.waitSemaphoreCount = 1;
                submit_info.pWaitSemaphores = wait_semaphores;
                submit_info.pWaitDstStageMask = wait_stages;
            }

            submit_info.commandBufferCount = 1;
            submit_info.pCommandBuffers = &ctx_->draw_cmd_buf(ctx_->backend_frame);

            submit_info.signalSemaphoreCount = 1;
            submit_info.pSignalSemaphores = &ctx_->render_finished_semaphore(ctx_->backend_frame);

            const VkResult res = ctx_->api().vkQueueSubmit(ctx_->graphics_queue(), 1, &submit_info,
                                                           ctx_->in_flight_fence(ctx_->backend_frame));
            if (res != VK_SUCCESS) {
                ctx_->log()->Error("Failed to submit into a queue!");
            }

            ctx_->frame_cpu_synced[ctx_->backend_frame] = false;
            ctx_->render_finished_semaphore_is_set[ctx_->backend_frame] = true;
            ctx_->render_finished_semaphore_is_set[prev_frame] = false;

            ctx_->backend_frame = (ctx_->backend_frame + 1) % MaxFramesInFlight;
        }
#endif
    } else {
#if RUN_IN_LOCKSTEP
        /*if (pass == 1) {
            Buffer debug_buf("Tensors Debug Buf", ctx_.get(), eBufType::Readback, unet_tensors_heap_.size());

            CopyBufferToBuffer(unet_tensors_heap_, 0, debug_buf, 0, unet_tensors_heap_.size(), cmd_buf);

            EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf,
                                  ctx_->temp_command_pool());

            const uint16_t *_data = (const uint16_t *)debug_buf.Map();
            _data += unet_tensors_.pool1_offset / sizeof(uint16_t);

            const int stride = 369;
            const int channels = 32;

            std::vector<float> data1;
            for (int i = 0; i < stride * 500; ++i) {
                data1.push_back(f16_to_f32(_data[i * channels]));
            }
            WritePFM("test", data1.data(), stride, 500, 1);

            debug_buf.Unmap();
        }*/
        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
#endif
    }
}

void Ray::Vk::Renderer::UpdateSpatialCache(const SceneBase &scene, RegionContext &region) {
    if (!use_spatial_cache_) {
        return;
    }

    const auto &s = dynamic_cast<const Vk::Scene &>(scene);
    // the partition grid and the perm pad slack scale with the scene, not the resolution
    EnsureBucketPartition_(uint32_t(s.material_buckets_.size()));

    ++region.cache_iteration;

    float root_min[3], cell_size[3];
    for (int i = 0; i < 3; ++i) {
        root_min[i] = s.tlas_root_node_.bbox_min[i];
        const float extent = s.tlas_root_node_.bbox_max[i] - root_min[i];
        // HWRT keeps tlas_root_ empty but keeps the bbox valid; guard the empty-scene case
        cell_size[i] = extent > 0.0f ? extent / 255.0f : 1.0f;
    }

    rect_t rect = region.rect();
    rect.x /= RAD_CACHE_DOWNSAMPLING_FACTOR;
    rect.y /= RAD_CACHE_DOWNSAMPLING_FACTOR;
    rect.w /= RAD_CACHE_DOWNSAMPLING_FACTOR;
    rect.h /= RAD_CACHE_DOWNSAMPLING_FACTOR;

    const camera_t &orig_cam = s.cams_[s.current_cam()._index];

    camera_t cam = s.cams_[s.current_cam()._index];
    cam.fstop = 0.0f;
    cam.filter = ePixelFilter::Box;

    // TODO: Filter table is unused, this can be removed
    if (orig_cam.filter != filter_table_filter_ || orig_cam.filter_width != filter_table_width_) {
        CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());

        UpdateFilterTable(cmd_buf, orig_cam.filter, orig_cam.filter_width);
        filter_table_filter_ = orig_cam.filter;
        filter_table_width_ = orig_cam.filter_width;

        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
    }

    cache_grid_params_t cache_grid_params;
    memcpy(cache_grid_params.cam_pos_curr, cam.origin, 3 * sizeof(float));
    cache_grid_params.exposure = std::pow(2.0f, cam.exposure);

    const scene_data_t sc_data = {s.env_,
                                  s.mesh_instances_.gpu_buf(),
                                  {s.meshes_.data(), s.meshes_.capacity()},
                                  s.vtx_indices_.gpu_buf(),
                                  s.vertices_.gpu_buf(),
                                  s.nodes_.gpu_buf(),
                                  s.leaf_prims_.gpu_buf(),
                                  s.tris_.gpu_buf(),
                                  s.tri_indices_.gpu_buf(),
                                  s.tri_materials_.gpu_buf(),
                                  s.materials_.gpu_buf(),
                                  s.material_buckets_buf_,
                                  s.tex_atlases_,
                                  s.atlas_textures_.gpu_buf(),
                                  s.lights_,
                                  s.li_indices_.buf(),
                                  int(s.li_indices_.size()),
                                  s.dir_lights_,
                                  s.visible_lights_count_,
                                  s.blocker_lights_count_,
                                  s.light_cwnodes_.buf(),
                                  s.light_leaf_prims_.buf(),
                                  s.rt_tlas_,
                                  s.env_map_qtree_.tex,
                                  int(s.env_map_qtree_.mips.size()),
                                  cache_grid_params,
                                  s.spatial_cache_entries_.buf(),
                                  s.spatial_cache_voxels_curr_.buf(),
                                  s.atmosphere_params_buf_,
                                  {},
                                  {},
                                  {},
                                  {},
                                  {},
                                  {},
                                  {}};

    CommandBuffer cmd_buf = {};
    if (external_cmd_buf_.vk_cmd_buf) {
        ctx_->backend_frame = external_cmd_buf_.index;
        cmd_buf = external_cmd_buf_.vk_cmd_buf;
    } else {
#if !RUN_IN_LOCKSTEP
        ctx_->api().vkWaitForFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame), VK_TRUE,
                                    UINT64_MAX);
        ctx_->api().vkResetFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame));
#endif
    }

    const bool reset_queries = !ctx_->frame_cpu_synced[ctx_->backend_frame] || RUN_IN_LOCKSTEP;
    if (!ctx_->frame_cpu_synced[ctx_->backend_frame] || RUN_IN_LOCKSTEP) {
        ctx_->ReadbackTimestampQueries(ctx_->backend_frame);
        HarvestDenoiseStats_();
        ctx_->DestroyDeferredResources(ctx_->backend_frame);
        ctx_->default_descr_alloc()->Reset();
        ctx_->frame_cpu_synced[ctx_->backend_frame] = true;
    }

    stats_.time_cache_update_us = ctx_->GetTimestampIntervalDurationUs(
        timestamps_[ctx_->backend_frame].cache_update[0], timestamps_[ctx_->backend_frame].cache_update[1]);
    stats_.time_cache_resolve_us = ctx_->GetTimestampIntervalDurationUs(
        timestamps_[ctx_->backend_frame].cache_resolve[0], timestamps_[ctx_->backend_frame].cache_resolve[1]);

#if RUN_IN_LOCKSTEP
    cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
#else
    if (!cmd_buf) {
        VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        cmd_buf = ctx_->draw_cmd_buf(ctx_->backend_frame);
        ctx_->api().vkBeginCommandBuffer(cmd_buf, &begin_info);
    }
#endif

    DebugMarker update_cache_marker(ctx_.get(), cmd_buf, "Ray::UpdateSpatialCache");

    if (reset_queries) {
        ctx_->api().vkCmdResetQueryPool(cmd_buf, ctx_->query_pool(ctx_->backend_frame), 0, MaxTimestampQueries);
    }

    //////////////////////////////////////////////////////////////////////////////////

    TransitionSceneResources(cmd_buf, sc_data);

    VkMemoryBarrier mem_barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mem_barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mem_barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    ctx_->api().vkCmdPipelineBarrier(
        cmd_buf,
        (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR) &
            ctx_->supported_stages_mask(),
        (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR) &
            ctx_->supported_stages_mask(),
        0, 1, &mem_barrier, 0, nullptr, 0, nullptr);

    const uint32_t rand_seed = Ref::hash(Ref::hash((region.cache_iteration - 1) / RAND_SAMPLES_COUNT));

    timestamps_[ctx_->backend_frame].cache_update[0] = ctx_->WriteTimestamp(cmd_buf, true);

    { // generate primary rays
        DebugMarker _(ctx_.get(), cmd_buf, "GeneratePrimaryRays");
        kernel_GeneratePrimaryRays(cmd_buf, cam, rand_seed, rect, (w_ / RAD_CACHE_DOWNSAMPLING_FACTOR),
                                   (h_ / RAD_CACHE_DOWNSAMPLING_FACTOR), random_seq_buf_, filter_table_,
                                   region.cache_iteration, false, required_samples_buf_, counters_buf_, prim_rays_buf_);
    }

    const bool use_rt_pipeline = (use_hwrt_ && ENABLE_RT_PIPELINE);

    { // prepare indirect args
        DebugMarker _(ctx_.get(), cmd_buf, "PrepareIndirArgs");
        kernel_PrepareIndirArgs(cmd_buf, counters_buf_, indir_args_buf_[0]);
    }

    { // trace primary rays
        DebugMarker _(ctx_.get(), cmd_buf, "IntersectScenePrimary");
        if (use_rt_pipeline) {
            kernel_IntersectScene_RTPipe(cmd_buf, indir_args_buf_[0], 1, cam.pass_settings, sc_data, random_seq_buf_,
                                         rand_seed, region.cache_iteration, s.tlas_root_, cam.fwd,
                                         cam.clip_end - cam.clip_start, s.tex_atlases_, s.bindless_tex_data_,
                                         prim_rays_buf_, nullptr, prim_hits_buf_);
        } else {
            kernel_IntersectScene(cmd_buf, indir_args_buf_[0], 0, counters_buf_, cam.pass_settings, sc_data,
                                  random_seq_buf_, rand_seed, region.cache_iteration, s.tlas_root_, cam.fwd,
                                  cam.clip_end - cam.clip_start, s.tex_atlases_, s.bindless_tex_data_, prim_rays_buf_,
                                  nullptr, prim_hits_buf_);
        }
    }

    { // bucket partition (primary, cache-Update): this key variant is compiled SKY_LIST=0 (the
      // Update pass never defers sky, a miss keys as simple sky), so the sky-ray binding is inert
        DebugMarker _(ctx_.get(), cmd_buf, "Bucket Partition (Primary)");
        kernel_BucketKey(cmd_buf, indir_args_buf_[0], 0, sc_data.env, counters_buf_, 1, prim_hits_buf_, prim_rays_buf_,
                         nullptr, sc_data, random_seq_buf_, rand_seed, region.cache_iteration, s.tex_atlases_,
                         s.bindless_tex_data_, bucket_grid_buf_, bucket_keys_buf_, ray_hashes_bufs_[0],
                         bucket_mix_weights_buf_, true);
        kernel_BucketScan(cmd_buf, bucket_scratch_buf_, bucket_grid_buf_, indir_args_buf_[0], bucket_perm_buf_);
        kernel_BucketScatter(cmd_buf, indir_args_buf_[0], 6, counters_buf_, 1, bucket_keys_buf_, bucket_grid_buf_,
                             bucket_perm_buf_);
    }

    { // shade primary hits: one indirect dispatch per bucket range. The Update deposit kernel inserts a
      // cache sample for every surface hit, so the void bucket must still shade (it stores black)
        DebugMarker _(ctx_.get(), cmd_buf, "ShadePrimaryHits");
        bool first_bucket_dispatch = true;
        for (int bucket = 0; bucket < NUM_SHADING_BUCKETS; ++bucket) {
            // deferred-sky lanes never appear here (the key keys sky as simple sky), and Mix roots
            // were resolved by the key
            if (bucket == BUCKET_SKY_DEFERRED || bucket == BUCKET_MIX) {
                continue;
            }
            kernel_ShadePrimaryHits(cmd_buf, cam.pass_settings, eSpatialCacheMode::Update, s.env_, indir_args_buf_[0],
                                    7 + bucket, prim_hits_buf_, prim_rays_buf_, sc_data, random_seq_buf_, rand_seed,
                                    region.cache_iteration, rect, s.tex_atlases_, s.bindless_tex_data_, temp_buf0_,
                                    secondary_rays_buf_, shadow_rays_buf_, counters_buf_, temp_buf1_,
                                    temp_depth_normals_buf_, bucket_perm_buf_, bucket_scratch_buf_, bucket,
                                    first_bucket_dispatch);
            first_bucket_dispatch = false;
        }
    }

    { // prepare indirect args
        DebugMarker _(ctx_.get(), cmd_buf, "PrepareIndirArgs");
        kernel_PrepareIndirArgs(cmd_buf, counters_buf_, indir_args_buf_[1]);
    }

    { // trace shadow rays
        DebugMarker _(ctx_.get(), cmd_buf, "Ray::TraceShadow");
        kernel_IntersectSceneShadow(cmd_buf, cam.pass_settings, indir_args_buf_[1], 2, counters_buf_, sc_data,
                                    random_seq_buf_, rand_seed, region.cache_iteration, s.tlas_root_,
                                    cam.pass_settings.clamp_direct, s.tex_atlases_, s.bindless_tex_data_,
                                    shadow_rays_buf_, temp_buf0_);
    }

    { // update spatial cache
        DebugMarker _(ctx_.get(), cmd_buf, "UpdateSpatialCache");
        temp_cache_data_buf_.Fill(0, temp_cache_data_buf_.size(), 0, cmd_buf);
        if (!ctx_->int64_atomics_supported()) {
            temp_lock_buf_.Fill(0, temp_lock_buf_.size(), 0, cmd_buf);
        }
        kernel_SpatialCacheUpdate(cmd_buf, cache_grid_params, indir_args_buf_[0], 0, counters_buf_, 0, prim_hits_buf_,
                                  prim_rays_buf_, nullptr, temp_cache_data_buf_, temp_buf0_, temp_depth_normals_buf_,
                                  sc_data.spatial_cache_entries, sc_data.spatial_cache_voxels, temp_lock_buf_);
    }

    for (int bounce = 1; bounce <= cam.pass_settings.max_total_depth; ++bounce) {
        const int perm_index =
            RadixSort(cmd_buf, indir_args_buf_[1], ray_hashes_bufs_, secondary_rays_buf_, root_min, cell_size);
        Buffer &sort_perm = ray_hashes_bufs_[perm_index];

        { // trace secondary rays
            DebugMarker _(ctx_.get(), cmd_buf, "IntersectSceneSecondary");
            if (use_rt_pipeline) {
                kernel_IntersectScene_RTPipe(cmd_buf, indir_args_buf_[1], 1, cam.pass_settings, sc_data,
                                             random_seq_buf_, rand_seed, region.cache_iteration, s.tlas_root_, nullptr,
                                             -1.0f, s.tex_atlases_, s.bindless_tex_data_, secondary_rays_buf_,
                                             &sort_perm, prim_hits_buf_);
            } else {
                kernel_IntersectScene(cmd_buf, indir_args_buf_[1], 0, counters_buf_, cam.pass_settings, sc_data,
                                      random_seq_buf_, rand_seed, region.cache_iteration, s.tlas_root_, nullptr, -1.0f,
                                      s.tex_atlases_, s.bindless_tex_data_, secondary_rays_buf_, &sort_perm,
                                      prim_hits_buf_);
            }
        }

        if (sc_data.visible_lights_count) {
            DebugMarker _(ctx_.get(), cmd_buf, "IntersectAreaLights");
            kernel_IntersectAreaLights(cmd_buf, sc_data, indir_args_buf_[1], counters_buf_, secondary_rays_buf_,
                                       sort_perm, prim_hits_buf_);
        }

        { // bucket partition (secondary, cache-Update): sky-ray binding inert (SKY_LIST=0)
            DebugMarker _(ctx_.get(), cmd_buf, "Bucket Partition");
            kernel_BucketKey(cmd_buf, indir_args_buf_[1], 0, sc_data.env, counters_buf_, 1, prim_hits_buf_,
                             secondary_rays_buf_, &sort_perm, sc_data, random_seq_buf_, rand_seed,
                             region.cache_iteration, s.tex_atlases_, s.bindless_tex_data_, bucket_grid_buf_,
                             bucket_keys_buf_, ray_hashes_bufs_[1 - perm_index], bucket_mix_weights_buf_, true);
            kernel_BucketScan(cmd_buf, bucket_scratch_buf_, bucket_grid_buf_, indir_args_buf_[1], bucket_perm_buf_);
            kernel_BucketScatter(cmd_buf, indir_args_buf_[1], 6, counters_buf_, 1, bucket_keys_buf_, bucket_grid_buf_,
                                 bucket_perm_buf_);
        }

        { // shade secondary hits: one indirect dispatch per bucket range
            DebugMarker _(ctx_.get(), cmd_buf, "ShadeSecondaryHits");
            const float clamp_val = (bounce == 1) ? cam.pass_settings.clamp_direct : cam.pass_settings.clamp_indirect;
            bool first_bucket_dispatch = true;
            for (int bucket = 0; bucket < NUM_SHADING_BUCKETS; ++bucket) {
                if (bucket == BUCKET_SKY_DEFERRED || bucket == BUCKET_MIX) {
                    continue;
                }
                kernel_ShadeSecondaryHits(cmd_buf, cam.pass_settings, eSpatialCacheMode::Update, clamp_val, s.env_,
                                          indir_args_buf_[1], 7 + bucket, prim_hits_buf_, secondary_rays_buf_, sc_data,
                                          random_seq_buf_, rand_seed, region.cache_iteration, s.tex_atlases_,
                                          s.bindless_tex_data_, temp_buf0_, prim_rays_buf_, shadow_rays_buf_, sort_perm,
                                          counters_buf_, temp_buf1_, temp_depth_normals_buf_, bucket_perm_buf_,
                                          bucket_scratch_buf_, bucket, first_bucket_dispatch);
                first_bucket_dispatch = false;
            }
        }

        { // prepare indirect args
            DebugMarker _(ctx_.get(), cmd_buf, "PrepareIndirArgs");
            kernel_PrepareIndirArgs(cmd_buf, counters_buf_, indir_args_buf_[0]);
        }

        { // trace shadow rays
            DebugMarker _(ctx_.get(), cmd_buf, "TraceShadow");
            kernel_IntersectSceneShadow(cmd_buf, cam.pass_settings, indir_args_buf_[0], 2, counters_buf_, sc_data,
                                        random_seq_buf_, rand_seed, region.cache_iteration, s.tlas_root_,
                                        cam.pass_settings.clamp_indirect, s.tex_atlases_, s.bindless_tex_data_,
                                        shadow_rays_buf_, temp_buf0_);
        }

        { // update spatial cache
            DebugMarker _(ctx_.get(), cmd_buf, "UpdateSpatialCache");
            kernel_SpatialCacheUpdate(cmd_buf, cache_grid_params, indir_args_buf_[1], 0, counters_buf_, 0,
                                      prim_hits_buf_, secondary_rays_buf_, &sort_perm, temp_cache_data_buf_, temp_buf0_,
                                      temp_depth_normals_buf_, sc_data.spatial_cache_entries,
                                      sc_data.spatial_cache_voxels, temp_lock_buf_);
        }

        std::swap(secondary_rays_buf_, prim_rays_buf_);
        std::swap(indir_args_buf_[0], indir_args_buf_[1]);
    }

    timestamps_[ctx_->backend_frame].cache_update[1] = ctx_->WriteTimestamp(cmd_buf, false);

    update_cache_marker.End();

#if RUN_IN_LOCKSTEP
    EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
#endif
}

void Ray::Vk::Renderer::ResolveSpatialCache(const SceneBase &scene,
                                            const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) {
    if (!use_spatial_cache_) {
        return;
    }

    const auto &s = dynamic_cast<const Vk::Scene &>(scene);

    CommandBuffer cmd_buf = {};
    if (external_cmd_buf_.vk_cmd_buf) {
        ctx_->backend_frame = external_cmd_buf_.index;
        cmd_buf = external_cmd_buf_.vk_cmd_buf;
    }
#if RUN_IN_LOCKSTEP
    cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
#else
    if (!cmd_buf) {
        cmd_buf = ctx_->draw_cmd_buf(ctx_->backend_frame);
    }
#endif

    DebugMarker resolve_cache_marker(ctx_.get(), cmd_buf, "Ray::ResolveSpatialCache");

    timestamps_[ctx_->backend_frame].cache_resolve[0] = ctx_->WriteTimestamp(cmd_buf, true);

    { // Resolve spatial cache
        DebugMarker _(ctx_.get(), cmd_buf, "ResolveSpatialCache");

        const camera_t &cam = s.cams_[s.current_cam()._index];

        cache_grid_params_t params;
        memcpy(params.cam_pos_curr, cam.origin, 3 * sizeof(float));
        memcpy(params.cam_pos_prev, s.spatial_cache_cam_pos_prev_, 3 * sizeof(float));

        kernel_SpatialCacheResolve(cmd_buf, params, s.spatial_cache_entries_.buf(), s.spatial_cache_voxels_curr_.buf(),
                                   s.spatial_cache_voxels_prev_.buf());

        std::swap(s.spatial_cache_voxels_prev_, s.spatial_cache_voxels_curr_);
        s.spatial_cache_voxels_curr_.buf().Fill(0, s.spatial_cache_voxels_curr_.buf().size(), 0, cmd_buf);

        // Store previous camera position
        memcpy(s.spatial_cache_cam_pos_prev_, cam.origin, 3 * sizeof(float));
    }

    timestamps_[ctx_->backend_frame].cache_resolve[1] = ctx_->WriteTimestamp(cmd_buf, false);

    resolve_cache_marker.End();

#if RUN_IN_LOCKSTEP
    EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
#else
    if (!external_cmd_buf_.vk_cmd_buf) {
        ctx_->api().vkEndCommandBuffer(cmd_buf);

        const int prev_frame = (ctx_->backend_frame + MaxFramesInFlight - 1) % MaxFramesInFlight;

        VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};

        const VkSemaphore wait_semaphores[] = {ctx_->render_finished_semaphore(prev_frame)};
        const VkPipelineStageFlags wait_stages[] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};

        if (ctx_->render_finished_semaphore_is_set[prev_frame]) {
            submit_info.waitSemaphoreCount = 1;
            submit_info.pWaitSemaphores = wait_semaphores;
            submit_info.pWaitDstStageMask = wait_stages;
        }

        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &ctx_->draw_cmd_buf(ctx_->backend_frame);

        submit_info.signalSemaphoreCount = 1;
        submit_info.pSignalSemaphores = &ctx_->render_finished_semaphore(ctx_->backend_frame);

        const VkResult res = ctx_->api().vkQueueSubmit(ctx_->graphics_queue(), 1, &submit_info,
                                                       ctx_->in_flight_fence(ctx_->backend_frame));
        if (res != VK_SUCCESS) {
            ctx_->log()->Error("Failed to submit into a queue!");
        }

        ctx_->frame_cpu_synced[ctx_->backend_frame] = false;
        ctx_->render_finished_semaphore_is_set[ctx_->backend_frame] = true;
        ctx_->render_finished_semaphore_is_set[prev_frame] = false;

        ctx_->backend_frame = (ctx_->backend_frame + 1) % MaxFramesInFlight;
    }
#endif
}

void Ray::Vk::Renderer::ResetSpatialCache(const SceneBase &scene,
                                          const std::function<void(int, int, ParallelForFunction &&)> &) {
    if (!use_spatial_cache_) {
        return;
    }

    const auto &s = dynamic_cast<const Vk::Scene &>(scene);

    CommandBuffer cmd_buf = {};
    if (external_cmd_buf_.vk_cmd_buf) {
        ctx_->backend_frame = external_cmd_buf_.index;
        cmd_buf = external_cmd_buf_.vk_cmd_buf;
    }

#if !RUN_IN_LOCKSTEP
    if (!external_cmd_buf_.vk_cmd_buf) {
        ctx_->api().vkWaitForFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame), VK_TRUE,
                                    UINT64_MAX);
        ctx_->api().vkResetFences(ctx_->device(), 1, &ctx_->in_flight_fence(ctx_->backend_frame));
    }
#endif

    ctx_->ReadbackTimestampQueries(ctx_->backend_frame);
    HarvestDenoiseStats_();
    ctx_->DestroyDeferredResources(ctx_->backend_frame);
    ctx_->default_descr_alloc()->Reset();

#if RUN_IN_LOCKSTEP
    cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());
#else
    if (!cmd_buf) {
        VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        cmd_buf = ctx_->draw_cmd_buf(ctx_->backend_frame);
        ctx_->api().vkBeginCommandBuffer(cmd_buf, &begin_info);
    }
#endif

    { // Reset spatial cache
        DebugMarker _(ctx_.get(), cmd_buf, "Ray::ResetSpatialCache");
        s.spatial_cache_voxels_prev_.buf().Fill(0, s.spatial_cache_voxels_prev_.buf().size(), 0, cmd_buf);
    }

#if RUN_IN_LOCKSTEP
    EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
#else
    if (!external_cmd_buf_.vk_cmd_buf) {
        ctx_->api().vkEndCommandBuffer(cmd_buf);

        const int prev_frame = (ctx_->backend_frame + MaxFramesInFlight - 1) % MaxFramesInFlight;

        VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};

        const VkSemaphore wait_semaphores[] = {ctx_->render_finished_semaphore(prev_frame)};
        const VkPipelineStageFlags wait_stages[] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};

        if (ctx_->render_finished_semaphore_is_set[prev_frame]) {
            submit_info.waitSemaphoreCount = 1;
            submit_info.pWaitSemaphores = wait_semaphores;
            submit_info.pWaitDstStageMask = wait_stages;
        }

        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &ctx_->draw_cmd_buf(ctx_->backend_frame);

        submit_info.signalSemaphoreCount = 1;
        submit_info.pSignalSemaphores = &ctx_->render_finished_semaphore(ctx_->backend_frame);

        const VkResult res = ctx_->api().vkQueueSubmit(ctx_->graphics_queue(), 1, &submit_info,
                                                       ctx_->in_flight_fence(ctx_->backend_frame));
        if (res != VK_SUCCESS) {
            ctx_->log()->Error("Failed to submit into a queue!");
        }

        ctx_->render_finished_semaphore_is_set[ctx_->backend_frame] = true;
        ctx_->render_finished_semaphore_is_set[prev_frame] = false;

        ctx_->backend_frame = (ctx_->backend_frame + 1) % MaxFramesInFlight;
    }
#endif
}

Ray::color_data_rgba_t Ray::Vk::Renderer::get_pixels_ref(const bool tonemap) const {
    if (frame_dirty_ || pixel_readback_is_tonemapped_ != tonemap) {
        CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());

        { // download result
            DebugMarker _(ctx_.get(), cmd_buf, "Ray::Download Result");

            // TODO: fix this!
            const auto &buffer_to_use = tonemap ? final_buf_ : raw_filtered_buf_;

            const TransitionInfo res_transitions[] = {{&buffer_to_use, eResState::CopySrc},
                                                      {&pixel_readback_buf_, eResState::CopyDst}};
            TransitionResourceStates(cmd_buf, AllStages, AllStages, res_transitions);

            CopyImageToBuffer(buffer_to_use, 0, 0, 0, w_, h_, pixel_readback_buf_, cmd_buf, 0);
        }

        InsertReadbackMemoryBarrier(ctx_->api(), cmd_buf);

#if RUN_IN_LOCKSTEP
        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
#else
        ctx_->api().vkEndCommandBuffer(cmd_buf);

        // Wait for all in-flight frames to not leave semaphores in unwaited state
        SmallVector<VkSemaphore, MaxFramesInFlight> wait_semaphores;
        SmallVector<VkPipelineStageFlags, MaxFramesInFlight> wait_stages;
        for (int i = 0; i < MaxFramesInFlight; ++i) {
            const bool is_set = ctx_->render_finished_semaphore_is_set[i];
            if (is_set) {
                wait_semaphores.push_back(ctx_->render_finished_semaphore(i));
                wait_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            }
        }

        VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};

        submit_info.waitSemaphoreCount = wait_semaphores.size();
        submit_info.pWaitSemaphores = wait_semaphores.data();
        submit_info.pWaitDstStageMask = wait_stages.data();

        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &cmd_buf;

        ctx_->api().vkQueueSubmit(ctx_->graphics_queue(), 1, &submit_info, VK_NULL_HANDLE);
        ctx_->api().vkQueueWaitIdle(ctx_->graphics_queue());

        ctx_->api().vkFreeCommandBuffers(ctx_->device(), ctx_->temp_command_pool(), 1, &cmd_buf);
#endif
        // Can be reset after vkQueueWaitIdle
        for (bool &is_set : ctx_->render_finished_semaphore_is_set) {
            is_set = false;
        }

        frame_dirty_ = false;
        pixel_readback_is_tonemapped_ = tonemap;
    }

    return {frame_pixels_, w_};
}

Ray::color_data_rgba_t Ray::Vk::Renderer::get_aux_pixels_ref(const eAUXBuffer buf) const {
    const bool is_base_color = buf == eAUXBuffer::BaseColor;
    const bool is_variance = buf == eAUXBuffer::Variance;

    bool &dirty_flag = is_base_color ? base_color_dirty_ : (is_variance ? variance_dirty_ : depth_normals_dirty_);

    const auto &buffer_to_use =
        is_base_color ? base_color_buf_ : (is_variance ? temp_buf0_ : depth_normals_buf_);
    const auto &readback_buffer_to_use =
        is_base_color ? base_color_readback_buf_ : (is_variance ? variance_readback_buf_ : depth_normals_readback_buf_);

    if (dirty_flag) {
        CommandBuffer cmd_buf = BegSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->temp_command_pool());

        { // download result
            DebugMarker _(ctx_.get(), cmd_buf, "Ray::Download Result");

            const TransitionInfo res_transitions[] = {{&buffer_to_use, eResState::CopySrc},
                                                      {&readback_buffer_to_use, eResState::CopyDst}};
            TransitionResourceStates(cmd_buf, AllStages, AllStages, res_transitions);

            CopyImageToBuffer(buffer_to_use, 0, 0, 0, w_, h_, readback_buffer_to_use, cmd_buf, 0);
        }

        InsertReadbackMemoryBarrier(ctx_->api(), cmd_buf);

#if RUN_IN_LOCKSTEP
        EndSingleTimeCommands(ctx_->api(), ctx_->device(), ctx_->graphics_queue(), cmd_buf, ctx_->temp_command_pool());
#else
        ctx_->api().vkEndCommandBuffer(cmd_buf);

        // Wait for all in-flight frames to not leave semaphores in unwaited state
        SmallVector<VkSemaphore, MaxFramesInFlight> wait_semaphores;
        SmallVector<VkPipelineStageFlags, MaxFramesInFlight> wait_stages;
        for (int i = 0; i < MaxFramesInFlight; ++i) {
            const bool is_set = ctx_->render_finished_semaphore_is_set[i];
            if (is_set) {
                wait_semaphores.push_back(ctx_->render_finished_semaphore(i));
                wait_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            }
        }

        VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};

        submit_info.waitSemaphoreCount = wait_semaphores.size();
        submit_info.pWaitSemaphores = wait_semaphores.data();
        submit_info.pWaitDstStageMask = wait_stages.data();

        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &cmd_buf;

        ctx_->api().vkQueueSubmit(ctx_->graphics_queue(), 1, &submit_info, VK_NULL_HANDLE);
        ctx_->api().vkQueueWaitIdle(ctx_->graphics_queue());

        ctx_->api().vkFreeCommandBuffers(ctx_->device(), ctx_->temp_command_pool(), 1, &cmd_buf);
#endif
        // Can be reset after vkQueueWaitIdle
        for (bool &is_set : ctx_->render_finished_semaphore_is_set) {
            is_set = false;
        }

        dirty_flag = false;
    }

    const color_rgba_t *pixels = is_base_color ? base_color_pixels_ : (is_variance ? variance_pixels_
                                                                                   : depth_normals_pixels_);
    return {pixels, w_};
}

Ray::GpuImage Ray::Vk::Renderer::get_native_raw_pixels() const {
    return GpuImage{raw_filtered_buf_.handle().img, raw_filtered_buf_.handle().views[0],
                    eGPUResState(raw_filtered_buf_.resource_state)};
}

bool Ray::Vk::Renderer::InitUNetFilterPipelines(
    const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) {
    ILog *log = ctx_->log();

    auto select_unet_shader = [this](Span<const uint8_t> default_shader, Span<const uint8_t> fp16_shader,
                                     Span<const uint8_t> coop_shader_16x16x16_CF16,
                                     Span<const uint8_t> coop_shader_8x8x16_CF32) {
        if (use_coop_matrix_) {
            const auto &p = ctx_->coop_mat_properties();
            if (p.MSize == 16 && p.NSize == 16 && p.KSize == 16 &&
                p.CType == VkComponentTypeKHR::VK_COMPONENT_TYPE_FLOAT16_KHR) {
                return coop_shader_16x16x16_CF16;
            } else if (p.MSize == 8 && p.NSize == 8 && p.KSize == 16 &&
                       p.CType == VkComponentTypeKHR::VK_COMPONENT_TYPE_FLOAT32_KHR) {
                return coop_shader_8x8x16_CF32;
            }
        }
        return use_fp16_ ? fp16_shader : default_shader;
    };

AGAIN:

    SmallVector<std::tuple<Shader &, Program &, Pipeline &, std::string_view, Span<const uint8_t>, eShaderType, bool>,
                32>
        shaders_to_init = {
            {sh_.convolution_Img_9_32, prog_.convolution_Img_9_32, pi_.convolution_Img_9_32, "Convolution Img 9 32",
             select_unet_shader(internal_shaders_output_convolution_Img_9_32_fp32_comp_spv,
                                internal_shaders_output_convolution_Img_9_32_fp16_comp_spv,
                                internal_shaders_output_convolution_Img_9_32_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_Img_9_32_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_32_32_Downsample, prog_.convolution_32_32_Downsample, pi_.convolution_32_32_Downsample,
             "Convolution 32 32 Downsample",
             select_unet_shader(internal_shaders_output_convolution_32_32_Downsample_fp32_comp_spv,
                                internal_shaders_output_convolution_32_32_Downsample_fp16_comp_spv,
                                internal_shaders_output_convolution_32_32_Downsample_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_32_32_Downsample_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_32_48_Downsample, prog_.convolution_32_48_Downsample, pi_.convolution_32_48_Downsample,
             "Convolution 32 48 Downsample",
             select_unet_shader(internal_shaders_output_convolution_32_48_Downsample_fp32_comp_spv,
                                internal_shaders_output_convolution_32_48_Downsample_fp16_comp_spv,
                                internal_shaders_output_convolution_32_48_Downsample_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_32_48_Downsample_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_48_64_Downsample, prog_.convolution_48_64_Downsample, pi_.convolution_48_64_Downsample,
             "Convolution 48 64 Downsample",
             select_unet_shader(internal_shaders_output_convolution_48_64_Downsample_fp32_comp_spv,
                                internal_shaders_output_convolution_48_64_Downsample_fp16_comp_spv,
                                internal_shaders_output_convolution_48_64_Downsample_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_48_64_Downsample_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_64_80_Downsample, prog_.convolution_64_80_Downsample, pi_.convolution_64_80_Downsample,
             "Convolution 64 80 Downsample",
             select_unet_shader(internal_shaders_output_convolution_64_80_Downsample_fp32_comp_spv,
                                internal_shaders_output_convolution_64_80_Downsample_fp16_comp_spv,
                                internal_shaders_output_convolution_64_80_Downsample_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_64_80_Downsample_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_64_64, prog_.convolution_64_64, pi_.convolution_64_64, "Convolution 64 64",
             select_unet_shader(internal_shaders_output_convolution_64_64_fp32_comp_spv,
                                internal_shaders_output_convolution_64_64_fp16_comp_spv,
                                internal_shaders_output_convolution_64_64_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_64_64_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_64_32, prog_.convolution_64_32, pi_.convolution_64_32, "Convolution 64 32",
             select_unet_shader(internal_shaders_output_convolution_64_32_fp32_comp_spv,
                                internal_shaders_output_convolution_64_32_fp16_comp_spv,
                                internal_shaders_output_convolution_64_32_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_64_32_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_80_96, prog_.convolution_80_96, pi_.convolution_80_96, "Convolution 80 96",
             select_unet_shader(internal_shaders_output_convolution_80_96_fp32_comp_spv,
                                internal_shaders_output_convolution_80_96_fp16_comp_spv,
                                internal_shaders_output_convolution_80_96_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_80_96_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_96_96, prog_.convolution_96_96, pi_.convolution_96_96, "Convolution 96 96",
             select_unet_shader(internal_shaders_output_convolution_96_96_fp32_comp_spv,
                                internal_shaders_output_convolution_96_96_fp16_comp_spv,
                                internal_shaders_output_convolution_96_96_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_96_96_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_112_112, prog_.convolution_112_112, pi_.convolution_112_112, "Convolution 112 112",
             select_unet_shader(internal_shaders_output_convolution_112_112_fp32_comp_spv,
                                internal_shaders_output_convolution_112_112_fp16_comp_spv,
                                internal_shaders_output_convolution_112_112_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_112_112_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_concat_96_64_112, prog_.convolution_concat_96_64_112, pi_.convolution_concat_96_64_112,
             "Convolution Concat 96 64 112",
             select_unet_shader(internal_shaders_output_convolution_concat_96_64_112_fp32_comp_spv,
                                internal_shaders_output_convolution_concat_96_64_112_fp16_comp_spv,
                                internal_shaders_output_convolution_concat_96_64_112_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_concat_96_64_112_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_concat_112_48_96, prog_.convolution_concat_112_48_96, pi_.convolution_concat_112_48_96,
             "Convolution Concat 112 48 96",
             select_unet_shader(internal_shaders_output_convolution_concat_112_48_96_fp32_comp_spv,
                                internal_shaders_output_convolution_concat_112_48_96_fp16_comp_spv,
                                internal_shaders_output_convolution_concat_112_48_96_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_concat_112_48_96_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_concat_96_32_64, prog_.convolution_concat_96_32_64, pi_.convolution_concat_96_32_64,
             "Convolution Concat 96 32 64",
             select_unet_shader(internal_shaders_output_convolution_concat_96_32_64_fp32_comp_spv,
                                internal_shaders_output_convolution_concat_96_32_64_fp16_comp_spv,
                                internal_shaders_output_convolution_concat_96_32_64_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_concat_96_32_64_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_concat_64_9_64, prog_.convolution_concat_64_9_64, pi_.convolution_concat_64_9_64,
             "Convolution Concat 64 9 64",
             select_unet_shader(internal_shaders_output_convolution_concat_64_9_64_fp32_comp_spv,
                                internal_shaders_output_convolution_concat_64_9_64_fp16_comp_spv,
                                internal_shaders_output_convolution_concat_64_9_64_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_concat_64_9_64_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false},
            {sh_.convolution_32_3_img, prog_.convolution_32_3_img, pi_.convolution_32_3_img, "Convolution 32 3 Img",
             select_unet_shader(internal_shaders_output_convolution_32_3_img_fp32_comp_spv,
                                internal_shaders_output_convolution_32_3_img_fp16_comp_spv,
                                internal_shaders_output_convolution_32_3_img_coop_16x16x16_CF16_comp_spv,
                                internal_shaders_output_convolution_32_3_img_coop_8x8x16_CF32_comp_spv),
             eShaderType::Comp, false}};
    const int subgroup_size = use_coop_matrix_ ? 32 : -1;
    const bool require_full_subgroup = use_coop_matrix_;
    parallel_for(0, int(shaders_to_init.size()), [&](const int i) {
        std::get<6>(shaders_to_init[i]) =
            std::get<0>(shaders_to_init[i])
                .Init(std::get<3>(shaders_to_init[i]), ctx_.get(), Inflate(std::get<4>(shaders_to_init[i])),
                      std::get<5>(shaders_to_init[i]), log);
        std::get<1>(shaders_to_init[i]) =
            Program{std::get<3>(shaders_to_init[i]), ctx_.get(), &std::get<0>(shaders_to_init[i]), log};
        std::get<2>(shaders_to_init[i])
            .Init(ctx_.get(), &std::get<1>(shaders_to_init[i]), log, subgroup_size, require_full_subgroup);
    });

    bool result = true;
    for (const auto &sh : shaders_to_init) {
        result &= std::get<6>(sh);
    }

    if (!result && use_coop_matrix_) {
        ctx_->log()->Warning("Failed to initialize UNet pipelines, retrying without cooperative matrix!");
        use_coop_matrix_ = false;
        goto AGAIN;
    }

    return result;
}

void Ray::Vk::Renderer::kernel_IntersectScene_RTPipe(
    CommandBuffer cmd_buf, const Buffer &indir_args, const int indir_args_index, const pass_settings_t &ps,
    const scene_data_t &sc_data, const Buffer &rand_seq, const uint32_t rand_seed, const int iteration,
    const uint32_t node_index, const float cam_fwd[3], const float clip_dist, Span<const ImageAtlas> tex_atlases,
    const BindlessTexData &bindless_tex, const Buffer &rays, const Buffer *sort_perm, const Buffer &out_hits) {
    Pipeline &pi = sort_perm ? pi_.intersect_scene_indirect_rtpipe : pi_.intersect_scene_indirect_rtpipe_primary;

    const TransitionInfo res_transitions[] = {{&indir_args, eResState::IndirectArgument},
                                              {&rays, eResState::UnorderedAccess},
                                              {&out_hits, eResState::UnorderedAccess}};
    TransitionResourceStates(cmd_buf, AllStages, AllStages, res_transitions);

    SmallVector<Binding, 32> bindings = {
        {eBindTarget::SBufRO, IntersectScene::VERTICES_BUF_SLOT, sc_data.vertices},
        {eBindTarget::SBufRO, IntersectScene::VTX_INDICES_BUF_SLOT, sc_data.vtx_indices},
        {eBindTarget::SBufRO, IntersectScene::TRI_MATERIALS_BUF_SLOT, sc_data.tri_materials},
        {eBindTarget::SBufRO, IntersectScene::MATERIALS_BUF_SLOT, sc_data.materials},
        {eBindTarget::SBufRO, IntersectScene::RANDOM_SEQ_BUF_SLOT, rand_seq},
        {eBindTarget::SBufRW, IntersectScene::RAYS_BUF_SLOT, rays},
        {eBindTarget::AccStruct, IntersectScene::TLAS_SLOT, sc_data.rt_tlas},
        {eBindTarget::SBufRW, IntersectScene::OUT_HITS_BUF_SLOT, out_hits}};
    if (sort_perm) {
        bindings.emplace_back(eBindTarget::SBufRO, IntersectScene::SORT_RAY_INDICES_BUF_SLOT, *sort_perm);
    }

    assert(bindless_tex.rt_descr_set);
    ctx_->api().vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pi.layout(), 1, 1,
                                        &bindless_tex.rt_descr_set, 0, nullptr);

    IntersectScene::Params uniform_params = {};
    uniform_params.node_index = node_index;
    uniform_params.clip_dist = clip_dist;
    uniform_params.min_transp_depth = ps.min_transp_depth;
    uniform_params.max_transp_depth = ps.max_transp_depth;
    uniform_params.rand_seed = rand_seed;
    uniform_params.iteration = iteration;
    if (cam_fwd) {
        memcpy(&uniform_params.cam_fwd[0], &cam_fwd[0], 3 * sizeof(float));
    }

    TraceRaysIndirect(cmd_buf, pi, indir_args, indir_args_index * sizeof(TraceRaysIndirectCommand), bindings,
                      &uniform_params, sizeof(uniform_params), ctx_->default_descr_alloc(), ctx_->log());
}

void Ray::Vk::Renderer::kernel_DebugRT(CommandBuffer cmd_buf, const scene_data_t &sc_data, uint32_t node_index,
                                       const Buffer &rays, const Image &out_pixels) {
    const TransitionInfo res_transitions[] = {{&rays, eResState::UnorderedAccess},
                                              {&out_pixels, eResState::UnorderedAccess}};
    TransitionResourceStates(cmd_buf, AllStages, AllStages, res_transitions);

    const Binding bindings[] = {{eBindTarget::SBufRO, DebugRT::TRIS_BUF_SLOT, sc_data.tris},
                                {eBindTarget::SBufRO, DebugRT::TRI_INDICES_BUF_SLOT, sc_data.tri_indices},
                                {eBindTarget::SBufRO, DebugRT::NODES_BUF_SLOT, sc_data.nodes},
                                {eBindTarget::SBufRO, DebugRT::MESH_INSTANCES_BUF_SLOT, sc_data.mesh_instances},
                                {eBindTarget::AccStruct, DebugRT::TLAS_SLOT, sc_data.rt_tlas},
                                {eBindTarget::SBufRO, DebugRT::RAYS_BUF_SLOT, rays},
                                {eBindTarget::Image, DebugRT::OUT_IMG_SLOT, out_pixels}};

    const uint32_t grp_count[3] = {uint32_t((w_ + DebugRT::LOCAL_GROUP_SIZE_X - 1) / DebugRT::LOCAL_GROUP_SIZE_X),
                                   uint32_t((h_ + DebugRT::LOCAL_GROUP_SIZE_Y - 1) / DebugRT::LOCAL_GROUP_SIZE_Y), 1u};

    DebugRT::Params uniform_params = {};
    uniform_params.img_size[0] = w_;
    uniform_params.img_size[1] = h_;
    uniform_params.node_index = node_index;

    DispatchCompute(cmd_buf, pi_.debug_rt, grp_count, bindings, &uniform_params, sizeof(uniform_params),
                    ctx_->default_descr_alloc(), ctx_->log());
}

#pragma warning(push)
#pragma warning(disable : 6262) // Function uses a lot of stack

bool Ray::Vk::Renderer::InitPipelines(ILog *log,
                                      const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) {
    SmallVector<std::tuple<Shader &, std::string_view, Span<const uint8_t>, eShaderType, bool>, 32> shaders_to_init = {
        {sh_.prim_rays_gen_simple, "Primary Raygen Simple", internal_shaders_output_primary_ray_gen_simple_comp_spv,
         eShaderType::Comp, false},
        {sh_.prim_rays_gen_adaptive, "Primary Raygen Adaptive",
         internal_shaders_output_primary_ray_gen_adaptive_comp_spv, eShaderType::Comp, false},
        {sh_.intersect_area_lights, "Intersect Area Lights", internal_shaders_output_intersect_area_lights_comp_spv,
         eShaderType::Comp, false},
        {sh_.shade_sky, "Shade Sky", internal_shaders_output_shade_sky_comp_spv, eShaderType::Comp, false},
        {sh_.shade_sky_primary, "Shade Sky (Primary)", internal_shaders_output_shade_sky_primary_comp_spv,
         eShaderType::Comp, false},
        {sh_.prepare_indir_args, "Prepare Indir Args", internal_shaders_output_prepare_indir_args_comp_spv,
         eShaderType::Comp, false},
        {sh_.mix_incremental, "Mix Incremental", internal_shaders_output_mix_incremental_comp_spv, eShaderType::Comp,
         false},
        {sh_.postprocess, "Postprocess", internal_shaders_output_postprocess_comp_spv, eShaderType::Comp, false},
        {sh_.filter_variance, "Filter Variance", internal_shaders_output_filter_variance_comp_spv, eShaderType::Comp,
         false},
        {sh_.nlm_filter, "NLM Filter", internal_shaders_output_nlm_filter_comp_spv, eShaderType::Comp, false},
        {sh_.sort_local, "Sort Local", internal_shaders_output_sort_local_comp_spv, eShaderType::Comp, false},
        {sh_.bucket_key_primary, "Bucket Key (Primary)",
         PickShader(internal_shaders_output_bucket_key_primary_bindless_comp_spv,
                    internal_shaders_output_bucket_key_primary_comp_spv),
         eShaderType::Comp, false},
        {sh_.bucket_key_secondary, "Bucket Key (Secondary)",
         PickShader(internal_shaders_output_bucket_key_secondary_bindless_comp_spv,
                    internal_shaders_output_bucket_key_secondary_comp_spv),
         eShaderType::Comp, false},
        {sh_.bucket_scan, "Bucket Scan", internal_shaders_output_bucket_scan_comp_spv, eShaderType::Comp, false},
        {sh_.bucket_scatter, "Bucket Scatter", internal_shaders_output_bucket_scatter_comp_spv, eShaderType::Comp,
         false},
        {sh_.spatial_cache_resolve, "Spatial Cache Resolve", internal_shaders_output_spatial_cache_resolve_comp_spv,
         eShaderType::Comp, false}};

    // -DBUCKET permutations for the material buckets: blob tables indexed by bucket id (== eShadingNode id)
    static const std::pair<Span<const uint8_t>, Span<const uint8_t>> bucket_blobs_plain[NUM_SHADING_BUCKETS] = {
        {internal_shaders_output_shade_secondary_bindless_bucket0_comp_spv,
         internal_shaders_output_shade_secondary_atlas_bucket0_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_bucket1_comp_spv,
         internal_shaders_output_shade_secondary_atlas_bucket1_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_bucket2_comp_spv,
         internal_shaders_output_shade_secondary_atlas_bucket2_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_bucket3_comp_spv,
         internal_shaders_output_shade_secondary_atlas_bucket3_comp_spv},
        // bucket 4 (Mix) has no variant: the chain-aware key resolves Mix roots to their leaf bucket
        {},
        {internal_shaders_output_shade_secondary_bindless_bucket5_comp_spv,
         internal_shaders_output_shade_secondary_atlas_bucket5_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_bucket6_comp_spv,
         internal_shaders_output_shade_secondary_atlas_bucket6_comp_spv},
        {}, // bucket 7 (deferred sky): shaded by the shade_sky pass off the key list
        {internal_shaders_output_shade_secondary_bindless_bucket8_comp_spv,
         internal_shaders_output_shade_secondary_atlas_bucket8_comp_spv},
        {}, // bucket 9 (void): zero contribution, never dispatched
        {internal_shaders_output_shade_secondary_bindless_bucket10_comp_spv,
         internal_shaders_output_shade_secondary_atlas_bucket10_comp_spv}};
    static const std::pair<Span<const uint8_t>, Span<const uint8_t>> bucket_blobs_query[NUM_SHADING_BUCKETS] = {
        {internal_shaders_output_shade_secondary_bindless_cache_query_bucket0_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_query_bucket0_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_query_bucket1_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_query_bucket1_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_query_bucket2_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_query_bucket2_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_query_bucket3_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_query_bucket3_comp_spv},
        {}, // bucket 4 (Mix): resolved by the key, no variant
        {internal_shaders_output_shade_secondary_bindless_cache_query_bucket5_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_query_bucket5_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_query_bucket6_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_query_bucket6_comp_spv},
        {}, // bucket 7 (deferred sky): shaded by the shade_sky pass off the key list
        {internal_shaders_output_shade_secondary_bindless_cache_query_bucket8_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_query_bucket8_comp_spv},
        {}, // bucket 9 (void): zero contribution, never dispatched
        {internal_shaders_output_shade_secondary_bindless_cache_query_bucket10_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_query_bucket10_comp_spv}};
    static const std::string_view bucket_names_plain[NUM_SHADING_BUCKETS] = {
        "Shade (Secondary) (Bucket Diffuse)",    "Shade (Secondary) (Bucket Glossy)",
        "Shade (Secondary) (Bucket Refractive)", "Shade (Secondary) (Bucket Emissive)",
        "Shade (Secondary) (Bucket Mix)",        "Shade (Secondary) (Bucket Transparent)",
        "Shade (Secondary) (Bucket Principled)", "",
        "Shade (Secondary) (Bucket Area Light)", "",
        "Shade (Secondary) (Bucket Sky Simple)"};
    static const std::string_view bucket_names_query[NUM_SHADING_BUCKETS] = {
        "Shade (Secondary) (Cache Query) (Bucket Diffuse)",    "Shade (Secondary) (Cache Query) (Bucket Glossy)",
        "Shade (Secondary) (Cache Query) (Bucket Refractive)", "Shade (Secondary) (Cache Query) (Bucket Emissive)",
        "Shade (Secondary) (Cache Query) (Bucket Mix)",        "Shade (Secondary) (Cache Query) (Bucket Transparent)",
        "Shade (Secondary) (Cache Query) (Bucket Principled)", "",
        "Shade (Secondary) (Cache Query) (Bucket Area Light)", "",
        "Shade (Secondary) (Cache Query) (Bucket Sky Simple)"};
    // the same permutations for the primary pass
    static const std::pair<Span<const uint8_t>, Span<const uint8_t>> bucket_blobs_plain_primary[NUM_SHADING_BUCKETS] = {
        {internal_shaders_output_shade_primary_bindless_bucket0_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket0_comp_spv},
        {internal_shaders_output_shade_primary_bindless_bucket1_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket1_comp_spv},
        {internal_shaders_output_shade_primary_bindless_bucket2_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket2_comp_spv},
        {internal_shaders_output_shade_primary_bindless_bucket3_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket3_comp_spv},
        {}, // bucket 4 (Mix): resolved by the key, no variant
        {internal_shaders_output_shade_primary_bindless_bucket5_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket5_comp_spv},
        {internal_shaders_output_shade_primary_bindless_bucket6_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket6_comp_spv},
        {internal_shaders_output_shade_primary_bindless_bucket7_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket7_comp_spv}, // zero base for shade_sky to add onto
        {internal_shaders_output_shade_primary_bindless_bucket8_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket8_comp_spv},
        {internal_shaders_output_shade_primary_bindless_bucket9_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket9_comp_spv}, // zero contribution, stored as the sample base
        {internal_shaders_output_shade_primary_bindless_bucket10_comp_spv,
         internal_shaders_output_shade_primary_atlas_bucket10_comp_spv}};
    static const std::pair<Span<const uint8_t>, Span<const uint8_t>> bucket_blobs_query_primary[NUM_SHADING_BUCKETS] = {
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket0_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket0_comp_spv},
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket1_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket1_comp_spv},
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket2_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket2_comp_spv},
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket3_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket3_comp_spv},
        {}, // bucket 4 (Mix): resolved by the key, no variant
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket5_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket5_comp_spv},
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket6_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket6_comp_spv},
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket7_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket7_comp_spv}, // zero base for shade_sky
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket8_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket8_comp_spv},
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket9_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket9_comp_spv}, // zero, stored as the sample base
        {internal_shaders_output_shade_primary_bindless_cache_query_bucket10_comp_spv,
         internal_shaders_output_shade_primary_atlas_cache_query_bucket10_comp_spv}};
    static const std::string_view bucket_names_plain_primary[NUM_SHADING_BUCKETS] = {
        "Shade (Primary) (Bucket Diffuse)",    "Shade (Primary) (Bucket Glossy)",
        "Shade (Primary) (Bucket Refractive)", "Shade (Primary) (Bucket Emissive)",
        "Shade (Primary) (Bucket Mix)",        "Shade (Primary) (Bucket Transparent)",
        "Shade (Primary) (Bucket Principled)", "Shade (Primary) (Bucket Sky Deferred)",
        "Shade (Primary) (Bucket Area Light)", "Shade (Primary) (Bucket Void)",
        "Shade (Primary) (Bucket Sky Simple)"};
    static const std::string_view bucket_names_query_primary[NUM_SHADING_BUCKETS] = {
        "Shade (Primary) (Cache Query) (Bucket Diffuse)",    "Shade (Primary) (Cache Query) (Bucket Glossy)",
        "Shade (Primary) (Cache Query) (Bucket Refractive)", "Shade (Primary) (Cache Query) (Bucket Emissive)",
        "Shade (Primary) (Cache Query) (Bucket Mix)",        "Shade (Primary) (Cache Query) (Bucket Transparent)",
        "Shade (Primary) (Cache Query) (Bucket Principled)", "Shade (Primary) (Cache Query) (Bucket Sky Deferred)",
        "Shade (Primary) (Cache Query) (Bucket Area Light)", "Shade (Primary) (Cache Query) (Bucket Void)",
        "Shade (Primary) (Cache Query) (Bucket Sky Simple)"};
    static const std::pair<Span<const uint8_t>, Span<const uint8_t>> bucket_blobs_update[NUM_SHADING_BUCKETS] = {
        {internal_shaders_output_shade_secondary_bindless_cache_update_bucket0_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_update_bucket0_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_update_bucket1_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_update_bucket1_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_update_bucket2_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_update_bucket2_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_update_bucket3_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_update_bucket3_comp_spv},
        {}, // bucket 4 (Mix): resolved by the key, no variant
        {internal_shaders_output_shade_secondary_bindless_cache_update_bucket5_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_update_bucket5_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_update_bucket6_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_update_bucket6_comp_spv},
        {}, // bucket 7 (deferred sky): the cache-Update key never defers sky
        {internal_shaders_output_shade_secondary_bindless_cache_update_bucket8_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_update_bucket8_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_update_bucket9_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_update_bucket9_comp_spv},
        {internal_shaders_output_shade_secondary_bindless_cache_update_bucket10_comp_spv,
         internal_shaders_output_shade_secondary_atlas_cache_update_bucket10_comp_spv},
    };
    static const std::string_view bucket_names_update[NUM_SHADING_BUCKETS] = {
        "Shade (Secondary) (Cache Update) (Bucket Diffuse)",
        "Shade (Secondary) (Cache Update) (Bucket Glossy)",
        "Shade (Secondary) (Cache Update) (Bucket Refractive)",
        "Shade (Secondary) (Cache Update) (Bucket Emissive)",
        "",
        "Shade (Secondary) (Cache Update) (Bucket Transparent)",
        "Shade (Secondary) (Cache Update) (Bucket Principled)",
        "",
        "Shade (Secondary) (Cache Update) (Bucket Area Light)",
        "Shade (Secondary) (Cache Update) (Bucket Void)",
        "Shade (Secondary) (Cache Update) (Bucket Sky Simple)",
    };
    static const std::pair<Span<const uint8_t>, Span<const uint8_t>> bucket_blobs_update_primary[NUM_SHADING_BUCKETS] =
        {
            {internal_shaders_output_shade_primary_bindless_cache_update_bucket0_comp_spv,
             internal_shaders_output_shade_primary_atlas_cache_update_bucket0_comp_spv},
            {internal_shaders_output_shade_primary_bindless_cache_update_bucket1_comp_spv,
             internal_shaders_output_shade_primary_atlas_cache_update_bucket1_comp_spv},
            {internal_shaders_output_shade_primary_bindless_cache_update_bucket2_comp_spv,
             internal_shaders_output_shade_primary_atlas_cache_update_bucket2_comp_spv},
            {internal_shaders_output_shade_primary_bindless_cache_update_bucket3_comp_spv,
             internal_shaders_output_shade_primary_atlas_cache_update_bucket3_comp_spv},
            {}, // bucket 4 (Mix): resolved by the key, no variant
            {internal_shaders_output_shade_primary_bindless_cache_update_bucket5_comp_spv,
             internal_shaders_output_shade_primary_atlas_cache_update_bucket5_comp_spv},
            {internal_shaders_output_shade_primary_bindless_cache_update_bucket6_comp_spv,
             internal_shaders_output_shade_primary_atlas_cache_update_bucket6_comp_spv},
            {}, // bucket 7 (deferred sky): the cache-Update key never defers sky
            {internal_shaders_output_shade_primary_bindless_cache_update_bucket8_comp_spv,
             internal_shaders_output_shade_primary_atlas_cache_update_bucket8_comp_spv},
            {internal_shaders_output_shade_primary_bindless_cache_update_bucket9_comp_spv,
             internal_shaders_output_shade_primary_atlas_cache_update_bucket9_comp_spv},
            {internal_shaders_output_shade_primary_bindless_cache_update_bucket10_comp_spv,
             internal_shaders_output_shade_primary_atlas_cache_update_bucket10_comp_spv},
        };
    static const std::string_view bucket_names_update_primary[NUM_SHADING_BUCKETS] = {
        "Shade (Primary) (Cache Update) (Bucket Diffuse)",
        "Shade (Primary) (Cache Update) (Bucket Glossy)",
        "Shade (Primary) (Cache Update) (Bucket Refractive)",
        "Shade (Primary) (Cache Update) (Bucket Emissive)",
        "",
        "Shade (Primary) (Cache Update) (Bucket Transparent)",
        "Shade (Primary) (Cache Update) (Bucket Principled)",
        "",
        "Shade (Primary) (Cache Update) (Bucket Area Light)",
        "Shade (Primary) (Cache Update) (Bucket Void)",
        "Shade (Primary) (Cache Update) (Bucket Sky Simple)",
    };
    for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
        if (b == BUCKET_MIX || b == BUCKET_SKY_DEFERRED) {
            continue;
        }
        shaders_to_init.emplace_back(sh_.shade_secondary_cache_update_bucket[b], bucket_names_update[b],
                                     PickShader(bucket_blobs_update[b].first, bucket_blobs_update[b].second),
                                     eShaderType::Comp, false);
        shaders_to_init.emplace_back(
            sh_.shade_primary_cache_update_bucket[b], bucket_names_update_primary[b],
            PickShader(bucket_blobs_update_primary[b].first, bucket_blobs_update_primary[b].second), eShaderType::Comp,
            false);
    }
    shaders_to_init.emplace_back(sh_.bucket_key_primary_update, "Bucket Key (Primary) (Cache Update)",
                                 PickShader(internal_shaders_output_bucket_key_primary_update_bindless_comp_spv,
                                            internal_shaders_output_bucket_key_primary_update_comp_spv),
                                 eShaderType::Comp, false);
    shaders_to_init.emplace_back(sh_.bucket_key_secondary_update, "Bucket Key (Secondary) (Cache Update)",
                                 PickShader(internal_shaders_output_bucket_key_secondary_update_bindless_comp_spv,
                                            internal_shaders_output_bucket_key_secondary_update_comp_spv),
                                 eShaderType::Comp, false);
    for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
        if (b == BUCKET_MIX || b == BUCKET_SKY_DEFERRED || b == BUCKET_VOID) {
            continue;
        }
        shaders_to_init.emplace_back(sh_.shade_secondary_bucket[b], bucket_names_plain[b],
                                     PickShader(bucket_blobs_plain[b].first, bucket_blobs_plain[b].second),
                                     eShaderType::Comp, false);
        shaders_to_init.emplace_back(sh_.shade_secondary_cache_query_bucket[b], bucket_names_query[b],
                                     PickShader(bucket_blobs_query[b].first, bucket_blobs_query[b].second),
                                     eShaderType::Comp, false);
    }
    // the primary pass also compiles the zero buckets: their store is the sample base that
    // shade_sky adds the deferred sky onto, and where the feature temps get their zero-store
    for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
        if (b == BUCKET_MIX) {
            continue;
        }
        shaders_to_init.emplace_back(
            sh_.shade_primary_bucket[b], bucket_names_plain_primary[b],
            PickShader(bucket_blobs_plain_primary[b].first, bucket_blobs_plain_primary[b].second), eShaderType::Comp,
            false);
        shaders_to_init.emplace_back(
            sh_.shade_primary_cache_query_bucket[b], bucket_names_query_primary[b],
            PickShader(bucket_blobs_query_primary[b].first, bucket_blobs_query_primary[b].second), eShaderType::Comp,
            false);
    }

    if (use_hwrt_) {
        shaders_to_init.emplace_back(
            sh_.intersect_scene_primary, "Intersect Scene (Primary) (HWRT)",
            PickShader(internal_shaders_output_intersect_scene_indirect_hwrt_bindless_primary_comp_spv,
                       internal_shaders_output_intersect_scene_indirect_hwrt_atlas_primary_comp_spv),
            eShaderType::Comp, false);
        shaders_to_init.emplace_back(sh_.intersect_scene_indirect, "Intersect Scene (Secondary) (HWRT)",
                                     PickShader(internal_shaders_output_intersect_scene_indirect_hwrt_bindless_comp_spv,
                                                internal_shaders_output_intersect_scene_indirect_hwrt_atlas_comp_spv),
                                     eShaderType::Comp, false);
        shaders_to_init.emplace_back(sh_.intersect_scene_shadow, "Intersect Scene (Shadow) (HWRT)",
                                     PickShader(internal_shaders_output_intersect_scene_shadow_hwrt_bindless_comp_spv,
                                                internal_shaders_output_intersect_scene_shadow_hwrt_atlas_comp_spv),
                                     eShaderType::Comp, false);
        shaders_to_init.emplace_back(sh_.intersect_scene_indirect_rgen, "Intersect Scene Indirect RGEN",
                                     internal_shaders_output_intersect_scene_indirect_rgen_spv, eShaderType::RayGen,
                                     false);
        shaders_to_init.emplace_back(
            sh_.intersect_scene_indirect_rgen_primary, "Intersect Scene Indirect RGEN (Primary)",
            internal_shaders_output_intersect_scene_indirect_primary_rgen_spv, eShaderType::RayGen, false);
        shaders_to_init.emplace_back(sh_.intersect_scene_rchit, "Intersect Scene RCHIT",
                                     internal_shaders_output_intersect_scene_rchit_spv, eShaderType::ClosestHit, false);
        shaders_to_init.emplace_back(sh_.intersect_scene_rmiss, "Intersect Scene RMISS",
                                     internal_shaders_output_intersect_scene_rmiss_spv, eShaderType::Miss, false);
        shaders_to_init.emplace_back(sh_.debug_rt, "Debug RT", internal_shaders_output_debug_rt_comp_spv,
                                     eShaderType::Comp, false);
    } else {
        shaders_to_init.emplace_back(
            sh_.intersect_scene_primary, "Intersect Scene (Primary) (SWRT)",
            PickShader(internal_shaders_output_intersect_scene_indirect_swrt_bindless_subgroup_primary_comp_spv,
                       internal_shaders_output_intersect_scene_indirect_swrt_atlas_subgroup_primary_comp_spv),
            eShaderType::Comp, false);
        shaders_to_init.emplace_back(
            sh_.intersect_scene_indirect, "Intersect Scene (Secondary) (SWRT)",
            PickShader(internal_shaders_output_intersect_scene_indirect_swrt_bindless_subgroup_comp_spv,
                       internal_shaders_output_intersect_scene_indirect_swrt_atlas_subgroup_comp_spv),
            eShaderType::Comp, false);
        shaders_to_init.emplace_back(
            sh_.intersect_scene_shadow, "Intersect Scene (Shadow) (SWRT)",
            PickShader(internal_shaders_output_intersect_scene_shadow_swrt_bindless_subgroup_comp_spv,
                       internal_shaders_output_intersect_scene_shadow_swrt_atlas_subgroup_comp_spv),
            eShaderType::Comp, false);
    }
    if (ctx_->int64_atomics_supported()) {
        shaders_to_init.emplace_back(sh_.spatial_cache_update, "Spatial Cache Update",
                                     internal_shaders_output_spatial_cache_update_comp_spv, eShaderType::Comp, false);
        shaders_to_init.emplace_back(sh_.spatial_cache_update_perm, "Spatial Cache Update (Perm)",
                                     internal_shaders_output_spatial_cache_update_perm_comp_spv, eShaderType::Comp,
                                     false);
    } else {
        shaders_to_init.emplace_back(sh_.spatial_cache_update, "Spatial Cache Update (Compat)",
                                     internal_shaders_output_spatial_cache_update_compat_comp_spv, eShaderType::Comp,
                                     false);
        shaders_to_init.emplace_back(sh_.spatial_cache_update_perm, "Spatial Cache Update (Perm Compat)",
                                     internal_shaders_output_spatial_cache_update_perm_compat_comp_spv,
                                     eShaderType::Comp, false);
    }
    parallel_for(0, int(shaders_to_init.size()), [&](const int i) {
        std::get<4>(shaders_to_init[i]) =
            std::get<0>(shaders_to_init[i])
                .Init(std::get<1>(shaders_to_init[i]), ctx_.get(), Inflate(std::get<2>(shaders_to_init[i])),
                      std::get<3>(shaders_to_init[i]), log);
    });

    bool result = true;
    for (const auto &sh : shaders_to_init) {
        result &= std::get<4>(sh);
    }

    prog_.prim_rays_gen_simple = Program{"Primary Raygen Simple", ctx_.get(), &sh_.prim_rays_gen_simple, log};
    prog_.prim_rays_gen_adaptive = Program{"Primary Raygen Adaptive", ctx_.get(), &sh_.prim_rays_gen_adaptive, log};
    prog_.intersect_scene_primary = Program{"Intersect Scene (Primary)", ctx_.get(), &sh_.intersect_scene_primary, log};
    prog_.intersect_scene_indirect =
        Program{"Intersect Scene (Secondary)", ctx_.get(), &sh_.intersect_scene_indirect, log};
    prog_.intersect_area_lights = Program{"Intersect Area Lights", ctx_.get(), &sh_.intersect_area_lights, log};
    for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
        if (b == BUCKET_MIX || b == BUCKET_SKY_DEFERRED || b == BUCKET_VOID) {
            continue;
        }
        prog_.shade_secondary_bucket[b] =
            Program{bucket_names_plain[b], ctx_.get(), &sh_.shade_secondary_bucket[b], log};
        prog_.shade_secondary_cache_query_bucket[b] =
            Program{bucket_names_query[b], ctx_.get(), &sh_.shade_secondary_cache_query_bucket[b], log};
    }
    for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
        if (b == BUCKET_MIX) {
            continue;
        }
        prog_.shade_primary_bucket[b] =
            Program{bucket_names_plain_primary[b], ctx_.get(), &sh_.shade_primary_bucket[b], log};
        prog_.shade_primary_cache_query_bucket[b] =
            Program{bucket_names_query_primary[b], ctx_.get(), &sh_.shade_primary_cache_query_bucket[b], log};
    }
    for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
        if (b == BUCKET_MIX || b == BUCKET_SKY_DEFERRED) {
            continue;
        }
        prog_.shade_secondary_cache_update_bucket[b] =
            Program{bucket_names_update[b], ctx_.get(), &sh_.shade_secondary_cache_update_bucket[b], log};
        prog_.shade_primary_cache_update_bucket[b] =
            Program{bucket_names_update_primary[b], ctx_.get(), &sh_.shade_primary_cache_update_bucket[b], log};
    }
    prog_.shade_sky = Program{"Shade Sky", ctx_.get(), &sh_.shade_sky, log};
    prog_.shade_sky_primary = Program{"Shade Sky (Primary)", ctx_.get(), &sh_.shade_sky_primary, log};
    prog_.intersect_scene_shadow = Program{"Intersect Scene (Shadow)", ctx_.get(), &sh_.intersect_scene_shadow, log};
    prog_.prepare_indir_args = Program{"Prepare Indir Args", ctx_.get(), &sh_.prepare_indir_args, log};
    prog_.mix_incremental = Program{"Mix Incremental", ctx_.get(), &sh_.mix_incremental, log};
    prog_.postprocess = Program{"Postprocess", ctx_.get(), &sh_.postprocess, log};
    prog_.filter_variance = Program{"Filter Variance", ctx_.get(), &sh_.filter_variance, log};
    prog_.nlm_filter = Program{"NLM Filter", ctx_.get(), &sh_.nlm_filter, log};
    prog_.debug_rt = Program{"Debug RT", ctx_.get(), &sh_.debug_rt, log};
    prog_.sort_local = Program{"Sort Local", ctx_.get(), &sh_.sort_local, log};
    prog_.bucket_key_primary = Program{"Bucket Key (Primary)", ctx_.get(), &sh_.bucket_key_primary, log};
    prog_.bucket_key_secondary = Program{"Bucket Key (Secondary)", ctx_.get(), &sh_.bucket_key_secondary, log};
    prog_.bucket_key_primary_update =
        Program{"Bucket Key (Primary) (Cache Update)", ctx_.get(), &sh_.bucket_key_primary_update, log};
    prog_.bucket_key_secondary_update =
        Program{"Bucket Key (Secondary) (Cache Update)", ctx_.get(), &sh_.bucket_key_secondary_update, log};
    prog_.bucket_scan = Program{"Bucket Scan", ctx_.get(), &sh_.bucket_scan, log};
    prog_.bucket_scatter = Program{"Bucket Scatter", ctx_.get(), &sh_.bucket_scatter, log};
    prog_.intersect_scene_indirect_rtpipe = Program{"Intersect Scene Indirect",
                                                    ctx_.get(),
                                                    &sh_.intersect_scene_indirect_rgen,
                                                    &sh_.intersect_scene_rchit,
                                                    nullptr,
                                                    &sh_.intersect_scene_rmiss,
                                                    nullptr,
                                                    log};
    prog_.intersect_scene_indirect_rtpipe_primary = Program{"Intersect Scene Indirect (Primary)",
                                                            ctx_.get(),
                                                            &sh_.intersect_scene_indirect_rgen_primary,
                                                            &sh_.intersect_scene_rchit,
                                                            nullptr,
                                                            &sh_.intersect_scene_rmiss,
                                                            nullptr,
                                                            log};
    prog_.spatial_cache_update = Program{"Spatial Cache Update", ctx_.get(), &sh_.spatial_cache_update, log};
    prog_.spatial_cache_update_perm =
        Program{"Spatial Cache Update (Perm)", ctx_.get(), &sh_.spatial_cache_update_perm, log};
    prog_.spatial_cache_resolve = Program{"Spatial Cache Resolve", ctx_.get(), &sh_.spatial_cache_resolve, log};

    SmallVector<std::tuple<Pipeline &, Program &, int, bool>, 32> pipelines_to_init = {
        {pi_.prim_rays_gen_simple, prog_.prim_rays_gen_simple, -1, false},
        {pi_.prim_rays_gen_adaptive, prog_.prim_rays_gen_adaptive, -1, false},
        {pi_.intersect_scene_primary, prog_.intersect_scene_primary, -1, false},
        {pi_.intersect_scene_indirect, prog_.intersect_scene_indirect, -1, false},
        {pi_.intersect_area_lights, prog_.intersect_area_lights, -1, false},
        {pi_.shade_sky, prog_.shade_sky, -1, false},
        {pi_.shade_sky_primary, prog_.shade_sky_primary, -1, false},
        {pi_.intersect_scene_shadow, prog_.intersect_scene_shadow, -1, false},
        {pi_.prepare_indir_args, prog_.prepare_indir_args, -1, false},
        {pi_.mix_incremental, prog_.mix_incremental, -1, false},
        {pi_.postprocess, prog_.postprocess, -1, false},
        {pi_.filter_variance, prog_.filter_variance, -1, false},
        {pi_.nlm_filter, prog_.nlm_filter, -1, false},
    };
    if (use_hwrt_) {
        if (ENABLE_RT_PIPELINE) {
            pipelines_to_init.emplace_back(pi_.intersect_scene_indirect_rtpipe, prog_.intersect_scene_indirect_rtpipe,
                                           -1, false);
            pipelines_to_init.emplace_back(pi_.intersect_scene_indirect_rtpipe_primary,
                                           prog_.intersect_scene_indirect_rtpipe_primary, -1, false);
        }
        pipelines_to_init.emplace_back(pi_.debug_rt, prog_.debug_rt, -1, false);
    }
    pipelines_to_init.emplace_back(pi_.sort_local, prog_.sort_local, -1, false);
    pipelines_to_init.emplace_back(pi_.bucket_key_primary, prog_.bucket_key_primary, -1, false);
    pipelines_to_init.emplace_back(pi_.bucket_key_secondary, prog_.bucket_key_secondary, -1, false);
    pipelines_to_init.emplace_back(pi_.bucket_scan, prog_.bucket_scan, -1, false);
    pipelines_to_init.emplace_back(pi_.bucket_scatter, prog_.bucket_scatter, -1, false);
    for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
        if (b == BUCKET_MIX || b == BUCKET_SKY_DEFERRED || b == BUCKET_VOID) {
            continue;
        }
        pipelines_to_init.emplace_back(pi_.shade_secondary_bucket[b], prog_.shade_secondary_bucket[b], -1, false);
    }
    for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
        if (b == BUCKET_MIX) {
            continue;
        }
        pipelines_to_init.emplace_back(pi_.shade_primary_bucket[b], prog_.shade_primary_bucket[b], -1, false);
    }
    if (use_spatial_cache_) {

        for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
            if (b == BUCKET_MIX || b == BUCKET_SKY_DEFERRED || b == BUCKET_VOID) {
                continue;
            }
            pipelines_to_init.emplace_back(pi_.shade_secondary_cache_query_bucket[b],
                                           prog_.shade_secondary_cache_query_bucket[b], -1, false);
        }
        for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
            if (b == BUCKET_MIX) {
                continue;
            }
            pipelines_to_init.emplace_back(pi_.shade_primary_cache_query_bucket[b],
                                           prog_.shade_primary_cache_query_bucket[b], -1, false);
        }
        pipelines_to_init.emplace_back(pi_.bucket_key_primary_update, prog_.bucket_key_primary_update, -1, false);
        pipelines_to_init.emplace_back(pi_.bucket_key_secondary_update, prog_.bucket_key_secondary_update, -1, false);
        for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
            if (b == BUCKET_MIX || b == BUCKET_SKY_DEFERRED) {
                continue;
            }
            pipelines_to_init.emplace_back(pi_.shade_secondary_cache_update_bucket[b],
                                           prog_.shade_secondary_cache_update_bucket[b], -1, false);
            pipelines_to_init.emplace_back(pi_.shade_primary_cache_update_bucket[b],
                                           prog_.shade_primary_cache_update_bucket[b], -1, false);
        }

        pipelines_to_init.emplace_back(pi_.spatial_cache_update, prog_.spatial_cache_update, -1, false);
        pipelines_to_init.emplace_back(pi_.spatial_cache_update_perm, prog_.spatial_cache_update_perm, -1, false);
        pipelines_to_init.emplace_back(pi_.spatial_cache_resolve, prog_.spatial_cache_resolve, -1, false);
    }
    parallel_for(0, int(pipelines_to_init.size()), [&](const int i) {
        std::get<3>(pipelines_to_init[i]) =
            std::get<0>(pipelines_to_init[i])
                .Init(ctx_.get(), &std::get<1>(pipelines_to_init[i]), log, std::get<2>(pipelines_to_init[i]));
    });

    // Release shader modules
    sh_ = {};

    for (const auto &pi : pipelines_to_init) {
        result &= std::get<3>(pi);
    }

    return result;
}

#pragma warning(pop)

Ray::RendererBase *Ray::Vk::CreateRenderer(const settings_t &s, ILog *log,
                                           const std::function<void(int, int, ParallelForFunction &&)> &parallel_for) {
    return new Vk::Renderer(s, log, parallel_for);
}
