# Ray shader stats (gfx1201)

Generated 2026-12-13 14:19 by `Ray/scripts/rga_shader_stats.py`, RGA 2.15.0.30, source: `internal/shaders/output/*.spv` (offline SPIR-V mode, release builds only).

| # | Shader | SPV, B | ISA, B | VGPRs | SGPRs | VGPR spills | SGPR spills | Scratch, B/thread | LDS, B | Max waves/SIMD | Occ. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `shade_primary_atlas_cache_query_bucket6.comp.spv` | 180,932 | 73,076 | 135 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 2 | `shade_secondary_atlas_cache_query_bucket6.comp.spv` | 181,248 | 73,044 | 134 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 3 | `shade_secondary_bindless_cache_query_bucket6.comp.spv` | 176,740 | 71,884 | 134 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 4 | `shade_primary_bindless_cache_query_bucket6.comp.spv` | 176,424 | 71,776 | 135 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 5 | `bake_sky.comp.spv` | 53,600 | 70,872 | 91 | 106 | 0 | 0 | 528 | 0 | 5 | 31% |
| 6 | `shade_secondary_atlas_bucket6.comp.spv` | 174,460 | 70,296 | 133 | 105 | 0 | 0 | 0 | 0 | 3 | 18% |
| 7 | `shade_primary_atlas_bucket6.comp.spv` | 174,144 | 70,288 | 134 | 105 | 0 | 0 | 0 | 0 | 3 | 18% |
| 8 | `shade_primary_atlas_cache_update_bucket6.comp.spv` | 172,804 | 70,124 | 131 | 105 | 0 | 0 | 0 | 0 | 3 | 18% |
| 9 | `shade_secondary_atlas_cache_update_bucket6.comp.spv` | 173,024 | 70,120 | 131 | 105 | 0 | 0 | 0 | 0 | 3 | 18% |
| 10 | `shade_primary_bindless_bucket6.comp.spv` | 169,636 | 69,048 | 134 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 11 | `shade_secondary_bindless_bucket6.comp.spv` | 169,952 | 68,984 | 133 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 12 | `shade_secondary_bindless_cache_update_bucket6.comp.spv` | 168,516 | 68,888 | 131 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 13 | `shade_primary_bindless_cache_update_bucket6.comp.spv` | 168,296 | 68,876 | 131 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 14 | `shade_primary_atlas_cache_query_bucket0.comp.spv` | 125,352 | 48,124 | 115 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 15 | `shade_secondary_atlas_cache_query_bucket0.comp.spv` | 125,640 | 48,112 | 111 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 16 | `shade_primary_atlas_cache_query_bucket1.comp.spv` | 133,896 | 47,860 | 116 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 17 | `shade_secondary_atlas_cache_query_bucket1.comp.spv` | 134,184 | 47,856 | 115 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 18 | `shade_primary_bindless_cache_query_bucket0.comp.spv` | 120,860 | 47,244 | 115 | 105 | 0 | 0 | 0 | 0 | 4 | 25% |
| 19 | `shade_secondary_bindless_cache_query_bucket0.comp.spv` | 121,148 | 47,156 | 111 | 105 | 0 | 0 | 0 | 0 | 4 | 25% |
| 20 | `shade_primary_bindless_cache_query_bucket1.comp.spv` | 129,404 | 47,048 | 116 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 21 | `shade_secondary_bindless_cache_query_bucket1.comp.spv` | 129,692 | 47,040 | 115 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 22 | `shade_primary_atlas_cache_query_bucket2.comp.spv` | 135,648 | 45,948 | 117 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 23 | `shade_secondary_atlas_cache_query_bucket2.comp.spv` | 135,964 | 45,844 | 116 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 24 | `shade_primary_atlas_bucket0.comp.spv` | 118,564 | 45,576 | 103 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 25 | `shade_secondary_atlas_bucket0.comp.spv` | 118,852 | 45,548 | 103 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 26 | `shade_primary_atlas_cache_update_bucket0.comp.spv` | 117,232 | 45,444 | 103 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 27 | `shade_secondary_atlas_cache_update_bucket0.comp.spv` | 117,452 | 45,432 | 103 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 28 | `shade_primary_atlas_bucket1.comp.spv` | 127,108 | 45,344 | 104 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 29 | `shade_secondary_atlas_bucket1.comp.spv` | 127,396 | 45,288 | 104 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 30 | `shade_primary_bindless_cache_query_bucket2.comp.spv` | 131,156 | 45,116 | 117 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 31 | `shade_primary_atlas_cache_update_bucket1.comp.spv` | 125,740 | 45,068 | 105 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 32 | `shade_secondary_atlas_cache_update_bucket1.comp.spv` | 125,960 | 45,068 | 105 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 33 | `shade_secondary_bindless_cache_query_bucket2.comp.spv` | 131,472 | 44,984 | 116 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 34 | `shade_primary_bindless_bucket0.comp.spv` | 114,072 | 44,792 | 103 | 99 | 0 | 0 | 0 | 0 | 4 | 25% |
| 35 | `shade_secondary_bindless_bucket0.comp.spv` | 114,360 | 44,764 | 103 | 99 | 0 | 0 | 0 | 0 | 4 | 25% |
| 36 | `shade_secondary_bindless_cache_update_bucket0.comp.spv` | 112,960 | 44,668 | 103 | 99 | 0 | 0 | 0 | 0 | 4 | 25% |
| 37 | `shade_primary_bindless_cache_update_bucket0.comp.spv` | 112,740 | 44,636 | 103 | 99 | 0 | 0 | 0 | 0 | 4 | 25% |
| 38 | `shade_primary_bindless_bucket1.comp.spv` | 122,616 | 44,592 | 104 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 39 | `shade_secondary_bindless_bucket1.comp.spv` | 122,904 | 44,556 | 104 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 40 | `shade_secondary_bindless_cache_update_bucket1.comp.spv` | 121,468 | 44,320 | 105 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 41 | `shade_primary_bindless_cache_update_bucket1.comp.spv` | 121,248 | 44,304 | 105 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 42 | `shade_primary_atlas_bucket2.comp.spv` | 128,860 | 43,500 | 110 | 100 | 0 | 0 | 0 | 0 | 4 | 25% |
| 43 | `shade_secondary_atlas_bucket2.comp.spv` | 129,176 | 43,380 | 110 | 100 | 0 | 0 | 0 | 0 | 4 | 25% |
| 44 | `shade_secondary_atlas_cache_update_bucket2.comp.spv` | 127,740 | 43,360 | 107 | 100 | 0 | 0 | 0 | 0 | 4 | 25% |
| 45 | `shade_primary_atlas_cache_update_bucket2.comp.spv` | 127,520 | 43,344 | 107 | 100 | 0 | 0 | 0 | 0 | 4 | 25% |
| 46 | `shade_primary_bindless_bucket2.comp.spv` | 124,368 | 42,660 | 110 | 100 | 0 | 0 | 0 | 0 | 4 | 25% |
| 47 | `shade_secondary_bindless_bucket2.comp.spv` | 124,684 | 42,576 | 110 | 102 | 0 | 0 | 0 | 0 | 4 | 25% |
| 48 | `shade_secondary_bindless_cache_update_bucket2.comp.spv` | 123,248 | 42,532 | 107 | 102 | 0 | 0 | 0 | 0 | 4 | 25% |
| 49 | `shade_primary_bindless_cache_update_bucket2.comp.spv` | 123,028 | 42,512 | 107 | 100 | 0 | 0 | 0 | 0 | 4 | 25% |
| 50 | `shade_secondary_atlas_cache_query_bucket5.comp.spv` | 114,880 | 27,364 | 78 | 101 | 0 | 0 | 0 | 0 | 6 | 37% |
| 51 | `shade_primary_atlas_cache_query_bucket5.comp.spv` | 114,592 | 27,324 | 79 | 101 | 0 | 0 | 0 | 0 | 6 | 37% |
| 52 | `shade_secondary_bindless_cache_query_bucket5.comp.spv` | 110,388 | 27,116 | 78 | 99 | 0 | 0 | 0 | 0 | 6 | 37% |
| 53 | `shade_primary_bindless_cache_query_bucket5.comp.spv` | 110,100 | 27,084 | 79 | 99 | 0 | 0 | 0 | 0 | 6 | 37% |
| 54 | `shade_secondary_atlas_bucket5.comp.spv` | 108,092 | 25,140 | 77 | 70 | 0 | 0 | 0 | 0 | 6 | 37% |
| 55 | `shade_primary_atlas_bucket5.comp.spv` | 107,804 | 25,040 | 77 | 70 | 0 | 0 | 0 | 0 | 6 | 37% |
| 56 | `shade_secondary_bindless_bucket5.comp.spv` | 103,600 | 24,916 | 77 | 74 | 0 | 0 | 0 | 0 | 6 | 37% |
| 57 | `shade_primary_bindless_bucket5.comp.spv` | 103,312 | 24,832 | 77 | 74 | 0 | 0 | 0 | 0 | 6 | 37% |
| 58 | `shade_secondary_atlas_cache_update_bucket5.comp.spv` | 105,232 | 24,044 | 67 | 64 | 0 | 0 | 0 | 0 | 7 | 43% |
| 59 | `shade_secondary_bindless_cache_update_bucket5.comp.spv` | 100,740 | 24,028 | 67 | 70 | 0 | 0 | 0 | 0 | 7 | 43% |
| 60 | `shade_primary_atlas_cache_update_bucket5.comp.spv` | 105,012 | 24,016 | 67 | 64 | 0 | 0 | 0 | 0 | 7 | 43% |
| 61 | `shade_primary_bindless_cache_update_bucket5.comp.spv` | 100,520 | 24,004 | 67 | 66 | 0 | 0 | 0 | 0 | 7 | 43% |
| 62 | `intersect_scene_shadow_swrt_atlas_subgroup.comp.spv` | 56,824 | 20,076 | 88 | 102 | 0 | 0 | 464 | 4,096 | 5 | 31% |
| 63 | `intersect_scene_shadow_swrt_bindless_subgroup.comp.spv` | 54,464 | 20,048 | 87 | 102 | 0 | 0 | 464 | 4,096 | 5 | 31% |
| 64 | `shade_sky_primary.comp.spv` | 49,588 | 17,856 | 88 | 106 | 0 | 0 | 0 | 0 | 5 | 31% |
| 65 | `shade_sky.comp.spv` | 49,792 | 17,856 | 88 | 106 | 0 | 0 | 0 | 0 | 5 | 31% |
| 66 | `shade_secondary_atlas_bucket3.comp.spv` | 67,584 | 15,648 | 110 | 70 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 67 | `shade_secondary_atlas_cache_query_bucket3.comp.spv` | 67,920 | 15,648 | 110 | 70 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 68 | `shade_secondary_bindless_bucket3.comp.spv` | 65,056 | 15,296 | 110 | 70 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 69 | `shade_secondary_bindless_cache_query_bucket3.comp.spv` | 65,392 | 15,296 | 110 | 70 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 70 | `intersect_scene_indirect_swrt_atlas_subgroup.comp.spv` | 43,292 | 14,952 | 80 | 102 | 0 | 0 | 224 | 3,072 | 6 | 37% |
| 71 | `intersect_scene_indirect_swrt_atlas_subgroup_primary.comp.spv` | 43,072 | 14,936 | 80 | 102 | 0 | 0 | 224 | 3,072 | 6 | 37% |
| 72 | `intersect_scene_indirect_swrt_bindless_subgroup.comp.spv` | 40,964 | 14,864 | 80 | 98 | 0 | 0 | 224 | 3,072 | 6 | 37% |
| 73 | `intersect_scene_indirect_swrt_bindless_subgroup_primary.comp.spv` | 40,744 | 14,848 | 80 | 98 | 0 | 0 | 224 | 3,072 | 6 | 37% |
| 74 | `shade_secondary_atlas_cache_update_bucket3.comp.spv` | 64,728 | 13,568 | 103 | 62 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 75 | `shade_secondary_bindless_cache_update_bucket3.comp.spv` | 62,200 | 13,280 | 103 | 70 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 76 | `convolution_concat_64_9_64_coop_16x16x16_CF16.comp.spv` | 21,196 | 12,200 | 95 | 66 | 0 | 0 | 144 | 2,560 | 5 | 31% |
| 77 | `convolution_Img_9_32_coop_16x16x16_CF16.comp.spv` | 20,592 | 11,108 | 95 | 58 | 0 | 0 | 144 | 2,560 | 5 | 31% |
| 78 | `intersect_area_lights.comp.spv` | 31,112 | 10,868 | 82 | 46 | 0 | 0 | 464 | 4,096 | 5 | 31% |
| 79 | `intersect_scene_shadow_hwrt_atlas.comp.spv` | 36,840 | 10,320 | 85 | 74 | 0 | 0 | 464 | 8,192 | 5 | 31% |
| 80 | `intersect_scene_shadow_hwrt_bindless.comp.spv` | 35,036 | 10,212 | 85 | 74 | 0 | 0 | 464 | 8,192 | 5 | 31% |
| 81 | `convolution_concat_96_32_64_coop_16x16x16_CF16.comp.spv` | 16,904 | 8,404 | 100 | 49 | 0 | 0 | 144 | 2,560 | 4 | 25% |
| 82 | `convolution_32_3_img_coop_16x16x16_CF16.comp.spv` | 14,916 | 6,612 | 84 | 30 | 0 | 0 | 0 | 3,072 | 5 | 31% |
| 83 | `spatial_cache_update_perm_compat.comp.spv` | 16,956 | 6,544 | 33 | 58 | 0 | 0 | 0 | 0 | 12 | 75% |
| 84 | `spatial_cache_update_compat.comp.spv` | 16,736 | 6,512 | 33 | 58 | 0 | 0 | 0 | 0 | 12 | 75% |
| 85 | `convolution_64_80_Downsample_coop_16x16x16_CF16.comp.spv` | 12,952 | 6,372 | 86 | 42 | 0 | 0 | 0 | 2,560 | 5 | 31% |
| 86 | `convolution_32_48_Downsample_coop_16x16x16_CF16.comp.spv` | 12,936 | 6,348 | 86 | 42 | 0 | 0 | 0 | 2,560 | 5 | 31% |
| 87 | `shade_primary_atlas_bucket8.comp.spv` | 37,560 | 6,316 | 48 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 88 | `shade_primary_atlas_cache_query_bucket8.comp.spv` | 37,904 | 6,316 | 48 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 89 | `convolution_32_32_Downsample_coop_16x16x16_CF16.comp.spv` | 12,920 | 6,308 | 86 | 42 | 0 | 0 | 0 | 2,560 | 5 | 31% |
| 90 | `convolution_48_64_Downsample_coop_16x16x16_CF16.comp.spv` | 12,952 | 6,292 | 86 | 42 | 0 | 0 | 0 | 2,560 | 5 | 31% |
| 91 | `shade_secondary_atlas_bucket8.comp.spv` | 37,848 | 6,284 | 48 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 92 | `shade_secondary_atlas_cache_query_bucket8.comp.spv` | 38,192 | 6,284 | 48 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 93 | `shade_secondary_atlas_cache_update_bucket8.comp.spv` | 36,844 | 6,268 | 45 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 94 | `spatial_cache_update.comp.spv` | 15,224 | 6,268 | 33 | 54 | 0 | 0 | 0 | 0 | 12 | 75% |
| 95 | `spatial_cache_update_perm.comp.spv` | 15,444 | 6,252 | 33 | 54 | 0 | 0 | 0 | 0 | 12 | 75% |
| 96 | `shade_primary_atlas_cache_update_bucket8.comp.spv` | 36,624 | 6,236 | 45 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 97 | `convolution_concat_112_48_96_coop_16x16x16_CF16.comp.spv` | 16,936 | 6,220 | 97 | 49 | 0 | 0 | 144 | 2,560 | 4 | 25% |
| 98 | `convolution_concat_96_64_112_coop_16x16x16_CF16.comp.spv` | 16,936 | 6,200 | 96 | 49 | 0 | 0 | 144 | 2,560 | 5 | 31% |
| 99 | `shade_secondary_bindless_bucket8.comp.spv` | 36,032 | 6,184 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 100 | `shade_secondary_bindless_cache_query_bucket8.comp.spv` | 36,376 | 6,184 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 101 | `shade_secondary_bindless_cache_update_bucket8.comp.spv` | 35,028 | 6,180 | 45 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 102 | `shade_primary_bindless_bucket8.comp.spv` | 35,744 | 6,164 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 103 | `shade_primary_bindless_cache_query_bucket8.comp.spv` | 36,088 | 6,164 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 104 | `shade_primary_bindless_cache_update_bucket8.comp.spv` | 34,808 | 6,148 | 45 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 105 | `nlm_filter.comp.spv` | 14,348 | 5,996 | 141 | 66 | 0 | 0 | 0 | 6,144 | 3 | 18% |
| 106 | `convolution_32_3_img_fp16.comp.spv` | 12,456 | 5,036 | 37 | 34 | 0 | 0 | 0 | 0 | 12 | 75% |
| 107 | `convolution_64_64_coop_16x16x16_CF16.comp.spv` | 12,620 | 4,888 | 67 | 38 | 0 | 0 | 144 | 2,560 | 7 | 43% |
| 108 | `convolution_64_32_coop_16x16x16_CF16.comp.spv` | 12,636 | 4,856 | 67 | 38 | 0 | 0 | 144 | 2,560 | 7 | 43% |
| 109 | `convolution_112_112_coop_16x16x16_CF16.comp.spv` | 12,620 | 4,844 | 67 | 38 | 0 | 0 | 144 | 2,560 | 7 | 43% |
| 110 | `convolution_80_96_coop_16x16x16_CF16.comp.spv` | 12,652 | 4,844 | 67 | 38 | 0 | 0 | 144 | 2,560 | 7 | 43% |
| 111 | `convolution_96_96_coop_16x16x16_CF16.comp.spv` | 12,620 | 4,844 | 67 | 38 | 0 | 0 | 144 | 2,560 | 7 | 43% |
| 112 | `convolution_32_3_img_fp32.comp.spv` | 12,300 | 4,824 | 37 | 34 | 0 | 0 | 0 | 0 | 12 | 75% |
| 113 | `convolution_concat_64_9_64_fp16.comp.spv` | 16,956 | 4,800 | 44 | 50 | 0 | 0 | 0 | 0 | 10 | 62% |
| 114 | `convolution_concat_64_9_64_fp32.comp.spv` | 16,704 | 4,764 | 45 | 50 | 0 | 0 | 0 | 0 | 10 | 62% |
| 115 | `intersect_scene_indirect_hwrt_atlas.comp.spv` | 22,940 | 4,476 | 54 | 74 | 0 | 0 | 0 | 4,096 | 9 | 56% |
| 116 | `intersect_scene_indirect_hwrt_atlas_primary.comp.spv` | 22,716 | 4,456 | 54 | 74 | 0 | 0 | 0 | 4,096 | 9 | 56% |
| 117 | `shade_primary_atlas_bucket3.comp.spv` | 43,168 | 4,404 | 47 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 118 | `shade_primary_atlas_cache_query_bucket3.comp.spv` | 43,520 | 4,404 | 47 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 119 | `intersect_scene_indirect_hwrt_bindless.comp.spv` | 21,136 | 4,376 | 54 | 70 | 0 | 0 | 0 | 4,096 | 9 | 56% |
| 120 | `intersect_scene_indirect_hwrt_bindless_primary.comp.spv` | 20,912 | 4,360 | 54 | 70 | 0 | 0 | 0 | 4,096 | 9 | 56% |
| 121 | `shade_primary_bindless_bucket3.comp.spv` | 40,608 | 4,080 | 47 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 122 | `shade_primary_bindless_cache_query_bucket3.comp.spv` | 40,960 | 4,080 | 47 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 123 | `sort_local.comp.spv` | 16,344 | 4,032 | 14 | 27 | 0 | 0 | 0 | 17,920 | 16 | 100% |
| 124 | `convolution_Img_9_32_fp16.comp.spv` | 13,628 | 3,984 | 44 | 48 | 0 | 0 | 0 | 0 | 10 | 62% |
| 125 | `convolution_Img_9_32_fp32.comp.spv` | 13,376 | 3,956 | 45 | 48 | 0 | 0 | 0 | 0 | 10 | 62% |
| 126 | `debug_rt.comp.spv` | 16,716 | 3,496 | 44 | 28 | 0 | 0 | 0 | 20,480 | 10 | 62% |
| 127 | `bucket_key_secondary.comp.spv` | 24,832 | 3,312 | 47 | 78 | 0 | 0 | 0 | 0 | 10 | 62% |
| 128 | `bucket_key_primary.comp.spv` | 24,628 | 3,288 | 46 | 78 | 0 | 0 | 0 | 0 | 10 | 62% |
| 129 | `bucket_key_secondary_bindless.comp.spv` | 22,472 | 3,260 | 50 | 76 | 0 | 0 | 0 | 0 | 9 | 56% |
| 130 | `bucket_key_primary_bindless.comp.spv` | 22,268 | 3,240 | 49 | 76 | 0 | 0 | 0 | 0 | 9 | 56% |
| 131 | `primary_ray_gen_adaptive.comp.spv` | 15,220 | 3,212 | 25 | 38 | 0 | 0 | 0 | 0 | 16 | 100% |
| 132 | `primary_ray_gen_simple.comp.spv` | 15,088 | 3,172 | 26 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 133 | `bucket_key_secondary_update.comp.spv` | 24,524 | 3,144 | 46 | 70 | 0 | 0 | 0 | 0 | 10 | 62% |
| 134 | `bucket_key_primary_update.comp.spv` | 24,320 | 3,136 | 46 | 68 | 0 | 0 | 0 | 0 | 10 | 62% |
| 135 | `bucket_key_secondary_update_bindless.comp.spv` | 22,164 | 3,100 | 49 | 70 | 0 | 0 | 0 | 0 | 9 | 56% |
| 136 | `bucket_key_primary_update_bindless.comp.spv` | 21,960 | 3,088 | 49 | 68 | 0 | 0 | 0 | 0 | 9 | 56% |
| 137 | `shade_secondary_atlas_bucket10.comp.spv` | 23,336 | 2,840 | 28 | 42 | 0 | 0 | 0 | 0 | 16 | 100% |
| 138 | `shade_secondary_atlas_cache_query_bucket10.comp.spv` | 23,680 | 2,840 | 28 | 42 | 0 | 0 | 0 | 0 | 16 | 100% |
| 139 | `shade_secondary_atlas_cache_update_bucket10.comp.spv` | 22,332 | 2,836 | 28 | 40 | 0 | 0 | 0 | 0 | 16 | 100% |
| 140 | `shade_secondary_bindless_bucket10.comp.spv` | 21,716 | 2,812 | 29 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 141 | `shade_secondary_bindless_cache_query_bucket10.comp.spv` | 22,060 | 2,812 | 29 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 142 | `shade_secondary_bindless_cache_update_bucket10.comp.spv` | 20,712 | 2,804 | 29 | 34 | 0 | 0 | 0 | 0 | 16 | 100% |
| 143 | `shade_primary_atlas_bucket10.comp.spv` | 22,424 | 2,736 | 26 | 42 | 0 | 0 | 0 | 0 | 16 | 100% |
| 144 | `shade_primary_atlas_cache_query_bucket10.comp.spv` | 22,768 | 2,736 | 26 | 42 | 0 | 0 | 0 | 0 | 16 | 100% |
| 145 | `convolution_concat_96_64_112_fp16.comp.spv` | 13,768 | 2,732 | 46 | 36 | 0 | 0 | 0 | 0 | 10 | 62% |
| 146 | `spatial_cache_resolve.comp.spv` | 11,616 | 2,724 | 18 | 84 | 0 | 0 | 0 | 0 | 16 | 100% |
| 147 | `convolution_concat_112_48_96_fp16.comp.spv` | 13,768 | 2,720 | 45 | 34 | 0 | 0 | 0 | 0 | 10 | 62% |
| 148 | `shade_primary_atlas_cache_update_bucket10.comp.spv` | 21,488 | 2,704 | 26 | 38 | 0 | 0 | 0 | 0 | 16 | 100% |
| 149 | `convolution_concat_112_48_96_fp32.comp.spv` | 13,740 | 2,680 | 45 | 34 | 0 | 0 | 0 | 0 | 10 | 62% |
| 150 | `convolution_concat_96_64_112_fp32.comp.spv` | 13,740 | 2,680 | 46 | 36 | 0 | 0 | 0 | 0 | 10 | 62% |
| 151 | `convolution_concat_96_32_64_fp16.comp.spv` | 13,736 | 2,656 | 46 | 36 | 0 | 0 | 0 | 0 | 10 | 62% |
| 152 | `convolution_concat_96_32_64_fp32.comp.spv` | 13,708 | 2,620 | 46 | 36 | 0 | 0 | 0 | 0 | 10 | 62% |
| 153 | `shade_primary_bindless_bucket10.comp.spv` | 20,624 | 2,596 | 21 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 154 | `shade_primary_bindless_cache_query_bucket10.comp.spv` | 20,968 | 2,596 | 21 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 155 | `shade_primary_bindless_cache_update_bucket10.comp.spv` | 19,688 | 2,556 | 21 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 156 | `shade_primary_atlas_cache_update_bucket3.comp.spv` | 40,380 | 2,348 | 31 | 49 | 0 | 0 | 0 | 0 | 16 | 100% |
| 157 | `bucket_scan.comp.spv` | 6,940 | 2,336 | 24 | 46 | 0 | 0 | 0 | 1,536 | 16 | 100% |
| 158 | `bucket_scatter.comp.spv` | 2,280 | 2,168 | 5 | 17 | 0 | 0 | 0 | 0 | 16 | 100% |
| 159 | `shade_primary_bindless_cache_update_bucket3.comp.spv` | 37,820 | 2,108 | 27 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 160 | `convolution_112_112_fp16.comp.spv` | 10,408 | 2,024 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 161 | `convolution_80_96_fp16.comp.spv` | 10,424 | 2,024 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 162 | `convolution_96_96_fp16.comp.spv` | 10,408 | 2,024 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 163 | `convolution_112_112_fp32.comp.spv` | 10,380 | 1,984 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 164 | `convolution_80_96_fp32.comp.spv` | 10,396 | 1,984 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 165 | `convolution_96_96_fp32.comp.spv` | 10,380 | 1,984 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 166 | `convolution_64_32_fp16.comp.spv` | 10,408 | 1,940 | 46 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 167 | `convolution_64_64_fp16.comp.spv` | 10,408 | 1,940 | 46 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 168 | `convolution_64_32_fp32.comp.spv` | 10,380 | 1,908 | 46 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 169 | `convolution_64_64_fp32.comp.spv` | 10,380 | 1,900 | 46 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 170 | `filter_variance.comp.spv` | 7,808 | 1,864 | 53 | 22 | 0 | 0 | 0 | 3,072 | 9 | 56% |
| 171 | `convolution_64_80_Downsample_fp16.comp.spv` | 10,280 | 1,640 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 172 | `convolution_48_64_Downsample_fp16.comp.spv` | 10,280 | 1,628 | 44 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 173 | `convolution_32_48_Downsample_fp16.comp.spv` | 10,264 | 1,624 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 174 | `convolution_32_32_Downsample_fp16.comp.spv` | 10,248 | 1,600 | 45 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 175 | `convolution_64_80_Downsample_fp32.comp.spv` | 10,252 | 1,564 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 176 | `convolution_48_64_Downsample_fp32.comp.spv` | 10,252 | 1,560 | 44 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 177 | `convolution_32_48_Downsample_fp32.comp.spv` | 10,236 | 1,552 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 178 | `convolution_32_32_Downsample_fp32.comp.spv` | 10,220 | 1,540 | 45 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 179 | `postprocess.comp.spv` | 6,112 | 908 | 16 | 30 | 0 | 0 | 0 | 0 | 16 | 100% |
| 180 | `mix_incremental.comp.spv` | 3,764 | 532 | 12 | 32 | 0 | 0 | 0 | 0 | 16 | 100% |
| 181 | `prepare_indir_args.comp.spv` | 2,212 | 304 | 11 | 8 | 0 | 0 | 0 | 0 | 16 | 100% |
| 182 | `shade_secondary_atlas_cache_update_bucket9.comp.spv` | 14,560 | 300 | 10 | 19 | 0 | 0 | 0 | 0 | 16 | 100% |
| 183 | `shade_secondary_bindless_cache_update_bucket9.comp.spv` | 14,256 | 300 | 10 | 19 | 0 | 0 | 0 | 0 | 16 | 100% |
| 184 | `shade_primary_atlas_cache_update_bucket9.comp.spv` | 14,340 | 268 | 10 | 19 | 0 | 0 | 0 | 0 | 16 | 100% |
| 185 | `shade_primary_bindless_cache_update_bucket9.comp.spv` | 14,036 | 268 | 10 | 19 | 0 | 0 | 0 | 0 | 16 | 100% |
| 186 | `shade_primary_atlas_bucket7.comp.spv` | 15,144 | 256 | 6 | 20 | 0 | 0 | 0 | 0 | 16 | 100% |
| 187 | `shade_primary_atlas_bucket9.comp.spv` | 15,176 | 256 | 6 | 20 | 0 | 0 | 0 | 0 | 16 | 100% |
| 188 | `shade_primary_atlas_cache_query_bucket7.comp.spv` | 15,488 | 256 | 6 | 20 | 0 | 0 | 0 | 0 | 16 | 100% |
| 189 | `shade_primary_atlas_cache_query_bucket9.comp.spv` | 15,520 | 256 | 6 | 20 | 0 | 0 | 0 | 0 | 16 | 100% |
| 190 | `shade_primary_bindless_bucket7.comp.spv` | 14,840 | 256 | 6 | 20 | 0 | 0 | 0 | 0 | 16 | 100% |
| 191 | `shade_primary_bindless_bucket9.comp.spv` | 14,872 | 256 | 6 | 20 | 0 | 0 | 0 | 0 | 16 | 100% |
| 192 | `shade_primary_bindless_cache_query_bucket7.comp.spv` | 15,184 | 256 | 6 | 20 | 0 | 0 | 0 | 0 | 16 | 100% |
| 193 | `shade_primary_bindless_cache_query_bucket9.comp.spv` | 15,216 | 256 | 6 | 20 | 0 | 0 | 0 | 0 | 16 | 100% |

Notes:

- Max waves/SIMD is the VGPR-bound estimate: RDNA caps at 16 wave32/SIMD, VGPRs allocate in units of 8, VGPR file is 16K regs/SIMD. Approximate, LDS and dispatch size ignored.
- Offline-mode numbers come from AMD's standalone compiler (same back end as the driver) and may differ slightly from live-driver ISA.
- `4` RT pipeline stage shaders (.rgen/.rchit/.rmiss) were skipped.
- `15` shaders failed to compile:
  - `convolution_112_112_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_32_32_Downsample_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_32_3_img_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_32_48_Downsample_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_48_64_Downsample_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_64_32_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_64_64_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_64_80_Downsample_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_80_96_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_96_96_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_Img_9_32_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_concat_112_48_96_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_concat_64_9_64_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_concat_96_32_64_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
  - `convolution_concat_96_64_112_coop_8x8x16_CF32.comp.spv`: 2.	Running pass "Lower XDL Tensor operations" on function "lgc.shader.CS.main" Exception Code: 0xC0000005
