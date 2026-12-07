# Ray shader stats (gfx1201)

Generated 2026-12-07 03:04 by `Ray/scripts/rga_shader_stats.py`, RGA 2.15.0.30, source: `internal/shaders/output/*.spv` (offline SPIR-V mode, release builds only).

| # | Shader | SPV, B | ISA, B | VGPRs | SGPRs | VGPR spills | SGPR spills | Scratch, B/thread | LDS, B | Max waves/SIMD | Occ. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `bake_sky.comp.spv` | 53,172 | 73,000 | 91 | 106 | 0 | 0 | 528 | 0 | 5 | 31% |
| 2 | `shade_primary_atlas_cache_query_bucket6.comp.spv` | 178,880 | 72,668 | 138 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 3 | `shade_secondary_atlas_cache_query_bucket6.comp.spv` | 179,196 | 72,652 | 137 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 4 | `shade_secondary_bindless_cache_query_bucket6.comp.spv` | 176,284 | 71,040 | 137 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 5 | `shade_primary_bindless_cache_query_bucket6.comp.spv` | 175,968 | 71,032 | 138 | 106 | 0 | 0 | 0 | 0 | 3 | 18% |
| 6 | `shade_primary_atlas_bucket6.comp.spv` | 172,092 | 70,312 | 137 | 98 | 0 | 0 | 0 | 0 | 3 | 18% |
| 7 | `shade_secondary_atlas_bucket6.comp.spv` | 172,408 | 70,156 | 136 | 98 | 0 | 0 | 0 | 0 | 3 | 18% |
| 8 | `shade_secondary_atlas_cache_update_bucket6.comp.spv` | 170,972 | 70,088 | 134 | 98 | 0 | 0 | 0 | 0 | 3 | 18% |
| 9 | `shade_primary_atlas_cache_update_bucket6.comp.spv` | 170,752 | 70,076 | 134 | 98 | 0 | 0 | 0 | 0 | 3 | 18% |
| 10 | `shade_primary_bindless_bucket6.comp.spv` | 169,180 | 68,620 | 137 | 102 | 0 | 0 | 0 | 0 | 3 | 18% |
| 11 | `shade_secondary_bindless_bucket6.comp.spv` | 169,496 | 68,492 | 136 | 102 | 0 | 0 | 0 | 0 | 3 | 18% |
| 12 | `shade_secondary_bindless_cache_update_bucket6.comp.spv` | 168,060 | 68,388 | 134 | 102 | 0 | 0 | 0 | 0 | 3 | 18% |
| 13 | `shade_primary_bindless_cache_update_bucket6.comp.spv` | 167,840 | 68,372 | 134 | 102 | 0 | 0 | 0 | 0 | 3 | 18% |
| 14 | `shade_secondary_atlas_cache_query_bucket0.comp.spv` | 123,572 | 47,904 | 116 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 15 | `shade_primary_atlas_cache_query_bucket0.comp.spv` | 123,284 | 47,888 | 117 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 16 | `shade_secondary_atlas_cache_query_bucket1.comp.spv` | 132,132 | 47,772 | 118 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 17 | `shade_primary_atlas_cache_query_bucket1.comp.spv` | 131,844 | 47,716 | 119 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 18 | `shade_primary_bindless_cache_query_bucket0.comp.spv` | 120,316 | 47,100 | 118 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 19 | `shade_secondary_bindless_cache_query_bucket0.comp.spv` | 120,604 | 46,944 | 117 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 20 | `shade_primary_bindless_cache_query_bucket1.comp.spv` | 128,876 | 46,768 | 119 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 21 | `shade_secondary_bindless_cache_query_bucket1.comp.spv` | 129,164 | 46,736 | 118 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 22 | `shade_primary_atlas_cache_query_bucket2.comp.spv` | 133,580 | 45,892 | 118 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 23 | `shade_secondary_atlas_cache_query_bucket2.comp.spv` | 133,896 | 45,880 | 120 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 24 | `shade_secondary_atlas_bucket0.comp.spv` | 116,784 | 45,548 | 106 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 25 | `shade_primary_atlas_bucket0.comp.spv` | 116,496 | 45,508 | 106 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 26 | `shade_secondary_atlas_bucket1.comp.spv` | 125,344 | 45,392 | 107 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 27 | `shade_secondary_atlas_cache_update_bucket0.comp.spv` | 115,384 | 45,392 | 106 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 28 | `shade_primary_atlas_cache_update_bucket0.comp.spv` | 115,164 | 45,380 | 106 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 29 | `shade_primary_atlas_bucket1.comp.spv` | 125,056 | 45,372 | 107 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 30 | `shade_secondary_atlas_cache_update_bucket1.comp.spv` | 123,908 | 45,192 | 105 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 31 | `shade_primary_atlas_cache_update_bucket1.comp.spv` | 123,688 | 45,164 | 105 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 32 | `shade_secondary_bindless_cache_query_bucket2.comp.spv` | 130,944 | 44,776 | 120 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 33 | `shade_primary_bindless_cache_query_bucket2.comp.spv` | 130,628 | 44,720 | 118 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 34 | `shade_secondary_bindless_bucket0.comp.spv` | 113,816 | 44,456 | 106 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 35 | `shade_primary_bindless_bucket0.comp.spv` | 113,528 | 44,436 | 106 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 36 | `shade_primary_bindless_cache_update_bucket0.comp.spv` | 112,196 | 44,288 | 106 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 37 | `shade_secondary_bindless_bucket1.comp.spv` | 122,376 | 44,288 | 107 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 38 | `shade_secondary_bindless_cache_update_bucket0.comp.spv` | 112,416 | 44,280 | 106 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 39 | `shade_primary_bindless_bucket1.comp.spv` | 122,088 | 44,264 | 107 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 40 | `shade_secondary_bindless_cache_update_bucket1.comp.spv` | 120,940 | 44,048 | 105 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 41 | `shade_primary_bindless_cache_update_bucket1.comp.spv` | 120,720 | 44,032 | 105 | 106 | 0 | 0 | 0 | 0 | 4 | 25% |
| 42 | `shade_primary_atlas_bucket2.comp.spv` | 126,808 | 43,596 | 117 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 43 | `shade_secondary_atlas_bucket2.comp.spv` | 127,124 | 43,548 | 117 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 44 | `shade_secondary_atlas_cache_update_bucket2.comp.spv` | 125,688 | 43,380 | 114 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 45 | `shade_primary_atlas_cache_update_bucket2.comp.spv` | 125,468 | 43,372 | 114 | 98 | 0 | 0 | 0 | 0 | 4 | 25% |
| 46 | `shade_primary_bindless_bucket2.comp.spv` | 123,856 | 42,520 | 117 | 102 | 0 | 0 | 0 | 0 | 4 | 25% |
| 47 | `shade_secondary_bindless_bucket2.comp.spv` | 124,172 | 42,444 | 117 | 102 | 0 | 0 | 0 | 0 | 4 | 25% |
| 48 | `shade_secondary_bindless_cache_update_bucket2.comp.spv` | 122,736 | 42,268 | 114 | 102 | 0 | 0 | 0 | 0 | 4 | 25% |
| 49 | `shade_primary_bindless_cache_update_bucket2.comp.spv` | 122,516 | 42,260 | 114 | 102 | 0 | 0 | 0 | 0 | 4 | 25% |
| 50 | `shade_primary_atlas_cache_query_bucket5.comp.spv` | 112,524 | 27,612 | 81 | 98 | 0 | 0 | 0 | 0 | 5 | 31% |
| 51 | `shade_secondary_atlas_cache_query_bucket5.comp.spv` | 112,812 | 27,584 | 80 | 98 | 0 | 0 | 0 | 0 | 6 | 37% |
| 52 | `shade_secondary_bindless_cache_query_bucket5.comp.spv` | 109,860 | 27,128 | 80 | 102 | 0 | 0 | 0 | 0 | 6 | 37% |
| 53 | `shade_primary_bindless_cache_query_bucket5.comp.spv` | 109,572 | 27,120 | 81 | 102 | 0 | 0 | 0 | 0 | 5 | 31% |
| 54 | `shade_secondary_atlas_bucket5.comp.spv` | 106,024 | 25,356 | 79 | 74 | 0 | 0 | 0 | 0 | 6 | 37% |
| 55 | `shade_primary_atlas_bucket5.comp.spv` | 105,736 | 25,284 | 79 | 70 | 0 | 0 | 0 | 0 | 6 | 37% |
| 56 | `shade_secondary_bindless_bucket5.comp.spv` | 103,072 | 24,928 | 79 | 78 | 0 | 0 | 0 | 0 | 6 | 37% |
| 57 | `shade_primary_bindless_bucket5.comp.spv` | 102,784 | 24,864 | 79 | 74 | 0 | 0 | 0 | 0 | 6 | 37% |
| 58 | `shade_secondary_atlas_cache_update_bucket5.comp.spv` | 103,164 | 24,440 | 77 | 74 | 0 | 0 | 0 | 0 | 6 | 37% |
| 59 | `shade_primary_atlas_cache_update_bucket5.comp.spv` | 102,944 | 24,412 | 77 | 70 | 0 | 0 | 0 | 0 | 6 | 37% |
| 60 | `shade_secondary_bindless_cache_update_bucket5.comp.spv` | 100,212 | 24,236 | 69 | 66 | 0 | 0 | 0 | 0 | 7 | 43% |
| 61 | `shade_primary_bindless_cache_update_bucket5.comp.spv` | 99,992 | 24,140 | 69 | 66 | 0 | 0 | 0 | 0 | 7 | 43% |
| 62 | `shade_sky.comp.spv` | 49,352 | 20,300 | 89 | 106 | 0 | 0 | 0 | 0 | 5 | 31% |
| 63 | `shade_sky_primary.comp.spv` | 49,148 | 20,252 | 89 | 106 | 0 | 0 | 0 | 0 | 5 | 31% |
| 64 | `intersect_scene_shadow_swrt_atlas_subgroup.comp.spv` | 56,248 | 20,076 | 88 | 102 | 0 | 0 | 464 | 4,096 | 5 | 31% |
| 65 | `intersect_scene_shadow_swrt_bindless_subgroup.comp.spv` | 54,704 | 20,028 | 89 | 106 | 0 | 0 | 464 | 4,096 | 5 | 31% |
| 66 | `shade_secondary_atlas_bucket3.comp.spv` | 66,984 | 15,832 | 111 | 66 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 67 | `shade_secondary_atlas_cache_query_bucket3.comp.spv` | 67,320 | 15,832 | 111 | 66 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 68 | `shade_secondary_bindless_bucket3.comp.spv` | 65,252 | 15,308 | 111 | 74 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 69 | `shade_secondary_bindless_cache_query_bucket3.comp.spv` | 65,588 | 15,308 | 111 | 74 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 70 | `intersect_scene_indirect_swrt_atlas_subgroup.comp.spv` | 42,716 | 14,952 | 80 | 102 | 0 | 0 | 224 | 3,072 | 6 | 37% |
| 71 | `intersect_scene_indirect_swrt_atlas_subgroup_primary.comp.spv` | 42,496 | 14,936 | 80 | 102 | 0 | 0 | 224 | 3,072 | 6 | 37% |
| 72 | `intersect_scene_indirect_swrt_bindless_subgroup.comp.spv` | 41,220 | 14,828 | 80 | 102 | 0 | 0 | 224 | 3,072 | 6 | 37% |
| 73 | `intersect_scene_indirect_swrt_bindless_subgroup_primary.comp.spv` | 41,000 | 14,812 | 80 | 102 | 0 | 0 | 224 | 3,072 | 6 | 37% |
| 74 | `shade_secondary_atlas_cache_update_bucket3.comp.spv` | 64,128 | 13,876 | 104 | 66 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 75 | `shade_secondary_bindless_cache_update_bucket3.comp.spv` | 62,396 | 13,464 | 104 | 66 | 0 | 0 | 432 | 6,144 | 4 | 25% |
| 76 | `convolution_concat_64_9_64_coop_16x16x16_CF16.comp.spv` | 21,196 | 12,200 | 95 | 66 | 0 | 0 | 144 | 2,560 | 5 | 31% |
| 77 | `convolution_Img_9_32_coop_16x16x16_CF16.comp.spv` | 20,592 | 11,108 | 95 | 58 | 0 | 0 | 144 | 2,560 | 5 | 31% |
| 78 | `intersect_area_lights.comp.spv` | 31,112 | 10,868 | 82 | 46 | 0 | 0 | 464 | 4,096 | 5 | 31% |
| 79 | `intersect_scene_shadow_hwrt_atlas.comp.spv` | 36,308 | 10,320 | 85 | 74 | 0 | 0 | 464 | 8,192 | 5 | 31% |
| 80 | `intersect_scene_shadow_hwrt_bindless.comp.spv` | 35,280 | 10,184 | 85 | 78 | 0 | 0 | 464 | 8,192 | 5 | 31% |
| 81 | `convolution_concat_96_32_64_coop_16x16x16_CF16.comp.spv` | 16,904 | 8,404 | 100 | 49 | 0 | 0 | 144 | 2,560 | 4 | 25% |
| 82 | `convolution_32_3_img_coop_16x16x16_CF16.comp.spv` | 14,916 | 6,612 | 84 | 30 | 0 | 0 | 0 | 3,072 | 5 | 31% |
| 83 | `spatial_cache_update_perm_compat.comp.spv` | 16,956 | 6,544 | 33 | 58 | 0 | 0 | 0 | 0 | 12 | 75% |
| 84 | `spatial_cache_update_compat.comp.spv` | 16,736 | 6,512 | 33 | 58 | 0 | 0 | 0 | 0 | 12 | 75% |
| 85 | `convolution_64_80_Downsample_coop_16x16x16_CF16.comp.spv` | 12,952 | 6,372 | 86 | 42 | 0 | 0 | 0 | 2,560 | 5 | 31% |
| 86 | `convolution_32_48_Downsample_coop_16x16x16_CF16.comp.spv` | 12,936 | 6,348 | 86 | 42 | 0 | 0 | 0 | 2,560 | 5 | 31% |
| 87 | `convolution_32_32_Downsample_coop_16x16x16_CF16.comp.spv` | 12,920 | 6,308 | 86 | 42 | 0 | 0 | 0 | 2,560 | 5 | 31% |
| 88 | `convolution_48_64_Downsample_coop_16x16x16_CF16.comp.spv` | 12,952 | 6,292 | 86 | 42 | 0 | 0 | 0 | 2,560 | 5 | 31% |
| 89 | `shade_primary_atlas_bucket8.comp.spv` | 37,616 | 6,268 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 90 | `shade_primary_atlas_cache_query_bucket8.comp.spv` | 37,960 | 6,268 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 91 | `spatial_cache_update.comp.spv` | 15,224 | 6,268 | 33 | 54 | 0 | 0 | 0 | 0 | 12 | 75% |
| 92 | `shade_secondary_atlas_bucket8.comp.spv` | 37,904 | 6,252 | 48 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 93 | `shade_secondary_atlas_cache_query_bucket8.comp.spv` | 38,248 | 6,252 | 48 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 94 | `spatial_cache_update_perm.comp.spv` | 15,444 | 6,252 | 33 | 54 | 0 | 0 | 0 | 0 | 12 | 75% |
| 95 | `shade_secondary_atlas_cache_update_bucket8.comp.spv` | 36,900 | 6,228 | 45 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 96 | `convolution_concat_112_48_96_coop_16x16x16_CF16.comp.spv` | 16,936 | 6,220 | 97 | 49 | 0 | 0 | 144 | 2,560 | 4 | 25% |
| 97 | `shade_primary_atlas_cache_update_bucket8.comp.spv` | 36,680 | 6,212 | 45 | 44 | 0 | 0 | 0 | 0 | 10 | 62% |
| 98 | `convolution_concat_96_64_112_coop_16x16x16_CF16.comp.spv` | 16,936 | 6,200 | 96 | 49 | 0 | 0 | 144 | 2,560 | 5 | 31% |
| 99 | `shade_secondary_bindless_bucket8.comp.spv` | 36,208 | 6,168 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 100 | `shade_secondary_bindless_cache_query_bucket8.comp.spv` | 36,552 | 6,168 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 101 | `shade_primary_bindless_bucket8.comp.spv` | 35,920 | 6,160 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 102 | `shade_primary_bindless_cache_query_bucket8.comp.spv` | 36,264 | 6,160 | 48 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 103 | `shade_secondary_bindless_cache_update_bucket8.comp.spv` | 35,204 | 6,152 | 45 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
| 104 | `shade_primary_bindless_cache_update_bucket8.comp.spv` | 34,984 | 6,136 | 45 | 46 | 0 | 0 | 0 | 0 | 10 | 62% |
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
| 115 | `shade_primary_atlas_bucket3.comp.spv` | 42,568 | 4,716 | 56 | 46 | 0 | 0 | 0 | 0 | 9 | 56% |
| 116 | `shade_primary_atlas_cache_query_bucket3.comp.spv` | 42,920 | 4,716 | 56 | 46 | 0 | 0 | 0 | 0 | 9 | 56% |
| 117 | `intersect_scene_indirect_hwrt_atlas.comp.spv` | 22,408 | 4,476 | 54 | 74 | 0 | 0 | 0 | 4,096 | 9 | 56% |
| 118 | `intersect_scene_indirect_hwrt_atlas_primary.comp.spv` | 22,184 | 4,456 | 54 | 74 | 0 | 0 | 0 | 4,096 | 9 | 56% |
| 119 | `intersect_scene_indirect_hwrt_bindless.comp.spv` | 21,396 | 4,332 | 54 | 74 | 0 | 0 | 0 | 4,096 | 9 | 56% |
| 120 | `intersect_scene_indirect_hwrt_bindless_primary.comp.spv` | 21,172 | 4,316 | 54 | 74 | 0 | 0 | 0 | 4,096 | 9 | 56% |
| 121 | `shade_primary_bindless_bucket3.comp.spv` | 40,804 | 4,172 | 48 | 52 | 0 | 0 | 0 | 0 | 10 | 62% |
| 122 | `shade_primary_bindless_cache_query_bucket3.comp.spv` | 41,156 | 4,172 | 48 | 52 | 0 | 0 | 0 | 0 | 10 | 62% |
| 123 | `sort_local.comp.spv` | 16,344 | 4,032 | 14 | 27 | 0 | 0 | 0 | 17,920 | 16 | 100% |
| 124 | `convolution_Img_9_32_fp16.comp.spv` | 13,628 | 3,984 | 44 | 48 | 0 | 0 | 0 | 0 | 10 | 62% |
| 125 | `convolution_Img_9_32_fp32.comp.spv` | 13,376 | 3,956 | 45 | 48 | 0 | 0 | 0 | 0 | 10 | 62% |
| 126 | `debug_rt.comp.spv` | 16,716 | 3,496 | 44 | 28 | 0 | 0 | 0 | 20,480 | 10 | 62% |
| 127 | `bucket_key_secondary.comp.spv` | 23,892 | 3,316 | 47 | 78 | 0 | 0 | 0 | 0 | 10 | 62% |
| 128 | `bucket_key_primary.comp.spv` | 23,688 | 3,292 | 46 | 78 | 0 | 0 | 0 | 0 | 10 | 62% |
| 129 | `bucket_key_secondary_bindless.comp.spv` | 22,348 | 3,248 | 50 | 86 | 0 | 0 | 0 | 0 | 9 | 56% |
| 130 | `bucket_key_primary_bindless.comp.spv` | 22,144 | 3,224 | 49 | 86 | 0 | 0 | 0 | 0 | 9 | 56% |
| 131 | `primary_ray_gen_adaptive.comp.spv` | 15,220 | 3,212 | 25 | 38 | 0 | 0 | 0 | 0 | 16 | 100% |
| 132 | `primary_ray_gen_simple.comp.spv` | 15,088 | 3,172 | 26 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 133 | `bucket_key_secondary_update.comp.spv` | 23,584 | 3,160 | 46 | 72 | 0 | 0 | 0 | 0 | 10 | 62% |
| 134 | `bucket_key_primary_update.comp.spv` | 23,380 | 3,148 | 46 | 70 | 0 | 0 | 0 | 0 | 10 | 62% |
| 135 | `bucket_key_secondary_update_bindless.comp.spv` | 22,040 | 3,072 | 49 | 72 | 0 | 0 | 0 | 0 | 9 | 56% |
| 136 | `bucket_key_primary_update_bindless.comp.spv` | 21,836 | 3,068 | 49 | 70 | 0 | 0 | 0 | 0 | 9 | 56% |
| 137 | `shade_secondary_atlas_bucket10.comp.spv` | 23,392 | 2,856 | 28 | 42 | 0 | 0 | 0 | 0 | 16 | 100% |
| 138 | `shade_secondary_atlas_cache_query_bucket10.comp.spv` | 23,736 | 2,856 | 28 | 42 | 0 | 0 | 0 | 0 | 16 | 100% |
| 139 | `shade_secondary_atlas_cache_update_bucket10.comp.spv` | 22,388 | 2,836 | 28 | 42 | 0 | 0 | 0 | 0 | 16 | 100% |
| 140 | `shade_secondary_bindless_bucket10.comp.spv` | 21,892 | 2,836 | 28 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 141 | `shade_secondary_bindless_cache_query_bucket10.comp.spv` | 22,236 | 2,836 | 28 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 142 | `shade_secondary_bindless_cache_update_bucket10.comp.spv` | 20,888 | 2,816 | 28 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 143 | `convolution_concat_96_64_112_fp16.comp.spv` | 13,768 | 2,732 | 46 | 36 | 0 | 0 | 0 | 0 | 10 | 62% |
| 144 | `spatial_cache_resolve.comp.spv` | 11,616 | 2,724 | 18 | 84 | 0 | 0 | 0 | 0 | 16 | 100% |
| 145 | `convolution_concat_112_48_96_fp16.comp.spv` | 13,768 | 2,720 | 45 | 34 | 0 | 0 | 0 | 0 | 10 | 62% |
| 146 | `shade_primary_atlas_cache_update_bucket3.comp.spv` | 39,780 | 2,712 | 33 | 46 | 0 | 0 | 0 | 0 | 12 | 75% |
| 147 | `shade_primary_atlas_bucket10.comp.spv` | 22,480 | 2,704 | 26 | 38 | 0 | 0 | 0 | 0 | 16 | 100% |
| 148 | `shade_primary_atlas_cache_query_bucket10.comp.spv` | 22,824 | 2,704 | 26 | 38 | 0 | 0 | 0 | 0 | 16 | 100% |
| 149 | `shade_primary_atlas_cache_update_bucket10.comp.spv` | 21,544 | 2,700 | 26 | 38 | 0 | 0 | 0 | 0 | 16 | 100% |
| 150 | `convolution_concat_112_48_96_fp32.comp.spv` | 13,740 | 2,680 | 45 | 34 | 0 | 0 | 0 | 0 | 10 | 62% |
| 151 | `convolution_concat_96_64_112_fp32.comp.spv` | 13,740 | 2,680 | 46 | 36 | 0 | 0 | 0 | 0 | 10 | 62% |
| 152 | `convolution_concat_96_32_64_fp16.comp.spv` | 13,736 | 2,656 | 46 | 36 | 0 | 0 | 0 | 0 | 10 | 62% |
| 153 | `convolution_concat_96_32_64_fp32.comp.spv` | 13,708 | 2,620 | 46 | 36 | 0 | 0 | 0 | 0 | 10 | 62% |
| 154 | `shade_primary_bindless_bucket10.comp.spv` | 20,800 | 2,560 | 22 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 155 | `shade_primary_bindless_cache_query_bucket10.comp.spv` | 21,144 | 2,560 | 22 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 156 | `shade_primary_bindless_cache_update_bucket10.comp.spv` | 19,864 | 2,532 | 22 | 46 | 0 | 0 | 0 | 0 | 16 | 100% |
| 157 | `shade_primary_bindless_cache_update_bucket3.comp.spv` | 38,016 | 2,348 | 36 | 46 | 0 | 0 | 0 | 0 | 12 | 75% |
| 158 | `convolution_112_112_fp16.comp.spv` | 10,408 | 2,024 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 159 | `convolution_80_96_fp16.comp.spv` | 10,424 | 2,024 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 160 | `convolution_96_96_fp16.comp.spv` | 10,408 | 2,024 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 161 | `convolution_112_112_fp32.comp.spv` | 10,380 | 1,984 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 162 | `convolution_80_96_fp32.comp.spv` | 10,396 | 1,984 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 163 | `convolution_96_96_fp32.comp.spv` | 10,380 | 1,984 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 164 | `convolution_64_32_fp16.comp.spv` | 10,408 | 1,940 | 46 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 165 | `convolution_64_64_fp16.comp.spv` | 10,408 | 1,940 | 46 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 166 | `convolution_64_32_fp32.comp.spv` | 10,380 | 1,908 | 46 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 167 | `convolution_64_64_fp32.comp.spv` | 10,380 | 1,900 | 46 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 168 | `filter_variance.comp.spv` | 7,808 | 1,864 | 53 | 22 | 0 | 0 | 0 | 3,072 | 9 | 56% |
| 169 | `bucket_scatter.comp.spv` | 2,156 | 1,772 | 5 | 15 | 0 | 0 | 0 | 0 | 16 | 100% |
| 170 | `convolution_64_80_Downsample_fp16.comp.spv` | 10,280 | 1,640 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 171 | `convolution_48_64_Downsample_fp16.comp.spv` | 10,280 | 1,628 | 44 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 172 | `convolution_32_48_Downsample_fp16.comp.spv` | 10,264 | 1,624 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 173 | `convolution_32_32_Downsample_fp16.comp.spv` | 10,248 | 1,600 | 45 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 174 | `convolution_64_80_Downsample_fp32.comp.spv` | 10,252 | 1,564 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 175 | `convolution_48_64_Downsample_fp32.comp.spv` | 10,252 | 1,560 | 44 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 176 | `convolution_32_48_Downsample_fp32.comp.spv` | 10,236 | 1,552 | 45 | 30 | 0 | 0 | 0 | 0 | 10 | 62% |
| 177 | `convolution_32_32_Downsample_fp32.comp.spv` | 10,220 | 1,540 | 45 | 29 | 0 | 0 | 0 | 0 | 10 | 62% |
| 178 | `postprocess.comp.spv` | 6,112 | 908 | 16 | 30 | 0 | 0 | 0 | 0 | 16 | 100% |
| 179 | `bucket_scan.comp.spv` | 1,704 | 712 | 9 | 8 | 0 | 0 | 0 | 0 | 16 | 100% |
| 180 | `mix_incremental.comp.spv` | 3,764 | 532 | 12 | 32 | 0 | 0 | 0 | 0 | 16 | 100% |
| 181 | `prepare_indir_args.comp.spv` | 2,212 | 304 | 11 | 8 | 0 | 0 | 0 | 0 | 16 | 100% |
| 182 | `shade_secondary_atlas_cache_update_bucket9.comp.spv` | 14,472 | 276 | 10 | 19 | 0 | 0 | 0 | 0 | 16 | 100% |
| 183 | `shade_secondary_bindless_cache_update_bucket9.comp.spv` | 14,332 | 276 | 10 | 19 | 0 | 0 | 0 | 0 | 16 | 100% |
| 184 | `shade_primary_atlas_cache_update_bucket9.comp.spv` | 14,252 | 260 | 10 | 19 | 0 | 0 | 0 | 0 | 16 | 100% |
| 185 | `shade_primary_bindless_cache_update_bucket9.comp.spv` | 14,112 | 260 | 10 | 19 | 0 | 0 | 0 | 0 | 16 | 100% |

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
