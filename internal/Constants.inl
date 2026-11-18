//
// Global constants
//
const int MAX_STACK_SIZE = 64;
const int MAX_BOUNCES = 128;

const float HIT_BIAS = 0.00001f;
const float HIT_EPS = 0.000001f;
const float FLT_EPS = 0.0000001f;

const float MAX_DIST = 3.402823466e+30F; // 3.402823466e+38F

const float SPHERICAL_AREA_THRESHOLD =
    0.00005f; // non-zero minimal spherical area to sample using spherical method (avoids precision issues)

const uint LEAF_NODE_BIT = (1u << 31);
const uint PRIM_INDEX_BITS = ~LEAF_NODE_BIT;
const uint LEFT_CHILD_BITS = ~LEAF_NODE_BIT;

const uint SEP_AXIS_BITS = (3u << 30); // 0b11u
const uint PRIM_COUNT_BITS = ~SEP_AXIS_BITS;
const uint RIGHT_CHILD_BITS = ~SEP_AXIS_BITS;

const uint BVH2_PRIM_COUNT_BITS = (7u << 29); // 0b111u
const uint BVH2_PRIM_INDEX_BITS = ~BVH2_PRIM_COUNT_BITS;

const float PI = 3.141592653589793238463f;

//
// Random sequence constants
//
const int RAND_DIM_FILTER = 0;
const int RAND_DIM_LENS = 1;
const int RAND_DIM_BASE_COUNT = 2; // independent from bounce count

const int RAND_DIM_BSDF_PICK = 0;
const int RAND_DIM_BSDF = 1;
const int RAND_DIM_LIGHT_PICK = 2;
const int RAND_DIM_LIGHT = 3;
const int RAND_DIM_TEX = 4;
const int RAND_DIM_CACHE = 5;
// Mix chain pick stream: the intersect-time and shade-time walks must consume the same values
const int RAND_DIM_MIX_PICK = 6;
// 6 and 7 reserved for the future use
const int RAND_DIM_BOUNCE_COUNT = 8; // separate for each bounce

//
// Light constants
//
const int LIGHT_TYPE_SPHERE = 0;
const int LIGHT_TYPE_DIR = 1;
const int LIGHT_TYPE_LINE = 2;
const int LIGHT_TYPE_RECT = 3;
const int LIGHT_TYPE_DISK = 4;
const int LIGHT_TYPE_TRI = 5;
const int LIGHT_TYPE_ENV = 6;

//
// Ray constants
//
const int RAY_TYPE_CAMERA = 0;
const int RAY_TYPE_DIFFUSE = 1;
const int RAY_TYPE_SPECULAR = 2;
const int RAY_TYPE_REFR = 3;
const int RAY_TYPE_SHADOW = 4;

const uint RAY_TYPE_CAMERA_BIT = (1u << RAY_TYPE_CAMERA);
const uint RAY_TYPE_DIFFUSE_BIT = (1u << RAY_TYPE_DIFFUSE);
const uint RAY_TYPE_SPECULAR_BIT = (1u << RAY_TYPE_SPECULAR);
const uint RAY_TYPE_REFR_BIT = (1u << RAY_TYPE_REFR);
const uint RAY_TYPE_SHADOW_BIT = (1u << RAY_TYPE_SHADOW);

//
// Material constants
//
const int MAX_MATERIAL_TEXTURES = 5;

const int NORMALS_TEXTURE = 0;
const int BASE_TEXTURE = 1;
const int ROUGH_TEXTURE = 2;
const int METALLIC_TEXTURE = 3;
const int IOR_LEVEL_TEXTURE = 4;

const int MIX_MAT1 = 3;
const int MIX_MAT2 = 4;

const int MATERIAL_SOLID_BIT = 32768;  // 0b1000000000000000
const int MATERIAL_INDEX_BITS = 16383; // 0b0011111111111111

const uint MAT_FLAG_IMP_SAMPLE = (1u << 0u);
const uint MAT_FLAG_MIX_ADD = (1u << 1u);

//
// Shading invocation buckets: eShadingNode values (0-6) plus the non-surface cases.
// The key reads static scene data (tri_materials + material.type) and resolves Mix roots with a
// chain walk, so every bucket id is a leaf material; slot 4 (Mix) stays empty in both CPU worlds.
// Sky splits by cone spread: BUCKET_SKY_DEFERRED gets the deferred ShadeSky range pass,
// BUCKET_SKY_SIMPLE the inline Evaluate_EnvColor body.
//
const int BUCKET_MIX = 4; // empty once the key resolves Mix roots (CPU and GPU key both)
const int BUCKET_SKY_DEFERRED = 7;
const int BUCKET_AREA_LIGHT = 8;
const int BUCKET_VOID = 9;
const int BUCKET_SKY_SIMPLE = 10;
const int NUM_SHADING_BUCKETS = 11;

// key marker for lanes the SIMD key pass skips (mask-off rays would otherwise classify as sky)
const int BUCKET_NONE = 15;

// key word layout: (bucket << BUCKET_KEY_SHIFT) | index - index is a material index, 0 for the
// non-material buckets
const int BUCKET_KEY_SHIFT = 16;

const int NUM_MIP_LEVELS = 12;
const int MAX_MIP_LEVEL = NUM_MIP_LEVELS - 1;
const int MIN_ATLAS_TEXTURE_SIZE = 4;
const int MAX_ATLAS_TEXTURE_SIZE = (MIN_ATLAS_TEXTURE_SIZE << MAX_MIP_LEVEL);

const int TEXTURE_ATLAS_SIZE = 8192;

const int ATLAS_TEX_SRGB_BIT = 32768;          // 0b1000000000000000
const int ATLAS_TEX_RECONSTRUCT_Z_BIT = 16384; // 0b0100000000000000
const int ATLAS_TEX_WIDTH_BITS = 16383;        // 0b0011111111111111
const int ATLAS_TEX_MIPS_BIT = 32768;          // 0b1000000000000000
const int ATLAS_TEX_YCOCG_BIT = 16384;         // 0b0100000000000000
const int ATLAS_TEX_HEIGHT_BITS = 16383;       // 0b0011111111111111

//
// Light transport
//
const float MAX_CONE_SPREAD_INCREMENT = 0.05f;

//
// Spatial hashing
//
const uint HASH_GRID_CACHE_ENTRIES_COUNT = (1u << 22);
const uint HASH_GRID_POSITION_BIT_COUNT = 17u;
const uint HASH_GRID_POSITION_BIT_MASK = (1u << HASH_GRID_POSITION_BIT_COUNT) - 1;
const uint HASH_GRID_LEVEL_BIT_COUNT = 10u;
const uint HASH_GRID_LEVEL_BIT_MASK = (1u << HASH_GRID_LEVEL_BIT_COUNT) - 1;
const uint HASH_GRID_NORMAL_BIT_COUNT = 3u;
const uint HASH_GRID_NORMAL_BIT_MASK = (1u << HASH_GRID_NORMAL_BIT_COUNT) - 1;
const uint HASH_GRID_HASH_MAP_BUCKET_SIZE = 16u;
const uint HASH_GRID_INVALID_CACHE_ENTRY = 0xFFFFFFFFu;
const uint HASH_GRID_LEVEL_BIAS = 2u;
const uint HASH_GRID_INVALID_HASH_KEY = 0u;
const bool HASH_GRID_USE_NORMALS = true;
const float HASH_GRID_POSITION_BIAS = 0.0001f;
const float HASH_GRID_NORMAL_BIAS = 0.001f;

//
// Radiance caching
//
const uint RAD_CACHE_SAMPLE_COUNT_THRESHOLD = 2u;
const uint RAD_CACHE_PROPAGATION_DEPTH = 4u;
const float RAD_CACHE_RADIANCE_SCALE = 1e3f;
const float RAD_CACHE_RADIANCE_CLAMP = 4.0e6f;
const float RAD_CACHE_SAMPLE_COUNT_CLAMP = 60000.0f;
const uint RAD_CACHE_FRAME_COUNTER_BIT_OFFSET = 0;
const uint RAD_CACHE_FRAME_COUNTER_BIT_COUNT = 16u;
const uint RAD_CACHE_FRAME_COUNTER_BIT_MASK = ((1u << RAD_CACHE_FRAME_COUNTER_BIT_COUNT) - 1u);
const uint RAD_CACHE_STALE_COUNTER_BIT_OFFSET = RAD_CACHE_FRAME_COUNTER_BIT_COUNT;
const uint RAD_CACHE_STALE_COUNTER_BIT_COUNT = 16u;
const uint RAD_CACHE_STALE_COUNTER_BIT_MASK = ((1u << RAD_CACHE_STALE_COUNTER_BIT_COUNT) - 1u);
const float RAD_CACHE_GRID_LOGARITHM_BASE = 2.0f;
const bool RAD_CACHE_FILTER_ADJACENT_LEVELS = true;

const uint RAD_CACHE_LINEAR_PROBE_WINDOW = 8;

const uint RAD_CACHE_ACCUMULATION_FRAME_COUNT = 32;
const uint RAD_CACHE_STALE_FRAME_COUNT = 64;

const int RAD_CACHE_DOWNSAMPLING_FACTOR = 4;
const float RAD_CACHE_GRID_SCALE = 50.0f;
const float RAD_CACHE_MIN_ROUGHNESS = 0.4f;

//
// Atmosphere
//
const int SKY_TRANSMITTANCE_LUT_W = 256;
const int SKY_TRANSMITTANCE_LUT_H = 64;
const int SKY_MULTISCATTER_LUT_RES = 32;
const int SKY_PRE_ATMOSPHERE_SAMPLE_COUNT = 16;
const int SKY_MAIN_ATMOSPHERE_SAMPLE_COUNT = 12;
const int SKY_CLOUDS_SAMPLE_COUNT = 48;
const float SKY_CLOUDS_HORIZON_CUTOFF = 0.005f;
const float SKY_CLOUDS_OFFSET_SCALE = 0.00007f;
// sigma_t per density unit; density reads as LWC g/m3, sigma = 0.75*LWC/r_eff_um. Mirrors Eng PT_CLOUD_EXTINCTION
const float SKY_CLOUD_EXTINCTION = 0.1f;
// coverage edge sharpness ramp, 0 = soft HZD remap. Mirrors Eng CLOUDS_EDGE_SHARPNESS
const float SKY_CLOUDS_EDGE_SHARPNESS = 0.92f;
// Wrenninge MS fit: per-channel optical-depth scale and gain inside GetLightEnergy. dl is true tau.
const float SKY_CLOUD_EXP_SCALE_R = 0.8f;
const float SKY_CLOUD_EXP_SCALE_G = 0.2f;
const float SKY_CLOUD_EXP_SCALE_B = 0.02f;
const float SKY_CLOUD_GAIN_R = 2.1f;
const float SKY_CLOUD_GAIN_G = 0.84f;
const float SKY_CLOUD_GAIN_B = 0.42f;
// 1 = pure single-scatter march (no Wrenninge fit, no MS LUT), matches against the Eng PT integrator
const int SKY_SINGLE_SCATTER = 0;
// gain of the air multiscatter LUT term inside the cloud march; the PT has no such term
const float SKY_CLOUD_AMBIENT_GAIN = 1.0f;
// Normalizes the mean linear value of the moon texture (~0.318) to the physical lunar albedo (~0.113), so that
// shading the textured disc matches the analytical MoonIrradiance() term that uses moon_albedo directly
const float SKY_MOON_TEX_SCALE = 0.356f;
const float SKY_STARS_THRESHOLD = 14.0f;
const float SKY_SUN_BLEND_VAL = 0.000005f;
const float SKY_SUN_MIN_ANGLE = 0.0005f;
