#version 450
#extension GL_GOOGLE_include_directive : require

// Bucket partition scatter: counting-sort ray slots into the padded per-(bucket, key) cell ranges
// bucket_scan seeded. Order inside a cell is atomic order - a valid perm, not run-to-run stable.
// Dispatched with the sort block count (indir slot 6); it also clears the histogram cells it touched
// so the next key pass starts from zero (the scan cannot do it: workgroups read each other's rows).

#include "bucket_scatter_interface.h"
#include "common.glsl"
#include "sort_common.h"

layout(push_constant) uniform UniformParams {
    Params g_params;
};

layout(local_size_x = SORT_THREADGROUP_SIZE, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = COUNTERS_BUF_SLOT) readonly buffer Counters {
    uint g_counters[];
};

layout(std430, binding = KEYS_BUF_SLOT) readonly buffer Keys {
    uint g_keys[];
};

layout(std430, binding = BUCKET_GRID_BUF_SLOT) buffer BucketGrid {
    uint g_bucket_grid[];
};

layout(std430, binding = OUT_PERM_BUF_SLOT) writeonly buffer OutPerm {
    uint g_out_perm[];
};

const int BUCKET_EPT = SORT_LOCAL_BLOCK / SORT_THREADGROUP_SIZE;

void main() {
    const uint data_count = g_counters[g_params.counter];
    const int key_space = g_params.key_space, cells = key_space * NUM_SHADING_BUCKETS;
    const int block_start = int(gl_WorkGroupID.x) * SORT_LOCAL_BLOCK;

    for (int i = 0; i < BUCKET_EPT; ++i) {
        const int idx = block_start + i * SORT_THREADGROUP_SIZE + int(gl_LocalInvocationID.x);
        if (idx >= int(data_count))
            continue;

        const uint packed = g_keys[idx];
        const uint cell = (packed >> BUCKET_KEY_SHIFT) * uint(key_space) + (packed & MATERIAL_INDEX_BITS);
        const uint dst = atomicAdd(g_bucket_grid[BUCKET_GRID_CURSORS_REGION * cells + int(cell)], 1u);
        g_out_perm[int(dst)] = uint(idx);
        g_bucket_grid[BUCKET_GRID_HIST_REGION * cells + int(cell)] = 0u;
    }
}
