#version 450
#extension GL_GOOGLE_include_directive : require

// Bucket partition scatter: counting-sort ray slots into per-bucket contiguous ranges.
// prepare_indir_args has already turned the key-pass histogram into exclusive range offsets
// and zeroed the cursors. Order within a bucket is atomic order - a valid perm, not
// run-to-run stable; wave-size agnostic by design (the sort_local Arc lesson: no ballots,
// no required subgroup size, cursors are the only atomics and they are per-bin global).
// Dispatched with the sort block count (indir slot 6).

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

layout(std430, binding = BUCKET_SCRATCH_BUF_SLOT) buffer BucketScratch {
    uint g_bucket_scratch[];
};

layout(std430, binding = OUT_PERM_BUF_SLOT) writeonly buffer OutPerm {
    uint g_out_perm[];
};

const int BUCKET_EPT = SORT_LOCAL_BLOCK / SORT_THREADGROUP_SIZE;

void main() {
    const uint data_count = g_counters[g_params.counter];
    const int block_start = int(gl_WorkGroupID.x) * SORT_LOCAL_BLOCK;

    for (int i = 0; i < BUCKET_EPT; ++i) {
        const int idx = block_start + i * SORT_THREADGROUP_SIZE + int(gl_LocalInvocationID.x);
        if (idx >= int(data_count))
            continue;

        const uint bucket = g_keys[idx] >> BUCKET_KEY_SHIFT;
        const uint dst = g_bucket_scratch[BUCKET_SCRATCH_OFFSETS_OFF + bucket] +
                         atomicAdd(g_bucket_scratch[BUCKET_SCRATCH_CURSORS_OFF + bucket], 1u);
        g_out_perm[dst] = uint(idx);
    }
}
