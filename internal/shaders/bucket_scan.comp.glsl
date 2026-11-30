#version 450
#extension GL_GOOGLE_include_directive : require

// Bucket scan (single thread, runs between bucket_key and bucket_scatter): turns the key-pass
// histogram into exclusive per-bucket range offsets, zeroes the scatter cursors and writes the
// per-bucket shade dispatch args at indir slots 7..7+NUM_SHADING_BUCKETS-1. It cannot live in
// prepare_indir_args: that kernel must stay after the shade pass (it consumes the sky-list and
// shadow-ray counters shade produces), while the scan must precede scatter and shade.

#include "bucket_scan_interface.h"
#include "common.glsl"

layout(std430, binding = BUCKET_SCRATCH_BUF_SLOT) buffer BucketScratch {
    uint g_bucket_scratch[];
};

layout(std430, binding = OUT_INDIR_ARGS_SLOT) writeonly buffer IndirArgs {
    uint g_out_indir_args[];
};

layout (local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint total = 0;
    for (int b = 0; b < NUM_SHADING_BUCKETS; ++b) {
        const uint cnt = g_bucket_scratch[BUCKET_SCRATCH_COUNTS_OFF + b];

        g_bucket_scratch[BUCKET_SCRATCH_OFFSETS_OFF + b] = total;
        g_bucket_scratch[BUCKET_SCRATCH_CURSORS_OFF + b] = 0u;

        g_out_indir_args[(7 + b) * 3 + 0] = (cnt + 63) / 64;
        g_out_indir_args[(7 + b) * 3 + 1] = 1;
        g_out_indir_args[(7 + b) * 3 + 2] = 1;

        total += cnt;
    }
    g_bucket_scratch[BUCKET_SCRATCH_OFFSETS_OFF + NUM_SHADING_BUCKETS] = total;

    // counts are re-zeroed for the next key pass; offsets stay live for scatter and shade
    for (int b = 0; b < BUCKET_SCRATCH_BINS; ++b) {
        g_bucket_scratch[BUCKET_SCRATCH_COUNTS_OFF + b] = 0u;
    }
}
