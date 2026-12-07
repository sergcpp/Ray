#version 450
#extension GL_GOOGLE_include_directive : require

// Bucket scan (runs between bucket_key and bucket_scatter): turns the key pass's per-(bucket, key)
// histogram into padded range offsets, seeds the scatter cursors, lays out the perm pad tail and
// writes the per-bucket shade dispatch args at indir slots 7..7+NUM_SHADING_BUCKETS-1. It cannot live
// in prepare_indir_args: that kernel must stay after the shade pass (it consumes the sky-list and
// shadow-ray counters shade produces), while the scan must precede scatter and shade.
// One workgroup per bucket. Workgroups never wait on each other: each re-scans the earlier rows it
// needs for its own range start (rows are small) and writes only its own bucket's data.

#include "bucket_scan_interface.h"
#include "common.glsl"
#include "sort_common.h"

layout(push_constant) uniform UniformParams {
    Params g_params;
};

layout(local_size_x = SORT_THREADGROUP_SIZE, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = BUCKET_SCRATCH_BUF_SLOT) buffer BucketScratch {
    uint g_bucket_scratch[];
};

layout(std430, binding = OUT_INDIR_ARGS_SLOT) writeonly buffer IndirArgs {
    uint g_out_indir_args[];
};

layout(std430, binding = BUCKET_GRID_BUF_SLOT) buffer BucketGrid {
    uint g_bucket_grid[];
};

layout(std430, binding = OUT_PERM_BUF_SLOT) writeonly buffer OutPerm {
    uint g_out_perm[];
};

// Per-thread values for the row sums and for the in-place cell-prefix scan
shared uint s_scan[SORT_THREADGROUP_SIZE];
// Padded cell counts of one SORT_BINS_COUNT-cell block, scanned in place to an exclusive prefix
shared uint s_pad[SORT_BINS_COUNT];

uint padded_extent(const uint count) {
    return ((count + BUCKET_PAD_UNIT - 1u) / BUCKET_PAD_UNIT) * BUCKET_PAD_UNIT;
}

uint hist_at(const uint cell, const int cells) {
    return g_bucket_grid[BUCKET_GRID_HIST_REGION * cells + int(cell)];
}

// Kogge-Stone inclusive scan of the per-thread values; the last entry is the block total
uint block_total(const int li, const uint value) {
    // the caller may still be reading the previous block's total out of s_scan
    groupMemoryBarrier(); barrier();
    s_scan[li] = value;
    groupMemoryBarrier(); barrier();
    for (int k = 0; k < 7; ++k) {
        const uint add = (li >= (1 << k)) ? s_scan[li - (1 << k)] : 0u;
        groupMemoryBarrier(); barrier();
        s_scan[li] += add;
        groupMemoryBarrier(); barrier();
    }
    return s_scan[SORT_THREADGROUP_SIZE - 1];
}

void main() {
    const int li = int(gl_LocalInvocationID.x), b = int(gl_WorkGroupID.x);
    const int key_space = g_params.key_space, cells = key_space * NUM_SHADING_BUCKETS;
    const int blocks = (key_space + SORT_BINS_COUNT - 1) / SORT_BINS_COUNT;

    // This bucket's range start = padded extents of every earlier bucket; row_padded is its own
    uint row_base = 0u, row_padded = 0u;
    for (int bb = 0; bb <= b; ++bb) {
        uint sum = 0u;
        for (uint c = uint(bb * key_space) + uint(li); c < uint((bb + 1) * key_space);
             c += SORT_THREADGROUP_SIZE)
            sum += padded_extent(hist_at(c, cells));
        const uint total = block_total(li, sum);

        if (bb < b)
            row_base += total;
        else
            row_padded = total;
    }

    g_bucket_scratch[BUCKET_SCRATCH_OFFSETS_OFF + b] = row_base;
    if (b == NUM_SHADING_BUCKETS - 1)
        g_bucket_scratch[BUCKET_SCRATCH_OFFSETS_OFF + NUM_SHADING_BUCKETS] = row_base + row_padded;
    // A padded row extent is a whole number of 64-lane groups; an empty bucket dispatches nothing
    g_out_indir_args[(7 + b) * 3 + 0] = row_padded / BUCKET_PAD_UNIT;
    g_out_indir_args[(7 + b) * 3 + 1] = 1;
    g_out_indir_args[(7 + b) * 3 + 2] = 1;

    const int row = b * key_space;
    uint base = row_base;
    for (int blk = 0; blk < blocks; ++blk) {
        for (int k = li; k < SORT_BINS_COUNT; k += SORT_THREADGROUP_SIZE) {
            const int col = blk * SORT_BINS_COUNT + k;
            s_pad[k] = col < key_space ? padded_extent(hist_at(uint(row + col), cells)) : 0u;
        }
        groupMemoryBarrier(); barrier();

        // Thread li owns the cell pair 2*li, 2*li+1; Kogge-Stone scan of the pair sums
        const uint tot_lo = s_pad[2 * li], tot_hi = s_pad[2 * li + 1];
        s_scan[li] = tot_lo + tot_hi;
        groupMemoryBarrier(); barrier();
        for (int k = 0; k < 7; ++k) {
            const uint add = (li >= (1 << k)) ? s_scan[li - (1 << k)] : 0u;
            groupMemoryBarrier(); barrier();
            s_scan[li] += add;
            groupMemoryBarrier(); barrier();
        }
        const uint excl = s_scan[li] - (tot_lo + tot_hi);

        for (int k = 2 * li; k < 2 * li + 2; ++k) {
            const int col = blk * SORT_BINS_COUNT + k;
            if (col >= key_space)
                continue;
            const uint cell = uint(row + col);
            const uint cell_base = base + excl + (k == 2 * li + 1 ? tot_lo : 0u);
            // The cursor hands out only the cell's real slots, so the pad tail below stays intact
            g_bucket_grid[BUCKET_GRID_CURSORS_REGION * cells + int(cell)] = cell_base;
            const uint cnt = hist_at(cell, cells);
            for (uint p = cell_base + cnt; p < cell_base + s_pad[k]; ++p)
                g_out_perm[int(p)] = BUCKET_PAD_SLOT;
        }
        base += s_scan[SORT_THREADGROUP_SIZE - 1];
        groupMemoryBarrier(); barrier();
    }
}
