#ifndef BUCKET_COMMON_H
#define BUCKET_COMMON_H

// Shared layout of the bucket partition, see bucket_key/bucket_scan/bucket_scatter. Same contract as
// the CPU's Ref::BuildBucketPermutation: the key counts into a per-(bucket, key) grid, the scan turns
// the counts into padded range offsets + scatter cursors + the perm pad tail, the scatter scatters.
// Deliberately does NOT include Constants.inl: TUs that also include types.h would then
// re-declare every constant at GLSL global scope. RendererGPU.h static_asserts that
// BUCKET_SCRATCH_SIZE == NUM_SHADING_BUCKETS + 1.
const int BUCKET_SCRATCH_OFFSETS_OFF = 0; // exclusive range starts, [NUM_SHADING_BUCKETS] = grand total
const int BUCKET_SCRATCH_SIZE = 12; // NUM_SHADING_BUCKETS + 1 offsets; the tie is C++-asserted

// g_bucket_grid: two regions of `cells = NUM_SHADING_BUCKETS * key_space` uints. The key pass counts
// into HIST, the scan reads it and seeds CURSORS with each cell's absolute base, the scatter atomicAdds
// the cursors and clears HIST for the next pass (cells it touched only - an untouched cell is already
// zero). CURSORS must stay a separate region: the scan's row prefix stays live while the scatter runs.
const int BUCKET_GRID_HIST_REGION = 0;
const int BUCKET_GRID_CURSORS_REGION = 1;

// Pad unit >= every wave size (8/16/32/64) and == the shade's 64-lane group, so one aligned group
// never straddles a cell. Pads carry BUCKET_PAD_SLOT in the perm and the shade returns at entry.
const uint BUCKET_PAD_UNIT = 64u;
const uint BUCKET_PAD_SLOT = 0xffffffffu;

#endif // BUCKET_COMMON_H
