#ifndef BUCKET_COMMON_H
#define BUCKET_COMMON_H

// Shared layout of the bucket scratch buffer (uints), see bucket_key/bucket_scan/bucket_scatter.
// Deliberately does NOT include Constants.inl: TUs that also include types.h would then
// re-declare every constant at GLSL global scope. BUCKET_SCRATCH_BINS must stay >=
// NUM_SHADING_BUCKETS (C++ static_asserts the tie in RendererGPU.h).
const int BUCKET_SCRATCH_COUNTS_OFF = 0;  // 16 histogram bins (bucket id -> count)
const int BUCKET_SCRATCH_OFFSETS_OFF = 16; // 17 exclusive range starts, [16] = grand total
const int BUCKET_SCRATCH_CURSORS_OFF = 33; // 16 scatter cursors
const int BUCKET_SCRATCH_BINS = 16;
const int BUCKET_SCRATCH_SIZE = 49;

#endif // BUCKET_COMMON_H
