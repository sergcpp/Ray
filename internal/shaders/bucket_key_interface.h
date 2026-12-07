#ifndef BUCKET_KEY_INTERFACE_H
#define BUCKET_KEY_INTERFACE_H

#include "_interface_common.h"
#include "bucket_common.h"

INTERFACE_START(BucketKey)

struct Params {
    int counter;                  // counter slot holding the ray count
    float sky_map_spread_angle;   // deferred-sky gate, from Shade::Params
    uint rand_seed;               // mix-chain pick (secondary SKY_LIST variant)
    int iteration;                // rand sample index, from Shade::Params
    int key_space;                // (bucket, key) grid row stride: material count + 1, keys are material indices
    // push_constant blocks stay 16 B multiples
    int _pad0;
    int _pad1;
    int _pad2;
};

const int COUNTERS_BUF_SLOT = 0;
const int HITS_BUF_SLOT = 1;
const int RAYS_BUF_SLOT = 2;
const int SORT_RAY_INDICES_BUF_SLOT = 3;
const int TRI_MATERIALS_BUF_SLOT = 4;
const int MATERIALS_BUF_SLOT = 5;
const int BUCKET_GRID_BUF_SLOT = 6;
const int OUT_KEYS_BUF_SLOT = 7;
const int OUT_SKY_RAYS_BUF_SLOT = 8;
// mix-chain resolution (secondary only): surface prologue inputs + per-slot chain weight
const int MESH_INSTANCES_BUF_SLOT = 9;
const int VERTICES_BUF_SLOT = 10;
const int VTX_INDICES_BUF_SLOT = 11;
const int RANDOM_SEQ_BUF_SLOT = 12;
const int MIX_WEIGHTS_BUF_SLOT = 13;
const int MATERIAL_BUCKETS_BUF_SLOT = 14;

INTERFACE_END

#endif // BUCKET_KEY_INTERFACE_H
