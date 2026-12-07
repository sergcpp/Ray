#ifndef BUCKET_SCATTER_INTERFACE_H
#define BUCKET_SCATTER_INTERFACE_H

#include "_interface_common.h"
#include "bucket_common.h"

INTERFACE_START(BucketScatter)

struct Params {
    int counter;   // counter slot holding the ray count
    int key_space; // (bucket, key) grid row stride (material count + 1), must match the key pass
    int _pad1;
    int _pad2;
};

const int COUNTERS_BUF_SLOT = 0;
const int KEYS_BUF_SLOT = 1;
const int OUT_PERM_BUF_SLOT = 2;
const int BUCKET_GRID_BUF_SLOT = 3;

INTERFACE_END

#endif // BUCKET_SCATTER_INTERFACE_H
