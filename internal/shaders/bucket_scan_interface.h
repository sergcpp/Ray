#ifndef BUCKET_SCAN_INTERFACE_H
#define BUCKET_SCAN_INTERFACE_H

#include "_interface_common.h"
#include "bucket_common.h"

INTERFACE_START(BucketScan)

struct Params {
    int key_space; // (bucket, key) grid row stride (material count + 1), must match the key pass
    // push_constant blocks stay 16 B multiples
    int _pad0;
    int _pad1;
    int _pad2;
};

const int BUCKET_SCRATCH_BUF_SLOT = 0;
const int OUT_INDIR_ARGS_SLOT = 1;
const int BUCKET_GRID_BUF_SLOT = 2;
const int OUT_PERM_BUF_SLOT = 3;

INTERFACE_END

#endif // BUCKET_SCAN_INTERFACE_H
