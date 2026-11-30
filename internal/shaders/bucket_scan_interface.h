#ifndef BUCKET_SCAN_INTERFACE_H
#define BUCKET_SCAN_INTERFACE_H

#include "_interface_common.h"
#include "bucket_common.h"

INTERFACE_START(BucketScan)

const int BUCKET_SCRATCH_BUF_SLOT = 0;
const int OUT_INDIR_ARGS_SLOT = 1;

INTERFACE_END

#endif // BUCKET_SCAN_INTERFACE_H
