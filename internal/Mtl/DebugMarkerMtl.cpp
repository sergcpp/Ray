#include "DebugMarkerMtl.h"

#include "../../Config.h"
#include "ContextMtl.h"

Ray::Mtl::DebugMarker::DebugMarker([[maybe_unused]] Context *ctx, [[maybe_unused]] CommandBuffer cmd_buf,
                                   [[maybe_unused]] std::string_view name)
    : ctx_(ctx) {
#ifdef RAY_ENABLE_GPU_DEBUG
    if (cmd_buf && ctx->recording_cmd_buf(cmd_buf)) {
        NS::String *label = NS::String::alloc()->init(name.data(), NS::UTF8StringEncoding);
        cmd_buf->pushDebugGroup(label);
        label->release();
        cmd_buf_ = cmd_buf;
    }
#endif
}

void Ray::Mtl::DebugMarker::End() {
#ifdef RAY_ENABLE_GPU_DEBUG
    // the CB may have been committed mid-marker (stage-stats mode): popping a committed
    // CB is an error, so the group is left to close at the CB boundary instead
    if (cmd_buf_ && ctx_->recording_cmd_buf(cmd_buf_)) {
        cmd_buf_->popDebugGroup();
    }
#endif
    cmd_buf_ = nullptr;
}
