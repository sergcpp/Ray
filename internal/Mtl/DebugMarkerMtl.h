#pragma once

#include <string_view>

#include "ApiMtl.h"

namespace Ray::Mtl {
class Context;

// Metal Frame Capture groups on the command buffer, gated by RAY_ENABLE_GPU_DEBUG like VK/DX.
// push and pop must both land on a CB that is still being recorded, so the pair is checked
// against the Context: in stage-stats mode WriteTimestamp rebinds the CB mid-marker.
struct DebugMarker {
    DebugMarker(Context *ctx, CommandBuffer cmd_buf, std::string_view name);
    ~DebugMarker() { End(); }

    void End();

    Context *ctx_ = nullptr;
    CommandBuffer cmd_buf_ = nullptr;
};
} // namespace Ray::Mtl
