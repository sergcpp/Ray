#pragma once

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <dispatch/dispatch.h>

#include "../SmallVector.h"
#include "ApiMtl.h"
#include "MemoryAllocatorMtl.h"

namespace Ray {
class ILog;
struct gpu_device_t;
namespace Mtl {
static const int MaxFramesInFlight = 6;
static const int MaxTimestampQueries = 1024;

// Metal binds ids directly - the type exists only to keep the Dispatch*() signatures
// shared with the VK/DX kernel bodies.
class DescrMultiPoolAlloc;

class Context {
    ILog *log_ = nullptr;
    MTL::Device *device_ = nullptr;
    MTL::CommandQueue *cmd_queue_ = nullptr;
    std::unique_ptr<MemAllocators> default_mem_allocs_;

    bool astc_supported_ = false;
    bool bc_supported_ = false;
    bool bindless_arg_encoder_ok_ = false;
    std::string device_name_;

    // One lazily opened encoder per command buffer: the compute/blit switch replaces VK's
    // barrier + pipeline-bind points (Metal encoders resolve hazards natively).
    MTL::ComputeCommandEncoder *compute_encoder_ = nullptr;
    MTL::BlitCommandEncoder *blit_encoder_ = nullptr;
    MTL::RenderCommandEncoder *render_encoder_ = nullptr;
    CommandBuffer encoded_cmd_buf_ = nullptr;

    // uniform params staging (VK push constants / DX root params analog)
    static const uint32_t UniformRingSize = 1u << 20;
    // one extra ring slot (index MaxFramesInFlight) serves synchronous one-shot CBs, so they
    // never stomp the ring data of an in-flight async render CB
    MTL::Buffer *uniform_ring_[MaxFramesInFlight + 1] = {};
    uint32_t uniform_ring_pos_[MaxFramesInFlight + 1] = {};
    // slot the next record-time CPU write targets: UniformSlice() and the bindless arg table
    int ring_slot_ = MaxFramesInFlight;
    MTL::SamplerState *dummy_sampler_ = nullptr;

  public:
    ~Context();

    bool Init(ILog *log, std::string_view preferred_device, int validation_level);
    void Destroy();

    ILog *log() const { return log_; }
    MTL::Device *device() const { return device_; }
    MTL::CommandQueue *command_queue() const { return cmd_queue_; }

    // per-Context so a device-A sampler can never reach a device-B encoder (multi-renderer safe)
    MTL::SamplerState *dummy_sampler();

    // SceneGPU.h call-shape shims: Metal has no api table / command pools, encoders
    // resolve hazards natively, so these exist only to keep the shared code verbatim.
    const Context &api() const { return *this; }
    MTL::CommandQueue *graphics_queue() const { return cmd_queue_; }
    void *temp_command_pool() const { return nullptr; }

    std::string_view device_name() const { return device_name_; }

    MemAllocators *default_mem_allocs() { return default_mem_allocs_.get(); }
    DescrMultiPoolAlloc *default_descr_alloc() const { return nullptr; }

    bool raytracing_supported() const { return false; } // no RT pipelines; ray queries via ray_query_supported()
    bool ray_query_supported() const { return device_->supportsRaytracing(); }
    bool rgb8_unorm_is_supported() const { return false; } // Metal has no RGB8 pixel format
    bool rgb8_promoted_internally() const { return true; } // ImageMtl/ImageAtlasMtl store RGB8 as RGBA8 at upload
    bool fp16_supported() const { return true; }
    bool int64_supported() const { return true; }
    bool int64_atomics_supported() const {
        return false; // gates spatial_cache_update_compat
    }
    bool subgroup_supported() const { return true; }
    bool subgroup_size_control_supported() const { return false; }

    // ASTC LDR is mandatory on Apple7+ (macOS 11+); BC stays a runtime gate.
    bool astc_supported() const { return astc_supported_; }
    bool bc_supported() const { return bc_supported_; }

    // Metal blits are unfiltered, and atlas mips are separate regions anyway: mips come from
    // ImageAtlas::AllocateMips on CPU - the same path DX takes.
    bool image_blit_supported() const { return false; }

    // Bindless capacity: argument-buffer texture handles are only bound-address limited,
    // so we comfortably clear the renderer's >=16384 bindless gate. Policy choice, not a driver query.
    uint32_t max_sampled_images() const { return 65536u; }

    // spirv-cross emits the device-argument-buffer (Tier 2) form for set-1 bindless arrays
    bool arg_buffers_tier2() const { return device()->argumentBuffersSupport() >= MTL::ArgumentBuffersTier2; }

    // the 64K-texture argument encoder is constructible: without it InitBindlessArray_nolock
    // fails later and the renderer must stay on the atlas path
    bool bindless_arg_encoder_ok() const { return bindless_arg_encoder_ok_; }

    MTL::ComputeCommandEncoder *ComputeEncoder(CommandBuffer cmd_buf);
    MTL::BlitCommandEncoder *BlitEncoder(CommandBuffer cmd_buf);
    MTL::RenderCommandEncoder *RenderEncoder(CommandBuffer cmd_buf, MTL::RenderPassDescriptor *rpd);
    void EndEncoders();

    // Debug markers push/pop on the command buffer and must not message a committed one:
    // stage-stats mode rebinds the CB mid-marker, so markers check the CB is still being recorded.
    // Compared against recording_cb_, not render_cmd_bufs_[backend_frame]: a single-time CB is a
    // perfectly good marker host and is never that buffer (UpdateSpatialCache/ResolveSpatialCache).
    bool recording_cmd_buf(CommandBuffer cb) const { return cb == recording_cb_; }

    // Slot for any GPU-visible table the CPU rewrites while recording (uniform ring, bindless arg
    // table): the frame slot while its render CB is being recorded, else the drained one-shot slot.
    int record_slot() const { return ring_slot_; }

    // VK pipeline-barrier semantics for TransitionResourceStates: Metal B2+ may overlap
    // adjacent dispatches in one encoder, so barriers encode onto the currently open encoder
    MTL::ComputeCommandEncoder *openComputeEncoder() const { return compute_encoder_; }
    static Context *LookupForCommandBuffer(MTL::CommandBuffer *cb);

    // retained until EndSingleTimeCommands; matches the VK/DX helpers the shared scene
    // code calls around one-shot uploads
    // ring_slot_ switches to the sync slot; safe to reset because every sync CB is waited on
    CommandBuffer BeginSingleTimeCommands();
    void EndSingleTimeCommands(CommandBuffer cmd_buf);

    void WaitAllRenderCommands(); // block until every in-flight async CB completed

    // VK-mirrored async render loop: Begin waits the reused slot's completion semaphore,
    // End commits without waiting and rotates backend_frame (VK fence/semaphore analog)
    CommandBuffer BeginRenderCommands();
    void EndRenderCommands(CommandBuffer cmd_buf);

    // CB-window bookkeeping for the stage estimator (see the CbWin comment): every CB that starts
    // recording gets a fresh index, and its completion handler publishes its GPU window against it
    void BeginCbWindow();
    void PushCbWindow(int cb_index, int first_id, int last_id, uint64_t us);

    // MTL::Event chain: the only reliable inter-CB ordering on this driver (FIFO + implicit hazards
    // fail for async-committed CBs). Signal+commit share one lock: values signal in commit order.
    void ChainEventWait(CommandBuffer cb);
    void ChainEventSignalAndCommit(CommandBuffer cb);

    MTL::Buffer *UniformSlice(uint32_t size, uint32_t &out_offset); // writes into ring_slot_

    // Stage-stats mode: a start/end pair becomes its own command buffer (cb is rebound, hence the
    // reference), so the stage's duration is that CB's real GPUStartTime..GPUEndTime window.
    int WriteTimestamp(CommandBuffer &cmd_buf, bool start);
    uint64_t GetTimestampIntervalDurationUs(int query_start, int query_end) const;

    bool stage_stats_enabled() const { return stage_stats_; }

    bool ReadbackTimestampQueries(int i);
    void DestroyDeferredResources(int i);

    int backend_frame = 0;
    bool render_finished_semaphore_is_set[MaxFramesInFlight] = {};

    // per-slot in-flight CB + completion semaphore (VK draw_cmd_bufs_/in_flight_fences_ analog);
    // a single queue is FIFO, so the fence and the render-finished semaphore collapse into one.
    // VK/DX read this to decide whether to reset queries; MTL resets unconditionally in
    // BeginRenderCommands, so the writes here (and from the shared set_command_buffer) are dead state.
    bool frame_cpu_synced[MaxFramesInFlight] = {};

    // Coarse stage timestamps: AGX has no dispatch-boundary counter sampling (see AGENTS.md), so
    // WriteTimestamp records CPU times and every committed CB reports its real GPUStartTime..GPUEndTime
    // window. An interval [q0,q1] maps to the CBs recorded between its two stamps (one queue, so CB
    // commit order is stamp order) and sums their windows, prorating the two boundary CBs by the
    // stamp times that fall inside them. A stage sharing one CB with its neighbours (the render pass)
    // gets its recording-span share of that CB; a stage with a CB per pass (the 16-pass UNet denoise)
    // gets their exact sum. Attribution is by CB, not by when the completion handler ran - that is
    // what makes the denoise passes, whose GPU work lands long after they were recorded, measurable.
    struct CbWin {
        int cb_index;          // absolute CB index, matches the ts_cb_ entries
        int first_id, last_id; // stamps recorded into the CB, -1 when it carried none
        uint64_t us;
    };
    // The window must outlast the gap between a frame's stamps and the stats read that asks about
    // them: the render-stage stamps are read ~MaxFramesInFlight frames late. Measured ~18 CBs per
    // frame (1 render + 16 UNet denoise passes + a sync CB), so 512 is ~28 frames of margin.
    static constexpr int CbWinHistory = 512;
    // Stamp ids are absolute counters; ts_cpu_/ts_cb_ keep only the tail from ts_id_base_ (trimmed to
    // the retained CB windows), so an unbounded run cannot grow them and no in-flight interval is dropped.
    // cur_cb_/cb_first_id_/cb_last_id_ (and sync_segs_, ring_slot_) are single-instance recording
    // state: a single-time CB opened while a render CB is being recorded would clobber it. Recording
    // is serialized today (scene edits on the loader thread, rendering on the main thread) - the same
    // assumption the event chain and the uniform ring make (§3.2/§3.4 of the review).
    int ts_id_base_ = 0;
    std::vector<uint64_t> ts_cpu_ = {};
    std::vector<int> ts_cb_ = {}; // CB each stamp was written into, parallel to ts_cpu_
    int cb_counter_ = 0;          // absolute CB index, never reused
    int cur_cb_ = 0;              // CB the stamps are currently recorded into
    int cb_first_id_ = -1;        // first/last stamp recorded into cur_cb_
    int cb_last_id_ = -1;
    // pushed from CB completion-handler threads; a single FIFO queue means that is commit order
    std::deque<CbWin> cb_wins_;
    mutable std::mutex cb_win_mtx_;
    // The denoise pair cannot live in the per-slot timestamp arrays: each pass of the multi-pass
    // overload is its own Begin/End pair and rotates the slot, so [0] and [1] never meet.
    int denoise_id_[2] = {-1, -1};

    // Stage-stats mode: a timed stage gets its own command buffer, so its duration is that CB's real
    // GPUStartTime..GPUEndTime window (counter sampling is unusable here, see AGENTS.md). Segment ids
    // are tagged so GetTimestampIntervalDurationUs can tell them from estimator intervals; the window
    // is written by the CB's completion handler with a generation stamp, so a handler that has not
    // run yet reads 0 instead of a stale frame's number.
    static constexpr int SegIdTag = 1 << 30;
    static constexpr int SegWinSlots =
        4096; // ids never repeat, so a slot collision needs 4096 segs between write and read
    bool stage_stats_ = false;
    int seg_counter_ = 0;     // absolute segment index, never reused
    int cur_seg_ = -1;        // stage the current CB belongs to, -1 for an untimed gap CB
    int open_stage_seg_ = -1; // stage whose end stamp has not arrived yet, may continue on later CBs
    bool gap_cb_ = true;      // current CB has carried no timed stage yet
    std::atomic<uint64_t> seg_win_[SegWinSlots] = {};
    std::atomic<int> seg_gen_[SegWinSlots] = {};
    std::vector<int> sync_segs_; // segments opened inside the current single-time CB

    CommandBuffer OpenChainedCB(); // end encoders, new chained+registered CB
    void CommitSegmentCB(CommandBuffer cb, int seg_id);
    int next_seg_id(); // the only place seg_counter_ advances: keeps the id-space restart universal

    // The CB currently being recorded (render or single-time). The "am I mid-frame" probes must use
    // this and not encoded_cmd_buf_: no encoder is open at the head of a frame or between a
    // stage-stats segment commit and that stage's first dispatch.
    CommandBuffer recording_cb_ = nullptr;

    CommandBuffer render_cmd_bufs_[MaxFramesInFlight] = {};
    dispatch_semaphore_t semaphores_[MaxFramesInFlight] = {};
    // VK render_finished_semaphore(prev_frame) analog, but EVERY CB (render + one-shot sync)
    // joins this monotonic chain: measured here, FIFO alone lets async CBs overlap silently
    MTL::Event *frame_event_ = nullptr;
    uint64_t frame_event_value_ = 0;
    std::mutex frame_event_mtx_; // sync-CB paths record from worker threads

    // VK-mirrored call-site drains only: Metal frees happen immediately (ObjC refcounting
    // keeps in-flight CBs' resources alive), these vectors stay empty
    std::vector<MTL::Buffer *> bufs_to_destroy[MaxFramesInFlight];
    std::vector<MTL::Texture *> images_to_destroy[MaxFramesInFlight];
    std::vector<MTL::SamplerState *> samplers_to_destroy[MaxFramesInFlight];

    // Heap-range reuse vs in-flight CBs: refcounting keeps a freed resource's storage alive for the
    // CBs that bound it, but its placement offset returns to FreelistAlloc at once and can be
    // re-handed to a new allocation aliasing a range an async CB is still reading. Park the block
    // until the newest CB that could reference it has retired.
    void DeferPoolFree(MemAllocation &&alloc);
    void ReleaseDeferredPoolFrees(int slot);
    std::vector<MemAllocation> deferred_pool_frees_[MaxFramesInFlight];
    std::mutex pool_free_mtx_;

    static int QueryAvailableDevices(ILog *log, gpu_device_t out_devices[], int capacity);
};

// SceneGPU.h call-shape shims (same names as the VK/DX helpers, Metal params elided);
// ContextMtl.h is the common include of all shared GPU storage headers, mirroring ContextVK.h
inline CommandBuffer BegSingleTimeCommands(const Context &ctx, MTL::Device *, void *) {
    return const_cast<Context &>(ctx).BeginSingleTimeCommands();
}
inline void EndSingleTimeCommands(const Context &ctx, MTL::Device *, MTL::CommandQueue *, CommandBuffer cmd_buf,
                                  void *) {
    const_cast<Context &>(ctx).EndSingleTimeCommands(cmd_buf);
}
inline void InsertReadbackMemoryBarrier(const Context &, CommandBuffer) {} // encoders order hazards

} // namespace Mtl
} // namespace Ray
