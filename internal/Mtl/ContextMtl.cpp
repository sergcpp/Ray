#include "ContextMtl.h"

#include <cassert>
#include <chrono>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "../../Log.h"
#include "../../Types.h"

namespace Ray::Mtl {
static std::mutex g_cb_registry_mtx;
static std::unordered_map<MTL::CommandBuffer *, Context *> g_cb_registry;

Context *Context::LookupForCommandBuffer(MTL::CommandBuffer *cb) {
    const std::lock_guard<std::mutex> _(g_cb_registry_mtx);
    const auto it = g_cb_registry.find(cb);
    return it != g_cb_registry.end() ? it->second : nullptr;
}

Context::~Context() { Destroy(); }

// build+drop the 64K-texture arg encoder+table: the same calls InitBindlessArray_nolock makes,
// probed at Init so use_bindless_ can be decided before any bindless state exists
static bool ProbeBindlessArgEncoder(MTL::Device *device, const uint32_t array_length) {
    MTL::ArgumentDescriptor *arg_desc = MTL::ArgumentDescriptor::alloc()->init();
    arg_desc->setIndex(0);
    arg_desc->setDataType(MTL::DataType::DataTypeTexture);
    arg_desc->setTextureType(MTL::TextureType::TextureType2D);
    arg_desc->setArrayLength(array_length);
    arg_desc->setAccess(MTL::BindingAccess::BindingAccessReadOnly);

    NS::Object *objs[] = {arg_desc};
    NS::Array *args = NS::Array::alloc()->init(objs, 1);
    MTL::ArgumentEncoder *encoder = device->newArgumentEncoder(args);
    args->release();
    arg_desc->release();
    if (!encoder) {
        return false;
    }
    MTL::Buffer *arg_buf = device->newBuffer(encoder->encodedLength(), MTL::ResourceStorageModeShared);
    encoder->release();
    if (!arg_buf) {
        return false;
    }
    arg_buf->release();
    return true;
}

bool Context::Init(ILog *log, std::string_view preferred_device, const int) {
    log_ = log; // Metal validation (frame capture / shader warnings) not wired up yet

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();

    NS::Array *devices = MTL::CopyAllDevices();
    if (!devices || devices->count() == 0) {
        if (devices) {
            devices->release();
        }
        MTL::Device *def = MTL::CreateSystemDefaultDevice(); // +1: owned by us
        if (def) {
            const NS::Object *objs[] = {def};
            devices = NS::Array::alloc()->init(objs, 1);
            def->release();
        } else {
            devices = NS::Array::alloc()->init();
        }
    }

    device_ = nullptr;
    if (!preferred_device.empty()) {
        NS::String *wanted = NS::String::string(std::string(preferred_device).c_str(), NS::UTF8StringEncoding);
        for (NS::UInteger i = 0; i < devices->count(); i++) {
            MTL::Device *dev = static_cast<MTL::Device *>(devices->object(i));
            if (dev->name()->rangeOfString(wanted, NS::CaseInsensitiveSearch).location != NS::NotFound) {
                device_ = dev->retain();
                break;
            }
        }
    }
    if (!device_ && !preferred_device.empty()) {
        log->Warning("No Metal device matching \"%s\", falling back to the default Metal device",
                     std::string(preferred_device).c_str());
    }
    if (!device_ && devices->count() > 0) {
        MTL::Device *def = MTL::CreateSystemDefaultDevice();
        device_ = def ? def : static_cast<MTL::Device *>(devices->object(0))->retain();
    }
    devices->release();

    if (!device_) {
        log->Error("Failed to find a Metal-capable device!");
        pool->release();
        return false;
    }

    cmd_queue_ = device_->newCommandQueue();
    if (!cmd_queue_) {
        log->Error("Failed to create Metal command queue!");
        device_->release();
        device_ = nullptr;
        pool->release();
        return false;
    }

    astc_supported_ = device_->supportsFamily(MTL::GPUFamilyApple7); // ASTC LDR is native on Apple7+
    bc_supported_ = device_->supportsBCTextureCompression();

    if (!device_->supportsCounterSampling(MTL::CounterSamplingPointAtDispatchBoundary))
        log_->Info("MTL: no dispatch-boundary counter sampling on this GPU - stage timings are CPU stamps "
                   "scaled over command-buffer GPU windows");
#ifdef RAY_MTL_STAGE_STATS // diagnostic build only: one command buffer per timed stage
    stage_stats_ = true;
    log_->Info("MTL: stage-stats mode - each stage is its own command buffer");
#endif

    bindless_arg_encoder_ok_ = ProbeBindlessArgEncoder(device_, max_sampled_images());

    default_mem_allocs_ =
        std::make_unique<MemAllocators>("Default Allocs", this, 32 * 1024 * 1024 /* initial_pool_size */,
                                        1.5f /* growth_factor */, 128 * 1024 * 1024 /* max_pool_size */);

    device_name_ = device_->name()->utf8String();
    log->Info("Metal device: %s (recommendedMaxWorkingSetSize %llu MB, ASTC %i, BC %i)", device_->name()->utf8String(),
              device_->recommendedMaxWorkingSetSize() >> 20, int(astc_supported_), int(bc_supported_));

    pool->release();
    return true;
}

void Context::Destroy() {
    EndEncoders();
    WaitAllRenderCommands();
    if (cmd_queue_) {
        // one-shot empty buffer to drain the pipe; commandBuffer() returns a +0 accessor
        // object - own it before the pool drains, symmetric with BeginSingleTimeCommands
        NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
        MTL::CommandBuffer *cb = cmd_queue_->commandBuffer();
        cb->retain();
        pool->release();
        cb->commit();
        cb->waitUntilCompleted();
        cb->release();
    }

    for (int i = 0; i < MaxFramesInFlight; i++) {
        DestroyDeferredResources(i);
        ReleaseDeferredPoolFrees(i); // every CB is waited above, so parked ranges are safe to return
        if (render_cmd_bufs_[i]) {
            render_cmd_bufs_[i]->release();
            render_cmd_bufs_[i] = nullptr;
        }
        if (semaphores_[i]) {
            dispatch_release(semaphores_[i]);
            semaphores_[i] = nullptr;
        }
    }
    recording_cb_ = nullptr; // every CB is released above: markers must not compare against a freed one

    if (frame_event_) {
        frame_event_->release();
        frame_event_ = nullptr;
    }
    frame_event_value_ = 0;

    for (int i = 0; i <= MaxFramesInFlight; i++) { // +1: the sync uniform ring slot
        if (uniform_ring_[i]) {
            uniform_ring_[i]->release();
            uniform_ring_[i] = nullptr;
        }
        uniform_ring_pos_[i] = 0;
    }
    ring_slot_ = MaxFramesInFlight;

    if (dummy_sampler_) {
        dummy_sampler_->release();
        dummy_sampler_ = nullptr;
    }

    default_mem_allocs_ = {};
    if (cmd_queue_) {
        cmd_queue_->release();
        cmd_queue_ = nullptr;
    }
    if (device_) {
        device_->release();
        device_ = nullptr;
    }
    log_ = nullptr;
}

// CommandBuffer encoder factories return +0 (autoreleased) ObjC objects, but we hold them
// until EndEncoders: take an owning ref before the autorelease pool drains, else the later
// release() over-frees and the stale pool entry SIGSEGVs on worker-thread exit.
template <typename F> static auto *OwnedEncoder(F &&create) {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    auto *enc = create();
    if (enc) {
        enc->retain();
    }
    pool->release();
    return enc;
}

MTL::ComputeCommandEncoder *Context::ComputeEncoder(const CommandBuffer cmd_buf) {
    if (encoded_cmd_buf_ != cmd_buf) {
        EndEncoders();
    }
    encoded_cmd_buf_ = cmd_buf;

    if (blit_encoder_) {
        blit_encoder_->endEncoding();
        blit_encoder_->release();
        blit_encoder_ = nullptr;
    }
    if (render_encoder_) {
        render_encoder_->endEncoding();
        render_encoder_->release();
        render_encoder_ = nullptr;
    }
    if (!compute_encoder_) {
        compute_encoder_ = OwnedEncoder([&] { return cmd_buf->computeCommandEncoder(); });
    }
    return compute_encoder_;
}

MTL::BlitCommandEncoder *Context::BlitEncoder(const CommandBuffer cmd_buf) {
    if (encoded_cmd_buf_ != cmd_buf) {
        EndEncoders();
    }
    encoded_cmd_buf_ = cmd_buf;

    if (compute_encoder_) {
        compute_encoder_->endEncoding();
        compute_encoder_->release();
        compute_encoder_ = nullptr;
    }
    if (render_encoder_) {
        render_encoder_->endEncoding();
        render_encoder_->release();
        render_encoder_ = nullptr;
    }
    if (!blit_encoder_) {
        blit_encoder_ = OwnedEncoder([&] { return cmd_buf->blitCommandEncoder(); });
    }
    return blit_encoder_;
}

// Draw-free render pass: the attachment load action is Metal's only clear primitive
// (fillTexture was removed with Metal 3, and clearColorUI is not in the metal-cpp binding).
MTL::RenderCommandEncoder *Context::RenderEncoder(const CommandBuffer cmd_buf, MTL::RenderPassDescriptor *rpd) {
    if (encoded_cmd_buf_ != cmd_buf) {
        EndEncoders();
    }
    encoded_cmd_buf_ = cmd_buf;

    if (compute_encoder_) {
        compute_encoder_->endEncoding();
        compute_encoder_->release();
        compute_encoder_ = nullptr;
    }
    if (blit_encoder_) {
        blit_encoder_->endEncoding();
        blit_encoder_->release();
        blit_encoder_ = nullptr;
    }
    if (render_encoder_) {
        // an encoder is bound to the rpd it was created with: each clear pass needs its own
        render_encoder_->endEncoding();
        render_encoder_->release();
        render_encoder_ = nullptr;
    }
    render_encoder_ = OwnedEncoder([&] { return cmd_buf->renderCommandEncoder(rpd); });
    return render_encoder_;
}

void Context::EndEncoders() {
    if (compute_encoder_) {
        compute_encoder_->endEncoding();
        compute_encoder_->release();
        compute_encoder_ = nullptr;
    }
    if (blit_encoder_) {
        blit_encoder_->endEncoding();
        blit_encoder_->release();
        blit_encoder_ = nullptr;
    }
    if (render_encoder_) {
        render_encoder_->endEncoding();
        render_encoder_->release();
        render_encoder_ = nullptr;
    }
    encoded_cmd_buf_ = nullptr;
}

void Context::ChainEventWait(CommandBuffer cb) {
    const std::lock_guard<std::mutex> _(frame_event_mtx_);
    if (!frame_event_) {
        frame_event_ = device_->newEvent();
    }
    if (frame_event_value_ > 0) {
        cb->encodeWait(frame_event_, frame_event_value_);
    }
}

void Context::ChainEventSignalAndCommit(CommandBuffer cb) {
    // signal value and commit under one lock: signal order == commit order, so the monotonic
    // event value can never go backwards with concurrent recorders
    const std::lock_guard<std::mutex> _(frame_event_mtx_);
    if (!frame_event_) {
        frame_event_ = device_->newEvent();
    }
    cb->encodeSignalEvent(frame_event_, ++frame_event_value_);
    cb->commit();
}

CommandBuffer Context::BeginSingleTimeCommands() {
    ring_slot_ = MaxFramesInFlight;    // sync slot: no async CB references it, and the previous
    uniform_ring_pos_[ring_slot_] = 0; // sync CB already completed (End waits), so reuse is safe
    sync_segs_.clear();                // timed stages inside this CB all share its window
    BeginCbWindow();
    // Metal requires an autorelease pool around command-buffer creation (callers are
    // worker threads); the returned buffer is owned by our retain until End
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    CommandBuffer cmd_buf = cmd_queue_->commandBuffer();
    cmd_buf->retain(); // held until EndSingleTimeCommands, mirrors the VK/DX helper lifetimes
    pool->release();
    recording_cb_ = cmd_buf;
    ChainEventWait(cmd_buf); // sync CBs join the event chain: FIFO alone does not order them
    {
        const std::lock_guard<std::mutex> _(g_cb_registry_mtx);
        g_cb_registry[cmd_buf] = this; // lets TransitionResourceStates find the encoder owner
    }
    return cmd_buf;
}

void Context::EndSingleTimeCommands(CommandBuffer cmd_buf) {
    const int cb = cur_cb_, cb_first = cb_first_id_, cb_last = cb_last_id_;
    {
        const std::lock_guard<std::mutex> _(g_cb_registry_mtx);
        g_cb_registry.erase(cmd_buf);
    }
    EndEncoders();
    ChainEventSignalAndCommit(cmd_buf);
    recording_cb_ = nullptr;
    cmd_buf->waitUntilCompleted();
    const CFTimeInterval gs = cmd_buf->GPUStartTime(), ge = cmd_buf->GPUEndTime(); // 0 when n/a
    if (gs > 0.0 && ge > gs) {
        const uint64_t us = uint64_t((ge - gs) * 1e6);
        PushCbWindow(cb, cb_first, cb_last, us);
        for (const int seg : sync_segs_) { // waitUntilCompleted already ran, so the window is final
            const size_t slot = size_t(seg) & (SegWinSlots - 1);
            seg_win_[slot].store(us, std::memory_order_relaxed);
            seg_gen_[slot].store(seg, std::memory_order_release);
        }
    }
    sync_segs_.clear();
    if (NS::Error *err = cmd_buf->error()) {
        log_->Error("Metal command buffer error: %s", err->localizedDescription()->utf8String());
    }
    cmd_buf->release();
}

CommandBuffer Context::OpenChainedCB() {
    const int i = backend_frame;
    EndEncoders(); // a CB cannot be committed with an encoder still open on it
    BeginCbWindow();

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    CommandBuffer cmd_buf = cmd_queue_->commandBuffer();
    cmd_buf->retain();
    pool->release();
    recording_cb_ = cmd_buf;

    ChainEventWait(cmd_buf); // GPU-side wait for the previous chained CB (VK semaphore analog)

    // Metal keeps a committed CB alive until it retires, and the slot semaphore on the frame's
    // last CB gates the whole chain, so the previous CB of this slot can drop our ref now
    if (render_cmd_bufs_[i]) {
        render_cmd_bufs_[i]->release();
    }
    render_cmd_bufs_[i] = cmd_buf;

    {
        const std::lock_guard<std::mutex> _(g_cb_registry_mtx);
        g_cb_registry[cmd_buf] = this;
    }
    gap_cb_ = true;
    return cmd_buf;
}

void Context::CommitSegmentCB(CommandBuffer cb, const int seg_id) {
    const int cb_index = cur_cb_, cb_first = cb_first_id_, cb_last = cb_last_id_;
    EndEncoders();
    cb->addCompletedHandler([this, seg_id, cb_index, cb_first, cb_last](MTL::CommandBuffer *done) {
        if (NS::Error *err = done->error()) {
            log_->Error("Metal command buffer error: %s", err->localizedDescription()->utf8String());
        }
        const CFTimeInterval gs = done->GPUStartTime(), ge = done->GPUEndTime(); // 0 when n/a
        if (gs > 0.0 && ge > gs) {
            const uint64_t us = uint64_t((ge - gs) * 1e6);
            const size_t slot = size_t(seg_id) & (SegWinSlots - 1);
            PushCbWindow(cb_index, cb_first, cb_last, us);
            seg_win_[slot].store(us, std::memory_order_relaxed);
            seg_gen_[slot].store(seg_id, std::memory_order_release); // publish after the value
        }
    });
    {
        const std::lock_guard<std::mutex> _(g_cb_registry_mtx);
        g_cb_registry.erase(cb);
    }
    ChainEventSignalAndCommit(cb);
    recording_cb_ = nullptr; // the caller rebinds to a fresh CB from OpenChainedCB
}

CommandBuffer Context::BeginRenderCommands() {
    const int i = backend_frame;
    ReadbackTimestampQueries(i); // also retires the slot: waits its previous CB's semaphore
    ReleaseDeferredPoolFrees(i); // that CB is done, so its freed heap ranges may be re-used
    DestroyDeferredResources(i);
    ring_slot_ = i;
    uniform_ring_pos_[i] = 0; // safe now: the GPU finished every CB that referenced this slot's ring data

    cur_seg_ = -1; // the frame opens on an untimed gap CB; the first stage adopts it
    // A denoise series is the only stage that legitimately spans Begin/End pairs: while it runs, its
    // pass-0 start id is newer than the last pass-15 end id. Any other stage still open here lost its
    // end stamp (an early-out skipping one WriteTimestamp pair), and would tag every later frame's
    // tail CB as a fresh segment.
    if (denoise_id_[0] < denoise_id_[1]) {
        open_stage_seg_ = -1;
    }
    return OpenChainedCB();
}

void Context::EndRenderCommands(CommandBuffer cmd_buf) {
    const int i = backend_frame;
    const int cb_index = cur_cb_, cb_first = cb_first_id_, cb_last = cb_last_id_;
    // an unbalanced pair leaves the trailing CB as a timed segment; a stage still open from an
    // earlier CB (multi-pass denoise) gets its own seg id so the interval's seg range covers it
    const int tail_seg = cur_seg_ >= 0 ? cur_seg_ : (open_stage_seg_ >= 0 ? next_seg_id() : -1);
    cur_seg_ = -1;
    gap_cb_ = true;
    {
        const std::lock_guard<std::mutex> _(g_cb_registry_mtx);
        g_cb_registry.erase(cmd_buf);
    }
    EndEncoders();

    if (!semaphores_[i]) {
        semaphores_[i] = dispatch_semaphore_create(0);
    }
    // the handler always runs (also on CB error), Context outlives it: Destroy waits every slot
    cmd_buf->addCompletedHandler(
        [this, sem = semaphores_[i], tail_seg, cb_index, cb_first, cb_last](MTL::CommandBuffer *done) {
            if (NS::Error *err = done->error()) {
                log_->Error("Metal command buffer error: %s", err->localizedDescription()->utf8String());
            }
            const CFTimeInterval gs = done->GPUStartTime(), ge = done->GPUEndTime(); // 0 when n/a
            if (gs > 0.0 && ge > gs) {
                const uint64_t us = uint64_t((ge - gs) * 1e6);
                PushCbWindow(cb_index, cb_first, cb_last, us);
                if (tail_seg >= 0) {
                    const size_t slot = size_t(tail_seg) & (SegWinSlots - 1);
                    seg_win_[slot].store(us, std::memory_order_relaxed);
                    seg_gen_[slot].store(tail_seg, std::memory_order_release);
                }
            }
            dispatch_semaphore_signal(sem);
        });

    ChainEventSignalAndCommit(cmd_buf); // no waitUntilCompleted: the handler signals the slot semaphore
    recording_cb_ = nullptr;

    // MTL never reads frame_cpu_synced (the query reset is unconditional), this keeps the shared
    // set_command_buffer's state consistent with the slot
    frame_cpu_synced[i] = false;
    render_finished_semaphore_is_set[i] = true;
    backend_frame = (backend_frame + 1) % MaxFramesInFlight;
}

MTL::SamplerState *Context::dummy_sampler() {
    if (!dummy_sampler_) {
        MTL::SamplerDescriptor *desc = MTL::SamplerDescriptor::alloc()->init();
        dummy_sampler_ = device_->newSamplerState(desc);
        desc->release();
    }
    return dummy_sampler_;
}

MTL::Buffer *Context::UniformSlice(const uint32_t size, uint32_t &out_offset) {
    const int i = ring_slot_;
    if (!uniform_ring_[i]) {
        uniform_ring_[i] = device_->newBuffer(UniformRingSize, MTL::StorageModeShared);
    }

    const uint32_t pos = (uniform_ring_pos_[i] + 255u) & ~255u;
    if (pos + size > UniformRingSize) {
        log()->Error("Uniform params ring overflow (frame %d)", i);
        return nullptr;
    }
    uniform_ring_pos_[i] = pos + size;
    out_offset = pos;
    return uniform_ring_[i];
}

void Context::WaitAllRenderCommands() {
    for (int i = 0; i < MaxFramesInFlight; i++) {
        if (render_finished_semaphore_is_set[i]) {
            dispatch_semaphore_wait(semaphores_[i], DISPATCH_TIME_FOREVER);
            render_finished_semaphore_is_set[i] = false;
        }
    }
}

static uint64_t NowUs() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

int Context::next_seg_id() {
    if (seg_counter_ >= (1 << 29)) { // id space restart: drop the ring so old windows cannot match new ids. Every id
                                     // comes through here, so no allocation can overflow 2*seg into the SegIdTag bit
        seg_counter_ = 0;
        for (int i = 0; i != SegWinSlots; ++i) {
            seg_gen_[i].store(-1, std::memory_order_relaxed);
        }
    }
    return ++seg_counter_;
}

int Context::WriteTimestamp(CommandBuffer &cmd_buf, const bool start) {
    if (stage_stats_ && cmd_buf == render_cmd_bufs_[backend_frame]) { // one CB per timed stage
        if (start) {
            if (!gap_cb_) { // back-to-back stages with no untimed work between: close, then open
                CommitSegmentCB(cmd_buf, cur_seg_);
                cmd_buf = OpenChainedCB();
            }
            cur_seg_ = next_seg_id();
            open_stage_seg_ = cur_seg_;
            gap_cb_ = false;
            return SegIdTag | (2 * cur_seg_);
        }
        // The interval covers every timed CB opened since its start: a pair whose end lands on a
        // later CB (multi-pass denoise) spans several segments, and untimed gap CBs are not counted.
        if (cur_seg_ >= 0) { // the end call is on the stage's own CB: close it and open the next gap
            const int seg = cur_seg_;
            CommitSegmentCB(cmd_buf, seg);
            cmd_buf = OpenChainedCB();
            cur_seg_ = -1;
            open_stage_seg_ = -1;
            return SegIdTag | (2 * seg + 1);
        }
        if (open_stage_seg_ < 0) { // no start on this or any earlier CB: "no data", not the last id
            return -1;
        }
        const int seg = next_seg_id(); // the stage continued onto this CB: tag it before closing
        CommitSegmentCB(cmd_buf, seg);
        cmd_buf = OpenChainedCB();
        open_stage_seg_ = -1;
        return SegIdTag | (2 * seg + 1);
    }
    if (stage_stats_) { // a single-time CB is drained as a whole: its window is the stage window
        if (start) {
            sync_segs_.push_back(next_seg_id());
            return SegIdTag | (2 * sync_segs_.back());
        }
        if (sync_segs_.empty()) {
            return -1;
        }
        const int seg = sync_segs_.back();
        sync_segs_.pop_back();
        return SegIdTag | (2 * seg + 1);
    }

    // CPU stamps (see the ts_cpu_ comment in the header); ids are absolute, the vectors keep only
    // the tail from ts_id_base_ (trimmed in ReadbackTimestampQueries)
    const uint64_t now = NowUs();
    const int id = ts_id_base_ + int(ts_cpu_.size());
    ts_cpu_.push_back(now);
    ts_cb_.push_back(cur_cb_);
    if (cb_first_id_ < 0) {
        cb_first_id_ = id;
    }
    cb_last_id_ = id;
    return id;
}

void Context::BeginCbWindow() {
    // Recording is single-threaded (the same assumption the uniform ring's ring_slot_ makes)
    cur_cb_ = ++cb_counter_;
    cb_first_id_ = cb_last_id_ = -1;
}

void Context::PushCbWindow(const int cb_index, const int first_id, const int last_id, const uint64_t us) {
    const std::lock_guard<std::mutex> _(cb_win_mtx_);
    // Metal does not order completion handlers, and a single-time CB publishes its window from the
    // caller after waitUntilCompleted, so keep the deque sorted by cb_index: the trim then drops
    // exactly the oldest CBs and ts_id_base_ stays below every retained window's first_id.
    auto it = cb_wins_.end();
    while (it != cb_wins_.begin() && it[-1].cb_index > cb_index) {
        --it;
    }
    cb_wins_.insert(it, {cb_index, first_id, last_id, us});
}

uint64_t Context::GetTimestampIntervalDurationUs(const int query_start, const int query_end) const {
    if (query_start < 0 || query_end < 0 || query_end < query_start) {
        return 0;
    }
    if ((query_start & SegIdTag) != 0 && (query_end & SegIdTag) != 0) {
        const int seg_lo = (query_start & ~SegIdTag) / 2;
        const int seg_hi = (query_end & ~SegIdTag) / 2;
        uint64_t total = 0;
        for (int seg = seg_lo; seg <= seg_hi; seg++) {
            const size_t slot = size_t(seg) & (SegWinSlots - 1);
            // the generation stamp tells a stale ring slot from this segment's own window, and a
            // handler that has not run yet reports the whole interval as 0 rather than a partial sum
            if (seg_gen_[slot].load(std::memory_order_acquire) != seg) {
                return 0;
            }
            total += seg_win_[slot].load(std::memory_order_relaxed);
        }
        return total;
    }
    if (query_start < ts_id_base_ || size_t(query_end - ts_id_base_) >= ts_cpu_.size()) {
        return 0; // stamps older than the retained tail: report nothing rather than a wrong span
    }
    const size_t i0 = size_t(query_start - ts_id_base_), i1 = size_t(query_end - ts_id_base_);
    const int cb_lo = ts_cb_[i0], cb_hi = ts_cb_[i1];
    const uint64_t t_lo = ts_cpu_[i0], t_hi = ts_cpu_[i1];

    const std::lock_guard<std::mutex> _(cb_win_mtx_);
    uint64_t total = 0;
    for (const CbWin &w : cb_wins_) {
        if (w.us == 0 || w.cb_index < cb_lo || w.cb_index > cb_hi) {
            continue;
        }
        if (w.cb_index > cb_lo && w.cb_index < cb_hi) { // fully inside the interval: whole window
            total += w.us;
            continue;
        }
        // a boundary CB is split by the stamp times it carries; one that carried a single stamp
        // (a denoise pass) cannot be split, so the interval that touches it owns it whole
        if (w.first_id < ts_id_base_ || w.last_id <= w.first_id || size_t(w.last_id - ts_id_base_) >= ts_cpu_.size()) {
            total += w.us;
            continue;
        }
        const uint64_t f = ts_cpu_[size_t(w.first_id - ts_id_base_)];
        const uint64_t l = ts_cpu_[size_t(w.last_id - ts_id_base_)];
        const uint64_t lo = t_lo > f ? t_lo : f;
        const uint64_t hi = t_hi < l ? t_hi : l;
        if (hi > lo) {
            total += w.us * (hi - lo) / (l - f);
        }
    }
    return total;
}

bool Context::ReadbackTimestampQueries(const int i) {
    if (render_finished_semaphore_is_set[i]) { // stage stats need the slot's CBs complete (VK WAIT_BIT analog)
        dispatch_semaphore_wait(semaphores_[i], DISPATCH_TIME_FOREVER);
        render_finished_semaphore_is_set[i] = false;
    }

    {
        const std::lock_guard<std::mutex> _(cb_win_mtx_);
        if (int(cb_wins_.size()) > CbWinHistory) {
            cb_wins_.erase(cb_wins_.begin(), cb_wins_.begin() + (int(cb_wins_.size()) - CbWinHistory));
        }
        // stamps older than the oldest retained CB window can never be prorated again
        int drop_to = ts_id_base_;
        for (const CbWin &w : cb_wins_) {
            if (w.first_id >= 0) {
                drop_to = w.first_id;
                break;
            }
        }
        if (drop_to > ts_id_base_) {
            const size_t n = size_t(drop_to - ts_id_base_);
            ts_cpu_.erase(ts_cpu_.begin(), ts_cpu_.begin() + n);
            ts_cb_.erase(ts_cb_.begin(), ts_cb_.begin() + n);
            ts_id_base_ = drop_to;
        }
    }
    return true;
}

void Context::DeferPoolFree(MemAllocation &&alloc) {
    if (!alloc) {
        return;
    }
    // Newest CB that could still touch the block: the one being recorded, else the last committed
    // one. Slots retire in commit order, so parking there covers every CB in flight. The probe is
    // recording_cb_, not encoded_cmd_buf_: no encoder is open at the head of a frame or between a
    // stage-stats segment commit and that stage's first dispatch.
    const int slot = recording_cb_ && recording_cb_ == render_cmd_bufs_[backend_frame]
                         ? backend_frame
                         : (backend_frame + MaxFramesInFlight - 1) % MaxFramesInFlight;
    const std::lock_guard<std::mutex> _(pool_free_mtx_);
    deferred_pool_frees_[slot].push_back(std::move(alloc));
}

void Context::ReleaseDeferredPoolFrees(const int slot) {
    const std::lock_guard<std::mutex> _(pool_free_mtx_);
    deferred_pool_frees_[slot].clear(); // each MemAllocation dtor returns its block to FreelistAlloc
}

void Context::DestroyDeferredResources(const int i) {
    for (MTL::Buffer *buf : bufs_to_destroy[i]) {
        buf->release();
    }
    bufs_to_destroy[i].clear();
    for (MTL::Texture *img : images_to_destroy[i]) {
        img->release();
    }
    images_to_destroy[i].clear();
    for (MTL::SamplerState *s : samplers_to_destroy[i]) {
        s->release();
    }
    samplers_to_destroy[i].clear();
}

int Context::QueryAvailableDevices(ILog *, gpu_device_t out_devices[], const int capacity) {
    int n = 0;

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    NS::Array *devices = MTL::CopyAllDevices();

    for (NS::UInteger i = 0; devices && i < devices->count(); i++) {
        if (n >= capacity) {
            break;
        }
        MTL::Device *dev = static_cast<MTL::Device *>(devices->object(i));
        strncpy(out_devices[n].name, dev->name()->utf8String(), sizeof(gpu_device_t::name) - 1);
        out_devices[n].name[sizeof(gpu_device_t::name) - 1] = '\0';
        n++;
    }
    if (devices) {
        devices->release();
    }
    pool->release();

    return n;
}
} // namespace Ray::Mtl
