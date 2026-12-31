// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use edgefirst_tensor::{DetectBox, ProtoData, Segmentation};
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::thread::JoinHandle;
use tokio::sync::mpsc::{Sender, WeakSender};

use super::processor::{GLProcessorST, GlEnv};
use super::shaders::check_gl_error;
use super::{EglDisplayKind, Int8InterpolationMode, TransferBackend};
use crate::{ConvertOptions, Error, ImageProcessorTrait};
use edgefirst_tensor::TensorDyn;

/// Each convert's result in a batch, and the fence covering them when the
/// batch exported one.
pub(crate) type BatchOutcome = (Vec<Result<(), Error>>, Option<super::CompletionFence>);

#[allow(clippy::type_complexity)]
enum GLProcessorMessage {
    ImageConvert(
        SendablePtr<TensorDyn>,
        SendablePtr<TensorDyn>,
        ConvertOptions,
        bool, // defer: skip the per-tile glFinish (batch); flush syncs once
        tokio::sync::oneshot::Sender<Result<(), Error>>,
    ),
    /// Convert without the terminal CPU sync, replying with a native
    /// fence fd guarding the GPU work. `Ok(None)` = converted with blocking
    /// semantics (no fence on this platform).
    ImageConvertFenced(
        SendablePtr<TensorDyn>,
        SendablePtr<TensorDyn>,
        ConvertOptions,
        tokio::sync::oneshot::Sender<Result<Option<super::CompletionFence>, Error>>,
    ),
    /// Complete any deferred batch render with a single GPU sync.
    Flush(tokio::sync::oneshot::Sender<Result<(), Error>>),
    /// Deferred converts of one source into each destination, then one GPU
    /// sync, as a single message. With `fenced` set and every convert
    /// rendered, a native fence replaces the CPU wait where the platform has
    /// one. Replies with each convert's result and the fence, or the sync's
    /// error.
    ImageConvertBatch(
        SendablePtr<TensorDyn>,
        SendablePtr<(TensorDyn, ConvertOptions)>,
        bool, // fenced
        tokio::sync::oneshot::Sender<Result<BatchOutcome, Error>>,
    ),
    SetColors(
        Vec<[u8; 4]>,
        tokio::sync::oneshot::Sender<Result<(), Error>>,
    ),
    SetBoxLineWidth(u32, tokio::sync::oneshot::Sender<Result<(), Error>>),
    DrawDecodedMasks(
        SendablePtr<TensorDyn>,
        SendablePtr<DetectBox>,
        SendablePtr<Segmentation>,
        f32,                            // opacity
        Option<SendablePtr<TensorDyn>>, // background
        Option<[f32; 4]>,               // content region
        crate::ColorMode,
        tokio::sync::oneshot::Sender<Result<(), Error>>,
    ),
    DrawProtoMasks(
        SendablePtr<TensorDyn>,
        SendablePtr<DetectBox>,
        SendablePtr<ProtoData>,
        f32,                            // opacity
        Option<SendablePtr<TensorDyn>>, // background
        Option<[f32; 4]>,               // content region
        crate::ColorMode,
        tokio::sync::oneshot::Sender<Result<(), Error>>,
    ),
    SetInt8Interpolation(
        Int8InterpolationMode,
        tokio::sync::oneshot::Sender<Result<(), Error>>,
    ),
    /// Set how converts trade accuracy for speed (`ConvertMode`).
    SetConvertMode(
        crate::ConvertMode,
        tokio::sync::oneshot::Sender<Result<crate::ConvertMode, Error>>,
    ),
    /// Set how resizing converts resample (`Interpolation`).
    SetInterpolation(
        crate::Interpolation,
        tokio::sync::oneshot::Sender<Result<(), Error>>,
    ),
    /// Set whether soft declines apply.
    SetSoftDeclines(bool, tokio::sync::oneshot::Sender<Result<(), Error>>),
    /// Test hook: make every zero-copy destination import fail.
    #[cfg(test)]
    SetFailDstImport(bool, tokio::sync::oneshot::Sender<Result<(), Error>>),
    /// Test hook: run a closure against the worker's `GLProcessorST`.
    #[cfg(test)]
    WithSt(WorkerJob, tokio::sync::oneshot::Sender<()>),
    /// Test hook: the NV12 destination policy and whether soft declines apply.
    #[cfg(test)]
    Nv12DeclineState(
        tokio::sync::oneshot::Sender<Result<(super::processor::Nv12DstPolicy, bool), Error>>,
    ),
    /// Snapshot the EGLImage cache counters.
    EglCacheStats(tokio::sync::oneshot::Sender<Result<super::cache::GlCacheStats, Error>>),
    /// Snapshot the per-convert source-feed counters.
    ConvertStats(tokio::sync::oneshot::Sender<Result<super::cache::ConvertStats, Error>>),
    /// Snapshot the internal buffer counters.
    BufferStats(tokio::sync::oneshot::Sender<Result<Vec<edgefirst_tensor::BufferStats>, Error>>),
    /// Free the internal buffers.
    ReleaseBuffers(tokio::sync::oneshot::Sender<Result<(), Error>>),
    PboCreate(
        usize, // buffer size in bytes
        tokio::sync::oneshot::Sender<Result<u32, Error>>,
    ),
    PboMap(
        u32,   // buffer_id
        usize, // size
        tokio::sync::oneshot::Sender<Result<edgefirst_tensor::PboMapping, Error>>,
    ),
    PboUnmap(
        u32, // buffer_id
        tokio::sync::oneshot::Sender<Result<(), Error>>,
    ),
    PboDelete(u32), // fire-and-forget, no reply
    CudaRegisterBuffer(u32, tokio::sync::oneshot::Sender<Option<usize>>),
    CudaMap(usize, tokio::sync::oneshot::Sender<Option<(usize, usize)>>),
    CudaUnmap(usize),      // fire-and-forget
    CudaUnregister(usize), // fire-and-forget
}

/// A closure run on the GL worker thread by [`GLProcessorThreaded::with_st`].
#[cfg(test)]
type WorkerJob = Box<dyn FnOnce(&mut GLProcessorST) + Send>;

/// Compute the flat element count for a PBO image buffer of the given format:
/// the product of the format's `allocation_shape`.
///
/// Returns `None` on `usize` overflow.
fn pbo_elem_count(
    width: usize,
    height: usize,
    format: edgefirst_tensor::PixelFormat,
) -> Option<usize> {
    format
        .allocation_shape(width, height)?
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
}

/// Compute the tensor shape for a PBO image of the given format: the canonical
/// [`PixelFormat::allocation_shape`] (Planar `[C,H,W]`, SemiPlanar `[total_h, W]`,
/// Packed `[H,W,C]`).
fn pbo_shape(width: usize, height: usize, format: edgefirst_tensor::PixelFormat) -> Vec<usize> {
    format.allocation_shape(width, height).unwrap_or_else(|| {
        #[allow(clippy::disallowed_macros, reason = "three dimensions")]
        let shape = vec![height, width, format.channels()];
        shape
    })
}

/// Best-effort registration of a freshly-created PBO with CUDA GL interop.
///
/// When libcudart is present, asks the GL worker to call
/// `cudaGraphicsGLRegisterBuffer` for `buffer_id`, then attaches a
/// [`CudaHandle`] to the tensor. On any failure (no CUDA, channel closed,
/// registration rejected) the handle is left unset.
fn register_pbo_cuda<T>(
    tensor: &mut edgefirst_tensor::Tensor<T>,
    buffer_id: u32,
    size: usize,
    sender: &Sender<GLProcessorMessage>,
) where
    T: num_traits::Num + Clone + std::fmt::Debug + Send + Sync + edgefirst_tensor::Element,
{
    if !edgefirst_tensor::is_cuda_available() {
        return;
    }
    let (tx, rx) = tokio::sync::oneshot::channel();
    if sender
        .blocking_send(GLProcessorMessage::CudaRegisterBuffer(buffer_id, tx))
        .is_ok()
    {
        if let Ok(Some(resource)) = rx.blocking_recv() {
            let ops = std::sync::Arc::new(GlCudaOps {
                sender: sender.downgrade(),
            });
            tensor.set_cuda_handle(edgefirst_tensor::CudaHandle::new_gl(
                resource as *mut std::ffi::c_void,
                size,
                ops,
            ));
        }
    }
}

/// Implements PboOps by sending commands to the GL thread through a
/// `WeakSender`. After the `GLProcessorThreaded` is dropped, PBO operations
/// return `PboDisconnected`.
struct GlPboOps {
    sender: WeakSender<GLProcessorMessage>,
    /// Which GL worker owns the context these buffers live in. A call made
    /// on that worker's thread is serviced inline; any other goes through the
    /// channel.
    worker_id: u64,
}

/// Next id handed to a GL worker. Ids are per-process and never reused.
static NEXT_GL_WORKER_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Identity and PBO bookkeeping of the GL worker running on this thread.
struct GlWorkerState {
    id: u64,
    /// Full per-message serialization: this thread holds the process-wide GL
    /// lock for the whole message.
    serializes: bool,
    /// Buffers currently `glMapBufferRange`-ed against this context.
    mapped: std::collections::HashSet<u32>,
}

thread_local! {
    /// `Some(state)` on a GL worker thread, `None` everywhere else. Holds the
    /// worker's identity and its mapped-buffer set, shared by the message path
    /// and the inline path.
    static GL_WORKER: std::cell::RefCell<Option<GlWorkerState>> =
        const { std::cell::RefCell::new(None) };
}

/// The mapped-PBO set for the current GL worker thread, or `None` off-worker.
/// The closure must not re-enter `GL_WORKER`.
fn with_worker_mapped<R>(f: impl FnOnce(&mut std::collections::HashSet<u32>) -> R) -> Option<R> {
    GL_WORKER.with(|c| c.borrow_mut().as_mut().map(|s| f(&mut s.mapped)))
}

/// True when the calling thread is the GL worker that owns `worker_id`.
fn on_owning_gl_worker(worker_id: u64) -> bool {
    GL_WORKER.with(|c| matches!(*c.borrow(), Some(ref s) if s.id == worker_id))
}

/// True when this thread is a GL worker holding the process-wide per-message
/// lock.
fn on_serializing_gl_worker() -> bool {
    GL_WORKER.with(|c| matches!(*c.borrow(), Some(ref s) if s.serializes))
}

/// The error for a PBO owned by another worker's context, reached from a
/// worker holding the process-wide per-message lock.
fn cross_context_pbo_error(op: &str, buffer_id: u32) -> edgefirst_tensor::Error {
    edgefirst_tensor::Error::InvalidOperation(format!(
        "PBO {buffer_id}: cannot {op} a buffer owned by another GL context while \
         this one holds the serialization lock; convert it through the processor \
         that created it"
    ))
}

thread_local! {
    /// Set when a re-entrant inline PBO op panicked; the worker loop folds it
    /// into `poisoned` after the message that raised it.
    static GL_WORKER_POISON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// Replies a serializing worker holds until the message's GL work has
    /// completed.
    static HELD_REPLIES: std::cell::RefCell<Vec<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `reply` now, or, on a worker holding the process-wide per-message
/// lock, from [`send_held_replies`] once the message's GL work has completed.
fn send_reply(reply: impl FnOnce() + 'static) {
    if on_serializing_gl_worker() {
        HELD_REPLIES.with(|held| held.borrow_mut().push(Box::new(reply)));
    } else {
        reply();
    }
}

/// Run every reply [`send_reply`] held on this thread, in order.
fn send_held_replies() {
    let held = HELD_REPLIES.with(|held| std::mem::take(&mut *held.borrow_mut()));
    for reply in held {
        reply();
    }
}

/// Run a re-entrant PBO op inline on the owning worker, turning a panic into
/// an error and setting `GL_WORKER_POISON`.
fn inline_gl_op<T>(what: &str, f: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    match std::panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(e) => {
            GL_WORKER_POISON.with(|p| p.set(true));
            Err(Error::Internal(format!(
                "GL thread panicked during {what}: {}",
                panic_message(e.as_ref()),
            )))
        }
    }
}

// SAFETY: every GL operation runs on the thread owning the context, through
// the channel or inline when that thread is this one. The pointer `map_buffer`
// returns from `glMapBufferRange` is valid until `unmap_buffer` calls
// `glUnmapBuffer`.
unsafe impl edgefirst_tensor::PboOps for GlPboOps {
    fn map_buffer(
        &self,
        buffer_id: u32,
        size: usize,
    ) -> edgefirst_tensor::Result<edgefirst_tensor::PboMapping> {
        // Re-entrant call on the worker that owns this context: map inline.
        if on_owning_gl_worker(self.worker_id) {
            return inline_gl_op("PboMap", || pbo_map_on_gl_thread(buffer_id, size)).map_err(|e| {
                edgefirst_tensor::Error::NotImplemented(format!("GL PBO map failed: {e:?}"))
            });
        }
        // Foreign context, and this thread holds the lock the owner needs.
        if on_serializing_gl_worker() {
            return Err(cross_context_pbo_error("map", buffer_id));
        }
        let sender = self
            .sender
            .upgrade()
            .ok_or(edgefirst_tensor::Error::PboDisconnected)?;
        let (tx, rx) = tokio::sync::oneshot::channel();
        sender
            .blocking_send(GLProcessorMessage::PboMap(buffer_id, size, tx))
            .map_err(|_| edgefirst_tensor::Error::PboDisconnected)?;
        rx.blocking_recv()
            .map_err(|_| edgefirst_tensor::Error::PboDisconnected)?
            .map_err(|e| {
                edgefirst_tensor::Error::NotImplemented(format!("GL PBO map failed: {e:?}"))
            })
    }

    fn unmap_buffer(&self, buffer_id: u32) -> edgefirst_tensor::Result<()> {
        // Re-entrant call on the owning worker: unmap inline.
        if on_owning_gl_worker(self.worker_id) {
            return inline_gl_op("PboUnmap", || pbo_unmap_on_gl_thread(buffer_id)).map_err(|e| {
                edgefirst_tensor::Error::NotImplemented(format!("GL PBO unmap failed: {e:?}"))
            });
        }
        if on_serializing_gl_worker() {
            return Err(cross_context_pbo_error("unmap", buffer_id));
        }
        let sender = self
            .sender
            .upgrade()
            .ok_or(edgefirst_tensor::Error::PboDisconnected)?;
        let (tx, rx) = tokio::sync::oneshot::channel();
        sender
            .blocking_send(GLProcessorMessage::PboUnmap(buffer_id, tx))
            .map_err(|_| edgefirst_tensor::Error::PboDisconnected)?;
        rx.blocking_recv()
            .map_err(|_| edgefirst_tensor::Error::PboDisconnected)?
            .map_err(|e| {
                edgefirst_tensor::Error::NotImplemented(format!("GL PBO unmap failed: {e:?}"))
            })
    }

    fn delete_buffer(&self, buffer_id: u32) {
        // Re-entrant call on the owning worker: delete inline.
        if on_owning_gl_worker(self.worker_id) {
            with_worker_mapped(|set| set.remove(&buffer_id));
            let _ = inline_gl_op("PboDelete", || {
                unsafe { edgefirst_gl::gl::DeleteBuffers(1, &buffer_id) };
                Ok(())
            });
            return;
        }
        if let Some(sender) = self.sender.upgrade() {
            // Foreign context under the per-message lock: send without blocking.
            if on_serializing_gl_worker() {
                if sender
                    .try_send(GLProcessorMessage::PboDelete(buffer_id))
                    .is_err()
                {
                    log::warn!(
                        "PBO {buffer_id}: cross-context delete skipped to avoid a deadlock; \
                         the buffer is freed when its context is destroyed"
                    );
                }
                return;
            }
            let _ = sender.blocking_send(GLProcessorMessage::PboDelete(buffer_id));
        }
    }
}

/// Routes CUDA GL-interop map/unmap/unregister to the GL thread through a
/// [`WeakSender`].
struct GlCudaOps {
    sender: WeakSender<GLProcessorMessage>,
}

impl edgefirst_tensor::CudaGlOps for GlCudaOps {
    fn map(&self, resource: *mut std::ffi::c_void) -> Option<(*mut std::ffi::c_void, usize)> {
        let sender = self.sender.upgrade()?;
        let (tx, rx) = tokio::sync::oneshot::channel();
        sender
            .blocking_send(GLProcessorMessage::CudaMap(resource as usize, tx))
            .ok()?;
        rx.blocking_recv()
            .ok()?
            .map(|(p, l)| (p as *mut std::ffi::c_void, l))
    }

    fn unmap(&self, resource: *mut std::ffi::c_void) {
        if let Some(sender) = self.sender.upgrade() {
            let _ = sender.blocking_send(GLProcessorMessage::CudaUnmap(resource as usize));
        }
    }

    fn unregister(&self, resource: *mut std::ffi::c_void) {
        if let Some(sender) = self.sender.upgrade() {
            let _ = sender.blocking_send(GLProcessorMessage::CudaUnregister(resource as usize));
        }
    }
}

/// OpenGL multi-threaded image converter. The conversion is done in a
/// separate rendering thread: `convert()` sends the conversion request to
/// that thread and waits for the result. This can be sent between threads.
#[derive(Debug)]
pub struct GLProcessorThreaded {
    // This is only None when the converter is being dropped.
    handle: Option<JoinHandle<()>>,

    // This is only None when the converter is being dropped.
    sender: Option<Sender<GLProcessorMessage>>,
    /// Identity of this processor's worker thread, handed to every `GlPboOps`
    /// it creates.
    worker_id: u64,
    /// The PBOs this processor handed out, shared with its worker's
    /// `GLProcessorST`: only these may be bound in the worker's context.
    owned_pbos: std::sync::Arc<super::processor::OwnedPbos>,
    /// Immutable capability surface (transfer backend, float render
    /// support, serialization policy), captured once from the worker at
    /// construction.
    caps: super::platform::PlatformCaps,
    /// Whether GPU-bound messages hold the CPU wake-latency request.
    cpu_latency: bool,
    /// The convert mode the worker runs under.
    convert_mode: crate::ConvertMode,
}

unsafe impl Send for GLProcessorThreaded {}
unsafe impl Sync for GLProcessorThreaded {}

struct SendablePtr<T: Send> {
    ptr: NonNull<T>,
    len: usize,
}

unsafe impl<T> Send for SendablePtr<T> where T: Send {}

/// Extract a human-readable message from a `catch_unwind` panic payload.
fn panic_message(info: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = info.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = info.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

fn reply_caught<T: 'static>(
    result: std::thread::Result<crate::Result<T>>,
    resp: tokio::sync::oneshot::Sender<crate::Result<T>>,
    poisoned: &mut bool,
    what: &str,
) {
    let reply = match result {
        Ok(res) => res,
        Err(e) => {
            *poisoned = true;
            Err(crate::Error::Internal(format!(
                "GL thread panicked during {what}: {}",
                panic_message(e.as_ref()),
            )))
        }
    };
    send_reply(move || {
        let _ = resp.send(reply);
    });
}

fn reject_poisoned_message(msg: GLProcessorMessage) {
    let poison_err =
        crate::Error::Internal("GL context is poisoned after a prior panic".to_string());
    match msg {
        GLProcessorMessage::ImageConvertFenced(.., resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::ImageConvert(.., resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::Flush(resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::ImageConvertBatch(.., resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::DrawDecodedMasks(.., resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::DrawProtoMasks(.., resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::SetColors(_, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::SetBoxLineWidth(_, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::SetInt8Interpolation(_, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::SetInterpolation(_, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::SetConvertMode(_, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::SetSoftDeclines(_, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        #[cfg(test)]
        GLProcessorMessage::SetFailDstImport(_, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        #[cfg(test)]
        GLProcessorMessage::WithSt(job, resp) => {
            drop(job);
            let _ = resp.send(());
        }
        #[cfg(test)]
        GLProcessorMessage::Nv12DeclineState(resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::EglCacheStats(resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::ConvertStats(resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::BufferStats(resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::ReleaseBuffers(resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::PboCreate(_, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::PboMap(_, _, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::PboUnmap(_, resp) => {
            let _ = resp.send(Err(poison_err));
        }
        GLProcessorMessage::PboDelete(_) => {}
        GLProcessorMessage::CudaRegisterBuffer(_, resp) => {
            let _ = resp.send(None);
        }
        GLProcessorMessage::CudaMap(_, resp) => {
            let _ = resp.send(None);
        }
        // No reply channel: the message is dropped.
        GLProcessorMessage::CudaUnmap(_) => {}
        GLProcessorMessage::CudaUnregister(_) => {}
    }
}

fn run_gl_worker(
    worker_id: u64,
    owned_pbos: std::sync::Arc<super::processor::OwnedPbos>,
    kind: Option<EglDisplayKind>,
    capacity: Option<usize>,
    env: GlEnv,
    mut recv: tokio::sync::mpsc::Receiver<GLProcessorMessage>,
    create_ctx_send: tokio::sync::oneshot::Sender<Result<super::platform::PlatformCaps, Error>>,
) {
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/314
    // Linux: creation runs under the global lifecycle lock.
    #[cfg(target_os = "linux")]
    let init_result = {
        let _guard =
            (!edgefirst_tensor::known_issue::workaround_part_off(314, "lifecycle")).then(|| {
                super::context::GL_MUTEX
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
            });
        GLProcessorST::new(kind, capacity, &env)
    };
    // macOS, iOS and Android: creation takes no lock.
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "android"))]
    let init_result = GLProcessorST::new(kind, capacity, &env);
    // Windows: creation runs under `NON_LINUX_GL_MUTEX`.
    #[cfg(target_os = "windows")]
    let init_result = {
        let _guard = NON_LINUX_GL_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        GLProcessorST::new(kind, capacity, &env)
    };
    let mut gl_converter = match init_result {
        Ok(gl) => gl,
        Err(e) => {
            let _ = create_ctx_send.send(Err(e));
            return;
        }
    };
    gl_converter.owned_pbos = owned_pbos;
    // Capability surface captured once before the message loop.
    let caps = gl_converter.platform_caps();
    let _ = create_ctx_send.send(Ok(caps));
    let mut poisoned = false;
    // Install this thread's GL-worker identity and its mapped-PBO set, which
    // tracks the buffer ids with an outstanding GL mapping on this context.
    GL_WORKER.with(|c| {
        *c.borrow_mut() = Some(GlWorkerState {
            id: worker_id,
            // Set once the policy below is resolved.
            serializes: false,
            mapped: std::collections::HashSet::new(),
        });
    });
    // Cleared on every exit path, including unwind.
    struct GlWorkerSlot;
    impl Drop for GlWorkerSlot {
        fn drop(&mut self) {
            GL_WORKER.with(|c| *c.borrow_mut() = None);
            GL_WORKER_POISON.with(|p| p.set(false));
        }
    }
    let _gl_worker_slot = GlWorkerSlot;
    // Per-message serialization policy: `caps.serialize_gl`, overridden by
    // `EDGEFIRST_GL_SERIALIZE` (`full` or `lifecycle`).
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/299
    let serialize_per_msg = match env.serialize.as_deref() {
        Some("full") => true,
        Some("lifecycle") => {
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/321
            #[cfg(target_os = "windows")]
            log::warn!(
                "EDGEFIRST_GL_SERIALIZE=lifecycle drops the per-message lock the ANGLE/D3D11 context re-sync relies on; concurrent GL across processors is not supported on this backend"
            );
            false
        }
        _ => caps.serialize_gl,
    };
    log::debug!(
        "GL serialization policy: {}",
        if serialize_per_msg {
            "Full (per-message global lock)"
        } else {
            "LifecycleOnly (parallel across processors)"
        }
    );
    GL_WORKER.with(|c| {
        if let Some(state) = c.borrow_mut().as_mut() {
            state.serializes = serialize_per_msg;
        }
    });
    while let Some(msg) = recv.blocking_recv() {
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/299
        // Full policy: one processor's message at a time, process-wide.
        #[cfg(target_os = "linux")]
        let _guard = serialize_per_msg.then(|| {
            super::context::GL_MUTEX
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        });
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/315
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/320
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "android",
            target_os = "windows"
        ))]
        let _guard =
            serialize_per_msg.then(|| NON_LINUX_GL_MUTEX.lock().unwrap_or_else(|e| e.into_inner()));

        // After a panic, reject all subsequent messages with an error.
        if poisoned {
            reject_poisoned_message(msg);
            continue;
        }

        // Platform pre-message hook, under the lock taken above.
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/321
        gl_converter.begin_gpu_pass();
        handle_gl_message(msg, &mut gl_converter, &mut poisoned);
        // Fold in a panic from a re-entrant inline PBO op.
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/299
        poisoned |= GL_WORKER_POISON.with(|p| p.replace(false));
        // Full policy: no GL work is left pending once the lock is released or
        // the message is answered, including after a panic in this message. A
        // panic here poisons the worker.
        if serialize_per_msg {
            let synced = std::panic::catch_unwind(AssertUnwindSafe(|| {
                if poisoned {
                    gl_converter.sync_after_panic();
                } else {
                    gl_converter.flush_pending();
                }
            }));
            poisoned |= synced.is_err();
        }
        // Per-pass platform texture attachments are released once the
        // message's GPU work has synced; deferred batches keep theirs until
        // Flush.
        gl_converter.end_gpu_pass_if_synced();
        send_held_replies();
    }
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/314
    // Drop under the mutex on Linux and Windows.
    #[cfg(target_os = "linux")]
    let _guard =
        (!edgefirst_tensor::known_issue::workaround_part_off(314, "lifecycle")).then(|| {
            super::context::GL_MUTEX
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        });
    #[cfg(target_os = "windows")]
    let _guard = NON_LINUX_GL_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    drop(gl_converter);
}

/// Per-message serialization lock for macOS/iOS, Android and Windows: taken
/// per message under the Full policy, and on Windows also around processor
/// bring-up/teardown.
#[cfg(not(target_os = "linux"))]
static NON_LINUX_GL_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Take [`NON_LINUX_GL_MUTEX`] on behalf of a caller outside the GL worker
/// threads. Poison-tolerant.
#[cfg(target_os = "windows")]
pub(super) fn lifecycle_guard() -> std::sync::MutexGuard<'static, ()> {
    NON_LINUX_GL_MUTEX.lock().unwrap_or_else(|e| e.into_inner())
}

fn handle_gl_message(
    msg: GLProcessorMessage,
    gl_converter: &mut GLProcessorST,
    poisoned: &mut bool,
) {
    match msg {
        GLProcessorMessage::ImageConvert(src, dst, options, defer, resp) => {
            handle_image_convert(src, dst, (options, defer), resp, gl_converter, poisoned);
        }
        GLProcessorMessage::ImageConvertFenced(src, dst, options, resp) => {
            handle_image_convert_fenced(src, dst, options, resp, gl_converter, poisoned);
        }
        GLProcessorMessage::Flush(resp) => {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| gl_converter.flush()));
            reply_caught(result, resp, poisoned, "Flush");
        }
        GLProcessorMessage::ImageConvertBatch(src, mut items, fenced, resp) => {
            // SAFETY: `convert_batch()` waits for the reply before dropping its
            // borrows of `src` and the destinations.
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                let src = unsafe { src.ptr.as_ref() };
                let items =
                    unsafe { std::slice::from_raw_parts_mut(items.ptr.as_mut(), items.len) };
                let owed = gl_converter.pending_flush;
                let mut results = edgefirst_tensor::alloc::try_vec_with_capacity(items.len())?;
                for (dst, options) in items.iter_mut() {
                    results.push(gl_converter.convert_deferred(src, dst, Some(*options)));
                }
                // A batch with a declined convert completes before the reply.
                let fence = if fenced && results.iter().all(Result::is_ok) {
                    gl_converter.flush_pending_fenced(owed)
                } else {
                    gl_converter.flush()?;
                    None
                };
                Ok((results, fence))
            }));
            reply_caught(result, resp, poisoned, "ImageConvertBatch");
        }
        GLProcessorMessage::DrawDecodedMasks(
            dst,
            det,
            seg,
            opacity,
            bg,
            content_region,
            color_mode,
            resp,
        ) => {
            handle_draw_decoded_masks(
                dst,
                det,
                seg,
                (opacity, bg, content_region, color_mode),
                resp,
                gl_converter,
                poisoned,
            );
        }
        GLProcessorMessage::DrawProtoMasks(
            dst,
            det,
            proto_data,
            opacity,
            bg,
            content_region,
            color_mode,
            resp,
        ) => {
            handle_draw_proto_masks(
                dst,
                det,
                proto_data,
                (opacity, bg, content_region, color_mode),
                resp,
                gl_converter,
                poisoned,
            );
        }
        GLProcessorMessage::SetColors(colors, resp) => {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                gl_converter.set_class_colors(&colors)
            }));
            reply_caught(result, resp, poisoned, "SetColors");
        }
        GLProcessorMessage::SetBoxLineWidth(width, resp) => {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                gl_converter.set_box_line_width(width)
            }));
            reply_caught(result, resp, poisoned, "SetBoxLineWidth");
        }
        GLProcessorMessage::SetInterpolation(mode, resp) => {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                gl_converter.set_interpolation(mode);
                Ok(())
            }));
            reply_caught(result, resp, poisoned, "SetInterpolation");
        }
        GLProcessorMessage::SetConvertMode(mode, resp) => {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                Ok(gl_converter.set_convert_mode(mode))
            }));
            reply_caught(result, resp, poisoned, "SetConvertMode");
        }
        GLProcessorMessage::SetInt8Interpolation(mode, resp) => {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                gl_converter.set_int8_interpolation_mode(mode);
                Ok(())
            }));
            reply_caught(result, resp, poisoned, "SetInt8Interpolation");
        }
        GLProcessorMessage::SetSoftDeclines(enabled, resp) => {
            gl_converter.soft_declines = enabled;
            let _ = resp.send(Ok(()));
        }
        #[cfg(test)]
        GLProcessorMessage::SetFailDstImport(fail, resp) => {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                gl_converter.fail_dst_import = fail;
                Ok(())
            }));
            reply_caught(result, resp, poisoned, "SetFailDstImport");
        }
        #[cfg(test)]
        GLProcessorMessage::WithSt(job, resp) => {
            job(gl_converter);
            send_reply(move || {
                let _ = resp.send(());
            });
        }
        #[cfg(test)]
        GLProcessorMessage::Nv12DeclineState(resp) => {
            let _ = resp.send(Ok(gl_converter.nv12_decline_state()));
        }
        GLProcessorMessage::EglCacheStats(resp) => {
            let result =
                std::panic::catch_unwind(AssertUnwindSafe(|| Ok(gl_converter.egl_cache_stats())));
            reply_caught(result, resp, poisoned, "EglCacheStats");
        }
        GLProcessorMessage::ConvertStats(resp) => {
            let result =
                std::panic::catch_unwind(AssertUnwindSafe(|| Ok(gl_converter.convert_stats())));
            reply_caught(result, resp, poisoned, "ConvertStats");
        }
        GLProcessorMessage::BufferStats(resp) => {
            let result =
                std::panic::catch_unwind(AssertUnwindSafe(|| Ok(gl_converter.buffer_stats())));
            reply_caught(result, resp, poisoned, "BufferStats");
        }
        GLProcessorMessage::ReleaseBuffers(resp) => {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                gl_converter.release_buffers();
                Ok(())
            }));
            reply_caught(result, resp, poisoned, "ReleaseBuffers");
        }
        GLProcessorMessage::PboCreate(size, resp) => {
            handle_pbo_create(size, resp, poisoned);
        }
        GLProcessorMessage::PboMap(buffer_id, size, resp) => {
            handle_pbo_map(buffer_id, size, resp, poisoned);
        }
        GLProcessorMessage::PboUnmap(buffer_id, resp) => {
            handle_pbo_unmap(buffer_id, resp, poisoned);
        }
        GLProcessorMessage::PboDelete(buffer_id) => {
            handle_pbo_delete(buffer_id, poisoned);
        }
        GLProcessorMessage::CudaRegisterBuffer(buffer_id, resp) => {
            let _ = resp.send(edgefirst_tensor::gl_register_buffer(buffer_id));
        }
        GLProcessorMessage::CudaMap(resource, resp) => {
            // Complete any deferred batch before CUDA maps the buffer.
            gl_converter.flush_pending();
            let _ = resp.send(edgefirst_tensor::gl_map_resource(resource));
        }
        GLProcessorMessage::CudaUnmap(resource) => {
            edgefirst_tensor::gl_unmap_resource(resource);
        }
        GLProcessorMessage::CudaUnregister(resource) => {
            edgefirst_tensor::gl_unregister_resource(resource);
        }
    }
}

fn handle_image_convert(
    src: SendablePtr<TensorDyn>,
    mut dst: SendablePtr<TensorDyn>,
    geom: (ConvertOptions, bool),
    resp: tokio::sync::oneshot::Sender<Result<(), Error>>,
    gl_converter: &mut GLProcessorST,
    poisoned: &mut bool,
) {
    let (options, defer) = geom;
    // SAFETY: `convert()` waits for the reply before dropping its borrows of
    // `src` and `dst`.
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let src = unsafe { src.ptr.as_ref() };
        let dst = unsafe { dst.ptr.as_mut() };
        // A deferred convert skips the per-tile glFinish and leaves a single
        // sync owed at Flush.
        if defer {
            gl_converter.convert_deferred(src, dst, Some(options))
        } else {
            gl_converter.convert(src, dst, Some(options))
        }
    }));
    reply_caught(result, resp, poisoned, "ImageConvert");
}

fn handle_image_convert_fenced(
    src: SendablePtr<TensorDyn>,
    mut dst: SendablePtr<TensorDyn>,
    options: ConvertOptions,
    resp: tokio::sync::oneshot::Sender<Result<Option<super::CompletionFence>, Error>>,
    gl_converter: &mut GLProcessorST,
    poisoned: &mut bool,
) {
    // SAFETY: `convert_with_fence()` blocks on the reply before its borrows
    // drop.
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let src = unsafe { src.ptr.as_ref() };
        let dst = unsafe { dst.ptr.as_mut() };
        gl_converter.convert_fenced(src, dst, options)
    }));
    reply_caught(result, resp, poisoned, "ImageConvertFenced");
}

fn handle_draw_decoded_masks(
    mut dst: SendablePtr<TensorDyn>,
    det: SendablePtr<DetectBox>,
    seg: SendablePtr<Segmentation>,
    overlay: (
        f32,
        Option<SendablePtr<TensorDyn>>,
        Option<[f32; 4]>,
        crate::ColorMode,
    ),
    resp: tokio::sync::oneshot::Sender<Result<(), Error>>,
    gl_converter: &mut GLProcessorST,
    poisoned: &mut bool,
) {
    let (opacity, bg, content_region, color_mode) = overlay;
    // SAFETY: `draw_decoded_masks()` waits for the reply before dropping its
    // borrows of `dst`, `detect`, `segmentation` and `background`.
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let dst = unsafe { dst.ptr.as_mut() };
        let det = unsafe { std::slice::from_raw_parts(det.ptr.as_ptr(), det.len) };
        let seg = unsafe { std::slice::from_raw_parts(seg.ptr.as_ptr(), seg.len) };
        let bg_ref = bg.map(|p| unsafe { &*p.ptr.as_ptr() });
        gl_converter.draw_decoded_masks(
            dst,
            det,
            seg,
            crate::MaskOverlay {
                background: bg_ref,
                opacity,
                content_region,
                color_mode,
            },
        )
    }));
    reply_caught(result, resp, poisoned, "DrawDecodedMasks");
}

fn handle_draw_proto_masks(
    mut dst: SendablePtr<TensorDyn>,
    det: SendablePtr<DetectBox>,
    proto_data: SendablePtr<ProtoData>,
    overlay: (
        f32,
        Option<SendablePtr<TensorDyn>>,
        Option<[f32; 4]>,
        crate::ColorMode,
    ),
    resp: tokio::sync::oneshot::Sender<Result<(), Error>>,
    gl_converter: &mut GLProcessorST,
    poisoned: &mut bool,
) {
    let (opacity, bg, content_region, color_mode) = overlay;
    // SAFETY: the caller blocks on the reply before dropping its borrows.
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let dst = unsafe { dst.ptr.as_mut() };
        let det = unsafe { std::slice::from_raw_parts(det.ptr.as_ptr(), det.len) };
        let bg_ref = bg.map(|p| unsafe { &*p.ptr.as_ptr() });
        let proto_data = unsafe { proto_data.ptr.as_ref() };
        gl_converter.draw_proto_masks(
            dst,
            det,
            proto_data,
            crate::MaskOverlay {
                background: bg_ref,
                opacity,
                content_region,
                color_mode,
            },
        )
    }));
    reply_caught(result, resp, poisoned, "DrawProtoMasks");
}

fn handle_pbo_create(
    size: usize,
    resp: tokio::sync::oneshot::Sender<Result<u32, Error>>,
    poisoned: &mut bool,
) {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        let mut id: u32 = 0;
        edgefirst_gl::gl::GenBuffers(1, &mut id);
        edgefirst_gl::gl::BindBuffer(edgefirst_gl::gl::PIXEL_PACK_BUFFER, id);
        edgefirst_gl::gl::BufferData(
            edgefirst_gl::gl::PIXEL_PACK_BUFFER,
            size as isize,
            std::ptr::null(),
            edgefirst_gl::gl::STREAM_COPY,
        );
        edgefirst_gl::gl::BindBuffer(edgefirst_gl::gl::PIXEL_PACK_BUFFER, 0);
        match check_gl_error("PboCreate", 0) {
            Ok(()) => Ok(id),
            Err(e) => {
                edgefirst_gl::gl::DeleteBuffers(1, &id);
                Err(e)
            }
        }
    }));
    reply_caught(result, resp, poisoned, "PboCreate");
}

/// Perform a PBO map on the calling thread, which must be the GL worker that
/// owns the buffer. Refuses a buffer that is already mapped in this context.
fn pbo_map_on_gl_thread(
    buffer_id: u32,
    size: usize,
) -> Result<edgefirst_tensor::PboMapping, Error> {
    let already = with_worker_mapped(|set| !set.insert(buffer_id)).unwrap_or(false);
    if already {
        return Err(Error::OpenGl(format!(
            "PBO buffer {buffer_id} is already mapped in this GL context \
             (a producer and a reconstructed cross-package consumer may \
             both hold a live tensor over it)"
        )));
    }
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        edgefirst_gl::gl::BindBuffer(edgefirst_gl::gl::PIXEL_PACK_BUFFER, buffer_id);
        let ptr = edgefirst_gl::gl::MapBufferRange(
            edgefirst_gl::gl::PIXEL_PACK_BUFFER,
            0,
            size as isize,
            edgefirst_gl::gl::MAP_READ_BIT | edgefirst_gl::gl::MAP_WRITE_BIT,
        );
        edgefirst_gl::gl::BindBuffer(edgefirst_gl::gl::PIXEL_PACK_BUFFER, 0);
        if ptr.is_null() {
            Err(Error::OpenGl("glMapBufferRange returned null".to_string()))
        } else {
            Ok(edgefirst_tensor::PboMapping {
                ptr: ptr as *mut u8,
                size,
            })
        }
    }));
    if !matches!(result, Ok(Ok(_))) {
        // The map failed: release the reservation.
        with_worker_mapped(|set| set.remove(&buffer_id));
    }
    match result {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

/// Unmap counterpart of [`pbo_map_on_gl_thread`]; same thread requirement.
fn pbo_unmap_on_gl_thread(buffer_id: u32) -> Result<(), Error> {
    // Release the reservation whether or not the unmap succeeds.
    with_worker_mapped(|set| set.remove(&buffer_id));
    unsafe {
        edgefirst_gl::gl::BindBuffer(edgefirst_gl::gl::PIXEL_PACK_BUFFER, buffer_id);
        let ok = edgefirst_gl::gl::UnmapBuffer(edgefirst_gl::gl::PIXEL_PACK_BUFFER);
        edgefirst_gl::gl::BindBuffer(edgefirst_gl::gl::PIXEL_PACK_BUFFER, 0);
        if ok == edgefirst_gl::gl::FALSE {
            Err(Error::OpenGl(
                "PBO data was corrupted during mapping".into(),
            ))
        } else {
            check_gl_error("PboUnmap", 0)
        }
    }
}

fn handle_pbo_map(
    buffer_id: u32,
    size: usize,
    resp: tokio::sync::oneshot::Sender<Result<edgefirst_tensor::PboMapping, Error>>,
    poisoned: &mut bool,
) {
    let result =
        std::panic::catch_unwind(AssertUnwindSafe(|| pbo_map_on_gl_thread(buffer_id, size)));
    reply_caught(result, resp, poisoned, "PboMap");
}

fn handle_pbo_unmap(
    buffer_id: u32,
    resp: tokio::sync::oneshot::Sender<Result<(), Error>>,
    poisoned: &mut bool,
) {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| pbo_unmap_on_gl_thread(buffer_id)));
    reply_caught(result, resp, poisoned, "PboUnmap");
}

fn handle_pbo_delete(buffer_id: u32, poisoned: &mut bool) {
    // Drop any reservation left for this buffer id.
    with_worker_mapped(|set| set.remove(&buffer_id));
    if let Err(e) = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        edgefirst_gl::gl::DeleteBuffers(1, &buffer_id);
    })) {
        *poisoned = true;
        log::error!(
            "GL thread panicked during PboDelete: {}",
            panic_message(e.as_ref()),
        );
    }
}

impl GLProcessorThreaded {
    /// Creates a new OpenGL multi-threaded image converter whose import
    /// caches use the environment/default capacity.
    pub fn new(kind: Option<EglDisplayKind>) -> Result<Self, Error> {
        Self::with_cache_capacity(kind, None)
    }

    /// As [`new`](Self::new), with an explicit per-cache import capacity
    /// ([`ImageProcessorConfig::egl_cache_capacity`]), which takes precedence
    /// over the environment.
    ///
    /// [`ImageProcessorConfig::egl_cache_capacity`]: crate::ImageProcessorConfig::egl_cache_capacity
    pub fn with_cache_capacity(
        kind: Option<EglDisplayKind>,
        capacity: Option<usize>,
    ) -> Result<Self, Error> {
        Self::with_env(kind, capacity, GlEnv::from_process())
    }

    /// Creates a processor whose worker takes its environment settings from
    /// `env` instead of the process environment.
    pub(crate) fn with_env(
        kind: Option<EglDisplayKind>,
        capacity: Option<usize>,
        env: GlEnv,
    ) -> Result<Self, Error> {
        let worker_id = NEXT_GL_WORKER_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let convert_mode = env.convert_mode.unwrap_or_default();
        let (send, recv) = tokio::sync::mpsc::channel::<GLProcessorMessage>(1);

        let (create_ctx_send, create_ctx_recv) = tokio::sync::oneshot::channel();

        let owned_pbos = std::sync::Arc::<super::processor::OwnedPbos>::default();
        let worker_owned = owned_pbos.clone();
        let handle = std::thread::Builder::new().spawn(move || {
            run_gl_worker(
                worker_id,
                worker_owned,
                kind,
                capacity,
                env,
                recv,
                create_ctx_send,
            );
        })?;

        let caps = match create_ctx_recv.blocking_recv() {
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                return Err(Error::Internal(
                    "GL converter error messaging closed without update".to_string(),
                ));
            }
            Ok(Ok(caps)) => caps,
        };

        // known-issue: https://github.com/EdgeFirstAI/hal/issues/341
        let cpu_latency = super::cpu_latency::enabled(caps.cpu_latency_qos);
        log::debug!(
            "GL CPU wake-latency request: {}",
            if cpu_latency { "on" } else { "off" }
        );
        Ok(Self {
            handle: Some(handle),
            sender: Some(send),
            worker_id,
            owned_pbos,
            caps,
            cpu_latency,
            convert_mode,
        })
    }

    // known-issue: https://github.com/EdgeFirstAI/hal/issues/341
    /// The CPU wake-latency request for one GPU-bound message, when enabled.
    fn hold_cpu_latency(&self) -> Option<super::cpu_latency::CpuLatencyHold> {
        self.cpu_latency.then(super::cpu_latency::hold).flatten()
    }
}

/// The worker dropped a reply channel without answering.
#[derive(Debug, PartialEq, Eq)]
struct ReplyLost;

/// Waits for a worker's reply. With `spin`, polls without sleeping for up to
/// [`SPIN_BUDGET`](super::cpu_latency::SPIN_BUDGET) before it blocks.
///
/// # Errors
///
/// `ReplyLost` when the sender is dropped without a reply.
fn recv_reply<T>(mut recv: tokio::sync::oneshot::Receiver<T>, spin: bool) -> Result<T, ReplyLost> {
    if spin {
        let start = std::time::Instant::now();
        while start.elapsed() < super::cpu_latency::SPIN_BUDGET {
            match recv.try_recv() {
                Ok(reply) => return Ok(reply),
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => return Err(ReplyLost),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => std::hint::spin_loop(),
            }
        }
    }
    recv.blocking_recv().map_err(|_| ReplyLost)
}

impl ImageProcessorTrait for GLProcessorThreaded {
    fn convert(
        &mut self,
        src: &TensorDyn,
        dst: &mut TensorDyn,
        options: Option<ConvertOptions>,
    ) -> crate::Result<()> {
        let _cpu_latency = self.hold_cpu_latency();
        let options = options.unwrap_or_default();
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::ImageConvert(
                SendablePtr {
                    ptr: NonNull::from(src),
                    len: 1,
                },
                SendablePtr {
                    ptr: NonNull::from(&mut *dst),
                    len: 1,
                },
                options,
                false, // eager: finish per convert
                err_send,
            ))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv_reply(err_recv, self.caps.spin_wait).map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })??;
        crate::colorimetry::tag_yuv_destination(dst);
        Ok(())
    }

    fn convert_deferred(
        &mut self,
        src: &TensorDyn,
        dst: &mut TensorDyn,
        options: Option<ConvertOptions>,
    ) -> crate::Result<()> {
        let _cpu_latency = self.hold_cpu_latency();
        let options = options.unwrap_or_default();
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::ImageConvert(
                SendablePtr {
                    ptr: NonNull::from(src),
                    len: 1,
                },
                SendablePtr {
                    ptr: NonNull::from(dst),
                    len: 1,
                },
                options,
                true, // defer: skip glFinish; flush() syncs the batch once
                err_send,
            ))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv_reply(err_recv, self.caps.spin_wait).map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    fn flush(&mut self) -> crate::Result<()> {
        let _cpu_latency = self.hold_cpu_latency();
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::Flush(err_send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv_reply(err_recv, self.caps.spin_wait).map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    fn draw_decoded_masks(
        &mut self,
        dst: &mut TensorDyn,
        detect: &[crate::DetectBox],
        segmentation: &[crate::Segmentation],
        overlay: crate::MaskOverlay<'_>,
    ) -> crate::Result<()> {
        let _cpu_latency = self.hold_cpu_latency();
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::DrawDecodedMasks(
                SendablePtr {
                    ptr: NonNull::from(dst),
                    len: 1,
                },
                SendablePtr {
                    ptr: NonNull::new(detect.as_ptr() as *mut DetectBox).unwrap(),
                    len: detect.len(),
                },
                SendablePtr {
                    ptr: NonNull::new(segmentation.as_ptr() as *mut Segmentation).unwrap(),
                    len: segmentation.len(),
                },
                overlay.opacity,
                overlay.background.map(|bg| SendablePtr {
                    ptr: NonNull::from(bg).cast::<TensorDyn>(),
                    len: 1,
                }),
                overlay.content_region,
                overlay.color_mode,
                err_send,
            ))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv_reply(err_recv, self.caps.spin_wait).map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    fn draw_proto_masks(
        &mut self,
        dst: &mut TensorDyn,
        detect: &[DetectBox],
        proto_data: &ProtoData,
        overlay: crate::MaskOverlay<'_>,
    ) -> crate::Result<()> {
        let _cpu_latency = self.hold_cpu_latency();
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::DrawProtoMasks(
                SendablePtr {
                    ptr: NonNull::from(dst),
                    len: 1,
                },
                SendablePtr {
                    ptr: NonNull::new(detect.as_ptr() as *mut DetectBox).unwrap(),
                    len: detect.len(),
                },
                SendablePtr {
                    ptr: NonNull::from(proto_data).cast::<ProtoData>(),
                    len: 1,
                },
                overlay.opacity,
                overlay.background.map(|bg| SendablePtr {
                    ptr: NonNull::from(bg).cast::<TensorDyn>(),
                    len: 1,
                }),
                overlay.content_region,
                overlay.color_mode,
                err_send,
            ))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv_reply(err_recv, self.caps.spin_wait).map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    fn set_class_colors(&mut self, colors: &[[u8; 4]]) -> Result<(), crate::Error> {
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::SetColors(
                edgefirst_tensor::alloc::try_to_vec(colors)?,
                err_send,
            ))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        err_recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    fn set_box_line_width(&mut self, width: u32) -> Result<(), crate::Error> {
        crate::check_box_line_width(width)?;
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::SetBoxLineWidth(width, err_send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        err_recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }
}

impl GLProcessorThreaded {
    /// Sets how resizing converts resample (see [`crate::Interpolation`]).
    pub fn set_interpolation(&mut self, mode: crate::Interpolation) -> Result<(), Error> {
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::SetInterpolation(mode, err_send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        err_recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Whether the GL backend returns `NotSupported` for conversions the CPU
    /// runs faster or exactly, so a caller with a CPU fallback can take them.
    /// On by default. In an `ImageProcessor` they are on only under `Auto` with no
    /// forced backend and a CPU backend present.
    ///
    /// # Errors
    ///
    /// [`Error::Internal`] when the GL worker thread has exited or panicked.
    pub fn set_soft_declines(&mut self, enabled: bool) -> Result<(), Error> {
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::SetSoftDeclines(enabled, err_send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        err_recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Test hook: whether this processor's display exports native fences.
    #[cfg(test)]
    pub(crate) fn exports_native_fence(&self) -> bool {
        self.caps.native_fence_sync
    }

    /// Test hook: ends the worker thread, so every later message fails.
    #[cfg(test)]
    pub(crate) fn stop_worker(&mut self) {
        drop(self.sender.take());
        let _ = self.handle.take().and_then(|h| h.join().ok());
    }

    /// Converts `src` into each destination of `items` with its options as
    /// deferred converts, then completes them with one GPU sync, all in one
    /// worker message. Returns each convert's result in order; a convert
    /// that fails leaves its destination unwritten and the others unaffected.
    ///
    /// With `fenced`, when every convert renders and the platform exports a
    /// native fence, the fence is returned in place of the CPU wait and the
    /// destinations are complete once it signals. Otherwise the fence is
    /// `None` and the destinations are complete on return.
    ///
    /// # Errors
    ///
    /// Returns an error if the worker has exited or the final sync fails.
    pub(crate) fn convert_batch(
        &mut self,
        src: &TensorDyn,
        items: &mut [(TensorDyn, ConvertOptions)],
        fenced: bool,
    ) -> Result<BatchOutcome, Error> {
        let _cpu_latency = self.hold_cpu_latency();
        let (send, recv) = tokio::sync::oneshot::channel();
        let len = items.len();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::ImageConvertBatch(
                SendablePtr {
                    ptr: NonNull::from(src),
                    len: 1,
                },
                SendablePtr {
                    ptr: NonNull::new(items.as_mut_ptr()).expect("slice pointer is non-null"),
                    len,
                },
                fenced,
                send,
            ))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv_reply(recv, self.caps.spin_wait).map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Test hook: runs `f` against the worker's `GLProcessorST` on the GL
    /// worker thread, as one message under the processor's serialization
    /// policy, and returns its result. A panic in `f` resumes on the calling
    /// thread with its original payload. The worker is not marked poisoned
    /// after such a panic, unlike after a panic inside a regular message.
    ///
    /// # Panics
    ///
    /// Panics if the worker thread has exited, or if `f` panics.
    #[cfg(test)]
    pub(crate) fn with_st<R, F>(&self, f: F) -> R
    where
        F: FnOnce(&mut GLProcessorST) -> R + Send,
        R: Send,
    {
        let mut out: Option<std::thread::Result<R>> = None;
        let slot = &mut out;
        let job: Box<dyn FnOnce(&mut GLProcessorST) + Send + '_> = Box::new(move |gl| {
            *slot = Some(std::panic::catch_unwind(AssertUnwindSafe(|| f(gl))));
        });
        // SAFETY: the worker runs or drops `job` before it replies, and this
        // function waits for that reply, so `job`'s borrows outlive its use.
        let job: WorkerJob = unsafe { std::mem::transmute(job) };
        let (send, recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .expect("GL processor is shutting down")
            .blocking_send(GLProcessorMessage::WithSt(job, send))
            .unwrap_or_else(|_| panic!("GL converter thread exited"));
        let _ = recv.blocking_recv();
        match out.expect("GL worker dropped the closure without running it") {
            Ok(r) => r,
            Err(e) => std::panic::resume_unwind(e),
        }
    }

    /// Test hook: the NV12 destination policy and whether soft declines apply.
    #[cfg(test)]
    fn nv12_decline_state(&self) -> Result<(super::processor::Nv12DstPolicy, bool), Error> {
        let (send, recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::Nv12DeclineState(send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Test hook: whether soft declines apply.
    #[cfg(test)]
    pub(crate) fn soft_declines(&self) -> Result<bool, Error> {
        self.nv12_decline_state().map(|(_, soft)| soft)
    }

    /// Test hook: the NV12 destination policy.
    #[cfg(test)]
    pub(super) fn nv12_dst_policy(&self) -> Result<super::processor::Nv12DstPolicy, Error> {
        self.nv12_decline_state().map(|(policy, _)| policy)
    }

    /// Test hook: make every zero-copy destination import fail. The failure
    /// is injected at the import itself.
    #[cfg(test)]
    pub(crate) fn set_fail_dst_import(&mut self, fail: bool) -> Result<(), Error> {
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::SetFailDstImport(fail, err_send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        err_recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Sets how converts trade accuracy for speed.
    pub fn set_convert_mode(&mut self, mode: crate::ConvertMode) -> Result<(), crate::Error> {
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::SetConvertMode(mode, err_send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        self.convert_mode = err_recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })??;
        Ok(())
    }

    /// The mode converts run under: the one `EDGEFIRST_CONVERT_MODE` pins,
    /// else the last one set, else [`crate::ConvertMode::Accurate`].
    pub fn convert_mode(&self) -> crate::ConvertMode {
        self.convert_mode
    }

    /// Sets the interpolation mode for int8 proto textures.
    pub fn set_int8_interpolation_mode(
        &mut self,
        mode: Int8InterpolationMode,
    ) -> Result<(), crate::Error> {
        let (err_send, err_recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::SetInt8Interpolation(mode, err_send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        err_recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Snapshot the EGLImage cache counters (src, dst, NV R8) from the GL
    /// thread.
    pub fn egl_cache_stats(&self) -> Result<super::cache::GlCacheStats, Error> {
        let (send, recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::EglCacheStats(send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Convert and return a native fence that signals when the GPU work
    /// completes, without blocking the CPU on `glFinish`: a sync-file fd
    /// (`EGL_ANDROID_native_fence_sync`) on Linux and Android, an event
    /// handle on Windows.
    ///
    /// `Ok(None)` means the convert completed with the normal blocking
    /// semantics (the platform or driver has no native fence, or a CPU
    /// readback path was taken): the destination is safe to read.
    /// `Ok(Some(fd))` means the caller must wait on the fd before consuming
    /// the destination buffer, and before modifying or releasing `src`: the
    /// fence also covers the GPU's reads of the source.
    pub fn convert_with_fence(
        &mut self,
        src: &TensorDyn,
        dst: &mut TensorDyn,
        options: Option<ConvertOptions>,
    ) -> Result<Option<super::CompletionFence>, Error> {
        let _cpu_latency = self.hold_cpu_latency();
        let options = options.unwrap_or_default();
        use crate::ImageProcessorTrait as _;
        if !self.caps.native_fence_sync {
            // No fence on this display: blocking convert, `None`.
            self.convert(src, dst, Some(options))?;
            return Ok(None);
        }
        let (send, recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::ImageConvertFenced(
                SendablePtr {
                    ptr: NonNull::from(src),
                    len: 1,
                },
                SendablePtr {
                    ptr: NonNull::from(&mut *dst),
                    len: 1,
                },
                options,
                send,
            ))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        let fence = recv_reply(recv, self.caps.spin_wait).map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })??;
        crate::colorimetry::tag_yuv_destination(dst);
        Ok(fence)
    }

    /// Snapshot the per-convert source-feed counters from the GL thread.
    pub fn convert_stats(&self) -> Result<super::cache::ConvertStats, Error> {
        let (send, recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::ConvertStats(send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Usage of every internal buffer and texture the GL worker holds,
    /// attributed to backend `"opengl"`: one entry per buffer, including
    /// released ones with `bytes` 0.
    ///
    /// The YUYV staging image and the render targets of Mem, PBO and float
    /// destinations grow to the largest width and the largest height a
    /// convert has requested of them, and are reused for any request within
    /// both; a render target whose format changes is reallocated at the
    /// requested size. `packed_rgb_intermediate` counts up to four
    /// intermediate textures, each allocated at the size of a destination and
    /// reused for a destination it holds within twice the destination's
    /// texels. Source upload, proto and mask textures are reallocated when
    /// their dimensions change and reused otherwise; on Adreno the NV source
    /// textures are recreated for every upload.
    ///
    /// To pre-allocate, the caller warms each convert path up with converts
    /// of the largest frame, of a crop offset one pixel from the frame origin
    /// and one pixel short of the frame on each axis, and of a strict
    /// sub-region crop of near-full size; later converts of smaller crops
    /// then allocate nothing.
    ///
    /// # Errors
    ///
    /// `Internal` when the worker has exited or is shutting down, or the
    /// worker's error after a panic poisoned it.
    pub fn buffer_stats(&self) -> Result<Vec<edgefirst_tensor::BufferStats>, Error> {
        let (send, recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::BufferStats(send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Completes the GL work issued so far, then frees every buffer and
    /// texture [`Self::buffer_stats`] lists, on the GL worker. Framebuffers
    /// and textures that reference imported buffers are recreated, so none
    /// keeps a freed buffer alive. Allocation and use counts are kept. The
    /// next convert allocates the buffers it needs again.
    ///
    /// # Errors
    ///
    /// `Internal` when the worker has exited or is shutting down, or the
    /// worker's error after a panic poisoned it.
    pub fn release_buffers(&mut self) -> Result<(), Error> {
        let (send, recv) = tokio::sync::oneshot::channel();
        self.sender
            .as_ref()
            .ok_or_else(|| Error::Internal("GL processor is shutting down".to_string()))?
            .blocking_send(GLProcessorMessage::ReleaseBuffers(send))
            .map_err(|_| Error::Internal("GL converter thread exited".to_string()))?;
        recv.blocking_recv().map_err(|_| {
            Error::Internal("GL converter error messaging closed without update".to_string())
        })?
    }

    /// Create a PBO-backed [`Tensor<u8>`](edgefirst_tensor::Tensor) image on the GL thread,
    /// declared [`CpuAccess::ReadWrite`](edgefirst_tensor::CpuAccess).
    pub fn create_pbo_image(
        &self,
        width: usize,
        height: usize,
        format: edgefirst_tensor::PixelFormat,
    ) -> Result<edgefirst_tensor::Tensor<u8>, Error> {
        let sender = self
            .sender
            .as_ref()
            .ok_or(Error::OpenGl("GL processor is shutting down".to_string()))?;

        let size = pbo_elem_count(width, height, format)
            .filter(|&s| s != 0)
            .ok_or_else(|| Error::OpenGl("Invalid image dimensions".to_string()))?;

        // Allocate PBO on the GL thread
        let (tx, rx) = tokio::sync::oneshot::channel();
        sender
            .blocking_send(GLProcessorMessage::PboCreate(size, tx))
            .map_err(|_| Error::OpenGl("GL thread channel closed".to_string()))?;
        let buffer_id = rx
            .blocking_recv()
            .map_err(|_| Error::OpenGl("GL thread did not respond".to_string()))??;

        let ops: std::sync::Arc<dyn edgefirst_tensor::PboOps> = std::sync::Arc::new(GlPboOps {
            sender: sender.downgrade(),
            worker_id: self.worker_id,
        });
        let owned_ops = ops.clone();

        let shape = pbo_shape(width, height, format);

        let pbo_tensor =
            edgefirst_tensor::PboTensor::<u8>::from_pbo(buffer_id, size, &shape, None, ops)
                .map_err(|e| Error::OpenGl(format!("PBO tensor creation failed: {e:?}")))?;
        let mut tensor = edgefirst_tensor::Tensor::from_pbo(pbo_tensor)
            .map_err(|e| Error::OpenGl(format!("PBO tensor wrap failed: {e:?}")))?;
        tensor
            .set_format(format)
            .map_err(|e| Error::OpenGl(format!("Failed to set format on PBO tensor: {e:?}")))?;
        // Register the PBO with CUDA (best-effort; no-op without libcudart).
        register_pbo_cuda(&mut tensor, buffer_id, size, sender);
        self.owned_pbos.insert(tensor.pbo_vtable_ptr(), &owned_ops);
        Ok(tensor)
    }

    /// Create a PBO-backed [`TensorDyn`] image on the GL thread with the given dtype.
    ///
    /// Sizes the underlying GL buffer by `elems * dtype.size()` and wraps it in
    /// the appropriately-typed [`PboTensor`]. Supports `DType::U8`, `DType::F16`,
    /// and `DType::F32`; returns an error for other dtypes.
    pub(crate) fn create_pbo_image_dtype(
        &self,
        width: usize,
        height: usize,
        format: edgefirst_tensor::PixelFormat,
        dtype: edgefirst_tensor::DType,
    ) -> Result<TensorDyn, Error> {
        let sender = self
            .sender
            .as_ref()
            .ok_or(Error::OpenGl("GL processor is shutting down".to_string()))?;

        let elems = pbo_elem_count(width, height, format)
            .filter(|&e| e != 0)
            .ok_or_else(|| Error::OpenGl("Invalid image dimensions".to_string()))?;

        let size = elems
            .checked_mul(dtype.size())
            .ok_or_else(|| Error::OpenGl("PBO size overflow".to_string()))?;

        // Allocate PBO on the GL thread
        let (tx, rx) = tokio::sync::oneshot::channel();
        sender
            .blocking_send(GLProcessorMessage::PboCreate(size, tx))
            .map_err(|_| Error::OpenGl("GL thread channel closed".to_string()))?;
        let buffer_id = rx
            .blocking_recv()
            .map_err(|_| Error::OpenGl("GL thread did not respond".to_string()))??;

        let ops: std::sync::Arc<dyn edgefirst_tensor::PboOps> = std::sync::Arc::new(GlPboOps {
            sender: sender.downgrade(),
            worker_id: self.worker_id,
        });
        let owned_ops = ops.clone();

        let shape = pbo_shape(width, height, format);

        let map_err = |e: edgefirst_tensor::Error| {
            Error::OpenGl(format!("PBO tensor creation failed: {e:?}"))
        };
        let set_err = |e: edgefirst_tensor::Error| {
            Error::OpenGl(format!("Failed to set format on PBO tensor: {e:?}"))
        };

        let tensor = match dtype {
            edgefirst_tensor::DType::U8 => {
                let pbo =
                    edgefirst_tensor::PboTensor::<u8>::from_pbo(buffer_id, size, &shape, None, ops)
                        .map_err(map_err)?;
                let mut t = edgefirst_tensor::Tensor::from_pbo(pbo).map_err(map_err)?;
                t.set_format(format).map_err(set_err)?;
                register_pbo_cuda(&mut t, buffer_id, size, sender);
                TensorDyn::from(t)
            }
            edgefirst_tensor::DType::F16 => {
                let pbo = edgefirst_tensor::PboTensor::<edgefirst_tensor::f16>::from_pbo(
                    buffer_id, size, &shape, None, ops,
                )
                .map_err(map_err)?;
                let mut t = edgefirst_tensor::Tensor::from_pbo(pbo).map_err(map_err)?;
                t.set_format(format).map_err(set_err)?;
                register_pbo_cuda(&mut t, buffer_id, size, sender);
                TensorDyn::from(t)
            }
            edgefirst_tensor::DType::F32 => {
                let pbo = edgefirst_tensor::PboTensor::<f32>::from_pbo(
                    buffer_id, size, &shape, None, ops,
                )
                .map_err(map_err)?;
                let mut t = edgefirst_tensor::Tensor::from_pbo(pbo).map_err(map_err)?;
                t.set_format(format).map_err(set_err)?;
                register_pbo_cuda(&mut t, buffer_id, size, sender);
                TensorDyn::from(t)
            }
            other => return Err(Error::OpenGl(format!("unsupported PBO dtype {other:?}"))),
        };
        self.owned_pbos.insert(tensor.pbo_vtable_ptr(), &owned_ops);
        Ok(tensor)
    }

    /// Whether an NV source uploaded rather than imported goes into freshly
    /// created luma and chroma textures on every convert, each counted as an
    /// allocation of `nv_luma_texture` and `nv_chroma_texture` in
    /// [`Self::buffer_stats`].
    #[doc(hidden)]
    pub fn recreates_uploaded_nv_textures(&self) -> bool {
        self.caps.recreates_uploaded_nv_textures
    }

    /// Whether the driver keeps fence descriptors open across converts and
    /// closes them later in batches.
    #[doc(hidden)]
    pub fn defers_fence_fd_close(&self) -> bool {
        self.caps.defers_fence_fd_close
    }

    /// Returns the active transfer backend.
    pub(crate) fn transfer_backend(&self) -> TransferBackend {
        self.caps.transfer_backend
    }

    /// Report which float dtypes the GPU can render to. Values are probed
    /// once at construction time and adjusted for driver quirks.
    pub(crate) fn supported_render_dtypes(&self) -> crate::RenderDtypeSupport {
        self.caps.render_dtypes
    }

    /// The CPU access `convert` needs on a `format`/`dtype` destination held
    /// in `memory` when it renders it from an RGBA or NV source (`Write` for
    /// a host-memory readback, else `None`), or `None` when it declines it to
    /// the CPU fallback. An NV12 destination is reported as declined.
    pub(crate) fn dst_cpu_access(
        &self,
        memory: edgefirst_tensor::TensorMemory,
        format: edgefirst_tensor::PixelFormat,
        dtype: edgefirst_tensor::DType,
    ) -> Option<edgefirst_tensor::CpuAccess> {
        use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorMemory};
        let renders = match dtype {
            DType::U8 | DType::I8 => GLProcessorST::dst_format_renderable(
                self.caps.transfer_backend,
                memory,
                format,
                self.caps.has_bgra,
                false,
            ),
            DType::F16 | DType::F32 => {
                super::float_dispatch::classify_float_render(
                    PixelFormat::Rgba,
                    format,
                    dtype,
                    memory,
                    self.caps.render_dtypes,
                    <super::platform::Platform as super::platform::GlPlatform>::ZERO_COPY_FLOAT,
                ) != super::float_dispatch::FloatRenderPath::None
            }
            _ => false,
        };
        let readback = matches!(memory, TensorMemory::Mem | TensorMemory::Shm);
        renders.then_some(if readback {
            CpuAccess::Write
        } else {
            CpuAccess::None
        })
    }
}

impl Drop for GLProcessorThreaded {
    fn drop(&mut self) {
        // Closing the channel ends the worker loop, which drops the
        // `GLProcessorST` it owns; the join waits for that.
        drop(self.sender.take());
        let _ = self.handle.take().and_then(|h| h.join().ok());
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::{pbo_elem_count, pbo_shape, GLProcessorThreaded, GlPboOps};
    use edgefirst_tensor::{PixelFormat, TensorTrait};

    #[test]
    fn a_dropped_reply_sender_is_an_error_in_both_wait_modes() {
        for spin in [false, true] {
            let (send, recv) = tokio::sync::oneshot::channel::<u32>();
            drop(send);
            assert_eq!(super::recv_reply(recv, spin), Err(super::ReplyLost));
        }
    }

    #[test]
    fn a_reply_sender_dropped_while_polling_is_an_error() {
        let (send, recv) = tokio::sync::oneshot::channel::<u32>();
        let dropper = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(1));
            drop(send);
        });
        assert_eq!(super::recv_reply(recv, true), Err(super::ReplyLost));
        dropper.join().unwrap();
    }

    #[test]
    fn a_reply_arrives_before_and_after_the_polling_budget() {
        for spin in [false, true] {
            let (send, recv) = tokio::sync::oneshot::channel();
            send.send(7u32).unwrap();
            assert_eq!(super::recv_reply(recv, spin), Ok(7));

            let (send, recv) = tokio::sync::oneshot::channel();
            let late = std::thread::spawn(move || {
                std::thread::sleep(crate::opengl_headless::cpu_latency::SPIN_BUDGET * 5);
                send.send(9u32).unwrap();
            });
            assert_eq!(super::recv_reply(recv, spin), Ok(9));
            late.join().unwrap();
        }
    }

    #[test]
    fn elem_count_per_format() {
        assert_eq!(pbo_elem_count(8, 4, PixelFormat::Rgba), Some(8 * 4 * 4));
        assert_eq!(pbo_elem_count(8, 4, PixelFormat::Rgb), Some(8 * 4 * 3));
        assert_eq!(pbo_elem_count(8, 4, PixelFormat::Nv12), Some(8 * 4 * 3 / 2));
        assert_eq!(pbo_elem_count(8, 4, PixelFormat::Nv16), Some(8 * 4 * 2));
    }

    #[test]
    fn elem_count_overflow_is_none() {
        assert_eq!(pbo_elem_count(usize::MAX, 2, PixelFormat::Rgba), None);
        assert_eq!(pbo_elem_count(usize::MAX, 1, PixelFormat::Rgb), None);
    }

    #[test]
    fn shape_per_format() {
        assert_eq!(pbo_shape(8, 4, PixelFormat::PlanarRgb), vec![3, 4, 8]);
        assert_eq!(pbo_shape(8, 4, PixelFormat::Nv12), vec![4 * 3 / 2, 8]);
        assert_eq!(pbo_shape(8, 4, PixelFormat::Nv16), vec![4 * 2, 8]);
        assert_eq!(pbo_shape(8, 4, PixelFormat::Rgba), vec![4, 8, 4]);
    }

    /// A second map of one GL buffer through another `PboHandle` is refused until the first is released.
    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn concurrent_maps_from_two_independent_handles_on_one_buffer_do_not_corrupt_gl_state() {
        let gl = match GLProcessorThreaded::new(None) {
            Ok(gl) => gl,
            Err(e) => {
                crate::test_support::report_skip(&format!(
                    "concurrent_maps_from_two_independent_handles... - \
                     OpenGL not available: {e:?}"
                ));
                return;
            }
        };
        let tensor_a = gl
            .create_pbo_image(64, 64, PixelFormat::Rgba)
            .expect("a PBO on a live GL context");
        let buffer_id = tensor_a.pbo_id().expect("just created a PBO tensor");
        let size = tensor_a.capacity_bytes();
        let shape = tensor_a.shape().to_vec();

        // A second, independent PboHandle for the same GL buffer.
        let ops_b: std::sync::Arc<dyn edgefirst_tensor::PboOps> = std::sync::Arc::new(GlPboOps {
            sender: gl.sender.as_ref().unwrap().downgrade(),
            worker_id: gl.worker_id,
        });
        let tensor_b =
            edgefirst_tensor::PboTensor::<u8>::from_pbo(buffer_id, size, &shape, None, ops_b)
                .expect("from_pbo against a real, already-created buffer_id must succeed");

        let map_a = tensor_a.map().expect("first map must succeed");

        let map_b_result = tensor_b.map();
        // Assert the specific already-mapped refusal.
        let Err(map_b_err) = map_b_result else {
            panic!(
                "a second, independent handle mapping the SAME real buffer while the \
                     first mapping is still open must be refused, not silently succeed"
            );
        };
        let msg = format!("{map_b_err:?}");
        assert!(
            msg.contains("already mapped"),
            "must be refused specifically by the GL-thread-level reservation check \
             (mapped_pbo_buffers), not some other error path: {msg}"
        );

        drop(map_a);

        let map_b_after = tensor_b.map();
        assert!(
            map_b_after.is_ok(),
            "after the first handle's mapping releases, the second handle must be able to \
             map the same buffer: {map_b_after:?}"
        );
    }
}
