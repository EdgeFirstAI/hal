//! Global allocator that returns null for large requests while armed.

#![cfg_attr(test, allow(clippy::disallowed_methods, clippy::disallowed_macros))]
#![deny(missing_docs)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

/// Smallest request size, in bytes, that the tests in this workspace arm for.
pub const THRESHOLD: usize = 64 * 1024;

static ARMED_FROM: AtomicUsize = AtomicUsize::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static ARMING: Mutex<()> = Mutex::new(());

/// Global allocator that forwards to the system allocator and returns null
/// for allocations and reallocations of at least the armed size, except on
/// a thread that is panicking.
pub struct FailingAllocator;

fn should_fail(size: usize) -> bool {
    let from = ARMED_FROM.load(Ordering::SeqCst);
    if from != 0 && size >= from && !std::thread::panicking() {
        FAILED.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        false
    }
}

// SAFETY: every method forwards to `System` with unchanged arguments, or
// returns null, which the `GlobalAlloc` contract allows for any request.
unsafe impl GlobalAlloc for FailingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_fail(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_fail(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if should_fail(new_size) {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Guard returned by [`fail_allocations_from`]; dropping it disarms the
/// allocator and lets the next armed section start.
pub struct Armed {
    _guard: MutexGuard<'static, ()>,
}

impl Drop for Armed {
    fn drop(&mut self) {
        ARMED_FROM.store(0, Ordering::SeqCst);
    }
}

/// Makes allocations and reallocations of `bytes` or more fail on every
/// thread that is not panicking until the returned guard is dropped. Blocks
/// while another armed section is live. A `bytes` of zero arms nothing.
pub fn fail_allocations_from(bytes: usize) -> Armed {
    let guard = ARMING.lock().unwrap_or_else(|e| e.into_inner());
    ARMED_FROM.store(bytes, Ordering::SeqCst);
    Armed { _guard: guard }
}

/// Number of requests failed since process start.
pub fn failed_allocations() -> u64 {
    FAILED.load(Ordering::Relaxed)
}
