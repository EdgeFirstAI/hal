// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! A global allocator for the allocation-failure tests: refuses large
//! requests on a thread that armed it.
//!
//! Test support only, `#[path]`-included by the image and codec C-API
//! leaves' unit tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static FAIL_FROM: Cell<usize> = const { Cell::new(0) };
}

/// Whether a request of `size` bytes is refused on the calling thread.
fn refused(size: usize) -> bool {
    FAIL_FROM
        .try_with(|f| f.get() != 0 && size >= f.get())
        .unwrap_or(false)
}

struct Refusing;

// SAFETY: forwards every call it does not refuse to `System`.
unsafe impl GlobalAlloc for Refusing {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if refused(l.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOC: Refusing = Refusing;

/// Disarms [`fail_from`] when dropped.
pub(crate) struct Armed;

impl Drop for Armed {
    fn drop(&mut self) {
        let _ = FAIL_FROM.try_with(|f| f.set(0));
    }
}

/// Makes allocations of `bytes` or more on the calling thread fail until the
/// returned guard is dropped.
pub(crate) fn fail_from(bytes: usize) -> Armed {
    FAIL_FROM.with(|f| f.set(bytes));
    Armed
}
