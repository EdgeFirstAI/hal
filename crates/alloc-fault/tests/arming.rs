#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use edgefirst_alloc_fault::{
    fail_allocations_from, failed_allocations, FailingAllocator, THRESHOLD,
};

#[global_allocator]
static A: FailingAllocator = FailingAllocator;

#[test]
fn armed_large_reservations_fail_and_small_ones_succeed() {
    let before = failed_allocations();
    {
        let _armed = fail_allocations_from(THRESHOLD);
        let mut big: Vec<u8> = Vec::new();
        assert!(big.try_reserve(THRESHOLD).is_err());
        let mut small: Vec<u8> = Vec::new();
        assert!(small.try_reserve(1024).is_ok());
        let t = std::thread::spawn(|| Vec::<u8>::new().try_reserve(THRESHOLD).is_err());
        assert!(t.join().unwrap());
    }
    assert!(failed_allocations() >= before + 2);
    let _held = fail_allocations_from(usize::MAX);
    assert!(Vec::<u8>::new().try_reserve(THRESHOLD).is_ok());
}

#[test]
fn realloc_and_zeroed_are_checked() {
    let _armed = fail_allocations_from(THRESHOLD);
    let mut v: Vec<u8> = Vec::with_capacity(16);
    v.push(1);
    assert!(v.try_reserve_exact(THRESHOLD).is_err());
    assert_eq!(v[0], 1);
    let z = vec![0u8; 1024];
    assert!(z.iter().all(|b| *b == 0));

    use std::alloc::{GlobalAlloc, Layout};
    let large = Layout::from_size_align(THRESHOLD, 8).unwrap();
    // SAFETY: a non-zero-sized layout; a null result is not dereferenced.
    assert!(unsafe { A.alloc_zeroed(large) }.is_null());
    let small = Layout::from_size_align(1024, 8).unwrap();
    // SAFETY: a non-zero-sized layout; the block is read within its size and
    // freed with the layout it was allocated with.
    unsafe {
        let p = A.alloc_zeroed(small);
        assert!(!p.is_null());
        assert!(std::slice::from_raw_parts(p, 1024).iter().all(|b| *b == 0));
        A.dealloc(p, small);
    }
}

#[test]
fn poisoned_arming_does_not_cascade() {
    let r = std::thread::spawn(|| {
        let _armed = fail_allocations_from(THRESHOLD);
        panic!("poison");
    })
    .join();
    assert!(r.is_err());
    let _armed = fail_allocations_from(THRESHOLD);
}

#[test]
fn a_panicking_thread_allocates_while_armed() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static RESERVED: AtomicBool = AtomicBool::new(false);
    struct ReserveOnUnwind;
    impl Drop for ReserveOnUnwind {
        fn drop(&mut self) {
            let ok = Vec::<u8>::new().try_reserve(THRESHOLD).is_ok();
            RESERVED.store(ok, Ordering::SeqCst);
        }
    }
    let r = std::thread::spawn(|| {
        let _armed = fail_allocations_from(THRESHOLD);
        let _reserve = ReserveOnUnwind;
        panic!("unwind");
    })
    .join();
    assert!(r.is_err());
    assert!(RESERVED.load(Ordering::SeqCst));
}
