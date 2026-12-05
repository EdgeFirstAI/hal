// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The NEON semantic argmax under a refusing allocator: it declines with its
//! output unwritten, and once allocation succeeds it returns the scalar argmax.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(target_arch = "aarch64")]

use edgefirst_alloc_fault::{fail_allocations_from, FailingAllocator, THRESHOLD};
use edgefirst_kernels::prim::neon_semantic::SemanticScore;

#[global_allocator]
static ALLOCATOR: FailingAllocator = FailingAllocator;

/// Classes whose 16-pixel `u8` tile reaches [`THRESHOLD`].
const CLASSES: usize = 2 * THRESHOLD / 16;

/// Sentinel the declined kernels must leave in their output.
const UNWRITTEN: u16 = 0xBEEF;

/// The first class holding the largest score of each of `n` pixels, with
/// class `c` of pixel `i` at `src[c * cs + i * ps]`.
fn scalar_argmax(src: &[u8], cs: usize, ps: usize, n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let mut best = 0;
            for c in 1..CLASSES {
                if src[c * cs + i * ps] > src[best * cs + i * ps] {
                    best = c;
                }
            }
            best as u16
        })
        .collect()
}

/// Scores with one winning class per pixel, distinct across pixels.
fn scores(n: usize, index: impl Fn(usize, usize) -> usize) -> Vec<u8> {
    let mut src = vec![0u8; CLASSES * n];
    for i in 0..n {
        for c in 0..CLASSES {
            src[index(c, i)] = ((c * 31 + i * 7) % 200) as u8;
        }
        src[index((i * 997 + 13) % CLASSES, i)] = 250;
    }
    src
}

#[test]
fn a_short_planar_argmax_declines_unwritten_and_retries_to_the_scalar_result() {
    const N: usize = 9;
    let _held = fail_allocations_from(usize::MAX);
    let src = scores(N, |c, i| c * N + i);
    let want = scalar_argmax(&src, N, 1, N);
    let mut dst = vec![UNWRITTEN; N];
    drop(_held);
    {
        let _armed = fail_allocations_from(THRESHOLD);
        assert!(!u8::argmax_planar_neon(&src, N, CLASSES, &mut dst));
        assert!(dst.iter().all(|&v| v == UNWRITTEN));
    }
    let _held = fail_allocations_from(usize::MAX);
    assert!(u8::argmax_planar_neon(&src, N, CLASSES, &mut dst));
    assert_eq!(dst, want);
}

#[test]
fn an_interleaved_argmax_declines_unwritten_and_retries_to_the_scalar_result() {
    const N: usize = 40;
    let _held = fail_allocations_from(usize::MAX);
    let src = scores(N, |c, i| i * CLASSES + c);
    let want = scalar_argmax(&src, 1, CLASSES, N);
    let mut dst = vec![UNWRITTEN; N];
    drop(_held);
    {
        let _armed = fail_allocations_from(THRESHOLD);
        assert!(!u8::argmax_interleaved_neon(&src, CLASSES, &mut dst));
        assert!(dst.iter().all(|&v| v == UNWRITTEN));
    }
    let _held = fail_allocations_from(usize::MAX);
    assert!(u8::argmax_interleaved_neon(&src, CLASSES, &mut dst));
    assert_eq!(dst, want);
}
