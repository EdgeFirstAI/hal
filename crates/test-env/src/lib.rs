// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Checks, made when a HAL test binary starts, that the host offers what the
//! test lane requires.
//!
//! A test binary that expands [`launch_check!`] checks the DMA heap before its
//! first test runs, and acts on what it finds:
//!
//! | Lane | The heap | At launch |
//! |------|----------|-----------|
//! | `HAL_TEST_REQUIRE_DMA=1` | anything but [`DmaHeap::Usable`] | refuses to run |
//! | `HAL_TEST_REQUIRE_NO_DMA=1` | [`DmaHeap::Usable`] | refuses to run |
//! | neither | [`DmaHeap::Denied`] | warns that its DMA tests skip |
//!
//! A refusal writes one line, `ENVIRONMENT: <binary> cannot run its tests on
//! this host: <reason>`, to stderr and exits with status 1; a warning writes
//! `WARNING: <binary>: <reason>` and runs. Listing the tests (`--list`) makes
//! no check. The checks run on Linux only.
//!
//! [`dma_requirement`] says whether the DMA tests must run, and why. Outside a
//! `HAL_TEST_REQUIRE_NO_DMA=1` lane they must when `HAL_TEST_REQUIRE_DMA=1` is
//! set or the heap is [`DmaHeap::Usable`] or [`DmaHeap::Failing`]; they may
//! skip when it is [`DmaHeap::Denied`] or [`DmaHeap::Absent`].
//!
//! `hal-preflight dma-heap` makes the heap check from a shell.

#![cfg_attr(test, allow(clippy::disallowed_methods, clippy::disallowed_macros))]
#![deny(missing_docs)]

#[doc(hidden)]
pub use ctor;

/// The DMA heaps a DMA-BUF allocation tries, in order.
pub const DMA_HEAPS: [&str; 2] = ["/dev/dma_heap/linux,cma", "/dev/dma_heap/system"];

/// Bytes the DMA heap check allocates, maps and reads back.
pub const DMA_CHECK_BYTES: usize = 4096;

/// What the DMA heap check found. Each variant other than `Usable` holds every
/// heap tried with its error, joined by `; `.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DmaHeap {
    /// The path of the first of [`DMA_HEAPS`] that allocated
    /// [`DMA_CHECK_BYTES`] bytes which mapped, wrote and read back intact.
    Usable(String),
    /// No heap passed, and none failed except by refusing this user
    /// permission; at least one refused it.
    Denied(String),
    /// No heap node exists, or the target has no DMA heaps.
    Absent(String),
    /// No heap passed, and at least one failed other than by being absent or
    /// refusing permission.
    Failing(String),
}

/// The DMA heap check, made once per process.
pub fn dma_heap() -> &'static DmaHeap {
    static HEAP: std::sync::OnceLock<DmaHeap> = std::sync::OnceLock::new();
    HEAP.get_or_init(|| first_heap(&DMA_HEAPS))
}

/// `true` when `HAL_TEST_REQUIRE_DMA=1` is set.
pub fn dma_required() -> bool {
    flag("HAL_TEST_REQUIRE_DMA")
}

/// `true` when `HAL_TEST_REQUIRE_NO_DMA=1` is set.
pub fn no_dma_required() -> bool {
    flag("HAL_TEST_REQUIRE_NO_DMA")
}

fn flag(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

/// Why this process's DMA tests must run rather than skip, or `None` when they
/// may skip: [`requirement`] for this lane and [`dma_heap`].
pub fn dma_requirement() -> Option<String> {
    requirement(dma_required(), no_dma_required(), dma_heap())
}

/// Why DMA tests must run rather than skip in a lane that sets
/// `HAL_TEST_REQUIRE_DMA=1` (`require_dma`) or `HAL_TEST_REQUIRE_NO_DMA=1`
/// (`require_no_dma`) on a host whose heap check found `heap`, or `None` when
/// they may skip.
pub fn requirement(require_dma: bool, require_no_dma: bool, heap: &DmaHeap) -> Option<String> {
    if require_no_dma {
        return None;
    }
    if require_dma {
        return Some("HAL_TEST_REQUIRE_DMA=1 is set".to_string());
    }
    match heap {
        DmaHeap::Usable(path) => Some(format!("the DMA heap {path} allocates on this host")),
        DmaHeap::Failing(why) => Some(format!("a DMA heap on this host fails ({why})")),
        DmaHeap::Denied(_) | DmaHeap::Absent(_) => None,
    }
}

/// What a test binary does when it starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Launch {
    /// Runs its tests.
    Run,
    /// Runs its tests after a warning.
    Warn(String),
    /// Refuses to run, for the reason given.
    Refuse(String),
}

/// What a test binary does when it starts, in a lane that sets
/// `HAL_TEST_REQUIRE_DMA=1` (`require_dma`) or `HAL_TEST_REQUIRE_NO_DMA=1`
/// (`require_no_dma`) on a host whose heap check found `heap`.
pub fn launch(require_dma: bool, require_no_dma: bool, heap: &DmaHeap) -> Launch {
    match heap {
        DmaHeap::Usable(path) if require_no_dma => Launch::Refuse(format!(
            "HAL_TEST_REQUIRE_NO_DMA=1 but the DMA heap {path} allocates"
        )),
        DmaHeap::Denied(why) | DmaHeap::Absent(why) | DmaHeap::Failing(why) if require_dma => {
            Launch::Refuse(format!(
                "HAL_TEST_REQUIRE_DMA=1 but no DMA heap allocates ({why})"
            ))
        }
        DmaHeap::Denied(why) if !require_no_dma => Launch::Warn(format!(
            "no permission to use a DMA heap, so its DMA tests skip ({why})"
        )),
        _ => Launch::Run,
    }
}

/// Checks the host against what the lane requires. Exits the process with
/// status 1, after one `ENVIRONMENT:` line on stderr, when it falls short;
/// writes one `WARNING:` line when the DMA tests will skip for want of
/// permission.
///
/// Does nothing outside Linux.
pub fn launch_check() {
    #[cfg(target_os = "linux")]
    {
        let args = command_line();
        if args.iter().skip(1).any(|arg| arg == "--list") {
            return;
        }
        let program = || {
            args.first()
                .and_then(|arg0| std::path::Path::new(arg0).file_name())
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "this test binary".to_string())
        };
        match launch(dma_required(), no_dma_required(), dma_heap()) {
            Launch::Run => {}
            Launch::Warn(reason) => eprintln!("WARNING: {}: {reason}", program()),
            Launch::Refuse(reason) => {
                eprintln!(
                    "ENVIRONMENT: {} cannot run its tests on this host: {reason}",
                    program()
                );
                std::process::exit(1);
            }
        }
    }
}

/// This process's arguments, read from `/proc/self/cmdline`.
#[cfg(target_os = "linux")]
fn command_line() -> Vec<String> {
    std::fs::read("/proc/self/cmdline")
        .map(|raw| {
            raw.split(|&b| b == 0)
                .filter(|arg| !arg.is_empty())
                .map(|arg| String::from_utf8_lossy(arg).into_owned())
                .collect()
        })
        .unwrap_or_default()
}

/// Makes the test binary that expands it run [`launch_check`] when it starts,
/// before its first test.
#[macro_export]
macro_rules! launch_check {
    () => {
        #[cfg(not(miri))]
        $crate::ctor::declarative::ctor! {
            #[ctor(unsafe)]
            fn edgefirst_test_env_launch_check() {
                $crate::launch_check();
            }
        }
    };
}

/// The first of `paths` whose heap passes [`check_heap`], or, when none does,
/// what their errors amount to.
fn first_heap(paths: &[&'static str]) -> DmaHeap {
    let (mut denied, mut failing) = (false, false);
    let mut failures = String::new();
    for &path in paths {
        let e = match check_heap(path) {
            Ok(()) => return DmaHeap::Usable(path.to_string()),
            Err(e) => e,
        };
        match e.kind() {
            std::io::ErrorKind::NotFound | std::io::ErrorKind::Unsupported => {}
            std::io::ErrorKind::PermissionDenied => denied = true,
            _ => failing = true,
        }
        if !failures.is_empty() {
            failures.push_str("; ");
        }
        failures.push_str(path);
        failures.push_str(": ");
        failures.push_str(&e.to_string());
    }
    if failing {
        DmaHeap::Failing(failures)
    } else if denied {
        DmaHeap::Denied(failures)
    } else {
        DmaHeap::Absent(failures)
    }
}

/// Allocates [`DMA_CHECK_BYTES`] bytes from the heap at `path`, maps them,
/// writes a pattern and reads it back.
#[cfg(all(target_os = "linux", not(miri)))]
fn check_heap(path: &str) -> std::io::Result<()> {
    use nix::sys::mman::{mmap, munmap, MapFlags, ProtFlags};
    use std::num::NonZeroUsize;

    let heap = dma_heap::Heap::new(dma_heap::HeapKind::Custom(path.into()))?;
    let buffer = heap.allocate(DMA_CHECK_BYTES)?;
    let len = NonZeroUsize::new(DMA_CHECK_BYTES).ok_or(std::io::ErrorKind::InvalidInput)?;
    // SAFETY: maps a new buffer of `len` bytes from its own file descriptor,
    // which stays open until after the mapping is removed.
    let map = unsafe {
        mmap(
            None,
            len,
            ProtFlags::PROT_READ | ProtFlags::PROT_WRITE,
            MapFlags::MAP_SHARED,
            &buffer,
            0,
        )
    }?;
    let base = map.as_ptr().cast::<u8>();
    for i in 0..DMA_CHECK_BYTES {
        // SAFETY: `i` is within the mapping, which is writable and private to
        // this function.
        unsafe { base.add(i).write_volatile(i as u8) };
    }
    // SAFETY: as for the writes, read-only.
    let intact = (0..DMA_CHECK_BYTES).all(|i| unsafe { base.add(i).read_volatile() } == i as u8);
    // SAFETY: removes the mapping made above; `base` is not used afterwards.
    unsafe { munmap(map, DMA_CHECK_BYTES) }?;
    if intact {
        Ok(())
    } else {
        Err(std::io::Error::other(
            "the mapped buffer did not read back what was written to it",
        ))
    }
}

#[cfg(any(not(target_os = "linux"), miri))]
fn check_heap(_path: &str) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "no DMA heap check on this target",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const USABLE: fn() -> DmaHeap = || DmaHeap::Usable("/dev/dma_heap/system".into());
    const DENIED: fn() -> DmaHeap = || DmaHeap::Denied("/dev/dma_heap/system: denied".into());
    const ABSENT: fn() -> DmaHeap = || DmaHeap::Absent("/dev/dma_heap/system: missing".into());
    const FAILING: fn() -> DmaHeap = || DmaHeap::Failing("/dev/dma_heap/system: ENOTTY".into());

    #[test]
    fn dma_tests_must_run_on_a_heap_that_allocates_or_fails() {
        assert!(requirement(false, false, &USABLE())
            .unwrap()
            .contains("/dev/dma_heap/system"));
        assert!(requirement(false, false, &FAILING())
            .unwrap()
            .contains("ENOTTY"));
    }

    #[test]
    fn dma_tests_may_skip_where_permission_is_refused_or_there_is_no_heap() {
        assert_eq!(requirement(false, false, &DENIED()), None);
        assert_eq!(requirement(false, false, &ABSENT()), None);
    }

    #[test]
    fn the_lane_s_requirement_outranks_the_heap() {
        for heap in [USABLE(), DENIED(), ABSENT(), FAILING()] {
            let why = requirement(true, false, &heap).unwrap();
            assert!(why.contains("HAL_TEST_REQUIRE_DMA=1"), "{why}");
            assert_eq!(requirement(false, true, &heap), None);
        }
    }

    #[test]
    fn a_lane_that_requires_dma_refuses_any_heap_that_does_not_allocate() {
        assert_eq!(launch(true, false, &USABLE()), Launch::Run);
        for heap in [DENIED(), ABSENT(), FAILING()] {
            let Launch::Refuse(reason) = launch(true, false, &heap) else {
                panic!("{heap:?} did not refuse");
            };
            assert!(reason.contains("HAL_TEST_REQUIRE_DMA=1"), "{reason}");
            assert!(reason.contains("/dev/dma_heap/system: "), "{reason}");
        }
    }

    #[test]
    fn a_lane_that_requires_no_dma_refuses_a_heap_that_allocates() {
        let Launch::Refuse(reason) = launch(false, true, &USABLE()) else {
            panic!("a usable heap did not refuse");
        };
        assert!(reason.contains("HAL_TEST_REQUIRE_NO_DMA=1"), "{reason}");
        for heap in [DENIED(), ABSENT(), FAILING()] {
            assert_eq!(launch(false, true, &heap), Launch::Run);
        }
    }

    #[test]
    fn a_lane_that_requires_nothing_warns_only_when_permission_is_refused() {
        let Launch::Warn(reason) = launch(false, false, &DENIED()) else {
            panic!("a refused heap did not warn");
        };
        assert!(reason.contains("denied"), "{reason}");
        for heap in [USABLE(), ABSENT(), FAILING()] {
            assert_eq!(launch(false, false, &heap), Launch::Run);
        }
    }

    #[test]
    fn heaps_that_are_missing_are_absent() {
        let heap = first_heap(&[
            "/dev/dma_heap/no-such-heap-a",
            "/dev/dma_heap/no-such-heap-b",
        ]);
        let DmaHeap::Absent(why) = heap else {
            panic!("{heap:?}");
        };
        assert!(why.starts_with("/dev/dma_heap/no-such-heap-a: "), "{why}");
        assert!(why.contains("; /dev/dma_heap/no-such-heap-b: "), "{why}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_node_that_is_not_a_heap_is_failing() {
        let heap = first_heap(&["/dev/dma_heap/no-such-heap", "/dev/null"]);
        assert!(matches!(heap, DmaHeap::Failing(_)), "{heap:?}");
    }

    #[test]
    fn the_cached_check_agrees_with_a_fresh_one() {
        assert_eq!(
            std::mem::discriminant(dma_heap()),
            std::mem::discriminant(&first_heap(&DMA_HEAPS))
        );
    }
}
