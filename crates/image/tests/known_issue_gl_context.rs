// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Known-issue probes for the EGL/GL context lifecycle, the GL serialization
//! policy and GL teardown.
//!
//! Every probe is `#[ignore]`d and runs alone in its own process, with the
//! environment the audit runner supplies:
//!
//! ```text
//! cargo test -p edgefirst-image --features known-issues \
//!     --test known_issue_gl_context -- --exact <name> --ignored --nocapture \
//!     --test-threads=1
//! ```

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(all(
    feature = "opengl",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

use edgefirst_image::{ConvertOptions, EglDisplayKind, GLProcessorThreaded, ImageProcessorTrait};
#[cfg(target_os = "linux")]
use edgefirst_tensor::known_issue;
use edgefirst_tensor::known_issue::probe;
use edgefirst_tensor::{
    CpuAccess, DType, PixelFormat, Region, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};
use std::sync::{Arc, Barrier};

/// Per-channel tolerance for outputs compared across processors or against
/// an analytic value.
const TOLERANCE: u8 = 2;

/// Creates a GL processor. With the workaround on, a host without GL is
/// reported as a skip and `None` is returned.
///
/// # Panics
///
/// When creation fails with the workaround off.
fn gl_or_skip(
    kind: Option<EglDisplayKind>,
    capacity: Option<usize>,
) -> Option<GLProcessorThreaded> {
    match GLProcessorThreaded::with_cache_capacity(kind, capacity) {
        Ok(gl) => Some(gl),
        Err(e) if probe::mode() == probe::Mode::On => {
            probe::skip(&format!("no GL processor on this host: {e}"));
            None
        }
        Err(e) => panic!("no GL processor with the workaround off: {e}"),
    }
}

/// A GL processor on a worker thread of a probe.
///
/// # Panics
///
/// When creation fails.
fn gl_on_thread(kind: Option<EglDisplayKind>, capacity: Option<usize>) -> GLProcessorThreaded {
    GLProcessorThreaded::with_cache_capacity(kind, capacity)
        .unwrap_or_else(|e| panic!("GL processor creation failed: {e:?}"))
}

/// An RGBA `u8` image in `memory`.
fn rgba(width: usize, height: usize, memory: TensorMemory) -> TensorDyn {
    TensorDyn::image(
        width,
        height,
        PixelFormat::Rgba,
        DType::U8,
        Some(memory),
        CpuAccess::ReadWrite,
    )
    .unwrap_or_else(|e| panic!("allocate {width}x{height} RGBA in {memory:?}: {e}"))
}

/// Writes `pixel(x, y)` to every pixel of the RGBA image `image`.
fn fill(image: &TensorDyn, pixel: impl Fn(usize, usize) -> [u8; 4]) {
    let (width, height) = (image.width().unwrap(), image.height().unwrap());
    let tensor = image.as_u8().unwrap();
    let stride = tensor.effective_row_stride().unwrap_or(width * 4);
    let mut map = tensor.map().expect("map image for writing");
    let bytes = map.as_mut_slice();
    for y in 0..height {
        for x in 0..width {
            let at = y * stride + x * 4;
            bytes[at..at + 4].copy_from_slice(&pixel(x, y));
        }
    }
}

/// The pixels of the RGBA image `image`, row by row without row padding.
fn pixels(image: &TensorDyn) -> Vec<u8> {
    let (width, height) = (image.width().unwrap(), image.height().unwrap());
    let tensor = image.as_u8().unwrap();
    let stride = tensor.effective_row_stride().unwrap_or(width * 4);
    let map = tensor.map().expect("map image for reading");
    let bytes = map.as_slice();
    let mut out = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        out.extend_from_slice(&bytes[y * stride..y * stride + width * 4]);
    }
    out
}

/// The number of bytes of `got` further than [`TOLERANCE`] from `want`.
fn bytes_off(got: &[u8], want: &[u8]) -> usize {
    assert_eq!(got.len(), want.len(), "output sizes differ");
    got.iter()
        .zip(want)
        .filter(|(a, b)| a.abs_diff(**b) > TOLERANCE)
        .count()
}

/// The number of buffers `gl` has imported.
fn imports(gl: &GLProcessorThreaded) -> u64 {
    gl.egl_cache_stats().map_or(0, |stats| stats.total_misses())
}

/// The memory `gl` converts between on this host: the platform zero-copy
/// buffer when `gl` imports one for a convert, else heap memory. Notes the
/// choice.
fn convert_memory(gl: &mut GLProcessorThreaded) -> TensorMemory {
    let before = imports(gl);
    let converted = edgefirst_tensor::is_gpu_buffer_available() && {
        let image = |w, h| {
            TensorDyn::image(
                w,
                h,
                PixelFormat::Rgba,
                DType::U8,
                Some(TensorMemory::DmaBuf),
                CpuAccess::ReadWrite,
            )
        };
        match (image(640, 480), image(320, 240)) {
            (Ok(src), Ok(mut dst)) => {
                fill(&src, |_, _| [0, 0, 0, 255]);
                gl.convert(&src, &mut dst, None).is_ok()
            }
            _ => false,
        }
    };
    let zero_copy = converted && imports(gl) > before;
    let memory = if zero_copy {
        TensorMemory::DmaBuf
    } else {
        TensorMemory::Mem
    };
    probe::note(&format!("image memory: {memory:?}"));
    memory
}

/// Whether `memory` is the zero-copy buffer. With the workaround on, heap
/// memory is reported as a skip.
///
/// # Panics
///
/// When `memory` is heap memory with the workaround off.
fn zero_copy_or_skip(memory: TensorMemory) -> bool {
    if memory == TensorMemory::DmaBuf {
        return true;
    }
    assert!(
        probe::mode() == probe::Mode::On,
        "GL imports no zero-copy buffer with the workaround off"
    );
    probe::skip("GL imports no zero-copy buffer on this host");
    false
}

/// Converts `src` into a new `width` x `height` image in `memory` and
/// returns its pixels.
fn convert_once(
    gl: &mut GLProcessorThreaded,
    src: &TensorDyn,
    width: usize,
    height: usize,
    memory: TensorMemory,
) -> Vec<u8> {
    let mut dst = rgba(width, height, memory);
    gl.convert(src, &mut dst, None)
        .unwrap_or_else(|e| panic!("GL convert failed: {e:?}"));
    pixels(&dst)
}

/// Runs `lanes` processors, each converting its own 1280x720 source to
/// 640x480 `rounds` times on its own thread, all at once. Each processor's
/// reference output is converted beforehand with no other processor active.
/// Returns the bytes that differ from the references and the bytes compared,
/// or `None` after reporting a skip.
fn parallel_convert_mismatch(lanes: usize, rounds: usize) -> Option<(usize, usize)> {
    let mut first = gl_or_skip(None, None)?;
    let memory = convert_memory(&mut first);
    let mut prepared = Vec::with_capacity(lanes);
    let mut next = Some(first);
    for lane in 0..lanes {
        let mut gl = next.take().unwrap_or_else(|| gl_on_thread(None, None));
        let src = rgba(1280, 720, memory);
        fill(&src, |x, y| {
            [
                (x + 37 * lane) as u8,
                (y + 11 * lane) as u8,
                ((x ^ y) + lane) as u8,
                255,
            ]
        });
        let reference = convert_once(&mut gl, &src, 640, 480, memory);
        prepared.push((gl, src, reference));
    }

    let barrier = Arc::new(Barrier::new(lanes));
    let handles: Vec<_> = prepared
        .into_iter()
        .map(|(mut gl, src, reference)| {
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                let mut off = 0;
                for _ in 0..rounds {
                    let out = convert_once(&mut gl, &src, 640, 480, memory);
                    off += out.iter().zip(&reference).filter(|(a, b)| a != b).count();
                }
                (off, rounds * reference.len())
            })
        })
        .collect();
    let mut total = (0, 0);
    for handle in handles {
        let (off, compared) = handle.join().expect("convert thread panicked");
        total = (total.0 + off, total.1 + compared);
    }
    Some(total)
}

/// Fails with `token` when `mismatch` holds differing bytes.
fn report_mismatch(token: &str, mismatch: (usize, usize)) {
    let (off, compared) = mismatch;
    probe::metric("bytes_differing", off as f64);
    if off > 0 {
        probe::bug(
            token,
            &format!(
                "{off} of {compared} output bytes ({:.1}%) differ from the processor's own \
                 sequential output",
                off as f64 * 100.0 / compared as f64
            ),
        );
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/299
#[test]
#[ignore = "known-issue probe"]
fn known_issue_concurrent_contexts_convert_correctly() {
    if let Some(mismatch) = parallel_convert_mismatch(4, 200) {
        report_mismatch("concurrent-gl-mismatch", mismatch);
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/315
#[test]
#[ignore = "known-issue probe"]
fn known_issue_parallel_contexts_match_sequential_output() {
    if let Some(mismatch) = parallel_convert_mismatch(4, 50) {
        report_mismatch("parallel-output-mismatch", mismatch);
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/320
#[test]
#[ignore = "known-issue probe"]
fn known_issue_concurrent_deferred_tiles_keep_their_source_region() {
    const LANES: usize = 8;
    const ROUNDS: usize = 60;
    const SRC: (usize, usize) = (640, 480);
    const TILE: (usize, usize) = (320, 240);
    fn want(x: usize, y: usize) -> [u8; 3] {
        [
            (x * 255 / (SRC.0 - 1)) as u8,
            (y * 255 / (SRC.1 - 1)) as u8,
            ((x + y) * 255 / (SRC.0 + SRC.1 - 2)) as u8,
        ]
    }

    let Some(mut first) = gl_or_skip(None, None) else {
        return;
    };
    let memory = convert_memory(&mut first);
    drop(first);

    let barrier = Arc::new(Barrier::new(LANES));
    let handles: Vec<_> = (0..LANES)
        .map(|_| {
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let mut gl = gl_on_thread(None, None);
                let src = rgba(SRC.0, SRC.1, TensorMemory::Mem);
                fill(&src, |x, y| {
                    let [r, g, b] = want(x, y);
                    [r, g, b, 255]
                });
                let mut dst = rgba(TILE.0, TILE.1, memory);
                barrier.wait();
                let (mut bad, mut checked, mut worst) = (0usize, 0usize, 0usize);
                for _ in 0..ROUNDS {
                    for oy in [0, 120, 240] {
                        for ox in [0, 160, 320] {
                            let source = Region::new(ox, oy, TILE.0, TILE.1);
                            gl.convert_deferred(
                                &src,
                                &mut dst,
                                Some(ConvertOptions::new().source(Some(source))),
                            )
                            .unwrap_or_else(|e| panic!("deferred tile convert failed: {e:?}"));
                            gl.flush().unwrap_or_else(|e| panic!("flush failed: {e:?}"));
                            let got = pixels(&dst);
                            let off = (0..TILE.1)
                                .flat_map(|y| (0..TILE.0).map(move |x| (x, y)))
                                .filter(|&(x, y)| {
                                    let w = want(ox + x, oy + y);
                                    let at = (y * TILE.0 + x) * 4;
                                    (0..3).any(|c| got[at + c].abs_diff(w[c]) > TOLERANCE)
                                })
                                .count();
                            checked += 1;
                            if off > 0 {
                                bad += 1;
                                worst = worst.max(off);
                            }
                        }
                    }
                }
                (bad, checked, worst)
            })
        })
        .collect();
    let (mut bad, mut checked, mut worst) = (0usize, 0usize, 0usize);
    for handle in handles {
        let (b, c, w) = handle.join().expect("tile thread panicked");
        bad += b;
        checked += c;
        worst = worst.max(w);
    }
    probe::metric("bad_tiles", bad as f64);
    if bad > 0 {
        probe::bug(
            "tile-source-region-lost",
            &format!(
                "{bad} of {checked} tiles differ from their source region; the worst has \
                 {worst} of {} pixels wrong",
                TILE.0 * TILE.1
            ),
        );
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/300
#[test]
#[ignore = "known-issue probe"]
#[cfg(target_os = "linux")]
fn known_issue_processors_on_ten_threads_share_the_gbm_display() {
    const THREADS: usize = 10;
    let mut first = match GLProcessorThreaded::new(Some(EglDisplayKind::Gbm)) {
        Ok(gl) => gl,
        Err(e) if probe::mode() == probe::Mode::On => {
            probe::skip(&format!("no GBM EGL display on this host: {e}"));
            return;
        }
        Err(e) => panic!("no GBM EGL display with the workaround off: {e}"),
    };
    let memory = convert_memory(&mut first);

    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            std::thread::spawn(move || {
                let mut gl = gl_on_thread(Some(EglDisplayKind::Gbm), None);
                let src = rgba(640, 480, memory);
                fill(&src, |_, _| [200, 100, 50, 255]);
                let out = convert_once(&mut gl, &src, 320, 240, memory);
                bytes_off(&out, &[200, 100, 50, 255].repeat(320 * 240))
            })
        })
        .collect();
    let off: usize = handles
        .into_iter()
        .map(|h| h.join().expect("processor thread panicked"))
        .sum();
    assert_eq!(off, 0, "{off} output bytes differ from the source colour");
    drop(first);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/300
#[test]
#[ignore = "known-issue probe"]
#[cfg(target_os = "linux")]
fn known_issue_dma_imports_alongside_gl_converts() {
    const GL_THREADS: usize = 2;
    const ALLOCATORS: usize = 4;
    const CONVERTS: usize = 200;
    const ALLOCATIONS: usize = 500;
    if !std::path::Path::new("/dev/dri/renderD128").exists() {
        probe::skip("no /dev/dri/renderD128");
        return;
    }
    let Some(mut first) = gl_or_skip(None, None) else {
        return;
    };
    let memory = convert_memory(&mut first);
    drop(first);
    if !zero_copy_or_skip(memory) {
        return;
    }

    let gl_threads: Vec<_> = (0..GL_THREADS)
        .map(|_| {
            std::thread::spawn(move || {
                let mut gl = gl_on_thread(None, None);
                let mut off = 0;
                for _ in 0..CONVERTS {
                    let src = rgba(640, 480, memory);
                    fill(&src, |_, _| [30, 60, 90, 255]);
                    let out = convert_once(&mut gl, &src, 320, 240, memory);
                    off += bytes_off(&out, &[30, 60, 90, 255].repeat(320 * 240));
                }
                off
            })
        })
        .collect();
    let allocators: Vec<_> = (0..ALLOCATORS)
        .map(|_| {
            std::thread::spawn(move || {
                for _ in 0..ALLOCATIONS {
                    drop(rgba(640, 480, TensorMemory::DmaBuf));
                }
            })
        })
        .collect();
    for handle in allocators {
        handle.join().expect("allocator thread panicked");
    }
    let off: usize = gl_threads
        .into_iter()
        .map(|h| h.join().expect("convert thread panicked"))
        .sum();
    assert_eq!(off, 0, "{off} output bytes differ from the source colour");
}

/// Names the role a re-executed copy of this test binary plays.
#[cfg(target_os = "linux")]
const CHILD_ROLE: &str = "KNOWN_ISSUE_PROBE_CHILD";

/// Runs this test binary's `test` again with [`CHILD_ROLE`] set to `role`
/// and its coverage profile directed to `profile`.
#[cfg(target_os = "linux")]
fn run_child(test: &str, role: &str, profile: &std::path::Path) -> std::process::Output {
    std::process::Command::new(std::env::current_exe().expect("test binary path"))
        .args([
            "--exact",
            test,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ROLE, role)
        .env("LLVM_PROFILE_FILE", profile)
        .output()
        .expect("run the child process")
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/303
#[test]
#[ignore = "known-issue probe"]
#[cfg(target_os = "linux")]
fn known_issue_exit_abort_keeps_coverage_profile() {
    use std::os::unix::process::ExitStatusExt;
    const NAME: &str = "known_issue_exit_abort_keeps_coverage_profile";
    match std::env::var(CHILD_ROLE).as_deref() {
        Ok("idle") => return,
        Ok("gl") => {
            edgefirst_tensor::covguard::install();
            let Some(mut gl) = gl_or_skip(None, None) else {
                return;
            };
            let src = rgba(640, 480, TensorMemory::Mem);
            fill(&src, |_, _| [10, 20, 30, 255]);
            convert_once(&mut gl, &src, 320, 240, TensorMemory::Mem);
            return;
        }
        _ => {}
    }

    let dir = std::env::temp_dir().join(format!("known-issue-coverage-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create the profile directory");
    let idle = run_child(NAME, "idle", &dir.join("idle.profraw"));
    let gl = run_child(NAME, "gl", &dir.join("gl.profraw"));
    let written = |name: &str| std::fs::metadata(dir.join(name)).is_ok_and(|m| m.len() > 0);
    let instrumented = written("idle.profraw");
    let kept = written("gl.profraw");
    let _ = std::fs::remove_dir_all(&dir);

    assert!(idle.status.success(), "the idle child failed: {idle:?}");
    let stdout = String::from_utf8_lossy(&gl.stdout);
    const SKIPPED: &str = "known-issue-probe: skipped: ";
    if let Some(reason) = stdout
        .lines()
        .find_map(|l| l.find(SKIPPED).map(|at| &l[at + SKIPPED.len()..]))
    {
        probe::skip(reason);
        return;
    }
    let signal = gl.status.signal();
    probe::metric("exit_signal", f64::from(signal.unwrap_or(0)));
    probe::metric("coverage_instrumented", f64::from(u8::from(instrumented)));
    let Some(signal) = signal else {
        assert!(gl.status.success(), "the GL child failed: {gl:?}");
        probe::note("the process exits without a signal after GL use");
        return;
    };
    assert!(
        stdout.contains("test result: ok"),
        "the GL child died on signal {signal} before its test finished: {gl:?}"
    );
    if !instrumented {
        probe::skip(&format!(
            "the process dies on signal {signal} at exit after GL use; this build writes no \
             coverage profile, so the profile cannot be checked"
        ));
    } else if kept {
        probe::note(&format!(
            "the process dies on signal {signal} at exit and its coverage profile is written"
        ));
    } else {
        probe::bug(
            "coverage-profile-lost",
            &format!("the process dies on signal {signal} at exit and writes no coverage profile"),
        );
    }
}

/// Whether every page of the `len` bytes at `addr` is mapped.
#[cfg(target_os = "linux")]
fn is_mapped(addr: *const u8, len: usize) -> bool {
    // SAFETY: `sysconf` has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let start = addr as usize / page * page;
    let span = (addr as usize + len).div_ceil(page) * page - start;
    let mut resident = vec![0u8; span / page];
    // SAFETY: `mincore` only writes one byte per page into `resident`.
    unsafe { libc::mincore(start as *mut libc::c_void, span, resident.as_mut_ptr()) == 0 }
}

/// Releases EGLImages from `gl_threads` processors, 2000 imports each,
/// while three threads hold 16 KiB anonymous mappings and two hold 16 KiB
/// tensor mappings. Fails with `mapping-lost` when a held mapping is
/// unmapped.
#[cfg(target_os = "linux")]
fn egl_image_releases_against_held_mappings(gl_threads: usize) {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    const LEN: usize = 16384;
    const CONVERTS: usize = 2000;
    let Some(mut first) = gl_or_skip(None, Some(1)) else {
        return;
    };
    let memory = convert_memory(&mut first);
    if !zero_copy_or_skip(memory) {
        return;
    }

    let stop = Arc::new(AtomicBool::new(false));
    let lost_anonymous = Arc::new(AtomicUsize::new(0));
    let lost_tensor = Arc::new(AtomicUsize::new(0));
    let mut mappers = Vec::new();
    for _ in 0..3 {
        let (stop, lost) = (stop.clone(), lost_anonymous.clone());
        mappers.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                // SAFETY: an anonymous private mapping, checked and unmapped
                // by this thread only.
                unsafe {
                    let p = libc::mmap(
                        std::ptr::null_mut(),
                        LEN,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                        -1,
                        0,
                    );
                    if p == libc::MAP_FAILED {
                        continue;
                    }
                    for _ in 0..200 {
                        std::hint::spin_loop();
                    }
                    if !is_mapped(p.cast(), LEN) {
                        lost.fetch_add(1, Ordering::Relaxed);
                    }
                    libc::munmap(p, LEN);
                }
            }
        }));
    }
    for _ in 0..2 {
        let (stop, lost) = (stop.clone(), lost_tensor.clone());
        mappers.push(std::thread::spawn(move || {
            let image = rgba(64, 64, TensorMemory::DmaBuf);
            let tensor = image.as_u8().unwrap();
            while !stop.load(Ordering::Relaxed) {
                let map = tensor.map().expect("map tensor");
                let bytes = map.as_slice();
                for _ in 0..200 {
                    std::hint::spin_loop();
                }
                if !is_mapped(bytes.as_ptr(), bytes.len()) {
                    lost.fetch_add(1, Ordering::Relaxed);
                }
            }
        }));
    }

    let releases = |mut gl: GLProcessorThreaded| {
        let before = imports(&gl);
        let mut dst = rgba(64, 64, TensorMemory::DmaBuf);
        for _ in 0..CONVERTS {
            gl.convert(&rgba(64, 64, TensorMemory::DmaBuf), &mut dst, None)
                .unwrap_or_else(|e| panic!("GL convert failed: {e:?}"));
        }
        imports(&gl) - before
    };
    let others: Vec<_> = (1..gl_threads)
        .map(|_| std::thread::spawn(move || releases(gl_on_thread(None, Some(1)))))
        .collect();
    let mut imported = releases(first);
    for handle in others {
        imported += handle.join().expect("convert thread panicked");
    }
    stop.store(true, Ordering::Relaxed);
    for handle in mappers {
        handle.join().expect("mapping thread panicked");
    }

    probe::metric("buffers_imported", imported as f64);
    assert!(
        imported >= (gl_threads * CONVERTS) as u64,
        "{imported} buffers imported over {} converts",
        gl_threads * CONVERTS
    );
    let anonymous = lost_anonymous.load(Ordering::Relaxed);
    let tensor = lost_tensor.load(Ordering::Relaxed);
    probe::metric("lost_anonymous_mappings", anonymous as f64);
    probe::metric("lost_tensor_mappings", tensor as f64);
    if anonymous + tensor > 0 {
        probe::bug(
            "mapping-lost",
            &format!(
                "{anonymous} anonymous and {tensor} tensor mappings held by other threads \
                 were unmapped while EGLImages were released"
            ),
        );
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/308
#[test]
#[ignore = "known-issue probe"]
#[cfg(target_os = "linux")]
fn known_issue_egl_image_releases_keep_other_mappings() {
    egl_image_releases_against_held_mappings(1);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/308
#[test]
#[ignore = "known-issue probe"]
#[cfg(target_os = "linux")]
fn known_issue_parallel_egl_image_releases_keep_other_mappings() {
    egl_image_releases_against_held_mappings(3);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/308
#[test]
#[ignore = "known-issue probe"]
#[cfg(target_os = "linux")]
fn known_issue_tensor_map_unmap_cost() {
    const CYCLES: usize = 2000;
    const THREADS: usize = 4;
    let memory = if edgefirst_tensor::is_dma_available() {
        TensorMemory::DmaBuf
    } else if edgefirst_tensor::is_shm_available() {
        TensorMemory::Shm
    } else {
        probe::skip("no DMA heap and no shared memory");
        return;
    };
    probe::note(&format!("tensor memory: {memory:?}"));
    let cycles = |image: &TensorDyn| {
        let tensor = image.as_u8().unwrap();
        for _ in 0..CYCLES {
            drop(tensor.map().expect("map tensor"));
        }
    };

    let image = rgba(640, 480, memory);
    let single = probe::median_ms(3, 15, || cycles(&image));
    probe::metric("median_ms", single);
    probe::metric("map_unmap_us", single * 1e3 / CYCLES as f64);

    let images: Vec<_> = (0..THREADS).map(|_| rgba(640, 480, memory)).collect();
    let contended = probe::median_ms(1, 9, || {
        std::thread::scope(|scope| {
            for image in &images {
                scope.spawn(|| cycles(image));
            }
        });
    });
    probe::metric("contended_median_ms", contended);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/309
#[test]
#[ignore = "known-issue probe"]
#[cfg(target_os = "linux")]
fn known_issue_device_platform_display_creates_a_processor() {
    match GLProcessorThreaded::new(Some(EglDisplayKind::PlatformDevice)) {
        Ok(mut gl) => {
            probe::note("a processor runs on the EGL device-platform display");
            let src = rgba(640, 480, TensorMemory::Mem);
            fill(&src, |_, _| [40, 80, 120, 255]);
            let out = convert_once(&mut gl, &src, 320, 240, TensorMemory::Mem);
            let off = bytes_off(&out, &[40, 80, 120, 255].repeat(320 * 240));
            assert_eq!(off, 0, "{off} output bytes differ from the source colour");
        }
        Err(e) if probe::mode() == probe::Mode::On => {
            probe::note(&format!("the EGL device-platform display is refused: {e}"));
        }
        Err(e) => panic!("no EGL device-platform display with the workaround off: {e}"),
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/314
#[test]
#[ignore = "known-issue probe"]
#[cfg(target_os = "linux")]
fn known_issue_processors_created_and_dropped_on_many_threads() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 10;
    const CONVERTS: usize = 5;
    let Some(mut first) = gl_or_skip(None, None) else {
        return;
    };
    let memory = convert_memory(&mut first);
    drop(first);
    let image_lock_only = known_issue::workaround_part_off(314, "image")
        && !known_issue::workaround_part_off(314, "lifecycle");
    if image_lock_only && memory != TensorMemory::DmaBuf {
        probe::skip("GL imports no zero-copy buffer on this host");
        return;
    }

    let barrier = Arc::new(Barrier::new(THREADS));
    let handles: Vec<_> = (0..THREADS)
        .map(|thread| {
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                let mut not_initialized = Vec::new();
                for round in 0..ROUNDS {
                    let mut gl = match GLProcessorThreaded::with_cache_capacity(None, Some(1)) {
                        Ok(gl) => gl,
                        Err(e) if format!("{e:?}").contains("NotInitialized") => {
                            not_initialized.push(format!("thread {thread} round {round}: {e:?}"));
                            continue;
                        }
                        Err(e) => panic!("GL processor creation failed: {e:?}"),
                    };
                    let colour = [(thread * 30) as u8, (round * 20) as u8, 77, 255];
                    for _ in 0..CONVERTS {
                        let src = rgba(640, 480, memory);
                        fill(&src, |_, _| colour);
                        let out = convert_once(&mut gl, &src, 320, 240, memory);
                        let off = bytes_off(&out, &colour.repeat(320 * 240));
                        assert_eq!(off, 0, "{off} output bytes differ from the source colour");
                    }
                }
                not_initialized
            })
        })
        .collect();
    let failures: Vec<String> = handles
        .into_iter()
        .flat_map(|h| h.join().expect("lifecycle thread panicked"))
        .collect();
    probe::metric("creations_not_initialized", failures.len() as f64);
    if let Some(example) = failures.first() {
        probe::bug(
            "egl-not-initialized",
            &format!(
                "{} of {} processor creations failed; first: {example}",
                failures.len(),
                THREADS * ROUNDS
            ),
        );
    }
}

/// Creates a GL processor and converts one image with it. Returns the
/// processor, or `None` after reporting a skip.
#[cfg(target_os = "linux")]
fn processor_after_one_convert() -> Option<GLProcessorThreaded> {
    let mut gl = gl_or_skip(None, None)?;
    let memory = convert_memory(&mut gl);
    let src = rgba(640, 480, memory);
    fill(&src, |_, _| [90, 45, 180, 255]);
    let out = convert_once(&mut gl, &src, 320, 240, memory);
    let off = bytes_off(&out, &[90, 45, 180, 255].repeat(320 * 240));
    assert_eq!(off, 0, "{off} output bytes differ from the source colour");
    Some(gl)
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/316
#[test]
#[ignore = "known-issue probe"]
#[cfg(target_os = "linux")]
fn known_issue_gl_teardown_at_drop() {
    drop(processor_after_one_convert());
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/321
#[test]
#[ignore = "known-issue probe"]
fn known_issue_alternating_processors_keep_their_state() {
    const ROUNDS: usize = 50;
    const LANES: [((usize, usize), (usize, usize)); 2] =
        [((640, 480), (320, 240)), ((800, 600), (400, 300))];
    let Some(mut first) = gl_or_skip(None, None) else {
        return;
    };
    let memory = convert_memory(&mut first);
    drop(first);

    let source = |lane: usize| {
        let (w, h) = LANES[lane].0;
        let src = rgba(w, h, memory);
        fill(&src, |x, y| {
            [
                (x * 255 / (w - 1)) as u8,
                (y * 255 / (h - 1)) as u8,
                (lane * 200) as u8,
                255,
            ]
        });
        src
    };
    let sources = [source(0), source(1)];
    let references: Vec<Vec<u8>> = (0..LANES.len())
        .map(|lane| {
            let mut gl = gl_on_thread(None, None);
            let (w, h) = LANES[lane].1;
            convert_once(&mut gl, &sources[lane], w, h, memory)
        })
        .collect();

    let mut processors = [gl_on_thread(None, None), gl_on_thread(None, None)];
    let (mut off, mut compared) = (0usize, 0usize);
    for _ in 0..ROUNDS {
        for lane in 0..LANES.len() {
            let (w, h) = LANES[lane].1;
            let out = convert_once(&mut processors[lane], &sources[lane], w, h, memory);
            off += bytes_off(&out, &references[lane]);
            compared += out.len();
        }
    }
    probe::metric("bytes_differing", off as f64);
    if off > 0 {
        probe::bug(
            "stale-context-state",
            &format!(
                "{off} of {compared} output bytes ({:.1}%) differ from the output of the same \
                 convert on a processor running alone",
                off as f64 * 100.0 / compared as f64
            ),
        );
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/323
#[test]
#[ignore = "known-issue probe"]
fn known_issue_rewritten_source_is_converted_again() {
    const FRAMES: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [0, 255, 255, 255],
        [128, 64, 32, 255],
    ];
    let Some(mut gl) = gl_or_skip(None, None) else {
        return;
    };
    let memory = convert_memory(&mut gl);
    if !zero_copy_or_skip(memory) {
        return;
    }
    let src = rgba(640, 480, memory);
    let mut dst = rgba(320, 240, memory);
    let mut stale = Vec::new();
    for (frame, colour) in FRAMES.iter().enumerate() {
        fill(&src, |_, _| *colour);
        gl.convert(&src, &mut dst, None)
            .unwrap_or_else(|e| panic!("GL convert failed: {e:?}"));
        let out = pixels(&dst);
        let off = bytes_off(&out, &colour.repeat(320 * 240));
        if off == 0 {
            continue;
        }
        let previous = FRAMES[frame.checked_sub(1).expect("the first frame is wrong")];
        let off_previous = bytes_off(&out, &previous.repeat(320 * 240));
        assert_eq!(
            off_previous, 0,
            "frame {frame}: {off} output bytes differ from the source colour and \
             {off_previous} from the previous frame's"
        );
        stale.push(frame);
    }
    probe::metric("stale_frames", stale.len() as f64);
    if !stale.is_empty() {
        probe::bug(
            "stale-source",
            &format!(
                "{} of {} converts returned the previous frame's content (frames {stale:?})",
                stale.len(),
                FRAMES.len()
            ),
        );
    }
}

/// The descriptors the process holds, and how many of them are sync files.
#[cfg(target_os = "linux")]
fn held_descriptors() -> (usize, usize) {
    let mut held = 0;
    let mut sync_files = 0;
    for entry in std::fs::read_dir("/proc/self/fd").expect("fd dir") {
        held += 1;
        let target = entry.ok().and_then(|e| std::fs::read_link(e.path()).ok());
        if target.is_some_and(|t| t.to_string_lossy() == "anon_inode:sync_file") {
            sync_files += 1;
        }
    }
    (held, sync_files)
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/386
#[cfg(target_os = "linux")]
#[test]
#[ignore = "known-issue probe"]
fn known_issue_fence_fds_closed_in_batches() {
    let Some(mut gl) = gl_or_skip(None, None) else {
        return;
    };
    let src = TensorDyn::image(
        1920,
        1080,
        PixelFormat::Nv12,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("NV12 image");
    let mut dst = TensorDyn::image(
        640,
        640,
        PixelFormat::Rgb,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("RGB image");
    let mut cycle = |gl: &mut GLProcessorThreaded| {
        gl.release_buffers().expect("release");
        gl.convert(&src, &mut dst, None)
            .unwrap_or_else(|e| panic!("GL convert failed: {e:?}"));
    };
    cycle(&mut gl);
    let (start, start_sync) = held_descriptors();
    let mut changed = Vec::new();
    let mut most_sync = start_sync;
    for n in 2..=50 {
        cycle(&mut gl);
        let (held, sync_files) = held_descriptors();
        most_sync = most_sync.max(sync_files);
        if held != start {
            changed.push((n, held));
        }
    }
    probe::note(&format!(
        "{start} descriptors after the first cycle, {start_sync} of them sync files; \
         at most {most_sync} sync files after a later cycle"
    ));
    probe::metric("cycles_with_other_count", changed.len() as f64);
    if !changed.is_empty() {
        changed.truncate(8);
        probe::bug(
            "fence-fds-held",
            &format!("{start} descriptors after the first cycle; (cycle, held): {changed:?}"),
        );
    }
}
