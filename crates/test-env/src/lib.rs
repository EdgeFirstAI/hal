// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Host checks a HAL test binary makes, so that it runs, skips or fails its
//! tests from what the host offers, with no setup script.
//!
//! Each [`Feature`] has a host check, made once per process, that finds it
//! [`Host::Present`], [`Host::Failing`], [`Host::Denied`], [`Host::Absent`] or,
//! where there is no check for it, [`Host::Unchecked`]. A lane can also promise
//! a feature with `HAL_TEST_REQUIRE_<FEATURE>=1` ([`Feature::variable`]).
//!
//! A feature's tests must run, and fail where they cannot, when the lane
//! promises it or the host check finds it present or failing; they skip
//! otherwise ([`Feature::requirement`]). `HAL_TEST_REQUIRE_NO_DMA=1` lifts the
//! DMA requirement for tests of behaviour without a heap.
//!
//! A test binary that expands [`launch_check!`] with the features it uses
//! checks them before its first test:
//!
//! | Lane | The host | At launch |
//! |------|----------|-----------|
//! | promises the feature | anything but present or unchecked | refuses to run |
//! | `HAL_TEST_REQUIRE_NO_DMA=1` | a present DMA heap | refuses to run |
//! | promises nothing | denied | warns that the feature's tests skip |
//!
//! A refusal writes one line, `ENVIRONMENT: <binary> cannot run its tests on
//! this host: <reason>`, to stderr and exits with status 1; a warning writes
//! `WARNING: <binary>: <reason>` and runs. Listing the tests (`--list`) makes
//! no check.

#![cfg_attr(test, allow(clippy::disallowed_methods, clippy::disallowed_macros))]
#![deny(missing_docs)]

#[doc(hidden)]
pub use ctor;

use std::io::ErrorKind;

/// The DMA heaps a DMA-BUF allocation tries, in order.
pub const DMA_HEAPS: [&str; 2] = ["/dev/dma_heap/linux,cma", "/dev/dma_heap/system"];

/// Bytes the DMA heap check allocates, maps and reads back.
pub const DMA_CHECK_BYTES: usize = 4096;

/// The G2D library the image crate loads.
pub const G2D_LIBRARY: &str = "libg2d.so.2";

/// The nvJPEG libraries the codec crate tries, in order.
pub const NVJPEG_LIBRARIES: [&str; 6] = [
    "/usr/local/cuda/targets/aarch64-linux/lib/libnvjpeg.so.12",
    "/usr/local/cuda/targets/aarch64-linux/lib/libnvjpeg.so",
    "/usr/local/cuda/targets/x86_64-linux/lib/libnvjpeg.so.12",
    "/usr/local/cuda/lib64/libnvjpeg.so.12",
    "/usr/local/cuda/lib64/libnvjpeg.so",
    "libnvjpeg.so.12",
];

/// The CUDA runtime libraries the tensor crate tries, in order.
#[cfg(not(target_os = "windows"))]
pub const CUDA_RUNTIMES: [&str; 4] = [
    "libcudart.so",
    "libcudart.so.13",
    "libcudart.so.12",
    "libcudart.so.11.0",
];

/// The CUDA runtime libraries the tensor crate tries, in order, each also
/// under `%CUDA_PATH%\bin`.
#[cfg(target_os = "windows")]
pub const CUDA_RUNTIMES: [&str; 3] = ["cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll"];

/// Something a HAL test needs from its host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Feature {
    /// A DMA heap that allocates, maps and reads back ([`DMA_HEAPS`]).
    Dma,
    /// A GPU render node (`/dev/dri/renderD*`) this user can open. With no
    /// render node and `EDGEFIRST_ALLOW_SOFTWARE_GL=1`, unchecked.
    Gl,
    /// The G2D library ([`G2D_LIBRARY`]).
    G2d,
    /// A CUDA runtime library ([`CUDA_RUNTIMES`]).
    Cuda,
    /// An nvJPEG library ([`NVJPEG_LIBRARIES`]).
    Nvjpeg,
    /// A node of the kernel's virtual V4L2 driver, vivid.
    Vivid,
}

impl Feature {
    /// Every feature.
    pub const ALL: [Feature; 6] = [
        Feature::Dma,
        Feature::Gl,
        Feature::G2d,
        Feature::Cuda,
        Feature::Nvjpeg,
        Feature::Vivid,
    ];

    /// The variable with which a lane promises this feature.
    pub fn variable(self) -> &'static str {
        match self {
            Feature::Dma => "HAL_TEST_REQUIRE_DMA",
            Feature::Gl => "HAL_TEST_REQUIRE_GL",
            Feature::G2d => "HAL_TEST_REQUIRE_G2D",
            Feature::Cuda => "HAL_TEST_REQUIRE_CUDA",
            Feature::Nvjpeg => "HAL_TEST_REQUIRE_NVJPEG",
            Feature::Vivid => "HAL_TEST_REQUIRE_VIVID",
        }
    }

    /// The feature's name in messages.
    pub fn name(self) -> &'static str {
        match self {
            Feature::Dma => "a DMA heap",
            Feature::Gl => "a GPU render node",
            Feature::G2d => "G2D",
            Feature::Cuda => "a CUDA runtime",
            Feature::Nvjpeg => "nvJPEG",
            Feature::Vivid => "a vivid V4L2 node",
        }
    }

    /// `true` when this lane promises the feature: its [`variable`] is `1`.
    ///
    /// [`variable`]: Feature::variable
    pub fn promised(self) -> bool {
        flag(self.variable())
    }

    /// The host check for the feature, made once per process.
    pub fn host(self) -> &'static Host {
        static HOSTS: [std::sync::OnceLock<Host>; 6] = [const { std::sync::OnceLock::new() }; 6];
        HOSTS[self as usize].get_or_init(|| check(self))
    }

    /// Why this process's tests of the feature must run rather than skip, or
    /// `None` when they may skip: [`requirement`] for this lane and host.
    pub fn requirement(self) -> Option<String> {
        requirement(self, self.promised(), no_dma_required(), self.host())
    }
}

/// What a host check found. Each variant holds what was checked, with each
/// error, joined by `; `.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Host {
    /// The feature is on this host: the path or library that passed.
    Present(String),
    /// Nothing passed, and something failed other than by being absent or
    /// refusing this user permission.
    Failing(String),
    /// Nothing passed, and nothing failed except by refusing this user
    /// permission; something refused it.
    Denied(String),
    /// Nothing was found.
    Absent(String),
    /// There is no check for the feature on this target; only a lane's
    /// promise says whether it is here.
    Unchecked(String),
}

/// `true` when `HAL_TEST_REQUIRE_NO_DMA=1` is set.
pub fn no_dma_required() -> bool {
    flag("HAL_TEST_REQUIRE_NO_DMA")
}

fn flag(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

/// Why tests of `feature` must run rather than skip in a lane that promises
/// it (`promised`) or sets `HAL_TEST_REQUIRE_NO_DMA=1` (`no_dma`), on a host
/// whose check found `host`; `None` when they may skip.
pub fn requirement(feature: Feature, promised: bool, no_dma: bool, host: &Host) -> Option<String> {
    if feature == Feature::Dma && no_dma {
        return None;
    }
    if promised {
        return Some(format!("{}=1 is set", feature.variable()));
    }
    match host {
        Host::Present(what) => Some(format!("{} is on this host ({what})", feature.name())),
        Host::Failing(why) => Some(format!("{} on this host fails ({why})", feature.name())),
        Host::Denied(_) | Host::Absent(_) | Host::Unchecked(_) => None,
    }
}

/// The pure decision for a test of a feature: `true` when `satisfied`;
/// otherwise a failure when `require` gives the reason the feature's tests
/// must run, or `false` for a skip, which the caller reports.
///
/// # Panics
///
/// When `require` is `Some` and `satisfied` is `false`. The message names
/// `what`, `why` and the requirement.
pub fn decide(satisfied: bool, require: Option<&str>, what: &str, why: &str) -> bool {
    if satisfied {
        return true;
    }
    if let Some(cause) = require {
        panic!(
            "{what} would have skipped while reporting success: {why}; it must run here \
             because {cause}"
        );
    }
    false
}

/// `true` when a test of `feature` should go on; `false` when it should
/// return early, after `WARNING: SKIPPED: {what} - {why}` on stderr.
///
/// # Panics
///
/// When `available` is `false` and the feature's tests must run here
/// ([`Feature::requirement`]).
pub fn run_or_skip(feature: Feature, available: bool, what: &str, why: &str) -> bool {
    let run = decide(available, feature.requirement().as_deref(), what, why);
    if !run {
        skipped(what, why);
    }
    run
}

/// Writes `WARNING: SKIPPED: {what} - {why}` straight to stderr, which test
/// output capture does not hide.
pub fn skipped(what: &str, why: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "WARNING: SKIPPED: {what} - {why}");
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

/// What a test binary that uses `feature` does when it starts, in a lane that
/// promises it (`promised`) or sets `HAL_TEST_REQUIRE_NO_DMA=1` (`no_dma`), on
/// a host whose check found `host`.
pub fn launch(feature: Feature, promised: bool, no_dma: bool, host: &Host) -> Launch {
    let no_dma_lane = feature == Feature::Dma && no_dma;
    match host {
        Host::Present(what) if no_dma_lane => Launch::Refuse(format!(
            "HAL_TEST_REQUIRE_NO_DMA=1 but the DMA heap {what} allocates"
        )),
        Host::Failing(why) | Host::Denied(why) | Host::Absent(why) if promised && !no_dma_lane => {
            Launch::Refuse(format!(
                "{}=1 but this host does not offer {} ({why})",
                feature.variable(),
                feature.name()
            ))
        }
        Host::Denied(why) if !no_dma_lane => Launch::Warn(format!(
            "no permission to use {}, so its tests skip ({why})",
            feature.name()
        )),
        _ => Launch::Run,
    }
}

/// Checks `features` against this host and lane, once per feature per
/// process. Exits the process with status 1, after one `ENVIRONMENT:` line on
/// stderr, when the host falls short; writes one `WARNING:` line for a
/// feature whose tests skip for want of permission.
pub fn launch_check(features: &[Feature]) {
    static CHECKED: std::sync::Mutex<[bool; 6]> = std::sync::Mutex::new([false; 6]);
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
    for &feature in features {
        {
            let mut checked = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
            if std::mem::replace(&mut checked[feature as usize], true) {
                continue;
            }
        }
        match launch(
            feature,
            feature.promised(),
            no_dma_required(),
            feature.host(),
        ) {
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

/// This process's arguments.
fn command_line() -> Vec<String> {
    #[cfg(target_os = "linux")]
    {
        std::fs::read("/proc/self/cmdline")
            .map(|raw| {
                raw.split(|&b| b == 0)
                    .filter(|arg| !arg.is_empty())
                    .map(|arg| String::from_utf8_lossy(arg).into_owned())
                    .collect()
            })
            .unwrap_or_default()
    }
    #[cfg(not(target_os = "linux"))]
    {
        std::env::args().collect()
    }
}

/// Makes the test binary that expands it run [`launch_check`] for the
/// [`Feature`]s named, when it starts and before its first test.
///
/// ```ignore
/// edgefirst_test_env::launch_check!(Dma, Gl);
/// ```
#[macro_export]
macro_rules! launch_check {
    ($($feature:ident),+ $(,)?) => {
        #[cfg(not(miri))]
        $crate::ctor::declarative::ctor! {
            #[ctor(unsafe)]
            fn edgefirst_test_env_launch_check() {
                $crate::launch_check(&[$($crate::Feature::$feature),+]);
            }
        }
    };
}

/// The host check for `feature`.
fn check(feature: Feature) -> Host {
    if cfg!(miri) {
        return Host::Unchecked("no host checks under Miri".to_string());
    }
    match feature {
        Feature::Dma => dma_heap(),
        Feature::Gl => render_node(),
        Feature::G2d => g2d(),
        Feature::Cuda => cuda_runtime(),
        Feature::Nvjpeg => nvjpeg(),
        Feature::Vivid => vivid_node(),
    }
}

/// The first of `items` that passes `check`, or, when none does, what their
/// errors amount to: a `NotFound` item is absent and a `PermissionDenied` one
/// denied; any other error is failing.
#[cfg_attr(all(target_os = "macos", not(test)), allow(dead_code))]
fn first_of<S: AsRef<str>>(items: &[S], check: impl Fn(&str) -> std::io::Result<()>) -> Host {
    let (mut denied, mut failing) = (false, false);
    let mut failures = String::new();
    for item in items {
        let item = item.as_ref();
        let e = match check(item) {
            Ok(()) => return Host::Present(item.to_string()),
            Err(e) => e,
        };
        match e.kind() {
            ErrorKind::NotFound => {}
            ErrorKind::PermissionDenied => denied = true,
            _ => failing = true,
        }
        if !failures.is_empty() {
            failures.push_str("; ");
        }
        failures.push_str(item);
        failures.push_str(": ");
        failures.push_str(&e.to_string());
    }
    if failing {
        Host::Failing(failures)
    } else if denied {
        Host::Denied(failures)
    } else {
        Host::Absent(failures)
    }
}

#[cfg(target_os = "linux")]
fn dma_heap() -> Host {
    first_of(&DMA_HEAPS, check_heap)
}

#[cfg(not(target_os = "linux"))]
fn dma_heap() -> Host {
    Host::Unchecked("no DMA heap check on this target".to_string())
}

/// Allocates [`DMA_CHECK_BYTES`] bytes from the heap at `path`, maps them,
/// writes a pattern and reads it back.
#[cfg(target_os = "linux")]
fn check_heap(path: &str) -> std::io::Result<()> {
    use nix::sys::mman::{mmap, munmap, MapFlags, ProtFlags};
    use std::num::NonZeroUsize;

    let heap = dma_heap::Heap::new(dma_heap::HeapKind::Custom(path.into()))?;
    let buffer = heap.allocate(DMA_CHECK_BYTES)?;
    let len = NonZeroUsize::new(DMA_CHECK_BYTES).ok_or(ErrorKind::InvalidInput)?;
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

/// The `dev` path of each entry of `dir` that `matches`, sorted. An error
/// reading `dir` is returned.
#[cfg(target_os = "linux")]
fn nodes(
    dir: &str,
    matches: impl Fn(&std::fs::DirEntry) -> bool,
    dev: &str,
) -> std::io::Result<Vec<String>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if matches(&entry) {
            found.push(format!("{dev}/{}", entry.file_name().to_string_lossy()));
        }
    }
    found.sort();
    Ok(found)
}

/// The host state an error reading the directory `dir` amounts to.
#[cfg(target_os = "linux")]
fn listing_error(dir: &str, e: &std::io::Error) -> Host {
    match e.kind() {
        ErrorKind::NotFound => Host::Absent(format!("no {dir}")),
        ErrorKind::PermissionDenied => Host::Denied(format!("{dir}: {e}")),
        _ => Host::Failing(format!("{dir}: {e}")),
    }
}

#[cfg(target_os = "linux")]
fn render_node() -> Host {
    let render =
        |entry: &std::fs::DirEntry| entry.file_name().to_string_lossy().starts_with("renderD");
    let software = std::env::var("EDGEFIRST_ALLOW_SOFTWARE_GL").as_deref() == Ok("1");
    match nodes("/dev/dri", render, "/dev/dri") {
        Ok(found) if !found.is_empty() => first_of(&found, open_read_write),
        Ok(_) if software => {
            Host::Unchecked("no /dev/dri/renderD* node; software GL is allowed".to_string())
        }
        Err(e) if e.kind() == ErrorKind::NotFound && software => {
            Host::Unchecked("no /dev/dri; software GL is allowed".to_string())
        }
        Ok(_) => Host::Absent("no /dev/dri/renderD* node".to_string()),
        Err(e) => listing_error("/dev/dri", &e),
    }
}

#[cfg(not(target_os = "linux"))]
fn render_node() -> Host {
    Host::Unchecked("no render node check on this target".to_string())
}

#[cfg(target_os = "linux")]
fn vivid_node() -> Host {
    let vivid = |entry: &std::fs::DirEntry| {
        std::fs::read_to_string(entry.path().join("name"))
            .is_ok_and(|name| name.starts_with("vivid-"))
    };
    match nodes("/sys/class/video4linux", vivid, "/dev") {
        Ok(found) if !found.is_empty() => first_of(&found, open_read_write),
        Ok(_) => Host::Absent("no vivid node in /sys/class/video4linux".to_string()),
        Err(e) => listing_error("/sys/class/video4linux", &e),
    }
}

#[cfg(not(target_os = "linux"))]
fn vivid_node() -> Host {
    Host::Absent("vivid is a Linux driver".to_string())
}

#[cfg(target_os = "linux")]
fn open_read_write(path: &str) -> std::io::Result<()> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map(drop)
}

#[cfg(target_os = "linux")]
fn g2d() -> Host {
    first_of(&[G2D_LIBRARY], load_library)
}

#[cfg(not(target_os = "linux"))]
fn g2d() -> Host {
    Host::Absent("G2D is used on Linux only".to_string())
}

#[cfg(target_os = "linux")]
fn nvjpeg() -> Host {
    first_of(&NVJPEG_LIBRARIES, load_library)
}

#[cfg(not(target_os = "linux"))]
fn nvjpeg() -> Host {
    Host::Absent("nvJPEG is used on Linux only".to_string())
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
fn cuda_runtime() -> Host {
    first_of(&CUDA_RUNTIMES, load_library)
}

#[cfg(target_os = "windows")]
fn cuda_runtime() -> Host {
    let mut candidates: Vec<String> = CUDA_RUNTIMES.iter().map(|n| n.to_string()).collect();
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        for name in CUDA_RUNTIMES {
            candidates.push(
                std::path::Path::new(&cuda_path)
                    .join("bin")
                    .join(name)
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    first_of(&candidates, load_library)
}

#[cfg(target_os = "macos")]
fn cuda_runtime() -> Host {
    Host::Absent("CUDA does not run on macOS".to_string())
}

/// Loads the library `name` and keeps it loaded for the rest of the process.
/// A library the loader cannot find is `NotFound`; one it may not read is
/// `PermissionDenied`; one it finds but cannot load, such as one whose
/// dependency is missing, is any other kind.
#[cfg(not(target_os = "macos"))]
fn load_library(name: &str) -> std::io::Result<()> {
    // SAFETY: loads one of the libraries the HAL itself loads, whose
    // initializers it runs too; no symbol is resolved.
    match unsafe { libloading::Library::new(name) } {
        Ok(library) => {
            std::mem::forget(library);
            Ok(())
        }
        Err(e) => {
            let text = error_chain(&e);
            Err(std::io::Error::new(
                load_error_kind(name, &text, library_file_exists),
                text,
            ))
        }
    }
}

/// `e` and its causes, joined by `": "`.
#[cfg(not(target_os = "macos"))]
fn error_chain(e: &libloading::Error) -> String {
    let mut text = e.to_string();
    let mut cause = std::error::Error::source(e);
    while let Some(c) = cause {
        text.push_str(": ");
        text.push_str(&c.to_string());
        cause = c.source();
    }
    text
}

/// The kind of the error `text` from loading `name`. On Linux a missing or
/// unreadable file is `NotFound` or `PermissionDenied` only when it is `name`
/// itself. On Windows a missing module is `NotFound` only when `exists` finds
/// no file `name`.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn load_error_kind(name: &str, text: &str, exists: impl Fn(&str) -> bool) -> ErrorKind {
    const MISSING: &str = ": cannot open shared object file: No such file or directory";
    const DENIED: &str = ": cannot open shared object file: Permission denied";
    let own = |tail: &str| {
        let message = format!("{name}{tail}");
        text == message
            || text.ends_with(&format!(": {message}"))
            || text.ends_with(&format!("/{message}"))
    };
    let windows_missing = text.contains("(os error 126)") && !exists(name);
    if own(DENIED) {
        ErrorKind::PermissionDenied
    } else if own(MISSING) || windows_missing {
        ErrorKind::NotFound
    } else {
        ErrorKind::Other
    }
}

/// Whether a file `name` is at that path or, for a bare name, in the
/// executable's directory, the current directory, the Windows system
/// directory or a directory on `PATH`.
#[cfg(not(target_os = "macos"))]
fn library_file_exists(name: &str) -> bool {
    let path = std::path::Path::new(name);
    if path.components().count() > 1 {
        return path.exists();
    }
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Into::into))
    {
        dirs.push(dir);
    }
    dirs.push(".".into());
    if let Some(root) = std::env::var_os("SystemRoot") {
        dirs.push(std::path::Path::new(&root).join("System32"));
    }
    if let Some(paths) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&paths));
    }
    dirs.iter().any(|dir| dir.join(name).exists())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_requested_library_missing_or_denied_is_absent_or_denied() {
        let missing = ": cannot open shared object file: No such file or directory";
        let never = |_: &str| false;
        let own = format!("dlopen failed: libnvjpeg.so.12{missing}");
        assert_eq!(
            load_error_kind("libnvjpeg.so.12", &own, never),
            ErrorKind::NotFound
        );
        let path = format!("/usr/local/cuda/lib64/libcudart.so{missing}");
        assert_eq!(
            load_error_kind("/usr/local/cuda/lib64/libcudart.so", &path, never),
            ErrorKind::NotFound
        );
        let dependency = format!("dlopen failed: libcublasLt.so.12{missing}");
        assert_eq!(
            load_error_kind("libnvjpeg.so.12", &dependency, never),
            ErrorKind::Other
        );
        let suffix = format!("dlopen failed: xlibnvjpeg.so.12{missing}");
        assert_eq!(
            load_error_kind("libnvjpeg.so.12", &suffix, never),
            ErrorKind::Other
        );
        let denied_dependency =
            "dlopen failed: libGAL.so: cannot open shared object file: Permission denied";
        assert_eq!(
            load_error_kind("libg2d.so.2", denied_dependency, never),
            ErrorKind::Other
        );
        let bare = "dlopen failed: libg2d.so.2: cannot open shared object file: Permission denied";
        assert_eq!(
            load_error_kind("libg2d.so.2", bare, never),
            ErrorKind::PermissionDenied
        );
        let denied =
            "dlopen failed: /opt/libg2d.so.2: cannot open shared object file: Permission denied";
        assert_eq!(
            load_error_kind("libg2d.so.2", denied, never),
            ErrorKind::PermissionDenied
        );
        let windows =
            "LoadLibraryExW failed: The specified module could not be found. (os error 126)";
        assert_eq!(
            load_error_kind("cudart64_12.dll", windows, never),
            ErrorKind::NotFound
        );
        assert_eq!(
            load_error_kind("cudart64_12.dll", windows, |_| true),
            ErrorKind::Other
        );
        assert_eq!(
            load_error_kind("libg2d.so.2", "dlopen failed: bad ELF", never),
            ErrorKind::Other
        );
    }

    fn present() -> Host {
        Host::Present("/dev/dma_heap/system".into())
    }
    fn failing() -> Host {
        Host::Failing("/dev/dma_heap/system: ENOTTY".into())
    }
    fn denied() -> Host {
        Host::Denied("/dev/dma_heap/system: denied".into())
    }
    fn absent() -> Host {
        Host::Absent("/dev/dma_heap/system: missing".into())
    }
    fn unchecked() -> Host {
        Host::Unchecked("no check".into())
    }

    #[test]
    fn tests_must_run_where_the_host_has_the_feature_or_it_fails() {
        for feature in Feature::ALL {
            let why = requirement(feature, false, false, &present()).unwrap();
            assert!(why.contains("/dev/dma_heap/system"), "{why}");
            let why = requirement(feature, false, false, &failing()).unwrap();
            assert!(why.contains("ENOTTY"), "{why}");
        }
    }

    #[test]
    fn tests_may_skip_where_the_feature_is_denied_absent_or_unchecked() {
        for feature in Feature::ALL {
            for host in [denied(), absent(), unchecked()] {
                assert_eq!(requirement(feature, false, false, &host), None);
            }
        }
    }

    #[test]
    fn a_lane_s_promise_outranks_the_host() {
        for feature in Feature::ALL {
            for host in [present(), failing(), denied(), absent(), unchecked()] {
                let why = requirement(feature, true, false, &host).unwrap();
                assert!(why.contains(feature.variable()), "{why}");
            }
        }
    }

    #[test]
    fn a_no_dma_lane_lifts_only_the_dma_requirement() {
        for host in [present(), failing()] {
            assert_eq!(requirement(Feature::Dma, true, true, &host), None);
            assert!(requirement(Feature::Gl, false, true, &host).is_some());
        }
    }

    #[test]
    fn a_lane_that_promises_a_feature_refuses_a_host_without_it() {
        for feature in Feature::ALL {
            assert_eq!(launch(feature, true, false, &present()), Launch::Run);
            assert_eq!(launch(feature, true, false, &unchecked()), Launch::Run);
            for host in [failing(), denied(), absent()] {
                let Launch::Refuse(reason) = launch(feature, true, false, &host) else {
                    panic!("{feature:?} on {host:?} did not refuse");
                };
                assert!(reason.contains(feature.variable()), "{reason}");
                assert!(reason.contains("/dev/dma_heap/system: "), "{reason}");
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_directory_that_cannot_be_read_is_denied_or_failing() {
        let error = |kind| std::io::Error::from(kind);
        assert!(matches!(
            listing_error("/dev/dri", &error(ErrorKind::NotFound)),
            Host::Absent(_)
        ));
        assert!(matches!(
            listing_error("/dev/dri", &error(ErrorKind::PermissionDenied)),
            Host::Denied(_)
        ));
        assert!(matches!(
            listing_error("/dev/dri", &std::io::Error::from_raw_os_error(5)),
            Host::Failing(_)
        ));
    }

    #[test]
    fn a_no_dma_lane_refuses_a_heap_that_allocates() {
        let Launch::Refuse(reason) = launch(Feature::Dma, false, true, &present()) else {
            panic!("a present heap did not refuse");
        };
        assert!(reason.contains("HAL_TEST_REQUIRE_NO_DMA=1"), "{reason}");
        for host in [failing(), denied(), absent()] {
            assert_eq!(launch(Feature::Dma, false, true, &host), Launch::Run);
            assert_eq!(launch(Feature::Dma, true, true, &host), Launch::Run);
        }
    }

    #[test]
    fn a_lane_that_promises_nothing_warns_only_where_permission_is_refused() {
        for feature in Feature::ALL {
            let Launch::Warn(reason) = launch(feature, false, false, &denied()) else {
                panic!("{feature:?} denied did not warn");
            };
            assert!(reason.contains("denied"), "{reason}");
            for host in [present(), failing(), absent(), unchecked()] {
                assert_eq!(launch(feature, false, false, &host), Launch::Run);
            }
        }
    }

    #[test]
    fn a_skip_becomes_a_failure_only_where_tests_must_run() {
        assert!(decide(true, Some("why"), "t", "r"));
        assert!(decide(true, None, "t", "r"));
        assert!(!decide(false, None, "t", "r"));
        let failed =
            std::panic::catch_unwind(|| decide(false, Some("the heap allocates"), "t", "r"));
        let message = *failed.unwrap_err().downcast::<String>().unwrap();
        assert!(message.contains("t would have skipped"), "{message}");
        assert!(message.contains("the heap allocates"), "{message}");
    }

    #[test]
    fn items_that_are_missing_are_absent() {
        let host = first_of(&["/no/such/node-a", "/no/such/node-b"], |path| {
            std::fs::metadata(path).map(drop)
        });
        let Host::Absent(why) = host else {
            panic!("{host:?}");
        };
        assert!(why.starts_with("/no/such/node-a: "), "{why}");
        assert!(why.contains("; /no/such/node-b: "), "{why}");
    }

    #[test]
    fn any_error_but_absence_or_permission_is_failing() {
        let unsupported = |_: &str| Err(std::io::Error::from(ErrorKind::Unsupported));
        assert!(matches!(first_of(&["x"], unsupported), Host::Failing(_)));
        let denied = |_: &str| Err(std::io::Error::from(ErrorKind::PermissionDenied));
        assert!(matches!(first_of(&["x"], denied), Host::Denied(_)));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a_library_the_loader_cannot_find_is_absent() {
        let host = first_of(&["libedgefirst-no-such-library.so.9"], load_library);
        assert!(matches!(host, Host::Absent(_)), "{host:?}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_node_that_is_not_a_heap_is_failing() {
        let host = first_of(&["/dev/dma_heap/no-such-heap", "/dev/null"], check_heap);
        assert!(matches!(host, Host::Failing(_)), "{host:?}");
    }

    #[test]
    fn the_cached_check_agrees_with_a_fresh_one() {
        for feature in Feature::ALL {
            assert_eq!(
                std::mem::discriminant(feature.host()),
                std::mem::discriminant(&check(feature)),
                "{feature:?}"
            );
        }
    }

    #[test]
    fn each_feature_has_its_own_variable() {
        let mut names: Vec<_> = Feature::ALL.iter().map(|f| f.variable()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Feature::ALL.len());
    }
}
