// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Switches that turn a known-issue workaround off.
//!
//! Every function returns `false` unless the crate is built with the
//! `known-issues` feature, and the code a switch selects is compiled only
//! with that feature. With a workaround off the library takes the path the
//! workaround avoids: one known to fail on some hardware or software versions
//! and not covered by tests. The feature is for development and testing only.
//!
//! With the feature, the process environment selects one workaround:
//!
//! | Variable | Value |
//! |----------|-------|
//! | `KNOWN_ISSUE_MODE` | `off` turns the selected workaround off; anything else leaves it on |
//! | `KNOWN_ISSUE` | the issue number whose workaround is selected |
//! | `KNOWN_ISSUE_PART` | optional: the one part of the workaround to turn off |
//!
//! The environment is read once, on the first call.

/// Returns whether the workaround for `issue` is turned off.
#[cfg(feature = "known-issues")]
#[inline]
pub fn workaround_off(issue: u32) -> bool {
    selected().is_some_and(|s| s.issue == issue)
}

/// Returns whether the workaround for `issue` is turned off.
#[cfg(not(feature = "known-issues"))]
#[inline(always)]
pub fn workaround_off(_issue: u32) -> bool {
    false
}

/// Returns whether part `part` of the workaround for `issue` is turned off.
///
/// True when the issue is selected and `KNOWN_ISSUE_PART` is unset or names
/// `part`.
#[cfg(feature = "known-issues")]
#[inline]
pub fn workaround_part_off(issue: u32, part: &str) -> bool {
    selected().is_some_and(|s| s.issue == issue && s.part.as_deref().is_none_or(|p| p == part))
}

/// Returns whether part `part` of the workaround for `issue` is turned off.
#[cfg(not(feature = "known-issues"))]
#[inline(always)]
pub fn workaround_part_off(_issue: u32, _part: &str) -> bool {
    false
}

/// Reporting helpers for probe tests. The audit runner reads the lines they
/// print.
#[cfg(feature = "known-issues")]
pub mod probe {
    use std::time::Instant;

    /// The mode a probe runs in.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Mode {
        /// The workaround is on.
        On,
        /// The workaround is off.
        Off,
    }

    /// Returns the mode `KNOWN_ISSUE_MODE` selects; `On` unless it is `off`.
    pub fn mode() -> Mode {
        if std::env::var("KNOWN_ISSUE_MODE").is_ok_and(|v| v == "off") {
            Mode::Off
        } else {
            Mode::On
        }
    }

    /// Reports that the probe cannot run on this host, with the reason.
    ///
    /// Prints `known-issue-probe: skipped: <reason>`. The caller returns
    /// without failing.
    pub fn skip(reason: &str) {
        println!("known-issue-probe: skipped: {reason}");
    }

    /// Reports a measurement as `known-issue-metric: <name>=<value>`.
    pub fn metric(name: &str, value: f64) {
        println!("known-issue-metric: {name}={value:.4}");
    }

    /// Reports an observation as `known-issue-note: <text>`.
    pub fn note(text: &str) {
        println!("known-issue-note: {text}");
    }

    /// Fails the probe with the documented symptom of its issue.
    ///
    /// # Panics
    ///
    /// Always, with `known-issue-bug: <token>: <detail>`. `token` is the
    /// stable name the probe manifest matches.
    pub fn bug(token: &str, detail: &str) -> ! {
        panic!("known-issue-bug: {token}: {detail}");
    }

    /// Returns the median wall time of `run`, in milliseconds, over `iters`
    /// calls made after `warmup` unmeasured calls.
    ///
    /// # Panics
    ///
    /// When `iters` is zero.
    pub fn median_ms(warmup: usize, iters: usize, mut run: impl FnMut()) -> f64 {
        assert!(iters > 0, "median_ms needs at least one iteration");
        for _ in 0..warmup {
            run();
        }
        let mut samples: Vec<f64> = (0..iters)
            .map(|_| {
                let start = Instant::now();
                run();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    }
}

#[cfg(any(feature = "known-issues", test))]
struct Selected {
    issue: u32,
    part: Option<String>,
}

#[cfg(feature = "known-issues")]
fn selected() -> Option<&'static Selected> {
    static PROBE_SELECTION: std::sync::OnceLock<Option<Selected>> = std::sync::OnceLock::new();
    PROBE_SELECTION
        .get_or_init(|| {
            parse(
                std::env::var("KNOWN_ISSUE_MODE").ok().as_deref(),
                std::env::var("KNOWN_ISSUE").ok().as_deref(),
                std::env::var("KNOWN_ISSUE_PART").ok(),
            )
        })
        .as_ref()
}

#[cfg(any(feature = "known-issues", test))]
fn parse(mode: Option<&str>, issue: Option<&str>, part: Option<String>) -> Option<Selected> {
    if mode != Some("off") {
        return None;
    }
    let issue = issue?.trim().parse().ok()?;
    Some(Selected {
        issue,
        part: part.filter(|p| !p.is_empty()),
    })
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    #[cfg(not(feature = "known-issues"))]
    fn no_workaround_is_off_without_the_feature() {
        assert!(!super::workaround_off(306));
        assert!(!super::workaround_part_off(308, "hook"));
    }

    #[test]
    fn only_off_mode_with_a_numeric_issue_selects() {
        assert!(parse(None, Some("306"), None).is_none());
        assert!(parse(Some("on"), Some("306"), None).is_none());
        assert!(parse(Some("off"), None, None).is_none());
        assert!(parse(Some("off"), Some("vivante"), None).is_none());
        let s = parse(Some("off"), Some(" 306 "), None).unwrap();
        assert_eq!(s.issue, 306);
        assert!(s.part.is_none());
    }

    #[test]
    fn an_empty_part_selects_every_part() {
        let s = parse(Some("off"), Some("308"), Some(String::new())).unwrap();
        assert!(s.part.is_none());
        let s = parse(Some("off"), Some("308"), Some("hook".into())).unwrap();
        assert_eq!(s.part.as_deref(), Some("hook"));
    }
}
