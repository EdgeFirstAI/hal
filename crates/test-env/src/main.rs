// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! `hal-preflight dma-heap`: the DMA heap check a HAL test binary makes when it
//! starts, run from a shell.
//!
//! Prints the heap that allocated, or every heap tried with its error, and
//! exits with the state found:
//!
//! | Status | State |
//! |--------|-------|
//! | 0 | usable: a heap allocates |
//! | 1 | failing: a heap is present but fails |
//! | 3 | denied: a heap refuses this user permission |
//! | 4 | absent: there is no heap |
//!
//! Exits 2 on a usage error.

use edgefirst_test_env::DmaHeap;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    match (args.next().as_deref(), args.next()) {
        (Some("dma-heap"), None) => {
            let (status, text) = match edgefirst_test_env::dma_heap() {
                DmaHeap::Usable(path) => (0, path),
                DmaHeap::Failing(why) => (1, why),
                DmaHeap::Denied(why) => (3, why),
                DmaHeap::Absent(why) => (4, why),
            };
            println!("{text}");
            ExitCode::from(status)
        }
        _ => {
            eprintln!("usage: hal-preflight dma-heap");
            ExitCode::from(2)
        }
    }
}
