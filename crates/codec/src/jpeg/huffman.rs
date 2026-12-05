// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Huffman table construction and decoding with a tiered fast lookahead LUT.
//!
//! Fast-table width is selected per CPU tier ([`cpu::entropy_huffman_fast_bits`]):
//! 10 bits everywhere except the widest tiers (aarch64 `High`, x86 `Avx2`),
//! which take 11. Entries are packed `u16 = (symbol << 8) | len`.

use crate::error::CodecError;
use crate::jpeg::bitstream::{BitCursor, BitStream};
use crate::jpeg::cpu;
use edgefirst_tensor::scratch::BufferCounters;
use edgefirst_tensor::{BufferMemory, BufferStats};

/// Maximum Huffman code length in JPEG.
const MAX_CODE_LEN: usize = 16;

/// Sets `v` to `len` copies of `value`, reusing its storage.
fn refill<T: Clone>(v: &mut Vec<T>, len: usize, value: T) -> crate::Result<()> {
    v.clear();
    edgefirst_tensor::alloc::try_resize(v, len, value)?;
    Ok(())
}

/// A Huffman lookup table with a runtime-sized fast path.
#[derive(Debug, Clone)]
pub struct HuffmanTable {
    /// Packed fast lookup: `(symbol << 8) | code_length`. `code_length == 0`
    /// means the code is longer than `fast_bits` (slow path).
    fast: Vec<u16>,
    /// Combined code+magnitude fast lookup. For lookahead windows where the
    /// Huffman code and its magnitude bits both fit in `fast_bits`, the entry
    /// packs the fully decoded coefficient:
    ///
    /// `(sign-extended value as u16) << 16 | run << 8 | total_bits`
    ///
    /// where `total_bits = code_len + magnitude_bits` is the `consume` amount.
    /// `0` means miss (size-0 symbols other than the ones below, or codes that
    /// spill past the window).
    ///
    /// Three size-0 symbols are stored as hits:
    ///
    /// - **DC size 0** (`is_ac == false`, symbol 0x00): `value = 0, run = 0`.
    /// - **EOB** (`is_ac == true`, symbol 0x00): the sentinel `run = 0xFF`,
    ///   which moves `k` past 63.
    /// - **ZRL** (`is_ac == true`, symbol 0xF0): `value = 0, run = 15`.
    ///
    /// For DC tables the symbol is the size, so `run == 0` on every valid hit.
    fast_ac: Vec<u32>,
    /// Paired-coefficient lookup (AC tables only; empty for DC). Decodes up to
    /// two coefficients per probe when both fit the lookahead window.
    ///
    /// Entry: `val2:i8 << 24 | val1:i8 << 16 | run2:u4 << 12 | run1:u4 << 8 |
    /// total_bits:u8`. `0` = miss (EOB/ZRL windows, codes past the window,
    /// magnitudes over 7 bits).
    ///
    /// Single coefficients are stored as phantom pairs (`val2 = 0, run2 = 0`).
    /// The block decoder always stores `val2` at the second position and
    /// advances `k` by `(val2 != 0)`; a real second value is never zero.
    pair_ac: Vec<u32>,
    /// Lookahead width used to index `fast`.
    fast_bits: u8,
    /// Code values indexed by increasing code length. Used for slow decode.
    symbols: Vec<u8>,
    /// `max_code[i]` = maximum code value for codes of length `i+1`.
    max_code: [i32; MAX_CODE_LEN],
    /// `val_offset[i]` = index into `symbols` for the first code of length `i+1`.
    val_offset: [i32; MAX_CODE_LEN],
}

impl HuffmanTable {
    /// Build a Huffman table using the process-wide CPU tier's fast-bit width.
    ///
    /// `is_ac` selects the run/size interpretation of size-0 symbols in the
    /// combined table; see [`Self::fast_ac`].
    pub fn build(counts: &[u8; 16], values: &[u8], is_ac: bool) -> crate::Result<Self> {
        Self::build_with_fast_bits(counts, values, cpu::entropy_huffman_fast_bits(), is_ac)
    }

    /// Build with an explicit fast-lookup width (8..=12).
    pub fn build_with_fast_bits(
        counts: &[u8; 16],
        values: &[u8],
        fast_bits: u8,
        is_ac: bool,
    ) -> crate::Result<Self> {
        let mut table = Self::empty();
        table.rebuild_with_fast_bits(counts, values, fast_bits, is_ac)?;
        Ok(table)
    }

    /// A table holding no storage, to be rebuilt before use.
    fn empty() -> Self {
        Self {
            fast: Vec::new(),
            fast_ac: Vec::new(),
            pair_ac: Vec::new(),
            fast_bits: 0,
            symbols: Vec::new(),
            max_code: [-1; MAX_CODE_LEN],
            val_offset: [0; MAX_CODE_LEN],
        }
    }

    /// Rebuilds the table for a new DHT payload in place, reusing its
    /// storage. On error the table must not be used until a rebuild
    /// succeeds.
    pub(crate) fn rebuild(
        &mut self,
        counts: &[u8; 16],
        values: &[u8],
        is_ac: bool,
    ) -> crate::Result<()> {
        self.rebuild_with_fast_bits(counts, values, cpu::entropy_huffman_fast_bits(), is_ac)
    }

    /// Bytes the table's storage holds.
    pub(crate) fn held_bytes(&self) -> usize {
        self.fast.capacity() * std::mem::size_of::<u16>()
            + (self.fast_ac.capacity() + self.pair_ac.capacity()) * std::mem::size_of::<u32>()
            + self.symbols.capacity()
    }

    fn rebuild_with_fast_bits(
        &mut self,
        counts: &[u8; 16],
        values: &[u8],
        fast_bits: u8,
        is_ac: bool,
    ) -> crate::Result<()> {
        let fast_bits = fast_bits.clamp(8, 12);
        let fast_size = 1usize << fast_bits;
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        if values.len() < total {
            return Err(CodecError::InvalidData(
                "DHT: fewer values than count sum".into(),
            ));
        }

        // Reject code lengths that are not a prefix code (Kraft): after `count`
        // codes of length L, no more than 2^L can exist.
        let mut assigned: u32 = 0;
        for (i, &count) in counts.iter().enumerate() {
            assigned += count as u32;
            if assigned > (1u32 << (i + 1)) {
                return Err(CodecError::InvalidData(
                    "DHT: oversubscribed Huffman code lengths".into(),
                ));
            }
            assigned <<= 1;
        }

        let mut max_code = [-1i32; MAX_CODE_LEN];
        let mut val_offset = [0i32; MAX_CODE_LEN];

        let mut code: u32 = 0;
        let mut si = 0usize;

        for (i, &count) in counts.iter().enumerate() {
            if count > 0 {
                val_offset[i] = si as i32 - code as i32;
                si += count as usize;
                max_code[i] = (code + count as u32 - 1) as i32;
                code += count as u32;
            }
            code <<= 1;
        }

        refill(&mut self.fast, fast_size, 0)?;
        let fast = &mut self.fast;
        code = 0;
        si = 0;
        for (i, &count) in counts.iter().enumerate() {
            let bit_len = (i + 1) as u8;
            for _ in 0..count {
                if bit_len <= fast_bits {
                    let symbol = values[si];
                    let fill = 1 << (fast_bits - bit_len);
                    let base = (code << (fast_bits - bit_len)) as usize;
                    let packed = ((symbol as u16) << 8) | (bit_len as u16);
                    for j in 0..fill {
                        fast[base + j] = packed;
                    }
                }
                code += 1;
                si += 1;
            }
            code <<= 1;
        }

        // Combined code+magnitude table: for every window whose code hits the
        // fast table and whose magnitude bits fit in the window, store the
        // sign-extended coefficient value.
        refill(&mut self.fast_ac, fast_size, 0)?;
        let fast = &self.fast;
        let fast_ac = &mut self.fast_ac;
        for (idx, &packed) in fast.iter().enumerate() {
            let len = (packed & 0xFF) as u8;
            if len == 0 {
                continue;
            }
            let symbol = (packed >> 8) as u8;
            let run = (symbol >> 4) as u32;
            let size = symbol & 0x0F;
            if size == 0 {
                // Size-0 symbols: store the three listed in the `fast_ac` field
                // docs; the rest stay a miss.
                fast_ac[idx] = match (is_ac, symbol) {
                    (false, 0x00) => len as u32,              // DC diff 0
                    (true, 0x00) => (0xFF << 8) | len as u32, // EOB sentinel
                    (true, 0xF0) => (15 << 8) | len as u32,   // ZRL
                    _ => 0,
                };
                continue;
            }
            if len + size > fast_bits {
                continue; // magnitude spills past the window
            }
            let mag = ((idx >> (fast_bits - len - size)) as u32) & ((1u32 << size) - 1);
            let val = BitStream::extend(mag, size) as i16;
            fast_ac[idx] = ((val as u16 as u32) << 16) | (run << 8) | (len + size) as u32;
        }

        // Paired-coefficient table (see the `pair_ac` field docs).
        self.pair_ac.clear();
        if is_ac {
            refill(&mut self.pair_ac, fast_size, 0)?;
            let pair_ac = &mut self.pair_ac;
            // First code+magnitude of a window, when it is a pairable
            // coefficient: size 1..=7 (value fits i8) fully inside the window.
            let coeff_at = |idx: usize, offset: u8| -> Option<(u8, u8, i8)> {
                let sub = (idx << offset) & (fast_size - 1);
                let packed = fast[sub];
                let len = (packed & 0xFF) as u8;
                if len == 0 {
                    return None;
                }
                let symbol = (packed >> 8) as u8;
                let run = symbol >> 4;
                let size = symbol & 0x0F;
                if size == 0 || size > 7 || offset + len + size > fast_bits {
                    return None; // EOB/ZRL, wide magnitude, or spills the window
                }
                // `sub` already carries the window shifted up by `offset`, so
                // the magnitude sits `len` bits below its top.
                let shift = fast_bits - len - size;
                let mag = ((sub >> shift) as u32) & ((1u32 << size) - 1);
                let val = BitStream::extend(mag, size) as i8;
                Some((len + size, run, val))
            };
            for (idx, entry) in pair_ac.iter_mut().enumerate() {
                let Some((used1, run1, val1)) = coeff_at(idx, 0) else {
                    continue;
                };
                // Second coefficient from the remaining window bits, else a
                // phantom (val2 = 0, run2 = 0) single.
                let (total, run2, val2) = match coeff_at(idx, used1) {
                    Some((used2, run2, val2)) => (used1 + used2, run2, val2),
                    None => (used1, 0, 0),
                };
                *entry = ((val2 as u8 as u32) << 24)
                    | ((val1 as u8 as u32) << 16)
                    | ((run2 as u32) << 12)
                    | ((run1 as u32) << 8)
                    | total as u32;
            }
        }

        self.symbols.clear();
        edgefirst_tensor::alloc::try_extend_from_slice(&mut self.symbols, &values[..total])?;
        self.fast_bits = fast_bits;
        self.max_code = max_code;
        self.val_offset = val_offset;
        Ok(())
    }

    /// Probe the paired-coefficient table (AC tables only — the table is empty
    /// for DC tables and this must not be called on them). Non-zero hit ⇒ one
    /// or two fully decoded coefficients; see [`Self::pair_ac`] for the layout.
    #[inline(always)]
    pub fn probe_pair_ac(&self, cur: &BitCursor<'_>) -> u32 {
        debug_assert!(!self.pair_ac.is_empty(), "pair probe on a DC table");
        let window = cur.peek(self.fast_bits) as usize;
        // SAFETY: peek returns fast_bits bits, so window < 1 << fast_bits,
        // the length pair_ac was allocated with for every AC table.
        unsafe { *self.pair_ac.get_unchecked(window) }
    }

    /// Probe the combined code+magnitude table with a `fast_bits`-wide window
    /// read from `cur`. Non-zero hit ⇒ `(value << 16) | (run << 8) | total_bits`.
    #[inline(always)]
    pub fn probe_fast_ac(&self, cur: &BitCursor<'_>) -> u32 {
        let window = cur.peek(self.fast_bits) as usize;
        // SAFETY: peek returns fast_bits bits, so window < 1 << fast_bits,
        // which is exactly the length fast_ac was allocated with.
        unsafe { *self.fast_ac.get_unchecked(window) }
    }

    /// Decode one Huffman symbol from the bit cursor.
    ///
    /// The caller must have refilled the buffer to ≥ 32 bits ([`BitCursor::refill`]).
    #[inline(always)]
    pub fn decode_symbol(&self, cur: &mut BitCursor<'_>) -> crate::Result<u8> {
        let peek = cur.peek(self.fast_bits) as usize;
        // peek is always < 2^fast_bits; table was sized to match.
        let packed = unsafe { *self.fast.get_unchecked(peek) };
        let len = (packed & 0xFF) as u8;
        if len > 0 {
            cur.consume(len);
            return Ok((packed >> 8) as u8);
        }
        self.decode_slow(cur)
    }

    /// Slow Huffman decode for codes longer than `fast_bits`. Consumes at most
    /// 16 buffered bits.
    #[inline(always)]
    fn decode_slow(&self, cur: &mut BitCursor<'_>) -> crate::Result<u8> {
        let fb = self.fast_bits;
        let mut code = cur.peek(fb) as i32;
        cur.consume(fb);

        for i in (fb as usize)..MAX_CODE_LEN {
            code = (code << 1) | cur.get_bits(1) as i32;

            if code <= self.max_code[i] {
                let idx = (code + self.val_offset[i]) as usize;
                if idx < self.symbols.len() {
                    return Ok(self.symbols[idx]);
                }
            }
        }

        Err(CodecError::InvalidData("JPEG: invalid Huffman code".into()))
    }
}

/// Per-slot DHT fingerprint plus the built LUT, reused across frames. The
/// storage of every table grows to the largest payload and is reused.
///
/// The LUTs are moved into the parse result for the decode and
/// [`Self::restore`]d afterwards.
#[derive(Debug)]
pub(crate) struct HuffmanCache {
    dc: [CachedDht; 4],
    ac: [CachedDht; 4],
    counters: BufferCounters,
}

impl Default for HuffmanCache {
    fn default() -> Self {
        Self {
            dc: Default::default(),
            ac: Default::default(),
            counters: BufferCounters::new("huffman_cache", BufferMemory::Heap),
        }
    }
}

#[derive(Debug, Default)]
struct CachedDht {
    /// `counts` and `values` hold the payload `table` was built from.
    valid: bool,
    counts: [u8; 16],
    values: Vec<u8>,
    table: Option<HuffmanTable>,
    /// Bytes of `values` and of the table's storage at the last build.
    bytes: usize,
}

impl HuffmanCache {
    fn slot(&mut self, class: u8, id: usize) -> &mut CachedDht {
        if class == 0 {
            &mut self.dc[id]
        } else {
            &mut self.ac[id]
        }
    }

    /// Return a built table for this DHT payload, taking a cached LUT when the
    /// counts and symbols match the previous frame, else rebuilding the
    /// slot's table in its own storage.
    pub(crate) fn intern(
        &mut self,
        class: u8,
        id: usize,
        counts: &[u8; 16],
        values: &[u8],
    ) -> crate::Result<HuffmanTable> {
        let slot = self.slot(class, id);
        if slot.valid && slot.counts == *counts && slot.values.as_slice() == values {
            if let Some(table) = slot.table.take() {
                return Ok(table);
            }
        }
        slot.valid = false;
        let mut table = slot.table.take().unwrap_or_else(HuffmanTable::empty);
        let built = table.rebuild(counts, values, class != 0).and_then(|()| {
            slot.values.clear();
            edgefirst_tensor::alloc::try_extend_from_slice(&mut slot.values, values)?;
            Ok(())
        });
        let bytes = table.held_bytes() + slot.values.capacity();
        let grew = bytes != slot.bytes;
        slot.bytes = bytes;
        let result = match built {
            Ok(()) => {
                slot.counts = *counts;
                slot.valid = true;
                Ok(table)
            }
            Err(e) => {
                slot.table = Some(table);
                Err(e)
            }
        };
        if grew {
            let held = self.held_bytes();
            self.counters.record_allocation(held);
        }
        result
    }

    /// Return a table taken by [`Self::intern`] to its slot.
    pub(crate) fn put_back(&mut self, class: u8, id: usize, table: HuffmanTable) {
        self.slot(class, id).table = Some(table);
    }

    /// Move tables from a finished parse/decode back into the cache.
    pub(crate) fn restore(
        &mut self,
        dc_tables: &mut [Option<HuffmanTable>; 4],
        ac_tables: &mut [Option<HuffmanTable>; 4],
    ) {
        for i in 0..4 {
            if let Some(t) = dc_tables[i].take() {
                self.dc[i].table = Some(t);
            }
            if let Some(t) = ac_tables[i].take() {
                self.ac[i].table = Some(t);
            }
        }
    }

    /// Counts one use of the cache.
    pub(crate) fn record_use(&mut self) {
        self.counters.record_use();
    }

    fn held_bytes(&self) -> usize {
        self.dc.iter().chain(&self.ac).map(|slot| slot.bytes).sum()
    }

    /// Frees every table and payload. Counts are kept.
    pub(crate) fn release(&mut self) {
        for slot in self.dc.iter_mut().chain(self.ac.iter_mut()) {
            *slot = CachedDht::default();
        }
        self.counters.record_release();
    }

    /// A snapshot attributed to `backend`.
    pub(crate) fn stats(&self, backend: &'static str) -> BufferStats {
        self.counters.stats(backend)
    }
}

/// Entropy-decode result for one block: whether any AC coefficient was
/// written, and the highest zigzag index that was written (`last_k`, 0 for a
/// DC-only block), which bounds the block's occupied zigzag prefix.
#[derive(Debug, Clone, Copy)]
pub struct BlockInfo {
    /// Any non-zero AC coefficient decoded (DC-only shortcut gate).
    pub has_ac: bool,
    /// Highest zigzag index written (upper bound; a baked ZRL writes a zero).
    pub last_k: u8,
}

/// Decode one 8×8 block of quantised DCT coefficients from the
/// entropy-coded data. Dequantisation happens inside the IDCT kernels.
///
/// `prev_has_ac` tracks whether the shared `coeffs` scratch holds AC values
/// from the previous block. When the previous block was DC-only, only
/// `coeffs[0]` is cleared.
///
/// One [`BitCursor::refill`] per coefficient covers the Huffman code (≤ 16
/// bits) plus its magnitude bits (≤ 11). The combined `fast_ac` probe
/// resolves code, run and sign-extended value with one table load and one
/// `consume` when both fit the lookahead; EOB arrives through the same probe
/// as a `run = 0xFF` sentinel (see [`HuffmanTable::fast_ac`]).
///
/// The block runs on a [`BitCursor`]; state is committed back to the stream
/// on every exit, error exits included.
#[inline(never)]
pub fn decode_block<const PAIR: bool>(
    bs: &mut BitStream<'_>,
    dc_table: &HuffmanTable,
    ac_table: &HuffmanTable,
    coeffs: &mut [i16; 64],
    dc_pred: &mut i32,
    prev_has_ac: &mut bool,
) -> crate::Result<BlockInfo> {
    let mut cur = bs.cursor();
    let res = decode_block_cur::<PAIR>(&mut cur, dc_table, ac_table, coeffs, dc_pred, prev_has_ac);
    bs.commit(cur);
    res
}

/// Cursor-side body of [`decode_block`].
#[inline(always)]
fn decode_block_cur<const PAIR: bool>(
    cur: &mut BitCursor<'_>,
    dc_table: &HuffmanTable,
    ac_table: &HuffmanTable,
    coeffs: &mut [i16; 64],
    dc_pred: &mut i32,
    prev_has_ac: &mut bool,
) -> crate::Result<BlockInfo> {
    if *prev_has_ac {
        *coeffs = [0i16; 64];
    } else {
        coeffs[0] = 0;
    }

    cur.refill(); // ≥ 32 bits: DC code (≤16) + DC magnitude (≤11)
                  // Combined fast path: one lookup yields the sign-extended DC diff and
                  // the total bits to consume. An entry with a non-zero run falls
                  // through.
    let dc_fa = dc_table.probe_fast_ac(cur);
    if dc_fa != 0 && dc_fa & 0xFF00 == 0 {
        cur.consume((dc_fa & 0xFF) as u8);
        *dc_pred += (dc_fa >> 16) as u16 as i16 as i32;
    } else {
        let dc_size = dc_table.decode_symbol(cur)?;
        if dc_size > 0 {
            if dc_size > 11 {
                return Err(CodecError::InvalidData("JPEG: DC size > 11".into()));
            }
            let dc_val = cur.get_bits(dc_size);
            let dc_diff = BitStream::extend(dc_val, dc_size);
            *dc_pred += dc_diff;
        }
    }
    coeffs[0] = *dc_pred as i16;

    let mut has_ac = false;
    let mut last_k = 0usize;
    let mut k = 1;
    while k < 64 {
        cur.refill(); // ≥ 32 bits: covers every probe below (pair total ≤ 12)

        // Paired fast path: up to two coefficients in one probe and one
        // consume. A phantom writes value 0 into the next undecoded slot and `k`
        // advances by `(val2 != 0)`.
        let pa = if PAIR { ac_table.probe_pair_ac(cur) } else { 0 };
        if pa != 0 {
            let run1 = ((pa >> 8) & 0xF) as usize;
            let k1 = k + run1;
            // SAFETY: k1 ≤ 63 + 15 < ZIGZAG_EXT length (320).
            let zz1 = unsafe { *crate::jpeg::types::ZIGZAG_EXT.get_unchecked(k1) } as usize;
            if k1 >= 64 {
                return Err(CodecError::InvalidData(
                    "JPEG: AC coefficient past end".into(),
                ));
            }
            let val2 = ((pa >> 24) as u8 as i8) as i16;
            let pos2 = k1 + 1 + ((pa >> 12) & 0xF) as usize;
            if pos2 < 64 {
                cur.consume((pa & 0xFF) as u8);
                // SAFETY: k1 < 64 and pos2 < 64 (checked above).
                unsafe {
                    *coeffs.get_unchecked_mut(zz1) = ((pa >> 16) as u8 as i8) as i16;
                    *coeffs.get_unchecked_mut(
                        *crate::jpeg::types::ZIGZAG_EXT.get_unchecked(pos2) as usize,
                    ) = val2;
                }
                k = pos2 + (val2 != 0) as usize;
                has_ac = true;
                last_k = k - 1;
                continue;
            }
            if val2 == 0 || k1 == 63 {
                // The block ends at coefficient 1: consume only its bits, taken
                // from the single-coefficient probe.
                let fa = ac_table.probe_fast_ac(cur);
                debug_assert!(fa != 0);
                debug_assert_eq!((fa >> 8) & 0xFF, run1 as u32);
                cur.consume((fa & 0xFF) as u8);
                // SAFETY: k1 < 64 (checked above).
                unsafe {
                    *coeffs.get_unchecked_mut(zz1) = ((pa >> 16) as u8 as i8) as i16;
                }
                k = k1 + 1;
                has_ac = true;
                last_k = k1;
                continue;
            }
            return Err(CodecError::InvalidData(
                "JPEG: AC coefficient past end".into(),
            ));
        }

        // Combined fast path: code, run and sign-extended value in one probe
        // and one consume. Covers EOB (run-0xFF sentinel), ZRL (run 15, value 0)
        // and single coefficients with magnitudes wider than 7 bits.
        let fa = ac_table.probe_fast_ac(cur);
        if fa != 0 {
            cur.consume((fa & 0xFF) as u8);
            let run = ((fa >> 8) & 0xFF) as usize;
            k += run;
            // SAFETY: k <= 63 + 255 < ZIGZAG_EXT length (320).
            let natural_idx = unsafe { *crate::jpeg::types::ZIGZAG_EXT.get_unchecked(k) } as usize;
            if k >= 64 {
                if run == 0xFF {
                    break; // EOB, baked into the probe table
                }
                return Err(CodecError::InvalidData(
                    "JPEG: AC coefficient past end".into(),
                ));
            }
            // SAFETY: k < 64 (checked above), so natural_idx is < 64.
            unsafe {
                *coeffs.get_unchecked_mut(natural_idx) = (fa >> 16) as u16 as i16;
            }
            has_ac = true;
            last_k = k;
            k += 1;
            continue;
        }

        let symbol = ac_table.decode_symbol(cur)?;
        if symbol == 0x00 {
            break; // EOB (code longer than the fast window)
        }

        let run = (symbol >> 4) as usize;
        let size = symbol & 0x0F;

        if size == 0 {
            // ZRL (0xF0): sixteen zero coefficients; any other size-0 symbol is invalid.
            if symbol != 0xF0 {
                return Err(CodecError::InvalidData("JPEG: invalid AC RS".into()));
            }
            k += 16;
            if k > 64 {
                return Err(CodecError::InvalidData("JPEG: AC run past end".into()));
            }
            continue;
        }

        k += run;
        if k >= 64 {
            return Err(CodecError::InvalidData(
                "JPEG: AC coefficient past end".into(),
            ));
        }

        if size > 10 {
            return Err(CodecError::InvalidData(format!(
                "JPEG: AC coefficient size {size} exceeds spec maximum (10)"
            )));
        }
        let val = cur.get_bits(size);
        let coeff = BitStream::extend(val, size);
        // SAFETY: k < 64 (checked above); ZIGZAG values are all < 64.
        unsafe {
            let natural_idx = *crate::jpeg::types::ZIGZAG.get_unchecked(k) as usize;
            *coeffs.get_unchecked_mut(natural_idx) = coeff as i16;
        }
        has_ac = true;
        last_k = k;
        k += 1;
    }

    *prev_has_ac = has_ac;
    Ok(BlockInfo {
        has_ac,
        last_k: last_k as u8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_simple_table() {
        let mut counts = [0u8; 16];
        counts[0] = 2;
        let values = [0x00, 0x01];
        let table = HuffmanTable::build(&counts, &values, true).unwrap();

        let data = [0b1000_0000];
        let bs = BitStream::new(&data, 0);
        let mut cur = bs.cursor();
        assert_eq!(table.decode_symbol(&mut cur).unwrap(), 1);
    }

    /// `fast_ac` stores DC size-0 as value 0, AC EOB with the 0xFF run sentinel
    /// and ZRL as run 15 / value 0.
    #[test]
    fn fast_ac_bakes_size_zero_symbols() {
        let mut counts = [0u8; 16];
        counts[0] = 2;
        let values = [0x00, 0xF0];

        let dc = HuffmanTable::build(&counts, &values, false).unwrap();
        // Window of all-zero bits selects the first (size-0) code.
        assert_eq!(dc.fast_ac[0], 1, "DC size-0: value 0, run 0, 1 bit");

        let ac = HuffmanTable::build(&counts, &values, true).unwrap();
        assert_eq!(ac.fast_ac[0], (0xFF << 8) | 1, "EOB: run sentinel 0xFF");
        // Second 1-bit code (window with the top bit set) is ZRL.
        let zrl = ac.fast_ac[1 << (ac.fast_bits - 1)];
        assert_eq!(zrl, (15 << 8) | 1, "ZRL: value 0, run 15, 1 bit");
    }

    #[test]
    fn roundtrip_dc_values() {
        let mut counts = [0u8; 16];
        counts[0] = 0;
        counts[1] = 1;
        counts[2] = 5;
        counts[3] = 1;
        counts[4] = 1;
        counts[5] = 1;
        counts[6] = 1;
        counts[7] = 1;
        counts[8] = 1;
        let values = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let table = HuffmanTable::build(&counts, &values, false).unwrap();
        assert!(!table.fast.is_empty());
    }

    #[test]
    fn build_rejects_truncated_values() {
        let mut counts = [0u8; 16];
        counts[0] = 2;
        let values = [0u8];
        let result = HuffmanTable::build(&counts, &values, true);
        assert!(result.is_err());
    }

    /// Code lengths that are not a canonical prefix code are rejected.
    #[test]
    fn build_rejects_oversubscribed_code_lengths() {
        let mut counts = [0u8; 16];
        counts[0] = 3; // only two 1-bit codes can exist
        let values = [0u8, 1, 2];
        assert!(HuffmanTable::build(&counts, &values, true).is_err());

        // Oversubscription deeper in the tree, past the fast-table width.
        let mut counts = [0u8; 16];
        counts[0] = 1;
        counts[1] = 3; // one 1-bit code leaves room for only two 2-bit codes
        let values = [0u8, 1, 2, 3];
        assert!(HuffmanTable::build(&counts, &values, true).is_err());

        // A full canonical code builds: two 1-bit codes.
        let mut counts = [0u8; 16];
        counts[0] = 2;
        let values = [0u8, 1];
        assert!(HuffmanTable::build(&counts, &values, true).is_ok());
    }

    /// Minimal JPEG entropy encoder for round-trip tests: canonical codes for
    /// a caller-chosen DHT, MSB-first bit writer with FF stuffing.
    struct TestEncoder {
        /// (code, len) per DC symbol value.
        dc_codes: std::collections::HashMap<u8, (u32, u8)>,
        /// (code, len) per AC symbol value.
        ac_codes: std::collections::HashMap<u8, (u32, u8)>,
        bits: Vec<u8>,
        acc: u64,
        nbits: u32,
    }

    impl TestEncoder {
        fn canonical(counts: &[u8; 16], values: &[u8]) -> std::collections::HashMap<u8, (u32, u8)> {
            let mut codes = std::collections::HashMap::new();
            let mut code = 0u32;
            let mut si = 0usize;
            for (i, &count) in counts.iter().enumerate() {
                for _ in 0..count {
                    codes.insert(values[si], (code, (i + 1) as u8));
                    code += 1;
                    si += 1;
                }
                code <<= 1;
            }
            codes
        }

        fn new(
            dc_counts: &[u8; 16],
            dc_values: &[u8],
            ac_counts: &[u8; 16],
            ac_values: &[u8],
        ) -> Self {
            Self {
                dc_codes: Self::canonical(dc_counts, dc_values),
                ac_codes: Self::canonical(ac_counts, ac_values),
                bits: Vec::new(),
                acc: 0,
                nbits: 0,
            }
        }

        fn put_bits(&mut self, value: u32, n: u8) {
            for i in (0..n).rev() {
                self.acc = (self.acc << 1) | ((value >> i) & 1) as u64;
                self.nbits += 1;
                if self.nbits == 8 {
                    let b = self.acc as u8;
                    self.bits.push(b);
                    if b == 0xFF {
                        self.bits.push(0x00);
                    }
                    self.acc = 0;
                    self.nbits = 0;
                }
            }
        }

        fn put_dc_symbol(&mut self, symbol: u8) {
            let (code, len) = self.dc_codes[&symbol];
            self.put_bits(code, len);
        }

        fn put_ac_symbol(&mut self, symbol: u8) {
            let (code, len) = self.ac_codes[&symbol];
            self.put_bits(code, len);
        }

        /// Encode one AC coefficient as (run, value != 0).
        fn put_coeff(&mut self, run: u8, val: i32) {
            let size = (32 - (val.unsigned_abs()).leading_zeros()) as u8;
            self.put_ac_symbol((run << 4) | size);
            let mag = if val < 0 {
                (val + (1 << size) - 1) as u32
            } else {
                val as u32
            };
            self.put_bits(mag, size);
        }

        fn finish(mut self) -> Vec<u8> {
            if self.nbits > 0 {
                let pad = 8 - self.nbits;
                let b = ((self.acc << pad) | ((1u64 << pad) - 1)) as u8;
                self.bits.push(b);
                if b == 0xFF {
                    self.bits.push(0x00);
                }
            }
            self.bits
        }
    }

    /// DHT with 4 three-bit DC size codes and four-bit AC codes covering small
    /// runs/sizes, ZRL, EOB and a size-8 symbol.
    fn test_tables() -> (
        HuffmanTable,
        HuffmanTable,
        [u8; 16],
        Vec<u8>,
        [u8; 16],
        Vec<u8>,
    ) {
        let mut dc_counts = [0u8; 16];
        dc_counts[2] = 4; // 3-bit codes for DC sizes 0..=3
        let dc_values = vec![0u8, 1, 2, 3];
        let mut ac_counts = [0u8; 16];
        ac_counts[3] = 10; // 4-bit codes
        let ac_values = vec![0x00u8, 0x01, 0x02, 0x12, 0x21, 0xF0, 0xF1, 0xE1, 0xD1, 0x08];
        let dc = HuffmanTable::build_with_fast_bits(&dc_counts, &dc_values, 10, false).unwrap();
        let ac = HuffmanTable::build_with_fast_bits(&ac_counts, &ac_values, 10, true).unwrap();
        (dc, ac, dc_counts, dc_values, ac_counts, ac_values)
    }

    /// Blocks encoded then decoded with `decode_block` match the expected
    /// coefficients across the pair, phantom, boundary, ZRL, EOB and size-8 paths.
    #[test]
    fn decode_block_roundtrip_pair_paths() {
        use crate::jpeg::types::ZIGZAG;
        let (dc, ac, dc_counts, dc_values, ac_counts, ac_values) = test_tables();

        // Each block: (dc_diff, &[(zero_run, value)], explicit_eob)
        // Zigzag positions fill as k = 1 + Σ(run_i + 1).
        type Block = (i32, Vec<(u8, i32)>, bool);
        let blocks: Vec<Block> = vec![
            // Adjacent small pairs (pair hits), then EOB.
            (2, vec![(0, 3), (0, -1), (0, 2), (1, -2)], true),
            // Single small coefficient (phantom), EOB.
            (-1, vec![(2, 1)], true),
            // DC-only block (EOB immediately).
            (0, vec![], true),
            // Coefficient landing exactly at zigzag 63: no EOB after.
            (1, vec![(15, 1), (15, -1), (15, 1), (14, 1)], false),
            // Next block right after the boundary case: pairs again.
            (3, vec![(0, -3), (0, 3)], true),
            // ZRL then a coefficient, then a size-8 value (single-probe path).
            (0, vec![(15, 1), (0, 1), (0, 200)], true),
            // Dense run of 63 alternating values.
            (
                -2,
                (0..63)
                    .map(|i| (0u8, if i % 2 == 0 { 1 } else { -1 }))
                    .collect(),
                false,
            ),
        ];

        let mut enc = TestEncoder::new(&dc_counts, &dc_values, &ac_counts, &ac_values);
        for (dc_diff, coeffs, eob) in &blocks {
            let size = (32 - dc_diff.unsigned_abs().leading_zeros()) as u8;
            enc.put_dc_symbol(size);
            if size > 0 {
                let mag = if *dc_diff < 0 {
                    (dc_diff + (1 << size) - 1) as u32
                } else {
                    *dc_diff as u32
                };
                enc.put_bits(mag, size);
            }
            let mut k = 1;
            for &(run, val) in coeffs {
                let mut r = run;
                while r >= 16 {
                    enc.put_ac_symbol(0xF0);
                    r -= 16;
                    k += 16;
                }
                enc.put_coeff(r, val);
                k += r as usize + 1;
            }
            if *eob {
                assert!(k < 64, "test case bug: EOB after full block");
                enc.put_ac_symbol(0x00);
            } else {
                assert_eq!(k, 64, "test case bug: unfinished block without EOB");
            }
        }
        let data = enc.finish();

        let mut bs = BitStream::new(&data, 0);
        let mut dc_pred = 0i32;
        let mut prev_has_ac = true;
        let mut coeffs = [0i16; 64];
        let mut expect_pred = 0i32;
        for (bi, (dc_diff, entries, _)) in blocks.iter().enumerate() {
            let info = decode_block::<true>(
                &mut bs,
                &dc,
                &ac,
                &mut coeffs,
                &mut dc_pred,
                &mut prev_has_ac,
            )
            .unwrap_or_else(|e| panic!("block {bi}: {e:?}"));
            expect_pred += dc_diff;
            let mut expected = [0i16; 64];
            expected[0] = expect_pred as i16;
            let mut k = 1usize;
            let mut expect_last = 0usize;
            for &(run, val) in entries {
                k += run as usize;
                expected[ZIGZAG[k] as usize] = val as i16;
                expect_last = k;
                k += 1;
            }
            assert_eq!(coeffs, expected, "block {bi} coefficients");
            assert_eq!(info.has_ac, !entries.is_empty(), "block {bi} has_ac");
            if info.has_ac {
                assert!(
                    (info.last_k as usize) >= expect_last,
                    "block {bi}: last_k {} < highest nonzero {}",
                    info.last_k,
                    expect_last
                );
            }
        }
        assert!(!bs.overran(), "stream over-consumed");
    }

    /// A fingerprint change evicts the table left in the slot.
    #[test]
    fn cache_rebuild_evicts_stale_table() {
        let mut counts = [0u8; 16];
        counts[0] = 2;
        let values_a = [0u8, 1];
        let values_b = [2u8, 3];
        let mut cache = HuffmanCache::default();

        let ta = cache.intern(1, 0, &counts, &values_a).unwrap();
        cache.restore(
            &mut [None, None, None, None],
            &mut [Some(ta), None, None, None],
        );

        // Payload change; the returned table is dropped without a restore.
        let _tb = cache.intern(1, 0, &counts, &values_b).unwrap();

        // Same payload again.
        let tb2 = cache.intern(1, 0, &counts, &values_b).unwrap();
        let data = [0b0000_0000];
        let bs = BitStream::new(&data, 0);
        let mut cur = bs.cursor();
        assert_eq!(
            tb2.decode_symbol(&mut cur).unwrap(),
            2,
            "stale table for the previous DHT payload was returned"
        );
    }

    #[test]
    fn cache_hit_takes_and_restore_returns() {
        let mut counts = [0u8; 16];
        counts[0] = 2;
        let values = [0u8, 1];
        let mut cache = HuffmanCache::default();
        let t1 = cache.intern(0, 0, &counts, &values).unwrap();
        assert!(cache.dc[0].table.is_none());
        cache.restore(
            &mut [Some(t1), None, None, None],
            &mut [None, None, None, None],
        );
        assert!(cache.dc[0].table.is_some());

        let t2 = cache.intern(0, 0, &counts, &values).unwrap();
        assert!(cache.dc[0].table.is_none());
        // Same payload: intern does not rebuild.
        cache.restore(
            &mut [Some(t2), None, None, None],
            &mut [None, None, None, None],
        );

        // Different symbols: miss, rebuild, then a matching intern hits.
        let values_miss = [0u8, 2];
        let t3 = cache.intern(0, 0, &counts, &values_miss).unwrap();
        cache.restore(
            &mut [Some(t3), None, None, None],
            &mut [None, None, None, None],
        );
        assert!(cache.dc[0].table.is_some());
        let _t4 = cache.intern(0, 0, &counts, &values_miss).unwrap();
        assert!(cache.dc[0].table.is_none());
    }
}
