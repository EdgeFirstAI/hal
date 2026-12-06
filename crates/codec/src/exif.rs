// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! EXIF orientation parsing.
//!
//! The codec reports the source's EXIF orientation in [`ImageInfo`] and does
//! not rotate pixels. The orientation tag follows the standard EXIF mapping
//! (1 = identity, 3 = 180°, 6 = 90° CW, 8 = 270° CW, 2/4/5/7 = same with
//! horizontal flip).

/// Map a raw EXIF orientation tag (1..=8) to `(rotation_degrees, flip_horizontal)`.
/// Unknown values map to the identity `(0, false)`.
pub(crate) fn orientation_from_tag(tag: u16) -> (u16, bool) {
    match tag {
        1 => (0, false),
        2 => (0, true),
        3 => (180, false),
        4 => (180, true),
        5 => (270, true),
        6 => (90, false),
        7 => (90, true),
        8 => (270, false),
        _ => (0, false),
    }
}

/// Read the EXIF orientation tag and return `(rotation_degrees, flip_horizontal)`.
///
/// Accepts both the JPEG APP1 segment payload (which starts with the
/// `"Exif\0\0"` identifier before the TIFF header) and a raw TIFF block (as
/// carried in a PNG `eXIf` chunk). When the identifier is present it is
/// stripped before parsing. The block is read in place. A block whose IFDs do
/// not parse, or whose IFD0 has no orientation tag, reads as `(0, false)`. A
/// block with more than [`MAX_CHAIN`] IFDs in its main chain, or more than
/// [`MAX_IFDS`] IFDs in all, is malformed and reads as `(0, false)`.
pub(crate) fn read_exif_orientation(exif_data: &[u8]) -> (u16, bool) {
    let tiff = exif_data.strip_prefix(b"Exif\0\0").unwrap_or(exif_data);
    match orientation_tag(tiff) {
        Some(Some(tag)) => orientation_from_tag(tag as u16),
        _ => (0, false),
    }
}

/// Tag of the orientation field.
const TAG_ORIENTATION: u16 = 0x0112;
/// Tag of the Exif IFD pointer in the TIFF IFDs.
const TAG_EXIF_IFD: u16 = 0x8769;
/// Tag of the GPS IFD pointer in the TIFF IFDs.
const TAG_GPS_IFD: u16 = 0x8825;
/// Tag of the interoperability IFD pointer in the Exif IFD.
const TAG_INTEROP_IFD: u16 = 0xa005;
/// Most IFDs in the main chain.
const MAX_CHAIN: usize = 8;
/// Most IFDs read in one block, child IFDs included.
const MAX_IFDS: usize = 32;

/// The IFD kinds, by the pointer that leads to them.
#[derive(Clone, Copy, PartialEq)]
enum Ifd {
    Tiff,
    Exif,
    Gps,
    Interop,
}

/// A TIFF block being validated, with the IFD offsets already read.
struct Tiff<'a> {
    data: &'a [u8],
    little_endian: bool,
    seen: [usize; MAX_IFDS],
    seen_len: usize,
    /// The last orientation field of IFD0: its first unsigned value, or
    /// `None` when it holds none.
    orientation: Option<Option<u32>>,
}

/// The orientation field of IFD0 in the TIFF block `data`: `None` when the
/// block is malformed, `Some(None)` when IFD0 has no such field, and
/// otherwise its first unsigned value, or `1` when it holds none.
fn orientation_tag(data: &[u8]) -> Option<Option<u32>> {
    let little_endian = match data.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    if data.len() < 8 {
        return None;
    }
    let mut tiff = Tiff {
        data,
        little_endian,
        seen: [0; MAX_IFDS],
        seen_len: 0,
        orientation: None,
    };
    if tiff.u16(2)? != 42 {
        return None;
    }
    let mut offset = tiff.u32(4)? as usize;
    let mut index = 0;
    while offset != 0 {
        if index >= MAX_CHAIN {
            return None;
        }
        offset = tiff.ifd(offset, Ifd::Tiff, index == 0)?;
        index += 1;
    }
    Some(tiff.orientation.map(|value| value.unwrap_or(1)))
}

impl Tiff<'_> {
    fn u16(&self, at: usize) -> Option<u16> {
        let bytes: [u8; 2] = self.data.get(at..at.checked_add(2)?)?.try_into().ok()?;
        Some(if self.little_endian {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    }

    fn u32(&self, at: usize) -> Option<u32> {
        let bytes: [u8; 4] = self.data.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(if self.little_endian {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    }

    /// The first value of a BYTE, SHORT or LONG field of `count` values at
    /// `at`.
    fn uint(&self, kind: u16, count: u32, at: usize) -> Option<u32> {
        if count == 0 {
            return None;
        }
        match kind {
            1 => self.data.get(at).map(|&b| u32::from(b)),
            3 => self.u16(at).map(u32::from),
            4 => self.u32(at),
            _ => None,
        }
    }

    /// Validates the IFD at `offset` and the child IFDs it points to, and
    /// returns the offset of the next IFD. `None` when anything is out of
    /// bounds or an IFD is read twice.
    fn ifd(&mut self, offset: usize, kind: Ifd, ifd0: bool) -> Option<usize> {
        let count = self.u16(offset)?;
        if self.seen[..self.seen_len].contains(&offset) || self.seen_len == MAX_IFDS {
            return None;
        }
        self.seen[self.seen_len] = offset;
        self.seen_len += 1;
        let mut entry = offset + 2;
        for _ in 0..count {
            if self.data.len() - entry < 12 {
                return None;
            }
            let tag = self.u16(entry)?;
            let field_kind = self.u16(entry + 2)?;
            let field_count = self.u32(entry + 4)?;
            let unit: usize = match field_kind {
                1 | 2 | 6 | 7 => 1,
                3 | 8 => 2,
                4 | 9 | 11 => 4,
                5 | 10 | 12 => 8,
                _ => 0,
            };
            let len = unit.checked_mul(field_count as usize)?;
            let value_at = if len <= 4 {
                entry + 8
            } else {
                let at = self.u32(entry + 8)? as usize;
                if self.data.len() < at || self.data.len() - at < len {
                    return None;
                }
                at
            };
            let child = match (kind, tag) {
                (Ifd::Tiff, TAG_EXIF_IFD) => Some(Ifd::Exif),
                (Ifd::Tiff, TAG_GPS_IFD) => Some(Ifd::Gps),
                (Ifd::Exif, TAG_INTEROP_IFD) => Some(Ifd::Interop),
                _ => None,
            };
            if let Some(child) = child {
                let at = self.uint(field_kind, field_count, value_at)? as usize;
                if self.ifd(at, child, false)? != 0 {
                    return None;
                }
            } else if ifd0 && tag == TAG_ORIENTATION {
                self.orientation = Some(self.uint(field_kind, field_count, value_at));
            }
            entry += 12;
        }
        if self.data.len() - entry < 4 {
            return None;
        }
        self.u32(entry).map(|next| next as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exif_orientation_default() {
        assert_eq!(read_exif_orientation(&[]), (0, false));
    }

    #[test]
    fn orientation_tag_mapping() {
        assert_eq!(orientation_from_tag(1), (0, false));
        assert_eq!(orientation_from_tag(2), (0, true));
        assert_eq!(orientation_from_tag(3), (180, false));
        assert_eq!(orientation_from_tag(4), (180, true));
        assert_eq!(orientation_from_tag(5), (270, true));
        assert_eq!(orientation_from_tag(6), (90, false));
        assert_eq!(orientation_from_tag(7), (90, true));
        assert_eq!(orientation_from_tag(8), (270, false));
        assert_eq!(orientation_from_tag(99), (0, false));
    }

    /// The orientation kamadak-exif reads from `tiff`.
    fn reference(tiff: &[u8]) -> (u16, bool) {
        let Ok(parsed) = ::exif::Reader::new().read_raw(tiff.to_vec()) else {
            return (0, false);
        };
        let Some(field) = parsed.get_field(::exif::Tag::Orientation, ::exif::In::PRIMARY) else {
            return (0, false);
        };
        orientation_from_tag(field.value.get_uint(0).unwrap_or(1) as u16)
    }

    /// One IFD entry: tag, type, count and its 4-byte value field.
    type Entry = (u16, u16, u32, [u8; 4]);

    /// Writes TIFF integers in one byte order.
    struct Writer {
        le: bool,
        out: Vec<u8>,
    }

    impl Writer {
        fn u16(&mut self, v: u16) {
            let b = if self.le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            };
            self.out.extend_from_slice(&b);
        }

        fn u32(&mut self, v: u32) {
            let b = if self.le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            };
            self.out.extend_from_slice(&b);
        }

        fn ifd(&mut self, entries: &[Entry], next: u32) {
            self.u16(entries.len() as u16);
            for &(tag, kind, count, value) in entries {
                self.u16(tag);
                self.u16(kind);
                self.u32(count);
                self.out.extend_from_slice(&value);
            }
            self.u32(next);
        }
    }

    fn short(le: bool, v: u16) -> [u8; 4] {
        let b = if le { v.to_le_bytes() } else { v.to_be_bytes() };
        [b[0], b[1], 0, 0]
    }

    fn long(le: bool, v: u32) -> [u8; 4] {
        if le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    }

    /// A TIFF block whose IFD0, at offset 8, holds `ifd0` and links to
    /// `next`, followed by `tail`.
    fn tiff(le: bool, ifd0: &[Entry], next: u32, tail: &[u8]) -> Vec<u8> {
        let mut w = Writer {
            le,
            out: if le { b"II".to_vec() } else { b"MM".to_vec() },
        };
        w.u16(42);
        w.u32(8);
        w.ifd(ifd0, next);
        w.out.extend_from_slice(tail);
        w.out
    }

    /// A TIFF block with an Exif IFD (holding an orientation field and an
    /// interoperability IFD), an out-of-line RATIONAL value and an IFD1, all
    /// valid, and IFD0's orientation `orientation`.
    fn full(le: bool, orientation: u16) -> Vec<u8> {
        // IFD0 has 3 entries: 8 + 2 + 36 + 4 = 50 bytes.
        let exif_at = 50u32;
        let interop_at = exif_at + 2 + 24 + 4;
        let rational_at = interop_at + 2 + 12 + 4;
        let ifd1_at = rational_at + 8;
        let mut w = Writer {
            le,
            out: Vec::new(),
        };
        w.ifd(
            &[
                (0x0112, 3, 1, short(le, 3)),
                (0xa005, 4, 1, long(le, interop_at)),
            ],
            0,
        );
        w.ifd(&[(0x0001, 2, 4, *b"R98\0")], 0);
        w.u32(72);
        w.u32(1);
        w.ifd(&[(0x0112, 3, 1, short(le, 8))], 0);
        tiff(
            le,
            &[
                (0x0112, 3, 1, short(le, orientation)),
                (0x011a, 5, 1, long(le, rational_at)),
                (0x8769, 4, 1, long(le, exif_at)),
            ],
            ifd1_at,
            &w.out,
        )
    }

    #[test]
    fn orientation_is_read_in_both_byte_orders() {
        for le in [true, false] {
            for tag in 1..=8 {
                let block = full(le, tag);
                assert_eq!(read_exif_orientation(&block), orientation_from_tag(tag));
                assert_eq!(read_exif_orientation(&block), reference(&block));
                let mut app1 = b"Exif\0\0".to_vec();
                app1.extend_from_slice(&block);
                assert_eq!(read_exif_orientation(&app1), orientation_from_tag(tag));
            }
        }
    }

    #[test]
    fn field_types_and_counts_read_as_the_reference_does() {
        for le in [true, false] {
            let cases: [&[Entry]; 8] = [
                &[(0x0112, 4, 1, long(le, 6))],
                &[(0x0112, 1, 1, [3, 0, 0, 0])],
                &[(0x0112, 3, 0, short(le, 6))],
                &[(0x0112, 2, 2, *b"6\0\0\0")],
                &[(0x0112, 3, 1, short(le, 9))],
                &[(0x0112, 3, 1, short(le, 3)), (0x0112, 3, 1, short(le, 6))],
                &[(0x0100, 3, 1, short(le, 640))],
                &[(0x0112, 99, 1, short(le, 6))],
            ];
            for entries in cases {
                let block = tiff(le, entries, 0, &[]);
                assert_eq!(
                    read_exif_orientation(&block),
                    reference(&block),
                    "{entries:?}"
                );
            }
            let block = tiff(le, &[(0x0112, 3, 1, short(le, 6))], 0, &[]);
            assert_eq!(read_exif_orientation(&block), (90, false));
        }
    }

    #[test]
    fn malformed_blocks_read_as_the_reference_does() {
        for le in [true, false] {
            let block = full(le, 6);
            for len in 0..block.len() {
                let cut = &block[..len];
                assert_eq!(read_exif_orientation(cut), reference(cut), "cut at {len}");
            }
            for at in 0..block.len() {
                for value in [0x00, 0x01, 0x08, 0x2a, 0x32, 0x80, 0xff] {
                    let mut bad = block.clone();
                    bad[at] = value;
                    assert_eq!(
                        read_exif_orientation(&bad),
                        reference(&bad),
                        "byte {at} set to {value:#x}"
                    );
                }
            }
            let looped = tiff(le, &[(0x0112, 3, 1, short(le, 6))], 8, &[]);
            assert_eq!(read_exif_orientation(&looped), (0, false));
            assert_eq!(reference(&looped), (0, false));
        }
    }

    /// A block whose IFD0 holds orientation 6 and links to `extra` empty
    /// IFDs.
    fn chained(le: bool, extra: usize) -> Vec<u8> {
        // IFD0 has 1 entry: 8 + 2 + 12 + 4 = 26 bytes; each empty IFD is 6.
        let at = |i: usize| (26 + 6 * i) as u32;
        let mut w = Writer {
            le,
            out: Vec::new(),
        };
        for i in 0..extra {
            w.ifd(&[], if i + 1 < extra { at(i + 1) } else { 0 });
        }
        let next = if extra > 0 { at(0) } else { 0 };
        tiff(le, &[(0x0112, 3, 1, short(le, 6))], next, &w.out)
    }

    #[test]
    fn a_main_chain_longer_than_the_limit_is_malformed() {
        for le in [true, false] {
            assert_eq!(
                read_exif_orientation(&chained(le, MAX_CHAIN - 1)),
                (90, false)
            );
            assert_eq!(read_exif_orientation(&chained(le, MAX_CHAIN)), (0, false));
        }
    }

    /// A block whose IFD0 holds orientation 6 and points to `children`
    /// empty GPS IFDs.
    fn with_children(le: bool, children: usize) -> Vec<u8> {
        let ifd0_len = 2 + 12 * (children + 1) + 4;
        let at = |i: usize| (8 + ifd0_len + 6 * i) as u32;
        let mut entries: Vec<Entry> = vec![(0x0112, 3, 1, short(le, 6))];
        let mut w = Writer {
            le,
            out: Vec::new(),
        };
        for i in 0..children {
            entries.push((0x8825, 4, 1, long(le, at(i))));
            w.ifd(&[], 0);
        }
        tiff(le, &entries, 0, &w.out)
    }

    #[test]
    fn more_ifds_than_the_limit_is_malformed() {
        for le in [true, false] {
            let fits = with_children(le, MAX_IFDS - 1);
            assert_eq!(read_exif_orientation(&fits), (90, false));
            let over = with_children(le, MAX_IFDS);
            assert_eq!(read_exif_orientation(&over), (0, false));
        }
    }
}
