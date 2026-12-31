// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use super::platform::PackedImportFormat;
use edgefirst_tensor::{PixelFormat, Tensor, TensorTrait};

/// Selects which import cache to use.
#[derive(Debug, PartialEq)]
pub(super) enum CacheKind {
    Src,
    Dst,
}

/// Destination imports that are not imported again, each while the tensor
/// it was refused for is alive.
#[derive(Debug, Default)]
pub(super) struct RefusedImports {
    entries: Vec<(BufferImportKey, std::sync::Weak<()>)>,
}

impl RefusedImports {
    /// Refuse imports under `key`, in any packed surface, while `backing`,
    /// the [`edgefirst_tensor::BufferIdentity::weak`] guard of the tensor
    /// `key` was built from, is alive. Drops the entries whose tensors are
    /// gone.
    pub(super) fn refuse(&mut self, key: BufferImportKey, backing: std::sync::Weak<()>) {
        self.entries.retain(|(_, b)| b.strong_count() > 0);
        let key = key.unpacked();
        if !self.entries.iter().any(|(k, _)| *k == key) {
            self.entries.push((key, backing));
        }
    }

    /// Whether imports under `key`, in any packed surface, are refused.
    pub(super) fn refuses(&self, key: &BufferImportKey) -> bool {
        let key = key.unpacked();
        self.entries
            .iter()
            .any(|(k, b)| *k == key && b.strong_count() > 0)
    }
}

/// A cached buffer import, retained until evicted by the LRU bound.
///
/// Generic over the platform's owned import object `I` — an `EglImage`
/// (DMA-BUF) on Linux, an IOSurface-backed EGL pbuffer on macOS. Dropping
/// the entry drops `I`, which releases the platform object. The entry
/// outlives the tensor it was built from.
pub(super) struct CachedImport<I> {
    pub(super) import: I,
    /// Optional GL renderbuffer backed by this import (used by direct RGB path).
    pub(super) renderbuffer: Option<u32>,
    /// Monotonic access counter for LRU eviction.
    pub(super) last_used: u64,
}

/// Per-processor zero-copy telemetry: how convert sources reached the GPU
/// and how often a zero-copy opportunity was declined into a copy path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConvertStats {
    /// Sources fed zero-copy: the tensor's Dma buffer became the sampled
    /// texture's storage (EGLImage attach / IOSurface pbuffer bind).
    pub src_imports: u64,
    /// Sources fed from a PBO (GL-internal copy, no CPU visit).
    pub src_pbo_uploads: u64,
    /// Sources fed by CPU map + TexImage upload — the copy path.
    pub src_uploads: u64,
    /// Times a zero-copy source feed was attempted and declined into a
    /// copy path (import/attach failure).
    pub zero_copy_declines: u64,
    /// Times a zero-copy destination import was attempted and declined into
    /// the mapped-texture readback (render to a texture, read back through
    /// `map()` at the destination's offset and pitch), or, for an NV12
    /// destination, to the CPU.
    pub dst_import_fallbacks: u64,
}

/// Identity + geometry that uniquely determine an imported GPU buffer
/// (an EGLImage over a DMA-BUF on Linux; an EGL pbuffer over an IOSurface
/// on macOS).
///
/// `luma_id` / `chroma_id` are the buffer identities, and `chroma_offset`
/// the chroma plane's byte offset in its buffer.
///
/// A destination is keyed on the geometry and offset of the import
/// `dst_import` resolves: sibling `view()`/`batch()` sub-regions that import
/// their parent share a single key, and one that imports its own rows has
/// its own. A source is keyed by its own geometry and `plane_offset`.
///
/// `width` / `height` / `row_stride` / `format` are the geometry the import
/// was made with (the import's, for a destination with a band).
///
/// `packed_surface` is the surface a packed destination import reinterprets
/// the buffer as, and `None` for an import in the tensor's own format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct BufferImportKey {
    pub(super) luma_id: u64,
    pub(super) chroma_id: Option<u64>,
    pub(super) chroma_offset: usize,
    pub(super) plane_offset: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) row_stride: usize,
    pub(super) format: PixelFormat,
    pub(super) packed_surface: Option<PackedSurface>,
    /// The matrix and range a YUV source import declares; `None` for any
    /// other import.
    pub(super) yuv_hints: Option<(
        Option<edgefirst_tensor::ColorEncoding>,
        Option<edgefirst_tensor::ColorRange>,
    )>,
}

/// Format and size of the surface a packed destination import covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PackedSurface {
    pub(super) format: PackedImportFormat,
    pub(super) width: usize,
    pub(super) height: usize,
}

impl BufferImportKey {
    /// Build the cache key from a tensor and the format it will be imported as.
    pub(super) fn from_tensor<T>(img: &Tensor<T>, format: PixelFormat, for_dst: bool) -> Self
    where
        T: num_traits::Num + Clone + std::fmt::Debug + Send + Sync + edgefirst_tensor::Element,
    {
        // A destination keys on the geometry and offset of the import
        // `dst_import` resolves. A source keys on its own geometry and plane
        // offset.
        let dst_import = for_dst.then(|| super::render::dst_import(img, format));
        let (width, height, row_stride, plane_offset) = match dst_import {
            Some(super::render::DstImport {
                offset,
                band: Some(vo),
            }) => (
                vo.parent_width,
                vo.parent_height,
                vo.parent_row_stride,
                offset,
            ),
            _ => (
                img.width().unwrap_or(0),
                img.height().unwrap_or(0),
                img.effective_row_stride().unwrap_or(0),
                img.plane_offset().unwrap_or(0),
            ),
        };
        Self {
            luma_id: img.buffer_identity().id(),
            chroma_id: img.chroma().map(|t| t.buffer_identity().id()),
            chroma_offset: img.chroma().and_then(|t| t.plane_offset()).unwrap_or(0),
            plane_offset,
            width,
            height,
            row_stride,
            format,
            packed_surface: None,
            yuv_hints: (!for_dst && format.is_yuv()).then(|| {
                let cm = crate::colorimetry::resolve_colorimetry(img.colorimetry(), img.height());
                (cm.encoding, cm.range)
            }),
        }
    }

    /// This key for an import of the buffer as a `format` surface of
    /// `width` x `height` pixels.
    pub(super) fn with_packed_surface(
        self,
        format: PackedImportFormat,
        width: usize,
        height: usize,
    ) -> Self {
        Self {
            packed_surface: Some(PackedSurface {
                format,
                width,
                height,
            }),
            ..self
        }
    }

    /// This key for an import in the tensor's own format.
    pub(super) fn unpacked(self) -> Self {
        Self {
            packed_surface: None,
            ..self
        }
    }
}

/// Snapshot of one EGLImage cache's hit/miss counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    /// High-water mark of `entries`. Saturates at `capacity`.
    pub peak_entries: usize,
    /// Entries evicted to stay within `capacity`.
    pub evictions: u64,
}

/// Combined snapshot of every EGLImage cache on the GL processor
/// (source, destination, the NV R8 source cache, its chroma-plane view, and
/// the plane imports of block-tiled sources such as MM21).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GlCacheStats {
    pub src: CacheStats,
    pub dst: CacheStats,
    pub nv_r8: CacheStats,
    pub nv_uv: CacheStats,
    /// Imports of the luma and chroma planes of tiled (MM21) sources.
    pub tiled: CacheStats,
}

impl GlCacheStats {
    /// Total imports performed (cache misses) across all caches.
    pub fn total_misses(&self) -> u64 {
        self.src.misses
            + self.dst.misses
            + self.nv_r8.misses
            + self.nv_uv.misses
            + self.tiled.misses
    }

    /// Peak entries summed across all caches. An upper bound on the number
    /// of buffers pinned at once: entries in different caches can name the
    /// same buffer.
    pub fn total_peak_entries(&self) -> usize {
        self.src.peak_entries
            + self.dst.peak_entries
            + self.nv_r8.peak_entries
            + self.nv_uv.peak_entries
            + self.tiled.peak_entries
    }

    /// Evictions across all caches.
    pub fn total_evictions(&self) -> u64 {
        self.src.evictions
            + self.dst.evictions
            + self.nv_r8.evictions
            + self.nv_uv.evictions
            + self.tiled.evictions
    }
}

/// Buffer-import cache owned by the GL processor: a HashMap with a monotonic
/// access counter for LRU eviction, bounded by `capacity`.
pub(super) struct ImportCache<I> {
    pub(super) entries: std::collections::HashMap<BufferImportKey, CachedImport<I>>,
    pub(super) capacity: usize,
    pub(super) hits: u64,
    pub(super) misses: u64,
    /// Monotonic counter incremented on each access for LRU tracking.
    pub(super) access_counter: u64,
    /// High-water mark of `entries.len()`. See [`CacheStats::peak_entries`].
    peak_entries: usize,
    /// Count of entries evicted to stay within `capacity`. See
    /// [`CacheStats::evictions`].
    evictions: u64,
}

impl<I> ImportCache<I> {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            entries: std::collections::HashMap::with_capacity(capacity),
            capacity,
            hits: 0,
            misses: 0,
            access_counter: 0,
            peak_entries: 0,
            evictions: 0,
        }
    }

    /// Snapshot the hit/miss counters.
    pub(super) fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits,
            misses: self.misses,
            entries: self.entries.len(),
            peak_entries: self.peak_entries,
            evictions: self.evictions,
        }
    }

    /// Insert a freshly created import, evicting the least recently used
    /// entry first if the cache is at capacity, and update the high-water
    /// mark.
    pub(super) fn insert(&mut self, key: BufferImportKey, import: I, renderbuffer: Option<u32>) {
        if self.entries.len() >= self.capacity {
            self.evict_lru();
        }
        let last_used = self.next_timestamp();
        self.entries.insert(
            key,
            CachedImport {
                import,
                renderbuffer,
                last_used,
            },
        );
        self.peak_entries = self.peak_entries.max(self.entries.len());
    }

    /// Look up `key`, counting a hit or a miss and refreshing the entry's LRU
    /// position on a hit.
    pub(super) fn lookup(&mut self, key: &BufferImportKey) -> Option<&I> {
        let ts = self.next_timestamp();
        match self.entries.get_mut(key) {
            Some(cached) => {
                self.hits += 1;
                cached.last_used = ts;
                Some(&cached.import)
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    /// Allocate a new LRU timestamp.
    pub(super) fn next_timestamp(&mut self) -> u64 {
        self.access_counter += 1;
        self.access_counter
    }

    /// Drops every import of the buffer whose identity is `id`.
    pub(super) fn forget_buffer(&mut self, id: u64) {
        self.entries.retain(|key, entry| {
            let keep = key.luma_id != id && key.chroma_id != Some(id);
            if let (false, Some(rbo)) = (keep, entry.renderbuffer) {
                unsafe { edgefirst_gl::gl::DeleteRenderbuffers(1, &rbo) };
            }
            keep
        });
    }

    /// Drop the entry for `key` and the entries of every packed surface of
    /// the same import, deleting their renderbuffers.
    pub(super) fn forget_key(&mut self, key: &BufferImportKey) {
        let import = key.unpacked();
        self.entries.retain(|k, entry| {
            if k.unpacked() != import {
                return true;
            }
            if let Some(rbo) = entry.renderbuffer {
                unsafe { edgefirst_gl::gl::DeleteRenderbuffers(1, &rbo) };
            }
            false
        });
    }

    /// Evict the least recently used entry. Returns `true` if an entry was evicted.
    pub(super) fn evict_lru(&mut self) -> bool {
        if let Some((&evict_id, _)) = self.entries.iter().min_by_key(|(_, entry)| entry.last_used) {
            let evicted = self.entries.remove(&evict_id).expect("key just found");
            self.evictions += 1;
            if let Some(rbo) = evicted.renderbuffer {
                unsafe { edgefirst_gl::gl::DeleteRenderbuffers(1, &rbo) };
            }
            return true;
        }
        false
    }
}

impl<I> Drop for ImportCache<I> {
    fn drop(&mut self) {
        for entry in self.entries.values() {
            if let Some(rbo) = entry.renderbuffer {
                unsafe { edgefirst_gl::gl::DeleteRenderbuffers(1, &rbo) };
            }
        }
        log::debug!(
            "ImportCache stats: {} hits, {} misses, {} entries remaining, \
             peak {}/{}, {} evictions",
            self.hits,
            self.misses,
            self.entries.len(),
            self.peak_entries,
            self.capacity,
            self.evictions
        );
    }
}

#[cfg(test)]
mod tests {
    use super::BufferImportKey;
    use edgefirst_tensor::PixelFormat;
    use std::collections::HashMap;

    fn key(
        luma_id: u64,
        plane_offset: usize,
        width: usize,
        height: usize,
        row_stride: usize,
        format: PixelFormat,
    ) -> BufferImportKey {
        BufferImportKey {
            luma_id,
            chroma_id: None,
            chroma_offset: 0,
            plane_offset,
            width,
            height,
            row_stride,
            format,
            packed_surface: None,
            yuv_hints: None,
        }
    }

    #[test]
    fn a_yuv_source_key_carries_its_matrix_and_range() {
        use edgefirst_tensor::{
            ColorEncoding, ColorRange, Colorimetry, CpuAccess, Tensor, TensorMemory,
        };
        let image = |format| {
            Tensor::<u8>::image(
                64,
                64,
                format,
                Some(TensorMemory::Mem),
                CpuAccess::ReadWrite,
            )
            .unwrap()
        };
        let tag = |encoding, range| Colorimetry {
            space: None,
            transfer: None,
            encoding: Some(encoding),
            range: Some(range),
        };
        let mut yuyv = image(PixelFormat::Yuyv);
        yuyv.set_colorimetry(Some(tag(ColorEncoding::Bt601, ColorRange::Limited)));
        let bt601 = BufferImportKey::from_tensor(&yuyv, PixelFormat::Yuyv, false);
        yuyv.set_colorimetry(Some(tag(ColorEncoding::Bt709, ColorRange::Limited)));
        let bt709 = BufferImportKey::from_tensor(&yuyv, PixelFormat::Yuyv, false);
        yuyv.set_colorimetry(Some(tag(ColorEncoding::Bt709, ColorRange::Full)));
        let full = BufferImportKey::from_tensor(&yuyv, PixelFormat::Yuyv, false);
        assert_ne!(bt601, bt709);
        assert_ne!(bt709, full);

        let mut rgba = image(PixelFormat::Rgba);
        let plain = BufferImportKey::from_tensor(&rgba, PixelFormat::Rgba, false);
        rgba.set_colorimetry(Some(tag(ColorEncoding::Bt601, ColorRange::Limited)));
        assert_eq!(
            plain,
            BufferImportKey::from_tensor(&rgba, PixelFormat::Rgba, false)
        );
        assert_eq!(plain.yuv_hints, None);
    }

    #[test]
    fn a_packed_destination_import_keys_apart_from_a_plain_one() {
        use super::super::platform::PackedImportFormat;
        let plain = key(0xBEEF, 0, 256, 256, 768, PixelFormat::Rgb);
        let packed = plain.with_packed_surface(PackedImportFormat::Rgba8888, 192, 256);
        assert_ne!(plain, packed);
        assert_ne!(
            packed,
            plain.with_packed_surface(PackedImportFormat::Rgba8888, 256, 192)
        );
        assert_ne!(
            packed,
            plain.with_packed_surface(PackedImportFormat::Rgba16161616F, 192, 256)
        );
        assert_eq!(
            packed,
            plain.with_packed_surface(PackedImportFormat::Rgba8888, 192, 256)
        );
    }

    #[test]
    fn a_source_key_carries_its_chroma_plane_offset() {
        use edgefirst_tensor::{Tensor, TensorMemory, TensorTrait};
        let luma = Tensor::<u8>::new(&[16, 16], Some(TensorMemory::Mem), None).unwrap();
        let mut chroma = Tensor::<u8>::new(&[16, 16], Some(TensorMemory::Mem), None).unwrap();
        chroma.set_logical_shape(&[8, 16]).unwrap();
        chroma.set_plane_offset(128);
        let nv12 = Tensor::from_planes(luma, chroma, PixelFormat::Nv12).unwrap();
        let k = BufferImportKey::from_tensor(&nv12, PixelFormat::Nv12, false);
        assert_eq!(k.chroma_offset, 128);
        assert_ne!(
            k,
            BufferImportKey {
                chroma_offset: 0,
                ..k
            }
        );
    }

    /// Forgetting a key drops its packed-surface entries too, and no other import.
    #[test]
    fn forgetting_a_key_drops_every_packed_surface_of_its_import() {
        use super::super::platform::PackedImportFormat;
        use super::ImportCache;
        let plain = key(0xBEEF, 0, 256, 256, 768, PixelFormat::Rgb);
        let packed = plain.with_packed_surface(PackedImportFormat::Rgba8888, 192, 256);
        let wide = plain.with_packed_surface(PackedImportFormat::Rgba16161616F, 192, 256);
        let other = key(0xCAFE, 0, 256, 256, 768, PixelFormat::Rgb);
        let other_packed = other.with_packed_surface(PackedImportFormat::Rgba8888, 192, 256);

        let mut cache: ImportCache<u32> = ImportCache::new(8);
        for (i, k) in [plain, packed, wide, other, other_packed]
            .into_iter()
            .enumerate()
        {
            cache.insert(k, i as u32, None);
        }
        cache.forget_key(&plain);
        let mut left: Vec<u32> = cache.entries.values().map(|e| e.import).collect();
        left.sort_unstable();
        assert_eq!(left, [3, 4]);

        cache.forget_key(&other_packed);
        assert!(cache.entries.is_empty());
    }

    /// A refusal lasts while its tensor lives, however many follow it, and
    /// ends with the tensor; it covers the key's packed surfaces.
    #[test]
    fn a_refusal_lasts_while_its_tensor_lives() {
        use super::super::platform::PackedImportFormat;
        use super::RefusedImports;
        use std::sync::Arc;
        let mut refused = RefusedImports::default();
        let first = key(1, 0, 16, 16, 64, PixelFormat::Rgba);
        let first_tensor = Arc::new(());
        refused.refuse(first, Arc::downgrade(&first_tensor));
        let others: Vec<Arc<()>> = (0..200).map(|_| Arc::new(())).collect();
        for (i, tensor) in others.iter().enumerate() {
            refused.refuse(
                key(2 + i as u64, 0, 16, 16, 64, PixelFormat::Rgba),
                Arc::downgrade(tensor),
            );
        }
        assert!(refused.refuses(&first));
        assert!(refused.refuses(&first.with_packed_surface(PackedImportFormat::Rgba8888, 4, 16)));
        assert!(!refused.refuses(&key(1, 64, 16, 16, 64, PixelFormat::Rgba)));

        drop(first_tensor);
        assert!(!refused.refuses(&first), "a dead tensor's refusal ends");
        drop(others);
        let last = Arc::new(());
        refused.refuse(
            key(9999, 0, 16, 16, 64, PixelFormat::Rgba),
            Arc::downgrade(&last),
        );
        assert_eq!(refused.entries.len(), 1, "dead entries are pruned");
    }

    /// Source views whose offsets share a 64-byte-aligned base but differ in remainder key apart.
    #[test]
    fn source_keys_distinguish_offsets_that_share_an_aligned_base() {
        let a = key(1, 2048, 16, 16, 256, PixelFormat::Rgba);
        let b = key(1, 2064, 16, 16, 256, PixelFormat::Rgba);
        let c = key(1, 2080, 16, 16, 256, PixelFormat::Rgba);
        assert_ne!(a, b);
        assert_ne!(b, c);
        assert_ne!(a, c);
        let mut map: HashMap<BufferImportKey, u32> = HashMap::new();
        map.insert(a, 1);
        map.insert(b, 2);
        map.insert(c, 3);
        assert_eq!(map.len(), 3, "three remainders, three imports");
    }

    /// `peak_entries` and `evictions` track capacity pressure, and eviction follows LRU order.
    #[test]
    fn peak_and_evictions_report_capacity_pressure() {
        use super::ImportCache;
        let k = |id| key(id, 0, 64, 64, 64, PixelFormat::Grey);
        let mut cache: ImportCache<u32> = ImportCache::new(2);

        cache.insert(k(1), 10, None);
        cache.insert(k(2), 20, None);
        let full = cache.stats();
        assert_eq!((full.entries, full.peak_entries), (2, 2));
        assert_eq!(full.evictions, 0, "a cache within capacity must not evict");

        // A third buffer at capacity evicts the LRU entry, k(1).
        cache.insert(k(3), 30, None);
        let pressed = cache.stats();
        assert_eq!(pressed.entries, 2, "capacity is enforced");
        assert_eq!(
            pressed.evictions, 1,
            "an over-capacity insert must record an eviction — this is the \
             signal that separates a workload that fits from one that thrashes, \
             since peak_entries saturates at capacity in both cases"
        );
        assert_eq!(pressed.peak_entries, 2, "peak saturates at capacity");
        assert!(!cache.entries.contains_key(&k(1)), "LRU entry was evicted");
        assert!(cache.entries.contains_key(&k(3)), "new entry was inserted");
    }

    #[test]
    fn cache_key_distinguishes_foreign_plane_offset() {
        // Two non-view imports at different plane offsets are distinct entries.
        let mut map: HashMap<BufferImportKey, u32> = HashMap::new();
        let base = key(0xABCD, 0, 64, 64, 64, PixelFormat::Grey);
        let at_offset = key(0xABCD, 4096, 64, 64, 64, PixelFormat::Grey);
        map.insert(base, 1);
        map.insert(at_offset, 2);
        assert_eq!(
            map.len(),
            2,
            "offset-distinct foreign imports must not collide"
        );
        assert_eq!(map.get(&base), Some(&1));
        assert_eq!(map.get(&at_offset), Some(&2));

        // Identical keys collide.
        map.insert(base, 3);
        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&base), Some(&3));
    }

    #[test]
    fn cache_key_collapses_sibling_views() {
        // Sibling destination views of one buffer key identically to the whole parent.
        use edgefirst_tensor::{Region, Tensor, TensorMemory};
        let parent = Tensor::<u8>::image(
            64,
            64,
            PixelFormat::Rgba,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let a = parent.view(Region::new(0, 0, 32, 32)).unwrap();
        let b = parent.view(Region::new(0, 32, 32, 32)).unwrap();
        // Destinations (`for_dst = true`) collapse onto the parent key.
        let ka = BufferImportKey::from_tensor(&a, PixelFormat::Rgba, true);
        let kb = BufferImportKey::from_tensor(&b, PixelFormat::Rgba, true);
        let kp = BufferImportKey::from_tensor(&parent, PixelFormat::Rgba, true);
        assert_eq!(
            ka, kb,
            "sibling dst views collapse to one parent-keyed import"
        );
        assert_eq!(ka, kp, "a dst view keys identically to its whole parent");
        assert_eq!(
            ka.plane_offset, 0,
            "a dst view contributes no offset to the key"
        );
        // Views of whole rows import those rows and key apart on Linux.
        let top = parent.view(Region::new(0, 0, 64, 32)).unwrap();
        let bottom = parent.view(Region::new(0, 32, 64, 32)).unwrap();
        let kt = BufferImportKey::from_tensor(&top, PixelFormat::Rgba, true);
        let kb = BufferImportKey::from_tensor(&bottom, PixelFormat::Rgba, true);
        assert_eq!(kt != kb, cfg!(target_os = "linux"));
        assert_eq!(kb.height == 32, cfg!(target_os = "linux"));
        assert_eq!((ka.width, ka.height), (64, 64), "keyed on parent geometry");

        // Sources (`for_dst = false`) key on their own region.
        let sa = BufferImportKey::from_tensor(&a, PixelFormat::Rgba, false);
        let sb = BufferImportKey::from_tensor(&b, PixelFormat::Rgba, false);
        assert_ne!(sa, sb, "source views key on their own region (no collapse)");
        assert_eq!(
            (sa.width, sa.height),
            (32, 32),
            "a source view keys on its own dimensions"
        );
    }

    #[test]
    fn cache_key_distinguishes_geometry() {
        // One buffer reconfigured to different geometry produces distinct keys.
        let mut map: HashMap<BufferImportKey, u32> = HashMap::new();
        let g0 = key(0xBEEF, 0, 128, 96, 128, PixelFormat::Grey);
        let g1 = key(0xBEEF, 0, 96, 128, 96, PixelFormat::Grey); // different w/h/stride
        let g2 = key(0xBEEF, 0, 128, 96, 128, PixelFormat::Nv12); // different format
        map.insert(g0, 1);
        map.insert(g1, 2);
        map.insert(g2, 3);
        assert_eq!(
            map.len(),
            3,
            "geometry/format-distinct reuses must not collide"
        );

        // The same identity and geometry is a hit.
        let g0_again = key(0xBEEF, 0, 128, 96, 128, PixelFormat::Grey);
        map.insert(g0_again, 4);
        assert_eq!(map.len(), 3);
        assert_eq!(map.get(&g0), Some(&4));
    }

    #[test]
    fn cache_key_distinguishes_stride() {
        // A stride-only change is a distinct key.
        let mut map: HashMap<BufferImportKey, u32> = HashMap::new();
        let tight = key(0xBEEF, 0, 128, 96, 128, PixelFormat::Grey);
        let padded = key(0xBEEF, 0, 128, 96, 256, PixelFormat::Grey); // stride differs
        map.insert(tight, 1);
        map.insert(padded, 2);
        assert_eq!(map.len(), 2, "stride-distinct imports must not collide");
        assert_eq!(map.get(&tight), Some(&1));
        assert_eq!(map.get(&padded), Some(&2));
    }
}
