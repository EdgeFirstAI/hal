// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Grow-only scratch buffers with usage counters.
//!
//! [`ScratchVec`] and [`ScratchImage`] hold one allocation that only ever
//! grows. Every call that hands out the buffer is counted, as is every
//! allocation, and [`BufferStats`] reports the totals.

use crate::alloc::byte_size;
use crate::error::{Error, Result};
use crate::{CpuAccess, DType, PixelFormat, PixelLayout, TensorDyn, TensorMemory};

/// Alignment, in bytes, of the first byte of a host-memory image from
/// [`ScratchImage::view`].
const HOST_IMAGE_ALIGN: usize = 64;

/// Where a buffer's storage lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BufferMemory {
    /// Process heap.
    Heap,
    /// POSIX shared memory.
    Shm,
    /// DMA-BUF, or the platform's native zero-copy buffer.
    DmaBuf,
    /// A GPU texture or other GPU-resident buffer.
    GpuTexture,
    /// Memory a device driver allocated and mapped into the process.
    DriverMapped,
}

impl From<TensorMemory> for BufferMemory {
    fn from(memory: TensorMemory) -> Self {
        match memory {
            TensorMemory::Mem => Self::Heap,
            TensorMemory::Shm => Self::Shm,
            TensorMemory::DmaBuf => Self::DmaBuf,
            TensorMemory::IoSurface
            | TensorMemory::Pbo
            | TensorMemory::Cuda
            | TensorMemory::D3d11Texture => Self::GpuTexture,
        }
    }
}

impl From<BufferMemory> for edgefirst_tensor_abi::EfBufferMemory {
    fn from(memory: BufferMemory) -> Self {
        match memory {
            BufferMemory::Heap => Self::Heap,
            BufferMemory::Shm => Self::Shm,
            BufferMemory::DmaBuf => Self::Dmabuf,
            BufferMemory::GpuTexture => Self::GpuTexture,
            BufferMemory::DriverMapped => Self::DriverMapped,
        }
    }
}

/// A snapshot of one buffer's usage.
#[derive(Debug, Clone, PartialEq)]
pub struct BufferStats {
    /// The component that owns the buffer.
    pub backend: &'static str,
    /// The buffer's name within its component.
    pub name: &'static str,
    /// Where the buffer's storage lives.
    pub memory: BufferMemory,
    /// Bytes currently held; zero after a release.
    pub bytes: usize,
    /// Allocations made since creation.
    pub allocations: u64,
    /// Times the buffer was handed out since creation.
    pub uses: u64,
}

/// Usage counters for one buffer.
#[derive(Debug, Clone)]
pub struct BufferCounters {
    name: &'static str,
    memory: BufferMemory,
    bytes: usize,
    allocations: u64,
    uses: u64,
}

impl BufferCounters {
    /// Counters for the buffer `name` held in `memory`, with nothing held.
    pub fn new(name: &'static str, memory: BufferMemory) -> Self {
        Self {
            name,
            memory,
            bytes: 0,
            allocations: 0,
            uses: 0,
        }
    }

    /// Records an allocation; the buffer now holds `bytes`.
    pub fn record_allocation(&mut self, bytes: usize) {
        self.allocations += 1;
        self.bytes = bytes;
    }

    /// Records one use of the buffer.
    pub fn record_use(&mut self) {
        self.uses += 1;
    }

    /// Records that the buffer was released: it holds no bytes, and the
    /// allocation and use counts are kept.
    pub fn record_release(&mut self) {
        self.bytes = 0;
    }

    /// A snapshot attributed to `backend`.
    pub fn stats(&self, backend: &'static str) -> BufferStats {
        BufferStats {
            backend,
            name: self.name,
            memory: self.memory,
            bytes: self.bytes,
            allocations: self.allocations,
            uses: self.uses,
        }
    }
}

/// A heap buffer that grows to the largest length requested and is reused.
#[derive(Debug)]
pub struct ScratchVec<T> {
    data: Vec<T>,
    counters: BufferCounters,
}

impl<T> ScratchVec<T> {
    /// An empty buffer named `name`.
    pub fn new(name: &'static str) -> Self {
        Self {
            data: Vec::new(),
            counters: BufferCounters::new(name, BufferMemory::Heap),
        }
    }

    /// Frees the held allocation. Counts are kept.
    pub fn release(&mut self) {
        self.data = Vec::new();
        self.counters.record_release();
    }

    /// A snapshot attributed to `backend`.
    pub fn stats(&self, backend: &'static str) -> BufferStats {
        self.counters.stats(backend)
    }
}

impl<T: Clone + Default> ScratchVec<T> {
    /// The first `len` elements of the buffer, growing it when it is shorter.
    ///
    /// Elements are not cleared between calls; new elements are
    /// `T::default()`. The buffer never shrinks.
    ///
    /// # Errors
    ///
    /// [`Error::AllocationFailed`] when growing fails. The buffer, its
    /// contents and its counters are then unchanged.
    pub fn get(&mut self, len: usize) -> Result<&mut [T]> {
        let bytes = byte_size::<T>(len)?;
        let grew = len > self.data.capacity();
        if grew {
            let additional = len - self.data.len();
            self.data
                .try_reserve_exact(additional)
                .map_err(|_| Error::AllocationFailed { bytes })?;
        }
        let target = self.data.len().max(len);
        crate::alloc::try_resize(&mut self.data, target, T::default())?;
        if grew {
            self.counters
                .record_allocation(self.data.capacity() * std::mem::size_of::<T>());
        }
        self.counters.record_use();
        Ok(&mut self.data[..len])
    }
}

#[derive(Debug)]
struct HeldImage {
    storage: Storage,
    width: usize,
    height: usize,
    format: PixelFormat,
    dtype: DType,
    memory: Option<TensorMemory>,
    access: CpuAccess,
}

/// An image buffer whose storage grows on each axis to the largest size
/// requested and is reused.
///
/// [`view`](Self::view) returns an image laid out from the first byte of the
/// held storage, sharing it by reference count. An image stays valid after
/// the held storage is grown, released or dropped; it then keeps the previous
/// allocation alive, and its contents are no longer shared with the held
/// storage.
#[derive(Debug)]
pub struct ScratchImage {
    held: Option<HeldImage>,
    memory: BufferMemory,
    counters: BufferCounters,
}

impl ScratchImage {
    /// An empty image buffer named `name`.
    pub fn new(name: &'static str) -> Self {
        Self {
            held: None,
            memory: BufferMemory::Heap,
            counters: BufferCounters::new(name, BufferMemory::Heap),
        }
    }

    /// A `width` x `height` image in `format` over the held storage.
    ///
    /// The image starts at the first byte of the held storage, or, when
    /// `memory` is `Some(TensorMemory::Mem)` and `access` is not
    /// [`CpuAccess::None`], at its first 64-byte boundary. On Linux and
    /// in host memory it has the shape and row stride [`TensorDyn::image`]
    /// gives a new image of that size and format in the held storage's
    /// memory; on other platforms a DMA-backed image keeps the row pitch of
    /// a wider held surface. Any pixel layout is accepted. Contents are not
    /// cleared between calls.
    ///
    /// The held storage is reused when `width` and `height` are within the held
    /// width and height, the image at that row stride fits the held storage
    /// from the image's first byte, and `dtype`, `memory` and `access` are unchanged. Otherwise it is
    /// reallocated. With unchanged `dtype`, `memory` and `access` the new
    /// storage is at the larger of the held width and `width` and of the held
    /// height and `height`, in `format`, or in the held storage's format when
    /// `format` at that size holds fewer bytes than the held storage; the held
    /// byte size never decreases. Otherwise it is at `width` x `height` in
    /// `format`.
    ///
    /// # Errors
    ///
    /// [`Error::AllocationFailed`] or another allocation error when the
    /// storage cannot be allocated, or [`Error::InvalidArgument`] or the error
    /// of [`TensorDyn::image`] when `width` x `height` is not a valid size for
    /// `format`. The held storage
    /// and counters are then unchanged.
    pub fn view(
        &mut self,
        width: usize,
        height: usize,
        format: PixelFormat,
        dtype: DType,
        memory: Option<TensorMemory>,
        access: CpuAccess,
    ) -> Result<TensorDyn> {
        let same_kind = self
            .held
            .as_ref()
            .filter(|h| h.dtype == dtype && h.memory == memory && h.access == access);

        let (w, h, mut alloc_format) = match same_kind {
            Some(held)
                if width <= held.width
                    && height <= held.height
                    && fits(format, width, height, &held.storage) =>
            {
                let image = alias_image(&held.storage, width, height, format)?;
                self.counters.record_use();
                return Ok(image);
            }
            Some(held) => {
                let (w, h) = (held.width.max(width), held.height.max(height));
                let held_memory = held.storage.tensor.memory();
                let held_bytes = held.storage.usable_bytes();
                let shrinks = fresh_bytes(format, w, h, dtype, held_memory)
                    .is_some_and(|bytes| bytes < held_bytes)
                    && fresh_bytes(held.format, w, h, dtype, held_memory).is_some();
                (w, h, if shrinks { held.format } else { format })
            }
            None => (width, height, format),
        };

        let mut storage = raw_image(w, h, alloc_format, dtype, memory, access)?;
        if alloc_format != format && !fits(format, width, height, &storage) {
            storage = raw_image(w, h, format, dtype, memory, access)?;
            alloc_format = format;
        }
        let image = alias_image(&storage, width, height, format)?;
        self.counters
            .record_allocation(storage.tensor.capacity_bytes());
        self.memory = storage.tensor.memory().into();
        self.held = Some(HeldImage {
            storage,
            width: w,
            height: h,
            format: alloc_format,
            dtype,
            memory,
            access,
        });
        self.counters.record_use();
        Ok(image)
    }

    /// Frees the held storage. Counts are kept, and images already returned
    /// stay valid.
    pub fn release(&mut self) {
        self.held = None;
        self.counters.record_release();
    }

    /// A snapshot attributed to `backend`, with the memory of the held storage
    /// (the last held storage after a release).
    pub fn stats(&self, backend: &'static str) -> BufferStats {
        let mut stats = self.counters.stats(backend);
        stats.memory = self.memory;
        stats
    }
}

/// An unformatted `[1, n]` tensor and the byte offset at which
/// [`alias_image`] lays out images in it.
#[derive(Debug)]
struct Storage {
    tensor: TensorDyn,
    start: usize,
}

impl Storage {
    /// The bytes from `start` to the end of the tensor's allocation.
    fn usable_bytes(&self) -> usize {
        self.tensor.capacity_bytes().saturating_sub(self.start)
    }
}

/// Storage for a new `width` x `height` image in `format`.
///
/// For `Some(TensorMemory::Mem)` with CPU access the storage holds the bytes
/// of a new host image plus up to [`HOST_IMAGE_ALIGN`] - 1 more, and `start`
/// is the offset of its first [`HOST_IMAGE_ALIGN`]-byte boundary. Otherwise
/// it is a new image of that size reshaped to `[1, n]`, and `start` is 0.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `width` x `height` is not a valid size for
/// `format`, or the error of [`TensorDyn::image`], [`TensorDyn::reshape`] or
/// [`TensorDyn::map_bytes`].
fn raw_image(
    width: usize,
    height: usize,
    format: PixelFormat,
    dtype: DType,
    memory: Option<TensorMemory>,
    access: CpuAccess,
) -> Result<Storage> {
    if memory != Some(TensorMemory::Mem) || access == CpuAccess::None {
        let mut tensor = TensorDyn::image(width, height, format, dtype, memory, access)?;
        let elements = tensor.size() / dtype.size();
        tensor.reshape(&[1, elements])?;
        return Ok(Storage { tensor, start: 0 });
    }
    let elem = dtype.size();
    let elements = fresh_bytes(format, width, height, dtype, TensorMemory::Mem)
        .and_then(|bytes| (bytes / elem).checked_add((HOST_IMAGE_ALIGN - 1) / elem))
        .ok_or_else(|| {
            Error::InvalidArgument(format!(
                "invalid dimensions {width}x{height} for format {format:?}"
            ))
        })?;
    let mut tensor = TensorDyn::image(elements, 1, PixelFormat::Grey, dtype, memory, access)?;
    tensor.reshape(&[1, elements])?;
    let address = tensor.map_bytes(access)?.as_ptr() as usize;
    let start = address.wrapping_neg() % HOST_IMAGE_ALIGN;
    Ok(Storage { tensor, start })
}

/// A `width` x `height` image in `format` over `storage`'s tensor from byte
/// `start`, sharing it by reference count.
///
/// # Errors
///
/// [`Error::InsufficientCapacity`] when the image at the row stride of a new
/// image in the tensor's memory exceeds its bytes from `start` or overflows
/// `usize`, otherwise the error of [`TensorDyn::batch`] or
/// [`TensorDyn::configure_image`].
fn alias_image(
    storage: &Storage,
    width: usize,
    height: usize,
    format: PixelFormat,
) -> Result<TensorDyn> {
    let raw = &storage.tensor;
    let capacity = storage.usable_bytes();
    let needed =
        fresh_bytes(format, width, height, raw.dtype(), raw.memory()).unwrap_or(usize::MAX);
    if needed > capacity {
        return Err(Error::InsufficientCapacity { needed, capacity });
    }
    let mut image = raw.batch(0)?;
    image.configure_image(width, height, format)?;
    if storage.start > 0 {
        image.set_plane_offset(storage.start);
    }
    Ok(image)
}

/// The byte size of a new `width` x `height` image in `format` held in
/// `memory`: the row stride is [`PixelFormat::dma_row_stride`] for a DMA-BUF
/// and for a semi-planar layout, and the natural row otherwise. `None` when
/// the size is invalid for the format or overflows `usize`.
fn fresh_bytes(
    format: PixelFormat,
    width: usize,
    height: usize,
    dtype: DType,
    memory: TensorMemory,
) -> Option<usize> {
    let shape = format.allocation_shape(width, height)?;
    let elem = dtype.size();
    let (natural, rows) = match format.layout() {
        PixelLayout::Packed => (
            width.checked_mul(format.channels())?.checked_mul(elem)?,
            height,
        ),
        PixelLayout::Planar => (
            width.checked_mul(elem)?,
            format.channels().checked_mul(height)?,
        ),
        PixelLayout::SemiPlanar => (
            width.checked_next_multiple_of(2)?.checked_mul(elem)?,
            shape[0],
        ),
    };
    let stride = if memory == TensorMemory::DmaBuf || format.layout() == PixelLayout::SemiPlanar {
        format.dma_row_stride(width, elem).ok()?
    } else {
        natural
    };
    stride.checked_mul(rows)
}

/// Whether a new `width` x `height` image in `format` in the memory of
/// `storage`'s tensor fits its bytes from `start`.
fn fits(format: PixelFormat, width: usize, height: usize, storage: &Storage) -> bool {
    let raw = &storage.tensor;
    fresh_bytes(format, width, height, raw.dtype(), raw.memory())
        .is_some_and(|bytes| bytes <= storage.usable_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TensorMapTrait, TensorTrait};

    #[test]
    fn every_buffer_memory_has_its_c_code() {
        use edgefirst_tensor_abi::EfBufferMemory as C;
        for (m, code) in [
            (BufferMemory::Heap, 0u32),
            (BufferMemory::Shm, 1),
            (BufferMemory::DmaBuf, 2),
            (BufferMemory::GpuTexture, 3),
            (BufferMemory::DriverMapped, 4),
        ] {
            assert_eq!(C::from(m) as u32, code, "{m:?}");
        }
        assert_eq!(C::Other as u32, 255);
    }

    #[test]
    fn vec_counts_allocations_and_uses() {
        let mut v = ScratchVec::<u32>::new("scratch");
        v.get(100).unwrap();
        v.get(50).unwrap();
        v.get(200).unwrap();
        let s = v.stats("test");
        assert_eq!(s.allocations, 2);
        assert_eq!(s.uses, 3);
        assert_eq!(s.bytes, 200 * std::mem::size_of::<u32>());
        assert_eq!(s.memory, BufferMemory::Heap);
        assert_eq!((s.backend, s.name), ("test", "scratch"));
    }

    #[test]
    fn vec_allocation_sequence() {
        let mut v = ScratchVec::<u8>::new("scratch");
        v.get(100).unwrap();
        assert_eq!(v.stats("t").allocations, 1);
        v.get(50).unwrap();
        assert_eq!(v.stats("t").allocations, 1);
        v.get(200).unwrap();
        assert_eq!(v.stats("t").allocations, 2);
    }

    #[test]
    fn vec_get_returns_requested_length_and_keeps_contents() {
        let mut v = ScratchVec::<u8>::new("scratch");
        v.get(8).unwrap().fill(7);
        assert_eq!(v.get(4).unwrap(), &[7; 4]);
        let grown = v.get(12).unwrap();
        assert_eq!(grown.len(), 12);
        assert_eq!(&grown[..8], &[7; 8]);
        assert_eq!(&grown[8..], &[0; 4]);
    }

    #[test]
    fn vec_release_keeps_counts_and_reallocates() {
        let mut v = ScratchVec::<u8>::new("scratch");
        v.get(100).unwrap();
        v.release();
        let s = v.stats("t");
        assert_eq!((s.bytes, s.allocations, s.uses), (0, 1, 1));
        v.get(10).unwrap();
        let s = v.stats("t");
        assert_eq!((s.bytes, s.allocations, s.uses), (10, 2, 2));
    }

    #[test]
    fn vec_overflowing_length_fails_and_changes_nothing() {
        let mut v = ScratchVec::<u32>::new("scratch");
        v.get(10).unwrap().fill(3);
        let before = v.stats("t");
        assert!(matches!(
            v.get(usize::MAX),
            Err(Error::AllocationFailed { .. })
        ));
        assert_eq!(v.stats("t"), before);
        assert_eq!(v.get(10).unwrap(), &[3; 10]);
    }

    #[test]
    fn counters_track_release() {
        let mut c = BufferCounters::new("tex", BufferMemory::GpuTexture);
        c.record_allocation(64);
        c.record_use();
        c.record_release();
        let s = c.stats("gl");
        assert_eq!(
            (s.bytes, s.allocations, s.uses, s.memory),
            (0, 1, 1, BufferMemory::GpuTexture)
        );
    }

    #[test]
    fn memory_kinds_map_to_buffer_memory() {
        assert_eq!(BufferMemory::from(TensorMemory::Mem), BufferMemory::Heap);
        assert_eq!(BufferMemory::from(TensorMemory::Shm), BufferMemory::Shm);
        assert_eq!(
            BufferMemory::from(TensorMemory::DmaBuf),
            BufferMemory::DmaBuf
        );
        assert_eq!(
            BufferMemory::from(TensorMemory::Pbo),
            BufferMemory::GpuTexture
        );
    }

    const MEM: Option<TensorMemory> = Some(TensorMemory::Mem);

    fn view(
        s: &mut ScratchImage,
        w: usize,
        h: usize,
        format: PixelFormat,
        dtype: DType,
    ) -> TensorDyn {
        s.view(w, h, format, dtype, MEM, CpuAccess::ReadWrite)
            .unwrap()
    }

    #[test]
    fn image_grows_each_axis_to_the_maximum() {
        let mut s = ScratchImage::new("img");
        let v = view(&mut s, 640, 480, PixelFormat::Rgba, DType::U8);
        assert_eq!((v.width(), v.height()), (Some(640), Some(480)));
        assert_eq!(s.stats("t").allocations, 1);

        let v = view(&mut s, 320, 200, PixelFormat::Rgba, DType::U8);
        assert_eq!((v.width(), v.height()), (Some(320), Some(200)));
        assert_eq!(s.stats("t").allocations, 1);

        let v = view(&mut s, 600, 500, PixelFormat::Rgba, DType::U8);
        assert_eq!((v.width(), v.height()), (Some(600), Some(500)));
        let stats = s.stats("t");
        assert_eq!((stats.allocations, stats.uses), (2, 3));
        let held = s.held.as_ref().unwrap();
        assert_eq!((held.width, held.height), (640, 500));
        assert_eq!(stats.bytes, held.storage.tensor.capacity_bytes());
        assert_eq!(stats.memory, BufferMemory::Heap);
    }

    #[test]
    fn image_format_change_within_capacity_reuses_allocation() {
        let mut s = ScratchImage::new("img");
        view(&mut s, 640, 480, PixelFormat::Rgba, DType::U8);
        let v = view(&mut s, 640, 480, PixelFormat::Rgb, DType::U8);
        assert_eq!(v.format(), Some(PixelFormat::Rgb));
        assert_eq!(s.stats("t").allocations, 1);
        let v = view(&mut s, 640, 480, PixelFormat::Rgba, DType::U8);
        assert_eq!(v.format(), Some(PixelFormat::Rgba));
        assert_eq!(s.stats("t").allocations, 1);
    }

    #[test]
    fn image_format_change_beyond_capacity_reallocates() {
        let mut s = ScratchImage::new("img");
        view(&mut s, 64, 64, PixelFormat::Grey, DType::U8);
        view(&mut s, 64, 64, PixelFormat::Rgba, DType::U8);
        assert_eq!(s.stats("t").allocations, 2);
    }

    #[test]
    fn image_dtype_change_reallocates() {
        let mut s = ScratchImage::new("img");
        view(&mut s, 64, 64, PixelFormat::Rgba, DType::U8);
        let v = view(&mut s, 64, 64, PixelFormat::Rgba, DType::F32);
        assert_eq!(v.dtype(), DType::F32);
        assert_eq!(s.stats("t").allocations, 2);
    }

    #[test]
    fn image_memory_or_access_change_reallocates() {
        let mut s = ScratchImage::new("img");
        view(&mut s, 64, 64, PixelFormat::Rgba, DType::U8);
        s.view(64, 64, PixelFormat::Rgba, DType::U8, MEM, CpuAccess::Read)
            .unwrap();
        assert_eq!(s.stats("t").allocations, 2);
    }

    #[test]
    fn image_views_are_tight_and_share_the_held_storage() {
        let mut s = ScratchImage::new("img");
        view(&mut s, 640, 480, PixelFormat::Rgba, DType::U8);
        let v = view(&mut s, 320, 200, PixelFormat::Rgba, DType::U8);
        assert_eq!(v.effective_row_stride(), Some(320 * 4));
        assert!(!v.is_view());
        let held = &s.held.as_ref().unwrap().storage.tensor;
        assert_eq!(v.buffer_identity().id(), held.buffer_identity().id());
        assert_eq!(v.as_u8().unwrap().map().unwrap().len(), 320 * 200 * 4);
    }

    #[test]
    #[cfg(all(target_os = "linux", not(miri)))]
    fn image_in_a_new_memory_kind_reallocates_in_the_requested_format() {
        const NAME: &str = "image_in_a_new_memory_kind_reallocates_in_the_requested_format";
        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        let mut s = ScratchImage::new("img");
        let grey = s
            .view(
                64,
                1,
                PixelFormat::Grey,
                DType::U8,
                None,
                CpuAccess::ReadWrite,
            )
            .unwrap();
        if grey.memory() != TensorMemory::DmaBuf {
            crate::test_support::report_skip(&format!("{NAME} - automatic memory is not DMA-BUF"));
            return;
        }
        let held_bytes = s.held.as_ref().unwrap().storage.tensor.capacity_bytes();
        let rgb_dma = fresh_bytes(PixelFormat::Rgb, 64, 2, DType::U8, TensorMemory::DmaBuf);
        assert!(rgb_dma.unwrap() < held_bytes);

        let _refused = crate::dma::RefuseHeaps::new();
        let rgb = s
            .view(
                64,
                2,
                PixelFormat::Rgb,
                DType::U8,
                None,
                CpuAccess::ReadWrite,
            )
            .unwrap();
        assert_eq!(rgb.memory(), TensorMemory::Mem);
        assert_eq!(rgb.shape(), &[2, 64, 3]);
        assert_eq!(rgb.effective_row_stride(), Some(192));
        assert_eq!(s.stats("t").allocations, 2);
        let held = s.held.as_ref().unwrap();
        assert_eq!(held.format, PixelFormat::Rgb);
        assert_eq!(held.storage.tensor.capacity_bytes(), 384);
    }

    #[test]
    fn image_contents_persist_across_views() {
        let mut s = ScratchImage::new("img");
        let first = view(&mut s, 64, 64, PixelFormat::Rgb, DType::U8);
        first.as_u8().unwrap().map().unwrap().as_mut_slice()[..8].fill(9);
        let second = view(&mut s, 32, 32, PixelFormat::Rgba, DType::U8);
        assert_eq!(&second.as_u8().unwrap().map().unwrap()[..8], &[9; 8]);
    }

    #[test]
    fn image_planar_format_reuses_capacity() {
        let mut s = ScratchImage::new("img");
        view(&mut s, 64, 64, PixelFormat::Rgba, DType::U8);
        let v = view(&mut s, 64, 64, PixelFormat::PlanarRgb, DType::U8);
        assert_eq!(v.format(), Some(PixelFormat::PlanarRgb));
        assert_eq!(v.shape(), &[3, 64, 64]);
        assert_eq!(v.effective_row_stride(), Some(64));
        assert_eq!(s.stats("t").allocations, 1);
    }

    #[test]
    fn image_nv12_matches_a_new_image_layout() {
        let mut s = ScratchImage::new("img");
        view(&mut s, 640, 480, PixelFormat::Rgba, DType::U8);
        let v = view(&mut s, 322, 240, PixelFormat::Nv12, DType::U8);
        let fresh = TensorDyn::image(
            322,
            240,
            PixelFormat::Nv12,
            DType::U8,
            MEM,
            CpuAccess::ReadWrite,
        )
        .unwrap();
        assert_eq!(v.format(), Some(PixelFormat::Nv12));
        assert_eq!((v.width(), v.height()), (Some(322), Some(240)));
        assert_eq!(v.shape(), fresh.shape());
        assert_eq!(v.effective_row_stride(), fresh.effective_row_stride());
        assert_eq!(s.stats("t").allocations, 1);
    }

    #[test]
    fn image_nv12_grows_each_axis_to_the_maximum() {
        let mut s = ScratchImage::new("img");
        view(&mut s, 640, 480, PixelFormat::Nv12, DType::U8);
        view(&mut s, 320, 240, PixelFormat::Nv12, DType::U8);
        assert_eq!(s.stats("t").allocations, 1);
        let v = view(&mut s, 320, 720, PixelFormat::Nv12, DType::U8);
        assert_eq!((v.width(), v.height()), (Some(320), Some(720)));
        assert_eq!(s.stats("t").allocations, 2);
        let held = s.held.as_ref().unwrap();
        assert_eq!((held.width, held.height), (640, 720));
    }

    #[test]
    fn image_invalid_size_fails_without_changes() {
        let mut s = ScratchImage::new("img");
        view(&mut s, 64, 64, PixelFormat::Rgba, DType::U8);
        let before = s.stats("t");
        assert!(s
            .view(
                usize::MAX,
                64,
                PixelFormat::Rgba,
                DType::U8,
                MEM,
                CpuAccess::ReadWrite,
            )
            .is_err());
        assert_eq!(s.stats("t"), before);
        let held = s.held.as_ref().unwrap();
        assert_eq!((held.width, held.height), (64, 64));
    }

    #[test]
    fn alias_refuses_a_layout_beyond_capacity() {
        let mut raw = TensorDyn::image(
            16,
            16,
            PixelFormat::Grey,
            DType::U8,
            MEM,
            CpuAccess::ReadWrite,
        )
        .unwrap();
        raw.reshape(&[1, 256]).unwrap();
        let raw = Storage {
            tensor: raw,
            start: 0,
        };
        assert!(matches!(
            alias_image(&raw, 16, 16, PixelFormat::Rgb),
            Err(Error::InsufficientCapacity {
                needed: 768,
                capacity: 256
            })
        ));
        assert!(matches!(
            alias_image(&raw, usize::MAX, 2, PixelFormat::Rgb),
            Err(Error::InsufficientCapacity { .. })
        ));
        let image = alias_image(&raw, 8, 8, PixelFormat::Rgba).unwrap();
        assert_eq!(image.shape(), &[8, 8, 4]);
        assert_eq!(raw.tensor.shape(), &[1, 256]);
        let shifted = Storage {
            tensor: raw.tensor,
            start: 64,
        };
        assert!(matches!(
            alias_image(&shifted, 8, 8, PixelFormat::Rgba),
            Err(Error::InsufficientCapacity {
                needed: 256,
                capacity: 192
            })
        ));
        let image = alias_image(&shifted, 8, 6, PixelFormat::Rgba).unwrap();
        assert_eq!(image.plane_offset(), Some(64));
        assert_eq!(image.as_u8().unwrap().map().unwrap().len(), 192);
    }

    /// The address of the first byte of `image`.
    fn address(image: &TensorDyn) -> usize {
        image.map_bytes(CpuAccess::Read).unwrap().as_ptr() as usize
    }

    #[test]
    fn host_image_views_start_on_a_cache_line() {
        let mut s = ScratchImage::new("img");
        let first = view(&mut s, 1920, 1080, PixelFormat::Rgba, DType::U8);
        assert_eq!(address(&first) % HOST_IMAGE_ALIGN, 0);
        assert_eq!(first.as_u8().unwrap().map().unwrap().len(), 1920 * 1080 * 4);
        let reused = view(&mut s, 601, 399, PixelFormat::Rgb, DType::U8);
        assert_eq!(address(&reused), address(&first));
        assert_eq!(s.stats("t").allocations, 1);
        for dtype in [DType::U16, DType::F32, DType::F64] {
            let mut s = ScratchImage::new("img");
            for (w, h) in [(1, 1), (641, 3), (3, 2)] {
                let v = view(&mut s, w, h, PixelFormat::Rgb, dtype);
                assert_eq!(address(&v) % HOST_IMAGE_ALIGN, 0, "{dtype:?} {w}x{h}");
                assert_eq!(
                    v.map_bytes(CpuAccess::Read).unwrap().len(),
                    w * h * 3 * dtype.size()
                );
            }
        }
    }

    #[test]
    fn images_without_host_access_start_at_the_held_storage() {
        let mut s = ScratchImage::new("img");
        let v = s
            .view(64, 64, PixelFormat::Rgba, DType::U8, MEM, CpuAccess::None)
            .unwrap();
        assert_eq!(v.plane_offset().unwrap_or(0), 0);
        assert_eq!(
            s.held.as_ref().unwrap().storage.tensor.capacity_bytes(),
            64 * 64 * 4
        );
    }

    #[test]
    fn image_release_keeps_counts_and_outstanding_views() {
        let mut s = ScratchImage::new("img");
        let v = view(&mut s, 64, 64, PixelFormat::Rgba, DType::U8);
        s.release();
        let stats = s.stats("t");
        assert_eq!((stats.bytes, stats.allocations, stats.uses), (0, 1, 1));
        assert_eq!(v.as_u8().unwrap().map().unwrap().len(), 64 * 64 * 4);
        view(&mut s, 64, 64, PixelFormat::Rgba, DType::U8);
        assert_eq!(s.stats("t").allocations, 2);
    }

    #[test]
    fn image_regrow_never_holds_fewer_bytes() {
        let mut s = ScratchImage::new("img");
        let mut bytes = 0;
        let mut warm = None;
        for round in 0..4 {
            for (w, format) in [
                (1920, PixelFormat::Rgba),
                (1922, PixelFormat::Nv12),
                (1920, PixelFormat::Rgba),
            ] {
                view(&mut s, w, 1080, format, DType::U8);
                let held = s.stats("t").bytes;
                assert!(held >= bytes, "{format:?} {w}x1080: {held} < {bytes} bytes");
                bytes = held;
            }
            let allocations = s.stats("t").allocations;
            match warm {
                None => warm = Some(allocations),
                Some(n) => assert_eq!(allocations, n, "round {round} allocated"),
            }
        }
        assert_eq!(warm, Some(2));
    }

    /// Each view over the held storage of `s` has the row stride and shape of
    /// a fresh image of the same size, format and memory.
    fn assert_fresh_strides(
        s: &mut ScratchImage,
        memory: Option<TensorMemory>,
        requests: &[(usize, usize, PixelFormat)],
    ) {
        for (i, &(w, h, format)) in requests.iter().enumerate() {
            let v = s
                .view(w, h, format, DType::U8, memory, CpuAccess::ReadWrite)
                .unwrap();
            let fresh =
                TensorDyn::image(w, h, format, DType::U8, memory, CpuAccess::ReadWrite).unwrap();
            assert_eq!(
                v.effective_row_stride(),
                fresh.effective_row_stride(),
                "request {i}: {format:?} {w}x{h}"
            );
            assert_eq!(v.shape(), fresh.shape(), "request {i}: {format:?} {w}x{h}");
        }
    }

    #[test]
    fn a_reused_semi_planar_view_has_the_fresh_row_stride() {
        let mut s = ScratchImage::new("img");
        assert_fresh_strides(
            &mut s,
            MEM,
            &[
                (100, 100, PixelFormat::Grey),
                (66, 60, PixelFormat::Nv12),
                (100, 100, PixelFormat::Grey),
                (66, 60, PixelFormat::Nv12),
            ],
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_reused_dma_view_has_the_fresh_row_stride() {
        if !crate::test_support::dma_or_skip("a_reused_dma_view_has_the_fresh_row_stride") {
            return;
        }
        let mut s = ScratchImage::new("img");
        assert_fresh_strides(
            &mut s,
            Some(TensorMemory::DmaBuf),
            &[
                (100, 100, PixelFormat::Grey),
                (65, 60, PixelFormat::Rgb),
                (100, 100, PixelFormat::Grey),
                (66, 60, PixelFormat::Nv12),
                (65, 60, PixelFormat::Rgb),
            ],
        );
        assert_eq!(s.stats("t").memory, BufferMemory::DmaBuf);
    }

    #[test]
    fn image_view_survives_growth() {
        let mut s = ScratchImage::new("img");
        let first = view(&mut s, 64, 64, PixelFormat::Rgba, DType::U8);
        view(&mut s, 128, 128, PixelFormat::Rgba, DType::U8);
        assert_eq!(first.as_u8().unwrap().map().unwrap().len(), 64 * 64 * 4);
    }
}
