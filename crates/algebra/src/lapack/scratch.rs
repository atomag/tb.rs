//! Scoped allocation for LAPACK work arrays. Blocks survive between calls;
//! ordinary allocator-backed Vecs own initialization and element destruction.
//! A frame exclusively borrows the pool, so live allocations cannot escape a
//! reset. Numerical kernels receive slices, never the allocator or its metadata.
use std::alloc::{AllocError, Allocator, Global, Layout};
use std::cell::RefCell;
use std::ptr::NonNull;

#[derive(Default)]
pub(crate) struct ScratchPool {
    blocks: Vec<Block>,
}

impl ScratchPool {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn frame(&mut self) -> ScratchFrame<'_> {
        ScratchFrame {
            blocks: RefCell::new(&mut self.blocks),
        }
    }
}

pub(crate) struct ScratchFrame<'a> {
    blocks: RefCell<&'a mut Vec<Block>>,
}

impl ScratchFrame<'_> {
    #[inline]
    pub(crate) fn zeros<T: Default + Clone>(&self, len: usize) -> Vec<T, &Self> {
        let mut values = Vec::with_capacity_in(len, self);
        values.resize(len, T::default());
        values
    }
}

impl Drop for ScratchFrame<'_> {
    fn drop(&mut self) {
        // All borrowed Vecs have expired, including deliberately forgotten
        // owners. Forgetting a Vec may leak its elements, as with std::Vec.
        for block in self.blocks.get_mut().iter_mut() {
            block.live = false;
        }
    }
}

struct Block {
    ptr: NonNull<u8>,
    layout: Layout,
    live: bool,
}

// SAFETY: Block uniquely owns a Global allocation. Its pointer is private and
// can be exposed only by an exclusively borrowed, !Sync ScratchFrame. Moving
// the metadata never moves the allocation; shared Block access never touches it.
unsafe impl Send for Block {}
unsafe impl Sync for Block {}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: this is the original Global pointer and allocation layout.
        unsafe { Global.deallocate(self.ptr, self.layout) };
    }
}

// SAFETY: each live allocation has its own block. Allocations retain their
// original layout and stable address until deallocation or frame expiration.
// &self cannot reset the frame. Allocation methods use fallible metadata growth
// and borrowing, and contain no potentially panicking user callbacks.
unsafe impl Allocator for ScratchFrame<'_> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            let ptr = NonNull::new(std::ptr::without_provenance_mut::<u8>(layout.align()))
                .ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(ptr, 0));
        }
        let mut blocks = self.blocks.try_borrow_mut().map_err(|_| AllocError)?;
        let best = blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                !b.live && b.layout.size() >= layout.size() && b.layout.align() >= layout.align()
            })
            .min_by_key(|(_, b)| b.layout.size())
            .map(|(index, _)| index);
        if let Some(index) = best {
            let block = &mut blocks[index];
            block.live = true;
            return Ok(NonNull::slice_from_raw_parts(
                block.ptr,
                block.layout.size(),
            ));
        }
        let vacant = blocks.iter().position(|b| !b.live);
        if vacant.is_none() {
            blocks.try_reserve(1).map_err(|_| AllocError)?;
        }
        let memory = Global.allocate(layout)?;
        let block = Block {
            ptr: memory.cast(),
            layout,
            live: true,
        };
        // Replace an idle undersized block instead of retaining every historic
        // matrix size. The number of cached blocks follows peak concurrency.
        if let Some(index) = vacant {
            blocks[index] = block;
        } else {
            blocks.push(block);
        }
        Ok(NonNull::slice_from_raw_parts(memory.cast(), layout.size()))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        // A reentrant deallocation may defer reclamation until frame drop.
        // Keeping a block live is safe and never invalidates another owner.
        if let Ok(mut blocks) = self.blocks.try_borrow_mut() {
            if let Some(block) = blocks.iter_mut().find(|b| b.ptr == ptr) {
                block.live = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lapack::tests::count_allocations;
    use std::cell::Cell;

    /// Frames hand out zeroed, aligned vectors; warm frames reuse blocks
    /// without allocating; non-LIFO drops, growth, zero-size types and
    /// element destructors behave as for ordinary vectors.
    #[test]
    fn frames_reuse_zeroed_aligned_blocks() {
        {
            let mut pool = ScratchPool::new();
            for repeat in 0..4 {
                let (count, ()) = count_allocations(|| {
                    let frame = pool.frame();
                    let mut real = frame.zeros::<f64>(4096);
                    let index = frame.zeros::<usize>(128);
                    assert!(real.iter().all(|&x| x == 0.0));
                    assert!(index.iter().all(|&x| x == 0));
                    real.fill(f64::NAN);
                });
                if repeat > 0 {
                    assert_eq!(count, 0);
                }
            }
            assert_eq!(pool.blocks.len(), 2);
        }
        {
            let mut pool = ScratchPool::new();
            let frame = pool.frame();
            let mut first = frame.zeros::<u64>(16);
            first.fill(77);
            let middle = frame.zeros::<u64>(32);
            let pointer = middle.as_ptr();
            let last = frame.zeros::<u64>(64);
            drop(middle);
            let replacement = frame.zeros::<u64>(32);
            assert_eq!(replacement.as_ptr(), pointer);
            first.resize(1024, 99);
            assert_eq!(&first[..16], &[77; 16]);
            assert!(first[16..].iter().all(|&x| x == 99));
            assert!(last.iter().chain(replacement.iter()).all(|&x| x == 0));
            first.shrink_to_fit();
            assert_eq!(first[0], 77);
        }
        {
            #[repr(align(256))]
            #[derive(Clone, Default)]
            struct Aligned(u64);
            struct CountDrop<'a>(&'a Cell<usize>);
            impl Drop for CountDrop<'_> {
                fn drop(&mut self) {
                    self.0.set(self.0.get() + 1);
                }
            }
            let drops = Cell::new(0);
            let mut pool = ScratchPool::new();
            {
                let frame = pool.frame();
                let values = frame.zeros::<Aligned>(3);
                assert_eq!(values.as_ptr() as usize % 256, 0);
                assert!(values.iter().all(|x| x.0 == 0));
                let units = frame.zeros::<()>(1000);
                assert_eq!(units.len(), 1000);
                let empty = frame.zeros::<u64>(0);
                assert!(empty.is_empty());
                let mut owned = Vec::new_in(&frame);
                owned.push(CountDrop(&drops));
                owned.push(CountDrop(&drops));
            }
            assert_eq!(drops.get(), 2);
        }
    }

    /// Raw allocator growth, shrink and zeroing, plus recovery of frame
    /// capacity after an unwind or a forgotten vector.
    #[test]
    fn raw_allocation_and_unwind_recovery() {
        {
            let mut pool = ScratchPool::new();
            let frame = pool.frame();
            let empty = Layout::from_size_align(0, 256).unwrap();
            let zero = frame.allocate(empty).unwrap();
            assert_eq!(zero.len(), 0);
            assert_eq!(zero.cast::<u8>().as_ptr().addr() % 256, 0);
            // SAFETY: ZERO is this frame's live zero-size allocation.
            unsafe { frame.deallocate(zero.cast(), empty) };

            let old = Layout::from_size_align(32, 8).unwrap();
            let large = Layout::from_size_align(128, 8).unwrap();
            let small = Layout::from_size_align(16, 8).unwrap();
            let allocation = frame.allocate(old).unwrap();
            let ptr = allocation.cast::<u8>();
            // SAFETY: the client initializes its entire requested live allocation.
            unsafe { ptr.as_ptr().write_bytes(0xa5, old.size()) };
            {
                // Force a recoverable metadata-borrow failure, without allocating
                // an enormous block or relying on operating-system OOM behavior.
                let _borrow = frame.blocks.borrow_mut();
                // SAFETY: PTR remains live, OLD fits it, and LARGE grows it.
                assert!(unsafe { frame.grow(ptr, old, large) }.is_err());
            }
            // SAFETY: failed growth must leave all original bytes live and intact.
            assert!(
                unsafe { std::slice::from_raw_parts(ptr.as_ptr(), old.size()) }
                    .iter()
                    .all(|&value| value == 0xa5)
            );
            // SAFETY: successful growth invalidates PTR and returns the new owner.
            let grown = unsafe { frame.grow_zeroed(ptr, old, large) }.unwrap();
            let bytes = unsafe { std::slice::from_raw_parts(grown.cast::<u8>().as_ptr(), grown.len()) };
            assert!(bytes[..old.size()].iter().all(|&value| value == 0xa5));
            assert!(bytes[old.size()..].iter().all(|&value| value == 0));
            // SAFETY: LARGE fits GROWN and SMALL is a smaller layout.
            let shrunk = unsafe { frame.shrink(grown.cast(), large, small) }.unwrap();
            let bytes =
                unsafe { std::slice::from_raw_parts(shrunk.cast::<u8>().as_ptr(), small.size()) };
            assert!(bytes.iter().all(|&value| value == 0xa5));
            unsafe { frame.deallocate(shrunk.cast(), small) };

            let cleared = frame.allocate_zeroed(small).unwrap();
            // The entire returned block must be zero, including excess capacity.
            let bytes =
                unsafe { std::slice::from_raw_parts(cleared.cast::<u8>().as_ptr(), cleared.len()) };
            assert!(bytes.iter().all(|&value| value == 0));
            unsafe { frame.deallocate(cleared.cast(), small) };
        }
        {
            let mut pool = ScratchPool::new();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let frame = pool.frame();
                std::mem::forget(frame.zeros::<f64>(64));
                panic!("test frame recovery");
            }));
            assert!(result.is_err());
            let (count, ()) = count_allocations(|| {
                let frame = pool.frame();
                assert_eq!(frame.zeros::<f64>(64).len(), 64);
            });
            assert_eq!(count, 0);
            assert!(pool.blocks.iter().all(|b| !b.live));
        }
    }
}
