//! Shared-memory WebAssembly futex operations. Calls must originate in a worker.
use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32, memory_size};
use core::sync::atomic::AtomicU32;

#[inline]
pub fn wait(atomic: &AtomicU32, expected: u32) {
    // SAFETY: the reference guarantees a live, naturally aligned 32-bit atomic.
    // A negative timeout implements the crate's indefinite wait contract.
    unsafe {
        memory_atomic_wait32(atomic.as_ptr().cast::<i32>(), expected as i32, -1);
    }
}

#[inline]
fn notify(atomic: *const AtomicU32, count: u32) {
    let address = atomic as usize;
    // The public wake API permits null and dangling pointers. Unlike native
    // futex syscalls, WASM traps on misaligned/out-of-memory addresses. Notify
    // never reads the pointed-to value, so allocated-object liveness is irrelevant.
    // Use u64 so a full 4 GiB wasm32 memory does not wrap to zero.
    let memory_bytes = (memory_size::<0>() as u64) * 65_536;
    if atomic.is_null() || address % 4 != 0 || (address as u64) + 4 > memory_bytes {
        return;
    }
    // SAFETY: the address is aligned and within linear memory. Notify accesses
    // the wait queue, without dereferencing or requiring a live Rust allocation.
    unsafe {
        memory_atomic_notify(atomic.cast_mut().cast::<i32>(), count);
    }
}

#[inline]
pub fn wake_one(atomic: *const AtomicU32) {
    notify(atomic, 1);
}

#[inline]
pub fn wake_all(atomic: *const AtomicU32) {
    notify(atomic, u32::MAX);
}
