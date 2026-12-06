use std::sync::{Mutex, MutexGuard};

static CALL_LOCK: Mutex<()> = Mutex::new(());

/// Serializes entry into a multithreaded system OpenBLAS library.
///
/// qc.rs already submits independent dense operations from Rayon workers.
/// Allowing each of those calls to start an OpenBLAS OpenMP team concurrently
/// corrupts results with the Homebrew OpenMP build and oversubscribes other
/// hosts. One library call is therefore active at a time; OpenBLAS still uses
/// its configured threads within that call. This is synchronization inside
/// the selected backend, never a fallback to a different implementation.
pub(crate) fn call_guard() -> MutexGuard<'static, ()> {
    CALL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
