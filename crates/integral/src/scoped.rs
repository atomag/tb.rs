//! Scoped task fan-out with a single-threaded fallback.
//!
//! `std::thread::scope` is used across the integral kernels to split work into
//! disjoint row/column ranges. On `wasm32-unknown-unknown` there are no OS
//! threads: `Scope::spawn` unwraps a failed `Builder::spawn` and panics, which
//! (under `panic = "abort"`) surfaces as a bare `unreachable` trap on the very
//! first ERI build, taking down every DFT SCF in the browser.
//!
//! This module mirrors the `scope` / `spawn` / `join` surface so call sites read
//! identically on both targets. Natively it IS `std::thread::scope`. On wasm the
//! tasks run serially, in spawn order, on the calling thread.
//!
//! Serial execution is sound for these call sites because each spawned task
//! either owns a disjoint slice of the output or pulls from a shared work queue
//! — running one worker to completion simply drains that queue. The `Send`
//! bounds are kept identical to std's so a call site that compiles for one
//! target compiles for the other.

#[cfg(not(target_arch = "wasm32"))]
pub use std::thread::scope;

#[cfg(target_arch = "wasm32")]
pub use serial::scope;

#[cfg(target_arch = "wasm32")]
mod serial {
    use core::marker::PhantomData;

    /// Runs `f` with a scope whose tasks execute serially on this thread.
    pub fn scope<'env, F, T>(f: F) -> T
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> T,
    {
        let scope = Scope {
            _scope: PhantomData,
            _env: PhantomData,
        };
        f(&scope)
    }

    pub struct Scope<'scope, 'env: 'scope> {
        _scope: PhantomData<&'scope mut &'scope ()>,
        _env: PhantomData<&'env mut &'env ()>,
    }

    impl<'scope, 'env> Scope<'scope, 'env> {
        /// Runs `f` immediately and hands back its value as a joinable handle.
        ///
        /// Eager execution is what makes this equivalent to the threaded path:
        /// by the time the scope closure inspects any handle, every task it
        /// spawned has already finished, exactly as `join` would have ensured.
        pub fn spawn<F, T>(&'scope self, f: F) -> ScopedJoinHandle<'scope, T>
        where
            F: FnOnce() -> T + Send + 'scope,
            T: Send + 'scope,
        {
            ScopedJoinHandle {
                value: f(),
                _scope: PhantomData,
            }
        }
    }

    pub struct ScopedJoinHandle<'scope, T> {
        value: T,
        _scope: PhantomData<&'scope ()>,
    }

    impl<'scope, T> ScopedJoinHandle<'scope, T> {
        /// Always `Ok`: a serial task that panicked would have unwound through
        /// `spawn` itself rather than being captured here.
        pub fn join(self) -> std::thread::Result<T> {
            Ok(self.value)
        }

        pub fn is_finished(&self) -> bool {
            true
        }
    }
}
