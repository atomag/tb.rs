//! Method-neutral SCF numerical algorithms and their unit tests.
//!
//! Theory-specific preparation, accepted-state ownership and device orchestration
//! remain in the `tb` integration layer. No theory crate is a dependency here.
#[cfg(feature = "runtime-diagnostics")]
macro_rules! eprintln {
    ($($arg:tt)*) => { tb_core::diagnostics::emit(format_args!($($arg)*)) };
}
#[cfg(not(feature = "runtime-diagnostics"))]
macro_rules! eprintln {
    ($($arg:tt)*) => {};
}
pub mod convergence;
pub mod diis;
pub mod mixer;
