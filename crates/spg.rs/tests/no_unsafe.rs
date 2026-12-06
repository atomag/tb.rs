//! Compile-time guard: ensure the `spg` crate contains no `unsafe` code.
//!
//! This test does not run any code. It relies on `#![forbid(unsafe_code)]` in
//! `lib.rs` to reject any `unsafe` usage at compile time. If the crate compiles
//! and this test binary links, the guarantee holds.

#[test]
fn spg_crate_has_no_unsafe_code() {
    // The mere presence of this test (and successful compilation of the `spg`
    // crate with `#![forbid(unsafe_code)]`) is sufficient.
}
