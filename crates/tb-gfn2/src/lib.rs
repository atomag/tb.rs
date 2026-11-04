//! GFN2-xTB numerical specification, canonical tables, and their regression tests.
//!
//! Prepared calculations and method-to-SCF adapters remain in `tb::xtb::gfn2`.
//! This implementation crate has no dependency on g-xTB, revgxtb, or WebGPU.
#![allow(clippy::excessive_precision)]
pub mod parameters;
pub mod ncoord;
