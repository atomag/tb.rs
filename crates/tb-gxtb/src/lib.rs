//! g-xTB numerical theory and canonical data, independent of SCF and WebGPU.
//!
//! Prepared sessions, reference replay, and resident-response adapters live in `tb`.
//! Source and binary conventions remain attached to the numerical implementations.
#![allow(clippy::excessive_precision)]
pub mod coordination;
pub mod data;
pub mod qvszp;
pub mod repulsion;
