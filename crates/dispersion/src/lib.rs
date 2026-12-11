// SPDX-License-Identifier: LGPL-3.0-or-later
#![allow(clippy::excessive_precision)]
#![cfg_attr(feature = "webgpu", recursion_limit = "256")]
//! Unified London dispersion library: DFT-D3, DFT-D4, D4S, revD4, and EEQ2019
//! on CPU and WebGPU, with a single authoritative XC functional parameter registry.

pub mod d3;
pub mod d4;
pub mod params;
#[cfg(feature = "webgpu")]
pub mod webgpu;

pub use d4::charges as eeq;
pub use d4::shaders;
pub use mctc::env::Real;
pub use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
pub use nalgebra::{Point3, Vector3};
