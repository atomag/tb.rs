//! Wgxtb numerical kernels independent of sessions, native anchors, and devices.
//!
//! The public `tb` crate retains prepared geometry and CPU/GPU orchestration.
//! Correlation policies and matrix conventions are preserved by the integration layer.
#![allow(clippy::excessive_precision)]
pub mod cc_gradient;
pub mod ccsd;
pub mod wb97mv_xc;
#[cfg(any(test, feature = "test-instrumentation"))]
#[doc(hidden)]
pub mod execution_audit;
