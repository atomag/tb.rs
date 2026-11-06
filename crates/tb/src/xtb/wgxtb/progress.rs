//! Progress from solver checkpoints and completed nuclear derivative work.

use std::sync::Arc;

/// Progress from a wgxtb solver or nuclear derivative stage.
#[derive(Debug, Clone, Copy)]
pub struct WgxtbProgress {
    /// Solver phase or nuclear derivative stage.
    pub stage: &'static str,
    /// Accepted iteration, correlation fragment index, or completed derivative count.
    pub iteration: usize,
    /// Iteration limit, fragment count, or derivative count.
    pub total: usize,
    /// Variational energy in Hartree, when the solver already has a host value.
    pub energy_hartree: Option<f64>,
    /// Orbital gradient norm, when the solver already has a host value.
    pub gradient_norm: Option<f64>,
}

/// Optional progress observer. It does not request additional device readbacks.
#[derive(Clone)]
pub struct WgxtbProgressCallback(Arc<dyn Fn(WgxtbProgress) + Send + Sync>);

impl WgxtbProgressCallback {
    /// Create an observer for the current calculation.
    pub fn new(callback: impl Fn(WgxtbProgress) + Send + Sync + 'static) -> Self {
        Self(Arc::new(callback))
    }

    pub(crate) fn emit(&self, progress: WgxtbProgress) { (self.0)(progress); }

    pub(crate) fn stage(&self, stage: &'static str, iteration: usize, total: usize) {
        self.emit(WgxtbProgress { stage, iteration, total, energy_hartree: None, gradient_norm: None });
    }
}
