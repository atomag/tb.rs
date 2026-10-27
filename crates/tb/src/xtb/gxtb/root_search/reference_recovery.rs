//! Explicit acquisition of an initial reference, separate from local continuation.
//!
//! A DIIS fixed point need not attract the iteration. A full-functional orbital
//! trust region can follow negative curvature while preserving C^T S C and the
//! integer spin populations. The independent ordinary-SCF certificate remains
//! the only admission gate. See Helmich-Paris, arXiv:2012.08306, and the existing
//! Steihaug implementation in orbital_polish.rs.
use super::*;

impl GxtbCpuRootSearch {
    /// Qualify an initial reference using a bounded DIIS/orbital/DIIS protocol.
    ///
    /// With recovery enabled, a new primary receives at most 32 warm-up cycles.
    /// An unresolved finite determinant receives up to 96 full-response Hessian
    /// products, 24 per trust-region step, and 24 outer steps. Physical Fock work
    /// is reported separately from SCF cycles. `additional_cycles` bounds the
    /// final ordinary SCF and its eight-cycle independent restart reserve.
    /// Its value also bounds the Hessian products above that reserve.
    ///
    /// A checkpoint is only a candidate seed. The retained root changes only
    /// after the unchanged energy, Fock, particle, projector and restart gates.
    /// This method never changes the Hamiltonian, spin population or temperature.
    /// Already qualified references are returned without work. Continuation
    /// calls `qualify_with_polish` and never invokes this basin-search protocol.
    pub fn qualify_reference_with_recovery(
        &mut self,
        additional_cycles: usize,
    ) -> Result<Option<CpuOrbitalRecoveryTrial>> {
        if self.certificate.is_some() {
            return Ok(None);
        }
        if self.continuation.is_some() {
            return Err(Error::InvalidInput(
                "reference recovery cannot replace a continued electronic branch".into(),
            ));
        }
        if !self.primary_attempted && additional_cycles > CPU_ROOT_RESTART_CYCLES {
            let mut warm = self.options.clone();
            warm.max_iterations = warm.max_iterations.min(32);
            // Retain any numerical failure for the explicitly allocated cold
            // fallback; structural/input errors remain unrecoverable.
            if let Err(error) = self.run_primary(&warm) {
                if !self.primary_failure.as_ref().is_some_and(|(recoverable, _)| *recoverable) {
                    return Err(error);
                }
            }
        }
        let original = match self.qualify_current() {
            Ok(_) => return Ok(None),
            Err(error) => error,
        };
        if additional_cycles <= CPU_ROOT_RESTART_CYCLES {
            return Err(original);
        }
        let finite = self.result.as_ref().is_some_and(|e|
            [e.total, e.electronic, e.pre_scf].iter().all(|v| v.is_finite()));
        let mut recovery = if finite {
            self.try_orbital_newton_candidate(CpuOrbitalRecoveryOptions {
                max_hessian_products: (additional_cycles - CPU_ROOT_RESTART_CYCLES).min(96),
                max_products_per_step: 24,
                ..Default::default()
            }, additional_cycles)?
        } else {
            CpuOrbitalRecoveryTrial {
                selection: Some(self.recover_if_needed(additional_cycles)?),
                reason: Some("cold recovery after a failed numerical primary".into()),
                ..Default::default()
            }
        };
        if recovery.selection.is_none() {
            if let Some(seed) = recovery.checkpoint.take() {
                // Budget exhaustion preserves a valid Slater determinant. An
                // ordinary SCF can complete it much more cheaply than forcing
                // every soft response direction through Newton to 1e-10.
                recovery.selection = Some(self.try_candidate(
                    CpuRootSeed::Restart(seed), None, additional_cycles,
                )?);
            }
        }
        if self.certificate.is_none() {
            return Err(Error::Numerical(format!(
                "initial reference recovery failed: {original}; primary={:?}; recovery={recovery:?}",
                self.primary_failure_reason(),
            )));
        }
        Ok(Some(recovery))
    }
}
