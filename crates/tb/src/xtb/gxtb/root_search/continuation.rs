//! Local Born-Oppenheimer branch ownership, distinct from root competition.
//!
//! At a stationary SCF root, nuclear derivatives differentiate that root's
//! energy functional. Selecting a different root at each finite-difference
//! point differentiates a lower envelope that can have crossings or cusps.
//! Continuation preserves the initial-state hypothesis; occupations still obey
//! the ordinary Aufbau SCF. No level shifts, smearing, or excited occupations
//! are introduced. Independent qualification is required at every geometry.
use super::*;
use nalgebra::DMatrix;
use crate::xtb::GradientResult;

/// Conservative local density-distance guard; a rejected step must be reduced.
/// This dimensionless Frobenius distance is a branch-continuity guard, separate
/// from SCF accuracy and from proof of orbital stability or a global minimum.
pub const CPU_ROOT_CONTINUATION_DISTANCE_LIMIT: f64 = 0.5;

/// Evidence that a new qualified solution remained close to its reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuRootContinuation {
    /// Largest spin-density distance in the continuous Cholesky AO gauge.
    pub density_distance: f64,
    /// Requested maximum distance, dimensionless.
    pub distance_limit: f64,
    /// Reference total energy in Hartree, at the reference geometry.
    pub reference_energy: f64,
}

/// Immutable, independently qualified reference for a local geometry stencil.
/// Creation is explicit and copies the electronic state once. The same object
/// can seed every positive and negative displacement, in any evaluation order.
/// It certifies stationarity and local continuation, with no global-minimum claim.
pub struct CpuRootReference {
    method: Gxtb,
    options: ScfOptions,
    structure: Structure,
    state: ElectronicState,
    energy: EnergyResult,
    certificate: CpuRootCertificate,
    metric_density: Vec<DMatrix<f64>>,
}

impl GxtbCpuRootSearch {
    /// Prepare a full-spectrum CPU root search for derivative-coherent work.
    /// Partial-spectrum exit canonicalization can rotate returned coefficients
    /// while retaining the prior density. Full-spectrum macrocycles form both
    /// together. Physical controls and requested accuracy remain unchanged.
    pub fn new_coherent(method: Gxtb, structure: Structure, mut options: ScfOptions) -> Result<Self> {
        options.execution.range_i_enabled = false;
        Self::new(method, structure, options)
    }

    /// Qualify, with at most one explicitly budgeted same-density restart.
    /// The restart is an ordinary Aufbau solve under identical physical and
    /// accuracy controls. It introduces no cold seed or relaxed certificate.
    /// The additional budget includes the eight-cycle certificate reserve.
    pub fn qualify_with_polish(&mut self, additional_cycles: usize) -> Result<&CpuRootCertificate> {
        if let Err(original) = self.qualify_current() {
            if additional_cycles <= CPU_ROOT_RESTART_CYCLES { return Err(original); }
            let seed = self.current.state()?.ok_or_else(|| Error::InvalidInput("missing polishing seed".into()))?.clone();
            let report = self.try_candidate(CpuRootSeed::Restart(seed), None, additional_cycles)?;
            if self.certificate.is_none() {
                return Err(Error::Numerical(format!("same-root polishing failed: {:?}: {}", report.decision, report.reason.unwrap_or_else(|| original.to_string()))));
            }
        }
        Ok(self.certificate.as_ref().expect("qualified or polished certificate"))
    }

    /// Copy a sealed local reference from the qualified incumbent.
    pub fn reference(&self) -> Result<CpuRootReference> {
        let certificate = self.certificate.as_ref().ok_or_else(||
            Error::InvalidInput("qualify the root before taking a branch reference".into()))?;
        let state = self.current.state()?.ok_or_else(||
            Error::InvalidInput("qualified root has no electronic state".into()))?;
        let metric_density = metric_densities(&self.current)?;
        Ok(CpuRootReference {
            method: self.method.clone(), options: self.options.clone(),
            structure: self.current.structure().clone(), state: state.clone(),
            energy: self.result.as_ref().expect("certified root result").clone(),
            certificate: certificate.clone(), metric_density,
        })
    }

    /// Read local continuation evidence; ordinary root competition clears it.
    pub fn continuation(&self) -> Option<CpuRootContinuation> { self.continuation }

    /// Differentiate the independently qualified stationary root at fixed geometry.
    /// The electronic density, orbitals, energy and stability certificate are immutable.
    /// The physical Fock, energy-weighted density and response sources are rebuilt
    /// together; no new SCF trajectory or occupation selection is entered.
    pub fn qualified_gradient(&mut self) -> Result<GradientResult> {
        self.qualified_gradient_with_polish(0)
    }

    /// Stationary-state derivatives. The legacy polishing budget is retained for
    /// source compatibility; this path consumes zero additional SCF cycles.
    pub fn qualified_gradient_with_polish(&mut self, _additional_cycles: usize) -> Result<GradientResult> {
        if self.certificate.is_none() {
            return Err(Error::InvalidInput("qualify the root before requesting derivatives".into()));
        }
        let outcome = (|| -> Result<GradientResult> {
            validate_controls(&self.method, &self.options)?;
            self.work.derivative_preparations += 1;
            qualify::physical_checks(&self.current,&self.options,&mut self.work)?;
            let energy = self.result.as_ref().ok_or_else(|| Error::InvalidInput("qualified root lacks energy".into()))?;
            self.current.stationary_gradient(energy,&self.options)
        })();
        if outcome.is_err() { self.work.errored_operations += 1; }
        outcome
    }
}

impl CpuRootReference {
    /// Differentiate the immutable certified state at its reference geometry.
    pub fn gradient(&self) -> Result<GradientResult> {
        let mut calculation = self.method.clone().prepare(self.structure.clone())?;
        calculation.replace_state(self.state.clone())?;
        calculation.stationary_gradient(&self.energy, &self.options)
    }

    /// Reference geometry and fixed charge/spin input.
    pub fn structure(&self) -> &Structure { &self.structure }
    /// Reference result, at its own geometry.
    pub fn energy(&self) -> &EnergyResult { &self.energy }
    /// Stationarity evidence for this immutable reference.
    pub fn certificate(&self) -> &CpuRootCertificate { &self.certificate }

    /// Independently continue the reference using ordinary Aufbau SCF.
    /// Geometry may change; topology, charge, spin, temperature, numerical
    /// controls and method stay fixed. There is no cold-root competition or
    /// fallback on this path. Failure leaves this reference unchanged.
    pub fn continue_at(&self, structure: Structure, distance_limit: f64) -> Result<GxtbCpuRootSearch> {
        self.continue_at_with_polish(structure, distance_limit, 0)
    }

    /// Full-spectrum continuation with an explicit same-root polishing budget.
    /// No competing cold roots are searched, including when polishing fails.
    pub fn continue_at_with_polish(&self, structure: Structure, distance_limit: f64, additional_cycles: usize) -> Result<GxtbCpuRootSearch> {
        if !distance_limit.is_finite() || distance_limit <= 0.0 {
            return Err(Error::InvalidInput("branch distance limit must be finite and positive".into()));
        }
        if structure.elements != self.structure.elements
            || structure.num_unpaired != self.structure.num_unpaired
            || structure.total_charge != self.structure.total_charge
            || structure.periodic != self.structure.periodic {
            return Err(Error::InvalidInput("branch continuation changes topology, charge, spin or periodicity".into()));
        }
        let unchanged = structure == self.structure;
        let mut next = GxtbCpuRootSearch::new_coherent(self.method.clone(), structure, self.options.clone())?;
        next.current.replace_state(self.state.clone())?;
        if unchanged {
            // Exact state/geometry/control identity retains the sealed certificate.
            // No energy or certificate is reused at any displaced geometry.
            next.primary_attempted = true;
            next.result = Some(self.energy.clone());
            next.certificate = Some(self.certificate.clone());
            next.continuation = Some(CpuRootContinuation {
                density_distance: 0.0, distance_limit, reference_energy: self.energy.total,
            });
            return Ok(next);
        }
        next.solve_primary()?;
        next.qualify_with_polish(additional_cycles)?;
        let state = next.current.state()?.expect("qualified continuation state");
        if state.nspin != self.state.nspin || state.nel != self.state.nel || state.focc != self.state.focc {
            return Err(Error::Numerical("branch continuation changed the occupation/population sector".into()));
        }
        let distance = metric_distance(&self.metric_density, &metric_densities(&next.current)?)?;
        if distance > distance_limit {
            return Err(Error::Numerical(format!(
                "qualified electronic branch moved too far: density distance={distance:e}, limit={distance_limit:e}; reduce the geometry step")));
        }
        next.continuation = Some(CpuRootContinuation {
            density_distance: distance, distance_limit, reference_energy: self.energy.total,
        });
        Ok(next)
    }
}

/// D = L^T P L with S = L L^T. Comparing D uses a continuous local AO gauge
/// and is invariant to occupied-orbital rotations and orbital sign choices.
fn metric_densities(calc: &GxtbCalculation) -> Result<Vec<DMatrix<f64>>> {
    let state = calc.state()?.ok_or_else(|| Error::InvalidInput("missing branch density".into()))?;
    let overlap = calc.overlap()?;
    let n = overlap.nrows();
    let s = DMatrix::from_fn(n, n, |i,j| overlap[[i,j]]);
    let l = s.cholesky().ok_or_else(|| Error::Numerical("branch overlap is not positive definite".into()))?.l();
    state.density.iter().map(|p| {
        if p.dim() != (n,n) { return Err(Error::InvalidInput("branch density shape mismatch".into())); }
        let p = DMatrix::from_fn(n,n, |i,j| p[[i,j]]);
        let d = l.transpose()*p*&l;
        if d.iter().any(|v| !v.is_finite()) { return Err(Error::Numerical("nonfinite metric branch density".into())); }
        Ok(d)
    }).collect()
}

fn metric_distance(a: &[DMatrix<f64>], b: &[DMatrix<f64>]) -> Result<f64> {
    if a.len() != b.len() || a.iter().zip(b).any(|(a,b)| a.shape()!=b.shape()) {
        return Err(Error::InvalidInput("branch density spaces differ".into()));
    }
    let distance = a.iter().zip(b).map(|(a,b)| (a-b).norm()).fold(0.0_f64, f64::max);
    if !distance.is_finite() { return Err(Error::Numerical("nonfinite branch distance".into())); }
    Ok(distance)
}
