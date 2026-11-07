//! Fixed-chart reference data for the future default wgxtb response Lagrangian.
//!
//! This exposes the matched scalar and active-space selection rules. Numerical
//! cutoff ties use a deterministic band; the post-optimization CC correction
//! remains nonvariational in x.
use super::*;

/// Selected orbital indices in one restricted, fixed-geometry wgxtb chart.
///
/// These are chart-local labels, not gauge-independent identities across
/// separately prepared geometries. A nuclear derivative owner must connect its
/// frames before comparing/transporting this selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgxtbClosedShellActiveSpace {
    /// Occupied indices in the retained/full occupied block.
    pub occupied: Vec<usize>,
    /// Native virtual indices, relative to the native virtual block.
    pub native_virtual: Vec<usize>,
    /// External virtual indices, relative to the external block.
    pub external_virtual: Vec<usize>,
}

/// Complete scalar and independently identified convergence/branch evidence.
///
/// The orbital gradient is the derivative of the VARIATIONAL matched objective,
/// not the derivative of the corrected total energy. CC adjoints and nuclear
/// derivative blocks remain to be implemented. Creating this point does not run
/// native SCF, minimize orbitals, differentiate or materialize a nuclear Hessian.
#[derive(Debug)]
pub struct WgxtbClosedShellResponsePoint {
    /// Variational matched objective before the active-space correction, Hartree.
    pub variational_energy_hartree: f64,
    /// Existing active-space correction added after optimization, Hartree.
    pub correction_energy_hartree: f64,
    /// Full default corrected scalar at these exact orbital coordinates, Hartree.
    pub total_energy_hartree: f64,
    /// Exact orbital gradient of the variational matched objective only.
    pub variational_orbital_gradient: Vec<f64>,
    /// Norm of that gradient; this is not corrected-total-energy stationarity.
    pub orbital_residual_norm: f64,
    /// Number of retained orbital coordinates preceding external coordinates.
    pub retained_dimension: usize,
    /// Actual active orbitals selected by the existing scalar owner.
    pub active_space: WgxtbClosedShellActiveSpace,
    /// Raw cutoff score gap before index tie-breaking; zero when its band is
    /// numerically unresolved. `None` when all external virtuals fit.
    pub external_selection_margin: Option<f64>,
    /// Converged CCSD amplitude iterations at this point.
    pub ccsd_cycles: usize,
    /// Final CCSD amplitude-change norm, not a CC Lagrangian residual.
    pub ccsd_amplitude_change_norm: f64,
    /// Final absolute CCSD energy change in Hartree.
    pub ccsd_energy_change_hartree: f64,
}

impl WgxtbClosedShellResponsePoint {
    /// Require stationarity of the variational orbital objective at a reference.
    ///
    /// The full corrected-energy derivative additionally requires CC and orbital
    /// adjoints. Passing this check does not qualify that missing derivative.
    pub fn require_orbital_stationarity(&self, tolerance: f64) -> Result<()> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(invalid(
                "response stationarity tolerance must be finite and positive",
            ));
        }
        if self.orbital_residual_norm > tolerance {
            return Err(crate::error::Error::Convergence(format!(
                "wgxtb variational orbital residual {:e} exceeds {tolerance:e}",
                self.orbital_residual_norm
            )));
        }
        Ok(())
    }

    /// Check that another point in the SAME chart retains the reference branch.
    ///
    /// Reject changed active orbital membership or numerically unresolved cutoff ties.
    /// A positive margin does not certify a finite displacement neighborhood.
    pub fn require_same_active_space(&self, reference: &Self) -> Result<()> {
        if self.retained_dimension != reference.retained_dimension
            || self.variational_orbital_gradient.len()
                != reference.variational_orbital_gradient.len()
            || self.active_space != reference.active_space
            || [
                self.external_selection_margin,
                reference.external_selection_margin,
            ]
            .into_iter()
            .flatten()
            .any(|margin| !margin.is_finite() || margin <= 0.0)
        {
            return Err(invalid(
                "wgxtb response crossed or cannot resolve its CC active-space selection",
            ));
        }
        Ok(())
    }
}

// Keep the physical scores and cap unchanged. Numerically unresolved cutoff
// candidates use original-index order; the returned zero margin still exposes
// the unresolved active-space branch to response consumers.
pub(super) fn select_external_cc_virtuals(
    retained: &PreparedRetainedWb97mV,
    cayley: &BipartiteCayleyOcc,
    occupied: &[usize],
    external: &[usize],
    homo: usize,
) -> (Vec<usize>, Option<f64>) {
    let count = external.len().min(10);
    if external.len() <= count {
        return (external.to_vec(), None);
    }
    let eps_homo = retained.eps_occ_phys[homo];
    let ranked = external
        .iter()
        .map(|&a| {
            let mut norm = 0.0;
            for &i in occupied {
                let value = cayley.b[(a, i)];
                norm += value * value;
            }
            let gap = (retained.eps_ext_phys[a] - eps_homo).max(0.5);
            (a, norm + 1e-6 / gap)
        })
        .collect::<Vec<_>>();
    select_ranked_cc_virtuals(ranked, count)
}

pub(super) fn select_ranked_cc_virtuals(
    mut ranked: Vec<(usize, f64)>,
    count: usize,
) -> (Vec<usize>, Option<f64>) {
    debug_assert!(count > 0 && count < ranked.len());
    // A total-order sort is required; an epsilon comparator is non-transitive.
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let cutoff = ranked[count - 1].1;
    let raw_margin = cutoff - ranked[count].1;
    // Unit-scaled chart roundoff budget, not a truncation-error estimate.
    // Mirror this exact cutoff-band policy in wgxtb_ccsd_prepare.wgsl.
    // Observed CH4-dimer cutoff gaps were 9.48e-17 and 2.58e-16 after a
    // 1.66e-14 coordinate change; the next separated score was 1.05e-5 away.
    let tolerance = 64.0 * f64::EPSILON * ranked[0].1.max(1.0);
    let upper = cutoff + tolerance;
    let lower = cutoff - tolerance;
    let first = ranked.partition_point(|&(_, score)| score > upper);
    let end = ranked.partition_point(|&(_, score)| score >= lower);
    ranked[first..end].sort_unstable_by_key(|&(index, _)| index);
    let margin = if raw_margin <= tolerance { 0.0 } else { raw_margin };
    let mut chosen = ranked.into_iter().take(count)
        .map(|(index, _)| index).collect::<Vec<_>>();
    chosen.sort_unstable();
    (chosen, Some(margin))
}

#[cfg(test)]
mod cc_score_tests {
    use super::select_ranked_cc_virtuals;

    #[test]
    fn wgxtb_cc_score_clear_gap() {
        let (chosen, margin) = select_ranked_cc_virtuals(
            vec![(7, 1.0), (50, 3.0), (100, 4.0), (0, 2.0)], 2);
        assert_eq!(chosen, vec![50, 100]);
        assert_eq!(margin, Some(1.0));
    }

    #[test]
    fn wgxtb_cc_score_band_boundaries() {
        let tau = 64.0 * f64::EPSILON;
        let c = 0.25;
        let (chosen, margin) = select_ranked_cc_virtuals(vec![
            (4, c + 2.0 * tau), (3, c + 0.5 * tau), (2, c),
            (1, c - tau), (0, c - 2.0 * tau),
        ], 3);
        assert_eq!(chosen, vec![1, 2, 4]);
        assert_eq!(margin, Some(0.0));
    }

    #[test]
    fn wgxtb_cc_score_observed_ch4_roundoff() {
        let a = vec![
            (16, 0.0004226464605335372), (8, 0.00041238085332097557),
            (6, 0.0004123808533209116), (14, 0.00040699956146298137),
            (15, 0.00040699956146294445), (10, 0.00039876666686260826),
            (7, 0.0003987666668625016), (9, 0.0003862520534304984),
            (5, 0.0003862520534304061), (12, 0.0003826287177895122),
            (11, 0.0003826287177894174), (13, 0.0003721603775278687),
            (1, 3.868062848337227e-5), (2, 3.868062848336205e-5),
            (0, 3.8288026794641596e-5), (4, 3.8605618846459714e-7),
            (3, 3.4682919535379405e-7),
        ];
        let mut b = a.clone();
        for (index, score) in &mut b {
            if *index == 11 { *score = 0.00038262871778962297; }
            if *index == 12 { *score = 0.000382628717789365; }
        }
        let raw_selection = |mut ranked: Vec<(usize, f64)>| {
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut indices = ranked[..10].iter().map(|&(i, _)| i).collect::<Vec<_>>();
            indices.sort_unstable();
            indices
        };
        assert_ne!(raw_selection(a.clone()), raw_selection(b.clone()));
        let (left, left_margin) = select_ranked_cc_virtuals(a, 10);
        let (right, right_margin) = select_ranked_cc_virtuals(b, 10);
        assert_eq!(left, vec![5, 6, 7, 8, 9, 10, 11, 14, 15, 16]);
        assert_eq!(left, right);
        assert_eq!(left.len(), 10);
        assert!(left.windows(2).all(|w| w[0] < w[1]));
        assert_eq!((left_margin, right_margin), (Some(0.0), Some(0.0)));
    }
}

impl MatchedExternalWb97mV<'_> {
    /// Evaluate default-energy response prerequisites in one fixed CPU chart.
    ///
    /// Initial scope: restricted, zero-temperature, single-fragment molecules.
    /// Native SCF must already have been qualified by the caller. Unsupported
    /// scope or unconverged/nonfinite CC amplitudes return errors. Existing
    /// energy coefficients and caps are unchanged; numerical cutoff ties are
    /// selected by original index and reported with zero selection margin.
    pub fn closed_shell_response_point(&self, x: &[f64]) -> Result<WgxtbClosedShellResponsePoint> {
        if self.nspin != 1
            || self.n_frags != 1
            || self.nocc == 0
            || self.physical.structure.periodic != PeriodicBoundary::None
            || self
                .native
                .temperature(self.options.electronic_temperature)?
                != 0.0
        {
            return Err(invalid("closed-shell response currently requires a zero-temperature, single-fragment restricted molecule"));
        }
        #[cfg(feature = "webgpu")]
        if self.physical.gpu.is_some() {
            return Err(invalid(
                "closed-shell response point currently requires CPU execution",
            ));
        }
        let native_state = self
            .native
            .state()?
            .ok_or_else(|| invalid("closed-shell response needs an accepted native state"))?;
        if native_state.nspin != 1
            || native_state.kt != 0.0
            || native_state.nel.len() != 2
            || native_state.nel[0] != native_state.nel[1]
            || !native_state.nel[0].is_finite()
            || native_state.nel[0].fract() != 0.0
            || native_state.focc.len() != 2
            || native_state.focc[0]
                .iter()
                .zip(native_state.focc[1].iter())
                .any(|(&a, &b)| a != b || (a != 0.0 && a != 1.0))
        {
            return Err(invalid("closed-shell response requires an integer-occupation zero-temperature native state"));
        }
        let mut evaluation = self.evaluate(x, None)?;
        let variational_energy_hartree = evaluation.energy_hartree;
        let variational_orbital_gradient = std::mem::take(&mut evaluation.gradient);
        let orbital_residual_norm = variational_orbital_gradient
            .iter()
            .fold(0.0_f64, |norm, value| norm.hypot(*value));
        self.apply_ccsd_t_correction(x, &mut evaluation, None)?;
        let total_energy_hartree = evaluation.energy_hartree;
        let correction_energy_hartree = total_energy_hartree - variational_energy_hartree;
        if !total_energy_hartree.is_finite()
            || !correction_energy_hartree.is_finite()
            || !orbital_residual_norm.is_finite()
        {
            return Err(invalid(
                "nonfinite wgxtb response energy or orbital residual",
            ));
        }
        let cc_cache = self.ccsd_cache.borrow();
        let (cached_x, cc, _, _) = cc_cache
            .as_ref()
            .ok_or_else(|| invalid("missing default CC response reference"))?;
        if cached_x.as_slice() != x
            || !cc.converged
            || !cc.norm_t.is_finite()
            || !cc.energy_delta.is_finite()
        {
            return Err(crate::error::Error::Convergence(
                "wgxtb response needs converged finite CCSD amplitudes at its exact coordinates"
                    .into(),
            ));
        }
        let retained_cache = self.retained_cache.borrow();
        let retained = &retained_cache
            .as_ref()
            .ok_or_else(|| invalid("missing retained response reference"))?
            .1;
        let occupied = (0..self.nocc).collect::<Vec<_>>();
        let external_count = self.frame.ncols() - self.native_coeff.nrows();
        let external = (0..external_count).collect::<Vec<_>>();
        let p = self.retained_dimension();
        let cayley = bipartite_cayley_occ(self.nocc, external_count, &x[p..])?;
        let (external_virtual, external_selection_margin) =
            select_external_cc_virtuals(retained, &cayley, &occupied, &external, self.nocc - 1);
        Ok(WgxtbClosedShellResponsePoint {
            variational_energy_hartree,
            correction_energy_hartree,
            total_energy_hartree,
            variational_orbital_gradient,
            orbital_residual_norm,
            retained_dimension: p,
            active_space: WgxtbClosedShellActiveSpace {
                occupied: occupied[self.nocc.saturating_sub(6)..].to_vec(),
                native_virtual: (0..(self.native_coeff.nrows() - self.nocc).min(8)).collect(),
                external_virtual,
            },
            external_selection_margin,
            ccsd_cycles: cc.cycles,
            ccsd_amplitude_change_norm: cc.norm_t,
            ccsd_energy_change_hartree: cc.energy_delta,
        })
    }
}
