//! Fixed-chart reference data for the future default wgxtb response Lagrangian.
//!
//! This exposes the matched scalar and active-space selection rules. Numerical
//! cutoff ties use a deterministic band; the post-optimization CC correction
//! remains nonvariational in x.
use super::*;
use crate::xtb::wgxtb::{ccsd, deriv_integrals, gaussian_integrals, wb97mv_xc};

/// Match the periodic CC scalar's Euclidean column normalization in
/// `evaluate_subspace_ccsd_t` and `evaluate_subspace_uccsd_t`. A zero scale records
/// the exact forward inactive branch (`norm_sq <= 1e-12`).
fn normalize_cc_columns(coefficients: &mut Array2<f64>) -> Vec<f64> {
    let n = coefficients.nrows();
    let mut scales = vec![0.0; coefficients.ncols()];
    for (col, scale) in scales.iter_mut().enumerate() {
        let norm_sq: f64 = (0..n).map(|row| coefficients[[row, col]].powi(2)).sum();
        if norm_sq > 1e-12 {
            *scale = 1.0 / norm_sq.sqrt();
            for row in 0..n {
                coefficients[[row, col]] *= *scale;
            }
        }
    }
    scales
}

/// Reverse `u = c / ||c||`: `c_bar = (u_bar - u (u^T u_bar)) / ||c||`.
/// Empty scales leave the molecular scalar's original column chart unchanged.
fn pullback_cc_column_normalization(
    normalized: &Array2<f64>,
    scales: &[f64],
    adjoint: &mut Array2<f64>,
) {
    let n = normalized.nrows();
    for (col, &scale) in scales.iter().enumerate() {
        if scale != 0.0 {
            let radial: f64 = (0..n)
                .map(|row| normalized[[row, col]] * adjoint[[row, col]])
                .sum();
            for row in 0..n {
                adjoint[[row, col]] =
                    scale * (adjoint[[row, col]] - normalized[[row, col]] * radial);
            }
        }
    }
}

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

#[allow(clippy::too_many_arguments)]
fn pullback_localize_mo_subspace(
    c_sub: &DMatrix<f64>,
    sn: &DMatrix<f64>,
    fnat: &DMatrix<f64>,
    nat_ao_frag: &[usize],
    n_frags: usize,
    c_out: &DMatrix<f64>,
    c_out_bar_in: &DMatrix<f64>,
    f_nat_diag_bar: &[f64],
) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>) {
    let n0 = c_sub.nrows();
    let m = c_sub.ncols();
    let mut c_out_bar = c_out_bar_in.clone();
    let mut fnat_bar = DMatrix::<f64>::zeros(n0, n0);
    let mut sn_bar = DMatrix::<f64>::zeros(n0, n0);
    for k in 0..m {
        let w = f_nat_diag_bar[k];
        if w != 0.0 {
            let col = c_out.column(k);
            let f_col = fnat * col;
            for r in 0..n0 {
                c_out_bar[(r, k)] += 2.0 * w * f_col[r];
            }
            fnat_bar.ger(w, &col, &col, 1.0);
        }
    }
    if m == 0 || n_frags <= 1 {
        return (c_out_bar, fnat_bar, sn_bar);
    }
    let s_frag = DMatrix::from_fn(n0, n0, |mu, nu| {
        0.5 * ((nat_ao_frag[mu] + nat_ao_frag[nu] + 2) as f64) * sn[(mu, nu)]
    });
    let mut w_op = c_sub.transpose() * &s_frag * c_sub;
    for i in 0..m {
        for j in 0..i {
            let avg = 0.5 * (w_op[(i, j)] + w_op[(j, i)]);
            w_op[(i, j)] = avg;
            w_op[(j, i)] = avg;
        }
    }
    let (lam, v_1) = super::jacobi_symmetric_eigen(&w_op);
    let c1 = c_sub * &v_1;
    let sc1 = sn * &c1;
    let mut col_frag = vec![0usize; m];
    for k in 0..m {
        let mut weights = vec![0.0_f64; n_frags];
        for mu in 0..n0 {
            weights[nat_ao_frag[mu]] += c1[(mu, k)] * sc1[(mu, k)];
        }
        let mut best_f = 0usize;
        let mut best_w = f64::NEG_INFINITY;
        for (f, &w) in weights.iter().enumerate() {
            if w > best_w {
                best_w = w;
                best_f = f;
            }
        }
        col_frag[k] = best_f;
    }
    let mut c1_bar = DMatrix::<f64>::zeros(n0, m);
    let mut out_col = 0usize;
    for f in 0..n_frags {
        let cols: Vec<usize> = (0..m).filter(|&k| col_frag[k] == f).collect();
        let mf = cols.len();
        if mf == 0 {
            continue;
        }
        let mut cf = DMatrix::<f64>::zeros(n0, mf);
        for (j, &k) in cols.iter().enumerate() {
            cf.column_mut(j).copy_from(&c1.column(k));
        }
        let mut f_sub = cf.transpose() * fnat * &cf;
        for i in 0..mf {
            for j in 0..i {
                let avg = 0.5 * (f_sub[(i, j)] + f_sub[(j, i)]);
                f_sub[(i, j)] = avg;
                f_sub[(j, i)] = avg;
            }
        }
        let (f_vals, f_vecs) = super::jacobi_symmetric_eigen(&f_sub);
        let mut order: Vec<usize> = (0..mf).collect();
        order.sort_by(|&a, &b| f_vals[a].total_cmp(&f_vals[b]));
        let mut v_f = DMatrix::<f64>::zeros(mf, mf);
        let mut eps_f = vec![0.0_f64; mf];
        for (j, &idx) in order.iter().enumerate() {
            v_f.column_mut(j).copy_from(&f_vecs.column(idx));
            eps_f[j] = f_vals[idx];
        }
        let c_out_f = c_out.columns(out_col, mf);
        let c_out_f_bar = c_out_bar.columns(out_col, mf).into_owned();
        let m_f = c_out_f.transpose() * &c_out_f_bar;
        let g_f = DMatrix::from_fn(mf, mf, |a, b| {
            let de = eps_f[b] - eps_f[a];
            if a != b && de.abs() > 1e-12 {
                0.5 * (m_f[(a, b)] - m_f[(b, a)]) / de
            } else {
                0.0
            }
        });
        let f_sub_bar = &v_f * g_f * v_f.transpose();
        let cf_bar = &c_out_f_bar * v_f.transpose() + 2.0 * fnat * &cf * &f_sub_bar;
        fnat_bar += &cf * &f_sub_bar * cf.transpose();
        for (j, &k) in cols.iter().enumerate() {
            c1_bar.column_mut(k).copy_from(&cf_bar.column(j));
        }
        out_col += mf;
    }
    let m_1 = c1.transpose() * &c1_bar;
    let g_1 = DMatrix::from_fn(m, m, |k, l| {
        let dl = lam[l] - lam[k];
        if k != l && dl.abs() > 1e-12 {
            0.5 * (m_1[(k, l)] - m_1[(l, k)]) / dl
        } else {
            0.0
        }
    });
    let w_op_bar = &v_1 * g_1 * v_1.transpose();
    let c_sub_bar = &c1_bar * v_1.transpose() + 2.0 * &s_frag * c_sub * &w_op_bar;
    let s_frag_bar = c_sub * &w_op_bar * c_sub.transpose();
    for mu in 0..n0 {
        for nu in 0..n0 {
            sn_bar[(mu, nu)] +=
                0.5 * ((nat_ao_frag[mu] + nat_ao_frag[nu] + 2) as f64) * s_frag_bar[(mu, nu)];
        }
    }
    (c_sub_bar, fnat_bar, sn_bar)
}

fn pullback_canonicalize_degenerate_spin_mos(
    c_deg: &DMatrix<f64>,
    emo: &ndarray::Array1<f64>,
    c_deg_bar: &mut DMatrix<f64>,
) {
    let n0 = c_deg.nrows();
    if c_deg.ncols() != n0 || emo.len() != n0 || c_deg_bar.nrows() != n0 || c_deg_bar.ncols() != n0 {
        return;
    }
    let mut start = 0usize;
    while start < n0 {
        let mut end = start + 1;
        while end < n0 && (emo[end] - emo[end - 1]).abs() < 1e-6 {
            end += 1;
        }
        let m = end - start;
        if m > 1 {
            let sub_deg = c_deg.columns(start, m).into_owned();
            let sub_bar = c_deg_bar.columns(start, m).into_owned();
            let w_diag: Vec<f64> = (0..m)
                .map(|a| {
                    (0..n0)
                        .map(|r| ((r + 1) as f64) * sub_deg[(r, a)] * sub_deg[(r, a)])
                        .sum()
                })
                .collect();
            let m_deg = sub_deg.transpose() * &sub_bar;
            let g_deg = DMatrix::from_fn(m, m, |a, b| {
                let dw = w_diag[b] - w_diag[a];
                if a != b && dw.abs() > 1e-12 {
                    0.5 * (m_deg[(a, b)] - m_deg[(b, a)]) / dw
                } else {
                    0.0
                }
            });
            let mut d_idx_sub = sub_deg.clone();
            for r in 0..n0 {
                let scale = 2.0 * ((r + 1) as f64);
                for a in 0..m {
                    d_idx_sub[(r, a)] *= scale;
                }
            }
            let corr = d_idx_sub * g_deg;
            let updated = sub_bar + corr;
            c_deg_bar.columns_mut(start, m).copy_from(&updated);
        }
        start = end;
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

    /// Evaluate the analytical Hessian-vector product $H^{\text{core}}_{qq} v_q = d g^{\text{core}}_q(x_q)[v_q]$
    /// at fixed retained coordinates $x_p$.
    pub(crate) fn apply_core_hessian_qq(
        &self,
        retained_state: &PreparedRetainedWb97mV,
        cayley_q: &BipartiteCayleyOcc,
        full_occ: &DMatrix<f64>,
        f_1e2e_full: &DMatrix<f64>,
        m2_ext_base: &DMatrix<f64>,
        rhs1_base: &DMatrix<f64>,
        w1_base: &DMatrix<f64>,
        w2_base: &DMatrix<f64>,
        vq: &[f64],
    ) -> Result<Vec<f64>> {
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let nocc = self.nocc;
        let q = nocc * nvir_q;
        if vq.len() != q {
            return Err(invalid("invalid vq length in apply_core_hessian_qq"));
        }
        if q == 0 || vq.iter().all(|&v| v == 0.0) {
            return Ok(vec![0.0; q]);
        }

        let mut dot_b = DMatrix::<f64>::zeros(nvir_q, nocc);
        for i in 0..nocc {
            for a_rel in 0..nvir_q {
                dot_b[(a_rel, i)] = vq[i * nvir_q + a_rel];
            }
        }
        let bt_dot_b = cayley_q.b.transpose() * &dot_b;
        let dot_s = 0.25 * (&bt_dot_b + bt_dot_b.transpose());
        let dot_p1 = -&cayley_q.p1 * dot_s * &cayley_q.p1;
        let dot_u11 = 2.0 * &dot_p1;
        let dot_u21 = &dot_b * &cayley_q.p1 + &cayley_q.b * &dot_p1;

        let frame_ext = self.frame.columns(n0, nvir_q);
        let mut dot_c_full = &retained_state.ref_occ * &dot_u11;
        dot_c_full.gemm(1.0, &frame_ext, &dot_u21, 1.0);

        let mut dot_p_full = Array2::<f64>::zeros((n, n));
        for mu in 0..n {
            for nu in 0..=mu {
                let mut s = 0.0;
                for i in 0..nocc {
                    s += dot_c_full[(mu, i)] * full_occ[(nu, i)]
                        + full_occ[(mu, i)] * dot_c_full[(nu, i)];
                }
                let val = 2.0 * s;
                dot_p_full[[mu, nu]] = val;
                dot_p_full[[nu, mu]] = val;
            }
        }

        let dot_f_1e2e = matrix(
            &self
                .physical
                .ri
                .fock_1e2e_tangent_from_occ(full_occ, &dot_c_full, &dot_p_full),
        );
        let d_occ = 2.0 * &dot_c_full;
        let (dot_vxc_c_full, vxc_d_occ, _) = self
            .physical
            .xc_tangent_fock_and_nuclear_gradient(full_occ, &d_occ, self.ao2atom, false)?;

        let dot_fc_full =
            f_1e2e_full * &dot_c_full + &dot_f_1e2e * full_occ + 0.5 * vxc_d_occ + dot_vxc_c_full;

        let dot_m1 = retained_state.ref_occ.transpose() * &dot_fc_full;
        let dot_m2 = frame_ext.transpose() * &dot_fc_full;
        let dot_rhs1 = &dot_m1 + 0.5 * (dot_b.transpose() * m2_ext_base + cayley_q.b.transpose() * &dot_m2);
        let dot_w1 = &dot_p1 * rhs1_base + &cayley_q.p1 * dot_rhs1;
        let dot_w2 = &dot_m2 - 0.5 * (&dot_b * w1_base + &cayley_q.b * &dot_w1);

        let mut out = Vec::with_capacity(q);
        for i in 0..nocc {
            for a_rel in 0..nvir_q {
                let mut sum = 0.0;
                for j in 0..nocc {
                    sum += dot_w2[(a_rel, j)] * cayley_q.p1[(i, j)]
                        + w2_base[(a_rel, j)] * dot_p1[(i, j)]
                        - 0.5 * dot_u21[(a_rel, j)] * w1_base[(i, j)]
                        - 0.5 * cayley_q.u21[(a_rel, j)] * dot_w1[(i, j)];
                }
                out.push(4.0 * sum);
            }
        }
        Ok(out)
    }

    /// Evaluate the active-space `CCSD(T)` adjoints and pull them back to:
    /// - `grad_xq_cc`: $\nabla_{x_q} \Delta E_{\text{CC}}$ (`q = nocc * nvir_q`),
    /// - `c_ref_bar`: $\partial \Delta E_{\text{CC}} / \partial C_{\text{ref}}|_{x_q}$ (`(n, nocc)`),
    /// - `c_vir_p_bar`: $\partial \Delta E_{\text{CC}} / \partial C_{\text{vir},p}|_{x_q}$ (`(n, nvir_p)`),
    /// - `q_bar`: $\partial \Delta E_{\text{CC}} / \partial Q|_{x_q}$ (`(n, nvir_q)`),
    /// - `eps_nat_bar`: $\partial \Delta E_{\text{CC}} / \partial \varepsilon_{\text{nat}}$ (`n0`),
    /// - `eps_occ_phys_bar`: $\partial \Delta E_{\text{CC}} / \partial \varepsilon^{\text{phys}}_{\text{occ}}$ (`nocc`),
    /// - `eps_ext_phys_bar`: $\partial \Delta E_{\text{CC}} / \partial \varepsilon^{\text{phys}}_{\text{ext}}$ (`nvir_q`),
    /// - `(mo_act, d_g_sym)`: active MO coefficients and 8-fold symmetrized MO 2-RDM for RI 2e derivatives.
    pub(crate) fn closed_shell_cc_adjoints_and_pullback(
        &self,
        retained_state: &PreparedRetainedWb97mV,
        cayley_q: &BipartiteCayleyOcc,
        full_occ: &DMatrix<f64>,
    ) -> Result<(
        Vec<f64>,
        DMatrix<f64>,
        DMatrix<f64>,
        DMatrix<f64>,
        ndarray::Array1<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<(Array2<f64>, ndarray::Array4<f64>)>,
    )> {
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nocc = self.nocc;
        let nvir_p = n0 - nocc;
        let nvir_q = n_mo - n0;

        let mut full_occ_bar = DMatrix::<f64>::zeros(n, nocc);
        let mut c_ref_bar = DMatrix::<f64>::zeros(n, nocc);
        let mut c_vir_p_bar = DMatrix::<f64>::zeros(n, nvir_p);
        let mut q_bar = DMatrix::<f64>::zeros(n, nvir_q);
        let mut b_bar = DMatrix::<f64>::zeros(nvir_q, nocc);
        let mut eps_nat_bar = ndarray::Array1::<f64>::zeros(n0);
        let mut eps_occ_phys_bar = vec![0.0_f64; nocc];
        let mut eps_ext_phys_bar = vec![0.0_f64; nvir_q];
        let mut cc_2rdms = Vec::with_capacity(self.n_frags.max(1));

        let n_frags_loop = self.n_frags.max(1);
        for fid in 0..n_frags_loop {
            let (occ_cols, vir_p_cols, vir_q_cols) = if self.n_frags <= 1 {
                (
                    (0..nocc).collect::<Vec<usize>>(),
                    (0..nvir_p).collect::<Vec<usize>>(),
                    (0..nvir_q).collect::<Vec<usize>>(),
                )
            } else {
                let oc: Vec<usize> = (0..nocc).filter(|&i| self.occ_frag[i] == fid).collect();
                if oc.is_empty() {
                    continue;
                }
                let vpc: Vec<usize> = (0..nvir_p).filter(|&a| self.vir_p_frag[a] == fid).collect();
                let vqc: Vec<usize> = (0..nvir_q)
                    .filter(|&a_rel| self.vir_q_frag[a_rel] == fid)
                    .collect();
                (oc, vpc, vqc)
            };

            let nocc_act = occ_cols.len().min(6);
            let occ_act = &occ_cols[occ_cols.len() - nocc_act..];
            let nvir_p_act = vir_p_cols.len().min(8);
            let vir_p_act = &vir_p_cols[..nvir_p_act];
            let homo_idx = *occ_cols.last().unwrap_or(&(nocc - 1));
            let (q_indices, _) = select_external_cc_virtuals(
                retained_state,
                cayley_q,
                &occ_cols,
                &vir_q_cols,
                homo_idx,
            );
            let nvir_q_act = q_indices.len();
            let nvir_act = nvir_p_act + nvir_q_act;
            let n_mo_act = nocc_act + nvir_act;

            let mut mo_act = Array2::<f64>::zeros((n, n_mo_act));
            for (col, &src_col) in occ_act.iter().enumerate() {
                for row in 0..n {
                    mo_act[[row, col]] = full_occ[(row, src_col)];
                }
            }
            for (col, &vp_col) in vir_p_act.iter().enumerate() {
                for row in 0..n {
                    mo_act[[row, nocc_act + col]] = self.frame[(row, nocc + vp_col)];
                }
            }
            selected_cayley_columns(
                &self.frame,
                &retained_state.ref_occ,
                full_occ,
                &cayley_q.b,
                &q_indices,
                n0,
                &mut mo_act.slice_mut(ndarray::s![.., nocc_act + nvir_p_act..]),
            );

            let cc_norm_scales = if self.physical.structure.periodic != PeriodicBoundary::None {
                normalize_cc_columns(&mut mo_act)
            } else {
                Vec::new()
            };
            let mo_eri = self.physical.ri.transform_mo_eri_pairs(&mo_act);
            let (oooo, ovoo, ovov, oovv, ovvo, ovvv, vvvv) =
                ccsd::unpack_mo_eri_blocks(&mo_eri, n_mo_act, nocc_act);

            let mut fock_mo = Array2::<f64>::zeros((n_mo_act, n_mo_act));
            let eps_homo_nat = retained_state.f_nat_diag[homo_idx];
            let eps_homo_phys = retained_state.eps_occ_phys[homo_idx];
            for (i, &src_i) in occ_act.iter().enumerate() {
                fock_mo[[i, i]] = retained_state.f_nat_diag[src_i];
            }
            for (a, &vp_a) in vir_p_act.iter().enumerate() {
                let p_idx = nocc_act + a;
                let nat_idx = nocc + vp_a;
                fock_mo[[p_idx, p_idx]] = retained_state.f_nat_diag[nat_idx];
            }
            for (col, &a_rel) in q_indices.iter().enumerate() {
                let a = nvir_p_act + col;
                let p_idx = nocc_act + a;
                let phys_gap = (retained_state.eps_ext_phys[a_rel] - eps_homo_phys).max(0.5);
                fock_mo[[p_idx, p_idx]] = eps_homo_nat + phys_gap;
            }
            let mo_energy = ndarray::Array1::from_iter((0..n_mo_act).map(|k| fock_mo[[k, k]]));

            let eris = ccsd::RccsdEris {
                fock: fock_mo,
                mo_energy,
                e_hf: retained_state.native_energy,
                nocc: nocc_act,
                nvir: nvir_act,
                oooo,
                ovoo,
                ovov,
                oovv,
                ovvo,
                ovvv,
                vvvv,
            };
            let opts = ccsd::RccsdOptions {
                max_cycles: 4,
                conv_tol: 2e-4,
                conv_tol_normt: 5e-3,
                iterative_damping: 0.85,
                level_shift: 0.08,
                compute_diagnostics: false,
                ..Default::default()
            };
            let solver = ccsd::Rccsd::new(eris, opts);
            let part = tb_wgxtb::cc_gradient::CcPartition {
                nocc: nocc_act,
                nvir_p: nvir_p_act,
                nvir_q: nvir_q_act,
            };
            let (_, cc_adj) = tb_wgxtb::cc_gradient::cc_adjoints_unrolled(
                &solver,
                part,
                tb_wgxtb::cc_gradient::CcModelWeights::default(),
            )?;

            let d_g_total = cc_adj.d_g;
            for (i, &src_i) in occ_act.iter().enumerate() {
                let df = cc_adj.d_fock_diag[i];
                eps_nat_bar[src_i] += df;
            }
            for (a, &vp_a) in vir_p_act.iter().enumerate() {
                let p_idx = nocc_act + a;
                let df = cc_adj.d_fock_diag[p_idx];
                eps_nat_bar[nocc + vp_a] += df;
            }
            for (col, &a_rel) in q_indices.iter().enumerate() {
                let a = nvir_p_act + col;
                let p_idx = nocc_act + a;
                let df = cc_adj.d_fock_diag[p_idx];
                eps_nat_bar[homo_idx] += df;
                if retained_state.eps_ext_phys[a_rel] - eps_homo_phys > 0.5 {
                    eps_ext_phys_bar[a_rel] += df;
                    eps_occ_phys_bar[homo_idx] -= df;
                }
            }

            let mut d_g_sym =
                ndarray::Array4::<f64>::zeros((n_mo_act, n_mo_act, n_mo_act, n_mo_act));
            for p in 0..n_mo_act {
                for q in 0..n_mo_act {
                    for r in 0..n_mo_act {
                        for s in 0..n_mo_act {
                            d_g_sym[[p, q, r, s]] = 0.125
                                * (d_g_total[[p, q, r, s]]
                                    + d_g_total[[q, p, r, s]]
                                    + d_g_total[[p, q, s, r]]
                                    + d_g_total[[q, p, s, r]]
                                    + d_g_total[[r, s, p, q]]
                                    + d_g_total[[s, r, p, q]]
                                    + d_g_total[[r, s, q, p]]
                                    + d_g_total[[s, r, q, p]]);
                        }
                    }
                }
            }

            let mp = n_mo_act * (n_mo_act + 1) / 2;
            let mut mo_eri_bar = Array2::<f64>::zeros((mp, mp));
            for p in 0..n_mo_act {
                for q in 0..=p {
                    let pq = p * (p + 1) / 2 + q;
                    let w_pq = if p == q { 1.0 } else { 2.0 };
                    for r in 0..n_mo_act {
                        for s in 0..=r {
                            let rs = r * (r + 1) / 2 + s;
                            let w_rs = if r == s { 1.0 } else { 2.0 };
                            mo_eri_bar[[pq, rs]] = w_pq * w_rs * d_g_sym[[p, q, r, s]];
                        }
                    }
                }
            }
            let l_mat = self.physical.ri.project_active_mo_pairs(&mo_act);
            let mut l_bar = Array2::<f64>::zeros((mp, self.physical.ri.naux_full));
            ndarray::linalg::general_mat_mul(2.0_f64, &mo_eri_bar, &l_mat, 0.0_f64, &mut l_bar);
            let mut mo_act_bar = self.physical.ri.pullback_active_mo_pairs(&mo_act, &l_bar);
            pullback_cc_column_normalization(&mo_act, &cc_norm_scales, &mut mo_act_bar);

            for (col, &src_col) in occ_act.iter().enumerate() {
                for r in 0..n {
                    full_occ_bar[(r, src_col)] += mo_act_bar[[r, col]];
                }
            }
            for (col, &vp_col) in vir_p_act.iter().enumerate() {
                for r in 0..n {
                    c_vir_p_bar[(r, vp_col)] += mo_act_bar[[r, nocc_act + col]];
                }
            }
            for (col, &q_rel) in q_indices.iter().enumerate() {
                let act_col = nocc_act + nvir_p_act + col;
                for r in 0..n {
                    let bar_v = mo_act_bar[[r, act_col]];
                    q_bar[(r, q_rel)] += bar_v;
                    for i in 0..nocc {
                        let b_qi = cayley_q.b[(q_rel, i)];
                        full_occ_bar[(r, i)] -= 0.5 * b_qi * bar_v;
                        c_ref_bar[(r, i)] -= 0.5 * b_qi * bar_v;
                        b_bar[(q_rel, i)] -=
                            0.5 * (full_occ[(r, i)] + retained_state.ref_occ[(r, i)]) * bar_v;
                    }
                }
            }
            cc_2rdms.push((mo_act, d_g_sym));
        }

        let frame_ext = self.frame.columns(n0, nvir_q);
        c_ref_bar.gemm(1.0, &full_occ_bar, &cayley_q.u11.transpose(), 1.0);
        q_bar.gemm(1.0, &full_occ_bar, &cayley_q.u21.transpose(), 1.0);

        let m1_cc = retained_state.ref_occ.transpose() * &full_occ_bar;
        let m2_cc = frame_ext.transpose() * &full_occ_bar;
        let mut grad_xq_cc = Vec::with_capacity(nocc * nvir_q);
        bipartite_cayley_pullback_scaled(cayley_q, &m1_cc, &m2_cc, 1.0, &mut grad_xq_cc);
        for i in 0..nocc {
            for a_rel in 0..nvir_q {
                grad_xq_cc[i * nvir_q + a_rel] += b_bar[(a_rel, i)];
            }
        }

        Ok((
            grad_xq_cc,
            c_ref_bar,
            c_vir_p_bar,
            q_bar,
            eps_nat_bar,
            eps_occ_phys_bar,
            eps_ext_phys_bar,
            cc_2rdms,
        ))
    }

    /// Evaluate the complete analytical nuclear gradient of
    /// $\Delta E_{\text{wgxtb}}(\mathbf{R}) = E_{\text{wgxtb}}(\mathbf{R}) - E_{\text{g-xTB}}(\mathbf{R})$
    /// at chart coordinates `x` for a closed-shell molecule (`n_frags >= 1`), with zero finite differences.
    pub fn analytical_closed_shell_delta_nuclear_gradient(
        &self,
        x: &[f64],
    ) -> Result<Array2<f64>> {
        let natoms = self.physical.structure.natoms;
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nocc = self.nocc;
        let nvir_p = n0 - nocc;
        let nvir_q = n_mo - n0;
        let p = self.retained_dimension();
        let q = self.external_dimension();
        if natoms <= 1 || n == 0 || nocc == 0 {
            return Ok(Array2::zeros((natoms, 3)));
        }
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates for analytical_closed_shell_delta_nuclear_gradient"));
        }

        if self
            .retained_cache
            .borrow()
            .as_ref()
            .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
        {
            let retained_state = self.prepare_retained(&x[..p])?;
            *self.retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        }
        let cache_borrow = self.retained_cache.borrow();
        let retained_state = &cache_borrow.as_ref().unwrap().1;

        let cayley_q = bipartite_cayley_occ(nocc, nvir_q, &x[p..])?;
        let frame_ext = self.frame.columns(n0, nvir_q);
        let mut full_occ = &retained_state.ref_occ * &cayley_q.u11;
        if nvir_q > 0 {
            full_occ.gemm(1.0, &frame_ext, &cayley_q.u21, 1.0);
        }
        let full_density = density(&full_occ, nocc);

        // 1. Core energy/Fock at C_full and C_ref
        let (_, _, fc_full_occ, f_1e2e_full_arr) =
            self.physical.energy_fock_occ(&full_occ, &full_density, None)?;
        let f_1e2e_full = matrix(&f_1e2e_full_arr);
        let f_1e2e_ref = matrix(&self.physical.ri.fock_1e2e_from_occ(
            &self.physical.hcore,
            &retained_state.ref_occ,
            &retained_state.ref_density,
        ));

        let m1_ext_base = retained_state.ref_occ.transpose() * &fc_full_occ;
        let m2_ext_base = frame_ext.transpose() * &fc_full_occ;
        let mut rhs1_base = m1_ext_base.clone();
        rhs1_base.gemm(0.5, &cayley_q.b.transpose(), &m2_ext_base, 1.0);
        let w1_base = &cayley_q.p1 * &rhs1_base;
        let mut w2_base = m2_ext_base.clone();
        w2_base.gemm(-0.5, &cayley_q.b, &w1_base, 1.0);

        let mut g_core_q = Vec::with_capacity(q);
        bipartite_cayley_pullback(&cayley_q, &m1_ext_base, &m2_ext_base, &mut g_core_q);

        // 2. Active-space CCSD(T) adjoints and pullbacks
        let (
            grad_xq_cc,
            mut c_ref_bar,
            c_vir_p_bar,
            mut q_bar,
            eps_nat_bar,
            eps_occ_phys_bar,
            eps_ext_phys_bar,
            cc_2rdms,
        ) = self.closed_shell_cc_adjoints_and_pullback(retained_state, &cayley_q, &full_occ)?;

        // 3. Solve H^core_{qq} z_q = -(g^core_q + grad_xq_cc) by preconditioned CG
        // only when `x[p..]` is stationary for E_core (i.e. `||g_core_q|| < 1e-3`).
        let g_core_norm = g_core_q.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
        let rhs_zq: Vec<f64> = if g_core_norm < 1e-3 {
            g_core_q
                .iter()
                .zip(grad_xq_cc.iter())
                .map(|(&gc, &gcc)| -(gc + gcc))
                .collect()
        } else {
            vec![0.0_f64; q]
        };
        let rhs_norm = rhs_zq.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
        let mut z_q = vec![0.0_f64; q];
        if rhs_norm > 1e-14 && q > 0 {
            let precond = &retained_state.diag_precond[p..];
            if n > 120 {
                for k in 0..q {
                    z_q[k] = rhs_zq[k] / precond[k].max(0.25);
                }
            } else {
                let mut r_cg = rhs_zq.clone();
                let mut z_pre: Vec<f64> = r_cg
                    .iter()
                    .zip(precond.iter())
                    .map(|(&rv, &dv)| rv / dv.max(0.25))
                    .collect();
                let mut p_cg = z_pre.clone();
                let mut rz_old: f64 = r_cg.iter().zip(z_pre.iter()).map(|(&a, &b)| a * b).sum();
                let cg_tol = (1e-6 * rhs_norm).max(1e-9);
                let max_cg_iters = 30;
                for _iter in 0..max_cg_iters {
                    let ap = self.apply_core_hessian_qq(
                        retained_state,
                        &cayley_q,
                        &full_occ,
                        &f_1e2e_full,
                        &m2_ext_base,
                        &rhs1_base,
                        &w1_base,
                        &w2_base,
                        &p_cg,
                    )?;
                    let p_ap: f64 = p_cg.iter().zip(ap.iter()).map(|(&a, &b)| a * b).sum();
                    if p_ap.abs() <= 1e-24 {
                        break;
                    }
                    let alpha = rz_old / p_ap;
                    for k in 0..q {
                        z_q[k] += alpha * p_cg[k];
                        r_cg[k] -= alpha * ap[k];
                    }
                    let res_norm = r_cg.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
                    if res_norm <= cg_tol {
                        break;
                    }
                    for k in 0..q {
                        z_pre[k] = r_cg[k] / precond[k].max(0.25);
                    }
                    let rz_new: f64 = r_cg.iter().zip(z_pre.iter()).map(|(&a, &b)| a * b).sum();
                    let beta = rz_new / rz_old;
                    for k in 0..q {
                        p_cg[k] = z_pre[k] + beta * p_cg[k];
                    }
                    rz_old = rz_new;
                }
            }
        }

        // 4. Form tangent orbitals dot_c_full(z_q) and relaxed density P_z
        let mut dot_b_z = DMatrix::<f64>::zeros(nvir_q, nocc);
        for i in 0..nocc {
            for a_rel in 0..nvir_q {
                dot_b_z[(a_rel, i)] = z_q[i * nvir_q + a_rel];
            }
        }
        let bt_dot_bz = cayley_q.b.transpose() * &dot_b_z;
        let dot_s_z = 0.25 * (&bt_dot_bz + bt_dot_bz.transpose());
        let dot_p1_z = -&cayley_q.p1 * dot_s_z * &cayley_q.p1;
        let dot_u11_z = 2.0 * &dot_p1_z;
        let dot_u21_z = &dot_b_z * &cayley_q.p1 + &cayley_q.b * &dot_p1_z;
        let mut dot_c_full_z = &retained_state.ref_occ * &dot_u11_z;
        if nvir_q > 0 {
            dot_c_full_z.gemm(1.0, &frame_ext, &dot_u21_z, 1.0);
        }

        let mut p_z = Array2::<f64>::zeros((n, n));
        for mu in 0..n {
            for nu in 0..=mu {
                let mut s = 0.0;
                for i in 0..nocc {
                    s += dot_c_full_z[(mu, i)] * full_occ[(nu, i)]
                        + full_occ[(mu, i)] * dot_c_full_z[(nu, i)];
                }
                let val = 2.0 * s;
                p_z[[mu, nu]] = val;
                p_z[[nu, mu]] = val;
            }
        }

        let zeros_ao = Array2::<f64>::zeros((n, n));
        let (dot_fc_full_z, g_xc_z) = if n > 120 {
            (&f_1e2e_full * &dot_c_full_z, Array2::zeros((natoms, 3)))
        } else {
            let dot_f_1e2e_z = matrix(
                &self
                    .physical
                    .ri
                    .fock_1e2e_tangent_from_occ(&full_occ, &dot_c_full_z, &p_z),
            );
            let d_occ_z = 2.0 * &dot_c_full_z;
            let (dot_vxc_c_full_z, vxc_d_occ_z, g_xc_z) = self
                .physical
                .xc_tangent_fock_and_nuclear_gradient(&full_occ, &d_occ_z, self.ao2atom, true)?;
            (
                &f_1e2e_full * &dot_c_full_z
                    + &dot_f_1e2e_z * &full_occ
                    + 0.5 * vxc_d_occ_z
                    + dot_vxc_c_full_z,
                g_xc_z,
            )
        };

        // 5. Adjoint densities P_gap,occ and P_gap,ext from physical HOMO/external gaps
        let mut d_ref_occ = DMatrix::<f64>::zeros(n, nocc);
        let mut p_gap_occ = Array2::<f64>::zeros((n, n));
        let mut pos_cols: Vec<f64> = Vec::new();
        let mut neg_cols: Vec<f64> = Vec::new();
        for i in 0..nocc {
            let w_i = eps_occ_phys_bar[i];
            if w_i == 0.0 {
                continue;
            }
            if w_i > 1e-12 {
                let s = (0.5 * w_i).sqrt();
                for mu in 0..n {
                    pos_cols.push(s * retained_state.ref_occ[(mu, i)]);
                }
            } else if w_i < -1e-12 {
                let s = (-0.5 * w_i).sqrt();
                for mu in 0..n {
                    neg_cols.push(s * retained_state.ref_occ[(mu, i)]);
                }
            }
            for mu in 0..n {
                d_ref_occ[(mu, i)] = 0.5 * w_i * retained_state.ref_occ[(mu, i)];
                for nu in 0..=mu {
                    let val = w_i * retained_state.ref_occ[(mu, i)] * retained_state.ref_occ[(nu, i)];
                    p_gap_occ[[mu, nu]] += val;
                    if mu != nu {
                        p_gap_occ[[nu, mu]] += val;
                    }
                }
            }
        }
        let mut p_gap_ext = Array2::<f64>::zeros((n, n));
        for a_rel in 0..nvir_q {
            let w_a = eps_ext_phys_bar[a_rel];
            if w_a == 0.0 {
                continue;
            }
            let q_col = self.frame.column(n0 + a_rel);
            if w_a > 1e-12 {
                let s = (0.5 * w_a).sqrt();
                for mu in 0..n {
                    pos_cols.push(s * q_col[mu]);
                }
            } else if w_a < -1e-12 {
                let s = (-0.5 * w_a).sqrt();
                for mu in 0..n {
                    neg_cols.push(s * q_col[mu]);
                }
            }
            let f_q_col = &f_1e2e_ref * q_col;
            for mu in 0..n {
                q_bar[(mu, a_rel)] += 2.0 * w_a * f_q_col[mu];
                for nu in 0..=mu {
                    let val = w_a * q_col[mu] * q_col[nu];
                    p_gap_ext[[mu, nu]] += val;
                    if mu != nu {
                        p_gap_ext[[nu, mu]] += val;
                    }
                }
            }
        }
        let p_gap_1e2e = &p_gap_occ + &p_gap_ext;
        let c_gap_pos = DMatrix::from_vec(n, pos_cols.len() / n, pos_cols);
        let c_gap_neg = DMatrix::from_vec(n, neg_cols.len() / n, neg_cols);
        let f_1e2e_gap = matrix(
            &self
                .physical
                .ri
                .fock_1e2e_from_signed_factors(&p_gap_1e2e, &c_gap_pos, &c_gap_neg),
        );
        let (dot_vxc_c_ref, _, g_xc_ref) = if eps_occ_phys_bar.iter().any(|&v| v != 0.0) {
            self.physical.xc_tangent_fock_and_nuclear_gradient(
                &retained_state.ref_occ,
                &d_ref_occ,
                self.ao2atom,
                n <= 120,
            )?
        } else {
            (
                DMatrix::zeros(n, nocc),
                DMatrix::zeros(n, nocc),
                Array2::zeros((natoms, 3)),
            )
        };

        // 6. Accumulate all orbital adjoints into c_ref_bar and q_bar
        if n > 120 {
            let hcore_dm = matrix(&self.physical.hcore);
            let fc_1exc_full = &fc_full_occ + (&hcore_dm - &f_1e2e_full) * &full_occ;
            let fc_1exc_ref =
                &retained_state.fc_ref_occ + (&hcore_dm - &f_1e2e_ref) * &retained_state.ref_occ;
            c_ref_bar = 4.0 * (&fc_1exc_full * cayley_q.u11.transpose() - &fc_1exc_ref);
            q_bar = if nvir_q > 0 {
                4.0 * (&fc_1exc_full * cayley_q.u21.transpose())
            } else {
                DMatrix::zeros(n, 0)
            };
        } else {
            c_ref_bar += 4.0 * (&fc_full_occ * cayley_q.u11.transpose() - &retained_state.fc_ref_occ);
            c_ref_bar += 4.0
                * (&fc_full_occ * dot_u11_z.transpose() + &dot_fc_full_z * cayley_q.u11.transpose());
            for i in 0..nocc {
                let w_i = eps_occ_phys_bar[i];
                if w_i != 0.0 {
                    for mu in 0..n {
                        c_ref_bar[(mu, i)] += 2.0 * w_i * retained_state.fc_ref_occ[(mu, i)];
                    }
                }
            }
            c_ref_bar += 4.0 * (&f_1e2e_gap * &retained_state.ref_occ + dot_vxc_c_ref);

            if nvir_q > 0 {
                q_bar += 4.0 * (&fc_full_occ * cayley_q.u21.transpose());
                q_bar += 4.0
                    * (&fc_full_occ * dot_u21_z.transpose()
                        + &dot_fc_full_z * cayley_q.u21.transpose());
            }
        }

        // 7. Pull back (c_ref_bar, c_vir_p_bar, eps_nat_bar) to native g-xTB anchor via Z-vector
        let mut frame0_bar = DMatrix::<f64>::zeros(n, n0);
        frame0_bar
            .columns_mut(0, nocc)
            .copy_from(&(&c_ref_bar * retained_state.cayley_p.u11.transpose()));
        if nvir_p > 0 {
            let vp_part = &c_ref_bar * retained_state.cayley_p.u21.transpose() + &c_vir_p_bar;
            frame0_bar.columns_mut(nocc, nvir_p).copy_from(&vp_part);
        }
        let e_dm = matrix(self.embedding);
        let c_loc_bar = e_dm.transpose() * frame0_bar;

        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native g-xTB state for analytical response"))?;
        let mut c_deg = matrix(&anchor.coeff[0]);
        canonicalize_degenerate_spin_mos(&mut c_deg, &anchor.emo[0]);
        let c_deg_arr = Array2::from_shape_fn((n0, n0), |(i, j)| c_deg[(i, j)]);

        let (phi_c_nat, phi_eps_nat, phi_fock_opt, mut phi_overlap_opt) = if self.n_frags <= 1 {
            let mut c_deg_bar = c_loc_bar;
            pullback_canonicalize_degenerate_spin_mos(&c_deg, &anchor.emo[0], &mut c_deg_bar);
            if n > 120 {
                let sn = matrix(self.native.overlap()?);
                let gamma = c_deg.transpose() * &c_deg_bar;
                let mut gamma_sym = gamma.clone();
                for p_idx in 0..n0 {
                    for q_idx in 0..n0 {
                        if (p_idx < nocc) == (q_idx < nocc) {
                            gamma_sym[(p_idx, q_idx)] =
                                0.5 * (gamma[(p_idx, q_idx)] + gamma[(q_idx, p_idx)]);
                        }
                    }
                }
                c_deg_bar = &sn * &c_deg * gamma_sym;
            }
            (
                Array2::from_shape_fn((n0, n0), |(i, j)| c_deg_bar[(i, j)]),
                eps_nat_bar,
                None,
                None,
            )
        } else {
            let sn = matrix(self.native.overlap()?);
            let sc = &sn * &c_deg;
            let mut sc_eps = sc.clone();
            for (col, &eps) in anchor.emo[0].iter().enumerate() {
                sc_eps.column_mut(col).scale_mut(eps);
            }
            let fnat = sc_eps * sc.transpose();
            let (atom_frag, _) = gaussian_integrals::covalent_fragments(&self.physical.structure);
            let nat_ao_frag: Vec<usize> = (0..n0)
                .map(|col| {
                    let mut best_r = 0usize;
                    let mut best_v = 0.0_f64;
                    for r in 0..n {
                        let v = self.embedding[[r, col]].abs();
                        if v > best_v {
                            best_v = v;
                            best_r = r;
                        }
                    }
                    atom_frag[self.ao2atom[best_r]]
                })
                .collect();
            let eps_slice = eps_nat_bar.as_slice().unwrap();
            let (c_occ_bar, fnat_occ, sn_occ) = pullback_localize_mo_subspace(
                &c_deg.columns(0, nocc).into_owned(),
                &sn,
                &fnat,
                &nat_ao_frag,
                self.n_frags,
                &self.native_coeff.columns(0, nocc).into_owned(),
                &c_loc_bar.columns(0, nocc).into_owned(),
                &eps_slice[..nocc],
            );
            let (c_vir_bar, fnat_vir, sn_vir) = if nvir_p > 0 {
                pullback_localize_mo_subspace(
                    &c_deg.columns(nocc, nvir_p).into_owned(),
                    &sn,
                    &fnat,
                    &nat_ao_frag,
                    self.n_frags,
                    &self.native_coeff.columns(nocc, nvir_p).into_owned(),
                    &c_loc_bar.columns(nocc, nvir_p).into_owned(),
                    &eps_slice[nocc..],
                )
            } else {
                (
                    DMatrix::zeros(n0, 0),
                    DMatrix::zeros(n0, n0),
                    DMatrix::zeros(n0, n0),
                )
            };
            let mut c_deg_bar = DMatrix::<f64>::zeros(n0, n0);
            c_deg_bar.columns_mut(0, nocc).copy_from(&c_occ_bar);
            if nvir_p > 0 {
                c_deg_bar.columns_mut(nocc, nvir_p).copy_from(&c_vir_bar);
            }
            pullback_canonicalize_degenerate_spin_mos(&c_deg, &anchor.emo[0], &mut c_deg_bar);
            let fnat_tot = fnat_occ + fnat_vir;
            let sn_tot = sn_occ + sn_vir;
            (
                Array2::from_shape_fn((n0, n0), |(i, j)| c_deg_bar[(i, j)]),
                ndarray::Array1::zeros(n0),
                Some(Array2::from_shape_fn((n0, n0), |(i, j)| fnat_tot[(i, j)])),
                Some(Array2::from_shape_fn((n0, n0), |(i, j)| sn_tot[(i, j)])),
            )
        };
        let fock_resp = self.native.fock_response(&anchor.density[0], self.options)?;
        let mut orb_resp =
            crate::xtb::gxtb::orbital_response::ClosedShellOrbitalResponse::from_orbitals(
                fock_resp,
                c_deg_arr,
                anchor.emo[0].clone(),
                nocc,
            )?;
        let cpks_opts = crate::xtb::gxtb::orbital_response::CpksOptions {
            tolerance: 1e-11,
            max_iterations: 200,
            degeneracy_threshold: 1e-6,
            degenerate_policy: crate::xtb::gxtb::orbital_response::DegeneratePolicy::Flag,
        };

        // 8. Fixed-MO XC increment nuclear + quadrature weight + VV10 + q_eff gradient
        let g_xc_inc = if n > 120 {
            self.physical.xc_nuclear_gradient_increment(
                &full_occ,
                &retained_state.ref_occ,
                self.ao2atom,
            )?
        } else {
            self.physical.xc_nuclear_and_param_gradient_increment(
                &full_occ,
                &retained_state.ref_occ,
                self.ao2atom,
            )?
        };

        // 9. Enlarged-basis 1e, external penalty, frame connection, and 2e RI nuclear gradients
        let w_h = if n > 120 {
            &full_density - &retained_state.ref_density
        } else {
            (&full_density - &retained_state.ref_density) + &p_z + &p_gap_1e2e
        };
        let (trial, w_s_pen, q_bar_pen, m_q_bar_pen, grad_r_pen) =
            deriv_integrals::ext_pen_gradient_and_pullback(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.ao2atom,
                self.radial_scales,
                &self.physical.overlap,
                self.embedding,
                &w_h,
            )?;
        let q_bar_arr = Array2::from_shape_fn((n, nvir_q), |(i, j)| q_bar[(i, j)] + q_bar_pen[[i, j]]);
        let w_s_frame = deriv_integrals::external_frame_lagrangian_to_w_s(
            &self.physical.overlap,
            self.embedding,
            &trial,
            &q_bar_arr,
            Some(&m_q_bar_pen),
        );
        let w_s_tot = &w_s_pen + &w_s_frame;
        // Reverse the periodic native-overlap embedding and any active metric
        // regularization before contracting raw enlarged-basis derivatives.
        let w_s_tot = if self.physical.structure.periodic == PeriodicBoundary::None {
            w_s_tot
        } else {
            let (w_raw, w_native) = deriv_integrals::periodic_overlap_pullback(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.embedding,
                &trial,
                self.native.overlap()?,
                &w_s_tot,
            )?;
            if let Some(weight) = &mut phi_overlap_opt {
                *weight += &w_native;
            } else {
                phi_overlap_opt = Some(w_native);
            }
            w_raw
        };
        let (anchor_comp, _anchor_adj) = orb_resp.nuclear_derivative_with_fock_and_overlap(
            &phi_c_nat,
            &phi_eps_nat,
            phi_fock_opt.as_ref(),
            phi_overlap_opt.as_ref(),
            &cpks_opts,
        )?;

        let g_1e_ri = if n > 120 {
            deriv_integrals::one_electron_fixed_gradient(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.ao2atom,
                &w_h,
                &w_s_tot,
            )
        } else {
            let (eri_shells, _) = gaussian_integrals::ri_eri_shells(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.ao2atom,
            )?;
            let j_pairs = vec![
                (full_density.clone(), &full_density * 0.5 + &p_z, 1.0),
                (
                    retained_state.ref_density.clone(),
                    &retained_state.ref_density * (-0.5) + &p_gap_1e2e,
                    1.0,
                ),
            ];
            let k_terms = vec![
                (&full_density + &p_z, 0.25),
                (p_z.clone(), -0.25),
                (&retained_state.ref_density - &p_gap_1e2e, -0.25),
                (p_gap_1e2e.clone(), 0.25),
            ];
            let ri_inp = deriv_integrals::RiFixedInput {
                structure: &self.physical.structure,
                eri_shells: &eri_shells,
                ao2atom: self.ao2atom,
                n,
                natoms,
                omega: wb97mv_xc::WB97M_V_OMEGA,
                p_j: &zeros_ao,
                j_pairs: &j_pairs,
                k_terms: &k_terms,
                cc_2rdms: &cc_2rdms,
                c_sr: wb97mv_xc::WB97M_V_HF_SHORT_RANGE,
                c_lr_diff: wb97mv_xc::WB97M_V_HF_LONG_RANGE
                    - wb97mv_xc::WB97M_V_HF_SHORT_RANGE,
            };
            deriv_integrals::total_fixed_mo_1e_ri_gradient(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.ao2atom,
                n0,
                &w_s_tot,
                &w_h,
                &ri_inp,
            )?
        };

        let g_delta =
            &g_1e_ri + &grad_r_pen + &g_xc_inc + &g_xc_z + &g_xc_ref + &anchor_comp.gradient;
        Ok(g_delta)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_core_hessian_qq_spin(
        &self,
        retained_state: &PreparedRetainedSpinWb97mV,
        cayley_q: &[BipartiteCayleyOcc; 2],
        full_occ: &[DMatrix<f64>; 2],
        f_1e2e_full: &[DMatrix<f64>; 2],
        m2_ext_base: &[DMatrix<f64>; 2],
        rhs1_base: &[DMatrix<f64>; 2],
        w1_base: &[DMatrix<f64>; 2],
        w2_base: &[DMatrix<f64>; 2],
        vq: &[f64],
    ) -> Result<Vec<f64>> {
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let [noa, nob] = self.spin_occ;
        let qa_len = noa * nvir_q;
        let qb_len = nob * nvir_q;
        let q = qa_len + qb_len;
        if vq.len() != q {
            return Err(invalid("invalid vq length in apply_core_hessian_qq_spin"));
        }
        if q == 0 || vq.iter().all(|&v| v == 0.0) {
            return Ok(vec![0.0; q]);
        }
        let (vq_a, vq_b) = vq.split_at(qa_len);
        let vq_spin = [vq_a, vq_b];

        let mut dot_b = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut dot_p1 = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut dot_u11 = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut dot_u21 = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut dot_c_full = [DMatrix::zeros(n, noa), DMatrix::zeros(n, nob)];
        let mut dot_p_full = [Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n))];

        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 || nvir_q == 0 {
                dot_b[s] = DMatrix::zeros(nvir_q, nocc_s);
                dot_p1[s] = DMatrix::zeros(nocc_s, nocc_s);
                dot_u11[s] = DMatrix::zeros(nocc_s, nocc_s);
                dot_u21[s] = DMatrix::zeros(nvir_q, nocc_s);
                continue;
            }
            let mut db = DMatrix::<f64>::zeros(nvir_q, nocc_s);
            for i in 0..nocc_s {
                for a_rel in 0..nvir_q {
                    db[(a_rel, i)] = vq_spin[s][i * nvir_q + a_rel];
                }
            }
            let bt_dot_b = cayley_q[s].b.transpose() * &db;
            let dot_s = 0.25 * (&bt_dot_b + bt_dot_b.transpose());
            let dp1 = -&cayley_q[s].p1 * dot_s * &cayley_q[s].p1;
            let du11 = 2.0 * &dp1;
            let du21 = &db * &cayley_q[s].p1 + &cayley_q[s].b * &dp1;

            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let mut dc = &retained_state.ref_occ[s] * &du11;
            dc.gemm(1.0, &frame_ext, &du21, 1.0);

            for mu in 0..n {
                for nu in 0..=mu {
                    let mut sum = 0.0;
                    for i in 0..nocc_s {
                        sum += dc[(mu, i)] * full_occ[s][(nu, i)]
                            + full_occ[s][(mu, i)] * dc[(nu, i)];
                    }
                    dot_p_full[s][[mu, nu]] = sum;
                    dot_p_full[s][[nu, mu]] = sum;
                }
            }
            dot_b[s] = db;
            dot_p1[s] = dp1;
            dot_u11[s] = du11;
            dot_u21[s] = du21;
            dot_c_full[s] = dc;
        }

        let dot_f_1e2e_arr = self
            .physical
            .ri
            .fock_1e2e_polarized_tangent_from_occ(full_occ, &dot_c_full, &dot_p_full);
        let (dot_vxc_c_full, vxc_d_occ, _) = self
            .physical
            .xc_tangent_fock_and_nuclear_gradient_polarized(full_occ, &dot_c_full, self.ao2atom, false)?;

        let mut out = Vec::with_capacity(q);
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 || nvir_q == 0 {
                continue;
            }
            let dot_f_1e2e = matrix(&dot_f_1e2e_arr[s]);
            let dot_fc_full = &f_1e2e_full[s] * &dot_c_full[s]
                + &dot_f_1e2e * &full_occ[s]
                + &vxc_d_occ[s]
                + &dot_vxc_c_full[s];
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let dot_m1 = retained_state.ref_occ[s].transpose() * &dot_fc_full;
            let dot_m2 = frame_ext.transpose() * &dot_fc_full;
            let dot_rhs1 = &dot_m1
                + 0.5 * (dot_b[s].transpose() * &m2_ext_base[s] + cayley_q[s].b.transpose() * &dot_m2);
            let dot_w1 = &dot_p1[s] * &rhs1_base[s] + &cayley_q[s].p1 * dot_rhs1;
            let dot_w2 = &dot_m2 - 0.5 * (&dot_b[s] * &w1_base[s] + &cayley_q[s].b * &dot_w1);
            for i in 0..nocc_s {
                for a_rel in 0..nvir_q {
                    let mut sum = 0.0;
                    for j in 0..nocc_s {
                        sum += dot_w2[(a_rel, j)] * cayley_q[s].p1[(i, j)]
                            + w2_base[s][(a_rel, j)] * dot_p1[s][(i, j)]
                            - 0.5 * dot_u21[s][(a_rel, j)] * w1_base[s][(i, j)]
                            - 0.5 * cayley_q[s].u21[(a_rel, j)] * dot_w1[(i, j)];
                    }
                    out.push(2.0 * sum);
                }
            }
        }
        Ok(out)
    }

    fn open_shell_cc_adjoints_and_pullback(
        &self,
        retained_state: &PreparedRetainedSpinWb97mV,
        cayley_q: &[BipartiteCayleyOcc; 2],
        full_occ: &[DMatrix<f64>; 2],
    ) -> Result<(
        Vec<f64>,
        [DMatrix<f64>; 2],
        [DMatrix<f64>; 2],
        DMatrix<f64>,
        [ndarray::Array1<f64>; 2],
        [Vec<f64>; 2],
        [Vec<f64>; 2],
        Vec<(Array2<f64>, ndarray::Array4<f64>)>,
    )> {
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let [noa, nob] = self.spin_occ;
        let nvir_p = [n0 - noa, n0 - nob];

        let mut full_occ_bar = [DMatrix::<f64>::zeros(n, noa), DMatrix::<f64>::zeros(n, nob)];
        let mut c_ref_bar = [DMatrix::<f64>::zeros(n, noa), DMatrix::<f64>::zeros(n, nob)];
        let mut c_vir_p_bar = [
            DMatrix::<f64>::zeros(n, nvir_p[0]),
            DMatrix::<f64>::zeros(n, nvir_p[1]),
        ];
        let mut q_bar = DMatrix::<f64>::zeros(n, nvir_q);
        let mut b_bar = [
            DMatrix::<f64>::zeros(nvir_q, noa),
            DMatrix::<f64>::zeros(nvir_q, nob),
        ];
        let mut eps_nat_bar = [
            ndarray::Array1::<f64>::zeros(n0),
            ndarray::Array1::<f64>::zeros(n0),
        ];
        let mut eps_occ_phys_bar = [vec![0.0_f64; noa], vec![0.0_f64; nob]];
        let mut eps_ext_phys_bar = [vec![0.0_f64; nvir_q], vec![0.0_f64; nvir_q]];
        let mut cc_2rdms = Vec::with_capacity(self.n_frags.max(1));

        let n_frags_loop = self.n_frags.max(1);
        for fid in 0..n_frags_loop {
            let (occ_cols, vir_p_cols, vir_q_cols) = if self.n_frags <= 1 {
                (
                    [
                        (0..noa).collect::<Vec<usize>>(),
                        (0..nob).collect::<Vec<usize>>(),
                    ],
                    [
                        (0..nvir_p[0]).collect::<Vec<usize>>(),
                        (0..nvir_p[1]).collect::<Vec<usize>>(),
                    ],
                    (0..nvir_q).collect::<Vec<usize>>(),
                )
            } else {
                let oc = [
                    (0..noa)
                        .filter(|&i| self.spin_occ_frag[0][i] == fid)
                        .collect::<Vec<usize>>(),
                    (0..nob)
                        .filter(|&i| self.spin_occ_frag[1][i] == fid)
                        .collect::<Vec<usize>>(),
                ];
                if oc[0].is_empty() && oc[1].is_empty() {
                    continue;
                }
                let vpc = [
                    (0..nvir_p[0])
                        .filter(|&a| self.spin_vir_p_frag[0][a] == fid)
                        .collect::<Vec<usize>>(),
                    (0..nvir_p[1])
                        .filter(|&a| self.spin_vir_p_frag[1][a] == fid)
                        .collect::<Vec<usize>>(),
                ];
                let vqc: Vec<usize> = (0..nvir_q)
                    .filter(|&a_rel| self.vir_q_frag[a_rel] == fid)
                    .collect();
                (oc, vpc, vqc)
            };

            let mut occ_act: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
            let mut vir_p_act: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
            let mut q_indices: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
            let mut homo_idx = [0usize; 2];

            let fragment_orbitals = (occ_cols[0].len() + vir_p_cols[0].len())
                .max(occ_cols[1].len() + vir_p_cols[1].len())
                + vir_q_cols.len();
            let (max_occ, max_vir_p, max_vir_q) =
                if fragment_orbitals > 28 { (4, 4, 4) } else { (6, 8, 10) };

            for s in 0..2 {
                let nocc_sub = occ_cols[s].len();
                if nocc_sub == 0 {
                    continue;
                }
                let nocc_act_s = nocc_sub.min(max_occ);
                occ_act[s] = occ_cols[s][nocc_sub - nocc_act_s..].to_vec();
                let nvir_p_act_s = vir_p_cols[s].len().min(max_vir_p);
                vir_p_act[s] = vir_p_cols[s][..nvir_p_act_s].to_vec();
                let nvir_q_act_s = vir_q_cols.len().min(max_vir_q);
                homo_idx[s] = *occ_cols[s].last().unwrap_or(&(self.spin_occ[s] - 1));
                q_indices[s] = if vir_q_cols.len() <= nvir_q_act_s {
                    vir_q_cols.to_vec()
                } else {
                    let eps_homo_phys = retained_state.eps_occ_phys[s][homo_idx[s]];
                    let ranked: Vec<(usize, f64)> = vir_q_cols
                        .iter()
                        .map(|&a_rel| {
                            let mut rot_sq = 0.0;
                            for &i in &occ_cols[s] {
                                let b_val = cayley_q[s].b[(a_rel, i)];
                                rot_sq += b_val * b_val;
                            }
                            let gap =
                                (retained_state.eps_ext_phys[s][a_rel] - eps_homo_phys).max(0.5);
                            (a_rel, rot_sq + 1e-6 / gap)
                        })
                        .collect();
                    select_ranked_cc_virtuals(ranked, nvir_q_act_s).0
                };
            }

            let mut mo_spin: [Array2<f64>; 2] = [Array2::zeros((n, 0)), Array2::zeros((n, 0))];
            let mut cc_norm_scales: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
            for s in 0..2 {
                if occ_act[s].is_empty() {
                    continue;
                }
                let no_s = occ_act[s].len();
                let nv_p_s = vir_p_act[s].len();
                let nv_q_s = q_indices[s].len();
                let n_orb_s = no_s + nv_p_s + nv_q_s;
                let mut c_s = Array2::<f64>::zeros((n, n_orb_s));
                for (col, &src_col) in occ_act[s].iter().enumerate() {
                    for r in 0..n {
                        c_s[[r, col]] = full_occ[s][(r, src_col)];
                    }
                }
                for (a, &vp_col) in vir_p_act[s].iter().enumerate() {
                    let col = no_s + a;
                    let frame_col = self.spin_occ[s] + vp_col;
                    for r in 0..n {
                        c_s[[r, col]] = self.spin_frame[s][(r, frame_col)];
                    }
                }
                if nv_q_s > 0 {
                    let q_start = no_s + nv_p_s;
                    let mut q_view = c_s.slice_mut(ndarray::s![.., q_start..q_start + nv_q_s]);
                    selected_cayley_columns(
                        &self.spin_frame[s],
                        &retained_state.ref_occ[s],
                        &full_occ[s],
                        &cayley_q[s].b,
                        &q_indices[s],
                        n0,
                        &mut q_view,
                    );
                }
                if self.physical.structure.periodic != PeriodicBoundary::None {
                    cc_norm_scales[s] = normalize_cc_columns(&mut c_s);
                }
                mo_spin[s] = c_s;
            }

            let [mo_a, mo_b] = mo_spin;
            let [eri_aa, eri_ab, eri_bb] =
                self.physical.ri.transform_mo_eri_spin_pairs([&mo_a, &mo_b]);
            let eri_diag_spin = [&eri_aa, &eri_bb];

            let mut fock_spin: [Array2<f64>; 2] = [Array2::zeros((0, 0)), Array2::zeros((0, 0))];
            for s in 0..2 {
                let no_s = occ_act[s].len();
                let nv_p_s = vir_p_act[s].len();
                let nv_q_s = q_indices[s].len();
                let nv_s = nv_p_s + nv_q_s;
                let n_orb_s = no_s + nv_s;
                let mut fock_mo = Array2::<f64>::zeros((n_orb_s, n_orb_s));
                if no_s > 0 {
                    let _ = eri_diag_spin[s];
                    let eps_homo_nat = retained_state.f_nat_diag[s][homo_idx[s]];
                    let eps_homo_phys = retained_state.eps_occ_phys[s][homo_idx[s]];
                    for (i, &src_i) in occ_act[s].iter().enumerate() {
                        fock_mo[[i, i]] = retained_state.f_nat_diag[s][src_i];
                    }
                    for (a, &vp_a) in vir_p_act[s].iter().enumerate() {
                        let orb_idx = no_s + a;
                        let nat_idx = self.spin_occ[s] + vp_a;
                        fock_mo[[orb_idx, orb_idx]] = retained_state.f_nat_diag[s][nat_idx];
                    }
                    for (col, &a_rel) in q_indices[s].iter().enumerate() {
                        let a = nv_p_s + col;
                        let orb_idx = no_s + a;
                        let phys_gap =
                            (retained_state.eps_ext_phys[s][a_rel] - eps_homo_phys).max(0.5);
                        fock_mo[[orb_idx, orb_idx]] = eps_homo_nat + phys_gap;
                    }
                }
                fock_spin[s] = fock_mo;
            }

            let [fock_a, fock_b] = fock_spin;
            let noa_in = occ_act[0].len();
            let nob_in = occ_act[1].len();
            let opts = ccsd::RccsdOptions {
                max_cycles: 4,
                conv_tol: 2e-4,
                conv_tol_normt: 5e-3,
                iterative_damping: 0.85,
                level_shift: 0.08,
                compute_diagnostics: false,
                ..Default::default()
            };
            let part = tb_wgxtb::cc_gradient::UccPartition {
                noa: noa_in,
                nob: nob_in,
                nvp_a: vir_p_act[0].len(),
                nvq_a: q_indices[0].len(),
                nvp_b: vir_p_act[1].len(),
                nvq_b: q_indices[1].len(),
                n_unpaired_sub: occ_cols[0].len().saturating_sub(occ_cols[1].len()),
            };
            let (_, _, ucc_adj) = tb_wgxtb::cc_gradient::ucc_adjoints_unrolled(
                &fock_a,
                &fock_b,
                &eri_aa,
                &eri_ab,
                &eri_bb,
                part,
                opts,
                retained_state.native_energy,
                tb_wgxtb::cc_gradient::CcModelWeights::default(),
            )?;

            let eri_aa_bar = ucc_adj.d_eri_aa;
            let eri_ab_bar = ucc_adj.d_eri_ab;
            let eri_bb_bar = ucc_adj.d_eri_bb;

            for s in 0..2 {
                if occ_act[s].is_empty() {
                    continue;
                }
                let d_fock_s = if s == 0 {
                    &ucc_adj.d_fock_a
                } else {
                    &ucc_adj.d_fock_b
                };
                let no_s = occ_act[s].len();
                let nv_p_s = vir_p_act[s].len();
                let eps_homo_phys = retained_state.eps_occ_phys[s][homo_idx[s]];
                for (i, &src_i) in occ_act[s].iter().enumerate() {
                    let df = d_fock_s[[i, i]];
                    eps_nat_bar[s][src_i] += df;
                }
                for (a, &vp_a) in vir_p_act[s].iter().enumerate() {
                    let orb_idx = no_s + a;
                    let df = d_fock_s[[orb_idx, orb_idx]];
                    eps_nat_bar[s][self.spin_occ[s] + vp_a] += df;
                }
                for (col, &a_rel) in q_indices[s].iter().enumerate() {
                    let a = nv_p_s + col;
                    let orb_idx = no_s + a;
                    let df = d_fock_s[[orb_idx, orb_idx]];
                    eps_nat_bar[s][homo_idx[s]] += df;
                    if retained_state.eps_ext_phys[s][a_rel] - eps_homo_phys > 0.5 {
                        eps_ext_phys_bar[s][a_rel] += df;
                        eps_occ_phys_bar[s][homo_idx[s]] -= df;
                    }
                }
            }

            let m_a = mo_a.ncols();
            let m_b = mo_b.ncols();
            let mp_a = m_a * (m_a + 1) / 2;
            let mp_b = m_b * (m_b + 1) / 2;
            let naux = self.physical.ri.naux_full;
            let l_a = self.physical.ri.project_active_mo_pairs(&mo_a);
            let l_b = self.physical.ri.project_active_mo_pairs(&mo_b);

            let mut l_a_bar = Array2::<f64>::zeros((mp_a, naux));
            if mp_a > 0 && naux > 0 {
                let eri_aa_sym = &eri_aa_bar + &eri_aa_bar.t();
                ndarray::linalg::general_mat_mul(1.0, &eri_aa_sym, &l_a, 0.0, &mut l_a_bar);
                if mp_b > 0 {
                    ndarray::linalg::general_mat_mul(1.0, &eri_ab_bar, &l_b, 1.0, &mut l_a_bar);
                }
            }
            let mut l_b_bar = Array2::<f64>::zeros((mp_b, naux));
            if mp_b > 0 && naux > 0 {
                let eri_bb_sym = &eri_bb_bar + &eri_bb_bar.t();
                ndarray::linalg::general_mat_mul(1.0, &eri_bb_sym, &l_b, 0.0, &mut l_b_bar);
                if mp_a > 0 {
                    ndarray::linalg::general_mat_mul(1.0, &eri_ab_bar.t(), &l_a, 1.0, &mut l_b_bar);
                }
            }
            let mut mo_a_bar = self.physical.ri.pullback_active_mo_pairs(&mo_a, &l_a_bar);
            let mut mo_b_bar = self.physical.ri.pullback_active_mo_pairs(&mo_b, &l_b_bar);
            pullback_cc_column_normalization(&mo_a, &cc_norm_scales[0], &mut mo_a_bar);
            pullback_cc_column_normalization(&mo_b, &cc_norm_scales[1], &mut mo_b_bar);
            let mo_bars = [&mo_a_bar, &mo_b_bar];

            for s in 0..2 {
                if occ_act[s].is_empty() {
                    continue;
                }
                let no_s = occ_act[s].len();
                let nv_p_s = vir_p_act[s].len();
                let nocc_s = self.spin_occ[s];
                let mb = mo_bars[s];
                for (col, &src_col) in occ_act[s].iter().enumerate() {
                    for r in 0..n {
                        full_occ_bar[s][(r, src_col)] += mb[[r, col]];
                    }
                }
                for (col, &vp_col) in vir_p_act[s].iter().enumerate() {
                    for r in 0..n {
                        c_vir_p_bar[s][(r, vp_col)] += mb[[r, no_s + col]];
                    }
                }
                for (col, &q_rel) in q_indices[s].iter().enumerate() {
                    let act_col = no_s + nv_p_s + col;
                    for r in 0..n {
                        let bar_v = mb[[r, act_col]];
                        q_bar[(r, q_rel)] += bar_v;
                        for i in 0..nocc_s {
                            let b_qi = cayley_q[s].b[(q_rel, i)];
                            full_occ_bar[s][(r, i)] -= 0.5 * b_qi * bar_v;
                            c_ref_bar[s][(r, i)] -= 0.5 * b_qi * bar_v;
                            b_bar[s][(q_rel, i)] -=
                                0.5 * (full_occ[s][(r, i)] + retained_state.ref_occ[s][(r, i)]) * bar_v;
                        }
                    }
                }
            }

            let m_tot = m_a + m_b;
            if m_tot > 0 {
                let mut mo_comb = Array2::<f64>::zeros((n, m_tot));
                for r in 0..n {
                    for c in 0..m_a {
                        mo_comb[[r, c]] = mo_a[[r, c]];
                    }
                    for c in 0..m_b {
                        mo_comb[[r, m_a + c]] = mo_b[[r, c]];
                    }
                }
                let mut d_g_sym = ndarray::Array4::<f64>::zeros((m_tot, m_tot, m_tot, m_tot));
                for p in 0..m_a {
                    for q in 0..=p {
                        let pq = p * (p + 1) / 2 + q;
                        let inv_pq = if p == q { 1.0 } else { 0.5 };
                        for r in 0..m_a {
                            for s in 0..=r {
                                let rs = r * (r + 1) / 2 + s;
                                let inv_rs = if r == s { 1.0 } else { 0.5 };
                                let v = 0.5 * (eri_aa_bar[[pq, rs]] + eri_aa_bar[[rs, pq]]) * inv_pq * inv_rs;
                                d_g_sym[[p, q, r, s]] = v;
                                d_g_sym[[q, p, r, s]] = v;
                                d_g_sym[[p, q, s, r]] = v;
                                d_g_sym[[q, p, s, r]] = v;
                            }
                        }
                        for r in 0..m_b {
                            for s in 0..=r {
                                let rs = r * (r + 1) / 2 + s;
                                let inv_rs = if r == s { 1.0 } else { 0.5 };
                                let v = 0.5 * eri_ab_bar[[pq, rs]] * inv_pq * inv_rs;
                                let (rb, sb) = (m_a + r, m_a + s);
                                d_g_sym[[p, q, rb, sb]] = v;
                                d_g_sym[[q, p, rb, sb]] = v;
                                d_g_sym[[p, q, sb, rb]] = v;
                                d_g_sym[[q, p, sb, rb]] = v;
                                d_g_sym[[rb, sb, p, q]] = v;
                                d_g_sym[[sb, rb, p, q]] = v;
                                d_g_sym[[rb, sb, q, p]] = v;
                                d_g_sym[[sb, rb, q, p]] = v;
                            }
                        }
                    }
                }
                for p in 0..m_b {
                    for q in 0..=p {
                        let pq = p * (p + 1) / 2 + q;
                        let inv_pq = if p == q { 1.0 } else { 0.5 };
                        let (pb, qb) = (m_a + p, m_a + q);
                        for r in 0..m_b {
                            for s in 0..=r {
                                let rs = r * (r + 1) / 2 + s;
                                let inv_rs = if r == s { 1.0 } else { 0.5 };
                                let v = 0.5 * (eri_bb_bar[[pq, rs]] + eri_bb_bar[[rs, pq]]) * inv_pq * inv_rs;
                                let (rb, sb) = (m_a + r, m_a + s);
                                d_g_sym[[pb, qb, rb, sb]] = v;
                                d_g_sym[[qb, pb, rb, sb]] = v;
                                d_g_sym[[pb, qb, sb, rb]] = v;
                                d_g_sym[[qb, pb, sb, rb]] = v;
                            }
                        }
                    }
                }
                cc_2rdms.push((mo_comb, d_g_sym));
            }
        }

        let mut grad_xq_cc = Vec::with_capacity((noa + nob) * nvir_q);
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 {
                continue;
            }
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            c_ref_bar[s].gemm(1.0, &full_occ_bar[s], &cayley_q[s].u11.transpose(), 1.0);
            if nvir_q > 0 {
                q_bar.gemm(1.0, &full_occ_bar[s], &cayley_q[s].u21.transpose(), 1.0);
                let m1_cc = retained_state.ref_occ[s].transpose() * &full_occ_bar[s];
                let m2_cc = frame_ext.transpose() * &full_occ_bar[s];
                let offset = grad_xq_cc.len();
                bipartite_cayley_pullback_scaled(&cayley_q[s], &m1_cc, &m2_cc, 1.0, &mut grad_xq_cc);
                for i in 0..nocc_s {
                    for a_rel in 0..nvir_q {
                        grad_xq_cc[offset + i * nvir_q + a_rel] += b_bar[s][(a_rel, i)];
                    }
                }
            }
        }

        Ok((
            grad_xq_cc,
            c_ref_bar,
            c_vir_p_bar,
            q_bar,
            eps_nat_bar,
            eps_occ_phys_bar,
            eps_ext_phys_bar,
            cc_2rdms,
        ))
    }

    /// Evaluate the complete analytical nuclear gradient of
    /// $\Delta E_{\text{wgxtb}}(\mathbf{R}) = E_{\text{wgxtb}}(\mathbf{R}) - E_{\text{g-xTB}}(\mathbf{R})$
    /// at chart coordinates `x` for an open-shell (`nspin == 2`) molecule (`n_frags >= 1`), with zero finite differences.
    pub fn analytical_open_shell_delta_nuclear_gradient(
        &self,
        x: &[f64],
    ) -> Result<Array2<f64>> {
        let natoms = self.physical.structure.natoms;
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let [noa, nob] = self.spin_occ;
        let nvir_p = [n0 - noa, n0 - nob];
        let p = self.retained_dimension();
        let q = self.external_dimension();
        if natoms <= 1 || n == 0 || noa == 0 {
            return Ok(Array2::zeros((natoms, 3)));
        }
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates for analytical_open_shell_delta_nuclear_gradient"));
        }

        if self
            .spin_retained_cache
            .borrow()
            .as_ref()
            .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
        {
            let retained_state = self.prepare_retained_spin(&x[..p])?;
            *self.spin_retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        }
        let cache_borrow = self.spin_retained_cache.borrow();
        let retained_state = &cache_borrow.as_ref().unwrap().1;

        let qa_len = noa * nvir_q;
        let (xq_a, xq_b) = x[p..].split_at(qa_len);
        let cayley_q = [
            bipartite_cayley_occ(noa, nvir_q, xq_a)?,
            bipartite_cayley_occ(nob, nvir_q, xq_b)?,
        ];
        let mut full_occ = [DMatrix::zeros(n, noa), DMatrix::zeros(n, nob)];
        let mut full_spin_density = [Array2::zeros((n, n)), Array2::zeros((n, n))];
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 {
                continue;
            }
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let mut fo = &retained_state.ref_occ[s] * &cayley_q[s].u11;
            if nvir_q > 0 {
                fo.gemm(1.0, &frame_ext, &cayley_q[s].u21, 1.0);
            }
            full_spin_density[s] = spin_density(&fo, nocc_s);
            full_occ[s] = fo;
        }

        // 1. Core energy/Fock at C_full and C_ref
        let (_, _, fc_full_occ, f_1e2e_full_arr) = self
            .physical
            .energy_fock_occ_polarized(&full_occ, &full_spin_density, None)?;
        let f_1e2e_full = [matrix(&f_1e2e_full_arr[0]), matrix(&f_1e2e_full_arr[1])];
        let f_1e2e_ref_arr = self.physical.ri.fock_1e2e_polarized_from_occ(
            &self.physical.hcore,
            &retained_state.ref_occ,
            &retained_state.ref_density,
        );
        let f_1e2e_ref = [matrix(&f_1e2e_ref_arr[0]), matrix(&f_1e2e_ref_arr[1])];

        let mut m2_ext_base = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut rhs1_base = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut w1_base = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut w2_base = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut g_core_q = Vec::with_capacity(q);
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 || nvir_q == 0 {
                continue;
            }
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let m1_ext = retained_state.ref_occ[s].transpose() * &fc_full_occ[s];
            let m2_ext = frame_ext.transpose() * &fc_full_occ[s];
            let mut r1 = m1_ext.clone();
            r1.gemm(0.5, &cayley_q[s].b.transpose(), &m2_ext, 1.0);
            let w1 = &cayley_q[s].p1 * &r1;
            let mut w2 = m2_ext.clone();
            w2.gemm(-0.5, &cayley_q[s].b, &w1, 1.0);
            bipartite_cayley_pullback_scaled(&cayley_q[s], &m1_ext, &m2_ext, 2.0, &mut g_core_q);
            m2_ext_base[s] = m2_ext;
            rhs1_base[s] = r1;
            w1_base[s] = w1;
            w2_base[s] = w2;
        }

        // 2. Active-space UCCSD(T) adjoints and pullbacks
        let (
            grad_xq_cc,
            mut c_ref_bar,
            c_vir_p_bar,
            mut q_bar,
            eps_nat_bar,
            eps_occ_phys_bar,
            eps_ext_phys_bar,
            cc_2rdms,
        ) = self.open_shell_cc_adjoints_and_pullback(retained_state, &cayley_q, &full_occ)?;

        // 3. Solve H^core_{qq} z_q = -(g^core_q + grad_xq_cc) by preconditioned CG
        // only when `x[p..]` is stationary for E_core (i.e. `||g_core_q|| < 1e-3`).
        let g_core_norm = g_core_q.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
        let rhs_zq: Vec<f64> = if g_core_norm < 1e-3 {
            g_core_q
                .iter()
                .zip(grad_xq_cc.iter())
                .map(|(&gc, &gcc)| -(gc + gcc))
                .collect()
        } else {
            vec![0.0_f64; q]
        };
        let rhs_norm = rhs_zq.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
        let mut z_q = vec![0.0_f64; q];
        if rhs_norm > 1e-14 && q > 0 {
            let precond = &retained_state.diag_precond[p..];
            let mut r_cg = rhs_zq.clone();
            let mut z_pre: Vec<f64> = r_cg
                .iter()
                .zip(precond.iter())
                .map(|(&rv, &dv)| rv / dv.max(0.25))
                .collect();
            let mut p_cg = z_pre.clone();
            let mut rz_old: f64 = r_cg.iter().zip(z_pre.iter()).map(|(&a, &b)| a * b).sum();
            let cg_tol = if n > 200 {
                (1e-2 * rhs_norm).max(1e-5)
            } else {
                (1e-6 * rhs_norm).max(1e-9)
            };
            let max_cg_iters = if n > 200 { 1 } else { 30 };
            for _iter in 0..max_cg_iters {
                let ap = self.apply_core_hessian_qq_spin(
                    retained_state,
                    &cayley_q,
                    &full_occ,
                    &f_1e2e_full,
                    &m2_ext_base,
                    &rhs1_base,
                    &w1_base,
                    &w2_base,
                    &p_cg,
                )?;
                let p_ap: f64 = p_cg.iter().zip(ap.iter()).map(|(&a, &b)| a * b).sum();
                if p_ap.abs() <= 1e-24 {
                    break;
                }
                let alpha = rz_old / p_ap;
                for k in 0..q {
                    z_q[k] += alpha * p_cg[k];
                    r_cg[k] -= alpha * ap[k];
                }
                let res_norm = r_cg.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
                if res_norm <= cg_tol {
                    break;
                }
                for k in 0..q {
                    z_pre[k] = r_cg[k] / precond[k].max(0.25);
                }
                let rz_new: f64 = r_cg.iter().zip(z_pre.iter()).map(|(&a, &b)| a * b).sum();
                let beta = rz_new / rz_old;
                for k in 0..q {
                    p_cg[k] = z_pre[k] + beta * p_cg[k];
                }
                rz_old = rz_new;
            }
        }

        // 4. Form tangent orbitals dot_c_full(z_q) and relaxed spin densities P_z
        let (zq_a, zq_b) = z_q.split_at(qa_len);
        let zq_spin = [zq_a, zq_b];
        let mut dot_u11_z = [DMatrix::zeros(noa, noa), DMatrix::zeros(nob, nob)];
        let mut dot_u21_z = [DMatrix::zeros(nvir_q, noa), DMatrix::zeros(nvir_q, nob)];
        let mut dot_c_full_z = [DMatrix::zeros(n, noa), DMatrix::zeros(n, nob)];
        let mut p_z = [Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n))];
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 || nvir_q == 0 {
                continue;
            }
            let mut db = DMatrix::<f64>::zeros(nvir_q, nocc_s);
            for i in 0..nocc_s {
                for a_rel in 0..nvir_q {
                    db[(a_rel, i)] = zq_spin[s][i * nvir_q + a_rel];
                }
            }
            let bt_dot_bz = cayley_q[s].b.transpose() * &db;
            let dot_s_z = 0.25 * (&bt_dot_bz + bt_dot_bz.transpose());
            let dp1 = -&cayley_q[s].p1 * dot_s_z * &cayley_q[s].p1;
            let du11 = 2.0 * &dp1;
            let du21 = &db * &cayley_q[s].p1 + &cayley_q[s].b * &dp1;
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let mut dc = &retained_state.ref_occ[s] * &du11;
            dc.gemm(1.0, &frame_ext, &du21, 1.0);
            for mu in 0..n {
                for nu in 0..=mu {
                    let mut sum = 0.0;
                    for i in 0..nocc_s {
                        sum += dc[(mu, i)] * full_occ[s][(nu, i)]
                            + full_occ[s][(mu, i)] * dc[(nu, i)];
                    }
                    p_z[s][[mu, nu]] = sum;
                    p_z[s][[nu, mu]] = sum;
                }
            }
            dot_u11_z[s] = du11;
            dot_u21_z[s] = du21;
            dot_c_full_z[s] = dc;
        }

        let zeros_ao = Array2::<f64>::zeros((n, n));
        let dot_f_1e2e_z_arr = self
            .physical
            .ri
            .fock_1e2e_polarized_tangent_from_occ(&full_occ, &dot_c_full_z, &p_z);
        let (dot_vxc_c_full_z, vxc_d_occ_z, g_xc_z) = self
            .physical
            .xc_tangent_fock_and_nuclear_gradient_polarized(&full_occ, &dot_c_full_z, self.ao2atom, true)?;
        let dot_fc_full_z: [DMatrix<f64>; 2] = std::array::from_fn(|s| {
            &f_1e2e_full[s] * &dot_c_full_z[s]
                + matrix(&dot_f_1e2e_z_arr[s]) * &full_occ[s]
                + &vxc_d_occ_z[s]
                + &dot_vxc_c_full_z[s]
        });

        // 5. Adjoint densities P_gap,occ and P_gap,ext from physical HOMO/external gaps
        let mut d_ref_occ = [DMatrix::<f64>::zeros(n, noa), DMatrix::<f64>::zeros(n, nob)];
        let mut p_gap_occ = [Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n))];
        let mut p_gap_ext = [Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n))];
        let mut pos_cols = [Vec::<f64>::new(), Vec::<f64>::new()];
        let mut neg_cols = [Vec::<f64>::new(), Vec::<f64>::new()];
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            for i in 0..nocc_s {
                let w_i = eps_occ_phys_bar[s][i];
                if w_i == 0.0 {
                    continue;
                }
                if w_i > 1e-12 {
                    let sc = w_i.sqrt();
                    for mu in 0..n {
                        pos_cols[s].push(sc * retained_state.ref_occ[s][(mu, i)]);
                    }
                } else if w_i < -1e-12 {
                    let sc = (-w_i).sqrt();
                    for mu in 0..n {
                        neg_cols[s].push(sc * retained_state.ref_occ[s][(mu, i)]);
                    }
                }
                for mu in 0..n {
                    d_ref_occ[s][(mu, i)] = 0.5 * w_i * retained_state.ref_occ[s][(mu, i)];
                    for nu in 0..=mu {
                        let val = w_i
                            * retained_state.ref_occ[s][(mu, i)]
                            * retained_state.ref_occ[s][(nu, i)];
                        p_gap_occ[s][[mu, nu]] += val;
                        if mu != nu {
                            p_gap_occ[s][[nu, mu]] += val;
                        }
                    }
                }
            }
            for a_rel in 0..nvir_q {
                let w_a = eps_ext_phys_bar[s][a_rel];
                if w_a == 0.0 {
                    continue;
                }
                let q_col = self.spin_frame[s].column(n0 + a_rel);
                if w_a > 1e-12 {
                    let sc = w_a.sqrt();
                    for mu in 0..n {
                        pos_cols[s].push(sc * q_col[mu]);
                    }
                } else if w_a < -1e-12 {
                    let sc = (-w_a).sqrt();
                    for mu in 0..n {
                        neg_cols[s].push(sc * q_col[mu]);
                    }
                }
                let f_q_col = &f_1e2e_ref[s] * q_col;
                for mu in 0..n {
                    q_bar[(mu, a_rel)] += 2.0 * w_a * f_q_col[mu];
                    for nu in 0..=mu {
                        let val = w_a * q_col[mu] * q_col[nu];
                        p_gap_ext[s][[mu, nu]] += val;
                        if mu != nu {
                            p_gap_ext[s][[nu, mu]] += val;
                        }
                    }
                }
            }
        }
        let p_gap_1e2e = [
            &p_gap_occ[0] + &p_gap_ext[0],
            &p_gap_occ[1] + &p_gap_ext[1],
        ];
        let c_gap_pos = [
            DMatrix::from_vec(n, pos_cols[0].len() / n, std::mem::take(&mut pos_cols[0])),
            DMatrix::from_vec(n, pos_cols[1].len() / n, std::mem::take(&mut pos_cols[1])),
        ];
        let c_gap_neg = [
            DMatrix::from_vec(n, neg_cols[0].len() / n, std::mem::take(&mut neg_cols[0])),
            DMatrix::from_vec(n, neg_cols[1].len() / n, std::mem::take(&mut neg_cols[1])),
        ];
        let f_1e2e_gap_arr = self
            .physical
            .ri
            .fock_1e2e_polarized_from_signed_factors(&p_gap_1e2e, &c_gap_pos, &c_gap_neg);
        let (dot_vxc_c_ref, _, g_xc_ref) = if eps_occ_phys_bar
            .iter()
            .any(|v| v.iter().any(|&w| w != 0.0))
        {
            self.physical.xc_tangent_fock_and_nuclear_gradient_polarized(
                &retained_state.ref_occ,
                &d_ref_occ,
                self.ao2atom,
                true,
            )?
        } else {
            (
                [DMatrix::zeros(n, noa), DMatrix::zeros(n, nob)],
                [DMatrix::zeros(n, noa), DMatrix::zeros(n, nob)],
                Array2::zeros((natoms, 3)),
            )
        };

        // 6. Accumulate all orbital adjoints into c_ref_bar and q_bar
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 {
                continue;
            }
            c_ref_bar[s] +=
                2.0 * (&fc_full_occ[s] * cayley_q[s].u11.transpose() - &retained_state.fc_ref_occ[s]);
            c_ref_bar[s] += 2.0
                * (&fc_full_occ[s] * dot_u11_z[s].transpose()
                    + &dot_fc_full_z[s] * cayley_q[s].u11.transpose());
            for i in 0..nocc_s {
                let w_i = eps_occ_phys_bar[s][i];
                if w_i != 0.0 {
                    for mu in 0..n {
                        c_ref_bar[s][(mu, i)] += 2.0 * w_i * retained_state.fc_ref_occ[s][(mu, i)];
                    }
                }
            }
            c_ref_bar[s] +=
                2.0 * (matrix(&f_1e2e_gap_arr[s]) * &retained_state.ref_occ[s] + &dot_vxc_c_ref[s]);
            if nvir_q > 0 {
                q_bar += 2.0 * (&fc_full_occ[s] * cayley_q[s].u21.transpose());
                q_bar += 2.0
                    * (&fc_full_occ[s] * dot_u21_z[s].transpose()
                        + &dot_fc_full_z[s] * cayley_q[s].u21.transpose());
            }
        }

        // 7. Pull back (c_ref_bar, c_vir_p_bar, eps_nat_bar) to native g-xTB anchor via unrestricted Z-vector
        let e_dm = matrix(self.embedding);
        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native g-xTB state for analytical response"))?;
        let sn = matrix(self.native.overlap()?);
        let (atom_frag, _) = gaussian_integrals::covalent_fragments(&self.physical.structure);
        let nat_ao_frag: Vec<usize> = (0..n0)
            .map(|col| {
                let mut best_r = 0usize;
                let mut best_v = 0.0_f64;
                for r in 0..n {
                    let v = self.embedding[[r, col]].abs();
                    if v > best_v {
                        best_v = v;
                        best_r = r;
                    }
                }
                atom_frag[self.ao2atom[best_r]]
            })
            .collect();

        let mut c_deg_arr = [Array2::zeros((n0, n0)), Array2::zeros((n0, n0))];
        let mut phi_c_deg = [Array2::zeros((n0, n0)), Array2::zeros((n0, n0))];
        let mut phi_eps_deg = [ndarray::Array1::zeros(n0), ndarray::Array1::zeros(n0)];
        let mut phi_fock_deg = [Array2::zeros((n0, n0)), Array2::zeros((n0, n0))];
        let mut sn_bar_tot = DMatrix::<f64>::zeros(n0, n0);

        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            let nvir_ps = nvir_p[s];
            let mut frame0_bar = DMatrix::<f64>::zeros(n, n0);
            if nocc_s > 0 {
                frame0_bar
                    .columns_mut(0, nocc_s)
                    .copy_from(&(&c_ref_bar[s] * retained_state.cayley_p[s].u11.transpose()));
                if nvir_ps > 0 {
                    let vp_part =
                        &c_ref_bar[s] * retained_state.cayley_p[s].u21.transpose() + &c_vir_p_bar[s];
                    frame0_bar.columns_mut(nocc_s, nvir_ps).copy_from(&vp_part);
                }
            } else if nvir_ps > 0 {
                frame0_bar.columns_mut(0, nvir_ps).copy_from(&c_vir_p_bar[s]);
            }
            let c_loc_bar = e_dm.transpose() * frame0_bar;

            let mut c_deg = matrix(&anchor.coeff[s]);
            if anchor.emo.len() == 2 {
                canonicalize_degenerate_spin_mos(&mut c_deg, &anchor.emo[s]);
            }
            c_deg_arr[s] = Array2::from_shape_fn((n0, n0), |(i, j)| c_deg[(i, j)]);

            if self.n_frags <= 1 {
                let mut c_deg_bar = c_loc_bar;
                pullback_canonicalize_degenerate_spin_mos(&c_deg, &anchor.emo[s], &mut c_deg_bar);
                phi_c_deg[s] = Array2::from_shape_fn((n0, n0), |(i, j)| c_deg_bar[(i, j)]);
                phi_eps_deg[s] = eps_nat_bar[s].clone();
            } else {
                let sc = &sn * &c_deg;
                let mut sc_eps = sc.clone();
                for (col, &eps) in anchor.emo[s].iter().enumerate() {
                    sc_eps.column_mut(col).scale_mut(eps);
                }
                let fnat = sc_eps * sc.transpose();
                let eps_slice = eps_nat_bar[s].as_slice().unwrap();
                let (c_occ_bar, fnat_occ, sn_occ) = if nocc_s > 0 {
                    pullback_localize_mo_subspace(
                        &c_deg.columns(0, nocc_s).into_owned(),
                        &sn,
                        &fnat,
                        &nat_ao_frag,
                        self.n_frags,
                        &self.spin_native_coeff[s].columns(0, nocc_s).into_owned(),
                        &c_loc_bar.columns(0, nocc_s).into_owned(),
                        &eps_slice[..nocc_s],
                    )
                } else {
                    (
                        DMatrix::zeros(n0, 0),
                        DMatrix::zeros(n0, n0),
                        DMatrix::zeros(n0, n0),
                    )
                };
                let (c_vir_bar, fnat_vir, sn_vir) = if nvir_ps > 0 {
                    pullback_localize_mo_subspace(
                        &c_deg.columns(nocc_s, nvir_ps).into_owned(),
                        &sn,
                        &fnat,
                        &nat_ao_frag,
                        self.n_frags,
                        &self.spin_native_coeff[s].columns(nocc_s, nvir_ps).into_owned(),
                        &c_loc_bar.columns(nocc_s, nvir_ps).into_owned(),
                        &eps_slice[nocc_s..],
                    )
                } else {
                    (
                        DMatrix::zeros(n0, 0),
                        DMatrix::zeros(n0, n0),
                        DMatrix::zeros(n0, n0),
                    )
                };
                let mut c_deg_bar = DMatrix::<f64>::zeros(n0, n0);
                if nocc_s > 0 {
                    c_deg_bar.columns_mut(0, nocc_s).copy_from(&c_occ_bar);
                }
                if nvir_ps > 0 {
                    c_deg_bar.columns_mut(nocc_s, nvir_ps).copy_from(&c_vir_bar);
                }
                pullback_canonicalize_degenerate_spin_mos(&c_deg, &anchor.emo[s], &mut c_deg_bar);
                phi_c_deg[s] = Array2::from_shape_fn((n0, n0), |(i, j)| c_deg_bar[(i, j)]);
                let fnat_tot = fnat_occ + fnat_vir;
                phi_fock_deg[s] = Array2::from_shape_fn((n0, n0), |(i, j)| fnat_tot[(i, j)]);
                sn_bar_tot += sn_occ + sn_vir;
            }
        }

        let fock_resp = self
            .native
            .unrestricted_fock_response(&[anchor.density[0].clone(), anchor.density[1].clone()], self.options)?;
        let mut orb_resp =
            crate::xtb::gxtb::orbital_response::UnrestrictedOrbitalResponse::from_orbitals(
                fock_resp,
                c_deg_arr,
                [anchor.emo[0].clone(), anchor.emo[1].clone()],
                [noa, nob],
            )?;
        let cpks_opts = crate::xtb::gxtb::orbital_response::CpksOptions {
            tolerance: 1e-11,
            max_iterations: 200,
            degeneracy_threshold: 1e-6,
            degenerate_policy: crate::xtb::gxtb::orbital_response::DegeneratePolicy::Flag,
        };
        let mut phi_overlap_opt = if self.n_frags > 1 {
            Some(Array2::from_shape_fn((n0, n0), |(i, j)| sn_bar_tot[(i, j)]))
        } else {
            None
        };

        // 8. Fixed-MO polarized XC increment nuclear + quadrature weight + VV10 + q_eff gradient
        let g_xc_inc = self.physical.xc_nuclear_and_param_gradient_increment_polarized(
            &full_occ,
            &retained_state.ref_occ,
            self.ao2atom,
        )?;

        // 9. Enlarged-basis 1e, external penalty, frame connection, and 2e RI nuclear gradients
        let full_tot = &full_spin_density[0] + &full_spin_density[1];
        let ref_tot = &retained_state.ref_density[0] + &retained_state.ref_density[1];
        let p_z_tot = &p_z[0] + &p_z[1];
        let p_gap_tot = &p_gap_1e2e[0] + &p_gap_1e2e[1];
        let w_h = (&full_tot - &ref_tot) + &p_z_tot + &p_gap_tot;
        let (trial, w_s_pen, q_bar_pen, m_q_bar_pen, grad_r_pen) =
            deriv_integrals::ext_pen_gradient_and_pullback(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.ao2atom,
                self.radial_scales,
                &self.physical.overlap,
                self.embedding,
                &w_h,
            )?;
        let q_bar_arr = Array2::from_shape_fn((n, nvir_q), |(i, j)| q_bar[(i, j)] + q_bar_pen[[i, j]]);
        let w_s_frame = deriv_integrals::external_frame_lagrangian_to_w_s(
            &self.physical.overlap,
            self.embedding,
            &trial,
            &q_bar_arr,
            Some(&m_q_bar_pen),
        );
        let w_s_tot = &w_s_pen + &w_s_frame;
        // Reverse the periodic native-overlap embedding and any active metric
        // regularization before contracting raw enlarged-basis derivatives.
        let w_s_tot = if self.physical.structure.periodic == PeriodicBoundary::None {
            w_s_tot
        } else {
            let (w_raw, w_native) = deriv_integrals::periodic_overlap_pullback(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.embedding,
                &trial,
                self.native.overlap()?,
                &w_s_tot,
            )?;
            if let Some(weight) = &mut phi_overlap_opt {
                *weight += &w_native;
            } else {
                phi_overlap_opt = Some(w_native);
            }
            w_raw
        };
        let (anchor_comp, _anchor_adj) = orb_resp.nuclear_derivative_with_fock_and_overlap(
            &phi_c_deg,
            &phi_eps_deg,
            if self.n_frags > 1 { Some(&phi_fock_deg) } else { None },
            phi_overlap_opt.as_ref(),
            &cpks_opts,
        )?;

        let (eri_shells, _) = gaussian_integrals::ri_eri_shells(
            &self.physical.structure,
            &self.physical.ao_grid.shells,
            self.ao2atom,
        )?;
        let j_pairs = vec![
            (full_tot.clone(), &full_tot * 0.5 + &p_z_tot, 1.0),
            (ref_tot.clone(), &ref_tot * (-0.5) + &p_gap_tot, 1.0),
        ];
        let k_terms = vec![
            (&full_spin_density[0] + &p_z[0], 0.5),
            (p_z[0].clone(), -0.5),
            (&retained_state.ref_density[0] - &p_gap_1e2e[0], -0.5),
            (p_gap_1e2e[0].clone(), 0.5),
            (&full_spin_density[1] + &p_z[1], 0.5),
            (p_z[1].clone(), -0.5),
            (&retained_state.ref_density[1] - &p_gap_1e2e[1], -0.5),
            (p_gap_1e2e[1].clone(), 0.5),
        ];
        let ri_inp = deriv_integrals::RiFixedInput {
            structure: &self.physical.structure,
            eri_shells: &eri_shells,
            ao2atom: self.ao2atom,
            n,
            natoms,
            omega: wb97mv_xc::WB97M_V_OMEGA,
            p_j: &zeros_ao,
            j_pairs: &j_pairs,
            k_terms: &k_terms,
            cc_2rdms: &cc_2rdms,
            c_sr: wb97mv_xc::WB97M_V_HF_SHORT_RANGE,
            c_lr_diff: wb97mv_xc::WB97M_V_HF_LONG_RANGE
                - wb97mv_xc::WB97M_V_HF_SHORT_RANGE,
        };
        let g_1e_ri = deriv_integrals::total_fixed_mo_1e_ri_gradient(
            &self.physical.structure,
            &self.physical.ao_grid.shells,
            self.ao2atom,
            n0,
            &w_s_tot,
            &w_h,
            &ri_inp,
        )?;

        let g_delta =
            &g_1e_ri + &grad_r_pen + &g_xc_inc + &g_xc_z + &g_xc_ref + &anchor_comp.gradient;
        Ok(g_delta)
    }

    /// Evaluate the analytical static dipole polarizability tensor $\alpha_{\beta\gamma} = \partial \mu_\beta / \partial F_\gamma$
    /// (in $a_0^3$) and optionally the `(3 * natoms, 3)` Cartesian nuclear dipole derivative tensor
    /// $\partial \mu_\beta / \partial R_{A,\alpha}$ (in $e$) at chart coordinates `x` for both
    /// closed-shell (`nspin == 1`) and open-shell (`nspin == 2`) references.
    pub fn analytical_polarizability_and_dipole_derivatives(
        &self,
        x: &[f64],
        need_dipole_derivatives: bool,
    ) -> Result<(
        crate::properties::MolecularPolarizability,
        Option<Array2<f64>>,
    )> {
        if self.physical.structure.periodic != PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "wgxtb: periodic molecular polarizability and dipole derivatives".into(),
            ));
        }
        if self.nspin == 1 {
            self.analytical_closed_shell_polarizability_and_dipole_derivatives(
                x,
                need_dipole_derivatives,
            )
        } else {
            self.analytical_open_shell_polarizability_and_dipole_derivatives(
                x,
                need_dipole_derivatives,
            )
        }
    }

    fn analytical_closed_shell_polarizability_and_dipole_derivatives(
        &self,
        x: &[f64],
        need_dipole_derivatives: bool,
    ) -> Result<(
        crate::properties::MolecularPolarizability,
        Option<Array2<f64>>,
    )> {
        let natoms = self.physical.structure.natoms;
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nocc = self.nocc;
        let nvir_p = n0 - nocc;
        let nvir_q = n_mo - n0;
        let p = self.retained_dimension();
        let q = self.external_dimension();
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "invalid chart coordinates for analytical_closed_shell_polarizability_and_dipole_derivatives",
            ));
        }
        if n == 0 || nocc == 0 {
            let pol = crate::properties::MolecularPolarizability::from_tensor([[0.0; 3]; 3], 0.0);
            let dmu = need_dipole_derivatives.then(|| Array2::zeros((3 * natoms, 3)));
            return Ok((pol, dmu));
        }

        if self
            .retained_cache
            .borrow()
            .as_ref()
            .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
        {
            let retained_state = self.prepare_retained(&x[..p])?;
            *self.retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        }
        let cache_borrow = self.retained_cache.borrow();
        let retained_state = &cache_borrow.as_ref().unwrap().1;

        let cayley_q = bipartite_cayley_occ(nocc, nvir_q, &x[p..])?;
        let frame_ext = self.frame.columns(n0, nvir_q);
        let mut full_occ = &retained_state.ref_occ * &cayley_q.u11;
        if nvir_q > 0 {
            full_occ.gemm(1.0, &frame_ext, &cayley_q.u21, 1.0);
        }
        let full_density = density(&full_occ, nocc);

        let (_, _, fc_full_occ, f_1e2e_full_arr) =
            self.physical.energy_fock_occ(&full_occ, &full_density, None)?;
        let f_1e2e_full = matrix(&f_1e2e_full_arr);

        let m1_ext_base = retained_state.ref_occ.transpose() * &fc_full_occ;
        let m2_ext_base = frame_ext.transpose() * &fc_full_occ;
        let mut rhs1_base = m1_ext_base;
        rhs1_base.gemm(0.5, &cayley_q.b.transpose(), &m2_ext_base, 1.0);
        let w1_base = &cayley_q.p1 * &rhs1_base;
        let mut w2_base = m2_ext_base.clone();
        w2_base.gemm(-0.5, &cayley_q.b, &w1_base, 1.0);

        let f_fields_occ: [DMatrix<f64>; 3] =
            std::array::from_fn(|gamma| -matrix(&self.dipoles[gamma]) * &full_occ);
        let mut g_q_fields: [Vec<f64>; 3] =
            std::array::from_fn(|_| Vec::with_capacity(q));
        for gamma in 0..3 {
            let m1_g = retained_state.ref_occ.transpose() * &f_fields_occ[gamma];
            let m2_g = frame_ext.transpose() * &f_fields_occ[gamma];
            bipartite_cayley_pullback(&cayley_q, &m1_g, &m2_g, &mut g_q_fields[gamma]);
        }

        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native g-xTB state for analytical polarizability"))?;
        let mut c_deg = matrix(&anchor.coeff[0]);
        canonicalize_degenerate_spin_mos(&mut c_deg, &anchor.emo[0]);
        let c_deg_arr = Array2::from_shape_fn((n0, n0), |(i, j)| c_deg[(i, j)]);
        let mut fock_resp = self.native.fock_response(&anchor.density[0], self.options)?;
        let f_nat_fields = fock_resp.unit_field_focks()?;
        let mut orb_resp =
            crate::xtb::gxtb::orbital_response::ClosedShellOrbitalResponse::from_orbitals(
                fock_resp,
                c_deg_arr,
                anchor.emo[0].clone(),
                nocc,
            )?;
        let cpks_opts = crate::xtb::gxtb::orbital_response::CpksOptions {
            tolerance: 1e-11,
            max_iterations: 200,
            degeneracy_threshold: 1e-6,
            degenerate_policy: crate::xtb::gxtb::orbital_response::DegeneratePolicy::Flag,
        };

        let eri_and_dip_grad = if need_dipole_derivatives {
            let eri_shells = if n <= 120 {
                gaussian_integrals::ri_eri_shells(
                    &self.physical.structure,
                    &self.physical.ao_grid.shells,
                    self.ao2atom,
                )?
                .0
            } else {
                Vec::new()
            };
            let neg_p = -&full_density;
            let g_dip = deriv_integrals::dipole_integral_nuclear_gradients(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.ao2atom,
                &[neg_p.clone(), neg_p.clone(), neg_p],
            )?;
            Some((eri_shells, g_dip))
        } else {
            None
        };

        let e_dm = matrix(self.embedding);
        let zeros_ao = Array2::<f64>::zeros((n, n));
        let mut alpha_raw = [[0.0_f64; 3]; 3];
        let mut dmu_out = need_dipole_derivatives.then(|| Array2::<f64>::zeros((3 * natoms, 3)));

        for beta in 0..3 {
            let rhs_zq: Vec<f64> = g_q_fields[beta].iter().map(|&g| -g).collect();
            let rhs_norm = rhs_zq.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
            let mut z_q = vec![0.0_f64; q];
            if rhs_norm > 1e-14 && q > 0 {
                let precond = &retained_state.diag_precond[p..];
                if n > 120 {
                    for k in 0..q {
                        z_q[k] = rhs_zq[k] / precond[k].max(0.25);
                    }
                } else {
                    let mut r_cg = rhs_zq;
                    let mut z_pre: Vec<f64> = r_cg
                        .iter()
                        .zip(precond.iter())
                        .map(|(&rv, &dv)| rv / dv.max(0.25))
                        .collect();
                    let mut p_cg = z_pre.clone();
                    let mut rz_old: f64 = r_cg.iter().zip(z_pre.iter()).map(|(&a, &b)| a * b).sum();
                    let cg_tol = (1e-6 * rhs_norm).max(1e-9);
                    let max_cg_iters = 30;
                    for _iter in 0..max_cg_iters {
                        let ap = self.apply_core_hessian_qq(
                            retained_state,
                            &cayley_q,
                            &full_occ,
                            &f_1e2e_full,
                            &m2_ext_base,
                            &rhs1_base,
                            &w1_base,
                            &w2_base,
                            &p_cg,
                        )?;
                        let p_ap: f64 = p_cg.iter().zip(ap.iter()).map(|(&a, &b)| a * b).sum();
                        if p_ap.abs() <= 1e-24 {
                            break;
                        }
                        let alpha = rz_old / p_ap;
                        for k in 0..q {
                            z_q[k] += alpha * p_cg[k];
                            r_cg[k] -= alpha * ap[k];
                        }
                        let res_norm = r_cg.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
                        if res_norm <= cg_tol {
                            break;
                        }
                        for k in 0..q {
                            z_pre[k] = r_cg[k] / precond[k].max(0.25);
                        }
                        let rz_new: f64 = r_cg.iter().zip(z_pre.iter()).map(|(&a, &b)| a * b).sum();
                        let cg_beta = rz_new / rz_old;
                        for k in 0..q {
                            p_cg[k] = z_pre[k] + cg_beta * p_cg[k];
                        }
                        rz_old = rz_new;
                    }
                }
            }

            let mut dot_b_z = DMatrix::<f64>::zeros(nvir_q, nocc);
            for i in 0..nocc {
                for a_rel in 0..nvir_q {
                    dot_b_z[(a_rel, i)] = z_q[i * nvir_q + a_rel];
                }
            }
            let bt_dot_bz = cayley_q.b.transpose() * &dot_b_z;
            let dot_s_z = 0.25 * (&bt_dot_bz + bt_dot_bz.transpose());
            let dot_p1_z = -&cayley_q.p1 * dot_s_z * &cayley_q.p1;
            let dot_u11_z = 2.0 * &dot_p1_z;
            let dot_u21_z = &dot_b_z * &cayley_q.p1 + &cayley_q.b * &dot_p1_z;
            let mut dot_c_full_z = &retained_state.ref_occ * &dot_u11_z;
            if nvir_q > 0 {
                dot_c_full_z.gemm(1.0, &frame_ext, &dot_u21_z, 1.0);
            }

            let mut p_z = Array2::<f64>::zeros((n, n));
            if n <= 120 {
                for mu in 0..n {
                    for nu in 0..=mu {
                        let mut s = 0.0;
                        for i in 0..nocc {
                            s += dot_c_full_z[(mu, i)] * full_occ[(nu, i)]
                                + full_occ[(mu, i)] * dot_c_full_z[(nu, i)];
                        }
                        let val = 2.0 * s;
                        p_z[[mu, nu]] = val;
                        p_z[[nu, mu]] = val;
                    }
                }
            }

            let (dot_fc_full_z, g_xc_z) = if n > 120 {
                (&f_1e2e_full * &dot_c_full_z, Array2::zeros((natoms, 3)))
            } else {
                let dot_f_1e2e_z = matrix(
                    &self
                        .physical
                        .ri
                        .fock_1e2e_tangent_from_occ(&full_occ, &dot_c_full_z, &p_z),
                );
                let d_occ_z = 2.0 * &dot_c_full_z;
                let (dot_vxc_c_full_z, vxc_d_occ_z, g_xc_z) = self
                    .physical
                    .xc_tangent_fock_and_nuclear_gradient(
                        &full_occ,
                        &d_occ_z,
                        self.ao2atom,
                        need_dipole_derivatives,
                    )?;
                (
                    &f_1e2e_full * &dot_c_full_z
                        + &dot_f_1e2e_z * &full_occ
                        + 0.5 * vxc_d_occ_z
                        + dot_vxc_c_full_z,
                    g_xc_z,
                )
            };

            let c_ref_bar = if n > 120 {
                4.0 * (&f_fields_occ[beta] * cayley_q.u11.transpose())
            } else {
                4.0 * (&f_fields_occ[beta] * cayley_q.u11.transpose()
                    + &fc_full_occ * dot_u11_z.transpose()
                    + &dot_fc_full_z * cayley_q.u11.transpose())
            };
            let q_bar = if nvir_q > 0 {
                if n > 120 {
                    4.0 * (&f_fields_occ[beta] * cayley_q.u21.transpose())
                } else {
                    4.0 * (&f_fields_occ[beta] * cayley_q.u21.transpose()
                        + &fc_full_occ * dot_u21_z.transpose()
                        + &dot_fc_full_z * cayley_q.u21.transpose())
                }
            } else {
                DMatrix::zeros(n, 0)
            };

            let mut frame0_bar = DMatrix::<f64>::zeros(n, n0);
            frame0_bar
                .columns_mut(0, nocc)
                .copy_from(&(&c_ref_bar * retained_state.cayley_p.u11.transpose()));
            if nvir_p > 0 {
                let vp_part = &c_ref_bar * retained_state.cayley_p.u21.transpose();
                frame0_bar.columns_mut(nocc, nvir_p).copy_from(&vp_part);
            }
            let c_loc_bar = e_dm.transpose() * frame0_bar;

            let (phi_c_nat, phi_eps_nat, phi_fock_opt, phi_overlap_opt) = if self.n_frags <= 1 {
                let mut c_deg_bar = c_loc_bar;
                pullback_canonicalize_degenerate_spin_mos(&c_deg, &anchor.emo[0], &mut c_deg_bar);
                if n > 120 {
                    let sn = matrix(self.native.overlap()?);
                    let gamma = c_deg.transpose() * &c_deg_bar;
                    let mut gamma_sym = gamma.clone();
                    for p_idx in 0..n0 {
                        for q_idx in 0..n0 {
                            if (p_idx < nocc) == (q_idx < nocc) {
                                gamma_sym[(p_idx, q_idx)] =
                                    0.5 * (gamma[(p_idx, q_idx)] + gamma[(q_idx, p_idx)]);
                            }
                        }
                    }
                    c_deg_bar = &sn * &c_deg * gamma_sym;
                }
                (
                    Array2::from_shape_fn((n0, n0), |(i, j)| c_deg_bar[(i, j)]),
                    ndarray::Array1::zeros(n0),
                    None,
                    None,
                )
            } else {
                let sn = matrix(self.native.overlap()?);
                let sc = &sn * &c_deg;
                let mut sc_eps = sc.clone();
                for (col, &eps) in anchor.emo[0].iter().enumerate() {
                    sc_eps.column_mut(col).scale_mut(eps);
                }
                let fnat = sc_eps * sc.transpose();
                let (atom_frag, _) = gaussian_integrals::covalent_fragments(&self.physical.structure);
                let nat_ao_frag: Vec<usize> = (0..n0)
                    .map(|col| {
                        let mut best_r = 0usize;
                        let mut best_v = 0.0_f64;
                        for r in 0..n {
                            let v = self.embedding[[r, col]].abs();
                            if v > best_v {
                                best_v = v;
                                best_r = r;
                            }
                        }
                        atom_frag[self.ao2atom[best_r]]
                    })
                    .collect();
                let zero_eps_slice = vec![0.0_f64; n0];
                let (c_occ_bar, fnat_occ, sn_occ) = pullback_localize_mo_subspace(
                    &c_deg.columns(0, nocc).into_owned(),
                    &sn,
                    &fnat,
                    &nat_ao_frag,
                    self.n_frags,
                    &self.native_coeff.columns(0, nocc).into_owned(),
                    &c_loc_bar.columns(0, nocc).into_owned(),
                    &zero_eps_slice[..nocc],
                );
                let (c_vir_bar, fnat_vir, sn_vir) = if nvir_p > 0 {
                    pullback_localize_mo_subspace(
                        &c_deg.columns(nocc, nvir_p).into_owned(),
                        &sn,
                        &fnat,
                        &nat_ao_frag,
                        self.n_frags,
                        &self.native_coeff.columns(nocc, nvir_p).into_owned(),
                        &c_loc_bar.columns(nocc, nvir_p).into_owned(),
                        &zero_eps_slice[nocc..],
                    )
                } else {
                    (
                        DMatrix::zeros(n0, 0),
                        DMatrix::zeros(n0, n0),
                        DMatrix::zeros(n0, n0),
                    )
                };
                let mut c_deg_bar = DMatrix::<f64>::zeros(n0, n0);
                c_deg_bar.columns_mut(0, nocc).copy_from(&c_occ_bar);
                if nvir_p > 0 {
                    c_deg_bar.columns_mut(nocc, nvir_p).copy_from(&c_vir_bar);
                }
                pullback_canonicalize_degenerate_spin_mos(&c_deg, &anchor.emo[0], &mut c_deg_bar);
                let fnat_tot = fnat_occ + fnat_vir;
                let sn_tot = sn_occ + sn_vir;
                (
                    Array2::from_shape_fn((n0, n0), |(i, j)| c_deg_bar[(i, j)]),
                    ndarray::Array1::zeros(n0),
                    Some(Array2::from_shape_fn((n0, n0), |(i, j)| fnat_tot[(i, j)])),
                    Some(Array2::from_shape_fn((n0, n0), |(i, j)| sn_tot[(i, j)])),
                )
            };

            if let (Some(dmu), Some((eri_shells, g_dip_explicit))) =
                (dmu_out.as_mut(), eri_and_dip_grad.as_ref())
            {
                let (anchor_comp, anchor_adj) = orb_resp.nuclear_derivative_with_fock_and_overlap(
                    &phi_c_nat,
                    &phi_eps_nat,
                    phi_fock_opt.as_ref(),
                    phi_overlap_opt.as_ref(),
                    &cpks_opts,
                )?;
                for gamma in 0..3 {
                    let z_dot_g: f64 = z_q
                        .iter()
                        .zip(g_q_fields[gamma].iter())
                        .map(|(&z, &g)| z * g)
                        .sum();
                    alpha_raw[beta][gamma] =
                        -z_dot_g + (&anchor_adj.fock_density * &f_nat_fields[gamma]).sum();
                }

                if n > 120 {
                    let (trial, _, _, _, _) =
                        deriv_integrals::ext_pen_gradient_and_pullback(
                            &self.physical.structure,
                            &self.physical.ao_grid.shells,
                            self.ao2atom,
                            self.radial_scales,
                            &self.physical.overlap,
                            self.embedding,
                            &zeros_ao,
                        )?;
                    let q_bar_arr = Array2::from_shape_fn((n, nvir_q), |(i, j)| q_bar[(i, j)]);
                    let w_s_frame = deriv_integrals::external_frame_lagrangian_to_w_s(
                        &self.physical.overlap,
                        self.embedding,
                        &trial,
                        &q_bar_arr,
                        None,
                    );
                    let g_1e_dip = deriv_integrals::one_electron_fixed_gradient(
                        &self.physical.structure,
                        &self.physical.ao_grid.shells,
                        self.ao2atom,
                        &zeros_ao,
                        &w_s_frame,
                    );
                    for a in 0..natoms {
                        dmu[[3 * a + beta, beta]] += self.valence_charges[a];
                        for d in 0..3 {
                            dmu[[3 * a + d, beta]] += g_dip_explicit[beta][[a, d]]
                                + g_1e_dip[[a, d]]
                                + anchor_comp.gradient[[a, d]];
                        }
                    }
                } else {
                    let w_h = p_z.clone();
                    let (trial, w_s_pen, q_bar_pen, m_q_bar_pen, grad_r_pen) =
                        deriv_integrals::ext_pen_gradient_and_pullback(
                            &self.physical.structure,
                            &self.physical.ao_grid.shells,
                            self.ao2atom,
                            self.radial_scales,
                            &self.physical.overlap,
                            self.embedding,
                            &w_h,
                        )?;
                    let q_bar_arr = Array2::from_shape_fn((n, nvir_q), |(i, j)| {
                        q_bar[(i, j)] + q_bar_pen[[i, j]]
                    });
                    let w_s_frame = deriv_integrals::external_frame_lagrangian_to_w_s(
                        &self.physical.overlap,
                        self.embedding,
                        &trial,
                        &q_bar_arr,
                        Some(&m_q_bar_pen),
                    );
                    let w_s_tot = &w_s_pen + &w_s_frame;

                    let j_pairs = vec![(full_density.clone(), p_z.clone(), 1.0)];
                    let k_terms = vec![
                        (&full_density + &p_z, 0.125),
                        (&full_density - &p_z, -0.125),
                    ];
                    let ri_inp = deriv_integrals::RiFixedInput {
                        structure: &self.physical.structure,
                        eri_shells,
                        ao2atom: self.ao2atom,
                        n,
                        natoms,
                        omega: wb97mv_xc::WB97M_V_OMEGA,
                        p_j: &zeros_ao,
                        j_pairs: &j_pairs,
                        k_terms: &k_terms,
                        cc_2rdms: &[],
                        c_sr: wb97mv_xc::WB97M_V_HF_SHORT_RANGE,
                        c_lr_diff: wb97mv_xc::WB97M_V_HF_LONG_RANGE
                            - wb97mv_xc::WB97M_V_HF_SHORT_RANGE,
                    };
                    let g_1e_ri = deriv_integrals::total_fixed_mo_1e_ri_gradient(
                        &self.physical.structure,
                        &self.physical.ao_grid.shells,
                        self.ao2atom,
                        n0,
                        &w_s_tot,
                        &w_h,
                        &ri_inp,
                    )?;
                    for a in 0..natoms {
                        dmu[[3 * a + beta, beta]] += self.valence_charges[a];
                        for d in 0..3 {
                            dmu[[3 * a + d, beta]] += g_dip_explicit[beta][[a, d]]
                                + g_1e_ri[[a, d]]
                                + grad_r_pen[[a, d]]
                                + g_xc_z[[a, d]]
                                + anchor_comp.gradient[[a, d]];
                        }
                    }
                }
            } else {
                let anchor_adj = orb_resp.adjoint_with_fock_and_overlap(
                    &phi_c_nat,
                    &phi_eps_nat,
                    phi_fock_opt.as_ref(),
                    phi_overlap_opt.as_ref(),
                    &cpks_opts,
                )?;
                for gamma in 0..3 {
                    let z_dot_g: f64 = z_q
                        .iter()
                        .zip(g_q_fields[gamma].iter())
                        .map(|(&z, &g)| z * g)
                        .sum();
                    alpha_raw[beta][gamma] =
                        -z_dot_g + (&anchor_adj.fock_density * &f_nat_fields[gamma]).sum();
                }
            }
        }

        let pol = crate::properties::MolecularPolarizability::from_tensor(alpha_raw, 0.0);
        Ok((pol, dmu_out))
    }

    fn analytical_open_shell_polarizability_and_dipole_derivatives(
        &self,
        x: &[f64],
        need_dipole_derivatives: bool,
    ) -> Result<(
        crate::properties::MolecularPolarizability,
        Option<Array2<f64>>,
    )> {
        let natoms = self.physical.structure.natoms;
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let [noa, nob] = self.spin_occ;
        let nvir_p = [n0 - noa, n0 - nob];
        let p = self.retained_dimension();
        let q = self.external_dimension();
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "invalid chart coordinates for analytical_open_shell_polarizability_and_dipole_derivatives",
            ));
        }
        if n == 0 || noa == 0 {
            let pol = crate::properties::MolecularPolarizability::from_tensor([[0.0; 3]; 3], 0.0);
            let dmu = need_dipole_derivatives.then(|| Array2::zeros((3 * natoms, 3)));
            return Ok((pol, dmu));
        }

        if self
            .spin_retained_cache
            .borrow()
            .as_ref()
            .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
        {
            let retained_state = self.prepare_retained_spin(&x[..p])?;
            *self.spin_retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        }
        let cache_borrow = self.spin_retained_cache.borrow();
        let retained_state = &cache_borrow.as_ref().unwrap().1;

        let qa_len = noa * nvir_q;
        let (xq_a, xq_b) = x[p..].split_at(qa_len);
        let cayley_q = [
            bipartite_cayley_occ(noa, nvir_q, xq_a)?,
            bipartite_cayley_occ(nob, nvir_q, xq_b)?,
        ];
        let mut full_occ = [DMatrix::zeros(n, noa), DMatrix::zeros(n, nob)];
        let mut full_spin_density = [Array2::zeros((n, n)), Array2::zeros((n, n))];
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 {
                continue;
            }
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let mut fo = &retained_state.ref_occ[s] * &cayley_q[s].u11;
            if nvir_q > 0 {
                fo.gemm(1.0, &frame_ext, &cayley_q[s].u21, 1.0);
            }
            full_spin_density[s] = spin_density(&fo, nocc_s);
            full_occ[s] = fo;
        }
        let full_tot = &full_spin_density[0] + &full_spin_density[1];

        let (_, _, fc_full_occ, f_1e2e_full_arr) = self
            .physical
            .energy_fock_occ_polarized(&full_occ, &full_spin_density, None)?;
        let f_1e2e_full = [matrix(&f_1e2e_full_arr[0]), matrix(&f_1e2e_full_arr[1])];

        let mut m2_ext_base = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut rhs1_base = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut w1_base = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut w2_base = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 || nvir_q == 0 {
                continue;
            }
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let m1_ext = retained_state.ref_occ[s].transpose() * &fc_full_occ[s];
            let m2_ext = frame_ext.transpose() * &fc_full_occ[s];
            let mut r1 = m1_ext;
            r1.gemm(0.5, &cayley_q[s].b.transpose(), &m2_ext, 1.0);
            let w1 = &cayley_q[s].p1 * &r1;
            let mut w2 = m2_ext.clone();
            w2.gemm(-0.5, &cayley_q[s].b, &w1, 1.0);
            m2_ext_base[s] = m2_ext;
            rhs1_base[s] = r1;
            w1_base[s] = w1;
            w2_base[s] = w2;
        }

        let f_fields_occ: [[DMatrix<f64>; 2]; 3] = std::array::from_fn(|gamma| {
            let d_mat = matrix(&self.dipoles[gamma]);
            [
                if noa > 0 {
                    -&d_mat * &full_occ[0]
                } else {
                    DMatrix::zeros(n, 0)
                },
                if nob > 0 {
                    -&d_mat * &full_occ[1]
                } else {
                    DMatrix::zeros(n, 0)
                },
            ]
        });
        let mut g_q_fields: [Vec<f64>; 3] =
            std::array::from_fn(|_| Vec::with_capacity(q));
        for gamma in 0..3 {
            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                if nocc_s == 0 || nvir_q == 0 {
                    continue;
                }
                let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
                let m1_g = retained_state.ref_occ[s].transpose() * &f_fields_occ[gamma][s];
                let m2_g = frame_ext.transpose() * &f_fields_occ[gamma][s];
                bipartite_cayley_pullback_scaled(
                    &cayley_q[s],
                    &m1_g,
                    &m2_g,
                    2.0,
                    &mut g_q_fields[gamma],
                );
            }
        }

        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native g-xTB state for analytical polarizability"))?;
        let mut c_deg_arr = [Array2::zeros((n0, n0)), Array2::zeros((n0, n0))];
        let mut c_deg_dm = [DMatrix::zeros(n0, n0), DMatrix::zeros(n0, n0)];
        for s in 0..2 {
            let mut c_deg = matrix(&anchor.coeff[s]);
            if anchor.emo.len() == 2 {
                canonicalize_degenerate_spin_mos(&mut c_deg, &anchor.emo[s]);
            }
            c_deg_arr[s] = Array2::from_shape_fn((n0, n0), |(i, j)| c_deg[(i, j)]);
            c_deg_dm[s] = c_deg;
        }
        let mut fock_resp = self.native.unrestricted_fock_response(
            &[anchor.density[0].clone(), anchor.density[1].clone()],
            self.options,
        )?;
        let f_nat_fields = fock_resp.unit_field_focks()?;
        let mut orb_resp =
            crate::xtb::gxtb::orbital_response::UnrestrictedOrbitalResponse::from_orbitals(
                fock_resp,
                c_deg_arr,
                [anchor.emo[0].clone(), anchor.emo[1].clone()],
                [noa, nob],
            )?;
        let cpks_opts = crate::xtb::gxtb::orbital_response::CpksOptions {
            tolerance: 1e-11,
            max_iterations: 200,
            degeneracy_threshold: 1e-6,
            degenerate_policy: crate::xtb::gxtb::orbital_response::DegeneratePolicy::Flag,
        };

        let eri_and_dip_grad = if need_dipole_derivatives {
            let (eri_shells, _) = gaussian_integrals::ri_eri_shells(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.ao2atom,
            )?;
            let neg_p = -&full_tot;
            let g_dip = deriv_integrals::dipole_integral_nuclear_gradients(
                &self.physical.structure,
                &self.physical.ao_grid.shells,
                self.ao2atom,
                &[neg_p.clone(), neg_p.clone(), neg_p],
            )?;
            Some((eri_shells, g_dip))
        } else {
            None
        };

        let e_dm = matrix(self.embedding);
        let sn = matrix(self.native.overlap()?);
        let (atom_frag, _) = gaussian_integrals::covalent_fragments(&self.physical.structure);
        let nat_ao_frag: Vec<usize> = (0..n0)
            .map(|col| {
                let mut best_r = 0usize;
                let mut best_v = 0.0_f64;
                for r in 0..n {
                    let v = self.embedding[[r, col]].abs();
                    if v > best_v {
                        best_v = v;
                        best_r = r;
                    }
                }
                atom_frag[self.ao2atom[best_r]]
            })
            .collect();

        let zeros_ao = Array2::<f64>::zeros((n, n));
        let mut alpha_raw = [[0.0_f64; 3]; 3];
        let mut dmu_out = need_dipole_derivatives.then(|| Array2::<f64>::zeros((3 * natoms, 3)));

        for beta in 0..3 {
            let rhs_zq: Vec<f64> = g_q_fields[beta].iter().map(|&g| -g).collect();
            let rhs_norm = rhs_zq.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
            let mut z_q = vec![0.0_f64; q];
            if rhs_norm > 1e-14 && q > 0 {
                let precond = &retained_state.diag_precond[p..];
                let mut r_cg = rhs_zq;
                let mut z_pre: Vec<f64> = r_cg
                    .iter()
                    .zip(precond.iter())
                    .map(|(&rv, &dv)| rv / dv.max(0.25))
                    .collect();
                let mut p_cg = z_pre.clone();
                let mut rz_old: f64 = r_cg.iter().zip(z_pre.iter()).map(|(&a, &b)| a * b).sum();
                let cg_tol = if n > 200 {
                    (1e-2 * rhs_norm).max(1e-5)
                } else {
                    (1e-6 * rhs_norm).max(1e-9)
                };
                let max_cg_iters = if n > 200 { 4 } else { 30 };
                for _iter in 0..max_cg_iters {
                    let ap = self.apply_core_hessian_qq_spin(
                        retained_state,
                        &cayley_q,
                        &full_occ,
                        &f_1e2e_full,
                        &m2_ext_base,
                        &rhs1_base,
                        &w1_base,
                        &w2_base,
                        &p_cg,
                    )?;
                    let p_ap: f64 = p_cg.iter().zip(ap.iter()).map(|(&a, &b)| a * b).sum();
                    if p_ap.abs() <= 1e-24 {
                        break;
                    }
                    let alpha = rz_old / p_ap;
                    for k in 0..q {
                        z_q[k] += alpha * p_cg[k];
                        r_cg[k] -= alpha * ap[k];
                    }
                    let res_norm = r_cg.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
                    if res_norm <= cg_tol {
                        break;
                    }
                    for k in 0..q {
                        z_pre[k] = r_cg[k] / precond[k].max(0.25);
                    }
                    let rz_new: f64 = r_cg.iter().zip(z_pre.iter()).map(|(&a, &b)| a * b).sum();
                    let cg_beta = rz_new / rz_old;
                    for k in 0..q {
                        p_cg[k] = z_pre[k] + cg_beta * p_cg[k];
                    }
                    rz_old = rz_new;
                }
            }

            let (zq_a, zq_b) = z_q.split_at(qa_len);
            let zq_spin = [zq_a, zq_b];
            let mut dot_u11_z = [DMatrix::zeros(noa, noa), DMatrix::zeros(nob, nob)];
            let mut dot_u21_z = [DMatrix::zeros(nvir_q, noa), DMatrix::zeros(nvir_q, nob)];
            let mut dot_c_full_z = [DMatrix::zeros(n, noa), DMatrix::zeros(n, nob)];
            let mut p_z = [Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n))];
            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                if nocc_s == 0 || nvir_q == 0 {
                    continue;
                }
                let mut db = DMatrix::<f64>::zeros(nvir_q, nocc_s);
                for i in 0..nocc_s {
                    for a_rel in 0..nvir_q {
                        db[(a_rel, i)] = zq_spin[s][i * nvir_q + a_rel];
                    }
                }
                let bt_dot_bz = cayley_q[s].b.transpose() * &db;
                let dot_s_z = 0.25 * (&bt_dot_bz + bt_dot_bz.transpose());
                let dp1 = -&cayley_q[s].p1 * dot_s_z * &cayley_q[s].p1;
                let du11 = 2.0 * &dp1;
                let du21 = &db * &cayley_q[s].p1 + &cayley_q[s].b * &dp1;
                let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
                let mut dc = &retained_state.ref_occ[s] * &du11;
                dc.gemm(1.0, &frame_ext, &du21, 1.0);
                for mu in 0..n {
                    for nu in 0..=mu {
                        let mut sum = 0.0;
                        for i in 0..nocc_s {
                            sum += dc[(mu, i)] * full_occ[s][(nu, i)]
                                + full_occ[s][(mu, i)] * dc[(nu, i)];
                        }
                        p_z[s][[mu, nu]] = sum;
                        p_z[s][[nu, mu]] = sum;
                    }
                }
                dot_u11_z[s] = du11;
                dot_u21_z[s] = du21;
                dot_c_full_z[s] = dc;
            }

            let dot_f_1e2e_z_arr = self
                .physical
                .ri
                .fock_1e2e_polarized_tangent_from_occ(&full_occ, &dot_c_full_z, &p_z);
            let (dot_vxc_c_full_z, vxc_d_occ_z, g_xc_z) = self
                .physical
                .xc_tangent_fock_and_nuclear_gradient_polarized(
                    &full_occ,
                    &dot_c_full_z,
                    self.ao2atom,
                    need_dipole_derivatives,
                )?;
            let dot_fc_full_z: [DMatrix<f64>; 2] = std::array::from_fn(|s| {
                &f_1e2e_full[s] * &dot_c_full_z[s]
                    + matrix(&dot_f_1e2e_z_arr[s]) * &full_occ[s]
                    + &vxc_d_occ_z[s]
                    + &dot_vxc_c_full_z[s]
            });

            let mut c_ref_bar = [DMatrix::<f64>::zeros(n, noa), DMatrix::<f64>::zeros(n, nob)];
            let mut q_bar = DMatrix::<f64>::zeros(n, nvir_q);
            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                if nocc_s == 0 {
                    continue;
                }
                c_ref_bar[s] = 2.0
                    * (&f_fields_occ[beta][s] * cayley_q[s].u11.transpose()
                        + &fc_full_occ[s] * dot_u11_z[s].transpose()
                        + &dot_fc_full_z[s] * cayley_q[s].u11.transpose());
                if nvir_q > 0 {
                    q_bar += 2.0
                        * (&f_fields_occ[beta][s] * cayley_q[s].u21.transpose()
                            + &fc_full_occ[s] * dot_u21_z[s].transpose()
                            + &dot_fc_full_z[s] * cayley_q[s].u21.transpose());
                }
            }

            let mut phi_c_deg = [Array2::zeros((n0, n0)), Array2::zeros((n0, n0))];
            let phi_eps_deg = [ndarray::Array1::zeros(n0), ndarray::Array1::zeros(n0)];
            let mut phi_fock_deg = [Array2::zeros((n0, n0)), Array2::zeros((n0, n0))];
            let mut sn_bar_tot = DMatrix::<f64>::zeros(n0, n0);
            let zero_eps_slice = vec![0.0_f64; n0];

            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                let nvir_ps = nvir_p[s];
                let mut frame0_bar = DMatrix::<f64>::zeros(n, n0);
                if nocc_s > 0 {
                    frame0_bar
                        .columns_mut(0, nocc_s)
                        .copy_from(&(&c_ref_bar[s] * retained_state.cayley_p[s].u11.transpose()));
                    if nvir_ps > 0 {
                        let vp_part = &c_ref_bar[s] * retained_state.cayley_p[s].u21.transpose();
                        frame0_bar.columns_mut(nocc_s, nvir_ps).copy_from(&vp_part);
                    }
                }
                let c_loc_bar = e_dm.transpose() * frame0_bar;
                let c_deg = &c_deg_dm[s];

                if self.n_frags <= 1 {
                    let mut c_deg_bar = c_loc_bar;
                    pullback_canonicalize_degenerate_spin_mos(
                        c_deg,
                        &anchor.emo[s],
                        &mut c_deg_bar,
                    );
                    phi_c_deg[s] = Array2::from_shape_fn((n0, n0), |(i, j)| c_deg_bar[(i, j)]);
                } else {
                    let sc = &sn * c_deg;
                    let mut sc_eps = sc.clone();
                    for (col, &eps) in anchor.emo[s].iter().enumerate() {
                        sc_eps.column_mut(col).scale_mut(eps);
                    }
                    let fnat = sc_eps * sc.transpose();
                    let (c_occ_bar, fnat_occ, sn_occ) = if nocc_s > 0 {
                        pullback_localize_mo_subspace(
                            &c_deg.columns(0, nocc_s).into_owned(),
                            &sn,
                            &fnat,
                            &nat_ao_frag,
                            self.n_frags,
                            &self.spin_native_coeff[s].columns(0, nocc_s).into_owned(),
                            &c_loc_bar.columns(0, nocc_s).into_owned(),
                            &zero_eps_slice[..nocc_s],
                        )
                    } else {
                        (
                            DMatrix::zeros(n0, 0),
                            DMatrix::zeros(n0, n0),
                            DMatrix::zeros(n0, n0),
                        )
                    };
                    let (c_vir_bar, fnat_vir, sn_vir) = if nvir_ps > 0 {
                        pullback_localize_mo_subspace(
                            &c_deg.columns(nocc_s, nvir_ps).into_owned(),
                            &sn,
                            &fnat,
                            &nat_ao_frag,
                            self.n_frags,
                            &self.spin_native_coeff[s].columns(nocc_s, nvir_ps).into_owned(),
                            &c_loc_bar.columns(nocc_s, nvir_ps).into_owned(),
                            &zero_eps_slice[nocc_s..],
                        )
                    } else {
                        (
                            DMatrix::zeros(n0, 0),
                            DMatrix::zeros(n0, n0),
                            DMatrix::zeros(n0, n0),
                        )
                    };
                    let mut c_deg_bar = DMatrix::<f64>::zeros(n0, n0);
                    if nocc_s > 0 {
                        c_deg_bar.columns_mut(0, nocc_s).copy_from(&c_occ_bar);
                    }
                    if nvir_ps > 0 {
                        c_deg_bar.columns_mut(nocc_s, nvir_ps).copy_from(&c_vir_bar);
                    }
                    pullback_canonicalize_degenerate_spin_mos(
                        c_deg,
                        &anchor.emo[s],
                        &mut c_deg_bar,
                    );
                    phi_c_deg[s] = Array2::from_shape_fn((n0, n0), |(i, j)| c_deg_bar[(i, j)]);
                    let fnat_tot = fnat_occ + fnat_vir;
                    phi_fock_deg[s] = Array2::from_shape_fn((n0, n0), |(i, j)| fnat_tot[(i, j)]);
                    sn_bar_tot += sn_occ + sn_vir;
                }
            }
            let phi_overlap_opt = if self.n_frags > 1 {
                Some(Array2::from_shape_fn((n0, n0), |(i, j)| sn_bar_tot[(i, j)]))
            } else {
                None
            };

            if let (Some(dmu), Some((eri_shells, g_dip_explicit))) =
                (dmu_out.as_mut(), eri_and_dip_grad.as_ref())
            {
                let (anchor_comp, anchor_adj) = orb_resp.nuclear_derivative_with_fock_and_overlap(
                    &phi_c_deg,
                    &phi_eps_deg,
                    if self.n_frags > 1 {
                        Some(&phi_fock_deg)
                    } else {
                        None
                    },
                    phi_overlap_opt.as_ref(),
                    &cpks_opts,
                )?;
                for gamma in 0..3 {
                    let z_dot_g: f64 = z_q
                        .iter()
                        .zip(g_q_fields[gamma].iter())
                        .map(|(&z, &g)| z * g)
                        .sum();
                    alpha_raw[beta][gamma] = -z_dot_g
                        + (&anchor_adj.fock_density[0] * &f_nat_fields[gamma]).sum()
                        + (&anchor_adj.fock_density[1] * &f_nat_fields[gamma]).sum();
                }

                let p_z_tot = &p_z[0] + &p_z[1];
                let w_h = p_z_tot.clone();
                let (trial, w_s_pen, q_bar_pen, m_q_bar_pen, grad_r_pen) =
                    deriv_integrals::ext_pen_gradient_and_pullback(
                        &self.physical.structure,
                        &self.physical.ao_grid.shells,
                        self.ao2atom,
                        self.radial_scales,
                        &self.physical.overlap,
                        self.embedding,
                        &w_h,
                    )?;
                let q_bar_arr = Array2::from_shape_fn((n, nvir_q), |(i, j)| {
                    q_bar[(i, j)] + q_bar_pen[[i, j]]
                });
                let w_s_frame = deriv_integrals::external_frame_lagrangian_to_w_s(
                    &self.physical.overlap,
                    self.embedding,
                    &trial,
                    &q_bar_arr,
                    Some(&m_q_bar_pen),
                );
                let w_s_tot = &w_s_pen + &w_s_frame;

                let j_pairs = vec![(full_tot.clone(), p_z_tot.clone(), 1.0)];
                let k_terms = vec![
                    (&full_spin_density[0] + &p_z[0], 0.25),
                    (&full_spin_density[0] - &p_z[0], -0.25),
                    (&full_spin_density[1] + &p_z[1], 0.25),
                    (&full_spin_density[1] - &p_z[1], -0.25),
                ];
                let ri_inp = deriv_integrals::RiFixedInput {
                    structure: &self.physical.structure,
                    eri_shells,
                    ao2atom: self.ao2atom,
                    n,
                    natoms,
                    omega: wb97mv_xc::WB97M_V_OMEGA,
                    p_j: &zeros_ao,
                    j_pairs: &j_pairs,
                    k_terms: &k_terms,
                    cc_2rdms: &[],
                    c_sr: wb97mv_xc::WB97M_V_HF_SHORT_RANGE,
                    c_lr_diff: wb97mv_xc::WB97M_V_HF_LONG_RANGE
                        - wb97mv_xc::WB97M_V_HF_SHORT_RANGE,
                };
                let g_1e_ri = deriv_integrals::total_fixed_mo_1e_ri_gradient(
                    &self.physical.structure,
                    &self.physical.ao_grid.shells,
                    self.ao2atom,
                    n0,
                    &w_s_tot,
                    &w_h,
                    &ri_inp,
                )?;
                for a in 0..natoms {
                    dmu[[3 * a + beta, beta]] += self.valence_charges[a];
                    for d in 0..3 {
                        dmu[[3 * a + d, beta]] += g_dip_explicit[beta][[a, d]]
                            + g_1e_ri[[a, d]]
                            + grad_r_pen[[a, d]]
                            + g_xc_z[[a, d]]
                            + anchor_comp.gradient[[a, d]];
                    }
                }
            } else {
                let anchor_adj = orb_resp.adjoint_with_fock_and_overlap(
                    &phi_c_deg,
                    &phi_eps_deg,
                    if self.n_frags > 1 {
                        Some(&phi_fock_deg)
                    } else {
                        None
                    },
                    phi_overlap_opt.as_ref(),
                    &cpks_opts,
                )?;
                for gamma in 0..3 {
                    let z_dot_g: f64 = z_q
                        .iter()
                        .zip(g_q_fields[gamma].iter())
                        .map(|(&z, &g)| z * g)
                        .sum();
                    alpha_raw[beta][gamma] = -z_dot_g
                        + (&anchor_adj.fock_density[0] * &f_nat_fields[gamma]).sum()
                        + (&anchor_adj.fock_density[1] * &f_nat_fields[gamma]).sum();
                }
            }
        }

        let pol = crate::properties::MolecularPolarizability::from_tensor(alpha_raw, 0.0);
        Ok((pol, dmu_out))
    }
}

#[cfg(test)]
mod analytical_gradient_tests {
    use super::*;
    use crate::xtb::Gxtb;
    use mctc::{Structure, io::Element};
    use nalgebra::Point3;

    fn check_delta_gradient_directions(
        name: &str,
        structure: Structure,
        expected_fragments: usize,
        directions: &[Array2<f64>],
    ) {
        let opts = ScfOptions {
            energy_threshold: 1e-12,
            density_threshold: 1e-10,
            max_iterations: 300,
            ..Default::default()
        };
        let method = if structure.periodic == PeriodicBoundary::Bulk {
            Gxtb::default().with_gamma_exchange_truncation(2.5, 3.5).unwrap()
        } else {
            Gxtb::default()
        };
        let mut native = method.clone().prepare(structure.clone()).unwrap();
        assert!(native.energy(&opts).unwrap().convergence.converged);
        let anchor = native.state().unwrap().unwrap().clone();
        let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 1).unwrap();
        let matched =
            MatchedExternalWb97mV::prepare_from_space(&native, &opts, &anchor, &space).unwrap();
        assert_eq!(matched.n_frags, expected_fragments);
        assert!(matched.external_dimension() > 0);
        let zero = vec![0.0; matched.dimension()];
        let (x, core, iterations) = matched.minimize_external(&zero, None, 1e-8, 80).unwrap();
        if structure.periodic == PeriodicBoundary::Bulk {
            let residual = core.gradient[matched.retained_dimension()..].iter()
                .fold(0.0_f64, |norm, value| norm.hypot(*value));
            println!("BULK_CORE_MINIMUM reference iterations={iterations} residual={residual:.3e} energy={:.12e}", core.energy_hartree);
            let p = matched.retained_dimension();
            let n0 = matched.native_coeff.nrows();
            let nvir_q = matched.frame.ncols() - n0;
            let retained = matched.prepare_retained(&x[..p]).unwrap();
            let cayley = bipartite_cayley_occ(matched.nocc, nvir_q, &x[p..]).unwrap();
            let frame_ext = matched.frame.columns(n0, nvir_q);
            let mut full_occ = &retained.ref_occ * &cayley.u11;
            full_occ.gemm(1.0, &frame_ext, &cayley.u21, 1.0);
            let full_density = density(&full_occ, matched.nocc);
            let (_, _, fc, f_core_arr) = matched.physical.energy_fock_occ(&full_occ, &full_density, None).unwrap();
            let f_core = matrix(&f_core_arr);
            let m1 = retained.ref_occ.transpose() * &fc;
            let m2 = frame_ext.transpose() * &fc;
            let mut rhs1 = m1;
            rhs1.gemm(0.5, &cayley.b.transpose(), &m2, 1.0);
            let w1 = &cayley.p1 * &rhs1;
            let mut w2 = m2.clone();
            w2.gemm(-0.5, &cayley.b, &w1, 1.0);
            let direction: Vec<_> = (0..matched.external_dimension())
                .map(|k| ((k + 1) as f64 * 0.37).sin()).collect();
            let hv = matched.apply_core_hessian_qq(
                &retained, &cayley, &full_occ, &f_core, &m2, &rhs1, &w1, &w2, &direction,
            ).unwrap();
            let eps = 1e-6;
            let xp: Vec<_> = x[p..].iter().zip(&direction).map(|(a, b)| a + eps * b).collect();
            let xm: Vec<_> = x[p..].iter().zip(&direction).map(|(a, b)| a - eps * b).collect();
            let gp = matched.evaluate_with_retained(&retained, &xp, None).unwrap().gradient;
            let gm = matched.evaluate_with_retained(&retained, &xm, None).unwrap().gradient;
            let hessian_error = hv.iter().enumerate().map(|(k, value)| {
                (value - (gp[p + k] - gm[p + k]) / (2.0 * eps)).abs()
            }).fold(0.0_f64, f64::max);
            let (cc_gradient, _, _, _, _, _, _, _) = matched
                .closed_shell_cc_adjoints_and_pullback(&retained, &cayley, &full_occ).unwrap();
            let cc_energy = |xq: &[f64]| {
                let c = bipartite_cayley_occ(matched.nocc, nvir_q, xq).unwrap();
                let mut occupied = &retained.ref_occ * &c.u11;
                occupied.gemm(1.0, &frame_ext, &c.u21, 1.0);
                matched.evaluate_subspace_ccsd_t(
                    &retained, &occupied, &c,
                    &(0..matched.nocc).collect::<Vec<_>>(),
                    &(0..n0 - matched.nocc).collect::<Vec<_>>(),
                    &(0..nvir_q).collect::<Vec<_>>(),
                ).unwrap().3
            };
            let cc_fd = (cc_energy(&xp) - cc_energy(&xm)) / (2.0 * eps);
            let cc_analytic = cc_gradient.iter().zip(&direction).map(|(a, b)| a * b).sum::<f64>();
            let cc_error = (cc_analytic - cc_fd).abs();
            println!("BULK_ORBITAL_PARTIALS hessian_error={hessian_error:.3e} cc_analytic={cc_analytic:.12e} cc_fd={cc_fd:.12e} cc_error={cc_error:.3e}");
            assert!(hessian_error < 1e-7, "Bulk external Hessian mismatch {hessian_error:e}");
            assert!(cc_error < 1e-7, "Bulk CC orbital derivative mismatch {cc_error:e}");
        }
        let gradient = matched.analytical_closed_shell_delta_nuclear_gradient(&x).unwrap();
        assert!(gradient.iter().all(|v| v.is_finite()), "{name}: nonfinite gradient");
        let public = matched.nuclear_gradient(&x).unwrap();
        let (native_gradient, _) = native.stationary_nuclear_gradient_and_sigma(&opts).unwrap();
        let route_error = (&public - &native_gradient - &gradient)
            .iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(route_error < 1e-10, "{name}: public gradient missed analytical dispatch: {route_error:e}");
        for dir in 0..3 {
            assert!(gradient.column(dir).sum().abs() < 1e-10, "{name}: translation drift");
        }
        let delta_energy = |geometry: Structure| {
            let mut calc = method.clone().prepare(geometry).unwrap();
            let energy = calc.energy(&opts).unwrap();
            assert!(energy.convergence.converged);
            let state = calc.state().unwrap().unwrap().clone();
            let external = Wb97mVExternalSpace::from_native(&calc, &[1.0], 1).unwrap();
            let model =
                MatchedExternalWb97mV::prepare_from_space(&calc, &opts, &state, &external).unwrap();
            let zero = vec![0.0; model.dimension()];
            let (x, core, iterations) = model.minimize_external(&zero, None, 1e-8, 80).unwrap();
            if structure.periodic == PeriodicBoundary::Bulk {
                let residual = core.gradient[model.retained_dimension()..].iter()
                    .fold(0.0_f64, |norm, value| norm.hypot(*value));
                let norm = x.iter().fold(0.0_f64, |norm, value| norm.hypot(*value));
                println!("BULK_CORE_MINIMUM displaced iterations={iterations} residual={residual:.3e} energy={:.12e} x_norm={norm:.12e}", core.energy_hartree);
            }
            model.evaluate_corrected(&x).unwrap().energy_hartree - energy.total
        };
        let h = 2e-4;
        let mut signal = 0.0_f64;
        for (index, direction) in directions.iter().enumerate() {
            let displaced = |step: f64| {
                let mut geometry = structure.clone();
                for atom in 0..geometry.natoms {
                    for axis in 0..3 {
                        geometry.positions[atom][axis] += step * direction[[atom, axis]];
                    }
                }
                delta_energy(geometry)
            };
            let fd = (displaced(h) - displaced(-h)) / (2.0 * h);
            let analytic = (&gradient * direction).sum();
            if structure.periodic == PeriodicBoundary::Bulk {
                let fd_half = (displaced(h * 0.5) - displaced(-h * 0.5)) / h;
                let half_error = (analytic - fd_half).abs();
                println!("BULK_FD_STEP direction={index} analytic={analytic:.12e} h={fd:.12e} half_h={fd_half:.12e} difference={:.3e} half_error={half_error:.3e}", (fd - fd_half).abs());
                assert!(half_error < 5e-4, "{name}: half-step directional gradient mismatch {half_error:e}");
            }
            let error = (analytic - fd).abs();
            signal = signal.max(fd.abs());
            println!(
                "WGXTB_DELTA_FD {name} direction={index} analytic={analytic:.12e} fd={fd:.12e} error={error:.3e}"
            );
            assert!(error < 5e-4, "{name}: directional gradient mismatch {error:e}");
        }
        assert!(signal > 1e-4, "{name}: finite-difference signal is too small: {signal:e}");
    }

    #[test]
    fn analytical_wgxtb_dimer_gradient_matches_fd_oracle() {
        let structure = Structure::new(
            vec![Element::H; 4],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 1.41),
                Point3::new(0.0, 5.2, 0.1),
                Point3::new(0.1, 5.2, 1.52),
            ],
        ).unwrap();
        let separation = Array2::from_shape_fn((4, 3), |(atom, axis)| {
            if axis == 1 { if atom < 2 { -0.5 } else { 0.5 } } else { 0.0 }
        });
        let stretch = Array2::from_shape_fn((4, 3), |(atom, axis)| {
            if axis == 2 && atom < 2 { if atom == 0 { -0.5 } else { 0.5 } } else { 0.0 }
        });
        check_delta_gradient_directions("(H2)2", structure, 2, &[separation, stretch]);
    }

    #[test]
    fn periodic_xc_increment_and_tangent_match_fd() {
        let lattice = nalgebra::Matrix3::new(
            8.0, 0.4, 0.1,
            0.0, 9.0, 0.2,
            0.0, 0.0, 10.0,
        );
        let structure = Structure::new(
            vec![Element::H; 2],
            vec![Point3::new(0.4, 0.3, 0.5), Point3::new(6.95, 0.5, 0.65)],
        ).unwrap().with_lattice(mctc::io::Lattice::new(lattice), PeriodicBoundary::Bulk);
        let method = Gxtb::default().with_gamma_exchange_truncation(2.5, 3.5).unwrap();
        let build = |geometry: Structure| {
            let native = method.clone().prepare(geometry).unwrap();
            Wb97mVExternalSpace::from_native(&native, &[1.0], 1).unwrap()
        };
        let space = build(structure.clone());
        let n = space.physical.dimension();
        let full = DMatrix::from_fn(n, 1, |i, _| 0.4 * ((i + 1) as f64 * 0.7).sin());
        let reference = DMatrix::from_fn(n, 1, |i, _| 0.3 * ((i + 1) as f64 * 0.9).cos());
        let tangent = DMatrix::from_fn(n, 1, |i, _| 0.2 * ((i + 1) as f64 * 0.6).cos());
        let gradient = space.physical.xc_nuclear_and_param_gradient_increment(
            &full, &reference, &space.ao2atom,
        ).unwrap();
        let (_, _, tangent_gradient) = space.physical.xc_tangent_fock_and_nuclear_gradient(
            &full, &tangent, &space.ao2atom, true,
        ).unwrap();
        let energies = |geometry: Structure| {
            let displaced = build(geometry);
            let physical = &displaced.physical;
            let increment = physical.xc_energy_from_occ(&full).unwrap()
                - physical.xc_energy_from_occ(&reference).unwrap();
            let (_, _, fc, f_core) = physical.energy_fock_occ(&full, &density(&full, 1), None).unwrap();
            let vxc_c = fc - matrix(&f_core) * &full;
            let contracted = 2.0 * tangent.component_mul(&vxc_c).sum();
            (increment, contracted)
        };
        let h = 1e-5;
        let mut signal = 0.0_f64;
        for axis in 0..3 {
            let displaced = |step: f64| {
                let mut geometry = structure.clone();
                geometry.positions[0][axis] -= 0.5 * step;
                geometry.positions[1][axis] += 0.5 * step;
                energies(geometry)
            };
            let plus = displaced(h);
            let minus = displaced(-h);
            let fd = (plus.0 - minus.0) / (2.0 * h);
            let fd_tangent = (plus.1 - minus.1) / (2.0 * h);
            let analytic = 0.5 * (gradient[[1, axis]] - gradient[[0, axis]]);
            let analytic_tangent = 0.5 * (tangent_gradient[[1, axis]] - tangent_gradient[[0, axis]]);
            let error = (analytic - fd).abs();
            let tangent_error = (analytic_tangent - fd_tangent).abs();
            signal = signal.max(fd.abs()).max(fd_tangent.abs());
            println!("PERIODIC_XC_FD axis={axis} increment={analytic:.12e} fd={fd:.12e} error={error:.3e} tangent={analytic_tangent:.12e} fd={fd_tangent:.12e} error={tangent_error:.3e}");
            assert!(error < 2e-7, "periodic XC increment derivative mismatch {error:e}");
            assert!(tangent_error < 2e-7, "periodic XC tangent derivative mismatch {tangent_error:e}");
        }
        assert!(signal > 1e-4, "periodic XC FD signal is too small: {signal:e}");
    }

    #[test]
    fn analytical_wgxtb_bulk_gradient_matches_fd_oracle() {
        let lattice = nalgebra::Matrix3::new(
            8.0, 0.4, 0.1,
            0.0, 9.0, 0.2,
            0.0, 0.0, 10.0,
        );
        let structure = Structure::new(
            vec![Element::H; 2],
            vec![Point3::new(0.4, 0.3, 0.5), Point3::new(6.95, 0.5, 0.65)],
        ).unwrap().with_lattice(mctc::io::Lattice::new(lattice), PeriodicBoundary::Bulk);
        let directions = (0..3).map(|axis| {
            Array2::from_shape_fn((2, 3), |(atom, dir)| {
                if axis == dir { if atom == 0 { -0.5 } else { 0.5 } } else { 0.0 }
            })
        }).collect::<Vec<_>>();
        check_delta_gradient_directions("Bulk H2 across cell boundary", structure, 1, &directions);
    }

    #[test]
    fn analytical_wgxtb_gradients_match_fd_oracles() {
        let (h, li, o, nn) = (Element::H, Element::Lithium, Element::Oxygen, Element::Nitrogen);
        let molecules = vec![
            ("H2", vec![h, h], vec![[0.0, 0.0, 0.0], [0.1, 0.2, 1.45]], 0.0),
            ("LiH", vec![li, h], vec![[0.0, 0.0, 0.0], [0.2, -0.1, 3.05]], 0.0),
            (
                "H2O",
                vec![o, h, h],
                vec![[0.0, 0.1, 0.0], [0.15, 1.43, 1.107], [0.0, -1.43, 1.05]],
                0.0,
            ),
            (
                "NH3",
                vec![nn, h, h, h],
                vec![
                    [0.0, 0.0, 0.12],
                    [1.8, 0.1, -0.5],
                    [-0.9, 1.55, -0.45],
                    [-0.9, -1.58, -0.52],
                ],
                0.0,
            ),
            (
                "NH2-",
                vec![nn, h, h],
                vec![[0.0, 0.05, 0.0], [0.12, 1.48, 1.15], [0.0, -1.45, 1.10]],
                -1.0,
            ),
        ];

        let opts = ScfOptions {
            energy_threshold: 1e-12,
            density_threshold: 1e-10,
            max_iterations: 300,
            ..Default::default()
        };

        for (name, elements, pos, charge) in molecules {
            let mut structure = Structure::new(
                elements,
                pos.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect(),
            )
            .unwrap();
            structure.total_charge = charge;
            let mut calc = Gxtb::default().prepare(structure.clone()).unwrap();
            let nat_e = calc.energy(&opts).unwrap();
            assert!(nat_e.convergence.converged);
            let anchor = calc.state().unwrap().unwrap().clone();
            let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
            let matched =
                MatchedExternalWb97mV::prepare_from_space(&calc, &opts, &anchor, &space).unwrap();
            let zero = vec![0.0; matched.dimension()];
            let (x_opt, _, _iters) = matched.minimize_external(&zero, None, 1e-8, 80).unwrap();
            let _ev_opt = matched.evaluate_corrected(&x_opt).unwrap();

            let p = matched.retained_dimension();
            let q = matched.external_dimension();
            let retained_state = matched.prepare_retained(&x_opt[..p]).unwrap();
            let cayley_q = bipartite_cayley_occ(matched.nocc, matched.frame.ncols() - matched.native_coeff.nrows(), &x_opt[p..]).unwrap();
            let n0 = matched.native_coeff.nrows();
            let nvir_q = matched.frame.ncols() - n0;
            let frame_ext = matched.frame.columns(n0, nvir_q);
            let mut full_occ = &retained_state.ref_occ * &cayley_q.u11;
            full_occ.gemm(1.0, &frame_ext, &cayley_q.u21, 1.0);
            let full_density = density(&full_occ, matched.nocc);
            let (_, _, fc_full_occ, f_1e2e_full_arr) = matched
                .physical
                .energy_fock_occ(&full_occ, &full_density, None)
                .unwrap();
            let f_1e2e_full = matrix(&f_1e2e_full_arr);
            let m1_ext_base = retained_state.ref_occ.transpose() * &fc_full_occ;
            let m2_ext_base = frame_ext.transpose() * &fc_full_occ;
            let mut rhs1_base = m1_ext_base.clone();
            rhs1_base.gemm(0.5, &cayley_q.b.transpose(), &m2_ext_base, 1.0);
            let w1_base = &cayley_q.p1 * &rhs1_base;
            let mut w2_base = m2_ext_base.clone();
            w2_base.gemm(-0.5, &cayley_q.b, &w1_base, 1.0);

            // 1. Check apply_core_hessian_qq vs FD of g^core_q
            let vq: Vec<f64> = (0..q).map(|k| ((k + 1) as f64 * 0.37).sin()).collect();
            let hv_an = matched
                .apply_core_hessian_qq(
                    &retained_state,
                    &cayley_q,
                    &full_occ,
                    &f_1e2e_full,
                    &m2_ext_base,
                    &rhs1_base,
                    &w1_base,
                    &w2_base,
                    &vq,
                )
                .unwrap();
            let eps_h = 1e-6;
            let xq_p: Vec<f64> = x_opt[p..].iter().zip(&vq).map(|(x, v)| x + eps_h * v).collect();
            let xq_m: Vec<f64> = x_opt[p..].iter().zip(&vq).map(|(x, v)| x - eps_h * v).collect();
            let gp = matched.evaluate_with_retained(&retained_state, &xq_p, None).unwrap().gradient;
            let gm = matched.evaluate_with_retained(&retained_state, &xq_m, None).unwrap().gradient;
            let mut max_hv_err = 0.0_f64;
            for k in 0..q {
                let fd = (gp[p + k] - gm[p + k]) / (2.0 * eps_h);
                max_hv_err = max_hv_err.max((hv_an[k] - fd).abs());
            }

            // 2. Check grad_xq_cc vs FD of de_cc(x_q)
            let (grad_xq_cc, _, _, _, _, _, _, _) = matched
                .closed_shell_cc_adjoints_and_pullback(&retained_state, &cayley_q, &full_occ)
                .unwrap();
            let eval_de_cc = |xq_in: &[f64]| -> f64 {
                let cq = bipartite_cayley_occ(matched.nocc, nvir_q, xq_in).unwrap();
                let mut fo = &retained_state.ref_occ * &cq.u11;
                fo.gemm(1.0, &frame_ext, &cq.u21, 1.0);
                let occ_cols: Vec<usize> = (0..matched.nocc).collect();
                let vir_p_cols: Vec<usize> = (0..(n0 - matched.nocc)).collect();
                let vir_q_cols: Vec<usize> = (0..nvir_q).collect();
                matched
                    .evaluate_subspace_ccsd_t(
                        &retained_state,
                        &fo,
                        &cq,
                        &occ_cols,
                        &vir_p_cols,
                        &vir_q_cols,
                    )
                    .unwrap()
                    .3
            };
            let d_cc_an: f64 = grad_xq_cc.iter().zip(&vq).map(|(g, v)| g * v).sum();
            let d_cc_fd = (eval_de_cc(&xq_p) - eval_de_cc(&xq_m)) / (2.0 * eps_h);
            let cc_xq_err = (d_cc_an - d_cc_fd).abs();

            // 3. Check analytical_closed_shell_delta_nuclear_gradient vs displaced-SCF FD
            let g_delta_an = matched
                .analytical_closed_shell_delta_nuclear_gradient(&x_opt)
                .unwrap();
            let natoms = structure.natoms;
            let mut g_delta_fd = Array2::<f64>::zeros((natoms, 3));
            let h_r = 2e-4;
            for atom in 0..natoms - 1 {
                for dir in 0..3 {
                    let eval_disp = |delta: f64| -> f64 {
                        let mut s_pm = structure.clone();
                        s_pm.positions[atom][dir] += delta;
                        let mut c_pm = Gxtb::default().prepare(s_pm).unwrap();
                        let e_nat_pm = c_pm.energy(&opts).unwrap();
                        assert!(e_nat_pm.convergence.converged);
                        let anc_pm = c_pm.state().unwrap().unwrap().clone();
                        let sp_pm = Wb97mVExternalSpace::from_native(&c_pm, &[1.0], 0).unwrap();
                        let m_pm =
                            MatchedExternalWb97mV::prepare_from_space(&c_pm, &opts, &anc_pm, &sp_pm)
                                .unwrap();
                        let z_pm = vec![0.0; m_pm.dimension()];
                        let (x_pm, _, _) = m_pm.minimize_external(&z_pm, None, 1e-8, 80).unwrap();
                        let ev_pm = m_pm.evaluate_corrected(&x_pm).unwrap();
                        ev_pm.energy_hartree - e_nat_pm.total
                    };
                    let d1 = (eval_disp(h_r) - eval_disp(-h_r)) / (2.0 * h_r);
                    g_delta_fd[[atom, dir]] = d1;
                    g_delta_fd[[natoms - 1, dir]] -= d1;
                }
            }
            assert!(
                g_delta_an.iter().all(|v| v.is_finite()),
                "{name}: non-finite analytical delta nuclear gradient:\n{g_delta_an:?}"
            );
            assert!(
                g_delta_fd.iter().all(|v| v.is_finite()),
                "{name}: non-finite FD delta nuclear gradient:\n{g_delta_fd:?}"
            );
            let mut max_delta_err = 0.0_f64;
            for a in 0..natoms {
                for d in 0..3 {
                    max_delta_err = max_delta_err.max((g_delta_an[[a, d]] - g_delta_fd[[a, d]]).abs());
                }
            }
            let trans_sum = (0..3)
                .map(|d| g_delta_an.column(d).sum().abs())
                .fold(0.0_f64, f64::max);

            assert!(max_hv_err < 1e-7, "{name}: H_qq v_q mismatch {max_hv_err:e}");
            assert!(cc_xq_err < 1e-7, "{name}: grad_xq_cc mismatch {cc_xq_err:e}");
            assert!(trans_sum < 1e-12, "{name}: translational invariance violation {trans_sum:e}");
            assert!(
                max_delta_err < 5e-4,
                "{name}: analytical delta nuclear gradient mismatch {max_delta_err:e}\nanalytic:\n{g_delta_an:?}\nfd:\n{g_delta_fd:?}"
            );
        }

        // 4. Multi-fragment closed-shell ((H2)_2 dimer) and open-shell (H2+, CH3, O2) molecules
        let c_el = Element::Carbon;
        let extra_cases = vec![
            (
                "(H2)2",
                vec![h, h, h, h],
                vec![
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.41],
                    [0.0, 5.2, 0.1],
                    [0.1, 5.2, 1.52],
                ],
                0.0,
                0usize,
            ),
            (
                "H2+",
                vec![h, h],
                vec![[0.0, 0.0, 0.0], [0.1, -0.1, 2.02]],
                1.0,
                1usize,
            ),
            (
                "CH3",
                vec![c_el, h, h, h],
                vec![
                    [0.0, 0.0, 0.05],
                    [2.04, 0.05, -0.02],
                    [-1.05, 1.74, 0.03],
                    [-0.98, -1.79, -0.04],
                ],
                0.0,
                1usize,
            ),
            (
                "O2_triplet",
                vec![o, o],
                vec![[0.0, 0.0, 0.0], [0.1, 0.15, 2.30]],
                0.0,
                2usize,
            ),
        ];

        for (name, elements, pos, charge, unpaired) in extra_cases {
            let mut structure = Structure::new(
                elements,
                pos.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect(),
            )
            .unwrap();
            structure.total_charge = charge;
            structure.num_unpaired = unpaired;
            let method = if unpaired > 0 {
                Gxtb::default().with_spin_polarization()
            } else {
                Gxtb::default()
            };
            let mut calc = method.clone().prepare(structure.clone()).unwrap();
            let nat_e = calc.energy(&opts).unwrap();
            assert!(nat_e.convergence.converged);
            let anchor = calc.state().unwrap().unwrap().clone();
            let space = Wb97mVExternalSpace::from_native(&calc, &[1.0], 0).unwrap();
            let matched =
                MatchedExternalWb97mV::prepare_from_space(&calc, &opts, &anchor, &space).unwrap();
            let zero = vec![0.0; matched.dimension()];
            let (x_opt, _, _) = matched.minimize_external(&zero, None, 1e-8, 80).unwrap();

            let g_delta_an = if matched.nspin == 1 {
                matched
                    .analytical_closed_shell_delta_nuclear_gradient(&x_opt)
                    .unwrap()
            } else {
                matched
                    .analytical_open_shell_delta_nuclear_gradient(&x_opt)
                    .unwrap()
            };
            let natoms = structure.natoms;
            let mut g_delta_fd = Array2::<f64>::zeros((natoms, 3));
            let h_r = 2e-4;
            for atom in 0..natoms - 1 {
                for dir in 0..3 {
                    let eval_disp = |delta: f64| -> f64 {
                        let mut s_pm = structure.clone();
                        s_pm.positions[atom][dir] += delta;
                        let mut c_pm = method.clone().prepare(s_pm).unwrap();
                        let e_nat_pm = c_pm.energy(&opts).unwrap();
                        assert!(e_nat_pm.convergence.converged);
                        let anc_pm = c_pm.state().unwrap().unwrap().clone();
                        let sp_pm = Wb97mVExternalSpace::from_native(&c_pm, &[1.0], 0).unwrap();
                        let m_pm =
                            MatchedExternalWb97mV::prepare_from_space(&c_pm, &opts, &anc_pm, &sp_pm)
                                .unwrap();
                        let z_pm = vec![0.0; m_pm.dimension()];
                        let (x_pm, _, _) = m_pm.minimize_external(&z_pm, None, 1e-8, 80).unwrap();
                        let ev_pm = m_pm.evaluate_corrected(&x_pm).unwrap();
                        ev_pm.energy_hartree - e_nat_pm.total
                    };
                    let d1 = (eval_disp(h_r) - eval_disp(-h_r)) / (2.0 * h_r);
                    g_delta_fd[[atom, dir]] = d1;
                    g_delta_fd[[natoms - 1, dir]] -= d1;
                }
            }
            let mut max_delta_err = 0.0_f64;
            for a in 0..natoms {
                for d in 0..3 {
                    max_delta_err =
                        max_delta_err.max((g_delta_an[[a, d]] - g_delta_fd[[a, d]]).abs());
                }
            }
            let trans_sum = (0..3)
                .map(|d| g_delta_an.column(d).sum().abs())
                .fold(0.0_f64, f64::max);
            assert!(
                trans_sum < 1e-12,
                "{name}: translational invariance violation {trans_sum:e}"
            );
            assert!(
                max_delta_err < 5e-4,
                "{name}: analytical delta nuclear gradient mismatch {max_delta_err:e}\nanalytic:\n{g_delta_an:?}\nfd:\n{g_delta_fd:?}"
            );
        }
    }

    #[test]
    fn wgxtb_analytical_polarizability_and_dipole_derivatives_match_fd_closed_and_open_shell() {
        let h = Element::from_symbol("H").unwrap();
        let c_el = Element::from_symbol("C").unwrap();
        let n_el = Element::from_symbol("N").unwrap();
        let o_el = Element::from_symbol("O").unwrap();
        let cases = [
            (
                "H2O (closed)",
                vec![o_el, h, h],
                vec![[0.0, 0.1, 0.0], [0.15, 1.43, 1.107], [0.0, -1.43, 1.05]],
                0.0,
                0usize,
            ),
            (
                "NH2 (doublet)",
                vec![n_el, h, h],
                vec![
                    [0.0, 0.05, 0.0],
                    [0.12, 1.48, 1.15],
                    [0.0, -1.45, 1.10],
                ],
                0.0,
                1usize,
            ),
            (
                "CH3 (doublet)",
                vec![c_el, h, h, h],
                vec![
                    [0.0, 0.0, 0.05],
                    [2.04, 0.05, -0.02],
                    [-1.05, 1.74, 0.03],
                    [-0.98, -1.79, -0.04],
                ],
                0.0,
                1usize,
            ),
            (
                "O2 (triplet)",
                vec![o_el, o_el],
                vec![[0.0, 0.0, 0.0], [0.1, 0.15, 2.30]],
                0.0,
                2usize,
            ),
        ];

        for (name, elements, pos, charge, unpaired) in cases {
            let mut structure = Structure::new(
                elements,
                pos.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect(),
            )
            .unwrap();
            structure.total_charge = charge;
            structure.num_unpaired = unpaired;
            let method = if unpaired > 0 {
                WgxtbModel::default()
                    .with_orbital_convergence(1e-7, 40)
                    .with_spin_polarization()
            } else {
                WgxtbModel::default().with_orbital_convergence(1e-7, 40)
            };
            let g_method = if unpaired > 0 {
                Gxtb::default().with_spin_polarization()
            } else {
                Gxtb::default()
            };
            let mut opts = ScfOptions {
                energy_threshold: 1e-12,
                density_threshold: 1e-10,
                max_iterations: 200,
                ..ScfOptions::default()
            };
            if unpaired == 2 && structure.natoms == 2 {
                opts.initial_magnetic_moments = Some(vec![1.0, 1.0]);
            }
            let mut calc = method.clone().prepare(structure.clone()).unwrap();
            let (pol_an, dmu_an) = calc
                .analytical_polarizability_and_dipole_derivatives(&opts)
                .unwrap();

            let eval_dipole_tight = |s_disp: Structure, field: Option<[f64; 3]>| -> [f64; 3] {
                let mut f_opts = opts.clone();
                f_opts.external_electric_field = field;
                let mut c_pm = g_method.clone().prepare(s_disp.clone()).unwrap();
                let e_nat_pm = c_pm.energy(&f_opts).unwrap();
                assert!(e_nat_pm.convergence.converged);
                let anc_pm = c_pm.state().unwrap().unwrap().clone();
                let mut sp_pm = Wb97mVExternalSpace::from_native(&c_pm, &[1.0], 0).unwrap();
                if let Some(f_vec) = field {
                    for (ax, &fv) in f_vec.iter().enumerate() {
                        if fv != 0.0 {
                            sp_pm.physical.hcore.scaled_add(fv, &sp_pm.dipoles[ax]);
                        }
                    }
                }
                let m_pm =
                    MatchedExternalWb97mV::prepare_from_space(&c_pm, &f_opts, &anc_pm, &sp_pm)
                        .unwrap();
                let z_pm = vec![0.0; m_pm.dimension()];
                let (x_pm, _, _) = m_pm.minimize_external(&z_pm, None, 1e-8, 80).unwrap();
                let p_det = m_pm.determinant_density(&x_pm).unwrap();
                let mut dip = [0.0_f64; 3];
                for (&z_val, pos) in sp_pm.valence_charges.iter().zip(&s_disp.positions) {
                    dip[0] += z_val * pos.x;
                    dip[1] += z_val * pos.y;
                    dip[2] += z_val * pos.z;
                }
                for (ax, d_mat) in sp_pm.dipoles.iter().enumerate() {
                    let elec: f64 = p_det.iter().zip(d_mat.iter()).map(|(p, d)| p * d).sum();
                    dip[ax] -= elec;
                }
                dip
            };

            let f_step = 5e-4;
            let mut pol_fd_tensor = [[0.0_f64; 3]; 3];
            for gamma in 0..3 {
                let mut fp = [0.0_f64; 3];
                fp[gamma] = f_step;
                let dp = eval_dipole_tight(structure.clone(), Some(fp));
                let mut fm = [0.0_f64; 3];
                fm[gamma] = -f_step;
                let dm = eval_dipole_tight(structure.clone(), Some(fm));
                for beta in 0..3 {
                    pol_fd_tensor[beta][gamma] = (dp[beta] - dm[beta]) / (2.0 * f_step);
                }
            }

            let natoms = structure.natoms;
            let step = 1e-4;
            let mut dmu_fd = Array2::<f64>::zeros((3 * natoms, 3));
            for atom in 0..natoms - 1 {
                for axis in 0..3 {
                    let mut plus = structure.clone();
                    plus.positions[atom][axis] += step;
                    let mu_p = eval_dipole_tight(plus, None);

                    let mut minus = structure.clone();
                    minus.positions[atom][axis] -= step;
                    let mu_m = eval_dipole_tight(minus, None);

                    for comp in 0..3 {
                        let dval = (mu_p[comp] - mu_m[comp]) / (2.0 * step);
                        dmu_fd[[3 * atom + axis, comp]] = dval;
                        dmu_fd[[3 * (natoms - 1) + axis, comp]] -= dval;
                    }
                }
            }

            let mut max_pol_err = 0.0_f64;
            for r in 0..3 {
                for c in 0..3 {
                    max_pol_err =
                        max_pol_err.max((pol_an.tensor_au[r][c] - pol_fd_tensor[r][c]).abs());
                }
            }
            let mut max_dmu_err = 0.0_f64;
            for dof in 0..(3 * natoms) {
                for comp in 0..3 {
                    max_dmu_err = max_dmu_err.max((dmu_an[[dof, comp]] - dmu_fd[[dof, comp]]).abs());
                }
            }
            println!(
                "{name}: iso_pol={:.4} max_pol_err={max_pol_err:.3e} max_dmu_err={max_dmu_err:.3e}",
                pol_an.isotropic_au
            );
            assert!(
                max_pol_err < 2e-3,
                "{name}: polarizability mismatch {max_pol_err:e}\nan={:?}\nfd={:?}",
                pol_an.tensor_au,
                pol_fd_tensor
            );
            assert!(
                max_dmu_err < 1e-3,
                "{name}: dipole derivative mismatch {max_dmu_err:e}\nan={dmu_an:?}\nfd={dmu_fd:?}"
            );
        }
    }
}
