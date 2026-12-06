use super::metric::solve_spd_conditioned;
use super::{gaussian_3c_overlap_1d_table, unit_s, DensityFittingScreeningStats, Eri3cBuilder};
use crate::integrals::{
    effective_coeffs, quartet_into_scratch, quartet_into_scratch_erf, Engine, EriKernel,
    QuartetScratch,
};
use crate::shell::{Basis, Shell};
use crate::spherical::{shell_transform, transform_block};
use crate::IntegralError;

mod overlap_grad;

impl Basis {
    /// 2-center Coulomb metric `(P|Q) = ∫∫ φ_P(1) r₁₂⁻¹ φ_Q(2) d1 d2` over
    /// `self` as the **auxiliary** basis.
    ///
    /// Row-major `[naux, naux]` with `naux = self.nao()`, kind-aware (spherical
    /// shells contribute their `2l+1` components). The matrix is **exactly
    /// symmetric**: each canonical shell pair is evaluated once and mirrored,
    /// so `(P|Q)` and `(Q|P)` are the same `f64`.
    #[must_use]
    pub fn eri_2c(&self) -> Vec<f64> {
        self.eri_2c_with(Engine::Auto)
    }

    /// Like [`Basis::eri_2c`] but forces a specific [`Engine`] (or
    /// [`Engine::Auto`]). Both engines produce the same metric to tolerance.
    #[must_use]
    pub fn eri_2c_with(&self, engine: Engine) -> Vec<f64> {
        let naux = self.nao();
        let mut out = vec![0.; naux * naux];
        self.fill_metric_lower(
            faer::MatMut::from_column_major_slice_mut(&mut out, naux, naux),
            engine,
            0.,
        );
        for i in 0..naux {
            for j in 0..i {
                out[i * naux + j] = out[j * naux + i];
            }
        }
        out
    }

    /// Each worker owns a disjoint panel of columns in the final factor buffer.
    pub(super) fn fill_metric_lower(
        &self,
        mut matrix: faer::MatMut<'_, f64>,
        engine: Engine,
        shift: f64,
    ) {
        let offs = self.offsets();
        let shells = self.shells();
        let eff: Vec<Vec<f64>> = shells.iter().map(effective_coeffs).collect();
        let c2s: Vec<Option<Vec<f64>>> = shells.iter().map(shell_transform).collect();
        let dummies: Vec<Shell> = shells.iter().map(|s| unit_s(s.center())).collect();
        let unit_eff = [1.0];
        let mut columns = Vec::with_capacity(shells.len());
        for (q, shell) in shells.iter().enumerate() {
            let (panel, tail) = matrix.split_at_col_mut(shell.n_func());
            columns.push((q, panel));
            matrix = tail;
        }
        let fill = |scratch: &mut QuartetScratch,
                    (q, mut panel): (usize, faer::MatMut<'_, f64>)| {
            let sq = &shells[q];
            for (p, sp) in shells.iter().enumerate().skip(q) {
                let len = quartet_into_scratch(
                    scratch,
                    engine,
                    [sp, &dummies[p], sq, &dummies[q]],
                    [&eff[p], &unit_eff, &eff[q], &unit_eff],
                    [c2s[p].as_deref(), None, c2s[q].as_deref(), None],
                );
                let (np, nq) = (sp.n_func(), sq.n_func());
                debug_assert_eq!(len, np * nq);
                for a in 0..np {
                    let b_end = if p == q { a + 1 } else { nq };
                    for b in 0..b_end {
                        let row = offs[p] + a;
                        let column = offs[q] + b;
                        debug_assert!(row >= column);
                        let mut value = scratch.block[a * nq + b];
                        if row == column {
                            value += shift;
                        }
                        panel[(row, b)] = value;
                    }
                }
            }
        };
        #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
        {
            use rayon::prelude::*;
            columns
                .into_par_iter()
                .for_each_init(QuartetScratch::default, fill);
        }
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            let mut scratch = QuartetScratch::default();
            for panel in columns {
                fill(&mut scratch, panel);
            }
        }
    }

    /// Build an RI-J / density-fitted Coulomb matrix from a row-major AO density.
    ///
    /// This forms the Coulomb-metric projection
    /// `J_μν ≈ Σ_P (μν|P) c_P`, with `Σ_Q (P|Q)c_Q = Σ_λσ P_λσ(λσ|P)`.
    /// The returned matrix is row-major `[nao, nao]`. The auxiliary basis is
    /// supplied explicitly so callers can choose a real JK-fitting basis once
    /// one is available locally.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`,
    /// or [`IntegralError::MetricNotPositiveDefinite`] if the auxiliary Coulomb
    /// metric cannot be Cholesky factored.
    pub fn density_fitted_coulomb_matrix(
        &self,
        aux: &Basis,
        density: &[f64],
    ) -> Result<Vec<f64>, IntegralError> {
        let nao = self.nao();
        let expected = nao * nao;
        if density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            });
        }

        let builder = self.eri_3c_builder(aux);
        let rhs = builder.contract_density(density)?;
        let coeff = solve_spd_conditioned(&aux.eri_2c(), &rhs)?;
        builder.project_coefficients(&coeff)
    }

    /// Like [`Basis::density_fitted_coulomb_matrix`], but skips 3-center shell
    /// triples whose Schwarz bound `Q[i,j] * QP[p]` is below `tau`.
    ///
    /// This convenience method computes main and auxiliary Schwarz bounds
    /// internally. SCF drivers should cache [`Basis::schwarz_bounds`] and
    /// [`Basis::schwarz_aux_bounds`] and call
    /// [`Basis::density_fitted_coulomb_matrix_screened_with_bounds`].
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`,
    /// or [`IntegralError::MetricNotPositiveDefinite`] if the auxiliary Coulomb
    /// metric cannot be Cholesky factored.
    pub fn density_fitted_coulomb_matrix_screened(
        &self,
        aux: &Basis,
        density: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, DensityFittingScreeningStats), IntegralError> {
        let schwarz_bounds = self.schwarz_bounds();
        let aux_schwarz_bounds = aux.schwarz_aux_bounds();
        self.density_fitted_coulomb_matrix_screened_with_bounds(
            aux,
            density,
            &schwarz_bounds,
            &aux_schwarz_bounds,
            tau,
        )
    }

    /// Cached-bounds variant of
    /// [`Basis::density_fitted_coulomb_matrix_screened`].
    ///
    /// `schwarz_bounds` must be the row-major `n_shell * n_shell` array returned
    /// by [`Basis::schwarz_bounds`]. `aux_schwarz_bounds` must be the per-aux-shell
    /// array returned by [`Basis::schwarz_aux_bounds`].
    ///
    /// The returned screening stats describe one 3-center sweep; the density
    /// contraction and AO projection use the same shell-triple predicate.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`,
    /// `schwarz_bounds.len() != n_shell²`, or
    /// `aux_schwarz_bounds.len() != n_aux_shell`; or
    /// [`IntegralError::MetricNotPositiveDefinite`] if the auxiliary Coulomb
    /// metric cannot be Cholesky factored.
    pub fn density_fitted_coulomb_matrix_screened_with_bounds(
        &self,
        aux: &Basis,
        density: &[f64],
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, DensityFittingScreeningStats), IntegralError> {
        let builder = self.eri_3c_builder(aux);
        let (rhs, stats) =
            builder.contract_density_screened(density, schwarz_bounds, aux_schwarz_bounds, tau)?;
        let coeff = solve_spd_conditioned(&aux.eri_2c(), &rhs)?;
        let (out, projection_stats) = builder.project_coefficients_screened(
            &coeff,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )?;
        debug_assert_eq!(stats, projection_stats);
        Ok((out, stats))
    }

    /// 2-center metric over the chosen [`EriKernel`] — layout identical to
    /// [`Basis::eri_2c`] (row-major `[naux, naux]`, exactly symmetric).
    ///
    /// [`EriKernel::Coulomb`] routes to [`Basis::eri_2c`] itself (bit-identical
    /// output); [`EriKernel::Erf`] evaluates `(P| erf(ω·r₁₂)/r₁₂ |Q)` via the
    /// same zero-exponent unit-`s` dummy construction, on the Rys engine (see
    /// [`Basis::eri_kernel`]).
    ///
    /// # Panics
    /// Panics if `k` is `Erf { omega }` with `ω ≤ 0`, NaN, or infinite.
    #[must_use]
    pub fn eri_2c_kernel(&self, k: EriKernel) -> Vec<f64> {
        match k {
            EriKernel::Coulomb => return self.eri_2c(),
            EriKernel::Erf { omega } => crate::integrals::check_erf_omega(omega),
            EriKernel::Erfc { omega } => crate::integrals::check_erfc_omega(omega),
        }
        let naux = self.nao();
        let offs = self.offsets();
        let shells = self.shells();
        let eff: Vec<Vec<f64>> = shells.iter().map(effective_coeffs).collect();
        let c2s: Vec<Option<Vec<f64>>> = shells.iter().map(shell_transform).collect();
        let dummies: Vec<Shell> = shells.iter().map(|s| unit_s(s.center())).collect();
        let unit_eff = [1.0];
        let mut out = vec![0.0; naux * naux];
        let mut scratch = QuartetScratch::default();
        for (p, sp) in shells.iter().enumerate() {
            for (q, sq) in shells.iter().enumerate().take(p + 1) {
                let quartet = [sp, &dummies[p], sq, &dummies[q]];
                let coeffs = [&eff[p][..], &unit_eff, &eff[q], &unit_eff];
                let mats = [c2s[p].as_deref(), None, c2s[q].as_deref(), None];
                let len = match k {
                    EriKernel::Coulomb => unreachable!(),
                    EriKernel::Erf { omega } => {
                        quartet_into_scratch_erf(&mut scratch, quartet, coeffs, mats, omega)
                    }
                    EriKernel::Erfc { omega } => crate::integrals::quartet_into_scratch_erfc(
                        &mut scratch,
                        quartet,
                        coeffs,
                        mats,
                        omega,
                    ),
                };
                let (np, nq) = (sp.n_func(), sq.n_func());
                debug_assert_eq!(len, np * nq);
                for a in 0..np {
                    for b in 0..nq {
                        let v = scratch.block[a * nq + b];
                        out[(offs[p] + a) * naux + offs[q] + b] = v;
                        out[(offs[q] + b) * naux + offs[p] + a] = v;
                    }
                }
            }
        }
        out
    }

    /// One rectangular two-center metric shell block between two bases.
    ///
    /// The result is row-major `[n_p, n_q]`, with the shell from `other`
    /// varying fastest. Only this pair is evaluated; no self blocks or
    /// full-basis metric are generated. The contraction and spherical
    /// transforms match [`Basis::eri_2c_kernel`].
    ///
    /// # Panics
    /// Panics for an invalid shell index or an invalid erf range parameter.
    #[must_use]
    pub fn eri_2c_block_kernel(
        &self,
        other: &Basis,
        psh: usize,
        qsh: usize,
        kernel: EriKernel,
    ) -> Vec<f64> {
        let sp = &self.shells()[psh];
        let sq = &other.shells()[qsh];
        let dp = unit_s(sp.center());
        let dq = unit_s(sq.center());
        let ep = effective_coeffs(sp);
        let eq = effective_coeffs(sq);
        let tp = shell_transform(sp);
        let tq = shell_transform(sq);
        let unit_eff = [1.0];
        let shells = [sp, &dp, sq, &dq];
        let coeffs = [ep.as_slice(), &unit_eff, eq.as_slice(), &unit_eff];
        let transforms = [tp.as_deref(), None, tq.as_deref(), None];
        let mut scratch = QuartetScratch::default();
        let len = match kernel {
            EriKernel::Coulomb => {
                quartet_into_scratch(&mut scratch, Engine::Auto, shells, coeffs, transforms)
            }
            EriKernel::Erf { omega } => {
                crate::integrals::check_erf_omega(omega);
                quartet_into_scratch_erf(&mut scratch, shells, coeffs, transforms, omega)
            }
            EriKernel::Erfc { omega } => {
                crate::integrals::check_erfc_omega(omega);
                crate::integrals::quartet_into_scratch_erfc(
                    &mut scratch,
                    shells,
                    coeffs,
                    transforms,
                    omega,
                )
            }
        };
        debug_assert_eq!(len, sp.n_func() * sq.n_func());
        scratch.block[..len].to_vec()
    }

    /// One 3-center Coulomb shell block `(ij|P)`: shells `ish, jsh` over `self`
    /// (the main basis), shell `psh` over `aux` (the auxiliary basis).
    ///
    /// Row-major `[n_i, n_j, n_p]` with **`P` fastest-varying** (so a
    /// per-shell-pair GEMM against the metric is contiguous), kind-aware like
    /// [`Basis::eri_block`]: `n_x` is the shell's `n_func` (`n_cart` for
    /// Cartesian, `2l+1` for spherical) in the usual component order.
    #[must_use]
    pub fn eri_3c_block(&self, aux: &Basis, ish: usize, jsh: usize, psh: usize) -> Vec<f64> {
        self.eri_3c_block_with(Engine::Auto, aux, ish, jsh, psh)
    }

    /// One three-center overlap shell block `integral(phi_i phi_j chi_p)`, as
    /// used by CP2K LRIGPW's local density projection.
    ///
    /// The output is row-major `[n_i, n_j, n_p]`, with `p` fastest. Each
    /// Cartesian primitive triple is integrated exactly before the usual
    /// per-shell Cartesian-to-spherical transforms are applied.
    #[must_use]
    pub fn overlap_3c_block(&self, aux: &Basis, ish: usize, jsh: usize, psh: usize) -> Vec<f64> {
        let si = &self.shells()[ish];
        let sj = &self.shells()[jsh];
        let sp = &aux.shells()[psh];
        let components_i = crate::math::am::cart_components(si.l());
        let components_j = crate::math::am::cart_components(sj.l());
        let components_p = crate::math::am::cart_components(sp.l());
        let mut cartesian = vec![0.0; si.n_cart() * sj.n_cart() * sp.n_cart()];

        for primitive_i in 0..si.n_prim() {
            for primitive_j in 0..sj.n_prim() {
                for primitive_p in 0..sp.n_prim() {
                    let scale = si.primitive_coeff(primitive_i)
                        * sj.primitive_coeff(primitive_j)
                        * sp.primitive_coeff(primitive_p);
                    let exponents = [
                        si.exponents()[primitive_i],
                        sj.exponents()[primitive_j],
                        sp.exponents()[primitive_p],
                    ];
                    let centers = [si.center(), sj.center(), sp.center()];
                    let maximum_powers = [si.l(), sj.l(), sp.l()];
                    let axis_tables: [Vec<f64>; 3] = std::array::from_fn(|axis| {
                        gaussian_3c_overlap_1d_table(
                            maximum_powers,
                            exponents,
                            [centers[0][axis], centers[1][axis], centers[2][axis]],
                        )
                    });
                    let axis_index = |powers: [usize; 3]| {
                        (powers[0] * (maximum_powers[1] + 1) + powers[1]) * (maximum_powers[2] + 1)
                            + powers[2]
                    };
                    for (function_i, powers_i) in components_i.iter().enumerate() {
                        for (function_j, powers_j) in components_j.iter().enumerate() {
                            for (function_p, powers_p) in components_p.iter().enumerate() {
                                let mut value = scale;
                                for axis in 0..3 {
                                    value *= axis_tables[axis][axis_index([
                                        powers_i[axis],
                                        powers_j[axis],
                                        powers_p[axis],
                                    ])];
                                }
                                cartesian[(function_i * sj.n_cart() + function_j) * sp.n_cart()
                                    + function_p] += value;
                            }
                        }
                    }
                }
            }
        }

        let transform_i = shell_transform(si);
        let transform_j = shell_transform(sj);
        let transform_p = shell_transform(sp);
        transform_block(
            cartesian,
            &[si.n_cart(), sj.n_cart(), sp.n_cart()],
            &[
                transform_i.as_deref(),
                transform_j.as_deref(),
                transform_p.as_deref(),
            ],
        )
    }

    /// Like [`Basis::eri_3c_block`] but forces a specific [`Engine`] (or
    /// [`Engine::Auto`]). Both engines produce the same block to tolerance.
    #[must_use]
    pub fn eri_3c_block_with(
        &self,
        engine: Engine,
        aux: &Basis,
        ish: usize,
        jsh: usize,
        psh: usize,
    ) -> Vec<f64> {
        let s = self.shells();
        let (si, sj) = (&s[ish], &s[jsh]);
        let sp = &aux.shells()[psh];
        let dummy = unit_s(sp.center());
        let (mi, mj, mp) = (
            shell_transform(si),
            shell_transform(sj),
            shell_transform(sp),
        );
        let mut scratch = QuartetScratch::default();
        let len = quartet_into_scratch(
            &mut scratch,
            engine,
            [si, sj, sp, &dummy],
            [
                &effective_coeffs(si),
                &effective_coeffs(sj),
                &effective_coeffs(sp),
                &[1.0],
            ],
            [mi.as_deref(), mj.as_deref(), mp.as_deref(), None],
        );
        scratch.block[..len].to_vec()
    }

    /// One 3-center shell block over the chosen [`EriKernel`] — layout identical
    /// to [`Basis::eri_3c_block`] (row-major `[n_i, n_j, n_p]`, `P` fastest).
    ///
    /// [`EriKernel::Coulomb`] routes to [`Basis::eri_3c_block`] itself
    /// (bit-identical output); [`EriKernel::Erf`] evaluates
    /// `(ij| erf(ω·r₁₂)/r₁₂ |P)` via the same zero-exponent unit-`s` dummy
    /// construction, on the Rys engine (see [`Basis::eri_kernel`]). The Coulomb
    /// Schwarz factors ([`Basis::schwarz_bounds`] / [`Basis::schwarz_aux_bounds`])
    /// remain valid upper bounds for the attenuated blocks (`erf(ωr)/r ≤ 1/r`).
    ///
    /// # Panics
    /// Panics if `k` is `Erf { omega }` with `ω ≤ 0`, NaN, or infinite.
    #[must_use]
    pub fn eri_3c_block_kernel(
        &self,
        aux: &Basis,
        ish: usize,
        jsh: usize,
        psh: usize,
        k: EriKernel,
    ) -> Vec<f64> {
        match k {
            EriKernel::Coulomb => return self.eri_3c_block(aux, ish, jsh, psh),
            EriKernel::Erf { omega } => crate::integrals::check_erf_omega(omega),
            EriKernel::Erfc { omega } => crate::integrals::check_erfc_omega(omega),
        }
        let s = self.shells();
        let (si, sj) = (&s[ish], &s[jsh]);
        let sp = &aux.shells()[psh];
        let dummy = unit_s(sp.center());
        let (mi, mj, mp) = (
            shell_transform(si),
            shell_transform(sj),
            shell_transform(sp),
        );
        let mut scratch = QuartetScratch::default();
        let quartet = [si, sj, sp, &dummy];
        let eff_i = effective_coeffs(si);
        let eff_j = effective_coeffs(sj);
        let eff_p = effective_coeffs(sp);
        let coeffs = [&eff_i[..], &eff_j, &eff_p, &[1.0]];
        let mats = [mi.as_deref(), mj.as_deref(), mp.as_deref(), None];
        let len = match k {
            EriKernel::Coulomb => unreachable!(),
            EriKernel::Erf { omega } => {
                quartet_into_scratch_erf(&mut scratch, quartet, coeffs, mats, omega)
            }
            EriKernel::Erfc { omega } => crate::integrals::quartet_into_scratch_erfc(
                &mut scratch,
                quartet,
                coeffs,
                mats,
                omega,
            ),
        };
        scratch.block[..len].to_vec()
    }

    /// Auxiliary-side Schwarz factors over `self` as the aux basis, one per
    /// shell: `QP[p] = sqrt(max_{μ∈p} (μ|μ))` with `(μ|μ)` the diagonal of the
    /// 2-center block `(p|p)`.
    ///
    /// Together with the main-basis [`Basis::schwarz_bounds`] this bounds every
    /// 3-center integral: `|(μν|P)| ≤ Q[i,j] · QP[p]` for `μν` in shell pair
    /// `(i, j)` and `P` in aux shell `p` (Cauchy–Schwarz in the Coulomb inner
    /// product). Kind-aware, like the 4-center bounds.
    #[must_use]
    pub fn schwarz_aux_bounds(&self) -> Vec<f64> {
        self.schwarz_aux_bounds_with(Engine::Auto)
    }

    /// Like [`Basis::schwarz_aux_bounds`] but with a forced [`Engine`]. The
    /// bound is engine-independent to tolerance.
    #[must_use]
    pub fn schwarz_aux_bounds_with(&self, engine: Engine) -> Vec<f64> {
        let shells = self.shells();
        let eff: Vec<Vec<f64>> = shells.iter().map(effective_coeffs).collect();
        let c2s: Vec<Option<Vec<f64>>> = shells.iter().map(shell_transform).collect();
        let unit_eff = [1.0];
        let mut scratch = QuartetScratch::default();
        let mut bounds = Vec::with_capacity(shells.len());
        for (p, sp) in shells.iter().enumerate() {
            let dummy = unit_s(sp.center());
            let len = quartet_into_scratch(
                &mut scratch,
                engine,
                [sp, &dummy, sp, &dummy],
                [&eff[p], &unit_eff, &eff[p], &unit_eff],
                [c2s[p].as_deref(), None, c2s[p].as_deref(), None],
            );
            let np = sp.n_func();
            debug_assert_eq!(len, np * np);
            let mut mx = 0.0_f64;
            for mu in 0..np {
                mx = mx.max(scratch.block[mu * np + mu].abs());
            }
            bounds.push(mx.sqrt());
        }
        bounds
    }

    /// Create a parallel-ready [`Eri3cBuilder`] filling `(ij|P)` with `ij` over
    /// `self` (the main basis) and `P` over `aux`, with the default
    /// [`Engine::Auto`] dispatch. Equivalent to [`Eri3cBuilder::new`].
    #[must_use]
    pub fn eri_3c_builder<'a>(&'a self, aux: &'a Basis) -> Eri3cBuilder<'a> {
        Eri3cBuilder::new(self, aux)
    }
}
