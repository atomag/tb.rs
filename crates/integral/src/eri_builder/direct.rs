use super::{
    quartet_into_scratch, quartet_into_scratch_erf, scatter_4fold, shell_pair_bound,
    shell_pair_bounds_len_ok, CoulombBatchSink, CoulombContractSink, CoulombScreeningStats,
    EriBuilder, EriKernel, EriSink, IntegralError, QuartetScratch, Range,
};

impl<'b> EriBuilder<'b> {
    /// Contract the current two-electron kernel directly with a row-major AO
    /// density matrix `P`, returning the row-major Coulomb-like matrix
    /// `J(μν) = Σ_λσ P(λσ) (μν|λσ)`.
    ///
    /// This drives the same bra-pair sweep as [`EriBuilder::build`] but never
    /// materializes the `nao⁴` tensor. With the default [`EriKernel::Coulomb`] this
    /// is the ordinary Coulomb build used by Hartree-Fock/DFT SCF. If
    /// [`EriBuilder::kernel`] selected another kernel, the same density contraction
    /// is applied to that kernel.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`.
    pub fn contract_coulomb(&self, density: &[f64]) -> Result<Vec<f64>, IntegralError> {
        let expected = self.nao * self.nao;
        if density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            });
        }

        let mut out = vec![0.0; expected];
        let mut sink = CoulombContractSink {
            nao: self.nao,
            density,
            out: &mut out,
        };
        for &(i, j) in &self.plan.pairs {
            self.run_bra_pair(i, j, &mut sink);
        }
        Ok(out)
    }

    /// Like [`EriBuilder::contract_coulomb`], but skip shell-pair products whose
    /// Cauchy-Schwarz bound `Q[i,j] * Q[k,l]` is below `tau`.
    ///
    /// `schwarz_bounds` is either the row-major `n_shell * n_shell` array from
    /// [`Basis::schwarz_bounds`] or the canonical pair-packed
    /// `n_shell(n_shell+1)/2` triangle from [`Basis::schwarz_pair_bounds`] — the
    /// screen only ever reads canonical pairs, and the two layouts carry
    /// bitwise-identical values there. Passing cached bounds avoids rebuilding
    /// them in every SCF cycle.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`
    /// or `schwarz_bounds` is neither `n_shell²` nor `n_shell(n_shell+1)/2` long.
    pub fn contract_coulomb_screened(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, CoulombScreeningStats), IntegralError> {
        self.contract_coulomb_screened_range(density, schwarz_bounds, tau, 0..self.plan.pairs.len())
    }

    /// Contract a batch of AO densities in one screened shell-quartet sweep.
    ///
    /// `densities` is pair-major `[nao², nset]`: all set values for one AO
    /// pair are contiguous. This makes the innermost density reduction directly
    /// vectorizable and is also the matrix layout required by RI-J projection.
    pub fn contract_coulomb_screened_batch(
        &self,
        densities: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, CoulombScreeningStats), IntegralError> {
        self.contract_coulomb_screened_batch_range(
            densities,
            nset,
            schwarz_bounds,
            tau,
            0..self.plan.pairs.len(),
        )
    }

    /// Range-limited variant of [`EriBuilder::contract_coulomb_screened`].
    ///
    /// `task_range` indexes the canonical bra shell-pair tasks returned by
    /// [`EriBuilder::bra_pairs`]. The returned matrix has the same `nao²` shape
    /// as the full contraction, but only rows owned by bra pairs in `task_range`
    /// are filled; other rows remain zero. Callers can contract disjoint ranges
    /// concurrently into independent buffers and reduce them by addition.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`
    /// or `schwarz_bounds` is neither `n_shell²` nor `n_shell(n_shell+1)/2` long.
    ///
    /// # Panics
    /// Panics if `task_range` is not within `0..self.bra_pairs().len()`.
    pub fn contract_coulomb_screened_range(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        tau: f64,
        task_range: Range<usize>,
    ) -> Result<(Vec<f64>, CoulombScreeningStats), IntegralError> {
        self.contract_coulomb_screened_banded_range(
            density,
            schwarz_bounds,
            tau,
            f64::INFINITY,
            task_range,
        )
    }

    /// Band-limited variant of [`EriBuilder::contract_coulomb_screened_range`]:
    /// evaluate only quartets whose Cauchy-Schwarz bound satisfies
    /// `tau ≤ Q_ij·Q_kl < bound_below`.
    ///
    /// This is the **cold half** of an adaptive threshold split
    /// ([`EriBuilder::coulomb_threshold_split_plan`]). Pass the plan's
    /// [`q_star`](CoulombThresholdSplitPlan::q_star) as `bound_below` and the
    /// sweep skips exactly the quartets the banded incore store
    /// ([`EriBuilder::build_coulomb_cache_banded`]) already holds, so
    /// `J = J_hot + J_cold` reproduces the unsplit `tau`-screened Coulomb matrix
    /// with **no additional approximation**: the Schwarz bound is symmetric
    /// under bra↔ket exchange, so a quartet and its exchange partner always land
    /// in the same band and every surviving quartet is evaluated exactly once,
    /// in exactly one band.
    ///
    /// `bound_below = f64::INFINITY` reproduces
    /// [`EriBuilder::contract_coulomb_screened_range`] exactly (empty hot band).
    ///
    /// The returned [`CoulombScreeningStats::shell_pair_products_skipped`]
    /// counts quartets dropped for **either** reason — below `tau` or at/above
    /// `bound_below`.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`
    /// or `schwarz_bounds` is neither `n_shell²` nor `n_shell(n_shell+1)/2` long.
    ///
    /// # Panics
    /// Panics if `task_range` is not within `0..self.bra_pairs().len()`.
    pub fn contract_coulomb_screened_banded_range(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        tau: f64,
        bound_below: f64,
        task_range: Range<usize>,
    ) -> Result<(Vec<f64>, CoulombScreeningStats), IntegralError> {
        let expected_density = self.nao * self.nao;
        if density.len() != expected_density {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_density,
                got: density.len(),
            });
        }
        let nsh = self.shells.len();
        if !shell_pair_bounds_len_ok(schwarz_bounds, nsh) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nsh * nsh,
                got: schwarz_bounds.len(),
            });
        }
        assert!(
            task_range.start <= task_range.end && task_range.end <= self.plan.pairs.len(),
            "screened Coulomb task range {:?} is outside 0..{}",
            task_range,
            self.plan.pairs.len()
        );

        let mut out = vec![0.0; expected_density];
        let mut sink = CoulombContractSink {
            nao: self.nao,
            density,
            out: &mut out,
        };
        let mut total = 0_usize;
        let mut skipped = 0_usize;
        for &(i, j) in &self.plan.pairs[task_range] {
            let stats =
                self.run_bra_pair_screened(i, j, schwarz_bounds, tau, bound_below, &mut sink);
            total += stats.0;
            skipped += stats.1;
        }
        Ok((
            out,
            CoulombScreeningStats {
                shell_pair_products_total: total,
                shell_pair_products_skipped: skipped,
                tau,
            },
        ))
    }

    /// Range-limited variant of [`EriBuilder::contract_coulomb_screened_batch`].
    pub fn contract_coulomb_screened_batch_range(
        &self,
        densities: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        tau: f64,
        task_range: Range<usize>,
    ) -> Result<(Vec<f64>, CoulombScreeningStats), IntegralError> {
        self.contract_coulomb_screened_banded_batch_range(
            densities,
            nset,
            schwarz_bounds,
            tau,
            f64::INFINITY,
            task_range,
        )
    }

    /// Band-limited variant of
    /// [`EriBuilder::contract_coulomb_screened_batch_range`] — the batched cold
    /// half of a threshold split. See
    /// [`EriBuilder::contract_coulomb_screened_banded_range`] for the band
    /// semantics.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `densities.len() != nao²·nset`, or `schwarz_bounds` has neither accepted
    /// length.
    ///
    /// # Panics
    /// Panics if `task_range` is not within `0..self.bra_pairs().len()`.
    pub fn contract_coulomb_screened_banded_batch_range(
        &self,
        densities: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        tau: f64,
        bound_below: f64,
        task_range: Range<usize>,
    ) -> Result<(Vec<f64>, CoulombScreeningStats), IntegralError> {
        let expected_density = self.nao * self.nao * nset;
        if densities.len() != expected_density {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_density,
                got: densities.len(),
            });
        }
        let nsh = self.shells.len();
        if !shell_pair_bounds_len_ok(schwarz_bounds, nsh) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nsh * nsh,
                got: schwarz_bounds.len(),
            });
        }
        assert!(
            task_range.start <= task_range.end && task_range.end <= self.plan.pairs.len(),
            "screened Coulomb task range {:?} is outside 0..{}",
            task_range,
            self.plan.pairs.len()
        );

        let mut out = vec![0.0; expected_density];
        let mut sink = CoulombBatchSink {
            nao: self.nao,
            nset,
            densities,
            out: &mut out,
        };
        let mut total = 0_usize;
        let mut skipped = 0_usize;
        for &(i, j) in &self.plan.pairs[task_range] {
            let stats =
                self.run_bra_pair_screened(i, j, schwarz_bounds, tau, bound_below, &mut sink);
            total += stats.0;
            skipped += stats.1;
        }
        Ok((
            out,
            CoulombScreeningStats {
                shell_pair_products_total: total,
                shell_pair_products_skipped: skipped,
                tau,
            },
        ))
    }

    /// Core sweep shared by [`EriBuilder::fill`] (writing into disjoint slabs) and
    /// the internal coverage/disjointness checks (writing into a counter): for the
    /// bra-pair `(i, j)`, evaluate `(ij|kl)` over every canonical ket-pair and
    /// scatter into `sink`.
    pub(super) fn run_bra_pair<S: EriSink>(&self, i: usize, j: usize, sink: &mut S) {
        let s = self.shells;
        let (sa, sb) = (&s[i], &s[j]);
        // One reusable block/transform buffer pair per bra-pair task (each task
        // runs on one thread), instead of fresh `Vec`s per quartet.
        let mut scratch = QuartetScratch::default();
        for &(k, l) in &self.plan.pairs {
            let (sc, sd) = (&s[k], &s[l]);
            let quartet = [sa, sb, sc, sd];
            let eff = [
                &self.plan.eff[i][..],
                &self.plan.eff[j],
                &self.plan.eff[k],
                &self.plan.eff[l],
            ];
            let mats = [
                self.plan.c2s[i].as_deref(),
                self.plan.c2s[j].as_deref(),
                self.plan.c2s[k].as_deref(),
                self.plan.c2s[l].as_deref(),
            ];
            let len = match self.kernel {
                EriKernel::Coulomb => {
                    quartet_into_scratch(&mut scratch, self.engine, quartet, eff, mats)
                }
                EriKernel::Erf { omega } => {
                    quartet_into_scratch_erf(&mut scratch, quartet, eff, mats, omega)
                }
                EriKernel::Erfc { omega } => crate::integrals::quartet_into_scratch_erfc(
                    &mut scratch,
                    quartet,
                    eff,
                    mats,
                    omega,
                ),
            };
            scatter_4fold(
                sink,
                [i, j, k, l],
                &self.plan.offs,
                [
                    self.plan.nfunc[i],
                    self.plan.nfunc[j],
                    self.plan.nfunc[k],
                    self.plan.nfunc[l],
                ],
                &scratch.block[..len],
            );
        }
    }

    /// Screened variant of [`EriBuilder::run_bra_pair`], restricted to the
    /// Schwarz-bound **band** `tau ≤ Q_ij·Q_kl < bound_below`.
    ///
    /// `bound_below = f64::INFINITY` is the unbanded screened sweep (the band's
    /// upper edge is open, so it admits every quartet that passes `tau`). A
    /// finite `bound_below` is the *cold* half of a threshold split: the hot
    /// half `Q_ij·Q_kl ≥ bound_below` lives in an incore store and must not be
    /// re-evaluated here. The test is a pure threshold comparison on the same
    /// product the `tau` screen already computes, so banding costs one extra
    /// `f64` compare per quartet and needs no per-quartet membership state.
    fn run_bra_pair_screened<S: EriSink>(
        &self,
        i: usize,
        j: usize,
        schwarz_bounds: &[f64],
        tau: f64,
        bound_below: f64,
        sink: &mut S,
    ) -> (usize, usize) {
        let s = self.shells;
        let nsh = s.len();
        let (sa, sb) = (&s[i], &s[j]);
        let qij = shell_pair_bound(schwarz_bounds, nsh, i, j);
        let mut total = 0_usize;
        let mut skipped = 0_usize;
        let mut scratch = QuartetScratch::default();
        for &(k, l) in &self.plan.pairs {
            total += 1;
            let bound = qij * shell_pair_bound(schwarz_bounds, nsh, k, l);
            if bound < tau || bound >= bound_below {
                skipped += 1;
                continue;
            }
            let (sc, sd) = (&s[k], &s[l]);
            let quartet = [sa, sb, sc, sd];
            let eff = [
                &self.plan.eff[i][..],
                &self.plan.eff[j],
                &self.plan.eff[k],
                &self.plan.eff[l],
            ];
            let mats = [
                self.plan.c2s[i].as_deref(),
                self.plan.c2s[j].as_deref(),
                self.plan.c2s[k].as_deref(),
                self.plan.c2s[l].as_deref(),
            ];
            let len = match self.kernel {
                EriKernel::Coulomb => {
                    quartet_into_scratch(&mut scratch, self.engine, quartet, eff, mats)
                }
                EriKernel::Erf { omega } => {
                    quartet_into_scratch_erf(&mut scratch, quartet, eff, mats, omega)
                }
                EriKernel::Erfc { omega } => crate::integrals::quartet_into_scratch_erfc(
                    &mut scratch,
                    quartet,
                    eff,
                    mats,
                    omega,
                ),
            };
            scatter_4fold(
                sink,
                [i, j, k, l],
                &self.plan.offs,
                [
                    self.plan.nfunc[i],
                    self.plan.nfunc[j],
                    self.plan.nfunc[k],
                    self.plan.nfunc[l],
                ],
                &scratch.block[..len],
            );
        }
        (total, skipped)
    }
}
