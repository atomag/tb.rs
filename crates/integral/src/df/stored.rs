use super::{
    component_l2_upper_bound, f32_upper_from_nonnegative_f64, pyscf_vj_prescreen,
    retained_pass_diagnostics, rounding_gamma, upper_add, upper_mul, upper_sqrt,
    DensityFittingPassDiagnostics, DensityFittingStoredState, DensityFittingStreamingDiagnostics,
    Eri3cBuilder, IntegralError, MetricFactor, QuartetScratch, RijBlockSparseF32Store,
    RijStorageCertificate, RijStoragePrecision, Shell, StoredRijTensor, StoredRijValues,
};

impl<'b> Eri3cBuilder<'b> {
    /// persistent certificate metadata.
    #[must_use]
    pub fn build_packed_stored(&self, precision: RijStoragePrecision) -> StoredRijTensor {
        if precision == RijStoragePrecision::F64 {
            use rayon::prelude::*;

            let values = self.build_packed_parallel();
            let mut block_abs_max = vec![0.0_f32; self.pairs.len().saturating_mul(self.aux.len())];
            block_abs_max
                .par_chunks_mut(self.aux.len())
                .enumerate()
                .for_each(|(pair_task, maxima)| {
                    let (i, j) = self.pairs[pair_task];
                    let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
                    for (p, maximum) in maxima.iter_mut().enumerate() {
                        let op = self.aux_offs[p];
                        let np = self.aux[p].n_func();
                        let mut exact_max = 0.0_f64;
                        for a in 0..ni {
                            let b_end = if i == j { a + 1 } else { nj };
                            for b in 0..b_end {
                                let pair = self.packed_pair_index(i, j, a, b);
                                let row =
                                    &values[pair * self.naux + op..pair * self.naux + op + np];
                                exact_max = row
                                    .iter()
                                    .fold(exact_max, |bound, value| bound.max(value.abs()));
                            }
                        }
                        *maximum = f32_upper_from_nonnegative_f64(exact_max);
                    }
                });
            return StoredRijTensor {
                values: StoredRijValues::F64(values),
                aux_residual_l2: Vec::new(),
                pair_residual_l2: Vec::new(),
                block_abs_max,
                npair: self.packed_pair_count(),
                naux: self.naux,
                main_shell_pairs: self.pairs.len(),
                aux_shells: self.aux.len(),
            };
        }

        let value_count = self.packed_len();
        let mut values = match precision {
            RijStoragePrecision::BlockSparseF32 => {
                panic!("use the representation-specific screened RI builder")
            }
            RijStoragePrecision::F32 => StoredRijValues::F32(vec![0.0; value_count]),
            RijStoragePrecision::F64 => StoredRijValues::F64(vec![0.0; value_count]),
        };
        let mut aux_residual_square = match precision {
            RijStoragePrecision::BlockSparseF32 => unreachable!(),
            RijStoragePrecision::F32 => vec![0.0_f64; self.naux],
            RijStoragePrecision::F64 => Vec::new(),
        };
        let mut pair_residual_square = match precision {
            RijStoragePrecision::BlockSparseF32 => unreachable!(),
            RijStoragePrecision::F32 => vec![0.0_f64; self.packed_pair_count()],
            RijStoragePrecision::F64 => Vec::new(),
        };
        // Binary64 keeps an outward binary32 maximum per shell triple for
        // recursive screening certificates. This is tight enough to preserve
        // refresh decisions without committing a second binary64 metadata
        // array. Binary32 storage uses its residual norms above instead.
        let mut block_abs_max = match precision {
            RijStoragePrecision::BlockSparseF32 => unreachable!(),
            RijStoragePrecision::F32 => Vec::new(),
            RijStoragePrecision::F64 => {
                vec![0.0_f32; self.pairs.len().saturating_mul(self.aux.len())]
            }
        };
        let mut scratch = QuartetScratch::default();
        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            for (p, sp) in self.aux.iter().enumerate() {
                let len = self.evaluate_shell_triple(&mut scratch, i, j, p);
                let np = sp.n_func();
                debug_assert_eq!(len, ni * nj * np);
                let op = self.aux_offs[p];
                let block = &scratch.block[..len];
                if matches!(&values, StoredRijValues::F64(_)) {
                    let exact_max = block
                        .iter()
                        .fold(0.0_f64, |bound, value| bound.max(value.abs()));
                    block_abs_max[pair_task * self.aux.len() + p] =
                        f32_upper_from_nonnegative_f64(exact_max);
                }
                for a in 0..ni {
                    let b_end = if i == j { a + 1 } else { nj };
                    for b in 0..b_end {
                        let pair = self.packed_pair_index(i, j, a, b);
                        let source = (a * nj + b) * np;
                        let target = pair * self.naux + op;
                        match &mut values {
                            StoredRijValues::BlockSparseF32(_) => unreachable!(),
                            StoredRijValues::F32(output) => {
                                for c in 0..np {
                                    let value = block[source + c];
                                    let stored = value as f32;
                                    output[target + c] = stored;
                                    let residual = (value - f64::from(stored)).abs();
                                    let residual_square = upper_mul(residual, residual);
                                    aux_residual_square[op + c] =
                                        upper_add(aux_residual_square[op + c], residual_square);
                                    pair_residual_square[pair] =
                                        upper_add(pair_residual_square[pair], residual_square);
                                }
                            }
                            StoredRijValues::F64(output) => {
                                output[target..target + np]
                                    .copy_from_slice(&block[source..source + np]);
                            }
                        }
                    }
                }
            }
        }
        let aux_residual_l2 = aux_residual_square.into_iter().map(upper_sqrt).collect();
        let pair_residual_l2 = pair_residual_square.into_iter().map(upper_sqrt).collect();
        StoredRijTensor {
            values,
            aux_residual_l2,
            pair_residual_l2,
            block_abs_max,
            npair: self.packed_pair_count(),
            naux: self.naux,
            main_shell_pairs: self.pairs.len(),
            aux_shells: self.aux.len(),
        }
    }

    /// Complete a retained-tensor RI-J build with a storage-only error
    /// certificate.
    ///
    /// All retained values, including binary32 values, are widened before
    /// multiplication and accumulated in binary64. Pass 2 always projects the
    /// full coefficient vector and does not screen shell triples.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for incompatible tensor,
    /// density, metric, or Schwarz-bound shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_stored_state(
        &self,
        stored: &StoredRijTensor,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
    ) -> Result<DensityFittingStoredState, IntegralError> {
        self.validate_stored_inputs(
            stored,
            packed_density,
            nset,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
        )?;
        if let StoredRijValues::BlockSparseF32(sparse) = &stored.values {
            let (rhs, pass1) = self.contract_block_sparse_f32(stored, sparse, packed_density, nset);
            let rhs_error_bound = stored.rhs_error_bounds(packed_density, nset);
            return self.finish_stored_state(
                stored,
                packed_density,
                nset,
                metric_factor,
                rhs,
                rhs_error_bound,
                pass1,
            );
        }
        // Binary64 storage is a dense row-major `packed_pair x naux` array, so
        // this pass is exactly `rhs = B^T * density`. Walking it through
        // `stored.value` reaches every element of that array once, in shell
        // order, through an accessor that recomputes the same flat index. Row
        // blocks are independent, so contract them in parallel over
        // contiguous rows and reduce the per-block partials.
        let parallel_rhs_applies =
            matches!(stored.values, StoredRijValues::F64(_)) && nset != 0 && self.naux != 0;
        let rhs = if let (StoredRijValues::F64(values), true) =
            (&stored.values, parallel_rhs_applies)
        {
            use rayon::prelude::*;
            const PAIR_BLOCK: usize = 256;
            let naux = self.naux;
            // Collect the per-block partials in block order and fold them
            // sequentially. `ParallelIterator::reduce` would build its
            // reduction tree from runtime work stealing, which makes the
            // result depend on thread count and scheduling; `f64` addition is
            // not associative, so that would be bitwise non-reproducible. An
            // indexed collect preserves block order, so this sum is identical
            // on every run and every pool size.
            let partials = values
                .par_chunks(naux.saturating_mul(PAIR_BLOCK))
                .enumerate()
                .map(|(block, rows)| {
                    let mut partial = vec![0.0; naux.saturating_mul(nset)];
                    let first_pair = block * PAIR_BLOCK;
                    for (row, integrals) in rows.chunks_exact(naux).enumerate() {
                        let pair = first_pair + row;
                        let density = &packed_density[pair * nset..pair.saturating_add(1) * nset];
                        for (auxiliary, &integral) in integrals.iter().enumerate() {
                            let target = auxiliary * nset;
                            for set in 0..nset {
                                partial[target + set] += integral * density[set];
                            }
                        }
                    }
                    partial
                })
                .collect::<Vec<Vec<f64>>>();
            let mut rhs = vec![0.0; naux.saturating_mul(nset)];
            for partial in &partials {
                for (accumulated, value) in rhs.iter_mut().zip(partial) {
                    *accumulated += value;
                }
            }
            rhs
        } else {
            let mut rhs = vec![0.0; self.naux.saturating_mul(nset)];
            for &(i, j) in &self.pairs {
                let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
                for (p, sp) in self.aux.iter().enumerate() {
                    let np = sp.n_func();
                    let op = self.aux_offs[p];
                    for a in 0..ni {
                        let b_end = if i == j { a + 1 } else { nj };
                        for b in 0..b_end {
                            let pair = self.packed_pair_index(i, j, a, b);
                            let density =
                                &packed_density[pair * nset..pair.saturating_add(1) * nset];
                            for c in 0..np {
                                let integral = stored.value(pair, op + c);
                                let target = (op + c) * nset;
                                for set in 0..nset {
                                    rhs[target + set] += integral * density[set];
                                }
                            }
                        }
                    }
                }
            }
            rhs
        };
        let rhs_error_bound = stored.rhs_error_bounds(packed_density, nset);
        let mut pass1 = retained_pass_diagnostics(stored, 0.0);
        pass1.blocks_evaluated = self.pairs.len().saturating_mul(self.aux.len());
        self.finish_stored_state(
            stored,
            packed_density,
            nset,
            metric_factor,
            rhs,
            rhs_error_bound,
            pass1,
        )
    }

    /// Compatibility alias for the retained-tensor RI-J build.
    ///
    /// Binary32 storage is certified from the actual cast residual norms and
    /// is never followed by an exact shell-block replay. The final byte-budget
    /// argument is retained only to avoid breaking downstream callers.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for incompatible tensor,
    /// density, metric, or Schwarz-bound shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_stored_refined_state(
        &self,
        stored: &StoredRijTensor,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        _replay_byte_budget: usize,
    ) -> Result<DensityFittingStoredState, IntegralError> {
        self.density_fitted_coulomb_packed_stored_state(
            stored,
            packed_density,
            nset,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
        )
    }

    /// Update a previously published single-density auxiliary RHS from a
    /// screened density difference, then perform a full pass 2 for the current
    /// density.
    ///
    /// This mirrors PySCF's incremental direct-SCF structure: only pass 1 uses
    /// the density delta and its dynamic shell bound. The returned RHS,
    /// coefficients, packed J, and certificate are all full-current state.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for any incompatible
    /// retained tensor, vector, metric, or bounds shape.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_stored_delta_state(
        &self,
        stored: &StoredRijTensor,
        previous_rhs: &[f64],
        previous_rhs_error_bound: &[f64],
        packed_delta_density: &[f64],
        packed_current_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<DensityFittingStoredState, IntegralError> {
        self.validate_stored_inputs(
            stored,
            packed_current_density,
            1,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
        )?;
        let expected = self.packed_pair_count();
        if packed_delta_density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: packed_delta_density.len(),
            });
        }
        for values in [previous_rhs, previous_rhs_error_bound] {
            if values.len() != self.naux {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: self.naux,
                    got: values.len(),
                });
            }
        }

        let mut rhs = previous_rhs.to_vec();
        let density_max = self.packed_density_shell_pair_maxima(packed_delta_density, 1);
        let nsh = self.main.len();
        let mut pass1 = retained_pass_diagnostics(stored, tau);
        pass1.delta_density = true;
        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let qij = schwarz_bounds[i * nsh + j];
            for (p, sp) in self.aux.iter().enumerate() {
                if !pyscf_vj_prescreen(qij * aux_schwarz_bounds[p], density_max[pair_task], tau) {
                    pass1.blocks_skipped += 1;
                    continue;
                }
                pass1.blocks_evaluated += 1;
                let np = sp.n_func();
                let op = self.aux_offs[p];
                for a in 0..ni {
                    let b_end = if i == j { a + 1 } else { nj };
                    for b in 0..b_end {
                        let pair = self.packed_pair_index(i, j, a, b);
                        let density = packed_delta_density[pair];
                        for c in 0..np {
                            let target = op + c;
                            rhs[target] += stored.value(pair, target) * density;
                        }
                    }
                }
            }
        }
        let rhs_error_bound = stored.rhs_error_bounds(packed_current_density, 1);
        self.finish_stored_state(
            stored,
            packed_current_density,
            1,
            metric_factor,
            rhs,
            rhs_error_bound,
            pass1,
        )
    }

    /// Incremental update of one atomically published RI-J state.
    ///
    /// Binary64 retained storage advances `q`, `c`, and packed `J` together:
    ///
    /// `Δq = Bᵀ ΔD`, `Δc = V⁻¹ Δq`, and `ΔJ = B Δc`.
    ///
    /// Both passes use PySCF's pass-specific VHF prescreen. Exact retained
    /// shell-triple maxima bound every omitted delta term. The running RHS
    /// enclosure is propagated through the operation order of the packed
    /// Cholesky solve, and the induced packed-J enclosure advances with the
    /// same state version. When its Coulomb-energy bound exceeds `policy`,
    /// the candidate is discarded and a full-density state is returned.
    ///
    /// Storage formats with their own quantization certificate retain the
    /// full-density path; combining storage and recursive certificates is a
    /// separate PySCF parity step.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for any incompatible
    /// retained tensor, published state, density, metric, or bounds shape.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_stored_incremental_state(
        &self,
        stored: &StoredRijTensor,
        previous_rhs: &[f64],
        previous_rhs_error_bound: &[f64],
        previous_coefficients: &[f64],
        previous_coefficient_error_bound: &[f64],
        previous_packed_j: &[f64],
        previous_packed_j_error_bound: &[f64],
        previous_packed_j_recurrence_error_bound: &[f64],
        packed_delta_density: &[f64],
        packed_current_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        coulomb_energy_error_target: f64,
        force_full_density: bool,
    ) -> Result<DensityFittingStoredState, IntegralError> {
        assert!(
            coulomb_energy_error_target >= 0.0 && !coulomb_energy_error_target.is_nan(),
            "RI-J refresh target must be non-negative"
        );
        self.validate_stored_inputs(
            stored,
            packed_current_density,
            1,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
        )?;
        let npair = self.packed_pair_count();
        for values in [
            previous_rhs,
            previous_rhs_error_bound,
            previous_coefficients,
            previous_coefficient_error_bound,
        ] {
            if values.len() != self.naux {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: self.naux,
                    got: values.len(),
                });
            }
        }
        for values in [
            previous_packed_j,
            previous_packed_j_error_bound,
            packed_delta_density,
        ] {
            if values.len() != npair {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: npair,
                    got: values.len(),
                });
            }
        }
        if previous_packed_j_recurrence_error_bound.len() != self.pairs.len() {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.pairs.len(),
                got: previous_packed_j_recurrence_error_bound.len(),
            });
        }
        if force_full_density || stored.precision() != RijStoragePrecision::F64 {
            return self.density_fitted_coulomb_packed_stored_state(
                stored,
                packed_current_density,
                1,
                metric_factor,
                schwarz_bounds,
                aux_schwarz_bounds,
            );
        }

        let nsh = self.main.len();
        let density_max = self.packed_density_shell_pair_maxima(packed_delta_density, 1);
        // One rounded recursive add plus the full-reference endpoint used by
        // the certificate comparison.
        let addition_gamma = rounding_gamma(3);
        let density_identity_gamma = rounding_gamma(2);
        let mut delta_rhs = vec![0.0_f64; self.naux];
        let mut active_delta_abs_by_aux_shell = vec![0.0_f64; self.aux.len()];
        let mut active_local_roundoff_by_aux_shell = vec![0.0_f64; self.aux.len()];
        let mut active_blocks_by_aux_shell = vec![0_usize; self.aux.len()];
        let mut density_identity_error_by_aux_shell = vec![0.0_f64; self.aux.len()];
        let mut skipped_delta_error_by_aux_shell = vec![0.0_f64; self.aux.len()];
        let mut pass1 = retained_pass_diagnostics(stored, tau);
        pass1.delta_density = true;
        pass1.blocks_evaluated = 0;
        pass1.blocks_skipped = 0;
        let max_aux_shell_functions = self.aux.iter().map(Shell::n_func).max().unwrap_or(0);
        let mut block_rhs = vec![0.0_f64; max_aux_shell_functions];

        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let mut delta_density_abs = 0.0;
            let mut identity_error = 0.0;
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let pair = self.packed_pair_index(i, j, a, b);
                    let delta = packed_delta_density[pair].abs();
                    let current = packed_current_density[pair].abs();
                    let relation_error =
                        upper_mul(density_identity_gamma, upper_add(current, delta));
                    delta_density_abs = upper_add(delta_density_abs, delta);
                    identity_error = upper_add(identity_error, relation_error);
                }
            }

            let qij = schwarz_bounds[i * nsh + j];
            for (p, sp) in self.aux.iter().enumerate() {
                let q_product = qij * aux_schwarz_bounds[p];
                let block_abs = stored.block_abs_max(pair_task, p);
                let block_delta_abs = upper_mul(block_abs, delta_density_abs);
                let block_identity_error = upper_mul(block_abs, identity_error);
                let active = pyscf_vj_prescreen(q_product, density_max[pair_task], tau);
                if active {
                    pass1.blocks_evaluated += 1;
                } else {
                    pass1.blocks_skipped += 1;
                }
                let np = sp.n_func();
                let op = self.aux_offs[p];
                density_identity_error_by_aux_shell[p] =
                    upper_add(density_identity_error_by_aux_shell[p], block_identity_error);
                if !active {
                    skipped_delta_error_by_aux_shell[p] =
                        upper_add(skipped_delta_error_by_aux_shell[p], block_delta_abs);
                    continue;
                }
                active_delta_abs_by_aux_shell[p] =
                    upper_add(active_delta_abs_by_aux_shell[p], block_delta_abs);
                active_blocks_by_aux_shell[p] = active_blocks_by_aux_shell[p].saturating_add(1);
                block_rhs[..np].fill(0.0);
                let mut block_terms = 0_usize;
                for a in 0..ni {
                    let b_end = if i == j { a + 1 } else { nj };
                    for b in 0..b_end {
                        let pair = self.packed_pair_index(i, j, a, b);
                        let density = packed_delta_density[pair];
                        for c in 0..np {
                            let term = stored.value(pair, op + c) * density;
                            block_rhs[c] += term;
                        }
                        block_terms += 1;
                    }
                }
                let block_gamma = rounding_gamma(2 * block_terms);
                active_local_roundoff_by_aux_shell[p] = upper_add(
                    active_local_roundoff_by_aux_shell[p],
                    upper_mul(block_gamma, block_delta_abs),
                );
                for c in 0..np {
                    let auxiliary = op + c;
                    delta_rhs[auxiliary] += block_rhs[c];
                }
            }
        }

        let mut rhs = previous_rhs.to_vec();
        let mut rhs_error_bound = previous_rhs_error_bound.to_vec();
        for (p, sp) in self.aux.iter().enumerate() {
            let accumulated_block_roundoff = upper_mul(
                rounding_gamma(active_blocks_by_aux_shell[p]),
                active_delta_abs_by_aux_shell[p],
            );
            let delta_roundoff = upper_add(
                active_local_roundoff_by_aux_shell[p],
                accumulated_block_roundoff,
            );
            for c in 0..sp.n_func() {
                let auxiliary = self.aux_offs[p] + c;
                let addition_roundoff = upper_mul(
                    addition_gamma,
                    upper_add(previous_rhs[auxiliary].abs(), delta_rhs[auxiliary].abs()),
                );
                for contribution in [
                    delta_roundoff,
                    density_identity_error_by_aux_shell[p],
                    skipped_delta_error_by_aux_shell[p],
                    addition_roundoff,
                ] {
                    rhs_error_bound[auxiliary] =
                        upper_add(rhs_error_bound[auxiliary], contribution);
                }
                rhs[auxiliary] += delta_rhs[auxiliary];
            }
        }

        let mut delta_coefficients = delta_rhs.clone();
        metric_factor.solve_batch_in_place(&mut delta_coefficients, 1)?;
        let mut coefficients = previous_coefficients.to_vec();
        let mut coefficient_addition_error = vec![0.0; self.naux];
        for auxiliary in 0..self.naux {
            coefficient_addition_error[auxiliary] = upper_mul(
                addition_gamma,
                upper_add(
                    previous_coefficients[auxiliary].abs(),
                    delta_coefficients[auxiliary].abs(),
                ),
            );
            coefficients[auxiliary] += delta_coefficients[auxiliary];
        }
        let inverse_2_norm_bound = metric_factor.inverse_2_norm_upper_bound();
        let coefficient_residual_bound =
            metric_factor.normal_equation_residual_bounds(&rhs, &coefficients, 1)?;
        let rhs_error_l2 = component_l2_upper_bound(&rhs_error_bound);
        let coefficient_residual_l2 = component_l2_upper_bound(&coefficient_residual_bound);
        let coefficient_error_l2 = upper_mul(
            inverse_2_norm_bound,
            upper_add(rhs_error_l2, coefficient_residual_l2),
        );
        let coefficient_error_bound = vec![coefficient_error_l2; self.naux];
        let coefficient_addition_error_l2 = component_l2_upper_bound(&coefficient_addition_error);

        let coefficient_max = self.aux_shell_maxima(&delta_coefficients, 1);
        let mut coefficient_abs_by_aux_shell = vec![0.0_f64; self.aux.len()];
        for (p, sp) in self.aux.iter().enumerate() {
            for c in 0..sp.n_func() {
                coefficient_abs_by_aux_shell[p] = upper_add(
                    coefficient_abs_by_aux_shell[p],
                    delta_coefficients[self.aux_offs[p] + c].abs(),
                );
            }
        }
        let mut delta_packed_j = vec![0.0; npair];
        let mut packed_j_error_bound = vec![0.0; npair];
        let mut packed_j_recurrence_error_bound = vec![0.0; self.pairs.len()];
        let mut projection_energy_error = 0.0;
        let mut pass2 = retained_pass_diagnostics(stored, tau);
        pass2.delta_density = true;
        pass2.blocks_evaluated = 0;
        pass2.blocks_skipped = 0;
        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let qij = schwarz_bounds[i * nsh + j];
            let mut evaluated_delta_abs = 0.0;
            let mut skipped_delta_abs = 0.0;
            let mut pair_tensor_norm_square = 0.0;
            let mut active_projection_blocks = 0_usize;
            let mut local_projection_roundoff = 0.0;
            for (p, sp) in self.aux.iter().enumerate() {
                let q_product = qij * aux_schwarz_bounds[p];
                let active = pyscf_vj_prescreen(q_product, coefficient_max[p], tau);
                if active {
                    pass2.blocks_evaluated += 1;
                } else {
                    pass2.blocks_skipped += 1;
                }
                let block_abs = stored.block_abs_max(pair_task, p);
                pair_tensor_norm_square = upper_add(
                    pair_tensor_norm_square,
                    upper_mul(sp.n_func() as f64, upper_mul(block_abs, block_abs)),
                );
                let block_delta_abs = upper_mul(block_abs, coefficient_abs_by_aux_shell[p]);
                if active {
                    evaluated_delta_abs = upper_add(evaluated_delta_abs, block_delta_abs);
                    active_projection_blocks = active_projection_blocks.saturating_add(1);
                    local_projection_roundoff = upper_add(
                        local_projection_roundoff,
                        upper_mul(rounding_gamma(2 * sp.n_func()), block_delta_abs),
                    );
                } else {
                    skipped_delta_abs = upper_add(skipped_delta_abs, block_delta_abs);
                    continue;
                }
                for a in 0..ni {
                    let b_end = if i == j { a + 1 } else { nj };
                    for b in 0..b_end {
                        let pair = self.packed_pair_index(i, j, a, b);
                        let mut block_projection = 0.0;
                        for c in 0..sp.n_func() {
                            let auxiliary = self.aux_offs[p] + c;
                            block_projection +=
                                stored.value(pair, auxiliary) * delta_coefficients[auxiliary];
                        }
                        delta_packed_j[pair] += block_projection;
                    }
                }
            }
            let delta_projection_roundoff = upper_add(
                local_projection_roundoff,
                upper_mul(
                    rounding_gamma(active_projection_blocks),
                    evaluated_delta_abs,
                ),
            );
            let pair_tensor_norm = upper_sqrt(pair_tensor_norm_square);
            let coefficient_addition_projection_error =
                upper_mul(pair_tensor_norm, coefficient_addition_error_l2);
            let coefficient_projection_error = upper_mul(pair_tensor_norm, coefficient_error_l2);
            let mut addition_roundoff_max = 0.0_f64;
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let pair = self.packed_pair_index(i, j, a, b);
                    let addition_roundoff = upper_mul(
                        addition_gamma,
                        upper_add(previous_packed_j[pair].abs(), delta_packed_j[pair].abs()),
                    );
                    addition_roundoff_max = addition_roundoff_max.max(addition_roundoff);
                }
            }
            let mut recurrence_bound = previous_packed_j_recurrence_error_bound[pair_task];
            for contribution in [
                skipped_delta_abs,
                delta_projection_roundoff,
                coefficient_addition_projection_error,
                addition_roundoff_max,
            ] {
                recurrence_bound = upper_add(recurrence_bound, contribution);
            }
            packed_j_recurrence_error_bound[pair_task] = recurrence_bound;
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let pair = self.packed_pair_index(i, j, a, b);
                    packed_j_error_bound[pair] =
                        upper_add(recurrence_bound, coefficient_projection_error);
                    projection_energy_error = upper_add(
                        projection_energy_error,
                        upper_mul(0.5 * packed_current_density[pair].abs(), recurrence_bound),
                    );
                }
            }
        }

        let mut packed_j = previous_packed_j.to_vec();
        for (current, delta) in packed_j.iter_mut().zip(delta_packed_j) {
            *current += delta;
        }
        let mut whitened_rhs = rhs.clone();
        metric_factor.forward_solve_batch_in_place(&mut whitened_rhs, 1)?;
        let mut coefficient_equation_error = coefficient_residual_bound;
        for (bound, &rhs_bound) in coefficient_equation_error.iter_mut().zip(&rhs_error_bound) {
            *bound = upper_add(*bound, rhs_bound);
        }
        let inverse_factor_2_norm_bound = upper_sqrt(inverse_2_norm_bound);
        let exact_rhs_whitened_norm = upper_add(
            component_l2_upper_bound(&whitened_rhs),
            upper_mul(
                inverse_factor_2_norm_bound,
                component_l2_upper_bound(&rhs_error_bound),
            ),
        );
        let coefficient_energy_error = upper_mul(
            0.5,
            upper_mul(
                exact_rhs_whitened_norm,
                upper_mul(
                    inverse_factor_2_norm_bound,
                    component_l2_upper_bound(&coefficient_equation_error),
                ),
            ),
        );
        let coulomb_energy_error_bound =
            vec![upper_add(projection_energy_error, coefficient_energy_error)];
        if coulomb_energy_error_bound[0] > coulomb_energy_error_target {
            return self.density_fitted_coulomb_packed_stored_state(
                stored,
                packed_current_density,
                1,
                metric_factor,
                schwarz_bounds,
                aux_schwarz_bounds,
            );
        }

        let rhs_error_l2_bound = vec![component_l2_upper_bound(&rhs_error_bound)];
        let coefficient_error_l2_bound = vec![coefficient_error_l2];
        Ok(DensityFittingStoredState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics { pass1, pass2 },
            storage_certificate: RijStorageCertificate {
                rhs_error_bound,
                rhs_error_l2_bound,
                coefficient_error_bound,
                coefficient_error_l2_bound,
                metric_inverse_2_norm_bound: inverse_2_norm_bound,
                packed_j_error_bound,
                packed_j_recurrence_error_bound,
                coulomb_energy_error_bound,
            },
        })
    }

    /// Incremental counterpart of
    /// [`Eri3cBuilder::density_fitted_coulomb_packed_stored_refined_state`].
    ///
    /// The retained binary32 delta pass supplies the a-posteriori storage
    /// certificate and delta-screening diagnostics. No exact replay occurs.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for incompatible state,
    /// density, metric, or Schwarz-bound shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_stored_refined_delta_state(
        &self,
        stored: &StoredRijTensor,
        previous_rhs: &[f64],
        previous_rhs_error_bound: &[f64],
        packed_delta_density: &[f64],
        packed_current_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        _replay_byte_budget: usize,
    ) -> Result<DensityFittingStoredState, IntegralError> {
        self.density_fitted_coulomb_packed_stored_delta_state(
            stored,
            previous_rhs,
            previous_rhs_error_bound,
            packed_delta_density,
            packed_current_density,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )
    }

    /// Project an arbitrary coefficient batch through a retained RI tensor.
    ///
    /// This is the full, unscreened pass-2 primitive used by response
    /// calculations after their metric solve. Binary32 payload values are
    /// widened before every multiplication.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for an incompatible
    /// retained tensor or coefficient batch.
    pub fn project_coefficients_packed_stored(
        &self,
        stored: &StoredRijTensor,
        coefficients: &[f64],
        nset: usize,
    ) -> Result<Vec<f64>, IntegralError> {
        let expected = self.naux.saturating_mul(nset);
        if coefficients.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: coefficients.len(),
            });
        }
        if stored.value_count() != self.packed_len()
            || stored.npair != self.packed_pair_count()
            || stored.naux != self.naux
            || stored.main_shell_pairs != self.pairs.len()
            || stored.aux_shells != self.aux.len()
        {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.packed_len(),
                got: stored.value_count(),
            });
        }
        if let StoredRijValues::BlockSparseF32(sparse) = &stored.values {
            return Ok(self
                .project_block_sparse_f32(stored, sparse, coefficients, nset)
                .0);
        }
        let mut packed = vec![0.0; self.packed_pair_count().saturating_mul(nset)];
        for pair in 0..self.packed_pair_count() {
            for auxiliary in 0..self.naux {
                let integral = stored.value(pair, auxiliary);
                for set in 0..nset {
                    packed[pair * nset + set] += integral * coefficients[auxiliary * nset + set];
                }
            }
        }
        Ok(packed)
    }

    /// Compatibility alias for projection through retained storage.
    ///
    /// The extra screening and byte-budget arguments are retained for API
    /// compatibility. No binary64 residual replay is performed.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for incompatible tensor,
    /// coefficient, or Schwarz-bound shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn project_coefficients_packed_stored_refined(
        &self,
        stored: &StoredRijTensor,
        coefficients: &[f64],
        nset: usize,
        _schwarz_bounds: &[f64],
        _aux_schwarz_bounds: &[f64],
        _replay_byte_budget: usize,
    ) -> Result<Vec<f64>, IntegralError> {
        self.project_coefficients_packed_stored(stored, coefficients, nset)
    }

    fn contract_block_sparse_f32(
        &self,
        stored: &StoredRijTensor,
        sparse: &RijBlockSparseF32Store,
        packed_density: &[f64],
        nset: usize,
    ) -> (Vec<f64>, DensityFittingPassDiagnostics) {
        let mut rhs = vec![0.0; self.naux.saturating_mul(nset)];
        // Auxiliary-major block order makes each output range contiguous and
        // is also the order uploaded for the device B^T D traversal.
        for p in 0..self.aux.len() {
            let block_start = sparse.auxiliary_block_offsets[p];
            let block_end = sparse.auxiliary_block_offsets[p + 1];
            for &block_index in &sparse.auxiliary_block_indices[block_start..block_end] {
                let block = sparse.blocks[block_index as usize];
                let pair_task = block.pair_task as usize;
                let pair_start = sparse.pair_row_offsets[pair_task];
                let rows = block.rows as usize;
                let columns = block.columns as usize;
                let auxiliary_start = block.auxiliary_start as usize;
                let payload_start = block.payload_start as usize;
                for local_row in 0..rows {
                    let pair = sparse.pair_indices[pair_start + local_row] as usize;
                    let density = &packed_density[pair * nset..(pair + 1) * nset];
                    let values = &sparse.values[payload_start + local_row * columns
                        ..payload_start + (local_row + 1) * columns];
                    for (column, &integral) in values.iter().enumerate() {
                        let target = (auxiliary_start + column) * nset;
                        let integral = f64::from(integral);
                        for set in 0..nset {
                            rhs[target + set] += integral * density[set];
                        }
                    }
                }
            }
        }
        (rhs, retained_pass_diagnostics(stored, sparse.screening_tau))
    }

    fn project_block_sparse_f32(
        &self,
        stored: &StoredRijTensor,
        sparse: &RijBlockSparseF32Store,
        coefficients: &[f64],
        nset: usize,
    ) -> (Vec<f64>, Vec<f64>, DensityFittingPassDiagnostics) {
        let mut packed_j = vec![0.0; self.packed_pair_count().saturating_mul(nset)];
        let mut stored_row_square_bound = vec![0.0; self.packed_pair_count()];
        // `blocks` are pair-task major, so every output packed pair is owned
        // by one contiguous pair-task range and never needs synchronization.
        for block in &sparse.blocks {
            let pair_task = block.pair_task as usize;
            let pair_start = sparse.pair_row_offsets[pair_task];
            let rows = block.rows as usize;
            let columns = block.columns as usize;
            let auxiliary_start = block.auxiliary_start as usize;
            let payload_start = block.payload_start as usize;
            for local_row in 0..rows {
                let pair = sparse.pair_indices[pair_start + local_row] as usize;
                let target = pair * nset;
                let values = &sparse.values[payload_start + local_row * columns
                    ..payload_start + (local_row + 1) * columns];
                for (column, &integral) in values.iter().enumerate() {
                    let integral = f64::from(integral);
                    stored_row_square_bound[pair] = upper_add(
                        stored_row_square_bound[pair],
                        upper_mul(integral.abs(), integral.abs()),
                    );
                    let coefficient = (auxiliary_start + column) * nset;
                    for set in 0..nset {
                        packed_j[target + set] += integral * coefficients[coefficient + set];
                    }
                }
            }
        }
        (
            packed_j,
            stored_row_square_bound,
            retained_pass_diagnostics(stored, sparse.screening_tau),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_stored_inputs(
        &self,
        stored: &StoredRijTensor,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
    ) -> Result<(), IntegralError> {
        let expected_density = self.packed_pair_count().saturating_mul(nset);
        if packed_density.len() != expected_density {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_density,
                got: packed_density.len(),
            });
        }
        let expected_values = self.packed_len();
        if stored.value_count() != expected_values
            || stored.npair != self.packed_pair_count()
            || stored.naux != self.naux
            || stored.main_shell_pairs != self.pairs.len()
            || stored.aux_shells != self.aux.len()
        {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_values,
                got: stored.value_count(),
            });
        }
        if metric_factor.naux() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: metric_factor.naux(),
            });
        }
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)
    }

    fn finish_stored_state(
        &self,
        stored: &StoredRijTensor,
        packed_current_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        rhs: Vec<f64>,
        rhs_error_bound: Vec<f64>,
        pass1: DensityFittingPassDiagnostics,
    ) -> Result<DensityFittingStoredState, IntegralError> {
        if stored.precision() == RijStoragePrecision::F64 {
            return self.finish_stored_state_f64(
                stored,
                packed_current_density,
                nset,
                metric_factor,
                rhs,
                rhs_error_bound,
                pass1,
            );
        }

        let mut coefficients = rhs.clone();
        metric_factor.solve_batch_in_place(&mut coefficients, nset)?;
        let inverse_2_norm_bound = if matches!(
            stored.precision(),
            RijStoragePrecision::F32 | RijStoragePrecision::BlockSparseF32
        ) {
            metric_factor.inverse_2_norm_upper_bound()
        } else {
            0.0
        };
        let mut rhs_error_square_bound = vec![0.0; nset];
        for auxiliary in 0..self.naux {
            for set in 0..nset {
                let bound = rhs_error_bound[auxiliary * nset + set];
                rhs_error_square_bound[set] =
                    upper_add(rhs_error_square_bound[set], upper_mul(bound, bound));
            }
        }
        let rhs_error_l2_bound = rhs_error_square_bound
            .iter()
            .copied()
            .map(upper_sqrt)
            .collect::<Vec<_>>();
        let coefficient_error_l2_bound = rhs_error_l2_bound
            .iter()
            .copied()
            .map(|bound| upper_mul(inverse_2_norm_bound, bound))
            .collect::<Vec<_>>();
        let mut coefficient_error_bound = vec![0.0; self.naux.saturating_mul(nset)];
        for auxiliary in 0..self.naux {
            coefficient_error_bound[auxiliary * nset..(auxiliary + 1) * nset]
                .copy_from_slice(&coefficient_error_l2_bound);
        }
        let mut coefficient_square = vec![0.0_f64; nset];
        for auxiliary in 0..self.naux {
            for set in 0..nset {
                let coefficient = coefficients[auxiliary * nset + set].abs();
                coefficient_square[set] =
                    upper_add(coefficient_square[set], upper_mul(coefficient, coefficient));
            }
        }
        let coefficient_l2 = coefficient_square
            .into_iter()
            .map(upper_sqrt)
            .collect::<Vec<_>>();

        let (packed_j, stored_row_square_bound, mut pass2) =
            if let StoredRijValues::BlockSparseF32(sparse) = &stored.values {
                self.project_block_sparse_f32(stored, sparse, &coefficients, nset)
            } else {
                let mut packed_j = vec![0.0; self.packed_pair_count().saturating_mul(nset)];
                let mut stored_row_square_bound = vec![0.0; self.packed_pair_count()];
                for &(i, j) in &self.pairs {
                    let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
                    for (p, sp) in self.aux.iter().enumerate() {
                        let np = sp.n_func();
                        let op = self.aux_offs[p];
                        for a in 0..ni {
                            let b_end = if i == j { a + 1 } else { nj };
                            for b in 0..b_end {
                                let pair = self.packed_pair_index(i, j, a, b);
                                let target = pair * nset;
                                for c in 0..np {
                                    let auxiliary = op + c;
                                    let integral = stored.value(pair, auxiliary);
                                    stored_row_square_bound[pair] = upper_add(
                                        stored_row_square_bound[pair],
                                        upper_mul(integral.abs(), integral.abs()),
                                    );
                                    let coefficient = auxiliary * nset;
                                    for set in 0..nset {
                                        packed_j[target + set] +=
                                            integral * coefficients[coefficient + set];
                                    }
                                }
                            }
                        }
                    }
                }
                (
                    packed_j,
                    stored_row_square_bound,
                    retained_pass_diagnostics(stored, 0.0),
                )
            };

        let mut packed_j_error_bound = vec![0.0; packed_j.len()];
        for pair in 0..self.packed_pair_count() {
            let residual_l2 = stored.pair_residual_l2(pair);
            let exact_row_l2 = upper_add(upper_sqrt(stored_row_square_bound[pair]), residual_l2);
            for set in 0..nset {
                let value_error = upper_mul(residual_l2, coefficient_l2[set]);
                let solve_error = upper_mul(exact_row_l2, coefficient_error_l2_bound[set]);
                packed_j_error_bound[pair * nset + set] = upper_add(value_error, solve_error);
            }
        }

        let mut coulomb_energy_error_bound = vec![0.0; nset];
        for set in 0..nset {
            let linear = upper_mul(rhs_error_l2_bound[set], coefficient_l2[set]);
            let quadratic = upper_mul(
                0.5,
                upper_mul(inverse_2_norm_bound, rhs_error_square_bound[set]),
            );
            coulomb_energy_error_bound[set] = upper_add(linear, quadratic);
        }
        if !matches!(stored.values, StoredRijValues::BlockSparseF32(_)) {
            pass2.blocks_evaluated = self.pairs.len().saturating_mul(self.aux.len());
        }
        Ok(DensityFittingStoredState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics { pass1, pass2 },
            storage_certificate: RijStorageCertificate {
                rhs_error_bound,
                coefficient_error_bound,
                packed_j_error_bound,
                packed_j_recurrence_error_bound: vec![0.0; self.pairs.len().saturating_mul(nset)],
                coulomb_energy_error_bound,
                rhs_error_l2_bound,
                coefficient_error_l2_bound,
                metric_inverse_2_norm_bound: inverse_2_norm_bound,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_stored_state_f64(
        &self,
        stored: &StoredRijTensor,
        packed_current_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        rhs: Vec<f64>,
        rhs_error_bound: Vec<f64>,
        pass1: DensityFittingPassDiagnostics,
    ) -> Result<DensityFittingStoredState, IntegralError> {
        let mut coefficients = rhs.clone();
        metric_factor.solve_batch_in_place(&mut coefficients, nset)?;
        let mut coefficient_error_bound = rhs_error_bound.clone();
        metric_factor
            .propagate_absolute_bounds_batch_in_place(&mut coefficient_error_bound, nset)?;

        let mut packed_j = vec![0.0; self.packed_pair_count().saturating_mul(nset)];
        let mut packed_j_error_bound = vec![0.0; packed_j.len()];
        // Binary64 storage carries no residual norms (`build_packed_stored`
        // leaves both residual arrays empty for `F64`), so `rhs_error_bounds`
        // and the propagated `coefficient_error_bound` are identically zero.
        // The per-element bound below then evaluates
        // `upper_add(0, upper_mul(|B|, 0))` for every one of the
        // `packed_pair x naux` elements and stores zero. Skip it when the
        // propagated bound really is zero, and contract in parallel: this pass
        // is `packed_j = B * coefficients` and each pair row is independent.
        // `nset == 0` and `naux == 0` are accepted by `validate_stored_inputs`
        // and were silent no-ops in the serial nest, so they must not reach
        // `par_chunks`, which rejects a zero chunk size.
        let certified_zero = coefficient_error_bound.iter().all(|&bound| bound == 0.0)
            && nset != 0
            && self.naux != 0;
        if let (StoredRijValues::F64(values), true) = (&stored.values, certified_zero) {
            use rayon::prelude::*;
            let naux = self.naux;
            packed_j
                .par_chunks_mut(nset)
                .zip(values.par_chunks(naux))
                .for_each(|(row_j, integrals)| {
                    for (auxiliary, &integral) in integrals.iter().enumerate() {
                        let coefficient = auxiliary * nset;
                        for set in 0..nset {
                            row_j[set] += integral * coefficients[coefficient + set];
                        }
                    }
                });
        } else {
            for &(i, j) in &self.pairs {
                let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
                for (p, sp) in self.aux.iter().enumerate() {
                    let np = sp.n_func();
                    let op = self.aux_offs[p];
                    let block_error = 0.0;
                    for a in 0..ni {
                        let b_end = if i == j { a + 1 } else { nj };
                        for b in 0..b_end {
                            let pair = self.packed_pair_index(i, j, a, b);
                            let target = pair * nset;
                            for c in 0..np {
                                let auxiliary = op + c;
                                let integral = stored.value(pair, auxiliary);
                                let exact_integral_bound = upper_add(integral.abs(), block_error);
                                let coefficient = auxiliary * nset;
                                for set in 0..nset {
                                    packed_j[target + set] +=
                                        integral * coefficients[coefficient + set];
                                    let value_error = upper_mul(
                                        block_error,
                                        coefficients[coefficient + set].abs(),
                                    );
                                    let solve_error = upper_mul(
                                        exact_integral_bound,
                                        coefficient_error_bound[coefficient + set],
                                    );
                                    packed_j_error_bound[target + set] = upper_add(
                                        packed_j_error_bound[target + set],
                                        upper_add(value_error, solve_error),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut coulomb_energy_error_bound = vec![0.0; nset];
        for pair in 0..self.packed_pair_count() {
            for set in 0..nset {
                let term = upper_mul(
                    0.5 * packed_current_density[pair * nset + set].abs(),
                    packed_j_error_bound[pair * nset + set],
                );
                coulomb_energy_error_bound[set] = upper_add(coulomb_energy_error_bound[set], term);
            }
        }
        let mut pass2 = retained_pass_diagnostics(stored, 0.0);
        pass2.blocks_evaluated = self.pairs.len().saturating_mul(self.aux.len());
        Ok(DensityFittingStoredState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics { pass1, pass2 },
            storage_certificate: RijStorageCertificate {
                rhs_error_bound,
                coefficient_error_bound,
                packed_j_error_bound,
                packed_j_recurrence_error_bound: vec![0.0; self.pairs.len().saturating_mul(nset)],
                coulomb_energy_error_bound,
                rhs_error_l2_bound: vec![0.0; nset],
                coefficient_error_l2_bound: vec![0.0; nset],
                metric_inverse_2_norm_bound: 0.0,
            },
        })
    }
}
