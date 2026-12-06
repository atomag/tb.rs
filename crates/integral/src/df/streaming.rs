use super::{
    collect_streaming_tasks_with_worker_limit, collect_weighted_streaming_tasks_with_worker_limit,
    os_eri, pyscf_vj_prescreen, ri_shell_ref, DensityFittingPassDiagnostics,
    DensityFittingStreamingDiagnostics, DensityFittingStreamingState, Eri3cBuilder, IntegralError,
    MetricFactor, Range, RiActiveStreamingWork, RiAdmittedAuxiliaryShells, RiGeneralContractionRun,
    RiReplayCache, RiReplayTaskMut, RiStreamingTopology, RijBatch4Scratch, Shell, SplitRiScratch,
};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

impl<'b> Eri3cBuilder<'b> {
    /// PySCF `df.df_jk.get_j` pass 1 over bounded packed-AO-pair blocks.
    ///
    /// `packed_density` is pair-major `[nao(nao+1)/2, nset]`, with the set
    /// axis contiguous.  It follows PySCF's `aosym='s2ij'` convention:
    /// diagonal entries are `D[μ,μ]`; off-diagonal entries are
    /// `D[μ,ν] + D[ν,μ]`.  Thus nonsymmetric input densities retain the exact
    /// Coulomb contraction before the AO-pair triangle is discarded.
    ///
    /// The caller's `byte_budget` limits only the materialized three-center
    /// block.  One row needs `naux * size_of::<f64>()` bytes, so the batch
    /// capacity is derived as `floor(byte_budget / row_bytes)` and never
    /// rounded up.  If it is zero, this method uses the zero-cache shell-block
    /// contraction and allocates no `[batch, naux]` buffer.
    ///
    /// Dynamic screening uses the same caller-provided `tau` as PySCF's
    /// 3-center VHF path, but includes the current density magnitude. For a
    /// main shell pair `(i,j)`, auxiliary shell `p`, and any AO pair/function
    /// in those shells, Coulomb Cauchy-Schwarz gives
    ///
    /// `|B[μν,P] Dpacked[μν]| <= Q[i,j] QP[p] max_pair,set |Dpacked|`.
    ///
    /// The literal PySCF pass-1 test is retained:
    /// `q > tau && 4*q*dm_cond > tau`, where
    /// `q = Q[i,j] QP[p]` and `dm_cond` is the shell-pair density maximum.
    /// No tolerance other than the caller-supplied screening tolerance is
    /// introduced.
    ///
    /// Returns the auxiliary RHS in row-major `[naux, nset]`.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if the packed density or
    /// either bounds array has the wrong shape.
    #[allow(clippy::too_many_arguments)]
    pub fn contract_packed_density_streaming(
        &self,
        packed_density: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
    ) -> Result<(Vec<f64>, DensityFittingPassDiagnostics), IntegralError> {
        let topology = self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.contract_packed_density_streaming_with_workers(
            &topology,
            packed_density,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            1,
        )
    }

    /// Worker-partitioned counterpart of
    /// [`Eri3cBuilder::contract_packed_density_streaming`].
    #[allow(clippy::too_many_arguments)]
    pub fn contract_packed_density_streaming_with_workers(
        &self,
        topology: &RiStreamingTopology,
        packed_density: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<(Vec<f64>, DensityFittingPassDiagnostics), IntegralError> {
        let npair = self.packed_pair_count();
        let expected = npair.saturating_mul(nset);
        if packed_density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: packed_density.len(),
            });
        }
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;
        self.validate_streaming_topology(topology, schwarz_bounds, aux_schwarz_bounds, tau)?;

        let mut rhs = vec![0.0; self.naux.saturating_mul(nset)];
        let pair_batch_capacity = self.packed_pair_batch_capacity(byte_budget);
        let mut diagnostics =
            DensityFittingPassDiagnostics::new(tau, byte_budget, pair_batch_capacity);
        if npair == 0 || self.naux == 0 {
            return Ok((rhs, diagnostics));
        }

        let density_max = self.packed_density_shell_pair_maxima(packed_density, nset);
        if pair_batch_capacity == 0 {
            let active = self.compact_active_streaming_work(
                topology,
                workers,
                |pair_task, _p, q_product| {
                    pyscf_vj_prescreen(q_product, density_max[pair_task], tau)
                },
            );
            return Ok(self.contract_packed_density_zero_cache_workers(
                &active,
                packed_density,
                nset,
                tau,
                byte_budget,
                workers,
                None,
            ));
        }

        self.for_each_packed_batch(
            topology,
            pair_batch_capacity,
            &mut diagnostics,
            |pair_task, _p, q_product| pyscf_vj_prescreen(q_product, density_max[pair_task], tau),
            |rows, integrals| {
                for (batch_pair, row) in rows.iter().enumerate() {
                    let density =
                        &packed_density[row.packed_pair * nset..row.packed_pair * nset + nset];
                    let values = &integrals[batch_pair * self.naux..(batch_pair + 1) * self.naux];
                    for p in 0..self.naux {
                        let target = &mut rhs[p * nset..(p + 1) * nset];
                        let integral = values[p];
                        for set in 0..nset {
                            target[set] += integral * density[set];
                        }
                    }
                }
            },
        );
        Ok((rhs, diagnostics))
    }

    /// PySCF `df.df_jk.get_j` pass 2 over bounded packed-AO-pair blocks.
    ///
    /// `coefficients` is row-major `[naux, nset]`; the returned packed Coulomb
    /// matrix is pair-major `[nao(nao+1)/2, nset]`.  Buffer sizing and the
    /// zero-cache fallback are identical to
    /// [`Eri3cBuilder::contract_packed_density_streaming`].
    ///
    /// The pass-2 prescreen mirrors PySCF's auxiliary-shell `dm_cond`.  For
    /// `P` in auxiliary shell `p`,
    ///
    /// `|B[μν,P] c[P]| <= Q[i,j] QP[p] max_P,set |c[P,set]|`.
    ///
    /// The literal PySCF pass-2 test is
    /// `q > tau && 4*q*dm_cond > tau`, with the auxiliary-shell coefficient
    /// maximum as `dm_cond`; no new tunable tolerance is used.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if the coefficient or
    /// either bounds array has the wrong shape.
    #[allow(clippy::too_many_arguments)]
    pub fn project_coefficients_packed_streaming(
        &self,
        coefficients: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
    ) -> Result<(Vec<f64>, DensityFittingPassDiagnostics), IntegralError> {
        let topology = self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.project_coefficients_packed_streaming_with_workers(
            &topology,
            coefficients,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            1,
        )
    }

    /// Worker-partitioned counterpart of
    /// [`Eri3cBuilder::project_coefficients_packed_streaming`].
    #[allow(clippy::too_many_arguments)]
    pub fn project_coefficients_packed_streaming_with_workers(
        &self,
        topology: &RiStreamingTopology,
        coefficients: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<(Vec<f64>, DensityFittingPassDiagnostics), IntegralError> {
        let expected = self.naux.saturating_mul(nset);
        if coefficients.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: coefficients.len(),
            });
        }
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;
        self.validate_streaming_topology(topology, schwarz_bounds, aux_schwarz_bounds, tau)?;

        let npair = self.packed_pair_count();
        let mut packed_j = vec![0.0; npair.saturating_mul(nset)];
        let pair_batch_capacity = self.packed_pair_batch_capacity(byte_budget);
        let mut diagnostics =
            DensityFittingPassDiagnostics::new(tau, byte_budget, pair_batch_capacity);
        if npair == 0 || self.naux == 0 {
            return Ok((packed_j, diagnostics));
        }

        let coefficient_max = self.aux_shell_maxima(coefficients, nset);
        if pair_batch_capacity == 0 {
            let active = self.compact_active_streaming_work(
                topology,
                workers,
                |_pair_task, p, q_product| pyscf_vj_prescreen(q_product, coefficient_max[p], tau),
            );
            return Ok(self.project_coefficients_zero_cache_workers(
                &active,
                coefficients,
                nset,
                tau,
                byte_budget,
                workers,
                None,
            ));
        }

        self.for_each_packed_batch(
            topology,
            pair_batch_capacity,
            &mut diagnostics,
            |_pair_task, p, q_product| pyscf_vj_prescreen(q_product, coefficient_max[p], tau),
            |rows, integrals| {
                for (batch_pair, row) in rows.iter().enumerate() {
                    let target =
                        &mut packed_j[row.packed_pair * nset..row.packed_pair * nset + nset];
                    let values = &integrals[batch_pair * self.naux..(batch_pair + 1) * self.naux];
                    for p in 0..self.naux {
                        let integral = values[p];
                        let coefficient = &coefficients[p * nset..(p + 1) * nset];
                        for set in 0..nset {
                            target[set] += integral * coefficient[set];
                        }
                    }
                }
            },
        );
        Ok((packed_j, diagnostics))
    }

    /// Complete bounded, zero-cache RI-J Coulomb build over packed AO pairs.
    ///
    /// This is the two-pass PySCF `df.df_jk.get_j` flow: stream pass 1 into
    /// `rho[P,set]`, solve `(P|Q)c[Q,set] = rho[P,set]` with the caller's
    /// reusable metric factor, then regenerate the same bounded blocks for
    /// pass 2 and return packed `J[pair,set]`.  No `npair * naux` tensor is
    /// retained between or within calls.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for a mismatched metric
    /// dimension, packed density, coefficient solve shape, or bounds array.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_streaming(
        &self,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
    ) -> Result<(Vec<f64>, DensityFittingStreamingDiagnostics), IntegralError> {
        let result = self.density_fitted_coulomb_packed_streaming_state(
            packed_density,
            nset,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
        )?;
        Ok((result.packed_j, result.diagnostics))
    }

    /// Complete bounded RI-J Coulomb build while retaining the two auxiliary
    /// vectors needed by an immediately following analytical gradient.
    ///
    /// This is the same two-pass operation as
    /// [`Eri3cBuilder::density_fitted_coulomb_packed_streaming`], but returns
    /// one atomic result containing the full-density auxiliary right-hand side
    /// `q`, metric solution `c`, and packed `J`. Keeping these small vectors
    /// lets an SCF backend publish a coherent state for the converged density
    /// without reading the three-center integrals again during the gradient.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for a mismatched metric
    /// dimension, packed density, coefficient solve shape, or bounds array.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_streaming_state(
        &self,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        let topology = self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.density_fitted_coulomb_packed_streaming_state_with_workers(
            &topology,
            packed_density,
            nset,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            1,
        )
    }

    /// Retained-topology, worker-partitioned complete streaming RI-J build.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_streaming_state_with_workers(
        &self,
        topology: &RiStreamingTopology,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        if metric_factor.naux() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: metric_factor.naux(),
            });
        }
        let (rho, pass1) = self.contract_packed_density_streaming_with_workers(
            topology,
            packed_density,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
        )?;
        let coefficients = metric_factor.solve_batch(&rho, nset)?;
        let (packed_j, pass2) = self.project_coefficients_packed_streaming_with_workers(
            topology,
            &coefficients,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
        )?;
        Ok(DensityFittingStreamingState {
            rhs: rho,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics { pass1, pass2 },
        })
    }

    /// Complete streamed RI-J build with a lazy caller-owned replay cache.
    ///
    /// Each active selected block fills its AO-pair panel columns once.
    /// Published binary32 values are widened before each binary64 contraction.
    /// Non-selected active blocks use the exact zero-cache path.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for incompatible inputs,
    /// topology, cache, or metric dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_streaming_cached_state_with_workers(
        &self,
        topology: &RiStreamingTopology,
        cache: &mut RiReplayCache,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        if cache.selected_shell_triples() == 0 {
            return self.density_fitted_coulomb_packed_streaming_state_with_workers(
                topology,
                packed_density,
                nset,
                metric_factor,
                schwarz_bounds,
                aux_schwarz_bounds,
                tau,
                byte_budget,
                workers,
            );
        }
        if metric_factor.naux() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: metric_factor.naux(),
            });
        }
        let (rhs, pass1) = self.contract_packed_density_streaming_cached_with_workers(
            topology,
            cache,
            packed_density,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
        )?;
        let coefficients = metric_factor.solve_batch(&rhs, nset)?;

        let coefficient_max = self.aux_shell_maxima(&coefficients, nset);
        let active_pass2 =
            self.compact_active_streaming_work(topology, workers, |_pair_task, p, q_product| {
                pyscf_vj_prescreen(q_product, coefficient_max[p], tau)
            });
        let pass2_fills = self.fill_active_replay_cache(&active_pass2, cache, workers);
        let (packed_j, mut pass2) = self.project_coefficients_zero_cache_workers(
            &active_pass2,
            &coefficients,
            nset,
            tau,
            byte_budget,
            workers,
            Some(cache),
        );
        Self::record_replay_cache_fills(&mut pass2, cache, pass2_fills);
        Ok(DensityFittingStreamingState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics { pass1, pass2 },
        })
    }

    /// Contract the density pass with a caller-owned replay cache.
    ///
    /// This shared pass-one entry point supports callers that need `q` but do
    /// not need a second three-center projection.
    #[allow(clippy::too_many_arguments)]
    pub fn contract_packed_density_streaming_cached_with_workers(
        &self,
        topology: &RiStreamingTopology,
        cache: &mut RiReplayCache,
        packed_density: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<(Vec<f64>, DensityFittingPassDiagnostics), IntegralError> {
        if cache.selected_shell_triples() == 0 {
            return self.contract_packed_density_streaming_with_workers(
                topology,
                packed_density,
                nset,
                schwarz_bounds,
                aux_schwarz_bounds,
                tau,
                byte_budget,
                workers,
            );
        }
        let expected_density = self.packed_pair_count().saturating_mul(nset);
        if packed_density.len() != expected_density {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_density,
                got: packed_density.len(),
            });
        }
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;
        self.validate_streaming_topology(topology, schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.validate_replay_cache(topology, cache)?;

        let density_max = self.packed_density_shell_pair_maxima(packed_density, nset);
        let active =
            self.compact_active_streaming_work(topology, workers, |pair_task, _p, q_product| {
                pyscf_vj_prescreen(q_product, density_max[pair_task], tau)
            });
        Ok(self.contract_packed_density_zero_cache_workers(
            &active,
            packed_density,
            nset,
            tau,
            byte_budget,
            workers,
            Some(cache),
        ))
    }

    /// Incremental single-density variant of the bounded RI-J build.
    ///
    /// Pass 1 contracts a screened packed density delta and adds it to the
    /// previously published full-current RHS. Pass 2 uses the resulting
    /// full-current coefficients with PySCF's coefficient-sensitive
    /// `CVHFnr3c2e_vj_pass2_prescreen` analogue at the same reference
    /// threshold.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for a mismatched
    /// previous RHS, packed density, metric dimension, or bounds array.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_streaming_delta_state(
        &self,
        previous_rhs: &[f64],
        packed_delta_density: &[f64],
        packed_current_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        let topology = self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.density_fitted_coulomb_packed_streaming_delta_state_with_workers(
            &topology,
            previous_rhs,
            packed_delta_density,
            packed_current_density,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            1,
        )
    }

    /// Retained-topology, worker-partitioned delta-density streaming RI-J.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_streaming_delta_state_with_workers(
        &self,
        topology: &RiStreamingTopology,
        previous_rhs: &[f64],
        packed_delta_density: &[f64],
        packed_current_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        if previous_rhs.len() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: previous_rhs.len(),
            });
        }
        let expected_density = self.packed_pair_count();
        for density in [packed_delta_density, packed_current_density] {
            if density.len() != expected_density {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: expected_density,
                    got: density.len(),
                });
            }
        }
        if metric_factor.naux() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: metric_factor.naux(),
            });
        }
        let (delta_rhs, mut pass1) = self.contract_packed_density_streaming_with_workers(
            topology,
            packed_delta_density,
            1,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
        )?;
        pass1.delta_density = true;
        let mut rhs = previous_rhs.to_vec();
        for (current, delta) in rhs.iter_mut().zip(delta_rhs) {
            *current += delta;
        }
        let mut coefficients = rhs.clone();
        metric_factor.solve_batch_in_place(&mut coefficients, 1)?;
        let (packed_j, pass2) = self.project_coefficients_packed_streaming_with_workers(
            topology,
            &coefficients,
            1,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
        )?;
        Ok(DensityFittingStreamingState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics { pass1, pass2 },
        })
    }

    /// Incremental Split-RI-J update of one atomically published state.
    ///
    /// This is the versioned PySCF-facing direct-SCF recurrence
    ///
    /// `q_k = q_(k-1) + B^T ΔD`,
    /// `c_k = c_(k-1) + V^-1 B^T ΔD`, and
    /// `J_k = J_(k-1) + B V^-1 B^T ΔD`.
    ///
    /// Both regenerated passes use the reference threshold with density-
    /// sensitive screening in pass 1 and coefficient-sensitive screening on
    /// `Δc` in pass 2. The returned vectors and packed matrix are all the same
    /// full-current density version.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for any incompatible
    /// published state, density, metric, or Schwarz-bound shape.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_streaming_incremental_state(
        &self,
        previous_rhs: &[f64],
        previous_coefficients: &[f64],
        previous_packed_j: &[f64],
        packed_delta_density: &[f64],
        packed_current_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        let topology = self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.density_fitted_coulomb_packed_streaming_incremental_state_with_workers(
            &topology,
            previous_rhs,
            previous_coefficients,
            previous_packed_j,
            packed_delta_density,
            packed_current_density,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            1,
        )
    }

    /// Retained-topology, worker-partitioned recursive streaming RI-J update.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_streaming_incremental_state_with_workers(
        &self,
        topology: &RiStreamingTopology,
        previous_rhs: &[f64],
        previous_coefficients: &[f64],
        previous_packed_j: &[f64],
        packed_delta_density: &[f64],
        packed_current_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        self.density_fitted_coulomb_packed_streaming_incremental_state_with_replay(
            topology,
            previous_rhs,
            previous_coefficients,
            previous_packed_j,
            packed_delta_density,
            packed_current_density,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
            None,
        )
    }

    /// Recursive streaming RI-J update with a caller-owned replay cache.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for incompatible state,
    /// density, cache, metric, or Schwarz-bound dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_streaming_cached_incremental_state_with_workers(
        &self,
        topology: &RiStreamingTopology,
        cache: &mut RiReplayCache,
        previous_rhs: &[f64],
        previous_coefficients: &[f64],
        previous_packed_j: &[f64],
        packed_delta_density: &[f64],
        packed_current_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        if cache.selected_shell_triples() == 0 {
            return self.density_fitted_coulomb_packed_streaming_incremental_state_with_workers(
                topology,
                previous_rhs,
                previous_coefficients,
                previous_packed_j,
                packed_delta_density,
                packed_current_density,
                metric_factor,
                schwarz_bounds,
                aux_schwarz_bounds,
                tau,
                byte_budget,
                workers,
            );
        }
        self.validate_replay_cache(topology, cache)?;
        self.density_fitted_coulomb_packed_streaming_incremental_state_with_replay(
            topology,
            previous_rhs,
            previous_coefficients,
            previous_packed_j,
            packed_delta_density,
            packed_current_density,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
            Some(cache),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn density_fitted_coulomb_packed_streaming_incremental_state_with_replay(
        &self,
        topology: &RiStreamingTopology,
        previous_rhs: &[f64],
        previous_coefficients: &[f64],
        previous_packed_j: &[f64],
        packed_delta_density: &[f64],
        packed_current_density: &[f64],
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
        mut replay_cache: Option<&mut RiReplayCache>,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        let expected_density = self.packed_pair_count();
        for values in [
            previous_packed_j,
            packed_delta_density,
            packed_current_density,
        ] {
            if values.len() != expected_density {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: expected_density,
                    got: values.len(),
                });
            }
        }
        for values in [previous_rhs, previous_coefficients] {
            if values.len() != self.naux {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: self.naux,
                    got: values.len(),
                });
            }
        }
        if metric_factor.naux() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: metric_factor.naux(),
            });
        }

        let (delta_rhs, mut pass1) = if let Some(cache) = replay_cache.as_deref_mut() {
            self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;
            self.validate_streaming_topology(topology, schwarz_bounds, aux_schwarz_bounds, tau)?;
            let density_max = self.packed_density_shell_pair_maxima(packed_delta_density, 1);
            let active = self.compact_active_streaming_work(
                topology,
                workers,
                |pair_task, _p, q_product| {
                    pyscf_vj_prescreen(q_product, density_max[pair_task], tau)
                },
            );
            let (delta_rhs, diagnostics) = self.contract_packed_density_zero_cache_workers(
                &active,
                packed_delta_density,
                1,
                tau,
                byte_budget,
                workers,
                Some(cache),
            );
            (delta_rhs, diagnostics)
        } else {
            self.contract_packed_density_streaming_with_workers(
                topology,
                packed_delta_density,
                1,
                schwarz_bounds,
                aux_schwarz_bounds,
                tau,
                byte_budget,
                workers,
            )?
        };
        pass1.delta_density = true;
        let mut delta_coefficients = delta_rhs.clone();
        metric_factor.solve_batch_in_place(&mut delta_coefficients, 1)?;
        let (delta_packed_j, mut pass2) = if let Some(cache) = replay_cache.as_deref_mut() {
            let coefficient_max = self.aux_shell_maxima(&delta_coefficients, 1);
            let active = self.compact_active_streaming_work(
                topology,
                workers,
                |_pair_task, p, q_product| pyscf_vj_prescreen(q_product, coefficient_max[p], tau),
            );
            let fills = self.fill_active_replay_cache(&active, cache, workers);
            let (delta_packed_j, mut diagnostics) = self.project_coefficients_zero_cache_workers(
                &active,
                &delta_coefficients,
                1,
                tau,
                byte_budget,
                workers,
                Some(cache),
            );
            Self::record_replay_cache_fills(&mut diagnostics, cache, fills);
            (delta_packed_j, diagnostics)
        } else {
            self.project_coefficients_packed_streaming_with_workers(
                topology,
                &delta_coefficients,
                1,
                schwarz_bounds,
                aux_schwarz_bounds,
                tau,
                byte_budget,
                workers,
            )?
        };
        pass2.delta_density = true;

        let mut rhs = previous_rhs.to_vec();
        for (current, delta) in rhs.iter_mut().zip(delta_rhs) {
            *current += delta;
        }
        let mut coefficients = previous_coefficients.to_vec();
        for (current, delta) in coefficients.iter_mut().zip(delta_coefficients) {
            *current += delta;
        }
        let mut packed_j = previous_packed_j.to_vec();
        for (current, delta) in packed_j.iter_mut().zip(delta_packed_j) {
            *current += delta;
        }
        Ok(DensityFittingStreamingState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics { pass1, pass2 },
        })
    }

    pub(super) fn contract_packed_density_zero_cache_workers(
        &self,
        active: &RiActiveStreamingWork,
        packed_density: &[f64],
        nset: usize,
        tau: f64,
        byte_budget: usize,
        workers: usize,
        replay_cache: Option<&mut RiReplayCache>,
    ) -> (Vec<f64>, DensityFittingPassDiagnostics) {
        if active.is_empty() {
            let mut diagnostics = DensityFittingPassDiagnostics::new(tau, byte_budget, 0);
            diagnostics.blocks_skipped = self.pairs.len().saturating_mul(self.aux.len());
            if let Some(cache) = replay_cache.as_deref() {
                diagnostics.cache_resident_bytes = cache.resident_bytes();
                diagnostics.cache_ready_blocks = cache.ready_shell_triples();
            }
            return (vec![0.0; self.naux.saturating_mul(nset)], diagnostics);
        }
        #[cfg(target_family = "wasm")]
        let workers = 1;
        let worker_count = workers
            .max(1)
            .min(self.main.len().max(1))
            .min(rayon::current_num_threads());
        let ranges = self.streaming_pass_one_ranges();
        if ranges.len() == 1 {
            if let Some(cache) = replay_cache {
                let resident_bytes = cache.resident_bytes();
                let mut rhs = vec![0.0; self.naux.saturating_mul(nset)];
                let replay = RiReplayTaskMut {
                    pair_value_offsets: &cache.pair_value_offsets,
                    selected_mask: &cache.selected_mask,
                    values: cache.values.as_mut(),
                    ready_mask: cache.ready_mask.as_mut(),
                    value_base: 0,
                    ready_base: 0,
                    mask_words: cache.mask_words,
                };
                let mut diagnostics = self
                    .contract_packed_density_zero_cache_range_into_with_scratch(
                        &mut SplitRiScratch::default(),
                        active,
                        packed_density,
                        nset,
                        tau,
                        byte_budget,
                        ranges[0].pair_tasks.clone(),
                        &mut rhs,
                        Some(replay),
                    );
                cache.ready_count = cache.ready_count.saturating_add(diagnostics.cache_fills);
                diagnostics.cache_resident_bytes = resident_bytes;
                diagnostics.cache_ready_blocks = cache.ready_count;
                return (rhs, diagnostics);
            }
            return self.contract_packed_density_zero_cache_range(
                active,
                packed_density,
                nset,
                tau,
                byte_budget,
                ranges[0].pair_tasks.clone(),
            );
        }
        let rhs_len = self.naux.saturating_mul(nset);
        let mut partials = vec![0.0; ranges.len().saturating_mul(rhs_len)];
        let (parts, cache_state) = if let Some(cache) = replay_cache {
            let resident_bytes = cache.resident_bytes();
            let pair_value_offsets = &cache.pair_value_offsets;
            let selected_mask = &cache.selected_mask;
            let mask_words = cache.mask_words;
            let mut remaining_values = cache.values.as_mut();
            let mut remaining_ready = cache.ready_mask.as_mut();
            let mut value_cursor = 0usize;
            let mut ready_cursor = 0usize;
            let mut tasks = Vec::with_capacity(ranges.len());
            for (range, partial) in ranges.into_iter().zip(partials.chunks_mut(rhs_len)) {
                let weight = self.streaming_pass_one_range_weight(active, &range);
                let value_end = pair_value_offsets[range.pair_tasks.end];
                let ready_end = range.pair_tasks.end.saturating_mul(mask_words);
                let current_values = std::mem::replace(&mut remaining_values, &mut []);
                let (values, values_tail) = current_values.split_at_mut(value_end - value_cursor);
                remaining_values = values_tail;
                let current_ready = std::mem::replace(&mut remaining_ready, &mut []);
                let (ready_mask, ready_tail) = current_ready.split_at_mut(ready_end - ready_cursor);
                remaining_ready = ready_tail;
                let replay = RiReplayTaskMut {
                    pair_value_offsets,
                    selected_mask,
                    values,
                    ready_mask,
                    value_base: value_cursor,
                    ready_base: ready_cursor,
                    mask_words,
                };
                tasks.push((weight, (range, partial, replay)));
                value_cursor = value_end;
                ready_cursor = ready_end;
            }
            debug_assert!(remaining_values.is_empty());
            debug_assert!(remaining_ready.is_empty());
            let parts = collect_weighted_streaming_tasks_with_worker_limit(
                tasks,
                worker_count,
                SplitRiScratch::default,
                |scratch, (range, partial, replay)| {
                    self.contract_packed_density_zero_cache_range_into_with_scratch(
                        scratch,
                        active,
                        packed_density,
                        nset,
                        tau,
                        byte_budget,
                        range.pair_tasks,
                        partial,
                        Some(replay),
                    )
                },
            );
            let fills = parts.iter().map(|part| part.cache_fills).sum::<usize>();
            cache.ready_count = cache.ready_count.saturating_add(fills);
            (parts, Some((resident_bytes, cache.ready_count)))
        } else {
            let tasks = ranges
                .into_iter()
                .zip(partials.chunks_mut(rhs_len))
                .map(|(range, partial)| {
                    (
                        self.streaming_pass_one_range_weight(active, &range),
                        (range, partial),
                    )
                })
                .collect::<Vec<_>>();
            (
                collect_weighted_streaming_tasks_with_worker_limit(
                    tasks,
                    worker_count,
                    SplitRiScratch::default,
                    |scratch, (range, partial)| {
                        self.contract_packed_density_zero_cache_range_into_with_scratch(
                            scratch,
                            active,
                            packed_density,
                            nset,
                            tau,
                            byte_budget,
                            range.pair_tasks,
                            partial,
                            None,
                        )
                    },
                ),
                None,
            )
        };
        let mut diagnostics =
            Self::merge_streaming_diagnostics(tau, byte_budget, 0, worker_count, &parts);
        if let Some((resident_bytes, ready_count)) = cache_state {
            diagnostics.cache_resident_bytes = resident_bytes;
            diagnostics.cache_ready_blocks = ready_count;
        }
        let mut rhs = vec![0.0; rhs_len];
        let merge_row = |(auxiliary, target): (usize, &mut [f64])| {
            for shell in 0..partials.len() / rhs_len {
                let start = shell * rhs_len + auxiliary * nset;
                let source = &partials[start..start + nset];
                for set in 0..nset {
                    target[set] += source[set];
                }
            }
        };
        if worker_count > 1 {
            let minimum_rows = self.naux.div_ceil(worker_count).max(1);
            rhs.par_chunks_mut(nset)
                .with_min_len(minimum_rows)
                .enumerate()
                .for_each(merge_row);
        } else {
            rhs.chunks_mut(nset).enumerate().for_each(merge_row);
        }
        (rhs, diagnostics)
    }

    #[allow(clippy::too_many_arguments)]
    fn contract_packed_density_zero_cache_range(
        &self,
        active: &RiActiveStreamingWork,
        packed_density: &[f64],
        nset: usize,
        tau: f64,
        byte_budget: usize,
        pair_tasks: Range<usize>,
    ) -> (Vec<f64>, DensityFittingPassDiagnostics) {
        let mut rhs = vec![0.0; self.naux.saturating_mul(nset)];
        let diagnostics = self.contract_packed_density_zero_cache_range_into_with_scratch(
            &mut SplitRiScratch::default(),
            active,
            packed_density,
            nset,
            tau,
            byte_budget,
            pair_tasks,
            &mut rhs,
            None,
        );
        (rhs, diagnostics)
    }

    #[allow(clippy::too_many_arguments)]
    /// Stream one general-contraction run's pass-1 contribution: one VRR
    /// sweep over the run's shared envelope pair list serves every column.
    ///
    /// Exactness: the pass-1 RHS is linear in the transpose-HRR density
    /// weights, so extracting once against the per-primitive combined
    /// weights `sum_col c_col(prim) * w_col` equals the per-column sweeps
    /// (see [`RiGeneralContractionRun`]). Admission is the union of the
    /// members' active auxiliary masks - conservative with respect to each
    /// member's own density prescreen. Returns `false` with `rhs` untouched
    /// when a member's weights cannot take the cached-class shape; the
    /// caller then walks the run's members through the per-pair path.
    #[allow(clippy::too_many_arguments)]
    fn contract_density_run_zero_cache(
        &self,
        scratch: &mut SplitRiScratch,
        active: &RiActiveStreamingWork,
        run: &RiGeneralContractionRun,
        packed_density: &[f64],
        nset: usize,
        rhs: &mut [f64],
        diagnostics: &mut DensityFittingPassDiagnostics,
    ) -> bool {
        let (i, j0) = self.pairs[run.pair_tasks.start];
        let reverse_bra = self.main[j0].l() > self.main[i].l();
        let (bra_i, bra_j) = if reverse_bra { (j0, i) } else { (i, j0) };
        let ncol = run.ncol();
        let np_col = run.np_col;
        let n_e = os_eri::n_addr(self.main[i].l() + self.main[j0].l());
        let (nci, ncj) = (self.main[i].n_cart(), self.main[j0].n_cart());
        let cart_len = nci.saturating_mul(ncj).saturating_mul(nset);
        let weight_len = n_e * nset;

        if scratch.run_cart_density.len() < ncol * cart_len {
            scratch.run_cart_density.resize(ncol * cart_len, 0.0);
        }
        if scratch.run_pair_weights.len() < np_col * weight_len {
            scratch.run_pair_weights.resize(np_col * weight_len, 0.0);
        }
        scratch.run_pair_weights[..np_col * weight_len].fill(0.0);
        for (col, pair_task) in run.pair_tasks.clone().enumerate() {
            let (_, j) = self.pairs[pair_task];
            self.transform_packed_density_shell_pair_to_cartesian(
                packed_density,
                nset,
                i,
                j,
                reverse_bra,
                &mut scratch.run_cart_density[col * cart_len..(col + 1) * cart_len],
            );
        }
        {
            let SplitRiScratch {
                batch4,
                run_cart_density,
                run_member_weights,
                run_pair_weights,
                ..
            } = scratch;
            for col in 0..ncol {
                let ready = os_eri::int3c2e_bra_hrr_density_weights(
                    &mut batch4.batch,
                    ri_shell_ref(&self.main[bra_i], &self.eff[bra_i]),
                    ri_shell_ref(&self.main[bra_j], &self.eff[bra_j]),
                    &run_cart_density[col * cart_len..(col + 1) * cart_len],
                    nset,
                    run_member_weights,
                );
                if !ready {
                    return false;
                }
                let weights = &run_member_weights[..weight_len];
                let coefficients = &run.column_coefficients[col * np_col..(col + 1) * np_col];
                for (prim, &coefficient) in coefficients.iter().enumerate() {
                    if coefficient == 0.0 {
                        continue;
                    }
                    let target = &mut run_pair_weights[prim * weight_len..(prim + 1) * weight_len];
                    for (target, &weight) in target.iter_mut().zip(weights) {
                        *target += coefficient * weight;
                    }
                }
            }
        }

        // Union admission over the run's members: the mask walk preserves
        // ascending auxiliary order, so accumulation stays deterministic.
        scratch.run_union_mask.clear();
        scratch.run_union_mask.resize(active.mask_words, 0);
        for pair_task in run.pair_tasks.clone() {
            let base = pair_task * active.mask_words;
            for (word, &member) in scratch
                .run_union_mask
                .iter_mut()
                .zip(&active.pair_auxiliary_mask[base..base + active.mask_words])
            {
                *word |= member;
            }
        }
        let direct_count = {
            let SplitRiScratch {
                run_union_mask,
                auxiliary_groups,
                scalar_auxiliary,
                auxiliary_buckets,
                ..
            } = scratch;
            self.collect_selected_cartesian_auxiliary_groups(
                i,
                j0,
                RiAdmittedAuxiliaryShells {
                    words: run_union_mask,
                    word: 0,
                    next_word: 0,
                },
                &active.primitive_pairs.auxiliary,
                auxiliary_groups,
                scalar_auxiliary,
                auxiliary_buckets,
            )
        };
        diagnostics.blocks_evaluated += direct_count;
        diagnostics.blocks_skipped += ncol
            .saturating_mul(self.aux.len())
            .saturating_sub(direct_count);
        if direct_count == 0 {
            return true;
        }

        for task in 0..scratch.auxiliary_groups.len() {
            let (group, active_lanes) = scratch.auxiliary_groups[task];
            let contracted = {
                let SplitRiScratch {
                    batch4,
                    run_pair_weights,
                    ..
                } = scratch;
                let quartet = |p: usize| {
                    [
                        ri_shell_ref(&self.main[bra_i], &self.eff[bra_i]),
                        ri_shell_ref(&self.main[bra_j], &self.eff[bra_j]),
                        ri_shell_ref(&self.aux[p], &self.aux_eff[p]),
                        ri_shell_ref(&self.dummies[p], &[1.0]),
                    ]
                };
                let quartets = [
                    quartet(group[0]),
                    quartet(group[1]),
                    quartet(group[2]),
                    quartet(group[3]),
                ];
                let output_len = |p: usize| self.aux[p].n_cart().saturating_mul(nset);
                let output_lens = [
                    output_len(group[0]),
                    output_len(group[1]),
                    output_len(group[2]),
                    output_len(group[3]),
                ];
                for lane in 0..4 {
                    if batch4.blocks[lane].len() < output_lens[lane] {
                        batch4.blocks[lane].resize(output_lens[lane], 0.0);
                    }
                    batch4.blocks[lane][..output_lens[lane]].fill(0.0);
                }
                let RijBatch4Scratch { batch, blocks, .. } = batch4;
                let [block0, block1, block2, block3] = blocks;
                let mut outputs = [
                    &mut block0[..output_lens[0]],
                    &mut block1[..output_lens[1]],
                    &mut block2[..output_lens[2]],
                    &mut block3[..output_lens[3]],
                ];
                os_eri::int3c2e_value_batch4_contract_density_run_store(
                    batch,
                    &quartets,
                    &active.primitive_pairs.orbital,
                    run.slot,
                    run.column_primitive_is_i1,
                    &active.primitive_pairs.auxiliary,
                    group,
                    &run_pair_weights[..np_col * weight_len],
                    np_col,
                    nset,
                    active_lanes,
                    &mut outputs,
                )
            };
            if contracted {
                for (lane, &p) in group[..active_lanes].iter().enumerate() {
                    let aux_cart_len = self.aux[p].n_cart().saturating_mul(nset);
                    self.accumulate_cartesian_auxiliary_rhs(
                        p,
                        &scratch.batch4.blocks[lane][..aux_cart_len],
                        nset,
                        rhs,
                    );
                }
            } else {
                // The run kernel refused this class; serve the group's
                // auxiliary shells per member so no contribution is lost.
                let SplitRiScratch {
                    batch4,
                    run_cart_density,
                    aux_cart,
                    ..
                } = scratch;
                for &p in &group[..active_lanes] {
                    for (col, pair_task) in run.pair_tasks.clone().enumerate() {
                        self.contract_materialized_cartesian_density_auxiliary(
                            &mut batch4.scalar,
                            bra_i,
                            bra_j,
                            p,
                            pair_task,
                            &active.primitive_pairs,
                            &run_cart_density[col * cart_len..(col + 1) * cart_len],
                            nset,
                            aux_cart,
                            rhs,
                        );
                    }
                }
            }
        }
        {
            let SplitRiScratch {
                batch4,
                run_cart_density,
                aux_cart,
                scalar_auxiliary,
                ..
            } = scratch;
            for &p in scalar_auxiliary.iter() {
                for (col, pair_task) in run.pair_tasks.clone().enumerate() {
                    self.contract_materialized_cartesian_density_auxiliary(
                        &mut batch4.scalar,
                        bra_i,
                        bra_j,
                        p,
                        pair_task,
                        &active.primitive_pairs,
                        &run_cart_density[col * cart_len..(col + 1) * cart_len],
                        nset,
                        aux_cart,
                        rhs,
                    );
                }
            }
        }
        true
    }

    /// Stream one general-contraction run's pass-2 contribution: one VRR
    /// sweep extracts every column's cumulative bra e-class, then the cheap
    /// bra HRR and packed scatter run per member.
    #[allow(clippy::too_many_arguments)]
    fn project_coefficients_run_zero_cache(
        &self,
        scratch: &mut SplitRiScratch,
        active: &RiActiveStreamingWork,
        run: &RiGeneralContractionRun,
        cartesian_coefficients: &[f64],
        nset: usize,
        packed_pair_base: usize,
        packed_j: &mut [f64],
        diagnostics: &mut DensityFittingPassDiagnostics,
    ) {
        let (i, j0) = self.pairs[run.pair_tasks.start];
        let reverse_bra = self.main[j0].l() > self.main[i].l();
        let (bra_i, bra_j) = if reverse_bra { (j0, i) } else { (i, j0) };
        let ncol = run.ncol();
        let np_col = run.np_col;
        let (nci, ncj) = (self.main[i].n_cart(), self.main[j0].n_cart());
        let cart_len = nci.saturating_mul(ncj).saturating_mul(nset);

        scratch.run_union_mask.clear();
        scratch.run_union_mask.resize(active.mask_words, 0);
        for pair_task in run.pair_tasks.clone() {
            let base = pair_task * active.mask_words;
            for (word, &member) in scratch
                .run_union_mask
                .iter_mut()
                .zip(&active.pair_auxiliary_mask[base..base + active.mask_words])
            {
                *word |= member;
            }
        }
        let direct_count = {
            let SplitRiScratch {
                run_union_mask,
                auxiliary_groups,
                scalar_auxiliary,
                auxiliary_buckets,
                ..
            } = scratch;
            self.collect_selected_cartesian_auxiliary_groups(
                i,
                j0,
                RiAdmittedAuxiliaryShells {
                    words: run_union_mask,
                    word: 0,
                    next_word: 0,
                },
                &active.primitive_pairs.auxiliary,
                auxiliary_groups,
                scalar_auxiliary,
                auxiliary_buckets,
            )
        };
        diagnostics.blocks_evaluated += direct_count;
        diagnostics.blocks_skipped += ncol
            .saturating_mul(self.aux.len())
            .saturating_sub(direct_count);
        if direct_count == 0 {
            return;
        }

        if scratch.run_cart_j.len() < ncol * cart_len {
            scratch.run_cart_j.resize(ncol * cart_len, 0.0);
        }
        scratch.run_cart_j[..ncol * cart_len].fill(0.0);
        for task in 0..scratch.auxiliary_groups.len() {
            let (group, active_lanes) = scratch.auxiliary_groups[task];
            let contracted = {
                let SplitRiScratch {
                    batch4, run_cart_j, ..
                } = scratch;
                let quartet = |p: usize| {
                    [
                        ri_shell_ref(&self.main[bra_i], &self.eff[bra_i]),
                        ri_shell_ref(&self.main[bra_j], &self.eff[bra_j]),
                        ri_shell_ref(&self.aux[p], &self.aux_eff[p]),
                        ri_shell_ref(&self.dummies[p], &[1.0]),
                    ]
                };
                let quartets = [
                    quartet(group[0]),
                    quartet(group[1]),
                    quartet(group[2]),
                    quartet(group[3]),
                ];
                let coefficients = group.map(|p| {
                    let start = self.aux_cart_offs[p].saturating_mul(nset);
                    let len = self.aux[p].n_cart().saturating_mul(nset);
                    &cartesian_coefficients[start..start + len]
                });
                let mut outs: Vec<&mut [f64]> =
                    run_cart_j[..ncol * cart_len].chunks_mut(cart_len).collect();
                os_eri::int3c2e_value_batch4_contract_aux_run_store(
                    &mut batch4.batch,
                    &quartets,
                    &active.primitive_pairs.orbital,
                    run.slot,
                    run.column_primitive_is_i1,
                    &active.primitive_pairs.auxiliary,
                    group,
                    coefficients,
                    &run.column_coefficients,
                    ncol,
                    np_col,
                    nset,
                    active_lanes,
                    &mut outs,
                )
            };
            if !contracted {
                let SplitRiScratch {
                    batch4, run_cart_j, ..
                } = scratch;
                for &p in &group[..active_lanes] {
                    for (col, pair_task) in run.pair_tasks.clone().enumerate() {
                        self.project_materialized_cartesian_auxiliary(
                            &mut batch4.scalar,
                            bra_i,
                            bra_j,
                            p,
                            pair_task,
                            &active.primitive_pairs,
                            cartesian_coefficients,
                            nset,
                            &mut run_cart_j[col * cart_len..(col + 1) * cart_len],
                        );
                    }
                }
            }
        }
        {
            let SplitRiScratch {
                batch4,
                run_cart_j,
                scalar_auxiliary,
                ..
            } = scratch;
            for &p in scalar_auxiliary.iter() {
                for (col, pair_task) in run.pair_tasks.clone().enumerate() {
                    self.project_materialized_cartesian_auxiliary(
                        &mut batch4.scalar,
                        bra_i,
                        bra_j,
                        p,
                        pair_task,
                        &active.primitive_pairs,
                        cartesian_coefficients,
                        nset,
                        &mut run_cart_j[col * cart_len..(col + 1) * cart_len],
                    );
                }
            }
        }
        for (col, pair_task) in run.pair_tasks.clone().enumerate() {
            let (_, j) = self.pairs[pair_task];
            self.transform_cartesian_j_shell_pair_to_packed_range(
                &scratch.run_cart_j[col * cart_len..(col + 1) * cart_len],
                nset,
                i,
                j,
                reverse_bra,
                packed_pair_base,
                packed_j,
            );
        }
    }

    fn contract_packed_density_zero_cache_range_into_with_scratch(
        &self,
        scratch: &mut SplitRiScratch,
        active: &RiActiveStreamingWork,
        packed_density: &[f64],
        nset: usize,
        tau: f64,
        byte_budget: usize,
        pair_tasks: Range<usize>,
        rhs: &mut [f64],
        mut replay_cache: Option<RiReplayTaskMut<'_>>,
    ) -> DensityFittingPassDiagnostics {
        debug_assert_eq!(rhs.len(), self.naux.saturating_mul(nset));
        let mut diagnostics = DensityFittingPassDiagnostics::new(tau, byte_budget, 0);
        let max_aux_cart_len = self
            .aux
            .iter()
            .map(Shell::n_cart)
            .max()
            .unwrap_or(0)
            .saturating_mul(nset);
        scratch.resize_aux_cart(max_aux_cart_len);
        let mut next_pair_task = pair_tasks.start;
        while next_pair_task < pair_tasks.end {
            let pair_task = next_pair_task;
            next_pair_task += 1;
            // General-contraction runs bypass the per-pair walk when the
            // whole run sits inside this worker range and no replay cache
            // selects panels inside the run. A refused run falls through to
            // the per-pair path.
            if let Some(run) = active
                .primitive_pairs
                .run_starting_at(pair_task, pair_tasks.end)
            {
                let run_unselected = replay_cache.as_ref().is_none_or(|replay| {
                    replay.pair_value_offsets[run.pair_tasks.start]
                        == replay.pair_value_offsets[run.pair_tasks.end]
                });
                if run_unselected
                    && self.contract_density_run_zero_cache(
                        scratch,
                        active,
                        run,
                        packed_density,
                        nset,
                        rhs,
                        &mut diagnostics,
                    )
                {
                    next_pair_task = run.pair_tasks.end;
                    continue;
                }
            }
            let (i, j) = self.pairs[pair_task];
            scratch.direct_auxiliary.clear();
            let (active_count, cached_count, fills) = if let Some(replay) = replay_cache.as_mut() {
                self.contract_or_fill_replay_cache_pair(
                    &mut scratch.batch4,
                    replay,
                    active,
                    pair_task,
                    packed_density,
                    nset,
                    rhs,
                    &mut scratch.direct_auxiliary,
                )
            } else {
                scratch
                    .direct_auxiliary
                    .extend(active.pair_auxiliary_shells(pair_task));
                (scratch.direct_auxiliary.len(), 0, 0)
            };
            diagnostics.cache_hits += cached_count;
            diagnostics.cache_fills += fills;
            let direct_count = self.collect_selected_cartesian_auxiliary_groups(
                i,
                j,
                scratch.direct_auxiliary.iter().copied(),
                &active.primitive_pairs.auxiliary,
                &mut scratch.auxiliary_groups,
                &mut scratch.scalar_auxiliary,
                &mut scratch.auxiliary_buckets,
            );
            diagnostics.blocks_evaluated += direct_count.saturating_add(fills);
            debug_assert!(direct_count <= active_count);
            diagnostics.blocks_skipped += self.aux.len().saturating_sub(
                cached_count
                    .saturating_add(fills)
                    .saturating_add(direct_count),
            );
            if direct_count == 0 {
                continue;
            }

            let reverse_bra = self.main[j].l() > self.main[i].l();
            let (bra_i, bra_j) = if reverse_bra { (j, i) } else { (i, j) };
            let (nci, ncj) = (self.main[i].n_cart(), self.main[j].n_cart());
            let cart_density_len = nci.saturating_mul(ncj).saturating_mul(nset);
            scratch.resize_cart_density(cart_density_len);
            self.transform_packed_density_shell_pair_to_cartesian(
                packed_density,
                nset,
                i,
                j,
                reverse_bra,
                &mut scratch.cart_density[..cart_density_len],
            );
            let early_density_ready = {
                let SplitRiScratch {
                    batch4,
                    cart_density,
                    class_density,
                    ..
                } = scratch;
                os_eri::int3c2e_bra_hrr_density_weights(
                    &mut batch4.batch,
                    ri_shell_ref(&self.main[bra_i], &self.eff[bra_i]),
                    ri_shell_ref(&self.main[bra_j], &self.eff[bra_j]),
                    &cart_density[..cart_density_len],
                    nset,
                    class_density,
                )
            };
            for task in 0..scratch.auxiliary_groups.len() {
                let (group, active_lanes) = scratch.auxiliary_groups[task];
                let contracted = early_density_ready
                    && self.contract_cartesian_density_auxiliary_batch4(
                        &mut scratch.batch4,
                        bra_i,
                        bra_j,
                        pair_task,
                        &active.primitive_pairs,
                        group,
                        active_lanes,
                        &scratch.class_density,
                        nset,
                    );
                if contracted {
                    for (lane, &p) in group[..active_lanes].iter().enumerate() {
                        let aux_cart_len = self.aux[p].n_cart().saturating_mul(nset);
                        self.accumulate_cartesian_auxiliary_rhs(
                            p,
                            &scratch.batch4.blocks[lane][..aux_cart_len],
                            nset,
                            rhs,
                        );
                    }
                } else {
                    for &p in &group[..active_lanes] {
                        self.contract_materialized_cartesian_density_auxiliary(
                            &mut scratch.batch4.scalar,
                            bra_i,
                            bra_j,
                            p,
                            pair_task,
                            &active.primitive_pairs,
                            &scratch.cart_density[..cart_density_len],
                            nset,
                            &mut scratch.aux_cart,
                            rhs,
                        );
                    }
                }
            }
            for task in 0..scratch.scalar_auxiliary.len() {
                let p = scratch.scalar_auxiliary[task];
                self.contract_materialized_cartesian_density_auxiliary(
                    &mut scratch.batch4.scalar,
                    bra_i,
                    bra_j,
                    p,
                    pair_task,
                    &active.primitive_pairs,
                    &scratch.cart_density[..cart_density_len],
                    nset,
                    &mut scratch.aux_cart,
                    rhs,
                );
            }
        }
        diagnostics
    }

    pub(super) fn project_coefficients_zero_cache_workers(
        &self,
        active: &RiActiveStreamingWork,
        coefficients: &[f64],
        nset: usize,
        tau: f64,
        byte_budget: usize,
        workers: usize,
        replay_cache: Option<&RiReplayCache>,
    ) -> (Vec<f64>, DensityFittingPassDiagnostics) {
        if active.is_empty() {
            let mut diagnostics = DensityFittingPassDiagnostics::new(tau, byte_budget, 0);
            diagnostics.blocks_skipped = self.pairs.len().saturating_mul(self.aux.len());
            return (
                vec![0.0; self.packed_pair_count().saturating_mul(nset)],
                diagnostics,
            );
        }
        #[cfg(target_family = "wasm")]
        let workers = 1;
        let needs_direct_coefficients =
            replay_cache.map_or(true, |cache| cache.has_direct_active_work(active));
        let cartesian_coefficients = if needs_direct_coefficients {
            self.transform_all_auxiliary_coefficients_to_cartesian(coefficients, nset)
        } else {
            Vec::new()
        };
        let worker_count = workers
            .max(1)
            .min(self.main.len().max(1))
            .min(rayon::current_num_threads());
        let ranges = self.streaming_output_ranges_with_workers(worker_count);
        let mut packed_j = vec![0.0; self.packed_pair_count().saturating_mul(nset)];
        if ranges.len() == 1 {
            let diagnostics = self.project_coefficients_zero_cache_range(
                active,
                coefficients,
                &cartesian_coefficients,
                nset,
                tau,
                byte_budget,
                ranges[0].pair_tasks.clone(),
                ranges[0].packed_pairs.start,
                &mut packed_j,
                replay_cache,
            );
            return (packed_j, diagnostics);
        }
        let mut remaining = packed_j.as_mut_slice();
        let mut packed_cursor = 0usize;
        let mut tasks = Vec::with_capacity(ranges.len());
        for range in ranges {
            debug_assert_eq!(range.packed_pairs.start, packed_cursor);
            let chunk_values = range.packed_pairs.len().saturating_mul(nset);
            let current = std::mem::replace(&mut remaining, &mut []);
            let (chunk, tail) = current.split_at_mut(chunk_values);
            remaining = tail;
            packed_cursor = range.packed_pairs.end;
            tasks.push((range.pair_tasks, range.packed_pairs.start, chunk));
        }
        debug_assert!(remaining.is_empty());
        let diagnostics = collect_streaming_tasks_with_worker_limit(
            tasks,
            worker_count,
            SplitRiScratch::default,
            |scratch, (pair_tasks, packed_pair_base, packed_j)| {
                self.project_coefficients_zero_cache_range_with_scratch(
                    scratch,
                    active,
                    coefficients,
                    &cartesian_coefficients,
                    nset,
                    tau,
                    byte_budget,
                    pair_tasks,
                    packed_pair_base,
                    packed_j,
                    replay_cache,
                )
            },
        );
        let diagnostics =
            Self::merge_streaming_diagnostics(tau, byte_budget, 0, worker_count, &diagnostics);
        (packed_j, diagnostics)
    }

    #[allow(clippy::too_many_arguments)]
    fn project_coefficients_zero_cache_range(
        &self,
        active: &RiActiveStreamingWork,
        coefficients: &[f64],
        cartesian_coefficients: &[f64],
        nset: usize,
        tau: f64,
        byte_budget: usize,
        pair_tasks: Range<usize>,
        packed_pair_base: usize,
        packed_j: &mut [f64],
        replay_cache: Option<&RiReplayCache>,
    ) -> DensityFittingPassDiagnostics {
        let mut scratch = SplitRiScratch::default();
        self.project_coefficients_zero_cache_range_with_scratch(
            &mut scratch,
            active,
            coefficients,
            cartesian_coefficients,
            nset,
            tau,
            byte_budget,
            pair_tasks,
            packed_pair_base,
            packed_j,
            replay_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project_coefficients_zero_cache_range_with_scratch(
        &self,
        scratch: &mut SplitRiScratch,
        active: &RiActiveStreamingWork,
        coefficients: &[f64],
        cartesian_coefficients: &[f64],
        nset: usize,
        tau: f64,
        byte_budget: usize,
        pair_tasks: Range<usize>,
        packed_pair_base: usize,
        packed_j: &mut [f64],
        replay_cache: Option<&RiReplayCache>,
    ) -> DensityFittingPassDiagnostics {
        let mut diagnostics = DensityFittingPassDiagnostics::new(tau, byte_budget, 0);
        let mut next_pair_task = pair_tasks.start;
        while next_pair_task < pair_tasks.end {
            let pair_task = next_pair_task;
            next_pair_task += 1;
            // General-contraction runs bypass the per-pair walk when the
            // whole run sits inside this worker range and no replay cache
            // selects panels inside the run.
            if let Some(run) = active
                .primitive_pairs
                .run_starting_at(pair_task, pair_tasks.end)
            {
                let run_unselected = replay_cache.is_none_or(|cache| {
                    cache.pair_value_offsets[run.pair_tasks.start]
                        == cache.pair_value_offsets[run.pair_tasks.end]
                });
                if run_unselected {
                    self.project_coefficients_run_zero_cache(
                        scratch,
                        active,
                        run,
                        cartesian_coefficients,
                        nset,
                        packed_pair_base,
                        packed_j,
                        &mut diagnostics,
                    );
                    next_pair_task = run.pair_tasks.end;
                    continue;
                }
            }
            let (i, j) = self.pairs[pair_task];
            scratch.direct_auxiliary.clear();
            let mut active_count = 0usize;
            let cached_count = replay_cache.map_or(0, |cache| {
                self.project_replay_cache_pair(
                    cache,
                    active,
                    pair_task,
                    coefficients,
                    nset,
                    packed_pair_base,
                    packed_j,
                )
            });
            diagnostics.cache_hits += cached_count;
            for p in active.pair_auxiliary_shells(pair_task) {
                active_count += 1;
                let cached = replay_cache.is_some_and(|cache| cache.is_ready(pair_task, p));
                if !cached {
                    scratch.direct_auxiliary.push(p);
                }
            }
            let direct_count = self.collect_selected_cartesian_auxiliary_groups(
                i,
                j,
                scratch.direct_auxiliary.iter().copied(),
                &active.primitive_pairs.auxiliary,
                &mut scratch.auxiliary_groups,
                &mut scratch.scalar_auxiliary,
                &mut scratch.auxiliary_buckets,
            );
            diagnostics.blocks_evaluated += direct_count;
            debug_assert!(direct_count <= active_count);
            diagnostics.blocks_skipped += self
                .aux
                .len()
                .saturating_sub(cached_count.saturating_add(direct_count));
            if direct_count == 0 {
                continue;
            }

            let reverse_bra = self.main[j].l() > self.main[i].l();
            let (bra_i, bra_j) = if reverse_bra { (j, i) } else { (i, j) };
            let (nci, ncj) = (self.main[i].n_cart(), self.main[j].n_cart());
            let cart_j_len = nci.saturating_mul(ncj).saturating_mul(nset);
            scratch.resize_cart_j(cart_j_len);
            scratch.cart_j[..cart_j_len].fill(0.0);
            for task in 0..scratch.auxiliary_groups.len() {
                let (group, active_lanes) = scratch.auxiliary_groups[task];
                let contracted = self.project_cartesian_auxiliary_batch4(
                    &mut scratch.batch4,
                    bra_i,
                    bra_j,
                    pair_task,
                    &active.primitive_pairs,
                    group,
                    active_lanes,
                    cartesian_coefficients,
                    nset,
                    &mut scratch.cart_j[..cart_j_len],
                );
                if !contracted {
                    for &p in &group[..active_lanes] {
                        self.project_materialized_cartesian_auxiliary(
                            &mut scratch.batch4.scalar,
                            bra_i,
                            bra_j,
                            p,
                            pair_task,
                            &active.primitive_pairs,
                            cartesian_coefficients,
                            nset,
                            &mut scratch.cart_j[..cart_j_len],
                        );
                    }
                }
            }
            for task in 0..scratch.scalar_auxiliary.len() {
                let p = scratch.scalar_auxiliary[task];
                self.project_materialized_cartesian_auxiliary(
                    &mut scratch.batch4.scalar,
                    bra_i,
                    bra_j,
                    p,
                    pair_task,
                    &active.primitive_pairs,
                    cartesian_coefficients,
                    nset,
                    &mut scratch.cart_j[..cart_j_len],
                );
            }
            self.transform_cartesian_j_shell_pair_to_packed_range(
                &scratch.cart_j[..cart_j_len],
                nset,
                i,
                j,
                reverse_bra,
                packed_pair_base,
                packed_j,
            );
        }
        if let Some(cache) = replay_cache {
            diagnostics.cache_resident_bytes = cache.resident_bytes();
            diagnostics.cache_ready_blocks = cache.ready_shell_triples();
        }
        diagnostics
    }
}
