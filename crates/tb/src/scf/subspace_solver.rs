use crate::electronic::fermi::get_fermi_filling_into;
use crate::electronic::{ElectronicState, OCC_TAIL_CUTOFF};
use crate::error::{Error, Result};
use crate::parallel::thread_count;
use crate::scf::solver::{GeneralizedEigenSolver, ScfEigensolver};
use crate::scf::types::{ScfSubspaceAlgorithm, ScfSubspaceSettings};
use ndarray::{Array1, Array2};
use std::time::Duration;

use crate::time::Instant;

const DEFAULT_MIN_WORK_PER_THREAD: usize = 2_000_000;

#[derive(Debug, Clone, Default)]
pub(crate) struct ScfSubspaceStats {
    pub(crate) attempts: usize,
    pub(crate) accepted: usize,
    pub(crate) rejected: usize,
    pub(crate) forced_full: usize,
    pub(crate) davidson_attempts: usize,
    pub(crate) davidson_accepted: usize,
    pub(crate) davidson_corrections: usize,
    pub(crate) lobpcg_prev_used: usize,
    pub(crate) lobpcg_prev_kept: usize,
    pub(crate) lobpcg_cycles: usize,
    pub(crate) lobpcg_inner_accepted: usize,
    pub(crate) occupation_rejected: usize,
    pub(crate) density_rejected: usize,
}

type SubspaceAlgorithm = ScfSubspaceAlgorithm;
type ScfSubspaceConfig = ScfSubspaceSettings;

/// Experimental SCF Ritz-subspace solver.
///
/// The previous SCF molecular orbitals are an S-orthonormal basis:
///
/// ```text
/// Cᵀ S C = I.
/// ```
///
/// For a selected low-energy subspace Q = C[:, 0..m], the generalized problem
///
/// ```text
/// F z = S z ε
/// ```
///
/// is projected to the standard Ritz problem
///
/// ```text
/// K u = u ε,      K = Qᵀ F Q,
/// z = Q u.
/// ```
///
/// The solve is accepted only if the AO residual
///
/// ```text
/// ||Fz - S z ε||∞
/// ```
///
/// is below the configured threshold.  Otherwise the caller must use the normal
/// dense generalized eigensolver.
pub(crate) struct ScfSubspaceSolver {
    n: usize,
    algorithm: ScfEigensolver,
    config: ScfSubspaceConfig,
    basis_by_spin: Vec<Vec<f64>>,
    basis_dim_by_spin: Vec<usize>,
    valid_by_spin: Vec<bool>,
    search_by_spin: Vec<Vec<f64>>,
    search_s_by_spin: Vec<Vec<f64>>,
    search_dim_by_spin: Vec<usize>,
    fc: Vec<f64>,
    sc: Vec<f64>,
    z: Vec<f64>,
    residuals: Vec<f64>,
    residual_norms: Vec<f64>,
    corrections: Vec<f64>,
    correction_f: Vec<f64>,
    correction_s: Vec<f64>,
    selected: Vec<usize>,
    tail_basis: Vec<f64>,
    tail_s: Vec<f64>,
    cycle_basis: Vec<f64>,
    cycle_f: Vec<f64>,
    cycle_s: Vec<f64>,
    next_f: Vec<f64>,
    next_s: Vec<f64>,
    fock_full: Vec<f64>,
    overlap_full: Vec<f64>,
    overlap_full_valid: bool,
    overlap_runs: OverlapRuns,
    projected: Array2<f64>,
    aug_h: Array2<f64>,
    aug_s: Array2<f64>,
    aug_vecs: Array2<f64>,
    identity: Array2<f64>,
    eig: Array1<f64>,
    aug_eig: Array1<f64>,
    small_solver: Option<GeneralizedEigenSolver>,
    small_solver_dim: usize,
    aug_solver: Option<GeneralizedEigenSolver>,
    aug_solver_dim: usize,
    stats: ScfSubspaceStats,
}

#[derive(Debug, Clone, Copy)]
struct AttemptTiming {
    project: Duration,
    small_solve: Duration,
    residual: Duration,
    total: Duration,
}

#[derive(Debug, Clone)]
pub(crate) struct SubspaceAcceptanceInput {
    pub(crate) target_alpha: f64,
    pub(crate) target_beta: Option<f64>,
    pub(crate) temperature: f64,
    pub(crate) previous_logical_occ: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
struct AcceptanceMetrics {
    occupation_delta: f64,
    reduced_density_delta: f64,
    frontier_occupation: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcceptanceReject {
    None,
    Occupation,
    Density,
}

impl ScfSubspaceSolver {
    pub(crate) fn maybe_new(
        n: usize,
        algorithm: ScfEigensolver,
        config: ScfSubspaceConfig,
    ) -> Result<Option<Self>> {
        if !config.enabled {
            return Ok(None);
        }
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            n,
            algorithm,
            config,
            basis_by_spin: Vec::new(),
            basis_dim_by_spin: Vec::new(),
            valid_by_spin: Vec::new(),
            search_by_spin: Vec::new(),
            search_s_by_spin: Vec::new(),
            search_dim_by_spin: Vec::new(),
            fc: Vec::new(),
            sc: Vec::new(),
            z: Vec::new(),
            residuals: Vec::new(),
            residual_norms: Vec::new(),
            corrections: Vec::new(),
            correction_f: Vec::new(),
            correction_s: Vec::new(),
            selected: Vec::new(),
            tail_basis: Vec::new(),
            tail_s: Vec::new(),
            cycle_basis: Vec::new(),
            cycle_f: Vec::new(),
            cycle_s: Vec::new(),
            next_f: Vec::new(),
            next_s: Vec::new(),
            fock_full: Vec::new(),
            overlap_full: Vec::new(),
            overlap_full_valid: false,
            overlap_runs: OverlapRuns::default(),
            projected: Array2::zeros((0, 0)),
            aug_h: Array2::zeros((0, 0)),
            aug_s: Array2::zeros((0, 0)),
            aug_vecs: Array2::zeros((0, 0)),
            identity: Array2::zeros((0, 0)),
            eig: Array1::zeros(0),
            aug_eig: Array1::zeros(0),
            small_solver: None,
            small_solver_dim: 0,
            aug_solver: None,
            aug_solver_dim: 0,
            stats: ScfSubspaceStats::default(),
        }))
    }

    pub(crate) fn stats(&self) -> &ScfSubspaceStats {
        &self.stats
    }

    pub(crate) fn target_dim(
        &self,
        wfn: &ElectronicState,
        ispin: usize,
        temperature: f64,
        eigensolver: ScfEigensolver,
    ) -> usize {
        assert_eq!(
            wfn.nel.len(),
            2,
            "SCF subspace solver needs alpha and beta electron counts"
        );
        let target = if wfn.nspin == 1 {
            wfn.nel[0].max(wfn.nel[1])
        } else {
            assert!(ispin < 2, "SCF spin index is out of range");
            wfn.nel[ispin]
        };
        let occupied = target.ceil().max(1.0) as usize;
        let frontier = if temperature > 0.0 {
            eigensolver.thermal_vector_frontier()
        } else {
            2
        };
        occupied
            .saturating_add(frontier)
            .saturating_add(self.config.extra_frontier)
            .min(self.n)
            .max(1)
    }

    pub(crate) fn capture_from_wavefunction(
        &mut self,
        wfn: &ElectronicState,
        temperature: f64,
        iter: usize,
    ) {
        if iter == 0 {
            self.invalidate_all();
            return;
        }
        let capture_started = Instant::now();
        let nchannels = wfn.nspin.max(1);
        assert_eq!(
            wfn.coeff.len(),
            nchannels,
            "subspace capture coefficient-channel mismatch"
        );
        ensure_len(&mut self.basis_by_spin, nchannels, Vec::new());
        ensure_len(&mut self.basis_dim_by_spin, nchannels, 0usize);
        ensure_len(&mut self.valid_by_spin, nchannels, false);
        ensure_len(&mut self.search_by_spin, nchannels, Vec::new());
        ensure_len(&mut self.search_s_by_spin, nchannels, Vec::new());
        ensure_len(&mut self.search_dim_by_spin, nchannels, 0usize);

        for ispin in 0..nchannels {
            let m = self.target_dim(wfn, ispin, temperature, self.algorithm);
            let coeff = &wfn.coeff[ispin];
            if coeff.nrows() != self.n || coeff.ncols() < m {
                self.valid_by_spin[ispin] = false;
                self.search_dim_by_spin[ispin] = 0;
                self.search_by_spin[ispin].clear();
                self.search_s_by_spin[ispin].clear();
                continue;
            }
            let basis = &mut self.basis_by_spin[ispin];
            if self.basis_dim_by_spin[ispin] != m {
                self.search_dim_by_spin[ispin] = 0;
                self.search_by_spin[ispin].clear();
                self.search_s_by_spin[ispin].clear();
            }
            basis.resize(self.n * m, 0.0);
            pack_coeff_prefix_row_major(coeff, self.n, m, basis);
            self.basis_dim_by_spin[ispin] = m;
            self.valid_by_spin[ispin] = true;
        }

        if self.config.debug {
            eprintln!(
                "DBG_SCF_SUBSPACE_CAPTURE iter={} spins={} ms={:.3}",
                iter + 1,
                nchannels,
                1.0e3 * capture_started.elapsed().as_secs_f64()
            );
        }
    }

    fn invalidate_all(&mut self) {
        for valid in &mut self.valid_by_spin {
            *valid = false;
        }
        for dim in &mut self.search_dim_by_spin {
            *dim = 0;
        }
        for search in &mut self.search_by_spin {
            search.clear();
        }
        for search_s in &mut self.search_s_by_spin {
            search_s.clear();
        }
    }

    pub(crate) fn should_try(
        &mut self,
        iter: usize,
        ispin: usize,
        previous_delta_p: Option<f64>,
    ) -> bool {
        if iter < self.config.min_iter {
            self.stats.forced_full += 1;
            return false;
        }
        if self.config.full_period > 0 && iter % self.config.full_period == 0 {
            self.stats.forced_full += 1;
            return false;
        }
        if previous_delta_p
            .map(|delta| !delta.is_finite() || delta > self.config.max_density_error)
            .unwrap_or(true)
        {
            self.stats.forced_full += 1;
            return false;
        }
        self.valid_by_spin.get(ispin).copied().unwrap_or(false)
    }

    pub(crate) fn try_solve_for_spin(
        &mut self,
        iter: usize,
        ispin: usize,
        fock_and_coeff: &mut Array2<f64>,
        overlap: &Array2<f64>,
        eigenvalues_out: &mut Array1<f64>,
        acceptance: Option<&SubspaceAcceptanceInput>,
    ) -> Result<Option<usize>> {
        self.stats.attempts += 1;
        let total_started = Instant::now();
        let m = self.basis_dim_by_spin.get(ispin).copied().unwrap_or(0);
        if m == 0 || m > self.n {
            self.stats.rejected += 1;
            return Ok(None);
        }
        if fock_and_coeff.dim() != (self.n, self.n) || overlap.dim() != (self.n, self.n) {
            self.stats.rejected += 1;
            return Ok(None);
        }
        if self
            .basis_by_spin
            .get(ispin)
            .map(|basis| basis.len() != self.n * m)
            .unwrap_or(true)
        {
            self.stats.rejected += 1;
            return Ok(None);
        }

        self.ensure_workspace(m)?;
        let basis = &self.basis_by_spin[ispin];
        let threads = subspace_thread_count(self.n, m);

        let project_started = Instant::now();
        pack_symmetric_upper_row_major(fock_and_coeff, self.n, &mut self.fock_full)?;
        if !self.overlap_full_valid {
            pack_symmetric_upper_row_major(overlap, self.n, &mut self.overlap_full)?;
            // The overlap is fixed for this geometry. Cache its exact row
            // support once; every subspace dimension uses the same schedule.
            self.overlap_runs = OverlapRuns::new(&self.overlap_full, self.n);
            self.overlap_full_valid = true;
        }
        project_fock_and_overlap(
            &self.fock_full,
            &self.overlap_full,
            basis,
            self.n,
            m,
            threads,
            &self.overlap_runs,
            &mut self.fc,
            &mut self.sc,
            &mut self.projected,
        )?;
        let project_time = project_started.elapsed();

        let solve_started = Instant::now();
        if let Some(solver) = self.small_solver.as_mut() {
            solver
                .solve_standard_values_into_prepared_in_place(&mut self.projected, &mut self.eig)?;
        } else {
            return Err(Error::Numerical(
                "SCF subspace solver: missing projected eigensolver".to_string(),
            ));
        }
        let small_solve_time = solve_started.elapsed();

        let residual_started = Instant::now();
        let residual = if matches!(
            self.config.algorithm,
            SubspaceAlgorithm::Davidson | SubspaceAlgorithm::Lobpcg
        ) {
            self.residuals.resize(self.n * m, 0.0);
            self.residual_norms.resize(m, 0.0);
            residual_backtransform_and_store(
                basis,
                &self.fc,
                &self.sc,
                &self.projected,
                &self.eig,
                self.n,
                m,
                threads,
                &mut self.z,
                &mut self.residuals,
                &mut self.residual_norms,
            )
        } else {
            residual_and_backtransform(
                basis,
                &self.fc,
                &self.sc,
                &self.projected,
                &self.eig,
                self.n,
                m,
                threads,
                &mut self.z,
            )
        };
        let residual_time = residual_started.elapsed();

        let (accepted, _accept_metrics, reject_reason) = Self::acceptance_status(
            &self.config,
            residual,
            &self.projected,
            m,
            m,
            &self.eig,
            acceptance,
        );
        self.record_acceptance_reject(reject_reason);
        let timing = AttemptTiming {
            project: project_time,
            small_solve: small_solve_time,
            residual: residual_time,
            total: total_started.elapsed(),
        };

        if accepted {
            write_subspace_solution(
                fock_and_coeff,
                eigenvalues_out,
                &self.z,
                &self.eig,
                self.n,
                m,
            );
            if let Some(valid) = self.valid_by_spin.get_mut(ispin) {
                *valid = true;
            }
            self.stats.accepted += 1;
            self.debug_attempt(iter, ispin, m, threads, residual, true, timing);
            Ok(Some(m))
        } else if matches!(
            self.config.algorithm,
            SubspaceAlgorithm::Davidson | SubspaceAlgorithm::Lobpcg
        ) {
            self.debug_attempt(iter, ispin, m, threads, residual, false, timing);
            self.try_davidson_augmented_for_spin(
                iter,
                ispin,
                fock_and_coeff,
                eigenvalues_out,
                m,
                threads,
                residual,
                acceptance,
            )
        } else {
            if let Some(valid) = self.valid_by_spin.get_mut(ispin) {
                *valid = false;
            }
            self.stats.rejected += 1;
            self.debug_attempt(iter, ispin, m, threads, residual, false, timing);
            Ok(None)
        }
    }

    fn ensure_workspace(&mut self, m: usize) -> Result<()> {
        self.fc.resize(self.n * m, 0.0);
        self.sc.resize(self.n * m, 0.0);
        self.z.resize(self.n * m, 0.0);
        self.fock_full.resize(self.n * self.n, 0.0);
        self.overlap_full.resize(self.n * self.n, 0.0);
        if self.projected.dim() != (m, m) {
            self.projected = Array2::zeros((m, m));
        } else {
            self.projected.fill(0.0);
        }
        if self.eig.len() != m {
            self.eig = Array1::zeros(m);
        } else {
            self.eig.fill(0.0);
        }
        if self.identity.dim() != (m, m) {
            self.identity = Array2::zeros((m, m));
            for i in 0..m {
                self.identity[[i, i]] = 1.0;
            }
            let mut solver = GeneralizedEigenSolver::with_algorithm(m, ScfEigensolver::Sygvd)?;
            solver.prepare_overlap(&self.identity)?;
            self.small_solver = Some(solver);
            self.small_solver_dim = m;
        } else if self.small_solver_dim != m || self.small_solver.is_none() {
            let mut solver = GeneralizedEigenSolver::with_algorithm(m, ScfEigensolver::Sygvd)?;
            solver.prepare_overlap(&self.identity)?;
            self.small_solver = Some(solver);
            self.small_solver_dim = m;
        }
        Ok(())
    }

    fn ensure_aug_workspace(&mut self, d: usize) -> Result<()> {
        if self.aug_h.dim() != (d, d) {
            self.aug_h = Array2::zeros((d, d));
        } else {
            self.aug_h.fill(0.0);
        }
        if self.aug_s.dim() != (d, d) {
            self.aug_s = Array2::zeros((d, d));
        } else {
            self.aug_s.fill(0.0);
        }
        for i in 0..d {
            self.aug_s[[i, i]] = 1.0;
        }
        if self.aug_vecs.dim() != (d, d) {
            self.aug_vecs = Array2::zeros((d, d));
        } else {
            self.aug_vecs.fill(0.0);
        }
        if self.aug_eig.len() != d {
            self.aug_eig = Array1::zeros(d);
        } else {
            self.aug_eig.fill(0.0);
        }
        if self.aug_solver_dim != d || self.aug_solver.is_none() {
            let mut solver = GeneralizedEigenSolver::with_algorithm(d, ScfEigensolver::Sygvd)?;
            solver.prepare_overlap(&self.aug_s)?;
            self.aug_solver = Some(solver);
            self.aug_solver_dim = d;
        }
        Ok(())
    }

    fn try_davidson_augmented_for_spin(
        &mut self,
        iter: usize,
        ispin: usize,
        fock_and_coeff: &mut Array2<f64>,
        eigenvalues_out: &mut Array1<f64>,
        m: usize,
        threads: usize,
        initial_residual: f64,
        acceptance: Option<&SubspaceAcceptanceInput>,
    ) -> Result<Option<usize>> {
        self.stats.davidson_attempts += 1;
        let total_started = Instant::now();
        let n = self.n;
        let use_lobpcg = self.config.algorithm == SubspaceAlgorithm::Lobpcg;
        let max_cycles = if use_lobpcg {
            self.config.lobpcg_max_cycles.max(1)
        } else {
            1
        };
        let probe_limit = self.config.max_residual * self.config.davidson_probe_factor.max(1.0);
        if initial_residual > probe_limit {
            self.stats.rejected += 1;
            if let Some(valid) = self.valid_by_spin.get_mut(ispin) {
                *valid = false;
            }
            if !self.config.lobpcg_store_rejected {
                self.clear_lobpcg_search(ispin);
            }
            if self.config.debug || diagnostic_env_var_os!("TB_DEBUG_SCF_DAVIDSON").is_some() {
                eprintln!(
                    "DBG_SCF_DAVIDSON_SKIP iter={} spin={} n={} m={} initial_residual={:.6e} probe_limit={:.6e}",
                    iter + 1,
                    ispin,
                    n,
                    m,
                    initial_residual,
                    probe_limit,
                );
            }
            return Ok(None);
        }

        let max_aug_default = n
            .saturating_mul(3)
            .saturating_div(4)
            .max(m.saturating_add(1));
        let max_aug_dim = self
            .config
            .max_aug_dim
            .unwrap_or(max_aug_default)
            .max(m.saturating_add(1))
            .min(n);
        if max_aug_dim <= m || self.residual_norms.len() < m || self.residuals.len() < n * m {
            self.stats.rejected += 1;
            if let Some(valid) = self.valid_by_spin.get_mut(ispin) {
                *valid = false;
            }
            if !self.config.lobpcg_store_rejected {
                self.clear_lobpcg_search(ispin);
            }
            return Ok(None);
        }

        self.cycle_basis.resize(n * m, 0.0);
        self.cycle_f.resize(n * m, 0.0);
        self.cycle_s.resize(n * m, 0.0);
        self.next_f.resize(n * m, 0.0);
        self.next_s.resize(n * m, 0.0);
        self.cycle_basis[..n * m].copy_from_slice(&self.basis_by_spin[ispin][..n * m]);
        self.cycle_f[..n * m].copy_from_slice(&self.fc[..n * m]);
        self.cycle_s[..n * m].copy_from_slice(&self.sc[..n * m]);

        let mut last_residual = initial_residual;
        let mut last_metrics = AcceptanceMetrics {
            occupation_delta: 0.0,
            reduced_density_delta: 0.0,
            frontier_occupation: 0.0,
        };
        let mut total_corrections = 0usize;
        let mut last_tail_count = 0usize;
        let mut last_lobpcg_used = 0usize;

        for cycle in 0..max_cycles {
            if use_lobpcg {
                self.stats.lobpcg_cycles += 1;
            }

            self.selected.clear();
            select_correction_columns(
                &self.residual_norms[..m],
                self.config.max_residual,
                self.config.davidson_block,
                max_aug_dim - m,
                &mut self.selected,
            );
            if self.selected.is_empty() {
                self.stats.rejected += 1;
                if let Some(valid) = self.valid_by_spin.get_mut(ispin) {
                    *valid = false;
                }
                if !self.config.lobpcg_store_rejected {
                    self.clear_lobpcg_search(ispin);
                }
                return Ok(None);
            }

            let correction_started = Instant::now();
            let requested = self.selected.len();
            self.corrections.resize(n * requested, 0.0);
            let mut correction_count = build_davidson_corrections(
                &self.fock_full,
                &self.overlap_full,
                &self.cycle_basis,
                &self.cycle_s,
                &self.residuals,
                &self.eig,
                &self.selected,
                n,
                m,
                self.config.davidson_precond_shift,
                self.config.davidson_min_vector_norm,
                &mut self.corrections,
            );
            if correction_count > 0 {
                self.correction_s.resize(n * correction_count, 0.0);
                matmul_left_row_major(
                    &self.overlap_full,
                    &self.corrections[..n * correction_count],
                    n,
                    correction_count,
                    threads,
                    &mut self.correction_s,
                );
                correction_count = normalize_corrections_s_metric(
                    &mut self.corrections,
                    &mut self.correction_s,
                    n,
                    correction_count,
                    self.config.davidson_min_vector_norm,
                );
            }

            let previous_search_dim = if use_lobpcg && cycle == 0 {
                self.search_dim_by_spin.get(ispin).copied().unwrap_or(0)
            } else {
                0
            };
            let tail_cap = (max_aug_dim - m)
                .min(correction_count.saturating_add(previous_search_dim))
                .max(correction_count);
            if tail_cap == 0 {
                self.stats.rejected += 1;
                if let Some(valid) = self.valid_by_spin.get_mut(ispin) {
                    *valid = false;
                }
                if !self.config.lobpcg_store_rejected {
                    self.clear_lobpcg_search(ispin);
                }
                return Ok(None);
            }

            self.tail_basis.resize(n * tail_cap, 0.0);
            self.tail_s.resize(n * tail_cap, 0.0);
            self.tail_basis[..n * tail_cap].fill(0.0);
            self.tail_s[..n * tail_cap].fill(0.0);

            copy_row_major_columns(
                &self.corrections,
                n,
                correction_count,
                &mut self.tail_basis,
                tail_cap,
                0,
                correction_count,
            );
            copy_row_major_columns(
                &self.correction_s,
                n,
                correction_count,
                &mut self.tail_s,
                tail_cap,
                0,
                correction_count,
            );

            let mut tail_count = correction_count;
            let mut lobpcg_used = 0usize;
            if use_lobpcg && cycle == 0 && tail_count < tail_cap && previous_search_dim > 0 {
                let prev_basis = self
                    .search_by_spin
                    .get(ispin)
                    .map(|values| values.as_slice())
                    .unwrap_or(&[]);
                let prev_s = self
                    .search_s_by_spin
                    .get(ispin)
                    .map(|values| values.as_slice())
                    .unwrap_or(&[]);
                lobpcg_used = append_lobpcg_search_directions(
                    prev_basis,
                    prev_s,
                    previous_search_dim,
                    &self.cycle_basis,
                    &self.cycle_s,
                    n,
                    m,
                    tail_cap,
                    &mut tail_count,
                    self.config.davidson_min_vector_norm,
                    &mut self.tail_basis,
                    &mut self.tail_s,
                );
                self.stats.lobpcg_prev_used += lobpcg_used;
            }
            if tail_count == 0 {
                self.stats.rejected += 1;
                if let Some(valid) = self.valid_by_spin.get_mut(ispin) {
                    *valid = false;
                }
                if !self.config.lobpcg_store_rejected {
                    self.clear_lobpcg_search(ispin);
                }
                return Ok(None);
            }
            if tail_count < tail_cap {
                compact_row_major_columns(&mut self.tail_basis, n, tail_cap, tail_count);
                compact_row_major_columns(&mut self.tail_s, n, tail_cap, tail_count);
            }
            let correction_time = correction_started.elapsed();
            self.stats.davidson_corrections += correction_count;
            total_corrections += correction_count;
            last_tail_count = tail_count;
            last_lobpcg_used = lobpcg_used;

            let d = m + tail_count;
            self.ensure_aug_workspace(d)?;
            self.correction_f.resize(n * tail_count, 0.0);

            let project_started = Instant::now();
            matmul_left_row_major(
                &self.fock_full,
                &self.tail_basis[..n * tail_count],
                n,
                tail_count,
                threads,
                &mut self.correction_f,
            );
            project_augmented_from_tail_diagonal(
                &self.eig,
                &self.cycle_basis,
                &self.tail_basis[..n * tail_count],
                &self.correction_f,
                n,
                m,
                tail_count,
                threads,
                &mut self.aug_h,
            );
            let project_time = project_started.elapsed();

            let solve_started = Instant::now();
            if let Some(solver) = self.aug_solver.as_mut() {
                solver.solve_standard_values_into_prepared_in_place(
                    &mut self.aug_h,
                    &mut self.aug_eig,
                )?;
            } else {
                return Err(Error::Numerical(
                    "SCF LOBPCG subspace solver: missing augmented eigensolver".to_string(),
                ));
            }
            let solve_time = solve_started.elapsed();

            let residual_started = Instant::now();
            let residual = residual_backtransform_split_store_products(
                &self.cycle_basis,
                &self.cycle_f,
                &self.cycle_s,
                &self.tail_basis[..n * tail_count],
                &self.correction_f,
                &self.tail_s[..n * tail_count],
                &self.aug_h,
                &self.aug_eig,
                n,
                m,
                tail_count,
                threads,
                &mut self.z,
                &mut self.residuals,
                &mut self.residual_norms,
                &mut self.next_f,
                &mut self.next_s,
            );
            let residual_time = residual_started.elapsed();
            last_residual = residual;

            let (accepted, metrics, reject_reason) = Self::acceptance_status(
                &self.config,
                residual,
                &self.aug_h,
                d,
                m,
                &self.aug_eig,
                acceptance,
            );
            self.record_acceptance_reject(reject_reason);
            last_metrics = metrics;

            if use_lobpcg && (accepted || self.config.lobpcg_store_rejected) {
                let keep = update_lobpcg_search_from_tail(
                    &self.tail_basis[..n * tail_count],
                    &self.tail_s[..n * tail_count],
                    &self.aug_h,
                    &self.selected,
                    n,
                    m,
                    tail_count,
                    self.config.davidson_block,
                    self.search_by_spin
                        .get_mut(ispin)
                        .expect("missing LOBPCG search slot"),
                    self.search_s_by_spin
                        .get_mut(ispin)
                        .expect("missing LOBPCG S-search slot"),
                );
                if let Some(dim) = self.search_dim_by_spin.get_mut(ispin) {
                    *dim = keep;
                }
                self.stats.lobpcg_prev_kept += keep;
            } else if use_lobpcg && !accepted && !self.config.lobpcg_store_rejected {
                self.clear_lobpcg_search(ispin);
            }

            if self.config.debug || diagnostic_env_var_os!("TB_DEBUG_SCF_DAVIDSON").is_some() {
                eprintln!(
                    "DBG_SCF_DAVIDSON iter={} spin={} cycle={} n={} m={} aug={} corrections={} tail={} lobpcg_used={} threads={} accepted={} initial_residual={:.6e} residual={:.6e} occ_delta={:.6e} red_density_delta={:.6e} frontier_occ={:.6e} correction_ms={:.3} project_ms={:.3} solve_ms={:.3} residual_ms={:.3} total_ms={:.3}",
                    iter + 1,
                    ispin,
                    cycle + 1,
                    n,
                    m,
                    d,
                    correction_count,
                    tail_count,
                    lobpcg_used,
                    threads,
                    accepted,
                    initial_residual,
                    residual,
                    metrics.occupation_delta,
                    metrics.reduced_density_delta,
                    metrics.frontier_occupation,
                    1.0e3 * correction_time.as_secs_f64(),
                    1.0e3 * project_time.as_secs_f64(),
                    1.0e3 * solve_time.as_secs_f64(),
                    1.0e3 * residual_time.as_secs_f64(),
                    1.0e3 * total_started.elapsed().as_secs_f64(),
                );
            }

            if accepted {
                write_subspace_solution(
                    fock_and_coeff,
                    eigenvalues_out,
                    &self.z,
                    &self.aug_eig,
                    n,
                    m,
                );
                if let Some(valid) = self.valid_by_spin.get_mut(ispin) {
                    *valid = true;
                }
                self.stats.accepted += 1;
                self.stats.davidson_accepted += 1;
                if cycle > 0 {
                    self.stats.lobpcg_inner_accepted += 1;
                }
                return Ok(Some(m));
            }

            if cycle + 1 >= max_cycles {
                break;
            }

            self.cycle_basis[..n * m].copy_from_slice(&self.z[..n * m]);
            self.cycle_f[..n * m].copy_from_slice(&self.next_f[..n * m]);
            self.cycle_s[..n * m].copy_from_slice(&self.next_s[..n * m]);
            assert!(
                self.eig.len() >= m && self.aug_eig.len() >= m,
                "subspace eigenvalue workspace is shorter than the active subspace"
            );
            for col in 0..m {
                self.eig[col] = self.aug_eig[col];
            }
        }

        if let Some(valid) = self.valid_by_spin.get_mut(ispin) {
            *valid = false;
        }
        self.stats.rejected += 1;
        if self.config.debug || diagnostic_env_var_os!("TB_DEBUG_SCF_DAVIDSON").is_some() {
            eprintln!(
                "DBG_SCF_DAVIDSON_REJECT iter={} spin={} n={} m={} cycles={} corrections={} tail={} lobpcg_used={} residual={:.6e} occ_delta={:.6e} red_density_delta={:.6e} frontier_occ={:.6e} total_ms={:.3}",
                iter + 1,
                ispin,
                n,
                m,
                max_cycles,
                total_corrections,
                last_tail_count,
                last_lobpcg_used,
                last_residual,
                last_metrics.occupation_delta,
                last_metrics.reduced_density_delta,
                last_metrics.frontier_occupation,
                1.0e3 * total_started.elapsed().as_secs_f64(),
            );
        }
        Ok(None)
    }

    fn record_acceptance_reject(&mut self, reject: AcceptanceReject) {
        match reject {
            AcceptanceReject::None => {}
            AcceptanceReject::Occupation => self.stats.occupation_rejected += 1,
            AcceptanceReject::Density => self.stats.density_rejected += 1,
        }
    }

    fn acceptance_status(
        config: &ScfSubspaceConfig,
        residual: f64,
        reduced_vectors: &Array2<f64>,
        reduced_dim: usize,
        m: usize,
        eig: &Array1<f64>,
        acceptance: Option<&SubspaceAcceptanceInput>,
    ) -> (bool, AcceptanceMetrics, AcceptanceReject) {
        let zero = AcceptanceMetrics {
            occupation_delta: 0.0,
            reduced_density_delta: 0.0,
            frontier_occupation: 0.0,
        };
        if !residual.is_finite() || residual > config.max_residual {
            return (false, zero, AcceptanceReject::None);
        }
        let Some(input) = acceptance else {
            return (true, zero, AcceptanceReject::None);
        };
        let metrics = acceptance_metrics(reduced_vectors, reduced_dim, m, eig, input);
        if input.temperature > 0.0 && metrics.frontier_occupation > OCC_TAIL_CUTOFF {
            return (false, metrics, AcceptanceReject::Occupation);
        }
        if metrics.occupation_delta > config.max_occupation_delta {
            return (false, metrics, AcceptanceReject::Occupation);
        }
        if metrics.reduced_density_delta > config.max_reduced_density_delta {
            return (false, metrics, AcceptanceReject::Density);
        }
        (true, metrics, AcceptanceReject::None)
    }

    fn clear_lobpcg_search(&mut self, ispin: usize) {
        if let Some(dim) = self.search_dim_by_spin.get_mut(ispin) {
            *dim = 0;
        }
        if let Some(search) = self.search_by_spin.get_mut(ispin) {
            search.clear();
        }
        if let Some(search_s) = self.search_s_by_spin.get_mut(ispin) {
            search_s.clear();
        }
    }

    fn debug_attempt(
        &self,
        iter: usize,
        ispin: usize,
        m: usize,
        threads: usize,
        residual: f64,
        accepted: bool,
        timing: AttemptTiming,
    ) {
        if self.config.debug {
            eprintln!(
                "DBG_SCF_SUBSPACE iter={} spin={} n={} m={} threads={} accepted={} residual={:.6e} project_ms={:.3} solve_ms={:.3} residual_ms={:.3} total_ms={:.3}",
                iter + 1,
                ispin,
                self.n,
                m,
                threads,
                accepted,
                residual,
                1.0e3 * timing.project.as_secs_f64(),
                1.0e3 * timing.small_solve.as_secs_f64(),
                1.0e3 * timing.residual.as_secs_f64(),
                1.0e3 * timing.total.as_secs_f64(),
            );
        }
    }
}

fn ensure_len<T: Clone>(values: &mut Vec<T>, len: usize, fill: T) {
    if values.len() < len {
        values.resize(len, fill);
    }
}

fn subspace_thread_count(n: usize, m: usize) -> usize {
    let total_work = n.saturating_mul(n).saturating_mul(m).saturating_mul(2);
    thread_count(n, total_work, DEFAULT_MIN_WORK_PER_THREAD)
}

fn pack_coeff_prefix_row_major(coeff: &Array2<f64>, n: usize, m: usize, out: &mut [f64]) {
    for row in 0..n {
        let dst = &mut out[row * m..row * m + m];
        for col in 0..m {
            dst[col] = coeff[[row, col]];
        }
    }
}

fn pack_symmetric_upper_row_major(matrix: &Array2<f64>, n: usize, out: &mut [f64]) -> Result<()> {
    if matrix.dim() != (n, n) || out.len() != n * n {
        return Err(Error::InvalidInput(
            "SCF subspace symmetric pack: incompatible matrix dimensions".to_string(),
        ));
    }
    for row in 0..n {
        let dst = &mut out[row * n..row * n + n];
        for col in 0..n {
            let (i, j) = if row <= col { (row, col) } else { (col, row) };
            dst[col] = matrix[[i, j]];
        }
    }
    Ok(())
}

#[derive(Default)]
struct OverlapRuns {
    offsets: Vec<usize>,
    runs: Vec<std::ops::Range<usize>>,
}

impl OverlapRuns {
    fn new(overlap: &[f64], n: usize) -> Self {
        let mut support = Self::default();
        support.offsets.reserve(n + 1);
        support.offsets.push(0);
        for row in overlap.chunks_exact(n) {
            let mut k = 0;
            while k < n {
                while k < n && row[k] == 0.0 {
                    k += 1;
                }
                let start = k;
                while k < n && row[k] != 0.0 {
                    k += 1;
                }
                if start < k {
                    support.runs.push(start..k);
                }
            }
            support.offsets.push(support.runs.len());
        }
        support
    }

    fn row(&self, row: usize) -> &[std::ops::Range<usize>] {
        &self.runs[self.offsets[row]..self.offsets[row + 1]]
    }
}

fn project_fock_and_overlap(
    fock: &[f64],
    overlap: &[f64],
    basis: &[f64],
    n: usize,
    m: usize,
    threads: usize,
    overlap_runs: &OverlapRuns,
    fc: &mut [f64],
    sc: &mut [f64],
    projected: &mut Array2<f64>,
) -> Result<()> {
    fc.fill(0.0);
    sc.fill(0.0);
    projected.fill(0.0);

    if basis.len() != n * m
        || fock.len() != n * n
        || overlap.len() != n * n
        || fc.len() != n * m
        || sc.len() != n * m
        || overlap_runs.offsets.len() != n + 1
    {
        return Err(Error::InvalidInput(
            "SCF subspace projection: incompatible workspace dimensions".to_string(),
        ));
    }

    matmul_two_left_row_major(
        fock, overlap, basis, n, m, threads, overlap_runs, fc, sc,
    );
    project_ct_fc_row_major(basis, fc, n, m, threads, projected);
    symmetrize_square(projected, m);
    Ok(())
}

fn matmul_two_left_row_major(
    fock: &[f64],
    overlap: &[f64],
    basis: &[f64],
    n: usize,
    m: usize,
    threads: usize,
    overlap_runs: &OverlapRuns,
    fc: &mut [f64],
    sc: &mut [f64],
) {
    if threads <= 1 || n < 2 {
        matmul_two_left_rows(fock, overlap, basis, n, m, 0, n, overlap_runs, fc, sc);
        return;
    }

    let rows_per_thread = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_idx, (fc_chunk, sc_chunk)) in fc
            .chunks_mut(rows_per_thread * m)
            .zip(sc.chunks_mut(rows_per_thread * m))
            .enumerate()
        {
            let row_start = chunk_idx * rows_per_thread;
            let row_end = (row_start + fc_chunk.len() / m).min(n);
            if row_start >= row_end {
                continue;
            }
            scope.spawn(move || {
                matmul_two_left_rows(
                    fock, overlap, basis, n, m, row_start, row_end,
                    overlap_runs, fc_chunk, sc_chunk,
                );
            });
        }
    });
}

fn matmul_two_left_rows(
    fock: &[f64],
    overlap: &[f64],
    basis: &[f64],
    n: usize,
    m: usize,
    row_start: usize,
    row_end: usize,
    overlap_runs: &OverlapRuns,
    fc_chunk: &mut [f64],
    sc_chunk: &mut [f64],
) {
    for row in row_start..row_end {
        let local = row - row_start;
        let fc_row = &mut fc_chunk[local * m..local * m + m];
        let sc_row = &mut sc_chunk[local * m..local * m + m];
        let f_row = &fock[row * n..(row + 1) * n];
        let s_row = &overlap[row * n..(row + 1) * n];
        let mut next = 0;
        // Each accumulator keeps ascending k order. Exact-zero S intervals
        // omit only S updates; their F updates remain in the same pass.
        for run in overlap_runs.row(row) {
            for k in next..run.start {
                let f = f_row[k];
                let c = &basis[k * m..(k + 1) * m];
                for col in 0..m {
                    fc_row[col] += f * c[col];
                }
            }
            for k in run.clone() {
                let f = f_row[k];
                let s = s_row[k];
                let c = &basis[k * m..(k + 1) * m];
                for col in 0..m {
                    fc_row[col] += f * c[col];
                    sc_row[col] += s * c[col];
                }
            }
            next = run.end;
        }
        for k in next..n {
            let f = f_row[k];
            let c = &basis[k * m..(k + 1) * m];
            for col in 0..m {
                fc_row[col] += f * c[col];
            }
        }
    }
}

fn project_ct_fc_row_major(
    basis: &[f64],
    fc: &[f64],
    n: usize,
    m: usize,
    threads: usize,
    projected: &mut Array2<f64>,
) {
    if threads <= 1 || n < 2 {
        let mut local = vec![0.0; m * m];
        project_rows_into_local(basis, fc, 0, n, m, &mut local);
        copy_local_to_projected(&local, projected, m);
        return;
    }

    let rows_per_thread = n.div_ceil(threads);
    let mut locals = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let row_start = tid * rows_per_thread;
            let row_end = (row_start + rows_per_thread).min(n);
            if row_start >= row_end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut local = vec![0.0; m * m];
                project_rows_into_local(basis, fc, row_start, row_end, m, &mut local);
                local
            }));
        }
        for handle in handles {
            locals.push(
                handle
                    .join()
                    .expect("SCF subspace projection worker panicked"),
            );
        }
    });

    projected.fill(0.0);
    for local in locals {
        for row in 0..m {
            for col in 0..m {
                projected[[row, col]] += local[row * m + col];
            }
        }
    }
}

fn project_rows_into_local(
    basis: &[f64],
    fc: &[f64],
    row_start: usize,
    row_end: usize,
    m: usize,
    local: &mut [f64],
) {
    for row in row_start..row_end {
        let c = &basis[row * m..row * m + m];
        let f = &fc[row * m..row * m + m];
        for a in 0..m {
            let ca = c[a];
            if ca == 0.0 {
                continue;
            }
            let local_row = &mut local[a * m..a * m + m];
            for b in 0..m {
                local_row[b] += ca * f[b];
            }
        }
    }
}

fn copy_local_to_projected(local: &[f64], projected: &mut Array2<f64>, m: usize) {
    for row in 0..m {
        for col in 0..m {
            projected[[row, col]] = local[row * m + col];
        }
    }
}

fn symmetrize_square(matrix: &mut Array2<f64>, n: usize) {
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (matrix[[i, j]] + matrix[[j, i]]);
            matrix[[i, j]] = avg;
            matrix[[j, i]] = avg;
        }
    }
}

fn select_correction_columns(
    residual_norms: &[f64],
    threshold: f64,
    configured_block: usize,
    capacity: usize,
    selected: &mut Vec<usize>,
) {
    selected.clear();
    if capacity == 0 {
        return;
    }
    let mut candidates: Vec<(usize, f64)> = residual_norms
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, norm)| norm.is_finite() && *norm > threshold)
        .collect();
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let limit = if configured_block == 0 {
        capacity
    } else {
        configured_block.min(capacity)
    };
    selected.extend(candidates.into_iter().take(limit).map(|(idx, _)| idx));
    selected.sort_unstable();
}

fn build_davidson_corrections(
    fock: &[f64],
    overlap: &[f64],
    basis: &[f64],
    sc: &[f64],
    residuals: &[f64],
    eig: &Array1<f64>,
    selected: &[usize],
    n: usize,
    m: usize,
    precond_shift: f64,
    min_vector_norm: f64,
    corrections: &mut [f64],
) -> usize {
    let work_cols = selected.len();
    if work_cols == 0 {
        return 0;
    }

    let mut accepted = 0usize;
    let shift = precond_shift.abs().max(1.0e-14);
    let min_norm2 = min_vector_norm.abs().max(1.0e-30);

    for &col in selected {
        if col >= m || col >= eig.len() {
            continue;
        }
        let out_col = accepted;
        let lambda = eig[col];

        for row in 0..n {
            let denom = lambda * overlap[row * n + row] - fock[row * n + row];
            let denom = if denom.abs() < shift {
                if denom.is_sign_negative() {
                    -shift
                } else {
                    shift
                }
            } else {
                denom
            };
            corrections[row * work_cols + out_col] = residuals[row * m + col] / denom;
        }

        // Remove the previous Ritz space in the S metric.  Since sc = S*Q, the
        // coefficient q_j^T S p is dot(sc[:, j], p).  This keeps the expensive
        // S*P product out of the scalar correction loop; all S-products for the
        // accepted correction block are computed later by one parallel GEMM-like
        // row-disjoint sweep.
        for q in 0..m {
            let mut coeff = 0.0;
            for row in 0..n {
                coeff += sc[row * m + q] * corrections[row * work_cols + out_col];
            }
            if coeff != 0.0 {
                for row in 0..n {
                    corrections[row * work_cols + out_col] -= coeff * basis[row * m + q];
                }
            }
        }

        // Cheap Euclidean modified Gram-Schmidt against already proposed
        // corrections.  Exact S-metric normalization and compaction are delayed
        // until S*P has been computed for the whole block.
        for prev in 0..accepted {
            let mut coeff = 0.0;
            let mut prev_norm = 0.0;
            for row in 0..n {
                let prev_value = corrections[row * work_cols + prev];
                coeff += prev_value * corrections[row * work_cols + out_col];
                prev_norm += prev_value * prev_value;
            }
            if prev_norm > min_norm2 {
                coeff /= prev_norm;
                if coeff != 0.0 {
                    for row in 0..n {
                        corrections[row * work_cols + out_col] -=
                            coeff * corrections[row * work_cols + prev];
                    }
                }
            }
        }

        let mut norm2 = 0.0;
        for row in 0..n {
            let value = corrections[row * work_cols + out_col];
            norm2 += value * value;
        }
        if !norm2.is_finite() || norm2 <= min_norm2 {
            for row in 0..n {
                corrections[row * work_cols + out_col] = 0.0;
            }
            continue;
        }
        accepted += 1;
    }

    if accepted > 0 && accepted < work_cols {
        compact_row_major_columns(corrections, n, work_cols, accepted);
    }
    accepted
}

fn normalize_corrections_s_metric(
    corrections: &mut [f64],
    correction_s: &mut [f64],
    n: usize,
    correction_count: usize,
    min_vector_norm: f64,
) -> usize {
    if correction_count == 0 {
        return 0;
    }

    let min_norm2 = min_vector_norm.abs().max(1.0e-30);
    let mut accepted = 0usize;
    let cols = correction_count;

    for col in 0..correction_count {
        if col != accepted {
            for row in 0..n {
                corrections[row * cols + accepted] = corrections[row * cols + col];
                correction_s[row * cols + accepted] = correction_s[row * cols + col];
            }
        }

        // S-metric modified Gram-Schmidt against the corrections already kept.
        for prev in 0..accepted {
            let mut coeff = 0.0;
            for row in 0..n {
                coeff += corrections[row * cols + accepted] * correction_s[row * cols + prev];
            }
            if coeff != 0.0 {
                for row in 0..n {
                    corrections[row * cols + accepted] -= coeff * corrections[row * cols + prev];
                    correction_s[row * cols + accepted] -= coeff * correction_s[row * cols + prev];
                }
            }
        }

        let mut norm2 = 0.0;
        for row in 0..n {
            norm2 += corrections[row * cols + accepted] * correction_s[row * cols + accepted];
        }
        if !norm2.is_finite() || norm2 <= min_norm2 {
            for row in 0..n {
                corrections[row * cols + accepted] = 0.0;
                correction_s[row * cols + accepted] = 0.0;
            }
            continue;
        }

        let scale = 1.0 / norm2.sqrt();
        for row in 0..n {
            corrections[row * cols + accepted] *= scale;
            correction_s[row * cols + accepted] *= scale;
        }
        accepted += 1;
    }

    if accepted > 0 && accepted < correction_count {
        compact_row_major_columns(corrections, n, correction_count, accepted);
        compact_row_major_columns(correction_s, n, correction_count, accepted);
    }

    accepted
}

fn compact_row_major_columns(values: &mut [f64], n: usize, old_cols: usize, new_cols: usize) {
    if new_cols >= old_cols {
        return;
    }
    for row in 1..n {
        let src = row * old_cols;
        let dst = row * new_cols;
        for col in 0..new_cols {
            values[dst + col] = values[src + col];
        }
    }
}

fn copy_row_major_columns(
    src: &[f64],
    n: usize,
    src_cols: usize,
    dst: &mut [f64],
    dst_cols: usize,
    dst_col_offset: usize,
    count: usize,
) {
    if count == 0 || src_cols == 0 || dst_cols == 0 {
        return;
    }
    for row in 0..n {
        let src_base = row * src_cols;
        let dst_base = row * dst_cols + dst_col_offset;
        dst[dst_base..dst_base + count].copy_from_slice(&src[src_base..src_base + count]);
    }
}

fn append_lobpcg_search_directions(
    prev_basis: &[f64],
    prev_s: &[f64],
    prev_dim: usize,
    basis: &[f64],
    sc: &[f64],
    n: usize,
    m: usize,
    tail_cols: usize,
    tail_count: &mut usize,
    min_vector_norm: f64,
    tail_basis: &mut [f64],
    tail_s: &mut [f64],
) -> usize {
    if prev_dim == 0 || *tail_count >= tail_cols {
        return 0;
    }
    if prev_basis.len() < n * prev_dim || prev_s.len() < n * prev_dim {
        return 0;
    }
    let min_norm2 = min_vector_norm.abs().max(1.0e-30);
    let start_count = *tail_count;

    for prev_col in 0..prev_dim {
        if *tail_count >= tail_cols {
            break;
        }
        let out_col = *tail_count;

        for row in 0..n {
            tail_basis[row * tail_cols + out_col] = prev_basis[row * prev_dim + prev_col];
            tail_s[row * tail_cols + out_col] = prev_s[row * prev_dim + prev_col];
        }

        // Project out the current Ritz space in the S metric. Since sc = S*Q,
        // both p and S*p can be updated without an additional S multiplication.
        for q in 0..m {
            let mut coeff = 0.0;
            for row in 0..n {
                coeff += basis[row * m + q] * tail_s[row * tail_cols + out_col];
            }
            if coeff != 0.0 {
                for row in 0..n {
                    tail_basis[row * tail_cols + out_col] -= coeff * basis[row * m + q];
                    tail_s[row * tail_cols + out_col] -= coeff * sc[row * m + q];
                }
            }
        }

        // Project out all current correction/search tail vectors.
        for prev in 0..out_col {
            let mut coeff = 0.0;
            for row in 0..n {
                coeff += tail_basis[row * tail_cols + prev] * tail_s[row * tail_cols + out_col];
            }
            if coeff != 0.0 {
                for row in 0..n {
                    tail_basis[row * tail_cols + out_col] -=
                        coeff * tail_basis[row * tail_cols + prev];
                    tail_s[row * tail_cols + out_col] -= coeff * tail_s[row * tail_cols + prev];
                }
            }
        }

        let mut norm2 = 0.0;
        for row in 0..n {
            norm2 += tail_basis[row * tail_cols + out_col] * tail_s[row * tail_cols + out_col];
        }
        if !norm2.is_finite() || norm2 <= min_norm2 {
            for row in 0..n {
                tail_basis[row * tail_cols + out_col] = 0.0;
                tail_s[row * tail_cols + out_col] = 0.0;
            }
            continue;
        }

        let scale = 1.0 / norm2.sqrt();
        for row in 0..n {
            tail_basis[row * tail_cols + out_col] *= scale;
            tail_s[row * tail_cols + out_col] *= scale;
        }
        *tail_count += 1;
    }

    *tail_count - start_count
}

fn project_augmented_from_tail_diagonal(
    projected_diag: &Array1<f64>,
    basis: &[f64],
    tail_basis: &[f64],
    tail_f: &[f64],
    n: usize,
    m: usize,
    tail_count: usize,
    threads: usize,
    h: &mut Array2<f64>,
) {
    let d = m + tail_count;
    h.fill(0.0);
    assert!(
        projected_diag.len() >= m,
        "projected diagonal is shorter than the active subspace"
    );
    for i in 0..m {
        h[[i, i]] = projected_diag[i];
    }
    if tail_count == 0 {
        return;
    }

    if threads <= 1 || n < 2 {
        let mut h_local = vec![0.0; d * d];
        project_augmented_tail_rows_into_local(
            basis,
            tail_basis,
            tail_f,
            0,
            n,
            m,
            tail_count,
            d,
            &mut h_local,
        );
        add_tail_projection_to_augmented(&h_local, m, tail_count, d, h);
    } else {
        let rows_per_thread = n.div_ceil(threads);
        let mut locals = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for tid in 0..threads {
                let row_start = tid * rows_per_thread;
                let row_end = (row_start + rows_per_thread).min(n);
                if row_start >= row_end {
                    continue;
                }
                handles.push(scope.spawn(move || {
                    let mut h_local = vec![0.0; d * d];
                    project_augmented_tail_rows_into_local(
                        basis,
                        tail_basis,
                        tail_f,
                        row_start,
                        row_end,
                        m,
                        tail_count,
                        d,
                        &mut h_local,
                    );
                    h_local
                }));
            }
            for handle in handles {
                locals.push(
                    handle
                        .join()
                        .expect("SCF LOBPCG projection worker panicked"),
                );
            }
        });
        for h_local in locals {
            add_tail_projection_to_augmented(&h_local, m, tail_count, d, h);
        }
    }

    for i in 0..m {
        for j in 0..tail_count {
            h[[m + j, i]] = h[[i, m + j]];
        }
    }
    for i in 0..tail_count {
        for j in 0..i {
            h[[m + i, m + j]] = h[[m + j, m + i]];
        }
    }
}

fn acceptance_metrics(
    reduced_vectors: &Array2<f64>,
    reduced_dim: usize,
    m: usize,
    eig: &Array1<f64>,
    input: &SubspaceAcceptanceInput,
) -> AcceptanceMetrics {
    if m == 0
        || reduced_dim < m
        || reduced_vectors.nrows() < reduced_dim
        || reduced_vectors.ncols() < m
        || eig.len() < m
        || input.previous_logical_occ.len() < m
    {
        return AcceptanceMetrics {
            occupation_delta: f64::INFINITY,
            reduced_density_delta: f64::INFINITY,
            frontier_occupation: f64::INFINITY,
        };
    }

    let mut eig_prefix = Array1::zeros(m);
    let mut occ_alpha = Array1::zeros(m);
    let mut occ_beta = Array1::zeros(m);
    let mut logical_occ = vec![0.0; m];

    for i in 0..m {
        eig_prefix[i] = eig[i];
    }
    get_fermi_filling_into(
        input.target_alpha,
        input.temperature,
        &eig_prefix,
        &mut occ_alpha,
    );
    for i in 0..m {
        logical_occ[i] = occ_alpha[i];
    }
    if let Some(beta) = input.target_beta {
        get_fermi_filling_into(beta, input.temperature, &eig_prefix, &mut occ_beta);
        for i in 0..m {
            logical_occ[i] += occ_beta[i];
        }
    }

    let mut occupation_delta = 0.0f64;
    for i in 0..m {
        occupation_delta =
            occupation_delta.max((logical_occ[i] - input.previous_logical_occ[i]).abs());
    }
    let frontier_occupation = logical_occ[m - 1].abs();
    let reduced_density_delta = reduced_density_delta_from_ritz(
        reduced_vectors,
        reduced_dim,
        m,
        &logical_occ[..m],
        &input.previous_logical_occ[..m],
    );
    AcceptanceMetrics {
        occupation_delta,
        reduced_density_delta,
        frontier_occupation,
    }
}

fn reduced_density_delta_from_ritz(
    u: &Array2<f64>,
    d: usize,
    m: usize,
    occ: &[f64],
    previous_occ: &[f64],
) -> f64 {
    if d == 0 || m == 0 || occ.len() < m || previous_occ.len() < m {
        return f64::INFINITY;
    }
    let mut max_delta = 0.0f64;
    for a in 0..d {
        for b in 0..d {
            let mut value = 0.0;
            for col in 0..m {
                value += occ[col] * u[[a, col]] * u[[b, col]];
            }
            let reference = if a == b && a < m {
                previous_occ[a]
            } else {
                0.0
            };
            max_delta = max_delta.max((value - reference).abs());
        }
    }
    max_delta
}

fn project_augmented_tail_rows_into_local(
    basis: &[f64],
    tail_basis: &[f64],
    tail_f: &[f64],
    row_start: usize,
    row_end: usize,
    m: usize,
    tail_count: usize,
    d: usize,
    h_local: &mut [f64],
) {
    for row in row_start..row_end {
        let q = &basis[row * m..row * m + m];
        let p = &tail_basis[row * tail_count..row * tail_count + tail_count];
        let fp = &tail_f[row * tail_count..row * tail_count + tail_count];

        for i in 0..m {
            let qi = q[i];
            if qi != 0.0 {
                let base = i * d + m;
                for j in 0..tail_count {
                    h_local[base + j] += qi * fp[j];
                }
            }
        }

        for i in 0..tail_count {
            let pi = p[i];
            if pi != 0.0 {
                let base = (m + i) * d + m;
                for j in i..tail_count {
                    h_local[base + j] += pi * fp[j];
                }
            }
        }
    }
}

fn add_tail_projection_to_augmented(
    h_local: &[f64],
    m: usize,
    tail_count: usize,
    d: usize,
    h: &mut Array2<f64>,
) {
    for i in 0..m {
        for j in 0..tail_count {
            h[[i, m + j]] += h_local[i * d + m + j];
        }
    }
    for i in 0..tail_count {
        for j in i..tail_count {
            h[[m + i, m + j]] += h_local[(m + i) * d + m + j];
        }
    }
}

fn residual_backtransform_split_store_products(
    basis: &[f64],
    fc: &[f64],
    sc: &[f64],
    tail_basis: &[f64],
    tail_f: &[f64],
    tail_s: &[f64],
    u: &Array2<f64>,
    eig: &Array1<f64>,
    n: usize,
    m: usize,
    tail_count: usize,
    threads: usize,
    z: &mut [f64],
    residuals: &mut [f64],
    residual_norms: &mut [f64],
    fz_out: &mut [f64],
    sz_out: &mut [f64],
) -> f64 {
    z.fill(0.0);
    residuals.fill(0.0);
    residual_norms.fill(0.0);
    fz_out.fill(0.0);
    sz_out.fill(0.0);
    if residual_norms.len() < m
        || residuals.len() < n * m
        || fz_out.len() < n * m
        || sz_out.len() < n * m
    {
        return f64::INFINITY;
    }
    let d = m + tail_count;
    if threads <= 1 || n < 2 {
        return residual_split_store_product_rows(
            basis,
            fc,
            sc,
            tail_basis,
            tail_f,
            tail_s,
            u,
            eig,
            0,
            n,
            m,
            tail_count,
            d,
            z,
            residuals,
            &mut residual_norms[..m],
            fz_out,
            sz_out,
        );
    }

    let rows_per_thread = n.div_ceil(threads);
    let mut local_norms = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_idx, (((z_chunk, r_chunk), fz_chunk), sz_chunk)) in z
            .chunks_mut(rows_per_thread * m)
            .zip(residuals.chunks_mut(rows_per_thread * m))
            .zip(fz_out.chunks_mut(rows_per_thread * m))
            .zip(sz_out.chunks_mut(rows_per_thread * m))
            .enumerate()
        {
            let row_start = chunk_idx * rows_per_thread;
            let row_end = (row_start + z_chunk.len() / m).min(n);
            if row_start >= row_end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut norms = vec![0.0; m];
                residual_split_store_product_rows(
                    basis, fc, sc, tail_basis, tail_f, tail_s, u, eig, row_start, row_end, m,
                    tail_count, d, z_chunk, r_chunk, &mut norms, fz_chunk, sz_chunk,
                );
                norms
            }));
        }
        for handle in handles {
            local_norms.push(
                handle
                    .join()
                    .expect("SCF LOBPCG residual-store worker panicked"),
            );
        }
    });

    for norms in local_norms {
        for col in 0..m {
            residual_norms[col] = residual_norms[col].max(norms[col]);
        }
    }
    residual_norms[..m].iter().copied().fold(0.0, f64::max)
}

fn residual_split_store_product_rows(
    basis: &[f64],
    fc: &[f64],
    sc: &[f64],
    tail_basis: &[f64],
    tail_f: &[f64],
    tail_s: &[f64],
    u: &Array2<f64>,
    eig: &Array1<f64>,
    row_start: usize,
    row_end: usize,
    m: usize,
    tail_count: usize,
    _d: usize,
    z_chunk: &mut [f64],
    residual_chunk: &mut [f64],
    residual_norms: &mut [f64],
    fz_chunk: &mut [f64],
    sz_chunk: &mut [f64],
) -> f64 {
    for row in row_start..row_end {
        let local = row - row_start;
        let z_row = &mut z_chunk[local * m..local * m + m];
        let r_row = &mut residual_chunk[local * m..local * m + m];
        let fz_row = &mut fz_chunk[local * m..local * m + m];
        let sz_row = &mut sz_chunk[local * m..local * m + m];
        let q = &basis[row * m..row * m + m];
        let fq = &fc[row * m..row * m + m];
        let sq = &sc[row * m..row * m + m];
        let p = &tail_basis[row * tail_count..row * tail_count + tail_count];
        let fp = &tail_f[row * tail_count..row * tail_count + tail_count];
        let sp = &tail_s[row * tail_count..row * tail_count + tail_count];

        for col in 0..m {
            let lambda = eig[col];
            let mut z_value = 0.0;
            let mut fz = 0.0;
            let mut sz = 0.0;

            for j in 0..m {
                let coeff = u[[j, col]];
                z_value += q[j] * coeff;
                fz += fq[j] * coeff;
                sz += sq[j] * coeff;
            }
            for j in 0..tail_count {
                let coeff = u[[m + j, col]];
                z_value += p[j] * coeff;
                fz += fp[j] * coeff;
                sz += sp[j] * coeff;
            }

            z_row[col] = z_value;
            fz_row[col] = fz;
            sz_row[col] = sz;
            let residual = fz - lambda * sz;
            r_row[col] = residual;
            let abs_residual = residual.abs();
            residual_norms[col] = residual_norms[col].max(abs_residual);
        }
    }
    residual_norms.iter().copied().fold(0.0, f64::max)
}

fn update_lobpcg_search_from_tail(
    tail_basis: &[f64],
    tail_s: &[f64],
    u: &Array2<f64>,
    selected: &[usize],
    n: usize,
    m: usize,
    tail_count: usize,
    max_store: usize,
    out: &mut Vec<f64>,
    out_s: &mut Vec<f64>,
) -> usize {
    if tail_count == 0 || max_store == 0 {
        out.clear();
        out_s.clear();
        return 0;
    }
    let store = selected
        .len()
        .min(max_store)
        .min(m)
        .max(1)
        .min(tail_count.max(1));
    out.resize(n * store, 0.0);
    out_s.resize(n * store, 0.0);
    out[..n * store].fill(0.0);
    out_s[..n * store].fill(0.0);

    for keep_col in 0..store {
        let eig_col = selected
            .get(keep_col)
            .copied()
            .unwrap_or(keep_col)
            .min(m - 1);
        for row in 0..n {
            let mut value = 0.0;
            let mut s_value = 0.0;
            for tail_col in 0..tail_count {
                let coeff = u[[m + tail_col, eig_col]];
                value += tail_basis[row * tail_count + tail_col] * coeff;
                s_value += tail_s[row * tail_count + tail_col] * coeff;
            }
            out[row * store + keep_col] = value;
            out_s[row * store + keep_col] = s_value;
        }
    }
    store
}

fn matmul_left_row_major(
    left: &[f64],
    right: &[f64],
    n: usize,
    m: usize,
    threads: usize,
    out: &mut [f64],
) {
    out.fill(0.0);
    if threads <= 1 || n < 2 {
        matmul_left_rows(left, right, n, m, 0, n, out);
        return;
    }
    let rows_per_thread = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_thread * m).enumerate() {
            let row_start = chunk_idx * rows_per_thread;
            let row_end = (row_start + out_chunk.len() / m).min(n);
            if row_start >= row_end {
                continue;
            }
            scope.spawn(move || {
                matmul_left_rows(left, right, n, m, row_start, row_end, out_chunk);
            });
        }
    });
}

fn matmul_left_rows(
    left: &[f64],
    right: &[f64],
    n: usize,
    m: usize,
    row_start: usize,
    row_end: usize,
    out_chunk: &mut [f64],
) {
    for row in row_start..row_end {
        let local = row - row_start;
        let out_row = &mut out_chunk[local * m..local * m + m];
        for k in 0..n {
            let a = left[row * n + k];
            let b = &right[k * m..k * m + m];
            for col in 0..m {
                out_row[col] += a * b[col];
            }
        }
    }
}

#[cfg(test)]
fn project_augmented_pair(
    basis: &[f64],
    fb: &[f64],
    sb: &[f64],
    n: usize,
    d: usize,
    threads: usize,
    h: &mut Array2<f64>,
    s: &mut Array2<f64>,
) {
    h.fill(0.0);
    s.fill(0.0);
    if threads <= 1 || n < 2 {
        let mut h_local = vec![0.0; d * d];
        let mut s_local = vec![0.0; d * d];
        project_augmented_rows_into_local(basis, fb, sb, 0, n, d, &mut h_local, &mut s_local);
        copy_local_to_projected(&h_local, h, d);
        copy_local_to_projected(&s_local, s, d);
        return;
    }

    let rows_per_thread = n.div_ceil(threads);
    let mut locals = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let row_start = tid * rows_per_thread;
            let row_end = (row_start + rows_per_thread).min(n);
            if row_start >= row_end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut h_local = vec![0.0; d * d];
                let mut s_local = vec![0.0; d * d];
                project_augmented_rows_into_local(
                    basis,
                    fb,
                    sb,
                    row_start,
                    row_end,
                    d,
                    &mut h_local,
                    &mut s_local,
                );
                (h_local, s_local)
            }));
        }
        for handle in handles {
            locals.push(
                handle
                    .join()
                    .expect("SCF Davidson projection worker panicked"),
            );
        }
    });

    for (h_local, s_local) in locals {
        for row in 0..d {
            for col in 0..d {
                h[[row, col]] += h_local[row * d + col];
                s[[row, col]] += s_local[row * d + col];
            }
        }
    }
}

#[cfg(test)]
fn project_augmented_rows_into_local(
    basis: &[f64],
    fb: &[f64],
    sb: &[f64],
    row_start: usize,
    row_end: usize,
    d: usize,
    h_local: &mut [f64],
    s_local: &mut [f64],
) {
    for row in row_start..row_end {
        let b = &basis[row * d..row * d + d];
        let f = &fb[row * d..row * d + d];
        let s = &sb[row * d..row * d + d];
        for a in 0..d {
            let ba = b[a];
            if ba == 0.0 {
                continue;
            }
            let h_row = &mut h_local[a * d..a * d + d];
            let s_row = &mut s_local[a * d..a * d + d];
            for col in 0..d {
                h_row[col] += ba * f[col];
                s_row[col] += ba * s[col];
            }
        }
    }
}

fn residual_and_backtransform(
    basis: &[f64],
    fc: &[f64],
    sc: &[f64],
    u: &Array2<f64>,
    eig: &Array1<f64>,
    n: usize,
    m: usize,
    threads: usize,
    z: &mut [f64],
) -> f64 {
    z.fill(0.0);
    if threads <= 1 || n < 2 {
        return residual_and_backtransform_rows(basis, fc, sc, u, eig, 0, n, m, z);
    }

    let rows_per_thread = n.div_ceil(threads);
    let mut maxima = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_idx, z_chunk) in z.chunks_mut(rows_per_thread * m).enumerate() {
            let row_start = chunk_idx * rows_per_thread;
            let row_end = (row_start + z_chunk.len() / m).min(n);
            if row_start >= row_end {
                continue;
            }
            handles.push(scope.spawn(move || {
                residual_and_backtransform_rows(
                    basis, fc, sc, u, eig, row_start, row_end, m, z_chunk,
                )
            }));
        }
        for handle in handles {
            maxima.push(
                handle
                    .join()
                    .expect("SCF subspace residual worker panicked"),
            );
        }
    });
    maxima.into_iter().fold(0.0, f64::max)
}

fn residual_and_backtransform_rows(
    basis: &[f64],
    fc: &[f64],
    sc: &[f64],
    u: &Array2<f64>,
    eig: &Array1<f64>,
    row_start: usize,
    row_end: usize,
    m: usize,
    z_chunk: &mut [f64],
) -> f64 {
    let mut max_residual = 0.0f64;
    for row in row_start..row_end {
        let local = row - row_start;
        let z_row = &mut z_chunk[local * m..local * m + m];
        let basis_row = &basis[row * m..row * m + m];
        let fc_row = &fc[row * m..row * m + m];
        let sc_row = &sc[row * m..row * m + m];
        for col in 0..m {
            let lambda = eig[col];
            let mut z_value = 0.0;
            let mut fz = 0.0;
            let mut sz = 0.0;
            for k in 0..m {
                let ukc = u[[k, col]];
                z_value += basis_row[k] * ukc;
                fz += fc_row[k] * ukc;
                sz += sc_row[k] * ukc;
            }
            z_row[col] = z_value;
            let residual = (fz - lambda * sz).abs();
            if residual > max_residual {
                max_residual = residual;
            }
        }
    }
    max_residual
}

fn residual_backtransform_and_store(
    basis: &[f64],
    fc: &[f64],
    sc: &[f64],
    u: &Array2<f64>,
    eig: &Array1<f64>,
    n: usize,
    m: usize,
    threads: usize,
    z: &mut [f64],
    residuals: &mut [f64],
    residual_norms: &mut [f64],
) -> f64 {
    z.fill(0.0);
    residuals.fill(0.0);
    residual_norms.fill(0.0);
    if threads <= 1 || n < 2 {
        return residual_backtransform_store_rows(
            basis,
            fc,
            sc,
            u,
            eig,
            0,
            n,
            m,
            z,
            residuals,
            residual_norms,
        );
    }

    let rows_per_thread = n.div_ceil(threads);
    let mut local_norms = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_idx, (z_chunk, r_chunk)) in z
            .chunks_mut(rows_per_thread * m)
            .zip(residuals.chunks_mut(rows_per_thread * m))
            .enumerate()
        {
            let row_start = chunk_idx * rows_per_thread;
            let row_end = (row_start + z_chunk.len() / m).min(n);
            if row_start >= row_end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut norms = vec![0.0; m];
                residual_backtransform_store_rows(
                    basis, fc, sc, u, eig, row_start, row_end, m, z_chunk, r_chunk, &mut norms,
                );
                norms
            }));
        }
        for handle in handles {
            local_norms.push(
                handle
                    .join()
                    .expect("SCF subspace residual-store worker panicked"),
            );
        }
    });

    for norms in local_norms {
        for col in 0..m {
            residual_norms[col] = residual_norms[col].max(norms[col]);
        }
    }
    residual_norms.iter().copied().fold(0.0, f64::max)
}

fn residual_backtransform_store_rows(
    basis: &[f64],
    fc: &[f64],
    sc: &[f64],
    u: &Array2<f64>,
    eig: &Array1<f64>,
    row_start: usize,
    row_end: usize,
    m: usize,
    z_chunk: &mut [f64],
    residual_chunk: &mut [f64],
    residual_norms: &mut [f64],
) -> f64 {
    let mut max_residual = 0.0f64;
    for row in row_start..row_end {
        let local = row - row_start;
        let z_row = &mut z_chunk[local * m..local * m + m];
        let r_row = &mut residual_chunk[local * m..local * m + m];
        let basis_row = &basis[row * m..row * m + m];
        let fc_row = &fc[row * m..row * m + m];
        let sc_row = &sc[row * m..row * m + m];
        for col in 0..m {
            let lambda = eig[col];
            let mut z_value = 0.0;
            let mut fz = 0.0;
            let mut sz = 0.0;
            for k in 0..m {
                let ukc = u[[k, col]];
                z_value += basis_row[k] * ukc;
                fz += fc_row[k] * ukc;
                sz += sc_row[k] * ukc;
            }
            z_row[col] = z_value;
            let residual = fz - lambda * sz;
            r_row[col] = residual;
            let abs_residual = residual.abs();
            residual_norms[col] = residual_norms[col].max(abs_residual);
            max_residual = max_residual.max(abs_residual);
        }
    }
    max_residual
}

fn write_subspace_solution(
    fock_and_coeff: &mut Array2<f64>,
    eigenvalues_out: &mut Array1<f64>,
    z: &[f64],
    eig: &Array1<f64>,
    n: usize,
    m: usize,
) {
    fock_and_coeff.fill(0.0);
    for row in 0..n {
        for col in 0..m {
            fock_and_coeff[[row, col]] = z[row * m + col];
        }
    }
    let tail_base = eig.get(m.saturating_sub(1)).copied().unwrap_or(0.0).abs() + 1.0e6;
    for col in 0..eigenvalues_out.len().min(n) {
        eigenvalues_out[col] = if col < m {
            eig[col]
        } else {
            tail_base + col as f64
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    // Test-only baseline: one dense fused pass, with the original sum order.
    fn dense_metric_reference(
        f: &[f64], s: &[f64], c: &[f64], n: usize, m: usize,
        fc: &mut [f64], sc: &mut [f64],
    ) {
        for row in 0..n {
            let fc_row = &mut fc[row * m..(row + 1) * m];
            let sc_row = &mut sc[row * m..(row + 1) * m];
            for k in 0..n {
                let f = f[row * n + k];
                let s = s[row * n + k];
                let c = &c[k * m..(k + 1) * m];
                for col in 0..m {
                    fc_row[col] += f * c[col];
                    sc_row[col] += s * c[col];
                }
            }
        }
    }

    #[test]
    fn subspace_metric_runs_match_dense_order_for_all_support_shapes() {
        for (n, m) in [(7_usize, 1_usize), (33, 4), (33, 17), (129, 43)] {
            let f = (0..n * n)
                .map(|i| ((i * 17 + 3) % 101) as f64 / 53.0 - 0.7)
                .collect::<Vec<_>>();
            let c = (0..n * m)
                .map(|i| ((i * 13 + 11) % 71) as f64 / 37.0 - 0.9)
                .collect::<Vec<_>>();
            for support in 0..4 {
                let s = (0..n * n).map(|i| {
                    let present = match support {
                        0 => false,
                        1 => true,
                        2 => (i / n).abs_diff(i % n) <= 2,
                        _ => ((i / n) ^ (i % n)).count_ones() % 2 == 0,
                    };
                    if present { 0.01 + (i % 7) as f64 / 11.0 }
                    else if i % 2 == 0 { -0.0 } else { 0.0 }
                }).collect::<Vec<_>>();
                let runs = OverlapRuns::new(&s, n);
                let mut expected_f = vec![0.0; n * m];
                let mut expected_s = vec![0.0; n * m];
                dense_metric_reference(&f, &s, &c, n, m, &mut expected_f, &mut expected_s);
                for threads in [1, 3] {
                    let mut actual_f = vec![0.0; n * m];
                    let mut actual_s = vec![0.0; n * m];
                    matmul_two_left_row_major(
                        &f, &s, &c, n, m, threads, &runs, &mut actual_f, &mut actual_s,
                    );
                    assert_eq!(actual_f, expected_f, "F*C n={n} support={support} threads={threads}");
                    assert_eq!(actual_s, expected_s, "S*C n={n} support={support} threads={threads}");
                }
            }
        }
    }

    #[test]
    fn subspace_dimension_keeps_existing_opt_in_policy() {
        let config = ScfSubspaceConfig {
            enabled: true, min_iter: 0, full_period: 0,
            ..ScfSubspaceConfig::default()
        };
        let mut solver = ScfSubspaceSolver::maybe_new(8, ScfEigensolver::Sygvd, config)
            .unwrap().unwrap();
        solver.basis_dim_by_spin = vec![8];
        solver.valid_by_spin = vec![true];
        assert!(solver.should_try(2, 0, Some(0.0)));
        solver.basis_dim_by_spin[0] = 4;
        assert!(solver.should_try(2, 0, Some(0.0)));
        assert_eq!(solver.stats.forced_full, 0);
        assert!(ScfSubspaceSolver::maybe_new(
            8, ScfEigensolver::Sygvd, ScfSubspaceConfig::default(),
        ).unwrap().is_none());
    }

    #[test]
    #[ignore = "bounded paired CPU projection timing; run explicitly"]
    fn subspace_metric_work_reduction_benchmark() {
        use std::hint::black_box;
        for (n, m, support) in [
            (128_usize, 4_usize, "fragmented"), (128, 8, "fragmented"),
            (128, 16, "fragmented"), (256, 96, "band"), (512, 192, "band"),
            (128, 4, "dense"), (256, 96, "dense"),
        ] {
            let f = (0..n*n).map(|i| ((i*17+3)%101) as f64/53.0-0.7).collect::<Vec<_>>();
            let s = (0..n*n).map(|i| {
                // Exactly 50% support, with short alternating runs, tests the
                // smallest subspaces without a density or dimension threshold.
                let retained = if support == "dense" {
                    true
                } else if support == "fragmented" {
                    ((i/n) ^ (i%n)).count_ones() % 2 == 0
                } else {
                    (i/n).abs_diff(i%n) <= n/8
                };
                if retained { 0.01 + (i % 7) as f64 / 11.0 } else { 0.0 }
            }).collect::<Vec<_>>();
            let c = (0..n*m).map(|i| ((i*13+11)%71) as f64/37.0-0.9).collect::<Vec<_>>();
            let nnz = s.iter().filter(|&&v| v != 0.0).count();
            let runs = OverlapRuns::new(&s, n);
            let mut fc = vec![0.0; n*m];
            let mut sc = vec![0.0; n*m];
            let mut dense = Vec::new();
            let mut sparse = Vec::new();
            let repetitions = if n == 128 { 64 } else { 1 };
            for round in 0..9 {
                for sparse_first in [round % 2 == 0, round % 2 != 0] {
                    let started = Instant::now();
                    for _ in 0..repetitions {
                        fc.fill(0.0);
                        sc.fill(0.0);
                        if sparse_first {
                            matmul_two_left_row_major(&f,&s,&c,n,m,1,&runs,&mut fc,&mut sc);
                        } else {
                            dense_metric_reference(&f,&s,&c,n,m,&mut fc,&mut sc);
                        }
                        black_box((&fc, &sc));
                    }
                    let elapsed = started.elapsed().as_secs_f64() / repetitions as f64;
                    if round > 0 {
                        if sparse_first { sparse.push(elapsed); }
                        else { dense.push(elapsed); }
                    }
                }
            }
            dense.sort_by(f64::total_cmp);
            sparse.sort_by(f64::total_cmp);
            println!("SUBSPACE_METRIC_WORK n={n} m={m} support={support} nnz={nnz} dense_flops={} sparse_flops={} dense_median_s={:.9} sparse_median_s={:.9}",
                4*n*n*m,2*(n*n+nnz)*m,dense[dense.len()/2],sparse[sparse.len()/2]);
        }
    }

    #[test]
    fn projected_subspace_exact_when_basis_is_full_identity() {
        let n = 3usize;
        let f = array![[1.0, 0.2, -0.1], [0.2, 2.0, 0.3], [-0.1, 0.3, 3.0]];
        let s = Array2::<f64>::eye(n);
        let coeff = Array2::<f64>::eye(n);
        let mut wfn = ElectronicState::default();
        wfn.nspin = 1;
        wfn.nel = vec![1.0, 1.0];
        wfn.coeff = vec![coeff.clone()];
        wfn.emo = vec![Array1::zeros(n)];
        wfn.focc = vec![Array1::zeros(n), Array1::zeros(n)];

        let mut config = ScfSubspaceConfig {
            enabled: true,
            ..ScfSubspaceConfig::default()
        };
        let mut solver = ScfSubspaceSolver::maybe_new(n, ScfEigensolver::Sygvd, config.clone())
            .unwrap()
            .unwrap_or_else(|| {
                config.enabled = true;
                ScfSubspaceSolver {
                    n,
                    algorithm: ScfEigensolver::Sygvd,
                    config,
                    basis_by_spin: Vec::new(),
                    basis_dim_by_spin: Vec::new(),
                    valid_by_spin: Vec::new(),
                    search_by_spin: Vec::new(),
                    search_s_by_spin: Vec::new(),
                    search_dim_by_spin: Vec::new(),
                    fc: Vec::new(),
                    sc: Vec::new(),
                    z: Vec::new(),
                    residuals: Vec::new(),
                    residual_norms: Vec::new(),
                    corrections: Vec::new(),
                    correction_f: Vec::new(),
                    correction_s: Vec::new(),
                    selected: Vec::new(),
                    tail_basis: Vec::new(),
                    tail_s: Vec::new(),
                    cycle_basis: Vec::new(),
                    cycle_f: Vec::new(),
                    cycle_s: Vec::new(),
                    next_f: Vec::new(),
                    next_s: Vec::new(),
                    fock_full: Vec::new(),
                    overlap_full: Vec::new(),
                    overlap_full_valid: false,
                    overlap_runs: OverlapRuns::default(),
                    projected: Array2::zeros((0, 0)),
                    aug_h: Array2::zeros((0, 0)),
                    aug_s: Array2::zeros((0, 0)),
                    aug_vecs: Array2::zeros((0, 0)),
                    identity: Array2::zeros((0, 0)),
                    eig: Array1::zeros(0),
                    aug_eig: Array1::zeros(0),
                    small_solver: None,
                    small_solver_dim: 0,
                    aug_solver: None,
                    aug_solver_dim: 0,
                    stats: ScfSubspaceStats::default(),
                }
            });
        solver.config.max_residual = 1.0e-10;
        solver.basis_by_spin = vec![vec![0.0; n * n]];
        solver.basis_dim_by_spin = vec![n];
        solver.valid_by_spin = vec![true];
        pack_coeff_prefix_row_major(&coeff, n, n, &mut solver.basis_by_spin[0]);

        let mut fock = f.clone();
        let mut eig = Array1::zeros(n);
        let accepted = solver
            .try_solve_for_spin(1, 0, &mut fock, &s, &mut eig, None)
            .unwrap();
        assert_eq!(accepted, Some(n));
        for col in 0..n {
            assert!(eig[col].is_finite());
        }
    }

    #[test]
    fn projection_kernel_matches_reference() {
        let n = 3usize;
        let m = 2usize;
        let f = array![[1.0, 0.2, -0.1], [0.2, 2.0, 0.3], [-0.1, 0.3, 3.0]];
        let s = Array2::<f64>::eye(n);
        let c = array![[1.0, 0.0], [0.0, 1.0], [0.2, -0.1]];
        let mut basis = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                basis[i * m + j] = c[[i, j]];
            }
        }
        let mut f_full = vec![0.0; n * n];
        let mut s_full = vec![0.0; n * n];
        pack_symmetric_upper_row_major(&f, n, &mut f_full).unwrap();
        pack_symmetric_upper_row_major(&s, n, &mut s_full).unwrap();
        let mut fc = vec![0.0; n * m];
        let mut sc = vec![0.0; n * m];
        let mut projected = Array2::zeros((m, m));
        project_fock_and_overlap(
            &f_full,
            &s_full,
            &basis,
            n,
            m,
            1,
            &OverlapRuns::new(&s_full, n),
            &mut fc,
            &mut sc,
            &mut projected,
        )
        .unwrap();
        let fc_ref = f.dot(&c);
        let k_ref = c.t().dot(&fc_ref);
        for i in 0..m {
            for j in 0..m {
                assert!((projected[[i, j]] - k_ref[[i, j]]).abs() < 1.0e-12);
            }
        }
    }
    #[test]
    fn davidson_correction_is_s_orthogonal_and_normalized() {
        let n = 3usize;
        let m = 1usize;
        let f = Array2::<f64>::from_diag(&array![1.0, 2.0, 4.0]);
        let s = Array2::<f64>::eye(n);
        let basis = vec![1.0, 0.0, 0.0];
        let sc = basis.clone();
        let residuals = vec![0.0, 0.25, -0.5];
        let eig = array![1.1];
        let selected = vec![0usize];
        let mut f_full = vec![0.0; n * n];
        let mut s_full = vec![0.0; n * n];
        pack_symmetric_upper_row_major(&f, n, &mut f_full).unwrap();
        pack_symmetric_upper_row_major(&s, n, &mut s_full).unwrap();
        let mut corrections = vec![0.0; n * selected.len()];
        let mut correction_s = vec![0.0; n * selected.len()];

        let mut accepted = build_davidson_corrections(
            &f_full,
            &s_full,
            &basis,
            &sc,
            &residuals,
            &eig,
            &selected,
            n,
            m,
            1.0e-3,
            1.0e-12,
            &mut corrections,
        );
        assert_eq!(accepted, 1);

        matmul_left_row_major(
            &s_full,
            &corrections[..n * accepted],
            n,
            accepted,
            1,
            &mut correction_s,
        );
        accepted = normalize_corrections_s_metric(
            &mut corrections,
            &mut correction_s,
            n,
            accepted,
            1.0e-12,
        );

        assert_eq!(accepted, 1);
        let q_sp = corrections[0];
        assert!(q_sp.abs() < 1.0e-12);
        let norm = corrections
            .iter()
            .zip(correction_s.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>();
        assert!((norm - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn augmented_projection_matches_direct_matrix_products() {
        let n = 3usize;
        let d = 2usize;
        let basis = vec![1.0, 0.0, 0.0, 1.0, 0.2, -0.1];
        let f = array![[1.0, 0.2, -0.1], [0.2, 2.0, 0.3], [-0.1, 0.3, 3.0]];
        let s = Array2::<f64>::eye(n);
        let b = Array2::from_shape_vec((n, d), basis.clone()).unwrap();
        let fb_ref = f.dot(&b);
        let sb_ref = s.dot(&b);
        let h_ref = b.t().dot(&fb_ref);
        let g_ref = b.t().dot(&sb_ref);
        let mut f_full = vec![0.0; n * n];
        let mut s_full = vec![0.0; n * n];
        pack_symmetric_upper_row_major(&f, n, &mut f_full).unwrap();
        pack_symmetric_upper_row_major(&s, n, &mut s_full).unwrap();
        let mut fb = vec![0.0; n * d];
        let mut sb = vec![0.0; n * d];
        matmul_two_left_row_major(
            &f_full, &s_full, &basis, n, d, 1, &OverlapRuns::new(&s_full, n), &mut fb, &mut sb,
        );

        let mut h = Array2::zeros((d, d));
        let mut g = Array2::zeros((d, d));
        project_augmented_pair(&basis, &fb, &sb, n, d, 1, &mut h, &mut g);

        for i in 0..d {
            for j in 0..d {
                assert!((h[[i, j]] - h_ref[[i, j]]).abs() < 1.0e-12);
                assert!((g[[i, j]] - g_ref[[i, j]]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn lobpcg_append_reorthogonalizes_previous_search_direction() {
        let n = 3usize;
        let m = 1usize;
        let tail_cols = 2usize;
        let basis = vec![1.0, 0.0, 0.0];
        let sc = basis.clone();
        let prev_basis = vec![0.5, 0.3, 2.0];
        let prev_s = prev_basis.clone();
        let mut tail_basis = vec![0.0; n * tail_cols];
        let mut tail_s = vec![0.0; n * tail_cols];

        // Existing current correction is e₂, stored with row-major tail stride 2.
        tail_basis[tail_cols] = 1.0;
        tail_s[tail_cols] = 1.0;
        let mut tail_count = 1usize;

        let added = append_lobpcg_search_directions(
            &prev_basis,
            &prev_s,
            1,
            &basis,
            &sc,
            n,
            m,
            tail_cols,
            &mut tail_count,
            1.0e-12,
            &mut tail_basis,
            &mut tail_s,
        );

        assert_eq!(added, 1);
        assert_eq!(tail_count, 2);
        let q_dot = (0..n)
            .map(|row| basis[row * m] * tail_s[row * tail_cols + 1])
            .sum::<f64>();
        let p0_dot = (0..n)
            .map(|row| tail_basis[row * tail_cols] * tail_s[row * tail_cols + 1])
            .sum::<f64>();
        let norm = (0..n)
            .map(|row| tail_basis[row * tail_cols + 1] * tail_s[row * tail_cols + 1])
            .sum::<f64>();
        assert!(q_dot.abs() < 1.0e-12);
        assert!(p0_dot.abs() < 1.0e-12);
        assert!((norm - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn split_augmented_projection_matches_direct_matrix_product() {
        let n = 3usize;
        let m = 1usize;
        let tail_count = 2usize;
        let f = array![[2.0, 0.1, -0.2], [0.1, 3.0, 0.4], [-0.2, 0.4, 5.0]];
        let basis = vec![1.0, 0.0, 0.0];
        let tail = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let b = Array2::from_shape_vec(
            (n, m + tail_count),
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let h_ref = b.t().dot(&f.dot(&b));

        let mut f_full = vec![0.0; n * n];
        pack_symmetric_upper_row_major(&f, n, &mut f_full).unwrap();
        let mut fc = vec![0.0; n * m];
        let mut tail_f = vec![0.0; n * tail_count];
        matmul_left_row_major(&f_full, &basis, n, m, 1, &mut fc);
        matmul_left_row_major(&f_full, &tail, n, tail_count, 1, &mut tail_f);
        let projected_diag = array![basis[0] * fc[0]];

        let mut h = Array2::zeros((m + tail_count, m + tail_count));
        project_augmented_from_tail_diagonal(
            &projected_diag,
            &basis,
            &tail,
            &tail_f,
            n,
            m,
            tail_count,
            1,
            &mut h,
        );

        for i in 0..m + tail_count {
            for j in 0..m + tail_count {
                assert!((h[[i, j]] - h_ref[[i, j]]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn split_residual_backtransform_matches_direct_residual() {
        let n = 3usize;
        let m = 1usize;
        let tail_count = 1usize;
        let basis = vec![1.0, 0.0, 0.0];
        let tail = vec![0.0, 1.0, 0.0];
        let fc = vec![2.0, 0.1, -0.2];
        let sc = basis.clone();
        let tail_f = vec![0.1, 3.0, 0.4];
        let tail_s = tail.clone();
        let u = array![[0.8], [0.6]];
        let eig = array![2.5];
        let mut z = vec![0.0; n * m];
        let mut residuals = vec![0.0; n * m];
        let mut norms = vec![0.0; m];
        let mut fz = vec![0.0; n * m];
        let mut sz = vec![0.0; n * m];

        let residual = residual_backtransform_split_store_products(
            &basis,
            &fc,
            &sc,
            &tail,
            &tail_f,
            &tail_s,
            &u,
            &eig,
            n,
            m,
            tail_count,
            1,
            &mut z,
            &mut residuals,
            &mut norms,
            &mut fz,
            &mut sz,
        );

        for row in 0..n {
            let z_ref = basis[row] * 0.8f64 + tail[row] * 0.6f64;
            let fz_ref = fc[row] * 0.8f64 + tail_f[row] * 0.6f64;
            let sz_ref = sc[row] * 0.8f64 + tail_s[row] * 0.6f64;
            assert!((z[row] - z_ref).abs() < 1.0e-12);
            assert!((fz_ref - eig[0] * sz_ref).abs() <= residual + 1.0e-12);
        }
    }
}
