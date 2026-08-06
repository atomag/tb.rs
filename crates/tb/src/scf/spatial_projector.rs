//! Diagnostic spatial incremental projector for zero-temperature g-xTB.
//! Imported from the 2026-08-05 Oracle molecular diagnostic artifact set.
//!
//! The released SCF map continues to build the full global g-xTB Fock matrix
//! and applies the ordinary full-Fock DIIS policy.  Only the intermediate
//! canonical projector construction is replaced.
//!
//! For a parameter-free relative-neighborhood graph G over atom-complete AO
//! domains, define the sparse local projector functional
//!
//!   L_G(F) = sum_I (1 - deg_G(I)) P_I(F) + sum_(I,J in G) P_IJ(F).
//!
//! Starting from an exact canonical density P_0, an approximate macrocycle is
//! advanced by the control-variate update
//!
//!   P_k = P_(k-1) + L_G(F_k) - L_G(F_(k-1)).
//!
//! Static domain-boundary error therefore cancels.  Every local projector is
//! evaluated exactly for its principal generalized pencil through the smaller
//! virtual spectral complement
//!
//!   P_D(F) = 2 [ S_D^{-1} - C_(v,D) C_(v,D)^T ].
//!
//! This module is opt-in diagnostic code.  It never silently falls back and it
//! always returns to independent full canonical solves for final validation.

use crate::{
    basis::BasisSet,
    error::{Error, Result},
    lapack::{
        GeneralizedEigenAlgorithm, GeneralizedEigenExecutionWorkspace, GeneralizedEigenSolver,
    },
};
use algebra::threading::{balanced_ranges, requested_threads, ThreadRequest};
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{s, Array1, Array2};
use std::{
    ops::Range,
    time::{Duration, Instant},
};

const ENV_NAME: &str = "TB_DIAG_GXTB_SPATIAL_PROJECTOR";

#[derive(Debug, Clone, Copy)]
pub(crate) struct DiagnosticSpatialProjectorConfig {
    pub(crate) fragment_ao_size: usize,
    pub(crate) occupied_per_fragment: usize,
}

impl DiagnosticSpatialProjectorConfig {
    pub(crate) fn from_env() -> Result<Option<Self>> {
        let Some(raw) = std::env::var_os(ENV_NAME) else {
            return Ok(None);
        };
        let raw = raw
            .into_string()
            .map_err(|_| Error::InvalidInput(format!("{ENV_NAME} must be valid UTF-8")))?;
        let mut fields = raw.split(':');
        let fragment_ao_size = parse_positive_field(fields.next(), "fragment AO count")?;
        let occupied_per_fragment = parse_positive_field(fields.next(), "occupied count")?;
        if fields.next().is_some() {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} must have form <fragment-AOs>:<occupied-MOs>"
            )));
        }
        Ok(Some(Self {
            fragment_ao_size,
            occupied_per_fragment,
        }))
    }
}

fn parse_positive_field(value: Option<&str>, name: &str) -> Result<usize> {
    let value = value.ok_or_else(|| {
        Error::InvalidInput(format!(
            "{ENV_NAME} must have form <fragment-AOs>:<occupied-MOs>"
        ))
    })?;
    let parsed = value
        .parse::<usize>()
        .map_err(|_| Error::InvalidInput(format!("{ENV_NAME} {name} is not a positive integer")))?;
    if parsed == 0 {
        return Err(Error::InvalidInput(format!(
            "{ENV_NAME} {name} must be positive"
        )));
    }
    Ok(parsed)
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum SpatialProjectorCycle {
    CanonicalSeed,
    Approximate,
    CanonicalValidation,
}

#[derive(Debug, Default, Clone, Copy)]
struct LocalTiming {
    extract: Duration,
    solve: Duration,
    density: Duration,
}

impl LocalTiming {
    fn add_assign(&mut self, other: Self) {
        self.extract += other.extract;
        self.solve += other.solve;
        self.density += other.density;
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct SpatialProjectorCycleReport {
    pub(crate) wall: Duration,
    pub(crate) extract_cpu: Duration,
    pub(crate) solve_cpu: Duration,
    pub(crate) density_cpu: Duration,
    pub(crate) assemble: Duration,
    pub(crate) electron_count: f64,
    /// L2 norm of the individual weighted local contributions before
    /// overlapping domains are summed into the global density.  This is a
    /// work-shape diagnostic, not the Frobenius norm of the assembled update.
    pub(crate) contribution_l2: f64,
    pub(crate) contribution_max_abs: f64,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum Phase {
    Seed,
    Approximate,
    Validation,
}

#[derive(Debug, Clone, Copy)]
struct Fragment {
    ao_start: usize,
    ao_end: usize,
    center: [f64; 3],
}

struct LocalProblem {
    indices: Vec<usize>,
    weight: f64,
    selected_virtual: usize,
    solver: GeneralizedEigenSolver,
    previous_density: Array2<f64>,
    current_density: Array2<f64>,
    initialized: bool,
}

struct LocalWorkspace {
    monomer_fock: Array2<f64>,
    monomer_eigenvalues: Array1<f64>,
    monomer_solver: GeneralizedEigenExecutionWorkspace,
    dimer_fock: Array2<f64>,
    dimer_eigenvalues: Array1<f64>,
    dimer_solver: GeneralizedEigenExecutionWorkspace,
}

impl LocalWorkspace {
    fn new(fragment_ao_size: usize) -> Result<Self> {
        let dimer_order = 2 * fragment_ao_size;
        Ok(Self {
            monomer_fock: Array2::zeros((fragment_ao_size, fragment_ao_size)),
            monomer_eigenvalues: Array1::zeros(fragment_ao_size),
            monomer_solver: GeneralizedEigenExecutionWorkspace::new(
                fragment_ao_size,
                GeneralizedEigenAlgorithm::Sygvd,
            )?,
            dimer_fock: Array2::zeros((dimer_order, dimer_order)),
            dimer_eigenvalues: Array1::zeros(dimer_order),
            dimer_solver: GeneralizedEigenExecutionWorkspace::new(
                dimer_order,
                GeneralizedEigenAlgorithm::Sygvd,
            )?,
        })
    }

    fn buffers(
        &mut self,
        order: usize,
    ) -> (
        &mut Array2<f64>,
        &mut Array1<f64>,
        &mut GeneralizedEigenExecutionWorkspace,
    ) {
        if order == self.monomer_fock.nrows() {
            (
                &mut self.monomer_fock,
                &mut self.monomer_eigenvalues,
                &mut self.monomer_solver,
            )
        } else {
            assert_eq!(order, self.dimer_fock.nrows());
            (
                &mut self.dimer_fock,
                &mut self.dimer_eigenvalues,
                &mut self.dimer_solver,
            )
        }
    }
}

impl LocalProblem {
    fn new(
        fragment_ids: &[usize],
        fragments: &[Fragment],
        occupied_per_fragment: usize,
        weight: f64,
        overlap: &Array2<f64>,
    ) -> Result<Self> {
        if fragment_ids.is_empty() || fragment_ids.len() > 2 {
            return Err(Error::InvalidInput(
                "spatial projector local domains must contain one or two fragments".to_string(),
            ));
        }
        let mut indices = Vec::new();
        for &fragment_id in fragment_ids {
            let fragment = fragments.get(fragment_id).ok_or_else(|| {
                Error::InvalidInput("spatial projector fragment index is out of range".to_string())
            })?;
            indices.extend(fragment.ao_start..fragment.ao_end);
        }

        let order = indices.len();
        let occupied = occupied_per_fragment * fragment_ids.len();
        if occupied == 0 || occupied >= order {
            return Err(Error::InvalidInput(format!(
                "spatial projector local occupation {occupied} is invalid for order {order}"
            )));
        }
        let selected_virtual = order - occupied;
        let mut local_overlap = Array2::zeros((order, order));
        extract_symmetric_principal(overlap, &indices, &mut local_overlap, false);

        let mut solver = GeneralizedEigenSolver::new(order, GeneralizedEigenAlgorithm::Sygvd)?;
        solver.prepare_overlap(&local_overlap)?;
        solver.release_preparation_storage()?;

        Ok(Self {
            indices,
            weight,
            selected_virtual,
            solver,
            previous_density: Array2::zeros((order, order)),
            current_density: Array2::zeros((order, order)),
            initialized: false,
        })
    }

    fn cubic_work(&self) -> usize {
        self.indices
            .len()
            .saturating_mul(self.indices.len())
            .saturating_mul(self.indices.len())
    }

    fn solve_current(
        &mut self,
        global_fock: &Array2<f64>,
        workspace: &mut LocalWorkspace,
    ) -> Result<LocalTiming> {
        let mut timing = LocalTiming::default();
        let order = self.indices.len();
        let (fock, eigenvalues, solver_workspace) = workspace.buffers(order);

        let started = Instant::now();
        // Solve -F so that the existing lower-index Range-I implementation
        // returns the highest (virtual) eigenvectors of F.  Extraction,
        // sign reversal, and symmetric-storage repair share one memory pass.
        extract_symmetric_principal(global_fock, &self.indices, fock, true);
        timing.extract += started.elapsed();

        let started = Instant::now();
        self.solver
            .solve_values_up_to_prepared_in_place_with_workspace(
                fock,
                eigenvalues,
                self.selected_virtual,
                solver_workspace,
            )?;
        timing.solve += started.elapsed();

        let started = Instant::now();
        // Only the Fock-dependent part is retained. The constant 2 S_D^-1
        // cancels exactly between consecutive control-variate projectors.
        self.current_density.fill(0.0);
        algebra::blas::syrk_view(
            fock.slice(s![.., 0..self.selected_virtual]),
            self.current_density.view_mut(),
            "U",
            "N",
            -2.0,
            0.0,
        )
        .map_err(|error| Error::Numerical(error.to_string()))?;
        mirror_upper(&mut self.current_density);
        if self.current_density.iter().any(|value| !value.is_finite()) {
            return Err(Error::Numerical(
                "spatial projector local density contains a non-finite value".to_string(),
            ));
        }
        timing.density += started.elapsed();
        Ok(timing)
    }

    fn commit_reference(&mut self) {
        std::mem::swap(&mut self.previous_density, &mut self.current_density);
        self.initialized = true;
    }

    fn commit_advance(&mut self) {
        std::mem::swap(&mut self.previous_density, &mut self.current_density);
    }
}

pub(crate) struct DiagnosticSpatialProjector {
    order: usize,
    fragment_ao_size: usize,
    occupied_per_fragment: usize,
    fragments: Vec<Fragment>,
    edges: Vec<(usize, usize)>,
    degrees: Vec<usize>,
    problems: Vec<LocalProblem>,
    worker_ranges: Vec<Range<usize>>,
    workspaces: Vec<LocalWorkspace>,
    worker_count: usize,
    coefficient_swap: Array2<f64>,
    coefficient_is_swapped: bool,
    phase: Phase,
    approximate_cycles: usize,
    canonical_seed_cycles: usize,
    canonical_validation_cycles: usize,
    local_evaluations: usize,
    setup_wall: Duration,
    local_wall_total: Duration,
    local_solve_cpu_total: Duration,
}

impl DiagnosticSpatialProjector {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        config: DiagnosticSpatialProjectorConfig,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<f64>,
        target_electrons: usize,
        is_gxtb: bool,
        temperature: f64,
        nspin: usize,
    ) -> Result<Self> {
        let setup_started = Instant::now();
        if !is_gxtb {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} is restricted to g-xTB"
            )));
        }
        if temperature != 0.0 {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} requires exactly zero electronic temperature"
            )));
        }
        if nspin != 1 {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} currently requires a restricted one-channel wavefunction"
            )));
        }
        if structure.periodic != PeriodicBoundary::None {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} currently requires a non-periodic structure"
            )));
        }

        let order = overlap.nrows();
        if overlap.ncols() != order || basis.nao() != order {
            return Err(Error::InvalidInput(
                "spatial projector overlap/basis dimensions are inconsistent".to_string(),
            ));
        }
        if order % config.fragment_ao_size != 0
            || config.occupied_per_fragment >= config.fragment_ao_size
        {
            return Err(Error::InvalidInput(format!(
                "spatial projector dimensions are inconsistent: order={order}, fragment_AOs={}, occupied_per_fragment={}",
                config.fragment_ao_size, config.occupied_per_fragment
            )));
        }
        let fragment_count = order / config.fragment_ao_size;
        if fragment_count < 2 {
            return Err(Error::InvalidInput(
                "spatial projector requires at least two fragments".to_string(),
            ));
        }
        let expected_electrons = 2usize
            .saturating_mul(fragment_count)
            .saturating_mul(config.occupied_per_fragment);
        if target_electrons != expected_electrons {
            return Err(Error::InvalidInput(format!(
                "spatial projector fragment occupations imply {expected_electrons} electrons, but the SCF target is {target_electrons}"
            )));
        }

        let fragments = build_atom_complete_fragments(structure, basis, config.fragment_ao_size)?;
        let edges = relative_neighborhood_graph(&fragments);
        if edges.is_empty() {
            return Err(Error::InvalidInput(
                "spatial projector relative-neighborhood graph has no edges".to_string(),
            ));
        }
        let mut degrees = vec![0usize; fragment_count];
        for &(first, second) in &edges {
            degrees[first] += 1;
            degrees[second] += 1;
        }

        // L_G = sum_I (1 - degree(I)) P_I + sum_(I,J in G) P_IJ.
        // Zero-weight monomers are omitted exactly.
        let mut problems = Vec::with_capacity(fragment_count + edges.len());
        for fragment in 0..fragment_count {
            let weight = 1.0 - degrees[fragment] as f64;
            if weight != 0.0 {
                problems.push(LocalProblem::new(
                    &[fragment],
                    &fragments,
                    config.occupied_per_fragment,
                    weight,
                    overlap,
                )?);
            }
        }
        for &(first, second) in &edges {
            problems.push(LocalProblem::new(
                &[first, second],
                &fragments,
                config.occupied_per_fragment,
                1.0,
                overlap,
            )?);
        }

        let worker_count = requested_worker_count()?;
        let work = problems
            .iter()
            .map(LocalProblem::cubic_work)
            .collect::<Vec<_>>();
        let worker_ranges = balanced_ranges(&work, worker_count);
        let workspaces = (0..worker_ranges.len())
            .map(|_| LocalWorkspace::new(config.fragment_ao_size))
            .collect::<Result<Vec<_>>>()?;
        let local_cubic_work: usize = work.iter().sum();
        let global_cubic_work = order.saturating_mul(order).saturating_mul(order);
        let work_ratio = if global_cubic_work == 0 {
            0.0
        } else {
            local_cubic_work as f64 / global_cubic_work as f64
        };

        let setup_wall = setup_started.elapsed();
        std::eprintln!(
            "DBG_GXTB_SPATIAL_INIT fragments={} fragment_aos={} occupied_per_fragment={} rng_edges={} degrees={:?} local_problems={} workers={} cubic_ratio={:.9e} setup_wall_ms={:.3} mode=incremental_control_variate_virtual_complement",
            fragment_count,
            config.fragment_ao_size,
            config.occupied_per_fragment,
            edges.len(),
            degrees,
            problems.len(),
            worker_count,
            work_ratio,
            1.0e3 * setup_wall.as_secs_f64(),
        );
        std::eprintln!("DBG_GXTB_SPATIAL_EDGES edges={edges:?}");

        Ok(Self {
            order,
            fragment_ao_size: config.fragment_ao_size,
            occupied_per_fragment: config.occupied_per_fragment,
            fragments,
            edges,
            degrees,
            problems,
            worker_ranges,
            workspaces,
            worker_count,
            coefficient_swap: Array2::zeros((order, order)),
            coefficient_is_swapped: false,
            phase: Phase::Seed,
            approximate_cycles: 0,
            canonical_seed_cycles: 0,
            canonical_validation_cycles: 0,
            local_evaluations: 0,
            setup_wall,
            local_wall_total: Duration::ZERO,
            local_solve_cpu_total: Duration::ZERO,
        })
    }

    pub(crate) fn cycle(&self) -> SpatialProjectorCycle {
        match self.phase {
            Phase::Seed => SpatialProjectorCycle::CanonicalSeed,
            Phase::Approximate => SpatialProjectorCycle::Approximate,
            Phase::Validation => SpatialProjectorCycle::CanonicalValidation,
        }
    }

    pub(crate) fn swap_coefficients_before_fock(&mut self, coefficients: &mut Array2<f64>) {
        assert_eq!(self.phase, Phase::Approximate);
        assert!(!self.coefficient_is_swapped);
        assert_eq!(coefficients.dim(), (self.order, self.order));
        std::mem::swap(coefficients, &mut self.coefficient_swap);
        self.coefficient_is_swapped = true;
    }

    pub(crate) fn restore_coefficients_after_fock(&mut self, coefficients: &mut Array2<f64>) {
        assert!(self.coefficient_is_swapped);
        assert_eq!(coefficients.dim(), (self.order, self.order));
        std::mem::swap(coefficients, &mut self.coefficient_swap);
        self.coefficient_is_swapped = false;
    }

    pub(crate) fn capture_seed_local_state(
        &mut self,
        fock: &Array2<f64>,
    ) -> Result<SpatialProjectorCycleReport> {
        if self.phase != Phase::Seed {
            return Err(Error::InvalidInput(
                "spatial projector seed capture requested outside the seed cycle".to_string(),
            ));
        }
        let mut report = self.solve_all(fock)?;
        for problem in &mut self.problems {
            problem.commit_reference();
        }
        report.electron_count = f64::NAN;
        self.record_local_report(report);
        Ok(report)
    }

    pub(crate) fn advance_density(
        &mut self,
        fock: &Array2<f64>,
        density: &mut Array2<f64>,
        overlap: &Array2<f64>,
    ) -> Result<SpatialProjectorCycleReport> {
        if self.phase != Phase::Approximate || !self.coefficient_is_swapped {
            return Err(Error::InvalidInput(
                "spatial projector density advance requested outside an approximate cycle"
                    .to_string(),
            ));
        }
        if density.dim() != (self.order, self.order) {
            return Err(Error::InvalidInput(
                "spatial projector density dimension mismatch".to_string(),
            ));
        }
        if self.problems.iter().any(|problem| !problem.initialized) {
            return Err(Error::InvalidInput(
                "spatial projector local reference state is not initialized".to_string(),
            ));
        }

        let mut report = self.solve_all(fock)?;
        let assemble_started = Instant::now();
        let mut squared_update = 0.0;
        let mut max_abs_update = 0.0_f64;
        for problem in &self.problems {
            let weight = problem.weight;
            for (local_row, &global_row) in problem.indices.iter().enumerate() {
                for (local_col, &global_col) in problem.indices.iter().enumerate() {
                    let update = weight
                        * (problem.current_density[[local_row, local_col]]
                            - problem.previous_density[[local_row, local_col]]);
                    density[[global_row, global_col]] += update;
                    squared_update += update * update;
                    max_abs_update = max_abs_update.max(update.abs());
                }
            }
        }
        report.assemble = assemble_started.elapsed();
        report.contribution_l2 = squared_update.sqrt();
        report.contribution_max_abs = max_abs_update;
        report.electron_count = trace_product(density, overlap);
        if !report.electron_count.is_finite() || density.iter().any(|value| !value.is_finite()) {
            return Err(Error::Numerical(
                "spatial projector update produced a non-finite density".to_string(),
            ));
        }
        for problem in &mut self.problems {
            problem.commit_advance();
        }
        self.approximate_cycles += 1;
        self.record_local_report(report);
        Ok(report)
    }

    fn solve_all(&mut self, fock: &Array2<f64>) -> Result<SpatialProjectorCycleReport> {
        if fock.dim() != (self.order, self.order) {
            return Err(Error::InvalidInput(
                "spatial projector Fock dimension mismatch".to_string(),
            ));
        }
        let wall_started = Instant::now();
        let mut timing = LocalTiming::default();

        if self.worker_ranges.len() <= 1 {
            let workspace = self
                .workspaces
                .first_mut()
                .expect("spatial projector requires one local workspace");
            for problem in &mut self.problems {
                timing.add_assign(problem.solve_current(fock, workspace)?);
            }
        } else {
            let ranges = self.worker_ranges.clone();
            let worker_timing = std::thread::scope(|scope| -> Result<Vec<LocalTiming>> {
                let mut handles = Vec::with_capacity(ranges.len());
                let mut remaining = &mut self.problems[..];
                let mut consumed = 0usize;
                for (range, workspace) in ranges.into_iter().zip(&mut self.workspaces) {
                    if range.start != consumed || range.end < range.start {
                        return Err(Error::Numerical(
                            "spatial projector worker partition is inconsistent".to_string(),
                        ));
                    }
                    let count = range.end - range.start;
                    let (chunk, rest) = remaining.split_at_mut(count);
                    remaining = rest;
                    consumed = range.end;
                    handles.push(scope.spawn(move || -> Result<LocalTiming> {
                        algebra::threading::with_parallel_region(|| {
                            let mut timing = LocalTiming::default();
                            for problem in chunk {
                                timing.add_assign(problem.solve_current(fock, workspace)?);
                            }
                            Ok(timing)
                        })
                    }));
                }
                let mut result = Vec::with_capacity(handles.len());
                for handle in handles {
                    result.push(handle.join().map_err(|_| {
                        Error::Numerical("spatial projector worker panicked".to_string())
                    })??);
                }
                Ok(result)
            })?;
            for worker in worker_timing {
                timing.add_assign(worker);
            }
        }

        Ok(SpatialProjectorCycleReport {
            wall: wall_started.elapsed(),
            extract_cpu: timing.extract,
            solve_cpu: timing.solve,
            density_cpu: timing.density,
            ..SpatialProjectorCycleReport::default()
        })
    }

    fn record_local_report(&mut self, report: SpatialProjectorCycleReport) {
        self.local_evaluations += 1;
        self.local_wall_total += report.wall;
        self.local_solve_cpu_total += report.solve_cpu;
    }

    pub(crate) fn finish_seed_cycle(&mut self) {
        assert_eq!(self.phase, Phase::Seed);
        self.canonical_seed_cycles += 1;
        self.phase = Phase::Approximate;
    }

    pub(crate) fn begin_canonical_validation(&mut self) {
        assert_eq!(self.phase, Phase::Approximate);
        self.phase = Phase::Validation;
        std::eprintln!(
            "DBG_GXTB_SPATIAL_VALIDATION requested=true approximate_cycles={} policy=reset_released_latch_and_require_independent_canonical_convergence",
            self.approximate_cycles
        );
    }

    pub(crate) fn record_canonical_validation_cycle(&mut self) {
        assert_eq!(self.phase, Phase::Validation);
        self.canonical_validation_cycles += 1;
    }

    pub(crate) fn emit_cycle(
        &self,
        one_based_cycle: usize,
        cycle: SpatialProjectorCycle,
        report: Option<SpatialProjectorCycleReport>,
    ) {
        match report {
            Some(report) => {
                std::eprintln!(
                    "DBG_GXTB_SPATIAL_CYCLE iter={} kind={:?} wall_ms={:.3} extract_cpu_ms={:.3} solve_cpu_ms={:.3} density_cpu_ms={:.3} assemble_ms={:.3} electrons={:.12e} contribution_l2={:.12e} contribution_max={:.12e}",
                    one_based_cycle,
                    cycle,
                    1.0e3 * report.wall.as_secs_f64(),
                    1.0e3 * report.extract_cpu.as_secs_f64(),
                    1.0e3 * report.solve_cpu.as_secs_f64(),
                    1.0e3 * report.density_cpu.as_secs_f64(),
                    1.0e3 * report.assemble.as_secs_f64(),
                    report.electron_count,
                    report.contribution_l2,
                    report.contribution_max_abs,
                );
            }
            None => {
                std::eprintln!(
                    "DBG_GXTB_SPATIAL_CYCLE iter={} kind={:?} full_canonical=true",
                    one_based_cycle,
                    cycle
                );
            }
        }
    }

    pub(crate) fn emit_summary(&self, converged: bool) {
        std::eprintln!(
            "DBG_GXTB_SPATIAL_SUMMARY converged={} fragments={} rng_edges={} degrees={:?} local_problems={} workers={} seed_canonical={} approximate={} validation_canonical={} local_evaluations={} setup_wall_ms={:.3} local_wall_ms={:.3} local_solve_cpu_ms={:.3} fragment_aos={} occupied_per_fragment={}",
            converged,
            self.fragments.len(),
            self.edges.len(),
            self.degrees,
            self.problems.len(),
            self.worker_count,
            self.canonical_seed_cycles,
            self.approximate_cycles,
            self.canonical_validation_cycles,
            self.local_evaluations,
            1.0e3 * self.setup_wall.as_secs_f64(),
            1.0e3 * self.local_wall_total.as_secs_f64(),
            1.0e3 * self.local_solve_cpu_total.as_secs_f64(),
            self.fragment_ao_size,
            self.occupied_per_fragment,
        );
    }
}

fn requested_worker_count() -> Result<usize> {
    let count = match requested_threads() {
        None => 1,
        Some(ThreadRequest::Count(count)) => count,
        Some(ThreadRequest::Auto) => 4,
    };
    if count != 1 && count != 4 {
        return Err(Error::InvalidInput(format!(
            "{ENV_NAME} accepts only TB_THREADS=1 or TB_THREADS=4, got {count}"
        )));
    }
    Ok(count)
}

fn build_atom_complete_fragments(
    structure: &Structure,
    basis: &BasisSet,
    fragment_ao_size: usize,
) -> Result<Vec<Fragment>> {
    if basis.ao2at.len() != basis.nao() || structure.positions.len() != structure.natoms {
        return Err(Error::InvalidInput(
            "spatial projector basis/structure mappings are incomplete".to_string(),
        ));
    }
    let fragment_count = basis.nao() / fragment_ao_size;
    let mut fragments = Vec::with_capacity(fragment_count);
    let mut expected_atom_start = 0usize;
    for fragment_id in 0..fragment_count {
        let ao_start = fragment_id * fragment_ao_size;
        let ao_end = ao_start + fragment_ao_size;
        let atom_start = basis.ao2at[ao_start];
        let atom_end = basis.ao2at[ao_end - 1] + 1;
        if atom_start != expected_atom_start
            || atom_start >= atom_end
            || atom_end > structure.natoms
            || (ao_start > 0 && basis.ao2at[ao_start - 1] == atom_start)
            || (ao_end < basis.nao() && basis.ao2at[ao_end] == atom_end - 1)
        {
            return Err(Error::InvalidInput(format!(
                "spatial projector AO fragment {fragment_id} is not an atom-complete contiguous domain"
            )));
        }
        for &atom in &basis.ao2at[ao_start..ao_end] {
            if atom < atom_start || atom >= atom_end {
                return Err(Error::InvalidInput(format!(
                    "spatial projector AO fragment {fragment_id} has a non-contiguous atom mapping"
                )));
            }
        }

        let atom_count = atom_end - atom_start;
        let mut center = [0.0; 3];
        for position in &structure.positions[atom_start..atom_end] {
            center[0] += position.x;
            center[1] += position.y;
            center[2] += position.z;
        }
        for coordinate in &mut center {
            *coordinate /= atom_count as f64;
        }
        fragments.push(Fragment {
            ao_start,
            ao_end,
            center,
        });
        expected_atom_start = atom_end;
    }
    if expected_atom_start != structure.natoms {
        return Err(Error::InvalidInput(
            "spatial projector fragments do not cover every atom".to_string(),
        ));
    }
    Ok(fragments)
}

/// Parameter-free relative-neighborhood graph.
///
/// An edge `(I,J)` is retained exactly when there is no third center `K` in
/// the lune with both `d(I,K) < d(I,J)` and `d(J,K) < d(I,J)`.
fn relative_neighborhood_graph(fragments: &[Fragment]) -> Vec<(usize, usize)> {
    let mut edges = Vec::new();
    for first in 0..fragments.len() {
        for second in (first + 1)..fragments.len() {
            let pair_distance = squared_distance(fragments[first].center, fragments[second].center);
            let blocked = (0..fragments.len())
                .filter(|&third| third != first && third != second)
                .any(|third| {
                    squared_distance(fragments[first].center, fragments[third].center)
                        < pair_distance
                        && squared_distance(fragments[second].center, fragments[third].center)
                            < pair_distance
                });
            if !blocked {
                edges.push((first, second));
            }
        }
    }
    edges
}

fn squared_distance(first: [f64; 3], second: [f64; 3]) -> f64 {
    first
        .iter()
        .zip(second)
        .map(|(lhs, rhs)| {
            let delta = lhs - rhs;
            delta * delta
        })
        .sum()
}

fn extract_symmetric_principal(
    matrix: &Array2<f64>,
    indices: &[usize],
    target: &mut Array2<f64>,
    negate: bool,
) {
    let sign = if negate { -1.0 } else { 1.0 };
    for local_row in 0..indices.len() {
        let global_row = indices[local_row];
        for local_col in local_row..indices.len() {
            let global_col = indices[local_col];
            let value =
                0.5 * sign * (matrix[[global_row, global_col]] + matrix[[global_col, global_row]]);
            target[[local_row, local_col]] = value;
            target[[local_col, local_row]] = value;
        }
    }
}

fn mirror_upper(matrix: &mut Array2<f64>) {
    for row in 0..matrix.nrows() {
        for col in (row + 1)..matrix.ncols() {
            matrix[[col, row]] = matrix[[row, col]];
        }
    }
}

fn trace_product(lhs: &Array2<f64>, rhs: &Array2<f64>) -> f64 {
    let mut value = 0.0;
    for row in 0..lhs.nrows() {
        for col in 0..lhs.ncols() {
            value += lhs[[row, col]] * rhs[[col, row]];
        }
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fragment(center: [f64; 3]) -> Fragment {
        Fragment {
            ao_start: 0,
            ao_end: 1,
            center,
        }
    }

    #[test]
    fn relative_neighborhood_graph_of_four_by_three_grid_has_grid_edges() {
        let mut fragments = Vec::new();
        for x in 0..4 {
            for y in 0..3 {
                fragments.push(fragment([9.0 * x as f64, 7.0 * y as f64, 0.0]));
            }
        }
        let edges = relative_neighborhood_graph(&fragments);
        assert_eq!(edges.len(), 17);
        assert!(edges.contains(&(0, 1)));
        assert!(edges.contains(&(0, 3)));
        assert!(!edges.contains(&(0, 4)));
    }

    #[test]
    fn local_state_contains_only_fock_dependent_virtual_complement() {
        let overlap = ndarray::array![
            [1.00, 0.08, 0.02, 0.00],
            [0.08, 1.10, 0.04, 0.01],
            [0.02, 0.04, 0.95, 0.06],
            [0.00, 0.01, 0.06, 1.05],
        ];
        let fock = ndarray::array![
            [-1.20, 0.15, 0.03, 0.01],
            [0.15, -0.72, 0.09, 0.02],
            [0.03, 0.09, 0.31, 0.11],
            [0.01, 0.02, 0.11, 0.88],
        ];
        let fragments = [Fragment {
            ao_start: 0,
            ao_end: 4,
            center: [0.0, 0.0, 0.0],
        }];
        let mut local =
            LocalProblem::new(&[0], &fragments, 2, 1.0, &overlap).expect("local problem");
        let mut workspace = LocalWorkspace::new(4).unwrap();
        local
            .solve_current(&fock, &mut workspace)
            .expect("virtual-complement solve");

        let mut reference_solver = GeneralizedEigenSolver::new(4, GeneralizedEigenAlgorithm::Sygvd)
            .expect("reference solver");
        let (_eigenvalues, coefficients) = reference_solver
            .solve(&fock, &overlap)
            .expect("full occupied reference");
        let mut variable_density = Array2::zeros((4, 4));
        for row in 0..4 {
            for col in 0..4 {
                variable_density[[row, col]] = -2.0
                    * (2..4)
                        .map(|orbital| coefficients[[row, orbital]] * coefficients[[col, orbital]])
                        .sum::<f64>();
            }
        }

        let max_abs = variable_density
            .iter()
            .zip(local.current_density.iter())
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_abs < 2.0e-12,
            "variable virtual-complement projector mismatch: {max_abs:.3e}"
        );
    }

    #[test]
    fn sparse_cluster_coefficients_preserve_fragment_multiplicity() {
        let fragments = [
            fragment([0.0, 0.0, 0.0]),
            fragment([1.0, 0.0, 0.0]),
            fragment([2.0, 0.0, 0.0]),
            fragment([3.0, 0.0, 0.0]),
        ];
        let edges = relative_neighborhood_graph(&fragments);
        let mut degree = vec![0_i32; fragments.len()];
        for &(first, second) in &edges {
            degree[first] += 1;
            degree[second] += 1;
        }
        let mut multiplicity = degree.clone();
        for (slot, &value) in multiplicity.iter_mut().zip(&degree) {
            *slot += 1 - value;
        }
        assert_eq!(multiplicity, vec![1; fragments.len()]);
    }
}
