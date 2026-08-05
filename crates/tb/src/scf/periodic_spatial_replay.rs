//! Diagnostic periodic spatial-projector replay.
//!
//! This module does not change the SCF map.  It measures two distinct pieces
//! of structure on the exact canonical g-xTB trajectory:
//!
//! 1. Pure internal translations of the supplied periodic cell and the
//!    commutators of the overlap/Fock matrices with their AO permutations.
//! 2. A periodic-quotient, atom-complete local projector control variate.
//!
//! For every spin channel the first exact canonical solve defines a global
//! chemical potential `mu`.  A local domain D then receives the integer rank
//!
//!     r_D = #{lambda_j(F_D,S_D) < mu}.
//!
//! This rank is frozen only for diagnostic replay.  Consequently each local
//! projector difference has exactly zero S_D trace, independently of element
//! type or local electron assignment.  No fragment occupation parameter is
//! introduced.

use crate::{
    basis::BasisSet,
    error::{Error, Result},
    lapack::{GeneralizedEigenAlgorithm, GeneralizedEigenSolver},
    wavefunction::Wavefunction,
};
use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::Vector3;
use ndarray::{Array1, Array2};
use std::collections::BTreeSet;

pub(crate) const ENV_NAME: &str = "TB_DIAG_GXTB_PBC_SPATIAL_REPLAY";
const FRACTIONAL_MATCH_TOL: f64 = 1.0e-8;
const GRAPH_MAX_IMAGE_SHELL: i32 = 3;
const RANK_MODE_ENV: &str = "TB_DIAG_GXTB_PBC_RANK_MODE";

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum SeedRankMode {
    /// Nearest integer to the exact seed density population in the local
    /// overlap metric.  This is the minimum-distance integer branch, not a
    /// chemical fragment occupation.
    TraceNearest,
    /// Diagnostic comparison: local spectrum below the global canonical
    /// chemical potential.
    GlobalMu,
}

impl SeedRankMode {
    fn from_env() -> Result<Self> {
        match std::env::var(RANK_MODE_ENV)
            .unwrap_or_else(|_| "trace-nearest".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "trace-nearest" | "trace" | "nearest" => Ok(Self::TraceNearest),
            "mu" | "global-mu" => Ok(Self::GlobalMu),
            other => Err(Error::InvalidInput(format!(
                "{RANK_MODE_ENV} must be trace-nearest or global-mu, got {other}"
            ))),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::TraceNearest => "trace_nearest_integer",
            Self::GlobalMu => "global_mu",
        }
    }
}

pub(crate) fn requested() -> bool {
    std::env::var(ENV_NAME)
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            !(value.is_empty()
                || value == "0"
                || value == "false"
                || value == "off"
                || value == "no")
        })
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
struct AtomDomain {
    atom: usize,
    indices: Vec<usize>,
}

#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd)]
struct ImageEdge {
    first: usize,
    second: usize,
    translation: [i32; 3],
}

#[derive(Debug, Clone)]
struct QuotientGraph {
    edges: Vec<(usize, usize)>,
    self_images: Vec<(usize, [i32; 3])>,
    degrees: Vec<usize>,
    image_shell: i32,
    accepted_images: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct TranslationSymmetry {
    pub(crate) fractional: [f64; 3],
    pub(crate) atom_permutation: Vec<usize>,
    pub(crate) ao_permutation: Vec<usize>,
}

struct LocalChannel {
    solver: GeneralizedEigenSolver,
    rank: Option<usize>,
    previous: Array2<f64>,
    eigenvalues: Array1<f64>,
    coefficients: Array2<f64>,
}

struct LocalProblem {
    indices: Vec<usize>,
    weight: f64,
    label: String,
    local_overlap: Array2<f64>,
    channels: Vec<LocalChannel>,
}

#[derive(Debug, Default)]
struct LocalCycleStats {
    rank_crossings: usize,
    minimum_fixed_gap: f64,
    minimum_mu_distance: f64,
    maximum_local_rank: usize,
    minimum_local_rank: usize,
}

impl LocalCycleStats {
    fn new() -> Self {
        Self {
            rank_crossings: 0,
            minimum_fixed_gap: f64::INFINITY,
            minimum_mu_distance: f64::INFINITY,
            maximum_local_rank: 0,
            minimum_local_rank: usize::MAX,
        }
    }

    fn observe_rank(&mut self, rank: usize) {
        self.maximum_local_rank = self.maximum_local_rank.max(rank);
        self.minimum_local_rank = self.minimum_local_rank.min(rank);
    }
}

pub(crate) struct PeriodicSpatialReplay {
    order: usize,
    nspin: usize,
    occupation_factor: f64,
    rank_mode: SeedRankMode,
    overlap: Array2<f64>,
    translations: Vec<TranslationSymmetry>,
    graph: QuotientGraph,
    problems: Vec<LocalProblem>,
    approximate_density: Vec<Array2<f64>>,
    initialized: bool,
    seed_mu: Vec<f64>,
    worst_relative_density: f64,
    worst_electron_error: f64,
    worst_band_error: f64,
    total_rank_crossings: usize,
}

impl PeriodicSpatialReplay {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<f64>,
        is_gxtb: bool,
        temperature: f64,
        nspin: usize,
    ) -> Result<Self> {
        if !is_gxtb {
            return Err(Error::InvalidInput(format!("{ENV_NAME} requires g-xTB")));
        }
        if structure.periodic == PeriodicBoundary::None {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} requires a periodic structure"
            )));
        }
        if temperature != 0.0 {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} requires exactly zero electronic temperature"
            )));
        }
        if nspin != 1 && nspin != 2 {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} supports one or two spin channels, got {nspin}"
            )));
        }
        let order = basis.nao();
        if overlap.dim() != (order, order) {
            return Err(Error::InvalidInput(
                "periodic replay overlap/basis dimensions are inconsistent".to_string(),
            ));
        }

        let rank_mode = SeedRankMode::from_env()?;
        let domains = atom_domains(basis, structure)?;
        let graph = periodic_quotient_rng(structure)?;
        if !graph.self_images.is_empty() {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} found periodic self-image RNG edges {:?}; the folded Gamma AO matrix \
                 does not contain independent image AO copies, so this diagnostic refuses to \
                 invent a self-image local pencil",
                graph.self_images
            )));
        }
        if graph.edges.is_empty() {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} periodic quotient graph has no non-self edges"
            )));
        }

        let translations = discover_internal_translations(structure, basis)?;
        let eta_s = maximum_commutator_ratio(overlap, &translations);
        let mut problems = Vec::new();
        for domain in &domains {
            let weight = 1.0 - graph.degrees[domain.atom] as f64;
            if weight != 0.0 {
                problems.push(LocalProblem::new(
                    domain.indices.clone(),
                    weight,
                    format!("atom:{}", domain.atom),
                    overlap,
                    nspin,
                )?);
            }
        }
        for &(first, second) in &graph.edges {
            let mut indices = domains[first].indices.clone();
            indices.extend_from_slice(&domains[second].indices);
            problems.push(LocalProblem::new(
                indices,
                1.0,
                format!("edge:{first}-{second}"),
                overlap,
                nspin,
            )?);
        }

        let local_cubic: u128 = problems
            .iter()
            .map(|problem| {
                let n = problem.indices.len() as u128;
                n * n * n
            })
            .sum();
        let global = order as u128 * order as u128 * order as u128;
        let ratio = local_cubic as f64 / global as f64;
        let translation_text = translations
            .iter()
            .map(|symmetry| {
                format!(
                    "[{:.12e},{:.12e},{:.12e}]",
                    symmetry.fractional[0],
                    symmetry.fractional[1],
                    symmetry.fractional[2]
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        eprintln!(
            "DBG_GXTB_PBC_REPLAY_INIT natoms={} nao={} nspin={} translation_group_order={} \
             translations={} eta_s_max={:.16e} graph_image_shell={} accepted_image_edges={} \
             quotient_edges={} degrees={:?} local_problems={} local_cubic_ratio={:.16e} \
             seed_rank_mode={} mode=exact_canonical_replay_seed_rank_control_variate",
            structure.natoms,
            order,
            nspin,
            translations.len(),
            translation_text,
            eta_s,
            graph.image_shell,
            graph.accepted_images,
            graph.edges.len(),
            graph.degrees,
            problems.len(),
            ratio,
            rank_mode.label(),
        );
        eprintln!("DBG_GXTB_PBC_REPLAY_EDGES edges={:?}", graph.edges);

        Ok(Self {
            order,
            nspin,
            occupation_factor: if nspin == 1 { 2.0 } else { 1.0 },
            rank_mode,
            overlap: overlap.clone(),
            translations,
            graph,
            problems,
            approximate_density: (0..nspin)
                .map(|_| Array2::zeros((order, order)))
                .collect(),
            initialized: false,
            seed_mu: Vec::new(),
            worst_relative_density: 0.0,
            worst_electron_error: 0.0,
            worst_band_error: 0.0,
            total_rank_crossings: 0,
        })
    }

    pub(crate) fn observe(
        &mut self,
        iteration: usize,
        focks: &[Array2<f64>],
        reference: &Wavefunction,
    ) -> Result<()> {
        if focks.len() != self.nspin
            || reference.density.len() != self.nspin
            || reference.emo.len() != self.nspin
        {
            return Err(Error::InvalidInput(format!(
                "{ENV_NAME} spin-channel mismatch: focks={}, density={}, energies={}, expected={}",
                focks.len(),
                reference.density.len(),
                reference.emo.len(),
                self.nspin
            )));
        }
        for fock in focks {
            if fock.dim() != (self.order, self.order) {
                return Err(Error::InvalidInput(format!(
                    "{ENV_NAME} Fock dimension mismatch"
                )));
            }
        }

        let current_mu = (0..self.nspin)
            .map(|spin| canonical_mu(reference, spin))
            .collect::<Result<Vec<_>>>()?;
        let eta_f = focks
            .iter()
            .map(|fock| maximum_commutator_ratio(fock, &self.translations))
            .fold(0.0_f64, f64::max);

        if !self.initialized {
            self.seed_mu = current_mu.clone();
            for spin in 0..self.nspin {
                self.approximate_density[spin].assign(&reference.density[spin]);
            }
            let mut stats = LocalCycleStats::new();
            for problem in &mut self.problems {
                for (spin, &mu) in current_mu.iter().enumerate().take(self.nspin) {
                    let rank = problem.solve_seed(
                        spin,
                        &focks[spin],
                        &reference.density[spin],
                        mu,
                        self.occupation_factor,
                        self.rank_mode,
                    )?;
                    stats.observe_rank(rank);
                    let eigenvalues = &problem.channels[spin].eigenvalues;
                    stats.minimum_fixed_gap =
                        stats.minimum_fixed_gap.min(gap_at_rank(eigenvalues, rank));
                    stats.minimum_mu_distance =
                        stats.minimum_mu_distance.min(distance_to_spectrum(eigenvalues, mu));
                }
            }
            self.initialized = true;
            let rank_ledger = self
                .problems
                .iter()
                .map(|problem| {
                    let ranks = problem
                        .channels
                        .iter()
                        .map(|channel| channel.rank.unwrap_or(usize::MAX).to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("{}:[{}]/{}", problem.label, ranks, problem.indices.len())
                })
                .collect::<Vec<_>>()
                .join(";");
            eprintln!(
                "DBG_GXTB_PBC_REPLAY_SEED iter={} mu={:?} eta_f_max={:.16e} \
                 rank_min={} rank_max={} min_fixed_gap={:.16e} min_mu_distance={:.16e} \
                 seed_rank_mode={} rank_ledger={}",
                iteration,
                current_mu,
                eta_f,
                stats.minimum_local_rank,
                stats.maximum_local_rank,
                stats.minimum_fixed_gap,
                stats.minimum_mu_distance,
                self.rank_mode.label(),
                rank_ledger,
            );
            return Ok(());
        }

        let mut stats = LocalCycleStats::new();
        let mut update_trace = 0.0;
        for problem in &mut self.problems {
            for spin in 0..self.nspin {
                let report = problem.solve_advance(
                    spin,
                    &focks[spin],
                    current_mu[spin],
                    self.occupation_factor,
                    &mut self.approximate_density[spin],
                )?;
                stats.rank_crossings += usize::from(report.rank_crossing);
                stats.minimum_fixed_gap = stats.minimum_fixed_gap.min(report.fixed_gap);
                stats.minimum_mu_distance =
                    stats.minimum_mu_distance.min(report.mu_distance);
                stats.observe_rank(report.fixed_rank);
                update_trace += report.weighted_overlap_trace;
            }
        }

        let mut difference_sq = 0.0;
        let mut reference_sq = 0.0;
        let mut exact_electrons = 0.0;
        let mut approximate_electrons = 0.0;
        let mut band_error = 0.0;
        for spin in 0..self.nspin {
            for row in 0..self.order {
                for col in 0..self.order {
                    let delta = self.approximate_density[spin][[row, col]]
                        - reference.density[spin][[row, col]];
                    difference_sq += delta * delta;
                    let value = reference.density[spin][[row, col]];
                    reference_sq += value * value;
                    band_error += focks[spin][[row, col]] * delta;
                    exact_electrons +=
                        reference.density[spin][[row, col]] * self.overlap[[col, row]];
                    approximate_electrons +=
                        self.approximate_density[spin][[row, col]] * self.overlap[[col, row]];
                }
            }
        }
        let relative_density = difference_sq.sqrt() / reference_sq.sqrt().max(f64::MIN_POSITIVE);
        let electron_error = approximate_electrons - exact_electrons;
        self.worst_relative_density = self.worst_relative_density.max(relative_density);
        self.worst_electron_error = self.worst_electron_error.max(electron_error.abs());
        self.worst_band_error = self.worst_band_error.max(band_error.abs());
        self.total_rank_crossings += stats.rank_crossings;

        eprintln!(
            "DBG_GXTB_PBC_REPLAY_CYCLE iter={} mu={:?} eta_f_max={:.16e} \
             relative_density={:.16e} band_error_ha={:.16e} exact_electrons={:.16e} \
             approximate_electrons={:.16e} electron_error={:.16e} \
             weighted_local_update_trace={:.16e} rank_crossings={} \
             min_fixed_gap={:.16e} min_mu_distance={:.16e}",
            iteration,
            current_mu,
            eta_f,
            relative_density,
            band_error,
            exact_electrons,
            approximate_electrons,
            electron_error,
            update_trace,
            stats.rank_crossings,
            stats.minimum_fixed_gap,
            stats.minimum_mu_distance,
        );
        Ok(())
    }

    pub(crate) fn emit_summary(&self) {
        eprintln!(
            "DBG_GXTB_PBC_REPLAY_SUMMARY initialized={} translation_group_order={} \
             quotient_edges={} graph_image_shell={} worst_relative_density={:.16e} \
             worst_electron_error={:.16e} worst_band_error_ha={:.16e} \
             total_rank_crossings={} seed_rank_mode={} seed_mu={:?}",
            self.initialized,
            self.translations.len(),
            self.graph.edges.len(),
            self.graph.image_shell,
            self.worst_relative_density,
            self.worst_electron_error,
            self.worst_band_error,
            self.total_rank_crossings,
            self.rank_mode.label(),
            self.seed_mu,
        );
    }
}

#[derive(Debug, Clone, Copy)]
struct LocalAdvanceReport {
    fixed_rank: usize,
    rank_crossing: bool,
    fixed_gap: f64,
    mu_distance: f64,
    weighted_overlap_trace: f64,
}

impl LocalProblem {
    fn new(
        indices: Vec<usize>,
        weight: f64,
        label: String,
        overlap: &Array2<f64>,
        nspin: usize,
    ) -> Result<Self> {
        if indices.is_empty() {
            return Err(Error::InvalidInput(
                "periodic replay local problem has no AO indices".to_string(),
            ));
        }
        let n = indices.len();
        let local_overlap = principal_matrix(overlap, &indices);
        let mut channels = Vec::with_capacity(nspin);
        for _ in 0..nspin {
            channels.push(LocalChannel {
                solver: GeneralizedEigenSolver::new(n, GeneralizedEigenAlgorithm::Sygvd)?,
                rank: None,
                previous: Array2::zeros((n, n)),
                eigenvalues: Array1::zeros(n),
                coefficients: Array2::zeros((n, n)),
            });
        }
        Ok(Self {
            indices,
            weight,
            label,
            local_overlap,
            channels,
        })
    }

    fn solve_seed(
        &mut self,
        spin: usize,
        fock: &Array2<f64>,
        reference_density: &Array2<f64>,
        mu: f64,
        occupation_factor: f64,
        rank_mode: SeedRankMode,
    ) -> Result<usize> {
        let local_fock = principal_matrix(fock, &self.indices);
        let channel = &mut self.channels[spin];
        channel.solver.solve_into(
            &local_fock,
            &self.local_overlap,
            &mut channel.eigenvalues,
            &mut channel.coefficients,
        )?;
        let rank = match rank_mode {
            SeedRankMode::GlobalMu => rank_below_mu(&channel.eigenvalues, mu),
            SeedRankMode::TraceNearest => {
                let local_reference = principal_matrix(reference_density, &self.indices);
                let population =
                    trace_product(&local_reference, &self.local_overlap) / occupation_factor;
                if !population.is_finite()
                    || population < -0.5
                    || population > self.indices.len() as f64 + 0.5
                {
                    return Err(Error::Numerical(format!(
                        "periodic replay local seed population is invalid: label={} spin={} population={:.16e}",
                        self.label, spin, population
                    )));
                }
                population.round().clamp(0.0, self.indices.len() as f64) as usize
            }
        };
        build_projector(
            &channel.coefficients,
            rank,
            occupation_factor,
            &mut channel.previous,
        );
        channel.rank = Some(rank);
        Ok(rank)
    }

    fn solve_advance(
        &mut self,
        spin: usize,
        fock: &Array2<f64>,
        mu: f64,
        occupation_factor: f64,
        global_density: &mut Array2<f64>,
    ) -> Result<LocalAdvanceReport> {
        let local_fock = principal_matrix(fock, &self.indices);
        let channel = &mut self.channels[spin];
        channel.solver.solve_into(
            &local_fock,
            &self.local_overlap,
            &mut channel.eigenvalues,
            &mut channel.coefficients,
        )?;
        let fixed_rank = channel.rank.ok_or_else(|| {
            Error::InvalidInput("periodic replay local seed rank is not initialized".to_string())
        })?;
        let current_rank = rank_below_mu(&channel.eigenvalues, mu);
        let mut current = Array2::zeros(channel.previous.dim());
        build_projector(
            &channel.coefficients,
            fixed_rank,
            occupation_factor,
            &mut current,
        );

        let mut local_delta = Array2::zeros(current.dim());
        for row in 0..current.nrows() {
            for col in 0..current.ncols() {
                let delta = current[[row, col]] - channel.previous[[row, col]];
                local_delta[[row, col]] = delta;
                global_density[[self.indices[row], self.indices[col]]] += self.weight * delta;
            }
        }
        let weighted_overlap_trace =
            self.weight * trace_product(&local_delta, &self.local_overlap);
        channel.previous = current;
        Ok(LocalAdvanceReport {
            fixed_rank,
            rank_crossing: current_rank != fixed_rank,
            fixed_gap: gap_at_rank(&channel.eigenvalues, fixed_rank),
            mu_distance: distance_to_spectrum(&channel.eigenvalues, mu),
            weighted_overlap_trace,
        })
    }
}

fn canonical_mu(wfn: &Wavefunction, spin: usize) -> Result<f64> {
    let occupations = wfn.logical_occupation(spin).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{ENV_NAME} cannot obtain logical occupation for spin {spin}"
        ))
    })?;
    let energies = wfn.emo.get(spin).ok_or_else(|| {
        Error::InvalidInput(format!("{ENV_NAME} is missing MO energies for spin {spin}"))
    })?;
    if occupations.len() != energies.len() {
        return Err(Error::InvalidInput(format!(
            "{ENV_NAME} occupation/energy length mismatch for spin {spin}"
        )));
    }
    let occupied = occupations
        .iter()
        .enumerate()
        .filter(|(_, value)| **value > 0.0)
        .map(|(index, _)| index)
        .last()
        .ok_or_else(|| Error::InvalidInput(format!("{ENV_NAME} spin {spin} has no occupied MO")))?;
    let virtual_index = occupied + 1;
    if virtual_index >= energies.len() {
        return Err(Error::InvalidInput(format!(
            "{ENV_NAME} spin {spin} has no virtual MO for a chemical-potential seed"
        )));
    }
    Ok(0.5 * (energies[occupied] + energies[virtual_index]))
}

fn rank_below_mu(eigenvalues: &Array1<f64>, mu: f64) -> usize {
    eigenvalues.iter().take_while(|&&value| value < mu).count()
}

fn gap_at_rank(eigenvalues: &Array1<f64>, rank: usize) -> f64 {
    if rank == 0 || rank >= eigenvalues.len() {
        f64::INFINITY
    } else {
        eigenvalues[rank] - eigenvalues[rank - 1]
    }
}

fn distance_to_spectrum(eigenvalues: &Array1<f64>, mu: f64) -> f64 {
    eigenvalues
        .iter()
        .map(|value| (value - mu).abs())
        .fold(f64::INFINITY, f64::min)
}

fn build_projector(
    coefficients: &Array2<f64>,
    rank: usize,
    occupation_factor: f64,
    target: &mut Array2<f64>,
) {
    target.fill(0.0);
    for row in 0..coefficients.nrows() {
        for col in row..coefficients.nrows() {
            let mut value = 0.0;
            for orbital in 0..rank {
                value += coefficients[[row, orbital]] * coefficients[[col, orbital]];
            }
            value *= occupation_factor;
            target[[row, col]] = value;
            target[[col, row]] = value;
        }
    }
}

fn principal_matrix(matrix: &Array2<f64>, indices: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((indices.len(), indices.len()), |(row, col)| {
        0.5
            * (matrix[[indices[row], indices[col]]]
                + matrix[[indices[col], indices[row]]])
    })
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

fn atom_domains(basis: &BasisSet, structure: &Structure) -> Result<Vec<AtomDomain>> {
    if basis.ao2at.len() != basis.nao() || structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "periodic replay basis atom mapping is incomplete".to_string(),
        ));
    }
    let mut indices = vec![Vec::new(); structure.natoms];
    for (ao, &atom) in basis.ao2at.iter().enumerate() {
        let slot = indices.get_mut(atom).ok_or_else(|| {
            Error::InvalidInput("periodic replay AO-to-atom index is out of range".to_string())
        })?;
        slot.push(ao);
    }
    indices
        .into_iter()
        .enumerate()
        .map(|(atom, indices)| {
            if indices.is_empty() {
                Err(Error::InvalidInput(format!(
                    "periodic replay atom {atom} has no AO domain"
                )))
            } else {
                Ok(AtomDomain { atom, indices })
            }
        })
        .collect()
}

fn periodic_flags(periodic: PeriodicBoundary) -> [bool; 3] {
    match periodic {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

fn periodic_quotient_rng(structure: &Structure) -> Result<QuotientGraph> {
    let lattice = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput("periodic replay structure has no lattice".to_string())
    })?;
    let flags = periodic_flags(structure.periodic);
    let mut previous: Option<(BTreeSet<(usize, usize)>, BTreeSet<(usize, [i32; 3])>)> = None;

    for shell in 1..=GRAPH_MAX_IMAGE_SHELL {
        let translations = integer_translations(flags, shell);
        let mut accepted = Vec::new();
        let mut touches_boundary = false;
        for first in 0..structure.natoms {
            let first_position = structure.positions[first].coords;
            for second in 0..structure.natoms {
                for &translation in &translations {
                    if first == second && translation == [0, 0, 0] {
                        continue;
                    }
                    let shift = lattice.vectors
                        * Vector3::new(
                            translation[0] as f64,
                            translation[1] as f64,
                            translation[2] as f64,
                        );
                    let second_position = structure.positions[second].coords + shift;
                    let pair_distance2 = (second_position - first_position).norm_squared();
                    if pair_distance2 <= f64::MIN_POSITIVE {
                        continue;
                    }
                    let mut blocked = false;
                    'witness: for third in 0..structure.natoms {
                        for &witness_translation in &translations {
                            let witness_shift = lattice.vectors
                                * Vector3::new(
                                    witness_translation[0] as f64,
                                    witness_translation[1] as f64,
                                    witness_translation[2] as f64,
                                );
                            let witness = structure.positions[third].coords + witness_shift;
                            if (witness - first_position).norm_squared() < pair_distance2
                                && (witness - second_position).norm_squared() < pair_distance2
                            {
                                blocked = true;
                                break 'witness;
                            }
                        }
                    }
                    if !blocked {
                        if translation
                            .iter()
                            .zip(flags)
                            .any(|(&component, active)| active && component.abs() == shell)
                        {
                            touches_boundary = true;
                        }
                        accepted.push(ImageEdge {
                            first,
                            second,
                            translation,
                        });
                    }
                }
            }
        }

        let mut edges = BTreeSet::new();
        let mut self_images = BTreeSet::new();
        for edge in &accepted {
            if edge.first == edge.second {
                let canonical_translation = canonical_self_translation(edge.translation);
                self_images.insert((edge.first, canonical_translation));
            } else {
                edges.insert((edge.first.min(edge.second), edge.first.max(edge.second)));
            }
        }
        let signature = (edges.clone(), self_images.clone());
        if let Some(previous_signature) = previous.as_ref() {
            if *previous_signature == signature && !touches_boundary {
                let mut degrees = vec![0usize; structure.natoms];
                for &(first, second) in &edges {
                    degrees[first] += 1;
                    degrees[second] += 1;
                }
                return Ok(QuotientGraph {
                    edges: edges.into_iter().collect(),
                    self_images: self_images.into_iter().collect(),
                    degrees,
                    image_shell: shell,
                    accepted_images: accepted.len(),
                });
            }
        }
        previous = Some(signature);
    }

    Err(Error::InvalidInput(format!(
        "{ENV_NAME} periodic image RNG did not stabilize within image shell \
         {GRAPH_MAX_IMAGE_SHELL}; no graph is used"
    )))
}

fn canonical_self_translation(mut translation: [i32; 3]) -> [i32; 3] {
    for component in translation {
        if component < 0 {
            translation = [-translation[0], -translation[1], -translation[2]];
            break;
        }
        if component > 0 {
            break;
        }
    }
    translation
}

fn integer_translations(flags: [bool; 3], shell: i32) -> Vec<[i32; 3]> {
    let xs: Vec<i32> = if flags[0] {
        (-shell..=shell).collect()
    } else {
        vec![0]
    };
    let ys: Vec<i32> = if flags[1] {
        (-shell..=shell).collect()
    } else {
        vec![0]
    };
    let zs: Vec<i32> = if flags[2] {
        (-shell..=shell).collect()
    } else {
        vec![0]
    };
    let mut result = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                result.push([x, y, z]);
            }
        }
    }
    result
}

pub(crate) fn discover_internal_translations(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Vec<TranslationSymmetry>> {
    let lattice = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput("periodic replay structure has no lattice".to_string())
    })?;
    let inverse = lattice.vectors.try_inverse().ok_or_else(|| {
        Error::InvalidInput("periodic replay lattice is singular".to_string())
    })?;
    let flags = periodic_flags(structure.periodic);
    let fractional = structure
        .positions
        .iter()
        .map(|position| {
            let vector = inverse * position.coords;
            [
                wrap_fractional(vector[0], flags[0]),
                wrap_fractional(vector[1], flags[1]),
                wrap_fractional(vector[2], flags[2]),
            ]
        })
        .collect::<Vec<_>>();

    let first_element = structure.elements.first().ok_or_else(|| {
        Error::InvalidInput("periodic replay structure has no atoms".to_string())
    })?;
    let mut candidates = Vec::new();
    for (atom, element) in structure.elements.iter().enumerate() {
        if element == first_element {
            let mut candidate = [0.0; 3];
            for axis in 0..3 {
                candidate[axis] = if flags[axis] {
                    wrap_fractional(fractional[atom][axis] - fractional[0][axis], true)
                } else {
                    0.0
                };
            }
            if !candidates
                .iter()
                .any(|existing: &[f64; 3]| fractional_distance2(*existing, candidate, flags) < FRACTIONAL_MATCH_TOL * FRACTIONAL_MATCH_TOL)
            {
                candidates.push(candidate);
            }
        }
    }

    let domains = atom_domains(basis, structure)?;
    let mut symmetries = Vec::new();
    for candidate in candidates {
        let mut permutation = vec![usize::MAX; structure.natoms];
        let mut used = vec![false; structure.natoms];
        let mut valid = true;
        for atom in 0..structure.natoms {
            let shifted = [
                wrap_fractional(fractional[atom][0] + candidate[0], flags[0]),
                wrap_fractional(fractional[atom][1] + candidate[1], flags[1]),
                wrap_fractional(fractional[atom][2] + candidate[2], flags[2]),
            ];
            let mut matched = None;
            for target in 0..structure.natoms {
                if used[target] || structure.elements[target] != structure.elements[atom] {
                    continue;
                }
                if fractional_distance2(shifted, fractional[target], flags)
                    <= FRACTIONAL_MATCH_TOL * FRACTIONAL_MATCH_TOL
                {
                    matched = Some(target);
                    break;
                }
            }
            let Some(target) = matched else {
                valid = false;
                break;
            };
            if domains[atom].indices.len() != domains[target].indices.len() {
                valid = false;
                break;
            }
            permutation[atom] = target;
            used[target] = true;
        }
        if !valid {
            continue;
        }
        let mut ao_permutation = vec![usize::MAX; basis.nao()];
        for atom in 0..structure.natoms {
            let target = permutation[atom];
            for (local, &ao) in domains[atom].indices.iter().enumerate() {
                ao_permutation[ao] = domains[target].indices[local];
            }
        }
        if ao_permutation.iter().any(|&value| value == usize::MAX) {
            return Err(Error::InvalidInput(
                "periodic replay failed to build an AO translation permutation".to_string(),
            ));
        }
        symmetries.push(TranslationSymmetry {
            fractional: candidate,
            atom_permutation: permutation,
            ao_permutation,
        });
    }
    symmetries.sort_by(|lhs, rhs| {
        lhs.fractional
            .partial_cmp(&rhs.fractional)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if symmetries.is_empty() {
        return Err(Error::InvalidInput(
            "periodic replay failed to retain the identity translation".to_string(),
        ));
    }
    Ok(symmetries)
}

fn wrap_fractional(value: f64, periodic: bool) -> f64 {
    if periodic {
        value.rem_euclid(1.0)
    } else {
        value
    }
}

fn fractional_distance2(first: [f64; 3], second: [f64; 3], flags: [bool; 3]) -> f64 {
    let mut result = 0.0;
    for axis in 0..3 {
        let mut delta = first[axis] - second[axis];
        if flags[axis] {
            delta -= delta.round();
        }
        result += delta * delta;
    }
    result
}

pub(crate) fn maximum_commutator_ratio(
    matrix: &Array2<f64>,
    translations: &[TranslationSymmetry],
) -> f64 {
    let norm = matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm == 0.0 {
        return 0.0;
    }
    translations
        .iter()
        .map(|translation| {
            let mut difference = 0.0;
            for row in 0..matrix.nrows() {
                for col in 0..matrix.ncols() {
                    let delta = matrix[[
                        translation.ao_permutation[row],
                        translation.ao_permutation[col],
                    ]] - matrix[[row, col]];
                    difference += delta * delta;
                }
            }
            difference.sqrt() / norm
        })
        .fold(0.0_f64, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_rank_projector_difference_has_zero_overlap_trace() {
        let overlap = ndarray::array![
            [1.00, 0.08, 0.02, 0.00],
            [0.08, 1.10, 0.04, 0.01],
            [0.02, 0.04, 0.95, 0.06],
            [0.00, 0.01, 0.06, 1.05],
        ];
        let first = ndarray::array![
            [-1.20, 0.15, 0.03, 0.01],
            [0.15, -0.72, 0.09, 0.02],
            [0.03, 0.09, 0.31, 0.11],
            [0.01, 0.02, 0.11, 0.88],
        ];
        let second = ndarray::array![
            [-1.16, 0.14, 0.04, 0.01],
            [0.14, -0.70, 0.10, 0.03],
            [0.04, 0.10, 0.29, 0.12],
            [0.01, 0.03, 0.12, 0.86],
        ];
        let mut solver =
            GeneralizedEigenSolver::new(4, GeneralizedEigenAlgorithm::Sygvd).expect("solver");
        let (e1, c1) = solver.solve(&first, &overlap).expect("first solve");
        let (e2, c2) = solver.solve(&second, &overlap).expect("second solve");
        assert!(e1[1] < e1[2] && e2[1] < e2[2]);
        let mut p1 = Array2::zeros((4, 4));
        let mut p2 = Array2::zeros((4, 4));
        build_projector(&c1, 2, 2.0, &mut p1);
        build_projector(&c2, 2, 2.0, &mut p2);
        let delta = &p2 - &p1;
        let trace = trace_product(&delta, &overlap);
        assert!(trace.abs() < 2.0e-12, "trace={trace:.3e}");
    }

    #[test]
    fn canonical_self_translation_identifies_opposites() {
        assert_eq!(canonical_self_translation([-1, 0, 2]), [1, 0, -2]);
        assert_eq!(canonical_self_translation([0, 2, -1]), [0, 2, -1]);
    }
}
