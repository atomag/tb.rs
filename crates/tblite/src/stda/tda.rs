use algebra::lapack::{eigenvalues_eigenvectors, symmetric_eigenpairs_upper_partial};
use mctc::env::Real;
use mctc::io::{Lattice, PeriodicBoundary, Structure};
use ndarray::{Array1, Array2};

use crate::cutoff::lattice_translations_for_cutoff;
use crate::error::{Error, Result};
use crate::integral::overlap::{overlap_cgto_cartesian, Basis as OverlapBasis, MLAO, MSAO};
use crate::properties::{
    ExcitationMethod, ExcitationRequest, ExcitationSpectrum, ExcitedState, FrequencyPolarizability,
    OrbitalSpin, OrbitalTransition, TransitionResponse, TransitionResponseMethod,
    TransitionResponseRequest,
};

use super::basis::StdaBasis;
use super::ground::{StdaGroundState, StdaOrbitals, StdaSpinState};
use super::parameters::{hardness, EV_PER_HARTREE};

const AX: Real = 0.5;
const SINGLET_K_SCALE: Real = 2.0;
const UNRESTRICTED_K_SCALE: Real = 1.0;
const BETA_J: Real = 4.0;
const ALPHA_K: Real = 2.0;
const K_SHIFT_MAX_EV: Real = 0.5;
const K_SHIFT_WIDTH_EV: Real = 0.10;
const SOMO_SHIFT_MAX_EV: Real = 1.0;
const SOMO_SHIFT_WIDTH_EV: Real = 0.50;
const K_SHIFT_STEEP: i32 = 4;
const SPECTRAL_RANGE_EV: Real = 20.0;
const PT_GATE_HA: Real = 1.0e-4;
const PT_DENOMINATOR_EPS_HA: Real = 1.0e-10;
const RESPONSE_RESONANCE_EPS_HA: Real = 1.0e-10;
const DEGENERATE_ENERGY_TOL_HA: Real = 1.0e-8;
const STD2_RESPONSE_VIRTUAL_GAUGE_RAD: Real = 48.30 * std::f64::consts::PI / 180.0;
const STD2_EV_PER_HARTREE: Real = 27.211_385_050;
const STD2_HARTREE_PER_EV: Real = 0.036_749_320;
const STD2_HARTREE_NM: Real = 45.56335;
const HC_EV_NM: Real = 1239.841_984_332_002_6;
const MAX_TRANSITIONS: usize = 4096;
const FULL_SOLVE_MAX_TRANSITIONS: usize = 256;

#[derive(Debug, Clone, Copy)]
struct Transition {
    spin: Option<SpinChannel>,
    occ: usize,
    virt: usize,
    diagonal_ha: Real,
}

#[derive(Debug)]
struct OpenActiveSpace {
    alpha_occ: Vec<usize>,
    alpha_virt: Vec<usize>,
    beta_occ: Vec<usize>,
    beta_virt: Vec<usize>,
}

#[derive(Debug)]
struct AtomPairCharges {
    mo_to_local: Vec<usize>,
    by_pair: Vec<f32>,
    natoms: usize,
    nlocal: usize,
}

#[derive(Debug)]
struct CartesianAoBasis {
    shell_offsets: Vec<usize>,
    ao_atom: Vec<usize>,
    nao: usize,
}

#[derive(Debug)]
struct TdaChargeContext {
    cart_basis: CartesianAoBasis,
    lowdin: Array2<Real>,
    natoms: usize,
}

#[derive(Debug)]
struct ClosedSpace {
    transitions: Vec<Transition>,
    atom_charges: AtomPairCharges,
    gamma_j: Array2<Real>,
    gamma_k: Array2<Real>,
}

#[derive(Debug)]
struct ClosedTda {
    space: ClosedSpace,
    tda_matrix: Array2<Real>,
}

#[derive(Debug)]
struct ResponseMatrices {
    apb: Vec<f32>,
    amb: Vec<f32>,
    n: usize,
}

#[derive(Debug)]
struct ResponseTables {
    transition_occ: Vec<usize>,
    transition_virt: Vec<usize>,
    transition_qia: Vec<usize>,
    qia: Vec<f32>,
    pia: Vec<f32>,
    pij: Vec<f32>,
    qab: Vec<f32>,
    nvirt: usize,
    natoms: usize,
}

#[derive(Debug)]
struct PackedMoDipoles {
    components: [Vec<Real>; 3],
    nmo: usize,
}

impl AtomPairCharges {
    fn natoms(&self) -> usize {
        self.natoms
    }

    fn nlocal(&self) -> usize {
        self.nlocal
    }

    #[cfg(test)]
    fn get(&self, atom: usize, p: usize, q: usize) -> Real {
        let pair = self.pair_index(p, q);
        self.by_pair[transformed_pair_offset(pair, self.natoms) + atom] as Real
    }

    fn pair_index(&self, p: usize, q: usize) -> usize {
        triangular_pair_index(self.mo_to_local[p], self.mo_to_local[q])
    }

    #[cfg(test)]
    fn stored_pair_count(&self) -> usize {
        if self.natoms == 0 {
            0
        } else {
            self.by_pair.len() / self.natoms
        }
    }

    fn pair_values(&self, pair: usize) -> &[f32] {
        &self.by_pair[transformed_pair_range(pair, self.natoms)]
    }

    #[cfg(test)]
    fn pair_values_for_tests(&self, p: usize, q: usize) -> Vec<Real> {
        let pair = self.pair_index(p, q);
        self.pair_values(pair)
            .iter()
            .map(|&value| value as Real)
            .collect()
    }
}

fn triangular_pair_index(left: usize, right: usize) -> usize {
    let hi = left.max(right);
    let lo = left.min(right);
    hi * (hi + 1) / 2 + lo
}

#[cfg(test)]
fn triangular_eye(n: usize) -> Vec<Real> {
    let mut values = vec![0.0; n * (n + 1) / 2];
    for i in 0..n {
        values[triangular_pair_index(i, i)] = 1.0;
    }
    values
}

#[cfg(test)]
fn atom_pair_charges_from_triangles(
    mo_to_local: Vec<usize>,
    by_atom: Vec<Vec<Real>>,
    nlocal: usize,
) -> AtomPairCharges {
    let natoms = by_atom.len();
    let npairs = active_pair_count(nlocal);
    let mut by_pair = vec![0.0_f32; npairs * natoms];
    for atom in 0..natoms {
        for pair in 0..npairs {
            by_pair[transformed_pair_offset(pair, natoms) + atom] = by_atom[atom][pair] as f32;
        }
    }
    AtomPairCharges {
        mo_to_local,
        by_pair,
        natoms,
        nlocal,
    }
}

fn transformed_pair_offset(pair: usize, natoms: usize) -> usize {
    pair * natoms
}

fn transformed_pair_range(pair: usize, natoms: usize) -> std::ops::Range<usize> {
    let start = transformed_pair_offset(pair, natoms);
    start..start + natoms
}

fn active_pair_count(nlocal: usize) -> usize {
    nlocal * (nlocal + 1) / 2
}

fn packed_upper_len(n: usize) -> usize {
    n * (n + 1) / 2
}

fn packed_upper_index(row: usize, col: usize) -> usize {
    debug_assert!(row <= col);
    col * (col + 1) / 2 + row
}

#[derive(Debug)]
struct PairTransformCache<'a> {
    charges: &'a AtomPairCharges,
    gamma: &'a Array2<Real>,
    transformed: Vec<f32>,
    ready: Vec<bool>,
    natoms: usize,
    computed: usize,
}

impl<'a> PairTransformCache<'a> {
    fn new(charges: &'a AtomPairCharges, gamma: &'a Array2<Real>) -> Self {
        let nlocal = charges.nlocal();
        let natoms = charges.natoms();
        let npairs = active_pair_count(nlocal);
        Self {
            charges,
            gamma,
            transformed: vec![0.0_f32; npairs * natoms],
            ready: vec![false; npairs],
            natoms,
            computed: 0,
        }
    }

    fn ensure(&mut self, p: usize, q: usize) -> usize {
        let pair = self.charges.pair_index(p, q);
        if !self.ready[pair] {
            let start = transformed_pair_offset(pair, self.natoms);
            let charge = self.charges.pair_values(pair);
            for a in 0..self.natoms {
                let mut value = 0.0_f32;
                for (b, &charge_b) in charge.iter().enumerate() {
                    value += (self.gamma[[a, b]] as f32) * charge_b;
                }
                self.transformed[start + a] = value;
            }
            self.ready[pair] = true;
            self.computed += 1;
        }
        pair
    }

    fn values(&self, pair: usize) -> &[f32] {
        &self.transformed[transformed_pair_range(pair, self.natoms)]
    }

    #[cfg(test)]
    fn computed_count(&self) -> usize {
        self.computed
    }
}

impl ResponseTables {
    fn new(
        transitions: &[Transition],
        atom_charges: &AtomPairCharges,
        gamma_j: &Array2<Real>,
        gamma_k: &Array2<Real>,
    ) -> Self {
        let occupied = unique_transition_orbitals(transitions, |transition| transition.occ);
        let virtuals = unique_transition_orbitals(transitions, |transition| transition.virt);
        let nmo = atom_charges.mo_to_local.len();
        let occ_to_local = orbital_index_map(nmo, &occupied);
        let virt_to_local = orbital_index_map(nmo, &virtuals);
        let nocc = occupied.len();
        let nvirt = virtuals.len();
        let natoms = atom_charges.natoms();

        let mut qia = vec![0.0_f32; nocc * nvirt * natoms];
        let mut pia = vec![0.0_f32; nocc * nvirt * natoms];
        for (occ_local, &occ) in occupied.iter().enumerate() {
            for (virt_local, &virt) in virtuals.iter().enumerate() {
                let slot = rectangular_pair_index(occ_local, virt_local, nvirt);
                let raw = atom_charges.pair_values(atom_charges.pair_index(occ, virt));
                qia[transformed_pair_range(slot, natoms)].copy_from_slice(raw);
                gamma_transform(gamma_k, raw, &mut pia[transformed_pair_range(slot, natoms)]);
            }
        }

        let mut pij = vec![0.0_f32; packed_upper_len(nocc) * natoms];
        for left in 0..nocc {
            for right in 0..=left {
                let slot = triangular_pair_index(left, right);
                let raw = atom_charges
                    .pair_values(atom_charges.pair_index(occupied[left], occupied[right]));
                gamma_transform(gamma_j, raw, &mut pij[transformed_pair_range(slot, natoms)]);
            }
        }

        let mut qab = vec![0.0_f32; packed_upper_len(nvirt) * natoms];
        for left in 0..nvirt {
            for right in 0..=left {
                let slot = triangular_pair_index(left, right);
                let raw = atom_charges
                    .pair_values(atom_charges.pair_index(virtuals[left], virtuals[right]));
                qab[transformed_pair_range(slot, natoms)].copy_from_slice(raw);
            }
        }

        let mut transition_occ = Vec::with_capacity(transitions.len());
        let mut transition_virt = Vec::with_capacity(transitions.len());
        let mut transition_qia = Vec::with_capacity(transitions.len());
        for transition in transitions {
            let occ = occ_to_local[transition.occ];
            let virt = virt_to_local[transition.virt];
            transition_occ.push(occ);
            transition_virt.push(virt);
            transition_qia.push(rectangular_pair_index(occ, virt, nvirt));
        }

        Self {
            transition_occ,
            transition_virt,
            transition_qia,
            qia,
            pia,
            pij,
            qab,
            nvirt,
            natoms,
        }
    }

    fn direct(&self, left: usize, right: usize) -> f32 {
        // Keep the pre-refactor scalar contraction order; changing sides is mathematically
        // equivalent for symmetric gamma but moves f32 near-resonant response parity.
        dot_f32(
            self.qia_slot_values(self.transition_qia[left]),
            self.pia_slot_values(self.transition_qia[right]),
        )
    }

    fn exchange(&self, left: usize, right: usize) -> f32 {
        let left_slot = rectangular_pair_index(
            self.transition_occ[left],
            self.transition_virt[right],
            self.nvirt,
        );
        let right_slot = rectangular_pair_index(
            self.transition_occ[right],
            self.transition_virt[left],
            self.nvirt,
        );
        dot_f32(
            self.qia_slot_values(left_slot),
            self.pia_slot_values(right_slot),
        )
    }

    fn coulomb(&self, left: usize, right: usize) -> f32 {
        let occ_slot = triangular_pair_index(self.transition_occ[left], self.transition_occ[right]);
        let virt_slot =
            triangular_pair_index(self.transition_virt[left], self.transition_virt[right]);
        dot_f32(
            &self.pij[transformed_pair_range(occ_slot, self.natoms)],
            &self.qab[transformed_pair_range(virt_slot, self.natoms)],
        )
    }

    fn qia_slot_values(&self, slot: usize) -> &[f32] {
        &self.qia[transformed_pair_range(slot, self.natoms)]
    }

    fn pia_slot_values(&self, slot: usize) -> &[f32] {
        &self.pia[transformed_pair_range(slot, self.natoms)]
    }
}

impl PackedMoDipoles {
    fn new(coeff: &Array2<Real>, dipole_integrals: &[Array2<Real>; 3]) -> Self {
        Self {
            components: [
                packed_mo_operator(coeff, &dipole_integrals[0]),
                packed_mo_operator(coeff, &dipole_integrals[1]),
                packed_mo_operator(coeff, &dipole_integrals[2]),
            ],
            nmo: coeff.ncols(),
        }
    }

    fn get(&self, dim: usize, left: usize, right: usize) -> Real {
        debug_assert!(dim < 3);
        debug_assert!(left < self.nmo && right < self.nmo);
        let row = left.min(right);
        let col = left.max(right);
        self.components[dim][packed_upper_index(row, col)]
    }
}

fn unique_transition_orbitals(
    transitions: &[Transition],
    pick: impl Fn(Transition) -> usize,
) -> Vec<usize> {
    let mut orbitals = transitions
        .iter()
        .map(|&transition| pick(transition))
        .collect::<Vec<_>>();
    orbitals.sort_unstable();
    orbitals.dedup();
    orbitals
}

fn orbital_index_map(nmo: usize, orbitals: &[usize]) -> Vec<usize> {
    let mut map = vec![usize::MAX; nmo];
    for (local, &orbital) in orbitals.iter().enumerate() {
        map[orbital] = local;
    }
    map
}

fn rectangular_pair_index(row: usize, col: usize, ncols: usize) -> usize {
    row * ncols + col
}

fn gamma_transform(gamma: &Array2<Real>, values: &[f32], out: &mut [f32]) {
    let natoms = values.len();
    assert_eq!(gamma.nrows(), natoms);
    assert_eq!(gamma.ncols(), natoms);
    assert_eq!(out.len(), natoms);
    for atom in 0..natoms {
        let mut value = 0.0_f32;
        for (other, &charge) in values.iter().enumerate() {
            value += (gamma[[atom, other]] as f32) * charge;
        }
        out[atom] = value;
    }
}

fn packed_mo_operator(coeff: &Array2<Real>, operator: &Array2<Real>) -> Vec<Real> {
    let nao = coeff.nrows();
    let nmo = coeff.ncols();
    assert_eq!(operator.nrows(), nao);
    assert_eq!(operator.ncols(), nao);

    let mut operator_coeff = vec![0.0; nao * nmo];
    for mu in 0..nao {
        let row = mu * nmo;
        for nu in 0..nao {
            let value = operator[[mu, nu]];
            for mo in 0..nmo {
                operator_coeff[row + mo] += value * coeff[[nu, mo]];
            }
        }
    }

    let mut packed = vec![0.0; packed_upper_len(nmo)];
    for col in 0..nmo {
        for row in 0..=col {
            let mut value = 0.0;
            for mu in 0..nao {
                value += coeff[[mu, row]] * operator_coeff[mu * nmo + col];
            }
            packed[packed_upper_index(row, col)] = value;
        }
    }
    packed
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpinChannel {
    Alpha,
    Beta,
}

impl From<SpinChannel> for OrbitalSpin {
    fn from(value: SpinChannel) -> Self {
        match value {
            SpinChannel::Alpha => Self::Alpha,
            SpinChannel::Beta => Self::Beta,
        }
    }
}

pub(crate) fn compute_spectrum(
    structure: &Structure,
    ground: &StdaGroundState,
    request: ExcitationRequest,
) -> Result<ExcitationSpectrum> {
    match &ground.orbitals {
        StdaSpinState::Closed(orbitals) => {
            compute_closed_spectrum(structure, ground, orbitals, request)
        }
        StdaSpinState::Open { alpha, beta, nuhf } => {
            compute_open_spectrum(structure, ground, alpha, beta, *nuhf, request)
        }
    }
}

pub(crate) fn compute_transition_response(
    structure: &Structure,
    ground: &StdaGroundState,
    request: TransitionResponseRequest,
) -> Result<TransitionResponse> {
    match request.method {
        TransitionResponseMethod::StdaXtbSos => compute_sos_response(structure, ground, request),
        TransitionResponseMethod::StdaXtbLinearResponse => {
            compute_linear_response(structure, ground, request)
        }
    }
}

fn compute_closed_spectrum(
    structure: &Structure,
    ground: &StdaGroundState,
    orbitals: &StdaOrbitals,
    request: ExcitationRequest,
) -> Result<ExcitationSpectrum> {
    let problem = closed_tda(structure, ground, orbitals, request.nstates)?;
    let (values, vectors) = solve_tda_roots(&problem.tda_matrix, request.nstates, "sTDA TDA")?;

    let states = closed_states_from_eigenpairs(
        request,
        &problem.space.transitions,
        &values,
        &vectors,
        orbitals,
        &ground.dipole,
    )?;

    Ok(ExcitationSpectrum {
        method: ExcitationMethod::StdaXtb,
        states,
    })
}

fn closed_space(
    structure: &Structure,
    ground: &StdaGroundState,
    orbitals: &StdaOrbitals,
    nstates: usize,
) -> Result<ClosedSpace> {
    let (space, ()) = build_closed_space(structure, ground, orbitals, nstates, |_, _, _, _| ())?;
    Ok(space)
}

fn closed_tda(
    structure: &Structure,
    ground: &StdaGroundState,
    orbitals: &StdaOrbitals,
    nstates: usize,
) -> Result<ClosedTda> {
    let (space, tda_matrix) = build_closed_space(
        structure,
        ground,
        orbitals,
        nstates,
        |transitions, atom_charges, gamma_j_cache, gamma_k_cache| {
            closed_tda_matrix(transitions, atom_charges, gamma_j_cache, gamma_k_cache)
        },
    )?;

    Ok(ClosedTda { space, tda_matrix })
}

fn build_closed_space<R>(
    structure: &Structure,
    ground: &StdaGroundState,
    orbitals: &StdaOrbitals,
    nstates: usize,
    finish: impl FnOnce(
        &[Transition],
        &AtomPairCharges,
        &mut PairTransformCache<'_>,
        &mut PairTransformCache<'_>,
    ) -> R,
) -> Result<(ClosedSpace, R)> {
    let (occ_min_ha, virt_max_ha) = active_energy_window(&[orbitals])?;
    let occupied = active_occupied_indices(orbitals, occ_min_ha);
    let virtuals = active_virtual_indices(orbitals, virt_max_ha);
    if occupied.is_empty() || virtuals.is_empty() {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB needs at least one occupied and one virtual orbital".to_string(),
        ));
    }

    let active_indices = merged_indices(&[&occupied, &virtuals]);
    let charge_context = tda_charge_context(&ground.basis, structure)?;
    let atom_charges =
        tda_atom_pair_charges(&charge_context, &ground.basis, orbitals, &active_indices)?;
    let gamma_j = response_gamma(structure, AX, BETA_J)?;
    let gamma_k = response_gamma(structure, 1.0, ALPHA_K)?;
    let (candidates, extra) = {
        let mut gamma_j_cache = PairTransformCache::new(&atom_charges, &gamma_j);
        let mut gamma_k_cache = PairTransformCache::new(&atom_charges, &gamma_k);
        let candidates = selected_closed_transitions(
            &occupied,
            &virtuals,
            orbitals,
            &atom_charges,
            &mut gamma_j_cache,
            &mut gamma_k_cache,
            nstates,
        )?;
        let extra = finish(
            &candidates,
            &atom_charges,
            &mut gamma_j_cache,
            &mut gamma_k_cache,
        );
        (candidates, extra)
    };

    Ok((
        ClosedSpace {
            transitions: candidates,
            atom_charges,
            gamma_j,
            gamma_k,
        },
        extra,
    ))
}

fn compute_open_spectrum(
    structure: &Structure,
    ground: &StdaGroundState,
    alpha: &StdaOrbitals,
    beta: &StdaOrbitals,
    nuhf: usize,
    request: ExcitationRequest,
) -> Result<ExcitationSpectrum> {
    let active = open_active_space(alpha, beta)?;
    if (active.alpha_occ.is_empty() || active.alpha_virt.is_empty())
        && (active.beta_occ.is_empty() || active.beta_virt.is_empty())
    {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB needs at least one occupied and one virtual orbital".to_string(),
        ));
    }

    let alpha_indices = merged_indices(&[&active.alpha_occ, &active.alpha_virt]);
    let beta_indices = merged_indices(&[&active.beta_occ, &active.beta_virt]);
    let charge_context = tda_charge_context(&ground.basis, structure)?;
    let alpha_charges =
        tda_atom_pair_charges(&charge_context, &ground.basis, alpha, &alpha_indices)?;
    let beta_charges = tda_atom_pair_charges(&charge_context, &ground.basis, beta, &beta_indices)?;
    let gamma_j = response_gamma(structure, AX, BETA_J)?;
    let gamma_k = response_gamma(structure, 1.0, ALPHA_K)?;
    let mut alpha_j_cache = PairTransformCache::new(&alpha_charges, &gamma_j);
    let mut alpha_k_cache = PairTransformCache::new(&alpha_charges, &gamma_k);
    let mut beta_j_cache = PairTransformCache::new(&beta_charges, &gamma_j);
    let mut beta_k_cache = PairTransformCache::new(&beta_charges, &gamma_k);
    let candidates = selected_open_transitions(
        alpha,
        beta,
        &active,
        nuhf,
        &alpha_charges,
        &beta_charges,
        &mut alpha_j_cache,
        &mut alpha_k_cache,
        &mut beta_j_cache,
        &mut beta_k_cache,
        request.nstates,
    )?;
    let matrix = open_tda_matrix(
        &candidates,
        &alpha_charges,
        &beta_charges,
        &mut alpha_j_cache,
        &mut alpha_k_cache,
        &mut beta_j_cache,
        &mut beta_k_cache,
    );
    let (values, vectors) = solve_tda_roots(&matrix, request.nstates, "sTDA open-shell TDA")?;
    let states = open_states_from_eigenpairs(
        request,
        &candidates,
        &values,
        &vectors,
        alpha,
        beta,
        &ground.dipole,
    )?;

    Ok(ExcitationSpectrum {
        method: ExcitationMethod::StdaXtb,
        states,
    })
}

fn compute_sos_response(
    structure: &Structure,
    ground: &StdaGroundState,
    request: TransitionResponseRequest,
) -> Result<TransitionResponse> {
    let frequencies_ev = request.frequencies_ev;
    let nstates = request.nstates;
    let spectrum = compute_spectrum(
        structure,
        ground,
        ExcitationRequest {
            method: ExcitationMethod::StdaXtb,
            nstates,
            include_transition_vectors: true,
        },
    )?;
    let tensors_au = frequencies_ev
        .iter()
        .map(|&frequency| sos_response_tensor(&spectrum, frequency))
        .collect::<Result<Vec<_>>>()?;

    Ok(TransitionResponse {
        method: TransitionResponseMethod::StdaXtbSos,
        frequencies_ev,
        tensors_au,
        nstates,
    })
}

fn compute_linear_response(
    structure: &Structure,
    ground: &StdaGroundState,
    request: TransitionResponseRequest,
) -> Result<TransitionResponse> {
    let StdaSpinState::Closed(orbitals) = &ground.orbitals else {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB linear response is currently closed-shell only; unrestricted std2 parity is not mapped"
                .to_string(),
        ));
    };

    let frequencies_ev = request.frequencies_ev;
    let nstates = request.nstates;
    let orbitals = std2_response_orbitals(orbitals);
    let problem = closed_space(structure, ground, &orbitals, nstates)?;
    let response_matrices = closed_response_matrices(
        &problem.transitions,
        &problem.atom_charges,
        &problem.gamma_j,
        &problem.gamma_k,
    );
    let transition_dipoles =
        closed_transition_dipoles(&problem.transitions, &orbitals, &ground.dipole);
    let tensors_au =
        linear_response_tensors(&response_matrices, &transition_dipoles, &frequencies_ev)?;

    Ok(TransitionResponse {
        method: TransitionResponseMethod::StdaXtbLinearResponse,
        frequencies_ev,
        tensors_au,
        nstates,
    })
}

fn std2_response_orbitals(orbitals: &StdaOrbitals) -> StdaOrbitals {
    let mut out = orbitals.clone();
    let mut start = 0;
    while start < out.energies_ha.len() {
        let mut end = start + 1;
        while end < out.energies_ha.len()
            && (out.energies_ha[end] - out.energies_ha[start]).abs() <= DEGENERATE_ENERGY_TOL_HA
        {
            end += 1;
        }
        if end - start == 2 {
            let occ = out.occ[start] + out.occ[start + 1];
            // std2's response matrices are gauge-sensitive for exact 2D virtual degeneracies.
            // Use the fixed virtual-pair gauge that matches the cached xtb4stda/std2 convention.
            let angle = if occ < 0.01 {
                STD2_RESPONSE_VIRTUAL_GAUGE_RAD
            } else {
                0.0
            };
            let c = angle.cos();
            let s = angle.sin();
            let first = start;
            let second = start + 1;
            for row in 0..out.coeff.nrows() {
                let a = out.coeff[[row, first]];
                let b = out.coeff[[row, second]];
                out.coeff[[row, first]] = c * a + s * b;
                out.coeff[[row, second]] = -s * a + c * b;
            }
        }
        start = end;
    }
    out
}

fn sos_response_tensor(
    spectrum: &ExcitationSpectrum,
    frequency_ev: Real,
) -> Result<FrequencyPolarizability> {
    let omega = frequency_ev / EV_PER_HARTREE;
    let mut tensor = [[0.0; 3]; 3];
    for state in &spectrum.states {
        let energy = state.energy_ev / EV_PER_HARTREE;
        let denom = energy * energy - omega * omega;
        if denom.abs() <= RESPONSE_RESONANCE_EPS_HA {
            return Err(Error::Numerical(format!(
                "sTDA-xTB SOS response frequency {frequency_ev} eV is resonant with state at {} eV",
                state.energy_ev
            )));
        }
        let dipole = state.transition_dipole_au.ok_or_else(|| {
            Error::Numerical("sTDA-xTB SOS response requires transition dipoles".to_string())
        })?;
        let scale = 2.0 * energy / denom;
        for row in 0..3 {
            for col in 0..3 {
                tensor[row][col] += scale * dipole[row] * dipole[col];
            }
        }
    }
    Ok(FrequencyPolarizability::from_tensor(frequency_ev, tensor))
}

fn closed_response_matrices(
    transitions: &[Transition],
    atom_charges: &AtomPairCharges,
    gamma_j: &Array2<Real>,
    gamma_k: &Array2<Real>,
) -> ResponseMatrices {
    let n = transitions.len();
    let mut apb = vec![0.0_f32; packed_upper_len(n)];
    let mut amb = vec![0.0_f32; packed_upper_len(n)];
    let intermediates = ResponseTables::new(transitions, atom_charges, gamma_j, gamma_k);

    for row in 0..n {
        let left = transitions[row];
        let direct = intermediates.direct(row, row);
        let diagonal = left.diagonal_ha as f32;
        let ak = SINGLET_K_SCALE as f32;
        let ax = AX as f32;
        let diag = packed_upper_index(row, row);
        amb[diag] = diagonal - ak * direct + ax * direct;
        apb[diag] = diagonal - ax * direct + ak * direct;

        for col in 0..row {
            let direct = intermediates.direct(row, col);
            let exchange = intermediates.exchange(row, col);
            let coulomb = intermediates.coulomb(row, col);
            let apb_value = 2.0_f32 * ak * direct - ax * exchange - coulomb;
            let amb_value = ax * exchange - coulomb;
            let idx = packed_upper_index(col, row);
            apb[idx] = apb_value;
            amb[idx] = amb_value;
        }
    }

    ResponseMatrices { apb, amb, n }
}

fn linear_response_tensors(
    matrices: &ResponseMatrices,
    transition_dipoles: &[[Real; 3]],
    frequencies_ev: &[Real],
) -> Result<Vec<FrequencyPolarizability>> {
    let n = matrices.n;
    if matrices.apb.len() != packed_upper_len(n)
        || matrices.amb.len() != packed_upper_len(n)
        || transition_dipoles.len() != n
    {
        return Err(Error::InvalidInput(
            "sTDA-xTB linear response matrix dimensions are inconsistent".to_string(),
        ));
    }

    let inv_amb = frequencies_ev
        .iter()
        .any(|&frequency| frequency != 0.0)
        .then(|| invert_packed_upper_f32(&matrices.amb, n, "sTDA linear response A-B"))
        .transpose()?;
    let mut rhs = Array2::zeros((n, 3));
    for (idx, dipole) in transition_dipoles.iter().enumerate() {
        rhs[[idx, 0]] = (-2.0 * dipole[0]) as f32;
        rhs[[idx, 1]] = (-2.0 * dipole[1]) as f32;
        rhs[[idx, 2]] = (-2.0 * dipole[2]) as f32;
    }
    let mut tensors = Vec::with_capacity(frequencies_ev.len());
    for &frequency_ev in frequencies_ev {
        let omega = std2_response_omega_ha(frequency_ev);
        let omega2 = omega * omega;
        let xpy = if omega2 == 0.0 {
            solve_packed_upper_f32(&matrices.apb, n, &rhs, "sTDA linear response")?
        } else {
            let inv_amb = inv_amb
                .as_ref()
                .expect("non-zero sTDA response frequencies need A-B inverse");
            let mut response_matrix = matrices.apb.clone();
            for (value, &inverse) in response_matrix.iter_mut().zip(inv_amb) {
                *value -= omega2 * inverse;
            }
            solve_packed_upper_f32_owned(response_matrix, n, &rhs, "sTDA linear response")?
        };
        let mut tensor = [[0.0_f32; 3]; 3];
        for idx in 0..n {
            let dipole = transition_dipoles[idx];
            for row in 0..3 {
                for col in row..3 {
                    tensor[row][col] = (tensor[row][col] as Real
                        - 2.0 * dipole[row] * xpy[[idx, col]] as Real)
                        as f32;
                }
            }
        }
        for row in 1..3 {
            for col in 0..row {
                tensor[row][col] = tensor[col][row];
            }
        }
        tensors.push(FrequencyPolarizability::from_tensor(
            frequency_ev,
            tensor.map(|row| row.map(|value| value as Real)),
        ));
    }

    Ok(tensors)
}

fn std2_response_omega_ha(frequency_ev: Real) -> f32 {
    (frequency_ev * STD2_HARTREE_NM / HC_EV_NM) as f32
}

fn invert_packed_upper_f32(matrix: &[f32], n: usize, context: &str) -> Result<Vec<f32>> {
    let (mut factors, pivot) = ssptrf_upper_f32(matrix, n)
        .map_err(|err| Error::Linalg(format!("{context} factorization failed: {err}")))?;
    ssptri_upper_f32(&mut factors, n, &pivot)
        .map_err(|err| Error::Linalg(format!("{context} inverse failed: {err}")))?;
    Ok(factors)
}

fn solve_packed_upper_f32(
    matrix: &[f32],
    n: usize,
    rhs: &Array2<f32>,
    context: &str,
) -> Result<Array2<f32>> {
    let (factors, pivot) = ssptrf_upper_f32(matrix, n)
        .map_err(|err| Error::Linalg(format!("{context} factorization failed: {err}")))?;
    ssptrs_upper_f32(&factors, n, &pivot, rhs)
        .map_err(|err| Error::Linalg(format!("{context} solve failed: {err}")))
}

fn solve_packed_upper_f32_owned(
    matrix: Vec<f32>,
    n: usize,
    rhs: &Array2<f32>,
    context: &str,
) -> Result<Array2<f32>> {
    let (factors, pivot) = ssptrf_upper_f32_owned(matrix, n)
        .map_err(|err| Error::Linalg(format!("{context} factorization failed: {err}")))?;
    ssptrs_upper_f32(&factors, n, &pivot, rhs)
        .map_err(|err| Error::Linalg(format!("{context} solve failed: {err}")))
}

fn isamax_1(values: &[f32], start: usize, n: usize) -> usize {
    debug_assert!(start >= 1);
    debug_assert!(start - 1 + n <= values.len());
    let mut best = 1usize;
    let mut best_abs = values[start - 1].abs();
    for offset in 2..=n {
        let value = values[start + offset - 2].abs();
        if value > best_abs {
            best = offset;
            best_abs = value;
        }
    }
    best
}

fn swap_ap_segments(ap: &mut [f32], start_a: usize, start_b: usize, n: usize) {
    for offset in 0..n {
        ap.swap(start_a - 1 + offset, start_b - 1 + offset);
    }
}

fn scale_ap_segment(ap: &mut [f32], start: usize, n: usize, scale: f32) {
    if scale == 1.0 || n == 0 {
        return;
    }
    for value in &mut ap[start - 1..start - 1 + n] {
        *value *= scale;
    }
}

fn sspr_upper_prefix(ap: &mut [f32], n: usize, alpha: f32, x_start: usize) {
    let x_base = x_start - 1;
    debug_assert!(x_base >= packed_upper_len(n));
    debug_assert!(x_base + n <= ap.len());
    let (matrix, x_tail) = ap.split_at_mut(x_base);
    let x = &x_tail[..n];
    let mut col_start = 0usize;
    for col in 0..n {
        let x_col = x[col];
        if x_col != 0.0 {
            let temp = alpha * x_col;
            let column = &mut matrix[col_start..col_start + col + 1];
            for (value, &x_row) in column.iter_mut().zip(&x[..col + 1]) {
                *value += x_row * temp;
            }
        }
        col_start += col + 1;
    }
}

fn ssptrf_upper_f32(matrix: &[f32], n: usize) -> Result<(Vec<f32>, Vec<i32>)> {
    ssptrf_upper_f32_owned(matrix.to_vec(), n)
}

fn ssptrf_upper_f32_owned(mut ap: Vec<f32>, n: usize) -> Result<(Vec<f32>, Vec<i32>)> {
    if ap.len() != packed_upper_len(n) {
        return Err(Error::InvalidInput(
            "ssptrf: packed matrix length does not match dimension".to_string(),
        ));
    }
    let mut ipiv = vec![0_i32; n];
    let alpha = (1.0_f32 + 17.0_f32.sqrt()) / 8.0_f32;
    if n == 0 {
        return Ok((ap, ipiv));
    }

    let mut info = 0usize;
    let mut k = n;
    let mut kc = (n - 1) * n / 2 + 1;
    while k >= 1 {
        let mut knc = kc;
        let mut kstep = 1usize;
        let absakk = ap[kc + k - 2].abs();
        let (imax, colmax) = if k > 1 {
            let imax = isamax_1(&ap, kc, k - 1);
            (imax, ap[kc + imax - 2].abs())
        } else {
            (1, 0.0_f32)
        };

        let kp;
        if absakk.max(colmax) == 0.0 {
            if info == 0 {
                info = k;
            }
            kp = k;
        } else if absakk >= alpha * colmax {
            kp = k;
        } else {
            let mut rowmax = 0.0_f32;
            let mut kx = imax * (imax + 1) / 2 + imax;
            for j in (imax + 1)..=k {
                let value = ap[kx - 1].abs();
                if value > rowmax {
                    rowmax = value;
                }
                kx += j;
            }
            let kpc = (imax - 1) * imax / 2 + 1;
            if imax > 1 {
                let jmax = isamax_1(&ap, kpc, imax - 1);
                rowmax = rowmax.max(ap[kpc + jmax - 2].abs());
            }

            if absakk >= alpha * colmax * (colmax / rowmax) {
                kp = k;
            } else if ap[kpc + imax - 2].abs() >= alpha * rowmax {
                kp = imax;
            } else {
                kp = imax;
                kstep = 2;
            }
        }

        let kk = k - kstep + 1;
        if kstep == 2 {
            knc = knc - k + 1;
        }
        if kp != kk {
            let kpc = (kp - 1) * kp / 2 + 1;
            swap_ap_segments(&mut ap, knc, kpc, kp - 1);
            let mut kx = kpc + kp - 1;
            for j in (kp + 1)..kk {
                kx += j - 1;
                ap.swap(knc + j - 2, kx - 1);
            }
            ap.swap(knc + kk - 2, kpc + kp - 2);
            if kstep == 2 {
                ap.swap(kc + k - 3, kc + kp - 2);
            }
        }

        if kstep == 1 {
            let diag = ap[kc + k - 2];
            if diag != 0.0 {
                let r1 = 1.0_f32 / diag;
                sspr_upper_prefix(&mut ap, k - 1, -r1, kc);
                scale_ap_segment(&mut ap, kc, k - 1, r1);
            }
        } else if k > 2 {
            let k_col = kc - 1;
            let km1_col = k_col - (k - 1);
            let (prefix, columns) = ap.split_at_mut(km1_col);
            let (col_km1, col_k_and_tail) = columns.split_at_mut(k - 1);
            let col_k = &mut col_k_and_tail[..k];
            let mut d12 = col_k[k - 2];
            let d22 = col_km1[k - 2] / d12;
            let d11 = col_k[k - 1] / d12;
            let t = 1.0_f32 / (d11 * d22 - 1.0_f32);
            d12 = t / d12;

            for j in (1..=(k - 2)).rev() {
                let j_col = (j - 1) * j / 2;
                let j_idx = j - 1;
                let wkm1 = d12 * (d11 * col_km1[j_idx] - col_k[j_idx]);
                let wk = d12 * (d22 * col_k[j_idx] - col_km1[j_idx]);
                for i in (1..=j).rev() {
                    let i_idx = i - 1;
                    prefix[j_col + i_idx] -= col_k[i_idx] * wk + col_km1[i_idx] * wkm1;
                }
                col_k[j_idx] = wk;
                col_km1[j_idx] = wkm1;
            }
        }

        if kstep == 1 {
            ipiv[k - 1] = kp as i32;
        } else {
            ipiv[k - 1] = -(kp as i32);
            ipiv[k - 2] = -(kp as i32);
        }

        if k <= kstep {
            break;
        }
        k -= kstep;
        kc = knc - k;
    }

    if info != 0 {
        return Err(Error::Numerical(format!(
            "ssptrf: zero diagonal block at {info}"
        )));
    }
    Ok((ap, ipiv))
}

fn swap_rhs_rows(rhs: &mut Array2<f32>, left: usize, right: usize) {
    if left == right {
        return;
    }
    let nrhs = rhs.ncols();
    for col in 0..nrhs {
        rhs.swap((left - 1, col), (right - 1, col));
    }
}

fn ssptrs_upper_f32(ap: &[f32], n: usize, ipiv: &[i32], rhs: &Array2<f32>) -> Result<Array2<f32>> {
    if ap.len() != packed_upper_len(n) || ipiv.len() != n || rhs.nrows() != n {
        return Err(Error::InvalidInput(
            "ssptrs: inconsistent packed solve dimensions".to_string(),
        ));
    }
    let nrhs = rhs.ncols();
    let mut b = rhs.to_owned();
    if n == 0 || nrhs == 0 {
        return Ok(b);
    }

    let mut k = n;
    let mut kc = n * (n + 1) / 2 + 1;
    while k >= 1 {
        kc -= k;
        if ipiv[k - 1] > 0 {
            let kp = ipiv[k - 1] as usize;
            swap_rhs_rows(&mut b, k, kp);
            for row in 1..k {
                let factor = ap[kc + row - 2];
                if factor != 0.0 {
                    for col in 0..nrhs {
                        b[[row - 1, col]] -= factor * b[[k - 1, col]];
                    }
                }
            }
            let scale = 1.0_f32 / ap[kc + k - 2];
            for col in 0..nrhs {
                b[[k - 1, col]] *= scale;
            }
            k -= 1;
        } else {
            let kp = (-ipiv[k - 1]) as usize;
            swap_rhs_rows(&mut b, k - 1, kp);
            for row in 1..=(k - 2) {
                let factor_k = ap[kc + row - 2];
                let factor_km1 = ap[kc - (k - 1) + row - 2];
                if factor_k != 0.0 || factor_km1 != 0.0 {
                    for col in 0..nrhs {
                        b[[row - 1, col]] -=
                            factor_k * b[[k - 1, col]] + factor_km1 * b[[k - 2, col]];
                    }
                }
            }

            let akm1k = ap[kc + k - 3];
            let akm1 = ap[kc - 2] / akm1k;
            let ak = ap[kc + k - 2] / akm1k;
            let denom = akm1 * ak - 1.0_f32;
            for col in 0..nrhs {
                let bkm1 = b[[k - 2, col]] / akm1k;
                let bk = b[[k - 1, col]] / akm1k;
                b[[k - 2, col]] = (ak * bkm1 - bk) / denom;
                b[[k - 1, col]] = (akm1 * bk - bkm1) / denom;
            }
            kc = kc - k + 1;
            k -= 2;
        }
    }

    k = 1;
    kc = 1;
    while k <= n {
        if ipiv[k - 1] > 0 {
            for col in 0..nrhs {
                let mut value = b[[k - 1, col]];
                for row in 1..k {
                    value -= b[[row - 1, col]] * ap[kc + row - 2];
                }
                b[[k - 1, col]] = value;
            }
            let kp = ipiv[k - 1] as usize;
            swap_rhs_rows(&mut b, k, kp);
            kc += k;
            k += 1;
        } else {
            for col in 0..nrhs {
                let mut value_k = b[[k - 1, col]];
                let mut value_kp1 = b[[k, col]];
                for row in 1..k {
                    value_k -= b[[row - 1, col]] * ap[kc + row - 2];
                    value_kp1 -= b[[row - 1, col]] * ap[kc + k + row - 2];
                }
                b[[k - 1, col]] = value_k;
                b[[k, col]] = value_kp1;
            }
            let kp = (-ipiv[k - 1]) as usize;
            swap_rhs_rows(&mut b, k, kp);
            kc += 2 * k + 1;
            k += 2;
        }
    }

    Ok(b)
}

fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    let mut sum = 0.0_f32;
    for (&left, &right) in left.iter().zip(right) {
        sum += left * right;
    }
    sum
}

fn spmv_upper_prefix_to_column(ap: &mut [f32], n: usize, x: &[f32], output_start: usize) -> f32 {
    debug_assert!(x.len() >= n);
    let prefix_len = packed_upper_len(n);
    debug_assert!(output_start >= prefix_len);
    debug_assert!(output_start + n <= ap.len());
    let (matrix_prefix, output) = ap.split_at_mut(output_start);
    let matrix = &matrix_prefix[..prefix_len];
    let y = &mut output[..n];
    let mut col_start = 0usize;
    for col in 0..n {
        let x_col = x[col];
        let column = &matrix[col_start..col_start + col + 1];
        let mut temp = 0.0_f32;
        for ((y_row, &value), &x_row) in y[..col].iter_mut().zip(&column[..col]).zip(&x[..col]) {
            *y_row -= value * x_col;
            temp += value * x_row;
        }
        y[col] = -(column[col] * x_col + temp);
        col_start += col + 1;
    }
    dot_f32(&x[..n], y)
}

fn ssptri_upper_f32(ap: &mut [f32], n: usize, ipiv: &[i32]) -> Result<()> {
    if ap.len() != packed_upper_len(n) || ipiv.len() != n {
        return Err(Error::InvalidInput(
            "ssptri: inconsistent packed inverse dimensions".to_string(),
        ));
    }
    if n == 0 {
        return Ok(());
    }

    let mut kp = n * (n + 1) / 2;
    for info in (1..=n).rev() {
        if ipiv[info - 1] > 0 && ap[kp - 1] == 0.0 {
            return Err(Error::Numerical(format!(
                "ssptri: zero diagonal block at {info}"
            )));
        }
        kp -= info;
    }

    let mut work = vec![0.0_f32; n];
    let mut k = 1usize;
    let mut kc = 1usize;
    while k <= n {
        let mut kcnext = kc + k;
        let kstep;
        if ipiv[k - 1] > 0 {
            ap[kc + k - 2] = 1.0_f32 / ap[kc + k - 2];
            if k > 1 {
                work[..k - 1].copy_from_slice(&ap[kc - 1..kc + k - 2]);
                let dot = spmv_upper_prefix_to_column(ap, k - 1, &work[..k - 1], kc - 1);
                ap[kc + k - 2] -= dot;
            }
            kstep = 1;
        } else {
            let t = ap[kcnext + k - 2].abs();
            let ak = ap[kc + k - 2] / t;
            let akp1 = ap[kcnext + k - 1] / t;
            let akkp1 = ap[kcnext + k - 2] / t;
            let d = t * (ak * akp1 - 1.0_f32);
            ap[kc + k - 2] = akp1 / d;
            ap[kcnext + k - 1] = ak / d;
            ap[kcnext + k - 2] = -akkp1 / d;

            if k > 1 {
                work[..k - 1].copy_from_slice(&ap[kc - 1..kc + k - 2]);
                let dot = spmv_upper_prefix_to_column(ap, k - 1, &work[..k - 1], kc - 1);
                ap[kc + k - 2] -= dot;
                ap[kcnext + k - 2] -=
                    dot_f32(&ap[kc - 1..kc + k - 2], &ap[kcnext - 1..kcnext + k - 2]);

                work[..k - 1].copy_from_slice(&ap[kcnext - 1..kcnext + k - 2]);
                let dot = spmv_upper_prefix_to_column(ap, k - 1, &work[..k - 1], kcnext - 1);
                ap[kcnext + k - 1] -= dot;
            }
            kstep = 2;
            kcnext += k + 1;
        }

        kp = ipiv[k - 1].unsigned_abs() as usize;
        if kp != k {
            let kpc = (kp - 1) * kp / 2 + 1;
            swap_ap_segments(ap, kc, kpc, kp - 1);
            let mut kx = kpc + kp - 1;
            for j in (kp + 1)..k {
                kx += j - 1;
                ap.swap(kc + j - 2, kx - 1);
            }
            ap.swap(kc + k - 2, kpc + kp - 2);
            if kstep == 2 {
                ap.swap(kc + 2 * k - 2, kc + k + kp - 2);
            }
        }

        k += kstep;
        kc = kcnext;
    }

    Ok(())
}

fn lowdin_factor(overlap: &Array2<Real>) -> Result<Array2<Real>> {
    let (values, vectors) = eigenvalues_eigenvectors(overlap)
        .map_err(|err| Error::Linalg(format!("sTDA overlap diagonalization failed: {err}")))?;
    let n = values.len();
    let mut sqrt_overlap = Array2::zeros((n, n));
    for k in 0..n {
        if values[k] <= 1.0e-10 {
            return Err(Error::Numerical(format!(
                "sTDA overlap has non-positive eigenvalue {}",
                values[k]
            )));
        }
        let root = values[k].sqrt();
        for i in 0..n {
            for j in 0..n {
                sqrt_overlap[[i, j]] += vectors[[i, k]] * root * vectors[[j, k]];
            }
        }
    }
    Ok(sqrt_overlap)
}

fn lowdin_coefficients(lowdin: &Array2<Real>, coeff: &Array2<Real>) -> Array2<Real> {
    lowdin.dot(coeff)
}

fn atom_pair_charges(
    ao_atom: &[usize],
    natoms: usize,
    clow: &Array2<Real>,
    mo_indices: &[usize],
) -> AtomPairCharges {
    let mut mo_to_local = vec![usize::MAX; clow.ncols()];
    for (local, &mo) in mo_indices.iter().enumerate() {
        mo_to_local[mo] = local;
    }
    let nactive = mo_indices.len();
    let npairs = active_pair_count(nactive);
    let mut charges = vec![0.0_f32; npairs * natoms];
    for mu in 0..clow.nrows() {
        let atom = ao_atom[mu];
        for (local_i, &i) in mo_indices.iter().enumerate() {
            let ci = clow[[mu, i]];
            for (local_j, &j) in mo_indices.iter().take(local_i + 1).enumerate() {
                let slot = triangular_pair_index(local_i, local_j);
                let offset = transformed_pair_offset(slot, natoms) + atom;
                charges[offset] = (charges[offset] as Real + ci * clow[[mu, j]]) as f32;
            }
        }
    }
    AtomPairCharges {
        mo_to_local,
        by_pair: charges,
        natoms,
        nlocal: nactive,
    }
}

fn tda_charge_context(basis: &StdaBasis, structure: &Structure) -> Result<TdaChargeContext> {
    let cart_basis = cartesian_ao_basis(basis)?;
    let lattice = tda_lattice(structure)?;
    let cart_overlap = cartesian_overlap_matrix(basis, structure, lattice, &cart_basis)?;
    let lowdin = lowdin_factor(&cart_overlap)?;
    Ok(TdaChargeContext {
        cart_basis,
        lowdin,
        natoms: structure.natoms,
    })
}

fn tda_atom_pair_charges(
    context: &TdaChargeContext,
    basis: &StdaBasis,
    orbitals: &StdaOrbitals,
    mo_indices: &[usize],
) -> Result<AtomPairCharges> {
    let cart_coeff =
        cartesian_coefficients_from_spherical(basis, &context.cart_basis, &orbitals.coeff)?;
    let clow = lowdin_coefficients(&context.lowdin, &cart_coeff);
    Ok(atom_pair_charges(
        &context.cart_basis.ao_atom,
        context.natoms,
        &clow,
        mo_indices,
    ))
}

fn tda_lattice(structure: &Structure) -> Result<Option<&Lattice>> {
    if structure.periodic == PeriodicBoundary::None {
        return Ok(None);
    }

    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("sTDA-xTB PBC requires a lattice".to_string()))?;
    if !lattice.volume.is_finite() || lattice.volume <= 0.0 {
        return Err(Error::InvalidInput(
            "sTDA-xTB PBC requires a finite non-singular lattice".to_string(),
        ));
    }
    Ok(Some(lattice))
}

fn cartesian_ao_basis(basis: &StdaBasis) -> Result<CartesianAoBasis> {
    let mut shell_offsets = Vec::with_capacity(basis.shells().len());
    let mut ao_atom = Vec::new();
    let mut nao = 0;
    for shell in basis.shells() {
        if shell.angular > 2 {
            return Err(Error::UnsupportedProperty(format!(
                "sTDA std2-parity cartesian Lowdin charges support up to d shells, got l={}",
                shell.angular
            )));
        }
        shell_offsets.push(nao);
        let ncart = MLAO[shell.angular];
        ao_atom.extend(std::iter::repeat(shell.atom).take(ncart));
        nao += ncart;
    }
    Ok(CartesianAoBasis {
        shell_offsets,
        ao_atom,
        nao,
    })
}

fn cartesian_overlap_matrix(
    basis: &StdaBasis,
    structure: &Structure,
    lattice: Option<&Lattice>,
    cart_basis: &CartesianAoBasis,
) -> Result<Array2<Real>> {
    let mut overlap = Array2::zeros((cart_basis.nao, cart_basis.nao));
    let cutoff = <StdaBasis as OverlapBasis>::cutoff(basis);
    let translations = if lattice.is_some() {
        lattice_translations_for_cutoff(structure, cutoff)?
    } else {
        vec![[0.0, 0.0, 0.0]]
    };
    let cutoff2 = cutoff * cutoff;
    let intcut = <StdaBasis as OverlapBasis>::intcut(basis);

    for (ish, shell_i) in basis.shells().iter().enumerate() {
        let pos_i = &structure.positions[shell_i.atom];
        let ii = cart_basis.shell_offsets[ish];
        for (jsh, shell_j) in basis.shells().iter().enumerate() {
            let pos_j = &structure.positions[shell_j.atom];
            let jj = cart_basis.shell_offsets[jsh];
            for trans in &translations {
                let vec = [
                    pos_i[0] - pos_j[0] - trans[0],
                    pos_i[1] - pos_j[1] - trans[1],
                    pos_i[2] - pos_j[2] - trans[2],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 > cutoff2 {
                    continue;
                }

                let block = overlap_cgto_cartesian(&shell_j.cgto, &shell_i.cgto, r2, &vec, intcut);
                let ncart_i = MLAO[shell_i.angular];
                let ncart_j = MLAO[shell_j.angular];
                for iao_std2 in 0..ncart_i {
                    let iao_rust = std2_to_rust_cartesian_local(shell_i.angular, iao_std2);
                    for jao_std2 in 0..ncart_j {
                        let jao_rust = std2_to_rust_cartesian_local(shell_j.angular, jao_std2);
                        overlap[[jj + jao_std2, ii + iao_std2]] += block[[jao_rust, iao_rust]];
                    }
                }
            }
        }
    }

    Ok(overlap)
}

fn std2_to_rust_cartesian_local(angular: usize, local: usize) -> usize {
    match angular {
        1 => [2, 0, 1][local],
        _ => local,
    }
}

fn cartesian_coefficients_from_spherical(
    basis: &StdaBasis,
    cart_basis: &CartesianAoBasis,
    coeff: &Array2<Real>,
) -> Result<Array2<Real>> {
    let mut cart = Array2::zeros((cart_basis.nao, coeff.ncols()));
    let sqrt3 = 3.0f64.sqrt();
    let sqrt3_2 = 0.5 * sqrt3;

    for (ish, shell) in basis.shells().iter().enumerate() {
        let sph_start = <StdaBasis as OverlapBasis>::iao_sh(basis, ish);
        let cart_start = cart_basis.shell_offsets[ish];
        match shell.angular {
            0 | 1 => {
                for ao in 0..MSAO[shell.angular] {
                    let source = std2_to_rust_cartesian_local(shell.angular, ao);
                    for mo in 0..coeff.ncols() {
                        cart[[cart_start + ao, mo]] = coeff[[sph_start + source, mo]];
                    }
                }
            }
            2 => {
                for mo in 0..coeff.ncols() {
                    let dxy = coeff[[sph_start, mo]];
                    let dyz = coeff[[sph_start + 1, mo]];
                    let dz2 = coeff[[sph_start + 2, mo]];
                    let dxz = coeff[[sph_start + 3, mo]];
                    let dx2_y2 = coeff[[sph_start + 4, mo]];

                    cart[[cart_start, mo]] = -0.5 * dz2 + sqrt3_2 * dx2_y2;
                    cart[[cart_start + 1, mo]] = -0.5 * dz2 - sqrt3_2 * dx2_y2;
                    cart[[cart_start + 2, mo]] = dz2;
                    cart[[cart_start + 3, mo]] = sqrt3 * dxy;
                    cart[[cart_start + 4, mo]] = sqrt3 * dxz;
                    cart[[cart_start + 5, mo]] = sqrt3 * dyz;
                }
            }
            _ => {
                return Err(Error::UnsupportedProperty(format!(
                    "sTDA std2-parity cartesian coefficient transform supports up to d shells, got l={}",
                    shell.angular
                )));
            }
        }
    }

    Ok(cart)
}

fn response_gamma(structure: &Structure, scale: Real, exponent: Real) -> Result<Array2<Real>> {
    let nat = structure.natoms;
    let etas = structure
        .elements
        .iter()
        .map(|element| hardness(element.atomic_number() as usize))
        .collect::<Result<Vec<_>>>()?;
    let mut matrix = Array2::zeros((nat, nat));
    for i in 0..nat {
        let eta_i = etas[i];
        for j in 0..=i {
            let eta_j = etas[j];
            let x = 0.5 * (eta_i + eta_j) * scale;
            let r = super::geometry::pair_distance(structure, i, j)?;
            let value = 1.0 / (r.powf(exponent) + 1.0 / x.powf(exponent)).powf(1.0 / exponent);
            matrix[[i, j]] = value;
            matrix[[j, i]] = value;
        }
    }
    Ok(matrix)
}

fn selected_closed_transitions(
    occupied: &[usize],
    virtuals: &[usize],
    orbitals: &StdaOrbitals,
    atom_charges: &AtomPairCharges,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
    nstates: usize,
) -> Result<Vec<Transition>> {
    select_closed_transitions(
        occupied,
        virtuals,
        orbitals,
        atom_charges,
        gamma_j,
        gamma_k,
        nstates,
        PT_GATE_HA,
    )
}

fn select_closed_transitions(
    occupied: &[usize],
    virtuals: &[usize],
    orbitals: &StdaOrbitals,
    atom_charges: &AtomPairCharges,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
    nstates: usize,
    pt_gate_ha: Real,
) -> Result<Vec<Transition>> {
    if nstates > MAX_TRANSITIONS {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB request asks for {nstates} states but the dense transition cap is {MAX_TRANSITIONS}"
        )));
    }

    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    append_closed_transitions(
        occupied,
        virtuals,
        orbitals,
        atom_charges,
        gamma_j,
        gamma_k,
        &mut primary,
        &mut secondary,
    );
    if primary.is_empty() {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB found no primary single excitations in the spectral range".to_string(),
        ));
    }

    apply_closed_pt_selection(
        &mut primary,
        &secondary,
        atom_charges,
        gamma_j,
        gamma_k,
        pt_gate_ha,
    );
    keep_lowest_transitions(&mut primary, nstates)?;
    Ok(primary)
}

fn append_closed_transitions(
    occupied: &[usize],
    virtuals: &[usize],
    orbitals: &StdaOrbitals,
    atom_charges: &AtomPairCharges,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
    primary: &mut Vec<Transition>,
    secondary: &mut Vec<Transition>,
) {
    let range_ha = SPECTRAL_RANGE_EV / STD2_EV_PER_HARTREE;
    for &occ in occupied {
        for &virt in virtuals {
            let gap = orbitals.energies_ha[virt] - orbitals.energies_ha[occ];
            if gap <= 0.0 {
                continue;
            }
            let j_term = pair_contract_cached(atom_charges, occ, occ, gamma_j, virt, virt);
            let k_term = pair_contract_cached(atom_charges, occ, virt, gamma_k, occ, virt);
            let transition = Transition {
                spin: None,
                occ,
                virt,
                diagonal_ha: gap - j_term + SINGLET_K_SCALE * k_term + k_shift_to_diagonal(k_term),
            };
            if transition.diagonal_ha <= range_ha {
                primary.push(transition);
            } else {
                secondary.push(transition);
            }
        }
    }
    primary.sort_by(|left, right| left.diagonal_ha.total_cmp(&right.diagonal_ha));
}

fn apply_closed_pt_selection(
    primary: &mut Vec<Transition>,
    secondary: &[Transition],
    atom_charges: &AtomPairCharges,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
    pt_gate_ha: Real,
) {
    let mut pt2 = vec![0.0; primary.len()];
    let mut terms = vec![0.0; primary.len()];
    let mut selected = Vec::new();

    for &candidate in secondary {
        terms.fill(0.0);
        let mut perturbation = 0.0;
        for (idx, &included) in primary.iter().enumerate() {
            let coupling = closed_coupling(atom_charges, candidate, included, gamma_j, gamma_k);
            let lowering = pt_lowering(candidate, included, coupling);
            perturbation += lowering;
            terms[idx] = lowering;
        }

        if perturbation > pt_gate_ha {
            selected.push(candidate);
        } else {
            for (total, lowering) in pt2.iter_mut().zip(&terms) {
                *total += *lowering;
            }
        }
    }

    for (transition, lowering) in primary.iter_mut().zip(pt2) {
        transition.diagonal_ha -= lowering;
    }
    primary.extend(selected);
}

fn closed_coupling(
    atom_charges: &AtomPairCharges,
    left: Transition,
    right: Transition,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
) -> Real {
    let k = pair_contract_cached(
        atom_charges,
        left.occ,
        left.virt,
        gamma_k,
        right.occ,
        right.virt,
    );
    let j = pair_contract_cached(
        atom_charges,
        left.occ,
        right.occ,
        gamma_j,
        left.virt,
        right.virt,
    );
    SINGLET_K_SCALE * k - j
}

fn selected_open_transitions(
    alpha: &StdaOrbitals,
    beta: &StdaOrbitals,
    active: &OpenActiveSpace,
    nuhf: usize,
    alpha_charges: &AtomPairCharges,
    beta_charges: &AtomPairCharges,
    alpha_j: &mut PairTransformCache<'_>,
    alpha_k: &mut PairTransformCache<'_>,
    beta_j: &mut PairTransformCache<'_>,
    beta_k: &mut PairTransformCache<'_>,
    nstates: usize,
) -> Result<Vec<Transition>> {
    select_open_transitions(
        alpha,
        beta,
        active,
        nuhf,
        alpha_charges,
        beta_charges,
        alpha_j,
        alpha_k,
        beta_j,
        beta_k,
        nstates,
        PT_GATE_HA,
    )
}

fn select_open_transitions(
    alpha: &StdaOrbitals,
    beta: &StdaOrbitals,
    active: &OpenActiveSpace,
    nuhf: usize,
    alpha_charges: &AtomPairCharges,
    beta_charges: &AtomPairCharges,
    alpha_j: &mut PairTransformCache<'_>,
    alpha_k: &mut PairTransformCache<'_>,
    beta_j: &mut PairTransformCache<'_>,
    beta_k: &mut PairTransformCache<'_>,
    nstates: usize,
    pt_gate_ha: Real,
) -> Result<Vec<Transition>> {
    if nstates > MAX_TRANSITIONS {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB request asks for {nstates} states but the dense transition cap is {MAX_TRANSITIONS}"
        )));
    }
    let mut alpha_primary = Vec::new();
    let mut alpha_secondary = Vec::new();
    let mut beta_primary = Vec::new();
    let mut beta_secondary = Vec::new();
    append_open_transitions(
        SpinChannel::Alpha,
        alpha,
        &active.alpha_occ,
        &active.alpha_virt,
        alpha_charges,
        nuhf,
        alpha_j,
        alpha_k,
        &mut alpha_primary,
        &mut alpha_secondary,
    );
    append_open_transitions(
        SpinChannel::Beta,
        beta,
        &active.beta_occ,
        &active.beta_virt,
        beta_charges,
        nuhf,
        beta_j,
        beta_k,
        &mut beta_primary,
        &mut beta_secondary,
    );
    apply_open_pt_selection(
        &mut alpha_primary,
        &mut beta_primary,
        &alpha_secondary,
        &beta_secondary,
        alpha_charges,
        beta_charges,
        alpha_j,
        alpha_k,
        beta_j,
        beta_k,
        pt_gate_ha,
    );
    let mut transitions = Vec::with_capacity(alpha_primary.len() + beta_primary.len());
    transitions.extend(alpha_primary);
    transitions.extend(beta_primary);
    keep_lowest_transitions(&mut transitions, nstates)?;
    Ok(transitions)
}

fn keep_lowest_transitions(transitions: &mut Vec<Transition>, nstates: usize) -> Result<()> {
    if transitions.len() < nstates {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB found {} single excitations but {nstates} states were requested",
            transitions.len()
        )));
    }

    if transitions.len() > MAX_TRANSITIONS {
        transitions.select_nth_unstable_by(MAX_TRANSITIONS, |left, right| {
            left.diagonal_ha.total_cmp(&right.diagonal_ha)
        });
        transitions.truncate(MAX_TRANSITIONS);
    }
    transitions.sort_by(|left, right| left.diagonal_ha.total_cmp(&right.diagonal_ha));
    Ok(())
}

fn solve_tda_roots(
    matrix: &Array2<Real>,
    nstates: usize,
    context: &str,
) -> Result<(Array1<Real>, Array2<Real>)> {
    let ntransitions = matrix.nrows();
    if nstates == 0 || ntransitions == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((0, 0))));
    }
    if ntransitions <= FULL_SOLVE_MAX_TRANSITIONS {
        return eigenvalues_eigenvectors(matrix)
            .map_err(|err| Error::Linalg(format!("{context} diagonalization failed: {err}")));
    }
    let mut window = nstates.min(ntransitions);
    loop {
        let (values, vectors) = symmetric_eigenpairs_upper_partial(matrix, window)
            .map_err(|err| Error::Linalg(format!("{context} diagonalization failed: {err}")))?;
        if values.iter().filter(|value| **value > 1.0e-8).count() >= nstates
            || window == ntransitions
        {
            return Ok((values, vectors));
        }

        let next = window.saturating_add(nstates.max(4)).min(ntransitions);
        if next == window {
            return Ok((values, vectors));
        }
        window = next;
    }
}

fn append_open_transitions(
    spin: SpinChannel,
    orbitals: &StdaOrbitals,
    occupied: &[usize],
    virtuals: &[usize],
    atom_charges: &AtomPairCharges,
    nuhf: usize,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
    primary: &mut Vec<Transition>,
    secondary: &mut Vec<Transition>,
) {
    let nocc = occupied.len();
    let nsomo = match spin {
        SpinChannel::Alpha => nocc.saturating_sub(nuhf),
        SpinChannel::Beta => nocc + nuhf,
    };
    let range_ha = SPECTRAL_RANGE_EV / STD2_EV_PER_HARTREE;
    for (occ_pos, &occ) in occupied.iter().enumerate() {
        for (virt_pos, &virt) in virtuals.iter().enumerate() {
            let gap = orbitals.energies_ha[virt] - orbitals.energies_ha[occ];
            if gap <= 0.0 {
                continue;
            }
            let j_term = pair_contract_cached(atom_charges, occ, occ, gamma_j, virt, virt);
            let k_term = pair_contract_cached(atom_charges, occ, virt, gamma_k, occ, virt);
            let virt_active = nocc + virt_pos;
            let diagonal_ha = gap - j_term
                + UNRESTRICTED_K_SCALE * k_term
                + k_shift_to_diagonal(k_term)
                + somo_shift_to_diagonal(nsomo, occ_pos, virt_active, k_term);
            let transition = Transition {
                spin: Some(spin),
                occ,
                virt,
                diagonal_ha,
            };
            if diagonal_ha <= range_ha {
                primary.push(transition);
            } else {
                secondary.push(transition);
            }
        }
    }
}

fn apply_open_pt_selection(
    alpha_primary: &mut Vec<Transition>,
    beta_primary: &mut Vec<Transition>,
    alpha_secondary: &[Transition],
    beta_secondary: &[Transition],
    alpha_charges: &AtomPairCharges,
    beta_charges: &AtomPairCharges,
    alpha_j: &mut PairTransformCache<'_>,
    alpha_k: &mut PairTransformCache<'_>,
    beta_j: &mut PairTransformCache<'_>,
    beta_k: &mut PairTransformCache<'_>,
    pt_gate_ha: Real,
) {
    let mut alpha_pt2 = vec![0.0; alpha_primary.len()];
    let mut beta_pt2 = vec![0.0; beta_primary.len()];
    let mut alpha_terms = vec![0.0; alpha_primary.len()];
    let mut beta_terms = vec![0.0; beta_primary.len()];
    let mut selected_alpha = Vec::new();
    let mut selected_beta = Vec::new();

    for &secondary in alpha_secondary {
        alpha_terms.fill(0.0);
        beta_terms.fill(0.0);
        let mut perturbation = 0.0;

        for (idx, &primary) in alpha_primary.iter().enumerate() {
            let coupling =
                same_spin_open_coupling(alpha_charges, secondary, primary, alpha_j, alpha_k);
            let lowering = pt_lowering(secondary, primary, coupling);
            perturbation += lowering;
            alpha_terms[idx] = lowering;
        }
        for (idx, &primary) in beta_primary.iter().enumerate() {
            let coupling = cross_spin_open_coupling(alpha_charges, secondary, beta_k, primary);
            let lowering = pt_lowering(secondary, primary, coupling);
            perturbation += lowering;
            beta_terms[idx] = lowering;
        }

        if perturbation > pt_gate_ha {
            selected_alpha.push(secondary);
        } else {
            for (total, lowering) in alpha_pt2.iter_mut().zip(&alpha_terms) {
                *total += *lowering;
            }
            for (total, lowering) in beta_pt2.iter_mut().zip(&beta_terms) {
                *total += *lowering;
            }
        }
    }

    for &secondary in beta_secondary {
        alpha_terms.fill(0.0);
        beta_terms.fill(0.0);
        let mut perturbation = 0.0;

        for (idx, &primary) in alpha_primary.iter().enumerate() {
            let coupling = cross_spin_open_coupling(beta_charges, secondary, alpha_k, primary);
            let lowering = pt_lowering(secondary, primary, coupling);
            perturbation += lowering;
            alpha_terms[idx] = lowering;
        }
        for (idx, &primary) in beta_primary.iter().enumerate() {
            let coupling =
                same_spin_open_coupling(beta_charges, secondary, primary, beta_j, beta_k);
            let lowering = pt_lowering(secondary, primary, coupling);
            perturbation += lowering;
            beta_terms[idx] = lowering;
        }

        if perturbation > pt_gate_ha {
            selected_beta.push(secondary);
        } else {
            for (total, lowering) in alpha_pt2.iter_mut().zip(&alpha_terms) {
                *total += *lowering;
            }
            for (total, lowering) in beta_pt2.iter_mut().zip(&beta_terms) {
                *total += *lowering;
            }
        }
    }

    for (transition, lowering) in alpha_primary.iter_mut().zip(alpha_pt2) {
        transition.diagonal_ha -= lowering;
    }
    for (transition, lowering) in beta_primary.iter_mut().zip(beta_pt2) {
        transition.diagonal_ha -= lowering;
    }
    alpha_primary.extend(selected_alpha);
    beta_primary.extend(selected_beta);
}

fn same_spin_open_coupling(
    charges: &AtomPairCharges,
    left: Transition,
    right: Transition,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
) -> Real {
    let k = pair_contract_cached(charges, left.occ, left.virt, gamma_k, right.occ, right.virt);
    let j = pair_contract_cached(charges, left.occ, right.occ, gamma_j, left.virt, right.virt);
    UNRESTRICTED_K_SCALE * k - j
}

fn cross_spin_open_coupling(
    left_charges: &AtomPairCharges,
    left: Transition,
    right_k: &mut PairTransformCache<'_>,
    right: Transition,
) -> Real {
    pair_contract_cached(
        left_charges,
        left.occ,
        left.virt,
        right_k,
        right.occ,
        right.virt,
    )
}

fn pt_lowering(secondary: Transition, primary: Transition, coupling: Real) -> Real {
    coupling * coupling / (secondary.diagonal_ha - primary.diagonal_ha + PT_DENOMINATOR_EPS_HA)
}

fn open_active_space(alpha: &StdaOrbitals, beta: &StdaOrbitals) -> Result<OpenActiveSpace> {
    let (occ_min_ha, virt_max_ha) = active_energy_window(&[alpha, beta])?;
    Ok(OpenActiveSpace {
        alpha_occ: active_occupied_indices(alpha, occ_min_ha),
        alpha_virt: active_virtual_indices(alpha, virt_max_ha),
        beta_occ: active_occupied_indices(beta, occ_min_ha),
        beta_virt: active_virtual_indices(beta, virt_max_ha),
    })
}

fn active_energy_window(orbital_sets: &[&StdaOrbitals]) -> Result<(Real, Real)> {
    let mut occ_max_ha = Real::NEG_INFINITY;
    let mut virt_min_ha = Real::INFINITY;
    for orbitals in orbital_sets {
        for (&occ, &energy) in orbitals.occ.iter().zip(orbitals.energies_ha.iter()) {
            if occ > 0.99 && energy > occ_max_ha {
                occ_max_ha = energy;
            }
            if occ < 0.01 && energy < virt_min_ha {
                virt_min_ha = energy;
            }
        }
    }
    if !occ_max_ha.is_finite() || !virt_min_ha.is_finite() {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB needs at least one occupied and one virtual orbital".to_string(),
        ));
    }

    let range_ha = SPECTRAL_RANGE_EV / STD2_EV_PER_HARTREE;
    let padding_ha = (1.0 + 0.8 * AX) * range_ha * 2.0;
    Ok((virt_min_ha - padding_ha, occ_max_ha + padding_ha))
}

fn merged_indices(groups: &[&[usize]]) -> Vec<usize> {
    let mut indices = groups
        .iter()
        .flat_map(|group| group.iter().copied())
        .collect::<Vec<_>>();
    indices.sort_unstable();
    indices.dedup();
    indices
}

fn closed_tda_matrix(
    transitions: &[Transition],
    atom_charges: &AtomPairCharges,
    gamma_j: &mut PairTransformCache<'_>,
    gamma_k: &mut PairTransformCache<'_>,
) -> Array2<Real> {
    let n = transitions.len();
    let mut matrix = Array2::zeros((n, n));
    for p in 0..n {
        matrix[[p, p]] = transitions[p].diagonal_ha;
        for q in 0..p {
            let left = transitions[p];
            let right = transitions[q];
            let k = pair_contract_cached(
                atom_charges,
                left.occ,
                left.virt,
                gamma_k,
                right.occ,
                right.virt,
            );
            let j = pair_contract_cached(
                atom_charges,
                left.occ,
                right.occ,
                gamma_j,
                left.virt,
                right.virt,
            );
            let value = SINGLET_K_SCALE * k - j;
            matrix[[q, p]] = value;
        }
    }
    matrix
}

fn open_tda_matrix(
    transitions: &[Transition],
    alpha_charges: &AtomPairCharges,
    beta_charges: &AtomPairCharges,
    alpha_j: &mut PairTransformCache<'_>,
    alpha_k: &mut PairTransformCache<'_>,
    beta_j: &mut PairTransformCache<'_>,
    beta_k: &mut PairTransformCache<'_>,
) -> Array2<Real> {
    let n = transitions.len();
    let mut matrix = Array2::zeros((n, n));
    for p in 0..n {
        matrix[[p, p]] = transitions[p].diagonal_ha;
        for q in 0..p {
            let left = transitions[p];
            let right = transitions[q];
            let value = if left.spin == right.spin {
                match left.spin.expect("open-shell transition has spin") {
                    SpinChannel::Alpha => {
                        let k = pair_contract_cached(
                            alpha_charges,
                            left.occ,
                            left.virt,
                            alpha_k,
                            right.occ,
                            right.virt,
                        );
                        let j = pair_contract_cached(
                            alpha_charges,
                            left.occ,
                            right.occ,
                            alpha_j,
                            left.virt,
                            right.virt,
                        );
                        UNRESTRICTED_K_SCALE * k - j
                    }
                    SpinChannel::Beta => {
                        let k = pair_contract_cached(
                            beta_charges,
                            left.occ,
                            left.virt,
                            beta_k,
                            right.occ,
                            right.virt,
                        );
                        let j = pair_contract_cached(
                            beta_charges,
                            left.occ,
                            right.occ,
                            beta_j,
                            left.virt,
                            right.virt,
                        );
                        UNRESTRICTED_K_SCALE * k - j
                    }
                }
            } else {
                match left.spin.expect("open-shell transition has spin") {
                    SpinChannel::Alpha => pair_contract_cached(
                        alpha_charges,
                        left.occ,
                        left.virt,
                        beta_k,
                        right.occ,
                        right.virt,
                    ),
                    SpinChannel::Beta => pair_contract_cached(
                        beta_charges,
                        left.occ,
                        left.virt,
                        alpha_k,
                        right.occ,
                        right.virt,
                    ),
                }
            };
            matrix[[q, p]] = value;
        }
    }
    matrix
}

fn pair_contract_cached(
    left_charges: &AtomPairCharges,
    p: usize,
    q: usize,
    right_cache: &mut PairTransformCache<'_>,
    r: usize,
    s: usize,
) -> Real {
    let right_pair = right_cache.ensure(r, s);
    let right = right_cache.values(right_pair);
    let left_pair = left_charges.pair_index(p, q);
    let left = left_charges.pair_values(left_pair);
    let mut value = 0.0_f32;
    for (&left, &right) in left.iter().zip(right) {
        value += left * right;
    }
    value as Real
}

fn k_shift_to_diagonal(k_ha: Real) -> Real {
    let max_shift = K_SHIFT_MAX_EV * STD2_HARTREE_PER_EV;
    let width = K_SHIFT_WIDTH_EV * STD2_HARTREE_PER_EV;
    max_shift / (1.0 + (k_ha / width).powi(K_SHIFT_STEEP))
}

fn somo_shift_to_diagonal(nsomo: usize, occ: usize, virt: usize, k_ha: Real) -> Real {
    let touches_somo = occ + 1 > nsomo || virt < nsomo;
    if !touches_somo {
        return 0.0;
    }
    let max_shift = SOMO_SHIFT_MAX_EV * STD2_HARTREE_PER_EV;
    let width = SOMO_SHIFT_WIDTH_EV * STD2_HARTREE_PER_EV;
    max_shift / (1.0 + (k_ha / width).powi(K_SHIFT_STEEP))
}

fn closed_states_from_eigenpairs(
    request: ExcitationRequest,
    transitions: &[Transition],
    values: &Array1<Real>,
    vectors: &Array2<Real>,
    orbitals: &StdaOrbitals,
    dipole_integrals: &[Array2<Real>; 3],
) -> Result<Vec<ExcitedState>> {
    let mut states = Vec::new();
    let transition_dipoles = closed_transition_dipoles(transitions, orbitals, dipole_integrals);
    for state_idx in 0..values.len() {
        let energy_ha = values[state_idx];
        if energy_ha <= 1.0e-8 {
            continue;
        }
        let transition_dipole =
            state_transition_dipole(vectors, state_idx, &transition_dipoles, 2.0_f64.sqrt());
        let mu2 = transition_dipole
            .iter()
            .map(|value| value * value)
            .sum::<Real>();
        let oscillator = (2.0 / 3.0) * energy_ha * mu2;
        let dominant = if request.include_transition_vectors {
            dominant_transitions(transitions, vectors, state_idx)
        } else {
            Vec::new()
        };
        states.push(ExcitedState {
            energy_ev: energy_ha * EV_PER_HARTREE,
            oscillator_strength: Some(oscillator.max(0.0)),
            transition_dipole_au: Some(transition_dipole),
            dominant_transitions: dominant,
        });
        if states.len() == request.nstates {
            break;
        }
    }
    if states.len() != request.nstates {
        return Err(Error::Numerical(format!(
            "sTDA-xTB produced {} positive states but {} were requested",
            states.len(),
            request.nstates
        )));
    }
    Ok(states)
}

fn open_states_from_eigenpairs(
    request: ExcitationRequest,
    transitions: &[Transition],
    values: &Array1<Real>,
    vectors: &Array2<Real>,
    alpha: &StdaOrbitals,
    beta: &StdaOrbitals,
    dipole_integrals: &[Array2<Real>; 3],
) -> Result<Vec<ExcitedState>> {
    let mut states = Vec::new();
    let transition_dipoles = open_transition_dipoles(transitions, alpha, beta, dipole_integrals);
    for state_idx in 0..values.len() {
        let energy_ha = values[state_idx];
        if energy_ha <= 1.0e-8 {
            continue;
        }
        let transition_dipole =
            state_transition_dipole(vectors, state_idx, &transition_dipoles, 1.0);
        let mu2 = transition_dipole
            .iter()
            .map(|value| value * value)
            .sum::<Real>();
        let oscillator = (2.0 / 3.0) * energy_ha * mu2;
        let dominant = if request.include_transition_vectors {
            dominant_transitions(transitions, vectors, state_idx)
        } else {
            Vec::new()
        };
        states.push(ExcitedState {
            energy_ev: energy_ha * EV_PER_HARTREE,
            oscillator_strength: Some(oscillator.max(0.0)),
            transition_dipole_au: Some(transition_dipole),
            dominant_transitions: dominant,
        });
        if states.len() == request.nstates {
            break;
        }
    }
    if states.len() != request.nstates {
        return Err(Error::Numerical(format!(
            "sTDA-xTB produced {} positive states but {} were requested",
            states.len(),
            request.nstates
        )));
    }
    Ok(states)
}

fn closed_transition_dipoles(
    transitions: &[Transition],
    orbitals: &StdaOrbitals,
    dipole_integrals: &[Array2<Real>; 3],
) -> Vec<[Real; 3]> {
    let packed = PackedMoDipoles::new(&orbitals.coeff, dipole_integrals);
    closed_transition_dipoles_from_packed(transitions, &packed)
}

fn closed_transition_dipoles_from_packed(
    transitions: &[Transition],
    packed: &PackedMoDipoles,
) -> Vec<[Real; 3]> {
    let mut dipoles = Vec::with_capacity(transitions.len());
    for transition in transitions {
        dipoles.push([
            packed.get(0, transition.occ, transition.virt),
            packed.get(1, transition.occ, transition.virt),
            packed.get(2, transition.occ, transition.virt),
        ]);
    }
    dipoles
}

fn open_transition_dipoles(
    transitions: &[Transition],
    alpha: &StdaOrbitals,
    beta: &StdaOrbitals,
    dipole_integrals: &[Array2<Real>; 3],
) -> Vec<[Real; 3]> {
    let alpha_dipoles = PackedMoDipoles::new(&alpha.coeff, dipole_integrals);
    let beta_dipoles = PackedMoDipoles::new(&beta.coeff, dipole_integrals);
    let mut dipoles = Vec::with_capacity(transitions.len());
    for transition in transitions {
        let packed = match transition.spin.expect("open-shell transition has spin") {
            SpinChannel::Alpha => &alpha_dipoles,
            SpinChannel::Beta => &beta_dipoles,
        };
        dipoles.push([
            packed.get(0, transition.occ, transition.virt),
            packed.get(1, transition.occ, transition.virt),
            packed.get(2, transition.occ, transition.virt),
        ]);
    }
    dipoles
}

fn state_transition_dipole(
    vectors: &Array2<Real>,
    state_idx: usize,
    transition_dipoles: &[[Real; 3]],
    scale: Real,
) -> [Real; 3] {
    let mut dipole = [0.0; 3];
    for (idx, transition_dipole) in transition_dipoles.iter().enumerate() {
        let amplitude = vectors[[idx, state_idx]];
        dipole[0] += amplitude * transition_dipole[0];
        dipole[1] += amplitude * transition_dipole[1];
        dipole[2] += amplitude * transition_dipole[2];
    }
    dipole[0] *= scale;
    dipole[1] *= scale;
    dipole[2] *= scale;
    dipole
}

#[cfg(test)]
fn mo_matrix_element(coeff: &Array2<Real>, matrix: &Array2<Real>, i: usize, a: usize) -> Real {
    let nao = coeff.nrows();
    let mut value = 0.0;
    for mu in 0..nao {
        let c_mu = coeff[[mu, i]];
        for nu in 0..nao {
            value += c_mu * matrix[[mu, nu]] * coeff[[nu, a]];
        }
    }
    value
}

fn dominant_transitions(
    transitions: &[Transition],
    vectors: &Array2<Real>,
    state_idx: usize,
) -> Vec<OrbitalTransition> {
    const KEEP: usize = 4;
    let mut values = Vec::with_capacity(KEEP.min(transitions.len()));
    for (idx, transition) in transitions.iter().enumerate() {
        let candidate = OrbitalTransition {
            spin: transition.spin.map(OrbitalSpin::from),
            occupied: transition.occ,
            virtual_orbital: transition.virt,
            weight: vectors[[idx, state_idx]],
        };
        let insert_at = values
            .iter()
            .position(|existing: &OrbitalTransition| candidate.weight.abs() > existing.weight.abs())
            .unwrap_or(values.len());
        if insert_at < KEEP {
            values.insert(insert_at, candidate);
            if values.len() > KEEP {
                values.pop();
            }
        } else if values.len() < KEEP {
            values.push(candidate);
        }
    }
    values
}

fn active_occupied_indices(orbitals: &StdaOrbitals, occ_min_ha: Real) -> Vec<usize> {
    orbitals
        .occ
        .iter()
        .zip(orbitals.energies_ha.iter())
        .enumerate()
        .filter_map(|(idx, (&occ, &energy))| (occ > 0.99 && energy > occ_min_ha).then_some(idx))
        .collect()
}

fn active_virtual_indices(orbitals: &StdaOrbitals, virt_max_ha: Real) -> Vec<usize> {
    orbitals
        .occ
        .iter()
        .zip(orbitals.energies_ha.iter())
        .enumerate()
        .filter_map(|(idx, (&occ, &energy))| (occ < 0.01 && energy < virt_max_ha).then_some(idx))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::Matrix3;
    use ndarray::{array, Array2};

    fn orbitals(energies_ev: &[Real], occ: &[Real]) -> StdaOrbitals {
        let n = energies_ev.len();
        StdaOrbitals {
            energies_ha: Array1::from_iter(
                energies_ev.iter().map(|energy| energy / EV_PER_HARTREE),
            ),
            occ: Array1::from_vec(occ.to_vec()),
            coeff: Array2::eye(n),
        }
    }

    fn hydrogen_pair(distance: Real) -> Structure {
        Structure::new(
            vec![Element::H, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [distance, 0.0, 0.0].into()],
        )
        .unwrap()
    }

    fn water() -> Structure {
        let mut structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.000000, 0.000000, 0.000000].into(),
                [0.000000, 1.432336, 1.107152].into(),
                [0.000000, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap();
        structure.total_charge = 0.0;
        structure.num_unpaired = 0;
        structure
    }

    fn iron_dichloride_high_spin() -> Structure {
        let mut structure = Structure::new(
            vec![Element::FE, Element::CL, Element::CL],
            vec![
                [0.0, 0.0, 0.0].into(),
                [0.0, 0.0, 4.0].into(),
                [0.0, 0.0, -4.0].into(),
            ],
        )
        .unwrap();
        structure.total_charge = 0.0;
        structure.num_unpaired = 4;
        structure
    }

    #[test]
    fn k_shift_matches_xtb4stda_rational_damping() {
        let max_shift = k_shift_to_diagonal(0.0) * STD2_EV_PER_HARTREE;
        let width_shift = k_shift_to_diagonal(0.10 * STD2_HARTREE_PER_EV) * STD2_EV_PER_HARTREE;
        let damped_shift = k_shift_to_diagonal(0.20 * STD2_HARTREE_PER_EV) * STD2_EV_PER_HARTREE;

        assert!((max_shift - 0.5).abs() < 2.0e-7);
        assert!((width_shift - 0.25).abs() < 2.0e-7);
        assert!((damped_shift - 0.5 / 17.0).abs() < 2.0e-7);
    }

    #[test]
    fn response_gamma_uses_periodic_minimum_image_distance() {
        let molecular = response_gamma(&hydrogen_pair(1.0), AX, BETA_J).unwrap();
        let direct_long = response_gamma(&hydrogen_pair(9.0), AX, BETA_J).unwrap();
        let periodic = hydrogen_pair(9.0).with_lattice(
            Lattice::new(Matrix3::new(10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0)),
            PeriodicBoundary::Bulk,
        );
        let periodic_gamma = response_gamma(&periodic, AX, BETA_J).unwrap();

        assert!((periodic_gamma[[0, 1]] - molecular[[0, 1]]).abs() < 1.0e-12);
        assert!((periodic_gamma[[0, 1]] - direct_long[[0, 1]]).abs() > 1.0e-3);
    }

    #[test]
    fn somo_shift_matches_std2_extra_open_shell_shift() {
        let ordinary = somo_shift_to_diagonal(1, 0, 2, 0.0) * STD2_EV_PER_HARTREE;
        let alpha_somo = somo_shift_to_diagonal(1, 1, 2, 0.0) * STD2_EV_PER_HARTREE;
        let beta_somo =
            somo_shift_to_diagonal(3, 0, 1, 0.50 * STD2_HARTREE_PER_EV) * STD2_EV_PER_HARTREE;

        assert_eq!(ordinary, 0.0);
        assert!((alpha_somo - 1.0).abs() < 2.0e-7);
        assert!((beta_somo - 0.5).abs() < 2.0e-7);
    }

    #[test]
    fn open_active_space_matches_std2_energy_window() {
        let alpha = orbitals(
            &[-90.0, -30.0, -10.0, 35.0, 75.0],
            &[1.0, 1.0, 0.0, 0.0, 0.0],
        );
        let beta = orbitals(
            &[-60.0, -20.0, -5.0, 30.0, 80.0],
            &[1.0, 1.0, 0.0, 0.0, 0.0],
        );

        let active = open_active_space(&alpha, &beta).unwrap();

        assert_eq!(active.alpha_occ, vec![1]);
        assert_eq!(active.alpha_virt, vec![2, 3]);
        assert_eq!(active.beta_occ, vec![0, 1]);
        assert_eq!(active.beta_virt, vec![2, 3]);
    }

    #[test]
    fn open_somo_shift_uses_active_local_orbital_positions() {
        let orbitals = orbitals(&[-90.0, -20.0, -10.0, -4.0], &[1.0, 1.0, 0.0, 0.0]);
        let charges =
            atom_pair_charges_from_triangles(vec![0, 1, 2, 3], vec![triangular_eye(4)], 4);
        let gamma = array![[1.0e-12]];
        let mut gamma_j = PairTransformCache::new(&charges, &gamma);
        let mut gamma_k = PairTransformCache::new(&charges, &gamma);
        let mut transitions = Vec::new();
        let mut secondary = Vec::new();

        append_open_transitions(
            SpinChannel::Beta,
            &orbitals,
            &[1],
            &[2],
            &charges,
            1,
            &mut gamma_j,
            &mut gamma_k,
            &mut transitions,
            &mut secondary,
        );

        assert_eq!(transitions.len(), 1);
        let bare_gap_ev = 10.0;
        let shift_ev = (transitions[0].diagonal_ha * EV_PER_HARTREE) - bare_gap_ev;
        assert!((shift_ev - 1.5).abs() < 1.0e-6);
    }

    #[test]
    fn cached_pair_contract_matches_direct_atom_contraction() {
        let charges = atom_pair_charges_from_triangles(
            vec![0, 1, 2],
            vec![
                vec![0.9, 0.2, 0.6, -0.4, 0.3, 0.7],
                vec![0.1, -0.5, 0.4, 0.8, -0.2, 0.5],
            ],
            3,
        );
        let gamma = array![[0.7, 0.2], [0.2, 1.1]];
        let mut cache = PairTransformCache::new(&charges, &gamma);

        let cached = pair_contract_cached(&charges, 0, 1, &mut cache, 1, 2);
        let mut transformed = vec![0.0_f32; charges.natoms()];
        for (a, value) in transformed.iter_mut().enumerate() {
            for b in 0..charges.natoms() {
                *value += (gamma[[a, b]] as f32) * (charges.get(b, 1, 2) as f32);
            }
        }
        let mut direct = 0.0_f32;
        for (a, &right) in transformed.iter().enumerate() {
            let left = charges.get(a, 0, 1) as f32;
            direct += left * right;
        }
        let direct = direct as Real;

        assert!((cached - direct).abs() < 1.0e-12);
        assert_eq!(cache.computed_count(), 1);
        let cached_again = pair_contract_cached(&charges, 0, 1, &mut cache, 1, 2);
        assert_eq!(cached_again, cached);
        assert_eq!(cache.computed_count(), 1);
    }

    #[test]
    fn atom_pair_charges_store_only_triangular_active_pairs() {
        let clow = Array2::eye(4);
        let charges = atom_pair_charges(&[0, 0, 1, 1], 2, &clow, &[0, 2, 3]);

        assert_eq!(charges.nlocal(), 3);
        assert_eq!(charges.stored_pair_count(), 6);
        assert_eq!(charges.pair_values_for_tests(3, 3), vec![0.0, 1.0]);
    }

    #[test]
    fn response_tables_match_pair_cache() {
        let charges = atom_pair_charges_from_triangles(
            vec![0, 1, 2, 3],
            vec![
                vec![0.8, 0.1, 0.7, -0.3, 0.2, 0.6, 0.4, -0.5, 0.9, 0.3],
                vec![0.2, -0.4, 0.5, 0.6, -0.1, 0.4, -0.7, 0.8, -0.2, 0.9],
            ],
            4,
        );
        let gamma_j = array![[0.9, 0.3], [0.3, 1.2]];
        let gamma_k = array![[0.7, -0.2], [-0.2, 1.1]];
        let transitions = vec![
            Transition {
                spin: None,
                occ: 0,
                virt: 2,
                diagonal_ha: 0.1,
            },
            Transition {
                spin: None,
                occ: 1,
                virt: 3,
                diagonal_ha: 0.2,
            },
        ];
        let intermediates = ResponseTables::new(&transitions, &charges, &gamma_j, &gamma_k);

        let mut gamma_j_cache = PairTransformCache::new(&charges, &gamma_j);
        let mut gamma_k_cache = PairTransformCache::new(&charges, &gamma_k);
        let direct = pair_contract_cached(&charges, 0, 2, &mut gamma_k_cache, 1, 3) as f32;
        let exchange = pair_contract_cached(&charges, 0, 3, &mut gamma_k_cache, 1, 2) as f32;
        let coulomb = pair_contract_cached(&charges, 0, 1, &mut gamma_j_cache, 2, 3) as f32;

        assert!((intermediates.direct(0, 1) - direct).abs() < 1.0e-7);
        assert!((intermediates.exchange(0, 1) - exchange).abs() < 1.0e-7);
        assert!((intermediates.coulomb(0, 1) - coulomb).abs() < 1.0e-7);
    }

    #[test]
    fn packed_dipoles_match_direct() {
        let orbitals = StdaOrbitals {
            energies_ha: Array1::from_vec(vec![-0.4, -0.2, 0.1]),
            occ: Array1::from_vec(vec![1.0, 1.0, 0.0]),
            coeff: array![[0.8, 0.1, -0.3], [0.2, 0.9, 0.4], [-0.5, 0.3, 0.7]],
        };
        let dipoles = [
            array![[0.2, 0.1, -0.4], [0.1, 0.7, 0.3], [-0.4, 0.3, -0.2]],
            array![[0.5, -0.2, 0.6], [-0.2, -0.1, 0.4], [0.6, 0.4, 0.8]],
            array![[-0.3, 0.9, 0.2], [0.9, 0.4, -0.5], [0.2, -0.5, 0.1]],
        ];
        let transitions = vec![
            Transition {
                spin: None,
                occ: 0,
                virt: 2,
                diagonal_ha: 0.1,
            },
            Transition {
                spin: None,
                occ: 1,
                virt: 2,
                diagonal_ha: 0.2,
            },
        ];
        let packed = PackedMoDipoles::new(&orbitals.coeff, &dipoles);
        let from_packed = closed_transition_dipoles_from_packed(&transitions, &packed);
        let direct = transitions
            .iter()
            .map(|transition| {
                [
                    mo_matrix_element(
                        &orbitals.coeff,
                        &dipoles[0],
                        transition.occ,
                        transition.virt,
                    ),
                    mo_matrix_element(
                        &orbitals.coeff,
                        &dipoles[1],
                        transition.occ,
                        transition.virt,
                    ),
                    mo_matrix_element(
                        &orbitals.coeff,
                        &dipoles[2],
                        transition.occ,
                        transition.virt,
                    ),
                ]
            })
            .collect::<Vec<_>>();

        for (packed, direct) in from_packed.iter().zip(direct) {
            for dim in 0..3 {
                assert!((packed[dim] - direct[dim]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn owned_packed_solve_matches_borrowed() {
        let matrix = vec![4.0_f32, 1.0, 3.0];
        let rhs = array![[1.0_f32, 2.0], [3.0, 4.0]];

        let borrowed = solve_packed_upper_f32(&matrix, 2, &rhs, "test").unwrap();
        let owned = solve_packed_upper_f32_owned(matrix, 2, &rhs, "test").unwrap();

        for row in 0..2 {
            for col in 0..2 {
                assert!((borrowed[[row, col]] - owned[[row, col]]).abs() < 1.0e-7);
            }
        }
    }

    #[test]
    fn packed_spmv_writes_disjoint_column_and_dot() {
        let mut storage = vec![2.0_f32, 1.0, 3.0, -0.5, 0.25, 4.0, 99.0, 99.0, 99.0];
        let x = [0.5_f32, -1.0, 2.0];

        let dot = spmv_upper_prefix_to_column(&mut storage, 3, &x, 6);

        assert_eq!(&storage[..6], &[2.0, 1.0, 3.0, -0.5, 0.25, 4.0]);
        assert_eq!(&storage[6..], &[1.0, 2.0, -7.5]);
        assert_eq!(dot, -16.5);
    }

    #[test]
    fn open_selection_keeps_all_selected_csf_for_root_parity() {
        let alpha = orbitals(
            &[-12.0, -11.0, -10.0, 1.0, 2.0, 3.0],
            &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
        let beta = alpha.clone();
        let active = OpenActiveSpace {
            alpha_occ: vec![0, 1, 2],
            alpha_virt: vec![3, 4, 5],
            beta_occ: vec![0, 1, 2],
            beta_virt: vec![3, 4, 5],
        };
        let charges =
            atom_pair_charges_from_triangles(vec![0, 1, 2, 3, 4, 5], vec![triangular_eye(6)], 6);
        let gamma = array![[1.0e-12]];
        let mut alpha_j = PairTransformCache::new(&charges, &gamma);
        let mut alpha_k = PairTransformCache::new(&charges, &gamma);
        let mut beta_j = PairTransformCache::new(&charges, &gamma);
        let mut beta_k = PairTransformCache::new(&charges, &gamma);

        let transitions = selected_open_transitions(
            &alpha,
            &beta,
            &active,
            0,
            &charges,
            &charges,
            &mut alpha_j,
            &mut alpha_k,
            &mut beta_j,
            &mut beta_k,
            1,
        )
        .unwrap();

        assert_eq!(transitions.len(), 18);
        assert!(transitions
            .windows(2)
            .all(|pair| pair[0].diagonal_ha <= pair[1].diagonal_ha));
    }

    #[test]
    fn closed_selection_keeps_std2_pt_selected_csf_for_water() {
        let structure = water();
        let ground = crate::stda::ground::compute_ground_state(&structure).unwrap();
        let StdaSpinState::Closed(orbitals) = &ground.orbitals else {
            panic!("water should be restricted");
        };

        let problem = closed_space(&structure, &ground, orbitals, 16).unwrap();

        assert_eq!(problem.transitions.len(), 30);
    }

    #[test]
    fn std2_response_gauge_rotates_only_virtual_degenerate_pairs() {
        let orbitals = orbitals(&[-1.0, -1.0, 1.0, 1.0], &[1.0, 1.0, 0.0, 0.0]);
        let rotated = std2_response_orbitals(&orbitals);
        let c = STD2_RESPONSE_VIRTUAL_GAUGE_RAD.cos();
        let s = STD2_RESPONSE_VIRTUAL_GAUGE_RAD.sin();

        assert_eq!(rotated.coeff[[0, 0]], 1.0);
        assert_eq!(rotated.coeff[[1, 1]], 1.0);
        assert_eq!(rotated.coeff[[0, 1]], 0.0);
        assert_eq!(rotated.coeff[[1, 0]], 0.0);
        assert!((rotated.coeff[[2, 2]] - c).abs() < 1.0e-15);
        assert!((rotated.coeff[[3, 2]] - s).abs() < 1.0e-15);
        assert!((rotated.coeff[[2, 3]] + s).abs() < 1.0e-15);
        assert!((rotated.coeff[[3, 3]] - c).abs() < 1.0e-15);
    }

    #[test]
    fn open_selection_uses_pt_gate_for_secondary_csf() {
        let alpha = orbitals(&[0.0, 1.0, 25.0], &[1.0, 0.0, 0.0]);
        let beta = orbitals(&[0.0, 1.0], &[0.0, 0.0]);
        let active = OpenActiveSpace {
            alpha_occ: vec![0],
            alpha_virt: vec![1, 2],
            beta_occ: vec![],
            beta_virt: vec![],
        };
        let charges = atom_pair_charges_from_triangles(vec![0, 1, 2], vec![vec![1.0; 6]], 3);
        let gamma_j = array![[0.0]];
        let gamma_k = array![[1.0 / EV_PER_HARTREE]];
        let mut alpha_j = PairTransformCache::new(&charges, &gamma_j);
        let mut alpha_k = PairTransformCache::new(&charges, &gamma_k);
        let mut beta_j = PairTransformCache::new(&charges, &gamma_j);
        let mut beta_k = PairTransformCache::new(&charges, &gamma_k);

        let transitions = select_open_transitions(
            &alpha,
            &beta,
            &active,
            0,
            &charges,
            &charges,
            &mut alpha_j,
            &mut alpha_k,
            &mut beta_j,
            &mut beta_k,
            1,
            1.0e-5,
        )
        .unwrap();

        assert_eq!(transitions.len(), 2);
        assert!(transitions.iter().any(|transition| {
            transition.spin == Some(SpinChannel::Alpha)
                && transition.occ == 0
                && transition.virt == 2
        }));
    }

    #[test]
    fn fecl2_open_tda_charges_use_std2_cartesian_lowdin_basis() {
        let structure = iron_dichloride_high_spin();
        let ground = crate::stda::ground::compute_ground_state(&structure).unwrap();
        let StdaSpinState::Open { alpha, beta, nuhf } = &ground.orbitals else {
            panic!("FeCl2 should be unrestricted");
        };
        let active = open_active_space(alpha, beta).unwrap();
        assert_eq!(active.alpha_occ, (0..13).collect::<Vec<_>>());
        assert_eq!(active.alpha_virt, (13..23).collect::<Vec<_>>());
        assert_eq!(active.beta_occ, (0..9).collect::<Vec<_>>());
        assert_eq!(active.beta_virt, (9..23).collect::<Vec<_>>());
        assert_eq!(*nuhf, 4);

        let alpha_indices = merged_indices(&[&active.alpha_occ, &active.alpha_virt]);
        let beta_indices = merged_indices(&[&active.beta_occ, &active.beta_virt]);
        let context = tda_charge_context(&ground.basis, &structure).unwrap();
        assert_eq!(context.cart_basis.nao, 26);
        let alpha_charges =
            tda_atom_pair_charges(&context, &ground.basis, alpha, &alpha_indices).unwrap();
        let beta_charges =
            tda_atom_pair_charges(&context, &ground.basis, beta, &beta_indices).unwrap();

        fn population(charges: &AtomPairCharges, occupied: &[usize]) -> Vec<Real> {
            let mut population = vec![0.0; charges.natoms()];
            for &mo in occupied {
                for (atom, value) in population.iter_mut().enumerate() {
                    *value += charges.get(atom, mo, mo);
                }
            }
            population
        }
        let alpha_population = population(&alpha_charges, &active.alpha_occ);
        let beta_population = population(&beta_charges, &active.beta_occ);
        let alpha_reference = [5.525, 3.738, 3.738];
        let beta_reference = [1.065, 3.968, 3.968];
        for (value, reference) in alpha_population.iter().zip(alpha_reference) {
            assert!((value - reference).abs() < 8.0e-3);
        }
        for (value, reference) in beta_population.iter().zip(beta_reference) {
            assert!((value - reference).abs() < 8.0e-3);
        }

        let gamma_j = response_gamma(&structure, AX, BETA_J).unwrap();
        let gamma_k = response_gamma(&structure, 1.0, ALPHA_K).unwrap();
        let mut beta_j = PairTransformCache::new(&beta_charges, &gamma_j);
        let mut beta_k = PairTransformCache::new(&beta_charges, &gamma_k);
        let mut beta_primary = Vec::new();
        let mut beta_secondary = Vec::new();
        append_open_transitions(
            SpinChannel::Beta,
            beta,
            &active.beta_occ,
            &active.beta_virt,
            &beta_charges,
            *nuhf,
            &mut beta_j,
            &mut beta_k,
            &mut beta_primary,
            &mut beta_secondary,
        );
        beta_primary.sort_by(|left, right| left.diagonal_ha.total_cmp(&right.diagonal_ha));
        let first = beta_primary[0];
        let gap = (beta.energies_ha[first.virt] - beta.energies_ha[first.occ]) * EV_PER_HARTREE;
        let j_term = pair_contract_cached(
            &beta_charges,
            first.occ,
            first.occ,
            &mut beta_j,
            first.virt,
            first.virt,
        ) * EV_PER_HARTREE;
        let k_term = pair_contract_cached(
            &beta_charges,
            first.occ,
            first.virt,
            &mut beta_k,
            first.occ,
            first.virt,
        ) * EV_PER_HARTREE;
        assert_eq!((first.occ, first.virt), (8, 9));
        assert!((gap - 5.493).abs() < 1.0e-3);
        assert!(
            (j_term - 3.861).abs() < 2.0e-3,
            "beta 9->10 J term was {j_term:.6} eV"
        );
        assert!(k_term.abs() < 1.0e-6);
    }

    #[test]
    fn tda_root_solver_uses_full_route_for_moderate_matrices_and_expands_large_partial_solve() {
        let positive = array![
            [1.0 / EV_PER_HARTREE, 0.0, 0.0],
            [0.0, 2.0 / EV_PER_HARTREE, 0.0],
            [0.0, 0.0, 3.0 / EV_PER_HARTREE],
        ];
        let (values, _) = solve_tda_roots(&positive, 2, "test").unwrap();
        assert_eq!(values.len(), 3);

        let n = FULL_SOLVE_MAX_TRANSITIONS + 2;
        let mut with_negative = Array2::zeros((n, n));
        with_negative[[0, 0]] = -1.0 / EV_PER_HARTREE;
        for i in 1..n {
            with_negative[[i, i]] = i as Real / EV_PER_HARTREE;
        }
        let (values, _) = solve_tda_roots(&with_negative, 2, "test").unwrap();
        assert!(values.len() > 2);
        assert!(values.len() < n);
        assert!(values.iter().filter(|value| **value > 1.0e-8).count() >= 2);
    }
}
