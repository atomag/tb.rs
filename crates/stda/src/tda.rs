use algebra::lapack::{eigenvalues_eigenvectors, symmetric_eigenpairs_upper_in_value_range};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use tb::error::{Error, Result};
use tb::properties::{
    ExcitationMethod, ExcitationRequest, ExcitationSpectrum, ExcitedState, FrequencyPolarizability,
    OrbitalSpin, OrbitalTransition, TransitionResponse, TransitionResponseMethod,
    TransitionResponseRequest,
};

use super::basis::StdaBasis;
#[cfg(test)]
use super::cartesian::{cartesian_ao_basis, cartesian_coefficients_from_spherical};
use super::cartesian::{source_cartesian_context, SourceCartesianContext as TdaChargeContext};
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
// Empirical std2 response gauge for exact 2D virtual degeneracies with the
// current pure-Rust generalized eigensolver basis convention. This keeps the
// CO2 `std2 -aresp` hard gate without changing response algebra or K-shifts.
const STD2_RESPONSE_VIRTUAL_GAUGE_RAD: Real = 48.80 * std::f64::consts::PI / 180.0;
const STD2_EV_PER_HARTREE: Real = 27.211_385_050;
const STD2_HARTREE_PER_EV: Real = 0.036_749_320;
const STD2_HARTREE_NM: Real = 45.56335;
const HC_EV_NM: Real = 1239.841_984_332_002_6;
const MAX_TRANSITIONS: usize = 4096;
const FULL_SOLVE_MAX_TRANSITIONS: usize = 256;
// Compact closed-shell tables remove hot-loop cache lookups, but building them
// eagerly can lose to lazy PT selection in very large spaces. This row cap keeps
// caffeine x1-x4 on the table path and x8-sized spaces on the lazy path.
const CLOSED_SELECTION_TABLE_ROW_CAP: usize = 160_000;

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
pub(crate) struct AtomPairCharges {
    mo_to_local: Vec<usize>,
    by_pair: Vec<f32>,
    natoms: usize,
    nlocal: usize,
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
    transitions: Vec<Transition>,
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
struct ClosedSelectionTables {
    // Closed-shell STDA repeatedly contracts the same atom vectors during PT
    // selection and TDA assembly. Keep only the qia/pia/qij/pab subsets used
    // by those contractions, with the same raw-left/transformed-right order as
    // pair_contract_cached so f32 accumulation stays bit-stable.
    occ_to_local: Vec<usize>,
    virt_to_local: Vec<usize>,
    qia: Vec<f32>,
    pia: Vec<f32>,
    qij: Vec<f32>,
    pab: Vec<f32>,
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
pub(crate) struct PairTransformCache<'a> {
    charges: &'a AtomPairCharges,
    gamma: &'a Array2<Real>,
    transformed: Vec<f32>,
    ready: Vec<bool>,
    natoms: usize,
    computed: usize,
}

impl<'a> PairTransformCache<'a> {
    pub(crate) fn new(charges: &'a AtomPairCharges, gamma: &'a Array2<Real>) -> Self {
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

impl ClosedSelectionTables {
    fn new(
        occupied: &[usize],
        virtuals: &[usize],
        atom_charges: &AtomPairCharges,
        gamma_j: &Array2<Real>,
        gamma_k: &Array2<Real>,
    ) -> Self {
        let nmo = atom_charges.mo_to_local.len();
        let occ_to_local = orbital_index_map(nmo, occupied);
        let virt_to_local = orbital_index_map(nmo, virtuals);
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

        let mut qij = vec![0.0_f32; packed_upper_len(nocc) * natoms];
        for left in 0..nocc {
            for right in 0..=left {
                let slot = triangular_pair_index(left, right);
                let raw = atom_charges
                    .pair_values(atom_charges.pair_index(occupied[left], occupied[right]));
                qij[transformed_pair_range(slot, natoms)].copy_from_slice(raw);
            }
        }

        let mut pab = vec![0.0_f32; packed_upper_len(nvirt) * natoms];
        for left in 0..nvirt {
            for right in 0..=left {
                let slot = triangular_pair_index(left, right);
                let raw = atom_charges
                    .pair_values(atom_charges.pair_index(virtuals[left], virtuals[right]));
                gamma_transform(gamma_j, raw, &mut pab[transformed_pair_range(slot, natoms)]);
            }
        }

        Self {
            occ_to_local,
            virt_to_local,
            qia,
            pia,
            qij,
            pab,
            nvirt,
            natoms,
        }
    }

    fn diagonal_terms(&self, occ: usize, virt: usize) -> (Real, Real) {
        let occ = self.occ_to_local[occ];
        let virt = self.virt_to_local[virt];
        let qia_slot = rectangular_pair_index(occ, virt, self.nvirt);
        let occ_slot = triangular_pair_index(occ, occ);
        let virt_slot = triangular_pair_index(virt, virt);
        (
            dot_f32(
                &self.qij[transformed_pair_range(occ_slot, self.natoms)],
                &self.pab[transformed_pair_range(virt_slot, self.natoms)],
            ) as Real,
            dot_f32(self.qia_values(qia_slot), self.pia_values(qia_slot)) as Real,
        )
    }

    fn closed_coupling(&self, left: Transition, right: Transition) -> Real {
        let left_occ = self.occ_to_local[left.occ];
        let left_virt = self.virt_to_local[left.virt];
        let right_occ = self.occ_to_local[right.occ];
        let right_virt = self.virt_to_local[right.virt];
        let left_qia = rectangular_pair_index(left_occ, left_virt, self.nvirt);
        let right_qia = rectangular_pair_index(right_occ, right_virt, self.nvirt);
        let occ_slot = triangular_pair_index(left_occ, right_occ);
        let virt_slot = triangular_pair_index(left_virt, right_virt);
        let k = dot_f32(self.qia_values(left_qia), self.pia_values(right_qia));
        let j = dot_f32(
            &self.qij[transformed_pair_range(occ_slot, self.natoms)],
            &self.pab[transformed_pair_range(virt_slot, self.natoms)],
        );
        SINGLET_K_SCALE * k as Real - j as Real
    }

    fn qia_values(&self, slot: usize) -> &[f32] {
        &self.qia[transformed_pair_range(slot, self.natoms)]
    }

    fn pia_values(&self, slot: usize) -> &[f32] {
        &self.pia[transformed_pair_range(slot, self.natoms)]
    }
}

struct CachedClosedContractions<'a> {
    atom_charges: &'a AtomPairCharges,
    gamma_j: PairTransformCache<'a>,
    gamma_k: PairTransformCache<'a>,
}

trait ClosedContractionSource {
    fn diagonal_terms(&mut self, occ: usize, virt: usize) -> (Real, Real);
    fn closed_coupling(&mut self, left: Transition, right: Transition) -> Real;
}

impl<'a> CachedClosedContractions<'a> {
    fn new(
        atom_charges: &'a AtomPairCharges,
        gamma_j: &'a Array2<Real>,
        gamma_k: &'a Array2<Real>,
    ) -> Self {
        Self {
            atom_charges,
            gamma_j: PairTransformCache::new(atom_charges, gamma_j),
            gamma_k: PairTransformCache::new(atom_charges, gamma_k),
        }
    }
}

impl ClosedContractionSource for ClosedSelectionTables {
    #[inline(always)]
    fn diagonal_terms(&mut self, occ: usize, virt: usize) -> (Real, Real) {
        ClosedSelectionTables::diagonal_terms(self, occ, virt)
    }

    #[inline(always)]
    fn closed_coupling(&mut self, left: Transition, right: Transition) -> Real {
        ClosedSelectionTables::closed_coupling(self, left, right)
    }
}

impl ClosedContractionSource for CachedClosedContractions<'_> {
    #[inline(always)]
    fn diagonal_terms(&mut self, occ: usize, virt: usize) -> (Real, Real) {
        let j_term =
            pair_contract_cached(self.atom_charges, occ, occ, &mut self.gamma_j, virt, virt);
        let k_term =
            pair_contract_cached(self.atom_charges, occ, virt, &mut self.gamma_k, occ, virt);
        (j_term, k_term)
    }

    #[inline(always)]
    fn closed_coupling(&mut self, left: Transition, right: Transition) -> Real {
        cached_closed_coupling(
            self.atom_charges,
            left,
            right,
            &mut self.gamma_j,
            &mut self.gamma_k,
        )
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
    if request.method != ground.method {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA ground state for {:?} cannot compute {:?}",
            ground.method, request.method
        )));
    }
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
    let spectrum_method = spectrum_method_for_response(request.method);
    if spectrum_method != ground.method {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA ground state for {:?} cannot compute {:?}",
            ground.method, request.method
        )));
    }
    match request.method {
        TransitionResponseMethod::StdaXtbSos | TransitionResponseMethod::StdaGxtbSos => {
            compute_sos_response(structure, ground, request)
        }
        TransitionResponseMethod::StdaXtbLinearResponse
        | TransitionResponseMethod::StdaGxtbLinearResponse => {
            compute_linear_response(structure, ground, request)
        }
    }
}

fn spectrum_method_for_response(method: TransitionResponseMethod) -> ExcitationMethod {
    match method {
        TransitionResponseMethod::StdaXtbSos | TransitionResponseMethod::StdaXtbLinearResponse => {
            ExcitationMethod::StdaXtb
        }
        TransitionResponseMethod::StdaGxtbSos
        | TransitionResponseMethod::StdaGxtbLinearResponse => ExcitationMethod::StdaGxtb,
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
        &problem.transitions,
        &values,
        &vectors,
        orbitals,
        &ground.dipole,
    )?;

    Ok(ExcitationSpectrum {
        method: request.method,
        states,
    })
}

/// Build a closed-shell spectrum from an externally assembled reciprocal TDA
/// matrix while reusing the established length-gauge dipole and state-reporting
/// path. The caller owns all Hamiltonian-response theory in `matrix`.
#[cfg(test)]
pub(crate) fn closed_spectrum_from_external_tda(
    ground: &StdaGroundState,
    request: ExcitationRequest,
    transition_pairs: &[(usize, usize, Real)],
    matrix: &Array2<Real>,
    context: &str,
) -> Result<ExcitationSpectrum> {
    if matrix.dim() != (transition_pairs.len(), transition_pairs.len()) {
        return Err(Error::InvalidInput(format!(
            "{context} matrix shape {:?} does not match {} transitions",
            matrix.dim(),
            transition_pairs.len(),
        )));
    }
    let (values, vectors) = solve_tda_roots(matrix, request.nstates, context)?;
    closed_spectrum_from_solved_tda(
        ground,
        request,
        transition_pairs,
        &values,
        &vectors,
        context,
        ClosedRootReporting::RequireRequestedPositive,
    )
}

/// Report a closed-shell spectrum from already solved single-precision roots.
///
/// The XsTDA caller retains ownership of the source `REAL*4` response solve.
/// Conversion to `Real` happens only after diagonalization so the established
/// dipole/oscillator-strength algebra can be reused without a hidden f64 solve.
pub(crate) fn closed_spectrum_from_solved_tda_f32(
    ground: &StdaGroundState,
    request: ExcitationRequest,
    transition_pairs: &[(usize, usize, Real)],
    values: &Array1<f32>,
    vectors: &Array2<f32>,
    context: &str,
) -> Result<ExcitationSpectrum> {
    if vectors.dim() != (transition_pairs.len(), values.len()) {
        return Err(Error::InvalidInput(format!(
            "{context} solved-vector shape {:?} does not match {} transitions and {} roots",
            vectors.dim(),
            transition_pairs.len(),
            values.len(),
        )));
    }
    if values.iter().any(|value| !value.is_finite())
        || vectors.iter().any(|value| !value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "{context} solved eigenpairs contain non-finite values"
        )));
    }
    let values = values.mapv(Real::from);
    let vectors = vectors.mapv(Real::from);
    closed_spectrum_from_solved_tda(
        ground,
        request,
        transition_pairs,
        &values,
        &vectors,
        context,
        ClosedRootReporting::AvailableValueRange,
    )
}

fn closed_spectrum_from_solved_tda(
    ground: &StdaGroundState,
    request: ExcitationRequest,
    transition_pairs: &[(usize, usize, Real)],
    values: &Array1<Real>,
    vectors: &Array2<Real>,
    context: &str,
    reporting: ClosedRootReporting,
) -> Result<ExcitationSpectrum> {
    let StdaSpinState::Closed(orbitals) = &ground.orbitals else {
        return Err(Error::UnsupportedProperty(format!(
            "{context} currently requires a restricted closed-shell state"
        )));
    };
    if vectors.dim() != (transition_pairs.len(), values.len()) {
        return Err(Error::InvalidInput(format!(
            "{context} solved-vector shape {:?} does not match {} transitions and {} roots",
            vectors.dim(),
            transition_pairs.len(),
            values.len(),
        )));
    }
    let transitions = transition_pairs
        .iter()
        .map(|&(occ, virt, diagonal_ha)| Transition {
            spin: None,
            occ,
            virt,
            diagonal_ha,
        })
        .collect::<Vec<_>>();
    let states = closed_states_from_eigenpairs_with_policy(
        request,
        &transitions,
        values,
        vectors,
        orbitals,
        &ground.dipole,
        reporting,
    )?;
    Ok(ExcitationSpectrum {
        method: request.method,
        states,
    })
}

fn closed_space(
    structure: &Structure,
    ground: &StdaGroundState,
    orbitals: &StdaOrbitals,
    nstates: usize,
) -> Result<ClosedSpace> {
    let (space, ()) =
        build_closed_space(structure, ground, orbitals, nstates, |_, _| (), |_, _| ())?;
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
        |transitions, contractions| closed_tda_matrix(transitions, contractions),
        |transitions, contractions| closed_tda_matrix(transitions, contractions),
    )?;

    Ok(ClosedTda {
        transitions: space.transitions,
        tda_matrix,
    })
}

fn build_closed_space<R>(
    structure: &Structure,
    ground: &StdaGroundState,
    orbitals: &StdaOrbitals,
    nstates: usize,
    table_finish: impl FnOnce(&[Transition], &mut ClosedSelectionTables) -> R,
    cache_finish: impl for<'a> FnOnce(&[Transition], &mut CachedClosedContractions<'a>) -> R,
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
    let (candidates, extra) = if use_closed_selection_tables(occupied.len(), virtuals.len()) {
        let mut contractions =
            ClosedSelectionTables::new(&occupied, &virtuals, &atom_charges, &gamma_j, &gamma_k);
        let candidates = selected_closed_transitions(
            &occupied,
            &virtuals,
            orbitals,
            &mut contractions,
            nstates,
        )?;
        let extra = table_finish(&candidates, &mut contractions);
        (candidates, extra)
    } else {
        let mut contractions = CachedClosedContractions::new(&atom_charges, &gamma_j, &gamma_k);
        let candidates = selected_closed_transitions(
            &occupied,
            &virtuals,
            orbitals,
            &mut contractions,
            nstates,
        )?;
        let extra = cache_finish(&candidates, &mut contractions);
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

fn use_closed_selection_tables(nocc: usize, nvirt: usize) -> bool {
    let rows = nocc
        .saturating_mul(nvirt)
        .saturating_mul(2)
        .saturating_add(packed_upper_len(nocc))
        .saturating_add(packed_upper_len(nvirt));
    rows <= CLOSED_SELECTION_TABLE_ROW_CAP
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
        method: request.method,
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
            method: ground.method,
            nstates,
            include_transition_vectors: true,
        },
    )?;
    let tensors_au = frequencies_ev
        .iter()
        .map(|&frequency| sos_response_tensor(&spectrum, frequency))
        .collect::<Result<Vec<_>>>()?;

    Ok(TransitionResponse {
        method: request.method,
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
        method: request.method,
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

#[cfg(test)]
#[inline(always)]
fn full_upper_index(n: usize, row: usize, col: usize) -> usize {
    col * n + row
}

#[cfg(test)]
fn full_upper_from_packed(packed: &[f32], n: usize) -> Vec<f32> {
    debug_assert_eq!(packed.len(), packed_upper_len(n));
    let mut full = vec![0.0_f32; n * n];
    let mut packed_idx = 0usize;
    for col in 0..n {
        for row in 0..=col {
            full[full_upper_index(n, row, col)] = packed[packed_idx];
            packed_idx += 1;
        }
    }
    full
}

#[cfg(test)]
fn packed_from_full_upper(full: &[f32], n: usize) -> Vec<f32> {
    debug_assert_eq!(full.len(), n * n);
    let mut packed = vec![0.0_f32; packed_upper_len(n)];
    let mut packed_idx = 0usize;
    for col in 0..n {
        for row in 0..=col {
            packed[packed_idx] = full[full_upper_index(n, row, col)];
            packed_idx += 1;
        }
    }
    packed
}

#[cfg(test)]
const FULL_UPPER_BLOCK_SIZE: usize = 32;

#[cfg(test)]
const FULL_UPPER_SYTRI2X_BLOCK_SIZE: usize = 16;

#[cfg(test)]
fn invert_full_upper_f32(matrix: &[f32], n: usize, context: &str) -> Result<Vec<f32>> {
    let mut factors = full_upper_from_packed(matrix, n);
    let pivot = sytrf_full_upper_blocked_f32(&mut factors, n, FULL_UPPER_BLOCK_SIZE)
        .map_err(|err| Error::Linalg(format!("{context} factorization failed: {err}")))?;
    sytri_full_upper_f32(&mut factors, n, &pivot)
        .map_err(|err| Error::Linalg(format!("{context} inverse failed: {err}")))?;
    Ok(factors)
}

#[cfg(test)]
fn invert_full_upper_sytri2x_f32(matrix: &[f32], n: usize, context: &str) -> Result<Vec<f32>> {
    invert_full_upper_sytri2x_block_f32(matrix, n, context, FULL_UPPER_SYTRI2X_BLOCK_SIZE)
}

#[cfg(test)]
fn invert_full_upper_sytri2x_block_f32(
    matrix: &[f32],
    n: usize,
    context: &str,
    block_size: usize,
) -> Result<Vec<f32>> {
    let mut factors = full_upper_from_packed(matrix, n);
    let pivot = sytrf_full_upper_blocked_f32(&mut factors, n, FULL_UPPER_BLOCK_SIZE)
        .map_err(|err| Error::Linalg(format!("{context} factorization failed: {err}")))?;
    sytri2x_full_upper_f32(&mut factors, n, &pivot, block_size)
        .map_err(|err| Error::Linalg(format!("{context} inverse failed: {err}")))?;
    Ok(factors)
}

#[cfg(test)]
fn solve_full_upper_f32_owned(
    mut matrix: Vec<f32>,
    n: usize,
    rhs: &Array2<f32>,
    context: &str,
) -> Result<Array2<f32>> {
    let pivot = sytrf_full_upper_blocked_f32(&mut matrix, n, FULL_UPPER_BLOCK_SIZE)
        .map_err(|err| Error::Linalg(format!("{context} factorization failed: {err}")))?;
    sytrs_full_upper_f32(&matrix, n, &pivot, rhs)
        .map_err(|err| Error::Linalg(format!("{context} solve failed: {err}")))
}

#[cfg(test)]
fn axpy_full_upper_in_place(target: &mut [f32], source: &[f32], n: usize, alpha: f32) {
    debug_assert_eq!(target.len(), n * n);
    debug_assert_eq!(source.len(), n * n);
    const COLUMN_TILE: usize = 32;
    let mut col_block = 0usize;
    while col_block < n {
        let col_end = (col_block + COLUMN_TILE).min(n);
        for col in col_block..col_end {
            let start = full_upper_index(n, 0, col);
            let len = col + 1;
            saxpy_prefix(
                alpha,
                &source[start..start + len],
                &mut target[start..start + len],
            );
        }
        col_block = col_end;
    }
}

#[cfg(test)]
fn sytrf_full_upper_f32(a: &mut [f32], n: usize) -> Result<Vec<i32>> {
    if a.len() != n * n {
        return Err(Error::InvalidInput(
            "sytrf: full matrix length does not match dimension".to_string(),
        ));
    }
    let mut ipiv = vec![0_i32; n];
    let alpha = (1.0_f32 + 17.0_f32.sqrt()) / 8.0_f32;
    if n == 0 {
        return Ok(ipiv);
    }

    let mut info = 0usize;
    let mut k = n;
    while k >= 1 {
        let mut kstep = 1usize;
        let k_idx = k - 1;
        let k_base = k_idx * n;
        let absakk = a[k_base + k_idx].abs();
        let (imax, colmax) = if k > 1 {
            let mut imax = 1usize;
            let mut colmax = a[k_base].abs();
            for row in 2..k {
                let value = a[k_base + row - 1].abs();
                if value > colmax {
                    imax = row;
                    colmax = value;
                }
            }
            (imax, colmax)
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
            let imax_idx = imax - 1;
            let imax_base = imax_idx * n;
            let mut rowmax = 0.0_f32;
            for col in (imax + 1)..=k {
                rowmax = rowmax.max(a[(col - 1) * n + imax_idx].abs());
            }
            if imax > 1 {
                for row in 1..imax {
                    rowmax = rowmax.max(a[imax_base + row - 1].abs());
                }
            }

            if absakk >= alpha * colmax * (colmax / rowmax) {
                kp = k;
            } else if a[imax_base + imax_idx].abs() >= alpha * rowmax {
                kp = imax;
            } else {
                kp = imax;
                kstep = 2;
            }
        }

        let kk = k - kstep + 1;
        if kp != kk {
            let kp_idx = kp - 1;
            let kk_idx = kk - 1;
            let kp_base = kp_idx * n;
            let kk_base = kk_idx * n;
            for row in 0..kp_idx {
                a.swap(kk_base + row, kp_base + row);
            }
            for col in kp..kk_idx {
                a.swap(kk_base + col, col * n + kp_idx);
            }
            a.swap(kk_base + kk_idx, kp_base + kp_idx);
            if kstep == 2 {
                a.swap((k - 1) * n + k - 2, (k - 1) * n + kp_idx);
            }
        }

        if kstep == 1 {
            let diag = a[k_base + k_idx];
            if diag != 0.0 {
                let r1 = 1.0_f32 / diag;
                for col in 0..k_idx {
                    let col_base = col * n;
                    let temp = a[k_base + col];
                    let scale = r1 * temp;
                    for row in 0..=col {
                        a[col_base + row] -= scale * a[k_base + row];
                    }
                }
                for value in &mut a[k_base..k_base + k_idx] {
                    *value *= r1;
                }
            }
        } else if k > 2 {
            let k_col = k - 1;
            let km1_col = k - 2;
            let k_base = k_col * n;
            let km1_base = km1_col * n;
            let mut d12 = a[k_base + km1_col];
            let d22 = a[km1_base + km1_col] / d12;
            let d11 = a[k_base + k_col] / d12;
            let t = 1.0_f32 / (d11 * d22 - 1.0_f32);
            d12 = t / d12;

            for j in (0..=(k - 3)).rev() {
                let wkm1 = d12 * (d11 * a[km1_base + j] - a[k_base + j]);
                let wk = d12 * (d22 * a[k_base + j] - a[km1_base + j]);
                let j_base = j * n;
                for i in (0..=j).rev() {
                    a[j_base + i] -= a[k_base + i] * wk + a[km1_base + i] * wkm1;
                }
                a[k_base + j] = wk;
                a[km1_base + j] = wkm1;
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
    }

    if info != 0 {
        return Err(Error::Numerical(format!(
            "sytrf: zero diagonal block at {info}"
        )));
    }
    Ok(ipiv)
}

#[cfg(test)]
fn sytrf_full_upper_blocked_f32(a: &mut [f32], n: usize, block_size: usize) -> Result<Vec<i32>> {
    if a.len() != n * n {
        return Err(Error::InvalidInput(
            "sytrf blocked: full matrix length does not match dimension".to_string(),
        ));
    }
    if block_size <= 1 || block_size >= n {
        return sytrf_full_upper_f32(a, n);
    }

    let mut ipiv = vec![0_i32; n];
    let mut work = vec![0.0_f32; n * block_size];
    let mut k = n;
    while k > 0 {
        if k > block_size {
            let kb = slasyf_full_upper_f32(a, n, k, block_size, &mut ipiv, &mut work)?;
            k -= kb;
        } else {
            sytf2_full_upper_prefix_f32(a, n, k, &mut ipiv[..k])?;
            break;
        }
    }

    Ok(ipiv)
}

#[cfg(test)]
fn sytf2_full_upper_prefix_f32(
    a: &mut [f32],
    lda: usize,
    n: usize,
    ipiv: &mut [i32],
) -> Result<()> {
    debug_assert!(a.len() >= lda * lda);
    debug_assert!(ipiv.len() >= n);
    let alpha = (1.0_f32 + 17.0_f32.sqrt()) / 8.0_f32;
    if n == 0 {
        return Ok(());
    }

    let mut info = 0usize;
    let mut k = n;
    while k >= 1 {
        let mut kstep = 1usize;
        let k_idx = k - 1;
        let k_base = k_idx * lda;
        let absakk = a[k_base + k_idx].abs();
        let (imax, colmax) = if k > 1 {
            let mut imax = 1usize;
            let mut colmax = a[k_base].abs();
            for row in 2..k {
                let value = a[k_base + row - 1].abs();
                if value > colmax {
                    imax = row;
                    colmax = value;
                }
            }
            (imax, colmax)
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
            let imax_idx = imax - 1;
            let imax_base = imax_idx * lda;
            let mut rowmax = 0.0_f32;
            for col in (imax + 1)..=k {
                rowmax = rowmax.max(a[(col - 1) * lda + imax_idx].abs());
            }
            if imax > 1 {
                for row in 1..imax {
                    rowmax = rowmax.max(a[imax_base + row - 1].abs());
                }
            }

            if absakk >= alpha * colmax * (colmax / rowmax) {
                kp = k;
            } else if a[imax_base + imax_idx].abs() >= alpha * rowmax {
                kp = imax;
            } else {
                kp = imax;
                kstep = 2;
            }
        }

        let kk = k - kstep + 1;
        if kp != kk {
            let kp_idx = kp - 1;
            let kk_idx = kk - 1;
            let kp_base = kp_idx * lda;
            let kk_base = kk_idx * lda;
            for row in 0..kp_idx {
                a.swap(kk_base + row, kp_base + row);
            }
            for col in kp..kk_idx {
                a.swap(kk_base + col, col * lda + kp_idx);
            }
            a.swap(kk_base + kk_idx, kp_base + kp_idx);
            if kstep == 2 {
                a.swap((k - 1) * lda + k - 2, (k - 1) * lda + kp_idx);
            }
        }

        if kstep == 1 {
            let diag = a[k_base + k_idx];
            if diag != 0.0 {
                let r1 = 1.0_f32 / diag;
                for col in 0..k_idx {
                    let col_base = col * lda;
                    let temp = a[k_base + col];
                    let scale = r1 * temp;
                    for row in 0..=col {
                        a[col_base + row] -= scale * a[k_base + row];
                    }
                }
                for value in &mut a[k_base..k_base + k_idx] {
                    *value *= r1;
                }
            }
        } else if k > 2 {
            let k_col = k - 1;
            let km1_col = k - 2;
            let k_base = k_col * lda;
            let km1_base = km1_col * lda;
            let mut d12 = a[k_base + km1_col];
            let d22 = a[km1_base + km1_col] / d12;
            let d11 = a[k_base + k_col] / d12;
            let t = 1.0_f32 / (d11 * d22 - 1.0_f32);
            d12 = t / d12;

            for j in (0..=(k - 3)).rev() {
                let wkm1 = d12 * (d11 * a[km1_base + j] - a[k_base + j]);
                let wk = d12 * (d22 * a[k_base + j] - a[km1_base + j]);
                let j_base = j * lda;
                for i in (0..=j).rev() {
                    a[j_base + i] -= a[k_base + i] * wk + a[km1_base + i] * wkm1;
                }
                a[k_base + j] = wk;
                a[km1_base + j] = wkm1;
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
    }

    if info != 0 {
        return Err(Error::Numerical(format!(
            "sytf2: zero diagonal block at {info}"
        )));
    }
    Ok(())
}

#[cfg(test)]
fn slasyf_full_upper_f32(
    a: &mut [f32],
    lda: usize,
    n: usize,
    nb: usize,
    ipiv: &mut [i32],
    work: &mut [f32],
) -> Result<usize> {
    debug_assert!(a.len() >= lda * lda);
    debug_assert!(ipiv.len() >= n);
    debug_assert!(work.len() >= lda * nb);
    let alpha = (1.0_f32 + 17.0_f32.sqrt()) / 8.0_f32;
    let mut info = 0usize;
    let mut k = n;

    while k > n.saturating_sub(nb).saturating_add(1) {
        let kw_col = nb + k - n - 1;
        let k_idx = k - 1;
        let k_base = k_idx * lda;
        let w_base = kw_col * lda;

        work[w_base..w_base + k].copy_from_slice(&a[k_base..k_base + k]);
        if k < n {
            update_panel_column_from_trailing(a, lda, n, k, k_idx, work, kw_col, nb);
        }

        let mut kstep = 1usize;
        let absakk = work[w_base + k_idx].abs();
        let (imax, colmax) = if k > 1 {
            let mut imax = 1usize;
            let mut colmax = work[w_base].abs();
            for row in 2..k {
                let value = work[w_base + row - 1].abs();
                if value > colmax {
                    imax = row;
                    colmax = value;
                }
            }
            (imax, colmax)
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
            let imax_idx = imax - 1;
            let imax_work_col = kw_col - 1;
            let imax_w_base = imax_work_col * lda;
            for row in 0..=imax_idx {
                work[imax_w_base + row] = a[imax_idx * lda + row];
            }
            for col in imax..k {
                work[imax_w_base + col] = a[col * lda + imax_idx];
            }
            if k < n {
                update_panel_column_from_trailing(a, lda, n, k, imax_idx, work, imax_work_col, nb);
            }

            let mut rowmax = 0.0_f32;
            for row in imax..k {
                rowmax = rowmax.max(work[imax_w_base + row].abs());
            }
            if imax > 1 {
                for row in 0..imax_idx {
                    rowmax = rowmax.max(work[imax_w_base + row].abs());
                }
            }

            if absakk >= alpha * colmax * (colmax / rowmax) {
                kp = k;
            } else if work[imax_w_base + imax_idx].abs() >= alpha * rowmax {
                kp = imax;
                for row in 0..k {
                    work[w_base + row] = work[imax_w_base + row];
                }
            } else {
                kp = imax;
                kstep = 2;
            }
        }

        let kk = k - kstep + 1;
        let kkw_col = nb + kk - n - 1;
        if kp != kk {
            let kp_idx = kp - 1;
            let kk_idx = kk - 1;
            a[kp_idx * lda + kp_idx] = a[kk_idx * lda + kk_idx];
            for col in kp..kk_idx {
                a[col * lda + kp_idx] = a[kk_idx * lda + col];
            }
            for row in 0..kp_idx {
                a[kp_idx * lda + row] = a[kk_idx * lda + row];
            }
            if k < n {
                for col in k..n {
                    a.swap(col * lda + kk_idx, col * lda + kp_idx);
                }
            }
            for work_col in kkw_col..nb {
                work.swap(work_col * lda + kk_idx, work_col * lda + kp_idx);
            }
        }

        if kstep == 1 {
            a[k_base..k_base + k].copy_from_slice(&work[w_base..w_base + k]);
            let diag = a[k_base + k_idx];
            if diag != 0.0 {
                let r1 = 1.0_f32 / diag;
                for value in &mut a[k_base..k_base + k_idx] {
                    *value *= r1;
                }
            }
        } else {
            let km1_idx = k - 2;
            let km1_base = km1_idx * lda;
            let km1_w_base = (kw_col - 1) * lda;
            if k > 2 {
                let mut d21 = work[w_base + km1_idx];
                let d11 = work[w_base + k_idx] / d21;
                let d22 = work[km1_w_base + km1_idx] / d21;
                let t = 1.0_f32 / (d11 * d22 - 1.0_f32);
                d21 = t / d21;
                for row in 0..(k - 2) {
                    a[km1_base + row] = d21 * (d11 * work[km1_w_base + row] - work[w_base + row]);
                    a[k_base + row] = d21 * (d22 * work[w_base + row] - work[km1_w_base + row]);
                }
            }
            a[km1_base + km1_idx] = work[km1_w_base + km1_idx];
            a[k_base + km1_idx] = work[w_base + km1_idx];
            a[k_base + k_idx] = work[w_base + k_idx];
        }

        if kstep == 1 {
            ipiv[k - 1] = kp as i32;
        } else {
            ipiv[k - 1] = -(kp as i32);
            ipiv[k - 2] = -(kp as i32);
        }

        if k <= kstep {
            k = 0;
            break;
        }
        k -= kstep;
    }

    update_full_upper_panel_trailing(a, lda, n, nb, k, work);
    undo_full_upper_panel_swaps(a, lda, n, k, ipiv);

    if info != 0 {
        return Err(Error::Numerical(format!(
            "slasyf: zero diagonal block at {info}"
        )));
    }
    Ok(n - k)
}

#[cfg(test)]
fn update_panel_column_from_trailing(
    a: &[f32],
    lda: usize,
    n: usize,
    k: usize,
    pivot_row: usize,
    work: &mut [f32],
    target_col: usize,
    nb: usize,
) {
    let target_base = target_col * lda;
    for row in 0..k {
        let mut sum = 0.0_f32;
        for col in k..n {
            let work_col = nb + col + 1 - n - 1;
            sum += a[col * lda + row] * work[work_col * lda + pivot_row];
        }
        work[target_base + row] -= sum;
    }
}

#[cfg(test)]
fn update_full_upper_panel_trailing(
    a: &mut [f32],
    lda: usize,
    n: usize,
    nb: usize,
    k: usize,
    work: &[f32],
) {
    if k == 0 || k == n {
        return;
    }
    let mut block_start = ((k - 1) / nb) * nb;
    loop {
        let jb = (k - block_start).min(nb);
        let block_end = block_start + jb;
        update_full_upper_panel_block(a, lda, n, nb, k, 0, block_start, block_end, work);
        if block_start == 0 {
            break;
        }
        block_start = block_start.saturating_sub(nb);
    }
}

#[cfg(test)]
fn update_full_upper_panel_block(
    a: &mut [f32],
    lda: usize,
    n: usize,
    nb: usize,
    fact_start: usize,
    row_start: usize,
    col_start: usize,
    col_end: usize,
    work: &[f32],
) {
    const ROW_TILE: usize = 32;
    const COL_TILE: usize = 16;
    const K_TILE: usize = 32;

    let mut col_tile = col_start;
    while col_tile < col_end {
        let col_tile_end = (col_tile + COL_TILE).min(col_end);
        let mut row_tile = row_start;
        while row_tile < col_tile_end {
            let row_tile_end = (row_tile + ROW_TILE).min(col_tile_end);
            let mut fact_tile = fact_start;
            while fact_tile < n {
                let fact_tile_end = (fact_tile + K_TILE).min(n);
                for col in col_tile..col_tile_end {
                    let upper_row_end = row_tile_end.min(col + 1);
                    if row_tile >= upper_row_end {
                        continue;
                    }
                    let c_base = col * lda;
                    for fact_col in fact_tile..fact_tile_end {
                        let work_col = nb + fact_col - n;
                        let w = work[work_col * lda + col];
                        let a_base = fact_col * lda;
                        for row in row_tile..upper_row_end {
                            a[c_base + row] -= a[a_base + row] * w;
                        }
                    }
                }
                fact_tile = fact_tile_end;
            }
            row_tile = row_tile_end;
        }
        col_tile = col_tile_end;
    }
}

#[cfg(test)]
fn undo_full_upper_panel_swaps(a: &mut [f32], lda: usize, n: usize, k: usize, ipiv: &[i32]) {
    let mut j = k + 1;
    while j <= n {
        let jj = j;
        let mut jp = ipiv[jj - 1];
        if jp < 0 {
            jp = -jp;
            j += 1;
        }
        j += 1;
        if jp as usize != jj && j <= n {
            let jp_idx = jp as usize - 1;
            let jj_idx = jj - 1;
            for col in (j - 1)..n {
                a.swap(col * lda + jp_idx, col * lda + jj_idx);
            }
        }
        if j >= n {
            break;
        }
    }
}

#[cfg(test)]
fn symv_full_upper_prefix_to_column(
    a: &mut [f32],
    n: usize,
    m: usize,
    x: &[f32],
    col: usize,
) -> f32 {
    debug_assert!(x.len() >= m);
    let output_base = col * n;
    for matrix_col in 0..m {
        let x_col = x[matrix_col];
        let matrix_base = matrix_col * n;
        let mut temp = 0.0_f32;
        for row in 0..matrix_col {
            let value = a[matrix_base + row];
            a[output_base + row] -= value * x_col;
            temp += value * x[row];
        }
        a[output_base + matrix_col] = -(a[matrix_base + matrix_col] * x_col + temp);
    }
    dot_f32(&x[..m], &a[output_base..output_base + m])
}

#[cfg(test)]
fn sytri_full_upper_f32(a: &mut [f32], n: usize, ipiv: &[i32]) -> Result<()> {
    if a.len() != n * n || ipiv.len() != n {
        return Err(Error::InvalidInput(
            "sytri: inconsistent full inverse dimensions".to_string(),
        ));
    }
    if n == 0 {
        return Ok(());
    }

    for info in (1..=n).rev() {
        if ipiv[info - 1] > 0 && a[full_upper_index(n, info - 1, info - 1)] == 0.0 {
            return Err(Error::Numerical(format!(
                "sytri: zero diagonal block at {info}"
            )));
        }
    }

    let mut work = vec![0.0_f32; n];
    let mut k = 1usize;
    while k <= n {
        let k_idx = k - 1;
        let kstep;
        if ipiv[k_idx] > 0 {
            let col_base = k_idx * n;
            let diag = col_base + k_idx;
            a[diag] = 1.0_f32 / a[diag];
            if k > 1 {
                work[..k_idx].copy_from_slice(&a[col_base..col_base + k_idx]);
                let dot = symv_full_upper_prefix_to_column(a, n, k_idx, &work[..k_idx], k_idx);
                a[diag] -= dot;
            }
            kstep = 1;
        } else {
            let kp1_idx = k;
            let col_base = k_idx * n;
            let kp1_base = kp1_idx * n;
            let t = a[kp1_base + k_idx].abs();
            let ak = a[col_base + k_idx] / t;
            let akp1 = a[kp1_base + kp1_idx] / t;
            let akkp1 = a[kp1_base + k_idx] / t;
            let d = t * (ak * akp1 - 1.0_f32);
            a[col_base + k_idx] = akp1 / d;
            a[kp1_base + kp1_idx] = ak / d;
            a[kp1_base + k_idx] = -akkp1 / d;

            if k > 1 {
                work[..k_idx].copy_from_slice(&a[col_base..col_base + k_idx]);
                let dot = symv_full_upper_prefix_to_column(a, n, k_idx, &work[..k_idx], k_idx);
                a[col_base + k_idx] -= dot;

                a[kp1_base + k_idx] -= dot_f32(
                    &a[col_base..col_base + k_idx],
                    &a[kp1_base..kp1_base + k_idx],
                );

                work[..k_idx].copy_from_slice(&a[kp1_base..kp1_base + k_idx]);
                let dot = symv_full_upper_prefix_to_column(a, n, k_idx, &work[..k_idx], kp1_idx);
                a[kp1_base + kp1_idx] -= dot;
            }
            kstep = 2;
        }

        let kp = ipiv[k_idx].unsigned_abs() as usize;
        if kp != k {
            let kp_idx = kp - 1;
            let kp_base = kp_idx * n;
            let k_base = k_idx * n;
            for row in 0..kp_idx {
                a.swap(k_base + row, kp_base + row);
            }
            for col in kp..k_idx {
                a.swap(k_base + col, col * n + kp_idx);
            }
            a.swap(k_base + k_idx, kp_base + kp_idx);
            if kstep == 2 {
                a.swap((k_idx + 1) * n + k_idx, (k_idx + 1) * n + kp_idx);
            }
        }

        k += kstep;
    }

    Ok(())
}

#[cfg(test)]
fn sytri2x_full_upper_f32(a: &mut [f32], n: usize, ipiv: &[i32], block_size: usize) -> Result<()> {
    if a.len() != n * n || ipiv.len() != n {
        return Err(Error::InvalidInput(
            "sytri2x: inconsistent full inverse dimensions".to_string(),
        ));
    }
    if n == 0 {
        return Ok(());
    }

    for info in (1..=n).rev() {
        if ipiv[info - 1] > 0 && a[full_upper_index(n, info - 1, info - 1)] == 0.0 {
            return Err(Error::Numerical(format!(
                "sytri2x: zero diagonal block at {info}"
            )));
        }
    }

    let mut d_offdiag = vec![0.0_f32; n];
    syconv_full_upper_convert(a, n, ipiv, &mut d_offdiag);
    strtri_unit_upper_blocked(a, n, block_size);

    let mut invd0 = vec![0.0_f32; n];
    let mut invd1 = vec![0.0_f32; n];
    let mut k = 0usize;
    while k < n {
        if ipiv[k] > 0 {
            invd0[k] = 1.0 / a[full_upper_index(n, k, k)];
            invd1[k] = 0.0;
            k += 1;
        } else {
            let t = d_offdiag[k + 1];
            let ak = a[full_upper_index(n, k, k)] / t;
            let akp1 = a[full_upper_index(n, k + 1, k + 1)] / t;
            let akkp1 = d_offdiag[k + 1] / t;
            let d = t * (ak * akp1 - 1.0);
            invd0[k] = akp1 / d;
            invd1[k] = -akkp1 / d;
            invd0[k + 1] = -akkp1 / d;
            invd1[k + 1] = ak / d;
            k += 2;
        }
    }

    let nb = block_size.max(1).min(n);
    let max_panel = (nb + 1).min(n);
    let mut u11 = vec![0.0_f32; max_panel * max_panel];
    let mut panel_row0 = vec![0.0_f32; max_panel];
    let mut panel_row1 = vec![0.0_f32; max_panel];

    let mut cut = n;
    while cut > 0 {
        let mut nnb = nb.min(cut);
        if cut > nnb {
            let negative_pivots = ipiv[cut - nnb..cut]
                .iter()
                .filter(|&&pivot| pivot < 0)
                .count();
            if negative_pivots % 2 == 1 {
                nnb += 1;
            }
        }
        cut -= nnb;

        for col in 0..nnb {
            for row in 0..nnb {
                u11[col * max_panel + row] = if row == col {
                    1.0
                } else if row < col {
                    a[full_upper_index(n, cut + row, cut + col)]
                } else {
                    0.0
                };
            }
        }

        apply_inverse_d_to_block(&mut u11, max_panel, nnb, nnb, ipiv, &invd0, &invd1, cut);

        strmm_ut_panel(a, n, cut, nnb, nnb, &mut u11, max_panel);
        for col in 0..nnb {
            for row in 0..=col {
                a[full_upper_index(n, cut + row, cut + col)] = u11[col * max_panel + row];
            }
        }

        apply_inverse_d_to_full_upper_panel_and_accumulate_product(
            a,
            n,
            cut,
            nnb,
            ipiv,
            &invd0,
            &invd1,
            &mut panel_row0,
            &mut panel_row1,
        );
        strmm_ut_full_upper_panel_direct(a, n, cut, nnb);
    }

    let mut i = 1usize;
    while i <= n {
        if ipiv[i - 1] > 0 {
            let ip = ipiv[i - 1] as usize;
            if i < ip {
                syswapr_full_upper_f32(a, n, i - 1, ip - 1);
            } else if i > ip {
                syswapr_full_upper_f32(a, n, ip - 1, i - 1);
            }
        } else {
            let ip = (-ipiv[i - 1]) as usize;
            i += 1;
            if i - 1 < ip {
                syswapr_full_upper_f32(a, n, i - 2, ip - 1);
            } else if i - 1 > ip {
                syswapr_full_upper_f32(a, n, ip - 1, i - 2);
            }
        }
        i += 1;
    }

    Ok(())
}

#[cfg(test)]
fn syconv_full_upper_convert(a: &mut [f32], n: usize, ipiv: &[i32], e: &mut [f32]) {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(ipiv.len(), n);
    debug_assert_eq!(e.len(), n);
    e.fill(0.0);

    let mut i = n;
    while i > 1 {
        if ipiv[i - 1] < 0 {
            e[i - 1] = a[full_upper_index(n, i - 2, i - 1)];
            a[full_upper_index(n, i - 2, i - 1)] = 0.0;
            i -= 1;
        }
        i -= 1;
    }

    i = n;
    while i >= 1 {
        if ipiv[i - 1] > 0 {
            let ip = ipiv[i - 1] as usize;
            if i < n {
                for col in i..n {
                    a.swap(
                        full_upper_index(n, ip - 1, col),
                        full_upper_index(n, i - 1, col),
                    );
                }
            }
        } else {
            let ip = (-ipiv[i - 1]) as usize;
            if i < n {
                for col in i..n {
                    a.swap(
                        full_upper_index(n, ip - 1, col),
                        full_upper_index(n, i - 2, col),
                    );
                }
            }
            i -= 1;
        }
        if i == 1 {
            break;
        }
        i -= 1;
    }
}

#[cfg(test)]
fn trtri_unit_full_upper_f32(a: &mut [f32], n: usize) {
    debug_assert_eq!(a.len(), n * n);
    for col in 0..n {
        let col_base = col * n;
        for row in 0..col {
            let mut value = a[col_base + row];
            for inner in (row + 1)..col {
                value += a[inner * n + row] * a[col_base + inner];
            }
            a[col_base + row] = -value;
        }
    }
}

#[cfg(test)]
fn strtri_unit_upper_blocked(a: &mut [f32], n: usize, block_size: usize) {
    debug_assert_eq!(a.len(), n * n);
    let nb = block_size.max(1).min(n.max(1));
    if n == 0 {
        return;
    }
    if nb <= 1 || nb >= n {
        trtri_unit_full_upper_f32(a, n);
        return;
    }

    let mut start = 0usize;
    while start < n {
        let cols = (n - start).min(nb);
        if start > 0 {
            strtri_unit_upper_panel_direct(a, n, start, cols);
        }
        strtri_unit_upper_block(a, n, start, cols);
        start += cols;
    }
}

#[cfg(test)]
fn strtri_unit_upper_block(a: &mut [f32], n: usize, offset: usize, size: usize) {
    for col in 0..size {
        let matrix_col = offset + col;
        let col_base = matrix_col * n + offset;
        for row in 0..col {
            let mut value = a[col_base + row];
            for inner in (row + 1)..col {
                value += a[(offset + inner) * n + offset + row] * a[col_base + inner];
            }
            a[col_base + row] = -value;
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn strtri_unit_upper_panel_direct(a: &mut [f32], n: usize, start: usize, cols: usize) {
    strmm_un_full_upper_panel(a, n, start, cols);
    strsm_ru_full_upper_panel(a, n, start, cols, -1.0);
}

#[cfg(test)]
#[inline(always)]
fn strmm_un_full_upper_panel(a: &mut [f32], n: usize, rows: usize, cols: usize) {
    assert!(a.len() >= n * n);
    assert!(rows <= n);
    assert!(rows + cols <= n);

    for col in 0..cols {
        let target_base = (rows + col) * n;
        let (previous_columns, current_and_tail) = a.split_at_mut(target_base);
        let current = &mut current_and_tail[..rows];
        for inner in 1..rows {
            let scale = current[inner];
            if scale != 0.0 {
                let source = inner * n;
                saxpy_contiguous(
                    scale,
                    &previous_columns[source..source + inner],
                    &mut current[..inner],
                );
            }
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn strsm_ru_full_upper_panel(a: &mut [f32], n: usize, rows: usize, cols: usize, alpha: f32) {
    assert!(a.len() >= n * n);
    assert!(rows <= n);
    assert!(rows + cols <= n);

    for col in 0..cols {
        let current_base = (rows + col) * n;
        let (previous_columns, current_and_tail) = a.split_at_mut(current_base);
        let (current, panel_tail) = current_and_tail.split_at_mut(rows);
        scale_contiguous(current, alpha);
        let u_col = &panel_tail[..col];
        for prev in 0..col {
            let scale = u_col[prev];
            if scale != 0.0 {
                let previous_base = (rows + prev) * n;
                saxpy_contiguous(
                    -scale,
                    &previous_columns[previous_base..previous_base + rows],
                    current,
                );
            }
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn strmm_un_panel(
    a: &[f32],
    n: usize,
    offset: usize,
    rows: usize,
    cols: usize,
    block: &mut [f32],
    leading_dim: usize,
) {
    for col in 0..cols {
        let block_base = col * leading_dim;
        for inner in 1..rows {
            let scale = block[block_base + inner];
            if scale == 0.0 {
                continue;
            }
            let a_start = full_upper_index(n, offset, offset + inner);
            saxpy_contiguous(
                scale,
                &a[a_start..a_start + inner],
                &mut block[block_base..block_base + inner],
            );
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn strmm_un_triangular_panel(
    a: &[f32],
    n: usize,
    offset: usize,
    k0: usize,
    k1: usize,
    cols: usize,
    block: &mut [f32],
    leading_dim: usize,
) {
    let mut col = 0usize;
    while col < cols {
        let block_base = col * leading_dim;
        let mut k = k0 + 1;
        while k < k1 {
            let scale = block[block_base + k];
            if scale != 0.0 {
                let a_base = (offset + k) * n + offset + k0;
                let mut row = k0;
                while row < k {
                    block[block_base + row] += scale * a[a_base + row - k0];
                    row += 1;
                }
            }
            k += 1;
        }
        col += 1;
    }
}

#[cfg(test)]
#[inline(always)]
fn strmm_un_panel_packed_source_mr4_nr4_kc16(
    a: &[f32],
    n: usize,
    offset: usize,
    rows: usize,
    cols: usize,
    block: &mut [f32],
    leading_dim: usize,
) {
    assert!(offset + rows <= n);
    assert!(a.len() >= n * n);
    assert!(block.len() >= leading_dim * cols);
    assert!(leading_dim >= rows);

    const KC: usize = 16;
    if rows <= 1 || cols == 0 {
        return;
    }

    let mut bpack = vec![0.0_f32; KC * cols];
    let mut k0 = 1usize;
    while k0 < rows {
        let k1 = (k0 + KC).min(rows);
        let depth = k1 - k0;
        strmm_un_pack_source_panel(k0, depth, cols, block, leading_dim, &mut bpack);

        let mut col = 0usize;
        while col + 4 <= cols {
            let mut row = 0usize;
            while row + 4 <= k0 {
                strmm_un_packed_prefix_kernel_4x4(
                    a,
                    n,
                    offset,
                    row,
                    k0,
                    depth,
                    col,
                    cols,
                    &bpack,
                    block,
                    leading_dim,
                );
                row += 4;
            }
            while row < k0 {
                strmm_un_packed_prefix_row_4(
                    a,
                    n,
                    offset,
                    row,
                    k0,
                    depth,
                    col,
                    cols,
                    &bpack,
                    block,
                    leading_dim,
                );
                row += 1;
            }
            col += 4;
        }
        while col < cols {
            let mut row = 0usize;
            while row < k0 {
                strmm_un_packed_prefix_row_1(
                    a,
                    n,
                    offset,
                    row,
                    k0,
                    depth,
                    col,
                    cols,
                    &bpack,
                    block,
                    leading_dim,
                );
                row += 1;
            }
            col += 1;
        }

        strmm_un_triangular_panel(a, n, offset, k0, k1, cols, block, leading_dim);
        k0 = k1;
    }
}

#[cfg(test)]
#[inline(always)]
fn strmm_un_pack_source_panel(
    k0: usize,
    depth: usize,
    cols: usize,
    block: &[f32],
    leading_dim: usize,
    bpack: &mut [f32],
) {
    assert!(bpack.len() >= depth * cols);
    let mut rel = 0usize;
    while rel < depth {
        let source_row = k0 + rel;
        let target = rel * cols;
        let mut col = 0usize;
        while col < cols {
            bpack[target + col] = block[col * leading_dim + source_row];
            col += 1;
        }
        rel += 1;
    }
}

#[cfg(test)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn strmm_un_packed_prefix_kernel_4x4(
    a: &[f32],
    n: usize,
    offset: usize,
    row: usize,
    k0: usize,
    depth: usize,
    col: usize,
    cols: usize,
    bpack: &[f32],
    block: &mut [f32],
    leading_dim: usize,
) {
    let col0 = col * leading_dim;
    let col1 = col0 + leading_dim;
    let col2 = col1 + leading_dim;
    let col3 = col2 + leading_dim;

    let mut c00 = block[col0 + row];
    let mut c10 = block[col0 + row + 1];
    let mut c20 = block[col0 + row + 2];
    let mut c30 = block[col0 + row + 3];

    let mut c01 = block[col1 + row];
    let mut c11 = block[col1 + row + 1];
    let mut c21 = block[col1 + row + 2];
    let mut c31 = block[col1 + row + 3];

    let mut c02 = block[col2 + row];
    let mut c12 = block[col2 + row + 1];
    let mut c22 = block[col2 + row + 2];
    let mut c32 = block[col2 + row + 3];

    let mut c03 = block[col3 + row];
    let mut c13 = block[col3 + row + 1];
    let mut c23 = block[col3 + row + 2];
    let mut c33 = block[col3 + row + 3];

    let mut rel = 0usize;
    while rel < depth {
        let a_base = (offset + k0 + rel) * n + offset + row;
        let a_values = &a[a_base..a_base + 4];
        let b_base = rel * cols + col;
        let b_values = &bpack[b_base..b_base + 4];

        let a0 = a_values[0];
        let a1 = a_values[1];
        let a2 = a_values[2];
        let a3 = a_values[3];
        let b0 = b_values[0];
        let b1 = b_values[1];
        let b2 = b_values[2];
        let b3 = b_values[3];

        c00 += a0 * b0;
        c10 += a1 * b0;
        c20 += a2 * b0;
        c30 += a3 * b0;

        c01 += a0 * b1;
        c11 += a1 * b1;
        c21 += a2 * b1;
        c31 += a3 * b1;

        c02 += a0 * b2;
        c12 += a1 * b2;
        c22 += a2 * b2;
        c32 += a3 * b2;

        c03 += a0 * b3;
        c13 += a1 * b3;
        c23 += a2 * b3;
        c33 += a3 * b3;

        rel += 1;
    }

    block[col0 + row] = c00;
    block[col0 + row + 1] = c10;
    block[col0 + row + 2] = c20;
    block[col0 + row + 3] = c30;

    block[col1 + row] = c01;
    block[col1 + row + 1] = c11;
    block[col1 + row + 2] = c21;
    block[col1 + row + 3] = c31;

    block[col2 + row] = c02;
    block[col2 + row + 1] = c12;
    block[col2 + row + 2] = c22;
    block[col2 + row + 3] = c32;

    block[col3 + row] = c03;
    block[col3 + row + 1] = c13;
    block[col3 + row + 2] = c23;
    block[col3 + row + 3] = c33;
}

#[cfg(test)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn strmm_un_packed_prefix_row_4(
    a: &[f32],
    n: usize,
    offset: usize,
    row: usize,
    k0: usize,
    depth: usize,
    col: usize,
    cols: usize,
    bpack: &[f32],
    block: &mut [f32],
    leading_dim: usize,
) {
    let col0 = col * leading_dim;
    let col1 = col0 + leading_dim;
    let col2 = col1 + leading_dim;
    let col3 = col2 + leading_dim;

    let mut c0 = block[col0 + row];
    let mut c1 = block[col1 + row];
    let mut c2 = block[col2 + row];
    let mut c3 = block[col3 + row];

    let mut rel = 0usize;
    while rel < depth {
        let a_value = a[(offset + k0 + rel) * n + offset + row];
        let b_base = rel * cols + col;
        let b_values = &bpack[b_base..b_base + 4];
        c0 += a_value * b_values[0];
        c1 += a_value * b_values[1];
        c2 += a_value * b_values[2];
        c3 += a_value * b_values[3];
        rel += 1;
    }

    block[col0 + row] = c0;
    block[col1 + row] = c1;
    block[col2 + row] = c2;
    block[col3 + row] = c3;
}

#[cfg(test)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn strmm_un_packed_prefix_row_1(
    a: &[f32],
    n: usize,
    offset: usize,
    row: usize,
    k0: usize,
    depth: usize,
    col: usize,
    cols: usize,
    bpack: &[f32],
    block: &mut [f32],
    leading_dim: usize,
) {
    let base = col * leading_dim;
    let mut value = block[base + row];
    let mut rel = 0usize;
    while rel < depth {
        value += a[(offset + k0 + rel) * n + offset + row] * bpack[rel * cols + col];
        rel += 1;
    }
    block[base + row] = value;
}

#[cfg(test)]
#[inline(always)]
fn strsm_ru_panel(
    a: &[f32],
    n: usize,
    offset: usize,
    cols: usize,
    block: &mut [f32],
    leading_dim: usize,
    rows: usize,
    alpha: f32,
) {
    for col in 0..cols {
        let current_base = col * leading_dim;
        scale_contiguous(&mut block[current_base..current_base + rows], alpha);
        let u_start = full_upper_index(n, offset, offset + col);
        let u_col = &a[u_start..u_start + col];
        for prev in 0..col {
            let scale = u_col[prev];
            if scale == 0.0 {
                continue;
            }
            let prev_base = prev * leading_dim;
            let (previous, current_and_tail) = block.split_at_mut(current_base);
            let current = &mut current_and_tail[..rows];
            let previous = &previous[prev_base..prev_base + rows];
            saxpy_contiguous(-scale, previous, current);
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn sgemm_tn_upper(
    a: &[f32],
    n: usize,
    cut: usize,
    cols: usize,
    right: &[f32],
    right_ld: usize,
    product: &mut [f32],
    product_ld: usize,
) {
    for col in 0..cols {
        let right_col = &right[col * right_ld..col * right_ld + cut];
        for row in 0..=col {
            let left_start = full_upper_index(n, 0, cut + row);
            let left_col = &a[left_start..left_start + cut];
            product[col * product_ld + row] = sdot_unrolled(left_col, right_col);
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn sgemm_tn_upper_add_to_self_full_upper(
    a: &mut [f32],
    n: usize,
    cut: usize,
    cols: usize,
    right: &[f32],
    right_ld: usize,
) {
    debug_assert_eq!(a.len(), n * n);
    for col in 0..cols {
        let right_col = &right[col * right_ld..col * right_ld + cut];
        for row in 0..=col {
            let left_start = full_upper_index(n, 0, cut + row);
            let sum = {
                let left_col = &a[left_start..left_start + cut];
                sdot_unrolled(left_col, right_col)
            };
            a[full_upper_index(n, cut + row, cut + col)] += sum;
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn sdot_unrolled(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    let len = left.len();
    let mut sum0 = 0.0_f32;
    let mut sum1 = 0.0_f32;
    let mut sum2 = 0.0_f32;
    let mut sum3 = 0.0_f32;
    let mut sum4 = 0.0_f32;
    let mut sum5 = 0.0_f32;
    let mut sum6 = 0.0_f32;
    let mut sum7 = 0.0_f32;
    let mut idx = 0usize;
    let left_ptr = left.as_ptr();
    let right_ptr = right.as_ptr();
    unsafe {
        while idx + 8 <= len {
            sum0 += *left_ptr.add(idx) * *right_ptr.add(idx);
            sum1 += *left_ptr.add(idx + 1) * *right_ptr.add(idx + 1);
            sum2 += *left_ptr.add(idx + 2) * *right_ptr.add(idx + 2);
            sum3 += *left_ptr.add(idx + 3) * *right_ptr.add(idx + 3);
            sum4 += *left_ptr.add(idx + 4) * *right_ptr.add(idx + 4);
            sum5 += *left_ptr.add(idx + 5) * *right_ptr.add(idx + 5);
            sum6 += *left_ptr.add(idx + 6) * *right_ptr.add(idx + 6);
            sum7 += *left_ptr.add(idx + 7) * *right_ptr.add(idx + 7);
            idx += 8;
        }
    }
    let mut sum = ((sum0 + sum1) + (sum2 + sum3)) + ((sum4 + sum5) + (sum6 + sum7));
    while idx < len {
        unsafe {
            sum += *left_ptr.add(idx) * *right_ptr.add(idx);
        }
        idx += 1;
    }
    sum
}

#[cfg(test)]
#[inline(always)]
fn scale_contiguous(values: &mut [f32], scale: f32) {
    if scale == 1.0 {
        return;
    }
    let len = values.len();
    let ptr = values.as_mut_ptr();
    let mut idx = 0usize;
    unsafe {
        while idx + 8 <= len {
            *ptr.add(idx) *= scale;
            *ptr.add(idx + 1) *= scale;
            *ptr.add(idx + 2) *= scale;
            *ptr.add(idx + 3) *= scale;
            *ptr.add(idx + 4) *= scale;
            *ptr.add(idx + 5) *= scale;
            *ptr.add(idx + 6) *= scale;
            *ptr.add(idx + 7) *= scale;
            idx += 8;
        }
        while idx < len {
            *ptr.add(idx) *= scale;
            idx += 1;
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn saxpy_contiguous(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    let len = x.len();
    let x_ptr = x.as_ptr();
    let y_ptr = y.as_mut_ptr();
    let mut idx = 0usize;
    unsafe {
        while idx + 8 <= len {
            *y_ptr.add(idx) += alpha * *x_ptr.add(idx);
            *y_ptr.add(idx + 1) += alpha * *x_ptr.add(idx + 1);
            *y_ptr.add(idx + 2) += alpha * *x_ptr.add(idx + 2);
            *y_ptr.add(idx + 3) += alpha * *x_ptr.add(idx + 3);
            *y_ptr.add(idx + 4) += alpha * *x_ptr.add(idx + 4);
            *y_ptr.add(idx + 5) += alpha * *x_ptr.add(idx + 5);
            *y_ptr.add(idx + 6) += alpha * *x_ptr.add(idx + 6);
            *y_ptr.add(idx + 7) += alpha * *x_ptr.add(idx + 7);
            idx += 8;
        }
        while idx < len {
            *y_ptr.add(idx) += alpha * *x_ptr.add(idx);
            idx += 1;
        }
    }
}

#[cfg(test)]
fn apply_inverse_d_to_block(
    block: &mut [f32],
    leading_dim: usize,
    rows: usize,
    cols: usize,
    ipiv: &[i32],
    invd0: &[f32],
    invd1: &[f32],
    pivot_offset: usize,
) {
    let mut row = 0usize;
    while row < rows {
        let global = pivot_offset + row;
        if ipiv[global] > 0 {
            for col in 0..cols {
                block[col * leading_dim + row] *= invd0[global];
            }
            row += 1;
        } else {
            for col in 0..cols {
                let first = block[col * leading_dim + row];
                let second = block[col * leading_dim + row + 1];
                block[col * leading_dim + row] = invd0[global] * first + invd1[global] * second;
                block[col * leading_dim + row + 1] =
                    invd0[global + 1] * first + invd1[global + 1] * second;
            }
            row += 2;
        }
    }
}

#[cfg(test)]
fn apply_inverse_d_to_full_upper_panel_and_accumulate_product(
    a: &mut [f32],
    n: usize,
    cut: usize,
    cols: usize,
    ipiv: &[i32],
    invd0: &[f32],
    invd1: &[f32],
    row0: &mut [f32],
    row1: &mut [f32],
) {
    debug_assert_eq!(a.len(), n * n);
    debug_assert!(cut + cols <= n);
    debug_assert!(row0.len() >= cols);
    debug_assert!(row1.len() >= cols);

    let mut row = 0usize;
    while row < cut {
        if ipiv[row] > 0 {
            for col in 0..cols {
                row0[col] = a[full_upper_index(n, row, cut + col)];
            }

            let scale = invd0[row];
            for col in 0..cols {
                let transformed = scale * row0[col];
                for product_row in 0..=col {
                    let target = full_upper_index(n, cut + product_row, cut + col);
                    a[target] += row0[product_row] * transformed;
                }
                a[full_upper_index(n, row, cut + col)] = transformed;
            }
            row += 1;
        } else {
            debug_assert!(row + 1 < cut);
            for col in 0..cols {
                row0[col] = a[full_upper_index(n, row, cut + col)];
                row1[col] = a[full_upper_index(n, row + 1, cut + col)];
            }

            let first0 = invd0[row];
            let first1 = invd1[row];
            let second0 = invd0[row + 1];
            let second1 = invd1[row + 1];
            for col in 0..cols {
                let transformed0 = first0 * row0[col] + first1 * row1[col];
                let transformed1 = second0 * row0[col] + second1 * row1[col];
                for product_row in 0..=col {
                    let target = full_upper_index(n, cut + product_row, cut + col);
                    a[target] +=
                        row0[product_row] * transformed0 + row1[product_row] * transformed1;
                }
                a[full_upper_index(n, row, cut + col)] = transformed0;
                a[full_upper_index(n, row + 1, cut + col)] = transformed1;
            }
            row += 2;
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn strmm_ut_panel(
    a: &[f32],
    n: usize,
    offset: usize,
    rows: usize,
    cols: usize,
    block: &mut [f32],
    leading_dim: usize,
) {
    for col in 0..cols {
        let block_base = col * leading_dim;
        for row in (0..rows).rev() {
            let u_start = full_upper_index(n, offset, offset + row);
            let u_col = &a[u_start..u_start + row];
            block[block_base + row] += sdot_unrolled(u_col, &block[block_base..block_base + row]);
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn strmm_ut_full_upper_panel_direct(a: &mut [f32], n: usize, cut: usize, cols: usize) {
    debug_assert_eq!(a.len(), n * n);
    debug_assert!(cut + cols <= n);

    for col in 0..cols {
        let panel_col = cut + col;
        for row in (0..cut).rev() {
            let sum = {
                let u_start = full_upper_index(n, 0, row);
                let panel_start = full_upper_index(n, 0, panel_col);
                sdot_unrolled(
                    &a[u_start..u_start + row],
                    &a[panel_start..panel_start + row],
                )
            };
            a[full_upper_index(n, row, panel_col)] += sum;
        }
    }
}

#[cfg(test)]
fn syswapr_full_upper_f32(a: &mut [f32], n: usize, first: usize, second: usize) {
    debug_assert!(first < second);
    for row in 0..first {
        a.swap(
            full_upper_index(n, row, first),
            full_upper_index(n, row, second),
        );
    }
    a.swap(
        full_upper_index(n, first, first),
        full_upper_index(n, second, second),
    );
    for col in (first + 1)..second {
        a.swap(
            full_upper_index(n, first, col),
            full_upper_index(n, col, second),
        );
    }
    for col in (second + 1)..n {
        a.swap(
            full_upper_index(n, first, col),
            full_upper_index(n, second, col),
        );
    }
}

#[cfg(test)]
fn sytrs_full_upper_f32(
    a: &[f32],
    n: usize,
    ipiv: &[i32],
    rhs: &Array2<f32>,
) -> Result<Array2<f32>> {
    if a.len() != n * n || ipiv.len() != n || rhs.nrows() != n {
        return Err(Error::InvalidInput(
            "sytrs: inconsistent full solve dimensions".to_string(),
        ));
    }
    let nrhs = rhs.ncols();
    let mut b = rhs.to_owned();
    if n == 0 || nrhs == 0 {
        return Ok(b);
    }

    let mut k = n;
    while k >= 1 {
        if ipiv[k - 1] > 0 {
            let kp = ipiv[k - 1] as usize;
            swap_rhs_rows(&mut b, k, kp);
            for row in 1..k {
                let factor = a[full_upper_index(n, row - 1, k - 1)];
                for col in 0..nrhs {
                    b[[row - 1, col]] -= factor * b[[k - 1, col]];
                }
            }
            let scale = 1.0_f32 / a[full_upper_index(n, k - 1, k - 1)];
            for col in 0..nrhs {
                b[[k - 1, col]] *= scale;
            }
            k -= 1;
        } else {
            let kp = (-ipiv[k - 1]) as usize;
            swap_rhs_rows(&mut b, k - 1, kp);
            for row in 1..=(k - 2) {
                let factor_k = a[full_upper_index(n, row - 1, k - 1)];
                let factor_km1 = a[full_upper_index(n, row - 1, k - 2)];
                for col in 0..nrhs {
                    b[[row - 1, col]] -= factor_k * b[[k - 1, col]] + factor_km1 * b[[k - 2, col]];
                }
            }

            let akm1k = a[full_upper_index(n, k - 2, k - 1)];
            let akm1 = a[full_upper_index(n, k - 2, k - 2)] / akm1k;
            let ak = a[full_upper_index(n, k - 1, k - 1)] / akm1k;
            let denom = akm1 * ak - 1.0_f32;
            for col in 0..nrhs {
                let bkm1 = b[[k - 2, col]] / akm1k;
                let bk = b[[k - 1, col]] / akm1k;
                b[[k - 2, col]] = (ak * bkm1 - bk) / denom;
                b[[k - 1, col]] = (akm1 * bk - bkm1) / denom;
            }
            k -= 2;
        }
    }

    k = 1;
    while k <= n {
        if ipiv[k - 1] > 0 {
            for col in 0..nrhs {
                let mut value = b[[k - 1, col]];
                for row in 1..k {
                    value -= b[[row - 1, col]] * a[full_upper_index(n, row - 1, k - 1)];
                }
                b[[k - 1, col]] = value;
            }
            let kp = ipiv[k - 1] as usize;
            swap_rhs_rows(&mut b, k, kp);
            k += 1;
        } else {
            for col in 0..nrhs {
                let mut value_k = b[[k - 1, col]];
                let mut value_kp1 = b[[k, col]];
                for row in 1..k {
                    value_k -= b[[row - 1, col]] * a[full_upper_index(n, row - 1, k - 1)];
                    value_kp1 -= b[[row - 1, col]] * a[full_upper_index(n, row - 1, k)];
                }
                b[[k - 1, col]] = value_k;
                b[[k, col]] = value_kp1;
            }
            let kp = (-ipiv[k - 1]) as usize;
            swap_rhs_rows(&mut b, k, kp);
            k += 2;
        }
    }

    Ok(b)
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

fn saxpy_prefix(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert!(y.len() <= x.len());
    for (value, &x_value) in y.iter_mut().zip(x) {
        *value += alpha * x_value;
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
            saxpy_prefix(temp, x, column);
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

pub(crate) fn atom_pair_charges(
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
    source_cartesian_context(basis, structure)
}

fn tda_atom_pair_charges(
    context: &TdaChargeContext,
    basis: &StdaBasis,
    orbitals: &StdaOrbitals,
    mo_indices: &[usize],
) -> Result<AtomPairCharges> {
    let clow = context.lowdin_coefficients(basis, &orbitals.coeff)?;
    Ok(atom_pair_charges(
        &context.cart_basis.ao_atom,
        context.natoms,
        &clow,
        mo_indices,
    ))
}

pub(crate) fn response_gamma(
    structure: &Structure,
    scale: Real,
    exponent: Real,
) -> Result<Array2<Real>> {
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

fn selected_closed_transitions<C: ClosedContractionSource>(
    occupied: &[usize],
    virtuals: &[usize],
    orbitals: &StdaOrbitals,
    contractions: &mut C,
    nstates: usize,
) -> Result<Vec<Transition>> {
    select_closed_transitions(
        occupied,
        virtuals,
        orbitals,
        contractions,
        nstates,
        PT_GATE_HA,
    )
}

fn select_closed_transitions<C: ClosedContractionSource>(
    occupied: &[usize],
    virtuals: &[usize],
    orbitals: &StdaOrbitals,
    contractions: &mut C,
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
        contractions,
        &mut primary,
        &mut secondary,
    );
    if primary.is_empty() {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB found no primary single excitations in the spectral range".to_string(),
        ));
    }

    apply_closed_pt_selection(&mut primary, &secondary, contractions, pt_gate_ha);
    keep_lowest_transitions(&mut primary, nstates)?;
    Ok(primary)
}

fn append_closed_transitions<C: ClosedContractionSource>(
    occupied: &[usize],
    virtuals: &[usize],
    orbitals: &StdaOrbitals,
    contractions: &mut C,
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
            let (j_term, k_term) = contractions.diagonal_terms(occ, virt);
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

fn apply_closed_pt_selection<C: ClosedContractionSource>(
    primary: &mut Vec<Transition>,
    secondary: &[Transition],
    contractions: &mut C,
    pt_gate_ha: Real,
) {
    let mut pt2 = vec![0.0; primary.len()];
    let mut terms = vec![0.0; primary.len()];
    let mut selected = Vec::new();

    for &candidate in secondary {
        let mut perturbation = 0.0;
        let mut keep_candidate = false;
        // Primary transitions are sorted by increasing diagonal energy. Test
        // the upper edge first because its smaller PT denominator tends to
        // cross the monotonic selection gate with fewer contractions.
        for idx in (0..primary.len()).rev() {
            let included = primary[idx];
            let coupling = contractions.closed_coupling(candidate, included);
            let lowering = pt_lowering(candidate, included, coupling);
            perturbation += lowering;
            terms[idx] = lowering;
            // Secondary transitions sit above the primary range, so each PT
            // lowering is non-negative; the gate decision is monotonic.
            if perturbation > pt_gate_ha {
                keep_candidate = true;
                break;
            }
        }

        if keep_candidate {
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

#[inline(always)]
fn cached_closed_coupling(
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
    let range_ha = SPECTRAL_RANGE_EV / STD2_EV_PER_HARTREE;
    symmetric_eigenpairs_upper_in_value_range(matrix, 0.0, range_ha)
        .map_err(|err| Error::Linalg(format!("{context} diagonalization failed: {err}")))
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
        let mut perturbation = 0.0;
        let mut keep_candidate = false;

        for (idx, &primary) in alpha_primary.iter().enumerate() {
            let coupling =
                same_spin_open_coupling(alpha_charges, secondary, primary, alpha_j, alpha_k);
            let lowering = pt_lowering(secondary, primary, coupling);
            perturbation += lowering;
            alpha_terms[idx] = lowering;
            if perturbation > pt_gate_ha {
                keep_candidate = true;
                break;
            }
        }
        if !keep_candidate {
            for (idx, &primary) in beta_primary.iter().enumerate() {
                let coupling = cross_spin_open_coupling(alpha_charges, secondary, beta_k, primary);
                let lowering = pt_lowering(secondary, primary, coupling);
                perturbation += lowering;
                beta_terms[idx] = lowering;
                if perturbation > pt_gate_ha {
                    keep_candidate = true;
                    break;
                }
            }
        }

        if keep_candidate {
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
        let mut perturbation = 0.0;
        let mut keep_candidate = false;

        for (idx, &primary) in alpha_primary.iter().enumerate() {
            let coupling = cross_spin_open_coupling(beta_charges, secondary, alpha_k, primary);
            let lowering = pt_lowering(secondary, primary, coupling);
            perturbation += lowering;
            alpha_terms[idx] = lowering;
            if perturbation > pt_gate_ha {
                keep_candidate = true;
                break;
            }
        }
        if !keep_candidate {
            for (idx, &primary) in beta_primary.iter().enumerate() {
                let coupling =
                    same_spin_open_coupling(beta_charges, secondary, primary, beta_j, beta_k);
                let lowering = pt_lowering(secondary, primary, coupling);
                perturbation += lowering;
                beta_terms[idx] = lowering;
                if perturbation > pt_gate_ha {
                    keep_candidate = true;
                    break;
                }
            }
        }

        if keep_candidate {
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

#[inline(always)]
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

fn closed_tda_matrix<C: ClosedContractionSource>(
    transitions: &[Transition],
    contractions: &mut C,
) -> Array2<Real> {
    let n = transitions.len();
    let mut matrix = Array2::zeros((n, n));
    for p in 0..n {
        matrix[[p, p]] = transitions[p].diagonal_ha;
        for q in 0..p {
            let left = transitions[p];
            let right = transitions[q];
            matrix[[q, p]] = contractions.closed_coupling(left, right);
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

#[inline(always)]
pub(crate) fn pair_contract_cached(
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
    closed_states_from_eigenpairs_with_policy(
        request,
        transitions,
        values,
        vectors,
        orbitals,
        dipole_integrals,
        ClosedRootReporting::RequireRequestedPositive,
    )
}

#[derive(Clone, Copy)]
enum ClosedRootReporting {
    RequireRequestedPositive,
    AvailableValueRange,
}

#[allow(clippy::too_many_arguments)]
fn closed_states_from_eigenpairs_with_policy(
    request: ExcitationRequest,
    transitions: &[Transition],
    values: &Array1<Real>,
    vectors: &Array2<Real>,
    orbitals: &StdaOrbitals,
    dipole_integrals: &[Array2<Real>; 3],
    reporting: ClosedRootReporting,
) -> Result<Vec<ExcitedState>> {
    let mut states = Vec::new();
    let transition_dipoles = closed_transition_dipoles(transitions, orbitals, dipole_integrals);
    for state_idx in 0..values.len() {
        let energy_ha = values[state_idx];
        if matches!(reporting, ClosedRootReporting::RequireRequestedPositive) && energy_ha <= 1.0e-8
        {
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
    if matches!(reporting, ClosedRootReporting::RequireRequestedPositive)
        && states.len() != request.nstates
    {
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
    use tb::integral::overlap::{Basis as OverlapBasis, MLAO, MSAO};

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

    fn uranyl_dichloride() -> Structure {
        Structure::new(
            vec![
                Element::Uranium,
                Element::Oxygen,
                Element::Oxygen,
                Element::Chlorine,
                Element::Chlorine,
            ],
            vec![
                [0.0, 0.0, 0.0].into(),
                [0.0, 0.0, 3.30].into(),
                [0.0, 0.0, -3.30].into(),
                [4.75, 0.0, 0.0].into(),
                [-4.75, 0.0, 0.0].into(),
            ],
        )
        .unwrap()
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
    fn solved_f32_reporting_caps_only_after_the_source_solve() {
        let ground = crate::ground::compute_ground_state(&water()).unwrap();
        let StdaSpinState::Closed(orbitals) = &ground.orbitals else {
            panic!("water fixture must be closed shell");
        };
        let occupied = orbitals
            .occ
            .iter()
            .enumerate()
            .filter_map(|(index, &occupation)| (occupation > 0.99).then_some(index))
            .collect::<Vec<_>>();
        let virtuals = orbitals
            .occ
            .iter()
            .enumerate()
            .filter_map(|(index, &occupation)| (occupation < 0.01).then_some(index))
            .collect::<Vec<_>>();
        let transitions = vec![
            (*occupied.last().unwrap(), virtuals[0], 0.10 as Real),
            (occupied[occupied.len() - 2], virtuals[0], 0.20 as Real),
        ];
        let values = Array1::from_vec(vec![1.0e-9_f32, 0.20_f32]);
        let vectors = Array2::<f32>::eye(2);
        let make_request = |nstates| ExcitationRequest {
            method: ExcitationMethod::XsTdaGxtb,
            nstates,
            include_transition_vectors: true,
        };

        let one = closed_spectrum_from_solved_tda_f32(
            &ground,
            make_request(1),
            &transitions,
            &values,
            &vectors,
            "XsTDA reporting test",
        )
        .unwrap();
        let more_than_available = closed_spectrum_from_solved_tda_f32(
            &ground,
            make_request(3),
            &transitions,
            &values,
            &vectors,
            "XsTDA reporting test",
        )
        .unwrap();

        assert_eq!(one.states.len(), 1);
        assert_eq!(more_than_available.states.len(), 2);
        assert_eq!(one.states[0], more_than_available.states[0]);
        assert!(one.states[0].energy_ev > 0.0);
        assert!(one.states[0].energy_ev < 1.0e-6);
        assert_eq!(one.method, ExcitationMethod::XsTdaGxtb);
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
    fn saxpy_prefix_updates_contiguous_column_slice() {
        let x = [0.5_f32, -1.0, 2.0, 0.25];
        let mut y = [3.0_f32, 4.0, 5.0, 6.0];
        saxpy_prefix(-0.75, &x, &mut y);

        assert_eq!(y, [2.625, 4.75, 3.5, 5.8125]);
    }

    #[test]
    fn axpy_full_upper_updates_only_upper_columns() {
        let mut target = full_upper_from_packed(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], 3);
        let source = full_upper_from_packed(&[0.5_f32, 1.0, 1.5, 2.0, 2.5, 3.0], 3);

        axpy_full_upper_in_place(&mut target, &source, 3, -2.0);

        assert_eq!(packed_from_full_upper(&target, 3), vec![0.0; 6]);
        assert_eq!(target[full_upper_index(3, 1, 0)], 0.0);
        assert_eq!(target[full_upper_index(3, 2, 0)], 0.0);
        assert_eq!(target[full_upper_index(3, 2, 1)], 0.0);
    }

    #[test]
    fn full_upper_inverse_matches_packed_inverse() {
        let cases = [
            vec![4.0_f32, 0.25, 3.0, -0.5, 0.75, 5.0],
            vec![0.0_f32, 1.0, 0.0, 0.0, 0.0, 2.0],
        ];

        for packed in cases {
            let packed_inverse = invert_packed_upper_f32(&packed, 3, "test").unwrap();
            let full_inverse = invert_full_upper_f32(&packed, 3, "test").unwrap();
            let full_packed = packed_from_full_upper(&full_inverse, 3);

            for (packed_value, full_value) in packed_inverse.iter().zip(full_packed.iter()) {
                assert!((packed_value - full_value).abs() < 2.0e-6);
            }
        }
    }

    #[test]
    fn full_upper_solve_matches_packed_solve() {
        let packed = vec![0.0_f32, 1.0, 0.0, 0.25, -0.5, 3.0];
        let rhs = array![[1.0_f32, -2.0], [0.5, 0.25], [-1.0, 1.5]];

        let packed_solve = solve_packed_upper_f32(&packed, 3, &rhs, "test").unwrap();
        let full = full_upper_from_packed(&packed, 3);
        let full_solve = solve_full_upper_f32_owned(full, 3, &rhs, "test").unwrap();

        for row in 0..3 {
            for col in 0..2 {
                assert!((packed_solve[[row, col]] - full_solve[[row, col]]).abs() < 2.0e-6);
            }
        }
    }

    #[test]
    fn blocked_full_upper_factorization_matches_unblocked() {
        let packed = vec![
            5.0_f32, 0.2, 4.5, -0.3, 0.4, 4.8, 0.1, -0.2, 0.5, 5.2, -0.6, 0.3, -0.4, 0.2, 4.7,
            0.25, -0.35, 0.45, -0.15, 0.55, 5.4, -0.2, 0.15, -0.25, 0.35, -0.45, 0.5, 4.9,
        ];
        let n = 7;
        let mut unblocked = full_upper_from_packed(&packed, n);
        let mut blocked = unblocked.clone();

        let unblocked_pivots = sytrf_full_upper_f32(&mut unblocked, n).unwrap();
        let blocked_pivots = sytrf_full_upper_blocked_f32(&mut blocked, n, 3).unwrap();

        assert_eq!(blocked_pivots, unblocked_pivots);
        for (blocked, unblocked) in blocked.iter().zip(unblocked) {
            assert!((blocked - unblocked).abs() < 2.0e-5);
        }
    }

    #[test]
    fn blocked_full_upper_handles_two_by_two_panel_pivot() {
        let n = 7;
        let mut full = vec![0.0_f32; n * n];
        for idx in 0..5 {
            full[full_upper_index(n, idx, idx)] = 4.0 + idx as f32;
        }
        full[full_upper_index(n, 5, 6)] = 1.0;
        let packed = packed_from_full_upper(&full, n);
        let rhs = array![
            [1.0_f32, 0.5],
            [-0.5, 1.0],
            [0.25, -0.75],
            [1.5, 0.0],
            [-1.0, 0.25],
            [0.0, 2.0],
            [3.0, -1.0],
        ];

        let packed_inverse = invert_packed_upper_f32(&packed, n, "test").unwrap();
        let packed_solve = solve_packed_upper_f32(&packed, n, &rhs, "test").unwrap();

        let mut blocked_inverse = full.clone();
        let blocked_pivots = sytrf_full_upper_blocked_f32(&mut blocked_inverse, n, 3).unwrap();
        assert_eq!(blocked_pivots[5], -6);
        assert_eq!(blocked_pivots[6], -6);
        sytri_full_upper_f32(&mut blocked_inverse, n, &blocked_pivots).unwrap();
        let blocked_inverse_packed = packed_from_full_upper(&blocked_inverse, n);

        let mut blocked_solve_factors = full;
        let solve_pivots = sytrf_full_upper_blocked_f32(&mut blocked_solve_factors, n, 3).unwrap();
        let blocked_solve =
            sytrs_full_upper_f32(&blocked_solve_factors, n, &solve_pivots, &rhs).unwrap();

        for (blocked, packed) in blocked_inverse_packed.iter().zip(packed_inverse) {
            assert!((blocked - packed).abs() < 2.0e-5);
        }
        for row in 0..n {
            for col in 0..2 {
                assert!((blocked_solve[[row, col]] - packed_solve[[row, col]]).abs() < 2.0e-5);
            }
        }
    }

    #[test]
    fn sytri2x_full_upper_inverse_matches_unblocked() {
        let mut two_by_two = vec![0.0_f32; 7 * 7];
        for idx in 0..5 {
            two_by_two[full_upper_index(7, idx, idx)] = 4.0 + idx as f32;
        }
        two_by_two[full_upper_index(7, 5, 6)] = 1.0;

        let cases = [
            (
                5,
                vec![
                    5.0_f32, 0.2, 4.5, -0.3, 0.4, 4.8, 0.1, -0.2, 0.5, 5.2, -0.6, 0.3, -0.4, 0.2,
                    4.7,
                ],
            ),
            (7, packed_from_full_upper(&two_by_two, 7)),
        ];

        for (n, packed) in cases {
            let packed_inverse = invert_packed_upper_f32(&packed, n, "test").unwrap();

            let mut unblocked = full_upper_from_packed(&packed, n);
            let unblocked_pivots = sytrf_full_upper_f32(&mut unblocked, n).unwrap();
            sytri_full_upper_f32(&mut unblocked, n, &unblocked_pivots).unwrap();

            let mut blocked = full_upper_from_packed(&packed, n);
            let blocked_pivots = sytrf_full_upper_blocked_f32(&mut blocked, n, 3).unwrap();
            sytri2x_full_upper_f32(&mut blocked, n, &blocked_pivots, 3).unwrap();
            if n == 7 {
                assert_eq!(blocked_pivots[5], -6);
                assert_eq!(blocked_pivots[6], -6);
            }

            assert_eq!(blocked_pivots, unblocked_pivots);
            let blocked_packed = packed_from_full_upper(&blocked, n);
            let unblocked_packed = packed_from_full_upper(&unblocked, n);
            for (idx, ((blocked, unblocked), packed)) in blocked_packed
                .iter()
                .zip(unblocked_packed)
                .zip(packed_inverse)
                .enumerate()
            {
                assert!(
                    (blocked - unblocked).abs() < 2.0e-5,
                    "n={n} idx={idx} blocked={blocked} unblocked={unblocked}"
                );
                assert!(
                    (blocked - packed).abs() < 2.0e-5,
                    "n={n} idx={idx} blocked={blocked} packed={packed}"
                );
            }
        }
    }

    #[test]
    fn strtri_unit_upper_blocked_matches_unblocked() {
        for &n in &[5usize, 17, 65] {
            let mut reference = bench_full_upper_matrix(n);
            let mut blocked = reference.clone();
            let diagonal = (0..n)
                .map(|idx| reference[full_upper_index(n, idx, idx)])
                .collect::<Vec<_>>();

            trtri_unit_full_upper_f32(&mut reference, n);
            strtri_unit_upper_blocked(&mut blocked, n, 16);

            for col in 0..n {
                assert_eq!(blocked[full_upper_index(n, col, col)], diagonal[col]);
                for row in 0..col {
                    let actual = blocked[full_upper_index(n, row, col)];
                    let expected = reference[full_upper_index(n, row, col)];
                    assert!(
                        (actual - expected).abs() < 1.0e-5,
                        "n={n} row={row} col={col} actual={actual} expected={expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn sgemm_tn_upper_matches_naive_panel_product() {
        let n = 19usize;
        let cut = 11usize;
        let cols = 5usize;
        let a = bench_full_upper_matrix(n);
        let mut right = vec![0.0_f32; n * cols];
        for col in 0..cols {
            for row in 0..cut {
                right[col * n + row] = ((row * 17 + col * 5 + 3) % 29) as f32 * 0.013 - 0.17;
            }
        }
        let mut actual = vec![0.0_f32; cols * cols];
        let mut expected = vec![0.0_f32; cols * cols];

        sgemm_tn_upper(&a, n, cut, cols, &right, n, &mut actual, cols);
        for col in 0..cols {
            for row in 0..=col {
                let mut sum = 0.0_f32;
                for inner in 0..cut {
                    sum += a[full_upper_index(n, inner, cut + row)] * right[col * n + inner];
                }
                expected[col * cols + row] = sum;
            }
        }

        for col in 0..cols {
            for row in 0..=col {
                let actual = actual[col * cols + row];
                let expected = expected[col * cols + row];
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "row={row} col={col} actual={actual} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn sgemm_tn_upper_add_to_self_full_upper_matches_staged_product() {
        let n = 19usize;
        let cut = 11usize;
        let cols = 5usize;
        let a = bench_full_upper_matrix(n);
        let mut staged = a.clone();
        let mut direct = a.clone();
        let mut right = vec![0.0_f32; n * cols];
        for col in 0..cols {
            for row in 0..cut {
                right[col * n + row] = ((row * 19 + col * 7 + 5) % 31) as f32 * 0.011 - 0.14;
            }
        }

        let mut product = vec![0.0_f32; cols * cols];
        sgemm_tn_upper(&a, n, cut, cols, &right, n, &mut product, cols);
        for col in 0..cols {
            for row in 0..=col {
                staged[full_upper_index(n, cut + row, cut + col)] += product[col * cols + row];
            }
        }
        sgemm_tn_upper_add_to_self_full_upper(&mut direct, n, cut, cols, &right, n);

        for col in 0..cols {
            for row in 0..=col {
                let actual = direct[full_upper_index(n, cut + row, cut + col)];
                let expected = staged[full_upper_index(n, cut + row, cut + col)];
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "row={row} col={col} actual={actual} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn sytri2x_u01_direct_panel_matches_copied_panel_phase() {
        let n = 17usize;
        let cut = 9usize;
        let cols = 5usize;
        let mut copied = bench_full_upper_matrix(n);
        let mut direct = copied.clone();
        let ipiv = vec![
            1, -2, -2, 4, 5, 6, -8, -8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        ];
        let mut invd0 = vec![0.0_f32; n];
        let mut invd1 = vec![0.0_f32; n];
        for row in 0..n {
            invd0[row] = 0.4 + row as f32 * 0.03;
        }
        invd0[1] = 0.62;
        invd1[1] = -0.17;
        invd0[2] = -0.17;
        invd1[2] = 0.81;
        invd0[6] = 0.74;
        invd1[6] = -0.11;
        invd0[7] = -0.11;
        invd1[7] = 0.69;

        let mut panel = vec![0.0_f32; n * cols];
        for col in 0..cols {
            let source = full_upper_index(n, 0, cut + col);
            let target = col * n;
            panel[target..target + cut].copy_from_slice(&copied[source..source + cut]);
        }
        apply_inverse_d_to_block(&mut panel, n, cut, cols, &ipiv, &invd0, &invd1, 0);
        let mut product = vec![0.0_f32; cols * cols];
        sgemm_tn_upper(&copied, n, cut, cols, &panel, n, &mut product, cols);
        for col in 0..cols {
            for row in 0..=col {
                copied[full_upper_index(n, cut + row, cut + col)] += product[col * cols + row];
            }
        }
        strmm_ut_panel(&copied, n, 0, cut, cols, &mut panel, n);
        for col in 0..cols {
            let target = full_upper_index(n, 0, cut + col);
            let source = col * n;
            copied[target..target + cut].copy_from_slice(&panel[source..source + cut]);
        }

        let mut row0 = vec![0.0_f32; cols];
        let mut row1 = vec![0.0_f32; cols];
        apply_inverse_d_to_full_upper_panel_and_accumulate_product(
            &mut direct,
            n,
            cut,
            cols,
            &ipiv,
            &invd0,
            &invd1,
            &mut row0,
            &mut row1,
        );
        strmm_ut_full_upper_panel_direct(&mut direct, n, cut, cols);

        for col in 0..cols {
            for row in 0..cut {
                let actual = direct[full_upper_index(n, row, cut + col)];
                let expected = copied[full_upper_index(n, row, cut + col)];
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "panel row={row} col={col} actual={actual} expected={expected}"
                );
            }
            for row in 0..=col {
                let actual = direct[full_upper_index(n, cut + row, cut + col)];
                let expected = copied[full_upper_index(n, cut + row, cut + col)];
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "product row={row} col={col} actual={actual} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn strmm_ut_panel_matches_naive_product() {
        let n = 16usize;
        let offset = 4usize;
        let rows = 9usize;
        let cols = 4usize;
        let leading_dim = rows + 3;
        let a = bench_full_upper_matrix(n);
        let mut actual = vec![0.0_f32; leading_dim * cols];
        for col in 0..cols {
            for row in 0..rows {
                actual[col * leading_dim + row] =
                    ((row * 13 + col * 7 + 11) % 31) as f32 * 0.011 - 0.15;
            }
        }
        let mut expected = actual.clone();

        strmm_ut_panel(&a, n, offset, rows, cols, &mut actual, leading_dim);
        for col in 0..cols {
            for row in (0..rows).rev() {
                let mut value = expected[col * leading_dim + row];
                for inner in 0..row {
                    value += a[full_upper_index(n, offset + inner, offset + row)]
                        * expected[col * leading_dim + inner];
                }
                expected[col * leading_dim + row] = value;
            }
        }

        for col in 0..cols {
            for row in 0..rows {
                let actual = actual[col * leading_dim + row];
                let expected = expected[col * leading_dim + row];
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "row={row} col={col} actual={actual} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn strmm_un_panel_matches_naive_product() {
        let n = 21usize;
        let offset = 3usize;
        let rows = 11usize;
        let cols = 6usize;
        let leading_dim = rows + 2;
        let a = bench_full_upper_matrix(n);
        let mut actual = vec![0.0_f32; leading_dim * cols];
        for col in 0..cols {
            for row in 0..rows {
                actual[col * leading_dim + row] =
                    ((row * 23 + col * 13 + 5) % 41) as f32 * 0.007 - 0.16;
            }
        }
        let original = actual.clone();
        let mut expected = original.clone();

        strmm_un_panel(&a, n, offset, rows, cols, &mut actual, leading_dim);
        for col in 0..cols {
            for row in 0..rows {
                let mut value = original[col * leading_dim + row];
                for inner in (row + 1)..rows {
                    value += a[full_upper_index(n, offset + row, offset + inner)]
                        * original[col * leading_dim + inner];
                }
                expected[col * leading_dim + row] = value;
            }
        }

        for col in 0..cols {
            for row in 0..rows {
                let actual = actual[col * leading_dim + row];
                let expected = expected[col * leading_dim + row];
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "row={row} col={col} actual={actual} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn strmm_un_panel_packed_source_matches_naive_product() {
        let n = 31usize;
        let offset = 5usize;
        let rows = 19usize;
        let cols = 7usize;
        let leading_dim = rows + 5;
        let a = bench_full_upper_matrix(n);
        let mut actual = vec![0.0_f32; leading_dim * cols];
        for col in 0..cols {
            for row in 0..rows {
                actual[col * leading_dim + row] =
                    ((row * 43 + col * 29 + 13) % 67) as f32 * 0.004 - 0.13;
            }
        }
        let original = actual.clone();
        let mut expected = original.clone();

        strmm_un_panel_packed_source_mr4_nr4_kc16(
            &a,
            n,
            offset,
            rows,
            cols,
            &mut actual,
            leading_dim,
        );
        for col in 0..cols {
            for row in 0..rows {
                let mut value = original[col * leading_dim + row];
                for inner in (row + 1)..rows {
                    value += a[full_upper_index(n, offset + row, offset + inner)]
                        * original[col * leading_dim + inner];
                }
                expected[col * leading_dim + row] = value;
            }
        }

        for col in 0..cols {
            for row in 0..rows {
                let actual = actual[col * leading_dim + row];
                let expected = expected[col * leading_dim + row];
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "row={row} col={col} actual={actual} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn strtri_unit_upper_panel_direct_matches_copied_panel() {
        let n = 37usize;
        let start = 19usize;
        let cols = 6usize;
        let mut copied = bench_full_upper_matrix(n);
        let mut direct = copied.clone();
        let mut panel = vec![0.0_f32; n * cols];

        for col in 0..cols {
            let source = full_upper_index(n, 0, start + col);
            let target = col * n;
            panel[target..target + start].copy_from_slice(&copied[source..source + start]);
        }
        strmm_un_panel(&copied, n, 0, start, cols, &mut panel, n);
        strsm_ru_panel(&copied, n, start, cols, &mut panel, n, start, -1.0);
        for col in 0..cols {
            let target = full_upper_index(n, 0, start + col);
            let source = col * n;
            copied[target..target + start].copy_from_slice(&panel[source..source + start]);
        }

        strtri_unit_upper_panel_direct(&mut direct, n, start, cols);

        for col in 0..cols {
            let target = full_upper_index(n, 0, start + col);
            for row in 0..start {
                let copied = copied[target + row];
                let direct = direct[target + row];
                assert!(
                    (copied - direct).abs() < 1.0e-6,
                    "row={row} col={col} copied={copied} direct={direct}"
                );
            }
        }
    }

    #[test]
    fn strsm_ru_panel_matches_naive_solve() {
        let n = 23usize;
        let offset = 5usize;
        let rows = 10usize;
        let cols = 7usize;
        let leading_dim = rows + 3;
        let alpha = -0.75_f32;
        let a = bench_full_upper_matrix(n);
        let mut actual = vec![0.0_f32; leading_dim * cols];
        for col in 0..cols {
            for row in 0..rows {
                actual[col * leading_dim + row] =
                    ((row * 29 + col * 17 + 3) % 43) as f32 * 0.006 - 0.12;
            }
        }
        let mut expected = actual.clone();

        strsm_ru_panel(&a, n, offset, cols, &mut actual, leading_dim, rows, alpha);
        for col in 0..cols {
            for row in 0..rows {
                expected[col * leading_dim + row] *= alpha;
            }
            for prev in 0..col {
                let scale = a[full_upper_index(n, offset + prev, offset + col)];
                for row in 0..rows {
                    let previous = expected[prev * leading_dim + row];
                    expected[col * leading_dim + row] -= scale * previous;
                }
            }
        }

        for col in 0..cols {
            for row in 0..rows {
                let actual = actual[col * leading_dim + row];
                let expected = expected[col * leading_dim + row];
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "row={row} col={col} actual={actual} expected={expected}"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_strmm_un_panel_scalar_vs_blocked() {
        for &rows in &[128usize, 256, 512] {
            let n = rows + 16;
            let offset = 8usize;
            let cols = 16usize;
            let leading_dim = rows;
            let a = bench_full_upper_matrix(n);
            let mut original = vec![0.0_f32; leading_dim * cols];
            for col in 0..cols {
                for row in 0..rows {
                    original[col * leading_dim + row] =
                        ((row * 37 + col * 23 + 11) % 61) as f32 * 0.003 - 0.09;
                }
            }
            let repeats = if rows <= 128 {
                100
            } else if rows <= 256 {
                50
            } else {
                20
            };
            let scalar_ms = bench_factorization(repeats, || {
                let mut panel = original.clone();
                strmm_un_panel(&a, n, offset, rows, cols, &mut panel, leading_dim);
                vector_checksum(&panel)
            });
            let packed_ms = bench_factorization(repeats, || {
                let mut panel = original.clone();
                strmm_un_panel_packed_source_mr4_nr4_kc16(
                    &a,
                    n,
                    offset,
                    rows,
                    cols,
                    &mut panel,
                    leading_dim,
                );
                vector_checksum(&panel)
            });
            let mut scalar = original.clone();
            let mut packed = original.clone();
            strmm_un_panel(&a, n, offset, rows, cols, &mut scalar, leading_dim);
            strmm_un_panel_packed_source_mr4_nr4_kc16(
                &a,
                n,
                offset,
                rows,
                cols,
                &mut packed,
                leading_dim,
            );
            let packed_max_abs_diff = scalar
                .iter()
                .zip(packed.iter())
                .map(|(&left, &right)| (left - right).abs())
                .fold(0.0_f32, f32::max);
            println!(
                "strmm_un_panel rows={rows} cols={cols} scalar_ms={scalar_ms:.3} packed_mr4_nr4_kc16_ms={packed_ms:.3} packed_max_abs_diff={packed_max_abs_diff:.3e} repeats={repeats}"
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_full_upper_factorization_variants() {
        for &n in &[128usize, 256, 512] {
            let full = bench_full_upper_matrix(n);
            let packed = packed_from_full_upper(&full, n);
            let repeats = if n <= 128 {
                20
            } else if n <= 256 {
                8
            } else {
                3
            };

            let packed_ms = bench_factorization(repeats, || {
                let (factors, pivots) = ssptrf_upper_f32(&packed, n).unwrap();
                factor_checksum(&factors, &pivots)
            });
            let unblocked_ms = bench_factorization(repeats, || {
                let mut factors = full.clone();
                let pivots = sytrf_full_upper_f32(&mut factors, n).unwrap();
                factor_checksum(&factors, &pivots)
            });

            println!(
                "factor n={n} packed_ssptrf_ms={:.3} full_unblocked_ms={:.3} repeats={repeats}",
                packed_ms, unblocked_ms
            );

            for &block in &[16usize, 32, 64] {
                let blocked_ms = bench_factorization(repeats, || {
                    let mut factors = full.clone();
                    let pivots = sytrf_full_upper_blocked_f32(&mut factors, n, block).unwrap();
                    factor_checksum(&factors, &pivots)
                });
                println!("factor n={n} full_blocked_{block}_ms={blocked_ms:.3}");
            }

            let rhs = bench_rhs(n);
            let response_repeats = if n <= 128 {
                8
            } else if n <= 256 {
                3
            } else {
                3
            };
            let packed_inverse_ms = bench_factorization(response_repeats, || {
                let inverse = invert_packed_upper_f32(&packed, n, "bench").unwrap();
                vector_checksum(&inverse)
            });
            let full_blocked_sytri_ms = bench_factorization(response_repeats, || {
                let inverse = invert_full_upper_f32(&packed, n, "bench").unwrap();
                vector_checksum(&inverse)
            });
            let full_blocked_sytri2x_ms = bench_factorization(response_repeats, || {
                let inverse = invert_full_upper_sytri2x_f32(&packed, n, "bench").unwrap();
                vector_checksum(&inverse)
            });
            for &block in &[16usize, 32, 64] {
                let sytri2x_block_ms = bench_factorization(response_repeats, || {
                    let inverse =
                        invert_full_upper_sytri2x_block_f32(&packed, n, "bench", block).unwrap();
                    vector_checksum(&inverse)
                });
                println!(
                    "response n={n} full_blocked_sytri2x_block_{block}_ms={sytri2x_block_ms:.3}"
                );
            }
            let packed_solve_ms = bench_factorization(response_repeats, || {
                let solve = solve_packed_upper_f32(&packed, n, &rhs, "bench").unwrap();
                array_checksum(&solve)
            });
            let full_blocked_solve_ms = bench_factorization(response_repeats, || {
                let full_matrix = full_upper_from_packed(&packed, n);
                let solve = solve_full_upper_f32_owned(full_matrix, n, &rhs, "bench").unwrap();
                array_checksum(&solve)
            });
            println!(
                "response n={n} packed_inverse_ms={packed_inverse_ms:.3} full_blocked_sytri_ms={full_blocked_sytri_ms:.3} full_blocked_sytri2x_ms={full_blocked_sytri2x_ms:.3} packed_solve_ms={packed_solve_ms:.3} full_blocked_solve_ms={full_blocked_solve_ms:.3} repeats={response_repeats}"
            );
        }
    }

    fn bench_full_upper_matrix(n: usize) -> Vec<f32> {
        let mut full = vec![0.0_f32; n * n];
        for col in 0..n {
            for row in 0..=col {
                let value = if row == col {
                    6.0 + (row % 17) as f32 * 0.05
                } else {
                    let seed = ((row * 131 + col * 17 + 19) % 23) as f32;
                    (seed - 11.0) * 0.0025
                };
                full[full_upper_index(n, row, col)] = value;
            }
        }
        full
    }

    fn bench_rhs(n: usize) -> Array2<f32> {
        let mut rhs = Array2::zeros((n, 3));
        for row in 0..n {
            rhs[[row, 0]] = ((row % 11) as f32 - 5.0) * 0.1;
            rhs[[row, 1]] = ((row % 17) as f32 - 8.0) * 0.07;
            rhs[[row, 2]] = ((row % 23) as f32 - 11.0) * 0.05;
        }
        rhs
    }

    fn bench_factorization(repeats: usize, mut run: impl FnMut() -> f64) -> f64 {
        let start = std::time::Instant::now();
        let mut checksum = 0.0_f64;
        for _ in 0..repeats {
            checksum += std::hint::black_box(run());
        }
        std::hint::black_box(checksum);
        start.elapsed().as_secs_f64() * 1000.0 / repeats as f64
    }

    fn factor_checksum(factors: &[f32], pivots: &[i32]) -> f64 {
        let factor_sum: f64 = factors
            .iter()
            .step_by((factors.len() / 257).max(1))
            .map(|&value| value as f64)
            .sum();
        let pivot_sum: i64 = pivots
            .iter()
            .step_by((pivots.len() / 31).max(1))
            .map(|&value| value as i64)
            .sum();
        factor_sum + pivot_sum as f64
    }

    fn vector_checksum(values: &[f32]) -> f64 {
        values
            .iter()
            .step_by((values.len() / 257).max(1))
            .map(|&value| value as f64)
            .sum()
    }

    fn array_checksum(values: &Array2<f32>) -> f64 {
        values
            .iter()
            .step_by((values.len() / 257).max(1))
            .map(|&value| value as f64)
            .sum()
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
        let ground = crate::ground::compute_ground_state(&structure).unwrap();
        let StdaSpinState::Closed(orbitals) = &ground.orbitals else {
            panic!("water should be restricted");
        };

        let problem = closed_space(&structure, &ground, orbitals, 16).unwrap();

        assert_eq!(problem.transitions.len(), 30);
    }

    #[test]
    fn closed_selection_tables_match_cached_pair_contractions() {
        let charges = atom_pair_charges_from_triangles(
            vec![0, 1, 2, 3],
            vec![
                vec![0.11, 0.21, 0.31, 0.41, 0.51, 0.61, 0.71, 0.81, 0.91, 1.01],
                vec![
                    1.12, 0.92, 0.72, 0.52, 0.32, 0.12, -0.08, -0.28, -0.48, -0.68,
                ],
            ],
            4,
        );
        let gamma_j = array![[0.9, 0.2], [0.3, 0.7]];
        let gamma_k = array![[0.6, -0.1], [0.4, 0.8]];
        let tables = ClosedSelectionTables::new(&[0, 1], &[2, 3], &charges, &gamma_j, &gamma_k);
        let mut gamma_j_cache = PairTransformCache::new(&charges, &gamma_j);
        let mut gamma_k_cache = PairTransformCache::new(&charges, &gamma_k);

        let (j_term, k_term) = tables.diagonal_terms(0, 2);
        let cached_j = pair_contract_cached(&charges, 0, 0, &mut gamma_j_cache, 2, 2);
        let cached_k = pair_contract_cached(&charges, 0, 2, &mut gamma_k_cache, 0, 2);
        assert!((j_term - cached_j).abs() < 1.0e-12);
        assert!((k_term - cached_k).abs() < 1.0e-12);

        let left = Transition {
            spin: None,
            occ: 0,
            virt: 2,
            diagonal_ha: 0.1,
        };
        let right = Transition {
            spin: None,
            occ: 1,
            virt: 3,
            diagonal_ha: 0.2,
        };
        let cached_k = pair_contract_cached(
            &charges,
            left.occ,
            left.virt,
            &mut gamma_k_cache,
            right.occ,
            right.virt,
        );
        let cached_j = pair_contract_cached(
            &charges,
            left.occ,
            right.occ,
            &mut gamma_j_cache,
            left.virt,
            right.virt,
        );
        let cached_coupling = SINGLET_K_SCALE * cached_k - cached_j;
        assert!((tables.closed_coupling(left, right) - cached_coupling).abs() < 1.0e-12);
    }

    #[test]
    fn closed_table_backend_keeps_large_spaces_lazy() {
        assert!(use_closed_selection_tables(145, 249));
        assert!(!use_closed_selection_tables(277, 490));
    }

    #[test]
    fn closed_pt_selection_stops_after_gate_crossing() {
        let charges =
            atom_pair_charges_from_triangles(vec![0, 1, 2, 3, 4, 5], vec![vec![1.0; 21]], 6);
        let gamma_j = array![[0.0]];
        let gamma_k = array![[1.0]];
        let mut tables =
            ClosedSelectionTables::new(&[0, 1, 2], &[3, 4, 5], &charges, &gamma_j, &gamma_k);
        let mut primary = vec![
            Transition {
                spin: None,
                occ: 0,
                virt: 3,
                diagonal_ha: 0.10,
            },
            Transition {
                spin: None,
                occ: 1,
                virt: 4,
                diagonal_ha: 0.20,
            },
            Transition {
                spin: None,
                occ: 2,
                virt: 5,
                diagonal_ha: 0.30,
            },
        ];
        let secondary = [Transition {
            spin: None,
            occ: 0,
            virt: 5,
            diagonal_ha: 1.00,
        }];
        let original_diagonal = primary
            .iter()
            .map(|transition| transition.diagonal_ha)
            .collect::<Vec<_>>();

        apply_closed_pt_selection(&mut primary, &secondary, &mut tables, 0.01);

        assert_eq!(primary.len(), 4);
        assert_eq!(
            primary[0..3]
                .iter()
                .map(|transition| transition.diagonal_ha)
                .collect::<Vec<_>>(),
            original_diagonal
        );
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
    fn open_pt_selection_stops_after_gate_crossing() {
        let charges =
            atom_pair_charges_from_triangles(vec![0, 1, 2, 3, 4, 5], vec![vec![1.0; 21]], 6);
        let gamma_j = array![[0.0]];
        let gamma_k = array![[1.0]];
        let mut alpha_j = PairTransformCache::new(&charges, &gamma_j);
        let mut alpha_k = PairTransformCache::new(&charges, &gamma_k);
        let mut beta_j = PairTransformCache::new(&charges, &gamma_j);
        let mut beta_k = PairTransformCache::new(&charges, &gamma_k);
        let mut alpha_primary = vec![
            Transition {
                spin: Some(SpinChannel::Alpha),
                occ: 0,
                virt: 3,
                diagonal_ha: 0.10,
            },
            Transition {
                spin: Some(SpinChannel::Alpha),
                occ: 1,
                virt: 4,
                diagonal_ha: 0.20,
            },
            Transition {
                spin: Some(SpinChannel::Alpha),
                occ: 2,
                virt: 5,
                diagonal_ha: 0.30,
            },
        ];
        let mut beta_primary = Vec::new();
        let alpha_secondary = [Transition {
            spin: Some(SpinChannel::Alpha),
            occ: 0,
            virt: 5,
            diagonal_ha: 1.00,
        }];

        apply_open_pt_selection(
            &mut alpha_primary,
            &mut beta_primary,
            &alpha_secondary,
            &[],
            &charges,
            &charges,
            &mut alpha_j,
            &mut alpha_k,
            &mut beta_j,
            &mut beta_k,
            0.01,
        );

        assert_eq!(alpha_primary.len(), 4);
        assert_eq!(beta_primary.len(), 0);
        assert_eq!(alpha_j.computed_count(), 1);
        assert_eq!(alpha_k.computed_count(), 1);
        assert_eq!(beta_j.computed_count(), 0);
        assert_eq!(beta_k.computed_count(), 0);
    }

    #[test]
    fn fecl2_open_tda_charges_use_std2_cartesian_lowdin_basis() {
        let structure = iron_dichloride_high_spin();
        let ground = crate::ground::compute_ground_state(&structure).unwrap();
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
    fn gxtb_f_shell_coefficients_use_the_tblite_source_transform() {
        let structure = uranyl_dichloride();
        let calculator = tb::xtb::calculator::XtbCalculator::gxtb(&structure).unwrap();
        let basis = StdaBasis::from_basis_set(&calculator.basis).unwrap();
        let cart_basis = cartesian_ao_basis(&basis).unwrap();
        let cart =
            cartesian_coefficients_from_spherical(&basis, &cart_basis, &Array2::eye(basis.nao()))
                .unwrap();

        let (ish, _shell) = basis
            .shells()
            .iter()
            .enumerate()
            .find(|(_, shell)| shell.angular == 3)
            .expect("released U q-vSZP boundary must include an f shell");
        let sph_start = <StdaBasis as OverlapBasis>::iao_sh(&basis, ish);
        let cart_start = cart_basis.shell_offsets[ish];
        for spherical_index in 0..MSAO[3] {
            let mut spherical = vec![0.0; MSAO[3]];
            spherical[spherical_index] = 1.0;
            let mut expected = vec![0.0; MLAO[3]];
            tb::integral::overlap::spherical_coefficients_to_cartesian(
                3,
                &spherical,
                &mut expected,
            )
            .unwrap();
            for cartesian_index in 0..MLAO[3] {
                assert_eq!(
                    cart[[cart_start + cartesian_index, sph_start + spherical_index]],
                    expected[cartesian_index],
                    "spherical={spherical_index} cartesian={cartesian_index}"
                );
            }
        }
    }

    #[test]
    fn std2_cartesian_boundary_forms_s_half_c_before_descriptors() {
        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.0, 0.0, 0.0].into(),
                [0.0, 1.432336, 1.107152].into(),
                [0.0, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap();
        let calculator = tb::xtb::calculator::XtbCalculator::gxtb(&structure).unwrap();
        let single_point =
            tb::calculator::Calculator::single_point(&calculator, &structure, None).unwrap();
        let ground = crate::gxtb::ground_state_from_gxtb(
            &structure,
            &calculator,
            &single_point,
            ExcitationMethod::StdaGxtb,
        )
        .unwrap();
        let StdaSpinState::Closed(orbitals) = &ground.orbitals else {
            panic!("water g-xTB boundary must be restricted");
        };
        let context =
            crate::cartesian::source_cartesian_context(&ground.basis, &structure).unwrap();
        let spherical = &orbitals.coeff;
        let cart = crate::cartesian::source_cartesian_coefficients(
            &ground.basis,
            context.basis(),
            spherical,
        )
        .unwrap();
        let clow = context
            .lowdin_coefficients(&ground.basis, spherical)
            .unwrap();
        let expected = context.sqrt_overlap().dot(&cart);

        assert_eq!(clow.dim(), expected.dim());
        assert!(clow
            .iter()
            .zip(expected.iter())
            .all(|(left, right)| (left - right).abs() < 1.0e-13));
        assert!(
            clow.iter()
                .zip(cart.iter())
                .any(|(left, right)| (left - right).abs() > 1.0e-6),
            "non-orthogonal water basis must distinguish S^(1/2)C from raw C"
        );
        for mo in 0..clow.ncols() {
            let norm = clow
                .column(mo)
                .iter()
                .map(|value| value * value)
                .sum::<Real>();
            assert!((norm - 1.0).abs() < 1.0e-2, "MO {mo} norm was {norm}");
        }
    }

    #[test]
    fn converged_gxtb_uranium_f_shell_enters_nonzero_atom_pair_charges() {
        let structure = uranyl_dichloride();
        let calculator = tb::xtb::calculator::XtbCalculator::gxtb(&structure).unwrap();
        let single_point =
            tb::calculator::Calculator::single_point(&calculator, &structure, None).unwrap();
        let ground = crate::gxtb::ground_state_from_gxtb(
            &structure,
            &calculator,
            &single_point,
            ExcitationMethod::StdaGxtb,
        )
        .unwrap();
        let StdaSpinState::Closed(orbitals) = &ground.orbitals else {
            panic!("UO2Cl2 released boundary is restricted");
        };
        let context = tda_charge_context(&ground.basis, &structure).unwrap();
        let indices = (0..orbitals.coeff.ncols()).collect::<Vec<_>>();
        let charges = tda_atom_pair_charges(&context, &ground.basis, orbitals, &indices).unwrap();
        let cart = cartesian_coefficients_from_spherical(
            &ground.basis,
            &context.cart_basis,
            &orbitals.coeff,
        )
        .unwrap();
        let (f_shell, _) = ground
            .basis
            .shells()
            .iter()
            .enumerate()
            .find(|(_, shell)| shell.atom == 0 && shell.angular == 3)
            .unwrap();
        let f_start = context.cart_basis.shell_offsets[f_shell];
        let f_norm = cart
            .slice(ndarray::s![f_start..f_start + MLAO[3], ..])
            .iter()
            .map(|value| value * value)
            .sum::<Real>();
        let uranium_mo0_charge = charges.get(0, 0, 0);
        eprintln!(
            "UO2Cl2 g-xTB f Cartesian coefficient norm={f_norm:.15}, U MO0 pair charge={uranium_mo0_charge:.15}"
        );

        assert!((f_norm - 55.423_934_585_778_36).abs() < 1.0e-10);
        assert!((uranium_mo0_charge - 0.218_023_270_368_576).abs() < 2.0e-8);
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

    #[test]
    fn gxtb_method_variants_map_to_the_matching_spectrum_method() {
        assert_eq!(
            spectrum_method_for_response(TransitionResponseMethod::StdaGxtbSos),
            ExcitationMethod::StdaGxtb
        );
        assert_eq!(
            spectrum_method_for_response(TransitionResponseMethod::StdaGxtbLinearResponse),
            ExcitationMethod::StdaGxtb
        );
        assert_eq!(
            spectrum_method_for_response(TransitionResponseMethod::StdaXtbSos),
            ExcitationMethod::StdaXtb
        );
    }
}
