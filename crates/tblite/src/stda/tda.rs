use algebra::lapack::{eigenvalues_eigenvectors, symmetric_eigenpairs_upper_partial};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::error::{Error, Result};
use crate::properties::{
    ExcitationMethod, ExcitationRequest, ExcitationSpectrum, ExcitedState, OrbitalSpin,
    OrbitalTransition,
};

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
    by_atom: Vec<Array2<Real>>,
}

impl AtomPairCharges {
    fn natoms(&self) -> usize {
        self.by_atom.len()
    }

    fn nlocal(&self) -> usize {
        self.by_atom.first().map_or(0, Array2::nrows)
    }

    fn get(&self, atom: usize, p: usize, q: usize) -> Real {
        self.by_atom[atom][[self.mo_to_local[p], self.mo_to_local[q]]]
    }

    fn pair_index(&self, p: usize, q: usize) -> usize {
        let lp = self.mo_to_local[p];
        let lq = self.mo_to_local[q];
        let hi = lp.max(lq);
        let lo = lp.min(lq);
        hi * (hi + 1) / 2 + lo
    }
}

#[derive(Debug)]
struct PairTransformCache<'a> {
    charges: &'a AtomPairCharges,
    gamma: &'a Array2<Real>,
    transformed: Vec<Option<Vec<Real>>>,
    computed: usize,
}

impl<'a> PairTransformCache<'a> {
    fn new(charges: &'a AtomPairCharges, gamma: &'a Array2<Real>) -> Self {
        let nlocal = charges.nlocal();
        Self {
            charges,
            gamma,
            transformed: vec![None; nlocal * (nlocal + 1) / 2],
            computed: 0,
        }
    }

    fn ensure(&mut self, p: usize, q: usize) -> usize {
        let pair = self.charges.pair_index(p, q);
        if self.transformed[pair].is_none() {
            let nat = self.charges.natoms();
            let mut values = vec![0.0; nat];
            for (a, value) in values.iter_mut().enumerate() {
                for b in 0..nat {
                    *value += self.gamma[[a, b]] * self.charges.get(b, p, q);
                }
            }
            self.transformed[pair] = Some(values);
            self.computed += 1;
        }
        pair
    }

    #[cfg(test)]
    fn computed_count(&self) -> usize {
        self.computed
    }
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

fn compute_closed_spectrum(
    structure: &Structure,
    ground: &StdaGroundState,
    orbitals: &StdaOrbitals,
    request: ExcitationRequest,
) -> Result<ExcitationSpectrum> {
    let (occ_min_ha, virt_max_ha) = active_energy_window(&[orbitals])?;
    let occupied = active_occupied_indices(orbitals, occ_min_ha);
    let virtuals = active_virtual_indices(orbitals, virt_max_ha);
    if occupied.is_empty() || virtuals.is_empty() {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB needs at least one occupied and one virtual orbital".to_string(),
        ));
    }

    let lowdin = lowdin_factor(&ground.overlap)?;
    let clow = lowdin_coefficients(&lowdin, &orbitals.coeff);
    let active_indices = merged_indices(&[&occupied, &virtuals]);
    let atom_charges = atom_pair_charges(
        ground.basis.ao_atom(),
        structure.natoms,
        &clow,
        &active_indices,
    );
    let gamma_j = response_gamma(structure, AX, BETA_J)?;
    let gamma_k = response_gamma(structure, 1.0, ALPHA_K)?;
    let mut gamma_j_cache = PairTransformCache::new(&atom_charges, &gamma_j);
    let mut gamma_k_cache = PairTransformCache::new(&atom_charges, &gamma_k);
    let candidates = selected_closed_transitions(
        &occupied,
        &virtuals,
        orbitals,
        &atom_charges,
        &mut gamma_j_cache,
        &mut gamma_k_cache,
        request.nstates,
    )?;
    let matrix = closed_tda_matrix(
        &candidates,
        &atom_charges,
        &mut gamma_j_cache,
        &mut gamma_k_cache,
    );
    let (values, vectors) = solve_tda_roots(&matrix, request.nstates, "sTDA TDA")?;

    let states = closed_states_from_eigenpairs(
        request,
        &candidates,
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

    let lowdin = lowdin_factor(&ground.overlap)?;
    let alpha_clow = lowdin_coefficients(&lowdin, &alpha.coeff);
    let beta_clow = lowdin_coefficients(&lowdin, &beta.coeff);
    let alpha_indices = merged_indices(&[&active.alpha_occ, &active.alpha_virt]);
    let beta_indices = merged_indices(&[&active.beta_occ, &active.beta_virt]);
    let alpha_charges = atom_pair_charges(
        ground.basis.ao_atom(),
        structure.natoms,
        &alpha_clow,
        &alpha_indices,
    );
    let beta_charges = atom_pair_charges(
        ground.basis.ao_atom(),
        structure.natoms,
        &beta_clow,
        &beta_indices,
    );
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
    let mut charges = (0..natoms)
        .map(|_| Array2::zeros((nactive, nactive)))
        .collect::<Vec<_>>();
    for mu in 0..clow.nrows() {
        let atom = ao_atom[mu];
        for (local_i, &i) in mo_indices.iter().enumerate() {
            let ci = clow[[mu, i]];
            for (local_j, &j) in mo_indices.iter().take(local_i + 1).enumerate() {
                charges[atom][[local_i, local_j]] += ci * clow[[mu, j]];
            }
        }
    }
    for charge in &mut charges {
        for i in 0..nactive {
            for j in 0..i {
                charge[[j, i]] = charge[[i, j]];
            }
        }
    }
    AtomPairCharges {
        mo_to_local,
        by_atom: charges,
    }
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
    if nstates > MAX_TRANSITIONS {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB request asks for {nstates} states but the dense transition cap is {MAX_TRANSITIONS}"
        )));
    }
    let mut transitions = Vec::new();
    for &occ in occupied {
        for &virt in virtuals {
            let gap = orbitals.energies_ha[virt] - orbitals.energies_ha[occ];
            if gap <= 0.0 {
                continue;
            }
            let j_term = pair_contract_cached(atom_charges, occ, occ, gamma_j, virt, virt);
            let k_term = pair_contract_cached(atom_charges, occ, virt, gamma_k, occ, virt);
            transitions.push(Transition {
                spin: None,
                occ,
                virt,
                diagonal_ha: gap - j_term + SINGLET_K_SCALE * k_term + k_shift_to_diagonal(k_term),
            });
        }
    }
    keep_lowest_transitions(&mut transitions, nstates)?;
    Ok(transitions)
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
    if nstates > MAX_TRANSITIONS {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB request asks for {nstates} states but the dense transition cap is {MAX_TRANSITIONS}"
        )));
    }
    let mut transitions = Vec::new();
    append_open_transitions(
        SpinChannel::Alpha,
        alpha,
        &active.alpha_occ,
        &active.alpha_virt,
        alpha_charges,
        nuhf,
        alpha_j,
        alpha_k,
        &mut transitions,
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
        &mut transitions,
    );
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

    let target = nstates.saturating_mul(8).min(MAX_TRANSITIONS).max(nstates);
    if transitions.len() > target {
        transitions.select_nth_unstable_by(target, |left, right| {
            left.diagonal_ha.total_cmp(&right.diagonal_ha)
        });
        transitions.truncate(target);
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
    transitions: &mut Vec<Transition>,
) {
    let nocc = occupied.len();
    let nsomo = match spin {
        SpinChannel::Alpha => nocc.saturating_sub(nuhf),
        SpinChannel::Beta => nocc + nuhf,
    };
    let range_ha = SPECTRAL_RANGE_EV / EV_PER_HARTREE;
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
            if diagonal_ha > range_ha {
                continue;
            }
            transitions.push(Transition {
                spin: Some(spin),
                occ,
                virt,
                diagonal_ha,
            });
        }
    }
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

    let range_ha = SPECTRAL_RANGE_EV / EV_PER_HARTREE;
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
    let pair = right_cache.ensure(r, s);
    let right = right_cache.transformed[pair]
        .as_ref()
        .expect("pair transform cache entry was just initialized");
    let nat = left_charges.natoms();
    let mut value = 0.0;
    for a in 0..nat {
        let left = left_charges.get(a, p, q);
        if left.abs() < 1.0e-14 {
            continue;
        }
        value += left * right[a];
    }
    value
}

fn k_shift_to_diagonal(k_ha: Real) -> Real {
    let max_shift = K_SHIFT_MAX_EV / EV_PER_HARTREE;
    let width = K_SHIFT_WIDTH_EV / EV_PER_HARTREE;
    max_shift / (1.0 + (k_ha / width).powi(K_SHIFT_STEEP))
}

fn somo_shift_to_diagonal(nsomo: usize, occ: usize, virt: usize, k_ha: Real) -> Real {
    let touches_somo = occ + 1 > nsomo || virt < nsomo;
    if !touches_somo {
        return 0.0;
    }
    let max_shift = SOMO_SHIFT_MAX_EV / EV_PER_HARTREE;
    let width = SOMO_SHIFT_WIDTH_EV / EV_PER_HARTREE;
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
    let mut dipoles = Vec::with_capacity(transitions.len());
    for transition in transitions {
        let mut dipole = [0.0; 3];
        for dim in 0..3 {
            dipole[dim] = mo_matrix_element(
                &orbitals.coeff,
                &dipole_integrals[dim],
                transition.occ,
                transition.virt,
            );
        }
        dipoles.push(dipole);
    }
    dipoles
}

fn open_transition_dipoles(
    transitions: &[Transition],
    alpha: &StdaOrbitals,
    beta: &StdaOrbitals,
    dipole_integrals: &[Array2<Real>; 3],
) -> Vec<[Real; 3]> {
    let mut dipoles = Vec::with_capacity(transitions.len());
    for transition in transitions {
        let orbitals = match transition.spin.expect("open-shell transition has spin") {
            SpinChannel::Alpha => alpha,
            SpinChannel::Beta => beta,
        };
        let mut dipole = [0.0; 3];
        for dim in 0..3 {
            dipole[dim] = mo_matrix_element(
                &orbitals.coeff,
                &dipole_integrals[dim],
                transition.occ,
                transition.virt,
            );
        }
        dipoles.push(dipole);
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

    #[test]
    fn k_shift_matches_xtb4stda_rational_damping() {
        let max_shift = k_shift_to_diagonal(0.0) * EV_PER_HARTREE;
        let width_shift = k_shift_to_diagonal(0.10 / EV_PER_HARTREE) * EV_PER_HARTREE;
        let damped_shift = k_shift_to_diagonal(0.20 / EV_PER_HARTREE) * EV_PER_HARTREE;

        assert!((max_shift - 0.5).abs() < 1.0e-12);
        assert!((width_shift - 0.25).abs() < 1.0e-12);
        assert!((damped_shift - 0.5 / 17.0).abs() < 1.0e-12);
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
        let ordinary = somo_shift_to_diagonal(1, 0, 2, 0.0) * EV_PER_HARTREE;
        let alpha_somo = somo_shift_to_diagonal(1, 1, 2, 0.0) * EV_PER_HARTREE;
        let beta_somo = somo_shift_to_diagonal(3, 0, 1, 0.50 / EV_PER_HARTREE) * EV_PER_HARTREE;

        assert_eq!(ordinary, 0.0);
        assert!((alpha_somo - 1.0).abs() < 1.0e-12);
        assert!((beta_somo - 0.5).abs() < 1.0e-12);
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
        let charges = AtomPairCharges {
            mo_to_local: vec![0, 1, 2, 3],
            by_atom: vec![array![
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]],
        };
        let gamma = array![[1.0e-12]];
        let mut gamma_j = PairTransformCache::new(&charges, &gamma);
        let mut gamma_k = PairTransformCache::new(&charges, &gamma);
        let mut transitions = Vec::new();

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
        );

        assert_eq!(transitions.len(), 1);
        let bare_gap_ev = 10.0;
        let shift_ev = (transitions[0].diagonal_ha * EV_PER_HARTREE) - bare_gap_ev;
        assert!((shift_ev - 1.5).abs() < 1.0e-6);
    }

    #[test]
    fn cached_pair_contract_matches_direct_atom_contraction() {
        let charges = AtomPairCharges {
            mo_to_local: vec![0, 1, 2],
            by_atom: vec![
                array![[0.9, 0.2, -0.4], [0.2, 0.6, 0.3], [-0.4, 0.3, 0.7]],
                array![[0.1, -0.5, 0.8], [-0.5, 0.4, -0.2], [0.8, -0.2, 0.5]],
            ],
        };
        let gamma = array![[0.7, 0.2], [0.2, 1.1]];
        let mut cache = PairTransformCache::new(&charges, &gamma);

        let cached = pair_contract_cached(&charges, 0, 1, &mut cache, 1, 2);
        let direct = (0..charges.natoms())
            .map(|a| {
                let left = charges.get(a, 0, 1);
                (0..charges.natoms())
                    .map(|b| left * gamma[[a, b]] * charges.get(b, 1, 2))
                    .sum::<Real>()
            })
            .sum::<Real>();

        assert!((cached - direct).abs() < 1.0e-12);
        assert_eq!(cache.computed_count(), 1);
        let cached_again = pair_contract_cached(&charges, 0, 1, &mut cache, 1, 2);
        assert_eq!(cached_again, cached);
        assert_eq!(cache.computed_count(), 1);
    }

    #[test]
    fn open_selection_keeps_requested_dense_window() {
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
        let charges = AtomPairCharges {
            mo_to_local: vec![0, 1, 2, 3, 4, 5],
            by_atom: vec![Array2::eye(6)],
        };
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

        assert_eq!(transitions.len(), 8);
        assert!(transitions
            .windows(2)
            .all(|pair| pair[0].diagonal_ha <= pair[1].diagonal_ha));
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
