use algebra::lapack::eigenvalues_eigenvectors;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::error::{Error, Result};
use crate::properties::{
    ExcitationMethod, ExcitationRequest, ExcitationSpectrum, ExcitedState, OrbitalTransition,
};

use super::ground::StdaGroundState;
use super::parameters::{hardness, EV_PER_HARTREE};

const AX: Real = 0.5;
const SINGLET_K_SCALE: Real = 2.0;
const BETA_J: Real = 4.0;
const ALPHA_K: Real = 2.0;
const K_SHIFT_MAX_EV: Real = 0.5;
const K_SHIFT_WIDTH_EV: Real = 0.10;
const K_SHIFT_STEEP: i32 = 4;
const MAX_TRANSITIONS: usize = 4096;

#[derive(Debug, Clone, Copy)]
struct Transition {
    occ: usize,
    virt: usize,
    diagonal_ha: Real,
}

pub(crate) fn compute_spectrum(
    structure: &Structure,
    ground: &StdaGroundState,
    request: ExcitationRequest,
) -> Result<ExcitationSpectrum> {
    let occupied = occupied_indices(&ground.occ);
    let virtuals = virtual_indices(&ground.occ);
    if occupied.is_empty() || virtuals.is_empty() {
        return Err(Error::UnsupportedProperty(
            "sTDA-xTB needs at least one occupied and one virtual orbital".to_string(),
        ));
    }

    let clow = lowdin_coefficients(&ground.overlap, &ground.coeff)?;
    let atom_charges = atom_pair_charges(ground.basis.ao_atom(), structure.natoms, &clow);
    let gamma_j = response_gamma(structure, AX, BETA_J)?;
    let gamma_k = response_gamma(structure, 1.0, ALPHA_K)?;
    let candidates = selected_transitions(
        &occupied,
        &virtuals,
        ground,
        &atom_charges,
        &gamma_j,
        &gamma_k,
        request.nstates,
    )?;
    let matrix = tda_matrix(&candidates, &atom_charges, &gamma_j, &gamma_k);
    let (values, vectors) = eigenvalues_eigenvectors(&matrix)
        .map_err(|err| Error::Linalg(format!("sTDA TDA diagonalization failed: {err}")))?;

    let states = states_from_eigenpairs(request, &candidates, &values, &vectors, ground)?;

    Ok(ExcitationSpectrum {
        method: ExcitationMethod::StdaXtb,
        states,
    })
}

fn lowdin_coefficients(overlap: &Array2<Real>, coeff: &Array2<Real>) -> Result<Array2<Real>> {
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
    Ok(sqrt_overlap.dot(coeff))
}

fn atom_pair_charges(ao_atom: &[usize], natoms: usize, clow: &Array2<Real>) -> Vec<Array2<Real>> {
    let nmo = clow.ncols();
    let mut charges = (0..natoms)
        .map(|_| Array2::zeros((nmo, nmo)))
        .collect::<Vec<_>>();
    for mu in 0..clow.nrows() {
        let atom = ao_atom[mu];
        for i in 0..nmo {
            let ci = clow[[mu, i]];
            for j in 0..=i {
                charges[atom][[i, j]] += ci * clow[[mu, j]];
            }
        }
    }
    for charge in &mut charges {
        for i in 0..nmo {
            for j in 0..i {
                charge[[j, i]] = charge[[i, j]];
            }
        }
    }
    charges
}

fn response_gamma(structure: &Structure, scale: Real, exponent: Real) -> Result<Array2<Real>> {
    let nat = structure.natoms;
    let mut matrix = Array2::zeros((nat, nat));
    for i in 0..nat {
        let zi = structure.elements[i].atomic_number() as usize;
        let eta_i = hardness(zi)?;
        for j in 0..=i {
            let zj = structure.elements[j].atomic_number() as usize;
            let eta_j = hardness(zj)?;
            let x = 0.5 * (eta_i + eta_j) * scale;
            let dx = structure.positions[i].x - structure.positions[j].x;
            let dy = structure.positions[i].y - structure.positions[j].y;
            let dz = structure.positions[i].z - structure.positions[j].z;
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let value = 1.0 / (r.powf(exponent) + 1.0 / x.powf(exponent)).powf(1.0 / exponent);
            matrix[[i, j]] = value;
            matrix[[j, i]] = value;
        }
    }
    Ok(matrix)
}

fn selected_transitions(
    occupied: &[usize],
    virtuals: &[usize],
    ground: &StdaGroundState,
    atom_charges: &[Array2<Real>],
    gamma_j: &Array2<Real>,
    gamma_k: &Array2<Real>,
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
            let gap = ground.energies_ha[virt] - ground.energies_ha[occ];
            if gap <= 0.0 {
                continue;
            }
            let j_term = pair_contract(atom_charges, gamma_j, occ, occ, virt, virt);
            let k_term = pair_contract(atom_charges, gamma_k, occ, virt, occ, virt);
            transitions.push(Transition {
                occ,
                virt,
                diagonal_ha: gap - j_term + SINGLET_K_SCALE * k_term + k_shift_to_diagonal(k_term),
            });
        }
    }
    transitions.sort_by(|left, right| left.diagonal_ha.total_cmp(&right.diagonal_ha));

    let target = nstates.saturating_mul(8).min(MAX_TRANSITIONS).max(nstates);
    let keep = transitions.len().min(target);
    transitions.truncate(keep);
    if transitions.len() < nstates {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB found {} single excitations but {nstates} states were requested",
            transitions.len()
        )));
    }
    Ok(transitions)
}

fn tda_matrix(
    transitions: &[Transition],
    atom_charges: &[Array2<Real>],
    gamma_j: &Array2<Real>,
    gamma_k: &Array2<Real>,
) -> Array2<Real> {
    let n = transitions.len();
    let mut matrix = Array2::zeros((n, n));
    for p in 0..n {
        matrix[[p, p]] = transitions[p].diagonal_ha;
        for q in 0..p {
            let left = transitions[p];
            let right = transitions[q];
            let k = pair_contract(
                atom_charges,
                gamma_k,
                left.occ,
                left.virt,
                right.occ,
                right.virt,
            );
            let j = pair_contract(
                atom_charges,
                gamma_j,
                left.occ,
                right.occ,
                left.virt,
                right.virt,
            );
            let value = SINGLET_K_SCALE * k - j;
            matrix[[p, q]] = value;
            matrix[[q, p]] = value;
        }
    }
    matrix
}

fn pair_contract(
    atom_charges: &[Array2<Real>],
    gamma: &Array2<Real>,
    p: usize,
    q: usize,
    r: usize,
    s: usize,
) -> Real {
    let nat = atom_charges.len();
    let mut value = 0.0;
    for a in 0..nat {
        let left = atom_charges[a][[p, q]];
        if left.abs() < 1.0e-14 {
            continue;
        }
        for b in 0..nat {
            value += left * gamma[[a, b]] * atom_charges[b][[r, s]];
        }
    }
    value
}

fn k_shift_to_diagonal(k_ha: Real) -> Real {
    let max_shift = K_SHIFT_MAX_EV / EV_PER_HARTREE;
    let width = K_SHIFT_WIDTH_EV / EV_PER_HARTREE;
    max_shift / (1.0 + (k_ha / width).powi(K_SHIFT_STEEP))
}

fn states_from_eigenpairs(
    request: ExcitationRequest,
    transitions: &[Transition],
    values: &Array1<Real>,
    vectors: &Array2<Real>,
    ground: &StdaGroundState,
) -> Result<Vec<ExcitedState>> {
    let mut states = Vec::new();
    for state_idx in 0..values.len() {
        let energy_ha = values[state_idx];
        if energy_ha <= 1.0e-8 {
            continue;
        }
        let transition_dipole = transition_dipole(transitions, vectors, state_idx, ground);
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

fn transition_dipole(
    transitions: &[Transition],
    vectors: &Array2<Real>,
    state_idx: usize,
    ground: &StdaGroundState,
) -> [Real; 3] {
    let mut dipole = [0.0; 3];
    for (idx, transition) in transitions.iter().enumerate() {
        let amplitude = vectors[[idx, state_idx]];
        for dim in 0..3 {
            let mu = mo_matrix_element(
                &ground.coeff,
                &ground.dipole[dim],
                transition.occ,
                transition.virt,
            );
            dipole[dim] += amplitude * mu;
        }
    }
    let scale = 2.0_f64.sqrt();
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
    let mut values = transitions
        .iter()
        .enumerate()
        .map(|(idx, transition)| OrbitalTransition {
            occupied: transition.occ,
            virtual_orbital: transition.virt,
            weight: vectors[[idx, state_idx]],
        })
        .collect::<Vec<_>>();
    values.sort_by(|left, right| right.weight.abs().total_cmp(&left.weight.abs()));
    values.truncate(4);
    values
}

fn occupied_indices(occ: &Array1<Real>) -> Vec<usize> {
    occ.iter()
        .enumerate()
        .filter_map(|(idx, &value)| (value > 1.0).then_some(idx))
        .collect()
}

fn virtual_indices(occ: &Array1<Real>) -> Vec<usize> {
    occ.iter()
        .enumerate()
        .filter_map(|(idx, &value)| (value < 1.0e-8).then_some(idx))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_shift_matches_xtb4stda_rational_damping() {
        let max_shift = k_shift_to_diagonal(0.0) * EV_PER_HARTREE;
        let width_shift = k_shift_to_diagonal(0.10 / EV_PER_HARTREE) * EV_PER_HARTREE;
        let damped_shift = k_shift_to_diagonal(0.20 / EV_PER_HARTREE) * EV_PER_HARTREE;

        assert!((max_shift - 0.5).abs() < 1.0e-12);
        assert!((width_shift - 0.25).abs() < 1.0e-12);
        assert!((damped_shift - 0.5 / 17.0).abs() < 1.0e-12);
    }
}
