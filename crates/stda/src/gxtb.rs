use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};
use std::borrow::Cow;

use tb::basis::BasisSet;
use tb::electronic::ElectronicState;
use tb::error::{Error, Result};
use tb::integral::{compute_overlap, dipole::compute_dipole};
use tb::properties::ExcitationMethod;
use tb::xtb::ConvergenceReport;
use tb::xtb::GxtbCalculation;

use crate::basis::StdaBasis;
use crate::ground::{convert_to_electric_dipole, stda_lattice};
use crate::input::{ResponseInput as StdaGroundState, StdaOrbitals, StdaSpinState};

/// Import a converged g-xTB SCF boundary into the sTDA response model.
///
/// Evidence boundary: released ARM64 g-xTB binary
/// SHA-256 `874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf`.
/// Its water Molden capture has one restricted coefficient/energy channel and
/// raw two-electron occupations; the FeCl2 high-spin capture has distinct
/// Alpha/Beta coefficient, energy, and occupation channels. The in-memory
/// representation mirrors those boundaries without reconstructing orbitals.
pub(crate) fn ground_state_from_gxtb(
    calculation: &GxtbCalculation,
    convergence: ConvergenceReport,
) -> Result<StdaGroundState<'_>> {
    if !convergence.converged {
        return Err(Error::Convergence(
            "STDA-g-xTB requires a converged g-xTB single point".to_string(),
        ));
    }
    let state = calculation.state()?.ok_or_else(|| {
        Error::InvalidInput(
            "STDA-g-xTB requires an accepted electronic state in the g-xTB session".to_string(),
        )
    })?;
    ground_state_from_converged_gxtb_state(calculation.structure(), calculation.basis(), state)
}

/// Borrow a caller-verified converged g-xTB state's orbitals and energies.
/// Restricted raw alpha/beta occupations are summed once into a logical channel;
/// unrestricted occupations remain borrowed. No density is copied or reconstructed.
pub(crate) fn ground_state_from_converged_gxtb_state<'a>(
    structure: &Structure,
    basis: &BasisSet,
    state: &'a ElectronicState,
) -> Result<StdaGroundState<'a>> {
    ground_state_from_converged_state(structure, basis, state, ExcitationMethod::StdaGxtb, false)
}

pub(crate) fn ground_state_from_converged_state<'a>(
    structure: &Structure,
    basis: &BasisSet,
    state: &'a ElectronicState,
    method: ExcitationMethod,
    shared_open_shell: bool,
) -> Result<StdaGroundState<'a>> {
    crate::validate_periodic_cell(structure)?;
    validate_structure_basis_boundary(structure, basis)?;

    let stda_basis = StdaBasis::from_basis_set(basis)?;
    let orbitals = orbitals_from_state(structure, stda_basis.nao(), state, shared_open_shell)?;
    let lattice = stda_lattice(structure)?;
    let overlap = compute_overlap(&stda_basis, structure, lattice)
        .map_err(|error| Error::Integral(error.to_string()))?;
    let mut dipole = compute_dipole(&stda_basis, structure, lattice)
        .map_err(|error| Error::Integral(error.to_string()))?;
    convert_to_electric_dipole(&mut dipole, &overlap, &stda_basis, structure);

    Ok(StdaGroundState {
        method,
        basis: Cow::Owned(stda_basis),
        orbitals,
        dipole: Cow::Owned(dipole),
    })
}

fn validate_structure_basis_boundary(structure: &Structure, basis: &BasisSet) -> Result<()> {
    if structure.natoms != structure.elements.len()
        || basis.atomic_numbers.len() != structure.natoms
    {
        return Err(Error::InvalidInput(
            "STDA-g-xTB structure and basis atom counts differ".to_string(),
        ));
    }
    for (atom, (&expected_z, element)) in basis
        .atomic_numbers
        .iter()
        .zip(structure.elements.iter())
        .enumerate()
    {
        let actual_z = element.atomic_number() as usize;
        if expected_z != actual_z {
            return Err(Error::InvalidInput(format!(
                "STDA-g-xTB basis atom {atom} has Z={expected_z}, structure has Z={actual_z}"
            )));
        }
    }
    Ok(())
}

fn orbitals_from_state<'a>(
    structure: &Structure,
    nao: usize,
    state: &'a ElectronicState,
    shared_open_shell: bool,
) -> Result<StdaSpinState<'a>> {
    let rounded_nuhf = state.nuhf.round();
    if !state.nuhf.is_finite() || (state.nuhf - rounded_nuhf).abs() > 1.0e-8 || rounded_nuhf < 0.0 {
        return Err(Error::InvalidInput(format!(
            "STDA-g-xTB requires an integral non-negative UHF count, got {}",
            state.nuhf
        )));
    }
    let nuhf = rounded_nuhf as usize;
    if nuhf != structure.num_unpaired {
        return Err(Error::InvalidInput(format!(
            "STDA-g-xTB state has {nuhf} unpaired electrons but the structure requests {}",
            structure.num_unpaired
        )));
    }

    match state.nspin {
        1 => {
            if nuhf != 0 && shared_open_shell {
                let alpha = import_orbitals(
                    nao,
                    state.coeff.first(),
                    state.emo.first(),
                    state.focc.first().map(Cow::Borrowed),
                    "restricted alpha",
                    1.0,
                )?;
                let beta = import_orbitals(
                    nao,
                    state.coeff.first(),
                    state.emo.first(),
                    state.focc.get(1).map(Cow::Borrowed),
                    "restricted beta",
                    1.0,
                )?;
                return Ok(StdaSpinState::Open { alpha, beta, nuhf });
            }
            if nuhf != 0 {
                return Err(Error::InvalidInput(
                    "STDA-g-xTB open-shell input requires a two-channel unrestricted state"
                        .to_string(),
                ));
            }
            let occupation = state.logical_occupation(0).ok_or_else(|| {
                Error::InvalidInput(
                    "STDA-g-xTB restricted state is missing occupations".to_string(),
                )
            })?;
            Ok(StdaSpinState::Closed(import_orbitals(
                nao,
                state.coeff.first(),
                state.emo.first(),
                Some(Cow::Owned(occupation)),
                "restricted",
                2.0,
            )?))
        }
        2 => {
            if nuhf == 0 {
                return Err(Error::InvalidInput(
                    "STDA-g-xTB unrestricted response requires at least one unpaired electron"
                        .to_string(),
                ));
            }
            let alpha = import_orbitals(
                nao,
                state.coeff.first(),
                state.emo.first(),
                state.focc.first().map(Cow::Borrowed),
                "alpha",
                1.0,
            )?;
            let beta = import_orbitals(
                nao,
                state.coeff.get(1),
                state.emo.get(1),
                state.focc.get(1).map(Cow::Borrowed),
                "beta",
                1.0,
            )?;
            Ok(StdaSpinState::Open { alpha, beta, nuhf })
        }
        nspin => Err(Error::InvalidInput(format!(
            "STDA-g-xTB supports one restricted or two unrestricted spin channels, got {nspin}"
        ))),
    }
}

fn import_orbitals<'a>(
    nao: usize,
    coeff: Option<&'a Array2<Real>>,
    energies: Option<&'a Array1<Real>>,
    occupation: Option<Cow<'a, Array1<Real>>>,
    label: &str,
    max_occupation: Real,
) -> Result<StdaOrbitals<'a>> {
    let coeff = coeff.ok_or_else(|| {
        Error::InvalidInput(format!(
            "STDA-g-xTB {label} channel is missing MO coefficients"
        ))
    })?;
    let energies = energies.ok_or_else(|| {
        Error::InvalidInput(format!("STDA-g-xTB {label} channel is missing MO energies"))
    })?;
    let occupation = occupation.ok_or_else(|| {
        Error::InvalidInput(format!("STDA-g-xTB {label} channel is missing occupations"))
    })?;
    if coeff.dim() != (nao, nao) || energies.len() != nao || occupation.len() != nao {
        return Err(Error::InvalidInput(format!(
            "STDA-g-xTB {label} orbital dimensions are coeff={:?}, energies={}, occupations={}, expected {nao}×{nao}/{nao}/{nao}",
            coeff.dim(),
            energies.len(),
            occupation.len()
        )));
    }
    if coeff.iter().any(|value| !value.is_finite())
        || energies.iter().any(|value| !value.is_finite())
        || occupation.iter().any(|value| {
            !value.is_finite() || *value < -1.0e-10 || *value > max_occupation + 1.0e-10
        })
    {
        return Err(Error::InvalidInput(format!(
            "STDA-g-xTB {label} orbital boundary contains non-finite or invalid values"
        )));
    }
    Ok(StdaOrbitals {
        coeff: Cow::Borrowed(coeff),
        energies_ha: Cow::Borrowed(energies),
        occ: occupation,
    })
}

#[cfg(test)]
mod tests {
    use mctc::io::{Element, Structure};
    use ndarray::{Array1, Array2};
    use tb::electronic::ElectronicState;
    use tb::xtb::ConvergenceReport;
    use tb::xtb::Gxtb;

    use super::{ground_state_from_converged_gxtb_state, ground_state_from_gxtb};
    use crate::input::StdaSpinState;

    fn hydrogen_pair(num_unpaired: usize) -> Structure {
        let mut structure = Structure::new(
            vec![Element::H, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [1.4, 0.0, 0.0].into()],
        )
        .unwrap();
        structure.num_unpaired = num_unpaired;
        structure
    }

    fn convergence(converged: bool) -> ConvergenceReport {
        ConvergenceReport {
            converged,
            iterations: 1,
            trah_steps: 0,
            trah_accepted_steps: 0,
        }
    }

    #[test]
    fn imports_restricted_and_unrestricted_channels_without_copies() {
        // imports closed shell raw alpha beta occupations as one logical channel
        {
            let structure = hydrogen_pair(0);
            let calculation = Gxtb::default().prepare(structure.clone()).unwrap();
            let nao = calculation.basis().nao;
            let mut state = ElectronicState::new(calculation.basis(), &structure).unwrap();
            state.nspin = 1;
            state.nuhf = 0.0;
            state.coeff = vec![Array2::eye(nao)];
            state.emo = vec![Array1::linspace(-0.5, 0.5, nao)];
            state.focc = vec![Array1::zeros(nao), Array1::zeros(nao)];
            state.focc[0][0] = 1.0;
            state.focc[1][0] = 1.0;

            let imported =
                ground_state_from_converged_gxtb_state(&structure, calculation.basis(), &state)
                    .unwrap();
            let StdaSpinState::Closed(orbitals) = imported.orbitals else {
                panic!("expected a closed-shell import");
            };
            assert_eq!(orbitals.coeff.as_ptr(), state.coeff[0].as_ptr());
            assert_eq!(orbitals.energies_ha.as_ptr(), state.emo[0].as_ptr());
            assert_eq!(orbitals.occ[0], 2.0);
            assert_eq!(orbitals.occ.sum(), 2.0);
            assert_eq!(imported.basis.nao(), nao);
        }
        // imports unrestricted channels without averaging coefficients or energies
        {
            let structure = hydrogen_pair(2);
            let calculation = Gxtb::default().prepare(structure.clone()).unwrap();
            let nao = calculation.basis().nao;
            let mut state = ElectronicState::new(calculation.basis(), &structure).unwrap();
            state.nspin = 2;
            state.nuhf = 2.0;
            state.coeff = vec![Array2::eye(nao), Array2::from_elem((nao, nao), 0.25)];
            state.emo = vec![
                Array1::linspace(-0.6, 0.4, nao),
                Array1::linspace(-0.3, 0.7, nao),
            ];
            state.focc = vec![Array1::zeros(nao), Array1::zeros(nao)];
            state.focc[0][0] = 1.0;

            let imported =
                ground_state_from_converged_gxtb_state(&structure, calculation.basis(), &state)
                    .unwrap();
            let StdaSpinState::Open { alpha, beta, nuhf } = imported.orbitals else {
                panic!("expected an unrestricted import");
            };
            assert_eq!(nuhf, 2);
            for (channel, index) in [(&alpha, 0), (&beta, 1)] {
                assert_eq!(channel.coeff.as_ptr(), state.coeff[index].as_ptr());
                assert_eq!(channel.energies_ha.as_ptr(), state.emo[index].as_ptr());
                assert_eq!(channel.occ.as_ptr(), state.focc[index].as_ptr());
            }
            assert_eq!(alpha.coeff[[0, 0]], 1.0);
            assert_eq!(beta.coeff[[0, 0]], 0.25);
            assert_eq!(alpha.energies_ha[0], -0.6);
            assert_eq!(beta.energies_ha[0], -0.3);
            assert_eq!(alpha.occ.sum(), 1.0);
            assert_eq!(beta.occ.sum(), 0.0);
        }
    }

    #[test]
    fn rejects_unconverged_restricted_open_shell_and_malformed_states() {
        // rejects an unconverged gxtb boundary
        {
            let structure = hydrogen_pair(0);
            let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
            let state = ElectronicState::new(calculation.basis(), &structure).unwrap();
            calculation.replace_state(state).unwrap();

            let error = ground_state_from_gxtb(&calculation, convergence(false)).unwrap_err();
            assert!(error.to_string().contains("converged"));
        }
        // rejects restricted open shell and malformed orbital dimensions
        {
            let mut structure = hydrogen_pair(1);
            let calculation = Gxtb::default().prepare(structure.clone()).unwrap();
            let mut state = ElectronicState::new(calculation.basis(), &structure).unwrap();
            state.nspin = 1;
            state.nuhf = 1.0;
            let error =
                ground_state_from_converged_gxtb_state(&structure, calculation.basis(), &state)
                    .unwrap_err();
            assert!(error.to_string().contains("two-channel unrestricted"));

            structure.num_unpaired = 0;
            let calculation = Gxtb::default().prepare(structure.clone()).unwrap();
            let nao = calculation.basis().nao;
            let mut state = ElectronicState::new(calculation.basis(), &structure).unwrap();
            state.coeff[0] = Array2::zeros((nao - 1, nao));
            let error =
                ground_state_from_converged_gxtb_state(&structure, calculation.basis(), &state)
                    .unwrap_err();
            assert!(error.to_string().contains("orbital dimensions"));
        }
        // rejects non finite orbital values
        {
            let structure = hydrogen_pair(0);
            let calculation = Gxtb::default().prepare(structure.clone()).unwrap();
            let mut state = ElectronicState::new(calculation.basis(), &structure).unwrap();
            state.emo[0][0] = f64::NAN;

            let error =
                ground_state_from_converged_gxtb_state(&structure, calculation.basis(), &state)
                    .unwrap_err();
            assert!(error.to_string().contains("non-finite"));
        }
    }
}
