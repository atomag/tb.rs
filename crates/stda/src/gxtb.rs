use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use tb::basis::BasisSet;
use tb::xtb::ConvergenceReport;
use tb::electronic::ElectronicState;
use tb::error::{Error, Result};
use tb::integral::{compute_overlap, dipole::compute_dipole};
use tb::properties::ExcitationMethod;
use tb::xtb::GxtbCalculation;

use crate::basis::StdaBasis;
use crate::ground::{
    convert_to_electric_dipole, stda_lattice, StdaGroundState, StdaOrbitals, StdaSpinState,
};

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
) -> Result<StdaGroundState> {
    if !convergence.converged {
        return Err(Error::Convergence(
            "STDA-g-xTB requires a converged g-xTB single point".to_string(),
        ));
    }
    let state = calculation.state().ok_or_else(|| {
        Error::InvalidInput(
            "STDA-g-xTB requires an accepted electronic state in the g-xTB session".to_string(),
        )
    })?;
    ground_state_from_converged_gxtb_state(calculation.structure(), calculation.basis(), state)
}

/// Import a caller-verified converged g-xTB state without cloning or
/// reconstructing its orbitals, energies, occupations, or density.
pub(crate) fn ground_state_from_converged_gxtb_state(
    structure: &Structure,
    basis: &BasisSet,
    state: &ElectronicState,
) -> Result<StdaGroundState> {
    validate_structure_basis_boundary(structure, basis)?;

    let stda_basis = StdaBasis::from_basis_set(basis)?;
    let orbitals = orbitals_from_state(structure, stda_basis.nao(), state)?;
    let lattice = stda_lattice(structure)?;
    let overlap = compute_overlap(&stda_basis, structure, lattice)
        .map_err(|error| Error::Integral(error.to_string()))?;
    let mut dipole = compute_dipole(&stda_basis, structure, lattice)
        .map_err(|error| Error::Integral(error.to_string()))?;
    convert_to_electric_dipole(&mut dipole, &overlap, &stda_basis, structure);

    Ok(StdaGroundState {
        method: ExcitationMethod::StdaGxtb,
        basis: stda_basis,
        orbitals,
        dipole,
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

fn orbitals_from_state(
    structure: &Structure,
    nao: usize,
    state: &ElectronicState,
) -> Result<StdaSpinState> {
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
                Some(&occupation),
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
                state.focc.first(),
                "alpha",
                1.0,
            )?;
            let beta = import_orbitals(
                nao,
                state.coeff.get(1),
                state.emo.get(1),
                state.focc.get(1),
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

fn import_orbitals(
    nao: usize,
    coeff: Option<&Array2<Real>>,
    energies: Option<&Array1<Real>>,
    occupation: Option<&Array1<Real>>,
    label: &str,
    max_occupation: Real,
) -> Result<StdaOrbitals> {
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
        coeff: coeff.clone(),
        energies_ha: energies.clone(),
        occ: occupation.clone(),
    })
}

#[cfg(test)]
mod tests {
    use mctc::io::{Element, Structure};
    use ndarray::{Array1, Array2};
    use tb::xtb::ConvergenceReport;
    use tb::electronic::ElectronicState;
    use tb::xtb::Gxtb;

    use super::{ground_state_from_converged_gxtb_state, ground_state_from_gxtb};
    use crate::ground::StdaSpinState;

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
    fn imports_closed_shell_raw_alpha_beta_occupations_as_one_logical_channel() {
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
        assert_eq!(orbitals.occ[0], 2.0);
        assert_eq!(orbitals.occ.sum(), 2.0);
        assert_eq!(imported.basis.nao(), nao);
    }

    #[test]
    fn imports_unrestricted_channels_without_averaging_coefficients_or_energies() {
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
        assert_eq!(alpha.coeff[[0, 0]], 1.0);
        assert_eq!(beta.coeff[[0, 0]], 0.25);
        assert_eq!(alpha.energies_ha[0], -0.6);
        assert_eq!(beta.energies_ha[0], -0.3);
        assert_eq!(alpha.occ.sum(), 1.0);
        assert_eq!(beta.occ.sum(), 0.0);
    }

    #[test]
    fn rejects_an_unconverged_gxtb_boundary() {
        let structure = hydrogen_pair(0);
        let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
        let state = ElectronicState::new(calculation.basis(), &structure).unwrap();
        calculation.replace_state(state).unwrap();

        let error = ground_state_from_gxtb(&calculation, convergence(false)).unwrap_err();
        assert!(error.to_string().contains("converged"));
    }

    #[test]
    fn rejects_restricted_open_shell_and_malformed_orbital_dimensions() {
        let mut structure = hydrogen_pair(1);
        let calculation = Gxtb::default().prepare(structure.clone()).unwrap();
        let mut state = ElectronicState::new(calculation.basis(), &structure).unwrap();
        state.nspin = 1;
        state.nuhf = 1.0;
        let error = ground_state_from_converged_gxtb_state(&structure, calculation.basis(), &state)
            .unwrap_err();
        assert!(error.to_string().contains("two-channel unrestricted"));

        structure.num_unpaired = 0;
        let calculation = Gxtb::default().prepare(structure.clone()).unwrap();
        let nao = calculation.basis().nao;
        let mut state = ElectronicState::new(calculation.basis(), &structure).unwrap();
        state.coeff[0] = Array2::zeros((nao - 1, nao));
        let error = ground_state_from_converged_gxtb_state(&structure, calculation.basis(), &state)
            .unwrap_err();
        assert!(error.to_string().contains("orbital dimensions"));
    }

    #[test]
    fn rejects_non_finite_orbital_values() {
        let structure = hydrogen_pair(0);
        let calculation = Gxtb::default().prepare(structure.clone()).unwrap();
        let mut state = ElectronicState::new(calculation.basis(), &structure).unwrap();
        state.emo[0][0] = f64::NAN;

        let error = ground_state_from_converged_gxtb_state(&structure, calculation.basis(), &state)
            .unwrap_err();
        assert!(error.to_string().contains("non-finite"));
    }
}
