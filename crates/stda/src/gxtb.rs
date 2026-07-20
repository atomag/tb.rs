use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use tb::calculator::SinglePointResult;
use tb::error::{Error, Result};
use tb::integral::{compute_overlap, dipole::compute_dipole};
use tb::properties::ExcitationMethod;
use tb::wavefunction::Wavefunction;
use tb::xtb::calculator::XtbCalculator;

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
    structure: &Structure,
    calculator: &XtbCalculator,
    result: &SinglePointResult,
    method: ExcitationMethod,
) -> Result<StdaGroundState> {
    if !matches!(
        method,
        ExcitationMethod::StdaGxtb | ExcitationMethod::XsTdaGxtb | ExcitationMethod::GxtbTda
    ) {
        return Err(Error::InvalidInput(format!(
            "g-xTB response import cannot own method {method:?}"
        )));
    }
    if calculator.method != "g-xTB" || !calculator.h0.is_gxtb() {
        return Err(Error::UnsupportedProperty(format!(
            "STDA-g-xTB requires an exact g-xTB calculator boundary, got {}",
            calculator.method
        )));
    }
    if !result.converged {
        return Err(Error::Convergence(
            "STDA-g-xTB requires a converged g-xTB single point".to_string(),
        ));
    }
    validate_structure_basis_boundary(structure, calculator)?;

    let basis = StdaBasis::from_basis_set(&calculator.basis)?;
    let orbitals = orbitals_from_wavefunction(structure, basis.nao(), &result.wfn)?;
    let lattice = stda_lattice(structure)?;
    let overlap = compute_overlap(&basis, structure, lattice)
        .map_err(|err| Error::Integral(err.to_string()))?;
    let mut dipole = compute_dipole(&basis, structure, lattice)
        .map_err(|err| Error::Integral(err.to_string()))?;
    convert_to_electric_dipole(&mut dipole, &overlap, &basis, structure);

    Ok(StdaGroundState {
        method,
        basis,
        orbitals,
        dipole,
    })
}

fn validate_structure_basis_boundary(
    structure: &Structure,
    calculator: &XtbCalculator,
) -> Result<()> {
    if structure.natoms != structure.elements.len()
        || calculator.basis.atomic_numbers.len() != structure.natoms
    {
        return Err(Error::InvalidInput(
            "STDA-g-xTB structure and calculator basis atom counts differ".to_string(),
        ));
    }
    for (atom, (&expected_z, element)) in calculator
        .basis
        .atomic_numbers
        .iter()
        .zip(structure.elements.iter())
        .enumerate()
    {
        let actual_z = element.atomic_number() as usize;
        if expected_z != actual_z {
            return Err(Error::InvalidInput(format!(
                "STDA-g-xTB calculator basis atom {atom} has Z={expected_z}, structure has Z={actual_z}"
            )));
        }
    }
    Ok(())
}

fn orbitals_from_wavefunction(
    structure: &Structure,
    nao: usize,
    wfn: &Wavefunction,
) -> Result<StdaSpinState> {
    let rounded_nuhf = wfn.nuhf.round();
    if !wfn.nuhf.is_finite() || (wfn.nuhf - rounded_nuhf).abs() > 1.0e-8 || rounded_nuhf < 0.0 {
        return Err(Error::InvalidInput(format!(
            "STDA-g-xTB requires an integral non-negative UHF count, got {}",
            wfn.nuhf
        )));
    }
    let nuhf = rounded_nuhf as usize;
    if nuhf != structure.num_unpaired {
        return Err(Error::InvalidInput(format!(
            "STDA-g-xTB wavefunction has {nuhf} unpaired electrons but the structure requests {}",
            structure.num_unpaired
        )));
    }

    match wfn.nspin {
        1 => {
            if nuhf != 0 {
                return Err(Error::InvalidInput(
                    "STDA-g-xTB open-shell input requires a two-channel unrestricted wavefunction"
                        .to_string(),
                ));
            }
            let occ = wfn.logical_occupation(0).ok_or_else(|| {
                Error::InvalidInput(
                    "STDA-g-xTB restricted wavefunction is missing occupations".to_string(),
                )
            })?;
            Ok(StdaSpinState::Closed(import_orbitals(
                nao,
                wfn.coeff.first(),
                wfn.emo.first(),
                Some(&occ),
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
                wfn.coeff.first(),
                wfn.emo.first(),
                wfn.focc.first(),
                "alpha",
                1.0,
            )?;
            let beta = import_orbitals(
                nao,
                wfn.coeff.get(1),
                wfn.emo.get(1),
                wfn.focc.get(1),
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
    occ: Option<&Array1<Real>>,
    label: &str,
    max_occ: Real,
) -> Result<StdaOrbitals> {
    let coeff = coeff.ok_or_else(|| {
        Error::InvalidInput(format!(
            "STDA-g-xTB {label} channel is missing MO coefficients"
        ))
    })?;
    let energies = energies.ok_or_else(|| {
        Error::InvalidInput(format!("STDA-g-xTB {label} channel is missing MO energies"))
    })?;
    let occ = occ.ok_or_else(|| {
        Error::InvalidInput(format!("STDA-g-xTB {label} channel is missing occupations"))
    })?;
    if coeff.dim() != (nao, nao) || energies.len() != nao || occ.len() != nao {
        return Err(Error::InvalidInput(format!(
            "STDA-g-xTB {label} orbital dimensions are coeff={:?}, energies={}, occupations={}, expected {nao}×{nao}/{nao}/{nao}",
            coeff.dim(),
            energies.len(),
            occ.len()
        )));
    }
    if coeff.iter().any(|value| !value.is_finite())
        || energies.iter().any(|value| !value.is_finite())
        || occ
            .iter()
            .any(|value| !value.is_finite() || *value < -1.0e-10 || *value > max_occ + 1.0e-10)
    {
        return Err(Error::InvalidInput(format!(
            "STDA-g-xTB {label} orbital boundary contains non-finite or invalid values"
        )));
    }
    Ok(StdaOrbitals {
        coeff: coeff.clone(),
        energies_ha: energies.clone(),
        occ: occ.clone(),
    })
}

#[cfg(test)]
mod tests {
    use mctc::io::{Element, Structure};
    use ndarray::{Array1, Array2};
    use tb::calculator::SinglePointResult;
    use tb::properties::ExcitationMethod;
    use tb::results::Results;
    use tb::wavefunction::Wavefunction;
    use tb::xtb::calculator::XtbCalculator;

    use super::ground_state_from_gxtb;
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

    fn result_with_wavefunction(wfn: Wavefunction, converged: bool) -> SinglePointResult {
        SinglePointResult {
            energy: -1.0,
            classical_energy: 0.0,
            scf_energy: -1.0,
            wfn,
            results: Results::new(2),
            converged,
            iterations: 1,
        }
    }

    #[test]
    fn imports_closed_shell_raw_alpha_beta_occupations_as_one_logical_channel() {
        let structure = hydrogen_pair(0);
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let nao = calculator.basis.nao;
        let mut wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
        wfn.nspin = 1;
        wfn.nuhf = 0.0;
        wfn.coeff = vec![Array2::eye(nao)];
        wfn.emo = vec![Array1::linspace(-0.5, 0.5, nao)];
        wfn.focc = vec![Array1::zeros(nao), Array1::zeros(nao)];
        wfn.focc[0][0] = 1.0;
        wfn.focc[1][0] = 1.0;
        let result = result_with_wavefunction(wfn, true);

        let imported =
            ground_state_from_gxtb(&structure, &calculator, &result, ExcitationMethod::StdaGxtb)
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
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let nao = calculator.basis.nao;
        let mut wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
        wfn.nspin = 2;
        wfn.nuhf = 2.0;
        wfn.coeff = vec![Array2::eye(nao), Array2::from_elem((nao, nao), 0.25)];
        wfn.emo = vec![
            Array1::linspace(-0.6, 0.4, nao),
            Array1::linspace(-0.3, 0.7, nao),
        ];
        wfn.focc = vec![Array1::zeros(nao), Array1::zeros(nao)];
        wfn.focc[0][0] = 1.0;
        let result = result_with_wavefunction(wfn, true);

        let imported =
            ground_state_from_gxtb(&structure, &calculator, &result, ExcitationMethod::StdaGxtb)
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
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
        let result = result_with_wavefunction(wfn, false);

        let error =
            ground_state_from_gxtb(&structure, &calculator, &result, ExcitationMethod::StdaGxtb)
                .unwrap_err();
        assert!(error.to_string().contains("converged"));
    }

    #[test]
    fn rejects_a_non_gxtb_calculator_boundary() {
        let structure = hydrogen_pair(0);
        let calculator = XtbCalculator::new_gfn2(&structure).unwrap();
        let wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
        let result = result_with_wavefunction(wfn, true);

        let error =
            ground_state_from_gxtb(&structure, &calculator, &result, ExcitationMethod::StdaGxtb)
                .unwrap_err();
        assert!(error.to_string().contains("exact g-xTB"));
    }

    #[test]
    fn rejects_restricted_open_shell_and_malformed_orbital_dimensions() {
        let mut structure = hydrogen_pair(1);
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
        wfn.nspin = 1;
        wfn.nuhf = 1.0;
        let result = result_with_wavefunction(wfn, true);
        let error =
            ground_state_from_gxtb(&structure, &calculator, &result, ExcitationMethod::StdaGxtb)
                .unwrap_err();
        assert!(error.to_string().contains("two-channel unrestricted"));

        structure.num_unpaired = 0;
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let nao = calculator.basis.nao;
        let mut wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
        wfn.coeff[0] = Array2::zeros((nao - 1, nao));
        let result = result_with_wavefunction(wfn, true);
        let error =
            ground_state_from_gxtb(&structure, &calculator, &result, ExcitationMethod::StdaGxtb)
                .unwrap_err();
        assert!(error.to_string().contains("orbital dimensions"));
    }

    #[test]
    fn rejects_non_finite_orbital_values() {
        let structure = hydrogen_pair(0);
        let calculator = XtbCalculator::gxtb(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calculator.basis, &structure).unwrap();
        wfn.emo[0][0] = f64::NAN;
        let result = result_with_wavefunction(wfn, true);

        let error =
            ground_state_from_gxtb(&structure, &calculator, &result, ExcitationMethod::StdaGxtb)
                .unwrap_err();
        assert!(error.to_string().contains("non-finite"));
    }
}
