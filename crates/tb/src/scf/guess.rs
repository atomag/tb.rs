use crate::basis::BasisSet;
use crate::ceh::calculator::CehCalculator;
use crate::ceh::singlepoint::ceh_singlepoint_with_solver;
use crate::electronic::{
    eeq_guess_shell_charges, load_wavefunction, sad_guess_atomic_charges, shell_partition,
    ElectronicState,
};
use crate::error::{Error, Result};
use crate::scf::fock::build_fock_matrix_into;
use crate::scf::problem::ScfProblem;
use crate::scf::solver::{GeneralizedEigenSolver, ScfEigensolver};
use crate::scf::spin::{apply_spin_occupation_to_wavefunction, SpinOccupation};
use crate::xtb::h0::{CoreHamiltonian, CoreMethod};
use mctc::env::Real;
use mctc::io::Structure;

pub(crate) fn initial_guess_sad(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<ElectronicState> {
    let mut wfn = ElectronicState::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let qat = sad_guess_atomic_charges(structure.natoms, structure.total_charge);
    let qsh = shell_partition(&wfn.n0at, &wfn.n0sh, &basis.ish_at, &basis.nsh_at, &qat);
    wfn.qat[0] = qat;
    wfn.qsh[0] = qsh;

    Ok(wfn)
}

pub(crate) fn initial_guess_zero(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<ElectronicState> {
    let mut wfn = ElectronicState::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);
    Ok(wfn)
}

pub(crate) fn initial_guess_gxtb_eeqbc_seed(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
    eeqbc_charges: &[Real],
) -> Result<ElectronicState> {
    if eeqbc_charges.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB EEQBC seed expected {} atomic charges, got {}",
            structure.natoms,
            eeqbc_charges.len()
        )));
    }

    let mut wfn = ElectronicState::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let qat: ndarray::Array1<Real> = eeqbc_charges.to_vec().into();
    let qsh = shell_partition(&wfn.n0at, &wfn.n0sh, &basis.ish_at, &basis.nsh_at, &qat);
    wfn.qat[0] = qat;
    wfn.qsh[0] = qsh;

    // The closed g-xTB binary seeds open-shell calculations with zero
    // magnetization; spin enters through Aufbau alpha/beta occupations.
    for ispin in 1..wfn.nspin {
        wfn.qat[ispin].fill(0.0);
        wfn.qsh[ispin].fill(0.0);
    }

    Ok(wfn)
}

/// Validate atom-resolved initial spin populations and report whether they
/// require unrestricted channels.
///
/// The g-xTB SI defines the internal population magnetization as
/// `q_alpha - q_beta` (Eq. 119b). Atom inputs use the conventional physical
/// spin-population sign, `n_alpha - n_beta`; conversion happens in
/// [`apply_atom_resolved_initial_magnetic_moments`]. The global sum must agree
/// with the requested alpha/beta electron split. Inputs are never rescaled.
pub(crate) fn validate_atom_resolved_initial_magnetic_moments(
    structure: &Structure,
    nuhf: usize,
    moments: &[Real],
) -> Result<bool> {
    if moments.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "atom-resolved initial magnetic moments expected {} values, got {}",
            structure.natoms,
            moments.len()
        )));
    }
    if let Some((atom, value)) = moments
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "atom-resolved initial magnetic moment for atom {} must be finite, got {}",
            atom + 1,
            value
        )));
    }

    let sum = moments.iter().sum::<Real>();
    if (sum - nuhf as Real).abs() > 1.0e-8 {
        return Err(Error::InvalidInput(format!(
            "atom-resolved initial magnetic moment sum {sum:.12} does not match requested Nalpha-Nbeta {nuhf}"
        )));
    }

    Ok(moments.iter().any(|moment| moment.abs() > 1.0e-14))
}

/// Install an atom-resolved physical spin-population seed in tblite's
/// charge/magnetization channels.
///
/// Source boundary: `ref/tblite/src/tblite/wavefunction/guess.f90` applies
/// `q_lA = (n0_lA / n0_A) q_A` to every population channel. Mulliken partial
/// charges carry the opposite sign from electron populations, hence
/// `q_A^mag = -m_A` for conventional atom moments.
pub(crate) fn apply_atom_resolved_initial_magnetic_moments(
    wfn: &mut ElectronicState,
    basis: &BasisSet,
    structure: &Structure,
    nuhf: usize,
    moments: &[Real],
) -> Result<()> {
    let requires_unrestricted =
        validate_atom_resolved_initial_magnetic_moments(structure, nuhf, moments)?;
    if requires_unrestricted && (wfn.nspin < 2 || wfn.qat.len() < 2 || wfn.qsh.len() < 2) {
        return Err(Error::InvalidInput(
            "nonzero atom-resolved initial magnetic moments require unrestricted spin channels"
                .to_string(),
        ));
    }
    if wfn.qat.len() < 2 || wfn.qsh.len() < 2 {
        return Ok(());
    }

    let internal_atomic = ndarray::Array1::from_iter(moments.iter().map(|moment| -*moment));
    let internal_shell = shell_partition(
        &wfn.n0at,
        &wfn.n0sh,
        &basis.ish_at,
        &basis.nsh_at,
        &internal_atomic,
    );
    wfn.qat[1] = internal_atomic;
    wfn.qsh[1] = internal_shell;
    Ok(())
}

pub(crate) fn initial_guess_eeq(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    geometry: ScfProblem<'_>,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<ElectronicState> {
    let mut wfn = ElectronicState::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let (qat, qsh) = eeq_guess_shell_charges(
        structure,
        &wfn.n0at,
        &wfn.n0sh,
        &basis.ish_at,
        &basis.nsh_at,
    )?;
    wfn.qat[0] = qat;
    wfn.qsh[0] = qsh;

    let overlap = &geometry.integrals.overlap;
    let mut fock = std::mem::take(&mut wfn.coeff[0]);
    build_fock_matrix_into(
        &mut fock,
        hamiltonian,
        &geometry.h0_matrix,
        &wfn,
        overlap,
        structure,
        basis,
        &geometry.integrals,
    )?;
    let mut solver = GeneralizedEigenSolver::new(overlap.nrows())?;
    solver.prepare_overlap(overlap)?;
    solver.solve_values_into_prepared_in_place(&mut fock, overlap, &mut wfn.emo[0])?;
    wfn.coeff[0] = fock;
    if wfn.nspin > 1 {
        let (coeff0, coeff_rest) = wfn.coeff.split_at_mut(1);
        let (emo0, emo_rest) = wfn.emo.split_at_mut(1);
        for coeff in coeff_rest.iter_mut() {
            coeff.assign(&coeff0[0]);
        }
        for emo in emo_rest.iter_mut() {
            emo.assign(&emo0[0]);
        }
    }
    wfn.update_density();
    Ok(wfn)
}

pub(crate) fn initial_guess_ceh(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
    eigensolver: ScfEigensolver,
) -> Result<ElectronicState> {
    let mut wfn = ElectronicState::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let ceh_calculator = CehCalculator::new(structure)?;
    let ceh_result = ceh_singlepoint_with_solver(&ceh_calculator, structure, 1.0, eigensolver)?;
    if ceh_result.charges.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "CEH guess produced {} atomic charges for {} atoms",
            ceh_result.charges.len(),
            structure.natoms
        )));
    }

    let qsh = shell_partition(
        &wfn.n0at,
        &wfn.n0sh,
        &basis.ish_at,
        &basis.nsh_at,
        &ceh_result.charges,
    );
    wfn.qat[0] = ceh_result.charges;
    wfn.qsh[0] = qsh;

    Ok(wfn)
}

pub(crate) fn initialize_reference_occupations(
    wfn: &mut ElectronicState,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) {
    assert_eq!(
        structure.natoms,
        basis.nsh_at.len(),
        "reference occupations need shell counts for every atom"
    );
    assert_eq!(
        structure.natoms,
        basis.ish_at.len(),
        "reference occupations need shell offsets for every atom"
    );
    assert_eq!(
        wfn.n0at.len(),
        structure.natoms,
        "reference occupations need one atomic slot per atom"
    );
    assert_eq!(
        wfn.n0sh.len(),
        basis.nsh,
        "reference occupations need one shell slot per basis shell"
    );
    for value in &mut wfn.n0at {
        *value = 0.0;
    }
    for value in &mut wfn.n0sh {
        *value = 0.0;
    }

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no reference occupations for atomic number {}",
                    element.atomic_number()
                )
            });

        let is = basis.ish_at[iat];
        let nsh_local = basis.nsh_at[iat];
        assert!(
            type_i < hamiltonian.refocc.ncols()
                && nsh_local <= hamiltonian.mshell
                && nsh_local <= hamiltonian.refocc.nrows()
                && is + nsh_local <= wfn.n0sh.len(),
            "reference-occupation tables do not cover atom {iat}"
        );

        let mut atom_ref = 0.0;
        for local_ish in 0..nsh_local {
            let ref_occ = hamiltonian.refocc[[local_ish, type_i]];
            wfn.n0sh[is + local_ish] = ref_occ;
            atom_ref += ref_occ;
        }
        wfn.n0at[iat] = atom_ref;
    }
}

pub(crate) fn reference_electron_occupation(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) -> f64 {
    assert_eq!(
        structure.natoms,
        basis.nsh_at.len(),
        "reference electron count needs shell counts for every atom"
    );
    let mut nocc = -structure.total_charge;
    let exact_valence = hamiltonian.method_kind() == CoreMethod::Gxtb;

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no reference occupations for atomic number {}",
                    element.atomic_number()
                )
            });
        let nsh_local = basis.nsh_at[iat];
        assert!(
            type_i < hamiltonian.refocc.ncols()
                && nsh_local <= hamiltonian.mshell
                && nsh_local <= hamiltonian.refocc.nrows(),
            "reference-occupation tables do not cover atom {iat}"
        );

        if exact_valence {
            // Fractional reference shell populations sum to an exact neutral
            // valence count. The released table truncates each atom's sum by
            // about 5e-11 electron. Large supercells must conserve particles.
            let mut atom_ref = 0.0;
            for local_ish in 0..nsh_local {
                atom_ref += hamiltonian.refocc[[local_ish, type_i]];
            }
            let nominal = atom_ref.round();
            assert!(
                atom_ref.is_finite() && (atom_ref - nominal).abs() <= 1e-9,
                "g-xTB reference shell populations violate neutral valence for {element:?}"
            );
            nocc += nominal;
        } else {
            // Retain the existing GFN2 summation order.
            for local_ish in 0..nsh_local {
                nocc += hamiltonian.refocc[[local_ish, type_i]];
            }
        }
    }

    nocc.max(0.0)
}

pub(crate) fn validate_reference_occupations(
    wfn: &ElectronicState,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<()> {
    if wfn.n0at.len() != structure.natoms
        || wfn.n0sh.len() != basis.nsh()
        || basis.ish_at.len() != structure.natoms
        || basis.nsh_at.len() != structure.natoms
    {
        return Err(Error::InvalidInput(
            "restart reference occupation dimensions do not match the model".into(),
        ));
    }
    let matches = |a: f64, b: f64| {
        a.is_finite() && b.is_finite() && (a - b).abs() <= 1.0e-12 * a.abs().max(b.abs()).max(1.0)
    };
    for atom in 0..structure.natoms {
        let kind = hamiltonian
            .element_map
            .iter()
            .position(|element| *element == structure.elements[atom])
            .ok_or_else(|| {
                Error::InvalidInput("prepared model has no element reference occupations".into())
            })?;
        let offset = basis.ish_at[atom];
        let mut atomic = 0.0;
        for local in 0..basis.nsh_at[atom] {
            let expected = *hamiltonian
                .refocc
                .get((local, kind))
                .ok_or_else(|| Error::InvalidInput("prepared reference shell is missing".into()))?;
            let actual = *wfn
                .n0sh
                .get(offset + local)
                .ok_or_else(|| Error::InvalidInput("restart reference shell is missing".into()))?;
            if !matches(actual, expected) {
                return Err(Error::InvalidInput(
                    "restart shell reference occupations do not match the model".into(),
                ));
            }
            atomic += expected;
        }
        if !matches(wfn.n0at[atom], atomic) {
            return Err(Error::InvalidInput(
                "restart atomic reference occupations do not match the model".into(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn reference_electron_count(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) -> usize {
    reference_electron_occupation(hamiltonian, basis, structure)
        .round()
        .max(0.0) as usize
}

pub(crate) fn initial_guess_restart(
    path: &str,
    _hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<ElectronicState> {
    let wfn = load_wavefunction(path, basis, structure)?;
    validate_wavefunction_restart_compatibility(&wfn, basis, structure, spin, target_electrons)?;
    Ok(wfn)
}

fn validate_wavefunction_restart_compatibility(
    wfn: &ElectronicState,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<()> {
    let nat = structure.natoms;
    let nsh = basis.nsh();
    let nao = basis.nao();
    let logical_nspin = wfn.density.len();
    let raw_spin_channels = logical_nspin.max(2);

    if logical_nspin == 0 {
        return Err(Error::InvalidInput(
            "Restart file is missing logical spin channels: density=0".to_string(),
        ));
    }

    if logical_nspin != spin.nspin {
        return Err(Error::InvalidInput(format!(
            "Restart spin mismatch: restart has {} logical channels, requested spin setup has {}",
            logical_nspin, spin.nspin
        )));
    }

    if wfn.nel.len() != 2 {
        return Err(Error::InvalidInput(format!(
            "Restart electron payload must contain raw alpha/beta counts, found {} channels",
            wfn.nel.len()
        )));
    }

    let restart_electrons = wfn.nel.iter().sum::<f64>();
    if (restart_electrons - target_electrons as f64).abs() > 1.0e-8 {
        return Err(Error::InvalidInput(format!(
            "Restart electron count mismatch: restart has {:.8}, system requires {}",
            restart_electrons, target_electrons
        )));
    }

    let restart_nuhf = wfn.nel[0] - wfn.nel[1];
    if (restart_nuhf - spin.nuhf as f64).abs() > 1.0e-8 {
        return Err(Error::InvalidInput(format!(
            "Restart spin polarization mismatch: restart has {:.8}, requested setup has {}",
            restart_nuhf, spin.nuhf
        )));
    }

    if wfn.n0at.len() != nat {
        return Err(Error::InvalidInput(format!(
            "Restart atom payload mismatch: n0at={} natoms={}",
            wfn.n0at.len(),
            nat
        )));
    }

    if wfn.n0sh.len() != nsh {
        return Err(Error::InvalidInput(format!(
            "Restart shell payload mismatch: n0sh={} nsh={}",
            wfn.n0sh.len(),
            nsh
        )));
    }

    if wfn.coeff.len() != logical_nspin
        || wfn.emo.len() != logical_nspin
        || wfn.qat.len() != logical_nspin
        || wfn.qsh.len() != logical_nspin
        || wfn.dpat.len() != logical_nspin
        || wfn.qpat.len() != logical_nspin
    {
        return Err(Error::InvalidInput(
            "Restart logical channel payloads are inconsistent".to_string(),
        ));
    }

    if wfn.focc.len() != raw_spin_channels {
        return Err(Error::InvalidInput(format!(
            "Restart raw occupation channel mismatch: focc={} expected {}",
            wfn.focc.len(),
            raw_spin_channels
        )));
    }

    for (spin, density) in wfn.density.iter().enumerate() {
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "Restart density channel {} has shape {:?}, expected {}x{}",
                spin,
                density.dim(),
                nao,
                nao
            )));
        }
    }

    for (spin, coeff) in wfn.coeff.iter().enumerate() {
        if coeff.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "Restart coefficient channel {} has shape {:?}, expected {}x{}",
                spin,
                coeff.dim(),
                nao,
                nao
            )));
        }
    }

    for (spin, emo) in wfn.emo.iter().enumerate() {
        if emo.len() != nao {
            return Err(Error::InvalidInput(format!(
                "Restart MO energy channel {} has length {}, expected {}",
                spin,
                emo.len(),
                nao
            )));
        }
    }

    for (spin, focc) in wfn.focc.iter().enumerate() {
        if focc.len() != nao {
            return Err(Error::InvalidInput(format!(
                "Restart occupation channel {} has length {}, expected {}",
                spin,
                focc.len(),
                nao
            )));
        }
    }

    for (spin, qat) in wfn.qat.iter().enumerate() {
        if qat.len() != nat {
            return Err(Error::InvalidInput(format!(
                "Restart atomic charge channel {} has length {}, expected {}",
                spin,
                qat.len(),
                nat
            )));
        }
    }

    for (spin, qsh) in wfn.qsh.iter().enumerate() {
        if qsh.len() != nsh {
            return Err(Error::InvalidInput(format!(
                "Restart shell charge channel {} has length {}, expected {}",
                spin,
                qsh.len(),
                nsh
            )));
        }
    }

    for (spin, dpat) in wfn.dpat.iter().enumerate() {
        if dpat.dim() != (3, nat) {
            return Err(Error::InvalidInput(format!(
                "Restart dipole channel {} has shape {:?}, expected 3x{}",
                spin,
                dpat.dim(),
                nat
            )));
        }
    }

    for (spin, qpat) in wfn.qpat.iter().enumerate() {
        if qpat.dim() != (6, nat) {
            return Err(Error::InvalidInput(format!(
                "Restart quadrupole channel {} has shape {:?}, expected 6x{}",
                spin,
                qpat.dim(),
                nat
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::basis::BasisSet;
    use crate::scf::geometry::build_scf_geometry_cache;
    use crate::scf::info::{PotentialInfo, Resolution};
    use crate::scf::mixed_state::pack_mixed_state;
    use crate::scf::spin::validate_spin_occupation_model;
    use crate::xtb::h0::CoreHamiltonian;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn all_gxtb_reference_shell_tables_obey_integer_valence() {
        use crate::xtb::gxtb_xtb_param_data::{H0_REFERENCE_OCC, NSHELL};
        for (z0, (shells, &count)) in H0_REFERENCE_OCC.iter().zip(&NSHELL).enumerate() {
            let total: f64 = shells[..count].iter().copied().sum();
            assert!(
                total.is_finite() && (total - total.round()).abs() < 1e-9,
                "Z={} reference occupancy sum={total:e}",
                z0 + 1
            );
        }
    }

    #[test]
    fn gxtb_reference_shell_roundoff_does_not_change_particle_number() {
        let elements = vec![
            Element::C,
            Element::C,
            Element::C,
            Element::C,
            Element::Lithium,
        ];
        let positions = (0..elements.len())
            .map(|index| Point3::new(index as f64 * 5.0, 0.0, 0.0))
            .collect();
        let mut structure = Structure::new(elements, positions).unwrap();
        let calc = crate::xtb::Gxtb::default()
            .prepare(structure.clone())
            .unwrap();
        let electrons = reference_electron_occupation(calc.h0(), calc.basis(), &structure);
        assert_eq!(electrons, 17.0);
        structure.total_charge = 0.25;
        let charged = crate::xtb::Gxtb::default()
            .prepare(structure.clone())
            .unwrap();
        let charged_electrons =
            reference_electron_occupation(charged.h0(), charged.basis(), &structure);
        assert_eq!(charged_electrons, 16.75);
    }

    #[test]
    fn gxtb_initial_seed_partitions_binary_water_eeqbc_charge_to_reference_shells() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let eeqbc_atom_seed = ndarray::arr1(&[
            -0.333_418_552_277_100_4,
            0.166_709_276_138_550_2,
            0.166_709_276_138_550_22,
        ]);

        let wfn = initial_guess_gxtb_eeqbc_seed(
            &h0,
            &basis,
            &structure,
            spin,
            target_electrons,
            eeqbc_atom_seed.as_slice().unwrap(),
        )
        .unwrap();

        let expected_qsh = shell_partition(
            &wfn.n0at,
            &wfn.n0sh,
            &basis.ish_at,
            &basis.nsh_at,
            &eeqbc_atom_seed,
        );
        let max_qat = wfn.qat[0]
            .iter()
            .zip(eeqbc_atom_seed.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let max_qsh = wfn.qsh[0]
            .iter()
            .zip(expected_qsh.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(max_qat < 1e-14, "atom seed mismatch: {max_qat:e}");
        assert!(max_qsh < 1e-14, "shell seed mismatch: {max_qsh:e}");
        assert!(wfn.density[0].iter().all(|x| x.abs() < 1e-14));
        assert!(wfn.dpat[0].iter().all(|x| x.abs() < 1e-14));
        assert!(wfn.qpat[0].iter().all(|x| x.abs() < 1e-14));
    }

    #[test]
    fn gxtb_initial_seed_open_shell_keeps_magnetization_zero_and_aufbau_unrestricted() {
        let mut structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        structure.total_charge = 1.0;
        structure.num_unpaired = 1;

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, true).unwrap();
        assert_eq!(spin.nspin, 2);
        assert_eq!(spin.nalpha, 4);
        assert_eq!(spin.nbeta, 3);

        let eeqbc_atom_seed =
            ndarray::arr1(&[0.125_882_389_897, 0.437_058_805_052, 0.437_058_805_052]);
        let wfn = initial_guess_gxtb_eeqbc_seed(
            &h0,
            &basis,
            &structure,
            spin,
            target_electrons,
            eeqbc_atom_seed.as_slice().unwrap(),
        )
        .unwrap();

        assert_eq!(wfn.nspin, 2);
        assert!((wfn.focc[0].sum() - 4.0).abs() < 1e-14);
        assert!((wfn.focc[1].sum() - 3.0).abs() < 1e-14);
        assert!(wfn.qat[1].iter().all(|x| x.abs() < 1e-14));
        assert!(wfn.qsh[1].iter().all(|x| x.abs() < 1e-14));
        assert!(wfn.density[0].iter().all(|x| x.abs() < 1e-14));
        assert!(wfn.density[1].iter().all(|x| x.abs() < 1e-14));
    }

    #[test]
    fn atom_initial_moments_use_partial_charge_sign_and_reference_shell_partition() {
        let mut structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        structure.total_charge = 1.0;
        structure.num_unpaired = 1;

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, true).unwrap();
        let mut wfn = initial_guess_gxtb_eeqbc_seed(
            &h0,
            &basis,
            &structure,
            spin,
            target_electrons,
            &[0.2, 0.4, 0.4],
        )
        .unwrap();
        let moments = [0.8, 0.1, 0.1];

        apply_atom_resolved_initial_magnetic_moments(
            &mut wfn, &basis, &structure, spin.nuhf, &moments,
        )
        .unwrap();

        let internal_atomic = ndarray::arr1(&[-0.8, -0.1, -0.1]);
        let expected_shell = shell_partition(
            &wfn.n0at,
            &wfn.n0sh,
            &basis.ish_at,
            &basis.nsh_at,
            &internal_atomic,
        );
        assert_eq!(wfn.qat[1], internal_atomic);
        assert_eq!(wfn.qsh[1], expected_shell);
        assert!((wfn.qsh[1].sum() + 1.0).abs() < 1.0e-14);
    }

    #[test]
    fn atom_initial_moments_reject_wrong_length() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();

        let error = validate_atom_resolved_initial_magnetic_moments(&structure, 0, &[0.0])
            .expect_err("atom moment length mismatch must fail");
        assert!(error.to_string().contains("expected 2"));
    }

    #[test]
    fn atom_initial_moments_reject_non_finite_value() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();

        let error =
            validate_atom_resolved_initial_magnetic_moments(&structure, 0, &[f64::NAN, 0.0])
                .expect_err("non-finite atom moment must fail");
        assert!(error.to_string().contains("finite"));
    }

    #[test]
    fn atom_initial_moments_reject_total_spin_mismatch_without_rescaling() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();

        let error = validate_atom_resolved_initial_magnetic_moments(&structure, 0, &[1.0, -0.5])
            .expect_err("moment sum inconsistent with global UHF must fail");
        assert!(error.to_string().contains("sum"));
        assert!(error.to_string().contains("0"));
    }

    #[test]
    fn zero_total_antiferromagnetic_moments_require_unrestricted_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();

        let requires_unrestricted =
            validate_atom_resolved_initial_magnetic_moments(&structure, 0, &[1.0, -1.0]).unwrap();
        assert!(requires_unrestricted);
    }

    #[test]
    fn gxtb_initial_seed_fe3o4_pbc_spin_is_shape_safe_and_unmagnetized() {
        let a = 15.8;
        let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
        let mut structure = Structure::new(
            vec![
                Element::Iron,
                Element::Iron,
                Element::Iron,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
            ],
            vec![
                Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
                Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
                Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
                Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
                Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
                Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
                Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
            ],
        )
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk);
        structure.total_charge = 1.0;
        structure.num_unpaired = 4;

        let atom_cgtos = structure
            .elements
            .iter()
            .map(|element| {
                if *element == Element::Iron {
                    vec![
                        Cgto {
                            angular: 0,
                            nprim: 1,
                            exponents: vec![1.6],
                            coefficients: vec![1.0],
                            gamma: 0.0,
                        },
                        Cgto {
                            angular: 1,
                            nprim: 1,
                            exponents: vec![1.1],
                            coefficients: vec![1.0],
                            gamma: 0.0,
                        },
                        Cgto {
                            angular: 2,
                            nprim: 1,
                            exponents: vec![0.8],
                            coefficients: vec![1.0],
                            gamma: 0.0,
                        },
                    ]
                } else {
                    vec![
                        Cgto {
                            angular: 0,
                            nprim: 1,
                            exponents: vec![1.4],
                            coefficients: vec![1.0],
                            gamma: 0.0,
                        },
                        Cgto {
                            angular: 1,
                            nprim: 1,
                            exponents: vec![0.9],
                            coefficients: vec![1.0],
                            gamma: 0.0,
                        },
                    ]
                }
            })
            .collect();
        let basis = BasisSet::from_atom_cgtos(&structure, atom_cgtos).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, true).unwrap();
        assert_eq!(spin.nspin, 2);
        assert_eq!(spin.nalpha - spin.nbeta, 4);

        let eeqbc_atom_seed = ndarray::arr1(&[0.31, -0.08, -0.05, -0.07, -0.03, -0.04, -0.04]);
        let wfn = initial_guess_gxtb_eeqbc_seed(
            &h0,
            &basis,
            &structure,
            spin,
            target_electrons,
            eeqbc_atom_seed.as_slice().unwrap(),
        )
        .unwrap();

        assert_eq!(wfn.nspin, 2);
        assert_eq!(wfn.qat[0].len(), structure.natoms);
        assert_eq!(wfn.qsh[0].len(), basis.nsh());
        assert!((wfn.qat[0].sum() - eeqbc_atom_seed.sum()).abs() < 1e-14);
        assert!((wfn.qsh[0].sum() - eeqbc_atom_seed.sum()).abs() < 1e-14);
        assert!(wfn.qat[1].iter().all(|x| x.abs() < 1e-14));
        assert!(wfn.qsh[1].iter().all(|x| x.abs() < 1e-14));
        assert!(matches!(structure.periodic, PeriodicBoundary::Bulk));
    }

    #[test]
    fn test_sad_initial_guess_keeps_neutral_step0_state_zero() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        assert!(wfn.density[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.qat[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.qsh[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.dpat[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.qpat[0].iter().all(|x| x.abs() < 1e-12));

        let info = PotentialInfo::shell_resolved()
            .with_dipole(Resolution::AtomResolved)
            .with_quadrupole(Resolution::AtomResolved);
        let mixed = pack_mixed_state(&wfn, &basis, structure.natoms, info);
        assert!(mixed.iter().all(|x| x.abs() < 1e-12));
    }

    #[test]
    fn test_sad_initial_guess_conserves_total_charge_and_shell_partition() {
        let mut structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        structure.total_charge = 1.0;
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let total_q: f64 = wfn.qat[0].iter().sum();
        assert!((total_q - structure.total_charge).abs() < 1e-12);
        assert!((wfn.qat[0][0] - 0.5).abs() < 1e-12);
        assert!((wfn.qat[0][1] - 0.5).abs() < 1e-12);
        assert_eq!(wfn.qsh[0].len(), basis.nsh());
        assert!((wfn.qsh[0][basis.ish_at[0]] - 0.5).abs() < 1e-12);
        assert!((wfn.qsh[0][basis.ish_at[1]] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_eeq_initial_guess_conserves_total_charge() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();

        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_eeq(
            &h0,
            &basis,
            &structure,
            geometry.as_problem(),
            spin,
            target_electrons,
        )
        .unwrap();
        let total_q: f64 = wfn.qat[0].iter().sum();
        assert!((total_q - structure.total_charge).abs() < 1e-8);
        assert_eq!(wfn.qsh[0].len(), basis.nsh());
        assert!(wfn.density[0].iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_ceh_initial_guess_partitions_ceh_atomic_charges_to_xtb_shells() {
        let structure = Structure::new(
            vec![
                Element::Boron,
                Element::Fluorine,
                Element::Fluorine,
                Element::Fluorine,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.30, 0.0, 0.0),
                Point3::new(-0.65, 1.125833, 0.0),
                Point3::new(-0.65, -1.125833, 0.0),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();

        let wfn = initial_guess_ceh(
            &h0,
            &basis,
            &structure,
            spin,
            target_electrons,
            ScfEigensolver::Sygvd,
        )
        .unwrap();

        let total_q: f64 = wfn.qat[0].iter().sum();
        assert!((total_q - structure.total_charge).abs() < 1e-8);
        assert!(
            wfn.qat[0].iter().any(|q| q.abs() > 1e-8),
            "CEH should produce a non-SAD charge distribution for BF3"
        );
        let expected_qsh = shell_partition(
            &wfn.n0at,
            &wfn.n0sh,
            &basis.ish_at,
            &basis.nsh_at,
            &wfn.qat[0],
        );
        let max_diff = expected_qsh
            .iter()
            .zip(wfn.qsh[0].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            max_diff < 1e-12,
            "CEH shell partition differs from xTB reference partition: {max_diff:e}"
        );
    }
}
