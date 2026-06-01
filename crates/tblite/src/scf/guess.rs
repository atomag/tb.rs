use crate::basis::BasisSet;
use crate::ceh::calculator::CehCalculator;
use crate::ceh::singlepoint::ceh_singlepoint_with_solver;
use crate::error::{Error, Result};
use crate::scf::fock::build_fock_matrix_into;
use crate::scf::runtime::ScfGeometryCache;
use crate::scf::solver::{GeneralizedEigenSolver, ScfEigensolver};
use crate::scf::spin::{apply_spin_occupation_to_wavefunction, SpinOccupation};
use crate::wavefunction::{
    eeq_guess_shell_charges, load_restart_data, sad_guess_atomic_charges, shell_partition,
    RestartData, Wavefunction,
};
use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;

pub(crate) fn initial_guess_sad(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    let mut wfn = Wavefunction::new(basis, structure)?;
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
) -> Result<Wavefunction> {
    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);
    Ok(wfn)
}

pub(crate) fn initial_guess_eeq(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    geometry: &ScfGeometryCache,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    let mut wfn = Wavefunction::new(basis, structure)?;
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
) -> Result<Wavefunction> {
    let mut wfn = Wavefunction::new(basis, structure)?;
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
    wfn: &mut Wavefunction,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) {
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
            .unwrap_or(0);

        let is = basis.ish_at[iat];
        let nsh_local = basis
            .nsh_at
            .get(iat)
            .copied()
            .unwrap_or(0)
            .min(hamiltonian.mshell);

        let mut atom_ref = 0.0;
        for local_ish in 0..nsh_local {
            let ref_occ =
                if local_ish < hamiltonian.refocc.nrows() && type_i < hamiltonian.refocc.ncols() {
                    hamiltonian.refocc[[local_ish, type_i]]
                } else {
                    0.0
                };
            if is + local_ish < wfn.n0sh.len() {
                wfn.n0sh[is + local_ish] = ref_occ;
            }
            atom_ref += ref_occ;
        }
        if iat < wfn.n0at.len() {
            wfn.n0at[iat] = atom_ref;
        }
    }
}

pub(crate) fn reference_electron_count(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) -> usize {
    let mut nocc = -structure.total_charge;

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        let nsh_local = basis
            .nsh_at
            .get(iat)
            .copied()
            .unwrap_or(0)
            .min(hamiltonian.mshell);

        for local_ish in 0..nsh_local {
            if local_ish < hamiltonian.refocc.nrows() && type_i < hamiltonian.refocc.ncols() {
                nocc += hamiltonian.refocc[[local_ish, type_i]];
            }
        }
    }

    nocc.round().max(0.0) as usize
}

pub(crate) fn initial_guess_restart(
    path: &str,
    _hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    let restart_data = load_restart_data(path)?;
    validate_restart_compatibility(&restart_data, basis, structure, spin, target_electrons)?;
    restart_data.to_wavefunction(basis, structure)
}

pub(crate) fn validate_restart_compatibility(
    restart_data: &RestartData,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<()> {
    let nat = structure.natoms;
    let nsh = basis.nsh();
    let nao = basis.nao();
    let logical_nspin = restart_data.density.len();
    let raw_spin_channels = logical_nspin.max(2);

    if logical_nspin == 0 {
        return Err(Error::InvalidInput(format!(
            "Restart file is missing logical spin channels: density={}",
            restart_data.density.len()
        )));
    }

    if logical_nspin != spin.nspin {
        return Err(Error::InvalidInput(format!(
            "Restart spin mismatch: restart has {} logical channels, requested spin setup has {}",
            logical_nspin, spin.nspin
        )));
    }

    if restart_data.nel.len() != 2 {
        return Err(Error::InvalidInput(format!(
            "Restart electron payload must contain raw alpha/beta counts, found {} channels",
            restart_data.nel.len()
        )));
    }

    let restart_electrons = restart_data.nel.iter().sum::<f64>();
    if (restart_electrons - target_electrons as f64).abs() > 1.0e-8 {
        return Err(Error::InvalidInput(format!(
            "Restart electron count mismatch: restart has {:.8}, system requires {}",
            restart_electrons, target_electrons
        )));
    }

    let restart_nuhf = restart_data.nel[0] - restart_data.nel[1];
    if (restart_nuhf - spin.nuhf as f64).abs() > 1.0e-8 {
        return Err(Error::InvalidInput(format!(
            "Restart spin polarization mismatch: restart has {:.8}, requested setup has {}",
            restart_nuhf, spin.nuhf
        )));
    }

    if restart_data.n0at.len() != nat {
        return Err(Error::InvalidInput(format!(
            "Restart atom payload mismatch: n0at={} natoms={}",
            restart_data.n0at.len(),
            nat
        )));
    }

    if restart_data.n0sh.len() != nsh {
        return Err(Error::InvalidInput(format!(
            "Restart shell payload mismatch: n0sh={} nsh={}",
            restart_data.n0sh.len(),
            nsh
        )));
    }

    if restart_data.coeff.len() != logical_nspin
        || restart_data.emo.len() != logical_nspin
        || restart_data.qat.len() != logical_nspin
        || restart_data.qsh.len() != logical_nspin
        || restart_data.dpat.len() != logical_nspin
        || restart_data.qpat.len() != logical_nspin
    {
        return Err(Error::InvalidInput(
            "Restart logical channel payloads are inconsistent".to_string(),
        ));
    }

    if restart_data.focc.len() != raw_spin_channels {
        return Err(Error::InvalidInput(format!(
            "Restart raw occupation channel mismatch: focc={} expected {}",
            restart_data.focc.len(),
            raw_spin_channels
        )));
    }

    for (spin, density) in restart_data.density.iter().enumerate() {
        if density.len() != nao || density.iter().any(|row| row.len() != nao) {
            return Err(Error::InvalidInput(format!(
                "Restart density channel {} has shape {}x{}, expected {}x{}",
                spin,
                density.len(),
                density.first().map(|row| row.len()).unwrap_or(0),
                nao,
                nao
            )));
        }
    }

    for (spin, coeff) in restart_data.coeff.iter().enumerate() {
        if coeff.len() != nao || coeff.iter().any(|row| row.len() != nao) {
            return Err(Error::InvalidInput(format!(
                "Restart coefficient channel {} has shape {}x{}, expected {}x{}",
                spin,
                coeff.len(),
                coeff.first().map(|row| row.len()).unwrap_or(0),
                nao,
                nao
            )));
        }
    }

    for (spin, emo) in restart_data.emo.iter().enumerate() {
        if emo.len() != nao {
            return Err(Error::InvalidInput(format!(
                "Restart MO energy channel {} has length {}, expected {}",
                spin,
                emo.len(),
                nao
            )));
        }
    }

    for (spin, focc) in restart_data.focc.iter().enumerate() {
        if focc.len() != nao {
            return Err(Error::InvalidInput(format!(
                "Restart occupation channel {} has length {}, expected {}",
                spin,
                focc.len(),
                nao
            )));
        }
    }

    for (spin, qat) in restart_data.qat.iter().enumerate() {
        if qat.len() != nat {
            return Err(Error::InvalidInput(format!(
                "Restart atomic charge channel {} has length {}, expected {}",
                spin,
                qat.len(),
                nat
            )));
        }
    }

    for (spin, qsh) in restart_data.qsh.iter().enumerate() {
        if qsh.len() != nsh {
            return Err(Error::InvalidInput(format!(
                "Restart shell charge channel {} has length {}, expected {}",
                spin,
                qsh.len(),
                nsh
            )));
        }
    }

    for (spin, dpat) in restart_data.dpat.iter().enumerate() {
        let ncols = dpat.first().map(|row| row.len()).unwrap_or(0);
        if dpat.len() != 3 || dpat.iter().any(|row| row.len() != nat) {
            return Err(Error::InvalidInput(format!(
                "Restart dipole channel {} has shape {}x{}, expected 3x{}",
                spin,
                dpat.len(),
                ncols,
                nat
            )));
        }
    }

    for (spin, qpat) in restart_data.qpat.iter().enumerate() {
        let ncols = qpat.first().map(|row| row.len()).unwrap_or(0);
        if qpat.len() != 6 || qpat.iter().any(|row| row.len() != nat) {
            return Err(Error::InvalidInput(format!(
                "Restart quadrupole channel {} has shape {}x{}, expected 6x{}",
                spin,
                qpat.len(),
                ncols,
                nat
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::scf::geometry::build_scf_geometry_cache;
    use crate::scf::info::{PotentialInfo, Resolution};
    use crate::scf::mixed_state::pack_mixed_state;
    use crate::scf::spin::validate_spin_occupation_model;
    use crate::xtb::h0::CoreHamiltonian;
    use mctc::io::Element;
    use nalgebra::Point3;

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
        let wfn =
            initial_guess_eeq(&h0, &basis, &structure, &geometry, spin, target_electrons).unwrap();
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
