use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use mctc::io::Structure;

#[derive(Debug, Clone, Copy)]
pub struct SpinOccupation {
    pub nspin: usize,
    pub nuhf: usize,
    pub nalpha: usize,
    pub nbeta: usize,
}

pub fn validate_spin_occupation_model(
    structure: &Structure,
    total_electrons: usize,
    spin_polarized: bool,
) -> Result<SpinOccupation> {
    let requested_unpaired = structure.num_unpaired;

    let nuhf = if requested_unpaired % 2 == total_electrons % 2 {
        requested_unpaired
    } else if requested_unpaired != 0 {
        return Err(Error::InvalidInput(format!(
            "invalid spin request: nelectrons={} num_unpaired={} has incompatible parity for alpha/beta occupations",
            total_electrons, requested_unpaired
        )));
    } else {
        total_electrons % 2
    };

    let diff = nuhf.min(total_electrons);
    let ntmp = total_electrons - diff;
    let nalpha = ntmp / 2 + diff;
    let nbeta = ntmp / 2;
    let nspin = if spin_polarized { 2 } else { 1 };

    Ok(SpinOccupation {
        nspin,
        nuhf,
        nalpha,
        nbeta,
    })
}

pub(crate) fn apply_spin_occupation_to_wavefunction(
    wfn: &mut ElectronicState,
    spin: SpinOccupation,
    nocc: usize,
) {
    wfn.nuhf = spin.nuhf as f64;
    wfn.initialize_occupation(nocc, spin.nspin);
    wfn.nel = vec![spin.nalpha as f64, spin.nbeta as f64];

    for occ in &mut wfn.focc {
        occ.fill(0.0);
    }

    assert!(
        spin.nalpha <= wfn.focc[0].len(),
        "alpha electron count exceeds available orbitals"
    );
    assert!(
        spin.nbeta <= wfn.focc[1].len(),
        "beta electron count exceeds available orbitals"
    );
    for i in 0..spin.nalpha {
        wfn.focc[0][i] = 1.0;
    }
    for i in 0..spin.nbeta {
        wfn.focc[1][i] = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::electronic::ElectronicState;
    use crate::xtb::h0::CoreHamiltonian;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_validate_spin_occupation_model_spin_polarized_even_electron_forces_two_spin_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();

        let spin = validate_spin_occupation_model(&structure, structure.nelectrons(), true)
            .expect("spin-polarized even-electron model setup should succeed");

        assert_eq!(spin.nspin, 2);
        assert_eq!(spin.nuhf, 0);
        assert_eq!(spin.nalpha, 1);
        assert_eq!(spin.nbeta, 1);
    }

    #[test]
    fn test_validate_spin_occupation_model_odd_electron_without_spin_polarization_is_restricted() {
        let mut structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.num_unpaired = 1;

        let spin = validate_spin_occupation_model(&structure, structure.nelectrons(), false)
            .expect("valid odd-electron restricted model setup should succeed");

        assert_eq!(spin.nspin, 1);
        assert_eq!(spin.nuhf, 1);
        assert_eq!(spin.nalpha, 1);
        assert_eq!(spin.nbeta, 0);
    }

    #[test]
    fn test_validate_spin_occupation_model_caps_unpaired_like_fortran() {
        let mut structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.num_unpaired = 3;

        let spin = validate_spin_occupation_model(&structure, structure.nelectrons(), false)
            .expect("Fortran get_alpha_beta_occupation caps oversized compatible nuhf");

        assert_eq!(spin.nspin, 1);
        assert_eq!(spin.nuhf, 3);
        assert_eq!(spin.nalpha, 1);
        assert_eq!(spin.nbeta, 0);
    }

    #[test]
    fn test_scf_apply_spin_occupation_rhf_writes_raw_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let _h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        let spin = SpinOccupation {
            nspin: 1,
            nuhf: 0,
            nalpha: 1,
            nbeta: 1,
        };

        apply_spin_occupation_to_wavefunction(&mut wfn, spin, structure.nelectrons());

        assert_eq!(wfn.nspin, 1);
        assert_eq!(wfn.nel, vec![1.0, 1.0]);
        assert_eq!(wfn.focc.len(), 2);
        assert!((wfn.focc[0].sum() - 1.0).abs() < 1.0e-12);
        assert!((wfn.focc[1].sum() - 1.0).abs() < 1.0e-12);
        assert_eq!(wfn.focc[0][0], 1.0);
        assert_eq!(wfn.focc[1][0], 1.0);
        assert_eq!(wfn.focc[0], wfn.focc[1]);
    }
}
