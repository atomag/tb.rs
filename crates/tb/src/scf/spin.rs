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
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_validate_spin_occupation_model_channels_and_fortran_unpaired_cap() {
        let h2 = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let h = Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        // (structure, unpaired, spin polarized) -> (nspin, nuhf, nalpha, nbeta).
        // Spin polarization forces two channels for an even-electron system;
        // an odd-electron restricted model keeps one channel; oversized
        // compatible nuhf is capped like Fortran get_alpha_beta_occupation.
        for (base, unpaired, polarized, expected) in [
            (&h2, 0, true, (2, 0, 1, 1)),
            (&h, 1, false, (1, 1, 1, 0)),
            (&h, 3, false, (1, 3, 1, 0)),
        ] {
            let mut structure = base.clone();
            structure.num_unpaired = unpaired;
            let spin = validate_spin_occupation_model(&structure, structure.nelectrons(), polarized)
                .expect("valid spin occupation model");
            assert_eq!(
                (spin.nspin, spin.nuhf, spin.nalpha, spin.nbeta),
                expected,
                "unpaired={unpaired}, polarized={polarized}"
            );
        }
    }
}
