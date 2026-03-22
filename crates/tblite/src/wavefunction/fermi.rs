use super::r#type::Wavefunction;
use ndarray::Array1;

const MAX_FERMI_CYCLES: usize = 200;
const FERMI_THR: f64 = 1.490_116_119_384_765_6e-8;
const SQRT_TINY: f64 = 1.491_668_146_240_041_3e-154;

/// Fermi-Dirac distribution with the same branch structure used in tblite.
pub fn fermi_dirac(energy: f64, fermi_level: f64, kt: f64) -> f64 {
    if kt <= 0.0 {
        if energy < fermi_level {
            1.0
        } else if energy > fermi_level {
            0.0
        } else {
            0.5
        }
    } else if (energy - fermi_level) / kt < 50.0 {
        1.0 / (((energy - fermi_level) / kt).exp() + 1.0)
    } else {
        0.0
    }
}

/// Reproduce tblite's Aufbau initialization.
///
/// `homo` follows tblite's convention: it is a 1-based count-like frontier index,
/// not a Rust array index.
pub fn get_aufbau_filling(nel: f64, norb: usize) -> (usize, Array1<f64>) {
    let mut occ = Array1::zeros(norb);
    let homo = get_aufbau_filling_into(nel, norb, &mut occ);
    (homo, occ)
}

/// tblite-compatible finite-temperature occupation builder.
pub fn get_fermi_filling(nel: f64, kt: f64, emo: &Array1<f64>) -> (usize, Array1<f64>, f64) {
    let mut occ = Array1::zeros(emo.len());
    let (homo, fermi) = get_fermi_filling_into(nel, kt, emo, &mut occ);
    (homo, occ, fermi)
}

fn get_aufbau_filling_into(nel: f64, norb: usize, occ: &mut Array1<f64>) -> usize {
    occ.fill(0.0);
    if norb == 0 || !nel.is_finite() || nel <= 0.0 {
        return 0;
    }

    let full = nel.floor().max(0.0) as usize;
    let capped_full = full.min(norb).min(occ.len());
    for i in 0..capped_full {
        occ[i] = 1.0;
    }

    let frac = nel - full as f64;
    if full < norb && full < occ.len() {
        occ[full] = frac;
    }

    let mut homo = full;
    if frac > 0.5 {
        homo += 1;
    }
    homo
}

pub fn get_fermi_filling_into(
    nel: f64,
    kt: f64,
    emo: &Array1<f64>,
    occ: &mut Array1<f64>,
) -> (usize, f64) {
    if occ.len() != emo.len() {
        occ.fill(0.0);
        let mut scratch = Array1::zeros(emo.len());
        let homo = get_aufbau_filling_into(nel, emo.len(), &mut scratch);
        let fermi = if emo.is_empty() || homo == 0 || kt <= 0.0 {
            0.0
        } else {
            0.5 * find_fermi_level(emo, homo, kt, Some(&mut scratch))
        };
        let ncopy = occ.len().min(scratch.len());
        for i in 0..ncopy {
            occ[i] = scratch[i];
        }
        return (homo, fermi);
    }

    let homo = get_aufbau_filling_into(nel, emo.len(), occ);
    if emo.is_empty() || homo == 0 || kt <= 0.0 {
        return (homo, 0.0);
    }

    let internal_fermi = find_fermi_level(emo, homo, kt, Some(occ));
    (homo, 0.5 * internal_fermi)
}

/// Apply tblite-style occupations to the current wavefunction eigenvalues.
pub fn apply_fermi_occupation(wfn: &mut Wavefunction, temperature: f64) {
    if temperature <= 0.0 {
        return;
    }

    let nspin = wfn
        .raw_spin_channels()
        .min(wfn.nel.len())
        .min(wfn.focc.len());
    for ispin in 0..nspin {
        let emo_spin = if wfn.nspin == 1 { 0 } else { ispin };
        let Some(emo) = wfn.emo.get(emo_spin) else {
            continue;
        };
        let target = wfn.nel[ispin];
        let dst = &mut wfn.focc[ispin];
        let _ = get_fermi_filling_into(target, temperature, emo, dst);
    }
}

// Exposed for crate tests that previously lived in scf::iterator.
pub(crate) fn find_fermi_level(
    energies: &Array1<f64>,
    homo: usize,
    kt: f64,
    occ: Option<&mut Array1<f64>>,
) -> f64 {
    if energies.is_empty() || homo == 0 || kt <= 0.0 {
        if let Some(occ) = occ {
            occ.fill(0.0);
        }
        return 0.0;
    }

    let lower = homo.saturating_sub(1).min(energies.len() - 1);
    let upper = homo.min(energies.len() - 1);
    let mut fermi = 0.5 * (energies[lower] + energies[upper]);
    let target = homo as f64;

    match occ {
        Some(occ) if occ.len() == energies.len() => {
            for _ in 0..MAX_FERMI_CYCLES {
                let (total, derivative) =
                    fill_fermi_occupations(energies, fermi, kt, Some(&mut *occ));
                if (target - total).abs() <= FERMI_THR {
                    break;
                }
                let change = if derivative > SQRT_TINY {
                    (target - total) / derivative
                } else {
                    0.0
                };
                fermi += change;
            }
        }
        Some(occ) => {
            occ.fill(0.0);
            for _ in 0..MAX_FERMI_CYCLES {
                let (total, derivative) = fill_fermi_occupations(energies, fermi, kt, None);
                if (target - total).abs() <= FERMI_THR {
                    break;
                }
                let change = if derivative > SQRT_TINY {
                    (target - total) / derivative
                } else {
                    0.0
                };
                fermi += change;
            }
        }
        None => {
            for _ in 0..MAX_FERMI_CYCLES {
                let (total, derivative) = fill_fermi_occupations(energies, fermi, kt, None);
                if (target - total).abs() <= FERMI_THR {
                    break;
                }
                let change = if derivative > SQRT_TINY {
                    (target - total) / derivative
                } else {
                    0.0
                };
                fermi += change;
            }
        }
    }

    fermi
}

fn fill_fermi_occupations(
    energies: &Array1<f64>,
    fermi_level: f64,
    kt: f64,
    mut occ: Option<&mut Array1<f64>>,
) -> (f64, f64) {
    let mut total = 0.0;
    let mut derivative = 0.0;
    for (i, &energy) in energies.iter().enumerate() {
        let x = (energy - fermi_level) / kt;
        let (value, deriv) = if x < 50.0 {
            let expx = x.exp();
            let denom = expx + 1.0;
            let value = 1.0 / denom;
            let deriv = expx / (kt * denom * denom);
            (value, deriv)
        } else {
            (0.0, 0.0)
        };
        if let Some(ref mut occ) = occ {
            occ[i] = value;
        }
        total += value;
        derivative += deriv;
    }
    (total, derivative)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use ndarray::Array1;

    #[test]
    fn test_fermi_dirac_zero_temperature_step() {
        assert!((fermi_dirac(-0.1, 0.0, 0.0) - 1.0).abs() < 1e-12);
        assert!((fermi_dirac(0.1, 0.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((fermi_dirac(0.0, 0.0, 0.0) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_fermi_dirac_overflow_protection() {
        assert_eq!(fermi_dirac(1000.0, 0.0, 0.01), 0.0);
        assert_eq!(fermi_dirac(-1000.0, 0.0, 0.01), 1.0);
    }

    #[test]
    fn test_get_aufbau_filling_zero_electrons() {
        let (homo, occ) = get_aufbau_filling(0.0, 4);
        assert_eq!(homo, 0);
        assert!(occ.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_get_aufbau_filling_fractional_homo_rounding_matches_tblite() {
        let (homo_low, occ_low) = get_aufbau_filling(1.2, 4);
        assert_eq!(homo_low, 1);
        assert!((occ_low[0] - 1.0).abs() < 1e-12);
        assert!((occ_low[1] - 0.2).abs() < 1e-12);
        assert!((occ_low[2] - 0.0).abs() < 1e-12);
        assert!((occ_low[3] - 0.0).abs() < 1e-12);

        let (homo_high, occ_high) = get_aufbau_filling(1.8, 4);
        assert_eq!(homo_high, 2);
        assert!((occ_high[0] - 1.0).abs() < 1e-12);
        assert!((occ_high[1] - 0.8).abs() < 1e-12);
        assert!((occ_high[2] - 0.0).abs() < 1e-12);
        assert!((occ_high[3] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_get_fermi_filling_conserves_integer_target() {
        let energies = Array1::from(vec![-1.0, -0.5, -0.2, 0.1, 0.5, 1.0]);
        let (homo, occ, _) = get_fermi_filling(2.0, 0.01, &energies);
        assert_eq!(homo, 2);
        let total: f64 = occ.iter().sum();
        assert!((total - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_get_fermi_filling_into_matches_allocating_wrapper() {
        let energies = Array1::from(vec![-1.0, -0.5, -0.1, 0.2, 0.7]);
        let (expected_homo, expected_occ, expected_fermi) = get_fermi_filling(2.5, 0.02, &energies);
        let mut actual_occ = Array1::from_elem(energies.len(), -1.0);
        let (actual_homo, actual_fermi) =
            get_fermi_filling_into(2.5, 0.02, &energies, &mut actual_occ);

        assert_eq!(actual_homo, expected_homo);
        assert!((actual_fermi - expected_fermi).abs() < 1.0e-12);
        assert_eq!(actual_occ, expected_occ);
    }

    #[test]
    fn test_find_fermi_level_degenerate_frontier() {
        let energies = Array1::from(vec![-1.0, -0.5, -0.5, -0.5, 0.0, 0.5]);
        let fermi = find_fermi_level(&energies, 4, 0.01, None);
        let total: f64 = energies.iter().map(|&e| fermi_dirac(e, fermi, 0.01)).sum();
        assert!((total - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_apply_fermi_occupation_keeps_zero_electron_spin_empty() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.nuhf = 1.0;
        wfn.initialize_occupation(1, 2);
        wfn.emo[0] = Array1::from(vec![-0.5, 0.2]);
        wfn.emo[1] = Array1::from(vec![-0.5, 0.2]);

        apply_fermi_occupation(&mut wfn, 0.01);

        assert!((wfn.focc[0].sum() - 1.0).abs() < 1e-8);
        assert!(wfn.focc[0][0] > 0.999);
        assert!(wfn.focc[1].iter().all(|&x| x.abs() < 1e-12));
    }

    #[test]
    fn test_apply_fermi_occupation_rhf_writes_two_raw_channels() {
        let structure = Structure::new(
            vec![Element::from_symbol("He").unwrap()],
            vec![Point3::new(0.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 1);
        wfn.emo[0] = Array1::from(vec![-0.5, 0.2]);

        apply_fermi_occupation(&mut wfn, 0.01);

        assert_eq!(wfn.focc.len(), 2);
        assert!((wfn.focc[0].sum() - 1.0).abs() < 1e-8);
        assert!((wfn.focc[1].sum() - 1.0).abs() < 1e-8);
        assert_eq!(wfn.focc[0], wfn.focc[1]);
    }

    #[test]
    fn test_apply_fermi_occupation_zero_temperature_is_noop() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.focc[0] = Array1::from(vec![0.25, 0.75]);
        let before = wfn.focc[0].clone();

        apply_fermi_occupation(&mut wfn, 0.0);

        assert_eq!(wfn.focc[0], before);
    }

    #[test]
    fn test_find_fermi_level_ignores_mismatched_occ_buffer() {
        let energies = Array1::from(vec![-1.0, -0.5, 0.1]);
        let mut occ = Array1::zeros(1);
        let fermi = find_fermi_level(&energies, 2, 0.01, Some(&mut occ));
        assert!(fermi.is_finite());
        assert_eq!(occ[0], 0.0);
    }
}
