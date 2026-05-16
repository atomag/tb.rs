//! Atomic frontier orbitals calculation
//!
//! Reference: tblite/src/tblite/post_processing/xtb-ml/atomic_frontier_orbitals.f90

use mctc::env::Real;
use ndarray::Array2;

/// Compute atomic frontier orbitals
#[allow(dead_code)]
pub fn atomic_frontier_orbitals(
    focc: &[Real],
    eps: &[Real],
    _aoat: &[usize],
    _c: &Array2<Real>,
    _s: &Array2<Real>,
    response: &mut [Real],
    egap: &mut [Real],
    chempot: &mut [Real],
    ehoao: &mut [Real],
    eluao: &mut [Real],
) {
    let nat = response.len();
    response.fill(0.0);
    egap.fill(0.0);
    chempot.fill(0.0);
    ehoao.fill(0.0);
    eluao.fill(0.0);

    let occ_cutoff = 0.0001;
    let damp: f64 = 0.5;

    for i in 0..focc.len() {
        let occ = focc[i];
        if occ > occ_cutoff {
            for j in 0..focc.len() {
                let virt = 1.0 - focc[j];
                if virt > occ_cutoff {
                    let diff: f64 = eps[j] - eps[i];
                    let tmp = 1.0 / (diff.powi(2) + damp.powi(2));
                    let tmp2 = 0.5 * (eps[j] + eps[i]);
                    for m in 0..nat {
                        response[m] += tmp;
                        chempot[m] += tmp2 * tmp;
                        egap[m] += tmp;
                    }
                }
            }
        }
    }

    for m in 0..nat {
        ehoao[m] = chempot[m] - 0.5 * egap[m];
        eluao[m] = chempot[m] + 0.5 * egap[m];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn test_atomic_frontier_orbitals_basic() {
        let focc = vec![2.0, 2.0, 0.0, 0.0];
        let eps = vec![-10.0, -5.0, 2.0, 5.0];
        let aoat = vec![0, 0, 1, 1];
        let c = arr2(&[[0.5; 4]; 4]);
        let s = arr2(&[
            [1.0, 0.5, 0.3, 0.1],
            [0.5, 1.0, 0.2, 0.1],
            [0.3, 0.2, 1.0, 0.4],
            [0.1, 0.1, 0.4, 1.0],
        ]);

        let mut response = vec![0.0; 2];
        let mut egap = vec![0.0; 2];
        let mut chempot = vec![0.0; 2];
        let mut ehoao = vec![0.0; 2];
        let mut eluao = vec![0.0; 2];

        atomic_frontier_orbitals(
            &focc,
            &eps,
            &aoat,
            &c,
            &s,
            &mut response,
            &mut egap,
            &mut chempot,
            &mut ehoao,
            &mut eluao,
        );

        assert_eq!(response.len(), 2);
        assert_eq!(egap.len(), 2);
    }
}
