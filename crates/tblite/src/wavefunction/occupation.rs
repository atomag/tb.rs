use ndarray::{Array1, Array2};
use mctc_io::element::Element;

/// Compute occupation numbers for a given set of orbitals
pub fn get_occupation(
    nao: usize,              // Number of atomic orbitals
    nocc: f64,             // Number of occupied electrons
    nuhf: f64,             // Number of unpaired electrons
    nspin: usize,          // Number of spin channels
) -> (Vec<f64>, Vec<Array1<f64>>) {
    let mut nel = Vec::with_capacity(nspin);
    let mut focc = Vec::with_capacity(nspin);

    if nspin == 1 {
        nel.push(nocc);
        let mut occ = Array1::zeros(nao);

        let n_occ_orbs = (nocc / 2.0) as usize;
        for i in 0..n_occ_orbs {
            occ[i] = 2.0;
        }

        let remainder = nocc - (n_occ_orbs * 2) as f64;
        if remainder > 0.0 && n_occ_orbs < nao {
            occ[n_occ_orbs] = remainder;
        }

        focc.push(occ);
    } else {
        let alpha = (nocc + nuhf) / 2.0;
        let beta = (nocc - nuhf) / 2.0;
        nel.push(alpha);
        nel.push(beta);

        let mut alpha_occ = Array1::zeros(nao);
        let mut beta_occ = Array1::zeros(nao);

        let n_alpha = alpha as usize;
        let n_beta = beta as usize;

        for i in 0..n_alpha {
            alpha_occ[i] = 1.0;
        }

        for i in 0..n_beta {
            beta_occ[i] = 1.0;
        }

        let alpha_rem = alpha - n_alpha as f64;
        if alpha_rem > 0.0 && n_alpha < nao {
            alpha_occ[n_alpha] = alpha_rem;
        }

        let beta_rem = beta - n_beta as f64;
        if beta_rem > 0.0 && n_beta < nao {
            beta_occ[n_beta] = beta_rem;
        }

        focc.push(alpha_occ);
        focc.push(beta_occ);
    }

    (nel, focc)
}

/// Fermi-Dirac smearing for finite temperature
pub fn fermi_dirac(energy: f64, fermi_level: f64, kt: f64) -> f64 {
    1.0 / (1.0 + ((energy - fermi_level) / kt).exp())
}

/// Get reference occupation for an element (for initial guess)
pub fn get_reference_occupation(element: Element) -> Vec<f64> {
    match element.atomic_number() {
        // H-He: 1s
        1 => vec![1.0],
        2 => vec![2.0],

        // Li-Ne: 1s, 2s, 2p
        3 => vec![2.0, 1.0],
        4 => vec![2.0, 2.0],
        5 => vec![2.0, 2.0, 1.0],
        6 => vec![2.0, 2.0, 2.0],
        7 => vec![2.0, 2.0, 3.0],
        8 => vec![2.0, 2.0, 4.0],
        9 => vec![2.0, 2.0, 5.0],
        10 => vec![2.0, 2.0, 6.0],

        // Na-Ar: 1s, 2s, 2p, 3s, 3p
        11 => vec![2.0, 2.0, 6.0, 1.0],
        12 => vec![2.0, 2.0, 6.0, 2.0],
        13 => vec![2.0, 2.0, 6.0, 2.0, 1.0],
        14 => vec![2.0, 2.0, 6.0, 2.0, 2.0],
        15 => vec![2.0, 2.0, 6.0, 2.0, 3.0],
        16 => vec![2.0, 2.0, 6.0, 2.0, 4.0],
        17 => vec![2.0, 2.0, 6.0, 2.0, 5.0],
        18 => vec![2.0, 2.0, 6.0, 2.0, 6.0],

        // K-Kr: 1s, 2s, 2p, 3s, 3p, 3d, 4s, 4p
        _ => vec![2.0, 2.0, 6.0, 2.0, 6.0, 10.0, 2.0, 6.0],
    }
}

/// Compute number of basis functions per element in GFN2
pub fn get_nbasis(element: Element) -> usize {
    match element.atomic_number() {
        1..=2 => 2,   // H-He: 1s
        3..=10 => 4,  // Li-Ne: 1s, 2s, 2p
        11..=18 => 6, // Na-Ar: 1s, 2s, 2p, 3s, 3p
        _ => 9,       // K-Kr: add 3d, 4s, 4p
    }
}
