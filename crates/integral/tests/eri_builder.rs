//! Screened direct Coulomb contraction (`Basis::coulomb_matrix_screened`) against
//! the contraction of the dense Schwarz-screened ERI tensor.

use integral::{Basis, Shell};

#[test]
fn screened_coulomb_contract_matches_dense_screened_eri_contract() {
    let basis = spread_basis_for_screening();
    let nao = basis.nao();
    let tau = 1.0e-10;
    let density = (0..nao * nao)
        .map(|idx| {
            let scale = if idx % 3 == 0 { 0.02 } else { -0.015 };
            scale * (1.0 + idx as f64 * 0.25)
        })
        .collect::<Vec<_>>();
    let (screened_eri, dense_stats) = basis.eri_screened(tau);

    let (direct, direct_stats) = basis
        .coulomb_matrix_screened(&density, tau)
        .expect("screened direct Coulomb contraction");

    assert_eq!(direct_stats.tau, tau);
    assert!(direct_stats.shell_pair_products_skipped > 0);
    assert!(direct_stats.skipped_fraction() > 0.0);
    assert!(dense_stats.shell_quartets_skipped > 0);
    for mu in 0..nao {
        for nu in 0..nao {
            let mut dense_value = 0.0;
            for la in 0..nao {
                for sg in 0..nao {
                    let eri_idx = ((mu * nao + nu) * nao + la) * nao + sg;
                    dense_value += density[la * nao + sg] * screened_eri[eri_idx];
                }
            }
            let direct_value = direct[mu * nao + nu];
            assert!(
                (direct_value - dense_value).abs() < 1.0e-10,
                "screened J({mu},{nu}) direct={direct_value:e} dense={dense_value:e}"
            );
        }
    }
}

fn spread_basis_for_screening() -> Basis {
    let mut shells = Vec::new();
    for (a, z) in [0.0, 6.0, 12.0, 18.0].into_iter().enumerate() {
        let center = [0.1 * a as f64, 0.0, z];
        shells.push(Shell::new(0, center, vec![3.0, 0.8], vec![0.5, 0.5]).unwrap());
        shells.push(Shell::new(1, center, vec![1.2], vec![1.0]).unwrap());
    }
    Basis::new(shells)
}
