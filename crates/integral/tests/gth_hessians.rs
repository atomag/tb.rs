//! Analytical second derivatives of the real-space GTH building blocks.
//!
//! The geometry is deliberately asymmetric and uses mixed angular momenta.
//! The finite Gaussian attraction Hessian is checked against its translational
//! (acoustic) sum rules.

use integral::{Basis, Shell};

const SUM_TOL: f64 = 3.0e-11;

fn symmetric_weights(nao: usize) -> Vec<f64> {
    let mut weights = vec![0.0; nao * nao];
    for row in 0..nao {
        for column in 0..=row {
            let value = ((row + 2) * (column + 3)) as f64 / 41.0 - 0.17;
            weights[row * nao + column] = value;
            weights[column * nao + row] = value;
        }
    }
    weights
}

fn local_basis() -> Basis {
    let a = [0.13, -0.21, 0.37];
    let b = [1.07, 0.24, -0.43];
    let c = [-0.46, 0.83, 0.19];
    Basis::new(vec![
        Shell::new_spherical(0, a, vec![1.7, 0.42], vec![0.55, 0.64]).unwrap(),
        Shell::new_spherical(1, a, vec![0.81], vec![1.0]).unwrap(),
        Shell::new_spherical(2, b, vec![0.93], vec![1.0]).unwrap(),
        Shell::new_spherical(1, c, vec![1.21, 0.36], vec![0.48, 0.71]).unwrap(),
    ])
}

fn assert_hessian_sum_rules(hessian: &integral::HessianContract, label: &str) {
    let natom = hessian.natom();
    let mut worst = 0.0_f64;
    for atom in 0..natom {
        for axis_a in 0..3 {
            for axis_b in 0..3 {
                let row_sum = (0..natom)
                    .map(|other| hessian.block(atom, other)[axis_a][axis_b])
                    .sum::<f64>();
                let column_sum = (0..natom)
                    .map(|other| hessian.block(other, atom)[axis_a][axis_b])
                    .sum::<f64>();
                worst = worst.max(row_sum.abs()).max(column_sum.abs());
            }
        }
    }
    assert!(worst < SUM_TOL, "{label} acoustic residual {worst:.3e}");
}

#[test]
fn erf_hessian_sum_rules() {
    let basis = local_basis();
    let density = symmetric_weights(basis.nao());
    let center = basis.atoms()[0];
    let analytic = basis
        .nuclear_erf_hess_contract(&[(center, 6.0, 0.73)], &density)
        .unwrap();
    assert_hessian_sum_rules(&analytic, "finite Gaussian attraction");
}
