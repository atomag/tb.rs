//! Active Cartesian rotation of one Gaussian shell.

use crate::math::{am::cart_components, norm::double_factorial};
use ndarray::{Array2, ArrayView2};
use std::collections::BTreeMap;

/// Rotate a shell in its native Cartesian or real spherical basis.
pub fn shell_rotation(shell: &crate::Shell, rotation: [[f64; 3]; 3]) -> Array2<f64> {
    let powers = cart_components(shell.l());
    let transform = crate::shell_transform_ref(shell)
        .map(|t| ArrayView2::from_shape((shell.n_func(), powers.len()), t).unwrap());
    rotation_block(shell.l(), &powers, transform, rotation)
}

/// Rotate the normalized real harmonics in tblite AO order.
pub fn tblite_shell_rotation(l: usize, rotation: [[f64; 3]; 3]) -> Result<Array2<f64>, String> {
    let (powers, transform) = crate::tblite::overlap::solid_harmonic_transform(l)?;
    let powers: Vec<_> = powers.iter().map(|p| p.map(|n| n as usize)).collect();
    let t = ArrayView2::from_shape((2 * l + 1, powers.len()), &transform).unwrap();
    Ok(rotation_block(l, &powers, Some(t), rotation))
}

fn rotation_block(
    l: usize,
    powers: &[[usize; 3]],
    transform: Option<ArrayView2<'_, f64>>,
    rotation: [[f64; 3]; 3],
) -> Array2<f64> {
    let n = powers.len();
    let mut cart = Array2::zeros((n, n));
    for (src, p) in powers.iter().enumerate() {
        let mut polynomial = BTreeMap::from([([0; 3], 1.0)]);
        for (a, &degree) in p.iter().enumerate() {
            for _ in 0..degree {
                let mut next = BTreeMap::new();
                for (power, factor) in polynomial {
                    for b in 0..3 {
                        let r = rotation[b][a];
                        if r != 0.0 {
                            let mut monomial = power;
                            monomial[b] += 1;
                            *next.entry(monomial).or_insert(0.0) += r * factor;
                        }
                    }
                }
                polynomial = next;
            }
        }
        for (dst, power) in powers.iter().enumerate() {
            cart[[dst, src]] = polynomial.get(power).copied().unwrap_or(0.0);
        }
    }
    let Some(t) = transform else {
        return cart;
    };
    // G is the Gaussian monomial Gram matrix normalized to <x^l|x^l> = 1.
    // T G T^t = I, so T G P T^t represents the active rotation of a harmonic.
    let denom = double_factorial(2 * l as i64 - 1);
    let gram = Array2::from_shape_fn((n, n), |(i, j)| {
        let mut product = 1.0;
        for a in 0..3 {
            let power = powers[i][a] + powers[j][a];
            if power % 2 == 1 {
                return 0.0;
            }
            product *= double_factorial(power as i64 - 1);
        }
        product / denom
    });
    t.dot(&gram).dot(&cart).dot(&t.t())
}
