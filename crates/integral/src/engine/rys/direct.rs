//! SIMD Rys recurrence for screened primitive packs.

use super::{rys_roots_weights, LT1, MAX_RYS_ROOTS};
use crate::engine::os_eri::DirectJob;
use std::simd::{f64x4, StdFloat};

pub(crate) struct RysTable([[[f64x4; LT1]; LT1]; 3]);

impl Default for RysTable {
    fn default() -> Self {
        Self([[[f64x4::splat(0.0); LT1]; LT1]; 3])
    }
}

pub(crate) fn class_pack(
    table: &mut RysTable,
    jobs: [DirectJob<'_>; 4],
    active: usize,
    [ne, nf]: [usize; 2],
    cart: &[&[[usize; 3]]],
    mut add: impl FnMut(usize, [f64; 4]),
) {
    let splat = f64x4::splat;
    let lanes = |f: fn(DirectJob<'_>) -> f64| f64x4::from_array(jobs.map(f));
    let p = lanes(|job| job.bra.exponent);
    let q = lanes(|job| job.ket.exponent);
    let inverse = splat(1.0) / (p + q);
    let pr = p * inverse;
    let qr = q * inverse;
    let delta: [f64x4; 3] = std::array::from_fn(|i| {
        f64x4::from_array(jobs.map(|job| job.bra.center[i] - job.ket.center[i]))
    });
    let bra: [f64x4; 3] = std::array::from_fn(|i| f64x4::from_array(jobs.map(|j| j.bra.shift[i])));
    let ket: [f64x4; 3] = std::array::from_fn(|i| f64x4::from_array(jobs.map(|j| j.ket.shift[i])));
    let [x, y, z] = delta;
    let argument = (p * qr * x.mul_add(x, y.mul_add(y, z * z))).to_array();
    let count = (ne + nf) / 2 + 1;
    let mut roots = [[0.0; MAX_RYS_ROOTS]; 4];
    let mut weights = roots;
    for i in 0..active {
        rys_roots_weights(count, argument[i], &mut roots[i], &mut weights[i]);
    }
    let hp = lanes(|job| job.bra.half_inverse);
    let hq = lanes(|job| job.ket.half_inverse);
    let pref = splat(34.986_836_655_249_725)
        * inverse.sqrt()
        * lanes(|job| job.bra.charge)
        * lanes(|job| job.ket.charge);
    let table = &mut table.0;
    for root in 0..count {
        let u = f64x4::from_array(roots.map(|r| r[root]));
        let weight = pref * f64x4::from_array(weights.map(|w| w[root]));
        let bu = u * qr;
        let ku = u * pr;
        let b10 = (splat(1.0) - bu) * hp;
        let b01 = (splat(1.0) - ku) * hq;
        let b00 = u * splat(0.5) * inverse;
        for i in 0..3 {
            let g = &mut table[i];
            let c = (-bu).mul_add(delta[i], bra[i]);
            let d = ku.mul_add(delta[i], ket[i]);
            g[0][0] = splat(1.0);
            g[0][1] = c;
            for n in 1..ne {
                g[0][n + 1] = c.mul_add(g[0][n], splat(n as f64) * b10 * g[0][n - 1]);
            }
            for m in 0..nf {
                for n in 0..=ne {
                    let mut v = d * g[m][n];
                    if m > 0 {
                        v = (splat(m as f64) * b01).mul_add(g[m - 1][n], v);
                    }
                    if n > 0 {
                        v = (splat(n as f64) * b00).mul_add(g[m][n - 1], v);
                    }
                    g[m + 1][n] = v;
                }
            }
        }
        let mut index = 0;
        for &[a, b, c] in cart[..=ne].iter().copied().flatten() {
            for &[d, e, f] in cart[..=nf].iter().copied().flatten() {
                add(
                    index,
                    (weight * table[0][d][a] * table[1][e][b] * table[2][f][c]).to_array(),
                );
                index += 1;
            }
        }
    }
}
