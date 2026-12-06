//! Fixed-contraction second center derivatives for g-xTB shell pairs.
//!
//! The operator origin is the bra center j. Translational invariance gives
//! d²/dRi² = -d²/dRi dRj, including the motion of that origin.
//! Apply the Gaussian derivative ladder from tblite's
//! `integral/multipole.f90::multipole_grad_3d` once on each shell.
//! This raises each angular degree by at most one, including for f-f pairs.

use super::{cartesian_exponent, multipole_grad_3d};
use crate::tblite::overlap::{overlap_1d, transform0_row_major_into, MAXL2, MLAO, MSAO};
use crate::tblite::Cgto;
use ndarray::{Array2, Array5};

const QUAD: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];

/// Hessians with respect to the separation Ri - Rj in Bohr.
///
/// The returned axes are the two derivative directions, moment, bra AO and ket AO.
/// Moments are overlap, dipole xyz and traceless quadrupole xx, xy, xz, yy, yz, zz.
/// The contraction coefficients and exponents are fixed. Both shells must be s through f.
pub fn multipole_curvature(
    bra: &Cgto,
    ket: &Cgto,
    separation: [f64; 3],
    cutoff: f64,
) -> Result<Array5<f64>, &'static str> {
    if bra.angular > 3 || ket.angular > 3 {
        return Err("multipole curvature supports s through f shells");
    }
    if !cutoff.is_finite() || cutoff < 0. || separation.iter().any(|x| !x.is_finite()) {
        return Err("invalid geometry or cutoff for multipole curvature");
    }
    for shell in [bra, ket] {
        if shell.nprim == 0
            || shell.exponents.len() < shell.nprim
            || shell.coefficients.len() < shell.nprim
            || shell.exponents[..shell.nprim]
                .iter()
                .any(|&a| !a.is_finite() || a <= 0.)
            || shell.coefficients[..shell.nprim]
                .iter()
                .any(|c| !c.is_finite())
        {
            return Err("invalid shell for multipole curvature");
        }
    }
    let r2 = separation.iter().map(|x| x * x).sum::<f64>();
    let shape = (MLAO[bra.angular], MLAO[ket.angular]);
    let mut cartesian = vec![Array2::<f64>::zeros(shape); 90];
    for ip in 0..ket.nprim {
        for jp in 0..bra.nprim {
            let ai = ket.exponents[ip];
            let aj = bra.exponents[jp];
            let sum = ai + aj;
            let est = ai * aj * r2 / sum;
            if est > cutoff {
                continue;
            }
            let weight = ket.coefficients[ip]
                * bra.coefficients[jp]
                * (-est).exp()
                * (std::f64::consts::PI / sum).powf(1.5);
            let rpi = separation.map(|x| -x * aj / sum);
            let rpj = separation.map(|x| x * ai / sum);
            let mut moments = [0.; MAXL2 + 4];
            for (l, moment) in moments
                .iter_mut()
                .enumerate()
                .take(ket.angular + bra.angular + 5)
            {
                *moment = overlap_1d(l, sum);
            }
            for j in 0..shape.0 {
                let lj = cartesian_exponent(bra.angular, j);
                for i in 0..shape.1 {
                    let li = cartesian_exponent(ket.angular, i);
                    let grad = |powers: &[usize; 3]| {
                        let (_, _, _, ds, dd, dq) =
                            multipole_grad_3d::<true>(&rpj, &rpi, aj, ai, powers, &li, &moments);
                        std::array::from_fn::<_, 3, _>(|a| {
                            let mut out = [0.; 10];
                            out[0] = ds[a];
                            out[1..4].copy_from_slice(&dd[a]);
                            out[4..].copy_from_slice(&dq[a]);
                            out
                        })
                    };
                    let first = grad(&lj);
                    for beta in 0..3 {
                        let mut raised = lj;
                        raised[beta] += 1;
                        let high = grad(&raised);
                        let low = if lj[beta] > 0 {
                            let mut lowered = lj;
                            lowered[beta] -= 1;
                            grad(&lowered)
                        } else {
                            [[0.; 10]; 3]
                        };
                        for axis in 0..3 {
                            let mut h: [f64; 10] = std::array::from_fn(|m| {
                                lj[beta] as f64 * low[axis][m] - 2. * aj * high[axis][m]
                            });
                            h[1 + beta] += first[axis][0];
                            for (m, &(u, v)) in QUAD.iter().enumerate() {
                                if u == beta {
                                    h[4 + m] += first[axis][1 + v];
                                }
                                if v == beta {
                                    h[4 + m] += first[axis][1 + u];
                                }
                            }
                            let trace = 0.5 * (h[4] + h[6] + h[9]);
                            for value in &mut h[4..] {
                                *value *= 1.5;
                            }
                            for diagonal in [4, 6, 9] {
                                h[diagonal] -= trace;
                            }
                            h.swap(6, 7);
                            for (m, h) in h.into_iter().enumerate() {
                                cartesian[(3 * axis + beta) * 10 + m][[j, i]] += weight * h;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut out = Array5::zeros((3, 3, 10, MSAO[bra.angular], MSAO[ket.angular]));
    let ao_pairs = MSAO[bra.angular] * MSAO[ket.angular];
    for (block, slice) in cartesian
        .iter()
        .zip(out.as_slice_mut().unwrap().chunks_exact_mut(ao_pairs))
    {
        transform0_row_major_into(bra.angular, ket.angular, block, slice);
    }
    if out.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite multipole curvature");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shell(l: usize, alpha: f64) -> Cgto {
        Cgto {
            angular: l,
            nprim: 1,
            exponents: vec![alpha],
            coefficients: vec![1.],
            gamma: 0.,
        }
    }

    #[test]
    fn gaussian_moment_hessians() {
        let (a, b) = (1.3, 0.7);
        let r = [0.31_f64, -0.85, 0.14];
        let rr: f64 = r.iter().map(|x| x * x).sum();
        let h = multipole_curvature(&shell(0, b), &shell(0, a), r, 35.).unwrap();
        let w = a / (a + b);
        let k = a * b / (a + b);
        let overlap = (std::f64::consts::PI / (a + b)).powf(1.5) * (-k * rr).exp();
        let delta = |i, j| f64::from(i == j);
        for i in 0..3 {
            for j in 0..3 {
                let si = -2. * k * r[i] * overlap;
                let sj = -2. * k * r[j] * overlap;
                let sij = (4. * k * k * r[i] * r[j] - 2. * k * delta(i, j)) * overlap;
                assert!((h[[i, j, 0, 0, 0]] - sij).abs() < 2e-14);
                for u in 0..3 {
                    let exact = w * (r[u] * sij + delta(u, i) * sj + delta(u, j) * si);
                    assert!((h[[i, j, 1 + u, 0, 0]] - exact).abs() < 2e-14);
                }
                for (q, (u, v)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
                    .into_iter()
                    .enumerate()
                {
                    let polynomial = 1.5 * r[u] * r[v] - 0.5 * delta(u, v) * rr;
                    let first = |x: usize| {
                        1.5 * (delta(u, x) * r[v] + delta(v, x) * r[u]) - delta(u, v) * r[x]
                    };
                    let second = 1.5 * (delta(u, i) * delta(v, j) + delta(v, i) * delta(u, j))
                        - delta(u, v) * delta(i, j);
                    let exact = w
                        * w
                        * (polynomial * sij + first(i) * sj + first(j) * si + second * overlap);
                    assert!((h[[i, j, 4 + q, 0, 0]] - exact).abs() < 2e-14);
                }
            }
        }
    }

    #[test]
    fn shell_pair_reciprocity() {
        let r = [0.72, -1.1, 0.36];
        for l in 0..=3 {
            let bra = shell(3, 0.6);
            let ket = shell(l, 0.81);
            let h = multipole_curvature(&bra, &ket, r, 35.).unwrap();
            let swapped = multipole_curvature(&ket, &bra, r.map(|v| -v), 35.).unwrap();
            for ((i, j, m, b, k), &value) in h.indexed_iter() {
                assert!((value - h[[j, i, m, b, k]]).abs() < 1e-12);
                if m == 0 {
                    assert!((value - swapped[[i, j, m, k, b]]).abs() < 1e-12);
                }
            }
        }
        assert!(multipole_curvature(&shell(4, 1.), &shell(0, 1.), r, 35.).is_err());
    }
}
