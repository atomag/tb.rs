//! Nuclear attraction integral calculation
//!
//! Reference kernels:
//! - `tblite/src/tblite/integral/overlap.f90`
//! - `tblite/src/tblite/integral/multipole.f90`
//!
//! This module reuses the translated overlap recurrence helpers
//! (`overlap_1d`, `horizontal_shift`, `form_product`) and evaluates
//! electron-nuclear attraction integrals with Hermite Coulomb recurrence.

use crate::basis::r#type::{BasisSet, Cgto};
use crate::integral::overlap;
use crate::integral::overlap::transform0 as overlap_transform0;
use mctc::env::{Real, Result};
use mctc::io::Structure;
use ndarray::Array2;

const MAXL: usize = overlap::MAXL;
const MAXL2: usize = overlap::MAXL2;
const MSAO: [usize; MAXL + 1] = overlap::MSAO;
const MLAO: [usize; MAXL + 1] = overlap::MLAO;
const LMAP: [usize; MAXL + 1] = overlap::LMAP;
pub(crate) const LX: [[usize; 84]; 3] = overlap::LX;

#[inline]
fn transform0_nuclear(lj: usize, li: usize, cart: &Array2<Real>, sphr: &mut Array2<Real>) {
    overlap_transform0(lj, li, cart, sphr);
}

#[inline]
fn boys_f0(x: Real) -> Real {
    if x < 1e-14 {
        1.0
    } else {
        0.5 * (std::f64::consts::PI / x).sqrt() * erf(x.sqrt())
    }
}

pub fn boys_function(n: usize, x: Real) -> Real {
    if x < 1e-8 {
        return 1.0 / (2.0 * n as Real + 1.0);
    }

    if x < 0.5 {
        let mut term = 1.0;
        let mut sum = 0.0;
        let mut k = 0usize;
        loop {
            let add = term / (2.0 * n as Real + 2.0 * k as Real + 1.0);
            sum += add;
            if add.abs() < 1e-16 || k > 200 {
                break;
            }
            k += 1;
            term *= -x / k as Real;
        }
        return sum;
    }

    let exp_mx = (-x).exp();
    let mut f = boys_f0(x);
    if n == 0 {
        return f;
    }
    for k in 0..n {
        f = ((2.0 * k as Real + 1.0) * f - exp_mx) / (2.0 * x);
    }
    f
}

#[inline]
fn erf(x: Real) -> Real {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();

    let p = 0.327_591_1;
    let a1 = 0.254_829_592;
    let a2 = -0.284_496_736;
    let a3 = 1.421_413_741;
    let a4 = -1.453_152_027;
    let a5 = 1.061_405_429;

    let t = 1.0 / (1.0 + p * x);
    let poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
    sign * (1.0 - poly * (-x * x).exp())
}

#[inline]
fn gaussian_product_coeffs(pa: Real, pb: Real, la: usize, lb: usize) -> [Real; MAXL2 + 1] {
    let mut vv = [0.0; MAXL2 + 1];
    let mut vi = [0.0; MAXL + 1];
    let mut vj = [0.0; MAXL + 1];

    vi[la] = 1.0;
    vj[lb] = 1.0;

    overlap::horizontal_shift(pa, la, &mut vi);
    overlap::horizontal_shift(pb, lb, &mut vj);
    overlap::form_product(&vi, &vj, la, lb, &mut vv);

    vv
}

struct AuxHermite {
    tx: usize,
    ty: usize,
    tz: usize,
    nmax: usize,
    pc: [Real; 3],
    p: Real,
    t: Real,
    values: Vec<Real>,
    computed: Vec<bool>,
}

impl AuxHermite {
    fn new(tx: usize, ty: usize, tz: usize, pc: [Real; 3], p: Real) -> Self {
        let nmax = tx + ty + tz;
        let size = (tx + 1) * (ty + 1) * (tz + 1) * (nmax + 1);
        let t = p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
        Self {
            tx,
            ty,
            tz,
            nmax,
            pc,
            p,
            t,
            values: vec![0.0; size],
            computed: vec![false; size],
        }
    }

    #[inline]
    fn idx(&self, tx: usize, ty: usize, tz: usize, n: usize) -> usize {
        (((tx * (self.ty + 1) + ty) * (self.tz + 1) + tz) * (self.nmax + 1)) + n
    }

    fn r(&mut self, tx: usize, ty: usize, tz: usize, n: usize) -> Real {
        if tx > self.tx || ty > self.ty || tz > self.tz || n > self.nmax {
            return 0.0;
        }
        if tx + ty + tz + n > self.nmax {
            return 0.0;
        }

        let idx = self.idx(tx, ty, tz, n);
        if self.computed[idx] {
            return self.values[idx];
        }

        let value = if tx == 0 && ty == 0 && tz == 0 {
            (-2.0 * self.p).powi(n as i32) * boys_function(n, self.t)
        } else if tx > 0 {
            let t1 = if tx > 1 {
                (tx as Real - 1.0) * self.r(tx - 2, ty, tz, n + 1)
            } else {
                0.0
            };
            t1 + self.pc[0] * self.r(tx - 1, ty, tz, n + 1)
        } else if ty > 0 {
            let t1 = if ty > 1 {
                (ty as Real - 1.0) * self.r(tx, ty - 2, tz, n + 1)
            } else {
                0.0
            };
            t1 + self.pc[1] * self.r(tx, ty - 1, tz, n + 1)
        } else {
            let t1 = if tz > 1 {
                (tz as Real - 1.0) * self.r(tx, ty, tz - 2, n + 1)
            } else {
                0.0
            };
            t1 + self.pc[2] * self.r(tx, ty, tz - 1, n + 1)
        };

        self.values[idx] = value;
        self.computed[idx] = true;
        value
    }
}

fn nuclear_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    lj: &[usize; 3],
    li: &[usize; 3],
    pc: [Real; 3],
    p: Real,
    znuc: Real,
) -> Real {
    let tx = li[0] + lj[0];
    let ty = li[1] + lj[1];
    let tz = li[2] + lj[2];

    let ex = gaussian_product_coeffs(rpi[0], rpj[0], li[0], lj[0]);
    let ey = gaussian_product_coeffs(rpi[1], rpj[1], li[1], lj[1]);
    let ez = gaussian_product_coeffs(rpi[2], rpj[2], li[2], lj[2]);

    let mut aux = AuxHermite::new(tx, ty, tz, pc, p);
    let mut sum = 0.0;

    for t in 0..=tx {
        if ex[t] == 0.0 {
            continue;
        }
        for u in 0..=ty {
            if ey[u] == 0.0 {
                continue;
            }
            for v in 0..=tz {
                if ez[v] == 0.0 {
                    continue;
                }
                sum += ex[t] * ey[u] * ez[v] * aux.r(t, u, v, 0);
            }
        }
    }

    -znuc * (2.0 * std::f64::consts::PI / p) * sum
}

fn nuclear_cgto(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    center_i: &[Real; 3],
    intcut: Real,
    znuc: Real,
    r_nuc: &[Real; 3],
) -> Array2<Real> {
    let nao_i = MSAO[cgtoi.angular];
    let nao_j = MSAO[cgtoj.angular];
    let mut nuclear = Array2::zeros((nao_j, nao_i));
    let mut v3d = Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular]));

    for ip in 0..cgtoi.nprim {
        for jp in 0..cgtoj.nprim {
            let ai = cgtoi.exponents[ip];
            let aj = cgtoj.exponents[jp];
            let p = ai + aj;
            let oab = 1.0 / p;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }

            let pre =
                (-est).exp() * (std::f64::consts::PI.powi(3) as Real).sqrt() * oab.sqrt().powi(3);
            let cc = cgtoi.coefficients[ip] * cgtoj.coefficients[jp] * pre;

            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];

            let product_center = [
                center_i[0] + rpi[0],
                center_i[1] + rpi[1],
                center_i[2] + rpi[2],
            ];
            let pc = [
                product_center[0] - r_nuc[0],
                product_center[1] - r_nuc[1],
                product_center[2] - r_nuc[2],
            ];

            for mli in 0..MLAO[cgtoi.angular] {
                for mlj in 0..MLAO[cgtoj.angular] {
                    let lj = [
                        LX[0][mlj + LMAP[cgtoj.angular]],
                        LX[1][mlj + LMAP[cgtoj.angular]],
                        LX[2][mlj + LMAP[cgtoj.angular]],
                    ];
                    let li = [
                        LX[0][mli + LMAP[cgtoi.angular]],
                        LX[1][mli + LMAP[cgtoi.angular]],
                        LX[2][mli + LMAP[cgtoi.angular]],
                    ];

                    v3d[[mlj, mli]] += cc * nuclear_3d(&rpj, &rpi, &lj, &li, pc, p, znuc);
                }
            }
        }
    }

    transform0_nuclear(cgtoj.angular, cgtoi.angular, &v3d, &mut nuclear);
    nuclear
}

pub fn compute_nuclear(basis: &BasisSet, structure: &Structure) -> Result<Array2<Real>> {
    let nao = basis.nao;
    let mut nuclear = Array2::zeros((nao, nao));

    for iat in 0..structure.natoms {
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        let ri = [
            structure.positions[iat].x,
            structure.positions[iat].y,
            structure.positions[iat].z,
        ];

        for jat in 0..structure.natoms {
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let rj = [
                structure.positions[jat].x,
                structure.positions[jat].y,
                structure.positions[jat].z,
            ];

            let vec = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let ish_type = basis.sh2type[ish];
                let ii = basis.iao_sh[ish];

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let jsh_type = basis.sh2type[jsh];
                    let jj = basis.iao_sh[jsh];

                    let cgtoi = &basis.cgtos[local_ish * basis.nsh_id.len() + ish_type][0];
                    let cgtoj = &basis.cgtos[local_jsh * basis.nsh_id.len() + jsh_type][0];

                    for k in 0..structure.natoms {
                        let znuc = structure.elements[k].atomic_number() as Real;
                        let r_nuc = [
                            structure.positions[k].x,
                            structure.positions[k].y,
                            structure.positions[k].z,
                        ];

                        let v =
                            nuclear_cgto(cgtoj, cgtoi, r2, &vec, &ri, basis.intcut, znuc, &r_nuc);

                        let nao_i = MSAO[cgtoi.angular];
                        let nao_j = MSAO[cgtoj.angular];
                        for iao in 0..nao_i {
                            for jao in 0..nao_j {
                                nuclear[[jj + jao, ii + iao]] += v[[jao, iao]];
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(nuclear)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_boys_recurrence_relation() {
        let xs = [0.02, 0.1, 1.0, 3.0, 8.0];
        for &x in &xs {
            for n in 0..8 {
                let fnv = boys_function(n, x);
                let fn1 = boys_function(n + 1, x);
                let lhs = (2.0 * n as Real + 1.0) * fnv;
                let rhs = 2.0 * x * fn1 + (-x).exp();
                assert!(
                    (lhs - rhs).abs() < 1e-10,
                    "n={}, x={}, lhs={}, rhs={}",
                    n,
                    x,
                    lhs,
                    rhs
                );
            }
        }
    }

    #[test]
    fn test_auxiliary_hermite_recurrence_identity() {
        let p = 1.7;
        let pc = [0.3, -0.4, 0.2];
        let mut aux = AuxHermite::new(4, 3, 2, pc, p);

        let lhs = aux.r(3, 1, 0, 0);
        let rhs = 2.0 * aux.r(1, 1, 0, 1) + pc[0] * aux.r(2, 1, 0, 1);
        assert!((lhs - rhs).abs() < 1e-12, "lhs={}, rhs={}", lhs, rhs);

        let lhs_y = aux.r(0, 2, 1, 0);
        let rhs_y = aux.r(0, 0, 1, 1) + pc[1] * aux.r(0, 1, 1, 1);
        assert!(
            (lhs_y - rhs_y).abs() < 1e-12,
            "lhs={}, rhs={}",
            lhs_y,
            rhs_y
        );
    }

    #[test]
    fn test_nuclear_ss_matches_closed_form() {
        let ai = 0.8;
        let aj = 1.1;
        let p = ai + aj;
        let znuc = 6.0;

        let a = [0.2, -0.1, 0.5];
        let b = [-0.4, 0.3, 0.0];
        let c = [0.7, -0.2, 0.1];

        let vec = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let rpi = [-vec[0] * aj / p, -vec[1] * aj / p, -vec[2] * aj / p];
        let rpj = [vec[0] * ai / p, vec[1] * ai / p, vec[2] * ai / p];

        let p_center = [a[0] + rpi[0], a[1] + rpi[1], a[2] + rpi[2]];
        let pc = [p_center[0] - c[0], p_center[1] - c[1], p_center[2] - c[2]];

        let li = [0, 0, 0];
        let lj = [0, 0, 0];

        let v = nuclear_3d(&rpj, &rpi, &lj, &li, pc, p, znuc);

        let t = p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
        let expected = -znuc * (2.0 * std::f64::consts::PI / p) * boys_function(0, t);

        assert!(
            (v - expected).abs() < 1e-12,
            "v={}, expected={}",
            v,
            expected
        );
    }

    #[test]
    fn test_nuclear_symmetry_swap_centers() {
        let ai = 0.7;
        let aj = 1.3;
        let p = ai + aj;
        let znuc = 1.0;

        let a = [0.3, -0.2, 0.4];
        let b = [-0.5, 0.1, -0.3];
        let c = [0.2, 0.2, 0.2];

        let vec = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let rpi = [-vec[0] * aj / p, -vec[1] * aj / p, -vec[2] * aj / p];
        let rpj = [vec[0] * ai / p, vec[1] * ai / p, vec[2] * ai / p];

        let p_center = [a[0] + rpi[0], a[1] + rpi[1], a[2] + rpi[2]];
        let pc = [p_center[0] - c[0], p_center[1] - c[1], p_center[2] - c[2]];

        let li = [1, 0, 0];
        let lj = [0, 1, 1];

        let vab = nuclear_3d(&rpj, &rpi, &lj, &li, pc, p, znuc);
        let vba = nuclear_3d(&rpi, &rpj, &li, &lj, pc, p, znuc);

        assert!((vab - vba).abs() < 1e-12, "vab={}, vba={}", vab, vba);
    }
}
