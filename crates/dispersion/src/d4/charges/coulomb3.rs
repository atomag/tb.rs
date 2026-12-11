//! Exact analytical streaming 0D Gaussian and 3D Ewald 1st/2nd/3rd directional
//! derivatives of the EEQ2019 Coulomb matrix `A(R)`.
//!
//! Conventions match `charges.rs` (`gaussian_coulomb_kernel`) and
//! `charges/periodic.rs` (`ewald`, `fill_coulomb_matrix`, `contract_coulomb_derivatives`):
//! - 0D (`PeriodicBoundary::None`): `A_{ij} = erf(gamma_{ij} r) / r` for `i != j` (`r >= 1e-10`),
//!   with `gamma_{ij} = 1 / sqrt(rad_i^2 + rad_j^2)`.
//! - 3D (`PeriodicBoundary::Bulk`):
//!   - Real space: `sum_T (erfc(alpha r) - erfc(gamma_{ij} r)) / r` over direct Ewald images
//!     (`1e-12 < r <= direct_radius`). Only `i != j` depends on atomic displacements.
//!   - Reciprocal space: `sum_{G in G_+} w_G cos(G . (r_i - r_j))` evaluated in `O(N * N_G * L)`
//!     via complex atomic structure factors reusing the cached `Ewald::reciprocal_terms` and
//!     `Ewald::phases` with zero trig calls or reciprocal-lattice rebuilds.

use std::f64::consts::FRAC_2_SQRT_PI;

use mctc::io::PeriodicBoundary;
use nalgebra::DMatrix;

use super::{get_eeq_rad, periodic, Eeq2019State};

/// Minimal complex scalar for `O(N * N_G * L)` reciprocal-space structure factors.
#[derive(Clone, Copy, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn mul_i(self) -> Self {
        Self {
            re: -self.im,
            im: self.re,
        }
    }

    #[inline]
    fn re_mul_conj(self, other: Self) -> f64 {
        self.re * other.re + self.im * other.im
    }

    #[inline]
    fn add_scaled(&mut self, scale: f64, rhs: Self) {
        self.re += scale * rhs.re;
        self.im += scale * rhs.im;
    }
}

/// Exact radial derivatives `phi_k = d^k / ds^k [erf(c * r) / r]` wrt `s = r^2 / 2` for `k = 1, 2, 3`.
///
/// Uses a convergent Taylor series for `c * r < 0.5` to avoid `O(x^6)` cancellation near `x = 0`,
/// and the closed-form recurrence for `c * r >= 0.5`.
#[inline]
pub(crate) fn phi_erf_123(r: f64, c: f64) -> (f64, f64, f64) {
    let x = c * r;
    let c2 = c * c;
    if x < 0.5 {
        let mx2 = -(x * x);
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let mut term = 1.0;
        for n in 0..16 {
            let two_n = (2 * n) as f64;
            s1 += term / (two_n + 3.0);
            s2 += term / (two_n + 5.0);
            s3 += term / (two_n + 7.0);
            term *= mx2 / ((n + 1) as f64);
            if term.abs() < 1.0e-18 {
                break;
            }
        }
        let pref = FRAC_2_SQRT_PI * c;
        let m2c2 = -2.0 * c2;
        let m2c2_2 = m2c2 * m2c2;
        let p1 = pref * m2c2 * s1;
        let p2 = pref * m2c2_2 * s2;
        let p3 = pref * (m2c2_2 * m2c2) * s3;
        (p1, p2, p3)
    } else {
        let inv_r2 = 1.0 / (r * r);
        let f0 = libm::erf(x) / r;
        let a0 = FRAC_2_SQRT_PI * c * (-(x * x)).exp();
        let p1 = (a0 - f0) * inv_r2;
        let p2 = (-3.0 * p1 - 2.0 * c2 * a0) * inv_r2;
        let p3 = (-5.0 * p2 + 4.0 * c2 * c2 * a0) * inv_r2;
        (p1, p2, p3)
    }
}

/// Exact radial derivatives `phi_k = d^k / ds^k [erfc(c * r) / r]` wrt `s = r^2 / 2` for `k = 1, 2, 3`.
#[inline]
pub(crate) fn phi_erfc_123(r: f64, c: f64) -> (f64, f64, f64) {
    let x = c * r;
    let c2 = c * c;
    let inv_r2 = 1.0 / (r * r);
    let b0 = libm::erfc(x) / r;
    let a0 = FRAC_2_SQRT_PI * c * (-(x * x)).exp();
    let p1 = -(b0 + a0) * inv_r2;
    let p2 = (-3.0 * p1 + 2.0 * c2 * a0) * inv_r2;
    let p3 = (-5.0 * p2 - 4.0 * c2 * c2 * a0) * inv_r2;
    (p1, p2, p3)
}

/// Exact radial derivatives wrt `s = r^2 / 2` of `(erfc(alpha * r) - erfc(gamma * r)) / r`.
#[inline]
pub(crate) fn phi_ewald_direct_123(r: f64, alpha: f64, gamma: f64) -> (f64, f64, f64) {
    if (alpha * r).min(gamma * r) < 0.5 {
        let (g1, g2, g3) = phi_erf_123(r, gamma);
        let (a1, a2, a3) = phi_erf_123(r, alpha);
        (g1 - a1, g2 - a2, g3 - a3)
    } else {
        let (a1, a2, a3) = phi_erfc_123(r, alpha);
        let (g1, g2, g3) = phi_erfc_123(r, gamma);
        (a1 - g1, a2 - g2, a3 - g3)
    }
}

#[inline]
fn accumulate_m3(m: &mut [f64; 6], r: [f64; 3], du: [f64; 3], phi2: f64, phi3: f64) {
    let ru = r[0] * du[0] + r[1] * du[1] + r[2] * du[2];
    let c_rr = phi3 * ru;
    let c_id = phi2 * ru;
    // Symmetric 3x3 stored as [m00, m01, m02, m11, m12, m22]:
    // M_ab = c_rr * r_a * r_b + phi2 * (du_a * r_b + r_a * du_b) + c_id * delta_ab
    m[0] += c_rr * r[0] * r[0] + 2.0 * phi2 * du[0] * r[0] + c_id;
    m[1] += c_rr * r[0] * r[1] + phi2 * (du[0] * r[1] + r[0] * du[1]);
    m[2] += c_rr * r[0] * r[2] + phi2 * (du[0] * r[2] + r[0] * du[2]);
    m[3] += c_rr * r[1] * r[1] + 2.0 * phi2 * du[1] * r[1] + c_id;
    m[4] += c_rr * r[1] * r[2] + phi2 * (du[1] * r[2] + r[1] * du[2]);
    m[5] += c_rr * r[2] * r[2] + 2.0 * phi2 * du[2] * r[2] + c_id;
}

#[inline]
fn apply_m3(m: &[f64; 6], dv: [f64; 3]) -> [f64; 3] {
    [
        m[0] * dv[0] + m[1] * dv[1] + m[2] * dv[2],
        m[1] * dv[0] + m[3] * dv[1] + m[4] * dv[2],
        m[2] * dv[0] + m[4] * dv[1] + m[5] * dv[2],
    ]
}

fn validate_ewald_cache(ewald: &periodic::Ewald, nat: usize) -> Result<(), String> {
    if ewald.positions.len() != nat
        || ewald.radii.len() != nat
        || ewald.phases.len() != ewald.reciprocal_terms.len() * nat
    {
        return Err("inconsistent cached 3D Ewald state for EEQ Coulomb derivatives".into());
    }
    Ok(())
}

fn validate_disp(name: &str, u: &[[f64; 3]], nat: usize) -> Result<(), String> {
    if u.len() != nat {
        return Err(format!(
            "EEQ Coulomb derivative displacement `{name}` length {} != natoms {nat}",
            u.len()
        ));
    }
    if u.iter().any(|v| v.iter().any(|x| !x.is_finite())) {
        return Err(format!(
            "EEQ Coulomb derivative displacement `{name}` contains nonfinite entries"
        ));
    }
    Ok(())
}

fn validate_vec(name: &str, v: &[f64], nat: usize) -> Result<(), String> {
    if v.len() != nat {
        return Err(format!(
            "EEQ Coulomb derivative vector `{name}` length {} != natoms {nat}",
            v.len()
        ));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(format!(
            "EEQ Coulomb derivative vector `{name}` contains nonfinite entries"
        ));
    }
    Ok(())
}

fn validate_out_grads(out_grads: &[Vec<[f64; 3]>], nat: usize, ncols: usize) -> Result<(), String> {
    if out_grads.len() != ncols {
        return Err(format!(
            "EEQ Coulomb derivative `out_grads` length {} != batch size {ncols}",
            out_grads.len()
        ));
    }
    for (l, g) in out_grads.iter().enumerate() {
        if g.len() != nat {
            return Err(format!(
                "EEQ Coulomb derivative `out_grads[{l}]` length {} != natoms {nat}",
                g.len()
            ));
        }
    }
    Ok(())
}

fn validate_v_list(v_list: &[&[[f64; 3]]], nat: usize, ncols: usize) -> Result<(), String> {
    if v_list.len() != ncols {
        return Err(format!(
            "EEQ Coulomb derivative `v_list` length {} != batch size {ncols}",
            v_list.len()
        ));
    }
    for (l, v) in v_list.iter().enumerate() {
        if v.len() != nat {
            return Err(format!(
                "EEQ Coulomb derivative `v_list[{l}]` length {} != natoms {nat}",
                v.len()
            ));
        }
        if v.iter().any(|row| row.iter().any(|x| !x.is_finite())) {
            return Err(format!(
                "EEQ Coulomb derivative `v_list[{l}]` contains nonfinite entries"
            ));
        }
    }
    Ok(())
}

/// Accumulate `∇_R (z^T (∂_u ∂_{v_l} A) q)` for shared `u`, shared `(z, q)`, and `v_list[l]`
/// (`l = 0..L`) into `out_grads[l]`.
///
/// Hoists pair weights `wij = z_i q_j + z_j q_i` in direct space (skipping zero-weight and
/// zero-`du` pairs before visiting Ewald images, and scaling `M_ij(u)` once across `l`) and
/// hoists the 4 `l`-independent structure factors `(z0, zu, q0, qu)` outside the `l` loop in
/// 3D reciprocal space.
pub(crate) fn coulomb_grad3_shared_left_shared_zq(
    eeq: &Eeq2019State,
    u: &[[f64; 3]],
    v_list: &[&[[f64; 3]]],
    z: &[f64],
    q: &[f64],
    out_grads: &mut [Vec<[f64; 3]>],
) -> Result<(), String> {
    let structure = eeq.structure();
    let nat = structure.natoms;
    let n_right = v_list.len();
    validate_disp("u", u, nat)?;
    validate_v_list(v_list, nat, n_right)?;
    validate_vec("z", z, nat)?;
    validate_vec("q", q, nat)?;
    validate_out_grads(out_grads, nat, n_right)?;

    if n_right == 0 || nat <= 1 {
        return Ok(());
    }

    match structure.periodic {
        PeriodicBoundary::None => {
            for i in 0..nat {
                let ri = get_eeq_rad(structure.elements[i].atomic_number());
                let ri2 = ri * ri;
                let pi = structure.positions[i];
                let ui = u[i];
                let zi = z[i];
                let qi = q[i];
                for j in 0..i {
                    let wij = zi * q[j] + z[j] * qi;
                    if wij == 0.0 {
                        continue;
                    }
                    let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                    if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                        continue;
                    }
                    let r_vec = pi - structure.positions[j];
                    let r = r_vec.norm();
                    if r < 1.0e-10 {
                        continue;
                    }
                    let rj = get_eeq_rad(structure.elements[j].atomic_number());
                    let gamma = 1.0 / (ri2 + rj * rj).sqrt();
                    let (_, phi2, phi3) = phi_erf_123(r, gamma);
                    let mut m = [0.0_f64; 6];
                    accumulate_m3(&mut m, [r_vec.x, r_vec.y, r_vec.z], du, phi2, phi3);
                    for entry in &mut m {
                        *entry *= wij;
                    }
                    for (l, out_l) in out_grads.iter_mut().enumerate() {
                        let vl = v_list[l];
                        let dv = [
                            vl[i][0] - vl[j][0],
                            vl[i][1] - vl[j][1],
                            vl[i][2] - vl[j][2],
                        ];
                        if dv[0] == 0.0 && dv[1] == 0.0 && dv[2] == 0.0 {
                            continue;
                        }
                        let g3 = apply_m3(&m, dv);
                        for axis in 0..3 {
                            out_l[i][axis] += g3[axis];
                            out_l[j][axis] -= g3[axis];
                        }
                    }
                }
            }
            Ok(())
        }
        PeriodicBoundary::Bulk => {
            let ewald = eeq
                .ewald_ref()
                .ok_or_else(|| "missing 3D Ewald state for periodic EEQ Coulomb".to_string())?;
            validate_ewald_cache(ewald, nat)?;

            // 1. Direct-space: hoist wij and skip zero-weight / zero-du pairs before image visit.
            for i in 0..nat {
                let ri2 = ewald.radii[i] * ewald.radii[i];
                let ui = u[i];
                let zi = z[i];
                let qi = q[i];
                for j in 0..i {
                    let wij = zi * q[j] + z[j] * qi;
                    if wij == 0.0 {
                        continue;
                    }
                    let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                    if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                        continue;
                    }
                    let disp = ewald.positions[j] - ewald.positions[i];
                    let gamma = 1.0 / (ri2 + ewald.radii[j] * ewald.radii[j]).sqrt();
                    let mut m = [0.0_f64; 6];
                    periodic::visit_direct_images_indexed(ewald, disp, |_, vec_img, r| {
                        let r_vec = -vec_img;
                        let (_, phi2, phi3) = phi_ewald_direct_123(r, ewald.alpha, gamma);
                        accumulate_m3(&mut m, [r_vec.x, r_vec.y, r_vec.z], du, phi2, phi3);
                    })
                    .ok_or_else(|| "failed to enumerate direct Ewald images".to_string())?;
                    for entry in &mut m {
                        *entry *= wij;
                    }
                    for (l, out_l) in out_grads.iter_mut().enumerate() {
                        let vl = v_list[l];
                        let dv = [
                            vl[i][0] - vl[j][0],
                            vl[i][1] - vl[j][1],
                            vl[i][2] - vl[j][2],
                        ];
                        if dv[0] == 0.0 && dv[1] == 0.0 && dv[2] == 0.0 {
                            continue;
                        }
                        let g3 = apply_m3(&m, dv);
                        for axis in 0..3 {
                            out_l[i][axis] += g3[axis];
                            out_l[j][axis] -= g3[axis];
                        }
                    }
                }
            }

            // 2. Reciprocal-space: hoist l-independent (z0, zu, q0, qu) and per-atom beta coefficient
            //    outside `for l in 0..n_right`, reusing cached Ewald phases.
            let mut alpha = vec![0.0_f64; nat];
            let mut b_coeff = vec![0.0_f64; nat];
            let mut beta = vec![0.0_f64; nat];
            for (k, &(g, w)) in ewald.reciprocal_terms.iter().enumerate() {
                let phase_row = &ewald.phases[k * nat..(k + 1) * nat];
                let mut z0 = C64::default();
                let mut zu = C64::default();
                let mut q0 = C64::default();
                let mut qu = C64::default();
                for i in 0..nat {
                    let ai = g.x * u[i][0] + g.y * u[i][1] + g.z * u[i][2];
                    alpha[i] = ai;
                    let [c, s] = phase_row[i];
                    let ei = C64::new(c, s);
                    let iei = ei.mul_i();
                    let zi = z[i];
                    let qi = q[i];
                    z0.add_scaled(zi, ei);
                    zu.add_scaled(zi * ai, iei);
                    q0.add_scaled(qi, ei);
                    qu.add_scaled(qi * ai, iei);
                }
                for a in 0..nat {
                    let [c, s] = phase_row[a];
                    let ea = C64::new(c, s);
                    let iea = ea.mul_i();
                    let aa = alpha[a];
                    let za = z[a];
                    let qa = q[a];
                    b_coeff[a] = -(aa * (za * iea.re_mul_conj(q0) + qa * iea.re_mul_conj(z0))
                        + (za * ea.re_mul_conj(qu) + qa * ea.re_mul_conj(zu)));
                }
                for (l, out_l) in out_grads.iter_mut().enumerate() {
                    let vl = v_list[l];
                    let mut zv = C64::default();
                    let mut zuv = C64::default();
                    let mut qv = C64::default();
                    let mut quv = C64::default();
                    for i in 0..nat {
                        let bi = g.x * vl[i][0] + g.y * vl[i][1] + g.z * vl[i][2];
                        beta[i] = bi;
                        let ai = alpha[i];
                        let [c, s] = phase_row[i];
                        let ei = C64::new(c, s);
                        let iei = ei.mul_i();
                        let zi = z[i];
                        let qi = q[i];
                        zv.add_scaled(zi * bi, iei);
                        zuv.add_scaled(-zi * ai * bi, ei);
                        qv.add_scaled(qi * bi, iei);
                        quv.add_scaled(-qi * ai * bi, ei);
                    }
                    for a in 0..nat {
                        let [c, s] = phase_row[a];
                        let ea = C64::new(c, s);
                        let iea = ea.mul_i();
                        let aa = alpha[a];
                        let za = z[a];
                        let qa = q[a];
                        let coeff = w
                            * (beta[a] * b_coeff[a]
                                - aa * (za * ea.re_mul_conj(qv) + qa * ea.re_mul_conj(zv))
                                + (za * iea.re_mul_conj(quv) + qa * iea.re_mul_conj(zuv)));
                        out_l[a][0] += coeff * g.x;
                        out_l[a][1] += coeff * g.y;
                        out_l[a][2] += coeff * g.z;
                    }
                }
            }
            Ok(())
        }
        _ => Err("unsupported periodic boundary for EEQ Coulomb derivatives".into()),
    }
}

/// Packed upper-triangular index for `0 <= i < j < nat` in row-major `(i, j)` order
/// (`for i in 0..nat { for j in (i + 1)..nat { ... } }`).
#[inline]
pub(crate) fn coulomb_psi3_pair_index(nat: usize, i: usize, j: usize) -> usize {
    debug_assert!(i < j && j < nat);
    i * (2 * nat - i - 1) / 2 + (j - i - 1)
}

/// Build packed symmetric 3rd-order Coulomb derivative tensor `T_{ij}` (`0 <= i < j < nat`),
/// stored in row-major upper-triangular order (`for i in 0..nat { for j in (i + 1)..nat }`,
/// index `i * (2 * nat - i - 1) / 2 + (j - i - 1)`),
/// where `T_{ij}[k]` is `∂_{r_j, a} ∂_{r_j, b} ∂_{r_j, c} A_{ij}` in the 10-component
/// Voigt order `[xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz]`.
/// By odd parity `T_{ji} = -T_{ij}`, and `T` is symmetric in `(a, b, c)`.
/// Storage is `80 * nat * (nat - 1) / 2` bytes (~0.16 MB at N=64, ~2.6 MB at N=256).
pub(crate) fn build_coulomb_psi3_table(eeq: &Eeq2019State) -> Result<Vec<[f64; 10]>, String> {
    let structure = eeq.structure();
    let nat = structure.natoms;
    let n_pairs = nat.saturating_mul(nat.saturating_sub(1)) / 2;
    let mut table = vec![[0.0_f64; 10]; n_pairs];
    if nat <= 1 {
        return Ok(table);
    }

    #[inline]
    fn add_radial_psi3(acc: &mut [f64; 10], dx: f64, dy: f64, dz: f64, phi2: f64, phi3: f64) {
        let p3_dx = phi3 * dx;
        let p3_dy = phi3 * dy;
        let p3_dz = phi3 * dz;
        let dx2 = dx * dx;
        let dy2 = dy * dy;
        let dz2 = dz * dz;
        acc[0] += p3_dx * dx2 + 3.0 * phi2 * dx; // xxx
        acc[1] += p3_dy * dx2 + phi2 * dy; // xxy
        acc[2] += p3_dz * dx2 + phi2 * dz; // xxz
        acc[3] += p3_dx * dy2 + phi2 * dx; // xyy
        acc[4] += p3_dx * dy * dz; // xyz
        acc[5] += p3_dx * dz2 + phi2 * dx; // xzz
        acc[6] += p3_dy * dy2 + 3.0 * phi2 * dy; // yyy
        acc[7] += p3_dz * dy2 + phi2 * dz; // yyz
        acc[8] += p3_dy * dz2 + phi2 * dy; // yzz
        acc[9] += p3_dz * dz2 + 3.0 * phi2 * dz; // zzz
    }

    match structure.periodic {
        PeriodicBoundary::None => {
            let mut idx = 0;
            for i in 0..nat {
                let ri = get_eeq_rad(structure.elements[i].atomic_number());
                let ri2 = ri * ri;
                let pi = structure.positions[i];
                for j in (i + 1)..nat {
                    let d = structure.positions[j] - pi;
                    let r = d.norm();
                    if r >= 1.0e-10 {
                        let rj = get_eeq_rad(structure.elements[j].atomic_number());
                        let gamma = 1.0 / (ri2 + rj * rj).sqrt();
                        let (_, phi2, phi3) = phi_erf_123(r, gamma);
                        add_radial_psi3(&mut table[idx], d.x, d.y, d.z, phi2, phi3);
                    }
                    idx += 1;
                }
            }
            Ok(table)
        }
        PeriodicBoundary::Bulk => {
            let ewald = eeq
                .ewald_ref()
                .ok_or_else(|| "missing 3D Ewald state for periodic EEQ Coulomb".to_string())?;
            validate_ewald_cache(ewald, nat)?;

            // 1. Direct-space Ewald pair sums (parallelized for nat >= 48).
            let eval_direct_pair = |i: usize, j: usize| -> Result<[f64; 10], String> {
                let disp = ewald.positions[j] - ewald.positions[i];
                let gamma = 1.0
                    / (ewald.radii[i] * ewald.radii[i] + ewald.radii[j] * ewald.radii[j]).sqrt();
                let mut acc = [0.0_f64; 10];
                periodic::visit_direct_images_indexed(ewald, disp, |_, vec_img, r| {
                    let (_, phi2, phi3) = phi_ewald_direct_123(r, ewald.alpha, gamma);
                    add_radial_psi3(&mut acc, vec_img.x, vec_img.y, vec_img.z, phi2, phi3);
                })
                .ok_or_else(|| "failed to enumerate direct Ewald images".to_string())?;
                Ok(acc)
            };

            let n_threads = periodic::ewald_worker_count(nat, 48);

            if n_threads <= 1 {
                let mut idx = 0;
                for i in 0..nat {
                    for j in (i + 1)..nat {
                        table[idx] = eval_direct_pair(i, j)?;
                        idx += 1;
                    }
                }
            } else {
                let chunk_size = n_pairs.div_ceil(n_threads);
                let results: Vec<Result<(), String>> = std::thread::scope(|s| {
                    let handles: Vec<_> = table
                        .chunks_mut(chunk_size)
                        .enumerate()
                        .map(|(chunk_idx, out_chunk)| {
                            let start_idx = chunk_idx * chunk_size;
                            let eval_direct_pair = &eval_direct_pair;
                            s.spawn(move || -> Result<(), String> {
                                let mut rem = start_idx;
                                let mut i = 0;
                                while rem >= nat - 1 - i {
                                    rem -= nat - 1 - i;
                                    i += 1;
                                }
                                let mut j = i + 1 + rem;
                                for slot in out_chunk.iter_mut() {
                                    *slot = eval_direct_pair(i, j)?;
                                    j += 1;
                                    if j == nat {
                                        i += 1;
                                        j = i + 1;
                                    }
                                }
                                Ok(())
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join().unwrap_or_else(|_| {
                                Err("direct psi3 worker thread panicked".into())
                            })
                        })
                        .collect()
                });
                for res in results {
                    res?;
                }
            }

            // 2. Reciprocal-space contribution via SIMD GEMM reusing cached Ewald phases:
            //    T_{ij}^{rec}[m] = sum_k w_k G_k^{⊗3}[m] (c_{k,i} s_{k,j} - s_{k,i} c_{k,j})
            //                    = (C^T W^{(m)})_{i,j} - (C^T W^{(m)})_{j,i}
            //    where W^{(m)}_{k,j} = (w_k G_k^{⊗3}[m]) s_{k,j}.
            let ng = ewald.reciprocal_terms.len();
            if ng > 0 {
                // Pre-extract both C and S in column-major (ng x nat) layout once so scaling
                // each column j by g3_weights[k] is a unit-stride sequential pass.
                let mut c_mat = DMatrix::<f64>::zeros(ng, nat);
                let mut s_mat = DMatrix::<f64>::zeros(ng, nat);
                {
                    let c_data = c_mat.as_mut_slice();
                    let s_data = s_mat.as_mut_slice();
                    for k in 0..ng {
                        let phase_row = &ewald.phases[k * nat..(k + 1) * nat];
                        for j in 0..nat {
                            let [c, s] = phase_row[j];
                            c_data[j * ng + k] = c;
                            s_data[j * ng + k] = s;
                        }
                    }
                }

                let compute_voigt_prod =
                    |m: usize,
                     g3_weights: &mut [f64],
                     w_mat: &mut DMatrix<f64>,
                     prod: &mut DMatrix<f64>| {
                        for (k, &(g, w)) in ewald.reciprocal_terms.iter().enumerate() {
                            let gm = match m {
                                0 => g.x * g.x * g.x,
                                1 => g.x * g.x * g.y,
                                2 => g.x * g.x * g.z,
                                3 => g.x * g.y * g.y,
                                4 => g.x * g.y * g.z,
                                5 => g.x * g.z * g.z,
                                6 => g.y * g.y * g.y,
                                7 => g.y * g.y * g.z,
                                8 => g.y * g.z * g.z,
                                _ => g.z * g.z * g.z,
                            };
                            g3_weights[k] = w * gm;
                        }
                        let s_data = s_mat.as_slice();
                        let w_data = w_mat.as_mut_slice();
                        for j in 0..nat {
                            let s_col = &s_data[j * ng..(j + 1) * ng];
                            let w_col = &mut w_data[j * ng..(j + 1) * ng];
                            for k in 0..ng {
                                w_col[k] = g3_weights[k] * s_col[k];
                            }
                        }
                        c_mat.tr_mul_to(w_mat, prod);
                    };

                let workers = periodic::ewald_worker_count(ng.saturating_mul(nat), 2048).min(10);
                if workers <= 1 {
                    let mut w_mat = DMatrix::<f64>::zeros(ng, nat);
                    let mut prod = DMatrix::<f64>::zeros(nat, nat);
                    let mut g3_weights = vec![0.0_f64; ng];
                    for m in 0..10 {
                        compute_voigt_prod(m, &mut g3_weights, &mut w_mat, &mut prod);
                        let mut idx = 0;
                        for i in 0..nat {
                            for j in (i + 1)..nat {
                                table[idx][m] += prod[(i, j)] - prod[(j, i)];
                                idx += 1;
                            }
                        }
                    }
                } else {
                    let partial_components: Vec<Result<Vec<(usize, Vec<f64>)>, String>> =
                        std::thread::scope(|s| {
                            let handles: Vec<_> = (0..workers)
                                .map(|worker_id| {
                                    let compute_voigt_prod = &compute_voigt_prod;
                                    s.spawn(move || {
                                        let mut w_mat = DMatrix::<f64>::zeros(ng, nat);
                                        let mut prod = DMatrix::<f64>::zeros(nat, nat);
                                        let mut g3_weights = vec![0.0_f64; ng];
                                        let mut out = Vec::new();
                                        for m in (worker_id..10).step_by(workers) {
                                            compute_voigt_prod(
                                                m,
                                                &mut g3_weights,
                                                &mut w_mat,
                                                &mut prod,
                                            );
                                            let mut upper = Vec::with_capacity(n_pairs);
                                            for i in 0..nat {
                                                for j in (i + 1)..nat {
                                                    upper.push(prod[(i, j)] - prod[(j, i)]);
                                                }
                                            }
                                            out.push((m, upper));
                                        }
                                        Ok(out)
                                    })
                                })
                                .collect();
                            handles
                                .into_iter()
                                .map(|h| {
                                    h.join().unwrap_or_else(|_| {
                                        Err("reciprocal psi3 worker thread panicked".into())
                                    })
                                })
                                .collect()
                        });
                    for batch in partial_components {
                        for (m, upper) in batch? {
                            for (slot, val) in table.iter_mut().zip(upper) {
                                slot[m] += val;
                            }
                        }
                    }
                }
            }
            Ok(table)
        }
        _ => Err("unsupported periodic boundary for EEQ Coulomb derivatives".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d4::charges::eeq2019_system;
    use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::{Matrix3, Point3, Vector3};

    fn validate_mat(name: &str, m: &DMatrix<f64>, nat: usize, ncols: usize) -> Result<(), String> {
        if m.nrows() != nat || m.ncols() != ncols {
            return Err(format!(
                "EEQ Coulomb derivative matrix `{name}` shape ({}, {}) != ({nat}, {ncols})",
                m.nrows(),
                m.ncols()
            ));
        }
        if m.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "EEQ Coulomb derivative matrix `{name}` contains nonfinite entries"
            ));
        }
        Ok(())
    }

    /// Apply `(∂_u A) q` for each column of `q_cols` (shape `(nat, L)`), returning shape `(nat, L)`.
    /// `u` has length `nat` (in Bohr).
    fn coulomb_first_apply_batch(
        eeq: &Eeq2019State,
        u: &[[f64; 3]],
        q_cols: &DMatrix<f64>,
    ) -> Result<DMatrix<f64>, String> {
        let structure = eeq.structure();
        let nat = structure.natoms;
        let ncols = q_cols.ncols();
        validate_disp("u", u, nat)?;
        validate_mat("q_cols", q_cols, nat, ncols)?;

        let mut out = DMatrix::<f64>::zeros(nat, ncols);
        if ncols == 0 || nat <= 1 {
            return Ok(out);
        }

        match structure.periodic {
            PeriodicBoundary::None => {
                for i in 0..nat {
                    let ri = get_eeq_rad(structure.elements[i].atomic_number());
                    let ri2 = ri * ri;
                    let pi = structure.positions[i];
                    let ui = u[i];
                    for j in 0..i {
                        let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                        if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                            continue;
                        }
                        let r_vec = pi - structure.positions[j];
                        let r = r_vec.norm();
                        if r < 1.0e-10 {
                            continue;
                        }
                        let rj = get_eeq_rad(structure.elements[j].atomic_number());
                        let gamma = 1.0 / (ri2 + rj * rj).sqrt();
                        let (phi1, _, _) = phi_erf_123(r, gamma);
                        let d1 = phi1 * (r_vec.x * du[0] + r_vec.y * du[1] + r_vec.z * du[2]);
                        for l in 0..ncols {
                            out[(i, l)] += d1 * q_cols[(j, l)];
                            out[(j, l)] += d1 * q_cols[(i, l)];
                        }
                    }
                }
                Ok(out)
            }
            PeriodicBoundary::Bulk => {
                let ewald = eeq
                    .ewald_ref()
                    .ok_or_else(|| "missing 3D Ewald state for periodic EEQ Coulomb".to_string())?;
                validate_ewald_cache(ewald, nat)?;

                // 1. Direct-space pair sum (only i != j depends on atomic displacements).
                for i in 0..nat {
                    let ri2 = ewald.radii[i] * ewald.radii[i];
                    let ui = u[i];
                    for j in 0..i {
                        let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                        if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                            continue;
                        }
                        let disp = ewald.positions[j] - ewald.positions[i];
                        let gamma = 1.0 / (ri2 + ewald.radii[j] * ewald.radii[j]).sqrt();
                        let mut d1_sum = 0.0;
                        periodic::visit_direct_images_indexed(ewald, disp, |_, vec_img, r| {
                            let r_vec = -vec_img;
                            let (phi1, _, _) = phi_ewald_direct_123(r, ewald.alpha, gamma);
                            d1_sum += phi1 * (r_vec.x * du[0] + r_vec.y * du[1] + r_vec.z * du[2]);
                        })
                        .ok_or_else(|| "failed to enumerate direct Ewald images".to_string())?;
                        for l in 0..ncols {
                            out[(i, l)] += d1_sum * q_cols[(j, l)];
                            out[(j, l)] += d1_sum * q_cols[(i, l)];
                        }
                    }
                }

                // 2. Reciprocal-space O(N * N_G * L) structure-factor contraction reusing cached phases.
                let mut alpha = vec![0.0_f64; nat];
                for (k, &(g, w)) in ewald.reciprocal_terms.iter().enumerate() {
                    let phase_row = &ewald.phases[k * nat..(k + 1) * nat];
                    for i in 0..nat {
                        alpha[i] = g.x * u[i][0] + g.y * u[i][1] + g.z * u[i][2];
                    }
                    for l in 0..ncols {
                        let mut q0 = C64::default();
                        let mut qu = C64::default();
                        for j in 0..nat {
                            let qj = q_cols[(j, l)];
                            let [c, s] = phase_row[j];
                            let ej = C64::new(c, s);
                            q0.add_scaled(qj, ej);
                            qu.add_scaled(qj * alpha[j], ej.mul_i());
                        }
                        for i in 0..nat {
                            let [c, s] = phase_row[i];
                            let ei = C64::new(c, s);
                            let iei = ei.mul_i();
                            let val = w * (alpha[i] * iei.re_mul_conj(q0) + ei.re_mul_conj(qu));
                            out[(i, l)] += val;
                        }
                    }
                }
                Ok(out)
            }
            _ => Err("unsupported periodic boundary for EEQ Coulomb derivatives".into()),
        }
    }

    /// Apply `(∂_u ∂_v A) q_cols` for one shared `u` and `L` pairs `(v_l, q_l)` where
    /// `v_list` has length `L` (each `&[[f64; 3]]` of len `nat`) and `q_cols` has shape `(nat, L)`.
    /// Computes all pair/Ewald radial & k-space tables ONCE per shared `u` across the batch!
    fn coulomb_second_apply_shared_left(
        eeq: &Eeq2019State,
        u: &[[f64; 3]],
        v_list: &[&[[f64; 3]]],
        q_cols: &DMatrix<f64>,
    ) -> Result<DMatrix<f64>, String> {
        let structure = eeq.structure();
        let nat = structure.natoms;
        let ncols = q_cols.ncols();
        validate_disp("u", u, nat)?;
        validate_v_list(v_list, nat, ncols)?;
        validate_mat("q_cols", q_cols, nat, ncols)?;

        let mut out = DMatrix::<f64>::zeros(nat, ncols);
        if ncols == 0 || nat <= 1 {
            return Ok(out);
        }

        match structure.periodic {
            PeriodicBoundary::None => {
                for i in 0..nat {
                    let ri = get_eeq_rad(structure.elements[i].atomic_number());
                    let ri2 = ri * ri;
                    let pi = structure.positions[i];
                    let ui = u[i];
                    for j in 0..i {
                        let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                        if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                            continue;
                        }
                        let r_vec = pi - structure.positions[j];
                        let r = r_vec.norm();
                        if r < 1.0e-10 {
                            continue;
                        }
                        let rj = get_eeq_rad(structure.elements[j].atomic_number());
                        let gamma = 1.0 / (ri2 + rj * rj).sqrt();
                        let (phi1, phi2, _) = phi_erf_123(r, gamma);
                        let ru = r_vec.x * du[0] + r_vec.y * du[1] + r_vec.z * du[2];
                        let g2 = [
                            phi2 * ru * r_vec.x + phi1 * du[0],
                            phi2 * ru * r_vec.y + phi1 * du[1],
                            phi2 * ru * r_vec.z + phi1 * du[2],
                        ];
                        for l in 0..ncols {
                            let vl = v_list[l];
                            let dv = [
                                vl[i][0] - vl[j][0],
                                vl[i][1] - vl[j][1],
                                vl[i][2] - vl[j][2],
                            ];
                            let d2 = g2[0] * dv[0] + g2[1] * dv[1] + g2[2] * dv[2];
                            out[(i, l)] += d2 * q_cols[(j, l)];
                            out[(j, l)] += d2 * q_cols[(i, l)];
                        }
                    }
                }
                Ok(out)
            }
            PeriodicBoundary::Bulk => {
                let ewald = eeq
                    .ewald_ref()
                    .ok_or_else(|| "missing 3D Ewald state for periodic EEQ Coulomb".to_string())?;
                validate_ewald_cache(ewald, nat)?;

                // 1. Direct-space: accumulate g2_sum ONCE per pair (i, j) for shared u.
                for i in 0..nat {
                    let ri2 = ewald.radii[i] * ewald.radii[i];
                    let ui = u[i];
                    for j in 0..i {
                        let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                        if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                            continue;
                        }
                        let disp = ewald.positions[j] - ewald.positions[i];
                        let gamma = 1.0 / (ri2 + ewald.radii[j] * ewald.radii[j]).sqrt();
                        let mut g2_sum = [0.0_f64; 3];
                        periodic::visit_direct_images_indexed(ewald, disp, |_, vec_img, r| {
                            let r_vec = -vec_img;
                            let (phi1, phi2, _) = phi_ewald_direct_123(r, ewald.alpha, gamma);
                            let ru = r_vec.x * du[0] + r_vec.y * du[1] + r_vec.z * du[2];
                            let c_r = phi2 * ru;
                            g2_sum[0] += c_r * r_vec.x + phi1 * du[0];
                            g2_sum[1] += c_r * r_vec.y + phi1 * du[1];
                            g2_sum[2] += c_r * r_vec.z + phi1 * du[2];
                        })
                        .ok_or_else(|| "failed to enumerate direct Ewald images".to_string())?;
                        for l in 0..ncols {
                            let vl = v_list[l];
                            let dv = [
                                vl[i][0] - vl[j][0],
                                vl[i][1] - vl[j][1],
                                vl[i][2] - vl[j][2],
                            ];
                            let d2 = g2_sum[0] * dv[0] + g2_sum[1] * dv[1] + g2_sum[2] * dv[2];
                            out[(i, l)] += d2 * q_cols[(j, l)];
                            out[(j, l)] += d2 * q_cols[(i, l)];
                        }
                    }
                }

                // 2. Reciprocal-space O(N * N_G * L) structure-factor contraction reusing cached phases.
                let mut alpha = vec![0.0_f64; nat];
                let mut beta = vec![0.0_f64; nat];
                for (k, &(g, w)) in ewald.reciprocal_terms.iter().enumerate() {
                    let phase_row = &ewald.phases[k * nat..(k + 1) * nat];
                    for i in 0..nat {
                        alpha[i] = g.x * u[i][0] + g.y * u[i][1] + g.z * u[i][2];
                    }
                    for l in 0..ncols {
                        let vl = v_list[l];
                        let mut q0 = C64::default();
                        let mut qu = C64::default();
                        let mut qv = C64::default();
                        let mut quv = C64::default();
                        for j in 0..nat {
                            let bj = g.x * vl[j][0] + g.y * vl[j][1] + g.z * vl[j][2];
                            beta[j] = bj;
                            let qj = q_cols[(j, l)];
                            let aj = alpha[j];
                            let [c, s] = phase_row[j];
                            let ej = C64::new(c, s);
                            let iej = ej.mul_i();
                            q0.add_scaled(qj, ej);
                            qu.add_scaled(qj * aj, iej);
                            qv.add_scaled(qj * bj, iej);
                            quv.add_scaled(-qj * aj * bj, ej);
                        }
                        for i in 0..nat {
                            let [c, s] = phase_row[i];
                            let ei = C64::new(c, s);
                            let iei = ei.mul_i();
                            let ai = alpha[i];
                            let bi = beta[i];
                            let val = w
                                * ((-ai * bi) * ei.re_mul_conj(q0)
                                    + ai * iei.re_mul_conj(qv)
                                    + bi * iei.re_mul_conj(qu)
                                    + ei.re_mul_conj(quv));
                            out[(i, l)] += val;
                        }
                    }
                }
                Ok(out)
            }
            _ => Err("unsupported periodic boundary for EEQ Coulomb derivatives".into()),
        }
    }

    /// Accumulate `∇_R (z_l^T A q_l)` for `l = 0..L` into `out_grads[l]` (each `Vec<[f64; 3]>` of len `nat`).
    /// Streams pair & Ewald loops ONCE across all `L` columns!
    fn coulomb_grad1_batch(
        eeq: &Eeq2019State,
        z_cols: &DMatrix<f64>,
        q_cols: &DMatrix<f64>,
        out_grads: &mut [Vec<[f64; 3]>],
    ) -> Result<(), String> {
        let structure = eeq.structure();
        let nat = structure.natoms;
        let ncols = q_cols.ncols();
        validate_mat("z_cols", z_cols, nat, ncols)?;
        validate_mat("q_cols", q_cols, nat, ncols)?;
        validate_out_grads(out_grads, nat, ncols)?;

        if ncols == 0 || nat <= 1 {
            return Ok(());
        }

        match structure.periodic {
            PeriodicBoundary::None => {
                for i in 0..nat {
                    let ri = get_eeq_rad(structure.elements[i].atomic_number());
                    let ri2 = ri * ri;
                    let pi = structure.positions[i];
                    for j in 0..i {
                        let r_vec = pi - structure.positions[j];
                        let r = r_vec.norm();
                        if r < 1.0e-10 {
                            continue;
                        }
                        let rj = get_eeq_rad(structure.elements[j].atomic_number());
                        let gamma = 1.0 / (ri2 + rj * rj).sqrt();
                        let (phi1, _, _) = phi_erf_123(r, gamma);
                        let g1 = [phi1 * r_vec.x, phi1 * r_vec.y, phi1 * r_vec.z];
                        for (l, out_l) in out_grads.iter_mut().enumerate() {
                            let wij =
                                z_cols[(i, l)] * q_cols[(j, l)] + z_cols[(j, l)] * q_cols[(i, l)];
                            for axis in 0..3 {
                                let d = wij * g1[axis];
                                out_l[i][axis] += d;
                                out_l[j][axis] -= d;
                            }
                        }
                    }
                }
                Ok(())
            }
            PeriodicBoundary::Bulk => {
                let ewald = eeq
                    .ewald_ref()
                    .ok_or_else(|| "missing 3D Ewald state for periodic EEQ Coulomb".to_string())?;
                validate_ewald_cache(ewald, nat)?;

                // 1. Direct-space pair sum streamed ONCE across all L columns.
                for i in 0..nat {
                    let ri2 = ewald.radii[i] * ewald.radii[i];
                    for j in 0..i {
                        let disp = ewald.positions[j] - ewald.positions[i];
                        let gamma = 1.0 / (ri2 + ewald.radii[j] * ewald.radii[j]).sqrt();
                        let mut g1_sum = [0.0_f64; 3];
                        periodic::visit_direct_images_indexed(ewald, disp, |_, vec_img, r| {
                            let r_vec = -vec_img;
                            let (phi1, _, _) = phi_ewald_direct_123(r, ewald.alpha, gamma);
                            g1_sum[0] += phi1 * r_vec.x;
                            g1_sum[1] += phi1 * r_vec.y;
                            g1_sum[2] += phi1 * r_vec.z;
                        })
                        .ok_or_else(|| "failed to enumerate direct Ewald images".to_string())?;
                        for (l, out_l) in out_grads.iter_mut().enumerate() {
                            let wij =
                                z_cols[(i, l)] * q_cols[(j, l)] + z_cols[(j, l)] * q_cols[(i, l)];
                            for axis in 0..3 {
                                let d = wij * g1_sum[axis];
                                out_l[i][axis] += d;
                                out_l[j][axis] -= d;
                            }
                        }
                    }
                }

                // 2. Reciprocal-space O(N * N_G * L) structure-factor contraction reusing cached phases.
                for (k, &(g, w)) in ewald.reciprocal_terms.iter().enumerate() {
                    let phase_row = &ewald.phases[k * nat..(k + 1) * nat];
                    for (l, out_l) in out_grads.iter_mut().enumerate() {
                        let mut z0 = C64::default();
                        let mut q0 = C64::default();
                        for i in 0..nat {
                            let [c, s] = phase_row[i];
                            let ei = C64::new(c, s);
                            z0.add_scaled(z_cols[(i, l)], ei);
                            q0.add_scaled(q_cols[(i, l)], ei);
                        }
                        for a in 0..nat {
                            let [c, s] = phase_row[a];
                            let iea = C64::new(c, s).mul_i();
                            let coeff = w
                                * (z_cols[(a, l)] * iea.re_mul_conj(q0)
                                    + q_cols[(a, l)] * iea.re_mul_conj(z0));
                            out_l[a][0] += coeff * g.x;
                            out_l[a][1] += coeff * g.y;
                            out_l[a][2] += coeff * g.z;
                        }
                    }
                }
                Ok(())
            }
            _ => Err("unsupported periodic boundary for EEQ Coulomb derivatives".into()),
        }
    }

    /// Accumulate `∇_R (z_l^T (∂_u A) q_l)` for shared `u` and `l = 0..L` into `out_grads[l]`.
    /// Streams pair & Ewald loops ONCE across all `L` columns!
    fn coulomb_grad2_shared_left(
        eeq: &Eeq2019State,
        u: &[[f64; 3]],
        z_cols: &DMatrix<f64>,
        q_cols: &DMatrix<f64>,
        out_grads: &mut [Vec<[f64; 3]>],
    ) -> Result<(), String> {
        let structure = eeq.structure();
        let nat = structure.natoms;
        let ncols = q_cols.ncols();
        validate_disp("u", u, nat)?;
        validate_mat("z_cols", z_cols, nat, ncols)?;
        validate_mat("q_cols", q_cols, nat, ncols)?;
        validate_out_grads(out_grads, nat, ncols)?;

        if ncols == 0 || nat <= 1 {
            return Ok(());
        }

        match structure.periodic {
            PeriodicBoundary::None => {
                for i in 0..nat {
                    let ri = get_eeq_rad(structure.elements[i].atomic_number());
                    let ri2 = ri * ri;
                    let pi = structure.positions[i];
                    let ui = u[i];
                    for j in 0..i {
                        let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                        if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                            continue;
                        }
                        let r_vec = pi - structure.positions[j];
                        let r = r_vec.norm();
                        if r < 1.0e-10 {
                            continue;
                        }
                        let rj = get_eeq_rad(structure.elements[j].atomic_number());
                        let gamma = 1.0 / (ri2 + rj * rj).sqrt();
                        let (phi1, phi2, _) = phi_erf_123(r, gamma);
                        let ru = r_vec.x * du[0] + r_vec.y * du[1] + r_vec.z * du[2];
                        let c_r = phi2 * ru;
                        let g2 = [
                            c_r * r_vec.x + phi1 * du[0],
                            c_r * r_vec.y + phi1 * du[1],
                            c_r * r_vec.z + phi1 * du[2],
                        ];
                        for (l, out_l) in out_grads.iter_mut().enumerate() {
                            let wij =
                                z_cols[(i, l)] * q_cols[(j, l)] + z_cols[(j, l)] * q_cols[(i, l)];
                            for axis in 0..3 {
                                let d = wij * g2[axis];
                                out_l[i][axis] += d;
                                out_l[j][axis] -= d;
                            }
                        }
                    }
                }
                Ok(())
            }
            PeriodicBoundary::Bulk => {
                let ewald = eeq
                    .ewald_ref()
                    .ok_or_else(|| "missing 3D Ewald state for periodic EEQ Coulomb".to_string())?;
                validate_ewald_cache(ewald, nat)?;

                // 1. Direct-space pair sum streamed ONCE across all L columns.
                for i in 0..nat {
                    let ri2 = ewald.radii[i] * ewald.radii[i];
                    let ui = u[i];
                    for j in 0..i {
                        let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                        if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                            continue;
                        }
                        let disp = ewald.positions[j] - ewald.positions[i];
                        let gamma = 1.0 / (ri2 + ewald.radii[j] * ewald.radii[j]).sqrt();
                        let mut g2_sum = [0.0_f64; 3];
                        periodic::visit_direct_images_indexed(ewald, disp, |_, vec_img, r| {
                            let r_vec = -vec_img;
                            let (phi1, phi2, _) = phi_ewald_direct_123(r, ewald.alpha, gamma);
                            let ru = r_vec.x * du[0] + r_vec.y * du[1] + r_vec.z * du[2];
                            let c_r = phi2 * ru;
                            g2_sum[0] += c_r * r_vec.x + phi1 * du[0];
                            g2_sum[1] += c_r * r_vec.y + phi1 * du[1];
                            g2_sum[2] += c_r * r_vec.z + phi1 * du[2];
                        })
                        .ok_or_else(|| "failed to enumerate direct Ewald images".to_string())?;
                        for (l, out_l) in out_grads.iter_mut().enumerate() {
                            let wij =
                                z_cols[(i, l)] * q_cols[(j, l)] + z_cols[(j, l)] * q_cols[(i, l)];
                            for axis in 0..3 {
                                let d = wij * g2_sum[axis];
                                out_l[i][axis] += d;
                                out_l[j][axis] -= d;
                            }
                        }
                    }
                }

                // 2. Reciprocal-space O(N * N_G * L) structure-factor contraction reusing cached phases.
                let mut alpha = vec![0.0_f64; nat];
                for (k, &(g, w)) in ewald.reciprocal_terms.iter().enumerate() {
                    let phase_row = &ewald.phases[k * nat..(k + 1) * nat];
                    for i in 0..nat {
                        alpha[i] = g.x * u[i][0] + g.y * u[i][1] + g.z * u[i][2];
                    }
                    for (l, out_l) in out_grads.iter_mut().enumerate() {
                        let mut z0 = C64::default();
                        let mut zu = C64::default();
                        let mut q0 = C64::default();
                        let mut qu = C64::default();
                        for i in 0..nat {
                            let [c, s] = phase_row[i];
                            let ei = C64::new(c, s);
                            let iei = ei.mul_i();
                            let ai = alpha[i];
                            let zi = z_cols[(i, l)];
                            let qi = q_cols[(i, l)];
                            z0.add_scaled(zi, ei);
                            zu.add_scaled(zi * ai, iei);
                            q0.add_scaled(qi, ei);
                            qu.add_scaled(qi * ai, iei);
                        }
                        for a in 0..nat {
                            let [c, s] = phase_row[a];
                            let ea = C64::new(c, s);
                            let iea = ea.mul_i();
                            let aa = alpha[a];
                            let za = z_cols[(a, l)];
                            let qa = q_cols[(a, l)];
                            let coeff = w
                                * (-aa * (za * ea.re_mul_conj(q0) + qa * ea.re_mul_conj(z0))
                                    + (za * iea.re_mul_conj(qu) + qa * iea.re_mul_conj(zu)));
                            out_l[a][0] += coeff * g.x;
                            out_l[a][1] += coeff * g.y;
                            out_l[a][2] += coeff * g.z;
                        }
                    }
                }
                Ok(())
            }
            _ => Err("unsupported periodic boundary for EEQ Coulomb derivatives".into()),
        }
    }

    /// Accumulate `∇_R (z_l^T (∂_u ∂_{v_l} A) q_l)` for shared `u`, `v_list[l]`, and `l = 0..L`
    /// into `out_grads[l]`. Streams pair & Ewald loops ONCE across all `L` columns!
    fn coulomb_grad3_shared_left(
        eeq: &Eeq2019State,
        u: &[[f64; 3]],
        v_list: &[&[[f64; 3]]],
        z_cols: &DMatrix<f64>,
        q_cols: &DMatrix<f64>,
        out_grads: &mut [Vec<[f64; 3]>],
    ) -> Result<(), String> {
        let structure = eeq.structure();
        let nat = structure.natoms;
        let ncols = q_cols.ncols();
        validate_disp("u", u, nat)?;
        validate_v_list(v_list, nat, ncols)?;
        validate_mat("z_cols", z_cols, nat, ncols)?;
        validate_mat("q_cols", q_cols, nat, ncols)?;
        validate_out_grads(out_grads, nat, ncols)?;

        if ncols == 0 || nat <= 1 {
            return Ok(());
        }

        match structure.periodic {
            PeriodicBoundary::None => {
                for i in 0..nat {
                    let ri = get_eeq_rad(structure.elements[i].atomic_number());
                    let ri2 = ri * ri;
                    let pi = structure.positions[i];
                    let ui = u[i];
                    for j in 0..i {
                        let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                        if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                            continue;
                        }
                        let r_vec = pi - structure.positions[j];
                        let r = r_vec.norm();
                        if r < 1.0e-10 {
                            continue;
                        }
                        let rj = get_eeq_rad(structure.elements[j].atomic_number());
                        let gamma = 1.0 / (ri2 + rj * rj).sqrt();
                        let (_, phi2, phi3) = phi_erf_123(r, gamma);
                        let mut m = [0.0_f64; 6];
                        accumulate_m3(&mut m, [r_vec.x, r_vec.y, r_vec.z], du, phi2, phi3);
                        for (l, out_l) in out_grads.iter_mut().enumerate() {
                            let vl = v_list[l];
                            let dv = [
                                vl[i][0] - vl[j][0],
                                vl[i][1] - vl[j][1],
                                vl[i][2] - vl[j][2],
                            ];
                            if dv[0] == 0.0 && dv[1] == 0.0 && dv[2] == 0.0 {
                                continue;
                            }
                            let g3 = apply_m3(&m, dv);
                            let wij =
                                z_cols[(i, l)] * q_cols[(j, l)] + z_cols[(j, l)] * q_cols[(i, l)];
                            for axis in 0..3 {
                                let d = wij * g3[axis];
                                out_l[i][axis] += d;
                                out_l[j][axis] -= d;
                            }
                        }
                    }
                }
                Ok(())
            }
            PeriodicBoundary::Bulk => {
                let ewald = eeq
                    .ewald_ref()
                    .ok_or_else(|| "missing 3D Ewald state for periodic EEQ Coulomb".to_string())?;
                validate_ewald_cache(ewald, nat)?;

                // 1. Direct-space: accumulate symmetric 3x3 M_ij(u) ONCE per pair (i, j) across all images.
                for i in 0..nat {
                    let ri2 = ewald.radii[i] * ewald.radii[i];
                    let ui = u[i];
                    for j in 0..i {
                        let du = [ui[0] - u[j][0], ui[1] - u[j][1], ui[2] - u[j][2]];
                        if du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0 {
                            continue;
                        }
                        let disp = ewald.positions[j] - ewald.positions[i];
                        let gamma = 1.0 / (ri2 + ewald.radii[j] * ewald.radii[j]).sqrt();
                        let mut m = [0.0_f64; 6];
                        periodic::visit_direct_images_indexed(ewald, disp, |_, vec_img, r| {
                            let r_vec = -vec_img;
                            let (_, phi2, phi3) = phi_ewald_direct_123(r, ewald.alpha, gamma);
                            accumulate_m3(&mut m, [r_vec.x, r_vec.y, r_vec.z], du, phi2, phi3);
                        })
                        .ok_or_else(|| "failed to enumerate direct Ewald images".to_string())?;
                        for (l, out_l) in out_grads.iter_mut().enumerate() {
                            let vl = v_list[l];
                            let dv = [
                                vl[i][0] - vl[j][0],
                                vl[i][1] - vl[j][1],
                                vl[i][2] - vl[j][2],
                            ];
                            if dv[0] == 0.0 && dv[1] == 0.0 && dv[2] == 0.0 {
                                continue;
                            }
                            let g3 = apply_m3(&m, dv);
                            let wij =
                                z_cols[(i, l)] * q_cols[(j, l)] + z_cols[(j, l)] * q_cols[(i, l)];
                            for axis in 0..3 {
                                let d = wij * g3[axis];
                                out_l[i][axis] += d;
                                out_l[j][axis] -= d;
                            }
                        }
                    }
                }

                // 2. Reciprocal-space O(N * N_G * L) structure-factor contraction reusing cached phases.
                let mut alpha = vec![0.0_f64; nat];
                let mut beta = vec![0.0_f64; nat];
                for (k, &(g, w)) in ewald.reciprocal_terms.iter().enumerate() {
                    let phase_row = &ewald.phases[k * nat..(k + 1) * nat];
                    for i in 0..nat {
                        alpha[i] = g.x * u[i][0] + g.y * u[i][1] + g.z * u[i][2];
                    }
                    for (l, out_l) in out_grads.iter_mut().enumerate() {
                        let vl = v_list[l];
                        let mut z0 = C64::default();
                        let mut zu = C64::default();
                        let mut zv = C64::default();
                        let mut zuv = C64::default();
                        let mut q0 = C64::default();
                        let mut qu = C64::default();
                        let mut qv = C64::default();
                        let mut quv = C64::default();
                        for i in 0..nat {
                            let bi = g.x * vl[i][0] + g.y * vl[i][1] + g.z * vl[i][2];
                            beta[i] = bi;
                            let ai = alpha[i];
                            let [c, s] = phase_row[i];
                            let ei = C64::new(c, s);
                            let iei = ei.mul_i();
                            let zi = z_cols[(i, l)];
                            let qi = q_cols[(i, l)];
                            z0.add_scaled(zi, ei);
                            zu.add_scaled(zi * ai, iei);
                            zv.add_scaled(zi * bi, iei);
                            zuv.add_scaled(-zi * ai * bi, ei);
                            q0.add_scaled(qi, ei);
                            qu.add_scaled(qi * ai, iei);
                            qv.add_scaled(qi * bi, iei);
                            quv.add_scaled(-qi * ai * bi, ei);
                        }
                        for a in 0..nat {
                            let [c, s] = phase_row[a];
                            let ea = C64::new(c, s);
                            let iea = ea.mul_i();
                            let aa = alpha[a];
                            let ba = beta[a];
                            let za = z_cols[(a, l)];
                            let qa = q_cols[(a, l)];
                            let coeff = w
                                * ((-aa * ba)
                                    * (za * iea.re_mul_conj(q0) + qa * iea.re_mul_conj(z0))
                                    - aa * (za * ea.re_mul_conj(qv) + qa * ea.re_mul_conj(zv))
                                    - ba * (za * ea.re_mul_conj(qu) + qa * ea.re_mul_conj(zu))
                                    + (za * iea.re_mul_conj(quv) + qa * iea.re_mul_conj(zuv)));
                            out_l[a][0] += coeff * g.x;
                            out_l[a][1] += coeff * g.y;
                            out_l[a][2] += coeff * g.z;
                        }
                    }
                }
                Ok(())
            }
            _ => Err("unsupported periodic boundary for EEQ Coulomb derivatives".into()),
        }
    }

    fn multi_element_molecule_0d() -> Structure {
        // Si, C, O, H, Au in non-symmetric 3D geometry (Bohr).
        Structure::new(
            vec![
                Element::from_atomic_number(14).unwrap(), // Si
                Element::from_atomic_number(6).unwrap(),  // C
                Element::from_atomic_number(8).unwrap(),  // O
                Element::from_atomic_number(1).unwrap(),  // H
                Element::from_atomic_number(79).unwrap(), // Au
            ],
            vec![
                Point3::new(0.15, -0.22, 0.31),
                Point3::new(3.45, 0.41, -0.18),
                Point3::new(-1.82, 2.55, 0.67),
                Point3::new(1.12, -2.61, 1.94),
                Point3::new(-0.74, -1.05, -3.48),
            ],
        )
        .unwrap()
    }

    fn triclinic_crystal_3d() -> Structure {
        // Non-orthogonal triclinic 3D periodic cell with 4 distinct elements (Si, C, O, H).
        let cell = Matrix3::from_columns(&[
            Vector3::new(9.2, 0.7, 0.2),
            Vector3::new(1.9, 8.6, 0.5),
            Vector3::new(0.8, 1.4, 8.1),
        ]);
        Structure::new(
            vec![
                Element::from_atomic_number(14).unwrap(), // Si
                Element::from_atomic_number(6).unwrap(),  // C
                Element::from_atomic_number(8).unwrap(),  // O
                Element::from_atomic_number(1).unwrap(),  // H
            ],
            vec![
                Point3::new(0.7, 0.9, 0.5),
                Point3::new(3.9, 2.4, 1.8),
                Point3::new(2.1, 5.7, 3.6),
                Point3::new(6.2, 4.3, 5.9),
            ],
        )
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk)
    }

    fn displaced(structure: &Structure, dir: &[[f64; 3]], step: f64) -> Structure {
        let mut s = structure.clone();
        for (p, d) in s.positions.iter_mut().zip(dir.iter()) {
            p.x += step * d[0];
            p.y += step * d[1];
            p.z += step * d[2];
        }
        s
    }

    fn displaced_coord(structure: &Structure, atom: usize, axis: usize, step: f64) -> Structure {
        let mut s = structure.clone();
        s.positions[atom][axis] += step;
        s
    }

    fn atomic_coulomb_matrix(structure: &Structure) -> DMatrix<f64> {
        let canonical = structure.central_cell_canonicalized().unwrap();
        let ewald = if canonical.periodic == PeriodicBoundary::Bulk {
            Some(periodic::ewald(&canonical).unwrap())
        } else {
            None
        };
        let (a, _, _) = eeq2019_system(&canonical, 0.0, ewald.as_ref()).unwrap();
        let nat = canonical.natoms;
        a.view((0, 0), (nat, nat)).into_owned()
    }

    fn make_displacement(nat: usize, seed: usize) -> Vec<[f64; 3]> {
        (0..nat)
            .map(|i| {
                let f = |k: usize| {
                    let x = ((i * 17 + k * 31 + seed * 53) as f64) * 0.73 + 0.19;
                    x.sin() * 0.9 + (1.3 * x).cos() * 0.35
                };
                [f(0), f(1), f(2)]
            })
            .collect()
    }

    fn make_matrix(nat: usize, ncols: usize, seed: usize) -> DMatrix<f64> {
        DMatrix::from_fn(nat, ncols, |i, l| {
            let x = ((i * 13 + l * 29 + seed * 41) as f64) * 0.61 + 0.37;
            x.cos() * 0.8 - (1.7 * x).sin() * 0.45
        })
    }

    fn rel_err_mat(a: &DMatrix<f64>, b: &DMatrix<f64>) -> f64 {
        let diff = (a - b).norm();
        let denom = a.norm().max(b.norm()).max(1.0e-12);
        diff / denom
    }

    fn rel_err_grads(a: &[Vec<[f64; 3]>], b: &[Vec<[f64; 3]>]) -> f64 {
        let mut diff2 = 0.0;
        let mut norm_a2 = 0.0;
        let mut norm_b2 = 0.0;
        for (ga, gb) in a.iter().zip(b.iter()) {
            for (va, vb) in ga.iter().zip(gb.iter()) {
                for axis in 0..3 {
                    let d = va[axis] - vb[axis];
                    diff2 += d * d;
                    norm_a2 += va[axis] * va[axis];
                    norm_b2 += vb[axis] * vb[axis];
                }
            }
        }
        diff2.sqrt() / norm_a2.sqrt().max(norm_b2.sqrt()).max(1.0e-12)
    }

    #[test]
    fn radial_phi_erf_and_ewald_continuity_at_switch() {
        let c = 0.73;
        let r_lo = (0.5 - 1.0e-12) / c;
        let r_hi = (0.5 + 1.0e-12) / c;
        let (p1_lo, p2_lo, p3_lo) = phi_erf_123(r_lo, c);
        let (p1_hi, p2_hi, p3_hi) = phi_erf_123(r_hi, c);
        assert!((p1_lo - p1_hi).abs() / p1_hi.abs() < 1.0e-10);
        assert!((p2_lo - p2_hi).abs() / p2_hi.abs() < 1.0e-10);
        assert!((p3_lo - p3_hi).abs() / p3_hi.abs() < 1.0e-10);

        // Verify exact match between erf-difference and erfc-difference at alpha * r = 0.5.
        let alpha = 0.28;
        let gamma = 0.69;
        let r = 0.5 / alpha;
        let (e1, e2, e3) = {
            let (g1, g2, g3) = phi_erf_123(r, gamma);
            let (a1, a2, a3) = phi_erf_123(r, alpha);
            (g1 - a1, g2 - a2, g3 - a3)
        };
        let (c1, c2, c3) = {
            let (a1, a2, a3) = phi_erfc_123(r, alpha);
            let (g1, g2, g3) = phi_erfc_123(r, gamma);
            (a1 - g1, a2 - g2, a3 - g3)
        };
        assert!((e1 - c1).abs() / c1.abs() < 1.0e-14);
        assert!((e2 - c2).abs() / c2.abs() < 1.0e-14);
        assert!((e3 - c3).abs() / c3.abs() < 1.0e-14);
    }

    #[test]
    fn solve_zero_sum_batch_matches_column_by_column_all_factors() {
        for structure in [multi_element_molecule_0d(), triclinic_crystal_3d()] {
            let nat = structure.natoms;
            let rhs = make_matrix(nat, 5, 11);

            let states: Vec<(&str, Eeq2019State)> = [
                ("direct", Eeq2019State::new(&structure, 0.0)),
                ("cholesky", Eeq2019State::new_cholesky(&structure, 0.0)),
                ("projected", Eeq2019State::new_projected(&structure, 0.0)),
            ]
            .into_iter()
            .filter_map(|(name, opt)| opt.map(|st| (name, st)))
            .collect();
            assert!(
                states.len() >= 2,
                "expected at least direct + projected EEQ solvers to succeed"
            );

            for (name, state) in states {
                let batch = state.solve_zero_sum_batch(&rhs).unwrap();
                assert_eq!(batch.nrows(), nat);
                assert_eq!(batch.ncols(), rhs.ncols());
                let mut col_by_col = DMatrix::zeros(nat, rhs.ncols());
                for col in 0..rhs.ncols() {
                    let col_vec: Vec<f64> = (0..nat).map(|i| rhs[(i, col)]).collect();
                    let sol = state.solve_zero_sum(&col_vec).unwrap();
                    for i in 0..nat {
                        col_by_col[(i, col)] = sol[i];
                    }
                    let sum: f64 = (0..nat).map(|i| batch[(i, col)]).sum();
                    assert!(
                        sum.abs() < 1.0e-11,
                        "{name} zero-sum constraint violated: {sum}"
                    );
                }
                let err = rel_err_mat(&batch, &col_by_col);
                assert!(
                    err < 1.0e-14,
                    "{name} solve_zero_sum_batch mismatch vs solve_zero_sum: {err:.3e}"
                );
            }
        }
    }

    fn verify_all_five_kernels_against_fd(label: &str, structure: &Structure) {
        let eeq = Eeq2019State::new(structure, 0.0).unwrap();
        let nat = structure.natoms;
        let ncols = 4;

        let u = make_displacement(nat, 1);
        let v_storage: Vec<Vec<[f64; 3]>> =
            (0..ncols).map(|l| make_displacement(nat, 10 + l)).collect();
        let v_list: Vec<&[[f64; 3]]> = v_storage.iter().map(|v| v.as_slice()).collect();
        let q_cols = make_matrix(nat, ncols, 2);
        let z_cols = make_matrix(nat, ncols, 3);

        let h1 = 1.0e-4;
        let h2 = 5.0e-5;

        // 1. coulomb_first_apply_batch vs Richardson central FD (h = 1e-4, 5e-5) of eeq2019_system.
        let analytic_first = coulomb_first_apply_batch(&eeq, &u, &q_cols).unwrap();
        let fd_first_at = |h: f64| -> DMatrix<f64> {
            let ap = atomic_coulomb_matrix(&displaced(structure, &u, h));
            let am = atomic_coulomb_matrix(&displaced(structure, &u, -h));
            ((ap - am) / (2.0 * h)) * &q_cols
        };
        let fd_first_h1 = fd_first_at(h1);
        let fd_first_h2 = fd_first_at(h2);
        let fd_first_rich = (&fd_first_h2 * 4.0 - &fd_first_h1) / 3.0;
        let err_first = rel_err_mat(&analytic_first, &fd_first_rich);
        assert!(
            err_first < 1.0e-10,
            "{label}: coulomb_first_apply_batch FD error = {err_first:.3e}"
        );

        // 2. coulomb_grad1_batch vs Richardson central FD (h = 1e-4, 5e-5) of eeq2019_system.
        let mut analytic_grad1 = vec![vec![[0.0; 3]; nat]; ncols];
        coulomb_grad1_batch(&eeq, &z_cols, &q_cols, &mut analytic_grad1).unwrap();
        // Verify accumulation (+=) with a non-zero initial sentinel.
        let sentinel = 0.12345;
        let mut sentinel_grad1 = vec![vec![[sentinel; 3]; nat]; ncols];
        coulomb_grad1_batch(&eeq, &z_cols, &q_cols, &mut sentinel_grad1).unwrap();
        for g in &mut sentinel_grad1 {
            for v in g.iter_mut() {
                for x in v.iter_mut() {
                    *x -= sentinel;
                }
            }
        }
        let err_accum = rel_err_grads(&analytic_grad1, &sentinel_grad1);
        assert!(
            err_accum < 1.0e-13,
            "{label}: coulomb_grad1_batch accumulation check failed: {err_accum:.3e}"
        );
        let mut fd_grad1_rich = vec![vec![[0.0; 3]; nat]; ncols];
        for atom in 0..nat {
            for axis in 0..3 {
                let eval_diff = |h: f64| -> Vec<f64> {
                    let ap = atomic_coulomb_matrix(&displaced_coord(structure, atom, axis, h));
                    let am = atomic_coulomb_matrix(&displaced_coord(structure, atom, axis, -h));
                    let da = (ap - am) / (2.0 * h);
                    (0..ncols)
                        .map(|l| {
                            let z = z_cols.column(l);
                            let q = q_cols.column(l);
                            z.dot(&(&da * q))
                        })
                        .collect()
                };
                let d1 = eval_diff(h1);
                let d2 = eval_diff(h2);
                for l in 0..ncols {
                    fd_grad1_rich[l][atom][axis] = (4.0 * d2[l] - d1[l]) / 3.0;
                }
            }
        }
        let err_grad1 = rel_err_grads(&analytic_grad1, &fd_grad1_rich);
        assert!(
            err_grad1 < 1.0e-10,
            "{label}: coulomb_grad1_batch FD error = {err_grad1:.3e}"
        );

        // 3. coulomb_second_apply_shared_left vs Richardson central FD (h = 1e-4, 5e-5) of
        //    coulomb_first_apply_batch along each v_l.
        let analytic_second = coulomb_second_apply_shared_left(&eeq, &u, &v_list, &q_cols).unwrap();
        let mut fd_second_rich = DMatrix::zeros(nat, ncols);
        for l in 0..ncols {
            let q_single = DMatrix::from_column_slice(nat, 1, q_cols.column(l).as_slice());
            let eval_d = |h: f64| -> DMatrix<f64> {
                let ep = Eeq2019State::new(&displaced(structure, v_list[l], h), 0.0).unwrap();
                let em = Eeq2019State::new(&displaced(structure, v_list[l], -h), 0.0).unwrap();
                let fp = coulomb_first_apply_batch(&ep, &u, &q_single).unwrap();
                let fm = coulomb_first_apply_batch(&em, &u, &q_single).unwrap();
                (fp - fm) / (2.0 * h)
            };
            let d1 = eval_d(h1);
            let d2 = eval_d(h2);
            let dr = (&d2 * 4.0 - &d1) / 3.0;
            for i in 0..nat {
                fd_second_rich[(i, l)] = dr[(i, 0)];
            }
        }
        let err_second = rel_err_mat(&analytic_second, &fd_second_rich);
        assert!(
            err_second < 1.0e-10,
            "{label}: coulomb_second_apply_shared_left FD error = {err_second:.3e}"
        );

        // 4. coulomb_grad2_shared_left vs Richardson central FD (h = 1e-4, 5e-5) of
        //    coulomb_grad1_batch along u, AND exact contraction check v_l . grad2 == z_l^T (d_u d_v A) q_l.
        let mut analytic_grad2 = vec![vec![[0.0; 3]; nat]; ncols];
        coulomb_grad2_shared_left(&eeq, &u, &z_cols, &q_cols, &mut analytic_grad2).unwrap();
        let eval_g2_fd = |h: f64| -> Vec<Vec<[f64; 3]>> {
            let ep = Eeq2019State::new(&displaced(structure, &u, h), 0.0).unwrap();
            let em = Eeq2019State::new(&displaced(structure, &u, -h), 0.0).unwrap();
            let mut gp = vec![vec![[0.0; 3]; nat]; ncols];
            let mut gm = vec![vec![[0.0; 3]; nat]; ncols];
            coulomb_grad1_batch(&ep, &z_cols, &q_cols, &mut gp).unwrap();
            coulomb_grad1_batch(&em, &z_cols, &q_cols, &mut gm).unwrap();
            (0..ncols)
                .map(|l| {
                    (0..nat)
                        .map(|i| {
                            [
                                (gp[l][i][0] - gm[l][i][0]) / (2.0 * h),
                                (gp[l][i][1] - gm[l][i][1]) / (2.0 * h),
                                (gp[l][i][2] - gm[l][i][2]) / (2.0 * h),
                            ]
                        })
                        .collect()
                })
                .collect()
        };
        let g2_h1 = eval_g2_fd(h1);
        let g2_h2 = eval_g2_fd(h2);
        let fd_grad2_rich: Vec<Vec<[f64; 3]>> = (0..ncols)
            .map(|l| {
                (0..nat)
                    .map(|i| {
                        [
                            (4.0 * g2_h2[l][i][0] - g2_h1[l][i][0]) / 3.0,
                            (4.0 * g2_h2[l][i][1] - g2_h1[l][i][1]) / 3.0,
                            (4.0 * g2_h2[l][i][2] - g2_h1[l][i][2]) / 3.0,
                        ]
                    })
                    .collect()
            })
            .collect();
        let err_grad2 = rel_err_grads(&analytic_grad2, &fd_grad2_rich);
        assert!(
            err_grad2 < 1.0e-10,
            "{label}: coulomb_grad2_shared_left FD error = {err_grad2:.3e}"
        );

        // Algebraic consistency: v_l . grad2_l == z_l^T * second_apply_l.
        let mut max_err_cons = 0.0_f64;
        for l in 0..ncols {
            let lhs: f64 = (0..nat)
                .map(|i| {
                    v_list[l][i][0] * analytic_grad2[l][i][0]
                        + v_list[l][i][1] * analytic_grad2[l][i][1]
                        + v_list[l][i][2] * analytic_grad2[l][i][2]
                })
                .sum();
            let rhs = z_cols.column(l).dot(&analytic_second.column(l));
            let err_cons = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1.0e-12);
            max_err_cons = max_err_cons.max(err_cons);
            assert!(
                err_cons < 1.0e-13,
                "{label}: grad2 vs second_apply consistency error = {err_cons:.3e}"
            );
        }

        // 5. coulomb_grad3_shared_left vs Richardson central FD (h = 1e-4, 5e-5) of
        //    coulomb_grad2_shared_left along each v_l AND of z_l^T * second_apply along each (atom, axis).
        let mut analytic_grad3 = vec![vec![[0.0; 3]; nat]; ncols];
        coulomb_grad3_shared_left(&eeq, &u, &v_list, &z_cols, &q_cols, &mut analytic_grad3)
            .unwrap();

        let mut fd_grad3_via_v = vec![vec![[0.0; 3]; nat]; ncols];
        for l in 0..ncols {
            let z_single = DMatrix::from_column_slice(nat, 1, z_cols.column(l).as_slice());
            let q_single = DMatrix::from_column_slice(nat, 1, q_cols.column(l).as_slice());
            let eval_g3 = |h: f64| -> Vec<[f64; 3]> {
                let ep = Eeq2019State::new(&displaced(structure, v_list[l], h), 0.0).unwrap();
                let em = Eeq2019State::new(&displaced(structure, v_list[l], -h), 0.0).unwrap();
                let mut gp = vec![vec![[0.0; 3]; nat]];
                let mut gm = vec![vec![[0.0; 3]; nat]];
                coulomb_grad2_shared_left(&ep, &u, &z_single, &q_single, &mut gp).unwrap();
                coulomb_grad2_shared_left(&em, &u, &z_single, &q_single, &mut gm).unwrap();
                (0..nat)
                    .map(|i| {
                        [
                            (gp[0][i][0] - gm[0][i][0]) / (2.0 * h),
                            (gp[0][i][1] - gm[0][i][1]) / (2.0 * h),
                            (gp[0][i][2] - gm[0][i][2]) / (2.0 * h),
                        ]
                    })
                    .collect()
            };
            let g3_h1 = eval_g3(h1);
            let g3_h2 = eval_g3(h2);
            for i in 0..nat {
                for axis in 0..3 {
                    fd_grad3_via_v[l][i][axis] = (4.0 * g3_h2[i][axis] - g3_h1[i][axis]) / 3.0;
                }
            }
        }
        let err_grad3_v = rel_err_grads(&analytic_grad3, &fd_grad3_via_v);
        assert!(
            err_grad3_v < 1.0e-10,
            "{label}: coulomb_grad3_shared_left FD(grad2 along v) error = {err_grad3_v:.3e}"
        );

        // Also check grad3 against FD of z_l^T * coulomb_second_apply_shared_left along every Cartesian (atom, axis).
        let mut fd_grad3_via_r = vec![vec![[0.0; 3]; nat]; ncols];
        for atom in 0..nat {
            for axis in 0..3 {
                let eval_d = |h: f64| -> Vec<f64> {
                    let ep =
                        Eeq2019State::new(&displaced_coord(structure, atom, axis, h), 0.0).unwrap();
                    let em = Eeq2019State::new(&displaced_coord(structure, atom, axis, -h), 0.0)
                        .unwrap();
                    let sp = coulomb_second_apply_shared_left(&ep, &u, &v_list, &q_cols).unwrap();
                    let sm = coulomb_second_apply_shared_left(&em, &u, &v_list, &q_cols).unwrap();
                    (0..ncols)
                        .map(|l| {
                            let z = z_cols.column(l);
                            (z.dot(&sp.column(l)) - z.dot(&sm.column(l))) / (2.0 * h)
                        })
                        .collect()
                };
                let d1 = eval_d(h1);
                let d2 = eval_d(h2);
                for l in 0..ncols {
                    fd_grad3_via_r[l][atom][axis] = (4.0 * d2[l] - d1[l]) / 3.0;
                }
            }
        }
        let err_grad3_r = rel_err_grads(&analytic_grad3, &fd_grad3_via_r);
        assert!(
            err_grad3_r < 1.0e-10,
            "{label}: coulomb_grad3_shared_left FD(second_apply along R) error = {err_grad3_r:.3e}"
        );

        // Check exact symmetries: translational invariance (sum_k grad[k] == 0) and u <-> v symmetry.
        for (tag, grads) in [
            ("grad1", &analytic_grad1),
            ("grad2", &analytic_grad2),
            ("grad3", &analytic_grad3),
        ] {
            for (l, g) in grads.iter().enumerate() {
                let mut sum = [0.0; 3];
                for v in g {
                    for axis in 0..3 {
                        sum[axis] += v[axis];
                    }
                }
                let s_norm = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
                assert!(
                    s_norm < 1.0e-13,
                    "{label}: {tag}[{l}] translational sum = {s_norm:.3e}"
                );
            }
        }

        // u <-> v symmetry of grad3 (column 0).
        let z0 = DMatrix::from_column_slice(nat, 1, z_cols.column(0).as_slice());
        let q0 = DMatrix::from_column_slice(nat, 1, q_cols.column(0).as_slice());
        let mut swapped = vec![vec![[0.0; 3]; nat]];
        coulomb_grad3_shared_left(&eeq, v_list[0], &[u.as_slice()], &z0, &q0, &mut swapped)
            .unwrap();
        let err_sym = rel_err_grads(&[analytic_grad3[0].clone()], &swapped);
        assert!(
            err_sym < 1.0e-13,
            "{label}: grad3 u<->v symmetry error = {err_sym:.3e}"
        );

        // Batch L=4 vs single-column L=1 exact equivalence (column 0).
        let single_first = coulomb_first_apply_batch(&eeq, &u, &q0).unwrap();
        let single_second = coulomb_second_apply_shared_left(&eeq, &u, &[v_list[0]], &q0).unwrap();
        let mut single_g1 = vec![vec![[0.0; 3]; nat]];
        let mut single_g2 = vec![vec![[0.0; 3]; nat]];
        let mut single_g3 = vec![vec![[0.0; 3]; nat]];
        coulomb_grad1_batch(&eeq, &z0, &q0, &mut single_g1).unwrap();
        coulomb_grad2_shared_left(&eeq, &u, &z0, &q0, &mut single_g2).unwrap();
        coulomb_grad3_shared_left(&eeq, &u, &[v_list[0]], &z0, &q0, &mut single_g3).unwrap();
        assert!(
            rel_err_mat(
                &DMatrix::from_column_slice(nat, 1, analytic_first.column(0).as_slice()),
                &single_first
            ) < 1.0e-15
        );
        assert!(
            rel_err_mat(
                &DMatrix::from_column_slice(nat, 1, analytic_second.column(0).as_slice()),
                &single_second
            ) < 1.0e-15
        );
        assert!(rel_err_grads(&[analytic_grad1[0].clone()], &single_g1) < 1.0e-15);
        assert!(rel_err_grads(&[analytic_grad2[0].clone()], &single_g2) < 1.0e-15);
        assert!(rel_err_grads(&[analytic_grad3[0].clone()], &single_g3) < 1.0e-15);

        eprintln!(
            "{label} FD residuals: first={err_first:.3e}, grad1={err_grad1:.3e}, second={err_second:.3e}, grad2={err_grad2:.3e}, grad3_v={err_grad3_v:.3e}, grad3_r={err_grad3_r:.3e}, cons={max_err_cons:.3e}, sym={err_sym:.3e}"
        );
    }

    #[test]
    fn coulomb3_kernels_match_fd_0d_multi_element() {
        let structure = multi_element_molecule_0d();
        verify_all_five_kernels_against_fd("0D(Si,C,O,H,Au)", &structure);
    }

    #[test]
    fn coulomb3_kernels_match_fd_3d_triclinic_bulk() {
        let structure = triclinic_crystal_3d();
        verify_all_five_kernels_against_fd("3D(triclinic-bulk)", &structure);
    }

    #[test]
    fn coulomb_grad3_shared_zq_matches_general_grad3_0d_and_3d() {
        for (label, structure) in [
            ("0D(Si,C,O,H,Au)", multi_element_molecule_0d()),
            ("3D(triclinic-bulk)", triclinic_crystal_3d()),
        ] {
            let eeq = Eeq2019State::new(&structure, 0.0).unwrap();
            let nat = structure.natoms;
            let n_right = 5;

            // Exercise both dense and sparse/zero-du/zero-dv/zero-wij cases.
            let mut u = make_displacement(nat, 21);
            u[1] = u[0]; // zero du for pair (1, 0)
            let mut v_storage: Vec<Vec<[f64; 3]>> = (0..n_right)
                .map(|l| make_displacement(nat, 30 + l))
                .collect();
            v_storage[2][2] = v_storage[2][0]; // zero dv for pair (2, 0) in col 2
            let v_list: Vec<&[[f64; 3]]> = v_storage.iter().map(|v| v.as_slice()).collect();

            let mut z = vec![0.0_f64; nat];
            let mut q = vec![0.0_f64; nat];
            for i in 0..nat {
                z[i] = ((i * 19 + 5) as f64 * 0.71).sin();
                q[i] = ((i * 23 + 7) as f64 * 0.59).cos();
            }
            // Force one pair to have wij == 0.0 when nat >= 4.
            z[3] = 0.0;
            q[3] = 0.0;

            let z_cols = DMatrix::from_fn(nat, n_right, |i, _| z[i]);
            let q_cols = DMatrix::from_fn(nat, n_right, |i, _| q[i]);

            let mut ref_grads = vec![vec![[0.0; 3]; nat]; n_right];
            let mut fast_grads = vec![vec![[0.0; 3]; nat]; n_right];
            coulomb_grad3_shared_left(&eeq, &u, &v_list, &z_cols, &q_cols, &mut ref_grads).unwrap();
            coulomb_grad3_shared_left_shared_zq(&eeq, &u, &v_list, &z, &q, &mut fast_grads)
                .unwrap();

            let err = rel_err_grads(&ref_grads, &fast_grads);
            eprintln!("{label} shared_zq vs general grad3 parity residual = {err:.3e}");
            assert!(
                err < 1.0e-15,
                "{label}: coulomb_grad3_shared_left_shared_zq parity error = {err:.3e}"
            );

            // Verify packed psi3 table contraction matches coulomb_grad3_shared_left_shared_zq to < 1e-13.
            let psi3 = build_coulomb_psi3_table(&eeq).unwrap();
            assert_eq!(psi3.len(), nat * (nat - 1) / 2);
            let mut table_grads = vec![vec![[0.0; 3]; nat]; n_right];
            for i in 0..nat {
                for j in (i + 1)..nat {
                    let idx = coulomb_psi3_pair_index(nat, i, j);
                    let t = &psi3[idx];
                    let wij = z[i] * q[j] + z[j] * q[i];
                    if wij == 0.0 {
                        continue;
                    }
                    let du = [u[j][0] - u[i][0], u[j][1] - u[i][1], u[j][2] - u[i][2]];
                    for (l, out_l) in table_grads.iter_mut().enumerate() {
                        let vl = v_list[l];
                        let dv = [
                            vl[j][0] - vl[i][0],
                            vl[j][1] - vl[i][1],
                            vl[j][2] - vl[i][2],
                        ];
                        let s_xx = du[0] * dv[0];
                        let s_xy = du[0] * dv[1] + du[1] * dv[0];
                        let s_xz = du[0] * dv[2] + du[2] * dv[0];
                        let s_yy = du[1] * dv[1];
                        let s_yz = du[1] * dv[2] + du[2] * dv[1];
                        let s_zz = du[2] * dv[2];
                        let gx = t[0] * s_xx
                            + t[1] * s_xy
                            + t[2] * s_xz
                            + t[3] * s_yy
                            + t[4] * s_yz
                            + t[5] * s_zz;
                        let gy = t[1] * s_xx
                            + t[3] * s_xy
                            + t[4] * s_xz
                            + t[6] * s_yy
                            + t[7] * s_yz
                            + t[8] * s_zz;
                        let gz = t[2] * s_xx
                            + t[4] * s_xy
                            + t[5] * s_xz
                            + t[7] * s_yy
                            + t[8] * s_yz
                            + t[9] * s_zz;
                        out_l[j][0] += wij * gx;
                        out_l[j][1] += wij * gy;
                        out_l[j][2] += wij * gz;
                        out_l[i][0] -= wij * gx;
                        out_l[i][1] -= wij * gy;
                        out_l[i][2] -= wij * gz;
                    }
                }
            }
            let err_psi3 = rel_err_grads(&fast_grads, &table_grads);
            eprintln!("{label} psi3 table vs shared_zq parity residual = {err_psi3:.3e}");
            assert!(
                err_psi3 < 1.0e-13,
                "{label}: build_coulomb_psi3_table parity error = {err_psi3:.3e}"
            );
        }
    }

    #[test]
    fn eeq_state_getters_and_empty_or_single_atom_edge_cases() {
        let mol = multi_element_molecule_0d();
        let state = Eeq2019State::new(&mol, 0.0).unwrap();
        assert_eq!(state.structure().natoms, mol.natoms);
        assert_eq!(state.coordination().len(), mol.natoms);
        assert!(state
            .coordination()
            .iter()
            .all(|c| c.is_finite() && *c >= 0.0));

        // Empty batch (L = 0)
        let empty = DMatrix::<f64>::zeros(mol.natoms, 0);
        let u = make_displacement(mol.natoms, 7);
        let z = vec![0.2; mol.natoms];
        let q = vec![-0.2; mol.natoms];
        assert_eq!(state.solve_zero_sum_batch(&empty).unwrap().ncols(), 0);
        assert_eq!(
            coulomb_first_apply_batch(&state, &u, &empty)
                .unwrap()
                .ncols(),
            0
        );
        assert_eq!(
            coulomb_second_apply_shared_left(&state, &u, &[], &empty)
                .unwrap()
                .ncols(),
            0
        );
        coulomb_grad1_batch(&state, &empty, &empty, &mut []).unwrap();
        coulomb_grad2_shared_left(&state, &u, &empty, &empty, &mut []).unwrap();
        coulomb_grad3_shared_left(&state, &u, &[], &empty, &empty, &mut []).unwrap();
        coulomb_grad3_shared_left_shared_zq(&state, &u, &[], &z, &q, &mut []).unwrap();

        // Single-atom 3D bulk cell: all atomic-displacement Coulomb derivatives vanish identically.
        let cell = Matrix3::from_columns(&[
            Vector3::new(6.0, 0.3, 0.0),
            Vector3::new(0.2, 6.1, 0.1),
            Vector3::new(0.0, 0.2, 6.2),
        ]);
        let single = Structure::new(
            vec![Element::from_atomic_number(14).unwrap()],
            vec![Point3::new(1.0, 2.0, 3.0)],
        )
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk);
        let st1 = Eeq2019State::new(&single, 0.0).unwrap();
        let u1 = [[0.5, -0.3, 0.8]];
        let v1 = [[-0.2, 0.7, 0.1]];
        let q1 = DMatrix::from_element(1, 1, 1.3);
        let z1 = DMatrix::from_element(1, 1, -0.7);
        assert_eq!(
            coulomb_first_apply_batch(&st1, &u1, &q1).unwrap()[(0, 0)],
            0.0
        );
        assert_eq!(
            coulomb_second_apply_shared_left(&st1, &u1, &[&v1], &q1).unwrap()[(0, 0)],
            0.0
        );
        let mut g = vec![vec![[0.0; 3]]];
        coulomb_grad1_batch(&st1, &z1, &q1, &mut g).unwrap();
        coulomb_grad2_shared_left(&st1, &u1, &z1, &q1, &mut g).unwrap();
        coulomb_grad3_shared_left(&st1, &u1, &[&v1], &z1, &q1, &mut g).unwrap();
        coulomb_grad3_shared_left_shared_zq(&st1, &u1, &[&v1], &[-0.7], &[1.3], &mut g).unwrap();
        assert_eq!(g[0][0], [0.0, 0.0, 0.0]);
    }
}
