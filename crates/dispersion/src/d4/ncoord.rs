// This file is part of dftd4.
// SPDX-Identifier: LGPL-3.0-or-later
//
// dftd4 is free software: you can redistribute it and/or modify it under
// the terms of the Lesser GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// dftd4 is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// Lesser GNU General Public License for more details.
//
// You should have received a copy of the Lesser GNU General Public License
// along with dftd4.  If not, see <https://www.gnu.org/licenses/>.

//! Coordination number calculations for DFT-D4.
//!
//! This module implements error function based coordination numbers
//! with electronegativity weighting and derivatives.

use mctc::data::{covalent_radius_full, electronegativity};
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{Array1, Array2, Array3};
use std::f64::consts::PI;

/// Steepness of counting function
const KCN: f64 = 7.5;

/// Parameter for electronegativity scaling
const K4: f64 = 4.10451;

/// Parameter for electronegativity scaling
const K5: f64 = 19.08857;

/// Parameter for electronegativity scaling (2 * 11.28174^2)
const K6: f64 = 2.0 * 11.28174_f64 * 11.28174_f64;

/// Compute the coordination numbers for a molecular structure.
///
/// This is the main entry point for calculating error function based
/// coordination numbers with electronegativity weighting.
///
/// # Arguments
///
/// * `nat` - Number of atoms
/// * `at` - Atomic numbers (1-indexed element IDs)
/// * `xyz` - Atomic positions (3 x nat array in Bohr)
/// * `trans` - Lattice points for periodic systems (3 x ntrans)
/// * `cutoff` - Real space cutoff distance
/// * `rcov` - Covalent radii for each element
/// * `en` - Electronegativities for each element
/// * `cn` - Output: coordination numbers (nat)
/// * `dcndr` - Optional output: derivative of CN w.r.t. Cartesian coordinates (3 x nat x nat)
/// * `dcndl` - Optional output: derivative of CN w.r.t. strain deformations (3 x 3 x nat)
pub fn get_coordination_number(
    nat: usize,
    at: &[usize],
    xyz: &Array2<f64>,
    trans: &Array2<f64>,
    cutoff: f64,
    rcov: &[f64],
    en: &[f64],
    cn: &mut Array1<f64>,
    dcndr: Option<&mut Array3<f64>>,
    dcndl: Option<&mut Array3<f64>>,
) {
    match (dcndr, dcndl) {
        (Some(dcndr_arr), Some(dcndl_arr)) => {
            ncoord_derf(
                nat,
                at,
                xyz,
                trans,
                cutoff,
                rcov,
                Some(en),
                cn,
                dcndr_arr,
                dcndl_arr,
            );
        }
        _ => {
            ncoord_erf(nat, at, xyz, trans, cutoff, rcov, Some(en), cn);
        }
    }
}

/// Compute unweighted error-function coordination numbers.
///
/// This is the `mctc_ncoord::cn_count%erf` route.  Unlike the standard
/// DFT-D4 counter, it does not multiply pair counts by an electronegativity
/// factor.  The released g-xTB D4S-rev constructor selects this counter.
pub fn get_coordination_number_erf(
    nat: usize,
    at: &[usize],
    xyz: &Array2<f64>,
    trans: &Array2<f64>,
    cutoff: f64,
    rcov: &[f64],
    cn: &mut Array1<f64>,
    dcndr: Option<&mut Array3<f64>>,
    dcndl: Option<&mut Array3<f64>>,
) {
    match (dcndr, dcndl) {
        (Some(dcndr_arr), Some(dcndl_arr)) => {
            ncoord_derf(
                nat, at, xyz, trans, cutoff, rcov, None, cn, dcndr_arr, dcndl_arr,
            );
        }
        _ => ncoord_erf(nat, at, xyz, trans, cutoff, rcov, None, cn),
    }
}

/// Compute error-function coordination numbers using precomputed species-pair
/// tables and contiguous slice positions (zero `Array2` indexing and zero
/// per-atom-pair `exp()` calls for electronegativity scaling).
pub fn compute_cn_fast(
    positions: &[[Real; 3]],
    species: &[usize],
    trans: &[[Real; 3]],
    cutoff: Real,
    rcov: &[Real],
    en: Option<&[Real]>,
    cn: &mut [Real],
) {
    let nat = positions.len();
    assert_eq!(species.len(), nat, "CN species slice length mismatch");
    assert_eq!(cn.len(), nat, "CN output slice length mismatch");
    cn.fill(0.0);
    if nat == 0 || trans.is_empty() {
        return;
    }

    let nsp = rcov.len();
    if let Some(en) = en {
        assert!(
            en.len() >= nsp,
            "CN electronegativity table shorter than covalent-radius table"
        );
    }

    let mut kcn_inv_rc_table = vec![0.0; nsp * nsp];
    let mut half_den_table = vec![0.5; nsp * nsp];
    for i in 0..nsp {
        let ri = rcov[i];
        for j in 0..=i {
            let rc = ri + rcov[j];
            let kcn_inv_rc = if rc > 0.0 { KCN / rc } else { 0.0 };
            let half_den = en.map_or(0.5, |en| {
                let en_diff = (en[i] - en[j]).abs();
                0.5 * K4 * (-((en_diff + K5).powi(2)) / K6).exp()
            });
            kcn_inv_rc_table[i * nsp + j] = kcn_inv_rc;
            kcn_inv_rc_table[j * nsp + i] = kcn_inv_rc;
            half_den_table[i * nsp + j] = half_den;
            half_den_table[j * nsp + i] = half_den;
        }
    }

    let cutoff2 = cutoff * cutoff;
    let is_molecular =
        trans.len() == 1 && trans[0][0] == 0.0 && trans[0][1] == 0.0 && trans[0][2] == 0.0;

    if is_molecular {
        for iat in 0..nat {
            let [xi, yi, zi] = positions[iat];
            let row = species[iat] * nsp;
            let mut cn_i = 0.0;
            for jat in 0..iat {
                let [xj, yj, zj] = positions[jat];
                let dx = xi - xj;
                let dy = yi - yj;
                let dz = zi - zj;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > cutoff2 || r2 < 1.0e-12 {
                    continue;
                }
                let pair = row + species[jat];
                let r1 = r2.sqrt();
                let countf =
                    half_den_table[pair] * (1.0 + libm::erf(KCN - r1 * kcn_inv_rc_table[pair]));
                cn_i += countf;
                cn[jat] += countf;
            }
            cn[iat] += cn_i;
        }
    } else {
        for iat in 0..nat {
            let [xi, yi, zi] = positions[iat];
            let row = species[iat] * nsp;
            let mut cn_i = 0.0;
            for jat in 0..=iat {
                let [xj, yj, zj] = positions[jat];
                let pair = row + species[jat];
                let kcn_inv_rc = kcn_inv_rc_table[pair];
                let half_den = half_den_table[pair];
                let mut cn_j_add = 0.0;
                for &[tx, ty, tz] in trans {
                    let dx = xi - (xj + tx);
                    let dy = yi - (yj + ty);
                    let dz = zi - (zj + tz);
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let r1 = r2.sqrt();
                    let countf = half_den * (1.0 + libm::erf(KCN - r1 * kcn_inv_rc));
                    cn_i += countf;
                    cn_j_add += countf;
                }
                if iat != jat {
                    cn[jat] += cn_j_add;
                }
            }
            cn[iat] += cn_i;
        }
    }
}

/// On-the-fly coordination-number chain rule accumulating `dE/dR` into `gradient`
/// and optionally virial `dE/dε` into `sigma`, without allocating `(3, N, N)`
/// `dcndr` or `(3, 3, N)` `dcndl` tensors.
///
/// Exact signs match `ncoord_derf` followed by `accumulate_d4_cn_chain_rule`
/// for both cross-pairs (`i != j`) and periodic self-images (`i == j, t != 0`).
#[allow(clippy::too_many_arguments)]
pub fn accumulate_cn_gradient_sigma(
    positions: &[[Real; 3]],
    species: &[usize],
    trans: &[[Real; 3]],
    cutoff: Real,
    rcov: &[Real],
    en: Option<&[Real]>,
    dedcn: &[Real],
    gradient: &mut Array2<Real>,
    sigma: Option<&mut Array2<Real>>,
) {
    let nat = positions.len();
    assert_eq!(species.len(), nat, "CN gradient species length mismatch");
    assert_eq!(dedcn.len(), nat, "CN gradient dedcn length mismatch");
    assert_eq!(
        gradient.dim(),
        (nat, 3),
        "CN gradient output has the wrong shape"
    );
    if let Some(ref s) = sigma {
        assert_eq!(s.dim(), (3, 3), "CN sigma output has the wrong shape");
    }
    if nat == 0 || trans.is_empty() {
        return;
    }

    let nsp = rcov.len();
    if let Some(en) = en {
        assert!(
            en.len() >= nsp,
            "CN electronegativity table shorter than covalent-radius table"
        );
    }

    let neg_inv_sqrtpi = -1.0 / PI.sqrt();
    let mut kcn_inv_rc_table = vec![0.0; nsp * nsp];
    let mut coeff_table = vec![0.0; nsp * nsp];
    for i in 0..nsp {
        let ri = rcov[i];
        for j in 0..=i {
            let rc = ri + rcov[j];
            let kcn_inv_rc = if rc > 0.0 { KCN / rc } else { 0.0 };
            let den = en.map_or(1.0, |en| {
                let en_diff = (en[i] - en[j]).abs();
                K4 * (-((en_diff + K5).powi(2)) / K6).exp()
            });
            let coeff = den * neg_inv_sqrtpi * kcn_inv_rc;
            kcn_inv_rc_table[i * nsp + j] = kcn_inv_rc;
            kcn_inv_rc_table[j * nsp + i] = kcn_inv_rc;
            coeff_table[i * nsp + j] = coeff;
            coeff_table[j * nsp + i] = coeff;
        }
    }

    let cutoff2 = cutoff * cutoff;
    let is_molecular =
        trans.len() == 1 && trans[0][0] == 0.0 && trans[0][1] == 0.0 && trans[0][2] == 0.0;

    let mut s00 = 0.0;
    let mut s01 = 0.0;
    let mut s02 = 0.0;
    let mut s11 = 0.0;
    let mut s12 = 0.0;
    let mut s22 = 0.0;

    match (is_molecular, sigma) {
        (true, None) => {
            for iat in 0..nat {
                let [xi, yi, zi] = positions[iat];
                let dedcn_i = dedcn[iat];
                let row = species[iat] * nsp;
                let mut gix = 0.0;
                let mut giy = 0.0;
                let mut giz = 0.0;
                for jat in 0..iat {
                    let dedcn_sum = dedcn_i + dedcn[jat];
                    if dedcn_sum == 0.0 {
                        continue;
                    }
                    let [xj, yj, zj] = positions[jat];
                    let dx = xi - xj;
                    let dy = yi - yj;
                    let dz = zi - zj;
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let pair = row + species[jat];
                    let r1 = r2.sqrt();
                    let arg = r1 * kcn_inv_rc_table[pair] - KCN;
                    let fac = dedcn_sum * coeff_table[pair] * (-arg * arg).exp() / r1;
                    let gx = fac * dx;
                    let gy = fac * dy;
                    let gz = fac * dz;
                    gix += gx;
                    giy += gy;
                    giz += gz;
                    gradient[[jat, 0]] -= gx;
                    gradient[[jat, 1]] -= gy;
                    gradient[[jat, 2]] -= gz;
                }
                gradient[[iat, 0]] += gix;
                gradient[[iat, 1]] += giy;
                gradient[[iat, 2]] += giz;
            }
        }
        (true, Some(sigma)) => {
            for iat in 0..nat {
                let [xi, yi, zi] = positions[iat];
                let dedcn_i = dedcn[iat];
                let row = species[iat] * nsp;
                let mut gix = 0.0;
                let mut giy = 0.0;
                let mut giz = 0.0;
                for jat in 0..iat {
                    let dedcn_sum = dedcn_i + dedcn[jat];
                    if dedcn_sum == 0.0 {
                        continue;
                    }
                    let [xj, yj, zj] = positions[jat];
                    let dx = xi - xj;
                    let dy = yi - yj;
                    let dz = zi - zj;
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let pair = row + species[jat];
                    let r1 = r2.sqrt();
                    let arg = r1 * kcn_inv_rc_table[pair] - KCN;
                    let fac = dedcn_sum * coeff_table[pair] * (-arg * arg).exp() / r1;
                    let gx = fac * dx;
                    let gy = fac * dy;
                    let gz = fac * dz;
                    gix += gx;
                    giy += gy;
                    giz += gz;
                    gradient[[jat, 0]] -= gx;
                    gradient[[jat, 1]] -= gy;
                    gradient[[jat, 2]] -= gz;
                    s00 += gx * dx;
                    s01 += gx * dy;
                    s02 += gx * dz;
                    s11 += gy * dy;
                    s12 += gy * dz;
                    s22 += gz * dz;
                }
                gradient[[iat, 0]] += gix;
                gradient[[iat, 1]] += giy;
                gradient[[iat, 2]] += giz;
            }
            sigma[[0, 0]] += s00;
            sigma[[0, 1]] += s01;
            sigma[[0, 2]] += s02;
            sigma[[1, 0]] += s01;
            sigma[[1, 1]] += s11;
            sigma[[1, 2]] += s12;
            sigma[[2, 0]] += s02;
            sigma[[2, 1]] += s12;
            sigma[[2, 2]] += s22;
        }
        (false, None) => {
            // Self-images (iat == jat) contribute zero to Cartesian gradients.
            for iat in 0..nat {
                let [xi, yi, zi] = positions[iat];
                let dedcn_i = dedcn[iat];
                let row = species[iat] * nsp;
                let mut gix = 0.0;
                let mut giy = 0.0;
                let mut giz = 0.0;
                for jat in 0..iat {
                    let dedcn_sum = dedcn_i + dedcn[jat];
                    if dedcn_sum == 0.0 {
                        continue;
                    }
                    let [xj, yj, zj] = positions[jat];
                    let pair = row + species[jat];
                    let kcn_inv_rc = kcn_inv_rc_table[pair];
                    let scaled_coeff = dedcn_sum * coeff_table[pair];
                    let mut gjx = 0.0;
                    let mut gjy = 0.0;
                    let mut gjz = 0.0;
                    for &[tx, ty, tz] in trans {
                        let dx = xi - (xj + tx);
                        let dy = yi - (yj + ty);
                        let dz = zi - (zj + tz);
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 > cutoff2 || r2 < 1.0e-12 {
                            continue;
                        }
                        let r1 = r2.sqrt();
                        let arg = r1 * kcn_inv_rc - KCN;
                        let fac = scaled_coeff * (-arg * arg).exp() / r1;
                        let gx = fac * dx;
                        let gy = fac * dy;
                        let gz = fac * dz;
                        gix += gx;
                        giy += gy;
                        giz += gz;
                        gjx += gx;
                        gjy += gy;
                        gjz += gz;
                    }
                    gradient[[jat, 0]] -= gjx;
                    gradient[[jat, 1]] -= gjy;
                    gradient[[jat, 2]] -= gjz;
                }
                gradient[[iat, 0]] += gix;
                gradient[[iat, 1]] += giy;
                gradient[[iat, 2]] += giz;
            }
        }
        (false, Some(sigma)) => {
            for iat in 0..nat {
                let [xi, yi, zi] = positions[iat];
                let dedcn_i = dedcn[iat];
                let row = species[iat] * nsp;
                let mut gix = 0.0;
                let mut giy = 0.0;
                let mut giz = 0.0;
                for jat in 0..=iat {
                    let dedcn_sum = if iat == jat {
                        dedcn_i
                    } else {
                        dedcn_i + dedcn[jat]
                    };
                    if dedcn_sum == 0.0 {
                        continue;
                    }
                    let [xj, yj, zj] = positions[jat];
                    let pair = row + species[jat];
                    let kcn_inv_rc = kcn_inv_rc_table[pair];
                    let scaled_coeff = dedcn_sum * coeff_table[pair];
                    if iat != jat {
                        let mut gjx = 0.0;
                        let mut gjy = 0.0;
                        let mut gjz = 0.0;
                        for &[tx, ty, tz] in trans {
                            let dx = xi - (xj + tx);
                            let dy = yi - (yj + ty);
                            let dz = zi - (zj + tz);
                            let r2 = dx * dx + dy * dy + dz * dz;
                            if r2 > cutoff2 || r2 < 1.0e-12 {
                                continue;
                            }
                            let r1 = r2.sqrt();
                            let arg = r1 * kcn_inv_rc - KCN;
                            let fac = scaled_coeff * (-arg * arg).exp() / r1;
                            let gx = fac * dx;
                            let gy = fac * dy;
                            let gz = fac * dz;
                            gix += gx;
                            giy += gy;
                            giz += gz;
                            gjx += gx;
                            gjy += gy;
                            gjz += gz;
                            s00 += gx * dx;
                            s01 += gx * dy;
                            s02 += gx * dz;
                            s11 += gy * dy;
                            s12 += gy * dz;
                            s22 += gz * dz;
                        }
                        gradient[[jat, 0]] -= gjx;
                        gradient[[jat, 1]] -= gjy;
                        gradient[[jat, 2]] -= gjz;
                    } else {
                        for &[tx, ty, tz] in trans {
                            let dx = -tx;
                            let dy = -ty;
                            let dz = -tz;
                            let r2 = dx * dx + dy * dy + dz * dz;
                            if r2 > cutoff2 || r2 < 1.0e-12 {
                                continue;
                            }
                            let r1 = r2.sqrt();
                            let arg = r1 * kcn_inv_rc - KCN;
                            let fac = scaled_coeff * (-arg * arg).exp() / r1;
                            let gx = fac * dx;
                            let gy = fac * dy;
                            let gz = fac * dz;
                            s00 += gx * dx;
                            s01 += gx * dy;
                            s02 += gx * dz;
                            s11 += gy * dy;
                            s12 += gy * dz;
                            s22 += gz * dz;
                        }
                    }
                }
                gradient[[iat, 0]] += gix;
                gradient[[iat, 1]] += giy;
                gradient[[iat, 2]] += giz;
            }
            sigma[[0, 0]] += s00;
            sigma[[0, 1]] += s01;
            sigma[[0, 2]] += s02;
            sigma[[1, 0]] += s01;
            sigma[[1, 1]] += s11;
            sigma[[1, 2]] += s12;
            sigma[[2, 0]] += s02;
            sigma[[2, 1]] += s12;
            sigma[[2, 2]] += s22;
        }
    }
}

/// Compute coordination numbers using the D4 model parameter set for a full structure.
pub fn get_coordination_number_d4(
    structure: &Structure,
    _model: &crate::d4::model::D4Model,
    cutoff: f64,
) -> Vec<f64> {
    if structure.natoms == 0 {
        return Vec::new();
    }

    let nat = structure.natoms;
    let max_atomic_number = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .max()
        .expect("non-empty D4 structure has no maximum atomic number");

    let at: Vec<usize> = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .collect();

    let mut xyz = Array2::zeros((3, nat));
    for iat in 0..nat {
        xyz[[0, iat]] = structure.positions[iat].x;
        xyz[[1, iat]] = structure.positions[iat].y;
        xyz[[2, iat]] = structure.positions[iat].z;
    }

    let trans = get_lattice_points(structure.periodic, &structure.lattice, cutoff);
    let mut rcov = vec![0.0; max_atomic_number + 1];
    let mut en = vec![0.0; max_atomic_number + 1];

    for element in structure.elements.iter() {
        let atomic_num = element.atomic_number() as usize;
        rcov[atomic_num] = (4.0 / 3.0) * covalent_radius_full(atomic_num);
        en[atomic_num] = electronegativity(atomic_num);
    }

    let mut cn = Array1::zeros(nat);
    get_coordination_number(
        nat, &at, &xyz, &trans, cutoff, &rcov, &en, &mut cn, None, None,
    );

    cn.to_vec()
}

/// Calculate coordination number without derivatives.
fn ncoord_erf(
    nat: usize,
    at: &[usize],
    xyz: &Array2<f64>,
    trans: &Array2<f64>,
    cutoff: f64,
    rcov: &[f64],
    en: Option<&[f64]>,
    cn: &mut Array1<f64>,
) {
    let cutoff2 = cutoff * cutoff;
    let ntrans = trans.shape()[1];

    // Initialize CN to zero
    cn.fill(0.0);

    for iat in 0..nat {
        let izp = at[iat];

        for jat in 0..=iat {
            let jzp = at[jat];

            // Electronegativity weighting factor
            let den = en.map_or(1.0, |en| {
                let en_diff = (en[izp] - en[jzp]).abs();
                K4 * (-((en_diff + K5).powi(2)) / K6).exp()
            });

            for itr in 0..ntrans {
                // Calculate distance vector
                let tx = trans[[0, itr]];
                let ty = trans[[1, itr]];
                let tz = trans[[2, itr]];

                let rij_x = xyz[[0, iat]] - (xyz[[0, jat]] + tx);
                let rij_y = xyz[[1, iat]] - (xyz[[1, jat]] + ty);
                let rij_z = xyz[[2, iat]] - (xyz[[2, jat]] + tz);

                let r2 = rij_x * rij_x + rij_y * rij_y + rij_z * rij_z;

                if r2 > cutoff2 || r2 < 1.0e-12 {
                    continue;
                }

                let r1 = r2.sqrt();
                let rc = rcov[izp] + rcov[jzp];

                let countf = den * erf_count(KCN, r1, rc);

                cn[iat] += countf;
                if iat != jat {
                    cn[jat] += countf;
                }
            }
        }
    }
}

/// Calculate coordination number with derivatives.
fn ncoord_derf(
    nat: usize,
    at: &[usize],
    xyz: &Array2<f64>,
    trans: &Array2<f64>,
    cutoff: f64,
    rcov: &[f64],
    en: Option<&[f64]>,
    cn: &mut Array1<f64>,
    dcndr: &mut Array3<f64>,
    dcndl: &mut Array3<f64>,
) {
    let cutoff2 = cutoff * cutoff;
    let ntrans = trans.shape()[1];
    let sqrtpi = PI.sqrt();

    // Initialize outputs to zero
    cn.fill(0.0);
    dcndr.fill(0.0);
    dcndl.fill(0.0);

    for iat in 0..nat {
        let izp = at[iat];

        for jat in 0..=iat {
            let jzp = at[jat];

            // Electronegativity weighting factor
            let den = en.map_or(1.0, |en| {
                let en_diff = (en[izp] - en[jzp]).abs();
                K4 * (-((en_diff + K5).powi(2)) / K6).exp()
            });

            for itr in 0..ntrans {
                // Calculate distance vector
                let tx = trans[[0, itr]];
                let ty = trans[[1, itr]];
                let tz = trans[[2, itr]];

                let rij_x = xyz[[0, iat]] - (xyz[[0, jat]] + tx);
                let rij_y = xyz[[1, iat]] - (xyz[[1, jat]] + ty);
                let rij_z = xyz[[2, iat]] - (xyz[[2, jat]] + tz);

                let r2 = rij_x * rij_x + rij_y * rij_y + rij_z * rij_z;

                if r2 > cutoff2 || r2 < 1.0e-12 {
                    continue;
                }

                let r1 = r2.sqrt();
                let rc = rcov[izp] + rcov[jzp];

                let countf = den * erf_count(KCN, r1, rc);
                let countd_scalar = den * derf_count(KCN, r1, rc, sqrtpi);

                let countd_x = countd_scalar * rij_x / r1;
                let countd_y = countd_scalar * rij_y / r1;
                let countd_z = countd_scalar * rij_z / r1;

                // Update CN
                cn[iat] += countf;
                if iat != jat {
                    cn[jat] += countf;
                }

                // Update dcndr
                // dcndr(:, iat, iat) += countd
                dcndr[[0, iat, iat]] += countd_x;
                dcndr[[1, iat, iat]] += countd_y;
                dcndr[[2, iat, iat]] += countd_z;

                // dcndr(:, jat, jat) -= countd
                dcndr[[0, jat, jat]] -= countd_x;
                dcndr[[1, jat, jat]] -= countd_y;
                dcndr[[2, jat, jat]] -= countd_z;

                // dcndr(:, iat, jat) += countd
                dcndr[[0, iat, jat]] += countd_x;
                dcndr[[1, iat, jat]] += countd_y;
                dcndr[[2, iat, jat]] += countd_z;

                // dcndr(:, jat, iat) -= countd
                dcndr[[0, jat, iat]] -= countd_x;
                dcndr[[1, jat, iat]] -= countd_y;
                dcndr[[2, jat, iat]] -= countd_z;

                // Update dcndl (sigma = countd * rij)
                let sigma_xx = countd_x * rij_x;
                let sigma_xy = countd_x * rij_y;
                let sigma_xz = countd_x * rij_z;
                let sigma_yx = countd_y * rij_x;
                let sigma_yy = countd_y * rij_y;
                let sigma_yz = countd_y * rij_z;
                let sigma_zx = countd_z * rij_x;
                let sigma_zy = countd_z * rij_y;
                let sigma_zz = countd_z * rij_z;

                dcndl[[0, 0, iat]] += sigma_xx;
                dcndl[[0, 1, iat]] += sigma_xy;
                dcndl[[0, 2, iat]] += sigma_xz;
                dcndl[[1, 0, iat]] += sigma_yx;
                dcndl[[1, 1, iat]] += sigma_yy;
                dcndl[[1, 2, iat]] += sigma_yz;
                dcndl[[2, 0, iat]] += sigma_zx;
                dcndl[[2, 1, iat]] += sigma_zy;
                dcndl[[2, 2, iat]] += sigma_zz;

                if iat != jat {
                    dcndl[[0, 0, jat]] += sigma_xx;
                    dcndl[[0, 1, jat]] += sigma_xy;
                    dcndl[[0, 2, jat]] += sigma_xz;
                    dcndl[[1, 0, jat]] += sigma_yx;
                    dcndl[[1, 1, jat]] += sigma_yy;
                    dcndl[[1, 2, jat]] += sigma_yz;
                    dcndl[[2, 0, jat]] += sigma_zx;
                    dcndl[[2, 1, jat]] += sigma_zy;
                    dcndl[[2, 2, jat]] += sigma_zz;
                }
            }
        }
    }
}

fn get_lattice_points(
    periodic: PeriodicBoundary,
    lattice: &Option<mctc::io::Lattice>,
    cutoff: f64,
) -> Array2<f64> {
    let mut translations = vec![[0.0_f64; 3]];

    if let Some(lattice) = lattice {
        let a = lattice.vectors.column(0);
        let b = lattice.vectors.column(1);
        let c = lattice.vectors.column(2);

        let a_len = a.norm();
        let b_len = b.norm();
        let c_len = c.norm();

        let na = ((cutoff / a_len).ceil() as isize).max(0);
        let nb = ((cutoff / b_len).ceil() as isize).max(0);
        let nc = ((cutoff / c_len).ceil() as isize).max(0);

        let (ia_range, ib_range, ic_range) = match periodic {
            PeriodicBoundary::None => (0..=0, 0..=0, 0..=0),
            PeriodicBoundary::Chain => (-na..=na, 0..=0, 0..=0),
            PeriodicBoundary::Slab => (-na..=na, -nb..=nb, 0..=0),
            PeriodicBoundary::Bulk => (-na..=na, -nb..=nb, -nc..=nc),
        };

        translations.clear();
        for ia in ia_range {
            for ib in ib_range.clone() {
                for ic in ic_range.clone() {
                    let tx = ia as f64 * a[0] + ib as f64 * b[0] + ic as f64 * c[0];
                    let ty = ia as f64 * a[1] + ib as f64 * b[1] + ic as f64 * c[1];
                    let tz = ia as f64 * a[2] + ib as f64 * b[2] + ic as f64 * c[2];
                    translations.push([tx, ty, tz]);
                }
            }
        }
    }

    let n = translations.len();
    let mut trans = Array2::zeros((3, n));
    for (idx, vec) in translations.iter().enumerate() {
        trans[[0, idx]] = vec[0];
        trans[[1, idx]] = vec[1];
        trans[[2, idx]] = vec[2];
    }
    trans
}

/// Error function counting function for coordination number contributions.
///
/// # Arguments
///
/// * `k` - Steepness of the counting function
/// * `r` - Current distance
/// * `r0` - Cutoff radius (sum of covalent radii)
///
/// # Returns
///
/// The counting function value
fn erf_count(k: f64, r: f64, r0: f64) -> f64 {
    0.5 * (1.0 + libm::erf(-k * (r - r0) / r0))
}

/// Derivative of the counting function w.r.t. the distance.
///
/// # Arguments
///
/// * `k` - Steepness of the counting function
/// * `r` - Current distance
/// * `r0` - Cutoff radius (sum of covalent radii)
/// * `sqrtpi` - Square root of pi (precomputed for efficiency)
///
/// # Returns
///
/// The derivative of the counting function
fn derf_count(k: f64, r: f64, r0: f64, sqrtpi: f64) -> f64 {
    -k / sqrtpi / r0 * (-k * k * (r - r0).powi(2) / r0.powi(2)).exp()
}

/// Radial derivatives of the unweighted D4 coordination count.
pub fn erf_count_radial_derivatives(r: f64, r0: f64) -> (f64, f64) {
    let first = derf_count(KCN, r, r0, std::f64::consts::PI.sqrt());
    let second = -2.0 * (KCN / r0).powi(2) * (r - r0) * first;
    (first, second)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_erf_count_and_h2_coordination_number() {
        {
            // At r = r0, the count should be 0.5
            let count = erf_count(7.5, 2.0, 2.0);
            assert!((count - 0.5).abs() < 1e-10);

            // At r << r0, count should be close to 1
            let count = erf_count(7.5, 0.1, 2.0);
            assert!(count > 0.99);

            // At r >> r0, count should be close to 0
            let count = erf_count(7.5, 10.0, 2.0);
            assert!(count < 0.01);
        }
        {
            // Test with a simple H2 molecule
            let nat = 2;
            let at = vec![1, 1]; // Hydrogen atoms
            let xyz = Array2::from_shape_vec(
                (3, 2),
                vec![
                    0.0, 0.0, // H1 x
                    0.0, 0.0, // H2 x
                    0.0, 1.4, // H1/H2 z (1.4 Bohr apart)
                ],
            )
            .unwrap();

            let trans = Array2::zeros((3, 1)); // No periodic images
            let cutoff = 50.0; // Large cutoff

            // Covalent radius of H in Bohr (need array indexed by atomic number)
            let rcov = vec![0.0, 1.05173450]; // Index 0 unused, 1 is H
            let en = vec![0.0, 1.180463]; // Electronegativity, index 0 unused

            let mut cn = Array1::zeros(nat);

            get_coordination_number(
                nat, &at, &xyz, &trans, cutoff, &rcov, &en, &mut cn, None, None,
            );

            // Each H should have a coordination number close to 1 (bonded to the other H)
            assert!(
                cn[0] > 0.5 && cn[0] < 1.5,
                "CN for H1 should be ~1, got {}",
                cn[0]
            );
            assert!(
                cn[1] > 0.5 && cn[1] < 1.5,
                "CN for H2 should be ~1, got {}",
                cn[1]
            );
        }
    }
}
