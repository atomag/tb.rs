// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Based on simple-dftd3 v1.2.1
// src/dftd3/damping/atm.f90
// (commit 3425201769e7c56e98e3831f9bdb7be71cfaec0d).
// The damping family selects the Cartesian gradient weights from v1.2.1 or upstream fix #180.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

#[cfg(test)]
use super::model::AtomicC6;
use super::model::D3Model;

const RS9: Real = 4.0 / 3.0;

/// Multiplicity of an unordered periodic triangle with repeated basis indices.
#[inline]
pub fn triple_scale(atom_i: usize, atom_j: usize, atom_k: usize) -> Real {
    if atom_i == atom_j {
        if atom_i == atom_k {
            1.0 / 6.0
        } else {
            0.5
        }
    } else if atom_i != atom_k && atom_j != atom_k {
        1.0
    } else {
        0.5
    }
}

#[inline]
pub(super) fn geometry_terms(
    r2_ij: Real,
    r2_ik: Real,
    r2_jk: Real,
    damping_radius_product: Real,
    exponent: Real,
) -> (Real, Real, Real, Real) {
    let distance_product_squared = r2_ij * r2_ik * r2_jk;
    let distance_product = distance_product_squared.sqrt();
    let distance_product_cubed = distance_product_squared * distance_product;
    let distance_product_fifth = distance_product_cubed * distance_product_squared;
    let damping =
        1.0 / (1.0 + 6.0 * (damping_radius_product / distance_product).powf(exponent / 3.0));
    let angular =
        0.375 * (r2_ij + r2_jk - r2_ik) * (r2_ij - r2_jk + r2_ik) * (-r2_ij + r2_jk + r2_ik)
            / distance_product_fifth
            + 1.0 / distance_product_cubed;
    (angular, damping, distance_product_fifth, distance_product)
}

#[cfg(test)]
pub(super) fn add_three_body_energy(
    s9: Real,
    alp: Real,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
) {
    if s9.abs() < Real::EPSILON {
        return;
    }

    let natoms = structure.natoms;
    let cutoff_squared = cutoff * cutoff;
    let exponent = alp + 2.0;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6[atom_j * natoms + atom_i];
            let r0_ij = RS9 * model.vdw_radius(atom_j, atom_i);
            for translation_j in translations {
                let vector_ij = [
                    position_j.x + translation_j[0] - position_i.x,
                    position_j.y + translation_j[1] - position_i.y,
                    position_j.z + translation_j[2] - position_i.z,
                ];
                let r2_ij = squared_norm(vector_ij);
                if r2_ij > cutoff_squared || r2_ij < Real::EPSILON {
                    continue;
                }
                for atom_k in 0..=atom_j {
                    let position_k = structure.positions[atom_k];
                    let c6_ik = c6[atom_k * natoms + atom_i];
                    let c6_jk = c6[atom_k * natoms + atom_j];
                    let c9 = -s9 * (c6_ij * c6_ik * c6_jk).abs().sqrt();
                    let r0 = r0_ij
                        * (RS9 * model.vdw_radius(atom_k, atom_i))
                        * (RS9 * model.vdw_radius(atom_k, atom_j));
                    let multiplicity = triple_scale(atom_i, atom_j, atom_k);
                    for translation_k in translations {
                        let vector_ik = [
                            position_k.x + translation_k[0] - position_i.x,
                            position_k.y + translation_k[1] - position_i.y,
                            position_k.z + translation_k[2] - position_i.z,
                        ];
                        let r2_ik = squared_norm(vector_ik);
                        if r2_ik > cutoff_squared || r2_ik < Real::EPSILON {
                            continue;
                        }
                        let vector_jk = [
                            position_k.x + translation_k[0] - position_j.x - translation_j[0],
                            position_k.y + translation_k[1] - position_j.y - translation_j[1],
                            position_k.z + translation_k[2] - position_j.z - translation_j[2],
                        ];
                        let r2_jk = squared_norm(vector_jk);
                        if r2_jk > cutoff_squared || r2_jk < Real::EPSILON {
                            continue;
                        }

                        let (angular, damping, _, _) =
                            geometry_terms(r2_ij, r2_ik, r2_jk, r0, exponent);
                        let triple_energy = angular * damping * c9 * multiplicity;
                        let atom_energy = -triple_energy / 3.0;
                        energies[atom_i] += atom_energy;
                        energies[atom_j] += atom_energy;
                        energies[atom_k] += atom_energy;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn add_three_body_derivatives(
    s9: Real,
    alp: Real,
    cartesian_multiplicity: bool,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &AtomicC6,
    energies: &mut [Real],
    energy_derivative_cn: &mut [Real],
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) {
    if s9.abs() < Real::EPSILON {
        return;
    }

    let natoms = structure.natoms;
    let cutoff_squared = cutoff * cutoff;
    let exponent = alp + 2.0;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6.values[atom_j * natoms + atom_i];
            let r0_ij = RS9 * model.vdw_radius(atom_j, atom_i);
            for translation_j in translations {
                let vector_ij = [
                    position_j.x + translation_j[0] - position_i.x,
                    position_j.y + translation_j[1] - position_i.y,
                    position_j.z + translation_j[2] - position_i.z,
                ];
                let r2_ij = squared_norm(vector_ij);
                if r2_ij > cutoff_squared || r2_ij < Real::EPSILON {
                    continue;
                }
                for atom_k in 0..=atom_j {
                    let position_k = structure.positions[atom_k];
                    let c6_ik = c6.values[atom_k * natoms + atom_i];
                    let c6_jk = c6.values[atom_k * natoms + atom_j];
                    let c9 = -s9 * (c6_ij * c6_ik * c6_jk).abs().sqrt();
                    let r0 = r0_ij
                        * (RS9 * model.vdw_radius(atom_k, atom_i))
                        * (RS9 * model.vdw_radius(atom_k, atom_j));
                    let multiplicity = triple_scale(atom_i, atom_j, atom_k);
                    let gradient_multiplicity = if cartesian_multiplicity {
                        multiplicity
                    } else {
                        1.0
                    };
                    for translation_k in translations {
                        let vector_ik = [
                            position_k.x + translation_k[0] - position_i.x,
                            position_k.y + translation_k[1] - position_i.y,
                            position_k.z + translation_k[2] - position_i.z,
                        ];
                        let r2_ik = squared_norm(vector_ik);
                        if r2_ik > cutoff_squared || r2_ik < Real::EPSILON {
                            continue;
                        }
                        let vector_jk = [
                            position_k.x + translation_k[0] - position_j.x - translation_j[0],
                            position_k.y + translation_k[1] - position_j.y - translation_j[1],
                            position_k.z + translation_k[2] - position_j.z - translation_j[2],
                        ];
                        let r2_jk = squared_norm(vector_jk);
                        if r2_jk > cutoff_squared || r2_jk < Real::EPSILON {
                            continue;
                        }

                        let (angular, damping, r5, distance_product) =
                            geometry_terms(r2_ij, r2_ik, r2_jk, r0, exponent);
                        let rr = angular * damping;
                        let damping_derivative = -2.0
                            * exponent
                            * (r0 / distance_product).powf(exponent / 3.0)
                            * damping
                            * damping;

                        let derivative_ij = angular_derivative(r2_ij, r2_jk, r2_ik, r5);
                        let derivative_ik = angular_derivative(r2_ik, r2_jk, r2_ij, r5);
                        let derivative_jk = angular_derivative(r2_jk, r2_ik, r2_ij, r5);
                        let gradient_ij = scaled_vector(
                            vector_ij,
                            c9 * (-derivative_ij * damping + angular * damping_derivative) / r2_ij,
                        );
                        let gradient_ik = scaled_vector(
                            vector_ik,
                            c9 * (-derivative_ik * damping + angular * damping_derivative) / r2_ik,
                        );
                        let gradient_jk = scaled_vector(
                            vector_jk,
                            c9 * (-derivative_jk * damping + angular * damping_derivative) / r2_jk,
                        );

                        let triple_energy = rr * c9 * multiplicity;
                        let atom_energy = -triple_energy / 3.0;
                        energies[atom_i] += atom_energy;
                        energies[atom_j] += atom_energy;
                        energies[atom_k] += atom_energy;

                        for cartesian in 0..3 {
                            gradient[[atom_i, cartesian]] -= gradient_multiplicity
                                * (gradient_ij[cartesian] + gradient_ik[cartesian]);
                            gradient[[atom_j, cartesian]] += gradient_multiplicity
                                * (gradient_ij[cartesian] - gradient_jk[cartesian]);
                            gradient[[atom_k, cartesian]] += gradient_multiplicity
                                * (gradient_ik[cartesian] + gradient_jk[cartesian]);
                        }
                        for row in 0..3 {
                            for column in 0..3 {
                                sigma[[row, column]] += multiplicity
                                    * (gradient_ij[row] * vector_ij[column]
                                        + gradient_ik[row] * vector_ik[column]
                                        + gradient_jk[row] * vector_jk[column]);
                            }
                        }

                        energy_derivative_cn[atom_i] -= 0.5
                            * triple_energy
                            * (c6.derivatives[atom_i * natoms + atom_j] / c6_ij
                                + c6.derivatives[atom_i * natoms + atom_k] / c6_ik);
                        energy_derivative_cn[atom_j] -= 0.5
                            * triple_energy
                            * (c6.derivatives[atom_j * natoms + atom_i] / c6_ij
                                + c6.derivatives[atom_j * natoms + atom_k] / c6_jk);
                        energy_derivative_cn[atom_k] -= 0.5
                            * triple_energy
                            * (c6.derivatives[atom_k * natoms + atom_i] / c6_ik
                                + c6.derivatives[atom_k * natoms + atom_j] / c6_jk);
                    }
                }
            }
        }
    }
}

pub(super) fn pairwise_three_body(
    s9: Real,
    alp: Real,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
) -> Array2<Real> {
    let natoms = structure.natoms;
    let mut pairwise = Array2::zeros((natoms, natoms));
    if s9.abs() < Real::EPSILON {
        return pairwise;
    }

    let cutoff_squared = cutoff * cutoff;
    let exponent = alp + 2.0;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6[atom_j * natoms + atom_i];
            let r0_ij = RS9 * model.vdw_radius(atom_j, atom_i);
            for translation_j in translations {
                let vector_ij = [
                    position_j.x + translation_j[0] - position_i.x,
                    position_j.y + translation_j[1] - position_i.y,
                    position_j.z + translation_j[2] - position_i.z,
                ];
                let r2_ij = squared_norm(vector_ij);
                if r2_ij > cutoff_squared || r2_ij < Real::EPSILON {
                    continue;
                }
                for atom_k in 0..=atom_j {
                    let position_k = structure.positions[atom_k];
                    let c6_ik = c6[atom_k * natoms + atom_i];
                    let c6_jk = c6[atom_k * natoms + atom_j];
                    let c9 = -s9 * (c6_ij * c6_ik * c6_jk).abs().sqrt();
                    let r0 = r0_ij
                        * (RS9 * model.vdw_radius(atom_k, atom_i))
                        * (RS9 * model.vdw_radius(atom_k, atom_j));
                    let multiplicity = triple_scale(atom_i, atom_j, atom_k);
                    for translation_k in translations {
                        let vector_ik = [
                            position_k.x + translation_k[0] - position_i.x,
                            position_k.y + translation_k[1] - position_i.y,
                            position_k.z + translation_k[2] - position_i.z,
                        ];
                        let r2_ik = squared_norm(vector_ik);
                        if r2_ik > cutoff_squared || r2_ik < Real::EPSILON {
                            continue;
                        }
                        let vector_jk = [
                            position_k.x + translation_k[0] - position_j.x - translation_j[0],
                            position_k.y + translation_k[1] - position_j.y - translation_j[1],
                            position_k.z + translation_k[2] - position_j.z - translation_j[2],
                        ];
                        let r2_jk = squared_norm(vector_jk);
                        if r2_jk > cutoff_squared || r2_jk < Real::EPSILON {
                            continue;
                        }
                        let (angular, damping, _, _) =
                            geometry_terms(r2_ij, r2_ik, r2_jk, r0, exponent);
                        let energy = angular * damping * c9 * multiplicity / 6.0;
                        pairwise[[atom_j, atom_i]] -= energy;
                        pairwise[[atom_k, atom_i]] -= energy;
                        pairwise[[atom_i, atom_j]] -= energy;
                        pairwise[[atom_k, atom_j]] -= energy;
                        pairwise[[atom_i, atom_k]] -= energy;
                        pairwise[[atom_j, atom_k]] -= energy;
                    }
                }
            }
        }
    }
    pairwise
}

#[inline]
fn squared_norm(vector: [Real; 3]) -> Real {
    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]
}

/// `(alp + 2) / 3` of the default `alp = 14`; selects the exact integer-power path.
pub(super) const DEFAULT_THIRD: Real = 16.0 / 3.0;

/// Pair damping factor `ratio^third` with `ratio = r0_ab / r_ab`.
/// For `third = 16/3` this is `cbrt(ratio)^16`: one `cbrt` and four squarings
/// instead of `powf`. The triple power is the product of its three pair factors.
#[inline]
pub(super) fn pair_power(ratio: Real, third: Real) -> Real {
    if third == DEFAULT_THIRD {
        let u = ratio.cbrt();
        let u2 = u * u;
        let u4 = u2 * u2;
        let u8 = u4 * u4;
        u8 * u8
    } else {
        ratio.powf(third)
    }
}

/// Source-form combined power for products that leave the normal range.
#[inline]
pub(super) fn combined_power(r2_ij: Real, r2_ik: Real, r2_jk: Real, r0: Real, third: Real) -> Real {
    (r0 / (r2_ij * r2_ik * r2_jk).sqrt()).powf(third)
}

/// Logarithmic C6 derivatives `(dc6_ij / c6, dc6_ji / c6)` for one pair.
/// Guards `c6 == 0.0` so zero reference C6 entries never poison `dedcn` with `NaN`,
/// and uses one reciprocal on the normal path with a direct-division fallback for
/// subnormal `c6`.
#[inline]
pub(super) fn pair_dlog(c6: Real, dc6_ij: Real, dc6_ji: Real) -> [Real; 2] {
    if c6 == 0.0 {
        return [0.0, 0.0];
    }
    let inv = 1.0 / c6;
    if inv.is_finite() {
        [dc6_ij * inv, dc6_ji * inv]
    } else {
        [dc6_ij / c6, dc6_ji / c6]
    }
}

/// Stack micro-batch width: 4x 128-bit NEON (`f64x2`) vectors.
pub(super) const LANE: usize = 8;

/// 2^-512: rescales `1 + 6p` so the shared periodic reciprocal never overflows.
pub(super) const DAMPING_RESCALE: Real = Real::from_bits((1023 - 512) << 52);

/// Largest damping power handed to the triangle micro-kernels so `p * f` stays finite.
pub(super) const POWER_LIMIT: Real = 1.0e300;

/// Two-lane `f64` SIMD vector backed by ARM64 NEON (`float64x2_t`) on `aarch64`
/// and a portable `[Real; 2]` fallback elsewhere.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[derive(Clone, Copy)]
pub(super) struct F64x2(core::arch::aarch64::float64x2_t);

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl F64x2 {
    #[inline(always)]
    pub(super) fn splat(v: Real) -> Self {
        // SAFETY: guarded by `cfg(all(target_arch = "aarch64", target_feature = "neon"))`.
        unsafe { Self(core::arch::aarch64::vdupq_n_f64(v)) }
    }
    #[inline(always)]
    pub(super) fn load(a: &[Real; 2]) -> Self {
        // SAFETY: `a` points to two valid `f64` elements.
        unsafe { Self(core::arch::aarch64::vld1q_f64(a.as_ptr())) }
    }
    #[inline(always)]
    pub(super) fn store(self, a: &mut [Real; 2]) {
        // SAFETY: `a` points to two writable `f64` elements.
        unsafe { core::arch::aarch64::vst1q_f64(a.as_mut_ptr(), self.0) }
    }
    #[inline(always)]
    pub(super) fn add(self, rhs: Self) -> Self {
        unsafe { Self(core::arch::aarch64::vaddq_f64(self.0, rhs.0)) }
    }
    #[inline(always)]
    pub(super) fn sub(self, rhs: Self) -> Self {
        unsafe { Self(core::arch::aarch64::vsubq_f64(self.0, rhs.0)) }
    }
    #[inline(always)]
    pub(super) fn mul(self, rhs: Self) -> Self {
        unsafe { Self(core::arch::aarch64::vmulq_f64(self.0, rhs.0)) }
    }
    #[inline(always)]
    pub(super) fn div(self, rhs: Self) -> Self {
        unsafe { Self(core::arch::aarch64::vdivq_f64(self.0, rhs.0)) }
    }
    #[inline(always)]
    pub(super) fn sqrt(self) -> Self {
        unsafe { Self(core::arch::aarch64::vsqrtq_f64(self.0)) }
    }
    /// `self * b + c` (fused multiply-add).
    #[inline(always)]
    pub(super) fn mul_add(self, b: Self, c: Self) -> Self {
        unsafe { Self(core::arch::aarch64::vfmaq_f64(c.0, self.0, b.0)) }
    }
    /// `c - self * b` (fused multiply-subtract).
    #[inline(always)]
    pub(super) fn neg_mul_add(self, b: Self, c: Self) -> Self {
        unsafe { Self(core::arch::aarch64::vfmsq_f64(c.0, self.0, b.0)) }
    }
    /// Lane-wise `if self > thresh { on_true } else { on_false }`.
    #[inline(always)]
    pub(super) fn select_gt(self, thresh: Self, on_true: Self, on_false: Self) -> Self {
        unsafe {
            let mask = core::arch::aarch64::vcgtq_f64(self.0, thresh.0);
            Self(core::arch::aarch64::vbslq_f64(mask, on_true.0, on_false.0))
        }
    }
    #[inline(always)]
    pub(super) fn hsum(self) -> Real {
        unsafe { core::arch::aarch64::vaddvq_f64(self.0) }
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[derive(Clone, Copy)]
pub(super) struct F64x2([Real; 2]);

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
impl F64x2 {
    #[inline(always)]
    pub(super) fn splat(v: Real) -> Self {
        Self([v, v])
    }
    #[inline(always)]
    pub(super) fn load(a: &[Real; 2]) -> Self {
        Self(*a)
    }
    #[inline(always)]
    pub(super) fn store(self, a: &mut [Real; 2]) {
        *a = self.0;
    }
    #[inline(always)]
    pub(super) fn add(self, rhs: Self) -> Self {
        Self([self.0[0] + rhs.0[0], self.0[1] + rhs.0[1]])
    }
    #[inline(always)]
    pub(super) fn sub(self, rhs: Self) -> Self {
        Self([self.0[0] - rhs.0[0], self.0[1] - rhs.0[1]])
    }
    #[inline(always)]
    pub(super) fn mul(self, rhs: Self) -> Self {
        Self([self.0[0] * rhs.0[0], self.0[1] * rhs.0[1]])
    }
    #[inline(always)]
    pub(super) fn div(self, rhs: Self) -> Self {
        Self([self.0[0] / rhs.0[0], self.0[1] / rhs.0[1]])
    }
    #[inline(always)]
    pub(super) fn sqrt(self) -> Self {
        Self([self.0[0].sqrt(), self.0[1].sqrt()])
    }
    #[inline(always)]
    pub(super) fn mul_add(self, b: Self, c: Self) -> Self {
        Self([self.0[0] * b.0[0] + c.0[0], self.0[1] * b.0[1] + c.0[1]])
    }
    #[inline(always)]
    pub(super) fn neg_mul_add(self, b: Self, c: Self) -> Self {
        Self([c.0[0] - self.0[0] * b.0[0], c.0[1] - self.0[1] * b.0[1]])
    }
    #[inline(always)]
    pub(super) fn select_gt(self, thresh: Self, on_true: Self, on_false: Self) -> Self {
        Self([
            if self.0[0] > thresh.0[0] {
                on_true.0[0]
            } else {
                on_false.0[0]
            },
            if self.0[1] > thresh.0[1] {
                on_true.0[1]
            } else {
                on_false.0[1]
            },
        ])
    }
    #[inline(always)]
    pub(super) fn hsum(self) -> Real {
        self.0[0] + self.0[1]
    }
}

/// 2-lane SIMD molecular energy kernel:
/// `E = (c9_e * w_p) * ((u v w + (8/3) a b c) / (1 + six_p_ij * p_p))`.
#[inline(always)]
pub(super) fn eval_mol_energy_v2(
    va: F64x2,
    v83a: F64x2,
    vc9e: F64x2,
    vsixp: F64x2,
    v1: F64x2,
    b: F64x2,
    c: F64x2,
    p_p: F64x2,
    w_p: F64x2,
) -> F64x2 {
    let f = v1.div(vsixp.mul_add(p_p, v1));
    let u = b.add(c).sub(va);
    let v = va.add(c).sub(b);
    let w = va.add(b).sub(c);
    let h = u.mul(v).mul_add(w, v83a.mul(b.mul(c)));
    vc9e.mul(w_p).mul(f.mul(h))
}

/// Fixed 8-lane (4x `F64x2`) molecular energy micro-kernel.
#[inline(always)]
pub(super) fn eval_mol_energy_8(
    a: Real,
    c9_e: Real,
    six_p_ij: Real,
    r2_ik: &[Real; LANE],
    r2_jk: &[Real; LANE],
    p_p: &[Real; LANE],
    w_p: &[Real; LANE],
) -> [Real; LANE] {
    let va = F64x2::splat(a);
    let v83a = F64x2::splat((8.0 / 3.0) * a);
    let vc9e = F64x2::splat(c9_e);
    let vsixp = F64x2::splat(six_p_ij);
    let v1 = F64x2::splat(1.0);
    let mut out = [0.0; LANE];
    let e0 = eval_mol_energy_v2(
        va,
        v83a,
        vc9e,
        vsixp,
        v1,
        F64x2::load(r2_ik[0..2].try_into().unwrap()),
        F64x2::load(r2_jk[0..2].try_into().unwrap()),
        F64x2::load(p_p[0..2].try_into().unwrap()),
        F64x2::load(w_p[0..2].try_into().unwrap()),
    );
    let e1 = eval_mol_energy_v2(
        va,
        v83a,
        vc9e,
        vsixp,
        v1,
        F64x2::load(r2_ik[2..4].try_into().unwrap()),
        F64x2::load(r2_jk[2..4].try_into().unwrap()),
        F64x2::load(p_p[2..4].try_into().unwrap()),
        F64x2::load(w_p[2..4].try_into().unwrap()),
    );
    let e2 = eval_mol_energy_v2(
        va,
        v83a,
        vc9e,
        vsixp,
        v1,
        F64x2::load(r2_ik[4..6].try_into().unwrap()),
        F64x2::load(r2_jk[4..6].try_into().unwrap()),
        F64x2::load(p_p[4..6].try_into().unwrap()),
        F64x2::load(w_p[4..6].try_into().unwrap()),
    );
    let e3 = eval_mol_energy_v2(
        va,
        v83a,
        vc9e,
        vsixp,
        v1,
        F64x2::load(r2_ik[6..8].try_into().unwrap()),
        F64x2::load(r2_jk[6..8].try_into().unwrap()),
        F64x2::load(p_p[6..8].try_into().unwrap()),
        F64x2::load(w_p[6..8].try_into().unwrap()),
    );
    e0.store((&mut out[0..2]).try_into().unwrap());
    e1.store((&mut out[2..4]).try_into().unwrap());
    e2.store((&mut out[4..6]).try_into().unwrap());
    e3.store((&mut out[6..8]).try_into().unwrap());
    out
}

/// 1-lane scalar molecular energy kernel for odd remainders.
#[inline(always)]
pub(super) fn eval_mol_energy_1(
    a: Real,
    c9_e: Real,
    six_p_ij: Real,
    b: Real,
    c: Real,
    p_p: Real,
    w_p: Real,
) -> Real {
    let f = 1.0 / (1.0 + six_p_ij * p_p);
    let u = b + c - a;
    let v = a + c - b;
    let w = a + b - c;
    let h = u * v * w + ((8.0 / 3.0) * a) * (b * c);
    (c9_e * w_p) * (f * h)
}

/// 2-lane SIMD molecular energy+force kernel.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_mol_grad_v2(
    va: F64x2,
    v2a: F64x2,
    v83a: F64x2,
    vir2a: F64x2,
    vexp: F64x2,
    vc9e: F64x2,
    vpij: F64x2,
    v1: F64x2,
    v6: F64x2,
    vn15: F64x2,
    vn2: F64x2,
    b: F64x2,
    c: F64x2,
    ir2_ik: F64x2,
    ir2_jk: F64x2,
    p_p: F64x2,
    w_p: F64x2,
) -> (F64x2, F64x2, F64x2, F64x2) {
    let p = vpij.mul(p_p);
    let f = v1.div(v6.mul_add(p, v1));
    let u = b.add(c).sub(va);
    let v = va.add(c).sub(b);
    let w = va.add(b).sub(c);
    let pp = u.mul(v).mul(w);
    let h = v83a.mul(b.mul(c)).add(pp);
    let ct38 = vc9e.mul(w_p).mul(f);
    let e = ct38.mul(h);
    let k = vn2.mul(ct38);
    let m = p.mul(f).mul_add(vexp, vn15).mul(h).sub(pp);
    let fij = k.mul(vir2a.mul_add(m, v.neg_mul_add(w, v2a.mul(u))));
    let fik = k.mul(ir2_ik.mul_add(m, u.neg_mul_add(w, b.add(b).mul(v))));
    let fjk = k.mul(ir2_jk.mul_add(m, u.neg_mul_add(v, c.add(c).mul(w))));
    (e, fij, fik, fjk)
}

/// Fixed 8-lane (4x `F64x2`) molecular energy+force micro-kernel.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_mol_grad_8(
    a: Real,
    ir2_ij: Real,
    exponent: Real,
    c9_e: Real,
    power_ij: Real,
    r2_ik: &[Real; LANE],
    r2_jk: &[Real; LANE],
    ir2_ik: &[Real; LANE],
    ir2_jk: &[Real; LANE],
    p_p: &[Real; LANE],
    w_p: &[Real; LANE],
) -> ([Real; LANE], [Real; LANE], [Real; LANE], [Real; LANE]) {
    let va = F64x2::splat(a);
    let v2a = F64x2::splat(a + a);
    let v83a = F64x2::splat((8.0 / 3.0) * a);
    let vir2a = F64x2::splat(ir2_ij);
    let vexp = F64x2::splat(exponent);
    let vc9e = F64x2::splat(c9_e);
    let vpij = F64x2::splat(power_ij);
    let v1 = F64x2::splat(1.0);
    let v6 = F64x2::splat(6.0);
    let vn15 = F64x2::splat(-1.5);
    let vn2 = F64x2::splat(-2.0);
    let mut e_out = [0.0; LANE];
    let mut fij_out = [0.0; LANE];
    let mut fik_out = [0.0; LANE];
    let mut fjk_out = [0.0; LANE];
    macro_rules! pair {
        ($lo:literal, $hi:literal) => {{
            let (e, fij, fik, fjk) = eval_mol_grad_v2(
                va,
                v2a,
                v83a,
                vir2a,
                vexp,
                vc9e,
                vpij,
                v1,
                v6,
                vn15,
                vn2,
                F64x2::load(r2_ik[$lo..$hi].try_into().unwrap()),
                F64x2::load(r2_jk[$lo..$hi].try_into().unwrap()),
                F64x2::load(ir2_ik[$lo..$hi].try_into().unwrap()),
                F64x2::load(ir2_jk[$lo..$hi].try_into().unwrap()),
                F64x2::load(p_p[$lo..$hi].try_into().unwrap()),
                F64x2::load(w_p[$lo..$hi].try_into().unwrap()),
            );
            e.store((&mut e_out[$lo..$hi]).try_into().unwrap());
            fij.store((&mut fij_out[$lo..$hi]).try_into().unwrap());
            fik.store((&mut fik_out[$lo..$hi]).try_into().unwrap());
            fjk.store((&mut fjk_out[$lo..$hi]).try_into().unwrap());
        }};
    }
    pair!(0, 2);
    pair!(2, 4);
    pair!(4, 6);
    pair!(6, 8);
    (e_out, fij_out, fik_out, fjk_out)
}

/// 1-lane scalar molecular energy+force kernel for odd remainders.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_mol_grad_1(
    a: Real,
    ir2_ij: Real,
    exponent: Real,
    c9_e: Real,
    power_ij: Real,
    b: Real,
    c: Real,
    ir2_ik: Real,
    ir2_jk: Real,
    p_p: Real,
    w_p: Real,
) -> (Real, Real, Real, Real) {
    let p = power_ij * p_p;
    let f = 1.0 / (1.0 + 6.0 * p);
    let u = b + c - a;
    let v = a + c - b;
    let w = a + b - c;
    let pp = u * v * w;
    let h = pp + ((8.0 / 3.0) * a) * (b * c);
    let ct38 = (c9_e * w_p) * f;
    let k = -2.0 * ct38;
    let m = (exponent * (p * f) - 1.5) * h - pp;
    (
        ct38 * h,
        k * ((a + a) * u - v * w + ir2_ij * m),
        k * ((b + b) * v - u * w + ir2_ik * m),
        k * ((c + c) * w - u * v + ir2_jk * m),
    )
}

/// 2-lane SIMD periodic unit-`c9` energy kernel (derives `ir_jk` from `r2_jk`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_periodic_energy_v2(
    va: F64x2,
    v83a: F64x2,
    vir_ij: F64x2,
    v1: F64x2,
    v6: F64x2,
    vthresh: F64x2,
    vrescale: F64x2,
    b: F64x2,
    c: F64x2,
    ir_ik: F64x2,
    p: F64x2,
) -> F64x2 {
    let s = c.sqrt();
    let den = v6.mul_add(p, v1);
    let scale = den.select_gt(vthresh, vrescale, v1);
    let den_s = den.mul(scale);
    let q = v1.div(den_s.mul(s));
    let ir_jk = q.mul(den_s);
    let f = q.mul(s).mul(scale);
    let tr = vir_ij.mul(ir_ik).mul(ir_jk);
    let t2 = tr.mul(tr);
    let t5 = t2.mul(t2).mul(tr);
    let u = b.add(c).sub(va);
    let v = va.add(c).sub(b);
    let w = va.add(b).sub(c);
    let h = u.mul(v).mul_add(w, v83a.mul(b.mul(c)));
    f.mul(t5).mul(h)
}

/// Fixed 8-lane (4x `F64x2`) periodic unit-`c9` energy micro-kernel.
#[inline(always)]
pub(super) fn eval_periodic_energy_8(
    a: Real,
    ir_ij: Real,
    r2_ik: &[Real; LANE],
    r2_jk: &[Real; LANE],
    ir_ik: &[Real; LANE],
    power: &[Real; LANE],
) -> Real {
    let va = F64x2::splat(a);
    let v83a = F64x2::splat((8.0 / 3.0) * a);
    let vir_ij = F64x2::splat(ir_ij);
    let v1 = F64x2::splat(1.0);
    let v6 = F64x2::splat(6.0);
    let vthresh = F64x2::splat(1.0e150);
    let vrescale = F64x2::splat(DAMPING_RESCALE);
    let e0 = eval_periodic_energy_v2(
        va,
        v83a,
        vir_ij,
        v1,
        v6,
        vthresh,
        vrescale,
        F64x2::load(r2_ik[0..2].try_into().unwrap()),
        F64x2::load(r2_jk[0..2].try_into().unwrap()),
        F64x2::load(ir_ik[0..2].try_into().unwrap()),
        F64x2::load(power[0..2].try_into().unwrap()),
    );
    let e1 = eval_periodic_energy_v2(
        va,
        v83a,
        vir_ij,
        v1,
        v6,
        vthresh,
        vrescale,
        F64x2::load(r2_ik[2..4].try_into().unwrap()),
        F64x2::load(r2_jk[2..4].try_into().unwrap()),
        F64x2::load(ir_ik[2..4].try_into().unwrap()),
        F64x2::load(power[2..4].try_into().unwrap()),
    );
    let e2 = eval_periodic_energy_v2(
        va,
        v83a,
        vir_ij,
        v1,
        v6,
        vthresh,
        vrescale,
        F64x2::load(r2_ik[4..6].try_into().unwrap()),
        F64x2::load(r2_jk[4..6].try_into().unwrap()),
        F64x2::load(ir_ik[4..6].try_into().unwrap()),
        F64x2::load(power[4..6].try_into().unwrap()),
    );
    let e3 = eval_periodic_energy_v2(
        va,
        v83a,
        vir_ij,
        v1,
        v6,
        vthresh,
        vrescale,
        F64x2::load(r2_ik[6..8].try_into().unwrap()),
        F64x2::load(r2_jk[6..8].try_into().unwrap()),
        F64x2::load(ir_ik[6..8].try_into().unwrap()),
        F64x2::load(power[6..8].try_into().unwrap()),
    );
    e0.add(e1).add(e2.add(e3)).hsum()
}

/// 1-lane scalar periodic unit-`c9` energy kernel for odd remainders.
#[inline(always)]
pub(super) fn eval_periodic_energy_1(
    a: Real,
    ir_ij: Real,
    b: Real,
    c: Real,
    ir_ik: Real,
    p: Real,
) -> Real {
    let s = c.sqrt();
    let den = 1.0 + 6.0 * p;
    let scale = if den > 1.0e150 { DAMPING_RESCALE } else { 1.0 };
    let den_s = den * scale;
    let q = 1.0 / (den_s * s);
    let ir_jk = q * den_s;
    let f = (q * s) * scale;
    let tr = (ir_ij * ir_ik) * ir_jk;
    let t2 = tr * tr;
    let t5 = t2 * t2 * tr;
    let u = b + c - a;
    let v = a + c - b;
    let w = a + b - c;
    let h = u * v * w + ((8.0 / 3.0) * a) * (b * c);
    (f * t5) * h
}

/// 2-lane SIMD periodic unit-`c9` energy+force kernel (derives `ir_jk` from `r2_jk`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_periodic_grad_v2(
    va: F64x2,
    v2a: F64x2,
    v83a: F64x2,
    vir_ij: F64x2,
    vir2_ij: F64x2,
    vexp: F64x2,
    v1: F64x2,
    v6: F64x2,
    vn15: F64x2,
    vthresh: F64x2,
    vrescale: F64x2,
    b: F64x2,
    c: F64x2,
    ir_ik: F64x2,
    p: F64x2,
) -> (F64x2, F64x2, F64x2, F64x2) {
    let s = c.sqrt();
    let den = v6.mul_add(p, v1);
    let scale = den.select_gt(vthresh, vrescale, v1);
    let den_s = den.mul(scale);
    let q = v1.div(den_s.mul(s));
    let ir_jk = q.mul(den_s);
    let f = q.mul(s).mul(scale);
    let tr = vir_ij.mul(ir_ik).mul(ir_jk);
    let t2 = tr.mul(tr);
    let t5 = t2.mul(t2).mul(tr);
    let u = b.add(c).sub(va);
    let v = va.add(c).sub(b);
    let w = va.add(b).sub(c);
    let pp = u.mul(v).mul(w);
    let h = v83a.mul(b.mul(c)).add(pp);
    let ft5 = f.mul(t5);
    let e = ft5.mul(h);
    let m = p.mul(f).mul_add(vexp, vn15).mul(h).sub(pp);
    let fij = ft5.mul(vir2_ij.mul_add(m, v.neg_mul_add(w, v2a.mul(u))));
    let fik = ft5.mul(
        ir_ik
            .mul(ir_ik)
            .mul_add(m, u.neg_mul_add(w, b.add(b).mul(v))),
    );
    let fjk = ft5.mul(
        ir_jk
            .mul(ir_jk)
            .mul_add(m, u.neg_mul_add(v, c.add(c).mul(w))),
    );
    (e, fij, fik, fjk)
}

/// 1-lane scalar periodic unit-`c9` energy+force kernel for odd remainders.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_periodic_grad_1(
    a: Real,
    ir_ij: Real,
    ir2_ij: Real,
    exponent: Real,
    b: Real,
    c: Real,
    ir_ik: Real,
    p: Real,
) -> (Real, Real, Real, Real) {
    let s = c.sqrt();
    let den = 1.0 + 6.0 * p;
    let scale = if den > 1.0e150 { DAMPING_RESCALE } else { 1.0 };
    let den_s = den * scale;
    let q = 1.0 / (den_s * s);
    let ir_jk = q * den_s;
    let f = (q * s) * scale;
    let tr = (ir_ij * ir_ik) * ir_jk;
    let t2 = tr * tr;
    let t5 = t2 * t2 * tr;
    let u = b + c - a;
    let v = a + c - b;
    let w = a + b - c;
    let pp = u * v * w;
    let h = pp + ((8.0 / 3.0) * a) * (b * c);
    let ft5 = f * t5;
    let m = (exponent * (p * f) - 1.5) * h - pp;
    (
        ft5 * h,
        ft5 * ((a + a) * u - v * w + ir2_ij * m),
        ft5 * ((b + b) * v - u * w + ir_ik * ir_ik * m),
        ft5 * ((c + c) * w - u * v + ir_jk * ir_jk * m),
    )
}

#[cfg(test)]
#[inline]
fn scaled_vector(vector: [Real; 3], scale: Real) -> [Real; 3] {
    [scale * vector[0], scale * vector[1], scale * vector[2]]
}

#[cfg(test)]
#[inline]
pub(super) fn angular_derivative(primary: Real, other_a: Real, other_b: Real, r5: Real) -> Real {
    -0.375
        * (primary.powi(3)
            + primary.powi(2) * (other_a + other_b)
            + primary
                * (3.0 * other_a * other_a + 2.0 * other_a * other_b + 3.0 * other_b * other_b)
            - 5.0 * (other_a - other_b).powi(2) * (other_a + other_b))
        / r5
}
