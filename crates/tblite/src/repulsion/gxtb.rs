// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB repulsion helpers.
//!
//! Reference: `tblite/src/tblite/repulsion/gxtb.f90`

use mctc::env::Real;
use ndarray::{Array1, Array2, ArrayView2};

/// g-xTB SI Eq. 53 quadratic effective-charge term weight for the decompiled binary path.
///
/// The paper equation is `Zeff(q) = Zeff0 * (1 - kq*q + kq2*q^2)`. Current
/// x64/ARM64 binaries expose only the linear `pa_rep_q` table and the recovered
/// `get_scaled_zeff` helper uses no quadratic table. Keep the full Eq. 53 code
/// shape below, but multiply the binary-path quadratic contribution by this
/// named zero until a real `kq2` table or enabled binary branch is recovered.
const GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE: Real = 0.0;

/// Inverse-distance polynomial parameters for one g-xTB repulsion pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbRepulsionInverseKernel {
    pub first_order: Real,
    pub scale: Real,
    pub second_order: Real,
    pub third_order: Real,
    pub fourth_order: Real,
}

/// Two-exponential damping parameters for one g-xTB repulsion pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbRepulsionDamping {
    pub primary_exponent: Real,
    pub secondary_exponent: Real,
    pub secondary_alpha_scale: Real,
    pub secondary_weight: Real,
}

/// Scalar g-xTB repulsion parameters for one atom pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbRepulsionPair {
    pub alpha: Real,
    pub r_offset: Real,
    pub inverse: GxtbRepulsionInverseKernel,
    pub damping: GxtbRepulsionDamping,
}

/// Fixed pair-table parameters for one g-xTB repulsion atom-type pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbRepulsionPairParameters {
    pub r_offset: Real,
    pub inverse: GxtbRepulsionInverseKernel,
    pub damping: GxtbRepulsionDamping,
}

/// Parameter tables needed for the non-gradient g-xTB repulsion matrix path.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbRepulsionParameters {
    pub pairs: Array2<GxtbRepulsionPairParameters>,
    pub cutoff: Real,
}

/// Geometry-dependent cache used by the non-gradient g-xTB repulsion path.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbRepulsionCache {
    pub atomic_alpha: Array1<Real>,
    pub matrix: Array2<Real>,
    pub scaled_zeff: Array1<Real>,
    pub matvec: Array1<Real>,
}

/// Variational wiring choice for the charge-dependent g-xTB repulsion surface.
///
/// The SI defines the semi-classical repulsion scalar as an EEQBC-charge
/// function (Route A). The released binary also exposes a current-charge
/// `get_potential` hook (Route B candidate). Keep both routes explicit so
/// energy, Fock-potential, and gradient tests can prove that no mixed,
/// non-variational surface is enabled accidentally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbRepulsionVariationalRoute {
    /// Do not add the recovered g-xTB charge-dependent repulsion scalar or its
    /// SCF charge potential. This is useful for isolating electronic terms.
    Disabled,
    /// Preserve the historical recovery state: add the decompiled current-charge
    /// atom potential during SCF but do not add the matching scalar. This is a
    /// diagnostic binary-parity route, not a variational total-energy surface.
    PotentialOnly,
    /// Route A: add `E_rep(q_EEQBC)` as a pre-SCF classical scalar and do not
    /// add a current-SCF-charge atom potential.
    EeqbcPreScf,
    /// Route B: add `E_rep(q_SCF)` and the matching current-SCF-charge atom
    /// potential. The explicit nuclear derivative is evaluated at fixed SCF
    /// charges; the charge/overlap response enters through the Lagrangian
    /// potential and Pulay machinery.
    ScfCurrentCharge,
}

impl GxtbRepulsionVariationalRoute {
    pub fn includes_prescf_eeqbc_scalar(self) -> bool {
        matches!(self, Self::EeqbcPreScf)
    }

    pub fn includes_scf_current_charge_potential(self) -> bool {
        matches!(self, Self::PotentialOnly | Self::ScfCurrentCharge)
    }

    pub fn includes_scf_current_charge_scalar(self) -> bool {
        matches!(self, Self::ScfCurrentCharge)
    }

    pub fn includes_final_fixed_charge_gradient(self) -> bool {
        matches!(self, Self::ScfCurrentCharge)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::PotentialOnly => "potential-only",
            Self::EeqbcPreScf => "route-a-eeqbc-prescf",
            Self::ScfCurrentCharge => "route-b-scf-current-charge",
        }
    }

    fn from_token(token: &str) -> Option<Self> {
        let normalized = token.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "0" | "off" | "none" | "false" | "disabled" => Some(Self::Disabled),
            "potential" | "potential-only" | "potential_only" | "legacy" | "diagnostic" => {
                Some(Self::PotentialOnly)
            }
            "a" | "route-a" | "route_a" | "eeqbc" | "prescf" | "pre-scf" | "pre_scf" => {
                Some(Self::EeqbcPreScf)
            }
            "b" | "route-b" | "route_b" | "scf" | "current" | "current-charge"
            | "current_charge" => Some(Self::ScfCurrentCharge),
            _ => None,
        }
    }

    fn from_explicit_env_token(token: &str) -> Self {
        Self::from_token(token).unwrap_or_else(|| {
            panic!(
                "invalid TB_GXTB_REPULSION_ROUTE value {token:?}; expected one of: off, potential-only, A/eeqbc, B/scf"
            )
        })
    }
}

#[cfg(test)]
thread_local! {
    static GXTB_REPULSION_ROUTE_OVERRIDE: std::cell::Cell<Option<GxtbRepulsionVariationalRoute>> =
        std::cell::Cell::new(None);
}

#[cfg(test)]
pub fn set_gxtb_repulsion_variational_route_for_tests(
    route: Option<GxtbRepulsionVariationalRoute>,
) {
    GXTB_REPULSION_ROUTE_OVERRIDE.with(|slot| slot.set(route));
}

/// Select the recovered g-xTB repulsion route.
///
/// `TB_GXTB_REPULSION_ROUTE` accepts `off`, `potential-only`, `A`/`eeqbc`,
/// and `B`/`scf`. In the absence of an explicit override the recovered
/// paper/binary-compatible Route A surface is active: the scalar is evaluated
/// once from the EEQBC pre-SCF charges and no current-SCF-charge repulsion
/// potential is added.
///
/// The older `TB_GXTB_INCLUDE_REPULSION_SCALAR` switch remains as a
/// compatibility override: truthy values select Route A and falsey values select
/// the historical diagnostic potential-only route.
pub fn gxtb_repulsion_variational_route() -> GxtbRepulsionVariationalRoute {
    #[cfg(test)]
    {
        if let Some(route) = GXTB_REPULSION_ROUTE_OVERRIDE.with(|slot| slot.get()) {
            return route;
        }
    }

    if let Ok(value) = std::env::var("TB_GXTB_REPULSION_ROUTE") {
        return GxtbRepulsionVariationalRoute::from_explicit_env_token(&value);
    }

    if let Ok(value) = std::env::var("TB_GXTB_INCLUDE_REPULSION_SCALAR") {
        return if matches!(
            value.as_str(),
            "1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON"
        ) {
            GxtbRepulsionVariationalRoute::EeqbcPreScf
        } else {
            GxtbRepulsionVariationalRoute::PotentialOnly
        };
    }

    GxtbRepulsionVariationalRoute::EeqbcPreScf
}

/// Element-wise charge dependence for the g-xTB repulsion effective charge.
///
/// The public paper/SI Eq. 53 defines a quadratic law,
/// `Zeff(q) = Zeff0 * (1 - kq * q + kq2 * q^2)`. The currently decompiled
/// executable slice only materializes the linear subset. Keep both forms
/// explicit so the binary path is not a silent zero-`kq2` fallback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GxtbRepulsionChargeLaw<'a> {
    DecompiledLinear {
        rep_zeff: &'a [Real],
        rep_q: &'a [Real],
    },
    Eq53Quadratic {
        rep_zeff: &'a [Real],
        rep_q: &'a [Real],
        rep_q2: &'a [Real],
    },
}

impl<'a> GxtbRepulsionChargeLaw<'a> {
    pub fn decompiled_linear(rep_zeff: &'a [Real], rep_q: &'a [Real]) -> Self {
        assert_eq!(
            rep_zeff.len(),
            rep_q.len(),
            "g-xTB linear repulsion charge tables differ in length"
        );
        Self::DecompiledLinear { rep_zeff, rep_q }
    }

    pub fn eq53_quadratic(rep_zeff: &'a [Real], rep_q: &'a [Real], rep_q2: &'a [Real]) -> Self {
        assert_eq!(
            rep_zeff.len(),
            rep_q.len(),
            "g-xTB Eq. 53 repulsion charge tables differ in length"
        );
        assert_eq!(
            rep_zeff.len(),
            rep_q2.len(),
            "g-xTB Eq. 53 quadratic charge table length differs from zeff"
        );
        Self::Eq53Quadratic {
            rep_zeff,
            rep_q,
            rep_q2,
        }
    }

    fn parameters(self, element: usize) -> (Real, Real, Real) {
        match self {
            Self::DecompiledLinear { rep_zeff, rep_q } => {
                let zeff = rep_zeff
                    .get(element)
                    .copied()
                    .expect("missing g-xTB repulsion zeff parameter");
                let q_scale = rep_q
                    .get(element)
                    .copied()
                    .expect("missing g-xTB repulsion charge-scaling parameter");
                (
                    zeff,
                    q_scale,
                    GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE,
                )
            }
            Self::Eq53Quadratic {
                rep_zeff,
                rep_q,
                rep_q2,
            } => {
                let zeff = rep_zeff
                    .get(element)
                    .copied()
                    .expect("missing g-xTB repulsion zeff parameter");
                let q_scale = rep_q
                    .get(element)
                    .copied()
                    .expect("missing g-xTB repulsion charge-scaling parameter");
                let q2_scale = rep_q2
                    .get(element)
                    .copied()
                    .expect("missing g-xTB repulsion quadratic charge-scaling parameter");
                (zeff, q_scale, q2_scale)
            }
        }
    }

    pub fn scaled_effective_charge(self, element: usize, charge: Real) -> Real {
        let (zeff, q_scale, q2_scale) = self.parameters(element);
        zeff * (1.0 - q_scale * charge + q2_scale * charge * charge)
    }

    pub fn scaled_effective_charge_derivative(self, element: usize, charge: Real) -> Real {
        let (zeff, q_scale, q2_scale) = self.parameters(element);
        zeff * (-q_scale + 2.0 * q2_scale * charge)
    }
}

impl GxtbRepulsionCache {
    pub fn new(natoms: usize) -> Self {
        Self {
            atomic_alpha: Array1::zeros(natoms),
            matrix: Array2::zeros((natoms, natoms)),
            scaled_zeff: Array1::zeros(natoms),
            matvec: Array1::zeros(natoms),
        }
    }

    pub fn resize(&mut self, natoms: usize) {
        if self.atomic_alpha.len() != natoms {
            self.atomic_alpha = Array1::zeros(natoms);
            self.scaled_zeff = Array1::zeros(natoms);
            self.matvec = Array1::zeros(natoms);
        } else {
            self.atomic_alpha.fill(0.0);
            self.scaled_zeff.fill(0.0);
            self.matvec.fill(0.0);
        }

        if self.matrix.dim() != (natoms, natoms) {
            self.matrix = Array2::zeros((natoms, natoms));
        } else {
            self.matrix.fill(0.0);
        }
    }
}

/// Compute g-xTB scaled effective nuclear charges.
///
/// The decompiled executable path uses the linear subset of g-xTB SI Eq. 53.
/// The `Eq53Quadratic` charge law carries the full paper form when a real
/// quadratic table is available.
pub fn scaled_effective_charges(
    atomic_numbers: &[usize],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    charges: &[Real],
    scaled_zeff: &mut [Real],
) {
    assert_eq!(
        atomic_numbers.len(),
        charges.len(),
        "g-xTB repulsion needs one charge per atom"
    );
    assert!(
        scaled_zeff.len() >= atomic_numbers.len(),
        "g-xTB scaled effective charge output is shorter than the atom list"
    );

    scaled_zeff.fill(0.0);

    for (iat, (&atomic_number, &charge)) in atomic_numbers.iter().zip(charges.iter()).enumerate() {
        assert!(atomic_number > 0, "atomic numbers are one-based");
        let element = atomic_number - 1;
        scaled_zeff[iat] = charge_law.scaled_effective_charge(element, charge);
    }
}

/// CN-dependent atomic repulsion exponent from `repulsion/gxtb.f90:update`.
pub fn coordination_dependent_alpha(rep_alpha: Real, rep_cn: Real, cn: Real) -> Real {
    rep_alpha * (1.0 + rep_cn * ((cn + 1.0e-12).sqrt() - 1.0e-6))
}

/// Pair damping exponent used by `get_repulsion_matrix`.
pub fn reduced_pair_alpha(alpha_i: Real, alpha_j: Real) -> Real {
    assert!(
        alpha_i + alpha_j != 0.0,
        "g-xTB reduced pair alpha denominator is zero"
    );
    alpha_i * alpha_j / (alpha_i + alpha_j)
}

/// Evaluate the scalar pair kernel used to fill the g-xTB repulsion matrix.
///
/// The returned value is the geometry/parameter kernel before multiplication by
/// scaled effective nuclear charges.
pub fn repulsion_pair_kernel(distance: Real, pair: GxtbRepulsionPair) -> Real {
    assert!(distance > 0.0, "g-xTB repulsion distance must be positive");

    let rinv = 1.0 / distance;
    let scaled_rinv = pair.inverse.scale * rinv;
    let shifted = distance + pair.r_offset;
    let squared = scaled_rinv * scaled_rinv;
    let inverse_kernel = 1.0
        + pair.inverse.first_order * rinv
        + pair.inverse.second_order * squared
        + pair.inverse.third_order * scaled_rinv * squared
        + pair.inverse.fourth_order * squared * squared;
    let damping = (-pair.alpha * shifted.powf(pair.damping.primary_exponent)).exp()
        + pair.damping.secondary_weight
            * (-(pair.alpha
                * pair.damping.secondary_alpha_scale
                * shifted.powf(pair.damping.secondary_exponent)))
            .exp();

    inverse_kernel * damping
}

/// Fill the non-gradient g-xTB repulsion cache for a geometry.
///
/// This mirrors the decompiled `update` + `get_repulsion_matrix` path after the
/// coordination numbers have been produced by the g-xTB CN model.
#[allow(clippy::too_many_arguments)]
pub fn update_repulsion_cache(
    positions: ArrayView2<Real>,
    element_ids: &[usize],
    atomic_numbers: &[usize],
    coordination_numbers: &[Real],
    rep_alpha: &[Real],
    rep_cn: &[Real],
    translations: ArrayView2<Real>,
    parameters: &GxtbRepulsionParameters,
    cache: &mut GxtbRepulsionCache,
) {
    let natoms = positions.nrows();
    assert_eq!(positions.ncols(), 3, "g-xTB positions must be natoms x 3");
    assert_eq!(
        translations.ncols(),
        3,
        "g-xTB translations must be ntrans x 3"
    );
    assert_eq!(
        element_ids.len(),
        natoms,
        "g-xTB needs one element type index per atom"
    );
    assert_eq!(
        atomic_numbers.len(),
        natoms,
        "g-xTB needs one atomic number per atom"
    );
    assert_eq!(
        coordination_numbers.len(),
        natoms,
        "g-xTB needs one coordination number per atom"
    );

    cache.resize(natoms);

    for iat in 0..natoms {
        let element = atomic_numbers[iat]
            .checked_sub(1)
            .expect("atomic numbers are one-based");
        let alpha = rep_alpha
            .get(element)
            .copied()
            .expect("missing g-xTB repulsion alpha parameter");
        let cn_scale = rep_cn
            .get(element)
            .copied()
            .expect("missing g-xTB repulsion CN alpha-scale parameter");
        cache.atomic_alpha[iat] =
            coordination_dependent_alpha(alpha, cn_scale, coordination_numbers[iat]);
    }

    let cutoff2 = parameters.cutoff * parameters.cutoff;
    const EPSILON: Real = 1.0e-12;

    for iat in 0..natoms {
        let type_i = element_ids[iat];
        for jat in 0..=iat {
            let type_j = element_ids[jat];
            let pair_parameters = parameters
                .pairs
                .get((type_j, type_i))
                .copied()
                .expect("missing g-xTB repulsion pair parameters");
            for itr in 0..translations.nrows() {
                let dx = positions[[iat, 0]] - positions[[jat, 0]] - translations[[itr, 0]];
                let dy = positions[[iat, 1]] - positions[[jat, 1]] - translations[[itr, 1]];
                let dz = positions[[iat, 2]] - positions[[jat, 2]] - translations[[itr, 2]];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > cutoff2 || r2 < EPSILON {
                    continue;
                }

                let alpha = reduced_pair_alpha(cache.atomic_alpha[iat], cache.atomic_alpha[jat]);
                let pair = GxtbRepulsionPair {
                    alpha,
                    r_offset: pair_parameters.r_offset,
                    inverse: pair_parameters.inverse,
                    damping: pair_parameters.damping,
                };
                let value = repulsion_pair_kernel(r2.sqrt(), pair);
                cache.matrix[[jat, iat]] += value;
                cache.matrix[[iat, jat]] += value;
            }
        }
    }
}

fn update_scaled_zeff_and_matvec(
    atomic_numbers: &[usize],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    charges: &[Real],
    cache: &mut GxtbRepulsionCache,
) {
    let natoms = atomic_numbers.len();
    assert_eq!(
        cache.matrix.dim(),
        (natoms, natoms),
        "g-xTB repulsion matrix/cache size does not match atom count"
    );
    if cache.scaled_zeff.len() != natoms {
        cache.scaled_zeff = Array1::zeros(natoms);
    }
    if cache.matvec.len() != natoms {
        cache.matvec = Array1::zeros(natoms);
    }
    scaled_effective_charges(
        atomic_numbers,
        charge_law,
        charges,
        cache
            .scaled_zeff
            .as_slice_mut()
            .expect("g-xTB scaled Zeff cache must be contiguous"),
    );
}

fn symmetric_matrix_vector_product(
    matrix: &Array2<Real>,
    x: &Array1<Real>,
    alpha: Real,
    y: &mut Array1<Real>,
) {
    let natoms = x.len();
    assert_eq!(
        matrix.dim(),
        (natoms, natoms),
        "g-xTB repulsion matrix/vector size mismatch"
    );
    assert_eq!(
        y.len(),
        natoms,
        "g-xTB repulsion matvec output has wrong length"
    );

    for iat in 0..natoms {
        let mut value = 0.0;
        for jat in 0..natoms {
            value += matrix[[iat, jat]] * x[jat];
        }
        y[iat] = alpha * value;
    }
}

/// Add atom-resolved g-xTB repulsion energies to an existing buffer.
///
/// Decompiled reference: `get_energy` calls `get_scaled_zeff`, then
/// `wrap_dsymv(..., alpha=0.5)`, then accumulates
/// `energy(i) += scaled_zeff(i) * matvec(i)`.
pub fn repulsion_energy_atomwise(
    atomic_numbers: &[usize],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    charges: &[Real],
    cache: &mut GxtbRepulsionCache,
    energies: &mut [Real],
) {
    let natoms = atomic_numbers.len();
    assert!(
        energies.len() >= natoms,
        "g-xTB atomwise repulsion energy output is shorter than the atom list"
    );
    update_scaled_zeff_and_matvec(atomic_numbers, charge_law, charges, cache);
    let GxtbRepulsionCache {
        matrix,
        scaled_zeff,
        matvec,
        ..
    } = cache;
    symmetric_matrix_vector_product(matrix, scaled_zeff, 0.5, matvec);

    for iat in 0..natoms {
        energies[iat] += cache.scaled_zeff[iat] * cache.matvec[iat];
    }
}

/// Compute the total non-gradient g-xTB repulsion energy from the cached matrix.
pub fn repulsion_energy(
    atomic_numbers: &[usize],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    charges: &[Real],
    cache: &mut GxtbRepulsionCache,
) -> Real {
    let mut energies = vec![0.0; atomic_numbers.len()];
    repulsion_energy_atomwise(atomic_numbers, charge_law, charges, cache, &mut energies);
    energies.iter().sum()
}

/// Add the g-xTB repulsion contribution to the EEQBC charge potential.
///
/// Decompiled reference: `get_potential` calls `get_scaled_zeff`, then
/// `wrap_dsymv` with default `alpha=1`, then adds
/// `dZeff_i / dq_i * matvec(i)` to the potential. For the decompiled linear
/// law this reduces to subtracting `rep_zeff(Z_i) * rep_q(Z_i) * matvec(i)`.
pub fn repulsion_charge_potential(
    atomic_numbers: &[usize],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    charges: &[Real],
    cache: &mut GxtbRepulsionCache,
    potential: &mut [Real],
) {
    let natoms = atomic_numbers.len();
    assert!(
        potential.len() >= natoms,
        "g-xTB repulsion charge-potential output is shorter than the atom list"
    );
    update_scaled_zeff_and_matvec(atomic_numbers, charge_law, charges, cache);
    let GxtbRepulsionCache {
        matrix,
        scaled_zeff,
        matvec,
        ..
    } = cache;
    symmetric_matrix_vector_product(matrix, scaled_zeff, 1.0, matvec);

    for iat in 0..natoms {
        let element = atomic_numbers[iat]
            .checked_sub(1)
            .expect("atomic numbers are one-based");
        potential[iat] += charge_law.scaled_effective_charge_derivative(element, charges[iat])
            * cache.matvec[iat];
    }
}

#[cfg(test)]
mod tests {
    use super::{
        coordination_dependent_alpha, reduced_pair_alpha, repulsion_charge_potential,
        repulsion_energy, repulsion_energy_atomwise, repulsion_pair_kernel,
        scaled_effective_charges, update_repulsion_cache, GxtbRepulsionCache,
        GxtbRepulsionChargeLaw, GxtbRepulsionDamping, GxtbRepulsionInverseKernel,
        GxtbRepulsionPair, GxtbRepulsionPairParameters, GxtbRepulsionParameters,
        GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE,
    };
    use mctc::env::Real;
    use ndarray::{array, Array2};

    #[test]
    fn scaled_effective_charges_match_decompiled_formula_and_zero_tail() {
        let atomic_numbers = [1usize, 8, 6, 8];
        let mut rep_zeff = vec![0.0; 8];
        let mut rep_q = vec![0.0; 8];
        rep_zeff[0] = 1.5;
        rep_q[0] = 0.2;
        rep_zeff[5] = 6.0;
        rep_q[5] = -0.1;
        rep_zeff[7] = 8.0;
        rep_q[7] = 0.4;

        let eeqbc_charges = [0.5, -0.25, 1.2, 0.0];
        let mut scaled = [99.0; 6];

        scaled_effective_charges(
            &atomic_numbers,
            GxtbRepulsionChargeLaw::decompiled_linear(&rep_zeff, &rep_q),
            &eeqbc_charges,
            &mut scaled,
        );

        let expected: [Real; 6] = [1.35, 8.8, 6.72, 8.0, 0.0, 0.0];
        for (actual, expected) in scaled.iter().zip(expected.iter()) {
            assert!(
                (actual - expected).abs() < 1.0e-14,
                "scaled charge mismatch: actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn decompiled_linear_charge_law_keeps_eq53_quadratic_term_explicitly_zero_weighted() {
        let mut rep_zeff = vec![0.0; 1];
        let mut rep_q = vec![0.0; 1];
        rep_zeff[0] = 1.5;
        rep_q[0] = 0.2;
        let charge_law = GxtbRepulsionChargeLaw::decompiled_linear(&rep_zeff, &rep_q);
        let charge: Real = 0.5;

        let (zeff, q_scale, q2_scale) = charge_law.parameters(0);
        assert_eq!(
            q2_scale,
            GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE
        );
        assert_eq!(GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE, 0.0);

        let expected = zeff
            * (1.0 - q_scale * charge
                + GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE * charge * charge);
        let expected_derivative =
            zeff * (-q_scale + 2.0 * GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE * charge);

        assert!((charge_law.scaled_effective_charge(0, charge) - expected).abs() < 1.0e-14);
        assert!(
            (charge_law.scaled_effective_charge_derivative(0, charge) - expected_derivative).abs()
                < 1.0e-14
        );
    }

    #[test]
    fn eq53_quadratic_charge_law_updates_energy_and_charge_potential() {
        let atomic_numbers = [1usize, 8];
        let mut rep_zeff = vec![0.0; 8];
        let mut rep_q = vec![0.0; 8];
        let mut rep_q2 = vec![0.0; 8];
        rep_zeff[0] = 1.5;
        rep_q[0] = 0.2;
        rep_q2[0] = 0.05;
        rep_zeff[7] = 8.0;
        rep_q[7] = 0.4;
        rep_q2[7] = -0.03;
        let charge_law = GxtbRepulsionChargeLaw::eq53_quadratic(&rep_zeff, &rep_q, &rep_q2);
        let eeqbc_charges: [Real; 2] = [0.5, -0.25];

        let mut scaled = [99.0; 4];
        scaled_effective_charges(&atomic_numbers, charge_law, &eeqbc_charges, &mut scaled);

        let scaled_h: Real = 1.5 * (1.0 - 0.2 * 0.5 + 0.05 * 0.5 * 0.5);
        let scaled_o: Real = 8.0 * (1.0 - 0.4 * -0.25 - 0.03 * -0.25 * -0.25);
        assert!((scaled[0] - scaled_h).abs() < 1.0e-14);
        assert!((scaled[1] - scaled_o).abs() < 1.0e-14);
        assert_eq!(scaled[2], 0.0);
        assert_eq!(scaled[3], 0.0);

        let mut cache = GxtbRepulsionCache::new(2);
        cache.matrix[[0, 1]] = 2.0;
        cache.matrix[[1, 0]] = 2.0;

        let mut atomwise_energy: [Real; 2] = [1.0, -2.0];
        repulsion_energy_atomwise(
            &atomic_numbers,
            charge_law,
            &eeqbc_charges,
            &mut cache,
            &mut atomwise_energy,
        );

        let matvec_h_energy: Real = 0.5 * 2.0 * scaled_o;
        let matvec_o_energy: Real = 0.5 * 2.0 * scaled_h;
        assert!((atomwise_energy[0] - (1.0 + scaled_h * matvec_h_energy)).abs() < 1.0e-14);
        assert!((atomwise_energy[1] - (-2.0 + scaled_o * matvec_o_energy)).abs() < 1.0e-14);

        let total = repulsion_energy(&atomic_numbers, charge_law, &eeqbc_charges, &mut cache);
        assert!((total - 2.0 * scaled_h * scaled_o).abs() < 1.0e-14);

        let mut potential: [Real; 2] = [10.0, 20.0];
        repulsion_charge_potential(
            &atomic_numbers,
            charge_law,
            &eeqbc_charges,
            &mut cache,
            &mut potential,
        );

        let matvec_h: Real = 2.0 * scaled_o;
        let matvec_o: Real = 2.0 * scaled_h;
        let dzeff_h: Real = 1.5 * (-0.2 + 2.0 * 0.05 * 0.5);
        let dzeff_o: Real = 8.0 * (-0.4 + 2.0 * -0.03 * -0.25);
        assert!((potential[0] - (10.0 + dzeff_h * matvec_h)).abs() < 1.0e-14);
        assert!((potential[1] - (20.0 + dzeff_o * matvec_o)).abs() < 1.0e-14);
    }

    #[test]
    fn repulsion_pair_kernel_matches_decompiled_matrix_formula() {
        let pair = GxtbRepulsionPair {
            alpha: 0.42,
            r_offset: 0.1,
            inverse: GxtbRepulsionInverseKernel {
                first_order: 0.3,
                scale: 1.2,
                second_order: 0.07,
                third_order: 0.011,
                fourth_order: 0.001,
            },
            damping: GxtbRepulsionDamping {
                primary_exponent: 1.5,
                secondary_exponent: 2.068,
                secondary_alpha_scale: 0.73,
                secondary_weight: 2.0,
            },
        };

        let r: Real = 1.7;
        let rinv = 1.0 / r;
        let scaled_rinv = pair.inverse.scale * rinv;
        let shifted = r + pair.r_offset;
        let inverse_kernel = 1.0
            + pair.inverse.first_order * rinv
            + pair.inverse.second_order * scaled_rinv.powi(2)
            + pair.inverse.third_order * scaled_rinv.powi(3)
            + pair.inverse.fourth_order * scaled_rinv.powi(4);
        let damping = (-pair.alpha * shifted.powf(pair.damping.primary_exponent)).exp()
            + pair.damping.secondary_weight
                * (-(pair.alpha
                    * pair.damping.secondary_alpha_scale
                    * shifted.powf(pair.damping.secondary_exponent)))
                .exp();
        let expected = inverse_kernel * damping;

        let actual = repulsion_pair_kernel(r, pair);
        assert!(
            (actual - expected).abs() < 1.0e-14,
            "g-xTB repulsion pair kernel mismatch: actual={actual}, expected={expected}"
        );
    }

    fn test_pair_parameters() -> GxtbRepulsionPairParameters {
        GxtbRepulsionPairParameters {
            r_offset: 0.1,
            inverse: GxtbRepulsionInverseKernel {
                first_order: 0.3,
                scale: 1.2,
                second_order: 0.07,
                third_order: 0.011,
                fourth_order: 0.001,
            },
            damping: GxtbRepulsionDamping {
                primary_exponent: 1.5,
                secondary_exponent: 2.068,
                secondary_alpha_scale: 0.73,
                secondary_weight: 2.0,
            },
        }
    }

    #[test]
    fn repulsion_cache_update_fills_symmetric_matrix() {
        let pair = test_pair_parameters();
        let parameters = GxtbRepulsionParameters {
            pairs: Array2::from_elem((1, 1), pair),
            cutoff: 5.0,
        };
        let positions = array![[0.0, 0.0, 0.0], [1.7, 0.0, 0.0]];
        let translations = array![[0.0, 0.0, 0.0]];
        let element_ids = [0usize, 0];
        let rep_alpha = [0.6];
        let rep_cn = [0.2];
        let atomic_numbers = [1usize, 1];
        let coordination_numbers = [0.25, 0.81];
        let mut cache = GxtbRepulsionCache::new(2);

        update_repulsion_cache(
            positions.view(),
            &element_ids,
            &atomic_numbers,
            &coordination_numbers,
            &rep_alpha,
            &rep_cn,
            translations.view(),
            &parameters,
            &mut cache,
        );

        let alpha_i =
            coordination_dependent_alpha(rep_alpha[0], rep_cn[0], coordination_numbers[0]);
        let alpha_j =
            coordination_dependent_alpha(rep_alpha[0], rep_cn[0], coordination_numbers[1]);
        let alpha = reduced_pair_alpha(alpha_i, alpha_j);
        let expected = repulsion_pair_kernel(
            1.7,
            GxtbRepulsionPair {
                alpha,
                r_offset: pair.r_offset,
                inverse: pair.inverse,
                damping: pair.damping,
            },
        );

        assert!((cache.matrix[[0, 1]] - expected).abs() < 1.0e-14);
        assert!((cache.matrix[[1, 0]] - expected).abs() < 1.0e-14);
        assert_eq!(cache.matrix[[0, 0]], 0.0);
        assert_eq!(cache.matrix[[1, 1]], 0.0);
        assert!((cache.atomic_alpha[0] - alpha_i).abs() < 1.0e-14);
        assert!((cache.atomic_alpha[1] - alpha_j).abs() < 1.0e-14);
    }

    #[test]
    fn repulsion_energy_and_charge_potential_match_decompiled_path() {
        let atomic_numbers = [1usize, 8];
        let mut rep_zeff = vec![0.0; 8];
        let mut rep_q = vec![0.0; 8];
        rep_zeff[0] = 1.5;
        rep_q[0] = 0.2;
        rep_zeff[7] = 8.0;
        rep_q[7] = 0.4;
        let eeqbc_charges = [0.5, -0.25];

        let mut cache = GxtbRepulsionCache::new(2);
        cache.matrix[[0, 1]] = 2.0;
        cache.matrix[[1, 0]] = 2.0;

        let mut atomwise_energy: [Real; 2] = [1.0, -2.0];
        repulsion_energy_atomwise(
            &atomic_numbers,
            GxtbRepulsionChargeLaw::decompiled_linear(&rep_zeff, &rep_q),
            &eeqbc_charges,
            &mut cache,
            &mut atomwise_energy,
        );

        let scaled_h: Real = 1.5 * (1.0 - 0.2 * 0.5);
        let scaled_o: Real = 8.0 * (1.0 - 0.4 * -0.25);
        let matvec_h_energy: Real = 0.5 * 2.0 * scaled_o;
        let matvec_o_energy: Real = 0.5 * 2.0 * scaled_h;
        let expected_h_energy: Real = 1.0 + scaled_h * matvec_h_energy;
        let expected_o_energy: Real = -2.0 + scaled_o * matvec_o_energy;
        assert!((atomwise_energy[0] - expected_h_energy).abs() < 1.0e-14);
        assert!((atomwise_energy[1] - expected_o_energy).abs() < 1.0e-14);

        let total = repulsion_energy(
            &atomic_numbers,
            GxtbRepulsionChargeLaw::decompiled_linear(&rep_zeff, &rep_q),
            &eeqbc_charges,
            &mut cache,
        );
        assert!((total - 2.0 * scaled_h * scaled_o).abs() < 1.0e-14);

        let mut potential: [Real; 2] = [10.0, 20.0];
        repulsion_charge_potential(
            &atomic_numbers,
            GxtbRepulsionChargeLaw::decompiled_linear(&rep_zeff, &rep_q),
            &eeqbc_charges,
            &mut cache,
            &mut potential,
        );

        let matvec_h: Real = 2.0 * scaled_o;
        let matvec_o: Real = 2.0 * scaled_h;
        let expected_h_potential: Real = 10.0 - rep_zeff[0] * rep_q[0] * matvec_h;
        let expected_o_potential: Real = 20.0 - rep_zeff[7] * rep_q[7] * matvec_o;
        assert!((potential[0] - expected_h_potential).abs() < 1.0e-14);
        assert!((potential[1] - expected_o_potential).abs() < 1.0e-14);
    }
}
