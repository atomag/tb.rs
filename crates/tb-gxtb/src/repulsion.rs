// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB repulsion helpers.
//!
//! Reference: `tblite/src/tblite/repulsion/gxtb.f90`

use mctc::env::Real;
use ndarray::{Array1, Array2, ArrayView2, ArrayView3};

/// g-xTB SI Eq. 53 quadratic effective-charge term weight for the decompiled binary path.
///
/// The paper equation is `Zeff(q) = Zeff0 * (1 - kq*q + kq2*q^2)`. Current
/// x64/ARM64 binaries expose only the linear `pa_rep_q` table and the recovered
/// `get_scaled_zeff` helper uses no quadratic table. Keep the full Eq. 53 code
/// shape below, but multiply the binary-path quadratic contribution by this
/// named zero until a real `kq2` table or enabled binary branch is recovered.
const GXTB_REPULSION_LINEAR_QUADRATIC_SCALE: Real = 0.0;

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
    /// Exact inputs that produced the current [`Self::matrix`].
    ///
    /// `matrix` depends only on geometry, translations, and the CN-scaled
    /// atomic alphas; the SCF varies only the charges, which enter through
    /// `scaled_zeff`/`matvec`. Retaining the producing inputs lets the energy
    /// and potential owners share one build per geometry instead of each
    /// rebuilding the same pair loop on every iteration.
    matrix_inputs: Option<GxtbRepulsionMatrixInputs>,
}

/// Pair-counting convention for periodic repulsion images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbRepulsionImageConvention {
    /// Count every unordered periodic atom pair once. A diagonal image has
    /// half weight in E = 1/2 Z^T M Z, as in checked-in tblite
    /// repulsion/effective.f90::get_repulsion_energy and get_repulsion_derivs.
    PeriodicPairs,
    /// Preserve both diagonal matrix writes of the pinned released x86
    /// get_repulsion_matrix_.V boundary for explicit binary audits.
    ReleasedDoubleDiagonal,
}

/// Exact producing inputs of the cached g-xTB repulsion matrix.
#[derive(Debug, Clone, PartialEq)]
struct GxtbRepulsionMatrixInputs {
    positions: Array2<Real>,
    translations: Array2<Real>,
    element_ids: Vec<usize>,
    atomic_alpha: Array1<Real>,
    pairs: Array2<GxtbRepulsionPairParameters>,
    cutoff: Real,
    image_convention: GxtbRepulsionImageConvention,
}

/// Element-wise charge dependence for the g-xTB repulsion effective charge.
///
/// The public paper/SI Eq. 53 defines a quadratic law,
/// `Zeff(q) = Zeff0 * (1 - kq * q + kq2 * q^2)`. The currently decompiled
/// executable slice only materializes the linear subset. Keep both forms
/// explicit so the binary path is not a silent zero-`kq2` fallback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GxtbRepulsionChargeLaw<'a> {
    Linear {
        rep_zeff: &'a [Real],
        rep_q: &'a [Real],
    },
    Quadratic {
        rep_zeff: &'a [Real],
        rep_q: &'a [Real],
        rep_q2: &'a [Real],
    },
}

impl<'a> GxtbRepulsionChargeLaw<'a> {
    pub fn linear(rep_zeff: &'a [Real], rep_q: &'a [Real]) -> Self {
        assert_eq!(
            rep_zeff.len(),
            rep_q.len(),
            "g-xTB linear repulsion charge tables differ in length"
        );
        Self::Linear { rep_zeff, rep_q }
    }

    pub fn quadratic(rep_zeff: &'a [Real], rep_q: &'a [Real], rep_q2: &'a [Real]) -> Self {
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
        Self::Quadratic {
            rep_zeff,
            rep_q,
            rep_q2,
        }
    }

    fn parameters(self, element: usize) -> (Real, Real, Real) {
        match self {
            Self::Linear { rep_zeff, rep_q } => {
                let zeff = rep_zeff
                    .get(element)
                    .copied()
                    .expect("missing g-xTB repulsion zeff parameter");
                let q_scale = rep_q
                    .get(element)
                    .copied()
                    .expect("missing g-xTB repulsion charge-scaling parameter");
                (zeff, q_scale, GXTB_REPULSION_LINEAR_QUADRATIC_SCALE)
            }
            Self::Quadratic {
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

    pub fn scaled_effective_charge_second_derivative(self, element: usize) -> Real {
        let (zeff, _q_scale, q2_scale) = self.parameters(element);
        2.0 * zeff * q2_scale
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
            matrix_inputs: None,
        }
    }

    pub fn resize(&mut self, natoms: usize) {
        self.resize_atom_vectors(natoms);

        if self.matrix.dim() != (natoms, natoms) {
            self.matrix = Array2::zeros((natoms, natoms));
        } else {
            self.matrix.fill(0.0);
        }
        self.matrix_inputs = None;
    }

    /// Resize the charge-dependent atom vectors without discarding the matrix.
    fn resize_atom_vectors(&mut self, natoms: usize) {
        if self.atomic_alpha.len() != natoms {
            self.atomic_alpha = Array1::zeros(natoms);
            self.scaled_zeff = Array1::zeros(natoms);
            self.matvec = Array1::zeros(natoms);
        } else {
            self.atomic_alpha.fill(0.0);
            self.scaled_zeff.fill(0.0);
            self.matvec.fill(0.0);
        }
    }

    /// Whether [`Self::matrix`] was built from exactly these inputs.
    ///
    /// Every value is compared bitwise against the retained producing inputs,
    /// so any difference at all — including a non-finite coordinate that never
    /// compares equal — forces a rebuild.
    fn matrix_matches(
        &self,
        positions: ArrayView2<Real>,
        translations: ArrayView2<Real>,
        element_ids: &[usize],
        parameters: &GxtbRepulsionParameters,
        image_convention: GxtbRepulsionImageConvention,
    ) -> bool {
        let Some(inputs) = self.matrix_inputs.as_ref() else {
            return false;
        };
        self.matrix.dim() == (positions.nrows(), positions.nrows())
            && inputs.positions == positions
            && inputs.translations == translations
            && inputs.element_ids == element_ids
            && inputs.atomic_alpha == self.atomic_alpha
            && inputs.pairs == parameters.pairs
            && inputs.cutoff == parameters.cutoff
            && inputs.image_convention == image_convention
    }
}

/// Compute g-xTB scaled effective nuclear charges.
///
/// The decompiled executable path uses the linear subset of g-xTB SI Eq. 53.
/// The `Quadratic` charge law carries the full paper form when a real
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

/// Evaluate the g-xTB repulsion pair kernel and its exact scalar derivatives.
///
/// Returns `(kernel, d_kernel/dR, d_kernel/dalpha)` for the already reduced
/// pair damping exponent `alpha`.
pub fn repulsion_pair_kernel_derivatives(
    distance: Real,
    pair: GxtbRepulsionPair,
) -> (Real, Real, Real) {
    assert!(distance > 0.0, "g-xTB repulsion distance must be positive");

    let rinv = 1.0 / distance;
    let rinv2 = rinv * rinv;
    let scale = pair.inverse.scale;
    let scaled_rinv = scale * rinv;
    let scaled_rinv2 = scaled_rinv * scaled_rinv;
    let scaled_rinv3 = scaled_rinv * scaled_rinv2;
    let scaled_rinv4 = scaled_rinv2 * scaled_rinv2;
    let shifted = distance + pair.r_offset;

    let inverse_kernel = 1.0
        + pair.inverse.first_order * rinv
        + pair.inverse.second_order * scaled_rinv2
        + pair.inverse.third_order * scaled_rinv3
        + pair.inverse.fourth_order * scaled_rinv4;

    let d_inverse_dr = -pair.inverse.first_order * rinv2
        - 2.0 * pair.inverse.second_order * scale * scale * rinv2 * rinv
        - 3.0 * pair.inverse.third_order * scale * scale * scale * rinv2 * rinv2
        - 4.0 * pair.inverse.fourth_order * scale * scale * scale * scale * rinv2 * rinv2 * rinv;

    let primary_power = shifted.powf(pair.damping.primary_exponent);
    let secondary_power = shifted.powf(pair.damping.secondary_exponent);
    let primary = (-pair.alpha * primary_power).exp();
    let secondary = (-(pair.alpha * pair.damping.secondary_alpha_scale * secondary_power)).exp();
    let damping = primary + pair.damping.secondary_weight * secondary;

    let d_primary_dr = -pair.alpha
        * pair.damping.primary_exponent
        * shifted.powf(pair.damping.primary_exponent - 1.0)
        * primary;
    let d_secondary_dr = -pair.alpha
        * pair.damping.secondary_alpha_scale
        * pair.damping.secondary_exponent
        * shifted.powf(pair.damping.secondary_exponent - 1.0)
        * secondary;
    let d_damping_dr = d_primary_dr + pair.damping.secondary_weight * d_secondary_dr;

    let d_damping_dalpha = -primary_power * primary
        - pair.damping.secondary_weight
            * pair.damping.secondary_alpha_scale
            * secondary_power
            * secondary;

    (
        inverse_kernel * damping,
        d_inverse_dr * damping + inverse_kernel * d_damping_dr,
        inverse_kernel * d_damping_dalpha,
    )
}

/// CN derivative of the atom-wise g-xTB repulsion damping exponent.
pub fn coordination_dependent_alpha_derivative(rep_alpha: Real, rep_cn: Real, cn: Real) -> Real {
    rep_alpha * rep_cn * 0.5 / (cn + 1.0e-12).sqrt()
}

/// Derivatives of the reduced pair exponent `ai*aj/(ai+aj)`.
pub fn reduced_pair_alpha_derivatives(alpha_i: Real, alpha_j: Real) -> (Real, Real) {
    let denominator = alpha_i + alpha_j;
    assert!(
        denominator != 0.0,
        "g-xTB reduced alpha denominator is zero"
    );
    let denom2 = denominator * denominator;
    (alpha_j * alpha_j / denom2, alpha_i * alpha_i / denom2)
}

fn add_atomic_adjoint_cartesian(
    adjoint: &[Real],
    derivatives: ArrayView3<'_, Real>,
    gradient: &mut Array2<Real>,
) {
    if derivatives.is_empty() {
        return;
    }
    let natoms = gradient.nrows().min(adjoint.len());
    assert_eq!(
        derivatives.shape()[0],
        3,
        "cartesian derivative axis must be 3"
    );
    assert!(
        derivatives.shape()[1] >= natoms && derivatives.shape()[2] >= natoms,
        "cartesian derivative tensor shape does not match atom count"
    );
    for moved_atom in 0..natoms {
        for cart in 0..3 {
            let mut value = 0.0;
            for source_atom in 0..natoms {
                value += adjoint[source_atom] * derivatives[[cart, moved_atom, source_atom]];
            }
            gradient[[moved_atom, cart]] += value;
        }
    }
}

fn add_atomic_adjoint_strain(
    adjoint: &[Real],
    derivatives: ArrayView3<'_, Real>,
    sigma: &mut Array2<Real>,
) {
    if derivatives.is_empty() {
        return;
    }
    let natoms = adjoint.len();
    assert_eq!(
        derivatives.shape()[0],
        3,
        "strain derivative row axis must be 3"
    );
    assert_eq!(
        derivatives.shape()[1],
        3,
        "strain derivative col axis must be 3"
    );
    assert!(
        derivatives.shape()[2] >= natoms,
        "strain derivative tensor shape does not match atom count"
    );
    for row in 0..3 {
        for col in 0..3 {
            let mut value = 0.0;
            for source_atom in 0..natoms {
                value += adjoint[source_atom] * derivatives[[row, col, source_atom]];
            }
            sigma[[row, col]] += value;
        }
    }
}

/// Explicit scalar and derivative conventions for periodic repulsion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbRepulsionDerivativeConvention {
    /// Differentiate the released double-diagonal energy matrix. This legacy
    /// audit convention is internally differentiable but fails cell replication.
    EnergyConsistent,
    /// Preserve the released scalar and its historical half-weight geometry
    /// response. These two released boundaries differ on diagonal images.
    HalfWeightedSelfImages,
    /// Use tblite's periodic pair counting for the scalar, charge potential,
    /// pair-distance, CN, and strain derivatives. This is the CPU model path.
    PeriodicPairEnergy,
}

/// Add the analytical coordinate and strain derivative of the g-xTB
/// charge-dependent repulsion scalar.
///
/// The derivative follows the paper/SI Sec. 1.6 split:
///
/// * explicit pair-distance derivative of the inverse-polynomial/exponential
///   repulsion kernel,
/// * CN derivative of the atom-wise damping exponents,
/// * and charge-response derivative of the effective nuclear charges.
///
/// The optional charge-response tensors can be zero-sized for fixed-charge
/// component tests.
#[allow(clippy::too_many_arguments)]
pub fn repulsion_gradient_sigma(
    positions: ArrayView2<'_, Real>,
    element_ids: &[usize],
    atomic_numbers: &[usize],
    coordination_numbers: &[Real],
    coordination_derivatives: ArrayView3<'_, Real>,
    coordination_strain_derivatives: ArrayView3<'_, Real>,
    charges: &[Real],
    charge_derivatives: ArrayView3<'_, Real>,
    charge_strain_derivatives: ArrayView3<'_, Real>,
    rep_alpha: &[Real],
    rep_cn: &[Real],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    translations: ArrayView2<'_, Real>,
    parameters: &GxtbRepulsionParameters,
    cache: &mut GxtbRepulsionCache,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) -> Real {
    repulsion_gradient_sigma_with_convention(
        positions, element_ids, atomic_numbers, coordination_numbers,
        coordination_derivatives, coordination_strain_derivatives, charges,
        charge_derivatives, charge_strain_derivatives, rep_alpha, rep_cn,
        charge_law, translations, parameters, cache, gradient, sigma,
        GxtbRepulsionDerivativeConvention::EnergyConsistent,
    )
}

/// Evaluate an explicitly selected repulsion derivative convention.
#[allow(clippy::too_many_arguments)]
pub fn repulsion_gradient_sigma_with_convention(
    positions: ArrayView2<'_, Real>,
    element_ids: &[usize],
    atomic_numbers: &[usize],
    coordination_numbers: &[Real],
    coordination_derivatives: ArrayView3<'_, Real>,
    coordination_strain_derivatives: ArrayView3<'_, Real>,
    charges: &[Real],
    charge_derivatives: ArrayView3<'_, Real>,
    charge_strain_derivatives: ArrayView3<'_, Real>,
    rep_alpha: &[Real],
    rep_cn: &[Real],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    translations: ArrayView2<'_, Real>,
    parameters: &GxtbRepulsionParameters,
    cache: &mut GxtbRepulsionCache,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    convention: GxtbRepulsionDerivativeConvention,
) -> Real {
    let natoms = positions.nrows();
    assert_eq!(positions.ncols(), 3, "g-xTB positions must be natoms x 3");
    assert_eq!(gradient.dim(), (natoms, 3), "gradient shape mismatch");
    assert_eq!(sigma.dim(), (3, 3), "sigma shape mismatch");
    assert_eq!(element_ids.len(), natoms, "missing element ids");
    assert_eq!(atomic_numbers.len(), natoms, "missing atomic numbers");
    assert_eq!(
        coordination_numbers.len(),
        natoms,
        "missing coordination numbers"
    );
    assert_eq!(charges.len(), natoms, "missing repulsion charges");

    let image_convention = match convention {
        GxtbRepulsionDerivativeConvention::PeriodicPairEnergy =>
            GxtbRepulsionImageConvention::PeriodicPairs,
        _ => GxtbRepulsionImageConvention::ReleasedDoubleDiagonal,
    };
    update_repulsion_cache_with_convention(
        positions,
        element_ids,
        atomic_numbers,
        coordination_numbers,
        rep_alpha,
        rep_cn,
        translations,
        parameters,
        cache,
        image_convention,
    );
    update_scaled_zeff_and_matvec(atomic_numbers, charge_law, charges, cache);
    {
        let GxtbRepulsionCache {
            matrix,
            scaled_zeff,
            matvec,
            ..
        } = cache;
        symmetric_matrix_vector_product(matrix, scaled_zeff, 1.0, matvec);
    }

    let mut energy = 0.0;
    for iat in 0..natoms {
        energy += 0.5 * cache.scaled_zeff[iat] * cache.matvec[iat];
    }

    let mut alpha_adjoint = vec![0.0; natoms];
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
                let rij = [
                    positions[[iat, 0]] - positions[[jat, 0]] - translations[[itr, 0]],
                    positions[[iat, 1]] - positions[[jat, 1]] - translations[[itr, 1]],
                    positions[[iat, 2]] - positions[[jat, 2]] - translations[[itr, 2]],
                ];
                let r2 = rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2];
                if r2 > cutoff2 || r2 < EPSILON {
                    continue;
                }
                let distance = r2.sqrt();
                let alpha_i = cache.atomic_alpha[iat];
                let alpha_j = cache.atomic_alpha[jat];
                let alpha = reduced_pair_alpha(alpha_i, alpha_j);
                let pair = GxtbRepulsionPair {
                    alpha,
                    r_offset: pair_parameters.r_offset,
                    inverse: pair_parameters.inverse,
                    damping: pair_parameters.damping,
                };
                let (_, d_kernel_dr, d_kernel_dalpha) =
                    repulsion_pair_kernel_derivatives(distance, pair);
                let charge_factor = cache.scaled_zeff[iat] * cache.scaled_zeff[jat];
                // The physical periodic sum is 1/2 sum_{A,B,T}' Z_A Z_B K_AB(T).
                // Off-diagonal atom pairs are traversed once; diagonal images
                // retain their half weight, including both CN endpoints.
                let pair_weight = if iat == jat
                    && convention != GxtbRepulsionDerivativeConvention::EnergyConsistent
                { 0.5 } else { 1.0 };

                let prefactor = pair_weight * charge_factor * d_kernel_dr / distance;
                let direction = [prefactor * rij[0], prefactor * rij[1], prefactor * rij[2]];

                if iat != jat {
                    for cart in 0..3 {
                        gradient[[iat, cart]] += direction[cart];
                        gradient[[jat, cart]] -= direction[cart];
                    }
                }

                for row in 0..3 {
                    for col in 0..3 {
                        sigma[[row, col]] += direction[row] * rij[col];
                    }
                }

                let pair_alpha_adjoint = pair_weight * charge_factor * d_kernel_dalpha;
                let (dalpha_dai, dalpha_daj) = reduced_pair_alpha_derivatives(alpha_i, alpha_j);
                alpha_adjoint[iat] += pair_alpha_adjoint * dalpha_dai;
                alpha_adjoint[jat] += pair_alpha_adjoint * dalpha_daj;
            }
        }
    }

    let mut cn_adjoint = vec![0.0; natoms];
    for iat in 0..natoms {
        let element = atomic_numbers[iat]
            .checked_sub(1)
            .expect("atomic numbers are one-based");
        let alpha0 = rep_alpha
            .get(element)
            .copied()
            .expect("missing g-xTB repulsion alpha parameter");
        let cn_scale = rep_cn
            .get(element)
            .copied()
            .expect("missing g-xTB repulsion CN alpha-scale parameter");
        cn_adjoint[iat] = alpha_adjoint[iat]
            * coordination_dependent_alpha_derivative(alpha0, cn_scale, coordination_numbers[iat]);
    }
    add_atomic_adjoint_cartesian(&cn_adjoint, coordination_derivatives, gradient);
    add_atomic_adjoint_strain(&cn_adjoint, coordination_strain_derivatives, sigma);

    let mut charge_adjoint = vec![0.0; natoms];
    for iat in 0..natoms {
        let element = atomic_numbers[iat]
            .checked_sub(1)
            .expect("atomic numbers are one-based");
        charge_adjoint[iat] = charge_law.scaled_effective_charge_derivative(element, charges[iat])
            * cache.matvec[iat];
    }
    add_atomic_adjoint_cartesian(&charge_adjoint, charge_derivatives, gradient);
    add_atomic_adjoint_strain(&charge_adjoint, charge_strain_derivatives, sigma);

    energy
}

/// Evaluate the exact fixed-charge mixed derivative `(d^2 E_rep / dq dR) . dq`
/// and corresponding strain derivative `(d^2 E_rep / dq d_eps) . dq` along
/// `charge_response = dq` at fixed base `charges = q_0`.
///
/// With `E_rep(q, R) = (1/2) sum_{i,j} Z_i(q_i) M_{ij}(R, CN(R)) Z_j(q_j)`,
/// the directional derivative along `dq` at fixed `(q_0, dq)` replaces every
/// pair factor `Z_i Z_j` with `dZ_i Z_j + Z_i dZ_j`, where
/// `dZ_i = Z'_i(q_{0,i}) * dq_i`. Returns `dq^T V_rep(q_0; R)`.
#[allow(clippy::too_many_arguments)]
pub fn repulsion_gradient_sigma_response_with_convention(
    positions: ArrayView2<'_, Real>,
    element_ids: &[usize],
    atomic_numbers: &[usize],
    coordination_numbers: &[Real],
    coordination_derivatives: ArrayView3<'_, Real>,
    coordination_strain_derivatives: ArrayView3<'_, Real>,
    charges: &[Real],
    charge_response: &[Real],
    rep_alpha: &[Real],
    rep_cn: &[Real],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    translations: ArrayView2<'_, Real>,
    parameters: &GxtbRepulsionParameters,
    cache: &mut GxtbRepulsionCache,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    convention: GxtbRepulsionDerivativeConvention,
) -> Real {
    let natoms = positions.nrows();
    assert_eq!(positions.ncols(), 3, "g-xTB positions must be natoms x 3");
    assert_eq!(gradient.dim(), (natoms, 3), "gradient shape mismatch");
    assert_eq!(sigma.dim(), (3, 3), "sigma shape mismatch");
    assert_eq!(element_ids.len(), natoms, "missing element ids");
    assert_eq!(atomic_numbers.len(), natoms, "missing atomic numbers");
    assert_eq!(
        coordination_numbers.len(),
        natoms,
        "missing coordination numbers"
    );
    assert_eq!(charges.len(), natoms, "missing repulsion charges");
    assert_eq!(
        charge_response.len(),
        natoms,
        "missing repulsion charge response"
    );

    let image_convention = match convention {
        GxtbRepulsionDerivativeConvention::PeriodicPairEnergy => {
            GxtbRepulsionImageConvention::PeriodicPairs
        }
        _ => GxtbRepulsionImageConvention::ReleasedDoubleDiagonal,
    };
    update_repulsion_cache_with_convention(
        positions,
        element_ids,
        atomic_numbers,
        coordination_numbers,
        rep_alpha,
        rep_cn,
        translations,
        parameters,
        cache,
        image_convention,
    );
    update_scaled_zeff_and_matvec(atomic_numbers, charge_law, charges, cache);
    {
        let GxtbRepulsionCache {
            matrix,
            scaled_zeff,
            matvec,
            ..
        } = cache;
        symmetric_matrix_vector_product(matrix, scaled_zeff, 1.0, matvec);
    }

    let mut d_scaled_zeff = vec![0.0; natoms];
    let mut energy_response = 0.0;
    for iat in 0..natoms {
        let element = atomic_numbers[iat]
            .checked_sub(1)
            .expect("atomic numbers are one-based");
        d_scaled_zeff[iat] = charge_law.scaled_effective_charge_derivative(element, charges[iat])
            * charge_response[iat];
        energy_response += d_scaled_zeff[iat] * cache.matvec[iat];
    }

    let mut alpha_adjoint = vec![0.0; natoms];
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
                let rij = [
                    positions[[iat, 0]] - positions[[jat, 0]] - translations[[itr, 0]],
                    positions[[iat, 1]] - positions[[jat, 1]] - translations[[itr, 1]],
                    positions[[iat, 2]] - positions[[jat, 2]] - translations[[itr, 2]],
                ];
                let r2 = rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2];
                if r2 > cutoff2 || r2 < EPSILON {
                    continue;
                }
                let distance = r2.sqrt();
                let alpha_i = cache.atomic_alpha[iat];
                let alpha_j = cache.atomic_alpha[jat];
                let alpha = reduced_pair_alpha(alpha_i, alpha_j);
                let pair = GxtbRepulsionPair {
                    alpha,
                    r_offset: pair_parameters.r_offset,
                    inverse: pair_parameters.inverse,
                    damping: pair_parameters.damping,
                };
                let (_, d_kernel_dr, d_kernel_dalpha) =
                    repulsion_pair_kernel_derivatives(distance, pair);
                let d_charge_factor = d_scaled_zeff[iat] * cache.scaled_zeff[jat]
                    + cache.scaled_zeff[iat] * d_scaled_zeff[jat];
                let pair_weight = if iat == jat
                    && convention != GxtbRepulsionDerivativeConvention::EnergyConsistent
                {
                    0.5
                } else {
                    1.0
                };

                let prefactor = pair_weight * d_charge_factor * d_kernel_dr / distance;
                let direction = [prefactor * rij[0], prefactor * rij[1], prefactor * rij[2]];

                if iat != jat {
                    for cart in 0..3 {
                        gradient[[iat, cart]] += direction[cart];
                        gradient[[jat, cart]] -= direction[cart];
                    }
                }

                for row in 0..3 {
                    for col in 0..3 {
                        sigma[[row, col]] += direction[row] * rij[col];
                    }
                }

                let pair_alpha_adjoint = pair_weight * d_charge_factor * d_kernel_dalpha;
                let (dalpha_dai, dalpha_daj) = reduced_pair_alpha_derivatives(alpha_i, alpha_j);
                alpha_adjoint[iat] += pair_alpha_adjoint * dalpha_dai;
                alpha_adjoint[jat] += pair_alpha_adjoint * dalpha_daj;
            }
        }
    }

    let mut cn_adjoint = vec![0.0; natoms];
    for iat in 0..natoms {
        let element = atomic_numbers[iat]
            .checked_sub(1)
            .expect("atomic numbers are one-based");
        let alpha0 = rep_alpha
            .get(element)
            .copied()
            .expect("missing g-xTB repulsion alpha parameter");
        let cn_scale = rep_cn
            .get(element)
            .copied()
            .expect("missing g-xTB repulsion CN alpha-scale parameter");
        cn_adjoint[iat] = alpha_adjoint[iat]
            * coordination_dependent_alpha_derivative(alpha0, cn_scale, coordination_numbers[iat]);
    }
    add_atomic_adjoint_cartesian(&cn_adjoint, coordination_derivatives, gradient);
    add_atomic_adjoint_strain(&cn_adjoint, coordination_strain_derivatives, sigma);

    energy_response
}

/// Fill the released-binary repulsion matrix for an explicit boundary audit.
///
/// This preserves the decompiled double-diagonal scalar. The CPU model selects
/// `PeriodicPairs` through [`update_repulsion_cache_with_convention`].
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
    update_repulsion_cache_with_convention(
        positions, element_ids, atomic_numbers, coordination_numbers,
        rep_alpha, rep_cn, translations, parameters, cache,
        GxtbRepulsionImageConvention::ReleasedDoubleDiagonal,
    );
}

/// Fill a geometry cache with an explicit periodic pair-counting convention.
/// The convention participates in cache identity, so switching between a source
/// calculation and a released-binary audit cannot reuse a different matrix.
#[allow(clippy::too_many_arguments)]
pub fn update_repulsion_cache_with_convention(
    positions: ArrayView2<Real>,
    element_ids: &[usize],
    atomic_numbers: &[usize],
    coordination_numbers: &[Real],
    rep_alpha: &[Real],
    rep_cn: &[Real],
    translations: ArrayView2<Real>,
    parameters: &GxtbRepulsionParameters,
    cache: &mut GxtbRepulsionCache,
    image_convention: GxtbRepulsionImageConvention,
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

    cache.resize_atom_vectors(natoms);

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

    // The pair loop below consumes only the geometry, the translations, the
    // element/pair parameters, and the CN-scaled atomic alphas recomputed just
    // above. None of those change while the SCF varies the charges, so the
    // energy and potential owners share one build per geometry.
    if cache.matrix_matches(positions, translations, element_ids, parameters, image_convention) {
        return;
    }
    if cache.matrix.dim() != (natoms, natoms) {
        cache.matrix = Array2::zeros((natoms, natoms));
    } else {
        cache.matrix.fill(0.0);
    }
    cache.matrix_inputs = None;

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
                // tblite repulsion/effective.f90 counts iat == jat once,
                // yielding the 1/2 self-image weight in the quadratic energy.
                // The released x86 get_repulsion_matrix_.V writes twice at
                // 0x1d4347a/0x1d434cf; preserve that only in the named audit.
                // Capture SHA256:
                // 7c50156d6a8622d9908bedbe876400adc8365ae7e1a69dd01b3a5f4d5bbc0e33.
                cache.matrix[[jat, iat]] += value;
                if iat != jat || image_convention == GxtbRepulsionImageConvention::ReleasedDoubleDiagonal {
                    cache.matrix[[iat, jat]] += value;
                }
            }
        }
    }

    cache.matrix_inputs = Some(GxtbRepulsionMatrixInputs {
        positions: positions.to_owned(),
        translations: translations.to_owned(),
        element_ids: element_ids.to_vec(),
        atomic_alpha: cache.atomic_alpha.clone(),
        pairs: parameters.pairs.clone(),
        cutoff: parameters.cutoff,
        image_convention,
    });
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

/// Exact tangent of [`repulsion_charge_potential`] along a charge change.
///
/// With `E = (1/2) Z^T M Z`, `Z_i = Z_i(q_i)` and the potential
/// `V_i = Z'_i (M Z)_i`, the tangent is
/// `dV_i = Z''_i dq_i (M Z)_i + Z'_i (M (Z' o dq))_i`.
/// The pair matrix must already match the current geometry.
pub fn repulsion_charge_potential_response(
    atomic_numbers: &[usize],
    charge_law: GxtbRepulsionChargeLaw<'_>,
    charges: &[Real],
    charge_response: &[Real],
    cache: &mut GxtbRepulsionCache,
    potential: &mut [Real],
) {
    let natoms = atomic_numbers.len();
    assert!(
        potential.len() >= natoms && charge_response.len() == natoms,
        "g-xTB repulsion response vectors must match the atom list"
    );
    update_scaled_zeff_and_matvec(atomic_numbers, charge_law, charges, cache);
    let mut mz = Array1::<Real>::zeros(natoms);
    symmetric_matrix_vector_product(&cache.matrix, &cache.scaled_zeff, 1.0, &mut mz);
    let mut zprime_dq = Array1::<Real>::zeros(natoms);
    let mut zprime = vec![0.0; natoms];
    let mut zsecond = vec![0.0; natoms];
    for iat in 0..natoms {
        let element = atomic_numbers[iat]
            .checked_sub(1)
            .expect("atomic numbers are one-based");
        zprime[iat] = charge_law.scaled_effective_charge_derivative(element, charges[iat]);
        zsecond[iat] = charge_law.scaled_effective_charge_second_derivative(element);
        zprime_dq[iat] = zprime[iat] * charge_response[iat];
    }
    let mut m_zprime_dq = Array1::<Real>::zeros(natoms);
    symmetric_matrix_vector_product(&cache.matrix, &zprime_dq, 1.0, &mut m_zprime_dq);
    for iat in 0..natoms {
        potential[iat] +=
            zsecond[iat] * charge_response[iat] * mz[iat] + zprime[iat] * m_zprime_dq[iat];
    }
}

#[cfg(test)]
mod tests {
    use super::{
        coordination_dependent_alpha, coordination_dependent_alpha_derivative, reduced_pair_alpha,
        repulsion_charge_potential, repulsion_energy, repulsion_energy_atomwise,
        repulsion_gradient_sigma, repulsion_pair_kernel, repulsion_pair_kernel_derivatives,
        scaled_effective_charges, update_repulsion_cache, GxtbRepulsionCache,
        GxtbRepulsionChargeLaw, GxtbRepulsionDamping, GxtbRepulsionInverseKernel,
        GxtbRepulsionPair, GxtbRepulsionPairParameters, GxtbRepulsionParameters,
        GXTB_REPULSION_LINEAR_QUADRATIC_SCALE,
    };
    use mctc::env::Real;
    use ndarray::{array, Array2, Array3};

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
            GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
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
        let charge_law = GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q);
        let charge: Real = 0.5;

        let (zeff, q_scale, q2_scale) = charge_law.parameters(0);
        assert_eq!(q2_scale, GXTB_REPULSION_LINEAR_QUADRATIC_SCALE);
        assert_eq!(GXTB_REPULSION_LINEAR_QUADRATIC_SCALE, 0.0);

        let expected = zeff
            * (1.0 - q_scale * charge + GXTB_REPULSION_LINEAR_QUADRATIC_SCALE * charge * charge);
        let expected_derivative =
            zeff * (-q_scale + 2.0 * GXTB_REPULSION_LINEAR_QUADRATIC_SCALE * charge);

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
        let charge_law = GxtbRepulsionChargeLaw::quadratic(&rep_zeff, &rep_q, &rep_q2);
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

    /// The retained matrix must be bitwise identical to a from-scratch build.
    ///
    /// The SCF calls `update_repulsion_cache` once for the energy and once for
    /// the potential on every iteration with the same geometry, so the reuse
    /// path is the normal path and may not perturb a single bit.
    #[test]
    fn repulsion_cache_reuse_is_bitwise_identical_and_rebuilds_on_change() {
        let pair = test_pair_parameters();
        let parameters = GxtbRepulsionParameters {
            pairs: Array2::from_elem((1, 1), pair),
            cutoff: 5.0,
        };
        let positions = array![[0.0, 0.0, 0.0], [1.7, 0.0, 0.0], [0.0, 2.1, 0.3]];
        let translations = array![[0.0, 0.0, 0.0]];
        let element_ids = [0usize, 0, 0];
        let rep_alpha = [0.6];
        let rep_cn = [0.2];
        let atomic_numbers = [1usize, 1, 1];
        let coordination_numbers = [0.25, 0.81, 1.4];

        let update =
            |cache: &mut GxtbRepulsionCache, cn: &[Real], pos: ndarray::ArrayView2<Real>| {
                update_repulsion_cache(
                    pos,
                    &element_ids,
                    &atomic_numbers,
                    cn,
                    &rep_alpha,
                    &rep_cn,
                    translations.view(),
                    &parameters,
                    cache,
                );
            };

        let mut cache = GxtbRepulsionCache::new(3);
        update(&mut cache, &coordination_numbers, positions.view());
        let first = cache.matrix.clone();

        // Second call with identical inputs must reuse, not rebuild.
        update(&mut cache, &coordination_numbers, positions.view());
        assert_eq!(
            cache.matrix, first,
            "reused g-xTB repulsion matrix must be bitwise identical"
        );

        // A changed coordination number must force a rebuild that matches a
        // fresh cache exactly.
        let shifted_cn = [0.25, 0.9, 1.4];
        update(&mut cache, &shifted_cn, positions.view());
        let mut fresh = GxtbRepulsionCache::new(3);
        update(&mut fresh, &shifted_cn, positions.view());
        assert_eq!(
            cache.matrix, fresh.matrix,
            "g-xTB repulsion matrix must rebuild when the coordination numbers change"
        );
        assert_ne!(
            cache.matrix, first,
            "a changed coordination number must change the repulsion matrix"
        );

        // A changed geometry must likewise force a rebuild.
        let moved = array![[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [0.0, 2.1, 0.3]];
        update(&mut cache, &shifted_cn, moved.view());
        let mut moved_fresh = GxtbRepulsionCache::new(3);
        update(&mut moved_fresh, &shifted_cn, moved.view());
        assert_eq!(
            cache.matrix, moved_fresh.matrix,
            "g-xTB repulsion matrix must rebuild when the positions change"
        );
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
    fn released_periodic_self_image_matrix_doubles_the_source_scalar_weight() {
        let pair = test_pair_parameters();
        let parameters = GxtbRepulsionParameters {
            pairs: Array2::from_elem((1, 1), pair),
            cutoff: 5.0,
        };
        let positions = array![[0.0, 0.0, 0.0]];
        let translations = array![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]];
        let element_ids = [0usize];
        let atomic_numbers = [1usize];
        let rep_alpha = [1.15];
        let rep_cn = [0.28];
        let coordination_numbers = [0.31];
        let charges = [0.18];
        let rep_zeff = [1.43];
        let rep_q = [0.17];
        let mut cache = GxtbRepulsionCache::new(1);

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

        let atomic_alpha =
            coordination_dependent_alpha(rep_alpha[0], rep_cn[0], coordination_numbers[0]);
        let image_kernel = repulsion_pair_kernel(
            2.0,
            GxtbRepulsionPair {
                alpha: reduced_pair_alpha(atomic_alpha, atomic_alpha),
                r_offset: pair.r_offset,
                inverse: pair.inverse,
                damping: pair.damping,
            },
        );
        assert!(image_kernel.abs() > 1.0e-8, "self-image gate is vacuous");
        assert!(
            (cache.matrix[[0, 0]] - 4.0 * image_kernel).abs() < 1.0e-14,
            "released matrix must write each of the two ±T diagonal images twice"
        );

        let released_energy = repulsion_energy(
            &atomic_numbers,
            GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
            &charges,
            &mut cache,
        );
        let scaled_zeff = rep_zeff[0] * (1.0 - rep_q[0] * charges[0]);
        let source_half_weight_energy = scaled_zeff * scaled_zeff * image_kernel;
        assert!(
            (released_energy - 2.0 * source_half_weight_energy).abs() < 1.0e-14,
            "released doubled-diagonal scalar must remain separately named from the tblite source half-weight"
        );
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
            GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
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
            GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
            &eeqbc_charges,
            &mut cache,
        );
        assert!((total - 2.0 * scaled_h * scaled_o).abs() < 1.0e-14);

        let mut potential: [Real; 2] = [10.0, 20.0];
        repulsion_charge_potential(
            &atomic_numbers,
            GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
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
    fn sample_pair_parameters() -> GxtbRepulsionPairParameters {
        GxtbRepulsionPairParameters {
            r_offset: 0.21,
            inverse: GxtbRepulsionInverseKernel {
                first_order: 0.31,
                scale: 0.77,
                second_order: 0.043,
                third_order: -0.012,
                fourth_order: 0.006,
            },
            damping: GxtbRepulsionDamping {
                primary_exponent: 1.5,
                secondary_exponent: 2.0,
                secondary_alpha_scale: 0.73,
                secondary_weight: 0.0046511298,
            },
        }
    }

    #[test]
    fn repulsion_pair_kernel_derivatives_match_central_difference() {
        let pair = GxtbRepulsionPair {
            alpha: 0.81,
            r_offset: sample_pair_parameters().r_offset,
            inverse: sample_pair_parameters().inverse,
            damping: sample_pair_parameters().damping,
        };
        let distance = 1.43;
        let step = 1.0e-6;
        let (_, d_dr, d_dalpha) = repulsion_pair_kernel_derivatives(distance, pair);

        let fd_dr = (repulsion_pair_kernel(distance + step, pair)
            - repulsion_pair_kernel(distance - step, pair))
            / (2.0 * step);

        let mut plus_alpha = pair;
        plus_alpha.alpha += step;
        let mut minus_alpha = pair;
        minus_alpha.alpha -= step;
        let fd_da = (repulsion_pair_kernel(distance, plus_alpha)
            - repulsion_pair_kernel(distance, minus_alpha))
            / (2.0 * step);

        assert!(
            (d_dr - fd_dr).abs() < 1.0e-8,
            "repulsion radial derivative mismatch: analytic={d_dr:.16e} fd={fd_dr:.16e}"
        );
        assert!(
            (d_dalpha - fd_da).abs() < 1.0e-8,
            "repulsion alpha derivative mismatch: analytic={d_dalpha:.16e} fd={fd_da:.16e}"
        );

        let dalpha_dcn = coordination_dependent_alpha_derivative(1.2, 0.4, 2.3);
        let fd_dalpha_dcn = (coordination_dependent_alpha(1.2, 0.4, 2.3 + step)
            - coordination_dependent_alpha(1.2, 0.4, 2.3 - step))
            / (2.0 * step);
        assert!((dalpha_dcn - fd_dalpha_dcn).abs() < 1.0e-8);
    }

    #[test]
    fn repulsion_gradient_and_sigma_match_fixed_charge_central_difference() {
        let positions = array![[0.0, 0.0, 0.0], [1.37, 0.22, -0.09]];
        let translations = array![[0.0, 0.0, 0.0]];
        let element_ids = [0usize, 0usize];
        let atomic_numbers = [1usize, 1usize];
        let rep_alpha = [1.15];
        let rep_cn = [0.28];
        let coordination_numbers = [0.31, 0.47];
        let charges = [0.18, -0.21];
        let rep_zeff = [1.43];
        let rep_q = [0.17];
        let parameters = GxtbRepulsionParameters {
            pairs: Array2::from_elem((1, 1), sample_pair_parameters()),
            cutoff: 12.0,
        };

        let mut gradient = Array2::<Real>::zeros((2, 3));
        let mut sigma = Array2::<Real>::zeros((3, 3));
        let zero_cart = Array3::<Real>::zeros((3, 2, 2));
        let zero_strain = Array3::<Real>::zeros((3, 3, 2));
        let mut cache = GxtbRepulsionCache::new(2);
        let energy = repulsion_gradient_sigma(
            positions.view(),
            &element_ids,
            &atomic_numbers,
            &coordination_numbers,
            zero_cart.view(),
            zero_strain.view(),
            &charges,
            zero_cart.view(),
            zero_strain.view(),
            &rep_alpha,
            &rep_cn,
            GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
            translations.view(),
            &parameters,
            &mut cache,
            &mut gradient,
            &mut sigma,
        );

        let mut energy_cache = GxtbRepulsionCache::new(2);
        update_repulsion_cache(
            positions.view(),
            &element_ids,
            &atomic_numbers,
            &coordination_numbers,
            &rep_alpha,
            &rep_cn,
            translations.view(),
            &parameters,
            &mut energy_cache,
        );
        let scalar = repulsion_energy(
            &atomic_numbers,
            GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
            &charges,
            &mut energy_cache,
        );
        assert!((energy - scalar).abs() < 1.0e-12);

        let step = 1.0e-5;
        for cart in 0..3 {
            let mut plus = positions.clone();
            plus[[1, cart]] += step;
            let mut minus = positions.clone();
            minus[[1, cart]] -= step;
            let mut plus_cache = GxtbRepulsionCache::new(2);
            update_repulsion_cache(
                plus.view(),
                &element_ids,
                &atomic_numbers,
                &coordination_numbers,
                &rep_alpha,
                &rep_cn,
                translations.view(),
                &parameters,
                &mut plus_cache,
            );
            let plus_energy = repulsion_energy(
                &atomic_numbers,
                GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
                &charges,
                &mut plus_cache,
            );
            let mut minus_cache = GxtbRepulsionCache::new(2);
            update_repulsion_cache(
                minus.view(),
                &element_ids,
                &atomic_numbers,
                &coordination_numbers,
                &rep_alpha,
                &rep_cn,
                translations.view(),
                &parameters,
                &mut minus_cache,
            );
            let minus_energy = repulsion_energy(
                &atomic_numbers,
                GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
                &charges,
                &mut minus_cache,
            );
            let fd = (plus_energy - minus_energy) / (2.0 * step);
            assert!(
                (gradient[[1, cart]] - fd).abs() < 1.0e-8,
                "repulsion gradient mismatch cart={cart}: analytic={:.16e} fd={:.16e}",
                gradient[[1, cart]],
                fd
            );
        }

        let strain_step = 1.0e-5;
        let mut plus = positions.clone();
        let mut minus = positions.clone();
        for atom in 0..2 {
            plus[[atom, 0]] *= 1.0 + strain_step;
            minus[[atom, 0]] *= 1.0 - strain_step;
        }
        let mut plus_cache = GxtbRepulsionCache::new(2);
        update_repulsion_cache(
            plus.view(),
            &element_ids,
            &atomic_numbers,
            &coordination_numbers,
            &rep_alpha,
            &rep_cn,
            translations.view(),
            &parameters,
            &mut plus_cache,
        );
        let plus_energy = repulsion_energy(
            &atomic_numbers,
            GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
            &charges,
            &mut plus_cache,
        );
        let mut minus_cache = GxtbRepulsionCache::new(2);
        update_repulsion_cache(
            minus.view(),
            &element_ids,
            &atomic_numbers,
            &coordination_numbers,
            &rep_alpha,
            &rep_cn,
            translations.view(),
            &parameters,
            &mut minus_cache,
        );
        let minus_energy = repulsion_energy(
            &atomic_numbers,
            GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q),
            &charges,
            &mut minus_cache,
        );
        let fd_sigma_xx = (plus_energy - minus_energy) / (2.0 * strain_step);
        assert!(
            (sigma[[0, 0]] - fd_sigma_xx).abs() < 1.0e-8,
            "repulsion sigma mismatch: analytic={:.16e} fd={fd_sigma_xx:.16e}",
            sigma[[0, 0]]
        );
    }
}
