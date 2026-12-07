
// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB anisotropic multipole-expanded electrostatics.
//!
//! References:
//! - g-xTB SI Sec. 1.11, Eq. 116 for the full multipole energy through
//!   quadrupole-quadrupole interaction.
//! - g-xTB SI Eq. 117 for the error-function damping.
//! - Released `get_multipole_matrix/get_potential` ownership for the full
//!   five-channel Eq. 116 Fock source, including internal-CN dipole scaling.

#[path = "curvature.rs"]
mod curvature;
pub(crate) use curvature::MultipoleNuclearResponse;

#[path = "periodic_higher.rs"]
mod periodic_higher;

use super::super::support::{arithmetic_average, vdw_pair_radius};
use crate::coulomb::multipole::{
    build_periodic_multipole_matrices_with_damping,
    periodic_multipole_gradient_sigma_with_pair_damping,
    periodic_multipole_rank_derivatives_with_pair_damping,
    GxtbPeriodicMultipoleDerivativeConvention, PeriodicMultipoleMatrices,
    PeriodicMultipoleRankDerivatives,
};
use crate::error::{Error, Result};
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use mctc::lattice::bounded_lattice_translations_for_cutoff;
use ndarray::{Array1, Array2};
use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::ops::{Add, Div, Mul, Neg, Sub};
use tb_gxtb_scalar::pair;
use pair::{aes_pair_rank_energy, dot3, quadrupole_vector_contract, AesMoment};

const GXTB_AES_K3: Real = 0.340_591_019_1;
const GXTB_AES_K5: Real = 0.169_131_061_4;
const GXTB_AES_K7: Real = 0.074_034_339;
const GXTB_AES_K9: Real = -0.02;
const GXTB_AES_K3S: Real = 0.5;
const GXTB_AES_K5S: Real = 1.0;
const GXTB_AES_K7S: Real = 1.0;
const GXTB_AES_K9S: Real = 1.0;
const GXTB_AES_PERIODIC_TRANSLATION_CUTOFF: Real = 30.0;

const GXTB_AES_CN_SQRT_EPSILON: Real = 1.0e-12;
const GXTB_AES_CN_SQRT_OFFSET: Real = 1.0e-6;

const FORTRAN_TO_INTERNAL_QPAT_INDEX: [usize; 6] = [0, 1, 3, 2, 4, 5];
// `xtb_aespot_mp_setvsdq_` returns VQ in descriptor order
// (xx, yy, zz, xy, xz, yz), distinct from the internal integral order.
const SETVSDQ_SHAPE_TO_PACKED_QPAT_INDEX: [usize; 6] = [0, 3, 1, 4, 5, 2];

/// Global g-xTB AES damping constants for SI Eq. 117.
///
/// The defaults are recovered from the x86_64
/// `tblite_xtb_gxtb::add_coulomb -> new_gxtb_multipole` call:
/// `k3`, `k5`, `k7`, `k9` are passed as arguments 5-8, while `k3s` through
/// `k9s` are the final four stack arguments. The order matters because `k9`
/// is negative in the binary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DampingParameters {
    pub k3: Real,
    pub k5: Real,
    pub k7: Real,
    pub k9: Real,
    pub k3s: Real,
    pub k5s: Real,
    pub k7s: Real,
    pub k9s: Real,
}

/// Damping values `f_n^AES(R_AB)` from SI Eq. 117 for a single pair.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DampingValues {
    pub f3: Real,
    pub f5: Real,
    pub f7: Real,
    pub f9: Real,
}

/// Explicit multipliers for the five SI Eq. 116 groups.
///
/// Energy and Fock weights are stored separately for controlled equation-level
/// tests. Finite reference parity and the physical periodic extension use all
/// five channels. The explicit historical periodic replay keeps its zero DQ/QQ.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TermWeights {
    pub charge_dipole: Real,
    pub dipole_dipole: Real,
    pub charge_quadrupole: Real,
    pub dipole_quadrupole: Real,
    pub quadrupole_quadrupole: Real,
}

/// Decomposed SI Eq. 116 energy terms.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EnergyTerms {
    pub charge_dipole: Real,
    pub dipole_dipole: Real,
    pub charge_quadrupole: Real,
    pub dipole_quadrupole: Real,
    pub quadrupole_quadrupole: Real,
}

/// Finite and physical periodic g-xTB AES model.
/// Periodic DQ/QQ use a smooth 80-Bohr real-space cutoff by default; numerical
/// cutoff convergence is independent of electronic and Brillouin-zone convergence.
#[derive(Debug, Clone, PartialEq)]
pub struct Electrostatics {
    reference_distances: Array2<Real>,
    damping: DampingParameters,
    energy_weights: TermWeights,
    fock_weights: TermWeights,
    dipole_response_scale: Vec<Real>,
    periodic_convention: GxtbAesPeriodicConvention,
    periodic_matrices: RefCell<Option<GxtbAesPeriodicMatrixCache>>,
    higher_rank_cutoff: [Real; 2],
    higher_rank_cache: RefCell<Option<periodic_higher::HigherRankCache>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GxtbAesPeriodicConvention {
    Variational,
    UnscaledFirstDipoleNoTrace,
}

#[derive(Debug, Clone, PartialEq)]
struct GxtbAesPeriodicMatrixCache {
    structure_signature: u64,
    matrices: PeriodicMultipoleMatrices,
}

impl DampingParameters {
    /// Recovered g-xTB 2025 damping defaults for SI Eq. 117.
    pub fn gxtb_2025_defaults() -> Self {
        Self {
            k3: GXTB_AES_K3,
            k5: GXTB_AES_K5,
            k7: GXTB_AES_K7,
            k9: GXTB_AES_K9,
            k3s: GXTB_AES_K3S,
            k5s: GXTB_AES_K5S,
            k7s: GXTB_AES_K7S,
            k9s: GXTB_AES_K9S,
        }
    }

    /// Evaluate SI Eq. 117:
    /// `f_n^AES(R_AB) = 0.5 k_n^AES [1 - erf(-k_n^{AES,s}(R_AB - R0_AB))]`.
    pub fn damping_values(self, distance: Real, reference_distance: Real) -> DampingValues {
        DampingValues {
            f3: aes_damping_value(self.k3, self.k3s, distance, reference_distance),
            f5: aes_damping_value(self.k5, self.k5s, distance, reference_distance),
            f7: aes_damping_value(self.k7, self.k7s, distance, reference_distance),
            f9: aes_damping_value(self.k9, self.k9s, distance, reference_distance),
        }
    }
}

impl TermWeights {
    /// Binary-parity energy default: all SI Eq. 116 terms active.
    pub fn production_defaults() -> Self {
        Self::all_multipole_terms()
    }

    /// Binary-parity Fock default recovered from the released five-matrix
    /// multipole cache: all SI Eq. 116 channels are active.
    pub fn production_fock_defaults() -> Self {
        Self::all_multipole_terms()
    }

    /// Self-consistent AES scope in the current g-xTB release.
    pub fn scf_active_defaults() -> Self {
        Self::production_fock_defaults()
    }

    /// Enable all five SI Eq. 116 paper terms. This is also the current
    /// binary-parity energy default.
    pub fn all_multipole_terms() -> Self {
        Self {
            charge_dipole: 1.0,
            dipole_dipole: 1.0,
            charge_quadrupole: 1.0,
            dipole_quadrupole: 1.0,
            quadrupole_quadrupole: 1.0,
        }
    }
}

impl EnergyTerms {
    pub fn total(self) -> Real {
        self.charge_dipole
            + self.dipole_dipole
            + self.charge_quadrupole
            + self.dipole_quadrupole
            + self.quadrupole_quadrupole
    }

    fn weighted(self, weights: TermWeights) -> Self {
        Self {
            charge_dipole: self.charge_dipole * weights.charge_dipole,
            dipole_dipole: self.dipole_dipole * weights.dipole_dipole,
            charge_quadrupole: self.charge_quadrupole * weights.charge_quadrupole,
            dipole_quadrupole: self.dipole_quadrupole * weights.dipole_quadrupole,
            quadrupole_quadrupole: self.quadrupole_quadrupole * weights.quadrupole_quadrupole,
        }
    }
}

impl Electrostatics {
    /// Build the finite-system AES model from the closed-binary tables.
    ///
    /// The x64 `add_coulomb` constructor fills `R0_AB` from
    /// `get_vdw_rad_pair_num(Z_A,Z_B)` multiplied by arithmetic averaging
    /// (`new_average(id=0)`) of `pa_rvdw_scale`. It also materializes the
    /// atom-ordered `pa_aes_dip_scale` descriptor. The fully decoded `R0_AB`
    /// path consumes the reference-distance matrix directly, while the recovered
    /// cycle-1 Fock source also applies a side-wise dipole-response scale for
    /// the dipole-potential channel.
    pub fn from_gxtb_tables(structure: &Structure) -> Result<Self> {
        let translations = Array2::zeros((1, 3));
        let coordination_numbers = crate::xtb::gxtb::model::gxtb_internal_coordination_numbers(
            structure,
            translations.view(),
        )?;
        Self::from_gxtb_tables_with_coordination_numbers(
            structure,
            coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB AES internal coordination numbers are not contiguous".to_string(),
                )
            })?,
        )
    }

    /// Build AES from the owning pre-SCF internal coordination-number channel.
    pub fn from_gxtb_tables_with_coordination_numbers(
        structure: &Structure,
        coordination_numbers: &[Real],
    ) -> Result<Self> {
        Self::from_reference_distances_with_dipole_response_scales(
            gxtb_aes_reference_distances_from_tables(structure)?,
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::production_defaults(),
            gxtb_aes_dipole_response_scales_from_tables_and_coordination_numbers(
                structure,
                coordination_numbers,
            )?,
        )
    }

    pub fn from_reference_distances(
        reference_distances: Array2<Real>,
        damping: DampingParameters,
        weights: TermWeights,
    ) -> Result<Self> {
        let nat = reference_distances.nrows();
        Self::from_reference_distances_with_dipole_response_scales(
            reference_distances,
            damping,
            weights,
            vec![1.0; nat],
        )
    }

    pub fn from_reference_distances_with_dipole_response_scales(
        reference_distances: Array2<Real>,
        damping: DampingParameters,
        weights: TermWeights,
        dipole_response_scale: Vec<Real>,
    ) -> Result<Self> {
        if reference_distances.nrows() != reference_distances.ncols() {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES reference-distance matrix must be square, got {}x{}",
                reference_distances.nrows(),
                reference_distances.ncols()
            )));
        }
        if !reference_distances.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB AES reference-distance matrix contains non-finite values".to_string(),
            ));
        }
        validate_damping_parameters(damping)?;
        validate_term_weights(weights)?;
        validate_dipole_response_scales(reference_distances.nrows(), &dipole_response_scale)?;
        Ok(Self {
            reference_distances,
            damping,
            energy_weights: weights,
            fock_weights: TermWeights::production_fock_defaults(),
            dipole_response_scale,
            periodic_convention: GxtbAesPeriodicConvention::Variational,
            periodic_matrices: RefCell::new(None),
            higher_rank_cutoff: [80.0, 10.0],
            higher_rank_cache: RefCell::new(None),
        })
    }

    pub fn term_weights(&self) -> TermWeights {
        self.energy_weights
    }

    pub fn fock_term_weights(&self) -> TermWeights {
        self.fock_weights
    }

    pub fn damping_parameters(&self) -> DampingParameters {
        self.damping
    }

    pub fn reference_distances(&self) -> &Array2<Real> {
        &self.reference_distances
    }

    pub fn dipole_response_scales(&self) -> &[Real] {
        &self.dipole_response_scale
    }

    /// Preserve the periodic AES operator and derivative behavior captured in
    /// the released x86-64
    /// `crates/tb/tests/fixtures/gxtb/pbc_o12/nacl_rocksalt/aes_derivative_boundary.json`
    /// boundary.
    ///
    /// The released Ewald split uses unit reciprocal/self asymptotes and its
    /// Cartesian worker omits two terms needed to differentiate SI Eq. 116/117.
    /// Production constructors intentionally retain the paper-variational
    /// convention. This replay also retains the released zero DQ/QQ channels;
    /// it exists only for explicit binary parity.
    pub fn with_unscaled_dipole_no_trace_periodic_derivatives(mut self) -> Self {
        self.periodic_convention = GxtbAesPeriodicConvention::UnscaledFirstDipoleNoTrace;
        self.periodic_matrices.get_mut().take();
        self
    }

    fn periodic_ewald_asymptotes(&self) -> (Real, Real) {
        match self.periodic_convention {
            GxtbAesPeriodicConvention::Variational => (self.damping.k3, self.damping.k5),
            GxtbAesPeriodicConvention::UnscaledFirstDipoleNoTrace => (1.0, 1.0),
        }
    }

    fn periodic_derivative_convention(&self) -> GxtbPeriodicMultipoleDerivativeConvention {
        match self.periodic_convention {
            GxtbAesPeriodicConvention::Variational => {
                GxtbPeriodicMultipoleDerivativeConvention::Variational
            }
            GxtbAesPeriodicConvention::UnscaledFirstDipoleNoTrace => {
                GxtbPeriodicMultipoleDerivativeConvention::UnscaledFirstDipoleNoTrace
            }
        }
    }

    fn periodic_structure_signature(structure: &Structure) -> u64 {
        let mut hasher = DefaultHasher::new();
        structure.natoms.hash(&mut hasher);
        for position in &structure.positions {
            position.x.to_bits().hash(&mut hasher);
            position.y.to_bits().hash(&mut hasher);
            position.z.to_bits().hash(&mut hasher);
        }
        if let Some(lattice) = structure.lattice.as_ref() {
            for row in 0..3 {
                for col in 0..3 {
                    lattice.vectors[(row, col)].to_bits().hash(&mut hasher);
                }
            }
        }
        hasher.finish()
    }

    /// Test oracle that packs the CPU periodic Ewald operator in target/source order.
    /// Each pair stores SD[3], DD[9], SQ[6], DQ[18], QQ[36], with Fortran quadrupole order.
    /// Production resident preparation builds the same operator directly on the GPU.
    #[cfg(all(test, feature = "webgpu", not(target_arch = "wasm32")))]
    pub(crate) fn resident_periodic_kernel_f32(&self, structure: &Structure) -> Result<Vec<f32>> {
        if structure.periodic != PeriodicBoundary::Bulk {
            return Err(Error::InvalidInput(
                "resident periodic AES requires bulk PBC".into(),
            ));
        }
        let nat = structure.natoms;
        let extent = nat
            .checked_mul(nat)
            .and_then(|n| n.checked_mul(72))
            .ok_or_else(|| Error::InvalidInput("periodic AES matrix extent overflow".into()))?;
        let mut packed = self.with_periodic_matrices(structure, |matrices| {
            let mut packed = vec![0.0_f32; extent];
            for target in 0..nat {
                for source in 0..nat {
                    let pair = &mut packed[(target * nat + source) * 72..][..72];
                    for axis in 0..3 {
                        pair[axis] = (self.fock_weights.charge_dipole
                            * matrices.amat_sd[[axis, target, source]])
                            as f32;
                        for source_axis in 0..3 {
                            pair[3 + axis * 3 + source_axis] = (self.fock_weights.dipole_dipole
                                * matrices.amat_dd[[axis, target, source_axis, source]])
                                as f32;
                        }
                    }
                    for component in 0..6 {
                        pair[12 + component] = (self.fock_weights.charge_quadrupole
                            * matrices.amat_sq[[component, target, source]])
                            as f32;
                    }
                }
            }
            packed
        })?;
        self.pack_higher_rank_kernel(structure, &mut packed)?;
        if packed.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidInput(
                "periodic Ewald operator exceeds finite f32 range".into(),
            ));
        }
        Ok(packed)
    }

    fn with_periodic_matrices<T>(
        &self,
        structure: &Structure,
        consume: impl FnOnce(&PeriodicMultipoleMatrices) -> T,
    ) -> Result<T> {
        let structure_signature = Self::periodic_structure_signature(structure);
        let rebuild = self
            .periodic_matrices
            .borrow()
            .as_ref()
            .map(|cache| cache.structure_signature != structure_signature)
            .unwrap_or(true);
        if rebuild {
            // g-xTB SI Eq. 117: f3 and f5 approach k3 and k5, respectively.
            // The reciprocal, Ewald-self, and surface pieces represent that
            // long-range asymptote and therefore carry the same constants as
            // the complementary direct-space kernels.
            let (ewald_asymptote_sd, ewald_asymptote_d2) = self.periodic_ewald_asymptotes();
            let matrices = build_periodic_multipole_matrices_with_damping(
                structure,
                &self.reference_distances,
                &self.dipole_response_scale,
                ewald_asymptote_sd,
                ewald_asymptote_d2,
                self.periodic_derivative_convention(),
                |distance, reference_distance| {
                    let values = self.damping.damping_values(distance, reference_distance);
                    (values.f3, values.f5)
                },
            )?;
            *self.periodic_matrices.borrow_mut() = Some(GxtbAesPeriodicMatrixCache {
                structure_signature,
                matrices,
            });
        }
        let cache = self.periodic_matrices.borrow();
        Ok(consume(
            &cache
                .as_ref()
                .expect("periodic AES matrix cache must exist")
                .matrices,
        ))
    }

    pub fn with_term_weights(mut self, weights: TermWeights) -> Result<Self> {
        validate_term_weights(weights)?;
        self.energy_weights = weights;
        Ok(self)
    }

    pub fn with_fock_term_weights(mut self, weights: TermWeights) -> Result<Self> {
        validate_term_weights(weights)?;
        self.fock_weights = weights;
        Ok(self)
    }

    pub fn with_dipole_response_scales(mut self, scales: Vec<Real>) -> Result<Self> {
        validate_dipole_response_scales(self.reference_distances.nrows(), &scales)?;
        self.dipole_response_scale = scales;
        self.periodic_matrices.get_mut().take();
        Ok(self)
    }

    /// Raw SI Eq. 116 terms before production multipliers are applied.
    pub fn variational_energy_terms(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<EnergyTerms> {
        validate_finite_structure(structure)?;
        let nat = self.validated_natoms(structure, charges, dipoles, quadrupoles)?;
        let mut terms = EnergyTerms::default();
        if nat == 0 {
            return Ok(terms);
        }
        if structure.periodic != PeriodicBoundary::None {
            return self.periodic_ewald_energy_terms(structure, charges, dipoles, quadrupoles, nat);
        }

        let translations =
            aes_lattice_translations(structure, GXTB_AES_PERIODIC_TRANSLATION_CUTOFF)?;
        let (reference_distances, damping, response) =
            (&self.reference_distances, self.damping, &self.dipole_response_scale);
        let partials = map_aes_pair_chunks(nat, translations.nrows(), |atoms| {
            let mut terms = EnergyTerms::default();
            for iat in atoms {
                for jat in iat..nat {
                    for itrans in 0..translations.nrows() {
                        if iat == jat && is_zero_translation(translations.view(), itrans) {
                            continue;
                        }
                        let pair = aes_pair_geometry(
                            reference_distances,
                            damping,
                            structure,
                            iat,
                            jat,
                            [
                                translations[[itrans, 0]],
                                translations[[itrans, 1]],
                                translations[[itrans, 2]],
                            ],
                        )?;
                        let pair_terms = aes_pair_energy_terms(
                            pair,
                            charges[iat],
                            charges[jat],
                            dipole_at(dipoles, iat),
                            dipole_at(dipoles, jat),
                            quadrupole_at(quadrupoles, iat),
                            quadrupole_at(quadrupoles, jat),
                            response[iat],
                            response[jat],
                        );
                        let weight = if iat == jat { 0.5 } else { 1.0 };
                        terms.charge_dipole += weight * pair_terms.charge_dipole;
                        terms.dipole_dipole += weight * pair_terms.dipole_dipole;
                        terms.charge_quadrupole += weight * pair_terms.charge_quadrupole;
                        terms.dipole_quadrupole += weight * pair_terms.dipole_quadrupole;
                        terms.quadrupole_quadrupole += weight * pair_terms.quadrupole_quadrupole;
                    }
                }
            }
            Ok(terms)
        })?;
        for part in partials {
            terms.charge_dipole += part.charge_dipole;
            terms.dipole_dipole += part.dipole_dipole;
            terms.charge_quadrupole += part.charge_quadrupole;
            terms.dipole_quadrupole += part.dipole_quadrupole;
            terms.quadrupole_quadrupole += part.quadrupole_quadrupole;
        }

        Ok(terms)
    }

    fn periodic_ewald_energy_terms(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        nat: usize,
    ) -> Result<EnergyTerms> {
        let mut terms = self.with_periodic_matrices(structure, |matrices| {
            let mut terms = EnergyTerms::default();
            for source in 0..nat {
                for target in 0..nat {
                    for axis in 0..3 {
                        terms.charge_dipole += dipoles[[axis, target]]
                            * matrices.amat_sd[[axis, target, source]]
                            * charges[source];
                        for source_axis in 0..3 {
                            terms.dipole_dipole += 0.5
                                * dipoles[[axis, target]]
                                * matrices.amat_dd[[axis, target, source_axis, source]]
                                * dipoles[[source_axis, source]];
                        }
                    }
                    for component in 0..6 {
                        terms.charge_quadrupole += quadrupoles[[component, target]]
                            * matrices.amat_sq[[component, target, source]]
                            * charges[source];
                    }
                }
            }
            terms
        })?;
        // Physical SI 116 completion. The explicit released-convention route
        // still has zero DQ/QQ; it is independent historical parity evidence.
        let (dq, qq, _) = self.higher_rank_energy_and_scale(structure, dipoles, quadrupoles)?;
        terms.dipole_quadrupole = dq;
        terms.quadrupole_quadrupole = qq;
        Ok(terms)
    }

    /// Exact derivative of the periodic q-mu and mu-mu energy with respect
    /// to the atom-wise dipole response scales.
    ///
    /// The cached periodic matrices already contain one target scale in the
    /// SD channel and one scale at each DD endpoint.  For nonzero s_A,
    ///
    /// dE_qmu/ds_A = E_qmu,target=A / s_A
    /// dE_mumu/ds_A = mu_A^T (A_dd mu)_A / s_A.
    ///
    /// The second identity includes both endpoints of the symmetric
    /// half-weighted DD energy, including reciprocal and self terms. At
    /// `s_A = 0`, division is avoided by extracting the exact linear and
    /// quadratic coefficients of the same SI Eq. 116 matrix energy at
    /// `s_A = {-1, 0, 1}`. This is algebraic differentiation, not a fitted or
    /// finite-difference correction.
    fn periodic_dipole_response_scale_energy_adjoint_from_matrices(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        nat: usize,
    ) -> Result<Array1<Real>> {
        let mut adjoint = self.with_periodic_matrices(structure, |matrices| {
            let mut adjoint = Array1::<Real>::zeros(nat);
            for atom in 0..nat {
                let scale = self.dipole_response_scale[atom];
                if scale.abs() <= 1.0e-14 {
                    continue;
                }

                if self.energy_weights.charge_dipole != 0.0 {
                    let mut target_energy = 0.0;
                    for source in 0..nat {
                        for axis in 0..3 {
                            target_energy += dipoles[[axis, atom]]
                                * matrices.amat_sd[[axis, atom, source]]
                                * charges[source];
                        }
                    }
                    adjoint[atom] += self.energy_weights.charge_dipole * target_energy / scale;
                }

                if self.energy_weights.dipole_dipole != 0.0 {
                    let mut local_contraction = 0.0;
                    for source in 0..nat {
                        for target_axis in 0..3 {
                            for source_axis in 0..3 {
                                local_contraction += dipoles[[target_axis, atom]]
                                    * matrices.amat_dd[[target_axis, atom, source_axis, source]]
                                    * dipoles[[source_axis, source]];
                            }
                        }
                    }
                    adjoint[atom] += self.energy_weights.dipole_dipole * local_contraction / scale;
                }
            }
            adjoint
        })?;

        let zero_quadrupoles = Array2::<Real>::zeros((6, nat));
        for atom in 0..nat {
            let scale = self.dipole_response_scale[atom];
            if scale.abs() > 1.0e-14 {
                continue;
            }

            let scale_sensitive_energy = |candidate_scale: Real| -> Result<Real> {
                let mut scales = self.dipole_response_scale.clone();
                scales[atom] = candidate_scale;
                let terms = self
                    .clone()
                    .with_dipole_response_scales(scales)?
                    .energy_terms(structure, charges, dipoles, &zero_quadrupoles)?;
                Ok(terms.charge_dipole + terms.dipole_dipole)
            };
            let energy_minus = scale_sensitive_energy(-1.0)?;
            let energy_zero = scale_sensitive_energy(0.0)?;
            let energy_plus = scale_sensitive_energy(1.0)?;
            let linear = 0.5 * (energy_plus - energy_minus);
            let quadratic = energy_plus + energy_minus - 2.0 * energy_zero;
            adjoint[atom] = linear + quadratic * scale;
        }

        Ok(adjoint)
    }

    /// Production-weighted SI Eq. 116 terms.
    pub fn energy_terms(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<EnergyTerms> {
        Ok(self
            .variational_energy_terms(structure, charges, dipoles, quadrupoles)?
            .weighted(self.energy_weights))
    }

    pub fn energy(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<Real> {
        let terms = self.energy_terms(structure, charges, dipoles, quadrupoles)?;
        #[cfg(feature = "runtime-diagnostics")]
        if diagnostic_env_var_os!("TB_DEBUG_AES").is_some() {
            let mu_norm: Real = dipoles.iter().map(|v| v * v).sum::<Real>().sqrt();
            let theta_norm: Real = quadrupoles.iter().map(|v| v * v).sum::<Real>().sqrt();
            let q_norm: Real = charges.iter().map(|v| v * v).sum::<Real>().sqrt();
            eprintln!(
                "DBG_GXTB_AES qmu={:.10e} mumu={:.10e} qtheta={:.10e} mutheta={:.10e} thetatheta={:.10e} total={:.10e} |q|={:.6e} |mu|={:.6e} |theta|={:.6e}",
                terms.charge_dipole,
                terms.dipole_dipole,
                terms.charge_quadrupole,
                terms.dipole_quadrupole,
                terms.quadrupole_quadrupole,
                terms.total(),
                q_norm,
                mu_norm,
                theta_norm
            );
        }
        Ok(terms.total())
    }

    /// Exact adjoint of the AES energy with respect to the atom-wise dipole
    /// response scales.
    ///
    /// Only the charge-dipole, dipole-dipole, and dipole-quadrupole groups
    /// depend on these scales. The expressions below differentiate the same
    /// pair terms used by `variational_energy_terms`; no numerical perturbation or
    /// alternate energy route is involved.
    pub fn dipole_response_scale_energy_adjoint(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<Array1<Real>> {
        let nat = self.validated_natoms(structure, charges, dipoles, quadrupoles)?;
        if structure.periodic != PeriodicBoundary::None {
            let mut adjoint = self.periodic_dipole_response_scale_energy_adjoint_from_matrices(
                structure, charges, dipoles, nat,
            )?;
            let high = self.higher_rank_energy_and_scale(structure, dipoles, quadrupoles)?.2;
            adjoint.scaled_add(self.energy_weights.dipole_quadrupole, &high);
            return Ok(adjoint);
        }
        let translations =
            aes_lattice_translations(structure, GXTB_AES_PERIODIC_TRANSLATION_CUTOFF)?;
        let mut adjoint = Array1::<Real>::zeros(nat);
        for iat in 0..nat {
            for jat in iat..nat {
                for itrans in 0..translations.nrows() {
                    if iat == jat && is_zero_translation(translations.view(), itrans) {
                        continue;
                    }
                    let pair = self.pair_geometry_with_translation(
                        structure,
                        iat,
                        jat,
                        [
                            translations[[itrans, 0]],
                            translations[[itrans, 1]],
                            translations[[itrans, 2]],
                        ],
                    )?;
                    let qi = charges[iat];
                    let qj = charges[jat];
                    let mui = dipole_at(dipoles, iat);
                    let muj = dipole_at(dipoles, jat);
                    let theta_i = quadrupole_at(quadrupoles, iat);
                    let theta_j = quadrupole_at(quadrupoles, jat);
                    let si = self.dipole_response_scale[iat];
                    let sj = self.dipole_response_scale[jat];
                    let r = pair.distance;
                    let r3 = r * pair.r2;
                    let r5 = r3 * pair.r2;
                    let r7 = r5 * pair.r2;
                    let r_mui = dot3(pair.vec, mui);
                    let r_muj = dot3(pair.vec, muj);
                    let ti_rr = quadrupole_scalar(theta_i, pair.vec);
                    let tj_rr = quadrupole_scalar(theta_j, pair.vec);
                    let ti_r = quadrupole_vector_contract(theta_i, pair.vec);
                    let tj_r = quadrupole_vector_contract(theta_j, pair.vec);
                    let ti_muj = dot3(ti_r, muj);
                    let tj_mui = dot3(tj_r, mui);
                    let dq_i = 5.0 * ti_rr * r_muj - 2.0 * ti_muj * pair.r2;
                    let dq_j = 5.0 * r_mui * tj_rr - 2.0 * tj_mui * pair.r2;
                    let pair_weight = if iat == jat { 0.5 } else { 1.0 };

                    let d_i = self.energy_weights.charge_dipole * pair.damping.f3 * qj * r_mui / r3
                        + self.energy_weights.dipole_dipole
                            * pair.damping.f5
                            * sj
                            * (pair.r2 * dot3(mui, muj) - 3.0 * r_mui * r_muj)
                            / r5
                        + self.energy_weights.dipole_quadrupole * pair.damping.f7 * dq_j / r7;
                    let d_j = -self.energy_weights.charge_dipole * pair.damping.f3 * qi * r_muj
                        / r3
                        + self.energy_weights.dipole_dipole
                            * pair.damping.f5
                            * si
                            * (pair.r2 * dot3(mui, muj) - 3.0 * r_mui * r_muj)
                            / r5
                        - self.energy_weights.dipole_quadrupole * pair.damping.f7 * dq_i / r7;
                    adjoint[iat] += pair_weight * d_i;
                    adjoint[jat] += pair_weight * d_j;
                }
            }
        }
        Ok(adjoint)
    }

    /// Add the explicit fixed-moment nuclear derivative of SI Eq. 116.
    ///
    /// This is the coordinate derivative of the AES pair kernels and damping
    /// functions at fixed atomic charge, dipole, and quadrupole moments. The
    /// remaining fixed-density derivative pieces, i.e. the AO overlap/dipole/
    /// quadrupole integral derivatives of the CAMMs, enter through the usual
    /// scalar, dipole, and quadrupole potential channels in the Hamiltonian
    /// gradient.
    pub fn gradient_sigma_into(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        self.gradient_sigma_and_response_scale_adjoint_into(
            structure,
            charges,
            dipoles,
            quadrupoles,
            gradient,
            sigma,
        )
        .map(|_| ())
    }

    /// Accumulate the explicit derivative and return the endpoint response
    /// adjoint produced by that same traversal.
    ///
    /// The periodic path mirrors the released x86 worker's exactly-once
    /// ownership: direct-space gradient/sigma, reciprocal gradient/sigma, and
    /// the direct-plus-self response adjoint are emitted together.
    pub(crate) fn gradient_sigma_and_response_scale_adjoint_into(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<Array1<Real>> {
        validate_finite_structure(structure)?;
        if gradient.dim() != (structure.natoms, 3) {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES gradient buffer has shape {:?}, expected ({}, 3)",
                gradient.dim(),
                structure.natoms
            )));
        }
        if sigma.dim() != (3, 3) {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES sigma buffer has shape {:?}, expected (3, 3)",
                sigma.dim()
            )));
        }
        let nat = self.validated_natoms(structure, charges, dipoles, quadrupoles)?;
        if nat == 0 {
            return Ok(Array1::zeros(0));
        }

        if structure.periodic != PeriodicBoundary::None {
            let damping = self.damping;
            let (ewald_asymptote_sd, ewald_asymptote_d2) = self.periodic_ewald_asymptotes();
            let derivative_convention = self.periodic_derivative_convention();
            // The geometry derivative comes from the Ewald direct/reciprocal
            // traversal.  Its historical endpoint output omits reciprocal
            // response-scale derivatives, so use it only for gradient/sigma
            // and evaluate the scale adjoint exactly from the same matrices.
            let exchange_scale_adjoint = periodic_multipole_gradient_sigma_with_pair_damping(
                structure,
                &self.reference_distances,
                &self.dipole_response_scale,
                charges,
                dipoles,
                quadrupoles,
                self.energy_weights.charge_dipole,
                self.energy_weights.dipole_dipole,
                self.energy_weights.charge_quadrupole,
                ewald_asymptote_sd,
                ewald_asymptote_d2,
                derivative_convention,
                move |distance, reference_distance| {
                    let values = damping.damping_values(distance, reference_distance);
                    (
                        values.f3,
                        aes_damping_distance_derivative(
                            damping.k3,
                            damping.k3s,
                            distance,
                            reference_distance,
                        ),
                        values.f5,
                        aes_damping_distance_derivative(
                            damping.k5,
                            damping.k5s,
                            distance,
                            reference_distance,
                        ),
                    )
                },
                gradient,
                sigma,
            )?;
            let mut higher = RankDerivatives::zeros(nat);
            self.higher_rank_derivatives(structure, dipoles, quadrupoles, &mut higher)?;
            for (rank, weight) in [(3, self.energy_weights.dipole_quadrupole),
                                   (4, self.energy_weights.quadrupole_quadrupole)] {
                gradient.scaled_add(weight, &higher.gradient[rank]);
                sigma.scaled_add(weight, &higher.sigma[rank]);
            }
            return match self.periodic_convention {
                GxtbAesPeriodicConvention::Variational => self
                    .dipole_response_scale_energy_adjoint(structure, charges, dipoles, quadrupoles),
                GxtbAesPeriodicConvention::UnscaledFirstDipoleNoTrace => {
                    Ok(Array1::from_vec(exchange_scale_adjoint))
                }
            };
        }

        let translations =
            aes_lattice_translations(structure, GXTB_AES_PERIODIC_TRANSLATION_CUTOFF)?;
        for iat in 0..nat {
            for jat in iat..nat {
                for itrans in 0..translations.nrows() {
                    if iat == jat && is_zero_translation(translations.view(), itrans) {
                        continue;
                    }
                    let pair = self.pair_geometry_with_translation(
                        structure,
                        iat,
                        jat,
                        [
                            translations[[itrans, 0]],
                            translations[[itrans, 1]],
                            translations[[itrans, 2]],
                        ],
                    )?;
                    let weights = if iat == jat {
                        scale_aes_weights(self.energy_weights, 0.5)
                    } else {
                        self.energy_weights
                    };
                    let vector_gradient = aes_pair_vector_gradient(
                        pair,
                        charges[iat],
                        charges[jat],
                        dipole_at(dipoles, iat),
                        dipole_at(dipoles, jat),
                        quadrupole_at(quadrupoles, iat),
                        quadrupole_at(quadrupoles, jat),
                        self.dipole_response_scale[iat],
                        self.dipole_response_scale[jat],
                        weights,
                        self.damping,
                    );

                    for row in 0..3 {
                        for col in 0..3 {
                            sigma[[row, col]] += vector_gradient[row] * pair.vec[col];
                        }
                    }

                    // R_ij = R_j + T - R_i.  For a same-atom periodic image the
                    // two coordinate derivatives cancel exactly, so only the
                    // strain derivative above survives.
                    if iat != jat {
                        for axis in 0..3 {
                            gradient[[iat, axis]] -= vector_gradient[axis];
                            gradient[[jat, axis]] += vector_gradient[axis];
                        }
                    }
                }
            }
        }
        self.dipole_response_scale_energy_adjoint(structure, charges, dipoles, quadrupoles)
    }

    /// Evaluate the finite explicit derivative of all five AES rank owners,
    /// together with their dipole-response-scale adjoints, in one traversal.
    ///
    /// The gradient assembly needs the five ranks as separate destinations.
    /// Selecting one rank with a unit term weight and re-running the whole
    /// `O(N^2)` pair traversal five times recomputes the identical geometry,
    /// error-function damping and moment contractions every pass; the rank
    /// weights only gate the final multiply.  This entry point keeps the exact
    /// per-rank kernels and accumulation order of the weight-selected route
    /// and evaluates the shared work once.
    ///
    /// Finite structures only: the periodic route runs an Ewald traversal with
    /// its own ownership split and is not restructured here.
    pub fn finite_rank_gradient_sigma_and_scale_adjoints(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<RankDerivatives> {
        validate_finite_structure(structure)?;
        if structure.periodic != PeriodicBoundary::None {
            return Err(Error::InvalidInput(
                "g-xTB AES fused rank derivative traversal is finite-only".to_string(),
            ));
        }
        let nat = self.validated_natoms(structure, charges, dipoles, quadrupoles)?;
        let mut ranks = RankDerivatives::zeros(nat);
        if nat == 0 {
            return Ok(ranks);
        }

        // Fixed chunks of the column atom `jat` (which has `jat` pairs), claimed
        // dynamically and summed in chunk order: the result has the same bits
        // for every TB_THREADS. A chunk ending at `end` touches atoms below it.
        let column_work: Vec<usize> = (0..nat).collect();
        let chunks = crate::parallel::balanced_ranges(&column_work, AES_GRADIENT_CHUNKS);
        let workers = crate::parallel::thread_count(
            chunks.len(),
            nat * (nat - 1) / 2,
            AES_GRADIENT_PAIRS_PER_WORKER,
        );
        let reference_distances = &self.reference_distances;
        let damping = self.damping;
        let scale = self.dipole_response_scale.as_slice();
        let partials = crate::parallel::map_dynamic(chunks, workers, |_, range| {
            let mut gradient: [Vec<[Real; 3]>; 5] =
                std::array::from_fn(|_| vec![[0.0; 3]; range.end]);
            let mut sigma = [[[0.0 as Real; 3]; 3]; 5];
            let mut scale_adjoint: [Vec<Real>; 5] = std::array::from_fn(|_| vec![0.0; range.end]);
            for jat in range {
                let qj = charges[jat];
                let muj = dipole_at(dipoles, jat);
                let theta_j = quadrupole_at(quadrupoles, jat);
                let sj = scale[jat];
                for iat in 0..jat {
                    let pair =
                        aes_pair_geometry(reference_distances, damping, structure, iat, jat, [0.0; 3])?;
                    let qi = charges[iat];
                    let mui = dipole_at(dipoles, iat);
                    let theta_i = quadrupole_at(quadrupoles, iat);
                    let si = scale[iat];

                    let rank_energies = aes_pair_rank_dual_energies(
                        pair, qi, qj, mui, muj, theta_i, theta_j, si, sj, damping,
                    );
                    for (rank, energy) in rank_energies.iter().enumerate() {
                        let vector_gradient = energy.derivative;
                        for row in 0..3 {
                            for col in 0..3 {
                                sigma[rank][row][col] += vector_gradient[row] * pair.vec[col];
                            }
                        }
                        for axis in 0..3 {
                            gradient[rank][iat][axis] -= vector_gradient[axis];
                            gradient[rank][jat][axis] += vector_gradient[axis];
                        }
                    }

                    // Response-scale adjoint of the same pair, split by rank.  Only
                    // the three dipole-carrying ranks can respond; the charge- and
                    // quadrupole-quadrupole ranks carry no scale factor at all.
                    let r = pair.distance;
                    let r3 = r * pair.r2;
                    let r5 = r3 * pair.r2;
                    let r7 = r5 * pair.r2;
                    let r_mui = dot3(pair.vec, mui);
                    let r_muj = dot3(pair.vec, muj);
                    let ti_rr = quadrupole_scalar(theta_i, pair.vec);
                    let tj_rr = quadrupole_scalar(theta_j, pair.vec);
                    let ti_r = quadrupole_vector_contract(theta_i, pair.vec);
                    let tj_r = quadrupole_vector_contract(theta_j, pair.vec);
                    let ti_muj = dot3(ti_r, muj);
                    let tj_mui = dot3(tj_r, mui);
                    let dq_i = 5.0 * ti_rr * r_muj - 2.0 * ti_muj * pair.r2;
                    let dq_j = 5.0 * r_mui * tj_rr - 2.0 * tj_mui * pair.r2;
                    let dipole_dipole_shape = pair.r2 * dot3(mui, muj) - 3.0 * r_mui * r_muj;

                    scale_adjoint[0][iat] += pair.damping.f3 * qj * r_mui / r3;
                    scale_adjoint[0][jat] += -pair.damping.f3 * qi * r_muj / r3;
                    scale_adjoint[1][iat] += pair.damping.f5 * sj * dipole_dipole_shape / r5;
                    scale_adjoint[1][jat] += pair.damping.f5 * si * dipole_dipole_shape / r5;
                    scale_adjoint[3][iat] += pair.damping.f7 * dq_j / r7;
                    scale_adjoint[3][jat] += -(pair.damping.f7 * dq_i / r7);
                }
            }
            Ok::<_, Error>((gradient, sigma, scale_adjoint))
        });
        for partial in partials {
            let (gradient, sigma, scale_adjoint) = partial?;
            for rank in 0..5 {
                for (atom, row) in gradient[rank].iter().enumerate() {
                    for axis in 0..3 {
                        ranks.gradient[rank][[atom, axis]] += row[axis];
                    }
                }
                for row in 0..3 {
                    for col in 0..3 {
                        ranks.sigma[rank][[row, col]] += sigma[rank][row][col];
                    }
                }
                for (atom, value) in scale_adjoint[rank].iter().enumerate() {
                    ranks.scale_adjoint[rank][atom] += value;
                }
            }
        }

        Ok(ranks)
    }

    /// Evaluate three Ewald ranks and two absolutely convergent DQ/QQ ranks.
    /// The explicitly selected historical convention keeps its zero high ranks.
    pub fn periodic_rank_gradient_sigma_and_scale_adjoints(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<RankDerivatives> {
        validate_finite_structure(structure)?;
        if structure.periodic == PeriodicBoundary::None {
            return Err(Error::InvalidInput(
                "g-xTB AES fused periodic rank traversal requires a periodic structure".to_string(),
            ));
        }
        let nat = self.validated_natoms(structure, charges, dipoles, quadrupoles)?;
        let mut ranks = RankDerivatives::zeros(nat);
        if nat == 0 {
            return Ok(ranks);
        }
        let damping = self.damping;
        let (ewald_asymptote_sd, ewald_asymptote_d2) = self.periodic_ewald_asymptotes();
        let PeriodicMultipoleRankDerivatives {
            gradient,
            sigma,
            scale_adjoint,
        } = periodic_multipole_rank_derivatives_with_pair_damping(
            structure,
            &self.reference_distances,
            &self.dipole_response_scale,
            charges,
            dipoles,
            quadrupoles,
            ewald_asymptote_sd,
            ewald_asymptote_d2,
            self.periodic_derivative_convention(),
            move |distance, reference_distance| {
                let values = damping.damping_values(distance, reference_distance);
                (
                    values.f3,
                    aes_damping_distance_derivative(
                        damping.k3,
                        damping.k3s,
                        distance,
                        reference_distance,
                    ),
                    values.f5,
                    aes_damping_distance_derivative(
                        damping.k5,
                        damping.k5s,
                        distance,
                        reference_distance,
                    ),
                )
            },
        )?;
        for (rank, (gradient, sigma)) in gradient.into_iter().zip(sigma).enumerate() {
            ranks.gradient[rank] = gradient;
            ranks.sigma[rank] = sigma;
        }
        match self.periodic_convention {
            GxtbAesPeriodicConvention::Variational => {
                ranks.scale_adjoint =
                    self.periodic_rank_scale_adjoints_from_matrices(structure, charges, dipoles)?;
            }
            GxtbAesPeriodicConvention::UnscaledFirstDipoleNoTrace => {
                for (rank, adjoint) in scale_adjoint.into_iter().enumerate() {
                    ranks.scale_adjoint[rank] = Array1::from_vec(adjoint);
                }
            }
        }
        self.higher_rank_derivatives(structure, dipoles, quadrupoles, &mut ranks)?;
        Ok(ranks)
    }

    fn periodic_rank_scale_adjoints_from_matrices(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
    ) -> Result<[Array1<Real>; 5]> {
        let nat = structure.natoms;
        let mut ranks = self.with_periodic_matrices(structure, |matrices| {
            let mut ranks = std::array::from_fn(|_| Array1::<Real>::zeros(nat));
            for atom in 0..nat {
                let scale = self.dipole_response_scale[atom];
                if scale.abs() <= 1.0e-14 {
                    continue;
                }
                let mut charge_dipole = 0.0;
                for source in 0..nat {
                    for axis in 0..3 {
                        charge_dipole += dipoles[[axis, atom]]
                            * matrices.amat_sd[[axis, atom, source]]
                            * charges[source];
                    }
                }
                ranks[0][atom] = charge_dipole / scale;

                let mut dipole_dipole = 0.0;
                for source in 0..nat {
                    for target_axis in 0..3 {
                        for source_axis in 0..3 {
                            dipole_dipole += dipoles[[target_axis, atom]]
                                * matrices.amat_dd[[target_axis, atom, source_axis, source]]
                                * dipoles[[source_axis, source]];
                        }
                    }
                }
                ranks[1][atom] = dipole_dipole / scale;
            }
            ranks
        })?;

        let zero_quadrupoles = Array2::<Real>::zeros((6, nat));
        for atom in 0..nat {
            if self.dipole_response_scale[atom].abs() > 1.0e-14 {
                continue;
            }
            let scale_sensitive_terms = |candidate_scale: Real| -> Result<EnergyTerms> {
                let mut scales = self.dipole_response_scale.clone();
                scales[atom] = candidate_scale;
                self.clone()
                    .with_dipole_response_scales(scales)?
                    .variational_energy_terms(structure, charges, dipoles, &zero_quadrupoles)
            };
            let minus = scale_sensitive_terms(-1.0)?;
            let zero = scale_sensitive_terms(0.0)?;
            let plus = scale_sensitive_terms(1.0)?;
            let charge_dipole_linear = 0.5 * (plus.charge_dipole - minus.charge_dipole);
            let charge_dipole_quadratic =
                plus.charge_dipole + minus.charge_dipole - 2.0 * zero.charge_dipole;
            ranks[0][atom] =
                charge_dipole_linear + charge_dipole_quadratic * self.dipole_response_scale[atom];
            let dipole_dipole_linear = 0.5 * (plus.dipole_dipole - minus.dipole_dipole);
            let dipole_dipole_quadratic =
                plus.dipole_dipole + minus.dipole_dipole - 2.0 * zero.dipole_dipole;
            ranks[1][atom] =
                dipole_dipole_linear + dipole_dipole_quadratic * self.dipole_response_scale[atom];
        }
        Ok(ranks)
    }

    /// Split each bilinear Eq. 116 interaction equally between its two sites.
    pub(crate) fn accumulate_energy_by_atom(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        potential: &mut ScfPotentialScratch,
        energies: &mut Array1<Real>,
    ) -> Result<()> {
        self.accumulate_potential_into_with_source(
            structure,
            charges,
            dipoles,
            quadrupoles,
            potential,
            0,
            false,
            self.energy_weights,
        )?;
        for (atom, energy) in energies.iter_mut().enumerate() {
            let mut contraction = charges[atom] * potential.vat[[atom, 0]];
            for axis in 0..3 {
                contraction += dipoles[[axis, atom]] * potential.vdp[[axis, atom, 0]];
            }
            for (component, &mapped) in FORTRAN_TO_INTERNAL_QPAT_INDEX.iter().enumerate() {
                contraction += quadrupoles[[component, atom]] * potential.vqp[[mapped, atom, 0]];
            }
            *energy += 0.5 * contraction;
        }
        Ok(())
    }

    /// Accumulate the atom-centered AES moment derivative of the scalar energy.
    ///
    /// This is the correct path for fixed-density component derivatives and
    /// gradient response: it differentiates the CAMM scalar energy with respect
    /// to atomic charge, dipole, and quadrupole moments.
    pub fn accumulate_potential_into(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        potential: &mut ScfPotentialScratch,
        ispin: usize,
    ) -> Result<()> {
        self.accumulate_potential_into_with_source(
            structure,
            charges,
            dipoles,
            quadrupoles,
            potential,
            ispin,
            false,
            self.fock_weights,
        )
    }

    /// Accumulate the legacy global-origin `xtb_aespot_mp_setvsdq_` candidate.
    ///
    /// This audit-only producer was recovered while distinguishing possible
    /// AES sources. It does not match the released g-xTB Fock source; production
    /// uses [`Self::accumulate_potential_into`] and the generic directed
    /// multipole lowering. Retain it only as a rejected-candidate regression.
    pub fn accumulate_setvsdq_potential_into(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        potential: &mut ScfPotentialScratch,
        ispin: usize,
    ) -> Result<()> {
        self.accumulate_potential_into_with_source(
            structure,
            charges,
            dipoles,
            quadrupoles,
            potential,
            ispin,
            true,
            self.fock_weights,
        )
    }

    fn accumulate_potential_into_with_source(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        potential: &mut ScfPotentialScratch,
        ispin: usize,
        setvsdq_source: bool,
        weights: TermWeights,
    ) -> Result<()> {
        validate_finite_structure(structure)?;
        if ispin >= potential.nspin {
            return Ok(());
        }
        let nat = self
            .validated_natoms(structure, charges, dipoles, quadrupoles)?
            .min(potential.nat);
        if structure.periodic != PeriodicBoundary::None && !setvsdq_source {
            return self.accumulate_periodic_ewald_potential_into(
                structure,
                charges,
                dipoles,
                quadrupoles,
                potential,
                ispin,
                nat,
                weights,
            );
        }
        let total = self.molecular_pair_potential(
            structure,
            charges,
            dipoles,
            quadrupoles,
            nat,
            setvsdq_source,
            weights,
        )?;
        add_channel(&total, potential, ispin);
        Ok(())
    }

    /// Molecular AES potential and its moments, formed once per density so
    /// that the energy and the next Fock build share one pair pass.
    ///
    /// Every SI Eq. 116 term is bilinear in the moments and the Fock
    /// potential is its moment gradient, so with equal Fock and energy
    /// weights Euler's theorem gives `E = 1/2 M.V`. Returns `None` for
    /// periodic cells or differing weights; callers then use [`Self::energy`].
    pub(crate) fn moment_potential(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<Option<MomentPotential>> {
        validate_finite_structure(structure)?;
        if structure.periodic != PeriodicBoundary::None || self.fock_weights != self.energy_weights {
            return Ok(None);
        }
        let nat = self.validated_natoms(structure, charges, dipoles, quadrupoles)?;
        let potential = self.molecular_pair_potential(
            structure,
            charges,
            dipoles,
            quadrupoles,
            nat,
            false,
            self.fock_weights,
        )?;
        Ok(Some(MomentPotential {
            charges: charges.to_vec(),
            dipoles: dipoles.clone(),
            quadrupoles: quadrupoles.clone(),
            potential,
        }))
    }

    /// Single-channel pair-sum potential over fixed pair chunks, reduced in
    /// chunk order.
    #[allow(clippy::too_many_arguments)]
    fn molecular_pair_potential(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        nat: usize,
        setvsdq_source: bool,
        weights: TermWeights,
    ) -> Result<ScfPotentialScratch> {
        let translations =
            aes_lattice_translations(structure, GXTB_AES_PERIODIC_TRANSLATION_CUTOFF)?;
        let (reference_distances, damping, response) =
            (&self.reference_distances, self.damping, &self.dipole_response_scale);
        let partials = map_aes_pair_chunks(nat, translations.nrows(), |atoms| {
            let first = atoms.start;
            let mut part = single_channel_potential(nat);
            for iat in atoms {
                for jat in iat..nat {
                    for itrans in 0..translations.nrows() {
                        if iat == jat && is_zero_translation(translations.view(), itrans) {
                            continue;
                        }
                        let translation = [
                            translations[[itrans, 0]],
                            translations[[itrans, 1]],
                            translations[[itrans, 2]],
                        ];
                        let pair = aes_pair_geometry(
                            reference_distances,
                            damping,
                            structure,
                            iat,
                            jat,
                            translation,
                        )?;
                        let fock_weights = if iat == jat {
                            scale_aes_weights(weights, 0.5)
                        } else {
                            weights
                        };
                        if setvsdq_source {
                            accumulate_pair_setvsdq_potential(
                                pair,
                                position_at(structure, iat),
                                translated_position_at(structure, jat, translation),
                                charges[iat],
                                charges[jat],
                                dipole_at(dipoles, iat),
                                dipole_at(dipoles, jat),
                                quadrupole_at(quadrupoles, iat),
                                quadrupole_at(quadrupoles, jat),
                                &mut part,
                                fock_weights,
                                0,
                                iat,
                                jat,
                            );
                        } else {
                            accumulate_pair_moment_derivative_potential(
                                pair,
                                charges[iat],
                                charges[jat],
                                dipole_at(dipoles, iat),
                                dipole_at(dipoles, jat),
                                quadrupole_at(quadrupoles, iat),
                                quadrupole_at(quadrupoles, jat),
                                &mut part,
                                fock_weights,
                                response[iat],
                                response[jat],
                                0,
                                iat,
                                jat,
                            );
                        }
                    }
                }
            }
            Ok((first, part))
        })?;
        // A chunk starting at atom `first` only touches atoms `first..nat`.
        let mut total = single_channel_potential(nat);
        for (first, part) in partials {
            for atom in first..nat {
                total.vat[[atom, 0]] += part.vat[[atom, 0]];
                for axis in 0..3 {
                    total.vdp[[axis, atom, 0]] += part.vdp[[axis, atom, 0]];
                }
                for component in 0..6 {
                    total.vqp[[component, atom, 0]] += part.vqp[[component, atom, 0]];
                }
            }
        }
        Ok(total)
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_periodic_ewald_potential_into(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        potential: &mut ScfPotentialScratch,
        ispin: usize,
        nat: usize,
        weights: TermWeights,
    ) -> Result<()> {
        self.with_periodic_matrices(structure, |matrices| {
            for source in 0..nat {
                for target in 0..nat {
                    let mut charge_potential = 0.0;
                    for axis in 0..3 {
                        let sd = matrices.amat_sd[[axis, target, source]];
                        potential.vdp[[axis, target, ispin]] +=
                            weights.charge_dipole * sd * charges[source];
                        charge_potential +=
                            weights.charge_dipole * sd * dipoles[[axis, target]];
                        for source_axis in 0..3 {
                            potential.vdp[[axis, target, ispin]] += weights.dipole_dipole
                                * matrices.amat_dd[[axis, target, source_axis, source]]
                                * dipoles[[source_axis, source]];
                        }
                    }
                    for component in 0..6 {
                        let sq = matrices.amat_sq[[component, target, source]];
                        let mapped = FORTRAN_TO_INTERNAL_QPAT_INDEX[component];
                        potential.vqp[[mapped, target, ispin]] +=
                            weights.charge_quadrupole * sq * charges[source];
                        charge_potential += weights.charge_quadrupole
                            * sq
                            * quadrupoles[[component, target]];
                    }
                    potential.vat[[source, ispin]] += charge_potential;
                }
            }
        })?;
        self.higher_rank_potential(structure, dipoles, quadrupoles, potential, ispin, weights)
    }

    fn validated_natoms(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<usize> {
        if charges.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES needs {} atomic charges, got {}",
                structure.natoms,
                charges.len()
            )));
        }
        if dipoles.dim() != (3, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES dipoles have shape {:?}, expected (3, {})",
                dipoles.dim(),
                structure.natoms
            )));
        }
        if quadrupoles.dim() != (6, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES quadrupoles have shape {:?}, expected (6, {})",
                quadrupoles.dim(),
                structure.natoms
            )));
        }
        if self.reference_distances.dim() != (structure.natoms, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES reference-distance shape {:?} does not match {} atoms",
                self.reference_distances.dim(),
                structure.natoms
            )));
        }
        if self.dipole_response_scale.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES dipole-response scale has length {}, expected {}",
                self.dipole_response_scale.len(),
                structure.natoms
            )));
        }
        Ok(structure.natoms)
    }

    fn pair_geometry_with_translation(
        &self,
        structure: &Structure,
        iat: usize,
        jat: usize,
        translation: [Real; 3],
    ) -> Result<AesPair> {
        aes_pair_geometry(
            &self.reference_distances,
            self.damping,
            structure,
            iat,
            jat,
            translation,
        )
    }
}

/// Molecular AES potential (single channel) of one set of moments.
#[derive(Debug, Clone)]
pub(crate) struct MomentPotential {
    charges: Vec<Real>,
    dipoles: Array2<Real>,
    quadrupoles: Array2<Real>,
    potential: ScfPotentialScratch,
}

impl MomentPotential {
    /// Whether these are exactly the moments the potential was formed from.
    pub(crate) fn matches(
        &self,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> bool {
        self.charges == charges && self.dipoles == *dipoles && self.quadrupoles == *quadrupoles
    }

    /// `E = 1/2 (q.V_q + mu.V_mu + Theta.V_Theta)`, quadrupoles in Fortran order.
    pub(crate) fn energy(&self) -> Real {
        let v = &self.potential;
        let mut energy = 0.0;
        for (atom, &charge) in self.charges.iter().enumerate() {
            energy += charge * v.vat[[atom, 0]];
            for axis in 0..3 {
                energy += self.dipoles[[axis, atom]] * v.vdp[[axis, atom, 0]];
            }
            for (component, &mapped) in FORTRAN_TO_INTERNAL_QPAT_INDEX.iter().enumerate() {
                energy += self.quadrupoles[[component, atom]] * v.vqp[[mapped, atom, 0]];
            }
        }
        0.5 * energy
    }

    pub(crate) fn add_into(&self, potential: &mut ScfPotentialScratch, ispin: usize) {
        add_channel(&self.potential, potential, ispin);
    }
}

fn single_channel_potential(nat: usize) -> ScfPotentialScratch {
    ScfPotentialScratch {
        nspin: 1,
        nat,
        nsh: 0,
        nao: 0,
        vat: Array2::zeros((nat, 1)),
        vsh: Array2::zeros((0, 1)),
        vdp: ndarray::Array3::zeros((3, nat, 1)),
        vqp: ndarray::Array3::zeros((6, nat, 1)),
    }
}

/// Add a single-channel atom potential into channel `ispin`.
fn add_channel(source: &ScfPotentialScratch, potential: &mut ScfPotentialScratch, ispin: usize) {
    if ispin >= potential.nspin {
        return;
    }
    for atom in 0..source.nat.min(potential.nat) {
        potential.vat[[atom, ispin]] += source.vat[[atom, 0]];
        for axis in 0..3 {
            potential.vdp[[axis, atom, ispin]] += source.vdp[[axis, atom, 0]];
        }
        for component in 0..6 {
            potential.vqp[[component, atom, ispin]] += source.vqp[[component, atom, 0]];
        }
    }
}

/// Run `f` over fixed chunks of the AES atom triangle `iat <= jat`.
///
/// Chunk bounds balance pair counts and depend only on `nat`, so callers that
/// reduce the per-chunk results in order get the same bits for every
/// `TB_THREADS`.
fn map_aes_pair_chunks<R, F>(nat: usize, ntranslations: usize, f: F) -> Result<Vec<R>>
where
    R: Send,
    F: Fn(std::ops::Range<usize>) -> Result<R> + Sync,
{
    const CHUNKS: usize = 32;
    let chunks = CHUNKS.min(nat.max(1));
    let total = nat * (nat + 1) / 2;
    let mut starts = Vec::with_capacity(chunks + 1);
    starts.push(0);
    let (mut atom, mut done) = (0, 0);
    for chunk in 1..chunks {
        while atom < nat && done < chunk * total / chunks {
            done += nat - atom;
            atom += 1;
        }
        starts.push(atom);
    }
    starts.push(nat);
    // About 80 ns per pair: 512 pairs per worker outweigh the cohort dispatch.
    let workers = crate::parallel::thread_count(chunks, total * ntranslations, 1 << 9);
    crate::parallel::map_chunks(chunks, workers, |chunk| f(starts[chunk]..starts[chunk + 1]))
        .into_iter()
        .collect()
}

/// Damped geometry of the AES atom pair `(iat, jat + translation)`.
fn aes_pair_geometry(
    reference_distances: &Array2<Real>,
    damping: DampingParameters,
    structure: &Structure,
    iat: usize,
    jat: usize,
    translation: [Real; 3],
) -> Result<AesPair> {
    let ri = structure.positions[iat];
    let rj = structure.positions[jat];
    let vec = [
        rj.x + translation[0] - ri.x,
        rj.y + translation[1] - ri.y,
        rj.z + translation[2] - ri.z,
    ];
    let r2 = dot3(vec, vec);
    if r2 <= 1.0e-24 {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES atom pair ({iat}, {jat}) has zero distance"
        )));
    }
    let distance = r2.sqrt();
    let reference_distance = reference_distances[[iat, jat]];
    let damping = damping.damping_values(distance, reference_distance);
    Ok(AesPair {
        vec,
        distance,
        reference_distance,
        r2,
        damping,
    })
}

/// Materialize the binary-observed `R0_AB` matrix used by SI Eq. 117 damping.
pub fn gxtb_aes_reference_distances_from_tables(structure: &Structure) -> Result<Array2<Real>> {
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES reference distances need {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }
    let mut reference_distances = Array2::zeros((structure.natoms, structure.natoms));
    for iat in 0..structure.natoms {
        let zi = structure.elements[iat].atomic_number() as usize;
        let si = gxtb_aes_rvdw_scale(zi)?;
        for jat in 0..=iat {
            let zj = structure.elements[jat].atomic_number() as usize;
            let sj = gxtb_aes_rvdw_scale(zj)?;
            let pair_radius = vdw_pair_radius(zi, zj, "AES")?;
            let reference_distance = pair_radius * arithmetic_average(si, sj);
            reference_distances[[iat, jat]] = reference_distance;
            reference_distances[[jat, iat]] = reference_distance;
        }
    }
    Ok(reference_distances)
}

/// Materialize the side-wise dipole response from the owning internal-CN channel.
pub fn gxtb_aes_dipole_response_scales_from_tables(structure: &Structure) -> Result<Vec<Real>> {
    let translations = Array2::zeros((1, 3));
    let coordination_numbers = crate::xtb::gxtb::model::gxtb_internal_coordination_numbers(
        structure,
        translations.view(),
    )?;
    gxtb_aes_dipole_response_scales_from_tables_and_coordination_numbers(
        structure,
        coordination_numbers.as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB AES internal coordination numbers are not contiguous".to_string(),
            )
        })?,
    )
}

/// Exact released use-site transform
/// `1 + pa_aes_dip_scale(Z_A) * (sqrt(CN_A + 1e-12) - 1e-6)`.
pub fn gxtb_aes_dipole_response_scales_from_tables_and_coordination_numbers(
    structure: &Structure,
    coordination_numbers: &[Real],
) -> Result<Vec<Real>> {
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES dipole response scales need {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }
    if coordination_numbers.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES internal coordination-number length mismatch: expected {}, got {}",
            structure.natoms,
            coordination_numbers.len()
        )));
    }
    let mut scales = Vec::with_capacity(structure.natoms);
    for (element, &coordination_number) in structure.elements.iter().zip(coordination_numbers) {
        if !coordination_number.is_finite() || coordination_number < 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES internal coordination number must be finite and nonnegative, got {coordination_number}"
            )));
        }
        let atomic_number = element.atomic_number() as usize;
        let table_value = gxtb_aes_dipole_scale_table_value(atomic_number)?;
        scales.push(
            1.0 + table_value
                * ((coordination_number + GXTB_AES_CN_SQRT_EPSILON).sqrt()
                    - GXTB_AES_CN_SQRT_OFFSET),
        );
    }
    Ok(scales)
}

/// Derivative of the recovered atom-wise AES dipole response scale with
/// respect to the owning internal coordination number.
pub fn gxtb_aes_dipole_response_scale_cn_derivatives(
    structure: &Structure,
    coordination_numbers: &[Real],
) -> Result<Vec<Real>> {
    if coordination_numbers.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES dipole-scale CN derivative needs {} CN values, got {}",
            structure.natoms,
            coordination_numbers.len()
        )));
    }
    structure
        .elements
        .iter()
        .zip(coordination_numbers)
        .map(|(element, &cn)| {
            if !cn.is_finite() || cn < 0.0 {
                return Err(Error::InvalidInput(format!(
                    "g-xTB AES dipole-scale CN derivative received invalid CN {cn}"
                )));
            }
            let table = gxtb_aes_dipole_scale_table_value(element.atomic_number() as usize)?;
            Ok(0.5 * table / (cn + GXTB_AES_CN_SQRT_EPSILON).sqrt())
        })
        .collect()
}

pub fn gxtb_aes_dipole_scale_table_value(atomic_number: usize) -> Result<Real> {
    if atomic_number == 0 || atomic_number > gxtb_xtb_param_data::AES_DIPOLE_SCALE.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES dipole response scale missing for Z={atomic_number}"
        )));
    }
    let table_value = gxtb_xtb_param_data::AES_DIPOLE_SCALE[atomic_number - 1];
    if table_value.is_finite() {
        Ok(table_value)
    } else {
        Err(Error::InvalidInput(format!(
            "g-xTB AES dipole scale table value is non-finite for Z={atomic_number}"
        )))
    }
}

/// Fixed column-atom chunks of the finite AES rank gradient sweep.
const AES_GRADIENT_CHUNKS: usize = 128;
/// Atom pairs (about 0.2 us each) per finite AES rank gradient worker.
const AES_GRADIENT_PAIRS_PER_WORKER: usize = 2_000;

/// Explicit derivative of the five AES rank owners from one finite traversal.
///
/// Index order is `charge_dipole, dipole_dipole, charge_quadrupole,
/// dipole_quadrupole, quadrupole_quadrupole`, matching the destination order
/// of the g-xTB derivative assembly.
#[derive(Debug, Clone, PartialEq)]
pub struct RankDerivatives {
    pub gradient: [Array2<Real>; 5],
    pub sigma: [Array2<Real>; 5],
    pub scale_adjoint: [Array1<Real>; 5],
}

impl RankDerivatives {
    fn zeros(natoms: usize) -> Self {
        Self {
            gradient: std::array::from_fn(|_| Array2::<Real>::zeros((natoms, 3))),
            sigma: std::array::from_fn(|_| Array2::<Real>::zeros((3, 3))),
            scale_adjoint: std::array::from_fn(|_| Array1::<Real>::zeros(natoms)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AesPair {
    vec: [Real; 3],
    distance: Real,
    reference_distance: Real,
    r2: Real,
    damping: DampingValues,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Dual3 {
    value: Real,
    derivative: [Real; 3],
}

impl Dual3 {
    fn variable(value: Real, axis: usize) -> Self {
        let mut derivative = [0.0; 3];
        derivative[axis] = 1.0;
        Self { value, derivative }
    }

    fn sqrt(self) -> Self {
        let value = self.value.sqrt();
        let scale = 0.5 / value;
        Self {
            value,
            derivative: [
                self.derivative[0] * scale,
                self.derivative[1] * scale,
                self.derivative[2] * scale,
            ],
        }
    }

    fn erf(self) -> Self {
        let value = libm::erf(self.value);
        let scale = 2.0 / std::f64::consts::PI.sqrt() * libm::exp(-self.value * self.value);
        Self {
            value,
            derivative: [
                self.derivative[0] * scale,
                self.derivative[1] * scale,
                self.derivative[2] * scale,
            ],
        }
    }
}

impl Add for Dual3 {
    type Output = Dual3;

    fn add(self, rhs: Dual3) -> Dual3 {
        Dual3 {
            value: self.value + rhs.value,
            derivative: [
                self.derivative[0] + rhs.derivative[0],
                self.derivative[1] + rhs.derivative[1],
                self.derivative[2] + rhs.derivative[2],
            ],
        }
    }
}

impl Add<Real> for Dual3 {
    type Output = Dual3;

    fn add(self, rhs: Real) -> Dual3 {
        Dual3 {
            value: self.value + rhs,
            derivative: self.derivative,
        }
    }
}

impl Add<Dual3> for Real {
    type Output = Dual3;

    fn add(self, rhs: Dual3) -> Dual3 {
        rhs + self
    }
}

impl Sub for Dual3 {
    type Output = Dual3;

    fn sub(self, rhs: Dual3) -> Dual3 {
        Dual3 {
            value: self.value - rhs.value,
            derivative: [
                self.derivative[0] - rhs.derivative[0],
                self.derivative[1] - rhs.derivative[1],
                self.derivative[2] - rhs.derivative[2],
            ],
        }
    }
}

impl Sub<Real> for Dual3 {
    type Output = Dual3;

    fn sub(self, rhs: Real) -> Dual3 {
        Dual3 {
            value: self.value - rhs,
            derivative: self.derivative,
        }
    }
}

impl Sub<Dual3> for Real {
    type Output = Dual3;

    fn sub(self, rhs: Dual3) -> Dual3 {
        Dual3 {
            value: self - rhs.value,
            derivative: [-rhs.derivative[0], -rhs.derivative[1], -rhs.derivative[2]],
        }
    }
}

impl Mul for Dual3 {
    type Output = Dual3;

    fn mul(self, rhs: Dual3) -> Dual3 {
        Dual3 {
            value: self.value * rhs.value,
            derivative: [
                self.derivative[0] * rhs.value + self.value * rhs.derivative[0],
                self.derivative[1] * rhs.value + self.value * rhs.derivative[1],
                self.derivative[2] * rhs.value + self.value * rhs.derivative[2],
            ],
        }
    }
}

impl Mul<Real> for Dual3 {
    type Output = Dual3;

    fn mul(self, rhs: Real) -> Dual3 {
        Dual3 {
            value: self.value * rhs,
            derivative: [
                self.derivative[0] * rhs,
                self.derivative[1] * rhs,
                self.derivative[2] * rhs,
            ],
        }
    }
}

impl Mul<Dual3> for Real {
    type Output = Dual3;

    fn mul(self, rhs: Dual3) -> Dual3 {
        rhs * self
    }
}

impl Div for Dual3 {
    type Output = Dual3;

    fn div(self, rhs: Dual3) -> Dual3 {
        let inv = 1.0 / rhs.value;
        let inv2 = inv * inv;
        Dual3 {
            value: self.value * inv,
            derivative: [
                (self.derivative[0] * rhs.value - self.value * rhs.derivative[0]) * inv2,
                (self.derivative[1] * rhs.value - self.value * rhs.derivative[1]) * inv2,
                (self.derivative[2] * rhs.value - self.value * rhs.derivative[2]) * inv2,
            ],
        }
    }
}

impl Div<Real> for Dual3 {
    type Output = Dual3;

    fn div(self, rhs: Real) -> Dual3 {
        Dual3 {
            value: self.value / rhs,
            derivative: [
                self.derivative[0] / rhs,
                self.derivative[1] / rhs,
                self.derivative[2] / rhs,
            ],
        }
    }
}

impl Div<Dual3> for Real {
    type Output = Dual3;

    fn div(self, rhs: Dual3) -> Dual3 {
        let inv = 1.0 / rhs.value;
        let value = self * inv;
        let scale = -self * inv * inv;
        Dual3 {
            value,
            derivative: [
                scale * rhs.derivative[0],
                scale * rhs.derivative[1],
                scale * rhs.derivative[2],
            ],
        }
    }
}

impl Neg for Dual3 {
    type Output = Dual3;

    fn neg(self) -> Dual3 {
        Dual3 {
            value: -self.value,
            derivative: [
                -self.derivative[0],
                -self.derivative[1],
                -self.derivative[2],
            ],
        }
    }
}

fn aes_pair_energy_terms(
    pair: AesPair,
    qi: Real,
    qj: Real,
    mui: [Real; 3],
    muj: [Real; 3],
    theta_i: [Real; 6],
    theta_j: [Real; 6],
    dipole_response_i: Real,
    dipole_response_j: Real,
) -> EnergyTerms {
    let [charge_dipole, dipole_dipole, charge_quadrupole, dipole_quadrupole, quadrupole_quadrupole] =
        aes_pair_rank_energy(
            pair.vec,
            pair.r2,
            pair.distance,
            [
                pair.damping.f3,
                pair.damping.f5,
                pair.damping.f7,
                pair.damping.f9,
            ],
            [
                AesMoment {
                    charge: qi,
                    dipole: mui,
                    quadrupole: theta_i,
                    scale: dipole_response_i,
                },
                AesMoment {
                    charge: qj,
                    dipole: muj,
                    quadrupole: theta_j,
                    scale: dipole_response_j,
                },
            ],
        );
    EnergyTerms {
        charge_dipole,
        dipole_dipole,
        charge_quadrupole,
        dipole_quadrupole,
        quadrupole_quadrupole,
    }
}



fn aes_pair_vector_gradient(
    pair: AesPair,
    qi: Real,
    qj: Real,
    mui: [Real; 3],
    muj: [Real; 3],
    theta_i: [Real; 6],
    theta_j: [Real; 6],
    dipole_response_i: Real,
    dipole_response_j: Real,
    weights: TermWeights,
    damping: DampingParameters,
) -> [Real; 3] {
    aes_pair_weighted_dual_energy(
        pair,
        qi,
        qj,
        mui,
        muj,
        theta_i,
        theta_j,
        dipole_response_i,
        dipole_response_j,
        weights,
        damping,
    )
    .derivative
}

fn aes_pair_weighted_dual_energy(
    pair: AesPair,
    qi: Real,
    qj: Real,
    mui: [Real; 3],
    muj: [Real; 3],
    theta_i: [Real; 6],
    theta_j: [Real; 6],
    dipole_response_i: Real,
    dipole_response_j: Real,
    weights: TermWeights,
    damping: DampingParameters,
) -> Dual3 {
    let [charge_dipole, dipole_dipole, charge_quadrupole, dipole_quadrupole, quadrupole_quadrupole] =
        aes_pair_rank_dual_energies(
            pair,
            qi,
            qj,
            mui,
            muj,
            theta_i,
            theta_j,
            dipole_response_i,
            dipole_response_j,
            damping,
        );

    charge_dipole * weights.charge_dipole
        + dipole_dipole * weights.dipole_dipole
        + charge_quadrupole * weights.charge_quadrupole
        + dipole_quadrupole * weights.dipole_quadrupole
        + quadrupole_quadrupole * weights.quadrupole_quadrupole
}

/// Dual-number SI Eq. 116 pair energy, split into its five rank owners.
///
/// The five ranks are returned in the order used by the derivative assembly:
/// `charge_dipole, dipole_dipole, charge_quadrupole, dipole_quadrupole,
/// quadrupole_quadrupole`.  Every shared geometry, damping and moment
/// contraction is evaluated once here, so a caller that needs all five ranks
/// separately does not have to re-run the traversal per rank.
fn aes_pair_rank_dual_energies(
    pair: AesPair,
    qi: Real,
    qj: Real,
    mui: [Real; 3],
    muj: [Real; 3],
    theta_i: [Real; 6],
    theta_j: [Real; 6],
    dipole_response_i: Real,
    dipole_response_j: Real,
    damping: DampingParameters,
) -> [Dual3; 5] {
    let rvec = [
        Dual3::variable(pair.vec[0], 0),
        Dual3::variable(pair.vec[1], 1),
        Dual3::variable(pair.vec[2], 2),
    ];
    let r2 = dot3(rvec, rvec);
    let r = r2.sqrt();

    let f3 = aes_damping_value_dual(
        damping.k3,
        damping.k3s,
        r,
        pair.reference_distance,
        pair.damping.f3,
    );
    let f5 = aes_damping_value_dual(
        damping.k5,
        damping.k5s,
        r,
        pair.reference_distance,
        pair.damping.f5,
    );
    let f7 = aes_damping_value_dual(
        damping.k7,
        damping.k7s,
        r,
        pair.reference_distance,
        pair.damping.f7,
    );
    let f9 = aes_damping_value_dual(
        damping.k9,
        damping.k9s,
        r,
        pair.reference_distance,
        pair.damping.f9,
    );

    let c = |value| Dual3 {
        value,
        ..Dual3::default()
    };
    aes_pair_rank_energy(
        rvec,
        r2,
        r,
        [f3, f5, f7, f9],
        [
            AesMoment {
                charge: c(qi),
                dipole: mui.map(c),
                quadrupole: theta_i.map(c),
                scale: c(dipole_response_i),
            },
            AesMoment {
                charge: c(qj),
                dipole: muj.map(c),
                quadrupole: theta_j.map(c),
                scale: c(dipole_response_j),
            },
        ],
    )
}

fn aes_damping_value_dual(
    k: Real,
    ks: Real,
    distance: Dual3,
    reference_distance: Real,
    value_at_reference_pair: Real,
) -> Dual3 {
    let argument = (distance - reference_distance) * (-ks);
    let value = 0.5 * k * (1.0 - argument.erf());
    // Preserve the scalar value already used by the production energy path.
    // This keeps gradient tests focused on the derivative while preventing any
    // last-bit drift between the real and dual damping evaluations.
    Dual3 {
        value: value_at_reference_pair,
        derivative: value.derivative,
    }
}

fn position_at(structure: &Structure, iat: usize) -> [Real; 3] {
    let r = structure.positions[iat];
    [r.x, r.y, r.z]
}

fn translated_position_at(structure: &Structure, iat: usize, translation: [Real; 3]) -> [Real; 3] {
    let r = structure.positions[iat];
    [
        r.x + translation[0],
        r.y + translation[1],
        r.z + translation[2],
    ]
}

/// Legacy global-origin `xtb_aespot_mp_setvsdq_` audit candidate.
///
/// This formulation uses the GFN2 global-origin rearrangement. Released g-xTB
/// instead uses atom-centered derivatives for all five Eq. 116 channels, so
/// this helper is deliberately excluded from production routing.
#[allow(clippy::too_many_arguments)]
fn accumulate_pair_setvsdq_potential(
    pair: AesPair,
    position_i: [Real; 3],
    position_j: [Real; 3],
    qi: Real,
    qj: Real,
    mui: [Real; 3],
    muj: [Real; 3],
    theta_i: [Real; 6],
    theta_j: [Real; 6],
    potential: &mut ScfPotentialScratch,
    fock_weights: TermWeights,
    ispin: usize,
    iat: usize,
    jat: usize,
) {
    accumulate_setvsdq_source_to_target(
        pair,
        pair.vec,
        position_j,
        qi,
        mui,
        theta_i,
        potential,
        fock_weights,
        ispin,
        jat,
    );

    let reverse_vec = [-pair.vec[0], -pair.vec[1], -pair.vec[2]];
    accumulate_setvsdq_source_to_target(
        pair,
        reverse_vec,
        position_i,
        qj,
        muj,
        theta_j,
        potential,
        fock_weights,
        ispin,
        iat,
    );
}

#[allow(clippy::too_many_arguments)]
fn accumulate_setvsdq_source_to_target(
    pair: AesPair,
    source_to_target: [Real; 3],
    target_position: [Real; 3],
    source_charge: Real,
    source_dipole: [Real; 3],
    source_quadrupole: [Real; 6],
    potential: &mut ScfPotentialScratch,
    fock_weights: TermWeights,
    ispin: usize,
    target_atom: usize,
) {
    let r3 = pair.distance * pair.r2;
    let r5 = r3 * pair.r2;
    let qmu = fock_weights.charge_dipole * pair.damping.f3 / r3;
    let mumu = fock_weights.dipole_dipole * pair.damping.f5 / r5;
    let qtheta = fock_weights.charge_quadrupole * pair.damping.f5 / r5;

    let rc_mu = dot3(target_position, source_dipole);
    let r_mu = dot3(source_to_target, source_dipole);
    let rc_r = dot3(target_position, source_to_target);
    let rc2 = dot3(target_position, target_position);
    let theta_rr = quadrupole_scalar(source_quadrupole, source_to_target);

    potential.vat[[target_atom, ispin]] += mumu * (pair.r2 * rc_mu - 3.0 * rc_r * r_mu)
        - qmu * (source_charge * rc_r + r_mu)
        - qtheta * theta_rr
        + source_charge * qtheta * (0.5 * rc2 * pair.r2 - 1.5 * rc_r * rc_r);

    for axis in 0..3 {
        potential.vdp[[axis, target_atom, ispin]] += mumu
            * (3.0 * source_to_target[axis] * r_mu - source_dipole[axis] * pair.r2)
            + qmu * source_charge * source_to_target[axis]
            + source_charge
                * qtheta
                * (-target_position[axis] * pair.r2 + 3.0 * source_to_target[axis] * rc_r);
    }

    let scalar_shape = quadrupole_scalar_shape(source_to_target);
    let trace_shape = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    for component in 0..6 {
        let mapped = SETVSDQ_SHAPE_TO_PACKED_QPAT_INDEX[component];
        potential.vqp[[mapped, target_atom, ispin]] -= source_charge
            * qtheta
            * (1.5 * scalar_shape[component] - 0.5 * pair.r2 * trace_shape[component]);
    }
}

fn accumulate_pair_moment_derivative_potential(
    pair: AesPair,
    qi: Real,
    qj: Real,
    mui: [Real; 3],
    muj: [Real; 3],
    theta_i: [Real; 6],
    theta_j: [Real; 6],
    potential: &mut ScfPotentialScratch,
    fock_weights: TermWeights,
    dipole_response_i: Real,
    dipole_response_j: Real,
    ispin: usize,
    iat: usize,
    jat: usize,
) {
    let r = pair.distance;
    let r3 = r * pair.r2;
    let r5 = r3 * pair.r2;
    let r7 = r5 * pair.r2;
    let r9 = r7 * pair.r2;
    let sd = fock_weights.charge_dipole * pair.damping.f3 / r3;
    let dd = fock_weights.dipole_dipole * pair.damping.f5 / r5;
    let sq = fock_weights.charge_quadrupole * pair.damping.f5 / r5;
    let dq = fock_weights.dipole_quadrupole * pair.damping.f7 / r7;
    let qq = fock_weights.quadrupole_quadrupole * pair.damping.f9 / (3.0 * r9);
    let r_mui = dot3(pair.vec, mui);
    let r_muj = dot3(pair.vec, muj);

    potential.vat[[iat, ispin]] -= dipole_response_j * sd * r_muj;
    potential.vat[[jat, ispin]] += dipole_response_i * sd * r_mui;
    for axis in 0..3 {
        potential.vdp[[axis, iat, ispin]] += dipole_response_i * sd * qj * pair.vec[axis];
        potential.vdp[[axis, jat, ispin]] -= dipole_response_j * sd * qi * pair.vec[axis];
        let dipole_dipole_scale = dipole_response_i * dipole_response_j;
        potential.vdp[[axis, iat, ispin]] +=
            dipole_dipole_scale * dd * (pair.r2 * muj[axis] - 3.0 * r_muj * pair.vec[axis]);
        potential.vdp[[axis, jat, ispin]] +=
            dipole_dipole_scale * dd * (pair.r2 * mui[axis] - 3.0 * r_mui * pair.vec[axis]);
    }

    let scalar_shape = quadrupole_scalar_shape(pair.vec);
    let ti_rr = quadrupole_scalar(theta_i, pair.vec);
    let tj_rr = quadrupole_scalar(theta_j, pair.vec);
    potential.vat[[iat, ispin]] += sq * tj_rr;
    potential.vat[[jat, ispin]] += sq * ti_rr;
    for component in 0..6 {
        let mapped = FORTRAN_TO_INTERNAL_QPAT_INDEX[component];
        potential.vqp[[mapped, iat, ispin]] += qj * sq * scalar_shape[component];
        potential.vqp[[mapped, jat, ispin]] += qi * sq * scalar_shape[component];
    }

    // SI Eq. 116 dipole-quadrupole and quadrupole-quadrupole derivatives.
    // Binary g-xTB currently keeps these Fock weights at 0.0, but the formulas
    // remain in the production path so enabling the paper terms does not need a
    // separate implementation later.
    let ti_r = quadrupole_vector_contract(theta_i, pair.vec);
    let tj_r = quadrupole_vector_contract(theta_j, pair.vec);

    for axis in 0..3 {
        potential.vdp[[axis, iat, ispin]] +=
            dipole_response_i * dq * (5.0 * tj_rr * pair.vec[axis] - 2.0 * pair.r2 * tj_r[axis]);
        potential.vdp[[axis, jat, ispin]] -=
            dipole_response_j * dq * (5.0 * ti_rr * pair.vec[axis] - 2.0 * pair.r2 * ti_r[axis]);
    }

    let ti_muj_shape = quadrupole_vector_dot_shape(pair.vec, muj);
    let tj_mui_shape = quadrupole_vector_dot_shape(pair.vec, mui);
    let ti_tj_rr_shape_i = quadrupole_vector_dot_shape(pair.vec, tj_r);
    let ti_tj_rr_shape_j = quadrupole_vector_dot_shape(pair.vec, ti_r);
    let trace_shape_i = quadrupole_trace_shape(theta_j);
    let trace_shape_j = quadrupole_trace_shape(theta_i);
    let theta_i_trace = theta_i[0] + theta_i[2] + theta_i[5];
    let theta_j_trace = theta_j[0] + theta_j[2] + theta_j[5];
    let r4 = pair.r2 * pair.r2;
    for component in 0..6 {
        let mapped = FORTRAN_TO_INTERNAL_QPAT_INDEX[component];
        let diagonal = matches!(component, 0 | 2 | 5) as u8 as Real;
        let dq_i_shape = 5.0 * r_muj * scalar_shape[component]
            - 2.0 * pair.r2 * ti_muj_shape[component]
            - diagonal * pair.r2 * r_muj;
        let dq_j_shape = 5.0 * r_mui * scalar_shape[component]
            - 2.0 * pair.r2 * tj_mui_shape[component]
            - diagonal * pair.r2 * r_mui;
        potential.vqp[[mapped, iat, ispin]] -= dipole_response_j * dq * dq_i_shape;
        potential.vqp[[mapped, jat, ispin]] += dipole_response_i * dq * dq_j_shape;

        let qq_i_shape = 35.0 * scalar_shape[component] * tj_rr
            - 20.0 * pair.r2 * ti_tj_rr_shape_i[component]
            + 3.0 * r4 * trace_shape_i[component]
            - diagonal * (5.0 * pair.r2 * tj_rr + r4 * theta_j_trace);
        let qq_j_shape = 35.0 * ti_rr * scalar_shape[component]
            - 20.0 * pair.r2 * ti_tj_rr_shape_j[component]
            + 3.0 * r4 * trace_shape_j[component]
            - diagonal * (5.0 * pair.r2 * ti_rr + r4 * theta_i_trace);
        potential.vqp[[mapped, iat, ispin]] += qq * qq_i_shape;
        potential.vqp[[mapped, jat, ispin]] += qq * qq_j_shape;
    }
}

fn scale_aes_weights(weights: TermWeights, scale: Real) -> TermWeights {
    TermWeights {
        charge_dipole: weights.charge_dipole * scale,
        dipole_dipole: weights.dipole_dipole * scale,
        charge_quadrupole: weights.charge_quadrupole * scale,
        dipole_quadrupole: weights.dipole_quadrupole * scale,
        quadrupole_quadrupole: weights.quadrupole_quadrupole * scale,
    }
}

fn is_zero_translation(translations: ndarray::ArrayView2<'_, Real>, row: usize) -> bool {
    translations[[row, 0]].abs() <= 1.0e-14
        && translations[[row, 1]].abs() <= 1.0e-14
        && translations[[row, 2]].abs() <= 1.0e-14
}

fn aes_lattice_translations(structure: &Structure, cutoff: Real) -> Result<Array2<Real>> {
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES translation cutoff must be positive and finite, got {cutoff}"
        )));
    }
    if structure.periodic == PeriodicBoundary::None {
        return Ok(Array2::zeros((1, 3)));
    }
    let lattice = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput("g-xTB AES PBC path requires lattice vectors".to_string())
    })?;
    let vectors = &lattice.vectors;
    let column_norm = |col: usize| -> Real {
        (vectors[(0, col)] * vectors[(0, col)]
            + vectors[(1, col)] * vectors[(1, col)]
            + vectors[(2, col)] * vectors[(2, col)])
            .sqrt()
    };
    let a_len = column_norm(0);
    let b_len = column_norm(1);
    let c_len = column_norm(2);
    for (label, value) in [("a", a_len), ("b", b_len), ("c", c_len)] {
        if !value.is_finite() || value <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES lattice vector {label} has invalid norm {value}"
            )));
        }
    }

    let rows = bounded_lattice_translations_for_cutoff(structure, cutoff)?;
    let mut translations = Array2::zeros((rows.len(), 3));
    for (row, translation) in rows.iter().enumerate() {
        translations[[row, 0]] = translation[0];
        translations[[row, 1]] = translation[1];
        translations[[row, 2]] = translation[2];
    }
    Ok(translations)
}

use pair::aes_damping_value;

fn aes_damping_distance_derivative(
    k: Real,
    ks: Real,
    distance: Real,
    reference_distance: Real,
) -> Real {
    let argument = ks * (distance - reference_distance);
    k * ks * (-argument * argument).exp() / std::f64::consts::PI.sqrt()
}

fn validate_damping_parameters(parameters: DampingParameters) -> Result<()> {
    let values = [
        parameters.k3,
        parameters.k5,
        parameters.k7,
        parameters.k9,
        parameters.k3s,
        parameters.k5s,
        parameters.k7s,
        parameters.k9s,
    ];
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "g-xTB AES damping parameters must be finite, got {parameters:?}"
        )))
    }
}

fn validate_term_weights(weights: TermWeights) -> Result<()> {
    let values = [
        weights.charge_dipole,
        weights.dipole_dipole,
        weights.charge_quadrupole,
        weights.dipole_quadrupole,
        weights.quadrupole_quadrupole,
    ];
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "g-xTB AES term weights must be finite, got {weights:?}"
        )))
    }
}

fn validate_dipole_response_scales(expected_natoms: usize, scales: &[Real]) -> Result<()> {
    if scales.len() != expected_natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES dipole response scale length mismatch: expected {expected_natoms}, got {}",
            scales.len()
        )));
    }
    if scales.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(Error::InvalidInput(
            "g-xTB AES dipole response scales must be finite".to_string(),
        ))
    }
}

fn validate_finite_structure(structure: &Structure) -> Result<()> {
    if structure
        .positions
        .iter()
        .all(|position| position.x.is_finite() && position.y.is_finite() && position.z.is_finite())
    {
        Ok(())
    } else {
        Err(Error::InvalidInput(
            "g-xTB AES structure contains non-finite coordinates".to_string(),
        ))
    }
}

fn dipole_at(dipoles: &Array2<Real>, atom: usize) -> [Real; 3] {
    [dipoles[[0, atom]], dipoles[[1, atom]], dipoles[[2, atom]]]
}

fn quadrupole_at(quadrupoles: &Array2<Real>, atom: usize) -> [Real; 6] {
    [
        quadrupoles[[0, atom]],
        quadrupoles[[1, atom]],
        quadrupoles[[2, atom]],
        quadrupoles[[3, atom]],
        quadrupoles[[4, atom]],
        quadrupoles[[5, atom]],
    ]
}


fn quadrupole_scalar(q: [Real; 6], v: [Real; 3]) -> Real {
    let qv = quadrupole_vector_contract(q, v);
    dot3(v, qv)
}

fn quadrupole_scalar_shape(v: [Real; 3]) -> [Real; 6] {
    [
        v[0] * v[0],
        2.0 * v[0] * v[1],
        v[1] * v[1],
        2.0 * v[0] * v[2],
        2.0 * v[1] * v[2],
        v[2] * v[2],
    ]
}

fn quadrupole_vector_dot_shape(v: [Real; 3], w: [Real; 3]) -> [Real; 6] {
    [
        v[0] * w[0],
        v[1] * w[0] + v[0] * w[1],
        v[1] * w[1],
        v[2] * w[0] + v[0] * w[2],
        v[2] * w[1] + v[1] * w[2],
        v[2] * w[2],
    ]
}


fn quadrupole_trace_shape(other: [Real; 6]) -> [Real; 6] {
    [
        other[0],
        2.0 * other[1],
        other[2],
        2.0 * other[3],
        2.0 * other[4],
        other[5],
    ]
}


fn gxtb_aes_rvdw_scale(atomic_number: usize) -> Result<Real> {
    let z0 = gxtb_aes_element_index(atomic_number)?;
    gxtb_xtb_param_data::REP_RVDW_SCALE
        .get(z0)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB AES pa_rvdw_scale table index {z0} is out of bounds"
            ))
        })
}

fn gxtb_aes_element_index(atomic_number: usize) -> Result<usize> {
    if (1..=gxtb_xtb_param_data::MAX_ELEM).contains(&atomic_number) {
        Ok(atomic_number - 1)
    } else {
        Err(Error::InvalidInput(format!(
            "g-xTB AES tables do not cover atomic number {atomic_number}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::{Matrix3, Point3};
    use ndarray::{array, Array2, Array3};

    static AES_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "actual {actual:.16e} expected {expected:.16e}"
        );
    }

    fn sorted_translation_rows(translations: ndarray::ArrayView2<'_, Real>) -> Vec<[i64; 3]> {
        let mut rows = translations
            .rows()
            .into_iter()
            .map(|row| {
                [
                    (row[0] * 1.0e9).round() as i64,
                    (row[1] * 1.0e9).round() as i64,
                    (row[2] * 1.0e9).round() as i64,
                ]
            })
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows
    }

    #[test]
    fn damping_defaults_match_decompiled_x64_constructor_and_si_eq_117() {
        let params = DampingParameters::gxtb_2025_defaults();
        assert_close(params.k3, 0.3405910191, 1.0e-15);
        assert_close(params.k5, 0.1691310614, 1.0e-15);
        assert_close(params.k7, 0.074034339, 1.0e-15);
        assert_close(params.k9, -0.02, 1.0e-15);
        assert_close(params.k3s, 0.5, 1.0e-15);
        assert_close(params.k5s, 1.0, 1.0e-15);
        assert_close(params.k7s, 1.0, 1.0e-15);
        assert_close(params.k9s, 1.0, 1.0e-15);

        let damping = params.damping_values(2.3, 2.0);
        assert_close(
            damping.f3,
            0.5 * 0.3405910191 * (1.0 - libm::erf(-0.5 * 0.3)),
            1.0e-15,
        );
        assert_close(
            damping.f5,
            0.5 * 0.1691310614 * (1.0 - libm::erf(-0.3)),
            1.0e-15,
        );
        assert_close(
            damping.f7,
            0.5 * 0.074034339 * (1.0 - libm::erf(-0.3)),
            1.0e-15,
        );
        assert_close(damping.f9, 0.5 * -0.02 * (1.0 - libm::erf(-0.3)), 1.0e-15);
    }

    #[test]
    fn setvsdq_buffers_match_released_xtb_gfn2_water_cycle1_qat_only() {
        let coords: [[Real; 3]; 3] = [
            [0.0, 0.0, 0.0],
            [1.433_550_017_589_315_4, 0.0, 0.952_958_649_028_094_1],
            [-1.433_550_017_589_315_4, 0.0, 0.952_958_649_028_094_1],
        ];
        let charges = [
            -0.667_977_642_184_531_5,
            0.333_988_821_092_265_6,
            0.333_988_821_092_265_6,
        ];
        let sd = [
            [0.0, 0.032_396_456_943_477_06, 0.032_396_456_943_477_06],
            [0.032_396_456_943_477_06, 0.0, 0.024_354_741_634_768_63],
            [0.032_396_456_943_477_06, 0.024_354_741_634_768_63, 0.0],
        ];
        let sq = [
            [0.0, 0.011_466_519_418_633_615, 0.011_466_519_418_633_615],
            [0.011_466_519_418_633_615, 0.0, 0.003_768_202_694_674_006_7],
            [0.011_466_519_418_633_615, 0.003_768_202_694_674_006_7, 0.0],
        ];

        let mut potential = ScfPotentialScratch {
            nspin: 1,
            nat: 3,
            nsh: 0,
            nao: 0,
            vat: Array2::zeros((3, 1)),
            vsh: Array2::zeros((0, 1)),
            vdp: Array3::zeros((3, 3, 1)),
            vqp: Array3::zeros((6, 3, 1)),
        };
        let weights = TermWeights {
            charge_dipole: 1.0,
            dipole_dipole: 0.0,
            charge_quadrupole: 1.0,
            dipole_quadrupole: 0.0,
            quadrupole_quadrupole: 0.0,
        };

        for target in 0..3 {
            for source in 0..3 {
                if source == target {
                    continue;
                }
                let source_to_target = [
                    coords[target][0] - coords[source][0],
                    coords[target][1] - coords[source][1],
                    coords[target][2] - coords[source][2],
                ];
                let r2 = dot3(source_to_target, source_to_target);
                let distance = r2.sqrt();
                let pair = AesPair {
                    vec: source_to_target,
                    distance,
                    reference_distance: distance,
                    r2,
                    damping: DampingValues {
                        f3: sd[source][target] * distance * r2,
                        f5: sq[source][target] * distance * r2 * r2,
                        f7: 0.0,
                        f9: 0.0,
                    },
                };
                accumulate_setvsdq_source_to_target(
                    pair,
                    source_to_target,
                    coords[target],
                    charges[source],
                    [0.0; 3],
                    [0.0; 6],
                    &mut potential,
                    weights,
                    0,
                    target,
                );
            }
        }

        let expected_vs = [0.0, 0.081_381_437_757_555_55, 0.081_381_437_757_555_55];
        let expected_vd = [
            [1.153_049_228_786_359_5e-19, 0.0, -0.020_622_128_965_261_204],
            [-0.043_111_357_414_679_73, 0.0, -0.073_738_125_769_832_41],
            [0.043_111_357_414_679_73, 0.0, -0.073_738_125_769_832_41],
        ];
        let expected_vq = [
            [
                -0.012_262_669_432_938_13,
                0.011_348_119_408_941_893,
                0.000_914_550_023_996_228_7,
                0.0,
                -6.213_905_171_397_331e-19,
                0.0,
            ],
            [
                0.001_917_160_054_533_316,
                -0.006_175_364_719_739_49,
                0.004_258_204_665_206_179,
                0.0,
                0.031_390_750_460_290_454,
                0.0,
            ],
            [
                0.001_917_160_054_533_316,
                -0.006_175_364_719_739_49,
                0.004_258_204_665_206_179,
                0.0,
                -0.031_390_750_460_290_454,
                0.0,
            ],
        ];

        for atom in 0..3 {
            assert_close(potential.vat[[atom, 0]], expected_vs[atom], 1.0e-14);
            for axis in 0..3 {
                assert_close(
                    potential.vdp[[axis, atom, 0]],
                    expected_vd[atom][axis],
                    1.0e-14,
                );
            }
            for component in 0..6 {
                assert_close(
                    potential.vqp[[component, atom, 0]],
                    expected_vq[atom][component],
                    1.0e-14,
                );
            }
        }
    }

    #[test]
    fn setvsdq_buffers_match_global_origin_gfn2_eqs_23_to_25_without_axc() {
        let _guard = AES_ENV_LOCK.lock().unwrap();

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.3, -0.2, 0.5), Point3::new(1.7, 0.4, -0.1)],
        )
        .unwrap();
        let reference_distances = Array2::from_shape_vec((2, 2), vec![0.0, 1.1, 1.1, 0.0])
            .expect("reference distance matrix");
        let model = Electrostatics::from_reference_distances(
            reference_distances,
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::production_defaults(),
        )
        .unwrap();

        let charges = [0.31, -0.27];
        let dipoles = array![[0.18, -0.11], [-0.07, 0.16], [0.05, 0.09]];
        let quadrupoles = array![
            [0.21, -0.14],
            [0.03, 0.08],
            [-0.11, 0.19],
            [0.07, -0.05],
            [-0.04, 0.06],
            [-0.10, -0.05],
        ];
        let mut potential = ScfPotentialScratch {
            nspin: 1,
            nat: 2,
            nsh: 0,
            nao: 0,
            vat: Array2::zeros((2, 1)),
            vsh: Array2::zeros((0, 1)),
            vdp: Array3::zeros((3, 2, 1)),
            vqp: Array3::zeros((6, 2, 1)),
        };

        model
            .accumulate_setvsdq_potential_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut potential,
                0,
            )
            .unwrap();

        fn manual_qscalar(q: [Real; 6], v: [Real; 3]) -> Real {
            q[0] * v[0] * v[0]
                + 2.0 * q[1] * v[0] * v[1]
                + q[2] * v[1] * v[1]
                + 2.0 * q[3] * v[0] * v[2]
                + 2.0 * q[4] * v[1] * v[2]
                + q[5] * v[2] * v[2]
        }

        #[allow(clippy::too_many_arguments)]
        fn manual_source_to_target(
            source_to_target: [Real; 3],
            target_position: [Real; 3],
            source_charge: Real,
            source_dipole: [Real; 3],
            source_quadrupole: [Real; 6],
            damping: DampingValues,
            weights: TermWeights,
            target_atom: usize,
            vat: &mut [Real; 2],
            vdp: &mut [[Real; 3]; 2],
            vqp: &mut [[Real; 6]; 2],
        ) {
            let r2 = dot3(source_to_target, source_to_target);
            let r = r2.sqrt();
            let r3 = r * r2;
            let r5 = r3 * r2;
            let qmu = weights.charge_dipole * damping.f3 / r3;
            let mumu = weights.dipole_dipole * damping.f5 / r5;
            let qtheta = weights.charge_quadrupole * damping.f5 / r5;
            let rc_mu = dot3(target_position, source_dipole);
            let r_mu = dot3(source_to_target, source_dipole);
            let rc_r = dot3(target_position, source_to_target);
            let rc2 = dot3(target_position, target_position);
            let theta_rr = manual_qscalar(source_quadrupole, source_to_target);

            vat[target_atom] += mumu * (r2 * rc_mu - 3.0 * rc_r * r_mu)
                - qmu * (source_charge * rc_r + r_mu)
                - qtheta * theta_rr
                + source_charge * qtheta * (0.5 * rc2 * r2 - 1.5 * rc_r * rc_r);

            for axis in 0..3 {
                vdp[target_atom][axis] += mumu
                    * (3.0 * source_to_target[axis] * r_mu - source_dipole[axis] * r2)
                    + qmu * source_charge * source_to_target[axis]
                    + source_charge
                        * qtheta
                        * (-target_position[axis] * r2 + 3.0 * source_to_target[axis] * rc_r);
            }

            let scalar_shape = [
                source_to_target[0] * source_to_target[0],
                2.0 * source_to_target[0] * source_to_target[1],
                source_to_target[1] * source_to_target[1],
                2.0 * source_to_target[0] * source_to_target[2],
                2.0 * source_to_target[1] * source_to_target[2],
                source_to_target[2] * source_to_target[2],
            ];
            let trace_shape = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            for component in 0..6 {
                let mapped = SETVSDQ_SHAPE_TO_PACKED_QPAT_INDEX[component];
                vqp[target_atom][mapped] -= source_charge
                    * qtheta
                    * (1.5 * scalar_shape[component] - 0.5 * r2 * trace_shape[component]);
            }
        }

        let ri: [Real; 3] = [0.3, -0.2, 0.5];
        let rj = [1.7, 0.4, -0.1];
        let rij = [rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]];
        let distance = dot3(rij, rij).sqrt();
        let damping = DampingParameters::gxtb_2025_defaults().damping_values(distance, 1.1);
        let weights = TermWeights::production_defaults();

        let mut expected_vat = [0.0; 2];
        let mut expected_vdp = [[0.0; 3]; 2];
        let mut expected_vqp = [[0.0; 6]; 2];
        manual_source_to_target(
            rij,
            rj,
            charges[0],
            dipole_at(&dipoles, 0),
            quadrupole_at(&quadrupoles, 0),
            damping,
            weights,
            1,
            &mut expected_vat,
            &mut expected_vdp,
            &mut expected_vqp,
        );
        manual_source_to_target(
            [-rij[0], -rij[1], -rij[2]],
            ri,
            charges[1],
            dipole_at(&dipoles, 1),
            quadrupole_at(&quadrupoles, 1),
            damping,
            weights,
            0,
            &mut expected_vat,
            &mut expected_vdp,
            &mut expected_vqp,
        );

        for atom in 0..2 {
            assert_close(potential.vat[[atom, 0]], expected_vat[atom], 1.0e-14);
            for axis in 0..3 {
                assert_close(
                    potential.vdp[[axis, atom, 0]],
                    expected_vdp[atom][axis],
                    1.0e-14,
                );
            }
            for component in 0..6 {
                assert_close(
                    potential.vqp[[component, atom, 0]],
                    expected_vqp[atom][component],
                    1.0e-14,
                );
            }
        }
    }

    #[test]
    fn aes_dipole_response_scale_uses_internal_cn_and_all_element_table() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let cn = [0.188_632_343_479_989_8, 0.377_264_678_918_019_85];
        let scales =
            gxtb_aes_dipole_response_scales_from_tables_and_coordination_numbers(&structure, &cn)
                .unwrap();
        assert_close(scales[0], 3.513_028_286_423_458, 1.0e-15);
        assert_close(scales[1], 0.588_644_378_251_000_6, 1.0e-15);
        for atomic_number in 1..=gxtb_xtb_param_data::MAX_ELEM {
            assert!(
                gxtb_aes_dipole_scale_table_value(atomic_number)
                    .unwrap()
                    .is_finite(),
                "AES dipole scale table contains a non-finite value for Z={atomic_number}"
            );
        }
    }

    #[test]
    fn default_energy_and_fock_keep_full_eq116() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.4, -0.2)],
        )
        .unwrap();
        let reference_distances = Array2::from_shape_vec((2, 2), vec![0.0, 1.1, 1.1, 0.0])
            .expect("reference distance matrix");
        let charges = [0.31, -0.27];
        let dipoles = array![[0.18, -0.11], [-0.07, 0.16], [0.05, 0.09]];
        let quadrupoles = array![
            [0.21, -0.14],
            [0.03, 0.08],
            [-0.11, 0.19],
            [0.07, -0.05],
            [-0.04, 0.06],
            [-0.10, -0.05],
        ];

        let model = Electrostatics::from_reference_distances(
            reference_distances.clone(),
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::production_defaults(),
        )
        .unwrap();
        let full_model = Electrostatics::from_reference_distances(
            reference_distances,
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::all_multipole_terms(),
        )
        .unwrap();

        let paper_terms = model
            .variational_energy_terms(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        assert!(paper_terms.dipole_quadrupole.abs() > 1.0e-12);
        assert!(paper_terms.quadrupole_quadrupole.abs() > 1.0e-12);

        let parity_terms = model
            .energy_terms(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        assert_close(parity_terms.total(), paper_terms.total(), 1.0e-14);
        assert_close(model.fock_term_weights().dipole_quadrupole, 1.0, 1.0e-15);
        assert_close(
            model.fock_term_weights().quadrupole_quadrupole,
            1.0,
            1.0e-15,
        );

        let full_terms = full_model
            .energy_terms(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        assert_close(full_terms.total(), paper_terms.total(), 1.0e-14);
    }

    #[test]
    fn historical_periodic_aes_keeps_released_dq_qq_zero() {
        let finite_structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.4, -0.2)],
        )
        .unwrap();
        let mut central_pbc = finite_structure.clone();
        central_pbc.lattice = Some(Lattice::new(Matrix3::new(
            100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0,
        )));
        central_pbc.periodic = PeriodicBoundary::Bulk;
        let mut image_pbc = finite_structure.clone();
        image_pbc.lattice = Some(Lattice::new(Matrix3::new(
            12.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 12.0,
        )));
        image_pbc.periodic = PeriodicBoundary::Bulk;

        let reference_distances = Array2::from_shape_vec((2, 2), vec![0.0, 1.1, 1.1, 0.0])
            .expect("reference distance matrix");
        let model = Electrostatics::from_reference_distances(
            reference_distances,
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::all_multipole_terms(),
        )
        .unwrap()
        .with_unscaled_dipole_no_trace_periodic_derivatives();
        let charges = [0.31, -0.27];
        let dipoles = array![[0.18, -0.11], [-0.07, 0.16], [0.05, 0.09]];
        let quadrupoles = array![
            [0.21, -0.14],
            [0.03, 0.08],
            [-0.11, 0.19],
            [0.07, -0.05],
            [-0.04, 0.06],
            [-0.10, -0.05],
        ];

        let finite = model
            .energy_terms(&finite_structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        let large_cell = model
            .energy_terms(&central_pbc, &charges, &dipoles, &quadrupoles)
            .unwrap();
        // A periodic cell is evaluated by the released Ewald matrix boundary,
        // including reciprocal/self pieces; even a large cell is therefore
        // not an alias for the finite pair traversal.
        assert!(
            (large_cell.charge_dipole - finite.charge_dipole).abs() > 1.0e-12
                || (large_cell.dipole_dipole - finite.dipole_dipole).abs() > 1.0e-12
                || (large_cell.charge_quadrupole - finite.charge_quadrupole).abs() > 1.0e-12,
            "periodic AES must use the released Ewald shared-term boundary"
        );
        assert_close(large_cell.dipole_quadrupole, 0.0, 0.0);
        assert_close(large_cell.quadrupole_quadrupole, 0.0, 0.0);
        assert!(
            finite.dipole_quadrupole.abs() > 1.0e-12
                && finite.quadrupole_quadrupole.abs() > 1.0e-12,
            "finite paper DQ/QQ terms must make the released periodic zero dispatch non-vacuous"
        );

        let image = model
            .energy_terms(&image_pbc, &charges, &dipoles, &quadrupoles)
            .unwrap();
        assert!(
            (image.charge_dipole - large_cell.charge_dipole).abs() > 1.0e-12
                || (image.dipole_dipole - large_cell.dipole_dipole).abs() > 1.0e-12
                || (image.charge_quadrupole - large_cell.charge_quadrupole).abs() > 1.0e-12,
            "periodic AES images should modify at least one released 3D shared term"
        );
    }

    #[test]
    fn periodic_aes_translations_follow_cutoff_module_for_skew_slab() {
        let lattice = Lattice::new(Matrix3::new(
            100.0, 99.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 100.0,
        ));
        let structure = Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)])
            .unwrap()
            .with_lattice(lattice, PeriodicBoundary::Slab);

        let translations = aes_lattice_translations(&structure, 5.0).expect("AES translation set");
        let expected_rows = mctc::lattice::bounded_lattice_translations_for_cutoff(&structure, 5.0)
            .expect("cutoff translation set");
        let expected = Array2::from_shape_vec(
            (expected_rows.len(), 3),
            expected_rows
                .iter()
                .flat_map(|row| row.iter().copied())
                .collect(),
        )
        .expect("expected translation matrix");

        assert_eq!(
            sorted_translation_rows(translations.view()),
            sorted_translation_rows(expected.view())
        );
    }

    #[test]
    fn released_aes_fock_activates_all_five_eq_116_channels() {
        let weights = TermWeights::production_fock_defaults();
        assert_eq!(weights, TermWeights::all_multipole_terms());
    }

    #[test]
    fn periodic_corrected_aes_gradient_conserves_translation() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Fluorine],
            vec![
                Point3::new(-0.3, 0.2, 0.1),
                Point3::new(1.4, -0.5, 0.8),
                Point3::new(-0.7, 1.1, -0.9),
            ],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(8.2, 0.1, -0.2, 0.0, 8.7, 0.3, 0.0, 0.0, 9.1)),
            PeriodicBoundary::Bulk,
        );
        let reference_distances =
            Array2::from_shape_vec((3, 3), vec![0.0, 1.1, 1.4, 1.1, 0.0, 1.2, 1.4, 1.2, 0.0])
                .unwrap();
        let weights = TermWeights {
            charge_dipole: 1.0,
            dipole_dipole: 1.0,
            charge_quadrupole: 1.0,
            dipole_quadrupole: 0.0,
            quadrupole_quadrupole: 0.0,
        };
        let model =
            Electrostatics::from_reference_distances_with_dipole_response_scales(
                reference_distances,
                DampingParameters::gxtb_2025_defaults(),
                weights,
                vec![0.91, 1.07, 1.13],
            )
            .unwrap()
            .with_fock_term_weights(weights)
            .unwrap();
        let charges = [0.31, -0.27, -0.04];
        let dipoles = array![
            [0.18, -0.11, 0.07],
            [-0.07, 0.16, -0.13],
            [0.05, 0.09, 0.22]
        ];
        let quadrupoles = array![
            [0.21, -0.14, 0.09],
            [0.03, 0.08, -0.02],
            [-0.11, 0.19, 0.04],
            [0.07, -0.05, 0.12],
            [-0.04, 0.06, -0.08],
            [-0.10, -0.05, 0.01],
        ];

        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        model
            .gradient_sigma_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut gradient,
                &mut sigma,
            )
            .unwrap();

        assert!(gradient
            .sum_axis(ndarray::Axis(0))
            .iter()
            .all(|v| v.abs() < 1.0e-13));

        let released = model
            .clone()
            .with_unscaled_dipole_no_trace_periodic_derivatives();
        let mut released_gradient = Array2::zeros((structure.natoms, 3));
        let mut released_sigma = Array2::zeros((3, 3));
        released
            .gradient_sigma_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut released_gradient,
                &mut released_sigma,
            )
            .unwrap();
        let split = gradient
            .iter()
            .zip(released_gradient.iter())
            .map(|(paper, binary)| (paper - binary).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            split > 1.0e-5,
            "periodic fixture must distinguish the SI Eq. 116/117 derivative from the named released-binary AES boundary"
        );
    }

    fn assert_aes_fixed_moment_virial_identity(weights: TermWeights) {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Fluorine],
            vec![
                Point3::new(-0.3, 0.2, 0.1),
                Point3::new(1.4, -0.5, 0.8),
                Point3::new(-0.7, 1.1, -0.9),
            ],
        )
        .unwrap();
        let reference_distances = Array2::from_shape_vec(
            (3, 3),
            vec![
                0.0, 1.1, 1.4, //
                1.1, 0.0, 1.2, //
                1.4, 1.2, 0.0,
            ],
        )
        .expect("reference distance matrix");
        let charges = [0.31, -0.27, -0.08];
        let dipoles = array![
            [0.18, -0.11, 0.07],
            [-0.07, 0.16, -0.13],
            [0.05, 0.09, 0.22]
        ];
        let quadrupoles = array![
            [0.21, -0.14, 0.09],
            [0.03, 0.08, -0.02],
            [-0.11, 0.19, 0.04],
            [0.07, -0.05, 0.12],
            [-0.04, 0.06, -0.08],
            [-0.10, -0.05, 0.01],
        ];
        let model = Electrostatics::from_reference_distances(
            reference_distances,
            DampingParameters::gxtb_2025_defaults(),
            weights,
        )
        .unwrap();

        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        model
            .gradient_sigma_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut gradient,
                &mut sigma,
            )
            .unwrap();

        let params = model.damping;
        let mut expected = 0.0;
        for i in 0..structure.natoms {
            for j in i + 1..structure.natoms {
                let pair = model
                    .pair_geometry_with_translation(&structure, i, j, [0.0; 3])
                    .unwrap();
                let terms = aes_pair_energy_terms(
                    pair,
                    charges[i],
                    charges[j],
                    dipole_at(&dipoles, i),
                    dipole_at(&dipoles, j),
                    quadrupole_at(&quadrupoles, i),
                    quadrupole_at(&quadrupoles, j),
                    1.0,
                    1.0,
                );
                // Uniform strain preserves the angles. Only r^-n and damping vary.
                for (energy, n, damping, k, ks) in [
                    (
                        weights.charge_dipole * terms.charge_dipole,
                        2.0,
                        pair.damping.f3,
                        params.k3,
                        params.k3s,
                    ),
                    (
                        weights.dipole_dipole * terms.dipole_dipole,
                        3.0,
                        pair.damping.f5,
                        params.k5,
                        params.k5s,
                    ),
                    (
                        weights.charge_quadrupole * terms.charge_quadrupole,
                        3.0,
                        pair.damping.f5,
                        params.k5,
                        params.k5s,
                    ),
                    (
                        weights.dipole_quadrupole * terms.dipole_quadrupole,
                        4.0,
                        pair.damping.f7,
                        params.k7,
                        params.k7s,
                    ),
                    (
                        weights.quadrupole_quadrupole * terms.quadrupole_quadrupole,
                        5.0,
                        pair.damping.f9,
                        params.k9,
                        params.k9s,
                    ),
                ] {
                    let derivative = aes_damping_distance_derivative(
                        k,
                        ks,
                        pair.distance,
                        pair.reference_distance,
                    );
                    expected += energy * (pair.distance * derivative / damping - n);
                }
            }
        }
        assert!(expected.abs() > 1.0e-8);
        let virial = structure
            .positions
            .iter()
            .zip(gradient.rows())
            .map(|(r, g)| (0..3).map(|axis| r[axis] * g[axis]).sum::<Real>())
            .sum::<Real>();
        assert!((virial - expected).abs() < 1.0e-13);
        assert!((sigma.diag().sum() - expected).abs() < 1.0e-13);

        for axis in 0..3 {
            let net: Real = (0..structure.natoms)
                .map(|atom| gradient[[atom, axis]])
                .sum();
            assert!(
                net.abs() <= 1.0e-10,
                "finite AES gradient must conserve translation on axis {axis}, got {net:.16e}"
            );
        }
    }

    #[test]
    fn aes_fixed_moment_full_eq116_gradient_obeys_virial_identity() {
        assert_aes_fixed_moment_virial_identity(TermWeights::all_multipole_terms());
    }

    #[test]
    fn aes_fixed_moment_component_gradients_obey_virial_identity() {
        let components = [
            TermWeights {
                charge_dipole: 1.0,
                dipole_dipole: 0.0,
                charge_quadrupole: 0.0,
                dipole_quadrupole: 0.0,
                quadrupole_quadrupole: 0.0,
            },
            TermWeights {
                charge_dipole: 0.0,
                dipole_dipole: 1.0,
                charge_quadrupole: 0.0,
                dipole_quadrupole: 0.0,
                quadrupole_quadrupole: 0.0,
            },
            TermWeights {
                charge_dipole: 0.0,
                dipole_dipole: 0.0,
                charge_quadrupole: 1.0,
                dipole_quadrupole: 0.0,
                quadrupole_quadrupole: 0.0,
            },
            TermWeights {
                charge_dipole: 0.0,
                dipole_dipole: 0.0,
                charge_quadrupole: 0.0,
                dipole_quadrupole: 1.0,
                quadrupole_quadrupole: 0.0,
            },
            TermWeights {
                charge_dipole: 0.0,
                dipole_dipole: 0.0,
                charge_quadrupole: 0.0,
                dipole_quadrupole: 0.0,
                quadrupole_quadrupole: 1.0,
            },
        ];

        for weights in components {
            assert_aes_fixed_moment_virial_identity(weights);
        }
    }

    #[test]
    fn aes_dipole_response_scale_adjoint_matches_dipole_chain_rule() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Fluorine],
            vec![
                Point3::new(-0.3, 0.2, 0.1),
                Point3::new(1.4, -0.5, 0.8),
                Point3::new(-0.7, 1.1, -0.9),
            ],
        )
        .unwrap();
        let reference_distances =
            Array2::from_shape_vec((3, 3), vec![0.0, 1.1, 1.4, 1.1, 0.0, 1.2, 1.4, 1.2, 0.0])
                .unwrap();
        let unscaled = Electrostatics::from_reference_distances(
            reference_distances,
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::all_multipole_terms(),
        )
        .unwrap();
        let charges = [0.31, -0.27, -0.08];
        let dipoles = array![
            [0.18, -0.11, 0.07],
            [-0.07, 0.16, -0.13],
            [0.05, 0.09, 0.22]
        ];
        let quadrupoles = array![
            [0.21, -0.14, 0.09],
            [0.03, 0.08, -0.02],
            [-0.11, 0.19, 0.04],
            [0.07, -0.05, 0.12],
            [-0.04, 0.06, -0.08],
            [-0.10, -0.05, 0.01],
        ];
        let periodic = structure.clone().with_lattice(
            Lattice::new(Matrix3::new(8.2, 0.1, -0.2, 0.0, 8.7, 0.3, 0.0, 0.0, 9.1)),
            PeriodicBoundary::Bulk,
        );
        for candidate in [&structure, &periodic] {
            let basis = crate::basis::BasisSet::new_gfn2(candidate).unwrap();
            for scales in [[0.91, 1.07, 1.13], [0.0, 1.07, 1.13]] {
                let model = unscaled
                    .clone()
                    .with_dipole_response_scales(scales.to_vec())
                    .unwrap();
                let analytic = model
                    .dipole_response_scale_energy_adjoint(candidate, &charges, &dipoles, &quadrupoles)
                    .unwrap();
                let scaled =
                    Array2::from_shape_fn(dipoles.dim(), |(a, i)| dipoles[[a, i]] * scales[i]);
                let mut potential = ScfPotentialScratch::new(candidate, &basis, 1);
                unscaled
                    .accumulate_potential_into(
                        candidate,
                        &charges,
                        &scaled,
                        &quadrupoles,
                        &mut potential,
                        0,
                    )
                    .unwrap();
                assert!(analytic[0].abs() > 1.0e-5);
                for i in 0..candidate.natoms {
                    let expected = (0..3)
                        .map(|a| potential.vdp[[a, i, 0]] * dipoles[[a, i]])
                        .sum();
                    assert_close(analytic[i], expected, 1.0e-13);
                }
            }
        }
    }

    fn assert_pair_moment_derivatives(
        model: &Electrostatics,
        structure: &Structure,
        charges: &[Real; 2],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
        potential: &ScfPotentialScratch,
    ) {
        use mctc::hyperdual::HyperDual;

        let pair = model
            .pair_geometry_with_translation(structure, 0, 1, [0.0; 3])
            .unwrap();
        let TermWeights {
            charge_dipole,
            dipole_dipole,
            charge_quadrupole,
            dipole_quadrupole,
            quadrupole_quadrupole,
        } = model.term_weights();
        let weights = [
            charge_dipole,
            dipole_dipole,
            charge_quadrupole,
            dipole_quadrupole,
            quadrupole_quadrupole,
        ];
        for atom in 0..2 {
            let raw: [Real; 10] = std::array::from_fn(|component| {
                let source = |i| {
                    let seed = |value, k| HyperDual {
                        x: Real::from(i == atom && k == component),
                        ..HyperDual::constant(value)
                    };
                    AesMoment {
                        charge: seed(charges[i], 0),
                        dipole: std::array::from_fn(|a| seed(dipoles[[a, i]], 1 + a)),
                        quadrupole: std::array::from_fn(|a| seed(quadrupoles[[a, i]], 4 + a)),
                        scale: HyperDual::constant(model.dipole_response_scale[i]),
                    }
                };
                aes_pair_rank_energy(
                    pair.vec.map(HyperDual::constant),
                    HyperDual::constant(pair.r2),
                    HyperDual::constant(pair.distance),
                    [
                        pair.damping.f3,
                        pair.damping.f5,
                        pair.damping.f7,
                        pair.damping.f9,
                    ]
                    .map(HyperDual::constant),
                    [source(0), source(1)],
                )
                .iter()
                .zip(weights)
                .map(|(term, weight)| term.x * weight)
                .sum()
            });
            assert_close(potential.vat[[atom, 0]], raw[0], 1.0e-13);
            for a in 0..3 {
                assert_close(potential.vdp[[a, atom, 0]], raw[1 + a], 1.0e-13);
            }
            let quadrupole_gauge =
                |a| potential.vqp[[FORTRAN_TO_INTERNAL_QPAT_INDEX[a], atom, 0]] - raw[4 + a];
            for a in [1, 3, 4] {
                assert_close(quadrupole_gauge(a), 0.0, 1.0e-13);
            }
            for a in [2, 5] {
                assert_close(quadrupole_gauge(a), quadrupole_gauge(0), 1.0e-13);
            }
        }
    }

    #[test]
    fn high_order_moment_derivative_matches_full_eq116_with_binary_trace_gauge() {
        let _guard = AES_ENV_LOCK.lock().unwrap();

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.4, -0.2)],
        )
        .unwrap();
        let reference_distances = Array2::from_shape_vec((2, 2), vec![0.0, 1.1, 1.1, 0.0])
            .expect("reference distance matrix");
        let charges = [0.31, -0.27];
        let dipoles = array![[0.18, -0.11], [-0.07, 0.16], [0.05, 0.09]];
        let quadrupoles = array![
            [0.21, -0.14],
            [0.03, 0.08],
            [-0.11, 0.19],
            [0.07, -0.05],
            [-0.04, 0.06],
            [-0.10, -0.05],
        ];
        let high_order_weights = TermWeights {
            charge_dipole: 0.0,
            dipole_dipole: 0.0,
            charge_quadrupole: 0.0,
            dipole_quadrupole: 1.0,
            quadrupole_quadrupole: 1.0,
        };
        let model = Electrostatics::from_reference_distances(
            reference_distances,
            DampingParameters::gxtb_2025_defaults(),
            high_order_weights,
        )
        .unwrap()
        .with_fock_term_weights(high_order_weights)
        .unwrap();

        let mut potential = ScfPotentialScratch {
            nspin: 1,
            nat: 2,
            nsh: 0,
            nao: 0,
            vat: Array2::zeros((2, 1)),
            vsh: Array2::zeros((0, 1)),
            vdp: Array3::zeros((3, 2, 1)),
            vqp: Array3::zeros((6, 2, 1)),
        };
        model
            .accumulate_potential_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut potential,
                0,
            )
            .unwrap();

        assert_pair_moment_derivatives(
            &model,
            &structure,
            &charges,
            &dipoles,
            &quadrupoles,
            &potential,
        );
    }

    #[test]
    fn full_eq116_moment_potential_matches_analytical_pair_derivatives() {
        let _guard = AES_ENV_LOCK.lock().unwrap();
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.4, -0.2)],
        )
        .unwrap();
        let model = Electrostatics::from_reference_distances_with_dipole_response_scales(
            Array2::from_shape_vec((2, 2), vec![0.0, 1.1, 1.1, 0.0]).unwrap(),
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::all_multipole_terms(),
            vec![1.3, 0.8],
        )
        .unwrap()
        .with_fock_term_weights(TermWeights::all_multipole_terms())
        .unwrap();
        let charges = [0.31, -0.27];
        let dipoles = array![[0.18, -0.11], [-0.07, 0.16], [0.05, 0.09]];
        let quadrupoles = array![
            [0.21, -0.14],
            [0.03, 0.08],
            [-0.11, 0.19],
            [0.07, -0.05],
            [-0.04, 0.06],
            [-0.10, -0.05],
        ];
        let mut potential = ScfPotentialScratch {
            nspin: 1,
            nat: 2,
            nsh: 0,
            nao: 0,
            vat: Array2::zeros((2, 1)),
            vsh: Array2::zeros((0, 1)),
            vdp: Array3::zeros((3, 2, 1)),
            vqp: Array3::zeros((6, 2, 1)),
        };
        model
            .accumulate_potential_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut potential,
                0,
            )
            .unwrap();
        assert_pair_moment_derivatives(
            &model,
            &structure,
            &charges,
            &dipoles,
            &quadrupoles,
            &potential,
        );
    }

    #[test]
    fn moment_potential_energy_is_half_moment_dot_potential() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Nitrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.7, 0.4, -0.2),
                Point3::new(-1.3, 1.9, 0.6),
            ],
        )
        .unwrap();
        let model = Electrostatics::from_reference_distances_with_dipole_response_scales(
            Array2::from_shape_vec((3, 3), vec![0.0, 1.1, 1.4, 1.1, 0.0, 1.2, 1.4, 1.2, 0.0])
                .unwrap(),
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::production_defaults(),
            vec![1.3, 0.8, 1.1],
        )
        .unwrap();
        let charges = [0.31, -0.27, 0.12];
        let dipoles = array![[0.18, -0.11, 0.04], [-0.07, 0.16, -0.09], [0.05, 0.09, 0.13]];
        let quadrupoles = array![
            [0.21, -0.14, 0.06],
            [0.03, 0.08, -0.02],
            [-0.11, 0.19, 0.04],
            [0.07, -0.05, 0.11],
            [-0.04, 0.06, -0.08],
            [-0.10, -0.05, -0.10],
        ];
        let shared = model
            .moment_potential(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap()
            .expect("molecular AES with equal weights shares its potential");
        let pair_sum = model.energy(&structure, &charges, &dipoles, &quadrupoles).unwrap();
        assert_close(shared.energy(), pair_sum, 1.0e-14);
        assert!(shared.matches(&charges, &dipoles, &quadrupoles));

        let mut direct = ScfPotentialScratch {
            nspin: 1,
            nat: 3,
            nsh: 0,
            nao: 0,
            vat: Array2::zeros((3, 1)),
            vsh: Array2::zeros((0, 1)),
            vdp: Array3::zeros((3, 3, 1)),
            vqp: Array3::zeros((6, 3, 1)),
        };
        model
            .accumulate_potential_into(&structure, &charges, &dipoles, &quadrupoles, &mut direct, 0)
            .unwrap();
        let mut reused = direct.clone();
        reused.vat.fill(0.0);
        reused.vdp.fill(0.0);
        reused.vqp.fill(0.0);
        shared.add_into(&mut reused, 0);
        assert_eq!(reused.vat, direct.vat);
        assert_eq!(reused.vdp, direct.vdp);
        assert_eq!(reused.vqp, direct.vqp);
    }
}
