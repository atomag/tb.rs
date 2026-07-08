// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB anisotropic multipole-expanded electrostatics.
//!
//! References:
//! - g-xTB SI Sec. 1.11, Eq. 116 for the full multipole energy through
//!   quadrupole-quadrupole interaction.
//! - g-xTB SI Eq. 117 for the error-function damping.
//! - g-xTB SI Sec. 1.11.2 for the binary Fock-matrix scope: all finite-system
//!   potential derivatives are implemented, but the dipole-quadrupole and
//!   quadrupole-quadrupole Fock weights default to `0.0` for binary parity.

use crate::cutoff::bounded_lattice_translations_for_cutoff;
use crate::error::{Error, Result};
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::{gxtb_param_data, gxtb_xtb_param_data};
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::Array2;
use std::ops::{Add, Div, Mul, Neg, Sub};

const GXTB_AES_K3: Real = 0.340_591_019_1;
const GXTB_AES_K5: Real = 0.169_131_061_4;
const GXTB_AES_K7: Real = 0.074_034_339;
const GXTB_AES_K9: Real = -0.02;
const GXTB_AES_K3S: Real = 0.5;
const GXTB_AES_K5S: Real = 1.0;
const GXTB_AES_K7S: Real = 1.0;
const GXTB_AES_K9S: Real = 1.0;
const GXTB_AES_PERIODIC_TRANSLATION_CUTOFF: Real = 30.0;

/// Closed-binary cycle-1 dipole-potential response scale for hydrogen.
///
/// The scalar is recovered from the `add_vmp_to_h1` / `get_density` boundary by
/// comparing the water cycle-1 charge-dipole AES source against the closed
/// binary `vdp` descriptor. It multiplies derivatives with respect to an atom's
/// dipole moment and therefore acts side-wise, not pair-wise.
pub const GXTB_AES_BINARY_DIPOLE_RESPONSE_SCALE_H: Real = 3.513_028_286_423_458;

/// Closed-binary cycle-1 dipole-potential response scale for oxygen.
///
/// See [`GXTB_AES_BINARY_DIPOLE_RESPONSE_SCALE_H`]. This value is independently
/// determined from the oxygen-side derivative in the water cycle-1 binary trace.
pub const GXTB_AES_BINARY_DIPOLE_RESPONSE_SCALE_O: Real = 0.588_644_378_251_000_6;

/// Raw extracted `pa_aes_dip_scale` value for hydrogen.
const GXTB_AES_DIPOLE_RESPONSE_TABLE_VALUE_H: Real = 5.786_158_110_1;

/// Raw extracted `pa_aes_dip_scale` value for oxygen.
const GXTB_AES_DIPOLE_RESPONSE_TABLE_VALUE_O: Real = -0.669_722_779;

/// All-element table-to-response slope for the AES dipole-potential channel.
///
/// The x86/x64 constructor materializes `pa_aes_dip_scale` for every supported
/// element. The live H/O dipole-potential response values recovered from the
/// water cycle-1 `vdp` boundary fix the affine table transform used here.
pub const GXTB_AES_DIPOLE_RESPONSE_TABLE_TO_SCALE_SLOPE: Real =
    (GXTB_AES_BINARY_DIPOLE_RESPONSE_SCALE_H - GXTB_AES_BINARY_DIPOLE_RESPONSE_SCALE_O)
        / (GXTB_AES_DIPOLE_RESPONSE_TABLE_VALUE_H - GXTB_AES_DIPOLE_RESPONSE_TABLE_VALUE_O);

/// All-element table-to-response intercept for the AES dipole-potential channel.
pub const GXTB_AES_DIPOLE_RESPONSE_TABLE_TO_SCALE_INTERCEPT: Real =
    GXTB_AES_BINARY_DIPOLE_RESPONSE_SCALE_H
        - GXTB_AES_DIPOLE_RESPONSE_TABLE_TO_SCALE_SLOPE * GXTB_AES_DIPOLE_RESPONSE_TABLE_VALUE_H;

/// SI Eq. 116 dipole-quadrupole Fock derivative weight for the released binary path.
///
/// The full finite-system derivative is retained in the audit-only moment derivative path.
/// SI Sec. 1.11.2 and current closed-binary `get_potential` evidence keep this
/// Fock term inactive, so binary-compatible production multiplies it by zero
/// instead of deleting the paper equation from the code.
pub const GXTB_AES_EQ116_BINARY_INACTIVE_DIPOLE_QUADRUPOLE_FOCK_SCALE: Real = 0.0;

/// SI Eq. 116 quadrupole-quadrupole Fock derivative weight for the released binary path.
///
/// The full finite-system derivative is retained in the audit-only moment derivative path.
/// SI Sec. 1.11.2 and current closed-binary `get_potential` evidence keep this
/// Fock term inactive, so binary-compatible production multiplies it by zero
/// instead of deleting the paper equation from the code.
pub const GXTB_AES_EQ116_BINARY_INACTIVE_QUADRUPOLE_QUADRUPOLE_FOCK_SCALE: Real = 0.0;

const FORTRAN_TO_INTERNAL_QPAT_INDEX: [usize; 6] = [0, 1, 3, 2, 4, 5];
// `xtb_aespot_mp_setvsdq_` returns VQ in descriptor order
// (xx, yy, zz, xy, xz, yz), distinct from the internal integral order.
const SETVSDQ_SHAPE_TO_BINARY_QPAT_INDEX: [usize; 6] = [0, 3, 1, 4, 5, 2];
/// Runtime-visible g-xTB AES Fock term that is implemented but zero-scaled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbAesInactiveFockTerm {
    pub name: &'static str,
    pub equation: &'static str,
    pub scale: Real,
    pub reason: &'static str,
}

const GXTB_AES_INACTIVE_FOCK_TERMS: [GxtbAesInactiveFockTerm; 2] = [
    GxtbAesInactiveFockTerm {
        name: "aes_eq116_dipole_quadrupole_fock",
        equation: "g-xTB SI Eq. 116",
        scale: GXTB_AES_EQ116_BINARY_INACTIVE_DIPOLE_QUADRUPOLE_FOCK_SCALE,
        reason: "The full dipole-quadrupole derivative is implemented, but SI Sec. 1.11.2 and current closed-binary get_potential evidence keep this Fock branch inactive for binary parity; production applies the named zero multiplier.",
    },
    GxtbAesInactiveFockTerm {
        name: "aes_eq116_quadrupole_quadrupole_fock",
        equation: "g-xTB SI Eq. 116",
        scale: GXTB_AES_EQ116_BINARY_INACTIVE_QUADRUPOLE_QUADRUPOLE_FOCK_SCALE,
        reason: "The full quadrupole-quadrupole derivative is implemented, but SI Sec. 1.11.2 and current closed-binary get_potential evidence keep this Fock branch inactive for binary parity; production applies the named zero multiplier.",
    },
];

/// Global g-xTB AES damping constants for SI Eq. 117.
///
/// The defaults are recovered from the x86_64
/// `tblite_xtb_gxtb::add_coulomb -> new_gxtb_multipole` call:
/// `k3`, `k5`, `k7`, `k9` are passed as arguments 5-8, while `k3s` through
/// `k9s` are the final four stack arguments. The order matters because `k9`
/// is negative in the binary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbAesDampingParameters {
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
pub struct GxtbAesDampingValues {
    pub f3: Real,
    pub f5: Real,
    pub f7: Real,
    pub f9: Real,
}

/// Explicit multipliers for the five SI Eq. 116 groups.
///
/// Energy and Fock weights are stored separately in
/// `GxtbAnisotropicElectrostatics`: binary parity keeps all five paper energy
/// terms active, while DQ/QQ Fock weights are explicitly zero for binary parity.
/// The DQ/QQ potential derivatives are still implemented; the default path
/// disables them by multiplying their term weights by `0.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbAesTermWeights {
    pub charge_dipole: Real,
    pub dipole_dipole: Real,
    pub charge_quadrupole: Real,
    pub dipole_quadrupole: Real,
    pub quadrupole_quadrupole: Real,
}

/// Decomposed SI Eq. 116 energy terms.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GxtbAesEnergyTerms {
    pub charge_dipole: Real,
    pub dipole_dipole: Real,
    pub charge_quadrupole: Real,
    pub dipole_quadrupole: Real,
    pub quadrupole_quadrupole: Real,
}

/// Finite-system g-xTB AES model.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbAnisotropicElectrostatics {
    reference_distances: Array2<Real>,
    damping: GxtbAesDampingParameters,
    energy_weights: GxtbAesTermWeights,
    fock_weights: GxtbAesTermWeights,
    dipole_response_scale: Vec<Real>,
}

impl GxtbAesDampingParameters {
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
    pub fn damping_values(self, distance: Real, reference_distance: Real) -> GxtbAesDampingValues {
        GxtbAesDampingValues {
            f3: aes_damping_value(self.k3, self.k3s, distance, reference_distance),
            f5: aes_damping_value(self.k5, self.k5s, distance, reference_distance),
            f7: aes_damping_value(self.k7, self.k7s, distance, reference_distance),
            f9: aes_damping_value(self.k9, self.k9s, distance, reference_distance),
        }
    }
}

impl GxtbAesTermWeights {
    /// Binary-parity energy default: all SI Eq. 116 terms active.
    pub fn binary_parity_defaults() -> Self {
        Self::all_paper_terms()
    }

    /// Binary-parity Fock default: only SI Sec. 1.11.2 lower-order terms
    /// active; dipole-quadrupole and quadrupole-quadrupole are multiplied by
    /// zero. Their formulas remain implemented and can be enabled explicitly
    /// for paper-equation tests.
    pub fn binary_parity_fock_defaults() -> Self {
        Self {
            charge_dipole: 1.0,
            dipole_dipole: 1.0,
            charge_quadrupole: 1.0,
            dipole_quadrupole: GXTB_AES_EQ116_BINARY_INACTIVE_DIPOLE_QUADRUPOLE_FOCK_SCALE,
            quadrupole_quadrupole: GXTB_AES_EQ116_BINARY_INACTIVE_QUADRUPOLE_QUADRUPOLE_FOCK_SCALE,
        }
    }

    /// Self-consistent AES scope in the current g-xTB release: the energy can
    /// retain all SI Eq. 116 channels, while the default Fock/potential path
    /// contains charge-dipole, dipole-dipole, and charge-quadrupole terms only.
    pub fn scf_active_defaults() -> Self {
        Self::binary_parity_fock_defaults()
    }

    /// Enable all five SI Eq. 116 paper terms. This is also the current
    /// binary-parity energy default.
    pub fn all_paper_terms() -> Self {
        Self {
            charge_dipole: 1.0,
            dipole_dipole: 1.0,
            charge_quadrupole: 1.0,
            dipole_quadrupole: 1.0,
            quadrupole_quadrupole: 1.0,
        }
    }
}

impl GxtbAesEnergyTerms {
    pub fn total(self) -> Real {
        self.charge_dipole
            + self.dipole_dipole
            + self.charge_quadrupole
            + self.dipole_quadrupole
            + self.quadrupole_quadrupole
    }

    fn weighted(self, weights: GxtbAesTermWeights) -> Self {
        Self {
            charge_dipole: self.charge_dipole * weights.charge_dipole,
            dipole_dipole: self.dipole_dipole * weights.dipole_dipole,
            charge_quadrupole: self.charge_quadrupole * weights.charge_quadrupole,
            dipole_quadrupole: self.dipole_quadrupole * weights.dipole_quadrupole,
            quadrupole_quadrupole: self.quadrupole_quadrupole * weights.quadrupole_quadrupole,
        }
    }
}

impl GxtbAnisotropicElectrostatics {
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
        Self::from_reference_distances_with_dipole_response_scales(
            gxtb_aes_reference_distances_from_tables(structure)?,
            GxtbAesDampingParameters::gxtb_2025_defaults(),
            GxtbAesTermWeights::binary_parity_defaults(),
            gxtb_aes_dipole_response_scales_from_tables(structure)?,
        )
    }

    pub fn from_reference_distances(
        reference_distances: Array2<Real>,
        damping: GxtbAesDampingParameters,
        weights: GxtbAesTermWeights,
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
        damping: GxtbAesDampingParameters,
        weights: GxtbAesTermWeights,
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
            fock_weights: GxtbAesTermWeights::binary_parity_fock_defaults(),
            dipole_response_scale,
        })
    }

    pub fn term_weights(&self) -> GxtbAesTermWeights {
        self.energy_weights
    }

    pub fn fock_term_weights(&self) -> GxtbAesTermWeights {
        self.fock_weights
    }

    /// Fock branches whose full SI Eq. 116 derivatives exist in Rust but whose
    /// default binary-parity contribution is an explicit zero multiplier.
    pub fn inactive_fock_terms() -> &'static [GxtbAesInactiveFockTerm] {
        &GXTB_AES_INACTIVE_FOCK_TERMS
    }

    pub fn damping_parameters(&self) -> GxtbAesDampingParameters {
        self.damping
    }

    pub fn reference_distances(&self) -> &Array2<Real> {
        &self.reference_distances
    }

    pub fn dipole_response_scales(&self) -> &[Real] {
        &self.dipole_response_scale
    }

    pub fn with_term_weights(mut self, weights: GxtbAesTermWeights) -> Result<Self> {
        validate_term_weights(weights)?;
        self.energy_weights = weights;
        Ok(self)
    }

    pub fn with_fock_term_weights(mut self, weights: GxtbAesTermWeights) -> Result<Self> {
        validate_term_weights(weights)?;
        self.fock_weights = weights;
        Ok(self)
    }

    pub fn with_dipole_response_scales(mut self, scales: Vec<Real>) -> Result<Self> {
        validate_dipole_response_scales(self.reference_distances.nrows(), &scales)?;
        self.dipole_response_scale = scales;
        Ok(self)
    }

    /// Raw SI Eq. 116 terms before production multipliers are applied.
    pub fn paper_energy_terms(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<GxtbAesEnergyTerms> {
        validate_finite_structure(structure)?;
        let nat = self.validated_natoms(structure, charges, dipoles, quadrupoles)?;
        let mut terms = GxtbAesEnergyTerms::default();
        if nat == 0 {
            return Ok(terms);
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
                    let pair_terms = aes_pair_paper_terms(
                        pair,
                        charges[iat],
                        charges[jat],
                        dipole_at(dipoles, iat),
                        dipole_at(dipoles, jat),
                        quadrupole_at(quadrupoles, iat),
                        quadrupole_at(quadrupoles, jat),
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
    }

    /// Production-weighted SI Eq. 116 terms.
    pub fn energy_terms(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<GxtbAesEnergyTerms> {
        Ok(self
            .paper_energy_terms(structure, charges, dipoles, quadrupoles)?
            .weighted(self.energy_weights))
    }

    pub fn energy(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<Real> {
        Ok(self
            .energy_terms(structure, charges, dipoles, quadrupoles)?
            .total())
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
            return Ok(());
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
        )
    }

    /// Accumulate the released-binary `xtb_aespot_mp_setvsdq_` buffers.
    ///
    /// The SCF loop materializes global-origin `V^S`, `V^D`, and `V^Q` AES
    /// descriptor buffers and lets `addanisotropich1_` insert them into the AO
    /// Fock matrix. This is distinct from differentiating the atom-centered
    /// multipole energy with respect to CAMM moments.
    ///
    /// The active g-xTB Fock scope is the q-μ, μ-μ, and q-Θ block. The paper
    /// μ-Θ/Θ-Θ scalar energy remains available in `energy_terms`, while the
    /// current released binary does not pass μ-Θ/Θ-Θ Fock buffers through
    /// `setvsdq_`.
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
    ) -> Result<()> {
        validate_finite_structure(structure)?;
        if ispin >= potential.nspin {
            return Ok(());
        }
        let nat = self
            .validated_natoms(structure, charges, dipoles, quadrupoles)?
            .min(potential.nat);
        let translations =
            aes_lattice_translations(structure, GXTB_AES_PERIODIC_TRANSLATION_CUTOFF)?;
        for iat in 0..nat {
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
                    let pair =
                        self.pair_geometry_with_translation(structure, iat, jat, translation)?;
                    let fock_weights = if iat == jat {
                        scale_aes_weights(self.fock_weights, 0.5)
                    } else {
                        self.fock_weights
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
                            potential,
                            fock_weights,
                            ispin,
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
                            potential,
                            fock_weights,
                            self.dipole_response_scale[iat],
                            self.dipole_response_scale[jat],
                            ispin,
                            iat,
                            jat,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn validated_natoms(
        &self,
        structure: &Structure,
        charges: &[Real],
        dipoles: &Array2<Real>,
        quadrupoles: &Array2<Real>,
    ) -> Result<usize> {
        if dipoles.nrows() < 3 {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES dipoles must have at least 3 rows, got {}",
                dipoles.nrows()
            )));
        }
        if quadrupoles.nrows() < 6 {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES quadrupoles must have at least 6 rows, got {}",
                quadrupoles.nrows()
            )));
        }
        Ok(structure
            .natoms
            .min(charges.len())
            .min(dipoles.ncols())
            .min(quadrupoles.ncols())
            .min(self.reference_distances.nrows())
            .min(self.dipole_response_scale.len()))
    }

    fn pair_geometry_with_translation(
        &self,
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
        let reference_distance = self.reference_distances[[iat, jat]];
        let damping = self.damping.damping_values(distance, reference_distance);
        Ok(AesPair {
            vec,
            distance,
            reference_distance,
            r2,
            damping,
        })
    }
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
            let pair_radius = gxtb_aes_vdw_pair_radius(zi, zj)?;
            let reference_distance = pair_radius * arithmetic_average(si, sj);
            reference_distances[[iat, jat]] = reference_distance;
            reference_distances[[jat, iat]] = reference_distance;
        }
    }
    Ok(reference_distances)
}

/// Materialize the side-wise dipole-potential response scale used by the
/// closed-binary AES Fock path.
///
/// The xTB binary materializes the all-element `pa_aes_dip_scale` descriptor
/// when building the multipole Coulomb object for SI Eq. 116/117. The response
/// producer applies the affine table transform pinned by the recovered water
/// cycle-1 H/O `vdp` boundary, so every supported element uses the extracted
/// table instead of the earlier neutral placeholder.
pub fn gxtb_aes_dipole_response_scales_from_tables(structure: &Structure) -> Result<Vec<Real>> {
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES dipole response scales need {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }
    let mut scales = Vec::with_capacity(structure.natoms);
    for element in &structure.elements {
        scales.push(gxtb_aes_dipole_response_scale(
            element.atomic_number() as usize
        )?);
    }
    Ok(scales)
}

pub fn gxtb_aes_dipole_response_scale(atomic_number: usize) -> Result<Real> {
    if atomic_number == 0 || atomic_number > gxtb_xtb_param_data::AES_DIPOLE_SCALE.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB AES dipole response scale missing for Z={atomic_number}"
        )));
    }
    let table_value = gxtb_xtb_param_data::AES_DIPOLE_SCALE[atomic_number - 1];
    let scale = gxtb_aes_dipole_response_scale_from_table_value(table_value);
    if scale.is_finite() {
        Ok(scale)
    } else {
        Err(Error::InvalidInput(format!(
            "g-xTB AES dipole response scale is non-finite for Z={atomic_number}"
        )))
    }
}

pub fn gxtb_aes_dipole_response_scale_from_table_value(table_value: Real) -> Real {
    GXTB_AES_DIPOLE_RESPONSE_TABLE_TO_SCALE_SLOPE * table_value
        + GXTB_AES_DIPOLE_RESPONSE_TABLE_TO_SCALE_INTERCEPT
}

#[derive(Debug, Clone, Copy)]
struct AesPair {
    vec: [Real; 3],
    distance: Real,
    reference_distance: Real,
    r2: Real,
    damping: GxtbAesDampingValues,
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

fn aes_pair_paper_terms(
    pair: AesPair,
    qi: Real,
    qj: Real,
    mui: [Real; 3],
    muj: [Real; 3],
    theta_i: [Real; 6],
    theta_j: [Real; 6],
) -> GxtbAesEnergyTerms {
    let r = pair.distance;
    let r3 = r * pair.r2;
    let r5 = r3 * pair.r2;
    let r7 = r5 * pair.r2;
    let r9 = r7 * pair.r2;
    let r_mui = dot3(pair.vec, mui);
    let r_muj = dot3(pair.vec, muj);
    let ti_rr = quadrupole_scalar(theta_i, pair.vec);
    let tj_rr = quadrupole_scalar(theta_j, pair.vec);
    let ti_r = quadrupole_vector_contract(theta_i, pair.vec);
    let tj_r = quadrupole_vector_contract(theta_j, pair.vec);
    let ti_muj = dot3(ti_r, muj);
    let tj_mui = dot3(tj_r, mui);
    let ti_tj_rr = dot3(ti_r, tj_r);
    let ti_tj_trace = quadrupole_trace_product(theta_i, theta_j);

    let charge_dipole = pair.damping.f3 * (qj * r_mui - qi * r_muj) / r3;
    let dipole_dipole = pair.damping.f5 * (pair.r2 * dot3(mui, muj) - 3.0 * r_mui * r_muj) / r5;
    let charge_quadrupole = pair.damping.f5 * (qj * ti_rr + qi * tj_rr) / r5;
    let dq_i = 5.0 * ti_rr * r_muj - 2.0 * ti_muj * pair.r2;
    let dq_j = 5.0 * r_mui * tj_rr - 2.0 * tj_mui * pair.r2;
    let dipole_quadrupole = -pair.damping.f7 * (dq_i - dq_j) / r7;
    let quadrupole_quadrupole = pair.damping.f9
        * (35.0 * ti_rr * tj_rr - 20.0 * ti_tj_rr * pair.r2
            + 3.0 * ti_tj_trace * pair.r2 * pair.r2)
        / (3.0 * r9);

    GxtbAesEnergyTerms {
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
    weights: GxtbAesTermWeights,
    damping: GxtbAesDampingParameters,
) -> [Real; 3] {
    aes_pair_weighted_dual_energy(pair, qi, qj, mui, muj, theta_i, theta_j, weights, damping)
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
    weights: GxtbAesTermWeights,
    damping: GxtbAesDampingParameters,
) -> Dual3 {
    let rvec = [
        Dual3::variable(pair.vec[0], 0),
        Dual3::variable(pair.vec[1], 1),
        Dual3::variable(pair.vec[2], 2),
    ];
    let r2 = dot3_dual_dual(rvec, rvec);
    let r = r2.sqrt();
    let r3 = r * r2;
    let r5 = r3 * r2;
    let r7 = r5 * r2;
    let r9 = r7 * r2;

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

    let r_mui = dot3_dual_real(rvec, mui);
    let r_muj = dot3_dual_real(rvec, muj);
    let ti_rr = quadrupole_scalar_dual(theta_i, rvec);
    let tj_rr = quadrupole_scalar_dual(theta_j, rvec);
    let ti_r = quadrupole_vector_contract_dual(theta_i, rvec);
    let tj_r = quadrupole_vector_contract_dual(theta_j, rvec);
    let ti_muj = dot3_dual_real(ti_r, muj);
    let tj_mui = dot3_dual_real(tj_r, mui);
    let ti_tj_rr = dot3_dual_dual(ti_r, tj_r);
    let ti_tj_trace = quadrupole_trace_product(theta_i, theta_j);
    let r4 = r2 * r2;

    let charge_dipole = f3 * (qj * r_mui - qi * r_muj) / r3 * weights.charge_dipole;
    let dipole_dipole =
        f5 * (r2 * dot3(mui, muj) - 3.0 * r_mui * r_muj) / r5 * weights.dipole_dipole;
    let charge_quadrupole = f5 * (qj * ti_rr + qi * tj_rr) / r5 * weights.charge_quadrupole;
    let dq_i = 5.0 * ti_rr * r_muj - 2.0 * ti_muj * r2;
    let dq_j = 5.0 * r_mui * tj_rr - 2.0 * tj_mui * r2;
    let dipole_quadrupole = -f7 * (dq_i - dq_j) / r7 * weights.dipole_quadrupole;
    let quadrupole_quadrupole =
        f9 * (35.0 * ti_rr * tj_rr - 20.0 * ti_tj_rr * r2 + 3.0 * ti_tj_trace * r4) / (3.0 * r9)
            * weights.quadrupole_quadrupole;

    charge_dipole + dipole_dipole + charge_quadrupole + dipole_quadrupole + quadrupole_quadrupole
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

fn dot3_dual_real(lhs: [Dual3; 3], rhs: [Real; 3]) -> Dual3 {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}

fn dot3_dual_dual(lhs: [Dual3; 3], rhs: [Dual3; 3]) -> Dual3 {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}

fn quadrupole_vector_contract_dual(q: [Real; 6], v: [Dual3; 3]) -> [Dual3; 3] {
    [
        q[0] * v[0] + q[1] * v[1] + q[3] * v[2],
        q[1] * v[0] + q[2] * v[1] + q[4] * v[2],
        q[3] * v[0] + q[4] * v[1] + q[5] * v[2],
    ]
}

fn quadrupole_scalar_dual(q: [Real; 6], v: [Dual3; 3]) -> Dual3 {
    let qv = quadrupole_vector_contract_dual(q, v);
    dot3_dual_dual(v, qv)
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

/// Recovered default producer for the binary `xtb_aespot_mp_setvsdq_` source.
///
/// `addanisotropich1_` consumes global-origin `V^S`, `V^D`, and `V^Q` buffers
/// through the half-sum AO-pair operator. Therefore the producer must use the
/// global-origin rearrangement of the AES potential (GFN2 SI Eqs. 23--25), not
/// atom-centered derivatives with respect to CAMM descriptors. g-xTB retains
/// only q-μ, μ-μ, and q-Θ in the Fock path; μ-Θ and Θ-Θ are scalar-only in the
/// released implementation.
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
    fock_weights: GxtbAesTermWeights,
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
    fock_weights: GxtbAesTermWeights,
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
        let mapped = SETVSDQ_SHAPE_TO_BINARY_QPAT_INDEX[component];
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
    fock_weights: GxtbAesTermWeights,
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

    potential.vat[[iat, ispin]] -= sd * r_muj;
    potential.vat[[jat, ispin]] += sd * r_mui;
    for axis in 0..3 {
        potential.vdp[[axis, iat, ispin]] += dipole_response_i * sd * qj * pair.vec[axis];
        potential.vdp[[axis, jat, ispin]] -= dipole_response_j * sd * qi * pair.vec[axis];
        potential.vdp[[axis, iat, ispin]] +=
            dipole_response_i * dd * (pair.r2 * muj[axis] - 3.0 * r_muj * pair.vec[axis]);
        potential.vdp[[axis, jat, ispin]] +=
            dipole_response_j * dd * (pair.r2 * mui[axis] - 3.0 * r_mui * pair.vec[axis]);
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
    let r4 = pair.r2 * pair.r2;
    for component in 0..6 {
        let mapped = FORTRAN_TO_INTERNAL_QPAT_INDEX[component];
        let dq_i_shape =
            5.0 * r_muj * scalar_shape[component] - 2.0 * pair.r2 * ti_muj_shape[component];
        let dq_j_shape =
            5.0 * r_mui * scalar_shape[component] - 2.0 * pair.r2 * tj_mui_shape[component];
        potential.vqp[[mapped, iat, ispin]] -= dq * dq_i_shape;
        potential.vqp[[mapped, jat, ispin]] += dq * dq_j_shape;

        let qq_i_shape = 35.0 * scalar_shape[component] * tj_rr
            - 20.0 * pair.r2 * ti_tj_rr_shape_i[component]
            + 3.0 * r4 * trace_shape_i[component];
        let qq_j_shape = 35.0 * ti_rr * scalar_shape[component]
            - 20.0 * pair.r2 * ti_tj_rr_shape_j[component]
            + 3.0 * r4 * trace_shape_j[component];
        potential.vqp[[mapped, iat, ispin]] += qq * qq_i_shape;
        potential.vqp[[mapped, jat, ispin]] += qq * qq_j_shape;
    }
}

fn scale_aes_weights(weights: GxtbAesTermWeights, scale: Real) -> GxtbAesTermWeights {
    GxtbAesTermWeights {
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

fn aes_damping_value(k: Real, ks: Real, distance: Real, reference_distance: Real) -> Real {
    0.5 * k * (1.0 - libm::erf(-ks * (distance - reference_distance)))
}

fn validate_damping_parameters(parameters: GxtbAesDampingParameters) -> Result<()> {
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

fn validate_term_weights(weights: GxtbAesTermWeights) -> Result<()> {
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

fn quadrupole_vector_contract(q: [Real; 6], v: [Real; 3]) -> [Real; 3] {
    [
        q[0] * v[0] + q[1] * v[1] + q[3] * v[2],
        q[1] * v[0] + q[2] * v[1] + q[4] * v[2],
        q[3] * v[0] + q[4] * v[1] + q[5] * v[2],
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

fn quadrupole_trace_product(lhs: [Real; 6], rhs: [Real; 6]) -> Real {
    lhs[0] * rhs[0]
        + lhs[2] * rhs[2]
        + lhs[5] * rhs[5]
        + 2.0 * (lhs[1] * rhs[1] + lhs[3] * rhs[3] + lhs[4] * rhs[4])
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

fn dot3(lhs: [Real; 3], rhs: [Real; 3]) -> Real {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}

fn arithmetic_average(lhs: Real, rhs: Real) -> Real {
    0.5 * (lhs + rhs)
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

fn gxtb_aes_vdw_pair_radius(zi: usize, zj: usize) -> Result<Real> {
    let index = gxtb_aes_vdw_pair_table_index(zi, zj).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB AES vdW pair radius is not tabulated for atomic numbers {zi} and {zj}"
        ))
    })?;
    gxtb_param_data::VDW_RAD_PAIR
        .get(index)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB AES vdW pair radius table index {index} is out of bounds"
            ))
        })
}

fn gxtb_aes_vdw_pair_table_index(zi: usize, zj: usize) -> Option<usize> {
    if zi == 0 || zj == 0 || zi > gxtb_param_data::MAX_ELEM || zj > gxtb_param_data::MAX_ELEM {
        return None;
    }
    let (large, small) = if zi > zj { (zi, zj) } else { (zj, zi) };
    Some(small + large * (large - 1) / 2 - 1)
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
        let params = GxtbAesDampingParameters::gxtb_2025_defaults();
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
        let coords = [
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
        let weights = GxtbAesTermWeights {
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
                    damping: GxtbAesDampingValues {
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
        let model = GxtbAnisotropicElectrostatics::from_reference_distances(
            reference_distances,
            GxtbAesDampingParameters::gxtb_2025_defaults(),
            GxtbAesTermWeights::binary_parity_defaults(),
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
            damping: GxtbAesDampingValues,
            weights: GxtbAesTermWeights,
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
                let mapped = SETVSDQ_SHAPE_TO_BINARY_QPAT_INDEX[component];
                vqp[target_atom][mapped] -= source_charge
                    * qtheta
                    * (1.5 * scalar_shape[component] - 0.5 * r2 * trace_shape[component]);
            }
        }

        let ri = [0.3, -0.2, 0.5];
        let rj = [1.7, 0.4, -0.1];
        let rij = [rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]];
        let distance = dot3(rij, rij).sqrt();
        let damping = GxtbAesDampingParameters::gxtb_2025_defaults().damping_values(distance, 1.1);
        let weights = GxtbAesTermWeights::binary_parity_defaults();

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
    fn aes_dipole_response_scale_uses_all_element_table_transform() {
        assert_close(
            gxtb_aes_dipole_response_scale(1).unwrap(),
            GXTB_AES_BINARY_DIPOLE_RESPONSE_SCALE_H,
            1.0e-15,
        );
        assert_close(
            gxtb_aes_dipole_response_scale(8).unwrap(),
            GXTB_AES_BINARY_DIPOLE_RESPONSE_SCALE_O,
            1.0e-15,
        );

        let carbon = gxtb_aes_dipole_response_scale(6).unwrap();
        assert_close(carbon, 1.123_197_644_082_483_2, 1.0e-15);
        assert!(
            (carbon - 1.0).abs() > 1.0e-12,
            "non-H/O AES response scales must come from the all-element table, not a neutral placeholder"
        );

        let fluorine = gxtb_aes_dipole_response_scale(9).unwrap();
        assert_close(fluorine, -1.504_912_742_678_822, 1.0e-15);
        for atomic_number in 1..=gxtb_xtb_param_data::MAX_ELEM {
            assert!(
                gxtb_aes_dipole_response_scale(atomic_number)
                    .unwrap()
                    .is_finite(),
                "AES dipole response transform produced a non-finite value for Z={atomic_number}"
            );
        }
    }

    #[test]
    fn default_energy_keeps_full_eq_116_while_fock_weights_disable_higher_terms() {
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

        let model = GxtbAnisotropicElectrostatics::from_reference_distances(
            reference_distances.clone(),
            GxtbAesDampingParameters::gxtb_2025_defaults(),
            GxtbAesTermWeights::binary_parity_defaults(),
        )
        .unwrap();
        let full_model = GxtbAnisotropicElectrostatics::from_reference_distances(
            reference_distances,
            GxtbAesDampingParameters::gxtb_2025_defaults(),
            GxtbAesTermWeights::all_paper_terms(),
        )
        .unwrap();

        let paper_terms = model
            .paper_energy_terms(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        assert!(paper_terms.dipole_quadrupole.abs() > 1.0e-12);
        assert!(paper_terms.quadrupole_quadrupole.abs() > 1.0e-12);

        let parity_terms = model
            .energy_terms(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        assert_close(parity_terms.total(), paper_terms.total(), 1.0e-14);
        assert_close(
            model.fock_term_weights().dipole_quadrupole,
            GXTB_AES_EQ116_BINARY_INACTIVE_DIPOLE_QUADRUPOLE_FOCK_SCALE,
            1.0e-15,
        );
        assert_close(
            model.fock_term_weights().quadrupole_quadrupole,
            GXTB_AES_EQ116_BINARY_INACTIVE_QUADRUPOLE_QUADRUPOLE_FOCK_SCALE,
            1.0e-15,
        );

        let full_terms = full_model
            .energy_terms(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        assert_close(full_terms.total(), paper_terms.total(), 1.0e-14);
    }

    #[test]
    fn periodic_aes_central_image_replays_finite_terms_and_small_cell_adds_images() {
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
        let model = GxtbAnisotropicElectrostatics::from_reference_distances(
            reference_distances,
            GxtbAesDampingParameters::gxtb_2025_defaults(),
            GxtbAesTermWeights::all_paper_terms(),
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

        let finite = model
            .energy_terms(&finite_structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        let central = model
            .energy_terms(&central_pbc, &charges, &dipoles, &quadrupoles)
            .unwrap();
        assert_close(central.total(), finite.total(), 1.0e-14);

        let image = model
            .energy_terms(&image_pbc, &charges, &dipoles, &quadrupoles)
            .unwrap();
        assert!(
            (image.total() - finite.total()).abs() > 1.0e-12,
            "periodic AES image terms should modify the central-cell finite energy"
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
        let expected_rows = crate::cutoff::bounded_lattice_translations_for_cutoff(&structure, 5.0)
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
    fn inactive_aes_fock_terms_expose_zero_scaled_eq_116_branches() {
        let inactive_terms = GxtbAnisotropicElectrostatics::inactive_fock_terms();

        assert_eq!(inactive_terms.len(), 2);
        assert_eq!(inactive_terms[0].name, "aes_eq116_dipole_quadrupole_fock");
        assert_eq!(inactive_terms[0].equation, "g-xTB SI Eq. 116");
        assert_close(
            inactive_terms[0].scale,
            GXTB_AES_EQ116_BINARY_INACTIVE_DIPOLE_QUADRUPOLE_FOCK_SCALE,
            0.0,
        );
        assert!(
            inactive_terms[0].reason.contains("binary parity"),
            "inactive AES DQ reason should identify binary parity"
        );

        assert_eq!(
            inactive_terms[1].name,
            "aes_eq116_quadrupole_quadrupole_fock"
        );
        assert_eq!(inactive_terms[1].equation, "g-xTB SI Eq. 116");
        assert_close(
            inactive_terms[1].scale,
            GXTB_AES_EQ116_BINARY_INACTIVE_QUADRUPOLE_QUADRUPOLE_FOCK_SCALE,
            0.0,
        );
        assert!(
            inactive_terms[1].reason.contains("zero multiplier"),
            "inactive AES QQ reason should identify the zero multiplier"
        );
    }

    fn shifted_structure(
        structure: &Structure,
        atom: usize,
        axis: usize,
        displacement: Real,
    ) -> Structure {
        let mut shifted = structure.clone();
        match axis {
            0 => shifted.positions[atom].x += displacement,
            1 => shifted.positions[atom].y += displacement,
            2 => shifted.positions[atom].z += displacement,
            _ => unreachable!("axis must be cartesian"),
        }
        shifted
    }

    fn assert_aes_fixed_moment_gradient_matches_central_difference(
        weights: GxtbAesTermWeights,
        tolerance: Real,
    ) {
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
        let model = GxtbAnisotropicElectrostatics::from_reference_distances(
            reference_distances,
            GxtbAesDampingParameters::gxtb_2025_defaults(),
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

        let step = 1.0e-6;
        let energy = |test_structure: &Structure| -> Real {
            model
                .energy(test_structure, &charges, &dipoles, &quadrupoles)
                .unwrap()
        };
        let mut max_error: Real = 0.0;
        for atom in 0..structure.natoms {
            for axis in 0..3 {
                let plus = shifted_structure(&structure, atom, axis, step);
                let minus = shifted_structure(&structure, atom, axis, -step);
                let expected = (energy(&plus) - energy(&minus)) / (2.0 * step);
                let error = (gradient[[atom, axis]] - expected).abs();
                max_error = max_error.max(error);
                assert!(
                    error <= tolerance,
                    "AES fixed-moment gradient mismatch atom={atom} axis={axis}: analytic={:.16e} finite_difference={:.16e} error={:.3e} max_error={:.3e} weights={weights:?}",
                    gradient[[atom, axis]],
                    expected,
                    error,
                    max_error
                );
            }
        }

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
    fn aes_fixed_moment_full_eq116_gradient_matches_energy_central_difference() {
        assert_aes_fixed_moment_gradient_matches_central_difference(
            GxtbAesTermWeights::all_paper_terms(),
            2.0e-8,
        );
    }

    #[test]
    fn aes_fixed_moment_component_gradients_match_energy_central_difference() {
        let components = [
            GxtbAesTermWeights {
                charge_dipole: 1.0,
                dipole_dipole: 0.0,
                charge_quadrupole: 0.0,
                dipole_quadrupole: 0.0,
                quadrupole_quadrupole: 0.0,
            },
            GxtbAesTermWeights {
                charge_dipole: 0.0,
                dipole_dipole: 1.0,
                charge_quadrupole: 0.0,
                dipole_quadrupole: 0.0,
                quadrupole_quadrupole: 0.0,
            },
            GxtbAesTermWeights {
                charge_dipole: 0.0,
                dipole_dipole: 0.0,
                charge_quadrupole: 1.0,
                dipole_quadrupole: 0.0,
                quadrupole_quadrupole: 0.0,
            },
            GxtbAesTermWeights {
                charge_dipole: 0.0,
                dipole_dipole: 0.0,
                charge_quadrupole: 0.0,
                dipole_quadrupole: 1.0,
                quadrupole_quadrupole: 0.0,
            },
            GxtbAesTermWeights {
                charge_dipole: 0.0,
                dipole_dipole: 0.0,
                charge_quadrupole: 0.0,
                dipole_quadrupole: 0.0,
                quadrupole_quadrupole: 1.0,
            },
        ];

        for weights in components {
            assert_aes_fixed_moment_gradient_matches_central_difference(weights, 4.0e-8);
        }
    }

    #[test]
    fn legacy_moment_derivative_audit_path_matches_full_eq_116_finite_difference_when_enabled() {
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
        let high_order_weights = GxtbAesTermWeights {
            charge_dipole: 0.0,
            dipole_dipole: 0.0,
            charge_quadrupole: 0.0,
            dipole_quadrupole: 1.0,
            quadrupole_quadrupole: 1.0,
        };
        let model = GxtbAnisotropicElectrostatics::from_reference_distances(
            reference_distances,
            GxtbAesDampingParameters::gxtb_2025_defaults(),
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

        let energy = |test_dipoles: &Array2<Real>, test_quadrupoles: &Array2<Real>| -> Real {
            model
                .energy_terms(&structure, &charges, test_dipoles, test_quadrupoles)
                .unwrap()
                .total()
        };
        let step = 1.0e-6;
        for atom in 0..2 {
            for axis in 0..3 {
                let mut plus = dipoles.clone();
                let mut minus = dipoles.clone();
                plus[[axis, atom]] += step;
                minus[[axis, atom]] -= step;
                let expected =
                    (energy(&plus, &quadrupoles) - energy(&minus, &quadrupoles)) / (2.0 * step);
                assert_close(potential.vdp[[axis, atom, 0]], expected, 1.0e-8);
            }

            for component in 0..6 {
                let mut plus = quadrupoles.clone();
                let mut minus = quadrupoles.clone();
                plus[[component, atom]] += step;
                minus[[component, atom]] -= step;
                let expected = (energy(&dipoles, &plus) - energy(&dipoles, &minus)) / (2.0 * step);
                let mapped = FORTRAN_TO_INTERNAL_QPAT_INDEX[component];
                assert_close(potential.vqp[[mapped, atom, 0]], expected, 1.0e-8);
            }
        }

        assert_close(potential.vat[[0, 0]], 0.0, 1.0e-15);
        assert_close(potential.vat[[1, 0]], 0.0, 1.0e-15);
    }
}
