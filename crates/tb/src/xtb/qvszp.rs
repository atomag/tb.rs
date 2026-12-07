// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! q-vSZP pre-SCF helpers for g-xTB.
//!
//! q-vSZP basis parsing, coefficient scaling, and finite coordination numbers
//! are source-backed by `ref/qvSZP`.  g-xTB uses the same effective-charge
//! descriptor shape in the main paper Eq. 11 / SI Eq. 28: a charge/quadratic
//! term, a square-root CN term, and a CN-charge cross term. Rendered SI Eq. 28
//! prints the quadratic piece as `q + k1*q^2`, while `ref/qvSZP` and the closed
//! g-xTB helper use the standalone q-vSZP sign convention `q - k1*q^2` plus a
//! guarded square-root term. Keep that source/binary detail local to the
//! effective-charge helper.

use crate::basis::r#type::{BasisSet, Cgto};
use crate::error::{Error, Result};
use crate::integral::overlap::overlap_cgto;
use crate::xtb::{gxtb_xtb_param_data, qvszp_basis_data, qvszp_ncoord_data, qvszp_param_data};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3, ArrayView2};

mod curvature;
pub use curvature::{
    descriptor_response, molecular_descriptor_response, MolecularDescriptorResponse,
};
pub(crate) use curvature::{contracted_descriptor_response, first_descriptor_response, NuclearDescriptorResponse};
mod metric;
pub use metric::{cartesian_metric_response, MolecularMetricResponse};
pub(crate) use metric::{
    metric_and_populations, molecular_metric_curvature, nuclear_shells,
    AtomicChargeDerivatives, MetricProductSupport, MetricTangents, MolecularBasisDerivatives,
    NuclearMetricResponse,
};
#[cfg(test)]
pub(crate) use metric::molecular_shell_derivatives;

/// Closed/source q-vSZP guarded square-root shift for the CN term.
pub const QVSZP_EFFECTIVE_CHARGE_CN_SQRT_EPS: Real = 1.0e-12;
/// Shift paired with [`QVSZP_EFFECTIVE_CHARGE_CN_SQRT_EPS`] so zero CN is finite.
pub const QVSZP_EFFECTIVE_CHARGE_CN_SQRT_SHIFT: Real = 1.0e-6;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QvszpEffectiveChargeParameters {
    pub k0: Real,
    pub k1: Real,
    pub k2: Real,
    pub k3: Real,
}

/// Analytic derivatives of the g-xTB q-vSZP effective-charge descriptor.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QvszpEffectiveChargeDerivatives {
    pub charge: Real,
    pub coordination_number: Real,
    pub eeqbc_charge: Real,
}

pub use tb_gxtb::qvszp::{
    QvszpElementBasis, QvszpPrimitive, QvszpShell, QvszpStandaloneScalingParameters,
};

#[derive(Debug, Clone, PartialEq)]
pub struct QvszpBasisTable {
    pub elements: Vec<QvszpElementBasis>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QvszpAdaptedPrimitive {
    pub exponent: Real,
    pub coefficient: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QvszpAdaptedShell {
    pub angular: usize,
    pub primitives: Vec<QvszpAdaptedPrimitive>,
}

/// Runtime state passed to the g-xTB q-vSZP descriptor callback.
///
/// The q-vSZP source table stores base and charge-coefficient columns, and
/// g-xTB SI Eq. 27 defines the linear contraction update.  The closed binary
/// confirms the runtime callback materializes
/// `normalization * (base + qeff * qcoeff)`.  The derivative field is kept with
/// the state because the binary carries it next to the normalization and the H0
/// gradient path will need the same boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QvszpDescriptorState {
    pub effective_charge: Real,
    pub normalization: Real,
    pub normalization_derivative: Real,
}

impl QvszpDescriptorState {
    fn validate(self) -> Result<()> {
        if !self.effective_charge.is_finite()
            || !self.normalization.is_finite()
            || !self.normalization_derivative.is_finite()
        {
            return Err(Error::InvalidInput(
                "g-xTB q-vSZP descriptor state contains a non-finite value".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct QvszpDescriptorPrimitive {
    pub exponent: Real,
    pub base_coefficient: Real,
    pub charge_coefficient: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QvszpShellDescriptor {
    pub angular: usize,
    pub primitives: Vec<QvszpDescriptorPrimitive>,
}

impl QvszpShellDescriptor {
    pub fn normalization_state(&self, effective_charge: Real) -> Result<QvszpDescriptorState> {
        let unit_state = QvszpDescriptorState {
            effective_charge,
            normalization: 1.0,
            normalization_derivative: 0.0,
        };
        let cgto = self.materialized_cgto(unit_state)?;
        let overlap = overlap_cgto(&cgto, &cgto, 0.0, &[0.0, 0.0, 0.0], 1.0e12);
        let self_overlap = overlap[[0, 0]];
        if self_overlap <= 0.0 || !self_overlap.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP descriptor normalization produced invalid self-overlap {self_overlap}"
            )));
        }

        let derivative_cgto = Cgto {
            angular: self.angular,
            nprim: self.primitives.len(),
            exponents: self
                .primitives
                .iter()
                .map(|primitive| primitive.exponent)
                .collect(),
            coefficients: self
                .primitives
                .iter()
                .map(|primitive| primitive.charge_coefficient)
                .collect(),
            gamma: 0.0,
        };
        let derivative_overlap =
            2.0 * overlap_cgto(&derivative_cgto, &cgto, 0.0, &[0.0, 0.0, 0.0], 1.0e12)[[0, 0]];
        if !derivative_overlap.is_finite() {
            return Err(Error::InvalidInput(
                "g-xTB q-vSZP descriptor normalization derivative is non-finite".to_string(),
            ));
        }

        Ok(QvszpDescriptorState {
            effective_charge,
            normalization: 1.0 / self_overlap.sqrt(),
            normalization_derivative: -0.5 * derivative_overlap / self_overlap.powf(1.5),
        })
    }

    pub fn materialized_coefficients(&self, state: QvszpDescriptorState) -> Result<Array1<Real>> {
        state.validate()?;
        let base = self
            .primitives
            .iter()
            .map(|primitive| primitive.base_coefficient)
            .collect::<Vec<_>>();
        let qcoeff = self
            .primitives
            .iter()
            .map(|primitive| primitive.charge_coefficient)
            .collect::<Vec<_>>();
        qvszp_gxtb_contraction_coefficients(
            &base,
            &qcoeff,
            state.effective_charge,
            state.normalization,
        )
    }

    /// Derivative of the materialized primitive coefficients with respect to `q_eff`.
    ///
    /// SI Eq. 27 makes the primitive coefficients linear in `q_eff`, but the
    /// descriptor callback normalizes the contracted shell after the update.
    /// Consequently the response has the two terms
    /// `dN/dq_eff * (c0 + q_eff c1) + N * c1`.
    pub fn materialized_coefficient_derivatives(
        &self,
        state: QvszpDescriptorState,
    ) -> Result<Array1<Real>> {
        state.validate()?;
        let mut derivatives = Array1::zeros(self.primitives.len());
        for (idx, primitive) in self.primitives.iter().enumerate() {
            if !primitive.base_coefficient.is_finite() || !primitive.charge_coefficient.is_finite()
            {
                return Err(Error::InvalidInput(format!(
                    "g-xTB q-vSZP coefficient derivative primitive {idx} contains a non-finite input"
                )));
            }
            derivatives[idx] = state.normalization_derivative
                * (primitive.base_coefficient
                    + state.effective_charge * primitive.charge_coefficient)
                + state.normalization * primitive.charge_coefficient;
        }
        Ok(derivatives)
    }

    pub fn materialized_shell(&self, state: QvszpDescriptorState) -> Result<QvszpAdaptedShell> {
        let coefficients = self.materialized_coefficients(state)?;
        Ok(QvszpAdaptedShell {
            angular: self.angular,
            primitives: self
                .primitives
                .iter()
                .zip(coefficients.iter())
                .map(|(primitive, &coefficient)| QvszpAdaptedPrimitive {
                    exponent: primitive.exponent,
                    coefficient,
                })
                .collect(),
        })
    }

    fn shell_and_tangent(&self, charge: Real) -> Result<([Cgto; 2], QvszpDescriptorState)> {
        let state = self.normalization_state(charge)?;
        let shell = self.materialized_cgto(state)?;
        let first = Cgto {
            coefficients: self.materialized_coefficient_derivatives(state)?.to_vec(),
            ..shell.clone()
        };
        Ok(([shell, first], state))
    }

    /// Return a normalized shell and its first two derivatives in effective charge.
    ///
    /// SI Eq. 27 fixes the primitive exponents and makes the unnormalized
    /// contraction affine. For v = N(c0 + q c1), the component of v'' along
    /// v' is 2 N'/N. Twice differentiating <v,v> = 1 fixes the other component.
    pub fn normalized_charge_response(&self, charge: Real) -> Result<[Cgto; 3]> {
        let ([shell, first], state) = self.shell_and_tangent(charge)?;
        let norm = overlap_cgto(&first, &first, 0., &[0.; 3], 1e12)[[0, 0]];
        let factor = 2. * state.normalization_derivative / state.normalization;
        let coefficients: Vec<_> = first
            .coefficients
            .iter()
            .zip(&shell.coefficients)
            .map(|(d, v)| factor * d - norm * v)
            .collect();
        if coefficients.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numerical(
                "nonfinite q-vSZP coefficient curvature".into(),
            ));
        }
        let second = Cgto {
            coefficients,
            ..shell.clone()
        };
        Ok([shell, first, second])
    }

    pub fn materialized_cgto(&self, state: QvszpDescriptorState) -> Result<Cgto> {
        Ok(adapted_shell_to_cgto(self.materialized_shell(state)?))
    }
}

impl QvszpBasisTable {
    pub fn element(&self, atomic_number: usize) -> Option<&QvszpElementBasis> {
        self.elements
            .iter()
            .find(|element| element.atomic_number == atomic_number)
    }

    pub fn adapted_element_shells(
        &self,
        atomic_number: usize,
        charge: Real,
        coordination_number: Real,
    ) -> Result<Vec<QvszpAdaptedShell>> {
        if !charge.is_finite() || !coordination_number.is_finite() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP basis update for atomic number {atomic_number} received non-finite charge or CN"
            )));
        }
        if coordination_number < 0.0 {
            return Err(Error::InvalidInput(format!(
                "q-vSZP basis update for atomic number {atomic_number} received negative CN {coordination_number}"
            )));
        }

        let element = self.element(atomic_number).ok_or_else(|| {
            Error::InvalidInput(format!(
                "q-vSZP basis table does not contain atomic number {atomic_number}"
            ))
        })?;
        let scaling = qvszp_standalone_scaling_factor(charge, coordination_number, element.scaling);

        Ok(element
            .shells
            .iter()
            .map(|shell| QvszpAdaptedShell {
                angular: shell.angular,
                primitives: shell
                    .primitives
                    .iter()
                    .map(|primitive| QvszpAdaptedPrimitive {
                        exponent: primitive.exponent,
                        coefficient: primitive.coefficient + scaling * primitive.charge_coefficient,
                    })
                    .collect(),
            })
            .collect())
    }

    pub fn gxtb_element_shells(
        &self,
        atomic_number: usize,
        effective_charge: Real,
    ) -> Result<Vec<QvszpAdaptedShell>> {
        if !effective_charge.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP basis update for atomic number {atomic_number} received a non-finite effective charge"
            )));
        }
        let element = self.element(atomic_number).ok_or_else(|| {
            Error::InvalidInput(format!(
                "q-vSZP basis table does not contain atomic number {atomic_number}"
            ))
        })?;

        Ok(element
            .shells
            .iter()
            .map(|shell| QvszpAdaptedShell {
                angular: shell.angular,
                primitives: shell
                    .primitives
                    .iter()
                    .map(|primitive| QvszpAdaptedPrimitive {
                        exponent: primitive.exponent,
                        coefficient: primitive.coefficient
                            + effective_charge * primitive.charge_coefficient,
                    })
                    .collect(),
            })
            .collect())
    }

    pub fn gxtb_normalized_element_shells(
        &self,
        atomic_number: usize,
        effective_charge: Real,
    ) -> Result<Vec<QvszpAdaptedShell>> {
        let mut shells = self.gxtb_element_shells(atomic_number, effective_charge)?;
        normalize_adapted_shells(&mut shells)?;
        Ok(shells)
    }

    /// Materialize the normal g-xTB q-vSZP descriptor callback basis.
    ///
    /// The closed `qvszp_get_coeffs` callback computes
    /// `normalization * (base + qeff * qcoeff)` from primitive-normalized table
    /// columns. ACP `get_acp` uses this normal descriptor state, while H0 uses
    /// the H0-scaled variant below.
    pub fn gxtb_descriptor_normalized_element_shells(
        &self,
        atomic_number: usize,
        effective_charge: Real,
    ) -> Result<Vec<QvszpAdaptedShell>> {
        if !effective_charge.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP descriptor basis update for atomic number {atomic_number} received a non-finite effective charge"
            )));
        }
        self.gxtb_element_shell_descriptors(atomic_number)?
            .iter()
            .map(|descriptor| {
                let state = descriptor.normalization_state(effective_charge)?;
                descriptor.materialized_shell(state)
            })
            .collect()
    }

    pub fn gxtb_h0_element_shells(
        &self,
        atomic_number: usize,
        effective_charge: Real,
    ) -> Result<Vec<QvszpAdaptedShell>> {
        if !effective_charge.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 q-vSZP basis update for atomic number {atomic_number} received a non-finite effective charge"
            )));
        }
        let descriptors = self.gxtb_h0_element_shell_descriptors(atomic_number)?;
        let state = QvszpDescriptorState {
            effective_charge,
            normalization: 1.0,
            normalization_derivative: 0.0,
        };
        descriptors
            .iter()
            .map(|descriptor| descriptor.materialized_shell(state))
            .collect()
    }

    pub fn gxtb_h0_element_shell_descriptors(
        &self,
        atomic_number: usize,
    ) -> Result<Vec<QvszpShellDescriptor>> {
        let z0 = gxtb_qvszp_element_index(atomic_number)?;
        let element = self.element(atomic_number).ok_or_else(|| {
            Error::InvalidInput(format!(
                "q-vSZP basis table does not contain atomic number {atomic_number}"
            ))
        })?;
        let expected_shells = gxtb_xtb_param_data::NSHELL[z0];
        if element.shells.len() < expected_shells {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 q-vSZP basis for atomic number {atomic_number} needs {expected_shells} shells, got {}",
                element.shells.len()
            )));
        }

        // SI Sec. 1.2 adapts q-vSZP for H0 by removing light-element
        // polarization functions and by scaling exponents.  The extracted
        // `NSHELL`/`ps_h0_qvszp_exp_scal` tables define the production shell
        // prefix and per-shell exponent scale used by the closed binary.
        //
        // The decoded H0 `overlap_cgto` raw payload stores exponent-scaled,
        // primitive-normalized base and q-vSZP charge-coefficient columns.  The
        // x64 `qvszp_get_coeffs` callback then materializes
        // normalization * (base + qeff * qcoeff).  The remaining H0 parity gap
        // is not that callback formula; it is the exact qeff/normalization
        // state and source-block convention used before `diat_trafo`.  This
        // lowering keeps the current single-column CGTO model explicit until
        // the H0 source path can carry the binary two-column q-vSZP state.
        let exponent_scales = &gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[z0][..expected_shells];
        qvszp_element_shell_descriptors(
            element,
            expected_shells,
            exponent_scales,
            "g-xTB H0 q-vSZP",
        )
    }

    pub fn gxtb_element_shell_descriptors(
        &self,
        atomic_number: usize,
    ) -> Result<Vec<QvszpShellDescriptor>> {
        let element = self.element(atomic_number).ok_or_else(|| {
            Error::InvalidInput(format!(
                "q-vSZP basis table does not contain atomic number {atomic_number}"
            ))
        })?;
        let exponent_scales = vec![1.0; element.shells.len()];
        qvszp_element_shell_descriptors(
            element,
            element.shells.len(),
            &exponent_scales,
            "g-xTB q-vSZP",
        )
    }
}

fn qvszp_element_shell_descriptors(
    element: &QvszpElementBasis,
    shell_count: usize,
    exponent_scales: &[Real],
    label: &str,
) -> Result<Vec<QvszpShellDescriptor>> {
    if shell_count > element.shells.len() || exponent_scales.len() != shell_count {
        return Err(Error::InvalidInput(format!(
            "{label} descriptor construction for atomic number {} received inconsistent shell metadata",
            element.atomic_number
        )));
    }

    element
        .shells
        .iter()
        .take(shell_count)
        .enumerate()
        .map(|(shell_idx, shell)| {
            let exponent_scale = exponent_scales[shell_idx];
            if exponent_scale <= 0.0 || !exponent_scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "{label} descriptor for atomic number {}, shell {shell_idx} has invalid exponent scale {exponent_scale}",
                    element.atomic_number
                )));
            }
            let mut primitives = Vec::with_capacity(shell.primitives.len());
            for primitive in &shell.primitives {
                let exponent = primitive.exponent * exponent_scale;
                let normalization = qvszp_primitive_gaussian_normalization(shell.angular, exponent)?;
                primitives.push(QvszpDescriptorPrimitive {
                    exponent,
                    base_coefficient: primitive.coefficient * normalization,
                    charge_coefficient: primitive.charge_coefficient * normalization,
                });
            }
            Ok(QvszpShellDescriptor {
                angular: shell.angular,
                primitives,
            })
        })
        .collect()
}

impl QvszpBasisTable {
    pub fn gxtb_h0_normalized_element_shells(
        &self,
        atomic_number: usize,
        effective_charge: Real,
    ) -> Result<Vec<QvszpAdaptedShell>> {
        if !effective_charge.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 q-vSZP basis update for atomic number {atomic_number} received a non-finite effective charge"
            )));
        }
        self.gxtb_h0_element_shell_descriptors(atomic_number)?
            .iter()
            .map(|descriptor| {
                let state = descriptor.normalization_state(effective_charge)?;
                descriptor.materialized_shell(state)
            })
            .collect()
    }

    pub fn gxtb_basis_set(
        &self,
        structure: &Structure,
        effective_charges: &[Real],
    ) -> Result<BasisSet> {
        if structure.natoms != effective_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP basis needs {} effective charges, got {}",
                structure.natoms,
                effective_charges.len()
            )));
        }

        let atom_cgtos = per_atom_cgtos(structure, |iat, atomic_number| {
            self.gxtb_normalized_element_shells(atomic_number, effective_charges[iat])
        })?;

        Ok(BasisSet::from_atom_cgtos(structure, atom_cgtos)?)
    }

    /// Build a normal q-vSZP basis from binary descriptor callback semantics.
    ///
    /// This is distinct from `gxtb_basis_set`, which follows the open q-vSZP
    /// source normalization path. g-xTB ACP parity requires the descriptor path
    /// recovered from `qvszp_get_coeffs`.
    pub fn gxtb_descriptor_basis_set(
        &self,
        structure: &Structure,
        effective_charges: &[Real],
    ) -> Result<BasisSet> {
        if structure.natoms != effective_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP descriptor basis needs {} effective charges, got {}",
                structure.natoms,
                effective_charges.len()
            )));
        }

        let atom_cgtos = per_atom_cgtos(structure, |iat, atomic_number| {
            self.gxtb_descriptor_normalized_element_shells(atomic_number, effective_charges[iat])
        })?;

        Ok(BasisSet::from_atom_cgtos(structure, atom_cgtos)?)
    }

    pub fn gxtb_h0_basis_set(
        &self,
        structure: &Structure,
        h0_effective_charges: &[Real],
    ) -> Result<BasisSet> {
        if structure.natoms != h0_effective_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 q-vSZP basis needs {} effective charges, got {}",
                structure.natoms,
                h0_effective_charges.len()
            )));
        }

        let atom_cgtos = per_atom_cgtos(structure, |iat, atomic_number| {
            self.gxtb_h0_normalized_element_shells(atomic_number, h0_effective_charges[iat])
        })?;

        Ok(BasisSet::from_atom_cgtos(structure, atom_cgtos)?)
    }

    pub fn gxtb_basis_set_from_state(
        &self,
        structure: &Structure,
        charges: &[Real],
        coordination_numbers: &[Real],
        eeqbc_charges: &[Real],
        effective_charge_parameters: &[QvszpEffectiveChargeParameters],
    ) -> Result<BasisSet> {
        let atomic_numbers = structure
            .elements
            .iter()
            .map(|element| element.atomic_number() as usize)
            .collect::<Vec<_>>();
        let effective_charges = qvszp_effective_charges(
            &atomic_numbers,
            charges,
            coordination_numbers,
            eeqbc_charges,
            effective_charge_parameters,
        )?;
        self.gxtb_basis_set(
            structure,
            effective_charges.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB q-vSZP effective charges are not contiguous".to_string())
            })?,
        )
    }
}

fn adapted_shells_to_cgtos(shells: Vec<QvszpAdaptedShell>) -> Vec<Cgto> {
    shells.into_iter().map(adapted_shell_to_cgto).collect()
}

/// CGTOs of every atom from `shells(iat, atomic_number)`, built on fixed atom
/// chunks of the TB_THREADS cohort and returned in atom order. Atoms are
/// independent, so the result does not depend on the worker count.
fn per_atom_cgtos<F>(structure: &Structure, shells: F) -> Result<Vec<Vec<Cgto>>>
where
    F: Fn(usize, usize) -> Result<Vec<QvszpAdaptedShell>> + Sync,
{
    const ATOM_CHUNKS: usize = 64;
    let natoms = structure.natoms;
    let chunks = ATOM_CHUNKS.min(natoms.max(1));
    // About 10 us per atom (one self-overlap per shell).
    let workers = crate::parallel::thread_count(chunks, natoms, 32);
    let parts = crate::parallel::map_chunks(chunks, workers, |chunk| {
        crate::parallel::chunk_range(natoms, chunks, chunk)
            .map(|iat| {
                let atomic_number = structure.elements[iat].atomic_number() as usize;
                Ok(adapted_shells_to_cgtos(shells(iat, atomic_number)?))
            })
            .collect::<Result<Vec<_>>>()
    });
    let mut atom_cgtos = Vec::with_capacity(natoms);
    for part in parts {
        atom_cgtos.extend(part?);
    }
    Ok(atom_cgtos)
}

fn adapted_shell_to_cgto(shell: QvszpAdaptedShell) -> Cgto {
    Cgto {
        angular: shell.angular,
        nprim: shell.primitives.len(),
        exponents: shell
            .primitives
            .iter()
            .map(|primitive| primitive.exponent)
            .collect(),
        coefficients: shell
            .primitives
            .iter()
            .map(|primitive| primitive.coefficient)
            .collect(),
        gamma: 0.0,
    }
}

fn normalize_adapted_shells(shells: &mut [QvszpAdaptedShell]) -> Result<()> {
    for shell in shells.iter_mut() {
        let exponents = shell
            .primitives
            .iter()
            .map(|primitive| primitive.exponent)
            .collect::<Vec<_>>();
        let coefficients = shell
            .primitives
            .iter()
            .map(|primitive| primitive.coefficient)
            .collect::<Vec<_>>();
        let normalization =
            qvszp_shell_normalization_factor(shell.angular, &exponents, &coefficients)?;
        for primitive in shell.primitives.iter_mut() {
            primitive.coefficient *= normalization;
        }
    }
    Ok(())
}

fn gxtb_qvszp_element_index(atomic_number: usize) -> Result<usize> {
    if atomic_number == 0 || atomic_number > gxtb_xtb_param_data::MAX_ELEM {
        Err(Error::InvalidInput(format!(
            "g-xTB q-vSZP parameters do not cover atomic number {atomic_number}"
        )))
    } else {
        Ok(atomic_number - 1)
    }
}

/// Base g-xTB q-vSZP effective-charge parameters from the open q-vSZP basis source.
///
/// These are parsed from `ref/qvSZP/q-vSZP_basis/basisq_gxtb`.  The basis file
/// stores the three q-vSZP header parameters in standalone order; production
/// maps them to `k1`, `k2`, and `k3` for the g-xTB SI Eq. 28 descriptor, with
/// `k0` defaulting to unity before the H0-specific g-xTB scaling of `k0`,
/// `k2`, and `k3`.  The ARM64 `get_qeff` decompile confirms the executable
/// helper keeps the standalone q-vSZP quadratic sign convention,
/// `q - k1*q^2`.
pub fn gxtb_qvszp_effective_charge_parameters() -> Vec<QvszpEffectiveChargeParameters> {
    (0..qvszp_param_data::MAX_ELEM)
        .map(|z0| QvszpEffectiveChargeParameters {
            k0: qvszp_param_data::QVSZP_K0[z0],
            k1: qvszp_param_data::QVSZP_K1[z0],
            k2: qvszp_param_data::QVSZP_K2[z0],
            k3: qvszp_param_data::QVSZP_K3[z0],
        })
        .collect()
}

/// Complete g-xTB q-vSZP basis table from `ref/qvSZP/q-vSZP_basis/basisq_gxtb`.
///
/// The generated table covers the closed g-xTB supported range Z=1..103, so
/// pre-SCF basis lowering does not depend on test fixtures or runtime parsing
/// of the reference tree.
pub fn gxtb_qvszp_basis_table() -> QvszpBasisTable {
    let table = qvszp_basis_data::gxtb_2025_basis_table();
    debug_assert_eq!(table.elements.len(), qvszp_basis_data::MAX_ELEM);
    debug_assert_eq!(
        table
            .elements
            .iter()
            .map(|element| element.shells.len())
            .sum::<usize>(),
        qvszp_basis_data::BASIS_SHELLS
    );
    debug_assert_eq!(
        table
            .elements
            .iter()
            .flat_map(|element| element.shells.iter())
            .map(|shell| shell.primitives.len())
            .sum::<usize>(),
        qvszp_basis_data::BASIS_PRIMITIVES
    );
    table
}

/// Materialize derivatives of every normalized q-vSZP contraction coefficient
/// with respect to its atom-local effective-charge descriptor.
///
/// Both ACP preparation and the remaining post-SCF H0 coefficient adjoint use
/// this exact callback basis. Keeping it beside the descriptor table prevents
/// the two owners from reconstructing the normalization derivative differently.
pub(crate) fn qvszp_descriptor_derivative_cgtos(
    structure: &Structure,
    effective_charges: &[Real],
    h0_descriptor: bool,
) -> Result<Vec<Vec<Cgto>>> {
    if effective_charges.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "q-vSZP derivative CGTO construction needs {} effective charges, got {}",
            structure.natoms,
            effective_charges.len()
        )));
    }
    const ATOM_CHUNKS: usize = 128;
    const ATOMS_PER_WORKER: usize = 32;
    let table = gxtb_qvszp_basis_table();
    let natoms = structure.natoms;
    let chunks = natoms.clamp(1, ATOM_CHUNKS);
    let workers = crate::parallel::thread_count(chunks, natoms, ATOMS_PER_WORKER);
    // Atoms are independent; chunks are concatenated in atom order.
    let parts = crate::parallel::map_chunks(chunks, workers, |chunk| -> Result<Vec<Vec<Cgto>>> {
        crate::parallel::chunk_range(natoms, chunks, chunk)
            .map(|atom| {
                let atomic_number = structure.elements[atom].atomic_number() as usize;
                let descriptors = if h0_descriptor {
                    table.gxtb_h0_element_shell_descriptors(atomic_number)?
                } else {
                    table.gxtb_element_shell_descriptors(atomic_number)?
                };
                descriptors
                    .iter()
                    .map(|descriptor| {
                        let state = descriptor.normalization_state(effective_charges[atom])?;
                        let coefficients = descriptor.materialized_coefficient_derivatives(state)?;
                        Ok(Cgto {
                            angular: descriptor.angular,
                            nprim: descriptor.primitives.len(),
                            exponents: descriptor
                                .primitives
                                .iter()
                                .map(|primitive| primitive.exponent)
                                .collect(),
                            coefficients: coefficients.to_vec(),
                            gamma: 0.0,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect()
    });
    let mut derivatives = Vec::with_capacity(natoms);
    for part in parts {
        derivatives.extend(part?);
    }
    Ok(derivatives)
}

/// q-vSZP effective-charge descriptor from the open q-vSZP source and g-xTB binary.
///
/// Rendered g-xTB SI Eq. 28 prints the quadratic term with a plus sign. The
/// checked open reference implementation in `ref/qvSZP/src/write_output.f90`
/// and the ARM64 helper both compute
/// `k0*(q - k1*q^2) + k2*(sqrt(CN + 1e-12) - 1e-6) + k3*CN*q_EEQBC`.
/// Recovery ledger, 2026-07:
/// This function is the recovered q-vSZP effective-charge descriptor used by
/// both normal q-vSZP and the H0-scaled q-vSZP basis.  It is a pre-SCF/descriptor
/// source by default; accepted-density calls must go through an explicit replay
/// helper so live SCF does not silently rebase the AO overlap.
pub fn qvszp_effective_charge(
    charge: Real,
    coordination_number: Real,
    eeqbc_charge: Real,
    parameters: QvszpEffectiveChargeParameters,
) -> Real {
    parameters.k0 * (charge - parameters.k1 * charge * charge)
        + parameters.k2
            * ((coordination_number + QVSZP_EFFECTIVE_CHARGE_CN_SQRT_EPS).sqrt()
                - QVSZP_EFFECTIVE_CHARGE_CN_SQRT_SHIFT)
        + parameters.k3 * coordination_number * eeqbc_charge
}

/// Analytic derivatives of the g-xTB q-vSZP effective-charge descriptor.
///
/// This differentiates the source/binary formula used by
/// [`qvszp_effective_charge`]. It is the local q-vSZP response needed for
/// future basis-gradient plumbing; it does not choose a Cartesian CN derivative
/// or wire a runtime gradient contribution.
pub fn qvszp_effective_charge_derivatives(
    charge: Real,
    coordination_number: Real,
    eeqbc_charge: Real,
    parameters: QvszpEffectiveChargeParameters,
) -> Result<QvszpEffectiveChargeDerivatives> {
    if !charge.is_finite()
        || !coordination_number.is_finite()
        || !eeqbc_charge.is_finite()
        || !parameters.k0.is_finite()
        || !parameters.k1.is_finite()
        || !parameters.k2.is_finite()
        || !parameters.k3.is_finite()
    {
        return Err(Error::InvalidInput(
            "q-vSZP effective-charge derivative inputs must be finite".to_string(),
        ));
    }
    let guarded_cn = coordination_number + QVSZP_EFFECTIVE_CHARGE_CN_SQRT_EPS;
    if guarded_cn <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "q-vSZP effective-charge derivative received invalid CN {coordination_number}"
        )));
    }

    Ok(QvszpEffectiveChargeDerivatives {
        charge: parameters.k0 * (1.0 - 2.0 * parameters.k1 * charge),
        coordination_number: 0.5 * parameters.k2 / guarded_cn.sqrt() + parameters.k3 * eeqbc_charge,
        eeqbc_charge: parameters.k3 * coordination_number,
    })
}

/// H0-adapted q-vSZP effective-charge parameters from g-xTB SI Sec. 1.2.
///
/// The paper states that H0 scales `k_q-vSZP,0`, `k_q-vSZP,2`, and
/// `k_q-vSZP,3`; `k_q-vSZP,1` is intentionally unchanged.  The scale factors
/// are the extracted binary `pa_h0_qvszp_*_scal` tables.
pub fn gxtb_h0_qvszp_effective_charge_parameters(
    atomic_number: usize,
    parameters: QvszpEffectiveChargeParameters,
) -> Result<QvszpEffectiveChargeParameters> {
    if !parameters.k0.is_finite()
        || !parameters.k1.is_finite()
        || !parameters.k2.is_finite()
        || !parameters.k3.is_finite()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 q-vSZP parameters for atomic number {atomic_number} contain a non-finite value"
        )));
    }
    let z0 = gxtb_qvszp_element_index(atomic_number)?;
    Ok(QvszpEffectiveChargeParameters {
        k0: parameters.k0 * gxtb_xtb_param_data::H0_QVSZP_K0_SCALE[z0],
        k1: parameters.k1,
        k2: parameters.k2 * gxtb_xtb_param_data::H0_QVSZP_K2_SCALE[z0],
        k3: parameters.k3 * gxtb_xtb_param_data::H0_QVSZP_K3_SCALE[z0],
    })
}

pub fn gxtb_h0_qvszp_effective_charges(
    atomic_numbers: &[usize],
    charges: &[Real],
    coordination_numbers: &[Real],
    eeqbc_charges: &[Real],
    parameters_by_atomic_number: &[QvszpEffectiveChargeParameters],
) -> Result<Array1<Real>> {
    validate_qvszp_inputs(
        atomic_numbers,
        charges,
        coordination_numbers,
        eeqbc_charges,
        parameters_by_atomic_number,
    )?;

    let mut qeff = Array1::zeros(atomic_numbers.len());
    for iat in 0..atomic_numbers.len() {
        let parameters = gxtb_h0_qvszp_effective_charge_parameters(
            atomic_numbers[iat],
            parameters_by_atomic_number[atomic_numbers[iat] - 1],
        )?;
        qeff[iat] = qvszp_effective_charge(
            charges[iat],
            coordination_numbers[iat],
            eeqbc_charges[iat],
            parameters,
        );
    }
    Ok(qeff)
}

/// Standalone q-vSZP scaling factor from `ref/qvSZP/src/write_output.f90`.
pub fn qvszp_standalone_scaling_factor(
    charge: Real,
    coordination_number: Real,
    parameters: QvszpStandaloneScalingParameters,
) -> Real {
    charge - parameters.charge_squared * charge * charge
        + parameters.sqrt_cn * coordination_number.sqrt()
        + parameters.cn_charge * coordination_number * charge
}

/// Apply standalone q-vSZP coefficient scaling to one primitive coefficient.
pub fn qvszp_standalone_contraction_coefficient(
    base_coefficient: Real,
    charge_coefficient: Real,
    charge: Real,
    coordination_number: Real,
    parameters: QvszpStandaloneScalingParameters,
) -> Real {
    base_coefficient
        + qvszp_standalone_scaling_factor(charge, coordination_number, parameters)
            * charge_coefficient
}

/// g-xTB q-vSZP normalized contraction coefficient from SI Eq. 27.
///
/// `ref/qvSZP/q-vSZP_basis/basisq_gxtb` supplies the base and charge-dependent
/// coefficient columns.  Closed-binary probes only validate how g-xTB passes the
/// runtime `qeff` and normalization state into this source-backed update.
pub fn qvszp_gxtb_contraction_coefficient(
    base_coefficient: Real,
    charge_coefficient: Real,
    effective_charge: Real,
    normalization: Real,
) -> Real {
    normalization * (base_coefficient + effective_charge * charge_coefficient)
}

/// Compute a full g-xTB q-vSZP contraction-coefficient vector.
pub fn qvszp_gxtb_contraction_coefficients(
    base_coefficients: &[Real],
    charge_coefficients: &[Real],
    effective_charge: Real,
    normalization: Real,
) -> Result<Array1<Real>> {
    if base_coefficients.len() != charge_coefficients.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB q-vSZP coefficient update needs matching coefficient arrays: base={}, qcoeff={}",
            base_coefficients.len(),
            charge_coefficients.len()
        )));
    }
    if !effective_charge.is_finite() || !normalization.is_finite() {
        return Err(Error::InvalidInput(
            "g-xTB q-vSZP coefficient update received a non-finite effective charge or normalization"
                .to_string(),
        ));
    }

    let mut coefficients = Array1::zeros(base_coefficients.len());
    for (idx, (&base, &qcoeff)) in base_coefficients
        .iter()
        .zip(charge_coefficients.iter())
        .enumerate()
    {
        if !base.is_finite() || !qcoeff.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP coefficient update input {idx} contains a non-finite value"
            )));
        }
        coefficients[idx] =
            qvszp_gxtb_contraction_coefficient(base, qcoeff, effective_charge, normalization);
    }
    Ok(coefficients)
}

/// Primitive Cartesian Gaussian normalization used for q-vSZP CGTO payloads.
///
/// This is the `ref/tblite/src/tblite/basis/slater.f90` primitive factor,
/// applied here to the H0-adapted q-vSZP primitives after the g-xTB exponent
/// scaling table.  The closed g-xTB H0 CGTO dumps store this primitive
/// normalization next to the q-vSZP base and charge-coefficient columns; H0
/// coefficient preparation applies it to `base + qeff*qcoeff`.
pub fn qvszp_primitive_gaussian_normalization(angular: usize, exponent: Real) -> Result<Real> {
    const DFACT: [Real; 8] = [1.0, 1.0, 3.0, 15.0, 105.0, 945.0, 10395.0, 135135.0];
    if angular >= DFACT.len() {
        return Err(Error::InvalidInput(format!(
            "q-vSZP primitive normalization does not cover angular momentum {angular}"
        )));
    }
    if exponent <= 0.0 || !exponent.is_finite() {
        return Err(Error::InvalidInput(format!(
            "q-vSZP primitive normalization received invalid exponent {exponent}"
        )));
    }

    Ok((2.0 * exponent / std::f64::consts::PI).powf(0.75)
        * (4.0 * exponent).sqrt().powi(angular as i32)
        / DFACT[angular].sqrt())
}

pub fn qvszp_shell_normalization_factor(
    angular: usize,
    exponents: &[Real],
    coefficients: &[Real],
) -> Result<Real> {
    if exponents.len() != coefficients.len() || exponents.is_empty() {
        return Err(Error::InvalidInput(format!(
            "q-vSZP shell normalization needs matching non-empty exponent/coefficient arrays: alpha={}, coeff={}",
            exponents.len(),
            coefficients.len()
        )));
    }

    let l = angular as Real;
    let mut norm = 0.0;
    for i in 0..exponents.len() {
        let ai = exponents[i];
        let ci = coefficients[i];
        if ai <= 0.0 || !ai.is_finite() || !ci.is_finite() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP shell normalization input {i} contains invalid exponent/coefficient"
            )));
        }
        for j in 0..exponents.len() {
            let aj = exponents[j];
            let cj = coefficients[j];
            if aj <= 0.0 || !aj.is_finite() || !cj.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "q-vSZP shell normalization input {j} contains invalid exponent/coefficient"
                )));
            }
            let overlap = (2.0 * (ai * aj).sqrt() / (ai + aj)).powf(l + 1.5);
            norm += ci * cj * overlap;
        }
    }

    if norm <= 0.0 || !norm.is_finite() {
        return Err(Error::InvalidInput(format!(
            "q-vSZP shell normalization produced invalid self-overlap {norm}"
        )));
    }
    Ok(1.0 / norm.sqrt())
}

pub fn parse_qvszp_basis_table(source: &str) -> Result<QvszpBasisTable> {
    let lines = source
        .lines()
        .enumerate()
        .map(|(idx, line)| (idx + 1, line.trim()))
        .collect::<Vec<_>>();
    let mut elements = Vec::new();
    let mut index = 0;

    while index < lines.len() {
        let (line_no, line) = lines[index];
        index += 1;
        if line.is_empty() || line.contains('*') {
            continue;
        }

        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() < 4 {
            return Err(Error::InvalidInput(format!(
                "q-vSZP basis line {line_no}: expected atomic number and three scaling parameters"
            )));
        }
        let atomic_number = parse_usize_token(fields[0], line_no, "atomic number")?;
        if atomic_number == 0 {
            return Err(Error::InvalidInput(format!(
                "q-vSZP basis line {line_no}: atomic number must be positive"
            )));
        }
        let scaling = QvszpStandaloneScalingParameters {
            sqrt_cn: parse_real_token(fields[1], line_no, "sqrt(CN) scaling parameter")?,
            charge_squared: parse_real_token(fields[2], line_no, "q^2 scaling parameter")?,
            cn_charge: parse_real_token(fields[3], line_no, "CN*q scaling parameter")?,
        };
        validate_standalone_scaling_parameters(atomic_number, scaling)?;

        let mut shells = Vec::new();
        while index < lines.len() {
            let (shell_line_no, shell_line) = lines[index];
            index += 1;
            if shell_line.is_empty() {
                continue;
            }
            if shell_line.contains('*') {
                break;
            }

            let shell_fields = shell_line.split_whitespace().collect::<Vec<_>>();
            if shell_fields.len() != 2 {
                return Err(Error::InvalidInput(format!(
                    "q-vSZP basis line {shell_line_no}: expected primitive count and angular label"
                )));
            }
            let nprim = parse_usize_token(shell_fields[0], shell_line_no, "primitive count")?;
            let angular = parse_angular_label(shell_fields[1], shell_line_no)?;
            if nprim == 0 {
                return Err(Error::InvalidInput(format!(
                    "q-vSZP basis line {shell_line_no}: primitive count must be positive"
                )));
            }

            let mut primitives = Vec::with_capacity(nprim);
            for iprim in 0..nprim {
                if index >= lines.len() {
                    return Err(Error::InvalidInput(format!(
                        "q-vSZP basis line {shell_line_no}: shell ended early while reading primitive {iprim}"
                    )));
                }
                let (primitive_line_no, primitive_line) = lines[index];
                index += 1;
                if primitive_line.contains('*') {
                    return Err(Error::InvalidInput(format!(
                        "q-vSZP basis line {primitive_line_no}: shell ended before all primitives were read"
                    )));
                }
                let primitive_fields = primitive_line.split_whitespace().collect::<Vec<_>>();
                if primitive_fields.len() != 2 && primitive_fields.len() != 3 {
                    return Err(Error::InvalidInput(format!(
                        "q-vSZP basis line {primitive_line_no}: expected exponent, coefficient, and optional charge coefficient"
                    )));
                }
                primitives.push(QvszpPrimitive {
                    exponent: parse_real_token(primitive_fields[0], primitive_line_no, "exponent")?,
                    coefficient: parse_real_token(
                        primitive_fields[1],
                        primitive_line_no,
                        "coefficient",
                    )?,
                    charge_coefficient: primitive_fields
                        .get(2)
                        .map(|value| {
                            parse_real_token(value, primitive_line_no, "charge coefficient")
                        })
                        .transpose()?
                        .unwrap_or(0.0),
                });
            }
            validate_qvszp_shell(atomic_number, shell_line_no, angular, &primitives)?;
            shells.push(QvszpShell {
                angular,
                primitives,
            });
        }

        if shells.is_empty() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP basis for atomic number {atomic_number} has no shells"
            )));
        }
        elements.push(QvszpElementBasis {
            atomic_number,
            scaling,
            shells,
        });
    }

    if elements.is_empty() {
        return Err(Error::InvalidInput(
            "q-vSZP basis table did not contain any elements".to_string(),
        ));
    }
    Ok(QvszpBasisTable { elements })
}

/// q-vSZP coordination numbers from `ref/qvSZP::ncoord_basq`.
///
/// The standalone q-vSZP implementation uses Pyykko/Atsumi covalent radii
/// local to `ref/qvSZP/src/chargscfcts.f90` and an error-function count
/// `0.5 * (1 + erf(kn * (R_AB - Rcov_AB) / Rcov_AB))` with `kn = -3.75`.
/// These CNs are the q-vSZP basis channel described in g-xTB SI Sec. 1.4; they
/// are intentionally distinct from EEQBC, D4S-rev, and internal g-xTB CNs.
pub fn qvszp_coordination_numbers(structure: &Structure) -> Result<Array1<Real>> {
    let translations = Array2::zeros((1, 3));
    qvszp_coordination_numbers_with_translations(structure, translations.view())
}

/// q-vSZP coordination numbers and Cartesian/strain derivatives.
///
/// The derivative layout follows the rest of tblite's CN infrastructure:
/// `dcndr[cart, moved_atom, counted_atom] = d CN_counted_atom / d R_moved_atom_cart`.
/// The strain tensor derivative stores `d CN_A / d epsilon_{row,col}` for the same
/// explicit image set.  This is the geometry-side chain rule needed by q-vSZP
/// basis-response gradients.
pub fn qvszp_coordination_numbers_with_derivatives(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
) -> Result<(Array1<Real>, Array3<Real>, Array3<Real>)> {
    qvszp_coordination_response(structure, translations, None)
}

fn qvszp_coordination_response(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
    mut curvature: Option<&mut dyn FnMut(usize, usize, [[Real; 3]; 3])>,
) -> Result<(Array1<Real>, Array3<Real>, Array3<Real>)> {
    const KN: Real = -3.75;
    const EPS: Real = 1.0e-12;

    if structure.natoms != structure.elements.len() || structure.natoms != structure.positions.len()
    {
        return Err(Error::InvalidInput(format!(
            "q-vSZP CN derivatives need matching atom/element/position counts: natoms={}, elements={}, positions={}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "q-vSZP CN derivative translations must have 3 columns, got {}",
            translations.ncols()
        )));
    }
    if !translations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "q-vSZP CN derivative translations contain non-finite values".to_string(),
        ));
    }

    let mut radii = Vec::with_capacity(structure.natoms);
    for (iat, element) in structure.elements.iter().enumerate() {
        let atomic_number = element.atomic_number() as usize;
        radii.push(
            qvszp_coordination_covalent_radius(atomic_number).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "q-vSZP CN derivatives do not cover atom {iat} with atomic number {atomic_number}"
                ))
            })?,
        );
    }
    for (iat, position) in structure.positions.iter().enumerate() {
        if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP CN derivative position for atom {iat} contains a non-finite value"
            )));
        }
    }

    let ntranslations = translations.nrows().max(1);
    let mut coordination_numbers = Array1::zeros(structure.natoms);
    let mut dcndr = Array3::<Real>::zeros((3, structure.natoms, structure.natoms));
    let mut dcnd_l = Array3::<Real>::zeros((3, 3, structure.natoms));

    for iat in 0..structure.natoms {
        let pi = structure.positions[iat];
        for jat in 0..=iat {
            let pj = structure.positions[jat];
            let covalent_radius = radii[iat] + radii[jat];
            for itr in 0..ntranslations {
                let translation = if translations.nrows() == 0 {
                    [0.0, 0.0, 0.0]
                } else {
                    [
                        translations[[itr, 0]],
                        translations[[itr, 1]],
                        translations[[itr, 2]],
                    ]
                };
                let vector = [
                    pi.x - pj.x - translation[0],
                    pi.y - pj.y - translation[1],
                    pi.z - pj.z - translation[2],
                ];
                let r2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if curvature.is_some() && iat != jat && r2 <= EPS {
                    return Err(Error::InvalidInput(
                        "coincident q-vSZP descriptor centers".into(),
                    ));
                }
                if r2 < EPS {
                    continue;
                }
                let distance = r2.sqrt();
                let argument = (distance - covalent_radius) / covalent_radius;
                let count = 0.5 * (1.0 + libm::erf(KN * argument));
                let radial_derivative = KN / (std::f64::consts::PI.sqrt() * covalent_radius)
                    * (-(KN * argument) * (KN * argument)).exp();

                coordination_numbers[iat] += count;
                if iat != jat {
                    coordination_numbers[jat] += count;
                }

                let mut cartesian = [0.0; 3];
                for cart in 0..3 {
                    cartesian[cart] = radial_derivative * vector[cart] / distance;
                    dcndr[[cart, iat, iat]] += cartesian[cart];
                    dcndr[[cart, jat, iat]] -= cartesian[cart];
                    if iat != jat {
                        dcndr[[cart, iat, jat]] += cartesian[cart];
                        dcndr[[cart, jat, jat]] -= cartesian[cart];
                    }
                }

                for row in 0..3 {
                    for col in 0..3 {
                        let contribution = cartesian[row] * vector[col];
                        dcnd_l[[row, col, iat]] += contribution;
                        if iat != jat {
                            dcnd_l[[row, col, jat]] += contribution;
                        }
                    }
                }
                if iat != jat {
                    if let Some(second) = curvature.as_deref_mut() {
                        let transverse = radial_derivative / distance;
                        let longitudinal =
                            -2.0 * KN * KN * argument * radial_derivative / covalent_radius;
                        let block = std::array::from_fn(|a| std::array::from_fn(|b| {
                            (longitudinal - transverse) * vector[a] * vector[b] / r2
                                + transverse * Real::from(a == b)
                        }));
                        second(iat, jat, block);
                    }
                }
            }
        }
    }

    Ok((coordination_numbers, dcndr, dcnd_l))
}

/// Fixed `iat` chunks of the q-vSZP CN adjoint contraction.
const QVSZP_CN_ADJOINT_CHUNKS: usize = 128;
/// Pair evaluations (one `exp` each) per worker.
const QVSZP_CN_ADJOINT_PAIRS_PER_WORKER: usize = 8_192;

/// `sum_A adjoint_A dCN_A/dR` and `sum_A adjoint_A dCN_A/depsilon`.
///
/// Equal to contracting the dense derivatives of
/// [`qvszp_coordination_numbers_with_derivatives`] with `adjoint`, without
/// forming them: pair `(A, B)` moves both counts, so its radial derivative
/// carries the weight `adjoint_A + adjoint_B`.  Fixed `A` chunks keep private
/// partials summed in chunk order, so the result does not depend on the
/// worker count.
pub fn qvszp_coordination_number_adjoint_gradient(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
    adjoint: &[Real],
) -> Result<(Array2<Real>, Array2<Real>)> {
    const KN: Real = -3.75;
    const EPS: Real = 1.0e-12;
    let natoms = structure.natoms;
    if natoms != structure.elements.len()
        || natoms != structure.positions.len()
        || natoms != adjoint.len()
    {
        return Err(Error::InvalidInput(format!(
            "q-vSZP CN adjoint needs matching atom/element/position/adjoint counts: natoms={natoms}, elements={}, positions={}, adjoint={}",
            structure.elements.len(),
            structure.positions.len(),
            adjoint.len()
        )));
    }
    if translations.ncols() != 3 || !translations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "q-vSZP CN adjoint translations need three finite columns".to_string(),
        ));
    }
    let mut radii = Vec::with_capacity(natoms);
    for (iat, element) in structure.elements.iter().enumerate() {
        let atomic_number = element.atomic_number() as usize;
        radii.push(qvszp_coordination_covalent_radius(atomic_number).ok_or_else(|| {
            Error::InvalidInput(format!(
                "q-vSZP CN adjoint does not cover atom {iat} with atomic number {atomic_number}"
            ))
        })?);
        let position = structure.positions[iat];
        if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP CN adjoint position for atom {iat} contains a non-finite value"
            )));
        }
    }
    let ntranslations = translations.nrows().max(1);
    let translation = |itr: usize| -> [Real; 3] {
        if translations.nrows() == 0 {
            [0.0; 3]
        } else {
            [translations[[itr, 0]], translations[[itr, 1]], translations[[itr, 2]]]
        }
    };
    let work: Vec<usize> = (0..natoms).map(|iat| (iat + 1) * ntranslations).collect();
    let chunks = crate::parallel::balanced_ranges(&work, QVSZP_CN_ADJOINT_CHUNKS);
    let workers = crate::parallel::thread_count(
        chunks.len(),
        natoms * (natoms + 1) / 2 * ntranslations,
        QVSZP_CN_ADJOINT_PAIRS_PER_WORKER,
    );
    let parts = crate::parallel::map_dynamic(chunks, workers, |_, atoms| {
        let mut gradient = Array2::<Real>::zeros((natoms, 3));
        let mut sigma = [[0.0; 3]; 3];
        for iat in atoms {
            let pi = structure.positions[iat];
            for jat in 0..=iat {
                let pj = structure.positions[jat];
                let covalent_radius = radii[iat] + radii[jat];
                let weight = if iat == jat { adjoint[iat] } else { adjoint[iat] + adjoint[jat] };
                for itr in 0..ntranslations {
                    let shift = translation(itr);
                    let vector = [
                        pi.x - pj.x - shift[0],
                        pi.y - pj.y - shift[1],
                        pi.z - pj.z - shift[2],
                    ];
                    let r2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                    if r2 < EPS {
                        continue;
                    }
                    let distance = r2.sqrt();
                    let argument = (distance - covalent_radius) / covalent_radius;
                    let radial_derivative = KN / (std::f64::consts::PI.sqrt() * covalent_radius)
                        * (-(KN * argument) * (KN * argument)).exp();
                    let mut cartesian = [0.0; 3];
                    for cart in 0..3 {
                        cartesian[cart] = radial_derivative * vector[cart] / distance;
                        if iat != jat {
                            gradient[[iat, cart]] += weight * cartesian[cart];
                            gradient[[jat, cart]] -= weight * cartesian[cart];
                        }
                    }
                    for row in 0..3 {
                        for col in 0..3 {
                            sigma[row][col] += weight * (cartesian[row] * vector[col]);
                        }
                    }
                }
            }
        }
        (gradient, sigma)
    });
    let mut gradient = Array2::<Real>::zeros((natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    for (part_gradient, part_sigma) in parts {
        gradient += &part_gradient;
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += part_sigma[row][col];
            }
        }
    }
    Ok((gradient, sigma))
}

#[cfg(test)]
mod cn_adjoint_tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn adjoint_contraction_matches_dense_derivatives() {
        let structure = Structure::new(
            vec![Element::Carbon, Element::Hydrogen, Element::Oxygen, Element::Nitrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(2.0, 0.3, -0.1),
                Point3::new(-1.2, 2.1, 0.4),
                Point3::new(0.4, -2.5, 1.1),
                Point3::new(3.1, 2.2, 1.5),
            ],
        )
        .unwrap();
        let adjoint = [0.7, -0.3, 1.1, 0.25, -0.9];
        let zero = Array2::zeros((1, 3));
        let images = ndarray::array![[0.0, 0.0, 0.0], [7.5, 0.0, 0.0], [-7.5, 0.0, 0.0]];
        for translations in [zero.view(), images.view()] {
            let (_, dcndr, dcnd_l) =
                qvszp_coordination_numbers_with_derivatives(&structure, translations).unwrap();
            let (gradient, sigma) =
                qvszp_coordination_number_adjoint_gradient(&structure, translations, &adjoint).unwrap();
            for moved in 0..structure.natoms {
                for cart in 0..3 {
                    let expected: Real =
                        (0..structure.natoms).map(|atom| adjoint[atom] * dcndr[[cart, moved, atom]]).sum();
                    assert!((gradient[[moved, cart]] - expected).abs() < 1.0e-13);
                }
            }
            for row in 0..3 {
                for col in 0..3 {
                    let expected: Real =
                        (0..structure.natoms).map(|atom| adjoint[atom] * dcnd_l[[row, col, atom]]).sum();
                    assert!((sigma[[row, col]] - expected).abs() < 1.0e-13);
                }
            }
        }
    }
}

/// q-vSZP coordination numbers for an explicit periodic image set.
///
/// This is the periodic counterpart of `ref/qvSZP::ncoord_basq`: the same
/// source-backed error-function count is evaluated over caller-supplied lattice
/// translations.  A zero-only translation set exactly recovers
/// [`qvszp_coordination_numbers`], while a PBC caller can pass the same image
/// policy used for EEQBC, internal g-xTB CN, D4S-rev CN, and repulsion.
pub fn qvszp_coordination_numbers_with_translations(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    const KN: Real = -3.75;
    const EPS: Real = 1.0e-12;

    if structure.natoms != structure.elements.len() || structure.natoms != structure.positions.len()
    {
        return Err(Error::InvalidInput(format!(
            "q-vSZP CN needs matching atom/element/position counts: natoms={}, elements={}, positions={}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "q-vSZP CN translations must have 3 columns, got {}",
            translations.ncols()
        )));
    }
    if !translations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "q-vSZP CN translations contain non-finite values".to_string(),
        ));
    }

    let mut radii = Vec::with_capacity(structure.natoms);
    for (iat, element) in structure.elements.iter().enumerate() {
        let atomic_number = element.atomic_number() as usize;
        radii.push(
            qvszp_coordination_covalent_radius(atomic_number).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "q-vSZP CN does not cover atom {iat} with atomic number {atomic_number}"
                ))
            })?,
        );
    }
    for (iat, position) in structure.positions.iter().enumerate() {
        if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP CN position for atom {iat} contains a non-finite value"
            )));
        }
    }

    let ntranslations = translations.nrows().max(1);
    let mut coordination_numbers = Array1::zeros(structure.natoms);
    for iat in 0..structure.natoms {
        let pi = structure.positions[iat];
        for jat in 0..=iat {
            let pj = structure.positions[jat];
            let covalent_radius = radii[iat] + radii[jat];
            for itr in 0..ntranslations {
                let translation = if translations.nrows() == 0 {
                    [0.0, 0.0, 0.0]
                } else {
                    [
                        translations[[itr, 0]],
                        translations[[itr, 1]],
                        translations[[itr, 2]],
                    ]
                };
                let dx = pi.x - pj.x - translation[0];
                let dy = pi.y - pj.y - translation[1];
                let dz = pi.z - pj.z - translation[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < EPS {
                    continue;
                }
                let argument = (r2.sqrt() - covalent_radius) / covalent_radius;
                let count = 0.5 * (1.0 + libm::erf(KN * argument));
                coordination_numbers[iat] += count;
                if iat != jat {
                    coordination_numbers[jat] += count;
                }
            }
        }
    }
    Ok(coordination_numbers)
}

pub(crate) fn qvszp_coordination_covalent_radius(atomic_number: usize) -> Option<Real> {
    qvszp_ncoord_data::COVALENT_RADII_ANGSTROM
        .get(atomic_number.checked_sub(1)?)
        .map(|radius| radius * qvszp_ncoord_data::AATOAU)
}

/// Compute atom-wise q-vSZP effective charges with parameters indexed by `Z - 1`.
pub fn qvszp_effective_charges(
    atomic_numbers: &[usize],
    charges: &[Real],
    coordination_numbers: &[Real],
    eeqbc_charges: &[Real],
    parameters_by_atomic_number: &[QvszpEffectiveChargeParameters],
) -> Result<Array1<Real>> {
    validate_qvszp_inputs(
        atomic_numbers,
        charges,
        coordination_numbers,
        eeqbc_charges,
        parameters_by_atomic_number,
    )?;

    let mut qeff = Array1::zeros(atomic_numbers.len());
    for iat in 0..atomic_numbers.len() {
        qeff[iat] = qvszp_effective_charge(
            charges[iat],
            coordination_numbers[iat],
            eeqbc_charges[iat],
            parameters_by_atomic_number[atomic_numbers[iat] - 1],
        );
    }
    Ok(qeff)
}

fn validate_qvszp_inputs(
    atomic_numbers: &[usize],
    charges: &[Real],
    coordination_numbers: &[Real],
    eeqbc_charges: &[Real],
    parameters_by_atomic_number: &[QvszpEffectiveChargeParameters],
) -> Result<()> {
    let natoms = atomic_numbers.len();
    if charges.len() != natoms
        || coordination_numbers.len() != natoms
        || eeqbc_charges.len() != natoms
    {
        return Err(Error::InvalidInput(format!(
            "q-vSZP effective charge needs matching atom-sized arrays: Z={}, q={}, CN={}, EEQBC={}",
            atomic_numbers.len(),
            charges.len(),
            coordination_numbers.len(),
            eeqbc_charges.len()
        )));
    }

    for (iat, &atomic_number) in atomic_numbers.iter().enumerate() {
        if atomic_number == 0 || atomic_number > parameters_by_atomic_number.len() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP parameters do not cover atom {iat} with atomic number {atomic_number}"
            )));
        }
    }

    for (iat, ((&charge, &coordination_number), &eeqbc_charge)) in charges
        .iter()
        .zip(coordination_numbers.iter())
        .zip(eeqbc_charges.iter())
        .enumerate()
    {
        if !charge.is_finite() || !coordination_number.is_finite() || !eeqbc_charge.is_finite() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP effective charge input for atom {iat} contains a non-finite value"
            )));
        }
        if coordination_number < 0.0 {
            return Err(Error::InvalidInput(format!(
                "q-vSZP coordination number for atom {iat} is negative: {coordination_number}"
            )));
        }
    }

    for (idx, parameters) in parameters_by_atomic_number.iter().enumerate() {
        if !parameters.k0.is_finite()
            || !parameters.k1.is_finite()
            || !parameters.k2.is_finite()
            || !parameters.k3.is_finite()
        {
            let atomic_number = idx + 1;
            return Err(Error::InvalidInput(format!(
                "q-vSZP parameters for atomic number {atomic_number} contain a non-finite value"
            )));
        }
    }

    Ok(())
}

fn parse_usize_token(token: &str, line_no: usize, label: &str) -> Result<usize> {
    token.parse::<usize>().map_err(|_| {
        Error::InvalidInput(format!(
            "q-vSZP basis line {line_no}: invalid {label} {token:?}"
        ))
    })
}

fn parse_real_token(token: &str, line_no: usize, label: &str) -> Result<Real> {
    let value = token.parse::<Real>().map_err(|_| {
        Error::InvalidInput(format!(
            "q-vSZP basis line {line_no}: invalid {label} {token:?}"
        ))
    })?;
    if !value.is_finite() {
        return Err(Error::InvalidInput(format!(
            "q-vSZP basis line {line_no}: non-finite {label}"
        )));
    }
    Ok(value)
}

fn parse_angular_label(token: &str, line_no: usize) -> Result<usize> {
    match token {
        "s" | "S" => Ok(0),
        "p" | "P" => Ok(1),
        "d" | "D" => Ok(2),
        "f" | "F" => Ok(3),
        "g" | "G" => Ok(4),
        "h" | "H" => Ok(5),
        "i" | "I" => Ok(6),
        _ => Err(Error::InvalidInput(format!(
            "q-vSZP basis line {line_no}: unsupported angular label {token:?}"
        ))),
    }
}

fn validate_standalone_scaling_parameters(
    atomic_number: usize,
    parameters: QvszpStandaloneScalingParameters,
) -> Result<()> {
    if !parameters.sqrt_cn.is_finite()
        || !parameters.charge_squared.is_finite()
        || !parameters.cn_charge.is_finite()
    {
        return Err(Error::InvalidInput(format!(
            "q-vSZP basis scaling parameters for atomic number {atomic_number} contain a non-finite value"
        )));
    }
    Ok(())
}

fn validate_qvszp_shell(
    atomic_number: usize,
    line_no: usize,
    angular: usize,
    primitives: &[QvszpPrimitive],
) -> Result<()> {
    for (iprim, primitive) in primitives.iter().enumerate() {
        if primitive.exponent <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "q-vSZP basis line {line_no}: atomic number {atomic_number}, l={angular}, primitive {iprim} has non-positive exponent {}",
                primitive.exponent
            )));
        }
        if !primitive.coefficient.is_finite() || !primitive.charge_coefficient.is_finite() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP basis line {line_no}: atomic number {atomic_number}, l={angular}, primitive {iprim} has non-finite coefficients"
            )));
        }
    }
    Ok(())
}
