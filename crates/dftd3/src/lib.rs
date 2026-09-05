// SPDX-License-Identifier: LGPL-3.0-or-later
#![deny(missing_docs)]
#![allow(clippy::excessive_precision, clippy::too_many_arguments)]
//! DFT-D3 dispersion correction with rational Becke–Johnson damping.
//!
//! The implementation is an exact pure-Rust translation of the model, data,
//! coordination-number interpolation, rational two-body damping, and
//! Axilrod–Teller–Muto three-body kernels in simple-dftd3 v1.2.1, commit
//! `3425201769e7c56e98e3831f9bdb7be71cfaec0d`. The calculator integration
//! follows `ref/tblite/src/tblite/disp/d3.f90`: D3 is entirely non-SCF, uses
//! exponential coordination numbers, and contributes no electronic potential.

//! Coordinates and cutoffs are in Bohr; energies are in Hartree. A model owns
//! topology-dependent reference data and borrows each geometry during evaluation.
//! Returned gradients use contiguous `(natoms, 3)` Cartesian storage in
//! Hartree/Bohr. The `(3, 3)` sigma is the unnormalized deformation derivative
//! in Hartree. Charge and spin do not enter D3 and no electronic SCF is required.
//!
//! ```
//! use dftd3::D3Dispersion;
//! use mctc::io::{Element, Structure};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let molecule = Structure::new(
//!     vec![Element::H, Element::H],
//!     vec![[0.0, 0.0, 0.0].into(), [1.4, 0.0, 0.0].into()],
//! )?;
//! let model = D3Dispersion::pbe_bj(&molecule)?;
//! let energy = model.energy(&molecule)?;
//! assert!(energy.is_finite());
//! # Ok(()) }
//! ```

mod error;
pub use error::{Error, Result};

mod atm;
mod model;
mod ncoord;
mod rational;
mod reference_data;

use std::borrow::Cow;

use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{Array1, Array2};

use mctc::lattice::lattice_translations_for_cutoff;

use model::D3Model;

/// Rational Becke–Johnson D3 damping parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3Parameters {
    /// C6 scaling factor.
    pub s6: Real,
    /// C8 scaling factor.
    pub s8: Real,
    /// Axilrod–Teller–Muto scaling factor.
    pub s9: Real,
    /// First rational BJ damping parameter.
    pub a1: Real,
    /// Second rational BJ damping parameter, in bohr.
    pub a2: Real,
    /// Base ATM damping exponent. The rational D3 kernel uses `alp + 2`.
    pub alp: Real,
}

impl D3Parameters {
    /// Standard PBE-D3(BJ) parameters used by the simple-dftd3 validation suite.
    pub const PBE_BJ: Self = Self {
        s6: 1.0,
        s8: 0.7875,
        s9: 1.0,
        a1: 0.4289,
        a2: 4.4407,
        alp: 14.0,
    };

    /// Construct rational BJ parameters with the source-default ATM base exponent 14.
    pub const fn new(s6: Real, s8: Real, s9: Real, a1: Real, a2: Real) -> Self {
        Self {
            s6,
            s8,
            s9,
            a1,
            a2,
            alp: 14.0,
        }
    }

    /// Override the base ATM damping exponent.
    pub const fn with_alp(mut self, alp: Real) -> Self {
        self.alp = alp;
        self
    }

    fn validate(self) -> Result<Self> {
        for (name, value) in [
            ("s6", self.s6),
            ("s8", self.s8),
            ("s9", self.s9),
            ("a1", self.a1),
            ("a2", self.a2),
            ("alp", self.alp),
        ] {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "DFT-D3 parameter {name} must be finite"
                )));
            }
        }
        if self.a2 < 0.0 {
            return Err(Error::InvalidInput(
                "DFT-D3 rational damping parameter a2 must be nonnegative".into(),
            ));
        }
        if self.alp <= -2.0 {
            return Err(Error::InvalidInput(
                "DFT-D3 ATM effective exponent alp + 2 must be positive".into(),
            ));
        }
        Ok(self)
    }
}

impl Default for D3Parameters {
    fn default() -> Self {
        Self::PBE_BJ
    }
}

/// Real-space cutoffs for D3 coordination, two-body, and three-body terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3Cutoff {
    /// Coordination-number cutoff in bohr.
    pub coordination: Real,
    /// Two-body dispersion cutoff in bohr.
    pub two_body: Real,
    /// Three-body ATM cutoff in bohr.
    pub three_body: Real,
}

impl D3Cutoff {
    /// Construct explicit D3 cutoffs in bohr.
    pub const fn new(coordination: Real, two_body: Real, three_body: Real) -> Self {
        Self {
            coordination,
            two_body,
            three_body,
        }
    }

    fn validate(self) -> Result<Self> {
        for (name, value) in [
            ("coordination", self.coordination),
            ("two_body", self.two_body),
            ("three_body", self.three_body),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "DFT-D3 {name} cutoff must be finite and positive"
                )));
            }
        }
        Ok(self)
    }
}

impl Default for D3Cutoff {
    fn default() -> Self {
        // ref/tblite/src/tblite/disp/d3.f90::new_d3_dispersion
        Self::new(25.0, 50.0, 25.0)
    }
}

/// Complete D3(BJ) dispersion model for atomic numbers 1 through 103.
#[derive(Debug, Clone)]
pub struct D3Dispersion {
    parameters: D3Parameters,
    cutoff: D3Cutoff,
    model: D3Model,
}

#[derive(Debug)]
struct D3Evaluation {
    energies: Array1<Real>,
    gradient: Array2<Real>,
    sigma: Array2<Real>,
}

const ORIGIN_TRANSLATIONS: [[Real; 3]; 1] = [[0.0, 0.0, 0.0]];
type D3Translations = Cow<'static, [[Real; 3]]>;

#[derive(Debug)]
enum ThreeBodyTranslations {
    Coordination,
    TwoBody,
    Dedicated(D3Translations),
}

#[derive(Debug)]
struct D3TranslationLists {
    coordination: D3Translations,
    two_body: Option<D3Translations>,
    three_body: ThreeBodyTranslations,
}

fn d3_translations_for_cutoff(structure: &Structure, cutoff: Real) -> Result<D3Translations> {
    if structure.periodic == PeriodicBoundary::None {
        Ok(Cow::Borrowed(&ORIGIN_TRANSLATIONS))
    } else {
        Ok(Cow::Owned(lattice_translations_for_cutoff(
            structure, cutoff,
        )?))
    }
}

impl D3TranslationLists {
    fn new(structure: &Structure, cutoff: D3Cutoff) -> Result<Self> {
        let coordination = d3_translations_for_cutoff(structure, cutoff.coordination)?;
        let molecular = structure.periodic == PeriodicBoundary::None;
        let two_body = if molecular || cutoff.two_body == cutoff.coordination {
            None
        } else {
            Some(d3_translations_for_cutoff(structure, cutoff.two_body)?)
        };
        let three_body = if molecular || cutoff.three_body == cutoff.coordination {
            ThreeBodyTranslations::Coordination
        } else if cutoff.three_body == cutoff.two_body {
            ThreeBodyTranslations::TwoBody
        } else {
            ThreeBodyTranslations::Dedicated(d3_translations_for_cutoff(
                structure,
                cutoff.three_body,
            )?)
        };
        Ok(Self {
            coordination,
            two_body,
            three_body,
        })
    }

    #[inline]
    fn coordination(&self) -> &[[Real; 3]] {
        self.coordination.as_ref()
    }

    #[inline]
    fn two_body(&self) -> &[[Real; 3]] {
        self.two_body
            .as_deref()
            .unwrap_or_else(|| self.coordination())
    }

    #[inline]
    fn three_body(&self) -> &[[Real; 3]] {
        match &self.three_body {
            ThreeBodyTranslations::Coordination => self.coordination(),
            ThreeBodyTranslations::TwoBody => self.two_body(),
            ThreeBodyTranslations::Dedicated(translations) => translations.as_ref(),
        }
    }
}

impl D3Dispersion {
    /// Construct a D3(BJ) model for the structure topology.
    pub fn new(parameters: D3Parameters, structure: &Structure) -> Result<Self> {
        let parameters = parameters.validate()?;
        let model = D3Model::new(structure).map_err(Error::InvalidInput)?;
        Ok(Self {
            parameters,
            cutoff: D3Cutoff::default(),
            model,
        })
    }

    /// Construct standard PBE-D3(BJ).
    pub fn pbe_bj(structure: &Structure) -> Result<Self> {
        Self::new(D3Parameters::PBE_BJ, structure)
    }

    /// Construct the default D3 model, currently PBE-D3(BJ).
    pub fn default(structure: &Structure) -> Result<Self> {
        Self::new(D3Parameters::default(), structure)
    }

    /// Replace the real-space cutoffs.
    pub fn with_cutoff(mut self, cutoff: D3Cutoff) -> Result<Self> {
        self.cutoff = cutoff.validate()?;
        Ok(self)
    }

    /// Return the damping parameters.
    pub const fn parameters(&self) -> D3Parameters {
        self.parameters
    }

    /// Return the real-space cutoffs.
    pub const fn cutoff(&self) -> D3Cutoff {
        self.cutoff
    }

    /// Evaluate the full D3 energy in Hartree.
    pub fn energy(&self, structure: &Structure) -> Result<Real> {
        Ok(self.energy_atomwise(structure)?.sum())
    }

    /// Evaluate atom-resolved D3 energies whose sum is the total energy.
    pub fn energy_atomwise(&self, structure: &Structure) -> Result<Array1<Real>> {
        let canonical = self.validated_structure(structure)?;
        let translations = D3TranslationLists::new(&canonical, self.cutoff)?;
        let coordination = ncoord::coordination_numbers(
            &canonical,
            translations.coordination(),
            self.cutoff.coordination,
            &self.model.covalent_radii,
        );
        let c6 = self.model.atomic_c6_values(&coordination);
        let mut energies = Array1::zeros(canonical.natoms);
        rational::add_two_body_energy(
            self.parameters,
            &canonical,
            translations.two_body(),
            self.cutoff.two_body,
            &self.model,
            &c6,
            energies.as_slice_mut().expect("contiguous D3 energy array"),
        );
        atm::add_three_body_energy(
            self.parameters,
            &canonical,
            translations.three_body(),
            self.cutoff.three_body,
            &self.model,
            &c6,
            energies.as_slice_mut().expect("contiguous D3 energy array"),
        );
        Ok(energies)
    }

    /// Evaluate the D3 energy, Cartesian gradient, and raw lattice virial.
    pub fn energy_gradient_sigma(
        &self,
        structure: &Structure,
    ) -> Result<(Real, Array2<Real>, Array2<Real>)> {
        let evaluation = self.evaluate_derivatives(structure)?;
        Ok((
            evaluation.energies.sum(),
            evaluation.gradient,
            evaluation.sigma,
        ))
    }

    /// Evaluate the D3 energy with atomwise accounting, gradient, and raw virial.
    pub fn energy_atomwise_gradient_sigma(
        &self,
        structure: &Structure,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        let evaluation = self.evaluate_derivatives(structure)?;
        let energy = evaluation.energies.sum();
        Ok((
            energy,
            evaluation.energies,
            evaluation.gradient,
            evaluation.sigma,
        ))
    }

    /// Return the geometry-dependent atomic coordination numbers.
    pub fn coordination_numbers(&self, structure: &Structure) -> Result<Array1<Real>> {
        let canonical = self.validated_structure(structure)?;
        let translations = d3_translations_for_cutoff(&canonical, self.cutoff.coordination)?;
        Ok(Array1::from_vec(ncoord::coordination_numbers(
            &canonical,
            translations.as_ref(),
            self.cutoff.coordination,
            &self.model.covalent_radii,
        )))
    }

    /// Return the geometry-dependent atom-pair C6 coefficient matrix.
    pub fn c6_coefficients(&self, structure: &Structure) -> Result<Array2<Real>> {
        let coordination = self.coordination_numbers(structure)?;
        let c6 = self.model.atomic_c6_values(
            coordination
                .as_slice()
                .expect("contiguous D3 coordination array"),
        );
        Ok(Array2::from_shape_vec(
            (structure.natoms, structure.natoms),
            c6,
        )?)
    }

    /// Return separate two-body and ATM pairwise energy matrices.
    ///
    /// Each matrix sums to its corresponding scalar contribution.
    pub fn pairwise_energies(&self, structure: &Structure) -> Result<(Array2<Real>, Array2<Real>)> {
        let canonical = self.validated_structure(structure)?;
        let translations = D3TranslationLists::new(&canonical, self.cutoff)?;
        let coordination = ncoord::coordination_numbers(
            &canonical,
            translations.coordination(),
            self.cutoff.coordination,
            &self.model.covalent_radii,
        );
        let c6 = self.model.atomic_c6_values(&coordination);
        let two_body = rational::pairwise_two_body(
            self.parameters,
            &canonical,
            translations.two_body(),
            self.cutoff.two_body,
            &self.model,
            &c6,
        );
        let three_body = atm::pairwise_three_body(
            self.parameters,
            &canonical,
            translations.three_body(),
            self.cutoff.three_body,
            &self.model,
            &c6,
        );
        Ok((two_body, three_body))
    }

    /// Validate topology and periodic geometry without evaluating dispersion.
    ///
    /// Finite molecular coordinates are borrowed. Periodic validation constructs
    /// canonical coordinates and can fail for a missing or singular lattice.
    pub fn validate_structure(&self, structure: &Structure) -> Result<()> {
        self.validated_structure(structure).map(drop)
    }

    fn validated_structure<'a>(&self, structure: &'a Structure) -> Result<Cow<'a, Structure>> {
        if !self.model.topology_matches(structure) {
            return Err(Error::InvalidInput(
                "DFT-D3 model topology does not match the requested structure".into(),
            ));
        }
        if structure.periodic == PeriodicBoundary::None {
            Ok(Cow::Borrowed(structure))
        } else {
            Ok(Cow::Owned(structure.central_cell_canonicalized()?))
        }
    }

    fn evaluate_derivatives(&self, structure: &Structure) -> Result<D3Evaluation> {
        let canonical = self.validated_structure(structure)?;
        let translations = D3TranslationLists::new(&canonical, self.cutoff)?;
        let coordination = ncoord::coordination_numbers(
            &canonical,
            translations.coordination(),
            self.cutoff.coordination,
            &self.model.covalent_radii,
        );
        let c6 = self.model.atomic_c6_with_derivatives(&coordination);

        let mut energies = Array1::zeros(canonical.natoms);
        let mut energy_derivative_cn = vec![0.0; canonical.natoms];
        let mut gradient = Array2::zeros((canonical.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        rational::add_two_body_derivatives(
            self.parameters,
            &canonical,
            translations.two_body(),
            self.cutoff.two_body,
            &self.model,
            &c6,
            energies.as_slice_mut().expect("contiguous D3 energy array"),
            &mut energy_derivative_cn,
            &mut gradient,
            &mut sigma,
        );
        atm::add_three_body_derivatives(
            self.parameters,
            &canonical,
            translations.three_body(),
            self.cutoff.three_body,
            &self.model,
            &c6,
            energies.as_slice_mut().expect("contiguous D3 energy array"),
            &mut energy_derivative_cn,
            &mut gradient,
            &mut sigma,
        );
        ncoord::add_coordination_number_derivatives(
            &canonical,
            translations.coordination(),
            self.cutoff.coordination,
            &self.model.covalent_radii,
            &energy_derivative_cn,
            &mut gradient,
            &mut sigma,
        );

        Ok(D3Evaluation {
            energies,
            gradient,
            sigma,
        })
    }
}

#[cfg(test)]
mod tests;
