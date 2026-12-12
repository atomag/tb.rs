// SPDX-License-Identifier: LGPL-3.0-or-later
#![allow(clippy::excessive_precision, clippy::too_many_arguments)]
//! DFT-D3 dispersion correction with source-pinned simple-dftd3 damping families.
//!
//! The core model, data, coordination-number interpolation, BJ/zero/modified/optimized-power
//! two-body damping, and ATM kernels follow simple-dftd3 v1.2.1 commit
//! `3425201769e7c56e98e3831f9bdb7be71cfaec0d`. CPU CSO and Z damping follow tagged
//! simple-dftd3 v1.6.0 commit `6004cfd62ad2a248ad32167392bd08c674da6161`.
//! Periodic BJ gradients include the ATM correction from simple-dftd3 #180.
//! The energy and Cartesian gradient use the same weights for repeated atom indices.
//! The calculator integration follows `ref/tblite/src/tblite/disp/d3.f90`: D3 is entirely
//! non-SCF, uses exponential coordination numbers, and contributes no electronic potential.

//! Coordinates and cutoffs are in Bohr; energies are in Hartree. A model owns
//! topology-dependent reference data and borrows each geometry during evaluation.
//! Returned gradients use contiguous `(natoms, 3)` Cartesian storage in
//! Hartree/Bohr. The `(3, 3)` sigma is the unnormalized deformation derivative
//! in Hartree. Charge and spin do not enter D3 and no electronic SCF is required.
//!
//! Molecular ATM evaluation preprocesses pairs and uses deterministic task-local
//! reductions on reusable native worker pools. Small workloads stay serial.
//! [`D3Dispersion::with_num_threads`] overrides the constructor's thread budget,
//! selected from `DFTD3_NUM_THREADS`, `TB_THREADS`, `RAYON_NUM_THREADS` (in that
//! order), then available parallelism. Periodic CN, pair, ATM and CN-chain stages
//! use the same explicit worker budget. Image lists and bounded pair/image damping
//! tables are rebuilt on every evaluation; packet boundaries and reductions are
//! independent of the worker count. Independent geometry/C6 preparation and
//! pair/ATM stages overlap inside the same bounded pool. Pair-resolved diagnostics retain the scalar
//! reference traversal. On macOS, dedicated D3 workers use user-initiated QoS at
//! every budget, including one worker; caller scheduling policy is unchanged.
//! Periodic scratch storage is proportional to atom count times packet count;
//! the optional pair/image power cache is capped at 64 MiB and falls back to the
//! combined damping expression when its domain or size limits are exceeded.
//!
//! The built-in parameter catalog exposes all 264 BJ/zero/modified/optimized-power records
//! from pinned v1.2.1 plus the eight CSO records shipped by tagged v1.6.0. Tagged v1.6.0
//! exposes the Z kernel without named Z parameter records, so Z uses explicit parameters.
//! CSO and Z use the v1.6 equations with the source-default zero smooth-cutoff width;
//! nonzero v1.6 smooth-cutoff widths are currently outside this API. The optional WebGPU
//! backend supports all seven damping families in f32 within its documented numerical domain.
//!
//! ```
//! use dftd3::D3Dispersion;
//! use mctc::io::{Element, Structure};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let molecule = Structure::new(
//!     vec![Element::H, Element::H],
//!     vec![[0.0, 0.0, 0.0].into(), [1.4, 0.0, 0.0].into()],
//! )?;
//! let model = D3Dispersion::for_method("PBE0", &molecule)?;
//! let energy = model.energy(&molecule)?;
//! assert!(energy.is_finite());
//! # Ok(()) }
//! ```

mod error;
pub use error::{Error, Result};

pub mod cubic;
pub mod geometry;
mod hessian;
pub use hessian::D3AnalyticalHessian;
mod atm;
mod damping;
mod execution;
mod model;
mod molecular_atm;
mod ncoord;
mod parameters;
mod periodic_atm;
mod reference_data;
mod two_body;

pub use damping::{
    D3CsoParameters, D3DampingParameters, D3DampingScheme, D3ModifiedZeroParameters,
    D3OptimizedPowerParameters, D3ZParameters, D3ZeroParameters,
};
pub use parameters::{
    damping_parameter_sets, damping_parameters, parameter_set, D3DampingParameterSet,
    D3ParameterSet, D3RationalVariant, D3_ADDITIONAL_PARAMETER_SETS, D3_CSO_PARAMETER_SETS,
    D3_EXTENDED_SOURCE_REVISION, D3_PARAMETER_SETS, D3_PARAMETER_SOURCE_REVISION,
};

/// GPU-resident molecular D3(BJ)+ATM evaluation in native f32 WGSL.
#[cfg(feature = "webgpu")]
pub mod webgpu;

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

    /// Load original Becke-Johnson parameters for a named density functional or method.
    ///
    /// The built-in catalog is generated from the pinned simple-dftd3 v1.2.1 parameter
    /// database. Matching is case-insensitive, punctuation-insensitive, and recognizes
    /// historical aliases such as `BP86` and `B3LYP5`.
    pub fn from_method(method: &str) -> Result<Self> {
        Self::from_method_variant(method, D3RationalVariant::Bj)
    }

    /// Load a named original or modified rational Becke-Johnson parameterization.
    pub fn from_method_variant(method: &str, variant: D3RationalVariant) -> Result<Self> {
        parameters::parameter_set(method, variant)
            .map(|set| set.parameters)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "no D3({}) rational damping parameters for method '{method}'",
                    variant.name()
                ))
            })
    }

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

    /// Override the Axilrod-Teller-Muto three-body scaling factor.
    ///
    /// Set this to zero for a pairwise-only D3(BJ) calculation.
    pub const fn with_s9(mut self, s9: Real) -> Self {
        self.s9 = s9;
        self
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

/// Complete D3 dispersion model for atomic numbers 1 through 103.
#[derive(Debug, Clone)]
pub struct D3Dispersion {
    damping: D3DampingParameters,
    cutoff: D3Cutoff,
    model: D3Model,
    execution: execution::Execution,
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
        return Ok(Cow::Borrowed(&ORIGIN_TRANSLATIONS));
    }
    let mut translations = lattice_translations_for_cutoff(structure, cutoff)?;
    if matches!(structure.periodic, PeriodicBoundary::Chain | PeriodicBoundary::Slab) {
        // The distance between translated bounding boxes bounds every pair
        // distance from below. Preserve the order of all retained images.
        let mut lo = structure.positions[0];
        let mut hi = lo;
        for p in &structure.positions[1..] {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let span = hi - lo;
        let tol = 16.0 * Real::EPSILON * (cutoff + lo.coords.norm() + hi.coords.norm());
        let limit = (cutoff + tol).powi(2);
        translations.retain(|t| {
            (0..3)
                .map(|a| (t[a].abs() - span[a]).max(0.0).powi(2))
                .sum::<Real>() <= limit
        });
    }
    Ok(Cow::Owned(translations))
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
    fn translation_lists(&self, structure: &Structure) -> Result<D3TranslationLists> {
        let mut cutoff = self.cutoff;
        if self.damping.s9().abs() < Real::EPSILON {
            cutoff.three_body = cutoff.coordination;
        }
        D3TranslationLists::new(structure, cutoff)
    }

    /// Construct a rational D3(BJ) model for the structure topology.
    pub fn new(parameters: D3Parameters, structure: &Structure) -> Result<Self> {
        Self::new_with_damping(D3DampingParameters::Bj(parameters), structure)
    }

    /// Construct a D3 model with any supported damping family.
    pub fn new_with_damping(damping: D3DampingParameters, structure: &Structure) -> Result<Self> {
        validate_coordinates(structure)?;
        let damping = damping.validate()?;
        let model = D3Model::new(structure).map_err(Error::InvalidInput)?;
        Ok(Self {
            damping,
            cutoff: D3Cutoff::default(),
            model,
            execution: execution::Execution::from_environment()?,
        })
    }

    /// Construct standard PBE-D3(BJ).
    pub fn pbe_bj(structure: &Structure) -> Result<Self> {
        Self::new(D3Parameters::PBE_BJ, structure)
    }

    /// Construct D3(BJ) for a named density functional or method.
    pub fn for_method(method: &str, structure: &Structure) -> Result<Self> {
        Self::new(D3Parameters::from_method(method)?, structure)
    }

    /// Construct D3 with a named original or modified rational BJ parameterization.
    pub fn for_method_variant(
        method: &str,
        variant: D3RationalVariant,
        structure: &Structure,
    ) -> Result<Self> {
        let damping = match variant {
            D3RationalVariant::Bj => {
                D3DampingParameters::Bj(D3Parameters::from_method_variant(method, variant)?)
            }
            D3RationalVariant::ModifiedBj => {
                D3DampingParameters::ModifiedBj(D3Parameters::from_method_variant(method, variant)?)
            }
        };
        Self::new_with_damping(damping, structure)
    }

    /// Construct a named D3 parameterization with an explicit damping scheme.
    pub fn for_method_with_damping(
        method: &str,
        scheme: D3DampingScheme,
        structure: &Structure,
    ) -> Result<Self> {
        Self::new_with_damping(D3DampingParameters::from_method(method, scheme)?, structure)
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

    /// Set the maximum native worker count for molecular ATM evaluation.
    ///
    /// A budget of one uses the serial path without creating a pool. Larger
    /// budgets share a lazily initialized pool; small jobs still run serially.
    /// Zero is rejected. WebAssembly currently supports a budget of one only.
    pub fn with_num_threads(mut self, threads: usize) -> Result<Self> {
        self.execution = execution::Execution::new(threads)?;
        Ok(self)
    }

    /// Return the configured maximum worker count.
    pub const fn num_threads(&self) -> usize {
        self.execution.threads
    }

    /// Return the complete damping-family parameters.
    pub const fn damping_parameters(&self) -> D3DampingParameters {
        self.damping
    }

    /// Return rational parameters when this calculator uses BJ or modified-BJ damping.
    pub const fn rational_parameters(&self) -> Option<D3Parameters> {
        self.damping.rational()
    }

    /// Return rational damping parameters for compatibility with existing BJ callers.
    ///
    /// # Panics
    /// Panics when the calculator uses zero, modified-zero, or optimized-power damping.
    pub const fn parameters(&self) -> D3Parameters {
        match self.damping.rational() {
            Some(parameters) => parameters,
            None => panic!("D3 calculator does not use rational BJ damping"),
        }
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
        if structure.periodic == PeriodicBoundary::None
            && structure.natoms < model::PARALLEL_MIN_ATOMS
        {
            // Tiny molecules take the serial reference paths; skip the pool hand-off.
            self.energy_atomwise_impl(structure)
        } else {
            self.execution
                .install(|| self.energy_atomwise_impl(structure))
        }
    }

    fn energy_atomwise_impl(&self, structure: &Structure) -> Result<Array1<Real>> {
        let canonical = self.validated_structure(structure)?;
        let translations = self.translation_lists(&canonical)?;
        let coefficients = || -> Result<Vec<Real>> {
            let coordination = ncoord::coordination_numbers_parallel(
                &canonical,
                translations.coordination(),
                self.cutoff.coordination,
                &self.model.covalent_radii,
                &self.execution,
            )?;
            self.model
                .atomic_c6_values_parallel(&coordination, &self.execution)
        };
        let (c6, prepared) = if canonical.periodic == PeriodicBoundary::None {
            (coefficients()?, None)
        } else {
            let (prepared, c6) = self.execution.join(
                || {
                    periodic_atm::prepare(
                        self.damping.s9(),
                        self.damping.alp(),
                        self.damping.atm_cartesian_multiplicity(),
                        &canonical,
                        translations.three_body(),
                        self.cutoff.three_body,
                        &self.model,
                        &self.execution,
                    )
                },
                coefficients,
            )?;
            (c6?, Some(prepared?))
        };
        let mut energies = Array1::zeros(canonical.natoms);
        let mut pair = || {
            two_body::add_two_body_energy_parallel(
                self.damping,
                &canonical,
                translations.two_body(),
                self.cutoff.two_body,
                &self.model,
                &c6,
                energies.as_slice_mut().expect("contiguous D3 energy array"),
                &self.execution,
            )
        };
        if canonical.periodic == PeriodicBoundary::None {
            pair()?;
            let atm = molecular_atm::evaluate::<false>(
                self.damping.s9(),
                self.damping.alp(),
                &canonical,
                self.cutoff.three_body,
                &self.model,
                &c6,
                &[],
                &self.execution,
            )?;
            for (energy, term) in energies.iter_mut().zip(atm.energies) {
                *energy += term;
            }
        } else {
            let (atm, pair) = self.execution.join(
                || {
                    prepared
                        .expect("periodic geometry prepared for this evaluation")
                        .evaluate::<false>(&self.model, &c6, &[], &self.execution)
                },
                pair,
            )?;
            pair?;
            let atm = atm?;
            for (energy, term) in energies.iter_mut().zip(atm.energies) {
                *energy += term;
            }
        }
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
        let translations = self.translation_lists(&canonical)?;
        let coordination = ncoord::coordination_numbers(
            &canonical,
            translations.coordination(),
            self.cutoff.coordination,
            &self.model.covalent_radii,
        );
        let c6 = self.model.atomic_c6_values(&coordination);
        let two_body = two_body::pairwise_two_body(
            self.damping,
            &canonical,
            translations.two_body(),
            self.cutoff.two_body,
            &self.model,
            &c6,
        );
        let three_body = atm::pairwise_three_body(
            self.damping.s9(),
            self.damping.alp(),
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
        validate_coordinates(structure)?;
        if !self.model.topology_matches(structure) {
            return Err(Error::InvalidInput(
                "DFT-D3 model topology does not match the requested structure".into(),
            ));
        }
        if structure.periodic == PeriodicBoundary::None {
            Ok(Cow::Borrowed(structure))
        } else {
            Ok(Cow::Owned(crate::canonical_structure(structure)?))
        }
    }

    fn evaluate_derivatives(&self, structure: &Structure) -> Result<D3Evaluation> {
        if structure.periodic == PeriodicBoundary::None
            && structure.natoms < model::PARALLEL_MIN_ATOMS
        {
            self.evaluate_derivatives_impl(structure)
        } else {
            self.execution
                .install(|| self.evaluate_derivatives_impl(structure))
        }
    }

    fn evaluate_derivatives_impl(&self, structure: &Structure) -> Result<D3Evaluation> {
        let canonical = self.validated_structure(structure)?;
        let translations = self.translation_lists(&canonical)?;
        let coefficients = || -> Result<model::AtomicC6> {
            let coordination = ncoord::coordination_numbers_parallel(
                &canonical,
                translations.coordination(),
                self.cutoff.coordination,
                &self.model.covalent_radii,
                &self.execution,
            )?;
            self.model
                .atomic_c6_with_derivatives_parallel(&coordination, &self.execution)
        };
        let (c6, prepared) = if canonical.periodic == PeriodicBoundary::None {
            (coefficients()?, None)
        } else {
            let (prepared, c6) = self.execution.join(
                || {
                    periodic_atm::prepare(
                        self.damping.s9(),
                        self.damping.alp(),
                        self.damping.atm_cartesian_multiplicity(),
                        &canonical,
                        translations.three_body(),
                        self.cutoff.three_body,
                        &self.model,
                        &self.execution,
                    )
                },
                coefficients,
            )?;
            (c6?, Some(prepared?))
        };

        let mut energies = Array1::zeros(canonical.natoms);
        let mut energy_derivative_cn = vec![0.0; canonical.natoms];
        let mut gradient = Array2::zeros((canonical.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut pair = || {
            two_body::add_two_body_derivatives_parallel(
                self.damping,
                &canonical,
                translations.two_body(),
                self.cutoff.two_body,
                &self.model,
                &c6,
                energies.as_slice_mut().expect("contiguous D3 energy array"),
                &mut energy_derivative_cn,
                &mut gradient,
                &mut sigma,
                &self.execution,
            )
        };
        if canonical.periodic == PeriodicBoundary::None {
            pair()?;
            let atm = molecular_atm::evaluate::<true>(
                self.damping.s9(),
                self.damping.alp(),
                &canonical,
                self.cutoff.three_body,
                &self.model,
                &c6.values,
                &c6.derivatives,
                &self.execution,
            )?;
            for (energy, term) in energies.iter_mut().zip(atm.energies) {
                *energy += term;
            }
            for (derivative, term) in energy_derivative_cn.iter_mut().zip(atm.dedcn) {
                *derivative += term;
            }
            for (value, term) in gradient.iter_mut().zip(atm.gradient.as_flattened()) {
                *value += term;
            }
            for r in 0..3 {
                for c in 0..3 {
                    sigma[[r, c]] += atm.sigma[r][c];
                }
            }
        } else {
            let (atm, pair) = self.execution.join(
                || {
                    prepared
                        .expect("periodic geometry prepared for this evaluation")
                        .evaluate::<true>(&self.model, &c6.values, &c6.derivatives, &self.execution)
                },
                pair,
            )?;
            pair?;
            let atm = atm?;
            for (energy, term) in energies.iter_mut().zip(atm.energies) {
                *energy += term;
            }
            for (derivative, term) in energy_derivative_cn.iter_mut().zip(atm.dedcn) {
                *derivative += term;
            }
            for (value, term) in gradient.iter_mut().zip(atm.gradient.as_flattened()) {
                *value += term;
            }
            for r in 0..3 {
                for c in 0..3 {
                    sigma[[r, c]] += atm.sigma[r][c];
                }
            }
        }
        ncoord::add_coordination_number_derivatives_parallel(
            &canonical,
            translations.coordination(),
            self.cutoff.coordination,
            &self.model.covalent_radii,
            &energy_derivative_cn,
            &mut gradient,
            &mut sigma,
            &self.execution,
        )?;

        Ok(D3Evaluation {
            energies,
            gradient,
            sigma,
        })
    }
}

fn validate_coordinates(structure: &Structure) -> Result<()> {
    if structure.natoms == 0
        || structure.positions.len() != structure.natoms
        || structure.elements.len() != structure.natoms
    {
        return Err(Error::InvalidInput(
            "DFT-D3 requires consistent nonempty atom arrays".into(),
        ));
    }
    if structure
        .positions
        .iter()
        .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
    {
        return Err(Error::InvalidInput(
            "DFT-D3 coordinates must be finite".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
