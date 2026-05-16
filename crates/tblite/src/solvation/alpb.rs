//! ALPB (Analytical Linearized Poisson-Boltzmann) solvation model.
//!
//! Reference: `tblite/src/tblite/solvation/alpb.f90`

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

use super::born::{BornParameters, BornRadii, RadiusSource};
use super::cm5::Cm5Correction;
use super::{SolvationModel, SolvationModelType, SolvationState, Solvent};
use crate::container::{ContainerCache, InteractionResults, InteractionType};
use crate::context::Context;
use crate::error::Error as TbliteError;
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;
use crate::wavefunction::Wavefunction;

const ZETA_P16: Real = 1.028;
const ZETA_P16_O16: Real = ZETA_P16 / 16.0;
const ALPHA_ALPB: Real = 0.571412;
const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;
const ALPB_OFFSET_SCALE: Real = 0.1 * BOHR_PER_ANGSTROM;
const ALPB_DESCREENING_LEN: usize = 94;

/// Upstream electrostatic flavor for the shared ALPB/GBSA parameter tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlpbFlavor {
    Alpb,
    Gbsa,
}

impl AlpbFlavor {
    fn uses_alpb_correction(self) -> bool {
        matches!(self, Self::Alpb)
    }

    fn symbol_name(self, method: AlpbReferenceMethod, canonical: &str) -> String {
        match self {
            Self::Alpb => format!("{}_alpb_{}", method.symbol_prefix(), canonical),
            Self::Gbsa => format!("{}_{}", method.symbol_prefix(), canonical),
        }
    }
}

/// Upstream method family used for selecting ALPB/GBSA parameter tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlpbReferenceMethod {
    Gfn1,
    Gfn2,
}

impl AlpbReferenceMethod {
    fn symbol_prefix(self) -> &'static str {
        match self {
            Self::Gfn1 => "gfn1",
            Self::Gfn2 => "gfn2",
        }
    }
}

/// Possible generalized-Born interaction kernels from the upstream ALPB model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BornKernel {
    Still,
    P16,
}

#[derive(Debug, Clone)]
struct ReferenceAlpbData {
    epsilon: Real,
    born_scaling: Real,
    born_offset: Real,
    descreening: Array1<Real>,
}

/// ALPB model parameters.
#[derive(Debug, Clone)]
pub struct AlpbParameters {
    /// Solvent properties.
    pub solvent: Solvent,
    /// Scaling factor applied to the Born radii.
    pub born_scaling: Real,
    /// Born offset parameter in Bohr.
    pub born_offset: Real,
    /// Dielectric constant.
    pub epsilon: Real,
    /// Refractive index.
    pub n: Real,
    /// Radius source for the upstream parity path.
    pub radius_source: RadiusSource,
    /// Per-element descreening parameters from the upstream tables.
    pub descreening: Option<Array1<Real>>,
    /// Interaction kernel used for the reaction-field matrix.
    pub kernel: BornKernel,
    /// Whether to include the ALPB shape correction term.
    pub use_alpb_correction: bool,
}

impl Default for AlpbParameters {
    fn default() -> Self {
        Self::new(Solvent::water())
    }
}

impl AlpbParameters {
    /// Create new ALPB parameters for a solvent.
    pub fn new(solvent: Solvent) -> Self {
        let epsilon = solvent.epsilon;
        let n = solvent.n;
        Self {
            solvent,
            born_scaling: 1.0,
            born_offset: 0.0,
            epsilon,
            n,
            radius_source: RadiusSource::Cosmo,
            descreening: None,
            kernel: BornKernel::Still,
            use_alpb_correction: true,
        }
    }

    /// Load upstream tblite ALPB or GBSA parameters for the given solvent.
    pub fn from_reference(
        solvent: Solvent,
        method: AlpbReferenceMethod,
        flavor: AlpbFlavor,
    ) -> Result<Self> {
        let canonical = canonical_reference_solvent_name(solvent.name).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Unknown solvent alias for ALPB/GBSA reference data: {}",
                solvent.name
            ))
        })?;
        let file = reference_parameter_file(flavor, canonical).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Unsupported ALPB/GBSA solvent for {:?} {:?}: {}",
                method, flavor, solvent.name
            ))
        })?;
        let symbol = flavor.symbol_name(method, canonical);
        let data = parse_reference_alpb_data(file, &symbol)?;

        let mut params = Self::new(solvent);
        params.born_scaling = data.born_scaling;
        params.born_offset = data.born_offset;
        params.epsilon = data.epsilon;
        params.radius_source = RadiusSource::D3;
        params.descreening = Some(data.descreening);
        params.kernel = match flavor {
            AlpbFlavor::Alpb => BornKernel::P16,
            AlpbFlavor::Gbsa => BornKernel::Still,
        };
        params.use_alpb_correction = flavor.uses_alpb_correction();
        Ok(params)
    }

    pub fn gfn2_alpb(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn2, AlpbFlavor::Alpb)
    }

    pub fn gfn1_alpb(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn1, AlpbFlavor::Alpb)
    }

    pub fn gfn2_gbsa(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn2, AlpbFlavor::Gbsa)
    }

    pub fn gfn1_gbsa(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn1, AlpbFlavor::Gbsa)
    }

    fn alpbet(&self) -> Real {
        if self.use_alpb_correction {
            ALPHA_ALPB / self.epsilon
        } else {
            0.0
        }
    }

    fn keps(&self) -> Real {
        (1.0 / self.epsilon - 1.0) / (1.0 + self.alpbet())
    }
}

/// ALPB solvation model.
#[derive(Debug, Clone)]
pub struct AlpbModel {
    /// Model parameters.
    pub parameters: AlpbParameters,
    /// Born radii parameters.
    pub born_parameters: BornParameters,
    /// Interaction kernel represented by this model.
    pub kernel: BornKernel,
    /// Electrostatic flavor represented by this model.
    pub flavor: AlpbFlavor,
    /// Whether to add upstream CM5 charges for GFN1 compatibility.
    pub use_cm5: bool,
}

#[derive(Debug, Clone)]
pub struct AlpbRuntimeCache {
    pub jmat: Array2<Real>,
    pub vat: Array1<Real>,
    pub radii: Array1<Real>,
    pub brdr: Array3<Real>,
    pub shape_radii: Array1<Real>,
    pub qscratch: Array1<Real>,
    pub cm5_charges: Option<Array1<Real>>,
    dcm5dr: Option<Array3<Real>>,
}

impl AlpbModel {
    fn p16_arg16(ab: Real, r: Real) -> Real {
        let arg1 = ab / (ab + ZETA_P16_O16 * r);
        let mut arg16 = arg1 * arg1;
        arg16 *= arg16;
        arg16 *= arg16;
        arg16 *= arg16;
        arg16
    }

    /// Create a new ALPB model.
    pub fn new(solvent: Solvent) -> Self {
        Self::with_parameters(AlpbParameters::new(solvent))
    }

    /// Create ALPB model with custom parameters.
    pub fn with_parameters(params: AlpbParameters) -> Self {
        let mut born_parameters = BornParameters::alpb(params.solvent.clone());
        born_parameters.born_scale = params.born_scaling;
        born_parameters.born_offset = params.born_offset;
        born_parameters.radius_source = params.radius_source;
        born_parameters.descreening = params.descreening.clone();
        let kernel = params.kernel;
        let flavor = if params.use_alpb_correction {
            AlpbFlavor::Alpb
        } else {
            AlpbFlavor::Gbsa
        };
        Self {
            parameters: params,
            born_parameters,
            kernel,
            flavor,
            use_cm5: false,
        }
    }

    /// Create a new model from the upstream tblite ALPB/GBSA parameter tables.
    pub fn from_reference(
        solvent: Solvent,
        method: AlpbReferenceMethod,
        flavor: AlpbFlavor,
    ) -> Result<Self> {
        let mut model =
            Self::with_parameters(AlpbParameters::from_reference(solvent, method, flavor)?);
        model.use_cm5 = matches!(method, AlpbReferenceMethod::Gfn1);
        Ok(model)
    }

    pub fn gfn2_alpb(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn2, AlpbFlavor::Alpb)
    }

    pub fn gfn1_alpb(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn1, AlpbFlavor::Alpb)
    }

    pub fn gfn2_gbsa(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn2, AlpbFlavor::Gbsa)
    }

    pub fn gfn1_gbsa(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn1, AlpbFlavor::Gbsa)
    }

    #[cfg(test)]
    fn p16_screening_distance(&self, r: Real, r_i: Real, r_j: Real) -> Real {
        let ab = (r_i * r_j).sqrt();
        if ab <= 1.0e-12 {
            return r.max(1.0e-12);
        }
        r + ab * Self::p16_arg16(ab, r)
    }

    #[cfg(test)]
    fn still_screening_distance(&self, r: Real, r_i: Real, r_j: Real) -> Real {
        let aa = r_i * r_j;
        if aa <= 1.0e-12 {
            return r.max(1.0e-12);
        }
        let r2 = r * r;
        let dd = 0.25 * r2 / aa;
        (r2 + aa * (-dd).exp()).sqrt().max(1.0e-12)
    }

    fn scaled_born_data(
        &self,
        structure: &Structure,
    ) -> Result<(Array1<Real>, Array3<Real>, Array1<Real>)> {
        let born_calculator = BornRadii::new(self.born_parameters.clone(), structure)?;
        let shape_radii = born_calculator.vdwr.clone();
        let (radii, gradients) = born_calculator.calculate_with_gradient(structure)?;
        Ok((radii, gradients, shape_radii))
    }

    fn adet_from_radii(structure: &Structure, radii: &Array1<Real>) -> Real {
        let tof = 2.0 / 5.0;
        let mut volume = 0.0;
        let mut center = [0.0; 3];

        for (radius, position) in radii.iter().zip(structure.positions.iter()) {
            let rad3 = radius.powi(3);
            volume += rad3;
            center[0] += position.x * rad3;
            center[1] += position.y * rad3;
            center[2] += position.z * rad3;
        }
        if volume <= 1.0e-12 {
            return 1.0;
        }

        center[0] /= volume;
        center[1] /= volume;
        center[2] /= volume;

        let mut inertia = [[0.0; 3]; 3];
        for (idx, position) in structure.positions.iter().enumerate() {
            let radius = radii[idx];
            let rad2 = radius * radius;
            let rad3 = rad2 * radius;
            let vec = [
                position.x - center[0],
                position.y - center[1],
                position.z - center[2],
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            for row in 0..3 {
                for col in 0..3 {
                    let unity = if row == col { 1.0 } else { 0.0 };
                    inertia[row][col] += rad3 * ((r2 + tof * rad2) * unity - vec[row] * vec[col]);
                }
            }
        }

        let det = inertia[0][0] * (inertia[1][1] * inertia[2][2] - inertia[1][2] * inertia[2][1])
            - inertia[0][1] * (inertia[1][0] * inertia[2][2] - inertia[1][2] * inertia[2][0])
            + inertia[0][2] * (inertia[1][0] * inertia[2][1] - inertia[1][1] * inertia[2][0]);
        ((det.powf(1.0 / 3.0)) / (tof * volume)).sqrt().max(1.0e-12)
    }

    fn add_born_mat_p16(
        &self,
        structure: &Structure,
        radii: &Array1<Real>,
        jmat: &mut Array2<Real>,
    ) {
        let keps = self.parameters.keps();
        for i in 0..structure.natoms {
            for j in 0..i {
                let dx = structure.positions[i].x - structure.positions[j].x;
                let dy = structure.positions[i].y - structure.positions[j].y;
                let dz = structure.positions[i].z - structure.positions[j].z;
                let r1 = (dx * dx + dy * dy + dz * dz).sqrt();
                let ab = (radii[i] * radii[j]).sqrt();
                let arg16 = Self::p16_arg16(ab, r1);
                let fgb = r1 + ab * arg16;
                let dfgb = 1.0 / fgb;
                jmat[[i, j]] += keps * dfgb;
                jmat[[j, i]] += keps * dfgb;
            }
            jmat[[i, i]] += keps / radii[i];
        }
    }

    fn add_born_mat_still(
        &self,
        structure: &Structure,
        radii: &Array1<Real>,
        jmat: &mut Array2<Real>,
    ) {
        let keps = self.parameters.keps();
        for i in 0..structure.natoms {
            for j in 0..i {
                let dx = structure.positions[i].x - structure.positions[j].x;
                let dy = structure.positions[i].y - structure.positions[j].y;
                let dz = structure.positions[i].z - structure.positions[j].z;
                let r1 = (dx * dx + dy * dy + dz * dz).sqrt();
                let r2 = r1 * r1;
                let aa = radii[i] * radii[j];
                let dd = 0.25 * r2 / aa;
                let expd = (-dd).exp();
                let fgb2 = r2 + aa * expd;
                let dfgb = 1.0 / fgb2.sqrt();
                jmat[[i, j]] += keps * dfgb;
                jmat[[j, i]] += keps * dfgb;
            }
            jmat[[i, i]] += keps / radii[i];
        }
    }

    fn build_screening_matrix(
        &self,
        structure: &Structure,
        radii: &Array1<Real>,
        shape_radii: &Array1<Real>,
    ) -> Array2<Real> {
        let nat = structure.natoms;
        let mut jmat = Array2::zeros((nat, nat));
        match self.kernel {
            BornKernel::P16 => self.add_born_mat_p16(structure, radii, &mut jmat),
            BornKernel::Still => self.add_born_mat_still(structure, radii, &mut jmat),
        }
        let alpbet = self.parameters.alpbet();
        if alpbet > 0.0 {
            let shift =
                self.parameters.keps() * alpbet / Self::adet_from_radii(structure, shape_radii);
            for i in 0..nat {
                for j in 0..nat {
                    jmat[[i, j]] += shift;
                }
            }
        }
        jmat
    }

    fn apply_screening_matrix(jmat: &Array2<Real>, qscratch: &Array1<Real>) -> Array1<Real> {
        let nat = jmat.nrows();
        let mut vat = Array1::zeros(nat);
        for i in 0..nat {
            vat[i] += jmat[[i, i]] * qscratch[i];
            for j in 0..i {
                let value = jmat[[i, j]];
                vat[i] += value * qscratch[j];
                vat[j] += value * qscratch[i];
            }
        }
        vat
    }

    fn build_runtime_cache(
        &self,
        structure: &Structure,
        qscratch: Array1<Real>,
        cm5_charges: Option<Array1<Real>>,
        dcm5dr: Option<Array3<Real>>,
    ) -> Result<AlpbRuntimeCache> {
        let (radii, brdr, shape_radii) = self.scaled_born_data(structure)?;
        let jmat = self.build_screening_matrix(structure, &radii, &shape_radii);
        let vat = Self::apply_screening_matrix(&jmat, &qscratch);
        Ok(AlpbRuntimeCache {
            jmat,
            vat,
            radii,
            brdr,
            shape_radii,
            qscratch,
            cm5_charges,
            dcm5dr,
        })
    }

    fn runtime_cache_from_state<'a>(
        &self,
        state: Option<&'a SolvationState>,
    ) -> Option<&'a AlpbRuntimeCache> {
        state.and_then(|state| state.alpb_cache.as_ref())
    }

    fn add_adet_gradient(
        &self,
        structure: &Structure,
        radii: &Array1<Real>,
        charges: &Array1<Real>,
        gradient: &mut Array2<Real>,
    ) {
        let alpbet = self.parameters.alpbet();
        if alpbet <= 0.0 {
            return;
        }

        let tof = 2.0 / 5.0;
        let mut volume = 0.0;
        let mut center = [0.0; 3];
        let qtotal = charges.sum();

        if qtotal.abs() <= 1.0e-12 {
            return;
        }

        for (radius, position) in radii.iter().zip(structure.positions.iter()) {
            let rad3 = radius.powi(3);
            volume += rad3;
            center[0] += position.x * rad3;
            center[1] += position.y * rad3;
            center[2] += position.z * rad3;
        }
        if volume <= 1.0e-12 {
            return;
        }

        center[0] /= volume;
        center[1] /= volume;
        center[2] /= volume;

        let mut inertia = [[0.0; 3]; 3];
        for (idx, position) in structure.positions.iter().enumerate() {
            let radius = radii[idx];
            let rad2 = radius * radius;
            let rad3 = rad2 * radius;
            let vec = [
                position.x - center[0],
                position.y - center[1],
                position.z - center[2],
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            for row in 0..3 {
                for col in 0..3 {
                    let unity = if row == col { 1.0 } else { 0.0 };
                    inertia[row][col] += rad3 * ((r2 + tof * rad2) * unity - vec[row] * vec[col]);
                }
            }
        }

        let det = inertia[0][0] * (inertia[1][1] * inertia[2][2] - inertia[1][2] * inertia[2][1])
            - inertia[0][1] * (inertia[1][0] * inertia[2][2] - inertia[1][2] * inertia[2][0])
            + inertia[0][2] * (inertia[1][0] * inertia[2][1] - inertia[1][1] * inertia[2][0]);
        let adet = ((det.powf(1.0 / 3.0)) / (tof * volume)).sqrt().max(1.0e-12);

        let a = inertia;
        let factor = (250.0 / (48.0 * volume.powi(3) * adet.powi(5)))
            * (-0.5 * self.parameters.keps() * alpbet * qtotal * qtotal / adet.powi(2));
        let aderiv = [
            [
                a[0][0] * (a[1][1] + a[2][2]) - a[0][1].powi(2) - a[0][2].powi(2),
                a[0][1] * a[2][2] - a[0][2] * a[1][2],
                a[0][2] * a[1][1] - a[0][1] * a[2][1],
            ],
            [
                a[0][1] * a[2][2] - a[0][2] * a[1][2],
                a[1][1] * (a[0][0] + a[2][2]) - a[0][1].powi(2) - a[1][2].powi(2),
                a[0][0] * a[1][2] - a[0][1] * a[0][2],
            ],
            [
                a[0][2] * a[1][1] - a[0][1] * a[2][1],
                a[0][0] * a[1][2] - a[0][1] * a[0][2],
                a[2][2] * (a[0][0] + a[1][1]) - a[0][2].powi(2) - a[1][2].powi(2),
            ],
        ];

        for (idx, position) in structure.positions.iter().enumerate() {
            let radius = radii[idx];
            let rad3 = radius.powi(3);
            let vec = [
                position.x - center[0],
                position.y - center[1],
                position.z - center[2],
            ];
            for axis in 0..3 {
                gradient[[idx, axis]] += rad3
                    * (aderiv[axis][0] * vec[0]
                        + aderiv[axis][1] * vec[1]
                        + aderiv[axis][2] * vec[2])
                    * factor;
            }
        }
    }

    fn compute_energy_from_cache(&self, cache: &AlpbRuntimeCache) -> Real {
        0.5 * cache.vat.dot(&cache.qscratch)
    }

    fn charge_potential_from_cache(&self, cache: &AlpbRuntimeCache) -> Array1<Real> {
        cache.vat.clone()
    }

    fn wavefunction_charges<'a>(
        &self,
        structure: &Structure,
        wavefunction: &'a Wavefunction,
    ) -> crate::error::Result<&'a Array1<Real>> {
        let charges = wavefunction.qat.first().ok_or_else(|| {
            TbliteError::InvalidInput(
                "ALPB interaction requires atomic charges in the wavefunction".into(),
            )
        })?;
        if charges.len() != structure.natoms {
            return Err(TbliteError::InvalidInput(format!(
                "ALPB interaction charge dimension mismatch: charges={} natoms={}",
                charges.len(),
                structure.natoms
            )));
        }
        Ok(charges)
    }

    fn effective_charges(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
    ) -> (Array1<Real>, Option<Array1<Real>>, Option<Array3<Real>>) {
        if !self.use_cm5 {
            return (charges.clone(), None, None);
        }
        let cm5 = Cm5Correction::new(self.parameters.solvent.clone(), structure.natoms);
        let (cm5_charges, dcm5dr) = cm5.get_cm5_charges(structure);
        let effective = charges + &cm5_charges;
        (effective, Some(cm5_charges), Some(dcm5dr))
    }

    fn effective_state_charges(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: Option<&SolvationState>,
    ) -> (Array1<Real>, Option<Array1<Real>>, Option<Array3<Real>>) {
        if !self.use_cm5 {
            return (charges.clone(), None, None);
        }
        if let Some(state) = state {
            if state.cm5_charges.len() == structure.natoms
                && state.cm5_charges.iter().any(|value| value.abs() > 0.0)
            {
                let cm5 = state.cm5_charges.clone();
                let effective = charges + &cm5;
                let derivs = Cm5Correction::new(self.parameters.solvent.clone(), structure.natoms)
                    .get_cm5_charges(structure)
                    .1;
                return (effective, Some(cm5), Some(derivs));
            }
        }
        self.effective_charges(structure, charges)
    }

    fn effective_wavefunction_charges(
        &self,
        structure: &Structure,
        wavefunction: &Wavefunction,
        cache: Option<&AlpbRuntimeCache>,
    ) -> crate::error::Result<(Array1<Real>, Option<Array3<Real>>)> {
        let charges = self.wavefunction_charges(structure, wavefunction)?;
        if !self.use_cm5 {
            return Ok((charges.clone(), None));
        }
        let (cm5_charges, dcm5dr) = if let Some(cache) = cache {
            if let (Some(cm5), Some(derivs)) = (&cache.cm5_charges, &cache.dcm5dr) {
                (cm5.clone(), derivs.clone())
            } else {
                let cm5 = Cm5Correction::new(self.parameters.solvent.clone(), structure.natoms);
                cm5.get_cm5_charges(structure)
            }
        } else {
            let cm5 = Cm5Correction::new(self.parameters.solvent.clone(), structure.natoms);
            cm5.get_cm5_charges(structure)
        };
        Ok((charges + &cm5_charges, Some(dcm5dr)))
    }

    fn runtime_cache_for_charges(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
    ) -> Result<AlpbRuntimeCache> {
        let (qscratch, cm5_charges, dcm5dr) = self.effective_charges(structure, charges);
        self.build_runtime_cache(structure, qscratch, cm5_charges, dcm5dr)
    }

    fn runtime_cache_for_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: Option<&SolvationState>,
    ) -> Result<AlpbRuntimeCache> {
        if let Some(cache) = self.runtime_cache_from_state(state) {
            return Ok(cache.clone());
        }
        let (qscratch, cm5_charges, dcm5dr) =
            self.effective_state_charges(structure, charges, state);
        self.build_runtime_cache(structure, qscratch, cm5_charges, dcm5dr)
    }

    fn interaction_cache<'a>(
        &self,
        cache: &'a mut ContainerCache,
    ) -> crate::error::Result<&'a mut AlpbRuntimeCache> {
        cache
            .raw
            .as_deref_mut()
            .and_then(|raw| raw.downcast_mut::<AlpbRuntimeCache>())
            .ok_or_else(|| {
                TbliteError::InvalidInput(
                    "ALPB interaction cache is not initialized; call update() first".into(),
                )
            })
    }

    fn gradient_from_cached_data(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        radii: &Array1<Real>,
        brdr: &Array3<Real>,
        shape_radii: &Array1<Real>,
    ) -> Result<Array2<Real>> {
        let nat = structure.natoms;
        let keps = self.parameters.keps();
        let mut gradient = Array2::zeros((nat, 3));
        let mut d_edbr: Array1<Real> = Array1::zeros(nat);

        for i in 0..nat {
            for j in 0..i {
                let vec = [
                    structure.positions[i].x - structure.positions[j].x,
                    structure.positions[i].y - structure.positions[j].y,
                    structure.positions[i].z - structure.positions[j].z,
                ];
                let r1 = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
                if r1 <= 1.0e-12 {
                    continue;
                }
                let qq = charges[i] * charges[j];
                match self.kernel {
                    BornKernel::Still => {
                        let aa = radii[i] * radii[j];
                        if aa <= 1.0e-12 {
                            continue;
                        }
                        let r2 = r1 * r1;
                        let dd = 0.25 * r2 / aa;
                        let expd = (-dd).exp();
                        let fgb2 = r2 + aa * expd;
                        let dfgb2 = 1.0 / fgb2;
                        let dfgb = dfgb2.sqrt();
                        let dfgb3 = dfgb2 * dfgb * keps;

                        let direct = (1.0 - 0.25 * expd) * dfgb3 * qq;
                        gradient[[i, 0]] -= direct * vec[0];
                        gradient[[i, 1]] -= direct * vec[1];
                        gradient[[i, 2]] -= direct * vec[2];
                        gradient[[j, 0]] += direct * vec[0];
                        gradient[[j, 1]] += direct * vec[1];
                        gradient[[j, 2]] += direct * vec[2];

                        let bp = -0.5 * expd * (1.0 + dd) * dfgb3;
                        d_edbr[i] += radii[j] * bp * qq;
                        d_edbr[j] += radii[i] * bp * qq;
                    }
                    BornKernel::P16 => {
                        let ab = (radii[i] * radii[j]).sqrt();
                        if ab <= 1.0e-12 {
                            continue;
                        }
                        let arg1 = ab / (ab + ZETA_P16_O16 * r1);
                        let arg16 = Self::p16_arg16(ab, r1);
                        let fgb = r1 + ab * arg16;
                        let dfgb = 1.0 / fgb;
                        let dfgb2 = dfgb * dfgb;

                        let ap = (1.0 - ZETA_P16 * arg1 * arg16) * dfgb2;
                        let direct = ap * keps * qq / r1;
                        gradient[[i, 0]] -= direct * vec[0];
                        gradient[[i, 1]] -= direct * vec[1];
                        gradient[[i, 2]] -= direct * vec[2];
                        gradient[[j, 0]] += direct * vec[0];
                        gradient[[j, 1]] += direct * vec[1];
                        gradient[[j, 2]] += direct * vec[2];

                        let bp = -0.5 * (r1 * ZETA_P16 / ab * arg1 + 1.0) / ab * arg16 * dfgb2;
                        d_edbr[i] += radii[j] * bp * keps * qq;
                        d_edbr[j] += radii[i] * bp * keps * qq;
                    }
                }
            }
        }

        for i in 0..nat {
            let bp = 1.0 / radii[i];
            let qq = charges[i] * bp;
            d_edbr[i] += -0.5 * keps * qq * bp * charges[i];
        }

        for wrt_atom in 0..nat {
            for target in 0..nat {
                for axis in 0..3 {
                    gradient[[wrt_atom, axis]] += brdr[[axis, wrt_atom, target]] * d_edbr[target];
                }
            }
        }

        self.add_adet_gradient(structure, shape_radii, charges, &mut gradient);
        Ok(gradient)
    }
}

impl InteractionType for AlpbModel {
    fn label(&self) -> &'static str {
        "alpb/gbsa reaction field model"
    }

    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::atom_resolved()
    }

    fn update(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> crate::error::Result<()> {
        let (cm5_charges, dcm5dr) = if self.use_cm5 {
            let cm5 = Cm5Correction::new(self.parameters.solvent.clone(), structure.natoms);
            let (charges, derivs) = cm5.get_cm5_charges(structure);
            (Some(charges), Some(derivs))
        } else {
            (None, None)
        };
        let qscratch = Array1::zeros(structure.natoms);
        let runtime = self.build_runtime_cache(structure, qscratch, cm5_charges, dcm5dr)?;
        cache.raw = Some(Box::new(runtime));
        Ok(())
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> crate::error::Result<Real> {
        let cache = self.interaction_cache(cache)?;
        let (charges, _) =
            self.effective_wavefunction_charges(structure, wavefunction, Some(cache))?;
        cache.qscratch = charges;
        cache.vat = Self::apply_screening_matrix(&cache.jmat, &cache.qscratch);
        Ok(self.compute_energy_from_cache(cache))
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        potential: &mut ScfPotentialScratch,
    ) -> crate::error::Result<()> {
        let cache = self.interaction_cache(cache)?;
        let (charges, _) =
            self.effective_wavefunction_charges(structure, wavefunction, Some(cache))?;
        cache.qscratch = charges;
        cache.vat = Self::apply_screening_matrix(&cache.jmat, &cache.qscratch);
        for (atom, value) in cache.vat.iter().copied().enumerate().take(structure.natoms) {
            potential.vat[[atom, 0]] += value;
        }
        Ok(())
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        gradient: &mut Array2<Real>,
        _sigma: &mut Array2<Real>,
    ) -> crate::error::Result<()> {
        let cache = self.interaction_cache(cache)?;
        let (charges, dcm5dr) =
            self.effective_wavefunction_charges(structure, wavefunction, Some(cache))?;
        cache.qscratch = charges;
        cache.vat = Self::apply_screening_matrix(&cache.jmat, &cache.qscratch);
        let mut contribution = self.gradient_from_cached_data(
            structure,
            &cache.qscratch,
            &cache.radii,
            &cache.brdr,
            &cache.shape_radii,
        )?;
        if let Some(dcm5dr) = dcm5dr.as_ref() {
            for grad_atom in 0..structure.natoms {
                for axis in 0..3 {
                    for atom_idx in 0..structure.natoms {
                        contribution[[grad_atom, axis]] +=
                            dcm5dr[[axis, grad_atom, atom_idx]] * cache.vat[atom_idx];
                    }
                }
            }
        }
        *gradient += &contribution;
        Ok(())
    }

    fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> crate::error::Result<InteractionResults> {
        let energy = self.get_energy(ctx, structure, cache, wavefunction)?;
        Ok(InteractionResults {
            label: Some(self.label().to_string()),
            energy: Some(energy),
            solvation_model: Some(self.model_type().name().to_string()),
            solvation_energy: Some(energy),
            solvation_energy_elec: Some(energy),
            solvation_energy_cds: Some(0.0),
            solvation_energy_cm5: Some(0.0),
            solvation_energy_shift: Some(0.0),
        })
    }
}

fn canonical_reference_solvent_name(name: &str) -> Option<&'static str> {
    let normalized: String = name
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect();
    match normalized.as_str() {
        "acetone" => Some("acetone"),
        "acetonitrile" => Some("acetonitrile"),
        "aniline" => Some("aniline"),
        "benzaldehyde" => Some("benzaldehyde"),
        "benzene" => Some("benzene"),
        "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride" => Some("ch2cl2"),
        "chcl3" | "chloroform" => Some("chcl3"),
        "cs2" | "carbondisulfide" => Some("cs2"),
        "dioxane" => Some("dioxane"),
        "dmf" | "dimethylformamide" => Some("dmf"),
        "dmso" | "dimethylsulfoxide" => Some("dmso"),
        "ethanol" => Some("ethanol"),
        "ether" | "diethylether" => Some("ether"),
        "ethylacetate" => Some("ethylacetate"),
        "furan" | "furane" => Some("furane"),
        "hexadecane" => Some("hexadecane"),
        "hexane" | "nhexan" | "nhexane" => Some("hexane"),
        "h2o" | "water" => Some("water"),
        "methanol" => Some("methanol"),
        "nitromethane" => Some("nitromethane"),
        "octanol" => Some("octanol"),
        "phenol" => Some("phenol"),
        "tetrahydrofuran" | "thf" => Some("thf"),
        "toluene" => Some("toluene"),
        "woctanol" => Some("woctanol"),
        _ => None,
    }
}

fn reference_parameter_file(flavor: AlpbFlavor, solvent: &str) -> Option<&'static str> {
    match (flavor, solvent) {
        (AlpbFlavor::Alpb, "acetone") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_acetone.fh"
        )),
        (AlpbFlavor::Alpb, "acetonitrile") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_acetonitrile.fh"
        )),
        (AlpbFlavor::Alpb, "aniline") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_aniline.fh"
        )),
        (AlpbFlavor::Alpb, "benzaldehyde") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_benzaldehyde.fh"
        )),
        (AlpbFlavor::Alpb, "benzene") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_benzene.fh"
        )),
        (AlpbFlavor::Alpb, "ch2cl2") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_ch2cl2.fh"
        )),
        (AlpbFlavor::Alpb, "chcl3") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_chcl3.fh"
        )),
        (AlpbFlavor::Alpb, "cs2") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_cs2.fh"
        )),
        (AlpbFlavor::Alpb, "dioxane") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_dioxane.fh"
        )),
        (AlpbFlavor::Alpb, "dmf") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_dmf.fh"
        )),
        (AlpbFlavor::Alpb, "dmso") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_dmso.fh"
        )),
        (AlpbFlavor::Alpb, "ethanol") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_ethanol.fh"
        )),
        (AlpbFlavor::Alpb, "ether") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_ether.fh"
        )),
        (AlpbFlavor::Alpb, "ethylacetate") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_ethylacetate.fh"
        )),
        (AlpbFlavor::Alpb, "furane") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_furane.fh"
        )),
        (AlpbFlavor::Alpb, "hexadecane") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_hexadecane.fh"
        )),
        (AlpbFlavor::Alpb, "hexane") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_hexane.fh"
        )),
        (AlpbFlavor::Alpb, "methanol") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_methanol.fh"
        )),
        (AlpbFlavor::Alpb, "nitromethane") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_nitromethane.fh"
        )),
        (AlpbFlavor::Alpb, "octanol") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_octanol.fh"
        )),
        (AlpbFlavor::Alpb, "phenol") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_phenol.fh"
        )),
        (AlpbFlavor::Alpb, "thf") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_thf.fh"
        )),
        (AlpbFlavor::Alpb, "toluene") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_toluene.fh"
        )),
        (AlpbFlavor::Alpb, "water") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_water.fh"
        )),
        (AlpbFlavor::Alpb, "woctanol") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_woctanol.fh"
        )),
        (AlpbFlavor::Gbsa, "acetone") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_acetone.fh"
        )),
        (AlpbFlavor::Gbsa, "acetonitrile") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_acetonitrile.fh"
        )),
        (AlpbFlavor::Gbsa, "benzene") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_benzene.fh"
        )),
        (AlpbFlavor::Gbsa, "ch2cl2") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_ch2cl2.fh"
        )),
        (AlpbFlavor::Gbsa, "chcl3") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_chcl3.fh"
        )),
        (AlpbFlavor::Gbsa, "cs2") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_cs2.fh"
        )),
        (AlpbFlavor::Gbsa, "dmf") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_dmf.fh"
        )),
        (AlpbFlavor::Gbsa, "dmso") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_dmso.fh"
        )),
        (AlpbFlavor::Gbsa, "ether") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_ether.fh"
        )),
        (AlpbFlavor::Gbsa, "hexane") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_hexane.fh"
        )),
        (AlpbFlavor::Gbsa, "methanol") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_methanol.fh"
        )),
        (AlpbFlavor::Gbsa, "thf") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_thf.fh"
        )),
        (AlpbFlavor::Gbsa, "toluene") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_toluene.fh"
        )),
        (AlpbFlavor::Gbsa, "water") => Some(include_str!(
            "../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_water.fh"
        )),
        _ => None,
    }
}

fn parse_reference_alpb_data(file: &str, symbol: &str) -> Result<ReferenceAlpbData> {
    let block = extract_reference_symbol_block(file, symbol)?;
    let values = parse_reference_real_values(block)?;
    if values.len() != 3 + ALPB_DESCREENING_LEN {
        return Err(Error::InvalidInput(format!(
            "Expected {} numeric ALPB values for {}, found {}",
            3 + ALPB_DESCREENING_LEN,
            symbol,
            values.len()
        )));
    }

    Ok(ReferenceAlpbData {
        epsilon: values[0],
        born_scaling: values[1],
        born_offset: values[2] * ALPB_OFFSET_SCALE,
        descreening: Array1::from(values[3..].to_vec()),
    })
}

fn extract_reference_symbol_block<'a>(file: &'a str, symbol: &str) -> Result<&'a str> {
    let needle = format!(":: {} = alpb_parameter", symbol);
    let symbol_start = file.find(&needle).ok_or_else(|| {
        Error::InvalidInput(format!("Missing ALPB/GBSA parameter symbol {}", symbol))
    })?;
    let open = file[symbol_start..]
        .find('(')
        .map(|idx| symbol_start + idx)
        .ok_or_else(|| {
            Error::InvalidInput(format!("Malformed ALPB/GBSA parameter block {}", symbol))
        })?;

    let mut depth = 0usize;
    let mut close = None;
    for (offset, ch) in file[open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                if depth == 0 {
                    return Err(Error::InvalidInput(format!(
                        "Unbalanced ALPB/GBSA parameter block {}",
                        symbol
                    )));
                }
                depth -= 1;
                if depth == 0 {
                    close = Some(open + offset);
                    break;
                }
            }
            _ => {}
        }
    }

    let close = close.ok_or_else(|| {
        Error::InvalidInput(format!("Unterminated ALPB/GBSA parameter block {}", symbol))
    })?;
    Ok(&file[open + 1..close])
}

fn parse_reference_real_values(block: &str) -> Result<Vec<Real>> {
    let mut normalized = String::with_capacity(block.len());
    let block = block.replace("_wp", "");
    for ch in block.chars() {
        if ch.is_ascii_digit() || matches!(ch, '+' | '-' | '.') {
            normalized.push(ch);
        } else if matches!(ch, 'd' | 'D' | 'e' | 'E') {
            normalized.push('e');
        } else {
            normalized.push(' ');
        }
    }

    normalized
        .split_whitespace()
        .map(|token| {
            token.parse::<Real>().map_err(|_| {
                Error::InvalidInput(format!(
                    "Failed to parse ALPB/GBSA numeric token '{}'",
                    token
                ))
            })
        })
        .collect()
}

impl SolvationModel for AlpbModel {
    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::atom_resolved()
    }

    fn model_type(&self) -> SolvationModelType {
        match self.flavor {
            AlpbFlavor::Alpb => SolvationModelType::Alpb,
            AlpbFlavor::Gbsa => SolvationModelType::Gbsa,
        }
    }

    fn solvent(&self) -> &Solvent {
        &self.parameters.solvent
    }

    fn calculate(&self, structure: &Structure, charges: &Array1<Real>) -> Result<SolvationState> {
        let mut state = SolvationState::new(structure.natoms, self.parameters.solvent.clone());
        let runtime = self.runtime_cache_for_charges(structure, charges)?;
        state.born_radii = runtime.radii.clone();
        if let Some(cm5) = runtime.cm5_charges.clone() {
            state.cm5_charges = cm5;
        }
        let energy = self.compute_energy_from_cache(&runtime);
        state.energy_elec = energy;
        state.energy = energy;
        state.alpb_cache = Some(runtime);
        Ok(state)
    }

    fn atom_potential(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: Option<&SolvationState>,
    ) -> Result<Option<Array1<Real>>> {
        let runtime = self.runtime_cache_for_state(structure, charges, state)?;
        Ok(Some(self.charge_potential_from_cache(&runtime)))
    }

    fn gradient(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let state = self.calculate(structure, charges)?;
        self.gradient_from_state(structure, charges, &state, charge_derivs)
    }

    fn gradient_from_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: &SolvationState,
        _charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let runtime = self.runtime_cache_for_state(structure, charges, Some(state))?;
        let mut gradient = self.gradient_from_cached_data(
            structure,
            &runtime.qscratch,
            &runtime.radii,
            &runtime.brdr,
            &runtime.shape_radii,
        )?;
        if let Some(dcm5dr) = runtime.dcm5dr.as_ref() {
            for grad_atom in 0..structure.natoms {
                for axis in 0..3 {
                    for atom_idx in 0..structure.natoms {
                        gradient[[grad_atom, axis]] +=
                            dcm5dr[[axis, grad_atom, atom_idx]] * runtime.vat[atom_idx];
                    }
                }
            }
        }
        Ok(gradient)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::container::ContainerCache;
    use crate::context::Context;
    use crate::scf::potential::ScfPotentialScratch;
    use crate::wavefunction::Wavefunction;
    use mctc::io::Element;
    use nalgebra::Point3;
    use ndarray::array;

    fn create_test_structure() -> Structure {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        Structure::new(elements, positions).unwrap()
    }

    fn wavefunction_with_charges(charges: Array1<Real>) -> Wavefunction {
        let mut wavefunction = Wavefunction::default();
        wavefunction.qat = vec![charges];
        wavefunction
    }

    #[test]
    fn test_alpb_distance_function() {
        let model = AlpbModel::new(Solvent::water());
        let r: Real = 5.0;
        let r_i: Real = 2.0;
        let r_j: Real = 2.0;
        let ab = (r_i * r_j).sqrt();
        let arg1 = ab / (ab + ZETA_P16_O16 * r);
        let expected = r + ab * arg1.powi(16);
        let actual = model.p16_screening_distance(r, r_i, r_j);
        assert!((actual - expected).abs() < 1.0e-12);
    }

    #[test]
    fn test_still_distance_function() {
        let mut params = AlpbParameters::new(Solvent::water());
        params.kernel = BornKernel::Still;
        let model = AlpbModel::with_parameters(params);
        let r: Real = 5.0;
        let r_i: Real = 2.0;
        let r_j: Real = 3.0;
        let aa = r_i * r_j;
        let expected = (r * r + aa * (-(0.25 * r * r / aa)).exp()).sqrt();
        let actual = model.still_screening_distance(r, r_i, r_j);
        assert!((actual - expected).abs() < 1.0e-12);
    }

    #[test]
    fn test_alpb_model_creation() {
        let model = AlpbModel::new(Solvent::water());
        assert_eq!(model.model_type(), SolvationModelType::Alpb);
        assert_eq!(model.solvent().name, "Water");
        assert_eq!(model.born_parameters.radius_source, RadiusSource::Cosmo);
        assert!(!model.use_cm5);
        assert_eq!(
            SolvationModel::variable_info(&model),
            PotentialInfo::atom_resolved()
        );
    }

    #[test]
    fn test_gfn1_reference_model_enables_cm5() {
        let model = AlpbModel::gfn1_alpb(Solvent::water()).unwrap();
        assert!(model.use_cm5);
        assert_eq!(model.kernel, BornKernel::P16);

        let gbsa = AlpbModel::gfn1_gbsa(Solvent::water()).unwrap();
        assert!(gbsa.use_cm5);
        assert_eq!(gbsa.kernel, BornKernel::Still);
    }

    #[test]
    fn test_load_gfn2_alpb_reference_parameters() {
        let params = AlpbParameters::gfn2_alpb(Solvent::water()).unwrap();
        assert!((params.epsilon - 80.2).abs() < 1.0e-12);
        assert!((params.born_scaling - 1.474_386_78).abs() < 1.0e-10);
        assert!((params.born_offset - 0.0).abs() < 1.0e-12);
        assert_eq!(params.kernel, BornKernel::P16);
        assert!(params.use_alpb_correction);
        assert_eq!(params.radius_source, RadiusSource::D3);
        let descreening = params.descreening.as_ref().unwrap();
        assert_eq!(descreening.len(), ALPB_DESCREENING_LEN);
        assert!((descreening[0] - 0.186_781_16).abs() < 1.0e-8);
        assert!((descreening[1] - 1.998_548_36).abs() < 1.0e-8);
    }

    #[test]
    fn test_load_gfn2_gbsa_reference_parameters() {
        let params = AlpbParameters::gfn2_gbsa(Solvent::water()).unwrap();
        assert!((params.epsilon - 80.2).abs() < 1.0e-12);
        assert!((params.born_scaling - 1.552_438_17).abs() < 1.0e-10);
        assert!((params.born_offset - 0.130_326_36 * ALPB_OFFSET_SCALE).abs() < 1.0e-10);
        assert_eq!(params.kernel, BornKernel::Still);
        assert!(!params.use_alpb_correction);
        assert_eq!(params.radius_source, RadiusSource::D3);
        let descreening = params.descreening.as_ref().unwrap();
        assert_eq!(descreening.len(), ALPB_DESCREENING_LEN);
        assert!((descreening[0] - 0.718_938_69).abs() < 1.0e-8);
        assert!((descreening[1] - 2.060_286_47).abs() < 1.0e-8);
    }

    #[test]
    fn test_reference_alias_resolution() {
        let alias = Solvent::new("h2o", 1.0, 1.0, 1.0, 298.15, 0.0, 0.0, 0.0);
        let canonical = AlpbParameters::gfn1_alpb(Solvent::water()).unwrap();
        let from_alias = AlpbParameters::gfn1_alpb(alias).unwrap();
        assert!((canonical.epsilon - from_alias.epsilon).abs() < 1.0e-12);
        assert!((canonical.born_scaling - from_alias.born_scaling).abs() < 1.0e-12);
        assert!((canonical.born_offset - from_alias.born_offset).abs() < 1.0e-12);
        for (lhs, rhs) in canonical
            .descreening
            .as_ref()
            .unwrap()
            .iter()
            .zip(from_alias.descreening.as_ref().unwrap().iter())
        {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_reference_model_propagates_born_parameters() {
        let model = AlpbModel::gfn2_gbsa(Solvent::water()).unwrap();
        assert_eq!(model.model_type(), SolvationModelType::Gbsa);
        assert_eq!(model.kernel, BornKernel::Still);
        assert!((model.born_parameters.born_scale - 1.552_438_17).abs() < 1.0e-10);
        assert!(
            (model.born_parameters.born_offset - 0.130_326_36 * ALPB_OFFSET_SCALE).abs() < 1.0e-10
        );
        assert_eq!(model.born_parameters.radius_source, RadiusSource::D3);
        assert!(model.born_parameters.descreening.is_some());
    }

    #[test]
    fn test_with_parameters_propagates_still_kernel() {
        let mut params = AlpbParameters::new(Solvent::water());
        params.kernel = BornKernel::Still;
        let model = AlpbModel::with_parameters(params);
        assert_eq!(model.kernel, BornKernel::Still);
    }

    #[test]
    fn test_alpb_shape_term_uses_born_radius_source() {
        let model = AlpbModel::new(Solvent::water());
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let born = BornRadii::new(model.born_parameters.clone(), &structure).unwrap();
        let expected = AlpbModel::adet_from_radii(&structure, &born.vdwr);
        let (_, _, shape_radii) = model.scaled_born_data(&structure).unwrap();
        let actual = AlpbModel::adet_from_radii(&structure, &shape_radii);
        let element_radii = Array1::from(
            structure
                .elements
                .iter()
                .map(|element| element.vdw_radius())
                .collect::<Vec<_>>(),
        );
        let raw_element = AlpbModel::adet_from_radii(&structure, &element_radii);

        assert!((actual - expected).abs() < 1.0e-12);
        assert!((expected - raw_element).abs() > 1.0e-6);
    }

    #[test]
    fn test_alpb_calculation() {
        let model = AlpbModel::new(Solvent::water());
        let structure = create_test_structure();
        let charges = array![0.5, -0.5];
        let state = model.calculate(&structure, &charges).unwrap();
        assert!(state.energy.is_finite());
        assert!(state.energy < 0.0);
        assert!(state.born_radii.iter().all(|radius| *radius > 0.0));
    }

    #[test]
    fn test_alpb_gradient_from_cached_state_matches_direct_gradient() {
        let model = AlpbModel::new(Solvent::water());
        let structure = create_test_structure();
        let charges = array![0.5, -0.5];
        let state = model.calculate(&structure, &charges).unwrap();
        let cached = model
            .gradient_from_state(&structure, &charges, &state, None)
            .unwrap();
        let direct = model.gradient(&structure, &charges, None).unwrap();
        assert_eq!(cached.shape(), direct.shape());
        for (lhs, rhs) in cached.iter().zip(direct.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-10);
        }
    }

    #[test]
    fn test_alpb_atom_potential_matches_energy_finite_difference() {
        let model = AlpbModel::new(Solvent::water());
        let structure = create_test_structure();
        let charges = array![0.5, -0.5];
        let state = model.calculate(&structure, &charges).unwrap();
        let potential = model
            .atom_potential(&structure, &charges, Some(&state))
            .unwrap()
            .unwrap();

        let delta = 1.0e-6;
        for atom in 0..charges.len() {
            let mut plus = charges.clone();
            let mut minus = charges.clone();
            plus[atom] += delta;
            minus[atom] -= delta;
            let e_plus = model.calculate(&structure, &plus).unwrap().energy;
            let e_minus = model.calculate(&structure, &minus).unwrap().energy;
            let numerical = (e_plus - e_minus) / (2.0 * delta);
            assert!(
                (potential[atom] - numerical).abs() < 1.0e-5,
                "atom {atom}: analytical {}, numerical {}",
                potential[atom],
                numerical
            );
        }
    }

    #[test]
    fn test_alpb_atom_potential_uses_cached_radii() {
        let model = AlpbModel::new(Solvent::water());
        let structure = create_test_structure();
        let charges = array![0.5, -0.5];
        let state = model.calculate(&structure, &charges).unwrap();
        let cached = model
            .atom_potential(&structure, &charges, Some(&state))
            .unwrap()
            .unwrap();
        let direct = model
            .atom_potential(&structure, &charges, None)
            .unwrap()
            .unwrap();
        assert_eq!(cached.len(), direct.len());
        for (lhs, rhs) in cached.iter().zip(direct.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-10);
        }
    }

    #[test]
    fn test_alpb_get_potential_populates_scratch_atom_channel() {
        let model = AlpbModel::new(Solvent::water());
        let structure = create_test_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let wavefunction = wavefunction_with_charges(array![0.5, -0.5]);
        let mut cache = ContainerCache::new();
        model.update(&structure, &mut cache).unwrap();
        let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);

        model
            .get_potential(
                &Context::default(),
                &structure,
                &mut cache,
                &wavefunction,
                &mut potential,
            )
            .unwrap();

        let runtime = cache
            .raw
            .as_ref()
            .and_then(|raw| raw.downcast_ref::<AlpbRuntimeCache>())
            .expect("ALPB runtime cache");
        for atom in 0..structure.natoms {
            assert!((potential.vat[[atom, 0]] - runtime.vat[atom]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_alpb_gradient_finite_difference() {
        let model = AlpbModel::new(Solvent::water());
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements.clone(), positions.clone()).unwrap();
        let charges = array![-0.5, 0.5];
        let analytical = model.gradient(&structure, &charges, None).unwrap();

        let delta = 1.0e-5;
        let mut numerical = Array2::zeros((2, 3));
        for atom in 0..2 {
            for coord in 0..3 {
                let mut plus = positions.clone();
                let mut minus = positions.clone();
                match coord {
                    0 => {
                        plus[atom].x += delta;
                        minus[atom].x -= delta;
                    }
                    1 => {
                        plus[atom].y += delta;
                        minus[atom].y -= delta;
                    }
                    _ => {
                        plus[atom].z += delta;
                        minus[atom].z -= delta;
                    }
                }
                let struct_plus = Structure::new(elements.clone(), plus).unwrap();
                let struct_minus = Structure::new(elements.clone(), minus).unwrap();
                let e_plus = model.calculate(&struct_plus, &charges).unwrap().energy;
                let e_minus = model.calculate(&struct_minus, &charges).unwrap().energy;
                numerical[[atom, coord]] = (e_plus - e_minus) / (2.0 * delta);
            }
        }

        for i in 0..2 {
            for d in 0..3 {
                let diff = (analytical[[i, d]] - numerical[[i, d]]).abs();
                let max_val = analytical[[i, d]].abs().max(numerical[[i, d]].abs());
                let rel = if max_val > 1.0e-10 {
                    diff / max_val
                } else {
                    diff
                };
                assert!(rel < 0.2 || diff < 1.0e-3);
            }
        }
    }

    #[test]
    fn test_gradient_translational_invariance_alpb() {
        let model = AlpbModel::new(Solvent::water());
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let charges = array![-0.5, 0.5];
        let gradient = model.gradient(&structure, &charges, None).unwrap();
        let total = [
            gradient.column(0).sum(),
            gradient.column(1).sum(),
            gradient.column(2).sum(),
        ];
        let norm = (total[0] * total[0] + total[1] * total[1] + total[2] * total[2]).sqrt();
        assert!(norm < 1.0e-2);
    }

    #[test]
    fn test_still_kernel_gradient_finite_difference() {
        let mut params = AlpbParameters::new(Solvent::water());
        params.kernel = BornKernel::Still;
        let model = AlpbModel::with_parameters(params);
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements.clone(), positions.clone()).unwrap();
        let charges = array![-0.5, 0.5];
        let analytical = model.gradient(&structure, &charges, None).unwrap();

        let delta = 1.0e-5;
        let mut numerical = Array2::zeros((2, 3));
        for atom in 0..2 {
            for coord in 0..3 {
                let mut plus = positions.clone();
                let mut minus = positions.clone();
                match coord {
                    0 => {
                        plus[atom].x += delta;
                        minus[atom].x -= delta;
                    }
                    1 => {
                        plus[atom].y += delta;
                        minus[atom].y -= delta;
                    }
                    _ => {
                        plus[atom].z += delta;
                        minus[atom].z -= delta;
                    }
                }
                let struct_plus = Structure::new(elements.clone(), plus).unwrap();
                let struct_minus = Structure::new(elements.clone(), minus).unwrap();
                let e_plus = model.calculate(&struct_plus, &charges).unwrap().energy;
                let e_minus = model.calculate(&struct_minus, &charges).unwrap().energy;
                numerical[[atom, coord]] = (e_plus - e_minus) / (2.0 * delta);
            }
        }

        for i in 0..2 {
            for d in 0..3 {
                let diff = (analytical[[i, d]] - numerical[[i, d]]).abs();
                let max_val = analytical[[i, d]].abs().max(numerical[[i, d]].abs());
                let rel = if max_val > 1.0e-10 {
                    diff / max_val
                } else {
                    diff
                };
                assert!(rel < 0.2 || diff < 1.0e-3);
            }
        }
    }

    #[test]
    fn test_alpb_interaction_requires_update() {
        let model = AlpbModel::new(Solvent::water());
        let structure = create_test_structure();
        let wavefunction = wavefunction_with_charges(array![0.5, -0.5]);
        let err = model
            .get_energy(
                &Context::default(),
                &structure,
                &mut ContainerCache::new(),
                &wavefunction,
            )
            .unwrap_err();
        assert!(format!("{err}").contains("call update() first"));
    }

    #[test]
    fn test_alpb_interaction_energy_matches_state_energy() {
        let model = AlpbModel::new(Solvent::water());
        let structure = create_test_structure();
        let charges = array![0.5, -0.5];
        let wavefunction = wavefunction_with_charges(charges.clone());
        let state = model.calculate(&structure, &charges).unwrap();
        let mut cache = ContainerCache::new();
        model.update(&structure, &mut cache).unwrap();

        let interaction_energy = model
            .get_energy(&Context::default(), &structure, &mut cache, &wavefunction)
            .unwrap();

        assert!((interaction_energy - state.energy).abs() < 1.0e-12);
    }
}
