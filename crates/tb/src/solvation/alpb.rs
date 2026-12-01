//! ALPB (Analytical Linearized Poisson-Boltzmann) solvation model.
//!
//! Reference: `tblite/src/tblite/solvation/alpb.f90`

use mctc::env::{Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

use super::born::{BornParameters, BornRadii, RadiusSource};
use super::data::alpb::load_alpb_parameters;
use super::{SolvationModel, SolvationModelType, SolvationState, Solvent};
use crate::container::{ContainerCache, InteractionResults, InteractionType};
use crate::context::Context;
use crate::electronic::ElectronicState;
use crate::error::Error as TbliteError;
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;

#[cfg(test)]
const ZETA_P16: Real = 1.028;
#[cfg(test)]
const ZETA_P16_O16: Real = ZETA_P16 / 16.0;
#[cfg(test)]
const BOHR_PER_ANGSTROM: Real = solvation::radii::TBLITE_ANGSTROM_TO_BOHR;
#[cfg(test)]
const ALPB_OFFSET_SCALE: Real = 0.1 * BOHR_PER_ANGSTROM;
#[cfg(test)]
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
}

/// Upstream method family used for selecting ALPB/GBSA parameter tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlpbReferenceMethod {
    Gfn2,
}

/// Possible generalized-Born interaction kernels from the upstream ALPB model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BornKernel {
    Still,
    P16,
}

/// Input for ALPB solvation.
///
/// Mirrors upstream `alpb_input` from `tblite/src/tblite/solvation/alpb.f90`.
#[derive(Debug, Clone)]
pub struct AlpbInput {
    /// Dielectric constant.
    pub dielectric_const: Real,
    /// Scaling factor for Born radii.
    pub born_scale: Real,
    /// Offset parameter for Born radii integration.
    pub born_offset: Real,
    /// Van-der-Waals radii for all species.
    pub rvdw: Option<Array1<Real>>,
    /// Dielectric descreening parameter.
    pub descreening: Option<Array1<Real>>,
    /// Interaction kernel.
    pub kernel: BornKernel,
    /// Use analytical linearized Poisson-Boltzmann model.
    pub alpb: bool,
    /// Solvent for parameter selection.
    pub solvent: Solvent,
}

impl AlpbInput {
    pub fn new(solvent: Solvent) -> Self {
        Self {
            dielectric_const: solvent.epsilon,
            born_scale: 1.0,
            born_offset: 0.0,
            rvdw: None,
            descreening: None,
            kernel: BornKernel::P16,
            alpb: true,
            solvent,
        }
    }

    pub fn with_alpb(mut self, alpb: bool) -> Self {
        self.alpb = alpb;
        if !alpb {
            self.kernel = BornKernel::Still;
        }
        self
    }

    pub fn with_kernel(mut self, kernel: BornKernel) -> Self {
        self.kernel = kernel;
        self
    }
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
        let data = load_alpb_parameters(solvent.name, method, flavor)?;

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

    pub fn gfn2_gbsa(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn2, AlpbFlavor::Gbsa)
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
}

#[derive(Debug, Clone)]
pub struct AlpbRuntimeCache {
    pub jmat: Array2<Real>,
    pub vat: Array1<Real>,
    pub radii: Array1<Real>,
    pub brdr: Array3<Real>,
    pub shape_radii: Array1<Real>,
    pub qscratch: Array1<Real>,
    prepared: Option<solvation::alpb::PreparedAlpb>,
}

impl AlpbModel {
    #[cfg(test)]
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
        }
    }

    /// Create a new model from the upstream tblite ALPB/GBSA parameter tables.
    pub fn from_reference(
        solvent: Solvent,
        method: AlpbReferenceMethod,
        flavor: AlpbFlavor,
    ) -> Result<Self> {
        Ok(Self::with_parameters(AlpbParameters::from_reference(solvent, method, flavor)?))
    }

    pub fn gfn2_alpb(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn2, AlpbFlavor::Alpb)
    }

    pub fn gfn2_gbsa(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, AlpbReferenceMethod::Gfn2, AlpbFlavor::Gbsa)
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

    #[cfg(test)]
    fn scaled_born_data(
        &self,
        structure: &Structure,
    ) -> Result<(Array1<Real>, Array3<Real>, Array1<Real>)> {
        let born_calculator = BornRadii::new(self.born_parameters.clone(), structure)?;
        let shape_radii = born_calculator.vdwr.clone();
        let (radii, gradients) = born_calculator.calculate_with_gradient(structure)?;
        Ok((radii, gradients, shape_radii))
    }

    #[cfg(test)]
    fn adet_from_radii(structure: &Structure, radii: &Array1<Real>) -> Real {
        let positions: Vec<[f64; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        solvation::alpb::adet(&positions, radii.as_slice().unwrap())
    }

    fn prepare_leaf(&self, structure: &Structure) -> Result<solvation::alpb::PreparedAlpb> {
        let born_calculator = BornRadii::new(self.born_parameters.clone(), structure)?;
        let positions: Vec<[f64; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        let leaf_born = solvation::born::BornRadii::prepare_resolved(
            &positions,
            born_calculator.vdwr.as_slice().unwrap(),
            born_calculator.rho.as_slice().unwrap(),
            born_calculator.svdw.as_slice().unwrap(),
            born_calculator.born_scale,
            born_calculator.obc,
            born_calculator.lrcut,
        )
        .map_err(|err| mctc::env::Error::InvalidInput(err.to_string()))?;
        let leaf_kernel = match self.kernel {
            BornKernel::Still => solvation::BornKernel::Still,
            BornKernel::P16 => solvation::BornKernel::P16,
        };
        solvation::alpb::PreparedAlpb::prepare_from_born(
            &positions,
            leaf_born,
            self.parameters.epsilon,
            leaf_kernel,
            self.parameters.use_alpb_correction,
        )
        .map_err(|err| mctc::env::Error::InvalidInput(err.to_string()))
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
    ) -> Result<AlpbRuntimeCache> {
        let nat = structure.natoms;
        if nat == 0 {
            return Ok(AlpbRuntimeCache {
                jmat: Array2::zeros((0, 0)),
                vat: Array1::zeros(0),
                radii: Array1::zeros(0),
                brdr: Array3::zeros((3, 0, 0)),
                shape_radii: Array1::zeros(0),
                qscratch,
                prepared: None,
            });
        }
        let prepared = self.prepare_leaf(structure)?;
        let radii = Array1::from_vec(prepared.born_radii().to_vec());
        let shape_radii = Array1::from_vec(prepared.born().intrinsic_radii().to_vec());
        let brdr = Array3::from_shape_vec((3, nat, nat), prepared.born().derivatives_tensor())
            .map_err(|err| mctc::env::Error::InvalidInput(err.to_string()))?;
        let resp = prepared.response_matrix();
        let mut jmat = Array2::zeros((nat, nat));
        for i in 0..nat {
            for j in 0..nat {
                jmat[[i, j]] = resp[(i, j)];
            }
        }
        let vat = Self::apply_screening_matrix(&jmat, &qscratch);
        Ok(AlpbRuntimeCache {
            jmat,
            vat,
            radii,
            brdr,
            shape_radii,
            qscratch,
            prepared: Some(prepared),
        })
    }

    fn runtime_cache_from_state<'a>(
        &self,
        state: Option<&'a SolvationState>,
    ) -> Option<&'a AlpbRuntimeCache> {
        state.and_then(|state| state.alpb_cache.as_ref())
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
        wavefunction: &'a ElectronicState,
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

    fn runtime_cache_for_charges(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
    ) -> Result<AlpbRuntimeCache> {
        self.build_runtime_cache(structure, charges.clone())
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
        self.build_runtime_cache(structure, charges.clone())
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

    fn gradient_from_cache(
        &self,
        structure: &Structure,
        cache: &AlpbRuntimeCache,
    ) -> Result<Array2<Real>> {
        let nat = structure.natoms;
        if nat == 0 {
            return Ok(Array2::zeros((0, 3)));
        }
        let prepared = match cache.prepared.as_ref() {
            Some(p) => std::borrow::Cow::Borrowed(p),
            None => std::borrow::Cow::Owned(self.prepare_leaf(structure)?),
        };
        let charges = cache.qscratch.as_slice().ok_or_else(|| {
            mctc::env::Error::InvalidInput("ALPB charge buffer is not contiguous".into())
        })?;
        let eval = prepared
            .evaluate_fixed_charges(charges, solvation::DerivativeOrder::Gradient)
            .map_err(|err| mctc::env::Error::InvalidInput(err.to_string()))?;
        let raw = eval.gradient.unwrap_or_default();
        let mut gradient = Array2::zeros((nat, 3));
        for i in 0..nat {
            gradient[[i, 0]] = raw[i][0];
            gradient[[i, 1]] = raw[i][1];
            gradient[[i, 2]] = raw[i][2];
        }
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
        let qscratch = Array1::zeros(structure.natoms);
        let runtime = self.build_runtime_cache(structure, qscratch)?;
        cache.raw = Some(Box::new(runtime));
        Ok(())
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> crate::error::Result<Real> {
        let cache = self.interaction_cache(cache)?;
        cache.qscratch.assign(self.wavefunction_charges(structure, wavefunction)?);
        cache.vat = Self::apply_screening_matrix(&cache.jmat, &cache.qscratch);
        Ok(self.compute_energy_from_cache(cache))
    }

    fn get_energy_energies(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> crate::error::Result<Array1<Real>> {
        let cache = self.interaction_cache(cache)?;
        cache.qscratch.assign(self.wavefunction_charges(structure, wavefunction)?);
        cache.vat = Self::apply_screening_matrix(&cache.jmat, &cache.qscratch);
        Ok((&cache.vat * &cache.qscratch) * 0.5)
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) -> crate::error::Result<()> {
        let cache = self.interaction_cache(cache)?;
        cache.qscratch.assign(self.wavefunction_charges(structure, wavefunction)?);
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
        wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        _sigma: &mut Array2<Real>,
    ) -> crate::error::Result<()> {
        let cache = self.interaction_cache(cache)?;
        cache.qscratch.assign(self.wavefunction_charges(structure, wavefunction)?);
        cache.vat = Self::apply_screening_matrix(&cache.jmat, &cache.qscratch);
        let contribution = self.gradient_from_cache(structure, cache)?;
        *gradient += &contribution;
        Ok(())
    }

    fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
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
        self.gradient_from_cache(structure, &runtime)
    }
}

/// Create a new ALPB solvation model.
///
/// Mirrors upstream `new_alpb` from `tblite/src/tblite/solvation/alpb.f90`.
pub fn new_alpb(input: AlpbInput, method: AlpbReferenceMethod) -> Result<AlpbModel> {
    let flavor = if input.alpb {
        AlpbFlavor::Alpb
    } else {
        AlpbFlavor::Gbsa
    };
    let mut model = AlpbModel::from_reference(input.solvent.clone(), method, flavor)?;
    if input.dielectric_const != input.solvent.epsilon {
        model.parameters.epsilon = input.dielectric_const;
    }
    model.parameters.kernel = input.kernel;
    let has_custom_born_parameters =
        input.born_scale != 1.0 || input.born_offset != 0.0 || input.descreening.is_some();
    if has_custom_born_parameters {
        model.parameters.born_scaling = input.born_scale;
        model.parameters.born_offset = input.born_offset;
        model.born_parameters.born_scale = input.born_scale;
        model.born_parameters.born_offset = input.born_offset;
        if let Some(descreening) = input.descreening {
            model.parameters.descreening = Some(descreening.clone());
            model.born_parameters.descreening = Some(descreening);
        }
    }
    model.kernel = input.kernel;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::container::ContainerCache;
    use crate::context::Context;
    use crate::electronic::ElectronicState;
    use crate::scf::potential::ScfPotentialScratch;
    use mctc::io::Element;
    use nalgebra::Point3;
    use ndarray::array;

    fn create_test_structure() -> Structure {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        Structure::new(elements, positions).unwrap()
    }

    fn wavefunction_with_charges(charges: Array1<Real>) -> ElectronicState {
        let mut wavefunction = ElectronicState::default();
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
        assert_eq!(
            SolvationModel::variable_info(&model),
            PotentialInfo::atom_resolved()
        );
    }

    #[test]
    fn test_new_alpb_mirrors_upstream_constructor_name() {
        let input = AlpbInput::new(Solvent::water()).with_kernel(BornKernel::Still);
        let model = new_alpb(input, AlpbReferenceMethod::Gfn2).unwrap();

        assert_eq!(model.model_type(), SolvationModelType::Alpb);
        assert_eq!(model.kernel, BornKernel::Still);
        assert_eq!(model.parameters.kernel, BornKernel::Still);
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
        let canonical = AlpbParameters::gfn2_alpb(Solvent::water()).unwrap();
        let from_alias = AlpbParameters::gfn2_alpb(alias).unwrap();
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
