//! CDS (cavity-dispersion-surface) solvation model.
//!
//! Reference: `tblite/src/tblite/solvation/cds.f90`

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

use crate::container::{ContainerCache, InteractionResults, InteractionType};
use crate::context::Context;
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;
use crate::wavefunction::Wavefunction;

use super::cm5::Cm5Correction;
use super::data::{canonical_solvent_key, get_vdw_rad_d3};
use super::input::MethodFamily;
use super::surface::SurfaceArea;
use super::{SolvationModel, SolvationModelType, SolvationState, Solvent};

const ANGSTROM_TO_BOHR: Real = 1.889_726_124_620_440_4;
const KCAL_TO_AU: Real = 0.0015936014376437039;

#[derive(Debug, Clone)]
struct CdsParameterSet {
    probe_radius: Real,
    tension: Array1<Real>,
    hbond: Array1<Real>,
}

/// CDS model parameters.
#[derive(Debug, Clone)]
pub struct CdsParameters {
    /// Solvent properties.
    pub solvent: Solvent,
    probe_radius: Real,
    tension: Array1<Real>,
    hbond: Array1<Real>,
}

impl CdsParameters {
    /// Create new CDS parameters from the bundled GFN2 ALPB tables.
    pub fn new(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, MethodFamily::Gfn2, true)
    }

    /// Create CDS parameters from the bundled upstream reference tables.
    pub fn from_reference(solvent: Solvent, method: MethodFamily, alpb: bool) -> Result<Self> {
        let params = load_cds_parameters(&solvent, method, alpb)?;
        Ok(Self {
            solvent,
            probe_radius: params.probe_radius,
            tension: params.tension,
            hbond: params.hbond,
        })
    }
}

/// CDS solvation model.
#[derive(Debug, Clone)]
pub struct CdsModel {
    /// Model parameters.
    pub parameters: CdsParameters,
    /// Surface area calculator.
    surface_area: SurfaceArea,
    /// GFN1 uses CM5-corrected charges in the hydrogen-bond term.
    use_cm5: bool,
}

#[derive(Debug, Clone)]
struct CdsInteractionCache {
    surface: Array1<Real>,
    dsdr: Array3<Real>,
    effective_charges: Array1<Real>,
    cm5_charges: Option<Array1<Real>>,
    dcm5dr: Option<Array3<Real>>,
}

impl CdsModel {
    /// Create a new CDS model with fitted GFN2 ALPB parameters.
    pub fn new(solvent: Solvent) -> Self {
        Self::try_new(solvent).expect("supported CDS solvent")
    }

    /// Fallible constructor for solvents without bundled CDS parameters.
    pub fn try_new(solvent: Solvent) -> Result<Self> {
        Self::from_reference(solvent, MethodFamily::Gfn2, true)
    }

    /// Constructor using the upstream method-family and ALPB/GBSA selection.
    pub fn from_reference(solvent: Solvent, method: MethodFamily, alpb: bool) -> Result<Self> {
        let params = CdsParameters::from_reference(solvent.clone(), method, alpb)?;
        let mut surface_area = SurfaceArea::with_grid_order(solvent, 230);
        surface_area.parameters.probe_radius = params.probe_radius;
        Ok(Self {
            parameters: params,
            surface_area,
            use_cm5: matches!(method, MethodFamily::Gfn1),
        })
    }

    /// Create CDS model for water.
    pub fn water() -> Self {
        Self::new(Solvent::water())
    }

    fn atom_parameter(table: &Array1<Real>, structure: &Structure, atom_idx: usize) -> Real {
        let atomic_number = structure.elements[atom_idx].atomic_number() as usize;
        if atomic_number == 0 || atomic_number > table.len() {
            0.0
        } else {
            table[atomic_number - 1]
        }
    }

    fn cds_radius_bohr(atomic_number: usize) -> Real {
        let radius = get_vdw_rad_d3(atomic_number);
        if radius > 0.0 {
            radius
        } else {
            0.0
        }
    }

    fn hbond_scale(&self, structure: &Structure, atom_idx: usize) -> Real {
        let atomic_number = structure.elements[atom_idx].atomic_number() as usize;
        let radius = Self::cds_radius_bohr(atomic_number);
        let probe = self.parameters.probe_radius * ANGSTROM_TO_BOHR;
        let area = 4.0 * std::f64::consts::PI * (radius + probe).powi(2);
        if area > 1.0e-12 {
            1.0 / area
        } else {
            0.0
        }
    }

    fn populate_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: &mut SolvationState,
    ) -> Result<()> {
        let (effective_charges, cm5_charges, _) = self.effective_charges(structure, charges);
        let (surface, _) = self.surface_area.calculate_with_derivatives(structure)?;
        state.surface_areas = surface.clone();
        if let Some(cm5) = cm5_charges {
            state.cm5_charges = cm5;
        }
        state.born_radii = structure
            .elements
            .iter()
            .map(|element| Self::cds_radius_bohr(element.atomic_number() as usize))
            .collect();

        let mut energy = 0.0;
        for atom_idx in 0..structure.natoms {
            let tension = Self::atom_parameter(&self.parameters.tension, structure, atom_idx);
            energy += surface[atom_idx] * tension;
            let hbond = Self::atom_parameter(&self.parameters.hbond, structure, atom_idx);
            if hbond != 0.0 {
                let scaled_hbond = self.hbond_scale(structure, atom_idx) * hbond;
                energy += scaled_hbond
                    * surface[atom_idx]
                    * effective_charges[atom_idx]
                    * effective_charges[atom_idx];
            }
        }

        state.energy_cds = energy;
        state.energy = energy;
        Ok(())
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

    fn charge_potential(
        &self,
        structure: &Structure,
        effective_charges: &Array1<Real>,
        surface: &Array1<Real>,
    ) -> Array1<Real> {
        let mut potential = Array1::zeros(structure.natoms);
        for atom_idx in 0..structure.natoms {
            let hbond = Self::atom_parameter(&self.parameters.hbond, structure, atom_idx);
            if hbond != 0.0 {
                let scaled_hbond = self.hbond_scale(structure, atom_idx) * hbond;
                potential[atom_idx] =
                    2.0 * scaled_hbond * surface[atom_idx] * effective_charges[atom_idx];
            }
        }
        potential
    }

    fn wavefunction_charges<'a>(
        &self,
        structure: &Structure,
        wavefunction: &'a Wavefunction,
    ) -> crate::error::Result<&'a Array1<Real>> {
        let charges = wavefunction.qat.first().ok_or_else(|| {
            crate::error::Error::InvalidInput(
                "CDS interaction requires atomic charges in the wavefunction".into(),
            )
        })?;
        if charges.len() != structure.natoms {
            return Err(crate::error::Error::InvalidInput(format!(
                "CDS interaction charge dimension mismatch: charges={} natoms={}",
                charges.len(),
                structure.natoms
            )));
        }
        Ok(charges)
    }

    fn interaction_cache<'a>(
        &self,
        cache: &'a mut ContainerCache,
    ) -> crate::error::Result<&'a mut CdsInteractionCache> {
        cache
            .raw
            .as_deref_mut()
            .and_then(|raw| raw.downcast_mut::<CdsInteractionCache>())
            .ok_or_else(|| {
                crate::error::Error::InvalidInput(
                    "CDS interaction cache is not initialized; call update() first".into(),
                )
            })
    }

    fn update_cache_from_charges(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        cache: &mut CdsInteractionCache,
    ) {
        let (effective, cm5_charges, dcm5dr) = self.effective_charges(structure, charges);
        cache.effective_charges = effective;
        cache.cm5_charges = cm5_charges;
        cache.dcm5dr = dcm5dr;
    }

    fn nonsc_energy_from_cache(&self, structure: &Structure, cache: &CdsInteractionCache) -> Real {
        let mut energy = 0.0;
        for atom_idx in 0..structure.natoms {
            let tension = Self::atom_parameter(&self.parameters.tension, structure, atom_idx);
            energy += cache.surface[atom_idx] * tension;
        }
        energy
    }

    fn scf_energy_from_cache(&self, structure: &Structure, cache: &CdsInteractionCache) -> Real {
        let mut energy = 0.0;
        for atom_idx in 0..structure.natoms {
            let hbond = Self::atom_parameter(&self.parameters.hbond, structure, atom_idx);
            if hbond != 0.0 {
                let scaled_hbond = self.hbond_scale(structure, atom_idx) * hbond;
                energy += scaled_hbond
                    * cache.surface[atom_idx]
                    * cache.effective_charges[atom_idx]
                    * cache.effective_charges[atom_idx];
            }
        }
        energy
    }
}

impl SolvationModel for CdsModel {
    fn variable_info(&self) -> PotentialInfo {
        if self.parameters.hbond.iter().any(|value| value.abs() > 0.0) {
            PotentialInfo::atom_resolved()
        } else {
            PotentialInfo::default()
        }
    }

    fn model_type(&self) -> SolvationModelType {
        SolvationModelType::Cds
    }

    fn solvent(&self) -> &Solvent {
        &self.parameters.solvent
    }

    fn calculate(&self, structure: &Structure, charges: &Array1<Real>) -> Result<SolvationState> {
        let mut state = SolvationState::new(structure.natoms, self.parameters.solvent.clone());
        self.populate_state(structure, charges, &mut state)?;
        Ok(state)
    }

    fn atom_potential(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: Option<&SolvationState>,
    ) -> Result<Option<Array1<Real>>> {
        if !self.parameters.hbond.iter().any(|value| value.abs() > 0.0) {
            return Ok(None);
        }

        let (effective_charges, _, _) = self.effective_charges(structure, charges);
        let surface = if let Some(state) = state {
            if state.surface_areas.iter().any(|value| value.abs() > 0.0) {
                state.surface_areas.clone()
            } else {
                self.surface_area.calculate(structure)?
            }
        } else {
            self.surface_area.calculate(structure)?
        };
        Ok(Some(self.charge_potential(
            structure,
            &effective_charges,
            &surface,
        )))
    }

    fn gradient(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        _charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let (effective_charges, _, dcm5dr) = self.effective_charges(structure, charges);
        let (surface, dsdr) = self.surface_area.calculate_with_derivatives(structure)?;
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let hbond_potential = self.charge_potential(structure, &effective_charges, &surface);
        for atom_idx in 0..structure.natoms {
            let mut weight = Self::atom_parameter(&self.parameters.tension, structure, atom_idx);
            let hbond = Self::atom_parameter(&self.parameters.hbond, structure, atom_idx);
            if hbond != 0.0 {
                let scaled_hbond = self.hbond_scale(structure, atom_idx) * hbond;
                weight += scaled_hbond * effective_charges[atom_idx] * effective_charges[atom_idx];
            }
            let _ = surface[atom_idx];
            for grad_atom in 0..structure.natoms {
                for axis in 0..3 {
                    gradient[[grad_atom, axis]] += dsdr[[axis, grad_atom, atom_idx]] * weight;
                }
            }
        }
        if let Some(dcm5dr) = dcm5dr {
            for grad_atom in 0..structure.natoms {
                for atom_idx in 0..structure.natoms {
                    for axis in 0..3 {
                        gradient[[grad_atom, axis]] +=
                            dcm5dr[[axis, grad_atom, atom_idx]] * hbond_potential[atom_idx];
                    }
                }
            }
        }
        Ok(gradient)
    }
}

impl InteractionType for CdsModel {
    fn label(&self) -> &'static str {
        "cds contribution to solvation"
    }

    fn variable_info(&self) -> PotentialInfo {
        <Self as SolvationModel>::variable_info(self)
    }

    fn update(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> crate::error::Result<()> {
        let (surface, dsdr) = self.surface_area.calculate_with_derivatives(structure)?;
        cache.raw = Some(Box::new(CdsInteractionCache {
            surface,
            dsdr,
            effective_charges: Array1::zeros(structure.natoms),
            cm5_charges: None,
            dcm5dr: None,
        }));
        Ok(())
    }

    fn get_engrad_nonsc(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        gradient: Option<&mut Array2<Real>>,
        _sigma: Option<&mut Array2<Real>>,
    ) -> crate::error::Result<Real> {
        let cache = self.interaction_cache(cache)?;
        if let Some(gradient) = gradient {
            for atom_idx in 0..structure.natoms {
                let tension = Self::atom_parameter(&self.parameters.tension, structure, atom_idx);
                for grad_atom in 0..structure.natoms {
                    for axis in 0..3 {
                        gradient[[grad_atom, axis]] +=
                            cache.dsdr[[axis, grad_atom, atom_idx]] * tension;
                    }
                }
            }
        }
        Ok(self.nonsc_energy_from_cache(structure, cache))
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> crate::error::Result<Real> {
        if !self.parameters.hbond.iter().any(|value| value.abs() > 0.0) {
            return Ok(0.0);
        }
        let charges = self.wavefunction_charges(structure, wavefunction)?;
        let cache = self.interaction_cache(cache)?;
        self.update_cache_from_charges(structure, charges, cache);
        Ok(self.scf_energy_from_cache(structure, cache))
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        potential: &mut ScfPotentialScratch,
    ) -> crate::error::Result<()> {
        if !self.parameters.hbond.iter().any(|value| value.abs() > 0.0) {
            return Ok(());
        }
        let charges = self.wavefunction_charges(structure, wavefunction)?;
        let cache = self.interaction_cache(cache)?;
        self.update_cache_from_charges(structure, charges, cache);
        let vat = self.charge_potential(structure, &cache.effective_charges, &cache.surface);
        for (atom, value) in vat.iter().copied().enumerate().take(structure.natoms) {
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
        if !self.parameters.hbond.iter().any(|value| value.abs() > 0.0) {
            return Ok(());
        }
        let charges = self.wavefunction_charges(structure, wavefunction)?;
        let cache = self.interaction_cache(cache)?;
        self.update_cache_from_charges(structure, charges, cache);
        let hbond_potential =
            self.charge_potential(structure, &cache.effective_charges, &cache.surface);
        for atom_idx in 0..structure.natoms {
            let hbond = Self::atom_parameter(&self.parameters.hbond, structure, atom_idx);
            if hbond == 0.0 {
                continue;
            }
            let scaled_hbond = self.hbond_scale(structure, atom_idx) * hbond;
            let weight = scaled_hbond
                * cache.effective_charges[atom_idx]
                * cache.effective_charges[atom_idx];
            for grad_atom in 0..structure.natoms {
                for axis in 0..3 {
                    gradient[[grad_atom, axis]] += cache.dsdr[[axis, grad_atom, atom_idx]] * weight;
                }
            }
        }
        if let Some(dcm5dr) = cache.dcm5dr.as_ref() {
            for grad_atom in 0..structure.natoms {
                for atom_idx in 0..structure.natoms {
                    for axis in 0..3 {
                        gradient[[grad_atom, axis]] +=
                            dcm5dr[[axis, grad_atom, atom_idx]] * hbond_potential[atom_idx];
                    }
                }
            }
        }
        Ok(())
    }

    fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> crate::error::Result<InteractionResults> {
        let nonsc = self.get_engrad_nonsc(ctx, structure, cache, None, None)?;
        let scf = self.get_energy(ctx, structure, cache, wavefunction)?;
        Ok(InteractionResults {
            label: Some(self.label().to_string()),
            energy: Some(nonsc + scf),
            solvation_model: Some(self.model_type().name().to_string()),
            solvation_energy: Some(nonsc + scf),
            solvation_energy_elec: Some(0.0),
            solvation_energy_cds: Some(nonsc + scf),
            solvation_energy_cm5: Some(0.0),
            solvation_energy_shift: Some(0.0),
        })
    }
}

fn parse_parameter_block(src: &str, symbol: &str) -> Result<CdsParameterSet> {
    let start = src
        .find(symbol)
        .ok_or_else(|| Error::InvalidInput(format!("Missing CDS parameter block: {}", symbol)))?;
    let tail = &src[start..];
    let end = tail
        .find("type(cds_parameter),parameter ::")
        .unwrap_or(tail.len());
    let block = &tail[..end];

    let ctor = block.find("cds_parameter").ok_or_else(|| {
        Error::InvalidInput(format!(
            "Missing cds_parameter constructor in block {}",
            symbol
        ))
    })?;
    let args = &block[ctor..];
    let open = args.find('(').ok_or_else(|| {
        Error::InvalidInput(format!("Missing opening parenthesis in block {}", symbol))
    })?;
    let close = args.rfind(')').ok_or_else(|| {
        Error::InvalidInput(format!("Missing closing parenthesis in block {}", symbol))
    })?;
    let values_src = &args[open + 1..close];

    let mut cleaned = String::with_capacity(values_src.len());
    for ch in values_src.chars() {
        let keep = ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+' | 'e' | 'E');
        if keep {
            cleaned.push(ch);
        } else {
            cleaned.push(' ');
        }
    }
    let mut values = Vec::new();
    for token in cleaned.split_whitespace() {
        if token.chars().any(|ch| ch.is_ascii_digit()) {
            if let Ok(value) = token.parse::<Real>() {
                values.push(value);
            }
        }
    }
    if values.len() < 1 + 94 + 94 {
        return Err(Error::InvalidInput(format!(
            "Incomplete CDS parameter block {} ({} values)",
            symbol,
            values.len()
        )));
    }

    Ok(CdsParameterSet {
        probe_radius: values[0],
        tension: Array1::from_vec(values[1..95].iter().map(|value| value * 1.0e-5).collect()),
        hbond: Array1::from_vec(
            values[95..189]
                .iter()
                .map(|value| -KCAL_TO_AU * value * value)
                .collect(),
        ),
    })
}

macro_rules! cds_block {
    ($file:literal, $symbol:literal) => {
        parse_parameter_block(include_str!($file), $symbol)
    };
}

fn load_cds_parameters(
    solvent: &Solvent,
    method: MethodFamily,
    alpb: bool,
) -> Result<CdsParameterSet> {
    let normalized = canonical_solvent_key(&solvent.name);
    match (method, alpb, normalized.as_str()) {
        (MethodFamily::Gfn2, true, "water" | "h2o") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_water.fh",
            "gfn2_alpb_water"
        ),
        (MethodFamily::Gfn2, true, "methanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_methanol.fh",
            "gfn2_alpb_methanol"
        ),
        (MethodFamily::Gfn2, true, "hexane" | "nhexan" | "nhexane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_hexane.fh",
            "gfn2_alpb_hexane"
        ),
        (MethodFamily::Gfn2, true, "aniline") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_aniline.fh",
            "gfn2_alpb_aniline"
        ),
        (MethodFamily::Gfn2, true, "benzaldehyde") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_benzaldehyde.fh",
            "gfn2_alpb_benzaldehyde"
        ),
        (MethodFamily::Gfn2, true, "benzene") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_benzene.fh",
            "gfn2_alpb_benzene"
        ),
        (
            MethodFamily::Gfn2,
            true,
            "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride",
        ) => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ch2cl2.fh",
            "gfn2_alpb_ch2cl2"
        ),
        (MethodFamily::Gfn2, true, "toluene") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_toluene.fh",
            "gfn2_alpb_toluene"
        ),
        (MethodFamily::Gfn2, true, "acetone") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_acetone.fh",
            "gfn2_alpb_acetone"
        ),
        (MethodFamily::Gfn2, true, "chcl3" | "chloroform") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_chcl3.fh",
            "gfn2_alpb_chcl3"
        ),
        (MethodFamily::Gfn2, true, "cs2" | "carbondisulfide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_cs2.fh",
            "gfn2_alpb_cs2"
        ),
        (MethodFamily::Gfn2, true, "dioxane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dioxane.fh",
            "gfn2_alpb_dioxane"
        ),
        (MethodFamily::Gfn2, true, "acetonitrile") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_acetonitrile.fh",
            "gfn2_alpb_acetonitrile"
        ),
        (MethodFamily::Gfn2, true, "dmf" | "dimethylformamide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dmf.fh",
            "gfn2_alpb_dmf"
        ),
        (MethodFamily::Gfn2, true, "dmso" | "dimethylsulfoxide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dmso.fh",
            "gfn2_alpb_dmso"
        ),
        (MethodFamily::Gfn2, true, "ether" | "diethylether") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ether.fh",
            "gfn2_alpb_ether"
        ),
        (MethodFamily::Gfn2, true, "tetrahydrofuran" | "thf") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_thf.fh",
            "gfn2_alpb_thf"
        ),
        (MethodFamily::Gfn2, true, "ethylacetate") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ethylacetate.fh",
            "gfn2_alpb_ethylacetate"
        ),
        (MethodFamily::Gfn2, true, "ethanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ethanol.fh",
            "gfn2_alpb_ethanol"
        ),
        (MethodFamily::Gfn2, true, "furane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_furane.fh",
            "gfn2_alpb_furane"
        ),
        (MethodFamily::Gfn2, true, "hexadecane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_hexadecane.fh",
            "gfn2_alpb_hexadecane"
        ),
        (MethodFamily::Gfn2, true, "nitromethane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_nitromethane.fh",
            "gfn2_alpb_nitromethane"
        ),
        (MethodFamily::Gfn2, true, "octanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_octanol.fh",
            "gfn2_alpb_octanol"
        ),
        (MethodFamily::Gfn2, true, "phenol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_phenol.fh",
            "gfn2_alpb_phenol"
        ),
        (MethodFamily::Gfn2, true, "woctanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_woctanol.fh",
            "gfn2_alpb_woctanol"
        ),
        (MethodFamily::Gfn1, true, "water" | "h2o") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_water.fh",
            "gfn1_alpb_water"
        ),
        (MethodFamily::Gfn1, true, "methanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_methanol.fh",
            "gfn1_alpb_methanol"
        ),
        (MethodFamily::Gfn1, true, "hexane" | "nhexan" | "nhexane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_hexane.fh",
            "gfn1_alpb_hexane"
        ),
        (MethodFamily::Gfn1, true, "aniline") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_aniline.fh",
            "gfn1_alpb_aniline"
        ),
        (MethodFamily::Gfn1, true, "benzaldehyde") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_benzaldehyde.fh",
            "gfn1_alpb_benzaldehyde"
        ),
        (MethodFamily::Gfn1, true, "benzene") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_benzene.fh",
            "gfn1_alpb_benzene"
        ),
        (
            MethodFamily::Gfn1,
            true,
            "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride",
        ) => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ch2cl2.fh",
            "gfn1_alpb_ch2cl2"
        ),
        (MethodFamily::Gfn1, true, "toluene") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_toluene.fh",
            "gfn1_alpb_toluene"
        ),
        (MethodFamily::Gfn1, true, "acetone") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_acetone.fh",
            "gfn1_alpb_acetone"
        ),
        (MethodFamily::Gfn1, true, "chcl3" | "chloroform") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_chcl3.fh",
            "gfn1_alpb_chcl3"
        ),
        (MethodFamily::Gfn1, true, "cs2" | "carbondisulfide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_cs2.fh",
            "gfn1_alpb_cs2"
        ),
        (MethodFamily::Gfn1, true, "dioxane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dioxane.fh",
            "gfn1_alpb_dioxane"
        ),
        (MethodFamily::Gfn1, true, "acetonitrile") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_acetonitrile.fh",
            "gfn1_alpb_acetonitrile"
        ),
        (MethodFamily::Gfn1, true, "dmf" | "dimethylformamide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dmf.fh",
            "gfn1_alpb_dmf"
        ),
        (MethodFamily::Gfn1, true, "dmso" | "dimethylsulfoxide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dmso.fh",
            "gfn1_alpb_dmso"
        ),
        (MethodFamily::Gfn1, true, "ether" | "diethylether") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ether.fh",
            "gfn1_alpb_ether"
        ),
        (MethodFamily::Gfn1, true, "tetrahydrofuran" | "thf") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_thf.fh",
            "gfn1_alpb_thf"
        ),
        (MethodFamily::Gfn1, true, "ethylacetate") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ethylacetate.fh",
            "gfn1_alpb_ethylacetate"
        ),
        (MethodFamily::Gfn1, true, "ethanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ethanol.fh",
            "gfn1_alpb_ethanol"
        ),
        (MethodFamily::Gfn1, true, "furane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_furane.fh",
            "gfn1_alpb_furane"
        ),
        (MethodFamily::Gfn1, true, "hexadecane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_hexadecane.fh",
            "gfn1_alpb_hexadecane"
        ),
        (MethodFamily::Gfn1, true, "nitromethane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_nitromethane.fh",
            "gfn1_alpb_nitromethane"
        ),
        (MethodFamily::Gfn1, true, "octanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_octanol.fh",
            "gfn1_alpb_octanol"
        ),
        (MethodFamily::Gfn1, true, "phenol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_phenol.fh",
            "gfn1_alpb_phenol"
        ),
        (MethodFamily::Gfn1, true, "woctanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_woctanol.fh",
            "gfn1_alpb_woctanol"
        ),
        (MethodFamily::Gfn2, false, "water" | "h2o") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_water.fh",
            "gfn2_water"
        ),
        (MethodFamily::Gfn2, false, "methanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_methanol.fh",
            "gfn2_methanol"
        ),
        (MethodFamily::Gfn2, false, "hexane" | "nhexan" | "nhexane") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_hexane.fh",
            "gfn2_hexane"
        ),
        (MethodFamily::Gfn2, false, "benzene") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_benzene.fh",
            "gfn2_benzene"
        ),
        (
            MethodFamily::Gfn2,
            false,
            "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride",
        ) => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_ch2cl2.fh",
            "gfn2_ch2cl2"
        ),
        (MethodFamily::Gfn2, false, "acetone") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_acetone.fh",
            "gfn2_acetone"
        ),
        (MethodFamily::Gfn2, false, "chcl3" | "chloroform") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_chcl3.fh",
            "gfn2_chcl3"
        ),
        (MethodFamily::Gfn2, false, "cs2" | "carbondisulfide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_cs2.fh",
            "gfn2_cs2"
        ),
        (MethodFamily::Gfn2, false, "acetonitrile") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_acetonitrile.fh",
            "gfn2_acetonitrile"
        ),
        (MethodFamily::Gfn2, false, "dmf" | "dimethylformamide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_dmf.fh",
            "gfn2_dmf"
        ),
        (MethodFamily::Gfn2, false, "dmso" | "dimethylsulfoxide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_dmso.fh",
            "gfn2_dmso"
        ),
        (MethodFamily::Gfn2, false, "ether" | "diethylether") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_ether.fh",
            "gfn2_ether"
        ),
        (MethodFamily::Gfn2, false, "tetrahydrofuran" | "thf") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_thf.fh",
            "gfn2_thf"
        ),
        (MethodFamily::Gfn2, false, "toluene") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_toluene.fh",
            "gfn2_toluene"
        ),
        (MethodFamily::Gfn1, false, "water" | "h2o") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_water.fh",
            "gfn1_water"
        ),
        (MethodFamily::Gfn1, false, "methanol") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_methanol.fh",
            "gfn1_methanol"
        ),
        (MethodFamily::Gfn1, false, "benzene") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_benzene.fh",
            "gfn1_benzene"
        ),
        (
            MethodFamily::Gfn1,
            false,
            "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride",
        ) => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_ch2cl2.fh",
            "gfn1_ch2cl2"
        ),
        (MethodFamily::Gfn1, false, "acetone") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_acetone.fh",
            "gfn1_acetone"
        ),
        (MethodFamily::Gfn1, false, "chcl3" | "chloroform") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_chcl3.fh",
            "gfn1_chcl3"
        ),
        (MethodFamily::Gfn1, false, "cs2" | "carbondisulfide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_cs2.fh",
            "gfn1_cs2"
        ),
        (MethodFamily::Gfn1, false, "acetonitrile") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_acetonitrile.fh",
            "gfn1_acetonitrile"
        ),
        (MethodFamily::Gfn1, false, "dmso" | "dimethylsulfoxide") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_dmso.fh",
            "gfn1_dmso"
        ),
        (MethodFamily::Gfn1, false, "ether" | "diethylether") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_ether.fh",
            "gfn1_ether"
        ),
        (MethodFamily::Gfn1, false, "tetrahydrofuran" | "thf") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_thf.fh",
            "gfn1_thf"
        ),
        (MethodFamily::Gfn1, false, "toluene") => cds_block!(
            "../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_toluene.fh",
            "gfn1_toluene"
        ),
        (method, alpb, other) => Err(Error::InvalidInput(format!(
            "Unsupported CDS solvent parameters for {} ({:?}, alpb={})",
            other, method, alpb
        ))),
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
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::Point3;
    use ndarray::array;

    fn hydrogen_dimer() -> Structure {
        Structure {
            natoms: 2,
            elements: vec![Element::Hydrogen, Element::Hydrogen],
            positions: vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.5, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        }
    }

    fn wavefunction_with_charges(charges: Array1<Real>) -> Wavefunction {
        let mut wavefunction = Wavefunction::default();
        wavefunction.qat = vec![charges];
        wavefunction
    }

    #[test]
    fn test_cds_creation() {
        let cds = CdsModel::new(Solvent::water());
        assert_eq!(cds.parameters.solvent.name, "Water");
        assert!(cds.parameters.probe_radius > 0.0);
        assert_eq!(
            cds.surface_area.parameters.probe_radius,
            cds.parameters.probe_radius
        );
        assert_eq!(
            SolvationModel::variable_info(&cds),
            PotentialInfo::atom_resolved()
        );
    }

    #[test]
    fn test_cds_reference_loader_supports_gbsa() {
        let alpb = CdsModel::from_reference(Solvent::water(), MethodFamily::Gfn2, true).unwrap();
        let gbsa = CdsModel::from_reference(Solvent::water(), MethodFamily::Gfn2, false).unwrap();
        assert_ne!(alpb.parameters.tension, gbsa.parameters.tension);
    }

    #[test]
    fn test_cds_reference_loader_matches_gfn2_alpb_water_parameters() {
        let model = CdsModel::from_reference(Solvent::water(), MethodFamily::Gfn2, true).unwrap();
        assert!((model.parameters.probe_radius - 1.13409020).abs() < 1.0e-10);
        assert!((model.parameters.tension[0] - (-0.08533368e-5)).abs() < 1.0e-12);
        assert!((model.parameters.tension[6] - (-3.24932941e-5)).abs() < 1.0e-12);
        assert!(
            (model.parameters.hbond[0] - (-KCAL_TO_AU * 8.09964704f64.powi(2))).abs() < 1.0e-12
        );
        assert!(
            (model.parameters.hbond[6] - (-KCAL_TO_AU * 1.80633279f64.powi(2))).abs() < 1.0e-12
        );
    }

    #[test]
    fn test_cds_reference_loader_supports_dichlormethane_alias() {
        let solvent = Solvent::new(
            "dichlormethane",
            8.93,
            1.4241,
            1.3255,
            298.15,
            0.0265,
            0.0,
            0.0,
        );
        let model = CdsModel::from_reference(solvent, MethodFamily::Gfn2, true).unwrap();
        assert!(model.parameters.probe_radius > 0.0);
    }

    #[test]
    fn test_cds_reference_loader_uses_shared_solvent_aliases() {
        let mecn = Solvent::new("MeCN", 35.6881, 1.3442, 0.7768, 298.15, 0.0191, 25.0, 25.0);
        let furan = Solvent::new("furan", 2.0, 1.4, 0.0, 298.15, 0.0, 0.0, 0.0);
        let hexane = Solvent::new(
            "n-hexane", 1.8819, 1.3749, 0.6590, 298.15, 0.0184, 50.0, 50.0,
        );

        assert!(CdsModel::from_reference(mecn, MethodFamily::Gfn2, true).is_ok());
        assert!(CdsModel::from_reference(furan, MethodFamily::Gfn2, true).is_ok());
        assert!(CdsModel::from_reference(hexane, MethodFamily::Gfn2, false).is_ok());
    }

    #[test]
    fn test_cds_reference_loader_supports_constructor_backed_alpb_solvents() {
        let solvents = [
            Solvent::aniline(),
            Solvent::carbon_disulfide(),
            Solvent::ethyl_acetate(),
            Solvent::hexadecane(),
            Solvent::octanol(),
            Solvent::woctanol(),
        ];

        for solvent in solvents {
            let model = CdsModel::from_reference(solvent, MethodFamily::Gfn2, true).unwrap();
            assert!(model.parameters.probe_radius > 0.0);
        }
    }

    #[test]
    fn test_cds_reference_loader_supports_gbsa_constructor_matrix() {
        let solvents = [
            Solvent::water(),
            Solvent::methanol(),
            Solvent::acetone(),
            Solvent::dmso(),
            Solvent::tetrahydrofuran(),
            Solvent::toluene(),
            Solvent::benzene(),
            Solvent::chloroform(),
            Solvent::dichloromethane(),
            Solvent::carbon_disulfide(),
            Solvent::ethyl_ether(),
        ];

        for solvent in solvents {
            let gfn1 = CdsModel::from_reference(solvent.clone(), MethodFamily::Gfn1, false);
            let gfn2 = CdsModel::from_reference(solvent, MethodFamily::Gfn2, false);
            assert!(gfn2.is_ok());
            assert!(gfn1.is_ok());
        }

        assert!(CdsModel::from_reference(Solvent::hexane(), MethodFamily::Gfn2, false).is_ok());
        assert!(CdsModel::from_reference(Solvent::hexane(), MethodFamily::Gfn1, false).is_err());
        assert!(CdsModel::from_reference(
            Solvent::n_n_dimethylformamide(),
            MethodFamily::Gfn2,
            false
        )
        .is_ok());
        assert!(CdsModel::from_reference(
            Solvent::n_n_dimethylformamide(),
            MethodFamily::Gfn1,
            false
        )
        .is_err());
    }

    #[test]
    fn test_cds_calculate() {
        let structure = hydrogen_dimer();
        let charges = array![0.0, 0.0];
        let state = CdsModel::water().calculate(&structure, &charges).unwrap();
        assert_eq!(state.surface_areas.len(), 2);
        assert!(state.surface_areas[0] > 0.0);
        assert!(state.energy_cds.is_finite());
    }

    #[test]
    fn test_cds_get_potential_populates_scratch_atom_channel() {
        let model = CdsModel::new(Solvent::water());
        let structure = hydrogen_dimer();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let wavefunction = wavefunction_with_charges(array![0.4, -0.4]);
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

        let interaction_cache = cache
            .raw
            .as_ref()
            .and_then(|raw| raw.downcast_ref::<CdsInteractionCache>())
            .expect("CDS interaction cache");
        let expected = model.charge_potential(
            &structure,
            &interaction_cache.effective_charges,
            &interaction_cache.surface,
        );
        for atom in 0..structure.natoms {
            assert!((potential.vat[[atom, 0]] - expected[atom]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_cds_uses_d3_radii_for_hbond_prefactor_and_cached_radii() {
        let structure = hydrogen_dimer();
        let model = CdsModel::water();
        let state = model.calculate(&structure, &array![0.0, 0.0]).unwrap();
        let expected_radius = get_vdw_rad_d3(1);
        let expected_probe = model.parameters.probe_radius * ANGSTROM_TO_BOHR;
        let expected_scale =
            1.0 / (4.0 * std::f64::consts::PI * (expected_radius + expected_probe).powi(2));

        assert!((state.born_radii[0] - expected_radius).abs() < 1.0e-12);
        assert!((model.hbond_scale(&structure, 0) - expected_scale).abs() < 1.0e-12);
        assert!(
            (state.born_radii[0] - Element::Hydrogen.vdw_radius()).abs() > 1.0e-3,
            "CDS should use the upstream D3 radius rather than the generic element VdW radius",
        );
    }

    #[test]
    fn test_cds_gfn1_uses_cm5_charges() {
        let structure = Structure {
            natoms: 3,
            elements: vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            positions: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.757, 0.586, 0.0),
                Point3::new(-0.757, 0.586, 0.0),
            ],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };
        let charges = array![0.0, 0.0, 0.0];
        let state = CdsModel::from_reference(Solvent::water(), MethodFamily::Gfn1, true)
            .unwrap()
            .calculate(&structure, &charges)
            .unwrap();
        assert!(state.cm5_charges.iter().any(|value| value.abs() > 1.0e-10));
        assert!(state.energy_cds.is_finite());
    }

    #[test]
    fn test_cds_charge_potential_matches_energy_finite_difference() {
        let structure = hydrogen_dimer();
        let model = CdsModel::water();
        let charges = array![0.12, -0.08];
        let (effective, _, _) = model.effective_charges(&structure, &charges);
        let (surface, _) = model
            .surface_area
            .calculate_with_derivatives(&structure)
            .unwrap();
        let potential = model.charge_potential(&structure, &effective, &surface);

        let step = 1.0e-6;
        for atom_idx in 0..structure.natoms {
            let mut plus = charges.clone();
            plus[atom_idx] += step;
            let e_plus = model.calculate(&structure, &plus).unwrap().energy_cds;

            let mut minus = charges.clone();
            minus[atom_idx] -= step;
            let e_minus = model.calculate(&structure, &minus).unwrap().energy_cds;

            let finite_difference = (e_plus - e_minus) / (2.0 * step);
            assert!(
                (finite_difference - potential[atom_idx]).abs() < 1.0e-6,
                "atom {atom_idx}: finite-difference potential {finite_difference} != analytic {}",
                potential[atom_idx]
            );
        }
    }

    #[test]
    fn test_cds_gfn1_charge_potential_uses_cm5_effective_charges() {
        let structure = Structure {
            natoms: 3,
            elements: vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            positions: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.757, 0.586, 0.0),
                Point3::new(-0.757, 0.586, 0.0),
            ],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };
        let model = CdsModel::from_reference(Solvent::water(), MethodFamily::Gfn1, true).unwrap();
        let charges = array![0.1, -0.05, -0.05];
        let (effective, cm5, _) = model.effective_charges(&structure, &charges);
        let cm5 = cm5.expect("GFN1 CDS should enable CM5");
        let (surface, _) = model
            .surface_area
            .calculate_with_derivatives(&structure)
            .unwrap();
        let potential = model.charge_potential(&structure, &effective, &surface);

        assert!(cm5.iter().any(|value| value.abs() > 1.0e-10));
        for atom_idx in 0..structure.natoms {
            let hbond = CdsModel::atom_parameter(&model.parameters.hbond, &structure, atom_idx);
            if hbond == 0.0 {
                assert_eq!(potential[atom_idx], 0.0);
                continue;
            }
            let scaled_hbond = model.hbond_scale(&structure, atom_idx) * hbond;
            let expected = 2.0 * scaled_hbond * surface[atom_idx] * effective[atom_idx];
            assert!((potential[atom_idx] - expected).abs() < 1.0e-10);
            assert!((effective[atom_idx] - charges[atom_idx]).abs() > 1.0e-10);
        }
    }

    #[test]
    fn test_cds_interaction_split_matches_state_energy() {
        let structure = hydrogen_dimer();
        let model = CdsModel::water();
        let charges = array![0.12, -0.08];
        let wavefunction = wavefunction_with_charges(charges.clone());
        let state = model.calculate(&structure, &charges).unwrap();
        let mut cache = ContainerCache::new();
        model.update(&structure, &mut cache).unwrap();

        let nonsc = model
            .get_engrad_nonsc(&Context::default(), &structure, &mut cache, None, None)
            .unwrap();
        let scf = model
            .get_energy(&Context::default(), &structure, &mut cache, &wavefunction)
            .unwrap();

        assert!(((nonsc + scf) - state.energy_cds).abs() < 1.0e-12);
    }
}
