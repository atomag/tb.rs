//! Solvent/state free-energy shift.
//!
//! Reference: `tblite/src/tblite/solvation/shift.f90`
//! Reference: `tblite/src/tblite/solvation/data/shift.f90`

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::container::{ContainerCache, InteractionResults, InteractionType};
use crate::context::Context;
use crate::scf::potential::ScfPotentialScratch;
use crate::wavefunction::Wavefunction;

use super::data::canonical_solvent_key;
use super::input::MethodFamily;
use super::{SolvationModel, SolvationModelType, SolvationState, Solvent};

const KCAL_TO_AU: Real = 0.0015936014376406282;
const KB_AU_PER_K: Real = 3.166811563455557e-6;
const MOLAR_GAS_CONSTANT: Real = 8.31446261815324;
const REF_DENSITY: Real = 1.0e-3;
const REF_PRESSURE: Real = 1.0e2;
const REF_MOLECULAR_MASS: Real = 1.0;
const AMBIENT_TEMPERATURE: Real = 298.15;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolutionState {
    GSolv = 1,
    Bar1Mol = 2,
    Reference = 3,
}

impl Default for SolutionState {
    fn default() -> Self {
        Self::GSolv
    }
}

impl SolutionState {
    pub fn code(self) -> u8 {
        self as u8
    }

    pub fn from_code(code: u8) -> Result<Self> {
        match code {
            1 => Ok(Self::GSolv),
            2 => Ok(Self::Bar1Mol),
            3 => Ok(Self::Reference),
            _ => Err(Error::InvalidInput(format!(
                "Unsupported solution state code: {}",
                code
            ))),
        }
    }
}

#[derive(Debug, Clone)]
struct ShiftParameterSet {
    molar_mass: Real,
    density: Real,
    gshift: Real,
}

#[derive(Debug, Clone)]
pub struct ShiftInput {
    pub method: MethodFamily,
    pub solvent: Solvent,
    pub state: SolutionState,
    pub alpb: bool,
    pub gshift: Option<Real>,
    pub molar_mass: Option<Real>,
    pub density: Option<Real>,
    pub temperature: Real,
}

impl ShiftInput {
    pub fn new(method: MethodFamily, solvent: Solvent) -> Self {
        Self {
            method,
            solvent,
            state: SolutionState::GSolv,
            alpb: true,
            gshift: None,
            molar_mass: None,
            density: None,
            temperature: AMBIENT_TEMPERATURE,
        }
    }

    pub fn with_state(mut self, state: SolutionState) -> Self {
        self.state = state;
        self
    }

    pub fn with_state_code(mut self, code: u8) -> Result<Self> {
        self.state = SolutionState::from_code(code)?;
        Ok(self)
    }

    pub fn with_alpb(mut self, alpb: bool) -> Self {
        self.alpb = alpb;
        self
    }

    pub fn with_gshift(mut self, gshift: Real) -> Self {
        self.gshift = Some(gshift);
        self
    }

    pub fn with_molar_mass(mut self, molar_mass: Real) -> Self {
        self.molar_mass = Some(molar_mass);
        self
    }

    pub fn with_density(mut self, density: Real) -> Self {
        self.density = Some(density);
        self
    }

    pub fn with_temperature(mut self, temperature: Real) -> Self {
        self.temperature = temperature;
        self
    }
}

#[derive(Debug, Clone)]
pub struct ShiftParameters {
    pub method: MethodFamily,
    pub solvent: Solvent,
    pub state: SolutionState,
    pub alpb: bool,
    pub gshift: Real,
    pub molar_mass: Real,
    pub density: Real,
    pub temperature: Real,
}

impl ShiftParameters {
    pub fn load(method: MethodFamily, solvent: Solvent, alpb: bool) -> Result<Self> {
        Self::from_input(ShiftInput::new(method, solvent).with_alpb(alpb))
    }

    pub fn from_input(input: ShiftInput) -> Result<Self> {
        let mut params = load_shift_parameters(&input.solvent, input.method, input.alpb)?;
        if let Some(value) = input.gshift {
            params.gshift = value;
        }
        if let Some(value) = input.molar_mass {
            params.molar_mass = value;
        }
        if let Some(value) = input.density {
            params.density = value;
        }
        Ok(Self {
            method: input.method,
            solvent: input.solvent,
            state: input.state,
            alpb: input.alpb,
            gshift: params.gshift,
            molar_mass: params.molar_mass,
            density: params.density,
            temperature: input.temperature,
        })
    }

    pub fn state_shift(&self) -> Real {
        let ideal_gas_molar_volume = MOLAR_GAS_CONSTANT * AMBIENT_TEMPERATURE / REF_PRESSURE;
        match self.state {
            SolutionState::GSolv => 0.0,
            SolutionState::Bar1Mol => {
                self.temperature
                    * KB_AU_PER_K
                    * (ideal_gas_molar_volume * self.temperature / AMBIENT_TEMPERATURE).ln()
            }
            SolutionState::Reference => {
                self.temperature
                    * KB_AU_PER_K
                    * ((ideal_gas_molar_volume * self.temperature / AMBIENT_TEMPERATURE).ln()
                        + (self.density / REF_DENSITY * REF_MOLECULAR_MASS / self.molar_mass).ln())
            }
        }
    }

    pub fn total_shift(&self) -> Real {
        self.gshift + self.state_shift()
    }
}

#[derive(Debug, Clone)]
pub struct ShiftModel {
    pub parameters: ShiftParameters,
}

#[derive(Debug, Clone, Default)]
struct ShiftInteractionCache {
    total_shift: Real,
}

impl ShiftModel {
    pub fn new(input: ShiftInput) -> Result<Self> {
        Ok(Self {
            parameters: ShiftParameters::from_input(input)?,
        })
    }
}

impl SolvationModel for ShiftModel {
    fn model_type(&self) -> SolvationModelType {
        SolvationModelType::Shift
    }

    fn solvent(&self) -> &Solvent {
        &self.parameters.solvent
    }

    fn calculate(&self, structure: &Structure, _charges: &Array1<Real>) -> Result<SolvationState> {
        let mut state = SolvationState::new(structure.natoms, self.parameters.solvent.clone());
        state.energy_shift = self.parameters.total_shift();
        state.energy = state.total_energy();
        Ok(state)
    }

    fn gradient(
        &self,
        structure: &Structure,
        _charges: &Array1<Real>,
        _charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        Ok(Array2::zeros((structure.natoms, 3)))
    }
}

impl ShiftModel {
    fn initialize_interaction_cache(&self, cache: &mut ContainerCache) {
        cache.raw = Some(Box::new(ShiftInteractionCache {
            total_shift: self.parameters.total_shift(),
        }));
    }

    fn require_interaction_cache<'a>(
        &self,
        cache: &'a mut ContainerCache,
    ) -> crate::error::Result<&'a mut ShiftInteractionCache> {
        cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<ShiftInteractionCache>())
            .ok_or_else(|| {
                crate::error::Error::InvalidInput(
                    "Shift interaction cache is not initialized; call update() first".into(),
                )
            })
    }
}

impl InteractionType for ShiftModel {
    fn label(&self) -> &'static str {
        "empirical free energy shift and standard state/solvent correction"
    }

    fn update(
        &self,
        _structure: &Structure,
        cache: &mut ContainerCache,
    ) -> crate::error::Result<()> {
        self.initialize_interaction_cache(cache);
        Ok(())
    }

    fn get_engrad_nonsc(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        _gradient: Option<&mut Array2<Real>>,
        _sigma: Option<&mut Array2<Real>>,
    ) -> crate::error::Result<Real> {
        let cache = self.require_interaction_cache(cache)?;
        let _ = structure;
        Ok(cache.total_shift)
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
        _potential: &mut ScfPotentialScratch,
    ) -> crate::error::Result<()> {
        Ok(())
    }

    fn get_results(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> crate::error::Result<InteractionResults> {
        let cache = self.require_interaction_cache(cache)?;
        Ok(InteractionResults {
            label: Some(self.label().to_string()),
            energy: Some(cache.total_shift),
            solvation_model: Some(SolvationModelType::Shift.name().to_string()),
            solvation_energy: Some(cache.total_shift),
            solvation_energy_shift: Some(cache.total_shift),
            ..InteractionResults::default()
        })
    }
}

fn normalize_solvent_name(solvent: &Solvent) -> String {
    canonical_solvent_key(solvent.name)
}

fn parse_parameter_block(src: &str, symbol: &str) -> Result<ShiftParameterSet> {
    let start = src
        .find(symbol)
        .ok_or_else(|| Error::InvalidInput(format!("Missing shift parameter block: {}", symbol)))?;
    let tail = &src[start..];
    let end = tail
        .find("type(shift_parameter),parameter ::")
        .unwrap_or(tail.len());
    let block = &tail[..end];
    let ctor = block.find("shift_parameter").ok_or_else(|| {
        Error::InvalidInput(format!(
            "Missing shift_parameter constructor in block {}",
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

    let values = cleaned
        .split_whitespace()
        .filter_map(|token| token.parse::<Real>().ok())
        .collect::<Vec<_>>();

    if values.len() < 3 {
        return Err(Error::InvalidInput(format!(
            "Incomplete shift parameter block {} ({})",
            symbol,
            values.len()
        )));
    }

    Ok(ShiftParameterSet {
        molar_mass: values[0],
        density: values[1],
        gshift: values[2] * KCAL_TO_AU,
    })
}

fn load_shift_parameters(
    solvent: &Solvent,
    method: MethodFamily,
    alpb: bool,
) -> Result<ShiftParameterSet> {
    let normalized = normalize_solvent_name(solvent);
    match (method, alpb, normalized.as_str()) {
        (MethodFamily::Gfn2, true, "acetone") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_acetone.fh"
            ),
            "gfn2_alpb_acetone",
        ),
        (MethodFamily::Gfn2, true, "acetonitrile") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_acetonitrile.fh"
            ),
            "gfn2_alpb_acetonitrile",
        ),
        (MethodFamily::Gfn2, true, "aniline") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_aniline.fh"
            ),
            "gfn2_alpb_aniline",
        ),
        (MethodFamily::Gfn2, true, "benzaldehyde") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_benzaldehyde.fh"
            ),
            "gfn2_alpb_benzaldehyde",
        ),
        (MethodFamily::Gfn2, true, "benzene") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_benzene.fh"
            ),
            "gfn2_alpb_benzene",
        ),
        (
            MethodFamily::Gfn2,
            true,
            "ch2cl2" | "dichloromethane" | "dichlormethane" | "methylenechloride",
        ) => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_ch2cl2.fh"
            ),
            "gfn2_alpb_ch2cl2",
        ),
        (MethodFamily::Gfn2, true, "chcl3" | "chloroform") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_chcl3.fh"
            ),
            "gfn2_alpb_chcl3",
        ),
        (MethodFamily::Gfn2, true, "cs2" | "carbondisulfide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_cs2.fh"
            ),
            "gfn2_alpb_cs2",
        ),
        (MethodFamily::Gfn2, true, "dioxane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_dioxane.fh"
            ),
            "gfn2_alpb_dioxane",
        ),
        (MethodFamily::Gfn2, true, "dmf" | "dimethylformamide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_dmf.fh"
            ),
            "gfn2_alpb_dmf",
        ),
        (MethodFamily::Gfn2, true, "dmso" | "dimethylsulfoxide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_dmso.fh"
            ),
            "gfn2_alpb_dmso",
        ),
        (MethodFamily::Gfn2, true, "ethanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_ethanol.fh"
            ),
            "gfn2_alpb_ethanol",
        ),
        (MethodFamily::Gfn2, true, "ether" | "diethylether") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_ether.fh"
            ),
            "gfn2_alpb_ether",
        ),
        (MethodFamily::Gfn2, true, "ethylacetate") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_ethylacetate.fh"
            ),
            "gfn2_alpb_ethylacetate",
        ),
        (MethodFamily::Gfn2, true, "furane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_furane.fh"
            ),
            "gfn2_alpb_furane",
        ),
        (MethodFamily::Gfn2, true, "hexadecane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_hexadecane.fh"
            ),
            "gfn2_alpb_hexadecane",
        ),
        (MethodFamily::Gfn2, true, "hexane" | "nhexan" | "nhexane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_hexane.fh"
            ),
            "gfn2_alpb_hexane",
        ),
        (MethodFamily::Gfn2, true, "methanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_methanol.fh"
            ),
            "gfn2_alpb_methanol",
        ),
        (MethodFamily::Gfn2, true, "nitromethane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_nitromethane.fh"
            ),
            "gfn2_alpb_nitromethane",
        ),
        (MethodFamily::Gfn2, true, "octanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_octanol.fh"
            ),
            "gfn2_alpb_octanol",
        ),
        (MethodFamily::Gfn2, true, "phenol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_phenol.fh"
            ),
            "gfn2_alpb_phenol",
        ),
        (MethodFamily::Gfn2, true, "thf" | "tetrahydrofuran") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_thf.fh"
            ),
            "gfn2_alpb_thf",
        ),
        (MethodFamily::Gfn2, true, "toluene") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_toluene.fh"
            ),
            "gfn2_alpb_toluene",
        ),
        (MethodFamily::Gfn2, true, "water" | "h2o") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_water.fh"
            ),
            "gfn2_alpb_water",
        ),
        (MethodFamily::Gfn2, true, "woctanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_woctanol.fh"
            ),
            "gfn2_alpb_woctanol",
        ),
        (MethodFamily::Gfn2, false, "acetone") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_acetone.fh"
            ),
            "gfn2_acetone",
        ),
        (MethodFamily::Gfn2, false, "acetonitrile") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_acetonitrile.fh"
            ),
            "gfn2_acetonitrile",
        ),
        (MethodFamily::Gfn2, false, "benzene") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_benzene.fh"
            ),
            "gfn2_benzene",
        ),
        (
            MethodFamily::Gfn2,
            false,
            "ch2cl2" | "dichloromethane" | "dichlormethane" | "methylenechloride",
        ) => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_ch2cl2.fh"
            ),
            "gfn2_ch2cl2",
        ),
        (MethodFamily::Gfn2, false, "chcl3" | "chloroform") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_chcl3.fh"
            ),
            "gfn2_chcl3",
        ),
        (MethodFamily::Gfn2, false, "cs2" | "carbondisulfide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_cs2.fh"
            ),
            "gfn2_cs2",
        ),
        (MethodFamily::Gfn2, false, "dmf" | "dimethylformamide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_dmf.fh"
            ),
            "gfn2_dmf",
        ),
        (MethodFamily::Gfn2, false, "dmso" | "dimethylsulfoxide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_dmso.fh"
            ),
            "gfn2_dmso",
        ),
        (MethodFamily::Gfn2, false, "ether" | "diethylether") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_ether.fh"
            ),
            "gfn2_ether",
        ),
        (MethodFamily::Gfn2, false, "hexane" | "nhexan" | "nhexane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_hexane.fh"
            ),
            "gfn2_hexane",
        ),
        (MethodFamily::Gfn2, false, "methanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_methanol.fh"
            ),
            "gfn2_methanol",
        ),
        (MethodFamily::Gfn2, false, "thf" | "tetrahydrofuran") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_thf.fh"
            ),
            "gfn2_thf",
        ),
        (MethodFamily::Gfn2, false, "toluene") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_toluene.fh"
            ),
            "gfn2_toluene",
        ),
        (MethodFamily::Gfn2, false, "water" | "h2o") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_water.fh"
            ),
            "gfn2_water",
        ),
        (MethodFamily::Gfn1, true, "acetone") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_acetone.fh"
            ),
            "gfn1_alpb_acetone",
        ),
        (MethodFamily::Gfn1, true, "acetonitrile") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_acetonitrile.fh"
            ),
            "gfn1_alpb_acetonitrile",
        ),
        (MethodFamily::Gfn1, true, "aniline") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_aniline.fh"
            ),
            "gfn1_alpb_aniline",
        ),
        (MethodFamily::Gfn1, true, "benzaldehyde") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_benzaldehyde.fh"
            ),
            "gfn1_alpb_benzaldehyde",
        ),
        (MethodFamily::Gfn1, true, "benzene") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_benzene.fh"
            ),
            "gfn1_alpb_benzene",
        ),
        (
            MethodFamily::Gfn1,
            true,
            "ch2cl2" | "dichloromethane" | "dichlormethane" | "methylenechloride",
        ) => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_ch2cl2.fh"
            ),
            "gfn1_alpb_ch2cl2",
        ),
        (MethodFamily::Gfn1, true, "chcl3" | "chloroform") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_chcl3.fh"
            ),
            "gfn1_alpb_chcl3",
        ),
        (MethodFamily::Gfn1, true, "cs2" | "carbondisulfide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_cs2.fh"
            ),
            "gfn1_alpb_cs2",
        ),
        (MethodFamily::Gfn1, true, "dioxane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_dioxane.fh"
            ),
            "gfn1_alpb_dioxane",
        ),
        (MethodFamily::Gfn1, true, "dmf" | "dimethylformamide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_dmf.fh"
            ),
            "gfn1_alpb_dmf",
        ),
        (MethodFamily::Gfn1, true, "dmso" | "dimethylsulfoxide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_dmso.fh"
            ),
            "gfn1_alpb_dmso",
        ),
        (MethodFamily::Gfn1, true, "ethanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_ethanol.fh"
            ),
            "gfn1_alpb_ethanol",
        ),
        (MethodFamily::Gfn1, true, "ether" | "diethylether") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_ether.fh"
            ),
            "gfn1_alpb_ether",
        ),
        (MethodFamily::Gfn1, true, "ethylacetate") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_ethylacetate.fh"
            ),
            "gfn1_alpb_ethylacetate",
        ),
        (MethodFamily::Gfn1, true, "furane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_furane.fh"
            ),
            "gfn1_alpb_furane",
        ),
        (MethodFamily::Gfn1, true, "hexadecane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_hexadecane.fh"
            ),
            "gfn1_alpb_hexadecane",
        ),
        (MethodFamily::Gfn1, true, "hexane" | "nhexan" | "nhexane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_hexane.fh"
            ),
            "gfn1_alpb_hexane",
        ),
        (MethodFamily::Gfn1, true, "methanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_methanol.fh"
            ),
            "gfn1_alpb_methanol",
        ),
        (MethodFamily::Gfn1, true, "nitromethane") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_nitromethane.fh"
            ),
            "gfn1_alpb_nitromethane",
        ),
        (MethodFamily::Gfn1, true, "octanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_octanol.fh"
            ),
            "gfn1_alpb_octanol",
        ),
        (MethodFamily::Gfn1, true, "phenol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_phenol.fh"
            ),
            "gfn1_alpb_phenol",
        ),
        (MethodFamily::Gfn1, true, "thf" | "tetrahydrofuran") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_thf.fh"
            ),
            "gfn1_alpb_thf",
        ),
        (MethodFamily::Gfn1, true, "toluene") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_toluene.fh"
            ),
            "gfn1_alpb_toluene",
        ),
        (MethodFamily::Gfn1, true, "water" | "h2o") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_water.fh"
            ),
            "gfn1_alpb_water",
        ),
        (MethodFamily::Gfn1, true, "woctanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_alpb_woctanol.fh"
            ),
            "gfn1_alpb_woctanol",
        ),
        (MethodFamily::Gfn1, false, "acetone") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_acetone.fh"
            ),
            "gfn1_acetone",
        ),
        (MethodFamily::Gfn1, false, "acetonitrile") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_acetonitrile.fh"
            ),
            "gfn1_acetonitrile",
        ),
        (MethodFamily::Gfn1, false, "benzene") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_benzene.fh"
            ),
            "gfn1_benzene",
        ),
        (
            MethodFamily::Gfn1,
            false,
            "ch2cl2" | "dichloromethane" | "dichlormethane" | "methylenechloride",
        ) => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_ch2cl2.fh"
            ),
            "gfn1_ch2cl2",
        ),
        (MethodFamily::Gfn1, false, "chcl3" | "chloroform") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_chcl3.fh"
            ),
            "gfn1_chcl3",
        ),
        (MethodFamily::Gfn1, false, "cs2" | "carbondisulfide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_cs2.fh"
            ),
            "gfn1_cs2",
        ),
        (MethodFamily::Gfn1, false, "dmso" | "dimethylsulfoxide") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_dmso.fh"
            ),
            "gfn1_dmso",
        ),
        (MethodFamily::Gfn1, false, "ether" | "diethylether") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_ether.fh"
            ),
            "gfn1_ether",
        ),
        (MethodFamily::Gfn1, false, "methanol") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_methanol.fh"
            ),
            "gfn1_methanol",
        ),
        (MethodFamily::Gfn1, false, "thf" | "tetrahydrofuran") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_thf.fh"
            ),
            "gfn1_thf",
        ),
        (MethodFamily::Gfn1, false, "toluene") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_toluene.fh"
            ),
            "gfn1_toluene",
        ),
        (MethodFamily::Gfn1, false, "water" | "h2o") => parse_parameter_block(
            include_str!(
                "../../../../ref/tblite/src/tblite/solvation/data/shift/param_gbsa_water.fh"
            ),
            "gfn1_water",
        ),
        _ => Err(Error::InvalidInput(format!(
            "Unsupported shift parameters for method={:?} alpb={} solvent={}",
            method, alpb, normalized
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::ContainerCache;
    use crate::context::Context;
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::Point3;
    use ndarray::array;

    const THR: Real = 1.0e-13;

    fn test_structure() -> Structure {
        Structure {
            natoms: 1,
            elements: vec![Element::Hydrogen],
            positions: vec![Point3::new(0.0, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        }
    }

    fn test_solvent(name: &str) -> Solvent {
        let static_name: &'static str = Box::leak(name.to_string().into_boxed_str());
        Solvent::new(
            static_name,
            0.0,
            0.0,
            0.0,
            AMBIENT_TEMPERATURE,
            0.0,
            0.0,
            0.0,
        )
    }

    fn assert_close(lhs: Real, rhs: Real) {
        let diff = (lhs - rhs).abs();
        assert!(
            diff <= THR,
            "value mismatch: lhs={lhs:.16e} rhs={rhs:.16e} diff={diff:.3e}"
        );
    }

    fn assert_shift_refs(
        method: MethodFamily,
        alpb: bool,
        solvents: &[&'static str],
        refs_bar1mol: &[Real],
        refs_reference: &[Real],
    ) {
        let structure = test_structure();

        for ((&solvent_name, &expected_bar1mol), &expected_reference) in solvents
            .iter()
            .zip(refs_bar1mol.iter())
            .zip(refs_reference.iter())
        {
            let model = ShiftModel::new(
                ShiftInput::new(method, test_solvent(solvent_name))
                    .with_alpb(alpb)
                    .with_state(SolutionState::Bar1Mol),
            )
            .unwrap();
            let state = model.calculate(&structure, &array![0.0]).unwrap();
            assert_close(state.energy_shift, expected_bar1mol);
            assert_close(state.energy, expected_bar1mol);

            let model = ShiftModel::new(
                ShiftInput::new(method, test_solvent(solvent_name))
                    .with_alpb(alpb)
                    .with_state(SolutionState::Reference),
            )
            .unwrap();
            let state = model.calculate(&structure, &array![0.0]).unwrap();
            assert_close(state.energy_shift, expected_reference);
            assert_close(state.energy, expected_reference);
        }
    }

    #[test]
    fn test_shift_model_creation() {
        let model = ShiftModel::new(ShiftInput::new(MethodFamily::Gfn2, Solvent::water())).unwrap();
        assert_eq!(model.model_type(), SolvationModelType::Shift);
        assert!(model.parameters.total_shift().is_finite());
    }

    #[test]
    fn test_shift_loader_matches_upstream_water_parameters() {
        let params = ShiftParameters::load(MethodFamily::Gfn2, Solvent::water(), true).unwrap();
        assert_eq!(params.state, SolutionState::GSolv);
        assert_eq!(params.method, MethodFamily::Gfn2);
        assert!(params.alpb);
        assert_close(params.molar_mass, 18.0);
        assert_close(params.density, 1.0);
        assert_close(params.gshift, 0.67818695 * KCAL_TO_AU);
        assert_close(params.total_shift(), params.gshift);
    }

    #[test]
    fn test_solution_state_codes_match_upstream() {
        assert_eq!(SolutionState::GSolv.code(), 1);
        assert_eq!(SolutionState::Bar1Mol.code(), 2);
        assert_eq!(SolutionState::Reference.code(), 3);
        assert_eq!(SolutionState::from_code(1).unwrap(), SolutionState::GSolv);
        assert_eq!(SolutionState::from_code(2).unwrap(), SolutionState::Bar1Mol);
        assert_eq!(
            SolutionState::from_code(3).unwrap(),
            SolutionState::Reference
        );
    }

    #[test]
    fn test_solution_state_invalid_code_errors() {
        let err = SolutionState::from_code(9).unwrap_err();
        assert!(format!("{err}").contains("Unsupported solution state code"));
    }

    #[test]
    fn test_shift_input_accepts_upstream_state_codes() {
        let input = ShiftInput::new(MethodFamily::Gfn2, Solvent::water())
            .with_state_code(3)
            .unwrap();
        assert_eq!(input.state, SolutionState::Reference);
    }

    #[test]
    fn test_shift_gradient_is_zero() {
        let model = ShiftModel::new(
            ShiftInput::new(MethodFamily::Gfn2, Solvent::water())
                .with_state(SolutionState::Reference),
        )
        .unwrap();
        let gradient = model
            .gradient(&test_structure(), &array![0.0], None)
            .unwrap();
        assert_eq!(gradient.shape(), &[1, 3]);
        assert!(gradient.iter().all(|value| value.abs() <= THR));
    }

    #[test]
    fn test_shift_interaction_requires_update() {
        let model = ShiftModel::new(ShiftInput::new(MethodFamily::Gfn2, Solvent::water())).unwrap();
        let mut cache = ContainerCache::new();
        let err = model
            .get_engrad_nonsc(
                &Context::default(),
                &test_structure(),
                &mut cache,
                None,
                None,
            )
            .unwrap_err();
        assert!(format!("{err}").contains("call update() first"));
    }

    #[test]
    fn test_shift_interaction_reports_cached_total_shift() {
        let model = ShiftModel::new(
            ShiftInput::new(MethodFamily::Gfn2, Solvent::water())
                .with_state(SolutionState::Reference),
        )
        .unwrap();
        let mut cache = ContainerCache::new();
        let structure = test_structure();
        model.update(&structure, &mut cache).unwrap();

        let energy = model
            .get_engrad_nonsc(&Context::default(), &structure, &mut cache, None, None)
            .unwrap();
        let results = model
            .get_results(
                &Context::default(),
                &structure,
                &mut cache,
                &Wavefunction::default(),
            )
            .unwrap();

        assert_close(energy, model.parameters.total_shift());
        assert_close(results.energy.unwrap(), model.parameters.total_shift());
        assert_close(
            results.solvation_energy_shift.unwrap(),
            model.parameters.total_shift(),
        );
    }

    #[test]
    fn test_shift_alias_support_matches_upstream() {
        let params =
            ShiftParameters::load(MethodFamily::Gfn2, test_solvent("dichlormethane"), true)
                .unwrap();
        assert_close(params.gshift, 2.60334690 * KCAL_TO_AU);

        let alias = ShiftParameters::load(MethodFamily::Gfn2, test_solvent("MeCN"), true).unwrap();
        let canonical =
            ShiftParameters::load(MethodFamily::Gfn2, test_solvent("acetonitrile"), true).unwrap();
        assert_close(alias.gshift, canonical.gshift);
        assert_close(alias.density, canonical.density);
        assert_close(alias.molar_mass, canonical.molar_mass);
    }

    #[test]
    fn test_shift_unsupported_solvent_errors() {
        let err =
            ShiftParameters::load(MethodFamily::Gfn1, test_solvent("aniline"), false).unwrap_err();
        assert!(format!("{err}").contains("Unsupported shift parameters"));
    }

    #[test]
    fn test_shift_alpb_gfn1_reference_energies() {
        #[rustfmt::skip]
        let solvents = [
            "acetone", "acetonitrile", "aniline", "benzaldehyde", "benzene", "ch2cl2", "chcl3",
            "cs2", "dioxane", "dmf", "dmso", "ethanol", "ether", "ethylacetate", "furane",
            "hexadecane", "hexane", "nitromethane", "methanol", "octanol", "phenol", "thf",
            "toluene", "water", "woctanol",
        ];
        #[rustfmt::skip]
        let refs_bar1mol = [
            1.63261835085536E-2, 9.31280584349187E-3, 6.10306008943574E-3, 9.67917852709751E-3,
            8.08739100629020E-3, 6.37136322581741E-3, 5.92108557794216E-3, 8.53454208782486E-3,
            5.66153228555004E-3, 1.09663650850496E-2, 1.06555118341220E-2, 7.00077557148834E-3,
            1.66506474225119E-2, 7.86585894064636E-3, 5.92595471558278E-3, 7.25557204326916E-3,
            7.19072153234925E-3, 8.58706969316386E-3, 7.40662420091461E-3, 6.21424037098337E-3,
            6.70655886619314E-3, 9.26552024665788E-3, 6.58621292223285E-3, 7.27683949906328E-3,
            6.41785372708611E-3,
        ];
        #[rustfmt::skip]
        let refs_reference = [
            1.87907057789662E-2, 1.21001962664228E-2, 8.36302467503810E-3, 1.18341556383070E-2,
            1.03599692855620E-2, 8.96891666720903E-3, 8.30441563658662E-3, 1.11842017076946E-2,
            7.98302610150582E-3, 1.33878533380648E-2, 1.31525893890045E-2, 9.68319014349151E-3,
            1.87880893670823E-2, 1.02312181766696E-2, 8.40073773949523E-3, 9.17774520460835E-3,
            9.11289469368843E-3, 1.13509387695088E-2, 1.04351691764993E-2, 7.96298743088067E-3,
            9.00182470817862E-3, 1.16308794826811E-2, 8.70282029304879E-3, 1.10699922271961E-2,
            8.16660078698342E-3,
        ];
        assert_shift_refs(
            MethodFamily::Gfn1,
            true,
            &solvents,
            &refs_bar1mol,
            &refs_reference,
        );
    }

    #[test]
    fn test_shift_alpb_gfn2_reference_energies() {
        #[rustfmt::skip]
        let solvents = [
            "acetone", "acetonitrile", "aniline", "benzaldehyde", "benzene", "ch2cl2", "chcl3",
            "cs2", "dioxane", "dmf", "dmso", "ethanol", "ether", "ethylacetate", "furane",
            "hexadecane", "hexane", "nitromethane", "methanol", "octanol", "phenol", "thf",
            "toluene", "water", "woctanol",
        ];
        #[rustfmt::skip]
        let refs_bar1mol = [
            8.95537409262417E-3, 8.22988757996136E-3, 6.00365174170799E-3, 5.29205499543163E-3,
            7.70568145464064E-3, 7.17993018930200E-3, 6.92225207178554E-3, 8.01170085026346E-3,
            5.80234080502634E-3, 9.03982927966215E-3, 1.02259268778103E-2, 6.44249646259719E-3,
            7.98467040578235E-3, 5.45002953461799E-3, 5.01783774913864E-3, 7.42815990763873E-3,
            7.84458864824169E-3, 5.44750394725157E-3, 6.97615264444313E-3, 5.37090220339446E-3,
            5.45892065137498E-3, 8.35604827278334E-3, 5.23937596608403E-3, 4.11199252528792E-3,
            5.54333830909911E-3,
        ];
        #[rustfmt::skip]
        let refs_reference = [
            1.14198963630367E-2, 1.10172780028923E-2, 8.26361632731035E-3, 7.44703210664113E-3,
            9.97825973391251E-3, 9.77748363069363E-3, 9.30558213043000E-3, 1.06613604701332E-2,
            8.12383462098212E-3, 1.14613175326774E-2, 1.27230044326928E-2, 9.12491103460036E-3,
            1.01221123503528E-2, 7.81538877064125E-3, 7.49262077305109E-3, 9.35033306897792E-3,
            9.76676180958088E-3, 8.21137302359659E-3, 1.00046976200278E-2, 7.11964926329176E-3,
            7.75418649336047E-3, 1.07214075088065E-2, 7.51195424535590E-3, 7.90514525342083E-3,
            7.29208536899641E-3,
        ];
        assert_shift_refs(
            MethodFamily::Gfn2,
            true,
            &solvents,
            &refs_bar1mol,
            &refs_reference,
        );
    }

    #[test]
    fn test_shift_gbsa_gfn1_reference_energies() {
        #[rustfmt::skip]
        let solvents = [
            "acetone", "acetonitrile", "benzene", "ch2cl2", "chcl3", "cs2", "dmso", "ether",
            "methanol", "thf", "toluene", "water",
        ];
        #[rustfmt::skip]
        let refs_bar1mol = [
            5.21213510246909E-3, 7.25142009001955E-3, 7.26000582493303E-3, 6.57710945808429E-3,
            6.57710945808429E-3, 8.41667542117321E-3, 7.25142009001955E-3, 6.49277863570250E-3,
            5.40945961328245E-3, 5.87994173698486E-3, 7.26000582493303E-3, 5.10670346719552E-3,
        ];
        #[rustfmt::skip]
        let refs_reference = [
            7.67665737288168E-3, 1.00388105129505E-2, 9.53258410420490E-3, 9.17466289947592E-3,
            8.96043951672875E-3, 1.10709445028420E-2, 9.74849764490206E-3, 8.63022058027298E-3,
            8.43800458886716E-3, 8.24530097300811E-3, 9.37661319574898E-3, 8.89796593470179E-3,
        ];
        assert_shift_refs(
            MethodFamily::Gfn1,
            false,
            &solvents,
            &refs_bar1mol,
            &refs_reference,
        );
    }

    #[test]
    fn test_shift_gbsa_gfn2_reference_energies() {
        #[rustfmt::skip]
        let solvents = [
            "acetone", "acetonitrile", "benzene", "ch2cl2", "chcl3", "cs2", "dmf", "dmso",
            "ether", "hexane", "methanol", "thf", "toluene", "water",
        ];
        #[rustfmt::skip]
        let refs_bar1mol = [
            7.04678383302601E-3, 5.07850817974356E-3, 7.55511270005529E-3, 7.47206200177234E-3,
            7.13802760282821E-3, 7.51040424359422E-3, 6.38830191828239E-3, 8.19297097398559E-3,
            6.76591459154802E-3, 7.72252129600845E-3, 6.38816235066849E-3, 6.43059788527107E-3,
            7.55511270005529E-3, 4.88867595421726E-3,
        ];
        #[rustfmt::skip]
        let refs_reference = [
            9.51130610343859E-3, 7.86589860267454E-3, 9.82769097932716E-3, 1.00696154431639E-2,
            9.52135766147267E-3, 1.01600638634640E-2, 8.80979017129767E-3, 1.06900485288681E-2,
            8.90335653611850E-3, 9.64469445734764E-3, 9.41670732625320E-3, 8.79595712129432E-3,
            9.67172007087124E-3, 8.68182868235016E-3,
        ];
        assert_shift_refs(
            MethodFamily::Gfn2,
            false,
            &solvents,
            &refs_bar1mol,
            &refs_reference,
        );
    }
}
