//! Solvation API wrappers.
//!
//! Reference: `tblite/src/tblite/api/solvation.f90`.

use mctc::env::Real;
use mctc::io::Structure;

use crate::api::container::VpContainer;
use crate::container::InteractionType;
use crate::error::{Error, Result};
use crate::solvation::alpb::{AlpbModel, AlpbParameters, BornKernel};
use crate::solvation::born::RadiusSource;
use crate::solvation::cds::CdsInput;
use crate::solvation::cpcm::{new_cpcm, CpcmInput};
use crate::solvation::data::get_solvent_data;
use crate::solvation::input::{MethodFamily, SolvationInput};
use crate::solvation::shift::{ShiftInput, SolutionState};
use crate::solvation::{SolvationModelType, Solvent};

pub const SOLVATION_GBE: i32 = 10;
pub const SOLVATION_ALPB_GFN1: i32 = 11;
pub const SOLVATION_ALPB_GFN2: i32 = 12;
pub const SOLVATION_GB: i32 = 20;
pub const SOLVATION_GBSA_GFN1: i32 = 21;
pub const SOLVATION_GBSA_GFN2: i32 = 22;

pub const BORN_KERNEL_STILL: i32 = 1;
pub const BORN_KERNEL_P16: i32 = 2;

pub const SOLUTION_STATE_G_SOLV: i32 = 1;
pub const SOLUTION_STATE_BAR1MOL: i32 = 2;
pub const SOLUTION_STATE_REFERENCE: i32 = 3;

fn generic_solvent(eps: Real) -> Solvent {
    Solvent::new("Generic", eps, 1.0, 0.0, 298.15, 0.0, 0.0, 0.0)
}

fn born_kernel_from_api(value: i32) -> Result<BornKernel> {
    match value {
        BORN_KERNEL_STILL => Ok(BornKernel::Still),
        BORN_KERNEL_P16 => Ok(BornKernel::P16),
        other => Err(Error::InvalidInput(format!(
            "Unknown Born kernel requested: {other}"
        ))),
    }
}

fn method_and_alpb_from_api(version: i32) -> Result<(MethodFamily, bool)> {
    match version {
        SOLVATION_ALPB_GFN1 => Ok((MethodFamily::Gfn1, true)),
        SOLVATION_ALPB_GFN2 => Ok((MethodFamily::Gfn2, true)),
        SOLVATION_GBSA_GFN1 => Ok((MethodFamily::Gfn1, false)),
        SOLVATION_GBSA_GFN2 => Ok((MethodFamily::Gfn2, false)),
        _ => Err(Error::InvalidInput(
            "Unknown value for model version".into(),
        )),
    }
}

fn container_from_interactions(
    interactions: Vec<Box<dyn InteractionType>>,
    model_type: SolvationModelType,
) -> VpContainer {
    VpContainer::with_interactions(interactions, model_type, model_type.name().to_string())
}

/// Create a C-PCM solvation container from a dielectric constant.
pub fn new_cpcm_solvation_epsilon_api(_structure: &Structure, eps: Real) -> Result<VpContainer> {
    let input = CpcmInput {
        dielectric_const: eps,
        ..CpcmInput::new(generic_solvent(eps))
    };
    Ok(container_from_interactions(
        vec![Box::new(new_cpcm(input)?)],
        SolvationModelType::Cpcm,
    ))
}

/// Create a generic generalized-Born electrostatic solvation container.
pub fn new_gb_solvation_epsilon_api(
    _structure: &Structure,
    eps: Real,
    version: i32,
    born_type: i32,
) -> Result<VpContainer> {
    let alpb = match version {
        SOLVATION_GBE => true,
        SOLVATION_GB => false,
        _ => {
            return Err(Error::InvalidInput(
                "Unknown solvation model requested".into(),
            ))
        }
    };
    let model_type = if alpb {
        SolvationModelType::Alpb
    } else {
        SolvationModelType::Gbsa
    };

    let solvent = generic_solvent(eps);
    let mut params = AlpbParameters::new(solvent);
    params.epsilon = eps;
    params.radius_source = RadiusSource::Cosmo;
    params.born_scaling = 1.0;
    params.born_offset = 0.0;
    params.descreening = None;
    params.kernel = born_kernel_from_api(born_type)?;
    params.use_alpb_correction = alpb;

    Ok(container_from_interactions(
        vec![Box::new(AlpbModel::with_parameters(params))],
        model_type,
    ))
}

/// Create an ALPB/GBSA solvent container with CDS and shift components.
pub fn new_alpb_solvation_solvent_api(
    _structure: &Structure,
    solvent_name: &str,
    version: i32,
    crefstate: i32,
) -> Result<VpContainer> {
    let solvent = get_solvent_data(solvent_name)?;
    if solvent.epsilon <= 0.0 {
        return Err(Error::InvalidInput(
            "String value for epsilon was not found among database of solvents".into(),
        ));
    }

    let (method, alpb) = method_and_alpb_from_api(version)?;
    let state = SolutionState::from_code(crefstate as u8)?;
    let kernel = if alpb {
        BornKernel::P16
    } else {
        BornKernel::Still
    };

    let alpb_input = crate::solvation::alpb::AlpbInput::new(solvent.clone())
        .with_alpb(alpb)
        .with_kernel(kernel);
    let cds_input = CdsInput::new(solvent.clone()).with_alpb(alpb);
    let shift_input = ShiftInput::new(method, solvent)
        .with_alpb(alpb)
        .with_state(state);
    let assembly = SolvationInput::new(method)
        .with_alpb(alpb_input)
        .with_cds(cds_input)
        .with_shift(shift_input)
        .build_interactions()?;

    Ok(VpContainer::with_interactions(
        assembly.interactions,
        assembly.model_type,
        assembly.model_label,
    ))
}
