//! Canonical solvation input assembly.
//!
//! Reference: `tblite/src/tblite/solvation/input.f90`

use mctc::env::{Error, Result};

use super::alpb::{new_alpb, AlpbInput, AlpbReferenceMethod, BornKernel};
use super::cds::{new_cds, CdsInput};
use super::cpcm::{new_cpcm, CpcmInput};
use super::data::canonical_solvent_key;
use super::shift::{ShiftInput, ShiftModel};
use super::{SolvationModel, SolvationModelType, SolvationStack, Solvent};
use crate::container::InteractionType;

/// Parameter family used to select bundled upstream solvation reference data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SolvationReferenceFamily {
    #[default]
    Gfn2,
}

/// Compatibility alias for translated API and parameter-table call sites.
pub type MethodFamily = SolvationReferenceFamily;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectrostaticFlavor {
    Alpb,
    Gbsa,
    Cpcm,
}

#[derive(Debug, Clone)]
pub struct ElectrostaticInput {
    pub flavor: ElectrostaticFlavor,
    pub solvent: Solvent,
    pub born_kernel: Option<BornKernel>,
}

impl ElectrostaticInput {
    pub fn alpb(solvent: Solvent) -> Self {
        Self {
            flavor: ElectrostaticFlavor::Alpb,
            solvent,
            born_kernel: None,
        }
    }

    pub fn gbsa(solvent: Solvent) -> Self {
        Self {
            flavor: ElectrostaticFlavor::Gbsa,
            solvent,
            born_kernel: None,
        }
    }

    pub fn cpcm(solvent: Solvent) -> Self {
        Self {
            flavor: ElectrostaticFlavor::Cpcm,
            solvent,
            born_kernel: None,
        }
    }

    pub fn with_born_kernel(mut self, kernel: BornKernel) -> Self {
        self.born_kernel = Some(kernel);
        self
    }
}

#[derive(Debug, Clone, Default)]
pub struct SolvationInput {
    pub method: SolvationReferenceFamily,
    pub cpcm: Option<CpcmInput>,
    pub alpb: Option<AlpbInput>,
    pub cds: Option<CdsInput>,
    pub shift: Option<ShiftInput>,
    pub include_cm5: bool,
}

pub struct SolvationInteractionAssembly {
    pub interactions: Vec<Box<dyn InteractionType>>,
    pub model_type: SolvationModelType,
    pub model_label: String,
}

impl SolvationInput {
    pub fn new(method: SolvationReferenceFamily) -> Self {
        Self {
            method,
            ..Self::default()
        }
    }

    pub fn with_electrostatic(mut self, electrostatic: ElectrostaticInput) -> Self {
        match electrostatic.flavor {
            ElectrostaticFlavor::Alpb => {
                let mut alpb = AlpbInput::new(electrostatic.solvent);
                if let Some(kernel) = electrostatic.born_kernel {
                    alpb = alpb.with_kernel(kernel);
                }
                self.alpb = Some(alpb);
            }
            ElectrostaticFlavor::Gbsa => {
                let mut alpb = AlpbInput::new(electrostatic.solvent).with_alpb(false);
                if let Some(kernel) = electrostatic.born_kernel {
                    alpb = alpb.with_kernel(kernel);
                }
                self.alpb = Some(alpb);
            }
            ElectrostaticFlavor::Cpcm => {
                self.cpcm = Some(CpcmInput::new(electrostatic.solvent));
            }
        }
        self
    }

    pub fn with_cpcm(mut self, cpcm: CpcmInput) -> Self {
        self.cpcm = Some(cpcm);
        self
    }

    pub fn with_alpb(mut self, alpb: AlpbInput) -> Self {
        self.alpb = Some(alpb);
        self
    }

    pub fn with_cds(mut self, cds: CdsInput) -> Self {
        self.cds = Some(cds);
        self
    }

    pub fn with_shift(mut self, shift: ShiftInput) -> Self {
        self.shift = Some(shift);
        self
    }

    pub fn with_cm5(mut self, enabled: bool) -> Self {
        self.include_cm5 = enabled;
        self
    }

    pub fn build_model(&self) -> Result<Box<dyn SolvationModel>> {
        self.validate()?;

        let electrostatic = if let Some(ref alpb) = self.alpb {
            Some(
                Box::new(new_alpb(alpb.clone(), self.method.reference_method())?)
                    as Box<dyn SolvationModel>,
            )
        } else if let Some(ref cpcm) = self.cpcm {
            Some(Box::new(new_cpcm(cpcm.clone())?) as Box<dyn SolvationModel>)
        } else {
            None
        };
        let cds = self
            .cds
            .as_ref()
            .map(|input| {
                new_cds(input.clone(), self.method)
                    .map(|model| Box::new(model) as Box<dyn SolvationModel>)
            })
            .transpose()?;
        let shift = self
            .shift
            .as_ref()
            .map(|input| {
                let mut shift_input = input.clone();
                shift_input.method = self.method;
                ShiftModel::new(shift_input).map(|model| Box::new(model) as Box<dyn SolvationModel>)
            })
            .transpose()?;

        let mut stack = SolvationStack::new().with_cm5(self.include_cm5);
        if let Some(model) = electrostatic {
            stack = stack.with_electrostatic(model);
        }
        if let Some(model) = cds {
            stack = stack.with_cds(model);
        }
        if let Some(model) = shift {
            stack = stack.with_shift(model);
        }

        Ok(Box::new(stack))
    }

    pub fn build_interactions(&self) -> Result<SolvationInteractionAssembly> {
        self.validate()?;

        let mut interactions: Vec<Box<dyn InteractionType>> = Vec::new();

        if let Some(ref alpb) = self.alpb {
            interactions.push(Box::new(new_alpb(
                alpb.clone(),
                self.method.reference_method(),
            )?));
        } else if let Some(ref cpcm) = self.cpcm {
            interactions.push(Box::new(new_cpcm(cpcm.clone())?));
        }

        if let Some(ref cds) = self.cds {
            interactions.push(Box::new(new_cds(cds.clone(), self.method)?));
        }

        if let Some(ref shift) = self.shift {
            let mut shift_input = shift.clone();
            shift_input.method = self.method;
            interactions.push(Box::new(ShiftModel::new(shift_input)?));
        }

        let _ = self.include_cm5;
        let model_type = infer_calculator_model_type(self);
        Ok(SolvationInteractionAssembly {
            interactions,
            model_label: calculator_model_label(model_type).to_string(),
            model_type,
        })
    }

    fn validate(&self) -> Result<()> {
        if self.alpb.is_some() && self.cpcm.is_some() {
            return Err(Error::InvalidInput(
                "SolvationInput supports one electrostatic component at a time".into(),
            ));
        }

        let mut solvents = Vec::new();
        if let Some(ref alpb) = self.alpb {
            solvents.push(("alpb", alpb.solvent.name));
        }
        if let Some(ref cpcm) = self.cpcm {
            solvents.push(("cpcm", cpcm.solvent.name));
        }
        if let Some(ref cds) = self.cds {
            solvents.push(("cds", cds.solvent.name));
        }
        if let Some(ref shift) = self.shift {
            solvents.push(("shift", shift.solvent.name));
        }

        let Some((_, first_solvent)) = solvents.first().copied() else {
            return Err(Error::InvalidInput(
                "SolvationInput requires at least one solvation component".into(),
            ));
        };
        let expected = canonical_solvent_key(first_solvent);

        for (label, solvent) in solvents.iter().skip(1).copied() {
            if canonical_solvent_key(solvent) != expected {
                return Err(Error::InvalidInput(format!(
                    "Mismatched solvation solvents: expected {} but {} uses {}",
                    first_solvent, label, solvent
                )));
            }
        }

        Ok(())
    }
}

fn electrostatic_flavor(input: &SolvationInput) -> Option<ElectrostaticFlavor> {
    if let Some(ref alpb) = input.alpb {
        Some(if alpb.alpb {
            ElectrostaticFlavor::Alpb
        } else {
            ElectrostaticFlavor::Gbsa
        })
    } else if input.cpcm.is_some() {
        Some(ElectrostaticFlavor::Cpcm)
    } else {
        None
    }
}

fn infer_calculator_model_type(input: &SolvationInput) -> SolvationModelType {
    match (
        electrostatic_flavor(input),
        input.cds.is_some(),
        input.shift.is_some(),
    ) {
        (Some(ElectrostaticFlavor::Alpb), true, _) => SolvationModelType::AlpbCds,
        (Some(ElectrostaticFlavor::Gbsa), true, _) => SolvationModelType::GbsaCds,
        (Some(ElectrostaticFlavor::Cpcm), true, _) => SolvationModelType::CpcmCds,
        (Some(ElectrostaticFlavor::Alpb), false, _) => SolvationModelType::Alpb,
        (Some(ElectrostaticFlavor::Gbsa), false, _) => SolvationModelType::Gbsa,
        (Some(ElectrostaticFlavor::Cpcm), false, _) => SolvationModelType::Cpcm,
        (None, true, _) => SolvationModelType::Cds,
        (None, false, true) => SolvationModelType::Shift,
        (None, false, false) => SolvationModelType::Shift,
    }
}

fn calculator_model_label(model_type: SolvationModelType) -> &'static str {
    model_type.name()
}

impl SolvationReferenceFamily {
    pub fn from_method_name(method: &str) -> Option<Self> {
        match method.to_ascii_lowercase().as_str() {
            "gfn2" | "gfn2-xtb" => Some(Self::Gfn2),
            _ => None,
        }
    }

    pub fn reference_method(self) -> AlpbReferenceMethod {
        match self {
            MethodFamily::Gfn2 => AlpbReferenceMethod::Gfn2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvation::alpb::AlpbModel;

    use crate::solvation::SolvationModelType;

    #[test]
    fn test_electrostatic_builder_preserves_reference_born_parameters() {
        let input = SolvationInput::new(MethodFamily::Gfn2)
            .with_electrostatic(ElectrostaticInput::alpb(Solvent::water()));
        let model = new_alpb(
            input.alpb.as_ref().unwrap().clone(),
            MethodFamily::Gfn2.reference_method(),
        )
        .unwrap();
        let reference = AlpbModel::gfn2_alpb(Solvent::water()).unwrap();

        assert_eq!(model.parameters.epsilon, reference.parameters.epsilon);
        assert_eq!(
            model.born_parameters.born_scale,
            reference.born_parameters.born_scale
        );
        assert_eq!(
            model.born_parameters.born_offset,
            reference.born_parameters.born_offset
        );
        assert_eq!(
            model.born_parameters.descreening,
            reference.born_parameters.descreening
        );
    }

    #[test]
    fn test_build_model_selects_stack_type() {
        {
            let input = SolvationInput::new(MethodFamily::Gfn2)
                .with_electrostatic(ElectrostaticInput::alpb(Solvent::water()))
                .with_cds(CdsInput::new(Solvent::water()));
            let model = input.build_model().unwrap();
            assert_eq!(model.model_type(), SolvationModelType::AlpbCds);
        }
        {
            let input = SolvationInput::new(MethodFamily::Gfn2)
                .with_shift(ShiftInput::new(MethodFamily::Gfn2, Solvent::water()));
            let model = input.build_model().unwrap();
            assert_eq!(model.model_type(), SolvationModelType::Shift);
        }
        {
            let input = SolvationInput::new(MethodFamily::Gfn2)
                .with_electrostatic(ElectrostaticInput::gbsa(Solvent::water()));
            let model = input.build_model().unwrap();
            assert_eq!(model.model_type(), SolvationModelType::Gbsa);
        }
        {
            let input = SolvationInput::new(MethodFamily::Gfn2)
                .with_electrostatic(ElectrostaticInput::gbsa(Solvent::water()))
                .with_cds(CdsInput::new(Solvent::water()).with_alpb(false));
            let model = input.build_model().unwrap();
            assert_eq!(model.model_type(), SolvationModelType::GbsaCds);
        }
        {
            let err_or_model = SolvationInput::new(MethodFamily::Gfn2)
                .with_electrostatic(ElectrostaticInput::alpb(
                    crate::solvation::data::get_solvent_data("h2o").unwrap(),
                ))
                .with_shift(ShiftInput::new(
                    MethodFamily::Gfn2,
                    crate::solvation::data::get_solvent_data("water").unwrap(),
                ))
                .build_model();
            assert!(err_or_model.is_ok());
        }
    }

    #[test]
    fn test_build_model_rejects_invalid_assemblies() {
        {
            let err = match SolvationInput::new(MethodFamily::Gfn2).build_model() {
                Ok(_) => panic!("expected missing solvation component to error"),
                Err(err) => err,
            };
            assert!(format!("{err}").contains("requires at least one solvation component"));
        }
        {
            let err = match SolvationInput::new(MethodFamily::Gfn2)
                .with_electrostatic(ElectrostaticInput::alpb(Solvent::water()))
                .with_shift(ShiftInput::new(MethodFamily::Gfn2, Solvent::methanol()))
                .build_model()
            {
                Ok(_) => panic!("expected mixed-solvent solvation assembly to error"),
                Err(err) => err,
            };
            assert!(format!("{err}").contains("Mismatched solvation solvents"));
        }
    }

    #[test]
    fn test_build_interactions_order_and_labels() {
        {
            let assembly = SolvationInput::new(MethodFamily::Gfn2)
                .with_electrostatic(ElectrostaticInput::alpb(Solvent::water()))
                .with_cds(CdsInput::new(Solvent::water()))
                .with_shift(ShiftInput::new(MethodFamily::Gfn2, Solvent::water()))
                .build_interactions()
                .unwrap();

            let labels: Vec<_> = assembly
                .interactions
                .iter()
                .map(|interaction| interaction.label())
                .collect();

            assert_eq!(assembly.model_type, SolvationModelType::AlpbCds);
            assert_eq!(assembly.model_label, "ALPB+CDS");
            assert_eq!(
                labels,
                vec![
                    "alpb/gbsa reaction field model",
                    "cds contribution to solvation",
                    "empirical free energy shift and standard state/solvent correction",
                ]
            );
        }
        {
            let assembly = SolvationInput::new(MethodFamily::Gfn2)
                .with_electrostatic(ElectrostaticInput::cpcm(Solvent::water()))
                .with_shift(ShiftInput::new(MethodFamily::Gfn2, Solvent::water()))
                .build_interactions()
                .unwrap();

            assert_eq!(assembly.interactions.len(), 2);
            assert_eq!(assembly.model_type, SolvationModelType::Cpcm);
            assert_eq!(assembly.model_label, "C-PCM");
        }
    }

}
