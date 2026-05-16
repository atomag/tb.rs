//! Canonical solvation input assembly.
//!
//! Reference: `tblite/src/tblite/solvation/input.f90`

use mctc::env::{Error, Result};

use super::alpb::{AlpbFlavor, AlpbModel, AlpbReferenceMethod, BornKernel};
use super::cds::CdsModel;
use super::cpcm::CpcmModel;
use super::data::canonical_solvent_key;
use super::shift::{ShiftInput, ShiftModel};
use super::{SolvationModel, SolvationModelType, SolvationStack, Solvent};
use crate::container::InteractionType;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MethodFamily {
    Gfn1,
    #[default]
    Gfn2,
}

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

#[derive(Debug, Clone)]
pub struct CdsInput {
    pub solvent: Solvent,
    pub alpb: bool,
}

impl CdsInput {
    pub fn new(solvent: Solvent) -> Self {
        Self {
            solvent,
            alpb: true,
        }
    }

    pub fn with_alpb(mut self, alpb: bool) -> Self {
        self.alpb = alpb;
        self
    }
}

#[derive(Debug, Clone, Default)]
pub struct SolvationInput {
    pub method: MethodFamily,
    pub electrostatic: Option<ElectrostaticInput>,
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
    pub fn new(method: MethodFamily) -> Self {
        Self {
            method,
            ..Self::default()
        }
    }

    pub fn with_electrostatic(mut self, electrostatic: ElectrostaticInput) -> Self {
        self.electrostatic = Some(electrostatic);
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

        let electrostatic = self
            .electrostatic
            .as_ref()
            .map(|input| match input.flavor {
                ElectrostaticFlavor::Alpb => AlpbModel::from_reference(
                    input.solvent.clone(),
                    self.method.reference_method(),
                    AlpbFlavor::Alpb,
                )
                .map(|model| apply_born_kernel_override(model, input.born_kernel))
                .map(|model| Box::new(model) as Box<dyn SolvationModel>),
                ElectrostaticFlavor::Gbsa => AlpbModel::from_reference(
                    input.solvent.clone(),
                    self.method.reference_method(),
                    AlpbFlavor::Gbsa,
                )
                .map(|model| apply_born_kernel_override(model, input.born_kernel))
                .map(|model| Box::new(model) as Box<dyn SolvationModel>),
                ElectrostaticFlavor::Cpcm => {
                    Ok(Box::new(CpcmModel::new(input.solvent.clone())) as Box<dyn SolvationModel>)
                }
            })
            .transpose()?;
        let cds = self
            .cds
            .as_ref()
            .map(|input| {
                CdsModel::from_reference(input.solvent.clone(), self.method, input.alpb)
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

        if let Some(ref electrostatic) = self.electrostatic {
            match electrostatic.flavor {
                ElectrostaticFlavor::Alpb => {
                    let model = AlpbModel::from_reference(
                        electrostatic.solvent.clone(),
                        self.method.reference_method(),
                        AlpbFlavor::Alpb,
                    )?;
                    interactions.push(Box::new(apply_born_kernel_override(
                        model,
                        electrostatic.born_kernel,
                    )))
                }
                ElectrostaticFlavor::Gbsa => {
                    let model = AlpbModel::from_reference(
                        electrostatic.solvent.clone(),
                        self.method.reference_method(),
                        AlpbFlavor::Gbsa,
                    )?;
                    interactions.push(Box::new(apply_born_kernel_override(
                        model,
                        electrostatic.born_kernel,
                    )))
                }
                ElectrostaticFlavor::Cpcm => {
                    interactions.push(Box::new(CpcmModel::new(electrostatic.solvent.clone())))
                }
            }
        }

        if let Some(ref cds) = self.cds {
            interactions.push(Box::new(CdsModel::from_reference(
                cds.solvent.clone(),
                self.method,
                cds.alpb,
            )?));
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
        let mut solvents = Vec::new();
        if let Some(ref electrostatic) = self.electrostatic {
            solvents.push(("electrostatic", electrostatic.solvent.name));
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

fn apply_born_kernel_override(mut model: AlpbModel, kernel: Option<BornKernel>) -> AlpbModel {
    if let Some(kernel) = kernel {
        model.parameters.kernel = kernel;
        model.kernel = kernel;
    }
    model
}

fn infer_calculator_model_type(input: &SolvationInput) -> SolvationModelType {
    match (
        input
            .electrostatic
            .as_ref()
            .map(|electrostatic| electrostatic.flavor),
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

impl MethodFamily {
    pub fn from_method_name(method: &str) -> Self {
        let method = method.to_ascii_uppercase();
        if method.starts_with("GFN1") || method.starts_with("IPEA1") {
            MethodFamily::Gfn1
        } else {
            MethodFamily::Gfn2
        }
    }

    pub fn reference_method(self) -> AlpbReferenceMethod {
        match self {
            MethodFamily::Gfn1 => AlpbReferenceMethod::Gfn1,
            MethodFamily::Gfn2 => AlpbReferenceMethod::Gfn2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    use crate::solvation::SolvationModelType;
    use mctc::io::{Element, PeriodicBoundary, Structure};
    use nalgebra::Point3;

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

    #[test]
    fn test_build_alpb_cds_stack() {
        let input = SolvationInput::new(MethodFamily::Gfn2)
            .with_electrostatic(ElectrostaticInput::alpb(Solvent::water()))
            .with_cds(CdsInput::new(Solvent::water()));
        let model = input.build_model().unwrap();
        assert_eq!(model.model_type(), SolvationModelType::AlpbCds);
    }

    #[test]
    fn test_build_shift_stack() {
        let input = SolvationInput::new(MethodFamily::Gfn2)
            .with_shift(ShiftInput::new(MethodFamily::Gfn2, Solvent::water()));
        let model = input.build_model().unwrap();
        assert_eq!(model.model_type(), SolvationModelType::Shift);
    }

    #[test]
    fn test_build_gbsa_stack_uses_reference_loader() {
        let input = SolvationInput::new(MethodFamily::Gfn2)
            .with_electrostatic(ElectrostaticInput::gbsa(Solvent::water()));
        let model = input.build_model().unwrap();
        assert_eq!(model.model_type(), SolvationModelType::Gbsa);
    }

    #[test]
    fn test_build_gbsa_cds_stack_uses_reference_loader() {
        let input = SolvationInput::new(MethodFamily::Gfn2)
            .with_electrostatic(ElectrostaticInput::gbsa(Solvent::water()))
            .with_cds(CdsInput::new(Solvent::water()).with_alpb(false));
        let model = input.build_model().unwrap();
        assert_eq!(model.model_type(), SolvationModelType::GbsaCds);
    }

    #[test]
    fn test_build_model_requires_component() {
        let err = match SolvationInput::new(MethodFamily::Gfn2).build_model() {
            Ok(_) => panic!("expected missing solvation component to error"),
            Err(err) => err,
        };
        assert!(format!("{err}").contains("requires at least one solvation component"));
    }

    #[test]
    fn test_build_model_rejects_mixed_solvents() {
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

    #[test]
    fn test_build_model_accepts_equivalent_solvent_aliases() {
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

    #[test]
    fn test_build_shift_uses_top_level_method_family() {
        let structure = test_structure();
        let charges = array![0.0];
        let model = SolvationInput::new(MethodFamily::Gfn1)
            .with_shift(ShiftInput::new(MethodFamily::Gfn2, Solvent::water()))
            .build_model()
            .unwrap();
        let state = model.calculate(&structure, &charges).unwrap();
        let expected = ShiftModel::new(ShiftInput::new(MethodFamily::Gfn1, Solvent::water()))
            .unwrap()
            .calculate(&structure, &charges)
            .unwrap();

        assert_eq!(model.model_type(), SolvationModelType::Shift);
        assert_eq!(state.energy_shift, expected.energy_shift);
    }

    #[test]
    fn test_build_interactions_orders_components_in_fortran_sequence() {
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

    #[test]
    fn test_build_interactions_keeps_electrostatic_reporting_label_with_shift() {
        let assembly = SolvationInput::new(MethodFamily::Gfn2)
            .with_electrostatic(ElectrostaticInput::cpcm(Solvent::water()))
            .with_shift(ShiftInput::new(MethodFamily::Gfn2, Solvent::water()))
            .build_interactions()
            .unwrap();

        assert_eq!(assembly.interactions.len(), 2);
        assert_eq!(assembly.model_type, SolvationModelType::Cpcm);
        assert_eq!(assembly.model_label, "C-PCM");
    }

    #[test]
    fn test_method_family_detection_is_case_insensitive() {
        assert_eq!(
            MethodFamily::from_method_name("gfn1-xtb"),
            MethodFamily::Gfn1
        );
        assert_eq!(MethodFamily::from_method_name("ipea1"), MethodFamily::Gfn1);
        assert_eq!(MethodFamily::from_method_name("gfn2"), MethodFamily::Gfn2);
    }
}
