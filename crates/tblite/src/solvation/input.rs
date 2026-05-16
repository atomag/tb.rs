//! Canonical solvation input assembly.
//!
//! Reference: `tblite/src/tblite/solvation/input.f90`

use mctc::env::{Error, Result};

use super::alpb::{AlpbFlavor, AlpbInput, AlpbModel, AlpbReferenceMethod, BornKernel};
use super::cds::{CdsInput, CdsModel};
use super::cpcm::{CpcmInput, CpcmModel};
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

#[derive(Debug, Clone, Default)]
pub struct SolvationInput {
    pub method: MethodFamily,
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
    pub fn new(method: MethodFamily) -> Self {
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
            Some(Box::new(build_alpb_model(alpb, self.method)?) as Box<dyn SolvationModel>)
        } else if let Some(ref cpcm) = self.cpcm {
            Some(Box::new(CpcmModel::from_input(cpcm.clone())?) as Box<dyn SolvationModel>)
        } else {
            None
        };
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

        if let Some(ref alpb) = self.alpb {
            interactions.push(Box::new(build_alpb_model(alpb, self.method)?));
        } else if let Some(ref cpcm) = self.cpcm {
            interactions.push(Box::new(CpcmModel::from_input(cpcm.clone())?));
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

fn build_alpb_model(input: &AlpbInput, method: MethodFamily) -> Result<AlpbModel> {
    let flavor = if input.alpb {
        AlpbFlavor::Alpb
    } else {
        AlpbFlavor::Gbsa
    };
    let mut model =
        AlpbModel::from_reference(input.solvent.clone(), method.reference_method(), flavor)?;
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
        if let Some(ref descreening) = input.descreening {
            model.parameters.descreening = Some(descreening.clone());
            model.born_parameters.descreening = Some(descreening.clone());
        }
    }
    model.kernel = input.kernel;
    Ok(model)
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
    fn test_upstream_input_types_are_mirrored() {
        let solvent = Solvent::water();
        let alpb = crate::solvation::alpb::AlpbInput::new(solvent.clone());
        let cpcm = crate::solvation::cpcm::CpcmInput::new(solvent.clone());
        let cds = crate::solvation::cds::CdsInput::new(solvent.clone());

        assert_eq!(alpb.dielectric_const, solvent.epsilon);
        assert_eq!(alpb.born_scale, 1.0);
        assert_eq!(alpb.born_offset, 0.0);
        assert_eq!(alpb.kernel, BornKernel::P16);
        assert!(alpb.alpb);
        assert_eq!(cpcm.dielectric_const, solvent.epsilon);
        assert_eq!(cpcm.nang, crate::solvation::lebedev::grid_size(6));
        assert_eq!(cpcm.rscale, 1.0);
        assert_eq!(cpcm.conv, 1.0e-8);
        assert_eq!(cpcm.eta, 2.0);
        assert_eq!(cpcm.lmax, 6);
        assert_eq!(cds.probe, 1.889_726_124_620_440_4);
        assert_eq!(cds.nang, 230);
        assert!(cds.alpb);

        let input = SolvationInput::new(MethodFamily::Gfn2)
            .with_alpb(alpb)
            .with_cds(cds)
            .with_shift(ShiftInput::new(MethodFamily::Gfn2, solvent));

        assert!(input.alpb.is_some());
        assert!(input.cpcm.is_none());
        assert!(input.cds.is_some());
        assert!(input.shift.is_some());
        assert_eq!(
            input.build_model().unwrap().model_type(),
            SolvationModelType::AlpbCds
        );

        let cpcm_input = SolvationInput::new(MethodFamily::Gfn2).with_cpcm(cpcm);
        assert!(cpcm_input.cpcm.is_some());
        assert!(cpcm_input.alpb.is_none());
        assert_eq!(
            cpcm_input.build_model().unwrap().model_type(),
            SolvationModelType::Cpcm
        );
    }

    #[test]
    fn test_legacy_electrostatic_builder_preserves_reference_born_parameters() {
        let input = SolvationInput::new(MethodFamily::Gfn2)
            .with_electrostatic(ElectrostaticInput::alpb(Solvent::water()));
        let model =
            super::build_alpb_model(input.alpb.as_ref().unwrap(), MethodFamily::Gfn2).unwrap();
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
