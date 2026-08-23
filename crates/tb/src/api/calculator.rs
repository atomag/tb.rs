//! Calculator-compatible wrappers for API calls.

use mctc::env::Real;
use mctc::io::Structure;

use crate::api::container::VpContainer;
use crate::api::context::attach_error as attach_context_error;
use crate::api::context::{check_context_api, VpContext};
use crate::api::double_dictionary::DoubleDictionary;
use crate::api::result::VpResult;
use crate::error::{Error, Result};
use crate::wavefunction::Wavefunction;
use crate::xtb::calculator::XtbCalculator;
use crate::xtb::singlepoint::{
    xtb_singlepoint, AtomEnergyMode, CalculationOptions, ElectronicTemperature,
};

const KELVIN_TO_HARTREE: Real = 3.166_808_578_545_117e-6;

/// API-facing calculator handle.
pub struct VpCalculator {
    /// Method string.
    pub method: String,
    /// Wrapped core calculator implementation.
    inner: XtbCalculator,
    /// Canonical settings forwarded to the numerical calculation path.
    pub options: CalculationOptions,
    /// Optional post-processing payload entries.
    pub post_processing: DoubleDictionary,
    /// Optional post-processing free-form entries.
    pub post_processing_text: Vec<String>,
    context: Option<VpContext>,
}

impl VpCalculator {
    pub(crate) fn push_container(&mut self, container: VpContainer) {
        for interaction in container.interactions {
            self.inner.interactions.push(interaction);
        }
        if let Some(model_type) = container.solvation_model_type {
            self.inner.solvation_model_type = Some(model_type);
        }
        if let Some(model_label) = container.solvation_model_label {
            self.inner.solvation_model_label = Some(model_label);
        }
    }

    fn singlepoint_options(&self) -> CalculationOptions {
        let mut options = self.options.clone();
        options.atom_energy_mode = AtomEnergyMode::Atomwise;
        options
    }

    fn electronic_temperature_kelvin(&self) -> Real {
        match self.options.electronic_temperature {
            ElectronicTemperature::Explicit(value) => value / KELVIN_TO_HARTREE,
            ElectronicTemperature::MethodDefault => 298.15,
        }
    }

    fn attach_api_metadata(&self, result: &mut VpResult) {
        result.post_processing = self.post_processing.clone();
        result.post_processing_text = self.post_processing_text.clone();
        result
            .post_processing
            .insert("temperature", self.electronic_temperature_kelvin());
        result.post_processing.insert(
            "save_integrals",
            if self.options.save_integrals {
                1.0
            } else {
                0.0
            },
        );
        result.post_processing.insert(
            "mixer_damping",
            self.options
                .mixer_damping
                .unwrap_or(self.inner.mixer_damping),
        );
    }
}

fn make_default_context() -> VpContext {
    VpContext::default()
}

/// Create a GFN2-xTB calculator.
pub fn new_gfn2_calculator_api(structure: &Structure) -> Result<VpCalculator> {
    let calculator = XtbCalculator::new_gfn2(structure)?;
    let options = CalculationOptions {
        electronic_temperature: ElectronicTemperature::Explicit(298.15 * KELVIN_TO_HARTREE),
        mixer_damping: Some(calculator.mixer_damping),
        max_iterations: calculator.max_iter,
        save_integrals: calculator.save_integrals,
        ..CalculationOptions::default()
    };
    Ok(VpCalculator {
        method: String::from("GFN2-xTB"),
        inner: calculator,
        options,
        post_processing: DoubleDictionary::new(),
        post_processing_text: Vec::new(),
        context: Some(make_default_context()),
    })
}
/// Update accuracy thresholds used in single-point calls.
pub fn set_calculator_accuracy_api(
    calculator: &mut VpCalculator,
    energy_threshold: Real,
    density_threshold: Real,
) {
    calculator.options.energy_threshold = energy_threshold;
    calculator.options.density_threshold = density_threshold;
}

/// Update iteration cap used by SCF.
pub fn set_calculator_max_iter_api(calculator: &mut VpCalculator, max_iter: usize) {
    calculator.options.max_iterations = max_iter;
}

/// Update mixer damping factor.
pub fn set_calculator_mixer_damping_api(calculator: &mut VpCalculator, mixer_damping: Real) {
    calculator.options.mixer_damping = Some(mixer_damping);
}

/// Toggle integral caching flag.
pub fn set_calculator_save_integrals_api(calculator: &mut VpCalculator, save_integrals: bool) {
    calculator.options.save_integrals = save_integrals;
}

/// Update electronic temperature setting.
pub fn set_calculator_temperature_api(calculator: &mut VpCalculator, temperature: Real) {
    calculator.options.electronic_temperature =
        ElectronicTemperature::Explicit(temperature * KELVIN_TO_HARTREE);
}

/// Push a scalar post-processing entry.
pub fn push_back_post_processing_param_api(calculator: &mut VpCalculator, key: &str, value: Real) {
    calculator.post_processing.insert(key, value);
}

/// Push a textual post-processing entry.
pub fn push_back_post_processing_str_api(calculator: &mut VpCalculator, text: &str) {
    calculator.post_processing_text.push(text.to_string());
}

/// Calculate a single-point energy with the wrapped calculator.
pub fn get_singlepoint_api(
    calculator: &mut VpCalculator,
    structure: &Structure,
) -> crate::error::Result<VpResult> {
    let mut wfn = Wavefunction::default();
    let options = calculator.singlepoint_options();
    let result_options = options.clone();

    let result =
        xtb_singlepoint(structure, &calculator.inner, &mut wfn, options).map_err(|err| {
            if let Some(context) = calculator.context.as_mut() {
                attach_context_error(context, Error::InvalidInput(err.to_string()));
            }
            err
        })?;

    let mut vp_result: VpResult = result.into();
    vp_result.options = result_options;
    calculator.attach_api_metadata(&mut vp_result);
    Ok(vp_result)
}

/// Alias retained for translated symbol expectations.
pub fn check_calculator_context_api(context: &VpContext, calculator: &VpCalculator) -> bool {
    check_context_api(context)
        && !calculator.method.is_empty()
        && calculator.options.max_iterations > 0
}

/// Internal helper for C-compatible workflows.
pub fn build_contexted_calculator(
    context: Option<VpContext>,
    calculator: VpCalculator,
) -> VpCalculator {
    let mut calc = calculator;
    calc.context = context.or_else(|| Some(make_default_context()));
    calc
}

/// Create a direct xTB-style calculator handle (defaults to GFN2-xTB settings).
pub fn new_xtb_calculator_api(structure: &Structure) -> Result<VpCalculator> {
    new_gfn2_calculator_api(structure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn hydrogen_molecule() -> Structure {
        Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap()
    }

    #[test]
    fn compatibility_temperature_reaches_singlepoint_accuracy() {
        let structure = hydrogen_molecule();
        let mut calculator = new_gfn2_calculator_api(&structure).unwrap();
        set_calculator_temperature_api(&mut calculator, 600.0);

        let options = calculator.singlepoint_options();

        assert_eq!(
            options.electronic_temperature,
            ElectronicTemperature::Explicit(600.0 * KELVIN_TO_HARTREE)
        );
    }

    #[test]
    fn compatibility_post_processing_is_retained_in_result() {
        let structure = hydrogen_molecule();
        let mut calculator = new_gfn2_calculator_api(&structure).unwrap();
        push_back_post_processing_param_api(&mut calculator, "custom", 3.25);
        push_back_post_processing_str_api(&mut calculator, "analysis=enabled");
        set_calculator_save_integrals_api(&mut calculator, true);

        let mut result = VpResult::default();
        calculator.attach_api_metadata(&mut result);

        assert_eq!(result.post_processing.get("custom"), Some(3.25));
        assert_eq!(result.post_processing.get("temperature"), Some(298.15));
        assert_eq!(result.post_processing.get("save_integrals"), Some(1.0));
        assert_eq!(result.post_processing_text, vec!["analysis=enabled"]);
    }
}
