//! Calculator-compatible wrappers for API calls.

use mctc::env::Real;
use mctc::io::Structure;

use crate::api::container::VpContainer;
use crate::api::context::attach_error as attach_context_error;
use crate::api::context::{check_context_api, VpContext};
use crate::api::double_dictionary::DoubleDictionary;
use crate::api::result::{get_post_processing_dict_api, VpResult};
use crate::error::{Error, Result};
use crate::wavefunction::Wavefunction;
use crate::xtb::calculator::XtbCalculator;
use crate::xtb::singlepoint::{xtb_singlepoint, AccuracySettings, AtomEnergyMode};

/// API-facing calculator handle.
pub struct VpCalculator {
    /// Method string.
    pub method: String,
    /// Wrapped core calculator implementation.
    inner: XtbCalculator,
    /// Settings used when forwarding single-point calls.
    pub accuracy: AccuracySettings,
    /// User-visible runtime options.
    pub temperature: Real,
    pub max_iter: usize,
    pub mixer_damping: Real,
    pub save_integrals: bool,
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
}

fn make_default_context() -> VpContext {
    VpContext::default()
}

/// Create a GFN2-xTB calculator.
pub fn new_gfn2_calculator_api(structure: &Structure) -> Result<VpCalculator> {
    let calculator = XtbCalculator::new_gfn2(structure)?;
    Ok(VpCalculator {
        method: String::from("GFN2-xTB"),
        inner: calculator,
        accuracy: AccuracySettings::default(),
        temperature: 298.15,
        max_iter: 250,
        mixer_damping: 0.4,
        save_integrals: false,
        post_processing: DoubleDictionary::new(),
        post_processing_text: Vec::new(),
        context: Some(make_default_context()),
    })
}

/// Create a GFN1-xTB calculator.
pub fn new_gfn1_calculator_api(structure: &Structure) -> Result<VpCalculator> {
    let calculator = XtbCalculator::new_gfn1(structure)?;
    Ok(VpCalculator {
        method: String::from("GFN1-xTB"),
        inner: calculator,
        accuracy: AccuracySettings::default(),
        temperature: 298.15,
        max_iter: 250,
        mixer_damping: 0.4,
        save_integrals: false,
        post_processing: DoubleDictionary::new(),
        post_processing_text: Vec::new(),
        context: Some(make_default_context()),
    })
}

/// Create an IPEA1-xTB calculator.
pub fn new_ipea1_calculator_api(structure: &Structure) -> Result<VpCalculator> {
    let calculator = XtbCalculator::new_ipea1(structure)?;
    Ok(VpCalculator {
        method: String::from("IPEA1-xTB"),
        inner: calculator,
        accuracy: AccuracySettings::default(),
        temperature: 298.15,
        max_iter: 250,
        mixer_damping: 0.4,
        save_integrals: false,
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
    calculator.accuracy.energy_threshold = energy_threshold;
    calculator.accuracy.density_threshold = density_threshold;
}

/// Update iteration cap used by SCF.
pub fn set_calculator_max_iter_api(calculator: &mut VpCalculator, max_iter: usize) {
    calculator.max_iter = max_iter;
    calculator.inner.max_iter = max_iter;
}

/// Update mixer damping factor.
pub fn set_calculator_mixer_damping_api(calculator: &mut VpCalculator, mixer_damping: Real) {
    calculator.mixer_damping = mixer_damping;
    calculator.inner.mixer_damping = mixer_damping;
}

/// Toggle integral caching flag.
pub fn set_calculator_save_integrals_api(calculator: &mut VpCalculator, save_integrals: bool) {
    calculator.save_integrals = save_integrals;
    calculator.inner.save_integrals = save_integrals;
}

/// Update electronic temperature setting.
pub fn set_calculator_temperature_api(calculator: &mut VpCalculator, temperature: Real) {
    calculator.temperature = temperature;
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
    let mut accuracy = calculator.accuracy.clone();
    accuracy.max_iterations = calculator.max_iter;
    accuracy.atom_energy_mode = AtomEnergyMode::Atomwise;
    let result_accuracy = accuracy.clone();

    let result =
        xtb_singlepoint(structure, &calculator.inner, &mut wfn, accuracy).map_err(|err| {
            if let Some(context) = calculator.context.as_mut() {
                attach_context_error(context, Error::InvalidInput(err.to_string()));
            }
            err
        })?;

    let mut vp_result: VpResult = result.into();
    vp_result.accuracy = result_accuracy;
    let mut _post = get_post_processing_dict_api(&vp_result);
    _post.insert("temperature", calculator.temperature);
    _post.insert(
        "save_integrals",
        if calculator.save_integrals { 1.0 } else { 0.0 },
    );
    _post.insert("mixer_damping", calculator.mixer_damping);
    let _ = _post;
    Ok(vp_result)
}

/// Alias retained for translated symbol expectations.
pub fn check_calculator_context_api(context: &VpContext, calculator: &VpCalculator) -> bool {
    check_context_api(context) && !calculator.method.is_empty() && calculator.max_iter > 0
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
