//! Result wrappers for API compatibility.

use crate::api::double_dictionary::DoubleDictionary;
use crate::results::Results;
use crate::xtb::singlepoint::{AccuracySettings, SinglepointResult};
use mctc::env::Real;

/// API result container for single-point outputs.
#[derive(Debug, Clone)]
pub struct VpResult {
    /// Base results object used by core routines.
    pub result: Results,
    /// SCF contribution.
    pub scf_energy: Real,
    /// Classical contribution.
    pub classical_energy: Real,
    /// Convergence state.
    pub converged: bool,
    /// Number of SCF iterations.
    pub iterations: usize,
    /// Accuracy settings used for this calculation.
    pub accuracy: AccuracySettings,
}

impl Default for VpResult {
    fn default() -> Self {
        Self {
            result: Results::default(),
            scf_energy: 0.0,
            classical_energy: 0.0,
            converged: false,
            iterations: 0,
            accuracy: AccuracySettings::default(),
        }
    }
}

impl From<SinglepointResult> for VpResult {
    fn from(item: SinglepointResult) -> Self {
        let mut result = Results::new(
            item.gradient
                .as_ref()
                .map_or(0, |gradient| gradient.nrows()),
        );
        result.energy = item.energy;
        result.energies = item.energies.to_vec();
        result.gradient = item.gradient;
        result.stress = item.stress;
        result.converged = item.converged;
        result.scf_iterations = item.iterations;
        result.solvation_energy = item.solvation_energy;
        result.solvation_model = item.solvation_model;
        result.solvation_energy_elec = item.solvation_energy_elec;
        result.solvation_energy_cds = item.solvation_energy_cds;
        result.solvation_energy_cm5 = item.solvation_energy_cm5;
        result.solvation_energy_shift = item.solvation_energy_shift;
        Self {
            result,
            scf_energy: item.scf_energy,
            classical_energy: item.classical_energy,
            converged: item.converged,
            iterations: item.iterations,
            accuracy: AccuracySettings::default(),
        }
    }
}

/// Allocate a fresh result object.
pub fn new_result_api() -> VpResult {
    VpResult::default()
}

/// Delete a result handle.
pub fn delete_result_api(_result: VpResult) {}

/// Deep-copy a result handle.
pub fn copy_result_api(result: &VpResult) -> VpResult {
    result.clone()
}

/// Build a dictionary of common post-processing values.
pub fn get_post_processing_dict_api(result: &VpResult) -> DoubleDictionary {
    let mut dict = DoubleDictionary::new();
    dict.insert("total_energy", result.result.energy);
    dict.insert("classical_energy", result.classical_energy);
    dict.insert("scf_energy", result.scf_energy);
    dict.insert("iterations", result.iterations as f64);
    dict.insert("converged", if result.converged { 1.0 } else { 0.0 });
    dict
}

/// Attach additional scalar output and keep metadata.
pub fn append_scalar_to_result(result: &mut VpResult, key: &str, value: Real) {
    result.result.energies.push(value);
    result.result.energies[0] = value;
    let mut dict = get_post_processing_dict_api(result);
    dict.insert(key, value);
    let _ = dict;
}

/// Consume a result and produce a formatted diagnostic string.
pub fn result_to_text(result: &VpResult) -> String {
    format!(
        "energy={:.10} converged={} iterations={} classical={:.10} scf={:.10}",
        result.result.energy,
        result.converged,
        result.iterations,
        result.classical_energy,
        result.scf_energy
    )
}
