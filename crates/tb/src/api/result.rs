//! Result wrappers for API compatibility.

use crate::api::double_dictionary::DoubleDictionary;
use crate::xtb::singlepoint::{CalculationOptions, CalculationResult};
use mctc::env::Real;

/// API adapter around the canonical calculation result and options.
#[derive(Debug, Clone)]
pub struct VpResult {
    /// Canonical result returned by the numerical calculation path.
    pub result: CalculationResult,
    /// Canonical options used for this calculation.
    pub options: CalculationOptions,
    /// Scalar post-processing metadata retained by the compatibility API.
    pub post_processing: DoubleDictionary,
    /// Free-form post-processing metadata retained by the compatibility API.
    pub post_processing_text: Vec<String>,
}

impl Default for VpResult {
    fn default() -> Self {
        Self {
            result: CalculationResult::default(),
            options: CalculationOptions::default(),
            post_processing: DoubleDictionary::new(),
            post_processing_text: Vec::new(),
        }
    }
}

impl From<CalculationResult> for VpResult {
    fn from(result: CalculationResult) -> Self {
        Self {
            result,
            ..Self::default()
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
    let mut dict = result.post_processing.clone();
    dict.insert("total_energy", result.result.energy);
    dict.insert("classical_energy", result.result.classical_energy);
    dict.insert("scf_energy", result.result.scf_energy);
    dict.insert("iterations", result.result.iterations as f64);
    dict.insert("converged", if result.result.converged { 1.0 } else { 0.0 });
    dict
}

/// Attach additional scalar output and keep metadata.
pub fn append_scalar_to_result(result: &mut VpResult, key: &str, value: Real) {
    result.post_processing.insert(key, value);
}

/// Consume a result and produce a formatted diagnostic string.
pub fn result_to_text(result: &VpResult) -> String {
    format!(
        "energy={:.10} converged={} iterations={} classical={:.10} scf={:.10}",
        result.result.energy,
        result.result.converged,
        result.result.iterations,
        result.result.classical_energy,
        result.result.scf_energy
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_scalar_retains_per_atom_energies() {
        let mut result = VpResult::default();
        result.result.energies = ndarray::Array1::from_vec(vec![1.0, 2.0, 3.0]);

        append_scalar_to_result(&mut result, "custom", 4.5);

        assert_eq!(
            result.result.energies.as_slice(),
            Some([1.0, 2.0, 3.0].as_slice())
        );
        assert_eq!(result.post_processing.get("custom"), Some(4.5));
        assert_eq!(
            get_post_processing_dict_api(&result).get("custom"),
            Some(4.5)
        );
    }

    #[test]
    fn canonical_result_values_override_reserved_metadata_keys() {
        let mut result = VpResult::default();
        result.result.energy = -1.25;
        result.post_processing.insert("total_energy", 99.0);
        result.post_processing.insert("custom", 7.0);

        let metadata = get_post_processing_dict_api(&result);

        assert_eq!(metadata.get("total_energy"), Some(-1.25));
        assert_eq!(metadata.get("custom"), Some(7.0));
    }
}
