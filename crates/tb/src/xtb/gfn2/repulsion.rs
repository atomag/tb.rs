//! GFN2 parameter binding for the shared effective-repulsion kernel.

use super::parameters::repulsion::{ALPHA, EFFECTIVE_CHARGE};
use super::parameters::Parameters;
use crate::repulsion::effective::{
    create_repulsion_parameters, get_atomic_numbers, unique_elements, EffectiveRepulsion,
    RepulsionParameters, DEFAULT_CUTOFF, DEFAULT_KEXP, DEFAULT_KEXP_LIGHT, DEFAULT_REXP,
};
use mctc::env::Real;
use mctc::io::{Element, Structure};

/// Create GFN2-xTB repulsion parameters
///
/// # Arguments
///
/// * `elements` - Element atomic numbers for each unique element
/// * `cutoff` - Optional real-space cutoff
///
/// # Returns
///
/// GFN2-xTB repulsion parameters
pub(crate) fn parameters(elements: &[usize], cutoff: Option<Real>) -> RepulsionParameters {
    let n_unique = elements.len();
    let mut alpha = vec![0.0; n_unique];
    let mut zeff = vec![0.0; n_unique];

    for (i, &elem) in elements.iter().enumerate() {
        let idx = elem.saturating_sub(1).min(85);
        alpha[i] = ALPHA[idx];
        zeff[i] = EFFECTIVE_CHARGE[idx];
    }

    create_repulsion_parameters(
        &alpha,
        &zeff,
        elements,
        DEFAULT_KEXP,
        DEFAULT_KEXP_LIGHT,
        DEFAULT_REXP,
        cutoff.unwrap_or(DEFAULT_CUTOFF),
    )
}

impl EffectiveRepulsion {
    /// Create from GFN2-xTB parameters and full structure
    fn from_gfn2_structure(params: &Parameters, structure: &Structure) -> Self {
        Self::from_gfn2_params(params, &structure.elements)
    }

    /// Create from default GFN2-xTB parameters and full structure
    pub fn from_gfn2(structure: &Structure) -> Self {
        let params = Parameters::default();
        Self::from_gfn2_structure(&params, structure)
    }

    /// Create from GFN2-xTB parameter set and structure elements
    fn from_gfn2_params(params: &Parameters, elements: &[Element]) -> Self {
        let unique_elements = unique_elements(&get_atomic_numbers(elements));
        let max_param_index = params.rep_alpha.len().saturating_sub(1).max(0);

        let alpha: Vec<Real> = unique_elements
            .iter()
            .map(|&z| params.rep_alpha[z.saturating_sub(1).min(max_param_index)])
            .collect();
        let zeff: Vec<Real> = unique_elements
            .iter()
            .map(|&z| params.rep_zeff[z.saturating_sub(1).min(max_param_index)])
            .collect();

        let repulsion_parameters = create_repulsion_parameters(
            &alpha,
            &zeff,
            &unique_elements,
            params.rep_kexp,
            params.rep_kexp_light,
            params.rep_rexp,
            DEFAULT_CUTOFF,
        );
        Self::new(repulsion_parameters)
    }

    /// Create GFN2-xTB repulsion calculator
    ///
    /// # Arguments
    ///
    /// * `elements` - Element atomic numbers for each unique element
    /// * `cutoff` - Optional real-space cutoff
    ///
    /// # Returns
    ///
    /// GFN2-xTB effective repulsion calculator
    pub fn gfn2(elements: &[usize], cutoff: Option<Real>) -> Self {
        let params = parameters(elements, cutoff);
        Self::new(params)
    }
}
