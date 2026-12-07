#[cfg(test)]
use super::portable_erf_f32;
#[cfg(test)]
use crate::error::{Error, Result};

/// One signed contribution in the released g-xTB static-H1 atom field.
///
/// The host owns element-table lookup, lattice-image enumeration, cutoff
/// filtering, and per-atom stable ordering. The shader owns the recovered
/// damping law and deterministic reduction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbH1FieldTermF32 {
    pub displacement: [f32; 3],
    pub pair_scale: f32,
    pub reference_distance: f32,
    /// `-1` for the recovered `iat` destination and `+1` for `jat`.
    pub sign: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "webgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub(crate) struct GxtbH1FieldPairF32 {
    pub atoms: [u32; 2],
    pub scale_reference: [f32; 2],
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbH1FieldInputF32 {
    pub atom_count: u32,
    /// CSR-style term offsets with length `atom_count + 1`.
    pub offsets: Vec<u32>,
    pub terms: Vec<GxtbH1FieldTermF32>,
    pub steepness: f32,
}

#[cfg(test)]
pub(crate) fn validate_gxtb_h1_field_input_f32(input: &GxtbH1FieldInputF32) -> Result<()> {
    if input.atom_count == 0 {
        return Err(Error::InvalidInput(
            "native-f32 released g-xTB static H1 field needs at least one atom".to_string(),
        ));
    }
    let atom_count = input.atom_count as usize;
    if input.offsets.len() != atom_count + 1 {
        return Err(Error::InvalidInput(format!(
            "native-f32 released g-xTB static H1 field needs {} offsets, got {}",
            atom_count + 1,
            input.offsets.len()
        )));
    }
    if input.offsets[0] != 0 || input.offsets[atom_count] as usize != input.terms.len() {
        return Err(Error::InvalidInput(
            "native-f32 released g-xTB static H1 field offsets do not cover the term array"
                .to_string(),
        ));
    }
    if input.offsets.windows(2).any(|window| window[0] > window[1]) {
        return Err(Error::InvalidInput(
            "native-f32 released g-xTB static H1 field offsets are not monotone".to_string(),
        ));
    }
    if !input.steepness.is_finite() || input.steepness <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "native-f32 released g-xTB static H1 field steepness must be positive, got {}",
            input.steepness
        )));
    }
    for (index, term) in input.terms.iter().enumerate() {
        let distance_squared = term
            .displacement
            .iter()
            .map(|value| value * value)
            .sum::<f32>();
        if !term.displacement.iter().all(|value| value.is_finite())
            || !distance_squared.is_finite()
            || distance_squared <= f32::MIN_POSITIVE
            || !term.pair_scale.is_finite()
            || !term.reference_distance.is_finite()
            || term.reference_distance <= 0.0
            || !term.sign.is_finite()
            || term.sign.abs() != 1.0
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 released g-xTB static H1 field term {index} is invalid"
            )));
        }
    }
    Ok(())
}

/// Evaluate the released static-H1 atom field through deterministic adjacency reductions.
#[cfg(test)]
pub(crate) fn gxtb_h1_anisotropy_field_f32(input: &GxtbH1FieldInputF32) -> Result<Vec<[f32; 3]>> {
    validate_gxtb_h1_field_input_f32(input)?;
    let atom_count = input.atom_count as usize;
    let mut field = vec![[0.0_f32; 3]; atom_count];
    for atom in 0..atom_count {
        let start = input.offsets[atom] as usize;
        let end = input.offsets[atom + 1] as usize;
        for term in &input.terms[start..end] {
            let distance = term
                .displacement
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            let argument = -input.steepness * (distance - term.reference_distance);
            let count = 0.5 * (1.0 + portable_erf_f32(argument));
            let signed_prefactor = term.sign * term.pair_scale * count;
            for component in 0..3 {
                field[atom][component] =
                    signed_prefactor.mul_add(term.displacement[component], field[atom][component]);
            }
        }
    }
    if !field.iter().flatten().all(|value| value.is_finite()) {
        return Err(Error::Numerical(
            "native-f32 released g-xTB static H1 field produced a non-finite value".to_string(),
        ));
    }
    Ok(field)
}
