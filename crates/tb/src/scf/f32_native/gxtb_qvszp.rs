use crate::error::{Error, Result};

const QVSZP_CN_SQRT_EPS_F32: f32 = 1.0e-12;
const QVSZP_CN_SQRT_SHIFT_F32: f32 = 1.0e-6;
const QVSZP_SQRT_PI3_F32: f32 = 5.568_328;
const QVSZP_DFACT_F32: [f32; 4] = [1.0, 1.0, 3.0, 15.0];
pub(crate) const GXTB_QVSZP_MAX_ANGULAR_F32: u32 = 3;

/// Atom-local inputs of the source/binary g-xTB q-vSZP descriptor callback.
///
/// Parameter order is `(k0, k1, k2, k3)`. Callers select either the normal
/// descriptor parameters or the separately prepared H0-scaled parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbQvszpAtomF32 {
    pub charge: f32,
    pub coordination_number: f32,
    pub eeqbc_charge: f32,
    pub parameters: [f32; 4],
}

/// One primitive-normalized q-vSZP table row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbQvszpPrimitiveF32 {
    pub exponent: f32,
    pub base_coefficient: f32,
    pub charge_coefficient: f32,
}

/// One shell descriptor referencing its atom-local effective-charge source.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbQvszpShellInputF32 {
    pub angular: u32,
    pub atom: u32,
    pub primitives: Vec<GxtbQvszpPrimitiveF32>,
}

/// Materialized normalized q-vSZP shell and its local `q_eff` response.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbQvszpPreparedShellF32 {
    pub angular: u32,
    pub atom: u32,
    pub effective_charge: f32,
    pub self_overlap: f32,
    pub normalization: f32,
    pub normalization_derivative: f32,
    pub exponents: Vec<f32>,
    pub coefficients: Vec<f32>,
    pub coefficient_derivatives: Vec<f32>,
}

pub(crate) fn validate_gxtb_qvszp_shell_inputs_f32(
    atoms: &[GxtbQvszpAtomF32],
    shells: &[GxtbQvszpShellInputF32],
) -> Result<usize> {
    if atoms.is_empty() {
        return Err(Error::InvalidInput(
            "native-f32 g-xTB q-vSZP preparation needs at least one atom".to_string(),
        ));
    }
    for (atom_index, atom) in atoms.iter().enumerate() {
        if !atom.charge.is_finite()
            || !atom.coordination_number.is_finite()
            || atom.coordination_number < 0.0
            || !atom.eeqbc_charge.is_finite()
            || !atom.parameters.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB q-vSZP atom {atom_index} contains invalid descriptor data"
            )));
        }
    }

    let mut primitive_count = 0usize;
    for (shell_index, shell) in shells.iter().enumerate() {
        if shell.angular > GXTB_QVSZP_MAX_ANGULAR_F32 {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB q-vSZP shell {shell_index} has unsupported angular momentum {}",
                shell.angular
            )));
        }
        if shell.atom as usize >= atoms.len() || shell.primitives.is_empty() {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB q-vSZP shell {shell_index} has an invalid atom or empty primitive list"
            )));
        }
        for (primitive_index, primitive) in shell.primitives.iter().enumerate() {
            if !primitive.exponent.is_finite()
                || primitive.exponent <= 0.0
                || !primitive.base_coefficient.is_finite()
                || !primitive.charge_coefficient.is_finite()
            {
                return Err(Error::InvalidInput(format!(
                    "native-f32 g-xTB q-vSZP shell {shell_index} primitive {primitive_index} is invalid"
                )));
            }
        }
        primitive_count = primitive_count
            .checked_add(shell.primitives.len())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "native-f32 g-xTB q-vSZP primitive extent overflows usize".to_string(),
                )
            })?;
    }
    Ok(primitive_count)
}

#[inline]
pub(crate) fn gxtb_qvszp_effective_charge_source_f32(atom: GxtbQvszpAtomF32) -> f32 {
    let [k0, k1, k2, k3] = atom.parameters;
    k0 * (atom.charge - k1 * atom.charge * atom.charge)
        + k2 * ((atom.coordination_number + QVSZP_CN_SQRT_EPS_F32).sqrt() - QVSZP_CN_SQRT_SHIFT_F32)
        + k3 * atom.coordination_number * atom.eeqbc_charge
}

#[inline]
fn primitive_self_overlap_f32(angular: u32, exponent_i: f32, exponent_j: f32) -> f32 {
    let exponent_sum = exponent_i + exponent_j;
    let angular_f32 = angular as f32;
    QVSZP_DFACT_F32[angular as usize] * QVSZP_SQRT_PI3_F32
        / (2.0_f32.powi(angular as i32) * exponent_sum.powf(angular_f32 + 1.5))
}

/// Prepare source/binary q-vSZP contraction roots and normalized coefficients.
///
/// The descriptor columns already include tblite's primitive Gaussian
/// normalization. The recurrence therefore contracts them with the exact
/// unnormalized onsite spherical integral
/// `(2l-1)!! * pi^(3/2) / (2^l * (a_i+a_j)^(l+3/2))`. The callback applies
/// `N=S^-1/2` and carries `dN/dq_eff` beside the normalized coefficients.
pub(crate) fn gxtb_qvszp_prepare_shells_f32(
    atoms: &[GxtbQvszpAtomF32],
    shells: &[GxtbQvszpShellInputF32],
) -> Result<Vec<GxtbQvszpPreparedShellF32>> {
    validate_gxtb_qvszp_shell_inputs_f32(atoms, shells)?;
    shells
        .iter()
        .enumerate()
        .map(|(shell_index, shell)| {
            let effective_charge = gxtb_qvszp_effective_charge_source_f32(atoms[shell.atom as usize]);
            let unnormalized = shell
                .primitives
                .iter()
                .map(|primitive| {
                    primitive
                        .charge_coefficient
                        .mul_add(effective_charge, primitive.base_coefficient)
                })
                .collect::<Vec<_>>();

            let mut self_overlap = 0.0_f32;
            let mut overlap_derivative = 0.0_f32;
            for (i, primitive_i) in shell.primitives.iter().enumerate() {
                for (j, primitive_j) in shell.primitives.iter().enumerate() {
                    let primitive_overlap = primitive_self_overlap_f32(
                        shell.angular,
                        primitive_i.exponent,
                        primitive_j.exponent,
                    );
                    self_overlap = (unnormalized[i] * unnormalized[j])
                        .mul_add(primitive_overlap, self_overlap);
                    let coefficient_derivative = primitive_i.charge_coefficient * unnormalized[j]
                        + unnormalized[i] * primitive_j.charge_coefficient;
                    overlap_derivative = coefficient_derivative
                        .mul_add(primitive_overlap, overlap_derivative);
                }
            }
            if !self_overlap.is_finite() || self_overlap <= f32::MIN_POSITIVE {
                return Err(Error::Numerical(format!(
                    "native-f32 g-xTB q-vSZP shell {shell_index} has invalid self-overlap {self_overlap}"
                )));
            }
            let normalization = self_overlap.sqrt().recip();
            let normalization_derivative =
                -0.5 * overlap_derivative * normalization / self_overlap;
            let coefficients = unnormalized
                .iter()
                .map(|value| normalization * value)
                .collect::<Vec<_>>();
            let coefficient_derivatives = unnormalized
                .iter()
                .zip(&shell.primitives)
                .map(|(&value, primitive)| {
                    normalization_derivative
                        .mul_add(value, normalization * primitive.charge_coefficient)
                })
                .collect::<Vec<_>>();
            if !effective_charge.is_finite()
                || !normalization.is_finite()
                || !normalization_derivative.is_finite()
                || !coefficients
                    .iter()
                    .chain(&coefficient_derivatives)
                    .all(|value| value.is_finite())
            {
                return Err(Error::Numerical(format!(
                    "native-f32 g-xTB q-vSZP shell {shell_index} produced a non-finite result"
                )));
            }
            Ok(GxtbQvszpPreparedShellF32 {
                angular: shell.angular,
                atom: shell.atom,
                effective_charge,
                self_overlap,
                normalization,
                normalization_derivative,
                exponents: shell
                    .primitives
                    .iter()
                    .map(|primitive| primitive.exponent)
                    .collect(),
                coefficients,
                coefficient_derivatives,
            })
        })
        .collect()
}
