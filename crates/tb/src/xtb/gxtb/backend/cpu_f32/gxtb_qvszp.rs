#[cfg(test)]
use crate::basis::r#type::Cgto;
#[cfg(test)]
use crate::error::{Error, Result};
#[cfg(test)]
use crate::xtb::{
    gxtb_xtb_param_data as table, qvszp::shared_gxtb_basis_table, qvszp_param_data as descriptor,
};
use algebra::float_float::{scale_ff, sqrt_ff, FloatFloat};
#[cfg(test)]
use std::sync::OnceLock;

#[cfg(test)]
const QVSZP_CN_SQRT_EPS_F32: f32 = 1.0e-12;
#[cfg(test)]
const QVSZP_CN_SQRT_SHIFT_F32: f32 = 1.0e-6;
// The overlap shaders use the same high and low words of pi^(3/2).
const SQRT_PI3: FloatFloat = FloatFloat::new(5.568_328, 9.308_414_7e-8);
const QVSZP_DFACT_F32: [f32; 4] = [1.0, 1.0, 3.0, 15.0];
#[cfg(test)]
pub(crate) const GXTB_QVSZP_MAX_ANGULAR_F32: u32 = 3;

/// Atom-local inputs of the source/binary g-xTB q-vSZP descriptor callback.
///
/// Parameter order is `(k0, k1, k2, k3)`. Callers select either the normal
/// descriptor parameters or the separately prepared H0-scaled parameters.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbQvszpAtomF32 {
    pub charge: f32,
    pub coordination_number: f32,
    pub eeqbc_charge: f32,
    pub parameters: [f32; 4],
}

/// One primitive-normalized q-vSZP table row in a synthetic fixture.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbQvszpPrimitiveF32 {
    pub exponent: f32,
    pub base_coefficient: f32,
    pub charge_coefficient: f32,
}

/// Raw columns are needed only by synthetic fixtures.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbQvszpShellInputF32 {
    pub angular: u32,
    pub atom: u32,
    pub primitives: Vec<GxtbQvszpPrimitiveF32>,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbQvszpShellF32 {
    pub offset: u32,
    pub count: u32,
    pub angular: u32,
    pub atom: u32,
    pub minimum: f32,
}

#[cfg(test)]
impl GxtbQvszpShellF32 {
    fn new(atom: usize, angular: u32, offset: usize, count: usize, minimum: f32) -> Result<Self> {
        let index = |value| u32::try_from(value)
            .map_err(|_| Error::InvalidInput("q-vSZP layout exceeds u32".into()));
        Ok(Self { offset: index(offset)?, count: index(count)?, angular, atom: index(atom)?, minimum })
    }

    pub(crate) fn layout(&self) -> [u32; 4] {
        [self.offset, self.count, self.angular, self.atom]
    }
}

/// Materialized normalized q-vSZP shell and its local `q_eff` response.
#[cfg(test)]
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

#[cfg(test)]
pub(crate) fn validate_gxtb_qvszp_shell_inputs_f32(
    atoms: &[GxtbQvszpAtomF32],
    shells: &[GxtbQvszpShellF32],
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
        if shell.atom as usize >= atoms.len() || shell.count == 0
            || shell.offset as usize != primitive_count || !shell.minimum.is_finite()
            || shell.minimum <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB q-vSZP shell {shell_index} has an invalid owner, primitive span or exponent"
            )));
        }
        primitive_count = primitive_count
            .checked_add(shell.count as usize)
            .ok_or_else(|| {
                Error::InvalidInput(
                    "native-f32 g-xTB q-vSZP primitive extent overflows usize".to_string(),
                )
            })?;
    }
    Ok(primitive_count)
}


#[cfg(test)]
pub(crate) fn fixture_shell_layout(
    shells: &[GxtbQvszpShellInputF32],
) -> Result<Vec<GxtbQvszpShellF32>> {
    let mut offset = 0;
    shells.iter().map(|shell| {
        let mut minimum = f32::INFINITY;
        for p in &shell.primitives {
            if !p.exponent.is_finite() || !p.base_coefficient.is_finite() || !p.charge_coefficient.is_finite() {
                return Err(Error::InvalidInput("invalid q-vSZP fixture primitive".into()));
            }
            minimum = minimum.min(p.exponent);
        }
        let layout = GxtbQvszpShellF32::new(
            shell.atom as usize, shell.angular, offset, shell.primitives.len(), minimum,
        )?;
        offset += shell.primitives.len();
        Ok(layout)
    }).collect()
}

fn radial_power(x: FloatFloat, angular: usize) -> FloatFloat {
    let mut value = x * sqrt_ff(x);
    for _ in 0..angular {
        value = value * x;
    }
    value
}

fn overlap_factor(angular: usize) -> FloatFloat {
    let factor = QVSZP_DFACT_F32[angular] / (1_u32 << angular) as f32;
    scale_ff(SQRT_PI3, factor)
}

/// The same onsite integral normalizes a single ACP or q-vSZP primitive.
pub(super) fn primitive_normalization(angular: usize, exponent: FloatFloat) -> FloatFloat {
    sqrt_ff(radial_power(scale_ff(exponent, 2.0), angular) / overlap_factor(angular))
}

// Each row contains the exponent and both primitive-normalized coefficient columns.
#[cfg(test)]
type Primitive = [FloatFloat; 3];

#[cfg(test)]
#[derive(Default)]
struct ShellMoments {
    s00: FloatFloat,
    s01: FloatFloat,
    s11: FloatFloat,
}

#[cfg(test)]
impl ShellMoments {
    fn add_diagonal(&mut self, base: FloatFloat, charge: FloatFloat) {
        self.s00 = self.s00 + base * base;
        self.s01 = self.s01 + base * charge;
        self.s11 = self.s11 + charge * charge;
    }

    fn add_cross_terms(&mut self, angular: usize, left: Primitive, previous: &[Primitive]) {
        let [a, b, c] = left;
        for &[x, y, z] in previous {
            let overlap = overlap_factor(angular) / radial_power(a + x, angular);
            let twice = scale_ff(overlap, 2.0);
            self.s00 = self.s00 + twice * b * y;
            self.s01 = self.s01 + overlap * (b * z + c * y);
            self.s11 = self.s11 + twice * c * z;
        }
    }

    // Signed contractions can cancel in both S and its derivative. Keep two
    // words through the derivative of N = S^(-1/2) and the final product rule.
    fn normalization(&self, q: FloatFloat) -> Result<(FloatFloat, FloatFloat)> {
        let half_derivative = self.s01 + q * self.s11;
        let overlap = self.s00 + q * (self.s01 + half_derivative);
        if overlap.hi <= 0.0 || !overlap.is_finite() || !half_derivative.is_finite() {
            return Err(Error::Numerical(format!(
                "invalid q-vSZP shell self-overlap {overlap:?} or charge derivative"
            )));
        }
        let norm = FloatFloat::ONE / sqrt_ff(overlap);
        Ok((norm, -(norm * half_derivative) * (norm * norm)))
    }
}

#[cfg(test)]
pub(super) struct QvszpShellTemplate {
    angular: u32,
    primitives: Vec<Primitive>,
    moments: ShellMoments,
    h0_scales: Option<(FloatFloat, FloatFloat)>,
}

#[cfg(test)]
struct ElementTemplates {
    shells: Vec<QvszpShellTemplate>,
    normal_parameters: [f32; 4],
    h0_parameters: [f32; 4],
}

#[cfg(test)]
fn element_templates(z: usize) -> Result<ElementTemplates> {
    let element = shared_gxtb_basis_table().element(z).ok_or_else(|| {
        Error::InvalidInput(format!("missing q-vSZP basis for Z={z}"))
    })?;
    let h0_count = table::NSHELL[z - 1];
    if h0_count > element.shells.len() || h0_count > table::H0_QVSZP_EXP_SCALE[z - 1].len() {
        return Err(Error::InvalidInput(format!("invalid H0 shell count for Z={z}")));
    }
    let mut templates = Vec::with_capacity(element.shells.len());
    for (index, shell) in element.shells.iter().enumerate() {
        let angular = shell.angular;
        if angular >= QVSZP_DFACT_F32.len() || shell.primitives.is_empty() {
            return Err(Error::InvalidInput(format!("invalid q-vSZP shell {index} for Z={z}")));
        }
        let mut moments = ShellMoments::default();
        let mut primitives = Vec::with_capacity(shell.primitives.len());
        for row in &shell.primitives {
            let exponent = FloatFloat::from_f64(row.exponent);
            let base = FloatFloat::from_f64(row.coefficient);
            let charge = FloatFloat::from_f64(row.charge_coefficient);
            if exponent.hi <= 0.0 || !exponent.is_finite() || !base.is_finite() || !charge.is_finite() {
                return Err(Error::InvalidInput(format!("invalid q-vSZP primitive for Z={z}")));
            }
            let norm = primitive_normalization(angular, exponent);
            let primitive = [exponent, norm * base, norm * charge];
            // The normalized primitive has unit diagonal in the overlap matrix.
            moments.add_diagonal(base, charge);
            moments.add_cross_terms(angular, primitive, &primitives);
            primitives.push(primitive);
        }
        // H0 scales every exponent in this shell by s. Its primitive norms
        // gain s^((l+3/2)/2), which cancels the overlap scale in all three moments.
        let h0_scales = if index < h0_count {
            let scale = FloatFloat::from_f64(table::H0_QVSZP_EXP_SCALE[z - 1][index]);
            if scale.hi <= 0.0 || !scale.is_finite() {
                return Err(Error::InvalidInput(format!("invalid H0 exponent scale for Z={z}")));
            }
            Some((scale, sqrt_ff(radial_power(scale, angular))))
        } else {
            None
        };
        templates.push(QvszpShellTemplate {
            angular: angular as u32,
            primitives,
            moments,
            h0_scales,
        });
    }
    let i = z - 1;
    let normal = [
        descriptor::QVSZP_K0[i],
        descriptor::QVSZP_K1[i],
        descriptor::QVSZP_K2[i],
        descriptor::QVSZP_K3[i],
    ].map(FloatFloat::from_f64);
    let h0 = [
        normal[0] * FloatFloat::from_f64(table::H0_QVSZP_K0_SCALE[i]),
        normal[1],
        normal[2] * FloatFloat::from_f64(table::H0_QVSZP_K2_SCALE[i]),
        normal[3] * FloatFloat::from_f64(table::H0_QVSZP_K3_SCALE[i]),
    ];
    Ok(ElementTemplates {
        shells: templates,
        normal_parameters: normal.map(FloatFloat::to_f32),
        h0_parameters: h0.map(FloatFloat::to_f32),
    })
}

/// Only immutable table data can outlive a geometry. Charges remain atom-local.
#[cfg(test)]
pub(super) fn qvszp_templates(
    z: usize,
    h0: bool,
) -> Result<([f32; 4], &'static [QvszpShellTemplate])> {
    type Entry = OnceLock<std::result::Result<ElementTemplates, String>>;
    static ELEMENTS: [Entry; table::MAX_ELEM] = [const { OnceLock::new() }; table::MAX_ELEM];
    let index = z.checked_sub(1)
        .filter(|&i| i < ELEMENTS.len() && i < descriptor::MAX_ELEM)
        .ok_or_else(|| Error::InvalidInput(format!("unsupported q-vSZP element Z={z}")))?;
    let element = ELEMENTS[index]
        .get_or_init(|| element_templates(z).map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|message| Error::InvalidInput(message.clone()))?;
    if h0 {
        Ok((element.h0_parameters, &element.shells[..table::NSHELL[index]]))
    } else {
        Ok((element.normal_parameters, &element.shells))
    }
}

#[cfg(test)]
fn normalized_record(
    [exponent, base, charge]: Primitive,
    q: FloatFloat,
    (norm, derivative): (FloatFloat, FloatFloat),
) -> Result<Primitive> {
    let value = base + q * charge;
    let coefficient = norm * value;
    let tangent = derivative * value + norm * charge;
    if !exponent.is_finite() || exponent.hi <= 0.0 || !coefficient.is_finite() || !tangent.is_finite() {
        return Err(Error::Numerical("invalid normalized q-vSZP primitive".into()));
    }
    Ok([exponent, coefficient, tangent])
}

/// The host basis and the derivative interface require separate, owned CGTOs.
/// Decode both from the same compensated values before rounding the GPU records.
#[cfg(test)]
pub(super) struct HostShells {
    pub basis: Vec<Cgto>,
    pub derivatives: Option<Vec<Cgto>>,
}

#[cfg(test)]
pub(super) fn push_normalized_qvszp_primitives(
    shell: &QvszpShellTemplate,
    atom: usize,
    h0: bool,
    q: FloatFloat,
    records: &mut Vec<[f32; 4]>,
    host: Option<&mut HostShells>,
) -> Result<GxtbQvszpShellF32> {
    let normalization = shell.moments.normalization(q)?;
    let offset = records.len();
    let count = shell.primitives.len();
    let mut minimum = f32::INFINITY;
    let mut exponents = Vec::new();
    let mut coefficients = Vec::new();
    let mut tangents = Vec::new();
    let derivatives = host.as_ref().is_some_and(|out| out.derivatives.is_some());
    if host.is_some() {
        exponents.reserve_exact(count);
        coefficients.reserve_exact(count);
        if derivatives {
            tangents.reserve_exact(count);
        }
    }
    let scales = if h0 {
        Some(shell.h0_scales.ok_or_else(|| {
            Error::InvalidInput("missing q-vSZP H0 shell scale".into())
        })?)
    } else {
        None
    };
    for &row in &shell.primitives {
        let primitive = match scales {
            Some((scale, factor)) => [row[0] * scale, row[1] * factor, row[2] * factor],
            None => row,
        };
        let [a, c, dc] = normalized_record(primitive, q, normalization)?;
        minimum = minimum.min(a.to_f32());
        records.push([a.to_f32(), c.to_f32(), dc.to_f32(), 0.0]);
        if host.is_some() {
            exponents.push(a.to_f64());
            coefficients.push(c.to_f64());
            if derivatives {
                tangents.push(dc.to_f64());
            }
        }
    }
    if let Some(out) = host {
        let angular = shell.angular as usize;
        if let Some(response) = &mut out.derivatives {
            response.push(Cgto {
                angular, nprim: count, exponents: exponents.clone(), coefficients: tangents, gamma: 0.0,
            });
        }
        out.basis.push(Cgto { angular, nprim: count, exponents, coefficients, gamma: 0.0 });
    }
    GxtbQvszpShellF32::new(atom, shell.angular, offset, count, minimum)
}

/// Synthetic fixtures already supply primitive-normalized columns.
#[cfg(test)]
pub(crate) fn gxtb_qvszp_normalized_primitives_f32(
    atoms: &[GxtbQvszpAtomF32],
    shells: &[GxtbQvszpShellInputF32],
) -> Result<Vec<[f32; 4]>> {
    validate_gxtb_qvszp_shell_inputs_f32(atoms, &fixture_shell_layout(shells)?)?;
    let mut records = Vec::new();
    for shell in shells {
        let atom = atoms[shell.atom as usize];
        let [k0, k1, k2, k3] = atom.parameters.map(FloatFloat::from_f32);
        let charge = FloatFloat::from_f32(atom.charge);
        let cn = FloatFloat::from_f32(atom.coordination_number);
        let effective_charge = k0 * (charge - k1 * charge * charge)
            + k2 * (sqrt_ff(cn + FloatFloat::from_f32(QVSZP_CN_SQRT_EPS_F32))
                - FloatFloat::from_f32(QVSZP_CN_SQRT_SHIFT_F32))
            + k3 * cn * FloatFloat::from_f32(atom.eeqbc_charge);
        let primitives = shell
            .primitives
            .iter()
            .map(|p| [p.exponent, p.base_coefficient, p.charge_coefficient].map(FloatFloat::from_f32))
            .collect::<Vec<_>>();
        let mut moments = ShellMoments::default();
        for (i, &[a, b, c]) in primitives.iter().enumerate() {
            let norm = primitive_normalization(shell.angular as usize, a);
            moments.add_diagonal(b / norm, c / norm);
            moments.add_cross_terms(shell.angular as usize, primitives[i], &primitives[..i]);
        }
        let normalization = moments.normalization(effective_charge)?;
        for row in primitives {
            let [a, c, dc] = normalized_record(row, effective_charge, normalization)?;
            records.push([a.to_f32(), c.to_f32(), dc.to_f32(), 0.0]);
        }
    }
    Ok(records)
}

#[cfg(test)]
#[inline]
pub(crate) fn gxtb_qvszp_effective_charge_source_f32(atom: GxtbQvszpAtomF32) -> f32 {
    let [k0, k1, k2, k3] = atom.parameters;
    k0 * (atom.charge - k1 * atom.charge * atom.charge)
        + k2 * ((atom.coordination_number + QVSZP_CN_SQRT_EPS_F32).sqrt() - QVSZP_CN_SQRT_SHIFT_F32)
        + k3 * atom.coordination_number * atom.eeqbc_charge
}

#[cfg(test)]
#[inline]
fn primitive_self_overlap_f32(angular: u32, exponent_i: f32, exponent_j: f32) -> f32 {
    let exponent_sum = exponent_i + exponent_j;
    let angular_f32 = angular as f32;
    QVSZP_DFACT_F32[angular as usize] * SQRT_PI3.hi
        / (2.0_f32.powi(angular as i32) * exponent_sum.powf(angular_f32 + 1.5))
}

/// Prepare source/binary q-vSZP contraction roots and normalized coefficients.
///
/// The descriptor columns already include tblite's primitive Gaussian
/// normalization. The recurrence therefore contracts them with the exact
/// unnormalized onsite spherical integral
/// `(2l-1)!! * pi^(3/2) / (2^l * (a_i+a_j)^(l+3/2))`. The callback applies
/// `N=S^-1/2` and carries `dN/dq_eff` beside the normalized coefficients.
#[cfg(test)]
pub(crate) fn gxtb_qvszp_prepare_shells_f32(
    atoms: &[GxtbQvszpAtomF32],
    shells: &[GxtbQvszpShellInputF32],
) -> Result<Vec<GxtbQvszpPreparedShellF32>> {
    validate_gxtb_qvszp_shell_inputs_f32(atoms, &fixture_shell_layout(shells)?)?;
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
