use super::{portable_erf_f32, CompensatedSumF32};
use crate::error::{Error, Result};

/// Parameters of the error-function coordination number used by g-xTB.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbCoordinationParametersF32 {
    /// Positive magnitude used with the recovered negative erf argument.
    pub steepness: f32,
    pub cutoff: f32,
    pub distance_floor: f32,
}

/// Atom-local inputs of the g-xTB charge-dependent repulsion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbRepulsionAtomF32 {
    pub zeff0: f32,
    pub charge_scale: f32,
    pub charge_quadratic: f32,
    pub charge: f32,
    pub alpha0: f32,
    pub coordination_scale: f32,
    pub coordination_number: f32,
}

/// Pair-local parameters of the maintained two-exponential g-xTB repulsion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbRepulsionPairParametersF32 {
    pub first_order: f32,
    pub inverse_scale: f32,
    pub second_order: f32,
    pub third_order: f32,
    pub fourth_order: f32,
    pub distance_offset: f32,
    pub primary_exponent: f32,
    pub secondary_exponent: f32,
    pub secondary_alpha_scale: f32,
    pub secondary_weight: f32,
}

/// One pair contribution and its explicit charge/radial sensitivities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbRepulsionPairOutputF32 {
    pub energy: f32,
    pub charge_derivative_a: f32,
    pub charge_derivative_b: f32,
    /// `dE/dR` with coordination numbers held fixed.
    pub radial_derivative_fixed_cn: f32,
    pub kernel: f32,
    pub kernel_alpha_derivative: f32,
    pub reduced_alpha: f32,
    pub distance: f32,
}

/// Complete finite pair-list repulsion evaluation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbRepulsionEvaluationF32 {
    pub energy: f32,
    pub pair_outputs: Vec<GxtbRepulsionPairOutputF32>,
    pub atom_energy_partials: Vec<f32>,
    pub charge_potential: Vec<f32>,
}

/// One atom's charge, dipole, quadrupole, and dipole-response scale for AES.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAesAtomF32 {
    pub charge: f32,
    pub dipole: [f32; 3],
    /// Cartesian order `[xx, xy, yy, xz, yz, zz]`.
    pub quadrupole: [f32; 6],
    pub dipole_response: f32,
}

/// Damping amplitudes and slopes for the inverse powers 3, 5, 7, and 9.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAesDampingF32 {
    pub amplitudes: [f32; 4],
    pub slopes: [f32; 4],
}

/// Production weights of the five g-xTB AES rank owners.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAesWeightsF32 {
    pub charge_dipole: f32,
    pub dipole_dipole: f32,
    pub charge_quadrupole: f32,
    pub dipole_quadrupole: f32,
    pub quadrupole_quadrupole: f32,
}

/// Raw and production-weighted AES energy for one finite atom pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAesPairTermsF32 {
    pub charge_dipole: f32,
    pub dipole_dipole: f32,
    pub charge_quadrupole: f32,
    pub dipole_quadrupole: f32,
    pub quadrupole_quadrupole: f32,
    pub total: f32,
    pub distance: f32,
}

/// Complete finite pair-list AES evaluation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbAesEvaluationF32 {
    pub energy: f32,
    pub pair_terms: Vec<GxtbAesPairTermsF32>,
}

fn finite(values: impl IntoIterator<Item = f32>) -> bool {
    values.into_iter().all(f32::is_finite)
}

fn validate_positions(positions: &[[f32; 3]], label: &str) -> Result<()> {
    if positions.is_empty() || !positions.iter().flatten().copied().all(f32::is_finite) {
        return Err(Error::InvalidInput(format!(
            "native-f32 {label} requires nonempty finite positions"
        )));
    }
    Ok(())
}

/// Evaluate the g-xTB error-function coordination number for every atom.
pub(crate) fn gxtb_coordination_numbers_f32(
    positions: &[[f32; 3]],
    covalent_radii: &[f32],
    parameters: GxtbCoordinationParametersF32,
) -> Result<Vec<f32>> {
    validate_positions(positions, "g-xTB coordination")?;
    if covalent_radii.len() != positions.len()
        || !covalent_radii.iter().copied().all(f32::is_finite)
        || covalent_radii.iter().any(|&radius| radius <= 0.0)
        || !parameters.steepness.is_finite()
        || parameters.steepness <= 0.0
        || !parameters.cutoff.is_finite()
        || parameters.cutoff <= 0.0
        || !parameters.distance_floor.is_finite()
        || parameters.distance_floor <= 0.0
        || parameters.cutoff < parameters.distance_floor
    {
        return Err(Error::InvalidInput(
            "native-f32 g-xTB coordination parameters or radii are invalid".to_string(),
        ));
    }
    let mut output = vec![0.0; positions.len()];
    for atom in 0..positions.len() {
        let mut value = 0.0_f32;
        for other in 0..positions.len() {
            if atom == other {
                continue;
            }
            let displacement = [
                positions[other][0] - positions[atom][0],
                positions[other][1] - positions[atom][1],
                positions[other][2] - positions[atom][2],
            ];
            let distance_squared = displacement.iter().map(|value| value * value).sum::<f32>();
            let distance = distance_squared
                .max(parameters.distance_floor * parameters.distance_floor)
                .sqrt();
            if distance > parameters.cutoff {
                continue;
            }
            let reference = covalent_radii[atom] + covalent_radii[other];
            let argument = -parameters.steepness * (distance - reference) / reference;
            value += 0.5 * (1.0 + portable_erf_f32(argument));
        }
        output[atom] = value;
    }
    Ok(output)
}

#[inline]
fn repulsion_alpha(atom: GxtbRepulsionAtomF32) -> f32 {
    atom.alpha0
        * (1.0 + atom.coordination_scale * ((atom.coordination_number + 1.0e-12).sqrt() - 1.0e-6))
}

#[inline]
fn scaled_effective_charge(atom: GxtbRepulsionAtomF32) -> f32 {
    atom.zeff0
        * (1.0 - atom.charge_scale * atom.charge
            + atom.charge_quadratic * atom.charge * atom.charge)
}

#[inline]
fn scaled_effective_charge_derivative(atom: GxtbRepulsionAtomF32) -> f32 {
    atom.zeff0 * (-atom.charge_scale + 2.0 * atom.charge_quadratic * atom.charge)
}

fn validate_repulsion_atom(atom: GxtbRepulsionAtomF32, index: usize) -> Result<()> {
    if !finite([
        atom.zeff0,
        atom.charge_scale,
        atom.charge_quadratic,
        atom.charge,
        atom.alpha0,
        atom.coordination_scale,
        atom.coordination_number,
    ]) || atom.alpha0 <= 0.0
        || atom.coordination_number + 1.0e-12 < 0.0
    {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB repulsion atom {index} is invalid"
        )));
    }
    let alpha = repulsion_alpha(atom);
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB repulsion atom {index} yields invalid alpha {alpha}"
        )));
    }
    Ok(())
}

fn validate_repulsion_pair(
    parameters: GxtbRepulsionPairParametersF32,
    distance: f32,
    pair_index: usize,
) -> Result<()> {
    if !finite([
        parameters.first_order,
        parameters.inverse_scale,
        parameters.second_order,
        parameters.third_order,
        parameters.fourth_order,
        parameters.distance_offset,
        parameters.primary_exponent,
        parameters.secondary_exponent,
        parameters.secondary_alpha_scale,
        parameters.secondary_weight,
    ]) || parameters.primary_exponent <= 0.0
        || parameters.secondary_exponent <= 0.0
        || parameters.secondary_alpha_scale <= 0.0
        || distance + parameters.distance_offset <= 0.0
    {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB repulsion pair parameter {pair_index} is invalid"
        )));
    }
    Ok(())
}

fn repulsion_pair_output_f32(
    distance: f32,
    atom_a: GxtbRepulsionAtomF32,
    atom_b: GxtbRepulsionAtomF32,
    parameters: GxtbRepulsionPairParametersF32,
) -> Result<GxtbRepulsionPairOutputF32> {
    let alpha_a = repulsion_alpha(atom_a);
    let alpha_b = repulsion_alpha(atom_b);
    let denominator = alpha_a + alpha_b;
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(Error::Numerical(format!(
            "native-f32 g-xTB reduced-alpha denominator is {denominator}"
        )));
    }
    let reduced_alpha = alpha_a * alpha_b / denominator;
    let inverse_distance = distance.recip();
    let inverse_distance2 = inverse_distance * inverse_distance;
    let scale = parameters.inverse_scale;
    let scaled_inverse = scale * inverse_distance;
    let scaled_inverse2 = scaled_inverse * scaled_inverse;
    let scaled_inverse3 = scaled_inverse * scaled_inverse2;
    let scaled_inverse4 = scaled_inverse2 * scaled_inverse2;
    let shifted = distance + parameters.distance_offset;
    let inverse_kernel = 1.0
        + parameters.first_order * inverse_distance
        + parameters.second_order * scaled_inverse2
        + parameters.third_order * scaled_inverse3
        + parameters.fourth_order * scaled_inverse4;
    let inverse_scale2 = scale * scale;
    let d_inverse_dr = -parameters.first_order * inverse_distance2
        - 2.0 * parameters.second_order * inverse_scale2 * inverse_distance2 * inverse_distance
        - 3.0
            * parameters.third_order
            * inverse_scale2
            * scale
            * inverse_distance2
            * inverse_distance2
        - 4.0
            * parameters.fourth_order
            * inverse_scale2
            * inverse_scale2
            * inverse_distance2
            * inverse_distance2
            * inverse_distance;
    let primary_power = shifted.powf(parameters.primary_exponent);
    let secondary_power = shifted.powf(parameters.secondary_exponent);
    let primary = (-reduced_alpha * primary_power).exp();
    let secondary = (-reduced_alpha * parameters.secondary_alpha_scale * secondary_power).exp();
    let damping = primary + parameters.secondary_weight * secondary;
    let d_damping_dr = -reduced_alpha
        * parameters.primary_exponent
        * shifted.powf(parameters.primary_exponent - 1.0)
        * primary
        - parameters.secondary_weight
            * reduced_alpha
            * parameters.secondary_alpha_scale
            * parameters.secondary_exponent
            * shifted.powf(parameters.secondary_exponent - 1.0)
            * secondary;
    let d_damping_d_alpha = -primary_power * primary
        - parameters.secondary_weight
            * parameters.secondary_alpha_scale
            * secondary_power
            * secondary;
    let kernel = inverse_kernel * damping;
    let kernel_radial_derivative = d_inverse_dr * damping + inverse_kernel * d_damping_dr;
    let kernel_alpha_derivative = inverse_kernel * d_damping_d_alpha;
    let zeff_a = scaled_effective_charge(atom_a);
    let zeff_b = scaled_effective_charge(atom_b);
    let energy = zeff_a * zeff_b * kernel;
    let output = GxtbRepulsionPairOutputF32 {
        energy,
        charge_derivative_a: scaled_effective_charge_derivative(atom_a) * zeff_b * kernel,
        charge_derivative_b: scaled_effective_charge_derivative(atom_b) * zeff_a * kernel,
        radial_derivative_fixed_cn: zeff_a * zeff_b * kernel_radial_derivative,
        kernel,
        kernel_alpha_derivative,
        reduced_alpha,
        distance,
    };
    if !finite([
        output.energy,
        output.charge_derivative_a,
        output.charge_derivative_b,
        output.radial_derivative_fixed_cn,
        output.kernel,
        output.kernel_alpha_derivative,
        output.reduced_alpha,
        output.distance,
    ]) {
        return Err(Error::Numerical(
            "native-f32 g-xTB repulsion produced a non-finite pair result".to_string(),
        ));
    }
    Ok(output)
}

/// Evaluate the maintained finite pair-list g-xTB semi-classical repulsion.
pub(crate) fn gxtb_repulsion_f32(
    positions: &[[f32; 3]],
    pairs: &[[u32; 2]],
    atoms: &[GxtbRepulsionAtomF32],
    pair_parameters: &[GxtbRepulsionPairParametersF32],
    distance_floor: f32,
) -> Result<GxtbRepulsionEvaluationF32> {
    validate_positions(positions, "g-xTB repulsion")?;
    if atoms.len() != positions.len()
        || pairs.is_empty()
        || pair_parameters.len() != pairs.len()
        || !distance_floor.is_finite()
        || distance_floor <= 0.0
    {
        return Err(Error::InvalidInput(
            "native-f32 g-xTB repulsion input shapes or distance floor are invalid".to_string(),
        ));
    }
    for (index, &atom) in atoms.iter().enumerate() {
        validate_repulsion_atom(atom, index)?;
    }
    let mut pair_outputs = Vec::with_capacity(pairs.len());
    let mut atom_energy_partials = vec![0.0; atoms.len()];
    let mut charge_potential = vec![0.0; atoms.len()];
    let mut energy = CompensatedSumF32::default();
    for (pair_index, pair) in pairs.iter().copied().enumerate() {
        let atom_a = pair[0] as usize;
        let atom_b = pair[1] as usize;
        if atom_a >= atoms.len() || atom_b >= atoms.len() || atom_a == atom_b {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB repulsion pair {pair_index} is invalid: {pair:?}"
            )));
        }
        let displacement = [
            positions[atom_b][0] - positions[atom_a][0],
            positions[atom_b][1] - positions[atom_a][1],
            positions[atom_b][2] - positions[atom_a][2],
        ];
        let distance_squared = displacement.iter().map(|value| value * value).sum::<f32>();
        let distance = distance_squared.max(distance_floor * distance_floor).sqrt();
        validate_repulsion_pair(pair_parameters[pair_index], distance, pair_index)?;
        let output = repulsion_pair_output_f32(
            distance,
            atoms[atom_a],
            atoms[atom_b],
            pair_parameters[pair_index],
        )?;
        energy.add(output.energy);
        atom_energy_partials[atom_a] += 0.5 * output.energy;
        atom_energy_partials[atom_b] += 0.5 * output.energy;
        charge_potential[atom_a] += output.charge_derivative_a;
        charge_potential[atom_b] += output.charge_derivative_b;
        pair_outputs.push(output);
    }
    Ok(GxtbRepulsionEvaluationF32 {
        energy: energy.total(),
        pair_outputs,
        atom_energy_partials,
        charge_potential,
    })
}

#[inline]
fn dot3(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    lhs[0].mul_add(rhs[0], lhs[1].mul_add(rhs[1], lhs[2] * rhs[2]))
}

#[inline]
fn quadrupole_vector(quadrupole: [f32; 6], vector: [f32; 3]) -> [f32; 3] {
    [
        quadrupole[0] * vector[0] + quadrupole[1] * vector[1] + quadrupole[3] * vector[2],
        quadrupole[1] * vector[0] + quadrupole[2] * vector[1] + quadrupole[4] * vector[2],
        quadrupole[3] * vector[0] + quadrupole[4] * vector[1] + quadrupole[5] * vector[2],
    ]
}

#[inline]
fn quadrupole_trace_product(lhs: [f32; 6], rhs: [f32; 6]) -> f32 {
    lhs[0] * rhs[0]
        + lhs[2] * rhs[2]
        + lhs[5] * rhs[5]
        + 2.0 * (lhs[1] * rhs[1] + lhs[3] * rhs[3] + lhs[4] * rhs[4])
}

#[inline]
fn aes_damping(amplitude: f32, slope: f32, distance: f32, reference: f32) -> f32 {
    0.5 * amplitude * (1.0 - portable_erf_f32(-slope * (distance - reference)))
}

fn validate_aes_atom(atom: GxtbAesAtomF32, index: usize) -> Result<()> {
    if !finite(
        std::iter::once(atom.charge)
            .chain(atom.dipole)
            .chain(atom.quadrupole)
            .chain(std::iter::once(atom.dipole_response)),
    ) {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB AES atom {index} is non-finite"
        )));
    }
    Ok(())
}

/// Evaluate all five finite-system g-xTB AES pair ranks.
pub(crate) fn gxtb_aes_pair_energy_f32(
    positions: &[[f32; 3]],
    pairs: &[[u32; 2]],
    atoms: &[GxtbAesAtomF32],
    reference_distances: &[f32],
    damping: GxtbAesDampingF32,
    weights: GxtbAesWeightsF32,
) -> Result<GxtbAesEvaluationF32> {
    validate_positions(positions, "g-xTB AES")?;
    if atoms.len() != positions.len()
        || pairs.is_empty()
        || reference_distances.len() != pairs.len()
        || !reference_distances.iter().copied().all(f32::is_finite)
        || reference_distances.iter().any(|&value| value <= 0.0)
        || !damping.amplitudes.into_iter().all(f32::is_finite)
        || !damping.slopes.into_iter().all(f32::is_finite)
        || damping.slopes.into_iter().any(|value| value < 0.0)
        || !finite([
            weights.charge_dipole,
            weights.dipole_dipole,
            weights.charge_quadrupole,
            weights.dipole_quadrupole,
            weights.quadrupole_quadrupole,
        ])
    {
        return Err(Error::InvalidInput(
            "native-f32 g-xTB AES inputs or parameters are invalid".to_string(),
        ));
    }
    for (index, &atom) in atoms.iter().enumerate() {
        validate_aes_atom(atom, index)?;
    }

    let mut energy = CompensatedSumF32::default();
    let mut pair_terms = Vec::with_capacity(pairs.len());
    for (pair_index, pair) in pairs.iter().copied().enumerate() {
        let atom_a_index = pair[0] as usize;
        let atom_b_index = pair[1] as usize;
        if atom_a_index >= atoms.len()
            || atom_b_index >= atoms.len()
            || atom_a_index == atom_b_index
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB AES pair {pair_index} is invalid: {pair:?}"
            )));
        }
        let atom_a = atoms[atom_a_index];
        let atom_b = atoms[atom_b_index];
        let displacement = [
            positions[atom_b_index][0] - positions[atom_a_index][0],
            positions[atom_b_index][1] - positions[atom_a_index][1],
            positions[atom_b_index][2] - positions[atom_a_index][2],
        ];
        let r2 = dot3(displacement, displacement);
        if !r2.is_finite() || r2 <= f32::MIN_POSITIVE {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB AES pair {pair_index} has zero or invalid distance"
            )));
        }
        let distance = r2.sqrt();
        let r3 = distance * r2;
        let r5 = r3 * r2;
        let r7 = r5 * r2;
        let r9 = r7 * r2;
        let reference = reference_distances[pair_index];
        let f3 = aes_damping(
            damping.amplitudes[0],
            damping.slopes[0],
            distance,
            reference,
        );
        let f5 = aes_damping(
            damping.amplitudes[1],
            damping.slopes[1],
            distance,
            reference,
        );
        let f7 = aes_damping(
            damping.amplitudes[2],
            damping.slopes[2],
            distance,
            reference,
        );
        let f9 = aes_damping(
            damping.amplitudes[3],
            damping.slopes[3],
            distance,
            reference,
        );
        let r_mu_a = dot3(displacement, atom_a.dipole);
        let r_mu_b = dot3(displacement, atom_b.dipole);
        let theta_a_r = quadrupole_vector(atom_a.quadrupole, displacement);
        let theta_b_r = quadrupole_vector(atom_b.quadrupole, displacement);
        let theta_a_rr = dot3(displacement, theta_a_r);
        let theta_b_rr = dot3(displacement, theta_b_r);
        let theta_a_mu_b = dot3(theta_a_r, atom_b.dipole);
        let theta_b_mu_a = dot3(theta_b_r, atom_a.dipole);
        let theta_a_theta_b_rr = dot3(theta_a_r, theta_b_r);
        let theta_trace = quadrupole_trace_product(atom_a.quadrupole, atom_b.quadrupole);
        let r4 = r2 * r2;
        let charge_dipole = f3
            * (atom_a.dipole_response * atom_b.charge * r_mu_a
                - atom_b.dipole_response * atom_a.charge * r_mu_b)
            / r3;
        let dipole_dipole = f5
            * atom_a.dipole_response
            * atom_b.dipole_response
            * (r2 * dot3(atom_a.dipole, atom_b.dipole) - 3.0 * r_mu_a * r_mu_b)
            / r5;
        let charge_quadrupole = f5 * (atom_b.charge * theta_a_rr + atom_a.charge * theta_b_rr) / r5;
        let dq_a = 5.0 * theta_a_rr * r_mu_b - 2.0 * theta_a_mu_b * r2;
        let dq_b = 5.0 * r_mu_a * theta_b_rr - 2.0 * theta_b_mu_a * r2;
        let dipole_quadrupole =
            -f7 * (atom_b.dipole_response * dq_a - atom_a.dipole_response * dq_b) / r7;
        let quadrupole_quadrupole = f9
            * (35.0 * theta_a_rr * theta_b_rr - 20.0 * theta_a_theta_b_rr * r2
                + 3.0 * theta_trace * r4)
            / (3.0 * r9);
        let total = weights.charge_dipole * charge_dipole
            + weights.dipole_dipole * dipole_dipole
            + weights.charge_quadrupole * charge_quadrupole
            + weights.dipole_quadrupole * dipole_quadrupole
            + weights.quadrupole_quadrupole * quadrupole_quadrupole;
        let terms = GxtbAesPairTermsF32 {
            charge_dipole,
            dipole_dipole,
            charge_quadrupole,
            dipole_quadrupole,
            quadrupole_quadrupole,
            total,
            distance,
        };
        if !finite([
            terms.charge_dipole,
            terms.dipole_dipole,
            terms.charge_quadrupole,
            terms.dipole_quadrupole,
            terms.quadrupole_quadrupole,
            terms.total,
            terms.distance,
        ]) {
            return Err(Error::Numerical(format!(
                "native-f32 g-xTB AES pair {pair_index} produced a non-finite result"
            )));
        }
        energy.add(total);
        pair_terms.push(terms);
    }
    Ok(GxtbAesEvaluationF32 {
        energy: energy.total(),
        pair_terms,
    })
}
