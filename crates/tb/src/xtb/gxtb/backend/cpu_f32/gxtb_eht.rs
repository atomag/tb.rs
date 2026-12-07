use crate::error::{Error, Result};

/// Shell-local inputs for the maintained g-xTB EHT/H0 scalar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbEhtShellF32 {
    /// Unshifted shell level `h_lA`.
    pub base_level: f32,
    /// Internal-CN coefficient `k_lA^(H0,CN)` in `h_lA - k_lA * CN_A`.
    pub cn_coefficient: f32,
    pub coordination_number: f32,
    /// Element radius used by the recovered three-slot shell polynomial.
    pub radius: f32,
    /// Square-root, linear, and quadratic-distance slots, respectively.
    pub shell_polynomial: [f32; 3],
}

/// One offsite shell pair whose scalar multiplies the diatomic-frame scaled overlap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbEhtPairF32 {
    pub shell_a: u32,
    pub shell_b: u32,
    pub distance: f32,
    pub hscale: f32,
}

/// EHT shell-pair scalar and its explicit radial/internal-CN sensitivities.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbEhtPairOutputF32 {
    /// `H_AB / S_AB^sc` for this shell pair.
    pub hamiltonian_factor: f32,
    /// `d(H_AB / S_AB^sc)/dR` with shell levels and scaled overlap fixed.
    pub radial_derivative: f32,
    pub cn_derivative_a: f32,
    pub cn_derivative_b: f32,
    pub shell_polynomial_product: f32,
    pub shell_polynomial_radial_derivative: f32,
    pub shell_polynomial_a: f32,
    pub shell_polynomial_b: f32,
    pub distance: f32,
}

pub(crate) fn validate_gxtb_eht_shell_pair_inputs_f32(
    shells: &[GxtbEhtShellF32],
    pairs: &[GxtbEhtPairF32],
) -> Result<()> {
    if shells.is_empty() || pairs.is_empty() {
        return Err(Error::InvalidInput(
            "native-f32 g-xTB EHT requires nonempty shell and pair arrays".to_string(),
        ));
    }
    for (index, shell) in shells.iter().enumerate() {
        if !shell.base_level.is_finite()
            || !shell.cn_coefficient.is_finite()
            || !shell.coordination_number.is_finite()
            || shell.coordination_number < 0.0
            || !shell.radius.is_finite()
            || shell.radius <= 0.0
            || !shell.shell_polynomial.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB EHT shell {index} is invalid"
            )));
        }
    }
    for (index, pair) in pairs.iter().enumerate() {
        if pair.shell_a as usize >= shells.len()
            || pair.shell_b as usize >= shells.len()
            || !pair.distance.is_finite()
            || pair.distance <= 0.0
            || !pair.hscale.is_finite()
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB EHT pair {index} is invalid: {pair:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
#[inline]
fn shell_polynomial_f32(shell: GxtbEhtShellF32, distance: f32, radius_sum: f32) -> (f32, f32) {
    let scaled_distance = (distance / radius_sum).max(0.0);
    let sqrt_argument = scaled_distance.sqrt();
    let linear_argument = scaled_distance;
    let quadratic_argument = distance * scaled_distance;
    let d_sqrt_argument_dr = if sqrt_argument.abs() > 1.0e-16 {
        0.5 / (radius_sum * sqrt_argument)
    } else {
        0.0
    };
    let d_linear_argument_dr = radius_sum.recip();
    let d_quadratic_argument_dr = 2.0 * distance / radius_sum;
    let value = 1.0
        + shell.shell_polynomial[0] * sqrt_argument
        + shell.shell_polynomial[1] * linear_argument
        + shell.shell_polynomial[2] * quadratic_argument;
    let derivative = shell.shell_polynomial[0] * d_sqrt_argument_dr
        + shell.shell_polynomial[1] * d_linear_argument_dr
        + shell.shell_polynomial[2] * d_quadratic_argument_dr;
    (value, derivative)
}

/// Evaluate the maintained offsite g-xTB EHT shell-pair factors.
///
/// The returned Hamiltonian factor multiplies the separately evaluated
/// diatomic-frame scaled overlap. This is the exact scalar owner used by the
/// production H0 traversal, including the recovered square-root, linear, and
/// quadratic shell-polynomial slots and the half-weighted CN derivatives.
#[cfg(test)]
pub(crate) fn gxtb_eht_shell_pair_factors_f32(
    shells: &[GxtbEhtShellF32],
    pairs: &[GxtbEhtPairF32],
) -> Result<Vec<GxtbEhtPairOutputF32>> {
    validate_gxtb_eht_shell_pair_inputs_f32(shells, pairs)?;
    let mut output = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let shell_a = shells[pair.shell_a as usize];
        let shell_b = shells[pair.shell_b as usize];
        let radius_sum = (shell_a.radius + shell_b.radius).max(1.0e-12);
        let (polynomial_a, d_polynomial_a_dr) =
            shell_polynomial_f32(shell_a, pair.distance, radius_sum);
        let (polynomial_b, d_polynomial_b_dr) =
            shell_polynomial_f32(shell_b, pair.distance, radius_sum);
        let polynomial_product = polynomial_a * polynomial_b;
        let d_polynomial_product_dr =
            d_polynomial_a_dr * polynomial_b + polynomial_a * d_polynomial_b_dr;
        let level_a = shell_a.base_level - shell_a.cn_coefficient * shell_a.coordination_number;
        let level_b = shell_b.base_level - shell_b.cn_coefficient * shell_b.coordination_number;
        let average_level = 0.5 * (level_a + level_b);
        let scaled_polynomial = pair.hscale * polynomial_product;
        let result = GxtbEhtPairOutputF32 {
            hamiltonian_factor: average_level * scaled_polynomial,
            radial_derivative: average_level * pair.hscale * d_polynomial_product_dr,
            cn_derivative_a: -0.5 * shell_a.cn_coefficient * scaled_polynomial,
            cn_derivative_b: -0.5 * shell_b.cn_coefficient * scaled_polynomial,
            shell_polynomial_product: polynomial_product,
            shell_polynomial_radial_derivative: d_polynomial_product_dr,
            shell_polynomial_a: polynomial_a,
            shell_polynomial_b: polynomial_b,
            distance: pair.distance,
        };
        if ![
            result.hamiltonian_factor,
            result.radial_derivative,
            result.cn_derivative_a,
            result.cn_derivative_b,
            result.shell_polynomial_product,
            result.shell_polynomial_radial_derivative,
            result.shell_polynomial_a,
            result.shell_polynomial_b,
            result.distance,
        ]
        .into_iter()
        .all(f32::is_finite)
        {
            return Err(Error::Numerical(
                "native-f32 g-xTB EHT produced a non-finite shell-pair result".to_string(),
            ));
        }
        output.push(result);
    }
    Ok(output)
}
