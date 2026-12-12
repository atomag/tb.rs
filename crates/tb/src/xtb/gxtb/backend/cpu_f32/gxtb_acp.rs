use crate::error::{Error, Result};
use algebra::float_float::FloatFloat;

#[inline]
pub(crate) fn gxtb_acp_primitive_normalization_f32(angular: u32, exponent: f32) -> Result<f32> {
    if angular > 3 || !exponent.is_finite() || exponent <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB ACP primitive received angular={angular}, exponent={exponent}"
        )));
    }
    let norm =
        super::gxtb_qvszp::primitive_normalization(angular as usize, FloatFloat::from_f32(exponent))
            .to_f32();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(Error::Numerical("invalid native-f32 ACP primitive norm".into()));
    }
    Ok(norm)
}

/// One auxiliary-function ACP level following g-xTB SI Eq. 80.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAcpWeightInputF32 {
    pub base_coefficient: f32,
    pub coordination_number: f32,
    pub average_coordination_number: f32,
    pub coefficient_cn_scale: f32,
}

/// CN-scaled signed ACP level and its explicit derivative.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAcpWeightOutputF32 {
    pub weight: f32,
    pub cn_derivative: f32,
}

#[cfg(test)]
pub(crate) fn validate_gxtb_acp_weight_inputs_f32(inputs: &[GxtbAcpWeightInputF32]) -> Result<()> {
    for (index, input) in inputs.iter().enumerate() {
        if !input.base_coefficient.is_finite()
            || !input.coordination_number.is_finite()
            || input.coordination_number < 0.0
            || !input.average_coordination_number.is_finite()
            || input.average_coordination_number <= 0.0
            || !input.coefficient_cn_scale.is_finite()
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB ACP weight input {index} is invalid"
            )));
        }
    }
    Ok(())
}

/// Evaluate the signed CN-scaled ACP levels from g-xTB SI Eq. 80.
#[cfg(test)]
pub(crate) fn gxtb_acp_weights_f32(
    inputs: &[GxtbAcpWeightInputF32],
) -> Result<Vec<GxtbAcpWeightOutputF32>> {
    validate_gxtb_acp_weight_inputs_f32(inputs)?;
    inputs
        .iter()
        .enumerate()
        .map(|(index, input)| {
            let inverse_average = input.average_coordination_number.recip();
            let cn_derivative =
                input.base_coefficient * input.coefficient_cn_scale * inverse_average;
            let weight = cn_derivative.mul_add(input.coordination_number, input.base_coefficient);
            if !weight.is_finite() || !cn_derivative.is_finite() {
                return Err(Error::Numerical(format!(
                    "native-f32 g-xTB ACP weight {index} is non-finite"
                )));
            }
            Ok(GxtbAcpWeightOutputF32 {
                weight,
                cn_derivative,
            })
        })
        .collect()
}

/// Dense prepared finite ACP product.
///
/// `overlap` is row-major `[nao, naux]`, while `weights` contains one signed
/// CN-scaled level per auxiliary function.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbAcpContractionF32 {
    pub nao: u32,
    pub naux: u32,
    pub overlap: Vec<f32>,
    pub weights: Vec<f32>,
}

#[cfg(test)]
pub(crate) fn validate_gxtb_acp_contraction_f32(input: &GxtbAcpContractionF32) -> Result<usize> {
    if input.nao == 0 || input.naux == 0 {
        return Err(Error::InvalidInput(
            "native-f32 g-xTB ACP contraction requires positive AO and auxiliary dimensions"
                .to_string(),
        ));
    }
    let nao = input.nao as usize;
    let naux = input.naux as usize;
    let expected_overlap = nao.checked_mul(naux).ok_or_else(|| {
        Error::InvalidInput("native-f32 g-xTB ACP overlap extent overflows usize".to_string())
    })?;
    if input.overlap.len() != expected_overlap {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB ACP overlap needs {expected_overlap} values for ({nao},{naux}), got {}",
            input.overlap.len()
        )));
    }
    if input.weights.len() != naux {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB ACP contraction needs {naux} weights, got {}",
            input.weights.len()
        )));
    }
    if !input.overlap.iter().all(|value| value.is_finite())
        || !input.weights.iter().all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "native-f32 g-xTB ACP contraction inputs must be finite".to_string(),
        ));
    }
    nao.checked_mul(nao).ok_or_else(|| {
        Error::InvalidInput("native-f32 g-xTB ACP Hamiltonian extent overflows usize".to_string())
    })
}

/// Build `H_ACP = S_ACP diag(c_ACP) S_ACP^T` in native f32.
///
/// The signed diagonal form is the maintained released finite boundary for
/// g-xTB SI Sec. 1.8 Eq. 78c.
#[cfg(test)]
pub(crate) fn gxtb_acp_hamiltonian_f32(input: &GxtbAcpContractionF32) -> Result<Vec<f32>> {
    let output_len = validate_gxtb_acp_contraction_f32(input)?;
    let nao = input.nao as usize;
    let naux = input.naux as usize;
    let mut output = vec![0.0_f32; output_len];
    for row in 0..nao {
        for col in 0..nao {
            let mut partial = [0.0_f32; 8];
            let mut aux = 0usize;
            while aux + 7 < naux {
                for lane in 0..8 {
                    let index = aux + lane;
                    partial[lane] = (input.overlap[row * naux + index] * input.weights[index])
                        .mul_add(input.overlap[col * naux + index], partial[lane]);
                }
                aux += 8;
            }
            let sum0 = (partial[0] + partial[1]) + (partial[2] + partial[3]);
            let sum1 = (partial[4] + partial[5]) + (partial[6] + partial[7]);
            let mut sum = sum0 + sum1;
            while aux < naux {
                let weighted = input.overlap[row * naux + aux] * input.weights[aux];
                sum = weighted.mul_add(input.overlap[col * naux + aux], sum);
                aux += 1;
            }
            output[row * nao + col] = sum;
        }
    }
    if !output.iter().all(|value| value.is_finite()) {
        return Err(Error::Numerical(
            "native-f32 g-xTB ACP Hamiltonian contains a non-finite value".to_string(),
        ));
    }
    Ok(output)
}
