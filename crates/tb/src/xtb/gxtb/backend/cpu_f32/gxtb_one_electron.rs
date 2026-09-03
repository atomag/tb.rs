use crate::error::{Error, Result};

/// Prepared g-xTB one-electron component planes in row-major AO order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbOneElectronInputF32 {
    pub nao: u32,
    pub h_eht: Vec<f32>,
    pub h_h1_anisotropy: Vec<f32>,
    pub h_acp: Vec<f32>,
}

pub(crate) fn validate_gxtb_one_electron_input_f32(
    input: &GxtbOneElectronInputF32,
) -> Result<usize> {
    if input.nao == 0 {
        return Err(Error::InvalidInput(
            "native-f32 g-xTB one-electron recomposition needs a positive AO dimension".to_string(),
        ));
    }
    let nao = input.nao as usize;
    let expected = nao.checked_mul(nao).ok_or_else(|| {
        Error::InvalidInput(
            "native-f32 g-xTB one-electron matrix extent overflows usize".to_string(),
        )
    })?;
    for (label, values) in [
        ("H_EHT", &input.h_eht),
        ("H_H1", &input.h_h1_anisotropy),
        ("H_ACP", &input.h_acp),
    ] {
        if values.len() != expected {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB one-electron {label} needs {expected} values, got {}",
                values.len()
            )));
        }
        if !values.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB one-electron {label} contains a non-finite value"
            )));
        }
    }
    Ok(expected)
}

/// Recompose the prepared one-electron owner as `(H_EHT + H_H1) + H_ACP`.
pub(crate) fn gxtb_one_electron_hamiltonian_f32(
    input: &GxtbOneElectronInputF32,
) -> Result<Vec<f32>> {
    let len = validate_gxtb_one_electron_input_f32(input)?;
    let mut output = Vec::with_capacity(len);
    for index in 0..len {
        output.push((input.h_eht[index] + input.h_h1_anisotropy[index]) + input.h_acp[index]);
    }
    if !output.iter().all(|value| value.is_finite()) {
        return Err(Error::Numerical(
            "native-f32 g-xTB one-electron recomposition produced a non-finite value".to_string(),
        ));
    }
    Ok(output)
}
