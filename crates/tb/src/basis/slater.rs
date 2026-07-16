//! Slater to Gaussian conversion
//!
//! Reference: tblite/src/tblite/basis/slater.f90

use mctc::env::{Error, Real, Result};

use super::slater_data::*;

/// Convert Slater-type orbital to contracted Gaussian
pub fn slater_to_gaussian(
    zeta: Real,
    n: usize,
    l: usize,
    nprim: usize,
    normalize: bool,
) -> Result<(Vec<Real>, Vec<Real>)> {
    if n == 0 || l > 4 {
        return Err(Error::InvalidInput(format!(
            "invalid principal- or azimuthal quantum number pair (n = {n}, l = {l})"
        )));
    }

    // Mimic tblite's loose parameter validation.
    if (n > 5 || n <= l) && !(n == 6 && nprim == 6) {
        return Err(Error::InvalidInput(format!(
            "invalid Slater basis expansion for principal quantum number {n} and angular momentum {l} with {nprim} primitives"
        )));
    }

    if zeta <= 0.0 {
        return Err(Error::InvalidInput(
            "Slater exponent must be positive for Gaussian expansion".to_string(),
        ));
    }

    if !(1..=6).contains(&nprim) {
        return Err(Error::InvalidInput(format!(
            "unsupported number of primitives: {nprim}; must be in 1..=6"
        )));
    }

    let mut ityp = match l {
        0 => n,
        1 => 4 + n,
        2 => 7 + n,
        3 => 9 + n,
        4 => 10 + n,
        _ => {
            return Err(Error::InvalidInput(format!(
                "unsupported angular momentum l = {l}; only l<=4 supported"
            )))
        }
    };

    if !(1..=15).contains(&ityp) {
        return Err(Error::InvalidInput(format!(
            "unsupported STO-NG index {ityp}"
        )));
    }
    ityp -= 1; // convert to 0-based index

    let zeta2 = zeta * zeta;
    let (mut exponents, mut coefficients) = match nprim {
        1 => (vec![P_ALPHA1[ityp] * zeta2], vec![1.0]),
        2 => (
            P_ALPHA2.map(|row| row[ityp] * zeta2).to_vec(),
            P_COEFF2.map(|row| row[ityp]).to_vec(),
        ),
        3 => (
            P_ALPHA3.map(|row| row[ityp] * zeta2).to_vec(),
            P_COEFF3.map(|row| row[ityp]).to_vec(),
        ),
        4 => (
            P_ALPHA4.map(|row| row[ityp] * zeta2).to_vec(),
            P_COEFF4.map(|row| row[ityp]).to_vec(),
        ),
        5 => (
            P_ALPHA5.map(|row| row[ityp] * zeta2).to_vec(),
            P_COEFF5.map(|row| row[ityp]).to_vec(),
        ),
        6 => {
            if n == 6 {
                match l {
                    0 => (
                        P_ALPHA6S.map(|value| value * zeta2).to_vec(),
                        P_COEFF6S.to_vec(),
                    ),
                    1 => (
                        P_ALPHA6P.map(|value| value * zeta2).to_vec(),
                        P_COEFF6P.to_vec(),
                    ),
                    _ => {
                        return Err(Error::InvalidInput(format!(
                            "n = 6 expansions with l = {l} are unsupported for nprim = 6"
                        )));
                    }
                }
            } else {
                (
                    P_ALPHA6.map(|row| row[ityp] * zeta2).to_vec(),
                    P_COEFF6.map(|row| row[ityp]).to_vec(),
                )
            }
        }
        _ => unreachable!(),
    };

    if normalize {
        let prefactor = 2.0_f64 / std::f64::consts::PI;
        let _norm = DF_FACTORIAL[l + 1];

        for alpha in exponents.iter_mut() {
            if *alpha <= 0.0 {
                return Err(Error::Numerical(
                    "negative or zero Gaussian exponent".to_string(),
                ));
            }
        }

        for (idx, coeff) in coefficients.iter_mut().enumerate() {
            let alpha = exponents[idx];
            let factor = (prefactor * alpha).powf(0.75) * (4.0 * alpha).powf(l as Real / 2.0)
                / DF_FACTORIAL[l].sqrt();
            *coeff *= factor;
        }
    }

    Ok((exponents, coefficients))
}
