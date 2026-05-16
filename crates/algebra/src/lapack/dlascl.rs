//! DLASCL: Multiply a matrix by a real scalar CTO/CFROM
//!
//! Translated from LAPACK's dlascl.f
//!
//! Multiplies the M by N matrix A by the real scalar CTO/CFROM.
//! This is done without over/underflow as long as the final
//! result CTO*A(I,J)/CFROM does not over/underflow.

use crate::{Real, Result};
use ndarray::Array2;

/// Matrix type for dlascl
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LasclType {
    /// Full matrix ('G')
    Full,
    /// Lower triangular ('L')
    Lower,
    /// Upper triangular ('U')
    Upper,
    /// Upper Hessenberg ('H')
    Hessenberg,
    /// Symmetric band, lower half stored ('B')
    SymBandLower,
    /// Symmetric band, upper half stored ('Q')
    SymBandUpper,
    /// General band ('Z')
    Band,
}

impl LasclType {
    fn from_char(c: char) -> Option<Self> {
        match c.to_ascii_uppercase() {
            'G' => Some(Self::Full),
            'L' => Some(Self::Lower),
            'U' => Some(Self::Upper),
            'H' => Some(Self::Hessenberg),
            'B' => Some(Self::SymBandLower),
            'Q' => Some(Self::SymBandUpper),
            'Z' => Some(Self::Band),
            _ => None,
        }
    }
}

/// Scale matrix A by CTO/CFROM without overflow
///
/// # Arguments
/// * `mtype` - Type of matrix storage
/// * `kl` - Lower bandwidth (for band matrices)
/// * `ku` - Upper bandwidth (for band matrices)
/// * `cfrom` - Scale from this value
/// * `cto` - Scale to this value
/// * `a` - Matrix to scale (in-place)
pub fn dlascl(
    mtype: LasclType,
    _kl: usize,
    _ku: usize,
    cfrom: Real,
    cto: Real,
    a: &mut Array2<Real>,
) -> Result<()> {
    if cfrom == 0.0 || !cfrom.is_finite() {
        return Err(crate::Error::InvalidInput(
            "dlascl: CFROM must be nonzero and finite".to_string(),
        ));
    }
    if !cto.is_finite() {
        return Err(crate::Error::InvalidInput(
            "dlascl: CTO must be finite".to_string(),
        ));
    }

    let (m, n) = a.dim();
    if m == 0 || n == 0 {
        return Ok(());
    }

    const ONE: Real = 1.0;
    let smlnum = Real::MIN_POSITIVE;
    let bignum = ONE / smlnum;

    let mut cfromc = cfrom;
    let mut ctoc = cto;

    loop {
        let cfrom1 = cfromc * smlnum;
        let (mul, done, cfromc_next, ctoc_next) = if cfrom1 == cfromc {
            // CFROMC is an inf
            (ctoc / cfromc, true, cfromc, ctoc)
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                // CTOC is either 0 or an inf
                (ctoc, true, ONE, ctoc)
            } else if cfrom1.abs() > ctoc.abs() && ctoc != 0.0 {
                (smlnum, false, cfrom1, ctoc)
            } else if cto1.abs() > cfromc.abs() {
                (bignum, false, cfromc, cto1)
            } else {
                let mul = ctoc / cfromc;
                if mul == ONE {
                    return Ok(());
                }
                (mul, true, cfromc, ctoc)
            }
        };

        // Apply scaling
        match mtype {
            LasclType::Full => {
                for j in 0..n {
                    for i in 0..m {
                        a[[i, j]] *= mul;
                    }
                }
            }
            LasclType::Lower => {
                for j in 0..n {
                    for i in j..m {
                        a[[i, j]] *= mul;
                    }
                }
            }
            LasclType::Upper => {
                for j in 0..n {
                    for i in 0..=j.min(m - 1) {
                        a[[i, j]] *= mul;
                    }
                }
            }
            LasclType::Hessenberg => {
                for j in 0..n {
                    for i in 0..=(j + 1).min(m - 1) {
                        a[[i, j]] *= mul;
                    }
                }
            }
            LasclType::SymBandLower | LasclType::SymBandUpper | LasclType::Band => {
                // Band storage not implemented - fall back to full
                for j in 0..n {
                    for i in 0..m {
                        a[[i, j]] *= mul;
                    }
                }
            }
        }

        if done {
            break;
        }

        cfromc = cfromc_next;
        ctoc = ctoc_next;
    }

    Ok(())
}

/// Scale full matrix by CTO/CFROM
pub fn dlascl_full(cfrom: Real, cto: Real, a: &mut Array2<Real>) -> Result<()> {
    dlascl(LasclType::Full, 0, 0, cfrom, cto, a)
}

/// Scale upper triangular matrix by CTO/CFROM
pub fn dlascl_upper(cfrom: Real, cto: Real, a: &mut Array2<Real>) -> Result<()> {
    dlascl(LasclType::Upper, 0, 0, cfrom, cto, a)
}

/// Scale lower triangular matrix by CTO/CFROM
pub fn dlascl_lower(cfrom: Real, cto: Real, a: &mut Array2<Real>) -> Result<()> {
    dlascl(LasclType::Lower, 0, 0, cfrom, cto, a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dlascl_full() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0]];
        dlascl_full(2.0, 4.0, &mut a).unwrap();
        // Scale by 4/2 = 2
        assert!((a[[0, 0]] - 2.0).abs() < 1e-14);
        assert!((a[[0, 1]] - 4.0).abs() < 1e-14);
        assert!((a[[1, 0]] - 6.0).abs() < 1e-14);
        assert!((a[[1, 1]] - 8.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlascl_upper() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0]];
        dlascl_upper(1.0, 2.0, &mut a).unwrap();
        assert!((a[[0, 0]] - 2.0).abs() < 1e-14);
        assert!((a[[0, 1]] - 4.0).abs() < 1e-14);
        assert!((a[[1, 0]] - 3.0).abs() < 1e-14); // Unchanged
        assert!((a[[1, 1]] - 8.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlascl_lower() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0]];
        dlascl_lower(1.0, 2.0, &mut a).unwrap();
        assert!((a[[0, 0]] - 2.0).abs() < 1e-14);
        assert!((a[[0, 1]] - 2.0).abs() < 1e-14); // Unchanged
        assert!((a[[1, 0]] - 6.0).abs() < 1e-14);
        assert!((a[[1, 1]] - 8.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlascl_zero_from() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0]];
        assert!(dlascl_full(0.0, 2.0, &mut a).is_err());
    }

    #[test]
    fn test_dlascl_identity() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0]];
        dlascl_full(2.0, 2.0, &mut a).unwrap();
        // Scale by 1 - no change
        assert!((a[[0, 0]] - 1.0).abs() < 1e-14);
        assert!((a[[0, 1]] - 2.0).abs() < 1e-14);
        assert!((a[[1, 0]] - 3.0).abs() < 1e-14);
        assert!((a[[1, 1]] - 4.0).abs() < 1e-14);
    }
}
