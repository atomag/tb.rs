//! Coulomb operator selection shared by Gaussian integrals and periodic meshes.

use std::fmt;

/// Which Coulomb operator a build applies: the full `1/r` or its range-separated halves.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CoulombKernel {
    #[default]
    Full,
    LongRange {
        omega: f64,
    },
    ShortRange {
        omega: f64,
    },
}

/// The range-separation parameter is not usable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InvalidOmega;

impl fmt::Display for InvalidOmega {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("range separation needs a finite positive omega")
    }
}

impl std::error::Error for InvalidOmega {}

impl CoulombKernel {
    pub fn validate(self) -> Result<(), InvalidOmega> {
        match self {
            Self::Full => Ok(()),
            Self::LongRange { omega } | Self::ShortRange { omega } => {
                if !omega.is_finite() || omega <= 0.0 || !(0.25 / omega / omega).is_finite() {
                    Err(InvalidOmega)
                } else {
                    Ok(())
                }
            }
        }
    }
}
