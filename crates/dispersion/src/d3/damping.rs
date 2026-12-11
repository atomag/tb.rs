//! D3 damping-family parameter types.

use mctc::env::Real;

use crate::d3::{D3Parameters, Error, Result};

/// Damping scheme used by a D3 calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum D3DampingScheme {
    /// Original rational Becke-Johnson damping (`bj`).
    Bj,
    /// Original zero damping (`zero`).
    Zero,
    /// Modified rational Becke-Johnson parameters (`bjm`).
    ModifiedBj,
    /// Modified zero damping (`zerom`).
    ModifiedZero,
    /// Optimized-power damping (`op`).
    OptimizedPower,
    /// C6-scaled-only damping (`cso`), introduced in simple-dftd3 v1.3.
    Cso,
    /// Z damping (`z`), introduced in simple-dftd3 v1.4.
    Z,
}

impl D3DampingScheme {
    /// Stable short name used by simple-dftd3 parameter files.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bj => "bj",
            Self::Zero => "zero",
            Self::ModifiedBj => "bjm",
            Self::ModifiedZero => "zerom",
            Self::OptimizedPower => "op",
            Self::Cso => "cso",
            Self::Z => "z",
        }
    }
}

/// Parameters for original D3 zero damping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3ZeroParameters {
    /// C6 scaling factor.
    pub s6: Real,
    /// C8 scaling factor.
    pub s8: Real,
    /// Axilrod-Teller-Muto scaling factor.
    pub s9: Real,
    /// C6 zero-damping radius scale.
    pub rs6: Real,
    /// C8 zero-damping radius scale.
    pub rs8: Real,
    /// Base damping exponent; the C8 and ATM terms use `alp + 2`.
    pub alp: Real,
}

impl D3ZeroParameters {
    /// Construct zero-damping parameters with source-default ATM scaling and exponent.
    pub const fn new(s6: Real, s8: Real, rs6: Real, rs8: Real) -> Self {
        Self {
            s6,
            s8,
            s9: 1.0,
            rs6,
            rs8,
            alp: 14.0,
        }
    }
}

/// Parameters for modified D3 zero damping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3ModifiedZeroParameters {
    /// C6 scaling factor.
    pub s6: Real,
    /// C8 scaling factor.
    pub s8: Real,
    /// Axilrod-Teller-Muto scaling factor.
    pub s9: Real,
    /// C6 modified-zero radius scale.
    pub rs6: Real,
    /// C8 modified-zero radius scale.
    pub rs8: Real,
    /// Base damping exponent; the C8 and ATM terms use `alp + 2`.
    pub alp: Real,
    /// Modified-zero damping shift.
    pub bet: Real,
}

impl D3ModifiedZeroParameters {
    /// Construct modified-zero parameters with source-default ATM scaling and exponent.
    pub const fn new(s6: Real, s8: Real, rs6: Real, rs8: Real, bet: Real) -> Self {
        Self {
            s6,
            s8,
            s9: 1.0,
            rs6,
            rs8,
            alp: 14.0,
            bet,
        }
    }
}

/// Parameters for D3 optimized-power damping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3OptimizedPowerParameters {
    /// C6 scaling factor.
    pub s6: Real,
    /// C8 scaling factor.
    pub s8: Real,
    /// Axilrod-Teller-Muto scaling factor.
    pub s9: Real,
    /// First optimized-power damping-radius parameter.
    pub a1: Real,
    /// Second optimized-power damping-radius parameter, in bohr.
    pub a2: Real,
    /// Base ATM damping exponent; the ATM term uses `alp + 2`.
    pub alp: Real,
    /// Optimized damping power.
    pub bet: Real,
}

impl D3OptimizedPowerParameters {
    /// Construct optimized-power parameters with source-default ATM scaling and exponent.
    pub const fn new(s6: Real, s8: Real, a1: Real, a2: Real, bet: Real) -> Self {
        Self {
            s6,
            s8,
            s9: 1.0,
            a1,
            a2,
            alp: 14.0,
            bet,
        }
    }
}

/// Parameters for D3 C6-scaled-only damping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3CsoParameters {
    /// Long-range C6 scaling factor.
    pub s6: Real,
    /// Axilrod-Teller-Muto scaling factor.
    pub s9: Real,
    /// Short-range C6 scaling amplitude.
    pub a1: Real,
    /// Sigmoid radius multiplier.
    pub a2: Real,
    /// First C6 damping-radius parameter (`rs6` in the parameter database).
    pub a3: Real,
    /// Second C6 damping-radius parameter (`rs8` in the parameter database).
    pub a4: Real,
    /// Base ATM damping exponent; the ATM term uses `alp + 2`.
    pub alp: Real,
}

impl D3CsoParameters {
    /// Construct CSO parameters with source-default ATM scaling and exponent.
    pub const fn new(s6: Real, a1: Real, a2: Real, a3: Real, a4: Real) -> Self {
        Self {
            s6,
            s9: 1.0,
            a1,
            a2,
            a3,
            a4,
            alp: 14.0,
        }
    }
}

/// Parameters for D3 Z damping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3ZParameters {
    /// C6 scaling factor.
    pub s6: Real,
    /// C8 scaling factor.
    pub s8: Real,
    /// Axilrod-Teller-Muto scaling factor.
    pub s9: Real,
    /// Z damping radius parameter.
    pub a1: Real,
    /// Base ATM damping exponent; the ATM term uses `alp + 2`.
    pub alp: Real,
}

impl D3ZParameters {
    /// Construct Z damping parameters with source-default ATM exponent 14.
    pub const fn new(s6: Real, s8: Real, s9: Real, a1: Real) -> Self {
        Self {
            s6,
            s8,
            s9,
            a1,
            alp: 14.0,
        }
    }
}

/// Parameters for any D3 damping family executable by this crate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum D3DampingParameters {
    /// Original rational Becke-Johnson damping.
    Bj(D3Parameters),
    /// Original zero damping.
    Zero(D3ZeroParameters),
    /// Modified rational Becke-Johnson parameterization using the rational kernel.
    ModifiedBj(D3Parameters),
    /// Modified zero damping.
    ModifiedZero(D3ModifiedZeroParameters),
    /// Optimized-power damping.
    OptimizedPower(D3OptimizedPowerParameters),
    /// C6-scaled-only damping from simple-dftd3 v1.3+.
    Cso(D3CsoParameters),
    /// Z damping from simple-dftd3 v1.4+.
    Z(D3ZParameters),
}

impl D3DampingParameters {
    /// Load a named parameterization from the pinned simple-dftd3 database.
    pub fn from_method(method: &str, scheme: D3DampingScheme) -> Result<Self> {
        crate::d3::parameters::damping_parameters(method, scheme).ok_or_else(|| {
            Error::InvalidInput(format!(
                "no D3({}) damping parameters for method '{method}'",
                scheme.name()
            ))
        })
    }

    /// Return the damping scheme.
    pub const fn scheme(self) -> D3DampingScheme {
        match self {
            Self::Bj(_) => D3DampingScheme::Bj,
            Self::Zero(_) => D3DampingScheme::Zero,
            Self::ModifiedBj(_) => D3DampingScheme::ModifiedBj,
            Self::ModifiedZero(_) => D3DampingScheme::ModifiedZero,
            Self::OptimizedPower(_) => D3DampingScheme::OptimizedPower,
            Self::Cso(_) => D3DampingScheme::Cso,
            Self::Z(_) => D3DampingScheme::Z,
        }
    }

    /// Override the Axilrod-Teller-Muto three-body scaling factor.
    pub const fn with_s9(self, s9: Real) -> Self {
        match self {
            Self::Bj(mut p) => {
                p.s9 = s9;
                Self::Bj(p)
            }
            Self::Zero(mut p) => {
                p.s9 = s9;
                Self::Zero(p)
            }
            Self::ModifiedBj(mut p) => {
                p.s9 = s9;
                Self::ModifiedBj(p)
            }
            Self::ModifiedZero(mut p) => {
                p.s9 = s9;
                Self::ModifiedZero(p)
            }
            Self::OptimizedPower(mut p) => {
                p.s9 = s9;
                Self::OptimizedPower(p)
            }
            Self::Cso(mut p) => {
                p.s9 = s9;
                Self::Cso(p)
            }
            Self::Z(mut p) => {
                p.s9 = s9;
                Self::Z(p)
            }
        }
    }

    /// Override the base ATM damping exponent.
    pub const fn with_alp(self, alp: Real) -> Self {
        match self {
            Self::Bj(mut p) => {
                p.alp = alp;
                Self::Bj(p)
            }
            Self::Zero(mut p) => {
                p.alp = alp;
                Self::Zero(p)
            }
            Self::ModifiedBj(mut p) => {
                p.alp = alp;
                Self::ModifiedBj(p)
            }
            Self::ModifiedZero(mut p) => {
                p.alp = alp;
                Self::ModifiedZero(p)
            }
            Self::OptimizedPower(mut p) => {
                p.alp = alp;
                Self::OptimizedPower(p)
            }
            Self::Cso(mut p) => {
                p.alp = alp;
                Self::Cso(p)
            }
            Self::Z(mut p) => {
                p.alp = alp;
                Self::Z(p)
            }
        }
    }

    /// Whether periodic ATM Cartesian derivatives use the corrected v1.6 multiplicity.
    pub(crate) const fn atm_cartesian_multiplicity(self) -> bool {
        matches!(self, Self::Bj(_) | Self::Cso(_) | Self::Z(_))
    }

    /// Return the ATM scale.
    pub const fn s9(self) -> Real {
        match self {
            Self::Bj(p) | Self::ModifiedBj(p) => p.s9,
            Self::Zero(p) => p.s9,
            Self::ModifiedZero(p) => p.s9,
            Self::OptimizedPower(p) => p.s9,
            Self::Cso(p) => p.s9,
            Self::Z(p) => p.s9,
        }
    }

    /// Return the base ATM damping exponent.
    pub const fn alp(self) -> Real {
        match self {
            Self::Bj(p) | Self::ModifiedBj(p) => p.alp,
            Self::Zero(p) => p.alp,
            Self::ModifiedZero(p) => p.alp,
            Self::OptimizedPower(p) => p.alp,
            Self::Cso(p) => p.alp,
            Self::Z(p) => p.alp,
        }
    }

    /// Return rational-BJ parameters for the two rational schemes.
    pub const fn rational(self) -> Option<D3Parameters> {
        match self {
            Self::Bj(p) | Self::ModifiedBj(p) => Some(p),
            Self::Zero(_)
            | Self::ModifiedZero(_)
            | Self::OptimizedPower(_)
            | Self::Cso(_)
            | Self::Z(_) => None,
        }
    }

    pub(crate) fn validate(self) -> Result<Self> {
        match self {
            Self::Bj(p) | Self::ModifiedBj(p) => {
                p.validate()?;
            }
            Self::Zero(p) => validate_zero(p.s6, p.s8, p.s9, p.rs6, p.rs8, p.alp, None)?,
            Self::ModifiedZero(p) => {
                validate_zero(p.s6, p.s8, p.s9, p.rs6, p.rs8, p.alp, Some(p.bet))?
            }
            Self::OptimizedPower(p) => {
                validate_finite(&[
                    ("s6", p.s6),
                    ("s8", p.s8),
                    ("s9", p.s9),
                    ("a1", p.a1),
                    ("a2", p.a2),
                    ("alp", p.alp),
                    ("bet", p.bet),
                ])?;
                if p.a1 < 0.0 || p.a2 <= 0.0 || p.bet < 0.0 || p.alp <= -2.0 {
                    return Err(Error::InvalidInput(
                        "DFT-D3 optimized-power parameters require a1 >= 0, a2 > 0, bet >= 0, and alp > -2".into(),
                    ));
                }
            }
            Self::Cso(p) => {
                validate_finite(&[
                    ("s6", p.s6),
                    ("s9", p.s9),
                    ("a1", p.a1),
                    ("a2", p.a2),
                    ("a3", p.a3),
                    ("a4", p.a4),
                    ("alp", p.alp),
                ])?;
                if p.alp <= -2.0 {
                    return Err(Error::InvalidInput(
                        "DFT-D3 CSO ATM effective exponent alp + 2 must be positive".into(),
                    ));
                }
            }
            Self::Z(p) => {
                validate_finite(&[
                    ("s6", p.s6),
                    ("s8", p.s8),
                    ("s9", p.s9),
                    ("a1", p.a1),
                    ("alp", p.alp),
                ])?;
                if p.alp <= -2.0 {
                    return Err(Error::InvalidInput(
                        "DFT-D3 Z ATM effective exponent alp + 2 must be positive".into(),
                    ));
                }
            }
        }
        Ok(self)
    }
}

impl From<D3Parameters> for D3DampingParameters {
    fn from(parameters: D3Parameters) -> Self {
        Self::Bj(parameters)
    }
}

fn validate_zero(
    s6: Real,
    s8: Real,
    s9: Real,
    rs6: Real,
    rs8: Real,
    alp: Real,
    bet: Option<Real>,
) -> Result<()> {
    let mut values = vec![
        ("s6", s6),
        ("s8", s8),
        ("s9", s9),
        ("rs6", rs6),
        ("rs8", rs8),
        ("alp", alp),
    ];
    if let Some(value) = bet {
        values.push(("bet", value));
    }
    validate_finite(&values)?;
    if rs6 <= 0.0 || rs8 <= 0.0 || alp <= 0.0 || bet.is_some_and(|value| value < 0.0) {
        return Err(Error::InvalidInput(
            "DFT-D3 zero damping requires rs6 > 0, rs8 > 0, alp > 0, and nonnegative bet".into(),
        ));
    }
    Ok(())
}

fn validate_finite(values: &[(&str, Real)]) -> Result<()> {
    for &(name, value) in values {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "DFT-D3 parameter {name} must be finite"
            )));
        }
    }
    Ok(())
}
