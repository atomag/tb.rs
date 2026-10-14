use super::{error, GpuResult};
use crate::{damping::ScreenedDampingParameters, RationalDampingParameters, RealspaceCutoff};

/// Precision of reductions. Elementary functions and individual pair terms use f32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// Native f32 accumulation, useful as a lower-cost comparison.
    F32,
    /// Two-sum high/low expansions for energies, gradients, CN chains, and virials.
    /// This does not claim f64 accuracy for transcendental functions or input rounding.
    #[default]
    Compensated,
}
/// Charge state used to build the ATM coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AtmCharges {
    /// Zero charges, as in the self-consistent GFN2/g-xTB dispersion contribution.
    #[default]
    Neutral,
    /// The supplied charges; ATM charge derivatives are included in the potential.
    Provided,
}
/// Explicit damping family, independent of the reference/charge model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Damping {
    /// Rational Becke-Johnson pair damping and zero-damped ATM.
    Rational(RationalDampingParameters),
    /// Released error-function-screened pair and ATM damping.
    Screened(ScreenedDampingParameters),
}
/// Numerical configuration of a standalone GPU dispersion pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Explicit damping parameters. Model selection does not replace these.
    pub damping: Damping,
    /// Coordination-number, pair, and ATM cutoff radii in Bohr.
    pub cutoff: RealspaceCutoff,
    /// Pair and ATM switching widths in Bohr. Zero retains a hard cutoff.
    pub widths: [f64; 2],
    /// The charge state used for ATM coefficients.
    pub atm_charges: AtmCharges,
    /// Precision policy for accumulation.
    pub precision: Precision,
}
impl Options {
    /// Self-consistent GFN2 parameters from the maintained TB owner.
    /// The legacy `RationalDampingParameters::GFN2_XTB` constant is unchanged.
    pub fn gfn2() -> Self {
        Self {
            damping: Damping::Rational(RationalDampingParameters {
                s6: 1.0,
                s8: 2.7,
                s9: 5.0,
                a1: 0.52,
                a2: 5.0,
                alp: 16.0,
            }),
            cutoff: RealspaceCutoff::default(),
            widths: [0.0; 2],
            atm_charges: AtmCharges::Neutral,
            precision: Precision::Compensated,
        }
    }
    /// Released g-xTB revD4 screened parameters and historical cutoff radii.
    pub fn gxtb() -> Self {
        Self {
            damping: Damping::Screened(ScreenedDampingParameters::GXTB_RELEASE),
            cutoff: RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            widths: [0.0; 2],
            atm_charges: AtmCharges::Neutral,
            precision: Precision::Compensated,
        }
    }
    pub(super) fn packed(self) -> GpuResult<([f32; 4], [f32; 4], f32)> {
        let (pair, atm, screened) = match self.damping {
            Damping::Rational(p) => ([p.s6, p.s8, p.a1, p.a2], [0.0, 0.0, p.s9, p.alp], 0.0),
            Damping::Screened(p) => ([p.s6, p.s8, p.a1, p.a2], [p.beta, p.rs, p.s9, p.alp], 1.0),
        };
        if pair
            .iter()
            .chain(&atm)
            .any(|x| !x.is_finite() || x.abs() > 100.0)
            || pair[2] < 0.0
            || pair[3] <= 0.0
            || atm[0] < 0.0
            || atm[1] < 0.0
            || atm[3] <= 0.0
        {
            return Err(error("damping parameters exceed the validated GPU domain"));
        }
        if [self.cutoff.cn, self.cutoff.disp2, self.cutoff.disp3]
            .iter()
            .any(|r| !r.is_finite() || *r <= 0.0 || *r > 4096.0)
            || self.widths.iter().any(|w| !w.is_finite() || *w < 0.0)
        {
            return Err(error(
                "cutoffs must be finite in (0,4096] Bohr and widths finite/nonnegative",
            ));
        }
        Ok((pair.map(|x| x as f32), atm.map(|x| x as f32), screened))
    }
}
