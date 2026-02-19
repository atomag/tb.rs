//! Cutoff functions for real-space interactions
//!
//! Reference: mctc-lib/src/mctc/cutoff.f90

use crate::env::Real;

/// Smooth cutoff function using cosine damping
///
/// Returns 1.0 for r < r_on, 0.0 for r > r_off,
/// and smooth transition in between
///
/// # Arguments
/// * `r` - Distance
/// * `r_on` - Cut-on radius (start of damping)
/// * `r_off` - Cut-off radius (end of damping)
pub fn smooth_cutoff(r: Real, r_on: Real, r_off: Real) -> Real {
    if r <= r_on {
        1.0
    } else if r >= r_off {
        0.0
    } else {
        let t = (r - r_on) / (r_off - r_on);
        0.5 * (1.0 + libm::cos(std::f64::consts::PI * t))
    }
}

/// Hard cutoff (Heaviside step function)
pub fn hard_cutoff(r: Real, cutoff: Real) -> Real {
    if r <= cutoff {
        1.0
    } else {
        0.0
    }
}

/// Error function cutoff for smooth interactions
pub fn erf_cutoff(r: Real, cutoff: Real, beta: Real) -> Real {
    0.5 * (1.0 + libm::erf(beta * (cutoff - r)))
}

/// Cutoff structure for managing multiple cutoffs
#[derive(Debug, Clone, Copy)]
pub struct Cutoffs {
    /// Two-body real-space cutoff
    pub twobody: Real,
    /// Three-body cutoff
    pub threebody: Real,
    /// Dispersion cutoff
    pub dispersion: Real,
    /// Coulomb cutoff
    pub coulomb: Real,
    /// Overlap integral cutoff
    pub overlap: Real,
}

impl Default for Cutoffs {
    fn default() -> Self {
        Self {
            twobody: 60.0,      // 60 Bohr ~ 31.7 Angstrom
            threebody: 40.0,    // 40 Bohr ~ 21.2 Angstrom
            dispersion: 50.0,   // 50 Bohr ~ 26.5 Angstrom
            coulomb: 40.0,      // 40 Bohr ~ 21.2 Angstrom
            overlap: 40.0,      // 40 Bohr ~ 21.2 Angstrom
        }
    }
}

impl Cutoffs {
    /// Get cutoff for a specific interaction type
    pub fn get(&self, interaction: InteractionType) -> Real {
        match interaction {
            InteractionType::TwoBody => self.twobody,
            InteractionType::ThreeBody => self.threebody,
            InteractionType::Dispersion => self.dispersion,
            InteractionType::Coulomb => self.coulomb,
            InteractionType::Overlap => self.overlap,
        }
    }
}

/// Interaction types for cutoff selection
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionType {
    TwoBody,
    ThreeBody,
    Dispersion,
    Coulomb,
    Overlap,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smooth_cutoff() {
        let r_on = 10.0;
        let r_off = 20.0;

        // Inside: should be 1.0
        assert!((smooth_cutoff(5.0, r_on, r_off) - 1.0).abs() < 1e-10);
        assert!((smooth_cutoff(10.0, r_on, r_off) - 1.0).abs() < 1e-10);

        // Outside: should be 0.0
        assert!((smooth_cutoff(20.0, r_on, r_off) - 0.0).abs() < 1e-10);
        assert!((smooth_cutoff(25.0, r_on, r_off) - 0.0).abs() < 1e-10);

        // Middle: should be between 0 and 1
        let mid = smooth_cutoff(15.0, r_on, r_off);
        assert!(mid > 0.0 && mid < 1.0);
    }

    #[test]
    fn test_hard_cutoff() {
        let cutoff = 10.0;

        assert_eq!(hard_cutoff(5.0, cutoff), 1.0);
        assert_eq!(hard_cutoff(10.0, cutoff), 1.0);
        assert_eq!(hard_cutoff(15.0, cutoff), 0.0);
    }

    #[test]
    fn test_default_cutoffs() {
        let cutoffs = Cutoffs::default();

        assert!(cutoffs.twobody > 0.0);
        assert!(cutoffs.dispersion > 0.0);
        assert!(cutoffs.coulomb > 0.0);
    }
}
