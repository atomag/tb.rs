//! Zero-field derivatives of London-orbital integrals in atomic units.
//!
//! The electron kinetic operator is (p + A)^2/2, with p = -i grad.
//! A = B × (r - O)/2 and the ket phase is - (B × (R - O)) ⋅ r/2.
//! Moving O by d multiplies all orbitals by the same unitary phase.
//! The phase gradient cancels the change in A. Pair phases and covariant
//! gradients are therefore independent of O, including for the nuclear
//! dipole cross term. This also leaves stationary energy derivatives invariant.

mod eri;
mod lift;
mod moments;
mod one;
mod polynomial;
mod samples;
mod shielding;
pub use shielding::ShieldingBatch;

pub use eri::{
    cosx_products, london_weights, magnetic_products, LondonContraction, MagneticProduct,
};
pub use lift::LondonLift;
pub use moments::LondonMoments;
pub use one::{LondonConnection, LondonOne, NuclearDipole};
pub use samples::CoulombSamples;

use crate::engine::os::MAX_L;
use crate::{Basis, IntegralError};

/// Vector product in right-handed Cartesian coordinates.
pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j] * b[k] - a[k] * b[j]
    })
}

fn axis(i: usize) -> [f64; 3] {
    std::array::from_fn(|j| f64::from(i == j))
}

fn difference(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn check_degree(basis: &Basis, degree: usize) -> Result<(), IntegralError> {
    for shell in basis.shells() {
        if shell.l() + degree > MAX_L {
            return Err(IntegralError::OperatorMomentumTooHigh {
                l: shell.l(),
                degree,
                max: MAX_L,
            });
        }
    }
    Ok(())
}
