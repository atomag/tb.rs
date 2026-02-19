use mctc::io::Structure;
use ndarray::{Array1, Array2};
use mctc::io::Element;
use crate::basis::Shell;

/// Screen integrals based on Gaussian exponents and distance
pub fn screen_integral(
    alpha1: f64,
    alpha2: f64,
    distance: f64,
    cutoff: f64,
) -> bool {
    // Estimate overlap magnitude
    let mu = alpha1 * alpha2 / (alpha1 + alpha2);
    let overlap_est = (-mu * distance * distance).exp();

    overlap_est > cutoff
}

/// Get Schwartz screening bound for two shell pairs
pub fn schwartz_bound(
    bra: &Shell,
    ket: &Shell,
) -> f64 {
    // (ab|cd) <= sqrt((ab|ab) * (cd|cd))
    // Use integral over self for screening
    (bra.max_integral() * ket.max_integral()).sqrt()
}
