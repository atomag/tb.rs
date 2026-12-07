//! DLAED5: solve the 2-by-2 secular equation.
//!
//! Translated from LAPACK's `dlaed5.f`.
//!
//! The `i` argument is documented as a Fortran-style index (1 or 2), matching
//! LAPACK's `I` convention in place: `1` computes the first root branch,
//! `2` computes the second.

use crate::Real;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const FOUR: Real = 4.0;

/// Computes one eigenvalue of a symmetric rank-one update of a 2-by-2 diagonal
/// matrix `diag(D) + RHO * Z * transpose(Z)`.
///
/// # Arguments
/// * `i` - Fortran-style index of the eigenvalue to compute (`1` or `2`).
/// * `d` - Diagonal entries `D(1) < D(2)` (Rust indexing as `[0]`, `[1]`).
/// * `z` - Updating vector entries.
/// * `delta` - Output vector used to construct the eigenvector.
/// * `rho` - Rank-one update scalar.
///
/// # Returns
/// The updated eigenvalue `dlam`.
pub(crate) fn dlaed5(
    i: usize,
    d: &[Real; 2],
    z: &[Real; 2],
    delta: &mut [Real; 2],
    rho: Real,
) -> Real {
    let dlam;
    let del = d[1] - d[0];

    if i == 1 {
        // IF( I.EQ.1 ) THEN
        let w = ONE + TWO * rho * (z[1] * z[1] - z[0] * z[0]) / del;
        if w > ZERO {
            // B = DEL + RHO*( Z(1)^2 + Z(2)^2 )
            let b = del + rho * (z[0] * z[0] + z[1] * z[1]);
            // C = RHO*Z(1)^2*DEL
            let c = rho * z[0] * z[0] * del;
            // TAU = TWO*C / ( B+SQRT( ABS( B*B-FOUR*C ) ) )
            let tau = TWO * c / (b + (b * b - FOUR * c).abs().sqrt());
            // DLAM = D(1) + TAU
            dlam = d[0] + tau;
            delta[0] = -z[0] / tau;
            delta[1] = z[1] / (del - tau);
        } else {
            // B = -DEL + RHO*( Z(1)^2 + Z(2)^2 )
            let b = -del + rho * (z[0] * z[0] + z[1] * z[1]);
            // C = RHO*Z(2)^2*DEL
            let c = rho * z[1] * z[1] * del;
            // TAU branch chosen by sign of B
            let tau = if b > ZERO {
                -TWO * c / (b + (b * b + FOUR * c).sqrt())
            } else {
                (b - (b * b + FOUR * c).sqrt()) / TWO
            };
            // DLAM = D(2) + TAU
            dlam = d[1] + tau;
            delta[0] = -z[0] / (del + tau);
            delta[1] = -z[1] / tau;
        }
        let temp = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
        delta[0] /= temp;
        delta[1] /= temp;
    } else {
        // ELSE
        // Now I=2
        // B = -DEL + RHO*( Z(1)^2 + Z(2)^2 )
        let b = -del + rho * (z[0] * z[0] + z[1] * z[1]);
        // C = RHO*Z(2)^2*DEL
        let c = rho * z[1] * z[1] * del;
        // TAU branch chosen by sign of B
        let tau = if b > ZERO {
            (b + (b * b + FOUR * c).sqrt()) / TWO
        } else {
            TWO * c / (-b + (b * b + FOUR * c).sqrt())
        };
        // DLAM = D(2) + TAU
        dlam = d[1] + tau;
        delta[0] = -z[0] / (del + tau);
        delta[1] = -z[1] / tau;
        let temp = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
        delta[0] /= temp;
        delta[1] /= temp;
    }

    dlam
}
