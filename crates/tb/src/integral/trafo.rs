//! Compatibility wrappers for Cartesian-to-spherical transformations.

#[cfg(test)]
use crate::integral::overlap;
#[cfg(test)]
use mctc::env::Real;
#[cfg(test)]
use ndarray::Array2;
pub use ::integral::tblite::trafo::{transform0, transform1, transform2};

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_cart(lj: usize, li: usize) -> Array2<Real> {
        let rows = overlap::MLAO[lj];
        let cols = overlap::MLAO[li];
        let mut cart = Array2::zeros((rows, cols));
        for row in 0..rows {
            for col in 0..cols {
                cart[[row, col]] = ((row + 1) as Real * 0.125) - ((col + 1) as Real * 0.03125);
            }
        }
        cart
    }

    #[test]
    fn transform0_matches_overlap_transform_for_supported_shell_pairs() {
        for lj in 0..=4 {
            for li in 0..=4 {
                let cart = fill_cart(lj, li);
                let mut from_trafo = Array2::zeros((overlap::MSAO[lj], overlap::MSAO[li]));
                let mut from_overlap = Array2::zeros((overlap::MSAO[lj], overlap::MSAO[li]));

                transform0(lj, li, &cart, &mut from_trafo);
                overlap::transform0(lj, li, &cart, &mut from_overlap);

                for row in 0..overlap::MSAO[lj] {
                    for col in 0..overlap::MSAO[li] {
                        assert!(
                            (from_trafo[[row, col]] - from_overlap[[row, col]]).abs() < 1e-12,
                            "mismatch for lj={lj}, li={li}, row={row}, col={col}: {} != {}",
                            from_trafo[[row, col]],
                            from_overlap[[row, col]]
                        );
                    }
                }
            }
        }
    }
}
