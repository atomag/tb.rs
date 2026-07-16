//! Compatibility wrappers for Cartesian-to-spherical transformations.
//!
//! The canonical implementation lives in `integral::overlap`, because the same
//! Cartesian-to-spherical transform is shared by overlap, kinetic, and multipole
//! integral kernels.

use crate::integral::overlap;
use mctc::env::Real;
use ndarray::{Array2, Array3, Array4, Axis};

/// Transform cartesian integrals to spherical harmonics.
pub fn transform0(lj: usize, li: usize, cart: &Array2<Real>, sphr: &mut Array2<Real>) {
    overlap::transform0(lj, li, cart, sphr);
}

/// Transform a 3D array by applying [`transform0`] to each leading-axis block.
pub fn transform1(lj: usize, li: usize, cart: &Array3<Real>, sphr: &mut Array3<Real>) {
    for (cart_block, mut sphr_block) in cart.axis_iter(Axis(0)).zip(sphr.axis_iter_mut(Axis(0))) {
        let cart_block = cart_block.to_owned();
        let mut transformed = Array2::zeros(sphr_block.raw_dim());
        transform0(lj, li, &cart_block, &mut transformed);
        sphr_block.assign(&transformed);
    }
}

/// Transform a 4D array by applying [`transform0`] to each leading-axis block pair.
pub fn transform2(lj: usize, li: usize, cart: &Array4<Real>, sphr: &mut Array4<Real>) {
    for (cart_outer, mut sphr_outer) in cart.axis_iter(Axis(0)).zip(sphr.axis_iter_mut(Axis(0))) {
        for (cart_block, mut sphr_block) in cart_outer
            .axis_iter(Axis(0))
            .zip(sphr_outer.axis_iter_mut(Axis(0)))
        {
            let cart_block = cart_block.to_owned();
            let mut transformed = Array2::zeros(sphr_block.raw_dim());
            transform0(lj, li, &cart_block, &mut transformed);
            sphr_block.assign(&transformed);
        }
    }
}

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
