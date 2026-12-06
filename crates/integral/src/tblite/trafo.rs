//! Compatibility wrappers for Cartesian-to-spherical transformations.
//!
//! The canonical implementation lives in `integral::overlap`, because the same
//! Cartesian-to-spherical transform is shared by overlap, kinetic, and multipole
//! integral kernels.

use super::{overlap, Real};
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
