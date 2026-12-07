//! Precomputed Chebyshev-in-`T` tables for the Rys finite-branch
//! roots/weights.
//!
//! The coefficients are stored losslessly as little-endian `f64` files in
//! `rys_tables/`, one per `static`, decoded at compile time.
//!
//! Each `nroots = 1..=13` covers `T ∈ [0, asymptotic_boundary(2n-1)]` with
//! `n_sub` equal-width subintervals; on each, every root/weight is a degree-16
//! Chebyshev fit to the discretized-Stieltjes reference. `n_sub` is chosen so the
//! worst in-cell interpolation error is ≤ 2e-14 (abs). Evaluation: Clenshaw
//! (`crate::math::rys::chebev`). Total = 36992 f64 (289 KB).
//!
//! Per-n table (n, n_sub, worst_abs_err vs reference):
//!   n= 1  n_sub=  9  err=8.60e-15
//!   n= 2  n_sub=  8  err=4.11e-15
//!   n= 3  n_sub=  8  err=4.52e-15
//!   n= 4  n_sub=  8  err=1.57e-14
//!   n= 5  n_sub=  9  err=9.91e-15
//!   n= 6  n_sub= 10  err=6.59e-15
//!   n= 7  n_sub= 10  err=1.85e-14
//!   n= 8  n_sub= 11  err=1.32e-14
//!   n= 9  n_sub= 12  err=9.89e-15
//!   n=10  n_sub= 13  err=7.62e-15
//!   n=11  n_sub= 13  err=1.61e-14
//!   n=12  n_sub= 14  err=1.14e-14
//!   n=13  n_sub= 15  err=9.11e-15

#![allow(clippy::all)]
#![allow(clippy::unreadable_literal)]

/// Chebyshev interpolation degree per root/weight series (`degree + 1` coeffs).
pub(crate) const RYS_CHEB_DEGREE: usize = 16;

const NC: usize = RYS_CHEB_DEGREE + 1;

use crate::math::f64_table;

#[rustfmt::skip]
static ROOT_N1: [[f64; NC]; 9] = f64_table::matrix(include_bytes!("rys_tables/root_n1.bin"));

#[rustfmt::skip]
static WEIGHT_N1: [[f64; NC]; 9] = f64_table::matrix(include_bytes!("rys_tables/weight_n1.bin"));

#[rustfmt::skip]
static ROOT_N2: [[f64; NC]; 16] = f64_table::matrix(include_bytes!("rys_tables/root_n2.bin"));

#[rustfmt::skip]
static WEIGHT_N2: [[f64; NC]; 16] = f64_table::matrix(include_bytes!("rys_tables/weight_n2.bin"));

#[rustfmt::skip]
static ROOT_N3: [[f64; NC]; 24] = f64_table::matrix(include_bytes!("rys_tables/root_n3.bin"));

#[rustfmt::skip]
static WEIGHT_N3: [[f64; NC]; 24] = f64_table::matrix(include_bytes!("rys_tables/weight_n3.bin"));

#[rustfmt::skip]
static ROOT_N4: [[f64; NC]; 32] = f64_table::matrix(include_bytes!("rys_tables/root_n4.bin"));

#[rustfmt::skip]
static WEIGHT_N4: [[f64; NC]; 32] = f64_table::matrix(include_bytes!("rys_tables/weight_n4.bin"));

#[rustfmt::skip]
static ROOT_N5: [[f64; NC]; 45] = f64_table::matrix(include_bytes!("rys_tables/root_n5.bin"));

#[rustfmt::skip]
static WEIGHT_N5: [[f64; NC]; 45] = f64_table::matrix(include_bytes!("rys_tables/weight_n5.bin"));

#[rustfmt::skip]
static ROOT_N6: [[f64; NC]; 60] = f64_table::matrix(include_bytes!("rys_tables/root_n6.bin"));

#[rustfmt::skip]
static WEIGHT_N6: [[f64; NC]; 60] = f64_table::matrix(include_bytes!("rys_tables/weight_n6.bin"));

#[rustfmt::skip]
static ROOT_N7: [[f64; NC]; 70] = f64_table::matrix(include_bytes!("rys_tables/root_n7.bin"));

#[rustfmt::skip]
static WEIGHT_N7: [[f64; NC]; 70] = f64_table::matrix(include_bytes!("rys_tables/weight_n7.bin"));

#[rustfmt::skip]
static ROOT_N8: [[f64; NC]; 88] = f64_table::matrix(include_bytes!("rys_tables/root_n8.bin"));

#[rustfmt::skip]
static WEIGHT_N8: [[f64; NC]; 88] = f64_table::matrix(include_bytes!("rys_tables/weight_n8.bin"));

#[rustfmt::skip]
static ROOT_N9: [[f64; NC]; 108] = f64_table::matrix(include_bytes!("rys_tables/root_n9.bin"));

#[rustfmt::skip]
static WEIGHT_N9: [[f64; NC]; 108] = f64_table::matrix(include_bytes!("rys_tables/weight_n9.bin"));

#[rustfmt::skip]
static ROOT_N10: [[f64; NC]; 130] = f64_table::matrix(include_bytes!("rys_tables/root_n10.bin"));

#[rustfmt::skip]
static WEIGHT_N10: [[f64; NC]; 130] = f64_table::matrix(include_bytes!("rys_tables/weight_n10.bin"));

#[rustfmt::skip]
static ROOT_N11: [[f64; NC]; 143] = f64_table::matrix(include_bytes!("rys_tables/root_n11.bin"));

#[rustfmt::skip]
static WEIGHT_N11: [[f64; NC]; 143] = f64_table::matrix(include_bytes!("rys_tables/weight_n11.bin"));

#[rustfmt::skip]
static ROOT_N12: [[f64; NC]; 168] = f64_table::matrix(include_bytes!("rys_tables/root_n12.bin"));

#[rustfmt::skip]
static WEIGHT_N12: [[f64; NC]; 168] = f64_table::matrix(include_bytes!("rys_tables/weight_n12.bin"));

#[rustfmt::skip]
static ROOT_N13: [[f64; NC]; 195] = f64_table::matrix(include_bytes!("rys_tables/root_n13.bin"));

#[rustfmt::skip]
static WEIGHT_N13: [[f64; NC]; 195] = f64_table::matrix(include_bytes!("rys_tables/weight_n13.bin"));

/// Per-`nroots` (index `n-1`) finite-branch **root** Chebyshev coefficients,
/// flattened `[sub * n + i]` over `n_sub` equal-width `T`-subintervals and root
/// index `i`. `n_sub = slice.len() / n`.
#[rustfmt::skip]
pub(crate) static RYS_ROOT_COEFFS: [&[[f64; NC]]; 13] = [
    &ROOT_N1,
    &ROOT_N2,
    &ROOT_N3,
    &ROOT_N4,
    &ROOT_N5,
    &ROOT_N6,
    &ROOT_N7,
    &ROOT_N8,
    &ROOT_N9,
    &ROOT_N10,
    &ROOT_N11,
    &ROOT_N12,
    &ROOT_N13,
];

/// Per-`nroots` finite-branch **weight** Chebyshev coefficients, same layout as
/// [`RYS_ROOT_COEFFS`].
#[rustfmt::skip]
pub(crate) static RYS_WEIGHT_COEFFS: [&[[f64; NC]]; 13] = [
    &WEIGHT_N1,
    &WEIGHT_N2,
    &WEIGHT_N3,
    &WEIGHT_N4,
    &WEIGHT_N5,
    &WEIGHT_N6,
    &WEIGHT_N7,
    &WEIGHT_N8,
    &WEIGHT_N9,
    &WEIGHT_N10,
    &WEIGHT_N11,
    &WEIGHT_N12,
    &WEIGHT_N13,
];
