//! Overlap integral calculation
//!
//! Reference: tblite/src/tblite/integral/overlap.f90
//!
//! Implementation of Gaussian overlap integrals using the Osamura-Yoshida recurrence method.
//! Supports:
//! - Gaussian overlap integrals up to g orbitals (l=4)
//! - Cartesian to spherical harmonic transformation
//! - Contracted Gaussian (CGTO) support
//! - Osamura-Yoshida recurrence relations

use crate::basis::r#type::Cgto;
use crate::integral::recurrence::form_product_gxtb_ordered;
pub use crate::integral::recurrence::{form_product, horizontal_shift, overlap_1d};
use mctc::env::{Error, Real, Result};
use mctc::io::{Lattice, Structure};
use mctc::lattice::lattice_translations_for_cutoff as get_lattice_translations;
use ndarray::Array2;

/// Overlap integral type
pub type OverlapIntegrals = Array2<Real>;

// Maximum angular momentum supported
pub const MAXL: usize = 6;
pub const MAXL2: usize = MAXL * 2;

/// Number of spherical atomic orbitals per angular momentum [1, 3, 5, 7, 9, 11, 13]
pub const MSAO: [usize; MAXL + 1] = [1, 3, 5, 7, 9, 11, 13];

/// Number of Cartesian atomic orbitals per angular momentum [1, 3, 6, 10, 15, 21, 28]
pub const MLAO: [usize; MAXL + 1] = [1, 3, 6, 10, 15, 21, 28];

/// Mapping for spherical AO indexing [0, 1, 4, 9, 16, 25, 36]
pub const SMAP: [usize; MAXL + 1] = [0, 1, 4, 9, 16, 25, 36];

/// Mapping for Cartesian AO indexing [0, 1, 4, 10, 20, 35, 56]
pub const LMAP: [usize; MAXL + 1] = [0, 1, 4, 10, 20, 35, 56];

/// Dimension of spherical AO blocks [1, 4, 9, 16, 25, 36, 49]
pub const SDIM: [usize; MAXL + 1] = [1, 4, 9, 16, 25, 36, 49];

/// Angular momentum mapping for Cartesian Gaussians
/// x (+1), y (-1), z (0) in [-1, 0, 1] sorting
/// This is a flattened `[3][84]` array stored as `[[usize; 84]; 3]`.
#[rustfmt::skip]
pub const LX: [[usize; 84]; 3] = [
    // x angular momentum component
    [
        0, 0, 0, 1, 2, 0, 0, 1, 1, 0, 3, 0, 0, 2, 2, 1, 0, 1, 0, 1, 4,
        0, 0, 3, 3, 1, 0, 1, 0, 2, 2, 0, 2, 1, 1, 5, 0, 0, 3, 3, 2, 2,
        0, 0, 4, 4, 1, 0, 0, 1, 1, 3, 1, 2, 2, 1, 6, 0, 0, 3, 3, 0, 5,
        5, 1, 0, 0, 1, 4, 4, 2, 0, 2, 0, 3, 3, 1, 2, 2, 1, 4, 1, 1, 2,
    ],
    // y angular momentum component
    [
        0, 1, 0, 0, 0, 2, 0, 1, 0, 1, 0, 3, 0, 1, 0, 2, 2, 0, 1, 1, 0,
        4, 0, 1, 0, 3, 3, 0, 1, 2, 0, 2, 1, 2, 1, 0, 5, 0, 2, 0, 3, 0,
        3, 2, 1, 0, 4, 4, 1, 0, 1, 1, 3, 2, 1, 2, 0, 6, 0, 3, 0, 3, 1,
        0, 0, 1, 5, 5, 2, 0, 0, 2, 4, 4, 2, 1, 3, 1, 3, 2, 1, 4, 1, 2,
    ],
    // z angular momentum component
    [
        0, 0, 1, 0, 0, 0, 2, 0, 1, 1, 0, 0, 3, 0, 1, 0, 1, 2, 2, 1, 0,
        0, 4, 0, 1, 0, 1, 3, 3, 0, 2, 2, 1, 1, 2, 0, 0, 5, 0, 2, 0, 3,
        2, 3, 0, 1, 0, 1, 4, 4, 3, 1, 1, 1, 2, 2, 0, 0, 6, 0, 3, 3, 0,
        1, 5, 5, 1, 0, 0, 2, 4, 4, 0, 2, 1, 2, 2, 3, 1, 3, 1, 1, 4, 2,
    ],
];

/// Square root of pi
pub const SQRT_PI: Real = 1.772_453_850_905_516_1;
/// Square root of pi cubed
pub const SQRT_PI3: Real = SQRT_PI * SQRT_PI * SQRT_PI;

// Cartesian -> spherical transform matrices for l = 2, 3 and 4.
// Rows follow m = [-l..l], columns follow Cartesian monomial order from LX.
#[rustfmt::skip]
const D_TRAFO: [Real; 30] = [
    // xx    yy    zz    xy                    xz                    yz
     0.0,  0.0,  0.0,  1.732_050_807_568_877_2, 0.0,                  0.0, // m=-2
     0.0,  0.0,  0.0,  0.0,                  0.0,                  1.732_050_807_568_877_2, // m=-1
    -0.5, -0.5,  1.0,  0.0,                  0.0,                  0.0, // m= 0
     0.0,  0.0,  0.0,  0.0,                  1.732_050_807_568_877_2, 0.0, // m= 1
     0.866_025_403_784_438_6, -0.866_025_403_784_438_6, 0.0, 0.0, 0.0, 0.0, // m= 2
];

const D_TRAFO_CEH_LAYOUT: [Real; 30] = {
    let mut matrix = D_TRAFO;
    matrix[10] = 1.732_050_807_568_877_2;
    matrix[11] = 0.0;
    matrix
};

const F_TRAFO: [Real; 70] = [
    0.0,
    -0.790_569_415_042_094_9,
    0.0,
    2.371_708_245_126_284_5,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    3.872_983_346_207_417,
    0.0,
    -0.612_372_435_695_794_5,
    0.0,
    -0.612_372_435_695_794_5,
    0.0,
    0.0,
    0.0,
    0.0,
    2.449_489_742_783_177_9,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    -1.5,
    0.0,
    -1.5,
    0.0,
    0.0,
    0.0,
    -0.612_372_435_695_794_5,
    0.0,
    0.0,
    0.0,
    0.0,
    -0.612_372_435_695_794_5,
    0.0,
    2.449_489_742_783_177_9,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.936_491_673_103_708_5,
    0.0,
    -1.936_491_673_103_708_5,
    0.0,
    0.0,
    0.0,
    0.790_569_415_042_094_9,
    0.0,
    0.0,
    0.0,
    0.0,
    -2.371_708_245_126_284_5,
    0.0,
    0.0,
    0.0,
    0.0,
];

// Preserve the pre-recovery CEH d/f-shell layout at its explicitly named
// caller. The source-exact matrices above remain the only matrices used by
// normal tblite and g-xTB integral paths. These entries are the historical
// Rust CEH layout pinned by its existing PaNp charge regression; they are not
// a g-xTB fallback or a released-binary theory term.
const F_TRAFO_CEH_LAYOUT: [Real; 70] = {
    let mut matrix = F_TRAFO;
    matrix[10] = -0.790_569_415_042_094_9;
    matrix[22] = 1.0;
    matrix[30] = 2.371_708_245_126_284_5;
    matrix[32] = 0.0;
    matrix[40] = 0.0;
    matrix[60] = 0.0;
    matrix
};

const G_TRAFO: [Real; 135] = [
    0.0,
    0.0,
    0.0,
    2.958_039_891_549_808,
    0.0,
    -2.958_039_891_549_808,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -2.091_650_066_335_189,
    0.0,
    0.0,
    0.0,
    0.0,
    6.274_950_199_005_566,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    -1.118_033_988_749_895,
    0.0,
    -1.118_033_988_749_895,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    6.708_203_932_499_369,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -2.371_708_245_126_284_5,
    0.0,
    0.0,
    3.162_277_660_168_379_5,
    0.0,
    0.0,
    0.0,
    -2.371_708_245_126_284_5,
    0.0,
    0.0,
    0.375,
    0.375,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.75,
    -3.0,
    -3.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -2.371_708_245_126_284_5,
    0.0,
    3.162_277_660_168_379_5,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -2.371_708_245_126_284_5,
    0.0,
    -0.559_016_994_374_947_5,
    0.559_016_994_374_947_5,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    3.354_101_966_249_684_7,
    -3.354_101_966_249_684_7,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    2.091_650_066_335_189,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -6.274_950_199_005_566,
    0.0,
    0.739_509_972_887_452,
    0.739_509_972_887_452,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -4.437_059_837_324_712,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
];

#[inline]
fn trafo_matrix(l: usize) -> Option<(&'static [Real], usize, usize)> {
    match l {
        0 | 1 => None,
        2 => Some((&D_TRAFO, 5, 6)),
        3 => Some((&F_TRAFO, 7, 10)),
        4 => Some((&G_TRAFO, 9, 15)),
        _ => None,
    }
}

/// Expand spherical AO coefficients into the Cartesian monomial basis.
///
/// This applies the transpose of the source-exact Cartesian-to-spherical
/// matrices translated from `ref/tblite/src/tblite/integral/trafo.f90`.
/// Cartesian columns follow [`LX`], and spherical rows follow `m=-l..+l`.
/// No fitted or g-xTB-specific coefficients are introduced here.
pub fn spherical_coefficients_to_cartesian(
    angular: usize,
    spherical: &[Real],
    cartesian: &mut [Real],
) -> Result<()> {
    if angular > 4 {
        return Err(Error::InvalidInput(format!(
            "spherical coefficient transforms above g are not supported, got l={angular}"
        )));
    }
    let expected_spherical = MSAO[angular];
    let expected_cartesian = MLAO[angular];
    if spherical.len() != expected_spherical || cartesian.len() != expected_cartesian {
        return Err(Error::InvalidInput(format!(
            "coefficient transform for l={angular} needs {expected_spherical} spherical and {expected_cartesian} Cartesian values, got {} and {}",
            spherical.len(),
            cartesian.len()
        )));
    }

    cartesian.fill(0.0);
    if let Some((transform, rows, columns)) = trafo_matrix(angular) {
        debug_assert_eq!((rows, columns), (expected_spherical, expected_cartesian));
        for row in 0..rows {
            let coefficient = spherical[row];
            for column in 0..columns {
                cartesian[column] += transform[row * columns + column] * coefficient;
            }
        }
    } else {
        cartesian.copy_from_slice(spherical);
    }
    Ok(())
}

/// Evaluate the source-exact real solid harmonics used by tblite's AO basis.
///
/// Cartesian monomials and spherical ordering are taken directly from
/// `ref/tblite/src/tblite/integral/trafo.f90`: Cartesian columns follow `LX`
/// and spherical rows follow `m = -l, ..., +l`. This is shared by analysis
/// outputs so f/g-shell cube values cannot drift from integral conventions.
pub fn solid_harmonic_values(
    angular: usize,
    delta: [Real; 3],
    radial: Real,
    output: &mut [Real],
) -> Result<()> {
    if angular > 4 {
        return Err(Error::InvalidInput(format!(
            "solid harmonics above g are not supported, got l={angular}"
        )));
    }
    let spherical_count = MSAO[angular];
    if output.len() != spherical_count {
        return Err(Error::InvalidInput(format!(
            "solid-harmonic output has {} values, expected {spherical_count} for l={angular}",
            output.len()
        )));
    }
    let cartesian_count = MLAO[angular];
    let cartesian_offset = LMAP[angular];
    let mut cartesian = [0.0; MLAO[4]];
    for (local, value) in cartesian[..cartesian_count].iter_mut().enumerate() {
        let index = cartesian_offset + local;
        *value = delta[0].powi(LX[0][index] as i32)
            * delta[1].powi(LX[1][index] as i32)
            * delta[2].powi(LX[2][index] as i32)
            * radial;
    }

    if let Some((transform, rows, columns)) = trafo_matrix(angular) {
        debug_assert_eq!((rows, columns), (spherical_count, cartesian_count));
        for row in 0..rows {
            output[row] = (0..columns)
                .map(|column| transform[row * columns + column] * cartesian[column])
                .sum();
        }
    } else {
        output.copy_from_slice(&cartesian[..spherical_count]);
    }
    Ok(())
}

/// Evaluate real solid harmonics and their Cartesian gradients `[gx, gy, gz]`
/// for tblite's spherical AO basis (`0 <= l <= 4`).
#[allow(clippy::too_many_arguments)]
pub fn solid_harmonic_values_and_gradients(
    angular: usize,
    delta: [Real; 3],
    radial: Real,
    d_radial: Real,
    output: &mut [Real],
    gx_out: &mut [Real],
    gy_out: &mut [Real],
    gz_out: &mut [Real],
) -> Result<()> {
    if angular > 4 {
        return Err(Error::InvalidInput(format!(
            "solid harmonics above g are not supported, got l={angular}"
        )));
    }
    let spherical_count = MSAO[angular];
    if output.len() != spherical_count
        || gx_out.len() != spherical_count
        || gy_out.len() != spherical_count
        || gz_out.len() != spherical_count
    {
        return Err(Error::InvalidInput(format!(
            "solid-harmonic gradient outputs must have {spherical_count} values for l={angular}",
        )));
    }
    let cartesian_count = MLAO[angular];
    let cartesian_offset = LMAP[angular];
    let mut cart_val = [0.0; MLAO[4]];
    let mut cart_gx = [0.0; MLAO[4]];
    let mut cart_gy = [0.0; MLAO[4]];
    let mut cart_gz = [0.0; MLAO[4]];
    let [dx, dy, dz] = delta;
    let dr_dx = d_radial * dx;
    let dr_dy = d_radial * dy;
    let dr_dz = d_radial * dz;
    for local in 0..cartesian_count {
        let index = cartesian_offset + local;
        let lx = LX[0][index] as i32;
        let ly = LX[1][index] as i32;
        let lz = LX[2][index] as i32;
        let px = dx.powi(lx);
        let py = dy.powi(ly);
        let pz = dz.powi(lz);
        let m = px * py * pz;
        let dmx = if lx > 0 {
            (lx as Real) * dx.powi(lx - 1) * py * pz
        } else {
            0.0
        };
        let dmy = if ly > 0 {
            (ly as Real) * px * dy.powi(ly - 1) * pz
        } else {
            0.0
        };
        let dmz = if lz > 0 {
            (lz as Real) * px * py * dz.powi(lz - 1)
        } else {
            0.0
        };
        cart_val[local] = m * radial;
        cart_gx[local] = dmx * radial + m * dr_dx;
        cart_gy[local] = dmy * radial + m * dr_dy;
        cart_gz[local] = dmz * radial + m * dr_dz;
    }

    if let Some((transform, rows, columns)) = trafo_matrix(angular) {
        debug_assert_eq!((rows, columns), (spherical_count, cartesian_count));
        for row in 0..rows {
            let mut v = 0.0;
            let mut vx = 0.0;
            let mut vy = 0.0;
            let mut vz = 0.0;
            for column in 0..columns {
                let w = transform[row * columns + column];
                v += w * cart_val[column];
                vx += w * cart_gx[column];
                vy += w * cart_gy[column];
                vz += w * cart_gz[column];
            }
            output[row] = v;
            gx_out[row] = vx;
            gy_out[row] = vy;
            gz_out[row] = vz;
        }
    } else {
        output.copy_from_slice(&cart_val[..spherical_count]);
        gx_out.copy_from_slice(&cart_gx[..spherical_count]);
        gy_out.copy_from_slice(&cart_gy[..spherical_count]);
        gz_out.copy_from_slice(&cart_gz[..spherical_count]);
    }
    Ok(())
}

#[inline]
fn trafo_matrix_ceh_layout(l: usize) -> Option<(&'static [Real], usize, usize)> {
    match l {
        2 => Some((&D_TRAFO_CEH_LAYOUT, 5, 6)),
        3 => Some((&F_TRAFO_CEH_LAYOUT, 7, 10)),
        _ => trafo_matrix(l),
    }
}

const TRAFO_MOMENT_LIMIT: usize = 4;
const TRAFO_UNSUPPORTED_MSG: &str = "[Fatal] Moments higher than g are not supported";

#[inline]
fn is_supported_trafo_moment(l: usize) -> bool {
    l <= TRAFO_MOMENT_LIMIT
}

#[inline]
fn panic_unsupported_trafo_moment() -> ! {
    panic!("{}", TRAFO_UNSUPPORTED_MSG);
}

#[inline]
fn transform_with_high_l(lj: usize, li: usize, cart: &Array2<Real>, sphr: &mut Array2<Real>) {
    transform_with_high_l_using(lj, li, cart, sphr, trafo_matrix);
}

#[inline]
fn transform_with_high_l_ceh_layout(
    lj: usize,
    li: usize,
    cart: &Array2<Real>,
    sphr: &mut Array2<Real>,
) {
    transform_with_high_l_using(lj, li, cart, sphr, trafo_matrix_ceh_layout);
}

fn transform_with_high_l_using(
    lj: usize,
    li: usize,
    cart: &Array2<Real>,
    sphr: &mut Array2<Real>,
    matrix_for: fn(usize) -> Option<(&'static [Real], usize, usize)>,
) {
    if !is_supported_trafo_moment(li) || !is_supported_trafo_moment(lj) {
        panic_unsupported_trafo_moment();
    }

    let ncart_j = MLAO[lj];
    let ncart_i = MLAO[li];
    let nsph_j = MSAO[lj];
    let nsph_i = MSAO[li];

    let mut temp = Array2::zeros((ncart_j, nsph_i));

    match matrix_for(li).or_else(|| (li <= 1).then_some((&[] as &[Real], nsph_i, ncart_i))) {
        Some((_, n_si, n_i)) => {
            if nsph_i != n_si || n_i != ncart_i {
                panic!("inconsistent angular momentum mapping for li");
            }
            match n_i {
                1..=1 => {
                    for j in 0..ncart_j {
                        temp[[j, 0]] = cart[[j, 0]];
                    }
                }
                3 => {
                    for j in 0..ncart_j {
                        for i in 0..3 {
                            temp[[j, i]] = cart[[j, i]];
                        }
                    }
                }
                _ => {
                    let (matrix, nrow, ncol) = matrix_for(li).unwrap();
                    debug_assert_eq!(nrow, nsph_i);
                    debug_assert_eq!(ncol, ncart_i);
                    for j in 0..ncart_j {
                        for i in 0..nsph_i {
                            let mut sum = 0.0;
                            for ic in 0..ncol {
                                sum += cart[[j, ic]] * matrix[i * ncol + ic];
                            }
                            temp[[j, i]] = sum;
                        }
                    }
                }
            }
        }
        None => panic_unsupported_trafo_moment(),
    }

    match matrix_for(lj).or_else(|| (lj <= 1).then_some((&[] as &[Real], nsph_j, ncart_j))) {
        Some((_, n_j, n_cart)) => {
            if nsph_j != n_j || n_cart != ncart_j {
                panic!("inconsistent angular momentum mapping for lj");
            }
            match n_cart {
                1..=1 => {
                    for j in 0..nsph_j {
                        for i in 0..nsph_i {
                            sphr[[j, i]] = temp[[j, i]];
                        }
                    }
                }
                3 => {
                    for j in 0..nsph_j {
                        for i in 0..nsph_i {
                            sphr[[j, i]] = temp[[j, i]];
                        }
                    }
                }
                _ => {
                    let (matrix, nrow, ncol) = matrix_for(lj).unwrap();
                    debug_assert_eq!(nrow, nsph_j);
                    debug_assert_eq!(ncol, ncart_j);
                    for j in 0..nsph_j {
                        for i in 0..nsph_i {
                            let mut sum = 0.0;
                            for jc in 0..ncol {
                                sum += matrix[j * ncol + jc] * temp[[jc, i]];
                            }
                            sphr[[j, i]] = sum;
                        }
                    }
                }
            }
        }
        None => panic_unsupported_trafo_moment(),
    }
}

/// Compute 3D overlap integral
///
/// Computes the full 3D overlap integral between two Cartesian Gaussians
/// using the Osamura-Yoshida recurrence method.
///
/// # Arguments
/// * `rpj` - Position of Gaussian j relative to product center
/// * `rpi` - Position of Gaussian i relative to product center
/// * `aj` - Exponent of Gaussian j
/// * `ai` - Exponent of Gaussian i
/// * `lj` - Angular momentum of Gaussian j [lx, ly, lz]
/// * `li` - Angular momentum of Gaussian i [lx, ly, lz]
/// * `s1d` - 1D overlap integrals for each dimension
pub fn overlap_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    _aj: Real,
    _ai: Real,
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
) -> Real {
    let mut v1d = [0.0; 3];

    for k in 0..3 {
        let mut vv = [0.0; MAXL2 + 1];
        let mut vi = [0.0; MAXL + 1];
        let mut vj = [0.0; MAXL + 1];
        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;

        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product(&vi, &vj, li[k], lj[k], &mut vv);
        for l in 0..=li[k] + lj[k] {
            v1d[k] += s1d[l] * vv[l];
        }
    }

    v1d[0] * v1d[1] * v1d[2]
}

/// Compute 3D overlap integral with gradient
///
/// Computes the full 3D overlap integral and its gradient with respect to
/// nuclear coordinates.
///
/// # Arguments
/// * `rpj` - Position of Gaussian j relative to product center
/// * `rpi` - Position of Gaussian i relative to product center
/// * `aj` - Exponent of Gaussian j
/// * `ai` - Exponent of Gaussian i
/// * `lj` - Angular momentum of Gaussian j [lx, ly, lz]
/// * `li` - Angular momentum of Gaussian i [lx, ly, lz]
/// * `s1d` - 1D overlap integrals for each dimension
/// * `s3d` - Output 3D overlap integral
/// * `ds3d` - Output gradient `[3]`.
pub fn overlap_grad_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    _aj: Real,
    ai: Real,
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
) -> (Real, [Real; 3]) {
    overlap_grad_3d_with_convention::<false>(rpj, rpi, ai, lj, li, s1d)
}

#[inline(always)]
fn overlap_grad_3d_with_convention<const GXTB_ORDERED_ACCUMULATION: bool>(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    ai: Real,
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
) -> (Real, [Real; 3]) {
    let mut v1d = [0.0; 3];
    let mut g1d = [0.0; 3];

    for k in 0..3 {
        let mut vv = [0.0; MAXL2 + 1];
        let mut gg = [0.0; MAXL2 + 1];
        let mut vi = [0.0; MAXL + 1];
        let mut vj = [0.0; MAXL + 1];
        let mut gi = [0.0; MAXL + 1];

        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;
        gi[li[k] + 1] = 2.0 * ai;
        if li[k] > 0 {
            gi[li[k] - 1] = -(li[k] as Real);
        }

        horizontal_shift(rpi[k], li[k].saturating_sub(1), &mut gi);
        horizontal_shift(rpi[k], li[k] + 1, &mut gi);
        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        if GXTB_ORDERED_ACCUMULATION {
            form_product_gxtb_ordered(&vi, &vj, li[k], lj[k], &mut vv);
            form_product_gxtb_ordered(&gi, &vj, li[k] + 1, lj[k], &mut gg);
        } else {
            form_product(&vi, &vj, li[k], lj[k], &mut vv);
            form_product(&gi, &vj, li[k] + 1, lj[k], &mut gg);
        }
        for l in 0..=li[k] + lj[k] + 1 {
            v1d[k] += s1d[l] * vv[l];
            g1d[k] += s1d[l] * gg[l];
        }
    }

    let s3d = v1d[0] * v1d[1] * v1d[2];
    let ds3d = [
        g1d[0] * v1d[1] * v1d[2],
        v1d[0] * g1d[1] * v1d[2],
        v1d[0] * v1d[1] * g1d[2],
    ];

    (s3d, ds3d)
}

/// Compute overlap between two CGTO functions
///
/// Computes the overlap between two contracted Gaussian type orbitals.
/// Loops over primitive Gaussians and sums the contributions.
///
/// # Arguments
/// * `cgto_j` - CGTO on center j
/// * `cgto_i` - CGTO on center i
/// * `r2` - Square distance between centers
/// * `vec` - Distance vector between centers (ri - rj)
/// * `intcut` - Integral cutoff threshold
pub fn overlap_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Array2<Real> {
    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];
    let mut overlap = Array2::zeros((nao_j, nao_i));
    let s3d = overlap_cgto_cartesian(cgto_j, cgto_i, r2, vec, intcut);

    // Transform Cartesian to spherical coordinates
    transform0(cgto_j.angular, cgto_i.angular, &s3d, &mut overlap);

    overlap
}

/// Overlap and center-i gradient from the checked-in tblite recurrence.
///
/// This is the overlap-only execution of
/// `ref/tblite/src/tblite/integral/overlap.f90::overlap_grad_cgto`; it avoids
/// forming unused dipole and quadrupole derivative tensors.
pub fn overlap_grad_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (Array2<Real>, [Array2<Real>; 3]) {
    overlap_grad_cgto_with_convention::<false>(cgto_j, cgto_i, r2, vec, intcut)
}

/// Compute a center-`i` overlap gradient and an independent derivative of the
/// right-hand contraction coefficients in one primitive-pair traversal.
///
/// Both outputs use the checked-in tblite overlap recurrence.  The derivative
/// CGTO must describe the same primitive Gaussian basis as `cgto_i`; only its
/// contraction coefficients may differ.  This is the exact shared kernel
/// needed by finite g-xTB ACP derivatives, where Cartesian motion and q-vSZP
/// coefficient response visit the same AO--auxiliary shell pair.
pub fn overlap_grad_and_right_coefficient_derivative_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    derivative_cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Result<(Array2<Real>, [Array2<Real>; 3], Array2<Real>)> {
    if derivative_cgto_i.angular != cgto_i.angular
        || derivative_cgto_i.nprim != cgto_i.nprim
        || derivative_cgto_i.exponents != cgto_i.exponents
        || derivative_cgto_i.coefficients.len() != cgto_i.coefficients.len()
    {
        return Err(Error::InvalidInput(
            "fused overlap derivative needs identical right-hand primitive exponents and angular momentum"
                .to_string(),
        ));
    }

    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];
    let cart_rows = MLAO[cgto_j.angular];
    let cart_cols = MLAO[cgto_i.angular];
    let mut cart_overlap = Array2::zeros((cart_rows, cart_cols));
    let mut cart_gradient: [Array2<Real>; 3] =
        std::array::from_fn(|_| Array2::zeros((cart_rows, cart_cols)));
    let mut cart_coefficient_derivative = Array2::zeros((cart_rows, cart_cols));

    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let eab = cgto_i.exponents[ip] + cgto_j.exponents[jp];
            let oab: Real = 1.0 / eab;
            let est = cgto_i.exponents[ip] * cgto_j.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [
                -vec[0] * cgto_j.exponents[jp] * oab,
                -vec[1] * cgto_j.exponents[jp] * oab,
                -vec[2] * cgto_j.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgto_i.exponents[ip] * oab,
                vec[1] * cgto_i.exponents[ip] * oab,
                vec[2] * cgto_i.exponents[ip] * oab,
            ];
            let mut s1d = [0.0; MAXL2 + 2];
            for (moment, value) in s1d
                .iter_mut()
                .enumerate()
                .take(cgto_i.angular + cgto_j.angular + 2)
            {
                *value = overlap_1d(moment, eab);
            }
            let gradient_cc = cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;
            let coefficient_cc = derivative_cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;

            for mli in 0..cart_cols {
                let li = [
                    LX[0][mli + LMAP[cgto_i.angular]],
                    LX[1][mli + LMAP[cgto_i.angular]],
                    LX[2][mli + LMAP[cgto_i.angular]],
                ];
                for mlj in 0..cart_rows {
                    let lj = [
                        LX[0][mlj + LMAP[cgto_j.angular]],
                        LX[1][mlj + LMAP[cgto_j.angular]],
                        LX[2][mlj + LMAP[cgto_j.angular]],
                    ];
                    let (value, gradient) = overlap_grad_3d_with_convention::<false>(
                        &rpj,
                        &rpi,
                        cgto_i.exponents[ip],
                        &lj,
                        &li,
                        &s1d,
                    );
                    cart_overlap[[mlj, mli]] += gradient_cc * value;
                    cart_coefficient_derivative[[mlj, mli]] += coefficient_cc * value;
                    for direction in 0..3 {
                        cart_gradient[direction][[mlj, mli]] += gradient_cc * gradient[direction];
                    }
                }
            }
        }
    }

    let mut overlap = Array2::zeros((nao_j, nao_i));
    let mut gradient: [Array2<Real>; 3] = std::array::from_fn(|_| Array2::zeros((nao_j, nao_i)));
    let mut coefficient_derivative = Array2::zeros((nao_j, nao_i));
    transform0(cgto_j.angular, cgto_i.angular, &cart_overlap, &mut overlap);
    for direction in 0..3 {
        transform0(
            cgto_j.angular,
            cgto_i.angular,
            &cart_gradient[direction],
            &mut gradient[direction],
        );
    }
    transform0(
        cgto_j.angular,
        cgto_i.angular,
        &cart_coefficient_derivative,
        &mut coefficient_derivative,
    );
    Ok((overlap, gradient, coefficient_derivative))
}

/// Contract an overlap gradient and a right-hand contraction-coefficient
/// derivative directly with spherical AO-pair weights.
///
/// This is algebraically identical to
/// [`overlap_grad_and_right_coefficient_derivative_cgto`] followed by two dot
/// products. The spherical weights are mapped through the exact adjoint of
/// tblite's Cartesian-to-spherical transformation, then the checked-in overlap
/// recurrence is accumulated straight into four scalars. This avoids forming
/// and transforming four shell-pair matrices in ACP fixed-density derivatives.
pub fn overlap_grad_and_right_coefficient_derivative_weighted_contract_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    derivative_cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    spherical_weights: &[Real],
) -> Result<([Real; 3], Real)> {
    if derivative_cgto_i.angular != cgto_i.angular
        || derivative_cgto_i.nprim != cgto_i.nprim
        || derivative_cgto_i.exponents != cgto_i.exponents
        || derivative_cgto_i.coefficients.len() != cgto_i.coefficients.len()
    {
        return Err(Error::InvalidInput(
            "direct overlap derivative contraction needs identical right-hand primitive exponents and angular momentum"
                .to_string(),
        ));
    }
    if !is_supported_trafo_moment(cgto_j.angular) || !is_supported_trafo_moment(cgto_i.angular) {
        return Err(Error::InvalidInput(format!(
            "direct overlap derivative contraction supports moments through g, got l_j={} l_i={}",
            cgto_j.angular, cgto_i.angular
        )));
    }

    let spherical_count = MSAO[cgto_j.angular] * MSAO[cgto_i.angular];
    if spherical_weights.len() != spherical_count {
        return Err(Error::InvalidInput(format!(
            "direct overlap derivative contraction needs {spherical_count} spherical weights, got {}",
            spherical_weights.len()
        )));
    }
    let cart_rows = MLAO[cgto_j.angular];
    let cart_cols = MLAO[cgto_i.angular];
    let cart_count = cart_rows * cart_cols;
    const MAX_CARTESIAN_PAIR: usize = MLAO[4] * MLAO[4];
    let mut cart_gradient_weights = [0.0; MAX_CARTESIAN_PAIR];
    let mut cart_coefficient_weights = [0.0; MAX_CARTESIAN_PAIR];
    transform0_back_row_major_pair_into(
        cgto_j.angular,
        cgto_i.angular,
        spherical_weights,
        spherical_weights,
        &mut cart_gradient_weights[..cart_count],
        &mut cart_coefficient_weights[..cart_count],
    );

    let mut gradient_adjoint = [0.0; 3];
    let mut coefficient_adjoint = 0.0;
    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let eab = cgto_i.exponents[ip] + cgto_j.exponents[jp];
            let oab: Real = 1.0 / eab;
            let est = cgto_i.exponents[ip] * cgto_j.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [
                -vec[0] * cgto_j.exponents[jp] * oab,
                -vec[1] * cgto_j.exponents[jp] * oab,
                -vec[2] * cgto_j.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgto_i.exponents[ip] * oab,
                vec[1] * cgto_i.exponents[ip] * oab,
                vec[2] * cgto_i.exponents[ip] * oab,
            ];
            let mut s1d = [0.0; MAXL2 + 2];
            for (moment, value) in s1d
                .iter_mut()
                .enumerate()
                .take(cgto_i.angular + cgto_j.angular + 2)
            {
                *value = overlap_1d(moment, eab);
            }
            let gradient_cc = cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;
            let coefficient_cc = derivative_cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;

            for mli in 0..cart_cols {
                let li = [
                    LX[0][mli + LMAP[cgto_i.angular]],
                    LX[1][mli + LMAP[cgto_i.angular]],
                    LX[2][mli + LMAP[cgto_i.angular]],
                ];
                for mlj in 0..cart_rows {
                    let cart_index = mlj * cart_cols + mli;
                    let gradient_weight = cart_gradient_weights[cart_index];
                    let coefficient_weight = cart_coefficient_weights[cart_index];
                    if gradient_weight == 0.0 && coefficient_weight == 0.0 {
                        continue;
                    }
                    let lj = [
                        LX[0][mlj + LMAP[cgto_j.angular]],
                        LX[1][mlj + LMAP[cgto_j.angular]],
                        LX[2][mlj + LMAP[cgto_j.angular]],
                    ];
                    let (value, gradient) = overlap_grad_3d_with_convention::<false>(
                        &rpj,
                        &rpi,
                        cgto_i.exponents[ip],
                        &lj,
                        &li,
                        &s1d,
                    );
                    coefficient_adjoint += coefficient_cc * coefficient_weight * value;
                    for direction in 0..3 {
                        gradient_adjoint[direction] +=
                            gradient_cc * gradient_weight * gradient[direction];
                    }
                }
            }
        }
    }

    Ok((gradient_adjoint, coefficient_adjoint))
}

/// Compute left- and right-contraction coefficient derivatives in one
/// primitive-pair traversal.
///
/// Both derivative CGTOs must retain the angular momentum and primitive
/// exponents of their corresponding ordinary CGTO.  The two outputs are
/// otherwise identical to independently evaluating `overlap_cgto(dj, i)` and
/// `overlap_cgto(j, di)`.
pub fn overlap_left_and_right_coefficient_derivatives_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    derivative_cgto_j: &Cgto,
    derivative_cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Result<(Array2<Real>, Array2<Real>)> {
    if derivative_cgto_j.angular != cgto_j.angular
        || derivative_cgto_j.nprim != cgto_j.nprim
        || derivative_cgto_j.exponents != cgto_j.exponents
        || derivative_cgto_j.coefficients.len() != cgto_j.coefficients.len()
        || derivative_cgto_i.angular != cgto_i.angular
        || derivative_cgto_i.nprim != cgto_i.nprim
        || derivative_cgto_i.exponents != cgto_i.exponents
        || derivative_cgto_i.coefficients.len() != cgto_i.coefficients.len()
    {
        return Err(Error::InvalidInput(
            "paired overlap coefficient derivatives need identical primitive exponents and angular momenta"
                .to_string(),
        ));
    }

    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];
    let cart_rows = MLAO[cgto_j.angular];
    let cart_cols = MLAO[cgto_i.angular];
    let mut cart_left = Array2::zeros((cart_rows, cart_cols));
    let mut cart_right = Array2::zeros((cart_rows, cart_cols));

    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let ai = cgto_i.exponents[ip];
            let aj = cgto_j.exponents[jp];
            let eab = ai + aj;
            let oab = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];
            let mut s1d = [0.0; MAXL2 + 2];
            for (moment, value) in s1d
                .iter_mut()
                .enumerate()
                .take(cgto_i.angular + cgto_j.angular + 1)
            {
                *value = overlap_1d(moment, eab);
            }
            let left_cc = cgto_i.coefficients[ip] * derivative_cgto_j.coefficients[jp] * pre;
            let right_cc = derivative_cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;

            for mli in 0..cart_cols {
                let li = [
                    LX[0][mli + LMAP[cgto_i.angular]],
                    LX[1][mli + LMAP[cgto_i.angular]],
                    LX[2][mli + LMAP[cgto_i.angular]],
                ];
                for mlj in 0..cart_rows {
                    let lj = [
                        LX[0][mlj + LMAP[cgto_j.angular]],
                        LX[1][mlj + LMAP[cgto_j.angular]],
                        LX[2][mlj + LMAP[cgto_j.angular]],
                    ];
                    let value = overlap_3d(&rpj, &rpi, aj, ai, &lj, &li, &s1d);
                    cart_left[[mlj, mli]] += left_cc * value;
                    cart_right[[mlj, mli]] += right_cc * value;
                }
            }
        }
    }

    let mut left = Array2::zeros((nao_j, nao_i));
    let mut right = Array2::zeros((nao_j, nao_i));
    transform0(cgto_j.angular, cgto_i.angular, &cart_left, &mut left);
    transform0(cgto_j.angular, cgto_i.angular, &cart_right, &mut right);
    Ok((left, right))
}

/// Compute the released g-xTB overlap/geometry derivative and both independent
/// contraction-coefficient derivatives in one primitive-pair traversal.
///
/// The Cartesian-motion owner retains the released degree-five convention used
/// by [`overlap_grad_cgto_gxtb_ordered`].  The coefficient owners retain the
/// ordinary overlap recurrence used by
/// [`overlap_left_and_right_coefficient_derivatives_cgto`].  Sharing only the
/// primitive setup is therefore an execution optimization, not a change to
/// either recovered formula.
pub fn overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    derivative_cgto_j: &Cgto,
    derivative_cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Result<(Array2<Real>, [Array2<Real>; 3], Array2<Real>, Array2<Real>)> {
    if derivative_cgto_j.angular != cgto_j.angular
        || derivative_cgto_j.nprim != cgto_j.nprim
        || derivative_cgto_j.exponents != cgto_j.exponents
        || derivative_cgto_j.coefficients.len() != cgto_j.coefficients.len()
        || derivative_cgto_i.angular != cgto_i.angular
        || derivative_cgto_i.nprim != cgto_i.nprim
        || derivative_cgto_i.exponents != cgto_i.exponents
        || derivative_cgto_i.coefficients.len() != cgto_i.coefficients.len()
    {
        return Err(Error::InvalidInput(
            "fused released overlap derivatives need identical primitive exponents and angular momenta"
                .to_string(),
        ));
    }
    if cgto_i.angular > 3 || cgto_j.angular > 3 {
        return Err(Error::InvalidInput(format!(
            "released g-xTB fused overlap derivatives support s/p/d/f shells, got l_j={} l_i={}",
            cgto_j.angular, cgto_i.angular
        )));
    }

    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];
    let cart_rows = MLAO[cgto_j.angular];
    let cart_cols = MLAO[cgto_i.angular];
    let mut cart_overlap = Array2::zeros((cart_rows, cart_cols));
    let mut cart_gradient: [Array2<Real>; 3] =
        std::array::from_fn(|_| Array2::zeros((cart_rows, cart_cols)));
    let mut cart_left = Array2::zeros((cart_rows, cart_cols));
    let mut cart_right = Array2::zeros((cart_rows, cart_cols));

    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let ai = cgto_i.exponents[ip];
            let aj = cgto_j.exponents[jp];
            let eab = ai + aj;
            let oab = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];
            let mut s1d = [0.0; MAXL2 + 2];
            for (moment, value) in s1d
                .iter_mut()
                .enumerate()
                .take(cgto_i.angular + cgto_j.angular + 2)
            {
                *value = overlap_1d(moment, eab);
            }
            let overlap_cc = cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;
            let left_cc = cgto_i.coefficients[ip] * derivative_cgto_j.coefficients[jp] * pre;
            let right_cc = derivative_cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;

            for mli in 0..cart_cols {
                let li = [
                    LX[0][mli + LMAP[cgto_i.angular]],
                    LX[1][mli + LMAP[cgto_i.angular]],
                    LX[2][mli + LMAP[cgto_i.angular]],
                ];
                for mlj in 0..cart_rows {
                    let lj = [
                        LX[0][mlj + LMAP[cgto_j.angular]],
                        LX[1][mlj + LMAP[cgto_j.angular]],
                        LX[2][mlj + LMAP[cgto_j.angular]],
                    ];
                    let (ordered_contraction_value, gradient) =
                        overlap_grad_3d_with_convention::<true>(&rpj, &rpi, ai, &lj, &li, &s1d);
                    // `ordered_contraction_value` is also the ordinary overlap value.
                    // The released/source distinction is activated only for
                    // the gradient polynomial, whose center-i degree is
                    // `li + 1`; the overlap polynomial itself has degrees
                    // `li <= 3` and `lj <= 3`, where both conventions are
                    // identical.  Reusing it removes a complete second
                    // Osamura--Yoshida recurrence per Cartesian pair.
                    let coefficient_value = ordered_contraction_value;
                    cart_overlap[[mlj, mli]] += overlap_cc * ordered_contraction_value;
                    cart_left[[mlj, mli]] += left_cc * coefficient_value;
                    cart_right[[mlj, mli]] += right_cc * coefficient_value;
                    for direction in 0..3 {
                        cart_gradient[direction][[mlj, mli]] += overlap_cc * gradient[direction];
                    }
                }
            }
        }
    }

    let mut overlap = Array2::zeros((nao_j, nao_i));
    let mut gradient: [Array2<Real>; 3] = std::array::from_fn(|_| Array2::zeros((nao_j, nao_i)));
    let mut left = Array2::zeros((nao_j, nao_i));
    let mut right = Array2::zeros((nao_j, nao_i));
    transform0(cgto_j.angular, cgto_i.angular, &cart_overlap, &mut overlap);
    for direction in 0..3 {
        transform0(
            cgto_j.angular,
            cgto_i.angular,
            &cart_gradient[direction],
            &mut gradient[direction],
        );
    }
    transform0(cgto_j.angular, cgto_i.angular, &cart_left, &mut left);
    transform0(cgto_j.angular, cgto_i.angular, &cart_right, &mut right);
    Ok((overlap, gradient, left, right))
}

/// Overlap and center-i gradient for the released g-xTB q-vSZP domain.
///
/// The loop and transform are the direct translation of checked-in
/// `ref/tblite/src/tblite/integral/overlap.f90::overlap_grad_cgto`.  The only
/// named binary distinction is the derivative-activated degree-five product
/// convention pinned by `released_f_derivative_form_product.json`; keeping it
/// here avoids computing unused dipole and quadrupole tensors in overlap-only
/// H0 work.
pub fn overlap_grad_cgto_gxtb_ordered(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (Array2<Real>, [Array2<Real>; 3]) {
    assert!(
        cgto_i.angular <= 3 && cgto_j.angular <= 3,
        "released g-xTB overlap gradients support the q-vSZP s/p/d/f domain"
    );

    overlap_grad_cgto_with_convention::<true>(cgto_j, cgto_i, r2, vec, intcut)
}

fn overlap_grad_cgto_with_convention<const GXTB_ORDERED_ACCUMULATION: bool>(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (Array2<Real>, [Array2<Real>; 3]) {
    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];
    let cart_rows = MLAO[cgto_j.angular];
    let cart_cols = MLAO[cgto_i.angular];
    let mut cart_overlap = Array2::zeros((cart_rows, cart_cols));
    let mut cart_gradient: [Array2<Real>; 3] =
        std::array::from_fn(|_| Array2::zeros((cart_rows, cart_cols)));

    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let eab = cgto_i.exponents[ip] + cgto_j.exponents[jp];
            let oab: Real = 1.0 / eab;
            let est = cgto_i.exponents[ip] * cgto_j.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [
                -vec[0] * cgto_j.exponents[jp] * oab,
                -vec[1] * cgto_j.exponents[jp] * oab,
                -vec[2] * cgto_j.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgto_i.exponents[ip] * oab,
                vec[1] * cgto_i.exponents[ip] * oab,
                vec[2] * cgto_i.exponents[ip] * oab,
            ];
            let mut s1d = [0.0; MAXL2 + 2];
            for (moment, value) in s1d
                .iter_mut()
                .enumerate()
                .take(cgto_i.angular + cgto_j.angular + 2)
            {
                *value = overlap_1d(moment, eab);
            }
            let cc = cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;

            for mli in 0..cart_cols {
                let li = [
                    LX[0][mli + LMAP[cgto_i.angular]],
                    LX[1][mli + LMAP[cgto_i.angular]],
                    LX[2][mli + LMAP[cgto_i.angular]],
                ];
                for mlj in 0..cart_rows {
                    let lj = [
                        LX[0][mlj + LMAP[cgto_j.angular]],
                        LX[1][mlj + LMAP[cgto_j.angular]],
                        LX[2][mlj + LMAP[cgto_j.angular]],
                    ];
                    let (value, gradient) = overlap_grad_3d_with_convention::<
                        GXTB_ORDERED_ACCUMULATION,
                    >(
                        &rpj, &rpi, cgto_i.exponents[ip], &lj, &li, &s1d
                    );
                    cart_overlap[[mlj, mli]] += cc * value;
                    for direction in 0..3 {
                        cart_gradient[direction][[mlj, mli]] += cc * gradient[direction];
                    }
                }
            }
        }
    }

    let mut overlap = Array2::zeros((nao_j, nao_i));
    let mut gradient: [Array2<Real>; 3] = std::array::from_fn(|_| Array2::zeros((nao_j, nao_i)));
    transform0(cgto_j.angular, cgto_i.angular, &cart_overlap, &mut overlap);
    for direction in 0..3 {
        transform0(
            cgto_j.angular,
            cgto_i.angular,
            &cart_gradient[direction],
            &mut gradient[direction],
        );
    }
    (overlap, gradient)
}

pub fn overlap_cgto_cartesian(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Array2<Real> {
    // Cartesian overlap storage
    let mut s3d = Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular]));

    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let eab = cgto_i.exponents[ip] + cgto_j.exponents[jp];
            let oab: Real = 1.0 / eab;
            let est = cgto_i.exponents[ip] * cgto_j.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [
                -vec[0] * cgto_j.exponents[jp] * oab,
                -vec[1] * cgto_j.exponents[jp] * oab,
                -vec[2] * cgto_j.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgto_i.exponents[ip] * oab,
                vec[1] * cgto_i.exponents[ip] * oab,
                vec[2] * cgto_i.exponents[ip] * oab,
            ];
            let mut s1d = [0.0; MAXL2 + 1];
            for l in 0..=cgto_i.angular + cgto_j.angular {
                s1d[l] = overlap_1d(l, eab);
            }
            let cc = cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;

            for mli in 0..MLAO[cgto_i.angular] {
                for mlj in 0..MLAO[cgto_j.angular] {
                    let lj = [
                        LX[0][mlj + LMAP[cgto_j.angular]],
                        LX[1][mlj + LMAP[cgto_j.angular]],
                        LX[2][mlj + LMAP[cgto_j.angular]],
                    ];
                    let li = [
                        LX[0][mli + LMAP[cgto_i.angular]],
                        LX[1][mli + LMAP[cgto_i.angular]],
                        LX[2][mli + LMAP[cgto_i.angular]],
                    ];
                    let val = overlap_3d(
                        &rpj,
                        &rpi,
                        cgto_j.exponents[jp],
                        cgto_i.exponents[ip],
                        &lj,
                        &li,
                        &s1d,
                    );
                    s3d[[mlj, mli]] += cc * val;
                }
            }
        }
    }

    s3d
}

#[inline]
fn fill_d_trafo_terms(
    row: usize,
    s3: Real,
    s3_4: Real,
    idx: &mut [usize; 3],
    coeff: &mut [Real; 3],
) -> usize {
    match row {
        0 => {
            idx[0] = 3;
            coeff[0] = s3;
            1
        }
        1 => {
            idx[0] = 5;
            coeff[0] = s3;
            1
        }
        2 => {
            idx[0] = 0;
            idx[1] = 1;
            idx[2] = 2;
            coeff[0] = -0.5;
            coeff[1] = -0.5;
            coeff[2] = 1.0;
            3
        }
        3 => {
            idx[0] = 4;
            coeff[0] = s3;
            1
        }
        4 => {
            idx[0] = 0;
            idx[1] = 1;
            coeff[0] = s3_4;
            coeff[1] = -s3_4;
            2
        }
        _ => 0,
    }
}

#[inline]
fn transform0_dd_into<F>(mut cart_at: F, mut set_sphr: impl FnMut(usize, usize, Real))
where
    F: FnMut(usize, usize) -> Real,
{
    let s3: Real = 3.0f64.sqrt();
    let s3_4: Real = s3 * 0.5;
    let mut j_idx = [0usize; 3];
    let mut j_coeff = [0.0; 3];
    let mut i_idx = [0usize; 3];
    let mut i_coeff = [0.0; 3];

    for j in 0..5 {
        let nj = fill_d_trafo_terms(j, s3, s3_4, &mut j_idx, &mut j_coeff);
        for i in 0..5 {
            let ni = fill_d_trafo_terms(i, s3, s3_4, &mut i_idx, &mut i_coeff);
            let mut sum = 0.0;
            for jt in 0..nj {
                let jj = j_idx[jt];
                let dj = j_coeff[jt];
                for it in 0..ni {
                    let ii = i_idx[it];
                    let di = i_coeff[it];
                    sum += dj * cart_at(jj, ii) * di;
                }
            }
            set_sphr(j, i, sum);
        }
    }
}

/// Transform Cartesian to spherical coordinates (transform0)
///
/// Transforms overlap integrals from Cartesian to spherical harmonic basis.
/// This corresponds to the transform0 subroutine in trafo.f90.
///
/// # Arguments
/// * `lj` - Angular momentum of function j
/// * `li` - Angular momentum of function i
/// * `cart` - Cartesian overlap matrix
/// * `sphr` - Spherical overlap matrix (output)
#[allow(clippy::too_many_lines)]
pub fn transform0(lj: usize, li: usize, cart: &Array2<Real>, sphr: &mut Array2<Real>) {
    transform0_using(lj, li, cart, sphr, transform_with_high_l);
}

/// Preserve the historical CEH f-shell transform at the CEH dipole boundary.
///
/// Normal tblite and g-xTB integral paths must use [`transform0`], whose f
/// matrix is the checked-in Fortran source convention.  This compatibility
/// entry point exists only for the older Rust CEH model and differs only when
/// either shell has `l = 3`.
pub(crate) fn transform0_ceh_layout(
    lj: usize,
    li: usize,
    cart: &Array2<Real>,
    sphr: &mut Array2<Real>,
) {
    transform0_using(lj, li, cart, sphr, transform_with_high_l_ceh_layout);
}

#[allow(clippy::too_many_lines)]
fn transform0_using(
    lj: usize,
    li: usize,
    cart: &Array2<Real>,
    sphr: &mut Array2<Real>,
    transform_high_l: fn(usize, usize, &Array2<Real>, &mut Array2<Real>),
) {
    if !is_supported_trafo_moment(li) || !is_supported_trafo_moment(lj) {
        panic_unsupported_trafo_moment();
    }

    // Constants for d-orbital transformation
    let s3: Real = 3.0f64.sqrt();
    let s3_4: Real = s3 * 0.5;

    match (li, lj) {
        (0 | 1, 0 | 1) => {
            // s-s, s-p, p-s, p-p: direct copy
            sphr.assign(cart);
        }
        (0 | 1, 2) => {
            // p-d transformation (cart * dtrafo^T)
            // cart: [ncart_j, ncart_i] = [6, nsph_i]
            // result: [nsph_j, nsph_i] = [5, nsph_i]
            let n_i = if li == 0 { 1 } else { 3 };
            for i in 0..n_i {
                // sphr(:, i) = dtrafo * cart(:, i)
                // dtrafo: [5, 6]
                sphr[[0, i]] = s3 * cart[[3, i]];
                sphr[[1, i]] = s3 * cart[[5, i]];
                sphr[[2, i]] = -0.5 * cart[[0, i]] - 0.5 * cart[[1, i]] + cart[[2, i]];
                sphr[[3, i]] = s3 * cart[[4, i]];
                sphr[[4, i]] = s3_4 * cart[[0, i]] - s3_4 * cart[[1, i]];
            }
        }
        (2, 0 | 1) => {
            // d-p transformation for transposed layout (cart * dtrafo^T on i-columns).
            let n_j = if lj == 0 { 1 } else { 3 };
            for j in 0..n_j {
                sphr[[j, 0]] = s3 * cart[[j, 3]];
                sphr[[j, 1]] = s3 * cart[[j, 5]];
                sphr[[j, 2]] = -0.5 * cart[[j, 0]] - 0.5 * cart[[j, 1]] + cart[[j, 2]];
                sphr[[j, 3]] = s3 * cart[[j, 4]];
                sphr[[j, 4]] = s3_4 * cart[[j, 0]] - s3_4 * cart[[j, 1]];
            }
        }
        (2, 2) => {
            // d-d transformation (dtrafo * cart * dtrafo^T). The generic formula is
            // kept in the same nonzero-term order as the reference loop, but avoids
            // the old per-term branch ladder over the zero transform coefficients.
            transform0_dd_into(|jj, ii| cart[[jj, ii]], |j, i, value| sphr[[j, i]] = value);
        }
        _ => {
            // For higher angular momentum (f, g) and mixed d/f/g cases, use full transforms:
            // S = T_lj * cart * T_li^T.
            transform_high_l(lj, li, cart, sphr);
        }
    }
}

pub(crate) fn transform0_row_major_into(
    lj: usize,
    li: usize,
    cart: &Array2<Real>,
    sphr: &mut [Real],
) {
    debug_assert!(
        is_supported_trafo_moment(li) && is_supported_trafo_moment(lj),
        "unsupported Cartesian-to-spherical angular momentum"
    );

    let rows = MSAO[lj];
    let cols = MSAO[li];
    debug_assert_eq!(
        sphr.len(),
        rows * cols,
        "row-major spherical output length mismatch: got {}, expected {}",
        sphr.len(),
        rows * cols
    );

    let idx = |row: usize, col: usize| row * cols + col;
    let s3: Real = 3.0f64.sqrt();
    let s3_4: Real = s3 * 0.5;

    match (li, lj) {
        (0 | 1, 0 | 1) => {
            for row in 0..rows {
                for col in 0..cols {
                    sphr[idx(row, col)] = cart[[row, col]];
                }
            }
        }
        (0 | 1, 2) => {
            let n_i = if li == 0 { 1 } else { 3 };
            for i in 0..n_i {
                sphr[idx(0, i)] = s3 * cart[[3, i]];
                sphr[idx(1, i)] = s3 * cart[[5, i]];
                sphr[idx(2, i)] = -0.5 * cart[[0, i]] - 0.5 * cart[[1, i]] + cart[[2, i]];
                sphr[idx(3, i)] = s3 * cart[[4, i]];
                sphr[idx(4, i)] = s3_4 * cart[[0, i]] - s3_4 * cart[[1, i]];
            }
        }
        (2, 0 | 1) => {
            let n_j = if lj == 0 { 1 } else { 3 };
            for j in 0..n_j {
                sphr[idx(j, 0)] = s3 * cart[[j, 3]];
                sphr[idx(j, 1)] = s3 * cart[[j, 5]];
                sphr[idx(j, 2)] = -0.5 * cart[[j, 0]] - 0.5 * cart[[j, 1]] + cart[[j, 2]];
                sphr[idx(j, 3)] = s3 * cart[[j, 4]];
                sphr[idx(j, 4)] = s3_4 * cart[[j, 0]] - s3_4 * cart[[j, 1]];
            }
        }
        (2, 2) => {
            // d-d transformation (dtrafo * cart * dtrafo^T). This preserves the
            // reference nonzero contribution order while removing zero-coefficient work.
            transform0_dd_into(
                |jj, ii| cart[[jj, ii]],
                |j, i, value| sphr[idx(j, i)] = value,
            );
        }
        _ => {
            let mut tmp = Array2::zeros((rows, cols));
            transform_with_high_l(lj, li, cart, &mut tmp);
            for row in 0..rows {
                for col in 0..cols {
                    sphr[idx(row, col)] = tmp[[row, col]];
                }
            }
        }
    }
}

#[inline]
fn for_each_trafo_term(l: usize, row: usize, mut f: impl FnMut(usize, Real)) {
    match l {
        0 | 1 => f(row, 1.0),
        2 => {
            let s3: Real = 3.0f64.sqrt();
            let s3_4: Real = s3 * 0.5;
            let mut idx = [0usize; 3];
            let mut coeff = [0.0; 3];
            let nterm = fill_d_trafo_terms(row, s3, s3_4, &mut idx, &mut coeff);
            for term in 0..nterm {
                f(idx[term], coeff[term]);
            }
        }
        _ => {
            let Some((matrix, nrow, ncol)) = trafo_matrix(l) else {
                panic_unsupported_trafo_moment();
            };
            debug_assert!(row < nrow);
            for col in 0..ncol {
                let coeff = matrix[row * ncol + col];
                if coeff != 0.0 {
                    f(col, coeff);
                }
            }
        }
    }
}

/// Back-transform two row-major spherical AO-pair weight blocks into Cartesian AO-pair weights.
///
/// If the forward transform is `S = T_j C T_i^T`, this computes the exact
/// dual weights `W_cart = T_j^T W_sph T_i` for direct Cartesian contraction.
pub(crate) fn transform0_back_row_major_pair_into(
    lj: usize,
    li: usize,
    sphr_a: &[Real],
    sphr_b: &[Real],
    cart_a: &mut [Real],
    cart_b: &mut [Real],
) {
    debug_assert!(
        is_supported_trafo_moment(li) && is_supported_trafo_moment(lj),
        "unsupported spherical-to-Cartesian angular momentum"
    );

    let rows = MSAO[lj];
    let cols = MSAO[li];
    let cart_rows = MLAO[lj];
    let cart_cols = MLAO[li];
    debug_assert_eq!(sphr_a.len(), rows * cols);
    debug_assert_eq!(sphr_b.len(), rows * cols);
    debug_assert_eq!(cart_a.len(), cart_rows * cart_cols);
    debug_assert_eq!(cart_b.len(), cart_rows * cart_cols);

    if lj <= 2 && li <= 2 {
        let cart_cols = MLAO[li];
        match (li, lj) {
            (0 | 1, 0 | 1) => {
                cart_a.copy_from_slice(sphr_a);
                cart_b.copy_from_slice(sphr_b);
            }
            (0 | 1, 2) => {
                cart_a.fill(0.0);
                cart_b.fill(0.0);
                let s3: Real = 3.0f64.sqrt();
                let s3_4: Real = s3 * 0.5;
                let mut j_idx = [0usize; 3];
                let mut j_coeff = [0.0; 3];
                for js in 0..5 {
                    let nj = fill_d_trafo_terms(js, s3, s3_4, &mut j_idx, &mut j_coeff);
                    for is in 0..cols {
                        let sphr_idx = js * cols + is;
                        let weight_a = sphr_a[sphr_idx];
                        let weight_b = sphr_b[sphr_idx];
                        if weight_a == 0.0 && weight_b == 0.0 {
                            continue;
                        }
                        for jt in 0..nj {
                            let cart_idx = j_idx[jt] * cart_cols + is;
                            let scale = j_coeff[jt];
                            cart_a[cart_idx] += scale * weight_a;
                            cart_b[cart_idx] += scale * weight_b;
                        }
                    }
                }
            }
            (2, 0 | 1) => {
                cart_a.fill(0.0);
                cart_b.fill(0.0);
                let s3: Real = 3.0f64.sqrt();
                let s3_4: Real = s3 * 0.5;
                let mut i_idx = [0usize; 3];
                let mut i_coeff = [0.0; 3];
                for js in 0..rows {
                    for is in 0..5 {
                        let ni = fill_d_trafo_terms(is, s3, s3_4, &mut i_idx, &mut i_coeff);
                        let sphr_idx = js * cols + is;
                        let weight_a = sphr_a[sphr_idx];
                        let weight_b = sphr_b[sphr_idx];
                        if weight_a == 0.0 && weight_b == 0.0 {
                            continue;
                        }
                        for it in 0..ni {
                            let cart_idx = js * cart_cols + i_idx[it];
                            let scale = i_coeff[it];
                            cart_a[cart_idx] += scale * weight_a;
                            cart_b[cart_idx] += scale * weight_b;
                        }
                    }
                }
            }
            (2, 2) => {
                cart_a.fill(0.0);
                cart_b.fill(0.0);
                let s3: Real = 3.0f64.sqrt();
                let s3_4: Real = s3 * 0.5;
                let mut j_idx = [0usize; 3];
                let mut j_coeff = [0.0; 3];
                let mut i_idx = [0usize; 3];
                let mut i_coeff = [0.0; 3];
                for js in 0..5 {
                    let nj = fill_d_trafo_terms(js, s3, s3_4, &mut j_idx, &mut j_coeff);
                    for is in 0..5 {
                        let ni = fill_d_trafo_terms(is, s3, s3_4, &mut i_idx, &mut i_coeff);
                        let sphr_idx = js * cols + is;
                        let weight_a = sphr_a[sphr_idx];
                        let weight_b = sphr_b[sphr_idx];
                        if weight_a == 0.0 && weight_b == 0.0 {
                            continue;
                        }
                        for jt in 0..nj {
                            let jc = j_idx[jt];
                            let tj = j_coeff[jt];
                            for it in 0..ni {
                                let cart_idx = jc * cart_cols + i_idx[it];
                                let scale = tj * i_coeff[it];
                                cart_a[cart_idx] += scale * weight_a;
                                cart_b[cart_idx] += scale * weight_b;
                            }
                        }
                    }
                }
            }
            _ => unreachable!("SPD back-transform only supports l <= 2"),
        }
        return;
    }

    cart_a.fill(0.0);
    cart_b.fill(0.0);
    for js in 0..rows {
        for is in 0..cols {
            let weight_a = sphr_a[js * cols + is];
            let weight_b = sphr_b[js * cols + is];
            if weight_a == 0.0 && weight_b == 0.0 {
                continue;
            }
            for_each_trafo_term(lj, js, |jc, tj| {
                for_each_trafo_term(li, is, |ic, ti| {
                    let scale = tj * ti;
                    let cart_idx = jc * cart_cols + ic;
                    cart_a[cart_idx] += scale * weight_a;
                    cart_b[cart_idx] += scale * weight_b;
                });
            });
        }
    }
}

/// Integral screening function
///
/// Checks if an integral should be screened based on distance and exponents.
///
/// # Arguments
/// * `r2` - Square of distance between centers
/// * `alpha1` - Exponent of first Gaussian
/// * `alpha2` - Exponent of second Gaussian
/// * `cutoff` - Threshold for screening
///
/// # Returns
/// true if the integral should be computed, false if screened
pub fn integral_screening(r2: Real, alpha1: Real, alpha2: Real, cutoff: Real) -> bool {
    let est = alpha1 * alpha2 * r2 / (alpha1 + alpha2);
    (-est).exp() > cutoff
}

/// Compute overlap matrix for a molecular structure
///
/// This is the high-level API for computing the full overlap matrix
/// for a given basis set and molecular structure.
///
/// # Arguments
/// * `basis` - The basis set
/// * `structure` - The molecular structure
/// * `lattice` - Optional periodic lattice for PBC
///
/// # Returns
/// The overlap matrix as a 2D array
pub fn compute_overlap(
    basis: &dyn Basis,
    structure: &Structure,
    lattice: Option<&Lattice>,
) -> Result<OverlapIntegrals> {
    let nao = basis.nao();
    let mut overlap = Array2::zeros((nao, nao));

    // Get periodic images if lattice is provided
    let translations = if lattice.is_some() {
        get_lattice_translations(structure, basis.cutoff())?
    } else {
        vec![[0.0, 0.0, 0.0]]
    };

    let cutoff2 = basis.cutoff() * basis.cutoff();

    // Loop over atom pairs
    for iat in 0..structure.natoms {
        let is = basis.ish_at(iat);
        let nsh_i = basis.nsh_at(iat);
        let pos_i = &structure.positions[iat];

        for jat in 0..structure.natoms {
            let js = basis.ish_at(jat);
            let nsh_j = basis.nsh_at(jat);
            let pos_j = &structure.positions[jat];

            for trans in &translations {
                let vec = [
                    pos_i[0] - pos_j[0] - trans[0],
                    pos_i[1] - pos_j[1] - trans[1],
                    pos_i[2] - pos_j[2] - trans[2],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

                if r2 > cutoff2 {
                    continue;
                }

                // Loop over shells
                for local_ish in 0..nsh_i {
                    let ish = is + local_ish;
                    let ish_type = basis.sh2type(ish);
                    let ii = basis.iao_sh(ish);
                    let cgto_i = basis.cgto(local_ish, ish_type);
                    if !is_supported_trafo_moment(cgto_i.angular) {
                        return Err(Error::InvalidInput(format!(
                            "{} (li={}, only up to g/l=4 is available)",
                            TRAFO_UNSUPPORTED_MSG, cgto_i.angular
                        )));
                    }

                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        let jsh_type = basis.sh2type(jsh);
                        let jj = basis.iao_sh(jsh);
                        let cgto_j = basis.cgto(local_jsh, jsh_type);
                        if !is_supported_trafo_moment(cgto_j.angular) {
                            return Err(Error::InvalidInput(format!(
                                "{} (lj={}, only up to g/l=4 is available)",
                                TRAFO_UNSUPPORTED_MSG, cgto_j.angular
                            )));
                        }

                        // Compute overlap for this CGTO pair
                        let s = overlap_cgto(cgto_j, cgto_i, r2, &vec, basis.intcut());

                        let nao_i = MSAO[cgto_i.angular];
                        let nao_j = MSAO[cgto_j.angular];

                        // Copy into overlap matrix
                        for iao in 0..nao_i {
                            for jao in 0..nao_j {
                                overlap[[jj + jao, ii + iao]] += s[[jao, iao]];
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(overlap)
}

/// Trait for basis set access
///
/// This trait abstracts the interface needed by the overlap calculation
/// from the specific basis set implementation.
pub trait Basis {
    /// Total number of atomic orbitals
    fn nao(&self) -> usize;
    /// Number of shells on a given atom
    fn nsh_at(&self, iat: usize) -> usize;
    /// Number of shells for a given element type
    fn nsh_id(&self, izp: usize) -> usize;
    /// Shell offset for an atom
    fn ish_at(&self, iat: usize) -> usize;
    /// Shell type index for a global shell index
    fn sh2type(&self, ish: usize) -> usize;
    /// AO offset for a shell
    fn iao_sh(&self, ish: usize) -> usize;
    /// Get CGTO for a shell and element type
    fn cgto(&self, ish: usize, izp: usize) -> &Cgto;
    /// Integral cutoff
    fn intcut(&self) -> Real;
    /// Real-space cutoff for lattice sums
    fn cutoff(&self) -> Real;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::integral::multipole_grad::{multipole_grad_cgto, multipole_grad_cgto_gxtb_ordered};
    use mctc::io::Element;
    use nalgebra::Point3;

    struct UnsupportedMomentBasis {
        cgto_h: Cgto,
    }

    impl Basis for UnsupportedMomentBasis {
        fn nao(&self) -> usize {
            MSAO[self.cgto_h.angular]
        }

        fn nsh_at(&self, _iat: usize) -> usize {
            1
        }

        fn nsh_id(&self, _izp: usize) -> usize {
            1
        }

        fn ish_at(&self, _iat: usize) -> usize {
            0
        }

        fn sh2type(&self, _ish: usize) -> usize {
            0
        }

        fn iao_sh(&self, _ish: usize) -> usize {
            0
        }

        fn cgto(&self, _ish: usize, _izp: usize) -> &Cgto {
            &self.cgto_h
        }

        fn intcut(&self) -> Real {
            1.0e12
        }

        fn cutoff(&self) -> Real {
            10.0
        }
    }

    #[test]
    fn test_overlap_1d() {
        // Test 1D overlap integrals
        let alpha: Real = 1.0;

        // Even moments should be non-zero
        assert!((overlap_1d(0, alpha) - 1.0).abs() < 1e-10);
        assert!(overlap_1d(2, alpha) > 0.0);
        assert!(overlap_1d(4, alpha) > 0.0);

        // Odd moments should be zero
        assert_eq!(overlap_1d(1, alpha), 0.0);
        assert_eq!(overlap_1d(3, alpha), 0.0);
    }

    #[test]
    fn test_horizontal_shift() {
        // Test horizontal shift for various angular momenta
        let mut cfs_s = [1.0, 0.0, 0.0, 0.0, 0.0];
        horizontal_shift(0.5, 0, &mut cfs_s);
        assert_eq!(cfs_s[0], 1.0); // s orbital unchanged

        let mut cfs_p = [0.0, 1.0, 0.0, 0.0, 0.0];
        horizontal_shift(0.5, 1, &mut cfs_p);
        assert!((cfs_p[0] - 0.5).abs() < 1e-10);

        let mut cfs_d = [0.0, 0.0, 1.0, 0.0, 0.0];
        horizontal_shift(0.5, 2, &mut cfs_d);
        assert!((cfs_d[0] - 0.25).abs() < 1e-10);
        assert!((cfs_d[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn generic_overlap_gradient_matches_full_tblite_kernel_through_f() {
        let cgto = |angular| Cgto {
            angular,
            nprim: 2,
            exponents: vec![0.83 + 0.11 * angular as Real, 1.37 + 0.07 * angular as Real],
            coefficients: vec![
                0.72 - 0.03 * angular as Real,
                -0.21 + 0.02 * angular as Real,
            ],
            gamma: 0.0,
        };
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();

        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = cgto(angular_j);
                let cgto_i = cgto(angular_i);
                let (expected_overlap, _, _, expected_gradient, _, _, _, _) =
                    multipole_grad_cgto(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let (actual_overlap, actual_gradient) =
                    overlap_grad_cgto(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let overlap_error = actual_overlap
                    .iter()
                    .zip(expected_overlap.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let gradient_error = actual_gradient
                    .iter()
                    .flat_map(|matrix| matrix.iter())
                    .zip(expected_gradient.iter().flat_map(|matrix| matrix.iter()))
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    overlap_error <= 2.0e-14 && gradient_error <= 2.0e-14,
                    "generic overlap-gradient mismatch l_j={angular_j} l_i={angular_i}: overlap={overlap_error:.16e} gradient={gradient_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn fused_gradient_and_coefficient_derivative_match_independent_kernels() {
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();
        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = Cgto {
                    angular: angular_j,
                    nprim: 2,
                    exponents: vec![0.83 + 0.11 * angular_j as Real, 1.37],
                    coefficients: vec![0.72, -0.21],
                    gamma: 0.0,
                };
                let cgto_i = Cgto {
                    angular: angular_i,
                    nprim: 2,
                    exponents: vec![0.91 + 0.07 * angular_i as Real, 1.51],
                    coefficients: vec![0.63, -0.17],
                    gamma: 0.0,
                };
                let derivative_cgto_i = Cgto {
                    coefficients: vec![-0.13, 0.47],
                    ..cgto_i.clone()
                };
                let (_, expected_gradient) = overlap_grad_cgto(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let expected_coefficient_derivative =
                    overlap_cgto(&cgto_j, &derivative_cgto_i, r2, &vector, 40.0);
                let (actual_overlap, actual_gradient, actual_coefficient_derivative) =
                    overlap_grad_and_right_coefficient_derivative_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let expected_overlap = overlap_cgto(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let overlap_error = actual_overlap
                    .iter()
                    .zip(expected_overlap.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let gradient_error = actual_gradient
                    .iter()
                    .flat_map(|matrix| matrix.iter())
                    .zip(expected_gradient.iter().flat_map(|matrix| matrix.iter()))
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let coefficient_error = actual_coefficient_derivative
                    .iter()
                    .zip(expected_coefficient_derivative.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    overlap_error <= 2.0e-14
                        && gradient_error <= 2.0e-14
                        && coefficient_error <= 2.0e-14,
                    "fused overlap mismatch l_j={angular_j} l_i={angular_i}: overlap={overlap_error:.16e} gradient={gradient_error:.16e} coefficient={coefficient_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn direct_weighted_gradient_and_coefficient_derivative_matches_materialized_kernel_through_f() {
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();
        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = Cgto {
                    angular: angular_j,
                    nprim: 2,
                    exponents: vec![0.83 + 0.11 * angular_j as Real, 1.37],
                    coefficients: vec![0.72, -0.21],
                    gamma: 0.0,
                };
                let cgto_i = Cgto {
                    angular: angular_i,
                    nprim: 2,
                    exponents: vec![0.91 + 0.07 * angular_i as Real, 1.51],
                    coefficients: vec![0.63, -0.17],
                    gamma: 0.0,
                };
                let derivative_cgto_i = Cgto {
                    coefficients: vec![-0.13, 0.47],
                    ..cgto_i.clone()
                };
                let rows = MSAO[angular_j];
                let cols = MSAO[angular_i];
                let weights: Vec<Real> = (0..rows * cols)
                    .map(|index| 0.17 + 0.031 * index as Real - 0.007 * (index % 4) as Real)
                    .collect();

                let (_, gradient, coefficient_derivative) =
                    overlap_grad_and_right_coefficient_derivative_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let expected_gradient: [Real; 3] = std::array::from_fn(|direction| {
                    gradient[direction]
                        .iter()
                        .zip(weights.iter())
                        .map(|(value, weight)| value * weight)
                        .sum()
                });
                let expected_coefficient_derivative: Real = coefficient_derivative
                    .iter()
                    .zip(weights.iter())
                    .map(|(value, weight)| value * weight)
                    .sum();

                let (actual_gradient, actual_coefficient_derivative) =
                    overlap_grad_and_right_coefficient_derivative_weighted_contract_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                        &weights,
                    )
                    .unwrap();
                let gradient_error = actual_gradient
                    .iter()
                    .zip(expected_gradient.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let coefficient_error =
                    (actual_coefficient_derivative - expected_coefficient_derivative).abs();
                assert!(
                    gradient_error <= 3.0e-13 && coefficient_error <= 3.0e-13,
                    "direct weighted overlap mismatch l_j={angular_j} l_i={angular_i}: gradient={gradient_error:.16e} coefficient={coefficient_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn paired_coefficient_derivatives_match_independent_overlap_kernels() {
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();
        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = Cgto {
                    angular: angular_j,
                    nprim: 2,
                    exponents: vec![0.83 + 0.11 * angular_j as Real, 1.37],
                    coefficients: vec![0.72, -0.21],
                    gamma: 0.0,
                };
                let cgto_i = Cgto {
                    angular: angular_i,
                    nprim: 2,
                    exponents: vec![0.91 + 0.07 * angular_i as Real, 1.51],
                    coefficients: vec![0.63, -0.17],
                    gamma: 0.0,
                };
                let derivative_cgto_j = Cgto {
                    coefficients: vec![0.29, -0.41],
                    ..cgto_j.clone()
                };
                let derivative_cgto_i = Cgto {
                    coefficients: vec![-0.13, 0.47],
                    ..cgto_i.clone()
                };
                let expected_left = overlap_cgto(&derivative_cgto_j, &cgto_i, r2, &vector, 40.0);
                let expected_right = overlap_cgto(&cgto_j, &derivative_cgto_i, r2, &vector, 40.0);
                let (actual_left, actual_right) =
                    overlap_left_and_right_coefficient_derivatives_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_j,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let left_error = actual_left
                    .iter()
                    .zip(expected_left.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let right_error = actual_right
                    .iter()
                    .zip(expected_right.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    left_error <= 2.0e-14 && right_error <= 2.0e-14,
                    "paired coefficient derivative mismatch l_j={angular_j} l_i={angular_i}: left={left_error:.16e} right={right_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn released_gradient_and_paired_coefficient_derivatives_share_overlap_through_f() {
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();
        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = Cgto {
                    angular: angular_j,
                    nprim: 2,
                    exponents: vec![0.83 + 0.11 * angular_j as Real, 1.37],
                    coefficients: vec![0.72, -0.21],
                    gamma: 0.0,
                };
                let cgto_i = Cgto {
                    angular: angular_i,
                    nprim: 2,
                    exponents: vec![0.91 + 0.07 * angular_i as Real, 1.51],
                    coefficients: vec![0.63, -0.17],
                    gamma: 0.0,
                };
                let derivative_cgto_j = Cgto {
                    coefficients: vec![0.29, -0.41],
                    ..cgto_j.clone()
                };
                let derivative_cgto_i = Cgto {
                    coefficients: vec![-0.13, 0.47],
                    ..cgto_i.clone()
                };
                let (expected_overlap, expected_gradient) =
                    overlap_grad_cgto_gxtb_ordered(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let (expected_left, expected_right) =
                    overlap_left_and_right_coefficient_derivatives_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_j,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let (overlap, gradient, left, right) =
                    overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_j,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let max_error = overlap
                    .iter()
                    .zip(expected_overlap.iter())
                    .chain(
                        gradient
                            .iter()
                            .flat_map(|matrix| matrix.iter())
                            .zip(expected_gradient.iter().flat_map(|matrix| matrix.iter())),
                    )
                    .chain(left.iter().zip(expected_left.iter()))
                    .chain(right.iter().zip(expected_right.iter()))
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    max_error <= 2.0e-14,
                    "released fused overlap derivative mismatch l_j={angular_j} l_i={angular_i}: max={max_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn released_gxtb_overlap_gradient_matches_pinned_full_kernel_through_f() {
        let cgto = |angular| Cgto {
            angular,
            nprim: 2,
            exponents: vec![0.83 + 0.11 * angular as Real, 1.37 + 0.07 * angular as Real],
            coefficients: vec![
                0.72 - 0.03 * angular as Real,
                -0.21 + 0.02 * angular as Real,
            ],
            gamma: 0.0,
        };
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();

        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = cgto(angular_j);
                let cgto_i = cgto(angular_i);
                let (expected_overlap, _, _, expected_gradient, _, _, _, _) =
                    multipole_grad_cgto_gxtb_ordered(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let (actual_overlap, actual_gradient) =
                    overlap_grad_cgto_gxtb_ordered(&cgto_j, &cgto_i, r2, &vector, 40.0);

                let overlap_error = actual_overlap
                    .iter()
                    .zip(expected_overlap.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let gradient_error = actual_gradient
                    .iter()
                    .flat_map(|matrix| matrix.iter())
                    .zip(expected_gradient.iter().flat_map(|matrix| matrix.iter()))
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    overlap_error <= 2.0e-14 && gradient_error <= 2.0e-14,
                    "released overlap-gradient mismatch l_j={angular_j} l_i={angular_i}: overlap={overlap_error:.16e} gradient={gradient_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn test_form_product_f_branch_matches_tblite_recurrence() {
        let a = [0.7, -1.2, 2.3, -0.4, 0.0];
        let b = [-0.5, 1.1, 0.9, -1.7, 0.0];
        let mut d = [0.0; 9];
        form_product(&a, &b, 3, 3, &mut d);

        let expected_d4 = a[1] * b[3] + a[3] * b[1] + a[2] * b[2];
        let expected_d5 = a[2] * b[3] + a[3] * b[2];
        let expected_d6 = a[3] * b[3];

        assert!((d[4] - expected_d4).abs() < 1.0e-12);
        assert!((d[5] - expected_d5).abs() < 1.0e-12);
        assert!((d[6] - expected_d6).abs() < 1.0e-12);
    }

    #[test]
    fn test_form_product_g_branch_matches_tblite_recurrence() {
        // Current upstream xTB parametrizations do not instantiate g shells in production.
        // Keep this as a direct source-conformance test for the translated recurrence.
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [10.0, 20.0, 30.0, 40.0, 50.0];
        let mut d = [0.0; 9];
        form_product(&a, &b, 4, 4, &mut d);

        let expected = [10.0, 40.0, 100.0, 200.0, 350.0, 590.0, 460.0, 400.0, 250.0];
        for idx in 0..expected.len() {
            assert!(
                (d[idx] - expected[idx]).abs() < 1.0e-12,
                "Mismatch at d[{idx}]: got {}, expected {}",
                d[idx],
                expected[idx]
            );
        }
    }

    #[test]
    fn test_transform_f_g_no_panic() {
        let mut cart_ff = Array2::zeros((10, 10));
        for i in 0..10 {
            cart_ff[[i, i]] = 1.0;
        }
        let mut sphr_ff = Array2::zeros((7, 7));
        transform0(3, 3, &cart_ff, &mut sphr_ff);
        let norm_ff: Real = sphr_ff.iter().map(|x| x * x).sum::<Real>().sqrt();
        assert!(
            norm_ff.is_finite() && norm_ff > 0.0,
            "f-f transformation should be finite and non-zero"
        );

        let mut cart_gg = Array2::zeros((15, 15));
        for i in 0..15 {
            cart_gg[[i, i]] = 0.5 + i as Real * 0.1;
        }
        let mut sphr_gg = Array2::zeros((13, 13));
        transform0(4, 4, &cart_gg, &mut sphr_gg);
        let norm_gg: Real = sphr_gg.iter().map(|x| x * x).sum::<Real>().sqrt();
        assert!(
            norm_gg.is_finite() && norm_gg > 0.0,
            "g-g transformation should be finite and non-zero"
        );
    }

    #[test]
    fn spherical_coefficients_to_cartesian_uses_source_exact_d_transform() {
        let spherical = [0.0, 0.0, 1.0, 0.0, 0.0];
        let mut cartesian = [0.0; 6];
        spherical_coefficients_to_cartesian(2, &spherical, &mut cartesian).unwrap();
        assert_eq!(cartesian, [-0.5, -0.5, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn spherical_coefficients_to_cartesian_uses_every_source_exact_f_row() {
        for row in 0..MSAO[3] {
            let mut spherical = [0.0; 7];
            spherical[row] = 1.0;
            let mut cartesian = [0.0; 10];
            spherical_coefficients_to_cartesian(3, &spherical, &mut cartesian).unwrap();
            assert_eq!(cartesian.as_slice(), &F_TRAFO[row * 10..(row + 1) * 10]);
        }
    }

    #[test]
    fn test_transform0_mixed_df_preserves_negative_m_d_yz_channel() {
        let mut cart_df = Array2::zeros((MLAO[2], MLAO[3]));
        // d(yz), f(zzz).  tblite trafo.f90 maps d(yz) -> m=-1 with sqrt(3)
        // and f(zzz) -> m=0 with unit weight.
        cart_df[[5, 2]] = 1.0;
        let mut sphr_df = Array2::zeros((MSAO[2], MSAO[3]));
        transform0(2, 3, &cart_df, &mut sphr_df);
        assert!((sphr_df[[1, 3]] - 3.0_f64.sqrt()).abs() < 1.0e-15);
        assert!(sphr_df[[3, 3]].abs() < 1.0e-15);

        let mut cart_fd = Array2::zeros((MLAO[3], MLAO[2]));
        cart_fd[[2, 5]] = 1.0;
        let mut sphr_fd = Array2::zeros((MSAO[3], MSAO[2]));
        transform0(3, 2, &cart_fd, &mut sphr_fd);
        assert!((sphr_fd[[3, 1]] - 3.0_f64.sqrt()).abs() < 1.0e-15);
        assert!(sphr_fd[[3, 3]].abs() < 1.0e-15);
    }

    #[test]
    fn test_transform0_back_row_major_pair_is_adjoint_for_spd() {
        for lj in 0..=2 {
            for li in 0..=2 {
                let cart_rows = MLAO[lj];
                let cart_cols = MLAO[li];
                let rows = MSAO[lj];
                let cols = MSAO[li];
                let n_sphr = rows * cols;
                let n_cart = cart_rows * cart_cols;
                let cart = Array2::from_shape_fn((cart_rows, cart_cols), |(row, col)| {
                    0.27 + 0.31 * row as Real - 0.19 * col as Real + 0.07 * (row * col) as Real
                });
                let mut sphr = vec![0.0; n_sphr];
                transform0_row_major_into(lj, li, &cart, &mut sphr);

                let weight_a: Vec<Real> = (0..n_sphr)
                    .map(|idx| 0.11 + 0.03 * idx as Real - 0.005 * (idx % 3) as Real)
                    .collect();
                let weight_b: Vec<Real> = (0..n_sphr)
                    .map(|idx| -0.17 + 0.02 * idx as Real + 0.007 * (idx % 2) as Real)
                    .collect();
                let mut cart_a = vec![9.0; n_cart];
                let mut cart_b = vec![-9.0; n_cart];
                transform0_back_row_major_pair_into(
                    lj,
                    li,
                    &weight_a,
                    &weight_b,
                    &mut cart_a,
                    &mut cart_b,
                );

                let lhs_a: Real = weight_a
                    .iter()
                    .zip(sphr.iter())
                    .map(|(weight, value)| weight * value)
                    .sum();
                let lhs_b: Real = weight_b
                    .iter()
                    .zip(sphr.iter())
                    .map(|(weight, value)| weight * value)
                    .sum();
                let rhs_a: Real = cart_a
                    .iter()
                    .enumerate()
                    .map(|(idx, weight)| weight * cart[[idx / cart_cols, idx % cart_cols]])
                    .sum();
                let rhs_b: Real = cart_b
                    .iter()
                    .enumerate()
                    .map(|(idx, weight)| weight * cart[[idx / cart_cols, idx % cart_cols]])
                    .sum();

                assert!(
                    (lhs_a - rhs_a).abs() < 1.0e-12,
                    "lj={lj} li={li} block=a lhs={lhs_a} rhs={rhs_a}"
                );
                assert!(
                    (lhs_b - rhs_b).abs() < 1.0e-12,
                    "lj={lj} li={li} block=b lhs={lhs_b} rhs={rhs_b}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "[Fatal] Moments higher than g are not supported")]
    fn test_transform_h_moment_panics_with_fortran_message() {
        let cart = Array2::zeros((MLAO[4], MLAO[5]));
        let mut sphr = Array2::zeros((MSAO[4], MSAO[5]));
        transform0(4, 5, &cart, &mut sphr);
    }

    #[test]
    fn test_compute_overlap_returns_error_for_h_moment() {
        let structure = Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)])
            .expect("single atom structure");
        let basis = UnsupportedMomentBasis {
            cgto_h: Cgto {
                angular: 5,
                nprim: 1,
                exponents: vec![1.0],
                coefficients: vec![1.0],
                gamma: 0.0,
            },
        };

        let err = compute_overlap(&basis, &structure, None).expect_err("h moments should fail");
        match err {
            Error::InvalidInput(msg) => {
                assert!(msg.contains("[Fatal] Moments higher than g are not supported"));
                assert!(msg.contains("only up to g/l=4 is available"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn test_integral_screening() {
        // Test that integrals are correctly screened
        let alpha1: Real = 1.0;
        let alpha2: Real = 1.0;
        let cutoff: Real = 1e-10;

        // Close atoms should not be screened
        assert!(integral_screening(1.0, alpha1, alpha2, cutoff));

        // Distant atoms should be screened
        assert!(!integral_screening(1000.0, alpha1, alpha2, cutoff));
    }
}
