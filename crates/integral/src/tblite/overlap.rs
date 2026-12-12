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

use super::recurrence::form_product_gxtb_ordered;
pub use super::recurrence::{form_product, horizontal_shift, overlap_1d};
use super::{Cgto, Real};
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
) -> Result<(), String> {
    if angular > 4 {
        return Err(format!(
            "spherical coefficient transforms above g are not supported, got l={angular}"
        ));
    }
    let expected_spherical = MSAO[angular];
    let expected_cartesian = MLAO[angular];
    if spherical.len() != expected_spherical || cartesian.len() != expected_cartesian {
        return Err(format!(
            "coefficient transform for l={angular} needs {expected_spherical} spherical and {expected_cartesian} Cartesian values, got {} and {}",
            spherical.len(),
            cartesian.len()
        ));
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
) -> Result<(), String> {
    if angular > 4 {
        return Err(format!(
            "solid harmonics above g are not supported, got l={angular}"
        ));
    }
    let spherical_count = MSAO[angular];
    if output.len() != spherical_count {
        return Err(format!(
            "solid-harmonic output has {} values, expected {spherical_count} for l={angular}",
            output.len()
        ));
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

/// Return the same Cartesian columns and spherical rows used by AO field evaluation.
pub fn solid_harmonic_transform(angular: usize) -> Result<(Vec<[u32; 3]>, Vec<Real>), String> {
    if angular > 4 {
        return Err("solid harmonic transform supports s through g".into());
    }
    let n = MLAO[angular];
    let powers = (LMAP[angular]..LMAP[angular] + n)
        .map(|i| [LX[0][i] as u32, LX[1][i] as u32, LX[2][i] as u32])
        .collect();
    let rows = if let Some((matrix, _, _)) = trafo_matrix(angular) {
        matrix.to_vec()
    } else {
        (0..n * n)
            .map(|i| if i / n == i % n { 1.0 } else { 0.0 })
            .collect()
    };
    Ok((powers, rows))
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
) -> Result<(), String> {
    if angular > 4 {
        return Err(format!(
            "solid harmonics above g are not supported, got l={angular}"
        ));
    }
    let spherical_count = MSAO[angular];
    if output.len() != spherical_count
        || gx_out.len() != spherical_count
        || gy_out.len() != spherical_count
        || gz_out.len() != spherical_count
    {
        return Err(format!(
            "solid-harmonic gradient outputs must have {spherical_count} values for l={angular}",
        ));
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

pub const TRAFO_MOMENT_LIMIT: usize = 4;
pub const TRAFO_UNSUPPORTED_MSG: &str = "[Fatal] Moments higher than g are not supported";

#[inline]
pub fn is_supported_trafo_moment(l: usize) -> bool {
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
) -> Result<(Array2<Real>, [Array2<Real>; 3], Array2<Real>), String> {
    if derivative_cgto_i.angular != cgto_i.angular
        || derivative_cgto_i.nprim != cgto_i.nprim
        || derivative_cgto_i.exponents != cgto_i.exponents
        || derivative_cgto_i.coefficients.len() != cgto_i.coefficients.len()
    {
        return Err(
            "fused overlap derivative needs identical right-hand primitive exponents and angular momentum"
                .to_string());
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
) -> Result<([Real; 3], Real), String> {
    if derivative_cgto_i.angular != cgto_i.angular
        || derivative_cgto_i.nprim != cgto_i.nprim
        || derivative_cgto_i.exponents != cgto_i.exponents
        || derivative_cgto_i.coefficients.len() != cgto_i.coefficients.len()
    {
        return Err("direct overlap derivative contraction needs identical right-hand primitive exponents and angular momentum"
                .to_string());
    }
    if !is_supported_trafo_moment(cgto_j.angular) || !is_supported_trafo_moment(cgto_i.angular) {
        return Err(format!(
            "direct overlap derivative contraction supports moments through g, got l_j={} l_i={}",
            cgto_j.angular, cgto_i.angular
        ));
    }

    let spherical_count = MSAO[cgto_j.angular] * MSAO[cgto_i.angular];
    if spherical_weights.len() != spherical_count {
        return Err(format!(
            "direct overlap derivative contraction needs {spherical_count} spherical weights, got {}",
            spherical_weights.len()
        ));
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
    // Every primitive pair rewrites each entry it reads.
    let mut v1d_table = [[[0.0; MAXL + 1]; MAXL + 1]; 3];
    let mut g1d_table = [[[0.0; MAXL + 1]; MAXL + 1]; 3];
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

            // The 1D factors depend only on (axis, l_j, l_i); tabulate them
            // once per primitive pair instead of once per Cartesian pair.
            for k in 0..3 {
                overlap_axis::<true>(
                    rpj[k], rpi[k], cgto_i.exponents[ip], cgto_j.angular, cgto_i.angular, &s1d,
                    |j, i, v, g| {
                        v1d_table[k][j][i] = v;
                        g1d_table[k][j][i] = g;
                    },
                );
            }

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
                    let v1d = [
                        v1d_table[0][lj[0]][li[0]],
                        v1d_table[1][lj[1]][li[1]],
                        v1d_table[2][lj[2]][li[2]],
                    ];
                    let g1d = [
                        g1d_table[0][lj[0]][li[0]],
                        g1d_table[1][lj[1]][li[1]],
                        g1d_table[2][lj[2]][li[2]],
                    ];
                    let value = v1d[0] * v1d[1] * v1d[2];
                    let gradient = [
                        g1d[0] * v1d[1] * v1d[2],
                        v1d[0] * g1d[1] * v1d[2],
                        v1d[0] * v1d[1] * g1d[2],
                    ];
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

// Gaussian integration removes every odd power, including the degree-five
// term where the two product conventions differ. Keep the even sums in the
// order of form_product for both the overlap and the center derivative.
#[inline]
fn even_overlap(a: &[Real; MAXL + 1], b: &[Real; MAXL + 1], degree: usize, m: &[Real]) -> Real {
    let mut value = a[0] * b[0];
    if degree >= 2 {
        value += m[2] * (a[0] * b[2] + a[2] * b[0] + a[1] * b[1]);
    }
    if degree >= 4 {
        let fourth = a[0] * b[4] + a[4] * b[0] + (a[1] * b[3] + a[3] * b[1]) + a[2] * b[2];
        value += m[4] * fourth;
    }
    if degree >= 6 {
        value += m[6] * (a[2] * b[4] + a[4] * b[2] + a[3] * b[3]);
    }
    if degree >= 8 {
        value += m[8] * (a[4] * b[4]);
    }
    value
}

// Each shifted polynomial depends on one center only. Reuse it across all
// powers of the other center. The derivative uses 2 ai x^(i+1) - i x^(i-1).
#[inline]
fn overlap_axis<const GRADIENT: bool>(
    rpj: Real, rpi: Real, ai: Real, lj: usize, li: usize, moments: &[Real],
    mut write: impl FnMut(usize, usize, Real, Real),
) {
    let mut left = [[0.0; MAXL + 1]; MAXL + 1];
    for (j, b) in left.iter_mut().enumerate().take(lj + 1) {
        b[j] = 1.0;
        horizontal_shift(rpj, j, b);
    }
    for i in 0..=li {
        let mut a = [0.0; MAXL + 1];
        a[i] = 1.0;
        horizontal_shift(rpi, i, &mut a);
        let mut derivative = [0.0; MAXL + 1];
        if GRADIENT {
            derivative[i + 1] = 2.0 * ai;
            if i > 0 {
                derivative[i - 1] = -(i as Real);
                horizontal_shift(rpi, i - 1, &mut derivative);
            }
            horizontal_shift(rpi, i + 1, &mut derivative);
        }
        for (j, b) in left.iter().enumerate().take(lj + 1) {
            let value = even_overlap(&a, b, i + j, moments);
            let gradient = if GRADIENT {
                even_overlap(&derivative, b, i + j + 1, moments)
            } else {
                0.0
            };
            write(j, i, value, gradient);
        }
    }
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
) -> Result<(Array2<Real>, Array2<Real>), String> {
    if derivative_cgto_j.angular != cgto_j.angular
        || derivative_cgto_j.nprim != cgto_j.nprim
        || derivative_cgto_j.exponents != cgto_j.exponents
        || derivative_cgto_j.coefficients.len() != cgto_j.coefficients.len()
        || derivative_cgto_i.angular != cgto_i.angular
        || derivative_cgto_i.nprim != cgto_i.nprim
        || derivative_cgto_i.exponents != cgto_i.exponents
        || derivative_cgto_i.coefficients.len() != cgto_i.coefficients.len()
    {
        return Err("paired overlap coefficient derivatives need identical primitive exponents and angular momenta"
                .to_string());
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
) -> Result<(Array2<Real>, [Array2<Real>; 3], Array2<Real>, Array2<Real>), String> {
    if derivative_cgto_j.angular != cgto_j.angular
        || derivative_cgto_j.nprim != cgto_j.nprim
        || derivative_cgto_j.exponents != cgto_j.exponents
        || derivative_cgto_j.coefficients.len() != cgto_j.coefficients.len()
        || derivative_cgto_i.angular != cgto_i.angular
        || derivative_cgto_i.nprim != cgto_i.nprim
        || derivative_cgto_i.exponents != cgto_i.exponents
        || derivative_cgto_i.coefficients.len() != cgto_i.coefficients.len()
    {
        return Err("fused released overlap derivatives need identical primitive exponents and angular momenta"
                .to_string());
    }
    if cgto_i.angular > 3 || cgto_j.angular > 3 {
        return Err(format!(
            "released g-xTB fused overlap derivatives support s/p/d/f shells, got l_j={} l_i={}",
            cgto_j.angular, cgto_i.angular
        ));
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
    // The angular limit above includes s through f.
    let mut factors = [[[(0.0, 0.0); 4]; 4]; 3];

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

            // All components with the same powers share the same axial factors.
            for k in 0..3 {
                overlap_axis::<true>(
                    rpj[k], rpi[k], ai, cgto_j.angular, cgto_i.angular, &s1d,
                    |j, i, v, g| factors[k][j][i] = (v, g),
                );
            }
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
                    let (x, dx) = factors[0][lj[0]][li[0]];
                    let (y, dy) = factors[1][lj[1]][li[1]];
                    let (z, dz) = factors[2][lj[2]][li[2]];
                    let ordered_contraction_value = x * y * z;
                    let gradient = [dx * y * z, x * dy * z, x * y * dz];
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
    let mut s3d = Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular]));
    accumulate_cartesian(cgto_j, cgto_i, r2, vec, intcut, &mut s3d);
    s3d
}

/// Reuse Cartesian storage for consecutive shell pairs. The transform reads
/// only the active rectangle and writes the complete spherical block.
pub fn overlap_cgto_into(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    cart: &mut Array2<Real>,
    output: &mut [Real],
) {
    let (j, i) = (cgto_j.angular, cgto_i.angular);
    assert_eq!(output.len(), MSAO[j] * MSAO[i]);
    let (rows, cols) = (MLAO[j], MLAO[i]);
    if cart.nrows() < rows || cart.ncols() < cols {
        *cart = Array2::zeros((rows.max(cart.nrows()), cols.max(cart.ncols())));
    } else {
        cart.fill(0.0);
    }
    accumulate_cartesian(cgto_j, cgto_i, r2, vec, intcut, cart);
    transform0_row_major_into(j, i, cart, output);
}

fn accumulate_cartesian(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    s3d: &mut Array2<Real>,
) {
    // Every primitive pair rewrites each entry it reads.
    let mut v1d_table = [[[0.0; MAXL + 1]; MAXL + 1]; 3];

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

            // The 1D factors of `overlap_3d` depend only on (axis, l_j, l_i);
            // tabulate them once per primitive pair.
            for (k, table) in v1d_table.iter_mut().enumerate() {
                overlap_axis::<false>(
                    rpj[k], rpi[k], 0.0, cgto_j.angular, cgto_i.angular, &s1d,
                    |j, i, v, _| table[j][i] = v,
                );
            }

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
                    let val = v1d_table[0][lj[0]][li[0]]
                        * v1d_table[1][lj[1]][li[1]]
                        * v1d_table[2][lj[2]][li[2]];
                    s3d[[mlj, mli]] += cc * val;
                }
            }
        }
    }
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
pub fn transform0_ceh_layout(lj: usize, li: usize, cart: &Array2<Real>, sphr: &mut Array2<Real>) {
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

pub fn transform0_row_major_into(lj: usize, li: usize, cart: &Array2<Real>, sphr: &mut [Real]) {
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

/// Compute the first spherical self-overlap and its charge derivative.
/// At one center all shifts vanish. Only the powers in the first harmonic
/// contribute. Preserve the primitive and transformation order of transform0.
pub fn shell_norm_and_derivative(
    shell: &Cgto,
    derivative: &[Real],
) -> (Real, Real) {
    let angular = shell.angular;
    assert!(is_supported_trafo_moment(angular));
    assert_eq!(shell.nprim, derivative.len());
    let mut norm = 0.0;
    let mut change = 0.0;
    for_each_trafo_term(angular, 0, |j, tj| {
        let mut sum = 0.0;
        let mut grad = 0.0;
        for_each_trafo_term(angular, 0, |i, ti| {
            let powers: [usize; 3] = std::array::from_fn(|axis| {
                LX[axis][LMAP[angular] + i] + LX[axis][LMAP[angular] + j]
            });
            if powers.iter().any(|l| l % 2 != 0) {
                return;
            }
            let mut value = 0.0;
            let mut response = 0.0;
            for p in 0..shell.nprim {
                for (q, &dc) in derivative.iter().enumerate() {
                    let alpha = shell.exponents[p] + shell.exponents[q];
                    let prefactor = SQRT_PI3 * (1.0 / alpha).sqrt().powi(3);
                    let [x, y, z] = powers.map(|l| overlap_1d(l, alpha));
                    let moment = x * y * z;
                    let c = shell.coefficients[p];
                    value += (c * shell.coefficients[q] * prefactor) * moment;
                    response += (c * dc * prefactor) * moment;
                }
            }
            sum += value * ti;
            grad += response * ti;
        });
        norm += tj * sum;
        change += tj * grad;
    });
    (norm, 2.0 * change)
}

/// Back-transform two row-major spherical AO-pair weight blocks into Cartesian AO-pair weights.
///
/// If the forward transform is `S = T_j C T_i^T`, this computes the exact
/// dual weights `W_cart = T_j^T W_sph T_i` for direct Cartesian contraction.
pub fn transform0_back_row_major_pair_into(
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
