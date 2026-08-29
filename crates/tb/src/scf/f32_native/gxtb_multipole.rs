use crate::basis::r#type::Cgto;
use crate::error::{Error, Result};

pub(crate) const GXTB_MULTIPOLE_MAX_ANGULAR_F32: u32 = 3;
const GXTB_MULTIPOLE_MAX_CARTESIAN_VALUES_F32: usize = 100;
const SQRT_PI3_F32: f32 = 5.568_328;

#[rustfmt::skip]
const D_TRAFO_F32: [f32; 30] = [
     0.0,  0.0,  0.0,  1.732_050_8, 0.0, 0.0,
     0.0,  0.0,  0.0,  0.0, 0.0, 1.732_050_8,
    -0.5, -0.5,  1.0,  0.0, 0.0, 0.0,
     0.0,  0.0,  0.0,  0.0, 1.732_050_8, 0.0,
     0.866_025_4, -0.866_025_4, 0.0, 0.0, 0.0, 0.0,
];

#[rustfmt::skip]
const F_TRAFO_F32: [f32; 70] = [
    0.0, -0.790_569_4, 0.0, 2.371_708_2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.872_983_5,
    0.0, -0.612_372_46, 0.0, -0.612_372_46, 0.0, 0.0, 0.0, 0.0, 2.449_489_8, 0.0,
    0.0, 0.0, 1.0, 0.0, -1.5, 0.0, -1.5, 0.0, 0.0, 0.0,
    -0.612_372_46, 0.0, 0.0, 0.0, 0.0, -0.612_372_46, 0.0, 2.449_489_8, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.936_491_7, 0.0, -1.936_491_7, 0.0, 0.0, 0.0,
    0.790_569_4, 0.0, 0.0, 0.0, 0.0, -2.371_708_2, 0.0, 0.0, 0.0, 0.0,
];

/// One contracted Gaussian shell in primitive-normalized coefficient form.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbGaussianShellF32 {
    pub angular: u32,
    pub exponents: Vec<f32>,
    pub coefficients: Vec<f32>,
}

impl GxtbGaussianShellF32 {
    pub(crate) fn from_cgto(cgto: &Cgto) -> Result<Self> {
        if cgto.nprim == 0
            || cgto.exponents.len() < cgto.nprim
            || cgto.coefficients.len() < cgto.nprim
        {
            return Err(Error::InvalidInput(
                "native-f32 g-xTB Gaussian shell has inconsistent CGTO primitive data".to_string(),
            ));
        }
        Ok(Self {
            angular: u32::try_from(cgto.angular).map_err(|_| {
                Error::InvalidInput(
                    "native-f32 g-xTB Gaussian angular momentum exceeds u32".to_string(),
                )
            })?,
            exponents: cgto.exponents[..cgto.nprim]
                .iter()
                .map(|value| *value as f32)
                .collect(),
            coefficients: cgto.coefficients[..cgto.nprim]
                .iter()
                .map(|value| *value as f32)
                .collect(),
        })
    }
}

/// One directed shell pair. `row_shell` is the tblite `j` shell and
/// `col_shell` is the `i` shell whose center defines dipole/quadrupole origins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbMultipolePairF32 {
    pub row_shell: u32,
    pub col_shell: u32,
    pub displacement: [f32; 3],
    pub intcut: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct GxtbMultipoleValueF32 {
    pub overlap: f32,
    pub dipole: [f32; 3],
    /// Traceless Cartesian order `[xx, xy, xz, yy, yz, zz]`.
    pub quadrupole: [f32; 6],
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbMultipoleBlockF32 {
    pub row_angular: u32,
    pub col_angular: u32,
    pub values: Vec<GxtbMultipoleValueF32>,
}

#[inline]
pub(crate) fn gxtb_spherical_count_f32(angular: u32) -> usize {
    (2 * angular + 1) as usize
}

#[inline]
pub(crate) fn gxtb_cartesian_count_f32(angular: u32) -> usize {
    (((angular + 1) * (angular + 2)) / 2) as usize
}

pub(crate) fn validate_gxtb_multipole_inputs_f32(
    shells: &[GxtbGaussianShellF32],
    pairs: &[GxtbMultipolePairF32],
) -> Result<usize> {
    for (shell_index, shell) in shells.iter().enumerate() {
        if shell.angular > GXTB_MULTIPOLE_MAX_ANGULAR_F32
            || shell.exponents.is_empty()
            || shell.exponents.len() != shell.coefficients.len()
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB Gaussian shell {shell_index} has invalid dimensions or angular momentum"
            )));
        }
        if !shell
            .exponents
            .iter()
            .zip(&shell.coefficients)
            .all(|(&exponent, &coefficient)| {
                exponent.is_finite() && exponent > 0.0 && coefficient.is_finite()
            })
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB Gaussian shell {shell_index} contains invalid primitive data"
            )));
        }
    }

    let mut value_count = 0usize;
    for (pair_index, pair) in pairs.iter().enumerate() {
        let row = shells.get(pair.row_shell as usize).ok_or_else(|| {
            Error::InvalidInput(format!(
                "native-f32 g-xTB multipole pair {pair_index} row shell is out of range"
            ))
        })?;
        let col = shells.get(pair.col_shell as usize).ok_or_else(|| {
            Error::InvalidInput(format!(
                "native-f32 g-xTB multipole pair {pair_index} column shell is out of range"
            ))
        })?;
        if !pair.displacement.iter().all(|value| value.is_finite())
            || !pair.intcut.is_finite()
            || pair.intcut <= 0.0
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB multipole pair {pair_index} has invalid geometry or screening"
            )));
        }
        let cartesian_values = gxtb_cartesian_count_f32(row.angular)
            .checked_mul(gxtb_cartesian_count_f32(col.angular))
            .ok_or_else(|| {
                Error::InvalidInput(
                    "native-f32 g-xTB multipole Cartesian extent overflows usize".to_string(),
                )
            })?;
        if cartesian_values > GXTB_MULTIPOLE_MAX_CARTESIAN_VALUES_F32 {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB multipole pair {pair_index} exceeds the s/p/d/f Cartesian capacity"
            )));
        }
        value_count = value_count
            .checked_add(
                gxtb_spherical_count_f32(row.angular) * gxtb_spherical_count_f32(col.angular),
            )
            .ok_or_else(|| {
                Error::InvalidInput(
                    "native-f32 g-xTB multipole output extent overflows usize".to_string(),
                )
            })?;
    }
    Ok(value_count)
}

#[inline]
fn cartesian_exponents(angular: u32, index: usize) -> [u32; 3] {
    match angular {
        0 => [0, 0, 0],
        1 => [[0, 1, 0], [0, 0, 1], [1, 0, 0]][index],
        2 => [
            [2, 0, 0],
            [0, 2, 0],
            [0, 0, 2],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
        ][index],
        3 => [
            [3, 0, 0],
            [0, 3, 0],
            [0, 0, 3],
            [2, 1, 0],
            [2, 0, 1],
            [1, 2, 0],
            [0, 2, 1],
            [1, 0, 2],
            [0, 1, 2],
            [1, 1, 1],
        ][index],
        _ => unreachable!("validated s/p/d/f angular momentum"),
    }
}

#[inline]
fn transform_coefficient(angular: u32, spherical: usize, cartesian: usize) -> f32 {
    match angular {
        0 | 1 => {
            if spherical == cartesian {
                1.0
            } else {
                0.0
            }
        }
        2 => D_TRAFO_F32[spherical * 6 + cartesian],
        3 => F_TRAFO_F32[spherical * 10 + cartesian],
        _ => 0.0,
    }
}

#[inline]
fn binomial(degree: u32, index: u32) -> f32 {
    match (degree, index) {
        (0, 0) => 1.0,
        (1, 0 | 1) => 1.0,
        (2, 0 | 2) => 1.0,
        (2, 1) => 2.0,
        (3, 0 | 3) => 1.0,
        (3, 1 | 2) => 3.0,
        _ => 0.0,
    }
}

#[inline]
fn powi_small(value: f32, exponent: u32) -> f32 {
    match exponent {
        0 => 1.0,
        1 => value,
        2 => value * value,
        3 => value * value * value,
        _ => unreachable!("s/p/d/f shift exponent"),
    }
}

#[inline]
fn overlap_1d_f32(moment: usize, exponent_sum: f32) -> f32 {
    let half_inverse = 0.5 / exponent_sum;
    match moment {
        0 => 1.0,
        1 | 3 | 5 | 7 => 0.0,
        2 => half_inverse,
        4 => 3.0 * half_inverse * half_inverse,
        6 => 15.0 * half_inverse * half_inverse * half_inverse,
        8 => 105.0 * half_inverse.powi(4),
        _ => unreachable!("s/p/d/f overlap moment"),
    }
}

#[inline]
fn one_dim_moments(li: u32, lj: u32, rpi: f32, rpj: f32, exponent_sum: f32) -> [f32; 3] {
    let mut product = [0.0_f32; 7];
    for ki in 0..=li {
        let coefficient_i = binomial(li, ki) * powi_small(rpi, li - ki);
        for kj in 0..=lj {
            let coefficient_j = binomial(lj, kj) * powi_small(rpj, lj - kj);
            let index = (ki + kj) as usize;
            product[index] = coefficient_i.mul_add(coefficient_j, product[index]);
        }
    }
    let mut moments = [0.0_f32; 3];
    for (moment, &coefficient) in product.iter().enumerate().take((li + lj + 1) as usize) {
        moments[0] = coefficient.mul_add(overlap_1d_f32(moment, exponent_sum), moments[0]);
        moments[1] = coefficient.mul_add(overlap_1d_f32(moment + 1, exponent_sum), moments[1]);
        moments[2] = coefficient.mul_add(overlap_1d_f32(moment + 2, exponent_sum), moments[2]);
    }
    moments
}

#[inline]
fn add_cartesian_value(
    value: &mut [f32; 10],
    scale: f32,
    moments: [[f32; 3]; 3],
    product_center_from_i: [f32; 3],
) {
    let [mx, my, mz] = moments;
    let overlap = mx[0] * my[0] * mz[0];
    let mx1 = mx[1] * my[0] * mz[0];
    let my1 = mx[0] * my[1] * mz[0];
    let mz1 = mx[0] * my[0] * mz[1];
    let [px, py, pz] = product_center_from_i;
    let raw = [
        overlap,
        (mx[1] + px * mx[0]) * my[0] * mz[0],
        mx[0] * (my[1] + py * my[0]) * mz[0],
        mx[0] * my[0] * (mz[1] + pz * mz[0]),
        px * px * overlap + 2.0 * px * mx1 + mx[2] * my[0] * mz[0],
        px * py * overlap + px * my1 + py * mx1 + mx[1] * my[1] * mz[0],
        px * pz * overlap + px * mz1 + pz * mx1 + mx[1] * my[0] * mz[1],
        py * py * overlap + 2.0 * py * my1 + mx[0] * my[2] * mz[0],
        py * pz * overlap + py * mz1 + pz * my1 + mx[0] * my[1] * mz[1],
        pz * pz * overlap + 2.0 * pz * mz1 + mx[0] * my[0] * mz[2],
    ];
    for component in 0..10 {
        value[component] = scale.mul_add(raw[component], value[component]);
    }
}

/// Evaluate overlap, dipole, and quadrupole shell blocks in one native-f32 traversal.
pub(crate) fn gxtb_multipole_shell_pairs_f32(
    shells: &[GxtbGaussianShellF32],
    pairs: &[GxtbMultipolePairF32],
) -> Result<Vec<GxtbMultipoleBlockF32>> {
    validate_gxtb_multipole_inputs_f32(shells, pairs)?;
    pairs
        .iter()
        .enumerate()
        .map(|(pair_index, pair)| {
            let row_shell = &shells[pair.row_shell as usize];
            let col_shell = &shells[pair.col_shell as usize];
            let cart_rows = gxtb_cartesian_count_f32(row_shell.angular);
            let cart_cols = gxtb_cartesian_count_f32(col_shell.angular);
            let mut cartesian = vec![[0.0_f32; 10]; cart_rows * cart_cols];
            let r2 = pair.displacement.iter().map(|value| value * value).sum::<f32>();

            for (&ai, &ci) in col_shell.exponents.iter().zip(&col_shell.coefficients) {
                for (&aj, &cj) in row_shell.exponents.iter().zip(&row_shell.coefficients) {
                    let exponent_sum = ai + aj;
                    let inverse_sum = exponent_sum.recip();
                    let estimate = ai * aj * r2 * inverse_sum;
                    if estimate > pair.intcut {
                        continue;
                    }
                    let root_inverse = inverse_sum.sqrt();
                    let prefactor = (-estimate).exp()
                        * SQRT_PI3_F32
                        * root_inverse
                        * root_inverse
                        * root_inverse;
                    let product_center_from_i = [
                        -pair.displacement[0] * aj * inverse_sum,
                        -pair.displacement[1] * aj * inverse_sum,
                        -pair.displacement[2] * aj * inverse_sum,
                    ];
                    let product_center_from_j = [
                        pair.displacement[0] * ai * inverse_sum,
                        pair.displacement[1] * ai * inverse_sum,
                        pair.displacement[2] * ai * inverse_sum,
                    ];
                    let scale = ci * cj * prefactor;
                    for row in 0..cart_rows {
                        let lj = cartesian_exponents(row_shell.angular, row);
                        for col in 0..cart_cols {
                            let li = cartesian_exponents(col_shell.angular, col);
                            let moments = std::array::from_fn(|axis| {
                                one_dim_moments(
                                    li[axis],
                                    lj[axis],
                                    product_center_from_i[axis],
                                    product_center_from_j[axis],
                                    exponent_sum,
                                )
                            });
                            add_cartesian_value(
                                &mut cartesian[row * cart_cols + col],
                                scale,
                                moments,
                                product_center_from_i,
                            );
                        }
                    }
                }
            }

            let rows = gxtb_spherical_count_f32(row_shell.angular);
            let cols = gxtb_spherical_count_f32(col_shell.angular);
            let mut values = vec![GxtbMultipoleValueF32::default(); rows * cols];
            for row in 0..rows {
                for col in 0..cols {
                    let mut transformed = [0.0_f32; 10];
                    for cart_row in 0..cart_rows {
                        let row_scale =
                            transform_coefficient(row_shell.angular, row, cart_row);
                        if row_scale == 0.0 {
                            continue;
                        }
                        for cart_col in 0..cart_cols {
                            let scale = row_scale
                                * transform_coefficient(col_shell.angular, col, cart_col);
                            if scale == 0.0 {
                                continue;
                            }
                            let source = cartesian[cart_row * cart_cols + cart_col];
                            for component in 0..10 {
                                transformed[component] =
                                    scale.mul_add(source[component], transformed[component]);
                            }
                        }
                    }
                    let trace = 0.5 * (transformed[4] + transformed[7] + transformed[9]);
                    let value = GxtbMultipoleValueF32 {
                        overlap: transformed[0],
                        dipole: [transformed[1], transformed[2], transformed[3]],
                        quadrupole: [
                            1.5 * transformed[4] - trace,
                            1.5 * transformed[5],
                            1.5 * transformed[6],
                            1.5 * transformed[7] - trace,
                            1.5 * transformed[8],
                            1.5 * transformed[9] - trace,
                        ],
                    };
                    if !value
                        .dipole
                        .iter()
                        .chain(value.quadrupole.iter())
                        .chain(std::iter::once(&value.overlap))
                        .all(|entry| entry.is_finite())
                    {
                        return Err(Error::Numerical(format!(
                            "native-f32 g-xTB multipole pair {pair_index} produced a non-finite value"
                        )));
                    }
                    values[row * cols + col] = value;
                }
            }
            Ok(GxtbMultipoleBlockF32 {
                row_angular: row_shell.angular,
                col_angular: col_shell.angular,
                values,
            })
        })
        .collect()
}
