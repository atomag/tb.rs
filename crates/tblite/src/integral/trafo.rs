//! Transformation from cartesian to spherical harmonic basis functions
//!
//! Reference: tblite/src/tblite/integral/trafo.f90
//!
//! Implementation of transformations from cartesian to spherical harmonic basis functions
//!
//! Spherical harmonics use standard ordering, *i.e.* [-l, ..., 0, ..., l].

use mctc::env::Real;
use ndarray::{Array2, Array3, Array4};

/// Square root of 3
const S3: Real = 1.732_050_807_568_877_2;
/// sqrt(3) / 4
const S3_4: Real = 0.433_012_701_892_219_3;

/// D-trafo (l=2): 5 spherical × 6 cartesian
/// Rows: m = [-2, -1, 0, 1, 2], Columns: [xx, yy, zz, xy, xz, yz]
const D_TRAFO: [[Real; 6]; 5] = [
    [0.0, 0.0, -0.5, 0.0, S3_4, 0.0],  // -2
    [0.0, 0.0, -0.5, 0.0, -S3_4, 0.0], // -1
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],    // 0
    [S3, 0.0, 0.0, 0.0, 0.0, 0.0],     // 1
    [0.0, S3, 0.0, 0.0, 0.0, 0.0],     // 2
];

/// 3/2
const D32: Real = 1.5;
/// sqrt(3/8)
const S3_8: Real = 0.612_372_435_695_794_5;
/// sqrt(5/8)
const S5_8: Real = 0.790_569_415_042_094_9;
/// sqrt(6)
const S6: Real = 2.449_489_742_783_178;
/// sqrt(15)
const S15: Real = 3.872_983_346_207_417;
/// sqrt(15/4)
const S15_4: Real = 1.936_491_673_103_708_5;
/// sqrt(45)
const S45: Real = 6.708_203_932_499_369;
/// sqrt(45/8)
const S45_8: Real = 2.371_708_245_126_284_5;

/// F-trafo (l=3): 7 spherical × 10 cartesian
/// Rows: m = [-3, -2, -1, 0, 1, 2, 3]
/// Columns: [xxx, yyy, zzz, xxy, xxz, xyy, yyz, xzz, yzz, xyz]
const F_TRAFO: [[Real; 10]; 7] = [
    [0.0, 0.0, 0.0, 0.0, -S3_8, 0.0, S5_8, 0.0, 0.0, 0.0], // -3
    [-S5_8, 0.0, -S3_8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // -2
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],    // -1
    [S45_8, 0.0, 0.0, -D32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // 0
    [0.0, 0.0, 0.0, 0.0, -S3_8, 0.0, 0.0, 0.0, -S45_8, 0.0], // 1
    [0.0, 0.0, 0.0, 0.0, S15_4, 0.0, -S15_4, 0.0, 0.0, 0.0], // 2
    [0.0, S15, 0.0, 0.0, 0.0, 0.0, 0.0, S6, 0.0, 0.0],     // 3
];

/// 3/8
const D38: Real = 0.375;
/// 3/4
const D34: Real = 0.75;
/// sqrt(5/16)
const S5_16: Real = 0.559_016_994_374_947_5;
/// sqrt(10)
const S10: Real = 3.162_277_660_168_379_5;
/// sqrt(10/8)
const S10_8: Real = 1.118_033_988_749_895;
/// sqrt(35/4)
const S35_4: Real = 2.958_039_891_549_808;
/// sqrt(35/8)
const S35_8: Real = 2.091_650_066_335_189;
/// sqrt(35/64)
const S35_64: Real = 0.739_509_972_887_452;
/// sqrt(45/4)
const S45_4: Real = 3.354_101_966_249_684_7;
/// sqrt(315/8)
const S315_8: Real = 6.274_950_199_005_566;
/// sqrt(315/16)
const S315_16: Real = 4.437_059_837_324_712;

/// G-trafo (l=4): 9 spherical × 15 cartesian
/// Rows: m = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
/// Columns: [xxxx, yyyy, zzzz, xxxy, xxxz, xyyy, yyyz, xzzz, yzzz, xxyy, xxzz, yyzz, xxyz,
/// xyyz, xyzz]
const G_TRAFO: [[Real; 15]; 9] = [
    // m=-4
    [
        0.0, 0.0, 0.0, 0.0, D38, 0.0, -S5_16, 0.0, S35_64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    // m=-3
    [
        0.0, 0.0, 0.0, 0.0, D38, 0.0, S5_16, 0.0, S35_64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    // m=-2
    [
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, D34, -3.0, -3.0, 0.0, 0.0, 0.0,
    ],
    // m=-1
    [
        S35_4, 0.0, 0.0, -S10_8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -S45_8, 0.0, 0.0,
    ],
    // m=0
    [
        0.0, 0.0, 0.0, 0.0, 0.0, -S45_8, 0.0, S35_8, 0.0, 0.0, S45_4, -S45_4, 0.0, 0.0, 0.0,
    ],
    // m=1
    [
        S35_64, S35_64, 0.0, 0.0, 0.0, -S10_8, 0.0, S10, 0.0, -S315_16, 0.0, 0.0, S35_8, 0.0, 0.0,
    ],
    // m=2
    [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -S45_8, 0.0,
    ],
    // m=3
    [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -S315_8,
    ],
    // m=4
    [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, S45,
    ],
];

/// Upper limit for transformation moments
const TRAFO_MOMENT_LIMIT: usize = 4;

/// Error message for unsupported moments
const TRAFO_UNSUPPORTED_MSG: &str = "[Fatal] Moments higher than g are not supported";

/// Check if the moment is supported
#[inline]
fn is_supported_trafo_moment(l: usize) -> bool {
    l <= TRAFO_MOMENT_LIMIT
}

/// Panic with unsupported moment message
#[inline]
fn panic_unsupported_trafo_moment() -> ! {
    panic!("{}", TRAFO_UNSUPPORTED_MSG)
}

/// Transform cartesian integrals to spherical harmonics
///
/// # Arguments
/// * `lj` - Angular momentum of shell j
/// * `li` - Angular momentum of shell i
/// * `cart` - Cartesian integrals [cart_j, cart_i]
/// * `sphr` - Spherical harmonics [sph_j, sph_i]
pub fn transform0(lj: usize, li: usize, cart: &Array2<Real>, sphr: &mut Array2<Real>) {
    if !is_supported_trafo_moment(li) || !is_supported_trafo_moment(lj) {
        panic_unsupported_trafo_moment();
    }

    match li {
        0 | 1 => match lj {
            0 | 1 => {
                // sphr = cart (identity)
                *sphr = cart.clone();
            }
            2 => {
                // D-transform on j (li = s/p case)
                for j in 0..6 {
                    sphr[[0, j]] = S3 * cart[[3, j]]; // m=-2: s3 * xy
                    sphr[[1, j]] = S3 * cart[[5, j]]; // m=-1: s3 * yz
                    sphr[[2, j]] = cart[[2, j]] - 0.5 * (cart[[0, j]] + cart[[1, j]]); // m=0
                    sphr[[3, j]] = S3 * cart[[4, j]]; // m=1: s3 * xz
                    sphr[[4, j]] = S3_4 * (cart[[0, j]] - cart[[1, j]]); // m=2
                }
            }
            3 => {
                // sphr = matmul(ftrafo, cart)
                for j in 0..10 {
                    for i in 0..7 {
                        let mut sum = 0.0;
                        for ic in 0..10 {
                            sum += F_TRAFO[i][ic] * cart[[ic, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            4 => {
                // sphr = matmul(gtrafo, cart)
                for j in 0..15 {
                    for i in 0..9 {
                        let mut sum = 0.0;
                        for ic in 0..15 {
                            sum += G_TRAFO[i][ic] * cart[[ic, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            _ => panic_unsupported_trafo_moment(),
        },
        2 => match lj {
            0 | 1 => {
                // D-transform on i (lj = s/p case)
                for i in 0..6 {
                    sphr[[i, 0]] = S3 * cart[[i, 3]]; // m=-2: s3 * xy
                    sphr[[i, 1]] = S3 * cart[[i, 5]]; // m=-1: s3 * yz
                    sphr[[i, 2]] = cart[[i, 2]] - 0.5 * (cart[[i, 0]] + cart[[i, 1]]); // m=0
                    sphr[[i, 3]] = S3 * cart[[i, 4]]; // m=1: s3 * xz
                    sphr[[i, 4]] = S3_4 * (cart[[i, 0]] - cart[[i, 1]]); // m=2
                }
            }
            2 => {
                // li=2, lj=2 case: special optimized calculation
                // sphr = D @ cart @ D^T (full double transform)

                // sphr(3, 3) = cart(3,3) - 0.5*(cart(3,1)+cart(3,2)+cart(1,3)+cart(2,3)) +
                // 0.25*(...)
                sphr[[2, 2]] = cart[[2, 2]]
                    - 0.5 * (cart[[2, 0]] + cart[[2, 1]] + cart[[0, 2]] + cart[[1, 2]])
                    + 0.25 * (cart[[0, 0]] + cart[[0, 1]] + cart[[1, 0]] + cart[[1, 1]]);

                // sphr([4,2,1], 3) = s3 * cart([5,6,4], 3) - s3_4 * (cart([5,6,4], 1) +
                // cart([5,6,4], 2))
                sphr[[4, 2]] = S3 * cart[[5, 2]] - S3_4 * (cart[[5, 0]] + cart[[5, 1]]);
                sphr[[1, 2]] = S3 * cart[[6, 2]] - S3_4 * (cart[[6, 0]] + cart[[6, 1]]);
                sphr[[0, 2]] = S3 * cart[[4, 2]] - S3_4 * (cart[[4, 0]] + cart[[4, 1]]);

                // sphr(5, 3) = s3_4*(cart(1,3)-cart(2,3)) - s3*0.25*(...)
                sphr[[3, 2]] = S3_4 * (cart[[0, 2]] - cart[[1, 2]])
                    - S3 * 0.25 * (cart[[0, 0]] - cart[[1, 0]] + cart[[0, 1]] - cart[[1, 1]]);

                // sphr(3, 4) = s3*cart(3,5) - s3_4*(cart(1,5)+cart(2,5))
                sphr[[2, 3]] = S3 * cart[[2, 5]] - S3_4 * (cart[[0, 5]] + cart[[1, 5]]);

                // sphr([4,2,1], 4) = 3 * cart([5,6,4], 5)
                sphr[[4, 3]] = 3.0 * cart[[5, 5]];
                sphr[[1, 3]] = 3.0 * cart[[6, 5]];
                sphr[[0, 3]] = 3.0 * cart[[4, 5]];

                // sphr(5, 4) = 1.5 * (cart(1,5)-cart(2,5))
                sphr[[3, 3]] = 1.5 * (cart[[0, 5]] - cart[[1, 5]]);

                // sphr(3, 2) = s3*cart(3,6) - s3_4*(cart(1,6)+cart(2,6))
                sphr[[2, 1]] = S3 * cart[[2, 6]] - S3_4 * (cart[[0, 6]] + cart[[1, 6]]);

                // sphr([4,2,1], 2) = 3 * cart([5,6,4], 6)
                sphr[[4, 1]] = 3.0 * cart[[5, 6]];
                sphr[[1, 1]] = 3.0 * cart[[6, 6]];
                sphr[[0, 1]] = 3.0 * cart[[4, 6]];

                // sphr(5, 2) = 1.5 * (cart(1,6)-cart(2,6))
                sphr[[3, 1]] = 1.5 * (cart[[0, 6]] - cart[[1, 6]]);

                // sphr(3, 5) = s3_4*(cart(3,1)-cart(3,2)) - s3*0.25*(...)
                sphr[[2, 4]] = S3_4 * (cart[[2, 0]] - cart[[2, 1]])
                    - S3 * 0.25 * (cart[[0, 0]] - cart[[0, 1]] + cart[[1, 0]] - cart[[1, 1]]);

                // sphr([4,2,1], 5) = 1.5 * (cart([5,6,4], 1) - cart([5,6,4], 2))
                sphr[[4, 4]] = 1.5 * (cart[[5, 0]] - cart[[5, 1]]);
                sphr[[1, 4]] = 1.5 * (cart[[6, 0]] - cart[[6, 1]]);
                sphr[[0, 4]] = 1.5 * (cart[[4, 0]] - cart[[4, 1]]);

                // sphr(5, 5) = 0.75 * (cart(1,1)-cart(2,1)-cart(1,2)+cart(2,2))
                sphr[[3, 4]] = 0.75 * (cart[[0, 0]] - cart[[1, 0]] - cart[[0, 1]] + cart[[1, 1]]);

                // sphr(3, 1) = s3*cart(3,4) - s3_4*(cart(1,4)+cart(2,4))
                sphr[[2, 0]] = S3 * cart[[2, 4]] - S3_4 * (cart[[0, 4]] + cart[[1, 4]]);

                // sphr([4,2,1], 1) = 3 * cart([5,6,4], 4)
                sphr[[4, 0]] = 3.0 * cart[[5, 4]];
                sphr[[1, 0]] = 3.0 * cart[[6, 4]];
                sphr[[0, 0]] = 3.0 * cart[[4, 4]];

                // sphr(5, 1) = 1.5 * (cart(1,4)-cart(2,4))
                sphr[[3, 0]] = 1.5 * (cart[[0, 4]] - cart[[1, 4]]);
            }
            3 => {
                // sphr = matmul(ftrafo, matmul(cart, transpose(dtrafo)))
                let mut temp = Array2::<Real>::zeros((10, 5));
                // temp = cart @ D^T
                for i in 0..6 {
                    for j in 0..5 {
                        let mut sum = 0.0;
                        for k in 0..10 {
                            sum += cart[[i, k]] * D_TRAFO[j][k];
                        }
                        temp[[i, j]] = sum;
                    }
                }
                // sphr = F @ temp
                for i in 0..7 {
                    for j in 0..5 {
                        let mut sum = 0.0;
                        for k in 0..10 {
                            sum += F_TRAFO[i][k] * temp[[k, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            4 => {
                // sphr = matmul(gtrafo, matmul(cart, transpose(dtrafo)))
                let mut temp = Array2::<Real>::zeros((15, 5));
                for i in 0..6 {
                    for j in 0..5 {
                        let mut sum = 0.0;
                        for k in 0..15 {
                            sum += cart[[i, k]] * D_TRAFO[j][k];
                        }
                        temp[[i, j]] = sum;
                    }
                }
                for i in 0..9 {
                    for j in 0..5 {
                        let mut sum = 0.0;
                        for k in 0..15 {
                            sum += G_TRAFO[i][k] * temp[[k, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            _ => panic_unsupported_trafo_moment(),
        },
        3 => match lj {
            0 | 1 => {
                // sphr = matmul(cart, transpose(ftrafo))
                for i in 0..6 {
                    for j in 0..7 {
                        let mut sum = 0.0;
                        for k in 0..10 {
                            sum += cart[[i, k]] * F_TRAFO[j][k];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            2 => {
                // sphr = matmul(dtrafo, matmul(cart, transpose(ftrafo)))
                let mut temp = Array2::<Real>::zeros((6, 7));
                for i in 0..6 {
                    for j in 0..7 {
                        let mut sum = 0.0;
                        for k in 0..10 {
                            sum += cart[[i, k]] * F_TRAFO[j][k];
                        }
                        temp[[i, j]] = sum;
                    }
                }
                for i in 0..5 {
                    for j in 0..7 {
                        let mut sum = 0.0;
                        for k in 0..6 {
                            sum += D_TRAFO[i][k] * temp[[k, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            3 => {
                // sphr = matmul(ftrafo, matmul(cart, transpose(ftrafo)))
                let mut temp = Array2::<Real>::zeros((10, 7));
                for i in 0..6 {
                    for j in 0..7 {
                        let mut sum = 0.0;
                        for k in 0..10 {
                            sum += cart[[i, k]] * F_TRAFO[j][k];
                        }
                        temp[[i, j]] = sum;
                    }
                }
                for i in 0..7 {
                    for j in 0..7 {
                        let mut sum = 0.0;
                        for k in 0..10 {
                            sum += F_TRAFO[i][k] * temp[[k, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            4 => {
                // sphr = matmul(gtrafo, matmul(cart, transpose(ftrafo)))
                let mut temp = Array2::<Real>::zeros((15, 7));
                for i in 0..6 {
                    for j in 0..7 {
                        let mut sum = 0.0;
                        for k in 0..10 {
                            sum += cart[[i, k]] * F_TRAFO[j][k];
                        }
                        temp[[i, j]] = sum;
                    }
                }
                for i in 0..9 {
                    for j in 0..7 {
                        let mut sum = 0.0;
                        for k in 0..15 {
                            sum += G_TRAFO[i][k] * temp[[k, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            _ => panic_unsupported_trafo_moment(),
        },
        4 => match lj {
            0 | 1 => {
                // sphr = matmul(cart, transpose(gtrafo))
                for i in 0..6 {
                    for j in 0..9 {
                        let mut sum = 0.0;
                        for k in 0..15 {
                            sum += cart[[i, k]] * G_TRAFO[j][k];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            2 => {
                // sphr = matmul(dtrafo, matmul(cart, transpose(gtrafo)))
                let mut temp = Array2::<Real>::zeros((6, 9));
                for i in 0..6 {
                    for j in 0..9 {
                        let mut sum = 0.0;
                        for k in 0..15 {
                            sum += cart[[i, k]] * G_TRAFO[j][k];
                        }
                        temp[[i, j]] = sum;
                    }
                }
                for i in 0..5 {
                    for j in 0..9 {
                        let mut sum = 0.0;
                        for k in 0..6 {
                            sum += D_TRAFO[i][k] * temp[[k, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            3 => {
                // sphr = matmul(ftrafo, matmul(cart, transpose(gtrafo)))
                let mut temp = Array2::<Real>::zeros((10, 9));
                for i in 0..6 {
                    for j in 0..9 {
                        let mut sum = 0.0;
                        for k in 0..15 {
                            sum += cart[[i, k]] * G_TRAFO[j][k];
                        }
                        temp[[i, j]] = sum;
                    }
                }
                for i in 0..7 {
                    for j in 0..9 {
                        let mut sum = 0.0;
                        for k in 0..10 {
                            sum += F_TRAFO[i][k] * temp[[k, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            4 => {
                // sphr = matmul(gtrafo, matmul(cart, transpose(gtrafo)))
                let mut temp = Array2::<Real>::zeros((15, 9));
                for i in 0..6 {
                    for j in 0..9 {
                        let mut sum = 0.0;
                        for k in 0..15 {
                            sum += cart[[i, k]] * G_TRAFO[j][k];
                        }
                        temp[[i, j]] = sum;
                    }
                }
                for i in 0..9 {
                    for j in 0..9 {
                        let mut sum = 0.0;
                        for k in 0..15 {
                            sum += G_TRAFO[i][k] * temp[[k, j]];
                        }
                        sphr[[i, j]] = sum;
                    }
                }
            }
            _ => panic_unsupported_trafo_moment(),
        },
        _ => panic_unsupported_trafo_moment(),
    }
}

/// Transform a 3D array: apply transform0 along the first axis
///
/// # Arguments
/// * `lj` - Angular momentum of shell j
/// * `li` - Angular momentum of shell i
/// * `cart` - Cartesian integrals [k, cart_j, cart_i]
/// * `sphr` - Spherical harmonics [k, sph_j, sph_i]
pub fn transform1(lj: usize, li: usize, cart: &Array3<Real>, sphr: &mut Array3<Real>) {
    let n = cart.dim().0;
    for k in 0..n {
        // Extract 2D slice from 3D
        let mut cart_2d = Array2::<Real>::zeros((cart.dim().1, cart.dim().2));
        let mut sphr_2d = Array2::<Real>::zeros((sphr.dim().1, sphr.dim().2));
        for j in 0..cart.dim().1 {
            for i in 0..cart.dim().2 {
                cart_2d[[j, i]] = cart[[k, j, i]];
            }
        }
        transform0(lj, li, &cart_2d, &mut sphr_2d);
        for j in 0..sphr.dim().1 {
            for i in 0..sphr.dim().2 {
                sphr[[k, j, i]] = sphr_2d[[j, i]];
            }
        }
    }
}

/// Transform a 4D array: apply transform0 along the first two axes
///
/// # Arguments
/// * `lj` - Angular momentum of shell j
/// * `li` - Angular momentum of shell i
/// * `cart` - Cartesian integrals [k, l, cart_j, cart_i]
/// * `sphr` - Spherical harmonics [k, l, sph_j, sph_i]
pub fn transform2(lj: usize, li: usize, cart: &Array4<Real>, sphr: &mut Array4<Real>) {
    let n = cart.dim().0;
    let m = cart.dim().1;
    for k in 0..n {
        for l in 0..m {
            // Extract 2D slice from 4D
            let mut cart_2d = Array2::<Real>::zeros((cart.dim().2, cart.dim().3));
            let mut sphr_2d = Array2::<Real>::zeros((sphr.dim().2, sphr.dim().3));
            for jj in 0..cart.dim().2 {
                for ii in 0..cart.dim().3 {
                    cart_2d[[jj, ii]] = cart[[k, l, jj, ii]];
                }
            }
            transform0(lj, li, &cart_2d, &mut sphr_2d);
            for jj in 0..sphr.dim().2 {
                for ii in 0..sphr.dim().3 {
                    sphr[[k, l, jj, ii]] = sphr_2d[[jj, ii]];
                }
            }
        }
    }
}
