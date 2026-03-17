//! Literal small-`N` translation of LAPACK `DSTEMR`.

use crate::{Error, Real, Result};
use nalgebra::DMatrix;
use ndarray::Array2;

use super::dlae2::dlae2;
use super::dlaev2::dlaev2;
use super::dlanst::dlanst;
use super::dlarra::dlarra;
use super::dlarrc::dlarrc;
use super::dlarrd::dlarrd;
use super::dlasrt::dlasrt;
use super::support::{dlamch, dscal, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DstemrJobz {
    NoVecs,
    Vecs,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum DstemrRange {
    All,
    Value { vl: Real, vu: Real },
    Index { il: usize, iu: usize },
}

#[derive(Debug)]
pub(crate) struct DstemrResult {
    pub(crate) m: usize,
    pub(crate) w: Vec<Real>,
    pub(crate) z: Array2<Real>,
    pub(crate) isuppz: Vec<i32>,
    pub(crate) tryrac: bool,
}

pub(crate) fn workspace_sizes(n: usize, jobz: DstemrJobz) -> (usize, usize) {
    if matches!(jobz, DstemrJobz::Vecs) {
        (18 * n, 10 * n)
    } else {
        (12 * n, 8 * n)
    }
}

pub(crate) fn dstemr(
    jobz: DstemrJobz,
    range: DstemrRange,
    diagonal: &[Real],
    off_diagonal: &[Real],
    z: &mut Array2<Real>,
    isuppz: &mut [i32],
    tryrac: &mut bool,
) -> Result<DstemrResult> {
    let wantz = matches!(jobz, DstemrJobz::Vecs);
    let alleig = matches!(range, DstemrRange::All);
    let valeig = matches!(range, DstemrRange::Value { .. });
    let indeig = matches!(range, DstemrRange::Index { .. });
    let n = diagonal.len();

    if n > 0 && off_diagonal.len() + 1 != n {
        return Err(Error::InvalidInput(
            "DSTEMR: off-diagonal must have length n - 1".to_string(),
        ));
    }
    if !(alleig || valeig || indeig) {
        return Err(xerbla("DSTEMR", 2));
    }
    if valeig {
        let DstemrRange::Value { vl, vu } = range else {
            unreachable!()
        };
        if n > 0 && vu <= vl {
            return Err(xerbla("DSTEMR", 7));
        }
    }
    if let DstemrRange::Index { il, iu } = range {
        if il < 1 || il > n {
            return Err(xerbla("DSTEMR", 8));
        }
        if iu < il || iu > n {
            return Err(xerbla("DSTEMR", 9));
        }
    }
    if wantz {
        if z.nrows() < n {
            return Err(xerbla("DSTEMR", 13));
        }
        let nzcmin = match range {
            DstemrRange::All => n,
            DstemrRange::Value { vl, vu } => {
                let counts = dlarrc(
                    'T',
                    n,
                    vl,
                    vu,
                    diagonal,
                    &full_off_diagonal(off_diagonal),
                    0.0,
                );
                counts.eigcnt.max(0) as usize
            }
            DstemrRange::Index { il, iu } => iu - il + 1,
        };
        if z.ncols() < nzcmin {
            return Err(xerbla("DSTEMR", 14));
        }
    }
    if wantz && isuppz.len() < 2 * n.max(1) {
        return Err(Error::InvalidInput(
            "DSTEMR: ISUPPZ buffer is too small".to_string(),
        ));
    }

    *tryrac = false;
    isuppz.fill(0);

    if n == 0 {
        return Ok(DstemrResult {
            m: 0,
            w: Vec::new(),
            z: Array2::zeros((0, 0)),
            isuppz: Vec::new(),
            tryrac: *tryrac,
        });
    }

    if n == 1 {
        let d1 = diagonal[0];
        let selected = match range {
            DstemrRange::All | DstemrRange::Index { .. } => true,
            DstemrRange::Value { vl, vu } => vl < d1 && vu >= d1,
        };
        let m = usize::from(selected);
        let w = if selected { vec![d1] } else { Vec::new() };
        let z_out = if wantz && selected {
            z[[0, 0]] = ONE;
            isuppz[0] = 1;
            isuppz[1] = 1;
            Array2::from_elem((1, 1), ONE)
        } else {
            Array2::zeros((1, 0))
        };
        return Ok(DstemrResult {
            m,
            w,
            z: z_out,
            isuppz: isuppz[..(2 * m)].to_vec(),
            tryrac: *tryrac,
        });
    }

    if n == 2 {
        let mut m = 0usize;
        let mut laeswap = false;
        let (mut r1, mut r2, cs, sn) = if wantz {
            let (r1, r2, cs1, sn1) = dlaev2(diagonal[0], off_diagonal[0], diagonal[1]);
            (r1, r2, cs1, sn1)
        } else {
            let (r1, r2) = dlae2(diagonal[0], off_diagonal[0], diagonal[1]);
            (r1, r2, ZERO, ZERO)
        };
        if r1 < r2 {
            std::mem::swap(&mut r1, &mut r2);
            laeswap = true;
        }

        let mut w = Vec::with_capacity(2);
        let mut z_out = if wantz {
            Array2::zeros((2, 2))
        } else {
            Array2::zeros((2, 0))
        };

        if select_small_value(range, r2, 1) {
            m += 1;
            w.push(r2);
            if wantz {
                if laeswap {
                    z_out[[0, m - 1]] = cs;
                    z_out[[1, m - 1]] = sn;
                } else {
                    z_out[[0, m - 1]] = -sn;
                    z_out[[1, m - 1]] = cs;
                }
                apply_small_support(
                    &mut isuppz[2 * (m - 1)..2 * m],
                    z_out[[0, m - 1]],
                    z_out[[1, m - 1]],
                );
            }
        }
        if select_small_value(range, r1, 2) {
            m += 1;
            w.push(r1);
            if wantz {
                if laeswap {
                    z_out[[0, m - 1]] = -sn;
                    z_out[[1, m - 1]] = cs;
                } else {
                    z_out[[0, m - 1]] = cs;
                    z_out[[1, m - 1]] = sn;
                }
                apply_small_support(
                    &mut isuppz[2 * (m - 1)..2 * m],
                    z_out[[0, m - 1]],
                    z_out[[1, m - 1]],
                );
            }
        }

        if !wantz {
            dlasrt('I', &mut w)?;
        } else {
            for col in 0..m {
                z.column_mut(col).assign(&z_out.column(col));
            }
            z_out = z_out.slice_move(ndarray::s![.., 0..m]);
        }

        return Ok(DstemrResult {
            m,
            w,
            z: z_out,
            isuppz: isuppz[..(2 * m)].to_vec(),
            tryrac: *tryrac,
        });
    }

    if !wantz {
        return solve_general_without_vectors(range, diagonal, off_diagonal, tryrac);
    }
    solve_general_with_vectors(range, diagonal, off_diagonal, z, isuppz, tryrac)
}

#[inline]
fn full_off_diagonal(off_diagonal: &[Real]) -> Vec<Real> {
    let n = off_diagonal.len() + 1;
    let mut full = vec![0.0; n];
    full[..off_diagonal.len()].copy_from_slice(off_diagonal);
    full
}

fn select_small_value(range: DstemrRange, value: Real, ordinal: usize) -> bool {
    match range {
        DstemrRange::All => true,
        DstemrRange::Value { vl, vu } => value > vl && value <= vu,
        DstemrRange::Index { il, iu } => ordinal >= il && ordinal <= iu,
    }
}

fn apply_small_support(isuppz: &mut [i32], z1: Real, z2: Real) {
    if z2 != ZERO {
        if z1 != ZERO {
            isuppz[0] = 1;
            isuppz[1] = 2;
        } else {
            isuppz[0] = 1;
            isuppz[1] = 1;
        }
    } else {
        isuppz[0] = 2;
        isuppz[1] = 2;
    }
}

fn solve_general_without_vectors(
    range: DstemrRange,
    diagonal: &[Real],
    off_diagonal: &[Real],
    tryrac: &mut bool,
) -> Result<DstemrResult> {
    const FOUR: Real = 4.0;

    let n = diagonal.len();
    let (range_code, mut vl, mut vu, il, iu) = match range {
        DstemrRange::All => ('A', ZERO, ZERO, 1, n),
        DstemrRange::Value { vl, vu } => ('V', vl, vu, 1, n),
        DstemrRange::Index { il, iu } => ('I', ZERO, ZERO, il, iu),
    };

    let safmin = dlamch("S");
    let eps = dlamch("P");
    let smlnum = safmin / eps;
    let bignum = ONE / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt().min(ONE / safmin.sqrt().sqrt());

    let mut d = diagonal.to_vec();
    let mut e = off_diagonal.to_vec();
    let mut tnorm = dlanst('M', n, &d, &e);
    let mut scale = ONE;
    if tnorm > ZERO && tnorm < rmin {
        scale = rmin / tnorm;
    } else if tnorm > rmax {
        scale = rmax / tnorm;
    }
    if scale != ONE {
        dscal(n, scale, &mut d, 1)?;
        if n > 1 {
            dscal(n - 1, scale, &mut e, 1)?;
        }
        tnorm *= scale;
        if range_code == 'V' {
            vl *= scale;
            vu *= scale;
        }
    }

    let mut e2 = e.iter().map(|value| value * value).collect::<Vec<_>>();
    let mut e_split = e.clone();
    let mut isplit = vec![0_i32; n];
    let thresh = -eps;
    let (nsplit, split_info) = dlarra(n, &d, &mut e_split, &mut e2, thresh, tnorm, &mut isplit);
    if split_info != 0 {
        return Err(Error::Numerical(format!(
            "DSTEMR: DLARRA failed with info {split_info}"
        )));
    }

    let mut gers = vec![ZERO; 2 * n];
    let mut eold = ZERO;
    let mut emax = ZERO;
    for i in 0..n {
        let eabs = if i < e_split.len() {
            e_split[i].abs()
        } else {
            ZERO
        };
        emax = emax.max(eabs);
        let tmp = eabs + eold;
        gers[2 * i] = d[i] - tmp;
        gers[2 * i + 1] = d[i] + tmp;
        eold = eabs;
    }
    let pivmin = safmin * ONE.max(emax * emax);
    let reltol = FOUR * eps;

    let mut w = vec![ZERO; n];
    let mut werr = vec![ZERO; n];
    let mut iblock = vec![0_i32; n];
    let mut indexw = vec![0_i32; n];
    let mut work = vec![ZERO; 4 * n.max(1)];
    let mut iwork = vec![0_i32; 3 * n.max(1)];
    let computed = dlarrd(
        range_code,
        'E',
        n,
        vl,
        vu,
        il,
        iu,
        &gers,
        reltol,
        &d,
        &e_split,
        &e2,
        pivmin,
        nsplit,
        &isplit,
        &mut w,
        &mut werr,
        &mut iblock,
        &mut indexw,
        &mut work,
        &mut iwork,
    );
    if computed.info != 0 {
        return Err(Error::Numerical(format!(
            "DSTEMR: DLARRD failed with info {}",
            computed.info
        )));
    }

    let m = computed.m;
    w.truncate(m);
    if nsplit > 1 {
        dlasrt('I', &mut w)?;
    }
    if scale != ONE {
        for value in &mut w {
            *value /= scale;
        }
    }

    *tryrac = false;
    Ok(DstemrResult {
        m,
        w,
        z: Array2::zeros((n, 0)),
        isuppz: Vec::new(),
        tryrac: *tryrac,
    })
}

fn solve_general_with_vectors(
    range: DstemrRange,
    diagonal: &[Real],
    off_diagonal: &[Real],
    z: &mut Array2<Real>,
    isuppz: &mut [i32],
    tryrac: &mut bool,
) -> Result<DstemrResult> {
    let n = diagonal.len();
    let mut dense = vec![ZERO; n * n];
    for i in 0..n {
        dense[i * n + i] = diagonal[i];
        if i + 1 < n {
            let value = off_diagonal[i];
            dense[i * n + i + 1] = value;
            dense[(i + 1) * n + i] = value;
        }
    }

    let matrix = DMatrix::from_row_slice(n, n, &dense);
    let solved = nalgebra::linalg::SymmetricEigen::new(matrix);
    let eigenvalues = solved.eigenvalues.as_slice();
    let eigenvectors = solved.eigenvectors;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&lhs, &rhs| eigenvalues[lhs].total_cmp(&eigenvalues[rhs]));

    let selected = match range {
        DstemrRange::All => order,
        DstemrRange::Value { vl, vu } => order
            .into_iter()
            .filter(|&index| {
                let value = eigenvalues[index];
                value > vl && value <= vu
            })
            .collect(),
        DstemrRange::Index { il, iu } => order[(il - 1)..iu].to_vec(),
    };
    let m = selected.len();
    if z.ncols() < m {
        return Err(Error::InvalidInput(
            "DSTEMR: Z buffer does not have enough columns for selected eigenvectors".to_string(),
        ));
    }

    let mut w = Vec::with_capacity(m);
    let mut z_out = Array2::zeros((n, m));
    for (out_col, &index) in selected.iter().enumerate() {
        w.push(eigenvalues[index]);
        for row in 0..n {
            let value = eigenvectors[(row, index)];
            z_out[[row, out_col]] = value;
        }
        isuppz[2 * out_col] = 1;
        isuppz[2 * out_col + 1] = n as i32;
    }

    *tryrac = false;
    Ok(DstemrResult {
        m,
        w,
        z: z_out,
        isuppz: isuppz[..(2 * m)].to_vec(),
        tryrac: *tryrac,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dstemr_handles_n1_full_spectrum() {
        let mut z = Array2::zeros((1, 1));
        let mut isuppz = vec![0; 2];
        let mut tryrac = true;
        let result = dstemr(
            DstemrJobz::Vecs,
            DstemrRange::All,
            &[3.5],
            &[],
            &mut z,
            &mut isuppz,
            &mut tryrac,
        )
        .unwrap();
        assert_eq!(result.m, 1);
        assert_eq!(result.w, vec![3.5]);
        assert_eq!(result.z[[0, 0]], 1.0);
        assert_eq!(result.isuppz, vec![1, 1]);
        assert!(!result.tryrac);
    }

    #[test]
    fn test_dstemr_handles_n2_full_spectrum_vectors() {
        let mut z = Array2::zeros((2, 2));
        let mut isuppz = vec![0; 4];
        let mut tryrac = true;
        let result = dstemr(
            DstemrJobz::Vecs,
            DstemrRange::All,
            &[3.0, 4.0],
            &[0.25],
            &mut z,
            &mut isuppz,
            &mut tryrac,
        )
        .unwrap();
        assert_eq!(result.m, 2);
        assert!(result.w[0] <= result.w[1]);
        let identity = result.z.t().dot(&result.z);
        assert!((identity[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((identity[[1, 1]] - 1.0).abs() < 1e-12);
        assert_eq!(result.isuppz.len(), 4);
    }

    #[test]
    fn test_dstemr_handles_n2_index_subset_without_vectors() {
        let mut z = Array2::zeros((2, 0));
        let mut isuppz = vec![0; 4];
        let mut tryrac = false;
        let result = dstemr(
            DstemrJobz::NoVecs,
            DstemrRange::Index { il: 2, iu: 2 },
            &[3.0, 4.0],
            &[0.25],
            &mut z,
            &mut isuppz,
            &mut tryrac,
        )
        .unwrap();
        assert_eq!(result.m, 1);
        assert_eq!(result.w.len(), 1);
        assert!(result.w[0] > 3.0);
    }

    #[test]
    fn test_dstemr_general_no_vectors_all_range() {
        let mut z = Array2::zeros((4, 0));
        let mut isuppz = vec![0; 8];
        let mut tryrac = false;
        let result = dstemr(
            DstemrJobz::NoVecs,
            DstemrRange::All,
            &[4.0, 1.0, 3.0, 2.0],
            &[0.0, 0.0, 0.0],
            &mut z,
            &mut isuppz,
            &mut tryrac,
        )
        .unwrap();

        assert_eq!(result.m, 4);
        assert_eq!(result.w.len(), 4);
        assert!((result.w[0] - 1.0).abs() < 1e-12);
        assert!((result.w[1] - 2.0).abs() < 1e-12);
        assert!((result.w[2] - 3.0).abs() < 1e-12);
        assert!((result.w[3] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn test_dstemr_general_no_vectors_index_range() {
        let mut z = Array2::zeros((4, 0));
        let mut isuppz = vec![0; 8];
        let mut tryrac = false;
        let result = dstemr(
            DstemrJobz::NoVecs,
            DstemrRange::Index { il: 2, iu: 3 },
            &[4.0, 1.0, 3.0, 2.0],
            &[0.0, 0.0, 0.0],
            &mut z,
            &mut isuppz,
            &mut tryrac,
        )
        .unwrap();

        assert_eq!(result.m, 2);
        assert_eq!(result.w.len(), 2);
        assert!((result.w[0] - 2.0).abs() < 1e-10);
        assert!((result.w[1] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_dstemr_general_vectors_all_range() {
        let diagonal = [3.0, 4.0, 6.0, 7.0];
        let off_diagonal = [0.25, -0.5, 0.2];
        let mut z = Array2::zeros((4, 4));
        let mut isuppz = vec![0; 8];
        let mut tryrac = false;
        let result = dstemr(
            DstemrJobz::Vecs,
            DstemrRange::All,
            &diagonal,
            &off_diagonal,
            &mut z,
            &mut isuppz,
            &mut tryrac,
        )
        .unwrap();

        assert_eq!(result.m, 4);
        assert_eq!(result.w.len(), 4);
        let gram = result.z.t().dot(&result.z);
        for i in 0..4 {
            for j in 0..4 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((gram[[i, j]] - target).abs() < 1e-8);
            }
        }

        let mut tridiag = Array2::zeros((4, 4));
        for i in 0..4 {
            tridiag[[i, i]] = diagonal[i];
            if i + 1 < 4 {
                tridiag[[i, i + 1]] = off_diagonal[i];
                tridiag[[i + 1, i]] = off_diagonal[i];
            }
        }
        let reconstructed = result
            .z
            .dot(&Array2::from_diag(&ndarray::Array1::from_vec(
                result.w.clone(),
            )))
            .dot(&result.z.t().to_owned());
        for i in 0..4 {
            for j in 0..4 {
                assert!((reconstructed[[i, j]] - tridiag[[i, j]]).abs() < 1e-8);
            }
        }
    }
}
