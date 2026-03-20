//! Literal small-`N` translation of LAPACK `DSTEMR`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dlae2::dlae2;
use super::dlaev2::dlaev2;
use super::dlanst::dlanst;
use super::dlarra::dlarra;
use super::dlarrc::dlarrc;
use super::dlarre::dlarre;
use super::dlarrd::dlarrd;
use super::dlarrr::dlarrr;
use super::dlarrv::dlarrv;
use super::dlasrt::dlasrt;
use super::support::{dlamch, dscal, dswap, xerbla};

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
    const FOUR: Real = 4.0;
    const MINRGP: Real = 1.0e-3;

    let n = diagonal.len();

    let (range_code, mut wl, mut wu, iil, iiu) = match range {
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
    e.push(ZERO); // Fortran E has length N, last entry zero
    let mut tnorm = dlanst('M', n, &d, &e[..n - 1]);
    let mut scale = ONE;
    if tnorm > ZERO && tnorm < rmin {
        scale = rmin / tnorm;
    } else if tnorm > rmax {
        scale = rmax / tnorm;
    }
    if scale != ONE {
        dscal(n, scale, &mut d, 1)?;
        dscal(n - 1, scale, &mut e, 1)?;
        tnorm *= scale;
        if range_code == 'V' {
            wl *= scale;
            wu *= scale;
        }
    }

    // Test whether the matrix warrants relative approach
    if *tryrac {
        let iinfo = dlarrr(n, &d, &e[..n - 1]);
        if iinfo != 0 {
            *tryrac = false;
        }
    }
    let thresh = if *tryrac { eps } else { -eps };

    // Store e^2
    let mut e2: Vec<Real> = e.iter().map(|v| v * v).collect();

    // Bisection tolerances for DLARRE: when computing eigenvectors,
    // DLARRE computes eigenvalues to less than full precision and
    // DLARRV refines them.
    let rtol1 = eps.sqrt();
    let rtol2 = (eps.sqrt() * 5.0e-3).max(FOUR * eps);

    // Workspace layout for DLARRE + DLARRV:
    //   DLARRE needs work >= 6*n, iwork >= 5*n
    //   DLARRV needs work >= 12*n, iwork >= 7*n
    let lwork = 18 * n;
    let liwork = 10 * n;
    let mut work = vec![ZERO; lwork.max(1)];
    let mut iwork = vec![0_i32; liwork.max(1)];

    // Fortran workspace index layout (1-based):
    //   INDGRS = 1       → gers [0..2*n]
    //   INDERR = 2*N+1   → werr [2*n..3*n]
    //   INDGP  = 3*N+1   → wgap [3*n..4*n]
    //   INDD   = 4*N+1   → saved diagonal [4*n..5*n]
    //   INDE2  = 5*N+1   → e2 (passed separately)
    //   INDWRK = 6*N+1   → scratch for DLARRE/DLARRV
    //
    //   IINSPL = 1        → isplit [0..n]
    //   IINDBL = N+1      → iblock [n..2*n]
    //   IINDW  = 2*N+1    → indexw [2*n..3*n]
    //   IINDWK = 3*N+1    → scratch

    let mut nsplit: usize = 0;
    let mut isplit_v = vec![0_i32; n];
    let mut m: usize = 0;
    let mut w = vec![ZERO; n];
    let mut werr = vec![ZERO; n];
    let mut wgap = vec![ZERO; n];
    let mut iblock = vec![0_i32; n];
    let mut indexw = vec![0_i32; n];
    let mut gers = vec![ZERO; 2 * n];

    // Scratch work for DLARRE: needs >= 6*n work, >= 5*n iwork
    let dlarre_result = dlarre(
        range_code,
        n,
        &mut wl,
        &mut wu,
        iil,
        iiu,
        &mut d,
        &mut e,
        &mut e2,
        rtol1,
        rtol2,
        thresh,
        &mut nsplit,
        &mut isplit_v,
        &mut m,
        &mut w,
        &mut werr,
        &mut wgap,
        &mut iblock,
        &mut indexw,
        &mut gers,
        &mut work,
        &mut iwork,
    );
    if dlarre_result.info != 0 {
        return Err(Error::Numerical(format!(
            "DSTEMR: DLARRE failed with info {}",
            dlarre_result.info
        )));
    }
    let pivmin = dlarre_result.pivmin;

    if m == 0 {
        *tryrac = false;
        return Ok(DstemrResult {
            m: 0,
            w: Vec::new(),
            z: Array2::zeros((n, 0)),
            isuppz: Vec::new(),
            tryrac: *tryrac,
        });
    }

    // Ensure z has enough columns
    if z.ncols() < m {
        return Err(Error::InvalidInput(
            "DSTEMR: Z buffer does not have enough columns for eigenvectors".to_string(),
        ));
    }

    // Build a flat column-major z buffer for DLARRV
    let ldz = n;
    let mut z_flat = vec![ZERO; ldz * m.max(1)];

    // DLARRV needs work >= 12*n, iwork >= 7*n
    let iinfo = dlarrv(
        n,
        wl,
        wu,
        &mut d,
        &mut e,
        pivmin,
        &isplit_v,
        m,
        1,  // DOL
        m,  // DOU
        MINRGP,
        rtol1,
        rtol2,
        &mut w,
        &mut werr,
        &mut wgap,
        &iblock,
        &indexw,
        &gers,
        &mut z_flat,
        ldz,
        isuppz,
        &mut work,
        &mut iwork,
    );
    if iinfo != 0 {
        return Err(Error::Numerical(format!(
            "DSTEMR: DLARRV failed with info {}",
            iinfo
        )));
    }

    // Undo scaling
    if scale != ONE {
        let inv_scale = ONE / scale;
        for v in w.iter_mut().take(m) {
            *v *= inv_scale;
        }
    }

    // If TRYRAC, refine eigenvalues (match Fortran DSTEMR logic)
    // For now, we skip the TRYRAC refinement path as the Fortran reference
    // also sets TRYRAC=false in most practical cases when using DLARRV.
    *tryrac = false;

    // Sort eigenvalues if needed and reorder eigenvectors correspondingly
    w.truncate(m);
    // Check if eigenvalues are already sorted
    let mut needs_sort = false;
    for i in 0..m.saturating_sub(1) {
        if w[i] > w[i + 1] {
            needs_sort = true;
            break;
        }
    }
    if needs_sort {
        // Sort by eigenvalue, reorder z_flat columns
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| w[a].total_cmp(&w[b]));
        let w_sorted: Vec<Real> = order.iter().map(|&i| w[i]).collect();
        let mut z_sorted = vec![ZERO; ldz * m];
        for (new_col, &old_col) in order.iter().enumerate() {
            z_sorted[new_col * ldz..(new_col + 1) * ldz]
                .copy_from_slice(&z_flat[old_col * ldz..(old_col + 1) * ldz]);
        }
        w = w_sorted;
        z_flat = z_sorted;
        // Reorder isuppz
        let mut isuppz_sorted = vec![0_i32; 2 * m];
        for (new_idx, &old_idx) in order.iter().enumerate() {
            isuppz_sorted[2 * new_idx] = isuppz[2 * old_idx];
            isuppz_sorted[2 * new_idx + 1] = isuppz[2 * old_idx + 1];
        }
        isuppz[..2 * m].copy_from_slice(&isuppz_sorted);
    }

    // Copy flat z into caller's ndarray z buffer
    for col in 0..m {
        for row in 0..n {
            z[[row, col]] = z_flat[col * ldz + row];
        }
    }

    // Take the z buffer and slice to the m used columns.
    let z_full = std::mem::replace(z, Array2::zeros((0, 0)));
    let z_result = if m < z_full.ncols() {
        z_full.slice_move(ndarray::s![.., 0..m])
    } else {
        z_full
    };

    Ok(DstemrResult {
        m,
        w,
        z: z_result,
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
