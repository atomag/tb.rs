//! DLAED7: dense divide-and-conquer merge step.
//!
//! Translated from LAPACK's `dlaed7.f`.  Used when the original matrix
//! is dense (ICOMPQ = 0 or 1 in DSTEDC).
//!
//! QSTORE is stored column-major (Fortran layout) in a flat `&mut [Real]` slice.
//! Pointer arrays (QPTR, PRMPTR, GIVPTR) store 0-based offsets.
//! GIVCOL stores 0-based column indices.
//! PERM stores 0-based permutation indices.

use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayView2, ShapeBuilder};

use super::dgemm::dgemm_view;
use super::dlaed8::dlaed8;
use super::dlaed9::{dlaed9_with_scratch, Dlaed9Scratch};
use super::dlaeda::dlaeda;
use super::dlamrg::dlamrg;
use super::support::xerbla;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

pub(crate) struct Dlaed7Scratch {
    z: Vec<Real>,
    ztemp: Vec<Real>,
    dlambda: Vec<Real>,
    w: Vec<Real>,
    q2: Vec<Real>,
    indxp: Vec<usize>,
    indx: Vec<usize>,
    s_q: Array2<Real>,
    dlaed9: Dlaed9Scratch,
}

impl Dlaed7Scratch {
    pub(crate) fn new() -> Self {
        Self {
            z: Vec::new(),
            ztemp: Vec::new(),
            dlambda: Vec::new(),
            w: Vec::new(),
            q2: Vec::new(),
            indxp: Vec::new(),
            indx: Vec::new(),
            s_q: Array2::zeros((0, 0)),
            dlaed9: Dlaed9Scratch::new(),
        }
    }
}

#[allow(dead_code)]
pub(crate) fn dlaed7(
    icompq: i32,
    n: usize,
    qsiz: usize,
    tlvls: usize,
    curlvl: usize,
    curpbm: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    ldq: usize,
    indxq: &mut [usize],
    rho: &mut Real,
    cutpnt: usize,
    qstore: &mut [Real],
    qptr: &mut [usize],
    prmptr: &mut [usize],
    perm: &mut [usize],
    givptr: &mut [usize],
    givcol: &mut [[usize; 2]],
    givnum: &mut [[Real; 2]],
) -> Result<()> {
    let mut scratch = Dlaed7Scratch::new();
    dlaed7_with_scratch(
        icompq,
        n,
        qsiz,
        tlvls,
        curlvl,
        curpbm,
        d,
        q,
        ldq,
        indxq,
        rho,
        cutpnt,
        qstore,
        qptr,
        prmptr,
        perm,
        givptr,
        givcol,
        givnum,
        &mut scratch,
    )
}

#[allow(dead_code)]
pub(crate) fn dlaed7_with_scratch(
    icompq: i32,
    n: usize,
    qsiz: usize,
    tlvls: usize,
    curlvl: usize,
    curpbm: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    ldq: usize,
    indxq: &mut [usize],
    rho: &mut Real,
    cutpnt: usize,
    qstore: &mut [Real],
    qptr: &mut [usize],
    prmptr: &mut [usize],
    perm: &mut [usize],
    givptr: &mut [usize],
    givcol: &mut [[usize; 2]],
    givnum: &mut [[Real; 2]],
    scratch: &mut Dlaed7Scratch,
) -> Result<()> {
    // Test the input parameters.
    let mut info = 0i32;
    if !(0..=1).contains(&icompq) {
        info = -1;
    } else if icompq == 1 && qsiz < n {
        info = -3;
    } else if icompq == 1 && ldq < n.max(1) {
        info = -9;
    } else if n.min(1) > cutpnt || cutpnt > n {
        info = -12;
    }
    if info != 0 {
        return Err(xerbla("DLAED7", info));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(());
    }

    let ldq2 = if icompq == 1 { qsiz } else { n };

    scratch.z.resize(n, ZERO);
    scratch.ztemp.resize(n, ZERO);
    scratch.dlambda.resize(n, ZERO);
    scratch.w.resize(n, ZERO);
    scratch.q2.resize(n * ldq2, ZERO);
    scratch.indxp.resize(n, 0);
    scratch.indx.resize(n, 0);

    // --- Compute PTR and CURR (1-based) for the current tree position.

    // Fortran: PTR = 1 + 2**TLVLS
    //          DO 10 I = 1, CURLVL-1
    //             PTR = PTR + 2**(TLVLS-I)
    //          CURR = PTR + CURPBM
    let mut ptr = (1 << tlvls) + 1;
    for i in 1..curlvl {
        ptr += 1 << (tlvls - i);
    }
    let curr = ptr + curpbm; // 1-based index for qptr/prmptr/givptr

    // --- Form the z-vector (last row of Q_1 and first row of Q_2).

    dlaeda(
        n,
        tlvls,
        curlvl,
        curpbm,
        prmptr,
        perm,
        givptr,
        givcol,
        givnum,
        qstore,
        qptr,
        &mut scratch.z[..n],
        &mut scratch.ztemp[..n],
    )?;

    // At the final level we can overwrite earlier stored data.
    if curlvl == tlvls {
        qptr[curr - 1] = 0;
        prmptr[curr - 1] = 0;
        givptr[curr - 1] = 0;
    }

    // --- Sort and Deflate eigenvalues.

    // Save starting offsets (used after DLAED8 updates elements in-place).
    let prm_start = prmptr[curr - 1];
    let giv_start = givptr[curr - 1];

    // DLAED8 writes K (active eigenvalue count) and GIVPTR (rotation count).
    let mut k = 0usize;
    dlaed8(
        icompq,
        &mut k,
        n,
        qsiz,
        d,
        q,
        ldq,
        indxq,
        rho,
        cutpnt,
        &mut scratch.z[..n],
        &mut scratch.dlambda[..n],
        &mut scratch.q2[..n * ldq2],
        ldq2,
        &mut scratch.w[..n],
        &mut perm[prm_start..],
        &mut givptr[curr],
        &mut givcol[giv_start..],
        &mut givnum[giv_start..],
        &mut scratch.indxp[..n],
        &mut scratch.indx[..n],
    )?;

    // Update pointer offsets after DLAED8.
    // PRMPTR(CURR+1) = PRMPTR(CURR) + N
    prmptr[curr] = prm_start + n;
    // GIVPTR(CURR+1) = GIVPTR(CURR+1) + GIVPTR(CURR)
    // givptr[curr] now holds the rotation count from DLAED8; add starting offset.
    givptr[curr] += giv_start;

    // --- Solve Secular Equation.

    if k != 0 {
        ensure_square(&mut scratch.s_q, k);

        dlaed9_with_scratch(
            k,
            1,
            k,
            n,
            d,
            &mut scratch.s_q,
            k,
            *rho,
            &scratch.dlambda,
            &mut scratch.w,
            &mut qstore[qptr[curr - 1]..],
            k,
            &mut scratch.dlaed9,
        )?;

        if icompq == 1 {
            // DGEMM: Q(1:QSIZ, 1:K) = Q2(1:QSIZ, 1:K) * S(K-by-K)
            // where Q2 is flat column-major with LDQ2, and S is the
            // secular equation eigenvectors stored in QSTORE.
            let a_q2 = flat_col_major_view(&scratch.q2, qsiz, k, ldq2, 0)?;
            let b_s = flat_col_major_view(qstore, k, k, k, qptr[curr - 1])?;
            dgemm_view(
                'N',
                'N',
                qsiz,
                k,
                k,
                ONE,
                a_q2,
                b_s,
                ZERO,
                q.slice_mut(s![0..qsiz, 0..k]),
            )?;
        }

        // QPTR(CURR+1) = QPTR(CURR) + K**2
        qptr[curr] = qptr[curr - 1] + k * k;

        // Prepare the INDXQ sorting permutation (0-based output).
        let n2 = n - k;
        dlamrg(k, n2, d, 1, -1, indxq);
        // DLAMRG returns 1-based indices; convert to 0-based.
        for v in indxq.iter_mut() {
            *v = v.saturating_sub(1);
        }
    } else {
        // No active eigenvalues: K == 0.
        qptr[curr] = qptr[curr - 1];
        for i in 0..n {
            indxq[i] = i;
        }
    }

    Ok(())
}

fn ensure_square(matrix: &mut Array2<Real>, n: usize) {
    if matrix.dim() != (n, n) {
        *matrix = Array2::zeros((n, n));
    }
}

fn flat_col_major_view(
    flat: &[Real],
    rows: usize,
    cols: usize,
    ld: usize,
    offset: usize,
) -> Result<ArrayView2<'_, Real>> {
    if rows == 0 || cols == 0 {
        return ArrayView2::from_shape((rows, cols).strides((1, ld.max(1))), &[])
            .map_err(|err| Error::InvalidInput(format!("DLAED7: invalid empty view: {err}")));
    }
    let needed = offset + (cols - 1) * ld + rows;
    if flat.len() < needed {
        return Err(Error::InvalidInput(format!(
            "DLAED7: Fortran workspace view needs {needed} values, got {}",
            flat.len()
        )));
    }
    ArrayView2::from_shape((rows, cols).strides((1, ld)), &flat[offset..])
        .map_err(|err| Error::InvalidInput(format!("DLAED7: invalid workspace view: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlaed7_quick_return_for_n_zero() {
        let n = 0;
        let mut d = vec![];
        let mut q = Array2::<Real>::zeros((1, 1));
        let mut indxq = vec![];
        let mut rho = 1.0;
        let mut qstore = vec![];
        let mut qptr = vec![0, 0];
        let mut prmptr = vec![0, 0];
        let mut perm = vec![];
        let mut givptr = vec![0, 0];
        let mut givcol = vec![];
        let mut givnum = vec![];

        assert!(dlaed7(
            0,
            n,
            0,
            0,
            0,
            0,
            &mut d,
            &mut q,
            1,
            &mut indxq,
            &mut rho,
            0,
            &mut qstore,
            &mut qptr,
            &mut prmptr,
            &mut perm,
            &mut givptr,
            &mut givcol,
            &mut givnum,
        )
        .is_ok());
    }

    #[test]
    fn dlaed7_single_level_full_cycle_no_deflation() {
        // Full DLAED7 cycle: N=2, TLVLS=1, CURLVL=1, CURPBM=0.
        // Two 1-by-1 eigenblocks with well-separated eigenvalues.
        let n = 2;
        let qsiz = 2;
        let tlvls = 1;
        let curlvl = 1;
        let curpbm = 0;

        let mut d = vec![1.0, 3.0];
        let mut q = Array2::<Real>::eye(qsiz);
        let mut indxq = vec![0usize, 0];
        // rho is the off-diagonal element creating the rank-1 modification.
        let mut rho = 0.5;
        // cutpnt=1: blocks are [1.0] at local index 0 and [3.0] at local index 0
        let cutpnt = 1;

        // QSTORE: two 1-by-1 eigenblocks = [1.0] and [1.0]
        let qstore_len = 64; // generous
        let mut qstore = vec![ZERO; qstore_len];
        qstore[0] = 1.0; // block 0
        qstore[1] = 1.0; // block 1
        let mut qptr = vec![0usize; qstore_len / 2]; // 32 entries enough
        qptr[0] = 0; // block 0 start
        qptr[1] = 1; // block 1 start
        qptr[2] = 2; // end

        let mut prmptr = vec![0usize; 32];
        prmptr[0] = 0;
        prmptr[1] = n;
        let mut perm = vec![0usize; 32];
        perm[0] = 0;
        perm[1] = 1;

        let mut givptr = vec![0usize; 32];
        givptr[0] = 0;

        let mut givcol = vec![[0, 0]; 32];
        let mut givnum = vec![[0.0, 0.0]; 32];

        dlaed7(
            1, // icompq = 1 (dense eigenvectors)
            n,
            qsiz,
            tlvls,
            curlvl,
            curpbm,
            &mut d,
            &mut q,
            qsiz,
            &mut indxq,
            &mut rho,
            cutpnt,
            &mut qstore,
            &mut qptr,
            &mut prmptr,
            &mut perm,
            &mut givptr,
            &mut givcol,
            &mut givnum,
        )
        .unwrap();

        // Secular equation: 1 + rho * sum(w_j^2 / (dlambda_j - lambda)) = 0
        // rho scaled to |2*0.5|=1.0, dlambda=[1,3], w=[1/sqrt(2), 1/sqrt(2)]:
        // lambda^2 - 5*lambda + 5 = 0  =>  lambda = (5 +/- sqrt(5))/2
        let sqrt5 = 5.0_f64.sqrt();
        let expected0 = (5.0 - sqrt5) / 2.0;
        let expected1 = (5.0 + sqrt5) / 2.0;
        assert!(
            (d[0] - expected0).abs() < 1e-13,
            "d[0] = {}, expected {}",
            d[0],
            expected0
        );
        assert!(
            (d[1] - expected1).abs() < 1e-13,
            "d[1] = {}, expected {}",
            d[1],
            expected1
        );

        // INDXQ should be a valid sorting permutation (0-based).
        assert_eq!(indxq.len(), n);
        for v in indxq.iter() {
            assert!(*v < n);
        }
    }

    #[test]
    fn dlaed7_eigenvalues_only_no_deflation() {
        // Test ICOMPQ=0 path: eigenvalues only.
        let n = 2;
        let qsiz = 2;
        let tlvls = 1;
        let curlvl = 1;
        let curpbm = 0;

        let mut d = vec![1.0, 4.0];
        let mut q = Array2::<Real>::zeros((qsiz, n));
        let mut indxq = vec![0usize, 0];
        let mut rho = 0.3;
        let cutpnt = 1;

        let mut qstore = vec![ZERO; 64];
        qstore[0] = 1.0;
        qstore[1] = 1.0;
        let mut qptr = vec![0usize; 32];
        qptr[0] = 0;
        qptr[1] = 1;
        qptr[2] = 2;

        let mut prmptr = vec![0usize; 32];
        prmptr[0] = 0;
        let mut perm = vec![0usize; 32];
        perm[0] = 0;
        perm[1] = 1;

        let mut givptr = vec![0usize; 32];
        givptr[0] = 0;
        let mut givcol = vec![[0, 0]; 32];
        let mut givnum = vec![[0.0, 0.0]; 32];

        dlaed7(
            0,
            n,
            qsiz,
            tlvls,
            curlvl,
            curpbm,
            &mut d,
            &mut q,
            qsiz,
            &mut indxq,
            &mut rho,
            cutpnt,
            &mut qstore,
            &mut qptr,
            &mut prmptr,
            &mut perm,
            &mut givptr,
            &mut givcol,
            &mut givnum,
        )
        .unwrap();

        // Eigenvalues should be perturbed by the rank-1 modification.
        assert!(d[0] < d[1]);
        assert!(d[0] > 0.9);
        assert!(d[1] > 3.9);

        for v in indxq.iter() {
            assert!(*v < n);
        }
    }
}

#[test]
fn dlaed7_k0_sets_identity_indxq() {
    // K==0 path (all eigenvalues deflated): INDXQ should be identity (0-based).
    let n = 2;
    let qsiz = 2;
    let tlvls = 1;
    let curlvl = 1;
    let curpbm = 0;

    // rho = 0 means no rank-1 modification. DLAED8 will set K=0.
    let mut d = vec![1.0, 3.0];
    let mut q = Array2::<Real>::zeros((1, 1));
    let mut indxq = vec![0usize, 0];
    let mut rho = 0.0;
    let cutpnt = 1;

    let mut qstore = vec![ZERO; 64];
    qstore[0] = 1.0;
    qstore[1] = 1.0;
    let mut qptr = vec![0usize; 32];
    qptr[0] = 0;
    qptr[1] = 1;
    qptr[2] = 2;

    let mut prmptr = vec![0usize; 32];
    prmptr[0] = 0;
    let mut perm = vec![0usize; 32];
    perm[0] = 0;
    perm[1] = 1;

    let mut givptr = vec![0usize; 32];
    givptr[0] = 0;
    let mut givcol = vec![[0, 0]; 32];
    let mut givnum = vec![[0.0, 0.0]; 32];

    dlaed7(
        0,
        n,
        qsiz,
        tlvls,
        curlvl,
        curpbm,
        &mut d,
        &mut q,
        qsiz,
        &mut indxq,
        &mut rho,
        cutpnt,
        &mut qstore,
        &mut qptr,
        &mut prmptr,
        &mut perm,
        &mut givptr,
        &mut givcol,
        &mut givnum,
    )
    .unwrap();

    assert_eq!(indxq[0], 0);
    assert_eq!(indxq[1], 1);
}
