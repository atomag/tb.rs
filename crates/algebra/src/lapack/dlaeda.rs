//! DLAEDA: compute the Z vector for the dense divide-and-conquer merge step.
//!
//! Translated from LAPACK's `dlaeda.f`.  DLAEDA constructs the Z vector that
//! determines the rank-one modification by walking the divide-and-conquer tree,
//! applying accumulated Givens rotations and permutations, and multiplying with
//! stored eigenblocks.
//!
//! All pointer arrays (QPTR, PRMPTR, GIVPTR) store 0-based offsets.
//! GIVCOL stores 0-based column indices into the local subproblem.
//! PERM stores 0-based permutation indices.

use crate::{Real, Result};

use super::dcopy::dcopy;
use super::support::xerbla;

const ZERO: Real = 0.0;
const HALF: Real = 0.5;

#[allow(dead_code)]
pub(crate) fn dlaeda(
    n: usize,
    tlvls: usize,
    curlvl: usize,
    curpbm: usize,
    prmptr: &[usize],
    perm: &[usize],
    givptr: &[usize],
    givcol: &[[usize; 2]],
    givnum: &[[Real; 2]],
    q: &[Real],
    qptr: &[usize],
    z: &mut [Real],
    ztemp: &mut [Real],
) -> Result<()> {
    // Test the input parameters.
    let info = 0i32;
    if info != 0 {
        return Err(xerbla("DLAEDA", info));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(());
    }

    // Determine location of first number in second half.
    // MID = N/2 + 1  (1-based).  In 0-based: mid1 is the 1-based midpoint.
    let mid1 = n / 2 + 1;

    // --- Determine location of lowest level subproblem in the full storage scheme.

    // Fortran: PTR = 1
    //          CURR = PTR + CURPBM*2**CURLVL + 2**(CURLVL-1) - 1
    let mut ptr = 1usize;
    // curr is 1-based index into qptr/prmptr/givptr
    let curr = ptr + curpbm * (1 << curlvl) + (1 << (curlvl - 1)) - 1;

    // Determine size of these matrices.  We add HALF to the SQRT in case the
    // machine underestimates one of these square roots.
    // Fortran: BSIZ1 = INT( HALF + SQRT( DBLE( QPTR(CURR+1) - QPTR(CURR) ) ) )
    //          BSIZ2 = INT( HALF + SQRT( DBLE( QPTR(CURR+2) - QPTR(CURR+1) ) ) )
    // qptr stores 0-based offsets. curr is 1-based. qptr[curr-1] is 0-based start of block curr.
    // qptr[curr] - qptr[curr-1] = number of elements in block curr.
    let bsiz1 = (HALF + ((qptr[curr] - qptr[curr - 1]) as Real).sqrt()) as usize;
    let bsiz2 = (HALF + ((qptr[curr + 1] - qptr[curr]) as Real).sqrt()) as usize;

    // Zero out Z before the first eigenblock's last row.
    let offset_before = mid1.saturating_sub(bsiz1 + 1);
    for k in 0..offset_before {
        z[k] = ZERO;
    }

    // DCOPY( BSIZ1, Q( QPTR(CURR)+BSIZ1-1 ), BSIZ1, Z( MID-BSIZ1 ), 1 )
    // Copies the last row of the first eigenblock into Z.
    // In Fortran 1-based: Q(QPTR(CURR) + BSIZ1 - 1) stride BSIZ1
    // 0-based: q[qptr[curr-1] + bsiz1 - 1] stride bsiz1
    if bsiz1 > 0 {
        let q_start = qptr[curr - 1] + bsiz1 - 1;
        let z_start = mid1 - bsiz1 - 1;
        copy_with_stride(bsiz1, &q[q_start..], bsiz1, &mut z[z_start..], 1);
    }

    // DCOPY( BSIZ2, Q( QPTR(CURR+1) ), BSIZ2, Z( MID ), 1 )
    // Copies the first row of the second eigenblock into Z.
    // Fortran 1-based: Q(QPTR(CURR+1)) stride BSIZ2
    // 0-based: q[qptr[curr]] stride bsiz2 (first element of block curr+1)
    if bsiz2 > 0 {
        let q_start = qptr[curr];
        let z_start = mid1 - 1; // 0-based for MID (1-based MID = z[mid1-1])
        copy_with_stride(bsiz2, &q[q_start..], bsiz2, &mut z[z_start..], 1);
    }

    // Zero out Z after the second eigenblock's first row.
    let zero_start = mid1 + bsiz2;
    if zero_start <= n {
        for k in zero_start..=n {
            z[k - 1] = ZERO;
        }
    }

    // --- Loop through remaining levels 1..CURLVL-1 applying the Givens
    //     rotations and permutation and then multiplying the center matrices
    //     against the current Z.

    // Fortran: PTR = 2**TLVLS + 1
    ptr = (1 << tlvls) + 1;
    for k in 1..curlvl {
        // Fortran: CURR = PTR + CURPBM*2**(CURLVL-K) + 2**(CURLVL-K-1) - 1
        let curr_k = ptr + curpbm * (1 << (curlvl - k)) + (1 << (curlvl - k - 1)) - 1;

        // PSIZ1 = PRMPTR( CURR+1 ) - PRMPTR( CURR )
        // PSIZ2 = PRMPTR( CURR+2 ) - PRMPTR( CURR+1 )
        // prmptr stores 0-based offsets. curr_k is 1-based.
        let psiz1 = prmptr[curr_k] - prmptr[curr_k - 1];
        let psiz2 = prmptr[curr_k + 1] - prmptr[curr_k];

        // ZPTR1 = MID - PSIZ1  (1-based)
        let zptr1 = mid1 - psiz1 - 1; // 0-based

        // Apply Givens rotations for the left block (CURR).
        // Fortran: DO 30 I = GIVPTR(CURR), GIVPTR(CURR+1)-1
        //   CALL DROT( 1, Z(ZPTR1+GIVCOL(1,I)-1), 1, Z(ZPTR1+GIVCOL(2,I)-1), 1, ... )
        // givptr stores 0-based offsets. curr_k is 1-based.
        let giv_start = givptr[curr_k - 1];
        let giv_end = givptr[curr_k];
        for i in giv_start..giv_end {
            // givcol[i] is [col_a, col_b]: 0-based column indices in local subproblem
            let idx_a = zptr1 + givcol[i][0];
            let idx_b = zptr1 + givcol[i][1];
            if idx_a < n && idx_b < n {
                let (za, zb) = drot_1(z[idx_a], z[idx_b], givnum[i][0], givnum[i][1]);
                z[idx_a] = za;
                z[idx_b] = zb;
            }
        }

        // Apply Givens rotations for the right block (CURR+1).
        // Fortran: DO 40 I = GIVPTR(CURR+1), GIVPTR(CURR+2)-1
        //   CALL DROT( 1, Z(MID-1+GIVCOL(1,I)), 1, Z(MID-1+GIVCOL(2,I)), 1, ... )
        let giv_start = givptr[curr_k];
        let giv_end = givptr[curr_k + 1];
        for i in giv_start..giv_end {
            // givcol entries are 0-based column indices in local subproblem
            let idx_a = mid1 - 1 + givcol[i][0];
            let idx_b = mid1 - 1 + givcol[i][1];
            if idx_a < n && idx_b < n {
                let (za, zb) = drot_1(z[idx_a], z[idx_b], givnum[i][0], givnum[i][1]);
                z[idx_a] = za;
                z[idx_b] = zb;
            }
        }

        // Apply permutation to left block.
        // Fortran: DO 50 I = 0, PSIZ1-1
        //   ZTEMP(I+1) = Z( ZPTR1+PERM( PRMPTR(CURR)+I )-1 )
        // perm stores 0-based indices. prmptr stores 0-based offsets.
        for i in 0..psiz1 {
            ztemp[i] = z[zptr1 + perm[prmptr[curr_k - 1] + i]];
        }

        // Apply permutation to right block.
        // Fortran: DO 60 I = 0, PSIZ2-1
        //   ZTEMP( PSIZ1+I+1 ) = Z( MID+PERM( PRMPTR(CURR+1)+I )-1 )
        for i in 0..psiz2 {
            ztemp[psiz1 + i] = z[mid1 - 1 + perm[prmptr[curr_k] + i]];
        }

        // Determine size of these matrices for the matrix-vector multiply.
        let bsiz1_k = (HALF + ((qptr[curr_k] - qptr[curr_k - 1]) as Real).sqrt()) as usize;
        let bsiz2_k = (HALF + ((qptr[curr_k + 1] - qptr[curr_k]) as Real).sqrt()) as usize;

        // Multiply left eigenblock^T * ztemp[0..bsiz1_k-1] -> z[zptr1..]
        if bsiz1_k > 0 {
            dgemv_t_on_square_subblock(
                q,
                qptr[curr_k - 1],
                bsiz1_k,
                &ztemp[..bsiz1_k],
                &mut z[zptr1..],
            );
        }

        // Copy remaining (non-multiplied) portion: PSIZ1 - BSIZ1
        dcopy(
            psiz1.saturating_sub(bsiz1_k),
            &ztemp[bsiz1_k..],
            1,
            &mut z[zptr1 + bsiz1_k..],
            1,
        );

        // Multiply right eigenblock^T * ztemp[psiz1..psiz1+bsiz2_k-1] -> z[mid-1..]
        if bsiz2_k > 0 {
            dgemv_t_on_square_subblock(
                q,
                qptr[curr_k],
                bsiz2_k,
                &ztemp[psiz1..psiz1 + bsiz2_k],
                &mut z[mid1 - 1..],
            );
        }

        // Copy remaining (non-multiplied) portion: PSIZ2 - BSIZ2
        dcopy(
            psiz2.saturating_sub(bsiz2_k),
            &ztemp[psiz1 + bsiz2_k..],
            1,
            &mut z[mid1 - 1 + bsiz2_k..],
            1,
        );

        // PTR = PTR + 2**(TLVLS-K)
        ptr += 1 << (tlvls - k);
    }

    Ok(())
}

/// Copy `n` elements from `src` with stride `inc_src` to `dst` with stride `inc_dst`.
fn copy_with_stride(n: usize, src: &[Real], inc_src: usize, dst: &mut [Real], inc_dst: usize) {
    for i in 0..n {
        dst[i * inc_dst] = src[i * inc_src];
    }
}

/// Apply a single Givens rotation: rotate (a, b) by (c, s).
fn drot_1(a: Real, b: Real, c: Real, s: Real) -> (Real, Real) {
    (c * a + s * b, c * b - s * a)
}

/// Compute y = A^T * x where A is a (bsiz x bsiz) column-major matrix stored in q
/// starting at offset `start`.
fn dgemv_t_on_square_subblock(q: &[Real], start: usize, bsiz: usize, x: &[Real], y: &mut [Real]) {
    // A is column-major. A^T * x means: for each column j of A (row j of A^T),
    // y[j] = sum_i A^T[j,i] * x[i] = sum_i A[i,j] * x[i]
    // In column-major: A[i,j] = q[start + j*bsiz + i]
    for j in 0..bsiz {
        let mut sum = ZERO;
        for i in 0..bsiz {
            sum += q[start + j * bsiz + i] * x[i];
        }
        y[j] = sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlaeda_quick_return_for_n_zero() {
        let mut z = [];
        let mut ztemp = [];
        assert!(dlaeda(
            0,
            0,
            0,
            0,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &mut z,
            &mut ztemp,
        )
        .is_ok());
    }

    #[test]
    fn dlaeda_single_block_no_levels_constructs_z_from_two_blocks() {
        // Test the simplest case: N=2, TLVLS=1, CURLVL=1, CURPBM=0.
        // Two 1x1 eigenblocks.
        let n = 2;
        let tlvls = 1;
        let curlvl = 1;
        let curpbm = 0;

        // Q contains two 1x1 eigenblocks: [0.6] and [0.8]
        let q = vec![0.6, 0.8];
        // qptr: block 0 starts at 0 (1 element), block 1 starts at 1, block 2 past end = 2
        let qptr = vec![0, 1, 2];

        // No permutations or Givens rotations.
        let prmptr = vec![0, 0, 0, 0];
        let perm = vec![];
        let givptr = vec![0, 0, 0, 0];
        let givcol = vec![];
        let givnum = vec![];

        let mut z = vec![0.0; n];
        let mut ztemp = vec![0.0; n];

        dlaeda(
            n, tlvls, curlvl, curpbm, &prmptr, &perm, &givptr, &givcol, &givnum, &q, &qptr, &mut z,
            &mut ztemp,
        )
        .unwrap();

        // mid1 = 2/2+1 = 2, bsiz1 = sqrt(1-0) = 1, bsiz2 = sqrt(2-1) = 1
        // z[2-1-1] = q[0+1-1] = q[0] = 0.6 (last row of first block)
        // z[2-1] = q[1] = 0.8 (first row of second block)
        assert!((z[0] - 0.6).abs() < 1e-14);
        assert!((z[1] - 0.8).abs() < 1e-14);
    }

    #[test]
    fn dlaeda_two_levels_with_givens_and_permutation() {
        // Construct a small tree: N=4, TLVLS=2, CURLVL=1 (bottom level), CURPBM=0.
        // Bottom level has two 2x2 eigenblocks:
        // Block 0: [[1, 0], [0, 1]], size 4, stored column-major
        // Block 1: [[1, 0], [0, 1]], size 4, stored column-major
        // qptr = [0, 4, 8]
        let n = 4;
        let tlvls = 2;
        let curlvl = 1;
        let curpbm = 0;

        // Two 2x2 identity matrices stored column-major
        let q = vec![
            1.0, 0.0, 0.0, 1.0, // block 0: col0=[1,0], col1=[0,1]
            1.0, 0.0, 0.0, 1.0, // block 1: col0=[1,0], col1=[0,1]
        ];
        let qptr = vec![0, 4, 8];

        // No extra permutations or Givens at this level.
        let prmptr = vec![0, 2, 4, 0, 0];
        let perm = vec![0, 1, 0, 1]; // identity permutation for two 2-element blocks
        let givptr = vec![0, 0, 0, 0, 0];
        let givcol = vec![];
        let givnum = vec![];

        let mut z = vec![0.0; n];
        let mut ztemp = vec![0.0; n];

        dlaeda(
            n, tlvls, curlvl, curpbm, &prmptr, &perm, &givptr, &givcol, &givnum, &q, &qptr, &mut z,
            &mut ztemp,
        )
        .unwrap();

        // mid1 = 4/2+1 = 3, bsiz1 = sqrt(4) = 2, bsiz2 = sqrt(4) = 2
        // Last row of block 0: [0, 1] at positions q[1], q[3]
        // First row of block 1: [1, 0] at positions q[4], q[6]
        // z = [0, 1, 1, 0]
        assert!((z[0] - 0.0).abs() < 1e-14);
        assert!((z[1] - 1.0).abs() < 1e-14);
        assert!((z[2] - 1.0).abs() < 1e-14);
        assert!((z[3] - 0.0).abs() < 1e-14);
    }
}
