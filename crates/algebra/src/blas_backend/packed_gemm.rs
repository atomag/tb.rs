//! Register-blocked DGEMM for targets without a tuned vendor kernel.
//!
//! wasm32 is the target this exists for. faer's wasm path uses a 6x4 simd128
//! microkernel with unfused multiply-add and sends small products to a scalar
//! nano-gemm kernel. This kernel keeps a 4x8 tile of `C` (sixteen two-lane
//! accumulators) in registers, packs zero-padded panels of `A` and `B`, and
//! uses [`Madd`], which becomes a relaxed fused multiply-add when the wasm
//! build enables `relaxed-simd`.
//!
//! The kernel is written with portable `std::simd`, so native tests check it
//! against faer. Summation order differs from faer, so results agree to
//! rounding, not bitwise.

use crate::Madd;
use crate::Real;
use ndarray::{ArrayView2, ArrayViewMut2};
use std::cell::RefCell;
use std::simd::Simd;

type V2 = Simd<Real, 2>;

/// Rows of `C` per microkernel tile.
const MR: usize = 4;
/// Columns of `C` per microkernel tile (four two-lane vectors).
const NR: usize = 8;
/// Depth of one packed panel.
const KC: usize = 256;
/// Rows of `A` packed per block.
const MC: usize = 128;
/// Columns of `B` packed per block.
const NC: usize = 2048;

thread_local! {
    static SCRATCH: RefCell<(Vec<Real>, Vec<Real>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// `C += alpha * A * B` for any strides. `C` must not alias `A` or `B`.
pub(crate) fn packed_dgemm_add(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    mut c: ArrayViewMut2<'_, Real>,
) {
    let (m, k, n) = (a.nrows(), a.ncols(), b.ncols());
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let [c_rs, c_cs] = *c.strides() else { unreachable!("rank-two view") };
    let c_base = c.as_mut_ptr();
    SCRATCH.with(|scratch| {
        let (packed_a, packed_b) = &mut *scratch.borrow_mut();
        for jc in (0..n).step_by(NC) {
            let nc = NC.min(n - jc);
            for pc in (0..k).step_by(KC) {
                let kc = KC.min(k - pc);
                pack_b(b, pc, kc, jc, nc, packed_b);
                for ic in (0..m).step_by(MC) {
                    let mc = MC.min(m - ic);
                    pack_a(a, ic, mc, pc, kc, alpha, packed_a);
                    for jr in (0..nc).step_by(NR) {
                        let nr = NR.min(nc - jr);
                        let b_panel = &packed_b[(jr / NR) * kc * NR..][..kc * NR];
                        for ir in (0..mc).step_by(MR) {
                            let mr = MR.min(mc - ir);
                            let a_panel = &packed_a[(ir / MR) * kc * MR..][..kc * MR];
                            let tile = microkernel(kc, a_panel, b_panel);
                            for (row, values) in tile.iter().enumerate().take(mr) {
                                let i = (ic + ir + row) as isize;
                                for (col, value) in values.iter().enumerate().take(nr) {
                                    let j = (jc + jr + col) as isize;
                                    // SAFETY: (i, j) is a logical element of `c`,
                                    // and `c` does not alias the packed inputs.
                                    unsafe { *c_base.offset(i * c_rs + j * c_cs) += *value };
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

/// `alpha * A[ic.., pc..]` as MR-row panels, `[panel][k][row]`, zero-padded.
fn pack_a(
    a: ArrayView2<'_, Real>,
    ic: usize,
    mc: usize,
    pc: usize,
    kc: usize,
    alpha: Real,
    out: &mut Vec<Real>,
) {
    let panels = mc.div_ceil(MR);
    out.clear();
    out.resize(panels * kc * MR, 0.0);
    let [rs, cs] = *a.strides() else { unreachable!("rank-two view") };
    let base = a.as_ptr();
    for panel in 0..panels {
        let rows = MR.min(mc - panel * MR);
        let dst = &mut out[panel * kc * MR..][..kc * MR];
        for row in 0..rows {
            let i = (ic + panel * MR + row) as isize;
            for p in 0..kc {
                // SAFETY: i < m and pc + p < k index a logical element of `a`.
                let value = unsafe { *base.offset(i * rs + (pc + p) as isize * cs) };
                dst[p * MR + row] = alpha * value;
            }
        }
    }
}

/// `B[pc.., jc..]` as NR-column panels, `[panel][k][col]`, zero-padded.
fn pack_b(b: ArrayView2<'_, Real>, pc: usize, kc: usize, jc: usize, nc: usize, out: &mut Vec<Real>) {
    let panels = nc.div_ceil(NR);
    out.clear();
    out.resize(panels * kc * NR, 0.0);
    let [rs, cs] = *b.strides() else { unreachable!("rank-two view") };
    let base = b.as_ptr();
    for panel in 0..panels {
        let cols = NR.min(nc - panel * NR);
        let dst = &mut out[panel * kc * NR..][..kc * NR];
        for p in 0..kc {
            let row = (pc + p) as isize * rs;
            let first = (jc + panel * NR) as isize;
            let target = &mut dst[p * NR..p * NR + cols];
            if cs == 1 {
                // SAFETY: the `cols` contiguous elements starting at
                // (pc + p, jc + panel * NR) lie inside row pc + p of `b`.
                let source = unsafe { std::slice::from_raw_parts(base.offset(row + first), cols) };
                target.copy_from_slice(source);
            } else {
                for (col, value) in target.iter_mut().enumerate() {
                    // SAFETY: pc + p < k and the column index is < n.
                    *value = unsafe { *base.offset(row + (first + col as isize) * cs) };
                }
            }
        }
    }
}

/// One MRxNR tile of `A_panel * B_panel` over `kc` steps.
#[inline(always)]
fn microkernel(kc: usize, a: &[Real], b: &[Real]) -> [[Real; NR]; MR] {
    let mut acc = [[V2::splat(0.0); NR / 2]; MR];
    for p in 0..kc {
        let bp = &b[p * NR..p * NR + NR];
        let bv = [
            V2::from_slice(&bp[0..2]),
            V2::from_slice(&bp[2..4]),
            V2::from_slice(&bp[4..6]),
            V2::from_slice(&bp[6..8]),
        ];
        let ap = &a[p * MR..p * MR + MR];
        for row in 0..MR {
            let ar = V2::splat(ap[row]);
            for (vector, column) in acc[row].iter_mut().zip(bv) {
                *vector = ar.madd(column, *vector);
            }
        }
    }
    let mut tile = [[0.0; NR]; MR];
    for row in 0..MR {
        for (chunk, vector) in tile[row].chunks_exact_mut(2).zip(acc[row]) {
            chunk.copy_from_slice(vector.as_array());
        }
    }
    tile
}

#[cfg(test)]
mod tests {
    use super::packed_dgemm_add;
    use ndarray::{Array2, ShapeBuilder};

    fn pseudo_random(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
        let mut state = seed;
        Array2::from_shape_fn((rows, cols), |_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        })
    }

    #[test]
    fn matches_reference_for_edge_shapes_and_strides() {
        for &(m, k, n) in &[(1, 1, 1), (3, 5, 7), (4, 8, 8), (17, 300, 9), (130, 33, 2050), (5, 257, 12)] {
            let a = pseudo_random(m, k, 1 + m as u64);
            let b = pseudo_random(k, n, 2 + n as u64);
            let reference = a.dot(&b);
            // Row-major output and a column-major transpose view of the inputs.
            let mut c = Array2::<f64>::from_elem((m, n), 0.25);
            packed_dgemm_add(2.0, a.view(), b.view(), c.view_mut());
            let at = a.t().to_owned();
            let mut c_t = Array2::<f64>::zeros((m, n).f());
            packed_dgemm_add(1.0, at.t(), b.view(), c_t.view_mut());
            for i in 0..m {
                for j in 0..n {
                    let scale = 1.0 + reference[[i, j]].abs() * k as f64;
                    assert!((c[[i, j]] - (0.25 + 2.0 * reference[[i, j]])).abs() < 1e-13 * scale);
                    assert!((c_t[[i, j]] - reference[[i, j]]).abs() < 1e-13 * scale);
                }
            }
        }
    }
}
