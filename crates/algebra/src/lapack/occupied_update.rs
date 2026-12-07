//! Occupied-subspace update of an S-orthonormal orbital basis.
//!
//! Between full eigensolves of a closed-shell, zero-temperature SCF only the
//! occupied invariant subspace of each new Fock matrix is needed. With the
//! previous basis `C = [C_o C_v]`, `Cᵀ S C = I`, the Fock matrix in that basis
//! is
//!
//! ```text
//! Cᵀ F C = [[A, B], [Bᵀ, V]],
//! ```
//!
//! and the occupied subspace of `F` is spanned by `C_o + C_v X`, where the
//! virtual-by-occupied `X` solves the Riccati equation
//!
//! ```text
//! R(X) = Bᵀ + V X − X (A + B X) = 0.
//! ```
//!
//! The first-order (Stewart, Császár and Pulay) pseudo-diagonalization stops
//! at `X = −Bᵀ ⊘ D`, `D_ai = V_aa − A_ii`. Here the diagonally preconditioned
//! sweeps `X ← X − R(X) ⊘ D`, Pulay-extrapolated, continue until the step is a
//! small fraction of `max |X|`, so the update reproduces the eigensolver's
//! occupied subspace instead of perturbing the SCF trajectory. The rotated
//! basis `[C_o + C_v X, C_v − C_o Xᵀ]` keeps its two blocks exactly
//! S-orthogonal; each block is re-orthonormalized with the Cholesky factor of
//! its Gram matrix, `I + XᵀX` or `I + X Xᵀ`
//! (`dense_factor::orthonormalize_right`).
//!
//! Work at n = 2772 with 1554 occupied orbitals, all GEMM: 64 GFLOP for the
//! Fock blocks (only the lower triangles of the symmetric `A` and `V`), 15
//! per sweep (5 to 7 sweeps in SCF use) and 37 for the rotation. On an M4
//! Max an update takes 0.30-0.35 s with Accelerate against 0.85 s for the
//! occupied-vector eigensolve; on the portable path it takes 0.37-0.39 s at
//! 16 threads against 0.63 s, and 3.0 s at one thread against 2.5 s.

use super::dense_factor::orthonormalize_right;
use crate::blas_backend::dgemm;
use crate::timing::Timer;
use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayView2};

/// Acceptance limits for one update.
#[derive(Clone, Copy, Debug)]
pub struct OccupiedUpdateOptions {
    /// Converged once the largest sweep correction to `X` is at most this
    /// fraction of the first-order rotation `max |X|`, or `absolute_tolerance`.
    /// Its error then sits far below the SCF cycle's own density change.
    pub relative_tolerance: Real,
    pub absolute_tolerance: Real,
    pub max_sweeps: usize,
    /// Reject when the first-order rotation `max |X|` exceeds this.
    pub max_rotation: Real,
    /// Reject when `min V_aa − max A_ii` is at most this (Hartree).
    pub min_gap: Real,
}

/// What one accepted update did.
#[derive(Clone, Copy, Debug)]
pub struct OccupiedUpdateStats {
    pub sweeps: usize,
    pub first_order_rotation: Real,
    pub last_correction: Real,
    pub diagonal_gap: Real,
    /// Wall time of the Fock blocks, the sweeps and the basis rotation.
    pub blocks_ms: f64,
    pub sweeps_ms: f64,
    pub rotate_ms: f64,
}

/// Why an update was not applied. The caller falls back to a full solve.
#[derive(Clone, Copy, Debug)]
pub enum OccupiedUpdateRejection {
    SmallGap(Real),
    LargeRotation(Real),
    NotConverged(Real),
}

/// The retained basis and every buffer an update needs.
pub struct OccupiedSubspace {
    n: usize,
    nocc: usize,
    valid: bool,
    /// `n x n` row-major; column `j` is orbital `j`.
    basis: Array2<Real>,
    /// `F C`, then the rotated basis.
    next: Array2<Real>,
    a: Array2<Real>,
    bt: Array2<Real>,
    v: Array2<Real>,
    x: Array2<Real>,
    r: Array2<Real>,
    gram_o: Array2<Real>,
    gram_v: Array2<Real>,
    history_x: Vec<Array2<Real>>,
    history_f: Vec<Array2<Real>>,
}

/// Sweeps kept for the Pulay extrapolation of `X`.
const HISTORY: usize = 4;

impl Default for OccupiedSubspace {
    fn default() -> Self {
        Self::new()
    }
}

impl OccupiedSubspace {
    pub fn new() -> Self {
        let empty = || Array2::zeros((0, 0));
        Self {
            n: 0,
            nocc: 0,
            valid: false,
            basis: empty(),
            next: empty(),
            a: empty(),
            bt: empty(),
            v: empty(),
            x: empty(),
            r: empty(),
            gram_o: empty(),
            gram_v: empty(),
            history_x: Vec::new(),
            history_f: Vec::new(),
        }
    }

    /// Whether updates can beat the full eigensolve in this build: always with
    /// a vendor BLAS, which threads itself, but with the portable GEMMs only
    /// when `TB_THREADS` allows more than one worker (n = 2772: an update takes
    /// 3.0 s against 2.5 s for the occupied-vector solve at one thread, and
    /// 0.38 s against 0.63 s at 16).
    pub fn is_worthwhile() -> bool {
        let vendor_blas = cfg!(any(
            feature = "system-openblas",
            all(target_os = "macos", not(feature = "portable-math"))
        ));
        vendor_blas || crate::threading::requested_thread_budget().is_some_and(|threads| threads > 1)
    }

    pub fn is_ready(&self, n: usize, nocc: usize) -> bool {
        self.valid && self.n == n && self.nocc == nocc
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    /// Retain a complete S-orthonormal eigenbasis (columns ascending in
    /// energy) whose first `nocc` columns are occupied.
    pub fn capture(&mut self, coefficients: &Array2<Real>, nocc: usize) -> Result<()> {
        let n = coefficients.nrows();
        if coefficients.ncols() != n || nocc == 0 || nocc >= n {
            return Err(Error::InvalidInput(
                "occupied update: basis must be square with 0 < nocc < n".to_string(),
            ));
        }
        self.resize(n, nocc);
        self.basis.assign(coefficients);
        self.valid = true;
        Ok(())
    }

    fn resize(&mut self, n: usize, nocc: usize) {
        if self.n == n && self.nocc == nocc {
            return;
        }
        let nv = n - nocc;
        self.n = n;
        self.nocc = nocc;
        self.basis = Array2::zeros((n, n));
        self.next = Array2::zeros((n, n));
        self.a = Array2::zeros((nocc, nocc));
        self.bt = Array2::zeros((nv, nocc));
        self.v = Array2::zeros((nv, nv));
        self.x = Array2::zeros((nv, nocc));
        self.r = Array2::zeros((nv, nocc));
        self.gram_o = Array2::zeros((nocc, nocc));
        self.gram_v = Array2::zeros((nv, nv));
        self.history_x = (0..HISTORY).map(|_| Array2::zeros((nv, nocc))).collect();
        self.history_f = (0..HISTORY).map(|_| Array2::zeros((nv, nocc))).collect();
    }

    /// Rotate the retained basis onto the occupied subspace of `fock`, whose
    /// upper triangle is read (its lower triangle is overwritten with the
    /// mirror). On success `fock` receives the occupied orbitals in its first
    /// `nocc` columns and zeros after them, and `eigenvalues` the diagonal
    /// orbital-energy estimates, ascending within each block. On rejection the
    /// retained basis is invalidated and `fock` still holds the Fock matrix.
    pub fn update(
        &mut self,
        fock: &mut Array2<Real>,
        eigenvalues: &mut [Real],
        options: &OccupiedUpdateOptions,
    ) -> Result<std::result::Result<OccupiedUpdateStats, OccupiedUpdateRejection>> {
        let (n, no) = (self.n, self.nocc);
        if !self.valid {
            return Err(Error::InvalidInput(
                "occupied update: no retained basis".to_string(),
            ));
        }
        if fock.dim() != (n, n) || !fock.is_standard_layout() || eigenvalues.len() < n {
            return Err(Error::InvalidInput(
                "occupied update: Fock matrix or eigenvalue extent differs from the basis"
                    .to_string(),
            ));
        }
        let outcome = self.solve_rotation(fock, options)?;
        let mut stats = match outcome {
            Ok(stats) => stats,
            Err(rejection) => {
                self.valid = false;
                return Ok(Err(rejection));
            }
        };
        let rotate_started = Timer::start();
        self.write_eigenvalue_estimates(eigenvalues);
        self.rotate()?;
        copy_occupied_columns(&self.basis, no, fock);
        stats.rotate_ms = rotate_started.elapsed_ms();
        Ok(Ok(stats))
    }

    /// Fock blocks in the retained basis and the Riccati solution `X`.
    fn solve_rotation(
        &mut self,
        fock: &mut Array2<Real>,
        options: &OccupiedUpdateOptions,
    ) -> Result<std::result::Result<OccupiedUpdateStats, OccupiedUpdateRejection>> {
        let no = self.nocc;
        let blocks_started = Timer::start();
        mirror_triangle(fock, true);
        dgemm(1.0, fock.view(), self.basis.view(), 0.0, self.next.view_mut())?;
        {
            let c_o = self.basis.slice(s![.., ..no]);
            let c_v = self.basis.slice(s![.., no..]);
            let g_o = self.next.slice(s![.., ..no]);
            let g_v = self.next.slice(s![.., no..]);
            gemm_lower(c_o.t(), g_o, &mut self.a)?;
            dgemm(1.0, c_v.t(), g_o, 0.0, self.bt.view_mut())?;
            gemm_lower(c_v.t(), g_v, &mut self.v)?;
        }
        mirror_triangle(&mut self.a, false);
        mirror_triangle(&mut self.v, false);

        let diag_a = self.a.diag();
        let diag_v = self.v.diag();
        let homo = diag_a.iter().copied().fold(Real::NEG_INFINITY, Real::max);
        let lumo = diag_v.iter().copied().fold(Real::INFINITY, Real::min);
        let gap = lumo - homo;
        if !(gap > options.min_gap) {
            return Ok(Err(OccupiedUpdateRejection::SmallGap(gap)));
        }

        let (diag_a, diag_v) = (diag_a.to_vec(), diag_v.to_vec());
        let rotation = first_order_rotation(&self.bt, &diag_a, &diag_v, &mut self.x);
        if !(rotation <= options.max_rotation) {
            return Ok(Err(OccupiedUpdateRejection::LargeRotation(rotation)));
        }

        let tolerance = (options.relative_tolerance * rotation).max(options.absolute_tolerance);
        let blocks_ms = blocks_started.elapsed_ms();
        let sweeps_started = Timer::start();
        // Pulay (Anderson) extrapolation over the last HISTORY sweeps: each
        // sweep stores X_k and its preconditioned step f_k = −R(X_k) ⊘ D, and
        // the next X is Σ c_k (X_k + f_k) with Σ c_k = 1 minimizing |Σ c_k f_k|.
        let mut overlaps = [[0.0 as Real; HISTORY]; HISTORY];
        let mut stored = 0usize;
        let mut next_slot = 0usize;
        let mut correction = Real::INFINITY;
        for sweep in 1..=options.max_sweeps {
            // W = V − X B, R = Bᵀ + W X − X A: the same residual as
            // Bᵀ + V X − X (A + B X) with an nv x nv instead of an
            // no x no intermediate. The products leave R − Bᵀ in `r`.
            let w = &mut self.gram_v;
            par_copy(w, &self.v);
            dgemm(-1.0, self.x.view(), self.bt.t(), 1.0, w.view_mut())?;
            dgemm(1.0, w.view(), self.x.view(), 0.0, self.r.view_mut())?;
            dgemm(-1.0, self.x.view(), self.a.view(), 1.0, self.r.view_mut())?;

            let slot = next_slot;
            next_slot = (next_slot + 1) % HISTORY;
            stored = (stored + 1).min(HISTORY);
            let (step_max, dots) = sweep_step(
                &self.r,
                &self.bt,
                &self.x,
                &diag_a,
                &diag_v,
                &mut self.history_x,
                &mut self.history_f,
                slot,
                stored,
            );
            correction = step_max;
            if correction <= tolerance {
                combine(&mut self.x, &self.history_x, &self.history_f, &unit(slot));
                return Ok(Ok(OccupiedUpdateStats {
                    sweeps: sweep,
                    first_order_rotation: rotation,
                    last_correction: correction,
                    diagonal_gap: gap,
                    blocks_ms,
                    sweeps_ms: sweeps_started.elapsed_ms(),
                    rotate_ms: 0.0,
                }));
            }
            for (other, dot) in dots.iter().take(stored).enumerate() {
                overlaps[slot][other] = *dot;
                overlaps[other][slot] = *dot;
            }
            match pulay_coefficients(&overlaps, stored) {
                Some(coefficients) => {
                    combine(&mut self.x, &self.history_x, &self.history_f, &coefficients)
                }
                None => {
                    // Degenerate history: take the plain step and restart.
                    combine(&mut self.x, &self.history_x, &self.history_f, &unit(slot));
                    self.history_x.swap(0, slot);
                    self.history_f.swap(0, slot);
                    overlaps[0][0] = overlaps[slot][slot];
                    stored = 1;
                    next_slot = 1;
                }
            }
        }
        Ok(Err(OccupiedUpdateRejection::NotConverged(correction)))
    }

    /// `basis ← [C_o + C_v X, C_v − C_o Xᵀ]`, each block re-orthonormalized.
    /// The Fock blocks `A` and `V` serve as factor scratch.
    fn rotate(&mut self) -> Result<()> {
        let no = self.nocc;
        self.next.assign(&self.basis);
        {
            let c_o = self.basis.slice(s![.., ..no]);
            let c_v = self.basis.slice(s![.., no..]);
            let (next_o, next_v) = self.next.view_mut().split_at(ndarray::Axis(1), no);
            dgemm(1.0, c_v, self.x.view(), 1.0, next_o)?;
            dgemm(-1.0, c_o, self.x.t(), 1.0, next_v)?;
        }
        gemm_lower(self.x.t(), self.x.view(), &mut self.gram_o)?;
        gemm_lower(self.x.view(), self.x.t(), &mut self.gram_v)?;
        self.gram_o.diag_mut().map_inplace(|value| *value += 1.0);
        self.gram_v.diag_mut().map_inplace(|value| *value += 1.0);
        let (next_o, next_v) = self.next.view_mut().split_at(ndarray::Axis(1), no);
        orthonormalize_right(&mut self.gram_o, next_o, &mut self.a)?;
        orthonormalize_right(&mut self.gram_v, next_v, &mut self.v)?;
        std::mem::swap(&mut self.basis, &mut self.next);
        Ok(())
    }

    /// Diagonals of the occupied block `A + B X` and the virtual block
    /// `V − X B` of the rotated (not yet normalized) basis, each sorted.
    fn write_eigenvalue_estimates(&self, eigenvalues: &mut [Real]) {
        let no = self.nocc;
        let (occupied, virtuals) = eigenvalues[..self.n].split_at_mut(no);
        occupied
            .iter_mut()
            .zip(self.a.diag())
            .for_each(|(out, a)| *out = *a);
        virtuals
            .iter_mut()
            .zip(self.v.diag())
            .for_each(|(out, v)| *out = *v);
        for ((a, i), x) in self.x.indexed_iter() {
            let coupling = x * self.bt[[a, i]];
            occupied[i] += coupling;
            virtuals[a] -= coupling;
        }
        occupied.sort_unstable_by(Real::total_cmp);
        virtuals.sort_unstable_by(Real::total_cmp);
    }
}

/// Column width of the blocks `gemm_lower` computes.
const LOWER_BLOCK: usize = 256;

/// The lower triangle (and diagonal blocks) of `c = a b`, for symmetric
/// products: each column block is one GEMM over the rows at or below it,
/// about `(1 + LOWER_BLOCK / m) / 2` of the full product.
fn gemm_lower(a: ArrayView2<'_, Real>, b: ArrayView2<'_, Real>, c: &mut Array2<Real>) -> Result<()> {
    let m = c.nrows();
    for c0 in (0..m).step_by(LOWER_BLOCK) {
        let c1 = (c0 + LOWER_BLOCK).min(m);
        dgemm(
            1.0,
            a.slice(s![c0.., ..]),
            b.slice(s![.., c0..c1]),
            0.0,
            c.slice_mut(s![c0.., c0..c1]),
        )?;
    }
    Ok(())
}

/// Rows per chunk of the memory-bound passes. Reductions add the chunks'
/// partial results in order, so results do not depend on the worker count.
const PASS_ROWS: usize = 32;
/// Elements each worker of a memory-bound pass must be given.
const PASS_MIN_ELEMENTS: usize = 1 << 19;

/// A mutable buffer shared between the workers of a pass that touch disjoint
/// ranges of it.
#[derive(Clone, Copy)]
struct Shared<T>(*mut T);

// SAFETY: every pass hands each worker chunks whose element ranges are
// disjoint, and the owning array outlives the pass (it is borrowed for the
// whole call), so sharing the pointer is no more than splitting the slice.
unsafe impl<T: Send> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T> Shared<T> {
    fn new(data: &mut [T]) -> Self {
        Self(data.as_mut_ptr())
    }

    fn ptr(self) -> *mut T {
        self.0
    }

    /// `[start, end)` of the buffer.
    ///
    /// # Safety
    /// The range lies inside the buffer and no other live reference
    /// overlaps it.
    unsafe fn range<'a>(self, start: usize, end: usize) -> &'a mut [T] {
        // SAFETY: the caller guarantees the range is in bounds and unaliased.
        unsafe { std::slice::from_raw_parts_mut(self.ptr().add(start), end - start) }
    }
}

/// Run `body(chunk)` for `0..chunks`, spread over workers by `elements`.
fn for_chunks(chunks: usize, elements: usize, body: impl Fn(usize) + Sync) {
    let workers = crate::parallel::thread_count(chunks, elements, PASS_MIN_ELEMENTS);
    if workers <= 1 {
        (0..chunks).for_each(body);
        return;
    }
    crate::parallel::parallel_for(workers, |worker| {
        for chunk in (worker..chunks).step_by(workers) {
            body(chunk);
        }
    });
}

fn chunk_rows(chunk: usize, rows: usize) -> (usize, usize) {
    (chunk * PASS_ROWS, ((chunk + 1) * PASS_ROWS).min(rows))
}

fn contiguous<'a>(a: &'a Array2<Real>) -> &'a [Real] {
    a.as_slice().expect("update buffers are contiguous")
}

fn contiguous_mut<'a>(a: &'a mut Array2<Real>) -> &'a mut [Real] {
    a.as_slice_mut().expect("update buffers are contiguous")
}

/// `dst = src` for equally shaped row-major arrays.
fn par_copy(dst: &mut Array2<Real>, src: &Array2<Real>) {
    let (rows, cols) = dst.dim();
    assert_eq!(src.dim(), (rows, cols));
    let (from, to) = (contiguous(src), Shared::new(contiguous_mut(dst)));
    for_chunks(rows.div_ceil(PASS_ROWS), rows * cols, |chunk| {
        let (r0, r1) = chunk_rows(chunk, rows);
        // SAFETY: chunks cover disjoint row ranges of `dst`.
        let out = unsafe { to.range(r0 * cols, r1 * cols) };
        out.copy_from_slice(&from[r0 * cols..r1 * cols]);
    });
}

/// The first `no` columns of `basis` into `fock`, zeros in its remaining
/// columns.
fn copy_occupied_columns(basis: &Array2<Real>, no: usize, fock: &mut Array2<Real>) {
    let n = fock.nrows();
    let (from, to) = (contiguous(basis), Shared::new(contiguous_mut(fock)));
    for_chunks(n.div_ceil(PASS_ROWS), n * n, |chunk| {
        let (r0, r1) = chunk_rows(chunk, n);
        // SAFETY: chunks cover disjoint row ranges of `fock`.
        let out = unsafe { to.range(r0 * n, r1 * n) };
        for (row, out_row) in (r0..r1).zip(out.chunks_exact_mut(n)) {
            out_row[..no].copy_from_slice(&from[row * n..row * n + no]);
            out_row[no..].fill(0.0);
        }
    });
}

/// Copy the strict upper (`from_upper`) or lower triangle of a square
/// row-major array onto the other one, in 32 x 32 tiles, one tile row of the
/// destination per chunk.
fn mirror_triangle(a: &mut Array2<Real>, from_upper: bool) {
    const TILE: usize = 32;
    let n = a.nrows();
    let data = Shared::new(contiguous_mut(a));
    for_chunks(n.div_ceil(TILE), n * n / 2, |chunk| {
        let (r0, r1) = (chunk * TILE, ((chunk + 1) * TILE).min(n));
        let base = data.ptr();
        if from_upper {
            // Destination (j, i) with i < j in rows r0..r1.
            for i0 in (0..r1).step_by(TILE) {
                for j in r0..r1 {
                    for i in i0..(i0 + TILE).min(j) {
                        // SAFETY: (j, i) and (i, j) are inside the n x n
                        // allocation. Chunks write only destination elements
                        // of their own rows `r0..r1` and read only source
                        // elements, which no chunk writes.
                        unsafe { *base.add(j * n + i) = *base.add(i * n + j) };
                    }
                }
            }
        } else {
            // Destination (i, j) with j > i in rows r0..r1.
            for j0 in (r0..n).step_by(TILE) {
                for i in r0..r1 {
                    for j in j0.max(i + 1)..(j0 + TILE).min(n) {
                        // SAFETY: as above, with the roles of the triangles
                        // exchanged.
                        unsafe { *base.add(i * n + j) = *base.add(j * n + i) };
                    }
                }
            }
        }
    });
}

/// `x = −Bᵀ ⊘ D` with `D_ai = V_aa − A_ii`; returns `max |x|`.
fn first_order_rotation(
    bt: &Array2<Real>,
    diag_a: &[Real],
    diag_v: &[Real],
    x: &mut Array2<Real>,
) -> Real {
    let (rows, cols) = x.dim();
    let chunks = rows.div_ceil(PASS_ROWS);
    let mut maxima = vec![0.0 as Real; chunks];
    let (bt, out, partial) = (contiguous(bt), Shared::new(contiguous_mut(x)), Shared::new(&mut maxima));
    for_chunks(chunks, rows * cols, |chunk| {
        let (r0, r1) = chunk_rows(chunk, rows);
        // SAFETY: chunks cover disjoint row ranges of `x` and distinct entries
        // of `maxima`.
        let (out, slot) = unsafe { (out.range(r0 * cols, r1 * cols), partial.range(chunk, chunk + 1)) };
        let mut largest: Real = 0.0;
        for (a, (out_row, bt_row)) in (r0..r1).zip(out.chunks_exact_mut(cols).zip(bt[r0 * cols..r1 * cols].chunks_exact(cols))) {
            for ((value, coupling), a_ii) in out_row.iter_mut().zip(bt_row).zip(diag_a) {
                *value = -coupling / (diag_v[a] - a_ii);
                largest = largest.max(value.abs());
            }
        }
        slot[0] = largest;
    });
    maxima.into_iter().fold(0.0, Real::max)
}

fn unit(slot: usize) -> [Real; HISTORY] {
    let mut coefficients = [0.0; HISTORY];
    coefficients[slot] = 1.0;
    coefficients
}

/// One sweep's step: `f = −(r + Bᵀ) ⊘ D` into `history_f[slot]`, `x` into
/// `history_x[slot]`; returns `max |f|` and the dot products of `f` with the
/// first `stored` stored steps.
#[allow(clippy::too_many_arguments)]
fn sweep_step(
    r: &Array2<Real>,
    bt: &Array2<Real>,
    x: &Array2<Real>,
    diag_a: &[Real],
    diag_v: &[Real],
    history_x: &mut [Array2<Real>],
    history_f: &mut [Array2<Real>],
    slot: usize,
    stored: usize,
) -> (Real, [Real; HISTORY]) {
    let (rows, cols) = x.dim();
    let chunks = rows.div_ceil(PASS_ROWS);
    let mut results = vec![(0.0 as Real, [0.0 as Real; HISTORY]); chunks];
    let (r, bt, x) = (contiguous(r), contiguous(bt), contiguous(x));
    let stored_x = Shared::new(contiguous_mut(&mut history_x[slot]));
    let steps: Vec<Shared<Real>> = history_f
        .iter_mut()
        .map(|step| Shared::new(contiguous_mut(step)))
        .collect();
    let partial = Shared::new(&mut results);
    for_chunks(chunks, rows * cols, |chunk| {
        let (r0, r1) = chunk_rows(chunk, rows);
        let (e0, e1) = (r0 * cols, r1 * cols);
        // SAFETY: chunks cover disjoint row ranges of `history_x[slot]` and
        // `history_f[slot]` and distinct entries of `results`.
        let (kept, step, result) = unsafe {
            (
                stored_x.range(e0, e1),
                steps[slot].range(e0, e1),
                &mut partial.range(chunk, chunk + 1)[0],
            )
        };
        kept.copy_from_slice(&x[e0..e1]);
        let mut largest: Real = 0.0;
        for a in r0..r1 {
            let base = (a - r0) * cols;
            for i in 0..cols {
                let value = -(r[e0 + base + i] + bt[e0 + base + i]) / (diag_v[a] - diag_a[i]);
                step[base + i] = value;
                largest = largest.max(value.abs());
            }
        }
        result.0 = largest;
        for other in 0..stored {
            result.1[other] = if other == slot {
                step.iter().map(|v| v * v).sum()
            } else {
                // SAFETY: `other != slot`, so this range of `history_f[other]`
                // is read by this worker only and written by nobody.
                let step_other = unsafe { steps[other].range(e0, e1) };
                step.iter().zip(step_other.iter()).map(|(u, v)| u * v).sum()
            };
        }
    });
    let mut largest: Real = 0.0;
    let mut dots = [0.0 as Real; HISTORY];
    for (chunk_max, chunk_dots) in results {
        largest = largest.max(chunk_max);
        for (total, part) in dots.iter_mut().zip(chunk_dots) {
            *total += part;
        }
    }
    (largest, dots)
}

/// `x = Σ_k c_k (X_k + f_k)` over the stored sweeps.
fn combine(
    x: &mut Array2<Real>,
    history_x: &[Array2<Real>],
    history_f: &[Array2<Real>],
    coefficients: &[Real; HISTORY],
) {
    let (rows, cols) = x.dim();
    let out = Shared::new(contiguous_mut(x));
    let used: Vec<(Real, &[Real], &[Real])> = coefficients
        .iter()
        .enumerate()
        .filter(|(_, c)| **c != 0.0)
        .map(|(k, c)| (*c, contiguous(&history_x[k]), contiguous(&history_f[k])))
        .collect();
    for_chunks(rows.div_ceil(PASS_ROWS), rows * cols, |chunk| {
        let (r0, r1) = chunk_rows(chunk, rows);
        let (e0, e1) = (r0 * cols, r1 * cols);
        // SAFETY: chunks cover disjoint row ranges of `x`.
        let out = unsafe { out.range(e0, e1) };
        out.fill(0.0);
        for (c, kept, step) in &used {
            for ((value, k), f) in out.iter_mut().zip(&kept[e0..e1]).zip(&step[e0..e1]) {
                *value += c * (k + f);
            }
        }
    });
}

/// Coefficients `c` (summing to one) minimizing `cᵀ G c` over the first
/// `count` stored steps, or `None` when the bordered system is singular.
fn pulay_coefficients(
    overlaps: &[[Real; HISTORY]; HISTORY],
    count: usize,
) -> Option<[Real; HISTORY]> {
    let size = count + 1;
    let scale = (0..count).map(|k| overlaps[k][k]).fold(0.0, Real::max);
    if !(scale > 0.0) {
        return None;
    }
    let mut system = [[0.0 as Real; HISTORY + 2]; HISTORY + 1];
    for i in 0..count {
        for j in 0..count {
            system[i][j] = overlaps[i][j] / scale;
        }
        system[i][count] = 1.0;
        system[count][i] = 1.0;
    }
    system[count][size] = 1.0;
    for column in 0..size {
        let pivot = (column..size)
            .max_by(|&p, &q| system[p][column].abs().total_cmp(&system[q][column].abs()))?;
        if system[pivot][column].abs() < 1e-14 {
            return None;
        }
        system.swap(column, pivot);
        for row in 0..size {
            if row != column {
                let factor = system[row][column] / system[column][column];
                for k in column..=size {
                    system[row][k] -= factor * system[column][k];
                }
            }
        }
    }
    let mut coefficients = [0.0; HISTORY];
    for k in 0..count {
        coefficients[k] = system[k][size] / system[k][k];
    }
    Some(coefficients)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::lapack::GeneralizedEigenSolver;

    fn matrix(n: usize, seed: u64) -> Array2<Real> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let raw = Array2::from_shape_fn((n, n), |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as Real / (1u64 << 53) as Real - 0.5
        });
        &raw + &raw.t()
    }

    fn pencil(n: usize) -> (Array2<Real>, Array2<Real>) {
        let mut fock = matrix(n, 3);
        for i in 0..n {
            fock[[i, i]] += 2.0 * i as Real / n as Real;
        }
        let mut overlap = 0.02 * matrix(n, 5);
        for i in 0..n {
            overlap[[i, i]] = 1.0;
        }
        (fock, overlap)
    }

    fn density(c: &Array2<Real>, nocc: usize) -> Array2<Real> {
        let c_o = c.slice(s![.., ..nocc]);
        c_o.dot(&c_o.t())
    }

    #[test]
    fn update_reproduces_the_occupied_subspace_of_a_perturbed_fock() -> Result<()> {
        let (n, nocc) = (48, 20);
        let (fock, overlap) = pencil(n);
        let mut solver = GeneralizedEigenSolver::new(n, crate::lapack::GeneralizedEigenAlgorithm::Sygvd)?;
        solver.prepare_overlap(&overlap)?;
        let mut c = fock.clone();
        let mut w = ndarray::Array1::zeros(n);
        solver.solve_values_into_prepared_in_place(&mut c, &mut w)?;

        let mut subspace = OccupiedSubspace::new();
        subspace.capture(&c, nocc)?;
        let perturbed = &fock + &(1e-3 * matrix(n, 7));

        let mut reference = perturbed.clone();
        solver.solve_values_into_prepared_in_place(&mut reference, &mut w)?;

        let mut updated = perturbed.clone();
        let mut estimates = vec![0.0; n];
        let options = OccupiedUpdateOptions {
            relative_tolerance: 0.0,
            absolute_tolerance: 1e-13,
            max_sweeps: 30,
            max_rotation: 0.2,
            min_gap: 1e-3,
        };
        let stats = subspace
            .update(&mut updated, &mut estimates, &options)?
            .expect("small perturbation is accepted");
        assert!(stats.sweeps >= 2);
        let error = (&density(&updated, nocc) - &density(&reference, nocc))
            .iter()
            .fold(0.0 as Real, |m, v| m.max(v.abs()));
        assert!(error < 1e-11, "max |dP| = {error:e}");
        let s_c = overlap.dot(&updated.slice(s![.., ..nocc]));
        let gram = updated.slice(s![.., ..nocc]).t().dot(&s_c);
        let orth = (&gram - &Array2::<Real>::eye(nocc))
            .iter()
            .fold(0.0 as Real, |m, v| m.max(v.abs()));
        assert!(orth < 1e-12, "orthonormality {orth:e}");
        assert!(updated.slice(s![.., nocc..]).iter().all(|v| *v == 0.0));
        Ok(())
    }
}

#[cfg(test)]
mod timing_tests {
    use super::*;
    use crate::lapack::GeneralizedEigenSolver;

    fn random(rows: usize, cols: usize, seed: u64) -> Array2<Real> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        Array2::from_shape_fn((rows, cols), |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as Real / (1u64 << 53) as Real - 0.5
        })
    }

    fn best_ms(reps: usize, mut run: impl FnMut()) -> f64 {
        (0..reps)
            .map(|_| {
                let started = Timer::start();
                run();
                started.elapsed_ms()
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// `OCC_TIMING_N=2772 cargo test --release -p algebra --lib occupied_update_timing -- --ignored --nocapture`
    #[test]
    #[ignore = "timing harness"]
    fn occupied_update_timing() -> Result<()> {
        let n: usize = std::env::var("OCC_TIMING_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2772);
        let no = n * 37 / 66;
        let nv = n - no;
        let basis = random(n, n, 1);
        let fock = random(n, n, 2);
        let x = random(nv, no, 3);
        let y = random(no, no, 4);
        let mut out = Array2::zeros((n, n));
        let c_o = basis.slice(s![.., ..no]);
        let c_v = basis.slice(s![.., no..]);
        let shapes: Vec<(&str, ArrayView2<'_, Real>, ArrayView2<'_, Real>)> = vec![
            ("F C", fock.view(), basis.view()),
            ("C_o' G_o", c_o.t(), c_o),
            ("C_v' G_o", c_v.t(), c_o),
            ("C_v' G_v", c_v.t(), c_v),
            ("B X", x.t(), x.view()),
            ("V X", y.slice(s![..nv, ..nv]), x.view()),
            ("X Y", x.view(), y.view()),
            ("C_v X", c_v, x.view()),
            ("C_o X'", c_o, x.t()),
            ("X' X", x.t(), x.view()),
            ("X X'", x.view(), x.t()),
        ];
        for (label, a, b) in shapes {
            let (m, k, cols) = (a.nrows(), a.ncols(), b.ncols());
            let mut c = out.slice_mut(s![..m, ..cols]);
            let ms = best_ms(2, || dgemm(1.0, a, b, 0.0, c.view_mut()).unwrap());
            let gflop = 2.0 * (m * k * cols) as f64 / 1e9;
            eprintln!(
                "OCC_GEMM {label:9} {m}x{cols}x{k} {ms:8.1} ms {:6.1} GFLOP/s",
                gflop / ms * 1e3
            );
        }
        let mut lower = Array2::zeros((no, no));
        let ms = best_ms(2, || gemm_lower(c_o.t(), c_o, &mut lower).unwrap());
        eprintln!("OCC_LOWER C_o' G_o {no}x{no}x{n} {ms:8.1} ms (full-product rate {:.1} GFLOP/s)", 2.0 * (no * no * n) as f64 / ms / 1e6);
        let mut w = Array2::zeros((nv, nv));
        let ms = best_ms(2, || dgemm(-1.0, x.view(), x.t(), 1.0, w.view_mut()).unwrap());
        eprintln!("OCC_GEMM X B {nv}x{nv}x{no} {ms:8.1} ms {:.1} GFLOP/s", 2.0 * (nv * nv * no) as f64 / ms / 1e6);
        let mut gram = random(no, no, 5);
        gram = gram.t().dot(&gram) / no as Real;
        gram.diag_mut().map_inplace(|v| *v += 1.0);
        let mut scratch = Array2::zeros((0, 0));
        let ms = best_ms(2, || {
            let mut g = gram.clone();
            let mut b = basis.slice(s![.., ..no]).to_owned();
            orthonormalize_right(&mut g, b.view_mut(), &mut scratch).unwrap();
        });
        eprintln!("OCC_ORTHONORMALIZE {n}x{no} {ms:.1} ms (factor + triangular product)");

        // A full update on a pencil whose Fock matrix moves by 1e-3.
        let mut fock = random(n, n, 6);
        fock = &fock + &fock.t();
        for i in 0..n {
            fock[[i, i]] += 8.0 * i as Real / n as Real;
        }
        let overlap = Array2::from_shape_fn((n, n), |(i, j)| 0.6_f64.powi(i.abs_diff(j) as i32));
        let mut solver =
            GeneralizedEigenSolver::new(n, crate::lapack::GeneralizedEigenAlgorithm::Sygvd)?;
        solver.prepare_overlap(&overlap)?;
        let mut c = fock.clone();
        let mut w = ndarray::Array1::zeros(n);
        solver.solve_values_into_prepared_in_place(&mut c, &mut w)?;
        let mut subspace = OccupiedSubspace::new();
        let options = OccupiedUpdateOptions {
            relative_tolerance: 1.0e-5,
            absolute_tolerance: 1.0e-12,
            max_sweeps: 24,
            max_rotation: 0.3,
            min_gap: 1.0e-3,
        };
        let delta = random(n, n, 7);
        let perturbed = &fock + &(1e-4 * (&delta + &delta.t()));
        for _ in 0..2 {
            subspace.capture(&c, no)?;
            let mut updated = perturbed.clone();
            let mut estimates = vec![0.0; n];
            let started = Timer::start();
            let stats = subspace.update(&mut updated, &mut estimates, &options)?;
            eprintln!("OCC_UPDATE total_ms={:.1} {stats:?}", started.elapsed_ms());
        }
        Ok(())
    }
}
