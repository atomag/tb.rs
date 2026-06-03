use crate::error::{Error, Result};
use crate::lapack;
use ndarray::{s, Array1, Array2};

const BROYDEN_HISTORY_GROWTH_CHUNK: usize = 8;
const BROYDEN_CACHE_RESIDENT_MIN_HISTORY: usize = 8;
const BROYDEN_CACHE_RESIDENT_MAX_HISTORY: usize = 32;
const BROYDEN_CACHE_RESIDENT_TARGET_BYTES: usize = 256 * 1024;
const BROYDEN_CACHE_RESIDENT_AUTO_THRESHOLD: usize = 768;

/// Mixer trait for SCF convergence acceleration.
///
/// This mirrors tblite's mixer phase ordering:
/// 1. `next()` prepares the next mixed iterate from the previously stored state
/// 2. `get()` returns that mixed iterate to seed the current SCF cycle
/// 3. `set()` stores the iterate used to build the current Fock matrix
/// 4. `diff()` records the fresh post-diagonalization state and mixer residual
pub trait Mixer {
    /// Advance the internal mixer state to the next iterate.
    fn next(&mut self) -> Result<()>;

    /// Store the vector used as input for the current SCF cycle.
    fn set(&mut self, vector: &Array1<f64>);

    /// Store the fresh output state and residual against the stored input.
    fn diff(&mut self, vector: &Array1<f64>);

    /// Get the mixed vector prepared by `next()`.
    fn get(&self) -> Array1<f64>;

    /// Write the mixed vector into caller-owned storage.
    fn write_into(&self, out: &mut Array1<f64>);

    /// Store one contiguous segment of the vector used as input for the current SCF cycle.
    fn set_segment(&mut self, offset: usize, values: &[f64]);

    /// Store one contiguous segment of the fresh output state and residual.
    fn diff_segment(&mut self, offset: usize, values: &[f64]);

    /// Write one contiguous segment of the mixed vector into caller-owned storage.
    fn write_segment(&self, offset: usize, out: &mut [f64]);

    /// Finalize any mixer state updates after segmented residual input.
    fn finalize_diff(&mut self) {}

    /// Get the current mixer error estimate.
    fn get_error(&self) -> f64;

    /// Provide an optional HOMO-LUMO gap estimate for gap-aware DIIS guards.
    fn set_gap(&mut self, _gap: Option<f64>) {}

    /// Reset the mixer state.
    fn reset(&mut self);
}

fn rms_norm(vector: &Array1<f64>) -> f64 {
    if vector.is_empty() {
        0.0
    } else {
        (vector.dot(vector) / vector.len() as f64).sqrt()
    }
}

fn assign_segment(target: &mut Array1<f64>, offset: usize, values: &[f64]) {
    let end = offset + values.len();
    debug_assert!(end <= target.len());
    for (slot, value) in target
        .slice_mut(s![offset..end])
        .iter_mut()
        .zip(values.iter().copied())
    {
        *slot = value;
    }
}

fn diff_segment(target: &mut Array1<f64>, source: &Array1<f64>, offset: usize, values: &[f64]) {
    let end = offset + values.len();
    debug_assert!(end <= target.len());
    debug_assert!(end <= source.len());
    for ((slot, src), value) in target
        .slice_mut(s![offset..end])
        .iter_mut()
        .zip(source.slice(s![offset..end]).iter().copied())
        .zip(values.iter().copied())
    {
        *slot = value - src;
    }
}

fn write_segment(source: &Array1<f64>, offset: usize, out: &mut [f64]) {
    let end = offset + out.len();
    debug_assert!(end <= source.len());
    for (slot, value) in out
        .iter_mut()
        .zip(source.slice(s![offset..end]).iter().copied())
    {
        *slot = value;
    }
}

/// Modified Broyden mixer translated from tblite's `broyden.f90`.
pub struct BroydenMixer {
    ndim: usize,
    memory: usize,
    history_capacity: usize,
    iter: usize,
    damp: f64,
    df: Vec<f64>,
    u: Vec<f64>,
    a: Vec<f64>,
    dq: Array1<f64>,
    dqlast: Array1<f64>,
    qlast_in: Array1<f64>,
    omega: Vec<f64>,
    q_in: Array1<f64>,
    beta_workspace: Vec<f64>,
    c_workspace: Vec<f64>,
    pivot_workspace: Vec<usize>,
}

impl BroydenMixer {
    pub fn new(dim: usize, memory: usize, damping: f64) -> Self {
        let memory = memory.max(1);
        Self {
            ndim: dim,
            memory,
            history_capacity: 0,
            iter: 0,
            damp: damping,
            df: Vec::new(),
            u: Vec::new(),
            a: Vec::new(),
            dq: Array1::zeros(dim),
            dqlast: Array1::zeros(dim),
            qlast_in: Array1::zeros(dim),
            omega: Vec::new(),
            q_in: Array1::zeros(dim),
            beta_workspace: Vec::new(),
            c_workspace: Vec::new(),
            pivot_workspace: Vec::new(),
        }
    }

    pub(crate) fn cache_resident_memory_limit(dim: usize, requested: usize) -> usize {
        let requested = requested.max(1);
        if requested <= BROYDEN_CACHE_RESIDENT_MAX_HISTORY {
            return requested;
        }

        let mut limit = BROYDEN_CACHE_RESIDENT_MAX_HISTORY;
        while limit > BROYDEN_CACHE_RESIDENT_MIN_HISTORY
            && Self::history_working_set_bytes(dim, limit) > BROYDEN_CACHE_RESIDENT_TARGET_BYTES
        {
            limit /= 2;
        }
        requested.min(limit.max(BROYDEN_CACHE_RESIDENT_MIN_HISTORY))
    }

    pub(crate) fn cache_resident_auto_memory_limit(dim: usize, requested: usize) -> usize {
        let requested = requested.max(1);
        if requested < BROYDEN_CACHE_RESIDENT_AUTO_THRESHOLD {
            requested
        } else {
            Self::cache_resident_memory_limit(dim, requested)
        }
    }

    fn history_working_set_bytes(dim: usize, memory: usize) -> usize {
        let scalar_bytes = std::mem::size_of::<f64>();
        let column_history = 2usize.saturating_mul(dim).saturating_mul(memory);
        let square_history = 2usize.saturating_mul(memory).saturating_mul(memory);
        let vectors = 2usize.saturating_mul(dim);
        let weights = 3usize.saturating_mul(memory);
        column_history
            .saturating_add(square_history)
            .saturating_add(vectors)
            .saturating_add(weights)
            .saturating_mul(scalar_bytes)
    }

    pub fn set_damping(&mut self, damping: f64) {
        self.damp = damping;
    }

    fn clear_history_preserve_current_state(&mut self) {
        self.iter = 0;
        self.df.fill(0.0);
        self.u.fill(0.0);
        self.a.fill(0.0);
        self.dqlast.fill(0.0);
        self.qlast_in.fill(0.0);
        self.omega.fill(0.0);
        self.beta_workspace.fill(0.0);
        self.c_workspace.fill(0.0);
        self.pivot_workspace.fill(0);
    }

    fn ensure_history_capacity(&mut self, required: usize) {
        let required = required.min(self.memory);
        if required <= self.history_capacity {
            return;
        }
        let new_capacity = required
            .max(BROYDEN_HISTORY_GROWTH_CHUNK)
            .div_ceil(BROYDEN_HISTORY_GROWTH_CHUNK)
            .saturating_mul(BROYDEN_HISTORY_GROWTH_CHUNK)
            .min(self.memory);
        let old_capacity = self.history_capacity;

        Self::resize_column_history(&mut self.df, self.ndim, old_capacity, new_capacity);
        Self::resize_column_history(&mut self.u, self.ndim, old_capacity, new_capacity);
        Self::resize_square_history(&mut self.a, old_capacity, new_capacity);
        self.omega.resize(new_capacity, 0.0);
        self.beta_workspace.resize(new_capacity * new_capacity, 0.0);
        self.c_workspace.resize(new_capacity, 0.0);
        self.pivot_workspace.resize(new_capacity, 0);
        self.history_capacity = new_capacity;
    }

    fn resize_column_history(
        values: &mut Vec<f64>,
        ndim: usize,
        old_capacity: usize,
        new_capacity: usize,
    ) {
        let mut resized = vec![0.0; ndim * new_capacity];
        for col in 0..old_capacity {
            let old_start = col * ndim;
            let new_start = col * ndim;
            resized[new_start..new_start + ndim]
                .copy_from_slice(&values[old_start..old_start + ndim]);
        }
        *values = resized;
    }

    fn resize_square_history(values: &mut Vec<f64>, old_capacity: usize, new_capacity: usize) {
        let mut resized = vec![0.0; new_capacity * new_capacity];
        for row in 0..old_capacity {
            for col in 0..old_capacity {
                resized[Self::square_index(new_capacity, row, col)] =
                    values[Self::square_index(old_capacity, row, col)];
            }
        }
        *values = resized;
    }

    #[inline]
    fn square_index(n: usize, row: usize, col: usize) -> usize {
        row * n + col
    }

    #[inline]
    fn beta_index(n: usize, row: usize, col: usize) -> usize {
        row * n + col
    }

    #[inline]
    fn dot_history_columns(values: &[f64], ndim: usize, left_col: usize, right_col: usize) -> f64 {
        let left = left_col * ndim;
        let right = right_col * ndim;
        let mut dot = 0.0;
        for idx in 0..ndim {
            dot += values[left + idx] * values[right + idx];
        }
        dot
    }

    #[inline]
    fn dot_history_column_slice(values: &[f64], ndim: usize, col: usize, rhs: &[f64]) -> f64 {
        let base = col * ndim;
        let mut dot = 0.0;
        for idx in 0..ndim {
            dot += values[base + idx] * rhs[idx];
        }
        dot
    }

    fn history_slot_for_order(&self, itn: usize, hist_len: usize, order: usize) -> usize {
        let first_iter = itn + 1 - hist_len;
        (first_iter + order - 1) % self.memory
    }

    fn solve_beta_transposed_in_place(&mut self, n: usize) -> Result<()> {
        let beta = &mut self.beta_workspace[..n * n];
        let pivots = &mut self.pivot_workspace[..n];

        for k in 0..n {
            let mut pivot = k;
            let mut pivot_abs = beta[Self::beta_index(n, k, k)].abs();
            for row in (k + 1)..n {
                let value_abs = beta[Self::beta_index(n, row, k)].abs();
                if value_abs > pivot_abs {
                    pivot_abs = value_abs;
                    pivot = row;
                }
            }
            if pivot_abs == 0.0 {
                return Err(Error::Linalg(
                    "Broyden mixer beta solve encountered a singular matrix".to_string(),
                ));
            }
            pivots[k] = pivot;
            if pivot != k {
                for col in 0..n {
                    beta.swap(Self::beta_index(n, k, col), Self::beta_index(n, pivot, col));
                }
            }

            let diag = beta[Self::beta_index(n, k, k)];
            for row in (k + 1)..n {
                let factor_index = Self::beta_index(n, row, k);
                beta[factor_index] /= diag;
                let factor = beta[factor_index];
                for col in (k + 1)..n {
                    let update_index = Self::beta_index(n, row, col);
                    beta[update_index] -= factor * beta[Self::beta_index(n, k, col)];
                }
            }
        }

        let c = &mut self.c_workspace[..n];
        for row in 0..n {
            let mut sum = c[row];
            for col in 0..row {
                sum -= beta[Self::beta_index(n, col, row)] * c[col];
            }
            c[row] = sum / beta[Self::beta_index(n, row, row)];
        }
        for row in (0..n).rev() {
            let mut sum = c[row];
            for col in (row + 1)..n {
                sum -= beta[Self::beta_index(n, col, row)] * c[col];
            }
            c[row] = sum;
        }
        for k in (0..n).rev() {
            let pivot = pivots[k];
            if pivot != k {
                c.swap(k, pivot);
            }
        }
        Ok(())
    }

    fn update(&mut self) -> Result<()> {
        const OMEGA0: f64 = 0.01;
        const MINW: f64 = 1.0;
        const MAXW: f64 = 100000.0;
        const WFAC: f64 = 0.01;

        let iter = self.iter;
        if iter == 1 {
            self.dqlast.assign(&self.dq);
            self.qlast_in.assign(&self.q_in);
            for idx in 0..self.ndim {
                self.q_in[idx] += self.damp * self.dq[idx];
            }
            return Ok(());
        }

        let itn = iter - 1;
        let slot = (itn - 1) % self.memory;
        let hist_len = self.memory.min(itn);
        self.ensure_history_capacity(hist_len);
        let history_capacity = self.history_capacity;

        let dq = self
            .dq
            .as_slice()
            .expect("BroydenMixer dq storage is contiguous");
        let dqlast = self
            .dqlast
            .as_slice()
            .expect("BroydenMixer dqlast storage is contiguous");

        let df_slot_base = slot * self.ndim;
        let mut dq_norm_sq = 0.0;
        let mut diff_norm_sq = 0.0;
        for idx in 0..self.ndim {
            let dq_value = dq[idx];
            let delta = dq_value - dqlast[idx];
            dq_norm_sq += dq_value * dq_value;
            diff_norm_sq += delta * delta;
            self.df[df_slot_base + idx] = delta;
        }

        let dq_norm = dq_norm_sq.sqrt();
        let mut omega = if dq_norm > (WFAC / MAXW) {
            WFAC / dq_norm
        } else {
            MAXW
        };
        if omega < MINW {
            omega = MINW;
        }
        self.omega[slot] = omega;

        let inv = 1.0 / diff_norm_sq.sqrt().max(f64::EPSILON);
        for idx in 0..self.ndim {
            self.df[df_slot_base + idx] *= inv;
        }

        let beta_len = hist_len * hist_len;
        self.beta_workspace[..beta_len].fill(0.0);
        self.c_workspace[..hist_len].fill(0.0);

        for order in 0..hist_len {
            let i = self.history_slot_for_order(itn, hist_len, order);
            let a_is = Self::dot_history_columns(&self.df, self.ndim, i, slot);
            self.a[Self::square_index(history_capacity, i, slot)] = a_is;
            self.a[Self::square_index(history_capacity, slot, i)] = a_is;
            self.c_workspace[order] =
                self.omega[i] * Self::dot_history_column_slice(&self.df, self.ndim, i, dq);
        }

        for row_order in 0..hist_len {
            let row_slot = self.history_slot_for_order(itn, hist_len, row_order);
            let row_weight = self.omega[row_slot];
            for col_order in 0..hist_len {
                let col_slot = self.history_slot_for_order(itn, hist_len, col_order);
                let col_weight = self.omega[col_slot];
                self.beta_workspace[Self::beta_index(hist_len, row_order, col_order)] = row_weight
                    * col_weight
                    * self.a[Self::square_index(history_capacity, row_slot, col_slot)];
            }
            self.beta_workspace[Self::beta_index(hist_len, row_order, row_order)] +=
                OMEGA0 * OMEGA0;
        }

        self.solve_beta_transposed_in_place(hist_len)?;

        let u_slot_base = slot * self.ndim;
        for idx in 0..self.ndim {
            self.u[u_slot_base + idx] = self.damp * self.df[df_slot_base + idx]
                + inv * (self.q_in[idx] - self.qlast_in[idx]);
        }

        self.dqlast.assign(&self.dq);
        self.qlast_in.assign(&self.q_in);

        for idx in 0..self.ndim {
            self.q_in[idx] += self.damp * self.dq[idx];
        }
        for order in 0..hist_len {
            let i = self.history_slot_for_order(itn, hist_len, order);
            let coeff = self.omega[i] * self.c_workspace[order];
            let u_base = i * self.ndim;
            for idx in 0..self.ndim {
                self.q_in[idx] -= coeff * self.u[u_base + idx];
            }
        }

        Ok(())
    }
}

/// Modified Broyden with conservative residual-driven damping adjustment.
pub struct AdaptiveBroydenMixer {
    inner: BroydenMixer,
    damping: f64,
    min_damping: f64,
    max_damping: f64,
    growth: f64,
    shrink: f64,
    previous_error: Option<f64>,
    smooth_steps: usize,
}

impl AdaptiveBroydenMixer {
    pub fn new(
        dim: usize,
        memory: usize,
        damping: f64,
        min_damping: f64,
        max_damping: f64,
        growth: f64,
        shrink: f64,
    ) -> Self {
        let min_damping = min_damping.max(0.0);
        let max_damping = max_damping.max(min_damping);
        let damping = damping.clamp(min_damping, max_damping);
        let growth = growth.max(1.0);
        let shrink = shrink.clamp(0.0, 1.0);
        Self {
            inner: BroydenMixer::new(dim, memory, damping),
            damping,
            min_damping,
            max_damping,
            growth,
            shrink,
            previous_error: None,
            smooth_steps: 0,
        }
    }

    pub fn current_damping(&self) -> f64 {
        self.damping
    }

    fn update_damping(&mut self) {
        let error = self.inner.get_error();
        let old_damping = self.damping;
        let Some(previous) = self.previous_error else {
            self.previous_error = Some(error);
            self.inner.set_damping(self.damping);
            return;
        };

        if previous > 0.0 {
            let ratio = error / previous;
            if ratio > 1.05 {
                self.damping = (self.damping * self.shrink).max(self.min_damping);
                self.smooth_steps = 0;
            } else if ratio < 0.75 {
                self.smooth_steps += 1;
                if self.smooth_steps >= 2 {
                    self.damping = (self.damping * self.growth).min(self.max_damping);
                    self.smooth_steps = 0;
                }
            } else {
                self.smooth_steps = 0;
            }
        }

        self.previous_error = Some(error);
        if (self.damping - old_damping).abs() > f64::EPSILON {
            self.inner.clear_history_preserve_current_state();
        }
        self.inner.set_damping(self.damping);
    }
}

impl Mixer for AdaptiveBroydenMixer {
    fn next(&mut self) -> Result<()> {
        self.update_damping();
        self.inner.next()
    }

    fn set(&mut self, vector: &Array1<f64>) {
        self.inner.set(vector);
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        self.inner.diff(vector);
    }

    fn get(&self) -> Array1<f64> {
        self.inner.get()
    }

    fn write_into(&self, out: &mut Array1<f64>) {
        self.inner.write_into(out);
    }

    fn set_segment(&mut self, offset: usize, values: &[f64]) {
        self.inner.set_segment(offset, values);
    }

    fn diff_segment(&mut self, offset: usize, values: &[f64]) {
        self.inner.diff_segment(offset, values);
    }

    fn write_segment(&self, offset: usize, out: &mut [f64]) {
        self.inner.write_segment(offset, out);
    }

    fn finalize_diff(&mut self) {
        self.inner.finalize_diff();
    }

    fn get_error(&self) -> f64 {
        self.inner.get_error()
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.previous_error = None;
        self.smooth_steps = 0;
    }
}

impl Mixer for BroydenMixer {
    fn next(&mut self) -> Result<()> {
        self.iter += 1;
        self.update()
    }

    fn set(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.ndim);
        self.q_in.assign(vector);
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.ndim);
        self.dq = vector - &self.q_in;
    }

    fn get(&self) -> Array1<f64> {
        self.q_in.clone()
    }

    fn write_into(&self, out: &mut Array1<f64>) {
        debug_assert_eq!(out.len(), self.q_in.len());
        out.assign(&self.q_in);
    }

    fn set_segment(&mut self, offset: usize, values: &[f64]) {
        assign_segment(&mut self.q_in, offset, values);
    }

    fn diff_segment(&mut self, offset: usize, values: &[f64]) {
        diff_segment(&mut self.dq, &self.q_in, offset, values);
    }

    fn write_segment(&self, offset: usize, out: &mut [f64]) {
        write_segment(&self.q_in, offset, out);
    }

    fn get_error(&self) -> f64 {
        rms_norm(&self.dq)
    }

    fn reset(&mut self) {
        self.iter = 0;
        self.df.fill(0.0);
        self.u.fill(0.0);
        self.a.fill(0.0);
        self.dq.fill(0.0);
        self.dqlast.fill(0.0);
        self.qlast_in.fill(0.0);
        self.omega.fill(0.0);
        self.q_in.fill(0.0);
        self.beta_workspace.fill(0.0);
        self.c_workspace.fill(0.0);
        self.pivot_workspace.fill(0);
    }
}

/// Pulay/DIIS mixer.
pub struct PulayMixer {
    max_vectors: usize,
    vectors: Vec<Array1<f64>>,
    errors: Vec<Array1<f64>>,
    damping: f64,
    mixed: Array1<f64>,
    current_input: Array1<f64>,
    latest_error: Array1<f64>,
    previous_error_norm: Option<f64>,
    stagnation_count: usize,
    gap: Option<f64>,
    coeff_cap: f64,
    ridge_gap: f64,
    gap_temperature: f64,
    min_gap_factor: f64,
    // Workspace for DIIS solve (avoid allocations)
    b_workspace: Array2<f64>,
    rhs_workspace: Array1<f64>,
}

impl PulayMixer {
    pub fn new(dim: usize, max_vectors: usize, damping: f64) -> Self {
        let max_vectors = max_vectors.max(1);
        Self {
            max_vectors,
            vectors: Vec::with_capacity(max_vectors),
            errors: Vec::with_capacity(max_vectors),
            damping,
            mixed: Array1::zeros(dim),
            current_input: Array1::zeros(dim),
            latest_error: Array1::zeros(dim),
            previous_error_norm: None,
            stagnation_count: 0,
            gap: None,
            coeff_cap: 64.0,
            ridge_gap: 1.0e-12,
            gap_temperature: 3000.0 * 3.166_811_563e-6,
            min_gap_factor: 0.2,
            b_workspace: Array2::zeros((max_vectors + 1, max_vectors + 1)),
            rhs_workspace: Array1::zeros(max_vectors + 1),
        }
    }

    fn gap_factor(&self) -> f64 {
        let Some(gap) = self.gap else {
            return 1.0;
        };
        if !gap.is_finite() || gap <= 0.0 || self.gap_temperature <= 0.0 {
            return self.min_gap_factor;
        }
        (gap / (4.0 * self.gap_temperature))
            .tanh()
            .clamp(self.min_gap_factor, 1.0)
    }

    fn solve_diis_coefficients_with_ridge(&mut self, ridge: f64) -> Result<Array1<f64>> {
        let n = self.errors.len();
        let mut b = self.b_workspace.slice_mut(s![..n + 1, ..n + 1]);
        b.fill(0.0);
        for i in 0..n {
            for j in 0..n {
                b[[i, j]] = self.errors[i].dot(&self.errors[j]);
            }
            b[[i, i]] += ridge;
        }
        for i in 0..n {
            b[[i, n]] = 1.0;
            b[[n, i]] = 1.0;
        }

        let mut rhs = self.rhs_workspace.slice_mut(s![..n + 1]);
        rhs.fill(0.0);
        rhs[n] = 1.0;

        // Drop mutable borrows before calling solve_linear
        drop(b);
        drop(rhs);
        let coeffs = lapack::solve_linear(
            &self.b_workspace.slice(s![..n + 1, ..n + 1]),
            &self.rhs_workspace.slice(s![..n + 1]),
        )?;
        Ok(coeffs.slice(s![..n]).to_owned())
    }

    fn solve_guarded_diis_coefficients(&mut self) -> Result<Array1<f64>> {
        let coeffs = self.solve_diis_coefficients_with_ridge(0.0)?;
        let abs_sum: f64 = coeffs.iter().map(|c| c.abs()).sum();
        if abs_sum.is_finite() && abs_sum <= self.coeff_cap {
            return Ok(coeffs);
        }

        let s = self.gap_factor();
        let mut ridge = (self.ridge_gap * (1.0 - s).powi(2)).max(1.0e-14);
        let cap = (16.0 + s * (self.coeff_cap - 16.0)).min(self.coeff_cap);
        for _ in 0..4 {
            let coeffs = self.solve_diis_coefficients_with_ridge(ridge)?;
            let abs_sum: f64 = coeffs.iter().map(|c| c.abs()).sum();
            if abs_sum.is_finite() && abs_sum <= cap {
                return Ok(coeffs);
            }
            ridge *= 100.0;
        }
        Err(crate::error::Error::InvalidInput(
            "DIIS coefficient guard rejected ill-conditioned history".to_string(),
        ))
    }

    fn commit_latest_error(&mut self) {
        let error_norm = rms_norm(&self.latest_error);
        if let Some(previous) = self.previous_error_norm {
            if previous > 0.0 {
                let ratio = error_norm / previous;
                if ratio > 2.0 {
                    self.vectors.clear();
                    self.errors.clear();
                    self.stagnation_count = 0;
                } else if error_norm > 1.0e-8 && ratio > 0.98 {
                    self.stagnation_count += 1;
                    if self.stagnation_count >= 4 {
                        self.vectors.clear();
                        self.errors.clear();
                        self.stagnation_count = 0;
                    }
                } else {
                    self.stagnation_count = 0;
                }
            }
        }
        self.previous_error_norm = Some(error_norm);

        if self.vectors.len() >= self.max_vectors {
            self.vectors.remove(0);
            self.errors.remove(0);
        }

        let damped_vector = if self.damping < 1.0 {
            &self.current_input + &(self.damping * &self.latest_error)
        } else {
            self.current_input.clone() + &self.latest_error
        };
        self.vectors.push(damped_vector);
        self.errors.push(self.latest_error.clone());
    }
}

impl Mixer for PulayMixer {
    fn next(&mut self) -> Result<()> {
        if self.vectors.is_empty() {
            self.mixed.fill(0.0);
            return Ok(());
        }

        if self.vectors.len() >= 2 {
            match self.solve_guarded_diis_coefficients() {
                Ok(coeffs) => {
                    self.mixed.fill(0.0);
                    for (i, c) in coeffs.iter().enumerate() {
                        self.mixed = &self.mixed + &(*c * &self.vectors[i]);
                    }
                }
                Err(_) => {
                    self.mixed
                        .assign(self.vectors.last().expect("non-empty vectors"));
                }
            }
        } else {
            self.mixed
                .assign(self.vectors.last().expect("non-empty vectors"));
        }
        Ok(())
    }

    fn set(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.current_input.len());
        self.current_input.assign(vector);
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.current_input.len());
        self.latest_error = vector - &self.current_input;
        self.commit_latest_error();
    }

    fn get(&self) -> Array1<f64> {
        self.mixed.clone()
    }

    fn write_into(&self, out: &mut Array1<f64>) {
        debug_assert_eq!(out.len(), self.mixed.len());
        out.assign(&self.mixed);
    }

    fn set_segment(&mut self, offset: usize, values: &[f64]) {
        assign_segment(&mut self.current_input, offset, values);
    }

    fn diff_segment(&mut self, offset: usize, values: &[f64]) {
        diff_segment(&mut self.latest_error, &self.current_input, offset, values);
    }

    fn finalize_diff(&mut self) {
        self.commit_latest_error();
    }

    fn write_segment(&self, offset: usize, out: &mut [f64]) {
        write_segment(&self.mixed, offset, out);
    }

    fn get_error(&self) -> f64 {
        rms_norm(&self.latest_error)
    }

    fn set_gap(&mut self, gap: Option<f64>) {
        self.gap = gap;
    }

    fn reset(&mut self) {
        self.vectors.clear();
        self.errors.clear();
        self.mixed.fill(0.0);
        self.current_input.fill(0.0);
        self.latest_error.fill(0.0);
        self.previous_error_norm = None;
        self.stagnation_count = 0;
        self.gap = None;
        self.b_workspace.fill(0.0);
        self.rhs_workspace.fill(0.0);
    }
}

/// Simple linear mixer.
pub struct LinearMixer {
    alpha: f64,
    mixed: Array1<f64>,
    current_input: Array1<f64>,
    latest_error: Array1<f64>,
}

impl LinearMixer {
    pub fn new(dim: usize, alpha: f64) -> Self {
        Self {
            alpha,
            mixed: Array1::zeros(dim),
            current_input: Array1::zeros(dim),
            latest_error: Array1::zeros(dim),
        }
    }
}

impl Mixer for LinearMixer {
    fn next(&mut self) -> Result<()> {
        self.mixed = &self.current_input + &(self.alpha * &self.latest_error);
        Ok(())
    }

    fn set(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.current_input.len());
        self.current_input.assign(vector);
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.current_input.len());
        self.latest_error = vector - &self.current_input;
    }

    fn get(&self) -> Array1<f64> {
        self.mixed.clone()
    }

    fn write_into(&self, out: &mut Array1<f64>) {
        debug_assert_eq!(out.len(), self.mixed.len());
        out.assign(&self.mixed);
    }

    fn set_segment(&mut self, offset: usize, values: &[f64]) {
        assign_segment(&mut self.current_input, offset, values);
    }

    fn diff_segment(&mut self, offset: usize, values: &[f64]) {
        diff_segment(&mut self.latest_error, &self.current_input, offset, values);
    }

    fn write_segment(&self, offset: usize, out: &mut [f64]) {
        write_segment(&self.mixed, offset, out);
    }

    fn get_error(&self) -> f64 {
        rms_norm(&self.latest_error)
    }

    fn reset(&mut self) {
        self.mixed.fill(0.0);
        self.current_input.fill(0.0);
        self.latest_error.fill(0.0);
    }
}

/// Enum wrapper for all mixer types, providing a unified interface.
pub enum MixerEnum {
    Damp(LinearMixer),
    Broyden(BroydenMixer),
    AdaptiveBroyden(AdaptiveBroydenMixer),
    DIIS(PulayMixer),
}

impl MixerEnum {
    pub fn new_damp(dim: usize, alpha: f64) -> Self {
        MixerEnum::Damp(LinearMixer::new(dim, alpha))
    }

    pub fn new_broyden(dim: usize, memory: usize, damping: f64) -> Self {
        MixerEnum::Broyden(BroydenMixer::new(dim, memory, damping))
    }

    pub fn new_adaptive_broyden(
        dim: usize,
        memory: usize,
        damping: f64,
        min_damping: f64,
        max_damping: f64,
        growth: f64,
        shrink: f64,
    ) -> Self {
        MixerEnum::AdaptiveBroyden(AdaptiveBroydenMixer::new(
            dim,
            memory,
            damping,
            min_damping,
            max_damping,
            growth,
            shrink,
        ))
    }

    pub fn new_diis(dim: usize, max_vectors: usize, damping: f64) -> Self {
        MixerEnum::DIIS(PulayMixer::new(dim, max_vectors, damping))
    }
}

impl Mixer for MixerEnum {
    fn next(&mut self) -> Result<()> {
        match self {
            MixerEnum::Damp(m) => m.next(),
            MixerEnum::Broyden(m) => m.next(),
            MixerEnum::AdaptiveBroyden(m) => m.next(),
            MixerEnum::DIIS(m) => m.next(),
        }
    }

    fn set(&mut self, vector: &Array1<f64>) {
        match self {
            MixerEnum::Damp(m) => m.set(vector),
            MixerEnum::Broyden(m) => m.set(vector),
            MixerEnum::AdaptiveBroyden(m) => m.set(vector),
            MixerEnum::DIIS(m) => m.set(vector),
        }
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        match self {
            MixerEnum::Damp(m) => m.diff(vector),
            MixerEnum::Broyden(m) => m.diff(vector),
            MixerEnum::AdaptiveBroyden(m) => m.diff(vector),
            MixerEnum::DIIS(m) => m.diff(vector),
        }
    }

    fn get(&self) -> Array1<f64> {
        match self {
            MixerEnum::Damp(m) => m.get(),
            MixerEnum::Broyden(m) => m.get(),
            MixerEnum::AdaptiveBroyden(m) => m.get(),
            MixerEnum::DIIS(m) => m.get(),
        }
    }

    fn write_into(&self, out: &mut Array1<f64>) {
        match self {
            MixerEnum::Damp(m) => m.write_into(out),
            MixerEnum::Broyden(m) => m.write_into(out),
            MixerEnum::AdaptiveBroyden(m) => m.write_into(out),
            MixerEnum::DIIS(m) => m.write_into(out),
        }
    }

    fn set_segment(&mut self, offset: usize, values: &[f64]) {
        match self {
            MixerEnum::Damp(m) => m.set_segment(offset, values),
            MixerEnum::Broyden(m) => m.set_segment(offset, values),
            MixerEnum::AdaptiveBroyden(m) => m.set_segment(offset, values),
            MixerEnum::DIIS(m) => m.set_segment(offset, values),
        }
    }

    fn diff_segment(&mut self, offset: usize, values: &[f64]) {
        match self {
            MixerEnum::Damp(m) => m.diff_segment(offset, values),
            MixerEnum::Broyden(m) => m.diff_segment(offset, values),
            MixerEnum::AdaptiveBroyden(m) => m.diff_segment(offset, values),
            MixerEnum::DIIS(m) => m.diff_segment(offset, values),
        }
    }

    fn write_segment(&self, offset: usize, out: &mut [f64]) {
        match self {
            MixerEnum::Damp(m) => m.write_segment(offset, out),
            MixerEnum::Broyden(m) => m.write_segment(offset, out),
            MixerEnum::AdaptiveBroyden(m) => m.write_segment(offset, out),
            MixerEnum::DIIS(m) => m.write_segment(offset, out),
        }
    }

    fn finalize_diff(&mut self) {
        match self {
            MixerEnum::Damp(m) => m.finalize_diff(),
            MixerEnum::Broyden(m) => m.finalize_diff(),
            MixerEnum::AdaptiveBroyden(m) => m.finalize_diff(),
            MixerEnum::DIIS(m) => m.finalize_diff(),
        }
    }

    fn get_error(&self) -> f64 {
        match self {
            MixerEnum::Damp(m) => m.get_error(),
            MixerEnum::Broyden(m) => m.get_error(),
            MixerEnum::AdaptiveBroyden(m) => m.get_error(),
            MixerEnum::DIIS(m) => m.get_error(),
        }
    }

    fn set_gap(&mut self, gap: Option<f64>) {
        match self {
            MixerEnum::Damp(m) => m.set_gap(gap),
            MixerEnum::Broyden(m) => m.set_gap(gap),
            MixerEnum::AdaptiveBroyden(m) => m.set_gap(gap),
            MixerEnum::DIIS(m) => m.set_gap(gap),
        }
    }

    fn reset(&mut self) {
        match self {
            MixerEnum::Damp(m) => m.reset(),
            MixerEnum::Broyden(m) => m.reset(),
            MixerEnum::AdaptiveBroyden(m) => m.reset(),
            MixerEnum::DIIS(m) => m.reset(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_broyden_first_step_matches_fortran_damping_form() {
        let mut mixer = BroydenMixer::new(2, 8, 0.4);
        let q_in = array![0.5, 0.3];
        let q_out = array![1.0, 0.5];

        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();

        let mixed = mixer.get();
        let expected = &q_in + &(0.4 * (&q_out - &q_in));
        assert!((mixed[0] - expected[0]).abs() < 1e-12);
        assert!((mixed[1] - expected[1]).abs() < 1e-12);
        assert!((mixer.get_error() - rms_norm(&(&q_out - &q_in))).abs() < 1e-12);
    }

    #[test]
    fn test_broyden_history_storage_is_lazy() {
        let mut mixer = BroydenMixer::new(8, 250, 0.4);
        assert!(mixer.df.is_empty());
        assert!(mixer.u.is_empty());
        assert!(mixer.a.is_empty());
        assert!(mixer.omega.is_empty());
        assert!(mixer.beta_workspace.is_empty());

        let q_in = Array1::zeros(8);
        let q_out = Array1::from_elem(8, 0.1);
        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();
        assert!(mixer.df.is_empty());
        assert!(mixer.u.is_empty());

        mixer.set(&mixer.get());
        mixer.diff(&Array1::from_elem(8, 0.2));
        mixer.next().unwrap();
        assert_eq!(mixer.df.len(), 8 * 8);
        assert_eq!(mixer.u.len(), 8 * 8);
        assert_eq!(mixer.a.len(), 8 * 8);
        assert_eq!(mixer.omega.len(), 8);
        assert_eq!(mixer.beta_workspace.len(), 8 * 8);
        assert!(mixer.df.len() < 8 * 250);
    }

    #[test]
    fn test_broyden_history_capacity_grows_in_fixed_chunks() {
        let mut mixer = BroydenMixer::new(8, 250, 0.4);

        mixer.ensure_history_capacity(70);

        assert_eq!(mixer.history_capacity, 72);
        assert_eq!(mixer.df.len(), 8 * 72);
        assert_eq!(mixer.u.len(), 8 * 72);
        assert_eq!(mixer.a.len(), 72 * 72);
        assert_eq!(mixer.beta_workspace.len(), 72 * 72);
    }

    #[test]
    fn test_broyden_cache_resident_auto_caps_large_history() {
        assert_eq!(BroydenMixer::cache_resident_memory_limit(32, 16), 16);
        assert_eq!(BroydenMixer::cache_resident_memory_limit(32, 1000), 32);
        assert_eq!(BroydenMixer::cache_resident_auto_memory_limit(32, 250), 250);
        assert_eq!(BroydenMixer::cache_resident_auto_memory_limit(32, 1000), 32);
        assert!(BroydenMixer::cache_resident_memory_limit(4096, 1000) <= 32);
        assert!(BroydenMixer::cache_resident_memory_limit(4096, 1000) >= 8);
    }

    #[test]
    fn test_broyden_history_slot_order_wraps_logically() {
        let mixer = BroydenMixer::new(4, 3, 0.4);
        let slots: Vec<usize> = (0..3)
            .map(|order| mixer.history_slot_for_order(5, 3, order))
            .collect();
        assert_eq!(slots, vec![2, 0, 1]);
    }

    #[test]
    fn test_broyden_history_solve_uses_fortran_transposed_getrs() {
        let mut mixer = BroydenMixer::new(4, 3, 0.4);
        let sequence = [
            (
                array![0.06911684, 0.16432363, 0.06608742, -0.26063145],
                array![0.11438463, 0.18664236, 0.03923975, -0.23157554],
            ),
            (
                array![0.07291448, 0.0588265, 0.00568445, 0.1093426],
                array![0.03609177, 0.050681, -0.01842152, 0.13928491],
            ),
            (
                array![0.00794442, -0.05849135, -0.15638169, -0.05143845],
                array![0.00835153, -0.0722715, -0.0916785, -0.00110223],
            ),
            (
                array![-0.5422325, -0.37780265, -0.03495442, -0.08443808],
                array![-0.53155035, -0.36693655, 0.07093752, -0.14003912],
            ),
            (
                array![-0.075521, 0.40855432, 0.1293406, 0.13261267],
                array![-0.10122132, 0.32615056, 0.13771384, 0.13806338],
            ),
            (
                array![-0.24547041, -0.13664533, -0.01440874, -0.18895032],
                array![-0.25038391, -0.13187118, -0.01262942, -0.21426491],
            ),
        ];

        for (idx, (input, output)) in sequence.iter().enumerate() {
            if idx > 0 {
                mixer.next().unwrap();
            }
            mixer.set(input);
            mixer.diff(output);
        }
        mixer.next().unwrap();

        let mixed = mixer.get();
        let expected = array![
            -1.30391759457049339e-1,
            -8.97757370144518785e-2,
            -5.47721570673470257e-2,
            -1.79577931684823777e-1,
        ];
        for idx in 0..expected.len() {
            assert!(
                (mixed[idx] - expected[idx]).abs() < 1.0e-9,
                "mixed[{idx}] = {}, expected {}",
                mixed[idx],
                expected[idx]
            );
        }
    }

    #[test]
    fn test_linear_mixer_phase_order() {
        let mut mixer = LinearMixer::new(2, 0.5);
        let q_in = array![1.0, 0.0];
        let q_out = array![2.0, 0.2];

        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();

        let mixed = mixer.get();
        assert!((mixed[0] - 1.5).abs() < 1e-12);
        assert!((mixed[1] - 0.1).abs() < 1e-12);
    }

    #[test]
    fn test_pulay_first_step_matches_broyden_damping_form() {
        let mut mixer = PulayMixer::new(2, 4, 0.4);
        let q_in = array![0.5, 0.3];
        let q_out = array![1.0, 0.5];

        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();

        let mixed = mixer.get();
        let expected = &q_in + &(0.4 * (&q_out - &q_in));
        assert!((mixed[0] - expected[0]).abs() < 1e-12);
        assert!((mixed[1] - expected[1]).abs() < 1e-12);
    }

    #[test]
    fn test_pulay_mixer_respects_history_limit() {
        let mut mixer = PulayMixer::new(2, 2, 0.3);
        let q0 = array![0.0, 0.0];
        let q1 = array![0.1, 0.1];
        let q2 = array![1.0, 0.0];
        let q3 = array![1.2, 0.1];

        mixer.set(&q0);
        mixer.diff(&q1);
        mixer.next().unwrap();

        mixer.set(&mixer.get());
        mixer.diff(&q2);
        mixer.next().unwrap();

        mixer.set(&mixer.get());
        mixer.diff(&q3);

        assert_eq!(mixer.vectors.len(), 2);
        assert_eq!(mixer.errors.len(), 2);
    }

    #[test]
    fn test_pulay_mixer_accepts_gap_signal_for_guarded_diis() {
        let mut mixer = PulayMixer::new(2, 4, 0.4);

        mixer.set_gap(Some(1.0e-4));
        mixer.set(&array![0.0, 0.0]);
        mixer.diff(&array![0.2, 0.0]);
        mixer.next().unwrap();

        assert!(mixer.get().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_adaptive_broyden_reduces_damping_when_residual_grows() {
        let mut mixer = AdaptiveBroydenMixer::new(2, 4, 0.4, 0.1, 0.8, 1.2, 0.5);
        let q_in = array![0.0, 0.0];

        mixer.set(&q_in);
        mixer.diff(&array![0.5, 0.0]);
        mixer.next().unwrap();
        assert!((mixer.current_damping() - 0.4).abs() < 1e-12);

        mixer.set(&mixer.get());
        mixer.diff(&array![2.0, 0.0]);
        mixer.next().unwrap();
        assert!((mixer.current_damping() - 0.2).abs() < 1e-12);
    }

    #[test]
    fn test_mixer_reset() {
        let mut mixer = BroydenMixer::new(2, 4, 0.4);
        let q_in = array![0.5, 0.3];
        let q_out = array![1.0, 0.5];
        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();
        mixer.reset();

        assert_eq!(mixer.iter, 0);
        assert_eq!(mixer.get_error(), 0.0);
        assert!(mixer.get().iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn test_mixer_write_into_matches_get() {
        let mut broyden = BroydenMixer::new(2, 4, 0.4);
        let q_in = array![0.5, 0.3];
        let q_out = array![1.0, 0.5];
        broyden.set(&q_in);
        broyden.diff(&q_out);
        broyden.next().unwrap();
        let mut broyden_out = Array1::zeros(2);
        broyden.write_into(&mut broyden_out);
        assert_eq!(broyden_out, broyden.get());

        let mut pulay = PulayMixer::new(2, 4, 0.4);
        pulay.set(&q_in);
        pulay.diff(&q_out);
        pulay.next().unwrap();
        let mut pulay_out = Array1::zeros(2);
        pulay.write_into(&mut pulay_out);
        assert_eq!(pulay_out, pulay.get());

        let mut linear = LinearMixer::new(2, 0.5);
        linear.set(&q_in);
        linear.diff(&q_out);
        linear.next().unwrap();
        let mut linear_out = Array1::zeros(2);
        linear.write_into(&mut linear_out);
        assert_eq!(linear_out, linear.get());
    }

    #[test]
    fn test_mixer_segment_io_matches_flat_vectors() {
        let q_in = array![0.5, 0.3, -0.2, 0.8];
        let q_out = array![1.0, 0.5, -0.1, 0.2];

        let mut linear = LinearMixer::new(4, 0.5);
        linear.set_segment(0, &[q_in[0], q_in[1]]);
        linear.set_segment(2, &[q_in[2], q_in[3]]);
        linear.diff_segment(0, &[q_out[0], q_out[1]]);
        linear.diff_segment(2, &[q_out[2], q_out[3]]);
        linear.finalize_diff();
        linear.next().unwrap();

        let mut linear_out = [0.0; 4];
        linear.write_segment(0, &mut linear_out[..2]);
        linear.write_segment(2, &mut linear_out[2..]);

        let mut flat_linear = LinearMixer::new(4, 0.5);
        flat_linear.set(&q_in);
        flat_linear.diff(&q_out);
        flat_linear.next().unwrap();
        assert_eq!(Array1::from_vec(linear_out.to_vec()), flat_linear.get());

        let mut broyden = BroydenMixer::new(4, 4, 0.4);
        broyden.set_segment(0, &[q_in[0], q_in[1]]);
        broyden.set_segment(2, &[q_in[2], q_in[3]]);
        broyden.diff_segment(0, &[q_out[0], q_out[1]]);
        broyden.diff_segment(2, &[q_out[2], q_out[3]]);
        broyden.finalize_diff();
        broyden.next().unwrap();

        let mut broyden_out = [0.0; 4];
        broyden.write_segment(0, &mut broyden_out[..2]);
        broyden.write_segment(2, &mut broyden_out[2..]);

        let mut flat_broyden = BroydenMixer::new(4, 4, 0.4);
        flat_broyden.set(&q_in);
        flat_broyden.diff(&q_out);
        flat_broyden.next().unwrap();
        assert_eq!(Array1::from_vec(broyden_out.to_vec()), flat_broyden.get());

        let mut pulay = PulayMixer::new(4, 4, 0.4);
        pulay.set_segment(0, &[q_in[0], q_in[1]]);
        pulay.set_segment(2, &[q_in[2], q_in[3]]);
        pulay.diff_segment(0, &[q_out[0], q_out[1]]);
        pulay.diff_segment(2, &[q_out[2], q_out[3]]);
        pulay.finalize_diff();
        pulay.next().unwrap();

        let mut pulay_out = [0.0; 4];
        pulay.write_segment(0, &mut pulay_out[..2]);
        pulay.write_segment(2, &mut pulay_out[2..]);

        let mut flat_pulay = PulayMixer::new(4, 4, 0.4);
        flat_pulay.set(&q_in);
        flat_pulay.diff(&q_out);
        flat_pulay.next().unwrap();
        assert_eq!(Array1::from_vec(pulay_out.to_vec()), flat_pulay.get());
    }
}
