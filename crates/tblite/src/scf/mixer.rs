use crate::error::Result;
use crate::lapack;
use crate::scf::types::ResidualPreconditioner;
use ndarray::{s, Array1, Array2};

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
    iter: usize,
    damp: f64,
    df: Array2<f64>,
    u: Array2<f64>,
    a: Array2<f64>,
    dq: Array1<f64>,
    dqlast: Array1<f64>,
    qlast_in: Array1<f64>,
    omega: Array1<f64>,
    q_in: Array1<f64>,
    // Workspace for linear solve (avoid allocations in update())
    beta_workspace: Vec<f64>,
    c_workspace: Array1<f64>,
    beta_matrix: Array2<f64>,
    c_matrix: Array2<f64>,
}

impl BroydenMixer {
    pub fn new(dim: usize, memory: usize, damping: f64) -> Self {
        let memory = memory.max(1);
        Self {
            ndim: dim,
            memory,
            iter: 0,
            damp: damping,
            df: Array2::zeros((dim, memory)),
            u: Array2::zeros((dim, memory)),
            a: Array2::zeros((memory, memory)),
            dq: Array1::zeros(dim),
            dqlast: Array1::zeros(dim),
            qlast_in: Array1::zeros(dim),
            omega: Array1::zeros(memory),
            q_in: Array1::zeros(dim),
            beta_workspace: vec![0.0; memory * memory],
            c_workspace: Array1::zeros(memory),
            beta_matrix: Array2::zeros((memory, memory)),
            c_matrix: Array2::zeros((memory, 1)),
        }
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
        self.beta_matrix.fill(0.0);
        self.c_matrix.fill(0.0);
    }

    #[inline]
    fn beta_index(n: usize, row: usize, col: usize) -> usize {
        row * n + col
    }

    fn solve_beta_transposed_in_place(&mut self, n: usize) -> Result<()> {
        for row in 0..n {
            self.c_matrix[[row, 0]] = self.c_workspace[row];
            for col in 0..n {
                self.beta_matrix[[row, col]] = self.beta_workspace[Self::beta_index(n, row, col)];
            }
        }

        let beta = self.beta_matrix.slice(s![..n, ..n]).to_owned();
        let c = self.c_matrix.slice(s![..n, ..1]).to_owned();
        let (factors, pivots) = lapack::getrf(&beta)?;
        let solution = lapack::getrs_t(&factors, &c, &Array1::from(pivots))?;
        for row in 0..n {
            self.c_workspace[row] = solution[[row, 0]];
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
            self.q_in = &self.q_in + &(self.damp * &self.dq);
            return Ok(());
        }

        let itn = iter - 1;
        let slot = (itn - 1) % self.memory;
        let start = if itn > self.memory {
            itn - self.memory + 1
        } else {
            1
        };
        let hist_len = self.memory.min(itn);

        let dq_norm = self.dq.dot(&self.dq).sqrt();
        let mut omega = if dq_norm > (WFAC / MAXW) {
            WFAC / dq_norm
        } else {
            MAXW
        };
        if omega < MINW {
            omega = MINW;
        }
        self.omega[slot] = omega;

        let delta_df = &self.dq - &self.dqlast;
        let mut inv = delta_df.dot(&delta_df).sqrt();
        inv = inv.max(f64::EPSILON);
        inv = 1.0 / inv;
        for idx in 0..self.ndim {
            self.df[[idx, slot]] = inv * delta_df[idx];
        }

        let beta_len = hist_len * hist_len;
        self.beta_workspace[..beta_len].fill(0.0);
        self.c_workspace.slice_mut(s![..hist_len]).fill(0.0);

        for j in start..=itn {
            let i = (j - 1) % self.memory;
            let df_i = self.df.column(i);
            let df_slot = self.df.column(slot);
            let a_is = df_i.dot(&df_slot);
            self.a[[i, slot]] = a_is;
            self.a[[slot, i]] = a_is;
            self.c_workspace[i] = self.omega[i] * df_i.dot(&self.dq);
        }

        for j in start..=itn {
            let i = (j - 1) % self.memory;
            let row_limit = (slot + 1).min(hist_len);
            for row in 0..row_limit {
                let beta_idx = Self::beta_index(hist_len, row, i);
                self.beta_workspace[beta_idx] = self.omega[row] * self.omega[i] * self.a[[row, i]];
            }
            let diag_idx = Self::beta_index(hist_len, i, i);
            self.beta_workspace[diag_idx] += OMEGA0 * OMEGA0;
        }

        self.solve_beta_transposed_in_place(hist_len)?;

        let q_before = self.q_in.clone();
        let qlast = self.qlast_in.clone();
        for idx in 0..self.ndim {
            self.u[[idx, slot]] =
                self.damp * self.df[[idx, slot]] + inv * (q_before[idx] - qlast[idx]);
        }

        self.dqlast.assign(&self.dq);
        self.qlast_in.assign(&q_before);

        self.q_in = &q_before + &(self.damp * &self.dq);
        for j in start..=itn {
            let i = (j - 1) % self.memory;
            let coeff = self.omega[i] * self.c_workspace[i];
            for idx in 0..self.ndim {
                self.q_in[idx] -= coeff * self.u[[idx, i]];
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
        self.beta_matrix.fill(0.0);
        self.c_matrix.fill(0.0);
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
            b_workspace: Array2::zeros((max_vectors + 1, max_vectors + 1)),
            rhs_workspace: Array1::zeros(max_vectors + 1),
        }
    }

    fn solve_diis_coefficients(&mut self) -> Result<Array1<f64>> {
        let n = self.errors.len();
        let mut b = self.b_workspace.slice_mut(s![..n + 1, ..n + 1]);
        b.fill(0.0);
        for i in 0..n {
            for j in 0..n {
                b[[i, j]] = self.errors[i].dot(&self.errors[j]);
            }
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

    fn commit_latest_error(&mut self) {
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
            match self.solve_diis_coefficients() {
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

    fn reset(&mut self) {
        self.vectors.clear();
        self.errors.clear();
        self.mixed.fill(0.0);
        self.current_input.fill(0.0);
        self.latest_error.fill(0.0);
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

/// Kerker damping mixer with k0 parameter for charge screening.
///
/// Uses Kerker damping: dq_mixed = dq / (1 + (|k0| * |dq|)^2)
/// This suppresses large charge fluctuations which are often unphysical.
///
/// Reference: Kerker, G. K.; Roothaan, C. C. J. Phys. Rev. 1959, 114, 687.
pub struct KerkerMixer {
    alpha: f64,
    k0: f64,
    mixed: Array1<f64>,
    current_input: Array1<f64>,
    latest_error: Array1<f64>,
}

impl KerkerMixer {
    pub fn new(dim: usize, alpha: f64, k0: f64) -> Self {
        Self {
            alpha,
            k0,
            mixed: Array1::zeros(dim),
            current_input: Array1::zeros(dim),
            latest_error: Array1::zeros(dim),
        }
    }
}

impl Mixer for KerkerMixer {
    fn next(&mut self) -> Result<()> {
        let dq_norm_sq = self.latest_error.dot(&self.latest_error);
        let kerker_factor = 1.0 / (1.0 + (self.k0 * dq_norm_sq.sqrt()).powi(2));
        let effective_alpha = self.alpha * kerker_factor;
        self.mixed = &self.current_input + &(effective_alpha * &self.latest_error);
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

fn preconditioner_scale(preconditioner: ResidualPreconditioner, residual: &Array1<f64>) -> f64 {
    let q2 = rms_norm(residual).powi(2);
    let (screening, min_scale) = match preconditioner {
        ResidualPreconditioner::Kerker {
            screening,
            min_scale,
        }
        | ResidualPreconditioner::ThomasFermi {
            screening,
            min_scale,
        } => (screening.abs(), min_scale),
    };
    let denom = q2 + screening * screening;
    let scale = if denom > 0.0 { q2 / denom } else { 1.0 };
    scale.clamp(min_scale.clamp(0.0, 1.0), 1.0)
}

/// Residual preconditioner wrapper for SCC population/multipole mixers.
pub struct PreconditionedMixer {
    inner: Box<dyn Mixer>,
    preconditioner: ResidualPreconditioner,
    current_input: Array1<f64>,
    latest_output: Array1<f64>,
    latest_error: Array1<f64>,
    conditioned_output: Array1<f64>,
}

impl PreconditionedMixer {
    pub fn new(dim: usize, inner: Box<dyn Mixer>, preconditioner: ResidualPreconditioner) -> Self {
        Self {
            inner,
            preconditioner,
            current_input: Array1::zeros(dim),
            latest_output: Array1::zeros(dim),
            latest_error: Array1::zeros(dim),
            conditioned_output: Array1::zeros(dim),
        }
    }

    fn apply_preconditioner(&mut self) {
        self.latest_error = &self.latest_output - &self.current_input;
        let scale = preconditioner_scale(self.preconditioner, &self.latest_error);
        self.conditioned_output = &self.current_input + &(scale * &self.latest_error);
    }
}

impl Mixer for PreconditionedMixer {
    fn next(&mut self) -> Result<()> {
        self.inner.next()
    }

    fn set(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.current_input.len());
        self.current_input.assign(vector);
        self.inner.set(vector);
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.latest_output.len());
        self.latest_output.assign(vector);
        self.apply_preconditioner();
        self.inner.diff(&self.conditioned_output);
    }

    fn get(&self) -> Array1<f64> {
        self.inner.get()
    }

    fn write_into(&self, out: &mut Array1<f64>) {
        self.inner.write_into(out);
    }

    fn set_segment(&mut self, offset: usize, values: &[f64]) {
        assign_segment(&mut self.current_input, offset, values);
        self.inner.set_segment(offset, values);
    }

    fn diff_segment(&mut self, offset: usize, values: &[f64]) {
        assign_segment(&mut self.latest_output, offset, values);
    }

    fn finalize_diff(&mut self) {
        self.apply_preconditioner();
        self.inner.diff(&self.conditioned_output);
    }

    fn write_segment(&self, offset: usize, out: &mut [f64]) {
        self.inner.write_segment(offset, out);
    }

    fn get_error(&self) -> f64 {
        rms_norm(&self.latest_error)
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.current_input.fill(0.0);
        self.latest_output.fill(0.0);
        self.latest_error.fill(0.0);
        self.conditioned_output.fill(0.0);
    }
}

/// Enum wrapper for all mixer types, providing a unified interface.
pub enum MixerEnum {
    Damp(LinearMixer),
    Broyden(BroydenMixer),
    AdaptiveBroyden(AdaptiveBroydenMixer),
    DIIS(PulayMixer),
    Kerker(KerkerMixer),
    Preconditioned(PreconditionedMixer),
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

    pub fn new_kerker(dim: usize, alpha: f64, k0: f64) -> Self {
        MixerEnum::Kerker(KerkerMixer::new(dim, alpha, k0))
    }
}

impl Mixer for MixerEnum {
    fn next(&mut self) -> Result<()> {
        match self {
            MixerEnum::Damp(m) => m.next(),
            MixerEnum::Broyden(m) => m.next(),
            MixerEnum::AdaptiveBroyden(m) => m.next(),
            MixerEnum::DIIS(m) => m.next(),
            MixerEnum::Kerker(m) => m.next(),
            MixerEnum::Preconditioned(m) => m.next(),
        }
    }

    fn set(&mut self, vector: &Array1<f64>) {
        match self {
            MixerEnum::Damp(m) => m.set(vector),
            MixerEnum::Broyden(m) => m.set(vector),
            MixerEnum::AdaptiveBroyden(m) => m.set(vector),
            MixerEnum::DIIS(m) => m.set(vector),
            MixerEnum::Kerker(m) => m.set(vector),
            MixerEnum::Preconditioned(m) => m.set(vector),
        }
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        match self {
            MixerEnum::Damp(m) => m.diff(vector),
            MixerEnum::Broyden(m) => m.diff(vector),
            MixerEnum::AdaptiveBroyden(m) => m.diff(vector),
            MixerEnum::DIIS(m) => m.diff(vector),
            MixerEnum::Kerker(m) => m.diff(vector),
            MixerEnum::Preconditioned(m) => m.diff(vector),
        }
    }

    fn get(&self) -> Array1<f64> {
        match self {
            MixerEnum::Damp(m) => m.get(),
            MixerEnum::Broyden(m) => m.get(),
            MixerEnum::AdaptiveBroyden(m) => m.get(),
            MixerEnum::DIIS(m) => m.get(),
            MixerEnum::Kerker(m) => m.get(),
            MixerEnum::Preconditioned(m) => m.get(),
        }
    }

    fn write_into(&self, out: &mut Array1<f64>) {
        match self {
            MixerEnum::Damp(m) => m.write_into(out),
            MixerEnum::Broyden(m) => m.write_into(out),
            MixerEnum::AdaptiveBroyden(m) => m.write_into(out),
            MixerEnum::DIIS(m) => m.write_into(out),
            MixerEnum::Kerker(m) => m.write_into(out),
            MixerEnum::Preconditioned(m) => m.write_into(out),
        }
    }

    fn set_segment(&mut self, offset: usize, values: &[f64]) {
        match self {
            MixerEnum::Damp(m) => m.set_segment(offset, values),
            MixerEnum::Broyden(m) => m.set_segment(offset, values),
            MixerEnum::AdaptiveBroyden(m) => m.set_segment(offset, values),
            MixerEnum::DIIS(m) => m.set_segment(offset, values),
            MixerEnum::Kerker(m) => m.set_segment(offset, values),
            MixerEnum::Preconditioned(m) => m.set_segment(offset, values),
        }
    }

    fn diff_segment(&mut self, offset: usize, values: &[f64]) {
        match self {
            MixerEnum::Damp(m) => m.diff_segment(offset, values),
            MixerEnum::Broyden(m) => m.diff_segment(offset, values),
            MixerEnum::AdaptiveBroyden(m) => m.diff_segment(offset, values),
            MixerEnum::DIIS(m) => m.diff_segment(offset, values),
            MixerEnum::Kerker(m) => m.diff_segment(offset, values),
            MixerEnum::Preconditioned(m) => m.diff_segment(offset, values),
        }
    }

    fn write_segment(&self, offset: usize, out: &mut [f64]) {
        match self {
            MixerEnum::Damp(m) => m.write_segment(offset, out),
            MixerEnum::Broyden(m) => m.write_segment(offset, out),
            MixerEnum::AdaptiveBroyden(m) => m.write_segment(offset, out),
            MixerEnum::DIIS(m) => m.write_segment(offset, out),
            MixerEnum::Kerker(m) => m.write_segment(offset, out),
            MixerEnum::Preconditioned(m) => m.write_segment(offset, out),
        }
    }

    fn finalize_diff(&mut self) {
        match self {
            MixerEnum::Damp(m) => m.finalize_diff(),
            MixerEnum::Broyden(m) => m.finalize_diff(),
            MixerEnum::AdaptiveBroyden(m) => m.finalize_diff(),
            MixerEnum::DIIS(m) => m.finalize_diff(),
            MixerEnum::Kerker(m) => m.finalize_diff(),
            MixerEnum::Preconditioned(m) => m.finalize_diff(),
        }
    }

    fn get_error(&self) -> f64 {
        match self {
            MixerEnum::Damp(m) => m.get_error(),
            MixerEnum::Broyden(m) => m.get_error(),
            MixerEnum::AdaptiveBroyden(m) => m.get_error(),
            MixerEnum::DIIS(m) => m.get_error(),
            MixerEnum::Kerker(m) => m.get_error(),
            MixerEnum::Preconditioned(m) => m.get_error(),
        }
    }

    fn reset(&mut self) {
        match self {
            MixerEnum::Damp(m) => m.reset(),
            MixerEnum::Broyden(m) => m.reset(),
            MixerEnum::AdaptiveBroyden(m) => m.reset(),
            MixerEnum::DIIS(m) => m.reset(),
            MixerEnum::Kerker(m) => m.reset(),
            MixerEnum::Preconditioned(m) => m.reset(),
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
            6.87523567266417672e2,
            3.89672585935521283e2,
            -1.73677826921287675e2,
            9.47613822343099912e1,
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
    fn test_preconditioned_mixer_scales_residual_but_reports_original_error() {
        let inner: Box<dyn Mixer> = Box::new(LinearMixer::new(2, 1.0));
        let mut mixer = PreconditionedMixer::new(
            2,
            inner,
            ResidualPreconditioner::Kerker {
                screening: 0.5,
                min_scale: 0.1,
            },
        );
        let q_in = array![0.0, 0.0];
        let q_out = array![1.0, 0.0];

        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();

        let mixed = mixer.get();
        let q2 = 0.5_f64;
        let scale = q2 / (q2 + 0.25);
        assert!((mixed[0] - scale).abs() < 1e-12);
        assert!(mixed[1].abs() < 1e-12);
        assert!((mixer.get_error() - rms_norm(&q_out)).abs() < 1e-12);
    }

    #[test]
    fn test_preconditioned_mixer_segment_io_matches_flat_vectors() {
        let q_in = array![0.5, 0.3, -0.2, 0.8];
        let q_out = array![1.0, 0.5, -0.1, 0.2];
        let preconditioner = ResidualPreconditioner::ThomasFermi {
            screening: 0.5,
            min_scale: 0.1,
        };

        let mut flat =
            PreconditionedMixer::new(4, Box::new(LinearMixer::new(4, 1.0)), preconditioner);
        flat.set(&q_in);
        flat.diff(&q_out);
        flat.next().unwrap();

        let mut segmented =
            PreconditionedMixer::new(4, Box::new(LinearMixer::new(4, 1.0)), preconditioner);
        segmented.set_segment(0, &[q_in[0], q_in[1]]);
        segmented.set_segment(2, &[q_in[2], q_in[3]]);
        segmented.diff_segment(0, &[q_out[0], q_out[1]]);
        segmented.diff_segment(2, &[q_out[2], q_out[3]]);
        segmented.finalize_diff();
        segmented.next().unwrap();

        assert_eq!(segmented.get(), flat.get());
        assert!((segmented.get_error() - flat.get_error()).abs() < 1e-12);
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
