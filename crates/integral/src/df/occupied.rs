use super::{MetricFactor, OccupiedRijTransform};
use crate::{IntegralError, PairError};
use ndarray::{Array2, Array3, ArrayView2, ArrayView3, ArrayViewMut2};

impl OccupiedRijTransform {
    /// Apply RI-J to a batch with concatenated occupied spin columns.
    /// The caller supplies its BLAS backend and the orbital occupation weight.
    pub fn apply_batch<E: std::fmt::Display>(
        &self,
        metric: &MetricFactor,
        trials: ArrayView3<'_, f64>,
        weight: f64,
        gemm: impl Fn(
            f64,
            ArrayView2<'_, f64>,
            ArrayView2<'_, f64>,
            f64,
            ArrayViewMut2<'_, f64>,
        ) -> Result<(), E>,
    ) -> Result<Array3<f64>, PairError> {
        let (batch, nao, nocc) = trials.dim();
        if (nao, nocc) != (self.nao, self.nocc) || metric.naux() != self.naux {
            return Err(PairError(
                "Occupied RI-J trial or metric dimensions disagree".into(),
            ));
        }
        let mut output = Array3::zeros((batch, nao, nocc));
        if output.is_empty() {
            return Ok(output);
        }
        let pairs = nao * nocc;
        let transform = ArrayView2::from_shape((self.naux, pairs), &self.values)
            .expect("occupied transform dimensions");
        let packed = trials.as_standard_layout();
        let rows = packed
            .view()
            .into_shape_with_order((batch, pairs))
            .expect("packed trial dimensions");
        let mut dq = Array2::zeros((self.naux, batch));
        gemm(2.0 * weight, transform, rows.t(), 0.0, dq.view_mut())
            .map_err(|e| PairError(e.to_string()))?;
        metric
            .solve_batch_in_place(dq.as_slice_mut().expect("packed auxiliary RHS"), batch)
            .map_err(|e| PairError(e.to_string()))?;
        let projected = output
            .view_mut()
            .into_shape_with_order((batch, pairs))
            .expect("packed projected response");
        gemm(1.0, dq.t(), transform, 0.0, projected).map_err(|e| PairError(e.to_string()))?;
        Ok(output)
    }

    /// Number of main-basis AOs.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// Number of auxiliary-basis functions.
    #[must_use]
    pub fn naux(&self) -> usize {
        self.naux
    }

    /// Number of occupied orbitals.
    #[must_use]
    pub fn nocc(&self) -> usize {
        self.nocc
    }

    /// Bytes retained by the exact binary64 transform payload.
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.values.len() * std::mem::size_of::<f64>()
    }

    /// Apply the restricted closed-shell RI-J response to an AO-by-occupied
    /// trial `X = C_virtual kappa`.
    ///
    /// This evaluates
    ///
    /// `dq[P] = 4 sum_mu,i T[P,mu,i] X[mu,i]`,
    ///
    /// solves `(P|Q) dc[Q] = dq[P]`, and returns
    ///
    /// `Y[mu,i] = sum_P T[P,mu,i] dc[P]`.
    ///
    /// The returned `Y` is `J[delta D] C_occ`; callers project it with
    /// `C_virtual^T`.  No full-AO response matrix is formed.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for a mismatched trial
    /// shape or auxiliary metric.
    pub fn apply_coulomb(
        &self,
        metric_factor: &MetricFactor,
        trial_occupied: &[f64],
    ) -> Result<Vec<f64>, IntegralError> {
        let expected = self.nao.saturating_mul(self.nocc);
        if trial_occupied.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: trial_occupied.len(),
            });
        }
        if metric_factor.naux() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: metric_factor.naux(),
            });
        }

        let mut delta_rhs = vec![0.0; self.naux];
        let row_width = self.nao * self.nocc;
        for (aux, rhs) in delta_rhs.iter_mut().enumerate() {
            let transform = &self.values[aux * row_width..(aux + 1) * row_width];
            let mut contraction = 0.0;
            for (&left, &right) in transform.iter().zip(trial_occupied) {
                contraction += left * right;
            }
            *rhs = 4.0 * contraction;
        }
        let delta_coefficients = metric_factor.solve(&delta_rhs)?;

        let mut output = vec![0.0; expected];
        for (aux, &coefficient) in delta_coefficients.iter().enumerate() {
            let transform = &self.values[aux * row_width..(aux + 1) * row_width];
            for (target, &value) in output.iter_mut().zip(transform) {
                *target += value * coefficient;
            }
        }
        Ok(output)
    }
}
