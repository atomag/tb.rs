use super::{
    next_down_positive, next_up_nonnegative, rounding_gamma, unit_s, upper_add, upper_mul,
    upper_sqrt, Basis, Engine, IntegralError, OnceLock, RijStoragePrecision, StoredRijTensor,
};
use crate::integrals::{effective_coeffs, quartet_into_scratch, QuartetScratch};
use crate::spherical::shell_transform;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

const METRIC_REGULARIZATION_ABSOLUTE: f64 = 1.0e-14;
const METRIC_REGULARIZATION_RELATIVE: f64 = 1.0e-12;
/// Diagonal regularization policy for auxiliary Coulomb metric solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricRegularization {
    /// Relative shift multiplier applied to the largest absolute metric diagonal.
    pub relative: f64,
    /// Absolute lower bound for the diagonal shift.
    pub absolute: f64,
}

impl MetricRegularization {
    /// Disable fallback diagonal regularization.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            relative: 0.0,
            absolute: 0.0,
        }
    }
}

impl Default for MetricRegularization {
    fn default() -> Self {
        Self {
            relative: METRIC_REGULARIZATION_RELATIVE,
            absolute: METRIC_REGULARIZATION_ABSOLUTE,
        }
    }
}

/// Result of an auxiliary Coulomb metric solve.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricSolve {
    /// Solution coefficients `c` for `(P|Q)c_Q = rhs_P`.
    pub coefficients: Vec<f64>,
    /// Diagonal shift added to the Coulomb metric. Zero means the exact metric
    /// factorization succeeded.
    pub diagonal_shift: f64,
    /// Whether fallback regularization was used.
    pub regularized: bool,
}

type DenseLowerFactor = faer::Mat<f64>;

/// Cached Cholesky factor of an auxiliary Coulomb metric `(P|Q) = L Lᵀ`.
///
/// Built once from [`Basis::eri_2c`] and reused across SCF cycles. The dense
/// lower layout lets the blocked binary64 solver use matrix kernels directly.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricFactor {
    /// Lower-triangular Cholesky factor in solve-oriented dense storage.
    lower: DenseLowerFactor,
    /// Dimension `naux`.
    naux: usize,
    /// Lazily computed spectral-norm bound for the inverse metric. The f64
    /// path never requests it; f32 storage computes it once and reuses it.
    inverse_2_norm_bound: OnceLock<f64>,
    /// Diagonal shift added before factorization (0 if exact).
    pub diagonal_shift: f64,
    /// Whether fallback regularization was used.
    pub regularized: bool,
}

/// Dense symmetric inverse-metric carrier for device-side RI-J prediction.
///
/// Each binary64 inverse entry is split into a leading and trailing binary32
/// value. The authoritative host path continues to use [`MetricFactor`]'s
/// dense binary64 Cholesky solves.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricInversePredictorSnapshot {
    naux: usize,
    high: Vec<f32>,
    low: Vec<f32>,
}

/// Compensated packed Cholesky rows for a device metric solve.
///
/// The lower and transposed views both store contiguous rows. This layout
/// avoids strided device reads in either triangular solve.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricCholeskySnapshot {
    naux: usize,
    lower_high: Vec<f32>,
    lower_low: Vec<f32>,
    lower_tail: Vec<f32>,
    upper_high: Vec<f32>,
    upper_low: Vec<f32>,
    upper_tail: Vec<f32>,
}

impl MetricCholeskySnapshot {
    /// Auxiliary dimension.
    #[must_use]
    pub fn naux(&self) -> usize {
        self.naux
    }

    /// Apply the reconstructed factor on the host for parity diagnostics.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] when `rhs` is not one
    /// auxiliary vector.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, IntegralError> {
        if rhs.len() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: rhs.len(),
            });
        }
        let mut output = rhs.to_vec();
        for row in 0..self.naux {
            let row_offset = row * (row + 1) / 2;
            for column in 0..row {
                let index = row_offset + column;
                let factor = f64::from(self.lower_high[index])
                    + f64::from(self.lower_low[index])
                    + f64::from(self.lower_tail[index]);
                output[row] -= factor * output[column];
            }
            let diagonal = f64::from(self.lower_high[row_offset + row])
                + f64::from(self.lower_low[row_offset + row])
                + f64::from(self.lower_tail[row_offset + row]);
            output[row] /= diagonal;
        }
        for row in (0..self.naux).rev() {
            let row_offset = row * (2 * self.naux - row + 1) / 2;
            for column in row + 1..self.naux {
                let index = row_offset + column - row;
                let factor = f64::from(self.upper_high[index])
                    + f64::from(self.upper_low[index])
                    + f64::from(self.upper_tail[index]);
                output[row] -= factor * output[column];
            }
            let diagonal = f64::from(self.upper_high[row_offset])
                + f64::from(self.upper_low[row_offset])
                + f64::from(self.upper_tail[row_offset]);
            output[row] /= diagonal;
        }
        Ok(output)
    }

    /// Consume the snapshot for one device upload.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        usize,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
    ) {
        (
            self.naux,
            self.lower_high,
            self.lower_low,
            self.lower_tail,
            self.upper_high,
            self.upper_low,
            self.upper_tail,
        )
    }
}

impl MetricInversePredictorSnapshot {
    /// Auxiliary dimension.
    #[must_use]
    pub fn naux(&self) -> usize {
        self.naux
    }

    /// Leading binary32 values in row-major inverse-metric order.
    #[must_use]
    pub fn high(&self) -> &[f32] {
        &self.high
    }

    /// Trailing binary32 residuals in row-major inverse-metric order.
    #[must_use]
    pub fn low(&self) -> &[f32] {
        &self.low
    }

    /// Exact logical device-resident byte count.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.high
            .len()
            .saturating_add(self.low.len())
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Consume the carrier for a zero-copy device upload.
    #[must_use]
    pub fn into_parts(self) -> (usize, Vec<f32>, Vec<f32>) {
        (self.naux, self.high, self.low)
    }

    /// Apply the reconstructed inverse on the host for parity diagnostics.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] when `rhs` is not one
    /// auxiliary vector.
    pub fn apply(&self, rhs: &[f64]) -> Result<Vec<f64>, IntegralError> {
        if rhs.len() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: rhs.len(),
            });
        }
        let mut output = vec![0.0; self.naux];
        for row in 0..self.naux {
            for column in 0..self.naux {
                let index = row * self.naux + column;
                let inverse = f64::from(self.high[index]) + f64::from(self.low[index]);
                output[row] += inverse * rhs[column];
            }
        }
        Ok(output)
    }
}

/// AO-product fitting residual certificate for one auxiliary Coulomb basis.
///
/// The bounds refer to the binary64 integral kernel and the stored Cholesky
/// factor. For every canonical AO product `I=(μν)`, the certified quantity is
/// the Coulomb-metric residual
///
/// `R_I = (I|I) - (I|P) (M + δI)^-1 (Q|I)`,
///
/// where `M=(P|Q)` and `δ` is the reported metric diagonal shift.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityFitCertificate {
    pair_count: usize,
    auxiliary_count: usize,
    residual_diagonal_upper_bounds: Vec<f64>,
    residual_diagonal_sum_upper_bound: f64,
    max_absolute_residual_upper_bound: f64,
    max_diagonal_absolute_residual_upper_bound: f64,
    max_relative_residual_upper_bound: f64,
    rms_absolute_residual_upper_bound: f64,
    metric_diagonal_shift: f64,
}

impl DensityFitCertificate {
    #[must_use]
    pub fn pair_count(&self) -> usize {
        self.pair_count
    }

    #[must_use]
    pub fn auxiliary_count(&self) -> usize {
        self.auxiliary_count
    }

    /// Outward-rounded diagonal residual diagnostics in canonical packed-pair
    /// order.
    ///
    /// These values include the stored factor and solve roundoff. They do not
    /// bound the error of the integral kernel itself and do not prove that the
    /// complete rounded residual matrix is positive semidefinite.
    #[must_use]
    pub fn residual_diagonal_upper_bounds(&self) -> &[f64] {
        &self.residual_diagonal_upper_bounds
    }

    /// Sum of the outward-rounded diagonal residual diagnostics.
    #[must_use]
    pub fn residual_diagonal_sum_upper_bound(&self) -> f64 {
        self.residual_diagonal_sum_upper_bound
    }

    #[must_use]
    pub fn max_absolute_residual_upper_bound(&self) -> f64 {
        self.max_absolute_residual_upper_bound
    }

    /// Maximum absolute residual upper bound restricted to diagonal packed
    /// pairs `(μμ|μμ)` (`i == j`), in the units of the pair diagonal
    /// (Hartree).
    ///
    /// Diagonal self-products are single-center and occupancy-weighted, so
    /// their residual is reducible by atom-centered auxiliary densification;
    /// off-center two-center products are not. This statistic therefore
    /// discriminates fittable semicore defects from irreducible off-center
    /// residuals that the all-pairs maximum conflates.
    #[must_use]
    pub fn max_diagonal_absolute_residual_upper_bound(&self) -> f64 {
        self.max_diagonal_absolute_residual_upper_bound
    }

    #[must_use]
    pub fn max_relative_residual_upper_bound(&self) -> f64 {
        self.max_relative_residual_upper_bound
    }

    /// Whether a canonical packed pair index addresses a diagonal AO product
    /// `(μμ)`.
    ///
    /// The canonical packing is the row-major lower triangle,
    /// `packed = μ(μ+1)/2 + ν` with `μ >= ν` (the layout produced by
    /// [`Basis::eri_pair_diagonal_packed`]), so `packed` is diagonal exactly
    /// when `packed + 1` is a triangular number. The check is exact integer
    /// arithmetic: the float square root only seeds the fixed-up integer
    /// candidate.
    #[must_use]
    pub fn is_diagonal_packed_pair(packed_pair: usize) -> bool {
        // Diagonal (μ, μ) sits at μ(μ+1)/2 + μ = (μ+1)(μ+2)/2 - 1.
        let target = packed_pair + 1;
        let mut root = ((((8 * target + 1) as f64).sqrt() - 1.0) / 2.0) as usize;
        while root * (root + 1) / 2 > target {
            root -= 1;
        }
        while (root + 1) * (root + 2) / 2 <= target {
            root += 1;
        }
        root * (root + 1) / 2 == target
    }

    #[must_use]
    pub fn rms_absolute_residual_upper_bound(&self) -> f64 {
        self.rms_absolute_residual_upper_bound
    }

    /// Diagonal shift used by the stored metric factor.
    #[must_use]
    pub fn metric_diagonal_shift(&self) -> f64 {
        self.metric_diagonal_shift
    }

    /// Whether the certificate refers to a regularized auxiliary metric.
    #[must_use]
    pub fn metric_was_regularized(&self) -> bool {
        self.metric_diagonal_shift != 0.0
    }

    /// Estimate the absolute Coulomb-energy error for one packed density.
    ///
    /// If the complete rounded residual operator `R` is positive semidefinite,
    /// Cauchy-Schwarz gives
    /// `|R_ij| <= sqrt(R_ii R_jj)`. Therefore, with
    /// `s = sum_i sqrt(r_i) |d_i|`, `|d^T R d| / 2 <= s^2 / 2`.
    ///
    /// This method does not prove that premise. The result is an admission
    /// diagnostic, not a rigorous integral-error bound.
    pub fn density_coulomb_energy_psd_estimate(
        &self,
        packed_density: &[f64],
    ) -> Result<f64, IntegralError> {
        let weighted_density = self.residual_weighted_density_l1(packed_density)?;
        Ok(upper_mul(
            0.5,
            upper_mul(weighted_density, weighted_density),
        ))
    }

    /// Estimate the largest packed Coulomb-matrix error for one density.
    ///
    /// This uses the same positive-semidefinite premise as
    /// [`Self::density_coulomb_energy_psd_estimate`].
    pub fn density_coulomb_matrix_max_error_psd_estimate(
        &self,
        packed_density: &[f64],
    ) -> Result<f64, IntegralError> {
        let weighted_density = self.residual_weighted_density_l1(packed_density)?;
        let maximum_weight = self
            .residual_diagonal_upper_bounds
            .iter()
            .copied()
            .map(upper_sqrt)
            .fold(0.0_f64, f64::max);
        Ok(upper_mul(maximum_weight, weighted_density))
    }

    fn residual_weighted_density_l1(&self, packed_density: &[f64]) -> Result<f64, IntegralError> {
        if packed_density.len() != self.pair_count {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.pair_count,
                got: packed_density.len(),
            });
        }
        Ok(self
            .residual_diagonal_upper_bounds
            .iter()
            .zip(packed_density)
            .fold(0.0_f64, |sum, (&residual, &density)| {
                upper_add(sum, upper_mul(upper_sqrt(residual), density.abs()))
            }))
    }
}

struct DensityFitCertificateAccumulator<'a> {
    diagonal: &'a [f64],
    auxiliary_count: usize,
    inverse_l_norm: f64,
    solve_backward_factor: f64,
    residual_diagonal_upper_bounds: Vec<f64>,
    max_absolute: f64,
    max_diagonal_absolute: f64,
    max_relative: f64,
}

fn pair_residual_bound(
    diagonal: f64,
    whitened: &[f64],
    inverse_l_norm: f64,
    solve_backward_factor: f64,
) -> f64 {
    let mut projection = 0.0;
    let mut projection_abs_upper = 0.0;
    for &value in whitened {
        projection += value * value;
        projection_abs_upper = upper_add(projection_abs_upper, upper_mul(value.abs(), value.abs()));
    }

    let whitened_norm = upper_sqrt(projection_abs_upper);
    let solve_error = upper_mul(
        inverse_l_norm,
        upper_mul(solve_backward_factor, whitened_norm),
    );
    let projection_roundoff = upper_mul(rounding_gamma(2 * whitened.len()), projection_abs_upper);
    let projection_error = upper_add(
        upper_add(
            upper_mul(2.0 * whitened_norm, solve_error),
            upper_mul(solve_error, solve_error),
        ),
        projection_roundoff,
    );
    let residual = (diagonal - projection).max(0.0);
    upper_add(residual, projection_error)
}

impl<'a> DensityFitCertificateAccumulator<'a> {
    pub(super) fn new(diagonal: &'a [f64], metric_factor: &MetricFactor) -> Self {
        let auxiliary_count = metric_factor.naux();
        let (inverse_l_norm, solve_backward_factor) = metric_factor.solve_error_factors();
        Self {
            diagonal,
            auxiliary_count,
            inverse_l_norm,
            solve_backward_factor,
            residual_diagonal_upper_bounds: vec![0.0; diagonal.len()],
            max_absolute: 0.0,
            max_diagonal_absolute: 0.0,
            max_relative: 0.0,
        }
    }

    fn accumulate_whitened_batch(
        &mut self,
        metric_factor: &MetricFactor,
        whitened: &mut [f64],
        pair_count: usize,
        mut pair_index: impl FnMut(usize) -> usize,
    ) -> Result<(), IntegralError> {
        metric_factor.forward_solve_pair_major_batch_in_place(whitened, pair_count)?;
        for set in 0..pair_count {
            let values = &whitened[set * self.auxiliary_count..(set + 1) * self.auxiliary_count];
            let pair = pair_index(set);
            let upper = pair_residual_bound(
                self.diagonal[pair],
                values,
                self.inverse_l_norm,
                self.solve_backward_factor,
            );
            self.residual_diagonal_upper_bounds[pair] = upper;
            self.max_absolute = self.max_absolute.max(upper);
            if DensityFitCertificate::is_diagonal_packed_pair(pair) {
                self.max_diagonal_absolute = self.max_diagonal_absolute.max(upper);
            }
            self.max_relative = self.max_relative.max(next_up_nonnegative(
                upper / self.diagonal[pair].abs().max(f64::MIN_POSITIVE),
            ));
        }
        Ok(())
    }

    /// Running maximum relative residual upper bound over the pairs
    /// accumulated so far.
    ///
    /// `max_relative` is only ever updated through `f64::max` in
    /// [`Self::accumulate_whitened_batch`], so it is monotone non-decreasing
    /// over the sweep, and [`Self::finish`] copies it into the certificate
    /// unchanged (no whole-run rescaling or extra term). The partial value is
    /// therefore a valid lower bound on the final
    /// `max_relative_residual_upper_bound`.
    fn running_max_relative_residual(&self) -> f64 {
        self.max_relative
    }

    /// Running maximum absolute residual upper bound (in the units of the
    /// pair diagonal `(ij|ij)`, i.e. Hartree) over the pairs accumulated so
    /// far.
    ///
    /// Like [`Self::running_max_relative_residual`], `max_absolute` is only
    /// ever updated through `f64::max` in
    /// [`Self::accumulate_whitened_batch`], so it is monotone non-decreasing
    /// over the sweep, and [`Self::finish`] copies it into the certificate
    /// unchanged. The partial value is therefore a valid lower bound on the
    /// final `max_absolute_residual_upper_bound`.
    fn running_max_absolute_residual(&self) -> f64 {
        self.max_absolute
    }

    /// Running maximum absolute residual upper bound restricted to diagonal
    /// packed pairs (`i == j`), in the units of the pair diagonal (Hartree),
    /// over the pairs accumulated so far.
    ///
    /// Like the other running maxima, `max_diagonal_absolute` is only ever
    /// updated through `f64::max` in [`Self::accumulate_whitened_batch`], so
    /// it is monotone non-decreasing over the sweep, and [`Self::finish`]
    /// copies it into the certificate unchanged. The partial value is
    /// therefore a valid lower bound on the final
    /// `max_diagonal_absolute_residual_upper_bound`.
    fn running_max_diagonal_absolute_residual(&self) -> f64 {
        self.max_diagonal_absolute
    }

    fn finish(self, metric_factor: &MetricFactor) -> DensityFitCertificate {
        let pair_count = self.diagonal.len();
        // Reduce in packed-pair order. The certificate is independent of the
        // shell traversal used to generate the three-center rows.
        let residual_diagonal_sum_upper_bound = self
            .residual_diagonal_upper_bounds
            .iter()
            .fold(0.0_f64, |sum, &upper| upper_add(sum, upper));
        let residual_square = self
            .residual_diagonal_upper_bounds
            .iter()
            .fold(0.0_f64, |sum, &upper| {
                upper_add(sum, upper_mul(upper, upper))
            });
        DensityFitCertificate {
            pair_count,
            auxiliary_count: self.auxiliary_count,
            residual_diagonal_upper_bounds: self.residual_diagonal_upper_bounds,
            residual_diagonal_sum_upper_bound,
            max_absolute_residual_upper_bound: self.max_absolute,
            max_diagonal_absolute_residual_upper_bound: self.max_diagonal_absolute,
            max_relative_residual_upper_bound: self.max_relative,
            rms_absolute_residual_upper_bound: if pair_count == 0 {
                0.0
            } else {
                upper_sqrt(next_up_nonnegative(residual_square / pair_count as f64))
            },
            metric_diagonal_shift: metric_factor.diagonal_shift,
        }
    }
}

impl MetricFactor {
    /// Dimension of the auxiliary basis.
    #[must_use]
    pub fn naux(&self) -> usize {
        self.naux
    }

    /// Number of mathematical lower-triangular factor values.
    #[must_use]
    pub fn packed_len(&self) -> usize {
        self.naux.saturating_mul(self.naux + 1) / 2
    }

    /// Bytes occupied by the solve-oriented factor payload.
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.naux
            .saturating_mul(self.naux)
            .saturating_mul(std::mem::size_of::<f64>())
    }

    /// Construct a dense double-single inverse for predictor-only device
    /// metric application.
    ///
    /// This performs the same packed-Cholesky batch solve as
    /// [`Self::solve_batch_in_place`] with the identity as its right-hand
    /// sides. No new metric factorization or numerical branch is introduced.
    /// The final SCF correction continues to use the packed binary64 factor.
    #[must_use]
    pub fn inverse_predictor_snapshot(&self) -> MetricInversePredictorSnapshot {
        let mut inverse = vec![0.0; self.naux.saturating_mul(self.naux)];
        for index in 0..self.naux {
            inverse[index * self.naux + index] = 1.0;
        }
        self.solve_batch_in_place(&mut inverse, self.naux)
            .expect("identity has the MetricFactor batch shape");
        let high = inverse
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        let low = inverse
            .iter()
            .zip(&high)
            .map(|(&value, &high)| (value - f64::from(high)) as f32)
            .collect::<Vec<_>>();
        MetricInversePredictorSnapshot {
            naux: self.naux,
            high,
            low,
        }
    }

    /// The metric itself, `M = L Lᵀ`, split into leading and trailing
    /// binary32 planes in dense row-major order.
    ///
    /// Reconstructing it from the stored factor rather than re-evaluating
    /// `(P|Q)` keeps it exactly consistent with whatever
    /// [`Self::inverse_predictor_snapshot`] inverts, regularization shift
    /// included. A device that applies `M⁻¹` as an explicit matvec needs `M`
    /// to form the residual that corrects it.
    #[must_use]
    pub fn metric_planes(&self) -> (Vec<f32>, Vec<f32>) {
        let naux = self.naux;
        let mut rows = vec![0.0_f32; naux * naux];
        let mut residuals = vec![0.0_f32; naux * naux];
        rows.par_chunks_mut(naux)
            .zip(residuals.par_chunks_mut(naux))
            .enumerate()
            .for_each(|(row, (high, low))| {
                for column in 0..naux {
                    // L is lower triangular, so the inner product runs to the
                    // shorter of the two rows.
                    let mut value = 0.0_f64;
                    for k in 0..=row.min(column) {
                        value += self.lower[(row, k)] * self.lower[(column, k)];
                    }
                    let leading = value as f32;
                    high[column] = leading;
                    low[column] = (value - f64::from(leading)) as f32;
                }
            });
        (rows, residuals)
    }

    /// Copy the stored Cholesky factor into compensated packed device rows.
    ///
    /// The first view stores `L`. The second view stores `L transpose`.
    /// Both views preserve the authoritative binary64 factor in three binary32
    /// planes without constructing an explicit inverse.
    #[must_use]
    pub fn cholesky_snapshot(&self) -> MetricCholeskySnapshot {
        let packed = self.packed_len();
        let mut lower_high = Vec::with_capacity(packed);
        let mut lower_low = Vec::with_capacity(packed);
        let mut lower_tail = Vec::with_capacity(packed);
        let mut upper_high = Vec::with_capacity(packed);
        let mut upper_low = Vec::with_capacity(packed);
        let mut upper_tail = Vec::with_capacity(packed);
        for row in 0..self.naux {
            for column in 0..=row {
                let value = self.lower[(row, column)];
                let high = value as f32;
                let remainder = value - f64::from(high);
                let low = remainder as f32;
                lower_high.push(high);
                lower_low.push(low);
                lower_tail.push((remainder - f64::from(low)) as f32);
            }
            for column in row..self.naux {
                let value = self.lower[(column, row)];
                let high = value as f32;
                let remainder = value - f64::from(high);
                let low = remainder as f32;
                upper_high.push(high);
                upper_low.push(low);
                upper_tail.push((remainder - f64::from(low)) as f32);
            }
        }
        MetricCholeskySnapshot {
            naux: self.naux,
            lower_high,
            lower_low,
            lower_tail,
            upper_high,
            upper_low,
            upper_tail,
        }
    }

    /// Certified upper bound for `||(L Lᵀ)⁻¹||₂`.
    ///
    /// The lower-triangular inverse `Z` is computed and verified one column at
    /// a time, so the certificate needs `O(naux)` scratch instead of retaining
    /// another metric-sized matrix. We evaluate `R = I - L Z` with directed
    /// roundoff allowances. If `||R||₂ <= ||R||F < 1`, the exact inverse of the
    /// stored binary64 factor obeys
    ///
    /// `||L⁻¹||₂ <= ||Z||F / (1 - ||R||F)`.
    ///
    /// Squaring that enclosure bounds `||(L Lᵀ)⁻¹||₂`. This residual
    /// verification is global: unlike a Ritz residual from inverse iteration,
    /// it cannot silently converge to a non-dominant eigenpair. Every positive
    /// accumulation and final division is rounded outward. The value is
    /// computed once on first use.
    #[must_use]
    pub fn inverse_2_norm_upper_bound(&self) -> f64 {
        *self
            .inverse_2_norm_bound
            .get_or_init(|| self.compute_inverse_2_norm_upper_bound())
    }

    pub(super) fn solve_error_factors(&self) -> (f64, f64) {
        let inverse_l_norm = upper_sqrt(self.inverse_2_norm_upper_bound());
        // Bounding |||L|||₂ by its Frobenius norm avoids reconstructing L*y for
        // every AO pair because forward substitution is backward stable with
        // |ΔL| <= γ_{2n+3}|L|.
        let mut lower_frobenius_sq = 0.0_f64;
        for row in 0..self.naux {
            for column in 0..=row {
                let value = self.lower[(row, column)].abs();
                lower_frobenius_sq = upper_add(lower_frobenius_sq, upper_mul(value, value));
            }
        }
        let solve_backward_factor = upper_mul(
            rounding_gamma(2 * self.naux + 3),
            upper_sqrt(lower_frobenius_sq),
        );
        (inverse_l_norm, solve_backward_factor)
    }

    fn compute_inverse_2_norm_upper_bound(&self) -> f64 {
        if self.naux == 0 {
            return 0.0;
        }

        let n = self.naux;
        let mut diag = Vec::with_capacity(n);
        let mut sub_cols = Vec::with_capacity(n * (n - 1) / 2);
        let mut col_offsets = Vec::with_capacity(n);
        for k in 0..n {
            diag.push(self.lower[(k, k)]);
            col_offsets.push(sub_cols.len());
            for row in (k + 1)..n {
                sub_cols.push(self.lower[(row, k)]);
            }
        }

        let col_squares: Vec<(f64, f64)> = (0..n)
            .into_par_iter()
            .map_init(
                || (vec![0.0_f64; n], vec![0.0_f64; n], vec![0.0_f64; n]),
                |(x_buf, prod_buf, abs_buf), column| {
                    let len = n - column;
                    let x = &mut x_buf[..len];
                    let prod = &mut prod_buf[..len];
                    let abs_prod = &mut abs_buf[..len];
                    x.fill(0.0);
                    x[0] = 1.0;
                    for k_local in 0..len {
                        let k = column + k_local;
                        let xk = x[k_local] / diag[k];
                        x[k_local] = xk;
                        let start = col_offsets[k];
                        let sub = &sub_cols[start..start + (len - 1 - k_local)];
                        let dst = &mut x[k_local + 1..len];
                        for (d, &l) in dst.iter_mut().zip(sub) {
                            *d -= l * xk;
                        }
                    }

                    let mut col_inv_sq = 0.0_f64;
                    for &v in x.iter() {
                        let a = v.abs();
                        col_inv_sq = upper_add(col_inv_sq, upper_mul(a, a));
                    }

                    prod.fill(0.0);
                    abs_prod.fill(0.0);
                    for k_local in 0..len {
                        let k = column + k_local;
                        let xk = x[k_local];
                        let axk = xk.abs();
                        prod[k_local] += diag[k] * xk;
                        abs_prod[k_local] += diag[k].abs() * axk;
                        let start = col_offsets[k];
                        let sub = &sub_cols[start..start + (len - 1 - k_local)];
                        let p_dst = &mut prod[k_local + 1..len];
                        let a_dst = &mut abs_prod[k_local + 1..len];
                        for r in 0..sub.len() {
                            let l = sub[r];
                            p_dst[r] += l * xk;
                            a_dst[r] += l.abs() * axk;
                        }
                    }

                    let mut col_res_sq = 0.0_f64;
                    for r in 0..len {
                        let m = r + 1;
                        let abs_gamma = rounding_gamma(2 * m);
                        if abs_gamma >= 1.0 {
                            return (col_inv_sq, f64::INFINITY);
                        }
                        let abs_denom = next_down_positive(1.0 - abs_gamma);
                        let underflow_guard = upper_mul(m as f64, f64::MIN_POSITIVE);
                        let abs_sum = next_up_nonnegative(
                            upper_add(abs_prod[r], underflow_guard) / abs_denom,
                        );
                        let (target, sub_roundoff) = if r == 0 {
                            (1.0, rounding_gamma(1))
                        } else {
                            (0.0, 0.0)
                        };
                        let evaluated_residual = (target - prod[r]).abs();
                        let prod_roundoff = upper_mul(abs_gamma, abs_sum);
                        let target_roundoff =
                            upper_mul(sub_roundoff, upper_add(target, prod[r].abs()));
                        let residual = upper_add(
                            evaluated_residual,
                            upper_add(prod_roundoff, target_roundoff),
                        );
                        col_res_sq = upper_add(col_res_sq, upper_mul(residual, residual));
                    }
                    (col_inv_sq, col_res_sq)
                },
            )
            .collect();

        let mut inverse_square = 0.0;
        let mut residual_square = 0.0;
        for (col_inv_sq, col_res_sq) in col_squares {
            inverse_square = upper_add(inverse_square, col_inv_sq);
            residual_square = upper_add(residual_square, col_res_sq);
        }
        let inverse_frobenius = upper_sqrt(inverse_square);
        let residual_frobenius = upper_sqrt(residual_square);
        if !residual_frobenius.is_finite() || residual_frobenius >= 1.0 {
            return f64::INFINITY;
        }
        let denominator = next_down_positive(1.0 - residual_frobenius);
        if denominator <= 0.0 {
            return f64::INFINITY;
        }
        let inverse_lower_2_norm = next_up_nonnegative(inverse_frobenius / denominator);
        upper_mul(inverse_lower_2_norm, inverse_lower_2_norm)
    }

    /// Solve `(P|Q)c = rhs` with blocked binary64 triangular solves.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `rhs.len() != naux`.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, IntegralError> {
        if rhs.len() != self.naux {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.naux,
                got: rhs.len(),
            });
        }
        let mut solution = rhs.to_vec();
        self.solve_batch_in_place(&mut solution, 1)?;
        Ok(solution)
    }

    /// Solve a row-major batch `(P|Q) C[Q,s] = rhs[P,s]` in place over the
    /// contiguous right-hand-side axis. The metric factor is read once while
    /// all CPHF density sets are updated together.
    pub fn solve_batch(&self, rhs: &[f64], nset: usize) -> Result<Vec<f64>, IntegralError> {
        let expected = self.naux * nset;
        if rhs.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: rhs.len(),
            });
        }
        let mut solution = rhs.to_vec();
        self.solve_batch_in_place(&mut solution, nset)?;
        Ok(solution)
    }

    /// Solve a row-major batch in place.
    ///
    /// The auxiliary row is the slow axis and the density-set axis is
    /// contiguous: `rhs[P * nset + set]`. All arithmetic uses binary64.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if the batch shape does
    /// not match this factor.
    pub fn solve_batch_in_place(
        &self,
        solution: &mut [f64],
        nset: usize,
    ) -> Result<(), IntegralError> {
        let expected = self.naux.saturating_mul(nset);
        if solution.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: solution.len(),
            });
        }
        let mut rhs = faer::MatMut::from_row_major_slice_mut(solution, self.naux, nset);
        self.lower
            .as_ref()
            .solve_lower_triangular_in_place(&mut rhs);
        self.lower
            .as_ref()
            .transpose()
            .solve_upper_triangular_in_place(&mut rhs);
        Ok(())
    }

    /// Apply only the forward triangular solve `L Y = rhs` in place.
    ///
    /// This exposes the whitened auxiliary vector used by the RI Coulomb
    /// energy certificate without changing the solve-oriented factor.
    pub fn forward_solve_batch_in_place(
        &self,
        values: &mut [f64],
        nset: usize,
    ) -> Result<(), IntegralError> {
        let expected = self.naux.saturating_mul(nset);
        if values.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: values.len(),
            });
        }
        let mut rhs = faer::MatMut::from_row_major_slice_mut(values, self.naux, nset);
        self.lower
            .as_ref()
            .solve_lower_triangular_in_place(&mut rhs);
        Ok(())
    }

    /// Apply `L⁻¹` to a pair-major batch in place.
    ///
    /// Pair-major storage `[set * naux + auxiliary]` is the column-major
    /// representation of the `naux × nset` right-hand-side matrix, so the
    /// triangular solve can consume the three-center batch without a transpose.
    pub fn forward_solve_pair_major_batch_in_place(
        &self,
        values: &mut [f64],
        nset: usize,
    ) -> Result<(), IntegralError> {
        let expected = self.naux.saturating_mul(nset);
        if values.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: values.len(),
            });
        }
        let mut rhs = faer::MatMut::from_column_major_slice_mut(values, self.naux, nset);
        self.lower
            .as_ref()
            .solve_lower_triangular_in_place(&mut rhs);
        Ok(())
    }

    /// Propagate componentwise absolute bounds through only `L⁻¹`.
    pub fn propagate_forward_absolute_bounds_batch_in_place(
        &self,
        bounds: &mut [f64],
        nset: usize,
    ) -> Result<(), IntegralError> {
        let expected = self.naux.saturating_mul(nset);
        if bounds.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: bounds.len(),
            });
        }
        for row in 0..self.naux {
            let row_start = row * nset;
            for column in 0..row {
                let factor = self.lower[(row, column)].abs();
                let column_start = column * nset;
                for set in 0..nset {
                    bounds[row_start + set] = upper_add(
                        bounds[row_start + set],
                        upper_mul(factor, bounds[column_start + set]),
                    );
                }
            }
            let inverse_diagonal = 1.0 / self.lower[(row, row)].abs();
            for value in &mut bounds[row_start..row_start + nset] {
                *value = upper_mul(*value, inverse_diagonal);
            }
        }
        Ok(())
    }

    /// Propagate componentwise absolute RHS error bounds through the
    /// Cholesky solve in place.
    ///
    /// If `|δrhs| <= bounds` componentwise, the returned values satisfy
    /// `|A⁻¹δrhs| <= bounds` for `A = L Lᵀ`. The recurrence applies triangle
    /// inequalities to the same forward/back substitutions as
    /// [`MetricFactor::solve_batch_in_place`].
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if the batch shape does
    /// not match this factor.
    pub fn propagate_absolute_bounds_batch_in_place(
        &self,
        bounds: &mut [f64],
        nset: usize,
    ) -> Result<(), IntegralError> {
        let expected = self.naux.saturating_mul(nset);
        if bounds.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: bounds.len(),
            });
        }
        for row in 0..self.naux {
            let row_start = row * nset;
            for column in 0..row {
                let factor = self.lower[(row, column)].abs();
                let column_start = column * nset;
                for set in 0..nset {
                    bounds[row_start + set] = upper_add(
                        bounds[row_start + set],
                        upper_mul(factor, bounds[column_start + set]),
                    );
                }
            }
            let inverse_diagonal = 1.0 / self.lower[(row, row)].abs();
            for value in &mut bounds[row_start..row_start + nset] {
                *value = upper_mul(*value, inverse_diagonal);
            }
        }
        for row in (0..self.naux).rev() {
            let row_start = row * nset;
            for column in row + 1..self.naux {
                let factor = self.lower[(column, row)].abs();
                let column_start = column * nset;
                for set in 0..nset {
                    bounds[row_start + set] = upper_add(
                        bounds[row_start + set],
                        upper_mul(factor, bounds[column_start + set]),
                    );
                }
            }
            let inverse_diagonal = 1.0 / self.lower[(row, row)].abs();
            for value in &mut bounds[row_start..row_start + nset] {
                *value = upper_mul(*value, inverse_diagonal);
            }
        }
        Ok(())
    }

    /// Componentwise outward bound for `|rhs - L Lᵀ coefficients|`.
    ///
    /// Forming a full interval triangular solve loses all correlation between
    /// its centers and grows catastrophically on an otherwise usable
    /// auxiliary metric. This a-posteriori residual evaluates the same packed
    /// factor instead. Dot-product and subtraction roundoff are added
    /// explicitly, so
    ///
    /// `||coefficients - V⁻¹ rhs||₂ <= ||V⁻¹||₂ * ||residual_bound||₂`.
    pub(super) fn normal_equation_residual_bounds(
        &self,
        rhs: &[f64],
        coefficients: &[f64],
        nset: usize,
    ) -> Result<Vec<f64>, IntegralError> {
        let expected = self.naux.saturating_mul(nset);
        for values in [rhs, coefficients] {
            if values.len() != expected {
                return Err(IntegralError::GammaLengthMismatch {
                    expected,
                    got: values.len(),
                });
            }
        }

        let mut transposed_product = vec![0.0; expected];
        let mut transposed_error = vec![0.0; expected];
        for row in 0..self.naux {
            let row_start = row * nset;
            for column in row..self.naux {
                let factor = self.lower[(column, row)];
                let column_start = column * nset;
                for set in 0..nset {
                    let term = factor * coefficients[column_start + set];
                    transposed_product[row_start + set] += term;
                    transposed_error[row_start + set] = upper_add(
                        transposed_error[row_start + set],
                        upper_mul(factor.abs(), coefficients[column_start + set].abs()),
                    );
                }
            }
            let gamma = rounding_gamma(2 * (self.naux - row));
            for set in 0..nset {
                transposed_error[row_start + set] =
                    upper_mul(gamma, transposed_error[row_start + set]);
            }
        }

        let mut residual_bound = vec![0.0; expected];
        for row in 0..self.naux {
            let row_start = row * nset;
            let gamma = rounding_gamma(2 * (row + 1));
            for set in 0..nset {
                let mut product = 0.0;
                let mut product_abs = 0.0;
                let mut propagated_error = 0.0;
                for column in 0..=row {
                    let factor = self.lower[(row, column)];
                    let source = column * nset + set;
                    product += factor * transposed_product[source];
                    product_abs = upper_add(
                        product_abs,
                        upper_mul(factor.abs(), transposed_product[source].abs()),
                    );
                    propagated_error = upper_add(
                        propagated_error,
                        upper_mul(factor.abs(), transposed_error[source]),
                    );
                }
                let evaluated_residual = (rhs[row_start + set] - product).abs();
                let product_roundoff = upper_mul(gamma, product_abs);
                let subtraction_roundoff = upper_mul(
                    rounding_gamma(1),
                    upper_add(rhs[row_start + set].abs(), product.abs()),
                );
                residual_bound[row_start + set] = upper_add(
                    evaluated_residual,
                    upper_add(
                        propagated_error,
                        upper_add(product_roundoff, subtraction_roundoff),
                    ),
                );
            }
        }
        Ok(residual_bound)
    }
}

impl Basis {
    /// Solve this basis's 2-center Coulomb metric `(P|Q)c_Q = rhs_P`.
    ///
    /// This is the same conditioned Cholesky solve used internally by
    /// [`Basis::density_fitted_coulomb_matrix`]: it first tries the exact metric,
    /// then retries with a tiny diagonal regularization if the metric is singular
    /// or numerically indefinite. It is exposed so external density-fitting
    /// drivers can split 3-center contractions/projections across threads while
    /// still using the in-crate metric validation.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `rhs.len() != nao`, or
    /// [`IntegralError::MetricNotPositiveDefinite`] if the metric cannot be
    /// Cholesky factored.
    pub fn solve_coulomb_metric(&self, rhs: &[f64]) -> Result<Vec<f64>, IntegralError> {
        Ok(self.solve_coulomb_metric_with_report(rhs)?.coefficients)
    }

    /// Solve this basis's 2-center Coulomb metric and report conditioning details.
    ///
    /// Uses [`MetricRegularization::default`] as a fallback if the exact Cholesky
    /// factorization fails.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `rhs.len() != nao`, or
    /// [`IntegralError::MetricNotPositiveDefinite`] if both the exact and
    /// regularized metric factorizations fail.
    pub fn solve_coulomb_metric_with_report(
        &self,
        rhs: &[f64],
    ) -> Result<MetricSolve, IntegralError> {
        self.solve_coulomb_metric_with_regularization(rhs, MetricRegularization::default())
    }

    /// Solve this basis's 2-center Coulomb metric with caller-selected fallback
    /// regularization.
    ///
    /// The exact metric is always tried first. If it fails, the retry shift is
    /// `max(max_diag_abs * regularization.relative, regularization.absolute)`.
    /// Passing [`MetricRegularization::none`] disables the retry.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `rhs.len() != nao`, or
    /// [`IntegralError::MetricNotPositiveDefinite`] if the metric cannot be
    /// factored under the selected policy.
    pub fn solve_coulomb_metric_with_regularization(
        &self,
        rhs: &[f64],
        regularization: MetricRegularization,
    ) -> Result<MetricSolve, IntegralError> {
        let expected = self.nao();
        if rhs.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: rhs.len(),
            });
        }
        solve_spd_conditioned_with_regularization(&self.eri_2c(), rhs, regularization)
    }

    /// Certified upper bound on `max_μ |(μμ|μμ) - (μμ|P) M⁻¹ (Q|μμ)|` over
    /// diagonal single-orbital self-products `(μμ)` only, avoiding evaluation
    /// of off-diagonal `(μν)` AO pairs.
    pub fn max_diagonal_rij_residual(
        &self,
        aux: &Basis,
        metric_factor: &MetricFactor,
    ) -> Result<f64, IntegralError> {
        let naux = aux.nao();
        if naux != metric_factor.naux() {
            return Err(IntegralError::GammaLengthMismatch {
                expected: metric_factor.naux(),
                got: naux,
            });
        }
        let shells = self.shells();
        if shells.is_empty() || self.nao() == 0 {
            return Ok(0.0);
        }
        let (inverse_l_norm, solve_backward_factor) = metric_factor.solve_error_factors();
        let aux_shells = aux.shells();
        let aux_eff: Vec<Vec<f64>> = aux_shells.iter().map(effective_coeffs).collect();
        let aux_c2s: Vec<Option<Vec<f64>>> = aux_shells.iter().map(shell_transform).collect();
        let mut aux_offsets = Vec::with_capacity(aux_shells.len());
        let mut offset = 0usize;
        for sp in aux_shells {
            aux_offsets.push(offset);
            offset += sp.n_func();
        }
        let unit_eff = [1.0];
        (0..shells.len())
            .into_par_iter()
            .map_init(
                QuartetScratch::default,
                |scratch, ish| -> Result<f64, IntegralError> {
                    let si = &shells[ish];
                    let ni = si.n_func();
                    if ni == 0 {
                        return Ok(0.0);
                    }
                    let eff_i = effective_coeffs(si);
                    let c2s_i = shell_transform(si);
                    let len4 = quartet_into_scratch(
                        scratch,
                        Engine::Auto,
                        [si, si, si, si],
                        [&eff_i, &eff_i, &eff_i, &eff_i],
                        [
                            c2s_i.as_deref(),
                            c2s_i.as_deref(),
                            c2s_i.as_deref(),
                            c2s_i.as_deref(),
                        ],
                    );
                    debug_assert_eq!(len4, ni * ni * ni * ni);
                    let stride4 = ni * ni + 1;
                    let mut diag = vec![0.0_f64; ni];
                    for mu in 0..ni {
                        diag[mu] = scratch.block[(mu * ni + mu) * stride4];
                    }
                    let mut whitened = vec![0.0_f64; ni * naux];
                    for (psh, sp) in aux_shells.iter().enumerate() {
                        let np = sp.n_func();
                        if np == 0 {
                            continue;
                        }
                        let dummy = unit_s(sp.center());
                        let len3 = quartet_into_scratch(
                            scratch,
                            Engine::Auto,
                            [si, si, sp, &dummy],
                            [&eff_i, &eff_i, &aux_eff[psh], &unit_eff],
                            [
                                c2s_i.as_deref(),
                                c2s_i.as_deref(),
                                aux_c2s[psh].as_deref(),
                                None,
                            ],
                        );
                        debug_assert_eq!(len3, ni * ni * np);
                        let p_off = aux_offsets[psh];
                        for mu in 0..ni {
                            let src = (mu * ni + mu) * np;
                            let dst = mu * naux + p_off;
                            whitened[dst..dst + np].copy_from_slice(&scratch.block[src..src + np]);
                        }
                    }
                    metric_factor.forward_solve_pair_major_batch_in_place(&mut whitened, ni)?;
                    let mut max_diag = 0.0_f64;
                    for mu in 0..ni {
                        let upper = pair_residual_bound(
                            diag[mu],
                            &whitened[mu * naux..(mu + 1) * naux],
                            inverse_l_norm,
                            solve_backward_factor,
                        );
                        max_diag = max_diag.max(upper);
                    }
                    Ok(max_diag)
                },
            )
            .try_reduce(|| 0.0_f64, |a, b| Ok(a.max(b)))
    }

    /// Factor this basis's 2-center Coulomb metric `(P|Q)` once, returning a
    /// reusable [`MetricFactor`] for repeated solves across SCF cycles.
    ///
    /// The exact metric is tried first; on failure, a diagonal regularization
    /// shift is applied (same policy as
    /// [`Basis::solve_coulomb_metric_with_regularization`]).
    ///
    /// # Errors
    /// Returns [`IntegralError::MetricNotPositiveDefinite`] if the metric
    /// cannot be factored under the selected policy.
    pub fn factor_coulomb_metric_with_regularization(
        &self,
        regularization: MetricRegularization,
    ) -> Result<MetricFactor, IntegralError> {
        let naux = self.nao();
        let mut lower = DenseLowerFactor::zeros(naux, naux);
        self.fill_metric_lower(lower.as_mut(), Engine::Auto, 0.);
        let scale = (0..naux)
            .map(|i| lower[(i, i)].abs())
            .filter(|x| x.is_finite())
            .fold(0., f64::max);
        let mut shift = 0.;
        while let Err(error) = factor_dense(&mut lower) {
            let retry = metric_regularization_shift_from_scale(scale, regularization);
            if shift != 0. || retry <= 0. {
                return Err(error.into_error(&mut lower, |matrix| {
                    self.fill_metric_lower(matrix.as_mut(), Engine::Auto, shift)
                }));
            }
            shift = retry;
            self.fill_metric_lower(lower.as_mut(), Engine::Auto, shift);
        }
        Ok(MetricFactor {
            lower,
            naux,
            inverse_2_norm_bound: OnceLock::new(),
            diagonal_shift: shift,
            regularized: shift != 0.,
        })
    }

    /// Build an exact retained three-center tensor and certify the auxiliary
    /// fit of every canonical AO product.
    ///
    /// Work is blocked over AO products. Only the retained tensor plus
    /// `O(naux * pair_batch)` scratch are live; no four-index ERI tensor or
    /// second RI-sized transpose is formed.
    pub fn build_rij_with_fit_certificate(
        &self,
        aux: &Basis,
        metric_factor: &MetricFactor,
        pair_batch: usize,
    ) -> Result<(StoredRijTensor, DensityFitCertificate), IntegralError> {
        if metric_factor.naux() != aux.nao() {
            return Err(IntegralError::GammaLengthMismatch {
                expected: aux.nao(),
                got: metric_factor.naux(),
            });
        }
        let stored = self
            .eri_3c_builder(aux)
            .build_packed_stored(RijStoragePrecision::F64);
        let diagonal = self.eri_pair_diagonal_packed();
        let npair = diagonal.len();
        let naux = aux.nao();
        let batch = pair_batch.max(1).min(npair.max(1));
        let mut accumulator = DensityFitCertificateAccumulator::new(&diagonal, metric_factor);

        for pair_start in (0..npair).step_by(batch) {
            let nset = (npair - pair_start).min(batch);
            let mut whitened = vec![0.0; naux.saturating_mul(nset)];
            for set in 0..nset {
                for auxiliary in 0..naux {
                    whitened[set * naux + auxiliary] = stored.value(pair_start + set, auxiliary);
                }
            }
            accumulator.accumulate_whitened_batch(metric_factor, &mut whitened, nset, |set| {
                pair_start + set
            })?;
        }

        Ok((stored, accumulator.finish(metric_factor)))
    }

    /// Certify the auxiliary fit without retaining an RI-sized tensor.
    ///
    /// Exact three-center rows are generated in bounded AO-pair batches,
    /// whitened, and reduced directly into the residual certificate. Peak
    /// carrier storage is `O(pair_batch * naux)` instead of
    /// `O(nao² * naux)`.
    pub fn certify_rij_fit_streaming(
        &self,
        aux: &Basis,
        metric_factor: &MetricFactor,
        pair_batch: usize,
    ) -> Result<DensityFitCertificate, IntegralError> {
        Ok(self
            .certify_rij_fit_streaming_impl(
                aux,
                metric_factor,
                pair_batch,
                f64::INFINITY,
                f64::INFINITY,
                f64::INFINITY,
            )?
            .expect("no finite abort threshold: the streaming pass always completes"))
    }

    /// Like [`Basis::certify_rij_fit_streaming`], but stops as soon as the
    /// running maximum relative residual upper bound provably exceeds
    /// `abort_above`.
    ///
    /// Returns `Ok(None)` when the sweep was aborted: the auxiliary basis
    /// cannot certify at or below `abort_above`, because the running maximum
    /// is monotone non-decreasing and is copied unchanged into the final
    /// certificate. `Ok(Some(certificate))` means the full pass completed;
    /// the certificate is bit-identical to what
    /// [`Basis::certify_rij_fit_streaming`] returns.
    pub fn certify_rij_fit_streaming_bounded(
        &self,
        aux: &Basis,
        metric_factor: &MetricFactor,
        pair_batch: usize,
        abort_above: f64,
    ) -> Result<Option<DensityFitCertificate>, IntegralError> {
        self.certify_rij_fit_streaming_impl(
            aux,
            metric_factor,
            pair_batch,
            abort_above,
            f64::INFINITY,
            f64::INFINITY,
        )
    }

    /// Like [`Basis::certify_rij_fit_streaming_bounded`], but aborts as soon
    /// as either the running maximum relative residual upper bound provably
    /// exceeds `abort_above_relative`, or the running maximum absolute
    /// residual upper bound (Hartree, the units of the pair diagonal
    /// `(ij|ij)`) provably exceeds `abort_above_absolute`.
    ///
    /// Pass `f64::INFINITY` to disable either threshold. Both running maxima
    /// are monotone non-decreasing over the sweep and are copied unchanged
    /// into the final certificate, so an abort (`Ok(None)`) proves the full
    /// pass would exceed the corresponding threshold too; an auxiliary the
    /// full pass would accept is never aborted. `Ok(Some(certificate))` means
    /// the full pass completed; the certificate is bit-identical to what
    /// [`Basis::certify_rij_fit_streaming`] returns.
    pub fn certify_rij_fit_streaming_bounded_abs(
        &self,
        aux: &Basis,
        metric_factor: &MetricFactor,
        pair_batch: usize,
        abort_above_relative: f64,
        abort_above_absolute: f64,
    ) -> Result<Option<DensityFitCertificate>, IntegralError> {
        self.certify_rij_fit_streaming_impl(
            aux,
            metric_factor,
            pair_batch,
            abort_above_relative,
            abort_above_absolute,
            f64::INFINITY,
        )
    }

    /// Like [`Basis::certify_rij_fit_streaming_bounded`], but aborts as soon
    /// as either the running maximum relative residual upper bound provably
    /// exceeds `abort_above_relative`, or the running maximum absolute
    /// residual upper bound restricted to diagonal packed pairs `(μμ)`
    /// (Hartree, the units of the pair diagonal `(μμ|μμ)`) provably exceeds
    /// `abort_above_diagonal_absolute`.
    ///
    /// Pass `f64::INFINITY` to disable either threshold. Both running maxima
    /// are monotone non-decreasing over the sweep and are copied unchanged
    /// into the final certificate, so an abort (`Ok(None)`) proves the full
    /// pass would exceed the corresponding threshold too; an auxiliary the
    /// full pass would accept is never aborted. `Ok(Some(certificate))` means
    /// the full pass completed; the certificate is bit-identical to what
    /// [`Basis::certify_rij_fit_streaming`] returns.
    pub fn certify_rij_fit_streaming_bounded_diag(
        &self,
        aux: &Basis,
        metric_factor: &MetricFactor,
        pair_batch: usize,
        abort_above_relative: f64,
        abort_above_diagonal_absolute: f64,
    ) -> Result<Option<DensityFitCertificate>, IntegralError> {
        self.certify_rij_fit_streaming_impl(
            aux,
            metric_factor,
            pair_batch,
            abort_above_relative,
            f64::INFINITY,
            abort_above_diagonal_absolute,
        )
    }

    fn certify_rij_fit_streaming_impl(
        &self,
        aux: &Basis,
        metric_factor: &MetricFactor,
        pair_batch: usize,
        abort_above_relative: f64,
        abort_above_absolute: f64,
        abort_above_diagonal_absolute: f64,
    ) -> Result<Option<DensityFitCertificate>, IntegralError> {
        if metric_factor.naux() != aux.nao() {
            return Err(IntegralError::GammaLengthMismatch {
                expected: aux.nao(),
                got: metric_factor.naux(),
            });
        }
        let diagonal = self.eri_pair_diagonal_packed();
        let npair = diagonal.len();
        let naux = aux.nao();
        let batch = pair_batch.max(1).min(npair.max(1));
        let builder = self.eri_3c_builder(aux);
        let mut accumulator = DensityFitCertificateAccumulator::new(&diagonal, metric_factor);
        let mut rows = vec![0.; batch * naux];
        for start in (0..npair).step_by(batch) {
            let end = (start + batch).min(npair);
            let block = &mut rows[..(end - start) * naux];
            builder.fill_pair_range(start..end, block)?;
            accumulator
                .accumulate_whitened_batch(metric_factor, block, end - start, |i| start + i)?;
            if accumulator.running_max_relative_residual() > abort_above_relative
                || accumulator.running_max_absolute_residual() > abort_above_absolute
                || accumulator.running_max_diagonal_absolute_residual()
                    > abort_above_diagonal_absolute
            {
                return Ok(None);
            }
        }
        Ok(Some(accumulator.finish(metric_factor)))
    }
}
pub(super) fn solve_spd_conditioned(
    metric: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, IntegralError> {
    Ok(
        solve_spd_conditioned_with_regularization(metric, rhs, MetricRegularization::default())?
            .coefficients,
    )
}

fn solve_spd_conditioned_with_regularization(
    metric: &[f64],
    rhs: &[f64],
    regularization: MetricRegularization,
) -> Result<MetricSolve, IntegralError> {
    match solve_spd_with_diagonal_shift(metric, rhs, 0.0) {
        Ok(coefficients) => Ok(MetricSolve {
            coefficients,
            diagonal_shift: 0.0,
            regularized: false,
        }),
        Err(IntegralError::MetricNotPositiveDefinite { .. }) => {
            let shift = metric_regularization_shift(metric, regularization);
            if shift <= 0.0 {
                return solve_spd_with_diagonal_shift(metric, rhs, 0.0).map(|coefficients| {
                    MetricSolve {
                        coefficients,
                        diagonal_shift: 0.0,
                        regularized: false,
                    }
                });
            }
            solve_spd_with_diagonal_shift(metric, rhs, shift).map(|coefficients| MetricSolve {
                coefficients,
                diagonal_shift: shift,
                regularized: true,
            })
        }
        Err(error) => Err(error),
    }
}

fn metric_regularization_shift(metric: &[f64], regularization: MetricRegularization) -> f64 {
    let n = (metric.len() as f64).sqrt() as usize;
    let mut scale = 0.0_f64;
    for i in 0..n {
        let value = metric[i * n + i].abs();
        if value.is_finite() {
            scale = scale.max(value);
        }
    }
    metric_regularization_shift_from_scale(scale, regularization)
}

fn metric_regularization_shift_from_scale(scale: f64, regularization: MetricRegularization) -> f64 {
    let relative = if regularization.relative.is_finite() && regularization.relative > 0.0 {
        regularization.relative
    } else {
        0.0
    };
    let absolute = if regularization.absolute.is_finite() && regularization.absolute > 0.0 {
        regularization.absolute
    } else {
        0.0
    };
    (scale * relative).max(absolute)
}

fn solve_spd_with_diagonal_shift(
    metric: &[f64],
    rhs: &[f64],
    diagonal_shift: f64,
) -> Result<Vec<f64>, IntegralError> {
    let n = rhs.len();
    debug_assert_eq!(metric.len(), n * n);

    let value = |row: usize, column: usize| {
        if row < column {
            0.
        } else {
            metric[row * n + column] + if row == column { diagonal_shift } else { 0. }
        }
    };
    let mut lower = DenseLowerFactor::from_fn(n, n, value);
    if let Err(error) = factor_dense(&mut lower) {
        return Err(error.into_error(&mut lower, |matrix| {
            for column in 0..n {
                for row in column..n {
                    matrix[(row, column)] = value(row, column);
                }
            }
        }));
    }
    let factor = MetricFactor {
        lower,
        naux: n,
        inverse_2_norm_bound: OnceLock::new(),
        diagonal_shift,
        regularized: diagonal_shift != 0.0,
    };
    factor.solve(rhs)
}

/// Defer the scalar diagnostic reconstruction until an error escapes the
/// regularization policy. Invalid diagonal values are already known exactly.
#[derive(Debug)]
struct MetricCholeskyFailure {
    pivot: usize,
    diagonal_value: Option<f64>,
}

impl MetricCholeskyFailure {
    fn into_error(
        self,
        matrix: &mut DenseLowerFactor,
        restore: impl FnOnce(&mut DenseLowerFactor),
    ) -> IntegralError {
        let value = self.diagonal_value.unwrap_or_else(|| {
            restore(matrix);
            reconstruct_pivot(matrix, self.pivot)
        });
        IntegralError::MetricNotPositiveDefinite {
            pivot: self.pivot,
            value,
        }
    }
}

fn factor_dense(dense: &mut DenseLowerFactor) -> Result<(), MetricCholeskyFailure> {
    let n = dense.nrows();
    let scales = (0..n).map(|i| dense[(i, i)].sqrt()).collect::<Vec<_>>();
    if let Some((pivot, _)) = scales
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value <= 0.0)
    {
        let value = dense[(pivot, pivot)];
        return Err(MetricCholeskyFailure {
            pivot,
            diagonal_value: Some(value),
        });
    }
    for column in 0..n {
        for row in column..n {
            dense[(row, column)] /= scales[row] * scales[column];
        }
    }
    {
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
        let parallelism = faer::get_global_parallelism();
        let params = Default::default();
        let mut memory = MemBuffer::new(cholesky_in_place_scratch::<f64>(n, parallelism, params));
        cholesky_in_place(
            dense.as_mut(),
            Default::default(),
            parallelism,
            MemStack::new(&mut memory),
            params,
        )
        .map_err(|error| {
            let faer::linalg::cholesky::llt::factor::LltError::NonPositivePivot { index } = error;
            MetricCholeskyFailure {
                pivot: index,
                diagonal_value: None,
            }
        })?;
    }
    for column in 0..n {
        // The factorization may use the upper triangle as workspace.
        for row in 0..column {
            dense[(row, column)] = 0.0;
        }
        for row in column..n {
            dense[(row, column)] *= scales[row];
        }
    }
    Ok(())
}

#[cfg(test)]
mod compact_factor_tests {
    use super::*;

    #[test]
    fn metric_worker_parity() {
        let basis = Basis::new(
            (0..8)
                .map(|i| {
                    crate::Shell::new(
                        i % 4,
                        [i as f64 * 0.31, -0.12, 0.4],
                        vec![1.1, 0.3],
                        vec![0.7, -0.2],
                    )
                    .unwrap()
                })
                .collect(),
        );
        let build = |workers, shift| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let n = basis.nao();
                    let mut dense = DenseLowerFactor::zeros(n, n);
                    basis.fill_metric_lower(dense.as_mut(), Engine::Auto, shift);
                    (0..n)
                        .flat_map(|r| (0..=r).map(move |c| (r, c)))
                        .map(|(r, c)| dense[(r, c)].to_bits())
                        .collect::<Vec<_>>()
                })
        };
        for shift in [0.0, 1e-8] {
            assert_eq!(build(1, shift), build(4, shift));
        }
    }

    #[test]
    fn dense_factor_bits() {
        for n in [1, 17, 129, 257] {
            let source = faer::Mat::from_fn(n, n, |row, column| {
                if row == column {
                    n as f64 + 1.0 + row as f64 / n as f64
                } else {
                    ((row + column + 3) as f64).sin() * 0.125
                }
            });
            let scales: Vec<_> = (0..n).map(|i| source[(i, i)].sqrt()).collect();
            let normalized = faer::Mat::from_fn(n, n, |row, column| {
                source[(row, column)] / (scales[row] * scales[column])
            });
            let reference = normalized.llt(faer::Side::Lower).unwrap();
            let mut got = source;
            factor_dense(&mut got).unwrap();
            for row in 0..n {
                for column in 0..n {
                    let expected = if row >= column {
                        scales[row] * reference.L()[(row, column)]
                    } else {
                        0.0
                    };
                    assert_eq!(
                        got[(row, column)].to_bits(),
                        expected.to_bits(),
                        "n={n} row={row} col={column}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    static PIVOT_DIAGNOSTIC_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn reconstruct_pivot(lower: &mut DenseLowerFactor, target: usize) -> f64 {
    #[cfg(test)]
    PIVOT_DIAGNOSTIC_CALLS.with(|calls| calls.set(calls.get() + 1));
    for row in 0..=target {
        let mut pivot = lower[(row, row)];
        for column in 0..row {
            pivot -= lower[(row, column)].powi(2);
        }
        if row == target || !pivot.is_finite() || pivot <= 0.0 {
            return pivot;
        }
        lower[(row, row)] = pivot.sqrt();
        for next in row + 1..=target {
            let mut value = lower[(next, row)];
            for column in 0..row {
                value -= lower[(next, column)] * lower[(row, column)];
            }
            lower[(next, row)] = value / lower[(row, row)];
        }
    }
    f64::NAN
}

#[cfg(test)]
mod tests;
