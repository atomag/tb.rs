//! Physical-forcing compression of a stable quadratic electronic response.
//!
//! E(q,a)=q^T B a+q^T K q/2, K=L L^T>0, W=L^-1 B.
//! A truncated left SVD basis U_r gives q_r=-L^-T U_r U_r^T W a and
//! E_r=-||U_r^T W a||^2/2. The exact-arithmetic omission is
//! E_r-E_full=||(I-U_r U_r^T)W a||^2/2 >= 0.
//! No molecular energies, densities, learned coefficients or response snapshots
//! select this basis. Inputs are live physical K and B at one declared anchor.
use crate::error::{Error, Result};
use nalgebra::DMatrix;

/// One compressed evaluation and fixed-operator truncation estimates.
#[derive(Clone, Copy, Debug)]
pub struct CompressedResponseEvaluation {
    /// Negative variational relaxation energy of the retained response space.
    pub relaxation_hartree: f64,
    /// Exact-arithmetic upper bound on E_compressed-E_full for these amplitudes.
    /// Floating-point roundoff and errors in the supplied K/B are excluded.
    pub quadratic_energy_tail_bound: f64,
    /// Upper bound on the Euclidean amplitude-gradient error, same restrictions.
    pub amplitude_gradient_tail_bound: f64,
}
/// Geometry/anchor-owned physical response factors.
/// The column units/scales of B define the dimensionless amplitudes a and must
/// be chosen explicitly by the physical caller. This constructor does not
/// rescale columns from training samples. A geometry/density change requires
/// rebuilding the factors, including differentiation of them where needed.
#[derive(Debug, Clone)]
pub struct StableResponseCompression {
    modes: usize,
    channels: usize,
    rank: usize,
    reduced: Vec<f64>,
    reconstruction: Vec<f64>,
    tail_squared: f64,
    spectrum: Vec<f64>,
}
fn invalid(s: &str) -> Error {
    Error::InvalidInput(format!("revgxtb physical response compression: {s}"))
}
impl StableResponseCompression {
    /// Factor a row-major K (modes x modes) and B (modes x channels).
    /// `tail_budget` bounds the squared Frobenius norm of discarded whitened
    /// forcing. Rank is selected from the singular spectrum; no fixed rank is
    /// assumed. Soft/negative curvature is an error, without a shifted pivot.
    /// Preparation costs include the K factorization and all physical inputs.
    ///
    /// ```
    /// use tb::xtb::revgxtb::StableResponseCompression;
    /// let c=StableResponseCompression::new(2,1,&[2.,0.,0.,3.],&[1.,0.],1e-14).unwrap();
    /// let mut gradient=[0.]; let mut work=vec![0.;c.rank()];
    /// let e=c.evaluate_into(&[0.2],&mut work,&mut gradient).unwrap();
    /// assert!((e.relaxation_hartree+0.01).abs()<1e-14);
    /// assert!((gradient[0]+0.1).abs()<1e-14);
    /// ```
    pub fn new(
        modes: usize,
        channels: usize,
        k: &[f64],
        b: &[f64],
        tail_budget: f64,
    ) -> Result<Self> {
        if modes == 0
            || modes > 4096
            || channels == 0
            || channels > 256
            || modes.checked_mul(modes) != Some(k.len())
            || modes.checked_mul(channels) != Some(b.len())
            || !tail_budget.is_finite()
            || tail_budget < 0.
            || k.iter().chain(b).any(|v| !v.is_finite())
        {
            return Err(invalid("invalid dimensions, coefficients or tail budget"));
        }
        let scale = k.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        let mut l = vec![0.; k.len()];
        for i in 0..modes {
            for j in 0..=i {
                if (k[i * modes + j] - k[j * modes + i]).abs() > 1e-12 * scale {
                    return Err(invalid("asymmetric physical stiffness"));
                }
                let mut v = 0.5 * k[i * modes + j] + 0.5 * k[j * modes + i];
                for t in 0..j {
                    v -= l[i * modes + t] * l[j * modes + t];
                }
                if i == j {
                    if !v.is_finite() || v <= scale * f64::EPSILON * (32. * modes as f64) {
                        return Err(invalid("soft/unstable modes require explicit treatment"));
                    }
                    l[i * modes + j] = v.sqrt();
                } else {
                    l[i * modes + j] = v / l[j * modes + j];
                }
            }
        }
        let mut w = b.to_vec();
        for i in 0..modes {
            for c in 0..channels {
                let mut v = w[i * channels + c];
                for j in 0..i {
                    v -= l[i * modes + j] * w[j * channels + c];
                }
                w[i * channels + c] = v / l[i * modes + i];
            }
        }
        if w.iter().any(|v| !v.is_finite()) {
            return Err(invalid("whitened forcing overflow"));
        }
        let svd = DMatrix::from_row_slice(modes, channels, &w).svd(true, false);
        let u = svd
            .u
            .ok_or_else(|| invalid("missing left singular vectors"))?;
        let mut order: Vec<_> = (0..svd.singular_values.len()).collect();
        if svd.singular_values.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite singular spectrum"));
        }
        order.sort_by(|&a, &b| svd.singular_values[b].total_cmp(&svd.singular_values[a]));
        let spectrum: Vec<_> = order.iter().map(|&i| svd.singular_values[i]).collect();
        let mut rank = spectrum.len();
        let mut tail = 0.;
        while rank > 0 {
            let candidate = tail + spectrum[rank - 1] * spectrum[rank - 1];
            if candidate > tail_budget {
                break;
            }
            tail = candidate;
            rank -= 1;
        }
        let mut reduced = vec![0.; rank * channels];
        for r in 0..rank {
            for c in 0..channels {
                reduced[r * channels + c] = (0..modes)
                    .map(|i| u[(i, order[r])] * w[i * channels + c])
                    .sum();
            }
        }
        // Recompute the omitted norm; a pure spectrum subtraction can lose
        // small tails when the leading response is large.
        let mut tail_squared = 0.;
        for i in 0..modes {
            for c in 0..channels {
                let residual = w[i * channels + c]
                    - (0..rank)
                        .map(|r| u[(i, order[r])] * reduced[r * channels + c])
                        .sum::<f64>();
                tail_squared += residual * residual;
            }
        }
        let mut reconstruction = vec![0.; modes * rank];
        for r in 0..rank {
            for i in (0..modes).rev() {
                let mut v = u[(i, order[r])];
                for j in i + 1..modes {
                    v -= l[j * modes + i] * reconstruction[j * rank + r];
                }
                reconstruction[i * rank + r] = v / l[i * modes + i];
            }
        }
        if !tail_squared.is_finite()
            || reduced
                .iter()
                .chain(&reconstruction)
                .any(|v| !v.is_finite())
        {
            return Err(invalid("factor overflow"));
        }
        Ok(Self {
            modes,
            channels,
            rank,
            reduced,
            reconstruction,
            tail_squared,
            spectrum,
        })
    }
    /// Retained physical response rank (possibly zero for inactive forcing).
    pub fn rank(&self) -> usize {
        self.rank
    }
    /// Number of explicitly supplied physical forcing channels.
    pub fn channels(&self) -> usize {
        self.channels
    }
    /// Number of external coordinates before compression.
    pub fn modes(&self) -> usize {
        self.modes
    }
    /// Singular values in the stiffness-whitened physical metric, descending.
    pub fn singular_values(&self) -> &[f64] {
        &self.spectrum
    }
    /// Measured squared Frobenius norm of the omitted whitened forcing.
    pub fn discarded_norm_squared(&self) -> f64 {
        self.tail_squared
    }
    /// Compute one scalar and its exact amplitude gradient without allocation.
    /// `work` must have rank entries. Its contents may be passed directly to
    /// `reconstruct_into`. Derivatives of K or B with density/geometry are not
    /// amplitude derivatives and require their own complete chain rule.
    pub fn evaluate_into(
        &self,
        a: &[f64],
        work: &mut [f64],
        gradient: &mut [f64],
    ) -> Result<CompressedResponseEvaluation> {
        if a.len() != self.channels
            || work.len() != self.rank
            || gradient.len() != self.channels
            || a.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("evaluation shape or values"));
        }
        gradient.fill(0.);
        let mut energy = 0.;
        for (row, z) in self.reduced.chunks_exact(self.channels).zip(work) {
            *z = row.iter().zip(a).map(|(b, a)| b * a).sum();
            energy -= 0.5 * (*z) * (*z);
            for (g, b) in gradient.iter_mut().zip(row) {
                *g -= b * (*z);
            }
        }
        let norm = a.iter().fold(0.0_f64, |acc, v| acc.hypot(*v));
        let bound = 0.5 * self.tail_squared * norm * norm;
        let gradient_bound = self.tail_squared * norm;
        if !energy.is_finite()
            || !bound.is_finite()
            || !gradient_bound.is_finite()
            || gradient.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("evaluation overflow"));
        }
        Ok(CompressedResponseEvaluation {
            relaxation_hartree: energy,
            quadratic_energy_tail_bound: bound,
            amplitude_gradient_tail_bound: gradient_bound,
        })
    }
    /// Reconstruct stationary compressed external coordinates q=-L^-T U_r z.
    /// `work` is the rank-length output of `evaluate_into`; `q` has modes entries.
    pub fn reconstruct_into(&self, work: &[f64], q: &mut [f64]) -> Result<()> {
        if work.len() != self.rank || q.len() != self.modes || work.iter().any(|v| !v.is_finite()) {
            return Err(invalid("reconstruction shape or values"));
        }
        if self.rank == 0 {
            q.fill(0.);
            return Ok(());
        }
        for (row, out) in self
            .reconstruction
            .chunks_exact(self.rank)
            .zip(q.iter_mut())
        {
            *out = -row.iter().zip(work).map(|(a, b)| a * b).sum::<f64>();
        }
        if q.iter().any(|v| !v.is_finite()) {
            return Err(invalid("reconstruction overflow"));
        }
        Ok(())
    }
}
