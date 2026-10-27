//! Model-driven elimination of stable electronic-response coordinates.
//!
//! A physical energy owner supplies the blocks of the *same* quadratic
//! orbital-rotation energy: E = E0 + g^T x + x^T H x/2.
//! For x=(p,q), eliminate q only if H_qq is numerically positive definite:
//! q*(p) = -H_qq^-1(g_q + H_qp p).
//! This is exact algebra within the specified quadratic energy. There are
//! no fitted coefficients, molecular labels, clipped gaps or teacher calls.
//! Low-gap/unstable modes must be retained explicitly in p.
//!
//! The caller must derive every block from one consistent electronic-energy
//! functional. The quadratic approximation does not certify full SCF
//! stationarity, geometry derivatives, or cancellation of existing TB terms.
use super::RevGxtbResponse;
use crate::error::{Error, Result};

/// Hessian blocks measured in common, orthonormal orbital-rotation coordinates.
///
/// The coupling has shape (eliminated, retained), row-major. The omitted
/// coordinates may be constructed from physical Fock/Hessian-vector actions
/// without constructing the full parent Hessian or using a molecular database.
#[derive(Clone, Copy, Debug)]
pub struct PhysicalResponseBlocks<'a> {
    /// Value of the same electronic quadratic objective at the anchor, Hartree.
    pub anchor_energy_hartree: f64,
    /// First derivative with respect to explicitly retained response modes.
    pub retained_gradient: &'a [f64],
    /// First derivative with respect to candidate eliminated modes.
    pub eliminated_gradient: &'a [f64],
    /// Retained-retained Hessian, row-major.
    pub retained_hessian: &'a [f64],
    /// Eliminated-retained Hessian, row-major.
    pub coupling_qp: &'a [f64],
    /// Eliminated-eliminated Hessian, row-major and symmetric.
    pub eliminated_hessian: &'a [f64],
}

/// A Schur-reduced quadratic model with an exact stationary reconstruction
/// of the eliminated coordinates.
///
/// The reduced Hessian and gradient are derivatives of the same reduced
/// scalar energy. The eliminated-space maps are prepared once per geometry
/// and can be discarded via `into_reduced` when only the energy model is used.
#[derive(Debug, Clone)]
pub struct StableSchurDownfold {
    effective: RevGxtbResponse,
    retained: Vec<usize>,
    eliminated: Vec<usize>,
    q_origin: Vec<f64>,
    q_linear: Vec<f64>,
}

fn invalid(reason: &str) -> Error {
    Error::InvalidInput(format!("revgxtb model-driven downfold: {reason}"))
}
fn unstable() -> Error {
    Error::Numerical(
        "revgxtb model-driven downfold: soft or unstable external response; retain the mode".into(),
    )
}
fn is_symmetric(a: &[f64], n: usize) -> bool {
    let scale = a.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
    (0..n).all(|i| (0..i).all(|j| (a[i * n + j] - a[j * n + i]).abs() <= 1e-12 * scale))
}

/// Solve L L^T x = rhs in-place, with a validated lower-triangular factor.
fn solve_lower(lower: &[f64], n: usize, rhs: &mut [f64]) {
    for i in 0..n {
        let row = &lower[i * n..i * n + i];
        let dot: f64 = row.iter().zip(&rhs[..i]).map(|(a, b)| a * b).sum();
        rhs[i] = (rhs[i] - dot) / lower[i * n + i];
    }
    for i in (0..n).rev() {
        let mut value = rhs[i];
        for j in i + 1..n {
            value -= lower[j * n + i] * rhs[j];
        }
        rhs[i] = value / lower[i * n + i];
    }
}

impl StableSchurDownfold {
    /// Build a reduced response directly from physical energy/Fock/Hessian blocks.
    ///
    /// Requires at least one retained and one eliminated mode. A positive
    /// determinant alone is insufficient: every Cholesky pivot must resolve
    /// above the floating-point scale. Negative curvature in the retained
    /// block is allowed, because that mode remains variational.
    ///
    /// The reconstructed full coordinate order is [retained, eliminated].
    /// All factorization and linear solves occur here; repeated reduced
    /// energy/gradient evaluation has no eliminated-space work.
    pub fn from_physical_blocks(b: PhysicalResponseBlocks<'_>) -> Result<Self> {
        let p = b.retained_gradient.len();
        let q = b.eliminated_gradient.len();
        if p == 0
            || q == 0
            || p.checked_add(q).is_none()
            || p.checked_mul(p) != Some(b.retained_hessian.len())
            || q.checked_mul(p) != Some(b.coupling_qp.len())
            || q.checked_mul(q) != Some(b.eliminated_hessian.len())
            || !b.anchor_energy_hartree.is_finite()
            || b.retained_gradient
                .iter()
                .chain(b.eliminated_gradient)
                .chain(b.retained_hessian)
                .chain(b.coupling_qp)
                .chain(b.eliminated_hessian)
                .any(|x| !x.is_finite())
            || !is_symmetric(b.retained_hessian, p)
            || !is_symmetric(b.eliminated_hessian, q)
        {
            return Err(invalid(
                "invalid, nonfinite or asymmetric physical response blocks",
            ));
        }

        // Factor only the stable external block. This is the sole cubic setup.
        let scale = b
            .eliminated_hessian
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let threshold = scale.max(1.0) * f64::EPSILON * (32.0 * q as f64);
        let mut lower = vec![0.0; q * q];
        for i in 0..q {
            for j in 0..=i {
                let mut value = b.eliminated_hessian[i * q + j];
                for k in 0..j {
                    value -= lower[i * q + k] * lower[j * q + k];
                }
                if i == j {
                    if !value.is_finite() || value <= threshold {
                        return Err(unstable());
                    }
                    lower[i * q + i] = value.sqrt();
                } else {
                    lower[i * q + j] = value / lower[j * q + j];
                }
            }
        }

        let mut q_origin = b.eliminated_gradient.to_vec();
        solve_lower(&lower, q, &mut q_origin);
        let mut q_linear = vec![0.0; q * p];
        let mut rhs = vec![0.0; q];
        for j in 0..p {
            for i in 0..q {
                rhs[i] = b.coupling_qp[i * p + j];
            }
            solve_lower(&lower, q, &mut rhs);
            for i in 0..q {
                q_linear[i * p + j] = rhs[i];
            }
        }

        let anchor_shift: f64 = b
            .eliminated_gradient
            .iter()
            .zip(&q_origin)
            .map(|(a, z)| a * z)
            .sum();
        let anchor = b.anchor_energy_hartree - 0.5 * anchor_shift;
        let mut gradient = b.retained_gradient.to_vec();
        let mut hessian = b.retained_hessian.to_vec();
        for i in 0..p {
            let mut g_corr = 0.0;
            for k in 0..q {
                g_corr += b.coupling_qp[k * p + i] * q_origin[k];
            }
            gradient[i] -= g_corr;
            for j in 0..p {
                let mut correction = 0.0;
                for k in 0..q {
                    correction += b.coupling_qp[k * p + i] * q_linear[k * p + j];
                }
                hessian[i * p + j] -= correction;
            }
        }
        // Only floating-point asymmetry is removed; this never changes
        // the analytic definition of the Schur complement.
        for i in 0..p {
            for j in 0..i {
                let mean = 0.5 * (hessian[i * p + j] + hessian[j * p + i]);
                hessian[i * p + j] = mean;
                hessian[j * p + i] = mean;
            }
        }
        if !anchor.is_finite()
            || gradient
                .iter()
                .chain(&hessian)
                .chain(&q_origin)
                .chain(&q_linear)
                .any(|x| !x.is_finite())
        {
            return Err(Error::Numerical(
                "revgxtb model-driven downfold: nonfinite Schur result".into(),
            ));
        }
        Ok(Self {
            effective: RevGxtbResponse::new(anchor, gradient, hessian)?,
            retained: (0..p).collect(),
            eliminated: (p..p + q).collect(),
            q_origin,
            q_linear,
        })
    }

    /// Build the physical response blocks from Hessian-vector actions.
    ///
    /// A caller can route `apply_hessian(direction, out)` directly to the
    /// current electronic Fock-response operator. All coordinates use one
    /// orthonormal orbital-rotation metric, ordered [retained, eliminated].
    /// The callback must overwrite the entire output, with no molecular
    /// fitting or independently approximated Hamiltonian for each column.
    ///
    /// This builder makes one action per coordinate and stores only the PP,
    /// QP and QQ blocks. Generating those physical actions still has a
    /// measurable cost and is outside this factorization's timing scope.
    pub fn from_hessian_actions(
        anchor_energy_hartree: f64,
        gradient: &[f64],
        retained_count: usize,
        mut apply_hessian: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
    ) -> Result<Self> {
        let n = gradient.len();
        if retained_count == 0 || retained_count >= n || gradient.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid physical Hessian-action space"));
        }
        let p = retained_count;
        let q = n - p;
        let mut pp = vec![0.0; p * p];
        let mut qp = vec![0.0; q * p];
        let mut qq = vec![0.0; q * q];
        let mut direction = vec![0.0; n];
        let mut action = vec![f64::NAN; n];
        for column in 0..n {
            direction[column] = 1.0;
            action.fill(f64::NAN);
            apply_hessian(&direction, &mut action)?;
            direction[column] = 0.0;
            if action.iter().any(|x| !x.is_finite()) {
                return Err(invalid("incomplete or nonfinite physical Hessian action"));
            }
            if column < p {
                for row in 0..p {
                    pp[row * p + column] = action[row];
                }
                for row in 0..q {
                    qp[row * p + column] = action[p + row];
                }
            } else {
                let j = column - p;
                for row in 0..q {
                    qq[row * q + j] = action[p + row];
                }
                // Check the physical operator's cross-block adjoint identity:
                // H_pq equals H_qp^T for the same variational scalar.
                for row in 0..p {
                    let expected = qp[j * p + row];
                    let actual = action[row];
                    if (actual - expected).abs() > 1e-12 * (1.0 + actual.abs().max(expected.abs()))
                    {
                        return Err(invalid("nonvariational cross-block Hessian action"));
                    }
                }
            }
        }
        Self::from_physical_blocks(PhysicalResponseBlocks {
            anchor_energy_hartree,
            retained_gradient: &gradient[..p],
            eliminated_gradient: &gradient[p..],
            retained_hessian: &pp,
            coupling_qp: &qp,
            eliminated_hessian: &qq,
        })
    }

    /// Reduced energy model containing the exact quadratic Schur complement.
    pub fn reduced(&self) -> &RevGxtbResponse {
        &self.effective
    }

    /// Drop reconstruction data and retain only the reduced variational scalar.
    pub fn into_reduced(self) -> RevGxtbResponse {
        self.effective
    }

    /// Original indices of retained electronic modes, in reduced-model order.
    pub fn retained_indices(&self) -> &[usize] {
        &self.retained
    }

    /// Original indices of eliminated stable electronic modes.
    pub fn eliminated_indices(&self) -> &[usize] {
        &self.eliminated
    }

    /// Recover q*(p) and the complete response coordinates without allocation.
    ///
    /// Requires the full original dimension; overwrites all output entries.
    /// This reconstruction is stationary along eliminated modes and is exact
    /// for the supplied quadratic objective at any retained coordinate.
    pub fn reconstruct_into(&self, p: &[f64], full: &mut [f64]) -> Result<()> {
        if p.len() != self.retained.len()
            || full.len() != self.retained.len() + self.eliminated.len()
            || p.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("reconstruction dimensions or coordinates"));
        }
        full.fill(0.0);
        for (i, &index) in self.retained.iter().enumerate() {
            full[index] = p[i];
        }
        for (i, &index) in self.eliminated.iter().enumerate() {
            let shift: f64 = self.q_linear[i * p.len()..(i + 1) * p.len()]
                .iter()
                .zip(p)
                .map(|(a, b)| a * b)
                .sum();
            full[index] = -self.q_origin[i] - shift;
        }
        if full.iter().any(|x| !x.is_finite()) {
            return Err(invalid("reconstruction overflow"));
        }
        Ok(())
    }
}

impl RevGxtbResponse {
    /// Exact Schur reduction of a prepared quadratic response Hessian.
    ///
    /// This convenience method is for validation and small preassembled
    /// responses. The production model-driven path should construct only
    /// the physical blocks requested by `from_physical_blocks`.
    pub fn downfold_stable(&self, retained: &[usize]) -> Result<StableSchurDownfold> {
        let n = self.dimension();
        if retained.is_empty() || retained.len() >= n {
            return Err(invalid(
                "retain a nonempty strict subset of electronic modes",
            ));
        }
        let mut marked = vec![false; n];
        for &index in retained {
            if index >= n || marked[index] {
                return Err(invalid("invalid or duplicate retained mode"));
            }
            marked[index] = true;
        }
        let eliminated: Vec<usize> = (0..n).filter(|&i| !marked[i]).collect();
        let p = retained.len();
        let q = eliminated.len();
        let gp: Vec<f64> = retained.iter().map(|&i| self.gradient[i]).collect();
        let gq: Vec<f64> = eliminated.iter().map(|&i| self.gradient[i]).collect();
        let pp: Vec<f64> = retained
            .iter()
            .flat_map(|&i| retained.iter().map(move |&j| self.hessian[i * n + j]))
            .collect();
        let qp: Vec<f64> = eliminated
            .iter()
            .flat_map(|&i| retained.iter().map(move |&j| self.hessian[i * n + j]))
            .collect();
        let qq: Vec<f64> = eliminated
            .iter()
            .flat_map(|&i| eliminated.iter().map(move |&j| self.hessian[i * n + j]))
            .collect();
        let mut result = StableSchurDownfold::from_physical_blocks(PhysicalResponseBlocks {
            anchor_energy_hartree: self.anchor_energy,
            retained_gradient: &gp,
            eliminated_gradient: &gq,
            retained_hessian: &pp,
            coupling_qp: &qp,
            eliminated_hessian: &qq,
        })?;
        result.retained = retained.to_vec();
        result.eliminated = eliminated;
        Ok(result)
    }
}
