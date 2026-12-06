//! CPU PCM family with analytic response.
//!
//! Equations follow Lange and Herbert, J. Chem. Phys. 133, 244111 (2010),
//! and the PCM matrix conventions in <https://pyscf.org/_modules/pyscf/solvent/pcm.html>.
//! Exposure row scaling removes inverse exposure at fully buried surface points.
use super::dual::Jet;
use super::electrostatics::{gaussian_coulomb, gaussian_normal};
use super::factor::PcmFactor;
use super::{
    DerivativeOrder, PotentialDerivatives, SmoothCavity, SolvationError, SolvationEvaluation,
    SolvationResult, SurfaceSource,
};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[path = "pcm_gradient.rs"]
mod geometry;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PcmModel {
    Cpcm,
    Cosmo,
    IefPcm,
    SsVpe,
}

impl PcmModel {
    pub const fn scf_label(self) -> &'static str {
        match self {
            Self::Cpcm => "self-consistent C-PCM",
            Self::Cosmo => "self-consistent COSMO",
            Self::IefPcm => "self-consistent IEF-PCM",
            Self::SsVpe => "self-consistent SS(V)PE",
        }
    }

    pub const fn fixed_charge_label(self) -> &'static str {
        match self {
            Self::Cpcm => "fixed-charge C-PCM",
            Self::Cosmo => "fixed-charge COSMO",
            Self::IefPcm => "fixed-charge IEF-PCM",
            Self::SsVpe => "fixed-charge SS(V)PE",
        }
    }

    fn needs_double_layer(self) -> bool {
        matches!(self, Self::IefPcm | Self::SsVpe)
    }

    /// Dielectric screening factor for this PCM flavor.
    pub fn dielectric_factor(self, epsilon: f64) -> f64 {
        let inverse = epsilon.recip();
        match self {
            Self::Cpcm => 1.0 - inverse,
            Self::Cosmo => (1.0 - inverse) / (1.0 + 0.5 * inverse),
            Self::IefPcm | Self::SsVpe => (1.0 - inverse) / (1.0 + inverse),
        }
    }
}

/// Apparent charges and the variational derivative at fixed geometry.
#[derive(Clone, Debug)]
pub struct PcmSolution {
    /// `E = v^T q / 2`, in hartree.
    pub energy: f64,
    /// Raw apparent surface charges that solve the dielectric equation.
    pub charges: Vec<f64>,
    /// `dE/dv = (q + R^T K^-T v)/2`.
    /// Use these charges when assembling an electronic reaction potential.
    pub reaction_charges: Vec<f64>,
}

/// Accuracy of checked linear systems at this cavity geometry.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PcmSolveAccuracy {
    /// Maximum checked residual bound, including the primitive compression error.
    pub relative_residual: Option<f64>,
    pub tolerance: f64,
    pub warning: Option<PcmAccuracyWarning>,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PcmAccuracyWarning {
    pub code: &'static str,
    pub message: &'static str,
}

/// Immutable prepared geometry with one reusable factorization.
/// Exactly buried nodes remain in the cavity and are eliminated from the solve.
#[derive(Clone, Debug)]
pub struct PreparedPcm {
    cavity: SmoothCavity,
    model: PcmModel,
    dielectric: f64,
    factor: f64,
    active: Vec<usize>,
    surface_order: Option<Vec<usize>>,
    solver: PcmFactor,
}

#[cfg(test)]
mod residual_tests {
    use super::*;
    use crate::{CavitySettings, Sphere};

    #[test]
    fn elongated_cavity_satisfies_primal_and_adjoint_equations() {
        let spheres = (0..32)
            .map(|j| {
                let position = ((j * 13) % 32) as f64;
                Sphere {
                    center: [9. * position, 0.2 * position.sin(), 0.3 * position.cos()],
                    radius: 1.9 + 0.1 * position.sin(),
                }
            })
            .collect();
        let cavity = SmoothCavity::new(spheres, CavitySettings::lebedev(26).unwrap()).unwrap();
        let zero = vec![[0.; 3]; cavity.spheres().len()];
        let v: Vec<_> = (0..cavity.points().len())
            .map(|i| (i as f64).sin())
            .collect();
        let values: Vec<_> = v.iter().copied().map(Jet::from).collect();
        for model in [
            PcmModel::Cpcm,
            PcmModel::Cosmo,
            PcmModel::IefPcm,
            PcmModel::SsVpe,
        ] {
            let pcm = PreparedPcm::new(cavity.clone(), model, 5.).unwrap();
            assert!(pcm.active.windows(2).any(|p| p[0] > p[1]));
            assert!(pcm.active_indices().is_sorted());
            let (solution, adjoint) = pcm.state_with_adjoint(&v).unwrap();
            let reaction =
                pcm.symmetric_active_response().unwrap() * DVector::from_column_slice(&v);
            for (actual, expected) in reaction.iter().zip(&solution.reaction_charges) {
                assert!((actual - expected).abs() < crate::factor::SOLVE_TOLERANCE);
            }
            let op = OperatorJet::new(&cavity, model, pcm.factor, &zero, &zero).unwrap();
            let q: Vec<_> = solution.charges.iter().copied().map(Jet::from).collect();
            let lambda: Vec<_> = adjoint.iter().copied().map(Jet::from).collect();
            for (actual, expected) in [
                (op.apply_k(&q), op.apply_r(&values)),
                (op.apply_k_transpose(&lambda), values.clone()),
            ] {
                let norm = expected.iter().map(|x| x.v * x.v).sum::<f64>().sqrt();
                let error = actual
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a.v - b.v).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / norm;
                assert!(
                    error < crate::factor::SOLVE_TOLERANCE,
                    "{model:?}: {error:e}"
                );
            }
            assert!(pcm.solve_accuracy().warning.is_none());
        }
    }
}

impl PreparedPcm {
    /// `dielectric` is the solvent relative permittivity; the cavity has `epsilon = 1`.
    /// Positive infinity selects the conductor limit.
    pub fn new(cavity: SmoothCavity, model: PcmModel, dielectric: f64) -> SolvationResult<Self> {
        if dielectric.is_nan() || dielectric < 1.0 {
            return Err(SolvationError::InvalidInput(
                "PCM dielectric must be at least one".into(),
            ));
        }
        let factor = model.dielectric_factor(dielectric);
        let mut active: Vec<usize> = cavity
            .points()
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.exposure > 0.0).then_some(i))
            .collect();
        if active.is_empty() {
            return Err(SolvationError::InvalidInput(
                "PCM cavity has no exposed surface points".into(),
            ));
        }
        let solver = PcmFactor::new(cavity.points(), &mut active, model, factor)?;
        let surface_order = (!active.is_sorted()).then(|| {
            let mut indices = active.clone();
            indices.sort_unstable();
            indices
        });
        Ok(Self {
            cavity,
            model,
            dielectric,
            factor,
            active,
            surface_order,
            solver,
        })
    }

    pub fn cavity(&self) -> &SmoothCavity {
        &self.cavity
    }
    pub fn model(&self) -> PcmModel {
        self.model
    }
    pub fn dielectric(&self) -> f64 {
        self.dielectric
    }
    /// Number of unknowns after exact elimination of zero-exposure nodes.
    pub fn active_points(&self) -> usize {
        self.active.len()
    }
    /// Cavity point indices with strictly positive smooth exposure.
    pub fn active_indices(&self) -> &[usize] {
        self.surface_order.as_deref().unwrap_or(&self.active)
    }
    /// Retained surface operator and factor storage, excluding cavity/source arrays.
    pub fn matrix_storage_bytes(&self) -> usize {
        self.solver.elements() * std::mem::size_of::<f64>()
    }

    pub fn solve_accuracy(&self) -> PcmSolveAccuracy {
        let relative_residual = self.solver.maximum_residual();
        let tolerance = crate::factor::SOLVE_TOLERANCE;
        PcmSolveAccuracy {
            relative_residual,
            tolerance,
            warning: relative_residual.is_some_and(|r| r > tolerance).then_some(
                PcmAccuracyWarning {
                    code: "pcm_solve_residual",
                    message: "The PCM linear residual exceeds the requested accuracy.",
                },
            ),
        }
    }

    fn validate_potential(&self, potential: &[f64]) -> SolvationResult<()> {
        if potential.len() != self.cavity.points().len() || potential.iter().any(|v| !v.is_finite())
        {
            return Err(SolvationError::InvalidInput(
                "potential must be finite and contain one value per surface point".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn linear_solve_block(
        &self,
        rhs: &DMatrix<f64>,
        transpose: bool,
    ) -> SolvationResult<DMatrix<f64>> {
        let m = self.cavity.points().len();
        if rhs.nrows() != m || rhs.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "PCM right hand side has invalid dimensions or values".into(),
            ));
        }
        let compact = DMatrix::from_fn(self.active.len(), rhs.ncols(), |i, j| {
            rhs[(self.active[i], j)]
        });
        let solved = self.solver.solve(&compact, transpose)?;
        let mut out = DMatrix::zeros(m, rhs.ncols());
        for (i, &full) in self.active.iter().enumerate() {
            for j in 0..rhs.ncols() {
                out[(full, j)] = solved[(i, j)];
            }
        }
        Ok(out)
    }

    fn linear_solve(&self, rhs: &DVector<f64>, transpose: bool) -> SolvationResult<DVector<f64>> {
        let block = DMatrix::from_column_slice(rhs.len(), 1, rhs.as_slice());
        let result = self.linear_solve_block(&block, transpose)?;
        Ok(DVector::from_column_slice(result.as_slice()))
    }

    fn state(&self, potential: &[f64]) -> SolvationResult<(PcmSolution, DVector<f64>)> {
        self.validate_potential(potential)?;
        let v = DMatrix::from_fn(self.active.len(), 1, |i, _| potential[self.active[i]]);
        let adjoint = self.solver.solve(&v, true)?;
        let mut reaction = self.solver.apply_r(&adjoint, true);
        let q = if self.model.needs_double_layer() && self.factor != 0. {
            let q = self.solver.potential_response(&v)?;
            for (r, &p) in reaction.iter_mut().zip(q.iter()) {
                *r = 0.5 * *r + 0.5 * p;
            }
            q
        } else {
            // KW = WKᵀ makes the conductor reaction equal to its raw charge.
            reaction.clone()
        };
        let energy = v
            .iter()
            .zip(q.iter())
            .map(|(&v, &q)| 0.5 * v * q)
            .sum::<f64>();
        if !energy.is_finite() || reaction.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM energy exceeds finite precision".into(),
            ));
        }
        let expand = |values: &DMatrix<f64>| {
            let mut result = vec![0.; potential.len()];
            for (&full, &value) in self.active.iter().zip(values.iter()) {
                result[full] = value;
            }
            result
        };
        Ok((
            PcmSolution {
                energy,
                charges: expand(&q),
                reaction_charges: expand(&reaction),
            },
            DVector::from_vec(expand(&adjoint)),
        ))
    }

    /// Solve for a Gaussian-averaged solute surface potential.
    pub fn solve(&self, potential: &[f64]) -> SolvationResult<PcmSolution> {
        self.state(potential).map(|(solution, _)| solution)
    }

    /// Solve for primal charges, variational reaction charges, and adjoint `K^-T v`.
    pub fn state_with_adjoint(
        &self,
        potential: &[f64],
    ) -> SolvationResult<(PcmSolution, Vec<f64>)> {
        let (solution, adjoint) = self.state(potential)?;
        Ok((solution, adjoint.as_slice().to_vec()))
    }

    /// Apply the symmetric fixed-geometry response `d²E/dv²`.
    pub fn response(&self, delta_v: &[f64]) -> SolvationResult<Vec<f64>> {
        Ok(self.solve(delta_v)?.reaction_charges)
    }

    /// Exact symmetric response operator `Q = sym(K_act^-1 R_act)` on active surface points.
    ///
    /// For any active-point potential vector `v_act`, `q_rxn = Q * v_act` and
    /// `E_pcm = 0.5 * v_act^T * q_rxn`.
    pub fn symmetric_active_response(&self) -> SolvationResult<DMatrix<f64>> {
        let m_act = self.active.len();
        if self.factor == 0.0 {
            return Ok(DMatrix::zeros(m_act, m_act));
        }
        let identity = DMatrix::identity(m_act, m_act);
        let mut sym = if !self.model.needs_double_layer() {
            self.solver
                .symmetric_source_response(identity, self.factor, m_act)?
        } else {
            let mut raw = self.solver.potential_response(&identity)?;
            for j in 0..m_act {
                for i in 0..j {
                    let value = raw[(i, j)] * 0.5 + raw[(j, i)] * 0.5;
                    raw[(i, j)] = value;
                    raw[(j, i)] = value;
                }
            }
            raw
        };
        // Keep the public active response in the original surface order.
        if let Some(order) = &self.surface_order {
            let mut destinations: Vec<_> = self
                .active
                .iter()
                .map(|i| order.binary_search(i).unwrap())
                .collect();
            for i in 0..m_act {
                while destinations[i] != i {
                    let j = destinations[i];
                    sym.swap_rows(i, j);
                    sym.swap_columns(i, j);
                    destinations.swap(i, j);
                }
            }
        }
        if sym.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM symmetric active response exceeds finite precision".into(),
            ));
        }
        Ok(sym)
    }

    /// Pull the variational response back to a supplied source space.
    /// Project the checked surface solution onto the source columns.
    /// The variational response is the symmetric part of this projection.
    pub fn source_response(&self, map: &DMatrix<f64>) -> SolvationResult<DMatrix<f64>> {
        if map.nrows() != self.cavity.points().len() || map.iter().any(|x| !x.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "source map must be finite and match the surface".into(),
            ));
        }
        let compact = DMatrix::from_fn(self.active.len(), map.ncols(), |i, j| {
            map[(self.active[i], j)]
        });
        if !self.model.needs_double_layer() {
            return self
                .solver
                .symmetric_source_response(compact, self.factor, map.ncols());
        }
        let raw = self.solver.potential_response(&compact)?;
        let mut projected = compact.tr_mul(&raw);
        for j in 0..projected.ncols() {
            for i in 0..j {
                let mean = projected[(i, j)] * 0.5 + projected[(j, i)] * 0.5;
                projected[(i, j)] = mean;
                projected[(j, i)] = mean;
            }
        }
        if projected.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM projected response exceeds finite precision".into(),
            ));
        }
        Ok(projected)
    }

    /// Directional derivative `dq_rxn/da` of the variational reaction charges along nuclear
    /// displacement `direction` given surface potential `potential` and its directional
    /// derivative `d_potential` (`dv/da`).
    pub fn reaction_charge_directional(
        &self,
        potential: &[f64],
        d_potential: &[f64],
        direction: &[[f64; 3]],
    ) -> SolvationResult<Vec<f64>> {
        self.validate_potential(potential)?;
        self.validate_potential(d_potential)?;
        let m = potential.len();
        if self.factor == 0.0 {
            return Ok(vec![0.0; m]);
        }
        let (solution, adjoint) = self.state(potential)?;
        let zero = vec![[0.0; 3]; self.cavity.spheres().len()];
        let operators = OperatorJet::new(&self.cavity, self.model, self.factor, direction, &zero)?;
        let v_jet: Vec<Jet> = potential
            .iter()
            .zip(d_potential)
            .map(|(&v, &da)| Jet {
                v,
                a: da,
                b: 0.0,
                ab: 0.0,
            })
            .collect();
        let q_const: Vec<Jet> = solution.charges.iter().copied().map(Jet::from).collect();
        let primal_res = subtract(operators.apply_r(&v_jet), operators.apply_k(&q_const));
        let rhs_q = DVector::from_iterator(m, primal_res.iter().map(|j| j.a));
        let dq = self.linear_solve(&rhs_q, false)?;
        if !self.model.needs_double_layer() {
            // In C-PCM and COSMO, K(R) W(R) = W(R) K(R)^T identically for all R,
            // so q_rxn(R) == q(R) and dq_rxn/da == dq/da.
            return Ok(dq.as_slice().to_vec());
        }
        let lambda_const: Vec<Jet> = adjoint.iter().copied().map(Jet::from).collect();
        let kt_lambda = operators.apply_k_transpose(&lambda_const);
        let rhs_lambda = DVector::from_iterator(
            m,
            d_potential
                .iter()
                .zip(&kt_lambda)
                .map(|(&dv, kt)| dv - kt.a),
        );
        let dlambda = self.linear_solve(&rhs_lambda, true)?;
        let lambda_jet: Vec<Jet> = adjoint
            .iter()
            .zip(dlambda.iter())
            .map(|(&l, &dl)| Jet {
                v: l,
                a: dl,
                b: 0.0,
                ab: 0.0,
            })
            .collect();
        let rt_lambda = operators.apply_r_transpose(&lambda_jet);
        let out: Vec<f64> = dq
            .iter()
            .zip(&rt_lambda)
            .map(|(&qa, rt)| 0.5 * (qa + rt.a))
            .collect();
        if out.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM directional reaction-charge derivative exceeds finite precision".into(),
            ));
        }
        Ok(out)
    }

    /// Energy and complete analytic derivatives supplied by a source.
    /// Hessians include the implicit response of the apparent charges.
    /// Only one first-response solve per Cartesian coordinate is required.
    pub fn evaluate<S: SurfaceSource + ?Sized>(
        &self,
        source: &S,
        order: DerivativeOrder,
    ) -> SolvationResult<SolvationEvaluation> {
        let potential = source.potential(&self.cavity)?;
        let (solution, adjoint) = self.state(&potential)?;
        let mut out = SolvationEvaluation {
            energy: solution.energy,
            gradient: None,
            hessian: None,
        };
        if order == DerivativeOrder::Energy {
            return Ok(out);
        }
        let n = self.cavity.spheres().len();
        let m = potential.len();
        let zero = vec![[0.0; 3]; n];
        let mut a = zero.clone();
        let mut gradient = vec![[0.0; 3]; n];
        let mut responses = Vec::with_capacity(3 * n);
        let constant_q: Vec<Jet> = solution.charges.iter().copied().map(Jet::from).collect();
        for x in 0..3 * n {
            a[x / 3][x % 3] = 1.0;
            let derivatives = source.directional(&self.cavity, &a, &zero)?;
            derivatives.validate(m)?;
            let operators = OperatorJet::new(&self.cavity, self.model, self.factor, &a, &zero)?;
            let v = potential_jets(&potential, &derivatives);
            let residual = subtract(operators.apply_r(&v), operators.apply_k(&constant_q));
            let rhs = DVector::from_iterator(m, residual.iter().map(|v| v.a));
            gradient[x / 3][x % 3] =
                0.5 * (dot(&derivatives.a, &solution.charges) + adjoint.dot(&rhs));
            if order == DerivativeOrder::Hessian {
                responses.push(self.linear_solve(&rhs, false)?.as_slice().to_vec());
            }
            a[x / 3][x % 3] = 0.0;
        }
        if gradient.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM gradient exceeds finite precision".into(),
            ));
        }
        out.gradient = Some(gradient);
        if order != DerivativeOrder::Hessian {
            return Ok(out);
        }
        let mut hessian = DMatrix::zeros(3 * n, 3 * n);
        let mut b = zero;
        for x in 0..3 * n {
            a[x / 3][x % 3] = 1.0;
            for y in 0..=x {
                b[y / 3][y % 3] = 1.0;
                let derivatives = source.directional(&self.cavity, &a, &b)?;
                derivatives.validate(m)?;
                let operators = OperatorJet::new(&self.cavity, self.model, self.factor, &a, &b)?;
                let v = potential_jets(&potential, &derivatives);
                let q: Vec<Jet> = (0..m)
                    .map(|i| Jet {
                        v: solution.charges[i],
                        a: responses[x][i],
                        b: responses[y][i],
                        ab: 0.0,
                    })
                    .collect();
                let residual = subtract(operators.apply_r(&v), operators.apply_k(&q));
                let adjoint_term: f64 = residual
                    .iter()
                    .zip(adjoint.iter())
                    .map(|(r, l)| r.ab * l)
                    .sum();
                let value = 0.5
                    * (dot(&derivatives.ab, &solution.charges)
                        + dot(&derivatives.a, &responses[y])
                        + dot(&derivatives.b, &responses[x])
                        + adjoint_term);
                if !value.is_finite() {
                    return Err(SolvationError::ConvergenceFailed(
                        "PCM Hessian exceeds finite precision".into(),
                    ));
                }
                hessian[(x, y)] = value;
                hessian[(y, x)] = value;
                b[y / 3][y % 3] = 0.0;
            }
            a[x / 3][x % 3] = 0.0;
        }
        out.hessian = Some(hessian);
        Ok(out)
    }

    /// Analytic first and mixed second derivatives along arbitrary directions.
    /// Useful for Hessian-vector contractions without allocating a full Hessian.
    pub fn directional<S: SurfaceSource + ?Sized>(
        &self,
        source: &S,
        a: &[[f64; 3]],
        b: &[[f64; 3]],
    ) -> SolvationResult<(f64, f64, f64, f64)> {
        let potential = source.potential(&self.cavity)?;
        let (solution, adjoint) = self.state(&potential)?;
        let operators = OperatorJet::new(&self.cavity, self.model, self.factor, a, b)?;
        let derivatives = source.directional(&self.cavity, a, b)?;
        derivatives.validate(potential.len())?;
        let v = potential_jets(&potential, &derivatives);
        let q: Vec<Jet> = solution.charges.iter().copied().map(Jet::from).collect();
        let residual = subtract(operators.apply_r(&v), operators.apply_k(&q));
        let ra = DVector::from_iterator(q.len(), residual.iter().map(|v| v.a));
        let rb = DVector::from_iterator(q.len(), residual.iter().map(|v| v.b));
        let qa = self.linear_solve(&ra, false)?;
        let qb = self.linear_solve(&rb, false)?;
        let ea = 0.5 * (dot(&derivatives.a, &solution.charges) + adjoint.dot(&ra));
        let eb = 0.5 * (dot(&derivatives.b, &solution.charges) + adjoint.dot(&rb));
        let q: Vec<Jet> = (0..q.len())
            .map(|i| Jet {
                v: solution.charges[i],
                a: qa[i],
                b: qb[i],
                ab: 0.0,
            })
            .collect();
        let residual = subtract(operators.apply_r(&v), operators.apply_k(&q));
        let eab = 0.5
            * (dot(&derivatives.ab, &solution.charges)
                + dot(&derivatives.a, qb.as_slice())
                + dot(&derivatives.b, qa.as_slice())
                + residual
                    .iter()
                    .zip(adjoint.iter())
                    .map(|(r, l)| r.ab * l)
                    .sum::<f64>());
        if [ea, eb, eab].iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM directional derivatives exceed finite precision".into(),
            ));
        }
        Ok((solution.energy, ea, eb, eab))
    }

    /// Hessian-vector action `d(grad E)/d(direction)` (`[n_atoms][3]`) for an arbitrary
    /// `SurfaceSource`, reusing a constant 4 factored solves across all `3 * n_atoms` coordinates.
    pub fn directional_action<S: SurfaceSource + ?Sized>(
        &self,
        source: &S,
        direction: &[[f64; 3]],
    ) -> SolvationResult<Vec<[f64; 3]>> {
        let n = self.cavity.spheres().len();
        if direction.len() != n || direction.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "PCM directional action requires one finite displacement per sphere".into(),
            ));
        }
        let potential = source.potential(&self.cavity)?;
        let m = potential.len();
        let (solution, adjoint) = self.state(&potential)?;
        let zero = vec![[0.0; 3]; n];
        let deriv_a = source.directional(&self.cavity, direction, &zero)?;
        deriv_a.validate(m)?;
        let op_a = OperatorJet::new(&self.cavity, self.model, self.factor, direction, &zero)?;
        let v_a = potential_jets(&potential, &deriv_a);
        let q0_jets: Vec<Jet> = solution.charges.iter().copied().map(Jet::from).collect();
        let res_a = subtract(op_a.apply_r(&v_a), op_a.apply_k(&q0_jets));
        let ra = DVector::from_iterator(m, res_a.iter().map(|v| v.a));
        let qa = self.linear_solve(&ra, false)?;

        let lambda_jets: Vec<Jet> = adjoint.iter().copied().map(Jet::from).collect();
        let ka_t_lambda = op_a.apply_k_transpose(&lambda_jets);
        let rhs_eta = DVector::from_fn(m, |i, _| deriv_a.a[i] - ka_t_lambda[i].a);
        let eta_a = self.linear_solve(&rhs_eta, true)?;

        let mut out = vec![[0.0; 3]; n];
        let mut unit = vec![[0.0; 3]; n];
        for x in 0..3 * n {
            unit[x / 3][x % 3] = 1.0;
            let derivs = source.directional(&self.cavity, direction, &unit)?;
            derivs.validate(m)?;
            let ops = OperatorJet::new(&self.cavity, self.model, self.factor, direction, &unit)?;
            let v = potential_jets(&potential, &derivs);
            let q: Vec<Jet> = (0..m)
                .map(|i| Jet {
                    v: solution.charges[i],
                    a: qa[i],
                    b: 0.0,
                    ab: 0.0,
                })
                .collect();
            let res = subtract(ops.apply_r(&v), ops.apply_k(&q));
            let eab = 0.5
                * (dot(&derivs.ab, &solution.charges)
                    + dot(&derivs.b, qa.as_slice())
                    + res
                        .iter()
                        .zip(eta_a.iter())
                        .map(|(r, e)| r.b * e)
                        .sum::<f64>()
                    + res
                        .iter()
                        .zip(adjoint.iter())
                        .map(|(r, l)| r.ab * l)
                        .sum::<f64>());
            if !eab.is_finite() {
                return Err(SolvationError::ConvergenceFailed(
                    "PCM directional Hessian action exceeds finite precision".into(),
                ));
            }
            out[x / 3][x % 3] = eab;
            unit[x / 3][x % 3] = 0.0;
        }
        Ok(out)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn potential_jets(values: &[f64], derivatives: &PotentialDerivatives) -> Vec<Jet> {
    (0..values.len())
        .map(|i| Jet {
            v: values[i],
            a: derivatives.a[i],
            b: derivatives.b[i],
            ab: derivatives.ab[i],
        })
        .collect()
}

fn subtract(a: Vec<Jet>, b: Vec<Jet>) -> Vec<Jet> {
    a.into_iter().zip(b).map(|(a, b)| a - b).collect()
}

/// Stream primitive derivatives directly into matrix-vector products.
/// This keeps derivative scratch linear in the number of surface points.
struct OperatorJet<'a> {
    model: PcmModel,
    factor: f64,
    w: Vec<Jet>,
    points: &'a [super::SurfacePoint],
    surface: Vec<super::cavity::SurfaceJet>,
}

impl<'a> OperatorJet<'a> {
    fn new(
        cavity: &'a SmoothCavity,
        model: PcmModel,
        factor: f64,
        a: &[[f64; 3]],
        b: &[[f64; 3]],
    ) -> SolvationResult<Self> {
        let surface = cavity.directional(a, b)?;
        let w = surface.iter().map(|p| p.exposure).collect();
        Ok(Self {
            model,
            factor,
            w,
            points: cavity.points(),
            surface,
        })
    }

    // kind: 0 = T, 1 = U, 2 = Z.
    #[inline]
    fn entry(&self, kind: u8, i: usize, j: usize) -> Jet {
        let pi = &self.points[i];
        let pj = &self.points[j];
        let self_term = pi.exponent * (2.0 / PI).sqrt();
        if i == j {
            return if kind == 0 {
                Jet::from(self_term)
            } else {
                self.w[i] * (-self_term * pi.area / (2.0 * pi.radius))
            };
        }
        let si = &self.surface[i];
        let sj = &self.surface[j];
        let d = [
            si.center[0] - sj.center[0],
            si.center[1] - sj.center[1],
            si.center[2] - sj.center[2],
        ];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let alpha = pi.exponent * (pj.exponent / pi.exponent.hypot(pj.exponent));
        if kind == 0 {
            return self.w[i] * gaussian_coulomb(r2, alpha);
        }
        let radial = gaussian_normal(r2, alpha);
        if kind == 1 {
            self.w[i]
                * radial
                * (d[0] * pj.normal[0] + d[1] * pj.normal[1] + d[2] * pj.normal[2])
                * pj.area
        } else {
            -self.w[i]
                * radial
                * (d[0] * pi.normal[0] + d[1] * pi.normal[1] + d[2] * pi.normal[2])
                * pi.area
        }
    }

    fn primitive(&self, kind: u8, x: &[Jet]) -> Vec<Jet> {
        let n = self.points.len();
        let mut out = vec![Jet::from(0.0); n];
        for (i, value) in out.iter_mut().enumerate() {
            // All derivatives of an exactly buried exposure vanish through
            // second order. Its T row retains only the self term.
            if self.w[i].v == 0.0 && self.w[i].a == 0.0 && self.w[i].b == 0.0 && self.w[i].ab == 0.0
            {
                if kind == 0 {
                    *value = self.entry(0, i, i) * x[i];
                }
                continue;
            }
            for (j, xj) in x.iter().enumerate() {
                if xj.v == 0.0 && xj.a == 0.0 && xj.b == 0.0 && xj.ab == 0.0 {
                    continue;
                }
                *value += self.entry(kind, i, j) * *xj;
            }
        }
        out
    }

    fn primitive_transpose(&self, kind: u8, x: &[Jet]) -> Vec<Jet> {
        let n = self.points.len();
        let mut out = vec![Jet::from(0.0); n];
        for (i, xi) in x.iter().enumerate() {
            if xi.v == 0.0 && xi.a == 0.0 && xi.b == 0.0 && xi.ab == 0.0 {
                continue;
            }
            if self.w[i].v == 0.0 && self.w[i].a == 0.0 && self.w[i].b == 0.0 && self.w[i].ab == 0.0
            {
                if kind == 0 {
                    out[i] += self.entry(0, i, i) * *xi;
                }
                continue;
            }
            for (j, out_j) in out.iter_mut().enumerate() {
                *out_j += self.entry(kind, i, j) * *xi;
            }
        }
        out
    }

    fn apply_k(&self, q: &[Jet]) -> Vec<Jet> {
        let t = self.primitive(0, q);
        if !self.model.needs_double_layer() {
            return t;
        }
        let mut correction = self.primitive(1, &t);
        let scale = if self.model == PcmModel::SsVpe {
            let second = self.primitive(0, &self.primitive(2, q));
            for (c, s) in correction.iter_mut().zip(second) {
                *c += s;
            }
            self.factor / (4.0 * PI)
        } else {
            self.factor / (2.0 * PI)
        };
        t.into_iter()
            .zip(correction)
            .map(|(v, c)| v - c * scale)
            .collect()
    }

    fn apply_k_transpose(&self, lambda: &[Jet]) -> Vec<Jet> {
        let tt_lambda = self.primitive_transpose(0, lambda);
        if !self.model.needs_double_layer() {
            return tt_lambda;
        }
        let ut_lambda = self.primitive_transpose(1, lambda);
        let mut correction = self.primitive_transpose(0, &ut_lambda);
        let scale = if self.model == PcmModel::SsVpe {
            let second = self.primitive_transpose(2, &tt_lambda);
            for (c, s) in correction.iter_mut().zip(second) {
                *c += s;
            }
            self.factor / (4.0 * PI)
        } else {
            self.factor / (2.0 * PI)
        };
        tt_lambda
            .into_iter()
            .zip(correction)
            .map(|(v, c)| v - c * scale)
            .collect()
    }

    fn apply_r(&self, v: &[Jet]) -> Vec<Jet> {
        let wv: Vec<Jet> = self.w.iter().zip(v).map(|(w, v)| *w * *v).collect();
        if !self.model.needs_double_layer() {
            return wv.into_iter().map(|v| v * -self.factor).collect();
        }
        let uwv = self.primitive(1, &wv);
        wv.into_iter()
            .zip(uwv)
            .map(|(v, c)| (v - c * (0.5 / PI)) * -self.factor)
            .collect()
    }

    fn apply_r_transpose(&self, lambda: &[Jet]) -> Vec<Jet> {
        if !self.model.needs_double_layer() {
            return self
                .w
                .iter()
                .zip(lambda)
                .map(|(w, l)| *w * *l * -self.factor)
                .collect();
        }
        let ut_lambda = self.primitive_transpose(1, lambda);
        self.w
            .iter()
            .zip(lambda.iter().zip(ut_lambda))
            .map(|(w, (&l, ut))| *w * (l - ut * (0.5 / PI)) * -self.factor)
            .collect()
    }
}
