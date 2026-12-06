//! Reverse contractions of the PCM variational energy.
//! `dE = reaction^T dv + lambda^T (dR v - dK q)/2`.
//! Primitive sensitivities are sums of outer products, so the complete force
//! uses `O(M^2 + MN)` work and `O(M + N)` scratch.
use super::super::dual::Jet;
use super::super::electrostatics::{gaussian_coulomb, gaussian_normal};
use super::super::{
    DerivativeOrder, FixedCharges, PcmSolution, SolvationError, SolvationEvaluation,
    SolvationResult, SurfaceSource,
};
use super::{PcmModel, PreparedPcm};
use nalgebra::DMatrix;
use std::f64::consts::PI;

#[path = "pcm_double_curvature.rs"]
mod double_curvature;

struct SurfaceState {
    potential: Vec<f64>,
    q: Vec<f64>,
    lambda: Vec<f64>,
    reaction: Vec<f64>,
    t_left: Vec<f64>,
    u_right: Vec<f64>,
    z_left: Vec<f64>,
    zq: Vec<f64>,
    ut_lambda: Vec<f64>,
    energy: f64,
}

struct CoulombDerivatives {
    delta: [f64; 3],
    radial: Jet,
}

impl CoulombDerivatives {
    fn new(left: [f64; 3], right: [f64; 3], exponent: f64) -> Self {
        let delta: [f64; 3] = std::array::from_fn(|k| left[k] - right[k]);
        let r2 = Jet {
            v: delta.iter().map(|x| x * x).sum(),
            a: 1.,
            b: 1.,
            ab: 0.,
        };
        Self {
            delta,
            radial: gaussian_coulomb(r2, exponent),
        }
    }

    fn add_gradient(
        &self,
        dest: &mut DMatrix<f64>,
        row: usize,
        left: usize,
        right: usize,
        weight: f64,
    ) {
        for k in 0..3 {
            let value = 2. * weight * self.radial.a * self.delta[k];
            dest[(row, 3 * left + k)] += value;
            dest[(row, 3 * right + k)] -= value;
        }
    }

    fn add_hessian(&self, dest: &mut DMatrix<f64>, left: usize, right: usize, weight: f64) {
        for a in 0..3 {
            for b in 0..3 {
                let value = weight
                    * (4. * self.radial.ab * self.delta[a] * self.delta[b]
                        + if a == b { 2. * self.radial.a } else { 0. });
                dest[(3 * left + a, 3 * left + b)] += value;
                dest[(3 * right + a, 3 * right + b)] += value;
                dest[(3 * left + a, 3 * right + b)] -= value;
                dest[(3 * right + a, 3 * left + b)] -= value;
            }
        }
    }
}

impl SurfaceState {
    fn from_potential(pcm: &PreparedPcm, potential: Vec<f64>) -> SolvationResult<Self> {
        let (solution, adjoint) = pcm.state(&potential)?;
        let m = potential.len();
        let lambda = adjoint.as_slice().to_vec();
        let mut ut_lambda = vec![0.0; m];
        let mut tq = vec![0.0; m];
        let mut zq = vec![0.0; m];
        let mut tt_lambda = vec![0.0; m];
        if pcm.model.needs_double_layer() {
            let apply = |kind, input: &[f64], transpose| {
                let compact = DMatrix::from_fn(pcm.active.len(), 1, |i, _| input[pcm.active[i]]);
                let result = pcm.solver.apply_layer(kind, &compact, transpose);
                let mut output = vec![0.; m];
                for (i, &full) in pcm.active.iter().enumerate() {
                    output[full] = result[i];
                }
                output
            };
            ut_lambda = apply(1, &lambda, true);
            tq = apply(0, &solution.charges, false);
            if pcm.model == PcmModel::SsVpe {
                zq = apply(2, &solution.charges, false);
                tt_lambda = apply(0, &lambda, true);
            }
        }
        let c = if pcm.model.needs_double_layer() {
            pcm.factor / (2.0 * PI)
        } else {
            0.0
        };
        let k = if pcm.model == PcmModel::SsVpe {
            0.5 * c
        } else {
            c
        };
        let points = pcm.cavity.points();
        let t_left = (0..m)
            .map(|i| 0.5 * (-lambda[i] + k * ut_lambda[i]))
            .collect();
        let u_right = (0..m)
            .map(|i| 0.5 * (c * points[i].exposure * potential[i] + k * tq[i]))
            .collect();
        let z_left = tt_lambda.into_iter().map(|v| 0.5 * k * v).collect();
        Ok(Self {
            potential,
            q: solution.charges,
            lambda,
            reaction: solution.reaction_charges,
            t_left,
            u_right,
            z_left,
            zq,
            ut_lambda,
            energy: solution.energy,
        })
    }

    fn from_charges(pcm: &PreparedPcm, charges: &[f64]) -> SolvationResult<Self> {
        if charges.len() != pcm.cavity.spheres().len() {
            return Err(SolvationError::InvalidInput(
                "PCM needs one charge per cavity sphere".into(),
            ));
        }
        let source = FixedCharges::new(charges.to_vec())?;
        let potential = source.potential(&pcm.cavity)?;
        Self::from_potential(pcm, potential)
    }
}

impl PreparedPcm {
    /// Explicit surface-operator Cartesian gradient `0.5 * lambda^T (dR v - dK q)` for an
    /// arbitrary solute surface potential `potential` (at fixed `potential`), returning the
    /// converged `PcmSolution` alongside the atom-major gradient.
    pub fn surface_operator_gradient(
        &self,
        potential: &[f64],
    ) -> SolvationResult<(PcmSolution, Vec<[f64; 3]>)> {
        self.validate_potential(potential)?;
        let state = SurfaceState::from_potential(self, potential.to_vec())?;
        let gradient = self.surface_gradient_pair(&state, &state, None)?;
        let solution = PcmSolution {
            energy: state.energy,
            charges: state.q,
            reaction_charges: state.reaction,
        };
        Ok((solution, gradient))
    }

    /// Accumulate `sum_i reaction_charges[i] * d(v_charges[i])/dR` for point charges located
    /// at the cavity sphere centers (e.g. effective solute nuclear charges `Z_A^eff`).
    pub fn add_point_gradient(
        &self,
        reaction_charges: &[f64],
        atom_charges: &[f64],
        gradient: &mut [[f64; 3]],
    ) -> SolvationResult<()> {
        let points = self.cavity.points();
        let spheres = self.cavity.spheres();
        if reaction_charges.len() != points.len() || reaction_charges.iter().any(|v| !v.is_finite())
        {
            return Err(SolvationError::InvalidInput(
                "PCM reaction charges must be finite and match the cavity point count".into(),
            ));
        }
        if atom_charges.len() != spheres.len()
            || gradient.len() != spheres.len()
            || atom_charges.iter().any(|q| !q.is_finite())
        {
            return Err(SolvationError::InvalidInput(
                "PCM point-charge gradient needs one finite charge and gradient slot per sphere"
                    .into(),
            ));
        }
        for &i in &self.active {
            let qi = reaction_charges[i];
            if qi == 0.0 {
                continue;
            }
            let pi = &points[i];
            for (atom, sphere) in spheres.iter().enumerate() {
                if atom == pi.owner {
                    continue;
                }
                let qa = atom_charges[atom];
                if qa == 0.0 {
                    continue;
                }
                let d: [f64; 3] = std::array::from_fn(|axis| pi.center[axis] - sphere.center[axis]);
                let r2: f64 = d.iter().map(|x| x * x).sum();
                let coefficient = qi * qa;
                let radial = gaussian_normal(Jet::from(r2), pi.exponent).v;
                for axis in 0..3 {
                    let value = -coefficient * radial * d[axis];
                    gradient[pi.owner][axis] += value;
                    gradient[atom][axis] -= value;
                }
            }
        }
        if gradient.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM point-charge gradient exceeds finite precision".into(),
            ));
        }
        Ok(())
    }

    /// Energy and explicit fixed-charge derivatives, with a single reverse
    /// force pass.
    pub fn evaluate_fixed_charges(
        &self,
        charges: &[f64],
        order: DerivativeOrder,
    ) -> SolvationResult<SolvationEvaluation> {
        if order == DerivativeOrder::Energy {
            let source = FixedCharges::new(charges.to_vec())?;
            let energy = self.solve(&source.potential(&self.cavity)?)?.energy;
            return Ok(SolvationEvaluation {
                energy,
                gradient: None,
                hessian: None,
            });
        }
        let state = SurfaceState::from_charges(self, charges)?;
        if order == DerivativeOrder::Hessian {
            return self.curvature::<true, false>(&state, charges).map(|v| v.0);
        }
        Ok(SolvationEvaluation {
            energy: state.energy,
            gradient: Some(self.surface_gradient_pair(&state, &state, Some((charges, charges)))?),
            hessian: None,
        })
    }

    fn curvature<const GEOMETRY: bool, const MIXED: bool>(
        &self,
        state: &SurfaceState,
        charges: &[f64],
    ) -> SolvationResult<(SolvationEvaluation, DMatrix<f64>)> {
        if self.model.needs_double_layer() {
            return self.double_layer_curvature::<GEOMETRY, MIXED>(state, charges);
        }
        let points = self.cavity.points();
        let spheres = self.cavity.spheres();
        let (n, m) = (spheres.len(), self.active.len());
        let d = 3 * n;
        let mut h = DMatrix::zeros(d, if GEOMETRY { d } else { 0 });
        let mut gradient = vec![[0.; 3]; if GEOMETRY { n } else { 0 }];
        let mut mixed = DMatrix::zeros(d, if MIXED { n } else { 0 });
        if self.factor != 0. {
            // B_R = v_R - C_R Wλ - C W_R λ. The atomic block B_Q is
            // the undifferentiated source map. Both use the same Coulomb Gram.
            let mut sources = DMatrix::zeros(m, d + mixed.ncols());
            let mut cl = DMatrix::<f64>::zeros(m, d);
            let exposure = self.cavity.exposure_derivatives(&self.active);
            let mut lrows = Vec::with_capacity(m);
            for (i, &full) in self.active.iter().enumerate() {
                let p = &points[full];
                let lambda = state.lambda[full];
                let row = &exposure[i];
                let weight = -0.5 * self.factor * p.exponent * (2. / PI).sqrt() * lambda * lambda;
                if GEOMETRY {
                    row.add_hessian(weight, &mut h);
                    for &(x, dw) in &row.gradient {
                        gradient[x / 3][x % 3] += weight * dw;
                    }
                }
                lrows.push(
                    row.gradient
                        .iter()
                        .map(|&(x, dw)| (x, lambda * dw))
                        .collect::<Vec<_>>(),
                );
                for (j, sphere) in spheres.iter().enumerate() {
                    let pair = CoulombDerivatives::new(p.center, sphere.center, p.exponent);
                    if MIXED {
                        sources[(i, d + j)] = pair.radial.v;
                        for &(x, l) in &lrows[i] {
                            mixed[(x, j)] -= self.factor * l * pair.radial.v;
                        }
                    }
                    if p.owner == j {
                        continue;
                    }
                    pair.add_gradient(&mut sources, i, p.owner, j, charges[j]);
                    let coefficient = state.q[full] * charges[j];
                    if GEOMETRY {
                        pair.add_hessian(&mut h, p.owner, j, coefficient);
                    }
                    for a in 0..3 {
                        let dg = 2. * pair.radial.a * pair.delta[a];
                        if GEOMETRY {
                            gradient[p.owner][a] += coefficient * dg;
                            gradient[j][a] -= coefficient * dg;
                        }
                        if MIXED {
                            mixed[(3 * p.owner + a, j)] += state.q[full] * dg;
                            mixed[(3 * j + a, j)] -= state.q[full] * dg;
                        }
                    }
                }
                for (j, &other) in self.active[..i].iter().enumerate() {
                    let pj = &points[other];
                    if p.owner == pj.owner && lrows[i].is_empty() && lrows[j].is_empty() {
                        continue;
                    }
                    let alpha = p.exponent * (pj.exponent / p.exponent.hypot(pj.exponent));
                    let pair = CoulombDerivatives::new(p.center, pj.center, alpha);
                    for &(x, l) in &lrows[j] {
                        cl[(i, x)] += pair.radial.v * l;
                    }
                    for &(x, l) in &lrows[i] {
                        cl[(j, x)] += pair.radial.v * l;
                    }
                    if p.owner == pj.owner {
                        continue;
                    }
                    let ai = p.exposure * lambda;
                    let aj = pj.exposure * state.lambda[other];
                    pair.add_gradient(&mut sources, i, p.owner, pj.owner, -aj);
                    pair.add_gradient(&mut sources, j, p.owner, pj.owner, -ai);
                    if GEOMETRY {
                        let coefficient = self.factor * ai * aj;
                        pair.add_hessian(&mut h, p.owner, pj.owner, coefficient);
                        for a in 0..3 {
                            let g = coefficient * 2. * pair.radial.a * pair.delta[a];
                            gradient[p.owner][a] += g;
                            gradient[pj.owner][a] -= g;
                        }
                    }
                }
            }
            // The direct geometry term is -f (Uᵀ L + Lᵀ B_R), where U=B_R+CL.
            for x in 0..d {
                for i in 0..m {
                    let u = sources[(i, x)];
                    let b = u - cl[(i, x)];
                    if GEOMETRY {
                        for &(y, l) in &lrows[i] {
                            h[(x, y)] -= self.factor * u * l;
                            h[(y, x)] -= self.factor * b * l;
                        }
                    }
                    sources[(i, x)] = b;
                }
            }
            drop(cl);
            if GEOMETRY {
                let gram = self
                    .solver
                    .symmetric_source_response(sources, self.factor, d)?;
                h += gram.view((0, 0), (d, d));
                if MIXED {
                    mixed += gram.view((0, d), (d, n));
                }
            } else {
                let atomic = self
                    .solver
                    .potential_response(&sources.columns(d, n).into_owned())?;
                mixed.gemm_tr(1., &sources.columns(0, d), &atomic, 1.);
            }
        }
        if h.iter()
            .chain(mixed.iter())
            .chain(gradient.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(SolvationError::ConvergenceFailed(
                "PCM curvature exceeds finite precision".into(),
            ));
        }
        Ok((
            SolvationEvaluation {
                energy: state.energy,
                gradient: GEOMETRY.then_some(gradient),
                hessian: GEOMETRY.then_some(h),
            },
            mixed,
        ))
    }

    /// Bilinear mixed surface-operator Cartesian gradient `d/dR (potential_a^T Q(R) potential_b)`
    /// at fixed `potential_a` and `potential_b`, returning both converged `PcmSolution`s alongside
    /// the atom-major gradient (`O(M^2)` work, 4 linear solves total).
    pub fn mixed_surface_operator_gradient(
        &self,
        potential_a: &[f64],
        potential_b: &[f64],
    ) -> SolvationResult<(PcmSolution, PcmSolution, Vec<[f64; 3]>)> {
        self.validate_potential(potential_a)?;
        self.validate_potential(potential_b)?;
        let state_a = SurfaceState::from_potential(self, potential_a.to_vec())?;
        let state_b = SurfaceState::from_potential(self, potential_b.to_vec())?;
        let mut gradient = self.surface_gradient_pair(&state_a, &state_b, None)?;
        for atom_g in &mut gradient {
            for v in atom_g {
                *v *= 2.0;
            }
        }
        let sol_a = PcmSolution {
            energy: state_a.energy,
            charges: state_a.q,
            reaction_charges: state_a.reaction,
        };
        let sol_b = PcmSolution {
            energy: state_b.energy,
            charges: state_b.q,
            reaction_charges: state_b.reaction,
        };
        Ok((sol_a, sol_b, gradient))
    }

    /// Exact mixed geometry/charge response. Pair contractions differentiate
    /// the quadratic charge functional analytically, without displaced charges.
    pub fn fixed_charge_mixed_geometry(&self, charges: &[f64]) -> SolvationResult<DMatrix<f64>> {
        let state = SurfaceState::from_charges(self, charges)?;
        self.curvature::<false, true>(&state, charges).map(|v| v.1)
    }

    /// Return explicit and mixed geometry derivatives of the same stationary state.
    pub fn fixed_charge_curvature(
        &self,
        charges: &[f64],
    ) -> SolvationResult<(SolvationEvaluation, DMatrix<f64>)> {
        let state = SurfaceState::from_charges(self, charges)?;
        self.curvature::<true, true>(&state, charges)
    }

    fn surface_gradient_pair(
        &self,
        a: &SurfaceState,
        b: &SurfaceState,
        charges: Option<(&[f64], &[f64])>,
    ) -> SolvationResult<Vec<[f64; 3]>> {
        let points = self.cavity.points();
        let spheres = self.cavity.spheres();
        let mut gradient = vec![[0.0; 3]; spheres.len()];
        let mut exposure = vec![0.0; points.len()];
        let c = if self.model.needs_double_layer() {
            self.factor / (2.0 * PI)
        } else {
            0.0
        };
        let k = if self.model == PcmModel::SsVpe {
            0.5 * c
        } else {
            c
        };
        let pair = |x: f64, y: f64, u: f64, v: f64| 0.5 * (x * v + u * y);
        let t = |i: usize, j: usize| {
            let mut value = pair(a.t_left[i], a.q[j], b.t_left[i], b.q[j]);
            if self.model == PcmModel::SsVpe {
                value += 0.5 * k * pair(a.lambda[i], a.zq[j], b.lambda[i], b.zq[j]);
            }
            value
        };
        let u = |i: usize, j: usize| pair(a.lambda[i], a.u_right[j], b.lambda[i], b.u_right[j]);
        let z = |i: usize, j: usize| pair(a.z_left[i], a.q[j], b.z_left[i], b.q[j]);
        for (ii, &i) in self.active.iter().enumerate() {
            let pi = &points[i];
            exposure[i] =
                -0.5 * self.factor * pair(a.lambda[i], a.potential[i], b.lambda[i], b.potential[i])
                    + 0.5
                        * c
                        * pair(
                            a.ut_lambda[i],
                            a.potential[i],
                            b.ut_lambda[i],
                            b.potential[i],
                        );
            let diagonal = -pi.exponent * (2.0 / PI).sqrt() * pi.area / (2.0 * pi.radius);
            exposure[i] += (u(i, i) + z(i, i)) * diagonal;
            for &j in &self.active[..ii] {
                let pj = &points[j];
                let d: [f64; 3] = std::array::from_fn(|axis| pi.center[axis] - pj.center[axis]);
                let r2: f64 = d.iter().map(|x| x * x).sum();
                let alpha = pi.exponent * (pj.exponent / pi.exponent.hypot(pj.exponent));
                let radial_argument = Jet {
                    v: r2,
                    a: 1.0,
                    b: 0.0,
                    ab: 0.0,
                };
                let s = gaussian_coulomb(radial_argument, alpha).v;
                let h = gaussian_normal(radial_argument, alpha);
                let nj: f64 = d.iter().zip(pj.normal).map(|(x, n)| x * n).sum();
                let ni: f64 = d.iter().zip(pi.normal).map(|(x, n)| x * n).sum();
                let dij = h.v * nj;
                let dji = -h.v * ni;
                let tij = t(i, j);
                let tji = t(j, i);
                let uij = u(i, j);
                let uji = u(j, i);
                let zij = z(i, j);
                let zji = z(j, i);
                exposure[i] += tij * s + uij * dij * pj.area + zij * dji * pi.area;
                exposure[j] += tji * s + uji * dji * pi.area + zji * dij * pj.area;
                let cs = tij * pi.exposure + tji * pj.exposure;
                let cdij = (uij * pi.exposure + zji * pj.exposure) * pj.area;
                let cdji = (uji * pj.exposure + zij * pi.exposure) * pi.area;
                for axis in 0..3 {
                    let value = -cs * h.v * d[axis]
                        + cdij * (h.v * pj.normal[axis] + 2.0 * h.a * d[axis] * nj)
                        - cdji * (h.v * pi.normal[axis] + 2.0 * h.a * d[axis] * ni);
                    gradient[pi.owner][axis] += value;
                    gradient[pj.owner][axis] -= value;
                }
            }
            if let Some((charges_a, charges_b)) = charges {
                for (atom, sphere) in spheres.iter().enumerate() {
                    if atom == pi.owner {
                        continue;
                    }
                    let d: [f64; 3] =
                        std::array::from_fn(|axis| pi.center[axis] - sphere.center[axis]);
                    let r2: f64 = d.iter().map(|x| x * x).sum();
                    let coefficient = pair(
                        a.reaction[i],
                        charges_a[atom],
                        b.reaction[i],
                        charges_b[atom],
                    );
                    let radial = gaussian_normal(Jet::from(r2), pi.exponent).v;
                    for axis in 0..3 {
                        let value = -coefficient * radial * d[axis];
                        gradient[pi.owner][axis] += value;
                        gradient[atom][axis] -= value;
                    }
                }
            }
        }
        self.cavity
            .accumulate_exposure_gradient(&exposure, &mut gradient);
        if gradient.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM reverse gradient exceeds finite precision".into(),
            ));
        }
        Ok(gradient)
    }
}
