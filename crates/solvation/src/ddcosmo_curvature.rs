//! Point-charge curvature of the discrete ddCOSMO equations.
//! For Lσ = b and Lᵀλ = Ψ, E = k Ψᵀσ. At fixed charges, Ψ is constant.
use super::{DdPointSolution, PreparedDdCosmo};
use crate::dual::Jet;
use crate::{DerivativeOrder, SolvationError, SolvationEvaluation, SolvationResult};
use nalgebra::{DMatrix, DVector};

#[derive(Default)]
struct PairDerivative {
    value: f64,
    first: [f64; 3],
    second: [[f64; 3]; 3],
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn charged_two_sphere_quadrupole_curvature() {
        let grid = [
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [-1., 0., 0.],
            [0., -1., 0.],
            [0., 0., -1.],
        ];
        let dd = PreparedDdCosmo::from_grid(
            &[[0.; 3], [3.4, 0.3, 0.1]],
            &[2.; 2],
            &grid,
            &[4. * PI / 6.; 6],
            2,
            0.4,
            0.48,
            1e-13,
            200,
            12,
        )
        .unwrap();
        let result = dd
            .evaluate_fixed_charges(&[0.3, -0.8], DerivativeOrder::Hessian)
            .unwrap();
        // Independent dense 18-by-18 solve with Cartesian harmonics through l=2.
        // The gradient and Hessian references are Taylor coefficients of its energy.
        let direction = [0.6, -0.8, 0.2];
        let gradient = result.gradient.unwrap();
        let first: f64 = (0..3).map(|k| gradient[1][k] * direction[k]).sum();
        let h = result.hessian.unwrap();
        let second: f64 = (0..3)
            .map(|a| {
                (0..3)
                    .map(|b| direction[a] * direction[b] * h[(3 + a, 3 + b)])
                    .sum::<f64>()
            })
            .sum();
        assert!((result.energy + 0.108495831800425).abs() < 2e-13);
        assert!((first + 0.015325406754440).abs() < 2e-12);
        assert!((second - 0.016736882004522).abs() < 2e-12, "{second}");
        for x in 0..6 {
            for a in 0..3 {
                assert!((h[(x, a)] + h[(x, 3 + a)]).abs() < 5e-14);
                assert!((h[(x, a)] - h[(a, x)]).abs() < 5e-14);
            }
        }
    }
}

impl PairDerivative {
    fn set(&mut self, a: usize, b: usize, jet: Jet) {
        self.value = jet.v;
        self.first[a] = jet.a;
        self.second[a][b] = jet.ab;
        self.second[b][a] = jet.ab;
    }

    fn add_gradient(&self, out: &mut DVector<f64>, host: usize, neighbor: usize) {
        for k in 0..3 {
            out[3 * host + k] += self.first[k];
            out[3 * neighbor + k] -= self.first[k];
        }
    }

    fn add_hessian(&self, out: &mut DMatrix<f64>, host: usize, neighbor: usize, factor: f64) {
        for a in 0..3 {
            for b in 0..3 {
                let v = factor * self.second[a][b];
                out[(3 * host + a, 3 * host + b)] += v;
                out[(3 * neighbor + a, 3 * neighbor + b)] += v;
                out[(3 * host + a, 3 * neighbor + b)] -= v;
                out[(3 * neighbor + a, 3 * host + b)] -= v;
            }
        }
    }
}

struct Overlap {
    atom: usize,
    switch: PairDerivative,
    potential: PairDerivative,
    basis: Vec<f64>,
    basis_gradient: Vec<[f64; 3]>,
}

impl PreparedDdCosmo {
    /// Evaluate the discrete fixed-charge energy and its requested Cartesian derivatives.
    pub fn evaluate_fixed_charges(
        &self,
        charges: &[f64],
        order: DerivativeOrder,
    ) -> SolvationResult<SolvationEvaluation> {
        let mut ws = self.workspace();
        let solution = self.solve_point_charges(charges, None, None, &mut ws)?;
        let gradient = (order != DerivativeOrder::Energy)
            .then(|| {
                self.point_charge_gradient(
                    charges,
                    &solution.phi,
                    &solution.sigma,
                    &solution.adjoint,
                    &mut ws,
                )
            })
            .transpose()?;
        let hessian = (order == DerivativeOrder::Hessian)
            .then(|| self.point_charge_hessian(charges, &solution))
            .transpose()?;
        Ok(SolvationEvaluation {
            energy: solution.energy,
            gradient,
            hessian,
        })
    }

    // Regular solid harmonics avoid coordinate singularities at the poles.
    // The real and imaginary sectors use the same associated Legendre recurrence.
    fn solid_multipoles(&self, r: [Jet; 3], r2: Jet, out: &mut [Jet]) {
        let mut diagonal = [Jet::from(1.), Jet::from(0.)];
        for m in 0..=self.lmax {
            for (sector, &start) in diagonal.iter().enumerate().take(if m == 0 { 1 } else { 2 }) {
                let mut current = start;
                let mut previous = Jet::from(0.);
                for l in m..=self.lmax {
                    let center = l * l + l;
                    let index = if sector == 0 { center + m } else { center - m };
                    out[index] = current * (self.facs[index] / self.facl[l]);
                    let next = ((2 * l + 1) as f64 * r[2] * current
                        - (l + m) as f64 * r2 * previous)
                        / ((l + 1 - m) as f64);
                    previous = current;
                    current = next;
                }
            }
            let factor = -((2 * m + 1) as f64);
            diagonal = [
                factor * (r[0] * diagonal[0] - r[1] * diagonal[1]),
                factor * (r[1] * diagonal[0] + r[0] * diagonal[1]),
            ];
        }
    }

    fn overlap_derivatives(
        &self,
        atom: usize,
        delta: [f64; 3],
        sigma: &[f64],
        basis: &mut [Jet],
    ) -> SolvationResult<Option<Overlap>> {
        let radius = self.radii[atom];
        let distance2 = delta.iter().map(|v| v * v).sum::<f64>();
        if distance2 >= radius * radius {
            return Ok(None);
        }
        if distance2 <= 1e-28 {
            return Err(SolvationError::InvalidInput("ddCOSMO curvature is undefined at a cavity node coincident with a neighboring center".into()));
        }
        let mut pair = Overlap {
            atom,
            switch: Default::default(),
            potential: Default::default(),
            basis: vec![0.; self.nylm],
            basis_gradient: vec![[0.; 3]; self.nylm],
        };
        for a in 0..3 {
            for b in 0..=a {
                let r: [Jet; 3] = std::array::from_fn(|k| {
                    Jet {
                        v: delta[k],
                        a: f64::from(k == a),
                        b: f64::from(k == b),
                        ab: 0.,
                    } / radius
                });
                let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                let t = r2.sqrt();
                let switch = if t.v <= 1.0 - self.eta {
                    Jet::from(1.)
                } else {
                    let u = (1.0 - t) / self.eta;
                    u * u * u * (10. + u * (6. * u - 15.))
                };
                self.solid_multipoles(r, r2, basis);
                let mut potential = Jet::from(0.);
                for (k, (&harmonic, &amplitude)) in basis.iter().zip(sigma).enumerate() {
                    let coeff = harmonic * switch;
                    potential += coeff * amplitude;
                    if a == b {
                        pair.basis[k] = coeff.v;
                        pair.basis_gradient[k][a] = coeff.a;
                    }
                }
                pair.switch.set(a, b, switch);
                pair.potential.set(a, b, potential);
            }
        }
        Ok(Some(pair))
    }

    /// Cartesian Hessian in Ha/bohr² for a converged solution at the supplied point charges.
    fn point_charge_hessian(
        &self,
        charges: &[f64],
        solution: &DdPointSolution,
    ) -> SolvationResult<DMatrix<f64>> {
        let nd = self.nat * self.nylm;
        let nc = 3 * self.nat;
        if charges.len() != self.nat
            || solution.sigma.len() != nd
            || solution.adjoint.len() != nd
            || !solution.primal_info.converged
            || !solution.adjoint_info.converged
        {
            return Err(SolvationError::InvalidInput("ddCOSMO curvature needs matching point charges and converged primal and adjoint solutions".into()));
        }
        let mut h = DMatrix::zeros(nc, nc);
        self.check_reference_residuals(charges, solution)?;
        let mut rhs = DMatrix::zeros(nd, nc);
        let mut adjoint = DMatrix::<f64>::zeros(nd, nc);
        let mut harmonics = vec![Jet::default(); self.nylm];
        for i in 0..self.nat {
            let offset = i * self.nylm;
            for g in 0..self.ngrid {
                let center: [f64; 3] =
                    std::array::from_fn(|k| self.positions[i][k] + self.radii[i] * self.grid[g][k]);
                let yl = &self.basis[g * self.nylm..(g + 1) * self.nylm];
                let lambda =
                    self.w[g] * super::dot_slice(yl, &solution.adjoint[offset..offset + self.nylm]);
                let fi = self.fi[i * self.ngrid + g];
                let surface = self.ui[i * self.ngrid + g];
                // The node residual is -u(F)*phi + scale(F)*V.
                let (scale, ds, d2s, du) = if fi > 1. {
                    (1. / fi, -1. / (fi * fi), 2. / fi.powi(3), 0.)
                } else {
                    (1., 0., 0., -1.)
                };
                let mut df = DVector::zeros(nc);
                let mut dv = DVector::zeros(nc);
                let mut potential = 0.;
                let mut overlaps = Vec::new();
                for &j in &self.nl[self.inl[i]..self.inl[i + 1]] {
                    let delta = std::array::from_fn(|k| center[k] - self.positions[j][k]);
                    let sigma = &solution.sigma[j * self.nylm..(j + 1) * self.nylm];
                    if let Some(pair) = self.overlap_derivatives(j, delta, sigma, &mut harmonics)? {
                        pair.switch.add_gradient(&mut df, i, j);
                        pair.potential.add_gradient(&mut dv, i, j);
                        potential += pair.potential.value;
                        overlaps.push(pair);
                    }
                }
                if fi == 1. && df.iter().any(|x| *x != 0.) {
                    return Err(SolvationError::InvalidInput(
                        "ddCOSMO curvature is undefined at the exposure clipping boundary".into(),
                    ));
                }
                let mut phi = 0.;
                let mut dphi = DVector::zeros(nc);
                if surface > 0. {
                    for (j, &q) in charges.iter().enumerate() {
                        if q == 0. {
                            continue;
                        }
                        let delta: [f64; 3] =
                            std::array::from_fn(|k| center[k] - self.positions[j][k]);
                        let inv = delta.iter().map(|x| x * x).sum::<f64>().sqrt().recip();
                        phi += q * inv;
                        if i == j {
                            continue;
                        }
                        let mut pair = PairDerivative::default();
                        for a in 0..3 {
                            pair.first[a] = -q * delta[a] * inv.powi(3);
                            for b in 0..3 {
                                pair.second[a][b] = q
                                    * (3. * delta[a] * delta[b] * inv.powi(5)
                                        - f64::from(a == b) * inv.powi(3));
                            }
                        }
                        pair.add_gradient(&mut dphi, i, j);
                        pair.add_hessian(&mut h, i, j, -lambda * surface);
                    }
                }
                let f_weight = ds * potential - du * phi;
                for pair in &overlaps {
                    pair.switch
                        .add_hessian(&mut h, i, pair.atom, lambda * f_weight);
                    pair.potential
                        .add_hessian(&mut h, i, pair.atom, lambda * scale);
                    for k in 0..self.nylm {
                        let row = pair.atom * self.nylm + k;
                        for a in 0..3 {
                            let derivative = lambda * scale * pair.basis_gradient[k][a];
                            adjoint[(row, 3 * i + a)] += derivative;
                            adjoint[(row, 3 * pair.atom + a)] -= derivative;
                        }
                        if ds != 0. {
                            for (x, &dfx) in df.iter().enumerate() {
                                adjoint[(row, x)] += lambda * ds * pair.basis[k] * dfx;
                            }
                        }
                    }
                }
                if !overlaps.is_empty() {
                    let cross = &dv * ds - &dphi * du;
                    h.ger(lambda, &df, &cross, 1.);
                    h.ger(lambda, &cross, &df, 1.);
                    if d2s != 0. {
                        h.ger(lambda * d2s * potential, &df, &df, 1.);
                    }
                }
                let derivative = dv * scale + df * f_weight - dphi * surface;
                for (x, &dx) in derivative.iter().enumerate() {
                    if dx == 0. {
                        continue;
                    }
                    for (k, &y) in yl.iter().enumerate() {
                        rhs[(offset + k, x)] += self.w[g] * y * dx;
                    }
                }
            }
        }
        self.solve_tangents(&mut rhs)?;
        let cross = adjoint.tr_mul(&rhs);
        h += &cross;
        h += cross.transpose();
        h *= self.keps;
        if h.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "ddCOSMO Hessian exceeds finite precision".into(),
            ));
        }
        Ok(h)
    }

    /// Apply D⁻¹L to all columns. Each overlap uses one harmonic expansion.
    fn apply_tangent_operator(
        &self,
        input: &DMatrix<f64>,
        output: &mut DMatrix<f64>,
        ws: &mut super::DdWorkspace,
    ) {
        output.fill(0.);
        let columns = input.ncols();
        let mut node = vec![0.; columns];
        for host in 0..self.nat {
            for g in 0..self.ngrid {
                let idx = host * self.ngrid + g;
                if self.ui[idx] >= 1. {
                    continue;
                }
                let center: [f64; 3] = std::array::from_fn(|a| {
                    self.positions[host][a] + self.radii[host] * self.grid[g][a]
                });
                node.fill(0.);
                for &atom in &self.nl[self.inl[host]..self.inl[host + 1]] {
                    let delta: [f64; 3] =
                        std::array::from_fn(|a| center[a] - self.positions[atom][a]);
                    let distance = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let t = distance / self.radii[atom];
                    if distance <= 1e-14 || t >= 1. {
                        continue;
                    }
                    let direction = delta.map(|v| v / distance);
                    super::eval_ylmbas(
                        self.lmax,
                        &self.facs,
                        &direction,
                        &mut ws.basloc,
                        &mut ws.plm,
                        &mut ws.vcos,
                        &mut ws.vsin,
                    );
                    let mut power = super::fsw(t, self.eta) / self.fi[idx].max(1.);
                    for l in 0..=self.lmax {
                        let factor = power / self.facl[l];
                        for value in &mut ws.basloc[l * l..(l + 1) * (l + 1)] {
                            *value *= factor;
                        }
                        power *= t;
                    }
                    for (c, column) in input.column_iter().enumerate() {
                        let source = &column.as_slice()[atom * self.nylm..(atom + 1) * self.nylm];
                        node[c] += super::dot_slice(source, &ws.basloc);
                    }
                }
                let basis = &self.basis[g * self.nylm..(g + 1) * self.nylm];
                for (c, mut column) in output.column_iter_mut().enumerate() {
                    let weight = -self.w[g] * node[c];
                    for (dest, &y) in column.as_mut_slice()
                        [host * self.nylm..(host + 1) * self.nylm]
                        .iter_mut()
                        .zip(basis)
                    {
                        *dest += weight * y;
                    }
                }
            }
            for l in 0..=self.lmax {
                for k in l * l..(l + 1) * (l + 1) {
                    let row = host * self.nylm + k;
                    for c in 0..columns {
                        output[(row, c)] = input[(row, c)] + self.facl[l] * output[(row, c)];
                    }
                }
            }
        }
    }

    /// Solve Lσₓ = bₓ − Lₓσ in panels with independent BiCGSTAB recurrences.
    fn solve_tangents(&self, rhs: &mut DMatrix<f64>) -> SolvationResult<()> {
        let nd = rhs.nrows();
        // Six panel vectors fit within the scalar iteration and DIIS workspace.
        let width = (self.diis_max.saturating_mul(2).saturating_add(5) / 6).max(1);
        let mut ws = self.workspace();
        let independent = 3 * (self.nat - 1);
        let budget = self.tolerance / self.nat.saturating_sub(1).max(1) as f64;
        for first in (0..independent).step_by(width) {
            let count = width.min(independent - first);
            let mut shadow = DMatrix::zeros(nd, count);
            for c in 0..count {
                self.apply_diagonal_inverse(
                    rhs.column(first + c).as_slice(),
                    shadow.column_mut(c).as_mut_slice(),
                )?;
            }
            let mut r = shadow.clone();
            let mut x = DMatrix::zeros(nd, count);
            let mut p = DMatrix::zeros(nd, count);
            let mut v = DMatrix::zeros(nd, count);
            let mut t = DMatrix::zeros(nd, count);
            let mut active: Vec<bool> = r
                .column_iter()
                .map(|col| self.hnorm(col.as_slice()) > budget)
                .collect();
            let mut rho = vec![1.; count];
            let mut alpha = vec![1.; count];
            let mut omega = vec![1.; count];
            for iteration in 0..self.max_iter {
                if !active.iter().any(|&flag| flag) {
                    break;
                }
                for c in 0..count {
                    if !active[c] {
                        continue;
                    }
                    let next = shadow.column(c).dot(&r.column(c));
                    let beta = if iteration == 0 {
                        0.
                    } else {
                        (next / rho[c]) * (alpha[c] / omega[c])
                    };
                    rho[c] = next;
                    for i in 0..nd {
                        p[(i, c)] = r[(i, c)] + beta * (p[(i, c)] - omega[c] * v[(i, c)]);
                    }
                }
                self.apply_tangent_operator(&p, &mut v, &mut ws);
                for c in 0..count {
                    if !active[c] {
                        continue;
                    }
                    alpha[c] = rho[c] / shadow.column(c).dot(&v.column(c));
                    if !alpha[c].is_finite() {
                        return Err(SolvationError::ConvergenceFailed(
                            "ddCOSMO tangent BiCGSTAB projection is singular".into(),
                        ));
                    }
                    x.column_mut(c).axpy(alpha[c], &p.column(c), 1.);
                    r.column_mut(c).axpy(-alpha[c], &v.column(c), 1.);
                    active[c] = self.hnorm(r.column(c).as_slice()) > budget;
                }
                if !active.iter().any(|&flag| flag) {
                    break;
                }
                self.apply_tangent_operator(&r, &mut t, &mut ws);
                for c in 0..count {
                    if !active[c] {
                        continue;
                    }
                    omega[c] = t.column(c).dot(&r.column(c)) / t.column(c).norm_squared();
                    if !omega[c].is_finite() || omega[c] == 0. {
                        return Err(SolvationError::ConvergenceFailed(
                            "ddCOSMO tangent residual minimization is singular".into(),
                        ));
                    }
                    x.column_mut(c).axpy(omega[c], &r.column(c), 1.);
                    r.column_mut(c).axpy(-omega[c], &t.column(c), 1.);
                    active[c] = self.hnorm(r.column(c).as_slice()) > budget;
                }
            }
            self.apply_tangent_operator(&x, &mut t, &mut ws);
            t -= &shadow;
            for residual in t.column_iter() {
                let norm = self.hnorm(residual.as_slice());
                if !norm.is_finite() || norm > self.tolerance {
                    return Err(SolvationError::ConvergenceFailed(
                        "ddCOSMO nuclear tangent solve did not converge".into(),
                    ));
                }
            }
            rhs.columns_mut(first, count).copy_from(&x);
        }
        // Each source depends on R_i − R_last. Lift the solved tangents to Cartesian coordinates.
        let mut target = DMatrix::zeros(nd, 3);
        for axis in 0..3 {
            self.apply_diagonal_inverse(rhs.column(independent + axis).as_slice(),target.column_mut(axis).as_mut_slice())?;
            for row in 0..nd {
                rhs[(row, independent + axis)] = -(axis..independent)
                    .step_by(3)
                    .map(|c| rhs[(row, c)])
                    .sum::<f64>();
            }
        }
        let mut actual = DMatrix::zeros(nd, 3);
        self.apply_tangent_operator(&rhs.columns(independent,3).into_owned(),&mut actual,&mut ws);
        actual -= target;
        if actual.column_iter().map(|c| self.hnorm(c.as_slice())).any(|r| !r.is_finite() || r > self.tolerance) {
            return Err(SolvationError::ConvergenceFailed("ddCOSMO reconstructed tangent exceeds the residual tolerance".into()));
        }
        Ok(())
    }

    fn check_reference_residuals(&self, charges:&[f64], solution:&DdPointSolution)->SolvationResult<()> {
        let mut ws=self.workspace();
        let mut offdiag=vec![0.;self.nat*self.nylm];
        let mut residual=offdiag.clone();
        for (adjoint,amplitudes,mut rhs) in [
            (false,&solution.sigma,self.project_potential(&solution.phi)?),
            (true,&solution.adjoint,self.point_charge_psi(charges)?),
        ] {
            if adjoint {self.apply_lstarx(amplitudes,&mut offdiag,&mut ws)?;}
            else {self.apply_lx(amplitudes,&mut offdiag,&mut ws)?;}
            for (b,y) in rhs.iter_mut().zip(&offdiag) {*b-=y;}
            self.apply_diagonal_inverse(&rhs,&mut residual)?;
            for (r,x) in residual.iter_mut().zip(amplitudes) {*r-=x;}
            let norm=self.hnorm(&residual);
            if !norm.is_finite() || norm>self.tolerance {
                return Err(SolvationError::ConvergenceFailed("ddCOSMO reference exceeds the residual tolerance for curvature".into()));
            }
        }
        Ok(())
    }
}
