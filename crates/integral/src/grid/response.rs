use super::*;
use crate::engine::deriv::{accumulate_center_derivative, AxisDeriv};
use crate::math::am::n_cart;

enum Shift {
    Value(GridCoulombPair),
    Center(AxisDeriv, Box<Shift>, Option<Box<Shift>>),
}

impl Shift {
    fn new(
        shells: [&Shell; 2],
        angular: [usize; 2],
        primitives: &[(f64, f64, f64)],
        axes: &[(usize, usize)],
    ) -> Self {
        let Some((&(side, axis), rest)) = axes.split_first() else {
            return Self::Value(GridCoulombPair::new(
                angular[0],
                angular[1],
                shells[0].center(),
                shells[1].center(),
                primitives,
            ));
        };
        let weighted = primitives
            .iter()
            .map(|&(a, b, c)| (a, b, c * 2.0 * if side == 0 { a } else { b }))
            .collect::<Vec<_>>();
        let mut raised = angular;
        raised[side] += 1;
        let high = Box::new(Self::new(shells, raised, &weighted, rest));
        let low = (angular[side] > 0).then(|| {
            let mut lowered = angular;
            lowered[side] -= 1;
            Box::new(Self::new(shells, lowered, primitives, rest))
        });
        Self::Center(
            AxisDeriv {
                l: angular[side],
                cart_axis: axis,
                outer: if side == 1 { n_cart(angular[0]) } else { 1 },
                inner: if side == 0 { n_cart(angular[1]) } else { 1 },
            },
            high,
            low,
        )
    }

    fn evaluate(
        &self,
        point: [f64; 3],
        weights: [f64; 2],
        omega: f64,
        scratch: &mut GridCoulombScratch,
    ) -> Vec<f64> {
        match self {
            Self::Value(pair) => {
                let (a, b) = pair.dims();
                let mut out = vec![0.; a * b];
                pair.weighted_into(point, weights, omega, scratch, &mut out);
                out
            }
            Self::Center(axis, high, low) => {
                let h = high.evaluate(point, weights, omega, scratch);
                let l = low
                    .as_ref()
                    .map(|l| l.evaluate(point, weights, omega, scratch));
                let mut out = vec![0.; axis.outer * n_cart(axis.l) * axis.inner];
                accumulate_center_derivative(*axis, 1., &h, l.as_deref(), &mut out);
                out
            }
        }
    }
}

impl Basis {
    /// Nuclear derivatives of the weighted Coulomb and erf grid matrices.
    /// Translation invariance reduces each moving-point derivative to two relative center motions.
    pub fn grid_matrix_response(
        &self,
        points: &[[f64; 3]],
        owners: &[Option<usize>],
        coordinates: &[usize],
        weights: [f64; 2],
        omega: f64,
    ) -> Vec<f64> {
        let n = self.nao();
        let mut out = vec![0.; points.len() * n * n];
        GridExchangePlan::new(self, 0).visit_response(
            points,
            owners,
            coordinates,
            weights,
            omega,
            |g, p, q, v| {
                out[(g * n + p) * n + q] += v;
            },
        );
        out
    }
}

impl GridExchangePlan {
    /// Visit directed AO entries. Center and moving-grid terms add to the same entry.
    pub fn visit_response(
        &self,
        points: &[[f64; 3]],
        owners: &[Option<usize>],
        coordinates: &[usize],
        weights: [f64; 2],
        omega: f64,
        mut visit: impl FnMut(usize, usize, usize, f64),
    ) {
        assert!(coordinates.len() <= 2);
        assert_eq!(points.len(), owners.len());
        if weights[1] != 0. {
            check_erf_omega(omega);
        }
        let atoms = self.basis.shell_atom();
        let mut scratch = GridCoulombScratch::default();
        // Only significant pairs exist; the primitive set matches the action and force.
        for item in &self.pairs {
            let (i, j) = (item.i, item.j);
            let (a, b) = (&self.basis.shells()[i], &self.basis.shells()[j]);
            if coordinates.is_empty() {
                let temporary;
                let pair = if let Some(p) = &item.recurrence {
                    p.as_ref()
                } else {
                    temporary = exchange_pair(a, b, &self.primitives(item));
                    &temporary
                };
                let mut functions = vec![0.; a.n_func() * b.n_func()];
                for (g, &point) in points.iter().enumerate() {
                    pair.weighted_into(point, weights, omega, &mut scratch, &mut functions);
                    for mu in 0..a.n_func() {
                        for nu in 0..b.n_func() {
                            let p = self.offsets[i] + mu;
                            let q = self.offsets[j] + nu;
                            let value = functions[mu * b.n_func() + nu];
                            visit(g, p, q, value);
                            if i != j {
                                visit(g, q, p, value);
                            }
                        }
                    }
                }
                continue;
            }
            let primitives = self.primitives(item);
            for mask in 0..1usize << coordinates.len() {
                let axes: Vec<_> = coordinates
                    .iter()
                    .enumerate()
                    .map(|(k, q)| ((mask >> k) & 1, q % 3))
                    .collect();
                let mut plan = None;
                for (g, &point) in points.iter().enumerate() {
                    let sign = coordinates
                        .iter()
                        .zip(&axes)
                        .map(|(q, (side, _))| {
                            let center = [atoms[i], atoms[j]][*side];
                            i32::from(center == q / 3) - i32::from(owners[g] == Some(q / 3))
                        })
                        .product::<i32>();
                    if sign == 0 {
                        continue;
                    }
                    let pair = plan.get_or_insert_with(|| {
                        Shift::new([a, b], [a.l(), b.l()], &primitives, &axes)
                    });
                    let block =
                        to_func_1e(pair.evaluate(point, weights, omega, &mut scratch), a, b);
                    for mu in 0..a.n_func() {
                        for nu in 0..b.n_func() {
                            let p = self.offsets[i] + mu;
                            let q = self.offsets[j] + nu;
                            let v = f64::from(sign) * block[mu * b.n_func() + nu];
                            visit(g, p, q, v);
                            if i != j {
                                visit(g, q, p, v);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Contract first nuclear derivatives `dA(g)/dR_q` with `fields0` across all
    /// coordinates in a single traversal of significant shell pairs.
    ///
    /// - `fields0` has layout `[(g * nspin + spin) * n + mu]`.
    /// - `actions1` has layout `[((coord * len + g) * nspin + spin) * n + mu]`.
    #[allow(clippy::too_many_arguments)]
    pub fn contract_response_first(
        &self,
        points: &[[f64; 3]],
        owners: &[Option<usize>],
        weights: [f64; 2],
        omega: f64,
        nspin: usize,
        fields0: &[f64],
        actions1: &mut [f64],
    ) {
        let len = points.len();
        let n = self.basis.nao();
        assert_eq!(len, owners.len());
        assert_eq!(fields0.len(), len * nspin * n);
        if weights[1] != 0. {
            check_erf_omega(omega);
        }
        let atoms = self.basis.shell_atom();
        let mut scratch = GridCoulombScratch::default();
        let stride_g = nspin * n;
        let stride_c = len * stride_g;
        for item in &self.pairs {
            let (i, j) = (item.i, item.j);
            let (a, b) = (&self.basis.shells()[i], &self.basis.shells()[j]);
            let (off_i, off_j) = (self.offsets[i], self.offsets[j]);
            let (nf_i, nf_j) = (a.n_func(), b.n_func());
            let pair_atoms = [atoms[i], atoms[j]];
            let primitives = self.primitives(item);
            let mut vi = vec![0.0; nspin * nf_i];
            let mut vj = vec![0.0; if i != j { nspin * nf_j } else { 0 }];
            for (side, &center) in pair_atoms.iter().enumerate() {
                if owners.iter().all(|&h| h == Some(center)) {
                    continue;
                }
                for axis in 0..3 {
                    let shift = Shift::new([a, b], [a.l(), b.l()], &primitives, &[(side, axis)]);
                    let c_center = center * 3 + axis;
                    for (g, &point) in points.iter().enumerate() {
                        let host = owners[g];
                        if host == Some(center) {
                            continue;
                        }
                        let block =
                            to_func_1e(shift.evaluate(point, weights, omega, &mut scratch), a, b);
                        let f_base = g * stride_g;
                        vi.fill(0.0);
                        if i != j {
                            vj.fill(0.0);
                        }
                        for spin in 0..nspin {
                            let f = &fields0[f_base + spin * n..f_base + (spin + 1) * n];
                            let vi_s = &mut vi[spin * nf_i..(spin + 1) * nf_i];
                            if i != j {
                                let vj_s = &mut vj[spin * nf_j..(spin + 1) * nf_j];
                                for mu in 0..nf_i {
                                    let f_mu = f[off_i + mu];
                                    let row = &block[mu * nf_j..(mu + 1) * nf_j];
                                    let mut acc = 0.0;
                                    for nu in 0..nf_j {
                                        let v = row[nu];
                                        acc += v * f[off_j + nu];
                                        vj_s[nu] += v * f_mu;
                                    }
                                    vi_s[mu] = acc;
                                }
                            } else {
                                for mu in 0..nf_i {
                                    let row = &block[mu * nf_j..(mu + 1) * nf_j];
                                    let mut acc = 0.0;
                                    for nu in 0..nf_j {
                                        acc += row[nu] * f[off_j + nu];
                                    }
                                    vi_s[mu] = acc;
                                }
                            }
                        }
                        let mut scatter = |coord: usize, sgn: f64| {
                            let base = coord * stride_c + g * stride_g;
                            for spin in 0..nspin {
                                let dst = &mut actions1[base + spin * n..base + (spin + 1) * n];
                                let vi_s = &vi[spin * nf_i..(spin + 1) * nf_i];
                                for mu in 0..nf_i {
                                    dst[off_i + mu] += sgn * vi_s[mu];
                                }
                                if i != j {
                                    let vj_s = &vj[spin * nf_j..(spin + 1) * nf_j];
                                    for nu in 0..nf_j {
                                        dst[off_j + nu] += sgn * vj_s[nu];
                                    }
                                }
                            }
                        };
                        scatter(c_center, 1.0);
                        if let Some(h) = host {
                            scatter(h * 3 + axis, -1.0);
                        }
                    }
                }
            }
        }
    }

    /// Contract second nuclear derivatives `sum_g point_scales[g] * sum_spin f0^T A_{pq}(g) f0`
    /// directly into the flat `(nc, nc)` Hessian matrix in one traversal of significant pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn contract_response_second(
        &self,
        points: &[[f64; 3]],
        owners: &[Option<usize>],
        point_scales: &[f64],
        weights: [f64; 2],
        omega: f64,
        nspin: usize,
        fields0: &[f64],
        hessian: &mut [f64],
        nc: usize,
    ) {
        let len = points.len();
        let n = self.basis.nao();
        assert_eq!(len, owners.len());
        assert_eq!(len, point_scales.len());
        assert_eq!(fields0.len(), len * nspin * n);
        assert_eq!(hessian.len(), nc * nc);
        if weights[1] != 0. {
            check_erf_omega(omega);
        }
        let atoms = self.basis.shell_atom();
        let mut scratch = GridCoulombScratch::default();
        let stride_g = nspin * n;
        for item in &self.pairs {
            let (i, j) = (item.i, item.j);
            let (a, b) = (&self.basis.shells()[i], &self.basis.shells()[j]);
            let (off_i, off_j) = (self.offsets[i], self.offsets[j]);
            let (nf_i, nf_j) = (a.n_func(), b.n_func());
            let pair_atoms = [atoms[i], atoms[j]];
            let mult = if i != j { 2.0 } else { 1.0 };
            let primitives = self.primitives(item);
            for k0 in 0..6 {
                let s0 = k0 / 3;
                let a0 = k0 % 3;
                let c0 = pair_atoms[s0];
                for k1 in k0..6 {
                    let s1 = k1 / 3;
                    let a1 = k1 % 3;
                    let c1 = pair_atoms[s1];
                    let mut shift = None;
                    for (g, &point) in points.iter().enumerate() {
                        let host = owners[g];
                        if host == Some(c0) || host == Some(c1) || point_scales[g] == 0.0 {
                            continue;
                        }
                        let pair = shift.get_or_insert_with(|| {
                            Shift::new([a, b], [a.l(), b.l()], &primitives, &[(s0, a0), (s1, a1)])
                        });
                        let block =
                            to_func_1e(pair.evaluate(point, weights, omega, &mut scratch), a, b);
                        let f_base = g * stride_g;
                        let mut dot = 0.0;
                        for spin in 0..nspin {
                            let f = &fields0[f_base + spin * n..f_base + (spin + 1) * n];
                            for mu in 0..nf_i {
                                let f_mu = f[off_i + mu];
                                let row = &block[mu * nf_j..(mu + 1) * nf_j];
                                let mut row_sum = 0.0;
                                for nu in 0..nf_j {
                                    row_sum += row[nu] * f[off_j + nu];
                                }
                                dot += f_mu * row_sum;
                            }
                        }
                        let val = mult * point_scales[g] * dot;
                        let mut t0 = [(c0, 1.0), (0, 0.0)];
                        let mut t1 = [(c1, 1.0), (0, 0.0)];
                        let n0 = if let Some(h) = host {
                            t0[1] = (h, -1.0);
                            2
                        } else {
                            1
                        };
                        let n1 = if let Some(h) = host {
                            t1[1] = (h, -1.0);
                            2
                        } else {
                            1
                        };
                        for &(at_p, sgn_p) in &t0[..n0] {
                            let p = at_p * 3 + a0;
                            for &(at_q, sgn_q) in &t1[..n1] {
                                let q = at_q * 3 + a1;
                                let contrib = sgn_p * sgn_q * val;
                                hessian[p * nc + q] += contrib;
                                if k0 != k1 {
                                    hessian[q * nc + p] += contrib;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
