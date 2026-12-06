//! Fixed-charge Hessian of the discrete double-layer PCM functional.
use super::{CoulombDerivatives, SurfaceState};
use crate::cavity::ExposureDerivatives;
use crate::dual::Jet;
use crate::electrostatics::gaussian_layers;
use crate::{PcmModel, PreparedPcm, SolvationError, SolvationEvaluation, SolvationResult};
use nalgebra::{DMatrix, DVector};
use std::f64::consts::PI;

#[derive(Clone, Copy)]
enum Layer {
    T,
    U,
    Z,
}

struct BlockDerivatives {
    forward: DMatrix<f64>,
    adjoint: DMatrix<f64>,
}

struct CavityCurvature<'a> {
    pcm: &'a PreparedPcm,
    w: DVector<f64>,
    dof: usize,
    exposed_derivatives: Vec<ExposureDerivatives>,
    exposure_weights: Vec<f64>,
    hessian: DMatrix<f64>,
}

fn scale_rows(weights: &DVector<f64>, matrix: &DMatrix<f64>) -> DMatrix<f64> {
    DMatrix::from_fn(matrix.nrows(), matrix.ncols(), |i, j| {
        weights[i] * matrix[(i, j)]
    })
}

impl CavityCurvature<'_> {
    fn exposure_cross(&self, weights: &DVector<f64>, block: &DMatrix<f64>) -> DMatrix<f64> {
        let mut cross = DMatrix::zeros(self.dof, block.ncols());
        for (i, row) in self.exposed_derivatives.iter().enumerate() {
            for &(x, dw) in &row.gradient {
                let w = dw * weights[i];
                for y in 0..block.ncols() {
                    cross[(x, y)] += w * block[(i, y)];
                }
            }
        }
        cross
    }

    fn add_exposure(&self, weights: &DVector<f64>, block: &mut DMatrix<f64>) {
        for (i, row) in self.exposed_derivatives.iter().enumerate() {
            for &(x, dw) in &row.gradient {
                block[(i, x)] += weights[i] * dw;
            }
        }
    }

    /// Each entry gives (O,l,r) in lᵀ O_xy r. All orientations use one radial jet.
    fn primitives<const K: usize, const GEOMETRY: bool>(
        &mut self,
        terms: [(Layer, &DVector<f64>, &DVector<f64>); K],
    ) -> [BlockDerivatives; K] {
        let points = self.pcm.cavity.points();
        let m = self.w.len();
        let mut blocks = std::array::from_fn(|_| BlockDerivatives {
            forward: DMatrix::zeros(m, self.dof),
            adjoint: DMatrix::zeros(m, self.dof),
        });
        let mut actions: [DVector<f64>; K] = std::array::from_fn(|_| DVector::zeros(m));
        for (i, &fi) in self.pcm.active.iter().enumerate() {
            let pi = &points[fi];
            let diagonal = -pi.exponent * (2. / PI).sqrt() * pi.area / (2. * pi.radius);
            for (t, &(kind, left, right)) in terms.iter().enumerate() {
                if !matches!(kind, Layer::T) {
                    actions[t][i] += diagonal * right[i];
                    for &(x, dw) in &self.exposed_derivatives[i].gradient {
                        blocks[t].adjoint[(i, x)] += diagonal * left[i] * dw;
                    }
                }
            }
            for (j, &fj) in self.pcm.active[..i].iter().enumerate() {
                let pj = &points[fj];
                let delta: [f64; 3] = std::array::from_fn(|a| pi.center[a] - pj.center[a]);
                let r2 = Jet {
                    v: delta.iter().map(|v| v * v).sum(),
                    a: 1.,
                    b: 1.,
                    ab: 0.,
                };
                let alpha = pi.exponent * (pj.exponent / pi.exponent.hypot(pj.exponent));
                let (coulomb, radial) = gaussian_layers(r2, alpha);
                let nj = pj.normal.map(|n| pj.area * n);
                let ni = pi.normal.map(|n| -pi.area * n);
                let dot_j = delta.iter().zip(nj).map(|(x, y)| x * y).sum::<f64>();
                let dot_i = delta.iter().zip(ni).map(|(x, y)| x * y).sum::<f64>();
                let values = [coulomb, radial.v * dot_j, radial.v * dot_i];
                let gradients: [[_; 3]; 3] = [
                    delta.map(|v| -radial.v * v),
                    std::array::from_fn(|a| 2. * radial.a * delta[a] * dot_j + radial.v * nj[a]),
                    std::array::from_fn(|a| 2. * radial.a * delta[a] * dot_i + radial.v * ni[a]),
                ];
                let mut coefficients = [0.; 3];
                for (t, &(kind, left, right)) in terms.iter().enumerate() {
                    let (ij, ji) = match kind {
                        Layer::T => (0, 0),
                        Layer::U => (1, 2),
                        Layer::Z => (2, 1),
                    };
                    let block = &mut blocks[t];
                    actions[t][i] += values[ij] * right[j];
                    actions[t][j] += values[ji] * right[i];
                    for &(x, dw) in &self.exposed_derivatives[i].gradient {
                        block.adjoint[(j, x)] += values[ij] * left[i] * dw;
                    }
                    for &(x, dw) in &self.exposed_derivatives[j].gradient {
                        block.adjoint[(i, x)] += values[ji] * left[j] * dw;
                    }
                    if pi.owner == pj.owner {
                        continue;
                    }
                    let li = left[i] * self.w[i];
                    let lj = left[j] * self.w[j];
                    coefficients[ij] += li * right[j];
                    coefficients[ji] += lj * right[i];
                    for a in 0..3 {
                        let (x, y) = (3 * pi.owner + a, 3 * pj.owner + a);
                        let (gij, gji) = (gradients[ij][a], gradients[ji][a]);
                        block.forward[(i, x)] += gij * right[j];
                        block.forward[(i, y)] -= gij * right[j];
                        block.forward[(j, x)] += gji * right[i];
                        block.forward[(j, y)] -= gji * right[i];
                        block.adjoint[(j, x)] += gij * li;
                        block.adjoint[(j, y)] -= gij * li;
                        block.adjoint[(i, x)] += gji * lj;
                        block.adjoint[(i, y)] -= gji * lj;
                    }
                }
                if GEOMETRY && pi.owner != pj.owner {
                    let [single, forward, reverse] = coefficients;
                    let normal = forward * dot_j + reverse * dot_i;
                    let outer = 4. * radial.ab * normal - 2. * radial.a * single;
                    let diagonal = 2. * radial.a * normal - radial.v * single;
                    let cross: [f64; 3] = std::array::from_fn(|a| {
                        2. * radial.a * (forward * nj[a] + reverse * ni[a])
                    });
                    for a in 0..3 {
                        for b in 0..3 {
                            let value = outer * delta[a] * delta[b]
                                + f64::from(a == b) * diagonal
                                + cross[a] * delta[b]
                                + cross[b] * delta[a];
                            let (ia, ja) = (3 * pi.owner + a, 3 * pj.owner + a);
                            let (ib, jb) = (3 * pi.owner + b, 3 * pj.owner + b);
                            self.hessian[(ia, ib)] += value;
                            self.hessian[(ja, jb)] += value;
                            self.hessian[(ia, jb)] -= value;
                            self.hessian[(ja, ib)] -= value;
                        }
                    }
                }
            }
        }
        for (t, &(_, left, _)) in terms.iter().enumerate() {
            let block = &mut blocks[t];
            if GEOMETRY {
                let cross = self.exposure_cross(left, &block.forward);
                self.hessian += &cross;
                self.hessian += cross.transpose();
            }
            for (i, &fi) in self.pcm.active.iter().enumerate() {
                self.exposure_weights[fi] += left[i] * actions[t][i];
            }
            for mut col in block.forward.column_iter_mut() {
                col.component_mul_assign(&self.w);
            }
            self.add_exposure(&actions[t], &mut block.forward);
        }
        blocks
    }

    fn apply(&self, kind: Layer, transpose: bool, block: &DMatrix<f64>) -> DMatrix<f64> {
        self.pcm.solver.apply_layer(
            match kind {
                Layer::T => 0,
                Layer::U => 1,
                Layer::Z => 2,
            },
            block,
            transpose,
        )
    }
}

impl PreparedPcm {
    pub(super) fn double_layer_curvature<const GEOMETRY: bool, const MIXED: bool>(
        &self,
        state: &SurfaceState,
        charges: &[f64],
    ) -> SolvationResult<(SolvationEvaluation, DMatrix<f64>)> {
        let points = self.cavity.points();
        let spheres = self.cavity.spheres();
        let (m, d) = (self.active.len(), 3 * spheres.len());
        let hessian = DMatrix::zeros(d, if GEOMETRY { d } else { 0 });
        let mut mixed = DMatrix::zeros(d, if MIXED { charges.len() } else { 0 });
        if self.factor == 0. {
            return Ok((
                SolvationEvaluation {
                    energy: state.energy,
                    gradient: GEOMETRY.then(|| vec![[0.; 3]; spheres.len()]),
                    hessian: GEOMETRY.then_some(hessian),
                },
                mixed,
            ));
        }
        let compact = |v: &[f64]| DVector::from_iterator(m, self.active.iter().map(|&i| v[i]));
        let q = compact(&state.q);
        let lambda = compact(&state.lambda);
        let v = compact(&state.potential);
        let c = self.factor / (2. * PI);
        let k = if self.model == PcmModel::SsVpe {
            0.5 * c
        } else {
            c
        };
        let l_w = compact(&state.ut_lambda) * c - &lambda * self.factor;
        let mut geom = CavityCurvature {
            pcm: self,
            w: DVector::from_iterator(m, self.active.iter().map(|&i| points[i].exposure)),
            dof: d,
            exposed_derivatives: self.cavity.exposure_derivatives(&self.active),
            exposure_weights: vec![0.; points.len()],
            hessian,
        };
        let mut dv = DMatrix::zeros(m, d);
        for (i, &fi) in self.active.iter().enumerate() {
            let p = &points[fi];
            geom.exposure_weights[fi] = v[i] * l_w[i];
            for (j, sphere) in spheres.iter().enumerate() {
                if p.owner == j {
                    continue;
                }
                let kernel = CoulombDerivatives::new(p.center, sphere.center, p.exponent);
                kernel.add_gradient(&mut dv, i, p.owner, j, charges[j]);
                if GEOMETRY {
                    kernel.add_hessian(
                        &mut geom.hessian,
                        p.owner,
                        j,
                        (q[i] + geom.w[i] * l_w[i]) * charges[j],
                    );
                }
                if MIXED {
                    for a in 0..3 {
                        let derivative =
                            state.reaction[fi] * 2. * kernel.radial.a * kernel.delta[a];
                        mixed[(3 * p.owner + a, j)] += derivative;
                        mixed[(3 * j + a, j)] -= derivative;
                    }
                }
            }
        }
        let mut dwv = scale_rows(&geom.w, &dv);
        geom.add_exposure(&v, &mut dwv);
        let mut cross = if GEOMETRY {
            geom.exposure_cross(&l_w, &dv)
        } else {
            DMatrix::zeros(0, 0)
        };
        let t_left = compact(&state.t_left) * 2.;
        let u_right = compact(&state.u_right) * 2.;
        let t = (Layer::T, &t_left, &q);
        let u = (Layer::U, &lambda, &u_right);
        let (dt, du, second) = if self.model == PcmModel::SsVpe {
            let kl = &lambda * k;
            let zq = compact(&state.zq);
            let zl = compact(&state.z_left) * 2.;
            let [dt, du, dtz, dz] =
                geom.primitives::<4, GEOMETRY>([t, u, (Layer::T, &kl, &zq), (Layer::Z, &zl, &q)]);
            (dt, du, Some((dtz, dz)))
        } else {
            let [dt, du] = geom.primitives::<2, GEOMETRY>([t, u]);
            (dt, du, None)
        };
        let da = &dwv * c + &dt.forward * k;
        if GEOMETRY {
            cross += du.adjoint.tr_mul(&da);
        }
        let mut rhs = du.forward - &dt.forward - dwv * self.factor;
        let source_gradient = GEOMETRY.then(|| dv.tr_mul(&q));
        let mut adj = dv + dt.adjoint;
        rhs += geom.apply(Layer::U, false, &da);
        adj += geom.apply(Layer::T, true, &du.adjoint) * k;
        if let Some((dtz, dz)) = second {
            if GEOMETRY {
                cross += dtz.adjoint.tr_mul(&dz.forward);
            }
            rhs += (dtz.forward + geom.apply(Layer::T, false, &dz.forward)) * k;
            adj += dz.adjoint + geom.apply(Layer::Z, true, &dtz.adjoint);
        }
        let gradient = source_gradient.map(|g| {
            let gradient = (g + rhs.tr_mul(&lambda)) * 0.5;
            gradient
                .as_slice()
                .chunks_exact(3)
                .map(|v| [v[0], v[1], v[2]])
                .collect()
        });
        let mut dq = self.solver.solve(&rhs, false)?;
        if GEOMETRY {
            cross += adj.tr_mul(&dq);
            geom.hessian += &cross;
            geom.hessian += cross.transpose();
        }
        if MIXED {
            // B maps atomic charges to the surface. The mixed response uses
            // B_xᵀ q_reaction + (Bᵀ(q_x + R_xᵀ λ) + q_Bᵀ(v_x − K_xᵀ λ))/2.
            for x in 0..d {
                for i in 0..m {
                    dq[(i, x)] += c * geom.w[i] * du.adjoint[(i, x)];
                }
            }
            geom.add_exposure(&l_w, &mut dq);
            let map = crate::atomic_potential_map(&self.cavity);
            let compact_map = DMatrix::from_fn(m, charges.len(), |i, j| map[(self.active[i], j)]);
            mixed.gemm_tr(0.5, &dq, &compact_map, 1.);
            let compact_primal = self.solver.potential_response(&compact_map)?;
            mixed.gemm_tr(0.5, &adj, &compact_primal, 1.);
        }
        if GEOMETRY {
            for (i, row) in geom.exposed_derivatives.iter().enumerate() {
                row.add_hessian(geom.exposure_weights[self.active[i]], &mut geom.hessian);
            }
        }
        geom.hessian *= 0.5;
        if geom
            .hessian
            .iter()
            .chain(mixed.iter())
            .any(|v| !v.is_finite())
        {
            return Err(SolvationError::ConvergenceFailed(
                "double-layer PCM Hessian exceeds finite precision".into(),
            ));
        }
        Ok((
            SolvationEvaluation {
                energy: state.energy,
                gradient,
                hessian: GEOMETRY.then_some(geom.hessian),
            },
            mixed,
        ))
    }
}
