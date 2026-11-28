use super::*;
use mctc::hyperdual::{GeometryScalar, HyperDual};

pub(super) fn screened_distance<T: GeometryScalar>(
    distance: T,
    reference: Real,
    damping: &ScreenedDampingParameters,
    erf: impl FnOnce(T) -> T,
) -> T {
    let screen = (T::constant(1.0)
        + erf((distance - T::constant(damping.rs * reference)) * -damping.beta))
        * 0.5;
    distance + screen * (damping.a1 * reference + damping.a2)
}

pub(super) fn atm_angle<T: GeometryScalar>([ij, ik, jk]: [T; 3], r3: T, r5: T) -> T {
    (ij + jk - ik) * T::constant(0.375) * (ij - jk + ik) * (-ij + jk + ik) / r5 + r3.recip()
}

#[derive(Clone, Copy)]
struct Edge {
    i: usize,
    j: usize,
    distance: Real,
    unit: [Real; 3],
}

impl Edge {
    fn cartesian(&self) -> impl Iterator<Item = (usize, Real)> + '_ {
        self.unit
            .into_iter()
            .enumerate()
            .flat_map(|(axis, unit)| [(3 * self.i + axis, unit), (3 * self.j + axis, -unit)])
    }

    fn add_radial_curvature(&self, target: &mut Array2<Real>, first: Real, second: Real) {
        for a in 0..3 {
            for b in 0..3 {
                let uv = self.unit[a] * self.unit[b];
                let t = second * uv + first * (Real::from(a == b) - uv) / self.distance;
                target[[3 * self.i + a, 3 * self.i + b]] += t;
                target[[3 * self.j + a, 3 * self.j + b]] += t;
                target[[3 * self.i + a, 3 * self.j + b]] -= t;
                target[[3 * self.j + a, 3 * self.i + b]] -= t;
            }
        }
    }
}

fn switch_response(distance: HyperDual, cutoff: Real, width: Real) -> HyperDual {
    let (value, first) = smooth_cutoff(distance.value, cutoff, width);
    let width = width.min(cutoff);
    let second = if distance.value > cutoff - width && distance.value < cutoff {
        let x = (cutoff - distance.value) / width;
        60.0 * x * (1.0 - x) * (1.0 - 2.0 * x) / (width * width)
    } else {
        0.0
    };
    distance.compose(value, first, second)
}

fn partial(value: Real, index: usize, x: usize, y: usize) -> HyperDual {
    HyperDual {
        value,
        x: Real::from(index == x),
        y: Real::from(index == y),
        xy: 0.0,
    }
}

fn c6_response([c6, ci, cj, cii, cij, cjj]: [Real; 6], i: HyperDual, j: HyperDual) -> HyperDual {
    HyperDual {
        value: c6,
        x: ci * i.x + cj * j.x,
        y: ci * i.y + cj * j.y,
        xy: ci * i.xy
            + cj * j.xy
            + cii * i.x * i.y
            + cij * (i.x * j.y + j.x * i.y)
            + cjj * j.x * j.y,
    }
}

impl D4Dispersion {
    /// Cartesian derivatives of SI Eq. 161 for the native screened ATM model.
    /// Contract the CN Jacobian after the triple sum. Each triple then needs
    /// only the three CNs and three distances of its atoms.
    pub(crate) fn atm_nuclear_curvature(
        &self,
        structure: &Structure,
    ) -> Result<(Real, Array1<Real>, Array2<Real>)> {
        let (D4DispersionModel::D4SRev(model), Some(damping)) =
            (&self.model, self.screened_pair.as_ref())
        else {
            return Err(Error::UnsupportedProperty(
                "ATM curvature requires the native g-xTB dispersion model".into(),
            ));
        };
        if structure.periodic != mctc::io::PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "periodic g-xTB ATM curvature".into(),
            ));
        }
        let n = structure.natoms;
        let dof = 3 * n;
        let mut energy = 0.0;
        let mut gradient = Array1::zeros(dof);
        let mut hessian = Array2::zeros((dof, dof));
        if n < 3 || self.damping.s9.abs() < Real::EPSILON {
            return Ok((energy, gradient, hessian));
        }

        let species = model.element_indices(structure);
        let neutral: Vec<_> = species
            .iter()
            .map(|&z| {
                let [a, b, _, d] = model.tanh_params[z];
                a + b * d.tanh()
            })
            .collect();
        let (cn, dcndr, _) =
            self.coordination_numbers_with_derivatives(structure, &Array2::zeros((3, 1)))?;
        let cn_jacobian = Array2::from_shape_fn((n, dof), |(i, x)| dcndr[[x % 3, x / 3, i]]);
        let c6 = rev_factor::c6_cn_curvature(model, &species, &cn)?;
        let mut edges = Array2::from_elem((n, n), None);
        let mut damping_edges = Array2::from_elem((n, n), [0.0; 3]);
        let width = self.cutoff_widths[1];
        for (i, &zi) in species.iter().enumerate() {
            for (j, &zj) in species[..i].iter().enumerate() {
                let delta = structure.positions[i] - structure.positions[j];
                let r2 = delta.norm_squared();
                let distance = r2.sqrt();
                if !distance.is_finite()
                    || r2 == 1.0e-12
                    || r2 == Real::EPSILON
                    || distance == self.cutoff.cn
                    || (width == 0.0 && distance == self.cutoff.disp3)
                {
                    return Err(Error::InvalidInput(
                        "undefined g-xTB ATM curvature at a cutoff".into(),
                    ));
                }
                if r2 < Real::EPSILON {
                    continue;
                }
                edges[[i, j]] = Some(Edge {
                    i,
                    j,
                    distance,
                    unit: (delta / distance).into(),
                });
                if distance <= self.cutoff.disp3 {
                    let r = partial(distance, 0, 0, 0);
                    let reference = (3.0 * model.r4r2()[zi] * model.r4r2()[zj]).sqrt();
                    let ratio = r / screened_distance(r, reference, damping, HyperDual::erf);
                    let factor =
                        ratio * ratio * ratio * switch_response(r, self.cutoff.disp3, width);
                    damping_edges[[i, j]] = [factor.value, factor.x, factor.xy];
                }
            }
        }

        let mut cn_gradient = Array1::zeros(n);
        let mut cn_hessian = Array2::zeros((n, n));
        let mut cn_cartesian = Array2::zeros((n, dof));
        for i in 0..n {
            for j in 0..i {
                let Some(ij) = edges[[i, j]].filter(|p| p.distance <= self.cutoff.disp3) else {
                    continue;
                };
                for k in 0..j {
                    let Some(ik) = edges[[i, k]].filter(|p| p.distance <= self.cutoff.disp3) else {
                        continue;
                    };
                    let Some(jk) = edges[[j, k]].filter(|p| p.distance <= self.cutoff.disp3) else {
                        continue;
                    };
                    let d = [ij, ik, jk];
                    let damping_edge = [
                        damping_edges[[i, j]],
                        damping_edges[[i, k]],
                        damping_edges[[j, k]],
                    ];
                    let atoms = [i, j, k];
                    let neutral_scale = (neutral[i] * neutral[j] * neutral[k]).abs();
                    for x in 0..3 {
                        for y in 0..=x {
                            let r =
                                std::array::from_fn::<_, 3, _>(|a| partial(d[a].distance, a, x, y));
                            let r2 = r.map(|v| v * v);
                            let p = r[0] * r[1] * r[2];
                            let p3 = p * p * p;
                            let p5 = p3 * p * p;
                            let mut geometry = atm_angle(r2, p3, p5) * damping.s9;
                            for (r, [value, first, second]) in r.into_iter().zip(damping_edge) {
                                geometry = geometry * r.compose(value, first, second);
                            }
                            let [ci, cj, ck] = std::array::from_fn(|a| partial(0.0, a, x, y));
                            let product = c6_response(c6[[i, j]], ci, cj)
                                * c6_response(c6[[i, k]], ci, ck)
                                * c6_response(c6[[j, k]], cj, ck);
                            let c9 = (product * product.value.signum()).sqrt() * neutral_scale;
                            let radial_second = geometry.xy * c9.value;
                            if x == y {
                                let df = geometry.x * c9.value;
                                cn_gradient[atoms[x]] += geometry.value * c9.x;
                                if x == 0 {
                                    energy += geometry.value * c9.value;
                                }
                                for (u, du) in d[x].cartesian() {
                                    gradient[u] += df * du;
                                }
                                d[x].add_radial_curvature(&mut hessian, df, radial_second);
                            }
                            let cn_second = geometry.value * c9.xy;
                            cn_hessian[[atoms[x], atoms[y]]] += cn_second;
                            if x != y {
                                cn_hessian[[atoms[y], atoms[x]]] += cn_second;
                            }
                            for (u, du) in d[x].cartesian() {
                                cn_cartesian[[atoms[y], u]] += c9.y * geometry.x * du;
                            }
                            if x != y {
                                for (u, du) in d[x].cartesian() {
                                    for (v, dv) in d[y].cartesian() {
                                        let value = radial_second * du * dv;
                                        hessian[[u, v]] += value;
                                        hessian[[v, u]] += value;
                                    }
                                }
                                for (v, dv) in d[y].cartesian() {
                                    cn_cartesian[[atoms[x], v]] += c9.x * geometry.y * dv;
                                }
                            }
                        }
                    }
                }
            }
        }
        gradient += &cn_jacobian.t().dot(&cn_gradient);
        hessian += &cn_jacobian.t().dot(&cn_hessian.dot(&cn_jacobian));
        let mixed = cn_jacobian.t().dot(&cn_cartesian);
        hessian += &mixed;
        hessian += &mixed.t();
        for (i, &zi) in species.iter().enumerate() {
            for (j, &zj) in species[..i].iter().enumerate() {
                let Some(edge) = edges[[i, j]]
                    .filter(|p| p.distance <= self.cutoff.cn && p.distance * p.distance >= 1.0e-12)
                else {
                    continue;
                };
                let rc = model.rcov()[zi] + model.rcov()[zj];
                let (first, second) =
                    dftd4::ncoord::erf_count_radial_derivatives(edge.distance, rc);
                let weight = cn_gradient[i] + cn_gradient[j];
                edge.add_radial_curvature(&mut hessian, first * weight, second * weight);
            }
        }
        if !energy.is_finite()
            || gradient
                .iter()
                .chain(hessian.iter())
                .any(|v| !v.is_finite())
        {
            return Err(Error::Numerical("nonfinite g-xTB ATM curvature".into()));
        }
        Ok((energy, gradient, hessian))
    }
}
