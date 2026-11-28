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

pub(super) fn screened_pair_kernel<T: GeometryScalar>(
    distance: T,
    rrij: Real,
    damping: &ScreenedDampingParameters,
    erf: impl FnOnce(T) -> T,
) -> T {
    let r = screened_distance(distance, rrij.sqrt(), damping, erf);
    let inverse2 = (r * r).recip();
    let inverse6 = inverse2 * inverse2 * inverse2;
    inverse6 * damping.s6 + inverse6 * inverse2 * (damping.s8 * rrij)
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

type EnergyCurvature = (Real, Array1<Real>, Array2<Real>);

struct MolecularDispersionGeometry {
    species: Vec<usize>,
    c6: Array2<[Real; 6]>,
    edges: Array2<Option<Edge>>,
    cn_jacobian: Array2<Real>,
}

struct CartesianCurvature {
    value: Real,
    gradient: Array1<Real>,
    hessian: Array2<Real>,
    descriptor_gradient: Array1<Real>,
    descriptor_hessian: Array2<Real>,
    cartesian_descriptor: Array2<Real>,
}

impl CartesianCurvature {
    fn new(n: usize, descriptors: usize) -> Self {
        let dof = n * 3;
        Self {
            value: 0.0,
            gradient: Array1::zeros(dof),
            hessian: Array2::zeros((dof, dof)),
            descriptor_gradient: Array1::zeros(descriptors),
            descriptor_hessian: Array2::zeros((descriptors, descriptors)),
            cartesian_descriptor: Array2::zeros((descriptors, dof)),
        }
    }

    fn project(
        mut self,
        jacobian: ArrayView2<'_, Real>,
        cn: &MolecularDispersionGeometry,
        model: &RevD4Model,
        cutoff: Real,
        charge_second: Option<ndarray::ArrayView3<'_, Real>>,
    ) -> Result<EnergyCurvature> {
        self.gradient += &jacobian.t().dot(&self.descriptor_gradient);
        self.hessian += &jacobian.t().dot(&self.descriptor_hessian.dot(&jacobian));
        let mixed = jacobian.t().dot(&self.cartesian_descriptor);
        self.hessian += &mixed;
        self.hessian += &mixed.t();
        for (i, &zi) in cn.species.iter().enumerate() {
            for (j, &zj) in cn.species[..i].iter().enumerate() {
                let Some(edge) = cn.edges[[i, j]]
                    .filter(|p| p.distance <= cutoff && p.distance * p.distance >= 1.0e-12)
                else {
                    continue;
                };
                let rc = model.rcov()[zi] + model.rcov()[zj];
                let (first, second) =
                    dftd4::ncoord::erf_count_radial_derivatives(edge.distance, rc);
                let weight = self.descriptor_gradient[i] + self.descriptor_gradient[j];
                edge.add_radial_curvature(&mut self.hessian, first * weight, second * weight);
            }
        }
        if let Some(second) = charge_second {
            for (i, hessian) in second.outer_iter().enumerate() {
                self.hessian
                    .scaled_add(self.descriptor_gradient[cn.species.len() + i], &hessian);
            }
        }
        if !self.value.is_finite()
            || self
                .gradient
                .iter()
                .chain(self.hessian.iter())
                .any(|v| !v.is_finite())
        {
            return Err(Error::Numerical(
                "nonfinite molecular revD4 curvature".into(),
            ));
        }
        Ok((self.value, self.gradient, self.hessian))
    }
}

impl D4Dispersion {
    /// Cartesian derivatives of the screened pair and ATM energies, SI Eq. 161.
    /// Both terms share the geometry, CN responses, and C6 derivatives.
    pub(crate) fn rev_nuclear_curvature(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        charge_first: &Array2<Real>,
        charge_second: &Array3<Real>,
    ) -> Result<[EnergyCurvature; 2]> {
        let (D4DispersionModel::D4SRev(model), Some(damping)) =
            (&self.model, self.screened_pair.as_ref())
        else {
            return Err(Error::UnsupportedProperty(
                "dispersion curvature requires the native g-xTB model".into(),
            ));
        };
        if structure.periodic != mctc::io::PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "periodic g-xTB dispersion curvature".into(),
            ));
        }
        let n = structure.natoms;
        let dof = 3 * n;
        let species = model.element_indices(structure);
        let (cn, dcndr, _) =
            self.coordination_numbers_with_derivatives(structure, &Array2::zeros((3, 1)))?;
        let cn_jacobian = Array2::from_shape_fn((n, dof), |(i, x)| dcndr[[x % 3, x / 3, i]]);
        let c6 = rev_factor::c6_cn_curvature(model, &species, &cn)?;
        let mut edges = Array2::from_elem((n, n), None);
        for i in 0..n {
            for j in 0..i {
                let delta = structure.positions[i] - structure.positions[j];
                let r2 = delta.norm_squared();
                let distance = r2.sqrt();
                if !distance.is_finite()
                    || r2 == 1.0e-12
                    || r2 == Real::EPSILON
                    || distance == self.cutoff.cn
                    || [self.cutoff.disp2, self.cutoff.disp3]
                        .into_iter()
                        .zip(self.cutoff_widths)
                        .any(|(cutoff, width)| width == 0.0 && distance == cutoff)
                {
                    return Err(Error::InvalidInput(
                        "undefined g-xTB dispersion curvature at a cutoff".into(),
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
            }
        }
        let geometry = MolecularDispersionGeometry {
            species,
            c6,
            edges,
            cn_jacobian,
        };
        let pair = self.pair_curvature(&geometry, model, damping, charges);
        let mut jacobian = Array2::zeros((2 * n, dof));
        jacobian
            .slice_mut(ndarray::s![..n, ..])
            .assign(&geometry.cn_jacobian);
        jacobian
            .slice_mut(ndarray::s![n.., ..])
            .assign(charge_first);
        let pair = pair.project(
            jacobian.view(),
            &geometry,
            model,
            self.cutoff.cn,
            Some(charge_second.view()),
        )?;
        let atm = self.atm_curvature(&geometry, model, damping);
        let atm = atm.project(
            geometry.cn_jacobian.view(),
            &geometry,
            model,
            self.cutoff.cn,
            None,
        )?;
        Ok([pair, atm])
    }

    /// Collect the ATM Hessian in local distance and CN coordinates.
    fn atm_curvature(
        &self,
        geometry: &MolecularDispersionGeometry,
        model: &RevD4Model,
        damping: &ScreenedDampingParameters,
    ) -> CartesianCurvature {
        let species = &geometry.species;
        let neutral: Vec<_> = species
            .iter()
            .map(|&z| {
                let [a, b, _, d] = model.tanh_params[z];
                a + b * d.tanh()
            })
            .collect();
        let n = species.len();
        let mut energy = CartesianCurvature::new(n, n);
        if n < 3 || self.damping.s9.abs() < Real::EPSILON {
            return energy;
        }
        let MolecularDispersionGeometry { edges, c6, .. } = geometry;
        let mut damping_edges = Array2::from_elem((n, n), [0.0; 3]);
        let width = self.cutoff_widths[1];
        for (i, &zi) in species.iter().enumerate() {
            for (j, &zj) in species[..i].iter().enumerate() {
                let Some(Edge { distance, .. }) = edges[[i, j]] else {
                    continue;
                };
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
                            let mut radial = atm_angle(r2, p3, p5) * damping.s9;
                            for (r, [value, first, second]) in r.into_iter().zip(damping_edge) {
                                radial = radial * r.compose(value, first, second);
                            }
                            let [ci, cj, ck] = std::array::from_fn(|a| partial(0.0, a, x, y));
                            let product = c6_response(c6[[i, j]], ci, cj)
                                * c6_response(c6[[i, k]], ci, ck)
                                * c6_response(c6[[j, k]], cj, ck);
                            let c9 = (product * product.value.signum()).sqrt() * neutral_scale;
                            let radial_second = radial.xy * c9.value;
                            if x == y {
                                let df = radial.x * c9.value;
                                energy.descriptor_gradient[atoms[x]] += radial.value * c9.x;
                                if x == 0 {
                                    energy.value += radial.value * c9.value;
                                }
                                for (u, du) in d[x].cartesian() {
                                    energy.gradient[u] += df * du;
                                }
                                d[x].add_radial_curvature(&mut energy.hessian, df, radial_second);
                            }
                            let cn_second = radial.value * c9.xy;
                            energy.descriptor_hessian[[atoms[x], atoms[y]]] += cn_second;
                            if x != y {
                                energy.descriptor_hessian[[atoms[y], atoms[x]]] += cn_second;
                            }
                            for (u, du) in d[x].cartesian() {
                                energy.cartesian_descriptor[[atoms[y], u]] += c9.y * radial.x * du;
                            }
                            if x != y {
                                for (u, du) in d[x].cartesian() {
                                    for (v, dv) in d[y].cartesian() {
                                        let value = radial_second * du * dv;
                                        energy.hessian[[u, v]] += value;
                                        energy.hessian[[v, u]] += value;
                                    }
                                }
                                for (v, dv) in d[y].cartesian() {
                                    energy.cartesian_descriptor[[atoms[x], v]] +=
                                        c9.x * radial.y * dv;
                                }
                            }
                        }
                    }
                }
            }
        }
        energy
    }

    fn pair_curvature(
        &self,
        geometry: &MolecularDispersionGeometry,
        model: &RevD4Model,
        damping: &ScreenedDampingParameters,
        charges: &Array1<Real>,
    ) -> CartesianCurvature {
        let MolecularDispersionGeometry {
            edges, species, c6, ..
        } = geometry;
        let n = species.len();
        let mut energy = CartesianCurvature::new(n, 2 * n);
        let charge_scale: Vec<_> = species
            .iter()
            .zip(charges)
            .map(|(&z, &q)| rev_factor::charge_scale_derivatives::<true>(model.tanh_params[z], q))
            .collect();
        for (i, &zi) in species.iter().enumerate() {
            for (j, &zj) in species[..i].iter().enumerate() {
                let Some(edge) = edges[[i, j]].filter(|p| p.distance <= self.cutoff.disp2) else {
                    continue;
                };
                let rrij = 3.0 * model.r4r2()[zi] * model.r4r2()[zj];
                let r = partial(edge.distance, 0, 0, 0);
                let radial = -screened_pair_kernel(r, rrij, damping, HyperDual::erf)
                    * switch_response(r, self.cutoff.disp2, self.cutoff_widths[0]);
                let [ki, dik, ddik] = charge_scale[i];
                let [kj, djk, ddjk] = charge_scale[j];
                let ids = [i, j, n + i, n + j];
                let coefficient = |x, y| {
                    c6_response(c6[[i, j]], partial(0.0, 0, x, y), partial(0.0, 1, x, y))
                        * partial(0.0, 2, x, y).compose(ki, dik, ddik)
                        * partial(0.0, 3, x, y).compose(kj, djk, ddjk)
                };
                let base = coefficient(0, 0).value;
                energy.value += radial.value * base;
                for (a, da) in edge.cartesian() {
                    energy.gradient[a] += radial.x * base * da;
                }
                edge.add_radial_curvature(&mut energy.hessian, radial.x * base, radial.xy * base);
                for (x, &u) in ids.iter().enumerate() {
                    for (y, &v) in ids[..=x].iter().enumerate() {
                        let c = coefficient(x, y);
                        if x == y {
                            energy.descriptor_gradient[u] += radial.value * c.x;
                            for (a, da) in edge.cartesian() {
                                energy.cartesian_descriptor[[u, a]] += radial.x * c.x * da;
                            }
                        }
                        let second = radial.value * c.xy;
                        energy.descriptor_hessian[[u, v]] += second;
                        if x != y {
                            energy.descriptor_hessian[[v, u]] += second;
                        }
                    }
                }
            }
        }
        energy
    }
}
