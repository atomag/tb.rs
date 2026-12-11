use super::*;
use mctc::hyperdual::{GeometryScalar, HyperDual};
use nalgebra::Vector3;
use ndarray::{s, ArrayView1};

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
    vector: Vector3<Real>,
    distance: Real,
    unit: [Real; 3],
}

impl Edge {
    fn screened(
        i: usize,
        j: usize,
        vector: Vector3<Real>,
        cutoff: Real,
        width: Real,
        minimum2: Real,
    ) -> Result<Option<Self>> {
        let r2 = vector.norm_squared();
        let cutoff2 = cutoff * cutoff;
        // Translated copies of one atom keep a fixed separation.
        if !r2.is_finite() || (i != j && ((width == 0.0 && r2 == cutoff2) || r2 == minimum2)) {
            return Err(Error::InvalidInput(
                "g-xTB dispersion curvature is undefined at the cutoff".into(),
            ));
        }
        Ok((r2 <= cutoff2 && r2 > minimum2).then(|| {
            let distance = r2.sqrt();
            Self {
                i,
                j,
                vector,
                distance,
                unit: (vector / distance).into(),
            }
        }))
    }

    fn cartesian(&self) -> impl Iterator<Item = (usize, Real)> + '_ {
        self.unit
            .into_iter()
            .enumerate()
            .filter(|_| self.i != self.j)
            .flat_map(|(axis, unit)| [(3 * self.i + axis, unit), (3 * self.j + axis, -unit)])
    }

    fn add_radial_curvature(&self, target: &mut Array2<Real>, first: Real, second: Real) {
        if self.i == self.j {
            return;
        }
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

fn edges_from(
    structure: &Structure,
    trans: &Array2<Real>,
    i: usize,
    cutoff: Real,
    width: Real,
    minimum2: Real,
) -> Result<Vec<Edge>> {
    let mut edges = Vec::new();
    for j in 0..=i {
        for t in trans.columns() {
            let vector =
                structure.positions[i] - (structure.positions[j] + Vector3::new(t[0], t[1], t[2]));
            if let Some(edge) = Edge::screened(i, j, vector, cutoff, width, minimum2)? {
                edges.push(edge);
            }
        }
    }
    Ok(edges)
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

struct DispersionGeometry {
    species: Vec<usize>,
    c6: Array2<[Real; 6]>,
    cn_edges: Vec<Edge>,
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
    fn new(n: usize, descriptors: usize, hessian_requested: bool) -> Self {
        let dof = n * 3;
        Self {
            value: 0.0,
            gradient: Array1::zeros(dof),
            hessian: Array2::zeros(if hessian_requested { (dof, dof) } else { (0, 0) }),
            descriptor_gradient: Array1::zeros(descriptors),
            descriptor_hessian: Array2::zeros((descriptors, descriptors)),
            cartesian_descriptor: Array2::zeros((descriptors, dof)),
        }
    }

    fn project(
        mut self,
        jacobian: ArrayView2<'_, Real>,
        cn: &DispersionGeometry,
        model: &RevD4Model,
        charge_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
    ) -> Result<(EnergyCurvature, Array2<Real>, Array2<Real>)> {
        self.gradient += &jacobian.t().dot(&self.descriptor_gradient);
        let potential = self.descriptor_hessian.dot(&jacobian);
        self.hessian += &jacobian.t().dot(&potential);
        let mixed = jacobian.t().dot(&self.cartesian_descriptor);
        self.hessian += &mixed;
        self.hessian += &mixed.t();
        for edge in &cn.cn_edges {
            let rc = model.rcov()[cn.species[edge.i]] + model.rcov()[cn.species[edge.j]];
            let (first, second) = crate::d4::ncoord::erf_count_radial_derivatives(edge.distance, rc);
            let weight = self.descriptor_gradient[edge.i] + self.descriptor_gradient[edge.j];
            edge.add_radial_curvature(&mut self.hessian, first * weight, second * weight);
        }
        charge_curvature(self.descriptor_gradient.slice(s![cn.species.len()..]), &mut self.hessian)?;
        if !self.value.is_finite()
            || self
                .gradient
                .iter()
                .chain(self.hessian.iter())
                .any(|v| !v.is_finite())
        {
            return Err(Error::Numerical("nonfinite revD4 curvature".into()));
        }
        Ok(((self.value, self.gradient, self.hessian), potential + self.cartesian_descriptor,
            self.descriptor_hessian))
    }
}

impl D4Dispersion {
    /// Cartesian derivatives of the screened pair and ATM energies in SI Eq. 161.
    /// Return energy, atom-major gradient, and Hessian for each term in atomic units.
    /// The lattice stays fixed. Charge derivatives follow atom-major coordinates.
    pub fn rev_nuclear_curvature(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        charge_first: &Array2<Real>,
        charge_second: &Array3<Real>,
    ) -> Result<[EnergyCurvature; 2]> {
        let n = structure.natoms;
        if charge_second.dim() != (n, 3 * n, 3 * n) {
            return Err(Error::InvalidInput("invalid revD4 charge curvature dimensions".into()));
        }
        let (terms, _, _, _) = self.rev_nuclear_response(
            structure, charges, charge_first, None, true, |weights, hessian| {
                for (&weight, response) in weights.iter().zip(charge_second.outer_iter()) {
                    hessian.scaled_add(weight, &response);
                }
                Ok(())
            },
        )?;
        Ok(terms.expect("requested dispersion Hessian"))
    }

    /// Return both dispersion terms and the screened-pair charge potential response.
    pub fn rev_nuclear_response(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        charge_first: &Array2<Real>,
        raman: Option<([ArrayView1<'_,Real>;3], &mut Array2<Real>, &mut Array2<Real>)>,
        hessian_requested: bool,
        charge_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
    ) -> Result<(Option<[EnergyCurvature; 2]>, Array1<Real>, Array2<Real>, Array2<Real>)> {
        let (D4DispersionModel::D4SRev(model), Some(damping)) =
            (&self.model, self.screened_pair.as_ref())
        else {
            return Err(Error::InvalidInput(
                "dispersion curvature requires the native g-xTB model".into(),
            ));
        };
        let n = structure.natoms;
        let dof = 3 * n;
        if charges.len() != n
            || charge_first.dim() != (n, dof)
        {
            return Err(Error::InvalidInput(
                "invalid charge response dimensions for revD4 curvature".into(),
            ));
        }
        let (periodic, lattice) = dispersion_lattice(structure);
        let images =
            |cutoff| mctc::lattice::get_lattice_points_cutoff(&periodic, lattice.view(), cutoff);
        let species = model.element_indices(structure);
        let cn_images = images(self.cutoff.cn)?;
        let (cn, dcndr, _) = self.coordination_numbers_for_request(structure, &cn_images, true)?;
        let cn_jacobian = Array2::from_shape_fn((n, dof), |(i, x)| dcndr[[x % 3, x / 3, i]]);
        let c6 = if hessian_requested {
            rev_factor::c6_cn_curvature::<true>(model, &species, &cn)?
        } else {
            rev_factor::c6_cn_curvature::<false>(model, &species, &cn)?
        };
        let mut cn_edges = Vec::new();
        for i in 0..if hessian_requested { n } else { 0 } {
            cn_edges.extend(
                edges_from(structure, &cn_images, i, self.cutoff.cn, 0.0, 1.0e-12)?
                    .into_iter()
                    .filter(|edge| edge.i != edge.j),
            );
        }
        let geometry = DispersionGeometry {
            species,
            c6,
            cn_edges,
            cn_jacobian,
        };
        let pair = self.pair_curvature(
            structure,
            &images(self.cutoff.disp2)?,
            &geometry,
            model,
            damping,
            charges,
            raman,
            hessian_requested,
        )?;
        let mut jacobian = Array2::zeros((2 * n, dof));
        jacobian
            .slice_mut(ndarray::s![..n, ..])
            .assign(&geometry.cn_jacobian);
        jacobian
            .slice_mut(ndarray::s![n.., ..])
            .assign(charge_first);
        let potential = pair.descriptor_gradient.slice(s![n..]).to_owned();
        if !hessian_requested {
            // ATM is independent of charge. Only the pair charge rows enter the Fock derivative.
            let first = pair.descriptor_hessian.slice(s![n..,..]).dot(&jacobian)
                + pair.cartesian_descriptor.slice(s![n..,..]);
            return Ok((None,potential,first,pair.descriptor_hessian.slice(s![n..,n..]).to_owned()));
        }
        let (pair, potential_first, kernel) = pair.project(
            jacobian.view(),
            &geometry,
            model,
            charge_curvature,
        )?;
        let atm = self.atm_curvature(
            structure,
            &images(self.cutoff.disp3)?,
            &geometry,
            model,
            damping,
        )?;
        let (atm, _, _) = atm.project(geometry.cn_jacobian.view(), &geometry, model, |_, _| Ok(()))?;
        Ok((Some([pair, atm]), potential, potential_first.slice(s![n.., ..]).to_owned(),
            kernel.slice(s![n.., n..]).to_owned()))
    }

    /// Collect the ATM Hessian in local distance and CN coordinates.
    fn atm_curvature(
        &self,
        structure: &Structure,
        images: &Array2<Real>,
        geometry: &DispersionGeometry,
        model: &RevD4Model,
        damping: &ScreenedDampingParameters,
    ) -> Result<CartesianCurvature> {
        let species = &geometry.species;
        let neutral: Vec<_> = species
            .iter()
            .map(|&z| {
                let [a, b, _, d] = model.tanh_params[z];
                a + b * d.tanh()
            })
            .collect();
        let n = species.len();
        let mut energy = CartesianCurvature::new(n, n, true);
        if self.damping.s9.abs() < Real::EPSILON {
            return Ok(energy);
        }
        let c6 = &geometry.c6;
        let cutoff = self.cutoff.disp3;
        let width = self.cutoff_widths[1];
        let edge_damping = |edge: &Edge| {
            let zi = species[edge.i];
            let zj = species[edge.j];
            let r = partial(edge.distance, 0, 0, 0);
            let reference = (3.0 * model.r4r2()[zi] * model.r4r2()[zj]).sqrt();
            let ratio = r / screened_distance(r, reference, damping, HyperDual::erf);
            let factor = ratio * ratio * ratio * switch_response(r, cutoff, width);
            [factor.value, factor.x, factor.xy]
        };

        for i in 0..n {
            let neighbors = edges_from(structure, images, i, cutoff, width, Real::EPSILON)?
                .into_iter()
                .map(|edge| (edge, edge_damping(&edge)))
                .collect::<Vec<_>>();
            for &(ij, dij) in &neighbors {
                let j = ij.j;
                for &(ik, dik) in neighbors.iter().take_while(|(ik, _)| ik.j <= j) {
                    let k = ik.j;
                    let Some(jk) =
                        Edge::screened(j, k, ik.vector - ij.vector, cutoff, width, Real::EPSILON)?
                    else {
                        continue;
                    };
                    let d = [ij, ik, jk];
                    let damping_edge = [dij, dik, edge_damping(&jk)];
                    let atoms = [i, j, k];
                    let neutral_scale = (neutral[i] * neutral[j] * neutral[k]).abs();
                    let scale = damping.s9 * triple_scale(i, j, k);
                    for x in 0..3 {
                        for y in 0..=x {
                            let r =
                                std::array::from_fn::<_, 3, _>(|a| partial(d[a].distance, a, x, y));
                            let r2 = r.map(|v| v * v);
                            let p = r[0] * r[1] * r[2];
                            let p3 = p * p * p;
                            let p5 = p3 * p * p;
                            let mut radial = atm_angle(r2, p3, p5) * scale;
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
        Ok(energy)
    }

    fn pair_curvature(
        &self,
        structure: &Structure,
        images: &Array2<Real>,
        geometry: &DispersionGeometry,
        model: &RevD4Model,
        damping: &ScreenedDampingParameters,
        charges: &Array1<Real>,
        mut raman: Option<([ArrayView1<'_,Real>;3], &mut Array2<Real>, &mut Array2<Real>)>,
        hessian_requested: bool,
    ) -> Result<CartesianCurvature> {
        let DispersionGeometry { species, c6, .. } = geometry;
        let n = species.len();
        let mut energy = CartesianCurvature::new(n, 2 * n, hessian_requested);
        let mut cn_weights = raman.as_ref().map(|_| Array2::zeros((n,6)));
        let charge_scale: Vec<_> = species
            .iter()
            .zip(charges)
            .map(|(&z, &q)| rev_factor::charge_scale_derivatives::<true>(model.tanh_params[z], q))
            .collect();
        let cutoff = self.cutoff.disp2;
        let width = self.cutoff_widths[0];
        for (i, &zi) in species.iter().enumerate() {
            for edge in edges_from(structure, images, i, cutoff, width, Real::EPSILON)? {
                let j = edge.j;
                let rrij = 3.0 * model.r4r2()[zi] * model.r4r2()[species[j]];
                let r = partial(edge.distance, 0, 0, usize::from(!hessian_requested));
                let weight = if i == j { 0.5 } else { 1.0 };
                let radial = -screened_pair_kernel(r, rrij, damping, HyperDual::erf)
                    * switch_response(r, cutoff, width)
                    * weight;
                let [ki, dik, ddik] = charge_scale[i];
                let [kj, djk, ddjk] = charge_scale[j];
                let ids = [i, j, n + i, n + j];
                let coefficient = |x, y| {
                    c6_response(c6[[i, j]], partial(0.0, 0, x, y), partial(0.0, 1, x, y))
                        * partial(0.0, 2, x, y).compose(ki, dik, ddik)
                        * partial(0.0, 3, x, y).compose(kj, djk, ddjk)
                };
                let base = coefficient(0, 0).value;
                if let Some((fields,atom,cart)) = &mut raman {
                    let [ai,bi,ci,di] = model.tanh_params[zi];
                    let [aj,bj,cj,dj] = model.tanh_params[species[j]];
                    let [c,dc_i,dc_j,..] = c6[[i,j]];
                    let pairs = rev_d4_raman_pair(
                        [charges[i], charges[j]],
                        c * radial.value,
                        [ai, bi, ci, di],
                        [aj, bj, cj, dj],
                        &fields.each_ref().map(|q| [q[i], q[j]]),
                    );
                    for (lane,[dq_i,dq_j,dc]) in pairs.into_iter().enumerate() {
                        atom[[i,lane]] += dq_i;
                        atom[[j,lane]] += dq_j;
                        for (x,dx) in edge.cartesian() {
                            cart[[x,lane]] += dc * radial.x * c * dx;
                        }
                        let cn = cn_weights.as_mut().unwrap();
                        cn[[i,lane]] += dc * radial.value * dc_i;
                        cn[[j,lane]] += dc * radial.value * dc_j;
                    }
                }
                if hessian_requested {
                    energy.value += radial.value * base;
                    for (a, da) in edge.cartesian() {
                        energy.gradient[a] += radial.x * base * da;
                    }
                    edge.add_radial_curvature(&mut energy.hessian, radial.x * base, radial.xy * base);
                }
                let first_descriptor = if hessian_requested { 0 } else { 2 };
                for (x, &u) in ids.iter().enumerate().skip(first_descriptor) {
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
        if let (Some((_,_,cart)),Some(cn)) = (raman,cn_weights) {
            *cart += &geometry.cn_jacobian.t().dot(&cn);
        }
        Ok(energy)
    }
}

/// Exact 2nd/3rd derivatives of `g * N_i(q_i) * N_j(q_j)` along the 6 symmetric
/// pairs of electric-field charge responses `t[0..3]`.
fn rev_d4_raman_pair(
    q: [f64; 2],
    g: f64,
    pi: [f64; 4],
    pj: [f64; 4],
    t: &[[f64; 2]; 3],
) -> [[f64; 3]; 6] {
    fn tanh_jets([a, b, c, d]: [f64; 4], x: f64) -> [f64; 4] {
        let th = (c * x + d).tanh();
        let sech2 = 1.0 - th * th;
        let n0 = a + b * th;
        let n1 = b * c * sech2;
        let n2 = -2.0 * b * c * c * th * sech2;
        let n3 = 2.0 * b * c * c * c * sech2 * (3.0 * th * th - 1.0);
        [n0, n1, n2, n3]
    }
    let [ni0, ni1, ni2, ni3] = tanh_jets(pi, q[0]);
    let [nj0, nj1, nj2, nj3] = tanh_jets(pj, q[1]);
    const LANES: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    let mut out = [[0.0; 3]; 6];
    for (lane, (a, b)) in LANES.into_iter().enumerate() {
        let uu = t[a][0] * t[b][0];
        let vv = t[a][1] * t[b][1];
        let uv = t[a][0] * t[b][1] + t[a][1] * t[b][0];
        out[lane][0] = g * (uu * ni3 * nj0 + uv * ni2 * nj1 + vv * ni1 * nj2);
        out[lane][1] = g * (uu * ni2 * nj1 + uv * ni1 * nj2 + vv * ni0 * nj3);
        out[lane][2] = uu * ni2 * nj0 + uv * ni1 * nj1 + vv * ni0 * nj2;
    }
    out
}
