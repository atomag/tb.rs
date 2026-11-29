//! Cartesian EEQBC response from the constrained equations A q = b.
//! For directions x and y the mixed right-hand side is
//! b_xy - A_xy q - A_x q_y - A_y q_x. The constraint has zero curvature.

use super::*;
use mctc::hyperdual::HyperDual;
use ndarray::{ArrayViewMut2, Axis};

/// Derivatives of the pre-SCF EEQBC charges with respect to atom-major xyz coordinates.
pub struct CartesianChargeResponse {
    pub charges: Array1<Real>,
    /// Rows identify charges. Columns identify nuclear coordinates.
    pub first: Array2<Real>,
    /// The first axis identifies the charge. The other axes identify nuclear coordinates.
    pub second: Array3<Real>,
}

struct CoordinationPair {
    i: usize,
    j: usize,
    second: [[Real; 3]; 3],
    en_difference: Real,
}

struct LocalAtom {
    radius: Real,
    radius_cn: Real,
    diagonal: Real,
    hardness_charge: Real,
    potential: Real,
    potential_cn: Real,
    potential_charge: Real,
    charge: Real,
}

impl LocalAtom {
    fn response(
        &self,
        cn: HyperDual,
        local: HyperDual,
        charge: HyperDual,
    ) -> (HyperDual, HyperDual, HyperDual) {
        let width = HyperDual::constant(self.radius) + cn * self.radius_cn;
        let diagonal = HyperDual::constant(self.diagonal) + local * self.hardness_charge
            + width.recip() * (2.0 / std::f64::consts::PI).sqrt();
        let potential = HyperDual::constant(self.potential)
            + cn * self.potential_cn + local * self.potential_charge;
        (width * width, diagonal * (charge + HyperDual::constant(self.charge)), potential)
    }
}

// Local axes are the displacement xyz, the two coordination numbers,
// the two local charges, and the two solved charges.
const LOCAL_AXES: usize = 9;

struct ChargePair {
    i: usize,
    j: usize,
    kernel: [CartesianLatticeKernel; 2],
}

impl ChargePair {
    fn residual(
        &self,
        atoms: &[LocalAtom],
        x: usize,
        y: usize,
    ) -> [HyperDual; 2] {
        let variable = |k| HyperDual {
            x: Real::from(x == k),
            y: Real::from(y == k),
            ..HyperDual::default()
        };
        let i = &atoms[self.i];
        let (wi, di, ci) = i.response(variable(3), variable(5), variable(7));
        let a = (x % 3, Real::from(x < 3 && self.i != self.j));
        let b = (y % 3, Real::from(y < 3 && self.i != self.j));
        let qi = HyperDual::constant(i.charge) + variable(7);
        if self.i == self.j {
            let gamma = (wi * 2.0).sqrt().recip();
            let [cap, coulomb] = self.kernel.map(|v| v.response(a, b, gamma));
            // Self capacity cancels from the potential difference.
            return [-cap * di - coulomb * qi, HyperDual::default()];
        }
        let j = &atoms[self.j];
        let (wj, dj, cj) = j.response(variable(4), variable(6), variable(8));
        let qj = HyperDual::constant(j.charge) + variable(8);
        let gamma = (wi + wj).sqrt().recip();
        let [cap, coulomb] = self.kernel.map(|v| v.response(a, b, gamma));
        let delta = ci - cj;
        [cap * (delta - di) - coulomb * qj, cap * (-delta - dj) - coulomb * qi]
    }

    fn indices(&self, n: usize) -> [[(usize, Real); 2]; LOCAL_AXES] {
        let (i, j) = (self.i, self.j);
        let d = 3 * n;
        let scalar = |slot| [(slot, 1.0), (slot, 0.0)];
        [
            [(3 * i, 1.0), (3 * j, -1.0)],
            [(3 * i + 1, 1.0), (3 * j + 1, -1.0)],
            [(3 * i + 2, 1.0), (3 * j + 2, -1.0)],
            scalar(d + i), scalar(d + j),
            scalar(d + n + i), scalar(d + n + j),
            scalar(d + 2 * n + i), scalar(d + 2 * n + j),
        ]
    }
}

pub(crate) struct CartesianChargeCurvature {
    pub(crate) charges: Array1<Real>,
    pub(crate) first: Array2<Real>,
    factors: Array2<Real>,
    pivots: Array1<usize>,
    pairs: Vec<ChargePair>,
    atoms: Vec<LocalAtom>,
    coordination: Vec<CoordinationPair>,
    jacobian: Array2<Real>,
}

impl CartesianChargeCurvature {
    fn new(
        cache: &Eeqbc2025Cache,
        atoms: &[Eeqbc2025ElementParameters],
        global: Eeqbc2025GlobalParameters,
        pairs: Vec<ChargePair>,
        coordination: Vec<CoordinationPair>,
        (dcndr, dqlocdr): (Array3<Real>, Array3<Real>),
    ) -> Result<Self> {
        let n = atoms.len();
        let d = 3 * n;
        let (factors, pivots) = lapack::getrf(&cache.amat)?;
        let pivots = Array1::from_vec(pivots);
        let rhs = cache.xvec.view().insert_axis(Axis(1)).to_owned();
        let solution = lapack::getrs(&factors, &rhs, &pivots)?;
        let charges = solution.slice(s![..n, 0]).to_owned();
        let atoms = atoms.iter().enumerate().map(|(i, &p)| {
            Ok(LocalAtom {
                radius: eeqbc_effective_radius(p, global, cache.coordination_numbers[i], i)?,
                radius_cn: -p.radius * global.radius_cn_scale
                    / p.average_coordination_number.powf(global.coordination_norm_exp),
                diagonal: p.hardness + p.hardness_charge * cache.local_charges[i],
                hardness_charge: p.hardness_charge,
                potential: cache.potential[i],
                potential_cn: p.electronegativity_cn,
                potential_charge: p.electronegativity_charge,
                charge: charges[i],
            })
        }).collect::<Result<Vec<_>>>()?;
        let mut jacobian = Array2::from_shape_fn((d, d), |(i, x)| {
            let atom = i % n;
            match i / n {
                0 => dcndr[[x % 3, x / 3, atom]],
                1 => dqlocdr[[x % 3, x / 3, atom]],
                _ => 0.0,
            }
        });
        let mut partials = Array2::<Real>::zeros((n + 1, d + 2 * n));
        for pair in &pairs {
            let indices = pair.indices(n);
            // Keep the reference charges fixed to form b_x - A_x q.
            for (x, support) in indices.iter().take(7).enumerate() {
                let [ri, rj] = pair.residual(&atoms, x, x);
                for &(col, sign) in support {
                    partials[[pair.i, col]] += sign * ri.x;
                    partials[[pair.j, col]] += sign * rj.x;
                }
            }
        }
        let mut rhs = partials.slice(s![.., ..d]).to_owned();
        ndarray::linalg::general_mat_mul(1.0, &partials.slice(s![.., d..]),
            &jacobian.slice(s![..2 * n, ..]), 1.0, &mut rhs);
        let first = lapack::getrs(&factors, &rhs, &pivots)?.slice(s![..n, ..]).to_owned();
        jacobian.slice_mut(s![2 * n.., ..]).assign(&first);
        if charges.iter().chain(&first).any(|v| !v.is_finite()) {
            return Err(Error::Numerical("nonfinite EEQBC charge response".into()));
        }
        Ok(Self { charges, first, factors, pivots, pairs, atoms, coordination, jacobian })
    }

    /// Contract the second charge derivative with one charge adjoint.
    pub(crate) fn add_contraction(
        &self,
        weights: ArrayView1<'_, Real>,
        mut target: ArrayViewMut2<'_, Real>,
    ) -> Result<()> {
        let n = self.charges.len();
        let d = 3 * n;
        let mut rhs = Array2::zeros((n + 1, 1));
        rhs.slice_mut(s![..n, 0]).assign(&weights);
        let adjoint = lapack::getrs_t(&self.factors, &rhs, &self.pivots)?;
        let z = adjoint.column(0);
        // Accumulate z^T r_uv in the local variables before applying their Jacobian.
        let mut partials = Array2::<Real>::zeros((2 * d, 2 * d));
        let mut cn = Array1::<Real>::zeros(n);
        let mut local = Array1::<Real>::zeros(n);
        for pair in &self.pairs {
            let indices = pair.indices(n);
            let contract = |r: [HyperDual; 2]| r[0] * z[pair.i] + r[1] * z[pair.j];
            for (x, support_x) in indices.iter().enumerate() {
                for (y, support_y) in indices[..=x].iter().enumerate() {
                    let r = contract(pair.residual(&self.atoms, x, y));
                    if x == y {
                        match x {
                            3 => cn[pair.i] += r.x,
                            4 => cn[pair.j] += r.x,
                            5 => local[pair.i] += r.x,
                            6 => local[pair.j] += r.x,
                            _ => {}
                        }
                    }
                    if r.xy != 0.0 {
                        for &(a, sa) in support_x {
                            for &(b, sb) in support_y {
                                let v = sa * sb * r.xy;
                                partials[[a, b]] += v;
                                if x != y {
                                    partials[[b, a]] += v;
                                }
                            }
                        }
                    }
                }
            }
        }
        target += &partials.slice(s![..d, ..d]);
        let mixed = self.jacobian.t().dot(&partials.slice(s![d.., ..d]));
        target += &mixed;
        target += &mixed.t();
        ndarray::linalg::general_mat_mul(1.0, &self.jacobian.t(),
            &partials.slice(s![d.., d..]).dot(&self.jacobian), 1.0, &mut target);
        for p in &self.coordination {
            let weight = cn[p.i] + cn[p.j] + p.en_difference * (local[p.i] - local[p.j]);
            add_pair_block(&mut target, p.i, p.j, p.second, weight);
        }
        Ok(())
    }

    fn into_dense(self) -> Result<CartesianChargeResponse> {
        let n = self.charges.len();
        let d = 3 * n;
        let mut second = Array3::zeros((n, d, d));
        let mut weights = Array1::zeros(n);
        for i in 0..n {
            weights[i] = 1.0;
            self.add_contraction(weights.view(), second.slice_mut(s![i, .., ..]))?;
            weights[i] = 0.0;
        }
        if second.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numerical("nonfinite EEQBC charge curvature".into()));
        }
        Ok(CartesianChargeResponse { charges: self.charges, first: self.first, second })
    }
}

fn add_pair_block(
    target: &mut ArrayViewMut2<'_, Real>,
    i: usize,
    j: usize,
    block: [[Real; 3]; 3],
    weight: Real,
) {
    for (a, row) in block.into_iter().enumerate() {
        for (b, value) in row.into_iter().enumerate() {
            let v = weight * value;
            target[[3 * i + a, 3 * i + b]] += v;
            target[[3 * j + a, 3 * j + b]] += v;
            target[[3 * i + a, 3 * j + b]] -= v;
            target[[3 * j + a, 3 * i + b]] -= v;
        }
    }
}

impl Eeqbc2025Model {
    /// Differentiate the molecular charge solution with a fixed external potential.
    pub fn molecular_charge_response(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<CartesianChargeResponse> {
        self.molecular_charge_curvature(input, parameters)?.into_dense()
    }

    pub(crate) fn molecular_charge_curvature(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<CartesianChargeCurvature> {
        self.validate_solve_input(&input, parameters)?;
        if input.translations.iter().any(|&t| t != 0.) || input.translations.nrows() > 1 {
            return Err(Error::InvalidInput(
                "molecular charge curvature requires the central image".into(),
            ));
        }
        let mut cache = self.new_cache();
        let state = self.coordination_state(
            Eeqbc2025StateInput {
                positions: input.positions,
                translations: input.translations,
                total_charge: input.total_charge,
            },
            parameters,
        )?;
        self.assemble_validated(
            input.positions,
            state.coordination_numbers.as_slice().unwrap(),
            state.local_charges.as_slice().unwrap(),
            input.external_potential,
            input.total_charge,
            parameters,
            &mut cache,
        )?;
        let params = self.atomic_numbers.iter().map(|&z| parameters.element(z))
            .collect::<Result<Vec<_>>>()?;
        let global = parameters.global;
        let radii = params.iter().enumerate().map(|(i, &p)| {
            eeqbc_effective_radius(p, global, cache.coordination_numbers[i], i)
        }).collect::<Result<Vec<_>>>()?;
        let mut pairs = Vec::new();
        let mut coordination = Vec::new();
        for (i, &pi) in params.iter().enumerate() {
            for (j, &pj) in params[..i].iter().enumerate() {
                let vector = position_difference(input.positions, i, j);
                let r = finite_pair_distance(input.positions, i, j)?;
                if r == global.coordination_cutoff || r * r <= SELF_DISTANCE_EPS2 {
                    return Err(Error::InvalidInput(
                        "EEQBC curvature is undefined at the coordination cutoff or coincident centers".into(),
                    ));
                }
                if r < global.coordination_cutoff {
                    let rc = pi.covalent_radius + pj.covalent_radius;
                    let slope = -global.coordination_steepness / rc.powf(global.coordination_norm_exp);
                    let arg = slope * (r - rc);
                    let first = slope / std::f64::consts::PI.sqrt() * (-arg * arg).exp();
                    let mut second = [[0.0; 3]; 3];
                    add_radial_curvature(&mut second, vector, r, first, -2.0 * slope * arg * first);
                    let en_difference = eeqbc_normalized_pauling(self.atomic_numbers[j])
                        - eeqbc_normalized_pauling(self.atomic_numbers[i]);
                    coordination.push(CoordinationPair { i, j, second, en_difference });
                }
                let vdw = eeqbc_pair_vdw_radius(self.atomic_numbers[i], self.atomic_numbers[j], pi, pj)?;
                let first = eeqbc_bond_capacity_radial_derivative(pi, pj, global, r, vdw);
                let slope = -global.bond_capacity_decay / vdw;
                let cap = [-cache.cmat[[i, j]], first, -2.0 * slope * slope * (r - vdw) * first];
                if cap == [0.0; 3] {
                    continue;
                }
                let beta = (radii[i] * radii[i] + radii[j] * radii[j]).sqrt().recip();
                let kernel = CartesianLatticeKernel::molecular(vector, r, cap, beta);
                pairs.push(ChargePair { i, j, kernel });
            }
        }
        let (dcndr, dqlocdr, _, _) =
            self.coordination_state_derivatives(input.positions, input.translations, parameters)?;
        CartesianChargeCurvature::new(&cache, &params, global, pairs, coordination, (dcndr, dqlocdr))
    }

    /// Differentiate the periodic charge solution at fixed lattice vectors.
    /// Hold Wigner–Seitz memberships fixed.
    pub fn periodic_cartesian_charge_response(
        &self,
        input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<CartesianChargeResponse> {
        self.periodic_charge_curvature(input, parameters)?.into_dense()
    }

    pub(crate) fn periodic_charge_curvature(
        &self,
        input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<CartesianChargeCurvature> {
        let n = self.natoms();
        let mut cache = self.new_cache();
        let (wigner_seitz, translations) =
            self.prepare_periodic_charge_system(input, parameters, &mut cache)?;
        let geometry = self.periodic_response_geometry::<true>(
            input.positions,
            input.lattice,
            parameters,
            &wigner_seitz,
            &cache,
        )?;
        let (dcndr, dqlocdr, _, _) =
            self.coordination_state_derivatives(input.positions, translations.view(), parameters)?;
        let params = self
            .atomic_numbers
            .iter()
            .map(|&z| parameters.element(z))
            .collect::<Result<Vec<_>>>()?;
        let global = parameters.global;
        let mut pairs = Vec::with_capacity(geometry.pairs.len() + n);
        let mut coordination = Vec::with_capacity(geometry.pairs.len());
        let mut images = geometry.pairs.iter();
        for (i, pi) in params.iter().enumerate() {
            for (j, pj) in params[..i].iter().enumerate() {
                let rc = pi.covalent_radius + pj.covalent_radius;
                let slope = -global.coordination_steepness / rc.powf(global.coordination_norm_exp);
                let mut per_pair = [[0.0; 3]; 3];
                let cutoff2 = global.coordination_cutoff.powi(2);
                let delta = position_difference(input.positions, i, j);
                for t in translation_iter(translations.view()) {
                    let vector = sub_vec(delta, t);
                    let r2 = norm2(vector);
                    if r2 == SELF_DISTANCE_EPS2 || r2 == cutoff2 {
                        return Err(Error::InvalidInput(
                            "periodic EEQBC coordination curvature at a radial cutoff".into(),
                        ));
                    }
                    if r2 > cutoff2 || r2 < SELF_DISTANCE_EPS2 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let arg = slope * (r - rc);
                    let first = slope / std::f64::consts::PI.sqrt() * (-arg * arg).exp();
                    add_radial_curvature(
                        &mut per_pair,
                        vector,
                        r,
                        first,
                        -2.0 * slope * arg * first,
                    );
                }
                let en_difference = eeqbc_normalized_pauling(self.atomic_numbers[j])
                    - eeqbc_normalized_pauling(self.atomic_numbers[i]);
                coordination.push(CoordinationPair { i, j, second: per_pair, en_difference });
                let kernel = CartesianLatticeKernel::image_sum(images.next().expect("ordered pair images"));
                pairs.push(ChargePair { i, j, kernel });
            }
            let kernel = CartesianLatticeKernel::image_sum(&geometry.selves[i]);
            pairs.push(ChargePair { i, j: i, kernel });
        }
        CartesianChargeCurvature::new(&cache, &params, global, pairs, coordination, (dcndr, dqlocdr))
    }
}

#[derive(Clone, Copy, Default)]
struct CartesianLatticeKernel {
    value: Real,
    first: [Real; 4],
    second: [[Real; 4]; 4],
}

impl CartesianLatticeKernel {
    fn molecular(vector: [Real; 3], distance: Real, cap: [Real; 3], beta: Real) -> [Self; 2] {
        let unit = vector.map(|v| v / distance);
        let mut result = [Self::default(); 2];
        for x in 0..4 {
            for y in 0..=x {
                let rx = if x < 3 { unit[x] } else { 0.0 };
                let ry = if y < 3 { unit[y] } else { 0.0 };
                let r = HyperDual {
                    value: distance, x: rx, y: ry,
                    xy: (Real::from(x == y && x < 3) - rx * ry) / distance,
                };
                let gamma = HyperDual {
                    value: beta, x: Real::from(x == 3), y: Real::from(y == 3), xy: 0.0,
                };
                let capacity = r.compose(cap[0], cap[1], cap[2]);
                let coulomb = -capacity * (r * gamma).erf() * r.recip();
                for (out, jet) in result.iter_mut().zip([capacity, coulomb]) {
                    out.value = jet.value;
                    if x == y {
                        out.first[x] = jet.x;
                    }
                    out.second[x][y] = jet.xy;
                    out.second[y][x] = jet.xy;
                }
            }
        }
        result
    }

    fn image_sum(images: &[EeqbcResponseImage]) -> [Self; 2] {
        let [mut capacity, mut coulomb] = [Self::default(); 2];
        for image in images {
            let w = image.weight;
            let curvature = image.curvature.as_ref().expect("lattice curvature built");
            capacity.value += w * image.capacity;
            coulomb.value += w * curvature.amat;
            coulomb.first[3] += w * image.damat_dgamma;
            coulomb.second[3][3] += w * curvature.amat_gamma_gamma;
            for a in 0..3 {
                capacity.first[a] += w * image.dcapacity.radial[a];
                coulomb.first[a] += w * image.damat.radial[a];
                coulomb.second[a][3] += w * curvature.amat_r_gamma[a];
                coulomb.second[3][a] += w * curvature.amat_r_gamma[a];
                for b in 0..3 {
                    capacity.second[a][b] += w * curvature.capacity_rr[a][b];
                    coulomb.second[a][b] += w * curvature.amat_rr[a][b];
                }
            }
        }
        [capacity, coulomb]
    }

    fn response(
        &self,
        (a, sx): (usize, Real),
        (b, sy): (usize, Real),
        gamma: HyperDual,
    ) -> HyperDual {
        HyperDual {
            value: self.value,
            x: self.first[a] * sx + self.first[3] * gamma.x,
            y: self.first[b] * sy + self.first[3] * gamma.y,
            xy: self.second[a][b] * sx * sy
                + self.second[a][3] * sx * gamma.y
                + self.second[3][b] * gamma.x * sy
                + self.second[3][3] * gamma.x * gamma.y
                + self.first[3] * gamma.xy,
        }
    }
}
