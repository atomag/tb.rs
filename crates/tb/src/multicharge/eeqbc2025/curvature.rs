//! Cartesian EEQBC response from the constrained equations A q = b.
//! For directions x and y the mixed right-hand side is
//! b_xy - A_xy q - A_x q_y - A_y q_x. The constraint has zero curvature.
//! The pair and atomic parameters follow EEQBC SI equations 30 through 42.

use super::*;
use mctc::hyperdual::HyperDual;

/// Derivatives of the pre-SCF EEQBC charges with respect to atom-major xyz coordinates.
pub struct CartesianChargeResponse {
    pub charges: Array1<Real>,
    /// Rows identify charges. Columns identify nuclear coordinates.
    pub first: Array2<Real>,
    /// The first axis identifies the charge. The other two identify nuclear coordinates.
    pub second: Array3<Real>,
}

struct Pair {
    i: usize,
    j: usize,
    distance: f64,
    unit: [f64; 3],
    count: [f64; 3],
    capacity: [f64; 3],
    en_difference: f64,
}

impl Pair {
    fn radius(&self, x: usize, y: usize) -> HyperDual {
        let sign = |k: usize| f64::from(k / 3 == self.i) - f64::from(k / 3 == self.j);
        let dx = sign(x) * self.unit[x % 3];
        let dy = sign(y) * self.unit[y % 3];
        HyperDual {
            value: self.distance,
            x: dx,
            y: dy,
            xy: (sign(x) * sign(y) * f64::from(x % 3 == y % 3) - dx * dy) / self.distance,
        }
    }
}

impl Eeqbc2025Model {
    /// Compute the first and second derivatives of the molecular charge solution.
    /// The external potential, if supplied, is fixed in the atom frame.
    pub fn molecular_charge_response(
        &self,
        input: Eeqbc2025SolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<CartesianChargeResponse> {
        self.validate_solve_input(&input, parameters)?;
        if input.translations.iter().any(|&t| t != 0.) || input.translations.nrows() > 1 {
            return Err(Error::InvalidInput(
                "molecular charge curvature requires the central image".into(),
            ));
        }
        let n = self.natoms();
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
        let params = self
            .atomic_numbers
            .iter()
            .map(|&z| parameters.element(z))
            .collect::<Result<Vec<_>>>()?;
        let global = parameters.global;
        let mut pairs = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in 0..i {
                let r = finite_pair_distance(input.positions, i, j)?;
                if r == global.coordination_cutoff || r * r <= SELF_DISTANCE_EPS2 {
                    return Err(Error::InvalidInput("EEQBC curvature is undefined at the coordination cutoff or coincident centers".into()));
                }
                let rc = params[i].covalent_radius + params[j].covalent_radius;
                let slope = -global.coordination_steepness / rc.powf(global.coordination_norm_exp);
                let arg = slope * (r - rc);
                let first = slope / std::f64::consts::PI.sqrt() * (-arg * arg).exp();
                let count = if r < global.coordination_cutoff {
                    [
                        eeqbc_erf_count(r, rc, global),
                        first,
                        -2. * slope * arg * first,
                    ]
                } else {
                    [0.; 3]
                };
                let vdw = eeqbc_pair_vdw_radius(
                    self.atomic_numbers[i],
                    self.atomic_numbers[j],
                    params[i],
                    params[j],
                )?;
                let first =
                    eeqbc_bond_capacity_radial_derivative(params[i], params[j], global, r, vdw);
                let slope = -global.bond_capacity_decay / vdw;
                let capacity = [
                    -cache.cmat[[i, j]],
                    first,
                    -2. * slope * slope * (r - vdw) * first,
                ];
                pairs.push(Pair {
                    i,
                    j,
                    distance: r,
                    unit: position_difference(input.positions, i, j).map(|v| v / r),
                    count,
                    capacity,
                    en_difference: eeqbc_normalized_pauling(self.atomic_numbers[j])
                        - eeqbc_normalized_pauling(self.atomic_numbers[i]),
                });
            }
        }
        let (dcndr, dqlocdr, _, _) =
            self.coordination_state_derivatives(input.positions, input.translations, parameters)?;
        let radial_slopes: Vec<_> = params
            .iter()
            .map(|p| {
                -p.radius * global.radius_cn_scale
                    / p.average_coordination_number
                        .powf(global.coordination_norm_exp)
            })
            .collect();
        let radii = (0..n)
            .map(|i| eeqbc_effective_radius(params[i], global, state.coordination_numbers[i], i))
            .collect::<Result<Vec<_>>>()?;
        let residual = |x: usize, y: usize, charges: &Array1<Real>, first: &Array2<Real>| {
            let mut cn_xy = vec![0.; n];
            let mut local_xy = vec![0.; n];
            for p in &pairs {
                let r = p.radius(x, y);
                let dd = p.count[1] * r.xy + p.count[2] * r.x * r.y;
                cn_xy[p.i] += dd;
                cn_xy[p.j] += dd;
                local_xy[p.i] += p.en_difference * dd;
                local_xy[p.j] -= p.en_difference * dd;
            }
            let mut width = Vec::with_capacity(n);
            let mut diagonal = Vec::with_capacity(n);
            let mut chi = Vec::with_capacity(n);
            let mut q = Vec::with_capacity(n);
            for i in 0..n {
                let cn = HyperDual {
                    value: 0.,
                    x: dcndr[[x % 3, x / 3, i]],
                    y: dcndr[[y % 3, y / 3, i]],
                    xy: cn_xy[i],
                };
                let local = HyperDual {
                    value: 0.,
                    x: dqlocdr[[x % 3, x / 3, i]],
                    y: dqlocdr[[y % 3, y / 3, i]],
                    xy: local_xy[i],
                };
                let radius = HyperDual::constant(radii[i]) + cn * radial_slopes[i];
                width.push(radius);
                let eta = params[i].hardness + params[i].hardness_charge * state.local_charges[i];
                diagonal.push(
                    HyperDual::constant(eta)
                        + local * params[i].hardness_charge
                        + radius.recip() * (2. / std::f64::consts::PI).sqrt(),
                );
                chi.push(
                    HyperDual::constant(cache.potential[i])
                        + cn * params[i].electronegativity_cn
                        + local * params[i].electronegativity_charge,
                );
                q.push(HyperDual {
                    value: charges[i],
                    x: first[[i, x]],
                    y: first[[i, y]],
                    xy: 0.,
                });
            }
            let mut rows = vec![HyperDual::default(); n];
            for p in &pairs {
                let (i, j) = (p.i, p.j);
                let r = p.radius(x, y);
                let cap = r.compose(p.capacity[0], p.capacity[1], p.capacity[2]);
                let beta = (width[i] * width[i] + width[j] * width[j]).sqrt().recip();
                let coulomb = (r * beta).erf() * r.recip();
                let delta = chi[i] - chi[j];
                rows[i] = rows[i] + cap * (delta - diagonal[i] * q[i] + coulomb * q[j]);
                rows[j] = rows[j] + cap * (-delta - diagonal[j] * q[j] + coulomb * q[i]);
            }
            rows
        };
        cartesian_charge_response(&cache, residual)
    }
}

fn cartesian_charge_response(
    cache: &Eeqbc2025Cache,
    residual: impl Fn(usize, usize, &Array1<Real>, &Array2<Real>) -> Vec<HyperDual>,
) -> Result<CartesianChargeResponse> {
    let n = cache.amat.nrows() - 1;
    let d = 3 * n;
    let (lu, pivots) = lapack::getrf(&cache.amat)?;
    let pivots = Array1::from_vec(pivots);
    let solution = lapack::getrs(
        &lu,
        &cache.xvec.view().insert_axis(ndarray::Axis(1)).to_owned(),
        &pivots,
    )?;
    let charges = solution.slice(s![..n, 0]).to_owned();
    // The common multiplier has no explicit geometry derivative in the atomic rows.
    let mut rhs = Array2::zeros((n + 1, d));
    let mut first = Array2::<f64>::zeros((n, d));
    for x in 0..d {
        for (i, row) in residual(x, x, &charges, &first).into_iter().enumerate() {
            rhs[[i, x]] = row.x;
        }
    }
    first.assign(&lapack::getrs(&lu, &rhs, &pivots)?.slice(s![..n, ..]));
    let mut second = Array3::zeros((n, d, d));
    for x in 0..d {
        for y in 0..=x {
            for (i, row) in residual(x, y, &charges, &first).into_iter().enumerate() {
                rhs[[i, y]] = row.xy;
            }
        }
        let sol = lapack::getrs(&lu, &rhs.slice(s![.., ..=x]).to_owned(), &pivots)?;
        for i in 0..n {
            for y in 0..=x {
                second[[i, x, y]] = sol[[i, y]];
                second[[i, y, x]] = sol[[i, y]];
            }
        }
    }
    if charges
        .iter()
        .chain(first.iter())
        .chain(second.iter())
        .any(|v| !v.is_finite())
    {
        return Err(Error::Numerical("nonfinite EEQBC charge response".into()));
    }
    Ok(CartesianChargeResponse {
        charges,
        first,
        second,
    })
}

#[derive(Clone, Copy, Default)]
struct CartesianLatticeKernel {
    value: Real,
    first: [Real; 4],
    second: [[Real; 4]; 4],
}

impl CartesianLatticeKernel {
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

impl Eeqbc2025Model {
    /// Differentiate the periodic charge solution at fixed lattice vectors.
    /// Hold Wigner--Seitz memberships fixed, as in the first-derivative API.
    pub fn periodic_cartesian_charge_response(
        &self,
        input: Eeqbc2025PeriodicSolveInput<'_>,
        parameters: &Eeqbc2025Parameters,
    ) -> Result<CartesianChargeResponse> {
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
        let pairs: Vec<_> = geometry
            .pairs
            .iter()
            .map(|images| CartesianLatticeKernel::image_sum(images))
            .collect();
        let selves: Vec<_> = geometry
            .selves
            .iter()
            .map(|images| CartesianLatticeKernel::image_sum(images))
            .collect();
        drop(geometry);
        let (dcndr, dqlocdr, _, _) =
            self.coordination_state_derivatives(input.positions, translations.view(), parameters)?;
        let params = self
            .atomic_numbers
            .iter()
            .map(|&z| parameters.element(z))
            .collect::<Result<Vec<_>>>()?;
        let global = parameters.global;
        let mut coordination_second = Vec::with_capacity(pairs.len());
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
                coordination_second.push((per_pair, en_difference));
            }
        }
        let radii = (0..n)
            .map(|i| eeqbc_effective_radius(params[i], global, cache.coordination_numbers[i], i))
            .collect::<Result<Vec<_>>>()?;
        let radius_cn: Vec<_> = params
            .iter()
            .map(|p| {
                -p.radius * global.radius_cn_scale
                    / p.average_coordination_number
                        .powf(global.coordination_norm_exp)
            })
            .collect();
        let pair_index = |i: usize, j: usize| i * (i - 1) / 2 + j;
        let residual = |x: usize, y: usize, charges: &Array1<Real>, first: &Array2<Real>| {
            let (p, a) = (x / 3, x % 3);
            let (q, b) = (y / 3, y % 3);
            let sign = |atom, i, j| Real::from(atom == i) - Real::from(atom == j);
            let mut cn_xy = vec![0.0; n];
            let mut local_xy = vec![0.0; n];
            let mut add_cn = |i, j, sign| {
                let (matrix, en) = coordination_second[pair_index(i, j)];
                let v = sign * matrix[a][b];
                cn_xy[i] += v;
                cn_xy[j] += v;
                local_xy[i] += en * v;
                local_xy[j] -= en * v;
            };
            if p == q {
                for j in 0..p {
                    add_cn(p, j, 1.0);
                }
                for i in p + 1..n {
                    add_cn(i, p, 1.0);
                }
            } else {
                add_cn(p.max(q), p.min(q), -1.0);
            }
            let mut widths = Vec::with_capacity(n);
            let mut diagonal = Vec::with_capacity(n);
            let mut chi = Vec::with_capacity(n);
            let mut response_charge = Vec::with_capacity(n);
            for i in 0..n {
                let cn = HyperDual {
                    value: 0.0,
                    x: dcndr[[a, p, i]],
                    y: dcndr[[b, q, i]],
                    xy: cn_xy[i],
                };
                let local = HyperDual {
                    value: cache.local_charges[i],
                    x: dqlocdr[[a, p, i]],
                    y: dqlocdr[[b, q, i]],
                    xy: local_xy[i],
                };
                let width = HyperDual::constant(radii[i]) + cn * radius_cn[i];
                diagonal.push(
                    HyperDual::constant(params[i].hardness)
                        + local * params[i].hardness_charge
                        + width.recip() * (2.0 / std::f64::consts::PI).sqrt(),
                );
                widths.push(width * width);
                chi.push(
                    HyperDual::constant(cache.potential[i])
                        + cn * params[i].electronegativity_cn
                        + (local - HyperDual::constant(local.value))
                            * params[i].electronegativity_charge,
                );
                response_charge.push(HyperDual {
                    value: charges[i],
                    x: first[[i, x]],
                    y: first[[i, y]],
                    xy: 0.0,
                });
            }
            let diag_charge: Vec<_> = diagonal
                .into_iter()
                .zip(&response_charge)
                .map(|(v, &q)| v * q)
                .collect();
            let mut rows = vec![HyperDual::default(); n];
            for i in 0..n {
                for j in 0..i {
                    let gamma = (widths[i] + widths[j]).sqrt().recip();
                    let [cap, coulomb] = pairs[pair_index(i, j)]
                        .map(|v| v.response((a, sign(p, i, j)), (b, sign(q, i, j)), gamma));
                    let potential = chi[i] - chi[j];
                    rows[i] =
                        rows[i] + cap * (potential - diag_charge[i]) - coulomb * response_charge[j];
                    rows[j] = rows[j] + cap * (-potential - diag_charge[j])
                        - coulomb * response_charge[i];
                }
                // The self capacity cancels from b. Its Coulomb sum still
                // depends on the CN-dependent Gaussian width in A.
                let gamma = (widths[i] * 2.0).sqrt().recip();
                let [cap, coulomb] = selves[i].map(|v| v.response((a, 0.0), (b, 0.0), gamma));
                rows[i] = rows[i] - cap * diag_charge[i] - coulomb * response_charge[i];
            }
            rows
        };
        cartesian_charge_response(&cache, residual)
    }
}
