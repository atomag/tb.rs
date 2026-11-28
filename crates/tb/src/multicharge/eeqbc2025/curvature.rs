//! Molecular EEQBC response from the constrained equations A q = b.
//! For directions x and y the mixed right-hand side is
//! b_xy - A_xy q - A_x q_y - A_y q_x. The constraint has zero curvature.
//! The pair and atomic parameters follow EEQBC SI equations 30 through 42.

use super::*;
use crate::hyperdual::HyperDual;

/// Derivatives of the pre-SCF EEQBC charges with respect to atom-major xyz coordinates.
pub struct MolecularChargeResponse {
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
    ) -> Result<MolecularChargeResponse> {
        self.validate_solve_input(&input, parameters)?;
        if input.translations.iter().any(|&t| t != 0.) || input.translations.nrows() > 1 {
            return Err(Error::InvalidInput(
                "molecular charge curvature requires the central image".into(),
            ));
        }
        let n = self.natoms();
        let d = 3 * n;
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
        let (lu, pivots) = lapack::getrf(&cache.amat)?;
        let pivots = Array1::from_vec(pivots);
        let solution = lapack::getrs(
            &lu,
            &cache.xvec.view().insert_axis(ndarray::Axis(1)).to_owned(),
            &pivots,
        )?;
        let charges = solution.slice(s![..n, 0]).to_owned();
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
        // The common multiplier has no explicit geometry derivative in the atomic rows.
        let mut rhs = Array2::zeros((n + 1, d));
        let mut first = Array2::<f64>::zeros((n, d));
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
        let residual = |x: usize, y: usize, first: &Array2<f64>| {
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
        for x in 0..d {
            for (i, row) in residual(x, x, &first).into_iter().enumerate() {
                rhs[[i, x]] = row.x;
            }
        }
        first.assign(&lapack::getrs(&lu, &rhs, &pivots)?.slice(s![..n, ..]));
        let mut second = Array3::zeros((n, d, d));
        for x in 0..d {
            for y in 0..=x {
                for (i, row) in residual(x, y, &first).into_iter().enumerate() {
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
        Ok(MolecularChargeResponse {
            charges,
            first,
            second,
        })
    }
}
