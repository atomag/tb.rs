//! Exact D4S-rev factorization, SI Eqs. 165, 167 and 175.
//! Provenance: revd4::model::fill_reference_weights / fill_atomic_c6 and the
//! screened pair builder in the parent module. g[ri,i,j] = f[ri,i,Zj] N_i(q_i).
//! Only species-compressed reference weights exist during construction.
use super::*;

#[derive(Debug, Clone)]
pub(super) struct RevD4Factors {
    pub(super) kernel: Array2<Real>,
    c6: Array2<Real>,
    dc6dcn: Array2<Real>,
    pub(super) parameters: Vec<[Real; 4]>,
}

struct ReferenceWeights {
    weights: Vec<Real>,
    derivatives: Vec<Real>,
    curvature: Vec<Real>,
    parameters: Vec<[Real; 4]>,
}

// SI Eq. 165. Differentiate norm * w = expw through second order.
fn reference_weights<const SECOND: bool>(
    model: &RevD4Model,
    species: &[usize],
    cn: &[Real],
) -> Result<ReferenceWeights> {
    let n = species.len();
    let m = model.max_reference_count();
    let u = model.unique_vec.len();
    let count = n
        .checked_mul(u)
        .and_then(|x| x.checked_mul(m))
        .ok_or_else(|| Error::InvalidInput("D4S-rev compact weight extent overflow".into()))?;
    let mut weights = vec![0.0; count];
    let mut derivatives = vec![0.0; count];
    let mut curvature = if SECOND { vec![0.0; count] } else { Vec::new() };
    let mut parameters = Vec::with_capacity(n);
    let mut sums = vec![[0.0; 3]; m];

    // Precompute 1 / denominator once per active (species, ref), avoiding
    // redundant tanh() and division across all atoms and partners.
    let mut species_used = vec![false; u];
    for &z in species {
        species_used[z] = true;
    }
    let mut inv_denoms = vec![0.0; u * m];
    for z in 0..u {
        if !species_used[z] {
            continue;
        }
        let [a, b, c, d] = model.tanh_params[z];
        for r in 0..model.ref_count[z] {
            let denominator = a + b * (c * model.ref_q(z, r) + d).tanh();
            if !denominator.is_finite() || denominator == 0.0 {
                return Err(Error::Numerical(
                    "singular D4S-rev reference charge scale".into(),
                ));
            }
            inv_denoms[z * m + r] = 1.0 / denominator;
        }
    }

    for (i, &z) in species.iter().enumerate() {
        let nr = model.ref_count[z];
        let [a, b, c, d] = model.tanh_params[z];
        parameters.push([a, b, c, d]);
        let max_cn = (0..nr).map(|r| model.ref_cn(z, r)).fold(0.0, Real::max);
        let inv_denom_row = &inv_denoms[z * m..z * m + nr];
        for partner in 0..u {
            let wf0 = model.ref_wf(z, partner);
            let two_wf0 = 2.0 * wf0;
            let (mut norm, mut dnorm, mut ddnorm) = (0.0, 0.0, 0.0);
            for (r, sum) in sums[..nr].iter_mut().enumerate() {
                let cn_ref = model.ref_cn(z, r);
                let ngw = model.ref_ngw(z, r);
                if ngw == 0 {
                    *sum = [0.0; 3];
                    continue;
                }
                let diff = cn_ref - cn[i];
                let q_step = (-wf0 * diff * diff).exp();
                let slope0 = two_wf0 * diff;
                let mut w = q_step;
                let mut sum0 = 0.0;
                let mut sum1 = 0.0;
                let mut sum2 = 0.0;
                for k in 1..=ngw {
                    let kf = k as Real;
                    let slope = kf * slope0;
                    sum0 += w;
                    sum1 += slope * w;
                    if SECOND {
                        sum2 += (slope * slope - kf * two_wf0) * w;
                    }
                    if k < ngw {
                        w *= q_step;
                    }
                }
                norm += sum0;
                dnorm += sum1;
                if SECOND {
                    ddnorm += sum2;
                }
                *sum = [sum0, sum1, sum2];
            }
            norm = 1.0 / norm;
            for (r, &[expw, expd, expdd]) in sums[..nr].iter().enumerate() {
                let mut w = if nr == 1 { 1.0 } else { expw * norm };
                let mut dw = if nr == 1 {
                    0.0
                } else {
                    norm * (expd - expw * dnorm * norm)
                };
                // Retain the released high-CN limit when Gaussian weights underflow.
                if !w.is_finite() {
                    w = if (max_cn - model.ref_cn(z, r)).abs() < 1e-12 {
                        1.0
                    } else {
                        0.0
                    };
                }
                if !dw.is_finite() {
                    dw = 0.0;
                }
                let inv_denom = inv_denom_row[r];
                let offset = (i * u + partner) * m + r;
                weights[offset] = w * inv_denom;
                derivatives[offset] = dw * inv_denom;
                if SECOND && nr > 1 && norm.is_finite() {
                    curvature[offset] =
                        norm * (expdd - w * ddnorm - 2.0 * dw * dnorm) * inv_denom;
                }
            }
        }
    }
    Ok(ReferenceWeights {
        weights,
        derivatives,
        curvature,
        parameters,
    })
}

impl ReferenceWeights {
    // Return C6 and its first and second derivatives with respect to CN_i and CN_j.
    fn pair<const SECOND: bool>(
        &self,
        model: &RevD4Model,
        (i, zi): (usize, usize),
        (j, zj): (usize, usize),
    ) -> [Real; 6] {
        let m = model.max_reference_count();
        let u = model.unique_vec.len();
        let left = (i * u + zj) * m;
        let right = (j * u + zi) * m;
        let c6_blk = model.c6_block(zi, zj);
        let nr_i = model.ref_count[zi];
        let nr_j = model.ref_count[zj];
        let mut pair = [0.0; 6];
        for r in 0..nr_i {
            let a = left + r;
            let row = &c6_blk[r * m..r * m + nr_j];
            let wi = self.weights[a];
            let di = self.derivatives[a];
            let mut sw = 0.0;
            let mut sd = 0.0;
            let mut sc = 0.0;
            for (t, &c) in row.iter().enumerate() {
                let b = right + t;
                sw += c * self.weights[b];
                sd += c * self.derivatives[b];
                if SECOND {
                    sc += c * self.curvature[b];
                }
            }
            pair[0] += wi * sw;
            pair[1] += di * sw;
            pair[2] += wi * sd;
            if SECOND {
                pair[3] += self.curvature[a] * sw;
                pair[4] += di * sd;
                pair[5] += wi * sc;
            }
        }
        pair
    }
}

pub(super) fn c6_cn_curvature<const SECOND: bool>(
    model: &RevD4Model,
    species: &[usize],
    cn: &[Real],
) -> Result<Array2<[Real; 6]>> {
    let weights = reference_weights::<SECOND>(model, species, cn)?;
    let n = cn.len();
    let mut pairs = Array2::from_elem((n, n), [0.0; 6]);
    for (i, &zi) in species.iter().enumerate() {
        for (j, &zj) in species[..=i].iter().enumerate() {
            pairs[[i, j]] = weights.pair::<SECOND>(model, (i, zi), (j, zj));
        }
    }
    Ok(pairs)
}

// SI Eqs. 167 and 175. Reference denominators belong to ReferenceWeights.
pub(super) fn charge_scale_derivatives<const SECOND: bool>(
    [a, b, c, d]: [Real; 4],
    charge: Real,
) -> [Real; 3] {
    let arg = c * charge + d;
    let tanh = arg.tanh();
    let sech = 1.0 / arg.cosh();
    let first = b * c * sech * sech;
    let second = if SECOND { -2.0 * c * tanh * first } else { 0.0 };
    [a + b * tanh, first, second]
}

impl RevD4Factors {
    pub(super) fn build_from_pair_cache(
        model: &RevD4Model,
        species: &[usize],
        cn: &[Real],
        pairs: &pair::PairCache,
    ) -> Result<Self> {
        let n = species.len();
        if cn.len() != n || cn.iter().any(|x| !x.is_finite()) || pairs.nat != n {
            return Err(Error::InvalidInput(
                "invalid D4S-rev factorization geometry/CN shape".into(),
            ));
        }
        let weights = reference_weights::<false>(model, species, cn)?;
        let mut c6 = Array2::zeros((n, n));
        let mut dc6dcn = Array2::zeros((n, n));
        let mut kernel = Array2::zeros((n, n));
        for i in 0..n {
            let zi = species[i];
            for j in 0..=i {
                let zj = species[j];
                let [value, deriv_i, deriv_j, ..] = weights.pair::<false>(model, (i, zi), (j, zj));
                c6[[i, j]] = value;
                c6[[j, i]] = value;
                dc6dcn[[i, j]] = deriv_i;
                dc6dcn[[j, i]] = deriv_j;
            }
            let (js, es) = pairs.half_row(i);
            for (&j_u32, &e) in js.iter().zip(es.iter()) {
                let j = j_u32 as usize;
                let k = -e * c6[[i, j]];
                kernel[[i, j]] = k;
                kernel[[j, i]] = k;
            }
        }
        if kernel
            .iter()
            .chain(c6.iter())
            .chain(dc6dcn.iter())
            .any(|x| !x.is_finite())
        {
            return Err(Error::Numerical("nonfinite D4S-rev pair factor".into()));
        }
        Ok(Self {
            kernel,
            c6,
            dc6dcn,
            parameters: weights.parameters,
        })
    }

    pub(super) fn build(
        owner: &D4Dispersion,
        structure: &Structure,
        cn: &[Real],
        trans: &Array2<Real>,
    ) -> Result<Self> {
        let D4DispersionModel::D4SRev(model) = &owner.model else {
            return Err(Error::InvalidInput(
                "D4S-rev factorization requires the revised model".into(),
            ));
        };
        let n = structure.natoms;
        if cn.len() != n || cn.iter().any(|x| !x.is_finite()) || trans.nrows() != 3 {
            return Err(Error::InvalidInput(
                "invalid D4S-rev factorization geometry/CN shape".into(),
            ));
        }
        let species = model.element_indices(structure);
        let weights = reference_weights::<false>(model, &species, cn)?;
        let mut c6 = Array2::zeros((n, n));
        let mut dc6dcn = Array2::zeros((n, n));
        let mut kernel = Array2::zeros((n, n));
        for i in 0..n {
            let zi = species[i];
            for j in 0..=i {
                let zj = species[j];
                let [value, deriv_i, deriv_j, ..] = weights.pair::<false>(model, (i, zi), (j, zj));
                c6[[i, j]] = value;
                c6[[j, i]] = value;
                dc6dcn[[i, j]] = deriv_i;
                dc6dcn[[j, i]] = deriv_j;
                let pair = pair_kernel(owner, structure, trans, i, j, zi, zj);
                kernel[[i, j]] = pair * value;
                kernel[[j, i]] = pair * value;
            }
        }
        if kernel
            .iter()
            .chain(c6.iter())
            .chain(dc6dcn.iter())
            .any(|x| !x.is_finite())
        {
            return Err(Error::Numerical("nonfinite D4S-rev pair factor".into()));
        }
        Ok(Self {
            kernel,
            c6,
            dc6dcn,
            parameters: weights.parameters,
        })
    }

    pub(super) fn charge_values(&self, q: &[Real]) -> (Vec<Real>, Vec<Real>) {
        assert_eq!(q.len(), self.parameters.len());
        let mut values = Vec::with_capacity(q.len());
        let mut derivatives = Vec::with_capacity(q.len());
        for (&q, &parameters) in q.iter().zip(&self.parameters) {
            let [value, derivative, _] = charge_scale_derivatives::<false>(parameters, q);
            values.push(value);
            derivatives.push(derivative);
        }
        (values, derivatives)
    }

    pub(super) fn energy_potential(&self, q: &[Real]) -> (Array1<Real>, Array1<Real>) {
        let (values, derivatives) = self.charge_values(q);
        let n = values.len();
        let mut energies = Array1::zeros(n);
        let mut potential = Array1::zeros(n);
        for (i, row) in self.kernel.outer_iter().enumerate() {
            let sum: Real = row.iter().zip(&values).map(|(k, n)| k * n).sum();
            energies[i] = 0.5 * values[i] * sum;
            potential[i] = derivatives[i] * sum;
        }
        (energies, potential)
    }

    /// Exact tangent of the SCF potential in [`Self::energy_potential`].
    ///
    /// With `E = (1/2) n^T K n`, `n_i = a_i + b_i tanh(c_i q_i + d_i)`, the
    /// potential is `V_i = n'_i (K n)_i`, so along `dq`
    /// `dV_i = n''_i dq_i (K n)_i + n'_i (K (n' o dq))_i` with
    /// `n'' = -2 b c^2 sech^2(arg) tanh(arg)`.
    pub(super) fn potential_response(&self, q: &[Real], dq: &[Real]) -> Array1<Real> {
        assert_eq!(q.len(), self.parameters.len());
        assert_eq!(dq.len(), q.len());
        let n = q.len();
        let mut values = Vec::with_capacity(n);
        let mut first = Vec::with_capacity(n);
        let mut second = Vec::with_capacity(n);
        let mut dn = Vec::with_capacity(n);
        for ((&qi, &dqi), &params) in q.iter().zip(dq).zip(&self.parameters) {
            let [v, d1, d2] = charge_scale_derivatives::<true>(params, qi);
            values.push(v);
            first.push(d1);
            second.push(d2);
            dn.push(d1 * dqi);
        }
        let mut response = Array1::zeros(n);
        for (i, row) in self.kernel.outer_iter().enumerate() {
            let kn: Real = row.iter().zip(&values).map(|(k, v)| k * v).sum();
            let k_dn: Real = row.iter().zip(&dn).map(|(k, d)| k * d).sum();
            response[i] = second[i] * dq[i] * kn + first[i] * k_dn;
        }
        response
    }

    pub(super) fn atomic_c6_into(
        &self,
        q: &[Real],
        c6: &mut Array2<Real>,
        derivatives: Option<(&mut Array2<Real>, &mut Array2<Real>)>,
    ) {
        let (values, dq) = self.charge_values(q);
        let n = q.len();
        assert_eq!(c6.dim(), (n, n));
        for i in 0..n {
            for j in 0..n {
                c6[[i, j]] = self.c6[[i, j]] * values[i] * values[j];
            }
        }
        if let Some((dcn, dcq)) = derivatives {
            assert_eq!(dcn.dim(), (n, n));
            assert_eq!(dcq.dim(), (n, n));
            for i in 0..n {
                for j in 0..n {
                    dcn[[i, j]] = self.dc6dcn[[i, j]] * values[i] * values[j];
                    dcq[[i, j]] = self.c6[[i, j]] * dq[i] * values[j];
                }
            }
        }
    }

    pub(super) fn atomic_c6_response_into(
        &self,
        q: &[Real],
        dq: &[Real],
        c6_response: &mut Array2<Real>,
        dcn_response: &mut Array2<Real>,
    ) {
        assert_eq!(
            q.len(),
            dq.len(),
            "D4S-rev response requires matching charge length"
        );
        let (values, first) = self.charge_values(q);
        let n = q.len();
        assert_eq!(c6_response.dim(), (n, n));
        assert_eq!(dcn_response.dim(), (n, n));
        let dn: Vec<Real> = first
            .iter()
            .zip(dq.iter())
            .map(|(&di, &dqi)| di * dqi)
            .collect();
        for i in 0..n {
            for j in 0..n {
                let pair_factor = dn[i] * values[j] + values[i] * dn[j];
                c6_response[[i, j]] = self.c6[[i, j]] * pair_factor;
                dcn_response[[i, j]] = self.dc6dcn[[i, j]] * pair_factor;
            }
        }
    }

    pub(super) fn payload_bytes(&self) -> usize {
        8 * (self.kernel.len() + self.c6.len() + self.dc6dcn.len()) + 32 * self.parameters.len()
    }
}

/// Geometry-only scalar kernel, with the original image order and self-image rule.
fn pair_kernel(
    owner: &D4Dispersion,
    mol: &Structure,
    trans: &Array2<Real>,
    i: usize,
    j: usize,
    zi: usize,
    zj: usize,
) -> Real {
    let rrij = 3.0 * owner.model.r4r2()[zi] * owner.model.r4r2()[zj];
    let reference = rrij.sqrt();
    let cutoff2 = owner.cutoff.disp2 * owner.cutoff.disp2;
    let mut value = 0.0;
    for tr in 0..trans.ncols() {
        let dx = mol.positions[i].x - (mol.positions[j].x + trans[[0, tr]]);
        let dy = mol.positions[i].y - (mol.positions[j].y + trans[[1, tr]]);
        let dz = mol.positions[i].z - (mol.positions[j].z + trans[[2, tr]]);
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > cutoff2 || r2 < f64::EPSILON {
            continue;
        }
        let kernel = if let Some(p) = owner.screened_pair.as_ref() {
            curvature::screened_pair_kernel(r2.sqrt(), rrij, p, libm::erf)
        } else {
            let p = &owner.damping;
            let r0 = p.a1 * reference + p.a2;
            p.s6 / (r2.powi(3) + r0.powi(6)) + p.s8 * rrij / (r2.powi(4) + r0.powi(8))
        };
        // DFT-D4 dftd4_cutoff::smooth_cutoff. The same switched kernel owns
        // pair energy, charge potential, and CN response; radial response adds
        // the switch derivative in accumulate_two_body_derivatives.
        let switch = smooth_cutoff(r2.sqrt(), owner.cutoff.disp2, owner.cutoff_widths[0]).0;
        value -= kernel * switch;
    }
    value
}

impl DispersionCache {
    pub(super) fn ensure_rev_scf(&mut self, q: &[Real]) -> Result<bool> {
        if self.rev_factor.is_none() {
            return Ok(false);
        }
        if q.len() != self.cn.len() || q.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "D4S-rev needs finite atom charges".into(),
            ));
        }
        if !self.q_matches_cache(q) {
            self.invalidate_q_cache();
            self.cached_q = Some(q.to_vec());
        }
        if self.cached_scf_energy.is_none() || self.cached_scf_potential.is_none() {
            let (energies, potential) = self.rev_factor.as_ref().unwrap().energy_potential(q);
            self.cached_scf_energy = Some(energies.sum());
            self.cached_scf_potential = Some(potential);
        }
        Ok(true)
    }

    /// Reference-pair factors owned by the revised dispersion path.
    pub fn factorized_pair_payload_bytes(&self) -> usize {
        self.rev_factor
            .as_ref()
            .map_or(0, RevD4Factors::payload_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};

    fn close(a: &[Real], b: &[Real], label: &str) {
        assert_eq!(a.len(), b.len());
        for (k, (&a, &b)) in a.iter().zip(b).enumerate() {
            assert!(
                a.is_finite()
                    && b.is_finite()
                    && (a - b).abs() <= 3e-13 * (1.0 + a.abs().max(b.abs())),
                "{label} {k}: {a:e} vs {b:e}"
            );
        }
    }

    #[test]
    fn rev_factor_matches_dense_energy_potential_c6_and_derivatives() {
        let molecule = Structure::new(
            vec![
                Element::Carbon,
                Element::Oxygen,
                Element::Nitrogen,
                Element::Hydrogen,
                Element::Sulfur,
            ],
            vec![
                Point3::new(0.1, 0.2, 0.3),
                Point3::new(2.4, 0.4, 0.5),
                Point3::new(0.3, 2.7, 0.7),
                Point3::new(0.2, 0.6, 2.9),
                Point3::new(3.1, 2.3, 1.4),
            ],
        )
        .unwrap();
        for periodic in [false, true] {
            let structure = if periodic {
                molecule.clone().with_lattice(
                    Lattice::new(Matrix3::new(11.5, 0.6, 0.3, 0.0, 12.3, 0.8, 0.0, 0.0, 13.1)),
                    PeriodicBoundary::Bulk,
                )
            } else {
                molecule.clone()
            };
            let n = structure.natoms;
            let owner = D4Dispersion::from_gxtb(&structure);
            let mut cache = DispersionCache::new(0);
            owner.update(&structure, &mut cache).unwrap();
            let dcache = &mut cache;
            assert!(dcache.dispmat.is_none() && dcache.gwvec.is_none());
            let trans = dcache.disp_lattice_points.as_ref().unwrap();
            let m = owner.model.max_reference_count();
            let mut dense = Array4::zeros((m, n, m, n));
            fill_screened_dispersion_matrix(
                &structure,
                &owner.model,
                owner.screened_pair.as_ref().unwrap(),
                trans,
                owner.cutoff.disp2,
                &mut dense,
            );
            for cn in [dcache.cn.clone(), vec![1000.0; n]] {
                let factors = RevD4Factors::build(&owner, &structure, &cn, trans).unwrap();
                assert_eq!(factors.payload_bytes(), 24 * n * n + 32 * n);
                for q in [vec![0.0; n], vec![-0.7, 0.3, 0.2, 0.1, 0.1]] {
                    let mut w = Array3::zeros((m, n, n));
                    let mut dw = Array3::zeros((m, n, n));
                    let mut dq = Array3::zeros((m, n, n));
                    owner.model.fill_reference_weights(
                        &structure,
                        &cn,
                        &q,
                        &mut w,
                        Some(&mut dw),
                        Some(&mut dq),
                    );
                    let mut refc6 = Array2::zeros((n, n));
                    let mut refcn = Array2::zeros((n, n));
                    let mut refq = Array2::zeros((n, n));
                    owner.model.fill_atomic_c6(
                        &structure,
                        &w,
                        Some(&dw),
                        Some(&dq),
                        &mut refc6,
                        Some(&mut refcn),
                        Some(&mut refq),
                    );
                    let mut c6 = Array2::zeros((n, n));
                    let mut dcn = Array2::zeros((n, n));
                    let mut dcq = Array2::zeros((n, n));
                    factors.atomic_c6_into(&q, &mut c6, Some((&mut dcn, &mut dcq)));
                    close(c6.as_slice().unwrap(), refc6.as_slice().unwrap(), "C6");
                    close(
                        dcn.as_slice().unwrap(),
                        refcn.as_slice().unwrap(),
                        "dC6/dCN",
                    );
                    close(dcq.as_slice().unwrap(), refq.as_slice().unwrap(), "dC6/dq");
                    let mut expected_e = vec![0.0; n];
                    let mut expected_v = vec![0.0; n];
                    for i in 0..n {
                        for j in 0..n {
                            for a in 0..m {
                                for b in 0..m {
                                    let term = dense[[a, i, b, j]] * w[[b, j, i]];
                                    expected_e[i] += 0.5 * term * w[[a, i, j]];
                                    expected_v[i] += term * dq[[a, i, j]];
                                }
                            }
                        }
                    }
                    let (energy, potential) = factors.energy_potential(&q);
                    assert!(energy.sum().abs() > 1e-8);
                    close(energy.as_slice().unwrap(), &expected_e, "atom energy");
                    close(potential.as_slice().unwrap(), &expected_v, "potential");
                    for i in 0..n {
                        let mut qp = q.clone();
                        let mut qm = q.clone();
                        let step = 1e-5;
                        qp[i] += step;
                        qm[i] -= step;
                        let fd = (factors.energy_potential(&qp).0.sum()
                            - factors.energy_potential(&qm).0.sum())
                            / (2.0 * step);
                        assert!(
                            (fd - potential[i]).abs() < 1e-9,
                            "charge finite difference {i}: {fd:e} vs {:e}",
                            potential[i]
                        );
                    }
                }
            }
            let q = vec![-0.7, 0.3, 0.2, 0.1, 0.1];
            assert!(dcache.ensure_rev_scf(&q).unwrap());
            let e = dcache.cached_scf_energy.unwrap();
            assert!(dcache.ensure_rev_scf(&q).unwrap());
            assert_eq!(dcache.cached_scf_energy.unwrap(), e);
            dcache.ensure_q_state(&owner.model, &structure, &q);
            assert!(
                dcache.dispmat.is_none()
                    && dcache.gwvec.is_none()
                    && dcache.dgwdq.is_none()
                    && dcache.cached_gwdcn.is_none()
            );
            assert!(dcache.cached_gradient_state_valid);
            assert!(dcache.ensure_rev_scf(&[Real::NAN; 5]).is_err());
            assert!(dcache.ensure_rev_scf(&[0.0; 4]).is_err());
            dcache.ensure_rev_scf(&[0.0; 5]).unwrap();
            assert!(!dcache.cached_gradient_state_valid);
            println!(
                "MEMORY345 phase=5b nat={n} mref={m} periodic={periodic} factor_bytes={}",
                dcache.factorized_pair_payload_bytes()
            );
        }
    }
}
