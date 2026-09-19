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

impl RevD4Factors {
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
        let m = model.max_reference_count();
        let u = model.unique_vec.len();
        let count = n
            .checked_mul(u)
            .and_then(|x| x.checked_mul(m))
            .ok_or_else(|| Error::InvalidInput("D4S-rev compact weight extent overflow".into()))?;
        let mut weights = vec![0.0; count];
        let mut derivatives = vec![0.0; count];
        let mut parameters = Vec::with_capacity(n);
        for i in 0..n {
            let z = species[i];
            let nr = model.ref_count[z];
            let [a, b, c, d] = model.tanh_params[z];
            parameters.push([a, b, c, d]);
            let max_cn = (0..nr).map(|r| model.cn[r][z]).fold(0.0, Real::max);
            for partner in 0..u {
                let mut norm = 0.0;
                let mut dnorm = 0.0;
                for r in 0..nr {
                    for k in 1..=model.ngw[z][r] {
                        let wf = k as Real * model.wf[z][partner];
                        let w = weight_cn(wf, cn[i], model.cn[r][z]);
                        norm += w;
                        dnorm += 2.0 * wf * (model.cn[r][z] - cn[i]) * w;
                    }
                }
                norm = 1.0 / norm;
                for r in 0..nr {
                    let mut expw = 0.0;
                    let mut expd = 0.0;
                    for k in 1..=model.ngw[z][r] {
                        let wf = k as Real * model.wf[z][partner];
                        let w = weight_cn(wf, cn[i], model.cn[r][z]);
                        expw += w;
                        expd += 2.0 * wf * (model.cn[r][z] - cn[i]) * w;
                    }
                    let mut w = if nr == 1 { 1.0 } else { expw * norm };
                    let mut dw = if nr == 1 {
                        0.0
                    } else {
                        norm * (expd - expw * dnorm * norm)
                    };
                    // Retain the released high-CN limit when Gaussian weights underflow.
                    if !w.is_finite() {
                        w = if (max_cn - model.cn[r][z]).abs() < 1e-12 {
                            1.0
                        } else {
                            0.0
                        };
                    }
                    if !dw.is_finite() {
                        dw = 0.0;
                    }
                    let denominator = a + b * (c * model.q[r][z] + d).tanh();
                    if !denominator.is_finite() || denominator == 0.0 {
                        return Err(Error::Numerical(
                            "singular D4S-rev reference charge scale".into(),
                        ));
                    }
                    let offset = (i * u + partner) * m + r;
                    weights[offset] = w / denominator;
                    derivatives[offset] = dw / denominator;
                }
            }
        }
        let mut c6 = Array2::zeros((n, n));
        let mut dc6dcn = Array2::zeros((n, n));
        let mut kernel = Array2::zeros((n, n));
        for i in 0..n {
            let zi = species[i];
            for j in 0..=i {
                let zj = species[j];
                let wi = &weights[(i * u + zj) * m..(i * u + zj + 1) * m];
                let wj = &weights[(j * u + zi) * m..(j * u + zi + 1) * m];
                let di = &derivatives[(i * u + zj) * m..(i * u + zj + 1) * m];
                let dj = &derivatives[(j * u + zi) * m..(j * u + zi + 1) * m];
                let (mut value, mut deriv_i, mut deriv_j) = (0.0, 0.0, 0.0);
                for r in 0..model.ref_count[zi] {
                    for t in 0..model.ref_count[zj] {
                        let reference = model.reference_c6(zi, zj, r, t);
                        value += wi[r] * wj[t] * reference;
                        deriv_i += di[r] * wj[t] * reference;
                        deriv_j += wi[r] * dj[t] * reference;
                    }
                }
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
            parameters,
        })
    }

    pub(super) fn charge_values(&self, q: &[Real]) -> (Vec<Real>, Vec<Real>) {
        assert_eq!(q.len(), self.parameters.len());
        let mut values = Vec::with_capacity(q.len());
        let mut derivatives = Vec::with_capacity(q.len());
        for (&q, &[a, b, c, d]) in q.iter().zip(&self.parameters) {
            let arg = c * q + d;
            values.push(a + b * arg.tanh());
            let sech = 1.0 / arg.cosh();
            derivatives.push(b * c * sech * sech);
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
        if let Some(p) = owner.screened_pair.as_ref() {
            let distance = r2.sqrt();
            let shift = p.a1 * reference + p.a2;
            let screen = 0.5 * (1.0 + libm::erf(-p.beta * (distance - p.rs * reference)));
            let r = distance + shift * screen;
            let inverse2 = 1.0 / (r * r);
            let inverse6 = inverse2 * inverse2 * inverse2;
            value -= p.s6 * inverse6 + p.s8 * rrij * (inverse6 * inverse2);
        } else {
            let p = &owner.damping;
            let r0 = p.a1 * reference + p.a2;
            value -= p.s6 / (r2.powi(3) + r0.powi(6)) + p.s8 * rrij / (r2.powi(4) + r0.powi(8));
        }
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
            let mut cache = ContainerCache::new();
            owner.update(&structure, &mut cache).unwrap();
            let dcache = owner.require_cache(&mut cache).unwrap();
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
                "MEMORY345 {}",
                serde_json::json!({"phase":"5b","nat":n,"mref":m,"periodic":periodic,
                "baseline_scf_pair_bytes":8*(m*m+3*m)*n*n,"factor_bytes":dcache.factorized_pair_payload_bytes(),"parity":true})
            );
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "opt-in isolated phase-5 allocation measurement"]
fn memory345_phase5b_dispersion() {
    use mctc::io::Element;
    use nalgebra::Point3;
    let n = crate::test_memory::dimension();
    let dense = std::env::var("TB_MEMORY_LAYOUT").is_ok_and(|x| x == "dense");
    let structure = Structure::new(
        (0..n)
            .map(|i| {
                [
                    Element::Carbon,
                    Element::Hydrogen,
                    Element::Nitrogen,
                    Element::Oxygen,
                    Element::Sulfur,
                ][i % 5]
            })
            .collect(),
        (0..n)
            .map(|i| {
                Point3::new(
                    (i % 16) as Real * 3.7,
                    (i / 16 % 16) as Real * 3.7,
                    (i / 256) as Real * 3.7,
                )
            })
            .collect(),
    )
    .unwrap();
    let owner = D4Dispersion::from_gxtb(&structure);
    let cn = vec![1.7; n];
    let q: Vec<_> = (0..n).map(|i| (i % 7) as Real * 0.05 - 0.15).collect();
    let trans = Array2::zeros((3, 1));
    let m = owner.model.max_reference_count();
    let started = std::time::Instant::now();
    let (stats, (payload, energy)) = crate::test_memory::measure(8 * n * n, || {
        if dense {
            let mut matrix = Array4::zeros((m, n, m, n));
            fill_screened_dispersion_matrix(
                &structure,
                &owner.model,
                owner.screened_pair.as_ref().unwrap(),
                &trans,
                owner.cutoff.disp2,
                &mut matrix,
            );
            let mut weights = Array3::zeros((m, n, n));
            let mut dw = Array3::zeros((m, n, n));
            let mut dq = Array3::zeros((m, n, n));
            owner.model.fill_reference_weights(
                &structure,
                &cn,
                &q,
                &mut weights,
                Some(&mut dw),
                Some(&mut dq),
            );
            let mut energy = 0.0;
            for i in 0..n {
                for j in 0..n {
                    for a in 0..m {
                        for b in 0..m {
                            energy += 0.5
                                * matrix[[a, i, b, j]]
                                * weights[[a, i, j]]
                                * weights[[b, j, i]];
                        }
                    }
                }
            }
            let payload = 8 * (matrix.len() + weights.len() + dw.len() + dq.len());
            std::hint::black_box((&matrix, &weights, &dw, &dq));
            (payload, energy)
        } else {
            let factors = RevD4Factors::build(&owner, &structure, &cn, &trans).unwrap();
            let energy = factors.energy_potential(&q).0.sum();
            let payload = factors.payload_bytes();
            std::hint::black_box(&factors);
            (payload, energy)
        }
    });
    assert!(energy.is_finite() && energy.abs() > 1e-8);
    println!(
        "MEMORY345 {}",
        serde_json::json!({"phase":"5b","n":n,"mref":m,"dense":dense,
        "payload_bytes":payload,"peak_delta_bytes":stats.peak_delta,"allocated_bytes":stats.allocated,
        "energy":energy,"elapsed_s":started.elapsed().as_secs_f64()})
    );
}
