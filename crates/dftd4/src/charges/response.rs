//! Contract EEQ charge derivatives without constructing the charge Jacobian.
//! Coulomb derivatives follow multicharge/model/eeq.f90, get_damat_0d/3d.

use super::*;
use nalgebra::{linalg::LU, Dyn, Matrix3};
use std::{
    f64::consts::PI,
    sync::{Arc, OnceLock},
};

/// Reusable constrained EEQ solve in atomic units.
pub struct Eeq2019State {
    structure: Structure,
    factor: Factor,
    solution: DVector<f64>,
    coordination: Vec<f64>,
    cn_derivs: EeqCnDerivs,
    ewald: Option<periodic::Ewald>,
}

enum Factor {
    Direct(LU<f64, Dyn, Dyn>),
    Projected(super::projected::ProjectedCg),
    Cholesky(super::schur::ConstrainedCholesky),
    MatrixFreeBulk {
        diag_shift: Vec<f64>,
        diag: Vec<f64>,
        lazy_lu: OnceLock<Option<LU<f64, Dyn, Dyn>>>,
    },
}

#[derive(Clone, Copy)]
enum Method {
    Direct,
    Projected,
    Cholesky,
    AutoBulk,
}

/// Derivatives of an energy whose charge potential was supplied to the solve.
pub struct EeqChargeResponse {
    /// Cartesian energy gradient in Hartree/Bohr.
    pub gradient: Vec<Vector3<f64>>,
    /// Homogeneous deformation derivative in Hartree, before division by volume.
    pub virial: Matrix3<f64>,
}

impl Eeq2019State {
    /// Factor the symmetric, charge-constrained system once.
    pub fn new(structure: &Structure, total_charge: f64) -> Option<Self> {
        Self::new_with_ewald_cache(structure, total_charge, &mut None)
    }

    /// Factor the symmetric, charge-constrained system once, reusing a cached
    /// 3D Ewald lattice setup when the cell and maximum EEQ radius match.
    pub(crate) fn new_with_ewald_cache(
        structure: &Structure,
        total_charge: f64,
        cache: &mut Option<Arc<periodic::EwaldLatticeCache>>,
    ) -> Option<Self> {
        Self::create(structure, total_charge, Method::Direct, cache, None, true)
    }

    /// Solve the constrained EEQ system with optional warm-start charges and virial
    /// control. For bulk systems with `prev_charges.is_some() || nat >= 48`, uses
    /// matrix-free Jacobi-preconditioned Projected CG (skipping the dense reciprocal
    /// Gram matrix and `O(N^3)` LU), falling back transparently to dense LU if needed.
    #[allow(dead_code)]
    pub(crate) fn new_with_ewald_cache_and_hint(
        structure: &Structure,
        total_charge: f64,
        cache: &mut Option<Arc<periodic::EwaldLatticeCache>>,
        prev_charges: Option<&[f64]>,
        need_virial: bool,
    ) -> Option<Self> {
        Self::create(
            structure,
            total_charge,
            Method::AutoBulk,
            cache,
            prev_charges,
            need_virial,
        )
    }

    /// Optional f64 projected-CG solve of the constrained charge system.
    /// Nonpositive constrained curvature or failed convergence returns None.
    pub fn new_projected(structure: &Structure, total_charge: f64) -> Option<Self> {
        Self::create(
            structure,
            total_charge,
            Method::Projected,
            &mut None,
            None,
            true,
        )
    }

    /// Explicit positive-definite Schur-complement solve. Returns None if the
    /// charge Hessian is not SPD; the caller may choose the LU implementation.
    pub fn new_cholesky(structure: &Structure, total_charge: f64) -> Option<Self> {
        Self::create(
            structure,
            total_charge,
            Method::Cholesky,
            &mut None,
            None,
            true,
        )
    }

    fn create(
        structure: &Structure,
        total_charge: f64,
        method: Method,
        cache: &mut Option<Arc<periodic::EwaldLatticeCache>>,
        prev_charges: Option<&[f64]>,
        need_virial: bool,
    ) -> Option<Self> {
        if structure.natoms == 0
            || structure.elements.len() != structure.natoms
            || structure.positions.len() != structure.natoms
            || !total_charge.is_finite()
            || structure
                .elements
                .iter()
                .any(|e| e.atomic_number() as usize >= EEQ_CHI.len())
            || structure
                .positions
                .iter()
                .any(|p| p.coords.iter().any(|x| !x.is_finite()))
        {
            return None;
        }
        let structure = structure.central_cell_canonicalized().ok()?;
        let nat = structure.natoms;
        let (ewald, new_cache) = if structure.periodic == PeriodicBoundary::Bulk {
            let cell = structure.lattice.as_ref()?.vectors;
            let (radii, widest_radius) = periodic::eeq_radii(&structure);
            let (entry, built) = match cache.as_ref() {
                Some(existing) if existing.matches_lattice_and_radius(&cell, widest_radius) => {
                    (Arc::clone(existing), None)
                }
                _ => {
                    let built = Arc::new(periodic::EwaldLatticeCache::from_lattice(
                        cell,
                        widest_radius,
                    )?);
                    (Arc::clone(&built), Some(built))
                }
            };
            (
                Some(periodic::Ewald::from_cache_with_options(
                    &structure,
                    &entry,
                    radii,
                    need_virial,
                )?),
                built,
            )
        } else {
            (None, None)
        };
        let (coordination, cn_derivs) =
            eeq_coordination_numbers_with_derivs(&structure, need_virial)?;

        let try_matrix_free = matches!(method, Method::AutoBulk)
            && structure.periodic == PeriodicBoundary::Bulk
            && nat >= 24
            && (prev_charges.is_some() || nat >= 48);

        let solved_matrix_free = if try_matrix_free {
            let ewald_ref = ewald.as_ref()?;
            let self_shift = 2.0 * ewald_ref.alpha / PI.sqrt();
            let mut rhs_atomic = Vec::with_capacity(nat);
            let mut diag_shift = Vec::with_capacity(nat);
            for i in 0..nat {
                let zi = structure.elements[i].atomic_number();
                let chi_i = get_eeq_chi(zi);
                let eta_i = get_eeq_eta(zi);
                let rad_i = ewald_ref.radii[i];
                let kcnchi_i = get_eeq_kcnchi(zi);
                let cni = coordination[i];
                rhs_atomic.push(-chi_i + kcnchi_i * cni / (cni + EEQ_REG).sqrt());
                diag_shift.push(eta_i + SQRT_2_OVER_PI / rad_i - self_shift);
            }
            let diag = ewald_ref.coulomb_diagonal(&diag_shift);
            super::projected::solve_projected_cg_operator(
                nat,
                &diag,
                |v, out| ewald_ref.apply_coulomb_matvec(&diag_shift, v, out),
                &rhs_atomic,
                total_charge,
                prev_charges,
            )
            .map(|(q, lambda)| {
                let mut solution = DVector::zeros(nat + 1);
                solution.as_mut_slice()[..nat].copy_from_slice(&q);
                solution[nat] = lambda;
                (
                    Factor::MatrixFreeBulk {
                        diag_shift,
                        diag,
                        lazy_lu: OnceLock::new(),
                    },
                    solution,
                )
            })
        } else {
            None
        };

        let (factor, solution) = if let Some(res) = solved_matrix_free {
            res
        } else {
            let (matrix, rhs) =
                eeq2019_system_from_cn(&structure, total_charge, ewald.as_ref(), &coordination)?;
            match method {
                Method::Projected => {
                    let cg = super::projected::ProjectedCg {
                        a: matrix,
                        iterations: 4 * nat.max(16),
                        tolerance: 5e-11,
                    };
                    let solution = cg.solve(&rhs, total_charge)?;
                    (Factor::Projected(cg), solution)
                }
                Method::Cholesky => {
                    let ch = super::schur::ConstrainedCholesky::factor(&matrix)?;
                    let solution = ch.solve(&rhs, total_charge)?;
                    (Factor::Cholesky(ch), solution)
                }
                Method::Direct | Method::AutoBulk => {
                    let lu = matrix.lu();
                    let solution = lu.solve(&rhs)?;
                    (Factor::Direct(lu), solution)
                }
            }
        };

        if solution.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let q = &solution.as_slice()[..nat];
        if (q.iter().sum::<f64>() - total_charge).abs()
            > 1.0e-9 * (1.0 + q.iter().map(|x| x.abs()).sum::<f64>())
        {
            return None;
        }
        if let Some(built) = new_cache {
            *cache = Some(built);
        }
        Some(Self {
            structure,
            factor,
            solution,
            coordination,
            cn_derivs,
            ewald,
        })
    }

    fn get_or_init_lazy_lu<'a>(
        &self,
        lazy_lu: &'a OnceLock<Option<LU<f64, Dyn, Dyn>>>,
    ) -> Option<&'a LU<f64, Dyn, Dyn>> {
        lazy_lu
            .get_or_init(|| {
                let (matrix, _) = eeq2019_system_from_cn(
                    &self.structure,
                    0.0,
                    self.ewald.as_ref(),
                    &self.coordination,
                )?;
                Some(matrix.lu())
            })
            .as_ref()
    }

    /// Logical bytes in the retained dense factor/operator, excluding vectors.
    pub fn factor_storage_bytes(&self) -> u64 {
        match &self.factor {
            Factor::Cholesky(ch) => ch.storage_bytes(),
            Factor::MatrixFreeBulk {
                diag_shift,
                diag,
                lazy_lu,
            } => {
                if lazy_lu.get().and_then(|lu| lu.as_ref()).is_some() {
                    let n = self.structure.natoms as u64 + 1;
                    8 * n * n
                } else {
                    8 * (diag_shift.len() + diag.len()) as u64
                }
            }
            _ => {
                let n = self.structure.natoms as u64 + 1;
                8 * n * n
            }
        }
    }

    /// Atomic charges in electron units. The constraint multiplier is excluded.
    pub fn charges(&self) -> &[f64] {
        &self.solution.as_slice()[..self.structure.natoms]
    }

    pub(crate) fn ewald_ref(&self) -> Option<&periodic::Ewald> {
        self.ewald.as_ref()
    }

    #[allow(dead_code)]
    pub(crate) fn coordination(&self) -> &[f64] {
        &self.coordination
    }

    pub(crate) fn structure(&self) -> &Structure {
        &self.structure
    }

    fn solve_zero_sum_with_hint(
        &self,
        rhs_atomic: &[f64],
        initial_guess: Option<&[f64]>,
    ) -> Option<Vec<f64>> {
        let nat = self.structure.natoms;
        if rhs_atomic.len() != nat || rhs_atomic.iter().any(|value| !value.is_finite()) {
            return None;
        }
        match &self.factor {
            Factor::Direct(lu) => {
                let mut rhs = DVector::zeros(nat + 1);
                rhs.as_mut_slice()[..nat].copy_from_slice(rhs_atomic);
                if !lu.solve_mut(&mut rhs) || rhs.iter().any(|value| !value.is_finite()) {
                    return None;
                }
                Some(rhs.as_slice()[..nat].to_vec())
            }
            Factor::Projected(cg) => {
                let mut rhs = DVector::zeros(nat + 1);
                rhs.as_mut_slice()[..nat].copy_from_slice(rhs_atomic);
                let solved = cg.solve(&rhs, 0.0)?;
                if solved.iter().any(|value| !value.is_finite()) {
                    return None;
                }
                Some(solved.as_slice()[..nat].to_vec())
            }
            Factor::Cholesky(ch) => {
                let mut rhs = DVector::zeros(nat + 1);
                rhs.as_mut_slice()[..nat].copy_from_slice(rhs_atomic);
                let solved = ch.solve(&rhs, 0.0)?;
                if solved.iter().any(|value| !value.is_finite()) {
                    return None;
                }
                Some(solved.as_slice()[..nat].to_vec())
            }
            Factor::MatrixFreeBulk {
                diag_shift,
                diag,
                lazy_lu,
            } => {
                let ewald = self.ewald.as_ref()?;
                if let Some((z, lambda)) = super::projected::solve_projected_cg_operator(
                    nat,
                    diag,
                    |v, out| ewald.apply_coulomb_matvec(diag_shift, v, out),
                    rhs_atomic,
                    0.0,
                    initial_guess,
                ) {
                    if lambda.is_finite() && z.iter().all(|v| v.is_finite()) {
                        return Some(z);
                    }
                }
                let lu = self.get_or_init_lazy_lu(lazy_lu)?;
                let mut rhs = DVector::zeros(nat + 1);
                rhs.as_mut_slice()[..nat].copy_from_slice(rhs_atomic);
                if !lu.solve_mut(&mut rhs) || rhs.iter().any(|value| !value.is_finite()) {
                    return None;
                }
                Some(rhs.as_slice()[..nat].to_vec())
            }
        }
    }

    pub(crate) fn solve_zero_sum(&self, rhs_atomic: &[f64]) -> Option<Vec<f64>> {
        self.solve_zero_sum_with_hint(rhs_atomic, None)
    }

    pub(crate) fn solve_zero_sum_batch(&self, rhs_atomic: &DMatrix<f64>) -> Option<DMatrix<f64>> {
        let nat = self.structure.natoms;
        if rhs_atomic.nrows() != nat || rhs_atomic.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let ncols = rhs_atomic.ncols();
        if ncols == 0 {
            return Some(DMatrix::zeros(nat, 0));
        }
        match &self.factor {
            Factor::Direct(lu) => {
                let mut rhs = DMatrix::zeros(nat + 1, ncols);
                rhs.rows_mut(0, nat).copy_from(rhs_atomic);
                if !lu.solve_mut(&mut rhs) {
                    return None;
                }
                if rhs.iter().any(|value| !value.is_finite()) {
                    return None;
                }
                Some(rhs.rows(0, nat).into_owned())
            }
            Factor::Cholesky(ch) => ch.solve_zero_sum_batch_atomic(rhs_atomic),
            Factor::Projected(cg) => {
                let mut out = DMatrix::zeros(nat, ncols);
                let mut col_rhs = DVector::zeros(nat + 1);
                for col in 0..ncols {
                    for i in 0..nat {
                        col_rhs[i] = rhs_atomic[(i, col)];
                    }
                    col_rhs[nat] = 0.0;
                    let solved = cg.solve(&col_rhs, 0.0)?;
                    if solved.iter().any(|value| !value.is_finite()) {
                        return None;
                    }
                    for i in 0..nat {
                        out[(i, col)] = solved[i];
                    }
                }
                Some(out)
            }
            Factor::MatrixFreeBulk {
                diag_shift,
                diag,
                lazy_lu,
            } => {
                if ncols < 8 && lazy_lu.get().is_none() {
                    let ewald = self.ewald.as_ref()?;
                    let mut out = DMatrix::zeros(nat, ncols);
                    let mut col_rhs = vec![0.0; nat];
                    let mut all_ok = true;
                    for col in 0..ncols {
                        for i in 0..nat {
                            col_rhs[i] = rhs_atomic[(i, col)];
                        }
                        if let Some((z, lambda)) = super::projected::solve_projected_cg_operator(
                            nat,
                            diag,
                            |v, out_v| ewald.apply_coulomb_matvec(diag_shift, v, out_v),
                            &col_rhs,
                            0.0,
                            None,
                        ) {
                            if lambda.is_finite() && z.iter().all(|v| v.is_finite()) {
                                for i in 0..nat {
                                    out[(i, col)] = z[i];
                                }
                                continue;
                            }
                        }
                        all_ok = false;
                        break;
                    }
                    if all_ok {
                        return Some(out);
                    }
                }
                let lu = self.get_or_init_lazy_lu(lazy_lu)?;
                let mut rhs = DMatrix::zeros(nat + 1, ncols);
                rhs.rows_mut(0, nat).copy_from(rhs_atomic);
                if !lu.solve_mut(&mut rhs) || rhs.iter().any(|value| !value.is_finite()) {
                    return None;
                }
                Some(rhs.rows(0, nat).into_owned())
            }
        }
    }

    /// Contract dE/dq with charge responses at fixed total charge.
    ///
    /// For A x = b and A z = [dE/dq, 0], dE = zᵀ(db − dA x).
    /// One adjoint solve replaces 6N displaced solves.
    pub fn contract_response(&self, potential: &[f64]) -> Option<EeqChargeResponse> {
        let (gradient, virial, _adjoint) =
            self.contract_response_with_options(potential, true, None)?;
        Some(EeqChargeResponse { gradient, virial })
    }

    /// Contract dE/dq with charge responses, optionally skipping virial accumulation
    /// and warm-starting the matrix-free adjoint solve with `prev_adjoint`.
    /// Returns `(gradient, virial, adjoint_atomic)`.
    pub(crate) fn contract_response_with_options(
        &self,
        potential: &[f64],
        need_virial: bool,
        prev_adjoint: Option<&[f64]>,
    ) -> Option<(Vec<Vector3<f64>>, Matrix3<f64>, Vec<f64>)> {
        let nat = self.structure.natoms;
        let adjoint = self.solve_zero_sum_with_hint(potential, prev_adjoint)?;
        let mut gradient = vec![Vector3::zeros(); nat];
        let mut virial = Matrix3::zeros();

        self.coordination_response(&adjoint, need_virial, &mut gradient, &mut virial)?;

        if self.structure.periodic == PeriodicBoundary::Bulk {
            self.ewald
                .as_ref()?
                .contract_coulomb_derivatives_with_virial(
                    self.charges(),
                    &adjoint,
                    need_virial,
                    &mut gradient,
                    &mut virial,
                )?;
        } else {
            for i in 0..nat {
                for j in 0..i {
                    let vector = self.structure.positions[j] - self.structure.positions[i];
                    let radius = vector.norm();
                    if radius < 1e-10 {
                        continue;
                    }
                    let ri = get_eeq_rad(self.structure.elements[i].atomic_number());
                    let rj = get_eeq_rad(self.structure.elements[j].atomic_number());
                    let gamma = 1.0 / (ri * ri + rj * rj).sqrt();
                    let slope = (2.0 * gamma / PI.sqrt() * (-(gamma * radius).powi(2)).exp()
                        - libm::erf(gamma * radius) / radius)
                        / radius.powi(2);
                    let weight = -(adjoint[i] * self.solution[j] + adjoint[j] * self.solution[i]);
                    let g = weight * slope * vector;
                    gradient[j] += g;
                    gradient[i] -= g;
                    if need_virial {
                        virial += g * vector.transpose();
                    }
                }
            }
        }
        Some((gradient, virial, adjoint))
    }

    fn coordination_response(
        &self,
        adjoint: &[f64],
        need_virial: bool,
        gradient: &mut [Vector3<f64>],
        virial: &mut Matrix3<f64>,
    ) -> Option<()> {
        let structure = &self.structure;
        let cap_limit = EEQ_CN_MAX.exp().ln_1p();
        let weights: Vec<f64> = self
            .coordination
            .iter()
            .enumerate()
            .map(|(i, &cn)| {
                // The cap derivative is 1 − exp(CN − log(1 + exp(CNmax))).
                let cap_slope = -(cn - cap_limit).exp_m1();
                adjoint[i]
                    * get_eeq_kcnchi(structure.elements[i].atomic_number())
                    * (0.5 * cn + EEQ_REG)
                    / (cn + EEQ_REG).powf(1.5)
                    * cap_slope
            })
            .collect();

        let recomputed;
        let pairs = if !need_virial || self.cn_derivs.has_virial {
            &self.cn_derivs.pairs
        } else {
            let (_, derivs) = eeq_coordination_numbers_with_derivs(structure, true)?;
            recomputed = derivs.pairs;
            &recomputed
        };

        let mut v_acc = [0.0_f64; 6];
        for pair in pairs {
            let weight = weights[pair.i]
                + if pair.i == pair.j {
                    0.0
                } else {
                    weights[pair.j]
                };
            if pair.i != pair.j {
                let gx = weight * pair.grad[0];
                let gy = weight * pair.grad[1];
                let gz = weight * pair.grad[2];
                gradient[pair.i].x += gx;
                gradient[pair.i].y += gy;
                gradient[pair.i].z += gz;
                gradient[pair.j].x -= gx;
                gradient[pair.j].y -= gy;
                gradient[pair.j].z -= gz;
            }
            if need_virial {
                if let Some(dv) = pair.virial {
                    for m in 0..6 {
                        v_acc[m] += weight * dv[m];
                    }
                }
            }
        }
        if need_virial {
            virial[(0, 0)] += v_acc[0];
            virial[(0, 1)] += v_acc[1];
            virial[(1, 0)] += v_acc[1];
            virial[(0, 2)] += v_acc[2];
            virial[(2, 0)] += v_acc[2];
            virial[(1, 1)] += v_acc[3];
            virial[(1, 2)] += v_acc[4];
            virial[(2, 1)] += v_acc[4];
            virial[(2, 2)] += v_acc[5];
        }
        Some(())
    }
}
