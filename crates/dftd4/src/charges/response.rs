//! Contract EEQ charge derivatives without constructing the charge Jacobian.
//! Coulomb derivatives follow multicharge/model/eeq.f90, get_damat_0d/3d.

use super::*;
use nalgebra::{linalg::LU, Dyn, Matrix3};
use std::f64::consts::PI;

/// Reusable constrained EEQ solve in atomic units.
pub struct Eeq2019State {
    structure: Structure,
    factor: Factor,
    solution: DVector<f64>,
    coordination: Vec<f64>,
    ewald: Option<periodic::Ewald>,
}

enum Factor {
    Direct(LU<f64, Dyn, Dyn>),
    Projected(super::projected::ProjectedCg),
    Cholesky(super::schur::ConstrainedCholesky),
}
#[derive(Clone, Copy)]
enum Method {
    Direct,
    Projected,
    Cholesky,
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
        Self::create(structure, total_charge, Method::Direct)
    }
    /// Optional f64 projected-CG solve of the constrained charge system.
    /// Nonpositive constrained curvature or failed convergence returns None.
    pub fn new_projected(structure: &Structure, total_charge: f64) -> Option<Self> {
        Self::create(structure, total_charge, Method::Projected)
    }
    /// Explicit positive-definite Schur-complement solve. Returns None if the
    /// charge Hessian is not SPD; the caller may choose the LU implementation.
    pub fn new_cholesky(structure: &Structure, total_charge: f64) -> Option<Self> {
        Self::create(structure, total_charge, Method::Cholesky)
    }
    fn create(structure: &Structure, total_charge: f64, method: Method) -> Option<Self> {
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
        let ewald = if structure.periodic == PeriodicBoundary::Bulk {
            Some(periodic::ewald(&structure)?)
        } else {
            None
        };
        let (matrix, rhs, coordination) = eeq2019_system(&structure, total_charge, ewald.as_ref())?;
        let (factor, solution) = match method {
            Method::Projected => {
                let cg = super::projected::ProjectedCg {
                    a: matrix,
                    iterations: 4 * structure.natoms.max(16),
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
            Method::Direct => {
                let lu = matrix.lu();
                let solution = lu.solve(&rhs)?;
                (Factor::Direct(lu), solution)
            }
        };
        if solution.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let q = &solution.as_slice()[..structure.natoms];
        if (q.iter().sum::<f64>() - total_charge).abs()
            > 1.0e-9 * (1.0 + q.iter().map(|x| x.abs()).sum::<f64>())
        {
            return None;
        }
        Some(Self {
            structure,
            factor,
            solution,
            coordination,
            ewald,
        })
    }

    /// Logical bytes in the retained dense factor/operator, excluding vectors.
    pub fn factor_storage_bytes(&self) -> u64 {
        match &self.factor {
            Factor::Cholesky(ch) => ch.storage_bytes(),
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

    pub(crate) fn solve_zero_sum(&self, rhs_atomic: &[f64]) -> Option<Vec<f64>> {
        let nat = self.structure.natoms;
        if rhs_atomic.len() != nat || rhs_atomic.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let mut rhs = DVector::zeros(nat + 1);
        rhs.as_mut_slice()[..nat].copy_from_slice(rhs_atomic);
        let solved = match &self.factor {
            Factor::Direct(lu) => {
                if !lu.solve_mut(&mut rhs) {
                    return None;
                }
                rhs
            }
            Factor::Projected(cg) => cg.solve(&rhs, 0.0)?,
            Factor::Cholesky(ch) => ch.solve(&rhs, 0.0)?,
        };
        if solved.iter().any(|value| !value.is_finite()) {
            return None;
        }
        Some(solved.as_slice()[..nat].to_vec())
    }

    /// Contract dE/dq with charge responses at fixed total charge.
    ///
    /// For A x = b and A z = [dE/dq, 0], dE = zᵀ(db − dA x).
    /// One adjoint solve replaces 6N displaced solves.
    pub fn contract_response(&self, potential: &[f64]) -> Option<EeqChargeResponse> {
        let nat = self.structure.natoms;
        if potential.len() != nat || potential.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let mut rhs = DVector::zeros(nat + 1);
        rhs.as_mut_slice()[..nat].copy_from_slice(potential);
        let adjoint = match &self.factor {
            Factor::Direct(lu) => {
                if !lu.solve_mut(&mut rhs) {
                    return None;
                }
                rhs
            }
            Factor::Projected(cg) => cg.solve(&rhs, 0.0)?,
            Factor::Cholesky(ch) => ch.solve(&rhs, 0.0)?,
        };
        if adjoint.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let mut response = EeqChargeResponse {
            gradient: vec![Vector3::zeros(); nat],
            virial: Matrix3::zeros(),
        };
        self.coordination_response(&adjoint, &mut response)?;
        if self.structure.periodic == PeriodicBoundary::Bulk {
            periodic::contract_coulomb_derivatives(
                &self.structure,
                self.charges(),
                adjoint.as_slice(),
                &mut response.gradient,
                &mut response.virial,
                self.ewald.as_ref()?,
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
                    let gradient = weight * slope * vector;
                    response.gradient[j] += gradient;
                    response.gradient[i] -= gradient;
                    response.virial += gradient * vector.transpose();
                }
            }
        }
        Some(response)
    }

    fn coordination_response(
        &self,
        adjoint: &DVector<f64>,
        response: &mut EeqChargeResponse,
    ) -> Option<()> {
        let structure = &self.structure;
        let translations =
            mctc::lattice::lattice_translations_for_cutoff(structure, EEQ_CUTOFF).ok()?;
        let cap_limit = EEQ_CN_MAX.exp().ln_1p();
        let weights: Vec<_> = self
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
        for i in 0..structure.natoms {
            let ri =
                (4.0 / 3.0) * covalent_radius_full(structure.elements[i].atomic_number() as usize);
            for j in 0..=i {
                let rcov = ri
                    + (4.0 / 3.0)
                        * covalent_radius_full(structure.elements[j].atomic_number() as usize);
                let weight = weights[i] + if i == j { 0.0 } else { weights[j] };
                for translation in &translations {
                    let vector = structure.positions[i]
                        - structure.positions[j]
                        - Vector3::from(*translation);
                    let squared = vector.norm_squared();
                    if squared > EEQ_CUTOFF.powi(2) || squared < 1e-12 {
                        continue;
                    }
                    let radius = squared.sqrt();
                    let slope = -EEQ_KCN / (PI.sqrt() * rcov)
                        * (-(EEQ_KCN * (radius - rcov) / rcov).powi(2)).exp();
                    let gradient = weight * slope / radius * vector;
                    if i != j {
                        response.gradient[i] += gradient;
                        response.gradient[j] -= gradient;
                    }
                    response.virial += gradient * vector.transpose();
                }
            }
        }
        Some(())
    }
}
