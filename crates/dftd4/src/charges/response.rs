//! Contract EEQ charge derivatives without constructing the charge Jacobian.
//! Coulomb derivatives follow multicharge/model/eeq.f90, get_damat_0d/3d.

use super::*;
use nalgebra::{linalg::LU, Dyn, Matrix3};
use std::f64::consts::PI;

/// Reusable constrained EEQ solve in atomic units.
pub struct Eeq2019State {
    structure: Structure,
    factor: LU<f64, Dyn, Dyn>,
    solution: DVector<f64>,
    coordination: Vec<f64>,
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
        let structure = structure.central_cell_canonicalized().ok()?;
        let (matrix, rhs, coordination) = eeq2019_system(&structure, total_charge)?;
        let factor = matrix.lu();
        let solution = factor.solve(&rhs)?;
        if solution.iter().any(|value| !value.is_finite()) {
            return None;
        }
        Some(Self {
            structure,
            factor,
            solution,
            coordination,
        })
    }

    /// Atomic charges in electron units. The constraint multiplier is excluded.
    pub fn charges(&self) -> &[f64] {
        &self.solution.as_slice()[..self.structure.natoms]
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
        let adjoint = self.factor.solve(&rhs)?;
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
