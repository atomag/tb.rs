use crate::grid_derivatives::{is_interior_grid_point, GridDerivatives};
use crate::{Error, RegularGrid, Result};
use mctc::env::Real;
use nalgebra::{Matrix3, SymmetricEigen};

#[derive(Debug, Clone, PartialEq)]
pub struct WeakInteractionAnalysis {
    pub rdg: RegularGrid,
    pub sign_lambda2_rho: RegularGrid,
    pub summary: WeakInteractionSummary,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeakInteractionSummary {
    pub low_rdg_points: usize,
    pub attractive_points: usize,
    pub repulsive_points: usize,
    pub near_zero_points: usize,
}

impl WeakInteractionAnalysis {
    pub fn from_density(density: &RegularGrid, density_floor: Real) -> Result<Self> {
        if density_floor <= 0.0 || !density_floor.is_finite() {
            return Err(Error::InvalidInput(
                "NCI/RDG density floor must be positive and finite".to_string(),
            ));
        }

        let shape = density.shape();
        let derivatives = GridDerivatives::new(density)?;
        let mut rdg_values = Vec::with_capacity(density.len());
        let mut sign_lambda2_rho_values = Vec::with_capacity(density.len());
        let prefactor = 1.0 / (2.0 * (3.0 * std::f64::consts::PI.powi(2)).powf(1.0 / 3.0));

        for ix in 0..shape[0] {
            for iy in 0..shape[1] {
                for iz in 0..shape[2] {
                    let rho = density.value(ix, iy, iz)?;
                    let gradient = derivatives.gradient(ix, iy, iz)?;
                    let rho_for_rdg = rho.abs().max(density_floor);
                    let rdg = prefactor * gradient.norm() / rho_for_rdg.powf(4.0 / 3.0);
                    let hessian = derivatives.hessian(ix, iy, iz)?;
                    let lambda2 = second_hessian_eigenvalue(hessian);
                    let signed = if lambda2 > 0.0 {
                        rho
                    } else if lambda2 < 0.0 {
                        -rho
                    } else {
                        0.0
                    };
                    rdg_values.push(rdg);
                    sign_lambda2_rho_values.push(signed);
                }
            }
        }

        let rdg = RegularGrid::new(
            density.origin(),
            density.axes(),
            density.shape(),
            rdg_values,
        )?;
        let sign_lambda2_rho = RegularGrid::new(
            density.origin(),
            density.axes(),
            density.shape(),
            sign_lambda2_rho_values,
        )?;
        let summary = weak_interaction_summary(&rdg, &sign_lambda2_rho, shape);
        Ok(Self {
            rdg,
            sign_lambda2_rho,
            summary,
        })
    }
}

fn second_hessian_eigenvalue(hessian: Matrix3<Real>) -> Real {
    let eig = SymmetricEigen::new(hessian);
    let mut values = [eig.eigenvalues[0], eig.eigenvalues[1], eig.eigenvalues[2]];
    values.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    values[1]
}

fn weak_interaction_summary(
    rdg: &RegularGrid,
    sign_lambda2_rho: &RegularGrid,
    shape: [usize; 3],
) -> WeakInteractionSummary {
    let mut summary = WeakInteractionSummary {
        low_rdg_points: 0,
        attractive_points: 0,
        repulsive_points: 0,
        near_zero_points: 0,
    };
    for (index, (&rdg, &signed_density)) in rdg
        .values()
        .iter()
        .zip(sign_lambda2_rho.values().iter())
        .enumerate()
    {
        if !is_interior_grid_point(index, shape) {
            continue;
        }
        if rdg <= 0.5 {
            summary.low_rdg_points += 1;
        }
        if signed_density < -1.0e-12 {
            summary.attractive_points += 1;
        } else if signed_density > 1.0e-12 {
            summary.repulsive_points += 1;
        } else {
            summary.near_zero_points += 1;
        }
    }
    summary
}
