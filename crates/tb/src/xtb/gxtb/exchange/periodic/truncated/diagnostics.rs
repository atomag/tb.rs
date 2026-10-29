//! Bounds on the radial change inside one Wigner-Seitz cell.
//!
//! These bounds hold P and S fixed. The reference uses the molecular radial
//! kernel at each nearest-image distance. This reference is an audit comparison,
//! not a replacement energy operator. The bounds exclude density sampling error,
//! overlap response, electronic relaxation, and the reference image-boundary cusp.

use super::*;

/// Extensive changes from radial truncation at fixed density and overlap.
#[derive(Debug, Clone)]
pub struct ResponseBounds {
    /// Exact energy change from the molecular radial values in one WS cell, in Ha.
    pub energy_change: f64,
    /// Sum of absolute shell-pair energy changes, in Ha.
    pub energy_bound: f64,
    /// Upper bound for each atom's explicit radial gradient norm, in Ha/bohr.
    pub atom_gradient_bounds: Vec<f64>,
    /// Bound for the Frobenius norm of the explicit deformation derivative, in Ha.
    pub deformation_bound: f64,
    /// Bound for radial curvature under exp(t A), for symmetric A with spectral norm at most one.
    /// Units are Ha per squared dimensionless strain. P and S remain fixed.
    pub strain_curvature_bound: f64,
    /// Distance of the largest absolute shell-pair energy change, in bohr.
    pub largest_energy_change_distance: f64,
}

/// Build dE/dgamma from the same restricted and unrestricted density convention.
fn shell_adjoint(
    basis: &BasisSet,
    overlap: ArrayView2<'_, f64>,
    density: &[Array2<f64>],
) -> Result<Array2<f64>> {
    if !matches!(density.len(), 1 | 2)
        || overlap.dim() != (basis.nao, basis.nao)
        || overlap.iter().any(|v| !v.is_finite())
    {
        return Err(Error::InvalidInput(
            "Gamma truncation bounds require one or two density channels and a finite AO overlap"
                .into(),
        ));
    }
    let factor = -0.25 * gxtb_get_kfock_spin_scale(density.len())?;
    let mut weights = Array2::<f64>::zeros((basis.nsh, basis.nsh));
    for p in density {
        validate_square_same_shape("Gamma truncation bounds", overlap, p.view(), p.view())?;
        if p.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidInput(
                "Gamma truncation density is nonfinite".into(),
            ));
        }
        for i in 0..basis.nao {
            for j in 0..i {
                if (p[[i, j]] - p[[j, i]]).abs() > 1e-12
                    || (overlap[[i, j]] - overlap[[j, i]]).abs() > 1e-12
                {
                    return Err(Error::InvalidInput(
                        "Gamma truncation bounds require symmetric density and overlap".into(),
                    ));
                }
            }
        }
        let sp = overlap.dot(p);
        let sps = sp.dot(&overlap);
        for i in 0..basis.nao {
            for j in 0..basis.nao {
                weights[[basis.ao2sh[i], basis.ao2sh[j]]] +=
                    factor * (sp[[i, j]] * sp[[j, i]] + p[[i, j]] * sps[[i, j]]);
            }
        }
    }
    Ok(weights)
}

/// Evaluate radial truncation changes and absolute bounds inside one WS cell.
/// This diagnostic performs two dense products per density channel, outside SCF.
pub fn response_bounds(
    structure: &Structure,
    basis: &BasisSet,
    radii: Truncation,
    overlap: ArrayView2<'_, f64>,
    density: &[Array2<f64>],
) -> Result<ResponseBounds> {
    let cell = Cell::new(structure, radii)?;
    if basis.nsh_at.len() != structure.natoms || basis.ish_at.len() != structure.natoms {
        return Err(Error::InvalidInput(
            "Gamma truncation bounds require matching geometry and basis".into(),
        ));
    }
    let weights = shell_adjoint(basis, overlap, density)?;
    let refs = gxtb_mfx_reference_distances_from_tables(structure)?;
    let k = mulliken::Kernel::gxtb_2025_defaults();
    let mut result = ResponseBounds {
        energy_change: 0.0,
        energy_bound: 0.0,
        atom_gradient_bounds: vec![0.0; structure.natoms],
        deformation_bound: 0.0,
        strain_curvature_bound: 0.0,
        largest_energy_change_distance: 0.0,
    };
    let mut largest = 0.0;
    for ia in 0..structure.natoms {
        for ja in 0..ia {
            let r = cell.nearest_distance(structure.positions[ia] - structure.positions[ja])?;
            if r < 1e-12 {
                return Err(Error::InvalidInput(
                    "Gamma truncation bounds found overlapping periodic atoms".into(),
                ));
            }
            if r <= radii.damping {
                continue;
            }
            for il in 0..basis.nsh_at[ia] {
                for jl in 0..basis.nsh_at[ja] {
                    let ish = basis.ish_at[ia] + il;
                    let jsh = basis.ish_at[ja] + jl;
                    let weight = weights[[ish, jsh]] + weights[[jsh, ish]];
                    let hard = pair_hardness(structure, basis, ish, jsh, false)?;
                    let r0 = refs[[ia, ja]];
                    let raw = mfx_screened_gamma_from_effective_hardness(r, r0, hard, k)?;
                    let draw = mfx_screened_gamma_radial_derivative_from_effective_hardness(
                        r, r0, hard, k,
                    )?;
                    let ddraw =
                        mfx_screened_gamma_radial_second_derivative_from_effective_hardness(
                            r, r0, hard, k,
                        )?;
                    let kernel = Radial::new(radii, r0, hard)?;
                    let (cut, dcut) = kernel.evaluate(r)?;
                    let ddcut = kernel.second_derivative(r)?;
                    let energy = weight * (cut - raw);
                    let gradient = weight.abs() * (dcut - draw).abs();
                    result.energy_change += energy;
                    result.energy_bound += energy.abs();
                    result.atom_gradient_bounds[ia] += gradient;
                    result.atom_gradient_bounds[ja] += gradient;
                    result.deformation_bound += r * gradient;
                    // r'^2 <= r^2 and 0 <= r'' <= 2r for symmetric A with ||A||_2 <= 1.
                    result.strain_curvature_bound += weight.abs()
                        * (r * r * (ddcut - ddraw).abs() + 2.0 * r * (dcut - draw).abs());
                    if energy.abs() > largest {
                        largest = energy.abs();
                        result.largest_energy_change_distance = r;
                    }
                }
            }
        }
    }
    if [
        result.energy_change,
        result.energy_bound,
        result.deformation_bound,
        result.strain_curvature_bound,
    ]
    .iter()
    .chain(result.atom_gradient_bounds.iter())
    .any(|x| !x.is_finite())
    {
        return Err(Error::Numerical(
            "Gamma truncation response bound is nonfinite".into(),
        ));
    }
    Ok(result)
}
