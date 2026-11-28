//! Cartesian derivatives of the normal and H0 q-vSZP basis descriptors.

use super::*;
use crate::multicharge::eeqbc2025::CartesianChargeResponse;
use mctc::io::PeriodicBoundary;

/// Atomic effective charges and their Cartesian derivatives in atomic units.
#[derive(Clone)]
pub struct MolecularDescriptorResponse {
    pub effective: Array1<Real>,
    /// Axes are the descriptor atom and the atom-major nuclear coordinate.
    pub first: Array2<Real>,
    /// Axes are the descriptor atom and two atom-major nuclear coordinates.
    pub second: Array3<Real>,
}

/// Differentiate the released effective-charge formula with both charge sources
/// set to the pre-SCF EEQBC solution. Return the normal and H0 descriptors.
pub fn molecular_descriptor_response(
    structure: &Structure,
    charge: &CartesianChargeResponse,
) -> Result<[MolecularDescriptorResponse; 2]> {
    if structure.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "invalid molecular q-vSZP descriptor response input".into(),
        ));
    }
    descriptor_response(structure, Array2::zeros((1, 3)).view(), charge)
}

/// Differentiate the normal and H0 parameters at fixed lattice.
///
/// Use the image support of the prepared q-vSZP CN. Both charge sources are
/// the pre-SCF EEQBC solution for the same geometry.
pub fn descriptor_response(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
    charge: &CartesianChargeResponse,
) -> Result<[MolecularDescriptorResponse; 2]> {
    let n = structure.natoms;
    let d = 3 * n;
    if charge.charges.len() != n || charge.first.dim() != (n, d) || charge.second.dim() != (n, d, d)
    {
        return Err(Error::InvalidInput(
            "invalid q-vSZP descriptor response dimensions".into(),
        ));
    }
    let mut cn_second = Array3::<Real>::zeros((n, d, d));
    let (cn, cn_first, _) =
        qvszp_coordination_response(structure, translations, Some(&mut cn_second))?;
    let params = gxtb_qvszp_effective_charge_parameters();
    let mut result = std::array::from_fn(|_| MolecularDescriptorResponse {
        effective: Array1::zeros(n),
        first: Array2::zeros((n, d)),
        second: Array3::zeros((n, d, d)),
    });
    for i in 0..n {
        let z = structure.elements[i].atomic_number() as usize;
        let normal = params[gxtb_qvszp_element_index(z)?];
        let h0 = gxtb_h0_qvszp_effective_charge_parameters(z, normal)?;
        let q = charge.charges[i];
        let c = cn[i];
        for (target, p) in result.iter_mut().zip([normal, h0]) {
            target.effective[i] = qvszp_effective_charge(q, c, q, p);
            let f = qvszp_effective_charge_derivatives(q, c, q, p)?;
            let fq = f.charge + f.eeqbc_charge;
            let fc = f.coordination_number;
            let fcc = -0.25 * p.k2 / (c + QVSZP_EFFECTIVE_CHARGE_CN_SQRT_EPS).powf(1.5);
            let fqq = -2. * p.k0 * p.k1;
            for x in 0..d {
                let qx = charge.first[[i, x]];
                let cx = cn_first[[x % 3, x / 3, i]];
                target.first[[i, x]] = fq * qx + fc * cx;
                for y in 0..=x {
                    let qy = charge.first[[i, y]];
                    let cy = cn_first[[y % 3, y / 3, i]];
                    let h = fq * charge.second[[i, x, y]]
                        + fc * cn_second[[i, x, y]]
                        + fqq * qx * qy
                        + fcc * cx * cy
                        + p.k3 * (qx * cy + qy * cx);
                    target.second[[i, x, y]] = h;
                    target.second[[i, y, x]] = h;
                }
            }
        }
    }
    if result.iter().any(|r| {
        r.effective
            .iter()
            .chain(&r.first)
            .chain(&r.second)
            .any(|x| !x.is_finite())
    }) {
        return Err(Error::Numerical(
            "nonfinite q-vSZP descriptor response".into(),
        ));
    }
    Ok(result)
}
