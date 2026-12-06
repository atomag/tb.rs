//! Cartesian derivatives of the normal and H0 q-vSZP basis descriptors.

use super::*;
use crate::multicharge::eeqbc2025::{CartesianChargeCurvature, CartesianChargeResponse};
use mctc::io::PeriodicBoundary;
use ndarray::{s, ArrayView1, ArrayViewMut2};
use std::sync::Arc;

/// Atomic effective charges and their Cartesian derivatives in atomic units.
#[derive(Clone)]
pub struct MolecularDescriptorResponse {
    pub effective: Array1<Real>,
    /// Axes are the descriptor atom and the atom-major nuclear coordinate.
    pub first: Array2<Real>,
    /// Axes are the descriptor atom and two atom-major nuclear coordinates.
    pub second: Array3<Real>,
}

#[derive(Clone, Copy)]
struct DescriptorFactors {
    value: Real,
    q: Real,
    cn: Real,
    qq: Real,
    cncn: Real,
    qcn: Real,
}

struct CoordinationBlock {
    i: usize,
    j: usize,
    second: [[Real; 3]; 3],
}

struct DescriptorSource {
    charge: CartesianChargeCurvature,
    cn_first: Array2<Real>,
    cn_second: Vec<CoordinationBlock>,
}

#[derive(Clone)]
enum DescriptorCurvature {
    FirstOrder,
    Contracted {
        source: Arc<DescriptorSource>,
        factors: Vec<DescriptorFactors>,
    },
    #[cfg(test)]
    Dense(Arc<Array3<Real>>),
}

#[derive(Clone)]
pub(crate) struct NuclearDescriptorResponse {
    pub(crate) effective: Array1<Real>,
    pub(crate) first: Array2<Real>,
    curvature: DescriptorCurvature,
}

impl NuclearDescriptorResponse {
    pub(crate) fn add_curvature(
        &self,
        weights: ArrayView1<'_, Real>,
        target: &mut Array2<Real>,
    ) -> Result<()> {
        let (source, factors) = match &self.curvature {
            DescriptorCurvature::FirstOrder => return Err(Error::InvalidInput("second descriptor derivative was not requested".into())),
            DescriptorCurvature::Contracted { source, factors } => (source, factors),
            #[cfg(test)]
            DescriptorCurvature::Dense(second) => {
                add_dense_contraction(second, weights, target);
                return Ok(());
            }
        };
        let q_weights = Array1::from_iter(factors.iter().zip(weights).map(|(f, w)| f.q * w));
        let cn_weights = Array1::from_iter(factors.iter().zip(weights).map(|(f, w)| f.cn * w));
        source.charge.add_contraction(q_weights.view(), target.view_mut())?;
        for block in &source.cn_second {
            add_pair_block(&mut target.view_mut(), block, cn_weights[block.i] + cn_weights[block.j]);
        }

        let q = &source.charge.first;
        let cn = &source.cn_first;
        let q_weighted = Array2::from_shape_fn(q.dim(), |(i, x)| {
            weights[i] * (factors[i].qq * q[[i, x]] + factors[i].qcn * cn[[i, x]])
        });
        let cn_weighted = Array2::from_shape_fn(q.dim(), |(i, x)| {
            weights[i] * (factors[i].qcn * q[[i, x]] + factors[i].cncn * cn[[i, x]])
        });
        ndarray::linalg::general_mat_mul(1.0, &q.t(), &q_weighted, 1.0, target);
        ndarray::linalg::general_mat_mul(1.0, &cn.t(), &cn_weighted, 1.0, target);
        Ok(())
    }
}

#[cfg(test)]
impl From<MolecularDescriptorResponse> for NuclearDescriptorResponse {
    fn from(descriptor: MolecularDescriptorResponse) -> Self {
        Self {
            effective: descriptor.effective,
            first: descriptor.first,
            curvature: DescriptorCurvature::Dense(Arc::new(descriptor.second)),
        }
    }
}

fn add_pair_block(
    target: &mut ArrayViewMut2<'_, Real>,
    block: &CoordinationBlock,
    weight: Real,
) {
    let (i, j) = (3 * block.i, 3 * block.j);
    for (a, row) in block.second.iter().enumerate() {
        for (b, &value) in row.iter().enumerate() {
            let v = weight * value;
            target[[i + a, i + b]] += v;
            target[[j + a, j + b]] += v;
            target[[i + a, j + b]] -= v;
            target[[j + a, i + b]] -= v;
        }
    }
}

impl MolecularDescriptorResponse {
    pub(super) fn add_curvature(&self, weights: ArrayView1<'_, Real>, target: &mut Array2<Real>) {
        add_dense_contraction(&self.second, weights, target);
    }
}

fn add_dense_contraction(second: &Array3<Real>, weights: ArrayView1<'_, Real>, target: &mut Array2<Real>) {
    for (i, &weight) in weights.iter().enumerate() {
        target.scaled_add(weight, &second.slice(s![i, .., ..]));
    }
}

pub(crate) fn contracted_descriptor_response(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
    charge: CartesianChargeCurvature,
) -> Result<[NuclearDescriptorResponse; 2]> {
    let mut cn_second = Vec::<CoordinationBlock>::new();
    let (cn, cn_first, _) = qvszp_coordination_response(
        structure, translations, Some(&mut |i, j, second| {
            if second.iter().flatten().all(|&value| value == 0.0) {
                return;
            }
            if let Some(block) = cn_second.last_mut().filter(|b| b.i == i && b.j == j) {
                for (row, values) in block.second.iter_mut().zip(second) {
                    for (value, add) in row.iter_mut().zip(values) {
                        *value += add;
                    }
                }
            } else {
                cn_second.push(CoordinationBlock { i, j, second });
            }
        }),
    )?;
    let factors = descriptor_factors(structure, &charge.charges, &cn)?;
    let source = Arc::new(DescriptorSource {
        charge,
        cn_first: Array2::from_shape_fn((structure.natoms, 3 * structure.natoms), |(i, x)| {
            cn_first[[x % 3, x / 3, i]]
        }),
        cn_second,
    });
    descriptor_tangents(factors, &source.charge.first, &source.cn_first,
        |factors| DescriptorCurvature::Contracted { source: Arc::clone(&source), factors })
}

pub(crate) fn first_descriptor_response(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
    charge: crate::multicharge::eeqbc2025::Eeqbc2025ChargeDerivatives,
) -> Result<[NuclearDescriptorResponse; 2]> {
    let (cn, dcndr, _) = qvszp_coordination_response(structure, translations, None)?;
    let dim = (structure.natoms, 3 * structure.natoms);
    let dq = Array2::from_shape_fn(dim, |(i,x)| charge.dqdr[[x % 3, x / 3, i]]);
    let dc = Array2::from_shape_fn(dim, |(i,x)| dcndr[[x % 3, x / 3, i]]);
    descriptor_tangents(descriptor_factors(structure, &charge.charges, &cn)?, &dq, &dc,
        |_| DescriptorCurvature::FirstOrder)
}

fn descriptor_tangents(
    factors: [Vec<DescriptorFactors>; 2],
    charge_first: &Array2<Real>,
    cn_first: &Array2<Real>,
    curvature: impl Fn(Vec<DescriptorFactors>) -> DescriptorCurvature,
) -> Result<[NuclearDescriptorResponse; 2]> {
    let result = factors.map(|factors| {
        let effective = Array1::from_iter(factors.iter().map(|f| f.value));
        let first = Array2::from_shape_fn(charge_first.dim(), |(i, x)| {
            factors[i].q * charge_first[[i, x]] + factors[i].cn * cn_first[[i, x]]
        });
        NuclearDescriptorResponse { effective, first, curvature: curvature(factors) }
    });
    if result.iter().any(|r| r.effective.iter().chain(&r.first).any(|x| !x.is_finite())) {
        return Err(Error::Numerical("nonfinite q-vSZP descriptor response".into()));
    }
    Ok(result)
}

fn descriptor_factors(
    structure: &Structure,
    charges: &Array1<Real>,
    counts: &Array1<Real>,
) -> Result<[Vec<DescriptorFactors>; 2]> {
    let params = gxtb_qvszp_effective_charge_parameters();
    let mut result = std::array::from_fn(|_| Vec::with_capacity(structure.natoms));
    for (i, element) in structure.elements.iter().enumerate() {
        let z = element.atomic_number() as usize;
        let normal = params[gxtb_qvszp_element_index(z)?];
        let h0 = gxtb_h0_qvszp_effective_charge_parameters(z, normal)?;
        let q = charges[i];
        let c = counts[i];
        for (target, p) in result.iter_mut().zip([normal, h0]) {
            let f = qvszp_effective_charge_derivatives(q, c, q, p)?;
            target.push(DescriptorFactors {
                value: qvszp_effective_charge(q, c, q, p),
                q: f.charge + f.eeqbc_charge,
                cn: f.coordination_number,
                qq: -2.0 * p.k0 * p.k1,
                cncn: -0.25 * p.k2 / (c + QVSZP_EFFECTIVE_CHARGE_CN_SQRT_EPS).powf(1.5),
                qcn: p.k3,
            });
        }
    }
    Ok(result)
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
    let (cn, cn_first, _) = qvszp_coordination_response(
        structure, translations, Some(&mut |i, j, second| {
            let block = CoordinationBlock { i, j, second };
            for atom in [i, j] {
                add_pair_block(&mut cn_second.slice_mut(s![atom, .., ..]), &block, 1.0);
            }
        }),
    )?;
    let factors = descriptor_factors(structure, &charge.charges, &cn)?;
    let result = factors.map(|factors| {
        let effective = Array1::from_iter(factors.iter().map(|f| f.value));
        let first = Array2::from_shape_fn((n, d), |(i, x)| {
            let f = factors[i];
            f.q * charge.first[[i, x]] + f.cn * cn_first[[x % 3, x / 3, i]]
        });
        let second = Array3::from_shape_fn((n, d, d), |(i, x, y)| {
            let f = factors[i];
            let qx = charge.first[[i, x]];
            let cx = cn_first[[x % 3, x / 3, i]];
            let qy = charge.first[[i, y]];
            let cy = cn_first[[y % 3, y / 3, i]];
            f.q * charge.second[[i, x, y]] + f.cn * cn_second[[i, x, y]]
                + f.qq * qx * qy + f.cncn * cx * cy + f.qcn * (qx * cy + qy * cx)
        });
        MolecularDescriptorResponse { effective, first, second }
    });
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
