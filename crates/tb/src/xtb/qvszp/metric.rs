//! Cartesian AO overlap derivatives with moving q-vSZP contractions.

use super::*;
use crate::integral::multipole_grad::multipole_curvature;
use crate::integral::overlap::{
    overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered, overlap_grad_cgto_gxtb_ordered,
};
use crate::periodic_pair::PeriodicPairList;
use ndarray::s;
use std::borrow::Cow;

pub struct MolecularMetricResponse {
    /// AO overlap derivative matrices in atom-major nuclear coordinate order.
    pub first: Vec<Array2<Real>>,
    /// Contraction of the AO weights with each second overlap derivative.
    pub weighted_second: Array2<Real>,
    pub(crate) charge_derivatives: Option<AtomicChargeDerivatives>,
    pub(crate) basis_derivatives: Option<MolecularBasisDerivatives>,
}

pub(crate) struct MolecularBasisDerivatives {
    pub descriptors: MolecularDescriptorResponse,
    pub shells: Vec<[Cgto; 3]>,
}

pub(crate) struct AtomicChargeDerivatives {
    pub first: Array2<Real>,
    pub second: Array3<Real>,
}

/// Differentiate the Gamma AO metric of a normal or H0 q-vSZP basis.
/// Each shell pair depends on five scalars: three separations and two charges.
/// Contract the AO weights before transforming the curvature to nuclear coordinates.
pub fn cartesian_metric_response(
    structure: &Structure,
    basis: &BasisSet,
    descriptor: &MolecularDescriptorResponse,
    h0: bool,
    weights: &Array2<Real>,
) -> Result<MolecularMetricResponse> {
    Ok(metric_and_populations(structure, basis, descriptor, h0, weights, &[])?.0)
}

/// The extra contractions give the second derivatives of shell charges at
/// fixed AO density. Each column shell owns its Mulliken charge contribution.
pub(crate) fn metric_and_populations(
    structure: &Structure,
    basis: &BasisSet,
    descriptor: &MolecularDescriptorResponse,
    h0: bool,
    weights: &Array2<Real>,
    density: &[Array2<Real>],
) -> Result<(MolecularMetricResponse, Vec<Array3<Real>>)> {
    metric_derivatives(structure, basis, descriptor, h0, weights, density, None)
}

pub(crate) fn molecular_metric_curvature(
    structure: &Structure,
    basis: &BasisSet,
    moving: &MolecularBasisDerivatives,
    weights: &Array2<Real>,
) -> Result<Array2<Real>> {
    Ok(metric_derivatives(
        structure,
        basis,
        &moving.descriptors,
        false,
        weights,
        &[],
        Some(&moving.shells),
    )?
    .0
    .weighted_second)
}

fn metric_derivatives(
    structure: &Structure,
    basis: &BasisSet,
    descriptor: &MolecularDescriptorResponse,
    h0: bool,
    weights: &Array2<Real>,
    density: &[Array2<Real>],
    prepared_shells: Option<&[[Cgto; 3]]>,
) -> Result<(MolecularMetricResponse, Vec<Array3<Real>>)> {
    let n = structure.natoms;
    let d = 3 * n;
    if structure.elements.len() != n
        || structure.positions.len() != n
        || descriptor.effective.len() != n
        || descriptor.first.dim() != (n, d)
        || descriptor.second.dim() != (n, d, d)
        || weights.dim() != (basis.nao, basis.nao)
        || weights.iter().any(|v| !v.is_finite())
        || basis.nsh_at.len() != n
        || density
            .iter()
            .any(|p| p.dim() != weights.dim() || p.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::InvalidInput(
            "invalid AO metric response input".into(),
        ));
    }
    let shells = match prepared_shells {
        Some(shells) => Cow::Borrowed(shells),
        None => Cow::Owned(molecular_shell_derivatives(
            structure, basis, descriptor, h0,
        )?),
    };
    let mut first = if prepared_shells.is_some() {
        Vec::new()
    } else {
        vec![Array2::zeros(weights.dim()); d]
    };
    let mut weighted_second = Array2::zeros((d, d));
    let cutoff = basis.realspace_cutoff(None);
    let cutoff2 = cutoff * cutoff;
    let pairs = PeriodicPairList::new(structure, cutoff)?;
    let mut source = Array2::zeros((5, d));
    let mut charge_weight = Array1::<Real>::zeros(n);
    let mut shell_second = vec![Array3::zeros((basis.nsh, d, d)); density.len()];
    let mut charge_derivatives = density.first().map(|_| AtomicChargeDerivatives {
        first: Array2::zeros((n, d)),
        second: Array3::zeros((n, d, d)),
    });
    for pair in pairs.pairs() {
        let i = pair.iat;
        let j = pair.jat;
        let v = pair.displacement(structure);
        let r2 = v.iter().map(|a| a * a).sum::<Real>();
        if r2 == cutoff2 {
            return Err(Error::InvalidInput(
                "AO metric curvature is undefined at the pair cutoff".into(),
            ));
        }
        let central = pair.is_central_self();
        for ket in basis.ish_at[i]..basis.ish_at[i] + basis.nsh_at[i] {
            let ii = basis.iao_sh[ket];
            let [ci, ci_q, ci_qq] = &shells[ket];
            let end = if central {
                ket + 1
            } else {
                basis.ish_at[j] + basis.nsh_at[j]
            };
            for bra in basis.ish_at[j]..end {
                let jj = basis.iao_sh[bra];
                let [cj, cj_q, cj_qq] = &shells[bra];
                let mirror = i != j || (central && bra != ket);
                let (_, ds, dbra, dket) =
                    overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered(
                        cj,
                        ci,
                        cj_q,
                        ci_q,
                        r2,
                        &v,
                        basis.intcut,
                    )?;
                let pair_shape = dbra.dim();
                let total_density = density
                    .first()
                    .map(|p| p.slice(s![jj..jj + pair_shape.0, ii..ii + pair_shape.1]));
                let w = Array2::from_shape_fn(pair_shape, |(a, b)| {
                    weights[[jj + a, ii + b]]
                        + if mirror {
                            weights[[ii + b, jj + a]]
                        } else {
                            0.
                        }
                });
                source.fill(0.);
                for a in 0..3 {
                    source[[a, 3 * i + a]] += 1.;
                    source[[a, 3 * j + a]] -= 1.;
                }
                source.row_mut(3).assign(&descriptor.first.row(j));
                source.row_mut(4).assign(&descriptor.first.row(i));
                charge_weight[j] += (&w * &dbra).sum();
                charge_weight[i] += (&w * &dket).sum();
                for (x, block) in first.iter_mut().enumerate() {
                    let mut population = 0.0;
                    for ((a, b), &db) in dbra.indexed_iter() {
                        let val = ds[x % 3][[a, b]] * source[[x % 3, x]]
                            + db * source[[3, x]]
                            + dket[[a, b]] * source[[4, x]];
                        block[[jj + a, ii + b]] += val;
                        if mirror {
                            block[[ii + b, jj + a]] += val;
                        }
                        if let Some(p) = total_density.as_ref() {
                            population += p[[a, b]] * val;
                        }
                    }
                    if let Some(charges) = charge_derivatives.as_mut() {
                        charges.first[[i, x]] -= population;
                        if mirror {
                            charges.first[[j, x]] -= population;
                        }
                    }
                }
                let mut local = ndarray::Array4::zeros((5, 5, pair_shape.0, pair_shape.1));
                if i != j {
                    let h = multipole_curvature(cj, ci, v, basis.intcut)
                        .map_err(|e| Error::InvalidInput(e.into()))?;
                    for a in 0..3 {
                        for b in 0..3 {
                            local
                                .slice_mut(s![a, b, .., ..])
                                .assign(&h.slice(s![a, b, 0, .., ..]));
                        }
                    }
                    for (slot, left, right) in [(3, cj_q, ci), (4, cj, ci_q)] {
                        let (_, mixed) =
                            overlap_grad_cgto_gxtb_ordered(left, right, r2, &v, basis.intcut);
                        for a in 0..3 {
                            local.slice_mut(s![a, slot, .., ..]).assign(&mixed[a]);
                            local.slice_mut(s![slot, a, .., ..]).assign(&mixed[a]);
                        }
                    }
                }
                for (a, b, left, right) in
                    [(3, 3, cj_qq, ci), (4, 4, cj, ci_qq), (3, 4, cj_q, ci_q)]
                {
                    let val = overlap_cgto(left, right, r2, &v, basis.intcut);
                    local.slice_mut(s![a, b, .., ..]).assign(&val);
                    local.slice_mut(s![b, a, .., ..]).assign(&val);
                }
                let project = |weight: ndarray::ArrayView2<'_, f64>| {
                    let contracted = Array2::from_shape_fn((5, 5), |(a, b)| {
                        local
                            .slice(s![a, b, .., ..])
                            .iter()
                            .zip(&weight)
                            .map(|(&v, &w)| v * w)
                            .sum::<f64>()
                    });
                    source.t().dot(&contracted.dot(&source))
                };
                weighted_second += &project(w.view());
                for (p, second) in density.iter().zip(&mut shell_second) {
                    let weight = p.slice(s![jj..jj + pair_shape.0, ii..ii + pair_shape.1]);
                    let mut h = project(weight);
                    h.scaled_add(
                        (&weight * &dbra).sum(),
                        &descriptor.second.slice(s![j, .., ..]),
                    );
                    h.scaled_add(
                        (&weight * &dket).sum(),
                        &descriptor.second.slice(s![i, .., ..]),
                    );
                    second.slice_mut(s![ket, .., ..]).scaled_add(-1., &h);
                    // The physical AO density is symmetric.
                    if mirror {
                        second.slice_mut(s![bra, .., ..]).scaled_add(-1., &h);
                    }
                }
            }
        }
    }
    for (i, &w) in charge_weight.iter().enumerate() {
        weighted_second.scaled_add(w, &descriptor.second.slice(s![i, .., ..]));
    }
    if let (Some(charges), Some(shells)) = (charge_derivatives.as_mut(), shell_second.first()) {
        for (s, &i) in basis.sh2at.iter().enumerate() {
            charges
                .second
                .slice_mut(s![i, .., ..])
                .scaled_add(1.0, &shells.slice(s![s, .., ..]));
        }
    }
    if weighted_second
        .iter()
        .chain(first.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Err(Error::Numerical("nonfinite AO metric response".into()));
    }
    Ok((
        MolecularMetricResponse {
            first,
            weighted_second,
            charge_derivatives,
            basis_derivatives: density.first().map(|_| MolecularBasisDerivatives {
                descriptors: descriptor.clone(),
                shells: shells.into_owned(),
            }),
        },
        shell_second,
    ))
}

pub(crate) fn molecular_shell_derivatives(
    structure: &Structure,
    basis: &BasisSet,
    descriptor: &MolecularDescriptorResponse,
    h0: bool,
) -> Result<Vec<[Cgto; 3]>> {
    if descriptor.effective.len() != structure.natoms || basis.nsh_at.len() != structure.natoms {
        return Err(Error::InvalidInput(
            "invalid molecular shell derivatives".into(),
        ));
    }
    let table = gxtb_qvszp_basis_table();
    let mut shells = Vec::with_capacity(basis.nsh);
    for (i, element) in structure.elements.iter().enumerate() {
        let z = element.atomic_number() as usize;
        let descriptors = if h0 {
            table.gxtb_h0_element_shell_descriptors(z)?
        } else {
            table.gxtb_element_shell_descriptors(z)?
        };
        if descriptors.len() != basis.nsh_at[i] {
            return Err(Error::InvalidInput(
                "q-vSZP metric shell count mismatch".into(),
            ));
        }
        for (local, desc) in descriptors.iter().enumerate() {
            let response = desc.normalized_charge_response(descriptor.effective[i])?;
            let sh = basis.ish_at[i] + local;
            let live = &basis.cgtos[local * basis.nsh_id.len() + basis.sh2type[sh]][0];
            if response[0].angular != live.angular
                || response[0].exponents != live.exponents
                || response[0].coefficients.len() != live.coefficients.len()
                || response[0]
                    .coefficients
                    .iter()
                    .zip(&live.coefficients)
                    .any(|(v, w)| (v - w).abs() > 1e-12)
            {
                return Err(Error::InvalidInput(
                    "q-vSZP descriptors differ from the active AO basis".into(),
                ));
            }
            shells.push(response);
        }
    }
    Ok(shells)
}
