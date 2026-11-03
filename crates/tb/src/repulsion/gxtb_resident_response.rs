//! Analytic geometry-only repulsion response with the production periodic-pair convention.

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array3};

    #[test]
    fn resident_response_repulsion_matches() {
        let positions = array![[0.1, 0.2, -0.3], [2.5, -0.7, 0.8]];
        let translations = array![[0.0, 0.0, 0.0], [5.0, 0.2, 0.0], [-5.0, -0.2, 0.0]];
        let numbers = [1, 8];
        let ids = [0, 1];
        let cn = [0.6, 1.8];
        let model = crate::xtb::gxtb::model::RepulsionModel::from_gxtb_tables_for_elements(&numbers).unwrap();
        let table = model.element;
        let mut parameters = model.parameters;
        parameters.cutoff = 12.0;
        let sources = Sources::new(8, 3, 2, 2).unwrap();
        let rows = Rows::new(2).unwrap();
        let mut builder = Builder::new(sources.len, rows.len).unwrap();
        add_periodic_resident_repulsion_response(positions.view(), &ids, &numbers, &cn,
            &table.rep_alpha, &table.rep_cn, translations.view(), &parameters, sources, rows, &mut builder).unwrap();
        let program = builder.finish().unwrap();
        let dcn = Array3::from_shape_fn((3, 2, 2), |(c, moved, a)| (1 + c + a) as f64 * if moved == 0 { 0.03 } else { -0.03 });
        let dcn_l = Array3::from_shape_fn((3, 3, 2), |(a, b, c)| 0.017 * (1 + a + b + c) as f64);
        let zero = Array3::zeros((3, 2, 2));
        let zero_l = Array3::zeros((3, 3, 2));
        let law = GxtbRepulsionChargeLaw::linear(&table.rep_zeff, &table.rep_q);
        for q in [[0.13, -0.21], [-0.4, 0.2]] {
            let mut reference = (Array2::zeros((2, 3)), Array2::zeros((3, 3)));
            repulsion_gradient_sigma_with_convention(positions.view(), &ids, &numbers, &cn, dcn.view(), dcn_l.view(),
                &q, zero.view(), zero_l.view(), &table.rep_alpha, &table.rep_cn, law, translations.view(),
                &parameters, &mut GxtbRepulsionCache::new(2), &mut reference.0, &mut reference.1,
                GxtbRepulsionDerivativeConvention::PeriodicPairEnergy);
            let mut values = vec![0.0; sources.len];
            values[0] = 1.0;
            for atom in 0..2 { values[sources.repulsion_scale + atom] = law.scaled_effective_charge(numbers[atom] - 1, q[atom]); }
            let actual = program.evaluate(&values);
            for atom in 0..2 { for axis in 0..3 {
                let result = actual[rows.post_gradient + 3 * atom + axis]
                    + (0..2).map(|a| actual[rows.post_cn + a] * dcn[[axis, atom, a]]).sum::<f64>();
                assert!((result - reference.0[[atom, axis]]).abs() < 2.0e-12);
            }}
            for axis in 0..3 { for other in 0..3 {
                let result = actual[rows.post_sigma + 3 * axis + other]
                    + (0..2).map(|a| actual[rows.post_cn + a] * dcn_l[[axis, other, a]]).sum::<f64>();
                assert!((result - reference.1[[axis, other]]).abs() < 2.0e-12);
            }}
            assert!(reference.0.iter().chain(reference.1.iter()).any(|v| v.abs() > 1.0e-5));
        }
    }
}

use super::*;
use crate::error::{Error, Result};
use crate::xtb::gxtb::response::resident::{Builder, Rows, Sources};

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_periodic_resident_repulsion_response(
    positions: ArrayView2<'_, Real>, element_ids: &[usize], atomic_numbers: &[usize],
    cn: &[Real], rep_alpha: &[Real], rep_cn: &[Real], translations: ArrayView2<'_, Real>,
    parameters: &GxtbRepulsionParameters, sources: Sources, rows: Rows, builder: &mut Builder,
) -> Result<()> {
    let nat = sources.nat;
    if positions.dim() != (nat, 3) || rows.nat != nat || element_ids.len() != nat
        || atomic_numbers.len() != nat || cn.len() != nat || translations.ncols() != 3
        || positions.iter().chain(translations.iter()).chain(cn).any(|v| !v.is_finite())
        || cn.iter().any(|&v| v < 0.0) || !parameters.cutoff.is_finite() || parameters.cutoff <= 0.0
    { return Err(Error::InvalidInput("invalid resident repulsion response geometry".into())); }
    let mut alpha = Vec::with_capacity(nat);
    let mut alpha_cn = Vec::with_capacity(nat);
    for atom in 0..nat {
        let z = atomic_numbers[atom].checked_sub(1).ok_or_else(|| Error::InvalidInput("invalid repulsion element".into()))?;
        let a = *rep_alpha.get(z).ok_or_else(|| Error::InvalidInput("missing repulsion alpha".into()))?;
        let c = *rep_cn.get(z).ok_or_else(|| Error::InvalidInput("missing repulsion CN coefficient".into()))?;
        alpha.push(coordination_dependent_alpha(a, c, cn[atom]));
        alpha_cn.push(coordination_dependent_alpha_derivative(a, c, cn[atom]));
    }
    for iat in 0..nat {
        for jat in 0..=iat {
            let pair_parameters = parameters.pairs.get((element_ids[jat], element_ids[iat]))
                .ok_or_else(|| Error::InvalidInput("missing resident repulsion pair parameters".into()))?;
            if alpha[iat] + alpha[jat] == 0.0 { return Err(Error::Numerical("singular repulsion exponent".into())); }
            let pair = GxtbRepulsionPair {
                alpha: reduced_pair_alpha(alpha[iat], alpha[jat]),
                r_offset: pair_parameters.r_offset, inverse: pair_parameters.inverse, damping: pair_parameters.damping,
            };
            let (dai, daj) = reduced_pair_alpha_derivatives(alpha[iat], alpha[jat]);
            let left = sources.repulsion_scale + iat;
            let right = sources.repulsion_scale + jat;
            // Match Model::update_repulsion's PeriodicPairs convention.
            // Every translated self pair occurs twice in the full image list.
            let weight = if iat == jat { 0.5 } else { 1.0 };
            let mut dg = [0.0; 3];
            let mut sigma = [[0.0; 3]; 3];
            let mut da = 0.0;
            for translation in translations.rows() {
                let vec = std::array::from_fn::<_, 3, _>(|axis| positions[[iat, axis]] - positions[[jat, axis]] - translation[axis]);
                let r2 = vec.iter().map(|v| v * v).sum::<Real>();
                if r2 > parameters.cutoff * parameters.cutoff || r2 < 1.0e-12 { continue; }
                let distance = r2.sqrt();
                let (_, dr, derivative_alpha) = repulsion_pair_kernel_derivatives(distance, pair);
                let factor = weight * dr / distance;
                for axis in 0..3 {
                    if iat != jat { dg[axis] += factor * vec[axis]; }
                    for other in 0..3 { sigma[axis][other] += factor * vec[axis] * vec[other]; }
                }
                da += weight * derivative_alpha;
            }
            for axis in 0..3 {
                builder.add(rows.post_gradient + 3 * iat + axis, left, right, dg[axis])?;
                builder.add(rows.post_gradient + 3 * jat + axis, left, right, -dg[axis])?;
                for other in 0..3 { builder.add(rows.post_sigma + 3 * axis + other, left, right, sigma[axis][other])?; }
            }
            builder.add(rows.post_cn + iat, left, right, da * dai * alpha_cn[iat])?;
            builder.add(rows.post_cn + jat, left, right, da * daj * alpha_cn[jat])?;
        }
    }
    Ok(())
}
