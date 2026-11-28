use super::*;
use crate::integral::multipole_grad::multipole_curvature;
use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
use crate::xtb::qvszp::MolecularBasisDerivatives;
use ndarray::{s, Array3};

impl AcpModel {
    /// Differentiate S_ACP diag(c(CN)) S_ACPᵀ at fixed total AO density.
    /// The second return value weights the Hessians of the internal CNs.
    pub(crate) fn fixed_density_curvature(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        source: &AcpProjectorSource,
        density: ArrayView2<'_, Real>,
        moving_basis: &MolecularBasisDerivatives,
        cn_first: ArrayView3<'_, Real>,
    ) -> Result<(NuclearEnergyTerm, Array1<Real>)> {
        let n = structure.natoms;
        let d = 3 * n;
        let projected = source.project_density(density)?;
        let MolecularBasisDerivatives {
            descriptors,
            shells,
        } = moving_basis;
        let mut cn_gradient = Array1::zeros(n);
        let mut descriptor_gradient = Array1::<Real>::zeros(n);
        let mut descriptor_second = Array1::<Real>::zeros(n);
        let mut mixed = Array2::<Real>::zeros((n, d));
        let mut term = NuclearEnergyTerm {
            energy: 0.0,
            gradient: Array1::zeros(d),
            hessian: Array2::zeros((d, d)),
        };
        let mut offset = 0;
        let mut block_index = 0;
        let images = source.periodic_images.as_deref().unwrap_or(&[[0.0; 3]]);
        for (aux_atom, element) in structure.elements.iter().enumerate() {
            let params = self.element_parameters(element.atomic_number() as usize)?;
            let cn_x = Array1::from_shape_fn(d, |x| cn_first[[x % 3, x / 3, aux_atom]]);
            for channel in &params.channels {
                let m = MSAO[channel.angular];
                let aux = Cgto {
                    angular: channel.angular,
                    nprim: 1,
                    exponents: vec![channel.exponent],
                    coefficients: vec![acp_primitive_gaussian_normalization(
                        channel.angular,
                        channel.exponent,
                    )?],
                    gamma: 0.0,
                };
                let level = source.weights[offset];
                let level_cn = acp_scaled_projector_coefficient_cn_derivative(
                    channel.coefficient,
                    params.average_coordination_number,
                    self.parameters.global.coefficient_cn_scale,
                )?;
                let mut first = Array3::<Real>::zeros((d, basis.nao, m));
                let ps = projected.slice(s![.., offset..offset + m]);
                let mut energy = 0.0;
                for block in source
                    .overlap_blocks
                    .iter()
                    .skip(block_index)
                    .take_while(|block| block.aux_offset == offset)
                {
                    block_index += 1;
                    let shell = basis.ao2sh[block.ao_offset];
                    let atom = basis.sh2at[shell];
                    let [ao, ao_q, ao_qq] = &shells[shell];
                    let ao_end = block.ao_offset + block.values.ncols();
                    let block_ps = ps.slice(s![block.ao_offset..ao_end, ..]).reversed_axes();
                    let weight = &block_ps * (2.0 * level);
                    energy += (&block.values * &block_ps).sum();
                    for image in images {
                        let vector =
                            periodic::translated_difference(structure, atom, aux_atom, image);
                        let r2 = dot(vector, vector);
                        if acp_cgto_pair_fully_screened(&aux, ao, r2, basis.intcut) {
                            continue;
                        }
                        let (_, sr) = overlap_grad_cgto(&aux, ao, r2, &vector, basis.intcut);
                        let (sq, srq) = overlap_grad_cgto(&aux, ao_q, r2, &vector, basis.intcut);
                        let sqq = overlap_cgto(&aux, ao_qq, r2, &vector, basis.intcut);
                        descriptor_gradient[atom] += (&weight * &sq).sum();
                        descriptor_second[atom] += (&weight * &sqq).sum();
                        for (x, &dq) in descriptors.first.row(atom).iter().enumerate() {
                            first
                                .slice_mut(s![x, block.ao_offset..ao_end, ..])
                                .scaled_add(dq, &sq.t());
                        }
                        if atom == aux_atom {
                            continue;
                        }
                        let rr = multipole_curvature(&aux, ao, vector, basis.intcut)
                            .map_err(|message| Error::InvalidInput(message.into()))?;
                        for a in 0..3 {
                            let x = 3 * atom + a;
                            let u = 3 * aux_atom + a;
                            first
                                .slice_mut(s![x, block.ao_offset..ao_end, ..])
                                .scaled_add(1.0, &sr[a].t());
                            first
                                .slice_mut(s![u, block.ao_offset..ao_end, ..])
                                .scaled_add(-1.0, &sr[a].t());
                            let rq = (&weight * &srq[a]).sum();
                            mixed[[atom, x]] += rq;
                            mixed[[atom, u]] -= rq;
                            for b in 0..3 {
                                let y = 3 * atom + b;
                                let v = 3 * aux_atom + b;
                                let second = (&weight * &rr.slice(s![a, b, 0, .., ..])).sum();
                                term.hessian[[x, y]] += second;
                                term.hessian[[u, v]] += second;
                                term.hessian[[x, v]] -= second;
                                term.hessian[[u, y]] -= second;
                            }
                        }
                    }
                }
                let mut p_first = Array3::zeros(first.dim());
                let mut overlap_x = Array1::zeros(d);
                for x in 0..d {
                    let sx = first.slice(s![x, .., ..]);
                    overlap_x[x] = 2.0 * (&sx * &ps).sum();
                    ndarray::linalg::general_mat_mul(
                        1.0,
                        &density,
                        &sx,
                        0.0,
                        &mut p_first.slice_mut(s![x, .., ..]),
                    );
                }
                let first = first.into_shape_with_order((d, basis.nao * m)).unwrap();
                let p_first = p_first.into_shape_with_order((d, basis.nao * m)).unwrap();
                ndarray::linalg::general_mat_mul(
                    2.0 * level,
                    &first,
                    &p_first.t(),
                    1.0,
                    &mut term.hessian,
                );
                let weight = level_cn * energy;
                term.energy += level * energy;
                term.gradient.scaled_add(level, &overlap_x);
                term.gradient.scaled_add(weight, &cn_x);
                cn_gradient[aux_atom] += weight;
                for x in 0..d {
                    for y in 0..d {
                        term.hessian[[x, y]] +=
                            level_cn * (cn_x[x] * overlap_x[y] + overlap_x[x] * cn_x[y]);
                    }
                }
                offset += m;
            }
        }
        let mixed = descriptors.first.t().dot(&mixed);
        term.hessian += &mixed;
        term.hessian += &mixed.t();
        for atom in 0..n {
            term.hessian.scaled_add(
                descriptor_gradient[atom],
                &descriptors.second.slice(s![atom, .., ..]),
            );
            let derivative = descriptors.first.row(atom);
            for x in 0..d {
                for y in 0..d {
                    term.hessian[[x, y]] += descriptor_second[atom] * derivative[x] * derivative[y];
                }
            }
        }
        if !term.energy.is_finite()
            || term
                .gradient
                .iter()
                .chain(term.hessian.iter())
                .any(|x| !x.is_finite())
        {
            return Err(Error::Numerical(
                "nonfinite fixed-density ACP curvature".into(),
            ));
        }
        Ok((term, cn_gradient))
    }
}
