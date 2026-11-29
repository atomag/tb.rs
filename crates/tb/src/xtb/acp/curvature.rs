use super::*;
use crate::integral::overlap::overlap_curvature_cgto;
use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
use crate::xtb::qvszp::MolecularBasisDerivatives;
use ndarray::s;
use std::ops::Range;

pub(crate) struct AcpNuclearResponse {
    nao: usize,
    blocks: Vec<AcpNuclearBlock>,
    groups: Vec<AcpNuclearGroup>,
}

struct AcpNuclearGroup {
    atom: usize,
    blocks: Range<usize>,
    aos: Vec<usize>,
    offsets: Vec<usize>,
    overlap: Array2<Real>,
    level: Real,
    level_cn: Real,
}

struct AcpNuclearBlock {
    ao_atom: usize,
    aux_atom: usize,
    relative: [Array2<Real>; 3],
    descriptor: Array2<Real>,
}

impl AcpNuclearBlock {
    fn derivatives(&self) -> [&Array2<Real>; 4] {
        [&self.relative[0], &self.relative[1], &self.relative[2], &self.descriptor]
    }

    fn coordinates(&self, d: usize) -> [[(usize, Real); 2]; 4] {
        let i = 3 * self.ao_atom;
        let j = 3 * self.aux_atom;
        let q = d + self.ao_atom;
        [
            [(i, 1.0), (j, -1.0)],
            [(i + 1, 1.0), (j + 1, -1.0)],
            [(i + 2, 1.0), (j + 2, -1.0)],
            [(q, 1.0), (q, 0.0)],
        ]
    }
}

impl AcpNuclearResponse {
    pub(crate) fn direction(
        &self,
        x: usize,
        descriptor: &Array2<Real>,
        cn_first: &Array2<Real>,
    ) -> Result<Array2<Real>> {
        let mut fock = Array2::zeros((self.nao, self.nao));
        for group in &self.groups {
            let scale = 0.5 * group.level_cn * cn_first[[group.atom, x]];
            let mut derivative = &group.overlap * scale;
            for (block, &offset) in self.blocks[group.blocks.clone()].iter().zip(&group.offsets) {
                let mut tile = derivative.slice_mut(s![offset..offset + block.descriptor.ncols(), ..]);
                let sign = Real::from(block.ao_atom == x / 3) - Real::from(group.atom == x / 3);
                if sign != 0.0 {
                    tile.scaled_add(sign * group.level, &block.relative[x % 3].t());
                }
                tile.scaled_add(
                    group.level * descriptor[[block.ao_atom, x]], &block.descriptor.t(),
                );
            }
            let mut one_side = Array2::zeros((group.aos.len(), group.aos.len()));
            crate::blas::gemm_into(derivative.view(), group.overlap.t(), one_side.view_mut())
                .map_err(|error| Error::Numerical(error.to_string()))?;
            for ((i, j), &value) in one_side.indexed_iter() {
                fock[[group.aos[i], group.aos[j]]] += value;
                fock[[group.aos[j], group.aos[i]]] += value;
            }
        }
        Ok(fock)
    }

    pub(crate) fn contract(
        &self,
        weight: ArrayView2<'_, Real>,
        descriptor: &Array2<Real>,
        cn_first: &Array2<Real>,
    ) -> Result<Array1<Real>> {
        let d = descriptor.ncols();
        let mut gradient = Array1::zeros(d);
        let mut descriptor_weight = Array1::zeros(descriptor.nrows());
        let mut cn_weight = Array1::zeros(cn_first.nrows());
        for group in &self.groups {
            let support = Array2::from_shape_fn((group.aos.len(), group.aos.len()), |(i, j)| {
                weight[[group.aos[i], group.aos[j]]]
            });
            let mut projected = Array2::zeros(group.overlap.dim());
            crate::blas::gemm_into(support.view(), group.overlap.view(), projected.view_mut())
                .map_err(|error| Error::Numerical(error.to_string()))?;
            cn_weight[group.atom] += group.level_cn * (&projected * &group.overlap).sum();
            for (block, &offset) in self.blocks[group.blocks.clone()].iter().zip(&group.offsets) {
                let block_weight = projected
                    .slice(s![offset..offset + block.descriptor.ncols(), ..])
                    .reversed_axes();
                for (a, derivative) in block.relative.iter().enumerate() {
                    let value = 2.0 * group.level * (&block_weight * derivative).sum();
                    gradient[3 * block.ao_atom + a] += value;
                    gradient[3 * group.atom + a] -= value;
                }
                descriptor_weight[block.ao_atom] +=
                    2.0 * group.level * (&block_weight * &block.descriptor).sum();
            }
        }
        gradient += &descriptor.t().dot(&descriptor_weight);
        gradient += &cn_first.t().dot(&cn_weight);
        Ok(gradient)
    }
}

/// Contract the two projector tangents on the AO support of one auxiliary shell.
fn add_projector_tangent_curvature(
    blocks: &[AcpNuclearBlock],
    group: &AcpNuclearGroup,
    density: ArrayView2<'_, Real>,
    d: usize,
    hessian: &mut Array2<Real>,
) {
    let m = group.overlap.ncols();
    let aos = &group.aos;
    let offsets = &group.offsets;
    let support = Array2::from_shape_fn((aos.len(), aos.len()), |(i, j)| density[[aos[i], aos[j]]]);
    for (right, &r) in blocks.iter().zip(offsets) {
        let derivatives = right.derivatives();
        let count = right.descriptor.ncols();
        let packed = Array2::from_shape_fn((count, 4 * m), |(ao, k)| {
            derivatives[k / m][[k % m, ao]]
        });
        let projected = support.slice(s![.., r..r + count]).dot(&packed);
        let right_coordinates = right.coordinates(d);
        for (left, &l) in blocks.iter().zip(offsets) {
            let left_coordinates = left.coordinates(d);
            for (a, derivative) in left.derivatives().into_iter().enumerate() {
                for (b, indices) in right_coordinates.iter().enumerate() {
                    let mut value = 0.0;
                    for ((aux, ao), &v) in derivative.indexed_iter() {
                        value += v * projected[[l + ao, b * m + aux]];
                    }
                    let value = 2.0 * group.level * value;
                    for (x, sx) in left_coordinates[a] {
                        for &(y, sy) in indices {
                            hessian[[x, y]] += sx * sy * value;
                        }
                    }
                }
            }
        }
    }
}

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
    ) -> Result<(NuclearEnergyTerm, Array1<Real>, AcpNuclearResponse)> {
        let n = structure.natoms;
        let d = 3 * n;
        let extent = d + n;
        let projected = source.project_density(density)?;
        let MolecularBasisDerivatives {
            descriptors,
            shells,
        } = moving_basis;
        let mut cn_gradient = Array1::zeros(n);
        let mut descriptor_gradient = Array1::<Real>::zeros(n);
        let mut descriptor_second = Array1::<Real>::zeros(n);
        let mut mixed = Array2::<Real>::zeros((n, d));
        let mut tangent_hessian = Array2::zeros((extent, extent));
        let mut cn_mixed = Array2::zeros((n, extent));
        let mut projector_gradient = Array1::zeros(extent);
        let mut tangents = AcpNuclearResponse {
            nao: basis.nao,
            blocks: Vec::with_capacity(source.overlap_blocks.len()),
            groups: Vec::new(),
        };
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
                let block_start = tangents.blocks.len();
                let mut aos = Vec::new();
                let mut offsets = Vec::new();
                let mut overlap_values = Vec::new();
                let mut overlap_first = Array1::zeros(extent);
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
                    let mut tangent = AcpNuclearBlock {
                        ao_atom: atom,
                        aux_atom,
                        relative: std::array::from_fn(|_| Array2::zeros(block.values.dim())),
                        descriptor: Array2::zeros(block.values.dim()),
                    };
                    offsets.push(aos.len());
                    aos.extend(block.ao_offset..ao_end);
                    overlap_values.extend(block.values.t().iter().copied());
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
                        tangent.descriptor += &sq;
                        if atom == aux_atom {
                            continue;
                        }
                        let rr = overlap_curvature_cgto(&aux, ao, vector, basis.intcut)?;
                        for a in 0..3 {
                            tangent.relative[a] += &sr[a];
                            let x = 3 * atom + a;
                            let u = 3 * aux_atom + a;
                            let rq = (&weight * &srq[a]).sum();
                            mixed[[atom, x]] += rq;
                            mixed[[atom, u]] -= rq;
                            for b in 0..3 {
                                let y = 3 * atom + b;
                                let v = 3 * aux_atom + b;
                                let second = (&weight * &rr[a][b]).sum();
                                term.hessian[[x, y]] += second;
                                term.hessian[[u, v]] += second;
                                term.hessian[[x, v]] -= second;
                                term.hessian[[u, y]] -= second;
                            }
                        }
                    }
                    let coordinates = tangent.coordinates(d);
                    for (a, derivative) in tangent.derivatives().into_iter().enumerate() {
                        let value = 2.0 * (&block_ps * derivative).sum();
                        for (x, sign) in coordinates[a] {
                            overlap_first[x] += sign * value;
                        }
                    }
                    tangents.blocks.push(tangent);
                }
                if block_start < tangents.blocks.len() {
                    let group = AcpNuclearGroup {
                        atom: aux_atom, blocks: block_start..tangents.blocks.len(),
                        overlap: Array2::from_shape_vec((aos.len(), m), overlap_values)
                            .expect("one row per supported AO"),
                        aos, offsets, level, level_cn,
                    };
                    add_projector_tangent_curvature(
                        &tangents.blocks[group.blocks.clone()], &group, density, d, &mut tangent_hessian,
                    );
                    tangents.groups.push(group);
                }
                let weight = level_cn * energy;
                term.energy += level * energy;
                projector_gradient.scaled_add(level, &overlap_first);
                term.gradient.scaled_add(weight, &cn_x);
                cn_gradient[aux_atom] += weight;
                cn_mixed.row_mut(aux_atom).scaled_add(level_cn, &overlap_first);
                offset += m;
            }
        }
        term.gradient += &projector_gradient.slice(s![..d]);
        term.gradient += &descriptors.first.t().dot(&projector_gradient.slice(s![d..]));
        term.hessian += &tangent_hessian.slice(s![..d, ..d]);
        tangent_hessian.slice_mut(s![d.., ..d]).scaled_add(1.0, &mixed);
        let left = descriptors.first.t().dot(&tangent_hessian.slice(s![d.., ..d]));
        let right = tangent_hessian.slice(s![..d, d..]).dot(&descriptors.first)
            + mixed.t().dot(&descriptors.first);
        term.hessian += &left;
        term.hessian += &right;
        let mut descriptor_hessian = tangent_hessian.slice_mut(s![d.., d..]);
        descriptor_hessian.diag_mut().scaled_add(1.0, &descriptor_second);
        term.hessian += &descriptors.first.t().dot(&descriptor_hessian.dot(&descriptors.first));
        let cn_first = Array2::from_shape_fn((n, d), |(i, x)| cn_first[[x % 3, x / 3, i]]);
        let mixed = cn_first.t().dot(
            &(&cn_mixed.slice(s![.., ..d]) + &cn_mixed.slice(s![.., d..]).dot(&descriptors.first)),
        );
        term.hessian += &mixed;
        term.hessian += &mixed.t();
        descriptors.add_curvature(descriptor_gradient.view(), &mut term.hessian)
            .map_err(|error| Error::Numerical(error.to_string()))?;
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
        Ok((term, cn_gradient, tangents))
    }
}
