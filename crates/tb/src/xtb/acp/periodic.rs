//! Periodization of the local ACP projector operator, SI Eqs. 78--80.
//!
//! For Gamma, B_mu,a = sum_R <chi_mu,0 | theta_a,R> and H = B W B^T.
//! The image sum belongs BEFORE the quadratic contraction. This is the Bloch
//! transform of the lattice-periodic local projector potential. It preserves
//! interference between different AO images on the same auxiliary center.
//! Cartesian, homogeneous-strain, CN-level and AO-coefficient responses below
//! differentiate that SAME retained B. No released 3D zero stub is used here.
use super::*;
use mctc::lattice::lattice_translations_for_cutoff;

const MAX_PROJECTOR_IMAGES: usize = 2_000_000;

/// Explicit overlap derivatives plus the two descriptor adjoints of E_ACP.
/// Descriptor chain rules belong to the caller, once per descriptor.
#[derive(Debug)]
pub(crate) struct AcpPeriodicResponse {
    pub gradient: Array2<Real>,
    pub deformation_derivative: Array2<Real>,
    pub coordination_number_derivative: Array1<Real>,
    pub basis_coefficient_derivative: Array1<Real>,
}

impl AcpModel {
    /// Build a Gamma projector with all images admitted by the native Gaussian
    /// integral support. The bound follows the exact primitive screening test
    /// alpha_i*alpha_j*r^2/(alpha_i+alpha_j) <= intcut. It is representation-
    /// independent, includes the central image, and supports skew bulk cells.
    pub(crate) fn periodic_projector_source(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        cn: &[Real],
    ) -> Result<AcpProjectorSource> {
        self.validate_inputs(structure, basis, cn)?;
        let images = self.periodic_projector_images(structure, basis)?;
        let naux = self.auxiliary_count(structure)?;
        let mut blocks = Vec::new();
        let mut terms = 0usize;
        let ntypes = basis.nsh_id.len().max(1);
        let mut aux_offset = 0usize;
        for aux_atom in 0..structure.natoms {
            let element =
                self.element_parameters(structure.elements[aux_atom].atomic_number() as usize)?;
            for channel in &element.channels {
                let aux = auxiliary_cgto(channel)?;
                let naux_channel = MSAO[channel.angular];
                for ao_atom in 0..structure.natoms {
                    for local_shell in 0..basis.nsh_at[ao_atom] {
                        let shell = basis.ish_at[ao_atom] + local_shell;
                        let ao = basis
                            .cgtos
                            .get(local_shell * ntypes + basis.sh2type[shell])
                            .and_then(|v| v.first())
                            .ok_or_else(|| {
                                Error::InvalidInput("periodic ACP AO shell is missing".into())
                            })?;
                        let mut sum: Option<Array2<Real>> = None;
                        for image in &images {
                            let v = translated_difference(structure, ao_atom, aux_atom, image);
                            let r2 = dot(v, v);
                            if acp_cgto_pair_fully_screened(&aux, ao, r2, basis.intcut) {
                                continue;
                            }
                            let block = overlap_cgto(&aux, ao, r2, &v, basis.intcut);
                            if let Some(sum) = sum.as_mut() {
                                *sum += &block;
                            } else {
                                sum = Some(block);
                            }
                        }
                        if let Some(values) = sum {
                            terms = terms.checked_add(values.len()).ok_or_else(|| {
                                Error::InvalidInput("ACP projection extent overflow".into())
                            })?;
                            blocks.push(AcpProjectorOverlapBlock {
                                ao_offset: basis.iao_sh[shell],
                                aux_offset,
                                values,
                            });
                        }
                    }
                }
                aux_offset += naux_channel;
            }
        }
        Ok(AcpProjectorSource {
            nao: basis.nao,
            naux,
            overlap_blocks: blocks,
            projection_terms_per_target: terms,
            weights: Array1::from_vec(self.auxiliary_weights(structure, cn)?),
            periodic_images: Some(images),
        })
    }

    fn periodic_projector_images(
        &self,
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Vec<[Real; 3]>> {
        if structure.periodic != PeriodicBoundary::Bulk
            || structure.natoms == 0
            || !basis.intcut.is_finite()
            || basis.intcut <= 0.0
            || !structure
                .positions
                .iter()
                .all(|p| p.coords.iter().all(|v| v.is_finite()))
        {
            return Err(Error::InvalidInput(
                "periodic ACP requires a finite nonempty bulk cell and positive integral support"
                    .into(),
            ));
        }
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("periodic ACP requires a lattice".into()))?;
        if !lattice.vectors.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidInput("ACP lattice is nonfinite".into()));
        }
        let inverse = lattice
            .vectors
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("ACP lattice is singular".into()))?;
        let mut ao_min = Real::INFINITY;
        for groups in &basis.cgtos {
            for cgto in groups {
                for &a in &cgto.exponents {
                    if !a.is_finite() || a <= 0.0 {
                        return Err(Error::InvalidInput(
                            "ACP AO exponent must be finite and positive".into(),
                        ));
                    }
                    ao_min = ao_min.min(a);
                }
            }
        }
        let mut aux_min = Real::INFINITY;
        for element in &structure.elements {
            for ch in &self
                .element_parameters(element.atomic_number() as usize)?
                .channels
            {
                aux_min = aux_min.min(ch.exponent);
            }
        }
        if !ao_min.is_finite() {
            return Err(Error::InvalidInput(
                "periodic ACP basis has no primitives".into(),
            ));
        }
        if !aux_min.is_finite() {
            return Ok(vec![[0.0; 3]]);
        }
        let reduced = 1.0 / (1.0 / ao_min + 1.0 / aux_min);
        let radius = (basis.intcut / reduced).sqrt();
        let mut extent2 = 0.0;
        for d in 0..3 {
            let lo = structure
                .positions
                .iter()
                .map(|p| p[d])
                .fold(Real::INFINITY, Real::min);
            let hi = structure
                .positions
                .iter()
                .map(|p| p[d])
                .fold(Real::NEG_INFINITY, Real::max);
            extent2 += (hi - lo) * (hi - lo);
        }
        // |R| <= |r_A-r_B-R| + |r_A-r_B|. A support bound based on the
        // actual positions also remains valid after an integer-cell relabel.
        let cutoff = radius + extent2.sqrt();
        if !cutoff.is_finite() {
            return Err(Error::InvalidInput("ACP image support overflow".into()));
        }
        let mut bound = 1usize;
        for d in 0..3 {
            let n = (cutoff * inverse.row(d).norm()).ceil() + 1.0;
            if !n.is_finite() || n > (MAX_PROJECTOR_IMAGES as Real) {
                return Err(Error::InvalidInput(
                    "ACP image support exceeds bounded capacity".into(),
                ));
            }
            bound = bound
                .checked_mul(2 * (n as usize) + 1)
                .ok_or_else(|| Error::InvalidInput("ACP image extent overflow".into()))?;
            if bound > MAX_PROJECTOR_IMAGES {
                return Err(Error::InvalidInput(
                    "ACP image support exceeds bounded capacity".into(),
                ));
            }
        }
        lattice_translations_for_cutoff(structure, cutoff)
    }

    /// Differentiate one retained periodic projector at fixed AO density.
    /// The density is symmetric. dC groups hold actual AO-coefficient derivatives
    /// with respect to each atom's descriptor; exponents remain unchanged.
    pub(crate) fn periodic_fixed_density_response(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        cn: &[Real],
        source: &AcpProjectorSource,
        density: ArrayView2<'_, Real>,
        derivative_cgtos: Option<&[Vec<Cgto>]>,
    ) -> Result<AcpPeriodicResponse> {
        self.validate_inputs(structure, basis, cn)?;
        if source.nao != basis.nao || source.naux != self.auxiliary_count(structure)? {
            return Err(Error::InvalidInput(
                "periodic ACP source dimensions changed".into(),
            ));
        }
        let images = source.periodic_images.as_ref().ok_or_else(|| {
            Error::InvalidInput("periodic ACP derivative lacks its image source".into())
        })?;
        if let Some(groups) = derivative_cgtos {
            if groups.len() != structure.natoms
                || groups
                    .iter()
                    .enumerate()
                    .any(|(a, g)| g.len() != basis.nsh_at[a])
            {
                return Err(Error::InvalidInput(
                    "periodic ACP coefficient derivative layout changed".into(),
                ));
            }
        }
        let projected = source.project_density(density)?;
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut basis_response = Array1::zeros(structure.natoms);
        let ntypes = basis.nsh_id.len().max(1);
        let mut aux_offset = 0;
        for aux_atom in 0..structure.natoms {
            for channel in &self
                .element_parameters(structure.elements[aux_atom].atomic_number() as usize)?
                .channels
            {
                let aux = auxiliary_cgto(channel)?;
                let naux_channel = MSAO[channel.angular];
                for ao_atom in 0..structure.natoms {
                    for local_shell in 0..basis.nsh_at[ao_atom] {
                        let shell = basis.ish_at[ao_atom] + local_shell;
                        let ao = basis
                            .cgtos
                            .get(local_shell * ntypes + basis.sh2type[shell])
                            .and_then(|g| g.first())
                            .ok_or_else(|| {
                                Error::InvalidInput(
                                    "periodic ACP response AO shell is missing".into(),
                                )
                            })?;
                        let nao = basis.nao_sh[shell];
                        const MAX_PAIR: usize = MSAO[4] * MSAO[4];
                        let count = naux_channel * nao;
                        if count > MAX_PAIR {
                            return Err(Error::InvalidInput(
                                "periodic ACP response angular extent is unsupported".into(),
                            ));
                        }
                        let mut weights = [0.0; MAX_PAIR];
                        for a in 0..naux_channel {
                            for m in 0..nao {
                                weights[a * nao + m] = 2.0
                                    * source.weights[aux_offset + a]
                                    * projected[[basis.iao_sh[shell] + m, aux_offset + a]];
                            }
                        }
                        for image in images {
                            let v = translated_difference(structure, ao_atom, aux_atom, image);
                            let r2 = dot(v, v);
                            if acp_cgto_pair_fully_screened(&aux, ao, r2, basis.intcut) {
                                continue;
                            }
                            let g = if let Some(groups) = derivative_cgtos {
                                let (g,b)=overlap_grad_and_right_coefficient_derivative_weighted_contract_cgto(
                                    &aux,ao,&groups[ao_atom][local_shell],r2,&v,basis.intcut,&weights[..count])?;
                                basis_response[ao_atom] += b;
                                g
                            } else {
                                let (_, derivative) =
                                    overlap_grad_cgto(&aux, ao, r2, &v, basis.intcut);
                                let mut g = [0.0; 3];
                                for d in 0..3 {
                                    for a in 0..naux_channel {
                                        for m in 0..nao {
                                            g[d] += weights[a * nao + m] * derivative[d][[a, m]];
                                        }
                                    }
                                }
                                g
                            };
                            for a in 0..3 {
                                gradient[[ao_atom, a]] += g[a];
                                gradient[[aux_atom, a]] -= g[a];
                                for b in 0..3 {
                                    sigma[[a, b]] += g[a] * v[b];
                                }
                            }
                        }
                    }
                }
                aux_offset += naux_channel;
            }
        }
        let cn_response = source.energy_cn_derivative_from_projected(
            projected.view(),
            self.auxiliary_weight_cn_derivatives(structure)?.view(),
        )?;
        Ok(AcpPeriodicResponse {
            gradient,
            deformation_derivative: sigma,
            coordination_number_derivative: cn_response,
            basis_coefficient_derivative: basis_response,
        })
    }
}

fn auxiliary_cgto(channel: &AcpChannelParameters) -> Result<Cgto> {
    Ok(Cgto {
        angular: channel.angular,
        nprim: 1,
        exponents: vec![channel.exponent],
        coefficients: vec![acp_primitive_gaussian_normalization(
            channel.angular,
            channel.exponent,
        )?],
        gamma: 0.0,
    })
}

fn translated_difference(s: &Structure, ao: usize, aux: usize, t: &[Real; 3]) -> [Real; 3] {
    let v = position_difference(s, ao, aux);
    [v[0] - t[0], v[1] - t[1], v[2] - t[2]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice};
    use nalgebra::{Matrix3, Point3};
    use ndarray::array;

    fn fixture() -> (AcpModel, Structure, BasisSet, Vec<Vec<Cgto>>) {
        let s = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::new(0.2, 0.1, 0.3), Point3::new(2.3, 0.4, 0.8)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(4.8, 0.5, 0.2, 0.1, 5.1, 0.4, 0.2, 0.3, 5.3)),
            PeriodicBoundary::Bulk,
        );
        let cgto = Cgto {
            angular: 0,
            nprim: 2,
            exponents: vec![1.1, 0.35],
            coefficients: vec![0.7, -0.2],
            gamma: 0.0,
        };
        let groups = vec![vec![cgto.clone()], vec![cgto]];
        let basis = BasisSet::from_atom_cgtos(&s, groups.clone()).unwrap();
        let model = AcpModel::new(AcpParameters {
            global: AcpGlobalParameters {
                coefficient_cn_scale: 0.2,
            },
            elements: vec![AcpElementParameters {
                atomic_number: 1,
                average_coordination_number: 1.0,
                channels: vec![AcpChannelParameters {
                    angular: 0,
                    coefficient: -0.4,
                    exponent: 0.8,
                }],
            }],
        })
        .unwrap();
        (model, s, basis, groups)
    }
    fn energy(
        m: &AcpModel,
        s: &Structure,
        b: &BasisSet,
        cn: &[Real],
        p: ArrayView2<'_, Real>,
    ) -> Real {
        acp_energy(
            m.periodic_projector_source(s, b, cn)
                .unwrap()
                .hamiltonian()
                .unwrap()
                .view(),
            p,
        )
        .unwrap()
    }
    #[test]
    fn periodic_acp_projector_force_strain_cn_and_basis_are_energy_derivatives() {
        let (m, s, b, groups) = fixture();
        let cn = [1.2, 0.7];
        let p = array![[0.8, 0.13], [0.13, 0.5]];
        let dg = Cgto {
            angular: 0,
            nprim: 2,
            exponents: vec![1.1, 0.35],
            coefficients: vec![0.13, -0.47],
            gamma: 0.0,
        };
        let derivatives = vec![vec![dg.clone()], vec![dg]];
        let source = m.periodic_projector_source(&s, &b, &cn).unwrap();
        let response = m
            .periodic_fixed_density_response(&s, &b, &cn, &source, p.view(), Some(&derivatives))
            .unwrap();
        assert!(response.gradient.iter().any(|v| v.abs() > 1e-4));
        assert!(response
            .deformation_derivative
            .iter()
            .any(|v| v.abs() > 1e-4));
        let h = 1e-5;
        let mut worst: Real = 0.0;
        for atom in 0..2 {
            for d in 0..3 {
                let mut plus = s.clone();
                let mut minus = s.clone();
                plus.positions[atom][d] += h;
                minus.positions[atom][d] -= h;
                let fd = (energy(&m, &plus, &b, &cn, p.view())
                    - energy(&m, &minus, &b, &cn, p.view()))
                    / (2.0 * h);
                worst = worst.max((fd - response.gradient[[atom, d]]).abs());
            }
        }
        for a in 0..3 {
            for c in 0..3 {
                let values = [-1.0, 1.0].map(|sign| {
                    let mut v = s.clone();
                    let mut d = Matrix3::identity();
                    d[(a, c)] += sign * h;
                    v.lattice.as_mut().unwrap().vectors = d * s.lattice.as_ref().unwrap().vectors;
                    for p in &mut v.positions {
                        p.coords = d * p.coords;
                    }
                    energy(&m, &v, &b, &cn, p.view())
                });
                let fd = (values[1] - values[0]) / (2.0 * h);
                worst = worst.max((fd - response.deformation_derivative[[a, c]]).abs());
            }
        }
        for atom in 0..2 {
            let mut plus = cn;
            let mut minus = cn;
            plus[atom] += h;
            minus[atom] -= h;
            let fd = (energy(&m, &s, &b, &plus, p.view()) - energy(&m, &s, &b, &minus, p.view()))
                / (2.0 * h);
            worst = worst.max((fd - response.coordination_number_derivative[atom]).abs());
            let values = [-1.0, 1.0].map(|sign| {
                let mut g = groups.clone();
                for (c, dc) in g[atom][0]
                    .coefficients
                    .iter_mut()
                    .zip(&derivatives[atom][0].coefficients)
                {
                    *c += sign * h * dc;
                }
                let changed = BasisSet::from_atom_cgtos(&s, g).unwrap();
                energy(&m, &s, &changed, &cn, p.view())
            });
            worst = worst.max(
                ((values[1] - values[0]) / (2.0 * h) - response.basis_coefficient_derivative[atom])
                    .abs(),
            );
        }
        println!("PERIODIC_ACP_ALL_DERIVATIVES max_error={worst:e}");
        assert!(worst < 2e-8);
        // Relabeling one atom by a lattice vector must preserve the operator.
        let mut shifted = s.clone();
        shifted.positions[1].coords += s.lattice.as_ref().unwrap().vectors.column(1);
        let original = source.hamiltonian().unwrap();
        let moved = m
            .periodic_projector_source(&shifted, &b, &cn)
            .unwrap()
            .hamiltonian()
            .unwrap();
        assert!((&original - &moved).iter().all(|v| v.abs() < 1e-12));
    }
    #[test]
    fn periodic_acp_self_image_has_strain_and_recovers_finite_limit() {
        let (m, mut s, _, groups) = fixture();
        s.positions.truncate(1);
        s.elements.truncate(1);
        s.natoms = 1;
        let b = BasisSet::from_atom_cgtos(&s, vec![groups[0].clone()]).unwrap();
        let p = array![[1.0]];
        let source = m.periodic_projector_source(&s, &b, &[1.0]).unwrap();
        let response = m
            .periodic_fixed_density_response(&s, &b, &[1.0], &source, p.view(), None)
            .unwrap();
        assert!(response.gradient.iter().all(|g| g.abs() < 1e-14));
        assert!(response
            .deformation_derivative
            .iter()
            .any(|g| g.abs() > 1e-6));
        let h = 1e-5;
        let values = [-1.0, 1.0].map(|sign| {
            let mut v = s.clone();
            v.lattice.as_mut().unwrap().vectors *= 1.0 + sign * h;
            for p in &mut v.positions {
                p.coords *= 1.0 + sign * h;
            }
            energy(&m, &v, &b, &[1.0], p.view())
        });
        assert!(
            ((values[1] - values[0]) / (2.0 * h) - response.deformation_derivative.diag().sum())
                .abs()
                < 2e-8
        );
        s.lattice.as_mut().unwrap().vectors = Matrix3::identity() * 60.0;
        let periodic = m
            .periodic_projector_source(&s, &b, &[1.0])
            .unwrap()
            .hamiltonian()
            .unwrap();
        s.periodic = PeriodicBoundary::None;
        s.lattice = None;
        let finite = m
            .projector_source(&s, &b, &[1.0])
            .unwrap()
            .hamiltonian()
            .unwrap();
        assert!((&periodic - &finite).iter().all(|v| v.abs() < 1e-13));
    }
}
