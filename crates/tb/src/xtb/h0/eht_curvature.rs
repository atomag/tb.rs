mod eht_curvature {
    use super::*;
    use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
    use crate::xtb::gxtb::response::nuclear::LocalFockTangents;
    use crate::xtb::qvszp::MolecularBasisDerivatives;
    use mctc::hyperdual::HyperDual;
    use nalgebra::{Matrix3, Vector3};
    use ndarray::{s, ArrayView3};

    /// Differentiate SI Eqs. 65–67 with the released shell polynomial and
    /// diatomic scales. Contract each pair before applying the Cartesian
    /// Jacobians of the internal CNs and H0 q-vSZP effective charges.
    pub(crate) fn gxtb_eht_cartesian_curvature(
        h0: &CoreHamiltonian,
        structure: &Structure,
        basis: &BasisSet,
        moving: &MolecularBasisDerivatives,
        density: ArrayView2<'_, Real>,
        cn_first: ArrayView3<'_, Real>,
        selfenergy: &[Real],
        realspace_cutoff: Real,
        hessian_requested: bool,
    ) -> Result<(NuclearEnergyTerm, Array1<Real>, LocalFockTangents<5>)> {
        let n = structure.natoms;
        let d = 3 * n;
        let extent = d + 2 * n;
        let cutoff2 = realspace_cutoff.powi(2);
        let pairs = PeriodicPairList::new(structure, realspace_cutoff)?;
        let mut energy = 0.0;
        let mut first = Array1::zeros(extent);
        let mut second = Array2::zeros(if hessian_requested { (extent, extent) } else { (0, 0) });
        let mut tangents = LocalFockTangents::new(basis);
        let shell = &moving.shells;
        let rot = [0, 1, 2].map(rotation_generators);
        for i in 0..n {
            let ty_i = basis.atom_types[i];
            let start_i = basis.ish_at[i];
            // There is one normalized shell for each angular momentum.
            for s in start_i..start_i + basis.nsh_at[i] {
                let start = basis.iao_sh[s];
                let trace = density
                    .slice(s![
                        start..start + basis.nao_sh[s],
                        start..start + basis.nao_sh[s]
                    ])
                    .diag()
                    .sum();
                energy += trace * selfenergy[s];
                let level_cn = -h0.kcn[[s - start_i, ty_i]];
                first[d + i] += trace * level_cn;
                for ao in start..start + basis.nao_sh[s] {
                    tangents.add_diagonal(i, 3, ao, level_cn);
                }
            }
            for pair in pairs.pairs_for_atom(i) {
                if pair.is_central_self() {
                    continue;
                }
                let j = pair.jat;
                let displacement = Vector3::from(pair.displacement(structure));
                let r2 = displacement.norm_squared();
                if r2 == cutoff2 || r2 == Real::EPSILON {
                    return Err(Error::InvalidInput(
                        "EHT curvature at a radial cutoff".into(),
                    ));
                }
                if r2 > cutoff2 || r2 < Real::EPSILON {
                    continue;
                }
                let distance = r2.sqrt();
                let unit = displacement / distance;
                let ty_j = basis.atom_types[j];
                let start_j = basis.ish_at[j];
                let scale = [BondType::Sigma, BondType::Pi, BondType::Delta]
                    .map(|channel| h0.get_diatomic_scale(ty_j, ty_i, channel));
                let radius = (h0.rad[ty_i] + h0.rad[ty_j]).max(1.0e-12);
                for sj in start_j..start_j + basis.nsh_at[j] {
                    let jj = basis.iao_sh[sj];
                    let lj = sj - start_j;
                    for si in start_i..start_i + basis.nsh_at[i] {
                        if crate::integral::overlap::cgto_pair_screened(
                            &shell[sj][0], &shell[si][0], r2, basis.intcut,
                        ) {
                            continue;
                        }
                        let ii = basis.iao_sh[si];
                        let li = si - start_i;
                        let p =
                            density.slice(s![jj..jj + basis.nao_sh[sj], ii..ii + basis.nao_sh[si]]);
                        let overlap = scaled_overlap_curvature(
                            &shell[sj],
                            &shell[si],
                            displacement,
                            scale,
                            &rot,
                            basis.intcut,
                            p,
                            hessian_requested,
                        )?;
                        let hscale = h0.get_hscale(ty_j, ty_i, lj, li);
                        let dsei = -h0.kcn[[li, ty_i]];
                        let dsej = -h0.kcn[[lj, ty_j]];
                        let base = 0.5 * (selfenergy[si] + selfenergy[sj]);
                        let poly = |ty, l, r: HyperDual| {
                            let linear = r * radius.recip();
                            HyperDual::constant(1.0)
                                + linear.sqrt() * h0.get_shpoly(ty, l)
                                + linear * h0.get_shpoly2(ty, l)
                                + r * linear * h0.get_shpoly4(ty, l)
                        };
                        let radial = HyperDual { value: distance, x: 1.0, ..HyperDual::default() };
                        let scale = poly(ty_i, li, radial) * poly(ty_j, lj, radial) * hscale;
                        if i != j {
                            for a in 0..3 {
                                let mut block = &overlap.blocks[a] * (base * scale.value);
                                block.scaled_add(base * scale.x * unit[a], &overlap.block);
                                tangents.add(i, a, jj, ii, block.view(), 1.0);
                                tangents.add(j, a, jj, ii, block.view(), -1.0);
                            }
                        }
                        for (atom, cn, q) in [(i, dsei, 4), (j, dsej, 3)] {
                            tangents.add(atom, 3, jj, ii, overlap.block.view(), 0.5 * cn * scale.value);
                            tangents.add(atom, 4, jj, ii, overlap.blocks[q].view(), base * scale.value);
                        }
                        if !hessian_requested { continue; }
                        let slots = |x: usize| match x {
                            0..=2 if i != j => [(3 * i + x, 1.0), (3 * j + x, -1.0)],
                            0..=2 => [(0, 0.0); 2],
                            3 => [(d + n + j, 1.0), (0, 0.0)],
                            4 => [(d + n + i, 1.0), (0, 0.0)],
                            5 => [(d + j, 1.0), (0, 0.0)],
                            _ => [(d + i, 1.0), (0, 0.0)],
                        };
                        for x in 0..7 {
                            for y in 0..=x {
                                let (ux, uy) = (
                                    unit.get(x).copied().unwrap_or(0.0),
                                    unit.get(y).copied().unwrap_or(0.0),
                                );
                                let r = HyperDual {
                                    value: distance,
                                    x: ux,
                                    y: uy,
                                    xy: (Real::from(x == y && x < 3) - ux * uy) / distance,
                                };
                                let hcn = HyperDual {
                                    value: base,
                                    x: 0.5
                                        * (Real::from(x == 5) * dsej + Real::from(x == 6) * dsei),
                                    y: 0.5
                                        * (Real::from(y == 5) * dsej + Real::from(y == 6) * dsei),
                                    xy: 0.0,
                                };
                                let e = overlap.response(x, y)
                                    * hcn
                                    * poly(ty_i, li, r)
                                    * poly(ty_j, lj, r)
                                    * (pair.multiplicity * hscale);
                                if x == 0 {
                                    energy += e.value;
                                }
                                for (a, sa) in slots(x) {
                                    if x == y {
                                        first[a] += sa * e.x;
                                    }
                                    for (b, sb) in slots(y) {
                                        let value = sa * sb * e.xy;
                                        second[[a, b]] += value;
                                        if x != y {
                                            second[[b, a]] += value;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if !hessian_requested {
            return Ok((NuclearEnergyTerm::default(), Array1::zeros(0), tangents));
        }
        let jacobian = Array2::from_shape_fn((extent, d), |(i, x)| match i {
            i if i < d => Real::from(i == x),
            i if i < d + n => cn_first[[x % 3, x / 3, i - d]],
            i => moving.descriptors.first[[i - d - n, x]],
        });
        let mut hessian = jacobian.t().dot(&second.dot(&jacobian));
        moving.descriptors.add_curvature(first.slice(s![d + n..]), &mut hessian)
            .map_err(|error| Error::Numerical(error.to_string()))?;
        let gradient = jacobian.t().dot(&first);
        if !energy.is_finite()
            || gradient
                .iter()
                .chain(hessian.iter())
                .any(|x| !x.is_finite())
        {
            return Err(Error::Numerical("nonfinite EHT curvature".into()));
        }
        Ok((
            NuclearEnergyTerm {
                energy,
                gradient,
                hessian,
            },
            first.slice(s![d..d + n]).to_owned(),
            tangents,
        ))
    }

    #[derive(Default)]
    struct ScaledOverlapCurvature {
        value: Real,
        first: [Real; 5],
        second: [[Real; 5]; 5],
        block: Array2<Real>,
        blocks: [Array2<Real>; 5],
    }

    impl ScaledOverlapCurvature {
        fn response(&self, x: usize, y: usize) -> HyperDual {
            HyperDual {
                value: self.value,
                x: self.first.get(x).copied().unwrap_or(0.0),
                y: self.first.get(y).copied().unwrap_or(0.0),
                xy: if x < 5 && y < 5 {
                    self.second[x][y]
                } else {
                    0.0
                },
            }
        }
    }

    fn scaled_overlap_curvature(
        bra_shell: &[Cgto],
        ket_shell: &[Cgto],
        rvec: Vector3<Real>,
        [sigma, pi, delta]: [Real; 3],
        generators: &[[Array2<Real>; 3]; 3],
        cutoff: Real,
        density: ArrayView2<'_, Real>,
        hessian_requested: bool,
    ) -> Result<ScaledOverlapCurvature> {
        let r2 = rvec.norm_squared();
        let r = r2.sqrt();
        let unit = rvec / r;
        let vector: [Real; 3] = rvec.into();
        let (bra, bra_q) = (&bra_shell[0], &bra_shell[1]);
        let (ket, ket_q) = (&ket_shell[0], &ket_shell[1]);
        let (lj, li) = (bra.angular, ket.angular);
        let scale = |block: Array2<Real>| {
            if lj >= 3 || li >= 3 {
                return block;
            }
            let mut full = Array2::zeros((SMAP[lj + 1], SMAP[li + 1]));
            full.slice_mut(s![SMAP[lj].., SMAP[li]..]).assign(&block);
            diat_trafo_gxtb_ordered(&mut full, &vector, sigma, pi, delta, lj + 1, li + 1);
            full.slice(s![SMAP[lj].., SMAP[li]..]).to_owned()
        };
        let measure = |block: &Array2<Real>| {
            density
                .iter()
                .zip(block)
                .map(|(&p, &s)| p * s)
                .sum::<Real>()
        };
        let gradient = |l, k| overlap_grad_cgto_gxtb_ordered(l, k, r2, &vector, cutoff);
        let (s, ds) = gradient(bra, ket);
        let descriptor = |l,k| if hessian_requested {
            let (value,change)=gradient(l,k);
            (value,Some(change))
        } else { (overlap_cgto(l,k,r2,&vector,cutoff),None) };
        let (bq, dbq) = descriptor(bra_q, ket);
        let (kq, dkq) = descriptor(bra, ket_q);
        let dd = hessian_requested.then(||crate::integral::overlap::overlap_curvature_cgto(bra, ket, vector, cutoff)).transpose()?;
        let mut out = ScaledOverlapCurvature::default();
        if hessian_requested {
            for (a, b, l, k) in [
                (3, 3, &bra_shell[2], ket),
                (4, 3, bra_q, ket_q),
                (4, 4, bra, &ket_shell[2]),
            ] {
                let value = measure(&scale(overlap_cgto(l, k, r2, &vector, cutoff)));
                out.second[a][b] = value;
                out.second[b][a] = value;
            }
        }
        let s = scale(s);
        let bq = scale(bq);
        let kq = scale(kq);
        out.value = measure(&s);
        out.first[3] = measure(&bq);
        out.first[4] = measure(&kq);
        if lj >= 3 || li >= 3 {
            for a in 0..3 {
                out.first[a] = measure(&ds[a]);
                let Some(dd)=&dd else {continue};
                for (b, grad) in [(3, dbq.as_ref().unwrap()), (4, dkq.as_ref().unwrap())] {
                    let v = measure(&grad[a]);
                    out.second[a][b] = v;
                    out.second[b][a] = v;
                }
                for b in 0..3 {
                    out.second[a][b] = measure(&dd[a][b]);
                }
            }
            let [x, y, z] = ds;
            out.blocks = [x, y, z, bq, kq];
            out.block = s;
            return Ok(out);
        }
        let radial = |blocks: &[Array2<Real>; 3]| {
            let mut result = Array2::zeros(blocks[0].dim());
            for (b, &u) in blocks.iter().zip(unit.iter()) {
                result.scaled_add(u, b);
            }
            scale(result)
        };
        let sr = radial(&ds);
        let second = dd.map(|dd| {
            let mut srr = Array2::zeros(s.dim());
            for a in 0..3 {
                for b in 0..3 { srr.scaled_add(unit[a]*unit[b], &dd[a][b]); }
            }
            (scale(srr),[radial(dbq.as_ref().unwrap()),radial(dkq.as_ref().unwrap())])
        });

        // Rotate the axial operator with the bond. The equal-m real harmonic
        // pairs share one scale, so the result is independent of the transverse frame.
        let rotate = |omega: Vector3<Real>, block: &Array2<Real>| {
            let mut result = Array2::zeros(block.dim());
            for a in 0..3 {
                result.scaled_add(omega[a], &generators[lj][a].dot(block));
                result.scaled_add(-omega[a], &block.dot(&generators[li][a]));
            }
            result
        };
        let axes = [Vector3::x(), Vector3::y(), Vector3::z()];
        let omega = axes.map(|e| unit.cross(&e) / r);
        let tangent = std::array::from_fn::<_, 3, _>(|a| &sr * unit[a] + rotate(omega[a], &s));
        for a in 0..3 {
            out.first[a] = measure(&tangent[a]);
            let Some((srr,srq))=&second else {continue};
            for (b, q) in [&bq, &kq].into_iter().enumerate() {
                let v = measure(&(&srq[b] * unit[a] + rotate(omega[a], q)));
                out.second[a][b + 3] = v;
                out.second[b + 3][a] = v;
            }
            for b in 0..3 {
                let du = (axes[b] - unit * unit[b]) / r;
                let dw = (du.cross(&axes[a]) - omega[a] * unit[b]) / r;
                let dd = &sr * du[a]
                    + srr * (unit[a] * unit[b])
                    + rotate(omega[b], &sr) * unit[a]
                    + rotate(dw, &s)
                    + rotate(omega[a], &tangent[b]);
                out.second[a][b] = measure(&dd);
            }
        }
        let [x, y, z] = tangent;
        out.blocks = [x, y, z, bq, kq];
        out.block = s;
        Ok(out)
    }

    fn rotation_generators(angular: usize) -> [Array2<Real>; 3] {
        let xyz = [Vector3::x(), Vector3::y(), Vector3::z()];
        let s = 3.0_f64.sqrt() * 0.5;
        let quadrupoles = [
            Matrix3::new(0.0, s, 0.0, s, 0.0, 0.0, 0.0, 0.0, 0.0),
            Matrix3::new(0.0, 0.0, 0.0, 0.0, 0.0, s, 0.0, s, 0.0),
            Matrix3::from_diagonal(&Vector3::new(-0.5, -0.5, 1.0)),
            Matrix3::new(0.0, 0.0, s, 0.0, 0.0, 0.0, s, 0.0, 0.0),
            Matrix3::from_diagonal(&Vector3::new(s, -s, 0.0)),
        ];
        xyz.map(|axis| {
            let rotation = axis.cross_matrix();
            match angular {
                0 => Array2::zeros((1, 1)),
                1 => {
                    let order = [1, 2, 0];
                    Array2::from_shape_fn((3, 3), |(i, j)| rotation[(order[i], order[j])])
                }
                _ => Array2::from_shape_fn((5, 5), |(i, j)| {
                    let derivative = rotation * quadrupoles[j] - quadrupoles[j] * rotation;
                    quadrupoles[i].component_mul(&derivative).sum() / 1.5
                }),
            }
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn periodic_eht_curvature_matches_the_analytical_gradient() {
            use crate::multicharge::eeqbc2025::Eeqbc2025PeriodicSolveInput;
            use crate::xtb::gxtb::model::{
                gxtb_h0_shell_selfenergy_from_internal_cn,
                gxtb_internal_coordination_numbers_with_derivatives,
            };
            use crate::xtb::gxtb::Model;
            use crate::xtb::qvszp::{descriptor_response, molecular_shell_derivatives};
            use mctc::io::{Element, Lattice, PeriodicBoundary};
            use mctc::lattice::lattice_array;

            let structure = Structure::new(
                vec![Element::O, Element::H, Element::H],
                vec![
                    [0.2, 0.3, 0.0].into(),
                    [1.5, 0.1, 1.2].into(),
                    [-1.0, 0.4, 1.1].into(),
                ],
            )
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::new(7.1, 0.2, 0.3, 0.0, 8.1, 0.4, 0.0, 0.0, 8.8)),
                PeriodicBoundary::Bulk,
            );
            let model = Model::from_gxtb_tables(&structure).unwrap();
            let prepared = model
                .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
                .unwrap();
            let basis = &prepared.h0_basis;
            let state = &prepared.state;
            let lattice = lattice_array(structure.lattice.as_ref().unwrap());
            let charge = model
                .eeqbc2025()
                .periodic_cartesian_charge_response(
                    Eeqbc2025PeriodicSolveInput {
                        positions: state.positions(),
                        lattice: lattice.view(),
                        periodic: [true; 3],
                        external_potential: None,
                        total_charge: 0.0,
                    },
                    model.eeqbc2025_parameters(),
                )
                .unwrap();
            let [_, descriptors] =
                descriptor_response(&structure, state.translations(), &charge).unwrap();
            let shells =
                molecular_shell_derivatives(&structure, basis, &descriptors.effective, true).unwrap();
            let moving = MolecularBasisDerivatives {
                descriptors: descriptors.into(),
                shells,
            };
            let h0 = CoreHamiltonian::new_gxtb(&structure, basis).unwrap();
            let cutoff = prepared.acp_basis.realspace_cutoff(None);
            let levels =
                gxtb_h0_shell_selfenergy_from_internal_cn(&h0, basis, &structure, state).unwrap();
            let dsedcn = (0..basis.nsh)
                .map(|s| {
                    let atom = basis.sh2at[s];
                    -h0.kcn[[s - basis.ish_at[atom], basis.atom_types[atom]]]
                })
                .collect::<Vec<_>>();
            let (_, cn_first, _) = gxtb_internal_coordination_numbers_with_derivatives(
                &structure,
                state.translations(),
            )
            .unwrap();
            let density =
                Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| (i + j + 1) as Real * 0.07);
            let (term, cn_adjoint, _) = gxtb_eht_cartesian_curvature(
                &h0,
                &structure,
                basis,
                &moving,
                density.view(),
                cn_first.view(),
                &levels,
                cutoff,
                true,
            )
            .unwrap();
            let context =
                build_hamiltonian_derivative_context_with_cutoff(&structure, basis, cutoff)
                    .unwrap();
            let weight = HamiltonianMatrixInput::materialized(&density);
            let reference = h0
                .gxtb_fixed_density_eht_derivative_components(
                    &structure, &context, basis, weight, &levels, &dsedcn,
                )
                .unwrap();
            let coefficients = (0..structure.natoms)
                .map(|atom| {
                    let start = basis.ish_at[atom];
                    moving.shells[start..start + basis.nsh_at[atom]]
                        .iter()
                        .map(|shell| shell[1].clone())
                        .collect()
                })
                .collect::<Vec<Vec<_>>>();
            let coefficient_adjoint = gxtb_eht_image_basis_response(
                &h0,
                &structure,
                basis,
                &context,
                weight,
                &levels,
                &coefficients,
            )
            .unwrap();
            let energy = (&density * &prepared.one_electron.h_eht).sum();
            assert!((term.energy - energy).abs() < 1.0e-12);
            let mut isolated = structure.clone();
            isolated.periodic = PeriodicBoundary::None;
            isolated.lattice = None;
            let no_images = h0
                .build_gxtb_hamiltonian_only_at_cutoff(&isolated, basis, &levels, cutoff)
                .unwrap();
            assert!((energy - (&density * &no_images).sum()).abs() > 1.0e-5);
            assert!((&cn_adjoint - &reference.cn_shell_energy_d_edcn)
                .iter()
                .all(|v| v.abs() < 1.0e-12));
            assert!(term.hessian.iter().any(|v| v.abs() > 1.0e-5));
            for x in 0..9 {
                let a = x % 3;
                let i = x / 3;
                let expected = reference.scaled_overlap.gradient[[i, a]]
                    + reference.shell_distance_polynomial.gradient[[i, a]]
                    + (0..3)
                        .map(|j| {
                            reference.cn_shell_energy_d_edcn[j] * cn_first[[a, i, j]]
                                + coefficient_adjoint[j] * moving.descriptors.first[[j, x]]
                        })
                        .sum::<Real>();
                assert!((term.gradient[x] - expected).abs() < 1.0e-11);
                for b in 0..3 {
                    let translation: Real = (0..3).map(|j| term.hessian[[x, 3 * j + b]]).sum();
                    assert!(translation.abs() < 1.0e-12);
                }
                for y in 0..x {
                    assert!((term.hessian[[x, y]] - term.hessian[[y, x]]).abs() < 1.0e-12);
                }
            }
        }

        fn primitive(l: usize, exponent: Real) -> Cgto {
            Cgto {
                angular: l,
                nprim: 1,
                exponents: vec![exponent],
                coefficients: vec![1.0],
                gamma: 0.0,
            }
        }

        #[test]
        fn eht_pd_curvature_matches_released_angular_gradient() {
            let p = primitive(1, 0.33);
            let d = primitive(2, 0.52);
            let vector = [0.73, -0.41, 1.29];
            let r2 = vector.iter().map(|x| x * x).sum();
            let scale = [1.37, 0.83, 1.11];
            let cutoff = 10.0;
            let (overlap, gradient) = overlap_grad_cgto_gxtb_ordered(&p, &d, r2, &vector, cutoff);
            let mut full_overlap = Array2::zeros((4, 9));
            let mut full_gradient = Array3::zeros((3, 4, 9));
            full_overlap.slice_mut(s![1.., 4..]).assign(&overlap);
            for (a, block) in gradient.iter().enumerate() {
                full_gradient.slice_mut(s![a, 1.., 4..]).assign(block);
            }
            diat_trafo_grad_tblite_source(
                &mut full_overlap,
                &mut full_gradient,
                &vector,
                scale[0],
                scale[1],
                scale[2],
                2,
                3,
            );
            let density =
                Array2::from_shape_fn((3, 5), |(i, j)| ((3 * i + 5 * j + 1) as Real).sin());
            let response = scaled_overlap_curvature(
                &[p.clone(), p.clone(), p],
                &[d.clone(), d.clone(), d],
                vector.into(),
                scale,
                &[0, 1, 2].map(rotation_generators),
                cutoff,
                density.view(),
                true,
            )
            .unwrap();
            for a in 0..3 {
                let expected = (&full_gradient.slice(s![a, 1.., 4..]) * &density).sum();
                assert!(expected.abs() > 1e-3);
                assert!(
                    (response.first[a] - expected).abs() < 1e-12,
                    "axis {a}: {} vs {expected}",
                    response.first[a]
                );
                for b in 0..3 {
                    assert!((response.second[a][b] - response.second[b][a]).abs() < 1e-12);
                }
            }
        }

        #[test]
        fn eht_ds_curvature_matches_gaussian_product_identity() {
            let alpha = 0.52;
            let beta = 0.33;
            let d = primitive(2, alpha);
            let s = primitive(0, beta);
            let vector = [0.73, -0.41, 1.29];
            let sigma = 1.37;
            let cutoff = 10.0;
            let axial = overlap_cgto(&d, &s, 1.0, &[0.0, 0.0, 1.0], cutoff);
            let mut density = Array2::zeros((5, 1));
            density[[2, 0]] = 1.0;
            let response = scaled_overlap_curvature(
                &[d.clone(), d.clone(), d],
                &[s.clone(), s.clone(), s],
                vector.into(),
                [sigma, 0.83, 1.11],
                &[0, 1, 2].map(rotation_generators),
                cutoff,
                density.view(),
                true,
            )
            .unwrap();
            // The trace-free d(z²) harmonic removes the Gaussian variance.
            // The remaining polynomial evaluates at the Gaussian product center.
            let eta = alpha * beta / (alpha + beta);
            let prefactor = sigma * axial[[2, 0]] * eta.exp();
            for a in 0..3 {
                for b in 0..3 {
                    let [x, y, z] = std::array::from_fn(|i| HyperDual {
                        value: vector[i],
                        x: Real::from(i == a),
                        y: Real::from(i == b),
                        xy: 0.0,
                    });
                    let expected = (-(x * x + y * y + z * z) * eta).exp()
                        * (z * z - (x * x + y * y) * 0.5)
                        * prefactor;
                    assert!((response.value - expected.value).abs() < 1e-12);
                    assert!((response.first[a] - expected.x).abs() < 1e-12);
                    assert!((response.second[a][b] - expected.xy).abs() < 1e-12);
                }
            }
        }
    }
}
pub(crate) use self::eht_curvature::gxtb_eht_cartesian_curvature;
