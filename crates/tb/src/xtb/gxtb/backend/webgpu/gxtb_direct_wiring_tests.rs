//! Production topology and accepted-source handoff regression.
use super::*;
use crate::container::ContainerCache;
use crate::disp::D4Dispersion;
use crate::xtb::gxtb::response::resident::Builder;
use mctc::io::{read_structure, CoordinateUnit};

#[test]
fn direct_wiring_classical_intermediates_match_cpu_owners() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity_systems/TiO2_rutile.poscar");
    let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    structure.positions[2].x += 0.037;
    structure.positions[4].y -= 0.021;
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let mut prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    prepared.device_one_electron = Some(context.prepare_periodic_one_electron_f32(
        &model, &structure, &prepared.state, &prepared.h0_basis, &prepared.acp_basis,
    ).unwrap());
    let basis = &prepared.acp_basis;
    let cn = prepared.state.coordination_numbers().internal();
    let sources = Sources::new(basis.nao(), basis.nsh, structure.natoms, structure.natoms).unwrap();
    let rows = Rows::new(structure.natoms).unwrap();
    let mut reference = Builder::new(sources.len, rows.len).unwrap();
    let rep = model.repulsion();
    crate::repulsion::gxtb::add_periodic_resident_repulsion_response(
        prepared.state.positions(),
        model.element_ids(),
        model.atomic_numbers(),
        cn,
        &rep.element.rep_alpha,
        &rep.element.rep_cn,
        prepared.state.translations(),
        &rep.parameters,
        sources,
        rows,
        &mut reference,
    )
    .unwrap();
    let mut tb = model
        .shell_tb_runtime_from_pre_scf_state(&structure, basis, &prepared.state)
        .unwrap();
    tb.add_periodic_resident_response(&structure, basis, cn, sources, rows, &mut reference)
        .unwrap();
    model
        .aes_from_pre_scf_state_with_gxtb_defaults(&structure, &prepared.state)
        .unwrap()
        .add_periodic_resident_response(&structure, cn, sources, rows, &mut reference)
        .unwrap();
    let (d4_cn, d4_lattice) = D4Dispersion::from_gxtb(&structure)
        .add_periodic_resident_response(
            &structure,
            &mut ContainerCache::new(),
            sources,
            rows,
            &mut reference,
        )
        .unwrap();
    use crate::xtb::h0::{
        add_gxtb_resident_anisotropy_response, add_gxtb_resident_h0_response,
        build_hamiltonian_derivative_context, CoreHamiltonian,
    };
    let h0_basis = &prepared.h0_basis;
    let h0 = CoreHamiltonian::new_gxtb(&structure, h0_basis).unwrap();
    let selfenergy = crate::xtb::gxtb::model::gxtb_h0_shell_selfenergy_from_internal_cn(
        &h0,
        h0_basis,
        &structure,
        &prepared.state,
    )
    .unwrap();
    let selfenergy_cn = (0..h0_basis.nsh)
        .map(|s| {
            let a = h0_basis.sh2at[s];
            -h0.kcn[[s - h0_basis.ish_at[a], h0_basis.atom_types[a]]]
        })
        .collect::<Vec<_>>();
    let context_h0 = build_hamiltonian_derivative_context(&structure, h0_basis, 1.0e-8).unwrap();
    add_gxtb_resident_h0_response(
        &h0,
        &structure,
        h0_basis,
        basis,
        &context_h0,
        &selfenergy,
        &selfenergy_cn,
        prepared.state.h0_qvszp_effective_charges(),
        prepared.state.qvszp_effective_charges(),
        sources,
        rows,
        &mut reference,
    )
    .unwrap();
    let mut anisotropy = Builder::new(rows.len, rows.final_len()).unwrap();
    add_gxtb_resident_anisotropy_response(
        &structure,
        basis,
        sources,
        rows,
        &mut reference,
        &mut anisotropy,
    )
    .unwrap();
    let anisotropy = anisotropy.finish().unwrap();
    let mut descriptor_chain = Builder::new(rows.len, rows.final_len()).unwrap();
    crate::xtb::gxtb::response::geometry::add_basis_descriptor_jacobian(
        &model,
        &prepared,
        &structure,
        rows,
        &mut descriptor_chain,
    )
    .unwrap();
    let descriptor_chain = descriptor_chain.finish().unwrap();
    let reference = reference.finish().unwrap();
    let d4 = D4Dispersion::from_gxtb(&structure)
        .prepare_d4srev_resident_f32(&structure, &mut ContainerCache::new())
        .unwrap();
    // This heteronuclear fixture distinguishes the energy owner's erf CN
    // from the historical EN-weighted diagnostic channel in prepared.state.
    assert!(d4.direct_coordination_numbers.iter().zip(prepared.state.coordination_numbers().d4s_rev())
        .any(|(&a, &b)| (f64::from(a)-b).abs() > 1.0e-2));
    let input = context
        .create_output::<[f32; 2]>("wiring accepted sources", sources.len)
        .unwrap();
    let output = context
        .create_output::<[f32; 2]>("wiring intermediate rows", rows.len)
        .unwrap();
    let final_output = context
        .create_output::<[f32; 2]>("wiring final observables", rows.final_len())
        .unwrap();
    let periodic = PeriodicD4::new(&context, &model, &prepared, &structure, &D4Dispersion::from_gxtb(&structure)).unwrap();
    let mut encoder = context.device.create_command_encoder(&Default::default());
    periodic.encode(&context, &mut encoder);
    let nat = structure.natoms;
    let status = &prepared.device_one_electron.as_ref().unwrap().periodic_geometry.as_ref().unwrap().descriptors.status;
    context.begin_readback_many(encoder, &[(&periodic.matrix, nat*nat*4), (&periodic.atm, 256*nat), (status,4)], "periodic D4 reference")
        .unwrap().wait_decode(|bytes| {
            assert_eq!(pod_slice_from_bytes::<u32>(bytes[2],1,"D4 status")?[0],0);
            let matrix = pod_slice_from_bytes::<f32>(bytes[0],nat*nat,"D4 matrix")?;
            assert!(d4.kernel_matrix[0].abs() > 1e-7);
            for (&actual,&expected) in matrix.iter().zip(&d4.kernel_matrix) {
                assert!((actual-expected).abs() < 2e-8+5e-5*expected.abs(), "D4 matrix {actual} != {expected}");
            }
            let records = pod_slice_from_bytes::<[f32;32]>(bytes[1],2*nat,"D4 ATM")?;
            for (atom, &expected) in d4.periodic_atm.as_ref().unwrap().iter().enumerate() {
                let actual=f64::from(records[atom][11])+f64::from(records[nat+atom][11]);
                assert!((actual-expected).abs() < 2e-9+5e-5*expected.abs(), "D4 ATM {atom}: {actual} != {expected}");
            }
            Ok(())
        }).unwrap();
    let mut graph = PhysicalResponse::new(
        &context,
        &model,
        &prepared,
        &structure,
        &periodic,
        sources,
        &input,
        rows,
        &output,
        &final_output,
        None,
        1.0e-8,
    )
    .unwrap();
    let mut valid_sources = Vec::new();
    let mut valid_output = Vec::new();
    for moments in [false, true] {
        let mut values = vec![0.0; sources.len];
        values[0] = 1.0;
        for atom in 0..structure.natoms {
            let q = f64::from((0.13 * (atom as f32 - 2.1)).sin());
            values[sources.atom_charge + atom] = q;
            let [a, b, c, d] = d4.charge_parameters[atom].map(f64::from);
            values[sources.d4_weight + atom] = a + b * (c * q + d).tanh();
            let z = model.atomic_numbers()[atom] - 1;
            values[sources.repulsion_scale + atom] = f64::from(rep.element.rep_zeff[z] as f32)
                * (1.0 - f64::from(rep.element.rep_q[z] as f32) * q);
            if moments {
                for c in 0..3 {
                    values[sources.dipole + 3 * atom + c] =
                        f64::from(0.13 * ((1 + c + 3 * atom) as f32 * 0.7).cos());
                }
                for c in 0..6 {
                    values[sources.quadrupole + 6 * atom + c] =
                        f64::from(0.07 * ((1 + c + 6 * atom) as f32 * 0.31).sin());
                }
            }
        }
        for shell in 0..basis.nsh {
            let q = f64::from(0.17 * ((shell + 1) as f32 * 0.23).cos());
            values[sources.shell_charge + shell] = q;
            values[sources.squared_shell_charge + shell] = q * q;
            values[sources.switched_shell_charge + shell] = q
                * crate::xtb::gxtb::charge::gxtb_tb1_discontinuity_switch(
                    values[sources.atom_charge + basis.sh2at[shell]],
                );
        }
        if moments {
            for row in 0..basis.nao() {
                for col in 0..basis.nao() {
                    values[sources.p(row, col)] =
                        f64::from(0.11 * ((row + col + 1) as f32 * 0.19).cos());
                    values[sources.w(row, col)] =
                        f64::from(0.07 * ((row + col + 2) as f32 * 0.13).sin());
                }
            }
            for s in 0..basis.nsh {
                values[sources.scalar_potential + s] =
                    f64::from(0.021 * ((s + 1) as f32 * 0.17).sin());
            }
            for c in 0..3 * structure.natoms {
                values[sources.dipole_potential + c] =
                    f64::from(0.031 * ((c + 2) as f32 * 0.29).sin());
            }
            for c in 0..6 * structure.natoms {
                values[sources.quadrupole_potential + c] =
                    f64::from(0.017 * ((c + 3) as f32 * 0.23).cos());
            }
        }
        let packed = values
            .iter()
            .map(|&v| {
                let hi = v as f32;
                [hi, (v - f64::from(hi)) as f32]
            })
            .collect::<Vec<_>>();
        context.write_buffer(&input, 0, bytemuck::cast_slice(&packed));
        let before = context.telemetry.snapshot();
        let mut encoder = context.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&output, 0, None);
        encoder.copy_buffer_to_buffer(&input, 0, &output, 0, 8);
        let encoder = graph.encode(&context, encoder);
        let actual = context
            .begin_readback_many(
                encoder,
                &[(&output, rows.len * 8), (&graph.status, 4)],
                "wiring reference rows",
            )
            .unwrap()
            .wait_decode(|s| {
                assert_eq!(pod_slice_from_bytes::<u32>(s[1], 1, "status")?[0], 0);
                Ok(pod_slice_from_bytes::<[f32; 2]>(s[0], rows.len, "rows")?
                    .iter()
                    .map(|v| f64::from(v[0]) + f64::from(v[1]))
                    .collect::<Vec<_>>())
            })
            .unwrap();
        let io = context.telemetry.snapshot().delta_since(before);
        assert_eq!(io.dispatches as usize, graph.steps.len());
        if std::env::var_os("CTB_STRESS_STAGE_DIAGNOSTIC").is_some() {
            let mut previous = [0.0; 9];
            for &(label, end) in &graph.stress_stages {
                let mut encoder = context.device.create_command_encoder(&Default::default());
                encoder.clear_buffer(&output, 0, None);
                encoder.clear_buffer(&graph.status, 0, None);
                encoder.copy_buffer_to_buffer(&input, 0, &output, 0, 8);
                for (index,step) in graph.steps[..end].iter().enumerate() {
                    step.encode(&context, &mut encoder);
                    if (index+1)%128==0 {
                        context.queue.submit(Some(encoder.finish()));
                        encoder=context.device.create_command_encoder(&Default::default());
                    }
                }
                let sigma = context.begin_readback_many(encoder, &[(&output, rows.len * 8)], "stress stage")
                    .unwrap().wait_decode(|s| {
                        let data = pod_slice_from_bytes::<[f32; 2]>(s[0], rows.len, "stage")?;
                        Ok(std::array::from_fn::<_, 9, _>(|c| f64::from(data[rows.post_sigma+c][0])+f64::from(data[rows.post_sigma+c][1])))
                    }).unwrap();
                let delta = std::array::from_fn::<_, 9, _>(|c| sigma[c]-previous[c]);
                eprintln!("STRESS_STAGE {label} delta={delta:?}");
                previous = sigma;
            }
        }
        let mut expected = reference.evaluate(&values);
        expected[0] = 1.0;
        let acp_owner=crate::xtb::acp::AcpModel::new(crate::xtb::acp::AcpParameters::from_gxtb_tables()).unwrap();
        let p=ndarray::Array2::from_shape_fn((basis.nao,basis.nao),|(i,j)|nalgebra::Complex::new(values[sources.p(i,j)],0.0));
        let mesh=crate::xtb::gxtb::exchange::bloch::Mesh::new([1;3]).unwrap();
        let derivative_basis=crate::xtb::qvszp::qvszp_descriptor_derivative_cgtos(&structure,prepared.state.qvszp_effective_charges(),false).unwrap();
        let acp=acp_owner.periodic_bloch_response_with_basis(&structure,basis,cn,&mesh,&[p],Some(&derivative_basis)).unwrap();
        if std::env::var_os("CTB_STRESS_STAGE_DIAGNOSTIC").is_some(){eprintln!("STRESS_CPU_ACP {:?}",acp.deformation_derivative);}
        for a in 0..structure.natoms {
            for c in 0..3 {expected[rows.post_gradient+3*a+c]+=acp.gradient[[a,c]];}
            expected[rows.post_cn+a]+=acp.coordination_number_derivative[a];
            expected[rows.normal_qeff+a]+=acp.basis_coefficient_derivative[a];
        }
        for a in 0..3{for b in 0..3{expected[rows.post_sigma+3*a+b]+=acp.deformation_derivative[[a,b]];}}
        // Replace the historical SD/DD/SQ sparse oracle with the independent
        // complete physical AES owner, including the DQ/QQ geometry and CN chain.
        let aes_owner = model.aes_from_pre_scf_state_with_gxtb_defaults(&structure, &prepared.state).unwrap();
        let mut old_aes = Builder::new(sources.len, rows.len).unwrap();
        aes_owner.add_periodic_resident_response(&structure, cn, sources, rows, &mut old_aes).unwrap();
        let old_aes = old_aes.finish().unwrap().evaluate(&values);
        let mu = ndarray::Array2::from_shape_fn((3, structure.natoms), |(c,a)| values[sources.dipole+3*a+c]);
        let quad = ndarray::Array2::from_shape_fn((6, structure.natoms), |(c,a)| values[sources.quadrupole+6*a+c]);
        let full_aes = aes_owner.periodic_rank_gradient_sigma_and_scale_adjoints(&structure,
            &values[sources.atom_charge..sources.atom_charge+structure.natoms], &mu, &quad).unwrap();
        let scale_cn = crate::xtb::gxtb::multipole::electrostatics::gxtb_aes_dipole_response_scale_cn_derivatives(&structure, cn).unwrap();
        for a in 0..structure.natoms {
            for c in 0..3 { expected[rows.pre_gradient+3*a+c] += full_aes.gradient.iter().map(|g|g[[a,c]]).sum::<f64>()-old_aes[rows.pre_gradient+3*a+c]; }
            expected[rows.pre_cn+a] += scale_cn[a]*full_aes.scale_adjoint.iter().map(|v|v[a]).sum::<f64>()-old_aes[rows.pre_cn+a];
        }
        // Linear programs multiply by their explicit constant source at slot zero.
        let mut jacobian_input = expected.clone();
        jacobian_input[0] = 1.0;
        let field_response = anisotropy.evaluate(&jacobian_input);
        let descriptor_response = descriptor_chain.evaluate(&jacobian_input);
        for atom in 0..structure.natoms {
            for axis in 0..3 {
                expected[rows.post_gradient + 3 * atom + axis] +=
                    descriptor_response[1 + 3 * atom + axis];
            }
        }
        for c in 0..9 {
            expected[rows.post_sigma + c] += descriptor_response[1 + 3 * structure.natoms + c];
        }
        for atom in 0..structure.natoms {
            for axis in 0..3 {
                expected[rows.post_gradient + 3 * atom + axis] +=
                    field_response[1 + 3 * atom + axis];
            }
        }
        let internal = prepared.internal_coordination_derivatives.as_ref().unwrap();
        let cartesian = internal.cartesian_derivatives();
        let lattice = internal.lattice_derivatives();
        for moved in 0..structure.natoms {
            for axis in 0..3 {
                expected[rows.pre_gradient + 3 * moved + axis] += (0..structure.natoms)
                    .map(|source| {
                        expected[rows.pre_cn + source] * cartesian[[axis, moved, source]]
                            + expected[rows.d4_cn + source] * d4_cn[[axis, moved, source]]
                    })
                    .sum::<f64>();
                expected[rows.post_gradient + 3 * moved + axis] += (0..structure.natoms)
                    .map(|source| {
                        expected[rows.post_cn + source] * cartesian[[axis, moved, source]]
                    })
                    .sum::<f64>();
            }
        }
        // The historical sparse reference above supplied only Cartesian/CN
        // rows for TB/AES/D4 and anisotropy. Obtain physical virials directly
        // from their independently implemented f64 owners, not GPU records.
        let nat = structure.natoms;
        let qat = ndarray::Array1::from_vec(values[sources.atom_charge..sources.atom_charge + nat].to_vec());
        let qsh = ndarray::Array1::from_vec(values[sources.shell_charge..sources.shell_charge + basis.nsh].to_vec());
        let zero_cartesian = ndarray::Array3::zeros((3, nat, nat));
        let zero_lattice = ndarray::Array3::zeros((3, 3, nat));
        let tb_response = tb.fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
            &structure, basis, cn, zero_cartesian.view(), zero_lattice.view(), qat.view(), qsh.view(),
        ).unwrap();
        let dipoles = ndarray::Array2::from_shape_fn((3, nat), |(axis, atom)| values[sources.dipole + 3 * atom + axis]);
        let quadrupoles = ndarray::Array2::from_shape_fn((6, nat), |(axis, atom)| values[sources.quadrupole + 6 * atom + axis]);
        let aes_response = model.aes_from_pre_scf_state_with_gxtb_defaults(&structure, &prepared.state).unwrap()
            .periodic_rank_gradient_sigma_and_scale_adjoints(&structure, qat.as_slice().unwrap(), &dipoles, &quadrupoles).unwrap();
        let mut d4_cache = ContainerCache::new();
        let d4_owner = D4Dispersion::from_gxtb(&structure);
        let (_, atm_sigma) = d4_owner.non_scf_gradient_sigma(&structure, &mut d4_cache).unwrap();
        let mut state = crate::electronic::ElectronicState::default();
        state.qat = vec![qat];
        let (_, pair_sigma) = d4_owner.scf_gradient_sigma(&structure, &mut d4_cache, &state).unwrap();
        let adjoints = ndarray::Array2::from_shape_fn((nat, 3), |(atom, axis)| expected[rows.anisotropy_adjoint + 3 * atom + axis]);
        let anisotropy_response = crate::xtb::h0::gxtb_h0_anisotropy_field_gradient(&structure, adjoints.view()).unwrap();
        if std::env::var_os("CTB_STRESS_STAGE_DIAGNOSTIC").is_some() {
            eprintln!("STRESS_CPU tb={:?} aes={:?} d4={:?} anisotropy={:?}", tb_response.total_sigma,
                aes_response.sigma, &atm_sigma + &pair_sigma, anisotropy_response.sigma);
            let internal_sigma = ndarray::Array2::from_shape_fn((3,3), |(a,b)| (0..nat).map(|s|
                (expected[rows.pre_cn+s]+expected[rows.post_cn+s])*lattice[[a,b,s]]).sum::<f64>());
            let actual_internal_sigma = ndarray::Array2::from_shape_fn((3,3), |(a,b)| (0..nat).map(|s|
                (actual[rows.pre_cn+s]+actual[rows.post_cn+s])*lattice[[a,b,s]]).sum::<f64>());
            let actual_d4_sigma = ndarray::Array2::from_shape_fn((3,3), |(a,b)| (0..nat).map(|s|
                actual[rows.d4_cn+s]*d4_lattice[[a,b,s]]).sum::<f64>());
            eprintln!("STRESS_CN expected_internal={internal_sigma:?} actual_internal={actual_internal_sigma:?} actual_d4_cpu_jac={actual_d4_sigma:?}");
            eprintln!("STRESS_D4_CN actual={:?} expected_pair_only={:?}", &actual[rows.d4_cn..rows.d4_cn+nat], &expected[rows.d4_cn..rows.d4_cn+nat]);
        }
        for axis in 0..3 {
            for other in 0..3 {
                expected[rows.post_sigma + 3 * axis + other] += tb_response.total_sigma[[axis, other]]
                    + aes_response.sigma.iter().map(|s| s[[axis, other]]).sum::<f64>()
                    + atm_sigma[[axis, other]] + pair_sigma[[axis, other]]
                    + anisotropy_response.sigma[[axis, other]]
                    + (0..nat).map(|source| (expected[rows.pre_cn + source] + expected[rows.post_cn + source])
                        * lattice[[axis, other, source]]).sum::<f64>();
            }
        }
        let mut maximum = 0.0_f64;
        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            // The legacy ATM oracle includes its CN chain in the Cartesian rows.
            if (rows.d4_cn..rows.d4_cn + structure.natoms).contains(&i) {
                continue;
            }
            let error = (a - e).abs();
            maximum = maximum.max(error);
            if error > 2.0e-6 {
                eprintln!("WIRING_ROW moments={moments} row={i} actual={a:e} expected={e:e} error={error:e}");
            }
        }
        eprintln!("WIRING_CLASSICAL moments={moments} maximum={maximum:e}");
        assert!(
            maximum < 1.0e-5,
            "classical production wiring error {maximum:e}"
        );
        valid_sources = packed;
        valid_output = actual;
    }
    // A bad accepted source must set a terminal error; the next valid replay
    // clears every status and scratch owner and produces the original result.
    let mut invalid = valid_sources.clone();
    invalid[sources.atom_charge] = [f32::NAN, 0.0];
    for (label, packed) in [("invalid", &invalid), ("recovered", &valid_sources), ("rebuilt", &valid_sources)] {
        if label == "rebuilt" {
            // Reassemble the geometry owners once as an independent replay
            // oracle: cached and recomputed responses must match bitwise.
            let mut encoder = context.device.create_command_encoder(&Default::default());
            prepared.device_one_electron.as_ref().unwrap().periodic_geometry.as_ref().unwrap()
                .descriptors.encode(&context, &mut encoder);
            context.submit(encoder.finish());
        }
        context.write_buffer(&input, 0, bytemuck::cast_slice(packed));
        let before = context.telemetry.snapshot();
        let mut encoder = context.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&output, 0, None);
        encoder.copy_buffer_to_buffer(&input, 0, &output, 0, 8);
        let encoder = graph.encode(&context, encoder);
        let (actual, status) = context
            .begin_readback_many(
                encoder,
                &[(&output, rows.len * 8), (&graph.status, 4)],
                "wiring recovery rows",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<[f32; 2]>(s[0], rows.len, "rows")?
                        .iter()
                        .map(|v| f64::from(v[0]) + f64::from(v[1]))
                        .collect::<Vec<_>>(),
                    pod_slice_from_bytes::<u32>(s[1], 1, "status")?[0],
                ))
            })
            .unwrap();
        let io = context.telemetry.snapshot().delta_since(before);
        assert_eq!(io.buffer_allocations, 0);
        assert_eq!(io.pipeline_compilations, 0);
        assert_eq!(io.upload_bytes, 0);
        assert_eq!(io.dispatches as usize, graph.steps.len());
        if label == "invalid" {
            assert_ne!(status, 0);
        } else {
            assert_eq!(status, 0);
            assert_eq!(actual, valid_output);
        }
    }
}

#[test]
fn direct_wiring_final_routes_preserve_short_tail_and_twofold_values() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for nat in [1, 2, 4] {
        let rows = Rows::new(nat).unwrap();
        let mut values = (0..rows.len)
            .map(|i| [0.125 * (i as f32 - 5.0), 1.0e-9 * (i + 1) as f32])
            .collect::<Vec<_>>();
        values[0] = [1.0, 0.0];
        let input = context
            .create_storage("final route input", &values)
            .unwrap();
        let output = context
            .create_output::<[f32; 2]>("final route output and guard", rows.final_len() + 1)
            .unwrap();
        let guard = [123.25, -57.5];
        let mut poison = vec![[f32::NAN; 2]; rows.final_len() + 1];
        poison[rows.final_len()] = guard;
        context.write_buffer(&output, 0, bytemuck::cast_slice(&poison));
        let mut build = Recorder::new(&context).unwrap();
        build
            .gather(
                &final_routes(rows).unwrap(),
                rows.len * 2,
                &input,
                &output,
                false,
            )
            .unwrap();
        let graph = build.finish();
        let value = |i: usize| f64::from(values[i][0]) + f64::from(values[i][1]);
        let mut expected = vec![0.0; rows.final_len()];
        expected[0] = 1.0;
        for atom in 0..nat {
            for axis in 0..3 {
                expected[1 + 3 * atom + axis] = value(rows.pre_gradient + 3 * atom + axis)
                    + value(rows.post_gradient + 3 * atom + axis);
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                // Stress is the accumulated physical strain derivative. Atomic
                // gradient rows are unrelated even for a one- or two-atom cell.
                expected[1 + 3 * nat + 3 * a + b] = value(rows.post_sigma + 3 * a + b);
            }
        }
        for replay in 0..2 {
            let before = context.telemetry.snapshot();
            let encoder = context.device.create_command_encoder(&Default::default());
            let encoder = graph.encode(&context, encoder);
            let actual = context
                .begin_readback_many(
                    encoder,
                    &[(&output, (rows.final_len() + 1) * 8), (&graph.status, 4)],
                    "final route acceptance",
                )
                .unwrap()
                .wait_decode(|s| {
                    assert_eq!(pod_slice_from_bytes::<u32>(s[1], 1, "status")?[0], 0);
                    Ok(pod_slice_from_bytes::<[f32; 2]>(
                        s[0],
                        rows.final_len() + 1,
                        "final values",
                    )?
                    .to_vec())
                })
                .unwrap();
            assert_eq!(actual[rows.final_len()], guard);
            for (a, e) in actual.iter().zip(&expected) {
                assert!((f64::from(a[0]) + f64::from(a[1]) - e).abs() < 1e-12);
            }
            let io = context.telemetry.snapshot().delta_since(before);
            if replay > 0 {
                assert_eq!(io.buffer_allocations, 0);
            }
            assert_eq!(io.pipeline_compilations, 0);
        }
    }
}
