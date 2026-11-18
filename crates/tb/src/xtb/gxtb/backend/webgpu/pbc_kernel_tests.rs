use super::*;
use crate::basis::BasisSet;
use crate::scf::f32_native::{GxtbAesDampingF32, GxtbAesWeightsF32};
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::gxtb;
use crate::xtb::gxtb::multipole::electrostatics::{DampingParameters, Electrostatics, TermWeights};

use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array2};

#[test]
fn periodic_one_electron_includes_image_complete_acp() {
    let context=WebGpuContext::request_blocking().unwrap();
    let structure=Structure::new(vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
        vec![Point3::origin(),Point3::new(1.8,0.1,0.0),Point3::new(-0.5,1.7,0.2)]).unwrap()
        .with_lattice(Lattice::new(Matrix3::new(7.0,0.3,0.2,0.0,8.0,0.4,0.0,0.0,9.0)),PeriodicBoundary::Bulk);
    let model=gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let prepared=model.prepare_pre_scf_components_with_gxtb_defaults(&structure,0.0).unwrap();
    let resident=context.prepare_periodic_one_electron_f32(&model,&structure,&prepared.state,&prepared.h0_basis,&prepared.acp_basis).unwrap();
    let actual=context.readback::<f32>(&resident.hamiltonian,resident.nao*resident.nao,"periodic full H0").unwrap();
    let error=actual.iter().zip(prepared.one_electron.hamiltonian.iter()).map(|(a,b)|(*a as f64-*b).abs()).fold(0.0,f64::max);
    assert!(prepared.one_electron.h_acp.iter().any(|x|x.abs()>1e-4));
    assert!(prepared.one_electron.h_h1_anisotropy.iter().any(|value| value.abs() > 2e-5));
    assert!(error<2e-5,"periodic complete one-electron error {error:e}");
}

#[test]
fn periodic_resident_ewald_matches_independent_f64_nonzero_multipoles() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let charges = [0.31_f32, -0.27];
    let dipoles = [[0.18_f32, -0.07, 0.05], [-0.11, 0.16, 0.09]];
    let quadrupoles = [
        [0.21_f32, 0.03, -0.11, 0.07, -0.04, -0.10],
        [-0.14, 0.08, 0.19, -0.05, 0.06, -0.05],
    ];
    for skew in [0.0, 2.3] {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.4, -0.2)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(
                12.0, skew, 0.0, 0.0, 11.0, 0.7, 0.0, 0.0, 13.0,
            )),
            PeriodicBoundary::Bulk,
        );
        let model = Electrostatics::from_reference_distances_with_dipole_response_scales(
            array![[0.0, 1.1], [1.1, 0.0]],
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::all_multipole_terms(),
            vec![0.73, 1.24],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut expected = ScfPotentialScratch::new(&structure, &basis, 1);
        model
            .accumulate_potential_into(
                &structure,
                &charges.map(f64::from),
                &Array2::from_shape_fn((3, 2), |(c, a)| f64::from(dipoles[a][c])),
                &Array2::from_shape_fn((6, 2), |(c, a)| f64::from(quadrupoles[a][c])),
                &mut expected,
                0,
            )
            .unwrap();
        let values = model.resident_periodic_kernel_f32(&structure).unwrap();
        assert_eq!(values.len(), 2 * 2 * 72);
        assert!(
            values[3..12].iter().any(|value| value.abs() > 1.0e-8),
            "nonzero Ewald self term"
        );
        let reference = model
            .reference_distances()
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        let response = model
            .dipole_response_scales()
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        let damping = model.damping_parameters();
        let weights = model.fock_term_weights();
        let matrix = context
            .gxtb_periodic_aes_kernel_f32(
                &structure,
                &reference,
                &response,
                GxtbAesDampingF32 {
                    amplitudes: [
                        damping.k3 as f32,
                        damping.k5 as f32,
                        damping.k7 as f32,
                        damping.k9 as f32,
                    ],
                    slopes: [
                        damping.k3s as f32,
                        damping.k5s as f32,
                        damping.k7s as f32,
                        damping.k9s as f32,
                    ],
                },
                GxtbAesWeightsF32 {
                    charge_dipole: weights.charge_dipole as f32,
                    dipole_dipole: weights.dipole_dipole as f32,
                    charge_quadrupole: weights.charge_quadrupole as f32,
                    dipole_quadrupole: weights.dipole_quadrupole as f32,
                    quadrupole_quadrupole: weights.quadrupole_quadrupole as f32,
                },
            )
            .unwrap();
        let generated: Vec<f32> = context
            .readback(&matrix, values.len(), "PBC AES generated operator")
            .unwrap();
        let kernel_error = generated
            .iter()
            .zip(&values)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("PBC_AES_STATIC skew={skew} max_kernel_error={kernel_error:e}");
        assert!(
            kernel_error < 2.0e-5,
            "periodic AES static operator error {kernel_error:e}"
        );
        let mut atoms = vec![[[0.0_f32; 4]; 7]; 2];
        for a in 0..2 {
            atoms[a][0][0] = charges[a];
            atoms[a][1][..3].copy_from_slice(&dipoles[a]);
            atoms[a][3].copy_from_slice(&quadrupoles[a][..4]);
            atoms[a][4][..2].copy_from_slice(&quadrupoles[a][4..]);
        }
        let base = [[[0.125_f32; 4]; 6]; 2];
        let params = context.create_uniform("PBC AES test params", &[2_u32, 0, 0, 0]);
        let state = context
            .create_storage("PBC AES test multipoles", &atoms)
            .unwrap();
        let prior = context
            .create_storage("PBC AES prior potential", &base)
            .unwrap();
        let scalar = context
            .create_mutable_readback_storage("PBC AES poisoned scalar", &[f32::NAN; 2])
            .unwrap();
        let output = context
            .create_mutable_readback_storage("PBC AES poisoned output", &[[[f32::NAN; 4]; 6]; 2])
            .unwrap();
        context.dispatch(
            find_kernel("gxtb_scf_periodic_atom_potential_main").unwrap(),
            &[
                (0, &params),
                (2, &state),
                (4, &matrix),
                (5, &prior),
                (6, &scalar),
                (7, &output),
            ],
            [1, 1, 1],
        );
        let actual_scalar: Vec<f32> = context.readback(&scalar, 2, "PBC AES scalar").unwrap();
        let actual: Vec<[[f32; 4]; 6]> =
            context.readback(&output, 2, "PBC AES multipoles").unwrap();
        let close = |x: f32, y: f64| {
            assert!(
                x.is_finite() && y.is_finite() && (f64::from(x) - y).abs() < 2.0e-7,
                "periodic AES f32/f64 {x:e} / {y:e}"
            );
        };
        for a in 0..2 {
            close(actual_scalar[a], expected.vat[[a, 0]]);
            for c in 0..3 {
                close(actual[a][0][c], 0.125 + expected.vdp[[c, a, 0]]);
            }
            for c in 0..6 {
                let (slot, index) = if c < 4 { (2, c) } else { (3, c - 4) };
                close(actual[a][slot][index], 0.125 + expected.vqp[[c, a, 0]]);
            }
            assert_eq!(actual[a][1], base[a][1]);
            assert_eq!(actual[a][4], base[a][4]);
            assert_eq!(actual[a][5], base[a][5]);
        }
    }
    assert!(context
        .install_gxtb_periodic_aes(&[f32::NAN; 18], 1)
        .is_err());
    assert!(context.install_gxtb_periodic_aes(&[], 0).is_err());
}

#[test]
fn periodic_aes_rutile_static_matches_cpu() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity_systems/TiO2_rutile.poscar");
    let structure = mctc::io::read_structure(&path, None, mctc::io::CoordinateUnit::Angstrom)
        .unwrap()
        .central_cell_canonicalized()
        .unwrap();
    let model = Electrostatics::from_gxtb_tables(&structure).unwrap();
    let expected = model.resident_periodic_kernel_f32(&structure).unwrap();
    let reference = model
        .reference_distances()
        .iter()
        .map(|&v| v as f32)
        .collect::<Vec<_>>();
    let response = model
        .dipole_response_scales()
        .iter()
        .map(|&v| v as f32)
        .collect::<Vec<_>>();
    let d = model.damping_parameters();
    let w = model.fock_term_weights();
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let buffer = context
        .gxtb_periodic_aes_kernel_f32(
            &structure,
            &reference,
            &response,
            GxtbAesDampingF32 {
                amplitudes: [d.k3 as f32, d.k5 as f32, d.k7 as f32, d.k9 as f32],
                slopes: [d.k3s as f32, d.k5s as f32, d.k7s as f32, d.k9s as f32],
            },
            GxtbAesWeightsF32 {
                charge_dipole: w.charge_dipole as f32,
                dipole_dipole: w.dipole_dipole as f32,
                charge_quadrupole: w.charge_quadrupole as f32,
                dipole_quadrupole: w.dipole_quadrupole as f32,
                quadrupole_quadrupole: w.quadrupole_quadrupole as f32,
            },
        )
        .unwrap();
    let actual: Vec<f32> = context
        .readback(&buffer, expected.len(), "rutile AES oracle")
        .unwrap();
    let (index, error) = actual
        .iter()
        .zip(&expected)
        .enumerate()
        .map(|(i, (a, b))| (i, (a - b).abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    eprintln!(
        "RUTILE_AES error={error:e} index={index} gpu={:e} cpu={:e}",
        actual[index], expected[index]
    );
    assert!(actual.iter().all(|v| v.is_finite()) && error < 2.0e-5);
}

#[test]
fn periodic_tb_static_producer_matches_retained_cpu_owners() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for skew in [0.0, 1.7] {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.2, -0.1)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(
                10.0, skew, 0.0, 0.0, 10.5, 0.4, 0.0, 0.0, 11.0,
            )),
            PeriodicBoundary::Bulk,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let translations = array![[0.0_f64, 0.0, 0.0], [10.0, 0.0, 0.0], [-10.0, 0.0, 0.0],];
        let mut runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
            &structure,
            &basis,
            &[0.75, 0.35],
            translations.view(),
        )
        .unwrap();
        let expected_second = runtime
            .second_order_cache()
            .amat()
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        let expected_offsite = runtime
            .retained_first_order_offsite_potential(&basis)
            .unwrap()
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        let hardness_table = runtime.second_order().shell_hardness();
        let shell_hardness = (0..basis.nsh)
            .map(|shell| {
                let atom = basis.sh2at[shell];
                let local = shell - basis.ish_at[atom];
                hardness_table[[local, atom]] as f32
            })
            .collect::<Vec<_>>();
        let reference = runtime
            .first_order()
            .reference_shell_charge()
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        assert!(
            expected_offsite.iter().any(|value| value.abs() > 1.0e-8),
            "periodic TB1 parity fixture must exercise a nonzero fixed-reference contraction"
        );
        let expected_tau = runtime
            .third_order()
            .tau_matrix()
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        let charge = &runtime.second_order().effective_coulomb().charge;
        let (buffer, offsite_offset, second_offset, tau_offset) = context
            .gxtb_periodic_tb_static_f32(
                &structure,
                &basis,
                &shell_hardness,
                &reference,
                charge.rcut as f32,
                charge.hubbard_screening.unwrap_or(0.0) as f32,
                runtime.translations(),
            )
            .unwrap();
        assert_eq!(offsite_offset, 0);
        let second_index = (second_offset as usize) / std::mem::size_of::<f32>();
        let tau_index = (tau_offset as usize) / std::mem::size_of::<f32>();
        let values: Vec<f32> = context
            .readback(
                &buffer,
                tau_index + basis.nsh * basis.nsh,
                "periodic TB static producer",
            )
            .unwrap();
        let offsite_error = values[..basis.nsh]
            .iter()
            .zip(&expected_offsite)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        let second_error = values[second_index..second_index + basis.nsh * basis.nsh]
            .iter()
            .zip(&expected_second)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        let tau_error = values[tau_index..tau_index + basis.nsh * basis.nsh]
            .iter()
            .zip(&expected_tau)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        eprintln!(
            "PBC_TB_STATIC skew={skew} max_offsite_error={offsite_error:e} max_second_error={second_error:e} max_tau_error={tau_error:e}"
        );
        assert!(
            offsite_error < 2.0e-5,
            "periodic TB1 static error {offsite_error:e}"
        );
        assert!(
            second_error < 2.0e-5,
            "periodic TB2 static error {second_error:e}"
        );
        assert!(
            tau_error < 2.0e-6,
            "periodic TB3 static error {tau_error:e}"
        );

        // The production fused shell/Fock and energy consumers use this packed
        // owner; standalone TB passes alone cannot validate its device wiring.
        let onsite = runtime
            .first_order()
            .onsite_chemical_potential()
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>();
        let gamma = runtime
            .third_order()
            .shell_hubbard_derivatives()
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>();
        let fourth = runtime
            .fourth_order()
            .shell_hubbard_derivatives(&basis)
            .unwrap()
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>();
        let positions = structure
            .positions
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32])
            .collect::<Vec<_>>();
        let shell_map = basis.sh2at.iter().map(|&i| i as u32).collect::<Vec<_>>();
        let before = context.telemetry.snapshot();
        context
            .prepare_gxtb_potential_resident_f32(
                0,
                &shell_map,
                &onsite,
                &[],
                crate::scf::f32_native::GxtbFirstOrderSwitchF32::default(),
                &[],
                Some((&buffer, offsite_offset, second_offset, tau_offset)),
                Some(&gamma),
                None,
                &fourth,
                None,
                &positions,
                &vec![1.0; structure.natoms],
                &vec![0.0; structure.natoms * structure.natoms],
                GxtbAesDampingF32 {
                    amplitudes: [0.0; 4],
                    slopes: [1.0; 4],
                },
                GxtbAesWeightsF32 {
                    charge_dipole: 0.0,
                    dipole_dipole: 0.0,
                    charge_quadrupole: 0.0,
                    dipole_quadrupole: 0.0,
                    quadrupole_quadrupole: 0.0,
                },
            )
            .unwrap();
        assert_eq!(
            context
                .telemetry
                .snapshot()
                .delta_since(before)
                .readback_bytes,
            0
        );
        let guard = context.gxtb_potential.lock().unwrap();
        let resident = guard.as_ref().unwrap();
        assert_ne!(
            resident.fused_shell_offsets0[1], resident.fused_shell_offsets0[0],
            "device TB1 offset must not alias the onsite plane in fused consumers"
        );
        let packed: Vec<f32> = context
            .readback(
                &resident.fused_shell_static,
                resident.fused_shell_static.size() as usize / size_of::<f32>(),
                "periodic fused static consumer oracle",
            )
            .unwrap();
        for (label, offset, expected) in [
            (
                "TB1",
                resident.fused_shell_offsets0[1],
                expected_offsite.as_slice(),
            ),
            (
                "TB2",
                resident.fused_shell_offsets0[2],
                expected_second.as_slice(),
            ),
            (
                "TB3",
                resident.fused_shell_offsets1[0],
                expected_tau.as_slice(),
            ),
        ] {
            let start = offset as usize;
            let actual = packed
                .get(start..start + expected.len())
                .unwrap_or_else(|| panic!("{label} missing from fused resident static owner"));
            let error = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                actual.iter().all(|v| v.is_finite()) && error < 2.0e-6,
                "{label} fused resident static error {error:e}"
            );
        }
    }
}

#[test]
fn webgpu_image_bitset_order() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    use mctc::io::{Element,Lattice,PeriodicBoundary};
    use nalgebra::{Matrix3,Point3};
    let mut structure=Structure::new(vec![Element::Hydrogen,Element::Oxygen],
        vec![Point3::new(0.1,0.2,0.3),Point3::new(1.7,0.4,0.8)]).unwrap()
        .with_lattice(Lattice::new(Matrix3::new(7.0,1.0,0.3,0.0,8.0,0.5,0.0,0.0,9.0)),PeriodicBoundary::Bulk);
    for wrapped in [false,true] {
        if wrapped {structure.positions[1]+=structure.lattice.as_ref().unwrap().vectors.column(1);}
        let reference=crate::periodic_pair::PeriodicPairList::new(&structure,14.0).unwrap();
        let geometry=context.periodic_geometry_buffers(&structure,14.0).unwrap();
        let mut encoder=context.device.create_command_encoder(&Default::default());
        geometry.membership.encode(&context,&mut encoder);
        context.submit(encoder.finish());
        let ranges=context.readback::<u32>(&geometry.ranges, geometry.ranges.size() as usize / 4, "image membership").unwrap();
        let mut count=0;
        for i in 0..2 {for j in 0..=i {
            let owner=i*(i+1)+2*j;let start=ranges[owner] as usize;let end=ranges[owner+1] as usize;
            let mut decoded=Vec::new();
            for (word,&mask) in ranges[start..end].iter().enumerate() {
                let mut bits=mask;while bits!=0 {decoded.push(word*32+bits.trailing_zeros() as usize);bits&=bits-1;}
            }
            let expected:Vec<_>=reference.pairs().iter().filter(|p|p.iat==i && p.jat==j).map(|p|p.translation_index).collect();
            count+=decoded.len();assert_eq!(decoded,expected,"owner=({i},{j}) wrapped={wrapped}");
        }}
        assert!(count>32,"exercise multiple membership words and tails");
    }
}

#[test]
fn webgpu_periodic_lithium_h0() {
    let poscar="bcc Li\n1.0\n3.47327168258 0 0\n0 3.47327168258 0\n0 0 3.47327168258\nLi\n2\nDirect\n0 0 0\n0.5 0.5 0.5\n";
    let structure=mctc::io::read_poscar(std::io::Cursor::new(poscar),mctc::io::CoordinateUnit::Angstrom).unwrap();
    let mut model=Model::from_gxtb_tables(&structure).unwrap();
    model.set_gamma_exchange_truncation(Some(gxtb::GammaExchangeTruncation::new(2.0,3.0).unwrap()));
    let reference=model.prepare_pre_scf_components_with_gxtb_defaults(&structure,0.0).unwrap();
    let context=WebGpuContext::request_blocking().expect("hardware WebGPU required");
    let prepared=model.prepare_resident_pre_scf_components(&structure,gxtb::ResponseLevel::Energy,&context).unwrap();
    let (h,ints)=context.materialize_gxtb_one_electron(&prepared.acp_basis,prepared.device_one_electron.as_ref().unwrap()).unwrap();
    let error=|a:&Array2<f64>,b:&Array2<f64>|a.iter().zip(b).map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max);
    let dh=error(&h.hamiltonian,&reference.one_electron.hamiltonian);let ds=error(&ints.overlap,&reference.scf_integrals.overlap);
    eprintln!("LI_PLANES h_error={dh:e} overlap_error={ds:e}");
    for ((i,j),a) in h.hamiltonian.indexed_iter() {
        let b=reference.one_electron.hamiltonian[[i,j]];
        if (a-b).abs()>2e-5 {eprintln!("LI_PLANE_ENTRY {i} {j} gpu={a:e} cpu={b:e}");}
    }
    assert!(dh<2e-5 && ds<2e-5);
    let mut cache=model.new_cache();model.update_repulsion(prepared.state.repulsion_input(),&mut cache).unwrap();
    let buffer=context.gxtb_prepared_repulsion_kernel_f32(&model,&prepared).unwrap();
    let actual=context.readback::<f32>(&buffer,structure.natoms.pow(2),"physical periodic repulsion").unwrap();
    let expected=&cache.repulsion.matrix;
    assert!(expected[[0,0]]>1e-6,"self-image counting test must be non-vacuous");
    for (a,b) in actual.iter().zip(expected) {assert!((*a as f64-b).abs()<1e-8);}
}

#[test]
fn periodic_basis_primitives_and_derivatives_match_descriptor() {
    let context=WebGpuContext::request_blocking().expect("native WebGPU required");
    let structure=Structure::new(vec![Element::Cerium,Element::Cerium],
        vec![Point3::origin(),Point3::new(3.5,0.5,0.25)]).unwrap();
    let charges=[0.25,-0.375];
    let atoms=charges.map(|q|[[q as f32,0.0,0.0,0.0],[1.0,0.0,0.0,0.0]]);
    let atoms=context.create_storage("basis test charges",&atoms).unwrap();
    let status=context.create_output::<u32>("basis test status",1).unwrap();
    let table=crate::xtb::qvszp::gxtb_qvszp_basis_table();
    for h0 in [false,true] {
        let (basis,shells)=if h0 {
            (table.gxtb_h0_basis_set(&structure,&charges).unwrap(),table.gxtb_h0_element_shell_descriptors(58).unwrap())
        } else {
            (table.gxtb_descriptor_basis_set(&structure,&charges).unwrap(),table.gxtb_element_shell_descriptors(58).unwrap())
        };
        assert!(shells.iter().any(|s|s.angular==3));
        let plan=PeriodicBasis::new(&context,&structure,&basis,h0,&atoms,&status).unwrap();
        let mut encoder=context.device.create_command_encoder(&Default::default());
        plan.encode(&context,&mut encoder);
        context.submit(encoder.finish());
        assert_eq!(context.readback::<u32>(&status,1,"basis status").unwrap(),[0]);
        let forward=context.readback::<[f32;4]>(&plan.forward,plan.nprim,"basis primitive test").unwrap();
        let response=context.readback::<[f32;4]>(&plan.response,plan.nprim,"basis derivative test").unwrap();
        let mut index=0;
        for charge in charges {for shell in &shells {
            let state=shell.normalization_state(charge).unwrap();
            let values=shell.materialized_coefficients(state).unwrap();
            let derivatives=shell.materialized_coefficient_derivatives(state).unwrap();
            for (local,&expected) in values.iter().enumerate() {
                let value=f64::from(forward[index][1])+f64::from(forward[index][3]);
                let delta=(value-expected).abs();
                assert!(delta<2e-10*(1.0+expected.abs()),"h0={h0} shell={} primitive={local} error={delta:e}",shell.angular);
                let derivative=derivatives[local];
                assert!((f64::from(response[index][2])-derivative).abs()<2e-7*(1.0+derivative.abs()));
                index+=1;
            }
        }}
        assert_eq!(index,plan.nprim);
    }
}

#[test]
fn descriptor_images_follow_motion_across_cell() {
    let context = WebGpuContext::request_blocking().expect("hardware GPU required");
    let lattice = Matrix3::identity() * 12.0;
    let original = Structure::new(vec![Element::Hydrogen; 2], vec![
        Point3::new(1.0, 1.0, 1.0), Point3::new(3.0, 1.0, 1.0),
    ]).unwrap().with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk);
    let mut moved = original.clone();
    moved.positions[1].x = 11.0;
    let geometry = context.create_output::<[f32; 4]>("moving image test geometry", periodic_atom_data(&original).unwrap().len()).unwrap();
    let domain = DescriptorImages::new(&context, &original, &geometry).unwrap();
    let mut counts = Vec::new();
    for structure in [&original, &moved, &original] {
        context.write_buffer(&geometry, 0, bytemuck::cast_slice(&periodic_atom_data(structure).unwrap()));
        let mut encoder = context.device.create_command_encoder(&Default::default());
        domain.select.encode(&context, &mut encoder);
        context.submit(encoder.finish());
        let actual = context.readback::<[i32;4]>(&domain.indices,domain.count,"descriptor membership").unwrap()
            .into_iter().filter(|v| v[3] == 0).map(|v| [v[0],v[1],v[2]]).collect::<std::collections::BTreeSet<_>>();
        let expected = crate::xtb::gxtb::gxtb_lattice_translations(structure,30.0).unwrap();
        let reference = expected.rows().into_iter().map(|row| std::array::from_fn(|axis|(row[axis]/12.0).round() as i32)).collect();
        assert_eq!(actual,reference);
        counts.push(actual.len());
    }
    assert!(counts[1] > counts[0] && counts[2] == counts[0]);
    let aes = crate::xtb::gxtb::multipole::electrostatics::Electrostatics::from_gxtb_tables(&original).unwrap();
    let image = [84.0,0.0,0.0];
    assert!(!aes.higher_rank_images(&original).unwrap().contains(&image));
    assert!(aes.higher_rank_images(&moved).unwrap().contains(&image));
    assert!(aes.moving_higher_rank_images(&original).unwrap().contains(&image));
}

#[test]
fn periodic_trial_replays_one_electron_without_host_transfers() {
    let context=WebGpuContext::request_blocking().expect("native WebGPU required");
    let lattice=Matrix3::new(8.0,0.375,0.25,0.0,9.0,0.5,0.0,0.0,10.0);
    let original=Structure::new(vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
        vec![Point3::new(2.0,2.0,2.0),Point3::new(3.8,2.1,2.0),Point3::new(1.5,3.7,2.2)]).unwrap()
        .with_lattice(Lattice::new(lattice),PeriodicBoundary::Bulk);
    let mut moved=original.clone();
    moved.positions[1].x+=0.2;
    moved.positions[2].z-=0.14;
    let model=Model::from_gxtb_tables(&original).unwrap();
    let prepared=model.prepare_pre_scf_components_with_gxtb_defaults(&original,0.0).unwrap();
    let reference=model.prepare_pre_scf_components_with_gxtb_defaults(&moved,0.0).unwrap();
    let owner=context.prepare_periodic_one_electron_f32(&model,&original,&prepared.state,
        &prepared.h0_basis,&prepared.acp_basis).unwrap();
    let mut trial=Vec::new();
    for (atom,point) in moved.positions.iter().enumerate() {
        let unwrapped=point.coords+lattice.column(atom)*(atom as f64-1.0);
        for value in unwrapped.iter().copied() {
            let high=value as f32;
            trial.push([high,(value-f64::from(high)) as f32,0.0,0.0]);
        }
    }
    let trial=context.create_storage("trial electronic state",&trial).unwrap();
    let success=context.create_storage("valid trial",&[0u32]).unwrap();
    let failure=context.create_storage("invalid trial",&[1u32]).unwrap();
    let refresh=owner.bind_trial_integrals(&context,&trial,&success).unwrap();
    let rejected=owner.bind_trial_integrals(&context,&trial,&failure).unwrap();
    let before=context.telemetry.snapshot();
    let mut encoder=context.device.create_command_encoder(&Default::default());
    for _ in 0..2 {refresh.encode(&context,&mut encoder);}
    context.submit(encoder.finish());
    let traffic=context.telemetry.snapshot().delta_since(before);
    assert!(traffic.dispatches>0 && traffic.submissions==1);
    assert_eq!(traffic.upload_bytes+traffic.initialization_bytes+traffic.readback_bytes,0);
    assert_eq!(traffic.hard_waits,0);
    let (actual,ints)=context.materialize_gxtb_one_electron(&prepared.acp_basis,&owner).unwrap();
    let maximum=|a:&Array2<f64>,b:&Array2<f64>| a.iter().zip(b).map(|(x,y)|(x-y).abs()).fold(0.0_f64,f64::max);
    assert!(maximum(&actual.hamiltonian,&prepared.one_electron.hamiltonian)>1.0e-3);
    let dh=maximum(&actual.hamiltonian,&reference.one_electron.hamiltonian);
    let ds=maximum(&ints.overlap,&reference.scf_integrals.overlap);
    assert!(dh<2e-5 && ds<2e-5,"Verlet integral replay errors {dh:e} {ds:e}");
    let metric=&refresh.metric;
    assert_eq!(context.readback::<u32>(&metric.status,2,"trial metric rank").unwrap(),[0,owner.nao as u32]);
    let values=context.readback::<f32>(&metric.result,owner.nao*owner.nao,"trial metric").unwrap();
    let inverse=Array2::from_shape_vec((owner.nao,owner.nao),values.into_iter().map(f64::from).collect()).unwrap();
    let identity=inverse.t().dot(&reference.scf_integrals.overlap.dot(&inverse));
    assert!(maximum(&identity,&Array2::eye(owner.nao))<2e-5);
    let status=&owner.periodic_geometry.as_ref().unwrap().descriptors.status;
    assert_eq!(context.readback::<u32>(status,1,"valid electronic trial").unwrap(),[0]);
    let mut encoder=context.device.create_command_encoder(&Default::default());
    rejected.encode(&context,&mut encoder);
    refresh.encode(&context,&mut encoder);
    context.submit(encoder.finish());
    assert_ne!(context.readback::<u32>(status,1,"rejected electronic trial").unwrap()[0]&16,0);
}

#[test]
fn periodic_preparation_dense_planes() {
    use crate::xtb::gxtb::ResponseLevel;
    use mctc::io::{read_structure, CoordinateUnit};
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench_data/pbc_supercells/TiO2_1x1x2.poscar");
    let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    let mut model = Model::from_gxtb_tables(&structure).unwrap();
    model.set_gamma_exchange_truncation(Some(gxtb::GammaExchangeTruncation::new(2.0, 2.5).unwrap()));
    let reference = model
        .prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
            &structure,
            0.0,
            ResponseLevel::Energy,
        )
        .unwrap();
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let before = context.telemetry.snapshot();
    let prepared = model
        .prepare_resident_pre_scf_components(&structure, ResponseLevel::Energy, &context)
        .unwrap();
    let traffic = context.telemetry.snapshot().delta_since(before);
    let resident = prepared
        .device_one_electron
        .as_ref()
        .expect("device geometry");
    assert_eq!(
        traffic.readback_bytes, 0,
        "preparation read back a device matrix"
    );
    let (h, ints) = context
        .materialize_gxtb_one_electron(&prepared.acp_basis, resident)
        .unwrap();
    let n = resident.nao;
    let expected_d = reference.scf_integrals.materialize_dipole_dense(n);
    let expected_q = reference.scf_integrals.materialize_quadrupole_dense(n);
    let actual_d = ints.materialize_dipole_dense(n);
    let actual_q = ints.materialize_quadrupole_dense(n);
    let mut maxima = [0.0_f64; 4];
    for (kind, actual, expected) in
        std::iter::once((0, &h.hamiltonian, &reference.one_electron.hamiltonian))
            .chain(std::iter::once((
                1,
                &ints.overlap,
                &reference.scf_integrals.overlap,
            )))
            .chain(actual_d.iter().zip(&expected_d).map(|(a, b)| (2, a, b)))
            .chain(actual_q.iter().zip(&expected_q).map(|(a, b)| (3, a, b)))
    {
        for (a, b) in actual.iter().zip(expected) {
            assert!(a.is_finite() && b.is_finite());
            maxima[kind] = maxima[kind].max((a - b).abs());
        }
    }
    let host_bytes = traffic.initialization_bytes + traffic.upload_bytes;
    eprintln!(
        "PBC_PREP_DEVICE n={n} max_errors={maxima:?} host_write={host_bytes} readback={}",
        traffic.readback_bytes
    );
    assert!(maxima[0] < 2e-5 && maxima[1..].iter().all(|x| *x < 2e-5));
    assert!(
        host_bytes < (n * n * 32) as u64,
        "periodic preparation still uploads dense planes: {host_bytes} bytes"
    );
    // Each transaction rewinds the temporary H0 pool. Rebuilding unchanged
    // geometry must overwrite every matrix plane, including offdiagonal H0.
    for generation in 1..=3 {
        context.begin_gxtb_geometry_update();
        let rebuilt = model
            .prepare_resident_pre_scf_components(&structure, ResponseLevel::Energy, &context)
            .unwrap();
        context.commit_gxtb_geometry_update();
        let (next_h, next_integrals) = context
            .materialize_gxtb_one_electron(
                &rebuilt.acp_basis,
                rebuilt.device_one_electron.as_ref().unwrap(),
            )
            .unwrap();
        let error = next_h
            .hamiltonian
            .iter()
            .zip(&h.hamiltonian)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("PBC_REBUILD generation={generation} h_error={error:e}");
        assert!(
            error < 2.0e-6,
            "recycled periodic H0 retains an earlier geometry"
        );
        assert_eq!(next_integrals.overlap, ints.overlap);
    }
}

#[test]
fn periodic_crossover_resolves_capability_before_dimension() {
    for n in [34, 263, 264, 612, 1088] {
        for pbc in [
            PeriodicBoundary::Chain,
            PeriodicBoundary::Slab,
            PeriodicBoundary::Bulk,
        ] {
            assert_eq!(
                gxtb::scf::OneElectronPolicy::MeasuredCrossover.resolve_for_geometry(n, pbc),
                gxtb::scf::OneElectronPolicy::CpuF64
            );
            assert_eq!(
                gxtb::scf::IterationPolicy::MeasuredCrossover.resolve_for_geometry(n, pbc),
                gxtb::scf::IterationPolicy::CpuF64
            );
            assert_eq!(
                gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired
                    .resolve_for_geometry(n, pbc),
                gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired
            );
        }
        assert_eq!(
            gxtb::scf::OneElectronPolicy::MeasuredCrossover
                .resolve_for_geometry(n, PeriodicBoundary::None),
            gxtb::scf::OneElectronPolicy::MeasuredCrossover.resolve_for_nao(n)
        );
        assert_eq!(
            gxtb::scf::IterationPolicy::MeasuredCrossover
                .resolve_for_geometry(n, PeriodicBoundary::None),
            gxtb::scf::IterationPolicy::MeasuredCrossover.resolve_for_nao(n)
        );
    }
}
