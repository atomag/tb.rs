use super::*;
use std::collections::BTreeSet;

#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_acp_pipeline.rs"]
mod gxtb_acp_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_charge_pair.rs"]
mod gxtb_charge_pair;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_h0_pipeline.rs"]
mod gxtb_h0_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_h1_field.rs"]
mod gxtb_h1_field;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_prepared.rs"]
mod gxtb_prepared;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_scf.rs"]
mod gxtb_scf;

fn assert_close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance,
        "{label}: actual={actual:.9e}, expected={expected:.9e}, error={error:.3e}, tolerance={tolerance:.3e}"
    );
}

#[test]
#[cfg(not(feature = "precompiled-shaders"))]
fn native_f32_wgsl_registry_is_unique_valid_and_f32_only() {
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    let kernels = wgsl_kernels().collect::<Vec<_>>();
    let mut identities = BTreeSet::new();
    let mut parsed_sources = BTreeSet::new();
    for entry in [
        "gxtb_bloch_algebra_main",
        "gxtb_bloch_transform_main",
        "gxtb_response_acp_project_main",
        "gxtb_response_acp_contract_main",
        "gxtb_response_aes_higher_main",
        "occupied_products_main",
        "occupied_projection_main",
        "occupied_residual_main",
        "occupied_residual_reduce_main",
        "occupied_weighted_factor_main",
        "occupied_weighted_density_main",
        "spectral_terminal_frame_metric_main",
        "spectral_terminal_frame_materialize_main",
        "spectral_terminal_frame_copy_main",
        "gxtb_resident_response_contract_main",
        "gxtb_response_matrix_sources_main",
        "gxtb_response_state_sources_main",
        "gxtb_response_matmul_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_matmul_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_grid_density_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_grid_weight_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_grid_reduce_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_vv10_sum_main",
        "gxtb_response_exchange_copy_main",
        "gxtb_response_exchange_sources_main",
        "gxtb_response_exchange_combine_main",
        "gxtb_response_exchange_finish_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_wb97mv_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_vv10_res_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_physical_energy_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_cayley_pullback_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_bfgs_secant_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_dispatch_gate_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_ccsd_doubles_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_diis_solve_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_triples_reduce_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_ccsd_rdm_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_cc_finalize_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_ccsd_unpack_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_ccsd_pack_main",
    ] {
        assert_eq!(kernels.iter().filter(|kernel| kernel.entry_point == entry).count(), 1,
            "resident response entry point must have one canonical owner: {entry}");
    }
    assert_eq!(
        kernels
            .iter()
            .filter(|kernel| kernel.entry_point == "gxtb_scf_periodic_atom_potential_main")
            .count(),
        1
    );
    for kernel in &kernels {
        assert!(
            identities.insert((kernel.source_name, kernel.entry_point)),
            "duplicate WGSL kernel identity: {}/{}",
            kernel.source_name,
            kernel.entry_point
        );
        assert!(
            kernel
                .source
                .contains(&format!("fn {}", kernel.entry_point)),
            "{} is absent from {}",
            kernel.entry_point,
            kernel.source_name
        );
        assert!(kernel.workgroup_size.iter().all(|&size| size > 0));
        assert!(
            kernel.canonical_source_name.ends_with(".slang")
                || kernel.canonical_source_name.ends_with(".wgsl")
        );
        assert!(kernel.source_name.ends_with(".wgsl"));
        if kernel.canonical_source_name.ends_with(".slang") {
            assert!(
                kernel.source.contains(kernel.canonical_source_name),
                "{} lacks generated-source provenance {}",
                kernel.source_name,
                kernel.canonical_source_name
            );
        } else {
            assert_eq!(
                kernel.source_name, kernel.canonical_source_name,
                "direct WGSL manifest identity"
            );
        }
        let executable_source = kernel
            .source
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<String>()
            .to_ascii_lowercase();
        for forbidden in ["double", "float64", "f64", "enable f16", "spir-v"] {
            // Match type tokens, so the RCCSD doubles function name remains valid.
            // Naga's capability validation below independently rejects wide floats.
            let contains = if forbidden.contains([' ', '-']) {
                executable_source.contains(forbidden)
            } else {
                executable_source.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .any(|token| token == forbidden)
            };
            assert!(
                !contains,
                "{} contains forbidden executable shader token {forbidden}",
                kernel.source_name
            );
        }

        if parsed_sources.insert(kernel.source_name) {
            let module = naga::front::wgsl::parse_str(kernel.source).unwrap_or_else(|error| {
                panic!("WGSL parse failed for {}: {error}", kernel.source_name)
            });
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|error| {
                    panic!("WGSL validation failed for {}: {error}", kernel.source_name)
                });
            let declared = module
                .entry_points
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<BTreeSet<_>>();
            for expected in kernels
                .iter()
                .filter(|candidate| candidate.source_name == kernel.source_name)
            {
                assert!(
                    declared.contains(expected.entry_point),
                    "{} is absent from parsed {}",
                    expected.entry_point,
                    kernel.source_name
                );
            }
        }
    }
}

#[test]
#[cfg(feature = "precompiled-shaders")]
fn f32_native_spirv_registry() {
    // build.rs validates the IR before emitting each module. Check the embedded
    // catalog separately: source-free builds intentionally have no `source` field.
    let kernels = wgsl_kernels().collect::<Vec<_>>();
    assert_eq!(kernels.len(), 248 + 67 * usize::from(cfg!(feature = "wgxtb"))); // The build also discovers shared D4 entries.
    let mut identities = BTreeSet::new();
    for kernel in &kernels {
        assert!(identities.insert((kernel.source_name, kernel.entry_point)));
        assert!(kernel.workgroup_size.iter().all(|&size| size > 0));
        assert!(kernel.spirv.len() >= 20);
        assert_eq!(kernel.spirv.len() % 4, 0);
        assert_eq!(&kernel.spirv[..4], &0x0723_0203_u32.to_le_bytes());
    }
    for entry in [
        "gxtb_response_matmul_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_matmul_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_grid_density_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_grid_weight_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_grid_reduce_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_vv10_sum_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_wb97mv_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_vv10_res_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_physical_energy_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_cayley_pullback_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_bfgs_secant_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_dispatch_gate_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_ccsd_doubles_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_diis_solve_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_triples_reduce_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_ccsd_rdm_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_cc_finalize_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_ccsd_unpack_main",
        #[cfg(feature = "wgxtb")]
        "wgxtb_ccsd_pack_main",
    ] {
        assert_eq!(kernels.iter().filter(|kernel| kernel.entry_point == entry).count(), 1,
            "compiled entry point must have one canonical owner: {entry}");
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_pipelines_and_reference_kernels_match_cpu_f32() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping WebGPU execution test because no adapter is available: {error}");
            return;
        }
    };
    context.validate_all_pipelines_blocking().unwrap();
    assert!(context.limits().max_storage_buffers_per_shader_stage >= 8);
    eprintln!(
        "WebGPU test adapter: {} ({:?})",
        context.adapter_info().name,
        context.adapter_info().backend
    );
    #[cfg(target_os = "macos")]
    assert_eq!(
        context.adapter_info().backend,
        wgpu::Backend::Metal,
        "the first complete native WebGPU correctness gate on macOS must execute Metal"
    );

    let q = [1.0, 0.1, 0.0, 0.9, 0.2, -0.1];
    let occupations = [1.0, 0.5];
    let orbital_energies = [-0.75, 0.32];
    let weighted_cpu =
        energy_weighted_density_from_subspace_f32(&q, &occupations, &orbital_energies, 3, 2)
            .unwrap();
    let weighted_gpu = context
        .energy_weighted_density_from_subspace_f32(&q, &occupations, &orbital_energies, 3, 2)
        .unwrap();
    for index in 0..weighted_cpu.len() {
        assert_close(
            &format!("WebGPU energy-weighted density {index}"),
            weighted_gpu[index],
            weighted_cpu[index],
            3.0e-6,
        );
    }

    let generalized_fock = [
        -1.0_f32, 0.12, -0.03, //
        0.12, -0.45, 0.08, //
        -0.03, 0.08, 0.25,
    ];
    let generalized_overlap = ndarray::Array2::from_shape_vec(
        (3, 3),
        vec![
            1.0_f64, 0.08, 0.02, //
            0.08, 1.0, 0.04, //
            0.02, 0.04, 1.0,
        ],
    )
    .unwrap();
    let generalized_x =
        crate::basis::ortho_methods::lowdin_orthogonalization(&generalized_overlap, 1.0e-12)
            .unwrap()
            .matrix
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
    let generalized = context
        .generalized_eigh_with_orthogonalizer_f32(&generalized_fock, &generalized_x, 3, 24, 1.0e-6)
        .unwrap();
    assert!(
        generalized
            .eigenvalues
            .windows(2)
            .all(|window| window[0] <= window[1]),
        "WebGPU generalized eigenvalues are not ascending: {:?}",
        generalized.eigenvalues
    );
    let generalized_s = generalized_overlap
        .iter()
        .map(|&value| value as f32)
        .collect::<Vec<_>>();
    for left in 0..3 {
        for right in 0..3 {
            let mut metric_dot = 0.0_f32;
            for mu in 0..3 {
                for nu in 0..3 {
                    metric_dot += generalized.coefficients[mu * 3 + left]
                        * generalized_s[mu * 3 + nu]
                        * generalized.coefficients[nu * 3 + right];
                }
            }
            let expected = if left == right { 1.0 } else { 0.0 };
            assert_close(
                &format!("WebGPU generalized eigenvector metric {left}/{right}"),
                metric_dot,
                expected,
                4.0e-4,
            );
        }
    }
    for orbital in 0..3 {
        for mu in 0..3 {
            let mut fock_c = 0.0_f32;
            let mut metric_c = 0.0_f32;
            for nu in 0..3 {
                fock_c +=
                    generalized_fock[mu * 3 + nu] * generalized.coefficients[nu * 3 + orbital];
                metric_c += generalized_s[mu * 3 + nu] * generalized.coefficients[nu * 3 + orbital];
            }
            assert_close(
                &format!("WebGPU generalized eigen residual {orbital}/{mu}"),
                fock_c,
                generalized.eigenvalues[orbital] * metric_c,
                6.0e-4,
            );
        }
    }

    let spectral_restricted = context
        .generalized_scf_spectral_step_f32(
            &[&generalized_fock],
            &generalized_x,
            [1.5, 0.5],
            1,
            3,
            24,
            1.0e-6,
            None,
        )
        .unwrap();
    for (index, (&actual, expected)) in spectral_restricted.occupations[0]
        .iter()
        .zip([1.0_f32, 0.5, 0.0])
        .enumerate()
    {
        assert_close(
            &format!("spectral alpha occupation {index}"),
            actual,
            expected,
            1.0e-7,
        );
    }
    for (index, (&actual, expected)) in spectral_restricted.occupations[1]
        .iter()
        .zip([0.5_f32, 0.0, 0.0])
        .enumerate()
    {
        assert_close(
            &format!("spectral beta occupation {index}"),
            actual,
            expected,
            1.0e-7,
        );
    }
    let restricted_total_occupation = [1.5_f32, 0.5, 0.0];
    let restricted_density_reference = density_from_subspace_f32(
        &spectral_restricted.coefficients[0],
        &restricted_total_occupation,
        3,
        3,
    )
    .unwrap();
    let restricted_weighted_reference = energy_weighted_density_from_subspace_f32(
        &spectral_restricted.coefficients[0],
        &restricted_total_occupation,
        &spectral_restricted.eigenvalues[0],
        3,
        3,
    )
    .unwrap();
    for index in 0..9 {
        assert_close(
            &format!("spectral restricted density {index}"),
            spectral_restricted.densities[0][index],
            restricted_density_reference[index],
            8.0e-6,
        );
        assert_close(
            &format!("spectral restricted weighted density {index}"),
            spectral_restricted.weighted_densities[0][index],
            restricted_weighted_reference[index],
            1.2e-5,
        );
    }

    let spectral_zero_dipole = vec![0.0_f32; 3 * 9];
    let spectral_zero_quadrupole = vec![0.0_f32; 6 * 9];
    let spectral_owners = [0_u32, 1, 2];
    let spectral_reference = [1.0_f32, 1.0, 0.0];
    let spectral_with_mulliken = context
        .generalized_scf_spectral_step_f32(
            &[&generalized_fock],
            &generalized_x,
            [1.5, 0.5],
            1,
            3,
            24,
            1.0e-6,
            Some(GxtbMullikenInputF32 {
                overlap: &generalized_s,
                dipole_integrals: &spectral_zero_dipole,
                quadrupole_integrals: &spectral_zero_quadrupole,
                ao_to_shell: &spectral_owners,
                ao_to_atom: &spectral_owners,
                reference_shell: &spectral_reference,
                reference_atom: &spectral_reference,
            }),
        )
        .unwrap();
    let standalone_spectral_mulliken = context
        .gxtb_mulliken_state_f32(
            &spectral_with_mulliken.densities[0],
            None,
            &generalized_s,
            &spectral_zero_dipole,
            &spectral_zero_quadrupole,
            &spectral_owners,
            &spectral_owners,
            &spectral_reference,
            &spectral_reference,
            3,
        )
        .unwrap();
    let fused_spectral_mulliken = spectral_with_mulliken.mulliken.as_ref().unwrap();
    for owner in 0..3 {
        for channel in 0..2 {
            assert_close(
                &format!("same-submission spectral Mulliken shell {owner}/{channel}"),
                fused_spectral_mulliken.shell[owner][channel],
                standalone_spectral_mulliken.shell[owner][channel],
                2.0e-6,
            );
            assert_close(
                &format!("same-submission spectral Mulliken atom {owner}/{channel}"),
                fused_spectral_mulliken.atom[owner][channel],
                standalone_spectral_mulliken.atom[owner][channel],
                2.0e-6,
            );
        }
    }

    let generalized_fock_beta = [
        -0.92_f32, 0.09, -0.01, //
        0.09, -0.37, 0.06, //
        -0.01, 0.06, 0.31,
    ];
    let spectral_unrestricted = context
        .generalized_scf_spectral_step_f32(
            &[&generalized_fock, &generalized_fock_beta],
            &generalized_x,
            [2.0, 1.0],
            2,
            3,
            24,
            1.0e-6,
            None,
        )
        .unwrap();
    for spin in 0..2 {
        let occupation = &spectral_unrestricted.occupations[spin];
        let density_reference =
            density_from_subspace_f32(&spectral_unrestricted.coefficients[spin], occupation, 3, 3)
                .unwrap();
        let weighted_reference = energy_weighted_density_from_subspace_f32(
            &spectral_unrestricted.coefficients[spin],
            occupation,
            &spectral_unrestricted.eigenvalues[spin],
            3,
            3,
        )
        .unwrap();
        for index in 0..9 {
            assert_close(
                &format!("spectral unrestricted density {spin}/{index}"),
                spectral_unrestricted.densities[spin][index],
                density_reference[index],
                8.0e-6,
            );
            assert_close(
                &format!("spectral unrestricted weighted density {spin}/{index}"),
                spectral_unrestricted.weighted_densities[spin][index],
                weighted_reference[index],
                1.2e-5,
            );
        }
    }

    let mulliken_n = 2;
    let mulliken_square = mulliken_n * mulliken_n;
    let mulliken_density = [0.8, 0.1, 0.1, 0.5];
    let mulliken_overlap = [1.0, 0.2, 0.2, 1.0];
    let mulliken_dipole = [
        0.2, 0.03, -0.04, 0.3, // x
        -0.1, 0.02, 0.01, 0.05, // y
        0.0, -0.03, 0.04, 0.1, // z
    ];
    let mulliken_quadrupole = (0..6 * mulliken_square)
        .map(|index| (index as f32 - 7.0) * 0.013)
        .collect::<Vec<_>>();
    let ao_to_atom = [0_u32, 1_u32];
    let reference_charge = [1.0, 1.0];
    let multipoles_cpu = mulliken_atomic_multipoles_f32(
        &mulliken_density,
        &mulliken_overlap,
        &mulliken_dipole,
        &mulliken_quadrupole,
        &ao_to_atom,
        &reference_charge,
        mulliken_n,
    )
    .unwrap();
    let ao_to_shell = [0_u32, 1_u32];
    // The generic oracle transforms raw [xx,yy,zz,xy,xz,yz] moments. The
    // resident tblite contraction takes traceless [xx,xy,xz,yy,yz,zz] integrals
    // and returns [xx,xy,yy,xz,yz,zz]; see wavefunction/mulliken.f90.
    let mut resident_quadrupole = vec![0.0; 6 * mulliken_square];
    for index in 0..mulliken_square {
        let trace = mulliken_quadrupole[index]
            + mulliken_quadrupole[mulliken_square + index]
            + mulliken_quadrupole[2 * mulliken_square + index];
        for (component, raw) in [0, 3, 4, 1, 5, 2].into_iter().enumerate() {
            resident_quadrupole[component * mulliken_square + index] = 1.5
                * mulliken_quadrupole[raw * mulliken_square + index]
                - if raw < 3 { 0.5 * trace } else { 0.0 };
        }
    }
    let fortran_to_cartesian = [0, 3, 1, 4, 5, 2];
    let resident_restricted = context
        .gxtb_mulliken_state_f32(
            &mulliken_density,
            None,
            &mulliken_overlap,
            &mulliken_dipole,
            &resident_quadrupole,
            &ao_to_shell,
            &ao_to_atom,
            &reference_charge,
            &reference_charge,
            mulliken_n,
        )
        .unwrap();
    for owner in 0..2 {
        assert_close(
            &format!("resident restricted shell charge {owner}"),
            resident_restricted.shell[owner][0],
            multipoles_cpu.charge[owner],
            7.0e-6,
        );
        assert_close(
            &format!("resident restricted shell magnet {owner}"),
            resident_restricted.shell[owner][1],
            0.0,
            1.0e-7,
        );
        assert_close(
            &format!("resident restricted atom charge {owner}"),
            resident_restricted.atom[owner][0],
            multipoles_cpu.charge[owner],
            7.0e-6,
        );
        for component in 0..3 {
            assert_close(
                &format!("resident restricted dipole {owner}/{component}"),
                resident_restricted.dipole[owner][0][component],
                multipoles_cpu.dipole[owner][component],
                7.0e-6,
            );
            assert_close(
                &format!("resident restricted dipole magnet {owner}/{component}"),
                resident_restricted.dipole[owner][1][component],
                0.0,
                1.0e-7,
            );
        }
        for component in 0..6 {
            assert_close(
                &format!("resident restricted quadrupole {owner}/{component}"),
                resident_restricted.quadrupole[owner][0][component],
                multipoles_cpu.quadrupole[owner][fortran_to_cartesian[component]],
                9.0e-6,
            );
        }
    }

    let mulliken_alpha = [0.55_f32, 0.07, 0.07, 0.31];
    let mulliken_beta = [0.25_f32, 0.03, 0.03, 0.19];
    let mulliken_total = mulliken_alpha
        .iter()
        .zip(mulliken_beta)
        .map(|(&alpha, beta)| alpha + beta)
        .collect::<Vec<_>>();
    let mulliken_magnet = mulliken_alpha
        .iter()
        .zip(mulliken_beta)
        .map(|(&alpha, beta)| alpha - beta)
        .collect::<Vec<_>>();
    let multipoles_total = mulliken_atomic_multipoles_f32(
        &mulliken_total,
        &mulliken_overlap,
        &mulliken_dipole,
        &mulliken_quadrupole,
        &ao_to_atom,
        &reference_charge,
        mulliken_n,
    )
    .unwrap();
    let multipoles_magnet = mulliken_atomic_multipoles_f32(
        &mulliken_magnet,
        &mulliken_overlap,
        &mulliken_dipole,
        &mulliken_quadrupole,
        &ao_to_atom,
        &[0.0_f32, 0.0],
        mulliken_n,
    )
    .unwrap();
    let resident_unrestricted = context
        .gxtb_mulliken_state_f32(
            &mulliken_alpha,
            Some(&mulliken_beta),
            &mulliken_overlap,
            &mulliken_dipole,
            &resident_quadrupole,
            &ao_to_shell,
            &ao_to_atom,
            &reference_charge,
            &reference_charge,
            mulliken_n,
        )
        .unwrap();
    for owner in 0..2 {
        for channel in 0..2 {
            let expected = if channel == 0 {
                &multipoles_total
            } else {
                &multipoles_magnet
            };
            assert_close(
                &format!("resident unrestricted atom {owner}/{channel}"),
                resident_unrestricted.atom[owner][channel],
                expected.charge[owner],
                8.0e-6,
            );
            assert_close(
                &format!("resident unrestricted shell {owner}/{channel}"),
                resident_unrestricted.shell[owner][channel],
                expected.charge[owner],
                8.0e-6,
            );
            for component in 0..3 {
                assert_close(
                    &format!("resident unrestricted dipole {owner}/{channel}/{component}"),
                    resident_unrestricted.dipole[owner][channel][component],
                    expected.dipole[owner][component],
                    8.0e-6,
                );
            }
            for component in 0..6 {
                assert_close(
                    &format!("resident unrestricted quadrupole {owner}/{channel}/{component}"),
                    resident_unrestricted.quadrupole[owner][channel][component],
                    expected.quadrupole[owner][fortran_to_cartesian[component]],
                    1.0e-5,
                );
            }
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_kfock_coefficients_match_released_charge_scaling() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident KFOCK coefficient WebGPU test: {error}");
            return;
        }
    };
    let shell_state = [[0.2_f32, 0.0, 0.0, 0.0], [-0.3, 0.0, 0.0, 0.0]];
    let pair_static = [
        [1.0_f32, 0.8, 0.4, 0.0],
        [0.5, 0.3, 0.0, 0.0],
        [0.5, 0.3, 0.0, 0.0],
        [0.9, 0.7, -0.2, 0.0],
    ];
    let pair_base_sp = [[1.0_f32, 0.8], [0.5, 0.3], [0.5, 0.3], [0.9, 0.7]];
    let pair_prefactor = [0.4_f32, 0.0, 0.0, -0.2];
    let ao_shell = [0_u32, 1_u32, 1_u32, 1_u32];
    let ao_coefficients = [
        [0.5_f32, 0.0],
        [-0.25, 1.0 / 6.0],
        [-0.25, 1.0 / 6.0],
        [-0.25, 1.0 / 6.0],
    ];
    let n = ao_shell.len();
    context.reset_telemetry();
    let actual = context
        .gxtb_kfock_resident_coefficients_f32(
            &shell_state,
            GxtbKfockResidentCoefficientInputF32 {
                pair_base_sp: crate::scf::f32_native::KfockPairBase::Host(&pair_base_sp),
                pair_prefactor: &pair_prefactor,
                ao_shell: &ao_shell,
                ao_coefficients: &ao_coefficients,
                charge_derivative: &[],
                rotational_derivative: &[],
            },
            n,
        )
        .expect("resident KFOCK coefficient regeneration");
    for index in 0..n * n {
        let mu = index / n;
        let nu = index % n;
        let row_shell = ao_shell[mu] as usize;
        let col_shell = ao_shell[nu] as usize;
        let fixed = pair_static[row_shell * shell_state.len() + col_shell];
        let lambda = fixed[2]
            * (1.0
                - 0.5
                    * (ao_coefficients[mu][0] * shell_state[row_shell][0]
                        + ao_coefficients[nu][0] * shell_state[col_shell][0]));
        let rotational = if row_shell == col_shell {
            lambda * ao_coefficients[mu][1]
        } else {
            0.0
        };
        assert_close(
            "resident KFOCK invariant coefficient",
            actual.invariant_scale[index],
            fixed[0] + 0.5 * lambda - 2.0 * rotational,
            2.0e-6,
        );
        assert_close(
            "resident KFOCK cluster-1 SP coefficient",
            actual.local_correction_scale_fields[index][0],
            fixed[1] - 2.0 * rotational,
            2.0e-6,
        );
        assert_close(
            "resident KFOCK cluster-1 PS coefficient",
            actual.local_correction_scale_fields[index][1],
            0.5 * lambda,
            2.0e-6,
        );
        assert_close(
            "resident KFOCK onsite Lambda",
            actual.onsite_lambda[index],
            lambda,
            2.0e-6,
        );
    }
    let telemetry = context.telemetry_snapshot();
    assert_eq!(telemetry.submissions, 1);
    assert_eq!(telemetry.dispatches, 1);
    assert_eq!(telemetry.hard_waits, 1);
    assert_eq!(telemetry.readback_calls, 1);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_full_fock_diis_matches_released_stage_schedule() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident full-Fock DIIS WebGPU test: {error}");
            return;
        }
    };
    let raw = [vec![0.0_f32], vec![10.0], vec![6.0], vec![5.0]];
    let refs = raw.iter().map(Vec::as_slice).collect::<Vec<_>>();
    context.reset_telemetry();
    let steps = context
        .resident_fock_diis_sequence_f32(&refs)
        .expect("resident full-Fock DIIS sequence");
    assert_eq!(steps.len(), 4);
    assert_eq!((steps[0].cycle, steps[0].history_len), (1, 0));
    assert_close("resident DIIS cycle 1", steps[0].mixed_fock[0], 0.0, 0.0);
    assert_close(
        "resident DIIS cycle 1 residual",
        steps[0].error_rmsd,
        0.0,
        0.0,
    );
    assert_eq!((steps[1].cycle, steps[1].history_len), (2, 0));
    assert_close("resident DIIS cycle 2", steps[1].mixed_fock[0], 2.0, 1.0e-6);
    assert_close(
        "resident DIIS cycle 2 residual",
        steps[1].error_rmsd,
        10.0,
        1.0e-6,
    );
    assert_eq!((steps[2].cycle, steps[2].history_len), (3, 1));
    assert_close("resident DIIS cycle 3", steps[2].mixed_fock[0], 2.8, 1.0e-6);
    assert_close(
        "resident DIIS cycle 3 residual",
        steps[2].error_rmsd,
        4.0,
        1.0e-6,
    );
    assert_eq!((steps[3].cycle, steps[3].history_len), (4, 2));
    assert!(steps[3].solve_succeeded);
    assert_close(
        "resident DIIS coefficient 0",
        steps[3].coefficients[0],
        -11.0 / 9.0,
        2.0e-5,
    );
    assert_close(
        "resident DIIS coefficient 1",
        steps[3].coefficients[1],
        20.0 / 9.0,
        2.0e-5,
    );
    assert_close(
        "resident DIIS cycle 4",
        steps[3].mixed_fock[0],
        34.0 / 9.0,
        3.0e-5,
    );
    assert_close(
        "resident DIIS cycle 4 residual",
        steps[3].error_rmsd,
        2.2,
        2.0e-6,
    );
    let telemetry = context.telemetry_snapshot();
    assert_eq!(telemetry.submissions, 4);
    assert_eq!(telemetry.hard_waits, 4);
    assert_eq!(telemetry.readback_calls, 4);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_full_fock_diis_tracks_f64_on_correlated_history() {
    use crate::scf::fock_diis::{FockDiisMixer, GxtbScfPolicy};

    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    // Exercise one element per lane, a partial workgroup, and long strided dots.
    for n in [16usize, 33, 792] {
        let mut raw_focks = Vec::new();
        for cycle in 0..6usize {
            let mut matrix = vec![0.0_f32; n * n];
            for row in 0..n {
                for col in row..n {
                    let index = row * n + col;
                    let base = if row == col {
                        -1.2 + 0.015 * row as f64
                    } else {
                        ((index * 17 + 5) % 31) as f64 * 2.0e-4 - 3.0e-3
                    };
                    let mut value = base;
                    for mode in 0..9usize {
                        let pattern = (((row + 1) * (mode + 3) + (col + 2) * (mode * 5 + 1)) % 23)
                            as f64
                            - 11.0;
                        let decay = 0.79 - 0.031 * mode as f64;
                        let amplitude = 0.018 / (mode + 1) as f64;
                        value += amplitude * decay.powi(cycle as i32) * pattern;
                    }
                    let value = value as f32;
                    matrix[row * n + col] = value;
                    matrix[col * n + row] = value;
                }
            }
            raw_focks.push(matrix);
        }

        let references = raw_focks.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let gpu = context
            .resident_fock_diis_sequence_f32(&references)
            .expect("resident correlated-DIIS sequence");
        assert_eq!(gpu.len(), raw_focks.len());
        let mut cpu = FockDiisMixer::from_policy(n, 1, &GxtbScfPolicy::production_defaults());
        let mut coefficient_error_max = 0.0_f64;
        let mut mixed_error_max = 0.0_f64;
        for (cycle, (raw, actual)) in raw_focks.iter().zip(&gpu).enumerate() {
            let mut fock = ndarray::Array2::from_shape_vec(
                (n, n),
                raw.iter().copied().map(f64::from).collect(),
            )
            .expect("correlated DIIS matrix");
            cpu.extrapolate_for_cycle(cycle, std::slice::from_mut(&mut fock), None)
                .expect("f64 correlated-DIIS step");
            assert_eq!(actual.mixed_fock.len(), fock.len());
            assert!(actual.mixed_fock.iter().all(|value| value.is_finite()));
            let mixed_error = fock
                .iter()
                .zip(&actual.mixed_fock)
                .map(|(&expected, &value)| (expected - f64::from(value)).abs())
                .fold(0.0_f64, f64::max);
            if let Some(expected) = cpu.last_coefficients() {
                assert_eq!(expected.len(), actual.history_len);
                assert!(actual.coefficients.len() >= expected.len());
                assert!(actual.coefficients[expected.len()..]
                    .iter()
                    .all(|&value| value == 0.0));
                assert!(actual.coefficients.iter().all(|value| value.is_finite()));
                let coefficient_error = expected
                    .iter()
                    .zip(&actual.coefficients)
                    .map(|(&reference, &value)| (reference - f64::from(value)).abs())
                    .fold(0.0_f64, f64::max);
                eprintln!("CORRELATED_DIIS n={n} cycle={} coefficient_error={coefficient_error:e} mixed_error={mixed_error:e}", cycle + 1);
                coefficient_error_max = coefficient_error_max.max(coefficient_error);
            }
            mixed_error_max = mixed_error_max.max(mixed_error);
        }
        assert!(
            coefficient_error_max <= 2.0e-5,
            "n={n} coefficient error {coefficient_error_max:e}"
        );
        assert!(
            mixed_error_max <= 1.0e-6,
            "n={n} mixed-Fock error {mixed_error_max:e}"
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_spectral_step_refreshes_changed_metric() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let fock = [-1.0_f32, 0.0, 0.0, 0.5];
    for scale in [1.0_f32, 0.5, 1.0] {
        let orthogonalizer = [scale, 0.0, 0.0, 1.0];
        let actual = context
            .generalized_scf_spectral_step_resident_f32(
                &[&fock],
                &orthogonalizer,
                [1.0; 2],
                1,
                2,
                2,
                1.0e-6,
            )
            .unwrap();
        assert_close(
            "changed metric eigenvalue",
            actual.eigenvalues[0][0],
            -scale * scale,
            1.0e-6,
        );
        assert_close(
            "changed metric density",
            actual.densities[0][0],
            2.0 * scale * scale,
            1.0e-6,
        );
        assert_close(
            "changed metric virtual eigenvalue",
            actual.eigenvalues[0][1],
            0.5,
            1.0e-6,
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_spectral_step_matches_one_shot_and_reuses_buffers() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident spectral WebGPU test: {error}");
            return;
        }
    };
    let baseline_context = context.fork_session();
    let n = 4usize;
    let fock = vec![
        -0.8_f32, 0.05, -0.01, 0.02, 0.05, -0.3, 0.04, -0.02, -0.01, 0.04, 0.2, 0.03, 0.02, -0.02,
        0.03, 0.7,
    ];
    let orthogonalizer = vec![
        1.0_f32, 0.01, 0.0, 0.0, 0.01, 0.99, 0.01, 0.0, 0.0, 0.01, 1.01, 0.01, 0.0, 0.0, 0.01, 1.0,
    ];
    let electron_counts = [2.0_f32, 2.0];
    let expected = baseline_context
        .generalized_scf_spectral_step_f32(
            &[fock.as_slice()],
            &orthogonalizer,
            electron_counts,
            1,
            n,
            32,
            1.0e-6,
            None,
        )
        .expect("one-shot spectral step");

    context.reset_telemetry();
    let first = context
        .generalized_scf_spectral_step_resident_f32(
            &[fock.as_slice()],
            &orthogonalizer,
            electron_counts,
            1,
            n,
            32,
            1.0e-6,
        )
        .expect("first resident spectral step");
    let second = context
        .generalized_scf_spectral_step_resident_f32(
            &[fock.as_slice()],
            &orthogonalizer,
            electron_counts,
            1,
            n,
            32,
            1.0e-6,
        )
        .expect("second resident spectral step");
    let compare = |label: &str, lhs: &[f32], rhs: &[f32]| {
        assert_eq!(lhs.len(), rhs.len());
        for (index, (&actual, &reference)) in lhs.iter().zip(rhs).enumerate() {
            assert!(
                (actual - reference).abs() <= 2.0e-6,
                "resident spectral {label} value {index}: {actual:.8e} versus {reference:.8e}"
            );
        }
    };
    for actual in [&first, &second] {
        compare(
            "alpha occupations",
            &actual.occupations[0],
            &expected.occupations[0],
        );
        compare(
            "beta occupations",
            &actual.occupations[1],
            &expected.occupations[1],
        );
        compare(
            "eigenvalues",
            &actual.eigenvalues[0],
            &expected.eigenvalues[0],
        );
        compare(
            "coefficients",
            &actual.coefficients[0],
            &expected.coefficients[0],
        );
        compare("density", &actual.densities[0], &expected.densities[0]);
        compare(
            "weighted density",
            &actual.weighted_densities[0],
            &expected.weighted_densities[0],
        );
        assert!(actual.mulliken.is_none());
    }
    let telemetry = context.telemetry_snapshot();
    assert_eq!(telemetry.submissions, 2);
    // One block pair: init/sort, then rotation/two-sided transform/norm/control.
    let jacobi_dispatches = 2 + 4 * 32;
    assert_eq!(telemetry.dispatches, 2 * (6 + jacobi_dispatches));
    assert_eq!(telemetry.hard_waits, 2);
    assert_eq!(telemetry.readback_calls, 2);
    assert_eq!(telemetry.staging_allocations, 1);
    assert_eq!(telemetry.staging_reuses, 1);
    // Both host inputs are refreshed; the production device-owned graph avoids this API boundary.
    assert_eq!(telemetry.upload_calls, 2);
    assert_eq!(
        telemetry.upload_bytes,
        (2 * n * n * size_of::<f32>()) as u64
    );
}
