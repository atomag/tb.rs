use super::*;
use std::collections::BTreeSet;

mod gxtb_acp;
mod gxtb_acp_pipeline;
mod gxtb_charge_pair;
mod gxtb_diatomic;
mod gxtb_eht;
mod gxtb_h0;
mod gxtb_h0_pipeline;
mod gxtb_h1;
mod gxtb_h1_field;
mod gxtb_multipole;
mod gxtb_one_electron;
mod gxtb_prepared;
mod gxtb_qvszp;
mod gxtb_scf;

fn assert_close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance,
        "{label}: actual={actual:.9e}, expected={expected:.9e}, error={error:.3e}, tolerance={tolerance:.3e}"
    );
}

#[test]
fn geometry_and_qvszp_follow_the_native_f32_equations() {
    let positions = [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]];
    let geometry = pair_geometry_f32(&positions, &[[0, 1]], 1.0e-5).unwrap();
    assert_eq!(geometry.len(), 1);
    assert_eq!(geometry[0].displacement, [3.0, 4.0, 0.0]);
    assert_close("pair distance", geometry[0].distance, 5.0, 1.0e-6);
    assert_close("pair direction x", geometry[0].direction[0], 0.6, 1.0e-6);
    assert_close("pair direction y", geometry[0].direction[1], 0.8, 1.0e-6);

    let qeff = qvszp_effective_charge_f32(0.2, 0.2, 4.0, [1.1, 0.5, 0.2, -0.1]).unwrap();
    assert_close("q-vSZP effective charge", qeff, 0.562, 2.0e-7);

    let mut coefficients = [0.0; 2];
    qvszp_contraction_coefficients_f32(&[1.0, 2.0], &[0.5, -0.25], 0.2, &mut coefficients).unwrap();
    assert_close("q-vSZP coefficient 0", coefficients[0], 1.1, 1.0e-7);
    assert_close("q-vSZP coefficient 1", coefficients[1], 1.95, 1.0e-7);
}

#[test]
fn diagonal_metric_conditioning_preserves_symmetry_and_unit_diagonal() {
    let overlap = [4.0, 0.6, 0.2, 9.0];
    let conditioned = condition_metric_diagonal_f32(&overlap, 2, 1.0e-6).unwrap();
    assert_close("metric scale 0", conditioned.scale[0], 0.5, 1.0e-7);
    assert_close("metric scale 1", conditioned.scale[1], 1.0 / 3.0, 1.0e-7);
    assert_close("conditioned S00", conditioned.matrix[0], 1.0, 1.0e-7);
    assert_close("conditioned S11", conditioned.matrix[3], 1.0, 1.0e-7);
    assert_close(
        "conditioned symmetry",
        conditioned.matrix[1],
        conditioned.matrix[2],
        0.0,
    );
    assert_close(
        "conditioned offdiag",
        conditioned.matrix[1],
        1.0 / 15.0,
        1.0e-7,
    );
}

#[test]
fn projector_density_and_metric_residual_have_exact_small_invariants() {
    let n = 3;
    let m = 2;
    let metric = [
        1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 0.0, 1.0,
    ];
    let fock = [
        -1.0, 0.0, 0.0, //
        0.0, -0.5, 0.0, //
        0.0, 0.0, 0.3,
    ];
    let q = [
        1.0, 0.0, //
        0.0, 1.0, //
        0.0, 0.0,
    ];
    let density = density_from_subspace_f32(&q, &[1.0, 1.0], n, m).unwrap();
    assert_eq!(density, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    let weighted =
        energy_weighted_density_from_subspace_f32(&q, &[1.0, 0.5], &[-0.8, 0.4], n, m).unwrap();
    assert_eq!(weighted, vec![-0.8, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0]);
    assert_close(
        "electron count",
        electron_count_f32(&density, &metric, n).unwrap(),
        2.0,
        1.0e-7,
    );
    assert!(projector_idempotency_error_f32(&density, &metric, n).unwrap() < 1.0e-7);

    let residual = metric_residual_f32(&fock, &metric, &q, n, m).unwrap();
    assert!(residual.max_abs < 1.0e-7);
    assert!(residual.relative_frobenius < 1.0e-7);
    assert_eq!(residual.projected_fock, vec![-1.0, 0.0, 0.0, -0.5]);
}

#[test]
fn cholesky2_retraction_restores_s_metric_orthonormality() {
    let metric = [
        1.0, 0.1, 0.0, //
        0.1, 1.0, 0.05, //
        0.0, 0.05, 1.0,
    ];
    let trial = [
        1.0, 0.2, //
        0.1, 0.9, //
        0.2, 0.1,
    ];
    let result = metric_retract_cholesky2_f32(&metric, &trial, 3, 2, 1.0e-7).unwrap();
    assert!(result.report.before.max_abs > 1.0e-2);
    assert!(result.report.after_first_pass.max_abs < 2.0e-6);
    assert!(result.report.after_second_pass.max_abs < 5.0e-7);
    assert!(result.report.minimum_cholesky_diagonal > 0.5);
}

#[test]
fn block_preconditioner_solves_local_shifted_system() {
    let fock = [2.0, 0.0, 0.0, 3.0];
    let metric = [1.0, 0.0, 0.0, 1.0];
    let residual = [1.0, -2.0];
    let direction = block_precondition_direction_f32(
        &fock,
        &metric,
        &residual,
        &[0.5],
        &[BlockRangeF32 { start: 0, len: 2 }],
        2,
        1,
        0.5,
        1.0e-6,
    )
    .unwrap();
    assert_close("preconditioned row 0", direction[0], -0.5, 1.0e-6);
    assert_close("preconditioned row 1", direction[1], 2.0 / 3.0, 1.0e-6);
}

#[test]
fn trust_region_clips_the_metric_step() {
    let metric = [1.0, 0.0, 0.0, 1.0];
    let trial = trust_region_trial_f32(&metric, &[1.0, 0.0], &[1.0, 1.0], 2, 1, 1.0, 0.5).unwrap();
    assert_close(
        "direction metric norm",
        trial.direction_metric_norm,
        2.0_f32.sqrt(),
        1.0e-6,
    );
    assert_close(
        "applied trust step",
        trial.applied_step,
        0.5 / 2.0_f32.sqrt(),
        1.0e-6,
    );
}

#[test]
fn mulliken_camm_and_traceless_quadrupole_follow_source_definitions() {
    let n = 2;
    let square = n * n;
    let density = [1.0, 0.0, 0.0, 1.0];
    let overlap = [1.0, 0.0, 0.0, 1.0];
    let mut dipole = vec![0.0; 3 * square];
    dipole[0] = 0.2;
    dipole[3] = 0.3;
    let mut quadrupole = vec![0.0; 6 * square];
    quadrupole[0] = 0.4;
    quadrupole[square + 0] = -0.2;
    let multipoles = mulliken_atomic_multipoles_f32(
        &density,
        &overlap,
        &dipole,
        &quadrupole,
        &[0, 1],
        &[1.0, 1.0],
        n,
    )
    .unwrap();
    assert_close("atom 0 charge", multipoles.charge[0], 0.0, 1.0e-7);
    assert_close("atom 1 charge", multipoles.charge[1], 0.0, 1.0e-7);
    assert_close("atom 0 dipole x", multipoles.dipole[0][0], -0.2, 1.0e-7);
    assert_close("atom 1 dipole x", multipoles.dipole[1][0], -0.3, 1.0e-7);
    assert_close("atom 0 Qxx", multipoles.quadrupole[0][0], -0.5, 1.0e-7);
    assert_close("atom 0 Qyy", multipoles.quadrupole[0][1], 0.4, 1.0e-7);
    assert_close("atom 0 Qzz", multipoles.quadrupole[0][2], 0.1, 1.0e-7);
    let trace =
        multipoles.quadrupole[0][0] + multipoles.quadrupole[0][1] + multipoles.quadrupole[0][2];
    assert_close("traceless quadrupole", trace, 0.0, 2.0e-7);
}

#[test]
fn scc_and_multipole_fock_lowering_match_small_reference_cases() {
    let potential = scc_potential_f32(
        &[2.0, 0.5, 0.5, 3.0],
        &[0.2, -0.1],
        &[0.1, -0.2],
        &[0.3, 0.4],
        &[0.0, 0.0],
    )
    .unwrap();
    assert_close("SCC potential 0", potential[0], 0.462, 1.0e-6);
    assert_close("SCC potential 1", potential[1], -0.396, 1.0e-6);

    let n = 2;
    let square = n * n;
    let fock = multipole_fock_f32(
        &[0.0; 4],
        &[1.0, 0.2, 0.2, 1.0],
        &vec![0.0; 3 * square],
        &vec![0.0; 6 * square],
        &[0, 1],
        &[1.0, 2.0],
        &[[0.0; 3]; 2],
        &[[0.0; 6]; 2],
        n,
    )
    .unwrap();
    for (index, expected) in [1.0, 0.3, 0.3, 2.0].into_iter().enumerate() {
        assert_close("multipole Fock", fock[index], expected, 1.0e-7);
    }
}

#[test]
fn mfx_eq153_f32_matches_the_existing_dense_two_ao_oracle() {
    let overlap = [1.0, 0.2, 0.2, 1.0];
    let density = [0.8, 0.1, 0.1, 0.4];
    let gamma = [0.7, 0.3, 0.3, 0.6];
    let fock = mfx_fock_eq153_f32(&overlap, &density, &gamma, 2).unwrap();
    for (index, expected) in [-0.2938, -0.07395, -0.07395, -0.1366]
        .into_iter()
        .enumerate()
    {
        assert_close("MFX Eq. 153 Fock", fock[index], expected, 2.0e-6);
    }
    assert_close(
        "MFX Eq. 152 energy",
        mfx_energy_from_fock_f32(&fock, &density, 2).unwrap(),
        -0.152235,
        2.0e-6,
    );
}

#[test]
fn gxtb_spin_and_fourth_order_theory_follow_source_equations() {
    let magnetization = [0.2, -0.1, 0.3];
    let shell_to_atom = [0_u32, 0_u32, 1_u32];
    let spin_matrix = [
        2.0, 0.5, 99.0, // source shell 0
        0.5, 3.0, 88.0, // source shell 1
        77.0, 66.0, 1.5, // source shell 2
    ];
    let spin =
        gxtb_spin_energy_potential_f32(&magnetization, &shell_to_atom, &spin_matrix).unwrap();
    for (index, expected) in [0.35, -0.2, 0.45].into_iter().enumerate() {
        assert_close(
            &format!("g-xTB spin potential {index}"),
            spin.potential[index],
            expected,
            2.0e-7,
        );
    }
    assert_close("g-xTB spin energy", spin.energy, 0.1125, 2.0e-7);

    let charges = [0.2, -0.3];
    let derivatives = [0.8, 1.2];
    let fourth = gxtb_fourth_order_energy_potential_f32(&charges, &derivatives).unwrap();
    for atom in 0..charges.len() {
        let q = charges[atom];
        let gamma = derivatives[atom];
        assert_close(
            &format!("g-xTB fourth-order energy partial {atom}"),
            fourth.energy_partials[atom],
            q.powi(4) * gamma / 24.0,
            2.0e-8,
        );
        assert_close(
            &format!("g-xTB fourth-order potential {atom}"),
            fourth.potential[atom],
            q.powi(3) * gamma / 6.0,
            2.0e-8,
        );
    }
    assert_close(
        "g-xTB fourth-order energy reduction",
        fourth.energy,
        fourth.energy_partials.iter().sum(),
        2.0e-8,
    );
}

#[test]
fn gradient_acceptance_uses_the_requested_one_per_mille_limit() {
    let thresholds = AcceptanceThresholdsF32::default();
    assert_eq!(thresholds.gradient_relative, 1.0e-3);
    let reference = [[1.0, 0.0, 0.0], [0.0, -2.0, 0.0]];
    let candidate = [[1.0005, 0.0, 0.0], [0.0, -2.001, 0.0]];
    let gradient_error = gradient_relative_error_f32(&reference, &candidate).unwrap();
    assert!(gradient_error < 1.0e-3);

    let accepted = decide_candidate_f32(
        AcceptanceMetricsF32 {
            current_energy: -10.0,
            candidate_energy: -10.01,
            current_residual_relative: 8.0e-4,
            candidate_residual_relative: 4.0e-4,
            orthogonality_max: 1.0e-5,
            electron_relative: 1.0e-6,
            projector_relative: 2.0e-4,
            gradient_relative: Some(9.0e-4),
        },
        thresholds,
    );
    assert!(accepted.accepted);
    assert!(accepted.converged);

    let rejected = decide_candidate_f32(
        AcceptanceMetricsF32 {
            gradient_relative: Some(1.1e-3),
            ..AcceptanceMetricsF32 {
                current_energy: -10.0,
                candidate_energy: -10.01,
                current_residual_relative: 8.0e-4,
                candidate_residual_relative: 4.0e-4,
                orthogonality_max: 1.0e-5,
                electron_relative: 1.0e-6,
                projector_relative: 2.0e-4,
                gradient_relative: None,
            }
        },
        thresholds,
    );
    assert_eq!(rejected.reason, Some(CandidateRejectReasonF32::Gradient));
}

#[test]
fn native_f32_wgsl_registry_is_unique_valid_and_f32_only() {
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    let kernels = wgsl_kernels().collect::<Vec<_>>();
    let mut identities = BTreeSet::new();
    let mut parsed_sources = BTreeSet::new();
    assert_eq!(kernels.len(), 51);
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
        assert!(
            kernel.source.contains(kernel.canonical_source_name),
            "{} lacks canonical-source provenance {}",
            kernel.source_name,
            kernel.canonical_source_name
        );
        let source_lower = kernel.source.to_ascii_lowercase();
        for forbidden in ["double", "float64", "f64", "enable f16", "spir-v"] {
            assert!(
                !source_lower.contains(forbidden),
                "{} contains forbidden shader token {forbidden}",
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
    assert_eq!(parsed_sources.len(), 51);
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

    let positions = [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [-1.0, 2.0, 2.0]];
    let pairs = [[0, 1], [1, 2]];
    let geometry_cpu = pair_geometry_f32(&positions, &pairs, 1.0e-5).unwrap();
    let geometry_gpu = context
        .pair_geometry_f32(&positions, &pairs, 1.0e-5)
        .unwrap();
    for (index, (cpu, gpu)) in geometry_cpu.iter().zip(&geometry_gpu).enumerate() {
        for component in 0..3 {
            assert_close(
                &format!("WebGPU pair {index} displacement {component}"),
                gpu.displacement[component],
                cpu.displacement[component],
                2.0e-6,
            );
            assert_close(
                &format!("WebGPU pair {index} direction {component}"),
                gpu.direction[component],
                cpu.direction[component],
                2.0e-6,
            );
        }
        assert_close(
            &format!("WebGPU pair {index} distance"),
            gpu.distance,
            cpu.distance,
            2.0e-6,
        );
        assert_close(
            &format!("WebGPU pair {index} inverse distance"),
            gpu.inverse_distance,
            cpu.inverse_distance,
            2.0e-6,
        );
    }

    let charges = [0.2, -0.1];
    let eeqbc_charges = [0.15, -0.05];
    let coordination_numbers = [4.0, 1.0];
    let qvszp_parameters = [[1.1, 0.5, 0.2, -0.1], [0.9, -0.2, 0.3, 0.05]];
    let effective_gpu = context
        .qvszp_effective_charges_f32(
            &charges,
            &eeqbc_charges,
            &coordination_numbers,
            &qvszp_parameters,
        )
        .unwrap();
    let effective_cpu = (0..charges.len())
        .map(|atom| {
            qvszp_effective_charge_f32(
                charges[atom],
                eeqbc_charges[atom],
                coordination_numbers[atom],
                qvszp_parameters[atom],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    for atom in 0..charges.len() {
        assert_close(
            &format!("WebGPU q-vSZP effective charge {atom}"),
            effective_gpu[atom],
            effective_cpu[atom],
            3.0e-6,
        );
    }

    let base = [1.0, 2.0, -0.5];
    let response = [0.5, -0.25, 0.125];
    let primitive_atoms = [0, 1, 0];
    let contractions_gpu = context
        .qvszp_contractions_f32(&base, &response, &primitive_atoms, &effective_gpu)
        .unwrap();
    for primitive in 0..base.len() {
        let expected = response[primitive].mul_add(
            effective_cpu[primitive_atoms[primitive] as usize],
            base[primitive],
        );
        assert_close(
            &format!("WebGPU q-vSZP contraction {primitive}"),
            contractions_gpu[primitive],
            expected,
            3.0e-6,
        );
    }

    let overlap = [4.0, 0.6, 0.2, 9.0];
    let metric_cpu = condition_metric_diagonal_f32(&overlap, 2, 1.0e-6).unwrap();
    let metric_gpu = context.condition_metric_f32(&overlap, 2, 1.0e-6).unwrap();
    for index in 0..4 {
        assert_close(
            &format!("WebGPU conditioned metric {index}"),
            metric_gpu.matrix[index],
            metric_cpu.matrix[index],
            3.0e-6,
        );
    }
    for index in 0..2 {
        assert_close(
            &format!("WebGPU metric scale {index}"),
            metric_gpu.scale[index],
            metric_cpu.scale[index],
            3.0e-6,
        );
    }

    let q = [1.0, 0.1, 0.0, 0.9, 0.2, -0.1];
    let occupations = [1.0, 0.5];
    let density_cpu = density_from_subspace_f32(&q, &occupations, 3, 2).unwrap();
    let density_gpu = context
        .density_from_subspace_f32(&q, &occupations, 3, 2)
        .unwrap();
    for index in 0..density_cpu.len() {
        assert_close(
            &format!("WebGPU density {index}"),
            density_gpu[index],
            density_cpu[index],
            3.0e-6,
        );
    }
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

    let direction = [-0.25, 0.5, 0.125, -0.25, 0.0, 0.75];
    let applied_step = 0.2;
    let q_trial_gpu = context
        .apply_trust_step_f32(&q, &direction, 3, 2, applied_step)
        .unwrap();
    for index in 0..q.len() {
        assert_close(
            &format!("WebGPU trust step {index}"),
            q_trial_gpu[index],
            direction[index].mul_add(applied_step, q[index]),
            3.0e-6,
        );
    }

    let square_lhs = [1.0, 2.0, -0.5, 0.25];
    let square_rhs = [0.5, -1.0, 1.5, 0.75];
    let square_cpu = matmul_f32(&square_lhs, 2, 2, &square_rhs, 2).unwrap();
    let square_gpu = context
        .square_matmul_f32(&square_lhs, &square_rhs, 2)
        .unwrap();
    for index in 0..square_cpu.len() {
        assert_close(
            &format!("WebGPU square matmul {index}"),
            square_gpu[index],
            square_cpu[index],
            3.0e-6,
        );
    }

    let thin_matrix = [
        1.0, 0.2, 0.0, //
        0.2, 1.5, -0.1, //
        0.0, -0.1, 0.8,
    ];
    let thin_left = [
        1.0, 0.2, //
        -0.3, 0.7, //
        0.4, -0.2,
    ];
    let thin_right = [
        0.8, -0.1, //
        0.5, 0.6, //
        -0.2, 0.3,
    ];
    let thin_apply_cpu = apply_square_to_thin_f32(&thin_matrix, &thin_left, 3, 2).unwrap();
    let thin_apply_gpu = context
        .apply_square_to_thin_f32(&thin_matrix, &thin_left, 3, 2)
        .unwrap();
    for index in 0..thin_apply_cpu.len() {
        assert_close(
            &format!("WebGPU thin apply {index}"),
            thin_apply_gpu[index],
            thin_apply_cpu[index],
            4.0e-6,
        );
    }
    let thin_gram_cpu = thin_gram_f32(&thin_left, &thin_right, 3, 2).unwrap();
    let thin_gram_gpu = context
        .thin_gram_f32(&thin_left, &thin_right, 3, 2)
        .unwrap();
    for index in 0..thin_gram_cpu.len() {
        assert_close(
            &format!("WebGPU thin Gram {index}"),
            thin_gram_gpu[index],
            thin_gram_cpu[index],
            4.0e-6,
        );
    }

    let residual_fock = [
        -1.0, 0.1, 0.0, //
        0.1, -0.4, 0.05, //
        0.0, 0.05, 0.3,
    ];
    let residual_metric = [
        1.0, 0.05, 0.0, //
        0.05, 1.0, 0.02, //
        0.0, 0.02, 1.0,
    ];
    let residual_q = [
        0.95, 0.1, //
        0.05, 0.9, //
        0.2, -0.1,
    ];
    let residual_cpu =
        metric_residual_f32(&residual_fock, &residual_metric, &residual_q, 3, 2).unwrap();
    let residual_gpu = context
        .metric_residual_f32(&residual_fock, &residual_metric, &residual_q, 3, 2)
        .unwrap();
    for (label, actual, expected) in [
        (
            "FQ",
            residual_gpu.fock_times_q.as_slice(),
            residual_cpu.fock_times_q.as_slice(),
        ),
        (
            "SQ",
            residual_gpu.metric_times_q.as_slice(),
            residual_cpu.metric_times_q.as_slice(),
        ),
        (
            "projected Fock",
            residual_gpu.projected_fock.as_slice(),
            residual_cpu.projected_fock.as_slice(),
        ),
        (
            "metric residual",
            residual_gpu.residual.as_slice(),
            residual_cpu.residual.as_slice(),
        ),
    ] {
        for index in 0..expected.len() {
            assert_close(
                &format!("WebGPU {label} {index}"),
                actual[index],
                expected[index],
                8.0e-6,
            );
        }
    }
    assert_close(
        "WebGPU residual max abs",
        residual_gpu.max_abs,
        residual_cpu.max_abs,
        8.0e-6,
    );
    assert_close(
        "WebGPU residual relative Frobenius",
        residual_gpu.relative_frobenius,
        residual_cpu.relative_frobenius,
        8.0e-6,
    );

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
    let multipoles_gpu = context
        .mulliken_atomic_multipoles_f32(
            &mulliken_density,
            &mulliken_overlap,
            &mulliken_dipole,
            &mulliken_quadrupole,
            &ao_to_atom,
            &reference_charge,
            mulliken_n,
        )
        .unwrap();
    for atom in 0..reference_charge.len() {
        assert_close(
            &format!("WebGPU Mulliken charge {atom}"),
            multipoles_gpu.charge[atom],
            multipoles_cpu.charge[atom],
            6.0e-6,
        );
        for component in 0..3 {
            assert_close(
                &format!("WebGPU Mulliken dipole {atom}/{component}"),
                multipoles_gpu.dipole[atom][component],
                multipoles_cpu.dipole[atom][component],
                6.0e-6,
            );
        }
        for component in 0..6 {
            assert_close(
                &format!("WebGPU Mulliken quadrupole {atom}/{component}"),
                multipoles_gpu.quadrupole[atom][component],
                multipoles_cpu.quadrupole[atom][component],
                8.0e-6,
            );
        }
    }

    let scc_response = [2.0, 0.5, 0.5, 3.0];
    let scc_charge = [0.2, -0.1];
    let scc_linear = [0.1, -0.2];
    let scc_quadratic = [0.3, 0.4];
    let scc_cubic = [0.05, -0.02];
    let scc_cpu = scc_potential_f32(
        &scc_response,
        &scc_charge,
        &scc_linear,
        &scc_quadratic,
        &scc_cubic,
    )
    .unwrap();
    let scc_gpu = context
        .scc_potential_f32(
            &scc_response,
            &scc_charge,
            &scc_linear,
            &scc_quadratic,
            &scc_cubic,
        )
        .unwrap();
    for index in 0..scc_cpu.len() {
        assert_close(
            &format!("WebGPU SCC potential {index}"),
            scc_gpu[index],
            scc_cpu[index],
            5.0e-6,
        );
    }

    let fock_h0 = [0.1, 0.02, 0.02, 0.2];
    let fock_overlap = [1.0, 0.2, 0.2, 1.0];
    let fock_dipole = [
        0.1, 0.2, 0.3, 0.4, // x
        -0.2, 0.1, 0.05, -0.1, // y
        0.0, 0.03, -0.02, 0.2, // z
    ];
    let fock_quadrupole = (0..24)
        .map(|index| (index as f32 + 1.0) * 0.007 - 0.05)
        .collect::<Vec<_>>();
    let scalar_potential = [0.3, -0.2];
    let dipole_potential = [[0.1, -0.2, 0.3], [-0.1, 0.05, 0.2]];
    let quadrupole_potential = [
        [0.2, -0.1, -0.1, 0.04, -0.03, 0.02],
        [-0.15, 0.05, 0.1, -0.02, 0.01, 0.03],
    ];
    let multipole_fock_cpu = multipole_fock_f32(
        &fock_h0,
        &fock_overlap,
        &fock_dipole,
        &fock_quadrupole,
        &ao_to_atom,
        &scalar_potential,
        &dipole_potential,
        &quadrupole_potential,
        2,
    )
    .unwrap();
    let multipole_fock_gpu = context
        .multipole_fock_f32(
            &fock_h0,
            &fock_overlap,
            &fock_dipole,
            &fock_quadrupole,
            &ao_to_atom,
            &scalar_potential,
            &dipole_potential,
            &quadrupole_potential,
            2,
        )
        .unwrap();
    for index in 0..multipole_fock_cpu.len() {
        assert_close(
            &format!("WebGPU multipole Fock {index}"),
            multipole_fock_gpu[index],
            multipole_fock_cpu[index],
            8.0e-6,
        );
    }

    let hadamard_lhs = [0.5, -2.0, 0.25, 4.0, -0.125];
    let hadamard_rhs = [-1.0, 0.5, 3.0, -0.25, 8.0];
    let hadamard_cpu = hadamard_f32(&hadamard_lhs, &hadamard_rhs).unwrap();
    let hadamard_gpu = context.hadamard_f32(&hadamard_lhs, &hadamard_rhs).unwrap();
    for index in 0..hadamard_cpu.len() {
        assert_close(
            &format!("WebGPU Hadamard {index}"),
            hadamard_gpu[index],
            hadamard_cpu[index],
            2.0e-6,
        );
    }

    let mfx_overlap = [1.0, 0.2, 0.2, 1.0];
    let mfx_density = [0.8, 0.1, 0.1, 0.4];
    let mfx_gamma = [0.7, 0.3, 0.3, 0.6];
    let mfx_cpu = mfx_fock_eq153_f32(&mfx_overlap, &mfx_density, &mfx_gamma, 2).unwrap();
    let mfx_gpu = context
        .mfx_fock_eq153_f32(&mfx_overlap, &mfx_density, &mfx_gamma, 2)
        .unwrap();
    for index in 0..mfx_cpu.len() {
        assert_close(
            &format!("WebGPU MFX Eq. 153 {index}"),
            mfx_gpu[index],
            mfx_cpu[index],
            1.5e-5,
        );
    }

    let precondition_fock = [2.0, 0.0, 0.0, 3.0];
    let precondition_metric = [1.0, 0.0, 0.0, 1.0];
    let precondition_residual = [1.0, -2.0];
    let precondition_blocks = [BlockRangeF32 { start: 0, len: 2 }];
    let precondition_cpu = block_precondition_direction_f32(
        &precondition_fock,
        &precondition_metric,
        &precondition_residual,
        &[0.5],
        &precondition_blocks,
        2,
        1,
        0.5,
        1.0e-6,
    )
    .unwrap();
    let precondition_gpu = context
        .block_precondition_direction_f32(
            &precondition_fock,
            &precondition_metric,
            &precondition_residual,
            &[0.5],
            &precondition_blocks,
            2,
            1,
            0.5,
            1.0e-6,
        )
        .unwrap();
    for index in 0..precondition_cpu.len() {
        assert_close(
            &format!("WebGPU block preconditioner {index}"),
            precondition_gpu[index],
            precondition_cpu[index],
            5.0e-6,
        );
    }
    assert!(context
        .block_precondition_direction_f32(
            &[0.0; 4],
            &[0.0; 4],
            &[1.0, 1.0],
            &[0.0],
            &precondition_blocks,
            2,
            1,
            0.0,
            1.0e-6,
        )
        .is_err());

    let retract_metric = [
        1.0, 0.1, 0.0, //
        0.1, 1.0, 0.05, //
        0.0, 0.05, 1.0,
    ];
    let retract_trial = [
        1.0, 0.2, //
        0.1, 0.9, //
        0.2, 0.1,
    ];
    let retract_cpu =
        metric_retract_cholesky2_f32(&retract_metric, &retract_trial, 3, 2, 1.0e-7).unwrap();
    let retract_gpu = context
        .metric_retract_cholesky2_f32(&retract_metric, &retract_trial, 3, 2, 1.0e-7)
        .unwrap();
    for index in 0..retract_cpu.q.len() {
        assert_close(
            &format!("WebGPU retracted Q {index}"),
            retract_gpu.q[index],
            retract_cpu.q[index],
            1.5e-5,
        );
    }
    assert!(retract_gpu.report.after_second_pass.max_abs < 2.0e-6);
    assert_close(
        "WebGPU minimum Cholesky diagonal",
        retract_gpu.report.minimum_cholesky_diagonal,
        retract_cpu.report.minimum_cholesky_diagonal,
        1.5e-5,
    );
    assert!(context
        .small_cholesky_lower_f32(&[1.0, 2.0, 2.0, 1.0], 2, 1.0e-7)
        .is_err());

    let invariant_reference = [1.0, -2.0, 0.5];
    let invariant_candidate = [1.1, -1.8, 0.4];
    let invariant_aux0 = [0.2, -0.3, 0.4];
    let invariant_aux1 = [-0.5, 0.6, -0.7];
    let invariant_gpu = context
        .invariant_elementwise_f32(
            &invariant_reference,
            &invariant_candidate,
            &invariant_aux0,
            &invariant_aux1,
        )
        .unwrap();
    for index in 0..invariant_reference.len() {
        let difference = invariant_candidate[index] - invariant_reference[index];
        let expected = [
            difference * difference,
            invariant_reference[index] * invariant_reference[index],
            invariant_aux0[index] * invariant_aux0[index],
            invariant_aux1[index] * invariant_aux1[index],
        ];
        for component in 0..4 {
            assert_close(
                &format!("WebGPU invariant partial {index}/{component}"),
                invariant_gpu[index][component],
                expected[component],
                3.0e-6,
            );
        }
    }

    let gxtb_magnetization = [0.2, -0.1, 0.3];
    let gxtb_shell_to_atom = [0_u32, 0_u32, 1_u32];
    let gxtb_spin_matrix = [
        2.0, 0.5, 99.0, // source shell 0
        0.5, 3.0, 88.0, // source shell 1
        77.0, 66.0, 1.5, // source shell 2
    ];
    let gxtb_spin_cpu =
        gxtb_spin_energy_potential_f32(&gxtb_magnetization, &gxtb_shell_to_atom, &gxtb_spin_matrix)
            .unwrap();
    let gxtb_spin_gpu = context
        .gxtb_spin_energy_potential_f32(&gxtb_magnetization, &gxtb_shell_to_atom, &gxtb_spin_matrix)
        .unwrap();
    assert_close(
        "WebGPU g-xTB spin energy",
        gxtb_spin_gpu.energy,
        gxtb_spin_cpu.energy,
        3.0e-6,
    );
    for shell in 0..gxtb_magnetization.len() {
        assert_close(
            &format!("WebGPU g-xTB spin energy partial {shell}"),
            gxtb_spin_gpu.energy_partials[shell],
            gxtb_spin_cpu.energy_partials[shell],
            3.0e-6,
        );
        assert_close(
            &format!("WebGPU g-xTB spin potential {shell}"),
            gxtb_spin_gpu.potential[shell],
            gxtb_spin_cpu.potential[shell],
            3.0e-6,
        );
    }

    let gxtb_atomic_charges = [0.2, -0.3, 0.05];
    let gxtb_fourth_derivatives = [0.8, 1.2, 0.4];
    let gxtb_fourth_cpu =
        gxtb_fourth_order_energy_potential_f32(&gxtb_atomic_charges, &gxtb_fourth_derivatives)
            .unwrap();
    let gxtb_fourth_gpu = context
        .gxtb_fourth_order_energy_potential_f32(&gxtb_atomic_charges, &gxtb_fourth_derivatives)
        .unwrap();
    assert_close(
        "WebGPU g-xTB fourth-order energy",
        gxtb_fourth_gpu.energy,
        gxtb_fourth_cpu.energy,
        3.0e-7,
    );
    for atom in 0..gxtb_atomic_charges.len() {
        assert_close(
            &format!("WebGPU g-xTB fourth-order energy partial {atom}"),
            gxtb_fourth_gpu.energy_partials[atom],
            gxtb_fourth_cpu.energy_partials[atom],
            3.0e-7,
        );
        assert_close(
            &format!("WebGPU g-xTB fourth-order potential {atom}"),
            gxtb_fourth_gpu.potential[atom],
            gxtb_fourth_cpu.potential[atom],
            3.0e-7,
        );
    }
}
