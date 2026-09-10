use super::*;
use std::collections::BTreeSet;

#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_acp.rs"]
mod gxtb_acp;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_acp_pipeline.rs"]
mod gxtb_acp_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_charge_pair.rs"]
mod gxtb_charge_pair;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_diatomic.rs"]
mod gxtb_diatomic;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_eht.rs"]
mod gxtb_eht;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_h0.rs"]
mod gxtb_h0;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_h0_pipeline.rs"]
mod gxtb_h0_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_h1.rs"]
mod gxtb_h1;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_h1_field.rs"]
mod gxtb_h1_field;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_multipole.rs"]
mod gxtb_multipole;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_one_electron.rs"]
mod gxtb_one_electron;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_prepared.rs"]
mod gxtb_prepared;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_qvszp.rs"]
mod gxtb_qvszp;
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
    assert_eq!(kernels.len(), 140);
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
            assert!(
                !executable_source.contains(forbidden),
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
    assert_eq!(parsed_sources.len(), 122);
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
            resident_quadrupole[component * mulliken_square + index] =
                1.5 * mulliken_quadrupole[raw * mulliken_square + index]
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

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_energy_weighted_density_from_subspace_matches_cpu_reference() {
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

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_diis_gram_matches_f64_reference() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping WebGPU DIIS Gram test: {error}");
            return;
        }
    };
    let history = 5usize;
    let len = 4099usize;
    let errors = (0..history)
        .map(|i| {
            (0..len)
                .map(|k| {
                    let x = (k as f32 + 1.0) * (i as f32 + 0.75);
                    1.0e-3 * x.sin() + 3.0e-4 * (0.37 * x).cos()
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let refs = errors.iter().map(Vec::as_slice).collect::<Vec<_>>();
    context.reset_telemetry();
    let actual = context.diis_gram_f32(&refs).expect("WebGPU DIIS Gram");
    for i in 0..history {
        for j in 0..history {
            let expected = errors[i]
                .iter()
                .zip(&errors[j])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>();
            let value = f64::from(actual[i * history + j]);
            let tolerance = 2.0e-5 * expected.abs().max(1.0e-12);
            assert!(
                (value - expected).abs() <= tolerance,
                "DIIS Gram ({i},{j})={value:.12e}, expected {expected:.12e}, tolerance {tolerance:.3e}"
            );
            assert_eq!(actual[i * history + j], actual[j * history + i]);
        }
    }
    let telemetry = context.telemetry_snapshot();
    assert_eq!(telemetry.submissions, 1);
    assert_eq!(telemetry.dispatches, 1);
    assert_eq!(telemetry.hard_waits, 1);
    assert_eq!(telemetry.readback_calls, 1);
    let payload_bytes = history * history * size_of::<f32>();
    let alignment = wgpu::MAP_ALIGNMENT.max(wgpu::COPY_BUFFER_ALIGNMENT) as usize;
    let staging_bytes = payload_bytes.div_ceil(alignment) * alignment;
    assert_eq!(telemetry.readback_bytes, payload_bytes as u64);
    assert_eq!(telemetry.staging_bytes, staging_bytes as u64);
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
        [0.5_f32, 0.0], [-0.25, 1.0 / 6.0],
        [-0.25, 1.0 / 6.0], [-0.25, 1.0 / 6.0],
    ];
    let n = ao_shell.len();
    context.reset_telemetry();
    let actual = context
        .gxtb_kfock_resident_coefficients_f32(
            &shell_state,
            GxtbKfockResidentCoefficientInputF32 {
                pair_base_sp: &pair_base_sp,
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
            actual.cluster1_scales[index][0],
            fixed[1] - 2.0 * rotational,
            2.0e-6,
        );
        assert_close(
            "resident KFOCK cluster-1 PS coefficient",
            actual.cluster1_scales[index][1],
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
    assert_eq!(telemetry.dispatches, 4);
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
                        let pattern = (((row + 1) * (mode + 3) + (col + 2) * (mode * 5 + 1))
                            % 23) as f64 - 11.0;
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
        let gpu = context.resident_fock_diis_sequence_f32(&references)
            .expect("resident correlated-DIIS sequence");
        assert_eq!(gpu.len(), raw_focks.len());
        let mut cpu = FockDiisMixer::from_policy(n, 1, &GxtbScfPolicy::recovered_default());
        let mut coefficient_error_max = 0.0_f64;
        let mut mixed_error_max = 0.0_f64;
        for (cycle, (raw, actual)) in raw_focks.iter().zip(&gpu).enumerate() {
            let mut fock = ndarray::Array2::from_shape_vec(
                (n, n), raw.iter().copied().map(f64::from).collect(),
            ).expect("correlated DIIS matrix");
            cpu.extrapolate_for_cycle(cycle, std::slice::from_mut(&mut fock), None)
                .expect("f64 correlated-DIIS step");
            assert_eq!(actual.mixed_fock.len(), fock.len());
            assert!(actual.mixed_fock.iter().all(|value| value.is_finite()));
            let mixed_error = fock.iter().zip(&actual.mixed_fock)
                .map(|(&expected, &value)| (expected - f64::from(value)).abs())
                .fold(0.0_f64, f64::max);
            if let Some(expected) = cpu.last_coefficients() {
                assert_eq!(expected.len(), actual.history_len);
                assert!(actual.coefficients.len() >= expected.len());
                assert!(actual.coefficients[expected.len()..].iter().all(|&value| value == 0.0));
                assert!(actual.coefficients.iter().all(|value| value.is_finite()));
                let coefficient_error = expected.iter().zip(&actual.coefficients)
                    .map(|(&reference, &value)| (reference - f64::from(value)).abs())
                    .fold(0.0_f64, f64::max);
                eprintln!("CORRELATED_DIIS n={n} cycle={} coefficient_error={coefficient_error:e} mixed_error={mixed_error:e}", cycle + 1);
                coefficient_error_max = coefficient_error_max.max(coefficient_error);
            }
            mixed_error_max = mixed_error_max.max(mixed_error);
        }
        assert!(coefficient_error_max <= 2.0e-5, "n={n} coefficient error {coefficient_error_max:e}");
        assert!(mixed_error_max <= 1.0e-6, "n={n} mixed-Fock error {mixed_error_max:e}");
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_spectral_step_refreshes_changed_metric() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let fock = [-1.0_f32, 0.0, 0.0, 0.5];
    for scale in [1.0_f32, 0.5, 1.0] {
        let orthogonalizer = [scale, 0.0, 0.0, 1.0];
        let actual = context.generalized_scf_spectral_step_resident_f32(
            &[&fock], &orthogonalizer, [1.0; 2], 1, 2, 2, 1.0e-6,
        ).unwrap();
        assert_close("changed metric eigenvalue", actual.eigenvalues[0][0], -scale * scale, 1.0e-6);
        assert_close("changed metric density", actual.densities[0][0], 2.0 * scale * scale, 1.0e-6);
        assert_close("changed metric virtual eigenvalue", actual.eigenvalues[0][1], 0.5, 1.0e-6);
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
    assert_eq!(telemetry.upload_bytes, (2 * n * n * size_of::<f32>()) as u64);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_occupied_subspace_step_matches_cpu_and_reuses_buffers() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident occupied-subspace WebGPU test: {error}");
            return;
        }
    };
    let n = 8usize;
    let m = 3usize;
    let mut fock = vec![0.0_f32; n * n];
    let diagonal = [-1.10_f32, -0.82, -0.55, 0.12, 0.39, 0.67, 0.91, 1.24];
    for row in 0..n {
        fock[row * n + row] = diagonal[row];
        for col in 0..row {
            let value =
                0.018 * (((row * 11 + col * 7 + 3) % 9) as f32 - 4.0) / (1.0 + (row - col) as f32);
            fock[row * n + col] = value;
            fock[col * n + row] = value;
        }
    }
    let metric = (0..n * n)
        .map(|index| if index / n == index % n { 1.0_f32 } else { 0.0 })
        .collect::<Vec<_>>();
    let mut q = vec![0.0_f32; n * m];
    for orbital in 0..m {
        q[orbital * m + orbital] = 1.0;
    }
    let occupations = vec![2.0_f32; m];
    let blocks = [
        BlockRangeF32 { start: 0, len: 4 },
        BlockRangeF32 { start: 4, len: 4 },
    ];
    let level_shift = 0.45_f32;
    let pivot_floor = 1.0e-5_f32;
    let applied_step = 1.0_f32;
    let diagonal_floor = 1.0e-7_f32;
    let dipole_integrals = vec![0.0_f32; 3 * n * n];
    let quadrupole_integrals = vec![0.0_f32; 6 * n * n];
    let ao_to_shell = (0..n).map(|ao| (ao / 2) as u32).collect::<Vec<_>>();
    let ao_to_atom = ao_to_shell.clone();
    let reference_shell = vec![2.0_f32; n / 2];
    let reference_atom = reference_shell.clone();
    let mulliken_input = GxtbMullikenInputF32 {
        overlap: &metric,
        dipole_integrals: &dipole_integrals,
        quadrupole_integrals: &quadrupole_integrals,
        ao_to_shell: &ao_to_shell,
        ao_to_atom: &ao_to_atom,
        reference_shell: &reference_shell,
        reference_atom: &reference_atom,
    };

    let cpu_residual =
        metric_residual_f32(&fock, &metric, &q, n, m).expect("CPU occupied-subspace residual");
    let projected_eigenvalues = (0..m)
        .map(|index| cpu_residual.projected_fock[index * m + index])
        .collect::<Vec<_>>();
    let direction = block_precondition_direction_f32(
        &fock,
        &metric,
        &cpu_residual.residual,
        &projected_eigenvalues,
        &blocks,
        n,
        m,
        level_shift,
        pivot_floor,
    )
    .expect("CPU occupied-subspace preconditioner");
    let trial =
        trust_region_trial_f32(&metric, &q, &direction, n, m, applied_step, f32::MAX.sqrt())
            .expect("CPU occupied-subspace trial");
    assert!((trial.applied_step - applied_step).abs() <= f32::EPSILON);
    let cpu_retracted = metric_retract_cholesky2_f32(&metric, &trial.q_trial, n, m, diagonal_floor)
        .expect("CPU occupied-subspace retraction");
    let cpu_density = density_from_subspace_f32(&cpu_retracted.q, &occupations, n, m)
        .expect("CPU occupied-subspace density");

    let first = context
        .occupied_subspace_mulliken_step_resident_f32(
            &fock,
            &metric,
            &q,
            &occupations,
            &blocks,
            n,
            m,
            level_shift,
            pivot_floor,
            applied_step,
            diagonal_floor,
            Some(mulliken_input),
        )
        .expect("first resident occupied-subspace step");
    let compare = |label: &str, actual: &[f32], expected: &[f32], tolerance: f32| {
        assert_eq!(actual.len(), expected.len(), "{label} length");
        let mut difference = 0.0_f64;
        let mut scale = 0.0_f64;
        for (&lhs, &rhs) in actual.iter().zip(expected) {
            let delta = f64::from(lhs) - f64::from(rhs);
            difference += delta * delta;
            scale += f64::from(rhs) * f64::from(rhs);
        }
        let relative = difference.sqrt() / scale.max(f64::MIN_POSITIVE).sqrt();
        assert!(
            relative <= f64::from(tolerance),
            "resident occupied-subspace {label} relative error {relative:.6e} exceeds {tolerance:.3e}"
        );
    };
    compare("Q", &first.q, &cpu_retracted.q, 8.0e-5);
    compare("density", &first.density, &cpu_density, 1.2e-4);
    compare("residual", &first.residual, &cpu_residual.residual, 8.0e-5);
    compare(
        "projected Fock",
        &first.projected_fock,
        &cpu_residual.projected_fock,
        8.0e-5,
    );
    compare(
        "projected diagonal",
        &first.projected_eigenvalues,
        &projected_eigenvalues,
        8.0e-5,
    );
    let standalone_mulliken = context
        .gxtb_mulliken_state_f32(
            &first.density,
            None,
            &metric,
            &dipole_integrals,
            &quadrupole_integrals,
            &ao_to_shell,
            &ao_to_atom,
            &reference_shell,
            &reference_atom,
            n,
        )
        .expect("standalone resident-density Mulliken state");
    let combined_mulliken = first
        .mulliken
        .as_ref()
        .expect("same-submission Mulliken state");
    for owner in 0..reference_shell.len() {
        compare(
            "Mulliken shell",
            &combined_mulliken.shell[owner],
            &standalone_mulliken.shell[owner],
            2.0e-6,
        );
        compare(
            "Mulliken atom",
            &combined_mulliken.atom[owner],
            &standalone_mulliken.atom[owner],
            2.0e-6,
        );
        for component in 0..2 {
            compare(
                "Mulliken dipole",
                &combined_mulliken.dipole[owner][component],
                &standalone_mulliken.dipole[owner][component],
                2.0e-6,
            );
            compare(
                "Mulliken quadrupole",
                &combined_mulliken.quadrupole[owner][component],
                &standalone_mulliken.quadrupole[owner][component],
                2.0e-6,
            );
        }
    }
    let orthogonality = metric_orthogonality_error_f32(&metric, &first.q, n, m)
        .expect("resident occupied-subspace orthogonality");
    assert!(orthogonality.max_abs <= 2.0e-5, "{orthogonality:?}");

    // Close the cold device-request interval before measuring the warm graph.
    context.emit_telemetry("resident_occupied_subspace_warmup");
    context.reset_telemetry();
    let second = context
        .occupied_subspace_mulliken_step_resident_f32(
            &fock,
            &metric,
            &first.q,
            &occupations,
            &blocks,
            n,
            m,
            level_shift,
            pivot_floor,
            applied_step,
            diagonal_floor,
            Some(mulliken_input),
        )
        .expect("second resident occupied-subspace step");
    let first_norm = first
        .residual
        .iter()
        .map(|&value| f64::from(value) * f64::from(value))
        .sum::<f64>()
        .sqrt();
    let second_norm = second
        .residual
        .iter()
        .map(|&value| f64::from(value) * f64::from(value))
        .sum::<f64>()
        .sqrt();
    assert!(
        second_norm < first_norm,
        "resident occupied-subspace residual did not decrease: {first_norm:.6e} -> {second_norm:.6e}"
    );
    let telemetry = context.telemetry_snapshot();
    assert_eq!(telemetry.device_requests, 0);
    assert_eq!(telemetry.pipeline_compilations, 0);
    assert_eq!(telemetry.submissions, 1);
    assert_eq!(telemetry.dispatches, 16);
    assert_eq!(telemetry.hard_waits, 1);
    assert_eq!(telemetry.readback_calls, 1);
    assert_eq!(telemetry.upload_calls, 2);
    assert_eq!(
        telemetry.upload_bytes,
        ((n * n + n * m) * size_of::<f32>()) as u64
    );
    assert_eq!(telemetry.staging_allocations, 0);
    assert_eq!(telemetry.staging_reuses, 1);
}

#[test]
#[ignore = "manual resident occupied-subspace throughput and accuracy gate"]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_occupied_subspace_benchmark() {
    use std::{hint::black_box, time::Instant};

    let context = WebGpuContext::request_blocking()
        .expect("request resident occupied-subspace benchmark context");
    let sizes = std::env::var("TB_GXTB_SUBSPACE_SIZES")
        .unwrap_or_else(|_| "66,132,198".to_string())
        .split(',')
        .map(|value| value.parse::<usize>().expect("parse subspace size"))
        .collect::<Vec<_>>();
    let samples = std::env::var("TB_GXTB_SUBSPACE_SAMPLES")
        .ok()
        .map(|value| value.parse::<usize>().expect("parse subspace samples"))
        .unwrap_or(5);
    for n in sizes {
        let m = (n / 3).max(1);
        let mut fock = vec![0.0_f32; n * n];
        for row in 0..n {
            fock[row * n + row] = -1.25 + 2.5 * row as f32 / n as f32;
            for col in 0..row {
                let distance = (row - col) as f32;
                let phase = ((row * 37 + col * 19 + 11) % 97) as f32 - 48.0;
                let value = phase * 2.0e-5 / (1.0 + distance);
                fock[row * n + col] = value;
                fock[col * n + row] = value;
            }
        }
        let metric = (0..n * n)
            .map(|index| if index / n == index % n { 1.0_f32 } else { 0.0 })
            .collect::<Vec<_>>();
        let mut q = vec![0.0_f32; n * m];
        for orbital in 0..m {
            q[orbital * m + orbital] = 1.0;
        }
        let occupations = vec![2.0_f32; m];
        let blocks = (0..n)
            .step_by(8)
            .map(|start| BlockRangeF32 {
                start,
                len: (n - start).min(8),
            })
            .collect::<Vec<_>>();
        q = context
            .occupied_subspace_step_resident_f32(
                &fock,
                &metric,
                &q,
                &occupations,
                &blocks,
                n,
                m,
                0.45,
                1.0e-5,
                1.0,
                1.0e-7,
            )
            .expect("warm resident occupied-subspace benchmark")
            .q;
        let repeats = match n {
            0..=96 => 16,
            97..=160 => 8,
            _ => 4,
        };
        let mut timings = Vec::with_capacity(samples);
        for _ in 0..samples {
            let started = Instant::now();
            for _ in 0..repeats {
                q = black_box(
                    context
                        .occupied_subspace_step_resident_f32(
                            &fock,
                            &metric,
                            &q,
                            &occupations,
                            &blocks,
                            n,
                            m,
                            0.45,
                            1.0e-5,
                            1.0,
                            1.0e-7,
                        )
                        .expect("resident occupied-subspace benchmark step"),
                )
                .q;
            }
            timings.push(started.elapsed().as_secs_f64() * 1.0e3 / repeats as f64);
        }
        timings.sort_by(f64::total_cmp);
        let median = timings[timings.len() / 2];
        let residual = metric_residual_f32(&fock, &metric, &q, n, m).expect("benchmark residual");
        eprintln!(
            "OBSERVATION {{\"experiment_id\":\"P6-resident-occupied-subspace\",\"n\":{n},\"m\":{m},\"samples\":{samples},\"repeats\":{repeats},\"gpu_ms\":{median:.9},\"residual_relative\":{:.12e}}}",
            residual.relative_frobenius
        );
    }
}

#[test]
#[ignore = "manual resident spectral WebGPU versus CPU LAPACK throughput gate"]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_spectral_vs_cpu_lapack_benchmark() {
    use ndarray::{Array1, Array2};
    use std::{hint::black_box, time::Instant};

    let context =
        WebGpuContext::request_blocking().expect("request WebGPU spectral benchmark context");
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    let sizes = std::env::var("TB_GXTB_SPECTRAL_SIZES")
        .unwrap_or_else(|_| "66,132,198,256".to_string())
        .split(',')
        .map(|value| value.parse::<usize>().expect("parse spectral size"))
        .collect::<Vec<_>>();
    let samples = std::env::var("TB_GXTB_SPECTRAL_SAMPLES")
        .ok()
        .map(|value| value.parse::<usize>().expect("parse spectral samples"))
        .unwrap_or(5);

    for n in sizes {
        assert!((1..=256).contains(&n));
        let mut fock = Array2::<f64>::zeros((n, n));
        for row in 0..n {
            fock[[row, row]] = -1.25 + 2.5 * row as f64 / n.max(1) as f64;
            for col in 0..row {
                let distance = (row - col) as f64;
                let phase = ((row * 37 + col * 19 + 11) % 97) as f64 - 48.0;
                let value = phase * 2.0e-5 / (1.0 + distance);
                fock[[row, col]] = value;
                fock[[col, row]] = value;
            }
        }
        let overlap = Array2::<f64>::eye(n);
        let orthogonalizer = (0..n * n)
            .map(|index| if index / n == index % n { 1.0_f32 } else { 0.0 })
            .collect::<Vec<_>>();
        let fock_f32 = fock.iter().map(|&value| value as f32).collect::<Vec<_>>();
        let electron_counts = [0.25 * n as f32, 0.25 * n as f32];

        let mut solver = crate::scf::solver::GeneralizedEigenSolver::new(n)
            .expect("construct CPU LAPACK eigensolver");
        solver
            .prepare_overlap(&overlap)
            .expect("prepare identity overlap");
        let mut scratch = fock.clone();
        let mut cpu_values = Array1::<f64>::zeros(n);
        let mut cpu_vectors = Array2::<f64>::zeros((n, n));
        solver
            .solve_into_prepared_in_place(&mut scratch, &overlap, &mut cpu_values, &mut cpu_vectors)
            .expect("warm CPU generalized eigensolve");
        let gpu_warm = context
            .generalized_scf_spectral_step_resident_f32(
                &[fock_f32.as_slice()],
                &orthogonalizer,
                electron_counts,
                1,
                n,
                24,
                1.0e-6,
            )
            .expect("warm resident GPU spectral step");
        let max_eigenvalue_error = cpu_values
            .iter()
            .zip(&gpu_warm.eigenvalues[0])
            .map(|(&cpu, &gpu)| (cpu - f64::from(gpu)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_eigenvalue_error <= 2.0e-4,
            "resident spectral n={n} maximum eigenvalue error {max_eigenvalue_error:.6e}"
        );

        let repeats = match n {
            0..=96 => 16,
            97..=160 => 8,
            161..=224 => 4,
            _ => 3,
        };
        let mut cpu_ms = Vec::with_capacity(samples);
        let mut gpu_ms = Vec::with_capacity(samples);
        for sample in 0..samples {
            let order = if sample % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for gpu in order {
                let started = Instant::now();
                if gpu {
                    for _ in 0..repeats {
                        black_box(
                            context
                                .generalized_scf_spectral_step_resident_f32(
                                    &[fock_f32.as_slice()],
                                    &orthogonalizer,
                                    electron_counts,
                                    1,
                                    n,
                                    24,
                                    1.0e-6,
                                )
                                .expect("resident GPU spectral benchmark"),
                        );
                    }
                } else {
                    for _ in 0..repeats {
                        scratch.assign(&fock);
                        solver
                            .solve_into_prepared_in_place(
                                &mut scratch,
                                &overlap,
                                &mut cpu_values,
                                &mut cpu_vectors,
                            )
                            .expect("CPU LAPACK spectral benchmark");
                        black_box((&cpu_values, &cpu_vectors));
                    }
                }
                let per_step_ms = started.elapsed().as_secs_f64() * 1.0e3 / repeats as f64;
                if gpu {
                    gpu_ms.push(per_step_ms);
                } else {
                    cpu_ms.push(per_step_ms);
                }
            }
        }
        cpu_ms.sort_by(f64::total_cmp);
        gpu_ms.sort_by(f64::total_cmp);
        let cpu = cpu_ms[cpu_ms.len() / 2];
        let gpu = gpu_ms[gpu_ms.len() / 2];
        eprintln!(
            "OBSERVATION {{\"experiment_id\":\"P5b-resident-spectral-vs-cpu\",\"n\":{n},\"repeats\":{repeats},\"samples\":{samples},\"cpu_ms\":{cpu:.9},\"gpu_ms\":{gpu:.9},\"cpu_over_gpu_speedup\":{:.9},\"max_eigenvalue_error\":{max_eigenvalue_error:.12e}}}",
            cpu / gpu
        );
    }
}
