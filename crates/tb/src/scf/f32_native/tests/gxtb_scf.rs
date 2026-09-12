use super::super::*;
use super::assert_close;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance,
        "{label}: actual={actual:.9e}, expected={expected:.9e}, error={error:.3e}, tolerance={tolerance:.3e}"
    );
}

fn aes_fixture() -> (
    [[f32; 3]; 3],
    [GxtbAesAtomF32; 3],
    [f32; 9],
    GxtbAesDampingF32,
    GxtbAesWeightsF32,
) {
    let positions = [[0.0, 0.0, 0.0], [1.7, -0.4, 0.6], [-0.8, 1.3, 1.1]];
    let atoms = [
        GxtbAesAtomF32 {
            charge: 0.24,
            dipole: [0.11, -0.07, 0.03],
            quadrupole: [0.08, -0.02, -0.04, 0.01, 0.03, -0.04],
            dipole_response: 0.9,
        },
        GxtbAesAtomF32 {
            charge: -0.31,
            dipole: [-0.05, 0.13, -0.09],
            quadrupole: [-0.03, 0.04, 0.06, -0.02, 0.01, -0.03],
            dipole_response: 1.1,
        },
        GxtbAesAtomF32 {
            charge: 0.07,
            dipole: [0.06, 0.02, 0.12],
            quadrupole: [0.02, 0.01, -0.05, 0.03, -0.04, 0.03],
            dipole_response: 0.75,
        },
    ];
    let reference = [0.0, 2.2, 2.4, 2.2, 0.0, 2.1, 2.4, 2.1, 0.0];
    let damping = GxtbAesDampingF32 {
        amplitudes: [0.34059102, 0.16913106, 0.07403434, -0.02],
        slopes: [0.5, 1.0, 1.0, 1.0],
    };
    let weights = GxtbAesWeightsF32 {
        charge_dipole: 0.91,
        dipole_dipole: 1.07,
        charge_quadrupole: 0.83,
        dipole_quadrupole: 0.72,
        quadrupole_quadrupole: 0.64,
    };
    (positions, atoms, reference, damping, weights)
}

fn fock_fixture() -> (
    usize,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<u32>,
    Vec<u32>,
    Vec<[f32; 2]>,
    Vec<[[f32; 3]; 2]>,
    Vec<[[f32; 6]; 2]>,
) {
    let n = 3;
    let square = n * n;
    let h0 = vec![
        -0.8, 0.12, -0.04, //
        0.12, -0.5, 0.09, //
        -0.04, 0.09, -0.3,
    ];
    let overlap = vec![
        1.0, 0.18, -0.03, //
        0.18, 1.0, 0.14, //
        -0.03, 0.14, 1.0,
    ];
    let mut dipole = vec![0.0; 3 * square];
    let mut quadrupole = vec![0.0; 6 * square];
    for component in 0..3 {
        for row in 0..n {
            for col in 0..n {
                let index = row * n + col;
                dipole[component * square + index] =
                    0.013 * (component + 1) as f32 * (1 + 2 * row + col) as f32;
            }
        }
    }
    for component in 0..6 {
        for row in 0..n {
            for col in 0..n {
                let index = row * n + col;
                quadrupole[component * square + index] =
                    -0.004 * (component + 1) as f32 * (1 + row + 3 * col) as f32;
            }
        }
    }
    let ao_to_atom = vec![0, 0, 1];
    let ao_to_shell = vec![0, 1, 2];
    let shell = vec![[0.12, -0.03], [-0.08, 0.05], [0.17, 0.02]];
    let dipole_potential = vec![
        [[0.08, -0.02, 0.03], [-0.01, 0.04, 0.02]],
        [[-0.05, 0.06, -0.01], [0.03, -0.02, 0.05]],
    ];
    let quadrupole_potential = vec![
        [
            [0.02, -0.01, 0.04, -0.03, 0.01, 0.05],
            [-0.02, 0.03, 0.01, 0.04, -0.01, 0.02],
        ],
        [
            [-0.01, 0.05, -0.02, 0.03, 0.02, -0.04],
            [0.04, -0.02, 0.03, -0.01, 0.05, 0.01],
        ],
    ];
    (
        n,
        h0,
        overlap,
        dipole,
        quadrupole,
        ao_to_atom,
        ao_to_shell,
        shell,
        dipole_potential,
        quadrupole_potential,
    )
}

#[test]
fn finite_aes_potential_activates_every_rank_and_conserves_pair_charge_response() {
    let (positions, atoms, reference, damping, weights) = aes_fixture();
    let full =
        gxtb_aes_atom_potential_f32(&positions, &atoms, &reference, damping, weights).unwrap();
    assert!(full.atom_scalar.iter().any(|value| value.abs() > 1.0e-7));
    assert!(full
        .atom_dipole
        .iter()
        .flatten()
        .any(|value| value.abs() > 1.0e-7));
    assert!(full
        .atom_quadrupole
        .iter()
        .flatten()
        .any(|value| value.abs() > 1.0e-7));

    for (label, disabled) in [
        (
            "dipole-quadrupole",
            GxtbAesWeightsF32 {
                dipole_quadrupole: 0.0,
                ..weights
            },
        ),
        (
            "quadrupole-quadrupole",
            GxtbAesWeightsF32 {
                quadrupole_quadrupole: 0.0,
                ..weights
            },
        ),
    ] {
        let reduced =
            gxtb_aes_atom_potential_f32(&positions, &atoms, &reference, damping, disabled).unwrap();
        let delta = full
            .atom_dipole
            .iter()
            .flatten()
            .zip(reduced.atom_dipole.iter().flatten())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .chain(
                full.atom_quadrupole
                    .iter()
                    .flatten()
                    .zip(reduced.atom_quadrupole.iter().flatten())
                    .map(|(lhs, rhs)| (lhs - rhs).abs()),
            )
            .fold(0.0_f32, f32::max);
        assert!(delta > 1.0e-8, "{label} rank must affect the potential");
    }
}

#[test]
fn exact_scf_fock_exposes_charge_plus_minus_magnetization_channels() {
    let (n, h0, overlap, dipole, quadrupole, ao_atom, ao_shell, shell, vdp, vqp) = fock_fixture();
    let unrestricted = gxtb_scf_fock_f32(
        &h0,
        &overlap,
        &dipole,
        &quadrupole,
        &ao_atom,
        &ao_shell,
        &shell,
        &vdp,
        &vqp,
        2,
        n,
    )
    .unwrap();
    let beta = unrestricted.beta.as_ref().unwrap();
    let mut charge_only_shell = shell.clone();
    for value in &mut charge_only_shell {
        value[1] = 0.0;
    }
    let mut charge_only_vdp = vdp.clone();
    let mut charge_only_vqp = vqp.clone();
    for value in &mut charge_only_vdp {
        value[1] = [0.0; 3];
    }
    for value in &mut charge_only_vqp {
        value[1] = [0.0; 6];
    }
    let restricted = gxtb_scf_fock_f32(
        &h0,
        &overlap,
        &dipole,
        &quadrupole,
        &ao_atom,
        &ao_shell,
        &charge_only_shell,
        &charge_only_vdp,
        &charge_only_vqp,
        1,
        n,
    )
    .unwrap();
    for index in 0..n * n {
        close(
            &format!("charge average {index}"),
            0.5 * (unrestricted.alpha[index] + beta[index]),
            restricted.alpha[index],
            3.0e-7,
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_finite_aes_and_exact_scf_fock_match_native_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping g-xTB SCF Metal test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);

    let (positions, atoms, reference, damping, weights) = aes_fixture();
    let cpu =
        gxtb_aes_atom_potential_f32(&positions, &atoms, &reference, damping, weights).unwrap();
    let gpu = context
        .gxtb_aes_atom_potential_f32(&positions, &atoms, &reference, damping, weights)
        .unwrap();
    for atom in 0..positions.len() {
        close(
            &format!("AES scalar {atom}"),
            gpu.atom_scalar[atom],
            cpu.atom_scalar[atom],
            1.5e-5,
        );
        for component in 0..3 {
            close(
                &format!("AES dipole {atom}/{component}"),
                gpu.atom_dipole[atom][component],
                cpu.atom_dipole[atom][component],
                1.5e-5,
            );
        }
        for component in 0..6 {
            close(
                &format!("AES quadrupole {atom}/{component}"),
                gpu.atom_quadrupole[atom][component],
                cpu.atom_quadrupole[atom][component],
                2.0e-5,
            );
        }
    }

    let (n, h0, overlap, dipole, quadrupole, ao_atom, ao_shell, shell, vdp, vqp) = fock_fixture();
    let cpu = gxtb_scf_fock_f32(
        &h0,
        &overlap,
        &dipole,
        &quadrupole,
        &ao_atom,
        &ao_shell,
        &shell,
        &vdp,
        &vqp,
        2,
        n,
    )
    .unwrap();
    let gpu = context
        .gxtb_scf_fock_f32(
            &h0,
            &overlap,
            &dipole,
            &quadrupole,
            &ao_atom,
            &ao_shell,
            &shell,
            &vdp,
            &vqp,
            2,
            n,
        )
        .unwrap();
    let cpu_beta = cpu.beta.as_ref().unwrap();
    let gpu_beta = gpu.beta.as_ref().unwrap();
    for index in 0..n * n {
        close(
            &format!("SCF alpha Fock {index}"),
            gpu.alpha[index],
            cpu.alpha[index],
            2.0e-6,
        );
        close(
            &format!("SCF beta Fock {index}"),
            gpu_beta[index],
            cpu_beta[index],
            2.0e-6,
        );
    }
    for row in 0..n {
        for col in 0..row {
            assert_eq!(
                gpu.alpha[row * n + col].to_bits(),
                gpu.alpha[col * n + row].to_bits(),
                "WebGPU base alpha Fock must be exactly symmetric at ({row}, {col})"
            );
            assert_eq!(
                gpu_beta[row * n + col].to_bits(),
                gpu_beta[col * n + row].to_bits(),
                "WebGPU base beta Fock must be exactly symmetric at ({row}, {col})"
            );
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn resident_fused_potential_fock_and_density_match_individual_webgpu_paths() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident WebGPU parity test: {error}");
            return;
        }
    };
    let qsh = [0.15_f32, -0.08];
    let qat = [0.12_f32, -0.05];
    let shell_to_atom = [0_u32, 1_u32];
    let onsite = [0.3_f32, -0.2];
    let offsite = [0.04_f32, -0.03];
    let second = [1.2_f32, 0.25, 0.25, 0.9];
    let gamma = [0.8_f32, 1.1];
    let tau = [1.0_f32, 0.2, 0.2, 1.0];
    let fourth = [0.07_f32, -0.03];
    let magnetization = [0.2_f32, -0.1];
    let spin_matrix = [1.4_f32, 0.0, 0.0, 0.9];
    let positions = [[0.0_f32, 0.0, 0.0], [2.2, 0.3, -0.1]];
    let reference = [0.0_f32, 2.0, 2.0, 0.0];
    let aes_atoms = [
        GxtbAesAtomF32 {
            charge: 0.12,
            dipole: [0.03, -0.02, 0.01],
            quadrupole: [0.02, -0.01, -0.01, 0.005, -0.004, 0.003],
            dipole_response: 0.8,
        },
        GxtbAesAtomF32 {
            charge: -0.05,
            dipole: [-0.01, 0.04, -0.02],
            quadrupole: [-0.03, 0.01, 0.02, -0.006, 0.002, -0.004],
            dipole_response: 1.1,
        },
    ];
    let damping = GxtbAesDampingF32 {
        amplitudes: [0.4, 0.3, 0.2, 0.1],
        slopes: [1.0, 1.1, 1.2, 1.3],
    };
    let weights = GxtbAesWeightsF32 {
        charge_dipole: 1.0,
        dipole_dipole: 0.8,
        charge_quadrupole: 0.7,
        dipole_quadrupole: 0.6,
        quadrupole_quadrupole: 0.5,
    };
    let switch = GxtbFirstOrderSwitchF32::default();
    let tb1 = context
        .gxtb_first_order_energy_potential_f32(
            &qsh,
            &qat,
            &shell_to_atom,
            &onsite,
            &offsite,
            switch,
        )
        .unwrap();
    let tb2 = context
        .gxtb_second_order_energy_potential_f32(&qsh, &second)
        .unwrap();
    let tb3 = context
        .gxtb_third_order_energy_potential_f32(&qsh, &gamma, &tau)
        .unwrap();
    let tb4 = context
        .gxtb_fourth_order_shell_energy_potential_f32(&qsh, &fourth)
        .unwrap();
    let spin = context
        .gxtb_spin_energy_potential_f32(&magnetization, &shell_to_atom, &spin_matrix)
        .unwrap();
    let aes = context
        .gxtb_aes_atom_potential_f32(&positions, &aes_atoms, &reference, damping, weights)
        .unwrap();
    context.reset_gxtb_scf_resident();
    context.ensure_gxtb_geometry_signature(0xA11CE);
    context
        .prepare_gxtb_potential_resident_f32(
            0,
            &shell_to_atom,
            &onsite,
            &offsite,
            switch,
            &second,
            Some(&gamma),
            Some(&tau),
            &fourth,
            Some(&spin_matrix),
            &positions,
            &[aes_atoms[0].dipole_response, aes_atoms[1].dipole_response],
            &reference,
            damping,
            weights,
        )
        .unwrap();
    let bundled = context
        .gxtb_potential_resident_f32(&qsh, &qat, Some(&magnetization), &aes_atoms)
        .unwrap();
    for (actual, expected) in bundled
        .tb1_shell
        .iter()
        .map(|value| &value[1])
        .zip(&tb1.local_shell_potential)
        .chain(bundled.tb1_atom.iter().zip(&tb1.atom_potential))
        .chain(
            bundled
                .tb2
                .iter()
                .map(|value| &value[1])
                .zip(&tb2.potential),
        )
        .chain(
            bundled
                .tb3
                .as_ref()
                .unwrap()
                .iter()
                .map(|value| &value[1])
                .zip(&tb3.potential),
        )
        .chain(
            bundled
                .tb4
                .iter()
                .map(|value| &value[1])
                .zip(&tb4.potential),
        )
        .chain(
            bundled
                .spin
                .as_ref()
                .unwrap()
                .iter()
                .map(|value| &value[1])
                .zip(&spin.potential),
        )
    {
        assert_close("resident potential", *actual, *expected, 2.0e-6);
    }
    for atom in 0..aes_atoms.len() {
        assert_close(
            "resident AES scalar",
            bundled.aes.atom_scalar[atom],
            aes.atom_scalar[atom],
            2.0e-6,
        );
        for component in 0..3 {
            assert_close(
                "resident AES dipole",
                bundled.aes.atom_dipole[atom][component],
                aes.atom_dipole[atom][component],
                2.0e-6,
            );
        }
        for component in 0..6 {
            assert_close(
                "resident AES quadrupole",
                bundled.aes.atom_quadrupole[atom][component],
                aes.atom_quadrupole[atom][component],
                2.0e-6,
            );
        }
    }

    let n = 2;
    let h0 = [0.2_f32, 0.03, 0.03, -0.1];
    let overlap = [1.0_f32, 0.15, 0.15, 1.0];
    let dipole = [
        0.1, 0.02, -0.01, 0.2, 0.0, 0.03, 0.04, -0.1, -0.02, 0.01, 0.03, 0.05,
    ];
    let quadrupole = (0..24)
        .map(|index| 0.005 * (index as f32 - 7.0))
        .collect::<Vec<_>>();
    let ao_to_atom = [0_u32, 1_u32];
    let ao_to_shell = [0_u32, 1_u32];
    let shell0 = [[0.2_f32, 0.04], [-0.1, -0.03]];
    let vdp0 = [
        [[0.02_f32, -0.01, 0.03], [0.01, 0.0, -0.02]],
        [[-0.03_f32, 0.02, 0.01], [0.0, -0.01, 0.02]],
    ];
    let vqp0 = [[[0.0_f32; 6]; 2]; 2];
    let reference_fock = context
        .gxtb_scf_fock_f32(
            &h0,
            &overlap,
            &dipole,
            &quadrupole,
            &ao_to_atom,
            &ao_to_shell,
            &shell0,
            &vdp0,
            &vqp0,
            2,
            n,
        )
        .unwrap();
    context
        .prepare_gxtb_scf_fock_resident_f32(
            &h0,
            &overlap,
            &dipole,
            &quadrupole,
            &ao_to_atom,
            &ao_to_shell,
            0,
            2,
            n,
            shell0.len(),
            vdp0.len(),
        )
        .unwrap();
    context.reset_telemetry();
    let resident_fock = context
        .gxtb_scf_fock_resident_f32(&shell0, &vdp0, &vqp0)
        .unwrap();
    for (actual, expected) in resident_fock.alpha.iter().zip(&reference_fock.alpha).chain(
        resident_fock
            .beta
            .as_ref()
            .unwrap()
            .iter()
            .zip(reference_fock.beta.as_ref().unwrap()),
    ) {
        assert_close("resident Fock first", *actual, *expected, 2.0e-6);
    }
    let shell1 = [[0.24_f32, 0.02], [-0.08, -0.01]];
    let resident_second = context
        .gxtb_scf_fock_resident_f32(&shell1, &vdp0, &vqp0)
        .unwrap();
    let fock_telemetry = context.telemetry_snapshot();
    assert_eq!(fock_telemetry.submissions, 4);
    assert_eq!(fock_telemetry.dispatches, 2);
    assert_eq!(fock_telemetry.hard_waits, 2);
    assert_eq!(fock_telemetry.readback_calls, 2);
    assert_eq!(
        fock_telemetry.staging_allocations + fock_telemetry.staging_reuses,
        2
    );
    assert!(fock_telemetry.staging_reuses >= 1);

    let reference_second = context
        .gxtb_scf_fock_f32(
            &h0,
            &overlap,
            &dipole,
            &quadrupole,
            &ao_to_atom,
            &ao_to_shell,
            &shell1,
            &vdp0,
            &vqp0,
            2,
            n,
        )
        .unwrap();
    for (actual, expected) in resident_second.alpha.iter().zip(&reference_second.alpha) {
        assert_close("resident Fock update", *actual, *expected, 2.0e-6);
    }

    let mut fused_reference_shell = shell0;
    for shell in 0..fused_reference_shell.len() {
        let atom = shell_to_atom[shell] as usize;
        fused_reference_shell[shell][0] += bundled.tb1_shell[shell][1]
            + bundled.tb1_atom[atom]
            + bundled.tb2[shell][1]
            + bundled.tb3.as_ref().unwrap()[shell][1]
            + bundled.tb4[shell][1]
            + bundled.aes.atom_scalar[atom];
        fused_reference_shell[shell][1] += bundled.spin.as_ref().unwrap()[shell][1];
    }
    let mut fused_reference_vdp = vdp0;
    let mut fused_reference_vqp = vqp0;
    for atom in 0..fused_reference_vdp.len() {
        for component in 0..3 {
            fused_reference_vdp[atom][0][component] += bundled.aes.atom_dipole[atom][component];
        }
        for component in 0..6 {
            fused_reference_vqp[atom][0][component] += bundled.aes.atom_quadrupole[atom][component];
        }
    }
    let split_fused_reference = context
        .gxtb_scf_fock_resident_f32(
            &fused_reference_shell,
            &fused_reference_vdp,
            &fused_reference_vqp,
        )
        .unwrap();
    context
        .prepare_gxtb_fused_potential_fock_resident()
        .unwrap();
    context.reset_telemetry();
    let fused = context
        .gxtb_fused_potential_fock_resident_f32(
            &qsh,
            &qat,
            Some(&magnetization),
            &aes_atoms,
            &shell0,
            &vdp0,
            &vqp0,
        )
        .unwrap();
    for (actual, expected) in fused.alpha.iter().zip(&split_fused_reference.alpha).chain(
        fused
            .beta
            .as_ref()
            .unwrap()
            .iter()
            .zip(split_fused_reference.beta.as_ref().unwrap()),
    ) {
        assert_close("fused potential-to-Fock", *actual, *expected, 3.0e-5);
    }
    let fused_telemetry = context.telemetry_snapshot();
    assert_eq!(fused_telemetry.submissions, 1);
    assert_eq!(fused_telemetry.dispatches, 3);
    assert_eq!(fused_telemetry.hard_waits, 1);
    assert_eq!(fused_telemetry.readback_calls, 1);
    assert_eq!(fused_telemetry.upload_calls, 5);
    assert_eq!(
        fused_telemetry.staging_allocations + fused_telemetry.staging_reuses,
        1
    );

    context.reset_telemetry();
    let warm_fused = context
        .gxtb_fused_potential_fock_resident_f32(
            &qsh,
            &qat,
            Some(&magnetization),
            &aes_atoms,
            &shell0,
            &vdp0,
            &vqp0,
        )
        .unwrap();
    for (actual, expected) in warm_fused.alpha.iter().zip(&fused.alpha).chain(
        warm_fused
            .beta
            .as_ref()
            .unwrap()
            .iter()
            .zip(fused.beta.as_ref().unwrap()),
    ) {
        assert_close("warm fused potential-to-Fock", *actual, *expected, 2.0e-6);
    }
    let warm_telemetry = context.telemetry_snapshot();
    assert_eq!(
        warm_telemetry.device_requests, fused_telemetry.device_requests,
        "warm compact execution requested another WebGPU device"
    );
    assert_eq!(warm_telemetry.pipeline_compilations, 0);
    assert_eq!(warm_telemetry.submissions, 1);
    assert_eq!(warm_telemetry.dispatches, 3);
    assert_eq!(warm_telemetry.hard_waits, 1);
    assert_eq!(warm_telemetry.readback_calls, 1);
    assert_eq!(warm_telemetry.staging_allocations, 0);
    assert_eq!(warm_telemetry.staging_reuses, 1);
    assert_eq!(warm_telemetry.upload_calls, 5);

    let qa = [1.0_f32, 0.1, 0.0, 0.9];
    let qb = [0.9_f32, -0.1, 0.2, 0.8];
    let oa = [1.0_f32, 0.2];
    let ob = [0.8_f32, 0.1];
    let batch = context
        .density_channels_from_subspaces_f32(&[(&qa, &oa), (&qb, &ob)], 2, 2)
        .unwrap();
    let alpha = context.density_from_subspace_f32(&qa, &oa, 2, 2).unwrap();
    let beta = context.density_from_subspace_f32(&qb, &ob, 2, 2).unwrap();
    for (actual, expected) in batch[0].iter().zip(alpha).chain(batch[1].iter().zip(beta)) {
        assert_close("resident density channel", *actual, expected, 2.0e-6);
    }

    assert!(context.gxtb_potential_resident_matches(0, qsh.len(), qat.len(), true, true));
    assert!(context.gxtb_scf_fock_resident_matches(0, n, 2, shell0.len(), vdp0.len(),));
    context.ensure_gxtb_geometry_signature(0xA11CE);
    assert!(context.gxtb_potential_resident_matches(0, qsh.len(), qat.len(), true, true));
    assert!(context.gxtb_scf_fock_resident_matches(0, n, 2, shell0.len(), vdp0.len(),));
    context.ensure_gxtb_geometry_signature(0xB0B);
    assert!(!context.gxtb_potential_resident_matches(0, qsh.len(), qat.len(), true, true));
    assert!(!context.gxtb_scf_fock_resident_matches(0, n, 2, shell0.len(), vdp0.len(),));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn resident_density_to_fock_graph_matches_host_packed_fused_path() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident density-to-Fock parity test: {error}");
            return;
        }
    };
    let n = 2usize;
    let shell_to_atom = [0_u32, 1_u32];
    let ao_to_shell = [0_u32, 1_u32];
    let ao_to_atom = [0_u32, 1_u32];
    let onsite = [0.3_f32, -0.2];
    let offsite = [0.04_f32, -0.03];
    let second = [1.2_f32, 0.25, 0.25, 0.9];
    let gamma = [0.8_f32, 1.1];
    let tau = [1.0_f32, 0.2, 0.2, 1.0];
    let fourth = [0.07_f32, -0.03];
    let positions = [[0.0_f32, 0.0, 0.0], [2.2, 0.3, -0.1]];
    let dipole_response = [0.8_f32, 1.1];
    let reference_distance = [0.0_f32, 2.0, 2.0, 0.0];
    let damping = GxtbAesDampingF32 {
        amplitudes: [0.4, 0.3, 0.2, 0.1],
        slopes: [1.0, 1.1, 1.2, 1.3],
    };
    let weights = GxtbAesWeightsF32 {
        charge_dipole: 1.0,
        dipole_dipole: 0.8,
        charge_quadrupole: 0.7,
        dipole_quadrupole: 0.6,
        quadrupole_quadrupole: 0.5,
    };
    let h0 = [0.2_f32, 0.03, 0.03, -0.1];
    let overlap = [1.0_f32, 0.15, 0.15, 1.0];
    let dipole = [
        0.1_f32, 0.02, -0.01, 0.2, 0.0, 0.03, 0.04, -0.1, -0.02, 0.01, 0.03, 0.05,
    ];
    let quadrupole = (0..24)
        .map(|index| 0.005 * (index as f32 - 7.0))
        .collect::<Vec<_>>();
    let density = [0.82_f32, 0.03, 0.03, 1.07];
    let reference_shell = [1.0_f32, 1.0];
    let reference_atom = [1.0_f32, 1.0];
    let mulliken_input = GxtbMullikenInputF32 {
        overlap: &overlap,
        dipole_integrals: &dipole,
        quadrupole_integrals: &quadrupole,
        ao_to_shell: &ao_to_shell,
        ao_to_atom: &ao_to_atom,
        reference_shell: &reference_shell,
        reference_atom: &reference_atom,
    };
    let cpu_shell = [[0.02_f32, 0.0], [-0.01, 0.0]];
    let cpu_dipole = [
        [[0.01_f32, -0.02, 0.03], [0.0; 3]],
        [[-0.02_f32, 0.01, 0.04], [0.0; 3]],
    ];
    let cpu_quadrupole = [
        [[0.002_f32, -0.001, 0.003, 0.001, -0.002, 0.004], [0.0; 6]],
        [[-0.003_f32, 0.002, 0.001, -0.001, 0.003, -0.002], [0.0; 6]],
    ];

    context.reset_gxtb_scf_resident();
    context.ensure_gxtb_geometry_signature(0xD1EC7);
    context
        .prepare_gxtb_potential_resident_f32(
            0,
            &shell_to_atom,
            &onsite,
            &offsite,
            GxtbFirstOrderSwitchF32::default(),
            &second,
            Some(&gamma),
            Some(&tau),
            &fourth,
            None,
            &positions,
            &dipole_response,
            &reference_distance,
            damping,
            weights,
        )
        .expect("prepare resident direct potential");
    context
        .prepare_gxtb_scf_fock_resident_f32(
            &h0,
            &overlap,
            &dipole,
            &quadrupole,
            &ao_to_atom,
            &ao_to_shell,
            0,
            1,
            n,
            shell_to_atom.len(),
            positions.len(),
        )
        .expect("prepare resident direct Fock");

    let direct = context
        .gxtb_resident_density_fock_f32(
            &density,
            mulliken_input,
            &cpu_shell,
            &cpu_dipole,
            &cpu_quadrupole,
        )
        .expect("resident direct density-to-Fock");
    let standalone_mulliken = context
        .gxtb_mulliken_state_f32(
            &density,
            None,
            &overlap,
            &dipole,
            &quadrupole,
            &ao_to_shell,
            &ao_to_atom,
            &reference_shell,
            &reference_atom,
            n,
        )
        .expect("standalone Mulliken reference");
    assert_eq!(direct.mulliken, standalone_mulliken);

    let qsh = direct
        .mulliken
        .shell
        .iter()
        .map(|state| state[0])
        .collect::<Vec<_>>();
    let qat = direct
        .mulliken
        .atom
        .iter()
        .map(|state| state[0])
        .collect::<Vec<_>>();
    let aes_atoms = (0..positions.len())
        .map(|atom| GxtbAesAtomF32 {
            charge: direct.mulliken.atom[atom][0],
            dipole: direct.mulliken.dipole[atom][0],
            quadrupole: direct.mulliken.quadrupole[atom][0],
            dipole_response: dipole_response[atom],
        })
        .collect::<Vec<_>>();
    context
        .prepare_gxtb_fused_potential_fock_resident()
        .expect("prepare host-packed fused reference");
    let reference = context
        .gxtb_fused_potential_fock_resident_f32(
            &qsh,
            &qat,
            None,
            &aes_atoms,
            &cpu_shell,
            &cpu_dipole,
            &cpu_quadrupole,
        )
        .expect("host-packed fused reference");
    for (actual, expected) in direct.fock.alpha.iter().zip(&reference.alpha) {
        assert_close(
            "resident direct density-to-Fock",
            *actual,
            *expected,
            3.0e-5,
        );
    }
    assert!(direct.fock.beta.is_none());

    context.emit_telemetry("resident_density_to_fock_warmup");
    context.reset_telemetry();
    let warm = context
        .gxtb_resident_density_fock_f32(
            &density,
            mulliken_input,
            &cpu_shell,
            &cpu_dipole,
            &cpu_quadrupole,
        )
        .expect("warm resident direct density-to-Fock");
    for (actual, expected) in warm.fock.alpha.iter().zip(&direct.fock.alpha) {
        assert_close(
            "warm resident direct density-to-Fock",
            *actual,
            *expected,
            2.0e-6,
        );
    }
    assert_eq!(warm.mulliken, direct.mulliken);
    let telemetry = context.telemetry_snapshot();
    assert_eq!(telemetry.device_requests, 0);
    assert_eq!(telemetry.pipeline_compilations, 0);
    assert_eq!(telemetry.submissions, 1);
    assert_eq!(telemetry.dispatches, 4);
    assert_eq!(telemetry.hard_waits, 1);
    assert_eq!(telemetry.readback_calls, 1);
    assert_eq!(telemetry.upload_calls, 3);
    assert_eq!(telemetry.staging_allocations, 0);
    assert_eq!(telemetry.staging_reuses, 1);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_kfock_canonical_products_match_cpu_reference() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!(
                "skipping WebGPU KFOCK product test because no adapter is available: {error}"
            );
            return;
        }
    };
    let n = 4usize;
    let density = vec![
        0.8_f32, 0.1, -0.03, 0.02, 0.1, 0.7, 0.05, -0.01, -0.03, 0.05, 0.6, 0.04, 0.02, -0.01,
        0.04, 0.5,
    ];
    let overlap = vec![
        1.0_f32, 0.08, 0.02, -0.01, 0.08, 1.0, -0.04, 0.03, 0.02, -0.04, 1.0, 0.06, -0.01, 0.03,
        0.06, 1.0,
    ];
    let matmul = |left: &[f32], right: &[f32]| {
        let mut output = vec![0.0_f32; n * n];
        for row in 0..n {
            for col in 0..n {
                let mut sum = 0.0_f32;
                for k in 0..n {
                    sum += left[row * n + k] * right[k * n + col];
                }
                output[row * n + col] = sum;
            }
        }
        output
    };
    let expected_ps = matmul(&density, &overlap);
    let expected_sp = matmul(&overlap, &density);
    let mut expected_half_sps = matmul(&expected_sp, &overlap);
    expected_half_sps.iter_mut().for_each(|value| *value *= 0.5);

    context.reset_telemetry();
    let actual = context
        .gxtb_kfock_products_f32(&density, &overlap, n)
        .expect("execute WebGPU KFOCK canonical products");
    for (label, actual, expected) in [
        ("P*S", &actual.density_overlap, &expected_ps),
        ("S*P", &actual.overlap_density, &expected_sp),
        (
            "0.5*S*P*S",
            &actual.half_overlap_density_overlap,
            &expected_half_sps,
        ),
    ] {
        for (index, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (value - reference).abs() <= 2.0e-5,
                "WebGPU KFOCK {label} value {index}: {value:.8e} versus {reference:.8e}"
            );
        }
    }
    let telemetry = context.telemetry_snapshot();
    assert_eq!(telemetry.submissions, 1);
    assert_eq!(telemetry.dispatches, 3);
    assert_eq!(telemetry.hard_waits, 1);
    assert_eq!(telemetry.readback_calls, 1);
    assert_eq!(
        telemetry.readback_bytes,
        (3 * n * n * size_of::<f32>()) as u64
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_tiled_square_matmul_matches_naive_and_f64_reference() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping tiled WebGPU matmul test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    for n in [1usize, 15, 16, 17, 31, 64] {
        let square = n * n;
        let left = (0..square)
            .map(|index| {
                let row = index / n;
                let col = index % n;
                (((17 * row + 13 * col + 3) % 29) as f32 - 14.0) * 0.003
            })
            .collect::<Vec<_>>();
        let right = (0..square)
            .map(|index| {
                let row = index / n;
                let col = index % n;
                (((11 * row + 19 * col + 7) % 31) as f32 - 15.0) * 0.002
            })
            .collect::<Vec<_>>();
        let naive = context
            .square_matmul_naive_f32(&left, &right, n)
            .expect("naive WebGPU square matmul");
        context.reset_telemetry();
        let tiled = context
            .square_matmul_tiled_f32(&left, &right, n)
            .expect("tiled WebGPU square matmul");
        for row in 0..n {
            for col in 0..n {
                let expected = (0..n)
                    .map(|k| f64::from(left[row * n + k]) * f64::from(right[k * n + col]))
                    .sum::<f64>();
                let index = row * n + col;
                let tolerance = 2.0e-6_f64.max(3.0e-5 * expected.abs());
                assert!(
                    (f64::from(tiled[index]) - expected).abs() <= tolerance,
                    "tiled matmul n={n} ({row},{col})={} expected={expected:.10e} tolerance={tolerance:.3e}",
                    tiled[index]
                );
                assert!(
                    (tiled[index] - naive[index]).abs() <= 2.0e-6,
                    "tiled/naive matmul n={n} index={index}: {} versus {}",
                    tiled[index],
                    naive[index]
                );
            }
        }
        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.dispatches, 1);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        let raw_bytes = square * size_of::<f32>();
        let alignment = wgpu::MAP_ALIGNMENT.max(wgpu::COPY_BUFFER_ALIGNMENT) as usize;
        let mapped_bytes = raw_bytes.div_ceil(alignment) * alignment;
        assert_eq!(telemetry.readback_bytes, mapped_bytes as u64);
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_complete_direct_kfock_graph_matches_cpu_reference() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping complete direct KFOCK graph test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let n = 5usize;
    let nspin = 1usize;
    let spin_scale = 0.5_f32;
    let shell_meta = [
        GxtbKfockShellMetaF32 {
            owner_local: [0, 0],
            ao_range: [0, 2],
            angular_pad: [0, 0],
            reserved: [0, 0],
        },
        GxtbKfockShellMetaF32 {
            owner_local: [0, 1],
            ao_range: [2, 1],
            angular_pad: [1, 0],
            reserved: [0, 0],
        },
        GxtbKfockShellMetaF32 {
            owner_local: [1, 0],
            ao_range: [3, 2],
            angular_pad: [0, 0],
            reserved: [0, 0],
        },
    ];
    let shell_count = shell_meta.len();
    let max_local = 2usize;
    let atom_count = 2usize;
    let mut density = vec![0.0_f32; n * n];
    let mut overlap = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..=row {
            let p = if row == col {
                0.62 - 0.04 * row as f32
            } else {
                0.015 * (((7 * row + 11 * col + 3) % 9) as f32 - 4.0)
            };
            let s = if row == col {
                1.0
            } else {
                0.012 * (((13 * row + 5 * col + 1) % 7) as f32 - 3.0)
            };
            density[row * n + col] = p;
            density[col * n + row] = p;
            overlap[row * n + col] = s;
            overlap[col * n + row] = s;
        }
    }
    let invariant_scale = (0..n * n)
        .map(|index| {
            let row = index / n;
            let col = index % n;
            0.18 + 0.013 * ((row + 2 * col) % 5) as f32
        })
        .collect::<Vec<_>>();
    let cluster1_scales = (0..n * n)
        .map(|index| {
            let row = index / n;
            let col = index % n;
            [
                -0.21 + 0.009 * ((3 * row + col) % 7) as f32,
                0.04 + 0.006 * ((row + 5 * col) % 4) as f32,
            ]
        })
        .collect::<Vec<_>>();
    let ao_atom = [0usize, 0, 0, 1, 1];
    let onsite_lambda = (0..n * n)
        .map(|index| {
            let row = index / n;
            let col = index % n;
            if ao_atom[row] == ao_atom[col] {
                0.07 + 0.005 * ((row + col) % 5) as f32
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let mut charge_derivative = vec![0.0_f32; max_local * max_local * shell_count];
    for target in 0..max_local {
        for source in 0..max_local {
            for differentiated in 0..shell_count {
                charge_derivative[(target * max_local + source) * shell_count + differentiated] =
                    0.003 * (1 + target + 2 * source + differentiated) as f32;
            }
        }
    }
    let mut rotational_derivative = vec![0.0_f32; max_local * shell_count];
    for target in 0..max_local {
        for differentiated in 0..shell_count {
            rotational_derivative[target * shell_count + differentiated] =
                -0.002 * (1 + 2 * target + differentiated) as f32;
        }
    }

    let matmul = |left: &[f32], right: &[f32]| {
        let mut result = vec![0.0_f32; n * n];
        for row in 0..n {
            for col in 0..n {
                result[row * n + col] =
                    (0..n).map(|k| left[row * n + k] * right[k * n + col]).sum();
            }
        }
        result
    };
    let ps = matmul(&density, &overlap);
    let mut ps_t = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..n {
            ps_t[row * n + col] = ps[col * n + row];
        }
    }
    let sps = matmul(&ps_t, &overlap);
    let mut product_source = vec![0.0_f32; n * n];
    let mut cluster1 = vec![0.0_f32; n * n];
    let mut cluster2 = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..n {
            let index = row * n + col;
            product_source[index] = invariant_scale[index] * density[index];
            cluster1[index] = cluster1_scales[index][0] * ps[col * n + row]
                + cluster1_scales[index][1] * ps[index];
            cluster2[index] = 0.5 * invariant_scale[index] * sps[index];
        }
    }
    let mut source_vectors = vec![[0.0_f32; 3]; n];
    for col in 0..n {
        source_vectors[col][0] = density[col * n + col];
        source_vectors[col][1] = ps[col * n + col];
        source_vectors[col][2] = (0..n)
            .map(|row| ps[row * n + col] * overlap[row * n + col])
            .sum();
    }
    let mut onsite_vectors = vec![[0.0_f32; 3]; n];
    for target in 0..n {
        for source in 0..n {
            let scale = onsite_lambda[target * n + source];
            for component in 0..3 {
                onsite_vectors[target][component] += scale * source_vectors[source][component];
            }
        }
    }
    let overlap_product_source = matmul(&overlap, &product_source);
    let mut source_accumulator = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..n {
            let index = row * n + col;
            source_accumulator[index] = cluster1[index]
                + 0.5 * overlap_product_source[index]
                + 0.25 * onsite_vectors[col][0] * overlap[index];
        }
    }
    let source_overlap = matmul(&source_accumulator, &overlap);
    let raw_value = |row: usize, col: usize| {
        let index = row * n + col;
        let mut value =
            cluster2[index] + source_overlap[index] + 0.5 * onsite_vectors[row][1] * overlap[index];
        if row == col {
            value += 0.25 * onsite_vectors[row][2];
        }
        value
    };
    let mut expected_fock = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..n {
            let index = row * n + col;
            expected_fock[index] = if row == col {
                -0.5 * spin_scale * raw_value(row, col)
            } else {
                -0.25 * spin_scale * (raw_value(row, col) + raw_value(col, row))
            };
        }
    }
    let mut expected_response = vec![0.0_f32; shell_count];
    for differentiated in 0..shell_count {
        let atom = shell_meta[differentiated].owner_local[0];
        for target_shell in 0..shell_count {
            let target = shell_meta[target_shell];
            if target.owner_local[0] != atom {
                continue;
            }
            let target_start = target.ao_range[0] as usize;
            let target_end = target_start + target.ao_range[1] as usize;
            for source_shell in 0..shell_count {
                let source = shell_meta[source_shell];
                if source.owner_local[0] != atom {
                    continue;
                }
                let source_start = source.ao_range[0] as usize;
                let source_end = source_start + source.ao_range[1] as usize;
                let mut sp_block_square = 0.0_f32;
                let mut density_half_sps = 0.0_f32;
                for mu in target_start..target_end {
                    for nu in source_start..source_end {
                        let sp_value = ps[nu * n + mu];
                        sp_block_square += sp_value * sp_value;
                        density_half_sps += density[mu * n + nu] * 0.5 * sps[mu * n + nu];
                    }
                }
                let trace = |matrix: &[f32], start: usize, end: usize| {
                    (start..end).map(|ao| matrix[ao * n + ao]).sum::<f32>()
                };
                let coefficient = -spin_scale * 0.125 * sp_block_square
                    - spin_scale
                        * 0.0625
                        * (trace(&density, target_start, target_end)
                            * trace(&sps, source_start, source_end)
                            + trace(&sps, target_start, target_end)
                                * trace(&density, source_start, source_end))
                    - spin_scale
                        * 0.125
                        * trace(&ps, target_start, target_end)
                        * trace(&ps, source_start, source_end)
                    - spin_scale * 0.25 * density_half_sps;
                let derivative_index = ((target.owner_local[1] as usize * max_local
                    + source.owner_local[1] as usize)
                    * shell_count)
                    + differentiated;
                expected_response[differentiated] +=
                    coefficient * charge_derivative[derivative_index];
            }
            let mut sp_same_shell_square = 0.0_f32;
            let mut density_half_sps_same_shell = 0.0_f32;
            for mu in target_start..target_end {
                for nu in target_start..target_end {
                    sp_same_shell_square += ps[nu * n + mu] * ps[mu * n + nu];
                    density_half_sps_same_shell += density[mu * n + nu] * 0.5 * sps[mu * n + nu];
                }
            }
            let rotational_coefficient =
                spin_scale * 0.5 * sp_same_shell_square + spin_scale * density_half_sps_same_shell;
            expected_response[differentiated] += rotational_coefficient
                * rotational_derivative
                    [target.owner_local[1] as usize * shell_count + differentiated];
        }
    }
    let expected_energy = 0.5
        * expected_fock
            .iter()
            .zip(&density)
            .map(|(fock, density)| fock * density)
            .sum::<f32>();

    context.reset_telemetry();
    let actual = context
        .gxtb_kfock_direct_f32(GxtbKfockDirectInputF32 {
            density: &density,
            overlap: &overlap,
            invariant_scale: &invariant_scale,
            cluster1_scales: &cluster1_scales,
            onsite_lambda: &onsite_lambda,
            shell_meta: &shell_meta,
            charge_derivative: &charge_derivative,
            rotational_derivative: &rotational_derivative,
            atom_count,
            max_local_shells: max_local,
            nspin,
            n,
        })
        .expect("complete direct WebGPU KFOCK graph");
    for (index, (&value, &expected)) in actual.fock.iter().zip(&expected_fock).enumerate() {
        assert!(
            (value - expected).abs() <= 3.0e-5,
            "complete direct KFOCK Fock {index}: {value:.9e} versus {expected:.9e}"
        );
    }
    for (shell, (&value, &expected)) in actual
        .scalar_response
        .iter()
        .zip(&expected_response)
        .enumerate()
    {
        assert!(
            (value - expected).abs() <= 3.0e-6,
            "complete direct KFOCK response {shell}: {value:.9e} versus {expected:.9e}"
        );
    }
    assert!((actual.energy - expected_energy).abs() <= 3.0e-6);
    let telemetry = context.telemetry_snapshot();
    assert_eq!(telemetry.submissions, 1);
    assert_eq!(telemetry.dispatches, 11);
    assert_eq!(telemetry.hard_waits, 1);
    assert_eq!(telemetry.readback_calls, 1);
}

#[test]
#[ignore = "manual resident WebGPU GEMM throughput gate"]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_tiled_square_matmul_resident_benchmark() {
    let context = WebGpuContext::request_blocking().expect("request WebGPU benchmark context");
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    let sizes = std::env::var("TB_GXTB_GEMM_SIZES")
        .unwrap_or_else(|_| "66,96,132,198,256".to_string())
        .split(',')
        .map(|value| value.parse::<usize>().expect("parse GEMM size"))
        .collect::<Vec<_>>();
    let samples = std::env::var("TB_GXTB_GEMM_SAMPLES")
        .ok()
        .map(|value| value.parse::<usize>().expect("parse GEMM samples"))
        .unwrap_or(9);
    let variants = [
        ("tiled_8x8", "square_matmul_tiled_main", 16_u32),
        ("tiled_16x8", "square_matmul_tiled_16x8_main", 16_u32),
        ("tiled_16x16", "square_matmul_tiled_16x16_main", 16_u32),
    ];
    for n in sizes {
        let square = n * n;
        let left = (0..square)
            .map(|index| ((index.wrapping_mul(17).wrapping_add(3) % 251) as f32 - 125.0) * 1.0e-3)
            .collect::<Vec<_>>();
        let right = (0..square)
            .map(|index| ((index.wrapping_mul(29).wrapping_add(11) % 257) as f32 - 128.0) * 8.0e-4)
            .collect::<Vec<_>>();
        let repeats = match n {
            0..=96 => 256,
            97..=300 => 64,
            _ => 32,
        };
        let mut timings = variants
            .iter()
            .map(|(label, _, _)| (*label, Vec::with_capacity(samples)))
            .collect::<Vec<_>>();
        for sample in 0..samples {
            for offset in 0..variants.len() {
                let variant_index = (sample + offset) % variants.len();
                let (label, entry_point, tile) = variants[variant_index];
                let elapsed = context
                    .benchmark_square_matmul_resident_f32(
                        &left,
                        &right,
                        n,
                        entry_point,
                        tile,
                        repeats,
                    )
                    .expect("resident square-matmul benchmark");
                let per_dispatch_ms = elapsed.as_secs_f64() * 1.0e3 / repeats as f64;
                timings
                    .iter_mut()
                    .find(|(candidate, _)| *candidate == label)
                    .expect("known matrix-kernel benchmark variant")
                    .1
                    .push(per_dispatch_ms);
            }
        }
        for (_, values) in &mut timings {
            values.sort_by(f64::total_cmp);
        }
        eprintln!(
            "OBSERVATION {{\"experiment_id\":\"R8-square-gemm\",\"n\":{n},\"repeats\":{repeats},\"samples\":{samples},\"tiled_8x8_ms\":{:.9},\"tiled_16x8_ms\":{:.9},\"tiled_16x16_ms\":{:.9}}}",
            timings[0].1[timings[0].1.len() / 2],
            timings[1].1[timings[1].1.len() / 2],
            timings[2].1[timings[2].1.len() / 2],
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_square_matmul_workgroup_variants_match_baseline() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping square-matmul workgroup parity test: {error}");
            return;
        }
    };
    for n in [31_usize, 66, 96, 132, 198, 256] {
        let square = n * n;
        let left = (0..square)
            .map(|index| ((index.wrapping_mul(17).wrapping_add(3) % 251) as f32 - 125.0) * 1.0e-3)
            .collect::<Vec<_>>();
        let right = (0..square)
            .map(|index| ((index.wrapping_mul(29).wrapping_add(11) % 257) as f32 - 128.0) * 8.0e-4)
            .collect::<Vec<_>>();
        let baseline = context
            .square_matmul_variant_f32(&left, &right, n, "square_matmul_tiled_main")
            .expect("baseline tiled square matrix product");
        for entry_point in [
            "square_matmul_tiled_16x8_main",
            "square_matmul_tiled_16x16_main",
        ] {
            let candidate = context
                .square_matmul_variant_f32(&left, &right, n, entry_point)
                .expect("specialized tiled square matrix product");
            assert_eq!(candidate.len(), baseline.len());
            for (index, (&actual, &expected)) in candidate.iter().zip(&baseline).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "n={n} entry={entry_point} output={index}: {actual:.9e} versus {expected:.9e}"
                );
            }
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn resident_complete_macrocycle_shares_state_and_uses_one_submission() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping complete resident macrocycle test: {error}");
            return;
        }
    };
    let n = 2usize;
    let shell_to_atom = [0_u32, 1_u32];
    let ao_to_shell = [0_u32, 1_u32];
    let ao_to_atom = [0_u32, 1_u32];
    let onsite = [0.3_f32, -0.2];
    let offsite = [0.04_f32, -0.03];
    let second = [1.2_f32, 0.25, 0.25, 0.9];
    let gamma = [0.8_f32, 1.1];
    let tau = [1.0_f32, 0.2, 0.2, 1.0];
    let fourth = [0.07_f32, -0.03];
    let positions = [[0.0_f32, 0.0, 0.0], [2.2, 0.3, -0.1]];
    let dipole_response = [0.8_f32, 1.1];
    let reference_distance = [0.0_f32, 2.0, 2.0, 0.0];
    let damping = GxtbAesDampingF32 {
        amplitudes: [0.4, 0.3, 0.2, 0.1],
        slopes: [1.0, 1.1, 1.2, 1.3],
    };
    let weights = GxtbAesWeightsF32 {
        charge_dipole: 1.0,
        dipole_dipole: 0.8,
        charge_quadrupole: 0.7,
        dipole_quadrupole: 0.6,
        quadrupole_quadrupole: 0.5,
    };
    let h0 = [0.2_f32, 0.03, 0.03, -0.1];
    let overlap = [1.0_f32, 0.0, 0.0, 1.0];
    let dipole = [0.0_f32; 12];
    let quadrupole = [0.0_f32; 24];
    let initial_density = [1.0_f32, 0.0, 0.0, 1.0];
    let reference_shell = [1.0_f32, 1.0];
    let reference_atom = [1.0_f32, 1.0];
    let mulliken = GxtbMullikenInputF32 {
        overlap: &overlap,
        dipole_integrals: &dipole,
        quadrupole_integrals: &quadrupole,
        ao_to_shell: &ao_to_shell,
        ao_to_atom: &ao_to_atom,
        reference_shell: &reference_shell,
        reference_atom: &reference_atom,
    };
    let shell_meta = [
        GxtbKfockShellMetaF32 {
            owner_local: [0, 0],
            ao_range: [0, 1],
            angular_pad: [0, 0],
            reserved: [0, 0],
        },
        GxtbKfockShellMetaF32 {
            owner_local: [1, 0],
            ao_range: [1, 1],
            angular_pad: [0, 0],
            reserved: [0, 0],
        },
    ];
    let pair_static = [
        [1.0_f32, 0.8, 0.4, 0.0],
        [0.5, 0.3, 0.1, 0.0],
        [0.5, 0.3, 0.1, 0.0],
        [0.9, 0.7, -0.2, 0.0],
    ];
    let ao_coefficients = [[0.05_f32, 0.0], [-0.04, 0.0]];
    let charge_derivative = [0.0_f32; 2];
    let rotational_derivative = [0.0_f32; 2];
    let initial_subspace = [1.0_f32, 0.0, 0.0, 1.0];
    let occupations = [2.0_f32, 0.0];
    let blocks = [BlockRangeF32 { start: 0, len: 2 }];
    let cpu_shell = [[0.0_f32; 2]; 2];
    let cpu_dipole = [[[0.0_f32; 3]; 2]; 2];
    let cpu_quadrupole = [[[0.0_f32; 6]; 2]; 2];

    context.reset_gxtb_scf_resident();
    context.ensure_gxtb_geometry_signature(0xC1C1E);
    context
        .prepare_gxtb_potential_resident_f32(
            0,
            &shell_to_atom,
            &onsite,
            &offsite,
            GxtbFirstOrderSwitchF32::default(),
            &second,
            Some(&gamma),
            Some(&tau),
            &fourth,
            None,
            &positions,
            &dipole_response,
            &reference_distance,
            damping,
            weights,
        )
        .expect("prepare complete resident potential");
    context
        .prepare_gxtb_scf_fock_resident_f32(
            &h0,
            &overlap,
            &dipole,
            &quadrupole,
            &ao_to_atom,
            &ao_to_shell,
            0,
            1,
            n,
            shell_to_atom.len(),
            positions.len(),
        )
        .expect("prepare complete resident Fock");
    context
        .prepare_gxtb_resident_macrocycle_f32(ResidentMacrocyclePrepareInputF32 {
            initial_density: &initial_density,
            initial_subspace: &initial_subspace,
            occupations: &occupations,
            metric: &overlap,
            blocks: &blocks,
            mulliken,
            shell_meta: &shell_meta,
            atom_count: positions.len(),
            max_local_shells: 1,
            n,
            subspace_cols: n,
            kfock_coefficients: GxtbKfockResidentCoefficientInputF32 {
                pair_static: &pair_static,
                ao_shell: &ao_to_shell,
                ao_coefficients: &ao_coefficients,
                charge_derivative: &charge_derivative,
                rotational_derivative: &rotational_derivative,
            },
            level_shift: 0.45,
            pivot_floor: 1.0e-5,
            applied_step: 1.0,
            diagonal_floor: 1.0e-7,
        })
        .expect("prepare complete resident macrocycle");
    assert!(context.gxtb_resident_macrocycle_is_prepared());
    let residual = ResidentMacrocycleCpuResidualF32 {
        shell_potential: &cpu_shell,
        atom_dipole_potential: &cpu_dipole,
        atom_quadrupole_potential: &cpu_quadrupole,
    };

    context.emit_telemetry("resident_complete_macrocycle_warmup");
    context.reset_telemetry();
    let first = context
        .gxtb_resident_macrocycle_step_f32(residual)
        .expect("first complete resident macrocycle");
    assert_eq!(first.diis_cycle, 1);
    assert_eq!(first.diis_history_len, 0);
    assert!(first.diis_solve_succeeded);
    assert_eq!(first.density.len(), n * n);
    assert_eq!(first.mixed_fock.len(), n * n);
    assert_eq!(first.subspace.len(), n * n);
    assert_eq!(first.mulliken.shell.len(), 2);
    assert_eq!(first.mulliken.atom.len(), 2);
    assert_eq!(first.kfock_scalar_response.len(), 2);
    assert!(first
        .density
        .iter()
        .chain(&first.mixed_fock)
        .chain(&first.subspace)
        .chain(&first.residual)
        .chain(&first.projected_fock)
        .chain(&first.projected_eigenvalues)
        .chain(&first.kfock_scalar_response)
        .all(|value| value.is_finite()));
    assert!(first.kfock_energy.is_finite());
    assert_close(
        "complete resident density symmetry",
        first.density[1],
        first.density[2],
        2.0e-6,
    );
    let first_telemetry = context.telemetry_snapshot();
    assert_eq!(first_telemetry.submissions, 1);
    assert_eq!(first_telemetry.dispatches, 34);
    assert_eq!(first_telemetry.hard_waits, 1);
    assert_eq!(first_telemetry.readback_calls, 1);
    assert_eq!(first_telemetry.upload_calls, 2);

    context.reset_telemetry();
    let second = context
        .gxtb_resident_macrocycle_step_f32(residual)
        .expect("warm complete resident macrocycle");
    assert_eq!(second.diis_cycle, 2);
    assert!(second.density.iter().all(|value| value.is_finite()));
    let warm_telemetry = context.telemetry_snapshot();
    assert_eq!(warm_telemetry.submissions, 1);
    assert_eq!(warm_telemetry.dispatches, 33);
    assert_eq!(warm_telemetry.hard_waits, 1);
    assert_eq!(warm_telemetry.readback_calls, 1);
    assert_eq!(warm_telemetry.upload_calls, 2);
}
