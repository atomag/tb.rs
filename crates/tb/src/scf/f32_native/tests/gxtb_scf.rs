use super::super::*;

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
}
