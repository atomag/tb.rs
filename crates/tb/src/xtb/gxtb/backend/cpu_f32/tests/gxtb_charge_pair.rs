use super::super::*;
use crate::repulsion::gxtb::{
    coordination_dependent_alpha, reduced_pair_alpha, repulsion_pair_kernel_derivatives,
    GxtbRepulsionChargeLaw, GxtbRepulsionDamping, GxtbRepulsionInverseKernel, GxtbRepulsionPair,
};

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
}

fn central_difference(mut evaluate: impl FnMut(f32) -> f32, step: f32) -> f32 {
    (evaluate(step) - evaluate(-step)) / (2.0 * step)
}

fn charge_fixture() -> (
    [f32; 4],
    [f32; 2],
    [u32; 4],
    [f32; 4],
    [f32; 4],
    GxtbFirstOrderSwitchF32,
) {
    (
        [0.18, -0.03, -0.12, 0.04],
        [0.15, -0.08],
        [0, 0, 1, 1],
        [-0.5, 0.2, 0.4, -0.3],
        [0.02, -0.01, 0.015, 0.005],
        GxtbFirstOrderSwitchF32::default(),
    )
}

fn repulsion_fixture() -> (
    [[f32; 3]; 2],
    [[u32; 2]; 1],
    [GxtbRepulsionAtomF32; 2],
    [GxtbRepulsionPairParametersF32; 1],
) {
    (
        [[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]],
        [[0, 1]],
        [
            GxtbRepulsionAtomF32 {
                zeff0: 1.2,
                charge_scale: 0.10,
                charge_quadratic: 0.03,
                charge: 0.20,
                alpha0: 0.80,
                coordination_scale: 0.05,
                coordination_number: 1.20,
            },
            GxtbRepulsionAtomF32 {
                zeff0: 1.5,
                charge_scale: 0.08,
                charge_quadratic: 0.02,
                charge: -0.10,
                alpha0: 0.90,
                coordination_scale: 0.04,
                coordination_number: 0.80,
            },
        ],
        [GxtbRepulsionPairParametersF32 {
            first_order: 0.50,
            inverse_scale: 1.10,
            second_order: 0.20,
            third_order: -0.05,
            fourth_order: 0.01,
            distance_offset: 0.30,
            primary_exponent: 1.50,
            secondary_exponent: 2.00,
            secondary_alpha_scale: 0.70,
            secondary_weight: 0.20,
        }],
    )
}

fn aes_fixture() -> (
    [[f32; 3]; 2],
    [[u32; 2]; 1],
    [GxtbAesAtomF32; 2],
    [f32; 1],
    GxtbAesDampingF32,
    GxtbAesWeightsF32,
) {
    (
        [[0.0, 0.0, 0.0], [1.4, -0.6, 0.8]],
        [[0, 1]],
        [
            GxtbAesAtomF32 {
                charge: 0.25,
                dipole: [0.20, -0.10, 0.15],
                quadrupole: [0.08, 0.02, -0.03, 0.01, -0.04, -0.05],
                dipole_response: 0.90,
            },
            GxtbAesAtomF32 {
                charge: -0.18,
                dipole: [-0.12, 0.16, 0.07],
                quadrupole: [-0.06, 0.03, 0.04, -0.02, 0.015, 0.02],
                dipole_response: 1.10,
            },
        ],
        [1.80],
        GxtbAesDampingF32 {
            amplitudes: [1.0, 0.8, 0.6, 0.4],
            slopes: [1.2, 1.1, 0.9, 0.7],
        },
        GxtbAesWeightsF32 {
            charge_dipole: 1.0,
            dipole_dipole: 0.8,
            charge_quadrupole: -0.5,
            dipole_quadrupole: 0.3,
            quadrupole_quadrupole: 1.2,
        },
    )
}

#[test]
fn portable_erf_is_accurate_and_uses_its_exact_variational_derivative() {
    for value in [-4.0_f32, -2.0, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0, 4.0] {
        close(
            &format!("portable erf {value}"),
            portable_erf_f32(value),
            libm::erf(value as f64) as f32,
            5.0e-7,
        );
        let finite_difference = central_difference(|delta| portable_erf_f32(value + delta), 2.0e-3);
        close(
            &format!("portable erf derivative {value}"),
            portable_erf_derivative_f32(value),
            finite_difference,
            2.5e-4,
        );
    }
}

#[test]
fn gxtb_tb1_to_tb4_potentials_are_native_f32_energy_derivatives() {
    let (shell_charge, atomic_charge, shell_to_atom, onsite, offsite, switch) = charge_fixture();
    let first = gxtb_first_order_energy_potential_f32(
        &shell_charge,
        &atomic_charge,
        &shell_to_atom,
        &onsite,
        &offsite,
        switch,
    )
    .unwrap();
    for shell in 0..shell_charge.len() {
        let atom = shell_to_atom[shell] as usize;
        let derivative = central_difference(
            |delta| {
                let mut q = shell_charge;
                let mut qa = atomic_charge;
                q[shell] += delta;
                qa[atom] += delta;
                gxtb_first_order_energy_potential_f32(
                    &q,
                    &qa,
                    &shell_to_atom,
                    &onsite,
                    &offsite,
                    switch,
                )
                .unwrap()
                .energy
            },
            2.0e-3,
        );
        close(
            &format!("TB1 variational shell {shell}"),
            first.total_shell_potential[shell],
            derivative,
            2.5e-4,
        );
    }

    let second_kernel = [
        1.20, 0.20, -0.10, 0.05, //
        0.20, 0.90, 0.15, -0.08, //
        -0.10, 0.15, 1.10, 0.12, //
        0.05, -0.08, 0.12, 0.70,
    ];
    let second = gxtb_second_order_energy_potential_f32(&shell_charge, &second_kernel).unwrap();
    for shell in 0..shell_charge.len() {
        let derivative = central_difference(
            |delta| {
                let mut q = shell_charge;
                q[shell] += delta;
                gxtb_second_order_energy_potential_f32(&q, &second_kernel)
                    .unwrap()
                    .energy
            },
            2.0e-3,
        );
        close(
            &format!("TB2 variational shell {shell}"),
            second.potential[shell],
            derivative,
            1.5e-4,
        );
    }

    let gamma = [0.40, -0.20, 0.30, 0.10];
    let tau = [
        0.8, 0.1, -0.2, 0.05, //
        0.3, 0.7, 0.1, -0.1, //
        -0.1, 0.2, 0.6, 0.15, //
        0.04, -0.08, 0.12, 0.5,
    ];
    let third = gxtb_third_order_energy_potential_f32(&shell_charge, &gamma, &tau).unwrap();
    for shell in 0..shell_charge.len() {
        let derivative = central_difference(
            |delta| {
                let mut q = shell_charge;
                q[shell] += delta;
                gxtb_third_order_energy_potential_f32(&q, &gamma, &tau)
                    .unwrap()
                    .energy
            },
            2.0e-3,
        );
        close(
            &format!("TB3 variational shell {shell}"),
            third.potential[shell],
            derivative,
            1.5e-4,
        );
    }

    let fourth_derivative = [1.0, 0.8, 0.5, 1.2];
    let fourth =
        gxtb_fourth_order_shell_energy_potential_f32(&shell_charge, &fourth_derivative).unwrap();
    for shell in 0..shell_charge.len() {
        let derivative = central_difference(
            |delta| {
                let mut q = shell_charge;
                q[shell] += delta;
                gxtb_fourth_order_shell_energy_potential_f32(&q, &fourth_derivative)
                    .unwrap()
                    .energy
            },
            2.0e-3,
        );
        close(
            &format!("TB4 variational shell {shell}"),
            fourth.potential[shell],
            derivative,
            2.0e-5,
        );
    }
}

#[test]
fn native_f32_repulsion_matches_the_maintained_f64_pair_helpers() {
    let (positions, pairs, atoms, pair_parameters) = repulsion_fixture();
    let actual = gxtb_repulsion_f32(&positions, &pairs, &atoms, &pair_parameters, 1.0e-6).unwrap();
    let atom_a = atoms[0];
    let atom_b = atoms[1];
    let parameters = pair_parameters[0];
    let alpha_a = coordination_dependent_alpha(
        atom_a.alpha0 as f64,
        atom_a.coordination_scale as f64,
        atom_a.coordination_number as f64,
    );
    let alpha_b = coordination_dependent_alpha(
        atom_b.alpha0 as f64,
        atom_b.coordination_scale as f64,
        atom_b.coordination_number as f64,
    );
    let alpha = reduced_pair_alpha(alpha_a, alpha_b);
    let pair = GxtbRepulsionPair {
        alpha,
        r_offset: parameters.distance_offset as f64,
        inverse: GxtbRepulsionInverseKernel {
            first_order: parameters.first_order as f64,
            scale: parameters.inverse_scale as f64,
            second_order: parameters.second_order as f64,
            third_order: parameters.third_order as f64,
            fourth_order: parameters.fourth_order as f64,
        },
        damping: GxtbRepulsionDamping {
            primary_exponent: parameters.primary_exponent as f64,
            secondary_exponent: parameters.secondary_exponent as f64,
            secondary_alpha_scale: parameters.secondary_alpha_scale as f64,
            secondary_weight: parameters.secondary_weight as f64,
        },
    };
    let distance = 2.4_f64;
    let (kernel, radial, alpha_derivative) = repulsion_pair_kernel_derivatives(distance, pair);
    let zeff = [atom_a.zeff0 as f64, atom_b.zeff0 as f64];
    let qscale = [atom_a.charge_scale as f64, atom_b.charge_scale as f64];
    let q2scale = [
        atom_a.charge_quadratic as f64,
        atom_b.charge_quadratic as f64,
    ];
    let charge_law = GxtbRepulsionChargeLaw::eq53_quadratic(&zeff, &qscale, &q2scale);
    let scaled_a = charge_law.scaled_effective_charge(0, atom_a.charge as f64);
    let scaled_b = charge_law.scaled_effective_charge(1, atom_b.charge as f64);
    let pair_actual = actual.pair_outputs[0];
    close(
        "f32/f64 repulsion reduced alpha",
        pair_actual.reduced_alpha,
        alpha as f32,
        3.0e-7,
    );
    close(
        "f32/f64 repulsion kernel",
        pair_actual.kernel,
        kernel as f32,
        3.0e-6,
    );
    close(
        "f32/f64 repulsion alpha derivative",
        pair_actual.kernel_alpha_derivative,
        alpha_derivative as f32,
        4.0e-6,
    );
    close(
        "f32/f64 repulsion energy",
        pair_actual.energy,
        (scaled_a * scaled_b * kernel) as f32,
        4.0e-6,
    );
    close(
        "f32/f64 repulsion radial derivative",
        pair_actual.radial_derivative_fixed_cn,
        (scaled_a * scaled_b * radial) as f32,
        5.0e-6,
    );
    close(
        "f32/f64 repulsion charge derivative A",
        pair_actual.charge_derivative_a,
        (charge_law.scaled_effective_charge_derivative(0, atom_a.charge as f64) * scaled_b * kernel)
            as f32,
        5.0e-6,
    );
    close(
        "f32/f64 repulsion charge derivative B",
        pair_actual.charge_derivative_b,
        (charge_law.scaled_effective_charge_derivative(1, atom_b.charge as f64) * scaled_a * kernel)
            as f32,
        5.0e-6,
    );
}

#[test]
fn gxtb_coordination_repulsion_and_aes_follow_finite_pair_equations() {
    let cn_positions = [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [30.0, 0.0, 0.0]];
    let radii = [0.7, 0.7, 0.8];
    let cn_parameters = GxtbCoordinationParametersF32 {
        steepness: 2.068,
        cutoff: 25.0,
        distance_floor: 1.0e-6,
    };
    let coordination = gxtb_coordination_numbers_f32(&cn_positions, &radii, cn_parameters).unwrap();
    close(
        "g-xTB CN at reference distance atom 0",
        coordination[0],
        0.5,
        3.0e-7,
    );
    close(
        "g-xTB CN at reference distance atom 1",
        coordination[1],
        0.5,
        3.0e-7,
    );
    close("g-xTB CN beyond cutoff", coordination[2], 0.0, 1.0e-7);

    let (positions, pairs, atoms, pair_parameters) = repulsion_fixture();
    let repulsion =
        gxtb_repulsion_f32(&positions, &pairs, &atoms, &pair_parameters, 1.0e-6).unwrap();
    close(
        "g-xTB repulsion atom energy partition",
        repulsion.atom_energy_partials.iter().sum(),
        repulsion.energy,
        2.0e-7,
    );
    let charge_derivative = central_difference(
        |delta| {
            let mut perturbed = atoms;
            perturbed[0].charge += delta;
            gxtb_repulsion_f32(&positions, &pairs, &perturbed, &pair_parameters, 1.0e-6)
                .unwrap()
                .energy
        },
        2.0e-3,
    );
    close(
        "g-xTB repulsion charge derivative",
        repulsion.charge_potential[0],
        charge_derivative,
        2.0e-4,
    );
    let radial_derivative = central_difference(
        |delta| {
            let mut perturbed = positions;
            perturbed[1][0] += delta;
            gxtb_repulsion_f32(&perturbed, &pairs, &atoms, &pair_parameters, 1.0e-6)
                .unwrap()
                .energy
        },
        2.0e-3,
    );
    close(
        "g-xTB repulsion fixed-CN radial derivative",
        repulsion.pair_outputs[0].radial_derivative_fixed_cn,
        radial_derivative,
        3.0e-4,
    );
    let reversed =
        gxtb_repulsion_f32(&positions, &[[1, 0]], &atoms, &pair_parameters, 1.0e-6).unwrap();
    close(
        "g-xTB repulsion pair reversal",
        reversed.energy,
        repulsion.energy,
        2.0e-7,
    );

    let (positions, pairs, atoms, references, damping, weights) = aes_fixture();
    let aes = gxtb_aes_pair_energy_f32(&positions, &pairs, &atoms, &references, damping, weights)
        .unwrap();
    let terms = aes.pair_terms[0];
    let weighted = weights.charge_dipole * terms.charge_dipole
        + weights.dipole_dipole * terms.dipole_dipole
        + weights.charge_quadrupole * terms.charge_quadrupole
        + weights.dipole_quadrupole * terms.dipole_quadrupole
        + weights.quadrupole_quadrupole * terms.quadrupole_quadrupole;
    close("g-xTB AES weighted total", terms.total, weighted, 2.0e-8);
    close("g-xTB AES total energy", aes.energy, terms.total, 2.0e-8);
    for (label, value) in [
        ("charge-dipole", terms.charge_dipole),
        ("dipole-dipole", terms.dipole_dipole),
        ("charge-quadrupole", terms.charge_quadrupole),
        ("dipole-quadrupole", terms.dipole_quadrupole),
        ("quadrupole-quadrupole", terms.quadrupole_quadrupole),
    ] {
        assert!(
            value.abs() > 1.0e-10,
            "g-xTB AES {label} fixture is vacuous"
        );
    }
    let reversed =
        gxtb_aes_pair_energy_f32(&positions, &[[1, 0]], &atoms, &references, damping, weights)
            .unwrap();
    let reversed_terms = reversed.pair_terms[0];
    for (label, actual, expected) in [
        (
            "charge-dipole",
            reversed_terms.charge_dipole,
            terms.charge_dipole,
        ),
        (
            "dipole-dipole",
            reversed_terms.dipole_dipole,
            terms.dipole_dipole,
        ),
        (
            "charge-quadrupole",
            reversed_terms.charge_quadrupole,
            terms.charge_quadrupole,
        ),
        (
            "dipole-quadrupole",
            reversed_terms.dipole_quadrupole,
            terms.dipole_quadrupole,
        ),
        (
            "quadrupole-quadrupole",
            reversed_terms.quadrupole_quadrupole,
            terms.quadrupole_quadrupole,
        ),
    ] {
        close(
            &format!("g-xTB AES reversal {label}"),
            actual,
            expected,
            3.0e-7,
        );
    }
}

#[test]
fn gxtb_aes_all_five_ranks_are_rotationally_invariant() {
    fn rotate_vector(vector: [f32; 3]) -> [f32; 3] {
        [-vector[1], vector[0], vector[2]]
    }
    fn rotate_quadrupole(q: [f32; 6]) -> [f32; 6] {
        // R Q R^T for a +90 degree rotation around z.
        [q[2], -q[1], q[0], -q[4], q[3], q[5]]
    }

    let (positions, pairs, atoms, references, damping, weights) = aes_fixture();
    let reference =
        gxtb_aes_pair_energy_f32(&positions, &pairs, &atoms, &references, damping, weights)
            .unwrap();
    let rotated_positions = positions.map(rotate_vector);
    let rotated_atoms = atoms.map(|atom| GxtbAesAtomF32 {
        charge: atom.charge,
        dipole: rotate_vector(atom.dipole),
        quadrupole: rotate_quadrupole(atom.quadrupole),
        dipole_response: atom.dipole_response,
    });
    let rotated = gxtb_aes_pair_energy_f32(
        &rotated_positions,
        &pairs,
        &rotated_atoms,
        &references,
        damping,
        weights,
    )
    .unwrap();
    let reference = reference.pair_terms[0];
    let rotated = rotated.pair_terms[0];
    for (label, actual, expected) in [
        (
            "charge-dipole",
            rotated.charge_dipole,
            reference.charge_dipole,
        ),
        (
            "dipole-dipole",
            rotated.dipole_dipole,
            reference.dipole_dipole,
        ),
        (
            "charge-quadrupole",
            rotated.charge_quadrupole,
            reference.charge_quadrupole,
        ),
        (
            "dipole-quadrupole",
            rotated.dipole_quadrupole,
            reference.dipole_quadrupole,
        ),
        (
            "quadrupole-quadrupole",
            rotated.quadrupole_quadrupole,
            reference.quadrupole_quadrupole,
        ),
        ("weighted total", rotated.total, reference.total),
    ] {
        close(
            &format!("rotationally invariant g-xTB AES {label}"),
            actual,
            expected,
            5.0e-7,
        );
    }
}

#[test]
fn webgpu_gxtb_charge_pair_theory_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping g-xTB Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let (shell_charge, atomic_charge, shell_to_atom, onsite, offsite, switch) = charge_fixture();
    let first_cpu = gxtb_first_order_energy_potential_f32(
        &shell_charge,
        &atomic_charge,
        &shell_to_atom,
        &onsite,
        &offsite,
        switch,
    )
    .unwrap();
    let first_gpu = context
        .gxtb_first_order_energy_potential_f32(
            &shell_charge,
            &atomic_charge,
            &shell_to_atom,
            &onsite,
            &offsite,
            switch,
        )
        .unwrap();
    close(
        "Metal TB1 energy",
        first_gpu.energy,
        first_cpu.energy,
        7.0e-6,
    );
    for shell in 0..shell_charge.len() {
        close(
            &format!("Metal TB1 partial {shell}"),
            first_gpu.energy_partials[shell],
            first_cpu.energy_partials[shell],
            7.0e-6,
        );
        close(
            &format!("Metal TB1 local potential {shell}"),
            first_gpu.local_shell_potential[shell],
            first_cpu.local_shell_potential[shell],
            7.0e-6,
        );
        close(
            &format!("Metal TB1 total potential {shell}"),
            first_gpu.total_shell_potential[shell],
            first_cpu.total_shell_potential[shell],
            8.0e-6,
        );
    }
    for atom in 0..atomic_charge.len() {
        close(
            &format!("Metal TB1 atom potential {atom}"),
            first_gpu.atom_potential[atom],
            first_cpu.atom_potential[atom],
            7.0e-6,
        );
    }

    let second_kernel = [
        1.20, 0.20, -0.10, 0.05, 0.20, 0.90, 0.15, -0.08, -0.10, 0.15, 1.10, 0.12, 0.05, -0.08,
        0.12, 0.70,
    ];
    let gamma = [0.40, -0.20, 0.30, 0.10];
    let tau = [
        0.8, 0.1, -0.2, 0.05, 0.3, 0.7, 0.1, -0.1, -0.1, 0.2, 0.6, 0.15, 0.04, -0.08, 0.12, 0.5,
    ];
    let fourth_derivative = [1.0, 0.8, 0.5, 1.2];
    let pairs = [
        (
            gxtb_second_order_energy_potential_f32(&shell_charge, &second_kernel).unwrap(),
            context
                .gxtb_second_order_energy_potential_f32(&shell_charge, &second_kernel)
                .unwrap(),
            "TB2",
            5.0e-6,
        ),
        (
            gxtb_third_order_energy_potential_f32(&shell_charge, &gamma, &tau).unwrap(),
            context
                .gxtb_third_order_energy_potential_f32(&shell_charge, &gamma, &tau)
                .unwrap(),
            "TB3",
            7.0e-6,
        ),
        (
            gxtb_fourth_order_shell_energy_potential_f32(&shell_charge, &fourth_derivative)
                .unwrap(),
            context
                .gxtb_fourth_order_shell_energy_potential_f32(&shell_charge, &fourth_derivative)
                .unwrap(),
            "TB4",
            2.0e-6,
        ),
    ];
    for (cpu, gpu, label, tolerance) in pairs {
        close(
            &format!("Metal {label} energy"),
            gpu.energy,
            cpu.energy,
            tolerance,
        );
        for shell in 0..shell_charge.len() {
            close(
                &format!("Metal {label} partial {shell}"),
                gpu.energy_partials[shell],
                cpu.energy_partials[shell],
                tolerance,
            );
            close(
                &format!("Metal {label} potential {shell}"),
                gpu.potential[shell],
                cpu.potential[shell],
                tolerance,
            );
        }
    }

    let cn_positions = [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [30.0, 0.0, 0.0]];
    let radii = [0.7, 0.7, 0.8];
    let cn_parameters = GxtbCoordinationParametersF32 {
        steepness: 2.068,
        cutoff: 25.0,
        distance_floor: 1.0e-6,
    };
    let cn_cpu = gxtb_coordination_numbers_f32(&cn_positions, &radii, cn_parameters).unwrap();
    let cn_gpu = context
        .gxtb_coordination_numbers_f32(&cn_positions, &radii, cn_parameters)
        .unwrap();
    for atom in 0..cn_cpu.len() {
        close(
            &format!("Metal g-xTB CN {atom}"),
            cn_gpu[atom],
            cn_cpu[atom],
            4.0e-6,
        );
    }

    let (positions, pair_list, atoms, pair_parameters) = repulsion_fixture();
    let repulsion_cpu =
        gxtb_repulsion_f32(&positions, &pair_list, &atoms, &pair_parameters, 1.0e-6).unwrap();
    context.reset_telemetry();
    let repulsion_gpu = context
        .gxtb_repulsion_f32(&positions, &pair_list, &atoms, &pair_parameters, 1.0e-6)
        .unwrap();
    let repulsion_telemetry = context.telemetry_snapshot();
    assert_eq!(repulsion_telemetry.submissions, 1);
    assert_eq!(repulsion_telemetry.dispatches, 2);
    assert_eq!(repulsion_telemetry.hard_waits, 1);
    assert_eq!(repulsion_telemetry.readback_calls, 1);
    close(
        "Metal g-xTB repulsion energy",
        repulsion_gpu.energy,
        repulsion_cpu.energy,
        4.0e-5,
    );
    for atom in 0..atoms.len() {
        close(
            &format!("Metal g-xTB repulsion atom energy {atom}"),
            repulsion_gpu.atom_energy_partials[atom],
            repulsion_cpu.atom_energy_partials[atom],
            4.0e-5,
        );
        close(
            &format!("Metal g-xTB repulsion charge potential {atom}"),
            repulsion_gpu.charge_potential[atom],
            repulsion_cpu.charge_potential[atom],
            4.0e-5,
        );
    }
    let cpu_pair = repulsion_cpu.pair_outputs[0];
    let gpu_pair = repulsion_gpu.pair_outputs[0];
    for (label, actual, expected) in [
        ("energy", gpu_pair.energy, cpu_pair.energy),
        (
            "charge derivative A",
            gpu_pair.charge_derivative_a,
            cpu_pair.charge_derivative_a,
        ),
        (
            "charge derivative B",
            gpu_pair.charge_derivative_b,
            cpu_pair.charge_derivative_b,
        ),
        (
            "radial derivative",
            gpu_pair.radial_derivative_fixed_cn,
            cpu_pair.radial_derivative_fixed_cn,
        ),
        ("kernel", gpu_pair.kernel, cpu_pair.kernel),
        (
            "kernel alpha derivative",
            gpu_pair.kernel_alpha_derivative,
            cpu_pair.kernel_alpha_derivative,
        ),
        (
            "reduced alpha",
            gpu_pair.reduced_alpha,
            cpu_pair.reduced_alpha,
        ),
        ("distance", gpu_pair.distance, cpu_pair.distance),
    ] {
        close(
            &format!("Metal g-xTB repulsion {label}"),
            actual,
            expected,
            4.0e-5,
        );
    }

    context.reset_telemetry();
    let (positions, pair_list, atoms, references, damping, weights) = aes_fixture();
    let aes_cpu = gxtb_aes_pair_energy_f32(
        &positions,
        &pair_list,
        &atoms,
        &references,
        damping,
        weights,
    )
    .unwrap();
    let aes_gpu = context
        .gxtb_aes_pair_energy_f32(
            &positions,
            &pair_list,
            &atoms,
            &references,
            damping,
            weights,
        )
        .unwrap();
    close(
        "Metal g-xTB AES energy",
        aes_gpu.energy,
        aes_cpu.energy,
        5.0e-5,
    );
    let cpu = aes_cpu.pair_terms[0];
    let gpu = aes_gpu.pair_terms[0];
    for (label, actual, expected) in [
        ("charge-dipole", gpu.charge_dipole, cpu.charge_dipole),
        ("dipole-dipole", gpu.dipole_dipole, cpu.dipole_dipole),
        (
            "charge-quadrupole",
            gpu.charge_quadrupole,
            cpu.charge_quadrupole,
        ),
        (
            "dipole-quadrupole",
            gpu.dipole_quadrupole,
            cpu.dipole_quadrupole,
        ),
        (
            "quadrupole-quadrupole",
            gpu.quadrupole_quadrupole,
            cpu.quadrupole_quadrupole,
        ),
        ("total", gpu.total, cpu.total),
        ("distance", gpu.distance, cpu.distance),
    ] {
        close(
            &format!("Metal g-xTB AES {label}"),
            actual,
            expected,
            5.0e-5,
        );
    }
}
