use super::super::*;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
}

fn central_difference(mut evaluate: impl FnMut(f32) -> f32, step: f32) -> f32 {
    (evaluate(step) - evaluate(-step)) / (2.0 * step)
}

fn fixture() -> ([GxtbEhtShellF32; 3], [GxtbEhtPairF32; 3]) {
    (
        [
            GxtbEhtShellF32 {
                base_level: -0.42,
                cn_coefficient: 0.07,
                coordination_number: 1.3,
                radius: 2.1,
                shell_polynomial: [0.20, 0.35, -0.04],
            },
            GxtbEhtShellF32 {
                base_level: -0.31,
                cn_coefficient: 0.11,
                coordination_number: 0.8,
                radius: 1.7,
                shell_polynomial: [-0.10, 0.22, 0.03],
            },
            GxtbEhtShellF32 {
                base_level: -0.56,
                cn_coefficient: -0.025,
                coordination_number: 2.2,
                radius: 2.4,
                shell_polynomial: [0.08, -0.16, 0.05],
            },
        ],
        [
            GxtbEhtPairF32 {
                shell_a: 0,
                shell_b: 1,
                distance: 2.6,
                hscale: 1.15,
            },
            GxtbEhtPairF32 {
                shell_a: 1,
                shell_b: 2,
                distance: 3.1,
                hscale: 0.92,
            },
            GxtbEhtPairF32 {
                shell_a: 2,
                shell_b: 0,
                distance: 1.8,
                hscale: -0.35,
            },
        ],
    )
}

fn maintained_f64_reference(
    shell_a: GxtbEhtShellF32,
    shell_b: GxtbEhtShellF32,
    pair: GxtbEhtPairF32,
) -> GxtbEhtPairOutputF32 {
    fn polynomial(shell: GxtbEhtShellF32, distance: f64, radius_sum: f64) -> (f64, f64) {
        let scaled_distance = (distance / radius_sum).max(0.0);
        let sqrt_argument = scaled_distance.sqrt();
        let d_sqrt_argument_dr = if sqrt_argument.abs() > 1.0e-16 {
            0.5 / (radius_sum * sqrt_argument)
        } else {
            0.0
        };
        let coefficients = shell.shell_polynomial.map(f64::from);
        (
            1.0 + coefficients[0] * sqrt_argument
                + coefficients[1] * scaled_distance
                + coefficients[2] * distance * scaled_distance,
            coefficients[0] * d_sqrt_argument_dr
                + coefficients[1] / radius_sum
                + coefficients[2] * 2.0 * distance / radius_sum,
        )
    }

    let distance = f64::from(pair.distance);
    let radius_sum = (f64::from(shell_a.radius) + f64::from(shell_b.radius)).max(1.0e-12);
    let (polynomial_a, derivative_a) = polynomial(shell_a, distance, radius_sum);
    let (polynomial_b, derivative_b) = polynomial(shell_b, distance, radius_sum);
    let polynomial_product = polynomial_a * polynomial_b;
    let polynomial_derivative = derivative_a * polynomial_b + polynomial_a * derivative_b;
    let level_a = f64::from(shell_a.base_level)
        - f64::from(shell_a.cn_coefficient) * f64::from(shell_a.coordination_number);
    let level_b = f64::from(shell_b.base_level)
        - f64::from(shell_b.cn_coefficient) * f64::from(shell_b.coordination_number);
    let average_level = 0.5 * (level_a + level_b);
    let hscale = f64::from(pair.hscale);
    let scaled_polynomial = hscale * polynomial_product;
    GxtbEhtPairOutputF32 {
        hamiltonian_factor: (average_level * scaled_polynomial) as f32,
        radial_derivative: (average_level * hscale * polynomial_derivative) as f32,
        cn_derivative_a: (-0.5 * f64::from(shell_a.cn_coefficient) * scaled_polynomial) as f32,
        cn_derivative_b: (-0.5 * f64::from(shell_b.cn_coefficient) * scaled_polynomial) as f32,
        shell_polynomial_product: polynomial_product as f32,
        shell_polynomial_radial_derivative: polynomial_derivative as f32,
        shell_polynomial_a: polynomial_a as f32,
        shell_polynomial_b: polynomial_b as f32,
        distance: pair.distance,
    }
}

#[test]
fn gxtb_eht_shell_pair_matches_the_maintained_f64_h0_scalar() {
    let (shells, pairs) = fixture();
    let actual = gxtb_eht_shell_pair_factors_f32(&shells, &pairs).unwrap();
    for (pair_index, pair) in pairs.iter().copied().enumerate() {
        let expected = maintained_f64_reference(
            shells[pair.shell_a as usize],
            shells[pair.shell_b as usize],
            pair,
        );
        let actual = actual[pair_index];
        for (label, value, reference) in [
            (
                "Hamiltonian factor",
                actual.hamiltonian_factor,
                expected.hamiltonian_factor,
            ),
            (
                "radial derivative",
                actual.radial_derivative,
                expected.radial_derivative,
            ),
            (
                "CN derivative A",
                actual.cn_derivative_a,
                expected.cn_derivative_a,
            ),
            (
                "CN derivative B",
                actual.cn_derivative_b,
                expected.cn_derivative_b,
            ),
            (
                "shell-polynomial product",
                actual.shell_polynomial_product,
                expected.shell_polynomial_product,
            ),
            (
                "shell-polynomial radial derivative",
                actual.shell_polynomial_radial_derivative,
                expected.shell_polynomial_radial_derivative,
            ),
            (
                "shell polynomial A",
                actual.shell_polynomial_a,
                expected.shell_polynomial_a,
            ),
            (
                "shell polynomial B",
                actual.shell_polynomial_b,
                expected.shell_polynomial_b,
            ),
        ] {
            close(
                &format!("g-xTB EHT pair {pair_index} {label}"),
                value,
                reference,
                2.0e-6,
            );
        }
    }
}

#[test]
fn gxtb_eht_radial_and_cn_outputs_are_energy_derivatives() {
    let (shells, pairs) = fixture();
    let reference = gxtb_eht_shell_pair_factors_f32(&shells, &pairs).unwrap()[0];
    let radial = central_difference(
        |delta| {
            let mut perturbed = pairs;
            perturbed[0].distance += delta;
            gxtb_eht_shell_pair_factors_f32(&shells, &perturbed).unwrap()[0].hamiltonian_factor
        },
        2.0e-3,
    );
    close(
        "g-xTB EHT radial finite difference",
        reference.radial_derivative,
        radial,
        2.0e-4,
    );

    let cn_a = central_difference(
        |delta| {
            let mut perturbed = shells;
            perturbed[0].coordination_number += delta;
            gxtb_eht_shell_pair_factors_f32(&perturbed, &pairs).unwrap()[0].hamiltonian_factor
        },
        2.0e-3,
    );
    close(
        "g-xTB EHT CN-A finite difference",
        reference.cn_derivative_a,
        cn_a,
        8.0e-5,
    );

    let cn_b = central_difference(
        |delta| {
            let mut perturbed = shells;
            perturbed[1].coordination_number += delta;
            gxtb_eht_shell_pair_factors_f32(&perturbed, &pairs).unwrap()[0].hamiltonian_factor
        },
        2.0e-3,
    );
    close(
        "g-xTB EHT CN-B finite difference",
        reference.cn_derivative_b,
        cn_b,
        8.0e-5,
    );
}

#[test]
fn gxtb_eht_pair_reversal_preserves_the_scalar_and_swaps_cn_owners() {
    let (shells, pairs) = fixture();
    let forward = gxtb_eht_shell_pair_factors_f32(&shells, &pairs[..1]).unwrap()[0];
    let reversed_pair = GxtbEhtPairF32 {
        shell_a: pairs[0].shell_b,
        shell_b: pairs[0].shell_a,
        ..pairs[0]
    };
    let reversed = gxtb_eht_shell_pair_factors_f32(&shells, &[reversed_pair]).unwrap()[0];
    for (label, actual, expected) in [
        (
            "Hamiltonian factor",
            reversed.hamiltonian_factor,
            forward.hamiltonian_factor,
        ),
        (
            "radial derivative",
            reversed.radial_derivative,
            forward.radial_derivative,
        ),
        (
            "polynomial product",
            reversed.shell_polynomial_product,
            forward.shell_polynomial_product,
        ),
        (
            "CN derivative A",
            reversed.cn_derivative_a,
            forward.cn_derivative_b,
        ),
        (
            "CN derivative B",
            reversed.cn_derivative_b,
            forward.cn_derivative_a,
        ),
        (
            "polynomial A",
            reversed.shell_polynomial_a,
            forward.shell_polynomial_b,
        ),
        (
            "polynomial B",
            reversed.shell_polynomial_b,
            forward.shell_polynomial_a,
        ),
    ] {
        close(
            &format!("reversed g-xTB EHT {label}"),
            actual,
            expected,
            2.0e-7,
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_gxtb_eht_shell_pair_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping g-xTB EHT Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let (shells, pairs) = fixture();
    let cpu = gxtb_eht_shell_pair_factors_f32(&shells, &pairs).unwrap();
    let gpu = context
        .gxtb_eht_shell_pair_factors_f32(&shells, &pairs)
        .unwrap();
    for (pair_index, (actual, expected)) in gpu.iter().zip(&cpu).enumerate() {
        for (label, value, reference) in [
            (
                "Hamiltonian factor",
                actual.hamiltonian_factor,
                expected.hamiltonian_factor,
            ),
            (
                "radial derivative",
                actual.radial_derivative,
                expected.radial_derivative,
            ),
            (
                "CN derivative A",
                actual.cn_derivative_a,
                expected.cn_derivative_a,
            ),
            (
                "CN derivative B",
                actual.cn_derivative_b,
                expected.cn_derivative_b,
            ),
            (
                "polynomial product",
                actual.shell_polynomial_product,
                expected.shell_polynomial_product,
            ),
            (
                "polynomial derivative",
                actual.shell_polynomial_radial_derivative,
                expected.shell_polynomial_radial_derivative,
            ),
            (
                "polynomial A",
                actual.shell_polynomial_a,
                expected.shell_polynomial_a,
            ),
            (
                "polynomial B",
                actual.shell_polynomial_b,
                expected.shell_polynomial_b,
            ),
        ] {
            close(
                &format!("Metal g-xTB EHT pair {pair_index} {label}"),
                value,
                reference,
                1.0e-5,
            );
        }
    }
}
