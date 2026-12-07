use super::super::*;
use mctc::hyperdual::HyperDual as Jet;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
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

#[test]
fn portable_erf_and_derivative_match_the_error_function() {
    for value in [-4.0_f32, -2.0, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0, 4.0] {
        close(
            &format!("portable erf {value}"),
            portable_erf_f32(value),
            libm::erf(value as f64) as f32,
            5.0e-7,
        );
        let derivative = std::f32::consts::FRAC_2_SQRT_PI * (-value * value).exp();
        close(
            &format!("portable erf derivative {value}"),
            portable_erf_derivative_f32(value),
            derivative,
            8.0e-6,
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
        let q_atom = Jet {
            x: 1.0,
            ..Jet::constant(atomic_charge[atom] as f64)
        };
        let offset = Jet::constant(switch.charge_offset as f64);
        let scale = switch.erf_scale as f64;
        let weight = (switch.discontinuity_weight * switch.damping_strength) as f64;
        let damping = Jet::constant(1.0)
            + (((q_atom - offset) * scale).erf() + ((q_atom + offset) * scale).erf()) * weight;
        let onsite_energy: f64 = (0..shell_charge.len())
            .filter(|&i| shell_to_atom[i] as usize == atom)
            .map(|i| f64::from(onsite[i]) * f64::from(shell_charge[i]))
            .sum();
        let derivative = onsite[shell] as f64 * damping.value
            + offsite[shell] as f64
            + onsite_energy * damping.x;
        close(
            &format!("TB1 variational shell {shell}"),
            first.total_shell_potential[shell],
            derivative as f32,
            3.0e-7,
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
        let derivative = shell_charge
            .iter()
            .enumerate()
            .map(|(i, &q)| second_kernel[4 * i + shell] * q)
            .sum();
        close(
            &format!("TB2 variational shell {shell}"),
            second.potential[shell],
            derivative,
            3.0e-7,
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
        let q = std::array::from_fn::<_, 4, _>(|i| Jet {
            x: f64::from(i == shell),
            ..Jet::constant(shell_charge[i] as f64)
        });
        let mut energy = Jet::default();
        for i in 0..q.len() {
            for j in 0..q.len() {
                let scale = f64::from(tau[4 * i + j]) * f64::from(gamma[i]) / 3.0;
                energy = energy + q[i] * q[i] * q[j] * scale;
            }
        }
        close(
            &format!("TB3 variational shell {shell}"),
            third.potential[shell],
            energy.x as f32,
            3.0e-7,
        );
    }

    let fourth_derivative = [1.0, 0.8, 0.5, 1.2];
    let fourth =
        gxtb_fourth_order_shell_energy_potential_f32(&shell_charge, &fourth_derivative).unwrap();
    for shell in 0..shell_charge.len() {
        let derivative = shell_charge[shell].powi(3) * fourth_derivative[shell] / 6.0;
        close(
            &format!("TB4 variational shell {shell}"),
            fourth.potential[shell],
            derivative,
            3.0e-7,
        );
    }
}
