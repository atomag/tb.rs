//! External hydrogenic p-like polarization derived from a Coulomb Hamiltonian.
//! These are independent one-electron physics tests, not molecular fits.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::qvszp::gxtb_qvszp_basis_table;
use tb::xtb::revgxtb::HydrogenicSternheimer;

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1.0)
}

#[test]
fn missing_hydrogen_p_channel_is_recovered_without_any_fit() {
    let structure = Structure::new(vec![Element::H], vec![Point3::origin()]).unwrap();
    let basis = gxtb_qvszp_basis_table()
        .gxtb_descriptor_basis_set(&structure, &[0.0])
        .unwrap();
    assert_eq!(basis.nao(), 1, "native hydrogen has only 1s");
    let atom = HydrogenicSternheimer::new(1).unwrap();
    assert_eq!(atom.ground_energy_hartree(), -0.5);
    assert_eq!(atom.external_norm_squared(), 43.0 / 8.0);
    assert_eq!(atom.transition_moment_unnormalized(), 9.0 / 4.0);
    assert!(relative(atom.external_ritz_gap_hartree(), 18.0 / 43.0) < 1e-15);
    let alpha = atom.static_polarizability_bohr3();
    assert_eq!(alpha, 4.5, "exact one-electron hydrogen polarizability");
    // The bound 1s->2p transition alone gives 2.959621 a0^3.
    // The response-adapted p channel includes the omitted continuum at
    // first order and therefore recovers the exact 4.5 result.
    let oscillator_1s_2p = 8192.0 / 19683.0;
    let alpha_2p = oscillator_1s_2p / (0.375_f64 * 0.375);
    assert!((alpha_2p - 2.9596211056354327_f64).abs() < 1e-13);
    assert!(alpha - alpha_2p > 1.5);
}

#[test]
fn linear_response_finite_field_and_schur_reconstruction_agree() {
    for z in [1, 2, 3, 8] {
        let atom = HydrogenicSternheimer::new(z).unwrap();
        let zf = f64::from(z);
        let alpha = atom.static_polarizability_bohr3();
        assert!(relative(alpha, 4.5 / zf.powi(4)) < 5e-15);
        let field = [0.001, -0.0015, 0.002];
        let model = atom.quadratic_under_field(field).unwrap();
        let exact = model.minimum().unwrap();
        let full_alpha = -2.0 * exact.relaxation_hartree / field.iter().map(|v| v * v).sum::<f64>();
        assert!(relative(full_alpha, alpha) < 3e-11);
        for keep in [&[0][..], &[2, 0][..]] {
            let schur = atom.downfold_field(field, keep).unwrap();
            let min = schur.reduced().minimum().unwrap();
            let mut whole = [0.0; 3];
            schur
                .reconstruct_into(&min.coordinates, &mut whole)
                .unwrap();
            assert!((min.energy_hartree - exact.energy_hartree).abs() < 3e-14);
            for (a, b) in whole.iter().zip(&exact.coordinates) {
                assert!((a - b).abs() < 2e-13);
            }
            let mut gradient = [0.0; 3];
            model.energy_gradient(&whole, &mut gradient).unwrap();
            assert!(gradient.iter().all(|v| v.abs() < 1e-13));
        }

        // Independent variational diagonalization of the physical 4x4
        // [1s, 3 response p] Hamiltonian, using its analytic lowest root.
        // Richardson cancels its O(F^2) error in the polarizability.
        let direction = [0.2, -0.4, 0.75];
        let mut curvatures = [0.0; 2];
        for (j, step) in [0.003, 0.0015].into_iter().enumerate() {
            let v = direction.map(|x| x * step);
            let e_plus = atom.finite_field_variational_energy_hartree(v).unwrap();
            let e_minus = atom
                .finite_field_variational_energy_hartree(v.map(|x| -x))
                .unwrap();
            assert_eq!(e_plus.to_bits(), e_minus.to_bits());
            let norm = direction.iter().map(|v| v * v).sum::<f64>();
            let shift = atom.finite_field_relaxation_hartree(v).unwrap();
            curvatures[j] = -2.0 * shift / (step * step * norm);
        }
        let richardson = (4.0 * curvatures[1] - curvatures[0]) / 3.0;
        assert!(
            relative(richardson, alpha) < 2e-8,
            "Z={z} {richardson} vs {alpha}"
        );
        println!("HYDROGENIC_STERNHEIMER Z={z} polarizability_bohr3={alpha:.12} finite_field={richardson:.12} gap_hartree={:.12}", atom.external_ritz_gap_hartree());
    }
}

#[test]
fn sternheimer_orbital_solves_the_exact_coulomb_differential_equation() {
    for z in [1, 2] {
        let atom = HydrogenicSternheimer::new(z).unwrap();
        let pos = [0.31, -0.72, 1.21];
        let mut chi =
            |r: [f64; 3]| -> f64 { -atom.first_order_orbital_change(r, [0.0, 0.0, 1.0]).unwrap() };
        let center = chi(pos);
        let rr = pos[0].hypot(pos[1]).hypot(pos[2]);
        let psi0 =
            (f64::from(z).powi(3) / std::f64::consts::PI).sqrt() * (-f64::from(z) * rr).exp();
        let mut lap = [0.0; 2];
        for (j, h) in [0.002_f64, 0.001].into_iter().enumerate() {
            for a in 0..3 {
                let mut plus = pos;
                let mut minus = pos;
                plus[a] += h;
                minus[a] -= h;
                lap[j] += (chi(plus) - 2.0 * center + chi(minus)) / (h * h);
            }
        }
        let laplacian = (4.0 * lap[1] - lap[0]) / 3.0;
        let lhs =
            -0.5 * laplacian - f64::from(z) * center / rr - atom.ground_energy_hartree() * center;
        let rhs = pos[2] * psi0;
        assert!(
            relative(lhs, rhs) < 1e-7,
            "Z={z} (H-E0)chi={lhs} vs z psi0={rhs}"
        );
    }
}

#[test]
fn invalid_inputs_and_strict_domain_are_explicit() {
    assert!(HydrogenicSternheimer::new(0).is_err());
    assert!(HydrogenicSternheimer::new(104).is_err());
    let hydrogen = HydrogenicSternheimer::new(1).unwrap();
    assert!(hydrogen
        .quadratic_under_field([0.0, f64::NAN, 0.0])
        .is_err());
    assert!(hydrogen.downfold_field([0.0; 3], &[]).is_err());
    assert!(hydrogen.downfold_field([0.0; 3], &[0, 0]).is_err());
    assert!(hydrogen
        .finite_field_variational_energy_hartree([0.0, f64::INFINITY, 0.0])
        .is_err());
    assert!(hydrogen
        .first_order_orbital_change([f64::INFINITY; 3], [0.0; 3])
        .is_err());
    // No double counting: zero field retains the strict Coulomb ground energy.
    assert_eq!(
        hydrogen
            .finite_field_variational_energy_hartree([0.0; 3])
            .unwrap()
            .to_bits(),
        hydrogen.ground_energy_hartree().to_bits(),
    );
}
