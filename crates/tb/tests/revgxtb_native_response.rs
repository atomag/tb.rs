//! Live model-driven response; no stored molecular labels or fitted corrections.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use tb::electronic::ElectronicState;
use tb::xtb::gxtb::{CpuDensityRequest, GxtbCalculation};
use tb::xtb::revgxtb::{NativeOrbitalResponse, NativeResponseAccuracy};
use tb::xtb::{Gxtb, ScfOptions};

fn controls() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    }
}
fn structure(water: bool) -> Structure {
    if water {
        Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                Point3::new(0.1, 0.2, 0.3),
                Point3::new(1.5, 0.1, 0.9),
                Point3::new(-0.4, 1.6, -0.1),
            ],
        )
        .unwrap()
    } else {
        Structure::new(
            vec![Element::Lithium, Element::H],
            vec![Point3::origin(), Point3::new(0.1, 0.2, 3.1)],
        )
        .unwrap()
    }
}
fn setup(water: bool, unrestricted: bool, opts: &ScfOptions) -> GxtbCalculation {
    let method = if unrestricted {
        Gxtb::default().with_spin_polarization()
    } else {
        Gxtb::default()
    };
    let mut c = method.prepare(structure(water)).unwrap();
    let e = c.energy(opts).unwrap();
    assert!(e.convergence.converged);
    c
}
fn product(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}
fn fragment_population(calc: &GxtbCalculation, atom: usize) -> Array2<f64> {
    let s = calc.overlap().unwrap();
    let b = calc.basis();
    Array2::from_shape_fn(s.dim(), |(i, j)| {
        0.5 * s[[i, j]] * (usize::from(b.ao2at[i] == atom) + usize::from(b.ao2at[j] == atom)) as f64
    })
}
fn dipole(calc: &GxtbCalculation, axis: usize) -> Array2<f64> {
    // The integral kernel returns <mu|(r-R_nu)|nu>, centered on the
    // column AO's atom. Restore the common origin before an electric field.
    let mut d =
        tb::integral::compute_dipole(calc.basis(), calc.structure(), None).unwrap()[axis].clone();
    let s = calc.overlap().unwrap();
    for ((i, j), v) in d.indexed_iter_mut() {
        *v += calc.structure().positions[calc.basis().ao2at[j]][axis] * s[[i, j]];
    }
    assert!(d
        .indexed_iter()
        .all(|((i, j), v)| (v - d[[j, i]]).abs() < 1e-10));
    d
}

#[test]
fn live_hessian_matches_independent_full_scalar_variations() {
    let opts = controls();
    for water in [false, true] {
        let calc = setup(water, false, &opts);
        let original = calc.state().unwrap().unwrap().clone();
        let modes = NativeOrbitalResponse::all_modes(&original).unwrap();
        let r = NativeOrbitalResponse::prepare(
            &calc,
            &opts,
            &original,
            modes,
            None,
            Default::default(),
        )
        .unwrap();
        let m = r.modes().len();
        assert!(m >= 4);
        assert_eq!(r.numerics().fock_evaluations, 1 + 4 * m);
        let center = calc
            .evaluate_cpu_density(&original.density, &opts, CpuDensityRequest::Energy)
            .unwrap();
        let e0 = r
            .model()
            .energy_gradient(&vec![0.; m], &mut vec![0.; m])
            .unwrap();
        assert_eq!(
            e0.to_bits(),
            center.total_energy.to_bits(),
            "anchor counted once"
        );
        let mut direction: Vec<f64> = (0..m).map(|i| ((i + 1) as f64).sin()).collect();
        let length = norm(&direction);
        for v in &mut direction {
            *v /= length;
        }
        let expected_g: f64 = r
            .gradient()
            .iter()
            .zip(&direction)
            .map(|(a, b)| a * b)
            .sum();
        let expected_h: f64 = r
            .hessian()
            .chunks_exact(m)
            .zip(&direction)
            .map(|(row, x)| x * row.iter().zip(&direction).map(|(a, b)| a * b).sum::<f64>())
            .sum();
        let mut first = Vec::new();
        let mut second = Vec::new();
        for h in [3e-3, 1.5e-3] {
            let xp: Vec<_> = direction.iter().map(|v| v * h).collect();
            let xm: Vec<_> = direction.iter().map(|v| -v * h).collect();
            let (sp, ep) = r.trial(&xp).unwrap();
            let (sm, em) = r.trial(&xm).unwrap();
            first.push((ep - em) / (2. * h));
            second.push((ep + em - 2. * e0) / (h * h));
            for state in [&sp, &sm] {
                for (p, base) in state.density.iter().zip(&original.density) {
                    assert!(
                        (product(p, calc.overlap().unwrap())
                            - product(base, calc.overlap().unwrap()))
                        .abs()
                            < 2e-11
                    );
                }
            }
        }
        let g_error = ((4. * first[1] - first[0]) / 3. - expected_g).abs();
        let h_error = ((4. * second[1] - second[0]) / 3. - expected_h).abs();
        println!("LIVE_HESSIAN water={water} modes={m} gradient_error={g_error:e} curvature_error={h_error:e} numerics={:?}",r.numerics());
        assert!(g_error < 5e-8);
        assert!(h_error < 3e-6);
        assert!(expected_h.abs() > 1e-3, "nonzero physical curvature");
        let dp = r.density_tangent(&direction).unwrap();
        assert!(dp
            .iter()
            .all(|p| product(p, calc.overlap().unwrap()).abs() < 2e-11));
        assert_eq!(calc.state().unwrap().unwrap().density, original.density);
        // Also test a nonstationary determinant: the Fock moving-frame term
        // is essential even though this native energy has no new fitted term.
        let shift: Vec<_> = direction.iter().map(|v| 0.025 * v).collect();
        let (off, _) = r.trial(&shift).unwrap();
        let off_r = NativeOrbitalResponse::prepare(
            &calc,
            &opts,
            &off,
            r.modes().to_vec(),
            None,
            Default::default(),
        )
        .unwrap();
        assert!(norm(off_r.gradient()) > 1e-4);
        assert!(off_r
            .solve_probe(&[fragment_population(&calc, 0)], &[0])
            .is_err());
        let h = 1e-4;
        let xp: Vec<_> = direction.iter().map(|v| v * h).collect();
        let xm: Vec<_> = direction.iter().map(|v| -v * h).collect();
        let fd = (off_r.trial(&xp).unwrap().1 - off_r.trial(&xm).unwrap().1) / (2. * h);
        let exact: f64 = off_r
            .gradient()
            .iter()
            .zip(&direction)
            .map(|(a, b)| a * b)
            .sum();
        assert!((fd - exact).abs() < 1e-7);
    }
}

fn nonlinear_field_solution(
    calc: &GxtbCalculation,
    opts: &ScfOptions,
    seed: &ElectronicState,
    potential: &[Array2<f64>],
) -> (ElectronicState, f64) {
    let mut state = seed.clone();
    for _ in 0..6 {
        let modes = NativeOrbitalResponse::all_modes(&state).unwrap();
        let frame = NativeOrbitalResponse::prepare(
            calc,
            opts,
            &state,
            modes,
            Some(potential),
            Default::default(),
        )
        .unwrap();
        let center = frame
            .model()
            .energy_gradient(
                &vec![0.; frame.modes().len()],
                &mut vec![0.; frame.modes().len()],
            )
            .unwrap();
        if norm(frame.gradient()) < 2e-12 {
            println!("FINITE_FIELD_FINAL gradient={:.4e}", norm(frame.gradient()));
            return (state, center);
        }
        // Full-space nonlinear Newton solve, separate from Schur probe solve.
        // Every accepted energy is re-evaluated by the complete native scalar.
        let step = frame.model().minimum().unwrap().coordinates;
        let (next, energy) = frame.trial(&step).unwrap();
        assert!(
            energy <= center + 2e-12,
            "nonlinear step increased the physical energy"
        );
        state = next;
    }
    panic!("finite-field nonlinear solution did not reach the fixed threshold");
}

#[test]
fn polarization_and_charge_transfer_match_nonlinear_native_relaxation() {
    let opts = controls();
    let calc = setup(false, false, &opts);
    let native = calc.state().unwrap().unwrap();
    let zero = vec![Array2::zeros(calc.overlap().unwrap().dim())];
    let (anchor, _) = nonlinear_field_solution(&calc, &opts, native, &zero);
    let modes = NativeOrbitalResponse::all_modes(&anchor).unwrap();
    let frame =
        NativeOrbitalResponse::prepare(&calc, &opts, &anchor, modes, None, Default::default())
            .unwrap();
    for (name, v) in [
        ("electric_z", dipole(&calc, 2)),
        (
            "electric_transverse",
            dipole(&calc, 0) - dipole(&calc, 2) * (0.1 / 3.1),
        ),
        ("fragment_bias", fragment_population(&calc, 0)),
    ] {
        let probe = vec![v];
        let response = frame.solve_probe(&probe, &[0]).unwrap();
        assert!(response.susceptibility > 1e-4);
        assert!(response.residual_norm < 1e-10);
        // Independent retained set must leave the complete response invariant.
        let alternative = frame.solve_probe(&probe, &[1, 2]).unwrap();
        assert!((response.susceptibility - alternative.susceptibility).abs() < 1e-10);
        let b = frame.probe_gradient(&probe).unwrap();
        assert!(b[1..].iter().any(|v| v.abs() > 1e-4), "Q forcing is active");
        let e0 = frame
            .model()
            .energy_gradient(
                &vec![0.; frame.modes().len()],
                &mut vec![0.; frame.modes().len()],
            )
            .unwrap();
        let mut derivatives = Vec::new();
        let mut curvatures = Vec::new();
        let mut raw_errors = Vec::new();
        for h in [1e-4, 5e-5] {
            let vp: Vec<_> = probe.iter().map(|v| v * h).collect();
            let vm: Vec<_> = probe.iter().map(|v| v * (-h)).collect();
            let (sp, ep) = nonlinear_field_solution(&calc, &opts, &anchor, &vp);
            let (sm, em) = nonlinear_field_solution(&calc, &opts, &anchor, &vm);
            let dp = (&sp.density[0] - &sm.density[0]) / (2. * h);
            raw_errors.push(
                dp.iter()
                    .zip(&response.density_derivative[0])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max),
            );
            derivatives.push(dp);
            curvatures.push((ep + em - 2. * e0) / (h * h));
            // Returned trial observables must describe the new density.
            let fresh = calc
                .evaluate_cpu_density(&sp.density, &opts, CpuDensityRequest::Energy)
                .unwrap();
            assert_eq!(sp.qat, fresh.state.qat);
        }
        let actual = (&derivatives[1] * 4. - &derivatives[0]) / 3.;
        let energy_curvature = (4. * curvatures[1] - curvatures[0]) / 3.;
        println!(
            "FIELD_STEP_ERRORS {name} coarse={} fine={}",
            raw_errors[0], raw_errors[1]
        );
        assert!(
            raw_errors[1] < 0.35 * raw_errors[0] + 2e-8,
            "field derivative must converge quadratically"
        );
        let density_error = actual
            .iter()
            .zip(&response.density_derivative[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let charge_a = -product(
            &response.density_derivative[0],
            &fragment_population(&calc, 0),
        );
        let charge_b = -product(
            &response.density_derivative[0],
            &fragment_population(&calc, 1),
        );
        println!("LIVE_PROBE {name} susceptibility={} energy_curvature={} density_error={density_error:e} dqA={charge_a:e} dqB={charge_b:e}",response.susceptibility,energy_curvature);
        assert!(density_error < 3e-5);
        assert!((energy_curvature + response.susceptibility).abs() < 3e-4);
        assert!((charge_a + charge_b).abs() < 2e-10);
        if name == "fragment_bias" {
            assert!(charge_a.abs() > 1e-4);
        }
        if name == "electric_transverse" {
            assert!(
                charge_a.abs() < 1e-8,
                "transverse polarization without net interatomic charge flow"
            );
        }
        // A uniform scalar potential is a gauge shift, with zero density response.
        let shifted = vec![&probe[0] + &(calc.overlap().unwrap() * 0.37)];
        let shifted = frame.solve_probe(&shifted, &[0]).unwrap();
        assert!(shifted.density_derivative[0]
            .iter()
            .zip(&response.density_derivative[0])
            .all(|(a, b)| (a - b).abs() < 1e-10));
    }
    assert_eq!(calc.state().unwrap().unwrap().density, native.density);
}

#[test]
fn mixed_spin_hessian_and_invalid_inputs() {
    let opts = controls();
    let calc = setup(false, true, &opts);
    let state = calc.state().unwrap().unwrap();
    assert_eq!(state.nspin, 2);
    let modes = NativeOrbitalResponse::all_modes(state).unwrap();
    let r = NativeOrbitalResponse::prepare(
        &calc,
        &opts,
        state,
        modes.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let m = modes.len();
    let mut mixed = 0.0_f64;
    for (i, a) in modes.iter().enumerate() {
        for (j, b) in modes.iter().enumerate() {
            if a.spin != b.spin {
                mixed = mixed.max(r.hessian()[i * m + j].abs());
            }
        }
    }
    assert!(mixed > 1e-4, "coupled alpha/beta Coulomb/XC response");
    let mut x: Vec<_> = (0..m).map(|i| ((i + 1) as f64).cos()).collect();
    let nx = norm(&x);
    for v in &mut x {
        *v /= nx;
    }
    let predicted: f64 = r
        .hessian()
        .chunks_exact(m)
        .zip(&x)
        .map(|(row, a)| a * row.iter().zip(&x).map(|(b, c)| b * c).sum::<f64>())
        .sum();
    let e0 = r
        .model()
        .energy_gradient(&vec![0.; m], &mut vec![0.; m])
        .unwrap();
    let mut curves = Vec::new();
    for h in [3e-3, 1.5e-3] {
        let plus: Vec<_> = x.iter().map(|v| v * h).collect();
        let minus: Vec<_> = x.iter().map(|v| -v * h).collect();
        curves.push((r.trial(&plus).unwrap().1 + r.trial(&minus).unwrap().1 - 2. * e0) / (h * h));
    }
    let error = ((4. * curves[1] - curves[0]) / 3. - predicted).abs();
    println!("MIXED_SPIN_CURVATURE coupling={mixed:e} error={error:e}");
    assert!(error < 3e-6);
    let mut duplicate = modes.clone();
    duplicate.push(modes[0]);
    assert!(NativeOrbitalResponse::prepare(
        &calc,
        &opts,
        state,
        duplicate,
        None,
        Default::default()
    )
    .is_err());
    let mut bad = state.clone();
    bad.coeff[0][[0, 0]] += 0.05;
    assert!(NativeOrbitalResponse::prepare(
        &calc,
        &opts,
        &bad,
        modes.clone(),
        None,
        Default::default()
    )
    .is_err());
    bad = state.clone();
    bad.kt = 1e-3;
    assert!(NativeOrbitalResponse::all_modes(&bad).is_err());
    bad = state.clone();
    bad.focc[0][0] = 0.;
    bad.focc[1][1] = 1.;
    bad.update_density();
    let changed = NativeOrbitalResponse::all_modes(&bad).unwrap();
    assert!(
        NativeOrbitalResponse::prepare(&calc, &opts, &bad, changed, None, Default::default())
            .is_err(),
        "same total electron number cannot hide changed alpha/beta populations"
    );
    let accuracy = NativeResponseAccuracy {
        max_modes: 1,
        ..Default::default()
    };
    assert!(
        NativeOrbitalResponse::prepare(&calc, &opts, state, modes.clone(), None, accuracy).is_err()
    );
    assert!(r.density_tangent(&vec![f64::NAN; m]).is_err());
    assert!(r.trial(&[]).is_err());
    assert!(r.probe_gradient(&[]).is_err());
    let unresolved = NativeResponseAccuracy {
        density_step: 1e-2,
        tolerance: 1e-12,
        ..Default::default()
    };
    assert!(
        NativeOrbitalResponse::prepare(&calc, &opts, state, modes, None, unresolved).is_err(),
        "a failed finite-difference accuracy gate must remain an explicit error"
    );
    let mut potential = vec![Array2::zeros(calc.overlap().unwrap().dim()); 2];
    potential[0][[0, 0]] = f64::NAN;
    assert!(r.probe_gradient(&potential).is_err());
}
