//! Initial wgxtb closed-shell fixed-chart response contracts; no nuclear CP
//! derivative or corrected-energy stationarity is claimed by these tests.
use mctc::io::{Element, Structure};
use tb::xtb::wgxtb::{MatchedExternalWb97mV, Wb97mVExternalSpace};
use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

fn molecule() -> Structure {
    // Deliberately break exact NH3 degeneracies for the chart-local CC selection
    // test. The separate NH3 inversion gate retains its symmetric geometry.
    Structure::new(
        vec![Element::N, Element::H, Element::H, Element::H],
        vec![
            [0., 0., 0.2].into(),
            [1.8, 0., 0.017].into(),
            [-0.887, 1.5588457268, 0.].into(),
            [-0.9, -1.5588457268, 0.].into(),
        ],
    )
    .unwrap()
}
fn options() -> ScfOptions {
    ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        electronic_temperature: ElectronicTemperature::Explicit(0.),
        ..Default::default()
    }
}
#[test]
fn core_only_session_matches_coupled_scalar_and_density() -> Outcome<()> {
    let opts = options();
    let mut native = Gxtb::default().prepare(molecule())?;
    assert!(native.energy(&opts)?.convergence.converged);
    let space = Wb97mVExternalSpace::from_native(&native, &[1.], 0)?;
    let anchor = native.state()?.ok_or("missing native state")?;
    let matched = MatchedExternalWb97mV::prepare_from_space(&native, &opts, anchor, &space)?;
    let (x, core, _) = matched.minimize_coupled(&vec![0.; matched.dimension()], None, 1e-7, 120)?;
    let corrected = matched.evaluate_corrected(&x)?;
    assert!((core.energy_hartree - corrected.energy_hartree).abs() > 1e-4);
    let model = tb::WgxtbModel::new().with_core_only().with_orbital_convergence(1e-7, 120);
    let mut calc = model.prepare(molecule())?;
    assert_eq!(calc.method_name(), "wgxtb-core");
    let energy = calc.energy(&opts)?;
    assert!(energy.convergence.converged);
    assert!(calc.convergence_diagnostics().unwrap().full_core_stationary());
    assert!((energy.total - core.energy_hartree).abs() < 1e-10);
    let density = calc.corrected_density().ok_or("missing core density")?;
    let max_error = density.iter().zip(core.density.iter())
        .fold(0.0_f64, |err, (&a, &b)| err.max((a-b).abs()));
    assert!(max_error < 1e-9, "core density discrepancy {max_error:e}");
    assert!(calc.gradient(&opts).is_err());
    assert!(calc.polarizability(&opts).is_err());
    assert!(calc.enlarged_state().is_none());
    let mut field_opts = opts.clone();
    field_opts.external_electric_field = Some([0.0, 0.0, 0.001]);
    assert!(calc.energy(&field_opts).is_err());
    let mut thermal_opts = opts.clone();
    thermal_opts.electronic_temperature = ElectronicTemperature::Explicit(300.0);
    assert!(calc.energy(&thermal_opts).is_err());
    assert_eq!(calc.energy(&opts)?.total, energy.total);
    let mut unconverged = model.with_orbital_convergence(1e-12, 0).prepare(molecule())?;
    assert!(unconverged.energy(&opts).is_err());
    assert!(unconverged.corrected_density().is_none());
    Ok(())
}

fn applied_restricted_cc_components(
    cc: &tb::xtb::wgxtb::RccsdResult,
    eris: &tb::xtb::wgxtb::RccsdEris,
    retained_virtuals: usize,
) -> [f64; 4] {
    // Independent diagnostic contraction of the single-fragment model terms.
    // Production scalar owner: evaluate_subspace_ccsd_t_with_frame.
    let mut retained = 0.0;
    let mut retained_mp2 = 0.0;
    let mut diagonal_pair = 0.0;
    for i in 0..eris.nocc {
        for j in 0..eris.nocc {
            for a in 0..retained_virtuals {
                for b in 0..retained_virtuals {
                    let g = 2.0 * eris.ovov[[i, a, j, b]] - eris.ovov[[i, b, j, a]];
                    let pair = (cc.amplitudes.t2[[i, j, a, b]]
                        + cc.amplitudes.t1[[i, a]] * cc.amplitudes.t1[[j, b]]) * g;
                    retained += pair;
                    let gap = eris.mo_energy[i] + eris.mo_energy[j]
                        - eris.mo_energy[eris.nocc + a] - eris.mo_energy[eris.nocc + b];
                    retained_mp2 += eris.ovov[[i, a, j, b]] * g / gap;
                    if i == j && a == b {
                        diagonal_pair += (cc.amplitudes.t2[[i, i, a, a]].abs() - 0.095)
                            .max(0.0) * pair;
                    }
                }
            }
        }
    }
    let retained_higher_order = retained - retained_mp2;
    [
        0.25 * retained_higher_order,
        0.50 * (cc.e_corr - cc.e_mp2 - retained_higher_order),
        0.50 * cc.e_t.unwrap_or(0.0),
        0.0 * diagonal_pair,
    ]
}

#[test]
fn closed_shell_point_preserves_the_corrected_scalar_and_exposes_its_branch() -> Outcome<()> {
    let options = options();
    let structure = molecule();
    let mut native = Gxtb::default().prepare(structure.clone())?;
    let energy = native.energy(&options)?;
    assert!(energy.convergence.converged);
    let state = native.state()?.ok_or("missing native state")?;
    let pointer = state.density[0].as_ptr();
    let snapshot = format!("{state:?}");
    let space = Wb97mVExternalSpace::from_native(&native, &[1.], 0)?;
    let matched = MatchedExternalWb97mV::prepare_from_space(&native, &options, state, &space)?;
    let (x, corrected, _) = matched.minimize(&vec![0.; matched.dimension()], None, 1e-7, 120)?;
    let point = matched.closed_shell_response_point(&x)?;
    point.require_orbital_stationarity(1e-7)?;
    assert!((point.total_energy_hartree - corrected.energy_hartree).abs() < 1e-12);
    assert!(
        (point.total_energy_hartree
            - point.variational_energy_hartree
            - point.correction_energy_hartree)
            .abs()
            < 1e-12
    );
    assert!(
        point.correction_energy_hartree.abs() > 1e-4,
        "CC contribution was silently omitted"
    );
    assert!(point.ccsd_cycles > 0 && point.ccsd_amplitude_change_norm.is_finite());
    assert!(
        !point.active_space.occupied.is_empty() && !point.active_space.external_virtual.is_empty()
    );
    point.require_same_active_space(&point)?;
    let bare = matched.evaluate(&x, None)?;
    assert_eq!(point.variational_orbital_gradient, bare.gradient);

    // Verify that the correction actually has orbital-coordinate derivatives;
    // an orbital-stationary bare point cannot stand in for its total adjoint.
    let p = matched.retained_dimension();
    let nq = matched.external_dimension() / point.active_space.occupied.len();
    let largest = x
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap()
        .0;
    let mut correction_gradient_max = 0.0_f64;
    let mut qualified_directions = 0;
    for index in [0, p / 2, p, largest, matched.dimension() - 1] {
        let step = 1e-4;
        let mut plus = x.clone();
        let mut minus = x.clone();
        plus[index] += step;
        minus[index] -= step;
        let ep = matched.closed_shell_response_point(&plus)?;
        let em = matched.closed_shell_response_point(&minus)?;
        if ep.require_same_active_space(&point).is_ok()
            && em.require_same_active_space(&point).is_ok()
        {
            qualified_directions += 1;
            correction_gradient_max = correction_gradient_max.max(
                ((ep.correction_energy_hartree - em.correction_energy_hartree) / (2. * step)).abs(),
            );
            let bare_fd =
                (ep.variational_energy_hartree - em.variational_energy_hartree) / (2. * step);
            assert!((bare_fd - point.variational_orbital_gradient[index]).abs() < 3e-5);
        }
    }
    assert!(
        qualified_directions >= 2,
        "insufficient unchanged-branch perturbations"
    );
    assert!(
        correction_gradient_max > 1e-5,
        "vacuous nonstationary energy correction"
    );

    let omitted = (0..nq)
        .find(|a| !point.active_space.external_virtual.contains(a))
        .ok_or("test needs a capped external CC space")?;
    let mut different = x.clone();
    different[p + omitted] += 0.15;
    let changed = matched.closed_shell_response_point(&different)?;
    assert!(
        changed.require_same_active_space(&point).is_err(),
        "active-space crossing was accepted"
    );
    assert!(changed.require_orbital_stationarity(1e-7).is_err());
    assert!(point.require_orbital_stationarity(0.).is_err());
    assert!(point.require_orbital_stationarity(f64::NAN).is_err());
    assert!(matched
        .closed_shell_response_point(&x[..x.len() - 1])
        .is_err());
    assert_eq!(native.structure(), &structure);
    assert_eq!(native.state()?.unwrap().density[0].as_ptr(), pointer);
    assert_eq!(format!("{:?}", native.state()?.unwrap()), snapshot);
    println!("WGXTB_RESPONSE_POINT orbital_residual={:e} correction_hartree={:e} correction_gradient_max={correction_gradient_max:e} cc_cycles={} selection_margin={:?} unchanged_branch_directions={qualified_directions}",point.orbital_residual_norm,point.correction_energy_hartree,point.ccsd_cycles,point.external_selection_margin);
    Ok(())
}

#[test]
fn response_point_rejects_open_shell_scope() -> Outcome<()> {
    let options = options();
    let mut structure = Structure::new(
        vec![Element::O, Element::H],
        vec![[0., 0., 0.].into(), [0., 0., 1.85].into()],
    )?;
    structure.num_unpaired = 1;
    let mut native = Gxtb::default()
        .with_spin_polarization()
        .prepare(structure)?;
    assert!(native.energy(&options)?.convergence.converged);
    let state = native.state()?.ok_or("missing state")?;
    let space = Wb97mVExternalSpace::from_native(&native, &[1.], 0)?;
    let matched = MatchedExternalWb97mV::prepare_from_space(&native, &options, state, &space)?;
    let error = matched
        .closed_shell_response_point(&vec![0.; matched.dimension()])
        .unwrap_err();
    assert!(error.to_string().contains("restricted molecule"), "{error}");
    Ok(())
}


#[test]
fn core_relaxation_and_field_response_have_explicit_scalar_owners() -> Outcome<()> {
    let options = options();
    let mut native = Gxtb::default().prepare(molecule())?;
    let native_energy = native.energy(&options)?;
    assert!(native_energy.convergence.converged);
    let state = native.state()?.ok_or("missing native state")?;
    let space = Wb97mVExternalSpace::from_native(&native, &[1.], 0)?;
    let matched = MatchedExternalWb97mV::prepare_from_space(&native, &options, state, &space)?;
    let zero = vec![0.; matched.dimension()];
    let norm = |values: &[f64]| values.iter().fold(0.0_f64, |n, &v| n.hypot(v));
    let p = matched.retained_dimension();

    let started = std::time::Instant::now();
    let (external_x, external, external_iterations) =
        matched.minimize_external(&zero, None, 1e-7, 120)?;
    let external_seconds = started.elapsed().as_secs_f64();
    assert_eq!(&external_x[..p], &zero[..p]);
    assert!(norm(&external.gradient[p..]) < 1e-7);
    assert!(external.energy_hartree < native_energy.total - 1e-4);

    let started = std::time::Instant::now();
    let (coupled_x, coupled, coupled_iterations) =
        matched.minimize_coupled(&zero, None, 1e-7, 120)?;
    let coupled_seconds = started.elapsed().as_secs_f64();
    assert!(norm(&coupled.gradient) < 1e-7);
    assert!(coupled.energy_hartree <= external.energy_hartree + 1e-10);
    assert!(norm(&coupled_x[..p]) > 1e-6, "retained relaxation was vacuous");
    for (x, result) in [(&external_x, &external), (&coupled_x, &coupled)] {
        let direct = matched.evaluate(x, None)?;
        assert!((result.energy_hartree - direct.energy_hartree).abs() < 1e-12);
        assert!((result.energy_hartree
            - result.native_energy_hartree
            - result.external_increment_hartree
            - result.probe_energy_hartree).abs() < 1e-12);
    }

    let started = std::time::Instant::now();
    let corrected_external = matched.evaluate_corrected(&external_x)?;
    let external_cc_seconds = started.elapsed().as_secs_f64();
    let retained_virtuals = (state.density[0].nrows() - state.nel[0] as usize).min(8);
    let (external_cc, external_eris, _) = matched.evaluate_ccsd_t_at(&external_x)?;
    let external_components =
        applied_restricted_cc_components(&external_cc, &external_eris, retained_virtuals);
    let started = std::time::Instant::now();
    let corrected_coupled = matched.evaluate_corrected(&coupled_x)?;
    let coupled_cc_seconds = started.elapsed().as_secs_f64();
    assert!((corrected_coupled.energy_hartree - coupled.energy_hartree).abs() > 1e-4);
    assert_eq!(corrected_coupled.gradient, coupled.gradient);
    let (cc, eris, _) = matched.evaluate_ccsd_t_at(&coupled_x)?;
    let coupled_components = applied_restricted_cc_components(&cc, &eris, retained_virtuals);
    for (components, applied) in [
        (&external_components, corrected_external.energy_hartree - external.energy_hartree),
        (&coupled_components, corrected_coupled.energy_hartree - coupled.energy_hartree),
    ] {
        assert!((components.iter().sum::<f64>() - applied).abs() < 1e-12,
            "CC component diagnostic differs from the applied scalar");
    }

    // The core density is the derivative with respect to a one-electron probe.
    // Reoptimizing both orbital blocks tests the stationary scalar, including
    // the retained-space response that external-only relaxation omits.
    let step = 2e-4;
    let probe = &space.dipoles[2];
    let expected: f64 = coupled.density.iter().zip(probe).map(|(p, v)| p * v).sum();
    let mut energies = [0.; 2];
    for (index, sign) in [1., -1.].into_iter().enumerate() {
        let potential = probe.mapv(|v| sign * step * v);
        let (_, point, _) =
            matched.minimize_coupled(&coupled_x, Some(&potential), 1e-7, 120)?;
        energies[index] = point.energy_hartree;
    }
    let field_derivative = (energies[0] - energies[1]) / (2. * step);
    let field_error = (field_derivative - expected).abs();
    assert!(field_error < 1e-5, "core field derivative error {field_error:e}");

    println!("WGXTB_CORE_ABLATION {}", serde_json::json!({
        "native_energy": native_energy.total,
        "external_core_energy": external.energy_hartree,
        "coupled_core_energy": coupled.energy_hartree,
        "external_corrected_energy": corrected_external.energy_hartree,
        "coupled_corrected_energy": corrected_coupled.energy_hartree,
        "external_cc_increment": corrected_external.energy_hartree - external.energy_hartree,
        "coupled_cc_increment": corrected_coupled.energy_hartree - coupled.energy_hartree,
        "raw_mp2": cc.e_mp2, "raw_ccsd": cc.e_corr, "raw_triples": cc.e_t,
        "external_applied_cc": {
            "retained_higher_order": external_components[0],
            "external_higher_order": external_components[1],
            "triples": external_components[2], "diagonal_pair": external_components[3]
        },
        "coupled_applied_cc": {
            "retained_higher_order": coupled_components[0],
            "external_higher_order": coupled_components[1],
            "triples": coupled_components[2], "diagonal_pair": coupled_components[3]
        },
        "external_residual": norm(&external.gradient[p..]),
        "external_retained_residual": norm(&external.gradient[..p]),
        "coupled_residual": norm(&coupled.gradient),
        "external_iterations": external_iterations, "coupled_iterations": coupled_iterations,
        "external_seconds": external_seconds, "coupled_seconds": coupled_seconds,
        "external_cc_seconds": external_cc_seconds, "coupled_cc_seconds": coupled_cc_seconds,
        "core_field_derivative_error": field_error
    }));
    Ok(())
}

#[test]
fn gradient_result_preserves_the_reported_corrected_scalar() -> Outcome<()> {
    let options = options();
    let structure = Structure::new(
        vec![Element::H, Element::H],
        vec![[0., 0., 0.].into(), [0., 0., 1.45].into()],
    )?;
    let mut native = Gxtb::default().prepare(structure)?;
    assert!(native.energy(&options)?.convergence.converged);
    let state = native.state()?.ok_or("missing native state")?;
    let space = Wb97mVExternalSpace::from_native(&native, &[1.], 0)?;
    let matched = MatchedExternalWb97mV::prepare_from_space(&native, &options, state, &space)?;
    let (x, corrected, _) = matched.minimize(&vec![0.; matched.dimension()], None, 1e-7, 120)?;
    let core = matched.evaluate(&x, None)?;
    assert!((corrected.energy_hartree - core.energy_hartree).abs() > 1e-5);
    let gradient = matched.nuclear_gradient_and_stress(&x)?;
    assert!((gradient.energy.total - corrected.energy_hartree).abs() < 1e-12);
    assert!((gradient.energy.pre_scf - corrected.native_energy_hartree).abs() < 1e-12);
    assert!(gradient.gradient.iter().all(|value| value.is_finite()));
    println!("WGXTB_GRADIENT_SCALAR correction={:e} scalar_error={:e}",
        corrected.energy_hartree - core.energy_hartree,
        gradient.energy.total - corrected.energy_hartree);
    Ok(())
}

#[test]
fn explicit_core_solvers_reject_an_unconverged_zero_iteration_budget() -> Outcome<()> {
    let options = options();
    let mut native = Gxtb::default().prepare(molecule())?;
    assert!(native.energy(&options)?.convergence.converged);
    let state = native.state()?.ok_or("missing native state")?;
    let space = Wb97mVExternalSpace::from_native(&native, &[1.], 0)?;
    let matched = MatchedExternalWb97mV::prepare_from_space(&native, &options, state, &space)?;
    let zero = vec![0.; matched.dimension()];
    let gradient = matched.evaluate(&zero, None)?.gradient;
    let external_norm = gradient[matched.retained_dimension()..]
        .iter().fold(0.0_f64, |norm, &value| norm.hypot(value));
    assert!(external_norm > 1e-3, "stationary starting point would make this test vacuous");
    let external = matched.minimize_external(&zero, None, 1e-4, 0).unwrap_err();
    let coupled = matched.minimize_coupled(&zero, None, 1e-4, 0).unwrap_err();
    assert!(external.to_string().contains("residual"), "{external}");
    assert!(coupled.to_string().contains("residual"), "{coupled}");
    Ok(())
}
