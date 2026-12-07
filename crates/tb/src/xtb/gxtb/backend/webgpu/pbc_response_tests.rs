//! Analytical checks of the periodic response terms.
use super::*;

#[test]
#[ignore = "explicit periodic energy/Fock duality audit"]
fn periodic_response_duality_audit() {
    let structure = distorted_tio2();
    let mut options = ScfOptions::default();
    options.energy_tolerance = 1e-12;
    options.density_tolerance = 1e-10;
    let mut cpu = Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 2.5)
        .unwrap()
        .prepare(structure.clone())
        .unwrap();
    let analytic = cpu.gradient(&options).unwrap();
    assert!(analytic.energy.convergence.converged);
    let state = cpu.state().unwrap().unwrap().clone();
    let density = &state.density[0];
    let mut model = crate::xtb::gxtb::Model::from_gxtb_tables(&structure).unwrap();
    model.set_gamma_exchange_truncation(Some(
        gxtb::GammaExchangeTruncation::new(2.0, 2.5).unwrap(),
    ));
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let components = model
        .fixed_density_electronic_component_set_from_pre_scf_state(
            &structure,
            &prepared.acp_basis,
            &prepared.scf_integrals,
            &prepared.state,
            &prepared.one_electron,
            density.view(),
        )
        .unwrap();
    for (name, c) in [
        ("EHT", &components.eeht),
        ("H1", &components.eh1_static),
        ("ACP", &components.eacp),
        ("TB1", &components.e1),
        ("TB2", &components.e2),
        ("TB3", &components.e3),
        ("TB4", &components.e4),
        ("AES", &components.eaes),
        ("KFOCK", &components.ekfock),
    ] {
        let fock_trace = c.fock[0]
            .iter()
            .zip(density.iter())
            .map(|(f, p)| f * p)
            .sum::<f64>();
        assert!(c.energy.is_finite() && fock_trace.is_finite());
        eprintln!("PBC_COMPONENT_DENSITY name={name} energy={:e} fock_trace={fock_trace:e}", c.energy);
    }
}

#[test]
#[ignore = "explicit CPU analytical gradient convergence audit"]
fn periodic_response_convergence_audit() {
    let structure = distorted_tio2();
    let mut previous_g0z: Option<f64> = None;
    for (energy_threshold, density_threshold) in [(1e-10, 1e-8), (1e-12, 1e-10), (1e-13, 1e-11)] {
        let mut options = ScfOptions::default();
        options.energy_tolerance = energy_threshold;
        options.density_tolerance = density_threshold;
        let mut original = Gxtb::default()
            .with_gamma_exchange_truncation(2.0, 2.5)
            .unwrap()
            .prepare(structure.clone())
            .unwrap();
        let analytic = original.gradient(&options).unwrap();
        assert!(analytic.energy.convergence.converged);
        let g0z = analytic.gradient[[0, 2]];
        if let Some(prev) = previous_g0z {
            assert!((g0z - prev).abs() < 1e-6);
        }
        previous_g0z = Some(g0z);
        eprintln!(
            "PBC_ANALYTIC_CONVERGENCE energy_tol={energy_threshold:e} density_tol={density_threshold:e} analytic={g0z:e}"
        );
    }
}
