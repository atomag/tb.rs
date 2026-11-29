//! CPU acceptance for the explicitly geometry-matched response functional.
use mctc::{Element, Structure};
use nalgebra::Point3;
use serde_json::json;
use tb::xtb::wgxtb::geometry_matching::GeometryMatchedWgxtb;
use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;
const ORBITAL_TOL: f64 = 2e-8;

fn options() -> ScfOptions {
    ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..Default::default()
    }
}

fn native_model(s: &Structure) -> Gxtb {
    if s.num_unpaired > 0 {
        Gxtb::default().with_spin_polarization()
    } else {
        Gxtb::default()
    }
}

fn matched(s: Structure) -> Outcome<GeometryMatchedWgxtb> {
    let model = GeometryMatchedWgxtb::prepare(s, options(), &[1.0], 0, ORBITAL_TOL, 160)?;
    Ok(if std::env::var_os("WGXTB_TRACE").is_some() {
        model.with_progress_callback(tb::xtb::wgxtb::WgxtbProgressCallback::new(|p| {
            eprintln!("MATCHED_PROGRESS {p:?}")
        }))
    } else {
        model
    })
}

fn ch3() -> Outcome<Structure> {
    let mut s = Structure::new(
        vec![Element::Carbon, Element::H, Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.04, 0.0, 0.0),
            Point3::new(-1.02, 1.7667, 0.0),
            Point3::new(-1.02, -1.7667, 0.0),
        ],
    )?;
    s.num_unpaired = 1;
    Ok(s)
}

fn check_geometry_and_field(s: Structure, axis: usize) -> Outcome<()> {
    let opts = options();
    let mut native = native_model(&s).prepare(s.clone())?;
    let native_energy = native.energy(&opts)?;
    assert!(native_energy.convergence.converged);
    let native_gradient = native.gradient(&opts)?.gradient;
    assert!(
        native_gradient.iter().any(|v| v.abs() > 1e-6),
        "the force comparison requires a nonstationary geometry"
    );

    let mut model = matched(s.clone())?;
    let (core_before, core_after) = model.core_coupling_diagnostic();
    assert!(
        core_before > 1e-6,
        "core subtraction test requires a nonzero source block"
    );
    assert!(core_after < 1e-10 * (1.0 + core_before));
    let zero = model.energy_and_dipole([0.0; 3])?;
    assert!(zero.external_population.is_finite() && zero.external_population >= 0.0);
    assert!((zero.energy_hartree - native_energy.total).abs() < 1e-10);
    assert!(zero.orbital_residual <= ORBITAL_TOL);
    let gradient = model.zero_field_gradient()?;
    assert_eq!(gradient.dim(), native_gradient.dim());
    let force_error = gradient
        .iter()
        .zip(native_gradient.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        force_error < 1e-10,
        "zero-field gradient error {force_error:e}"
    );

    for h in [2e-4, 1e-4] {
        let mut f = [0.0; 3];
        f[axis] = h;
        let plus = model.energy_and_dipole(f)?;
        f[axis] = -h;
        let minus = model.energy_and_dipole(f)?;
        assert!(plus.orbital_residual <= ORBITAL_TOL);
        assert!(minus.orbital_residual <= ORBITAL_TOL);
    }
    let restored = model.energy_and_dipole([0.0; 3])?;
    assert!((restored.energy_hartree - native_energy.total).abs() < 1e-10);
    Ok(())
}

#[test]
fn h2_geometry_matching_preserves_native_energy_and_gradient() -> Outcome<()> {
    check_geometry_and_field(
        Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.6)],
        )?,
        2,
    )
}

#[test]
fn ch3_geometry_matching_preserves_native_energy_and_gradient() -> Outcome<()> {
    check_geometry_and_field(ch3()?, 2)
}

#[test]
fn translated_water_geometry_matching_has_nonzero_dipole() -> Outcome<()> {
    // Bent, displaced from equilibrium, and translated in all three directions.
    // The z-directed permanent dipole makes the linear field term observable.
    let structure = Structure::new(
        vec![Element::Oxygen, Element::H, Element::H],
        vec![
            Point3::new(1.25, -0.75, 0.60),
            Point3::new(2.78, -0.75, 1.74),
            Point3::new(-0.15, -0.45, 1.87),
        ],
    )?;
    let mut model = matched(structure.clone())?;
    let point = model.energy_and_dipole([0.0; 3])?;
    assert!(
        point.dipole_au[2].abs() > 0.05,
        "polar fixture must have a nonzero z dipole: {:?}",
        point.dipole_au
    );
    println!(
        "MATCHED_POLAR_FIXTURE {}",
        json!({"dipole_au":point.dipole_au,"axis":2})
    );
    check_geometry_and_field(structure, 2)
}
