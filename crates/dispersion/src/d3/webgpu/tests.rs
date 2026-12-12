use super::*;

#[test]
fn wgsl_graph_validates_without_optional_capabilities() {
    let module =
        naga::front::wgsl::parse_str(WGSL).unwrap_or_else(|e| panic!("{}", e.emit_to_string(WGSL)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 5);
    assert_eq!(std::mem::size_of::<Config>(), 80);
    assert_eq!(std::mem::size_of::<Atom>(), 64);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn molecular_and_periodic_bj_match_cpu() {
    use crate::d3::D3Dispersion;
    use mctc::io::{Element, Lattice};
    use nalgebra::{Matrix3, Point3};

    let context = pollster::block_on(GpuD3Context::request()).unwrap();
    let molecule = Structure::new(
        vec![Element::Carbon, Element::Oxygen, Element::Nitrogen],
        vec![
            Point3::origin(),
            Point3::new(3.2, 0.1, 0.0),
            Point3::new(-1.1, 3.0, 0.4),
        ],
    )
    .unwrap();
    let cell = molecule.clone().with_lattice(
        Lattice::new(Matrix3::identity() * 9.0),
        PeriodicBoundary::Bulk,
    );
    let cutoff = D3Cutoff::new(10.0, 12.0, 8.0);
    for structure in [&molecule, &cell] {
        let reference = D3Dispersion::pbe_bj(structure)
            .unwrap()
            .with_cutoff(cutoff)
            .unwrap();
        let (energy, gradient, sigma) = reference.energy_gradient_sigma(structure).unwrap();
        let result = if structure.periodic == PeriodicBoundary::None {
            let gpu = GpuD3::new(context.clone(), structure, D3Parameters::PBE_BJ, cutoff).unwrap();
            gpu.submit();
            gpu.readback().unwrap()
        } else {
            let gpu = pollster::block_on(GpuPeriodicD3::new(
                context.clone(),
                structure,
                D3Parameters::PBE_BJ,
                cutoff,
            ))
            .unwrap();
            gpu.submit();
            gpu.readback().unwrap()
        };
        assert_ne!(result.three_body_energy, 0.0);
        let check = |actual: f32, expected: f64| {
            assert!(
                (f64::from(actual) - expected).abs() < 1e-7,
                "{:?}: {actual} differs from {expected}",
                structure.periodic
            );
        };
        check(result.energy, energy);
        for ((i, j), &value) in gradient.indexed_iter() {
            check(result.gradient[i][j], value);
        }
        for ((i, j), &value) in sigma.indexed_iter() {
            check(result.sigma[i][j], value);
        }
    }
}
