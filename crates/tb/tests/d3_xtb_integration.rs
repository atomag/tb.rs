use dispersion::d3::{D3Dispersion, D3Parameters};
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::container::ContainerCache;
use tb::disp::{DispersionCorrection, DispersionKind};
use tb::xtb::ScfOptions;
use tb::xtb::XtbCalculation;
use tb::xtb::{Gfn2, Gxtb, StateReuse};

fn water() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap()
}

#[test]
fn gxtb_none_and_d3_remove_native_scf_dispersion_after_replacement() {
    let options = ScfOptions {
        energy_tolerance: 1e-11,
        density_tolerance: 1e-9,
        max_iter: 250,
        ..ScfOptions::default()
    };
    let mut structure = water();
    let mut none = Gxtb::default()
        .without_dispersion()
        .prepare(structure.clone())
        .unwrap();
    let mut d3 = Gxtb::default()
        .with_d3(D3Parameters::PBE_BJ)
        .prepare(structure.clone())
        .unwrap();
    for replaced in [false, true] {
        if replaced {
            structure.positions[1].x += 0.03;
            none.replace_structure(structure.clone(), StateReuse::Reset)
                .unwrap();
            d3.replace_structure(structure.clone(), StateReuse::Reset)
                .unwrap();
        }
        let a = none.gradient(&options).unwrap();
        let b = d3.gradient(&options).unwrap();
        let native = Gxtb::default()
            .prepare(structure.clone())
            .unwrap()
            .gradient(&options)
            .unwrap();
        assert!(a.energy.convergence.converged);
        assert!(b.energy.convergence.converged);
        assert!(native.energy.convergence.converged);
        // D3 is charge-independent and changes only the pre-SCF correction.
        // The nonzero native difference excludes both ablations silently
        // retaining the same default revD4 electronic owner.
        assert!((a.energy.electronic - b.energy.electronic).abs() < 1e-10);
        assert!((native.energy.electronic - a.energy.electronic).abs() > 1e-8);
        assert!((a.energy.pre_scf - b.energy.pre_scf).abs() > 1e-8);
        if replaced {
            for (method, actual) in [
                (Gxtb::default().without_dispersion(), a),
                (Gxtb::default().with_d3(D3Parameters::PBE_BJ), b),
            ] {
                let fresh = method
                    .prepare(structure.clone())
                    .unwrap()
                    .gradient(&options)
                    .unwrap();
                assert!(fresh.energy.convergence.converged);
                assert!((actual.energy.total - fresh.energy.total).abs() < 1e-12);
                for (x, y) in actual.gradient.iter().zip(fresh.gradient.iter()) {
                    assert!((x - y).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn independent_d3_owner_and_full_gfn2_and_gxtb_single_points() {
    // The closed dispersion owner reproduces the direct D3 library as a
    // non-SCF correction.
    let molecule = Structure::new(
        vec![Element::Carbon, Element::Oxygen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.3, 0.2, 0.0),
            Point3::new(-0.4, 1.8, 0.5),
        ],
    )
    .unwrap();
    let direct = D3Dispersion::pbe_bj(&molecule).unwrap();
    let direct_energy = direct.energy(&molecule).unwrap();
    let owner = DispersionCorrection::from(direct);
    let mut cache = ContainerCache::new();
    assert_eq!(owner.kind(), DispersionKind::D3);
    assert!(owner.scf_d4().is_none());
    owner.update(&molecule, &mut cache).unwrap();
    let (energy, energies, gradient, sigma) =
        owner.non_scf_full_atomwise(&molecule, &mut cache).unwrap();
    let scale = direct_energy.abs().max(f64::MIN_POSITIVE);
    assert!((energy - direct_energy).abs() <= 1.0e-14 * scale);
    assert_eq!(energies.len(), molecule.natoms);
    assert!((energies.sum() - energy).abs() <= 1.0e-14 * scale);
    assert_eq!(gradient.dim(), (molecule.natoms, 3));
    assert!(gradient.iter().all(|value| value.is_finite()));
    assert_eq!(sigma.dim(), (3, 3));
    assert!(sigma.iter().all(|value| value.is_finite()));

    // Public builders select the independent D3 owner and run full gradients.
    let structure = water();
    let gfn2 = Gfn2::default()
        .with_d3(D3Parameters::PBE_BJ)
        .prepare(structure.clone())
        .unwrap();
    assert_eq!(gfn2.dispersion_kind(), DispersionKind::D3);
    let gxtb = Gxtb::default()
        .with_d3(D3Parameters::PBE_BJ)
        .prepare(structure.clone())
        .unwrap();
    assert_eq!(gxtb.dispersion_kind(), DispersionKind::D3);
    let calculations = [
        ("GFN2-xTB", XtbCalculation::Gfn2(gfn2)),
        ("g-xTB", XtbCalculation::Gxtb(gxtb)),
    ];

    for (label, mut calculation) in calculations {
        let result = calculation
            .gradient(&ScfOptions::default())
            .unwrap_or_else(|error| panic!("{label}+D3 gradient failed: {error}"));
        assert!(
            result.energy.convergence.converged,
            "{label}+D3 failed to converge"
        );
        assert!(result.energy.total.is_finite());
        assert!(result.energy.pre_scf.is_finite());
        assert!(result.energy.electronic.is_finite());
        assert!(result.gradient.iter().all(|value| value.is_finite()));
        let stress = result.stress.expect("requested virial/stress tensor");
        assert!(stress.iter().all(|value| value.is_finite()));
    }
}
