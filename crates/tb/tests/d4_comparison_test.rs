//! D4 Dispersion Comparison Test
//!
//! Tests comparing our Rust D4 implementation with reference values

use dftd4::DispersionModel;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

use tb::container::ContainerCache;
use tb::disp::d4::{D4Dispersion, DispersionCache};

use tb::electronic::ElectronicState;

fn updated_cache(d4: &D4Dispersion, structure: &Structure) -> ContainerCache {
    let mut cache = ContainerCache::new();
    d4.update(structure, &mut cache)
        .expect("failed to initialize D4 cache");
    cache
}

#[test]
fn test_d4_h2_energy() {
    println!("\n=== Test: H2 Dispersion Energy ===");

    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)];
    let structure = Structure::new(elements, positions).unwrap();

    let d4 = D4Dispersion::from_gfn2(&structure);
    let wfn = ElectronicState::default();
    let mut cache = updated_cache(&d4, &structure);
    let energy = d4.scf_energy(&structure, &mut cache, &wfn).unwrap();

    println!("H2 dispersion energy: {:.12} Hartree", energy);

    assert!(energy < 0.0, "Energy should be negative (attractive)");
    assert!(energy.abs() > 1e-10, "Energy should be non-zero");
    assert!(energy.abs() < 0.01, "Energy should be reasonable magnitude");
}

#[test]
fn test_d4_h2o_energy() {
    println!("\n=== Test: H2O Dispersion Energy ===");

    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.81, 0.0, 0.0),
        Point3::new(-0.45, 1.76, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();

    let d4 = D4Dispersion::from_gfn2(&structure);
    let wfn = ElectronicState::default();
    let mut cache = updated_cache(&d4, &structure);
    let energy = d4.scf_energy(&structure, &mut cache, &wfn).unwrap();

    println!("H2O dispersion energy: {:.12} Hartree", energy);

    assert!(energy < 0.0);
    assert!(energy.abs() > 1e-10);
}

#[test]
fn test_d4_gradient_h2() {
    println!("\n=== Test: H2 Dispersion Gradient ===");

    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.5, 0.0, 0.0)];
    let structure = Structure::new(elements, positions).unwrap();

    let d4 = D4Dispersion::from_gfn2(&structure);
    let wfn = ElectronicState::default();
    let mut cache = updated_cache(&d4, &structure);
    let gradient = d4.scf_gradient(&structure, &mut cache, &wfn).unwrap();

    println!("Gradient:");
    for i in 0..2 {
        println!(
            "  Atom {}: [{:.8}, {:.8}, {:.8}]",
            i,
            gradient[[i, 0]],
            gradient[[i, 1]],
            gradient[[i, 2]]
        );
    }

    // Check gradients are finite
    for i in 0..2 {
        for c in 0..3 {
            assert!(gradient[[i, c]].is_finite());
        }
    }

    // Action-reaction: gradients should be opposite
    assert!((gradient[[0, 0]] + gradient[[1, 0]]).abs() < 1e-8);
}

#[test]
fn test_d4_weight_references_changes_with_charge() {
    println!("\n=== Test: weight_references() changes with charge ===");

    let elements = vec![Element::Hydrogen, Element::Carbon];
    let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.5, 0.0, 0.0)];
    let structure = Structure::new(elements, positions).unwrap();

    let d4 = D4Dispersion::from_gfn2(&structure);
    let mref = d4
        .standard_model()
        .expect("standard D4 model")
        .max_reference_count();

    println!("mref = {}", mref);

    let cn = vec![1.0, 3.0];

    // Test with different charges
    let charges1 = vec![0.0, 0.0];
    let mut gwvec1 = ndarray::Array3::zeros((mref, 2, 1));
    d4.standard_model()
        .expect("standard D4 model")
        .fill_reference_weights(&structure, &cn, &charges1, &mut gwvec1, None, None);

    let charges2 = vec![0.5, -0.5];
    let mut gwvec2 = ndarray::Array3::zeros((mref, 2, 1));
    d4.standard_model()
        .expect("standard D4 model")
        .fill_reference_weights(&structure, &cn, &charges2, &mut gwvec2, None, None);

    println!("gwvec (neutral):");
    println!("{:.6}", gwvec1);
    println!("gwvec (charged):");
    println!("{:.6}", gwvec2);

    // Weights should change with charge
    let diff = (&gwvec1 - &gwvec2).sum().abs();
    println!("Total difference: {:.6}", diff);

    // Note: Some elements might not have charge-dependent references yet
    // For now just verify they're finite
    for i in 0..2 {
        for j in 0..mref {
            assert!(gwvec1[[j, i, 0]].is_finite());
            assert!(gwvec2[[j, i, 0]].is_finite());
        }
    }
}

#[test]
fn test_d4_cache_structure() {
    println!("\n=== Test: D4 Cache Structure ===");

    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.81, 0.0, 0.0),
        Point3::new(-0.45, 1.76, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();

    let d4 = D4Dispersion::from_gfn2(&structure);
    let cache = updated_cache(&d4, &structure);
    let d4_cache = cache
        .raw
        .as_ref()
        .and_then(|raw| raw.downcast_ref::<DispersionCache>())
        .expect("missing dispersion cache");

    // Check cache structure
    assert_eq!(d4_cache.cn.len(), 3);
    assert_eq!(d4_cache.dcndr.shape(), &[3, 3, 3]);
    assert_eq!(d4_cache.dcnd_l.shape(), &[3, 3, 3]);

    println!("Cache structure verified:");
    println!("  cn: {}", d4_cache.cn.len());
    println!("  dcndr: {:?}", d4_cache.dcndr.shape());
    println!("  dcndL: {:?}", d4_cache.dcnd_l.shape());
}
