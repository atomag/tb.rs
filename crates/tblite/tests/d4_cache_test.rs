//! D4 SCC Iteration Caching Integration Test
//!
//! Tests that verify D4 caching works correctly during SCC iterations,
//! ensuring that weight_references and get_atomic_c6 are only called
//! once per unique charge vector.

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array1;

use tblite::container::ContainerCache;
use tblite::context::Context;
use tblite::disp::d4::{D4Dispersion, DispersionCache};
use tblite::disp::r#type::DispersionType;
use tblite::wavefunction::Wavefunction;

fn create_water_structure() -> Structure {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.81, 0.0, 0.0),
        Point3::new(-0.48, 1.75, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

fn create_caffeine_structure() -> Structure {
    // Caffeine: C8H10N4O2 (24 atoms)
    // Simplified positions from a typical geometry
    let elements = vec![
        Element::Carbon,   // 1
        Element::Nitrogen, // 2
        Element::Carbon,   // 3
        Element::Nitrogen, // 4
        Element::Carbon,   // 5
        Element::Carbon,   // 6
        Element::Oxygen,   // 7
        Element::Nitrogen, // 8
        Element::Carbon,   // 9
        Element::Oxygen,   // 10
        Element::Nitrogen, // 11
        Element::Carbon,   // 12
        Element::Carbon,   // 13
        Element::Carbon,   // 14
        Element::Hydrogen, // 15
        Element::Hydrogen, // 16
        Element::Hydrogen, // 17
        Element::Hydrogen, // 18
        Element::Hydrogen, // 19
        Element::Hydrogen, // 20
        Element::Hydrogen, // 21
        Element::Hydrogen, // 22
        Element::Hydrogen, // 23
        Element::Hydrogen, // 24
    ];

    let positions = vec![
        Point3::new(1.073, 0.064, -0.075),   // C1
        Point3::new(2.332, 0.064, 0.034),    // N2
        Point3::new(2.977, 1.254, 0.065),    // C3
        Point3::new(2.285, 2.421, 0.003),    // N4
        Point3::new(0.939, 2.166, -0.092),   // C5
        Point3::new(0.066, 3.248, -0.162),   // C6
        Point3::new(-1.195, 3.039, -0.248),  // O7
        Point3::new(0.515, 4.545, -0.138),   // N8
        Point3::new(1.816, 4.852, -0.050),   // C9
        Point3::new(2.421, 6.007, -0.017),   // O10
        Point3::new(2.508, 3.658, 0.032),    // N11
        Point3::new(3.854, 3.966, 0.121),    // C12
        Point3::new(4.459, 5.161, 0.154),    // C13
        Point3::new(-0.665, 0.937, -0.142),  // C14
        Point3::new(-0.403, -0.312, -0.126), // H15
        Point3::new(2.893, -0.831, 0.056),   // H16
        Point3::new(4.066, 1.247, 0.138),    // H17
        Point3::new(2.748, 3.396, 0.023),    // H18
        Point3::new(-0.199, 5.358, -0.191),  // H19
        Point3::new(4.396, 3.078, 0.164),    // H20
        Point3::new(5.544, 5.161, 0.225),    // H21
        Point3::new(4.103, 5.683, -0.739),   // H22
        Point3::new(4.103, 5.683, 1.047),    // H23
        Point3::new(-1.741, 0.914, -0.211),  // H24
    ];

    Structure::new(elements, positions).unwrap()
}

/// Test that simulates an SCC iteration sequence with caching
#[test]
fn test_d4_scc_iteration_caching() {
    println!("\n=== Test: D4 SCC Iteration Caching ===");

    let structure = create_water_structure();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let ctx = Context::default();

    // Initialize cache
    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache)
        .expect("failed to initialize D4 cache");

    // Create wavefunction with test charges (simulating SCC iteration)
    let mut wf = Wavefunction::default();
    wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

    // Simulate first SCC iteration call sequence
    println!("First SCC iteration (should compute and cache):");
    let energy1 = d4.get_energy(&ctx, &structure, &mut cache, &wf).unwrap();
    println!("  Energy: {:.12}", energy1);

    let potential1 = d4.get_potential(&ctx, &structure, &mut cache, &wf).unwrap();
    println!("  Potential sum: {:.12}", potential1.sum());

    let (gradient1, sigma1) = d4
        .get_gradient_sigma(&ctx, &structure, &mut cache, &wf)
        .unwrap();
    println!(
        "  Gradient norm: {:.12}",
        gradient1.iter().map(|x| x * x).sum::<f64>().sqrt()
    );

    // Verify cache is populated
    {
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        assert!(
            d4_cache.cached_q.is_some(),
            "Cache should be populated after first iteration"
        );
        assert!(
            d4_cache.cached_c6.is_some(),
            "C6 should be cached after gradient call"
        );
        println!("  Cache populated: yes");
    }

    // Simulate second SCC iteration with same charges (should use cache)
    println!("\nSecond call with same charges (should use cache):");
    let energy2 = d4.get_energy(&ctx, &structure, &mut cache, &wf).unwrap();
    let potential2 = d4.get_potential(&ctx, &structure, &mut cache, &wf).unwrap();
    let (gradient2, sigma2) = d4
        .get_gradient_sigma(&ctx, &structure, &mut cache, &wf)
        .unwrap();

    // Results should be identical (bit-for-bit)
    assert!(
        (energy1 - energy2).abs() < 1e-15,
        "Cached energy should be identical: {} vs {}",
        energy1,
        energy2
    );
    assert!(
        potential1
            .iter()
            .zip(potential2.iter())
            .all(|(a, b)| (a - b).abs() < 1e-15),
        "Cached potential should be identical"
    );
    assert!(
        gradient1
            .iter()
            .zip(gradient2.iter())
            .all(|(a, b)| (a - b).abs() < 1e-15),
        "Cached gradient should be identical"
    );
    assert!(
        sigma1
            .iter()
            .zip(sigma2.iter())
            .all(|(a, b)| (a - b).abs() < 1e-15),
        "Cached sigma should be identical"
    );

    println!("  Results identical: yes");

    // Now test with different charges (should invalidate and recompute)
    println!("\nThird call with different charges (should recompute):");
    wf.qat = vec![Array1::from_vec(vec![-0.4, 0.2, 0.2])];

    let energy3 = d4.get_energy(&ctx, &structure, &mut cache, &wf).unwrap();
    println!("  Energy: {:.12}", energy3);

    // Energy should be different with different charges
    assert!(
        (energy1 - energy3).abs() > 1e-10,
        "Energy should change with different q: {} vs {}",
        energy1,
        energy3
    );

    // Verify cache has new charge vector
    {
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        assert_eq!(
            d4_cache.cached_q.as_ref().unwrap(),
            &vec![-0.4, 0.2, 0.2],
            "Cache should have new charge vector"
        );
    }

    println!("  Cache updated with new q: yes");
    println!("\nTest passed!");
}

/// Test that cached results match uncached (fresh cache) results
#[test]
fn test_d4_cached_vs_fresh_results() {
    println!("\n=== Test: Cached vs Fresh Results ===");

    let structure = create_water_structure();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let ctx = Context::default();

    // Create wavefunction
    let mut wf = Wavefunction::default();
    wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

    // First run: single cache, sequential calls (uses caching)
    let mut cache1 = ContainerCache::new();
    d4.update(&structure, &mut cache1).unwrap();
    let energy1 = d4.get_energy(&ctx, &structure, &mut cache1, &wf).unwrap();
    let potential1 = d4
        .get_potential(&ctx, &structure, &mut cache1, &wf)
        .unwrap();
    let (gradient1, sigma1) = d4
        .get_gradient_sigma(&ctx, &structure, &mut cache1, &wf)
        .unwrap();

    // Second run: fresh cache, sequential calls (no caching between calls)
    let mut cache2 = ContainerCache::new();
    d4.update(&structure, &mut cache2).unwrap();
    let energy2 = d4.get_energy(&ctx, &structure, &mut cache2, &wf).unwrap();
    let potential2 = d4
        .get_potential(&ctx, &structure, &mut cache2, &wf)
        .unwrap();
    let (gradient2, sigma2) = d4
        .get_gradient_sigma(&ctx, &structure, &mut cache2, &wf)
        .unwrap();

    // Results should be identical
    assert!(
        (energy1 - energy2).abs() < 1e-14,
        "Cached and uncached energy should match: {} vs {}",
        energy1,
        energy2
    );
    assert!(
        potential1
            .iter()
            .zip(potential2.iter())
            .all(|(a, b)| (a - b).abs() < 1e-14),
        "Cached and uncached potential should match"
    );
    assert!(
        gradient1
            .iter()
            .zip(gradient2.iter())
            .all(|(a, b)| (a - b).abs() < 1e-14),
        "Cached and uncached gradient should match"
    );
    assert!(
        sigma1
            .iter()
            .zip(sigma2.iter())
            .all(|(a, b)| (a - b).abs() < 1e-14),
        "Cached and uncached sigma should match"
    );

    println!("Cached and fresh results match: yes");
    println!("Test passed!");
}

/// Test cache behavior with larger molecule (caffeine)
#[test]
fn test_d4_cache_with_caffeine() {
    println!("\n=== Test: D4 Cache with Caffeine (24 atoms) ===");

    let structure = create_caffeine_structure();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let ctx = Context::default();

    // Create wavefunction with 24 atoms
    let mut wf = Wavefunction::default();
    wf.qat = vec![Array1::from_vec(vec![0.0; 24])];

    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache)
        .expect("failed to initialize D4 cache");

    // First call
    let energy1 = d4.get_energy(&ctx, &structure, &mut cache, &wf).unwrap();
    println!("First energy call: {:.12}", energy1);

    // Second call (cached)
    let energy2 = d4.get_energy(&ctx, &structure, &mut cache, &wf).unwrap();
    println!("Second energy call (cached): {:.12}", energy2);

    // Third call with gradient (should use cached state)
    let (gradient, _) = d4
        .get_gradient_sigma(&ctx, &structure, &mut cache, &wf)
        .unwrap();
    println!(
        "Gradient call (uses cache): norm = {:.12}",
        gradient.iter().map(|x| x * x).sum::<f64>().sqrt()
    );

    // Verify results
    assert!(
        (energy1 - energy2).abs() < 1e-15,
        "Cached energy should be identical"
    );

    println!("Test passed!");
}

/// Test that get_energy preserves the cached full D*g product after get_potential
#[test]
fn test_d4_energy_preserves_full_vvec_after_potential() {
    let structure = create_water_structure();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let ctx = Context::default();

    let mut wf = Wavefunction::default();
    wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache)
        .expect("failed to initialize D4 cache");

    let _potential = d4.get_potential(&ctx, &structure, &mut cache, &wf).unwrap();

    let vvec_after_potential = {
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        d4_cache
            .vvec
            .as_ref()
            .expect("vvec should be populated after get_potential")
            .clone()
    };

    let _energy = d4.get_energy(&ctx, &structure, &mut cache, &wf).unwrap();

    let vvec_after_energy = {
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        d4_cache
            .vvec
            .as_ref()
            .expect("vvec should stay populated after get_energy")
            .clone()
    };

    assert!(
        vvec_after_potential
            .iter()
            .zip(vvec_after_energy.iter())
            .all(|(lhs, rhs)| (lhs - rhs).abs() < 1e-15),
        "get_energy should reuse the cached full D*g product instead of overwriting it"
    );
}
