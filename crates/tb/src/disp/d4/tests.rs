use super::*;
use mctc::io::Element;
use nalgebra::Point3;

#[test]
fn standard_constructor_uses_explicit_damping() {
    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::standard(
        &structure,
        RationalDampingParameters::default(),
        D4QMod::Eeq,
    );

    assert!((d4.damping().s6 - 1.0).abs() < 1e-10);
}

#[test]
fn gfn2_constructor_uses_published_damping() {
    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    assert!((d4.damping().s6 - 1.0).abs() < 1e-10);
    assert!((d4.damping().s8 - 2.7).abs() < 1e-10);
    assert!((d4.damping().s9 - 5.0).abs() < 1e-10);
    assert!((d4.damping().a1 - 0.52).abs() < 1e-10);
    assert!((d4.damping().a2 - 5.0).abs() < 1e-10);
}

#[test]
fn test_d4_cache_creation() {
    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();
    let d4_cache = cache
        .raw
        .as_mut()
        .and_then(|raw| raw.downcast_mut::<DispersionCache>())
        .expect("typed D4 cache");

    assert_eq!(d4_cache.cn.len(), 2);
    assert_eq!(d4_cache.dcndr.shape(), &[3, 2, 2]);
    assert_eq!(d4_cache.dcnd_l.shape(), &[3, 3, 2]);
}

#[test]
fn non_scf_full_matches_split_evaluations() {
    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    let mut split_cache = ContainerCache::new();
    let energy = d4.non_scf_energy(&structure, &mut split_cache).unwrap();
    let (gradient, sigma) = d4
        .non_scf_gradient_sigma(&structure, &mut split_cache)
        .unwrap();

    let mut combined_cache = ContainerCache::new();
    let (combined_energy, combined_gradient, combined_sigma) =
        d4.non_scf_full(&structure, &mut combined_cache).unwrap();

    assert!((combined_energy - energy).abs() < 1.0e-12);
    assert_eq!(combined_gradient, gradient);
    assert_eq!(combined_sigma, sigma);
}

#[test]
fn non_scf_energy_atomwise_uses_one_d4_traversal() {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    let mut split_cache = ContainerCache::new();
    let split_energy = d4.non_scf_energy(&structure, &mut split_cache).unwrap();
    let split_energies = d4.non_scf_energies(&structure, &mut split_cache).unwrap();

    reset_d4_nonsc_call_counts_for_tests();
    let mut combined_cache = ContainerCache::new();
    let (energy, energies) = d4
        .non_scf_energy_atomwise(&structure, &mut combined_cache)
        .unwrap();

    assert_eq!(
        d4_nonsc_atomwise_energy_call_count_for_tests(),
        1,
        "combined D4 scalar and atomwise energy must traverse the ATM graph once"
    );
    assert!((energy - split_energy).abs() < 1.0e-12);
    assert_eq!(energies, split_energies);
    assert!((energy - energies.sum()).abs() < 1.0e-14);
}

#[test]
fn non_scf_full_atomwise_uses_single_d4_traversal() {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    let mut split_cache = ContainerCache::new();
    let split_energies = d4.non_scf_energies(&structure, &mut split_cache).unwrap();
    let (split_energy, split_gradient, split_sigma) =
        d4.non_scf_full(&structure, &mut split_cache).unwrap();

    reset_d4_nonsc_call_counts_for_tests();
    let mut combined_cache = ContainerCache::new();
    let (energy, energies, gradient, sigma) = d4
        .non_scf_full_atomwise(&structure, &mut combined_cache)
        .unwrap();

    assert_eq!(d4_nonsc_derivative_call_count_for_tests(), 1);
    assert_eq!(
        d4_nonsc_atomwise_energy_call_count_for_tests(),
        0,
        "D4 full atomwise path should not rerun the atomwise energy traversal"
    );
    assert!((energy - split_energy).abs() < 1.0e-12);
    assert_eq!(gradient, split_gradient);
    assert_eq!(sigma, split_sigma);
    assert_eq!(energies.len(), split_energies.len());
    for iat in 0..energies.len() {
        assert!((energies[iat] - split_energies[iat]).abs() < 1.0e-12);
    }
}

#[test]
fn scf_gradient_accumulator_matches_allocating_evaluation() {
    use crate::electronic::ElectronicState;

    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let mut wf = ElectronicState::default();
    wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();
    let (expected_gradient, expected_sigma) =
        d4.scf_gradient_sigma(&structure, &mut cache, &wf).unwrap();

    let mut actual_gradient = Array2::zeros((structure.natoms, 3));
    let mut actual_sigma = Array2::zeros((3, 3));
    d4.accumulate_scf_gradient_sigma(
        &structure,
        &mut cache,
        &wf,
        &mut actual_gradient,
        &mut actual_sigma,
    )
    .unwrap();

    assert_eq!(actual_gradient, expected_gradient);
    assert_eq!(actual_sigma, expected_sigma);
}

#[test]
fn max_reference_count_covers_all_species() {
    let elements = vec![Element::Hydrogen, Element::Carbon];
    let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    let mref = d4.max_reference_count();
    assert!(mref >= 2, "mref should be at least 2, got {}", mref);
}

#[test]
fn test_apply_dispmat_fortran_matches_flattened_fortran_gemv() {
    let mut dispmat = Array4::zeros((2, 2, 2, 2));
    let mut next = 1.0;
    for jat in 0..2 {
        for jref in 0..2 {
            for iat in 0..2 {
                for iref in 0..2 {
                    dispmat[[iref, iat, jref, jat]] = next;
                    next += 1.0;
                }
            }
        }
    }
    let gwvec = Array2::from_shape_vec((2, 2), vec![0.25, -0.5, 1.5, 2.0]).unwrap();
    let mut vvec = Array2::zeros((2, 2));
    apply_dispmat_fortran(&dispmat, gwvec.view(), 0.5, vvec.view_mut());

    let mut expected: Array2<Real> = Array2::zeros((2, 2));
    for jat in 0..2 {
        for jref in 0..2 {
            let x = gwvec[[jref, jat]];
            for iat in 0..2 {
                for iref in 0..2 {
                    expected[[iref, iat]] += 0.5 * dispmat[[iref, iat, jref, jat]] * x;
                }
            }
        }
    }

    assert_eq!(vvec, expected);
}

#[test]
fn test_d4_standard_update_uses_kernel_not_dense_dispmat() {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();
    let d4_cache = cache
        .raw
        .as_mut()
        .and_then(|raw| raw.downcast_mut::<DispersionCache>())
        .expect("typed D4 cache");

    assert!(
        d4_cache.disp_kernel.is_some(),
        "standard ncoup=1 D4 should store the scalar pair kernel"
    );
    assert!(
        d4_cache.dispmat.is_none(),
        "standard ncoup=1 D4 should not materialize the 4-D dispmat"
    );
    assert!(
        d4_cache.disp_contract.is_some(),
        "standard ncoup=1 D4 should keep reusable species-contraction scratch"
    );
}

#[test]
fn test_d4_kernel_factorized_matvec_matches_dense_dispmat() {
    let elements = vec![
        Element::Carbon,
        Element::Nitrogen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.000, 0.000, 0.000),
        Point3::new(1.350, 0.100, 0.000),
        Point3::new(2.100, 1.100, 0.100),
        Point3::new(-0.500, 0.900, 0.200),
        Point3::new(-0.400, -0.900, -0.100),
        Point3::new(1.600, -0.800, 0.300),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();
    let d4_cache = cache
        .raw
        .as_mut()
        .and_then(|raw| raw.downcast_mut::<DispersionCache>())
        .expect("typed D4 cache");
    let model = d4.model();
    let mref = model.max_reference_count();
    let nat = structure.natoms;
    let q = vec![-0.2, 0.1, -0.15, 0.08, 0.12, 0.05];
    let mut gwvec3 = Array3::zeros((mref, nat, model.ncoup()));
    model.fill_reference_weights(&structure, &d4_cache.cn, &q, &mut gwvec3, None, None);
    let gwvec = gwvec3.index_axis(Axis(2), 0);

    let trans = Array2::zeros((3, 1));
    let mut dense = Array4::zeros((mref, nat, mref, nat));
    let mut kernel = Array2::zeros((nat, nat));
    fill_dispersion_matrix(
        &structure,
        model,
        &d4.damping(),
        &trans,
        d4.cutoff().disp2,
        &mut dense,
    );
    fill_dispersion_kernel(
        &structure,
        model,
        &d4.damping(),
        &trans,
        d4.cutoff().disp2,
        &mut kernel,
    );

    let mut dense_v = Array2::zeros((mref, nat));
    let mut kernel_v = Array2::zeros((mref, nat));
    let mut scratch = Array2::zeros((mref, nat));
    let element_indices = model.element_indices(&structure);
    apply_dispmat_fortran(&dense, gwvec, 1.0, dense_v.view_mut());
    apply_dispersion_kernel_factorized_into(
        model,
        &element_indices,
        &kernel,
        gwvec,
        1.0,
        scratch.view_mut(),
        kernel_v.view_mut(),
    );

    let max_diff = dense_v
        .iter()
        .zip(kernel_v.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let scale = dense_v
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    assert!(
        max_diff <= 1.0e-12 * scale,
        "factorized D4 matvec differs from dense dispmat: max_diff={max_diff:e}, scale={scale:e}"
    );
}

#[test]
fn test_d4_kernel_storage_has_expected_asymptotic_size() {
    let nat = 1000usize;
    let mref = 7usize;
    let dense_entries = mref * nat * mref * nat;
    let kernel_entries = nat * nat;
    assert_eq!(dense_entries / kernel_entries, 49);
    assert_eq!(dense_entries * std::mem::size_of::<Real>(), 392_000_000);
    assert_eq!(kernel_entries * std::mem::size_of::<Real>(), 8_000_000);
}

#[test]
fn test_debug_state_from_charge_accepts_explicit_q() {
    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);
    let mut cache = ContainerCache::new();
    let q = Array1::from_vec(vec![0.1, -0.1]);
    let state = d4
        .debug_state_from_charge(&structure, &mut cache, &q)
        .unwrap();

    assert_eq!(state.q, q);
    assert_eq!(state.gwvec.shape(), &[d4.max_reference_count(), 2]);
    assert_eq!(state.dc6dcn.shape(), &[2, 2]);
    assert_eq!(state.vat.len(), 2);
    assert_eq!(state.dedcn.len(), 2);
}

/// Test that D4 charge-keyed caching works correctly.
/// When get_energy, get_potential, and get_gradient are called
/// with the same charge vector, weight_references and get_atomic_c6
/// should only be called once.
#[test]
fn test_d4_cache_avoids_recomputation() {
    use crate::electronic::ElectronicState;

    // Create H2O structure
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    // Create wavefunction with test charges
    let mut wf = ElectronicState::default();
    wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();

    // Get the D4 cache and check initial state
    {
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        assert!(
            d4_cache.cached_q.is_none(),
            "Cache should be empty initially"
        );
    }

    // Call get_energy - this should populate the cache
    let energy = d4.scf_energy(&structure, &mut cache, &wf).unwrap();

    // Check that cache is now populated
    {
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        assert!(
            d4_cache.cached_q.is_some(),
            "Cache should be populated after get_energy"
        );
        assert_eq!(d4_cache.cached_q.as_ref().unwrap(), &vec![-0.5, 0.25, 0.25]);
        assert!(d4_cache.gwvec.is_some(), "gwvec should be populated");
    }

    // Call get_potential with same q - should use cache
    let _potential = d4.scf_potential(&structure, &mut cache, &wf).unwrap();

    // Check that cache still has the same q (not invalidated)
    {
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        assert_eq!(d4_cache.cached_q.as_ref().unwrap(), &vec![-0.5, 0.25, 0.25]);
        assert!(
            d4_cache.cached_gwdcn.is_some(),
            "gwdcn should be populated after get_potential"
        );
        assert!(
            d4_cache.dgwdq.is_some(),
            "dgwdq should be populated after get_potential"
        );
    }

    // Call get_gradient with same q - should use cache
    let (gradient, _sigma) = d4.scf_gradient_sigma(&structure, &mut cache, &wf).unwrap();

    // Check that cache still has the same q (not invalidated)
    {
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        assert_eq!(d4_cache.cached_q.as_ref().unwrap(), &vec![-0.5, 0.25, 0.25]);
        assert!(
            d4_cache.cached_c6.is_some(),
            "c6 should be populated after get_gradient"
        );
        assert!(
            d4_cache.cached_dc6dcn.is_some(),
            "dc6dcn should be populated after get_gradient"
        );
        assert!(
            d4_cache.cached_dc6dq.is_some(),
            "dc6dq should be populated after get_gradient"
        );
    }

    // Verify results are computed (energy should be meaningful)
    assert!(energy.abs() > 0.0, "Energy should be non-zero");
    // Gradient may be very small for this test case, but it should be computed
    assert_eq!(
        gradient.shape(),
        &[3, 3],
        "Gradient should have correct shape"
    );

    // Now test with different q - cache should be invalidated
    wf.qat = vec![Array1::from_vec(vec![-0.4, 0.2, 0.2])];

    // Call get_energy with different q - should invalidate and recompute
    let energy2 = d4.scf_energy(&structure, &mut cache, &wf).unwrap();

    // Check that cache has the new q
    {
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        assert_eq!(d4_cache.cached_q.as_ref().unwrap(), &vec![-0.4, 0.2, 0.2]);
    }

    // Energy should be different with different charges
    assert!(
        (energy - energy2).abs() > 1e-10,
        "Energy should change with different q"
    );
}

/// Test that cached and uncached versions produce identical results
#[test]
fn test_d4_cached_vs_uncached_produces_same_results() {
    use crate::electronic::ElectronicState;

    // Create H2O structure
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    // Create wavefunction with test charges
    let mut wf = ElectronicState::default();
    wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

    // Use a single cache - results should be computed first time
    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();

    let energy = d4.scf_energy(&structure, &mut cache, &wf).unwrap();
    let potential = d4.scf_potential(&structure, &mut cache, &wf).unwrap();
    let (gradient, sigma) = d4.scf_gradient_sigma(&structure, &mut cache, &wf).unwrap();

    // Create fresh cache and compute again - results should be identical
    let mut fresh_cache = ContainerCache::new();
    d4.update(&structure, &mut fresh_cache).unwrap();

    let energy_fresh = d4.scf_energy(&structure, &mut fresh_cache, &wf).unwrap();
    let potential_fresh = d4.scf_potential(&structure, &mut fresh_cache, &wf).unwrap();
    let (gradient_fresh, sigma_fresh) = d4
        .scf_gradient_sigma(&structure, &mut fresh_cache, &wf)
        .unwrap();

    // Compare results with tight tolerance
    assert!(
        (energy - energy_fresh).abs() < 1e-14,
        "Cached and uncached energy should match: {} vs {}",
        energy,
        energy_fresh
    );
    assert!(
        potential
            .iter()
            .zip(potential_fresh.iter())
            .all(|(a, b)| (a - b).abs() < 1e-14),
        "Cached and uncached potential should match"
    );
    assert!(
        gradient
            .iter()
            .zip(gradient_fresh.iter())
            .all(|(a, b)| (a - b).abs() < 1e-14),
        "Cached and uncached gradient should match"
    );
    assert!(
        sigma
            .iter()
            .zip(sigma_fresh.iter())
            .all(|(a, b)| (a - b).abs() < 1e-14),
        "Cached and uncached sigma should match"
    );
}

#[test]
fn test_d4_gradient_after_energy_cache_hit_matches_fresh_cache() {
    use crate::electronic::ElectronicState;

    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    let mut wf = ElectronicState::default();
    wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

    let mut cache_after_energy = ContainerCache::new();
    d4.update(&structure, &mut cache_after_energy).unwrap();
    let _energy = d4
        .scf_energy(&structure, &mut cache_after_energy, &wf)
        .unwrap();
    let (gradient_after_energy, sigma_after_energy) = d4
        .scf_gradient_sigma(&structure, &mut cache_after_energy, &wf)
        .unwrap();

    let mut fresh_cache = ContainerCache::new();
    d4.update(&structure, &mut fresh_cache).unwrap();
    let (gradient_fresh, sigma_fresh) = d4
        .scf_gradient_sigma(&structure, &mut fresh_cache, &wf)
        .unwrap();

    assert!(
        gradient_after_energy
            .iter()
            .zip(gradient_fresh.iter())
            .all(|(a, b)| (a - b).abs() < 1e-14),
        "Energy-cache-hit gradient should match fresh-cache gradient"
    );
    assert!(
        sigma_after_energy
            .iter()
            .zip(sigma_fresh.iter())
            .all(|(a, b)| (a - b).abs() < 1e-14),
        "Energy-cache-hit sigma should match fresh-cache sigma"
    );
}

#[test]
fn scf_potential_accumulator_matches_allocating_evaluation() {
    use crate::electronic::ElectronicState;

    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    let mut wf = ElectronicState::default();
    wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();
    let expected = d4.scf_potential(&structure, &mut cache, &wf).unwrap();

    let mut cache_into = ContainerCache::new();
    d4.update(&structure, &mut cache_into).unwrap();
    let mut actual = Array1::from_elem(structure.natoms, 1.5);
    let baseline = actual.clone();
    d4.accumulate_scf_potential(&structure, &mut cache_into, &wf, &mut actual)
        .unwrap();

    for iat in 0..structure.natoms {
        assert!((actual[iat] - baseline[iat] - expected[iat]).abs() < 1.0e-14);
    }
}

fn assert_gfn2_d4_potential_response_matches_finite_difference(
    label: &str,
    structure: Structure,
    q: Array1<Real>,
    dq: Array1<Real>,
) {
    use crate::electronic::ElectronicState;

    let d4 = D4Dispersion::from_gfn2(&structure);

    let mut base_wf = ElectronicState::default();
    base_wf.qat = vec![q.clone()];
    let mut response_wf = ElectronicState::default();
    response_wf.qat = vec![dq.clone()];

    let mut response_cache = ContainerCache::new();
    d4.update(&structure, &mut response_cache).unwrap();
    let mut actual = Array1::from_elem(structure.natoms, 1.25);
    let baseline = actual.clone();
    d4.accumulate_scf_potential_response(
        &structure,
        &mut response_cache,
        &base_wf,
        &response_wf,
        &mut actual,
    )
    .unwrap();

    let eps = 1.0e-6;
    let mut plus_wf = ElectronicState::default();
    plus_wf.qat = vec![&q + &(dq.mapv(|value| eps * value))];
    let mut minus_wf = ElectronicState::default();
    minus_wf.qat = vec![&q - &(dq.mapv(|value| eps * value))];

    let mut plus_cache = ContainerCache::new();
    d4.update(&structure, &mut plus_cache).unwrap();
    let plus = d4
        .scf_potential(&structure, &mut plus_cache, &plus_wf)
        .unwrap();
    let mut minus_cache = ContainerCache::new();
    d4.update(&structure, &mut minus_cache).unwrap();
    let minus = d4
        .scf_potential(&structure, &mut minus_cache, &minus_wf)
        .unwrap();

    for iat in 0..structure.natoms {
        let expected: Real = (plus[iat] - minus[iat]) / (2.0 * eps);
        let got: Real = actual[iat] - baseline[iat];
        let scale = expected.abs().max(got.abs()).max(1.0);
        assert!(
            (got - expected).abs() <= 5.0e-8 * scale,
            "{label} D4 potential response mismatch at atom {iat}: got={got:.16e} expected={expected:.16e}"
        );
    }
}

#[test]
fn test_gfn2_d4_potential_response_matches_finite_difference() {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    assert_gfn2_d4_potential_response_matches_finite_difference(
        "molecular water",
        Structure::new(elements, positions).unwrap(),
        Array1::from_vec(vec![-0.48, 0.21, 0.27]),
        Array1::from_vec(vec![0.08, -0.05, -0.03]),
    );
}

#[test]
fn test_gfn2_d4_pbc_potential_response_matches_finite_difference() {
    assert_gfn2_d4_potential_response_matches_finite_difference(
        "periodic Fe3O4",
        magnetite_fe3o4_d4_pbc_structure(),
        Array1::from_vec(vec![0.45, 0.35, 0.25, -0.22, -0.20, -0.32, -0.31]),
        Array1::from_vec(vec![0.05, -0.04, 0.03, -0.02, 0.01, -0.015, -0.015]),
    );
}

#[test]
fn test_d4_update_caches_geometry_side_work_for_scf_and_gradient() {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();
    let d4_cache = cache
        .raw
        .as_mut()
        .and_then(|raw| raw.downcast_mut::<DispersionCache>())
        .expect("typed D4 cache");

    assert_eq!(d4_cache.element_indices.len(), structure.natoms);
    assert_eq!(
        d4_cache.species_atoms.iter().flatten().count(),
        structure.natoms
    );
    assert!(
        d4_cache.disp_lattice_points.is_some(),
        "dispersion lattice translations should be retained for gradient reuse"
    );
}

#[test]
fn scf_energy_accumulator_preserves_existing_value() {
    use crate::electronic::ElectronicState;

    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    let mut wf = ElectronicState::default();
    wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

    let mut expected_cache = ContainerCache::new();
    d4.update(&structure, &mut expected_cache).unwrap();
    let expected = d4.scf_energy(&structure, &mut expected_cache, &wf).unwrap();

    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();
    let mut actual = 1.25;
    d4.accumulate_scf_energy(&structure, &mut cache, &wf, &mut actual)
        .unwrap();

    assert!((actual - 1.25 - expected).abs() < 1.0e-14);
}

fn charged_oxide_fragment_structure() -> Structure {
    let elements = vec![
        Element::Iron,
        Element::Oxygen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.000, 0.000, 0.000),
        Point3::new(1.720, 0.000, 0.000),
        Point3::new(-1.420, 1.080, 0.120),
        Point3::new(2.210, 0.790, -0.100),
        Point3::new(-1.850, 1.810, 0.350),
    ];
    Structure::new(elements, positions).unwrap()
}

#[test]
fn o11_4_d4srev_atm_matches_component_central_difference() {
    let structure = charged_oxide_fragment_structure();
    let d4 = D4Dispersion::from_gxtb(&structure);
    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();
    let d4_cache = d4.require_cache(&mut cache).unwrap();
    let (_, analytic, _) = d4
        .compute_non_scf_gradient_sigma(&structure, d4_cache)
        .unwrap();
    let zero_charge = Array1::<Real>::zeros(structure.natoms);
    const STEP: Real = 1.0e-5;
    let mut worst_error = 0.0_f64;
    let mut worst_case = None;
    for atom in 0..structure.natoms {
        for cart in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][cart] += STEP;
            minus.positions[atom][cart] -= STEP;
            let plus_energy = d4
                .d4srev_source_state_from_charge(&plus, &mut ContainerCache::new(), &zero_charge)
                .unwrap()
                .atm_energy;
            let minus_energy = d4
                .d4srev_source_state_from_charge(&minus, &mut ContainerCache::new(), &zero_charge)
                .unwrap()
                .atm_energy;
            let numerical = (plus_energy - minus_energy) / (2.0 * STEP);
            let error = (analytic[[atom, cart]] - numerical).abs();
            if error > worst_error {
                worst_error = error;
                worst_case = Some((atom, cart, analytic[[atom, cart]], numerical));
            }
        }
    }
    eprintln!(
        "O11.4 D4S-rev ATM screened-rdamp derivative: error={worst_error:.16e} case={worst_case:?}"
    );
    assert!(
        worst_error <= 2.0e-6,
        "D4S-rev ATM derivative mismatch {worst_error:.16e} {worst_case:?}"
    );
}

fn magnetite_fe3o4_d4_pbc_structure() -> Structure {
    use mctc::io::{Lattice, PeriodicBoundary};
    use nalgebra::Matrix3;

    let a = 15.8;
    let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
    let mut structure = Structure::new(
        vec![
            Element::Iron,
            Element::Iron,
            Element::Iron,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
        ],
        vec![
            Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
            Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
            Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
            Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
            Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
            Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
            Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
        ],
    )
    .unwrap()
    .with_lattice(lattice, PeriodicBoundary::Bulk);
    structure.num_unpaired = 4;
    structure
}

#[test]
fn test_gxtb_d4srev_source_reassembles_pair_potential_and_atm() {
    use crate::electronic::ElectronicState;

    let structure = charged_oxide_fragment_structure();
    let d4 = D4Dispersion::from_gxtb(&structure);
    let q = Array1::from_vec(vec![0.72, -0.43, -0.36, 0.05, 0.02]);

    let mut source_cache = ContainerCache::new();
    let source = d4
        .d4srev_source_state_from_charge(&structure, &mut source_cache, &q)
        .unwrap();

    assert_eq!(
        source.gwvec.shape(),
        &[
            d4.max_reference_count(),
            structure.natoms,
            d4.model().ncoup()
        ]
    );
    assert_eq!(source.dgwdq.shape(), source.gwvec.shape());
    assert_eq!(source.c6.shape(), &[structure.natoms, structure.natoms]);
    assert!(source.two_body_energy.is_finite());
    assert!(source.atm_energy.is_finite());
    assert!(source
        .atom_potential
        .iter()
        .any(|value| value.abs() > 1.0e-14));
    assert!((source.total_energy - source.two_body_energy - source.atm_energy).abs() < 1.0e-14);

    let mut wf = ElectronicState::default();
    wf.qat = vec![q.clone()];

    let mut pair_cache = ContainerCache::new();
    d4.update(&structure, &mut pair_cache).unwrap();
    let pair_energy = d4.scf_energy(&structure, &mut pair_cache, &wf).unwrap();
    assert!(
        (pair_energy - source.two_body_energy).abs() < 2.0e-12,
        "D4S-rev source two-body energy does not reassemble get_energy: source={:.16e} get_energy={:.16e}",
        source.two_body_energy,
        pair_energy
    );

    let mut pot_cache = ContainerCache::new();
    d4.update(&structure, &mut pot_cache).unwrap();
    let potential = d4.scf_potential(&structure, &mut pot_cache, &wf).unwrap();
    for iat in 0..structure.natoms {
        assert!(
            (potential[iat] - source.atom_potential[iat]).abs() < 2.0e-12,
            "D4S-rev atom potential mismatch at atom {iat}: source={:.16e} trait={:.16e}",
            source.atom_potential[iat],
            potential[iat]
        );
    }

    let mut atm_cache = ContainerCache::new();
    let atm = d4.non_scf_energy(&structure, &mut atm_cache).unwrap();
    assert!(
        (atm - source.atm_energy).abs() < 2.0e-12,
        "D4S-rev ATM source does not match nonsc energy: source={:.16e} nonsc={:.16e}",
        source.atm_energy,
        atm
    );
}

#[cfg(feature = "webgpu")]
#[test]
fn test_gxtb_d4srev_resident_factorization_matches_full_reference_contraction() {
    let structure = charged_oxide_fragment_structure();
    let d4 = D4Dispersion::from_gxtb(&structure);
    let mut prepared_cache = ContainerCache::new();
    let resident = d4
        .prepare_d4srev_resident_f32(&structure, &mut prepared_cache)
        .expect("prepare resident D4S-rev factorization");
    let charge_states = [
        vec![0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.72, -0.43, -0.36, 0.05, 0.02],
        vec![-0.35, 0.18, 0.11, 0.04, 0.02],
    ];
    for charges in charge_states {
        let q = Array1::from_vec(charges.clone());
        let source = d4
            .d4srev_source_state_from_charge(&structure, &mut ContainerCache::new(), &q)
            .expect("evaluate full D4S-rev source contraction");
        let scale = resident
            .charge_parameters
            .iter()
            .zip(&charges)
            .map(|(p, &charge)| {
                f64::from(p[0])
                    + f64::from(p[1]) * (f64::from(p[2]) * charge + f64::from(p[3])).tanh()
            })
            .collect::<Vec<_>>();
        let derivative = resident
            .charge_parameters
            .iter()
            .zip(&charges)
            .map(|(p, &charge)| {
                let tangent = (f64::from(p[2]) * charge + f64::from(p[3])).tanh();
                f64::from(p[1]) * f64::from(p[2]) * (1.0 - tangent * tangent)
            })
            .collect::<Vec<_>>();
        let mut energy = 0.0;
        let mut potential = vec![0.0; structure.natoms];
        for iat in 0..structure.natoms {
            let mut matvec = 0.0;
            for jat in 0..structure.natoms {
                matvec +=
                    f64::from(resident.kernel_matrix[iat * structure.natoms + jat]) * scale[jat];
            }
            energy += 0.5 * scale[iat] * matvec;
            potential[iat] = derivative[iat] * matvec;
        }
        let energy_tolerance = 5.0e-6_f64.max(2.0e-5 * source.two_body_energy.abs());
        assert!(
            (energy - source.two_body_energy).abs() <= energy_tolerance,
            "resident D4S-rev energy mismatch: resident={energy:.16e} source={:.16e}",
            source.two_body_energy
        );
        for iat in 0..structure.natoms {
            let tolerance = 5.0e-6_f64.max(3.0e-5 * source.atom_potential[iat].abs());
            assert!(
                (potential[iat] - source.atom_potential[iat]).abs() <= tolerance,
                "resident D4S-rev potential mismatch at atom {iat}: resident={:.16e} source={:.16e}",
                potential[iat],
                source.atom_potential[iat]
            );
        }
    }
}

#[test]
fn test_gxtb_d4srev_potential_caches_same_charge_two_body_energy() {
    use crate::electronic::ElectronicState;

    let structure = charged_oxide_fragment_structure();
    let d4 = D4Dispersion::from_gxtb(&structure);
    let mut wf = ElectronicState::default();
    wf.qat = vec![Array1::from_vec(vec![0.72, -0.43, -0.36, 0.05, 0.02])];

    let mut direct_cache = ContainerCache::new();
    d4.update(&structure, &mut direct_cache).unwrap();
    let direct = d4.scf_energy(&structure, &mut direct_cache, &wf).unwrap();
    assert!(direct_cache
        .raw
        .as_ref()
        .and_then(|raw| raw.downcast_ref::<DispersionCache>())
        .and_then(|cache| cache.cached_scf_potential.as_ref())
        .is_some());
    let potential_after_energy = d4
        .scf_potential(&structure, &mut direct_cache, &wf)
        .unwrap();

    let mut fused_cache = ContainerCache::new();
    d4.update(&structure, &mut fused_cache).unwrap();
    let direct_potential = d4.scf_potential(&structure, &mut fused_cache, &wf).unwrap();
    assert!(potential_after_energy
        .iter()
        .zip(direct_potential.iter())
        .all(|(cached, direct)| (cached - direct).abs() < 2.0e-12));
    let cached_before_energy = fused_cache
        .raw
        .as_ref()
        .and_then(|raw| raw.downcast_ref::<DispersionCache>())
        .and_then(|cache| cache.cached_scf_energy);
    assert!(cached_before_energy.is_some());
    let fused = d4.scf_energy(&structure, &mut fused_cache, &wf).unwrap();
    assert!(
        (direct - fused).abs() < 2.0e-12,
        "potential-cached D4S-rev energy differs from direct evaluation: direct={direct:.16e} fused={fused:.16e}"
    );

    wf.qat[0][0] += 0.03125;
    let _ = d4.scf_potential(&structure, &mut fused_cache, &wf).unwrap();
    let changed_fused = d4.scf_energy(&structure, &mut fused_cache, &wf).unwrap();
    let mut changed_direct_cache = ContainerCache::new();
    d4.update(&structure, &mut changed_direct_cache).unwrap();
    let changed_direct = d4
        .scf_energy(&structure, &mut changed_direct_cache, &wf)
        .unwrap();
    assert!(
        (changed_direct - changed_fused).abs() < 2.0e-12,
        "charge update reused a stale D4S-rev energy: direct={changed_direct:.16e} fused={changed_fused:.16e}"
    );
}

#[test]
fn test_gxtb_d4srev_potential_is_charge_derivative_of_two_body_energy() {
    let structure = charged_oxide_fragment_structure();
    let d4 = D4Dispersion::from_gxtb(&structure);
    let q = Array1::from_vec(vec![0.62, -0.39, -0.32, 0.07, 0.02]);

    let mut cache = ContainerCache::new();
    let source = d4
        .d4srev_source_state_from_charge(&structure, &mut cache, &q)
        .unwrap();

    let eps = 1.0e-6;
    for iat in 0..structure.natoms {
        let mut qp = q.clone();
        qp[iat] += eps;
        let mut qm = q.clone();
        qm[iat] -= eps;

        let mut cache_p = ContainerCache::new();
        let eplus = d4
            .d4srev_source_state_from_charge(&structure, &mut cache_p, &qp)
            .unwrap()
            .two_body_energy;
        let mut cache_m = ContainerCache::new();
        let eminus = d4
            .d4srev_source_state_from_charge(&structure, &mut cache_m, &qm)
            .unwrap()
            .two_body_energy;

        let numerical = (eplus - eminus) / (2.0 * eps);
        assert!(
            (numerical - source.atom_potential[iat]).abs() < 2.0e-7,
            "D4S-rev potential is not the pair-energy charge derivative at atom {iat}: numerical={numerical:.16e} analytic={:.16e}",
            source.atom_potential[iat]
        );
    }
}

#[test]
fn test_gxtb_d4srev_atm_is_charge_independent_but_pair_path_is_not() {
    let structure = charged_oxide_fragment_structure();
    let d4 = D4Dispersion::from_gxtb(&structure);
    let q1 = Array1::from_vec(vec![0.55, -0.31, -0.27, 0.02, 0.01]);
    let q2 = Array1::from_vec(vec![0.20, -0.08, -0.05, -0.02, -0.05]);

    let mut cache1 = ContainerCache::new();
    let state1 = d4
        .d4srev_source_state_from_charge(&structure, &mut cache1, &q1)
        .unwrap();
    let mut cache2 = ContainerCache::new();
    let state2 = d4
        .d4srev_source_state_from_charge(&structure, &mut cache2, &q2)
        .unwrap();

    assert!(
        (state1.atm_energy - state2.atm_energy).abs() < 1.0e-14,
        "D4S-rev ATM branch is binary non-self-consistent and must not depend on q"
    );
    assert!(
        (state1.two_body_energy - state2.two_body_energy).abs() > 1.0e-10,
        "D4S-rev two-body branch should expose charge-dependent dynamic polarizabilities"
    );
    assert!(
        state1.atm_energy.abs() > 1.0e-12,
        "oxide fragment should exercise the nonzero ATM branch"
    );
}

fn displaced_nacl_d4_pbc_structure() -> Structure {
    use mctc::io::{Lattice, PeriodicBoundary};
    use nalgebra::Matrix3;

    const ANGSTROM_TO_BOHR: Real = 1.889_726_124_620_440_4;
    let a = 5.64 * ANGSTROM_TO_BOHR;
    let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
    let mut positions = vec![
        Point3::new(0.5 * a, 0.0, 0.0),
        Point3::new(0.0, 0.5 * a, 0.0),
        Point3::new(0.0, 0.0, 0.5 * a),
        Point3::new(0.5 * a, 0.5 * a, 0.5 * a),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.0, 0.5 * a, 0.5 * a),
        Point3::new(0.5 * a, 0.0, 0.5 * a),
        Point3::new(0.5 * a, 0.5 * a, 0.0),
    ];
    positions[0][2] += 0.10 * ANGSTROM_TO_BOHR;
    Structure::new(
        vec![
            Element::Sodium,
            Element::Sodium,
            Element::Sodium,
            Element::Sodium,
            Element::Chlorine,
            Element::Chlorine,
            Element::Chlorine,
            Element::Chlorine,
        ],
        positions,
    )
    .unwrap()
    .with_lattice(lattice, PeriodicBoundary::Bulk)
}

fn displaced_nacl_primitive_d4_pbc_structure() -> Structure {
    use mctc::io::{Lattice, PeriodicBoundary};
    use nalgebra::Matrix3;

    const ANGSTROM_TO_BOHR: Real = 1.889_726_124_620_440_4;
    let a = 5.64 * ANGSTROM_TO_BOHR;
    let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
    let mut positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.5 * a, 0.5 * a, 0.5 * a)];
    positions[0][2] += 0.10 * ANGSTROM_TO_BOHR;
    Structure::new(vec![Element::Sodium, Element::Chlorine], positions)
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk)
}

#[test]
fn gxtb_d4srev_periodic_atm_gradient_matches_energy_central_difference() {
    let structure = displaced_nacl_primitive_d4_pbc_structure();
    let d4 = D4Dispersion::from_gxtb(&structure);

    let mut cache = ContainerCache::new();
    let (_, analytic, _) = d4.non_scf_full(&structure, &mut cache).unwrap();
    let released = D4Dispersion::from_inactive_released_binary_audit(&structure);
    let mut released_cache = ContainerCache::new();
    let (_, released_gradient, _) = released
        .non_scf_full(&structure, &mut released_cache)
        .unwrap();
    let paper_released_split = analytic
        .iter()
        .zip(released_gradient.iter())
        .map(|(paper, released)| (paper - released).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        paper_released_split > 1.0e-8,
        "periodic fixture must distinguish the SI Eq. 161 gradient from the named released-dftd4 derivative boundary"
    );

    let energy = |candidate: &Structure| {
        let model = D4Dispersion::from_gxtb(candidate);
        let mut candidate_cache = ContainerCache::new();
        model
            .non_scf_energy(candidate, &mut candidate_cache)
            .unwrap()
    };

    let step = 2.0e-4;
    let mut worst_error = 0.0_f64;
    let mut worst_case = None;
    // Full Cartesian enumeration turns this regression into a periodic-D4
    // benchmark. The displaced Na and Cl coordinates preserve both species and
    // a symmetry-broken periodic direction at the same derivative tolerance.
    for &(atom, cart) in &[(0usize, 2usize), (1, 0)] {
        let mut plus = structure.clone();
        let mut minus = structure.clone();
        plus.positions[atom][cart] += step;
        minus.positions[atom][cart] -= step;
        let numerical = (energy(&plus) - energy(&minus)) / (2.0 * step);
        let error = (analytic[[atom, cart]] - numerical).abs();
        if error > worst_error {
            worst_error = error;
            worst_case = Some((atom, cart, analytic[[atom, cart]], numerical));
        }
    }

    eprintln!(
        "periodic g-xTB D4S-rev ATM derivative: error={worst_error:.16e} case={worst_case:?}"
    );
    assert!(
        worst_error <= 1.0e-8,
        "periodic g-xTB D4S-rev ATM derivative mismatch {worst_error:.16e} {worst_case:?}"
    );
}

#[test]
fn gxtb_d4srev_periodic_fixed_charge_gradient_matches_energy_central_difference() {
    use crate::electronic::ElectronicState;

    let structure = displaced_nacl_d4_pbc_structure();
    let q = Array1::from_vec(vec![
        0.033, 0.032, 0.031, 0.030, -0.033, -0.032, -0.031, -0.030,
    ]);
    let mut wavefunction = ElectronicState::default();
    wavefunction.qat = vec![q.clone()];

    let d4 = D4Dispersion::from_gxtb(&structure);
    let mut cache = ContainerCache::new();
    d4.update(&structure, &mut cache).unwrap();
    let analytic = d4
        .scf_gradient(&structure, &mut cache, &wavefunction)
        .unwrap()[[0, 2]];

    let energy = |candidate: &Structure| {
        let model = D4Dispersion::from_gxtb(candidate);
        let mut candidate_cache = ContainerCache::new();
        model.update(candidate, &mut candidate_cache).unwrap();
        let mut candidate_wavefunction = ElectronicState::default();
        candidate_wavefunction.qat = vec![q.clone()];
        model
            .scf_energy(candidate, &mut candidate_cache, &candidate_wavefunction)
            .unwrap()
    };

    let step = 2.0e-4;
    let mut plus = structure.clone();
    let mut minus = structure.clone();
    plus.positions[0][2] += step;
    minus.positions[0][2] -= step;
    let numerical = (energy(&plus) - energy(&minus)) / (2.0 * step);
    let error = (analytic - numerical).abs();
    eprintln!(
        "periodic g-xTB D4 fixed-charge derivative step={step:.1e} analytic={analytic:.16e} numerical={numerical:.16e} error={error:.16e}"
    );
    assert!(
        error <= 1.0e-8,
        "periodic g-xTB D4 fixed-charge derivative is not variationally closed: {error:.16e}"
    );
}

#[test]
fn test_gxtb_d4srev_fe3o4_pbc_exercises_periodic_source_path() {
    use mctc::io::PeriodicBoundary;

    let pbc = magnetite_fe3o4_d4_pbc_structure();
    let mut central = pbc.clone();
    central.periodic = PeriodicBoundary::None;
    central.lattice = None;

    let q = Array1::from_vec(vec![0.62, 0.44, 0.51, -0.40, -0.31, -0.46, -0.40]);

    let d4_pbc = D4Dispersion::from_gxtb(&pbc);
    let mut pbc_cache = ContainerCache::new();
    let pbc_state = d4_pbc
        .d4srev_source_state_from_charge(&pbc, &mut pbc_cache, &q)
        .unwrap();

    let d4_central = D4Dispersion::from_gxtb(&central);
    let mut central_cache = ContainerCache::new();
    let central_state = d4_central
        .d4srev_source_state_from_charge(&central, &mut central_cache, &q)
        .unwrap();

    assert_eq!(pbc_state.gwvec.shape()[2], d4_pbc.model().ncoup());
    assert!(pbc_state.two_body_energy.is_finite());
    assert!(pbc_state.atm_energy.is_finite());
    assert!(
        (pbc_state.two_body_energy - central_state.two_body_energy).abs() > 1.0e-10,
        "Fe3O4 PBC D4S-rev pair source should not collapse to a central-image shortcut"
    );
    assert!(
        (pbc_state.atm_energy - central_state.atm_energy).abs() > 1.0e-12,
        "Fe3O4 PBC D4S-rev ATM source should include periodic image triples"
    );
}
