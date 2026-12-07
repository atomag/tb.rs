use super::*;
use mctc::io::Element;
use nalgebra::Point3;

#[test]
fn atm_neighbor_pruning_preserves_energy_gradient_and_sigma() {
    let mut boundary = charged_oxide_fragment_structure();
    boundary.positions[1] = Point3::new(boundary.positions[0].x + 10.0,
        boundary.positions[0].y, boundary.positions[0].z);
    boundary.positions[2] = Point3::new(boundary.positions[0].x,
        boundary.positions[0].y + f64::from_bits(10.0_f64.to_bits() + 1), boundary.positions[0].z);
    for structure in [charged_oxide_fragment_structure(), boundary,
        displaced_nacl_primitive_d4_pbc_structure(), magnetite_fe3o4_d4_pbc_structure()] {
        for screened in [true, false] {
            for width in [0.0, 2.0] {
                let owner = if screened { D4Dispersion::from_gxtb(&structure) }
                    else { D4Dispersion::from_gfn2(&structure) };
                let owner = owner.with_cutoff(RealspaceCutoff {
                    cn: 30.0, disp2: 25.0, disp3: 10.0,
                }).unwrap().with_cutoff_widths([width, width]).unwrap();
                let mut cache = ContainerCache::new();
                owner.update(&structure, &mut cache).unwrap();
                let cache = owner.ensure_cache(&structure, &mut cache).unwrap();
                let sparse_energy = owner.compute_non_scf_energies(&structure, cache).unwrap();
                let sparse = owner.compute_non_scf_gradient_sigma(&structure, cache).unwrap();
                atm_neighbors::DENSE_REFERENCE.with(|mode| mode.set(true));
                let dense_energy = owner.compute_non_scf_energies(&structure, cache).unwrap();
                let dense = owner.compute_non_scf_gradient_sigma(&structure, cache).unwrap();
                atm_neighbors::DENSE_REFERENCE.with(|mode| mode.set(false));
                assert_eq!(sparse.0.to_bits(), dense.0.to_bits(), "ATM energy");
                let bits = |array: &Array2<Real>| array.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&sparse.1), bits(&dense.1), "ATM gradient");
                assert_eq!(bits(&sparse.2), bits(&dense.2), "ATM stress");
                assert_eq!(sparse_energy.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    dense_energy.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "atom energies");
            }
        }
    }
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
fn scf_accumulators_add_to_existing_values_and_match_allocating_paths() {
    {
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
    {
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
    {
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

/// Test that cached and uncached versions produce identical results
#[test]
fn test_d4_cached_sequences_match_fresh_cache() {
    {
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
    {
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
