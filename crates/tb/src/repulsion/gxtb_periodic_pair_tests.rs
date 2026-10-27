//! Source-based periodic repulsion pair counting, separate from released audit mode.
//!
//! Pair-counting reference: `ref/tblite/src/tblite/repulsion/effective.f90`,
//! energy loop lines 162–181 and derivative loop lines 215–241, SHA-256
//! 41f3ff370a59daba5687d00c47b804c14c8af0837da4c51d3a83d594fe079ed5.
//! A self image contributes half a pair; an off-diagonal pair contributes once.
//! The radial g-xTB kernel is unchanged by these tests.
use super::*;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array3};

fn periodic_pair_parameters() -> GxtbRepulsionParameters {
    GxtbRepulsionParameters {
        pairs: Array2::from_elem(
            (1, 1),
            GxtbRepulsionPairParameters {
                r_offset: 0.1,
                inverse: GxtbRepulsionInverseKernel {
                    first_order: 0.3,
                    scale: 1.2,
                    second_order: 0.07,
                    third_order: 0.011,
                    fourth_order: 0.001,
                },
                damping: GxtbRepulsionDamping {
                    primary_exponent: 1.5,
                    secondary_exponent: 2.068,
                    secondary_alpha_scale: 0.73,
                    secondary_weight: 2.0,
                },
            },
        ),
        cutoff: 3.0,
    }
}

#[test]
fn gxtb_periodic_repulsion_pair_energy_and_charge_potential_are_extensive() {
    // These are the same infinite one-dimensional chain. The primitive cell
    // has two self images at distance 2; the repeated cell has two images of
    // its off-diagonal pair at distance 2. No distance lies on the cutoff.
    let primitive_positions = array![[0.0, 0.0, 0.0]];
    let primitive_translations = array![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]];
    let repeated_positions = array![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let repeated_translations = array![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [-4.0, 0.0, 0.0]];
    let parameters = periodic_pair_parameters();
    let rep_alpha = [0.6];
    let rep_cn = [0.2];
    let cn = 0.81;
    let charge = 0.17;
    let rep_zeff = [1.5];
    let rep_q = [0.2];
    let law = GxtbRepulsionChargeLaw::linear(&rep_zeff, &rep_q);

    let mut primitive = GxtbRepulsionCache::new(1);
    update_repulsion_cache_with_convention(
        primitive_positions.view(),
        &[0],
        &[1],
        &[cn],
        &rep_alpha,
        &rep_cn,
        primitive_translations.view(),
        &parameters,
        &mut primitive,
        GxtbRepulsionImageConvention::PeriodicPairs,
    );
    let mut repeated = GxtbRepulsionCache::new(2);
    update_repulsion_cache_with_convention(
        repeated_positions.view(),
        &[0, 0],
        &[1, 1],
        &[cn, cn],
        &rep_alpha,
        &rep_cn,
        repeated_translations.view(),
        &parameters,
        &mut repeated,
        GxtbRepulsionImageConvention::PeriodicPairs,
    );

    // The independent reference here is the source pair count: two neighbors
    // at half weight give exactly one radial pair energy per primitive cell.
    let atomic_alpha = coordination_dependent_alpha(rep_alpha[0], rep_cn[0], cn);
    let pair = parameters.pairs[[0, 0]];
    let kernel = repulsion_pair_kernel(
        2.0,
        GxtbRepulsionPair {
            alpha: reduced_pair_alpha(atomic_alpha, atomic_alpha),
            r_offset: pair.r_offset,
            inverse: pair.inverse,
            damping: pair.damping,
        },
    );
    let zeff = law.scaled_effective_charge(0, charge);
    let dzeff = law.scaled_effective_charge_derivative(0, charge);
    let expected_energy = zeff * zeff * kernel;
    let expected_potential = 2.0 * zeff * dzeff * kernel;
    assert!(expected_energy > 1e-5);
    assert!(expected_potential.abs() > 1e-5);
    assert!((primitive.matrix[[0, 0]] - 2.0 * kernel).abs() < 1e-14);
    assert_eq!(repeated.matrix[[0, 0]], 0.0);
    assert_eq!(repeated.matrix[[1, 1]], 0.0);
    assert!((repeated.matrix[[0, 1]] - 2.0 * kernel).abs() < 1e-14);
    assert_eq!(repeated.matrix[[0, 1]], repeated.matrix[[1, 0]]);

    let primitive_energy = repulsion_energy(&[1], law, &[charge], &mut primitive);
    let repeated_energy = repulsion_energy(&[1, 1], law, &[charge, charge], &mut repeated);
    assert!((primitive_energy - expected_energy).abs() < 1e-13);
    assert!((0.5 * repeated_energy - primitive_energy).abs() < 1e-13);
    let mut atomwise = [0.0; 2];
    repulsion_energy_atomwise(
        &[1, 1],
        law,
        &[charge, charge],
        &mut repeated,
        &mut atomwise,
    );
    assert!(atomwise
        .iter()
        .all(|value| (*value - primitive_energy).abs() < 1e-13));

    let mut primitive_potential = [0.0];
    let mut repeated_potential = [0.0; 2];
    repulsion_charge_potential(
        &[1],
        law,
        &[charge],
        &mut primitive,
        &mut primitive_potential,
    );
    repulsion_charge_potential(
        &[1, 1],
        law,
        &[charge, charge],
        &mut repeated,
        &mut repeated_potential,
    );
    assert!((primitive_potential[0] - expected_potential).abs() < 1e-13);
    for value in repeated_potential {
        assert!((value - primitive_potential[0]).abs() < 1e-13);
    }

    let step = 1e-5;
    let plus = repulsion_energy(&[1], law, &[charge + step], &mut primitive);
    let minus = repulsion_energy(&[1], law, &[charge - step], &mut primitive);
    assert!((primitive_potential[0] - (plus - minus) / (2.0 * step)).abs() < 1e-10);
    for atom in 0..2 {
        let mut charges = [charge; 2];
        charges[atom] += step;
        let plus = repulsion_energy(&[1, 1], law, &charges, &mut repeated);
        charges[atom] -= 2.0 * step;
        let minus = repulsion_energy(&[1, 1], law, &charges, &mut repeated);
        assert!((repeated_potential[atom] - (plus - minus) / (2.0 * step)).abs() < 1e-10);
    }
}

#[test]
fn gxtb_repulsion_cache_invalidates_when_image_convention_changes() {
    let positions = array![[0.0, 0.0, 0.0]];
    let translations = array![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]];
    let parameters = periodic_pair_parameters();
    let update = |cache: &mut GxtbRepulsionCache, convention| {
        update_repulsion_cache_with_convention(
            positions.view(),
            &[0],
            &[1],
            &[0.81],
            &[0.6],
            &[0.2],
            translations.view(),
            &parameters,
            cache,
            convention,
        );
    };
    let mut cache = GxtbRepulsionCache::new(1);
    update(
        &mut cache,
        GxtbRepulsionImageConvention::ReleasedDoubleDiagonal,
    );
    let released = cache.matrix.clone();
    update(&mut cache, GxtbRepulsionImageConvention::PeriodicPairs);
    let physical = cache.matrix.clone();
    assert!(physical[[0, 0]] > 1e-5);
    assert_ne!(physical, released);
    assert!((released[[0, 0]] - 2.0 * physical[[0, 0]]).abs() < 1e-14);

    // No geometry, CN, cutoff, or table changes accompany either switch.
    update(
        &mut cache,
        GxtbRepulsionImageConvention::ReleasedDoubleDiagonal,
    );
    assert_eq!(cache.matrix, released);
    update(&mut cache, GxtbRepulsionImageConvention::PeriodicPairs);
    assert_eq!(cache.matrix, physical);
    update(&mut cache, GxtbRepulsionImageConvention::PeriodicPairs);
    assert_eq!(cache.matrix, physical);

    // The original API continues to select the explicitly retained audit.
    update_repulsion_cache(
        positions.view(),
        &[0],
        &[1],
        &[0.81],
        &[0.6],
        &[0.2],
        translations.view(),
        &parameters,
        &mut cache,
    );
    assert_eq!(cache.matrix, released);
}

#[test]
fn gxtb_periodic_repulsion_self_image_cn_and_strain_match_energy() {
    // H at this image spacing has erf argument -6.078 and its CN rounds to
    // zero. The source C radius CN_RCOV[5] = 0.923476885 gives nonzero CN
    // and strain response with exactly the same image geometry.
    let atomic_numbers = [6usize];
    let original = Structure::new(vec![Element::C], vec![Point3::origin()])
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(3.8, 0.2, 0.0, 0.0, 4.1, 0.1, 0.0, 0.0, 4.3)),
            PeriodicBoundary::Bulk,
        );
    let rep =
        crate::xtb::gxtb::model::RepulsionModel::from_gxtb_tables_for_elements(&atomic_numbers)
            .unwrap();
    let law = GxtbRepulsionChargeLaw::linear(&rep.element.rep_zeff, &rep.element.rep_q);
    let prepare = |structure: &Structure| {
        let translations =
            crate::xtb::gxtb::model::gxtb_lattice_translations(structure, 25.0).unwrap();
        let (cn, dc, dl) =
            crate::xtb::gxtb::model::gxtb_internal_coordination_numbers_with_derivatives(
                structure,
                translations.view(),
            )
            .unwrap();
        (translations, cn, dc, dl)
    };
    let positions = Array2::zeros((1, 3));
    let charges = [0.17];
    let energy = |structure: &Structure| {
        let (translations, cn, _, _) = prepare(structure);
        let mut cache = GxtbRepulsionCache::new(1);
        update_repulsion_cache_with_convention(
            positions.view(),
            &[0],
            &atomic_numbers,
            &cn,
            &rep.element.rep_alpha,
            &rep.element.rep_cn,
            translations.view(),
            &rep.parameters,
            &mut cache,
            GxtbRepulsionImageConvention::PeriodicPairs,
        );
        repulsion_energy(&atomic_numbers, law, &charges, &mut cache)
    };
    let (translations, cn, dc, dl) = prepare(&original);
    assert!(cn[0] > 0.0);
    assert!(dl.iter().any(|value| value.abs() > 1e-8));
    let zero = Array3::zeros((0, 0, 0));
    let evaluate = |with_cn_response| {
        let mut cache = GxtbRepulsionCache::new(1);
        let mut gradient = Array2::zeros((1, 3));
        let mut sigma = Array2::zeros((3, 3));
        let value = repulsion_gradient_sigma_with_convention(
            positions.view(),
            &[0],
            &atomic_numbers,
            &cn,
            if with_cn_response {
                dc.view()
            } else {
                zero.view()
            },
            if with_cn_response {
                dl.view()
            } else {
                zero.view()
            },
            &charges,
            zero.view(),
            zero.view(),
            &rep.element.rep_alpha,
            &rep.element.rep_cn,
            law,
            translations.view(),
            &rep.parameters,
            &mut cache,
            &mut gradient,
            &mut sigma,
            GxtbRepulsionDerivativeConvention::PeriodicPairEnergy,
        );
        assert!(gradient.iter().all(|value| value.abs() < 1e-14));
        (value, sigma)
    };
    let (actual, sigma) = evaluate(true);
    let (frozen_cn_energy, frozen_cn_sigma) = evaluate(false);
    assert!((actual - energy(&original)).abs() < 1e-12);
    assert_eq!(actual, frozen_cn_energy);
    assert!(actual.abs() > 1e-8);
    assert!(sigma.iter().any(|value| value.abs() > 1e-5));
    assert!(
        sigma
            .iter()
            .zip(frozen_cn_sigma.iter())
            .any(|(full, frozen)| (full - frozen).abs() > 1e-8),
        "CN strain response must be nonzero in the finite-difference fixture",
    );
    let step = 1e-5;
    for row in 0..3 {
        for col in 0..3 {
            let mut energies = [0.0; 2];
            for (side, delta) in [-step, step].into_iter().enumerate() {
                let mut moved = original.clone();
                let mut strain = Matrix3::<f64>::identity();
                strain[(row, col)] += delta;
                moved.lattice = Some(Lattice::new(
                    strain * original.lattice.as_ref().unwrap().vectors,
                ));
                energies[side] = energy(&moved);
            }
            let numerical = (energies[1] - energies[0]) / (2.0 * step);
            assert!(
                (sigma[[row, col]] - numerical).abs() < 1e-8,
                "periodic pair self-image strain ({row},{col}) analytic={} numerical={numerical}",
                sigma[[row, col]],
            );
        }
    }
}
