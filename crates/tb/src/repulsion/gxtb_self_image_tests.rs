//! Energy-consistent self-image CN/strain response with explicit legacy audit.
use super::*;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};

#[test]
fn repulsion_self_image_cn_and_strain_match_energy_and_preserve_audit_mode() {
    let original = Structure::new(vec![Element::Hydrogen], vec![Point3::origin()])
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(3.8, 0.2, 0.0, 0.0, 4.1, 0.1, 0.0, 0.0, 4.3)),
            PeriodicBoundary::Bulk,
        );
    let rep = crate::xtb::gxtb::model::RepulsionModel::from_gxtb_tables_for_elements(&[1]).unwrap();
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
    let positions = ndarray::Array2::zeros((1, 3));
    let charges = [0.17];
    let energy = |structure: &Structure| {
        let (translations, cn, _, _) = prepare(structure);
        let mut cache = GxtbRepulsionCache::new(1);
        update_repulsion_cache(
            positions.view(),
            &[0],
            &[1],
            &cn,
            &rep.element.rep_alpha,
            &rep.element.rep_cn,
            translations.view(),
            &rep.parameters,
            &mut cache,
        );
        repulsion_energy(&[1], law, &charges, &mut cache)
    };
    let (translations, cn, dc, dl) = prepare(&original);
    let zero = ndarray::Array3::zeros((0, 0, 0));
    let evaluate = |convention| {
        let mut cache = GxtbRepulsionCache::new(1);
        let mut gradient = Array2::zeros((1, 3));
        let mut sigma = Array2::zeros((3, 3));
        let value = repulsion_gradient_sigma_with_convention(
            positions.view(),
            &[0],
            &[1],
            &cn,
            dc.view(),
            dl.view(),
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
            convention,
        );
        assert!(gradient.iter().all(|g| g.abs() < 1e-14));
        (value, sigma)
    };
    let (actual, sigma) = evaluate(GxtbRepulsionDerivativeConvention::EnergyConsistent);
    let (released, legacy) = evaluate(GxtbRepulsionDerivativeConvention::HalfWeightedSelfImages);
    assert!((actual - energy(&original)).abs() < 1e-12);
    assert_eq!(actual, released);
    assert!(sigma.iter().any(|v| v.abs() > 1e-5));
    for (v, historical) in sigma.iter().zip(legacy.iter()) {
        assert!((v - 2.0 * historical).abs() < 1e-13);
    }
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
                "self-image strain ({row},{col}) analytic={} numerical={numerical}",
                sigma[[row, col]]
            );
        }
    }
}
