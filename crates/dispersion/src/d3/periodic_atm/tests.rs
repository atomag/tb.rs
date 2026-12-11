use super::*;
use mctc::io::{Element, Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3};

#[test]
fn combined_power_fallback_retains_extreme_finite_geometry() {
    for exponent in [16.0, 600.0] {
        let reference = atm::geometry_terms(0.0004, 10000.0, 10000.0, 64.0, exponent);
        for invalid in [0.0, Real::INFINITY, Real::NAN] {
            let actual = geometry(0.0004, 10000.0, 10000.0, 64.0, exponent, invalid);
            assert_eq!(actual.0, reference.0);
            assert_eq!(actual.1, reference.1);
            assert_eq!(actual.2, reference.2);
            assert!(actual.3.is_finite());
        }
    }
}

#[test]
fn power_lookup_limits_use_complete_uncached_path() {
    let mol = Structure::new(vec![Element::H], vec![Point3::origin()])
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
    assert!(translation_differences(&mol, &[]).is_none());
    assert!(translation_differences(&mol, &vec![[0.0; 3]; 513]).is_none());
    assert!(translation_differences(&mol, &[[0.0; 3], [0.0; 3]]).is_none());
    assert!(translation_differences(&mol, &[[0.4, 0.0, 0.0]]).is_none());
    let translations = [[0.0; 3], [8.0, 0.0, 0.0], [-8.0, 0.0, 0.0]];
    let table = translation_differences(&mol, &translations).unwrap();
    assert_eq!(table, [0, 1, 2, 2, 0, usize::MAX, 1, usize::MAX, 0]);
    let model = D3Model::new(&mol).unwrap();
    let cached = neighbors(0, &mol, &translations, 100.0, &model, 16.0 / 3.0, true);
    let plain = neighbors(0, &mol, &translations, 100.0, &model, 16.0 / 3.0, false);
    assert_eq!(cached.images.len(), plain.images.len());
    assert!(plain.powers.is_empty());
    assert_eq!(cached.powers[0], 0.0);
    for image in &cached.images {
        assert_eq!(cached.powers[image.translation], image.power);
    }
    for (a, b) in cached.images.iter().zip(&plain.images) {
        assert_eq!(a.vector, b.vector);
        assert_eq!(a.r2, b.r2);
    }
}
