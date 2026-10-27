use super::*;
use mctc::io::{Element, Lattice, PeriodicBoundary};
use nalgebra::{Point3, Vector3};

// Exact saved LiC6 lattice, with a synthetic noncoincident neutral pair.
fn support_structure(strain: f64) -> Structure {
    let cell = Matrix3::from_columns(&[
        Vector3::new(
            13.265694713538023,
            0.6575494100546735,
            -0.0029832619365796524,
        ),
        Vector3::new(
            -6.063608318356282,
            9.957759731350542,
            -0.0002729779893953705,
        ),
        Vector3::new(
            -0.0029656072079313196,
            -0.0019027067478368657,
            9.357065840205166,
        ),
    ]) * (1.0 + strain);
    Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::origin(),
            Point3::new(5.9, 4.7, 4.4) * (1.0 + strain),
        ],
    )
    .unwrap()
    .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk)
}

#[test]
fn gxtb_shell_ewald_support_matches_converged_scalar() {
    let mut old_error = 0.0_f64;
    let mut new_error = 0.0_f64;
    let mut domains = Vec::new();
    for strain in [-6.25e-6, 0.0, 6.25e-6] {
        let structure = support_structure(strain);
        let physical =
            build_shell_periodic_geometry_with_convergence(&structure, GXTB_EWALD_CONVERGENCE)
                .unwrap()
                .unwrap();
        let historical = build_shell_periodic_geometry(&structure).unwrap().unwrap();
        let reference = build_shell_periodic_geometry_with_convergence(&structure, 1e-15)
            .unwrap()
            .unwrap();
        assert_eq!(
            physical.alpha, historical.alpha,
            "alpha selection must remain unchanged"
        );
        domains.push((
            physical.alpha,
            historical.dtrans.ncols(),
            historical.rtrans.ncols(),
        ));
        let volume = structure
            .lattice
            .as_ref()
            .unwrap()
            .vectors
            .determinant()
            .abs();
        for displacement in [
            [0.0, 0.0, 0.0],
            [1.1, -0.7, 2.3],
            [3.8, 2.2, -1.9],
            [5.9, 4.7, 4.4],
        ] {
            let vec = displacement.map(|x| x * (1.0 + strain));
            let scalar = |geometry: &ShellPeriodicGeometry| {
                // rcut=0 isolates the scalar Ewald Green function from Hubbard screening.
                amat_dir_3d(vec, 0.4, 2.0, None, 0.0, geometry.alpha, &geometry.dtrans)
                    + amat_rec_3d(vec, volume, geometry.alpha, &geometry.rtrans)
            };
            let truth = scalar(&reference);
            old_error = old_error.max((scalar(&historical) - truth).abs());
            new_error = new_error.max((scalar(&physical) - truth).abs());
        }
    }
    eprintln!("shell support old={old_error:e} physical={new_error:e} domains={domains:?}");
    assert!(
        old_error > 1e-12,
        "fixture must expose loose legacy summation"
    );
    assert!(
        new_error < 1e-13,
        "physical summation must agree with enlarged support"
    );
}

#[test]
fn gxtb_shell_screened_neutral_contraction_matches_enlarged_support() {
    // This full screened contraction retains the original 1e-10 red-fixture
    // discriminator; the unscreened Green-function test above has a smaller tail.
    let q = Array1::from_vec(vec![1.0, -1.0]);
    let mut legacy_error = 0.0_f64;
    let mut physical_error = 0.0_f64;
    let mut energies = [Vec::new(), Vec::new(), Vec::new()];
    for strain in [-6.25e-6, 0.0, 6.25e-6] {
        let structure = support_structure(strain);
        let calc = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
        for (index, convergence) in [EWD_TOL, GXTB_EWALD_CONVERGENCE, 1e-15]
            .into_iter()
            .enumerate()
        {
            let mut cache = ShellCoulombCache::new_with_ewald_convergence(
                &calc.coulomb,
                &structure,
                &calc.basis,
                convergence,
            )
            .unwrap();
            energies[index].push(cache.energy(&q).unwrap());
        }
        let last = energies[2].len() - 1;
        legacy_error = legacy_error.max((energies[0][last] - energies[2][last]).abs());
        physical_error = physical_error.max((energies[1][last] - energies[2][last]).abs());
    }
    let curvature = |e: &[f64]| e[0] + e[2] - 2.0 * e[1];
    let legacy_jump = (curvature(&energies[0]) - curvature(&energies[2])).abs();
    let physical_jump = (curvature(&energies[1]) - curvature(&energies[2])).abs();
    eprintln!("screened neutral support old={legacy_error:e} physical={physical_error:e} old_jump={legacy_jump:e} physical_jump={physical_jump:e}");
    assert!(
        legacy_error > 1e-10,
        "screened fixture must expose legacy support"
    );
    assert!(
        physical_error < 1e-13,
        "screened energy must match enlarged support"
    );
    assert!(
        legacy_jump > 1e-10,
        "fixture must cross a support discontinuity"
    );
    assert!(
        physical_jump < 1e-13,
        "support discontinuity must be removed"
    );
}

#[test]
fn gxtb_shell_cache_preserves_support_on_rebuild_and_gpu_geometry() {
    let structure = support_structure(6.25e-6);
    let calc = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
    let mut legacy = ShellCoulombCache::new(&calc.coulomb, &structure, &calc.basis).unwrap();
    let mut physical = ShellCoulombCache::new_gxtb(&calc.coulomb, &structure, &calc.basis).unwrap();
    assert_eq!(legacy.ewald_convergence, EWD_TOL);
    assert_eq!(physical.ewald_convergence, GXTB_EWALD_CONVERGENCE);
    let difference = legacy
        .amat
        .iter()
        .zip(physical.amat.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        difference > 1e-10,
        "fixture must distinguish support policies: {difference:e}"
    );
    let shifted = support_structure(-6.25e-6);
    let fresh = ShellCoulombCache::new_gxtb(&calc.coulomb, &shifted, &calc.basis).unwrap();
    // Exercise geometry invalidation before a full matrix rebuild.
    let invalidated = physical.periodic_geometry(&shifted).unwrap().unwrap();
    assert_eq!(
        invalidated.dtrans,
        fresh.periodic_geometry.as_ref().unwrap().dtrans
    );
    assert_eq!(
        invalidated.rtrans,
        fresh.periodic_geometry.as_ref().unwrap().rtrans
    );
    physical
        .rebuild_in_place(&calc.coulomb, &shifted, &calc.basis)
        .unwrap();
    assert_eq!(physical.amat, fresh.amat);
    assert_eq!(physical.ewald_convergence, GXTB_EWALD_CONVERGENCE);
    legacy
        .rebuild_in_place(&calc.coulomb, &shifted, &calc.basis)
        .unwrap();
    let legacy_fresh = ShellCoulombCache::new(&calc.coulomb, &shifted, &calc.basis).unwrap();
    assert_eq!(legacy.amat, legacy_fresh.amat);
    let compact = periodic_shell_coulomb_geometry_f32(&shifted).unwrap();
    let geometry = fresh.periodic_geometry.as_ref().unwrap();
    assert_eq!(compact.alpha, geometry.alpha as f32);
    assert_eq!(compact.direct_translations.len(), geometry.dtrans.ncols());
    assert_eq!(
        compact.reciprocal_translations.len(),
        geometry.rtrans.ncols()
    );
    for (actual, column) in compact
        .direct_translations
        .iter()
        .zip(geometry.dtrans.columns())
    {
        assert_eq!(
            &actual[..3],
            &[column[0] as f32, column[1] as f32, column[2] as f32]
        );
    }
    for (actual, column) in compact
        .reciprocal_translations
        .iter()
        .zip(geometry.rtrans.columns())
    {
        assert_eq!(
            &actual[..3],
            &[column[0] as f32, column[1] as f32, column[2] as f32]
        );
    }
}
