//! Mirror of `ref/tblite/test/unit/test_solvation_surface.f90`.

mod common;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array3};
use tblite::solvation::lebedev::GRID_SIZE;
use tblite::solvation::surface::SurfaceIntegrator;
use tblite::solvation::{get_vdw_rad_bondi, get_vdw_rad_cosmo, get_vdw_rad_d3};

use common::mstore::get_structure;

const AATOAU: Real = 1.889_726_124_620_440_4;
const THR2: Real = 1.490_116_119_384_765_6E-8;

fn radius_table(mol: &Structure, get_rad: fn(usize) -> Real) -> Vec<Real> {
    let max_z = mol
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .max()
        .unwrap_or(0);
    let mut rad = vec![0.0; max_z + 1];
    for izp in 1..=max_z {
        rad[izp] = get_rad(izp);
    }
    rad
}

fn test_numg(sasa: &SurfaceIntegrator, mol: &mut Structure) {
    let step = 1.0e-5;
    let (_, dsdr) = sasa.calculate_with_derivatives(mol).unwrap();
    let mut numg = Array3::zeros((3, mol.natoms, mol.natoms));

    for iat in 0..mol.natoms {
        for ic in 0..3 {
            mol.positions[iat][ic] += step;
            let sr = sasa.calculate(mol).unwrap();

            mol.positions[iat][ic] -= 2.0 * step;
            let sl = sasa.calculate(mol).unwrap();

            mol.positions[iat][ic] += step;
            for jat in 0..mol.natoms {
                numg[[ic, iat, jat]] = 0.5 * (sr[jat] - sl[jat]) / step;
            }
        }
    }

    for ic in 0..3 {
        for iat in 0..mol.natoms {
            for jat in 0..mol.natoms {
                let diff = (numg[[ic, iat, jat]] - dsdr[[ic, iat, jat]]).abs();
                assert!(
                    diff <= THR2,
                    "Surface derivative does not match finite difference at axis {ic}, atom {iat}, surface atom {jat}: got {:.16e}, finite-diff {:.16e}, diff {:.3e}",
                    dsdr[[ic, iat, jat]],
                    numg[[ic, iat, jat]],
                    diff
                );
            }
        }
    }
}

fn check_surface(surface: &Array1<Real>, r#ref: &[Real]) {
    for (iat, (&surface, &r#ref)) in surface.iter().zip(r#ref.iter()).enumerate() {
        let diff = (surface - r#ref).abs();
        assert!(
            diff <= THR2,
            "Surface area value does not match at atom {iat}: got {:.16e}, reference {:.16e}, diff {:.3e}",
            surface,
            r#ref,
            diff
        );
    }
}

fn check_norm2(surface: &Array1<Real>, r#ref: &[Real], thr: Real) {
    let norm = surface
        .iter()
        .zip(r#ref.iter())
        .map(|(&surface, &r#ref)| {
            let diff = (surface - r#ref).abs();
            diff * diff
        })
        .sum::<Real>()
        .sqrt();
    assert!(
        norm <= thr,
        "Surface area norm does not match: norm {:.16e}, threshold {:.16e}",
        norm,
        thr
    );
}

#[test]
fn test_mb01() {
    let mut mol = get_structure("MB16-43", "01");
    let probe = 1.4 * AATOAU;
    let nang = 110;
    #[rustfmt::skip]
    let r#ref = [
        1.98249964603498E+2, 9.34967918541344E+1, 7.26746425976157E+1,
        3.72308705072405E+1, 1.00057039498616E+2, 8.72703799995796E+1,
        1.75563553107864E+1, 5.79324044295481E+1, 9.81701754804677E-3,
        1.05256238904348E+2, 6.62363240313345E+1, 1.44944528018566E+2,
        3.33346853562456E+1, 5.79746582175529E+1, 6.69252984752073E+0,
        4.86484694486336E+1,
    ];

    let rad = radius_table(&mol, get_vdw_rad_d3);
    let sasa = SurfaceIntegrator::new(&mol, &rad, probe, nang, None, None).unwrap();
    let (surface, _) = sasa.calculate_with_derivatives(&mol).unwrap();

    check_surface(&surface, &r#ref);
    test_numg(&sasa, &mut mol);
}

#[test]
fn test_mb02() {
    let mut mol = get_structure("MB16-43", "02");
    let probe = 1.2 * AATOAU;
    let nang = 230;
    #[rustfmt::skip]
    let r#ref = [
        2.86084867868854E+1, 7.50937555534059E+1, 8.05879869880977E+1,
        8.24020440962820E+1, 6.48136730299052E+1, 1.97586791688521E+1,
        4.90632288004349E+1, 5.29220735596789E+1, 9.14599031786151E+1,
        1.38294851260743E+1, 9.02032751808618E+1, 1.13713659875286E+2,
        9.83820274680035E+1, 5.95926059359978E+1, 2.96614646358023E+0,
        1.44874751490690E+2,
    ];

    let rad = radius_table(&mol, get_vdw_rad_bondi);
    let sasa = SurfaceIntegrator::new(&mol, &rad, probe, nang, None, None).unwrap();
    let (surface, _) = sasa.calculate_with_derivatives(&mol).unwrap();

    check_surface(&surface, &r#ref);
    test_numg(&sasa, &mut mol);
}

#[test]
fn test_mb03() {
    let mut mol = get_structure("MB16-43", "03");
    let probe = 0.2 * AATOAU;
    let nang = 111;
    #[rustfmt::skip]
    let r#ref = [
        4.93447390726497E+1, 5.42387849176901E+1, 2.58043997374119E+1,
        3.26892803192176E+1, 1.27988010759842E+1, 9.45810634518707E+1,
        3.43532470377123E+1, 2.76341416140764E+1, 2.74903764017798E+1,
        2.85813017859723E+1, 7.99313005786035E+1, 1.26258175473983E+2,
        5.38016574162998E+1, 4.16287245622076E+1, 9.95930646536509E+1,
        2.36024718294637E+1,
    ];

    let rad = radius_table(&mol, get_vdw_rad_cosmo);
    let sasa = SurfaceIntegrator::new(&mol, &rad, probe, nang, None, None).unwrap();
    let (surface, _) = sasa.calculate_with_derivatives(&mol).unwrap();

    check_surface(&surface, &r#ref);
    test_numg(&sasa, &mut mol);
}

#[test]
fn test_mb04() {
    let mol = get_structure("MB16-43", "04");
    let probe = 1.4 * AATOAU;
    #[rustfmt::skip]
    let r#ref = [
        3.17888247611432E+1, 1.10843192696983E+2, 6.88322052202638E+1,
        1.14544539499935E+2, 1.70720777217273E+2, 3.13678106939536E+1,
        4.58475696363698E+1, 1.93179973492600E+2, 6.00038960472752E+1,
        6.11241830969292E+1, 4.51433358912678E+1, 9.79240755827738E+0,
        1.11790314288253E+2, 3.26024198194955E+1, 7.04914426556603E+1,
        7.70033482758105E+1,
    ];

    let rad = radius_table(&mol, get_vdw_rad_bondi);
    let mut surface = Array1::zeros(mol.natoms);
    for &iang in GRID_SIZE.iter() {
        let sasa = SurfaceIntegrator::new(&mol, &rad, probe, iang, None, None).unwrap();
        surface = sasa.calculate(&mol).unwrap();

        let this_thr = if iang > 1000 {
            0.1
        } else if iang > 250 {
            1.0
        } else if iang > 75 {
            10.0
        } else {
            continue;
        };
        check_norm2(&surface, &r#ref, this_thr);
    }

    check_surface(&surface, &r#ref);
}
