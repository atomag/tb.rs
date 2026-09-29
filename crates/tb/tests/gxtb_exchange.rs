#![cfg(feature = "gxtb-audit")]

//! Default g-xTB exchange contracts.
//!
//! These tests pin the paper equations and a compact set of released-table and
//! derivative boundaries used by production. Decompiler archaeology and
//! intermediate recovery probes live in `gxtb_exchange_audit.rs` behind the
//! `diagnostic-tests` feature.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array2};
use tb::basis::r#type::Cgto;
use tb::basis::BasisSet;
use tb::xtb::gxtb;
use tb::xtb::gxtb::exchange::mulliken::{
    gxtb_bocorr_damping_matrix, gxtb_bocorr_damping_matrix_periodic_images,
    gxtb_mfx_average_exponent, gxtb_mfx_shell_hardness, mfx_average, mfx_fock_matrix_compact,
    mfx_screened_gamma, mfx_screened_gamma_radial_derivative,
};
use tb::xtb::gxtb::exchange::onsite::{
    gxtb_ofx_lambda_from_onecenter_table, gxtb_onecenter_exchange_integral, ofx_dual_density,
    ofx_energy_from_dual_density, ofx_fock_from_dual_density,
};

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.1e}"
    );
}

fn single_atom_sp_basis() -> BasisSet {
    let structure = Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)])
        .expect("oxygen fixture");
    BasisSet::from_atom_cgtos(
        &structure,
        vec![vec![
            Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.4],
                coefficients: vec![1.0],
                gamma: 0.0,
            },
            Cgto {
                angular: 1,
                nprim: 1,
                exponents: vec![0.8],
                coefficients: vec![1.0],
                gamma: 0.0,
            },
        ]],
    )
    .expect("single-atom sp basis")
}

fn direct_mfx_fock_eq_153(
    overlap: ndarray::ArrayView2<'_, Real>,
    density: ndarray::ArrayView2<'_, Real>,
    gamma: ndarray::ArrayView2<'_, Real>,
) -> Array2<Real> {
    let nao = overlap.nrows();
    let mut fock = Array2::zeros((nao, nao));
    for mu in 0..nao {
        for nu in 0..nao {
            let mut contracted = 0.0;
            for kappa in 0..nao {
                for lambda in 0..nao {
                    contracted += overlap[[mu, lambda]]
                        * density[[lambda, kappa]]
                        * overlap[[kappa, nu]]
                        * (gamma[[mu, kappa]]
                            + gamma[[mu, nu]]
                            + gamma[[lambda, kappa]]
                            + gamma[[lambda, nu]]);
                }
            }
            fock[[mu, nu]] = -0.125 * contracted;
        }
    }
    fock
}

#[test]
fn mfx_screened_gamma_matches_si_eq_149() {
    let parameters = gxtb::exchange::mulliken::Kernel {
        fock_exchange_fraction: 0.22,
        range_separation: 0.35,
        screening_intercept: 0.44,
        screening_reference_distance_slope: 0.07,
        radial_power: 1.0,
    };
    let distance = 1.780_449_381_476_485_5;
    let reference_distance = 1.65;
    let oxygen_p = gxtb_mfx_shell_hardness(8, 1).expect("oxygen p hardness");
    let hydrogen_s = gxtb_mfx_shell_hardness(1, 0).expect("hydrogen s hardness");
    let xi = gxtb_mfx_average_exponent(8, 1)
        .expect("oxygen p exponent")
        .max(gxtb_mfx_average_exponent(1, 0).expect("hydrogen s exponent"));
    let average = mfx_average(oxygen_p, hydrogen_s, xi);
    let expected = (parameters.fock_exchange_fraction
        + (1.0 - parameters.fock_exchange_fraction)
            * libm::erf(parameters.range_separation * distance))
        / (distance
            + (-(parameters.screening_intercept
                + parameters.screening_reference_distance_slope * reference_distance)
                * distance)
                .exp()
                / average);

    let actual = mfx_screened_gamma(
        distance,
        reference_distance,
        oxygen_p,
        hydrogen_s,
        xi,
        parameters,
    )
    .expect("SI Eq. 149");

    assert_close(actual, expected, 1.0e-15, "SI Eq. 149 gamma_MFX");
}

#[test]
fn mfx_screened_gamma_derivative_matches_central_difference() {
    let parameters = gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults();
    let distance = 2.15;
    let reference_distance = 3.4;
    let shell_u_i = 0.73;
    let shell_u_j = 0.51;
    let xi = 1.37;
    let step = 1.0e-6;

    let analytic = mfx_screened_gamma_radial_derivative(
        distance,
        reference_distance,
        shell_u_i,
        shell_u_j,
        xi,
        parameters,
    )
    .expect("SI Eq. 149 derivative");
    let plus = mfx_screened_gamma(
        distance + step,
        reference_distance,
        shell_u_i,
        shell_u_j,
        xi,
        parameters,
    )
    .expect("plus displacement");
    let minus = mfx_screened_gamma(
        distance - step,
        reference_distance,
        shell_u_i,
        shell_u_j,
        xi,
        parameters,
    )
    .expect("minus displacement");

    assert_close(
        analytic,
        (plus - minus) / (2.0 * step),
        2.0e-10,
        "SI Eq. 149 radial derivative",
    );
}

#[test]
fn mfx_compact_contraction_matches_si_eq_153() {
    let overlap = array![[1.0, 0.18, -0.07], [0.18, 1.0, 0.24], [-0.07, 0.24, 1.0]];
    let density = array![[0.82, -0.11, 0.07], [-0.11, 0.53, 0.19], [0.07, 0.19, 0.31]];
    let gamma = array![[0.74, 0.29, 0.21], [0.29, 0.62, 0.34], [0.21, 0.34, 0.58]];
    let direct = direct_mfx_fock_eq_153(overlap.view(), density.view(), gamma.view());
    let compact =
        mfx_fock_matrix_compact(overlap.view(), density.view(), gamma.view()).expect("Eq. 153");

    for ((mu, nu), &actual) in compact.indexed_iter() {
        assert_close(
            actual,
            direct[[mu, nu]],
            1.0e-13,
            &format!("SI Eq. 153 F({mu},{nu})"),
        );
    }
}

#[test]
fn ofx_dual_density_matches_si_eq_156() {
    let overlap = array![[1.0, 0.18, -0.05], [0.18, 1.0, 0.31], [-0.05, 0.31, 1.0]];
    let density = array![[0.92, -0.14, 0.08], [-0.14, 0.71, 0.27], [0.08, 0.27, 0.43]];
    let actual = ofx_dual_density(overlap.view(), density.view()).expect("Eq. 156");
    let expected = (density.dot(&overlap) + overlap.dot(&density)) * 0.5;

    for ((mu, nu), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[mu, nu]],
            1.0e-15,
            &format!("SI Eq. 156 P_tilde({mu},{nu})"),
        );
    }
}

#[test]
fn ofx_energy_matches_si_eq_155() {
    let basis = single_atom_sp_basis();
    let dual_density = array![
        [0.8, 0.1, -0.2, 0.05],
        [0.1, 0.6, 0.03, -0.04],
        [-0.2, 0.03, 0.7, 0.08],
        [0.05, -0.04, 0.08, 0.5]
    ];
    let lambda = array![
        [0.0, 0.4, 0.5, 0.6],
        [0.4, 1.1, 0.2, 0.3],
        [0.5, 0.2, 1.2, 0.25],
        [0.6, 0.3, 0.25, 1.3]
    ];
    let actual =
        ofx_energy_from_dual_density(&basis, dual_density.view(), lambda.view()).expect("Eq. 155");

    assert_close(
        actual,
        0.753_853_333_333_333_3,
        1.0e-15,
        "SI Eq. 155 onsite energy",
    );
}

#[test]
fn ofx_fock_matches_rendered_si_eq_159() {
    let basis = single_atom_sp_basis();
    let overlap = array![
        [1.0, 0.12, -0.04, 0.07],
        [0.12, 1.0, 0.21, -0.16],
        [-0.04, 0.21, 1.0, 0.19],
        [0.07, -0.16, 0.19, 1.0]
    ];
    let density = array![
        [0.8, 0.1, -0.2, 0.05],
        [0.1, 0.6, 0.03, -0.04],
        [-0.2, 0.03, 0.7, 0.08],
        [0.05, -0.04, 0.08, 0.5]
    ];
    let lambda = array![
        [0.0, 0.4, 0.5, 0.6],
        [0.4, 1.1, 0.2, 0.3],
        [0.5, 0.2, 1.2, 0.25],
        [0.6, 0.3, 0.25, 1.3]
    ];
    let dual_density = ofx_dual_density(overlap.view(), density.view()).expect("Eq. 156");
    let fock =
        ofx_fock_from_dual_density(&basis, overlap.view(), dual_density.view(), lambda.view())
            .expect("Eq. 159");

    for &(mu, nu, expected) in &[
        (0, 1, 0.136_725_0),
        (1, 2, 0.207_923_4),
        (2, 3, 0.227_001_2),
        (3, 0, 0.064_852_5),
    ] {
        assert_close(
            fock[[mu, nu]],
            expected,
            1.0e-15,
            &format!("SI Eq. 159 F({mu},{nu})"),
        );
    }
}

#[test]
fn onecenter_exchange_table_drives_lambda_builder() {
    assert_close(
        gxtb_onecenter_exchange_integral(8, 0, 1).expect("O(s,p)"),
        0.163_099_9,
        1.0e-16,
        "released O one-center exchange",
    );
    assert_close(
        gxtb_onecenter_exchange_integral(8, 1, 1).expect("O(p,p)"),
        0.039_991_1,
        1.0e-16,
        "released O p,p exchange",
    );

    let structure = Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)])
        .expect("oxygen fixture");
    let lambda = gxtb_ofx_lambda_from_onecenter_table(&structure, &single_atom_sp_basis(), 0.15)
        .expect("table-backed lambda");
    assert_close(lambda[[0, 1]], 0.15 * 0.163_099_9, 1.0e-16, "Lambda(s,p)");
    assert_close(lambda[[1, 2]], 0.15 * 0.039_991_1, 1.0e-16, "Lambda(px,py)");
}

#[test]
fn periodic_bocorr_central_image_reduces_to_finite_formula() {
    let positions = array![[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let radii = array![[0.0, 1.2, 1.3], [1.2, 0.0, 1.0], [1.3, 1.0, 0.0]];
    let strengths = array![[0.4, 2.0, 1.5], [2.0, 0.6, 0.9], [1.5, 0.9, 0.8]];
    let widths = array![[0.9, 0.5, 0.4], [0.5, 1.1, 0.7], [0.4, 0.7, 1.2]];
    let translations = array![[0.0, 0.0, 0.0]];
    let periodic = gxtb_bocorr_damping_matrix_periodic_images(
        positions.view(),
        translations.view(),
        radii.view(),
        strengths.view(),
        widths.view(),
        0.8,
    )
    .expect("periodic BO correction");
    let finite = gxtb_bocorr_damping_matrix(
        positions.view(),
        radii.view(),
        strengths.view(),
        widths.view(),
        0.8,
    )
    .expect("finite BO correction");

    for ((iat, jat), &value) in periodic.indexed_iter() {
        assert_close(
            value,
            finite[[iat, jat]],
            1.0e-15,
            &format!("BO correction ({iat},{jat})"),
        );
    }
}
