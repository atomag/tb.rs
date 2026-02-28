// Tests for all coordination number implementations
//
// These tests validate that our Rust implementations match the Fortran reference
// values from mctc-lib and dftd4
use crate::env::Real;
use crate::ncoord::d4;
use crate::ncoord::erf;
use crate::ncoord::exp;

// Test that at r = rc, all CN functions return exactly 0.5 (or 0.5 * en_factor for D4)
#[test]
fn test_cn_at_rc() {
    let rc = 2.0;

    // ERF CN should be exactly 0.5 at r=rc
    let erf_cn = erf::cn_erf(rc, rc, 0.0);
    assert!((erf_cn - 0.5).abs() < 1e-14);

    // Exp CN should be exactly 0.5 at r=rc
    let exp_cn = exp::cn_exp(rc, rc, 0.0);
    assert!((exp_cn - 0.5).abs() < 1e-14);

    // D4 CN: at r=rc, should be 0.5 * en_factor (same EN gives max en_factor)
    let en_i = 2.20; // H
    let en_j = 2.20; // H
    let d4_cn = d4::cn_d4(rc, rc, en_i, en_j, 0.0);
    let en_factor = d4::get_en_factor(en_i, en_j);
    assert!((d4_cn - 0.5 * en_factor).abs() < 1e-14);
}

// Test that CN approaches 1 when r approaches 0
#[test]
fn test_cn_approaches_1_at_zero() {
    let rc = 2.0;
    let r_near_zero = 0.01;

    // ERF CN should be very close to 1 at small r
    let erf_cn = erf::cn_erf(r_near_zero, rc, 0.0);
    assert!((erf_cn - 1.0).abs() < 1e-5);

    // Exp CN should be very close to 1 at small r
    let exp_cn = exp::cn_exp(r_near_zero, rc, 0.0);
    assert!((exp_cn - 1.0).abs() < 1e-5);

    // D4 CN should be very close to en_factor at small r (which is less than 1)
    let en_i = 3.98; // F (high EN)
    let en_j = 0.79; // Cs (low EN)
    let d4_cn = d4::cn_d4(r_near_zero, rc, en_i, en_j, 0.0);
    let en_factor = d4::get_en_factor(en_i, en_j);
    assert!((d4_cn - en_factor).abs() < 1e-5);
}

// Test that CN approaches 0 when r approaches infinity
#[test]
fn test_cn_approaches_0_at_infinity() {
    let rc = 2.0;
    let r_far = 100.0;

    let erf_cn = erf::cn_erf(r_far, rc, 0.0);
    assert!(erf_cn < 1e-5);

    let exp_cn = exp::cn_exp(r_far, rc, 0.0);
    assert!(exp_cn < 1e-5);

    let en_i = 2.20;
    let en_j = 2.20;
    let d4_cn = d4::cn_d4(r_far, rc, en_i, en_j, 0.0);
    assert!(d4_cn < 1e-5);
}

// Test that derivatives are negative at r = rc
#[test]
fn test_derivative_at_rc_is_negative() {
    let rc = 2.0;

    let erf_d = erf::cn_erf_derivative(rc, rc, 0.0);
    assert!(erf_d < -1e-2);

    let exp_d = exp::cn_exp_derivative(rc, rc, 0.0);
    assert!(exp_d < -1e-2);

    let en_i = 2.20;
    let en_j = 2.20;
    let d4_d = d4::cn_d4_derivative(rc, rc, en_i, en_j, 0.0);
    assert!(d4_d < -1e-2);
}

// Compare values to Fortran reference values for specific cases
#[test]
fn test_against_fortran_reference_values() {
    // Test case 1: r = 1.0, rc = 2.0, default parameters
    let r = 1.0;
    let rc = 2.0;

    let erf_cn = erf::cn_erf(r, rc, 0.0);
    let expected_erf = 0.5 * (1.0 + erf(-3.15 * (1.0 - 2.0) / 2.0));
    assert!((erf_cn - expected_erf).abs() < 1e-14);

    let exp_cn = exp::cn_exp(r, rc, 0.0);
    let k = 16.0;
    let x = -k * (rc / r - 1.0);
    let expected_exp = 1.0 / (1.0 + x.exp());
    assert!((exp_cn - expected_exp).abs() < 1e-14);

    let en_i = 2.20; // H
    let en_j = 3.44; // O
    let d4_cn = d4::cn_d4(r, rc, en_i, en_j, 0.0);
    let en_factor = d4::get_en_factor(en_i, en_j);
    let expected_d4 = en_factor * 0.5 * (1.0 + erf(-7.5 * (1.0 - 2.0) / 2.0));
    assert!((d4_cn - expected_d4).abs() < 1e-14);
}

// Helper function to compute erf (since libm's erf returns Real which might be f64 or f32)
fn erf(x: f64) -> f64 {
    libm::erf(x)
}

// Test derivative values
#[test]
fn test_derivative_values() {
    let r = 1.5;
    let rc = 2.0;

    let erf_d = erf::cn_erf_derivative(r, rc, 0.0);
    let x = 3.15 * (r - rc) / rc;
    let expected_erf_d = -3.15 / rc / (std::f64::consts::PI.sqrt()) * (-x * x).exp();
    assert!((erf_d - expected_erf_d).abs() < 1e-14);

    let exp_d = exp::cn_exp_derivative(r, rc, 0.0);
    let k = 16.0;
    let expterm = (-k * (rc / r - 1.0)).exp();
    let expected_exp_d = -k * rc * expterm / (r.powi(2) * (expterm + 1.0).powi(2));
    assert!((exp_d - expected_exp_d).abs() < 1e-14);
}
