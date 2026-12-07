// Coordination number counting functions against the mctc-lib/dftd4 formulas.
use crate::ncoord::d4;
use crate::ncoord::erf;
use crate::ncoord::exp;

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

    let d4_d = d4::cn_d4_derivative(2.0, 2.0, 2.20, 2.20, 0.0);
    assert!(d4_d < -1e-2);
}
