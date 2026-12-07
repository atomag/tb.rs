//! Parameter and source-precision regression tests.

use super::*;

#[test]
fn test_cl_h0_parameters_keep_fortran_evtoau_precision() {
    let params = Parameters::default();
    let evtoau = 1.0 / 27.21138505;

    assert!((params.selfenergy[17][0] - (-29.278781 * evtoau)).abs() < 1.0e-15);
    assert!((params.kcn[17][0] - (0.0617972 * evtoau)).abs() < 1.0e-18);
}
