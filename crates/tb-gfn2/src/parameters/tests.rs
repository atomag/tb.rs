//! Parameter and source-precision regression tests.

/// Number of shells per element Z=1-86 (from Fortran nshell)
const NSHELL: [usize; 86] = [
    1, 2, 2, 2, 2, 2, 2, 2, 2, 3, // H-Ne (1-10)
    2, 3, 3, 3, 3, 3, 3, 3, 2, 3, // Na-Ca (11-20)
    3, 3, 3, 3, 3, 3, 3, 3, 3, 2, // Sc-Zn (21-30)
    3, 3, 3, 3, 3, 3, 2, 3, 3, 3, // Ga-Kr (31-40)
    3, 3, 3, 3, 3, 3, 3, 3, 2, 3, // Rb-Cd (41-50)
    3, 3, 3, 3, 3, 3, 2, 3, 3, 3, // In-Xe (51-60)
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, // Cs-Hf (61-70)
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, // Ta-Os (71-80)
    3, 3, 3, 2, 2, 2, // Ir-Rn (81-86)
];

use super::*;

#[test]
fn test_gfn2_defaults() {
    let params = Parameters::default();

    // Check D4 parameters
    assert!((params.s6 - 1.0).abs() < 1e-6);
    assert!((params.s8 - 2.7).abs() < 1e-4);
    assert!((params.a1 - 0.52).abs() < 1e-4);
    assert!((params.a2 - 5.0).abs() < 1e-4);
}

#[test]
fn test_heavy_element_params_nonzero() {
    let params = Parameters::default();

    // Test that heavy elements have repulsion parameters
    // Gold (Z=79) - arrays are 0-indexed
    assert!(
        params.rep_alpha[79 - 1] > 0.0,
        "Au rep_alpha should be positive, got {}",
        params.rep_alpha[79 - 1]
    );
    assert!(
        params.rep_zeff[79 - 1] > 0.0,
        "Au rep_zeff should be positive, got {}",
        params.rep_zeff[79 - 1]
    );

    // Radon (Z=86)
    assert!(
        params.rep_alpha[86 - 1] > 0.0,
        "Rn rep_alpha should be positive"
    );
    assert!(
        params.rep_zeff[86 - 1] > 0.0,
        "Rn rep_zeff should be positive"
    );
}

#[test]
fn test_nshell_array() {
    // Verify NSHELL array has correct values for key elements
    assert_eq!(NSHELL[0], 1); // H has 1 shell
    assert_eq!(NSHELL[5], 2); // C has 2 shells
    assert_eq!(NSHELL[9], 3); // Ne has 3 shells
    assert_eq!(NSHELL[25], 3); // Fe has 3 shells
    assert_eq!(NSHELL[78], 3); // Au has 3 shells
}

#[test]
fn test_all_elements_have_selfenergy() {
    // Comprehensive test that verifies ALL elements Z=1-86 have non-zero self-energy values
    let params = Parameters::default();

    for z in 1..=86 {
        let nshell = NSHELL[z - 1];
        let mut has_nonzero = false;

        for shell in 0..nshell {
            let val = params.selfenergy[z][shell];
            // Check that self-energy is non-zero
            if val != 0.0 {
                has_nonzero = true;
                assert!(
                    val.is_finite(),
                    "Element Z={} shell {} has invalid self-energy",
                    z,
                    shell
                );
            }
        }

        assert!(
            has_nonzero,
            "Element Z={} has all zero self-energy values!",
            z
        );
    }
}

#[test]
fn test_all_elements_have_kcn() {
    // Test that all elements have kcn parameters (may be zero for some)
    let params = Parameters::default();

    for z in 1..=86 {
        let nshell = NSHELL[z - 1];
        // Just verify we can access the kcn values without panicking
        for shell in 0..nshell {
            let _val = params.kcn[z][shell];
        }
    }
}

#[test]
fn test_all_elements_have_shpoly() {
    // Test that all elements have shpoly parameters
    let params = Parameters::default();

    for z in 1..=86 {
        let nshell = NSHELL[z - 1];
        for shell in 0..nshell {
            let _val = params.shpoly[z][shell];
        }
    }
}

#[test]
fn test_all_elements_have_refocc() {
    // Test that all elements have reference occupation numbers
    let params = Parameters::default();

    for z in 1..=86 {
        let nshell = NSHELL[z - 1];
        let mut total_occ = 0.0;
        for shell in 0..nshell {
            total_occ += params.refocc[z][shell];
        }
        // Total occupation should be roughly consistent with element's electron count
        // This is a loose check - just ensure we have some values
        assert!(
            total_occ >= 0.0,
            "Element Z={} has negative total occupation: {}",
            z,
            total_occ
        );
    }
}

#[test]
fn test_specific_elements_selfenergy() {
    // Test that specific important elements have the expected self-energy values
    let params = Parameters::default();

    // Hydrogen (Z=1)
    assert!(
        (params.selfenergy[1][0] - (-0.39348276)).abs() < 1e-6,
        "H selfenergy mismatch: got {}",
        params.selfenergy[1][0]
    );

    // Carbon (Z=6)
    assert!(
        (params.selfenergy[6][0] - (-0.51342194)).abs() < 1e-6,
        "C s-shell selfenergy mismatch: got {}",
        params.selfenergy[6][0]
    );
    assert!(
        (params.selfenergy[6][1] - (-0.36981918)).abs() < 1e-6,
        "C p-shell selfenergy mismatch: got {}",
        params.selfenergy[6][1]
    );

    // Gold (Z=79)
    assert!(
        (params.selfenergy[79][0] - (-0.35200704)).abs() < 1e-6,
        "Au s-shell selfenergy mismatch: got {}",
        params.selfenergy[79][0]
    );
    assert!(
        (params.selfenergy[79][1] - (-0.28254909)).abs() < 1e-6,
        "Au p-shell selfenergy mismatch: got {}",
        params.selfenergy[79][1]
    );
    assert!(
        (params.selfenergy[79][2] - 0.03246432).abs() < 1e-6,
        "Au d-shell selfenergy mismatch: got {}",
        params.selfenergy[79][2]
    );
}

#[test]
fn test_cl_h0_parameters_keep_fortran_evtoau_precision() {
    let params = Parameters::default();
    let evtoau = 1.0 / 27.21138505;

    assert!((params.selfenergy[17][0] - (-29.278781 * evtoau)).abs() < 1.0e-15);
    assert!((params.kcn[17][0] - (0.0617972 * evtoau)).abs() < 1.0e-18);
}
