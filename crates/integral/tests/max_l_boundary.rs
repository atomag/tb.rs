//! The MAX_L = 7 angular-momentum boundary.
//! Confirms l = 7 is accepted and computes, and l = 8 fails *cleanly* with a
//! descriptive error rather than panicking or producing silent garbage.

use integral::{Basis, IntegralError, Shell};

#[test]
fn l7_is_accepted_and_computes() {
    // j shell (l = 7): construction succeeds and overlap runs without panic.
    let sh = Shell::new(7, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap();
    assert_eq!(sh.n_cart(), 36); // (7+1)(7+2)/2
    let basis = Basis::new(vec![sh]);
    let s = basis.overlap();
    assert_eq!(s.len(), 36 * 36);

    // The stretched component x^7 = (7,0,0) is first in the canonical order and is
    // the one integral normalizes to unit self-overlap.
    assert!((s[0] - 1.0).abs() < 1e-12, "diag[0] (x^7) = {}", s[0]);
    // All diagonal self-overlaps are finite and positive (no garbage/NaN).
    for i in 0..36 {
        let d = s[i * 36 + i];
        assert!(d.is_finite() && d > 0.0, "diag[{i}] = {d}");
    }
}

#[test]
fn l8_fails_cleanly() {
    let err = Shell::new(8, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap_err();
    assert_eq!(err, IntegralError::AngularMomentumTooHigh { l: 8, max: 7 });
    // Error message is descriptive.
    let msg = err.to_string();
    assert!(
        msg.contains("angular momentum") && msg.contains('8') && msg.contains('7'),
        "{msg}"
    );
}
