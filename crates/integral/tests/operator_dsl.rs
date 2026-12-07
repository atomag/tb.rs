//! One-electron operator DSL, validation dimension 1: **reproduce the existing,
//! already-validated bespoke 1e integrals through the DSL and diff
//! element-by-element**.
//!
//! The bespoke builders (`overlap`, `dipole`, `kinetic`) are the reference here — no
//! external reference is needed: machine-precision agreement proves the
//! decomposition machinery is faithful. Each identity is checked over the **full
//! supported L range** (not just d — the recurring earlier-phase coverage gap),
//! Cartesian **and** spherical:
//!
//!   * `overlap`  ≡ DSL `identity`   (degree 0 → l ≤ 6)
//!   * `dipole`   ≡ DSL `r`          (degree 1 → l ≤ 5)
//!   * `kinetic`  ≡ DSL `½ p·p`      (degree 2 → l ≤ 4)
//!
//! All three operators are real-symmetric, so the DSL's imaginary part must be ~0.

use integral::{Basis, Operator, Shell, ShellKind};

/// Two contracted shells of momentum `l` on distinct non-collinear centres
/// (so off-diagonal blocks are non-trivial), Cartesian or spherical.
fn two_shell_basis(l: usize, sph: bool) -> Basis {
    let kind = if sph {
        ShellKind::Spherical
    } else {
        ShellKind::Cartesian
    };
    Basis::new(vec![
        Shell::with_kind(l, [0.0, 0.0, 0.0], vec![1.2, 0.45], vec![0.6, 0.5], kind).unwrap(),
        Shell::with_kind(l, [0.7, -0.3, 0.4], vec![0.9], vec![1.0], kind).unwrap(),
    ])
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

/// Machine-precision tolerance for the analytic identities (different float op
/// order between the bespoke recurrence and the DSL's overlap recombination).
const TOL: f64 = 1e-11;

#[test]
fn bespoke_one_electron_drivers_equal_dsl_full_l_cart_and_sph() {
    let id = Operator::identity();
    let kin = Operator::kinetic();
    let origin = [0.15, -0.25, 0.35];
    for &sph in &[false, true] {
        let mut overlap_worst = 0.0_f64;
        for l in 0..=6 {
            let basis = two_shell_basis(l, sph);
            let bespoke = basis.overlap();
            let dsl = basis.int1e(&id).unwrap();
            let d = max_abs_diff(&bespoke, dsl.real());
            overlap_worst = overlap_worst.max(d).max(dsl.max_abs_imag());
        }
        assert!(overlap_worst < TOL, "overlap≡identity sph={sph} worst {overlap_worst:.3e}");

        let mut dipole_worst = 0.0_f64;
        for l in 0..=5 {
            let basis = two_shell_basis(l, sph);
            let bespoke = basis.dipole(origin); // [Dx, Dy, Dz]
            for (axis, comp) in bespoke.iter().enumerate() {
                let dsl = basis.int1e(&Operator::dipole(axis, origin)).unwrap();
                let d = max_abs_diff(comp, dsl.real());
                dipole_worst = dipole_worst.max(d).max(dsl.max_abs_imag());
            }
        }
        assert!(dipole_worst < TOL, "dipole≡r sph={sph} worst {dipole_worst:.3e}");

        let mut kinetic_worst = 0.0_f64;
        for l in 0..=4 {
            let basis = two_shell_basis(l, sph);
            let bespoke = basis.kinetic();
            let dsl = basis.int1e(&kin).unwrap();
            let d = max_abs_diff(&bespoke, dsl.real());
            kinetic_worst = kinetic_worst.max(d).max(dsl.max_abs_imag());
        }
        assert!(kinetic_worst < TOL, "kinetic≡½p·p sph={sph} worst {kinetic_worst:.3e}");
    }
}
