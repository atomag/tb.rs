//! Operator DSL, validation dimensions 2 & 3: **genuinely new
//! integral types added as single [`Operator`] declarations**, with engine-free
//! checks (no external library).
//!
//! The three new types — each one constructor in `integral::engine::operator`, **no
//! engine code** — are:
//!
//!   * quadrupole / second moment `r_i r_j`  ([`Operator::quadrupole`]) — real
//!   * momentum `p_i = −i∂_i`                 ([`Operator::momentum`]) — imaginary
//!   * angular momentum `(r × p)_i`           ([`Operator::angular_momentum`]) — imaginary
//!
//! ## Engine-free anchors (no external library)
//!
//! - **Quadrupole**: same-center `s|s` analytic
//!   `⟨s|(r−O)_i(r−O)_j|s⟩ = [(R−O)_i(R−O)_j + δ_ij/(2p)] · ⟨s|s⟩`, plus symmetry
//!   and `r_i r_j = r_j r_i` over the full L range.
//! - **Momentum / angular momentum** (imaginary): their real part must vanish
//!   (anti-Hermitian character), and the momentum imaginary part must be a
//!   non-trivial antisymmetric matrix.

use integral::{Basis, Operator, Shell, ShellKind};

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

// ---------------------------------------------------------------------------
// Quadrupole r_i r_j (real-symmetric)
// ---------------------------------------------------------------------------

#[test]
fn quadrupole_same_center_s_matches_analytic() {
    // Single-primitive s shell at R; second moment about O.
    let alpha = 1.3;
    let r = [0.3, -0.2, 0.5];
    let o = [0.1, 0.15, -0.05];
    let basis = Basis::new(vec![Shell::new(0, r, vec![alpha], vec![1.0]).unwrap()]);
    let s = basis.overlap()[0];
    let p = 2.0 * alpha; // α + β with β = α
    for i in 0..3 {
        for j in 0..3 {
            let q = basis.int1e(&Operator::quadrupole(i, j, o)).unwrap();
            let expect =
                ((r[i] - o[i]) * (r[j] - o[j]) + if i == j { 1.0 / (2.0 * p) } else { 0.0 }) * s;
            assert!(
                (q.real()[0] - expect).abs() < 1e-13,
                "rr[{i}{j}]: {} vs {}",
                q.real()[0],
                expect
            );
            assert_eq!(q.max_abs_imag(), 0.0);
        }
    }
}

#[test]
fn quadrupole_is_symmetric_and_commutes_full_l() {
    let o = [0.2, -0.1, 0.3];
    let mut worst_comm = 0.0_f64;
    let mut worst_sym = 0.0_f64;
    for &sph in &[false, true] {
        for l in 0..=4 {
            let basis = two_shell_basis(l, sph);
            let nao = basis.nao();
            for i in 0..3 {
                for j in 0..3 {
                    let rij = basis.int1e(&Operator::quadrupole(i, j, o)).unwrap();
                    let rji = basis.int1e(&Operator::quadrupole(j, i, o)).unwrap();
                    // r_i r_j = r_j r_i (factors commute).
                    worst_comm = worst_comm.max(max_abs_diff(rij.real(), rji.real()));
                    worst_comm = worst_comm.max(rij.max_abs_imag());
                    // Matrix is symmetric (Hermitian real operator).
                    for a in 0..nao {
                        for b in 0..nao {
                            let d = (rij.real()[a * nao + b] - rij.real()[b * nao + a]).abs();
                            worst_sym = worst_sym.max(d);
                        }
                    }
                }
            }
        }
    }
    eprintln!("quadrupole: worst commute {worst_comm:.2e}, worst asymmetry {worst_sym:.2e}");
    assert!(worst_comm < 1e-12, "rr commute {worst_comm:.3e}");
    assert!(worst_sym < 1e-12, "rr symmetry {worst_sym:.3e}");
}

// ---------------------------------------------------------------------------
// Momentum p_i (imaginary / anti-Hermitian)
// ---------------------------------------------------------------------------

#[test]
fn momentum_real_part_vanishes() {
    let mut worst = 0.0_f64;
    for &sph in &[false, true] {
        for l in 0..=5 {
            let basis = two_shell_basis(l, sph);
            for axis in 0..3 {
                let p = basis.int1e(&Operator::momentum(axis)).unwrap();
                // Real part must vanish (anti-Hermitian).
                worst = worst.max(p.max_abs_real());
            }
        }
    }
    assert!(worst < 1e-12, "momentum real leak {worst:.3e}");
}

#[test]
fn momentum_matrix_is_antisymmetric_imaginary() {
    // p is Hermitian → i·M Hermitian → M (the imaginary part) is antisymmetric.
    for l in 0..=3 {
        let basis = two_shell_basis(l, false);
        let nao = basis.nao();
        for axis in 0..3 {
            let p = basis.int1e(&Operator::momentum(axis)).unwrap();
            let im = p.imag();
            let mut worst = 0.0_f64;
            let mut peak = 0.0_f64;
            for a in 0..nao {
                for b in 0..nao {
                    worst = worst.max((im[a * nao + b] + im[b * nao + a]).abs());
                    peak = peak.max(im[a * nao + b].abs());
                }
            }
            // Antisymmetry alone is vacuously satisfied if the imaginary buffer is
            // empty — exactly the symptom of an `i`-routing/parity bug that sends a
            // `p` term to the real buffer. Require the imaginary part to be
            // *non-trivially populated* so this test has teeth against that bug
            // `p` on a non-trivial shell pair has
            // an O(1) imaginary block, so a healthy `peak` is well away from zero.
            assert!(
                peak > 1e-6,
                "p_{axis} l={l} imaginary part vacuously empty (peak {peak:.3e}) \
                 — parity/`i`-routing regression"
            );
            assert!(worst < 1e-11, "p_{axis} l={l} antisymmetry {worst:.3e}");
        }
    }
}

// ---------------------------------------------------------------------------
// Angular momentum (r × p)_i (imaginary / anti-Hermitian)
// ---------------------------------------------------------------------------

#[test]
fn angular_momentum_real_vanishes() {
    let o = [0.2, -0.15, 0.1];
    let mut worst = 0.0_f64;
    for &sph in &[false, true] {
        for l in 0..=4 {
            let basis = two_shell_basis(l, sph);
            for axis in 0..3 {
                let lop = basis.int1e(&Operator::angular_momentum(axis, o)).unwrap();
                worst = worst.max(lop.max_abs_real()); // anti-Hermitian → Re ~ 0
            }
        }
    }
    assert!(worst < 1e-12, "angular momentum real leak {worst:.3e}");
}
