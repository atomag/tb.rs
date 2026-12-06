//! Public-API extensibility test.
//!
//! Claim: "adding a new integral type is a single declaration, not an
//! engine change." The base library demonstrates this by adding three *constructors*
//! (`quadrupole`/`momentum`/`angular_momentum`). This file pushes the claim
//! HARDER: it adds THREE genuinely new operator types **not** built into the
//! library — built **entirely from the public `Operator`/`Term`/`Factor`
//! constructors in this test file**, touching **no** `integral`
//! source at all (not even a constructor):
//!
//!   * third moment      `r_i r_j r_k`  (degree 3, real)     — vs analytic
//!   * mixed momentum     `p_i p_j`      (degree 2, real)     — vs kinetic
//!   * position×momentum  `r_i p_j`      (degree 2, imaginary)— vs angular momentum
//!
//! `r_i p_j` is NOT `angular_momentum` (which is the antisymmetric combination
//! `r_j p_k − r_k p_j`); a bare `r_x p_y` is a fresh type. Each is validated
//! engine-free (analytic or against the already-validated builders), and each
//! character claim (real⇒Im bit-zero, imaginary⇒Re bit-zero)
//! is asserted at machine zero.
//!
//! If this file compiles and passes with no change to the library, the
//! "single declaration" property is Confirmed at its strongest form.

use integral::{Basis, Factor, Operator, Shell, ShellKind, Term};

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

// ===========================================================================
// NEW TYPE 1 — third moment r_i r_j r_k (degree 3, real-symmetric).
// Declaration is literally `Operator::new(vec![Term::new(1.0, vec![R,R,R])],O)`.
// ===========================================================================

#[test]
fn third_moment_same_center_s_matches_analytic() {
    // ⟨s|(r-O)_i(r-O)_j(r-O)_k|s⟩ / S =
    //   δ_iδ_jδ_k + [δ_i·[j=k] + δ_j·[i=k] + δ_k·[i=j]]/(2p),  δ = R-O, p=α+β.
    let alpha = 1.3;
    let r = [0.3, -0.2, 0.5];
    let o = [0.1, 0.15, -0.05];
    let basis = Basis::new(vec![Shell::new(0, r, vec![alpha], vec![1.0]).unwrap()]);
    let s = basis.overlap()[0];
    let p = 2.0 * alpha;
    let del = [r[0] - o[0], r[1] - o[1], r[2] - o[2]];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                // The whole "new type": one declaration, public API only.
                let op = Operator::new(
                    vec![Term::new(
                        1.0,
                        vec![Factor::R(i), Factor::R(j), Factor::R(k)],
                    )],
                    o,
                );
                let m = basis.int1e(&op).unwrap();
                let expect = (del[i] * del[j] * del[k]
                    + (del[i] * f64::from(u8::from(j == k))
                        + del[j] * f64::from(u8::from(i == k))
                        + del[k] * f64::from(u8::from(i == j)))
                        / (2.0 * p))
                    * s;
                assert!(
                    (m.real()[0] - expect).abs() < 1e-13,
                    "rrr[{i}{j}{k}]: {} vs {}",
                    m.real()[0],
                    expect
                );
                // Real operator (n_p=0) ⇒ imaginary part is bit-exact zero.
                assert!(m.imag().iter().all(|&v| v == 0.0), "rrr imag not bit-zero");
            }
        }
    }
}

#[test]
fn third_moment_is_fully_symmetric_full_l() {
    // r_i r_j r_k is invariant under any permutation of (i,j,k) and the matrix is
    // symmetric (real Hermitian operator). Full L, Cart + sph.
    let o = [0.2, -0.1, 0.3];
    let mut worst_perm = 0.0_f64;
    let mut worst_sym = 0.0_f64;
    for &sph in &[false, true] {
        for l in 0..=3 {
            let basis = two_shell_basis(l, sph);
            let nao = basis.nao();
            let mk = |i: usize, j: usize, k: usize| {
                basis
                    .int1e(&Operator::new(
                        vec![Term::new(
                            1.0,
                            vec![Factor::R(i), Factor::R(j), Factor::R(k)],
                        )],
                        o,
                    ))
                    .unwrap()
            };
            let ref_ = mk(0, 1, 2);
            for &(i, j, k) in &[(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)] {
                worst_perm = worst_perm.max(max_abs_diff(ref_.real(), mk(i, j, k).real()));
            }
            worst_perm = worst_perm.max(ref_.max_abs_imag());
            for a in 0..nao {
                for b in 0..nao {
                    worst_sym =
                        worst_sym.max((ref_.real()[a * nao + b] - ref_.real()[b * nao + a]).abs());
                }
            }
        }
    }
    eprintln!("third moment: worst permutation {worst_perm:.2e}, worst asymmetry {worst_sym:.2e}");
    assert!(worst_perm < 1e-12, "rrr permutation {worst_perm:.3e}");
    assert!(worst_sym < 1e-12, "rrr symmetry {worst_sym:.3e}");
}

// ===========================================================================
// NEW TYPE 2 — mixed momentum product p_i p_j (degree 2, real-symmetric).
// n_p=2 ⇒ phase -1, real.
// ===========================================================================

#[test]
fn momentum_product_is_real() {
    for &sph in &[false, true] {
        for l in 0..=3 {
            let basis = two_shell_basis(l, sph);
            for i in 0..3 {
                for j in 0..3 {
                    // The whole "new type": one declaration, public API only.
                    let op = Operator::new(
                        vec![Term::new(1.0, vec![Factor::P(i), Factor::P(j)])],
                        [0.0; 3],
                    );
                    let m = basis.int1e(&op).unwrap();
                    // n_p=2 ⇒ imaginary part bit-exact zero.
                    assert!(
                        m.imag().iter().all(|&v| v == 0.0),
                        "p_i p_j imag not bit-zero"
                    );
                }
            }
        }
    }
}

#[test]
fn momentum_product_diag_sum_is_two_kinetic() {
    // Σ_i p_i p_i = 2·(½ p·p) = -∇² = 2·kinetic. Independent cross-check that the
    // bare p_i p_i declarations sum to the bespoke kinetic builder.
    for &sph in &[false, true] {
        for l in 0..=4 {
            let basis = two_shell_basis(l, sph);
            let nao = basis.nao();
            let kin = basis.kinetic();
            let mut sum = vec![0.0; nao * nao];
            for i in 0..3 {
                let op = Operator::new(
                    vec![Term::new(1.0, vec![Factor::P(i), Factor::P(i)])],
                    [0.0; 3],
                );
                let m = basis.int1e(&op).unwrap();
                for (s, v) in sum.iter_mut().zip(m.real()) {
                    *s += v;
                }
            }
            let worst = sum
                .iter()
                .zip(&kin)
                .map(|(s, k)| (0.5 * s - k).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                worst < 1e-11,
                "½Σp_ip_i≡kinetic l={l} sph={sph}: {worst:.3e}"
            );
        }
    }
}

// ===========================================================================
// NEW TYPE 3 — position×momentum r_i p_j (degree 2, imaginary/anti-character).
// Distinct from angular_momentum (which is r_j p_k - r_k p_j).
// ===========================================================================

#[test]
fn pos_times_momentum_is_imaginary() {
    let o = [0.15, -0.25, 0.2];
    for &sph in &[false, true] {
        for l in 0..=4 {
            let basis = two_shell_basis(l, sph);
            for i in 0..3 {
                for j in 0..3 {
                    // The whole "new type": one declaration, public API only.
                    let op =
                        Operator::new(vec![Term::new(1.0, vec![Factor::R(i), Factor::P(j)])], o);
                    let m = basis.int1e(&op).unwrap();
                    // n_p=1 ⇒ real part bit-exact zero.
                    assert!(
                        m.real().iter().all(|&v| v == 0.0),
                        "r_i p_j real not bit-zero"
                    );
                }
            }
        }
    }
}

#[test]
fn angular_momentum_origin_shift_is_wired() {
    // L_a(o) = (r-o)×p = r×p - o×p = L_a(0) - (o × p)_a.  For a = x:
    //   L_x(o) - L_x(0) = -o_y·p_z + o_z·p_y.
    // This falsifies a broken r-origin shift (the `b_minus_o` term) engine-free:
    // if the origin were ignored, the LHS would be 0 but the RHS is not.
    let o = [0.35, -0.2, 0.45];
    for l in 0..=3 {
        let basis = two_shell_basis(l, false);
        let nao = basis.nao();
        for axis in 0..3 {
            let (j, k) = match axis {
                0 => (1, 2),
                1 => (2, 0),
                _ => (0, 1),
            };
            let l_o = basis.int1e(&Operator::angular_momentum(axis, o)).unwrap();
            let l_0 = basis
                .int1e(&Operator::angular_momentum(axis, [0.0; 3]))
                .unwrap();
            let pj = basis.int1e(&Operator::momentum(j)).unwrap();
            let pk = basis.int1e(&Operator::momentum(k)).unwrap();
            // L_a(o) - L_a(0) = -o_j·p_k + o_k·p_j  (cyclic j,k after a).
            let worst = (0..nao * nao)
                .map(|t| {
                    let lhs = l_o.imag()[t] - l_0.imag()[t];
                    let rhs = -o[j] * pk.imag()[t] + o[k] * pj.imag()[t];
                    (lhs - rhs).abs()
                })
                .fold(0.0_f64, f64::max);
            assert!(worst < 1e-12, "L_{axis} origin shift wiring: {worst:.3e}");
            // Sanity: the shift is actually non-trivial (origin matters).
            let shift_mag = (0..nao * nao)
                .map(|t| (l_o.imag()[t] - l_0.imag()[t]).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                shift_mag > 1e-6,
                "origin shift vanished (l={l}) — not a real test"
            );
        }
    }
}

#[test]
fn pos_times_momentum_antisymmetrized_equals_angular_momentum() {
    // Cross-check the bare r_i p_j against the library's angular_momentum: the
    // antisymmetric combination r_j p_k - r_k p_j must reproduce L_axis exactly.
    let o = [0.1, 0.2, -0.15];
    for l in 0..=3 {
        let basis = two_shell_basis(l, false);
        let nao = basis.nao();
        for axis in 0..3 {
            let (j, k) = match axis {
                0 => (1, 2),
                1 => (2, 0),
                _ => (0, 1),
            };
            let rjpk = basis
                .int1e(&Operator::new(
                    vec![Term::new(1.0, vec![Factor::R(j), Factor::P(k)])],
                    o,
                ))
                .unwrap();
            let rkpj = basis
                .int1e(&Operator::new(
                    vec![Term::new(1.0, vec![Factor::R(k), Factor::P(j)])],
                    o,
                ))
                .unwrap();
            let lop = basis.int1e(&Operator::angular_momentum(axis, o)).unwrap();
            let worst = (0..nao * nao)
                .map(|t| ((rjpk.imag()[t] - rkpj.imag()[t]) - lop.imag()[t]).abs())
                .fold(0.0_f64, f64::max);
            assert!(worst < 1e-12, "L_{axis} from r_jp_k - r_kp_j: {worst:.3e}");
        }
    }
}
