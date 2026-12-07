//! Principle-based tests for the spin-free pVp matrix
//! `W_{μν} = Σ_k ⟨∂_k μ| V |∂_k ν⟩` ([`Basis::pvp`] / [`Basis::pvp_charges`]).
//!
//! No external reference values: an independent analytic assembly through the
//! public `nuclear()` builder over an explicit derivative basis.

use integral::math::am::{cart_components, cart_index, n_cart};
use integral::math::norm::cart_norm;
use integral::{Basis, Shell};

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, &x| m.max(x.abs()))
}

/// Shell-level norm `N(α, l)` — the constant `Shell` folds into every
/// primitive coefficient (the `x^l` monomial's norm).
fn shell_norm(alpha: f64, l: usize) -> f64 {
    cart_norm(alpha, l, 0, 0)
}

/// A single-primitive Cartesian shell whose **effective** coefficient is
/// `N(α, l_ref)` instead of its own `N(α, l)`: the building block for spelling
/// out the derivative `∂_k g = 2α·g_{l+1_k} − l_k·g_{l−1_k}` of a normalized
/// `l_ref` primitive as explicit basis functions.
fn shifted_shell(l: usize, l_ref: usize, alpha: f64, center: [f64; 3]) -> Shell {
    let coeff = shell_norm(alpha, l_ref) / shell_norm(alpha, l);
    Shell::new(l, center, vec![alpha], vec![coeff]).unwrap()
}

/// The derivative expansion of component `c` of a normalized primitive
/// `(l, α)` along axis `k`, as `(which_block, component_index, coefficient)`
/// terms with `which_block ∈ {0 = raised, 1 = lowered}`.
fn deriv_terms(c: [usize; 3], alpha: f64, k: usize) -> Vec<(usize, usize, f64)> {
    let mut up = c;
    up[k] += 1;
    let mut terms = vec![(0, cart_index(up), 2.0 * alpha)];
    if c[k] > 0 {
        let mut dn = c;
        dn[k] -= 1;
        terms.push((1, cart_index(dn), -(c[k] as f64)));
    }
    terms
}

// ---------------------------------------------------------------------------
// Closed form
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Independent analytic cross-check (derivative-basis assembly)
// ---------------------------------------------------------------------------

/// Assemble `Σ_k ⟨∂_k μ|V|∂_k ν⟩` through the **public `nuclear()` builder**
/// over an explicit four-shell derivative basis (raised/lowered shells with
/// norm-compensated coefficients), and compare to `pvp_charges` element-wise —
/// a structurally different evaluation (driver-level matrix assembly vs the
/// primitive-level block combination), through angular momenta up to g×g
/// (internal shifted integrals to l = 5).
#[test]
fn matches_derivative_basis_assembly_up_to_g() {
    let a_c = [0.1, -0.3, 0.2];
    let b_c = [-0.4, 0.5, 0.7];
    let charges: [([f64; 3], f64); 2] = [([0.3, 0.2, -0.1], 3.0), ([-0.2, -0.5, 0.6], 1.0)];
    let mut worst = 0.0_f64;
    for (la, lb, alpha, beta) in [
        (0, 0, 1.3, 0.9),
        (1, 0, 0.8, 1.1),
        (1, 1, 1.3, 0.6),
        (2, 1, 0.9, 1.4),
        (2, 2, 0.7, 0.5),
        (3, 2, 1.1, 0.8),
        (4, 3, 0.9, 0.7),
        (4, 4, 0.8, 0.6),
    ] {
        let bra = Shell::new(la, a_c, vec![alpha], vec![1.0]).unwrap();
        let ket = Shell::new(lb, b_c, vec![beta], vec![1.0]).unwrap();
        let pair = Basis::new(vec![bra, ket]);
        let (na, nb) = (n_cart(la), n_cart(lb));
        let n = na + nb;
        let w = pair.pvp_charges(&charges);

        // Derivative basis: [bra l+1, bra l−1?, ket l+1, ket l−1?].
        let mut big = vec![shifted_shell(la + 1, la, alpha, a_c)];
        let mut offs = vec![0usize, n_cart(la + 1)];
        if la > 0 {
            big.push(shifted_shell(la - 1, la, alpha, a_c));
            offs.push(offs[1] + n_cart(la - 1));
        } else {
            offs.push(offs[1]); // lowered block absent: zero width
        }
        let ket_p_off = *offs.last().unwrap();
        big.push(shifted_shell(lb + 1, lb, beta, b_c));
        let ket_m_off = ket_p_off + n_cart(lb + 1);
        if lb > 0 {
            big.push(shifted_shell(lb - 1, lb, beta, b_c));
        }
        let bra_offs = [0, n_cart(la + 1)]; // raised, lowered row offsets
        let ket_offs = [ket_p_off, ket_m_off];
        let big_basis = Basis::new(big);
        let nbig = big_basis.nao();
        let v = big_basis.nuclear(&charges);

        let comps_a = cart_components(la);
        let comps_b = cart_components(lb);
        let mut reference = vec![0.0; na * nb];
        for (ia, &ca) in comps_a.iter().enumerate() {
            for (ib, &cb) in comps_b.iter().enumerate() {
                let mut acc = 0.0;
                for k in 0..3 {
                    for &(rb, ri, rc) in &deriv_terms(ca, alpha, k) {
                        for &(cbk, ci, cc) in &deriv_terms(cb, beta, k) {
                            let row = bra_offs[rb] + ri;
                            let col = ket_offs[cbk] + ci;
                            acc += rc * cc * v[row * nbig + col];
                        }
                    }
                }
                reference[ia * nb + ib] = acc;
            }
        }
        let peak = max_abs(&reference);
        for ia in 0..na {
            for ib in 0..nb {
                let got = w[ia * n + na + ib];
                let want = reference[ia * nb + ib];
                let err = (got - want).abs() / peak;
                worst = worst.max(err);
                assert!(
                    err <= 1e-11,
                    "(la={la},lb={lb}) [{ia},{ib}]: {got} vs {want} (rel {err:.2e})"
                );
            }
        }
    }
    eprintln!("derivative-basis cross-check worst relative error: {worst:.2e}");
}

// ---------------------------------------------------------------------------
// Exact laws
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Edge cases and API contract
// ---------------------------------------------------------------------------
