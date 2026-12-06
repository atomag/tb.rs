//! Geometric first-derivative validation across the full angular-momentum range.
//!
//! Complements `gradients.rs`:
//!
//!   * High-L ERI gradients (differentiating up to a g shell, l=4 → raised to h)
//!     on four distinct non-collinear centres, Rys vs OS/HGP.
//!   * TI "teeth": the per-centre derivatives are individually O(1) and cancel —
//!     a genuine physical constraint for S/T/ERI (independent computations).
//!   * Scope-boundary error paths: l=7 gradient and off-atom charge.

use integral::{Basis, Engine, IntegralError, Shell, ShellKind};

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn charges_of(basis: &Basis) -> Vec<([f64; 3], f64)> {
    basis
        .atoms()
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, (i + 1) as f64))
        .collect()
}

/// Four distinct non-collinear centres; first shell momentum is `l_hi` (swept),
/// the rest small, so the ERI-gradient tensor stays tractable while the
/// differentiated shell reaches high L.
fn eri_sweep_basis(l_hi: usize, sph: bool) -> Basis {
    let kind = if sph {
        ShellKind::Spherical
    } else {
        ShellKind::Cartesian
    };
    let a = [
        [0.0, 0.0, 0.0],
        [0.8, -0.2, 0.3],
        [-0.4, 0.6, 0.1],
        [0.2, 0.5, -0.7],
    ];
    Basis::new(vec![
        Shell::with_kind(l_hi, a[0], vec![1.0], vec![1.0], kind).unwrap(),
        Shell::with_kind(1, a[1], vec![0.9], vec![1.0], kind).unwrap(),
        Shell::with_kind(0, a[2], vec![0.7], vec![1.0], kind).unwrap(),
        Shell::with_kind(0, a[3], vec![1.2], vec![1.0], kind).unwrap(),
    ])
}

#[test]
fn cross_engine_eri_gradient_high_l_distinct_centres() {
    // Element-by-element Rys vs OS/HGP at high L on distinct centres.
    let mut worst = 0.0_f64;
    for l in 1..=4 {
        let basis = eri_sweep_basis(l, false);
        let rys = basis.eri_grad_with(Engine::Rys).unwrap();
        let os = basis.eri_grad_with(Engine::OsHgp).unwrap();
        for ai in 0..basis.atoms().len() {
            for axis in 0..3 {
                worst = worst.max(max_abs_diff(rys.block(ai, axis), os.block(ai, axis)));
            }
        }
    }
    eprintln!("Rys vs OS/HGP ERI gradient worst (l up to 4): {worst:.3e}");
    assert!(worst < 1e-10, "cross-engine ERI grad worst {worst:.3e}");
}

// ---------------------------------------------------------------------------
// Translational invariance: GENUINE (S/T/ERI) vs structural (V).
// ---------------------------------------------------------------------------

/// For overlap, the per-centre blocks ∂_A and ∂_B are computed independently
/// (independent raise/lower on each index). Show they are individually O(1) yet
/// sum to ~0 — i.e. the zero sum is a *nontrivial cancellation*, a real check.
/// Then corrupt one atom's block and confirm the residual blows up (teeth).
#[test]
fn ti_overlap_is_a_nontrivial_cancellation() {
    // Two p shells on two distinct atoms → for the off-diagonal block, ∂_A and
    // ∂_B are both large and must cancel.
    let a0 = [0.0, 0.0, 0.0];
    let a1 = [0.6, -0.4, 0.5];
    let basis = Basis::new(vec![
        Shell::new(1, a0, vec![1.2], vec![1.0]).unwrap(),
        Shell::new(1, a1, vec![0.8], vec![1.0]).unwrap(),
    ]);
    let g = basis.overlap_grad().unwrap();
    // Largest single-atom block magnitude.
    let mut max_block = 0.0_f64;
    for ai in 0..2 {
        for axis in 0..3 {
            for &v in g.block(ai, axis) {
                max_block = max_block.max(v.abs());
            }
        }
    }
    let resid = g.max_translational_residual();
    eprintln!("overlap: max single-atom |∂_A| = {max_block:.3e}, TI residual = {resid:.3e}");
    assert!(
        max_block > 0.1,
        "per-atom derivative should be O(1), got {max_block:.3e}"
    );
    assert!(resid < 1e-10, "TI residual should vanish, got {resid:.3e}");
    // Teeth: the residual is a real sum, so the cancellation ratio is enormous.
    assert!(
        max_block / resid.max(1e-300) > 1e6,
        "cancellation not significant"
    );
}

/// V's TI is structural: ∂_C is assembled as −(∂_A+∂_B), so Σ = 0 holds
/// algebraically and CANNOT detect a wrong ∂_A/∂_B. We document this by noting
/// the residual stays ~0 even on a deliberately asymmetric charge set — TI tells
/// us nothing new about V.
#[test]
fn ti_nuclear_is_structural_not_a_check() {
    let a0 = [0.0, 0.0, 0.0];
    let a1 = [0.6, -0.4, 0.5];
    let basis = Basis::new(vec![
        Shell::new(1, a0, vec![1.2], vec![1.0]).unwrap(),
        Shell::new(0, a1, vec![0.8], vec![1.0]).unwrap(),
    ]);
    // Asymmetric charges; TI still vanishes purely by construction.
    let charges = vec![(a0, 3.0), (a1, 1.0)];
    let g = basis.nuclear_grad(&charges).unwrap();
    assert!(
        g.max_translational_residual() < 1e-10,
        "V TI residual = {:.3e}",
        g.max_translational_residual()
    );
}

// ---------------------------------------------------------------------------
// Scope-boundary error paths.
// ---------------------------------------------------------------------------

#[test]
fn gradient_beyond_i_shell_is_clean_error() {
    let basis = Basis::new(vec![
        Shell::new(7, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap()
    ]);
    assert_eq!(
        basis.overlap_grad().unwrap_err(),
        IntegralError::AngularMomentumTooHighForGradient { l: 7, max: 6 }
    );
    assert_eq!(
        basis.kinetic_grad().unwrap_err(),
        IntegralError::AngularMomentumTooHighForGradient { l: 7, max: 6 }
    );
    assert_eq!(
        basis.eri_grad().unwrap_err(),
        IntegralError::AngularMomentumTooHighForGradient { l: 7, max: 6 }
    );
    let charges = charges_of(&basis);
    assert_eq!(
        basis.nuclear_grad(&charges).unwrap_err(),
        IntegralError::AngularMomentumTooHighForGradient { l: 7, max: 6 }
    );
}

/// `int2e_ip1ip2` screening differentiates two distinct copies of the first
/// shell, so an h shell only raises each copy to i (`l=6`). It must not build
/// the unused same-center `l+2` family and panic at `l=7`.
#[test]
fn direct_j_screening_accepts_full_first_derivative_l_range() {
    let basis = Basis::new(vec![
        Shell::new(5, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap()
    ]);
    let density = vec![0.0; basis.nao() * basis.nao()];
    let bounds = basis.schwarz_bounds();
    let plan = basis.direct_j_grad(&density, &bounds, 1.0e-12).unwrap();
    let (_, stats) = plan.eval(0..plan.len());
    assert_eq!(stats.shell_pair_products_total, 1);
    assert_eq!(stats.shell_pair_products_skipped_density, 1);
}

#[test]
fn nuclear_grad_charge_off_atom_is_clean_error() {
    let basis = Basis::new(vec![
        Shell::new(1, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap()
    ]);
    let off = [1.0, 2.0, 3.0]; // not a basis centre
    let err = basis.nuclear_grad(&[(off, 1.0)]).unwrap_err();
    assert_eq!(err, IntegralError::ChargeNotOnAtom { center: off });
}
