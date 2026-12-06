//! Density-fitting gradient validation — engine-independent, principle-based.
//!
//! Checks for `eri_3c_grad_contract` / `eri_2c_grad_contract`:
//!
//! 1. **Translational invariance** `Σ_atoms F = 0` to ≤ 1e-11 on a mixed s/p/d
//!    (incl. spherical) orbital basis + s/p/d/f aux basis, 3 atoms.
//! 2. **4-center cross-check** via the Gaussian product theorem: an aux `s`
//!    shell of exponent `α` equals (up to a geometry-independent constant) the
//!    product of two real `s` shells of exponent `α/2` on the same center, so
//!    `Σ Γ d(μν|P)` must match `eri_grad_contract` on the equivalent quartet
//!    construction — no dummy involved on the 4c side.
//! 3. Error paths: atom-list mismatch, wrong gamma length, l > MAX_GRAD_L.
//! 4. `#[ignore]`d high-L corner: 2c invariance at l = 5 (run in
//!    release with `--include-ignored`).

use integral::{Basis, IntegralError, Shell};

/// Translational-invariance tolerance (acceptance bar for the DF gradients).
const TI_TOL: f64 = 1e-11;

/// Deterministic pseudo-random coefficients in (−0.5, 0.5) — intentionally
/// **asymmetric** (no index symmetry is imposed; the APIs must not require it).
fn random_gamma(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}

const A0: [f64; 3] = [0.0, 0.0, 0.0];
const A1: [f64; 3] = [0.8, -0.2, 0.3];
const A2: [f64; 3] = [-0.4, 0.6, 0.1];

/// Mixed s/p/d orbital basis (with one spherical shell) on three atoms.
fn orbital_basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, A0, vec![1.6, 0.5], vec![0.5, 0.6]).unwrap(),
        Shell::new(1, A1, vec![0.9], vec![1.0]).unwrap(),
        Shell::new_spherical(2, A2, vec![0.7], vec![1.0]).unwrap(),
    ])
}

/// s/p/d/f auxiliary basis on the same three atoms (same first-appearance
/// order as `orbital_basis`).
fn aux_basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, A0, vec![1.2], vec![1.0]).unwrap(),
        Shell::new(3, A0, vec![0.8], vec![1.0]).unwrap(),
        Shell::new(1, A1, vec![1.1], vec![1.0]).unwrap(),
        Shell::new_spherical(2, A2, vec![0.9], vec![1.0]).unwrap(),
    ])
}

#[test]
fn eri_2c_factor_contract_matches_dense_outer_product() {
    // Source pair: the `(P|Q)` derivative term in the density-fitted Coulomb
    // gradient, with gamma[P,Q] = scale * c[P] * c[Q].
    let aux = aux_basis();
    let coefficients = random_gamma(aux.nao(), 0xFACA_DE12);
    let scale = -0.5;
    let gamma = coefficients
        .iter()
        .flat_map(|cp| coefficients.iter().map(move |cq| scale * cp * cq))
        .collect::<Vec<_>>();
    let dense = aux.eri_2c_grad_contract(&gamma).unwrap();
    let factorized = aux
        .eri_2c_grad_contract_factor(&coefficients, scale)
        .unwrap();
    let parallel = aux
        .eri_2c_grad_contract_factor_with_workers(&coefficients, scale, 4)
        .unwrap();
    let parallel_repeat = aux
        .eri_2c_grad_contract_factor_with_workers(&coefficients, scale, 4)
        .unwrap();
    assert_eq!(factorized, parallel);
    assert_eq!(parallel, parallel_repeat);
    let worst = dense
        .iter()
        .zip(&factorized)
        .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
        .fold(0.0_f64, f64::max);
    let parallel_worst = factorized
        .iter()
        .zip(parallel)
        .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
        .fold(0.0_f64, f64::max);
    assert!(worst < 1.0e-11, "factorized 2c gradient: {worst:.3e}");
    assert!(
        parallel_worst < 1.0e-12,
        "parallel factorized 2c gradient: {parallel_worst:.3e}"
    );
}

/// An off-diagonal one-hot gamma isolates a single `(P|Q)` pair: confirms the
/// "no implicit symmetrization" convention — γ_{PQ} = 1 alone contracts only
/// `d(P|Q)`, and adding the transposed entry doubles the force.
#[test]
fn eri_2c_grad_contract_does_not_symmetrize_gamma() {
    let aux = aux_basis();
    let naux = aux.nao();
    // AOs on different atoms (0 = s@A0, 11 = first p@A1 component) so the
    // single-pair force is genuinely nonzero.
    let (p, q) = (0, 11);
    let mut one = vec![0.0; naux * naux];
    one[p * naux + q] = 1.0;
    let f_one = aux.eri_2c_grad_contract(&one).unwrap();
    let mut both = one.clone();
    both[q * naux + p] = 1.0;
    let f_both = aux.eri_2c_grad_contract(&both).unwrap();
    let mut worst = 0.0_f64;
    let mut largest = 0.0_f64;
    for (a, b) in f_one.iter().zip(&f_both) {
        for axis in 0..3 {
            worst = worst.max((2.0 * a[axis] - b[axis]).abs());
            largest = largest.max(a[axis].abs());
        }
    }
    assert!(
        largest > 1e-3,
        "one-hot force unexpectedly tiny: {largest:.3e}"
    );
    assert!(worst < 1e-12, "2·γ_PQ vs γ_PQ+γ_QP: worst {worst:.3e}");
}

#[test]
fn eri_3c_grad_contract_translational_invariance() {
    let main = orbital_basis();
    let aux = aux_basis();
    let gamma = random_gamma(main.nao() * main.nao() * aux.nao(), 0xDEAD_BEEF);
    let forces = main.eri_3c_grad_contract(&aux, &gamma).unwrap();
    for axis in 0..3 {
        let s: f64 = forces.iter().map(|f| f[axis]).sum();
        assert!(s.abs() < TI_TOL, "3c TI residual (axis {axis}) = {s:.3e}");
    }
}

/// RI-J contracts a symmetric AO density.  Its packed-shell implementation
/// must remain identical to the general ordered-pair contraction.
#[test]
fn eri_3c_rij_gradient_matches_general_contraction() {
    let main = orbital_basis();
    let aux = aux_basis();
    let nao = main.nao();
    let naux = aux.nao();
    let raw = random_gamma(nao * nao, 0xC011_0B1C);
    let mut density = vec![0.0; nao * nao];
    for i in 0..nao {
        for j in 0..nao {
            density[i * nao + j] = raw[i * nao + j] + raw[j * nao + i];
        }
    }
    let coefficients = random_gamma(naux, 0xA11C_E551);
    let mut gamma = vec![0.0; nao * nao * naux];
    for i in 0..nao {
        for j in 0..nao {
            for p in 0..naux {
                gamma[(i * nao + j) * naux + p] = density[i * nao + j] * coefficients[p];
            }
        }
    }

    let expected = main.eri_3c_grad_contract(&aux, &gamma).unwrap();
    let actual = main
        .eri_3c_grad_contract_rij(&aux, &density, &coefficients)
        .unwrap();
    let worst = expected
        .iter()
        .zip(actual)
        .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
        .fold(0.0_f64, f64::max);
    assert!(worst < 1e-11, "RI-J vs general 3c gradient: {worst:.3e}");
}

#[test]
fn rij_ranges_match_reference() {
    let main = orbital_basis();
    let aux = aux_basis();
    let nao = main.nao();
    let naux = aux.nao();
    let raw = random_gamma(nao * nao, 0xC011_0B1C);
    let mut density = vec![0.0; nao * nao];
    for i in 0..nao {
        for j in 0..nao {
            density[i * nao + j] = raw[i * nao + j] + raw[j * nao + i];
        }
    }
    let coefficients = random_gamma(naux, 0xA11C_E551);
    let gamma = (0..nao)
        .flat_map(|i| {
            let density = &density;
            let coefficients = &coefficients;
            (0..nao).flat_map(move |j| coefficients.iter().map(move |&c| density[i * nao + j] * c))
        })
        .collect::<Vec<_>>();

    let expected = main.eri_3c_grad_contract(&aux, &gamma).unwrap();
    let plan = main.rij_grad(&aux, &density, &coefficients).unwrap();
    let split = plan.len() / 2;
    let mut actual = plan.eval(0..split);
    let tail = plan.eval(split..plan.len());
    for (dst, src) in actual.iter_mut().zip(tail) {
        for axis in 0..3 {
            dst[axis] += src[axis];
        }
    }
    let worst = expected
        .iter()
        .zip(actual)
        .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
        .fold(0.0_f64, f64::max);
    assert!(worst < 1e-11, "RI-J range reduction: {worst:.3e}");

    for worker_count in [2usize, 4, 8] {
        let mut workers = (0..worker_count).map(|_| plan.worker()).collect::<Vec<_>>();
        for pair in 0..plan.len() {
            workers[pair % worker_count].eval(pair..pair + 1);
        }
        let mut reduced = vec![[0.0; 3]; expected.len()];
        for worker in workers {
            for (dst, src) in reduced.iter_mut().zip(worker.finish()) {
                for axis in 0..3 {
                    dst[axis] += src[axis];
                }
            }
        }
        let worst = expected
            .iter()
            .zip(reduced)
            .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            worst < 1e-11,
            "RI-J {worker_count}-worker reduction: {worst:.3e}"
        );
    }

    assert!(
        plan.worker_scratch_bytes_upper_bound()
            > plan.worker_materialized_batch_bytes_upper_bound(),
        "the RI-J worker bound must include recurrence scratch"
    );
}

#[test]
fn rij_screened_plan_compacts_zero_density_shell_pairs() {
    let main = orbital_basis();
    let aux = aux_basis();
    let nao = main.nao();
    let mut density = vec![0.0; nao * nao];
    density[0] = 1.0;
    let coefficients = random_gamma(aux.nao(), 0x5C4E_EA10);
    let exact = main.rij_grad(&aux, &density, &coefficients).unwrap();
    let screened = main
        .rij_grad_screened(
            &aux,
            &density,
            &coefficients,
            &main.schwarz_bounds(),
            &aux.schwarz_aux_bounds(),
            1.0e-12,
        )
        .unwrap();

    assert!(screened.len() < exact.len());
    assert!(screened.active_aux_shell_triples() < screened.full_aux_shell_triples());
    assert!(screened.auxiliary_selection_entries() <= screened.active_aux_shell_triples());
    assert_eq!(screened.eval(0..screened.len()), exact.eval(0..exact.len()));
}

#[test]
fn rij_worker_reuses_one_workspace_across_ranges() {
    let main = orbital_basis();
    let aux = aux_basis();
    let nao = main.nao();
    let naux = aux.nao();
    let raw = random_gamma(nao * nao, 0xC011_0B1C);
    let mut density = vec![0.0; nao * nao];
    for i in 0..nao {
        for j in 0..nao {
            density[i * nao + j] = raw[i * nao + j] + raw[j * nao + i];
        }
    }
    let coefficients = random_gamma(naux, 0xA11C_E551);
    let plan = main.rij_grad(&aux, &density, &coefficients).unwrap();
    let expected = plan.eval(0..plan.len());
    let mut worker = plan.worker();
    worker.eval(0..1);
    worker.eval(1..3);
    worker.eval(3..plan.len());
    let actual = worker.finish();

    let worst = expected
        .iter()
        .zip(actual)
        .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
        .fold(0.0_f64, f64::max);
    assert!(worst < 1e-12, "RI-J reusable worker mismatch: {worst:.3e}");
}

#[test]
fn rij_pair_costs_include_primitive_work() {
    let main = orbital_basis();
    let aux = aux_basis();
    let nao = main.nao();
    let density = vec![0.0; nao * nao];
    let coefficients = vec![0.0; aux.nao()];
    let plan = main.rij_grad(&aux, &density, &coefficients).unwrap();

    // Canonical pairs are (s,s), (p,s), (p,p), (d,s), (d,p), (d,d).
    // The direct three-center derivative traverses every orbital primitive
    // pair for every Cartesian output, so equal output sizes are not equal
    // work when contraction depths differ.
    assert_eq!(plan.pair_costs(), vec![4, 6, 9, 12, 18, 36]);
}

#[test]
fn eri_3c_rij_batched_gradient_matches_general_contraction() {
    let centers = [A0, A1, A2, [0.5, 0.4, -0.7]];
    let main = Basis::new(
        centers
            .iter()
            .map(|&center| Shell::new(0, center, vec![1.1, 0.4], vec![0.6, 0.5]).unwrap())
            .collect(),
    );
    let aux = Basis::new(
        centers
            .iter()
            .map(|&center| Shell::new(0, center, vec![0.9], vec![1.0]).unwrap())
            .collect(),
    );
    let nao = main.nao();
    let naux = aux.nao();
    let raw = random_gamma(nao * nao, 0xBA7C_4004);
    let mut density = vec![0.0; nao * nao];
    for i in 0..nao {
        for j in 0..nao {
            density[i * nao + j] = raw[i * nao + j] + raw[j * nao + i];
        }
    }
    let coefficients = random_gamma(naux, 0x51AD_0004);
    let gamma = (0..nao)
        .flat_map(|i| {
            let density = &density;
            let coefficients = &coefficients;
            (0..nao).flat_map(move |j| coefficients.iter().map(move |&c| density[i * nao + j] * c))
        })
        .collect::<Vec<_>>();

    let expected = main.eri_3c_grad_contract(&aux, &gamma).unwrap();
    let actual = main
        .eri_3c_grad_contract_rij(&aux, &density, &coefficients)
        .unwrap();
    let worst = expected
        .iter()
        .zip(actual)
        .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
        .fold(0.0_f64, f64::max);
    assert!(worst < 1e-11, "batched RI-J gradient: {worst:.3e}");
}

#[test]
fn eri_2c_grad_contract_translational_invariance() {
    let aux = aux_basis();
    let gamma = random_gamma(aux.nao() * aux.nao(), 0xC0FF_EE11);
    let forces = aux.eri_2c_grad_contract(&gamma).unwrap();
    for axis in 0..3 {
        let s: f64 = forces.iter().map(|f| f[axis]).sum();
        assert!(s.abs() < TI_TOL, "2c TI residual (axis {axis}) = {s:.3e}");
    }
}

/// 3c-vs-4c cross-check via the Gaussian product theorem: a (dummy-free) aux
/// `s` shell of exponent `α` on center C satisfies
/// `(μν|P) = k · (μν|κλ)` with `κ, λ` real `s` shells of exponent `α/2` on C
/// and `k` a geometry-independent normalization ratio. So the 3c contracted
/// gradient must equal `eri_grad_contract` on the combined basis with the
/// corresponding 4c gamma — the 4c path never sees a dummy.
#[test]
fn eri_3c_grad_contract_matches_4c_product_construction() {
    let main = Basis::new(vec![
        Shell::new(0, A0, vec![0.8], vec![1.0]).unwrap(),
        Shell::new(1, A1, vec![0.9], vec![1.0]).unwrap(),
    ]);
    let aux_exps = [1.2_f64, 0.7]; // one s shell per atom, atoms shared
    let aux = Basis::new(vec![
        Shell::new(0, A0, vec![aux_exps[0]], vec![1.0]).unwrap(),
        Shell::new(0, A1, vec![aux_exps[1]], vec![1.0]).unwrap(),
    ]);
    let nao = main.nao(); // 4
    let naux = aux.nao(); // 2
    let gamma3 = random_gamma(nao * nao * naux, 0xABCD_EF01);
    let forces3 = main.eri_3c_grad_contract(&aux, &gamma3).unwrap();

    // Combined basis: main shells, then the κ/λ halves of each aux s shell.
    let centers = [A0, A1];
    let mut shells4 = main.shells().to_vec();
    for (i, &e) in aux_exps.iter().enumerate() {
        shells4.push(Shell::new(0, centers[i], vec![e / 2.0], vec![1.0]).unwrap());
        shells4.push(Shell::new(0, centers[i], vec![e / 2.0], vec![1.0]).unwrap());
    }
    let combined = Basis::new(shells4);
    let n4 = combined.nao(); // nao + 2·naux = 8
    assert_eq!(combined.atoms(), main.atoms());

    // Geometry-independent ratio k_P = (00|κ_P λ_P) / (00|P), from the values.
    let eri4 = combined.eri();
    let idx4 = |i: usize, j: usize, k: usize, l: usize| ((i * n4 + j) * n4 + k) * n4 + l;
    let k_ratio: Vec<f64> = (0..naux)
        .map(|p| {
            let v3 = main.eri_3c_block(&aux, 0, 0, p)[0];
            let (ka, la) = (nao + 2 * p, nao + 2 * p + 1);
            eri4[idx4(0, 0, ka, la)] / v3
        })
        .collect();
    // gamma4[μ,ν,κ_P,λ_P] = Γ3[μ,ν,P] / k_P; everything else zero.
    let mut gamma4 = vec![0.0; n4 * n4 * n4 * n4];
    for i in 0..nao {
        for j in 0..nao {
            for (p, &k) in k_ratio.iter().enumerate() {
                let (ka, la) = (nao + 2 * p, nao + 2 * p + 1);
                // Aux AO index = p (each aux shell is a single s function).
                gamma4[idx4(i, j, ka, la)] = gamma3[(i * nao + j) * naux + p] / k;
            }
        }
    }
    let forces4 = combined.eri_grad_contract(&gamma4).unwrap();
    assert_eq!(forces4.len(), forces3.len());
    let mut worst = 0.0_f64;
    for (f3, f4) in forces3.iter().zip(&forces4) {
        for axis in 0..3 {
            worst = worst.max((f3[axis] - f4[axis]).abs());
        }
    }
    assert!(
        worst < 1e-10,
        "3c vs 4c product construction: worst {worst:.3e}"
    );
}

// ---------------------------------------------------------------------------
// Error paths.
// ---------------------------------------------------------------------------

#[test]
fn eri_3c_grad_contract_rejects_atom_mismatch() {
    let main = orbital_basis();
    let off = [2.0, 2.0, 2.0]; // not a main-basis atom
    let aux = Basis::new(vec![Shell::new(0, off, vec![1.0], vec![1.0]).unwrap()]);
    let gamma = vec![0.0; main.nao() * main.nao() * aux.nao()];
    assert_eq!(
        main.eri_3c_grad_contract(&aux, &gamma).unwrap_err(),
        IntegralError::ChargeNotOnAtom { center: off }
    );
    // Same atoms but missing one in aux is also a mismatch.
    let aux_partial = Basis::new(vec![Shell::new(0, A0, vec![1.0], vec![1.0]).unwrap()]);
    let gamma = vec![0.0; main.nao() * main.nao() * aux_partial.nao()];
    assert!(matches!(
        main.eri_3c_grad_contract(&aux_partial, &gamma),
        Err(IntegralError::ChargeNotOnAtom { .. })
    ));
}

#[test]
fn df_grad_contract_rejects_wrong_gamma_length() {
    let main = orbital_basis();
    let aux = aux_basis();
    let bad3 = vec![0.0; main.nao() * main.nao() * aux.nao() - 1];
    assert_eq!(
        main.eri_3c_grad_contract(&aux, &bad3).unwrap_err(),
        IntegralError::GammaLengthMismatch {
            expected: main.nao() * main.nao() * aux.nao(),
            got: bad3.len()
        }
    );
    let bad2 = vec![0.0; aux.nao() * aux.nao() + 1];
    assert_eq!(
        aux.eri_2c_grad_contract(&bad2).unwrap_err(),
        IntegralError::GammaLengthMismatch {
            expected: aux.nao() * aux.nao(),
            got: bad2.len()
        }
    );
}

#[test]
fn df_grad_contract_rejects_l7_shells() {
    let beyond_i_shell = |c| Shell::new(7, c, vec![1.0], vec![1.0]).unwrap();
    let s_shell = |c| Shell::new(0, c, vec![1.0], vec![1.0]).unwrap();
    let err = IntegralError::AngularMomentumTooHighForGradient { l: 7, max: 6 };
    // l = 7 in the orbital basis.
    let main = Basis::new(vec![beyond_i_shell(A0)]);
    let aux = Basis::new(vec![s_shell(A0)]);
    let gamma = vec![0.0; main.nao() * main.nao() * aux.nao()];
    assert_eq!(main.eri_3c_grad_contract(&aux, &gamma).unwrap_err(), err);
    // l = 7 in the aux basis.
    let main = Basis::new(vec![s_shell(A0)]);
    let aux = Basis::new(vec![beyond_i_shell(A0)]);
    let gamma = vec![0.0; main.nao() * main.nao() * aux.nao()];
    assert_eq!(main.eri_3c_grad_contract(&aux, &gamma).unwrap_err(), err);
    // l = 6 in the 2c metric basis.
    let gamma = vec![0.0; aux.nao() * aux.nao()];
    assert_eq!(aux.eri_2c_grad_contract(&gamma).unwrap_err(), err);
}

// ---------------------------------------------------------------------------
// High-L corners (slow): differentiated shells at l = 5, raised to l = 6.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "slow high-L corner; run in release with --include-ignored"]
fn eri_2c_l5_invariance() {
    let aux = Basis::new(vec![
        Shell::new(5, A0, vec![1.0], vec![1.0]).unwrap(),
        Shell::new(1, A1, vec![0.9], vec![1.0]).unwrap(),
    ]);
    let gamma = random_gamma(aux.nao() * aux.nao(), 0x4242_4242);
    let forces = aux.eri_2c_grad_contract(&gamma).unwrap();
    for axis in 0..3 {
        let s: f64 = forces.iter().map(|f| f[axis]).sum();
        assert!(s.abs() < TI_TOL, "2c l=5 TI residual = {s:.3e}");
    }
}
