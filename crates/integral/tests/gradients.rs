//! Geometric first-derivative validation — **engine-independent**.
//!
//! Checks for every derivative type (S, T, V, ERI): **translational invariance**
//! `Σ_atoms ∂O/∂R = 0` to machine precision, Rys vs OS/HGP agreement, and
//! contracted paths against the materialized tensors and recorded PySCF values.

use integral::{Basis, Engine, Shell};

mod gth_gradients;

/// Translational-invariance tolerance (machine precision, with accumulation).
const TI_TOL: f64 = 1e-10;

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

/// A mixed-L, distinct-non-collinear-centre molecule (carries the m4 lesson:
/// non-zero shift structure on every centre).
fn test_basis() -> Basis {
    let a0 = [0.0, 0.0, 0.0];
    let a1 = [0.9, 0.1, -0.2];
    let a2 = [-0.3, 0.8, 0.55];
    Basis::new(vec![
        Shell::new(0, a0, vec![3.4, 0.8], vec![0.4, 0.6]).unwrap(),
        Shell::new(1, a0, vec![1.1], vec![1.0]).unwrap(),
        Shell::new(2, a1, vec![0.9], vec![1.0]).unwrap(),
        Shell::new(1, a2, vec![1.3, 0.5], vec![0.5, 0.7]).unwrap(),
    ])
}

fn charges_of(basis: &Basis) -> Vec<([f64; 3], f64)> {
    basis
        .atoms()
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, (i + 1) as f64))
        .collect()
}

#[test]
fn overlap_grad_contract_matches_materialized_reference() {
    // Source pair: ref/pyscf/pyscf/grad/rhf.py::{get_ovlp,grad_elec}.
    // The materialized gradient is the
    // reference for the direct shell-pair contraction.
    let basis = test_basis();
    let nao = basis.nao();
    let mut density = vec![0.0; nao * nao];
    for row in 0..nao {
        for col in 0..=row {
            let value = ((row * 17 + col * 13 + 5) as f64).sin();
            density[row * nao + col] = value;
            density[col * nao + row] = value;
        }
    }
    let dense = basis.overlap_grad().unwrap();
    let direct = basis.overlap_grad_contract(&density).unwrap();
    let mut worst = 0.0_f64;
    for (atom, value) in direct.iter().enumerate() {
        for axis in 0..3 {
            let expected = dense
                .block(atom, axis)
                .iter()
                .zip(&density)
                .map(|(gradient, density)| gradient * density)
                .sum::<f64>();
            worst = worst.max((value[axis] - expected).abs());
        }
    }
    assert!(worst < 1.0e-11, "direct overlap contraction: {worst:.3e}");
}

/// PySCF `grad.rhf.hcore_generator` contracts derivative-specific one-electron
/// integrals with the density instead of materializing `[atom,3,ao,ao]`.
#[test]
fn hcore_contract_matches_full_gradient_contraction() {
    let basis = test_basis();
    let charges = charges_of(&basis);
    let density = basis.overlap();
    let kinetic = basis.kinetic_grad().unwrap();
    let nuclear = basis.nuclear_grad(&charges).unwrap();
    let expected: Vec<[f64; 3]> = (0..basis.atoms().len())
        .map(|atom| {
            std::array::from_fn(|axis| {
                kinetic
                    .block(atom, axis)
                    .iter()
                    .zip(nuclear.block(atom, axis))
                    .zip(&density)
                    .map(|((t, v), d)| (t + v) * d)
                    .sum::<f64>()
            })
        })
        .collect::<Vec<_>>();

    let actual = basis.hcore_grad_contract(&charges, &density).unwrap();
    for (atom, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() < 1.0e-10,
                "atom {atom} axis {axis}: contracted {} != full {}",
                actual[axis],
                expected[axis]
            );
        }
    }
}

#[test]
fn hcore_screened_contract_compacts_zero_density_shell_pairs() {
    let basis = test_basis();
    let charges = charges_of(&basis);
    let mut density = vec![0.0; basis.nao() * basis.nao()];
    density[0] = 1.0;
    let exact = basis.hcore_grad_contract(&charges, &density).unwrap();
    let (screened, stats) = basis
        .hcore_grad_contract_screened(&charges, &density, &basis.schwarz_bounds(), 1.0e-12)
        .unwrap();

    assert!(stats.shell_pairs_evaluated() < stats.shell_pairs_total());
    assert_eq!(screened, exact);
}

fn eri_test_basis() -> Basis {
    let a0 = [0.0, 0.0, 0.0];
    let a1 = [0.8, -0.2, 0.3];
    let a2 = [-0.4, 0.6, 0.1];
    Basis::new(vec![
        Shell::new(1, a0, vec![1.6, 0.5], vec![0.5, 0.6]).unwrap(),
        Shell::new(2, a1, vec![0.9], vec![1.0]).unwrap(),
        Shell::new(0, a2, vec![0.7], vec![1.0]).unwrap(),
    ])
}

/// Deterministic pseudo-random two-particle density with the full 8-fold ERI
/// permutational symmetry (LCG-seeded; each canonical quadruple's value is
/// written to all eight permutation slots).
fn random_symmetric_gamma(nao: usize) -> Vec<f64> {
    let mut g = vec![0.0; nao.pow(4)];
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let idx = |i: usize, j: usize, k: usize, l: usize| ((i * nao + j) * nao + k) * nao + l;
    for i in 0..nao {
        for j in 0..=i {
            for k in 0..nao {
                for l in 0..=k {
                    let v = next();
                    for (a, b, c, d) in [
                        (i, j, k, l),
                        (j, i, k, l),
                        (i, j, l, k),
                        (j, i, l, k),
                        (k, l, i, j),
                        (l, k, i, j),
                        (k, l, j, i),
                        (l, k, j, i),
                    ] {
                        g[idx(a, b, c, d)] = v;
                    }
                }
            }
        }
    }
    g
}

/// `eri_grad_contract` must equal the explicit contraction of the full
/// `eri_grad` tensor with the same gamma — per engine, on a mixed s/p/d basis.
#[test]
fn eri_grad_contract_matches_explicit_contraction() {
    let basis = eri_test_basis();
    let gamma = random_symmetric_gamma(basis.nao());
    for engine in [Engine::Rys, Engine::OsHgp, Engine::Auto] {
        let full = basis.eri_grad_with(engine).unwrap();
        let forces = basis.eri_grad_contract_with(engine, &gamma).unwrap();
        assert_eq!(forces.len(), basis.atoms().len());
        let mut worst = 0.0_f64;
        for (ai, f) in forces.iter().enumerate() {
            for (axis, &got) in f.iter().enumerate() {
                let want: f64 = full
                    .block(ai, axis)
                    .iter()
                    .zip(&gamma)
                    .map(|(d, g)| d * g)
                    .sum();
                worst = worst.max((got - want).abs());
            }
        }
        assert!(
            worst < 1e-10,
            "contracted vs explicit ({engine:?}): worst {worst:.3e}"
        );
    }
}

/// The contracted force sums to zero over atoms, per component — the same
/// translational invariance as the full tensor, exact up to round-off.
#[test]
fn eri_grad_contract_translational_invariance() {
    let basis = eri_test_basis();
    let gamma = random_symmetric_gamma(basis.nao());
    for engine in [Engine::Rys, Engine::OsHgp] {
        let forces = basis.eri_grad_contract_with(engine, &gamma).unwrap();
        for axis in 0..3 {
            let s: f64 = forces.iter().map(|f| f[axis]).sum();
            assert!(
                s.abs() < TI_TOL,
                "contracted TI residual ({engine:?}, axis {axis}) = {s:.3e}"
            );
        }
    }
}

#[test]
fn eri_grad_contract_rejects_wrong_gamma_length() {
    let basis = eri_test_basis();
    let bad = vec![0.0; basis.nao().pow(4) - 1];
    assert!(matches!(
        basis.eri_grad_contract(&bad),
        Err(integral::IntegralError::GammaLengthMismatch { .. })
    ));
}

fn direct_j_density(nao: usize) -> Vec<f64> {
    let mut density = vec![0.0; nao * nao];
    let mut state = 1_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    for row in 0..nao {
        for col in 0..=row {
            let value = next() - 0.5;
            density[row * nao + col] = value;
            density[col * nao + row] = value;
        }
    }
    density
}

fn contract_bra_j_by_atom(
    basis: &Basis,
    bra: &integral::BraGradient1e,
    density: &[f64],
) -> Vec<[f64; 3]> {
    let nao = basis.nao();
    let atoms = basis.atoms();
    let mut out = vec![[0.0; 3]; atoms.len()];
    let mut offset = 0;
    for shell in basis.shells() {
        let atom = atoms
            .iter()
            .position(|center| *center == shell.center())
            .expect("shell center belongs to basis atom");
        for axis in 0..3 {
            for mu in offset..offset + shell.n_func() {
                for nu in 0..nao {
                    out[atom][axis] +=
                        2.0 * bra.block(axis)[mu * nao + nu] * density[mu * nao + nu];
                }
            }
        }
        offset += shell.n_func();
    }
    out
}

/// PySCF 2.13.1 fixture generated from the exact setup and contraction shape in
/// `ref/pyscf/pyscf/scf/test/test_vhf.py::KnownValues::test_direct_mapdm`:
/// a nonsymmetric `numpy.random.seed(1)` density and the complete
/// `-einsum('nijkl,lk->nij', int2e_ip1_sph, dm)` map. The compact custom p/s
/// basis keeps the committed fixture reviewable while exercising ordered bra
/// blocks, within-shell functions, and off-diagonal `s2kl` density sums.
#[test]
fn direct_j_bra_map_matches_pyscf_nonsymmetric_fixture_elementwise() {
    let basis = Basis::new(vec![
        Shell::new_spherical(1, [0.0, 0.0, 0.0], vec![1.1], vec![1.0]).unwrap(),
        Shell::new_spherical(0, [0.8, -0.2, 0.3], vec![0.7], vec![1.0]).unwrap(),
    ]);
    let density = [
        4.17022004702574001e-1,
        7.20324493442158098e-1,
        1.14374817344886637e-4,
        3.02332572631839769e-1,
        1.46755890817113044e-1,
        9.23385947687977993e-2,
        1.86260211377670903e-1,
        3.45560727043047744e-1,
        3.96767474230669936e-1,
        5.38816734003356945e-1,
        4.19194514403294805e-1,
        6.85219500396759496e-1,
        2.04452249731517433e-1,
        8.78117436390945416e-1,
        2.73875931979261633e-2,
        6.70467510178402226e-1,
    ];
    let expected = [
        8.28289651625944978e-2,
        -1.77984581909802347e-1,
        -1.70570730453458941e-1,
        -5.10753152877176930e-1,
        1.01356495608500741e-1,
        1.47397422864672029e-1,
        -5.14104783844847139e-4,
        -1.34483284620874055e-2,
        1.21747840655119399e-1,
        -5.14104783844847139e-4,
        1.54800086059236758e-1,
        3.00689862954044984e-1,
        3.12193813533494569e-1,
        3.68905595623951060e-2,
        -2.31523915378200745e-1,
        -8.71544909691640418e-2,
        1.01356495608500741e-1,
        1.47397422864672001e-1,
        -5.14104783844846923e-4,
        -1.34483284620874055e-2,
        -2.43111392959214800e-1,
        2.44375448879513707e-2,
        -1.83373358924103252e-1,
        -1.20205166350927772,
        -5.14104783844846923e-4,
        1.08945212184475074e-1,
        1.00526787795755024e-1,
        3.19572334413150555e-3,
        2.28355174771824349e-1,
        8.08567240703383039e-1,
        1.07751644624413750e-1,
        1.92075983148833451e-1,
        1.21747840655119385e-1,
        -5.14104783844846923e-4,
        1.54800086059236758e-1,
        3.00689862954044984e-1,
        -5.14104783844846923e-4,
        1.08945212184475074e-1,
        1.00526787795755052e-1,
        3.19572334413151249e-3,
        -2.35708729764650099e-1,
        -1.78814289722548064e-1,
        3.85216798614533562e-2,
        -1.03738433787468165,
        -1.64021708355336748e-1,
        1.90768621651617974e-2,
        7.66140681781379951e-1,
        2.42984176326097798e-2,
    ];
    let bounds = basis.schwarz_bounds();
    let plan = basis.direct_j_grad(&density, &bounds, 0.0).unwrap();
    let (actual, _) = plan.eval(0..plan.len());
    let worst = actual
        .as_slice()
        .iter()
        .zip(expected)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 1.0e-11,
        "PySCF nonsymmetric direct map: {worst:.3e}"
    );
}

/// Focused translation of
/// `ref/pyscf/pyscf/scf/test/test_vhf.py::KnownValues::test_direct_mapdm`
/// (`int2e_ip1`, `s2kl`, `lk->s1ij`) plus
/// `ref/pyscf/pyscf/grad/rhf.py::grad_elec`'s atom slice and factor of two.
/// The existing materialized ERI derivative supplies the reference contraction.
#[test]
fn direct_j_bra_map_matches_materialized_coulomb_gradient() {
    let basis = eri_test_basis();
    let density = direct_j_density(basis.nao());
    let expected = basis.eri_grad_contract_coulomb_density(&density).unwrap();
    let bounds = basis.schwarz_bounds();
    let plan = basis.direct_j_grad(&density, &bounds, 0.0).unwrap();
    let (bra, stats) = plan.eval(0..plan.len());
    let actual = contract_bra_j_by_atom(&basis, &bra, &density);
    let worst = actual
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(worst < 1.0e-10, "direct int2e_ip1 map: {worst:.3e}");

    let nsh = basis.shells().len();
    let canonical_pairs = nsh * (nsh + 1) / 2;
    assert_eq!(plan.len(), canonical_pairs);
    assert_eq!(stats.bra_pair_tasks, canonical_pairs);
    assert_eq!(stats.bra_orientations, nsh * nsh);
    assert_eq!(stats.shell_pair_products_total, nsh * nsh * canonical_pairs);
    assert_eq!(
        stats.shell_pair_products_evaluated,
        stats.shell_pair_products_total
    );
}

/// The production Coulomb-force path needs only the scalar density contraction,
/// not PySCF's intermediate `[3, nao, nao]` `int2e_ip1` map.  Its canonical
/// bra-pair traversal must reproduce the same energy derivative while sharing
/// one maximum-angular-momentum recurrence between the two bra centers.
#[test]
fn direct_j_energy_gradient_matches_bra_map_with_fewer_recurrences() {
    let basis = eri_test_basis();
    let density = direct_j_density(basis.nao());
    let bounds = basis.schwarz_bounds();

    let map = basis.direct_j_grad(&density, &bounds, 0.0).unwrap();
    let (bra, map_stats) = map.eval(0..map.len());
    let expected = contract_bra_j_by_atom(&basis, &bra, &density);

    let (actual, stats) = basis.direct_j_energy_grad(&density, &bounds, 0.0).unwrap();
    let worst = actual
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 1.0e-10,
        "direct scalar Coulomb gradient: {worst:.3e}"
    );

    let nsh = basis.shells().len();
    let canonical_pairs = nsh * (nsh + 1) / 2;
    assert_eq!(stats.bra_pair_tasks, canonical_pairs);
    assert_eq!(
        stats.shell_pair_products_evaluated,
        canonical_pairs * canonical_pairs
    );
    assert_eq!(
        stats.master_recurrences,
        stats.shell_pair_products_evaluated
    );
    assert_eq!(
        stats.master_recurrences,
        stats.fused_canonical_recurrence_model
    );
    assert_eq!(
        stats.primitive_quartet_recurrences,
        stats.fused_canonical_primitive_recurrence_model
    );
    assert!(
        stats.master_recurrences < stats.legacy_unscreened_recurrence_model,
        "fused scalar path must launch fewer shell recurrences: {} vs legacy {}",
        stats.master_recurrences,
        stats.legacy_unscreened_recurrence_model
    );
    assert!(
        stats.primitive_quartet_recurrences < stats.legacy_unscreened_primitive_recurrence_model,
        "fused scalar path must run fewer primitive recurrences: {} vs legacy {}",
        stats.primitive_quartet_recurrences,
        stats.legacy_unscreened_primitive_recurrence_model
    );
    assert!(
        stats.master_recurrences < map_stats.shell_pair_products_evaluated,
        "canonical scalar path must evaluate fewer shell-pair products"
    );
}

/// PySCF `pyscf/gto/test/test_basis_parser.py::test_optimize_contraction`
/// supplies these two carbon s contractions with an identical exponent list.
/// Repeating that shipped fixture on two centers exercises the direct-J
/// general-contraction kernel without changing the AO ordering.
fn pyscf_optimized_contraction_basis() -> Basis {
    let exponents = vec![2.9412494, 0.6834831, 0.2222899];
    let first = vec![-0.09996723, 0.39951283, 0.70011547];
    let second = vec![0.15591627, 0.60768372, 0.39195739];
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], exponents.clone(), first.clone()).unwrap(),
        Shell::new(0, [0.0, 0.0, 0.0], exponents.clone(), second.clone()).unwrap(),
        Shell::new(0, [0.7, -0.3, 0.4], exponents.clone(), first).unwrap(),
        Shell::new(0, [0.7, -0.3, 0.4], exponents, second).unwrap(),
    ])
}

/// The grouped production plan never constructs the old ordinary shell-pair
/// work model. The vector counter covers `shell_pairs`,
/// `ordinary_pair_data`, and `ordered_pair_lengths`.
#[test]
fn grad_work_model_is_off() {
    let basis = pyscf_optimized_contraction_basis();
    let density = direct_j_density(basis.nao());
    let bounds = basis.schwarz_bounds();
    let (_, stats) = basis.direct_j_energy_grad(&density, &bounds, 0.0).unwrap();
    let work_model = [
        stats.fused_canonical_recurrence_model,
        stats.fused_canonical_primitive_recurrence_model,
        stats.legacy_unscreened_recurrence_model,
        stats.legacy_unscreened_primitive_recurrence_model,
    ];

    assert_eq!(stats.diagnostic_work_model_vectors, 0);
    assert_eq!(work_model, [0; 4]);
}

#[test]
fn direct_j_energy_gradient_groups_pyscf_optimized_contractions() {
    let basis = pyscf_optimized_contraction_basis();
    let density = direct_j_density(basis.nao());
    let bounds = basis.schwarz_bounds();

    let map = basis.direct_j_grad(&density, &bounds, 0.0).unwrap();
    let (bra, _) = map.eval(0..map.len());
    let expected = contract_bra_j_by_atom(&basis, &bra, &density);
    let (actual, stats) = basis.direct_j_energy_grad(&density, &bounds, 0.0).unwrap();
    let worst = actual
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 1.0e-10,
        "general-contracted scalar Coulomb gradient: {worst:.3e}"
    );

    assert_eq!(stats.generalized_shell_groups, 2);
    assert_eq!(stats.generalized_pair_tasks, 3);
    assert_eq!(stats.bra_pair_tasks, 10);
    assert_eq!(stats.shell_pair_products_total, 100);
    assert_eq!(stats.shell_pair_products_evaluated, 70);
    assert_eq!(stats.shell_pair_products_skipped_translation, 30);
    assert_eq!(stats.master_recurrences, 6);
    assert_eq!(stats.master_recurrences_skipped_translation, 3);
    assert_eq!(stats.bra_pair_tasks_skipped_translation, 1);
    assert!(
        stats.aggregated_hot_weight_terms < stats.unaggregated_hot_channel_terms,
        "preaggregating general contractions must remove hot-loop channel terms: {} vs {}",
        stats.aggregated_hot_weight_terms,
        stats.unaggregated_hot_channel_terms
    );
}

/// PySCF ships this H `DZVP-MOLOPT-SR-GTH` contraction in
/// `pyscf/pbc/gto/basis/gth-dzvp-molopt-sr.dat`: two s channels and one p
/// channel share one five-primitive exponent list. Repeating the shipped basis
/// record on two centres verifies that the scalar direct-J path can reuse one
/// maximum-angular recurrence across both contraction and angular channels.
#[test]
fn direct_j_energy_gradient_groups_pyscf_gth_mixed_angular_channels() {
    let exponents = vec![
        10.068468228533,
        2.680222868089,
        0.791501539122,
        0.239116150487,
        0.082193184441,
    ];
    let s0 = vec![
        -0.033917444900,
        -0.122202212100,
        -0.443818861200,
        -0.453182186600,
        -0.131612861500,
    ];
    let s1 = vec![
        0.059193775500,
        0.843318328900,
        -1.155707115500,
        0.049479621200,
        0.522708738000,
    ];
    let p0 = vec![
        0.009905134400,
        0.122449566500,
        0.477183240900,
        0.547919678200,
        0.869031854000,
    ];
    let shells_at = |center| {
        vec![
            Shell::new(0, center, exponents.clone(), s0.clone()).unwrap(),
            Shell::new(0, center, exponents.clone(), s1.clone()).unwrap(),
            Shell::new(1, center, exponents.clone(), p0.clone()).unwrap(),
        ]
    };
    let basis = Basis::new(
        shells_at([0.0, 0.0, 0.0])
            .into_iter()
            .chain(shells_at([0.9, -0.4, 0.3]))
            .collect(),
    );
    let density = direct_j_density(basis.nao());
    let bounds = basis.schwarz_bounds();

    let map = basis.direct_j_grad(&density, &bounds, 0.0).unwrap();
    let (bra, _) = map.eval(0..map.len());
    let expected = contract_bra_j_by_atom(&basis, &bra, &density);
    let (actual, stats) = basis.direct_j_energy_grad(&density, &bounds, 0.0).unwrap();
    let plan = basis
        .direct_j_energy_grad_plan(&density, &bounds, 0.0)
        .unwrap()
        .expect("mixed-angular GTH fixture must form generalized groups");
    let partials = (0..plan.len())
        .map(|pair| {
            let mut worker = plan.worker();
            worker.eval(pair..pair + 1);
            worker.finish()
        })
        .collect();
    let (split, split_stats) = plan.reduce(partials);
    let midpoint = plan.len() / 2;
    let (range_split, range_split_stats) = plan.reduce(vec![
        plan.eval(0..midpoint),
        plan.eval(midpoint..plan.len()),
    ]);
    let worst = actual
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 1.0e-9,
        "mixed-angular general-contracted Coulomb gradient: {worst:.3e}"
    );
    let split_worst = actual
        .iter()
        .flatten()
        .zip(split.iter().flatten())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        split_worst < 1.0e-11,
        "worker-split generalized Coulomb gradient: {split_worst:.3e}"
    );
    assert_eq!(
        split_stats, stats,
        "worker reduction must preserve exact work accounting"
    );
    assert_eq!(
        range_split, actual,
        "strict plan.eval subranges must remain unreconstructed partial sums"
    );
    assert_eq!(
        range_split_stats, stats,
        "strict plan.eval subranges must preserve exact work accounting"
    );

    assert_eq!(stats.generalized_shell_groups, 2);
    assert_eq!(stats.generalized_pair_tasks, 3);
    assert_eq!(stats.bra_pair_tasks, 21);
    assert_eq!(stats.shell_pair_products_total, 441);
    assert_eq!(stats.shell_pair_products_evaluated, 315);
    assert_eq!(stats.shell_pair_products_skipped_translation, 126);
    assert_eq!(stats.master_recurrences, 6);
    assert_eq!(stats.master_recurrences_skipped_translation, 3);
    assert_eq!(stats.primitive_quartet_recurrences, 3_750);
}

#[test]
fn direct_j_energy_gradient_screens_whole_pyscf_gth_generalized_groups() {
    let exponents = vec![
        10.068468228533,
        2.680222868089,
        0.791501539122,
        0.239116150487,
        0.082193184441,
    ];
    let s0 = vec![
        -0.033917444900,
        -0.122202212100,
        -0.443818861200,
        -0.453182186600,
        -0.131612861500,
    ];
    let s1 = vec![
        0.059193775500,
        0.843318328900,
        -1.155707115500,
        0.049479621200,
        0.522708738000,
    ];
    let p0 = vec![
        0.009905134400,
        0.122449566500,
        0.477183240900,
        0.547919678200,
        0.869031854000,
    ];
    let shells_at = |center| {
        vec![
            Shell::new(0, center, exponents.clone(), s0.clone()).unwrap(),
            Shell::new(0, center, exponents.clone(), s1.clone()).unwrap(),
            Shell::new(1, center, exponents.clone(), p0.clone()).unwrap(),
        ]
    };
    let basis = Basis::new(
        shells_at([0.0, 0.0, 0.0])
            .into_iter()
            .chain(shells_at([7.0, -3.0, 2.0]))
            .collect(),
    );
    let density = direct_j_density(basis.nao());
    let bounds = basis.schwarz_bounds();
    let (exact, _) = basis.direct_j_energy_grad(&density, &bounds, 0.0).unwrap();
    let (production_screened, production_stats) = basis
        .direct_j_energy_grad(&density, &bounds, 1.0e-12)
        .unwrap();
    let screening_error = exact
        .iter()
        .flatten()
        .zip(production_screened.iter().flatten())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        screening_error < 1.0e-11,
        "production grouped screening changed the force by {screening_error:.3e}"
    );
    println!(
        "grouped direct-J production screening: skipped_master={} error={screening_error:.3e}",
        production_stats.master_recurrences_skipped_screening
    );
    let (gradient, stats) = basis
        .direct_j_energy_grad(&density, &bounds, 1.0e100)
        .unwrap();
    assert_eq!(stats.generalized_shell_groups, 2);
    assert_eq!(stats.generalized_pair_tasks, 3);
    assert_eq!(stats.master_recurrences, 0);
    assert!(
        stats.shell_pair_products_skipped_schwarz > 0,
        "a cutoff above every grouped derivative bound must skip the fused recurrences"
    );
    assert!(gradient.iter().flatten().all(|value| value.abs() < 1.0e-15));
}

/// The plan partitions canonical bra pairs. Worker-local matrices and counters
/// must reduce to the serial result regardless of the partition boundary.
#[test]
fn direct_j_bra_map_partitions_canonical_pairs() {
    let basis = eri_test_basis();
    let density = direct_j_density(basis.nao());
    let bounds = basis.schwarz_bounds();
    let plan = basis.direct_j_grad(&density, &bounds, 0.0).unwrap();
    let split = plan.len() / 2;
    let (serial, serial_stats) = plan.eval(0..plan.len());
    let mut left = plan.worker();
    left.eval(0..split);
    let (mut partitioned, mut partitioned_stats) = left.finish();
    let mut right = plan.worker();
    right.eval(split..plan.len());
    let (right, right_stats) = right.finish();
    partitioned.add_assign(&right);
    partitioned_stats.add_assign(right_stats);
    assert_eq!(partitioned, serial);
    assert_eq!(partitioned_stats, serial_stats);
}

/// PySCF-shaped `q_ip1*q_eri` and `dm_cond1` screening must skip real work
/// while retaining the direct-map result at the production cutoff.
#[test]
fn direct_j_bra_map_uses_gradient_schwarz_and_density_screening() {
    let basis = eri_test_basis();
    let mut density = direct_j_density(basis.nao());
    // Preserve the exact `CVHFnr_dm_cond1` shape while making one shipped-test
    // shell block rigorously empty, so this focused slice exercises the density
    // prescreen without relying on a machine-dependent near-cutoff quartet.
    let last = basis.shells().last().unwrap();
    let first = basis.nao() - last.n_func();
    for ao in first..basis.nao() {
        for other in 0..basis.nao() {
            density[ao * basis.nao() + other] = 0.0;
            density[other * basis.nao() + ao] = 0.0;
        }
    }
    let bounds = basis.schwarz_bounds();
    let unscreened = basis
        .direct_j_grad(&density, &bounds, 0.0)
        .unwrap()
        .eval(0..basis.shells().len() * (basis.shells().len() + 1) / 2)
        .0;
    let plan = basis.direct_j_grad(&density, &bounds, 1.0e-12).unwrap();
    let (screened, stats) = plan.eval(0..plan.len());
    let worst = screened
        .as_slice()
        .iter()
        .zip(unscreened.as_slice())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 1.0e-10,
        "screened direct int2e_ip1 map: {worst:.3e}"
    );
    assert!(
        stats.shell_pair_products_skipped_density > 0,
        "fixture must exercise CVHFnr_dm_cond1 screening"
    );

    let q_plan = basis.direct_j_grad(&density, &bounds, 1.0e100).unwrap();
    let (_, q_stats) = q_plan.eval(0..q_plan.len());
    assert!(
        q_stats.shell_pair_products_skipped_schwarz > 0,
        "fixture must exercise int2e_ip1ip2 Schwarz screening"
    );
}

#[test]
fn translational_invariance_one_electron() {
    let basis = test_basis();
    let charges = charges_of(&basis);
    assert!(basis.overlap_grad().unwrap().max_translational_residual() < TI_TOL);
    assert!(basis.kinetic_grad().unwrap().max_translational_residual() < TI_TOL);
    assert!(
        basis
            .nuclear_grad(&charges)
            .unwrap()
            .max_translational_residual()
            < TI_TOL
    );
}

#[test]
fn translational_invariance_eri_both_engines() {
    let basis = eri_test_basis();
    for engine in [Engine::Rys, Engine::OsHgp] {
        let r = basis
            .eri_grad_with(engine)
            .unwrap()
            .max_translational_residual();
        assert!(r < TI_TOL, "ERI TI residual ({engine:?}) = {r:.3e}");
    }
}

#[test]
fn both_engines_agree_on_eri_gradient() {
    let basis = eri_test_basis();
    let rys = basis.eri_grad_with(Engine::Rys).unwrap();
    let os = basis.eri_grad_with(Engine::OsHgp).unwrap();
    let mut worst = 0.0_f64;
    for ai in 0..basis.atoms().len() {
        for axis in 0..3 {
            worst = worst.max(max_abs_diff(rys.block(ai, axis), os.block(ai, axis)));
        }
    }
    assert!(worst < 1e-10, "Rys vs OS/HGP ERI grad: worst {worst:.3e}");
}

/// Spherical shells: the c2s transform is linear and per-index, so gradients of
/// spherical integrals are the transform of the Cartesian gradients. Check TI
/// holds for a spherical basis too.
#[test]
fn spherical_overlap_grad_invariance() {
    let a0 = [0.0, 0.0, 0.0];
    let a1 = [0.7, 0.2, -0.3];
    let basis = Basis::new(vec![
        Shell::new_spherical(2, a0, vec![1.2, 0.4], vec![0.5, 0.6]).unwrap(),
        Shell::new_spherical(1, a1, vec![0.9], vec![1.0]).unwrap(),
    ]);
    let g = basis.overlap_grad().unwrap();
    assert!(g.max_translational_residual() < TI_TOL);
}
