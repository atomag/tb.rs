use super::*;

/// A counting/ownership sink over a flat `nao⁴` buffer: records which bra-pair
/// wrote each element and *panics on any second write*. Used to verify, with no
/// dependence on the numerical values, that the 4-fold scatter writes each
/// output element **exactly once** (no second write) and that the per-bra-pair
/// write sets are **mutually disjoint** (the previous owner, if any, is a
/// different bra-pair — also caught by the same single-write panic, since the
/// buffer is shared across all bra-pairs in the sweep).
struct CountSink<'a> {
    nao: usize,
    owner: &'a mut [i64],
    current: i64,
}

impl EriSink for CountSink<'_> {
    fn put(&mut self, mu: usize, nu: usize, la: usize, sg: usize, _v: f64) {
        let idx = ((mu * self.nao + nu) * self.nao + la) * self.nao + sg;
        assert_eq!(
            self.owner[idx], -1,
            "element {idx} written twice: now by bra-pair {}, previously by {}",
            self.current, self.owner[idx]
        );
        self.owner[idx] = self.current;
    }
}

fn mixed_basis() -> Basis {
    // Distinct L on distinct centers so no accidental symmetry hides a bug, plus
    // a repeated-L pair to exercise i == j / k == l collapses, plus a spherical
    // shell so the c2s path is covered.
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.4, 0.5], vec![0.6, 0.5]).unwrap(),
        Shell::new(1, [0.6, -0.3, 0.2], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(1, [0.6, -0.3, 0.2], vec![0.4], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [-0.4, 0.7, -0.1], vec![1.1], vec![1.0]).unwrap(),
    ])
}

/// Published PySCF STO-3G hydrogen basis repeated on a short molecular
/// chain. This is the real orbital basis fixture already used by
/// `crates/integral/tests/df.rs`, not a synthetic one-function model.
fn hydrogen_chain_sto3g_basis(natom: usize) -> Basis {
    Basis::new(
        (0..natom)
            .map(|atom| {
                Shell::new(
                    0,
                    [0.0, 0.0, atom as f64 * 1.4],
                    vec![3.42525091, 0.62391373, 0.16885540],
                    vec![0.15432897, 0.53532814, 0.44463454],
                )
                .unwrap()
            })
            .collect(),
    )
}

#[test]
fn write_coverage_exactly_once_and_disjoint() {
    // Numerics-independent: drive the real scatter with an ownership counter and
    // assert every output element is written exactly once across the whole build
    // (items 8 & 9: exactly-once coverage + mutually-disjoint bra-pair spans).
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let n4 = builder.output_len();
    let mut owner = vec![-1i64; n4];
    for (p, &(i, j)) in builder.bra_pairs().iter().enumerate() {
        let mut sink = CountSink {
            nao: builder.nao,
            owner: &mut owner,
            current: p as i64,
        };
        builder.run_bra_pair(i, j, &mut sink);
    }
    // Full coverage: no element left unwritten (combined with the single-write
    // panic in `put`, this proves exactly-once over all nao⁴ elements).
    let unwritten = owner.iter().filter(|&&o| o == -1).count();
    assert_eq!(unwritten, 0, "{unwritten} output elements never written");
}

#[test]
fn partition_claims_every_row_once() {
    // The row-level disjointness/coverage invariant: partition hands every (μ,ν)
    // row to exactly one bra-pair. `claim_row` panics on a double-claim; here we
    // assert full coverage (the debug_assert inside partition checks the same,
    // but we make it explicit and build-independent).
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let mut out = vec![0.0; builder.output_len()];
    let tasks = builder.partition(&mut out);

    let nao = builder.nao;
    let total_rows: usize = tasks
        .iter()
        .map(|t| t.ij_band.len() + t.ji_band.len())
        .sum();
    assert_eq!(total_rows, nao * nao, "bra-pairs do not cover all rows");
    assert_eq!(tasks.len(), builder.bra_pairs().len());
}

/// Deterministic full-symmetric pseudo-density for contraction tests.
fn test_density(nao: usize) -> Vec<f64> {
    let mut density = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..nao {
            let value =
                0.1 + 0.03 * ((mu * 7 + nu * 3) % 11) as f64 - 0.02 * ((mu + nu) % 5) as f64;
            density[mu * nao + nu] = value;
            density[nu * nao + mu] = value;
        }
    }
    density
}

#[test]
fn incore_cache_matches_direct_contraction() {
    // The stored canonical blocks replayed through the 8-fold scatter must
    // reproduce the direct screened sweep's Coulomb matrix within the
    // builder's documented tolerance contract.
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1e-14;
    let density = test_density(builder.nao);

    let (direct, _) = builder
        .contract_coulomb_screened(&density, &bounds, tau)
        .unwrap();
    let cache = builder
        .build_coulomb_cache_range(&bounds, tau, 0..builder.bra_pairs().len())
        .unwrap();
    let cached = builder
        .contract_coulomb_cached_range(&cache, &density, 0..cache.entry_count())
        .unwrap();

    let peak = direct.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    let mut worst = 0.0_f64;
    for (&d, &c) in direct.iter().zip(&cached) {
        worst = worst.max((d - c).abs());
    }
    assert!(
        worst < 1e-11 * peak.max(1.0),
        "cache replay differs from direct contraction by {worst:e} (peak {peak:e})"
    );
}

/// Deterministic **nonsymmetric** pseudo-density. The pair-space replay
/// folds the 8-fold symmetry into density weights, so a symmetric density
/// would hide a wrong bra/ket weight (with `P = Pᵀ` the transposed term is
/// indistinguishable from the direct one).
fn nonsymmetric_test_density(nao: usize) -> Vec<f64> {
    let mut density = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..nao {
            density[mu * nao + nu] = 0.05 + 0.031 * ((mu * 5 + nu * 13) % 17) as f64
                - 0.017 * ((mu * 3 + 1) % 7) as f64
                + 0.011 * (nu % 4) as f64;
        }
    }
    let asymmetry = (0..nao)
        .flat_map(|mu| (0..nao).map(move |nu| (mu, nu)))
        .map(|(mu, nu)| (density[mu * nao + nu] - density[nu * nao + mu]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        asymmetry > 1e-3,
        "test density must be genuinely nonsymmetric (max |P - Pᵀ| = {asymmetry:e})"
    );
    density
}

/// Compare two `nao²` Coulomb matrices under the builder's tolerance
/// contract (absolute residual against the reference peak).
fn assert_coulomb_close(reference: &[f64], candidate: &[f64], what: &str) {
    assert_eq!(reference.len(), candidate.len());
    let peak = reference.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    let mut worst = 0.0_f64;
    for (&r, &c) in reference.iter().zip(candidate) {
        worst = worst.max((r - c).abs());
    }
    assert!(
        worst < 1e-11 * peak.max(1.0),
        "{what}: worst absolute diff {worst:e} (peak {peak:e})"
    );
}

#[test]
fn incore_cache_matches_direct_contraction_for_nonsymmetric_density() {
    // J(μν) = Σ_λσ (μν|λσ) P(λσ) only picks up the symmetric part of P, but
    // the *replay* must still reproduce the direct sweep for an arbitrary P
    // — the pair-space weights symmetrize P themselves, and getting that
    // wrong (e.g. dropping the transposed term, or adding it where the
    // permutation is a degenerate duplicate) is invisible under a symmetric
    // density. `tau = 0` keeps every quartet so this is a pure replay test.
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 0.0;
    let density = nonsymmetric_test_density(builder.nao);

    let direct = builder.contract_coulomb(&density).unwrap();
    let cache = builder
        .build_coulomb_cache_range(&bounds, tau, 0..builder.bra_pairs().len())
        .unwrap();
    let cached = builder
        .contract_coulomb_cached_range(&cache, &density, 0..cache.entry_count())
        .unwrap();

    assert_coulomb_close(&direct, &cached, "pair-space replay vs direct contraction");
}

#[test]
fn incore_cache_pair_space_replay_matches_scatter8_replay() {
    // Strongest statement of the refactor's contract: the pair-space replay
    // and the AO-level 8-fold permutation scatter it replaced agree on the
    // same cache to summation-order round-off, for a nonsymmetric density.
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 0.0;
    let density = nonsymmetric_test_density(builder.nao);

    let cache = builder
        .build_coulomb_cache_range(&bounds, tau, 0..builder.bra_pairs().len())
        .unwrap();
    let reference = builder
        .contract_coulomb_cached_range_scatter8(&cache, &density, 0..cache.entry_count())
        .unwrap();
    let pair_space = builder
        .contract_coulomb_cached_range(&cache, &density, 0..cache.entry_count())
        .unwrap();

    assert_coulomb_close(
        &reference,
        &pair_space,
        "pair-space replay vs scatter8 replay",
    );
}

/// Two *identical* shells on one center plus a p shell there: guarantees
/// entries with `i == j`, with `k == l`, and with `bra pair == ket pair`,
/// and adds degenerate shell pairs that are distinct indices but identical
/// functions — the case where a wrong dedup rule still looks plausible.
fn degenerate_pair_basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(1, [0.0, 0.0, 0.0], vec![0.5], vec![1.0]).unwrap(),
        Shell::new(0, [0.35, -0.2, 0.15], vec![1.3], vec![1.0]).unwrap(),
    ])
}

#[test]
fn incore_cache_degenerate_shell_pairs_match_direct_contraction() {
    let basis = degenerate_pair_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 0.0;
    let density = nonsymmetric_test_density(builder.nao);

    let cache = builder
        .build_coulomb_cache_range(&bounds, tau, 0..builder.bra_pairs().len())
        .unwrap();

    // The degenerate branches must actually be exercised, otherwise this is
    // just another copy of the mixed-basis test.
    let mut saw_bra_diagonal = false; // i == j
    let mut saw_ket_diagonal = false; // k == l
    let mut saw_self_quartet = false; // bra pair == ket pair
    for &(p, q, _) in &cache.entries {
        let (i, j) = builder.plan.pairs[p as usize];
        let (k, l) = builder.plan.pairs[q as usize];
        saw_bra_diagonal |= i == j;
        saw_ket_diagonal |= k == l;
        saw_self_quartet |= p == q;
    }
    assert!(saw_bra_diagonal && saw_ket_diagonal && saw_self_quartet);

    let direct = builder.contract_coulomb(&density).unwrap();
    let cached = builder
        .contract_coulomb_cached_range(&cache, &density, 0..cache.entry_count())
        .unwrap();
    assert_coulomb_close(&direct, &cached, "degenerate-pair replay vs direct");

    let reference = builder
        .contract_coulomb_cached_range_scatter8(&cache, &density, 0..cache.entry_count())
        .unwrap();
    assert_coulomb_close(&reference, &cached, "degenerate-pair replay vs scatter8");
}

#[test]
fn incore_cache_split_ranges_reduce_to_full_contraction() {
    // Entry ranges contracted separately and summed must equal the whole
    // contraction: the parallel replay's reduction contract.
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1e-14;
    let density = test_density(builder.nao);

    let cache = builder
        .build_coulomb_cache_range(&bounds, tau, 0..builder.bra_pairs().len())
        .unwrap();
    let whole = builder
        .contract_coulomb_cached_range(&cache, &density, 0..cache.entry_count())
        .unwrap();
    let split = cache.entry_count() / 2;
    let first = builder
        .contract_coulomb_cached_range(&cache, &density, 0..split)
        .unwrap();
    let second = builder
        .contract_coulomb_cached_range(&cache, &density, split..cache.entry_count())
        .unwrap();
    for ((&w, &a), &b) in whole.iter().zip(&first).zip(&second) {
        assert!((w - (a + b)).abs() < 1e-13, "split reduction mismatch");
    }
}

#[test]
fn incore_cache_estimate_matches_build_and_merge() {
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1e-14;
    let tasks = builder.bra_pairs().len();

    let estimate = builder.coulomb_cache_estimate_bytes(&bounds, tau).unwrap();
    let whole = builder
        .build_coulomb_cache_range(&bounds, tau, 0..tasks)
        .unwrap();
    assert_eq!(estimate, whole.len_bytes());

    // Chunked build + merge equals the single-range build.
    let mid = tasks / 2;
    let merged = CoulombEriCache::merge(vec![
        builder
            .build_coulomb_cache_range(&bounds, tau, 0..mid)
            .unwrap(),
        builder
            .build_coulomb_cache_range(&bounds, tau, mid..tasks)
            .unwrap(),
    ]);
    assert_eq!(merged.entry_count(), whole.entry_count());
    assert_eq!(merged.len_bytes(), whole.len_bytes());
    let density = test_density(builder.nao);
    let a = builder
        .contract_coulomb_cached_range(&whole, &density, 0..whole.entry_count())
        .unwrap();
    let b = builder
        .contract_coulomb_cached_range(&merged, &density, 0..merged.entry_count())
        .unwrap();
    assert_eq!(a, b);
}

#[test]
fn incore_parallel_cache_is_bit_identical_to_range_build_and_merge() {
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1e-14;
    let tasks = builder.bra_pairs().len();
    let boundaries = [0, 1, 1, tasks / 2, tasks];

    let chunks = boundaries
        .windows(2)
        .map(|range| builder.build_coulomb_cache_range(&bounds, tau, range[0]..range[1]))
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let merged = CoulombEriCache::merge(chunks);
    let parallel = builder
        .build_coulomb_cache_parallel(&bounds, tau, &boundaries)
        .unwrap();

    assert_eq!(parallel.entries, merged.entries);
    assert_eq!(parallel.values, merged.values);
    assert_eq!(parallel.stats, merged.stats);
    for (&actual, &expected) in parallel.values.iter().zip(&merged.values) {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "parallel cache value differs at the bit level"
        );
    }
}

#[test]
fn incore_cache_range_counts_match_fill_writes() {
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1e-14;
    let tasks = builder.bra_pairs().len();
    let boundaries = [0, 1, 1, tasks / 2, tasks];
    let mut global_value_offset = 37;

    for range in boundaries.windows(2) {
        let task_range = range[0]..range[1];
        let counts = builder.count_coulomb_cache_range(&bounds, tau, task_range.clone());
        let mut entries = vec![(u32::MAX, u32::MAX, usize::MAX); counts.entry_count];
        let mut values = vec![f64::NAN; counts.value_count];
        let written = builder.fill_coulomb_cache_range(
            &bounds,
            tau,
            tau,
            task_range,
            global_value_offset,
            &mut entries,
            &mut values,
        );

        assert_eq!(written.entry_count, counts.entry_count);
        assert_eq!(written.value_count, counts.value_count);
        assert!(entries.iter().all(|&(p, q, offset)| {
            p != u32::MAX
                && q != u32::MAX
                && offset >= global_value_offset
                && offset < global_value_offset + counts.value_count
        }));
        assert!(values.iter().all(|value| !value.is_nan()));
        global_value_offset += counts.value_count;
    }
}

// ---------------------------------------------------------------------
// Adaptive threshold-split (partial incore store) tests.
// ---------------------------------------------------------------------

/// A basis wide enough for a nontrivial split: mixed angular momenta (so
/// stored blocks have very different byte weights) spread over four centers
/// (so the Schwarz bounds span many orders of magnitude and the split has
/// somewhere meaningful to cut).
fn split_test_basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![3.0, 0.7], vec![0.4, 0.7]).unwrap(),
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.3], vec![1.0]).unwrap(),
        Shell::new(1, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
        Shell::new(0, [1.4, 0.0, 0.0], vec![2.0], vec![1.0]).unwrap(),
        Shell::new(1, [1.4, 0.0, 0.0], vec![0.5], vec![1.0]).unwrap(),
        Shell::new(0, [2.8, 0.3, 0.0], vec![1.2], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [2.8, 0.3, 0.0], vec![0.7], vec![1.0]).unwrap(),
        Shell::new(0, [4.2, -0.2, 0.4], vec![0.9], vec![1.0]).unwrap(),
    ])
}

/// The Cauchy-Schwarz bound of the canonical quartet `(bra pair p, ket pair
/// q)` — the quantity the split thresholds on.
fn quartet_bound(builder: &EriBuilder<'_>, bounds: &[f64], p: usize, q: usize) -> f64 {
    let nsh = builder.shells.len();
    let (i, j) = builder.plan.pairs[p];
    let (k, l) = builder.plan.pairs[q];
    shell_pair_bound(bounds, nsh, i, j) * shell_pair_bound(bounds, nsh, k, l)
}

/// `(bound, exact bytes)` for every canonical quartet surviving `tau`,
/// derived independently of the plan so the plan's arithmetic is checked
/// against a second implementation of the same cost model.
fn canonical_quartet_costs(
    builder: &EriBuilder<'_>,
    bounds: &[f64],
    tau: f64,
) -> Vec<(f64, usize)> {
    let entry_bytes = std::mem::size_of::<(u32, u32, usize)>();
    let mut out = Vec::new();
    for p in 0..builder.plan.pairs.len() {
        let (i, j) = builder.plan.pairs[p];
        for q in 0..=p {
            let (k, l) = builder.plan.pairs[q];
            let bound = quartet_bound(builder, bounds, p, q);
            if bound < tau {
                continue;
            }
            let bytes = builder.plan.nfunc[i]
                * builder.plan.nfunc[j]
                * builder.plan.nfunc[k]
                * builder.plan.nfunc[l]
                * std::mem::size_of::<f64>()
                + entry_bytes;
            out.push((bound, bytes));
        }
    }
    out
}

/// Tied bound groups in descending bound order: `(bound, group bytes,
/// group count)`.
fn tied_bound_groups(mut costs: Vec<(f64, usize)>) -> Vec<(f64, usize, usize)> {
    costs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut groups: Vec<(f64, usize, usize)> = Vec::new();
    for (bound, bytes) in costs {
        match groups.last_mut() {
            Some(last) if last.0 == bound => {
                last.1 += bytes;
                last.2 += 1;
            }
            _ => groups.push((bound, bytes, 1)),
        }
    }
    groups
}

/// Hot + cold for one plan, plus the invariants that must hold for any
/// budget: the built store matches the plan byte for byte and entry for
/// entry, and no stored quartet lies below `q_star`.
fn split_coulomb(
    builder: &EriBuilder<'_>,
    bounds: &[f64],
    tau: f64,
    plan: &CoulombThresholdSplitPlan,
    density: &[f64],
) -> Vec<f64> {
    let tasks = builder.bra_pairs().len();
    let hot = builder
        .build_coulomb_cache_banded(bounds, tau, plan.q_star(), &[0, tasks / 2, tasks])
        .unwrap();
    assert_eq!(
        hot.len_bytes(),
        plan.hot_bytes(),
        "planned hot bytes must be the built store's exact size"
    );
    assert_eq!(hot.entry_count(), plan.hot_entries());
    for &(p, q, _) in &hot.entries {
        assert!(
            quartet_bound(builder, bounds, p as usize, q as usize) >= plan.q_star(),
            "stored quartet below q*"
        );
    }

    let j_hot = builder
        .contract_coulomb_cached_range(&hot, density, 0..hot.entry_count())
        .unwrap();
    let (j_cold, _) = builder
        .contract_coulomb_screened_banded_range(density, bounds, tau, plan.q_star(), 0..tasks)
        .unwrap();
    j_hot.iter().zip(&j_cold).map(|(a, b)| a + b).collect()
}

#[test]
fn threshold_split_parity_with_full_store_and_direct() {
    let basis = split_test_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1e-12;
    let tasks = builder.bra_pairs().len();

    let full_bytes = builder.coulomb_cache_estimate_bytes(&bounds, tau).unwrap();
    let plan = builder
        .coulomb_threshold_split_plan(&bounds, tau, full_bytes / 2)
        .unwrap();
    // The split must actually be a split, otherwise this test proves nothing.
    assert!(
        plan.hot_entries() > 0 && plan.cold_quartets() > 0,
        "budget did not produce a nontrivial split: {plan:?}"
    );
    assert!(plan.q_star() > tau && plan.q_star().is_finite());
    assert_eq!(plan.total_bytes(), full_bytes);

    let full_store = builder
        .build_coulomb_cache_parallel(&bounds, tau, &[0, tasks])
        .unwrap();

    for (label, density) in [
        ("symmetric", test_density(builder.nao)),
        ("nonsymmetric", nonsymmetric_test_density(builder.nao)),
    ] {
        let split = split_coulomb(&builder, &bounds, tau, &plan, &density);
        let replay = builder
            .contract_coulomb_cached_range(&full_store, &density, 0..full_store.entry_count())
            .unwrap();
        let (direct, _) = builder
            .contract_coulomb_screened(&density, &bounds, tau)
            .unwrap();

        assert_coulomb_close(
            &replay,
            &split,
            &format!("{label}: split vs full-store replay"),
        );
        assert_coulomb_close(&direct, &split, &format!("{label}: split vs fully direct"));
    }
}

#[test]
fn threshold_split_respects_every_budget() {
    let basis = split_test_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1e-12;
    let tasks = builder.bra_pairs().len();
    let density = nonsymmetric_test_density(builder.nao);

    let full_bytes = builder.coulomb_cache_estimate_bytes(&bounds, tau).unwrap();
    let smallest_entry = canonical_quartet_costs(&builder, &bounds, tau)
        .iter()
        .map(|&(_, bytes)| bytes)
        .min()
        .unwrap();
    let (direct, _) = builder
        .contract_coulomb_screened(&density, &bounds, tau)
        .unwrap();

    let budgets = [
        0,
        smallest_entry - 1, // smaller than any single entry ⇒ hot band empty
        full_bytes / 8,
        full_bytes / 4,
        full_bytes / 2,
        full_bytes * 3 / 4,
        full_bytes - 1,
        full_bytes,
        full_bytes * 2, // larger than the full store ⇒ degenerates to it
    ];
    for budget in budgets {
        let plan = builder
            .coulomb_threshold_split_plan(&bounds, tau, budget)
            .unwrap();
        assert!(
            plan.hot_bytes() <= budget,
            "budget {budget} exceeded by {plan:?}"
        );
        assert_eq!(
            plan.hot_entries() + plan.cold_quartets(),
            plan.total_entries()
        );

        if budget < smallest_entry {
            assert!(plan.is_fully_direct(), "expected empty hot band: {plan:?}");
            assert_eq!(plan.q_star(), f64::INFINITY);
            assert_eq!(plan.hot_bytes(), 0);
        }
        if budget >= full_bytes {
            assert!(plan.is_full_store(), "expected full store: {plan:?}");
            assert_eq!(plan.q_star(), tau);
            assert_eq!(plan.hot_bytes(), full_bytes);
            // q* = tau semantics: the banded build is the unbanded build.
            let banded = builder
                .build_coulomb_cache_banded(&bounds, tau, plan.q_star(), &[0, tasks])
                .unwrap();
            let unbanded = builder
                .build_coulomb_cache_parallel(&bounds, tau, &[0, tasks])
                .unwrap();
            assert_eq!(banded.entries, unbanded.entries);
            assert_eq!(banded.values, unbanded.values);
        }

        let split = split_coulomb(&builder, &bounds, tau, &plan, &density);
        assert_coulomb_close(
            &direct,
            &split,
            &format!("budget {budget}: split vs direct"),
        );
    }
}

/// Identical shells on two centers: every Schwarz bound takes one of two
/// values, so the quartet bounds collapse onto a handful of large tied
/// groups — the case the boundary rule has to be explicit about.
fn tied_bound_basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(0, [1.1, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(0, [1.1, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
    ])
}

#[test]
fn threshold_split_tie_groups_are_excluded_whole_and_derivation_is_stable() {
    let basis = tied_bound_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 0.0;
    let density = nonsymmetric_test_density(builder.nao);

    let groups = tied_bound_groups(canonical_quartet_costs(&builder, &bounds, tau));
    // Degeneracy is the point of this basis: few distinct bounds, each shared.
    assert!(
        groups.len() >= 2 && groups.iter().any(|&(_, _, count)| count > 1),
        "tie basis produced no degenerate bound groups: {groups:?}"
    );

    // Walk every tied group boundary and cut the budget *inside* the group.
    let mut cumulative = 0usize;
    for (index, &(bound, group_bytes, _)) in groups.iter().enumerate() {
        assert!(group_bytes > 1, "group too small to straddle");
        let budget = cumulative + group_bytes / 2; // strictly inside this group
        let plan = builder
            .coulomb_threshold_split_plan(&bounds, tau, budget)
            .unwrap();

        // Deterministic: a second derivation is identical.
        let again = builder
            .coulomb_threshold_split_plan(&bounds, tau, budget)
            .unwrap();
        assert_eq!(plan, again, "plan derivation is not deterministic");

        // The straddling group is excluded *whole*: the hot band stops at
        // the previous group's bound and holds exactly its cumulative bytes.
        assert_eq!(
            plan.hot_bytes(),
            cumulative,
            "tied group at bound {bound:e} was partially admitted"
        );
        let expected_q_star = if index == 0 {
            f64::INFINITY
        } else {
            groups[index - 1].0
        };
        assert_eq!(plan.q_star(), expected_q_star);
        let expected_entries: usize = groups[..index].iter().map(|&(_, _, n)| n).sum();
        assert_eq!(plan.hot_entries(), expected_entries);
        assert!(plan.hot_bytes() <= budget);
        // ...and the group really would not have fit.
        assert!(cumulative + group_bytes > budget);

        // Parity still holds at every one of these boundaries.
        let (direct, _) = builder
            .contract_coulomb_screened(&density, &bounds, tau)
            .unwrap();
        let split = split_coulomb(&builder, &bounds, tau, &plan, &density);
        assert_coulomb_close(&direct, &split, "tie-boundary split vs direct");

        cumulative += group_bytes;
    }
}

/// A chain of four centers each carrying a tight `s`, a diffuse `s` and a
/// `p` — uniform enough in block size that the timing measures the split
/// itself rather than one outsized shell, and large enough (78 shell pairs,
/// 3081 canonical quartets) to be representative.
fn timing_basis() -> Basis {
    let mut shells = Vec::new();
    for (index, x) in [0.0_f64, 1.6, 3.2, 4.8].into_iter().enumerate() {
        let center = [x, 0.15 * index as f64, -0.1 * index as f64];
        shells.push(Shell::new(0, center, vec![4.0, 1.1], vec![0.35, 0.75]).unwrap());
        shells.push(Shell::new(0, center, vec![0.32], vec![1.0]).unwrap());
        shells.push(Shell::new(1, center, vec![0.75], vec![1.0]).unwrap());
    }
    Basis::new(shells)
}

#[test]
fn threshold_split_timing_at_half_budget() {
    // Not a performance assertion (CI machines vary) — a reported measurement
    // of hot+cold replay against the fully-direct sweep it replaces.
    use crate::time::Instant;

    let basis = timing_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1e-12;
    let tasks = builder.bra_pairs().len();
    let density = nonsymmetric_test_density(builder.nao);

    let full_bytes = builder.coulomb_cache_estimate_bytes(&bounds, tau).unwrap();
    let plan = builder
        .coulomb_threshold_split_plan(&bounds, tau, full_bytes / 2)
        .unwrap();
    let hot = builder
        .build_coulomb_cache_banded(&bounds, tau, plan.q_star(), &[0, tasks])
        .unwrap();

    let full = builder
        .build_coulomb_cache_parallel(&bounds, tau, &[0, tasks])
        .unwrap();

    let reps = 5;
    let start = Instant::now();
    for _ in 0..reps {
        let j_hot = builder
            .contract_coulomb_cached_range(&hot, &density, 0..hot.entry_count())
            .unwrap();
        let (j_cold, _) = builder
            .contract_coulomb_screened_banded_range(&density, &bounds, tau, plan.q_star(), 0..tasks)
            .unwrap();
        std::hint::black_box(j_hot.iter().zip(&j_cold).map(|(a, b)| a + b).sum::<f64>());
    }
    let split_time = start.elapsed();

    let start = Instant::now();
    for _ in 0..reps {
        let (j, _) = builder
            .contract_coulomb_screened(&density, &bounds, tau)
            .unwrap();
        std::hint::black_box(j.iter().sum::<f64>());
    }
    let direct_time = start.elapsed();

    let start = Instant::now();
    for _ in 0..reps {
        let j = builder
            .contract_coulomb_cached_range(&full, &density, 0..full.entry_count())
            .unwrap();
        std::hint::black_box(j.iter().sum::<f64>());
    }
    let full_time = start.elapsed();

    eprintln!(
        "threshold split @ 50% byte budget\n  \
         basis: nao = {}, {} shell pairs, {} canonical quartets surviving tau = {:e}\n  \
         plan:  q* = {:e}, hot {} entries / {} B ({:.1}% of quartets), cold {} quartets\n  \
         per contraction: hot+cold {:?} | fully direct {:?} | full store {:?}\n  \
         speedup vs fully direct: {:.2}x (full store: {:.2}x)",
        builder.nao,
        tasks,
        plan.total_entries(),
        tau,
        plan.q_star(),
        plan.hot_entries(),
        plan.hot_bytes(),
        100.0 * plan.hot_fraction(),
        plan.cold_quartets(),
        split_time / reps,
        direct_time / reps,
        full_time / reps,
        direct_time.as_secs_f64() / split_time.as_secs_f64(),
        direct_time.as_secs_f64() / full_time.as_secs_f64(),
    );
}

#[test]
fn serial_build_matches_basis_eri_tolerance() {
    // Quick in-module value sanity (the rigorous comparison, incl. the
    // bit-identical subset, lives in tests/eri_builder.rs).
    let basis = mixed_basis();
    let reference = basis.eri();
    let built = EriBuilder::new(&basis).build();
    assert_eq!(reference.len(), built.len());
    let peak = reference.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    let floor = 1e-3 * peak;
    let mut worst_sig = 0.0_f64;
    let mut worst_abs = 0.0_f64;
    for (&r, &b) in reference.iter().zip(&built) {
        let dv = (r - b).abs();
        worst_abs = worst_abs.max(dv);
        if r.abs() >= floor {
            worst_sig = worst_sig.max(dv / r.abs());
        }
    }
    assert!(
        worst_sig < 1e-11,
        "worst significant relative diff {worst_sig:e}"
    );
    assert!(
        worst_abs < 1e-11 * peak.max(1.0) + 1e-12,
        "worst absolute diff {worst_abs:e} (peak {peak:e})"
    );
}

// PySCF source pair:
//   pyscf/ao2mo/test/test_addons.py::KnownValues.test_restore8
//   pyscf/scf/test/test_rhf.py::KnownValues.test_dot_eri_dm
// These tests retain the established real integral blocks above while
// changing only the resident symmetry/precision representation.

#[test]
fn s8_cache_fill_is_bitwise_identical_across_rayon_pools() {
    let basis = degenerate_pair_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tasks = builder.bra_pairs().len();
    let density = builder
        .pack_coulomb_density_s8(&test_density(builder.nao))
        .unwrap();
    let all_f32 = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let build = |workers, exception_bytes| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            let plan = builder
                .coulomb_s8_cache_plan(
                    &bounds,
                    0.0,
                    usize::MAX,
                    CoulombS8ExceptionPolicy::byte_capped(exception_bytes),
                    Some(&density),
                )
                .unwrap();
            builder
                .build_coulomb_s8_cache(&bounds, plan, &[0, 1, tasks / 2, tasks])
                .unwrap()
        })
    };
    let contract = |cache: &CoulombS8Cache| {
        builder
            .contract_coulomb_s8_cached_rows(cache, &density, 0..tasks)
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    // Exercise each final allocation independently and both allocations together.
    for exception_bytes in [0, all_f32.hot_bytes() / 4, usize::MAX] {
        let serial = build(1, exception_bytes);
        let parallel = build(4, exception_bytes);
        assert_eq!(serial.values64.is_empty(), exception_bytes == 0);
        assert_eq!(serial.values32.is_empty(), exception_bytes == usize::MAX);
        assert_eq!(serial.row_entry_ptr, parallel.row_entry_ptr);
        assert_eq!(serial.row_value_ptr, parallel.row_value_ptr);
        assert_eq!(
            serial.exception_row_entry_ptr,
            parallel.exception_row_entry_ptr
        );
        assert_eq!(
            serial.exception_row_value_ptr,
            parallel.exception_row_value_ptr
        );
        assert_eq!(
            serial
                .values32
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            parallel
                .values32
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            serial
                .values64
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            parallel
                .values64
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(serial.logical_bytes(), parallel.logical_bytes());
        assert_eq!(contract(&serial), contract(&parallel));
    }
}

#[test]
fn s8_cache_progress_is_monotone_on_the_calling_thread() {
    let basis = degenerate_pair_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tasks = builder.bra_pairs().len();
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let owner = std::thread::current().id();
            let plan = builder
                .coulomb_s8_cache_plan(
                    &bounds,
                    0.0,
                    usize::MAX,
                    CoulombS8ExceptionPolicy::none(),
                    None,
                )
                .unwrap();
            let total = plan.hot_entries();
            let mut observed = Vec::new();
            let cache = builder
                .build_coulomb_s8_cache_with_progress(
                    &bounds,
                    plan,
                    &[0, 0, tasks / 2, tasks],
                    |done, expected| {
                        assert_eq!(std::thread::current().id(), owner);
                        assert_eq!(expected, total);
                        observed.push(done);
                    },
                )
                .unwrap();
            assert_eq!(observed.first(), Some(&0));
            assert_eq!(observed.last(), Some(&total));
            assert!(observed.windows(2).all(|pair| pair[0] <= pair[1]));
            assert!(observed.iter().any(|&done| done > 0 && done < total));
            assert_eq!(cache.entry_count(), total);
        });
    }
}

#[test]
fn s8_f32_cache_stores_each_ao_s8_value_once() {
    let basis = degenerate_pair_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tasks = builder.bra_pairs().len();
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let cache = builder
        .build_coulomb_s8_cache(&bounds, plan, &[0, 1, tasks / 2, tasks])
        .unwrap();

    let pair_lengths = builder
        .plan
        .pairs
        .iter()
        .map(|&(i, j)| {
            if i == j {
                builder.plan.nfunc[i] * (builder.plan.nfunc[i] + 1) / 2
            } else {
                builder.plan.nfunc[i] * builder.plan.nfunc[j]
            }
        })
        .collect::<Vec<_>>();
    let expected_values = (0..tasks)
        .flat_map(|p| (0..=p).map(move |q| (p, q)))
        .map(|(p, q)| {
            if p == q {
                pair_lengths[p] * (pair_lengths[p] + 1) / 2
            } else {
                pair_lengths[p] * pair_lengths[q]
            }
        })
        .sum::<usize>();

    assert_eq!(cache.entry_count(), tasks * (tasks + 1) / 2);
    assert_eq!(cache.values32_count(), expected_values);
    assert_eq!(cache.values64_count(), 0);
    assert_eq!(cache.row_entry_ptr[0], 0);
    assert_eq!(cache.row_entry_ptr[tasks], cache.entry_count());
    assert_eq!(cache.row_value_ptr[0], 0);
    assert_eq!(cache.row_value_ptr[tasks], expected_values);
    assert_eq!(cache.q_index_kind(), CoulombS8QIndexKind::TriangularBitset);
    assert_eq!(
        cache
            .pair_desc
            .iter()
            .map(|desc| desc.pair_len as usize)
            .collect::<Vec<_>>(),
        pair_lengths
    );
    assert_eq!(
        cache.capacity_payload_bytes(),
        cache.metadata_bytes()
            + cache.values32_count() * std::mem::size_of::<f32>()
            + cache.values64_count() * std::mem::size_of::<f64>()
    );
}

#[test]
fn s8_f32_coulomb_energy_error_is_bounded_by_certificate() {
    // PySCF scf/hf.py::dot_eri_dm parity on a published molecular basis.
    // The density is deliberately nonsparse, as in the shipped PySCF
    // dot_eri_dm test, so every retained AO-pair participates.
    let basis = hydrogen_chain_sto3g_basis(4);
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1.0e-14;
    let tasks = builder.bra_pairs().len();
    let density = test_density(builder.nao);

    let reference_cache = builder
        .build_coulomb_cache_parallel(&bounds, tau, &[0, tasks])
        .unwrap();
    let reference = builder
        .contract_coulomb_cached_range(&reference_cache, &density, 0..reference_cache.entry_count())
        .unwrap();

    let packed_density = builder.pack_coulomb_density_s8(&density).unwrap();
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            tau,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let cache = builder
        .build_coulomb_s8_cache(&bounds, plan, &[0, tasks / 2, tasks])
        .unwrap();
    let packed = builder
        .contract_coulomb_s8_cached_rows(&cache, &packed_density, 0..tasks)
        .unwrap();
    let actual = builder.expand_coulomb_s8(&packed).unwrap();
    let certificate = builder
        .coulomb_s8_all_f32_storage_energy_bound(&packed_density, &bounds)
        .unwrap();

    let reference_energy = 0.5
        * density
            .iter()
            .zip(&reference)
            .map(|(&d, &j)| d * j)
            .sum::<f64>();
    let actual_energy = 0.5
        * density
            .iter()
            .zip(&actual)
            .map(|(&d, &j)| d * j)
            .sum::<f64>();
    let error = (actual_energy - reference_energy).abs();
    println!("STO-3G H4 s8 f32 J parity: |dE_J|={error:.16e}, certificate={certificate:.16e}");
    assert!(
        error <= certificate,
        "|dE_J|={error:.16e} exceeded certificate {certificate:.16e}"
    );
    assert!(certificate.is_finite() && certificate > 0.0);
    for row in 0..builder.nao {
        for col in 0..builder.nao {
            assert_eq!(
                actual[row * builder.nao + col],
                actual[col * builder.nao + row]
            );
        }
    }
}

#[test]
fn s8_replay_row_partitions_are_payload_balanced_and_reduce_to_whole() {
    let basis = split_test_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1.0e-12;
    let tasks = builder.bra_pairs().len();
    let density = nonsymmetric_test_density(builder.nao);
    let packed_density = builder.pack_coulomb_density_s8(&density).unwrap();
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            tau,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let cache = builder
        .build_coulomb_s8_cache(&bounds, plan, &[0, tasks / 2, tasks])
        .unwrap();

    let boundaries = cache.payload_balanced_row_boundaries(4);
    assert_eq!(boundaries.first(), Some(&0));
    assert_eq!(boundaries.last(), Some(&tasks));
    assert!(boundaries.windows(2).all(|w| w[0] <= w[1]));
    let whole = builder
        .contract_coulomb_s8_cached_rows(&cache, &packed_density, 0..tasks)
        .unwrap();
    let mut reduced = vec![0.0; whole.len()];
    for rows in boundaries.windows(2) {
        let partial = builder
            .contract_coulomb_s8_cached_rows(&cache, &packed_density, rows[0]..rows[1])
            .unwrap();
        for (sum, value) in reduced.iter_mut().zip(partial) {
            *sum += value;
        }
    }
    let worst = whole
        .iter()
        .zip(&reduced)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(worst <= 2.0e-13, "row-reduced replay mismatch {worst:.3e}");

    let row_bytes = (0..tasks)
        .map(|row| cache.row_payload_bytes(row))
        .collect::<Vec<_>>();
    let largest_row = row_bytes.iter().copied().max().unwrap_or(0);
    let loads = boundaries
        .windows(2)
        .map(|rows| row_bytes[rows[0]..rows[1]].iter().sum::<usize>())
        .collect::<Vec<_>>();
    let min_load = loads.iter().copied().min().unwrap_or(0);
    let max_load = loads.iter().copied().max().unwrap_or(0);
    assert!(
        max_load - min_load <= largest_row,
        "payload loads {loads:?} differ by more than largest row {largest_row}"
    );
}

#[test]
fn s8_replay_direct_scf_screening_skips_vanishing_density_blocks() {
    let basis = split_test_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1.0e-12;
    let direct_scf_tol = 1.0e-13;
    let tasks = builder.bra_pairs().len();
    let density = test_density(builder.nao)
        .into_iter()
        .map(|value| value * 1.0e-30)
        .collect::<Vec<_>>();
    let packed_density = builder.pack_coulomb_density_s8(&density).unwrap();
    let density_bounds = builder.direct_scf_coulomb_density_bounds(&density).unwrap();
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            tau,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let cache = builder
        .build_coulomb_s8_cache(&bounds, plan, &[0, tasks / 2, tasks])
        .unwrap();

    let (screened, stats) = builder
        .contract_coulomb_s8_cached_rows_direct_scf(
            &cache,
            &packed_density,
            &bounds,
            &density_bounds,
            direct_scf_tol,
            0..tasks,
        )
        .unwrap();

    assert!(stats.shell_pair_products_total > 0);
    assert_eq!(
        stats.shell_pair_products_skipped,
        stats.shell_pair_products_total
    );
    assert_eq!(stats.direct_scf_tol, direct_scf_tol);
    assert!(screened.iter().all(|value| *value == 0.0));
}

#[test]
fn s8_cold_sweep_direct_scf_screening_preserves_static_partition() {
    let basis = split_test_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1.0e-12;
    let direct_scf_tol = 1.0e-13;
    let tasks = builder.bra_pairs().len();
    let density = test_density(builder.nao)
        .into_iter()
        .map(|value| value * 1.0e-30)
        .collect::<Vec<_>>();
    let density_bounds = builder.direct_scf_coulomb_density_bounds(&density).unwrap();
    let full_plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            tau,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            tau,
            full_plan.hot_bytes() / 2,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    assert!(plan.hot_entries() > 0 && plan.cold_quartets() > 0);
    let cache = builder
        .build_coulomb_s8_cache(&bounds, plan, &[0, tasks / 2, tasks])
        .unwrap();
    let bins = builder
        .coulomb_screened_excluding_s8_cache_task_bins(&bounds, tau, &cache, 4)
        .unwrap();

    let mut static_total = 0usize;
    let mut static_skipped = 0usize;
    let mut dynamic_total = 0usize;
    let mut dynamic_skipped = 0usize;
    for bin in &bins {
        let (cold, static_stats, dynamic_stats) = builder
            .contract_coulomb_screened_excluding_s8_cache_direct_scf_tasks(
                &density,
                &bounds,
                tau,
                &cache,
                &density_bounds,
                direct_scf_tol,
                bin,
            )
            .unwrap();
        assert!(cold.iter().all(|value| *value == 0.0));
        static_total += static_stats.shell_pair_products_total;
        static_skipped += static_stats.shell_pair_products_skipped;
        dynamic_total += dynamic_stats.shell_pair_products_total;
        dynamic_skipped += dynamic_stats.shell_pair_products_skipped;
    }

    assert_eq!(static_total, tasks * tasks);
    assert!(static_skipped > 0);
    assert!(dynamic_total > 0);
    assert_eq!(dynamic_skipped, dynamic_total);
}

#[test]
fn s8_optional_exception_band_promotes_ranked_blocks_within_headroom() {
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tasks = builder.bra_pairs().len();
    let density = test_density(builder.nao);
    let packed_density = builder.pack_coulomb_density_s8(&density).unwrap();

    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::byte_capped(usize::MAX),
            Some(&packed_density),
        )
        .unwrap();
    assert!(plan.promoted_entries() > 0);
    let cache = builder
        .build_coulomb_s8_cache(&bounds, plan, &[0, tasks / 2, tasks])
        .unwrap();
    assert!(cache.values64_count() > 0);
    assert_eq!(cache.values32_count(), 0);

    let reference_cache = builder
        .build_coulomb_cache_parallel(&bounds, 0.0, &[0, tasks])
        .unwrap();
    let reference = builder
        .contract_coulomb_cached_range(&reference_cache, &density, 0..reference_cache.entry_count())
        .unwrap();
    let packed = builder
        .contract_coulomb_s8_cached_rows(&cache, &packed_density, 0..tasks)
        .unwrap();
    let actual = builder.expand_coulomb_s8(&packed).unwrap();
    assert_coulomb_close(&reference, &actual, "all-f64 s8 exception replay");
}

#[test]
fn s8_cost_admitted_hot_plus_cold_is_certificate_bounded() {
    let basis = split_test_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tau = 1.0e-12;
    let tasks = builder.bra_pairs().len();
    let density = test_density(builder.nao);
    let packed_density = builder.pack_coulomb_density_s8(&density).unwrap();
    let full_plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            tau,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            tau,
            full_plan.hot_bytes() / 2,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    assert!(plan.hot_entries() > 0 && plan.cold_quartets() > 0);
    let budget = plan.byte_budget();
    let cache = builder
        .build_coulomb_s8_cache(&bounds, plan, &[0, tasks / 2, tasks])
        .unwrap();
    assert!(cache.logical_bytes() <= budget);
    assert_eq!(cache.logical_bytes(), cache.capacity_payload_bytes());

    let packed_hot = builder
        .contract_coulomb_s8_cached_rows(&cache, &packed_density, 0..tasks)
        .unwrap();
    let mut split = builder.expand_coulomb_s8(&packed_hot).unwrap();
    let bins = builder
        .coulomb_screened_excluding_s8_cache_task_bins(&bounds, tau, &cache, 4)
        .unwrap();
    for bin in &bins {
        let (cold, _) = builder
            .contract_coulomb_screened_excluding_s8_cache_tasks(&density, &bounds, tau, &cache, bin)
            .unwrap();
        for (sum, value) in split.iter_mut().zip(cold) {
            *sum += value;
        }
    }
    let (direct, _) = builder
        .contract_coulomb_screened(&density, &bounds, tau)
        .unwrap();
    let direct_energy = 0.5
        * density
            .iter()
            .zip(&direct)
            .map(|(&d, &j)| d * j)
            .sum::<f64>();
    let split_energy = 0.5
        * density
            .iter()
            .zip(&split)
            .map(|(&d, &j)| d * j)
            .sum::<f64>();
    let certificate = builder
        .coulomb_s8_all_f32_storage_energy_bound(&packed_density, &bounds)
        .unwrap();
    assert!(
        (split_energy - direct_energy).abs() <= certificate,
        "split energy error {:.16e} exceeded certificate {certificate:.16e}",
        (split_energy - direct_energy).abs()
    );
}

// ---- Repairs demanded by the 2026-07-28 critical review -----------------

#[test]
fn triangular_ordinals_are_exact_across_word_boundaries() {
    // 63/64 and 127/128 are where a bitset word rolls over, which is where
    // an off-by-one in `p(p+1)/2 + q` first becomes visible.
    for &(p, q, expected) in &[
        (0usize, 0usize, 0usize),
        (11, 0, 66),
        (11, 8, 74),
        (11, 6, 72), // ordinal 72 -> word 1, bit 8
        (10, 8, 63), // last bit of word 0
        (11, 1, 67),
        (15, 7, 127), // last bit of word 1
        (15, 8, 128), // first bit of word 2
    ] {
        assert_eq!(triangular_ordinal(p, q), expected, "ordinal({p},{q})");
        assert_eq!(checked_triangular_ordinal(p, q), Some(expected));
    }
    // Exhaustive round trip through the bitset over the boundaries.
    let pair_count = 24usize;
    let canonical = checked_triangular_count(pair_count).unwrap();
    assert_eq!(canonical, pair_count * (pair_count + 1) / 2);
    let mut words = vec![0_u64; canonical.div_ceil(64)];
    let mut ordinals = Vec::new();
    for p in 0..pair_count {
        for q in 0..=p {
            let ordinal = triangular_ordinal(p, q);
            assert!(!triangular_word_contains(&words, p, q));
            triangular_word_insert(&mut words, p, q);
            assert!(triangular_word_contains(&words, p, q));
            ordinals.push(ordinal);
        }
    }
    // Every ordinal distinct and exactly covering `0..canonical`.
    ordinals.sort_unstable();
    assert_eq!(ordinals, (0..canonical).collect::<Vec<_>>());
    assert_eq!(
        words.iter().map(|w| w.count_ones() as usize).sum::<usize>(),
        canonical
    );

    // Overflow is reported, not wrapped.
    assert_eq!(checked_triangular_ordinal(usize::MAX, 0), None);
    assert_eq!(checked_triangular_count(usize::MAX), None);
}

#[test]
fn q_index_representations_agree_on_membership() {
    // A synthetic sparse membership set, encoded three ways. All three must
    // answer identically for every `(p, q <= p)`.
    let pair_count = 40usize;
    let canonical = checked_triangular_count(pair_count).unwrap();
    let mut words = vec![0_u64; canonical.div_ceil(64)];
    let mut expected = vec![false; canonical];
    for p in 0..pair_count {
        for q in 0..=p {
            if (p * 7 + q * 3) % 5 == 0 {
                triangular_word_insert(&mut words, p, q);
                expected[triangular_ordinal(p, q)] = true;
            }
        }
    }
    let entry_count = words.iter().map(|w| w.count_ones() as usize).sum::<usize>();

    // The row prefixes the list forms binary-search inside.
    let mut row_entry_ptr = vec![0usize; pair_count + 1];
    for p in 0..pair_count {
        let row = (0..=p)
            .filter(|&q| triangular_word_contains(&words, p, q))
            .count();
        row_entry_ptr[p + 1] = row_entry_ptr[p] + row;
    }

    for kind in [
        CoulombS8QIndexKind::U16,
        CoulombS8QIndexKind::U32,
        CoulombS8QIndexKind::TriangularBitset,
    ] {
        let index = CoulombS8QIndex::from_membership(kind, &words, pair_count);
        assert_eq!(index.kind(), kind);
        assert_eq!(
            index.logical_bytes(),
            s8_q_index_bytes(pair_count, entry_count, kind)
        );
        assert_eq!(index.logical_bytes(), index.capacity_payload_bytes());
        for p in 0..pair_count {
            for q in 0..=p {
                assert_eq!(
                    index.contains(&row_entry_ptr, p, q),
                    expected[triangular_ordinal(p, q)],
                    "{kind:?} membership at ({p}, {q})"
                );
            }
        }
        // `for_each_block` must enumerate exactly the membership set, in
        // ascending canonical order.
        let mut visited = Vec::new();
        index.for_each_block(&row_entry_ptr, |p, q| visited.push((p, q)));
        let want = (0..pair_count)
            .flat_map(|p| (0..=p).map(move |q| (p, q)))
            .filter(|&(p, q)| triangular_word_contains(&words, p, q))
            .collect::<Vec<_>>();
        assert_eq!(visited, want, "{kind:?} block enumeration");
    }
}

#[test]
fn q_index_kind_picks_the_smallest_exact_byte_count() {
    // A density in (1/32, 1/16] is where the old `16E > C` test chose a u32
    // list that is strictly larger than the bitset.
    let pair_count = S8_U16_MAX_PAIR_COUNT + 1; // forces the u32 branch
    let canonical = checked_triangular_count(pair_count).unwrap();
    let entry_count = canonical / 24; // between C/32 and C/16
    let kind = s8_q_index_kind(pair_count, entry_count);
    let bitset = s8_q_index_bytes(
        pair_count,
        entry_count,
        CoulombS8QIndexKind::TriangularBitset,
    );
    let list = s8_q_index_bytes(pair_count, entry_count, CoulombS8QIndexKind::U32);
    assert!(list > bitset, "the test point must favour the bitset");
    assert_eq!(kind, CoulombS8QIndexKind::TriangularBitset);

    // Below C/32 the u32 list wins again.
    let sparse = canonical / 64;
    assert_eq!(
        s8_q_index_kind(pair_count, sparse),
        CoulombS8QIndexKind::U32
    );

    // The u16 boundary: `pair_count == 65536` has largest q = 65535, which
    // fits. The old `pair_count <= u16::MAX` switched one row too early.
    assert_eq!(S8_U16_MAX_PAIR_COUNT, 65_536);
    assert_eq!(
        s8_q_index_kind(S8_U16_MAX_PAIR_COUNT, 1),
        CoulombS8QIndexKind::U16
    );
    assert_eq!(
        s8_q_index_kind(S8_U16_MAX_PAIR_COUNT + 1, 1),
        CoulombS8QIndexKind::U32
    );
    // And the chosen kind is never larger than either alternative.
    for &pairs in &[16usize, 1024, S8_U16_MAX_PAIR_COUNT] {
        let canonical = checked_triangular_count(pairs).unwrap();
        for &entries in &[0usize, 1, canonical / 64, canonical / 24, canonical] {
            let chosen = s8_q_index_kind(pairs, entries);
            let chosen_bytes = s8_q_index_bytes(pairs, entries, chosen);
            let alternative = if chosen == CoulombS8QIndexKind::TriangularBitset {
                CoulombS8QIndexKind::U16
            } else {
                CoulombS8QIndexKind::TriangularBitset
            };
            assert!(
                chosen_bytes <= s8_q_index_bytes(pairs, entries, alternative),
                "{pairs}/{entries}: {chosen:?} is not the smaller representation"
            );
        }
    }
}

/// Dense `nao⁴` restore of an s8 store, value by value, through the public
/// replay: contract against a unit packed vector per AO pair and read the
/// column back out. This exercises every degeneracy (`i == j`, `k == l`,
/// `p == q`) rather than only counting stored values.
fn s8_dense_pair_matrix(
    builder: &EriBuilder<'_>,
    cache: &CoulombS8Cache,
    packed_len: usize,
) -> Vec<f64> {
    let mut matrix = vec![0.0; packed_len * packed_len];
    for column in 0..packed_len {
        let mut unit = vec![0.0; packed_len];
        unit[column] = 1.0;
        let out = builder
            .contract_coulomb_s8_cached_rows(cache, &unit, 0..cache.pair_count())
            .unwrap();
        for (row, value) in out.into_iter().enumerate() {
            matrix[row * packed_len + column] = value;
        }
    }
    matrix
}

#[test]
fn s8_dense_restore_matches_the_reference_for_every_degeneracy() {
    // `degenerate_pair_basis` carries repeated centers and equal exponents,
    // so it contains i == j, k == l and p == q blocks and their products.
    for basis in [degenerate_pair_basis(), mixed_basis(), split_test_basis()] {
        let builder = EriBuilder::new(&basis);
        let bounds = basis.schwarz_bounds();
        let tasks = builder.bra_pairs().len();
        // An all-f64 store, so the comparison isolates the *indexing* from
        // the storage rounding the f32 band deliberately introduces.
        let density = test_density(builder.nao);
        let packed_density = builder.pack_coulomb_density_s8(&density).unwrap();
        let plan = builder
            .coulomb_s8_cache_plan(
                &bounds,
                0.0,
                usize::MAX,
                CoulombS8ExceptionPolicy::byte_capped(usize::MAX),
                Some(&packed_density),
            )
            .unwrap();
        assert_eq!(plan.promoted_entries(), plan.hot_entries());
        let cache = builder
            .build_coulomb_s8_cache(&bounds, plan, &[0, tasks / 2, tasks])
            .unwrap();
        assert_eq!(cache.values32_count(), 0);
        let pair_desc = builder.coulomb_s8_pair_desc().unwrap();
        let packed_len = EriBuilder::coulomb_s8_packed_len(&pair_desc);
        let restored = s8_dense_pair_matrix(&builder, &cache, packed_len);

        // Reference: the same supermatrix from the dense nao⁴ tensor, with
        // the pair-packing weights the s8 replay implies.
        let nao = builder.nao;
        let tensor = basis.eri();
        let mut components = Vec::with_capacity(packed_len);
        for (p, &(i, j)) in builder.plan.pairs.iter().enumerate() {
            let _ = p;
            if i == j {
                for a in 0..builder.plan.nfunc[i] {
                    for b in 0..=a {
                        components.push((builder.plan.offs[i] + a, builder.plan.offs[j] + b));
                    }
                }
            } else {
                for a in 0..builder.plan.nfunc[i] {
                    for b in 0..builder.plan.nfunc[j] {
                        components.push((builder.plan.offs[i] + a, builder.plan.offs[j] + b));
                    }
                }
            }
        }
        assert_eq!(components.len(), packed_len);
        let mut worst = 0.0_f64;
        for (row, &(mu, nu)) in components.iter().enumerate() {
            for (col, &(la, sg)) in components.iter().enumerate() {
                let want = tensor[((mu * nao + nu) * nao + la) * nao + sg];
                let got = restored[row * packed_len + col];
                worst = worst.max((got - want).abs());
            }
        }
        assert!(
            worst <= 1e-12,
            "dense s8 restore deviates by {worst:e} (nao = {nao})"
        );
        // The restored supermatrix must be symmetric, which is what the
        // p == q local-triangle packing and the p > q transpose apply.
        for row in 0..packed_len {
            for col in 0..packed_len {
                assert_eq!(
                    restored[row * packed_len + col],
                    restored[col * packed_len + row],
                    "restored s8 supermatrix is not symmetric at ({row}, {col})"
                );
            }
        }
    }
}

#[test]
fn s8_mixed_ordinary_and_promoted_bands_replay_exactly_once() {
    let basis = split_test_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let tasks = builder.bra_pairs().len();
    let density = test_density(builder.nao);
    let packed_density = builder.pack_coulomb_density_s8(&density).unwrap();

    let all_f32 = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    // A byte allowance that only covers part of the band forces a genuinely
    // mixed store: some blocks f32, some f64.
    let policy = CoulombS8ExceptionPolicy::byte_capped(all_f32.hot_bytes() / 4);
    let plan = builder
        .coulomb_s8_cache_plan(&bounds, 0.0, usize::MAX, policy, Some(&packed_density))
        .unwrap();
    assert!(
        plan.promoted_entries() > 0 && plan.promoted_entries() < plan.hot_entries(),
        "expected a mixed band, got {} of {} promoted",
        plan.promoted_entries(),
        plan.hot_entries()
    );
    let cache = builder
        .build_coulomb_s8_cache(&bounds, plan, &[0, tasks / 2, tasks])
        .unwrap();
    assert!(cache.values32_count() > 0 && cache.values64_count() > 0);
    assert!(cache.exception_q_index_kind().is_some());
    // Every retained block lives in exactly one band.
    assert_eq!(
        cache.entry_count(),
        cache.row_entry_ptr[cache.pair_count()] + cache.exception_row_entry_ptr[cache.pair_count()]
    );

    let pair_desc = builder.coulomb_s8_pair_desc().unwrap();
    let packed_len = EriBuilder::coulomb_s8_packed_len(&pair_desc);
    let restored = s8_dense_pair_matrix(&builder, &cache, packed_len);
    let all_f64 = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::byte_capped(usize::MAX),
            Some(&packed_density),
        )
        .unwrap();
    let exact_cache = builder
        .build_coulomb_s8_cache(&bounds, all_f64, &[0, tasks])
        .unwrap();
    assert_eq!(exact_cache.values32_count(), 0);
    let exact = s8_dense_pair_matrix(&builder, &exact_cache, packed_len);
    let worst = restored
        .iter()
        .zip(&exact)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let peak = exact.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(
        worst <= 1e-6 * peak.max(1.0),
        "mixed-band replay deviates by {worst:e} (peak {peak:e})"
    );

    // The cache-aware certificate must charge only the f32 band, so it is
    // strictly below the cache-agnostic all-f32 one, and it vanishes for a
    // fully promoted store.
    let mixed_bound = builder
        .coulomb_s8_cached_energy_error_bound(&cache, &packed_density, &bounds)
        .unwrap();
    let all_f32_bound = builder
        .coulomb_s8_all_f32_storage_energy_bound(&packed_density, &bounds)
        .unwrap();
    assert!(mixed_bound > 0.0 && mixed_bound < all_f32_bound);
    assert_eq!(
        builder
            .coulomb_s8_cached_energy_error_bound(&exact_cache, &packed_density, &bounds)
            .unwrap(),
        0.0,
        "an all-f64 store must report exactly zero storage error"
    );

    // The row bound is the operator-action certificate; it must be
    // non-negative everywhere and zero for an exact store.
    let rows = builder
        .coulomb_s8_cached_packed_j_error_bound(&cache, &packed_density, &bounds)
        .unwrap();
    assert_eq!(rows.len(), cache.pair_count());
    assert!(rows.iter().all(|&value| value >= 0.0));
    assert!(rows.iter().any(|&value| value > 0.0));
    assert!(builder
        .coulomb_s8_cached_packed_j_error_bound(&exact_cache, &packed_density, &bounds)
        .unwrap()
        .iter()
        .all(|&value| value == 0.0));
}

#[test]
fn s8_promotion_ranks_off_diagonal_blocks_at_double_weight() {
    // An off-diagonal canonical block carries twice the coarse energy
    // sensitivity of a diagonal block at equal Q·d, because the symmetric
    // partner cancels the outer 1/2. The plan must be able to express that:
    // promoting under an energy target has to remove at least as much of
    // the bound as it claims.
    let basis = split_test_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let density = test_density(builder.nao);
    let packed_density = builder.pack_coulomb_density_s8(&density).unwrap();
    let all_f32 = builder
        .coulomb_s8_all_f32_storage_energy_bound(&packed_density, &bounds)
        .unwrap();

    let mut previous = f64::INFINITY;
    for divisor in [1.0_f64, 4.0, 64.0, 1024.0] {
        let target = all_f32 / divisor;
        let plan = builder
            .coulomb_s8_cache_plan(
                &bounds,
                0.0,
                usize::MAX,
                CoulombS8ExceptionPolicy::until_energy_bound(target, usize::MAX),
                Some(&packed_density),
            )
            .unwrap();
        let residual = plan.residual_f32_energy_bound();
        assert!(
            residual <= previous,
            "a tighter target must not promote less: {previous:e} then {residual:e}"
        );
        previous = residual;
        // With an unbounded byte cap the target is always reachable.
        assert!(
            residual <= target || plan.promoted_entries() == plan.hot_entries(),
            "residual {residual:e} missed target {target:e} with headroom left"
        );
    }

    // A byte cap of zero disables the band entirely.
    let none = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            Some(&packed_density),
        )
        .unwrap();
    assert_eq!(none.promoted_entries(), 0);
}

#[test]
fn s8_plans_and_caches_from_another_basis_are_rejected() {
    // Two bases with the *same* shell-pair topology and packed length but
    // different geometry: pair count and packed length alone accept both.
    let displaced = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![3.1, 0.7], vec![0.4, 0.6]).unwrap(),
        Shell::new(1, [0.9, 0.1, -0.2], vec![1.3], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [-0.4, 0.8, 0.9], vec![0.85], vec![1.0]).unwrap(),
        Shell::new(0, [0.2, -1.1, 0.5], vec![0.55], vec![1.0]).unwrap(),
    ]);
    let basis = mixed_basis();
    let builder = EriBuilder::new(&basis);
    let other = EriBuilder::new(&displaced);
    let bounds = basis.schwarz_bounds();
    let other_bounds = displaced.schwarz_bounds();
    let tasks = builder.bra_pairs().len();
    assert_eq!(tasks, other.bra_pairs().len());

    // The layout key is the same shape, so only the Schwarz half differs.
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    assert!(matches!(
        other.build_coulomb_s8_cache(&other_bounds, plan.clone(), &[0, tasks]),
        Err(IntegralError::CoulombS8IdentityMismatch { .. })
    ));
    // Same builder, but a stale Schwarz generation.
    assert!(matches!(
        builder.build_coulomb_s8_cache(&other_bounds, plan.clone(), &[0, tasks]),
        Err(IntegralError::CoulombS8IdentityMismatch { .. })
    ));

    let cache = builder
        .build_coulomb_s8_cache(&bounds, plan, &[0, tasks])
        .unwrap();
    let packed = vec![0.0; EriBuilder::coulomb_s8_packed_len(&cache.pair_desc)];

    // A genuinely different shape is rejected too.
    let bigger = split_test_basis();
    let bigger_builder = EriBuilder::new(&bigger);
    assert!(matches!(
        bigger_builder.contract_coulomb_s8_cached_rows(&cache, &packed, 0..0),
        Err(IntegralError::CoulombS8IdentityMismatch { .. })
    ));
    // ...and so is the cold-complement sweep against a stale threshold or
    // stale bounds.
    assert!(matches!(
        builder.coulomb_screened_excluding_s8_cache_task_bins(&bounds, 1.0e-9, &cache, 2),
        Err(IntegralError::CoulombS8IdentityMismatch { .. })
    ));
    assert!(matches!(
        builder.coulomb_screened_excluding_s8_cache_task_bins(&other_bounds, 0.0, &cache, 2),
        Err(IntegralError::CoulombS8IdentityMismatch { .. })
    ));
    // The matching builder still works.
    builder
        .coulomb_screened_excluding_s8_cache_task_bins(&bounds, 0.0, &cache, 2)
        .unwrap();

    // A kernel change is an identity change even at identical geometry.
    let erf = EriBuilder::new(&basis).kernel(EriKernel::Erf { omega: 0.3 });
    assert_ne!(
        erf.coulomb_s8_layout_key().unwrap(),
        builder.coulomb_s8_layout_key().unwrap()
    );
    assert!(matches!(
        erf.contract_coulomb_s8_cached_rows(&cache, &packed, 0..0),
        Err(IntegralError::CoulombS8IdentityMismatch { .. })
    ));
}
