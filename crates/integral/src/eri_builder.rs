//! Parallel-ready dense ERI assembly: [`EriBuilder`].
//!
//! [`Basis::eri`](crate::Basis::eri) is the single-threaded dense build — it walks
//! the *fully* canonical 8-fold quartets (`i ≥ j`, `k ≥ l`, `ij ≥ kl`) and
//! scatters each block to all eight permutation-equivalent slots. That last
//! constraint (`ij ≥ kl`, the bra↔ket exchange) is what makes it inherently
//! serial: a single computed block writes into *both* the bra rows and the ket
//! rows, so two quartets that share a shell pair race on the shared output.
//!
//! [`EriBuilder`] trades that exchange away to make the build embarrassingly
//! parallel with caller-owned scheduling. The grain is the canonical
//! **bra shell-pair** `(i, j)`, `i ≥ j` ([`EriBuilder::bra_pairs`]). For one such
//! bra-pair the fill sweeps *all* canonical ket-pairs `(k, l)`, `k ≥ l` (the full
//! set — there is no `ij ≥ kl` pruning here), evaluates `(ij|kl)` once, and
//! scatters it into the **four** bra/ket-internal symmetry slots only:
//!
//! ```text
//!   (μν|λσ)  (μν|σλ)  (νμ|λσ)  (νμ|σλ)
//! ```
//!
//! i.e. the swaps `μ↔ν` (within the bra) and `λ↔σ` (within the ket), but **never**
//! the bra↔ket exchange `(μν|λσ) → (λσ|μν)`. Every slot a bra-pair `(i, j)` writes
//! therefore lands in a row `(μ, ν)` whose shell pair is `{i, j}` (ordered either
//! way). Two *distinct* canonical bra-pairs own *disjoint* unordered shell pairs,
//! hence disjoint output rows — so distinct bra-pairs can be filled concurrently
//! into one shared buffer with no synchronisation.
//!
//! ## Disjointness contract (how the public surface stays safe)
//!
//! integral owns the partitioning. [`EriBuilder::partition`] slices the caller's
//! `nao⁴` buffer into one `nao²` "row slab" per `(μ, ν)` AO pair (via
//! [`slice::chunks_exact_mut`], so the slabs are provably non-overlapping `&mut`
//! views), then hands each canonical bra-pair exactly the slabs for the rows it
//! owns. Because a bra-pair `(i, j)` with `i ≠ j` writes the `(i, j)` band **and**
//! the `(j, i)` band, its rows are *not* one contiguous slab — the partition
//! routes both bands. The result is a `Vec<`[`BraPairFill`]`>`, one per bra-pair,
//! each holding only its own disjoint `&mut` slabs. An external driver then runs
//! them concurrently (e.g. `rayon::par_iter_mut` at the call site) and calls
//! [`EriBuilder::fill`] on each.
//!
//! No `unsafe` is needed: the disjointness that would normally require raw-pointer
//! partitioning is expressed entirely through `chunks_exact_mut`, so integral keeps
//! its crate-wide `#![forbid(unsafe_code)]`. The split-band index math lives here,
//! inside integral; the public surface (`partition`, `fill`) is fully safe.
//!
//! ## Relationship to [`Basis::eri`](crate::Basis::eri)
//!
//! The assembled tensor equals the serial `eri()` tensor. It is **not** bitwise
//! identical everywhere, by design — see [`EriBuilder::build`] for the exact
//! tolerance contract and why.

mod admission;
#[cfg(test)]
mod cache;
mod direct;
mod exchange;
mod exchange_plan;
#[path = "eri_direct/fock.rs"]
mod fock;
pub use exchange::ExchangeScreeningStats;
pub use exchange_plan::{ExchangeIntegralPlan, ExchangeWork, PackedRshEri};
mod s8_build;
mod s8_replay;

use crate::integrals::{
    canonical_shell_pairs, check_erf_omega, effective_coeffs, quartet_into_scratch,
    quartet_into_scratch_erf, quartet_into_scratch_erfc, select_engine, shell_pair_bound,
    shell_pair_bounds_len_ok, Engine, EriKernel, QuartetScratch, PERMS8,
};
use crate::shell::{Basis, Shell};
use crate::spherical::shell_transform;
use crate::IntegralError;
use std::ops::Range;

/// A reusable plan for assembling the dense `(ij|kl)` ERI tensor over disjoint
/// canonical bra shell-pair rows.
///
/// Construct once per [`Basis`] ([`EriBuilder::new`] / [`EriBuilder::with_engine`]);
/// it caches the per-shell data the dense build needs (effective contraction
/// coefficients, `c2s` transforms, AO offsets, the canonical pair list). The build
/// is then either serial ([`EriBuilder::build`]) or driven concurrently by the
/// caller over [`EriBuilder::partition`] + [`EriBuilder::fill`].
///
/// # Example — serial
/// ```
/// use integral::{Basis, EriBuilder, Shell};
/// let basis = Basis::new(vec![
///     Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
///     Shell::new(1, [0.1, 0.0, 0.0], vec![0.6], vec![1.0]).unwrap(),
/// ]);
/// let tensor = EriBuilder::new(&basis).build();
/// assert_eq!(tensor.len(), basis.nao().pow(4));
/// ```
///
/// # Example — parallel grain (driver-supplied threads)
/// ```
/// use integral::{Basis, EriBuilder, Shell};
/// let basis = Basis::new(vec![
///     Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
///     Shell::new(1, [0.1, 0.0, 0.0], vec![0.6], vec![1.0]).unwrap(),
/// ]);
/// let builder = EriBuilder::new(&basis);
/// let mut out = vec![0.0; builder.output_len()];
/// let mut tasks = builder.partition(&mut out);
/// // A driver (e.g. rayon) would run these concurrently; each task writes a
/// // disjoint set of rows, so a shared `&mut out` is safe by construction.
/// for task in &mut tasks {
///     builder.fill(task);
/// }
/// ```
#[derive(Debug)]
pub struct EriBuilder<'b> {
    shells: &'b [Shell],
    engine: Engine,
    /// The two-electron operator the build evaluates ([`EriKernel::Coulomb`]
    /// by default — that path is untouched and bit-identical to before the
    /// kernel was selectable).
    kernel: EriKernel,
    /// Total output AOs (a scalar copy of [`IntegralPlan::nao`]).
    nao: usize,
    /// Per-shell tables shared with every other builder over the same
    /// [`Basis`] — see [`IntegralPlan`]. Borrowed, never rebuilt.
    plan: &'b IntegralPlan,
}

/// The per-shell tables every shell-quartet sweep needs, derived once per
/// [`Basis`] and shared immutably by every builder over it.
///
/// [`Basis::eri_builder`] used to rebuild all five vectors on every call, which
/// for an SCF driver means once per Coulomb build per cycle. The basis caches
/// one `Arc<IntegralPlan>` instead (see [`Basis::integral_plan`]); builders
/// borrow it, so construction is a pointer copy and the tables exist once no
/// matter how many builders are alive.
#[derive(Debug)]
pub(crate) struct IntegralPlan {
    /// Output-AO offset of each shell (function-space).
    offs: Vec<usize>,
    /// `n_func` of each shell.
    nfunc: Vec<usize>,
    /// Total output AOs.
    nao: usize,
    /// Effective contraction coefficients per shell (`d_i · N(α_i, l)`).
    eff: Vec<Vec<f64>>,
    /// Cached `c2s` transform per shell (`None` = Cartesian).
    c2s: Vec<Option<Vec<f64>>>,
    /// Canonical shell pairs `(i ≥ j)`, the parallel grain and the ket sweep.
    pairs: Vec<(usize, usize)>,
    /// The direct HF operator shares Gaussian products and Schwarz order across cycles.
    direct_hf: std::sync::OnceLock<fock::DirectGeometry>,
}

impl IntegralPlan {
    /// Derive the tables for `shells`. Called at most once per [`Basis`].
    pub(crate) fn new(shells: &[Shell]) -> Self {
        let mut offs = Vec::with_capacity(shells.len());
        let mut nao = 0;
        for shell in shells {
            offs.push(nao);
            nao += shell.n_func();
        }
        IntegralPlan {
            offs,
            nfunc: shells.iter().map(Shell::n_func).collect(),
            nao,
            eff: shells.iter().map(effective_coeffs).collect(),
            c2s: shells.iter().map(shell_transform).collect(),
            pairs: canonical_shell_pairs(shells.len()),
            direct_hf: Default::default(),
        }
    }
}

impl<'b> EriBuilder<'b> {
    /// Build a plan for `basis` with the default [`Engine::Auto`] dispatch.
    #[must_use]
    pub fn new(basis: &'b Basis) -> Self {
        Self::with_engine(basis, Engine::Auto)
    }

    /// Build a plan that forces a specific [`Engine`] (or [`Engine::Auto`]). Both
    /// engines produce the same tensor to tolerance; forcing exists so tests/CI
    /// exercise each path. See [`Basis::eri_with`](crate::Basis::eri_with).
    #[must_use]
    pub fn with_engine(basis: &'b Basis, engine: Engine) -> Self {
        let plan = basis.integral_plan();
        EriBuilder {
            shells: basis.shells(),
            engine,
            kernel: EriKernel::Coulomb,
            nao: plan.nao,
            plan,
        }
    }

    /// Select the two-electron operator ([`EriKernel`]) the build evaluates —
    /// builder-style, so `EriBuilder::new(&basis).kernel(EriKernel::Erf {
    /// omega }).partition(..)` / `.fill(..)` / `.build()` assemble the
    /// **attenuated** tensor through the identical parallel seam.
    ///
    /// - [`EriKernel::Coulomb`] (the default) leaves every code path exactly
    ///   as before this setter existed: the Coulomb build is **bit-identical**
    ///   to a builder that never called `kernel`.
    /// - [`EriKernel::Erf`]`{ omega }` evaluates `erf(ω·r₁₂)/r₁₂` per quartet
    ///   via the Rys attenuated-quadrature transform (the same kernel as
    ///   [`Basis::eri_kernel`](crate::Basis::eri_kernel); the `engine` choice
    ///   is ignored — attenuation is Rys-only). The assembled tensor equals
    ///   the serial `eri_kernel(Erf)` tensor under the same bra↔ket round-off
    ///   contract as [`EriBuilder::build`] documents for Coulomb.
    ///
    /// # Panics
    /// If `k` is `Erf { omega }` with `ω ≤ 0`, NaN, or infinite.
    #[must_use]
    pub fn kernel(mut self, k: EriKernel) -> Self {
        if let EriKernel::Erf { omega } = k {
            check_erf_omega(omega);
        }
        self.kernel = k;
        self
    }

    /// The canonical bra shell-pairs `(i, j)` with `i ≥ j`, in build order — the
    /// **external parallel grain**. Index `p` here corresponds to the `p`-th task
    /// returned by [`EriBuilder::partition`]. A driver fans these out across
    /// threads; each owns a disjoint set of output rows.
    #[must_use]
    pub fn bra_pairs(&self) -> &[(usize, usize)] {
        &self.plan.pairs
    }

    /// Length of the dense output buffer, `nao⁴`. Allocate `vec![0.0; output_len()]`
    /// before [`EriBuilder::partition`].
    #[must_use]
    pub fn output_len(&self) -> usize {
        let n = self.nao;
        n * n * n * n
    }

    /// Partition a freshly-zeroed `nao⁴` output buffer into one [`BraPairFill`] task
    /// per canonical bra-pair (aligned with [`EriBuilder::bra_pairs`]). Each task
    /// borrows **only** the row slabs it owns; the borrows are mutually disjoint, so
    /// the returned tasks may be filled concurrently into the same buffer.
    ///
    /// The caller must zero `out` first (the fill *assigns*, but only into the
    /// elements a bra-pair owns — collectively all `nao⁴`, so a correct full build
    /// overwrites everything; zeroing is the safe default and matters if a driver
    /// fills only a subset of tasks).
    ///
    /// # Panics
    /// If `out.len() != output_len()`.
    #[must_use]
    pub fn partition<'o>(&self, out: &'o mut [f64]) -> Vec<BraPairFill<'o>> {
        let nao = self.nao;
        let plane = nao * nao; // one (μ,ν) row spans the whole (λ,σ) plane
        assert_eq!(
            out.len(),
            plane * plane,
            "ERI output buffer must be nao⁴ = {} elements",
            plane * plane
        );

        // One mutable slab per (μ, ν) AO row, indexed by `row = μ·nao + ν`. These
        // are provably non-overlapping &mut views (chunks_exact_mut), the safe
        // substitute for raw-pointer partitioning.
        let mut slabs: Vec<Option<&'o mut [f64]>> = out.chunks_exact_mut(plane).map(Some).collect();
        debug_assert_eq!(slabs.len(), plane);

        let mut tasks = Vec::with_capacity(self.plan.pairs.len());
        for &(i, j) in &self.plan.pairs {
            let (ni, nj) = (self.plan.nfunc[i], self.plan.nfunc[j]);
            let (oi, oj) = (self.plan.offs[i], self.plan.offs[j]);

            // (i, j) band: rows (μ∈i, ν∈j), row-major (a, b).
            let mut ij_band = Vec::with_capacity(ni * nj);
            for a in 0..ni {
                for b in 0..nj {
                    let row = (oi + a) * nao + (oj + b);
                    ij_band.push(claim_row(&mut slabs, row));
                }
            }

            // (j, i) band: rows (μ∈j, ν∈i), row-major (b, a). Empty when i == j —
            // the bra-swap slot then coincides with the identity and the single
            // (i, i) band already covers both orderings (see `scatter_4fold`).
            let mut ji_band = Vec::new();
            if i != j {
                ji_band.reserve(nj * ni);
                for b in 0..nj {
                    for a in 0..ni {
                        let row = (oj + b) * nao + (oi + a);
                        ji_band.push(claim_row(&mut slabs, row));
                    }
                }
            }

            tasks.push(BraPairFill {
                bra: (i, j),
                ij_band,
                ji_band,
            });
        }

        // Every row must have been claimed exactly once: the take() in `claim_row`
        // already rejects a double-claim (overlap), and a leftover `Some` here would
        // mean an uncovered row (under-write). This turns the row-level disjointness
        // + coverage contract into a runtime-checked invariant.
        debug_assert!(
            slabs.iter().all(Option::is_none),
            "partition left {} output rows unclaimed",
            slabs.iter().filter(|s| s.is_some()).count()
        );

        tasks
    }

    /// Fill one bra-pair's owned rows: sweep all canonical ket-pairs `(k, l)`,
    /// evaluate `(ij|kl)` once each, and scatter into the four bra/ket-internal
    /// slots within this task's slabs. Writes touch only `task`'s rows, so this may
    /// run concurrently with [`EriBuilder::fill`] on every *other* task.
    pub fn fill(&self, task: &mut BraPairFill<'_>) {
        let (i, j) = task.bra;
        let mut sink = BandSink {
            nao: self.nao,
            off_i: self.plan.offs[i],
            off_j: self.plan.offs[j],
            n_i: self.plan.nfunc[i],
            n_j: self.plan.nfunc[j],
            ij: &mut task.ij_band,
            ji: &mut task.ji_band,
        };
        self.run_bra_pair(i, j, &mut sink);
    }

    /// Assemble the whole dense `(ij|kl)` tensor on the current thread by filling
    /// every bra-pair in sequence. Convenience over [`EriBuilder::partition`] +
    /// [`EriBuilder::fill`]; it drives the *identical* code path a parallel driver
    /// would, just serially.
    ///
    /// # Equality to [`Basis::eri`](crate::Basis::eri) and the tolerance contract
    ///
    /// The result equals `Basis::eri()` (same [`Engine`]) but is **not** bitwise
    /// identical everywhere. The OS/HGP and Rys kernels are *not* bit-symmetric
    /// under bra↔ket exchange — `(ij|kl)` and `(kl|ij)` agree only to ~1 ULP (a
    /// direct probe over a mixed s/p/d/f basis: ~69% of elements differ at the bit
    /// level, worst absolute diff ≈ 5.6e-16, worst significant-element relative diff
    /// far below 1e-11). The serial 8-fold `eri()` fills an element `(μν|λσ)` from
    /// whichever of `(ij|kl)` / `(kl|ij)` is the *lexicographically larger* shell
    /// pair (its canonical bra), whereas this 4-fold path always fills it from the
    /// element's own bra-pair `(ij|kl)`. So:
    ///
    /// - Elements whose bra-pair is `≥` (lexicographically) their ket-pair are
    ///   filled by the *same* kernel call in both paths ⇒ **bitwise identical**.
    /// - The rest differ only by the bra↔ket round-off above.
    ///
    /// **Tolerance standard (shared with the chemx driver):** compare with the
    /// repo's significant-element convention — relative residual `< 1e-11` on
    /// elements with `|ref| ≥ 1e-3 · peak`, plus an absolute floor
    /// `< 1e-11 · max(peak, 1) + 1e-12` for the rest — *not* a bit-identical
    /// assertion over the whole tensor. (The bra-pair `≥` ket-pair subset may still
    /// be asserted bit-identical, and is, in `tests/eri_builder.rs`.)
    #[must_use]
    pub fn build(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.output_len()];
        let mut tasks = self.partition(&mut out);
        for task in &mut tasks {
            self.fill(task);
        }
        out
    }
}

/// Crate-internal view of the plan's per-shell tables, used by the pivoted
/// Cholesky driver ([`crate::cd`]) so it can evaluate individual shell quartets
/// through *exactly* the same kernel dispatch as the dense/contracted sweeps
/// without duplicating the effective-coefficient and `c2s` bookkeeping.
impl EriBuilder<'_> {
    /// Number of shells in the plan's basis.
    pub(crate) fn shell_count(&self) -> usize {
        self.shells.len()
    }

    /// Output-AO offset of each shell.
    pub(crate) fn shell_offsets(&self) -> &[usize] {
        &self.plan.offs
    }

    /// `n_func` of each shell.
    pub(crate) fn shell_nfunc(&self) -> &[usize] {
        &self.plan.nfunc
    }

    /// Total output AOs.
    pub(crate) fn nao(&self) -> usize {
        self.nao
    }

    /// Evaluate one shell quartet `(ij|kl)` into `scratch` with the plan's
    /// engine and kernel. Returns the function-space block length, so the block
    /// is `scratch.block[..len]` in row-major `(a, b, c, d)` order.
    pub(crate) fn quartet_block(
        &self,
        scratch: &mut QuartetScratch,
        i: usize,
        j: usize,
        k: usize,
        l: usize,
    ) -> usize {
        let s = self.shells;
        let quartet = [&s[i], &s[j], &s[k], &s[l]];
        let eff = [
            &self.plan.eff[i][..],
            &self.plan.eff[j],
            &self.plan.eff[k],
            &self.plan.eff[l],
        ];
        let mats = [
            self.plan.c2s[i].as_deref(),
            self.plan.c2s[j].as_deref(),
            self.plan.c2s[k].as_deref(),
            self.plan.c2s[l].as_deref(),
        ];
        match self.kernel {
            EriKernel::Coulomb => quartet_into_scratch(scratch, self.engine, quartet, eff, mats),
            EriKernel::Erf { omega } => {
                quartet_into_scratch_erf(scratch, quartet, eff, mats, omega)
            }
            EriKernel::Erfc { omega } => {
                quartet_into_scratch_erfc(scratch, quartet, eff, mats, omega)
            }
        }
    }
}

/// One unit of parallel work: the output rows owned by a single canonical bra-pair
/// `(i, j)`, handed out by [`EriBuilder::partition`].
///
/// Holds only this bra-pair's disjoint `&mut` row slabs (the `(i, j)` band and, when
/// `i ≠ j`, the `(j, i)` band). Distinct `BraPairFill`s borrow disjoint regions of
/// the same output buffer, so a driver may hold a `Vec<BraPairFill>` and fill them
/// across threads with no synchronisation. Fill it with [`EriBuilder::fill`].
#[derive(Debug)]
pub struct BraPairFill<'o> {
    bra: (usize, usize),
    /// Slabs for rows `(μ∈i, ν∈j)`, row-major `(a, b)` → index `a·n_j + b`.
    ij_band: Vec<&'o mut [f64]>,
    /// Slabs for rows `(μ∈j, ν∈i)`, row-major `(b, a)` → index `b·n_i + a`.
    /// Empty when `i == j`.
    ji_band: Vec<&'o mut [f64]>,
}

/// Outcome of a screened direct Coulomb contraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoulombScreeningStats {
    /// Total canonical bra shell-pair by canonical ket shell-pair products
    /// considered by the direct Coulomb sweep.
    pub shell_pair_products_total: usize,
    /// Shell-pair products skipped by the Schwarz bound.
    pub shell_pair_products_skipped: usize,
    /// The screening threshold `tau` used.
    pub tau: f64,
}

impl CoulombScreeningStats {
    /// Fraction of shell-pair products skipped, in `[0, 1]`.
    #[must_use]
    pub fn skipped_fraction(&self) -> f64 {
        if self.shell_pair_products_total == 0 {
            0.0
        } else {
            self.shell_pair_products_skipped as f64 / self.shell_pair_products_total as f64
        }
    }
}

/// Density-dependent work counters for a direct-SCF Coulomb contraction.
///
/// These counters are deliberately separate from [`CoulombScreeningStats`]:
/// the latter describes the fixed Schwarz partition of the integral operator,
/// while this describes per-density skips inside that fixed operator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoulombDirectScfStats {
    /// Fixed-operator shell-pair products eligible for density screening.
    pub shell_pair_products_total: usize,
    /// Eligible products skipped by the density-weighted bound.
    pub shell_pair_products_skipped: usize,
    /// Absolute direct-SCF cutoff used for the density-weighted bound.
    pub direct_scf_tol: f64,
}

impl CoulombDirectScfStats {
    /// Fraction of eligible shell-pair products skipped, in `[0, 1]`.
    #[must_use]
    pub fn skipped_fraction(&self) -> f64 {
        if self.shell_pair_products_total == 0 {
            0.0
        } else {
            self.shell_pair_products_skipped as f64 / self.shell_pair_products_total as f64
        }
    }
}

impl BraPairFill<'_> {
    /// The canonical bra shell-pair `(i, j)` (`i ≥ j`) this task fills.
    #[must_use]
    pub fn bra(&self) -> (usize, usize) {
        self.bra
    }
}

impl Basis {
    /// Create a parallel-ready [`EriBuilder`] for this basis (default
    /// [`Engine::Auto`] dispatch). Equivalent to [`EriBuilder::new`].
    #[must_use]
    pub fn eri_builder(&self) -> EriBuilder<'_> {
        EriBuilder::new(self)
    }

    /// Build the row-major Coulomb matrix `J(μν) = Σ_λσ P(λσ) (μν|λσ)` from a
    /// row-major AO density matrix without materializing the dense `nao⁴` ERI
    /// tensor.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`.
    pub fn coulomb_matrix(&self, density: &[f64]) -> Result<Vec<f64>, IntegralError> {
        EriBuilder::new(self).contract_coulomb(density)
    }

    /// Build a row-major Coulomb matrix from a row-major AO density matrix with
    /// Schwarz shell-pair screening.
    ///
    /// Returns the Coulomb matrix and screening statistics. This convenience method
    /// computes Schwarz bounds internally; SCF drivers that rebuild Coulomb many
    /// times should cache [`Basis::schwarz_bounds`] and call
    /// [`EriBuilder::contract_coulomb_screened`] directly.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`.
    pub fn coulomb_matrix_screened(
        &self,
        density: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, CoulombScreeningStats), IntegralError> {
        let bounds = self.schwarz_bounds();
        EriBuilder::new(self).contract_coulomb_screened(density, &bounds, tau)
    }
}

/// Take the slab for output `row`, asserting it has not already been claimed.
///
/// A second claim of the same row returns `None` → panic: that can only happen if
/// the bra-pair → row mapping overlaps, which would violate the disjointness
/// contract. The check is always on (cheap, `O(nao²)` total across a build).
fn claim_row<'o>(slabs: &mut [Option<&'o mut [f64]>], row: usize) -> &'o mut [f64] {
    slabs[row]
        .take()
        .expect("output row claimed by two bra-pairs (disjointness violated)")
}

/// Destination of a scattered ERI value. Abstracts *where* `(μν|λσ) = v` lands so
/// the one scatter routine ([`scatter_4fold`]) serves both the real disjoint-slab
/// write ([`BandSink`]) and the numerics-independent coverage/disjointness check
/// ([`CountSink`], in tests).
trait EriSink {
    /// Record output element `(μ, ν | λ, σ)` (global AO indices) = `v`.
    fn put(&mut self, mu: usize, nu: usize, la: usize, sg: usize, v: f64);
}

/// Writes into a bra-pair's disjoint row slabs. A `(μ, ν)` row maps to its slab by
/// band membership; within the slab the `(λ, σ)` plane is row-major (`λ·nao + σ`).
struct BandSink<'a, 'o> {
    nao: usize,
    off_i: usize,
    off_j: usize,
    n_i: usize,
    n_j: usize,
    ij: &'a mut [&'o mut [f64]],
    ji: &'a mut [&'o mut [f64]],
}

impl EriSink for BandSink<'_, '_> {
    #[inline]
    fn put(&mut self, mu: usize, nu: usize, la: usize, sg: usize, v: f64) {
        let col = la * self.nao + sg;
        // Classify the row into the (i, j) band or the (j, i) band. When i == j the
        // two shell ranges coincide, the first test always succeeds, and `ji` is
        // empty — every write lands in the single band, as `scatter_4fold` intends.
        if mu >= self.off_i
            && mu - self.off_i < self.n_i
            && nu >= self.off_j
            && nu - self.off_j < self.n_j
        {
            let a = mu - self.off_i;
            let b = nu - self.off_j;
            self.ij[a * self.n_j + b][col] = v;
        } else {
            // The only other band a scattered write can target.
            let b = mu - self.off_j;
            let a = nu - self.off_i;
            self.ji[b * self.n_i + a][col] = v;
        }
    }
}

/// Accumulates a density-contracted Coulomb-like matrix without storing the ERI
/// tensor. The scatter path still emits every `(μν|λσ)` element exactly once; this
/// sink immediately multiplies by `P(λσ)` and adds into the owned `J(μν)` row.
struct CoulombContractSink<'a> {
    nao: usize,
    density: &'a [f64],
    out: &'a mut [f64],
}

impl EriSink for CoulombContractSink<'_> {
    #[inline]
    fn put(&mut self, mu: usize, nu: usize, la: usize, sg: usize, v: f64) {
        self.out[mu * self.nao + nu] += self.density[la * self.nao + sg] * v;
    }
}

/// Pair-major batched Coulomb contraction. The set axis is contiguous so the
/// single multiply-add loop below can be auto-vectorized without gathering
/// values from separate matrices.
struct CoulombBatchSink<'a> {
    nao: usize,
    nset: usize,
    densities: &'a [f64],
    out: &'a mut [f64],
}

impl EriSink for CoulombBatchSink<'_> {
    #[inline]
    fn put(&mut self, mu: usize, nu: usize, la: usize, sg: usize, value: f64) {
        let density_start = (la * self.nao + sg) * self.nset;
        let output_start = (mu * self.nao + nu) * self.nset;
        let density = &self.densities[density_start..density_start + self.nset];
        let output = &mut self.out[output_start..output_start + self.nset];
        for (target, &weight) in output.iter_mut().zip(density) {
            *target += weight * value;
        }
    }
}

/// Scatter a contracted `(ij|kl)` block into the **four bra/ket-internal** symmetry
/// slots — the `μ↔ν` and `λ↔σ` swaps, *not* the bra↔ket exchange.
///
/// This is the `PERMS8[..4]` half of [`crate::integrals`]'s 8-fold scatter, reusing
/// the same permutation table and the same dedup-by-permuted-shell-tuple rule, so
/// the symmetry definition is not duplicated. It differs only in the *target*: each
/// surviving permutation's destination is split into a row coordinate `(μ, ν)` and a
/// column coordinate `(λ, σ)` and handed to the [`EriSink`], rather than written at
/// one flat `nao⁴` offset — because the parallel build's output is partitioned by
/// row.
///
/// Degenerate collapses are handled by the dedup exactly as in the 8-fold scatter:
/// the ket-swap slot is dropped when `k == l`, the bra-swap when `i == j`, and the
/// double-swap when either holds — so no element is written twice.
fn scatter_4fold<S: EriSink>(
    sink: &mut S,
    sidx: [usize; 4],
    offs: &[usize],
    n: [usize; 4],
    block: &[f64],
) {
    // Dedup distinct permutations by the shell-index tuple they produce, identical
    // to `scatter_eri_block_s8`. At most four survive.
    let mut seen: [[usize; 4]; 4] = [[usize::MAX; 4]; 4];
    let mut n_seen = 0;
    for perm in &PERMS8[..4] {
        let tup = [sidx[perm[0]], sidx[perm[1]], sidx[perm[2]], sidx[perm[3]]];
        if seen[..n_seen].contains(&tup) {
            continue;
        }
        seen[n_seen] = tup;
        n_seen += 1;

        // Output-position offsets: position q is shell `sidx[perm[q]]`. Positions
        // 0,1 form the bra row (μ, ν); positions 2,3 the ket column (λ, σ).
        let o = [offs[tup[0]], offs[tup[1]], offs[tup[2]], offs[tup[3]]];
        // perm[0], perm[1] ∈ {0,1} (bra source axes a,b); perm[2], perm[3] ∈ {2,3}
        // (ket source axes c,d). Map each output coord back to its source component.
        let (m_ax, n_ax) = (perm[0], perm[1]); // ∈ {0,1}
        let (l_ax, s_ax) = (perm[2] - 2, perm[3] - 2); // ∈ {0,1}

        let mut src = 0usize;
        for a in 0..n[0] {
            for b in 0..n[1] {
                let ab = [a, b];
                let mu = o[0] + ab[m_ax];
                let nu = o[1] + ab[n_ax];
                for c in 0..n[2] {
                    for d in 0..n[3] {
                        let cd = [c, d];
                        let la = o[2] + cd[l_ax];
                        let sg = o[3] + cd[s_ax];
                        sink.put(mu, nu, la, sg, block[src]);
                        src += 1;
                    }
                }
            }
        }
    }
}

/// Screened, canonically deduplicated incore Coulomb ERI store.
///
/// This is the native-kernel shape of PySCF's incore `_eri` path: when the
/// screened integral list fits the memory budget, `scf.hf` stores the ERIs
/// once per geometry and every SCF cycle contracts the stored values
/// (`dot_eri_dm`) instead of re-evaluating integrals. Here the store keeps one
/// contracted block per surviving *canonical* quartet — bra pair `p`, ket pair
/// `q ≤ p` under the Schwarz bound — which is half the integral work of the
/// direct sweep (that sweep visits every ordered bra×ket product). Replay
/// scatters each stored block through the full 8-fold permutation set, so the
/// contracted Coulomb matrix carries exactly the same contributions as the
/// direct path within its documented tolerance contract.
#[cfg(test)]
#[derive(Debug, Clone)]
pub struct CoulombEriCache {
    /// `(bra pair index, ket pair index, offset into values)` per stored block.
    entries: Vec<(u32, u32, usize)>,
    values: Vec<f64>,
    stats: CoulombScreeningStats,
}

#[cfg(test)]
impl CoulombEriCache {
    /// Number of stored canonical quartet blocks.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Heap bytes held by the stored integral values and entry index.
    #[must_use]
    pub fn len_bytes(&self) -> usize {
        self.values_bytes() + self.metadata_bytes()
    }

    /// Heap bytes held by the rectangular `f64` block payload.
    #[must_use]
    pub fn values_bytes(&self) -> usize {
        self.values.capacity() * std::mem::size_of::<f64>()
    }

    /// Heap bytes held by the legacy per-entry offsets.
    #[must_use]
    pub fn metadata_bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<(u32, u32, usize)>()
    }

    /// Screening statistics of the canonical build sweep.
    #[must_use]
    pub fn stats(&self) -> CoulombScreeningStats {
        self.stats
    }

    /// Merge chunks built over disjoint, ascending task ranges into one cache.
    ///
    /// This compatibility path copies the chunks into separately allocated
    /// final vectors. Use [`EriBuilder::build_coulomb_cache_parallel`] when the
    /// final cache must be built without retaining chunk stores during the copy.
    #[must_use]
    pub fn merge(mut chunks: Vec<CoulombEriCache>) -> CoulombEriCache {
        if chunks.len() == 1 {
            return chunks.pop().expect("single-chunk merge");
        }
        let mut entries = Vec::with_capacity(chunks.iter().map(|c| c.entries.len()).sum());
        let mut values = Vec::with_capacity(chunks.iter().map(|c| c.values.len()).sum());
        let mut stats = CoulombScreeningStats {
            shell_pair_products_total: 0,
            shell_pair_products_skipped: 0,
            tau: chunks.first().map_or(0.0, |c| c.stats.tau),
        };
        for chunk in chunks {
            let base = values.len();
            entries.extend(
                chunk
                    .entries
                    .iter()
                    .map(|&(p, q, offset)| (p, q, base + offset)),
            );
            values.extend_from_slice(&chunk.values);
            stats.shell_pair_products_total += chunk.stats.shell_pair_products_total;
            stats.shell_pair_products_skipped += chunk.stats.shell_pair_products_skipped;
        }
        CoulombEriCache {
            entries,
            values,
            stats,
        }
    }
}

/// One canonical shell-pair row in the sparse AO-pair `s8` Coulomb store.
///
/// AO pairs are concatenated in canonical shell-pair order. `ao_pair_offset`
/// points into the packed density/Coulomb vector, and `pair_len` is
/// `n_i*n_j` for `i>j` or `n_i*(n_i+1)/2` for `i==j`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoulombS8PairDesc {
    ao_pair_offset: usize,
    shell_i: u32,
    shell_j: u32,
    pair_len: u32,
}

/// Structural identity of the builder an `s8` plan or store was derived from.
///
/// Pair count and packed length are *shape*, not identity: another geometry,
/// another basis, another ERI kernel, or another engine with the same shell-pair
/// topology produces exactly the same shape and would otherwise be accepted
/// silently. This key adds the per-descriptor layout (including the shell
/// indices, which were previously written and never read) and the kernel/engine
/// discriminants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoulombS8LayoutKey {
    pair_count: usize,
    packed_len: usize,
    kernel: (u8, u64),
    engine: u64,
    pair_desc: std::sync::Arc<[CoulombS8PairDesc]>,
}

impl CoulombS8LayoutKey {
    /// Canonical shell-pair rows.
    #[must_use]
    pub fn pair_count(&self) -> usize {
        self.pair_count
    }

    /// Length of the packed AO-pair density this layout contracts with.
    #[must_use]
    pub fn packed_len(&self) -> usize {
        self.packed_len
    }
}

/// [`CoulombS8LayoutKey`] plus the screening threshold and the Schwarz data the
/// membership decision was actually taken from.
///
/// Membership is a function of the bounds, so a plan built against a stale
/// Schwarz generation is as wrong as one built against another basis even when
/// the layout matches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoulombS8Fingerprint {
    layout: CoulombS8LayoutKey,
    tau_bits: u64,
    schwarz_bits: Box<[u64]>,
}

impl CoulombS8Fingerprint {
    /// The structural half of the key, which replay can check without the
    /// Schwarz array.
    #[must_use]
    pub fn layout(&self) -> CoulombS8LayoutKey {
        self.layout.clone()
    }

    fn check_layout(&self, other: &CoulombS8LayoutKey) -> Result<(), IntegralError> {
        self.layout.check_against(other)
    }

    fn check(&self, other: &CoulombS8Fingerprint) -> Result<(), IntegralError> {
        self.layout.check_against(&other.layout)?;
        if self.tau_bits != other.tau_bits {
            return Err(IntegralError::CoulombS8IdentityMismatch {
                what: "screening threshold",
            });
        }
        if self.schwarz_bits != other.schwarz_bits {
            return Err(IntegralError::CoulombS8IdentityMismatch {
                what: "Schwarz bounds",
            });
        }
        Ok(())
    }

    fn bounds_bytes(&self) -> usize {
        self.schwarz_bits.len() * std::mem::size_of::<u64>()
    }
}

impl CoulombS8LayoutKey {
    fn check_against(&self, other: &CoulombS8LayoutKey) -> Result<(), IntegralError> {
        if self.pair_count != other.pair_count {
            return Err(IntegralError::CoulombS8IdentityMismatch {
                what: "shell-pair count",
            });
        }
        if self.packed_len != other.packed_len {
            return Err(IntegralError::CoulombS8IdentityMismatch {
                what: "packed AO-pair length",
            });
        }
        if self.kernel != other.kernel {
            return Err(IntegralError::CoulombS8IdentityMismatch { what: "ERI kernel" });
        }
        if self.engine != other.engine {
            return Err(IntegralError::CoulombS8IdentityMismatch { what: "ERI engine" });
        }
        if self.pair_desc != other.pair_desc {
            return Err(IntegralError::CoulombS8IdentityMismatch {
                what: "shell-pair layout",
            });
        }
        Ok(())
    }
}

/// Resident q-coordinate representation selected from the measured retained
/// canonical-block density.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoulombS8QIndexKind {
    /// One q coordinate per entry when the shell-pair count fits in `u16`.
    U16,
    /// One q coordinate per entry for larger shell-pair spaces.
    U32,
    /// One bit per position in the canonical `(p,q<=p)` triangle.
    TriangularBitset,
}

#[derive(Debug, Clone)]
enum CoulombS8QIndex {
    U16(Box<[u16]>),
    U32(Box<[u32]>),
    TriangularBitset(Box<[u64]>),
}

impl CoulombS8QIndex {
    fn kind(&self) -> CoulombS8QIndexKind {
        match self {
            Self::U16(_) => CoulombS8QIndexKind::U16,
            Self::U32(_) => CoulombS8QIndexKind::U32,
            Self::TriangularBitset(_) => CoulombS8QIndexKind::TriangularBitset,
        }
    }

    /// Container payload capacity bytes. These are boxed slices, so capacity and
    /// logical length coincide exactly.
    fn capacity_payload_bytes(&self) -> usize {
        self.logical_bytes()
    }

    fn logical_bytes(&self) -> usize {
        match self {
            Self::U16(values) => values.len() * std::mem::size_of::<u16>(),
            Self::U32(values) => values.len() * std::mem::size_of::<u32>(),
            Self::TriangularBitset(words) => words.len() * std::mem::size_of::<u64>(),
        }
    }

    fn from_membership(kind: CoulombS8QIndexKind, membership: &[u64], pair_count: usize) -> Self {
        let entry_count = membership
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum();
        match kind {
            CoulombS8QIndexKind::U16 => {
                debug_assert!(pair_count <= S8_U16_MAX_PAIR_COUNT);
                let mut q_index = Vec::with_capacity(entry_count);
                for p in 0..pair_count {
                    for q in 0..=p {
                        if triangular_word_contains(membership, p, q) {
                            debug_assert!(q <= u16::MAX as usize);
                            q_index.push(q as u16);
                        }
                    }
                }
                Self::U16(q_index.into_boxed_slice())
            }
            CoulombS8QIndexKind::U32 => {
                let mut q_index = Vec::with_capacity(entry_count);
                for p in 0..pair_count {
                    for q in 0..=p {
                        if triangular_word_contains(membership, p, q) {
                            debug_assert!(q <= u32::MAX as usize);
                            q_index.push(q as u32);
                        }
                    }
                }
                Self::U32(q_index.into_boxed_slice())
            }
            CoulombS8QIndexKind::TriangularBitset => {
                Self::TriangularBitset(membership.to_vec().into_boxed_slice())
            }
        }
    }

    /// Visit every `(p, q ≤ p)` block this index holds, in row-major canonical
    /// order.
    fn for_each_block(&self, row_entry_ptr: &[usize], mut visit: impl FnMut(usize, usize)) {
        let rows = row_entry_ptr.len().saturating_sub(1);
        match self {
            Self::U16(values) => {
                for p in 0..rows {
                    for &q in &values[row_entry_ptr[p]..row_entry_ptr[p + 1]] {
                        visit(p, q as usize);
                    }
                }
            }
            Self::U32(values) => {
                for p in 0..rows {
                    for &q in &values[row_entry_ptr[p]..row_entry_ptr[p + 1]] {
                        visit(p, q as usize);
                    }
                }
            }
            Self::TriangularBitset(words) => {
                for p in 0..rows {
                    for q in 0..=p {
                        if triangular_word_contains(words, p, q) {
                            visit(p, q);
                        }
                    }
                }
            }
        }
    }

    fn contains(&self, row_entry_ptr: &[usize], p: usize, q: usize) -> bool {
        debug_assert!(q <= p);
        match self {
            Self::U16(values) => values[row_entry_ptr[p]..row_entry_ptr[p + 1]]
                .binary_search(&(q as u16))
                .is_ok(),
            Self::U32(values) => values[row_entry_ptr[p]..row_entry_ptr[p + 1]]
                .binary_search(&(q as u32))
                .is_ok(),
            Self::TriangularBitset(words) => triangular_word_contains(words, p, q),
        }
    }
}

/// How much of the hot band may be promoted from `f32` to `f64`, and why.
///
/// The former interface was a single byte allowance whose default (64 MB) was an
/// accuracy-free tuned constant: it was chosen independently of the SCF
/// tolerances and of the certificate it was meant to move. This carries the
/// accuracy target that decides *how much* to promote, with the byte allowance
/// as the cap rather than the objective.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoulombS8ExceptionPolicy {
    /// Hard cap on additional resident bytes spent on the `f64` band.
    pub extra_byte_cap: usize,
    /// Promote highest-risk blocks until the residual all-`f32` storage energy
    /// bound over the *remaining* `f32` band is at or below this, then stop.
    ///
    /// `None` keeps the previous behaviour: promote greedily until the byte cap
    /// is exhausted.
    pub energy_bound_target: Option<f64>,
}

impl CoulombS8ExceptionPolicy {
    /// No `f64` exception band at all: a pure-`f32` payload.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            extra_byte_cap: 0,
            energy_bound_target: None,
        }
    }

    /// Promote until the byte cap is exhausted, with no accuracy objective.
    #[must_use]
    pub const fn byte_capped(extra_byte_cap: usize) -> Self {
        Self {
            extra_byte_cap,
            energy_bound_target: None,
        }
    }

    /// Promote until the residual `f32` storage energy bound reaches `target`,
    /// or until `extra_byte_cap` runs out — whichever comes first.
    #[must_use]
    pub const fn until_energy_bound(target: f64, extra_byte_cap: usize) -> Self {
        Self {
            extra_byte_cap,
            energy_bound_target: Some(target),
        }
    }
}

/// Planned sparse AO-pair `s8` store, including byte accounting and optional
/// whole-block `f64` promotions.
#[derive(Debug, Clone)]
pub struct CoulombS8CachePlan {
    tau: f64,
    byte_budget: usize,
    pair_count: usize,
    fingerprint: CoulombS8Fingerprint,
    /// Residual all-`f32` storage energy bound over the blocks that stayed in
    /// the ordinary band, at the density the plan was ranked with.
    residual_f32_energy_bound: f64,
    admitted_words: Vec<u64>,
    promoted_words: Vec<u64>,
    q_index_kind: CoulombS8QIndexKind,
    exception_q_index_kind: CoulombS8QIndexKind,
    hot_bytes: usize,
    hot_entries: usize,
    promoted_entries: usize,
    cold_quartets: usize,
    total_bytes: usize,
    total_entries: usize,
}

impl CoulombS8CachePlan {
    /// Container payload capacity bytes of the planned hot cache.
    ///
    /// This is what the store's own arrays will report, not resident-set size:
    /// allocator metadata, size classes and page residency are outside it, and
    /// so is every transient the build itself holds.
    #[must_use]
    pub fn hot_bytes(&self) -> usize {
        self.hot_bytes
    }

    /// Identity of the builder, threshold and Schwarz data this plan was derived
    /// from.
    #[must_use]
    pub fn fingerprint(&self) -> CoulombS8Fingerprint {
        self.fingerprint.clone()
    }

    /// All-`f32` storage energy bound over the blocks left in the ordinary band,
    /// at the density the promotion ranking was given.
    ///
    /// `0` when no density was supplied (nothing was ranked, so nothing was
    /// measured).
    #[must_use]
    pub fn residual_f32_energy_bound(&self) -> f64 {
        self.residual_f32_energy_bound
    }

    /// Canonical shell-quartet blocks in the hot cache.
    #[must_use]
    pub fn hot_entries(&self) -> usize {
        self.hot_entries
    }

    /// Hot blocks assigned to the optional `f64` exception band.
    #[must_use]
    pub fn promoted_entries(&self) -> usize {
        self.promoted_entries
    }

    /// Screened canonical blocks left to the complementary direct sweep.
    #[must_use]
    pub fn cold_quartets(&self) -> usize {
        self.cold_quartets
    }

    /// Bytes of the unsplit all-`f32` sparse `s8` store.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Canonical blocks surviving the Schwarz threshold.
    #[must_use]
    pub fn total_entries(&self) -> usize {
        self.total_entries
    }

    /// Caller-supplied resident-byte limit.
    #[must_use]
    pub fn byte_budget(&self) -> usize {
        self.byte_budget
    }

    /// Whether no block was admitted.
    #[must_use]
    pub fn is_fully_direct(&self) -> bool {
        self.hot_entries == 0
    }

    /// Whether the hot store covers every screened canonical block.
    #[must_use]
    pub fn is_full_store(&self) -> bool {
        self.cold_quartets == 0
    }
}

/// Sparse AO-pair `s8` BCSR Coulomb store.
///
/// This representation removes AO duplicates, stores ordinary
/// payload directly as `f32`, and keeps multiplication and accumulation in
/// `f64` during replay.
#[derive(Debug, Clone)]
pub struct CoulombS8Cache {
    fingerprint: CoulombS8Fingerprint,
    /// Shared with the contract layout and counted once in metadata bytes.
    pair_desc: std::sync::Arc<[CoulombS8PairDesc]>,
    /// Ordinary-precision BCSR rows.
    row_entry_ptr: Box<[usize]>,
    row_value_ptr: Box<[usize]>,
    q_index: CoulombS8QIndex,
    values32: Box<[f32]>,
    /// Optional promoted BCSR rows. Blocks live in exactly one band.
    exception_row_entry_ptr: Box<[usize]>,
    exception_row_value_ptr: Box<[usize]>,
    exception_q_index: Option<CoulombS8QIndex>,
    values64: Box<[f64]>,
    stats: CoulombScreeningStats,
}

impl CoulombS8Cache {
    /// Total canonical blocks across the ordinary and exception bands.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.row_entry_ptr.last().copied().unwrap_or(0)
            + self.exception_row_entry_ptr.last().copied().unwrap_or(0)
    }

    /// Ordinary `f32` payload values.
    #[must_use]
    pub fn values32_count(&self) -> usize {
        self.values32.len()
    }

    /// Promoted `f64` payload values.
    #[must_use]
    pub fn values64_count(&self) -> usize {
        self.values64.len()
    }

    /// Ordinary `f32` payload bytes.
    #[must_use]
    pub fn values32_bytes(&self) -> usize {
        self.values32.len() * std::mem::size_of::<f32>()
    }

    /// Promoted `f64` payload bytes.
    #[must_use]
    pub fn values64_bytes(&self) -> usize {
        self.values64.len() * std::mem::size_of::<f64>()
    }

    /// q-coordinate representation of the ordinary band.
    #[must_use]
    pub fn q_index_kind(&self) -> CoulombS8QIndexKind {
        self.q_index.kind()
    }

    /// q-coordinate representation of the promoted `f64` band, if any.
    ///
    /// [`Self::q_index_kind`] describes only the ordinary band, so an
    /// exception-only store would otherwise report an empty `u16` index while
    /// its actual index is a bitset.
    #[must_use]
    pub fn exception_q_index_kind(&self) -> Option<CoulombS8QIndexKind> {
        self.exception_q_index.as_ref().map(CoulombS8QIndex::kind)
    }

    /// Identity of the builder, threshold and Schwarz data this store was built
    /// from.
    #[must_use]
    pub fn fingerprint(&self) -> CoulombS8Fingerprint {
        self.fingerprint.clone()
    }

    /// Bytes occupied by descriptors, Schwarz records, row prefixes, and q coordinates.
    #[must_use]
    pub fn metadata_bytes(&self) -> usize {
        self.fingerprint.bounds_bytes()
            + self.pair_desc.len() * std::mem::size_of::<CoulombS8PairDesc>()
            + (self.row_entry_ptr.len() + self.row_value_ptr.len()) * std::mem::size_of::<usize>()
            + self.q_index.capacity_payload_bytes()
            + (self.exception_row_entry_ptr.len() + self.exception_row_value_ptr.len())
                * std::mem::size_of::<usize>()
            + self
                .exception_q_index
                .as_ref()
                .map_or(0, CoulombS8QIndex::capacity_payload_bytes)
    }

    /// Container payload **capacity** bytes of this cache.
    ///
    /// This is not resident-set size and does not claim to be. `Vec` may be
    /// handed more capacity than it asked for, `with_capacity` and even
    /// `reserve_exact` are allowed to over-allocate, and allocator metadata,
    /// size classes and page residency are all outside this number. Every array
    /// here is a boxed or shared slice, so capacity equals the logical payload —
    /// which is the strongest statement this accounting can honestly make.
    /// Peak RSS still needs explicit headroom or a process measurement.
    #[must_use]
    pub fn capacity_payload_bytes(&self) -> usize {
        self.metadata_bytes() + self.values32_bytes() + self.values64_bytes()
    }

    /// Logical payload bytes: the same quantity as
    /// [`Self::capacity_payload_bytes`] for this representation, kept separate
    /// so a future non-boxed array cannot silently conflate the two.
    #[must_use]
    pub fn logical_bytes(&self) -> usize {
        self.fingerprint.bounds_bytes()
            + self.pair_desc.len() * std::mem::size_of::<CoulombS8PairDesc>()
            + (self.row_entry_ptr.len() + self.row_value_ptr.len()) * std::mem::size_of::<usize>()
            + self.q_index.logical_bytes()
            + (self.exception_row_entry_ptr.len() + self.exception_row_value_ptr.len())
                * std::mem::size_of::<usize>()
            + self
                .exception_q_index
                .as_ref()
                .map_or(0, CoulombS8QIndex::logical_bytes)
            + self.values32.len() * std::mem::size_of::<f32>()
            + self.values64.len() * std::mem::size_of::<f64>()
    }

    /// Screening statistics of the canonical build sweep.
    #[must_use]
    pub fn stats(&self) -> CoulombScreeningStats {
        self.stats
    }

    /// Canonical shell-pair row count.
    #[must_use]
    pub fn pair_count(&self) -> usize {
        self.pair_desc.len()
    }

    /// Resident payload bytes assigned to one BCSR row.
    #[must_use]
    pub fn row_payload_bytes(&self, row: usize) -> usize {
        assert!(row < self.pair_desc.len(), "s8 BCSR row out of range");
        (self.row_value_ptr[row + 1] - self.row_value_ptr[row]) * std::mem::size_of::<f32>()
            + if self.exception_row_value_ptr.is_empty() {
                0
            } else {
                (self.exception_row_value_ptr[row + 1] - self.exception_row_value_ptr[row])
                    * std::mem::size_of::<f64>()
            }
    }

    /// Row boundaries whose cumulative resident payload bytes are as equal as
    /// row granularity permits.
    #[must_use]
    pub fn payload_balanced_row_boundaries(&self, workers: usize) -> Vec<usize> {
        let rows = self.pair_desc.len();
        let worker_count = workers.max(1).min(rows.max(1));
        if rows == 0 {
            return vec![0, 0];
        }
        let mut cumulative = Vec::with_capacity(rows + 1);
        cumulative.push(0usize);
        for row in 0..rows {
            cumulative.push(cumulative[row].saturating_add(self.row_payload_bytes(row)));
        }
        let total = cumulative[rows];
        let mut boundaries = Vec::with_capacity(worker_count + 1);
        boundaries.push(0);
        for worker in 1..worker_count {
            let target = total.saturating_mul(worker) / worker_count;
            let hi = cumulative
                .partition_point(|&bytes| bytes < target)
                .min(rows);
            let lo = hi.saturating_sub(1);
            let boundary =
                if target.saturating_sub(cumulative[lo]) <= cumulative[hi].saturating_sub(target) {
                    lo
                } else {
                    hi
                };
            boundaries.push(boundary.max(*boundaries.last().unwrap()));
        }
        boundaries.push(rows);
        boundaries
    }

    #[inline]
    fn explicitly_admits(&self, p: usize, q: usize) -> bool {
        assert!(
            p < self.pair_desc.len() && q < self.pair_desc.len(),
            "Coulomb pair index outside s8 cache"
        );
        let (hi, lo) = if p >= q { (p, q) } else { (q, p) };
        self.q_index.contains(&self.row_entry_ptr, hi, lo)
            || self
                .exception_q_index
                .as_ref()
                .is_some_and(|q_index| q_index.contains(&self.exception_row_entry_ptr, hi, lo))
    }
}

/// Unit roundoff of binary32, `2⁻²⁴`.
const F32_UNIT_ROUNDOFF: f64 = 1.0 / 16_777_216.0;

/// Half the smallest positive binary32 subnormal, `2⁻¹⁵⁰`.
///
/// The relative model `|ΔV| ≤ u₃₂|V|` is only valid for values that round to
/// *normal* binary32 numbers. Below that the error is absolute, so the general
/// elementwise model needs `|ΔV_IJ| ≤ u₃₂ Q_I Q_J + η₃₂`.
const F32_SUBNORMAL_ETA: f64 = 7.006_492_321_624_085_4e-46;

/// Largest canonical shell-pair count whose q coordinates still fit in a `u16`.
///
/// The coordinates run `0 .. pair_count`, so the largest one is
/// `pair_count - 1`; `u16::MAX = 65535` therefore admits `pair_count == 65536`.
/// Testing `pair_count <= u16::MAX` switched one row too early.
const S8_U16_MAX_PAIR_COUNT: usize = u16::MAX as usize + 1;

/// `p(p+1)/2 + q`, with the multiplication and addition checked.
///
/// The unchecked [`triangular_ordinal`] is the hot-path form and is only reached
/// after the whole canonical space has been validated through this function.
#[inline]
fn checked_triangular_ordinal(p: usize, q: usize) -> Option<usize> {
    debug_assert!(q <= p);
    p.checked_mul(p.checked_add(1)?)?
        .checked_div(2)?
        .checked_add(q)
}

/// Size of the canonical `(p, q ≤ p)` triangle, checked.
#[inline]
fn checked_triangular_count(pair_count: usize) -> Option<usize> {
    pair_count
        .checked_mul(pair_count.checked_add(1)?)?
        .checked_div(2)
}

#[inline]
fn triangular_ordinal(p: usize, q: usize) -> usize {
    debug_assert!(q <= p);
    debug_assert!(checked_triangular_ordinal(p, q).is_some());
    p * (p + 1) / 2 + q
}

#[inline]
fn triangular_word_contains(words: &[u64], p: usize, q: usize) -> bool {
    let ordinal = triangular_ordinal(p, q);
    words
        .get(ordinal / 64)
        .is_some_and(|word| word & (1_u64 << (ordinal % 64)) != 0)
}

#[inline]
fn triangular_word_insert(words: &mut [u64], p: usize, q: usize) {
    let ordinal = triangular_ordinal(p, q);
    words[ordinal / 64] |= 1_u64 << (ordinal % 64);
}

/// Pick the smallest of the three q representations by **exact byte count**.
///
/// The former `16·E > C` test encoded the `u16` crossover (`2E > C/8`) only. For
/// a `u32` list the crossover is `4E > C/8`, i.e. `32·E > C`, so retained
/// densities between `1/32` and `1/16` chose a `u32` list that is *larger* than
/// the bitset it should have used. Comparing the three byte counts directly has
/// no crossover to get wrong and stays correct if a representation is added.
///
/// Ties go to the list forms, which carry no cost for the empty rows a sparse
/// canonical triangle is mostly made of.
fn s8_q_index_kind(pair_count: usize, entry_count: usize) -> CoulombS8QIndexKind {
    let bitset_bytes = s8_q_index_bytes(
        pair_count,
        entry_count,
        CoulombS8QIndexKind::TriangularBitset,
    );
    if pair_count <= S8_U16_MAX_PAIR_COUNT {
        let list_bytes = s8_q_index_bytes(pair_count, entry_count, CoulombS8QIndexKind::U16);
        if list_bytes <= bitset_bytes {
            return CoulombS8QIndexKind::U16;
        }
    } else {
        let list_bytes = s8_q_index_bytes(pair_count, entry_count, CoulombS8QIndexKind::U32);
        if list_bytes <= bitset_bytes {
            return CoulombS8QIndexKind::U32;
        }
    }
    CoulombS8QIndexKind::TriangularBitset
}

fn s8_q_index_bytes(pair_count: usize, entry_count: usize, kind: CoulombS8QIndexKind) -> usize {
    match kind {
        CoulombS8QIndexKind::U16 => entry_count.saturating_mul(std::mem::size_of::<u16>()),
        CoulombS8QIndexKind::U32 => entry_count.saturating_mul(std::mem::size_of::<u32>()),
        CoulombS8QIndexKind::TriangularBitset => {
            let canonical_count = pair_count.saturating_mul(pair_count + 1) / 2;
            canonical_count
                .div_ceil(64)
                .saturating_mul(std::mem::size_of::<u64>())
        }
    }
}

fn s8_layout_bytes(
    pair_count: usize,
    ordinary_entries: usize,
    ordinary_values: usize,
    ordinary_kind: CoulombS8QIndexKind,
    exception_entries: usize,
    exception_values: usize,
    exception_kind: CoulombS8QIndexKind,
) -> usize {
    if ordinary_entries == 0 && exception_entries == 0 {
        return 0;
    }
    let descriptors = pair_count.saturating_mul(std::mem::size_of::<CoulombS8PairDesc>());
    let ordinary_rows = 2usize
        .saturating_mul(pair_count + 1)
        .saturating_mul(std::mem::size_of::<usize>());
    let ordinary = s8_q_index_bytes(pair_count, ordinary_entries, ordinary_kind)
        .saturating_add(ordinary_values.saturating_mul(std::mem::size_of::<f32>()));
    let exception = if exception_entries == 0 {
        0
    } else {
        2usize
            .saturating_mul(pair_count + 1)
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(s8_q_index_bytes(
                pair_count,
                exception_entries,
                exception_kind,
            ))
            .saturating_add(exception_values.saturating_mul(std::mem::size_of::<f64>()))
    };
    descriptors
        .saturating_add(pair_count.saturating_mul(std::mem::size_of::<u64>()))
        .saturating_add(ordinary_rows)
        .saturating_add(ordinary)
        .saturating_add(exception)
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CoulombCacheRangeCounts {
    entry_count: usize,
    value_count: usize,
}

/// Heap bytes a store holding `counts` would occupy — the same two terms
/// [`CoulombEriCache::len_bytes`] reports, so a counting sweep and a built cache
/// always agree. This is the *exact* per-entry weight the threshold-split plan
/// budgets against; a quartet count is not a memory estimate, because shell
/// blocks range from one `f64` (`ssss`) to hundreds (`dddd`).
#[cfg(test)]
fn coulomb_cache_bytes(counts: CoulombCacheRangeCounts) -> usize {
    counts.value_count * std::mem::size_of::<f64>()
        + counts.entry_count * std::mem::size_of::<(u32, u32, usize)>()
}

/// An adaptive threshold split of the incore Coulomb store against a byte
/// budget, produced by [`EriBuilder::coulomb_threshold_split_plan`].
///
/// The plan partitions the `tau`-screened quartets into a stored **hot** band
/// `Q_ij·Q_kl ≥ q_star` that fits the budget and a directly-evaluated **cold**
/// band `tau ≤ Q_ij·Q_kl < q_star`. It is a pure description — deriving it
/// evaluates no integrals, only the Schwarz bounds and the shell-block sizes.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoulombThresholdSplitPlan {
    tau: f64,
    byte_budget: usize,
    q_star: f64,
    hot_bytes: usize,
    hot_entries: usize,
    cold_quartets: usize,
    total_bytes: usize,
    total_entries: usize,
}

#[cfg(test)]
impl CoulombThresholdSplitPlan {
    /// The band boundary. Store quartets with bound `≥ q_star`; evaluate the
    /// rest directly with `bound_below = q_star`.
    ///
    /// `f64::INFINITY` when nothing fits the budget (fully direct); equal to
    /// [`tau`](Self::tau) when everything fits (full store, empty cold band).
    #[must_use]
    pub fn q_star(&self) -> f64 {
        self.q_star
    }

    /// Exact heap bytes the hot store will occupy — guaranteed `≤ byte_budget`
    /// and equal to the built cache's [`CoulombEriCache::len_bytes`].
    #[must_use]
    pub fn hot_bytes(&self) -> usize {
        self.hot_bytes
    }

    /// Canonical quartet blocks in the hot store — the built cache's
    /// [`CoulombEriCache::entry_count`].
    #[must_use]
    pub fn hot_entries(&self) -> usize {
        self.hot_entries
    }

    /// Canonical quartets left to the cold direct sweep (they survive `tau` but
    /// fall below `q_star`).
    #[must_use]
    pub fn cold_quartets(&self) -> usize {
        self.cold_quartets
    }

    /// Heap bytes an unsplit full store would need for the same `tau`.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Canonical quartets surviving `tau`, hot and cold together.
    #[must_use]
    pub fn total_entries(&self) -> usize {
        self.total_entries
    }

    /// The screening threshold the split was derived for.
    #[must_use]
    pub fn tau(&self) -> f64 {
        self.tau
    }

    /// The caller-supplied budget the split was fitted to.
    #[must_use]
    pub fn byte_budget(&self) -> usize {
        self.byte_budget
    }

    /// Nothing fit: the hot band is empty and the contraction is fully direct.
    #[must_use]
    pub fn is_fully_direct(&self) -> bool {
        self.hot_entries == 0
    }

    /// Everything fit: the hot band is the full store and the cold band is
    /// empty (`q_star == tau`).
    #[must_use]
    pub fn is_full_store(&self) -> bool {
        self.cold_quartets == 0
    }

    /// Fraction of the surviving quartets served from the store, in `[0, 1]`.
    #[must_use]
    pub fn hot_fraction(&self) -> f64 {
        if self.total_entries == 0 {
            0.0
        } else {
            self.hot_entries as f64 / self.total_entries as f64
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CoulombCacheRangeFill {
    entry_count: usize,
    value_count: usize,
    stats: CoulombScreeningStats,
}

#[derive(Debug, Clone, Copy)]
struct CoulombS8AdmissionCandidate {
    p: u32,
    q: u32,
    value_count: usize,
    recompute_cost: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CoulombS8RangeCounts {
    entries32: usize,
    values32: usize,
    entries64: usize,
    values64: usize,
}

/// Gather the density weights one shell pair of a stored block contracts
/// against, into a row-major `n_x × n_y` tile.
///
/// `distinct` is `x_shell != y_shell`: the pair's internal swap permutation is
/// a distinct slot only then, and it contributes the transposed density
/// element. When the two shells coincide the swap is deduplicated away and the
/// `(a, b)` loop over the single shell already visits both orderings, so the
/// plain density element is the whole weight.
#[cfg(test)]
fn gather_pair_weights(
    density: &[f64],
    nao: usize,
    x: (usize, usize),
    y: (usize, usize),
    distinct: bool,
    weights: &mut [f64],
) {
    let (off_x, n_x) = x;
    let (off_y, n_y) = y;
    for a in 0..n_x {
        for b in 0..n_y {
            let direct = density[(off_x + a) * nao + (off_y + b)];
            weights[a * n_y + b] = if distinct {
                direct + density[(off_y + b) * nao + (off_x + a)]
            } else {
                direct
            };
        }
    }
}

/// Add a shell-pair-sized Coulomb tile into the `nao²` output.
///
/// Mirrors [`gather_pair_weights`]: when the pair's two shells are distinct the
/// internal swap is a separate output slot and receives the same value, giving
/// the symmetric `J`; when they coincide the `(a, b)` loop already covers both
/// slots and a second write would double-count.
#[cfg(test)]
fn scatter_pair_tile(
    out: &mut [f64],
    nao: usize,
    x: (usize, usize),
    y: (usize, usize),
    distinct: bool,
    tile: &[f64],
) {
    let (off_x, n_x) = x;
    let (off_y, n_y) = y;
    for a in 0..n_x {
        for b in 0..n_y {
            let value = tile[a * n_y + b];
            out[(off_x + a) * nao + (off_y + b)] += value;
            if distinct {
                out[(off_y + b) * nao + (off_x + a)] += value;
            }
        }
    }
}

/// Scatter a contracted `(ij|kl)` block into every *distinct* slot of the full
/// 8-fold permutation set — bra swap, ket swap, and the bra↔ket exchange.
///
/// The cache replay needs the exchange half because the incore sweep is fully
/// canonical (`ket pair ≤ bra pair`): one stored block carries both the
/// `(ij|kl)` and `(kl|ij)` contributions that the direct sweep evaluates as
/// two separate quartets. Deduplication by permuted shell tuple matches
/// [`scatter_4fold`] and the dense s8 scatter, so no element is emitted twice.
///
/// This is no longer on the hot path:
/// [`EriBuilder::contract_coulomb_cached_range`] folds the same symmetry into
/// shell-pair space and reads each block once. It survives as the explicit,
/// permutation-by-permutation statement of that symmetry — the reference the
/// pair-space replay is checked against, through
/// [`EriBuilder::contract_coulomb_cached_range_scatter8`].
#[cfg(test)]
fn scatter_8fold<S: EriSink>(
    sink: &mut S,
    sidx: [usize; 4],
    offs: &[usize],
    n: [usize; 4],
    block: &[f64],
) {
    let mut seen: [[usize; 4]; 8] = [[usize::MAX; 4]; 8];
    let mut n_seen = 0;
    for perm in &PERMS8 {
        let tup = [sidx[perm[0]], sidx[perm[1]], sidx[perm[2]], sidx[perm[3]]];
        if seen[..n_seen].contains(&tup) {
            continue;
        }
        seen[n_seen] = tup;
        n_seen += 1;

        let base = [offs[tup[0]], offs[tup[1]], offs[tup[2]], offs[tup[3]]];
        let mut src = 0usize;
        for a in 0..n[0] {
            for b in 0..n[1] {
                for c in 0..n[2] {
                    for d in 0..n[3] {
                        let coord = [a, b, c, d];
                        sink.put(
                            base[0] + coord[perm[0]],
                            base[1] + coord[perm[1]],
                            base[2] + coord[perm[2]],
                            base[3] + coord[perm[3]],
                            block[src],
                        );
                        src += 1;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
