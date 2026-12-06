//! Two-electron repulsion integrals (ERIs) by the Obara–Saika / Head-Gordon–Pople
//! (OS/HGP) recurrence — the second ERI engine.
//!
//! A **vertical recurrence (VRR)** builds the
//! intermediate `[e0|f0]^(m)` classes from `[00|00]^(m)` per primitive quartet,
//! the primitives are **contracted** into AO space, and a **horizontal recurrence
//! (HRR)** then shifts angular momentum `A→B` and `C→D` *in the contracted space*.
//! Doing the HRR after contraction is the HGP "early contraction" trick: the
//! geometry-only HRR runs **once per shell quartet** instead of once per
//! primitive quartet, which is the win at high contraction degree.
//!
//! It is the engineering counterpart of the [`crate::engine::rys`] engine: same Coulomb
//! kernel, same row-major `(a,b,c,d)` block layout, validated element-for-element
//! against it (and against an independent McMurchie–Davidson path).
//!
//! ## Method
//!
//! For a primitive quartet with exponents `α,β` on the bra centres `A,B` and
//! `γ,δ` on the ket centres `C,D`, with `p=α+β`, `q=γ+δ`, `P,Q` the Gaussian
//! product centres, `W=(pP+qQ)/(p+q)`, `ρ=pq/(p+q)`, and `T=ρ|P−Q|²`:
//!
//! ```text
//!   [00|00]^(m) = 2π^{5/2}/(p q √(p+q)) · K_ab · K_cd · F_m(T)
//! ```
//!
//! The VRR raises angular momentum on `A` (the bra, index `e`) and `C` (the ket,
//! index `f`) using the standard OS ERI relations (Obara–Saika 1986; HGP 1988):
//!
//! ```text
//!   [e+1_i,0|f0]^(m) = (P−A)_i[e0|f0]^(m) + (W−P)_i[e0|f0]^(m+1)
//!       + e_i/2p ( [e−1_i,0|f0]^(m) − (q/(p+q))[e−1_i,0|f0]^(m+1) )
//!       + f_i/2(p+q) [e0|f−1_i,0]^(m+1)
//!   [e0|f+1_i,0]^(m) = (Q−C)_i[e0|f0]^(m) + (W−Q)_i[e0|f0]^(m+1)
//!       + f_i/2q ( [e0|f−1_i,0]^(m) − (p/(p+q))[e0|f−1_i,0]^(m+1) )
//!       + e_i/2(p+q) [e−1_i,0|f0]^(m+1)
//! ```
//!
//! After contracting `[e0|f0]^(0)` over the primitive quartet, the HRR builds the
//! Cartesian shell block:
//!
//! ```text
//!   (a,b+1_i | f0) = (a+1_i,b | f0) + (A−B)_i (a,b | f0)   [bra, A→B]
//!   (ab | c,d+1_i) = (ab | c+1_i,d) + (C−D)_i (ab | c,d)   [ket, C→D]
//! ```
//!
//! ## Buffers
//!
//! The VRR table `[e0|f0]^(m)` is **3D and `W`-coupled** (the recurrence mixes
//! Cartesian axes), so unlike the axis-separable 1D tables of the one-electron and
//! Rys engines it cannot be a small fixed stack array — a `MAX_L` stack buffer
//! would be tens of MB, and even a heap copy of the *full* table is ~41 MB at
//! `(ii|ii)`. The current engine removes that:
//!
//! - **m-marching VRR** (`vrr_primitive`): the VRR never materialises the full
//!   `e×f×m` table. It marches over the ket `f`-degree keeping only a rolling window
//!   of **3 consecutive `f`-degree levels**, each **triangle-packed** in the Boys
//!   index `m`. Resident VRR footprint is `3·max_k[n_cart(k)·slab_k]` (≈ 4.3 MB at
//!   `(ii|ii)`, vs the old 41 MB single table), plus the `n_e·n_f` contracted table.
//! - **flat-array HRR** (`hrr_and_scatter`): contiguous arrays indexed by `addr`
//!   / [`cart_index`] with two rolling degree layers, replacing the former HashMap
//!   memoisation.
//! - **reusable arena** ([`EriScratch`]): all buffers are allocated once and reused
//!   across quartets (thread-local by default), not re-allocated per quartet.
//!
//! All of this stays in safe Rust (`#![forbid(unsafe_code)]`) and reproduces the
//! former full-table engine's values, cross-checked against the Rys engine and an
//! independent McMurchie–Davidson path (`tests/eri_cross_algorithm.rs`).

use std::cell::RefCell;
use std::sync::OnceLock;

#[allow(
    unused_imports,
    reason = "The address check uses the owned component list"
)]
use crate::math::am::cart_components;
use crate::math::am::{cart_components_ref, cart_index, n_cart};
use crate::math::boys::{boys_array, boys_array2, boys_array4, boys_array_erfc};

use crate::engine::deriv::{accumulate_center_derivative, AxisDeriv};
use crate::engine::os::{Vec3, MAX_L};

/// A contracted Cartesian shell as seen by the HGP engine: its centre, angular
/// momentum, and primitive `(exponent, effective-coefficient)` data. The
/// coefficients are the driver's *effective* coefficients `d_i · N(α_i, l)` — the
/// engine itself works on un-normalised monomials and only multiplies the four
/// coefficients into the contracted accumulator.
#[derive(Debug, Clone, Copy)]
pub struct ShellRef<'a> {
    /// Shell centre (bohr).
    pub center: Vec3,
    /// Angular momentum.
    pub l: usize,
    /// Primitive exponents.
    pub exps: &'a [f64],
    /// Effective contraction coefficients, aligned with `exps`.
    pub coeffs: &'a [f64],
}

/// Number of Cartesian triples of degree `0..=lmax`: `(L+1)(L+2)(L+3)/6`.
///
/// `pub(crate)` so streamed RI-J run consumers can size cumulative e-class
/// weight buffers (`[np_col x n_addr(ne) x nset]`) without re-deriving it.
#[inline(always)]
pub(crate) const fn n_addr(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 2) * (lmax + 3) / 6
}

/// Number of cumulative bra values in one contracted three-center derivative class.
#[inline]
pub(crate) fn int3c2e_ip_contracted_class_len(a_l: usize, b_l: usize) -> usize {
    n_addr(a_l + b_l + 1)
}

/// Number of Cartesian triples of degree **strictly less than** `d`:
/// `d(d+1)(d+2)/6`. This is the cumulative base of degree `d` in `addr`
/// (`addr(t) = tri_below(deg) + cart_index(t)`) and `n_addr(L) = tri_below(L+1)`.
#[inline(always)]
const fn tri_below(d: usize) -> usize {
    d * (d + 1) * (d + 2) / 6
}

/// Global address of a Cartesian triple within the cumulative `0..=` ordering,
/// consistent with [`crate::math::am`]'s per-degree canonical order. Bijective onto
/// `0..n_addr(deg)`.
#[inline(always)]
const fn addr(t: [usize; 3]) -> usize {
    let n = t[0] + t[1] + t[2];
    let base = n * (n + 1) * (n + 2) / 6;
    // within-degree index: (n-lx)(n-lx+1)/2 + lz
    let within = (n - t[0]) * (n - t[0] + 1) / 2 + t[2];
    base + within
}

/// Reusable scratch arena for the OS/HGP ERI engine.
///
/// Holds the engine's working buffers so they are allocated **once and reused**
/// across shell quartets, instead of a fresh heap allocation per quartet inside the
/// O(n⁴) shell loop. All buffers are plain `Vec<f64>` grown on demand in safe Rust
/// (`#![forbid(unsafe_code)]` holds); there is no shared mutable state, so each
/// thread uses its own instance — the thread-local default behind
/// [`coulomb_shell_into`], or one passed explicitly to
/// [`coulomb_shell_into_scratch`] (the `&mut` makes cross-thread sharing a compile
/// error).
///
/// **Memory-correctness.** `c_ef` is an accumulator and is **zeroed per quartet**.
/// The VRR `levels` and HRR `bra`/layer buffers are fully overwritten in the region
/// they are later read, so they need no functional zeroing — but in debug builds
/// `levels` and `bra` are NaN-filled per quartet, so any accidental out-of-range
/// read (e.g. outside the VRR `m`-triangle) poisons the output and trips the tests
/// rather than silently reading a stale value from a previous quartet. Results are
/// therefore independent of evaluation order and of arena reuse (asserted by
/// `tests/arena.rs`).
#[derive(Debug, Default, Clone)]
pub struct EriScratch {
    /// VRR rolling window: 3 triangle-packed f-degree levels (slot = `k % 3`).
    levels: Vec<f64>,
    /// Contracted `[e0|f0]^(0)` accumulator, shape `[n_e·n_f]`.
    c_ef: Vec<f64>,
    /// Derivative siblings of `c_ef`, weighted by `2α` for the first and
    /// second bra primitives.  They are filled alongside `c_ef` by one VRR
    /// pass in the fused direct-gradient kernel.
    ip_a: Vec<f64>,
    ip_b: Vec<f64>,
    /// HRR bra intermediate `(a b | f 0)`, shape `[na·nb·nf_range]`.
    bra: Vec<f64>,
    /// HRR bra rolling `b`-degree layers.
    bra_prev: Vec<f64>,
    bra_cur: Vec<f64>,
    /// HRR ket rolling `d`-degree layers.
    ket_prev: Vec<f64>,
    ket_cur: Vec<f64>,
    /// Shifted-shell and combined derivative blocks used by the fused
    /// four-center gradient extraction.
    raised: Vec<f64>,
    lowered: Vec<f64>,
    /// Precomputed bra/ket primitive-pair data (combined exponent, product
    /// centre, `K` prefactor, coeff product) — built once per shell quartet so
    /// the per-pair `exp`/centre work is not repeated inside the deep primitive
    /// loop. Reused across quartets like the other buffers.
    bra_pairs: Vec<PrimPair>,
    ket_pairs: Vec<PrimPair>,
    /// Flat VRR offset table: `eoff[k·n_e + ae]` is `e`'s packed offset in level
    /// `k`. Rebuilt per quartet into this reused buffer (no per-quartet `Vec<Vec>`
    /// allocation); `slab[k]` is one `f`-component's packed size for level `k`.
    eoff: Vec<usize>,
    slab: Vec<usize>,
    /// VRR working tables for the extended monomorphized kernel [`vrr_big`]
    /// (classes with `ne` or `nf` in `4..=6`): the bra e-table plus the per-degree
    /// ket f-level tables, carved out of one reused arena slab (grown on demand)
    /// instead of stack arrays — the `(ff|ff)` worst case is ~480 KB, far past a
    /// sane stack budget, and per-shell-quartet zeroing of that would swamp the
    /// small classes that share the array shape. Overwritten in the region read
    /// per primitive quartet (NaN-poisoned in debug), like `levels`.
    big: Vec<f64>,
}

/// Share the canonical Cartesian powers across geometries and workers.
fn cart_table() -> &'static [&'static [[usize; 3]]] {
    static POWERS: OnceLock<[&[[usize; 3]]; 2 * MAX_L + 1]> = OnceLock::new();
    POWERS.get_or_init(|| std::array::from_fn(cart_components_ref))
}

/// One primitive pair's reusable geometry/prefactor, shared by every primitive
/// quartet that uses it: the combined exponent `zeta = α+β`, the Gaussian product
/// centre, the overlap prefactor `K = exp(−αβ/ζ·|A−B|²)`, and the two contraction
/// coefficients (`c1` outer, `c2` inner).
///
/// The coefficients are kept **un-multiplied** so the contracted `scale` can be
/// formed in exactly the former evaluation order `((c_a·c_b)·c_c)·c_d` — making the
/// engine's output bit-identical to the pre-precomputation code (the per-element
/// and 8-fold-symmetry tests are floorless-relative and sensitive to the last ULP
/// on near-cancellation elements).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct PrimPair {
    /// Primitive index in the first/second shell. Grouped contractions use
    /// these to select a channel's coefficient without rebuilding the VRR.
    i1: usize,
    i2: usize,
    e1: f64,
    e2: f64,
    zeta: f64,
    center: Vec3,
    kappa: f64,
    c1: f64,
    c2: f64,
    /// `1/(2ζ)` — the VRR `inv_2p`(bra)/`inv_2q`(ket) coefficient. Pure per-pair.
    inv_2zeta: f64,
    /// `centre − s1.centre` — the VRR `P−A`(bra)/`Q−C`(ket) shift. Pure per-pair.
    r1: Vec3,
}

/// A primitive pair whose weighted overlap prefactor `K·|c₁·c₂|` falls below
/// this bound contributes at most ~`1e-24` (absolutely) to any tensor element —
/// roughly twelve orders below the engine's `1e-12` accuracy bar — so it is
/// dropped from the pair list before the quartet loop. Every `[e0|f0]^(m)` term
/// the pair could produce is bounded by `K·|c₁·c₂|` times the other pair's
/// weight (≤ its own bound), the `2π^{5/2}/(pq√(p+q))` prefactor, `F_m ≤ 1`,
/// and the VRR's geometric raise factors; the product stays ≤ ~1e-24 for any
/// chemically sensible exponents/geometry. The deeply contracted cross-centre
/// pairs this removes have `K` underflowing to `0.0` outright in typical bases
/// (tight×tight pairs at bonding distances reach `exp(-10⁴)`), where skipping
/// is *exactly* lossless.
const PAIR_NEGLIGIBLE: f64 = 1e-32;

/// Fill `out` with the `PrimPair` data for every primitive combination of two
/// shells (outer `s1`, inner `s2`), matching the former in-loop computation
/// element-for-element. The inter-centre distance is hoisted out of the pair loop.
/// `inv_2zeta` and `r1` are the pair-only VRR coefficients (`1/2ζ` and the `P−A` /
/// `Q−C` shift) that the kernel formerly recomputed on every primitive quartet.
/// Pairs below `PAIR_NEGLIGIBLE` are omitted; the surviving pairs keep their
/// order, so the contraction accumulates the remaining terms in the same
/// sequence as before.
fn append_pairs_with_cutoff(
    out: &mut Vec<PrimPair>,
    s1: ShellRef<'_>,
    s2: ShellRef<'_>,
    weighted_cutoff: f64,
) -> (usize, usize) {
    let start = out.len();
    out.reserve(s1.exps.len() * s2.exps.len());
    let d2 = dist2(s1.center, s2.center);
    for (i1, (&e1, &c1)) in s1.exps.iter().zip(s1.coeffs.iter()).enumerate() {
        for (i2, (&e2, &c2)) in s2.exps.iter().zip(s2.coeffs.iter()).enumerate() {
            let zeta = e1 + e2;
            let kappa = (-(e1 * e2 / zeta) * d2).exp();
            if kappa * (c1 * c2).abs() < weighted_cutoff.max(PAIR_NEGLIGIBLE) {
                continue;
            }
            let center = combine(e1, s1.center, e2, s2.center, zeta);
            out.push(PrimPair {
                i1,
                i2,
                e1,
                e2,
                zeta,
                center,
                kappa,
                c1,
                c2,
                inv_2zeta: 0.5 / zeta,
                r1: sub(center, s1.center),
            });
        }
    }
    (start, out.len())
}

/// [`append_pairs_with_cutoff`] for a general-contraction run: admission uses
/// the run's coefficient envelope for the second shell, storage keeps `c2 = 1`.
///
/// The columns of one general-contraction block share the exponent list and
/// differ only in coefficients, so one primitive-pair list can serve every
/// column. Admission screens with `env2[i2]` - the per-primitive maximum
/// |coefficient| over the run's columns - and the stored pair carries
/// `c2 = 1.0`, so the contracted `scale` reduces to the first shell's
/// coefficient (times the ket pair's). Each column's own second-shell
/// coefficient is applied at VRR extraction by the run accumulators, selected
/// through the pair's retained primitive index. Relative to per-column
/// preselection this admits the union of the columns' pair lists, so a column
/// can receive contributions its own cutoff would have dropped - a strictly
/// more complete sum, different only at the preselection tolerance.
fn append_pairs_with_cutoff_envelope(
    out: &mut Vec<PrimPair>,
    s1: ShellRef<'_>,
    s2: ShellRef<'_>,
    env2: &[f64],
    weighted_cutoff: f64,
) -> (usize, usize) {
    debug_assert_eq!(env2.len(), s2.exps.len());
    let start = out.len();
    out.reserve(s1.exps.len() * s2.exps.len());
    let d2 = dist2(s1.center, s2.center);
    for (i1, (&e1, &c1)) in s1.exps.iter().zip(s1.coeffs.iter()).enumerate() {
        for (i2, (&e2, &envelope)) in s2.exps.iter().zip(env2.iter()).enumerate() {
            let zeta = e1 + e2;
            let kappa = (-(e1 * e2 / zeta) * d2).exp();
            if kappa * (c1 * envelope).abs() < weighted_cutoff.max(PAIR_NEGLIGIBLE) {
                continue;
            }
            let center = combine(e1, s1.center, e2, s2.center, zeta);
            out.push(PrimPair {
                i1,
                i2,
                e1,
                e2,
                zeta,
                center,
                kappa,
                c1,
                c2: 1.0,
                inv_2zeta: 0.5 / zeta,
                r1: sub(center, s1.center),
            });
        }
    }
    (start, out.len())
}

fn append_pairs(out: &mut Vec<PrimPair>, s1: ShellRef<'_>, s2: ShellRef<'_>) -> (usize, usize) {
    append_pairs_with_cutoff(out, s1, s2, 0.0)
}

fn build_pairs(out: &mut Vec<PrimPair>, s1: ShellRef<'_>, s2: ShellRef<'_>) {
    out.clear();
    append_pairs(out, s1, s2);
}

/// Precomputed, screened `PrimPair` list of one **ordered** shell pair —
/// libcint's pair-data ("optimizer") precompute. A dense driver builds one per
/// canonical shell pair once per build (`O(n_shells²)`, trivial memory) and
/// passes borrowed lists to [`coulomb_shell_pairs_into_scratch`] /
/// [`coulomb_shell_batch4_pairs_into_scratch`], instead of the engine rebuilding
/// the same pairs on every quartet that shares the pair.
///
/// The contents and order are exactly what the self-building entries compute
/// internally (`build_pairs`), so routing through borrowed lists is
/// bit-identical. **Orientation matters**: `build_pairs(s1, s2)` is
/// order-sensitive (`r1 = P − A` uses `s1`'s centre; `c1`/`c2` keep the
/// `s1`-outer/`s2`-inner coefficient association), so a list built for `(i, j)`
/// must only be used where the engine would have built `(i, j)` — the canonical
/// drivers use the `i ≥ j` orientation for both bra and ket throughout.
#[derive(Debug, Clone, Default)]
pub struct ShellPairData {
    pairs: Vec<PrimPair>,
}

impl ShellPairData {
    /// Number of surviving primitive pairs (the `PAIR_NEGLIGIBLE` screen
    /// applied) — what [`surviving_pair_count`] returns for the same pair.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// `true` when no primitive pair survives the negligibility screen.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
}

/// Build the screened pair list for the **ordered** shell pair `(s1, s2)` —
/// element-for-element what the self-building engine entries compute per
/// quartet (see [`ShellPairData`] for the orientation contract).
#[must_use]
pub fn shell_pair_data(s1: ShellRef<'_>, s2: ShellRef<'_>) -> ShellPairData {
    let mut pairs = Vec::new();
    build_pairs(&mut pairs, s1, s2);
    ShellPairData { pairs }
}

fn reverse_pair_geometry(pairs: &mut [PrimPair], first_center: Vec3) {
    for pair in pairs {
        std::mem::swap(&mut pair.i1, &mut pair.i2);
        std::mem::swap(&mut pair.e1, &mut pair.e2);
        std::mem::swap(&mut pair.c1, &mut pair.c2);
        pair.r1 = sub(pair.center, first_center);
    }
}

/// Refill an opaque pair buffer while retaining its allocation.
pub(crate) fn rebuild_pair_data(data: &mut ShellPairData, s1: ShellRef<'_>, s2: ShellRef<'_>) {
    build_pairs(&mut data.pairs, s1, s2);
}

/// Multiple primitive-pair lists packed into one call-lifetime allocation.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct PairStore {
    pairs: Vec<PrimPair>,
    ranges: Vec<(usize, usize)>,
}

impl PairStore {
    /// Append one ordered shell pair and return its stable slot.
    pub(crate) fn push(&mut self, s1: ShellRef<'_>, s2: ShellRef<'_>) -> usize {
        let range = append_pairs(&mut self.pairs, s1, s2);
        self.ranges.push(range);
        self.ranges.len() - 1
    }

    /// Append one SHARK-preselected ordered shell pair.
    pub(crate) fn push_preselected(
        &mut self,
        s1: ShellRef<'_>,
        s2: ShellRef<'_>,
        integral_cutoff: f64,
    ) -> usize {
        const SQRT_COULOMB_CONSTANT: f64 = 11.829_934_345_591_226;
        let range = append_pairs_with_cutoff(
            &mut self.pairs,
            s1,
            s2,
            integral_cutoff / SQRT_COULOMB_CONSTANT,
        );
        self.ranges.push(range);
        self.ranges.len() - 1
    }

    /// Append one SHARK-preselected shell pair in reversed kernel geometry.
    pub(crate) fn push_preselected_reversed(
        &mut self,
        s1: ShellRef<'_>,
        s2: ShellRef<'_>,
        integral_cutoff: f64,
    ) -> usize {
        let slot = self.push_preselected(s1, s2, integral_cutoff);
        let (start, end) = self.ranges[slot];
        reverse_pair_geometry(&mut self.pairs[start..end], s2.center);
        slot
    }

    /// Append one envelope-preselected shell pair for a general-contraction
    /// run (see [`append_pairs_with_cutoff_envelope`]): admission uses the
    /// columns' per-primitive coefficient envelope for the second shell,
    /// storage keeps `c2 = 1.0` so the run accumulators can apply each
    /// column's coefficient at extraction via the retained `i2` index.
    pub(crate) fn push_preselected_envelope(
        &mut self,
        s1: ShellRef<'_>,
        s2: ShellRef<'_>,
        env2: &[f64],
        integral_cutoff: f64,
    ) -> usize {
        const SQRT_COULOMB_CONSTANT: f64 = 11.829_934_345_591_226;
        let range = append_pairs_with_cutoff_envelope(
            &mut self.pairs,
            s1,
            s2,
            env2,
            integral_cutoff / SQRT_COULOMB_CONSTANT,
        );
        self.ranges.push(range);
        self.ranges.len() - 1
    }

    /// [`Self::push_preselected_envelope`] in reversed kernel geometry.
    ///
    /// [`reverse_pair_geometry`] swaps `i1 <-> i2` and `c1 <-> c2`, so after
    /// reversal the column shell's primitive index lives in `i1` and the unit
    /// coefficient in `c1`; run consumers select the column index through
    /// their `column_primitive_is_i1` flag.
    pub(crate) fn push_preselected_envelope_reversed(
        &mut self,
        s1: ShellRef<'_>,
        s2: ShellRef<'_>,
        env2: &[f64],
        integral_cutoff: f64,
    ) -> usize {
        let slot = self.push_preselected_envelope(s1, s2, env2, integral_cutoff);
        let (start, end) = self.ranges[slot];
        reverse_pair_geometry(&mut self.pairs[start..end], s2.center);
        slot
    }

    /// Append one empty slot for a shell pair with no admitted work.
    pub(crate) fn push_empty(&mut self) -> usize {
        let end = self.pairs.len();
        self.ranges.push((end, end));
        self.ranges.len() - 1
    }

    /// Return the number of primitive pairs in one stable slot.
    pub(crate) fn len(&self, slot: usize) -> usize {
        let (start, end) = self.ranges[slot];
        end - start
    }

    /// Visit one slot in its retained primitive contraction order.
    pub(crate) fn for_each_primitive(
        &self,
        slot: usize,
        mut consume: impl FnMut(usize, usize, f64, f64),
    ) {
        for pair in self.get(slot) {
            consume(pair.i1, pair.i2, pair.c1, pair.c2);
        }
    }

    /// Return the total number of retained primitive pairs.
    pub(crate) fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    /// Return all resident bytes, including slot offsets.
    pub(crate) fn resident_bytes(&self) -> usize {
        self.pairs
            .capacity()
            .saturating_mul(std::mem::size_of::<PrimPair>())
            .saturating_add(
                self.ranges
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(usize, usize)>()),
            )
    }

    /// Release capacity that primitive preselection did not use.
    pub(crate) fn shrink_to_fit(&mut self) {
        self.pairs.shrink_to_fit();
        self.ranges.shrink_to_fit();
    }

    fn get(&self, slot: usize) -> &[PrimPair] {
        let (start, end) = self.ranges[slot];
        &self.pairs[start..end]
    }
}

impl EriScratch {
    /// A fresh, empty arena; it grows to fit on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Total `f64` elements currently held across all buffers — the resident
    /// working set, for memory reporting/tests.
    #[must_use]
    pub fn resident_f64(&self) -> usize {
        self.levels.len()
            + self.c_ef.len()
            + self.ip_a.len()
            + self.ip_b.len()
            + self.bra.len()
            + self.bra_prev.len()
            + self.bra_cur.len()
            + self.ket_prev.len()
            + self.ket_cur.len()
            + self.raised.len()
            + self.lowered.len()
    }

    /// Largest single buffer (`f64` elements). Demonstrates the former ~41 MB
    /// monolithic VRR `[e0|f0]^(m)` table is no longer resident: the m-marching
    /// window keeps only `3·max_k[n_cart(k)·slab_k]`.
    #[must_use]
    pub fn largest_buffer_f64(&self) -> usize {
        [
            self.levels.len(),
            self.c_ef.len(),
            self.ip_a.len(),
            self.ip_b.len(),
            self.bra.len(),
            self.bra_prev.len(),
            self.bra_cur.len(),
            self.ket_prev.len(),
            self.ket_cur.len(),
            self.raised.len(),
            self.lowered.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }
}

thread_local! {
    /// Per-thread default arena backing [`coulomb_shell_into`].
    static ERI_SCRATCH: RefCell<EriScratch> = RefCell::new(EriScratch::new());
}

/// Grow `v` to at least `n` elements (reusing existing capacity); never shrinks.
#[inline]
fn ensure_len(v: &mut Vec<f64>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

/// `ensure_len` for the `usize` offset/slab buffers.
#[inline]
fn ensure_usize(v: &mut Vec<usize>, n: usize) {
    if v.len() < n {
        v.resize(n, 0);
    }
}

/// Accumulate the contracted Coulomb block `(ab|cd)` for four shells into the
/// row-major `out` block (shape `[n_cart(la)·n_cart(lb)·n_cart(lc)·n_cart(ld)]`,
/// the same `(a,b,c,d)` layout as [`crate::engine::rys::coulomb_into`]).
///
/// The engine owns the primitive-quartet loop (the HGP contraction happens between
/// VRR and HRR), so unlike the Rys engine the driver calls this **once per shell
/// quartet** with all primitives. This uses a **thread-local** [`EriScratch`]; for
/// explicit control (e.g. one arena per worker thread) call
/// [`coulomb_shell_into_scratch`].
///
/// # Panics
/// Panics (in debug builds) if any `l > MAX_L` or `out` is too short.
pub fn coulomb_shell_into(
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    out: &mut [f64],
) {
    ERI_SCRATCH.with(|s| coulomb_shell_into_scratch(&mut s.borrow_mut(), a, b, c, d, out));
}

/// Accumulate the contracted complementary short-range block `(ab|erfc(ωr₁₂)/r₁₂|cd)`.
pub fn erfc_shell_into(
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    omega: f64,
    out: &mut [f64],
) {
    ERI_SCRATCH.with(|s| erfc_shell_into_scratch(&mut s.borrow_mut(), a, b, c, d, omega, out));
}

/// Single-primitive-quartet `erfc(ωr₁₂)/r₁₂` evaluation for Hessian recurrence families.
pub(crate) fn erfc_prim_into(
    a: crate::engine::os::Prim,
    b: crate::engine::os::Prim,
    c: crate::engine::os::Prim,
    d: crate::engine::os::Prim,
    omega: f64,
    scale: f64,
    out: &mut [f64],
) {
    let ea = [a.exp];
    let eb = [b.exp];
    let ec = [c.exp];
    let ed = [d.exp];
    let ca = [scale];
    let unit = [1.0];
    erfc_shell_into(
        ShellRef {
            center: a.center,
            l: a.l,
            exps: &ea,
            coeffs: &ca,
        },
        ShellRef {
            center: b.center,
            l: b.l,
            exps: &eb,
            coeffs: &unit,
        },
        ShellRef {
            center: c.center,
            l: c.l,
            exps: &ec,
            coeffs: &unit,
        },
        ShellRef {
            center: d.center,
            l: d.l,
            exps: &ed,
            coeffs: &unit,
        },
        omega,
        out,
    );
}

/// Like [`coulomb_shell_into`] (thread-local arena) but with the bra/ket
/// primitive-pair data supplied by the caller — the borrowed-pairs analogue,
/// see [`ShellPairData`]. Bit-identical to [`coulomb_shell_into`].
///
/// # Panics
/// Panics (in debug builds) if any `l > MAX_L` or `out` is too short.
pub fn coulomb_shell_pairs_into(
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    bra_pairs: &ShellPairData,
    ket_pairs: &ShellPairData,
    out: &mut [f64],
) {
    ERI_SCRATCH.with(|s| {
        coulomb_shell_pairs_into_scratch(
            &mut s.borrow_mut(),
            a,
            b,
            c,
            d,
            bra_pairs,
            ket_pairs,
            out,
        );
    });
}

/// Evaluate one quartet from two slots in packed primitive-pair stores.
#[allow(clippy::too_many_arguments)]
pub(crate) fn coulomb_shell_pair_store_into(
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    bra_pairs: &PairStore,
    bra_slot: usize,
    ket_pairs: &PairStore,
    ket_slot: usize,
    out: &mut [f64],
) {
    ERI_SCRATCH.with(|scratch| {
        coulomb_shell_core(
            &mut scratch.borrow_mut(),
            a,
            b,
            c,
            d,
            bra_pairs.get(bra_slot),
            ket_pairs.get(ket_slot),
            out,
        );
    });
}

/// Like [`coulomb_shell_into`] but evaluates into the caller-provided
/// [`EriScratch`], reused across quartets to avoid per-quartet heap allocation. Use
/// **one instance per thread** (sharing a `&mut EriScratch` across threads is a
/// compile error); the result is bit-identical regardless of which arena is used or
/// what it last held.
///
/// # Panics
/// Panics (in debug builds) if any `l > MAX_L` or `out` is too short.
pub fn coulomb_shell_into_scratch(
    scratch: &mut EriScratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    out: &mut [f64],
) {
    let mut bra_pairs = std::mem::take(&mut scratch.bra_pairs);
    let mut ket_pairs = std::mem::take(&mut scratch.ket_pairs);
    build_pairs(&mut bra_pairs, a, b);
    build_pairs(&mut ket_pairs, c, d);
    coulomb_shell_core(scratch, a, b, c, d, &bra_pairs, &ket_pairs, out);
    scratch.bra_pairs = bra_pairs;
    scratch.ket_pairs = ket_pairs;
}

/// Like [`coulomb_shell_into_scratch`] for the complementary `erfc(ωr₁₂)/r₁₂` kernel.
#[allow(clippy::too_many_arguments)]
pub fn erfc_shell_into_scratch(
    scratch: &mut EriScratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    omega: f64,
    out: &mut [f64],
) {
    debug_assert!(
        omega.is_finite() && omega > 0.0,
        "erfc requires finite omega > 0"
    );
    let mut bra_pairs = std::mem::take(&mut scratch.bra_pairs);
    let mut ket_pairs = std::mem::take(&mut scratch.ket_pairs);
    build_pairs(&mut bra_pairs, a, b);
    build_pairs(&mut ket_pairs, c, d);
    coulomb_shell_core_kernel(
        scratch,
        a,
        b,
        c,
        d,
        &bra_pairs,
        &ket_pairs,
        Some(omega),
        out,
    );
    scratch.bra_pairs = bra_pairs;
    scratch.ket_pairs = ket_pairs;
}

/// Like [`coulomb_shell_into_scratch`] but with the bra/ket primitive-pair data
/// supplied by the caller (precomputed once per shell pair across a dense
/// build, see [`ShellPairData`]), instead of rebuilt per quartet. Bit-identical:
/// the pair values and their order are exactly what the self-building entry
/// computes — only *where* they are computed moves.
///
/// # Panics
/// Panics (in debug builds) if any `l > MAX_L` or `out` is too short.
#[allow(clippy::too_many_arguments)]
pub fn coulomb_shell_pairs_into_scratch(
    scratch: &mut EriScratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    bra_pairs: &ShellPairData,
    ket_pairs: &ShellPairData,
    out: &mut [f64],
) {
    coulomb_shell_core(scratch, a, b, c, d, &bra_pairs.pairs, &ket_pairs.pairs, out);
}

/// The quartet kernel shared by the self-building and borrowed-pairs entries:
/// fast path / VRR dispatch / HRR over caller-provided pair slices.
#[allow(clippy::too_many_arguments)]
fn coulomb_shell_core(
    scratch: &mut EriScratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    out: &mut [f64],
) {
    coulomb_shell_core_kernel(scratch, a, b, c, d, bra_pairs, ket_pairs, None, out);
}

#[allow(clippy::too_many_arguments)]
fn coulomb_shell_core_kernel(
    scratch: &mut EriScratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    erfc_omega: Option<f64>,
    out: &mut [f64],
) {
    let (la, lb, lc, ld) = (a.l, b.l, c.l, d.l);
    debug_assert!(
        la <= MAX_L && lb <= MAX_L && lc <= MAX_L && ld <= MAX_L,
        "angular momentum exceeds MAX_L"
    );
    let (na, nb, nc, nd) = (n_cart(la), n_cart(lb), n_cart(lc), n_cart(ld));
    debug_assert!(out.len() >= na * nb * nc * nd, "ERI output block too short");

    let ne = la + lb; // max bra (A-side) degree built by VRR
    let nf = lc + ld; // max ket (C-side) degree built by VRR
    let l_total = ne + nf;
    let n_e = n_addr(ne);
    let n_f = n_addr(nf);

    let EriScratch {
        levels,
        c_ef,
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        eoff,
        slab,
        big,
        ..
    } = scratch;

    if l_total == 0 {
        let two_pi_2_5 =
            2.0 * std::f64::consts::PI * std::f64::consts::PI * std::f64::consts::PI.sqrt();
        let mut acc = 0.0;
        let mut f0 = [0.0f64; 1];
        let mut f1 = [0.0f64; 1];
        for bra in bra_pairs.iter() {
            let bc = bra.c1 * bra.c2;
            let p = bra.zeta;
            if let Some(omega) = erfc_omega {
                for ket in ket_pairs.iter() {
                    let q = ket.zeta;
                    let pq = p + q;
                    let rho = p * q / pq;
                    let t = rho * dist2(bra.center, ket.center);
                    let pref = two_pi_2_5 / (p * q * pq.sqrt()) * bra.kappa * ket.kappa;
                    boys_array_erfc(0, t, rho, omega, &mut f0);
                    acc += (bc * ket.c1) * ket.c2 * (pref * f0[0]);
                }
            } else {
                let mut kets = ket_pairs.chunks_exact(2);
                for pair in kets.by_ref() {
                    let (k0, k1) = (&pair[0], &pair[1]);
                    let pq0 = p + k0.zeta;
                    let pq1 = p + k1.zeta;
                    let t0 = (p * k0.zeta / pq0) * dist2(bra.center, k0.center);
                    let t1 = (p * k1.zeta / pq1) * dist2(bra.center, k1.center);
                    let pref0 = two_pi_2_5 / (p * k0.zeta * pq0.sqrt()) * bra.kappa * k0.kappa;
                    let pref1 = two_pi_2_5 / (p * k1.zeta * pq1.sqrt()) * bra.kappa * k1.kappa;
                    boys_array2(0, t0, t1, &mut f0, &mut f1);
                    acc += (bc * k0.c1) * k0.c2 * (pref0 * f0[0]);
                    acc += (bc * k1.c1) * k1.c2 * (pref1 * f1[0]);
                }
                for ket in kets.remainder() {
                    let q = ket.zeta;
                    let pq = p + q;
                    let t = (p * q / pq) * dist2(bra.center, ket.center);
                    let pref = two_pi_2_5 / (p * q * pq.sqrt()) * bra.kappa * ket.kappa;
                    boys_array(0, t, &mut f0);
                    acc += (bc * ket.c1) * ket.c2 * (pref * f0[0]);
                }
            }
        }
        out[0] += acc;
        return;
    }

    ensure_len(c_ef, n_e * n_f);
    c_ef[..n_e * n_f].fill(0.0);

    let tri_all = cart_table();

    match (ne, nf) {
        (0, 1) => contract_class::<0, 1>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (1, 0) => contract_class::<1, 0>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (1, 1) => contract_class::<1, 1>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (0, 2) => contract_class::<0, 2>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (2, 0) => contract_class::<2, 0>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (1, 2) => contract_class::<1, 2>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (2, 1) => contract_class::<2, 1>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (2, 2) => contract_class::<2, 2>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (0, 3) => contract_class::<0, 3>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (3, 0) => contract_class::<3, 0>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (1, 3) => contract_class::<1, 3>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (3, 1) => contract_class::<3, 1>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (2, 3) => contract_class::<2, 3>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (3, 2) => contract_class::<3, 2>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (3, 3) => contract_class::<3, 3>(bra_pairs, ket_pairs, c_ef, erfc_omega),
        (0, 4) => contract_class_big::<0, 4>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (0, 5) => contract_class_big::<0, 5>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (0, 6) => contract_class_big::<0, 6>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (1, 4) => contract_class_big::<1, 4>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (1, 5) => contract_class_big::<1, 5>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (1, 6) => contract_class_big::<1, 6>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (2, 4) => contract_class_big::<2, 4>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (2, 5) => contract_class_big::<2, 5>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (2, 6) => contract_class_big::<2, 6>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (3, 4) => contract_class_big::<3, 4>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (3, 5) => contract_class_big::<3, 5>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (3, 6) => contract_class_big::<3, 6>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (4, 0) => contract_class_big::<4, 0>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (4, 1) => contract_class_big::<4, 1>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (4, 2) => contract_class_big::<4, 2>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (4, 3) => contract_class_big::<4, 3>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (4, 4) => contract_class_big::<4, 4>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (4, 5) => contract_class_big::<4, 5>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (4, 6) => contract_class_big::<4, 6>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (5, 0) => contract_class_big::<5, 0>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (5, 1) => contract_class_big::<5, 1>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (5, 2) => contract_class_big::<5, 2>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (5, 3) => contract_class_big::<5, 3>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (5, 4) => contract_class_big::<5, 4>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (5, 5) => contract_class_big::<5, 5>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (5, 6) => contract_class_big::<5, 6>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (6, 0) => contract_class_big::<6, 0>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (6, 1) => contract_class_big::<6, 1>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (6, 2) => contract_class_big::<6, 2>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (6, 3) => contract_class_big::<6, 3>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (6, 4) => contract_class_big::<6, 4>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (6, 5) => contract_class_big::<6, 5>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        (6, 6) => contract_class_big::<6, 6>(bra_pairs, ket_pairs, c_ef, big, erfc_omega),
        _ => {
            let maxlevel = rolling_offsets(ne, nf, eoff, slab);
            ensure_len(levels, 3 * maxlevel);
            #[cfg(debug_assertions)]
            levels[..3 * maxlevel].fill(f64::NAN);

            let (eoff_s, slab_s) = (&eoff[..], &slab[..]);
            for bra in bra_pairs.iter() {
                let bra_coef = bra.c1 * bra.c2;
                for ket in ket_pairs.iter() {
                    let scale = (bra_coef * ket.c1) * ket.c2;
                    vrr_primitive(
                        bra.zeta,
                        ket.zeta,
                        bra.center,
                        ket.center,
                        bra.kappa,
                        ket.kappa,
                        bra.r1,
                        ket.r1,
                        bra.inv_2zeta,
                        ket.inv_2zeta,
                        ne,
                        nf,
                        l_total,
                        n_e,
                        n_f,
                        maxlevel,
                        eoff_s,
                        slab_s,
                        tri_all,
                        levels,
                        scale,
                        erfc_omega,
                        c_ef,
                    );
                }
            }
        }
    }

    // HRR in contracted space, then scatter the block.
    let ab = sub(a.center, b.center); // A − B
    let cd = sub(c.center, d.center); // C − D
    hrr_and_scatter(
        la, lb, lc, ld, n_f, c_ef, ab, cd, out, bra, bra_prev, bra_cur, ket_prev, ket_cur, tri_all,
    );
}

/// Cartesian triples of degree 1, 2 and 3 in [`cart_components`] order, as `const`
/// tables so the monomorphized small-class VRR kernels fully unroll over them
/// (the structural walk — axes, addresses, `has2`/cross branches — then resolves
/// at compile time instead of being re-derived on every primitive quartet).
const TRI1: [[usize; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const TRI2: [[usize; 3]; 6] = [
    [2, 0, 0],
    [1, 1, 0],
    [1, 0, 1],
    [0, 2, 0],
    [0, 1, 1],
    [0, 0, 2],
];
const TRI3: [[usize; 3]; 10] = [
    [3, 0, 0],
    [2, 1, 0],
    [2, 0, 1],
    [1, 2, 0],
    [1, 1, 1],
    [1, 0, 2],
    [0, 3, 0],
    [0, 2, 1],
    [0, 1, 2],
    [0, 0, 3],
];
/// Degree-4/5/6/7 Cartesian triples in [`cart_components`] / [`addr`] order, used by
/// the extended monomorphized VRR kernel [`vrr_big`] (classes with `ne` or `nf`
/// in `4..=6`, plus the degree-seven derivative bra class). Same const-table
/// role as `TRI1..TRI3`.
const TRI4: [[usize; 3]; 15] = [
    [4, 0, 0],
    [3, 1, 0],
    [3, 0, 1],
    [2, 2, 0],
    [2, 1, 1],
    [2, 0, 2],
    [1, 3, 0],
    [1, 2, 1],
    [1, 1, 2],
    [1, 0, 3],
    [0, 4, 0],
    [0, 3, 1],
    [0, 2, 2],
    [0, 1, 3],
    [0, 0, 4],
];
const TRI5: [[usize; 3]; 21] = [
    [5, 0, 0],
    [4, 1, 0],
    [4, 0, 1],
    [3, 2, 0],
    [3, 1, 1],
    [3, 0, 2],
    [2, 3, 0],
    [2, 2, 1],
    [2, 1, 2],
    [2, 0, 3],
    [1, 4, 0],
    [1, 3, 1],
    [1, 2, 2],
    [1, 1, 3],
    [1, 0, 4],
    [0, 5, 0],
    [0, 4, 1],
    [0, 3, 2],
    [0, 2, 3],
    [0, 1, 4],
    [0, 0, 5],
];
const TRI6: [[usize; 3]; 28] = [
    [6, 0, 0],
    [5, 1, 0],
    [5, 0, 1],
    [4, 2, 0],
    [4, 1, 1],
    [4, 0, 2],
    [3, 3, 0],
    [3, 2, 1],
    [3, 1, 2],
    [3, 0, 3],
    [2, 4, 0],
    [2, 3, 1],
    [2, 2, 2],
    [2, 1, 3],
    [2, 0, 4],
    [1, 5, 0],
    [1, 4, 1],
    [1, 3, 2],
    [1, 2, 3],
    [1, 1, 4],
    [1, 0, 5],
    [0, 6, 0],
    [0, 5, 1],
    [0, 4, 2],
    [0, 3, 3],
    [0, 2, 4],
    [0, 1, 5],
    [0, 0, 6],
];
const TRI7: [[usize; 3]; 36] = [
    [7, 0, 0],
    [6, 1, 0],
    [6, 0, 1],
    [5, 2, 0],
    [5, 1, 1],
    [5, 0, 2],
    [4, 3, 0],
    [4, 2, 1],
    [4, 1, 2],
    [4, 0, 3],
    [3, 4, 0],
    [3, 3, 1],
    [3, 2, 2],
    [3, 1, 3],
    [3, 0, 4],
    [2, 5, 0],
    [2, 4, 1],
    [2, 3, 2],
    [2, 2, 3],
    [2, 1, 4],
    [2, 0, 5],
    [1, 6, 0],
    [1, 5, 1],
    [1, 4, 2],
    [1, 3, 3],
    [1, 2, 4],
    [1, 1, 5],
    [1, 0, 6],
    [0, 7, 0],
    [0, 6, 1],
    [0, 5, 2],
    [0, 4, 3],
    [0, 3, 4],
    [0, 2, 5],
    [0, 1, 6],
    [0, 0, 7],
];
/// The e-components `0..n_addr(7)` in [`addr`] order with their degree — the bra
/// index set of the monomorphized kernels. `vrr_small` (`NE ≤ 3`) reads the first
/// 20 entries (unchanged); derivative `vrr_big` (`NE ≤ 7`) can read all 120.
const E_COMP: [([usize; 3], usize); 120] = [
    ([0, 0, 0], 0),
    ([1, 0, 0], 1),
    ([0, 1, 0], 1),
    ([0, 0, 1], 1),
    ([2, 0, 0], 2),
    ([1, 1, 0], 2),
    ([1, 0, 1], 2),
    ([0, 2, 0], 2),
    ([0, 1, 1], 2),
    ([0, 0, 2], 2),
    ([3, 0, 0], 3),
    ([2, 1, 0], 3),
    ([2, 0, 1], 3),
    ([1, 2, 0], 3),
    ([1, 1, 1], 3),
    ([1, 0, 2], 3),
    ([0, 3, 0], 3),
    ([0, 2, 1], 3),
    ([0, 1, 2], 3),
    ([0, 0, 3], 3),
    ([4, 0, 0], 4),
    ([3, 1, 0], 4),
    ([3, 0, 1], 4),
    ([2, 2, 0], 4),
    ([2, 1, 1], 4),
    ([2, 0, 2], 4),
    ([1, 3, 0], 4),
    ([1, 2, 1], 4),
    ([1, 1, 2], 4),
    ([1, 0, 3], 4),
    ([0, 4, 0], 4),
    ([0, 3, 1], 4),
    ([0, 2, 2], 4),
    ([0, 1, 3], 4),
    ([0, 0, 4], 4),
    ([5, 0, 0], 5),
    ([4, 1, 0], 5),
    ([4, 0, 1], 5),
    ([3, 2, 0], 5),
    ([3, 1, 1], 5),
    ([3, 0, 2], 5),
    ([2, 3, 0], 5),
    ([2, 2, 1], 5),
    ([2, 1, 2], 5),
    ([2, 0, 3], 5),
    ([1, 4, 0], 5),
    ([1, 3, 1], 5),
    ([1, 2, 2], 5),
    ([1, 1, 3], 5),
    ([1, 0, 4], 5),
    ([0, 5, 0], 5),
    ([0, 4, 1], 5),
    ([0, 3, 2], 5),
    ([0, 2, 3], 5),
    ([0, 1, 4], 5),
    ([0, 0, 5], 5),
    ([6, 0, 0], 6),
    ([5, 1, 0], 6),
    ([5, 0, 1], 6),
    ([4, 2, 0], 6),
    ([4, 1, 1], 6),
    ([4, 0, 2], 6),
    ([3, 3, 0], 6),
    ([3, 2, 1], 6),
    ([3, 1, 2], 6),
    ([3, 0, 3], 6),
    ([2, 4, 0], 6),
    ([2, 3, 1], 6),
    ([2, 2, 2], 6),
    ([2, 1, 3], 6),
    ([2, 0, 4], 6),
    ([1, 5, 0], 6),
    ([1, 4, 1], 6),
    ([1, 3, 2], 6),
    ([1, 2, 3], 6),
    ([1, 1, 4], 6),
    ([1, 0, 5], 6),
    ([0, 6, 0], 6),
    ([0, 5, 1], 6),
    ([0, 4, 2], 6),
    ([0, 3, 3], 6),
    ([0, 2, 4], 6),
    ([0, 1, 5], 6),
    ([0, 0, 6], 6),
    ([7, 0, 0], 7),
    ([6, 1, 0], 7),
    ([6, 0, 1], 7),
    ([5, 2, 0], 7),
    ([5, 1, 1], 7),
    ([5, 0, 2], 7),
    ([4, 3, 0], 7),
    ([4, 2, 1], 7),
    ([4, 1, 2], 7),
    ([4, 0, 3], 7),
    ([3, 4, 0], 7),
    ([3, 3, 1], 7),
    ([3, 2, 2], 7),
    ([3, 1, 3], 7),
    ([3, 0, 4], 7),
    ([2, 5, 0], 7),
    ([2, 4, 1], 7),
    ([2, 3, 2], 7),
    ([2, 2, 3], 7),
    ([2, 1, 4], 7),
    ([2, 0, 5], 7),
    ([1, 6, 0], 7),
    ([1, 5, 1], 7),
    ([1, 4, 2], 7),
    ([1, 3, 3], 7),
    ([1, 2, 4], 7),
    ([1, 1, 5], 7),
    ([1, 0, 6], 7),
    ([0, 7, 0], 7),
    ([0, 6, 1], 7),
    ([0, 5, 2], 7),
    ([0, 4, 3], 7),
    ([0, 3, 4], 7),
    ([0, 2, 5], 7),
    ([0, 1, 6], 7),
    ([0, 0, 7], 7),
];

/// Per-primitive-quartet scalar header consumed by [`vrr_small`]: everything the
/// kernel needs that depends on the *pair of pairs* (not on either pair alone).
/// The expressions are the former `vrr_small` prologue, verbatim — only *where*
/// they are evaluated moves (into the strip loop of [`contract_class`]).
#[derive(Clone, Copy, Default)]
struct QuartetHeader {
    wp: [f64; 3], // W − P
    wq: [f64; 3], // W − Q
    pref: f64,
    inv_2pq: f64,
    q_over_pq: f64,
    p_over_pq: f64,
    scale: f64, // ((c_a·c_b)·c_c)·c_d
    t: f64,     // Boys argument ρ·|P−Q|²
}

/// Scalar counterpart of [`ClassAcc4`].  Value integrals keep their existing
/// single accumulator; derivative integrals additionally collect the two
/// exponent-weighted bra classes while the expensive VRR values are live.
trait ClassAcc {
    #[inline(always)]
    fn begin_quartet(&mut self, _bra: &PrimPair, _ket: &PrimPair) {}

    fn add(&mut self, bra: &PrimPair, ket: &PrimPair, index: usize, scale: f64, value: f64);

    #[inline(always)]
    fn finish_quartet(&mut self, _bra: &PrimPair, _ket: &PrimPair) {}
}

struct ValueAcc<'a> {
    values: &'a mut [f64],
}

impl ClassAcc for ValueAcc<'_> {
    #[inline(always)]
    fn add(&mut self, _bra: &PrimPair, _ket: &PrimPair, index: usize, scale: f64, value: f64) {
        self.values[index] += scale * value;
    }
}

struct IpAcc<'a> {
    values: &'a mut [f64],
    a: &'a mut [f64],
    b: &'a mut [f64],
}

impl ClassAcc for IpAcc<'_> {
    #[inline(always)]
    fn add(&mut self, bra: &PrimPair, _ket: &PrimPair, index: usize, scale: f64, value: f64) {
        let term = scale * value;
        self.values[index] += term;
        self.a[index] += 2.0 * bra.e1 * term;
        self.b[index] += 2.0 * bra.e2 * term;
    }
}

/// Density and derivative weights for every primitive pair of one generalized
/// direct-J bra shell pair.
///
/// Segmented contraction channels are summed before entering the primitive
/// recurrence. The hot accumulator therefore performs one weight-vector load
/// per centre instead of revisiting every channel for every terminal VRR value.
#[derive(Clone, Copy)]
pub(crate) struct DirectJGroupedBraWeights<'a> {
    pub nprim_b: usize,
    pub n_e: usize,
    pub a: &'a [f64],
    pub b: Option<&'a [f64]>,
}

/// Density weights for every primitive pair of one generalized direct-J ket
/// shell pair, pre-summed over segmented contraction channels.
#[derive(Clone, Copy)]
pub(crate) struct DirectJGroupedKetWeights<'a> {
    pub nprim_d: usize,
    pub values: &'a [f64],
}

struct DirectJGroupedEnergyAcc<'a> {
    n_e: usize,
    n_f: usize,
    bra: DirectJGroupedBraWeights<'a>,
    ket: DirectJGroupedKetWeights<'a>,
    ket_contracted: [f64; 120],
    out: &'a mut [[f64; 3]; 2],
}

impl ClassAcc for DirectJGroupedEnergyAcc<'_> {
    #[inline(always)]
    fn begin_quartet(&mut self, _bra: &PrimPair, _ket: &PrimPair) {
        self.ket_contracted[..self.n_e].fill(0.0);
    }

    #[inline(always)]
    fn add(&mut self, _bra: &PrimPair, ket: &PrimPair, index: usize, _scale: f64, value: f64) {
        let ae = index / self.n_f;
        let af = index - ae * self.n_f;
        let ket_pair = ket.i1 * self.ket.nprim_d + ket.i2;
        let ket_weight = self.ket.values[ket_pair * self.n_f + af];
        if ket_weight == 0.0 {
            return;
        }
        self.ket_contracted[ae] += ket_weight * value;
    }

    #[inline(always)]
    fn finish_quartet(&mut self, bra: &PrimPair, _ket: &PrimPair) {
        let bra_pair = bra.i1 * self.bra.nprim_b + bra.i2;
        let bra_offset = bra_pair * self.bra.n_e * 3;
        for ae in 0..self.n_e {
            let base = self.ket_contracted[ae];
            if base == 0.0 {
                continue;
            }
            let offset = bra_offset + ae * 3;
            for axis in 0..3 {
                self.out[0][axis] += base * self.bra.a[offset + axis];
            }
            if let Some(weights) = self.bra.b {
                for axis in 0..3 {
                    self.out[1][axis] += base * weights[offset + axis];
                }
            }
        }
    }
}

/// Ket-strip width of the strip-mined primitive loop in [`contract_class`].
const STRIP: usize = 4;

/// Contract a whole shell quartet of VRR shape `(NE, NF)` (with `NE, NF ≤ 3`)
/// into `c_ef` using the monomorphized small-class kernel [`vrr_small`].
///
/// Same bra-outer / ket-inner primitive order and the same left-to-right
/// `((c_a·c_b)·c_c)·c_d` scale as the general path, so the accumulation into
/// `c_ef` is bit-identical. The ket loop is **strip-mined**: for a strip of up
/// to [`STRIP`] ket pairs, first compute every scalar header (the serial
/// sqrt/divide chain) plus its Boys row in one lane loop, then run the VRR
/// body per lane — breaking the per-quartet header→Boys→VRR dependency chain
/// so a lane's Boys/header work overlaps another lane's VRR in the pipeline.
/// (A measured note: splitting Boys into its own third pass *regressed* —
/// the extra `t` store/reload and loop overhead cost more than the split
/// bought; the two-pass form is what wins.) Each lane's arithmetic
/// (expressions, evaluation order, accumulation order into `c_ef`) is
/// unchanged, so the result stays bit-identical.
/// The VRR working tables live here (overwritten per primitive
/// quartet in the region read, like the general path's `levels` arena) so
/// their one-time zero-init is per shell quartet, not per primitive.
fn contract_class<const NE: usize, const NF: usize>(
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    c_ef: &mut [f64],
    erfc_omega: Option<f64>,
) {
    let mut acc = ValueAcc { values: c_ef };
    contract_class_with_kernel::<NE, NF, _>(bra_pairs, ket_pairs, &mut acc, erfc_omega);
}

fn contract_ip_class<const NE: usize, const NF: usize>(
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    values: &mut [f64],
    a: &mut [f64],
    b: &mut [f64],
) {
    let mut acc = IpAcc { values, a, b };
    contract_class_with::<NE, NF, _>(bra_pairs, ket_pairs, &mut acc);
}

fn contract_class_with<const NE: usize, const NF: usize, A: ClassAcc>(
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    acc: &mut A,
) {
    contract_class_with_kernel::<NE, NF, _>(bra_pairs, ket_pairs, acc, None);
}

fn contract_class_with_kernel<const NE: usize, const NF: usize, A: ClassAcc>(
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    acc: &mut A,
    erfc_omega: Option<f64>,
) {
    let mut ea = [0.0f64; 140];
    let mut eb1 = [0.0f64; 360];
    let mut eb2 = [0.0f64; 600];
    let mut eb3 = [0.0f64; 800];
    let lt = NE + NF;
    let mut hdr = [QuartetHeader::default(); STRIP];
    let mut fm = [[0.0f64; 7]; STRIP];
    for bra in bra_pairs {
        let bra_coef = bra.c1 * bra.c2;
        let (p, pc) = (bra.zeta, bra.center);
        let mut start = 0;
        while start < ket_pairs.len() {
            let strip = &ket_pairs[start..(start + STRIP).min(ket_pairs.len())];
            let header = |h: &mut QuartetHeader, ket: &PrimPair| -> f64 {
                let (q, qc) = (ket.zeta, ket.center);
                let pq = p + q;
                let rho = p * q / pq;
                let pq_vec = sub(pc, qc);
                h.t = rho * norm2(pq_vec);
                let w = [
                    (p * pc[0] + q * qc[0]) / pq,
                    (p * pc[1] + q * qc[1]) / pq,
                    (p * pc[2] + q * qc[2]) / pq,
                ];
                h.wp = sub(w, pc);
                h.wq = sub(w, qc);
                use std::f64::consts::PI;
                h.pref = 2.0 * PI * PI * PI.sqrt() / (p * q * pq.sqrt()) * bra.kappa * ket.kappa;
                h.inv_2pq = 0.5 / pq;
                h.q_over_pq = q / pq;
                h.p_over_pq = p / pq;
                h.scale = (bra_coef * ket.c1) * ket.c2;
                rho
            };
            let len = strip.len();
            if let Some(omega) = erfc_omega {
                for k in 0..len {
                    let rho = header(&mut hdr[k], &strip[k]);
                    boys_array_erfc(lt, hdr[k].t, rho, omega, &mut fm[k][..=lt]);
                }
            } else {
                let mut k = 0;
                while k + 2 <= len {
                    header(&mut hdr[k], &strip[k]);
                    header(&mut hdr[k + 1], &strip[k + 1]);
                    let (f0, f1) = fm.split_at_mut(k + 1);
                    boys_array2(
                        lt,
                        hdr[k].t,
                        hdr[k + 1].t,
                        &mut f0[k][..=lt],
                        &mut f1[0][..=lt],
                    );
                    k += 2;
                }
                if k < len {
                    header(&mut hdr[k], &strip[k]);
                    boys_array(lt, hdr[k].t, &mut fm[k][..=lt]);
                }
            }
            // Phase 2 — VRR body per lane, fed from the precomputed header.
            for (k, ket) in strip.iter().enumerate() {
                acc.begin_quartet(bra, ket);
                vrr_small::<NE, NF, _>(
                    bra, ket, &hdr[k], &fm[k], &mut ea, &mut eb1, &mut eb2, &mut eb3, acc,
                );
                acc.finish_quartet(bra, ket);
            }
            start += STRIP;
        }
    }
}

/// One primitive quartet of the OS VRR for the small classes `NE, NF ≤ 3`,
/// monomorphized per `(NE, NF)` — a per-L-class specialized kernel expressed
/// through const generics: every loop bound, Cartesian triple, address, stride,
/// and `has2`/cross branch below is a compile-time constant in each
/// instantiation, so the emitted code is a straight unrolled FMA chain.
///
/// **Bit-identical to [`vrr_primitive`] by construction**: the same recurrence
/// expressions with the same term order and association — base
/// `pref·F_m`, raise `pa_i·s1[m] + wp_i·s1[m+1]`, then `+= coef2·(s2[m] −
/// (q/pq)·s2[m+1])`, then `+= cross·s3[m+1]` — the same m-ranges
/// (`m ≤ l_total − de − k`) for every *consumed* value, and the same
/// `c_ef[ae·n_f + af] += scale·v` extraction. Two things differ, neither of
/// which touches a kept value's arithmetic: the storage (fixed per-degree
/// tables instead of the triangle-packed rolling window), and the final
/// f-level computing only its consumed `m = 0` row (the general path also
/// fills the dead `m > 0` triangle there).
///
/// Per-degree row strides: the m-rows of `ea` hold `m ∈ 0..=lt` (`sa = lt+1`),
/// of `eb1` `m ∈ 0..=lt−1` (`s1 = lt`), of `eb2` `m ∈ 0..=lt−2`, of `eb3`
/// `m ∈ 0..=lt−3` — each level's longest row (its degree-0 e-component).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn vrr_small<const NE: usize, const NF: usize, A: ClassAcc>(
    bra: &PrimPair,
    ket: &PrimPair,
    hdr: &QuartetHeader,
    fm: &[f64; 7],
    ea: &mut [f64; 140],
    eb1: &mut [f64; 360],
    eb2: &mut [f64; 600],
    eb3: &mut [f64; 800],
    acc: &mut A,
) {
    let lt = NE + NF;
    let n_e = n_addr(NE);
    let n_f = n_addr(NF);
    // Row strides (compile-time constants per instantiation).
    let sa = lt + 1;
    let s1 = lt;
    let s2 = lt.saturating_sub(1);
    let s3 = lt.saturating_sub(2);
    let pa = bra.r1; // P − A
    let qcen = ket.r1; // Q − C
    let (inv_2p, inv_2q) = (bra.inv_2zeta, ket.inv_2zeta);

    // Scalar header + Boys row: precomputed by `contract_class` (phases 1–2).
    let QuartetHeader {
        wp,
        wq,
        pref,
        inv_2pq,
        q_over_pq,
        p_over_pq,
        scale,
        t: _,
    } = *hdr;
    for m in 0..=lt {
        ea[m] = pref * fm[m];
    }

    // Phase A — bra ladder: [e0|00]^(m), e-degrees 1..=NE, m ≤ lt − de.
    if NE >= 1 {
        for (iw, te) in TRI1.iter().enumerate() {
            let i = lower_axis(*te);
            // Source is [0,0,0] at addr 0; no has2 term at degree 1.
            for m in 0..=(lt - 1) {
                ea[(1 + iw) * sa + m] = pa[i] * ea[m] + wp[i] * ea[m + 1];
            }
        }
    }
    if NE >= 2 {
        for (iw, te) in TRI2.iter().enumerate() {
            let i = lower_axis(*te);
            let s1a = addr(dec(*te, i));
            let has2 = te[i] >= 2;
            let coef2 = ((te[i] - 1) as f64) * inv_2p;
            let s2a = if has2 { addr(dec(dec(*te, i), i)) } else { 0 };
            for m in 0..=(lt - 2) {
                let mut v = pa[i] * ea[s1a * sa + m] + wp[i] * ea[s1a * sa + m + 1];
                if has2 {
                    v += coef2 * (ea[s2a * sa + m] - q_over_pq * ea[s2a * sa + m + 1]);
                }
                ea[(4 + iw) * sa + m] = v;
            }
        }
    }
    if NE >= 3 {
        for (iw, te) in TRI3.iter().enumerate() {
            let i = lower_axis(*te);
            let s1a = addr(dec(*te, i));
            let has2 = te[i] >= 2;
            let coef2 = ((te[i] - 1) as f64) * inv_2p;
            let s2a = if has2 { addr(dec(dec(*te, i), i)) } else { 0 };
            for m in 0..=(lt - 3) {
                let mut v = pa[i] * ea[s1a * sa + m] + wp[i] * ea[s1a * sa + m + 1];
                if has2 {
                    v += coef2 * (ea[s2a * sa + m] - q_over_pq * ea[s2a * sa + m + 1]);
                }
                ea[(10 + iw) * sa + m] = v;
            }
        }
    }
    // Extract f-degree 0: contract m = 0 of every e-component.
    for ae in 0..n_e {
        acc.add(bra, ket, ae * n_f, scale, ea[ae * sa]);
    }

    // Phase B — ket raise, f-degree k: backward liveness gives every f-level-k
    // row a needed m-range of `m ≤ NF − k`, independent of the e-degree: the
    // final level (k = NF) only feeds the m = 0 extraction, and each level
    // below it is read at m, m+1 by the next level's raise (its cross and the
    // k+2 has2 reach no further). The general path's full triangle
    // (`m ≤ lt − de − k`) computes `NE − de` dead values per row beyond that;
    // skipping them removes whole computations and leaves every kept value
    // bit-identical. Phase A has no such slack — its
    // liveness works out to exactly the `lt − de` triangle it computes.
    if NF >= 1 {
        for (fw, tf) in TRI1.iter().enumerate() {
            let j = lower_axis(*tf);
            // Source f-component is [0,0,0] (level 0 = the phase-A table).
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = te[j] as f64 * inv_2pq;
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                let mtop = NF - 1;
                for m in 0..=mtop {
                    let mut v = qcen[j] * ea[ae * sa + m] + wq[j] * ea[ae * sa + m + 1];
                    if has_cross {
                        v += cross_coef * ea[cs * sa + m + 1];
                    }
                    eb1[(ae * 3 + fw) * s1 + m] = v;
                }
            }
        }
        for ae in 0..n_e {
            for fw in 0..3 {
                acc.add(bra, ket, ae * n_f + 1 + fw, scale, eb1[(ae * 3 + fw) * s1]);
            }
        }
    }

    // Phase B — ket raise, f-degree 2: m ≤ NF − 2 (liveness bound, see above).
    if NF >= 2 {
        for (fw, tf) in TRI2.iter().enumerate() {
            let j = lower_axis(*tf);
            let f1 = dec(*tf, j);
            let lf1 = cart_index(f1); // f-component index in the degree-1 level
            let has2 = tf[j] >= 2; // its k−2 source is then [0,0,0] (phase A)
            let coef2 = ((tf[j] - 1) as f64) * inv_2q;
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = te[j] as f64 * inv_2pq;
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                let mtop = NF - 2;
                for m in 0..=mtop {
                    let mut v = qcen[j] * eb1[(ae * 3 + lf1) * s1 + m]
                        + wq[j] * eb1[(ae * 3 + lf1) * s1 + m + 1];
                    if has2 {
                        v += coef2 * (ea[ae * sa + m] - p_over_pq * ea[ae * sa + m + 1]);
                    }
                    if has_cross {
                        v += cross_coef * eb1[(cs * 3 + lf1) * s1 + m + 1];
                    }
                    eb2[(ae * 6 + fw) * s2 + m] = v;
                }
            }
        }
        for ae in 0..n_e {
            for fw in 0..6 {
                acc.add(bra, ket, ae * n_f + 4 + fw, scale, eb2[(ae * 6 + fw) * s2]);
            }
        }
    }

    // Phase B — ket raise, f-degree 3: always the final f-level (NF ≤ 3), so
    // only m = 0 is computed (same dead-row trim as above).
    if NF >= 3 {
        for (fw, tf) in TRI3.iter().enumerate() {
            let j = lower_axis(*tf);
            let f1 = dec(*tf, j);
            let lf1 = cart_index(f1); // f-component index in the degree-2 level
            let has2 = tf[j] >= 2; // its k−2 source is f1 lowered again (degree 1)
            let coef2 = ((tf[j] - 1) as f64) * inv_2q;
            let lf2 = if has2 { cart_index(dec(f1, j)) } else { 0 };
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = te[j] as f64 * inv_2pq;
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                let mtop = 0; // final level: m = 0 only
                for m in 0..=mtop {
                    let mut v = qcen[j] * eb2[(ae * 6 + lf1) * s2 + m]
                        + wq[j] * eb2[(ae * 6 + lf1) * s2 + m + 1];
                    if has2 {
                        v += coef2
                            * (eb1[(ae * 3 + lf2) * s1 + m]
                                - p_over_pq * eb1[(ae * 3 + lf2) * s1 + m + 1]);
                    }
                    if has_cross {
                        v += cross_coef * eb2[(cs * 6 + lf1) * s2 + m + 1];
                    }
                    eb3[(ae * 10 + fw) * s3 + m] = v;
                }
            }
        }
        for ae in 0..n_e {
            for fw in 0..10 {
                acc.add(
                    bra,
                    ket,
                    ae * n_f + 10 + fw,
                    scale,
                    eb3[(ae * 10 + fw) * s3],
                );
            }
        }
    }
}
/// Per-degree byte-budget of the [`vrr_big`] arena buffer for VRR shape
/// `(NE, NF)`: `sizes[0]` is the bra e-table, `sizes[k]` (`1 ≤ k ≤ NF`) the
/// `f`-degree-`k` ket level, the rest `0`. Returns `(sizes, total)`. Pure
/// function of the const generics, so every value folds at compile time.
#[inline(always)]
fn big_sizes<const NE: usize, const NF: usize>() -> ([usize; 7], usize) {
    const NCART: [usize; 7] = [1, 3, 6, 10, 15, 21, 28];
    let lt = NE + NF;
    let n_e = n_addr(NE);
    let mut sizes = [0usize; 7];
    sizes[0] = n_e * (lt + 1); // e-table: addr(e) ∈ 0..n_e, stride lt+1
    let mut total = sizes[0];
    let mut k = 1;
    while k <= NF {
        let sk = lt - k + 1; // f-level k row length (m ∈ 0..=lt−k)
        sizes[k] = n_e * NCART[k] * sk;
        total += sizes[k];
        k += 1;
    }
    (sizes, total)
}

/// Heap-and-stack working-set allowance for the fused four-lane RI-J
/// derivative contraction at one angular-momentum envelope.
///
/// This is a planning bound, not an allocation request. It covers the
/// coefficient-contracted derivative classes, the four-wide extended VRR
/// arena, shifted bra-HRR buffers, primitive-pair storage, Cartesian-triple
/// tables, and the fixed small-class stack kernel.
/// Callers add their density tile and atom-force accumulator.
pub(crate) fn int3c2e_ip_batch4_contract6_scratch_bytes_upper_bound(
    max_main_l: usize,
    max_aux_l: usize,
    max_bra_primitive_pairs: usize,
) -> usize {
    const FALLBACK_BYTES: usize = 64 * 1024 * 1024;
    const SMALL_CLASS_STACK_BYTES: usize = (140 + 360 + 600 + 800) * size_of::<V4>();

    let ne = max_main_l.saturating_mul(2).saturating_add(1);
    let nf = max_aux_l;
    if ne > 7 || nf > 6 {
        // The generic materialized derivative fallback owns shifted Cartesian
        // blocks and engine scratch outside `EriBatch4Scratch`. Keep such
        // uncommon high-L plans serial under the default 16 MB grant until
        // their recurrence storage has a similarly exact class bound.
        return FALLBACK_BYTES;
    }

    let n_e = n_addr(ne);
    let class_values = 12usize.saturating_mul(n_e);

    let mut big4_values = 0usize;
    if ne >= 4 || nf >= 4 {
        let lt = ne + nf;
        big4_values = n_e.saturating_mul(lt + 1);
        for degree in 1..=nf {
            big4_values = big4_values.saturating_add(
                n_e.saturating_mul(n_cart(degree))
                    .saturating_mul(lt - degree + 1),
            );
        }
    }

    let raised_values = n_cart(max_main_l.saturating_add(1)).saturating_mul(n_cart(max_main_l));
    let lowered_values = max_main_l
        .checked_sub(1)
        .map_or(0, |l| n_cart(l).saturating_mul(n_cart(max_main_l)));

    // `hrr_and_scatter` is called for A±1 and B±1 with a unit spectator ket.
    // The largest shifted pair is bounded by `(L+1,L)`.
    let shifted_ne = max_main_l.saturating_mul(2).saturating_add(1);
    let hrr_bra_values = raised_values;
    let hrr_layer_values = n_cart(max_main_l).saturating_mul(n_addr(shifted_ne));
    let hrr_values = hrr_bra_values
        .saturating_add(2usize.saturating_mul(hrr_layer_values))
        .saturating_add(2);

    let triple_values = n_addr(2 * MAX_L);
    let primitive_pair_bytes = max_bra_primitive_pairs.saturating_mul(size_of::<PrimPair>());
    let scalar_bytes = class_values
        .saturating_add(raised_values)
        .saturating_add(lowered_values)
        .saturating_add(hrr_values)
        .saturating_mul(size_of::<f64>())
        .saturating_add(big4_values.saturating_mul(size_of::<V4>()))
        .saturating_add(triple_values.saturating_mul(size_of::<[usize; 3]>()))
        .saturating_add(primitive_pair_bytes);

    scalar_bytes.saturating_add(SMALL_CLASS_STACK_BYTES)
}

mod big_scalar;

use big_scalar::{contract_class_big, contract_class_big_with, contract_ip_class_big};

#[allow(clippy::too_many_arguments)]
fn contract_ip_classes(
    ne: usize,
    nf: usize,
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    values: &mut [f64],
    a: &mut [f64],
    b: &mut [f64],
    big: &mut Vec<f64>,
) -> bool {
    macro_rules! small {
        ($ne:literal, $nf:literal) => {
            contract_ip_class::<$ne, $nf>(bra_pairs, ket_pairs, values, a, b)
        };
    }
    macro_rules! large {
        ($ne:literal, $nf:literal) => {
            contract_ip_class_big::<$ne, $nf>(bra_pairs, ket_pairs, values, a, b, big)
        };
    }
    macro_rules! row_small {
        ($ne:literal) => {
            match nf {
                0 => small!($ne, 0),
                1 => small!($ne, 1),
                2 => small!($ne, 2),
                3 => small!($ne, 3),
                4 => large!($ne, 4),
                5 => large!($ne, 5),
                6 => large!($ne, 6),
                _ => return false,
            }
        };
    }
    macro_rules! row_big {
        ($ne:literal) => {
            match nf {
                0 => large!($ne, 0),
                1 => large!($ne, 1),
                2 => large!($ne, 2),
                3 => large!($ne, 3),
                4 => large!($ne, 4),
                5 => large!($ne, 5),
                6 => large!($ne, 6),
                _ => return false,
            }
        };
    }
    match ne {
        1 => row_small!(1),
        2 => row_small!(2),
        3 => row_small!(3),
        4 => row_big!(4),
        5 => row_big!(5),
        6 => row_big!(6),
        7 => row_big!(7),
        _ => return false,
    }
    true
}

fn contract_grouped_energy_classes(
    ne: usize,
    nf: usize,
    bra_pairs: &[PrimPair],
    ket_pairs: &[PrimPair],
    acc: &mut DirectJGroupedEnergyAcc<'_>,
    big: &mut Vec<f64>,
) -> bool {
    macro_rules! small {
        ($ne:literal, $nf:literal) => {
            contract_class_with::<$ne, $nf, _>(bra_pairs, ket_pairs, acc)
        };
    }
    macro_rules! large {
        ($ne:literal, $nf:literal) => {
            contract_class_big_with::<$ne, $nf, _>(bra_pairs, ket_pairs, acc, big)
        };
    }
    macro_rules! row_small {
        ($ne:literal) => {
            match nf {
                0 => small!($ne, 0),
                1 => small!($ne, 1),
                2 => small!($ne, 2),
                3 => small!($ne, 3),
                4 => large!($ne, 4),
                5 => large!($ne, 5),
                6 => large!($ne, 6),
                _ => return false,
            }
        };
    }
    macro_rules! row_big {
        ($ne:literal) => {
            match nf {
                0 => large!($ne, 0),
                1 => large!($ne, 1),
                2 => large!($ne, 2),
                3 => large!($ne, 3),
                4 => large!($ne, 4),
                5 => large!($ne, 5),
                6 => large!($ne, 6),
                _ => return false,
            }
        };
    }
    match ne {
        1 => row_small!(1),
        2 => row_small!(2),
        3 => row_small!(3),
        4 => row_big!(4),
        5 => row_big!(5),
        6 => row_big!(6),
        7 => row_big!(7),
        _ => return false,
    }
    true
}

/// Contract a group of segmented contractions that share shell centers,
/// angular momenta, and primitive exponents with one primitive VRR.
///
/// This is PySCF's general-contraction optimization applied locally to the
/// scalar direct-J gradient. The caller keeps AO ordering segmented; only the
/// integral evaluation is grouped. Ket density and both bra-center derivatives
/// are fully contracted during recurrence extraction, so no four-index tensor
/// is built.
#[allow(clippy::too_many_arguments)]
pub(crate) fn int2e_ip_group_contract_energy_into_scratch(
    scratch: &mut EriScratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    bra_pairs: &ShellPairData,
    ket_pairs: &ShellPairData,
    bra: DirectJGroupedBraWeights<'_>,
    ket: DirectJGroupedKetWeights<'_>,
    out: &mut [[f64; 3]; 2],
) -> bool {
    let ne = a.l + b.l + 1;
    let nf = c.l + d.l;
    let n_e = n_addr(ne);
    let n_f = n_addr(nf);
    if ne > 7
        || nf > 6
        || bra.nprim_b != b.exps.len()
        || ket.nprim_d != d.exps.len()
        || bra.n_e != n_e
        || bra.a.len() != a.exps.len() * b.exps.len() * n_e * 3
        || bra
            .b
            .is_some_and(|weights| weights.len() != a.exps.len() * b.exps.len() * n_e * 3)
        || ket.values.len() != c.exps.len() * d.exps.len() * n_f
    {
        return false;
    }
    *out = [[0.0; 3]; 2];
    let mut acc = DirectJGroupedEnergyAcc {
        n_e,
        n_f,
        bra,
        ket,
        ket_contracted: [0.0; 120],
        out,
    };
    contract_grouped_energy_classes(
        ne,
        nf,
        &bra_pairs.pairs,
        &ket_pairs.pairs,
        &mut acc,
        &mut scratch.big,
    )
}

/// High-L fallback for [`int2e_ip_ab_pairs_into_scratch`].
///
/// The fused IP kernel is monomorphized through `ne <= 7` and `nf <= 6`.
/// Quartets above that envelope, including def2-QZVP `g` shells, reuse the
/// value-engine shifted-shell path that already evaluates those classes.
fn int2e_ip_ab_pairs_shifted_into_scratch(
    scratch: &mut EriScratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    out_a: &mut [f64],
    out_b: &mut [f64],
) -> bool {
    if a.l + 1 > MAX_L || b.l + 1 > MAX_L {
        return false;
    }
    let (na, nb, nc, nd) = (n_cart(a.l), n_cart(b.l), n_cart(c.l), n_cart(d.l));
    let nblock = na * nb * nc * nd;
    if out_a.len() < 3 * nblock || out_b.len() < 3 * nblock {
        return false;
    }
    out_a[..3 * nblock].fill(0.0);
    out_b[..3 * nblock].fill(0.0);

    let mut raised = std::mem::take(&mut scratch.raised);
    let mut lowered = std::mem::take(&mut scratch.lowered);

    let raised_a_coeffs: Vec<f64> = a
        .exps
        .iter()
        .zip(a.coeffs.iter())
        .map(|(exp, coeff)| 2.0 * *exp * *coeff)
        .collect();
    let raised_a = ShellRef {
        center: a.center,
        l: a.l + 1,
        exps: a.exps,
        coeffs: &raised_a_coeffs,
    };
    let raised_a_len = n_cart(a.l + 1) * nb * nc * nd;
    ensure_len(&mut raised, raised_a_len);
    raised[..raised_a_len].fill(0.0);
    coulomb_shell_into_scratch(scratch, raised_a, b, c, d, &mut raised[..raised_a_len]);

    let lowered_a_len = if a.l > 0 {
        let len = n_cart(a.l - 1) * nb * nc * nd;
        ensure_len(&mut lowered, len);
        lowered[..len].fill(0.0);
        let lowered_a = ShellRef {
            center: a.center,
            l: a.l - 1,
            exps: a.exps,
            coeffs: a.coeffs,
        };
        coulomb_shell_into_scratch(scratch, lowered_a, b, c, d, &mut lowered[..len]);
        Some(len)
    } else {
        None
    };
    for axis in 0..3 {
        accumulate_center_derivative(
            AxisDeriv {
                l: a.l,
                cart_axis: axis,
                outer: 1,
                inner: nb * nc * nd,
            },
            1.0,
            &raised[..raised_a_len],
            lowered_a_len.map(|len| &lowered[..len]),
            &mut out_a[axis * nblock..(axis + 1) * nblock],
        );
    }

    let raised_b_coeffs: Vec<f64> = b
        .exps
        .iter()
        .zip(b.coeffs.iter())
        .map(|(exp, coeff)| 2.0 * *exp * *coeff)
        .collect();
    let raised_b = ShellRef {
        center: b.center,
        l: b.l + 1,
        exps: b.exps,
        coeffs: &raised_b_coeffs,
    };
    let raised_b_len = na * n_cart(b.l + 1) * nc * nd;
    ensure_len(&mut raised, raised_b_len);
    raised[..raised_b_len].fill(0.0);
    coulomb_shell_into_scratch(scratch, a, raised_b, c, d, &mut raised[..raised_b_len]);

    let lowered_b_len = if b.l > 0 {
        let len = na * n_cart(b.l - 1) * nc * nd;
        ensure_len(&mut lowered, len);
        lowered[..len].fill(0.0);
        let lowered_b = ShellRef {
            center: b.center,
            l: b.l - 1,
            exps: b.exps,
            coeffs: b.coeffs,
        };
        coulomb_shell_into_scratch(scratch, a, lowered_b, c, d, &mut lowered[..len]);
        Some(len)
    } else {
        None
    };
    for axis in 0..3 {
        accumulate_center_derivative(
            AxisDeriv {
                l: b.l,
                cart_axis: axis,
                outer: na,
                inner: nc * nd,
            },
            1.0,
            &raised[..raised_b_len],
            lowered_b_len.map(|len| &lowered[..len]),
            &mut out_b[axis * nblock..(axis + 1) * nblock],
        );
    }

    scratch.raised = raised;
    scratch.lowered = lowered;
    true
}

/// Evaluate derivatives on both bra centers of one four-center shell quartet
/// with one maximum-angular-momentum OS/HGP recurrence.
///
/// The primitive recurrence fills the ordinary, `2α_A`, and `2α_B` contracted
/// classes together.  Raised/lowered HRR extraction is then inexpensive and
/// produces component-major `[3, na, nb, nc, nd]` blocks.  This is the
/// four-center counterpart of the fused RI-J `int3c2e_ip1` kernel below.
#[allow(clippy::too_many_arguments)]
pub(crate) fn int2e_ip_ab_pairs_into_scratch(
    scratch: &mut EriScratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    c: ShellRef<'_>,
    d: ShellRef<'_>,
    bra_pairs: &ShellPairData,
    ket_pairs: &ShellPairData,
    out_a: &mut [f64],
    out_b: &mut [f64],
) -> bool {
    let ne = a.l + b.l + 1;
    let nf = c.l + d.l;
    let n_e = n_addr(ne);
    let n_f = n_addr(nf);
    let (na, nb, nc, nd) = (n_cart(a.l), n_cart(b.l), n_cart(c.l), n_cart(d.l));
    let nblock = na * nb * nc * nd;
    if out_a.len() < 3 * nblock || out_b.len() < 3 * nblock {
        return false;
    }
    // The fused IP monomorphization is TZ-shaped (`ne <= 7`, `nf <= 6`).
    // def2-QZVP g shells need `ne = 9` / `nf = 8`. Use the value-engine
    // shifted-L path that already evaluates those quartets in SCF.
    if ne > 7 || nf > 6 {
        return int2e_ip_ab_pairs_shifted_into_scratch(scratch, a, b, c, d, out_a, out_b);
    }

    let EriScratch {
        c_ef,
        ip_a,
        ip_b,
        big,
        raised,
        lowered,
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        ..
    } = scratch;
    let class_len = n_e * n_f;
    ensure_len(c_ef, class_len);
    ensure_len(ip_a, class_len);
    ensure_len(ip_b, class_len);
    c_ef[..class_len].fill(0.0);
    ip_a[..class_len].fill(0.0);
    ip_b[..class_len].fill(0.0);
    if !contract_ip_classes(
        ne,
        nf,
        &bra_pairs.pairs,
        &ket_pairs.pairs,
        &mut c_ef[..class_len],
        &mut ip_a[..class_len],
        &mut ip_b[..class_len],
        big,
    ) {
        return false;
    }

    let tri_all = cart_table();
    let ab = sub(a.center, b.center);
    let cd = sub(c.center, d.center);
    out_a[..3 * nblock].fill(0.0);
    out_b[..3 * nblock].fill(0.0);

    let raised_a_len = n_cart(a.l + 1) * nb * nc * nd;
    ensure_len(raised, raised_a_len);
    raised[..raised_a_len].fill(0.0);
    hrr_and_scatter(
        a.l + 1,
        b.l,
        c.l,
        d.l,
        n_f,
        &ip_a[..class_len],
        ab,
        cd,
        &mut raised[..raised_a_len],
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        tri_all,
    );
    let lowered_a_len = if a.l > 0 {
        let len = n_cart(a.l - 1) * nb * nc * nd;
        ensure_len(lowered, len);
        lowered[..len].fill(0.0);
        hrr_and_scatter(
            a.l - 1,
            b.l,
            c.l,
            d.l,
            n_f,
            &c_ef[..class_len],
            ab,
            cd,
            &mut lowered[..len],
            bra,
            bra_prev,
            bra_cur,
            ket_prev,
            ket_cur,
            tri_all,
        );
        Some(len)
    } else {
        None
    };
    for axis in 0..3 {
        accumulate_center_derivative(
            AxisDeriv {
                l: a.l,
                cart_axis: axis,
                outer: 1,
                inner: nb * nc * nd,
            },
            1.0,
            &raised[..raised_a_len],
            lowered_a_len.map(|len| &lowered[..len]),
            &mut out_a[axis * nblock..(axis + 1) * nblock],
        );
    }

    let raised_b_len = na * n_cart(b.l + 1) * nc * nd;
    ensure_len(raised, raised_b_len);
    raised[..raised_b_len].fill(0.0);
    hrr_and_scatter(
        a.l,
        b.l + 1,
        c.l,
        d.l,
        n_f,
        &ip_b[..class_len],
        ab,
        cd,
        &mut raised[..raised_b_len],
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        tri_all,
    );
    let lowered_b_len = if b.l > 0 {
        let len = na * n_cart(b.l - 1) * nc * nd;
        ensure_len(lowered, len);
        lowered[..len].fill(0.0);
        hrr_and_scatter(
            a.l,
            b.l - 1,
            c.l,
            d.l,
            n_f,
            &c_ef[..class_len],
            ab,
            cd,
            &mut lowered[..len],
            bra,
            bra_prev,
            bra_cur,
            ket_prev,
            ket_cur,
            tri_all,
        );
        Some(len)
    } else {
        None
    };
    for axis in 0..3 {
        accumulate_center_derivative(
            AxisDeriv {
                l: b.l,
                cart_axis: axis,
                outer: na,
                inner: nc * nd,
            },
            1.0,
            &raised[..raised_b_len],
            lowered_b_len.map(|len| &lowered[..len]),
            &mut out_b[axis * nblock..(axis + 1) * nblock],
        );
    }
    true
}

// --- 4-lane batch across shell quartets (libint2-style class vectorization) ---

/// Four-wide value: one shell quartet per lane. All lane arithmetic below is
/// elementwise, so each quartet's numbers never mix across lanes — the batch
/// path is bit-identical to four scalar evaluations by construction.
type V4 = [f64; 4];

#[inline(always)]
fn v4_mul(a: V4, b: V4) -> V4 {
    use std::simd::Simd;
    (Simd::from_array(a) * Simd::from_array(b)).to_array()
}

#[inline(always)]
fn v4_add(a: V4, b: V4) -> V4 {
    use std::simd::Simd;
    (Simd::from_array(a) + Simd::from_array(b)).to_array()
}

#[inline(always)]
fn v4_sub(a: V4, b: V4) -> V4 {
    use std::simd::Simd;
    (Simd::from_array(a) - Simd::from_array(b)).to_array()
}

#[inline(always)]
fn v4_scale(s: f64, a: V4) -> V4 {
    use std::simd::Simd;
    (Simd::splat(s) * Simd::from_array(a)).to_array()
}

/// Grow a [`V4`] arena to at least `n` lanes-of-four (the [`vrr_big4`] tables).
fn ensure_len_v4(v: &mut Vec<V4>, n: usize) {
    if v.len() < n {
        v.resize(n, [0.0; 4]);
    }
}

/// Lane-major [`QuartetHeader`] for the 4-quartet batch kernel: the same scalar
/// header fields, one lane per quartet. Each lane is filled by the exact
/// expression sequence of the scalar header (see [`contract_class`]).
#[derive(Clone, Copy, Default)]
struct QuartetHeader4 {
    wp: [V4; 3],
    wq: [V4; 3],
    pref: V4,
    inv_2pq: V4,
    q_over_pq: V4,
    p_over_pq: V4,
    scale: V4,
    t: V4,
}

/// Contract one VRR value into one or more early-contracted class tables.
/// The derivative implementation keeps the expensive recurrence shared and
/// only changes this cheap extraction step, matching libcint's generated
/// `int3c2e_ip1` kernel.
trait ClassAcc4 {
    /// Streamed value contractions consume only the exact auxiliary degree;
    /// materialized value/derivative classes consume every cumulative address.
    const FINAL_DEGREE_ONLY: bool;

    fn add(&mut self, bras: [&PrimPair; 4], ae: usize, af: usize, n_f: usize, scale: V4, value: V4);

    /// Add one component of the exact auxiliary shell degree.
    ///
    /// Streamed consumers override this to receive the within-shell component
    /// directly, avoiding cumulative-address filtering in generated terminal
    /// kernels. Materializing consumers retain the ordinary address API.
    #[inline(always)]
    fn add_final(
        &mut self,
        bras: [&PrimPair; 4],
        ae: usize,
        f_base: usize,
        auxiliary: usize,
        n_f: usize,
        scale: V4,
        value: V4,
    ) {
        self.add(bras, ae, f_base + auxiliary, n_f, scale, value);
    }
}

struct ValueAcc4<'a, 'b> {
    values: &'a mut [&'b mut [f64]; 4],
}

impl ClassAcc4 for ValueAcc4<'_, '_> {
    const FINAL_DEGREE_ONLY: bool = false;

    #[inline(always)]
    fn add(
        &mut self,
        _bras: [&PrimPair; 4],
        ae: usize,
        af: usize,
        n_f: usize,
        scale: V4,
        value: V4,
    ) {
        let index = ae * n_f + af;
        for lane in 0..4 {
            self.values[lane][index] += scale[lane] * value[lane];
        }
    }
}

/// A three-center value block reads only the exact auxiliary degree after
/// bra HRR. Lower-degree VRR intermediates remain available to the recurrence;
/// their contracted accumulators are never consumed by a ket with l = 0.
struct FinalValueAcc4<'a, 'b> {
    values: &'a mut [&'b mut [f64]; 4],
}

impl ClassAcc4 for FinalValueAcc4<'_, '_> {
    const FINAL_DEGREE_ONLY: bool = true;

    #[inline(always)]
    fn add(
        &mut self,
        _bras: [&PrimPair; 4],
        ae: usize,
        af: usize,
        n_f: usize,
        scale: V4,
        value: V4,
    ) {
        let index = ae * n_f + af;
        for lane in 0..4 {
            self.values[lane][index] += scale[lane] * value[lane];
        }
    }
}

struct IpAcc4<'a, 'b> {
    values: &'a mut [&'b mut [f64]; 4],
    a: &'a mut [&'b mut [f64]; 4],
    b: &'a mut [&'b mut [f64]; 4],
}

impl ClassAcc4 for IpAcc4<'_, '_> {
    const FINAL_DEGREE_ONLY: bool = false;

    #[inline(always)]
    fn add(
        &mut self,
        bras: [&PrimPair; 4],
        ae: usize,
        af: usize,
        n_f: usize,
        scale: V4,
        value: V4,
    ) {
        let index = ae * n_f + af;
        for lane in 0..4 {
            let term = scale[lane] * value[lane];
            self.values[lane][index] += term;
            self.a[lane][index] += 2.0 * bras[lane].e1 * term;
            self.b[lane][index] += 2.0 * bras[lane].e2 * term;
        }
    }
}

/// Exact-degree derivative sink for the RI-J gradient contraction.
///
/// The sink applies auxiliary coefficients during VRR extraction. It retains
/// three cumulative bra vectors per lane instead of three full class tables.
struct IpAuxiliaryContractAcc4<'a, 'b> {
    values: &'a mut [Vec<f64>; 4],
    a: &'a mut [Vec<f64>; 4],
    b: &'a mut [Vec<f64>; 4],
    coefficients: [&'b [f64]; 4],
    /// Per lane: ordinary class, A derivative class, B derivative class.
    needs: [[bool; 3]; 4],
    n_e: usize,
    nc: usize,
    active_lanes: usize,
}

impl IpAuxiliaryContractAcc4<'_, '_> {
    #[inline(always)]
    fn add_auxiliary(
        &mut self,
        bras: [&PrimPair; 4],
        ae: usize,
        auxiliary: usize,
        scale: V4,
        value: V4,
    ) {
        debug_assert!(ae < self.n_e);
        debug_assert!(auxiliary < self.nc);
        for lane in 0..self.active_lanes {
            if !self.needs[lane].iter().any(|&needed| needed) {
                continue;
            }
            let term = scale[lane] * value[lane] * self.coefficients[lane][auxiliary];
            if self.needs[lane][0] {
                self.values[lane][ae] += term;
            }
            if self.needs[lane][1] {
                self.a[lane][ae] += 2.0 * bras[lane].e1 * term;
            }
            if self.needs[lane][2] {
                self.b[lane][ae] += 2.0 * bras[lane].e2 * term;
            }
        }
    }
}

impl ClassAcc4 for IpAuxiliaryContractAcc4<'_, '_> {
    const FINAL_DEGREE_ONLY: bool = true;

    #[inline(always)]
    fn add(
        &mut self,
        bras: [&PrimPair; 4],
        ae: usize,
        af: usize,
        n_f: usize,
        scale: V4,
        value: V4,
    ) {
        let f_base = n_f - self.nc;
        if af < f_base || af >= f_base + self.nc {
            return;
        }
        self.add_auxiliary(bras, ae, af - f_base, scale, value);
    }

    #[inline(always)]
    fn add_final(
        &mut self,
        bras: [&PrimPair; 4],
        ae: usize,
        _f_base: usize,
        auxiliary: usize,
        _n_f: usize,
        scale: V4,
        value: V4,
    ) {
        self.add_auxiliary(bras, ae, auxiliary, scale, value);
    }
}

/// Pass-1 consumer for PySCF `df.df_jk.get_j`.
///
/// `weights[e,set]` is the packed-density tile after applying the transpose of
/// the bra HRR.  Exact-degree auxiliary values can therefore be accumulated
/// directly as each primitive VRR value emerges, without storing `[e,f]` or
/// materializing `(a,b,f)`:
///
/// `rhs[f,set] += value[e,f] * weights[e,set]`.
struct DensityContractAcc4<'a, 'b, 'c> {
    values: &'a mut [&'b mut [f64]; 4],
    weights: &'c [f64],
    n_e: usize,
    f_base: usize,
    nc: usize,
    nset: usize,
    active_lanes: usize,
}

impl DensityContractAcc4<'_, '_, '_> {
    #[inline(always)]
    fn add_auxiliary(&mut self, ae: usize, auxiliary: usize, scale: V4, value: V4) {
        debug_assert!(ae < self.n_e);
        debug_assert!(auxiliary < self.nc);
        if self.nset == 1 {
            let weight = self.weights[ae];
            if self.active_lanes == 4 {
                self.values[0][auxiliary] += scale[0] * value[0] * weight;
                self.values[1][auxiliary] += scale[1] * value[1] * weight;
                self.values[2][auxiliary] += scale[2] * value[2] * weight;
                self.values[3][auxiliary] += scale[3] * value[3] * weight;
                return;
            }
            for lane in 0..self.active_lanes {
                self.values[lane][auxiliary] += scale[lane] * value[lane] * weight;
            }
            return;
        }
        let weight = &self.weights[ae * self.nset..(ae + 1) * self.nset];
        for lane in 0..self.active_lanes {
            let integral = scale[lane] * value[lane];
            let target = &mut self.values[lane][auxiliary * self.nset..(auxiliary + 1) * self.nset];
            for set in 0..self.nset {
                target[set] += integral * weight[set];
            }
        }
    }
}

impl ClassAcc4 for DensityContractAcc4<'_, '_, '_> {
    const FINAL_DEGREE_ONLY: bool = true;

    #[inline(always)]
    fn add(
        &mut self,
        _bras: [&PrimPair; 4],
        ae: usize,
        af: usize,
        _n_f: usize,
        scale: V4,
        value: V4,
    ) {
        if af < self.f_base || af >= self.f_base + self.nc {
            return;
        }
        self.add_auxiliary(ae, af - self.f_base, scale, value);
    }

    #[inline(always)]
    fn add_final(
        &mut self,
        _bras: [&PrimPair; 4],
        ae: usize,
        _f_base: usize,
        auxiliary: usize,
        _n_f: usize,
        scale: V4,
        value: V4,
    ) {
        self.add_auxiliary(ae, auxiliary, scale, value);
    }
}

/// Pass-1 sink for one general-contraction *run*: one VRR sweep serves every
/// contraction column of the varying (column) shell.
///
/// The run's shared primitive-pair list carries a unit coefficient for the
/// column shell (see `PairStore::push_preselected_envelope`), and the caller
/// pre-combines the columns' transpose-HRR density weights per column-shell
/// primitive:
///
/// `pair_weights[prim][ae, set] = sum_col c_col(prim) * weights_col[ae, set]`
///
/// Because rho_P is linear in the density weights and the recurrence tables
/// depend only on geometry, extracting against the combined per-primitive
/// weights is algebraically exact - the entire ncol-fold VRR repetition of
/// the expanded general contraction collapses into this one sweep. The
/// column primitive index is `i2` in direct orientation and `i1` after
/// `reverse_pair_geometry` (which swaps the indices), selected by
/// `column_primitive_is_i1`.
struct RunDensityContractAcc4<'a, 'b, 'c> {
    values: &'a mut [&'b mut [f64]; 4],
    /// `[np_col x n_e x nset]` combined column weights.
    pair_weights: &'c [f64],
    column_primitive_is_i1: bool,
    n_e: usize,
    f_base: usize,
    nc: usize,
    nset: usize,
    active_lanes: usize,
}

impl RunDensityContractAcc4<'_, '_, '_> {
    #[inline(always)]
    fn add_auxiliary(&mut self, prim: usize, ae: usize, auxiliary: usize, scale: V4, value: V4) {
        debug_assert!(ae < self.n_e);
        debug_assert!(auxiliary < self.nc);
        if self.nset == 1 {
            let weight = self.pair_weights[prim * self.n_e + ae];
            if self.active_lanes == 4 {
                self.values[0][auxiliary] += scale[0] * value[0] * weight;
                self.values[1][auxiliary] += scale[1] * value[1] * weight;
                self.values[2][auxiliary] += scale[2] * value[2] * weight;
                self.values[3][auxiliary] += scale[3] * value[3] * weight;
                return;
            }
            for lane in 0..self.active_lanes {
                self.values[lane][auxiliary] += scale[lane] * value[lane] * weight;
            }
            return;
        }
        let base = (prim * self.n_e + ae) * self.nset;
        let weight = &self.pair_weights[base..base + self.nset];
        for lane in 0..self.active_lanes {
            let integral = scale[lane] * value[lane];
            let target = &mut self.values[lane][auxiliary * self.nset..(auxiliary + 1) * self.nset];
            for set in 0..self.nset {
                target[set] += integral * weight[set];
            }
        }
    }

    #[inline(always)]
    fn column_primitive(&self, bras: [&PrimPair; 4]) -> usize {
        // The batch4 value kernels drive all four lanes from one bra list,
        // so lane 0 identifies the current primitive pair.
        if self.column_primitive_is_i1 {
            bras[0].i1
        } else {
            bras[0].i2
        }
    }
}

impl ClassAcc4 for RunDensityContractAcc4<'_, '_, '_> {
    const FINAL_DEGREE_ONLY: bool = true;

    #[inline(always)]
    fn add(
        &mut self,
        bras: [&PrimPair; 4],
        ae: usize,
        af: usize,
        _n_f: usize,
        scale: V4,
        value: V4,
    ) {
        if af < self.f_base || af >= self.f_base + self.nc {
            return;
        }
        let prim = self.column_primitive(bras);
        self.add_auxiliary(prim, ae, af - self.f_base, scale, value);
    }

    #[inline(always)]
    fn add_final(
        &mut self,
        bras: [&PrimPair; 4],
        ae: usize,
        _f_base: usize,
        auxiliary: usize,
        _n_f: usize,
        scale: V4,
        value: V4,
    ) {
        let prim = self.column_primitive(bras);
        self.add_auxiliary(prim, ae, auxiliary, scale, value);
    }
}

/// Pass-2 sink for one general-contraction run: one VRR sweep, one
/// exact-degree extraction per contraction column.
///
/// Auxiliary coefficients contract at extraction exactly as in
/// [`AuxiliaryContractAcc4`]; the per-column second-shell coefficient
/// (`column_coefficients[col * np_col + prim]`) multiplies alongside, and
/// each column accumulates its own cumulative bra e-class. The caller then
/// runs the (cheap) bra HRR once per column instead of repeating the (heavy)
/// VRR once per column.
struct RunAuxiliaryContractAcc4<'a, 'b> {
    /// `[ncol x 4 lanes x n_e x nset]`, lane stride `n_e * nset`.
    values: &'a mut [f64],
    coefficients: [&'b [f64]; 4],
    /// `[ncol x np_col]` second-shell coefficients per column.
    column_coefficients: &'b [f64],
    column_primitive_is_i1: bool,
    ncol: usize,
    np_col: usize,
    n_e: usize,
    f_base: usize,
    nc: usize,
    nset: usize,
    active_lanes: usize,
}

impl RunAuxiliaryContractAcc4<'_, '_> {
    #[inline(always)]
    fn add_auxiliary(&mut self, prim: usize, ae: usize, auxiliary: usize, scale: V4, value: V4) {
        debug_assert!(ae < self.n_e);
        debug_assert!(auxiliary < self.nc);
        let lane_stride = self.n_e * self.nset;
        let col_stride = 4 * lane_stride;
        if self.nset == 1 {
            for col in 0..self.ncol {
                let column = self.column_coefficients[col * self.np_col + prim];
                if column == 0.0 {
                    continue;
                }
                let base = col * col_stride;
                for lane in 0..self.active_lanes {
                    self.values[base + lane * lane_stride + ae] +=
                        (scale[lane] * column) * value[lane] * self.coefficients[lane][auxiliary];
                }
            }
            return;
        }
        for col in 0..self.ncol {
            let column = self.column_coefficients[col * self.np_col + prim];
            if column == 0.0 {
                continue;
            }
            let base = col * col_stride;
            for lane in 0..self.active_lanes {
                let integral = (scale[lane] * column) * value[lane];
                let coefficient =
                    &self.coefficients[lane][auxiliary * self.nset..(auxiliary + 1) * self.nset];
                let target = base + lane * lane_stride;
                for set in 0..self.nset {
                    self.values[target + set * self.n_e + ae] += integral * coefficient[set];
                }
            }
        }
    }

    #[inline(always)]
    fn column_primitive(&self, bras: [&PrimPair; 4]) -> usize {
        if self.column_primitive_is_i1 {
            bras[0].i1
        } else {
            bras[0].i2
        }
    }
}

impl ClassAcc4 for RunAuxiliaryContractAcc4<'_, '_> {
    const FINAL_DEGREE_ONLY: bool = true;

    #[inline(always)]
    fn add(
        &mut self,
        bras: [&PrimPair; 4],
        ae: usize,
        af: usize,
        _n_f: usize,
        scale: V4,
        value: V4,
    ) {
        if af < self.f_base || af >= self.f_base + self.nc {
            return;
        }
        let prim = self.column_primitive(bras);
        self.add_auxiliary(prim, ae, af - self.f_base, scale, value);
    }

    #[inline(always)]
    fn add_final(
        &mut self,
        bras: [&PrimPair; 4],
        ae: usize,
        _f_base: usize,
        auxiliary: usize,
        _n_f: usize,
        scale: V4,
        value: V4,
    ) {
        let prim = self.column_primitive(bras);
        self.add_auxiliary(prim, ae, auxiliary, scale, value);
    }
}

/// Pass-2 consumer for PySCF `df.df_jk.get_j`.
///
/// Auxiliary coefficients are applied at exact-degree VRR extraction, leaving
/// one cumulative bra vector per set and lane.  Bra HRR consequently runs once
/// per set/lane instead of once per auxiliary Cartesian component.
struct AuxiliaryContractAcc4<'a, 'b> {
    values: &'a mut [Vec<f64>; 4],
    coefficients: [&'b [f64]; 4],
    n_e: usize,
    f_base: usize,
    nc: usize,
    nset: usize,
    active_lanes: usize,
}

impl AuxiliaryContractAcc4<'_, '_> {
    #[inline(always)]
    fn add_auxiliary(&mut self, ae: usize, auxiliary: usize, scale: V4, value: V4) {
        debug_assert!(ae < self.n_e);
        debug_assert!(auxiliary < self.nc);
        if self.nset == 1 {
            if self.active_lanes == 4 {
                self.values[0][ae] += scale[0] * value[0] * self.coefficients[0][auxiliary];
                self.values[1][ae] += scale[1] * value[1] * self.coefficients[1][auxiliary];
                self.values[2][ae] += scale[2] * value[2] * self.coefficients[2][auxiliary];
                self.values[3][ae] += scale[3] * value[3] * self.coefficients[3][auxiliary];
                return;
            }
            for lane in 0..self.active_lanes {
                self.values[lane][ae] +=
                    scale[lane] * value[lane] * self.coefficients[lane][auxiliary];
            }
            return;
        }
        for lane in 0..self.active_lanes {
            let integral = scale[lane] * value[lane];
            let coefficient =
                &self.coefficients[lane][auxiliary * self.nset..(auxiliary + 1) * self.nset];
            for set in 0..self.nset {
                self.values[lane][set * self.n_e + ae] += integral * coefficient[set];
            }
        }
    }
}

impl ClassAcc4 for AuxiliaryContractAcc4<'_, '_> {
    const FINAL_DEGREE_ONLY: bool = true;

    #[inline(always)]
    fn add(
        &mut self,
        _bras: [&PrimPair; 4],
        ae: usize,
        af: usize,
        _n_f: usize,
        scale: V4,
        value: V4,
    ) {
        if af < self.f_base || af >= self.f_base + self.nc {
            return;
        }
        self.add_auxiliary(ae, af - self.f_base, scale, value);
    }

    #[inline(always)]
    fn add_final(
        &mut self,
        _bras: [&PrimPair; 4],
        ae: usize,
        _f_base: usize,
        auxiliary: usize,
        _n_f: usize,
        scale: V4,
        value: V4,
    ) {
        self.add_auxiliary(ae, auxiliary, scale, value);
    }
}

/// Contract four shell quartets of the same VRR shape `(NE, NF)` (`NE, NF ≤ 3`)
/// in lockstep, one quartet per lane. Every lane must have the **same bra and
/// ket pair counts** (the caller buckets quartets that way), so the lanes run
/// the identical primitive loop with no padding — no `0·∞`/`-0.0` hazards.
///
/// Per lane the primitive order (bra outer, ket inner), header expressions,
/// Boys ladder ([`boys_array4`], lanes bitwise equal to [`boys_array`]) and the
/// VRR/accumulation arithmetic of [`vrr_small4`] are exactly the scalar
/// [`contract_class`]/[`vrr_small`] sequence, so each lane's `c_ef` is
/// bit-identical to a scalar evaluation of that quartet.
// `ib`/`ik` index four parallel pair slices in lockstep — a range loop is the
// clear form (no single iterable to zip without allocation).
#[allow(clippy::needless_range_loop)]
fn contract_class4<const NE: usize, const NF: usize>(
    bra_pairs: [&[PrimPair]; 4],
    ket_pairs: [&[PrimPair]; 4],
    c_ef: &mut [&mut [f64]; 4],
) {
    let mut acc = ValueAcc4 { values: c_ef };
    contract_class4_with::<NE, NF, _>(bra_pairs, ket_pairs, &mut acc);
}

fn contract_ip_class4<'b, const NE: usize, const NF: usize>(
    bra_pairs: [&[PrimPair]; 4],
    ket_pairs: [&[PrimPair]; 4],
    values: &mut [&'b mut [f64]; 4],
    a: &mut [&'b mut [f64]; 4],
    b: &mut [&'b mut [f64]; 4],
) {
    let mut acc = IpAcc4 { values, a, b };
    contract_class4_with::<NE, NF, _>(bra_pairs, ket_pairs, &mut acc);
}

macro_rules! define_small4_driver {
    () => {
        pub(super) fn run<const NE: usize, const NF: usize, A: ClassAcc4>(
            bra_pairs: [&[PrimPair]; 4],
            ket_pairs: [&[PrimPair]; 4],
            acc: &mut A,
        ) {
            let lt = NE + NF;
            let n_bra = bra_pairs[0].len();
            let n_ket = ket_pairs[0].len();
            debug_assert!(bra_pairs.iter().all(|b| b.len() == n_bra));
            debug_assert!(ket_pairs.iter().all(|k| k.len() == n_ket));
            // Worst-case (NE,NF)=(3,3) sizes, the scalar `contract_class` tables widened
            // to V4 (~61 KB of stack total — fine on both the main thread and the
            // `EriBuilder` workers): e-table 20 components × m ∈ 0..=6; f-degree-1
            // level 20×3 × m ∈ 0..=5; f-degree-2 level 20×6 × m ∈ 0..=4; f-degree-3
            // level 20×10 × m ∈ 0..=3.
            let mut ea = [[0.0f64; 4]; 140];
            let mut eb1 = [[0.0f64; 4]; 360];
            let mut eb2 = [[0.0f64; 4]; 600];
            let mut eb3 = [[0.0f64; 4]; 800];
            let mut hdr = QuartetHeader4::default();
            let mut fm = [[0.0f64; 4]; 7];
            for ib in 0..n_bra {
                let bras = [
                    &bra_pairs[0][ib],
                    &bra_pairs[1][ib],
                    &bra_pairs[2][ib],
                    &bra_pairs[3][ib],
                ];
                let mut pa = [[0.0f64; 4]; 3];
                let mut inv_2p = [0.0f64; 4];
                let mut bra_coef = [0.0f64; 4];
                for (lane, bra) in bras.iter().enumerate() {
                    for (dst, &src) in pa.iter_mut().zip(bra.r1.iter()) {
                        dst[lane] = src;
                    }
                    inv_2p[lane] = bra.inv_2zeta;
                    bra_coef[lane] = bra.c1 * bra.c2;
                }
                for ik in 0..n_ket {
                    let kets = [
                        &ket_pairs[0][ik],
                        &ket_pairs[1][ik],
                        &ket_pairs[2][ik],
                        &ket_pairs[3][ik],
                    ];
                    let mut qcen = [[0.0f64; 4]; 3];
                    let mut inv_2q = [0.0f64; 4];
                    for (lane, (bra, ket)) in bras.iter().zip(kets.iter()).enumerate() {
                        // The scalar header expressions of `contract_class`, verbatim,
                        // one lane per quartet.
                        let (p, pc) = (bra.zeta, bra.center);
                        let (q, qc) = (ket.zeta, ket.center);
                        let pq = p + q;
                        let rho = p * q / pq;
                        let pq_vec = sub(pc, qc); // P − Q
                        hdr.t[lane] = rho * norm2(pq_vec);
                        let w = [
                            (p * pc[0] + q * qc[0]) / pq,
                            (p * pc[1] + q * qc[1]) / pq,
                            (p * pc[2] + q * qc[2]) / pq,
                        ];
                        let wp = sub(w, pc);
                        let wq = sub(w, qc);
                        for ax in 0..3 {
                            hdr.wp[ax][lane] = wp[ax];
                            hdr.wq[ax][lane] = wq[ax];
                            qcen[ax][lane] = ket.r1[ax];
                        }
                        use std::f64::consts::PI;
                        hdr.pref[lane] =
                            2.0 * PI * PI * PI.sqrt() / (p * q * pq.sqrt()) * bra.kappa * ket.kappa;
                        hdr.inv_2pq[lane] = 0.5 / pq;
                        hdr.q_over_pq[lane] = q / pq;
                        hdr.p_over_pq[lane] = p / pq;
                        hdr.scale[lane] = (bra_coef[lane] * ket.c1) * ket.c2;
                        inv_2q[lane] = ket.inv_2zeta;
                    }
                    boys_array4(lt, hdr.t, &mut fm[..=lt]);
                    vrr_small4::<NE, NF, _>(
                        bras, &pa, &qcen, inv_2p, inv_2q, &hdr, &fm, &mut ea, &mut eb1, &mut eb2,
                        &mut eb3, acc,
                    );
                }
            }
        }
    };
}

mod small4_ne0 {
    use super::{boys_array4, norm2, sub, vrr_small4, ClassAcc4, PrimPair, QuartetHeader4};
    define_small4_driver!();
}
mod small4_ne1 {
    use super::{boys_array4, norm2, sub, vrr_small4, ClassAcc4, PrimPair, QuartetHeader4};
    define_small4_driver!();
}
mod small4_ne2 {
    use super::{boys_array4, norm2, sub, vrr_small4, ClassAcc4, PrimPair, QuartetHeader4};
    define_small4_driver!();
}
mod small4_ne3 {
    use super::{boys_array4, norm2, sub, vrr_small4, ClassAcc4, PrimPair, QuartetHeader4};
    define_small4_driver!();
}

#[inline(always)]
fn contract_class4_with<const NE: usize, const NF: usize, A: ClassAcc4>(
    bra_pairs: [&[PrimPair]; 4],
    ket_pairs: [&[PrimPair]; 4],
    acc: &mut A,
) {
    if NE == 0 {
        small4_ne0::run::<NE, NF, A>(bra_pairs, ket_pairs, acc);
    } else if NE == 1 {
        small4_ne1::run::<NE, NF, A>(bra_pairs, ket_pairs, acc);
    } else if NE == 2 {
        small4_ne2::run::<NE, NF, A>(bra_pairs, ket_pairs, acc);
    } else if NE == 3 {
        small4_ne3::run::<NE, NF, A>(bra_pairs, ket_pairs, acc);
    } else {
        unreachable!();
    }
}

/// Four primitive quartets of the small-class OS VRR (`NE, NF ≤ 3`) in lockstep,
/// one quartet per [`V4`] lane — the 4-wide counterpart of [`vrr_small`].
///
/// **Bit-identical to [`vrr_small`] per lane by construction**: every statement
/// below is the scalar kernel's statement with each `f64` widened to a [`V4`]
/// whose lanes never interact — same expressions, same term order and
/// association, same m-ranges (the round-6/7 liveness trims included), and the
/// same per-lane `c_ef[ae·n_f + af] += scale·v` extraction order.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn vrr_small4<const NE: usize, const NF: usize, A: ClassAcc4>(
    bras: [&PrimPair; 4],
    pa: &[V4; 3],
    qcen: &[V4; 3],
    inv_2p: V4,
    inv_2q: V4,
    hdr: &QuartetHeader4,
    fm: &[V4; 7],
    ea: &mut [V4; 140],
    eb1: &mut [V4; 360],
    eb2: &mut [V4; 600],
    eb3: &mut [V4; 800],
    acc: &mut A,
) {
    const { assert!(NE <= 3 && NF <= 3, "batch kernel covers NE, NF <= 3") };
    let lt = NE + NF;
    let n_e = n_addr(NE);
    let n_f = n_addr(NF);
    let sa = lt + 1;
    let s1 = lt;
    let s2 = lt.saturating_sub(1);
    let s3 = lt.saturating_sub(2);
    let QuartetHeader4 {
        wp,
        wq,
        pref,
        inv_2pq,
        q_over_pq,
        p_over_pq,
        scale,
        t: _,
    } = *hdr;
    for m in 0..=lt {
        ea[m] = v4_mul(pref, fm[m]);
    }

    // Phase A — bra ladder: [e0|00]^(m), e-degrees 1..=NE, m ≤ lt − de.
    if NE >= 1 {
        for (iw, te) in TRI1.iter().enumerate() {
            let i = lower_axis(*te);
            for m in 0..=(lt - 1) {
                ea[(1 + iw) * sa + m] = v4_add(v4_mul(pa[i], ea[m]), v4_mul(wp[i], ea[m + 1]));
            }
        }
    }
    if NE >= 2 {
        for (iw, te) in TRI2.iter().enumerate() {
            let i = lower_axis(*te);
            let s1a = addr(dec(*te, i));
            let has2 = te[i] >= 2;
            let coef2 = v4_scale((te[i] - 1) as f64, inv_2p);
            let s2a = if has2 { addr(dec(dec(*te, i), i)) } else { 0 };
            for m in 0..=(lt - 2) {
                let mut v = v4_add(
                    v4_mul(pa[i], ea[s1a * sa + m]),
                    v4_mul(wp[i], ea[s1a * sa + m + 1]),
                );
                if has2 {
                    v = v4_add(
                        v,
                        v4_mul(
                            coef2,
                            v4_sub(ea[s2a * sa + m], v4_mul(q_over_pq, ea[s2a * sa + m + 1])),
                        ),
                    );
                }
                ea[(4 + iw) * sa + m] = v;
            }
        }
    }
    if NE >= 3 {
        for (iw, te) in TRI3.iter().enumerate() {
            let i = lower_axis(*te);
            let s1a = addr(dec(*te, i));
            let has2 = te[i] >= 2;
            let coef2 = v4_scale((te[i] - 1) as f64, inv_2p);
            let s2a = if has2 { addr(dec(dec(*te, i), i)) } else { 0 };
            for m in 0..=(lt - 3) {
                let mut v = v4_add(
                    v4_mul(pa[i], ea[s1a * sa + m]),
                    v4_mul(wp[i], ea[s1a * sa + m + 1]),
                );
                if has2 {
                    v = v4_add(
                        v,
                        v4_mul(
                            coef2,
                            v4_sub(ea[s2a * sa + m], v4_mul(q_over_pq, ea[s2a * sa + m + 1])),
                        ),
                    );
                }
                ea[(10 + iw) * sa + m] = v;
            }
        }
    }
    // Extract f-degree 0: contract m = 0 of every e-component, per lane.
    if !A::FINAL_DEGREE_ONLY || NF == 0 {
        for ae in 0..n_e {
            let v = ea[ae * sa];
            acc.add(bras, ae, 0, n_f, scale, v);
        }
    }

    // Phase B — ket raise, f-degree k: liveness m-range `m ≤ NF − k` (see
    // [`vrr_small`]'s Phase B comment for the derivation).
    if NF >= 1 {
        for (fw, tf) in TRI1.iter().enumerate() {
            let j = lower_axis(*tf);
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = v4_scale(te[j] as f64, inv_2pq);
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                let mtop = NF - 1;
                for m in 0..=mtop {
                    let mut v = v4_add(
                        v4_mul(qcen[j], ea[ae * sa + m]),
                        v4_mul(wq[j], ea[ae * sa + m + 1]),
                    );
                    if has_cross {
                        v = v4_add(v, v4_mul(cross_coef, ea[cs * sa + m + 1]));
                    }
                    eb1[(ae * 3 + fw) * s1 + m] = v;
                }
            }
        }
        if !A::FINAL_DEGREE_ONLY || NF == 1 {
            for ae in 0..n_e {
                for fw in 0..3 {
                    let v = eb1[(ae * 3 + fw) * s1];
                    acc.add(bras, ae, 1 + fw, n_f, scale, v);
                }
            }
        }
    }

    if NF >= 2 {
        for (fw, tf) in TRI2.iter().enumerate() {
            let j = lower_axis(*tf);
            let f1 = dec(*tf, j);
            let lf1 = cart_index(f1);
            let has2 = tf[j] >= 2; // its k−2 source is then [0,0,0] (phase A)
            let coef2 = v4_scale((tf[j] - 1) as f64, inv_2q);
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = v4_scale(te[j] as f64, inv_2pq);
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                let mtop = NF - 2;
                for m in 0..=mtop {
                    let mut v = v4_add(
                        v4_mul(qcen[j], eb1[(ae * 3 + lf1) * s1 + m]),
                        v4_mul(wq[j], eb1[(ae * 3 + lf1) * s1 + m + 1]),
                    );
                    if has2 {
                        v = v4_add(
                            v,
                            v4_mul(
                                coef2,
                                v4_sub(ea[ae * sa + m], v4_mul(p_over_pq, ea[ae * sa + m + 1])),
                            ),
                        );
                    }
                    if has_cross {
                        v = v4_add(v, v4_mul(cross_coef, eb1[(cs * 3 + lf1) * s1 + m + 1]));
                    }
                    eb2[(ae * 6 + fw) * s2 + m] = v;
                }
            }
        }
        if !A::FINAL_DEGREE_ONLY || NF == 2 {
            for ae in 0..n_e {
                for fw in 0..6 {
                    let v = eb2[(ae * 6 + fw) * s2];
                    acc.add(bras, ae, 4 + fw, n_f, scale, v);
                }
            }
        }
    }

    // Phase B — ket raise, f-degree 3: always the final f-level (NF ≤ 3), so
    // only m = 0 is computed (the scalar `vrr_small` block, widened to V4).
    if NF >= 3 {
        for (fw, tf) in TRI3.iter().enumerate() {
            let j = lower_axis(*tf);
            let f1 = dec(*tf, j);
            let lf1 = cart_index(f1); // f-component index in the degree-2 level
            let has2 = tf[j] >= 2; // its k−2 source is f1 lowered again (degree 1)
            let coef2 = v4_scale((tf[j] - 1) as f64, inv_2q);
            let lf2 = if has2 { cart_index(dec(f1, j)) } else { 0 };
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = v4_scale(te[j] as f64, inv_2pq);
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                let mtop = 0; // final level: m = 0 only
                for m in 0..=mtop {
                    let mut v = v4_add(
                        v4_mul(qcen[j], eb2[(ae * 6 + lf1) * s2 + m]),
                        v4_mul(wq[j], eb2[(ae * 6 + lf1) * s2 + m + 1]),
                    );
                    if has2 {
                        v = v4_add(
                            v,
                            v4_mul(
                                coef2,
                                v4_sub(
                                    eb1[(ae * 3 + lf2) * s1 + m],
                                    v4_mul(p_over_pq, eb1[(ae * 3 + lf2) * s1 + m + 1]),
                                ),
                            ),
                        );
                    }
                    if has_cross {
                        v = v4_add(v, v4_mul(cross_coef, eb2[(cs * 6 + lf1) * s2 + m + 1]));
                    }
                    eb3[(ae * 10 + fw) * s3 + m] = v;
                }
            }
        }
        if !A::FINAL_DEGREE_ONLY || NF == 3 {
            for ae in 0..n_e {
                for fw in 0..10 {
                    let v = eb3[(ae * 10 + fw) * s3];
                    acc.add(bras, ae, 10 + fw, n_f, scale, v);
                }
            }
        }
    }
}
mod big4;

use big4::{contract_class_big4, contract_class_big4_with, contract_ip_class_big4};

/// Dispatch a four-lane ordinary 3-center value class into a custom extraction
/// consumer.  This is the same small/big OS class table used by the
/// materialized value kernel, with only the `ClassAcc4` sink replaced.
fn contract_value_class4_with<A: ClassAcc4>(
    ne: usize,
    nf: usize,
    bra: [&[PrimPair]; 4],
    ket: [&[PrimPair]; 4],
    acc: &mut A,
    big4: &mut Vec<V4>,
) {
    macro_rules! small {
        ($ne:literal, $nf:literal) => {
            contract_class4_with::<$ne, $nf, _>(bra, ket, acc)
        };
    }
    macro_rules! big {
        ($ne:literal, $nf:literal) => {
            contract_class_big4_with::<$ne, $nf, _>(bra, ket, acc, big4)
        };
    }
    macro_rules! row_small {
        ($ne:literal) => {
            match nf {
                0 => small!($ne, 0),
                1 => small!($ne, 1),
                2 => small!($ne, 2),
                3 => small!($ne, 3),
                4 => big!($ne, 4),
                5 => big!($ne, 5),
                6 => big!($ne, 6),
                _ => unreachable!(),
            }
        };
    }
    macro_rules! row_big {
        ($ne:literal) => {
            match nf {
                0 => big!($ne, 0),
                1 => big!($ne, 1),
                2 => big!($ne, 2),
                3 => big!($ne, 3),
                4 => big!($ne, 4),
                5 => big!($ne, 5),
                6 => big!($ne, 6),
                _ => unreachable!(),
            }
        };
    }
    match ne {
        0 => row_small!(0),
        1 => row_small!(1),
        2 => row_small!(2),
        3 => row_small!(3),
        4 => row_big!(4),
        5 => row_big!(5),
        6 => row_big!(6),
        7 => row_big!(7),
        _ => unreachable!(),
    }
}

mod terminal;

use terminal::contract_value_class4_specialized_with;

mod direct;
pub(crate) use direct::{
    direct_batch, direct_low, low_class, DirectBatch, DirectPairs, Job as DirectJob, Transfer,
};

/// Four `(ss|ss)` shell quartets in lockstep — the 4-lane counterpart of the
/// scalar `(ss|ss)` fast path in [`coulomb_shell_into_scratch`]: per lane the
/// same `t`/`pref` expressions, the same `((c_a·c_b)·c_c)·c_d` scale, the same
/// `scale·(pref·F_0)` term and the same bra-outer/ket-inner accumulation order
/// into a single per-lane register, so each lane is bit-identical to the
/// scalar path. Lanes must have equal bra/ket pair counts (caller-bucketed).
#[allow(clippy::needless_range_loop)] // ib/ik index four parallel slices in lockstep
fn contract_ssss4(
    bra_pairs: [&[PrimPair]; 4],
    ket_pairs: [&[PrimPair]; 4],
    outs: &mut [&mut [f64]],
) {
    let n_bra = bra_pairs[0].len();
    let n_ket = ket_pairs[0].len();
    debug_assert!(bra_pairs.iter().all(|b| b.len() == n_bra));
    debug_assert!(ket_pairs.iter().all(|k| k.len() == n_ket));
    let two_pi_2_5 =
        2.0 * std::f64::consts::PI * std::f64::consts::PI * std::f64::consts::PI.sqrt();
    let mut acc = [0.0f64; 4];
    let mut fm = [[0.0f64; 4]; 1];
    for ib in 0..n_bra {
        let bras = [
            &bra_pairs[0][ib],
            &bra_pairs[1][ib],
            &bra_pairs[2][ib],
            &bra_pairs[3][ib],
        ];
        let mut bc = [0.0f64; 4];
        for (lane, bra) in bras.iter().enumerate() {
            bc[lane] = bra.c1 * bra.c2;
        }
        for ik in 0..n_ket {
            let kets = [
                &ket_pairs[0][ik],
                &ket_pairs[1][ik],
                &ket_pairs[2][ik],
                &ket_pairs[3][ik],
            ];
            let mut t = [0.0f64; 4];
            let mut pref = [0.0f64; 4];
            for (lane, (bra, ket)) in bras.iter().zip(kets.iter()).enumerate() {
                let p = bra.zeta;
                let q = ket.zeta;
                let pq = p + q;
                t[lane] = (p * q / pq) * dist2(bra.center, ket.center);
                pref[lane] = two_pi_2_5 / (p * q * pq.sqrt()) * bra.kappa * ket.kappa;
            }
            boys_array4(0, t, &mut fm);
            for (lane, ket) in kets.iter().enumerate() {
                acc[lane] += (bc[lane] * ket.c1) * ket.c2 * (pref[lane] * fm[0][lane]);
            }
        }
    }
    for (lane, out) in outs.iter_mut().enumerate() {
        out[0] += acc[lane];
    }
}

/// Number of primitive pairs of two shells that survive the
/// `PAIR_NEGLIGIBLE` screen — the pair count `build_pairs` would produce.
/// Drivers bucketing shell quartets for [`coulomb_shell_batch4_into_scratch`]
/// use this (once per shell pair) to group quartets whose lanes run the
/// primitive loop in true lockstep.
#[must_use]
pub fn surviving_pair_count(s1: ShellRef<'_>, s2: ShellRef<'_>) -> usize {
    let d2 = dist2(s1.center, s2.center);
    let mut n = 0;
    for (&e1, &c1) in s1.exps.iter().zip(s1.coeffs.iter()) {
        for (&e2, &c2) in s2.exps.iter().zip(s2.coeffs.iter()) {
            let zeta = e1 + e2;
            let kappa = (-(e1 * e2 / zeta) * d2).exp();
            if kappa * (c1 * c2).abs() >= PAIR_NEGLIGIBLE {
                n += 1;
            }
        }
    }
    n
}

/// Reusable buffers for the 4-quartet batch entry
/// [`coulomb_shell_batch4_into_scratch`]: per-lane pair lists and `c_ef`
/// accumulators, plus a scalar [`EriScratch`] for the per-lane HRR (and the
/// defensive scalar fallback).
#[derive(Debug, Default)]
pub struct EriBatch4Scratch {
    bra_pairs: [Vec<PrimPair>; 4],
    ket_pairs: [Vec<PrimPair>; 4],
    c_ef: [Vec<f64>; 4],
    ip_a: [Vec<f64>; 4],
    ip_b: [Vec<f64>; 4],
    /// Reverse-mode bra-HRR layers used once per streamed pass-1 shell pair to
    /// turn Cartesian packed-density weights into cumulative `e`-class
    /// weights.  The set axis is contiguous.
    transpose_prev: Vec<f64>,
    transpose_cur: Vec<f64>,
    /// Four-lane bra-HRR layers for streamed RI-J pass 2.  Auxiliary
    /// contraction leaves one spectator ket component, so the generic scalar
    /// ket/scatter phase is unnecessary.
    value_hrr_prev4: Vec<V4>,
    value_hrr_cur4: Vec<V4>,
    /// Per-column cumulative bra e-classes for general-contraction run
    /// pass 2: `[ncol x 4 lanes x n_e x nset]`, zeroed per run kernel call.
    run_c_ef: Vec<f64>,
    raised: Vec<f64>,
    lowered: Vec<f64>,
    /// 4-lane VRR working tables for [`vrr_big4`]: ordinary classes use
    /// `ne,nf <= 6`, and three-center derivatives additionally use `ne = 7`
    /// with `nf <= 6`. This is the [`vrr_big`] arena slab widened to [`V4`],
    /// grown on demand and reused across quartets; the `(ff|ff)` ordinary worst
    /// case is ~1.9 MB (4x the scalar 480 KB), past any sane stack budget.
    big4: Vec<V4>,
    scalar: EriScratch,
}

/// Apply the transpose of the value kernel's bra HRR to a Cartesian density
/// tile.
///
/// For one shell pair and a set-contiguous density `D[a,b,set]`, this produces
/// cumulative class weights `W[e,set]` satisfying
///
/// `sum_ab D[ab,set] * HRR(C[e,f])[ab] = sum_e W[e,set] * C[e,f]`.
///
/// The reverse recurrence is the exact transpose of [`hrr_and_scatter`]'s bra
/// phase, including the same `lower_axis` choice and `A-B` sign.  It is run once
/// per orbital shell pair in streamed RI-J pass 1 and reused for every
/// auxiliary shell.
pub(crate) fn int3c2e_bra_hrr_density_weights(
    scratch: &mut EriBatch4Scratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    density: &[f64],
    nset: usize,
    weights: &mut Vec<f64>,
) -> bool {
    let (na, nb) = (n_cart(a.l), n_cart(b.l));
    let ne = a.l + b.l;
    let n_e = n_addr(ne);
    if nset == 0 || ne > 2 * MAX_L || density.len() != na * nb * nset {
        return false;
    }

    let EriBatch4Scratch {
        transpose_prev,
        transpose_cur,
        ..
    } = scratch;
    let tri_all = cart_table();

    let layer_len = n_cart(b.l).saturating_mul(n_e).saturating_mul(nset);
    ensure_len(transpose_prev, layer_len);
    ensure_len(transpose_cur, layer_len);
    transpose_prev[..layer_len].fill(0.0);
    transpose_cur[..layer_len].fill(0.0);

    // Seed the adjoint of the final b-degree layer with D[a,b,set].
    for (ib, &bt) in tri_all[b.l].iter().enumerate() {
        let ibw = cart_index(bt);
        for (ia, &at) in tri_all[a.l].iter().enumerate() {
            let ae = addr(at);
            let target = (ibw * n_e + ae) * nset;
            let source = (ia * nb + ib) * nset;
            transpose_cur[target..target + nset].copy_from_slice(&density[source..source + nset]);
        }
    }

    let ab = sub(a.center, b.center);
    let mut current = transpose_cur;
    let mut previous = transpose_prev;
    for kb in (1..=b.l).rev() {
        previous[..layer_len].fill(0.0);
        for (ibw, &bt) in tri_all[kb].iter().enumerate() {
            let axis = lower_axis(bt);
            let b1w = cart_index(dec(bt, axis));
            for &at in tri_all[a.l..=(ne - kb)].iter().copied().flatten() {
                let ae = addr(at);
                let a1e = addr(inc(at, axis));
                let source = (ibw * n_e + ae) * nset;
                let raised = (b1w * n_e + a1e) * nset;
                let same = (b1w * n_e + ae) * nset;
                for set in 0..nset {
                    let value = current[source + set];
                    previous[raised + set] += value;
                    previous[same + set] += ab[axis] * value;
                }
            }
        }
        std::mem::swap(&mut current, &mut previous);
    }

    ensure_len(weights, n_e * nset);
    weights[..n_e * nset].fill(0.0);
    weights[..n_e * nset].copy_from_slice(&current[..n_e * nset]);
    true
}

/// Contract four streamed pass-one lanes from packed primitive stores.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn int3c2e_value_batch4_contract_density_store(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &PairStore,
    bra_slot: usize,
    ket_pairs: &PairStore,
    ket_slots: [usize; 4],
    density_weights: &[f64],
    nset: usize,
    active_lanes: usize,
    outputs: &mut [&mut [f64]; 4],
) -> bool {
    int3c2e_value_batch4_contract_density_cached_impl(
        scratch,
        quartets,
        bra_pairs.get(bra_slot),
        ket_slots.map(|slot| ket_pairs.get(slot)),
        density_weights,
        nset,
        active_lanes,
        outputs,
        false,
    )
}

/// Streamed pass-1 lanes for one general-contraction run.
///
/// One VRR sweep serves every contraction column of the run's varying shell:
/// `pair_weights` carries the columns' transpose-HRR density weights combined
/// per column-shell primitive (`[np_col x n_e x nset]`, see
/// [`RunDensityContractAcc4`]), and `bra_pairs[bra_slot]` is the run's shared
/// envelope pair list whose column-shell coefficient is stored as 1. The
/// accumulation is algebraically exact - rho_P is linear in the density
/// weights - so this computes the same pass-1 RHS as ncol independent
/// per-column sweeps, at 1/ncol of the recurrence cost.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn int3c2e_value_batch4_contract_density_run_store(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &PairStore,
    bra_slot: usize,
    column_primitive_is_i1: bool,
    ket_pairs: &PairStore,
    ket_slots: [usize; 4],
    pair_weights: &[f64],
    np_col: usize,
    nset: usize,
    active_lanes: usize,
    outputs: &mut [&mut [f64]; 4],
) -> bool {
    let [a0, b0, c0, d0] = quartets[0];
    let ne = a0.l + b0.l;
    let nf = c0.l + d0.l;
    let n_e = n_addr(ne);
    let nc = n_cart(c0.l);
    let same_class = quartets.iter().all(|[a, b, c, d]| {
        a.l == a0.l
            && b.l == b0.l
            && c.l == c0.l
            && d.l == 0
            && a.center == a0.center
            && b.center == b0.center
            && c.l + d.l == nf
    });
    if !same_class
        || d0.l != 0
        || ne > 6
        || nf > 6
        || nset == 0
        || np_col == 0
        || !(1..=4).contains(&active_lanes)
        || pair_weights.len() < np_col * n_e * nset
        || outputs.iter().any(|output| output.len() < nc * nset)
    {
        return false;
    }
    let bra = [bra_pairs.get(bra_slot); 4];
    let ket = ket_slots.map(|slot| ket_pairs.get(slot));
    let n_ket = ket[0].len();
    if ket.iter().any(|pairs| pairs.len() != n_ket) {
        return false;
    }
    if bra[0].iter().any(|pair| {
        (if column_primitive_is_i1 {
            pair.i1
        } else {
            pair.i2
        }) >= np_col
    }) {
        return false;
    }
    let f_base = tri_below(c0.l);
    let mut acc = RunDensityContractAcc4 {
        values: outputs,
        pair_weights,
        column_primitive_is_i1,
        n_e,
        f_base,
        nc,
        nset,
        active_lanes,
    };
    if !contract_value_class4_specialized_with(
        a0.l,
        b0.l,
        nf,
        bra,
        ket,
        &mut acc,
        &mut scratch.big4,
    ) {
        contract_value_class4_with(ne, nf, bra, ket, &mut acc, &mut scratch.big4);
    }
    true
}

/// Streamed pass-2 lanes for one general-contraction run.
///
/// One VRR sweep extracts every contraction column's cumulative bra e-class
/// (auxiliary coefficients and the per-column shell coefficient both applied
/// at extraction, see [`RunAuxiliaryContractAcc4`]); the cheap bra HRR then
/// runs once per column and accumulates each column's Cartesian J block into
/// `outs[col]` (`[na x nb x nset]`, matching the per-pair kernel's layout).
#[allow(clippy::too_many_arguments)]
pub(crate) fn int3c2e_value_batch4_contract_aux_run_store(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &PairStore,
    bra_slot: usize,
    column_primitive_is_i1: bool,
    ket_pairs: &PairStore,
    ket_slots: [usize; 4],
    coefficients: [&[f64]; 4],
    column_coefficients: &[f64],
    ncol: usize,
    np_col: usize,
    nset: usize,
    active_lanes: usize,
    outs: &mut [&mut [f64]],
) -> bool {
    let [a0, b0, c0, d0] = quartets[0];
    let ne = a0.l + b0.l;
    let nf = c0.l + d0.l;
    let n_e = n_addr(ne);
    let (na, nb, nc) = (n_cart(a0.l), n_cart(b0.l), n_cart(c0.l));
    let same_class = quartets.iter().all(|[a, b, c, d]| {
        a.l == a0.l
            && b.l == b0.l
            && c.l == c0.l
            && d.l == 0
            && a.center == a0.center
            && b.center == b0.center
            && c.l + d.l == nf
    });
    if !same_class
        || d0.l != 0
        || ne > 6
        || nf > 6
        || nset == 0
        || ncol == 0
        || np_col == 0
        || !(1..=4).contains(&active_lanes)
        || coefficients.iter().any(|values| values.len() != nc * nset)
        || column_coefficients.len() < ncol * np_col
        || outs.len() != ncol
        || outs.iter().any(|out| out.len() != na * nb * nset)
    {
        return false;
    }
    let bra = [bra_pairs.get(bra_slot); 4];
    let ket = ket_slots.map(|slot| ket_pairs.get(slot));
    let n_ket = ket[0].len();
    if ket.iter().any(|pairs| pairs.len() != n_ket) {
        return false;
    }
    if bra[0].iter().any(|pair| {
        (if column_primitive_is_i1 {
            pair.i1
        } else {
            pair.i2
        }) >= np_col
    }) {
        return false;
    }
    let f_base = tri_below(c0.l);
    debug_assert!(f_base + nc <= n_addr(nf));

    let lane_stride = n_e * nset;
    let run_len = ncol * 4 * lane_stride;
    ensure_len(&mut scratch.run_c_ef, run_len);
    scratch.run_c_ef[..run_len].fill(0.0);
    {
        let mut acc = RunAuxiliaryContractAcc4 {
            values: &mut scratch.run_c_ef[..run_len],
            coefficients,
            column_coefficients,
            column_primitive_is_i1,
            ncol,
            np_col,
            n_e,
            f_base,
            nc,
            nset,
            active_lanes,
        };
        if !contract_value_class4_specialized_with(
            a0.l,
            b0.l,
            nf,
            bra,
            ket,
            &mut acc,
            &mut scratch.big4,
        ) {
            contract_value_class4_with(ne, nf, bra, ket, &mut acc, &mut scratch.big4);
        }
    }

    let EriBatch4Scratch {
        run_c_ef,
        value_hrr_prev4,
        value_hrr_cur4,
        ..
    } = scratch;
    let tri_all = cart_table();
    let ab = sub(a0.center, b0.center);
    let layer_len = n_cart(b0.l).saturating_mul(n_e);
    ensure_len_v4(value_hrr_prev4, layer_len);
    ensure_len_v4(value_hrr_cur4, layer_len);
    for (col, out) in outs.iter_mut().enumerate() {
        let col_base = col * 4 * lane_stride;
        for set in 0..nset {
            for ae in 0..n_e {
                value_hrr_prev4[ae] = std::array::from_fn(|lane| {
                    if lane < active_lanes {
                        run_c_ef[col_base + lane * lane_stride + set * n_e + ae]
                    } else {
                        0.0
                    }
                });
            }
            let previous = value_bra_hrr4(
                &mut value_hrr_prev4[..layer_len],
                &mut value_hrr_cur4[..layer_len],
                tri_all,
                a0.l,
                b0.l,
                ne,
                n_e,
                ab,
            );
            for (ib, &bt) in tri_all[b0.l].iter().enumerate() {
                let ibw = cart_index(bt);
                for (ia, &at) in tri_all[a0.l].iter().enumerate() {
                    let values = previous[ibw * n_e + addr(at)];
                    let ab_index = ia * nb + ib;
                    let target = ab_index * nset + set;
                    if active_lanes == 4 {
                        out[target] += values[0];
                        out[target] += values[1];
                        out[target] += values[2];
                        out[target] += values[3];
                    } else {
                        for lane in 0..active_lanes {
                            out[target] += values[lane];
                        }
                    }
                }
            }
        }
    }
    true
}

/// Specialized streamed pass-1 entry used by the mixed-`g` parity oracle.
///
/// Unlike [`int3c2e_value_batch4_contract_density_cached`], this refuses bases
/// outside the generated `NE=0..6`, `NF=0..4` envelope instead of reaching the
/// cumulative-class fallback.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn int3c2e_value_batch4_contract_density_specialized_cached(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &ShellPairData,
    ket_pairs: [&ShellPairData; 4],
    density_weights: &[f64],
    nset: usize,
    active_lanes: usize,
    outputs: &mut [&mut [f64]; 4],
) -> bool {
    int3c2e_value_batch4_contract_density_cached_impl(
        scratch,
        quartets,
        &bra_pairs.pairs,
        ket_pairs.map(|pairs| &pairs.pairs[..]),
        density_weights,
        nset,
        active_lanes,
        outputs,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn int3c2e_value_batch4_contract_density_cached_impl(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &[PrimPair],
    ket_pairs: [&[PrimPair]; 4],
    density_weights: &[f64],
    nset: usize,
    active_lanes: usize,
    outputs: &mut [&mut [f64]; 4],
    specialized_only: bool,
) -> bool {
    let [a0, b0, c0, d0] = quartets[0];
    let ne = a0.l + b0.l;
    let nf = c0.l + d0.l;
    let n_e = n_addr(ne);
    let n_f = n_addr(nf);
    let nc = n_cart(c0.l);
    let same_class = quartets.iter().all(|[a, b, c, d]| {
        a.l == a0.l
            && b.l == b0.l
            && c.l == c0.l
            && d.l == 0
            && a.center == a0.center
            && b.center == b0.center
            && c.l + d.l == nf
    });
    if !same_class
        || d0.l != 0
        || ne > 6
        || nf > 6
        || nset == 0
        || !(1..=4).contains(&active_lanes)
        || density_weights.len() < n_e * nset
        || outputs.iter().any(|output| output.len() < nc * nset)
    {
        return false;
    }
    let ket = ket_pairs;
    let n_ket = ket[0].len();
    if ket.iter().any(|pairs| pairs.len() != n_ket) {
        return false;
    }
    let bra = [bra_pairs; 4];
    let f_base = tri_below(c0.l);
    debug_assert!(f_base + nc <= n_f);
    let mut acc = DensityContractAcc4 {
        values: outputs,
        weights: density_weights,
        n_e,
        f_base,
        nc,
        nset,
        active_lanes,
    };
    if !contract_value_class4_specialized_with(
        a0.l,
        b0.l,
        nf,
        bra,
        ket,
        &mut acc,
        &mut scratch.big4,
    ) {
        if specialized_only {
            return false;
        }
        contract_value_class4_with(ne, nf, bra, ket, &mut acc, &mut scratch.big4);
    }
    true
}

/// Contract four streamed pass-two lanes from packed primitive stores.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn int3c2e_value_batch4_contract_aux_store(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &PairStore,
    bra_slot: usize,
    ket_pairs: &PairStore,
    ket_slots: [usize; 4],
    coefficients: [&[f64]; 4],
    nset: usize,
    active_lanes: usize,
    out: &mut [f64],
) -> bool {
    int3c2e_value_batch4_contract_aux_cached_impl(
        scratch,
        quartets,
        bra_pairs.get(bra_slot),
        ket_slots.map(|slot| ket_pairs.get(slot)),
        coefficients,
        nset,
        active_lanes,
        out,
        false,
    )
}

/// Specialized streamed pass-2 entry used by the mixed-`g` parity oracle.
///
/// This refuses classes outside the generated basis-derived envelope, so the
/// test cannot silently pass through the cumulative-class fallback.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn int3c2e_value_batch4_contract_aux_specialized_cached(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &ShellPairData,
    ket_pairs: [&ShellPairData; 4],
    coefficients: [&[f64]; 4],
    nset: usize,
    active_lanes: usize,
    out: &mut [f64],
) -> bool {
    int3c2e_value_batch4_contract_aux_cached_impl(
        scratch,
        quartets,
        &bra_pairs.pairs,
        ket_pairs.map(|pairs| &pairs.pairs[..]),
        coefficients,
        nset,
        active_lanes,
        out,
        true,
    )
}

/// Run the coefficient-contracted bra HRR for one density set.
///
/// Keeping the lane-packed recurrence in a small always-inlined helper lets the
/// common `nset == 1 && active_lanes == 4` caller populate its first layer
/// without `from_fn` or set/lane conditionals, while the general multi-set path
/// retains the same recurrence and accumulation order.
#[inline(always)]
fn value_bra_hrr4<'a>(
    mut previous: &'a mut [V4],
    mut current: &'a mut [V4],
    tri_all: &[&[[usize; 3]]],
    la: usize,
    lb: usize,
    e_degree: usize,
    n_e: usize,
    ab: Vec3,
) -> &'a [V4] {
    for kb in 1..=lb {
        for (ibw, &bt) in tri_all[kb].iter().enumerate() {
            let axis = lower_axis(bt);
            let b1w = cart_index(dec(bt, axis));
            for &at in tri_all[la..=(e_degree - kb)].iter().copied().flatten() {
                let ae = addr(at);
                let a1e = addr(inc(at, axis));
                current[ibw * n_e + ae] = v4_add(
                    previous[b1w * n_e + a1e],
                    v4_scale(ab[axis], previous[b1w * n_e + ae]),
                );
            }
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn int3c2e_value_batch4_contract_aux_cached_impl(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &[PrimPair],
    ket_pairs: [&[PrimPair]; 4],
    coefficients: [&[f64]; 4],
    nset: usize,
    active_lanes: usize,
    out: &mut [f64],
    specialized_only: bool,
) -> bool {
    let [a0, b0, c0, d0] = quartets[0];
    let ne = a0.l + b0.l;
    let nf = c0.l + d0.l;
    let n_e = n_addr(ne);
    let n_f = n_addr(nf);
    let (na, nb, nc) = (n_cart(a0.l), n_cart(b0.l), n_cart(c0.l));
    let same_class = quartets.iter().all(|[a, b, c, d]| {
        a.l == a0.l
            && b.l == b0.l
            && c.l == c0.l
            && d.l == 0
            && a.center == a0.center
            && b.center == b0.center
            && c.l + d.l == nf
    });
    if !same_class
        || d0.l != 0
        || ne > 6
        || nf > 6
        || nset == 0
        || !(1..=4).contains(&active_lanes)
        || coefficients.iter().any(|values| values.len() != nc * nset)
        || out.len() != na * nb * nset
    {
        return false;
    }
    let ket = ket_pairs;
    let n_ket = ket[0].len();
    if ket.iter().any(|pairs| pairs.len() != n_ket) {
        return false;
    }
    let bra = [bra_pairs; 4];
    let f_base = tri_below(c0.l);
    debug_assert!(f_base + nc <= n_f);

    for lane in 0..active_lanes {
        ensure_len(&mut scratch.c_ef[lane], n_e * nset);
        scratch.c_ef[lane][..n_e * nset].fill(0.0);
    }
    let mut acc = AuxiliaryContractAcc4 {
        values: &mut scratch.c_ef,
        coefficients,
        n_e,
        f_base,
        nc,
        nset,
        active_lanes,
    };
    if !contract_value_class4_specialized_with(
        a0.l,
        b0.l,
        nf,
        bra,
        ket,
        &mut acc,
        &mut scratch.big4,
    ) {
        if specialized_only {
            return false;
        }
        contract_value_class4_with(ne, nf, bra, ket, &mut acc, &mut scratch.big4);
    }
    let EriBatch4Scratch {
        c_ef,
        value_hrr_prev4,
        value_hrr_cur4,
        ..
    } = scratch;
    let tri_all = cart_table();
    let ab = sub(a0.center, b0.center);
    let layer_len = n_cart(b0.l).saturating_mul(n_e);
    ensure_len_v4(value_hrr_prev4, layer_len);
    ensure_len_v4(value_hrr_cur4, layer_len);
    if nset == 1 && active_lanes == 4 {
        for ae in 0..n_e {
            value_hrr_prev4[ae] = [c_ef[0][ae], c_ef[1][ae], c_ef[2][ae], c_ef[3][ae]];
        }
        let previous = value_bra_hrr4(
            &mut value_hrr_prev4[..layer_len],
            &mut value_hrr_cur4[..layer_len],
            tri_all,
            a0.l,
            b0.l,
            ne,
            n_e,
            ab,
        );
        for (ib, &bt) in tri_all[b0.l].iter().enumerate() {
            let ibw = cart_index(bt);
            for (ia, &at) in tri_all[a0.l].iter().enumerate() {
                let values = previous[ibw * n_e + addr(at)];
                let target = ia * nb + ib;
                out[target] += values[0];
                out[target] += values[1];
                out[target] += values[2];
                out[target] += values[3];
            }
        }
        return true;
    }
    for set in 0..nset {
        for ae in 0..n_e {
            value_hrr_prev4[ae] = std::array::from_fn(|lane| {
                if lane < active_lanes {
                    c_ef[lane][set * n_e + ae]
                } else {
                    0.0
                }
            });
        }
        let previous = value_bra_hrr4(
            &mut value_hrr_prev4[..layer_len],
            &mut value_hrr_cur4[..layer_len],
            tri_all,
            a0.l,
            b0.l,
            ne,
            n_e,
            ab,
        );
        for (ib, &bt) in tri_all[b0.l].iter().enumerate() {
            let ibw = cart_index(bt);
            for (ia, &at) in tri_all[a0.l].iter().enumerate() {
                let values = previous[ibw * n_e + addr(at)];
                let ab_index = ia * nb + ib;
                let target = ab_index * nset + set;
                if active_lanes == 4 {
                    out[target] += values[0];
                    out[target] += values[1];
                    out[target] += values[2];
                    out[target] += values[3];
                } else {
                    for lane in 0..active_lanes {
                        out[target] += values[lane];
                    }
                }
            }
        }
    }
    true
}

/// Evaluate four 3-center orbital derivatives in lockstep.
///
/// This is the native counterpart of libcint's `int3c2e_ip1`, called by
/// `pyscf/df/grad/rhf.py::get_j`. One VRR builds the maximum bra class and its
/// extraction simultaneously contracts the ordinary, `2α`, and `2β` classes.
/// The inexpensive HRR then produces derivatives on the first two centers.
/// `out_a` and `out_b` are component-major `[3, na, nb, nc]` blocks.
///
/// Returns `false` without changing the outputs when the four lanes cannot use
/// the lockstep kernel. The caller can then use the shifted-integral fallback.
pub fn int3c2e_ip_batch4_into_scratch(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    out_a: &mut [&mut [f64]; 4],
    out_b: &mut [&mut [f64]; 4],
) -> bool {
    let [a0, b0, c0, d0] = quartets[0];
    let ne = a0.l + b0.l + 1;
    let nf = c0.l + d0.l;
    let same_class = quartets.iter().all(|[a, b, c, d]| {
        a.l == a0.l && b.l == b0.l && c.l == c0.l && d.l == 0 && c.l + d.l == nf
    });
    if !same_class || d0.l != 0 || ne > 7 || nf > 6 {
        return false;
    }
    let nblock = n_cart(a0.l) * n_cart(b0.l) * n_cart(c0.l);
    if out_a.iter().any(|out| out.len() < 3 * nblock)
        || out_b.iter().any(|out| out.len() < 3 * nblock)
    {
        return false;
    }

    let mut bra_pairs = std::mem::take(&mut scratch.bra_pairs);
    let mut ket_pairs = std::mem::take(&mut scratch.ket_pairs);
    for (lane, &[a, b, c, d]) in quartets.iter().enumerate() {
        build_pairs(&mut bra_pairs[lane], a, b);
        build_pairs(&mut ket_pairs[lane], c, d);
    }
    let n_bra = bra_pairs[0].len();
    let n_ket = ket_pairs[0].len();
    let lockstep =
        bra_pairs.iter().all(|p| p.len() == n_bra) && ket_pairs.iter().all(|p| p.len() == n_ket);
    if !lockstep {
        scratch.bra_pairs = bra_pairs;
        scratch.ket_pairs = ket_pairs;
        return false;
    }
    let bra = [
        &bra_pairs[0][..],
        &bra_pairs[1][..],
        &bra_pairs[2][..],
        &bra_pairs[3][..],
    ];
    let ket = [
        &ket_pairs[0][..],
        &ket_pairs[1][..],
        &ket_pairs[2][..],
        &ket_pairs[3][..],
    ];
    int3c2e_ip_batch4_core(scratch, quartets, bra, ket, out_a, out_b);
    scratch.bra_pairs = bra_pairs;
    scratch.ket_pairs = ket_pairs;
    true
}

/// Evaluate and immediately contract four cached 3-center derivative lanes.
///
/// Each lane returns `[A_x, A_y, A_z, B_x, B_y, B_z]` for the common
/// Cartesian orbital-density tile and its lane-local auxiliary coefficients.
/// The OS/VRR class build and HRR are shared with
/// [`int3c2e_ip_batch4_core`]; only the final derivative extraction changes.
/// Returns `false` without changing `out` under the same class/lockstep
/// conditions as the materialized entry, or when a contraction input has the
/// wrong Cartesian length.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn int3c2e_ip_batch4_contract6_cached(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &ShellPairData,
    ket_pairs: &PairStore,
    ket_slots: [usize; 4],
    density: &[f64],
    coefficients: [&[f64]; 4],
    active_lanes: usize,
    out: &mut [[f64; 6]; 4],
) -> bool {
    let [a0, b0, c0, d0] = quartets[0];
    let ne = a0.l + b0.l + 1;
    let nf = c0.l + d0.l;
    let same_class = quartets.iter().all(|[a, b, c, d]| {
        a.l == a0.l && b.l == b0.l && c.l == c0.l && d.l == 0 && c.l + d.l == nf
    });
    let (na, nb, nc) = (n_cart(a0.l), n_cart(b0.l), n_cart(c0.l));
    if !same_class
        || d0.l != 0
        || ne > 7
        || nf > 6
        || !(1..=4).contains(&active_lanes)
        || density.len() != na * nb
        || coefficients.iter().any(|values| values.len() != nc)
    {
        return false;
    }

    let ket = ket_slots.map(|slot| ket_pairs.get(slot));
    let n_ket = ket[0].len();
    if ket.iter().any(|pairs| pairs.len() != n_ket) {
        return false;
    }
    let bra = [&bra_pairs.pairs[..]; 4];
    int3c2e_ip_batch4_contracted_classes(
        scratch,
        a0.l,
        b0.l,
        nf,
        bra,
        ket,
        coefficients,
        [[true; 3]; 4],
        active_lanes,
    );

    let mut values = *out;
    for lane in 0..active_lanes {
        values[lane] = int3c2e_ip_batch4_contract6_hrr_lane(scratch, lane, quartets[lane], density);
    }
    *out = values;
    true
}

/// Add four coefficient-contracted derivative classes to caller-owned rows.
///
/// Each target offset identifies one cumulative bra row in all three outputs.
/// Several lanes can add to the same row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn int3c2e_ip_batch4_accumulate_classes_cached(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &ShellPairData,
    ket_pairs: &PairStore,
    ket_slots: [usize; 4],
    coefficients: [&[f64]; 4],
    active_lanes: usize,
    needs: [[bool; 3]; 4],
    target_offsets: [usize; 4],
    target_values: &mut [f64],
    target_a: &mut [f64],
    target_b: &mut [f64],
) -> bool {
    let [a0, b0, c0, d0] = quartets[0];
    let ne = a0.l + b0.l + 1;
    let nf = c0.l + d0.l;
    let n_e = n_addr(ne);
    let nc = n_cart(c0.l);
    let same_class = quartets.iter().all(|[a, b, c, d]| {
        a.l == a0.l && b.l == b0.l && c.l == c0.l && d.l == 0 && c.l + d.l == nf
    });
    let valid_targets = target_offsets[..active_lanes.min(4)].iter().all(|&start| {
        start.checked_add(n_e).is_some_and(|end| {
            end <= target_values.len() && end <= target_a.len() && end <= target_b.len()
        })
    });
    if !same_class
        || d0.l != 0
        || ne > 7
        || nf > 6
        || !(1..=4).contains(&active_lanes)
        || coefficients.iter().any(|values| values.len() != nc)
        || !valid_targets
    {
        return false;
    }

    let ket = ket_slots.map(|slot| ket_pairs.get(slot));
    let n_ket = ket[0].len();
    if ket.iter().any(|pairs| pairs.len() != n_ket) {
        return false;
    }
    let bra = [&bra_pairs.pairs[..]; 4];
    int3c2e_ip_batch4_contracted_classes(
        scratch,
        a0.l,
        b0.l,
        nf,
        bra,
        ket,
        coefficients,
        needs,
        active_lanes,
    );

    for (lane, &start) in target_offsets.iter().take(active_lanes).enumerate() {
        let end = start + n_e;
        for (target, source) in [
            (&mut target_values[start..end], &scratch.c_ef[lane][..]),
            (&mut target_a[start..end], &scratch.ip_a[lane][..]),
            (&mut target_b[start..end], &scratch.ip_b[lane][..]),
        ] {
            for (target, &source) in target.iter_mut().zip(source) {
                *target += source;
            }
        }
    }
    true
}

/// Build the transpose of bra HRR applied to one Cartesian density tile.
///
/// The twelve contiguous rows are A+/A-/B+/B- for xyz. Each row acts on the
/// cumulative derivative class. This is pair-local: once built, every
/// auxiliary-atom class for the same orbital pair reuses it.
pub(crate) fn int3c2e_ip_transposed_density_weights(
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    density: &[f64],
    weights: &mut Vec<f64>,
) -> bool {
    let ne = a.l + b.l + 1;
    if ne > 7 || density.len() != n_cart(a.l) * n_cart(b.l) {
        return false;
    }
    let n_e = n_addr(ne);
    ensure_len(weights, 12 * n_e);
    weights[..12 * n_e].fill(0.0);
    let a_components = cart_components_ref(a.l);
    let b_components = cart_components_ref(b.l);
    let ab = sub(a.center, b.center);

    #[inline(always)]
    fn choose(n: usize, k: usize) -> f64 {
        let k = k.min(n - k);
        (1..=k).fold(1usize, |value, i| value * (n + 1 - i) / i) as f64
    }

    #[inline(always)]
    fn power(value: f64, exponent: usize) -> f64 {
        (0..exponent).fold(1.0, |result, _| result * value)
    }

    #[inline(always)]
    fn add_hrr_transpose(
        row: &mut [f64],
        target_a: [usize; 3],
        target_b: [usize; 3],
        ab: [f64; 3],
        scale: f64,
    ) {
        for kx in 0..=target_b[0] {
            for ky in 0..=target_b[1] {
                for kz in 0..=target_b[2] {
                    let coefficient = choose(target_b[0], kx)
                        * choose(target_b[1], ky)
                        * choose(target_b[2], kz)
                        * power(ab[0], target_b[0] - kx)
                        * power(ab[1], target_b[1] - ky)
                        * power(ab[2], target_b[2] - kz);
                    let index = addr([target_a[0] + kx, target_a[1] + ky, target_a[2] + kz]);
                    row[index] += scale * coefficient;
                }
            }
        }
    }

    for (a_index, &a_power) in a_components.iter().enumerate() {
        for (b_index, &b_power) in b_components.iter().enumerate() {
            let d = density[a_index * b_components.len() + b_index];
            if d == 0.0 {
                continue;
            }
            for axis in 0..3 {
                let mut raised_a = a_power;
                raised_a[axis] += 1;
                add_hrr_transpose(
                    &mut weights[axis * n_e..(axis + 1) * n_e],
                    raised_a,
                    b_power,
                    ab,
                    d,
                );
                if a_power[axis] != 0 {
                    let mut lowered_a = a_power;
                    lowered_a[axis] -= 1;
                    add_hrr_transpose(
                        &mut weights[(3 + axis) * n_e..(4 + axis) * n_e],
                        lowered_a,
                        b_power,
                        ab,
                        -d * a_power[axis] as f64,
                    );
                }

                let mut raised_b = b_power;
                raised_b[axis] += 1;
                add_hrr_transpose(
                    &mut weights[(6 + axis) * n_e..(7 + axis) * n_e],
                    a_power,
                    raised_b,
                    ab,
                    d,
                );
                if b_power[axis] != 0 {
                    let mut lowered_b = b_power;
                    lowered_b[axis] -= 1;
                    add_hrr_transpose(
                        &mut weights[(9 + axis) * n_e..(10 + axis) * n_e],
                        a_power,
                        lowered_b,
                        ab,
                        -d * b_power[axis] as f64,
                    );
                }
            }
        }
    }
    true
}

/// Contract coefficient-contracted cumulative classes with pair-local
/// transpose-HRR density weights.
pub(crate) fn int3c2e_ip_contract6_transposed(
    weights: &[f64],
    values: &[f64],
    ip_a: &[f64],
    ip_b: &[f64],
) -> Option<[f64; 6]> {
    let n_e = values.len();
    if n_e == 0 || ip_a.len() != n_e || ip_b.len() != n_e || weights.len() < 12 * n_e {
        return None;
    }
    let dot = |row: usize, source: &[f64]| {
        weights[row * n_e..(row + 1) * n_e]
            .iter()
            .zip(source)
            .map(|(&weight, &value)| weight * value)
            .sum::<f64>()
    };
    Some(std::array::from_fn(|component| {
        let axis = component % 3;
        if component < 3 {
            dot(axis, ip_a) + dot(3 + axis, values)
        } else {
            dot(6 + axis, ip_b) + dot(9 + axis, values)
        }
    }))
}

/// Contract one caller-owned cumulative derivative class through bra HRR.
pub(crate) fn int3c2e_ip_contract6_hrr_cached(
    scratch: &mut EriBatch4Scratch,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    density: &[f64],
    values: &[f64],
    ip_a: &[f64],
    ip_b: &[f64],
) -> Option<[f64; 6]> {
    let ne = a.l + b.l + 1;
    let n_e = n_addr(ne);
    if ne > 7
        || density.len() != n_cart(a.l) * n_cart(b.l)
        || values.len() != n_e
        || ip_a.len() != n_e
        || ip_b.len() != n_e
    {
        return None;
    }
    let EriBatch4Scratch {
        raised,
        lowered,
        scalar,
        ..
    } = scratch;
    Some(int3c2e_ip_contract6_hrr(
        scalar, raised, lowered, a, b, density, values, ip_a, ip_b,
    ))
}

/// Build coefficient-contracted derivative classes at the final ket degree.
#[allow(clippy::too_many_arguments)]
fn int3c2e_ip_batch4_contracted_classes(
    scratch: &mut EriBatch4Scratch,
    la: usize,
    lb: usize,
    nf: usize,
    bra: [&[PrimPair]; 4],
    ket: [&[PrimPair]; 4],
    coefficients: [&[f64]; 4],
    needs: [[bool; 3]; 4],
    active_lanes: usize,
) {
    let ne = la + lb + 1;
    let n_e = n_addr(ne);
    let nc = n_cart(nf);
    let EriBatch4Scratch {
        c_ef,
        ip_a,
        ip_b,
        big4,
        ..
    } = scratch;
    for lane in 0..4 {
        ensure_len(&mut c_ef[lane], n_e);
        ensure_len(&mut ip_a[lane], n_e);
        ensure_len(&mut ip_b[lane], n_e);
        c_ef[lane].truncate(n_e);
        ip_a[lane].truncate(n_e);
        ip_b[lane].truncate(n_e);
        c_ef[lane].fill(0.0);
        ip_a[lane].fill(0.0);
        ip_b[lane].fill(0.0);
    }
    let mut acc = IpAuxiliaryContractAcc4 {
        values: c_ef,
        a: ip_a,
        b: ip_b,
        coefficients,
        needs,
        n_e,
        nc,
        active_lanes,
    };
    if !terminal::contract_derivative_class4_specialized_with(la, lb, nf, bra, ket, &mut acc, big4)
    {
        contract_value_class4_with(ne, nf, bra, ket, &mut acc, big4);
    }
}

/// Fused RI-J derivative extraction for one lane after auxiliary contraction.
#[cfg(test)]
fn int3c2e_ip_batch4_contract6_hrr_lane(
    scratch: &mut EriBatch4Scratch,
    lane: usize,
    [a, b, _c, d]: [ShellRef<'_>; 4],
    density: &[f64],
) -> [f64; 6] {
    debug_assert_eq!(d.l, 0);
    let n_e = n_addr(a.l + b.l + 1);
    let EriBatch4Scratch {
        c_ef,
        ip_a,
        ip_b,
        raised,
        lowered,
        scalar,
        ..
    } = scratch;
    debug_assert_eq!(c_ef[lane].len(), n_e);
    debug_assert_eq!(ip_a[lane].len(), n_e);
    debug_assert_eq!(ip_b[lane].len(), n_e);

    int3c2e_ip_contract6_hrr(
        scalar,
        raised,
        lowered,
        a,
        b,
        density,
        &c_ef[lane],
        &ip_a[lane],
        &ip_b[lane],
    )
}

#[allow(clippy::too_many_arguments)]
fn int3c2e_ip_contract6_hrr(
    scalar: &mut EriScratch,
    raised: &mut Vec<f64>,
    lowered: &mut Vec<f64>,
    a: ShellRef<'_>,
    b: ShellRef<'_>,
    density: &[f64],
    c_ef: &[f64],
    ip_a: &[f64],
    ip_b: &[f64],
) -> [f64; 6] {
    let EriScratch {
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        ..
    } = scalar;
    let tri_all = cart_table();
    let ab = sub(a.center, b.center);
    let unit_ket = [0.0; 3];
    let unit_coefficient = [1.0];
    let mut values = [0.0; 6];

    let up_len = n_cart(a.l + 1) * n_cart(b.l);
    ensure_len(raised, up_len);
    raised[..up_len].fill(0.0);
    hrr_and_scatter(
        a.l + 1,
        b.l,
        0,
        0,
        1,
        ip_a,
        ab,
        unit_ket,
        &mut raised[..up_len],
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        tri_all,
    );
    let down_a = if a.l > 0 {
        let len = n_cart(a.l - 1) * n_cart(b.l);
        ensure_len(lowered, len);
        lowered[..len].fill(0.0);
        hrr_and_scatter(
            a.l - 1,
            b.l,
            0,
            0,
            1,
            c_ef,
            ab,
            unit_ket,
            &mut lowered[..len],
            bra,
            bra_prev,
            bra_cur,
            ket_prev,
            ket_cur,
            tri_all,
        );
        Some(&lowered[..len])
    } else {
        None
    };
    values[..3].copy_from_slice(&contract_3c_center_derivative(
        a.l,
        1,
        n_cart(b.l),
        1,
        density,
        &unit_coefficient,
        &raised[..up_len],
        down_a,
    ));

    let up_len = n_cart(a.l) * n_cart(b.l + 1);
    ensure_len(raised, up_len);
    raised[..up_len].fill(0.0);
    hrr_and_scatter(
        a.l,
        b.l + 1,
        0,
        0,
        1,
        ip_b,
        ab,
        unit_ket,
        &mut raised[..up_len],
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        tri_all,
    );
    let down_b = if b.l > 0 {
        let len = n_cart(a.l) * n_cart(b.l - 1);
        ensure_len(lowered, len);
        lowered[..len].fill(0.0);
        hrr_and_scatter(
            a.l,
            b.l - 1,
            0,
            0,
            1,
            c_ef,
            ab,
            unit_ket,
            &mut lowered[..len],
            bra,
            bra_prev,
            bra_cur,
            ket_prev,
            ket_cur,
            tri_all,
        );
        Some(&lowered[..len])
    } else {
        None
    };
    values[3..].copy_from_slice(&contract_3c_center_derivative(
        b.l,
        n_cart(a.l),
        1,
        1,
        density,
        &unit_coefficient,
        &raised[..up_len],
        down_b,
    ));
    values
}

/// Contract one shifted 3-center center derivative in original `[a,b,c]`
/// element order, matching the materialized RI-J contraction exactly.
#[allow(clippy::too_many_arguments)]
fn contract_3c_center_derivative(
    l: usize,
    outer: usize,
    inner: usize,
    nc: usize,
    density: &[f64],
    coefficients: &[f64],
    raised: &[f64],
    lowered: Option<&[f64]>,
) -> [f64; 3] {
    let components = cart_components_ref(l);
    let nl = n_cart(l);
    let np1 = n_cart(l + 1);
    let nm1 = l.checked_sub(1).map_or(0, n_cart);
    debug_assert_eq!(density.len() * nc, outer * nl * inner);
    debug_assert_eq!(coefficients.len(), nc);
    debug_assert_eq!(raised.len(), outer * np1 * inner);
    debug_assert!(l == 0 || lowered.is_some_and(|values| values.len() == outer * nm1 * inner));

    std::array::from_fn(|axis| {
        let mut acc = 0.0;
        let orbital_inner = inner / nc;
        for o in 0..outer {
            for (component_index, &component) in components.iter().enumerate() {
                let mut raised_component = component;
                raised_component[axis] += 1;
                let raised_index = cart_index(raised_component);
                let power = component[axis];
                let lowered_index = (power > 0).then(|| {
                    let mut lowered_component = component;
                    lowered_component[axis] -= 1;
                    cart_index(lowered_component)
                });
                for orbital_index in 0..orbital_inner {
                    let density_index = (o * nl + component_index) * orbital_inner + orbital_index;
                    let s0 = orbital_index * nc;
                    for auxiliary_index in 0..nc {
                        let s = s0 + auxiliary_index;
                        let mut derivative = raised[(o * np1 + raised_index) * inner + s];
                        if let Some(index) = lowered_index {
                            derivative -=
                                power as f64 * lowered.unwrap()[(o * nm1 + index) * inner + s];
                        }
                        acc += density[density_index] * coefficients[auxiliary_index] * derivative;
                    }
                }
            }
        }
        acc
    })
}

/// Fill the contracted ordinary, `2α`, and `2β` classes shared by the
/// materialized and six-scalar `int3c2e_ip1` extraction paths.
fn int3c2e_ip_batch4_classes(
    scratch: &mut EriBatch4Scratch,
    ne: usize,
    nf: usize,
    bra: [&[PrimPair]; 4],
    ket: [&[PrimPair]; 4],
) {
    let n_e = n_addr(ne);
    let n_f = n_addr(nf);
    for lane in 0..4 {
        ensure_len(&mut scratch.c_ef[lane], n_e * n_f);
        ensure_len(&mut scratch.ip_a[lane], n_e * n_f);
        ensure_len(&mut scratch.ip_b[lane], n_e * n_f);
        scratch.c_ef[lane][..n_e * n_f].fill(0.0);
        scratch.ip_a[lane][..n_e * n_f].fill(0.0);
        scratch.ip_b[lane][..n_e * n_f].fill(0.0);
    }
    let [v0, v1, v2, v3] = &mut scratch.c_ef;
    let [a0, a1, a2, a3] = &mut scratch.ip_a;
    let [b0, b1, b2, b3] = &mut scratch.ip_b;
    let mut values = [
        &mut v0[..n_e * n_f],
        &mut v1[..n_e * n_f],
        &mut v2[..n_e * n_f],
        &mut v3[..n_e * n_f],
    ];
    let mut da = [
        &mut a0[..n_e * n_f],
        &mut a1[..n_e * n_f],
        &mut a2[..n_e * n_f],
        &mut a3[..n_e * n_f],
    ];
    let mut db = [
        &mut b0[..n_e * n_f],
        &mut b1[..n_e * n_f],
        &mut b2[..n_e * n_f],
        &mut b3[..n_e * n_f],
    ];
    macro_rules! small {
        ($ne:literal, $nf:literal) => {
            contract_ip_class4::<$ne, $nf>(bra, ket, &mut values, &mut da, &mut db)
        };
    }
    macro_rules! big {
        ($ne:literal, $nf:literal) => {
            contract_ip_class_big4::<$ne, $nf>(
                bra,
                ket,
                &mut values,
                &mut da,
                &mut db,
                &mut scratch.big4,
            )
        };
    }
    macro_rules! row_small {
        ($ne:literal) => {
            match nf {
                0 => small!($ne, 0),
                1 => small!($ne, 1),
                2 => small!($ne, 2),
                3 => small!($ne, 3),
                4 => big!($ne, 4),
                5 => big!($ne, 5),
                6 => big!($ne, 6),
                _ => unreachable!(),
            }
        };
    }
    macro_rules! row_big {
        ($ne:literal) => {
            match nf {
                0 => big!($ne, 0),
                1 => big!($ne, 1),
                2 => big!($ne, 2),
                3 => big!($ne, 3),
                4 => big!($ne, 4),
                5 => big!($ne, 5),
                6 => big!($ne, 6),
                _ => unreachable!(),
            }
        };
    }
    match ne {
        1 => row_small!(1),
        2 => row_small!(2),
        3 => row_small!(3),
        4 => row_big!(4),
        5 => row_big!(5),
        6 => row_big!(6),
        7 => row_big!(7),
        _ => unreachable!(),
    }
}

/// Run the shared post-contraction HRR for one lane and expose each first-two
/// center's raised/lowered blocks to an extraction callback.
fn int3c2e_ip_batch4_hrr_lane(
    scratch: &mut EriBatch4Scratch,
    lane: usize,
    [a, b, c, d]: [ShellRef<'_>; 4],
    mut extract: impl FnMut(usize, usize, usize, usize, &[f64], Option<&[f64]>),
) {
    let n_f = n_addr(c.l + d.l);
    let EriBatch4Scratch {
        c_ef,
        ip_a,
        ip_b,
        raised,
        lowered,
        scalar,
        ..
    } = scratch;
    let EriScratch {
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        ..
    } = scalar;
    let tri_all = cart_table();
    let ab = sub(a.center, b.center);
    let cd = sub(c.center, d.center);

    let up_len = n_cart(a.l + 1) * n_cart(b.l) * n_cart(c.l);
    ensure_len(raised, up_len);
    raised[..up_len].fill(0.0);
    hrr_and_scatter(
        a.l + 1,
        b.l,
        c.l,
        d.l,
        n_f,
        &ip_a[lane],
        ab,
        cd,
        &mut raised[..up_len],
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        tri_all,
    );
    let down_a = if a.l > 0 {
        let len = n_cart(a.l - 1) * n_cart(b.l) * n_cart(c.l);
        ensure_len(lowered, len);
        lowered[..len].fill(0.0);
        hrr_and_scatter(
            a.l - 1,
            b.l,
            c.l,
            d.l,
            n_f,
            &c_ef[lane],
            ab,
            cd,
            &mut lowered[..len],
            bra,
            bra_prev,
            bra_cur,
            ket_prev,
            ket_cur,
            tri_all,
        );
        Some(&lowered[..len])
    } else {
        None
    };
    extract(
        0,
        a.l,
        1,
        n_cart(b.l) * n_cart(c.l),
        &raised[..up_len],
        down_a,
    );

    let up_len = n_cart(a.l) * n_cart(b.l + 1) * n_cart(c.l);
    ensure_len(raised, up_len);
    raised[..up_len].fill(0.0);
    hrr_and_scatter(
        a.l,
        b.l + 1,
        c.l,
        d.l,
        n_f,
        &ip_b[lane],
        ab,
        cd,
        &mut raised[..up_len],
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        tri_all,
    );
    let down_b = if b.l > 0 {
        let len = n_cart(a.l) * n_cart(b.l - 1) * n_cart(c.l);
        ensure_len(lowered, len);
        lowered[..len].fill(0.0);
        hrr_and_scatter(
            a.l,
            b.l - 1,
            c.l,
            d.l,
            n_f,
            &c_ef[lane],
            ab,
            cd,
            &mut lowered[..len],
            bra,
            bra_prev,
            bra_cur,
            ket_prev,
            ket_cur,
            tri_all,
        );
        Some(&lowered[..len])
    } else {
        None
    };
    extract(1, b.l, n_cart(a.l), n_cart(c.l), &raised[..up_len], down_b);
}

#[allow(clippy::too_many_arguments)]
fn int3c2e_ip_batch4_core(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra: [&[PrimPair]; 4],
    ket: [&[PrimPair]; 4],
    out_a: &mut [&mut [f64]; 4],
    out_b: &mut [&mut [f64]; 4],
) {
    let [a0, b0, c0, d0] = quartets[0];
    let ne = a0.l + b0.l + 1;
    let nf = c0.l + d0.l;
    int3c2e_ip_batch4_classes(scratch, ne, nf, bra, ket);

    for (lane, &quartet) in quartets.iter().enumerate() {
        let [a, b, c, _] = quartet;
        let nblock = n_cart(a.l) * n_cart(b.l) * n_cart(c.l);
        let out_a = &mut out_a[lane];
        let out_b = &mut out_b[lane];
        int3c2e_ip_batch4_hrr_lane(
            scratch,
            lane,
            quartet,
            |position, l, outer, inner, raised, lowered| {
                let out = if position == 0 {
                    &mut **out_a
                } else {
                    &mut **out_b
                };
                for axis in 0..3 {
                    accumulate_center_derivative(
                        AxisDeriv {
                            l,
                            cart_axis: axis,
                            outer,
                            inner,
                        },
                        1.0,
                        raised,
                        lowered,
                        &mut out[axis * nblock..(axis + 1) * nblock],
                    );
                }
            },
        );
    }
}

/// Evaluate **four shell quartets in lockstep** — `quartets[lane] = [a, b, c, d]`
/// — accumulating each lane's contracted Cartesian block into `outs[lane]`
/// (same layout/contract as [`coulomb_shell_into`]).
///
/// All four quartets must share the VRR shape `(ne, nf) = (la+lb, lc+ld)` with
/// `ne, nf ≤ 6`, and have equal surviving bra and ket pair
/// counts (see [`surviving_pair_count`]) so the lanes run the primitive loop in
/// true lockstep. Quartets violating that (which a class-bucketing driver never
/// sends) are evaluated through the scalar path instead — same values either
/// way: each lane's result is **bit-identical** to a [`coulomb_shell_into`]
/// call for that quartet.
///
/// # Panics
/// Panics (in debug builds) if any `l > MAX_L` or any `outs[lane]` is too short.
pub fn coulomb_shell_batch4_into_scratch(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    outs: &mut [&mut [f64]; 4],
) {
    // Build the per-lane pair lists into the reused buffers (moved out for the
    // duration of the core call, like the scalar entry), then run the shared
    // core on borrowed slices.
    let mut bra_pairs = std::mem::take(&mut scratch.bra_pairs);
    let mut ket_pairs = std::mem::take(&mut scratch.ket_pairs);
    for (lane, &[a, b, c, d]) in quartets.iter().enumerate() {
        build_pairs(&mut bra_pairs[lane], a, b);
        build_pairs(&mut ket_pairs[lane], c, d);
    }
    let bra = [
        &bra_pairs[0][..],
        &bra_pairs[1][..],
        &bra_pairs[2][..],
        &bra_pairs[3][..],
    ];
    let ket = [
        &ket_pairs[0][..],
        &ket_pairs[1][..],
        &ket_pairs[2][..],
        &ket_pairs[3][..],
    ];
    coulomb_shell_batch4_core(scratch, quartets, bra, ket, outs, false);
    scratch.bra_pairs = bra_pairs;
    scratch.ket_pairs = ket_pairs;
}

/// Like [`coulomb_shell_batch4_into_scratch`] but with each lane's bra/ket
/// primitive-pair data supplied by the caller (precomputed once per shell pair
/// across a dense build, see [`ShellPairData`]). Bit-identical to the
/// self-building entry: same pair values and order, only computed elsewhere.
///
/// # Panics
/// Panics (in debug builds) if any `l > MAX_L` or any `outs[lane]` is too short.
pub fn coulomb_shell_batch4_pairs_into_scratch(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: [&ShellPairData; 4],
    ket_pairs: [&ShellPairData; 4],
    outs: &mut [&mut [f64]; 4],
) {
    coulomb_shell_batch4_core(
        scratch,
        quartets,
        bra_pairs.map(|p| &p.pairs[..]),
        ket_pairs.map(|p| &p.pairs[..]),
        outs,
        false,
    );
}

/// Evaluate four lanes using the caller's packed primitive-pair stores.
/// The RI replay owner supplies one common bra slot and four auxiliary slots,
/// preserving each slot's preselection and contraction order.
pub(crate) fn coulomb_shell_batch4_pair_store_into_scratch(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra_pairs: &PairStore,
    bra_slot: usize,
    ket_pairs: &PairStore,
    ket_slots: [usize; 4],
    outs: &mut [&mut [f64]; 4],
) {
    coulomb_shell_batch4_core(
        scratch,
        quartets,
        [bra_pairs.get(bra_slot); 4],
        ket_slots.map(|slot| ket_pairs.get(slot)),
        outs,
        quartets.iter().all(|quartet| quartet[3].l == 0),
    );
}

/// The 4-lane batch kernel shared by the self-building and borrowed-pairs
/// entries. Lanes that violate the lockstep contract (mismatched VRR shape,
/// `ne`/`nf > 6`, or unequal pair counts — which a class-bucketing driver never
/// sends) drain through the scalar core with the same pair lists.
fn coulomb_shell_batch4_core(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra: [&[PrimPair]; 4],
    ket: [&[PrimPair]; 4],
    outs: &mut [&mut [f64]; 4],
    final_degree_only: bool,
) {
    let [a0, b0, c0, d0] = quartets[0];
    let ne = a0.l + b0.l;
    let nf = c0.l + d0.l;
    let lanes_match = quartets
        .iter()
        .all(|[a, b, c, d]| a.l + b.l == ne && c.l + d.l == nf);
    let n_bra = bra[0].len();
    let n_ket = ket[0].len();
    let lockstep = lanes_match
        && ne <= 6
        && nf <= 6
        && bra.iter().all(|p| p.len() == n_bra)
        && ket.iter().all(|p| p.len() == n_ket);
    if !lockstep {
        for (lane, &[a, b, c, d]) in quartets.iter().enumerate() {
            coulomb_shell_core(
                &mut scratch.scalar,
                a,
                b,
                c,
                d,
                bra[lane],
                ket[lane],
                outs[lane],
            );
        }
        return;
    }
    value_batch(scratch, quartets, bra, ket, outs, final_degree_only, 4);
}

#[allow(clippy::too_many_arguments)]
fn value_batch(
    scratch: &mut EriBatch4Scratch,
    quartets: &[[ShellRef<'_>; 4]; 4],
    bra: [&[PrimPair]; 4],
    ket: [&[PrimPair]; 4],
    outs: &mut [&mut [f64]; 4],
    final_degree_only: bool,
    active: usize,
) {
    let [a, b, c, d] = quartets[0];
    let (ne, nf) = (a.l + b.l, c.l + d.l);
    // (ss|ss): the 4-lane fast path (no VRR/HRR scaffolding, like the scalar
    // fast path).
    if ne + nf == 0 {
        contract_ssss4(bra, ket, &mut outs[..active]);
        return;
    }

    let n_e = n_addr(ne);
    let n_f = n_addr(nf);
    for lane in 0..4 {
        ensure_len(&mut scratch.c_ef[lane], n_e * n_f);
        scratch.c_ef[lane][..n_e * n_f].fill(0.0);
    }
    {
        let [c0, c1, c2, c3] = &mut scratch.c_ef;
        let big4 = &mut scratch.big4;
        let mut c_ef: [&mut [f64]; 4] = [
            &mut c0[..n_e * n_f],
            &mut c1[..n_e * n_f],
            &mut c2[..n_e * n_f],
            &mut c3[..n_e * n_f],
        ];
        if final_degree_only {
            debug_assert!(quartets.iter().all(|quartet| quartet[3].l == 0));
            let mut acc = FinalValueAcc4 { values: &mut c_ef };
            contract_value_class4_with(ne, nf, bra, ket, &mut acc, big4);
        } else {
            match (ne, nf) {
                (0, 1) => contract_class4::<0, 1>(bra, ket, &mut c_ef),
                (1, 0) => contract_class4::<1, 0>(bra, ket, &mut c_ef),
                (1, 1) => contract_class4::<1, 1>(bra, ket, &mut c_ef),
                (0, 2) => contract_class4::<0, 2>(bra, ket, &mut c_ef),
                (2, 0) => contract_class4::<2, 0>(bra, ket, &mut c_ef),
                (1, 2) => contract_class4::<1, 2>(bra, ket, &mut c_ef),
                (2, 1) => contract_class4::<2, 1>(bra, ket, &mut c_ef),
                (2, 2) => contract_class4::<2, 2>(bra, ket, &mut c_ef),
                (0, 3) => contract_class4::<0, 3>(bra, ket, &mut c_ef),
                (3, 0) => contract_class4::<3, 0>(bra, ket, &mut c_ef),
                (1, 3) => contract_class4::<1, 3>(bra, ket, &mut c_ef),
                (3, 1) => contract_class4::<3, 1>(bra, ket, &mut c_ef),
                (2, 3) => contract_class4::<2, 3>(bra, ket, &mut c_ef),
                (3, 2) => contract_class4::<3, 2>(bra, ket, &mut c_ef),
                (3, 3) => contract_class4::<3, 3>(bra, ket, &mut c_ef),
                // d/f classes (one of ne/nf in 4..=6): 4-lane d/f kernel.
                (0, 4) => contract_class_big4::<0, 4>(bra, ket, &mut c_ef, big4),
                (0, 5) => contract_class_big4::<0, 5>(bra, ket, &mut c_ef, big4),
                (0, 6) => contract_class_big4::<0, 6>(bra, ket, &mut c_ef, big4),
                (1, 4) => contract_class_big4::<1, 4>(bra, ket, &mut c_ef, big4),
                (1, 5) => contract_class_big4::<1, 5>(bra, ket, &mut c_ef, big4),
                (1, 6) => contract_class_big4::<1, 6>(bra, ket, &mut c_ef, big4),
                (2, 4) => contract_class_big4::<2, 4>(bra, ket, &mut c_ef, big4),
                (2, 5) => contract_class_big4::<2, 5>(bra, ket, &mut c_ef, big4),
                (2, 6) => contract_class_big4::<2, 6>(bra, ket, &mut c_ef, big4),
                (3, 4) => contract_class_big4::<3, 4>(bra, ket, &mut c_ef, big4),
                (3, 5) => contract_class_big4::<3, 5>(bra, ket, &mut c_ef, big4),
                (3, 6) => contract_class_big4::<3, 6>(bra, ket, &mut c_ef, big4),
                (4, 0) => contract_class_big4::<4, 0>(bra, ket, &mut c_ef, big4),
                (4, 1) => contract_class_big4::<4, 1>(bra, ket, &mut c_ef, big4),
                (4, 2) => contract_class_big4::<4, 2>(bra, ket, &mut c_ef, big4),
                (4, 3) => contract_class_big4::<4, 3>(bra, ket, &mut c_ef, big4),
                (4, 4) => contract_class_big4::<4, 4>(bra, ket, &mut c_ef, big4),
                (4, 5) => contract_class_big4::<4, 5>(bra, ket, &mut c_ef, big4),
                (4, 6) => contract_class_big4::<4, 6>(bra, ket, &mut c_ef, big4),
                (5, 0) => contract_class_big4::<5, 0>(bra, ket, &mut c_ef, big4),
                (5, 1) => contract_class_big4::<5, 1>(bra, ket, &mut c_ef, big4),
                (5, 2) => contract_class_big4::<5, 2>(bra, ket, &mut c_ef, big4),
                (5, 3) => contract_class_big4::<5, 3>(bra, ket, &mut c_ef, big4),
                (5, 4) => contract_class_big4::<5, 4>(bra, ket, &mut c_ef, big4),
                (5, 5) => contract_class_big4::<5, 5>(bra, ket, &mut c_ef, big4),
                (5, 6) => contract_class_big4::<5, 6>(bra, ket, &mut c_ef, big4),
                (6, 0) => contract_class_big4::<6, 0>(bra, ket, &mut c_ef, big4),
                (6, 1) => contract_class_big4::<6, 1>(bra, ket, &mut c_ef, big4),
                (6, 2) => contract_class_big4::<6, 2>(bra, ket, &mut c_ef, big4),
                (6, 3) => contract_class_big4::<6, 3>(bra, ket, &mut c_ef, big4),
                (6, 4) => contract_class_big4::<6, 4>(bra, ket, &mut c_ef, big4),
                (6, 5) => contract_class_big4::<6, 5>(bra, ket, &mut c_ef, big4),
                (6, 6) => contract_class_big4::<6, 6>(bra, ket, &mut c_ef, big4),
                _ => unreachable!("guarded above"),
            }
        }
    }

    // Per-lane HRR + scatter, exactly the scalar tail of
    // [`coulomb_shell_into_scratch`].
    let EriScratch {
        bra,
        bra_prev,
        bra_cur,
        ket_prev,
        ket_cur,
        ..
    } = &mut scratch.scalar;
    let tri_all = cart_table();
    for (lane, &[a, b, c, d]) in quartets[..active].iter().enumerate() {
        let ab = sub(a.center, b.center);
        let cd = sub(c.center, d.center);
        hrr_and_scatter(
            a.l,
            b.l,
            c.l,
            d.l,
            n_f,
            &scratch.c_ef[lane],
            ab,
            cd,
            outs[lane],
            bra,
            bra_prev,
            bra_cur,
            ket_prev,
            ket_cur,
            tri_all,
        );
    }
}

fn rolling_offsets(
    ne: usize,
    nf: usize,
    offsets: &mut Vec<usize>,
    slabs: &mut Vec<usize>,
) -> usize {
    let n_e = n_addr(ne);
    ensure_usize(slabs, nf + 1);
    ensure_usize(offsets, (nf + 1) * n_e);
    let mut maximum = 0;
    for (k, slab) in slabs[..=nf].iter_mut().enumerate() {
        let mut length = 0;
        let mut ae = 0;
        for de in 0..=ne {
            let width = ne + nf - de - k + 1;
            for _ in 0..n_cart(de) {
                offsets[k * n_e + ae] = length;
                ae += 1;
                length += width;
            }
        }
        *slab = length;
        maximum = maximum.max(n_cart(k) * length);
    }
    maximum
}

#[derive(Clone, Copy, Debug, Default)]
struct Rolling4(V4);

impl std::ops::Add for Rolling4 {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(v4_add(self.0, other.0))
    }
}

impl std::ops::Sub for Rolling4 {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self(v4_sub(self.0, other.0))
    }
}

impl std::ops::Mul for Rolling4 {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self(v4_mul(self.0, other.0))
    }
}

trait RollingValue:
    Copy + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self> + std::ops::Mul<Output = Self>
{
    fn scaled(self, factor: f64) -> Self;
}

impl RollingValue for f64 {
    fn scaled(self, factor: f64) -> Self {
        factor * self
    }
}

impl RollingValue for Rolling4 {
    fn scaled(self, factor: f64) -> Self {
        Self(v4_scale(factor, self.0))
    }
}

/// Build `[e0|f0]^(m)` for one primitive quartet by **m-marching** over the `f`
/// degree and accumulate `scale · [e0|f0]^(0)` into the contracted `c_ef` table.
///
/// Algebraically identical to the former full-table VRR (same OS recurrences, same
/// term order). `levels` holds 3 rolling `f`-degree levels in slots
/// `k % 3`, each `maxlevel` long; within slot `k`, element `[e0|f0]^(m)` for the
/// `f`-component with local index `lf` (= `cart_index(f)`) lives at
/// `(k%3)·maxlevel + lf·slab[k] + eoff[k][addr(e)] + m`. The `m`-rows are
/// triangle-packed (`m ∈ 0..=(l_total−de−k)`), so the full `[e0|f0]^(m)` table is
/// never resident. Each level's `m=0` slice is extracted into `c_ef` before its
/// buffer is recycled.
#[allow(clippy::too_many_arguments)]
fn vrr_primitive(
    p: f64,
    q: f64,
    pc: Vec3,
    qc: Vec3,
    kab: f64,
    kcd: f64,
    pa: Vec3,    // P − A  (bra pair, precomputed)
    qcen: Vec3,  // Q − C  (ket pair, precomputed)
    inv_2p: f64, // 1/(2p) (bra pair, precomputed)
    inv_2q: f64, // 1/(2q) (ket pair, precomputed)
    ne: usize,
    nf: usize,
    l_total: usize,
    n_e: usize,
    n_f: usize,
    maxlevel: usize,
    eoff: &[usize],
    slab: &[usize],
    tri: &[&[[usize; 3]]],
    levels: &mut [f64],
    scale: f64,
    erfc_omega: Option<f64>,
    c_ef: &mut [f64],
) {
    let pq = p + q;
    let rho = p * q / pq;
    let pq_vec = sub(pc, qc); // P − Q
    let t = rho * norm2(pq_vec);
    let w = [
        (p * pc[0] + q * qc[0]) / pq,
        (p * pc[1] + q * qc[1]) / pq,
        (p * pc[2] + q * qc[2]) / pq,
    ];
    // `pa` (P−A) and `qcen` (Q−C) are now passed in (pure per-pair).
    let wp = sub(w, pc); // W − P
    let wq = sub(w, qc); // W − Q

    use std::f64::consts::PI;
    let pref = 2.0 * PI * PI * PI.sqrt() / (p * q * pq.sqrt()) * kab * kcd;
    let mut fm = [0.0f64; 4 * MAX_L + 1];
    match erfc_omega {
        None => boys_array(l_total, t, &mut fm[..=l_total]),
        Some(omega) => boys_array_erfc(l_total, t, rho, omega, &mut fm[..=l_total]),
    }
    for m in 0..=l_total {
        levels[m] = pref * fm[m];
    }

    debug_assert_eq!((n_e, n_f), (n_addr(ne), n_addr(nf)));
    rolling_vrr(
        pa,
        qcen,
        wp,
        wq,
        inv_2p,
        inv_2q,
        0.5 / pq,
        q / pq,
        p / pq,
        ne,
        nf,
        maxlevel,
        eoff,
        slab,
        tri,
        levels,
        scale,
        c_ef,
    );
}

#[allow(clippy::too_many_arguments)]
fn rolling_vrr<T: RollingValue>(
    pa: [T; 3],
    qcen: [T; 3],
    wp: [T; 3],
    wq: [T; 3],
    inv_2p: T,
    inv_2q: T,
    inv_2pq: T,
    q_over_pq: T,
    p_over_pq: T,
    ne: usize,
    nf: usize,
    maxlevel: usize,
    eoff: &[usize],
    slab: &[usize],
    tri: &[&[[usize; 3]]],
    levels: &mut [T],
    scale: T,
    c_ef: &mut [T],
) {
    let (n_e, n_f) = (n_addr(ne), n_addr(nf));
    let l_total = ne + nf;
    // Phase A — bra ladder (f-degree 0, level 0): build [e0|00]^(m) by raising e.
    // Level 0 lives in slot 0, f-component 0, so the buffer offset of `[e0|00]^(m)`
    // is `eoff0[addr(e)] + m`; the `e`-offsets are hoisted out of the hot m-loop.
    let eoff0 = &eoff[..n_e];
    for (na, &te_list) in tri.iter().enumerate().take(ne + 1).skip(1) {
        for &te in te_list {
            let i = lower_axis(te);
            let s1a = addr(dec(te, i));
            let mmax = l_total - na;
            let coef2 = inv_2p.scaled((te[i] - 1) as f64);
            let has2 = te[i] >= 2;
            let s1_0 = eoff0[s1a];
            let s2_0 = if has2 {
                eoff0[addr(dec(dec(te, i), i))]
            } else {
                0
            };
            let dst_0 = eoff0[addr(te)];
            for m in 0..=mmax {
                let mut v = pa[i] * levels[s1_0 + m] + wp[i] * levels[s1_0 + m + 1];
                if has2 {
                    v = v + coef2 * (levels[s2_0 + m] - q_over_pq * levels[s2_0 + m + 1]);
                }
                levels[dst_0 + m] = v;
            }
        }
    }
    // Extract level 0 (f = [0,0,0], local 0, addr 0): contract m = 0.
    for ae in 0..n_e {
        let ef = ae * n_f;
        c_ef[ef] = c_ef[ef] + scale * levels[eoff0[ae]];
    }

    // Phase B — ket raise: march f-degree k = 1..=nf, keeping levels {k, k−1, k−2}.
    // Slot/slab/eoff for the three active levels are hoisted out of the hot loops; the
    // m-loop touches only `levels[base + m]` (base computed once per (tf, te)), matching
    // the former full-table inner-loop cost. The k−2 level is read only when the axis
    // power `tf[j] ≥ 2` (which forces k ≥ 2), so its `k−2` indices never underflow.
    for k in 1..=nf {
        let slot_k = (k % 3) * maxlevel;
        let slot_k1 = ((k - 1) % 3) * maxlevel;
        let (slab_k, slab_k1) = (slab[k], slab[k - 1]);
        let eoff_k = &eoff[k * n_e..];
        let eoff_k1 = &eoff[(k - 1) * n_e..];
        let (slot_k2, slab_k2, eoff_k2): (usize, usize, &[usize]) = if k >= 2 {
            (
                ((k - 2) % 3) * maxlevel,
                slab[k - 2],
                &eoff[(k - 2) * n_e..],
            )
        } else {
            (0, 0, &[])
        };
        for &tf in tri[k] {
            let j = lower_axis(tf);
            let f1 = dec(tf, j);
            let lf1 = cart_index(f1); // local index in level k−1
            let coef2 = inv_2q.scaled((tf[j] - 1) as f64);
            let has2 = tf[j] >= 2;
            let lf2 = if has2 { cart_index(dec(f1, j)) } else { 0 }; // level k−2
            let lf = cart_index(tf); // local index in level k
            let sk = slot_k + lf * slab_k;
            let sk1 = slot_k1 + lf1 * slab_k1;
            let sk2 = slot_k2 + lf2 * slab_k2;
            for (nadeg, &te_list) in tri.iter().enumerate().take(ne + 1) {
                for &te in te_list {
                    let ea = addr(te);
                    // cross term e_j/2(p+q) · [e−1_j,0|f−1_j,0]^(m+1)
                    let has_cross = te[j] >= 1;
                    let (cross_coef, cross_0) = if has_cross {
                        (
                            inv_2pq.scaled(te[j] as f64),
                            sk1 + eoff_k1[addr(dec(te, j))],
                        )
                    } else {
                        (inv_2pq, 0)
                    };
                    let mmax = l_total - nadeg - k;
                    let dst_0 = sk + eoff_k[ea];
                    let src1_0 = sk1 + eoff_k1[ea];
                    let src2_0 = if has2 { sk2 + eoff_k2[ea] } else { 0 };
                    for m in 0..=mmax {
                        let mut v = qcen[j] * levels[src1_0 + m] + wq[j] * levels[src1_0 + m + 1];
                        if has2 {
                            v = v + coef2
                                * (levels[src2_0 + m] - p_over_pq * levels[src2_0 + m + 1]);
                        }
                        if has_cross {
                            v = v + cross_coef * levels[cross_0 + m + 1];
                        }
                        levels[dst_0 + m] = v;
                    }
                }
            }
        }
        // Extract level k: contract each f-component's m = 0 slice into c_ef.
        for &tf in tri[k] {
            let lf = cart_index(tf);
            let af = addr(tf);
            for ae in 0..n_e {
                let ef = ae * n_f + af;
                let source = slot_k + lf * slab_k + eoff_k[ae];
                c_ef[ef] = c_ef[ef] + scale * levels[source];
            }
        }
    }
}

/// HRR in contracted space (bra `A→B`, then ket `C→D`) followed by scatter into
/// the row-major output block.
///
/// Flat-array HGP horizontal recurrence, replacing the earlier
/// HashMap memoisation. The recurrence math is unchanged — same `lower_axis`
/// choice, same `(A−B)/(C−D)` geometric shifts, same `[raised] + shift·[same]`
/// term order. Only the storage changes: contiguous arrays indexed
/// by `addr` / [`cart_index`] instead of hashed `(triple,…)` keys.
///
/// The bra recurrence `(a,b|f) = (a+1_i,b−1_i|f) + (A−B)_i (a,b−1_i|f)` (axis
/// `i = lower_axis(b)`) is built by ascending `b`-degree with two rolling layers,
/// independently per ket index `f` (a spectator), into the `bra` intermediate.
/// The ket recurrence `(ab|c,d) = (ab|c+1_j,d−1_j) + (C−D)_j (ab|c,d−1_j)` is the
/// symmetric pass over `c,d`, run per `(a,b)` output pair and scattered into `out`.
/// Resident scratch is `O(na·nb·nf_range)` for the bra intermediate plus two small
/// rolling layers — never the dense `(a,b,f)`/`(a,b,c,d)` key space.
#[allow(clippy::too_many_arguments)]
fn hrr_and_scatter<'a>(
    la: usize,
    lb: usize,
    lc: usize,
    ld: usize,
    n_f: usize,
    c_ef: &[f64],
    ab: Vec3,
    cd: Vec3,
    out: &mut [f64],
    bra: &mut Vec<f64>,
    mut prev: &'a mut Vec<f64>,
    mut cur: &'a mut Vec<f64>,
    mut kprev: &'a mut Vec<f64>,
    mut kcur: &'a mut Vec<f64>,
    // Shared Cartesian-triple table (degrees `0..=2·MAX_L`); HRR indexes it up to
    // `max(ne, nf)`. Passed in so it is not re-`collect`ed per quartet.
    tri: &[&[[usize; 3]]],
) {
    let (na, nb, nc, nd) = (n_cart(la), n_cart(lb), n_cart(lc), n_cart(ld));
    let ne = la + lb; // max bra (A-side) degree present in c_ef
    let nf = lc + ld; // max ket (C-side) degree present in c_ef
    let n_e = n_addr(ne);

    // Ket index range actually used: f-degrees [lc..=nf]. The bra intermediate and
    // the ket base are keyed by the global `addr(f)` offset by `f_base`.
    let f_base = tri_below(lc);
    let nf_range = n_f - f_base;

    // --- Bra HRR: bra[(ia·nb+ib)·nf_range + (addr(f)−f_base)] = (a_ia b_ib | f 0).
    // Reused arena buffers; bra is fully overwritten below, the rolling
    // layers in the region read — debug NaN-fill bra so a missed write surfaces.
    let bra_len = na * nb * nf_range;
    ensure_len(bra, bra_len);
    #[cfg(debug_assertions)]
    bra[..bra_len].fill(f64::NAN);
    // Two rolling b-degree layers, indexed [cart_index(b)·n_e + addr(a)].
    let layer_len = n_cart(lb) * n_e;
    ensure_len(prev, layer_len);
    ensure_len(cur, layer_len);
    for f_global in f_base..n_f {
        let jf = f_global - f_base;
        // Base b-degree 0 (one component, within-index 0): (a,0|f) = c_ef[a][f].
        for &a in tri[la..=ne].iter().copied().flatten() {
            let ae = addr(a);
            prev[ae] = c_ef[ae * n_f + f_global];
        }
        for kb in 1..=lb {
            for (ibw, &b) in tri[kb].iter().enumerate() {
                let i = lower_axis(b);
                let b1w = cart_index(dec(b, i));
                // a-degrees that can still reach (la, lb): [la..=ne−kb].
                for &a in tri[la..=(ne - kb)].iter().copied().flatten() {
                    let ae = addr(a);
                    let a1e = addr(inc(a, i));
                    cur[ibw * n_e + ae] = prev[b1w * n_e + a1e] + ab[i] * prev[b1w * n_e + ae];
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        // `prev` now holds b-degree lb (or the base when lb = 0): extract.
        for (ib, &b) in tri[lb].iter().enumerate() {
            let ibw = cart_index(b); // == ib (tri[lb] is in cart order)
            for (ia, &a) in tri[la].iter().enumerate() {
                bra[(ia * nb + ib) * nf_range + jf] = prev[ibw * n_e + addr(a)];
            }
        }
    }

    // --- Ket HRR: per (ia,ib), build (c,d) and scatter into out.
    let klayer_len = n_cart(ld) * n_f;
    ensure_len(kprev, klayer_len);
    ensure_len(kcur, klayer_len);
    for ia in 0..na {
        for ib in 0..nb {
            let brarow = (ia * nb + ib) * nf_range;
            // Base d-degree 0: (ab|c,0) = bra[ia][ib][c], c-degrees [lc..=nf].
            for &c in tri[lc..=nf].iter().copied().flatten() {
                let ce = addr(c);
                kprev[ce] = bra[brarow + (ce - f_base)];
            }
            for kd in 1..=ld {
                for (idw, &d) in tri[kd].iter().enumerate() {
                    let j = lower_axis(d);
                    let d1w = cart_index(dec(d, j));
                    for &c in tri[lc..=(nf - kd)].iter().copied().flatten() {
                        let ce = addr(c);
                        let c1e = addr(inc(c, j));
                        kcur[idw * n_f + ce] =
                            kprev[d1w * n_f + c1e] + cd[j] * kprev[d1w * n_f + ce];
                    }
                }
                std::mem::swap(&mut kprev, &mut kcur);
            }
            // `kprev` now holds d-degree ld (or the base when ld = 0): scatter into out.
            for (ic, &c) in tri[lc].iter().enumerate() {
                let ce = addr(c);
                for id in 0..nd {
                    out[((ia * nb + ib) * nc + ic) * nd + id] += kprev[id * n_f + ce];
                }
            }
        }
    }
}

// --- small helpers ---

/// First nonzero axis of a triple (the lowering direction).
#[inline(always)]
const fn lower_axis(t: [usize; 3]) -> usize {
    if t[0] > 0 {
        0
    } else if t[1] > 0 {
        1
    } else {
        2
    }
}

#[inline(always)]
const fn dec(mut t: [usize; 3], i: usize) -> [usize; 3] {
    t[i] -= 1;
    t
}

#[inline(always)]
fn inc(mut t: [usize; 3], i: usize) -> [usize; 3] {
    t[i] += 1;
    t
}

#[inline]
fn combine(a: f64, ca: Vec3, b: f64, cb: Vec3, p: f64) -> Vec3 {
    [
        (a * ca[0] + b * cb[0]) / p,
        (a * ca[1] + b * cb[1]) / p,
        (a * ca[2] + b * cb[2]) / p,
    ]
}

#[inline]
fn sub(u: Vec3, v: Vec3) -> Vec3 {
    [u[0] - v[0], u[1] - v[1], u[2] - v[2]]
}

#[inline]
fn dist2(u: Vec3, v: Vec3) -> f64 {
    norm2(sub(u, v))
}

#[inline]
fn norm2(u: Vec3) -> f64 {
    u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_final_degree_omits_unused_accumulators_and_preserves_bits() {
        let exps_a = [1.1, 0.41];
        let exps_b = [0.93, 0.32];
        let coeff_a = [0.7, -0.2];
        let coeff_b = [0.6, 0.3];
        let exps_aux = [[0.51, 0.23], [0.62, 0.29], [0.73, 0.31], [0.84, 0.37]];
        let coeff_aux = [0.8, -0.15];
        let zero = [0.0];
        let one = [1.0];
        for (la, lb, lc) in [
            (0, 0, 0),
            (0, 0, 2),
            (1, 0, 1),
            (1, 1, 2),
            (2, 1, 3),
            (2, 2, 4),
            (3, 2, 2),
            (3, 3, 4),
        ] {
            let quartets: [[ShellRef<'_>; 4]; 4] = std::array::from_fn(|lane| {
                let center = [0.12 * lane as f64, -0.31, 0.19];
                [
                    ShellRef {
                        l: la,
                        center: [0.1, 0.2, -0.3],
                        exps: &exps_a,
                        coeffs: &coeff_a,
                    },
                    ShellRef {
                        l: lb,
                        center: [-0.2, 0.3, 0.4],
                        exps: &exps_b,
                        coeffs: &coeff_b,
                    },
                    ShellRef {
                        l: lc,
                        center,
                        exps: &exps_aux[lane],
                        coeffs: &coeff_aux,
                    },
                    ShellRef {
                        l: 0,
                        center,
                        exps: &zero,
                        coeffs: &one,
                    },
                ]
            });
            let mut bra: [Vec<PrimPair>; 4] = std::array::from_fn(|_| Vec::new());
            let mut ket: [Vec<PrimPair>; 4] = std::array::from_fn(|_| Vec::new());
            for lane in 0..4 {
                build_pairs(&mut bra[lane], quartets[lane][0], quartets[lane][1]);
                build_pairs(&mut ket[lane], quartets[lane][2], quartets[lane][3]);
            }
            let length = n_cart(la) * n_cart(lb) * n_cart(lc);
            let mut reference: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; length]);
            let mut actual = reference.clone();
            let mut old_scratch = EriBatch4Scratch::default();
            let mut new_scratch = EriBatch4Scratch::default();
            for (final_degree, output, scratch) in [
                (false, &mut reference, &mut old_scratch),
                (true, &mut actual, &mut new_scratch),
            ] {
                let [a, b, c, d] = output;
                coulomb_shell_batch4_core(
                    scratch,
                    &quartets,
                    std::array::from_fn(|lane| bra[lane].as_slice()),
                    std::array::from_fn(|lane| ket[lane].as_slice()),
                    &mut [
                        a.as_mut_slice(),
                        b.as_mut_slice(),
                        c.as_mut_slice(),
                        d.as_mut_slice(),
                    ],
                    final_degree,
                );
            }
            for lane in 0..4 {
                for (index, (&a, &b)) in actual[lane].iter().zip(&reference[lane]).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "class=({la},{lb},{lc}) lane={lane} entry={index}"
                    );
                }
            }
            if lc > 0 {
                let mut nonzero_reference = false;
                for lane in 0..4 {
                    for ae in 0..n_addr(la + lb) {
                        for af in 0..tri_below(lc) {
                            let index = ae * n_addr(lc) + af;
                            nonzero_reference |= old_scratch.c_ef[lane][index] != 0.0;
                            assert_eq!(new_scratch.c_ef[lane][index], 0.0);
                        }
                    }
                }
                assert!(
                    nonzero_reference,
                    "the removed accumulation must be non-vacuous"
                );
            }
        }
    }

    /// Single-primitive `ShellRef` helper.
    fn s(center: Vec3, l: usize, exp: f64) -> (Vec3, usize, [f64; 1], [f64; 1]) {
        (center, l, [exp], [1.0])
    }

    /// The general-contraction run kernels must reproduce the per-column
    /// batch4 kernels: one VRR sweep with per-primitive combined weights
    /// (pass 1) or per-column extraction (pass 2) equals ncol independent
    /// sweeps. Both bra orientations are exercised because
    /// `reverse_pair_geometry` swaps the primitive-index fields the run
    /// accumulators use to select the column coefficient.
    #[test]
    fn run_kernels_match_per_column_batch4() {
        // One shared exponent list, three contraction columns - the shape of
        // a CP2K MOLOPT general-contraction block.
        const EXPS_COL: [f64; 3] = [1.9, 0.6, 0.21];
        const COLUMNS: [[f64; 3]; 3] = [[0.7, -0.4, 1.1], [-0.2, 0.9, 0.35], [1.3, 0.05, -0.6]];
        const FIXED_EXPS: [f64; 2] = [1.1, 0.4];
        const FIXED_COEFFS: [f64; 2] = [0.8, -0.5];
        let exps_col = EXPS_COL;
        let columns = COLUMNS;
        let envelope: Vec<f64> = (0..exps_col.len())
            .map(|prim| {
                columns
                    .iter()
                    .fold(0.0_f64, |acc, col| acc.max(col[prim].abs()))
            })
            .collect();
        let center_fixed = [0.0, 0.0, 0.0];
        let center_col = [0.0, 0.9, -0.3];
        let aux_centers = [
            [0.5, 0.0, 0.4],
            [-0.6, 0.3, 0.0],
            [0.2, -0.7, 0.5],
            [0.0, 0.4, 0.9],
        ];
        let aux_exps = [0.9_f64];
        let aux_coeffs = [1.0_f64];
        let dummy_exps = [0.0_f64];
        let unit = [1.0_f64];
        let aux_l = 1usize;
        let nc = n_cart(aux_l);

        // (l_fixed, l_col): direct orientation keeps l_fixed >= l_col; the
        // reversed case flips the kernel geometry.
        for (l_fixed, l_col, reversed) in [(2usize, 1usize, false), (0, 2, true)] {
            let fixed = ShellRef {
                center: center_fixed,
                l: l_fixed,
                exps: &FIXED_EXPS,
                coeffs: &FIXED_COEFFS,
            };
            let column_shell = |coeffs: &'static [f64; 3]| ShellRef {
                center: center_col,
                l: l_col,
                exps: &exps_col,
                coeffs,
            };
            let ne = l_fixed + l_col;
            let n_e = n_addr(ne);
            let (na, nb) = if reversed {
                (n_cart(l_col), n_cart(l_fixed))
            } else {
                (n_cart(l_fixed), n_cart(l_col))
            };

            // Ket stores: four aux shells paired with zero-exponent dummies.
            let mut ket_store = PairStore::default();
            for center in &aux_centers {
                ket_store.push_preselected(
                    ShellRef {
                        center: *center,
                        l: aux_l,
                        exps: &aux_exps,
                        coeffs: &aux_coeffs,
                    },
                    ShellRef {
                        center: *center,
                        l: 0,
                        exps: &dummy_exps,
                        coeffs: &unit,
                    },
                    0.0,
                );
            }
            let quartet = |lane: usize| {
                let (a, b) = if reversed {
                    (column_shell(&COLUMNS[0]), fixed)
                } else {
                    (fixed, column_shell(&COLUMNS[0]))
                };
                [
                    a,
                    b,
                    ShellRef {
                        center: aux_centers[lane],
                        l: aux_l,
                        exps: &aux_exps,
                        coeffs: &aux_coeffs,
                    },
                    ShellRef {
                        center: aux_centers[lane],
                        l: 0,
                        exps: &dummy_exps,
                        coeffs: &unit,
                    },
                ]
            };
            let quartets = [quartet(0), quartet(1), quartet(2), quartet(3)];

            // Per-column stores with the real coefficients; run store with
            // the envelope. Cutoff 0 keeps both pair lists complete so the
            // comparison is free of preselection-set differences.
            let mut column_stores = PairStore::default();
            for col in &COLUMNS {
                if reversed {
                    column_stores.push_preselected_reversed(fixed, column_shell(col), 0.0);
                } else {
                    column_stores.push_preselected(fixed, column_shell(col), 0.0);
                }
            }
            let mut run_store = PairStore::default();
            if reversed {
                run_store.push_preselected_envelope_reversed(
                    fixed,
                    column_shell(&COLUMNS[0]),
                    &envelope,
                    0.0,
                );
            } else {
                run_store.push_preselected_envelope(
                    fixed,
                    column_shell(&COLUMNS[0]),
                    &envelope,
                    0.0,
                );
            }

            // ---- Pass 1: density contraction into per-lane aux blocks ----
            // Deterministic per-column cumulative e-class weights standing in
            // for the transpose-HRR output.
            let weights_col: Vec<Vec<f64>> = (0..columns.len())
                .map(|col| {
                    (0..n_e)
                        .map(|ae| 0.3 + 0.17 * col as f64 - 0.05 * ae as f64)
                        .collect()
                })
                .collect();
            let np_col = exps_col.len();
            let mut combined = vec![0.0; np_col * n_e];
            for (col, weights) in weights_col.iter().enumerate() {
                for prim in 0..np_col {
                    let coefficient = columns[col][prim];
                    for ae in 0..n_e {
                        combined[prim * n_e + ae] += coefficient * weights[ae];
                    }
                }
            }

            let mut scratch = EriBatch4Scratch::default();
            let mut reference = vec![vec![0.0; nc]; 4];
            for (col, weights) in weights_col.iter().enumerate() {
                let mut blocks = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                let [b0, b1, b2, b3] = &mut blocks;
                let mut outputs = [&mut b0[..], &mut b1[..], &mut b2[..], &mut b3[..]];
                assert!(int3c2e_value_batch4_contract_density_store(
                    &mut scratch,
                    &quartets,
                    &column_stores,
                    col,
                    &ket_store,
                    [0, 1, 2, 3],
                    weights,
                    1,
                    4,
                    &mut outputs,
                ));
                for lane in 0..4 {
                    for value in 0..nc {
                        reference[lane][value] += blocks[lane][value];
                    }
                }
            }
            let mut run_blocks = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
            {
                let [b0, b1, b2, b3] = &mut run_blocks;
                let mut outputs = [&mut b0[..], &mut b1[..], &mut b2[..], &mut b3[..]];
                assert!(int3c2e_value_batch4_contract_density_run_store(
                    &mut scratch,
                    &quartets,
                    &run_store,
                    0,
                    reversed,
                    &ket_store,
                    [0, 1, 2, 3],
                    &combined,
                    np_col,
                    1,
                    4,
                    &mut outputs,
                ));
            }
            for lane in 0..4 {
                for value in 0..nc {
                    let expect = reference[lane][value];
                    let got = run_blocks[lane][value];
                    assert!(
                        (got - expect).abs() <= 1e-12 * expect.abs().max(1.0),
                        "pass1 reversed={reversed} lane={lane} value={value}: {got} vs {expect}"
                    );
                }
            }

            // ---- Pass 2: coefficient projection into per-column J blocks ----
            let aux_coefficients: Vec<Vec<f64>> = (0..4)
                .map(|lane| {
                    (0..nc)
                        .map(|c| 0.2 + 0.11 * lane as f64 + 0.07 * c as f64)
                        .collect()
                })
                .collect();
            let coefficient_refs: [&[f64]; 4] = [
                &aux_coefficients[0],
                &aux_coefficients[1],
                &aux_coefficients[2],
                &aux_coefficients[3],
            ];
            let mut reference_j = vec![vec![0.0; na * nb]; columns.len()];
            for (col, out) in reference_j.iter_mut().enumerate() {
                assert!(int3c2e_value_batch4_contract_aux_store(
                    &mut scratch,
                    &quartets,
                    &column_stores,
                    col,
                    &ket_store,
                    [0, 1, 2, 3],
                    coefficient_refs,
                    1,
                    4,
                    out,
                ));
            }
            let mut column_coefficients = vec![0.0; columns.len() * np_col];
            for (col, coeffs) in columns.iter().enumerate() {
                column_coefficients[col * np_col..(col + 1) * np_col].copy_from_slice(coeffs);
            }
            let mut run_j = vec![vec![0.0; na * nb]; columns.len()];
            {
                let mut outs: Vec<&mut [f64]> =
                    run_j.iter_mut().map(|block| &mut block[..]).collect();
                assert!(int3c2e_value_batch4_contract_aux_run_store(
                    &mut scratch,
                    &quartets,
                    &run_store,
                    0,
                    reversed,
                    &ket_store,
                    [0, 1, 2, 3],
                    coefficient_refs,
                    &column_coefficients,
                    columns.len(),
                    np_col,
                    1,
                    4,
                    &mut outs,
                ));
            }
            for col in 0..columns.len() {
                for index in 0..na * nb {
                    let expect = reference_j[col][index];
                    let got = run_j[col][index];
                    assert!(
                        (got - expect).abs() <= 1e-12 * expect.abs().max(1.0),
                        "pass2 reversed={reversed} col={col} index={index}: {got} vs {expect}"
                    );
                }
            }
        }
    }

    /// (ss|ss) over four unit s primitives must equal the closed form
    /// `2π^{5/2}/(p q √(p+q)) · K_ab · K_cd · F_0(T)` — the same check the Rys
    /// engine passes, so the two share a verified base case.
    #[test]
    fn ssss_matches_closed_form() {
        let (ac, al, ae, acf) = s([0.0, 0.0, 0.0], 0, 0.8);
        let (bc, bl, be, bcf) = s([0.0, 0.0, 0.7], 0, 1.3);
        let (cc, cl, ce, ccf) = s([0.4, 0.0, 0.0], 0, 0.5);
        let (dc, dl, de, dcf) = s([0.0, 0.6, 0.2], 0, 1.1);
        let mut out = [0.0; 1];
        coulomb_shell_into(
            ShellRef {
                center: ac,
                l: al,
                exps: &ae,
                coeffs: &acf,
            },
            ShellRef {
                center: bc,
                l: bl,
                exps: &be,
                coeffs: &bcf,
            },
            ShellRef {
                center: cc,
                l: cl,
                exps: &ce,
                coeffs: &ccf,
            },
            ShellRef {
                center: dc,
                l: dl,
                exps: &de,
                coeffs: &dcf,
            },
            &mut out,
        );

        let p = 0.8 + 1.3;
        let q = 0.5 + 1.1;
        let pcen = combine(0.8, ac, 1.3, bc, p);
        let qcen = combine(0.5, cc, 1.1, dc, q);
        let kab = (-(0.8 * 1.3 / p) * dist2(ac, bc)).exp();
        let kcd = (-(0.5 * 1.1 / q) * dist2(cc, dc)).exp();
        let rho = p * q / (p + q);
        let t = rho * dist2(pcen, qcen);
        let mut fm = [0.0; 1];
        boys_array(0, t, &mut fm);
        use std::f64::consts::PI;
        let expect = 2.0 * PI * PI * PI.sqrt() / (p * q * (p + q).sqrt()) * kab * kcd * fm[0];
        assert!(
            (out[0] - expect).abs() < 1e-14 * expect.abs(),
            "ssss {} vs {}",
            out[0],
            expect
        );
    }

    use crate::engine::os::Prim;
    use crate::engine::rys::coulomb_into;

    /// Build a single-primitive OS/HGP block for a quartet of given `(l, exp,
    /// center)`, for cross-checking against the Rys engine.
    #[allow(clippy::too_many_arguments)]
    fn os_block(
        la: usize,
        ea: f64,
        ca: Vec3,
        lb: usize,
        eb: f64,
        cb: Vec3,
        lc: usize,
        recc: f64,
        ccc: Vec3,
        ld: usize,
        ed: f64,
        cdd: Vec3,
    ) -> Vec<f64> {
        let mut out = vec![0.0; n_cart(la) * n_cart(lb) * n_cart(lc) * n_cart(ld)];
        let (ea1, eb1, ec1, ed1) = ([ea], [eb], [recc], [ed]);
        let one = [1.0];
        coulomb_shell_into(
            ShellRef {
                center: ca,
                l: la,
                exps: &ea1,
                coeffs: &one,
            },
            ShellRef {
                center: cb,
                l: lb,
                exps: &eb1,
                coeffs: &one,
            },
            ShellRef {
                center: ccc,
                l: lc,
                exps: &ec1,
                coeffs: &one,
            },
            ShellRef {
                center: cdd,
                l: ld,
                exps: &ed1,
                coeffs: &one,
            },
            &mut out,
        );
        out
    }

    /// OS/HGP must reproduce the Rys engine element-for-element on a single
    /// primitive quartet, across a sweep of angular momenta (including the
    /// bug-prone mixed-high-L and "all four different L on four centers" cases).
    #[test]
    fn matches_rys_engine_primitive_sweep() {
        let ca = [0.0, 0.0, 0.0];
        let cb = [0.5, -0.3, 0.2];
        let cc = [-0.4, 0.6, -0.1];
        let cd = [0.2, 0.4, 0.8];
        let (ea, eb, ec, ed) = (0.9, 1.3, 0.7, 1.1);

        let quartets = [
            (0usize, 0usize, 0usize, 0usize),
            (1, 0, 0, 0),
            (0, 0, 1, 0),
            (1, 1, 0, 0),
            (1, 0, 1, 0),
            (1, 1, 1, 1),
            (2, 0, 0, 0),
            (2, 1, 0, 0),
            (2, 1, 2, 1),
            (0, 1, 2, 3), // four different L on four centers
            (2, 2, 3, 3), // (dd|ff) mixed high-L
            (3, 0, 0, 1),
            // l_total ≥ 13 guards: the Boys aux index m reaches la+lb+lc+ld, which
            // exceeds 2·MAX_L. These panicked the under-sized fm buffer (a real bug
            // a ≤(dd|ff) sweep missed) and are kept as permanent regression guards.
            (4, 4, 4, 1), // l_total = 13
            (6, 6, 1, 0), // l_total = 13, two i-shells
            (3, 3, 3, 3), // ffff: the cancellation-heavy mixed case
        ];
        for (la, lb, lc, ld) in quartets {
            let os = os_block(la, ea, ca, lb, eb, cb, lc, ec, cc, ld, ed, cd);
            let mut rys = vec![0.0; os.len()];
            coulomb_into(
                Prim::new(ea, ca, la),
                Prim::new(eb, cb, lb),
                Prim::new(ec, cc, lc),
                Prim::new(ed, cd, ld),
                1.0,
                &mut rys,
            );
            assert_cross_engine_close(&os, &rys, &format!("({la}{lb}|{lc}{ld})"));
        }
    }

    /// Assert two ERI blocks (here OS/HGP vs Rys, two independent f64 recurrences)
    /// agree under `|o − r| ≤ atol + rtol·|r|` with `atol = 1e-11`, `rtol = 1e-10`.
    /// The atol floor absorbs benign near-cancellation on structurally tiny
    /// components (where the *relative* OS/Rys difference reaches ~1e-8 at high L
    /// even though both engines are correct — their dominant elements agree to
    /// ~1e-12); the rtol catches any real divergence.
    fn assert_cross_engine_close(os: &[f64], rys: &[f64], tag: &str) {
        const ATOL: f64 = 1e-11;
        const RTOL: f64 = 1e-10;
        for (o, r) in os.iter().zip(rys.iter()) {
            assert!(
                (o - r).abs() <= ATOL + RTOL * r.abs(),
                "{tag} OS vs Rys mismatch: {o} vs {r} (Δ={:e})",
                (o - r).abs()
            );
        }
    }

    /// HGP early contraction (VRR per primitive, HRR once in contracted space)
    /// must equal the per-primitive Rys sum for a genuinely **contracted**
    /// quartet.
    ///
    /// Note: doing the HRR after contraction is a *performance*
    /// choice, **not** a correctness fork. The HRR operator is linear with
    /// exponent-independent geometric coefficients (`A−B`, `C−D`), so
    /// `HRR(Σ_p w_p·[e0|f0]_p) = Σ_p w_p·HRR([e0|f0]_p)` identically — per-primitive
    /// and post-contraction HRR give the *same* answer. This remains a valuable
    /// end-to-end check (a broken VRR cross-term, a mis-applied contraction
    /// coefficient, or a wrong HRR sign would all fail it), but it does not
    /// distinguish HRR *ordering*, because the two orders are algebraically equal.
    #[test]
    fn contracted_quartet_matches_rys_sum() {
        // Two p shells and a d shell, each with multiple primitives, on distinct
        // centres (so HRR shift vectors A−B, C−D are all non-trivial).
        let ca = [0.0, 0.0, 0.0];
        let cb = [0.6, -0.2, 0.1];
        let cc = [-0.3, 0.5, -0.2];
        let cd = [0.2, 0.3, 0.7];
        let (la, lb, lc, ld) = (1usize, 1usize, 2usize, 0usize);
        let ax = [1.4, 0.45];
        let acf = [0.6, 0.5];
        let bx = [0.9, 0.3];
        let bcf = [0.55, 0.5];
        let cx = [1.1, 0.4];
        let ccf = [0.7, 0.4];
        let dx = [0.8];
        let dcf = [1.0];

        let mut os = vec![0.0; n_cart(la) * n_cart(lb) * n_cart(lc) * n_cart(ld)];
        coulomb_shell_into(
            ShellRef {
                center: ca,
                l: la,
                exps: &ax,
                coeffs: &acf,
            },
            ShellRef {
                center: cb,
                l: lb,
                exps: &bx,
                coeffs: &bcf,
            },
            ShellRef {
                center: cc,
                l: lc,
                exps: &cx,
                coeffs: &ccf,
            },
            ShellRef {
                center: cd,
                l: ld,
                exps: &dx,
                coeffs: &dcf,
            },
            &mut os,
        );

        // Reference: sum the Rys primitive engine over the quartet with the same
        // effective coefficients.
        let mut rys = vec![0.0; os.len()];
        for (&ea, &wa) in ax.iter().zip(acf.iter()) {
            for (&eb, &wb) in bx.iter().zip(bcf.iter()) {
                for (&ec, &wc) in cx.iter().zip(ccf.iter()) {
                    for (&ed, &wd) in dx.iter().zip(dcf.iter()) {
                        coulomb_into(
                            Prim::new(ea, ca, la),
                            Prim::new(eb, cb, lb),
                            Prim::new(ec, cc, lc),
                            Prim::new(ed, cd, ld),
                            wa * wb * wc * wd,
                            &mut rys,
                        );
                    }
                }
            }
        }

        for (o, r) in os.iter().zip(rys.iter()) {
            assert!(
                (o - r).abs() <= 1e-10 * r.abs().max(1e-12),
                "contracted OS vs Rys mismatch: {o} vs {r}"
            );
        }
    }

    /// The PySCF-shaped RI-J force consumer reduces each `int3c2e_ip1` lane to
    /// the six A/B Cartesian scalars. The fused entry is pinned to the unchanged
    /// component-major batch kernel as its materialized oracle.
    #[test]
    fn contracted_int3c2e_ip_batch4_matches_materialized_kernel() {
        let a_exp = [1.3, 0.45];
        let a_coeff = [0.7, -0.2];
        let b_exp = [0.9, 0.3];
        let b_coeff = [0.8, 0.25];
        let aux_exp = [[0.75], [0.83], [0.91], [0.99]];
        let one = [1.0];
        let a = ShellRef {
            center: [0.1, -0.2, 0.3],
            l: 1,
            exps: &a_exp,
            coeffs: &a_coeff,
        };
        let b = ShellRef {
            center: [-0.6, 0.4, -0.1],
            l: 1,
            exps: &b_exp,
            coeffs: &b_coeff,
        };
        let aux_center =
            std::array::from_fn::<_, 4, _>(|lane| [0.2 * lane as f64, -0.1 * lane as f64, 0.5]);
        let quartets = std::array::from_fn(|lane| {
            [
                a,
                b,
                ShellRef {
                    center: aux_center[lane],
                    l: 1,
                    exps: &aux_exp[lane],
                    coeffs: &one,
                },
                ShellRef {
                    center: aux_center[lane],
                    l: 0,
                    exps: &[0.0],
                    coeffs: &one,
                },
            ]
        });
        let na = n_cart(a.l);
        let nb = n_cart(b.l);
        let nc = n_cart(quartets[0][2].l);
        let nblock = na * nb * nc;
        let density = (0..na * nb)
            .map(|index| (index as f64 + 0.125).cos())
            .collect::<Vec<_>>();
        let coefficients: [Vec<f64>; 4] = std::array::from_fn(|lane| {
            (0..nc)
                .map(|index| ((lane * nc + index) as f64 + 0.375).sin())
                .collect()
        });

        let mut ga: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; 3 * nblock]);
        let mut gb: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; 3 * nblock]);
        {
            let [a0, a1, a2, a3] = &mut ga;
            let [b0, b1, b2, b3] = &mut gb;
            let mut out_a = [
                a0.as_mut_slice(),
                a1.as_mut_slice(),
                a2.as_mut_slice(),
                a3.as_mut_slice(),
            ];
            let mut out_b = [
                b0.as_mut_slice(),
                b1.as_mut_slice(),
                b2.as_mut_slice(),
                b3.as_mut_slice(),
            ];
            assert!(int3c2e_ip_batch4_into_scratch(
                &mut EriBatch4Scratch::default(),
                &quartets,
                &mut out_a,
                &mut out_b,
            ));
        }
        let mut expected = [[0.0; 6]; 4];
        for lane in 0..4 {
            for (pos, blocks) in [&ga[lane], &gb[lane]].into_iter().enumerate() {
                for axis in 0..3 {
                    let block = &blocks[axis * nblock..(axis + 1) * nblock];
                    for ia in 0..na {
                        for ib in 0..nb {
                            for ic in 0..nc {
                                expected[lane][pos * 3 + axis] += density[ia * nb + ib]
                                    * coefficients[lane][ic]
                                    * block[(ia * nb + ib) * nc + ic];
                            }
                        }
                    }
                }
            }
        }

        let bra = shell_pair_data(a, b);
        let mut ket = PairStore::default();
        let slots = std::array::from_fn(|lane| ket.push(quartets[lane][2], quartets[lane][3]));
        let coefficient_views = std::array::from_fn(|lane| coefficients[lane].as_slice());
        let mut actual = [[f64::NAN; 6]; 4];
        let mut contracted_scratch = EriBatch4Scratch::default();
        assert!(int3c2e_ip_batch4_contract6_cached(
            &mut contracted_scratch,
            &quartets,
            &bra,
            &ket,
            slots,
            &density,
            coefficient_views,
            4,
            &mut actual,
        ));
        let contracted_class_len = n_addr(a.l + b.l + 1);
        for lane in 0..4 {
            assert_eq!(contracted_scratch.c_ef[lane].len(), contracted_class_len);
            assert_eq!(contracted_scratch.ip_a[lane].len(), contracted_class_len);
            assert_eq!(contracted_scratch.ip_b[lane].len(), contracted_class_len);
        }
        for lane in 0..4 {
            for component in 0..6 {
                assert!(
                    (actual[lane][component] - expected[lane][component]).abs() < 1.0e-13,
                    "lane {lane} component {component}: contracted {} != materialized {}",
                    actual[lane][component],
                    expected[lane][component]
                );
            }
        }

        let group_stride = contracted_class_len;
        let mut grouped_values = vec![0.0; 2 * group_stride];
        let mut grouped_a = vec![0.0; 2 * group_stride];
        let mut grouped_b = vec![0.0; 2 * group_stride];
        assert!(int3c2e_ip_batch4_accumulate_classes_cached(
            &mut EriBatch4Scratch::default(),
            &quartets,
            &bra,
            &ket,
            slots,
            coefficient_views,
            4,
            [[true; 3]; 4],
            [0, group_stride, 0, group_stride],
            &mut grouped_values,
            &mut grouped_a,
            &mut grouped_b,
        ));
        for (group, lanes) in [[0, 2], [1, 3]].into_iter().enumerate() {
            let start = group * group_stride;
            let end = start + group_stride;
            let grouped = int3c2e_ip_contract6_hrr_cached(
                &mut EriBatch4Scratch::default(),
                a,
                b,
                &density,
                &grouped_values[start..end],
                &grouped_a[start..end],
                &grouped_b[start..end],
            )
            .expect("valid grouped derivative classes");
            for component in 0..6 {
                let expected_sum = actual[lanes[0]][component] + actual[lanes[1]][component];
                assert!(
                    (grouped[component] - expected_sum).abs() < 1.0e-13,
                    "group {group} component {component}: grouped {} != lane sum {}",
                    grouped[component],
                    expected_sum
                );
            }
        }

        let sentinel = [f64::MAX; 6];
        let mut active_three = [sentinel; 4];
        assert!(int3c2e_ip_batch4_contract6_cached(
            &mut EriBatch4Scratch::default(),
            &quartets,
            &bra,
            &ket,
            slots,
            &density,
            coefficient_views,
            3,
            &mut active_three,
        ));
        for lane in 0..3 {
            for component in 0..6 {
                assert!(
                    (active_three[lane][component] - expected[lane][component]).abs() < 1.0e-13,
                    "active-three lane {lane} component {component}: contracted {} != materialized {}",
                    active_three[lane][component],
                    expected[lane][component]
                );
            }
        }
        assert_eq!(active_three[3], sentinel);
    }

    /// `int3c2e_ip1` raises an `(f,f)` bra pair to the cumulative degree-seven
    /// class. A g auxiliary shell keeps `nf = 4`, pinning the exact TZVP
    /// derivative class that formerly fell back to Rys.
    #[test]
    fn contracted_int3c2e_ip_batch4_supports_degree_seven_bra_class() {
        let a_exp = [0.71];
        let a_coeff = [0.63];
        let b_exp = [0.52];
        let b_coeff = [-0.41];
        let aux_exp = [[0.37], [0.43], [0.49], [0.55]];
        let one = [1.0];
        let a = ShellRef {
            center: [0.17, -0.28, 0.36],
            l: 3,
            exps: &a_exp,
            coeffs: &a_coeff,
        };
        let b = ShellRef {
            center: [-0.44, 0.31, -0.13],
            l: 3,
            exps: &b_exp,
            coeffs: &b_coeff,
        };
        let aux_center = std::array::from_fn::<_, 4, _>(|lane| [0.11 * lane as f64, -0.07, 0.42]);
        let quartets = std::array::from_fn(|lane| {
            [
                a,
                b,
                ShellRef {
                    center: aux_center[lane],
                    l: 4,
                    exps: &aux_exp[lane],
                    coeffs: &one,
                },
                ShellRef {
                    center: aux_center[lane],
                    l: 0,
                    exps: &[0.0],
                    coeffs: &one,
                },
            ]
        });
        let (na, nb, nc) = (n_cart(a.l), n_cart(b.l), n_cart(4));
        let nblock = na * nb * nc;
        let density = (0..na * nb)
            .map(|index| 0.01 * (index as f64 * 0.19 + 0.125).cos())
            .collect::<Vec<_>>();
        let coefficients: [Vec<f64>; 4] = std::array::from_fn(|lane| {
            (0..nc)
                .map(|index| ((lane * nc + index) as f64 * 0.13 + 0.375).sin())
                .collect()
        });

        let mut ga: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; 3 * nblock]);
        let mut gb: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; 3 * nblock]);
        {
            let [a0, a1, a2, a3] = &mut ga;
            let [b0, b1, b2, b3] = &mut gb;
            let mut out_a = [
                a0.as_mut_slice(),
                a1.as_mut_slice(),
                a2.as_mut_slice(),
                a3.as_mut_slice(),
            ];
            let mut out_b = [
                b0.as_mut_slice(),
                b1.as_mut_slice(),
                b2.as_mut_slice(),
                b3.as_mut_slice(),
            ];
            assert!(int3c2e_ip_batch4_into_scratch(
                &mut EriBatch4Scratch::default(),
                &quartets,
                &mut out_a,
                &mut out_b,
            ));
        }
        let mut expected = [[0.0; 6]; 4];
        for lane in 0..4 {
            for (position, blocks) in [&ga[lane], &gb[lane]].into_iter().enumerate() {
                for axis in 0..3 {
                    let block = &blocks[axis * nblock..(axis + 1) * nblock];
                    for ia in 0..na {
                        for ib in 0..nb {
                            for ic in 0..nc {
                                expected[lane][position * 3 + axis] += density[ia * nb + ib]
                                    * coefficients[lane][ic]
                                    * block[(ia * nb + ib) * nc + ic];
                            }
                        }
                    }
                }
            }
        }

        let bra = shell_pair_data(a, b);
        let mut ket = PairStore::default();
        let slots = std::array::from_fn(|lane| ket.push(quartets[lane][2], quartets[lane][3]));
        let coefficient_views = std::array::from_fn(|lane| coefficients[lane].as_slice());
        let mut actual = [[f64::NAN; 6]; 4];
        assert!(int3c2e_ip_batch4_contract6_cached(
            &mut EriBatch4Scratch::default(),
            &quartets,
            &bra,
            &ket,
            slots,
            &density,
            coefficient_views,
            4,
            &mut actual,
        ));
        for lane in 0..4 {
            for component in 0..6 {
                assert!(
                    (actual[lane][component] - expected[lane][component]).abs() < 1.0e-13,
                    "degree-seven lane {lane} component {component}: contracted {} != materialized {}",
                    actual[lane][component],
                    expected[lane][component]
                );
            }
        }
    }

    /// PySCF `df.df_jk.get_j` consumes the same 3-center value kernel in two
    /// algebraic directions.  Pin the recurrence-side contractions against the
    /// materialized `(f,d|g)` block before the streamed driver adopts them:
    ///
    /// - pass 1 contracts a two-set Cartesian density over the bra pair;
    /// - pass 2 contracts two-set auxiliary coefficients before bra HRR.
    ///
    /// Three active lanes plus one sentinel lane also pins the derivative-A1
    /// active-lane convention for ragged auxiliary batches.
    #[test]
    fn specialized_contracted_int3c2e_value_batch4_matches_materialized_mixed_fd_g_class() {
        let a_exp = [0.71];
        let a_coeff = [0.63];
        let b_exp = [0.52];
        let b_coeff = [-0.41];
        let aux_exp = [[0.37], [0.43], [0.49], [0.55]];
        let one = [1.0];
        let a = ShellRef {
            center: [0.17, -0.28, 0.36],
            l: 3,
            exps: &a_exp,
            coeffs: &a_coeff,
        };
        let b = ShellRef {
            center: [-0.44, 0.31, -0.13],
            l: 2,
            exps: &b_exp,
            coeffs: &b_coeff,
        };
        let aux_center = std::array::from_fn::<_, 4, _>(|lane| [0.11 * lane as f64, -0.07, 0.42]);
        let quartets = std::array::from_fn(|lane| {
            [
                a,
                b,
                ShellRef {
                    center: aux_center[lane],
                    l: 4,
                    exps: &aux_exp[lane],
                    coeffs: &one,
                },
                ShellRef {
                    center: aux_center[lane],
                    l: 0,
                    exps: &[0.0],
                    coeffs: &one,
                },
            ]
        });
        let (na, nb, nc, nset) = (n_cart(a.l), n_cart(b.l), n_cart(4), 2);
        let nblock = na * nb * nc;
        let density = (0..na * nb * nset)
            .map(|index| 0.01 * (index as f64 * 0.19 + 0.125).cos())
            .collect::<Vec<_>>();
        let coefficients: [Vec<f64>; 4] = std::array::from_fn(|lane| {
            (0..nc * nset)
                .map(|index| ((lane * nc * nset + index) as f64 * 0.13 + 0.375).sin())
                .collect()
        });

        let bra = shell_pair_data(a, b);
        let ket = quartets.map(|quartet| shell_pair_data(quartet[2], quartet[3]));
        let mut materialized: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; nblock]);
        {
            let [m0, m1, m2, m3] = &mut materialized;
            let mut outputs = [
                m0.as_mut_slice(),
                m1.as_mut_slice(),
                m2.as_mut_slice(),
                m3.as_mut_slice(),
            ];
            coulomb_shell_batch4_pairs_into_scratch(
                &mut EriBatch4Scratch::default(),
                &quartets,
                [&bra; 4],
                [&ket[0], &ket[1], &ket[2], &ket[3]],
                &mut outputs,
            );
        }

        let active_lanes = 3;
        let mut expected_density: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; nc * nset]);
        for lane in 0..active_lanes {
            for ab in 0..na * nb {
                for ic in 0..nc {
                    let integral = materialized[lane][ab * nc + ic];
                    for set in 0..nset {
                        expected_density[lane][ic * nset + set] +=
                            integral * density[ab * nset + set];
                    }
                }
            }
        }

        let sentinel = f64::MAX;
        let mut contracted_density: [Vec<f64>; 4] =
            std::array::from_fn(|lane| vec![if lane == 3 { sentinel } else { 0.0 }; nc * nset]);
        let mut density_weights = Vec::new();
        let mut density_scratch = EriBatch4Scratch::default();
        assert!(int3c2e_bra_hrr_density_weights(
            &mut density_scratch,
            a,
            b,
            &density,
            nset,
            &mut density_weights,
        ));
        // Production reuses this vector across bra classes, so its allocation
        // may retain a larger preceding class.  The consumer must use the
        // current `n_e * nset` prefix instead of rejecting the high-water tail.
        density_weights.push(f64::NAN);
        {
            let [o0, o1, o2, o3] = &mut contracted_density;
            let mut outputs = [
                o0.as_mut_slice(),
                o1.as_mut_slice(),
                o2.as_mut_slice(),
                o3.as_mut_slice(),
            ];
            assert!(int3c2e_value_batch4_contract_density_specialized_cached(
                &mut density_scratch,
                &quartets,
                &bra,
                [&ket[0], &ket[1], &ket[2], &ket[3]],
                &density_weights,
                nset,
                active_lanes,
                &mut outputs,
            ));
        }
        for lane in 0..active_lanes {
            for index in 0..nc * nset {
                let actual = contracted_density[lane][index];
                let expected = expected_density[lane][index];
                assert!(
                    (actual - expected).abs() < 1.0e-13,
                    "pass-1 lane {lane} value {index}: contracted {actual:.16e} != \
                     materialized {expected:.16e}"
                );
            }
        }
        assert!(contracted_density[3].iter().all(|&value| value == sentinel));

        let mut expected_projection = vec![0.0; na * nb * nset];
        for lane in 0..active_lanes {
            for ab in 0..na * nb {
                for ic in 0..nc {
                    let integral = materialized[lane][ab * nc + ic];
                    for set in 0..nset {
                        expected_projection[ab * nset + set] +=
                            integral * coefficients[lane][ic * nset + set];
                    }
                }
            }
        }
        let coefficient_views = std::array::from_fn(|lane| coefficients[lane].as_slice());
        let mut contracted_projection = vec![0.0; na * nb * nset];
        assert!(int3c2e_value_batch4_contract_aux_specialized_cached(
            &mut EriBatch4Scratch::default(),
            &quartets,
            &bra,
            [&ket[0], &ket[1], &ket[2], &ket[3]],
            coefficient_views,
            nset,
            active_lanes,
            &mut contracted_projection,
        ));
        for index in 0..na * nb * nset {
            let actual = contracted_projection[index];
            let expected = expected_projection[index];
            assert!(
                (actual - expected).abs() < 1.0e-13,
                "pass-2 value {index}: contracted {actual:.16e} != \
                 materialized {expected:.16e}"
            );
        }
    }

    /// The triple-address map must be a bijection onto `0..n_addr(L)`.
    #[test]
    fn addr_is_bijective() {
        for lmax in 0..=7 {
            let mut seen = vec![false; n_addr(lmax)];
            for n in 0..=lmax {
                for t in cart_components(n) {
                    let a = addr(t);
                    assert!(a < n_addr(lmax), "addr {a} out of range for lmax {lmax}");
                    assert!(!seen[a], "addr collision at {t:?}");
                    seen[a] = true;
                }
            }
            assert!(
                seen.iter().all(|&x| x),
                "addr not surjective at lmax {lmax}"
            );
        }
    }
}
