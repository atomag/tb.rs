//! Pivoted Cholesky decomposition of the AO-pair ERI supermatrix.
//!
//! The two-electron integrals, viewed as the symmetric matrix over *canonical
//! AO pairs*
//!
//! ```text
//!   V[I, J] = (I | J),   I = (μ ≥ ν),  J = (λ ≥ σ),   I, J = 0 .. n_pair,
//!   n_pair  = nao·(nao + 1)/2,
//! ```
//!
//! are positive semidefinite: `V` is the Gram matrix of the AO pair densities
//! under the Coulomb metric. A **pivoted** Cholesky decomposition therefore
//! exists for any target accuracy and yields a low-rank factor
//!
//! ```text
//!   V ≈ L Lᵀ,   L ∈ ℝ^{n_pair × r},
//! ```
//!
//! where the pivoting stops as soon as the largest *remaining* residual
//! diagonal falls below `δ`. Because the residual `R = V − L Lᵀ` stays positive
//! semidefinite, Cauchy–Schwarz on `R` gives the rigorous elementwise bound
//!
//! ```text
//!   |R[I, J]| ≤ √(R[I,I] · R[J,J]) ≤ δ,
//! ```
//!
//! and hence, for a packed pair density `x`,
//!
//! ```text
//!   ‖ΔJ‖_∞ ≤ δ ‖x‖₁,      |ΔE_J| ≤ (δ/2) ‖x‖₁².
//! ```
//!
//! Those two numbers are what [`CholeskyEri::coulomb_error_bound`] and
//! [`CholeskyEri::energy_error_bound`] return, widened by
//! [`CholeskyEriOptions::reference_screen_tau`] when the comparison operator is
//! itself a screened direct build. The parity tests assert against them rather
//! than against a hand-tuned epsilon.
//!
//! ## What is *not* stored
//!
//! `V` is never materialized. Every column `V[:, J]` the decomposition needs is
//! produced on the fly from the ordinary shell-quartet path
//! ([`EriBuilder`]). The only large array that survives the build is `L` itself.
//!
//! ## Two-step construction
//!
//! Following Folkestad, Kjønstad and Koch (*J. Chem. Phys.* **150**, 194112
//! (2019)), the factorization is split:
//!
//! 1. **Pivot selection.** A pivoted Cholesky driven by the updated diagonal
//!    alone. Rows whose residual diagonal has already dropped below `δ` can
//!    never become pivots and are *deactivated*: they stop being updated and the
//!    shell-pair blocks they own stop being evaluated. The active set shrinks
//!    quickly, so the `O(n_pair · r²)` update of the naive one-pass algorithm
//!    collapses to `Σ_t |A_t| · t`. This step yields the pivot list `P` and, as a
//!    by-product, the **exact** `r × r` triangular factor `C` of
//!    `M = V[P, P] = C Cᵀ`.
//!
//!    Step 1 may screen quartets at [`CholeskyEriOptions::selection_tau`]
//!    without weakening anything, *provided* `selection_tau ≤ delta` — which the
//!    option validation enforces. An active row `I` has residual diagonal
//!    `d_I > δ`, and `Q_owner(I)² ≥ V[I,I] ≥ d_I > δ`; the same holds for the
//!    pivot, so the shell-pair bound product of any active row against any pivot
//!    exceeds `δ ≥ selection_tau` and is never screened away. Both the pivot
//!    order and `C` are therefore the unscreened ones.
//!
//! 2. **Inner projection.** With `P` fixed, the Cholesky vectors follow from one
//!    dense triangular solve,
//!
//!    ```text
//!      L = V[:, P] · C⁻ᵀ,
//!    ```
//!
//!    which reproduces `L Lᵀ = V[:,P] M⁻¹ V[P,:]` — the same factor the one-pass
//!    algorithm would have produced for that pivot set. The `r` full columns
//!    `V[:, P]` are gathered in a **single** sweep over bra shell pairs (all
//!    pivots sharing a ket shell pair are extracted from one quartet), and the
//!    solve is a cache-blocked, row-parallel forward substitution instead of `r`
//!    interleaved rank-1 updates.
//!
//!    This gather is **unscreened** by default
//!    ([`CholeskyEriOptions::projection_tau`] `= 0`). Screening it would replace
//!    `B = V[:,P]` by `B̃ = B + E` and hence `L̃ = L + E C⁻ᵀ`, whose residual
//!    `R − L Gᵀ − G Lᵀ − G Gᵀ` need not be PSD: an elementwise `|E| ≤ τ` says
//!    nothing about `E C⁻ᵀ`, whose amplification depends on the conditioning of
//!    the pivot metric. A nonzero `projection_tau` is available as an explicitly
//!    **uncertified** fast mode; it flips [`CholeskyEri::is_certified`] to
//!    `false` and makes the error-bound accessors return
//!    [`CholeskyEriError::UncertifiedBound`].
//!
//! ## Build memory
//!
//! Step 1 holds its partial Cholesky rows in a **panel-major arena**: panels of
//! `n_pair × panel_width` `f64`, allocated once each as a boxed slice, with old
//! panels immutable and only the current panel written. Peak selection storage
//! is therefore bounded by `8 · n_pair · (r + panel_width − 1)` bytes with no
//! per-row capacity slack and no allocator churn. [`CholeskyMemoryModel`] is the
//! admission function over that plus the packed pivot metric, the column buffer
//! and the bookkeeping arrays, and [`CholeskyMemoryModel::max_rank`] inverts it
//! for a byte budget.
//!
//! ## Determinism
//!
//! Pivot ties are broken by the smaller pair index and compared with
//! [`f64::total_cmp`], the column fills write disjoint row slabs (assignment,
//! never accumulation), the panel dot products run over fixed-length segments in
//! panel order, and the replay's cross-thread reduction sums partials in fixed
//! chunk order.
//!
//! Two builds of the same basis with the same options are therefore
//! bit-identical **for the same binary, the same target features, and the same
//! floating-point contraction mode**. Bit identity is *not* claimed across
//! compilers, targets, or `-ffp-contract`-equivalent settings: whether an
//! `a*b + c` in a dot product is fused is a code-generation decision this crate
//! does not pin down. Within one binary the result does not depend on the worker
//! count.

use crate::time::Instant;
use std::fmt;
use std::sync::Mutex;
use std::thread;

use crate::eri_builder::EriBuilder;
use crate::integrals::{shell_pair_bound, shell_pair_bounds_len_ok, QuartetScratch};
use crate::shell::Basis;

/// Columns per selection-arena panel.
///
/// Two forces set this. The arena's modelled slack over the final factor is
/// `8 · n_pair · (panel_width − 1)` bytes, and — more importantly in practice —
/// the *touched* page count of a partly-written panel grows with the width,
/// which argues for a narrow panel. The rank-1 update's dot product runs one
/// segment per panel, and a narrow panel chops it into many short segments,
/// which argues for a wide one.
///
/// Measured on caffeine/def2-SVP (`n_pair = 30381`, `δ = 1e-10`, `r = 4977`,
/// `L = 1.13 GiB`), peak build RSS is flat to 0.02% across repeats and clearly
/// favours the narrow panel: 1.72 GiB at 32 columns against 2.02 GiB at 256 and
/// 2.06 GiB at 64, versus 2.44 GiB for the per-row `Vec` this replaced. The
/// selection phase costs about 30% more wall time at 32 than at 256. This is a
/// memory round, so the width is set for the memory.
const SELECTION_PANEL_WIDTH: usize = 32;

/// Negative residual diagonals within this multiple of the unit roundoff times
/// the largest **initial** diagonal are attributed to cancellation in the rank-1
/// update and clamped to zero. Anything more negative is a structured error, not
/// a clamp: it means the screened pair matrix is not numerically PSD at the
/// requested threshold.
const RESIDUAL_ROUNDOFF_SLACK: f64 = 1024.0;

/// Index of the canonical AO pair `(μ, ν)` in the packed lower-triangular
/// ordering `μ·(μ+1)/2 + ν` — the layout the qc.rs backend's packed pair
/// density uses.
#[must_use]
#[inline]
pub fn pair_index(mu: usize, nu: usize) -> usize {
    if mu >= nu {
        mu * (mu + 1) / 2 + nu
    } else {
        nu * (nu + 1) / 2 + mu
    }
}

/// Number of canonical AO pairs for `nao` basis functions.
#[must_use]
#[inline]
pub fn pair_count(nao: usize) -> usize {
    nao * (nao + 1) / 2
}

/// Resident-byte admission model of one [`EriBuilder::cholesky_decompose`] call.
///
/// The audit's `n_pair · rank · 8` was only the final factor. The build also
/// holds the panel-major selection arena, the packed `f64` pivot metric `C`, the
/// selection column buffer, and the bookkeeping arrays — and it holds the arena
/// *and* the metric at the same time. This is the whole sum, evaluated with
/// checked integer arithmetic:
///
/// ```text
///   M_CD(r) = 8·n_pair·(r + b − 1)      selection arena, b = panel width
///           + 4·r·(r + 1)               packed lower-triangular C (f64)
///           + 8·n_pair·n_col_max        selection column buffer
///           + 17·n_pair + 5·n_sp        diagonal, owner, active, bitmap, live
/// ```
///
/// The arena term dominates the projection phase's `8·n_pair·r`, and the arena
/// is dropped before the final factor is allocated, so the sum bounds both
/// phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CholeskyMemoryModel {
    n_pair: usize,
    max_block_columns: usize,
    shell_pair_count: usize,
    panel_width: usize,
}

impl CholeskyMemoryModel {
    /// Model for an explicit shape. `panel_width` is clamped to at least one.
    #[must_use]
    pub fn new(
        n_pair: usize,
        max_block_columns: usize,
        shell_pair_count: usize,
        panel_width: usize,
    ) -> Self {
        Self {
            n_pair,
            max_block_columns,
            shell_pair_count,
            panel_width: panel_width.max(1),
        }
    }

    /// Canonical AO pairs.
    #[must_use]
    pub fn n_pair(&self) -> usize {
        self.n_pair
    }

    /// Widest ket shell-pair block, in columns.
    #[must_use]
    pub fn max_block_columns(&self) -> usize {
        self.max_block_columns
    }

    /// Selection-arena panel width in columns.
    #[must_use]
    pub fn panel_width(&self) -> usize {
        self.panel_width
    }

    /// Peak resident build bytes at rank `rank`, or `None` on integer overflow.
    #[must_use]
    pub fn bytes_at_rank(&self, rank: usize) -> Option<usize> {
        const F64: usize = std::mem::size_of::<f64>();
        const U32: usize = std::mem::size_of::<u32>();

        // Selection arena: ceil(rank / b) panels of n_pair × b f64.
        let panels = rank.div_ceil(self.panel_width);
        let arena = panels
            .checked_mul(self.panel_width)?
            .checked_mul(self.n_pair)?
            .checked_mul(F64)?;
        // Packed lower triangle of C: r(r+1)/2 f64.
        let metric = rank
            .checked_mul(rank.checked_add(1)?)?
            .checked_div(2)?
            .checked_mul(F64)?;
        let columns = self
            .n_pair
            .checked_mul(self.max_block_columns)?
            .checked_mul(F64)?;
        // diag (f64) + pair_owner (u32) + active (u32) + selected bitmap (u8).
        let bookkeeping = self
            .n_pair
            .checked_mul(F64 + U32 + U32 + 1)?
            // shell_pair_live (u32) + bra_live (bool).
            .checked_add(self.shell_pair_count.checked_mul(U32 + 1)?)?;

        arena
            .checked_add(metric)?
            .checked_add(columns)?
            .checked_add(bookkeeping)
    }

    /// Largest rank whose modelled build fits in `budget_bytes`.
    ///
    /// Zero means the fixed overhead alone already exceeds the budget, in which
    /// case [`EriBuilder::cholesky_decompose`] should not be attempted at all.
    #[must_use]
    pub fn max_rank(&self, budget_bytes: usize) -> usize {
        let fits = |rank: usize| {
            self.bytes_at_rank(rank)
                .is_some_and(|bytes| bytes <= budget_bytes)
        };
        if !fits(0) {
            return 0;
        }
        if fits(self.n_pair) {
            return self.n_pair;
        }
        // `bytes_at_rank` is nondecreasing in `rank`, so bisect.
        let (mut lo, mut hi) = (0usize, self.n_pair);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// Knobs for [`EriBuilder::cholesky_decompose`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CholeskyEriOptions {
    /// Stopping criterion `max_I R[I,I] ≤ delta`. This is the quantity the
    /// error bounds are expressed in.
    pub delta: f64,
    /// Cauchy–Schwarz shell-pair product threshold for the **step-1** column
    /// evaluation that drives pivot selection.
    ///
    /// Must satisfy `0 ≤ selection_tau ≤ delta`; the module documentation proves
    /// that under that relation no active row–pivot quartet can be screened
    /// away, so both the pivot order and the triangular factor `C` are the
    /// unscreened ones. Values above `delta` are rejected rather than silently
    /// invalidating the certificate.
    pub selection_tau: f64,
    /// Cauchy–Schwarz threshold for the **step-2** gather of `V[:, P]`.
    ///
    /// `0` (the default) keeps the inner projection exact, which is what makes
    /// `|V − L Lᵀ| ≤ delta` — and hence every published bound — rigorous. Any
    /// nonzero value selects the *uncertified* screened-projection fast mode:
    /// the build still succeeds and the factor is still usable, but
    /// [`CholeskyEri::is_certified`] turns `false` and the error-bound
    /// accessors refuse with [`CholeskyEriError::UncertifiedBound`].
    pub projection_tau: f64,
    /// Screening threshold of the *reference* operator the factor will be
    /// compared against, if any.
    ///
    /// The certificate bounds `|V − L Lᵀ|` by `delta`. If the comparison
    /// operator is itself a direct build screened at `τ_ref`, the triangle
    /// inequality widens the published bound to `delta + τ_ref`. Leave it at `0`
    /// when comparing against the unscreened operator.
    pub reference_screen_tau: f64,
    /// Blocked-pivot span. One shell-quartet evaluation produces the columns of
    /// *every* AO pair in the pivot's ket shell pair, so those columns are all
    /// available for free. `span` decides how many of them are consumed before
    /// the next block is evaluated: a pair is taken as a pivot while its
    /// residual diagonal exceeds `span · (global max diagonal at block entry)`.
    ///
    /// `1.0` reproduces strict greedy pivoting (one pivot per evaluated block);
    /// smaller values trade a slightly larger rank for far fewer integral
    /// evaluations. Must lie in `(0, 1]`.
    pub span: f64,
    /// Worker threads; `0` asks the platform.
    pub threads: usize,
    /// Abort if the rank would exceed this. `0` means "up to `n_pair`".
    pub max_rank: usize,
}

impl Default for CholeskyEriOptions {
    fn default() -> Self {
        Self::new(1e-10)
    }
}

impl CholeskyEriOptions {
    /// Certified options for a target residual `delta`: step-1 screening at
    /// `delta` (the largest value that provably cannot perturb the pivot set or
    /// `C`), an exact inner projection, and an unscreened reference.
    #[must_use]
    pub fn new(delta: f64) -> Self {
        Self {
            delta,
            selection_tau: delta,
            projection_tau: 0.0,
            reference_screen_tau: 0.0,
            span: 1e-2,
            threads: 0,
            max_rank: 0,
        }
    }

    /// Override the step-1 selection threshold (must stay `≤ delta`).
    #[must_use]
    pub fn selection_tau(mut self, tau: f64) -> Self {
        self.selection_tau = tau;
        self
    }

    /// Select the **uncertified** screened-projection fast mode.
    ///
    /// The name is deliberate: any nonzero value voids the `delta` residual
    /// bound and every certificate derived from it.
    #[must_use]
    pub fn uncertified_projection_tau(mut self, tau: f64) -> Self {
        self.projection_tau = tau;
        self
    }

    /// Declare the screening threshold of the reference operator the factor will
    /// be compared with, widening the published bounds to `delta + tau`.
    #[must_use]
    pub fn reference_screen_tau(mut self, tau: f64) -> Self {
        self.reference_screen_tau = tau;
        self
    }

    /// Override the blocked-pivot span (`1.0` = strict greedy).
    #[must_use]
    pub fn span(mut self, span: f64) -> Self {
        self.span = span;
        self
    }

    /// Override the worker count (`0` = platform default).
    #[must_use]
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Override the rank ceiling (`0` = `n_pair`).
    #[must_use]
    pub fn max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = max_rank;
        self
    }

    /// Derive the rank ceiling from a resident-byte budget through
    /// [`CholeskyMemoryModel::max_rank`].
    #[must_use]
    pub fn max_rank_for_budget(mut self, model: CholeskyMemoryModel, budget_bytes: usize) -> Self {
        self.max_rank = model.max_rank(budget_bytes);
        self
    }

    /// Whether these options produce a factor whose error bounds are rigorous.
    #[must_use]
    pub fn is_certified(&self) -> bool {
        self.projection_tau == 0.0
    }
}

/// Failure modes of the pivoted Cholesky build and its replay.
#[derive(Debug, Clone, PartialEq)]
pub enum CholeskyEriError {
    /// An option was outside its admissible range.
    InvalidOption {
        /// Which option.
        option: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// The Schwarz bound array had the wrong length.
    ShellBoundsLength {
        /// `n_shell²`.
        expected: usize,
        /// What was passed.
        got: usize,
    },
    /// A density / packed vector had the wrong length.
    LengthMismatch {
        /// Required length.
        expected: usize,
        /// What was passed.
        got: usize,
    },
    /// `max_I R[I,I] > delta` was still true at the rank ceiling.
    RankLimit {
        /// The ceiling that was hit.
        max_rank: usize,
        /// The residual diagonal that remained.
        residual: f64,
    },
    /// A pivot's residual diagonal was not positive — the screened matrix is
    /// not numerically positive semidefinite at the requested `delta`.
    NotPositiveSemidefinite {
        /// Offending canonical pair index.
        pair: usize,
        /// Its residual diagonal.
        value: f64,
    },
    /// An initial or updated residual diagonal was NaN or infinite. Such a value
    /// is neither active nor converged, so it can never be screened out by a
    /// comparison and must be refused explicitly.
    NonFiniteDiagonal {
        /// Offending canonical pair index.
        pair: usize,
        /// Its diagonal.
        value: f64,
    },
    /// A residual diagonal was negative by more than the documented roundoff
    /// allowance. Smaller negatives are clamped to zero.
    NegativeDiagonal {
        /// Offending canonical pair index.
        pair: usize,
        /// Its diagonal.
        value: f64,
        /// The clamp allowance that was exceeded.
        allowance: f64,
    },
    /// The same canonical pair was selected as a pivot twice. This is an
    /// internal invariant violation, reported instead of being masked by the
    /// repeated pivot's residual cancelling to zero.
    RepeatedPivot {
        /// The pair that was selected again.
        pair: usize,
        /// The step at which the repeat happened.
        step: usize,
    },
    /// An error bound was requested from a factor built with a nonzero
    /// [`CholeskyEriOptions::projection_tau`], whose residual is not certified.
    UncertifiedBound {
        /// The projection threshold that voided the certificate.
        projection_tau: f64,
    },
}

impl fmt::Display for CholeskyEriError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CholeskyEriError::InvalidOption { option, value } => {
                write!(f, "Cholesky option `{option}` is out of range: {value}")
            }
            CholeskyEriError::ShellBoundsLength { expected, got } => write!(
                f,
                "Schwarz bound array has {got} elements, expected n_shell² = {expected}"
            ),
            CholeskyEriError::LengthMismatch { expected, got } => {
                write!(f, "vector has {got} elements, expected {expected}")
            }
            CholeskyEriError::RankLimit { max_rank, residual } => write!(
                f,
                "pivoted Cholesky hit the rank ceiling {max_rank} with residual diagonal {residual:e}"
            ),
            CholeskyEriError::NotPositiveSemidefinite { pair, value } => write!(
                f,
                "residual diagonal at pair {pair} is {value:e}; the screened pair matrix is not \
                 positive semidefinite at this threshold"
            ),
            CholeskyEriError::NonFiniteDiagonal { pair, value } => write!(
                f,
                "residual diagonal at pair {pair} is {value}, which is not finite"
            ),
            CholeskyEriError::NegativeDiagonal {
                pair,
                value,
                allowance,
            } => write!(
                f,
                "residual diagonal at pair {pair} is {value:e}, more negative than the \
                 roundoff allowance {allowance:e}"
            ),
            CholeskyEriError::RepeatedPivot { pair, step } => write!(
                f,
                "pair {pair} was selected as a pivot twice (again at step {step})"
            ),
            CholeskyEriError::UncertifiedBound { projection_tau } => write!(
                f,
                "this factor used a screened inner projection (projection_tau = {projection_tau:e}); \
                 its residual is not certified and no error bound can be published"
            ),
        }
    }
}

impl std::error::Error for CholeskyEriError {}

/// Cost and accuracy record of one [`EriBuilder::cholesky_decompose`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CholeskyEriStats {
    /// `nao` of the decomposed basis.
    pub nao: usize,
    /// `nao·(nao+1)/2`.
    pub n_pair: usize,
    /// Number of Cholesky vectors.
    pub rank: usize,
    /// The requested stopping criterion.
    pub delta: f64,
    /// The step-1 Schwarz threshold.
    pub selection_tau: f64,
    /// The step-2 Schwarz threshold (`0` for a certified build).
    pub projection_tau: f64,
    /// The reference operator's screening threshold, added to the bounds.
    pub reference_screen_tau: f64,
    /// Whether the published error bounds are rigorous.
    pub certified: bool,
    /// Largest residual diagonal left when pivoting stopped (`≤ delta`).
    pub max_residual_diagonal: f64,
    /// Distinct ket shell-pair blocks whose columns were evaluated in step 1.
    pub selection_blocks: usize,
    /// Shell quartets evaluated while selecting pivots (step 1).
    pub selection_quartets: usize,
    /// Shell quartets evaluated while gathering `V[:, P]` (step 2).
    pub projection_quartets: usize,
    /// Panels the selection arena allocated.
    pub selection_panels: usize,
    /// Peak bytes held by the selection arena.
    pub selection_arena_bytes: usize,
    /// Wall seconds spent on the initial diagonal `(I|I)`.
    pub diagonal_seconds: f64,
    /// Wall seconds spent in step 1 (pivot selection).
    pub selection_seconds: f64,
    /// Wall seconds spent gathering `V[:, P]`.
    pub projection_seconds: f64,
    /// Wall seconds spent in the triangular solve `L = V[:,P] C⁻ᵀ`.
    pub solve_seconds: f64,
    /// Total wall seconds.
    pub total_seconds: f64,
}

impl CholeskyEriStats {
    /// `rank / nao` — the figure of merit the memory audit is written in.
    #[must_use]
    pub fn rank_over_nao(&self) -> f64 {
        if self.nao == 0 {
            0.0
        } else {
            self.rank as f64 / self.nao as f64
        }
    }

    /// `f64` bytes held by the Cholesky factor.
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.n_pair
            .saturating_mul(self.rank)
            .saturating_mul(std::mem::size_of::<f64>())
    }
}

/// A pivoted Cholesky factor of the AO-pair ERI matrix, plus the replay that
/// turns it back into a Coulomb matrix.
#[derive(Debug, Clone)]
pub struct CholeskyEri {
    nao: usize,
    n_pair: usize,
    rank: usize,
    /// `n_pair × rank`, row-major: one contiguous Cholesky *row* per AO pair.
    vectors: Box<[f64]>,
    pivots: Box<[usize]>,
    stats: CholeskyEriStats,
}

impl CholeskyEri {
    /// Basis functions.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// Canonical AO pairs, `nao·(nao+1)/2`.
    #[must_use]
    pub fn n_pair(&self) -> usize {
        self.n_pair
    }

    /// Number of Cholesky vectors.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The pivot pair indices, in selection order.
    #[must_use]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// The factor itself, `n_pair × rank` row-major.
    #[must_use]
    pub fn vectors(&self) -> &[f64] {
        &self.vectors
    }

    /// Resident `f64` bytes of the factor. The factor is a boxed slice, so this
    /// is its exact payload length — there is no container capacity slack.
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.vectors.len() * std::mem::size_of::<f64>()
    }

    /// Build cost and accuracy record.
    #[must_use]
    pub fn stats(&self) -> CholeskyEriStats {
        self.stats
    }

    /// Whether the inner projection was exact, and hence whether
    /// [`Self::coulomb_error_bound`] and [`Self::energy_error_bound`] can
    /// publish a rigorous number.
    #[must_use]
    pub fn is_certified(&self) -> bool {
        self.stats.certified
    }

    /// Pack a row-major `nao²` AO density into the canonical pair vector this
    /// factor contracts with: the diagonal entry is `D[μ,μ]` and an
    /// off-diagonal entry is `D[μ,ν] + D[ν,μ]`.
    ///
    /// This mirrors the qc.rs backend's `pack_density` for `nset = 1`, so
    /// `y = V x` reproduces `J[μ,ν] = Σ_λσ D[λ,σ] (μν|λσ)` over the *full*
    /// (not just triangular) `λσ` sum, for symmetric and nonsymmetric `D`
    /// alike.
    ///
    /// # Errors
    /// [`CholeskyEriError::LengthMismatch`] if `density.len() != nao²`.
    pub fn pack_density(&self, density: &[f64]) -> Result<Vec<f64>, CholeskyEriError> {
        let expected = self.nao * self.nao;
        if density.len() != expected {
            return Err(CholeskyEriError::LengthMismatch {
                expected,
                got: density.len(),
            });
        }
        let mut packed = vec![0.0; self.n_pair];
        for row in 0..self.nao {
            for col in 0..=row {
                let lower = density[row * self.nao + col];
                packed[row * (row + 1) / 2 + col] = if row == col {
                    lower
                } else {
                    lower + density[col * self.nao + row]
                };
            }
        }
        Ok(packed)
    }

    /// Scatter a packed pair vector back into a symmetric row-major `nao²`
    /// matrix.
    ///
    /// # Errors
    /// [`CholeskyEriError::LengthMismatch`] if `packed.len() != n_pair`.
    pub fn expand_packed(&self, packed: &[f64]) -> Result<Vec<f64>, CholeskyEriError> {
        if packed.len() != self.n_pair {
            return Err(CholeskyEriError::LengthMismatch {
                expected: self.n_pair,
                got: packed.len(),
            });
        }
        let mut full = vec![0.0; self.nao * self.nao];
        for row in 0..self.nao {
            for col in 0..=row {
                let value = packed[row * (row + 1) / 2 + col];
                full[row * self.nao + col] = value;
                full[col * self.nao + row] = value;
            }
        }
        Ok(full)
    }

    /// The replay: `y = L (Lᵀ x)` in pair space, as two dense products.
    ///
    /// `threads = 0` asks the platform for a worker count. The cross-thread
    /// reduction of `z = Lᵀ x` sums per-chunk partials in fixed chunk order, so
    /// the result does not depend on scheduling.
    ///
    /// # Errors
    /// [`CholeskyEriError::LengthMismatch`] if `packed.len() != n_pair`.
    pub fn contract_packed(
        &self,
        packed: &[f64],
        threads: usize,
    ) -> Result<Vec<f64>, CholeskyEriError> {
        if packed.len() != self.n_pair {
            return Err(CholeskyEriError::LengthMismatch {
                expected: self.n_pair,
                got: packed.len(),
            });
        }
        if self.rank == 0 {
            return Ok(vec![0.0; self.n_pair]);
        }
        let workers = worker_count(threads);
        let rank = self.rank;
        // The `z = Lᵀ x` half is a reduction, so its result depends on how the
        // rows are grouped. The chunk size is therefore a **constant**, not a
        // function of the worker count: the queue hands the same chunks to
        // however many threads exist, and the partials are summed in chunk
        // order, so the replay is bit-identical at any thread count.
        const REPLAY_CHUNK_ROWS: usize = 512;
        let chunk_rows = REPLAY_CHUNK_ROWS;

        let row_chunks: Vec<&[f64]> = self.vectors.chunks(chunk_rows * rank).collect();
        let x_chunks: Vec<&[f64]> = packed.chunks(chunk_rows).collect();
        let mut partials = vec![vec![0.0_f64; rank]; row_chunks.len()];

        {
            let slots: Mutex<Vec<(usize, &mut Vec<f64>)>> =
                Mutex::new(partials.iter_mut().enumerate().rev().collect());
            let row_chunks = &row_chunks;
            let x_chunks = &x_chunks;
            crate::scoped::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    handles.push(scope.spawn(|| loop {
                        let task = slots.lock().expect("Cholesky replay queue").pop();
                        let Some((index, out)) = task else { break };
                        let rows = row_chunks[index];
                        let xs = x_chunks[index];
                        for (row, &weight) in rows.chunks_exact(rank).zip(xs) {
                            if weight == 0.0 {
                                continue;
                            }
                            for (acc, &value) in out.iter_mut().zip(row) {
                                *acc += weight * value;
                            }
                        }
                    }));
                }
                for handle in handles {
                    handle.join().expect("Cholesky replay worker");
                }
            });
        }

        let mut z = vec![0.0_f64; rank];
        for partial in &partials {
            for (acc, &value) in z.iter_mut().zip(partial) {
                *acc += value;
            }
        }

        let mut y = vec![0.0_f64; self.n_pair];
        {
            let tasks: Mutex<Vec<(&[f64], &mut [f64])>> = Mutex::new(
                self.vectors
                    .chunks(chunk_rows * rank)
                    .zip(y.chunks_mut(chunk_rows))
                    .rev()
                    .collect(),
            );
            let z = &z;
            crate::scoped::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    handles.push(scope.spawn(|| loop {
                        let task = tasks.lock().expect("Cholesky replay queue").pop();
                        let Some((rows, out)) = task else { break };
                        for (row, slot) in rows.chunks_exact(rank).zip(out.iter_mut()) {
                            *slot = dot_exact(row, z);
                        }
                    }));
                }
                for handle in handles {
                    handle.join().expect("Cholesky replay worker");
                }
            });
        }

        Ok(y)
    }

    /// Full Coulomb matrix from a row-major `nao²` AO density:
    /// `J[μ,ν] = Σ_λσ D[λ,σ] (μν|λσ)`, evaluated as `L Lᵀ` in pair space.
    ///
    /// # Errors
    /// [`CholeskyEriError::LengthMismatch`] if `density.len() != nao²`.
    pub fn contract_coulomb(
        &self,
        density: &[f64],
        threads: usize,
    ) -> Result<Vec<f64>, CholeskyEriError> {
        let packed = self.pack_density(density)?;
        let y = self.contract_packed(&packed, threads)?;
        self.expand_packed(&y)
    }

    /// Rigorous elementwise Coulomb bound `‖ΔJ‖_∞ ≤ (δ + τ_ref) ‖x‖₁` for the
    /// packed pair density `x`, against a reference operator screened at
    /// [`CholeskyEriOptions::reference_screen_tau`].
    ///
    /// # Errors
    /// [`CholeskyEriError::LengthMismatch`] if `packed.len() != n_pair` — a
    /// shorter slice would understate the `‖x‖₁` the bound is built from.
    /// [`CholeskyEriError::UncertifiedBound`] if the inner projection was
    /// screened.
    pub fn coulomb_error_bound(&self, packed: &[f64]) -> Result<f64, CholeskyEriError> {
        let l1 = self.validated_l1(packed)?;
        Ok((self.stats.delta + self.stats.reference_screen_tau) * l1)
    }

    /// Rigorous Coulomb-energy bound `|ΔE_J| ≤ ((δ + τ_ref)/2) ‖x‖₁²`.
    ///
    /// # Errors
    /// As [`Self::coulomb_error_bound`].
    pub fn energy_error_bound(&self, packed: &[f64]) -> Result<f64, CholeskyEriError> {
        let l1 = self.validated_l1(packed)?;
        Ok(0.5 * (self.stats.delta + self.stats.reference_screen_tau) * l1 * l1)
    }

    fn validated_l1(&self, packed: &[f64]) -> Result<f64, CholeskyEriError> {
        if packed.len() != self.n_pair {
            return Err(CholeskyEriError::LengthMismatch {
                expected: self.n_pair,
                got: packed.len(),
            });
        }
        if !self.stats.certified {
            return Err(CholeskyEriError::UncertifiedBound {
                projection_tau: self.stats.projection_tau,
            });
        }
        Ok(packed.iter().map(|value| value.abs()).sum())
    }
}

impl Basis {
    /// Pivoted Cholesky decomposition of this basis's AO-pair ERI matrix, with
    /// Schwarz bounds computed internally. See
    /// [`EriBuilder::cholesky_decompose`].
    ///
    /// # Errors
    /// See [`CholeskyEriError`].
    pub fn cholesky_eri(
        &self,
        options: &CholeskyEriOptions,
    ) -> Result<CholeskyEri, CholeskyEriError> {
        let bounds = self.schwarz_bounds();
        EriBuilder::new(self).cholesky_decompose(&bounds, options)
    }
}

/// A ket shell pair together with the columns to extract from it.
struct KetBlock {
    k: usize,
    l: usize,
    /// `(c, d, column)`: ket-internal component indices and the destination
    /// column of the output.
    cols: Vec<(u32, u32, u32)>,
}

/// Panel-major working set for the step-1 partial Cholesky rows.
///
/// Storage is `panels[t / b][I · b + t % b]` for row `I`, column `t`. Old panels
/// are immutable; only the last one is written. Every panel is one exact
/// allocation, so there is no per-row capacity slack and no allocator churn when
/// rows deactivate.
struct SelectionArena {
    n_pair: usize,
    panel_width: usize,
    panels: Vec<Box<[f64]>>,
    filled: usize,
}

impl SelectionArena {
    fn new(n_pair: usize, panel_width: usize) -> Self {
        Self {
            n_pair,
            panel_width: panel_width.max(1),
            panels: Vec::new(),
            filled: 0,
        }
    }

    fn filled(&self) -> usize {
        self.filled
    }

    fn panel_count(&self) -> usize {
        self.panels.len()
    }

    fn bytes(&self) -> usize {
        self.panels
            .len()
            .saturating_mul(self.n_pair)
            .saturating_mul(self.panel_width)
            .saturating_mul(std::mem::size_of::<f64>())
    }

    /// Make column `self.filled` writable and return
    /// `(old panels, current panel, local column)`.
    fn open_column(&mut self) -> (&[Box<[f64]>], &mut [f64], usize) {
        let local = self.filled % self.panel_width;
        if local == 0 {
            self.panels
                .push(vec![0.0_f64; self.n_pair * self.panel_width].into_boxed_slice());
        }
        let (current, old) = self
            .panels
            .split_last_mut()
            .expect("a panel was just ensured");
        (old, &mut current[..], local)
    }

    fn commit_column(&mut self) {
        self.filled += 1;
    }

    /// Copy row `row`'s `filled` partial-Cholesky entries into `out`.
    fn gather_row(&self, row: usize, out: &mut Vec<f64>) {
        out.clear();
        out.reserve(self.filled);
        let full_panels = self.filled / self.panel_width;
        let tail = self.filled % self.panel_width;
        for panel in &self.panels[..full_panels] {
            let base = row * self.panel_width;
            out.extend_from_slice(&panel[base..base + self.panel_width]);
        }
        if tail > 0 {
            let panel = &self.panels[full_panels];
            let base = row * self.panel_width;
            out.extend_from_slice(&panel[base..base + tail]);
        }
        debug_assert_eq!(out.len(), self.filled);
    }
}

/// `Σ_{s < filled} row[s] · pivot_row[s]`, reading the old panels (shared) and
/// the caller's own mutable slice of the current panel.
///
/// `local_row` indexes into `current`, which is the caller's chunk of the
/// current panel; `row` indexes into the immutable old panels. The segment
/// lengths are exact, in fixed panel order, so the sum is deterministic.
#[inline]
fn arena_row_dot(
    old_panels: &[Box<[f64]>],
    current: &[f64],
    panel_width: usize,
    row: usize,
    local_row: usize,
    local_column: usize,
    pivot_row: &[f64],
) -> f64 {
    // The four accumulators run *across* panel boundaries rather than being
    // reduced per panel: the panel split is a storage decision, not an
    // arithmetic one, and folding at every boundary would both cost a reduction
    // per panel and stall the four dependency chains at each one. The order is
    // still fixed, so the result is deterministic.
    let (mut a, mut b, mut c, mut d) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (index, panel) in old_panels.iter().enumerate() {
        let base = row * panel_width;
        let start = index * panel_width;
        accumulate4(
            &mut a,
            &mut b,
            &mut c,
            &mut d,
            &panel[base..base + panel_width],
            &pivot_row[start..start + panel_width],
        );
    }
    if local_column > 0 {
        let base = local_row * panel_width;
        let start = old_panels.len() * panel_width;
        accumulate4(
            &mut a,
            &mut b,
            &mut c,
            &mut d,
            &current[base..base + local_column],
            &pivot_row[start..start + local_column],
        );
    }
    (a + b) + (c + d)
}

/// Advance four independent dot-product accumulators over one equal-length
/// segment pair. Split out so a segmented row can keep one set of chains alive
/// across every segment.
#[inline(always)]
fn accumulate4(a: &mut f64, b: &mut f64, c: &mut f64, d: &mut f64, left: &[f64], right: &[f64]) {
    assert_eq!(
        left.len(),
        right.len(),
        "Cholesky dot product operands must have equal length"
    );
    let n = left.len();
    let mut index = 0;
    while index + 4 <= n {
        *a += left[index] * right[index];
        *b += left[index + 1] * right[index + 1];
        *c += left[index + 2] * right[index + 2];
        *d += left[index + 3] * right[index + 3];
        index += 4;
    }
    while index < n {
        *a += left[index] * right[index];
        index += 1;
    }
}

impl EriBuilder<'_> {
    /// Resident-byte admission model for [`Self::cholesky_decompose`] on this
    /// basis.
    #[must_use]
    pub fn cholesky_memory_model(&self) -> CholeskyMemoryModel {
        let nfunc = self.shell_nfunc();
        let max_block_columns = self
            .bra_pairs()
            .iter()
            .map(|&(k, l)| {
                if k == l {
                    nfunc[k] * (nfunc[k] + 1) / 2
                } else {
                    nfunc[k] * nfunc[l]
                }
            })
            .max()
            .unwrap_or(0);
        CholeskyMemoryModel::new(
            pair_count(self.nao()),
            max_block_columns,
            self.bra_pairs().len(),
            SELECTION_PANEL_WIDTH,
        )
    }

    /// Largest rank whose modelled build fits in `budget_bytes`.
    #[must_use]
    pub fn cholesky_max_rank_for_budget(&self, budget_bytes: usize) -> usize {
        self.cholesky_memory_model().max_rank(budget_bytes)
    }

    /// Pivoted Cholesky decomposition `V ≈ L Lᵀ` of the AO-pair ERI matrix,
    /// with the columns of `V` produced on the fly from the shell-quartet path.
    ///
    /// `schwarz_bounds` is the row-major `n_shell²` array from
    /// [`Basis::schwarz_bounds`], or its packed canonical triangle.
    ///
    /// # Errors
    /// See [`CholeskyEriError`].
    #[allow(clippy::too_many_lines)]
    pub fn cholesky_decompose(
        &self,
        schwarz_bounds: &[f64],
        options: &CholeskyEriOptions,
    ) -> Result<CholeskyEri, CholeskyEriError> {
        let started = Instant::now();
        let nsh = self.shell_count();
        if !shell_pair_bounds_len_ok(schwarz_bounds, nsh) {
            return Err(CholeskyEriError::ShellBoundsLength {
                expected: nsh * nsh,
                got: schwarz_bounds.len(),
            });
        }
        if !(options.delta.is_finite() && options.delta > 0.0) {
            return Err(CholeskyEriError::InvalidOption {
                option: "delta",
                value: options.delta,
            });
        }
        if !(options.span.is_finite() && options.span > 0.0 && options.span <= 1.0) {
            return Err(CholeskyEriError::InvalidOption {
                option: "span",
                value: options.span,
            });
        }
        // `selection_tau <= delta` is what keeps the pivot set and `C`
        // unscreened; see the module documentation.
        if !(options.selection_tau.is_finite()
            && options.selection_tau >= 0.0
            && options.selection_tau <= options.delta)
        {
            return Err(CholeskyEriError::InvalidOption {
                option: "selection_tau",
                value: options.selection_tau,
            });
        }
        if !(options.projection_tau.is_finite() && options.projection_tau >= 0.0) {
            return Err(CholeskyEriError::InvalidOption {
                option: "projection_tau",
                value: options.projection_tau,
            });
        }
        if !(options.reference_screen_tau.is_finite() && options.reference_screen_tau >= 0.0) {
            return Err(CholeskyEriError::InvalidOption {
                option: "reference_screen_tau",
                value: options.reference_screen_tau,
            });
        }

        let nao = self.nao();
        let n_pair = pair_count(nao);
        let delta = options.delta;
        let selection_tau = options.selection_tau;
        let projection_tau = options.projection_tau;
        let workers = worker_count(options.threads);
        let rank_ceiling = if options.max_rank == 0 {
            n_pair
        } else {
            options.max_rank.min(n_pair)
        };

        // --- diagonal (I|I) -------------------------------------------------
        let diagonal_start = Instant::now();
        let mut diag = self.pair_diagonal(n_pair, workers);
        let diagonal_seconds = diagonal_start.elapsed().as_secs_f64();

        let roundoff_allowance = validate_initial_diagonal(&mut diag)?;

        // Map each canonical AO pair to the canonical shell pair that owns it,
        // so a shell pair can be skipped once every pair it owns has converged.
        let pair_owner = self.pair_owner_map(n_pair);
        let mut shell_pair_live = vec![0_u32; self.bra_pairs().len()];
        for &owner in &pair_owner {
            shell_pair_live[owner as usize] += 1;
        }

        // --- step 1: pivot selection ---------------------------------------
        let selection_start = Instant::now();
        let mut active: Vec<u32> = (0..n_pair as u32)
            .filter(|&pair| diag[pair as usize] > delta)
            .collect();
        for pair in 0..n_pair {
            if diag[pair] <= delta {
                shell_pair_live[pair_owner[pair] as usize] -= 1;
            }
        }
        let mut bra_live: Vec<bool> = shell_pair_live.iter().map(|&count| count > 0).collect();

        let mut arena = SelectionArena::new(n_pair, SELECTION_PANEL_WIDTH);
        // Lower-triangular factor of M = V[P, P], packed: row `t` occupies
        // `cfac[t(t+1)/2 .. t(t+1)/2 + t + 1]`. One growing allocation instead
        // of `r` variable-size rows.
        let mut cfac: Vec<f64> = Vec::new();
        let mut pivots: Vec<usize> = Vec::new();
        let mut selected = vec![false; n_pair];
        let mut pivot_row: Vec<f64> = Vec::new();

        // One exact allocation for the widest ket block, reused for every block.
        let max_block_columns = self.cholesky_memory_model().max_block_columns();
        let mut column_buffer =
            vec![0.0_f64; n_pair.saturating_mul(max_block_columns)].into_boxed_slice();
        let mut selection_blocks = 0_usize;
        let mut selection_quartets = 0_usize;

        let ket_pairs_of = |k: usize, l: usize| -> Vec<(u32, u32, u32)> {
            let (nk, nl) = (self.shell_nfunc()[k], self.shell_nfunc()[l]);
            let mut cols = Vec::with_capacity(nk * nl);
            let mut column = 0_u32;
            for c in 0..nk {
                let dmax = if k == l { c + 1 } else { nl };
                for d in 0..dmax {
                    cols.push((c as u32, d as u32, column));
                    column += 1;
                }
            }
            cols
        };

        while let Some(head) = argmax_active(&active, &diag) {
            let head_value = diag[head];
            if head_value <= delta {
                break;
            }
            // The ket shell pair that owns the current global maximum. One
            // quartet sweep produces every column of that block.
            let block = pair_owner[head] as usize;
            let (k, l) = self.bra_pairs()[block];
            let cols = ket_pairs_of(k, l);
            let ncol = cols.len();
            debug_assert!(ncol <= max_block_columns);
            let block_pairs: Vec<usize> = cols
                .iter()
                .map(|&(c, d, _)| {
                    pair_index(
                        self.shell_offsets()[k] + c as usize,
                        self.shell_offsets()[l] + d as usize,
                    )
                })
                .collect();

            // Only the active rows are ever read back, so only they need
            // clearing: a screened-away bra block must contribute a hard zero.
            for &row in &active {
                let base = row as usize * ncol;
                column_buffer[base..base + ncol].fill(0.0);
            }
            selection_quartets += self.fill_columns(
                schwarz_bounds,
                selection_tau,
                &[KetBlock { k, l, cols }],
                ncol,
                &mut column_buffer[..n_pair * ncol],
                Some(&bra_live),
                workers,
            );
            selection_blocks += 1;

            // Consume pivots from this block while they stay within `span` of
            // the global maximum measured on entry.
            let floor = (head_value * options.span).max(delta);
            let mut taken = 0_usize;
            loop {
                // `block_pairs` is ascending in pair index, and the comparison
                // is strict, so ties go to the smaller index.
                let mut best: Option<(usize, usize)> = None;
                for (column, &pair) in block_pairs.iter().enumerate() {
                    let value = diag[pair];
                    if value <= delta {
                        continue;
                    }
                    match best {
                        Some((_, previous)) if !value.total_cmp(&diag[previous]).is_gt() => {}
                        _ => best = Some((column, pair)),
                    }
                }
                let Some((column, pivot)) = best else { break };
                if taken > 0 && diag[pivot] <= floor {
                    break;
                }
                if pivots.len() >= rank_ceiling {
                    return Err(CholeskyEriError::RankLimit {
                        max_rank: rank_ceiling,
                        residual: diag[pivot],
                    });
                }
                if selected[pivot] {
                    return Err(CholeskyEriError::RepeatedPivot {
                        pair: pivot,
                        step: pivots.len(),
                    });
                }

                let pivot_diagonal = diag[pivot];
                if !pivot_diagonal.is_finite() {
                    return Err(CholeskyEriError::NonFiniteDiagonal {
                        pair: pivot,
                        value: pivot_diagonal,
                    });
                }
                if pivot_diagonal <= 0.0 {
                    return Err(CholeskyEriError::NotPositiveSemidefinite {
                        pair: pivot,
                        value: pivot_diagonal,
                    });
                }
                let scale = pivot_diagonal.sqrt();

                // The pivot's own partial row, plus the new diagonal entry, is
                // exactly row `step` of the triangular factor C of V[P, P].
                arena.gather_row(pivot, &mut pivot_row);
                debug_assert_eq!(pivot_row.len(), arena.filled());
                cfac.extend_from_slice(&pivot_row);
                cfac.push(scale);
                selected[pivot] = true;
                pivots.push(pivot);

                let panel_width = arena.panel_width;
                let filled = arena.filled();
                let (old_panels, current, local_column) = arena.open_column();
                let violation = rank_one_update(
                    old_panels,
                    current,
                    panel_width,
                    local_column,
                    &mut diag,
                    &column_buffer[..n_pair * ncol],
                    ncol,
                    column,
                    &pivot_row,
                    scale,
                    delta,
                    roundoff_allowance,
                    workers,
                );
                arena.commit_column();
                debug_assert_eq!(arena.filled(), filled + 1);
                if let Some((pair, value)) = violation {
                    return Err(if value.is_finite() {
                        CholeskyEriError::NegativeDiagonal {
                            pair,
                            value,
                            allowance: roundoff_allowance,
                        }
                    } else {
                        CholeskyEriError::NonFiniteDiagonal { pair, value }
                    });
                }

                // Deactivate everything that has converged: stop updating it
                // and, once a whole shell pair has converged, stop evaluating
                // that bra block at all.
                active.retain(|&row| {
                    let row = row as usize;
                    if diag[row] > delta {
                        return true;
                    }
                    let owner = pair_owner[row] as usize;
                    shell_pair_live[owner] -= 1;
                    if shell_pair_live[owner] == 0 {
                        bra_live[owner] = false;
                    }
                    false
                });
                taken += 1;
            }
            if taken == 0 {
                // The block's columns did not move any diagonal above `delta`:
                // the head pair is numerically converged. Guard against a
                // non-terminating outer loop.
                return Err(CholeskyEriError::NotPositiveSemidefinite {
                    pair: head,
                    value: head_value,
                });
            }
        }

        let max_residual_diagonal = validated_max_residual(&diag, roundoff_allowance)?;
        let selection_panels = arena.panel_count();
        let selection_arena_bytes = arena.bytes();
        drop(active);
        drop(arena);
        drop(column_buffer);
        drop(selected);
        drop(pivot_row);
        let selection_seconds = selection_start.elapsed().as_secs_f64();

        let rank = pivots.len();
        debug_assert_eq!(cfac.len(), rank * (rank + 1) / 2);

        // --- step 2: inner projection --------------------------------------
        let projection_start = Instant::now();
        let mut vectors = vec![0.0_f64; n_pair * rank];
        let projection_quartets = if rank == 0 {
            0
        } else {
            let blocks = self.group_pivots(&pivots);
            self.fill_columns(
                schwarz_bounds,
                projection_tau,
                &blocks,
                rank,
                &mut vectors,
                None,
                workers,
            )
        };
        let projection_seconds = projection_start.elapsed().as_secs_f64();

        // L = V[:, P] · C⁻ᵀ, one forward substitution per row.
        let solve_start = Instant::now();
        if rank > 0 {
            triangular_solve_rows(&mut vectors, &cfac, rank, workers);
        }
        let solve_seconds = solve_start.elapsed().as_secs_f64();

        Ok(CholeskyEri {
            nao,
            n_pair,
            rank,
            vectors: vectors.into_boxed_slice(),
            pivots: pivots.into_boxed_slice(),
            stats: CholeskyEriStats {
                nao,
                n_pair,
                rank,
                delta,
                selection_tau,
                projection_tau,
                reference_screen_tau: options.reference_screen_tau,
                certified: projection_tau == 0.0,
                max_residual_diagonal,
                selection_blocks,
                selection_quartets,
                projection_quartets,
                selection_panels,
                selection_arena_bytes,
                diagonal_seconds,
                selection_seconds,
                projection_seconds,
                solve_seconds,
                total_seconds: started.elapsed().as_secs_f64(),
            },
        })
    }

    /// `D[I] = (I|I)` over canonical AO pairs, from the `(ij|ij)` shell blocks.
    ///
    /// The parallel grain is the **bra shell**: shell `i` owns exactly the AO
    /// rows `μ ∈ i`, whose packed pair indices form the contiguous run
    /// `pair_count(offs[i]) .. pair_count(offs[i] + nfunc[i])`. Workers
    /// therefore write provably disjoint `&mut` slabs of the final array — no
    /// per-worker `(pair, value)` staging vector and no central copy.
    fn pair_diagonal(&self, n_pair: usize, workers: usize) -> Vec<f64> {
        let mut diag = vec![0.0_f64; n_pair];
        let offs = self.shell_offsets();
        let nfunc = self.shell_nfunc();
        let nsh = self.shell_count();

        let mut rest: &mut [f64] = &mut diag;
        let mut consumed = 0usize;
        let mut tasks: Vec<(usize, &mut [f64], usize)> = Vec::with_capacity(nsh);
        for i in 0..nsh {
            let end = pair_count(offs[i] + nfunc[i]);
            let (head, tail) = rest.split_at_mut(end - consumed);
            rest = tail;
            tasks.push((i, head, pair_count(offs[i])));
            consumed = end;
        }
        debug_assert!(rest.is_empty());
        // Heaviest shells last, since workers `pop()` from the tail.
        tasks.sort_by_key(|(i, _, _)| (*i + 1) * nfunc[*i]);

        let queue = Mutex::new(tasks);
        crate::scoped::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(scope.spawn(|| {
                    let mut scratch = QuartetScratch::default();
                    loop {
                        let task = queue.lock().expect("diagonal queue").pop();
                        let Some((i, slab, base)) = task else { break };
                        let ni = nfunc[i];
                        for j in 0..=i {
                            let nj = nfunc[j];
                            let len = self.quartet_block(&mut scratch, i, j, i, j);
                            let block = &scratch.block[..len];
                            for a in 0..ni {
                                let bmax = if i == j { a + 1 } else { nj };
                                for b in 0..bmax {
                                    let index = ((a * nj + b) * ni + a) * nj + b;
                                    let pair = pair_index(offs[i] + a, offs[j] + b);
                                    slab[pair - base] = block[index];
                                }
                            }
                        }
                    }
                }));
            }
            for handle in handles {
                handle.join().expect("diagonal worker");
            }
        });
        diag
    }

    /// Canonical shell-pair index owning each canonical AO pair.
    fn pair_owner_map(&self, n_pair: usize) -> Vec<u32> {
        let offs = self.shell_offsets();
        let nfunc = self.shell_nfunc();
        let mut owner = vec![u32::MAX; n_pair];
        for (index, &(i, j)) in self.bra_pairs().iter().enumerate() {
            for a in 0..nfunc[i] {
                let bmax = if i == j { a + 1 } else { nfunc[j] };
                for b in 0..bmax {
                    owner[pair_index(offs[i] + a, offs[j] + b)] = index as u32;
                }
            }
        }
        debug_assert!(owner.iter().all(|&value| value != u32::MAX));
        owner
    }

    /// Group the pivot list by ket shell pair, preserving pivot (column) order
    /// inside each block and ordering blocks by first appearance.
    fn group_pivots(&self, pivots: &[usize]) -> Vec<KetBlock> {
        let offs = self.shell_offsets();
        let owner = self.pair_owner_map(pair_count(self.nao()));
        let mut slot: Vec<Option<usize>> = vec![None; self.bra_pairs().len()];
        let mut blocks: Vec<KetBlock> = Vec::new();
        for (column, &pivot) in pivots.iter().enumerate() {
            let shell_pair = owner[pivot] as usize;
            let index = match slot[shell_pair] {
                Some(index) => index,
                None => {
                    let (k, l) = self.bra_pairs()[shell_pair];
                    blocks.push(KetBlock {
                        k,
                        l,
                        cols: Vec::new(),
                    });
                    slot[shell_pair] = Some(blocks.len() - 1);
                    blocks.len() - 1
                }
            };
            let (k, l) = (blocks[index].k, blocks[index].l);
            // Recover the ket-internal component indices of this pivot.
            let (mut c, mut d) = (usize::MAX, usize::MAX);
            'outer: for a in 0..self.shell_nfunc()[k] {
                let bmax = if k == l { a + 1 } else { self.shell_nfunc()[l] };
                for b in 0..bmax {
                    if pair_index(offs[k] + a, offs[l] + b) == pivot {
                        c = a;
                        d = b;
                        break 'outer;
                    }
                }
            }
            debug_assert!(c != usize::MAX);
            blocks[index].cols.push((c as u32, d as u32, column as u32));
        }
        blocks
    }

    /// Evaluate the requested ERI columns into `out` (`n_pair × ncol`,
    /// row-major). Returns the number of shell quartets evaluated.
    ///
    /// `tau = 0` evaluates every bra shell pair against every ket block — the
    /// exact gather the certified inner projection needs.
    ///
    /// Parallel grain is the **bra shell**: bra shell `i` owns exactly the AO
    /// pairs `(μ, ν)` with `μ ∈ i` and `ν ≤ μ`, whose packed indices form
    /// contiguous runs, so the workers write provably disjoint `&mut` slabs and
    /// no reduction is needed.
    #[allow(clippy::too_many_arguments)]
    fn fill_columns(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
        blocks: &[KetBlock],
        ncol: usize,
        out: &mut [f64],
        bra_live: Option<&[bool]>,
        workers: usize,
    ) -> usize {
        let nsh = self.shell_count();
        let offs = self.shell_offsets();
        let nfunc = self.shell_nfunc();
        let nao = self.nao();
        debug_assert_eq!(out.len(), pair_count(nao) * ncol);

        // Split `out` into one slab per bra AO row μ, then group the slabs by
        // their shell. Row μ owns packed indices μ(μ+1)/2 ..= μ(μ+1)/2 + μ.
        let mut rest: &mut [f64] = out;
        let mut tasks: Vec<(usize, Vec<&mut [f64]>)> = Vec::with_capacity(nsh);
        for i in 0..nsh {
            let mut slabs = Vec::with_capacity(nfunc[i]);
            for a in 0..nfunc[i] {
                let mu = offs[i] + a;
                let (head, tail) = rest.split_at_mut((mu + 1) * ncol);
                slabs.push(head);
                rest = tail;
            }
            tasks.push((i, slabs));
        }
        debug_assert!(rest.is_empty());
        // Heaviest shells last, since workers `pop()` from the tail: shell `i`
        // sweeps `i + 1` bra partners.
        tasks.sort_by_key(|(i, slabs)| (*i + 1) * slabs.len());

        // Index of the canonical shell pair (i, j), i ≥ j.
        let shell_pair_index = |i: usize, j: usize| i * (i + 1) / 2 + j;

        let queue = Mutex::new(tasks);
        crate::scoped::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(scope.spawn(|| {
                    let mut scratch = QuartetScratch::default();
                    let mut quartets = 0_usize;
                    loop {
                        let task = queue.lock().expect("column queue").pop();
                        let Some((i, mut slabs)) = task else { break };
                        let ni = nfunc[i];
                        for j in 0..=i {
                            if let Some(live) = bra_live {
                                if !live[shell_pair_index(i, j)] {
                                    continue;
                                }
                            }
                            let qij = shell_pair_bound(schwarz_bounds, nsh, i, j);
                            let nj = nfunc[j];
                            for block in blocks {
                                if qij * shell_pair_bound(schwarz_bounds, nsh, block.k, block.l)
                                    < tau
                                {
                                    continue;
                                }
                                let len = self.quartet_block(&mut scratch, i, j, block.k, block.l);
                                quartets += 1;
                                let values = &scratch.block[..len];
                                let nl = nfunc[block.l];
                                let ket_stride = nfunc[block.k] * nl;
                                for a in 0..ni {
                                    let bmax = if i == j { a + 1 } else { nj };
                                    let slab = &mut slabs[a];
                                    for b in 0..bmax {
                                        let ket_base = (a * nj + b) * ket_stride;
                                        let row_base = (offs[j] + b) * ncol;
                                        for &(c, d, column) in &block.cols {
                                            slab[row_base + column as usize] =
                                                values[ket_base + c as usize * nl + d as usize];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    quartets
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().expect("column worker"))
                .sum()
        })
    }
}

/// Dot product of two slices of **equal** length, with four independent
/// accumulators.
///
/// Every hot loop here (the rank-1 update, the triangular solve, the `y = L z`
/// half of the replay) is a dot product whose naive form is limited by the
/// latency of the single accumulator's dependency chain, not by throughput.
/// Four chains keep the FMA pipeline fed. The reduction order is fixed, so the
/// result is deterministic.
///
/// The equal-length requirement is an assertion, not a `min`: silently
/// truncating to the shorter operand would mask a row-length invariant failure
/// in release builds, which is exactly the kind of defect this routine is used
/// to rule out.
#[inline]
fn dot_exact(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(
        left.len(),
        right.len(),
        "Cholesky dot product operands must have equal length"
    );
    let n = left.len();
    let (mut a, mut b, mut c, mut d) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut index = 0;
    while index + 4 <= n {
        a += left[index] * right[index];
        b += left[index + 1] * right[index + 1];
        c += left[index + 2] * right[index + 2];
        d += left[index + 3] * right[index + 3];
        index += 4;
    }
    while index < n {
        a += left[index] * right[index];
        index += 1;
    }
    (a + b) + (c + d)
}

/// Validate the initial `(I|I)` diagonal and return the roundoff allowance every
/// later residual check is measured against.
///
/// Nothing downstream may compare against an unvalidated diagonal. A NaN is
/// neither `> delta` (so it never enters the active list) nor `<= delta` (so it
/// never decrements the shell-pair live count), and `f64::max` would propagate
/// the *other* operand and hide it from the final residual too; it has to be
/// refused here. A negative diagonal is worse than useless: `diag <= delta`
/// would mark it "already converged".
///
/// Negatives within `RESIDUAL_ROUNDOFF_SLACK · ε · max(diag)` are attributed to
/// cancellation in the `(I|I)` block and clamped to zero. Anything more negative
/// is a structured error.
fn validate_initial_diagonal(diag: &mut [f64]) -> Result<f64, CholeskyEriError> {
    let mut max_diagonal = 0.0_f64;
    for (pair, &value) in diag.iter().enumerate() {
        if !value.is_finite() {
            return Err(CholeskyEriError::NonFiniteDiagonal { pair, value });
        }
        if value > max_diagonal {
            max_diagonal = value;
        }
    }
    let allowance = RESIDUAL_ROUNDOFF_SLACK * f64::EPSILON * max_diagonal;
    for (pair, value) in diag.iter_mut().enumerate() {
        if *value < 0.0 {
            if *value < -allowance {
                return Err(CholeskyEriError::NegativeDiagonal {
                    pair,
                    value: *value,
                    allowance,
                });
            }
            *value = 0.0;
        }
    }
    Ok(allowance)
}

/// Largest residual diagonal, validated rather than folded through `f64::max`
/// (which ignores a single NaN operand and would report a clean maximum for a
/// poisoned array).
fn validated_max_residual(diag: &[f64], allowance: f64) -> Result<f64, CholeskyEriError> {
    let mut max_residual = 0.0_f64;
    for (pair, &value) in diag.iter().enumerate() {
        if !value.is_finite() {
            return Err(CholeskyEriError::NonFiniteDiagonal { pair, value });
        }
        if value < -allowance {
            return Err(CholeskyEriError::NegativeDiagonal {
                pair,
                value,
                allowance,
            });
        }
        if value > max_residual {
            max_residual = value;
        }
    }
    Ok(max_residual)
}

/// `argmax` over the active list, with [`f64::total_cmp`] and ties broken by the
/// smaller pair index — the two ingredients that make the pivot order
/// deterministic.
fn argmax_active(active: &[u32], diag: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &row in active {
        if row == u32::MAX {
            continue;
        }
        let row = row as usize;
        match best {
            Some(previous) => {
                if diag[row].total_cmp(&diag[previous]).is_gt() {
                    best = Some(row);
                }
            }
            None => best = Some(row),
        }
    }
    best
}

/// One pivoted-Cholesky rank-1 update, over the rows that are still active
/// (`diag > delta`).
///
/// The rows are mutually independent, so the loop parallelizes by *pair index*
/// with no reduction and no reordered arithmetic — the per-row result, and hence
/// the whole factorization, is bit-identical to the serial loop and independent
/// of the worker count.
///
/// Returns the smallest pair index whose updated residual was non-finite or
/// negative beyond `allowance`; negatives inside the allowance are clamped to
/// zero in place.
#[allow(clippy::too_many_arguments)]
fn rank_one_update(
    old_panels: &[Box<[f64]>],
    current: &mut [f64],
    panel_width: usize,
    local_column: usize,
    diag: &mut [f64],
    column: &[f64],
    ncol: usize,
    column_index: usize,
    pivot_row: &[f64],
    scale: f64,
    delta: f64,
    allowance: f64,
    workers: usize,
) -> Option<(usize, f64)> {
    // Chunk generously: the queue hands out work, so a few chunks per worker
    // absorb the wide spread in row length without a per-row lock.
    let chunk = diag.len().div_ceil(workers.max(1) * 4).max(256);
    let tasks: Mutex<Vec<(usize, &mut [f64], &mut [f64])>> = Mutex::new(
        current
            .chunks_mut(chunk * panel_width)
            .zip(diag.chunks_mut(chunk))
            .enumerate()
            .map(|(index, (panel, diag))| (index * chunk, panel, diag))
            .rev()
            .collect(),
    );
    let violations: Mutex<Option<(usize, f64)>> = Mutex::new(None);
    crate::scoped::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(scope.spawn(|| {
                let mut local: Option<(usize, f64)> = None;
                loop {
                    let task = tasks.lock().expect("update queue").pop();
                    let Some((base, panel, diag)) = task else {
                        break;
                    };
                    for offset in 0..diag.len() {
                        if diag[offset] <= delta {
                            continue;
                        }
                        let row = base + offset;
                        let acc = column[row * ncol + column_index]
                            - arena_row_dot(
                                old_panels,
                                panel,
                                panel_width,
                                row,
                                offset,
                                local_column,
                                pivot_row,
                            );
                        let value = acc / scale;
                        panel[offset * panel_width + local_column] = value;
                        let residual = diag[offset] - value * value;
                        if !residual.is_finite() {
                            if local.is_none_or(|(pair, _)| row < pair) {
                                local = Some((row, residual));
                            }
                            diag[offset] = residual;
                        } else if residual < 0.0 {
                            if residual < -allowance {
                                if local.is_none_or(|(pair, _)| row < pair) {
                                    local = Some((row, residual));
                                }
                                diag[offset] = residual;
                            } else {
                                diag[offset] = 0.0;
                            }
                        } else {
                            diag[offset] = residual;
                        }
                    }
                }
                if let Some((pair, value)) = local {
                    let mut slot = violations.lock().expect("update violation sink");
                    if slot.is_none_or(|(previous, _)| pair < previous) {
                        *slot = Some((pair, value));
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("update worker");
        }
    });
    violations.into_inner().expect("update violation sink")
}

/// Solve `L Cᵀ = B` in place over the rows of `B` (`n_pair × rank`, row-major),
/// with `cfac` the **packed** lower-triangular `C`: row `s` occupies
/// `cfac[s(s+1)/2 ..= s(s+1)/2 + s]`.
///
/// Rows are independent, so this parallelizes with no reduction. Inside a task
/// the loops are blocked over a handful of rows and *then* over `s`, so `C` is
/// streamed once per row block rather than once per row — the difference between
/// a bandwidth-bound and a compute-bound solve. The per-row arithmetic is
/// unchanged, so the result does not depend on the blocking or the worker count.
fn triangular_solve_rows(rows: &mut [f64], cfac: &[f64], rank: usize, workers: usize) {
    /// Rows held in cache while `C` streams past. Sized so a block stays inside
    /// a core's private cache for the ranks this path sees.
    const BLOCK: usize = 16;

    debug_assert_eq!(cfac.len(), rank * (rank + 1) / 2);
    let row_count = rows.len() / rank;
    let chunk_rows = row_count.div_ceil(workers.max(1) * 8).max(BLOCK);
    let tasks: Mutex<Vec<&mut [f64]>> =
        Mutex::new(rows.chunks_mut(chunk_rows * rank).rev().collect());
    crate::scoped::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(scope.spawn(|| loop {
                let task = tasks.lock().expect("solve queue").pop();
                let Some(chunk) = task else { break };
                for block in chunk.chunks_mut(BLOCK * rank) {
                    for s in 0..rank {
                        let base = s * (s + 1) / 2;
                        let head = &cfac[base..base + s];
                        let pivot = cfac[base + s];
                        for row in block.chunks_exact_mut(rank) {
                            let value = (row[s] - dot_exact(head, &row[..s])) / pivot;
                            row[s] = value;
                        }
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("solve worker");
        }
    });
}

fn worker_count(requested: usize) -> usize {
    if requested > 0 {
        return requested;
    }
    thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shell::Shell;

    /// A small mixed s/p/d basis on three centers: no accidental symmetry, and
    /// a d shell so the ket blocks are non-trivial.
    fn mixed_basis() -> Basis {
        Basis::new(vec![
            Shell::new(0, [0.0, 0.0, 0.0], vec![3.1, 0.7], vec![0.4, 0.6]).unwrap(),
            Shell::new(1, [0.9, 0.1, -0.2], vec![1.3], vec![1.0]).unwrap(),
            Shell::new_spherical(2, [-0.4, 0.8, 0.3], vec![0.85], vec![1.0]).unwrap(),
            Shell::new(0, [0.2, -1.1, 0.5], vec![0.55], vec![1.0]).unwrap(),
        ])
    }

    fn dense_pair_matrix(basis: &Basis) -> (usize, Vec<f64>) {
        let nao = basis.nao();
        let n_pair = pair_count(nao);
        let tensor = basis.eri();
        let mut matrix = vec![0.0; n_pair * n_pair];
        for mu in 0..nao {
            for nu in 0..=mu {
                for la in 0..nao {
                    for sg in 0..=la {
                        let value = tensor[((mu * nao + nu) * nao + la) * nao + sg];
                        matrix[pair_index(mu, nu) * n_pair + pair_index(la, sg)] = value;
                    }
                }
            }
        }
        (n_pair, matrix)
    }

    #[test]
    fn factor_reproduces_the_pair_matrix_within_delta() {
        let basis = mixed_basis();
        let (n_pair, reference) = dense_pair_matrix(&basis);
        let delta = 1e-12;
        let cd = basis
            .cholesky_eri(&CholeskyEriOptions::new(delta))
            .expect("pivoted Cholesky");
        assert_eq!(cd.n_pair(), n_pair);
        assert!(cd.rank() > 0 && cd.rank() <= n_pair);
        assert!(cd.stats().max_residual_diagonal <= delta);

        let rank = cd.rank();
        let vectors = cd.vectors();
        let mut worst = 0.0_f64;
        for i in 0..n_pair {
            for j in 0..n_pair {
                let mut acc = 0.0;
                for s in 0..rank {
                    acc += vectors[i * rank + s] * vectors[j * rank + s];
                }
                worst = worst.max((acc - reference[i * n_pair + j]).abs());
            }
        }
        // |R_IJ| <= sqrt(R_II R_JJ) <= delta, plus accumulation round-off.
        assert!(
            worst <= delta + 1e-12,
            "worst |V - LLᵀ| = {worst:e} exceeds the delta = {delta:e} bound"
        );
    }

    #[test]
    fn pivot_rows_of_the_factor_are_the_triangular_factor() {
        let basis = mixed_basis();
        let cd = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-12))
            .expect("pivoted Cholesky");
        let rank = cd.rank();
        // Row P_i of L must be row i of the triangular factor: strictly lower
        // triangular in the pivot ordering.
        for (i, &pivot) in cd.pivots().iter().enumerate() {
            for s in (i + 1)..rank {
                let value = cd.vectors()[pivot * rank + s];
                assert!(
                    value.abs() < 1e-9,
                    "L[P_{i}, {s}] = {value:e} should vanish above the diagonal"
                );
            }
        }
    }

    #[test]
    fn replay_matches_the_direct_screened_contraction_within_the_analytic_bound() {
        let basis = mixed_basis();
        let nao = basis.nao();
        let bounds = basis.schwarz_bounds();
        let builder = EriBuilder::new(&basis);

        for &delta in &[1e-8_f64, 1e-10, 1e-12] {
            const REFERENCE_TAU: f64 = 1e-14;
            let options = CholeskyEriOptions::new(delta).reference_screen_tau(REFERENCE_TAU);
            let cd = builder
                .cholesky_decompose(&bounds, &options)
                .expect("pivoted Cholesky");
            assert!(cd.is_certified());

            // A symmetric density and a deliberately nonsymmetric one.
            let mut symmetric = vec![0.0; nao * nao];
            let mut nonsymmetric = vec![0.0; nao * nao];
            for mu in 0..nao {
                for nu in 0..nao {
                    let value = 0.35 * ((mu * 7 + nu * 3) % 11) as f64 - 1.5;
                    nonsymmetric[mu * nao + nu] = value;
                    symmetric[mu * nao + nu] = value;
                }
            }
            for mu in 0..nao {
                for nu in 0..mu {
                    let value = symmetric[mu * nao + nu];
                    symmetric[nu * nao + mu] = value;
                }
            }

            for density in [&symmetric, &nonsymmetric] {
                let (reference, _) = builder
                    .contract_coulomb_screened(density, &bounds, REFERENCE_TAU)
                    .expect("direct screened contraction");
                let replay = cd.contract_coulomb(density, 2).expect("Cholesky replay");
                let packed = cd.pack_density(density).expect("packed density");
                let bound = cd.coulomb_error_bound(&packed).expect("certified bound");
                for (index, (&got, &want)) in replay.iter().zip(&reference).enumerate() {
                    assert!(
                        (got - want).abs() <= bound,
                        "delta {delta:e}: J[{index}] off by {:e}, analytic bound {bound:e}",
                        (got - want).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn replay_equals_the_dense_pair_product() {
        let basis = mixed_basis();
        let cd = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-12))
            .expect("pivoted Cholesky");
        let n_pair = cd.n_pair();
        let rank = cd.rank();
        let x: Vec<f64> = (0..n_pair)
            .map(|index| 0.25 * ((index % 9) as f64) - 1.0)
            .collect();

        let mut expected = vec![0.0; n_pair];
        for i in 0..n_pair {
            let mut acc = 0.0;
            for s in 0..rank {
                let mut z = 0.0;
                for j in 0..n_pair {
                    z += cd.vectors()[j * rank + s] * x[j];
                }
                acc += cd.vectors()[i * rank + s] * z;
            }
            expected[i] = acc;
        }
        let got = cd.contract_packed(&x, 3).expect("replay");
        for (index, (&a, &b)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
                "replay element {index}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn builds_are_bit_identical_across_worker_counts() {
        let basis = mixed_basis();
        let reference = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-10).threads(1))
            .expect("reference build");
        let reference_bits = reference
            .vectors()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();

        for threads in [1_usize, 2, 3, 5, 8] {
            let build = basis
                .cholesky_eri(&CholeskyEriOptions::new(1e-10).threads(threads))
                .expect("build");
            assert_eq!(
                build.pivots(),
                reference.pivots(),
                "pivot order changed at {threads} workers"
            );
            assert_eq!(build.rank(), reference.rank());
            assert_eq!(
                build
                    .vectors()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                reference_bits,
                "factor changed at {threads} workers"
            );
        }

        // ...and so must the replay, across worker counts.
        let x: Vec<f64> = (0..reference.n_pair())
            .map(|index| 0.5 - 0.1 * (index % 5) as f64)
            .collect();
        let serial = reference
            .contract_packed(&x, 1)
            .expect("replay")
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        for threads in [2_usize, 5, 8] {
            let parallel = reference.contract_packed(&x, threads).expect("replay");
            assert_eq!(
                parallel.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                serial,
                "replay changed at {threads} workers"
            );
        }
    }

    #[test]
    fn strict_greedy_span_selects_one_pivot_per_block() {
        let basis = mixed_basis();
        let greedy = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-10).span(1.0))
            .expect("greedy build");
        assert_eq!(
            greedy.stats().selection_blocks,
            greedy.rank(),
            "span = 1 must take exactly one pivot per evaluated block"
        );
        let blocked = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-10).span(1e-2))
            .expect("blocked build");
        assert!(blocked.stats().selection_blocks <= greedy.stats().selection_blocks);
        assert!(blocked.rank() >= greedy.rank());
    }

    #[test]
    fn packing_matches_the_backend_convention() {
        let basis = mixed_basis();
        let cd = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-8))
            .expect("build");
        let nao = cd.nao();
        let density: Vec<f64> = (0..nao * nao).map(|index| index as f64 * 0.125).collect();
        let packed = cd.pack_density(&density).expect("pack");
        for mu in 0..nao {
            for nu in 0..=mu {
                let want = if mu == nu {
                    density[mu * nao + mu]
                } else {
                    density[mu * nao + nu] + density[nu * nao + mu]
                };
                assert_eq!(packed[pair_index(mu, nu)], want);
            }
        }
    }

    #[test]
    fn rejects_bad_options_and_lengths() {
        let basis = mixed_basis();
        assert!(matches!(
            basis.cholesky_eri(&CholeskyEriOptions::new(-1.0)),
            Err(CholeskyEriError::InvalidOption {
                option: "delta",
                ..
            })
        ));
        assert!(matches!(
            basis.cholesky_eri(&CholeskyEriOptions::new(1e-8).span(0.0)),
            Err(CholeskyEriError::InvalidOption { option: "span", .. })
        ));
        let builder = EriBuilder::new(&basis);
        assert!(matches!(
            builder.cholesky_decompose(&[1.0], &CholeskyEriOptions::new(1e-8)),
            Err(CholeskyEriError::ShellBoundsLength { .. })
        ));
        let cd = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-8))
            .expect("build");
        assert!(matches!(
            cd.pack_density(&[0.0]),
            Err(CholeskyEriError::LengthMismatch { .. })
        ));
        assert!(matches!(
            cd.contract_packed(&[0.0], 1),
            Err(CholeskyEriError::LengthMismatch { .. })
        ));
        assert!(matches!(
            cd.coulomb_error_bound(&[0.0]),
            Err(CholeskyEriError::LengthMismatch { .. })
        ));
        assert!(matches!(
            basis.cholesky_eri(&CholeskyEriOptions::new(1e-12).max_rank(1)),
            Err(CholeskyEriError::RankLimit { .. })
        ));
    }

    #[test]
    fn selection_tau_above_delta_is_rejected() {
        let basis = mixed_basis();
        assert!(matches!(
            basis.cholesky_eri(&CholeskyEriOptions::new(1e-10).selection_tau(1e-8)),
            Err(CholeskyEriError::InvalidOption {
                option: "selection_tau",
                ..
            })
        ));
        assert!(matches!(
            basis.cholesky_eri(&CholeskyEriOptions::new(1e-10).selection_tau(-1.0)),
            Err(CholeskyEriError::InvalidOption {
                option: "selection_tau",
                ..
            })
        ));
        // Exactly `delta` is the documented maximum and must be accepted.
        basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-10).selection_tau(1e-10))
            .expect("selection_tau == delta is admissible");
    }

    #[test]
    fn screened_projection_is_uncertified_and_publishes_no_bound() {
        let basis = mixed_basis();
        let cd = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-10).uncertified_projection_tau(1e-12))
            .expect("uncertified build");
        assert!(!cd.is_certified());
        let packed = vec![0.0; cd.n_pair()];
        assert!(matches!(
            cd.coulomb_error_bound(&packed),
            Err(CholeskyEriError::UncertifiedBound { .. })
        ));
        assert!(matches!(
            cd.energy_error_bound(&packed),
            Err(CholeskyEriError::UncertifiedBound { .. })
        ));
    }

    #[test]
    fn nan_and_negative_diagonals_are_structured_errors() {
        // NaN: neither active nor converged, so it must be refused up front.
        let mut nan = vec![1.0, f64::NAN, 2.0];
        assert!(matches!(
            validate_initial_diagonal(&mut nan),
            Err(CholeskyEriError::NonFiniteDiagonal { pair: 1, .. })
        ));
        let mut infinite = vec![1.0, f64::INFINITY];
        assert!(matches!(
            validate_initial_diagonal(&mut infinite),
            Err(CholeskyEriError::NonFiniteDiagonal { pair: 1, .. })
        ));

        // A materially negative diagonal is an error, not a silent "converged".
        let mut negative = vec![1.0, -1e-3, 2.0];
        assert!(matches!(
            validate_initial_diagonal(&mut negative),
            Err(CholeskyEriError::NegativeDiagonal { pair: 1, .. })
        ));

        // Roundoff-scale negatives are clamped, and the allowance is the
        // documented multiple of the unit roundoff times the largest diagonal.
        let max_diagonal = 4.0_f64;
        let allowance = RESIDUAL_ROUNDOFF_SLACK * f64::EPSILON * max_diagonal;
        let mut clamped = vec![max_diagonal, -allowance * 0.5, 1.0];
        let reported = validate_initial_diagonal(&mut clamped).expect("clamped");
        assert_eq!(reported, allowance);
        assert_eq!(clamped[1], 0.0);

        // The final residual scan must not hide a NaN behind `f64::max`.
        assert_eq!(
            [1.0_f64, f64::NAN, 3.0].iter().copied().fold(0.0, f64::max),
            3.0,
            "f64::max ignores NaN, which is exactly why the fold is not used"
        );
        assert!(matches!(
            validated_max_residual(&[1.0, f64::NAN, 3.0], allowance),
            Err(CholeskyEriError::NonFiniteDiagonal { pair: 1, .. })
        ));
        assert!(matches!(
            validated_max_residual(&[1.0, -1.0], allowance),
            Err(CholeskyEriError::NegativeDiagonal { pair: 1, .. })
        ));
        assert_eq!(
            validated_max_residual(&[1.0, -allowance * 0.5, 3.0], allowance).expect("valid"),
            3.0
        );
    }

    #[test]
    fn a_repeated_pivot_would_be_an_internal_error() {
        // The bitmap is what makes the repeat observable; the build itself never
        // reaches it, so assert the error surface rather than a live repeat.
        let error = CholeskyEriError::RepeatedPivot { pair: 7, step: 3 };
        assert!(format!("{error}").contains("twice"));
        let basis = mixed_basis();
        let cd = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-12))
            .expect("build");
        let mut seen = vec![false; cd.n_pair()];
        for &pivot in cd.pivots() {
            assert!(!seen[pivot], "pair {pivot} was selected twice");
            seen[pivot] = true;
        }
    }

    #[test]
    fn memory_model_is_monotone_and_inverts() {
        let basis = mixed_basis();
        let model = EriBuilder::new(&basis).cholesky_memory_model();
        assert!(model.n_pair() > 0);
        let mut previous = model.bytes_at_rank(0).expect("rank 0 fits");
        for rank in 1..=model.n_pair() {
            let bytes = model.bytes_at_rank(rank).expect("modelled bytes");
            assert!(bytes >= previous, "M_CD must be nondecreasing in rank");
            previous = bytes;
        }
        // The inverse must be the largest admissible rank.
        for rank in 0..=model.n_pair() {
            let budget = model.bytes_at_rank(rank).expect("modelled bytes");
            let recovered = model.max_rank(budget);
            assert!(recovered >= rank);
            assert!(model.bytes_at_rank(recovered).expect("modelled") <= budget);
        }
        // A budget below the fixed overhead admits nothing.
        assert_eq!(model.max_rank(0), 0);
        // Overflow is reported, not wrapped.
        let huge = CholeskyMemoryModel::new(usize::MAX / 2, 8, 4, 32);
        assert_eq!(huge.bytes_at_rank(usize::MAX / 2), None);

        // And the derivation is reachable from the options.
        let generous = model.bytes_at_rank(model.n_pair()).expect("modelled");
        let options = CholeskyEriOptions::new(1e-10)
            .max_rank_for_budget(model, generous)
            .max_rank;
        assert_eq!(options, model.n_pair());
    }

    #[test]
    fn selection_arena_stays_within_its_panel_bound() {
        let basis = mixed_basis();
        let cd = basis
            .cholesky_eri(&CholeskyEriOptions::new(1e-12))
            .expect("build");
        let stats = cd.stats();
        let width = SELECTION_PANEL_WIDTH;
        assert_eq!(stats.selection_panels, stats.rank.div_ceil(width));
        assert!(
            stats.selection_arena_bytes <= 8 * stats.n_pair * (stats.rank + width - 1),
            "arena {} bytes exceeds 8·n_pair·(r + b − 1)",
            stats.selection_arena_bytes
        );
        // The review's admission function must dominate what the build held.
        let model = EriBuilder::new(&basis).cholesky_memory_model();
        assert!(
            model.bytes_at_rank(stats.rank).expect("modelled bytes") >= stats.selection_arena_bytes
        );
    }
}
