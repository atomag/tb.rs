//! SymPy-verified, minimal-operation CPU Axilrod-Teller-Muto (ATM) three-body
//! dispersion kernels for molecular and periodic D4, D4S, and revD4 models.
//!
//! Design overview:
//! - Precomputes species-pair damping tables (`nsp x nsp`) and active-pair SoA
//!   records (`r2`, `ir = 1/r`, `ir2 = 1/r2`, factored damping edge `t` or
//!   `(edge, scale)`, smooth-cutoff `(sw, dswr)`, `sc6 = sqrt(|c6|)`, and
//!   derivative ratios `qa = dc6_a / c6`, `qb = dc6_b / c6`) ONCE per active
//!   pair inside `cutoff` — eliminating per-triple `sqrt`, `cbrt+powi`, `erf`,
//!   `exp`, `smooth_cutoff`, `1/c6`, and dead `dc6dq` work.
//! - Molecular (`ntrans == 1`) auto-dispatches between:
//!   1. **Branch-free 4-lane SIMD pair-sums kernel** (`atm_pair_sums`) when the
//!      per-atom active neighbor windows `lo[a]..hi[a]` are sufficiently dense
//!      (`2 * npairs / total_window >= 0.25` and `total_window <= 4_000_000`),
//!      handling BOTH rational and screened damping plus smooth cutoffs with
//!      $O(P)$ gradient/virial/`dedcn`/cutoff-derivative post-processing and
//!      zero inner-loop branches or scatters.
//!   2. **Sparse half-neighbor-list `slot[k]` intersection kernel**
//!      (`atm_sparse_triples`) for sparse large clusters (e.g. 3000+ atoms) or
//!      extreme custom exponents, with candidate-work-balanced deterministic
//!      chunking and optional virial `sigma`.
//! - Periodic (`ntrans > 1`) precomputes per-center image neighbor SoA tables
//!   plus a bounded translation-difference lookup table for `(j, k)` edges,
//!   parallelizing across image-pair tasks even for small unit cells while
//!   preserving exact `triple_scale(i, j, k)` and `variational_gradient`
//!   semantics.

use std::ops::Range;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::d4::damping::{RationalDampingParameters, ScreenedDampingParameters};
use crate::d4::model::D4Model;

/// Maximum dense window element count (~128 MB for 4 f64 arrays) for pair-sums dispatch.
const PAIR_SUMS_MAX_WINDOW: usize = 4_000_000;

/// Minimum candidate work before spawning parallel chunks.
const PARALLEL_WORK_THRESHOLD: usize = 32_768;

/// Target number of balanced deterministic chunks for parallel reduction.
const MAX_CHUNKS: usize = 64;

/// Target candidate pairs per periodic image task.
const PERIODIC_CANDIDATES_PER_TASK: usize = 65_536;

/// Source of atomic pair $C_6$ (and optional $\partial C_6 / \partial \mathrm{CN}$)
/// values consumed during active-pair table construction.
pub(super) enum AtmC6Source<'a> {
    /// On-the-fly pair $C_6$ from contiguous per-atom reference weights
    /// (zero $N \times N$ $C_6$ / $\partial C_6/\partial\mathrm{CN}$ matrices).
    FlatWeights {
        model: &'a D4Model,
        element_indices: &'a [usize],
        mref: usize,
        gw: &'a [Real],
        dgwdcn: Option<&'a [Real]>,
    },
    /// On-the-fly pair $C_6$ from factored `RevD4Factors` (zero $N \times N$ matrices).
    RevFactors {
        factors: &'a super::rev_factor::RevD4Factors,
        charge_scales: &'a [Real],
    },
    /// Precomputed dense $C_6$ (for multi-coupling D4S and debug paths).
    Dense {
        c6: &'a Array2<Real>,
        dc6dcn: Option<&'a Array2<Real>>,
    },
}

impl AtmC6Source<'_> {
    #[inline]
    fn pair_c6_only(&self, a: usize, b: usize) -> Real {
        match *self {
            Self::FlatWeights {
                model,
                element_indices,
                mref,
                gw,
                ..
            } => {
                let za = element_indices[a];
                let zb = element_indices[b];
                let wa = &gw[a * mref..(a + 1) * mref];
                let wb = &gw[b * mref..(b + 1) * mref];
                model.pair_c6_flat(za, zb, wa, wb)
            }
            Self::RevFactors {
                factors,
                charge_scales,
            } => factors.pair_c6_only_scaled(a, b, charge_scales),
            Self::Dense { c6, .. } => c6[[b, a]],
        }
    }

    /// Returns `(c6_ab, dc6dcn[a, b], dc6dcn[b, a])`.
    #[inline]
    fn pair_c6_deriv(&self, a: usize, b: usize) -> (Real, Real, Real) {
        match *self {
            Self::FlatWeights {
                model,
                element_indices,
                mref,
                gw,
                dgwdcn,
            } => {
                let za = element_indices[a];
                let zb = element_indices[b];
                let wa = &gw[a * mref..(a + 1) * mref];
                let wb = &gw[b * mref..(b + 1) * mref];
                if let Some(dgw) = dgwdcn {
                    let da = &dgw[a * mref..(a + 1) * mref];
                    let db = &dgw[b * mref..(b + 1) * mref];
                    model.pair_c6_deriv_flat(za, zb, wa, da, wb, db)
                } else {
                    (model.pair_c6_flat(za, zb, wa, wb), 0.0, 0.0)
                }
            }
            Self::RevFactors {
                factors,
                charge_scales,
            } => factors.pair_c6_deriv_scaled(a, b, charge_scales),
            Self::Dense { c6, dc6dcn } => {
                let c6_ab = c6[[b, a]];
                if let Some(dc6) = dc6dcn {
                    (c6_ab, dc6[[a, b]], dc6[[b, a]])
                } else {
                    (c6_ab, 0.0, 0.0)
                }
            }
        }
    }

    /// Precompute `(sc6, qa, qb)` for pair `(a, b)` where `qa = dc6[a, b] / c6`,
    /// `qb = dc6[b, a] / c6` (zeroed safely when `c6 == 0`).
    #[inline]
    fn pair_factors<const GRAD: bool>(&self, a: usize, b: usize) -> (Real, Real, Real) {
        if GRAD {
            let (c6_ab, dc6_a, dc6_b) = self.pair_c6_deriv(a, b);
            let sc6 = c6_ab.abs().sqrt();
            if c6_ab != 0.0 {
                let inv_c6 = 1.0 / c6_ab;
                (sc6, dc6_a * inv_c6, dc6_b * inv_c6)
            } else {
                (sc6, 0.0, 0.0)
            }
        } else {
            let c6_ab = self.pair_c6_only(a, b);
            (c6_ab.abs().sqrt(), 0.0, 0.0)
        }
    }
}

/// ATM three-body damping parametrization.
#[derive(Clone, Copy)]
pub(super) enum AtmDamping<'a> {
    Rational(&'a RationalDampingParameters),
    Screened(&'a ScreenedDampingParameters),
}

impl AtmDamping<'_> {
    #[inline]
    fn s9(&self) -> Real {
        match *self {
            Self::Rational(p) => p.s9,
            Self::Screened(p) => p.s9,
        }
    }
}

/// Output of an ATM derivative evaluation.
pub(super) struct AtmOutput {
    pub energy: Real,
    pub energies: Option<Array1<Real>>,
    pub gradient: Array2<Real>,
    pub sigma: Array2<Real>,
    pub dedcn: Array1<Real>,
}

impl AtmOutput {
    fn zeros(nat: usize, collect_atomwise: bool) -> Self {
        Self {
            energy: 0.0,
            energies: collect_atomwise.then(|| Array1::zeros(nat)),
            gradient: Array2::zeros((nat, 3)),
            sigma: Array2::zeros((3, 3)),
            dedcn: Array1::zeros(nat),
        }
    }
}

/// Compute atom-resolved ATM dispersion energies (energy-only: zero gradient or
/// CN-derivative work).
#[allow(clippy::too_many_arguments)]
pub(super) fn atm_energies(
    structure: &Structure,
    element_indices: &[usize],
    r4r2: &[Real],
    trans: &Array2<Real>,
    cutoff: Real,
    cutoff_width: Real,
    damping: AtmDamping<'_>,
    c6_source: AtmC6Source<'_>,
) -> Array1<Real> {
    let nat = structure.natoms;
    let ntrans = trans.ncols();
    if nat == 0
        || (ntrans == 1 && nat < 3)
        || ntrans == 0
        || damping.s9().abs() < Real::EPSILON
    {
        return Array1::zeros(nat);
    }

    let out = if ntrans == 1 {
        evaluate_molecular::<false>(
            structure,
            element_indices,
            r4r2,
            cutoff,
            cutoff_width,
            damping,
            &c6_source,
            true,
            false,
        )
    } else {
        evaluate_periodic::<false>(
            structure,
            element_indices,
            r4r2,
            trans,
            cutoff,
            cutoff_width,
            damping,
            &c6_source,
            true,
            true,
            false,
        )
    };
    out.energies.unwrap_or_else(|| Array1::zeros(nat))
}

/// Compute ATM dispersion energy, optional atomwise energies, Cartesian
/// gradient, optional virial `sigma` (skipped when `!compute_sigma`, returning
/// a zeroed 3x3 matrix), and `dedcn`.
#[allow(clippy::too_many_arguments)]
pub(super) fn atm_derivatives(
    structure: &Structure,
    element_indices: &[usize],
    r4r2: &[Real],
    trans: &Array2<Real>,
    cutoff: Real,
    cutoff_width: Real,
    damping: AtmDamping<'_>,
    c6_source: AtmC6Source<'_>,
    variational_gradient: bool,
    collect_atomwise: bool,
    compute_sigma: bool,
) -> AtmOutput {
    let nat = structure.natoms;
    let ntrans = trans.ncols();
    if nat == 0
        || (ntrans == 1 && nat < 3)
        || ntrans == 0
        || damping.s9().abs() < Real::EPSILON
    {
        return AtmOutput::zeros(nat, collect_atomwise);
    }

    if ntrans == 1 {
        evaluate_molecular::<true>(
            structure,
            element_indices,
            r4r2,
            cutoff,
            cutoff_width,
            damping,
            &c6_source,
            collect_atomwise,
            compute_sigma,
        )
    } else {
        evaluate_periodic::<true>(
            structure,
            element_indices,
            r4r2,
            trans,
            cutoff,
            cutoff_width,
            damping,
            &c6_source,
            variational_gradient,
            collect_atomwise,
            compute_sigma,
        )
    }
}

// ============================================================================
// Scalar / Species-Pair Math Helpers (SymPy-Verified)
// ============================================================================

#[inline(always)]
fn dot3(a: [Real; 3], b: [Real; 3]) -> Real {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn atm_rational_power(ratio: Real, alp: Real) -> Real {
    if alp.fract() == 0.0 && alp.abs() <= 64.0 {
        ratio.cbrt().powi(alp as i32)
    } else {
        ratio.powf(alp / 3.0)
    }
}

#[inline]
fn triple_scale(ii: usize, jj: usize, kk: usize) -> Real {
    if ii == jj {
        if ii == kk {
            1.0 / 6.0
        } else {
            0.5
        }
    } else if ii != kk && jj != kk {
        1.0
    } else {
        0.5
    }
}

/// DFT-D4 4.2.0 quintic smooth cutoff switch `(sw, dsw/dr)`.
#[inline]
fn smooth_cutoff(distance: Real, cutoff: Real, width: Real) -> (Real, Real) {
    if width == 0.0 {
        return (1.0, 0.0);
    }
    let width = width.min(cutoff);
    if distance <= cutoff - width {
        (1.0, 0.0)
    } else if distance >= cutoff {
        (0.0, 0.0)
    } else {
        let x = (cutoff - distance) / width;
        let x2 = x * x;
        let omx = 1.0 - x;
        (
            x2 * x * (10.0 + x * (-15.0 + 6.0 * x)),
            -30.0 * x2 * (omx * omx) / width,
        )
    }
}

/// Screened damping edge `(r / denom)^3` (energy-only) and optional scaled
/// log-derivative `-r * d(ln edge)/dr = -3 * (1 - r * ddenom/dr / denom)`.
#[inline]
fn screened_edge<const GRAD: bool>(
    distance: Real,
    shift: Real,
    rs_rdamp: Real,
    beta: Real,
    inv_sqrt_pi: Real,
) -> (Real, Real) {
    let arg = -beta * (distance - rs_rdamp);
    let screen = 0.5 * (1.0 + libm::erf(arg));
    let denom = distance + shift * screen;
    let ratio = distance / denom;
    let edge = ratio * ratio * ratio;
    if GRAD {
        let dscreen = -beta * (-arg * arg).exp() * inv_sqrt_pi;
        let ddenom = 1.0 + shift * dscreen;
        let scale = -3.0 * (1.0 - ratio * ddenom);
        (edge, scale)
    } else {
        (edge, 0.0)
    }
}

enum SpeciesDampingTable {
    Rational {
        nsp: usize,
        s9: Real,
        alp: Real,
        r0: Vec<Real>,
    },
    Screened {
        nsp: usize,
        s9: Real,
        beta: Real,
        inv_sqrt_pi: Real,
        shift: Vec<Real>,
        rs_rdamp: Vec<Real>,
    },
}

impl SpeciesDampingTable {
    fn new(r4r2: &[Real], damping: AtmDamping<'_>) -> Self {
        let nsp = r4r2.len();
        match damping {
            AtmDamping::Rational(p) => {
                let mut r0 = vec![0.0; nsp * nsp];
                for i in 0..nsp {
                    for j in 0..=i {
                        let rdamp = (3.0 * r4r2[i] * r4r2[j]).sqrt();
                        let val = p.a1 * rdamp + p.a2;
                        r0[i * nsp + j] = val;
                        r0[j * nsp + i] = val;
                    }
                }
                Self::Rational {
                    nsp,
                    s9: p.s9,
                    alp: p.alp,
                    r0,
                }
            }
            AtmDamping::Screened(p) => {
                let mut shift = vec![0.0; nsp * nsp];
                let mut rs_rdamp = vec![0.0; nsp * nsp];
                for i in 0..nsp {
                    for j in 0..=i {
                        let rdamp = (3.0 * r4r2[i] * r4r2[j]).sqrt();
                        let sh = p.a1 * rdamp + p.a2;
                        let rs = p.rs * rdamp;
                        shift[i * nsp + j] = sh;
                        shift[j * nsp + i] = sh;
                        rs_rdamp[i * nsp + j] = rs;
                        rs_rdamp[j * nsp + i] = rs;
                    }
                }
                Self::Screened {
                    nsp,
                    s9: p.s9,
                    beta: p.beta,
                    inv_sqrt_pi: 1.0 / std::f64::consts::PI.sqrt(),
                    shift,
                    rs_rdamp,
                }
            }
        }
    }

    /// Returns `(edge_factor_or_t, scale_if_screened, is_safe_power)`.
    #[inline]
    fn pair_damping<const GRAD: bool>(
        &self,
        isp: usize,
        jsp: usize,
        r: Real,
        ir: Real,
    ) -> (Real, Real, bool) {
        match self {
            Self::Rational { nsp, alp, r0, .. } => {
                let r0_val = r0[isp * nsp + jsp];
                let t = atm_rational_power(r0_val * ir, *alp);
                let safe = (1.0e-100..=1.0e100).contains(&t);
                (t, 0.0, safe)
            }
            Self::Screened {
                nsp,
                beta,
                inv_sqrt_pi,
                shift,
                rs_rdamp,
                ..
            } => {
                let idx = isp * nsp + jsp;
                let (edge, scale) =
                    screened_edge::<GRAD>(r, shift[idx], rs_rdamp[idx], *beta, *inv_sqrt_pi);
                (edge, scale, true)
            }
        }
    }
}

/// SymPy-verified angular derivative numerator `p*(p*(p+s) + 2*s^2 + d^2) - 5*d^2*s`
/// scaled by `-angf`, where `s = other_a + other_b` and `d2 = (other_a - other_b)^2`.
#[inline(always)]
fn dang_from_sd(p: Real, s: Real, d2: Real, angf: Real) -> Real {
    -angf * (p * (p * (p + s) + 2.0 * s * s + d2) - 5.0 * d2 * s)
}

// ============================================================================
// Parallel Chunk Execution (Honoring TB_THREADS, Deterministic Order)
// ============================================================================

#[cfg(not(target_arch = "wasm32"))]
fn tb_threads_override() -> Option<usize> {
    std::env::var_os("TB_THREADS")
        .and_then(|v| v.to_str()?.parse::<usize>().ok())
        .filter(|&n| n >= 1)
}

#[cfg(not(target_arch = "wasm32"))]
fn cached_pool(threads: usize) -> Option<std::sync::Arc<rayon::ThreadPool>> {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex, OnceLock};
    static POOLS: OnceLock<Mutex<BTreeMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let mut map = POOLS.get_or_init(Mutex::default).lock().ok()?;
    if let Some(pool) = map.get(&threads) {
        return Some(Arc::clone(pool));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(move |i| format!("d4-atm-{threads}-{i}"))
            .build()
            .ok()?,
    );
    map.insert(threads, Arc::clone(&pool));
    Some(pool)
}

/// Run `body(chunk_idx)` for `0..nchunks` in parallel when beneficial and
/// permitted by `TB_THREADS`, returning results in deterministic chunk order.
fn run_chunks<R, F>(nchunks: usize, total_work: usize, body: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    #[cfg(not(target_arch = "wasm32"))]
    if nchunks > 1 && total_work >= PARALLEL_WORK_THRESHOLD {
        use rayon::prelude::*;
        match tb_threads_override() {
            Some(1) => {}
            Some(n) => {
                if let Some(pool) = cached_pool(n) {
                    return pool.install(|| {
                        (0..nchunks).into_par_iter().with_max_len(1).map(&body).collect()
                    });
                }
            }
            None => {
                return (0..nchunks)
                    .into_par_iter()
                    .with_max_len(1)
                    .map(&body)
                    .collect();
            }
        }
    }
    let _ = total_work;
    (0..nchunks).map(body).collect()
}

/// Partition `0..n` into at most `max_chunks` contiguous ranges balanced by `weights`.
fn balance_ranges(weights: &[usize], max_chunks: usize) -> (Vec<Range<usize>>, usize) {
    let n = weights.len();
    let total: usize = weights.iter().sum();
    if n == 0 || total == 0 {
        return (Vec::new(), 0);
    }
    let chunks = max_chunks.min(n).max(1);
    if chunks == 1 || total < PARALLEL_WORK_THRESHOLD {
        return (vec![0..n], total);
    }
    let target = total.div_ceil(chunks).max(1);
    let mut ranges = Vec::with_capacity(chunks);
    let mut start = 0;
    let mut acc = 0;
    for (idx, &w) in weights.iter().enumerate() {
        acc += w;
        if acc >= target {
            ranges.push(start..idx + 1);
            start = idx + 1;
            acc = 0;
        }
    }
    if start < n {
        ranges.push(start..n);
    }
    (ranges, total)
}

// ============================================================================
// Chunk-Local Accumulator
// ============================================================================

struct ChunkAccum {
    energy: Real,
    energies: Vec<Real>,
    gradient: Vec<[Real; 3]>,
    sigma: [[Real; 3]; 3],
    dedcn: Vec<Real>,
}

impl ChunkAccum {
    fn new<const GRAD: bool>(nat: usize, collect_atomwise: bool) -> Self {
        Self {
            energy: 0.0,
            energies: if collect_atomwise {
                vec![0.0; nat]
            } else {
                Vec::new()
            },
            gradient: if GRAD {
                vec![[0.0; 3]; nat]
            } else {
                Vec::new()
            },
            sigma: [[0.0; 3]; 3],
            dedcn: if GRAD { vec![0.0; nat] } else { Vec::new() },
        }
    }

    fn reduce_into<const GRAD: bool>(
        parts: Vec<Self>,
        nat: usize,
        collect_atomwise: bool,
        compute_sigma: bool,
    ) -> AtmOutput {
        let mut out = AtmOutput::zeros(nat, collect_atomwise);
        for part in parts {
            out.energy += part.energy;
            if let Some(ref mut energies) = out.energies {
                for (dst, &src) in energies.iter_mut().zip(&part.energies) {
                    *dst += src;
                }
            }
            if GRAD {
                for (i, g) in part.gradient.iter().enumerate() {
                    out.gradient[[i, 0]] += g[0];
                    out.gradient[[i, 1]] += g[1];
                    out.gradient[[i, 2]] += g[2];
                }
                if compute_sigma {
                    for r in 0..3 {
                        for c in 0..3 {
                            out.sigma[[r, c]] += part.sigma[r][c];
                        }
                    }
                }
                for (dst, &src) in out.dedcn.iter_mut().zip(&part.dedcn) {
                    *dst += src;
                }
            }
        }
        out
    }
}

// ============================================================================
// Molecular Path (ntrans == 1): Shared Half-Pair SoA + Dual Kernel Dispatch
// ============================================================================

/// Precomputed active half-pairs `(i, j)` with `j < i` for molecular ATM.
struct MolecularPairs {
    nat: usize,
    /// CSR row offsets into pair arrays (`len = nat + 1`).
    offs: Vec<usize>,
    /// Owner atom `i` for each pair (for pair-sums parallelization).
    atom_i: Vec<usize>,
    /// Neighbor atom `j < i` for each pair (sorted ascending within each row `i`).
    atom_j: Vec<usize>,
    /// Displacement `pos[j] - pos[i]`.
    v: Vec<[Real; 3]>,
    r2: Vec<Real>,
    ir: Vec<Real>,
    ir2: Vec<Real>,
    /// Rational `t = (r0/r)^(alp/3)` OR Screened `edge = (r/denom)^3`.
    damp_edge: Vec<Real>,
    /// Screened `scale = -3*(1 - r*ddenom/denom)` (empty for rational).
    damp_scale: Vec<Real>,
    /// Smooth switch `sw` (`1.0` when hard cutoff).
    sw: Vec<Real>,
    /// Smooth switch derivative `dsw / r` (`0.0` when hard cutoff).
    dswr: Vec<Real>,
    /// `sqrt(|c6|)`.
    sc6: Vec<Real>,
    /// `dc6[i, j] / c6` (populated only when `GRAD`).
    qa: Vec<Real>,
    /// `dc6[j, i] / c6` (populated only when `GRAD`).
    qb: Vec<Real>,
    /// Per-atom active neighbor window bounds `[win_lo[a], win_hi[a])`.
    win_lo: Vec<usize>,
    win_hi: Vec<usize>,
    /// True iff all factored damping powers are safely bounded (`1e-100..=1e100`).
    safe_powers: bool,
}

impl MolecularPairs {
    #[allow(clippy::too_many_arguments)]
    fn build<const GRAD: bool>(
        structure: &Structure,
        element_indices: &[usize],
        species_damp: &SpeciesDampingTable,
        cutoff: Real,
        cutoff_width: Real,
        c6_source: &AtmC6Source<'_>,
    ) -> Self {
        let nat = structure.natoms;
        let cutoff2 = cutoff * cutoff;
        let smooth = cutoff_width > 0.0;
        let is_screened = matches!(species_damp, SpeciesDampingTable::Screened { .. });

        let pos: Vec<[Real; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();

        // Balance triangular row scan `j in 0..i` across chunks for large molecules.
        let row_weights: Vec<usize> = (0..nat).collect();
        let (ranges, total_scan) = balance_ranges(&row_weights, 32);

        struct PairChunk {
            row_counts: Vec<usize>,
            atom_i: Vec<usize>,
            atom_j: Vec<usize>,
            v: Vec<[Real; 3]>,
            r2: Vec<Real>,
            ir: Vec<Real>,
            ir2: Vec<Real>,
            damp_edge: Vec<Real>,
            damp_scale: Vec<Real>,
            sw: Vec<Real>,
            dswr: Vec<Real>,
            sc6: Vec<Real>,
            qa: Vec<Real>,
            qb: Vec<Real>,
            safe_powers: bool,
        }

        let chunks = run_chunks(ranges.len(), total_scan, |chunk_idx| {
            let range = ranges[chunk_idx].clone();
            let mut row_counts = Vec::with_capacity(range.len());
            let mut atom_i = Vec::new();
            let mut atom_j = Vec::new();
            let mut v = Vec::new();
            let mut r2_vec = Vec::new();
            let mut ir_vec = Vec::new();
            let mut ir2_vec = Vec::new();
            let mut damp_edge = Vec::new();
            let mut damp_scale = Vec::new();
            let mut sw_vec = Vec::new();
            let mut dswr_vec = Vec::new();
            let mut sc6_vec = Vec::new();
            let mut qa_vec = Vec::new();
            let mut qb_vec = Vec::new();
            let mut safe_powers = true;

            for i in range {
                let pi = pos[i];
                let zi = element_indices[i];
                let row_start = atom_j.len();
                for j in 0..i {
                    let pj = pos[j];
                    let vij = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                    let r2 = dot3(vij, vij);
                    if r2 > cutoff2 || r2 < Real::EPSILON {
                        continue;
                    }
                    let r = r2.sqrt();
                    let ir = 1.0 / r;
                    let (sw, dsw) = if smooth {
                        smooth_cutoff(r, cutoff, cutoff_width)
                    } else {
                        (1.0, 0.0)
                    };
                    if smooth && sw == 0.0 && dsw == 0.0 {
                        continue;
                    }
                    let zj = element_indices[j];
                    let (edge, scale, safe) = species_damp.pair_damping::<GRAD>(zi, zj, r, ir);
                    safe_powers &= safe;

                    let (sc6, qa, qb) = c6_source.pair_factors::<GRAD>(i, j);

                    atom_i.push(i);
                    atom_j.push(j);
                    v.push(vij);
                    r2_vec.push(r2);
                    ir_vec.push(ir);
                    ir2_vec.push(ir * ir);
                    damp_edge.push(edge);
                    if is_screened && GRAD {
                        damp_scale.push(scale);
                    }
                    sw_vec.push(sw);
                    dswr_vec.push(dsw * ir);
                    sc6_vec.push(sc6);
                    if GRAD {
                        qa_vec.push(qa);
                        qb_vec.push(qb);
                    }
                }
                row_counts.push(atom_j.len() - row_start);
            }
            PairChunk {
                row_counts,
                atom_i,
                atom_j,
                v,
                r2: r2_vec,
                ir: ir_vec,
                ir2: ir2_vec,
                damp_edge,
                damp_scale,
                sw: sw_vec,
                dswr: dswr_vec,
                sc6: sc6_vec,
                qa: qa_vec,
                qb: qb_vec,
                safe_powers,
            }
        });

        let total_pairs: usize = chunks.iter().map(|c| c.atom_j.len()).sum();
        let mut offs = Vec::with_capacity(nat + 1);
        offs.push(0);
        let mut atom_i = Vec::with_capacity(total_pairs);
        let mut atom_j = Vec::with_capacity(total_pairs);
        let mut v = Vec::with_capacity(total_pairs);
        let mut r2_vec = Vec::with_capacity(total_pairs);
        let mut ir_vec = Vec::with_capacity(total_pairs);
        let mut ir2_vec = Vec::with_capacity(total_pairs);
        let mut damp_edge = Vec::with_capacity(total_pairs);
        let mut damp_scale = Vec::with_capacity(if is_screened && GRAD { total_pairs } else { 0 });
        let mut sw_vec = Vec::with_capacity(total_pairs);
        let mut dswr_vec = Vec::with_capacity(total_pairs);
        let mut sc6_vec = Vec::with_capacity(total_pairs);
        let mut qa_vec = Vec::with_capacity(if GRAD { total_pairs } else { 0 });
        let mut qb_vec = Vec::with_capacity(if GRAD { total_pairs } else { 0 });
        let mut safe_powers = true;

        for chunk in chunks {
            safe_powers &= chunk.safe_powers;
            for count in chunk.row_counts {
                offs.push(offs[offs.len() - 1] + count);
            }
            atom_i.extend_from_slice(&chunk.atom_i);
            atom_j.extend_from_slice(&chunk.atom_j);
            v.extend_from_slice(&chunk.v);
            r2_vec.extend_from_slice(&chunk.r2);
            ir_vec.extend_from_slice(&chunk.ir);
            ir2_vec.extend_from_slice(&chunk.ir2);
            damp_edge.extend_from_slice(&chunk.damp_edge);
            damp_scale.extend_from_slice(&chunk.damp_scale);
            sw_vec.extend_from_slice(&chunk.sw);
            dswr_vec.extend_from_slice(&chunk.dswr);
            sc6_vec.extend_from_slice(&chunk.sc6);
            qa_vec.extend_from_slice(&chunk.qa);
            qb_vec.extend_from_slice(&chunk.qb);
        }
        // Handle nat == 0 or empty ranges gracefully.
        while offs.len() <= nat {
            offs.push(total_pairs);
        }

        let mut win_lo = vec![usize::MAX; nat];
        let mut win_hi = vec![0_usize; nat];
        for (&i, &j) in atom_i.iter().zip(&atom_j) {
            if j < win_lo[i] {
                win_lo[i] = j;
            }
            if j + 1 > win_hi[i] {
                win_hi[i] = j + 1;
            }
            if i < win_lo[j] {
                win_lo[j] = i;
            }
            if i + 1 > win_hi[j] {
                win_hi[j] = i + 1;
            }
        }

        Self {
            nat,
            offs,
            atom_i,
            atom_j,
            v,
            r2: r2_vec,
            ir: ir_vec,
            ir2: ir2_vec,
            damp_edge,
            damp_scale,
            sw: sw_vec,
            dswr: dswr_vec,
            sc6: sc6_vec,
            qa: qa_vec,
            qb: qb_vec,
            win_lo,
            win_hi,
            safe_powers,
        }
    }

    fn total_window_len(&self) -> usize {
        (0..self.nat)
            .map(|u| {
                if self.win_hi[u] > self.win_lo[u] {
                    self.win_hi[u] - self.win_lo[u]
                } else {
                    0
                }
            })
            .sum()
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_molecular<const GRAD: bool>(
    structure: &Structure,
    element_indices: &[usize],
    r4r2: &[Real],
    cutoff: Real,
    cutoff_width: Real,
    damping: AtmDamping<'_>,
    c6_source: &AtmC6Source<'_>,
    collect_atomwise: bool,
    compute_sigma: bool,
) -> AtmOutput {
    let nat = structure.natoms;
    let species_damp = SpeciesDampingTable::new(r4r2, damping);
    let pairs = MolecularPairs::build::<GRAD>(
        structure,
        element_indices,
        &species_damp,
        cutoff,
        cutoff_width,
        c6_source,
    );
    let npairs = pairs.atom_j.len();
    if npairs < 3 {
        return AtmOutput::zeros(nat, collect_atomwise);
    }

    let total_window = pairs.total_window_len();
    let use_pair_sums = pairs.safe_powers
        && total_window > 0
        && total_window <= PAIR_SUMS_MAX_WINDOW
        && (2 * npairs) * 4 >= total_window;

    if use_pair_sums {
        evaluate_molecular_pair_sums::<GRAD>(
            &pairs,
            &species_damp,
            total_window,
            collect_atomwise,
            compute_sigma,
        )
    } else {
        let smooth = cutoff_width > 0.0;
        evaluate_molecular_sparse::<GRAD>(
            &pairs,
            element_indices,
            &species_damp,
            smooth,
            collect_atomwise,
            compute_sigma,
        )
    }
}

/// Branch-free 4-lane SIMD-vectorizable pair-sum kernel (`atm_pair_sums`).
///
/// SymPy-verified exact equivalence to the triple loop for energy, atomwise
/// energies, Cartesian gradient, virial `sigma`, and `dedcn` — supporting both
/// rational and screened damping AND smooth cutoffs with zero inner-loop
/// branches, scatters, or `dswr` terms.
fn evaluate_molecular_pair_sums<const GRAD: bool>(
    pairs: &MolecularPairs,
    species_damp: &SpeciesDampingTable,
    total_window: usize,
    collect_atomwise: bool,
    compute_sigma: bool,
) -> AtmOutput {
    let nat = pairs.nat;
    let npairs = pairs.atom_j.len();
    let is_rational = matches!(species_damp, SpeciesDampingTable::Rational { .. });

    // Build per-atom dense window slices [win_lo[u], win_hi[u]) initialized to 0.0.
    // Inactive entries (including u == u) stay 0.0 so the inner c-loop is 100% branch-free.
    let mut win_off = vec![0_usize; nat];
    let mut cursor = 0;
    for u in 0..nat {
        win_off[u] = cursor;
        if pairs.win_hi[u] > pairs.win_lo[u] {
            cursor += pairs.win_hi[u] - pairs.win_lo[u];
        }
    }
    debug_assert_eq!(cursor, total_window);

    let mut win_r2 = vec![0.0_f64; total_window];
    let mut win_ir = vec![0.0_f64; total_window];
    let mut win_w = vec![0.0_f64; total_window];
    let mut win_t = if is_rational {
        vec![0.0_f64; total_window]
    } else {
        Vec::new()
    };

    for p in 0..npairs {
        let a = pairs.atom_i[p];
        let b = pairs.atom_j[p];
        let r2 = pairs.r2[p];
        let ir = pairs.ir[p];
        let edge = pairs.damp_edge[p];
        // Fold sw (and screened edge) into per-edge weight w once!
        let w = if is_rational {
            pairs.sc6[p] * pairs.sw[p]
        } else {
            pairs.sc6[p] * pairs.sw[p] * edge
        };

        let idx_ab = win_off[a] + (b - pairs.win_lo[a]);
        let idx_ba = win_off[b] + (a - pairs.win_lo[b]);
        win_r2[idx_ab] = r2;
        win_r2[idx_ba] = r2;
        win_ir[idx_ab] = ir;
        win_ir[idx_ba] = ir;
        win_w[idx_ab] = w;
        win_w[idx_ba] = w;
        if is_rational {
            win_t[idx_ab] = edge;
            win_t[idx_ba] = edge;
        }
    }

    // Balance parallel chunks by exact overlap window length per pair.
    let pair_work: Vec<usize> = (0..npairs)
        .map(|p| {
            let a = pairs.atom_i[p];
            let b = pairs.atom_j[p];
            let lo = pairs.win_lo[a].max(pairs.win_lo[b]);
            let hi = pairs.win_hi[a].min(pairs.win_hi[b]);
            hi.saturating_sub(lo)
        })
        .collect();
    let (ranges, total_work) = balance_ranges(&pair_work, MAX_CHUNKS);
    if ranges.is_empty() {
        return AtmOutput::zeros(nat, collect_atomwise);
    }

    let parts = run_chunks(ranges.len(), total_work, |chunk_idx| {
        let mut acc = ChunkAccum::new::<GRAD>(nat, collect_atomwise);
        let range = ranges[chunk_idx].clone();

        match *species_damp {
            SpeciesDampingTable::Rational { s9, alp, .. } => {
                let neg_alp_3 = -alp / 3.0;
                for p in range {
                    let a = pairs.atom_i[p];
                    let b = pairs.atom_j[p];
                    let lo = pairs.win_lo[a].max(pairs.win_lo[b]);
                    let hi = pairs.win_hi[a].min(pairs.win_hi[b]);
                    if lo >= hi {
                        continue;
                    }
                    let len = hi - lo;
                    let oa = win_off[a] + (lo - pairs.win_lo[a]);
                    let ob = win_off[b] + (lo - pairs.win_lo[b]);

                    let ir2_ab = pairs.ir2[p];
                    let angf_ab = 0.375 * ir2_ab;
                    let ir_ab3 = pairs.ir[p] * ir2_ab;
                    let (sum_e, sum_d, sum_r) = pair_sum_rational_kernel::<GRAD>(
                        pairs.r2[p],
                        angf_ab,
                        6.0 * pairs.damp_edge[p],
                        &win_r2[oa..oa + len],
                        &win_r2[ob..ob + len],
                        &win_ir[oa..oa + len],
                        &win_ir[ob..ob + len],
                        &win_w[oa..oa + len],
                        &win_w[ob..ob + len],
                        &win_t[oa..oa + len],
                        &win_t[ob..ob + len],
                    );

                    let s9_sc6 = s9 * pairs.sc6[p] * ir_ab3;
                    let s9_sc6_sw = s9_sc6 * pairs.sw[p];
                    let e_p = s9_sc6_sw * sum_e;
                    acc.energy += e_p * (1.0 / 3.0);
                    if collect_atomwise {
                        let e_at = e_p * (1.0 / 6.0);
                        acc.energies[a] += e_at;
                        acc.energies[b] += e_at;
                    }
                    if GRAD {
                        let sum_f = sum_d + neg_alp_3 * sum_r;
                        let f_ab =
                            (-s9_sc6_sw * ir2_ab) * sum_f + (s9_sc6 * pairs.dswr[p]) * sum_e;
                        let v = pairs.v[p];
                        let gx = f_ab * v[0];
                        let gy = f_ab * v[1];
                        let gz = f_ab * v[2];
                        acc.gradient[a][0] -= gx;
                        acc.gradient[a][1] -= gy;
                        acc.gradient[a][2] -= gz;
                        acc.gradient[b][0] += gx;
                        acc.gradient[b][1] += gy;
                        acc.gradient[b][2] += gz;
                        if compute_sigma {
                            acc.sigma[0][0] += gx * v[0];
                            acc.sigma[0][1] += gx * v[1];
                            acc.sigma[0][2] += gx * v[2];
                            acc.sigma[1][0] += gy * v[0];
                            acc.sigma[1][1] += gy * v[1];
                            acc.sigma[1][2] += gy * v[2];
                            acc.sigma[2][0] += gz * v[0];
                            acc.sigma[2][1] += gz * v[1];
                            acc.sigma[2][2] += gz * v[2];
                        }
                        let half_ep = 0.5 * e_p;
                        acc.dedcn[a] += half_ep * pairs.qa[p];
                        acc.dedcn[b] += half_ep * pairs.qb[p];
                    }
                }
            }
            SpeciesDampingTable::Screened { s9, .. } => {
                for p in range {
                    let a = pairs.atom_i[p];
                    let b = pairs.atom_j[p];
                    let lo = pairs.win_lo[a].max(pairs.win_lo[b]);
                    let hi = pairs.win_hi[a].min(pairs.win_hi[b]);
                    if lo >= hi {
                        continue;
                    }
                    let len = hi - lo;
                    let oa = win_off[a] + (lo - pairs.win_lo[a]);
                    let ob = win_off[b] + (lo - pairs.win_lo[b]);

                    let ir2_ab = pairs.ir2[p];
                    let angf_ab = 0.375 * ir2_ab;
                    let ir_ab3 = pairs.ir[p] * ir2_ab;
                    let (sum_e, sum_d) = pair_sum_screened_kernel::<GRAD>(
                        pairs.r2[p],
                        angf_ab,
                        &win_r2[oa..oa + len],
                        &win_r2[ob..ob + len],
                        &win_ir[oa..oa + len],
                        &win_ir[ob..ob + len],
                        &win_w[oa..oa + len],
                        &win_w[ob..ob + len],
                    );

                    let s9_sc6_edge = s9 * pairs.sc6[p] * pairs.damp_edge[p] * ir_ab3;
                    let s9_sc6_edge_sw = s9_sc6_edge * pairs.sw[p];
                    let e_p = s9_sc6_edge_sw * sum_e;
                    acc.energy += e_p * (1.0 / 3.0);
                    if collect_atomwise {
                        let e_at = e_p * (1.0 / 6.0);
                        acc.energies[a] += e_at;
                        acc.energies[b] += e_at;
                    }
                    if GRAD {
                        let f_ab = (-s9_sc6_edge_sw * ir2_ab)
                            * (sum_d + pairs.damp_scale[p] * sum_e)
                            + (s9_sc6_edge * pairs.dswr[p]) * sum_e;
                        let v = pairs.v[p];
                        let gx = f_ab * v[0];
                        let gy = f_ab * v[1];
                        let gz = f_ab * v[2];
                        acc.gradient[a][0] -= gx;
                        acc.gradient[a][1] -= gy;
                        acc.gradient[a][2] -= gz;
                        acc.gradient[b][0] += gx;
                        acc.gradient[b][1] += gy;
                        acc.gradient[b][2] += gz;
                        if compute_sigma {
                            acc.sigma[0][0] += gx * v[0];
                            acc.sigma[0][1] += gx * v[1];
                            acc.sigma[0][2] += gx * v[2];
                            acc.sigma[1][0] += gy * v[0];
                            acc.sigma[1][1] += gy * v[1];
                            acc.sigma[1][2] += gy * v[2];
                            acc.sigma[2][0] += gz * v[0];
                            acc.sigma[2][1] += gz * v[1];
                            acc.sigma[2][2] += gz * v[2];
                        }
                        let half_ep = 0.5 * e_p;
                        acc.dedcn[a] += half_ep * pairs.qa[p];
                        acc.dedcn[b] += half_ep * pairs.qb[p];
                    }
                }
            }
        }
        acc
    });

    ChunkAccum::reduce_into::<GRAD>(parts, nat, collect_atomwise, compute_sigma)
}

/// Branch-free 4-lane SIMD-vectorizable rational inner `c`-loop (in blocks of 64).
/// Returns `(sum_e, sum_d, sum_r)` factored by `ir_ab^3` (applied once per pair by caller).
#[inline]
#[allow(clippy::too_many_arguments)]
fn pair_sum_rational_kernel<const GRAD: bool>(
    a0: Real,
    angf_ab: Real,
    six_t_ab: Real,
    r2_a: &[Real],
    r2_b: &[Real],
    ir_a: &[Real],
    ir_b: &[Real],
    w_a: &[Real],
    w_b: &[Real],
    t_a: &[Real],
    t_b: &[Real],
) -> (Real, Real, Real) {
    let len = r2_a.len();
    debug_assert_eq!(r2_b.len(), len);
    debug_assert_eq!(ir_a.len(), len);
    debug_assert_eq!(ir_b.len(), len);
    debug_assert_eq!(w_a.len(), len);
    debug_assert_eq!(w_b.len(), len);
    debug_assert_eq!(t_a.len(), len);
    debug_assert_eq!(t_b.len(), len);

    let a2 = a0 * a0;
    let mut sum_e = 0.0_f64;
    let mut sum_d = 0.0_f64;
    let mut sum_r = 0.0_f64;

    let mut offset = 0;
    while offset + 64 <= len {
        let mut se = [0.0_f64; 4];
        let mut sd = [0.0_f64; 4];
        let mut sr = [0.0_f64; 4];
        for blk in 0..16 {
            let base = offset + blk * 4;
            let rb_a = &r2_a[base..base + 4];
            let rb_b = &r2_b[base..base + 4];
            let ib_a = &ir_a[base..base + 4];
            let ib_b = &ir_b[base..base + 4];
            let wb_a = &w_a[base..base + 4];
            let wb_b = &w_b[base..base + 4];
            let tb_a = &t_a[base..base + 4];
            let tb_b = &t_b[base..base + 4];
            for lane in 0..4 {
                let b = rb_a[lane];
                let c = rb_b[lane];
                let u = ib_a[lane] * ib_b[lane];
                let u2 = u * u;
                let u3 = u2 * u;
                let s = b + c;
                let d = b - c;
                let d2 = d * d;
                let cralp = six_t_ab * (tb_a[lane] * tb_b[lane]);
                let fdmp0 = 1.0 / (1.0 + cralp);
                let wp_f = (wb_a[lane] * wb_b[lane]) * fdmp0;
                let wp_u3 = wp_f * u3;
                let wp_angf = (wp_u3 * u2) * angf_ab;
                let e_inc = wp_u3 + wp_angf * ((a2 - d2) * (s - a0));
                se[lane] += e_inc;
                if GRAD {
                    sd[lane] +=
                        wp_angf * (a0 * (a0 * (a0 + s) + 2.0 * s * s + d2) - 5.0 * d2 * s);
                    sr[lane] += (e_inc * cralp) * fdmp0;
                }
            }
        }
        sum_e += (se[0] + se[1]) + (se[2] + se[3]);
        if GRAD {
            sum_d += (sd[0] + sd[1]) + (sd[2] + sd[3]);
            sum_r += (sr[0] + sr[1]) + (sr[2] + sr[3]);
        }
        offset += 64;
    }

    let mut se = [0.0_f64; 4];
    let mut sd = [0.0_f64; 4];
    let mut sr = [0.0_f64; 4];
    while offset + 4 <= len {
        let rb_a = &r2_a[offset..offset + 4];
        let rb_b = &r2_b[offset..offset + 4];
        let ib_a = &ir_a[offset..offset + 4];
        let ib_b = &ir_b[offset..offset + 4];
        let wb_a = &w_a[offset..offset + 4];
        let wb_b = &w_b[offset..offset + 4];
        let tb_a = &t_a[offset..offset + 4];
        let tb_b = &t_b[offset..offset + 4];
        for lane in 0..4 {
            let b = rb_a[lane];
            let c = rb_b[lane];
            let u = ib_a[lane] * ib_b[lane];
            let u2 = u * u;
            let u3 = u2 * u;
            let s = b + c;
            let d = b - c;
            let d2 = d * d;
            let cralp = six_t_ab * (tb_a[lane] * tb_b[lane]);
            let fdmp0 = 1.0 / (1.0 + cralp);
            let wp_f = (wb_a[lane] * wb_b[lane]) * fdmp0;
            let wp_u3 = wp_f * u3;
            let wp_angf = (wp_u3 * u2) * angf_ab;
            let e_inc = wp_u3 + wp_angf * ((a2 - d2) * (s - a0));
            se[lane] += e_inc;
            if GRAD {
                sd[lane] += wp_angf * (a0 * (a0 * (a0 + s) + 2.0 * s * s + d2) - 5.0 * d2 * s);
                sr[lane] += (e_inc * cralp) * fdmp0;
            }
        }
        offset += 4;
    }
    sum_e += (se[0] + se[1]) + (se[2] + se[3]);
    if GRAD {
        sum_d += (sd[0] + sd[1]) + (sd[2] + sd[3]);
        sum_r += (sr[0] + sr[1]) + (sr[2] + sr[3]);
    }

    for k in offset..len {
        let b = r2_a[k];
        let c = r2_b[k];
        let u = ir_a[k] * ir_b[k];
        let u2 = u * u;
        let u3 = u2 * u;
        let s = b + c;
        let d = b - c;
        let d2 = d * d;
        let cralp = six_t_ab * (t_a[k] * t_b[k]);
        let fdmp0 = 1.0 / (1.0 + cralp);
        let wp_f = (w_a[k] * w_b[k]) * fdmp0;
        let wp_u3 = wp_f * u3;
        let wp_angf = (wp_u3 * u2) * angf_ab;
        let e_inc = wp_u3 + wp_angf * ((a2 - d2) * (s - a0));
        sum_e += e_inc;
        if GRAD {
            sum_d += wp_angf * (a0 * (a0 * (a0 + s) + 2.0 * s * s + d2) - 5.0 * d2 * s);
            sum_r += (e_inc * cralp) * fdmp0;
        }
    }

    (sum_e, sum_d, sum_r)
}

/// Branch-free, division-free 4-lane SIMD-vectorizable screened inner `c`-loop (in blocks of 64).
/// Returns `(sum_e, sum_d)` factored by `ir_ab^3` (applied once per pair by caller).
#[inline]
#[allow(clippy::too_many_arguments)]
fn pair_sum_screened_kernel<const GRAD: bool>(
    a0: Real,
    angf_ab: Real,
    r2_a: &[Real],
    r2_b: &[Real],
    ir_a: &[Real],
    ir_b: &[Real],
    w_a: &[Real],
    w_b: &[Real],
) -> (Real, Real) {
    let len = r2_a.len();
    debug_assert_eq!(r2_b.len(), len);
    debug_assert_eq!(ir_a.len(), len);
    debug_assert_eq!(ir_b.len(), len);
    debug_assert_eq!(w_a.len(), len);
    debug_assert_eq!(w_b.len(), len);

    let a2 = a0 * a0;
    let mut sum_e = 0.0_f64;
    let mut sum_d = 0.0_f64;

    let mut offset = 0;
    while offset + 64 <= len {
        let mut se = [0.0_f64; 4];
        let mut sd = [0.0_f64; 4];
        for blk in 0..16 {
            let base = offset + blk * 4;
            let rb_a = &r2_a[base..base + 4];
            let rb_b = &r2_b[base..base + 4];
            let ib_a = &ir_a[base..base + 4];
            let ib_b = &ir_b[base..base + 4];
            let wb_a = &w_a[base..base + 4];
            let wb_b = &w_b[base..base + 4];
            for lane in 0..4 {
                let b = rb_a[lane];
                let c = rb_b[lane];
                let u = ib_a[lane] * ib_b[lane];
                let u2 = u * u;
                let u3 = u2 * u;
                let s = b + c;
                let d = b - c;
                let d2 = d * d;
                let wp_u3 = (wb_a[lane] * wb_b[lane]) * u3;
                let wp_angf = (wp_u3 * u2) * angf_ab;
                se[lane] += wp_u3 + wp_angf * ((a2 - d2) * (s - a0));
                if GRAD {
                    sd[lane] +=
                        wp_angf * (a0 * (a0 * (a0 + s) + 2.0 * s * s + d2) - 5.0 * d2 * s);
                }
            }
        }
        sum_e += (se[0] + se[1]) + (se[2] + se[3]);
        if GRAD {
            sum_d += (sd[0] + sd[1]) + (sd[2] + sd[3]);
        }
        offset += 64;
    }

    let mut se = [0.0_f64; 4];
    let mut sd = [0.0_f64; 4];
    while offset + 4 <= len {
        let rb_a = &r2_a[offset..offset + 4];
        let rb_b = &r2_b[offset..offset + 4];
        let ib_a = &ir_a[offset..offset + 4];
        let ib_b = &ir_b[offset..offset + 4];
        let wb_a = &w_a[offset..offset + 4];
        let wb_b = &w_b[offset..offset + 4];
        for lane in 0..4 {
            let b = rb_a[lane];
            let c = rb_b[lane];
            let u = ib_a[lane] * ib_b[lane];
            let u2 = u * u;
            let u3 = u2 * u;
            let s = b + c;
            let d = b - c;
            let d2 = d * d;
            let wp_u3 = (wb_a[lane] * wb_b[lane]) * u3;
            let wp_angf = (wp_u3 * u2) * angf_ab;
            se[lane] += wp_u3 + wp_angf * ((a2 - d2) * (s - a0));
            if GRAD {
                sd[lane] += wp_angf * (a0 * (a0 * (a0 + s) + 2.0 * s * s + d2) - 5.0 * d2 * s);
            }
        }
        offset += 4;
    }
    sum_e += (se[0] + se[1]) + (se[2] + se[3]);
    if GRAD {
        sum_d += (sd[0] + sd[1]) + (sd[2] + sd[3]);
    }

    for k in offset..len {
        let b = r2_a[k];
        let c = r2_b[k];
        let u = ir_a[k] * ir_b[k];
        let u2 = u * u;
        let u3 = u2 * u;
        let s = b + c;
        let d = b - c;
        let d2 = d * d;
        let wp_u3 = (w_a[k] * w_b[k]) * u3;
        let wp_angf = (wp_u3 * u2) * angf_ab;
        sum_e += wp_u3 + wp_angf * ((a2 - d2) * (s - a0));
        if GRAD {
            sum_d += wp_angf * (a0 * (a0 * (a0 + s) + 2.0 * s * s + d2) - 5.0 * d2 * s);
        }
    }

    (sum_e, sum_d)
}

/// Sparse half-neighbor-list `slot[k]` intersection triple kernel for large
/// sparse clusters (and fallback for extreme custom rational exponents).
fn evaluate_molecular_sparse<const GRAD: bool>(
    pairs: &MolecularPairs,
    element_indices: &[usize],
    species_damp: &SpeciesDampingTable,
    smooth: bool,
    collect_atomwise: bool,
    compute_sigma: bool,
) -> AtmOutput {
    let nat = pairs.nat;

    // Exact candidate triangle work per row `i`: sum_{j in nbrs[i]} deg_half(j).
    let mut row_work = vec![0_usize; nat];
    for i in 0..nat {
        let mut w = 0_usize;
        for &j in &pairs.atom_j[pairs.offs[i]..pairs.offs[i + 1]] {
            w += pairs.offs[j + 1] - pairs.offs[j];
        }
        row_work[i] = w;
    }
    let (ranges, total_work) = balance_ranges(&row_work, MAX_CHUNKS);
    if ranges.is_empty() {
        return AtmOutput::zeros(nat, collect_atomwise);
    }

    let parts = match (smooth, compute_sigma && GRAD) {
        (false, false) => run_sparse_chunks::<GRAD, false, false>(
            pairs,
            element_indices,
            species_damp,
            &ranges,
            total_work,
            collect_atomwise,
        ),
        (false, true) => run_sparse_chunks::<GRAD, false, true>(
            pairs,
            element_indices,
            species_damp,
            &ranges,
            total_work,
            collect_atomwise,
        ),
        (true, false) => run_sparse_chunks::<GRAD, true, false>(
            pairs,
            element_indices,
            species_damp,
            &ranges,
            total_work,
            collect_atomwise,
        ),
        (true, true) => run_sparse_chunks::<GRAD, true, true>(
            pairs,
            element_indices,
            species_damp,
            &ranges,
            total_work,
            collect_atomwise,
        ),
    };

    ChunkAccum::reduce_into::<GRAD>(parts, nat, collect_atomwise, compute_sigma)
}

fn run_sparse_chunks<const GRAD: bool, const SMOOTH: bool, const SIGMA: bool>(
    pairs: &MolecularPairs,
    element_indices: &[usize],
    species_damp: &SpeciesDampingTable,
    ranges: &[Range<usize>],
    total_work: usize,
    collect_atomwise: bool,
) -> Vec<ChunkAccum> {
    let nat = pairs.nat;
    run_chunks(ranges.len(), total_work, |chunk_idx| {
        let mut acc = ChunkAccum::new::<GRAD>(nat, collect_atomwise);
        let mut slot = vec![u32::MAX; nat];

        for i in ranges[chunk_idx].clone() {
            let start_i = pairs.offs[i];
            let end_i = pairs.offs[i + 1];
            if end_i - start_i < 2 {
                continue;
            }
            for p in start_i..end_i {
                slot[pairs.atom_j[p]] = p as u32;
            }

            let zi = element_indices[i];

            for p_ij in start_i..end_i {
                let j = pairs.atom_j[p_ij];
                let start_j = pairs.offs[j];
                let end_j = pairs.offs[j + 1];
                if start_j == end_j {
                    continue;
                }

                let zj = element_indices[j];
                let a = pairs.r2[p_ij];
                let a2 = a * a;
                let ir_ij = pairs.ir[p_ij];
                let ir2_ij = pairs.ir2[p_ij];
                let edge_ij = pairs.damp_edge[p_ij];
                let sw_ij = if SMOOTH { pairs.sw[p_ij] } else { 1.0 };
                let dswr_ij = if SMOOTH { pairs.dswr[p_ij] } else { 0.0 };
                let vij = if GRAD { pairs.v[p_ij] } else { [0.0; 3] };
                let qa_ij = if GRAD { pairs.qa[p_ij] } else { 0.0 };
                let qb_ij = if GRAD { pairs.qb[p_ij] } else { 0.0 };

                let mut e_ij = 0.0_f64;
                let mut gi = [0.0_f64; 3];
                let mut gj = [0.0_f64; 3];
                let mut di = 0.0_f64;
                let mut dj = 0.0_f64;

                match *species_damp {
                    SpeciesDampingTable::Rational {
                        nsp,
                        s9,
                        alp,
                        ref r0,
                    } => {
                        let neg_s9_sc6_ij = -s9 * pairs.sc6[p_ij];
                        let six_t_ij = 6.0 * edge_ij;
                        let neg_alp_3 = -alp / 3.0;
                        let r0_ij = if pairs.safe_powers {
                            0.0
                        } else {
                            r0[zi * nsp + zj]
                        };

                        for p_jk in start_j..end_j {
                            let k = pairs.atom_j[p_jk];
                            let p_ik = slot[k];
                            if p_ik == u32::MAX {
                                continue;
                            }
                            let p_ik = p_ik as usize;

                            let b = pairs.r2[p_ik];
                            let c = pairs.r2[p_jk];
                            let ir1 = ir_ij * (pairs.ir[p_ik] * pairs.ir[p_jk]);
                            let ir2 = ir1 * ir1;
                            let ir3 = ir2 * ir1;
                            let angf = 0.375 * ir3 * ir2;

                            let s_bc = b + c;
                            let d_bc = b - c;
                            let d2_bc = d_bc * d_bc;
                            let ang = angf * (a2 - d2_bc) * (s_bc - a) + ir3;

                            let cralp = if pairs.safe_powers {
                                six_t_ij * (pairs.damp_edge[p_ik] * pairs.damp_edge[p_jk])
                            } else {
                                let zk = element_indices[k];
                                let r0_prod = r0_ij * r0[zi * nsp + zk] * r0[zj * nsp + zk];
                                6.0 * atm_rational_power(r0_prod * ir1, alp)
                            };
                            let fdmp0 = 1.0 / (1.0 + cralp);
                            let c9 = neg_s9_sc6_ij * (pairs.sc6[p_ik] * pairs.sc6[p_jk]);
                            let c9_fd0 = c9 * fdmp0;
                            let de0 = c9_fd0 * ang;

                            let (sw_ik, sw_jk, sw_prod) = if SMOOTH {
                                let sik = pairs.sw[p_ik];
                                let sjk = pairs.sw[p_jk];
                                (sik, sjk, sw_ij * sik * sjk)
                            } else {
                                (1.0, 1.0, 1.0)
                            };
                            let d_e = de0 * sw_prod;
                            acc.energy -= d_e;
                            if collect_atomwise {
                                let eat = -d_e * (1.0 / 3.0);
                                e_ij += eat;
                                acc.energies[k] += eat;
                            }

                            if GRAD {
                                let s_ac = a + c;
                                let d_ac = a - c;
                                let d2_ac = d_ac * d_ac;
                                let s_ab = a + b;
                                let d_ab = a - b;
                                let d2_ab = d_ab * d_ab;

                                let dang_ij = dang_from_sd(a, s_bc, d2_bc, angf);
                                let dang_ik = dang_from_sd(b, s_ac, d2_ac, angf);
                                let dang_jk = dang_from_sd(c, s_ab, d2_ab, angf);

                                let c9_fd0_sw = c9_fd0 * sw_prod;
                                let ang_scale = ang * ((neg_alp_3 * cralp) * fdmp0);
                                let mut pref_ij = c9_fd0_sw * (-dang_ij + ang_scale) * ir2_ij;
                                let mut pref_ik =
                                    c9_fd0_sw * (-dang_ik + ang_scale) * pairs.ir2[p_ik];
                                let mut pref_jk =
                                    c9_fd0_sw * (-dang_jk + ang_scale) * pairs.ir2[p_jk];
                                if SMOOTH {
                                    pref_ij -= de0 * dswr_ij * (sw_ik * sw_jk);
                                    pref_ik -= de0 * pairs.dswr[p_ik] * (sw_ij * sw_jk);
                                    pref_jk -= de0 * pairs.dswr[p_jk] * (sw_ij * sw_ik);
                                }

                                let vik = pairs.v[p_ik];
                                let vjk = pairs.v[p_jk];
                                let gij = [pref_ij * vij[0], pref_ij * vij[1], pref_ij * vij[2]];
                                let gik = [pref_ik * vik[0], pref_ik * vik[1], pref_ik * vik[2]];
                                let gjk = [pref_jk * vjk[0], pref_jk * vjk[1], pref_jk * vjk[2]];

                                for c_axis in 0..3 {
                                    gi[c_axis] -= gij[c_axis] + gik[c_axis];
                                    gj[c_axis] += gij[c_axis] - gjk[c_axis];
                                    acc.gradient[k][c_axis] += gik[c_axis] + gjk[c_axis];
                                }
                                if SIGMA {
                                    for r_axis in 0..3 {
                                        for c_axis in 0..3 {
                                            acc.sigma[r_axis][c_axis] += gij[r_axis] * vij[c_axis]
                                                + gik[r_axis] * vik[c_axis]
                                                + gjk[r_axis] * vjk[c_axis];
                                        }
                                    }
                                }
                                let half_de = -0.5 * d_e;
                                di += half_de * (qa_ij + pairs.qa[p_ik]);
                                dj += half_de * (qb_ij + pairs.qa[p_jk]);
                                acc.dedcn[k] += half_de * (pairs.qb[p_ik] + pairs.qb[p_jk]);
                            }
                        }
                    }
                    SpeciesDampingTable::Screened { s9, .. } => {
                        let neg_s9_sc6_ij = -s9 * pairs.sc6[p_ij];
                        let scale_ij = if GRAD { pairs.damp_scale[p_ij] } else { 0.0 };

                        for p_jk in start_j..end_j {
                            let k = pairs.atom_j[p_jk];
                            let p_ik = slot[k];
                            if p_ik == u32::MAX {
                                continue;
                            }
                            let p_ik = p_ik as usize;

                            let b = pairs.r2[p_ik];
                            let c = pairs.r2[p_jk];
                            let ir1 = ir_ij * (pairs.ir[p_ik] * pairs.ir[p_jk]);
                            let ir2 = ir1 * ir1;
                            let ir3 = ir2 * ir1;
                            let angf = 0.375 * ir3 * ir2;

                            let s_bc = b + c;
                            let d_bc = b - c;
                            let d2_bc = d_bc * d_bc;
                            let ang = angf * (a2 - d2_bc) * (s_bc - a) + ir3;

                            let fdmp0 = edge_ij * (pairs.damp_edge[p_ik] * pairs.damp_edge[p_jk]);
                            let c9 = neg_s9_sc6_ij * (pairs.sc6[p_ik] * pairs.sc6[p_jk]);
                            let c9_fd0 = c9 * fdmp0;
                            let de0 = c9_fd0 * ang;

                            let (sw_ik, sw_jk, sw_prod) = if SMOOTH {
                                let sik = pairs.sw[p_ik];
                                let sjk = pairs.sw[p_jk];
                                (sik, sjk, sw_ij * sik * sjk)
                            } else {
                                (1.0, 1.0, 1.0)
                            };
                            let d_e = de0 * sw_prod;
                            acc.energy -= d_e;
                            if collect_atomwise {
                                let eat = -d_e * (1.0 / 3.0);
                                e_ij += eat;
                                acc.energies[k] += eat;
                            }

                            if GRAD {
                                let s_ac = a + c;
                                let d_ac = a - c;
                                let d2_ac = d_ac * d_ac;
                                let s_ab = a + b;
                                let d_ab = a - b;
                                let d2_ab = d_ab * d_ab;

                                let dang_ij = dang_from_sd(a, s_bc, d2_bc, angf);
                                let dang_ik = dang_from_sd(b, s_ac, d2_ac, angf);
                                let dang_jk = dang_from_sd(c, s_ab, d2_ab, angf);

                                let c9_fd0_sw = c9_fd0 * sw_prod;
                                let mut pref_ij =
                                    c9_fd0_sw * (-dang_ij + ang * scale_ij) * ir2_ij;
                                let mut pref_ik = c9_fd0_sw
                                    * (-dang_ik + ang * pairs.damp_scale[p_ik])
                                    * pairs.ir2[p_ik];
                                let mut pref_jk = c9_fd0_sw
                                    * (-dang_jk + ang * pairs.damp_scale[p_jk])
                                    * pairs.ir2[p_jk];
                                if SMOOTH {
                                    pref_ij -= de0 * dswr_ij * (sw_ik * sw_jk);
                                    pref_ik -= de0 * pairs.dswr[p_ik] * (sw_ij * sw_jk);
                                    pref_jk -= de0 * pairs.dswr[p_jk] * (sw_ij * sw_ik);
                                }

                                let vik = pairs.v[p_ik];
                                let vjk = pairs.v[p_jk];
                                let gij = [pref_ij * vij[0], pref_ij * vij[1], pref_ij * vij[2]];
                                let gik = [pref_ik * vik[0], pref_ik * vik[1], pref_ik * vik[2]];
                                let gjk = [pref_jk * vjk[0], pref_jk * vjk[1], pref_jk * vjk[2]];

                                for c_axis in 0..3 {
                                    gi[c_axis] -= gij[c_axis] + gik[c_axis];
                                    gj[c_axis] += gij[c_axis] - gjk[c_axis];
                                    acc.gradient[k][c_axis] += gik[c_axis] + gjk[c_axis];
                                }
                                if SIGMA {
                                    for r_axis in 0..3 {
                                        for c_axis in 0..3 {
                                            acc.sigma[r_axis][c_axis] += gij[r_axis] * vij[c_axis]
                                                + gik[r_axis] * vik[c_axis]
                                                + gjk[r_axis] * vjk[c_axis];
                                        }
                                    }
                                }
                                let half_de = -0.5 * d_e;
                                di += half_de * (qa_ij + pairs.qa[p_ik]);
                                dj += half_de * (qb_ij + pairs.qa[p_jk]);
                                acc.dedcn[k] += half_de * (pairs.qb[p_ik] + pairs.qb[p_jk]);
                            }
                        }
                    }
                }

                if collect_atomwise {
                    acc.energies[i] += e_ij;
                    acc.energies[j] += e_ij;
                }
                if GRAD {
                    for c_axis in 0..3 {
                        acc.gradient[i][c_axis] += gi[c_axis];
                        acc.gradient[j][c_axis] += gj[c_axis];
                    }
                    acc.dedcn[i] += di;
                    acc.dedcn[j] += dj;
                }
            }

            for p in start_i..end_i {
                slot[pairs.atom_j[p]] = u32::MAX;
            }
        }
        acc
    })
}

// ============================================================================
// Periodic Path (ntrans > 1): Precomputed Image SoA + Translation-Diff Cache
// ============================================================================

#[derive(Clone, Copy)]
struct PeriodicAtomGroup {
    atom: usize,
    start: usize,
    end: usize,
    sc6: Real,
    qa: Real,
    qb: Real,
}

struct PeriodicRow {
    groups: Vec<PeriodicAtomGroup>,
    tr: Vec<usize>,
    v: Vec<[Real; 3]>,
    r2: Vec<Real>,
    ir: Vec<Real>,
    ir2: Vec<Real>,
    damp_edge: Vec<Real>,
    damp_scale: Vec<Real>,
    sw: Vec<Real>,
    dswr: Vec<Real>,
    /// Optional O(1) lookup `lookup[tr * (center + 1) + atom] -> image index` (or `u32::MAX`).
    lookup: Vec<u32>,
    safe_powers: bool,
}

struct PeriodicTask {
    center: usize,
    /// `(group_idx, image_range)` segments owned by this task.
    j_start: usize,
    j_end: usize,
}

/// Build bounded `nt x nt` translation-difference lookup `diff[jtr * nt + ktr]`
/// giving the index `t` in `trans` with `trans[t] == trans[ktr] - trans[jtr]`
/// (or `usize::MAX` if outside `trans`).
fn build_translation_differences(structure: &Structure, trans: &[[Real; 3]]) -> Option<Vec<usize>> {
    let nt = trans.len();
    let nat = structure.natoms;
    if nt == 0 || nt > 512 {
        return None;
    }
    let entries = nat
        .checked_mul(nat.checked_add(1)?)?
        .checked_div(2)?
        .checked_mul(nt)?;
    if entries > 8_388_608 {
        return None;
    }
    let inverse = structure.lattice.as_ref()?.vectors.try_inverse()?;
    let mut labels = Vec::with_capacity(nt);
    let mut lower = [i32::MAX; 3];
    let mut upper = [i32::MIN; 3];
    for t in trans {
        let f = inverse * nalgebra::Vector3::from(*t);
        let mut key = [0_i32; 3];
        for c in 0..3 {
            let rounded = f[c].round();
            if !rounded.is_finite() || rounded.abs() > 1_000_000.0 || (f[c] - rounded).abs() > 1e-7
            {
                return None;
            }
            key[c] = rounded as i32;
            lower[c] = lower[c].min(key[c]);
            upper[c] = upper[c].max(key[c]);
        }
        labels.push(key);
    }
    let dims = std::array::from_fn::<_, 3, _>(|c| (upper[c] - lower[c] + 1) as usize);
    let volume = dims[0].checked_mul(dims[1])?.checked_mul(dims[2])?;
    if volume > 4096 {
        return None;
    }
    let index = |key: [i32; 3]| {
        let p = [key[0] - lower[0], key[1] - lower[1], key[2] - lower[2]];
        if (0..3).any(|c| p[c] < 0 || p[c] as usize >= dims[c]) {
            None
        } else {
            Some((p[0] as usize * dims[1] + p[1] as usize) * dims[2] + p[2] as usize)
        }
    };
    let mut grid = vec![usize::MAX; volume];
    for (t, &label) in labels.iter().enumerate() {
        let slot = &mut grid[index(label)?];
        if *slot != usize::MAX {
            return None;
        }
        *slot = t;
    }
    let mut differences = Vec::with_capacity(nt * nt);
    for j in &labels {
        for k in &labels {
            let key = [k[0] - j[0], k[1] - j[1], k[2] - j[2]];
            differences.push(index(key).map_or(usize::MAX, |p| grid[p]));
        }
    }
    Some(differences)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_periodic<const GRAD: bool>(
    structure: &Structure,
    element_indices: &[usize],
    r4r2: &[Real],
    trans: &Array2<Real>,
    cutoff: Real,
    cutoff_width: Real,
    damping: AtmDamping<'_>,
    c6_source: &AtmC6Source<'_>,
    variational_gradient: bool,
    collect_atomwise: bool,
    compute_sigma: bool,
) -> AtmOutput {
    let nat = structure.natoms;
    let nt = trans.ncols();
    let cutoff2 = cutoff * cutoff;
    let smooth = cutoff_width > 0.0;
    let species_damp = SpeciesDampingTable::new(r4r2, damping);
    let is_screened = matches!(species_damp, SpeciesDampingTable::Screened { .. });

    let pos: Vec<[Real; 3]> = structure
        .positions
        .iter()
        .map(|p| [p.x, p.y, p.z])
        .collect();
    let trans_vecs: Vec<[Real; 3]> = (0..nt)
        .map(|t| [trans[[0, t]], trans[[1, t]], trans[[2, t]]])
        .collect();
    let diff_tr = build_translation_differences(structure, &trans_vecs);
    let use_lookup = diff_tr.is_some();

    // Precompute per-center SoA neighbor image tables for all j <= i.
    let build_work = nat.saturating_mul(nat + 1) / 2 * nt;
    let rows: Vec<PeriodicRow> = run_chunks(nat, build_work, |i| {
        let pi = pos[i];
        let zi = element_indices[i];
        let mut groups = Vec::new();
        let mut tr_vec = Vec::new();
        let mut v_vec = Vec::new();
        let mut r2_vec = Vec::new();
        let mut ir_vec = Vec::new();
        let mut ir2_vec = Vec::new();
        let mut damp_edge = Vec::new();
        let mut damp_scale = Vec::new();
        let mut sw_vec = Vec::new();
        let mut dswr_vec = Vec::new();
        let mut lookup = if use_lookup {
            vec![u32::MAX; nt * (i + 1)]
        } else {
            Vec::new()
        };
        let mut safe_powers = true;

        for j in 0..=i {
            let pj = pos[j];
            let zj = element_indices[j];
            let start = tr_vec.len();
            for (t_idx, &t) in trans_vecs.iter().enumerate() {
                let vij = [
                    pj[0] + t[0] - pi[0],
                    pj[1] + t[1] - pi[1],
                    pj[2] + t[2] - pi[2],
                ];
                let r2 = dot3(vij, vij);
                if r2 > cutoff2 || r2 < Real::EPSILON {
                    continue;
                }
                let r = r2.sqrt();
                let ir = 1.0 / r;
                let (sw, dsw) = if smooth {
                    smooth_cutoff(r, cutoff, cutoff_width)
                } else {
                    (1.0, 0.0)
                };
                if smooth && sw == 0.0 && dsw == 0.0 {
                    continue;
                }
                let (edge, scale, safe) = species_damp.pair_damping::<GRAD>(zi, zj, r, ir);
                safe_powers &= safe;

                let img_idx = tr_vec.len();
                if use_lookup {
                    lookup[t_idx * (i + 1) + j] = img_idx as u32;
                }
                tr_vec.push(t_idx);
                v_vec.push(vij);
                r2_vec.push(r2);
                ir_vec.push(ir);
                ir2_vec.push(ir * ir);
                damp_edge.push(edge);
                if is_screened && GRAD {
                    damp_scale.push(scale);
                }
                sw_vec.push(sw);
                dswr_vec.push(dsw * ir);
            }
            let end = tr_vec.len();
            if end > start {
                let (sc6, qa, qb) = c6_source.pair_factors::<GRAD>(i, j);
                groups.push(PeriodicAtomGroup {
                    atom: j,
                    start,
                    end,
                    sc6,
                    qa,
                    qb,
                });
            }
        }
        PeriodicRow {
            groups,
            tr: tr_vec,
            v: v_vec,
            r2: r2_vec,
            ir: ir_vec,
            ir2: ir2_vec,
            damp_edge,
            damp_scale,
            sw: sw_vec,
            dswr: dswr_vec,
            lookup,
            safe_powers,
        }
    });

    let all_safe_powers = rows.iter().all(|r| r.safe_powers);

    // Precompute compact triangle of pair (sc6, qa, qb) for `(j, k)` with `k <= j`
    // when `nat <= 1024`, eliminating repeated `pair_c6_deriv_flat` lookups inside
    // the outer `i` loop.
    let pair_c6_tri: Option<Vec<(Real, Real, Real)>> = if nat <= 1024 {
        let len = nat * (nat + 1) / 2;
        let mut tri = vec![(0.0, 0.0, 0.0); len];
        for j in 0..nat {
            let base = j * (j + 1) / 2;
            for grp in &rows[j].groups {
                tri[base + grp.atom] = (grp.sc6, grp.qa, grp.qb);
            }
        }
        // Also populate any `(j, k)` pair that may not have appeared in `rows[j]`
        // (only possible if unwrapped coordinates exceed `trans` span, checked lazily below).
        Some(tri)
    } else {
        None
    };

    // Build image-level tasks so even 2-atom periodic unit cells parallelize across cores.
    let mut tasks = Vec::new();
    let mut total_work = 0_usize;
    for (i, row) in rows.iter().enumerate() {
        let n_imgs = row.tr.len();
        if n_imgs == 0 {
            continue;
        }
        // Build cumulative image count per group so we know work per `image_j`.
        let mut j_start = 0;
        let mut work = 0_usize;
        for grp in &row.groups {
            let k_candidates = grp.end; // all images with atom_k <= grp.atom
            for img_j in grp.start..grp.end {
                work += k_candidates;
                total_work += k_candidates;
                if work >= PERIODIC_CANDIDATES_PER_TASK {
                    tasks.push(PeriodicTask {
                        center: i,
                        j_start,
                        j_end: img_j + 1,
                    });
                    j_start = img_j + 1;
                    work = 0;
                }
            }
        }
        if j_start < n_imgs {
            tasks.push(PeriodicTask {
                center: i,
                j_start,
                j_end: n_imgs,
            });
        }
    }
    if tasks.is_empty() {
        return AtmOutput::zeros(nat, collect_atomwise);
    }

    // Group tasks into at most MAX_CHUNKS deterministic chunks to bound scratch memory
    // (use 1 chunk when below the parallel work threshold to avoid extra accumulators).
    let nchunks = if total_work < PARALLEL_WORK_THRESHOLD {
        1
    } else {
        let stride = tasks.len().div_ceil(MAX_CHUNKS).max(1);
        tasks.len().div_ceil(stride)
    };
    let task_stride = tasks.len().div_ceil(nchunks).max(1);

    let parts = match (smooth, compute_sigma && GRAD) {
        (false, false) => run_periodic_chunks::<GRAD, false, false>(
            &rows,
            &tasks,
            task_stride,
            nchunks,
            total_work,
            nat,
            nt,
            cutoff,
            cutoff_width,
            element_indices,
            &species_damp,
            diff_tr.as_deref(),
            pair_c6_tri.as_deref(),
            c6_source,
            all_safe_powers,
            variational_gradient,
            collect_atomwise,
        ),
        (false, true) => run_periodic_chunks::<GRAD, false, true>(
            &rows,
            &tasks,
            task_stride,
            nchunks,
            total_work,
            nat,
            nt,
            cutoff,
            cutoff_width,
            element_indices,
            &species_damp,
            diff_tr.as_deref(),
            pair_c6_tri.as_deref(),
            c6_source,
            all_safe_powers,
            variational_gradient,
            collect_atomwise,
        ),
        (true, false) => run_periodic_chunks::<GRAD, true, false>(
            &rows,
            &tasks,
            task_stride,
            nchunks,
            total_work,
            nat,
            nt,
            cutoff,
            cutoff_width,
            element_indices,
            &species_damp,
            diff_tr.as_deref(),
            pair_c6_tri.as_deref(),
            c6_source,
            all_safe_powers,
            variational_gradient,
            collect_atomwise,
        ),
        (true, true) => run_periodic_chunks::<GRAD, true, true>(
            &rows,
            &tasks,
            task_stride,
            nchunks,
            total_work,
            nat,
            nt,
            cutoff,
            cutoff_width,
            element_indices,
            &species_damp,
            diff_tr.as_deref(),
            pair_c6_tri.as_deref(),
            c6_source,
            all_safe_powers,
            variational_gradient,
            collect_atomwise,
        ),
    };

    ChunkAccum::reduce_into::<GRAD>(parts, nat, collect_atomwise, compute_sigma)
}

#[allow(clippy::too_many_arguments)]
fn run_periodic_chunks<const GRAD: bool, const SMOOTH: bool, const SIGMA: bool>(
    rows: &[PeriodicRow],
    tasks: &[PeriodicTask],
    task_stride: usize,
    nchunks: usize,
    total_work: usize,
    nat: usize,
    nt: usize,
    cutoff: Real,
    cutoff_width: Real,
    element_indices: &[usize],
    species_damp: &SpeciesDampingTable,
    diff_tr: Option<&[usize]>,
    pair_c6_tri: Option<&[(Real, Real, Real)]>,
    c6_source: &AtmC6Source<'_>,
    safe_powers: bool,
    variational_gradient: bool,
    collect_atomwise: bool,
) -> Vec<ChunkAccum> {
    let cutoff2 = cutoff * cutoff;
    let (s9, neg_alp_3) = match *species_damp {
        SpeciesDampingTable::Rational { s9, alp, .. } => (s9, -alp / 3.0),
        SpeciesDampingTable::Screened { s9, .. } => (s9, 0.0),
    };
    run_chunks(nchunks, total_work, |chunk_idx| {
        let mut acc = ChunkAccum::new::<GRAD>(nat, collect_atomwise);
        let t_start = chunk_idx * task_stride;
        let t_end = (t_start + task_stride).min(tasks.len());

        for task in &tasks[t_start..t_end] {
            let i = task.center;
            let row_i = &rows[i];
            let zi = element_indices[i];

            for (jrow_idx, grp_j) in row_i.groups.iter().enumerate() {
                let img_j_lo = grp_j.start.max(task.j_start);
                let img_j_hi = grp_j.end.min(task.j_end);
                if img_j_lo >= img_j_hi {
                    continue;
                }
                let j = grp_j.atom;
                let zj = element_indices[j];
                let row_j = &rows[j];
                let sc6_ij = grp_j.sc6;
                let qa_ij = grp_j.qa;
                let qb_ij = grp_j.qb;

                for img_j in img_j_lo..img_j_hi {
                    let jtr = row_i.tr[img_j];
                    let vij = row_i.v[img_j];
                    let a = row_i.r2[img_j];
                    let a2 = a * a;
                    let ir_ij = row_i.ir[img_j];
                    let ir2_ij = row_i.ir2[img_j];
                    let edge_ij = row_i.damp_edge[img_j];
                    let six_edge_ij = 6.0 * edge_ij;
                    let scale_ij = if GRAD && !row_i.damp_scale.is_empty() {
                        row_i.damp_scale[img_j]
                    } else {
                        0.0
                    };
                    let sw_ij = if SMOOTH { row_i.sw[img_j] } else { 1.0 };
                    let dswr_ij = if SMOOTH { row_i.dswr[img_j] } else { 0.0 };

                    for grp_k in &row_i.groups[..=jrow_idx] {
                        let k = grp_k.atom;
                        let zk = element_indices[k];
                        let sc6_ik = grp_k.sc6;
                        let qa_ik = grp_k.qa;
                        let qb_ik = grp_k.qb;

                        let (sc6_jk, qa_jk, qb_jk) = if let Some(tri) = pair_c6_tri {
                            let cached = tri[j * (j + 1) / 2 + k];
                            if cached.0 != 0.0 {
                                cached
                            } else {
                                c6_source.pair_factors::<GRAD>(j, k)
                            }
                        } else {
                            c6_source.pair_factors::<GRAD>(j, k)
                        };

                        let triple = triple_scale(i, j, k);
                        let gradient_triple = if variational_gradient { triple } else { 1.0 };
                        let c9 = -s9 * sc6_ij * sc6_ik * sc6_jk;

                        for img_k in grp_k.start..grp_k.end {
                            let ktr = row_i.tr[img_k];
                            let vik = row_i.v[img_k];
                            let vjk = [vik[0] - vij[0], vik[1] - vij[1], vik[2] - vij[2]];
                            let c = dot3(vjk, vjk);
                            if c > cutoff2 || c < Real::EPSILON {
                                continue;
                            }

                            let b = row_i.r2[img_k];
                            let ir_ik = row_i.ir[img_k];
                            let ir2_ik = row_i.ir2[img_k];
                            let edge_ik = row_i.damp_edge[img_k];
                            let sw_ik = if SMOOTH { row_i.sw[img_k] } else { 1.0 };

                            // Look up precomputed `(j, k, ktr - jtr)` edge if available!
                            let cached_jk = diff_tr.and_then(|dt| {
                                let t_diff = dt[jtr * nt + ktr];
                                if t_diff == usize::MAX {
                                    return None;
                                }
                                let idx = row_j.lookup[t_diff * (j + 1) + k];
                                (idx != u32::MAX).then_some(idx as usize)
                            });

                            let (ir_jk, ir2_jk, edge_jk, scale_jk, sw_jk, dswr_jk, jk_safe) =
                                if let Some(idx) = cached_jk {
                                    (
                                        row_j.ir[idx],
                                        row_j.ir2[idx],
                                        row_j.damp_edge[idx],
                                        if GRAD && !row_j.damp_scale.is_empty() {
                                            row_j.damp_scale[idx]
                                        } else {
                                            0.0
                                        },
                                        if SMOOTH { row_j.sw[idx] } else { 1.0 },
                                        if SMOOTH { row_j.dswr[idx] } else { 0.0 },
                                        true,
                                    )
                                } else {
                                    let r_jk = c.sqrt();
                                    let ir = 1.0 / r_jk;
                                    let (sw, dsw) = if SMOOTH {
                                        smooth_cutoff(r_jk, cutoff, cutoff_width)
                                    } else {
                                        (1.0, 0.0)
                                    };
                                    if SMOOTH && sw == 0.0 && dsw == 0.0 {
                                        continue;
                                    }
                                    let (edge, scale, safe) =
                                        species_damp.pair_damping::<GRAD>(zj, zk, r_jk, ir);
                                    (ir, ir * ir, edge, scale, sw, dsw * ir, safe)
                                };

                            let ir1 = ir_ij * (ir_ik * ir_jk);
                            let ir2 = ir1 * ir1;
                            let ir3 = ir2 * ir1;
                            let angf = 0.375 * ir3 * ir2;

                            let s_bc = b + c;
                            let d_bc = b - c;
                            let d2_bc = d_bc * d_bc;
                            let ang = angf * (a2 - d2_bc) * (s_bc - a) + ir3;

                            let (fdmp0, ang_sc_ij, ang_sc_ik, ang_sc_jk) = match *species_damp {
                                SpeciesDampingTable::Rational {
                                    nsp,
                                    alp,
                                    ref r0,
                                    ..
                                } => {
                                    let cralp = if safe_powers && jk_safe {
                                        six_edge_ij * (edge_ik * edge_jk)
                                    } else {
                                        let r0_prod = r0[zi * nsp + zj]
                                            * r0[zi * nsp + zk]
                                            * r0[zj * nsp + zk];
                                        6.0 * atm_rational_power(r0_prod * ir1, alp)
                                    };
                                    let f0 = 1.0 / (1.0 + cralp);
                                    if GRAD {
                                        let ang_sc = ang * ((neg_alp_3 * cralp) * f0);
                                        (f0, ang_sc, ang_sc, ang_sc)
                                    } else {
                                        (f0, 0.0, 0.0, 0.0)
                                    }
                                }
                                SpeciesDampingTable::Screened { .. } => {
                                    let f0 = edge_ij * (edge_ik * edge_jk);
                                    if GRAD {
                                        (
                                            f0,
                                            ang * scale_ij,
                                            ang * row_i.damp_scale[img_k],
                                            ang * scale_jk,
                                        )
                                    } else {
                                        (f0, 0.0, 0.0, 0.0)
                                    }
                                }
                            };

                            let sw_prod = if SMOOTH { sw_ij * sw_ik * sw_jk } else { 1.0 };
                            let c9_fd0 = c9 * fdmp0;
                            let de0 = c9_fd0 * ang;
                            let d_e = de0 * sw_prod * triple;
                            acc.energy -= d_e;
                            if collect_atomwise {
                                let eat = d_e * (1.0 / 3.0);
                                acc.energies[i] -= eat;
                                acc.energies[j] -= eat;
                                acc.energies[k] -= eat;
                            }

                            if GRAD {
                                let s_ac = a + c;
                                let d_ac = a - c;
                                let d2_ac = d_ac * d_ac;
                                let s_ab = a + b;
                                let d_ab = a - b;
                                let d2_ab = d_ab * d_ab;

                                let dang_ij = dang_from_sd(a, s_bc, d2_bc, angf);
                                let dang_ik = dang_from_sd(b, s_ac, d2_ac, angf);
                                let dang_jk = dang_from_sd(c, s_ab, d2_ab, angf);

                                let c9_fd0_sw = c9_fd0 * sw_prod;
                                let mut pref_ij = c9_fd0_sw * (-dang_ij + ang_sc_ij) * ir2_ij;
                                let mut pref_ik = c9_fd0_sw * (-dang_ik + ang_sc_ik) * ir2_ik;
                                let mut pref_jk = c9_fd0_sw * (-dang_jk + ang_sc_jk) * ir2_jk;
                                if SMOOTH {
                                    pref_ij -= de0 * dswr_ij * (sw_ik * sw_jk);
                                    pref_ik -= de0 * row_i.dswr[img_k] * (sw_ij * sw_jk);
                                    pref_jk -= de0 * dswr_jk * (sw_ij * sw_ik);
                                }

                                let gij = [pref_ij * vij[0], pref_ij * vij[1], pref_ij * vij[2]];
                                let gik = [pref_ik * vik[0], pref_ik * vik[1], pref_ik * vik[2]];
                                let gjk = [pref_jk * vjk[0], pref_jk * vjk[1], pref_jk * vjk[2]];

                                for c_axis in 0..3 {
                                    acc.gradient[i][c_axis] -=
                                        gradient_triple * (gij[c_axis] + gik[c_axis]);
                                    acc.gradient[j][c_axis] +=
                                        gradient_triple * (gij[c_axis] - gjk[c_axis]);
                                    acc.gradient[k][c_axis] +=
                                        gradient_triple * (gik[c_axis] + gjk[c_axis]);
                                }
                                if SIGMA {
                                    for r_axis in 0..3 {
                                        for c_axis in 0..3 {
                                            acc.sigma[r_axis][c_axis] += triple
                                                * (gij[r_axis] * vij[c_axis]
                                                    + gik[r_axis] * vik[c_axis]
                                                    + gjk[r_axis] * vjk[c_axis]);
                                        }
                                    }
                                }
                                let half_de = -0.5 * d_e;
                                acc.dedcn[i] += half_de * (qa_ij + qa_ik);
                                acc.dedcn[j] += half_de * (qb_ij + qa_jk);
                                acc.dedcn[k] += half_de * (qb_ik + qb_jk);
                            }
                        }
                    }
                }
            }
        }
        acc
    })
}
