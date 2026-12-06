//! Density-fitting (RI) integrals: 3-center `(μν|P)` and 2-center `(P|Q)`
//! Coulomb integrals over a main basis plus an auxiliary fitting basis.
//!
//! Both reduce to the existing 4-center Coulomb kernels by attaching a **unit
//! `s` dummy** to the auxiliary index: a zero-exponent, coefficient-1 `s`
//! primitive is the constant function `1`, so
//!
//! ```text
//!   (μν|P) = (μν|P·1ₛ)        (P|Q) = (P·1ₛ|Q·1ₛ)
//! ```
//!
//! *exactly* (no limit is taken — the Gaussian-product machinery is evaluated
//! at `α = 0`, where every pair quantity is finite: the pair exponent is
//! `ζ = α_P + 0 = α_P`, the prefactor `K = exp(0) = 1`, and the pair center is
//! the aux center itself). The dummy is exempt from primitive normalization
//! (see [`Shell::primitive_coeff`]). Both ERI engines (OS/HGP and Rys) divide
//! only by *pair* exponent sums, never by an individual primitive exponent, so
//! the zero-exponent index is safe in either.
//!
//! The public surface mirrors the 4-center family: dense + `_with(Engine)`
//! variants, kind-aware spherical sizes, row-major blocks with the **last
//! index fastest**, an aux-side Schwarz bound, and a parallel-ready
//! [`Eri3cBuilder`] with the same partition/fill contract as
//! [`crate::EriBuilder`].

use crate::engine::os_eri::{self, PairStore, ShellPairData, ShellRef};
use crate::integrals::{
    quartet_into_scratch, quartet_into_scratch_pair_store, quartet_into_scratch_pairs, Engine,
    QuartetScratch,
};
use crate::multipole::{
    shell_multipole_moments, shell_pair_multipole_moments, CartesianMomentLayout,
};
use crate::shell::{Basis, Shell};
use crate::IntegralError;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

mod md_j;
mod metric;
pub use md_j::{HermiteAxis, HermiteClassWork, HermiteJ};
pub use metric::{
    DensityFitCertificate, MetricCholeskySnapshot, MetricFactor, MetricInversePredictorSnapshot,
    MetricRegularization, MetricSolve,
};

mod storage;
use storage::{
    retained_pass_diagnostics, RijBlockSparseF32Block, RijBlockSparseF32Store, StoredRijValues,
    RI_MICROTILE_COLUMNS, RI_MICROTILE_ROWS, RI_PREDICTOR_F32_OFFSET_FLAG,
    RI_PREDICTOR_OFFSET_MASK, RI_PREDICTOR_RESIDUAL_VALUES_PER_WORD,
};
pub use storage::{
    DensityFittingStoredState, RijPredictorSnapshot, RijStorageCertificate, RijStoragePrecision,
    StoredRijTensor,
};

mod basis;
mod builder;
mod contract;
mod near_far;
mod occupied;
pub use near_far::{RiNearFarPassDiagnostics, RiNearFarPlan};

mod predictor;
mod replay;
pub use replay::RiReplayCache;
use replay::RiReplayTaskMut;

mod storage_build;
mod stored;
mod streaming;
mod topology;
pub use topology::RiStreamingTopology;
use topology::{
    RiActiveStreamingWork, RiAdmittedAuxiliaryShells, RiGeneralContractionRun, RiPrimitivePairPlan,
    RI_TOPOLOGY_MASK_BITS,
};

const RI_PRIMITIVE_PRESELECTION_RATIO: f64 = 0.01;

fn collect_streaming_tasks_with_worker_limit<I, S, Init, F, T>(
    tasks: Vec<I>,
    workers: usize,
    initialize: Init,
    execute: F,
) -> Vec<T>
where
    I: Send,
    S: Send,
    Init: Fn() -> S + Send + Sync,
    F: Fn(&mut S, I) -> T + Send + Sync,
    T: Send,
{
    if tasks.is_empty() {
        return Vec::new();
    }
    #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
    let workers = 1;
    let worker_count = workers.max(1).min(tasks.len());
    if worker_count == 1 {
        let mut state = initialize();
        return tasks
            .into_iter()
            .map(|task| execute(&mut state, task))
            .collect();
    }
    if worker_count < rayon::current_num_threads() {
        let minimum_tasks = tasks.len().div_ceil(worker_count);
        tasks
            .into_par_iter()
            .with_min_len(minimum_tasks)
            .map_init(initialize, execute)
            .collect()
    } else {
        tasks
            .into_par_iter()
            .map_init(initialize, execute)
            .collect()
    }
}

fn collect_weighted_streaming_tasks_with_worker_limit<I, S, Init, F, T>(
    mut tasks: Vec<(u64, I)>,
    workers: usize,
    initialize: Init,
    execute: F,
) -> Vec<T>
where
    I: Send,
    S: Send,
    Init: Fn() -> S + Send + Sync,
    F: Fn(&mut S, I) -> T + Send + Sync,
    T: Send,
{
    if tasks.is_empty() {
        return Vec::new();
    }
    #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
    let workers = 1;
    let worker_count = workers.max(1).min(tasks.len());
    tasks.sort_unstable_by_key(|(weight, _)| std::cmp::Reverse(*weight));
    if worker_count == 1 {
        let mut state = initialize();
        return tasks
            .into_iter()
            .map(|(_, task)| execute(&mut state, task))
            .collect();
    }
    if worker_count >= rayon::current_num_threads() {
        return tasks
            .into_par_iter()
            .map_init(initialize, |state, (_, task)| execute(state, task))
            .collect();
    }

    let mut buckets = (0..worker_count).map(|_| Vec::new()).collect::<Vec<_>>();
    let mut bucket_weights = vec![0u64; worker_count];
    for (weight, task) in tasks {
        let bucket = bucket_weights
            .iter()
            .enumerate()
            .min_by_key(|&(index, &load)| (load, index))
            .map_or(0, |(index, _)| index);
        bucket_weights[bucket] = bucket_weights[bucket].saturating_add(weight);
        buckets[bucket].push(task);
    }
    buckets
        .into_par_iter()
        .map(|bucket| {
            let mut state = initialize();
            bucket
                .into_iter()
                .map(|task| execute(&mut state, task))
                .collect::<Vec<_>>()
        })
        .flatten()
        .collect()
}

fn squared_distance(left: [f64; 3], right: [f64; 3]) -> f64 {
    (0..3).map(|axis| (left[axis] - right[axis]).powi(2)).sum()
}

fn gaussian_3c_overlap_1d_table(
    maximum_powers: [usize; 3],
    exponents: [f64; 3],
    centers: [f64; 3],
) -> Vec<f64> {
    let exponent_sum = exponents.iter().sum::<f64>();
    debug_assert!(exponent_sum > 0.0);
    let product_center_shifts = [
        (exponents[1] * (centers[1] - centers[0]) + exponents[2] * (centers[2] - centers[0]))
            / exponent_sum,
        (exponents[0] * (centers[0] - centers[1]) + exponents[2] * (centers[2] - centers[1]))
            / exponent_sum,
        (exponents[0] * (centers[0] - centers[2]) + exponents[1] * (centers[1] - centers[2]))
            / exponent_sum,
    ];
    let separation_exponent = (exponents[0] * exponents[1] * (centers[0] - centers[1]).powi(2)
        + exponents[0] * exponents[2] * (centers[0] - centers[2]).powi(2)
        + exponents[1] * exponents[2] * (centers[1] - centers[2]).powi(2))
        / exponent_sum;
    let gaussian_factor = (-separation_exponent).exp();
    let maximum_moment = maximum_powers.iter().sum::<usize>();
    let mut moments = vec![0.0; maximum_moment + 1];
    moments[0] = (std::f64::consts::PI / exponent_sum).sqrt();
    for degree in (2..=maximum_moment).step_by(2) {
        moments[degree] = (degree - 1) as f64 * moments[degree - 2] / (2.0 * exponent_sum);
    }
    let mut values = Vec::with_capacity(
        (maximum_powers[0] + 1) * (maximum_powers[1] + 1) * (maximum_powers[2] + 1),
    );
    for powers_i in 0..=maximum_powers[0] {
        for powers_j in 0..=maximum_powers[1] {
            for powers_p in 0..=maximum_powers[2] {
                let mut polynomial_integral = 0.0;
                for degree_i in 0..=powers_i {
                    let coefficient_i = binomial(powers_i, degree_i)
                        * product_center_shifts[0].powi((powers_i - degree_i) as i32);
                    for degree_j in 0..=powers_j {
                        let coefficient_j = binomial(powers_j, degree_j)
                            * product_center_shifts[1].powi((powers_j - degree_j) as i32);
                        for degree_p in 0..=powers_p {
                            polynomial_integral += coefficient_i
                                * coefficient_j
                                * binomial(powers_p, degree_p)
                                * product_center_shifts[2].powi((powers_p - degree_p) as i32)
                                * moments[degree_i + degree_j + degree_p];
                        }
                    }
                }
                values.push(gaussian_factor * polynomial_integral);
            }
        }
    }
    values
}

fn binomial(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    (0..k).fold(1.0, |value, index| {
        value * (n - index) as f64 / (index + 1) as f64
    })
}

/// The unit `s` dummy at `center`: one zero-exponent primitive, coefficient 1,
/// i.e. the constant function `1` (normalization-exempt; see module docs).
/// Shared with the density-fitting gradient builders in `grad.rs`.
pub(crate) fn unit_s(center: [f64; 3]) -> Shell {
    Shell::new(0, center, vec![0.0], vec![1.0]).expect("unit s dummy shell is always valid")
}

fn ri_shell_ref<'a>(shell: &'a Shell, coefficients: &'a [f64]) -> ShellRef<'a> {
    ShellRef {
        center: shell.center(),
        l: shell.l(),
        exps: shell.exponents(),
        coeffs: coefficients,
    }
}

/// Exact streamed RI evaluates each retained shell triple twice per Coulomb
/// update. For `Auto`, prefer the four-lane OS/HGP entry whenever that entry
/// supports the angular class: its lockstep recurrence amortizes the class
/// construction even for classes the one-quartet selector would send to Rys.
/// An explicitly forced Rys engine remains forced.
#[inline]
const fn streaming_batch4_eligible(engine: Engine, ne: usize, nf: usize) -> bool {
    matches!(engine, Engine::Auto | Engine::OsHgp) && ne <= 6 && nf <= 6
}

/// PySCF `pyscf/lib/vhf/optimizer.c`:
/// `CVHFnr3c2e_vj_pass{1,2}_prescreen`.
///
/// Both passes first apply the density-independent Schwarz cutoff and then
/// the `4 * qijkl * dm_cond` cutoff. Pass 1 supplies the AO-shell density
/// maximum; pass 2 supplies the auxiliary-shell coefficient maximum.
#[inline]
fn pyscf_vj_prescreen(q_product: f64, dm_cond: f64, tau: f64) -> bool {
    q_product > tau && 4.0 * q_product * dm_cond > tau
}

/// A reusable plan for assembling the dense 3-center tensor `(ij|P)` —
/// row-major `[nao, nao, naux]`, `P` fastest — in parallel over canonical
/// **bra shell-pairs** of the main basis, with no in-crate threading runtime.
///
/// Same contract as [`crate::EriBuilder`]: [`Eri3cBuilder::partition`] slices
/// the caller's buffer into one `naux` row slab per `(μ, ν)` AO pair via
/// `chunks_exact_mut` (provably disjoint `&mut` views, no `unsafe`), and hands
/// each canonical bra-pair `(i ≥ j)` exactly the rows it owns — the `(i, j)`
/// band and, when `i ≠ j`, the `(j, i)` band. A driver (e.g. rayon at the call
/// site) fills the returned tasks concurrently with [`Eri3cBuilder::fill`];
/// chemx's existing LPT dispatch over [`crate::EriBuilder`] tasks carries over
/// unchanged.
///
/// Unlike the 4-center builder there is no bra↔ket exchange to trade away: the
/// only symmetry is the bra swap `(μν|P) = (νμ|P)`, so each canonical bra-pair
/// evaluates every aux shell once and writes both orderings.
///
/// # Example — serial
/// ```
/// use integral::{Basis, Shell};
/// let main = Basis::new(vec![
///     Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
///     Shell::new(1, [0.1, 0.0, 0.0], vec![0.6], vec![1.0]).unwrap(),
/// ]);
/// let aux = Basis::new(vec![
///     Shell::new(0, [0.0, 0.0, 0.0], vec![1.2], vec![1.0]).unwrap(),
/// ]);
/// let b = main.eri_3c_builder(&aux);
/// let tensor = b.build();
/// assert_eq!(tensor.len(), main.nao() * main.nao() * aux.nao());
/// ```
#[derive(Debug)]
pub struct Eri3cBuilder<'b> {
    main: &'b [Shell],
    aux: &'b [Shell],
    engine: Engine,
    /// Output-AO offset of each main-basis shell (function-space).
    offs: Vec<usize>,
    /// `n_func` of each main-basis shell.
    nfunc: Vec<usize>,
    /// Total main-basis output AOs.
    nao: usize,
    /// Aux-shell AO offsets and total aux AOs.
    aux_offs: Vec<usize>,
    naux: usize,
    /// Aux-shell Cartesian offsets and total Cartesian auxiliary functions.
    aux_cart_offs: Vec<usize>,
    naux_cart: usize,
    /// Effective contraction coefficients per shell (`d_i · N(α_i, l)`).
    eff: Vec<Vec<f64>>,
    aux_eff: Vec<Vec<f64>>,
    /// Cached `c2s` transform per shell (`None` = Cartesian).
    c2s: Vec<Option<Vec<f64>>>,
    aux_c2s: Vec<Option<Vec<f64>>>,
    /// One unit-`s` dummy per aux shell, at that shell's center.
    dummies: Vec<Shell>,
    /// Canonical main-basis shell pairs `(i ≥ j)`, the parallel grain.
    pairs: Vec<(usize, usize)>,
    /// Exact certificate routes initialize their unscreened auxiliary schedule
    /// on first use. Streamed SCF uses only the packed screened plan.
    aux_dummy_pair_data: OnceLock<Vec<ShellPairData>>,
    replay_identity: u64,
}

fn replay_identity_mix(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(1_099_511_628_211);
}

fn replay_builder_identity(main: &[Shell], aux: &[Shell], engine: Engine) -> u64 {
    let mut hash = 14_695_981_039_346_656_037u64;
    replay_identity_mix(
        &mut hash,
        match engine {
            Engine::Auto => 0,
            Engine::OsHgp => 1,
            Engine::Rys => 2,
        },
    );
    for (basis_tag, shells) in [(0x4d_u64, main), (0x41_u64, aux)] {
        replay_identity_mix(&mut hash, basis_tag);
        replay_identity_mix(&mut hash, shells.len() as u64);
        for shell in shells {
            replay_identity_mix(&mut hash, shell.l() as u64);
            replay_identity_mix(&mut hash, shell.kind() as u64);
            for value in shell.center() {
                replay_identity_mix(&mut hash, value.to_bits());
            }
            replay_identity_mix(&mut hash, shell.exponents().len() as u64);
            for &value in shell.exponents() {
                replay_identity_mix(&mut hash, value.to_bits());
            }
            for &value in shell.coefficients() {
                replay_identity_mix(&mut hash, value.to_bits());
            }
        }
    }
    hash
}

fn ri_topology_identity(builder_identity: u64, tau: f64, mask: &[u64]) -> u64 {
    let mut hash = 14_695_981_039_346_656_037u64;
    replay_identity_mix(&mut hash, builder_identity);
    replay_identity_mix(&mut hash, tau.to_bits());
    replay_identity_mix(&mut hash, mask.len() as u64);
    for &word in mask {
        replay_identity_mix(&mut hash, word);
    }
    hash
}

/// Exact occupied-index contraction of the three-center RI tensor.
///
/// Values are stored row-major as `T[P,mu,i]`, with the occupied index
/// contiguous.  This is the matrix-free Coulomb-response carrier used by the
/// molecular RKS Newton action:
///
/// `T[P,mu,i] = sum_nu (mu nu|P) C_occ[nu,i]`.
///
/// It deliberately retains neither `(mu nu|P)` nor an `nao * nao` response
/// matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct OccupiedRijTransform {
    values: Vec<f64>,
    nao: usize,
    naux: usize,
    nocc: usize,
}

#[derive(Debug, Clone, Copy)]
struct PackedPairRow {
    packed_pair: usize,
    i: usize,
    j: usize,
    a: usize,
    b: usize,
}

#[allow(clippy::too_many_arguments)]
fn quantize_whitened_predictor_batch(
    rows: &[PackedPairRow],
    whitened_batch: &[f64],
    naux: usize,
    auxiliary_tile_count: usize,
    scales_per_tile: usize,
    leading_limit: f64,
    residual_limit: f64,
    tile_payload_word_offsets: &[u32],
    tile_residual_word_offsets: &[u32],
    tile_scales: &mut [f32],
    tile_residual_scales: &mut [f32],
    payload_words: &mut [u32],
    residual_payload_words: &mut [u32],
) {
    for (batch_pair, row) in rows.iter().enumerate() {
        let pair_offset = batch_pair * naux;
        let pair_tile = row.packed_pair / RI_MICROTILE_ROWS;
        let tile_row = row.packed_pair % RI_MICROTILE_ROWS;
        for auxiliary_tile in 0..auxiliary_tile_count {
            let auxiliary_start = auxiliary_tile * RI_MICROTILE_COLUMNS;
            let columns = (naux - auxiliary_start).min(RI_MICROTILE_COLUMNS);
            let tile = pair_tile * auxiliary_tile_count + auxiliary_tile;
            let scale_index = tile * scales_per_tile + tile_row;
            let mut maximum = 0.0_f64;
            for column in 0..columns {
                maximum = maximum.max(whitened_batch[pair_offset + auxiliary_start + column].abs());
            }
            let scale = if maximum == 0.0 {
                0.0
            } else {
                (maximum / leading_limit) as f32
            };
            tile_scales[scale_index] = scale;
            let mut residual_maximum = 0.0_f64;
            for column in 0..columns {
                let exact = whitened_batch[pair_offset + auxiliary_start + column];
                let leading = if scale == 0.0 {
                    0.0
                } else {
                    (exact / f64::from(scale))
                        .round()
                        .clamp(-leading_limit, leading_limit)
                        * f64::from(scale)
                };
                residual_maximum = residual_maximum.max((exact - leading).abs());
            }
            let residual_scale = if residual_maximum == 0.0 {
                0.0
            } else {
                (residual_maximum / residual_limit) as f32
            };
            tile_residual_scales[scale_index] = residual_scale;

            for column in 0..columns {
                let exact = whitened_batch[pair_offset + auxiliary_start + column];
                let leading_quantized = if scale == 0.0 {
                    0_i16
                } else {
                    (exact / f64::from(scale))
                        .round()
                        .clamp(-leading_limit, leading_limit) as i16
                };
                let leading = f64::from(leading_quantized) * f64::from(scale);
                let residual_quantized = if residual_scale == 0.0 {
                    0_i32
                } else {
                    ((exact - leading) / f64::from(residual_scale))
                        .round()
                        .clamp(-residual_limit, residual_limit) as i32
                };
                let linear = tile_row * columns + column;
                let payload_start = tile_payload_word_offsets[tile] as usize;
                let word = &mut payload_words[payload_start + linear / 2];
                if linear & 1 == 0 {
                    *word = (*word & 0xffff_0000) | u32::from(leading_quantized as u16);
                } else {
                    *word = (*word & 0x0000_ffff) | (u32::from(leading_quantized as u16) << 16);
                }
                let residual_start = tile_residual_word_offsets[tile] as usize;
                let residual_word = &mut residual_payload_words
                    [residual_start + linear / RI_PREDICTOR_RESIDUAL_VALUES_PER_WORD];
                let shift = (linear % RI_PREDICTOR_RESIDUAL_VALUES_PER_WORD) * 8;
                *residual_word |= ((residual_quantized & 0xff) as u32) << shift;
            }
        }
    }
}

#[derive(Default)]
struct SplitRiScratch {
    batch4: RijBatch4Scratch,
    cart_density: Vec<f64>,
    class_density: Vec<f64>,
    aux_cart: Vec<f64>,
    aux_cart_error: Vec<f64>,
    cart_j: Vec<f64>,
    cart_j_error: Vec<f64>,
    auxiliary_groups: Vec<([usize; 4], usize)>,
    scalar_auxiliary: Vec<usize>,
    auxiliary_buckets: Vec<((usize, usize), Vec<usize>)>,
    direct_auxiliary: Vec<usize>,
    /// General-contraction run buffers (see [`RiGeneralContractionRun`]):
    /// the union admission mask, per-member Cartesian density/J arenas, one
    /// member's transpose-HRR weights, and the per-primitive combined
    /// weights fed to the run kernel.
    run_union_mask: Vec<u64>,
    run_cart_density: Vec<f64>,
    run_cart_j: Vec<f64>,
    run_member_weights: Vec<f64>,
    run_pair_weights: Vec<f64>,
}

struct RiReplayBatchItem {
    key: (usize, usize, usize, usize),
    shell: usize,
    column: usize,
}

#[derive(Default)]
struct RijBatch4Scratch {
    scalar: QuartetScratch,
    batch: os_eri::EriBatch4Scratch,
    blocks: [Vec<f64>; 4],
    // Reused across shell pairs; destinations retain the original panel layout.
    replay_pending: Vec<RiReplayBatchItem>,
}

impl SplitRiScratch {
    fn resize_cart_density(&mut self, len: usize) {
        if self.cart_density.len() < len {
            self.cart_density.resize(len, 0.0);
        }
    }

    fn resize_aux_cart(&mut self, len: usize) {
        if self.aux_cart.len() < len {
            self.aux_cart.resize(len, 0.0);
        }
        if self.aux_cart_error.len() < len {
            self.aux_cart_error.resize(len, 0.0);
        }
    }

    fn resize_cart_j(&mut self, len: usize) {
        if self.cart_j.len() < len {
            self.cart_j.resize(len, 0.0);
        }
        if self.cart_j_error.len() < len {
            self.cart_j_error.resize(len, 0.0);
        }
    }
}

#[inline]
fn shell_transform_entry(
    transform: Option<&[f64]>,
    ncart: usize,
    output: usize,
    cart: usize,
) -> f64 {
    match transform {
        Some(transform) => transform[output * ncart + cart],
        None => f64::from(output == cart),
    }
}

struct PackedBra3cFill<'o> {
    bra: (usize, usize),
    rows: Vec<&'o mut [f64]>,
}

struct F32PredictorPairFill<'o> {
    a: usize,
    b: usize,
    auxiliary_tiles: Vec<&'o mut [u32]>,
}

struct F32PredictorBra3cFill<'o> {
    bra: (usize, usize),
    rows: Vec<F32PredictorPairFill<'o>>,
}

/// One unit of parallel 3-center work: the `(μ, ν)` output rows owned by a
/// single canonical bra-pair `(i, j)`, handed out by [`Eri3cBuilder::partition`].
/// Distinct tasks borrow disjoint regions of the same buffer, so a driver may
/// fill them across threads with no synchronisation ([`Eri3cBuilder::fill`]).
#[derive(Debug)]
pub struct Bra3cFill<'o> {
    bra: (usize, usize),
    /// Slabs for rows `(μ∈i, ν∈j)`, row-major `(a, b)` → index `a·n_j + b`;
    /// each slab is the `naux`-long `P` row of that `(μ, ν)`.
    ij_band: Vec<&'o mut [f64]>,
    /// Slabs for rows `(μ∈j, ν∈i)`, row-major `(b, a)` → index `b·n_i + a`.
    /// Empty when `i == j`.
    ji_band: Vec<&'o mut [f64]>,
}

/// Outcome of a screened 3-center density-fitting sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DensityFittingScreeningStats {
    /// Total canonical main-basis bra shell-pair by auxiliary shell triples
    /// considered by one 3-center sweep.
    pub shell_triples_total: usize,
    /// Shell triples skipped by the Schwarz bound.
    pub shell_triples_skipped: usize,
    /// The screening threshold `tau` used.
    pub tau: f64,
}

impl DensityFittingScreeningStats {
    /// Fraction of shell triples skipped, in `[0, 1]`.
    #[must_use]
    pub fn skipped_fraction(&self) -> f64 {
        if self.shell_triples_total == 0 {
            0.0
        } else {
            self.shell_triples_skipped as f64 / self.shell_triples_total as f64
        }
    }
}

/// Diagnostics for one bounded RI-J three-center pass.
///
/// A "block" is one canonical main shell pair by auxiliary shell triple,
/// counted once regardless of whether a small byte budget makes its AO rows
/// cross a physical batch boundary.  This is the same logical work unit used
/// by [`DensityFittingScreeningStats`] and the backend Coulomb diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DensityFittingPassDiagnostics {
    /// Three-center shell blocks that were evaluated.
    pub blocks_evaluated: usize,
    /// Three-center shell blocks skipped by the pass-specific dynamic bound.
    pub blocks_skipped: usize,
    /// Number of materialized packed-pair batches.  Zero on the zero-cache path.
    pub batches: usize,
    /// Packed AO-pair rows that fit the caller's byte budget.
    ///
    /// Zero selects the zero-cache shell-block contraction.
    pub pair_batch_capacity: usize,
    /// Largest number of packed AO-pair rows materialized at once.
    pub max_batch_pairs: usize,
    /// Largest materialized three-center block in bytes.
    pub max_batch_bytes: usize,
    /// Caller-supplied byte budget for the three-center block.
    pub byte_budget: usize,
    /// Screening threshold used by this pass.
    pub tau: f64,
    /// Whether pass 1 contracted a density difference onto a previously
    /// published full-current auxiliary RHS.
    pub delta_density: bool,
    /// Number of persistent-scratch workers that traversed this pass.
    pub worker_count: usize,
    /// Selected shell blocks published into the replay cache during this pass.
    pub cache_fills: usize,
    /// Active shell blocks consumed from an already published replay payload.
    pub cache_hits: usize,
    /// Complete resident replay-cache allocation visible to this pass.
    pub cache_resident_bytes: usize,
    /// Published replay-cache blocks after this pass.
    pub cache_ready_blocks: usize,
}

impl DensityFittingPassDiagnostics {
    fn new(tau: f64, byte_budget: usize, pair_batch_capacity: usize) -> Self {
        Self {
            blocks_evaluated: 0,
            blocks_skipped: 0,
            batches: 0,
            pair_batch_capacity,
            max_batch_pairs: 0,
            max_batch_bytes: 0,
            byte_budget,
            tau,
            delta_density: false,
            worker_count: 1,
            cache_fills: 0,
            cache_hits: 0,
            cache_resident_bytes: 0,
            cache_ready_blocks: 0,
        }
    }

    /// Total shell blocks considered by this pass.
    #[must_use]
    pub fn blocks_total(&self) -> usize {
        self.blocks_evaluated + self.cache_hits + self.blocks_skipped
    }

    /// Whether this pass used the no-`[batch,naux]` zero-cache path.
    #[must_use]
    pub fn zero_cache(&self) -> bool {
        self.pair_batch_capacity == 0
    }
}

/// Diagnostics for the two streamed passes of one RI-J Coulomb build.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DensityFittingStreamingDiagnostics {
    /// Density-to-auxiliary pass:
    /// `rho[P,set] += B[pair,P] * Dpacked[pair,set]`.
    pub pass1: DensityFittingPassDiagnostics,
    /// Auxiliary-to-packed-J pass:
    /// `J[pair,set] += B[pair,P] * c[P,set]`.
    pub pass2: DensityFittingPassDiagnostics,
}

/// Coherent output of a bounded two-pass RI-J build for one density batch.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityFittingStreamingState {
    /// Auxiliary right-hand side `q[P,set] = Σ_pair B[pair,P] D[pair,set]`.
    pub rhs: Vec<f64>,
    /// Metric solution `c[P,set]`, where `(P|Q)c[Q,set] = q[P,set]`.
    pub coefficients: Vec<f64>,
    /// Packed Coulomb matrices `J[pair,set]`.
    pub packed_j: Vec<f64>,
    /// Per-pass streaming and screening diagnostics.
    pub diagnostics: DensityFittingStreamingDiagnostics,
}

impl Bra3cFill<'_> {
    /// The canonical bra shell-pair `(i, j)` (`i ≥ j`) this task fills.
    #[must_use]
    pub fn bra(&self) -> (usize, usize) {
        self.bra
    }
}

/// Take the slab for output `row`, asserting it has not already been claimed
/// (a double-claim would violate the disjointness contract).
fn claim_row<'o>(slabs: &mut [Option<&'o mut [f64]>], row: usize) -> &'o mut [f64] {
    slabs[row]
        .take()
        .expect("output row claimed by two bra-pairs (disjointness violated)")
}

#[inline]
fn next_up_nonnegative(value: f64) -> f64 {
    if value == 0.0 || !value.is_finite() {
        value
    } else {
        f64::from_bits(value.to_bits() + 1)
    }
}

#[inline]
fn next_down_positive(value: f64) -> f64 {
    if value == 0.0 || !value.is_finite() {
        value
    } else {
        f64::from_bits(value.to_bits() - 1)
    }
}

#[inline]
fn f32_upper_from_nonnegative_f64(value: f64) -> f32 {
    debug_assert!(value >= 0.0 && !value.is_nan());
    let rounded = value as f32;
    if !rounded.is_finite() || f64::from(rounded) >= value {
        rounded
    } else {
        f32::from_bits(rounded.to_bits() + 1)
    }
}

#[inline]
fn upper_add(left: f64, right: f64) -> f64 {
    if left == 0.0 {
        right
    } else if right == 0.0 {
        left
    } else {
        next_up_nonnegative(left + right)
    }
}

#[inline]
fn upper_mul(left: f64, right: f64) -> f64 {
    if left == 0.0 || right == 0.0 {
        0.0
    } else {
        let product = left * right;
        if product == 0.0 {
            f64::from_bits(1)
        } else {
            next_up_nonnegative(product)
        }
    }
}

fn rounding_gamma(operations: usize) -> f64 {
    let numerator = upper_mul(operations as f64, f64::EPSILON * 0.5);
    if numerator >= 1.0 {
        f64::INFINITY
    } else {
        let denominator = next_down_positive(1.0 - numerator);
        next_up_nonnegative(numerator / denominator)
    }
}

#[inline]
fn upper_sqrt(value: f64) -> f64 {
    next_up_nonnegative(value.sqrt())
}

fn component_l2_upper_bound(values: &[f64]) -> f64 {
    let mut square = 0.0;
    for &value in values {
        square = upper_add(square, upper_mul(value, value));
    }
    upper_sqrt(square)
}

#[cfg(test)]
mod streamed_split_tests;
