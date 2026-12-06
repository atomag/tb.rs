//! Batched grid-point Coulomb matrices: [`Basis::grid_coulomb`] and the
//! kernel-selectable [`Basis::grid_coulomb_kernel`].
//!
//! Semi-numerical exchange (COSX) needs, for a batch of grid points `{r_g}`,
//! the one-index Coulomb matrices `A^g_{μν} = ⟨μ| 1/|r−r_g| |ν⟩`. Each point is
//! expressible as a single-point [`Basis::nuclear`] call, but that re-walks all
//! shell pairs (Gaussian products, prefactors, recurrence bookkeeping) per
//! point. Here the shell-pair work is hoisted out of the point loop
//! ([`crate::engine::os::GridCoulombPair`]) and the points run in the **inner**
//! dimension, so thousands of points amortize one pass over the pairs.
//!
//! Range-separated COSX additionally needs the **long-range** matrices
//! `⟨μ| erf(ω·|r−r_g|)/|r−r_g| |ν⟩`: [`Basis::grid_coulomb_kernel`] accepts an
//! [`EriKernel`] and shares the same hoisted pair structure — the attenuation
//! enters only through the 0th-order Boys ladder
//! (`F_m(T) → s^{m+1/2}·F_m(sT)`, `s = ω²/(ρ+ω²)`; see
//! [`crate::engine::os::GridCoulombPair::eval_erf_into`]).

mod forces;
pub use forces::GridForcePlan;
#[cfg(feature = "pcm")]
mod pcm;
mod potential;
pub use potential::GridCoulombPotential;
mod response;
use crate::engine::os::{GridCoulombPair, GridCoulombScratch, GridPacket, GRID_LANES};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

use crate::integrals::{check_erf_omega, effective_coeffs, place_block, to_func_1e};
use crate::shell::{Basis, Shell};
use crate::EriKernel;

impl Basis {
    /// Prepare `sum(mu,nu) D[mu,nu] <mu|1/r|nu>` without an AO matrix per point.
    /// The row-major density may be nonsymmetric; both off-diagonal blocks are
    /// included explicitly. Cartesian and spherical shells share this path.
    ///
    /// # Panics
    /// If the density is not a finite `nao * nao` array.
    pub fn grid_coulomb_potential(&self, density: &[f64]) -> GridCoulombPotential {
        GridCoulombPotential::new(self, density)
    }

    /// Per-grid-point Coulomb matrices `A^g_{μν} = ⟨μ| 1/|r−r_g| |ν⟩`, one
    /// dense `nao × nao` matrix per point.
    ///
    /// Output layout: row-major `[g][μ][ν]` — the point index `g` is slowest,
    /// so `&out[g·nao²..(g+1)·nao²]` is the `g`-th matrix (`nao = `
    /// [`Basis::nao`]; spherical shells contribute their `2l+1` components).
    ///
    /// # Sign convention
    /// `A^g` is the **positive** kernel `⟨μ| 1/|r−r_g| |ν⟩` — the bare Coulomb
    /// potential of a unit *positive* charge, with **no** `−Z` attraction sign.
    /// [`Basis::nuclear`] includes that sign, so per point
    /// `A^g == −nuclear(&[(r_g, 1.0)])`, element for element.
    ///
    /// Each `A^g` is symmetric (Hermitian, real basis): off-diagonal shell
    /// blocks are mirrored from one evaluation (exactly equal across the
    /// diagonal); diagonal shell blocks carry the usual round-off-level
    /// kernel asymmetry, exactly as in [`Basis::nuclear`].
    #[must_use]
    pub fn grid_coulomb(&self, points: &[[f64; 3]]) -> Vec<f64> {
        let nao = self.nao();
        let mut out = vec![0.0; points.len() * nao * nao];
        self.grid_coulomb_into(points, &mut out);
        out
    }

    /// [`Basis::grid_coulomb`] into a caller-provided buffer — the **parallel
    /// seam**: a driver splits its grid into point sub-ranges and calls this
    /// concurrently on disjoint `(points, out)` chunks (the method takes
    /// `&self`; the builder is `Send + Sync`). Every element of `out` is
    /// assigned, so the buffer need not be zeroed.
    ///
    /// Layout and sign convention as [`Basis::grid_coulomb`]; the two are
    /// identical (this is the implementation).
    ///
    /// # Panics
    /// If `out.len() != points.len() · nao²`.
    pub fn grid_coulomb_into(&self, points: &[[f64; 3]], out: &mut [f64]) {
        self.grid_kernel_into(points, None, false, out);
    }

    /// Like [`Basis::grid_coulomb`] but over the chosen [`EriKernel`] — the
    /// range-separated COSX ingredient.
    ///
    /// - [`EriKernel::Coulomb`] routes to the [`Basis::grid_coulomb`] code path
    ///   itself: the output is **bit-identical**.
    /// - [`EriKernel::Erf`]`{ omega }` evaluates the **long-range** matrices
    ///   `A^g_{μν} = ⟨μ| erf(ω·|r−r_g|)/|r−r_g| |ν⟩` (same positive-kernel
    ///   convention — equivalently, the plain-Coulomb matrices of a normalized
    ///   *Gaussian* charge of exponent `ω²` at `r_g`, since the potential of
    ///   that charge is exactly `erf(ωr)/r`).
    ///
    /// Layout (`[g][μ][ν]` row-major), symmetry, and the supported angular
    /// momenta (every `l ≤ `[`crate::engine::os::MAX_L`], like
    /// [`Basis::nuclear`]) are identical to [`Basis::grid_coulomb`].
    ///
    /// # Panics
    /// Panics if `k` is `Erf { omega }` with `ω ≤ 0`, NaN, or infinite.
    #[must_use]
    pub fn grid_coulomb_kernel(&self, points: &[[f64; 3]], k: EriKernel) -> Vec<f64> {
        let nao = self.nao();
        let mut out = vec![0.0; points.len() * nao * nao];
        self.grid_coulomb_kernel_into(points, k, &mut out);
        out
    }

    /// [`Basis::grid_coulomb_kernel`] into a caller-provided buffer — the same
    /// parallel-partition contract as [`Basis::grid_coulomb_into`] (every
    /// element of `out` is assigned; disjoint point sub-ranges may be filled
    /// concurrently). [`EriKernel::Coulomb`] is bit-identical to
    /// [`Basis::grid_coulomb_into`].
    ///
    /// # Panics
    /// If `out.len() != points.len() · nao²`, or if `k` is `Erf { omega }`
    /// with `ω ≤ 0`, NaN, or infinite.
    pub fn grid_coulomb_kernel_into(&self, points: &[[f64; 3]], k: EriKernel, out: &mut [f64]) {
        match k {
            EriKernel::Coulomb => self.grid_kernel_into(points, None, false, out),
            EriKernel::Erf { omega } => {
                check_erf_omega(omega);
                self.grid_kernel_into(points, Some(omega), false, out);
            }
            EriKernel::Erfc { omega } => {
                crate::integrals::check_erfc_omega(omega);
                self.grid_kernel_into(points, Some(omega), true, out);
            }
        }
    }

    /// Apply the weighted full-range and long-range potentials to one AO vector per point.
    /// Input and output use row-major `[point, ao]` order. The output is overwritten.
    /// The shell blocks are contracted before the next block is evaluated.
    pub fn grid_exchange_action(
        &self,
        points: &[[f64; 3]],
        input: &[f64],
        output: &mut [f64],
        weights: [f64; 2],
        omega: f64,
    ) {
        let plan = GridExchangePlan::new(self, 0);
        let block = plan.block(points, 0);
        plan.contract_block(
            &block,
            &plan.all_columns(),
            input,
            1,
            output,
            weights,
            omega,
            &mut BlockScratch::default(),
        );
    }

    /// Shared batched-grid body: `omega = None` is the Coulomb kernel (the
    /// only kernel-dependent operation is the per-point Boys-ladder call
    /// inside [`GridCoulombPair`], so this path is bit-identical to the
    /// pre-kernel implementation), `Some(ω)` the erf-attenuated one.
    fn grid_kernel_into(
        &self,
        points: &[[f64; 3]],
        omega: Option<f64>,
        complementary: bool,
        out: &mut [f64],
    ) {
        let nao = self.nao();
        let mm = nao * nao;
        assert_eq!(
            out.len(),
            points.len() * mm,
            "grid_coulomb output buffer must be n_points · nao² = {} elements",
            points.len() * mm
        );
        let offs = self.offsets();
        let shells = self.shells();
        let eff: Vec<Vec<f64>> = shells.iter().map(effective_coeffs).collect();
        let mut scratch = GridCoulombScratch::default();
        // Shell pairs outer, grid points inner: all pair-only work (Gaussian
        // products, prefactors, recurrence plan, HRR combination) is computed
        // once per canonical pair and reused for every point.
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate().take(si + 1) {
                let data = pair_data(sa, sb, &eff[si], &eff[sj]);
                let pair =
                    (!data.primitives.is_empty()).then(|| grid_pair(sa, sb, &data.primitives));
                let (na, nb) = (sa.n_cart(), sb.n_cart());
                let (naf, nbf) = (sa.n_func(), sb.n_func());
                for (g, &c) in points.iter().enumerate() {
                    let mut block = vec![0.0; na * nb];
                    // A pair without a surviving primitive is exactly zero here.
                    match (&pair, omega, complementary) {
                        (None, _, _) => {}
                        (Some(pair), None, _) => pair.eval_into(c, &mut scratch, &mut block),
                        (Some(pair), Some(w), false) => {
                            pair.eval_erf_into(c, w, &mut scratch, &mut block)
                        }
                        (Some(pair), Some(w), true) => {
                            pair.eval_erfc_into(c, w, &mut scratch, &mut block)
                        }
                    }
                    let fb = to_func_1e(block, sa, sb);
                    let mat = &mut out[g * mm..(g + 1) * mm];
                    place_block(mat, nao, offs[si], offs[sj], &fb, nbf);
                    if si != sj {
                        // Mirror the block across the diagonal: A^g is
                        // symmetric, so the (j, i) block is the transpose.
                        for a in 0..naf {
                            for b in 0..nbf {
                                mat[(offs[sj] + b) * nao + offs[si] + a] = fb[a * nbf + b];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Primitive pairs below this envelope are dropped from every grid-pair path.
const PRIM_CUTOFF: f64 = 1e-14;

/// The primitive pairs of one shell pair that survive [`PRIM_CUTOFF`], with the
/// peak and total charge of their positive Coulomb envelope and its charge center.
struct PairData {
    primitives: Vec<(f64, f64, f64)>,
    peak: f64,
    charge: f64,
    center: [f64; 3],
}

/// Energy, action, response, force and Hessian all use this one primitive set.
/// A primitive pair is dropped when
/// `transform(a) transform(b) |c_a c_b| radial(la, alpha) radial(lb, beta) (4 pi / p) exp(-mu R^2)`
/// is below [`PRIM_CUTOFF`]. The peak and charge estimates bound each monomial
/// times half its Gaussian by its radial maximum; the remaining Gaussian has a
/// known total charge and peak Coulomb potential. The same positive envelope
/// dominates the attenuated Coulomb kernel.
fn pair_data(a: &Shell, b: &Shell, ca: &[f64], cb: &[f64]) -> PairData {
    let distance: f64 = (0..3)
        .map(|k| (a.center()[k] - b.center()[k]).powi(2))
        .sum();
    let scale = transform(a) * transform(b);
    let mut data = PairData {
        primitives: Vec::with_capacity(ca.len() * cb.len()),
        peak: 0.,
        charge: 0.,
        center: [0.; 3],
    };
    for (&alpha, &left) in a.exponents().iter().zip(ca) {
        for (&beta, &right) in b.exponents().iter().zip(cb) {
            let p = alpha + beta;
            let mu = alpha * beta / p;
            let amplitude =
                scale * (left * right).abs() * radial(a.l(), alpha) * radial(b.l(), beta);
            if amplitude * (4. * std::f64::consts::PI / p) * (-mu * distance).exp() < PRIM_CUTOFF {
                continue;
            }
            let half = amplitude * (-0.5 * mu * distance).exp();
            let charge = half * (2. * std::f64::consts::PI / p).powf(1.5);
            data.peak += half * (4. * std::f64::consts::PI / p);
            data.charge += charge;
            for k in 0..3 {
                data.center[k] += charge * (alpha * a.center()[k] + beta * b.center()[k]) / p;
            }
            data.primitives.push((alpha, beta, left * right));
        }
    }
    let charge = data.charge;
    if charge > 0. {
        data.center = data.center.map(|x| x / charge);
    }
    data
}

/// Profile sample counts of PySCF 2.13.1 `SGXData._build_integral_bounds`
/// (`bound_algo = "sample_pos"`, `_nrad = 32`, `_nquad = 200`).
const NRAD: usize = 32;
const NQUAD: usize = 200;
/// Directions per radius, as PySCF `SGXsample_ints` sets `ncross = nquad / nlin + 1`.
const NDIR: usize = NQUAD / NRAD + 1;

/// Radius `k` of a profile with length scale `width`: PySCF `get_interp_rad`
/// (`lib/vhf/nr_sgx_direct.c`), `0.5 width (exp(0.1 k) - 1)`.
fn profile_radius(width: f64, k: usize) -> f64 {
    0.5 * width * ((0.1 * k as f64).exp() - 1.)
}

/// Unit direction `m` on profile radius `k >= 1`. With a pair axis the first two
/// directions are `+axis` and `-axis`; the rest are interleaved points of one
/// Fibonacci spiral, so every radius samples all polar bands.
fn profile_direction(axis: Option<[f64; 3]>, k: usize, m: usize) -> [f64; 3] {
    let aligned = usize::from(axis.is_some()) * 2;
    if let Some(axis) = axis.filter(|_| m < 2) {
        let sign = if m == 0 { 1. } else { -1. };
        return axis.map(|x| sign * x);
    }
    let count = (NDIR - aligned) * (NRAD - 1);
    let t = (m - aligned) * (NRAD - 1) + k - 1;
    let z = 1. - 2. * (t as f64 + 0.5) / count as f64;
    let rho = (1. - z * z).max(0.).sqrt();
    let phi = t as f64 * std::f64::consts::PI * (3. - 5f64.sqrt());
    [rho * phi.cos(), rho * phi.sin(), z]
}

/// The recurrence of a shell pair with at least one surviving primitive pair.
fn grid_pair(a: &Shell, b: &Shell, primitives: &[(f64, f64, f64)]) -> GridCoulombPair {
    GridCoulombPair::new(a.l(), b.l(), a.center(), b.center(), primitives)
}

fn exchange_pair(a: &Shell, b: &Shell, primitives: &[(f64, f64, f64)]) -> GridCoulombPair {
    let mut pair = grid_pair(a, b, primitives);
    pair.transform_outputs(a, b);
    pair
}

#[derive(Debug)]
struct ExchangePair {
    i: usize,
    j: usize,
    /// Charge center of the positive envelope.
    center: [f64; 3],
    /// `charge / peak` of the envelope, the radial length scale of the profile.
    width: f64,
    charge: f64,
    /// Non-increasing outward potential profile on [`profile_radius`]; zero until sampled.
    profile: [f64; NRAD],
    recurrence: Option<Box<GridCoulombPair>>,
}

/// The sampled profile of one significant shell pair on one grid block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairEstimate {
    /// Directory index.
    pub index: u32,
    pub i: usize,
    pub j: usize,
    /// `Q`: the sampled potential profile at the block box for the sampled kernel weights.
    pub profile: f64,
}

/// Counts for one [`GridExchangePlan::contract_block`] or
/// [`GridExchangePlan::contract_screened`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlockWork {
    /// Significant shell pairs visited.
    pub visited: usize,
    /// Visited pairs that evaluated at least one point.
    pub kept: usize,
    /// Point-shell-pair integral packets evaluated.
    pub evaluated: usize,
    /// Point-shell-pairs skipped in screened sub-blocks.
    pub screened: usize,
    /// Screened (sub-block, pair) terms.
    pub omitted: usize,
}

/// Integral screening inputs of one block contraction.
struct Screen<'a> {
    /// Quadrature weights of the block points.
    quadrature: &'a [f64],
    /// `Xc_max = max_{g in c, mu} |X_g,mu| sqrt|w_g|` of every sub-block.
    bras: &'a [f64],
    tolerance: f64,
}

const UNLISTED: u32 = u32::MAX;

/// Packed AO columns of one grid block. Listed shells are ascending and occupy
/// consecutive packed columns. Field columns exist only for admitted shells; the
/// others hold a zero field and receive action.
#[derive(Clone, Debug, Default)]
pub struct BlockColumns {
    shells: Vec<u32>,
    offsets: Vec<u32>,
    admitted: Vec<bool>,
    /// Listing position of every shell, or [`UNLISTED`].
    slot: Vec<u32>,
    /// `[packed start, AO start, length]` of merged runs of listed and of admitted shells.
    runs: Vec<[usize; 3]>,
    field_runs: Vec<[usize; 3]>,
    width: usize,
    field_width: usize,
    reached: Vec<u32>,
}

impl BlockColumns {
    /// Packed width of every listed shell.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Packed width of the admitted shells.
    pub fn field_width(&self) -> usize {
        self.field_width
    }

    /// `(packed, AO)` column ranges of the listed shells.
    pub fn runs(
        &self,
    ) -> impl Iterator<Item = (std::ops::Range<usize>, std::ops::Range<usize>)> + '_ {
        self.runs.iter().map(|&[p, a, n]| (p..p + n, a..a + n))
    }

    /// `(packed, AO)` column ranges of the admitted shells.
    pub fn field_runs(
        &self,
    ) -> impl Iterator<Item = (std::ops::Range<usize>, std::ops::Range<usize>)> + '_ {
        self.field_runs
            .iter()
            .map(|&[p, a, n]| (p..p + n, a..a + n))
    }

    fn clear(&mut self, nsh: usize) {
        self.slot.resize(nsh, UNLISTED);
        for &s in &self.shells {
            self.slot[s as usize] = UNLISTED;
        }
        self.shells.clear();
        self.offsets.clear();
        self.admitted.clear();
        self.runs.clear();
        self.field_runs.clear();
        self.width = 0;
        self.field_width = 0;
    }

    /// Append shell `s` (above every listed shell) with AO columns `ao..ao + len`.
    fn push(&mut self, s: usize, ao: usize, len: usize, admitted: bool) {
        fn merge(runs: &mut Vec<[usize; 3]>, packed: usize, ao: usize, len: usize) {
            match runs.last_mut() {
                Some(last) if last[0] + last[2] == packed && last[1] + last[2] == ao => {
                    last[2] += len
                }
                _ => runs.push([packed, ao, len]),
            }
        }
        self.slot[s] = self.shells.len() as u32;
        self.shells.push(s as u32);
        self.offsets.push(self.width as u32);
        self.admitted.push(admitted);
        merge(&mut self.runs, self.width, ao, len);
        if admitted {
            merge(&mut self.field_runs, self.width, ao, len);
            self.field_width += len;
        }
        self.width += len;
    }
}

/// Reusable work arrays of [`GridExchangePlan::contract_block`].
#[derive(Default)]
pub struct BlockScratch {
    coulomb: GridCoulombScratch,
    functions: Vec<f64>,
    ladder: Vec<[f64; 4]>,
    theta: Vec<[f64; 4]>,
    lanes: Vec<[f64; 4]>,
    packet: GridPacket,
    active: Vec<usize>,
    /// `[point][listed shell]` largest field magnitudes, the `[sub-block][listed shell]`
    /// maxima of the same magnitudes times `sqrt|w_g|`, and the block maxima.
    point_field: Vec<f64>,
    sub_field: Vec<f64>,
    shell_field: Vec<f64>,
    /// Box corners of each sub-block.
    boxes: Vec<([f64; 3], [f64; 3])>,
    /// Kept sub-blocks for the current pair.
    kept: Vec<bool>,
}

impl BlockScratch {
    /// Reserve the screening arrays for the largest block a worker can receive.
    pub fn for_block(basis: &Basis, points: usize) -> Self {
        let shells = basis.shells().len();
        let sub_blocks = points.div_ceil(GridExchangePlan::SUB_BLOCK);
        Self {
            active: Vec::with_capacity(points),
            point_field: Vec::with_capacity(points * shells),
            sub_field: Vec::with_capacity(sub_blocks * shells),
            shell_field: Vec::with_capacity(shells),
            boxes: Vec::with_capacity(sub_blocks),
            kept: Vec::with_capacity(sub_blocks),
            ..Self::default()
        }
    }
}

#[derive(Debug)]
pub struct GridExchangePlan {
    owner: std::sync::Arc<()>,
    basis: Basis,
    coefficients: Vec<Vec<f64>>,
    offsets: Vec<usize>,
    /// Significant shell pairs `i >= j` only.
    pairs: Vec<ExchangePair>,
    /// For each shell, its significant partners and their directory index, both directions.
    partners: Vec<Vec<(u32, u32)>>,
    /// Kernel weights and range-separation parameter of the sampled profiles.
    kernel: Option<([f64; 2], f64)>,
    bytes: usize,
}

impl GridExchangePlan {
    /// Points per screening sub-block: two integral packets.
    pub const SUB_BLOCK: usize = 2 * GRID_LANES;

    /// Per-worker screening arrays for a block of `points` points.
    pub fn screen_bytes(basis: &Basis, points: usize) -> usize {
        let nsh = basis.shells().len();
        let nsub = points.div_ceil(Self::SUB_BLOCK);
        points * nsh * 8
            + nsub * (nsh * 8 + std::mem::size_of::<([f64; 3], [f64; 3])>() + 1)
            + nsh * 8
    }

    pub fn base_bytes(basis: &Basis) -> usize {
        let shells = basis.shells();
        let count = shells.len() * (shells.len() + 1) / 2;
        // Directory entries and both partner directions at their upper bound.
        count * (std::mem::size_of::<ExchangePair>() + 2 * std::mem::size_of::<(u32, u32)>())
            + shells
                .iter()
                .map(Shell::l)
                .max()
                .map_or(0, GridCoulombPair::schedule_bytes)
            + shells
                .iter()
                .map(|s| {
                    std::mem::size_of::<Shell>()
                        + std::mem::size_of::<Vec<f64>>()
                        + 8
                        + s.n_prim() * 32
                })
                .sum::<usize>()
    }

    pub fn new(basis: &Basis, budget: usize) -> Self {
        let shells = basis.shells();
        let coefficients: Vec<_> = shells.iter().map(effective_coeffs).collect();
        let offsets = basis.offsets();
        let mut bytes = Self::base_bytes(basis);
        let mut pairs = Vec::new();
        let mut partners = vec![Vec::new(); shells.len()];
        for (i, a) in shells.iter().enumerate() {
            for (j, b) in shells[..=i].iter().enumerate() {
                let data = pair_data(a, b, &coefficients[i], &coefficients[j]);
                if data.primitives.is_empty() {
                    continue;
                }
                let recurrence = if bytes < budget {
                    let pair = exchange_pair(a, b, &data.primitives);
                    let size = pair.storage_bytes();
                    (size <= budget - bytes).then(|| {
                        bytes += size;
                        Box::new(pair)
                    })
                } else {
                    None
                };
                let index = pairs.len() as u32;
                partners[i].push((j as u32, index));
                if i != j {
                    partners[j].push((i as u32, index));
                }
                pairs.push(ExchangePair {
                    i,
                    j,
                    center: data.center,
                    width: data.charge / data.peak,
                    charge: data.charge,
                    profile: [0.; NRAD],
                    recurrence,
                });
            }
        }
        Self {
            owner: std::sync::Arc::new(()),
            basis: basis.clone(),
            coefficients,
            offsets,
            pairs,
            partners,
            kernel: None,
            bytes,
        }
    }

    pub fn storage_bytes(&self) -> usize {
        self.bytes
    }

    /// Size of the triangular shell-pair directory, significant or not.
    pub fn pair_count(&self) -> usize {
        let n = self.basis.shells().len();
        n * (n + 1) / 2
    }

    /// The surviving primitive pairs of a directory entry.
    fn primitives(&self, item: &ExchangePair) -> Vec<(f64, f64, f64)> {
        pair_primitives(&self.basis, &self.coefficients, item)
    }

    /// Sample the position-dependent point-potential profile of every significant
    /// pair for the kernel `weights[0] / r + weights[1] erf(omega r) / r`, following
    /// PySCF 2.13.1 `bound_algo = "sample_pos"` (`SGXData._build_integral_bounds`,
    /// `SGXsample_ints`). Radius `k` of a pair is [`profile_radius`] with the pair's
    /// envelope `charge / peak` as width, the counterpart of PySCF's
    /// norm-over-central-potential width; each radius around the charge center
    /// samples [`NDIR`] directions, and the largest component magnitude is kept.
    /// The profile is then made non-increasing outward. The profiles are estimates,
    /// not bounds. Resampling the same kernel does nothing.
    pub fn sample_profiles(&mut self, weights: [f64; 2], omega: f64) {
        let omega = if weights[1] != 0. {
            check_erf_omega(omega);
            omega
        } else {
            0.
        };
        if self.kernel == Some((weights, omega)) {
            return;
        }
        let (basis, coefficients) = (&self.basis, &self.coefficients);
        let sample = |item: &mut ExchangePair, scratch: &mut (GridCoulombScratch, Vec<f64>)| {
            let (coulomb, values) = scratch;
            let shells = basis.shells();
            let (a, b) = (&shells[item.i], &shells[item.j]);
            let owned;
            let pair = match item.recurrence.as_deref() {
                Some(pair) => pair,
                None => {
                    owned = exchange_pair(a, b, &pair_primitives(basis, coefficients, item));
                    &owned
                }
            };
            let separation: [f64; 3] = std::array::from_fn(|k| b.center()[k] - a.center()[k]);
            let length = separation.iter().map(|x| x * x).sum::<f64>().sqrt();
            let axis = (length > 1e-16).then(|| separation.map(|x| x / length));
            values.resize(a.n_func() * b.n_func(), 0.);
            let mut profile = [0_f64; NRAD];
            for (k, slot) in profile.iter_mut().enumerate() {
                let r = profile_radius(item.width, k);
                for m in 0..if k == 0 { 1 } else { NDIR } {
                    let direction = if k == 0 {
                        [0.; 3]
                    } else {
                        profile_direction(axis, k, m)
                    };
                    let point = std::array::from_fn(|x| item.center[x] + r * direction[x]);
                    pair.weighted_into(point, weights, omega, coulomb, values);
                    *slot = values.iter().fold(*slot, |acc, v| acc.max(v.abs()));
                }
            }
            for k in (0..NRAD - 1).rev() {
                profile[k] = profile[k].max(profile[k + 1]);
            }
            item.profile = profile;
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        self.pairs
            .par_iter_mut()
            .for_each_init(Default::default, |scratch, item| sample(item, scratch));
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        {
            let mut scratch = Default::default();
            for item in &mut self.pairs {
                sample(item, &mut scratch);
            }
        }
        self.kernel = Some((weights, omega));
    }

    /// The shell index belongs to the geometry. The former per-block index grant
    /// is accepted for compatibility with callers that construct grid blocks.
    pub fn block(&self, points: &[[f64; 3]], _budget: usize) -> GridExchangeBlock {
        self.point_block(BlockPoints::Owned(points.to_vec()))
    }

    /// Retain a grid range without copying contiguous point coordinates.
    pub fn shared_block(
        &self,
        coords: std::sync::Arc<ndarray::Array2<f64>>,
        range: std::ops::Range<usize>,
    ) -> GridExchangeBlock {
        assert_eq!(coords.ncols(), 3);
        assert!(range.start <= range.end && range.end <= coords.nrows());
        let points = if coords.as_slice().is_some() {
            BlockPoints::Shared(coords, range)
        } else {
            BlockPoints::Owned(
                range
                    .map(|g| [coords[[g, 0]], coords[[g, 1]], coords[[g, 2]]])
                    .collect(),
            )
        };
        self.point_block(points)
    }

    fn point_block(&self, points: BlockPoints) -> GridExchangeBlock {
        let mut lower = [f64::INFINITY; 3];
        let mut upper = [f64::NEG_INFINITY; 3];
        for point in points.iter() {
            for k in 0..3 {
                lower[k] = lower[k].min(point[k]);
                upper[k] = upper[k].max(point[k]);
            }
        }

        GridExchangeBlock {
            owner: self.owner.clone(),
            points,
            lower,
            upper,
        }
    }

    /// `Q`: the profile at the largest sampled radius not beyond the distance from
    /// the pair center to the box `lower..upper`. Beyond the last radius the profile
    /// is capped by the envelope charge over the distance times `kernel`.
    fn box_estimate(item: &ExchangePair, lower: &[f64; 3], upper: &[f64; 3], kernel: f64) -> f64 {
        let d2: f64 = (0..3)
            .map(|k| {
                let x = item.center[k];
                (lower[k] - x).max(x - upper[k]).max(0.).powi(2)
            })
            .sum();
        let d = d2.sqrt();
        let last = NRAD - 1;
        let mut k = ((10. * (1. + 2. * d / item.width).ln()).floor() as usize).min(last);
        while k > 0 && profile_radius(item.width, k) > d {
            k -= 1;
        }
        if k == last && d > 0. {
            item.profile[last].min(kernel * item.charge / d)
        } else {
            item.profile[k]
        }
    }

    /// List every shell, all admitted: the full AO layout.
    pub fn all_columns(&self) -> BlockColumns {
        let shells = self.basis.shells();
        let mut columns = BlockColumns::default();
        columns.clear(shells.len());
        for (s, shell) in shells.iter().enumerate() {
            columns.push(s, self.offsets[s], shell.n_func(), true);
        }
        columns
    }

    /// List the ascending `admitted` shells and every partner they reach through
    /// a significant pair.
    pub fn reach_columns(&self, columns: &mut BlockColumns, admitted: &[u32]) {
        debug_assert!(admitted.windows(2).all(|w| w[0] < w[1]));
        let shells = self.basis.shells();
        columns.clear(shells.len());
        // The slot array marks admitted (1) and reached (0) shells before listing.
        let mut reached = std::mem::take(&mut columns.reached);
        reached.clear();
        for &s in admitted {
            columns.slot[s as usize] = 1;
            reached.push(s);
        }
        for &s in admitted {
            for &(t, _) in &self.partners[s as usize] {
                if columns.slot[t as usize] == UNLISTED {
                    columns.slot[t as usize] = 0;
                    reached.push(t);
                }
            }
        }
        reached.sort_unstable();
        for &s in &reached {
            let s = s as usize;
            let admitted = columns.slot[s] == 1;
            columns.push(s, self.offsets[s], shells[s].n_func(), admitted);
        }
        columns.reached = reached;
    }

    /// Visit every significant pair with its sampled profile at the block box.
    /// The profiles must be sampled. No integral is evaluated.
    pub fn pair_estimates(&self, block: &GridExchangeBlock, mut visit: impl FnMut(PairEstimate)) {
        assert!(std::sync::Arc::ptr_eq(&self.owner, &block.owner));
        let (weights, _) = self
            .kernel
            .expect("COSX pair estimates require sampled pair profiles");
        let kernel = weights[0].abs() + weights[1].abs();
        for (index, item) in self.pairs.iter().enumerate() {
            visit(PairEstimate {
                index: index as u32,
                i: item.i,
                j: item.j,
                profile: Self::box_estimate(item, &block.lower, &block.upper, kernel),
            });
        }
    }

    /// Contract the weighted full-range and long-range point integrals into
    /// every spin set at once. `fields` and `actions` are `[nset][point][packed
    /// column]` in the `columns` layout, and the actions are overwritten. Each
    /// significant shell pair with a nonzero field is visited once and its
    /// integral packet evaluated once. Nothing is skipped except an exactly zero
    /// field. Every partner of an admitted shell must be listed.
    #[allow(clippy::too_many_arguments)]
    pub fn contract_block(
        &self,
        block: &GridExchangeBlock,
        columns: &BlockColumns,
        fields: &[f64],
        nset: usize,
        actions: &mut [f64],
        weights: [f64; 2],
        omega: f64,
        scratch: &mut BlockScratch,
    ) -> BlockWork {
        self.contract(
            block, columns, fields, nset, actions, weights, omega, None, scratch,
        )
    }

    /// [`Self::contract_block`] with the psi4 COSX integral test (`COSX_INTS_TOLERANCE`)
    /// per sub-block of [`Self::SUB_BLOCK`] points. A visited pair `(i, j)` skips
    /// sub-block `c` when
    ///   `Q(c) max(F_c,i, F_c,j) Xc_max < tolerance`,
    /// with `Q(c)` the sampled pair profile at the sub-block box, `F_c,k` the largest
    /// `sqrt|w_g| |F_g,mu|` over the points of `c`, the functions of shell `k` and the
    /// spin sets, and `Xc_max = bras[c]`. `F` carries `sqrt|w|` as psi4's field
    /// `X D` does. The profiles must be sampled; they are estimates, not bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn contract_screened(
        &self,
        block: &GridExchangeBlock,
        columns: &BlockColumns,
        fields: &[f64],
        nset: usize,
        actions: &mut [f64],
        weights: [f64; 2],
        omega: f64,
        quadrature: &[f64],
        bras: &[f64],
        tolerance: f64,
        scratch: &mut BlockScratch,
    ) -> BlockWork {
        let screen = Screen {
            quadrature,
            bras,
            tolerance,
        };
        self.contract(
            block,
            columns,
            fields,
            nset,
            actions,
            weights,
            omega,
            Some(screen),
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn contract(
        &self,
        block: &GridExchangeBlock,
        columns: &BlockColumns,
        fields: &[f64],
        nset: usize,
        actions: &mut [f64],
        weights: [f64; 2],
        omega: f64,
        screen: Option<Screen<'_>>,
        scratch: &mut BlockScratch,
    ) -> BlockWork {
        const SUB: usize = GridExchangePlan::SUB_BLOCK;
        assert!(std::sync::Arc::ptr_eq(&self.owner, &block.owner));
        let points: &[[f64; 3]] = &block.points;
        let np = points.len();
        let width = columns.width;
        let shells = self.basis.shells();
        let nsub = np.div_ceil(SUB);
        assert!(nset >= 1, "grid exchange needs at least one spin set");
        assert_eq!(fields.len(), nset * np * width);
        assert_eq!(actions.len(), fields.len());
        if let Some(screen) = &screen {
            assert_eq!(screen.quadrature.len(), np, "COSX screening weights");
            assert_eq!(screen.bras.len(), nsub, "COSX sub-block AO maxima");
        }
        if weights[1] != 0. {
            check_erf_omega(omega);
        }
        actions.fill(0.);
        let mut work = BlockWork::default();
        if np == 0 {
            return work;
        }
        let listed = columns.shells.len();
        let BlockScratch {
            coulomb,
            functions,
            ladder,
            theta,
            lanes,
            packet,
            active,
            point_field,
            sub_field,
            shell_field,
            boxes,
            kept,
            ..
        } = scratch;
        // `f_gk`: the largest field magnitude on listed shell `k` at point `g` over the spin sets.
        point_field.clear();
        point_field.resize(np * listed, 0.);
        for set in 0..nset {
            for g in 0..np {
                let row = &fields[(set * np + g) * width..(set * np + g + 1) * width];
                let norms = &mut point_field[g * listed..(g + 1) * listed];
                for (k, norm) in norms.iter_mut().enumerate() {
                    if !columns.admitted[k] {
                        continue;
                    }
                    let off = columns.offsets[k] as usize;
                    let len = shells[columns.shells[k] as usize].n_func();
                    *norm = row[off..off + len]
                        .iter()
                        .fold(*norm, |m, v| m.max(v.abs()));
                }
            }
        }
        shell_field.clear();
        shell_field.resize(listed, 0.);
        for row in point_field.chunks_exact(listed) {
            for (m, &v) in shell_field.iter_mut().zip(row) {
                *m = m.max(v);
            }
        }
        let screen = screen.map(|screen| {
            let (kernel, _) = self
                .kernel
                .expect("COSX screening requires sampled pair profiles");
            let kernel = kernel[0].abs() + kernel[1].abs();
            // `F_c,k = max_{g in c} sqrt|w_g| f_gk`.
            sub_field.clear();
            sub_field.resize(nsub * listed, 0.);
            for (g, row) in point_field.chunks_exact(listed).enumerate() {
                let root = screen.quadrature[g].abs().sqrt();
                let maxima = &mut sub_field[(g / SUB) * listed..(g / SUB + 1) * listed];
                for (m, &v) in maxima.iter_mut().zip(row) {
                    *m = m.max(root * v);
                }
            }
            boxes.clear();
            for chunk in points.chunks(SUB) {
                let mut lower = [f64::INFINITY; 3];
                let mut upper = [f64::NEG_INFINITY; 3];
                for point in chunk {
                    for k in 0..3 {
                        lower[k] = lower[k].min(point[k]);
                        upper[k] = upper[k].max(point[k]);
                    }
                }
                boxes.push((lower, upper));
            }
            (kernel, screen)
        });
        kept.resize(nsub, true);
        kept.fill(true);
        let shell_field = shell_field.as_slice();
        let visits = columns
            .shells
            .iter()
            .enumerate()
            .filter(|&(slot, _)| shell_field[slot] > 0.)
            .flat_map(|(_, &shell)| {
                self.partners[shell as usize]
                    .iter()
                    .filter_map(move |&(other, index)| {
                        let slot = columns.slot[other as usize];
                        // Visit pairs with two active fields from the larger shell.
                        (other <= shell || slot == UNLISTED || shell_field[slot as usize] == 0.)
                            .then_some(index)
                    })
            });
        for index in visits {
            work.visited += 1;
            let item = &self.pairs[index as usize];
            let (i, j) = (item.i, item.j);
            let (ki, kj) = (columns.slot[i] as usize, columns.slot[j] as usize);
            debug_assert!(ki < listed && kj < listed, "unlisted COSX partner shell");
            if let Some((kernel, screen)) = &screen {
                for (c, (lower, upper)) in boxes.iter().enumerate() {
                    let field = sub_field[c * listed + ki].max(sub_field[c * listed + kj]);
                    let omitted = field > 0.
                        && Self::box_estimate(item, lower, upper, *kernel) * field * screen.bras[c]
                            < screen.tolerance;
                    kept[c] = field > 0. && !omitted;
                    if omitted {
                        work.omitted += 1;
                        work.screened += SUB.min(np - c * SUB);
                    }
                }
            }
            active.clear();
            active.extend((0..np).filter(|&g| {
                kept[g / SUB] && point_field[g * listed + ki].max(point_field[g * listed + kj]) > 0.
            }));
            if active.is_empty() {
                continue;
            }
            work.kept += 1;
            work.evaluated += active.len();
            let (a, b) = (&shells[i], &shells[j]);
            let (na, nb) = (a.n_func(), b.n_func());
            let (oi, oj) = (columns.offsets[ki] as usize, columns.offsets[kj] as usize);
            let owned = std::cell::LazyCell::new(|| exchange_pair(a, b, &self.primitives(item)));
            let pair = item.recurrence.as_deref().unwrap_or_else(|| &*owned);
            // The same integral serves every spin set and both orderings.
            let mut add = |g: usize, mu: usize, nu: usize, v: f64| {
                for set in 0..nset {
                    let base = (set * np + g) * width;
                    let (p, q) = (base + oi + mu, base + oj + nu);
                    actions[p] += v * fields[q];
                    if i != j {
                        actions[q] += v * fields[p];
                    }
                }
            };
            let mut packets = active.chunks_exact(GRID_LANES);
            for chunk in packets.by_ref() {
                let ids: [usize; GRID_LANES] = chunk.try_into().unwrap();
                pair.evaluate_packet(&ids.map(|g| points[g]), weights, omega, packet);
                for mu in 0..na {
                    for nu in 0..nb {
                        let values = &packet.values[mu * nb + nu];
                        for (&g, &v) in ids.iter().zip(values) {
                            add(g, mu, nu, v);
                        }
                    }
                }
            }
            let mut groups = packets.remainder().chunks_exact(4);
            for group in &mut groups {
                let ids: [usize; 4] = group.try_into().unwrap();
                pair.weighted_four(ids.map(|g| points[g]), weights, omega, ladder, theta, lanes);
                for mu in 0..na {
                    for nu in 0..nb {
                        let values = lanes[mu * nb + nu];
                        for (k, &g) in ids.iter().enumerate() {
                            add(g, mu, nu, values[k]);
                        }
                    }
                }
            }
            functions.resize(na * nb, 0.);
            for &g in groups.remainder() {
                pair.weighted_into(points[g], weights, omega, coulomb, functions);
                for mu in 0..na {
                    for nu in 0..nb {
                        add(g, mu, nu, functions[mu * nb + nu]);
                    }
                }
            }
        }
        work
    }
}

/// The surviving primitive pairs of a directory entry.
fn pair_primitives(
    basis: &Basis,
    coefficients: &[Vec<f64>],
    item: &ExchangePair,
) -> Vec<(f64, f64, f64)> {
    let shells = basis.shells();
    pair_data(
        &shells[item.i],
        &shells[item.j],
        &coefficients[item.i],
        &coefficients[item.j],
    )
    .primitives
}

fn radial(l: usize, alpha: f64) -> f64 {
    if l == 0 {
        1.
    } else {
        (l as f64 / (std::f64::consts::E * alpha)).powf(l as f64 / 2.)
    }
}
fn transform(shell: &Shell) -> f64 {
    crate::spherical::shell_transform_ref(shell).map_or(1., |matrix| {
        matrix
            .chunks_exact(shell.n_cart())
            .map(|r| r.iter().map(|x| x.abs()).sum())
            .fold(0., f64::max)
    })
}

#[derive(Debug)]
enum BlockPoints {
    Owned(Vec<[f64; 3]>),
    Shared(std::sync::Arc<ndarray::Array2<f64>>, std::ops::Range<usize>),
}

impl std::ops::Deref for BlockPoints {
    type Target = [[f64; 3]];
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(points) => points,
            Self::Shared(coords, range) => {
                let xyz = &coords.as_slice().unwrap()[3 * range.start..3 * range.end];
                bytemuck::cast_slice(xyz)
            }
        }
    }
}

#[derive(Debug)]
pub struct GridExchangeBlock {
    owner: std::sync::Arc<()>,
    points: BlockPoints,
    lower: [f64; 3],
    upper: [f64; 3],
}
impl GridExchangeBlock {
    pub fn bytes(&self) -> usize {
        match &self.points {
            BlockPoints::Owned(p) => p.capacity() * 24,
            BlockPoints::Shared(..) => 0,
        }
    }
}
