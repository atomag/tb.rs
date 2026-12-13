//! Compact CSR two-body pair cache, sparse factorized SCF matvec, and direct
//! two-body gradient/virial accumulation for D4 / D4S / revD4.
//!
//! All pair damping, smooth-cutoff, periodic image collapse, and multiplicity
//! formulas are symbolically verified against the analytical derivatives in
//! `sympy_pair.py`.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::d4::damping::{RationalDampingParameters, ScreenedDampingParameters};
use crate::d4::model::{D4Model, DispersionModel};

use super::D4DispersionModel;

#[derive(Clone, Copy)]
enum PairDampingKind<'a> {
    Rational(&'a RationalDampingParameters),
    Screened(&'a ScreenedDampingParameters),
}

#[derive(Clone, Copy)]
struct RationalSpeciesPair {
    s8_rr: Real,
    r06: Real,
    r08: Real,
}

#[derive(Clone, Copy)]
struct ScreenedSpeciesPair {
    s8_rr: Real,
    shift: Real,
    rs_rref: Real,
}

#[derive(Clone, Copy)]
struct SmoothSwitch {
    cutoff: Real,
    cutoff2: Real,
    r_on2: Real,
    inv_width: Real,
    enabled: bool,
}

impl SmoothSwitch {
    #[inline]
    fn new(cutoff: Real, width: Real) -> Self {
        let cutoff2 = cutoff * cutoff;
        if width <= 0.0 {
            Self {
                cutoff,
                cutoff2,
                r_on2: cutoff2,
                inv_width: 0.0,
                enabled: false,
            }
        } else {
            let eff = width.min(cutoff);
            let r_on = cutoff - eff;
            Self {
                cutoff,
                cutoff2,
                r_on2: r_on * r_on,
                inv_width: 1.0 / eff,
                enabled: true,
            }
        }
    }

    /// Evaluate `(sw, dsw_dr / r)` only when `r2 > r_on2`; returns `None` when
    /// `r2 >= cutoff2` (exact zero switch).
    #[inline(always)]
    fn eval_shell(&self, r: Real) -> (Real, Real) {
        let x = (self.cutoff - r) * self.inv_width;
        let x2 = x * x;
        let sw = x2 * x * (10.0 + x * (-15.0 + 6.0 * x));
        let xm1 = 1.0 - x;
        let dsw_dr = -30.0 * x2 * xm1 * xm1 * self.inv_width;
        (sw, dsw_dr / r)
    }
}

/// Optional debug breakdown of periodic self-image vs cross-pair contributions
/// for `TB_DEBUG_D4_PAIR_SPLIT`.
pub(super) struct PairSplitDebug {
    pub(super) self_sigma: Array2<Real>,
    pub(super) cross_sigma: Array2<Real>,
    pub(super) self_dedcn: Array1<Real>,
    pub(super) cross_dedcn: Array1<Real>,
}

impl PairSplitDebug {
    pub(super) fn new(nat: usize) -> Self {
        Self {
            self_sigma: Array2::zeros((3, 3)),
            cross_sigma: Array2::zeros((3, 3)),
            self_dedcn: Array1::zeros(nat),
            cross_dedcn: Array1::zeros(nat),
        }
    }
}

/// Compact CSR two-body dispersion pair cache.
///
/// Stores only active pairs inside `cutoff.disp2`:
/// - Half-list CSR (`j <= i`) with positive `half_e = sum_t pair_e(t)`.
/// - For molecular systems (`!periodic`), `vec = positions[i] - positions[j]`
///   is reconstructed on the fly without storing per-pair vectors; only scalar
///   `half_g` is stored when derivatives are enabled.
/// - For periodic systems (`periodic`), all active lattice images of `(i, j)`
///   are collapsed into one `(half_e, periodic_gv, periodic_gvv)` entry per
///   unique active `(i, j)` pair, avoiding repeated image scans and repeated
///   C6 contractions during gradients and virials.
/// - Optional symmetric CSR (`sym_offset`, `sym_j`, `sym_k`) with signed
///   `K_ij = -half_e` for the $O(U N m^2 + P m)$ sparse factorized SCF matvec.
#[derive(Debug, Clone)]
pub(super) struct PairCache {
    pub(super) nat: usize,
    pub(super) periodic: bool,
    pub(super) has_grad: bool,
    pub(super) positions: Vec<[Real; 3]>,
    pub(super) half_offset: Vec<usize>,
    pub(super) half_j: Vec<u32>,
    pub(super) half_e: Vec<Real>,
    pub(super) half_g: Vec<Real>,
    pub(super) periodic_gv: Vec<[Real; 3]>,
    pub(super) periodic_gvv: Vec<[Real; 6]>,
    pub(super) sym_offset: Vec<usize>,
    pub(super) sym_j: Vec<u32>,
    pub(super) sym_k: Vec<Real>,
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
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
            .thread_name(move |i| format!("d4-pair-{threads}-{i}"))
            .build()
            .ok()?,
    );
    map.insert(threads, Arc::clone(&pool));
    Some(pool)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn run_in_tb_pool<R: Send>(body: impl FnOnce() -> R + Send) -> R {
    if let Some(n) = tb_threads_override().filter(|&n| n > 1) {
        if let Some(pool) = cached_pool(n) {
            return pool.install(body);
        }
    }
    body()
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn parallel_enabled(work: usize) -> bool {
    tb_threads_override() != Some(1) && work >= 32_768
}

#[cfg(target_arch = "wasm32")]
#[inline]
fn parallel_enabled(_work: usize) -> bool {
    false
}

/// Partition `0..nat` into `chunks` ranges with approximately equal half-triangle
/// pair counts (`sum_{i in range} (i + 1)`).
#[cfg(not(target_arch = "wasm32"))]
fn triangular_row_ranges(nat: usize, max_chunks: usize) -> Vec<std::ops::Range<usize>> {
    if nat == 0 {
        return Vec::new();
    }
    let chunks = max_chunks.min(nat).max(1);
    let mut ranges = Vec::with_capacity(chunks);
    let mut prev = 0usize;
    for c in 1..=chunks {
        let end = if c == chunks {
            nat
        } else {
            let frac = (c as f64) / (chunks as f64);
            (frac.sqrt() * nat as f64).round() as usize
        }
        .clamp(prev, nat);
        if end > prev {
            ranges.push(prev..end);
            prev = end;
        }
    }
    if prev < nat {
        ranges.push(prev..nat);
    }
    ranges
}

/// Partition CSR rows `0..nat` into chunks with balanced edge counts.
#[cfg(not(target_arch = "wasm32"))]
fn csr_row_ranges(offsets: &[usize], max_chunks: usize) -> Vec<std::ops::Range<usize>> {
    let nat = offsets.len().saturating_sub(1);
    let total = offsets.last().copied().unwrap_or(0);
    if nat == 0 || total == 0 {
        return Vec::new();
    }
    let chunks = max_chunks.min(nat).max(1);
    let mut ranges = Vec::with_capacity(chunks);
    let mut start = 0usize;
    for c in 1..=chunks {
        let end = if c == chunks {
            nat
        } else {
            let target = total * c / chunks;
            let idx = offsets[start..=nat].partition_point(|&o| o < target);
            (start + idx).clamp(start, nat)
        };
        if end > start {
            ranges.push(start..end);
            start = end;
        }
    }
    if start < nat {
        ranges.push(start..nat);
    }
    ranges
}

struct HalfChunk {
    row_counts: Vec<usize>,
    half_j: Vec<u32>,
    half_e: Vec<Real>,
    half_g: Vec<Real>,
    periodic_gv: Vec<[Real; 3]>,
    periodic_gvv: Vec<[Real; 6]>,
}

impl PairCache {
    pub(super) fn build_rational(
        structure: &Structure,
        r4r2: &[Real],
        element_indices: &[usize],
        damping: &RationalDampingParameters,
        trans: &Array2<Real>,
        cutoff: Real,
        width: Real,
        with_grad: bool,
        need_sym_adj: bool,
    ) -> Self {
        Self::build_impl(
            structure,
            r4r2,
            element_indices,
            PairDampingKind::Rational(damping),
            trans,
            cutoff,
            width,
            with_grad,
            need_sym_adj,
        )
    }

    pub(super) fn build_screened(
        structure: &Structure,
        r4r2: &[Real],
        element_indices: &[usize],
        screened: &ScreenedDampingParameters,
        trans: &Array2<Real>,
        cutoff: Real,
        width: Real,
        with_grad: bool,
        need_sym_adj: bool,
    ) -> Self {
        Self::build_impl(
            structure,
            r4r2,
            element_indices,
            PairDampingKind::Screened(screened),
            trans,
            cutoff,
            width,
            with_grad,
            need_sym_adj,
        )
    }

    fn build_impl(
        structure: &Structure,
        r4r2: &[Real],
        element_indices: &[usize],
        damping: PairDampingKind<'_>,
        trans: &Array2<Real>,
        cutoff: Real,
        width: Real,
        with_grad: bool,
        need_sym_adj: bool,
    ) -> Self {
        let nat = structure.natoms;
        let nsp = r4r2.len();
        let ntrans = trans.ncols();
        let periodic = ntrans > 1;
        let switch = SmoothSwitch::new(cutoff, width);

        let positions: Vec<[Real; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();

        let trans_vecs: Vec<[Real; 3]> = (0..ntrans)
            .map(|tr| [trans[[0, tr]], trans[[1, tr]], trans[[2, tr]]])
            .collect();

        if nat == 0 || ntrans == 0 {
            return Self {
                nat,
                periodic,
                has_grad: with_grad,
                positions,
                half_offset: vec![0; nat + 1],
                half_j: Vec::new(),
                half_e: Vec::new(),
                half_g: Vec::new(),
                periodic_gv: Vec::new(),
                periodic_gvv: Vec::new(),
                sym_offset: if need_sym_adj {
                    vec![0; nat + 1]
                } else {
                    Vec::new()
                },
                sym_j: Vec::new(),
                sym_k: Vec::new(),
            };
        }

        // Precompute species-pair tables once (`nsp x nsp`).
        let (rat_table, scr_table) = match damping {
            PairDampingKind::Rational(p) => {
                let mut table = Vec::with_capacity(nsp * nsp);
                for &ri in r4r2 {
                    for &rj in r4r2 {
                        let rr = 3.0 * ri * rj;
                        let r0 = p.a1 * rr.sqrt() + p.a2;
                        let r02 = r0 * r0;
                        let r04 = r02 * r02;
                        table.push(RationalSpeciesPair {
                            s8_rr: p.s8 * rr,
                            r06: r04 * r02,
                            r08: r04 * r04,
                        });
                    }
                }
                (table, Vec::new())
            }
            PairDampingKind::Screened(p) => {
                let mut table = Vec::with_capacity(nsp * nsp);
                for &ri in r4r2 {
                    for &rj in r4r2 {
                        let rr = 3.0 * ri * rj;
                        let r_ref = rr.sqrt();
                        table.push(ScreenedSpeciesPair {
                            s8_rr: p.s8 * rr,
                            shift: p.a1 * r_ref + p.a2,
                            rs_rref: p.rs * r_ref,
                        });
                    }
                }
                (Vec::new(), table)
            }
        };

        let work = (nat * (nat + 1) / 2).saturating_mul(ntrans);
        let use_parallel = parallel_enabled(work) && nat >= 64;

        let build_chunk = |range: std::ops::Range<usize>| -> HalfChunk {
            match (damping, periodic, with_grad) {
                (PairDampingKind::Rational(p), false, false) => build_mol_rational::<false>(
                    range,
                    &positions,
                    element_indices,
                    &rat_table,
                    nsp,
                    p.s6,
                    switch,
                ),
                (PairDampingKind::Rational(p), false, true) => build_mol_rational::<true>(
                    range,
                    &positions,
                    element_indices,
                    &rat_table,
                    nsp,
                    p.s6,
                    switch,
                ),
                (PairDampingKind::Rational(p), true, false) => build_pbc_rational::<false>(
                    range,
                    &positions,
                    element_indices,
                    &trans_vecs,
                    &rat_table,
                    nsp,
                    p.s6,
                    switch,
                ),
                (PairDampingKind::Rational(p), true, true) => build_pbc_rational::<true>(
                    range,
                    &positions,
                    element_indices,
                    &trans_vecs,
                    &rat_table,
                    nsp,
                    p.s6,
                    switch,
                ),
                (PairDampingKind::Screened(p), false, false) => build_mol_screened::<false>(
                    range,
                    &positions,
                    element_indices,
                    &scr_table,
                    nsp,
                    p,
                    switch,
                ),
                (PairDampingKind::Screened(p), false, true) => build_mol_screened::<true>(
                    range,
                    &positions,
                    element_indices,
                    &scr_table,
                    nsp,
                    p,
                    switch,
                ),
                (PairDampingKind::Screened(p), true, false) => build_pbc_screened::<false>(
                    range,
                    &positions,
                    element_indices,
                    &trans_vecs,
                    &scr_table,
                    nsp,
                    p,
                    switch,
                ),
                (PairDampingKind::Screened(p), true, true) => build_pbc_screened::<true>(
                    range,
                    &positions,
                    element_indices,
                    &trans_vecs,
                    &scr_table,
                    nsp,
                    p,
                    switch,
                ),
            }
        };

        let (half_offset, half_j, half_e, half_g, periodic_gv, periodic_gvv) = if use_parallel {
            #[cfg(not(target_arch = "wasm32"))]
            let chunks: Vec<HalfChunk> = {
                use rayon::prelude::*;
                let ranges = triangular_row_ranges(nat, 64);
                run_in_tb_pool(|| ranges.into_par_iter().map(build_chunk).collect())
            };
            #[cfg(target_arch = "wasm32")]
            let chunks = vec![build_chunk(0..nat)];

            let total_pairs: usize = chunks.iter().map(|c| c.half_j.len()).sum();
            let mut half_offset = Vec::with_capacity(nat + 1);
            half_offset.push(0);
            let mut half_j = Vec::with_capacity(total_pairs);
            let mut half_e = Vec::with_capacity(total_pairs);
            let mut half_g = Vec::with_capacity(if !periodic && with_grad { total_pairs } else { 0 });
            let mut periodic_gv =
                Vec::with_capacity(if periodic && with_grad { total_pairs } else { 0 });
            let mut periodic_gvv =
                Vec::with_capacity(if periodic && with_grad { total_pairs } else { 0 });

            let mut acc = 0usize;
            for chunk in chunks {
                for count in chunk.row_counts {
                    acc += count;
                    half_offset.push(acc);
                }
                half_j.extend_from_slice(&chunk.half_j);
                half_e.extend_from_slice(&chunk.half_e);
                if !periodic && with_grad {
                    half_g.extend_from_slice(&chunk.half_g);
                } else if periodic && with_grad {
                    periodic_gv.extend_from_slice(&chunk.periodic_gv);
                    periodic_gvv.extend_from_slice(&chunk.periodic_gvv);
                }
            }
            (
                half_offset,
                half_j,
                half_e,
                half_g,
                periodic_gv,
                periodic_gvv,
            )
        } else {
            let chunk = build_chunk(0..nat);
            let mut half_offset = Vec::with_capacity(nat + 1);
            half_offset.push(0);
            let mut acc = 0usize;
            for count in chunk.row_counts {
                acc += count;
                half_offset.push(acc);
            }
            (
                half_offset,
                chunk.half_j,
                chunk.half_e,
                chunk.half_g,
                chunk.periodic_gv,
                chunk.periodic_gvv,
            )
        };

        let (sym_offset, sym_j, sym_k) = if need_sym_adj {
            build_symmetric_csr(nat, &half_offset, &half_j, &half_e)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Self {
            nat,
            periodic,
            has_grad: with_grad,
            positions,
            half_offset,
            half_j,
            half_e,
            half_g,
            periodic_gv,
            periodic_gvv,
            sym_offset,
            sym_j,
            sym_k,
        }
    }

    #[inline]
    pub(super) fn has_symmetric_adjacency(&self) -> bool {
        self.sym_offset.len() == self.nat + 1
    }

    /// Half-list active pairs `(j_indices, positive_pair_e)` for atom `i` (`j <= i`).
    #[inline]
    pub(super) fn half_row(&self, i: usize) -> (&[u32], &[Real]) {
        let s = self.half_offset[i];
        let e = self.half_offset[i + 1];
        (&self.half_j[s..e], &self.half_e[s..e])
    }

    /// Frobenius norm of the symmetric scalar pair kernel `K` (for `TB_DEBUG_D4_CACHE`).
    pub(super) fn kernel_norm(&self) -> Real {
        if self.has_symmetric_adjacency() {
            self.sym_k.iter().map(|v| v * v).sum::<Real>().sqrt()
        } else {
            let mut sum2 = 0.0;
            for i in 0..self.nat {
                let s = self.half_offset[i];
                let e = self.half_offset[i + 1];
                for p in s..e {
                    let v = self.half_e[p];
                    let w = if self.half_j[p] as usize == i { 1.0 } else { 2.0 };
                    sum2 += w * v * v;
                }
            }
            sum2.sqrt()
        }
    }

    /// Lookup `K[i, j]` in `O(log deg)` (for `TB_DEBUG_D4_CACHE`).
    pub(super) fn kernel_entry(&self, i: usize, j: usize) -> Real {
        if i >= self.nat || j >= self.nat {
            return 0.0;
        }
        if self.has_symmetric_adjacency() {
            let s = self.sym_offset[i];
            let e = self.sym_offset[i + 1];
            match self.sym_j[s..e].binary_search(&(j as u32)) {
                Ok(idx) => self.sym_k[s + idx],
                Err(_) => 0.0,
            }
        } else {
            let (hi, lo) = if i >= j { (i, j) } else { (j, i) };
            let s = self.half_offset[hi];
            let e = self.half_offset[hi + 1];
            match self.half_j[s..e].binary_search(&(lo as u32)) {
                Ok(idx) => -self.half_e[s + idx],
                Err(_) => 0.0,
            }
        }
    }

    /// Sparse factorized SCF matvec: `vvec = alpha * D * gw` using contiguous
    /// atom-major `[nat * mref]` layout (`[iat * mref + iref]`).
    ///
    /// Complexity: $O(U N m^2 + P m)$ where $U$ is unique species count and $P$
    /// is active pair count, with zero dense $N \times N$ matrix allocation.
    pub(super) fn apply_factorized_flat(
        &self,
        model: &D4DispersionModel,
        element_indices: &[usize],
        species_atoms: &[Vec<usize>],
        gw: &[Real],
        alpha: Real,
        scratch: &mut [Real],
        vvec: &mut [Real],
        mref: usize,
    ) {
        let nat = self.nat;
        debug_assert_eq!(element_indices.len(), nat);
        debug_assert_eq!(gw.len(), nat * mref);
        debug_assert_eq!(scratch.len(), nat * mref);
        debug_assert_eq!(vvec.len(), nat * mref);
        debug_assert!(self.has_symmetric_adjacency());

        vvec.fill(0.0);
        if nat == 0 || mref == 0 || self.sym_j.is_empty() {
            return;
        }

        let use_parallel = parallel_enabled(self.sym_j.len().saturating_mul(mref)) && nat >= 128;

        for (target_zp, target_atoms) in species_atoms.iter().enumerate() {
            if target_atoms.is_empty() {
                continue;
            }
            let nref_target = model.reference_count(target_zp).min(mref);

            // Step 1: O(N * m^2) contiguous species contraction:
            // scratch[jat * mref + iref] = sum_{jref} C6ref[target_zp, source_zp, iref, jref] * gw[jat * mref + jref]
            for jat in 0..nat {
                let source_zp = element_indices[jat];
                let nref_source = model.reference_count(source_zp).min(mref);
                let c6_blk = model.c6_block(target_zp, source_zp);
                let gw_base = jat * mref;
                let gw_j = &gw[gw_base..gw_base + nref_source];
                let out_j = &mut scratch[gw_base..gw_base + nref_target];
                for iref in 0..nref_target {
                    let c6_row = &c6_blk[iref * mref..iref * mref + nref_source];
                    let mut acc = 0.0;
                    for jref in 0..nref_source {
                        acc += c6_row[jref] * gw_j[jref];
                    }
                    out_j[iref] = acc;
                }
            }

            // Step 2: O(P_z * m) sparse gather-FMA over active CSR neighbors.
            if use_parallel {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    use rayon::prelude::*;
                    let sym_offset = &self.sym_offset;
                    let sym_j = &self.sym_j;
                    let sym_k = &self.sym_k;
                    let scratch_ref: &[Real] = scratch;
                    run_in_tb_pool(|| {
                        vvec.par_chunks_mut(mref)
                            .enumerate()
                            .for_each(|(iat, v_row)| {
                                if element_indices[iat] != target_zp {
                                    return;
                                }
                                let start = sym_offset[iat];
                                let end = sym_offset[iat + 1];
                                sparse_row_accumulate(
                                    &sym_j[start..end],
                                    &sym_k[start..end],
                                    scratch_ref,
                                    mref,
                                    nref_target,
                                    alpha,
                                    v_row,
                                );
                            });
                    });
                }
                #[cfg(target_arch = "wasm32")]
                {
                    for &iat in target_atoms {
                        let start = self.sym_offset[iat];
                        let end = self.sym_offset[iat + 1];
                        sparse_row_accumulate(
                            &self.sym_j[start..end],
                            &self.sym_k[start..end],
                            scratch,
                            mref,
                            nref_target,
                            alpha,
                            &mut vvec[iat * mref..(iat + 1) * mref],
                        );
                    }
                }
            } else {
                for &iat in target_atoms {
                    let start = self.sym_offset[iat];
                    let end = self.sym_offset[iat + 1];
                    sparse_row_accumulate(
                        &self.sym_j[start..end],
                        &self.sym_k[start..end],
                        scratch,
                        mref,
                        nref_target,
                        alpha,
                        &mut vvec[iat * mref..(iat + 1) * mref],
                    );
                }
            }
        }
    }

    /// Direct two-body gradient, optional virial `sigma`, and `dedcn` from
    /// contiguous flat per-atom weights `gw` and `dgwdcn` (ZERO `N x N` C6 allocation).
    pub(super) fn accumulate_derivatives_flat(
        &self,
        model: &D4Model,
        element_indices: &[usize],
        gw: &[Real],
        dgwdcn: &[Real],
        mref: usize,
        gradient: &mut Array2<Real>,
        sigma: Option<&mut Array2<Real>>,
        dedcn: &mut Array1<Real>,
        split_debug: Option<&mut PairSplitDebug>,
    ) {
        debug_assert!(self.has_grad);
        if self.half_j.is_empty() {
            return;
        }
        let compute_sigma = sigma.is_some();
        let mut sig = [0.0; 6];

        if let Some(split) = split_debug {
            self.accumulate_derivatives_core::<true, true>(
                gradient,
                &mut sig,
                dedcn,
                Some(split),
                |i, j| {
                    let izp = element_indices[i];
                    let jzp = element_indices[j];
                    let wi = &gw[i * mref..(i + 1) * mref];
                    let di = &dgwdcn[i * mref..(i + 1) * mref];
                    let wj = &gw[j * mref..(j + 1) * mref];
                    let dj = &dgwdcn[j * mref..(j + 1) * mref];
                    model.pair_c6_deriv_flat(izp, jzp, wi, di, wj, dj)
                },
            );
        } else if compute_sigma {
            self.accumulate_derivatives_core::<true, false>(
                gradient,
                &mut sig,
                dedcn,
                None,
                |i, j| {
                    let izp = element_indices[i];
                    let jzp = element_indices[j];
                    let wi = &gw[i * mref..(i + 1) * mref];
                    let di = &dgwdcn[i * mref..(i + 1) * mref];
                    let wj = &gw[j * mref..(j + 1) * mref];
                    let dj = &dgwdcn[j * mref..(j + 1) * mref];
                    model.pair_c6_deriv_flat(izp, jzp, wi, di, wj, dj)
                },
            );
        } else {
            self.accumulate_derivatives_core::<false, false>(
                gradient,
                &mut sig,
                dedcn,
                None,
                |i, j| {
                    let izp = element_indices[i];
                    let jzp = element_indices[j];
                    let wi = &gw[i * mref..(i + 1) * mref];
                    let di = &dgwdcn[i * mref..(i + 1) * mref];
                    let wj = &gw[j * mref..(j + 1) * mref];
                    let dj = &dgwdcn[j * mref..(j + 1) * mref];
                    model.pair_c6_deriv_flat(izp, jzp, wi, di, wj, dj)
                },
            );
        }

        if let Some(sigma_out) = sigma {
            add_symmetric_sigma(sigma_out, sig);
        }
    }

    /// Direct two-body gradient, optional virial `sigma`, and `dedcn` from
    /// an on-the-fly pair `(c6_ij, dc6dcn_ij, dc6dcn_ji)` callback (zero `N^2` storage).
    pub(super) fn accumulate_derivatives_with(
        &self,
        gradient: &mut Array2<Real>,
        sigma: Option<&mut Array2<Real>>,
        dedcn: &mut Array1<Real>,
        split_debug: Option<&mut PairSplitDebug>,
        pair_c6: impl Fn(usize, usize) -> (Real, Real, Real) + Sync,
    ) {
        debug_assert!(self.has_grad);
        if self.half_j.is_empty() {
            return;
        }
        let compute_sigma = sigma.is_some();
        let mut sig = [0.0; 6];

        if let Some(split) = split_debug {
            self.accumulate_derivatives_core::<true, true>(
                gradient,
                &mut sig,
                dedcn,
                Some(split),
                pair_c6,
            );
        } else if compute_sigma {
            self.accumulate_derivatives_core::<true, false>(
                gradient,
                &mut sig,
                dedcn,
                None,
                pair_c6,
            );
        } else {
            self.accumulate_derivatives_core::<false, false>(
                gradient,
                &mut sig,
                dedcn,
                None,
                pair_c6,
            );
        }

        if let Some(sigma_out) = sigma {
            add_symmetric_sigma(sigma_out, sig);
        }
    }

    /// Direct two-body gradient, optional virial `sigma`, and `dedcn` from
    /// precomputed dense `c6` and `dc6dcn` (used by multi-coupling
    /// D4S and debug paths).
    pub(super) fn accumulate_derivatives_dense(
        &self,
        c6: &Array2<Real>,
        dc6dcn: &Array2<Real>,
        gradient: &mut Array2<Real>,
        sigma: Option<&mut Array2<Real>>,
        dedcn: &mut Array1<Real>,
        split_debug: Option<&mut PairSplitDebug>,
    ) {
        debug_assert!(self.has_grad);
        if self.half_j.is_empty() {
            return;
        }
        let compute_sigma = sigma.is_some();
        let mut sig = [0.0; 6];

        if let Some(split) = split_debug {
            self.accumulate_derivatives_core::<true, true>(
                gradient,
                &mut sig,
                dedcn,
                Some(split),
                |i, j| (c6[[j, i]], dc6dcn[[i, j]], dc6dcn[[j, i]]),
            );
        } else if compute_sigma {
            self.accumulate_derivatives_core::<true, false>(
                gradient,
                &mut sig,
                dedcn,
                None,
                |i, j| (c6[[j, i]], dc6dcn[[i, j]], dc6dcn[[j, i]]),
            );
        } else {
            self.accumulate_derivatives_core::<false, false>(
                gradient,
                &mut sig,
                dedcn,
                None,
                |i, j| (c6[[j, i]], dc6dcn[[i, j]], dc6dcn[[j, i]]),
            );
        }

        if let Some(sigma_out) = sigma {
            add_symmetric_sigma(sigma_out, sig);
        }
    }

    fn accumulate_derivatives_core<const COMPUTE_SIGMA: bool, const SPLIT_DEBUG: bool>(
        &self,
        gradient: &mut Array2<Real>,
        sig: &mut [Real; 6],
        dedcn: &mut Array1<Real>,
        split: Option<&mut PairSplitDebug>,
        pair_c6: impl Fn(usize, usize) -> (Real, Real, Real) + Sync,
    ) {
        let nat = self.nat;
        #[cfg(not(target_arch = "wasm32"))]
        if !SPLIT_DEBUG && parallel_enabled(self.half_j.len()) && nat >= 128 {
            use rayon::prelude::*;
            let ranges = csr_row_ranges(&self.half_offset, 32);
            let parts: Vec<(Vec<[Real; 3]>, Vec<Real>, [Real; 6])> = run_in_tb_pool(|| {
                ranges
                    .into_par_iter()
                    .map(|range| {
                    let mut local_grad = vec![[0.0; 3]; nat];
                    let mut local_dedcn = vec![0.0; nat];
                    let mut local_sig = [0.0; 6];
                    if !self.periodic {
                        for i in range {
                            let s = self.half_offset[i];
                            let e = self.half_offset[i + 1];
                            if s == e {
                                continue;
                            }
                            let pi = self.positions[i];
                            let mut gix = 0.0;
                            let mut giy = 0.0;
                            let mut giz = 0.0;
                            let mut dedcn_i = 0.0;
                            for p in s..e {
                                let j = self.half_j[p] as usize;
                                let (c6ij, dc6_ij, dc6_ji) = pair_c6(i, j);
                                let pe = self.half_e[p];
                                let pg = self.half_g[p];
                                let pj = self.positions[j];
                                let vx = pi[0] - pj[0];
                                let vy = pi[1] - pj[1];
                                let vz = pi[2] - pj[2];
                                let fac = -c6ij * pg;
                                let dgx = fac * vx;
                                let dgy = fac * vy;
                                let dgz = fac * vz;
                                dedcn_i -= dc6_ij * pe;
                                local_dedcn[j] -= dc6_ji * pe;
                                gix += dgx;
                                giy += dgy;
                                giz += dgz;
                                local_grad[j][0] -= dgx;
                                local_grad[j][1] -= dgy;
                                local_grad[j][2] -= dgz;
                                if COMPUTE_SIGMA {
                                    local_sig[0] += dgx * vx;
                                    local_sig[1] += dgx * vy;
                                    local_sig[2] += dgx * vz;
                                    local_sig[3] += dgy * vy;
                                    local_sig[4] += dgy * vz;
                                    local_sig[5] += dgz * vz;
                                }
                            }
                            local_grad[i][0] += gix;
                            local_grad[i][1] += giy;
                            local_grad[i][2] += giz;
                            local_dedcn[i] += dedcn_i;
                        }
                    } else {
                        for i in range {
                            let s = self.half_offset[i];
                            let e = self.half_offset[i + 1];
                            if s == e {
                                continue;
                            }
                            let mut gix = 0.0;
                            let mut giy = 0.0;
                            let mut giz = 0.0;
                            let mut dedcn_i = 0.0;
                            for p in s..e {
                                let j = self.half_j[p] as usize;
                                let (c6ij, dc6_ij, dc6_ji) = pair_c6(i, j);
                                let sum_e = self.half_e[p];
                                let sum_gvv = self.periodic_gvv[p];
                                if i == j {
                                    dedcn_i -= dc6_ij * sum_e;
                                    if COMPUTE_SIGMA {
                                        let c = -0.5 * c6ij;
                                        for k in 0..6 {
                                            local_sig[k] += c * sum_gvv[k];
                                        }
                                    }
                                } else {
                                    let sum_gv = self.periodic_gv[p];
                                    let dgx = -c6ij * sum_gv[0];
                                    let dgy = -c6ij * sum_gv[1];
                                    let dgz = -c6ij * sum_gv[2];
                                    dedcn_i -= dc6_ij * sum_e;
                                    local_dedcn[j] -= dc6_ji * sum_e;
                                    gix += dgx;
                                    giy += dgy;
                                    giz += dgz;
                                    local_grad[j][0] -= dgx;
                                    local_grad[j][1] -= dgy;
                                    local_grad[j][2] -= dgz;
                                    if COMPUTE_SIGMA {
                                        let c = -c6ij;
                                        for k in 0..6 {
                                            local_sig[k] += c * sum_gvv[k];
                                        }
                                    }
                                }
                            }
                            local_grad[i][0] += gix;
                            local_grad[i][1] += giy;
                            local_grad[i][2] += giz;
                            local_dedcn[i] += dedcn_i;
                        }
                    }
                    (local_grad, local_dedcn, local_sig)
                })
                .collect()
            });

            for (local_grad, local_dedcn, local_sig) in parts {
                for i in 0..nat {
                    gradient[[i, 0]] += local_grad[i][0];
                    gradient[[i, 1]] += local_grad[i][1];
                    gradient[[i, 2]] += local_grad[i][2];
                    dedcn[i] += local_dedcn[i];
                }
                if COMPUTE_SIGMA {
                    for k in 0..6 {
                        sig[k] += local_sig[k];
                    }
                }
            }
            return;
        }

        let mut split = split;
        if !self.periodic {
            // Molecular: every stored entry has j < i (strict cross-pair).
            for i in 0..nat {
                let s = self.half_offset[i];
                let e = self.half_offset[i + 1];
                if s == e {
                    continue;
                }
                let pi = self.positions[i];
                let mut gix = 0.0;
                let mut giy = 0.0;
                let mut giz = 0.0;
                let mut dedcn_i = 0.0;

                for p in s..e {
                    let j = self.half_j[p] as usize;
                    let (c6ij, dc6_ij, dc6_ji) = pair_c6(i, j);
                    let pe = self.half_e[p];
                    let pg = self.half_g[p];
                    let pj = self.positions[j];
                    let vx = pi[0] - pj[0];
                    let vy = pi[1] - pj[1];
                    let vz = pi[2] - pj[2];

                    let fac = -c6ij * pg;
                    let dgx = fac * vx;
                    let dgy = fac * vy;
                    let dgz = fac * vz;

                    dedcn_i -= dc6_ij * pe;
                    dedcn[j] -= dc6_ji * pe;
                    gix += dgx;
                    giy += dgy;
                    giz += dgz;
                    gradient[[j, 0]] -= dgx;
                    gradient[[j, 1]] -= dgy;
                    gradient[[j, 2]] -= dgz;

                    if COMPUTE_SIGMA {
                        let s0 = dgx * vx;
                        let s1 = dgx * vy;
                        let s2 = dgx * vz;
                        let s3 = dgy * vy;
                        let s4 = dgy * vz;
                        let s5 = dgz * vz;
                        sig[0] += s0;
                        sig[1] += s1;
                        sig[2] += s2;
                        sig[3] += s3;
                        sig[4] += s4;
                        sig[5] += s5;
                        if SPLIT_DEBUG {
                            if let Some(sp) = split.as_deref_mut() {
                                sp.cross_dedcn[i] -= dc6_ij * pe;
                                sp.cross_dedcn[j] -= dc6_ji * pe;
                                add_symmetric_sigma(&mut sp.cross_sigma, [s0, s1, s2, s3, s4, s5]);
                            }
                        }
                    } else if SPLIT_DEBUG {
                        if let Some(sp) = split.as_deref_mut() {
                            sp.cross_dedcn[i] -= dc6_ij * pe;
                            sp.cross_dedcn[j] -= dc6_ji * pe;
                        }
                    }
                }
                gradient[[i, 0]] += gix;
                gradient[[i, 1]] += giy;
                gradient[[i, 2]] += giz;
                dedcn[i] += dedcn_i;
            }
        } else {
            // Periodic: collapsed image sums per unique active `(i, j)` pair (`j <= i`).
            for i in 0..nat {
                let s = self.half_offset[i];
                let e = self.half_offset[i + 1];
                if s == e {
                    continue;
                }
                let mut gix = 0.0;
                let mut giy = 0.0;
                let mut giz = 0.0;
                let mut dedcn_i = 0.0;

                for p in s..e {
                    let j = self.half_j[p] as usize;
                    let (c6ij, dc6_ij, dc6_ji) = pair_c6(i, j);
                    let sum_e = self.half_e[p];
                    let sum_gvv = self.periodic_gvv[p];

                    if i == j {
                        // Self-image (`t != 0`): gradient is 0, sigma has 0.5 multiplicity,
                        // and `dedcn[i] -= dc6dcn[i, i] * sum_e` (factor 0.5 * 2 = 1).
                        dedcn_i -= dc6_ij * sum_e;
                        if COMPUTE_SIGMA {
                            let c = -0.5 * c6ij;
                            let ds = [
                                c * sum_gvv[0],
                                c * sum_gvv[1],
                                c * sum_gvv[2],
                                c * sum_gvv[3],
                                c * sum_gvv[4],
                                c * sum_gvv[5],
                            ];
                            for k in 0..6 {
                                sig[k] += ds[k];
                            }
                            if SPLIT_DEBUG {
                                if let Some(sp) = split.as_deref_mut() {
                                    sp.self_dedcn[i] -= dc6_ij * sum_e;
                                    add_symmetric_sigma(&mut sp.self_sigma, ds);
                                }
                            }
                        } else if SPLIT_DEBUG {
                            if let Some(sp) = split.as_deref_mut() {
                                sp.self_dedcn[i] -= dc6_ij * sum_e;
                            }
                        }
                    } else {
                        let sum_gv = self.periodic_gv[p];
                        let dgx = -c6ij * sum_gv[0];
                        let dgy = -c6ij * sum_gv[1];
                        let dgz = -c6ij * sum_gv[2];

                        dedcn_i -= dc6_ij * sum_e;
                        dedcn[j] -= dc6_ji * sum_e;
                        gix += dgx;
                        giy += dgy;
                        giz += dgz;
                        gradient[[j, 0]] -= dgx;
                        gradient[[j, 1]] -= dgy;
                        gradient[[j, 2]] -= dgz;

                        if COMPUTE_SIGMA {
                            let c = -c6ij;
                            let ds = [
                                c * sum_gvv[0],
                                c * sum_gvv[1],
                                c * sum_gvv[2],
                                c * sum_gvv[3],
                                c * sum_gvv[4],
                                c * sum_gvv[5],
                            ];
                            for k in 0..6 {
                                sig[k] += ds[k];
                            }
                            if SPLIT_DEBUG {
                                if let Some(sp) = split.as_deref_mut() {
                                    sp.cross_dedcn[i] -= dc6_ij * sum_e;
                                    sp.cross_dedcn[j] -= dc6_ji * sum_e;
                                    add_symmetric_sigma(&mut sp.cross_sigma, ds);
                                }
                            }
                        } else if SPLIT_DEBUG {
                            if let Some(sp) = split.as_deref_mut() {
                                sp.cross_dedcn[i] -= dc6_ij * sum_e;
                                sp.cross_dedcn[j] -= dc6_ji * sum_e;
                            }
                        }
                    }
                }
                gradient[[i, 0]] += gix;
                gradient[[i, 1]] += giy;
                gradient[[i, 2]] += giz;
                dedcn[i] += dedcn_i;
            }
        }
    }
}

#[inline(always)]
fn add_symmetric_sigma(sigma: &mut Array2<Real>, s: [Real; 6]) {
    sigma[[0, 0]] += s[0];
    sigma[[0, 1]] += s[1];
    sigma[[0, 2]] += s[2];
    sigma[[1, 0]] += s[1];
    sigma[[1, 1]] += s[3];
    sigma[[1, 2]] += s[4];
    sigma[[2, 0]] += s[2];
    sigma[[2, 1]] += s[4];
    sigma[[2, 2]] += s[5];
}

#[inline(always)]
fn sparse_row_accumulate(
    cols: &[u32],
    ks: &[Real],
    scratch: &[Real],
    mref: usize,
    nref_target: usize,
    alpha: Real,
    v_row: &mut [Real],
) {
    if nref_target <= 8 {
        let mut acc = [0.0; 8];
        for (&jat_u32, &k) in cols.iter().zip(ks.iter()) {
            let base = (jat_u32 as usize) * mref;
            let s_j = &scratch[base..base + nref_target];
            for iref in 0..nref_target {
                acc[iref] += k * s_j[iref];
            }
        }
        for iref in 0..nref_target {
            v_row[iref] = alpha * acc[iref];
        }
    } else {
        for v in v_row[..nref_target].iter_mut() {
            *v = 0.0;
        }
        for (&jat_u32, &k) in cols.iter().zip(ks.iter()) {
            let base = (jat_u32 as usize) * mref;
            let s_j = &scratch[base..base + nref_target];
            for iref in 0..nref_target {
                v_row[iref] += k * s_j[iref];
            }
        }
        if alpha != 1.0 {
            for v in v_row[..nref_target].iter_mut() {
                *v *= alpha;
            }
        }
    }
}

fn build_symmetric_csr(
    nat: usize,
    half_offset: &[usize],
    half_j: &[u32],
    half_e: &[Real],
) -> (Vec<usize>, Vec<u32>, Vec<Real>) {
    let mut deg = vec![0usize; nat];
    for i in 0..nat {
        for &j_u32 in &half_j[half_offset[i]..half_offset[i + 1]] {
            let j = j_u32 as usize;
            deg[i] += 1;
            if i != j {
                deg[j] += 1;
            }
        }
    }
    let mut sym_offset = Vec::with_capacity(nat + 1);
    sym_offset.push(0);
    let mut total = 0usize;
    for &d in &deg {
        total += d;
        sym_offset.push(total);
    }
    let mut sym_j = vec![0u32; total];
    let mut sym_k = vec![0.0; total];
    let mut cursor = sym_offset[..nat].to_vec();
    for i in 0..nat {
        for p in half_offset[i]..half_offset[i + 1] {
            let j = half_j[p] as usize;
            let k = -half_e[p];
            let di = cursor[i];
            cursor[i] = di + 1;
            sym_j[di] = j as u32;
            sym_k[di] = k;
            if i != j {
                let dj = cursor[j];
                cursor[j] = dj + 1;
                sym_j[dj] = i as u32;
                sym_k[dj] = k;
            }
        }
    }
    (sym_offset, sym_j, sym_k)
}

#[inline(always)]
fn eval_rational_pair<const WITH_GRAD: bool>(
    r2: Real,
    sp: RationalSpeciesPair,
    s6: Real,
    switch: SmoothSwitch,
) -> (Real, Real) {
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let r8 = r4 * r4;
    let t6 = 1.0 / (r6 + sp.r06);
    let t8 = 1.0 / (r8 + sp.r08);
    let e6 = s6 * t6;
    let e8 = sp.s8_rr * t8;
    let e0 = e6 + e8;
    let g0 = if WITH_GRAD {
        -6.0 * (e6 * t6) * r4 - 8.0 * (e8 * t8) * r6
    } else {
        0.0
    };
    if !switch.enabled || r2 <= switch.r_on2 {
        (e0, g0)
    } else {
        let r = r2.sqrt();
        let (sw, dsw_over_r) = switch.eval_shell(r);
        let pe = sw * e0;
        let pg = if WITH_GRAD {
            sw * g0 + dsw_over_r * e0
        } else {
            0.0
        };
        (pe, pg)
    }
}

#[inline(always)]
fn eval_screened_pair<const WITH_GRAD: bool>(
    r2: Real,
    sp: ScreenedSpeciesPair,
    s6: Real,
    neg_beta: Real,
    neg_beta_inv_sqrt_pi: Real,
    switch: SmoothSwitch,
) -> (Real, Real) {
    let r = r2.sqrt();
    let arg = neg_beta * (r - sp.rs_rref);
    let screen = 0.5 * (1.0 + libm::erf(arg));
    let screened_r = r + sp.shift * screen;
    let inv_r = 1.0 / screened_r;
    let inv2 = inv_r * inv_r;
    let inv6 = inv2 * inv2 * inv2;
    let e0 = inv6 * (s6 + sp.s8_rr * inv2);
    let g0 = if WITH_GRAD {
        let dscreen_dr = neg_beta_inv_sqrt_pi * (-arg * arg).exp();
        let dr_dr = 1.0 + sp.shift * dscreen_dr;
        -dr_dr * inv6 * inv_r * (6.0 * s6 + 8.0 * sp.s8_rr * inv2) / r
    } else {
        0.0
    };
    if !switch.enabled || r2 <= switch.r_on2 {
        (e0, g0)
    } else {
        let (sw, dsw_over_r) = switch.eval_shell(r);
        let pe = sw * e0;
        let pg = if WITH_GRAD {
            sw * g0 + dsw_over_r * e0
        } else {
            0.0
        };
        (pe, pg)
    }
}

fn build_mol_rational<const WITH_GRAD: bool>(
    range: std::ops::Range<usize>,
    positions: &[[Real; 3]],
    element_indices: &[usize],
    table: &[RationalSpeciesPair],
    nsp: usize,
    s6: Real,
    switch: SmoothSwitch,
) -> HalfChunk {
    let mut row_counts = Vec::with_capacity(range.len());
    let mut half_j = Vec::new();
    let mut half_e = Vec::new();
    let mut half_g = Vec::new();
    let cutoff2 = switch.cutoff2;

    for i in range {
        let izp = element_indices[i];
        if izp >= nsp {
            row_counts.push(0);
            continue;
        }
        let pi = positions[i];
        let sp_row = &table[izp * nsp..(izp + 1) * nsp];
        let start = half_j.len();

        for j in 0..i {
            let jzp = element_indices[j];
            if jzp >= nsp {
                continue;
            }
            let pj = positions[j];
            let dx = pi[0] - pj[0];
            let dy = pi[1] - pj[1];
            let dz = pi[2] - pj[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > cutoff2 || r2 < f64::EPSILON || (switch.enabled && r2 >= cutoff2) {
                continue;
            }
            let (pe, pg) = eval_rational_pair::<WITH_GRAD>(r2, sp_row[jzp], s6, switch);
            half_j.push(j as u32);
            half_e.push(pe);
            if WITH_GRAD {
                half_g.push(pg);
            }
        }
        row_counts.push(half_j.len() - start);
    }

    HalfChunk {
        row_counts,
        half_j,
        half_e,
        half_g,
        periodic_gv: Vec::new(),
        periodic_gvv: Vec::new(),
    }
}

fn build_pbc_rational<const WITH_GRAD: bool>(
    range: std::ops::Range<usize>,
    positions: &[[Real; 3]],
    element_indices: &[usize],
    trans_vecs: &[[Real; 3]],
    table: &[RationalSpeciesPair],
    nsp: usize,
    s6: Real,
    switch: SmoothSwitch,
) -> HalfChunk {
    let mut row_counts = Vec::with_capacity(range.len());
    let mut half_j = Vec::new();
    let mut half_e = Vec::new();
    let mut periodic_gv = Vec::new();
    let mut periodic_gvv = Vec::new();
    let cutoff2 = switch.cutoff2;

    for i in range {
        let izp = element_indices[i];
        if izp >= nsp {
            row_counts.push(0);
            continue;
        }
        let pi = positions[i];
        let sp_row = &table[izp * nsp..(izp + 1) * nsp];
        let start = half_j.len();

        for j in 0..=i {
            let jzp = element_indices[j];
            if jzp >= nsp {
                continue;
            }
            let pj = positions[j];
            let sp = sp_row[jzp];
            let base_x = pi[0] - pj[0];
            let base_y = pi[1] - pj[1];
            let base_z = pi[2] - pj[2];

            let mut any_active = false;
            let mut sum_e = 0.0;
            let mut sum_gv = [0.0; 3];
            let mut sum_gvv = [0.0; 6];

            for t in trans_vecs {
                let vx = base_x - t[0];
                let vy = base_y - t[1];
                let vz = base_z - t[2];
                let r2 = vx * vx + vy * vy + vz * vz;
                if r2 > cutoff2 || r2 < f64::EPSILON || (switch.enabled && r2 >= cutoff2) {
                    continue;
                }
                let (pe, pg) = eval_rational_pair::<WITH_GRAD>(r2, sp, s6, switch);
                any_active = true;
                sum_e += pe;
                if WITH_GRAD {
                    if i != j {
                        sum_gv[0] += pg * vx;
                        sum_gv[1] += pg * vy;
                        sum_gv[2] += pg * vz;
                    }
                    sum_gvv[0] += pg * vx * vx;
                    sum_gvv[1] += pg * vx * vy;
                    sum_gvv[2] += pg * vx * vz;
                    sum_gvv[3] += pg * vy * vy;
                    sum_gvv[4] += pg * vy * vz;
                    sum_gvv[5] += pg * vz * vz;
                }
            }

            if any_active {
                half_j.push(j as u32);
                half_e.push(sum_e);
                if WITH_GRAD {
                    periodic_gv.push(sum_gv);
                    periodic_gvv.push(sum_gvv);
                }
            }
        }
        row_counts.push(half_j.len() - start);
    }

    HalfChunk {
        row_counts,
        half_j,
        half_e,
        half_g: Vec::new(),
        periodic_gv,
        periodic_gvv,
    }
}

fn build_mol_screened<const WITH_GRAD: bool>(
    range: std::ops::Range<usize>,
    positions: &[[Real; 3]],
    element_indices: &[usize],
    table: &[ScreenedSpeciesPair],
    nsp: usize,
    param: &ScreenedDampingParameters,
    switch: SmoothSwitch,
) -> HalfChunk {
    let mut row_counts = Vec::with_capacity(range.len());
    let mut half_j = Vec::new();
    let mut half_e = Vec::new();
    let mut half_g = Vec::new();
    let cutoff2 = switch.cutoff2;
    let s6 = param.s6;
    let neg_beta = -param.beta;
    let neg_beta_inv_sqrt_pi = -param.beta / std::f64::consts::PI.sqrt();

    for i in range {
        let izp = element_indices[i];
        if izp >= nsp {
            row_counts.push(0);
            continue;
        }
        let pi = positions[i];
        let sp_row = &table[izp * nsp..(izp + 1) * nsp];
        let start = half_j.len();

        for j in 0..i {
            let jzp = element_indices[j];
            if jzp >= nsp {
                continue;
            }
            let pj = positions[j];
            let dx = pi[0] - pj[0];
            let dy = pi[1] - pj[1];
            let dz = pi[2] - pj[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > cutoff2 || r2 < f64::EPSILON || (switch.enabled && r2 >= cutoff2) {
                continue;
            }
            let (pe, pg) = eval_screened_pair::<WITH_GRAD>(
                r2,
                sp_row[jzp],
                s6,
                neg_beta,
                neg_beta_inv_sqrt_pi,
                switch,
            );
            half_j.push(j as u32);
            half_e.push(pe);
            if WITH_GRAD {
                half_g.push(pg);
            }
        }
        row_counts.push(half_j.len() - start);
    }

    HalfChunk {
        row_counts,
        half_j,
        half_e,
        half_g,
        periodic_gv: Vec::new(),
        periodic_gvv: Vec::new(),
    }
}

fn build_pbc_screened<const WITH_GRAD: bool>(
    range: std::ops::Range<usize>,
    positions: &[[Real; 3]],
    element_indices: &[usize],
    trans_vecs: &[[Real; 3]],
    table: &[ScreenedSpeciesPair],
    nsp: usize,
    param: &ScreenedDampingParameters,
    switch: SmoothSwitch,
) -> HalfChunk {
    let mut row_counts = Vec::with_capacity(range.len());
    let mut half_j = Vec::new();
    let mut half_e = Vec::new();
    let mut periodic_gv = Vec::new();
    let mut periodic_gvv = Vec::new();
    let cutoff2 = switch.cutoff2;
    let s6 = param.s6;
    let neg_beta = -param.beta;
    let neg_beta_inv_sqrt_pi = -param.beta / std::f64::consts::PI.sqrt();

    for i in range {
        let izp = element_indices[i];
        if izp >= nsp {
            row_counts.push(0);
            continue;
        }
        let pi = positions[i];
        let sp_row = &table[izp * nsp..(izp + 1) * nsp];
        let start = half_j.len();

        for j in 0..=i {
            let jzp = element_indices[j];
            if jzp >= nsp {
                continue;
            }
            let pj = positions[j];
            let sp = sp_row[jzp];
            let base_x = pi[0] - pj[0];
            let base_y = pi[1] - pj[1];
            let base_z = pi[2] - pj[2];

            let mut any_active = false;
            let mut sum_e = 0.0;
            let mut sum_gv = [0.0; 3];
            let mut sum_gvv = [0.0; 6];

            for t in trans_vecs {
                let vx = base_x - t[0];
                let vy = base_y - t[1];
                let vz = base_z - t[2];
                let r2 = vx * vx + vy * vy + vz * vz;
                if r2 > cutoff2 || r2 < f64::EPSILON || (switch.enabled && r2 >= cutoff2) {
                    continue;
                }
                let (pe, pg) = eval_screened_pair::<WITH_GRAD>(
                    r2,
                    sp,
                    s6,
                    neg_beta,
                    neg_beta_inv_sqrt_pi,
                    switch,
                );
                any_active = true;
                sum_e += pe;
                if WITH_GRAD {
                    if i != j {
                        sum_gv[0] += pg * vx;
                        sum_gv[1] += pg * vy;
                        sum_gv[2] += pg * vz;
                    }
                    sum_gvv[0] += pg * vx * vx;
                    sum_gvv[1] += pg * vx * vy;
                    sum_gvv[2] += pg * vx * vz;
                    sum_gvv[3] += pg * vy * vy;
                    sum_gvv[4] += pg * vy * vz;
                    sum_gvv[5] += pg * vz * vz;
                }
            }

            if any_active {
                half_j.push(j as u32);
                half_e.push(sum_e);
                if WITH_GRAD {
                    periodic_gv.push(sum_gv);
                    periodic_gvv.push(sum_gvv);
                }
            }
        }
        row_counts.push(half_j.len() - start);
    }

    HalfChunk {
        row_counts,
        half_j,
        half_e,
        half_g: Vec::new(),
        periodic_gv,
        periodic_gvv,
    }
}
